"""The three systems compared in the project.

A  rule-based: given the gold structured edits, runs the allocator (no language understanding).
B  one-shot LLM: one model call that emits edits + one allocator call; validation used only for scoring.
C  iterative agent: same model and tools, reads allocator/validator feedback, up to 3 allocator calls.
C2 C + fix found in failure analysis: if a turn ends with no tool call and no terminal tool, remind the model once
   instead of letting the pipeline accept the current (possibly stale) schedule.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .allocator import allocate
from .model import State, describe
from .ops import apply_ops
from .prompts import ITERATIVE, ONE_SHOT, user_message
from .tools import TERMINAL, TOOL_SCHEMAS, ToolEnv


NUDGE = ("You stopped without finishing. Re-read the user's request: apply any edits that are still missing, "
         "run and validate the allocator if needed, then end with exactly one terminal tool "
         "(finalize, declare_infeasible or ask_clarification).")


@dataclass
class AgentConfig:
    max_llm_calls: int = 6  # C only; B always makes exactly one call
    max_allocator_calls: int = 3
    token_budget: int = 40_000  # prompt + completion tokens per episode, both systems


def _result(system, env: ToolEnv | None, state: State, outcome, message, blocking, **kw):
    return {
        "system": system,
        "outcome": outcome,
        "message": message,
        "blocking": blocking,
        "final_state": state.to_dict(),
        "schedule": state.schedule,
        "trace": env.trace if env else [],
        "allocator_calls": env.allocator_calls if env else kw.pop("allocator_calls", 1),
        **kw,
    }


def run_rule_based(initial: State, gold_ops: list[dict], policy: str = "single") -> dict:
    """System A. policy 'single' = one default allocator call (the proposal's baseline);
    'cascade' = default, then split, then split+relaxed+full replan (a stronger non-LLM reference)."""
    t0 = time.perf_counter()
    state = apply_ops(initial, gold_ops)
    configs = [dict()]
    if policy == "cascade":
        configs += [dict(allow_split=True), dict(allow_split=True, relax_preferences=True, keep_existing=False)]
    res = None
    used = 0
    for cfg in configs:
        res = allocate(state, **cfg)
        used += 1
        if res.complete:
            break
    state.schedule = res.schedule
    outcome = "schedule" if res.complete else "infeasible"
    return _result("A" if policy == "single" else "A+", None, state, outcome,
                   "" if res.complete else "unscheduled: " + ", ".join(res.unscheduled),
                   list(res.unscheduled), llm_calls=0, prompt_tokens=0, completion_tokens=0,
                   latency_s=time.perf_counter() - t0, auto_terminated=False, error=None,
                   allocator_calls=used)


def run_llm_system(system: str, initial: State, request: str, llm, cfg: AgentConfig | None = None) -> dict:
    """System B ('B') or C ('C')."""
    cfg = cfg or AgentConfig()
    one_shot = system == "B"
    nudge_left = 1 if system == "C2" else 0  # C2 = C + fix: one reminder when a turn ends without finishing
    env = ToolEnv(initial, max_allocator_calls=cfg.max_allocator_calls)
    messages = [
        {"role": "system", "content": ONE_SHOT if one_shot else ITERATIVE},
        {"role": "user", "content": user_message(json.dumps(describe(initial), ensure_ascii=False), request)},
    ]
    t0 = time.perf_counter()
    calls = ptok = ctok = 0
    texts: list[str] = []
    error = None
    max_calls = 1 if one_shot else cfg.max_llm_calls
    try:
        while calls < max_calls and ptok + ctok < cfg.token_budget and env.outcome is None:
            turn = llm.chat(messages, TOOL_SCHEMAS)
            calls += 1
            ptok += turn.prompt_tokens
            ctok += turn.completion_tokens
            if turn.content:
                texts.append(turn.content)
            messages.append(turn.as_message())
            if not turn.tool_calls:
                if nudge_left and calls < max_calls:
                    nudge_left -= 1
                    env.trace.append({"tool": "(nudge)", "args": {}, "ok": True, "auto": True, "result": NUDGE})
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                break
            for tc in turn.tool_calls:
                if env.outcome is not None:
                    out = json.dumps({"error": "skipped: episode already finished"})
                else:
                    try:
                        args = json.loads(tc.arguments or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be a JSON object")
                    except ValueError as e:
                        out = json.dumps({"error": f"invalid JSON arguments: {e}"})
                        env.trace.append({"tool": tc.name, "args": tc.arguments, "ok": False, "auto": False, "result": out})
                    else:
                        if one_shot and tc.name == "finalize":
                            # the one-shot pipeline decides the outcome from the allocator result
                            out = json.dumps({"result": "noted"})
                            env.trace.append({"tool": tc.name, "args": args, "ok": True, "auto": False, "result": out})
                            texts.append(args.get("summary", ""))
                        else:
                            out = env.call(tc.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    except Exception as e:  # API failure: score as a failed episode, keep the error
        error = f"{type(e).__name__}: {e}"

    auto = False
    outcome, message, blocking = env.outcome, env.message, env.blocking
    if outcome is None and error is None:
        auto = True
        if env.last_alloc is None:
            env.call("run_allocator", {}, auto=True)
        res = env.last_alloc
        if res is None or not res.complete:
            outcome = "infeasible"
            blocking = list(res.unscheduled) if res else []
            message = "Not all work fits: " + ", ".join(blocking)
        else:
            outcome = "schedule"
            message = "\n".join(t for t in texts if t)
    if error is not None:
        outcome = "error"
        message = error
    return _result(system, env, env.state, outcome, message, blocking,
                   llm_calls=calls, prompt_tokens=ptok, completion_tokens=ctok,
                   latency_s=time.perf_counter() - t0, auto_terminated=auto, error=error,
                   assistant_text="\n".join(texts))


def run_system(system: str, scenario: dict, llm=None, cfg: AgentConfig | None = None) -> dict:
    initial = State.from_dict(scenario["initial"])
    if system in ("A", "A+"):
        return run_rule_based(initial, scenario.get("gold_ops", []), "single" if system == "A" else "cascade")
    if llm is None:
        raise ValueError(f"system {system} needs an LLM client")
    return run_llm_system(system, initial, scenario["request"], llm, cfg)


__all__ = ["AgentConfig", "run_system", "run_llm_system", "run_rule_based", "TERMINAL"]
