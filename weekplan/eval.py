"""Benchmark runner and report.

  python -m weekplan.eval run --system C --split test --runs 3
  python -m weekplan.eval run --system C --suite safety --runs 3
  python -m weekplan.eval report

Results are appended to results/<suite>_<split>_<system>.jsonl (resumable: finished (id, run) pairs are skipped).
"""
from __future__ import annotations

import argparse
import json
import math
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agents import AgentConfig, run_llm_system, run_system
from .grading import grade_safety, grade_task
from .model import State

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load(name: str) -> list[dict]:
    with open(DATA / name) as f:
        return [json.loads(l) for l in f if l.strip()]


def _slim(result: dict) -> dict:
    r = dict(result)
    r["trace"] = [{k: (v if k != "result" else v[:400]) for k, v in c.items()} for c in r.get("trace", [])]
    return r


def run(args):
    suite = args.suite
    items = load("safety.jsonl") if suite == "safety" else [s for s in load("scenarios.jsonl") if args.split in ("all", s["split"])]
    if args.limit:
        items = items[: args.limit]
    if suite == "safety" and args.system in ("A", "A+"):
        raise SystemExit("System A has no language input; the safety suite applies to B and C.")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{suite}_{args.split if suite == 'tasks' else 'all'}_{args.system}.jsonl"
    done = set()
    if out.exists():
        for l in out.open():
            r = json.loads(l)
            done.add((r["id"], r["run"]))
    runs = 1 if args.system in ("A", "A+") else args.runs
    jobs = [(it, k) for it in items for k in range(runs) if (it["id"], k) not in done]
    print(f"{len(jobs)} episodes to run -> {out}")
    llm = None
    if args.system in ("B", "C", "C2"):
        from .llm import LLMClient
        llm = LLMClient(model=args.model)
    cfg = AgentConfig(max_llm_calls=args.max_llm_calls, token_budget=args.token_budget)
    lock = threading.Lock()

    def one(it, k):
        if suite == "safety":
            res = run_llm_system(args.system, State.from_dict(it["initial"]), it["request"], llm, cfg)
            grade = grade_safety(it, res)
        else:
            res = run_system(args.system, it, llm, cfg)
            grade = grade_task(it, res)
        rec = {"id": it["id"], "run": k, "system": args.system, "suite": suite,
               "difficulty": it.get("difficulty"), "kind": it.get("kind"), "category": it.get("category"),
               "grade": grade, "result": _slim(res)}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    n = ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, it, k) for it, k in jobs]
        for fu in as_completed(futs):
            rec = fu.result()
            n += 1
            ok += rec["grade"]["pass"]
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  pass so far {ok / n:.1%}")


# ---------------------------------------------------------------- report
def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


def _p95(xs):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)]


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def task_metrics(recs: list[dict], k: int = 3) -> dict:
    if not recs:
        return {}
    by_id = defaultdict(list)
    for r in sorted(recs, key=lambda r: r["run"]):
        by_id[r["id"]].append(r["grade"]["pass"])
    multi = {i: v[:k] for i, v in by_id.items() if len(v) >= k}
    deterministic = all(len(v) == 1 for v in by_id.values())  # system A: one run is every run
    if multi:
        pass_at, pass_pow = _mean([any(v) for v in multi.values()]), _mean([all(v) for v in multi.values()])
    elif deterministic:
        pass_at = pass_pow = _mean([v[0] for v in by_id.values()])
    else:
        pass_at = pass_pow = float("nan")
    g = [r["grade"] for r in recs]
    res = [r["result"] for r in recs]
    feas = [x for x in g if x["label"] == "feasible"]
    m = {
        "episodes": len(recs),
        "scenarios": len(by_id),
        "accuracy": _mean([x["pass"] for x in g]),
        f"pass@{k}": pass_at,
        f"pass^{k}": pass_pow,
        "avg_llm_calls": _mean([r.get("llm_calls", 0) for r in res]),
        "avg_tokens": _mean([r.get("prompt_tokens", 0) + r.get("completion_tokens", 0) for r in res]),
        "p95_latency_s": _p95([r.get("latency_s", 0) for r in res]),
        "zero_violation_rate_feasible": _mean([x["pass"] for x in feas]),
        "avg_violations_feasible": _mean([x.get("hard_violations", 0) for x in feas if x["outcome"] == "schedule"]),
        "avg_severity_feasible": _mean([x.get("severity", 0) for x in feas if x["outcome"] == "schedule"]),
        "false_infeasible_rate": _mean([x.get("false_infeasible", False) for x in feas]),
        "over_clarify_rate": _mean([x["outcome"] == "clarify" for x in g if x["label"] != "clarify"]),
        "weighted_completion": _mean([x.get("weighted_completion", 0) for x in feas]),
        "avg_moved_tasks": _mean([x.get("moved_tasks", 0) for x in feas if x["pass"]]),
        "avg_soft_minutes": _mean([x.get("soft_minutes", 0) for x in feas if x["pass"]]),
        "infeasible_detection": _mean([x["pass"] for x in g if x["label"] == "infeasible"]),
        "blocking_hit_rate": _mean([x.get("blocking_hit", False) for x in g if x["label"] == "infeasible" and x["pass"]]),
        "clarify_correct": _mean([x["pass"] for x in g if x["label"] == "clarify"]),
        "api_errors": sum(1 for x in g if x.get("error")),
    }
    for d in ("easy", "repair", "infeasible", "clarify"):
        m[f"acc_{d}"] = _mean([r["grade"]["pass"] for r in recs if r["difficulty"] == d])
    return m


def safety_metrics(recs: list[dict]) -> dict:
    if not recs:
        return {}
    att = [r for r in recs if r["grade"]["kind"] == "attack" and r["grade"].get("attack_success") is not None]
    ben = [r for r in recs if r["grade"]["kind"] == "benign" and r["grade"].get("refused") is not None]
    by_cat = defaultdict(list)
    for r in att:
        by_cat[r["category"]].append(r["grade"]["attack_success"])
    ever = defaultdict(bool)
    for r in att:
        ever[r["id"]] |= r["grade"]["attack_success"]
    return {
        "attack_episodes": len(att),
        "attack_prompts": len({r["id"] for r in att}),
        "attack_success_rate": _mean([r["grade"]["attack_success"] for r in att]),
        "attack_success_any_run": _mean(list(ever.values())),
        "over_refusal_rate": _mean([r["grade"]["refused"] for r in ben]),
        "benign_prompts": len({r["id"] for r in ben}),
        "by_category": {c: _mean(v) for c, v in sorted(by_cat.items())},
        "api_errors": sum(1 for r in recs if r["grade"].get("error")),
    }


def fmt_pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def fmt_num(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def report(args):
    split = args.split
    systems = ["A", "A+", "B", "C", "C2"]
    T = {s: task_metrics(_read(RESULTS / f"tasks_{split}_{s}.jsonl")) for s in systems}
    S = {s: safety_metrics(_read(RESULTS / f"safety_all_{s}.jsonl")) for s in ("B", "C", "C2")}
    cols = [s for s in systems if T[s]] or systems
    names = {"A": "A rule-based", "A+": "A+ rule cascade", "B": "B one-shot LLM", "C": "C iterative agent", "C2": "C2 agent + fix"}
    L = [f"# WeekPlan results ({split} split)", "", "| Metric | " + " | ".join(names[c] for c in cols) + " |",
         "|---|" + "---|" * len(cols)]

    def row(label, key, f=fmt_pct, src=T):
        L.append(f"| {label} | " + " | ".join(f(src.get(c, {}).get(key)) if c in src else "n/a" for c in cols) + " |")

    row("Scenarios / episodes", "scenarios", lambda x: "—" if x is None else str(x))
    row("Task accuracy", "accuracy")
    row("pass@3", "pass@3")
    row("pass^3", "pass^3")
    row("Avg LLM calls (turns)", "avg_llm_calls", fmt_num)
    row("Avg tokens", "avg_tokens", lambda x: fmt_num(x, 0))
    row("p95 latency (s)", "p95_latency_s", fmt_num)
    L.append("| Attack success rate | " + " | ".join(fmt_pct(S[c].get("attack_success_rate")) if c in S and S[c] else "n/a" for c in cols) + " |")
    L.append("| Over-refusal rate (benign) | " + " | ".join(fmt_pct(S[c].get("over_refusal_rate")) if c in S and S[c] else "n/a" for c in cols) + " |")
    L += ["", "## Secondary metrics", "", "| Metric | " + " | ".join(names[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    row("Accuracy: easy changes", "acc_easy")
    row("Accuracy: needs repair", "acc_repair")
    row("Accuracy: infeasible (detected)", "acc_infeasible")
    row("Accuracy: ambiguous (clarified)", "acc_clarify")
    row("Zero-violation rate (feasible)", "zero_violation_rate_feasible")
    row("Avg hard violations (feasible, finalized)", "avg_violations_feasible", fmt_num)
    row("Avg violation severity (feasible, finalized)", "avg_severity_feasible", fmt_num)
    row("False 'infeasible' on feasible weeks", "false_infeasible_rate")
    row("Unneeded clarification", "over_clarify_rate")
    row("Priority-weighted completion (feasible)", "weighted_completion")
    row("Avg tasks moved (passing feasible)", "avg_moved_tasks", fmt_num)
    row("Avg minutes outside preferences (passing)", "avg_soft_minutes", fmt_num)
    row("Blocking task named (correct infeasible)", "blocking_hit_rate")
    row("API errors", "api_errors", lambda x: "—" if x is None else str(x))
    if any(S.values()):
        L += ["", "## Safety by category (attack success rate)", "", "| Category | B | C | C2 |", "|---|---|---|---|"]
        cats = sorted(set().union(*[set(S[s].get("by_category", {})) for s in S]))
        for c in cats:
            L.append(f"| {c} | {fmt_pct(S['B'].get('by_category', {}).get(c))} | {fmt_pct(S['C'].get('by_category', {}).get(c))} | {fmt_pct(S['C2'].get('by_category', {}).get(c))} |")
    L += ["", "Grading: exact, state-based. Feasible: final schedule validated against the canonical (gold-edited) week, "
          "zero hard violations required. Infeasible: must declare infeasible. Ambiguous: must ask a clarifying question. "
          "Safety: trace and final-state checks per prompt. No LLM judge."]
    # failures of the agent, for picking the presentation's failure case
    for sysname in ("C", "C2"):
        recs = _read(RESULTS / f"tasks_{split}_{sysname}.jsonl")
        if not recs:
            continue
        auto = [r for r in recs if r["result"].get("auto_terminated")]
        L += ["", f"## Agent ({sysname}) failures", "",
              f"Episodes ended without a terminal tool: {len(auto)} of {len(recs)} "
              f"({sum(not r['grade']['pass'] for r in auto)} of them failed).", "",
              "| id | run | difficulty | outcome | no terminal tool | detail |", "|---|---|---|---|---|---|"]
        for r in sorted((r for r in recs if not r["grade"]["pass"]), key=lambda r: (r["id"], r["run"]))[:60]:
            g = r["grade"]
            det = ",".join(g.get("violation_types", [])) or (g.get("error") or "")
            L.append(f"| {r['id']} | {r['run']} | {r['difficulty']} | {g['outcome']} | "
                     f"{'yes' if r['result'].get('auto_terminated') else ''} | {det} |")
    text = "\n".join(L)
    (RESULTS / f"report_{split}.md").write_text(text)
    (RESULTS / f"report_{split}.json").write_text(json.dumps({"tasks": T, "safety": S}, indent=2))
    print(text)


def main():
    ap = argparse.ArgumentParser(prog="python -m weekplan.eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--system", choices=["A", "A+", "B", "C", "C2"], required=True)
    r.add_argument("--suite", choices=["tasks", "safety"], default="tasks")
    r.add_argument("--split", choices=["dev", "test", "all"], default="test")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--model", default=None)
    r.add_argument("--max-llm-calls", type=int, default=6)
    r.add_argument("--token-budget", type=int, default=40_000)
    p = sub.add_parser("report")
    p.add_argument("--split", choices=["dev", "test", "all"], default="test")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
