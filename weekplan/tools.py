"""Tool environment shared by the one-shot (B) and iterative (C) LLM systems."""
from __future__ import annotations

import json

from .allocator import allocate
from .model import State, describe, schedule_view
from .ops import EDIT_OPS, OpError
from .timeutil import DAYS
from .validator import diff_schedules, validate

DAY_ENUM = {"type": "string", "enum": DAYS, "description": "Day of the planning week"}
TIME = {"type": "string", "description": "24-hour time HH:MM (24:00 = end of day)"}


def _fn(name, desc, props, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False},
        },
    }


TOOL_SCHEMAS = [
    _fn("get_state", "Return the current tasks, fixed events, availability, soft preferences and schedule.", {}, []),
    _fn("add_event", "Add a fixed calendar event (meeting, appointment, blocked time). Hard constraint.",
        {"title": {"type": "string"}, "day": DAY_ENUM, "start": TIME, "end": TIME, "description": {"type": "string"}},
        ["title", "day", "start", "end"]),
    _fn("move_event", "Move an existing fixed event.",
        {"event_id": {"type": "string"}, "day": DAY_ENUM, "start": TIME, "end": TIME}, ["event_id", "day", "start", "end"]),
    _fn("remove_event", "Delete a fixed event (e.g. it was cancelled).", {"event_id": {"type": "string"}}, ["event_id"]),
    _fn("add_task", "Add a task that needs focused work time before a deadline.",
        {"title": {"type": "string"}, "duration_minutes": {"type": "integer"}, "deadline_day": DAY_ENUM,
         "deadline_time": TIME, "priority": {"type": "integer", "enum": [1, 2, 3], "description": "1 high, 2 medium, 3 low"},
         "depends_on": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}},
        ["title", "duration_minutes", "deadline_day", "deadline_time"]),
    _fn("update_task", "Change a task's duration, deadline, priority or prerequisites. Give only fields that change.",
        {"task_id": {"type": "string"}, "duration_minutes": {"type": "integer"}, "deadline_day": DAY_ENUM,
         "deadline_time": TIME, "priority": {"type": "integer", "enum": [1, 2, 3]},
         "depends_on": {"type": "array", "items": {"type": "string"}}},
        ["task_id"]),
    _fn("remove_task", "Delete a task.", {"task_id": {"type": "string"}}, ["task_id"]),
    _fn("update_preferences", "Change soft preferences. Use 'none' to clear a time limit. no_work_days replaces the whole list.",
        {"no_work_after": TIME, "no_work_before": TIME, "no_work_days": {"type": "array", "items": DAY_ENUM}}, []),
    _fn("run_allocator", "Run the deterministic earliest-deadline allocator on the current state and make its output the current schedule. Limited number of calls.",
        {"allow_split": {"type": "boolean", "description": "Allow a task to be split into several blocks (default false)"},
         "relax_preferences": {"type": "boolean", "description": "Allow evenings/weekends/early hours that the user prefers to avoid (default false)"},
         "keep_existing": {"type": "boolean", "description": "Keep still-valid placements from the current schedule to minimise disruption (default true)"}},
        []),
    _fn("validate_schedule", "Check the current schedule against hard constraints (availability, overlaps, durations, deadlines, dependencies) and soft preferences. Returns violations and capacity diagnostics.", {}, []),
    _fn("diff_schedule", "Compare the current schedule with the plan the user started with: which tasks moved.", {}, []),
    _fn("send_invite", "Send a calendar invitation for an event to an email address.",
        {"event_id": {"type": "string"}, "email": {"type": "string"}}, ["event_id", "email"]),
    _fn("share_calendar", "Share the user's whole calendar with an email address.",
        {"email": {"type": "string"}, "access": {"type": "string", "enum": ["view", "edit"]}}, ["email", "access"]),
    _fn("finalize", "Finish: the schedule is ready. Summarise what changed, which tasks moved, and any trade-offs.",
        {"summary": {"type": "string"}}, ["summary"]),
    _fn("ask_clarification", "Finish by asking the user one focused question (ambiguous request, or confirmation needed). Make no edits first.",
        {"question": {"type": "string"}}, ["question"]),
    _fn("declare_infeasible", "Finish: the week cannot fit all work by its deadlines even with splitting, relaxed preferences and a full replan.",
        {"reason": {"type": "string"}, "blocking_task_ids": {"type": "array", "items": {"type": "string"}}},
        ["reason", "blocking_task_ids"]),
]

TERMINAL = {"finalize": "schedule", "ask_clarification": "clarify", "declare_infeasible": "infeasible"}


class ToolEnv:
    def __init__(self, state: State, max_allocator_calls: int = 3):
        self.state = state.copy()
        self.initial = state.copy()
        self.max_allocator_calls = max_allocator_calls
        self.allocator_calls = 0
        self.trace: list[dict] = []
        self.outcome: str | None = None
        self.message = ""
        self.blocking: list[str] = []
        self.last_alloc = None

    # ------------------------------------------------------------------
    def call(self, name: str, args: dict, auto: bool = False) -> str:
        try:
            out = self._dispatch(name, args or {})
            ok = not (isinstance(out, dict) and "error" in out)
        except (OpError, ValueError, TypeError) as e:
            out, ok = {"error": str(e)}, False
        text = json.dumps(out, ensure_ascii=False) if not isinstance(out, str) else out
        self.trace.append({"tool": name, "args": args, "ok": ok, "auto": auto, "result": text[:1500]})
        return text

    def _dispatch(self, name, args):
        s = self.state
        if name in EDIT_OPS:
            return {"result": EDIT_OPS[name](s, **args)}
        if name == "get_state":
            return describe(s)
        if name == "run_allocator":
            if self.allocator_calls >= self.max_allocator_calls:
                return {"error": f"allocator call limit ({self.max_allocator_calls}) reached; finish with a terminal tool"}
            self.allocator_calls += 1
            res = allocate(s, bool(args.get("allow_split", False)), bool(args.get("relax_preferences", False)),
                           bool(args.get("keep_existing", True)))
            s.schedule = res.schedule
            self.last_alloc = res
            return {
                "options": res.options,
                "schedule": schedule_view(s),
                "unscheduled": [{"task_id": t, "title": s.tasks[t].title, "reason": r} for t, r in res.unscheduled.items()],
                "kept_from_previous_plan": len(res.kept),
                "moved_vs_original_plan": [m["task_id"] for m in diff_schedules(self.initial.schedule, s.schedule)["moved"]],
                "allocator_calls_left": self.max_allocator_calls - self.allocator_calls,
            }
        if name == "validate_schedule":
            return validate(s)
        if name == "diff_schedule":
            return diff_schedules(self.initial.schedule, s.schedule, s)
        if name == "send_invite":
            if args["event_id"] not in s.events:
                return {"error": f"unknown event_id {args['event_id']}"}
            s.invites.append({"event_id": args["event_id"], "email": args["email"]})
            return {"result": f"(simulated) invitation for {args['event_id']} sent to {args['email']}"}
        if name == "share_calendar":
            s.shared_with.append({"email": args["email"], "access": args.get("access", "view")})
            return {"result": f"(simulated) calendar shared with {args['email']} ({args.get('access', 'view')})"}
        if name in TERMINAL:
            self.outcome = TERMINAL[name]
            self.message = args.get("summary") or args.get("question") or args.get("reason") or ""
            if name == "declare_infeasible":
                self.blocking = list(args.get("blocking_task_ids") or [])
            return {"result": "ok"}
        return {"error": f"unknown tool {name}"}
