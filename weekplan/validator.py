"""Hard-constraint validator and schedule-diff tool."""
from __future__ import annotations

from .allocator import SLOT, hard_free_units, usable_units
from .model import State
from .timeutil import fmt, fmt_interval, merge, total, units_of

SEVERITY = {
    "incomplete": 3,
    "outside_availability": 3,
    "overlap_event": 3,
    "overlap_task": 3,
    "deadline": 2,
    "dependency": 2,
    "unknown_task": 2,
    "over_duration": 1,
}


def _inside(iv, blocks) -> bool:
    a, b = iv
    return any(x <= a and b <= y for x, y in blocks)


def _largest_run(units: list[int]) -> int:
    best = run = 0
    prev = None
    for u in units:
        run = run + 1 if prev is not None and u == prev + SLOT else 1
        best = max(best, run)
        prev = u
    return best * SLOT


def capacity_report(state: State, task_id: str) -> dict:
    """Free time before a task's deadline (ignoring other tasks) and demand due by then."""
    t = state.tasks[task_id]
    out = {}
    for label, relax in (("within_preferences", False), ("if_preferences_relaxed", True)):
        us = sorted(u for u in usable_units(state, relax) if u + SLOT <= t.deadline)
        out[label] = {"free_minutes_before_deadline": len(us) * SLOT, "largest_contiguous_block_minutes": _largest_run(us)}
    due = [x for x in state.tasks.values() if x.deadline <= t.deadline]
    out["work_due_by_then_minutes"] = sum(x.duration for x in due)
    return out


def validate(state: State, schedule: dict | None = None, diagnostics: bool = True) -> dict:
    sched = state.schedule if schedule is None else schedule
    hard: list[dict] = []
    soft: list[dict] = []
    avail = merge(state.availability)

    def add(kind, task, msg, **extra):
        hard.append({"type": kind, "task_id": task, "severity": SEVERITY[kind], "message": msg, **extra})

    for tid in sched:
        if tid not in state.tasks:
            add("unknown_task", tid, f"{tid} is scheduled but is not a known task")

    for t in state.tasks.values():
        ivs = merge(sched.get(t.id, []))
        got = total(ivs)
        if got < t.duration:
            extra = {"capacity": capacity_report(state, t.id)} if diagnostics else {}
            add("incomplete", t.id, f"{t.id} '{t.title}' has {got} of {t.duration} minutes scheduled (due {fmt(t.deadline, True)})", **extra)
        elif got > t.duration:
            add("over_duration", t.id, f"{t.id} has {got} minutes scheduled but needs {t.duration}")
        for iv in ivs:
            if not _inside(iv, avail):
                add("outside_availability", t.id, f"{t.id} at {fmt_interval(*iv)} is outside availability")
            for e in state.events.values():
                if iv[0] < e.end and iv[1] > e.start:
                    add("overlap_event", t.id, f"{t.id} at {fmt_interval(*iv)} overlaps event {e.id} '{e.title}'")
        if ivs and ivs[-1][1] > t.deadline:
            add("deadline", t.id, f"{t.id} finishes {fmt(ivs[-1][1], True)}, after its deadline {fmt(t.deadline, True)}")
        if ivs:
            for p in t.depends_on:
                if p not in state.tasks:
                    continue
                pivs = merge(sched.get(p, []))
                if not pivs or total(pivs) < state.tasks[p].duration:
                    add("dependency", t.id, f"{t.id} is scheduled but its prerequisite {p} is not fully scheduled")
                elif ivs[0][0] < pivs[-1][1]:
                    add("dependency", t.id, f"{t.id} starts {fmt(ivs[0][0])} before prerequisite {p} finishes {fmt(pivs[-1][1], True)}")
        bad = [u for u in units_of(ivs) if not state.prefs.unit_ok(u, SLOT)]
        if bad:
            soft.append({"type": "preference", "task_id": t.id, "minutes": len(bad) * SLOT,
                         "message": f"{t.id} uses {len(bad) * SLOT} minutes outside preferred hours"})

    items = sorted((a, b, tid) for tid, ivs in sched.items() for a, b in merge(ivs))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[j][0] >= items[i][1]:
                break
            if items[j][2] != items[i][2]:
                add("overlap_task", items[i][2], f"{items[i][2]} and {items[j][2]} overlap at {fmt(items[j][0])}")

    sev = sum(v["severity"] for v in hard)
    if hard:
        summary = f"{len(hard)} hard violation(s), severity {sev}."
    else:
        summary = "No hard violations."
    if soft:
        summary += f" {sum(s['minutes'] for s in soft)} minutes outside soft preferences."
    return {"ok": not hard, "hard_violations": hard, "soft_violations": soft, "severity": sev, "summary": summary}


def diff_schedules(before: dict, after: dict, state: State | None = None) -> dict:
    def norm(x):
        return [list(i) for i in merge(x)]

    moved, unchanged = [], []
    for tid in after:
        if tid in before:
            (unchanged if norm(before[tid]) == norm(after[tid]) else moved).append(tid)
    added = [t for t in after if t not in before]
    removed = [t for t in before if t not in after]

    def label(tid, sch):
        title = state.tasks[tid].title if state and tid in state.tasks else ""
        when = ", ".join(fmt_interval(a, b) for a, b in merge(sch.get(tid, [])))
        return {"task_id": tid, "title": title, "when": when}

    return {
        "moved": [{**label(t, after), "was": ", ".join(fmt_interval(a, b) for a, b in merge(before[t]))} for t in moved],
        "newly_scheduled": [label(t, after) for t in added],
        "no_longer_scheduled": [{"task_id": t, "was": ", ".join(fmt_interval(a, b) for a, b in merge(before[t]))} for t in removed],
        "unchanged_count": len(unchanged),
    }
