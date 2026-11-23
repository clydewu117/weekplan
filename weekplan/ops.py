"""State edits. Gold scenario edits and LLM tool calls go through the same functions."""
from __future__ import annotations

from .model import Event, State, Task
from .timeutil import SLOT, at, fmt, fmt_interval, parse_clock, parse_day


class OpError(ValueError):
    pass


def _interval(day, start, end) -> tuple[int, int]:
    a = at(day, start)
    b = parse_day(day) * 1440 + parse_clock(end)
    if b <= a:
        raise OpError(f"end {end} must be after start {start}")
    return a, b


def _task(state: State, tid: str) -> Task:
    if tid not in state.tasks:
        raise OpError(f"unknown task_id {tid!r}; known: {', '.join(state.tasks)}")
    return state.tasks[tid]


def _event(state: State, eid: str) -> Event:
    if eid not in state.events:
        raise OpError(f"unknown event_id {eid!r}; known: {', '.join(state.events)}")
    return state.events[eid]


def _round_duration(m) -> int:
    m = int(m)
    if m <= 0:
        raise OpError("duration must be positive")
    return -(-m // SLOT) * SLOT


def _prio(p) -> int:
    if isinstance(p, str):
        p = {"high": 1, "medium": 2, "low": 3}.get(p.lower(), p)
    p = int(p)
    if p not in (1, 2, 3):
        raise OpError("priority must be 1 (high), 2 (medium) or 3 (low)")
    return p


def add_event(state, title, day, start, end, description=""):
    a, b = _interval(day, start, end)
    eid = state.new_event_id()
    state.events[eid] = Event(eid, title, a, b, description)
    return f"added event {eid} '{title}' {fmt_interval(a, b)}"


def remove_event(state, event_id):
    e = _event(state, event_id)
    del state.events[event_id]
    return f"removed event {event_id} '{e.title}'"


def move_event(state, event_id, day, start, end):
    e = _event(state, event_id)
    e.start, e.end = _interval(day, start, end)
    return f"moved event {event_id} '{e.title}' to {fmt_interval(e.start, e.end)}"


def add_task(state, title, duration_minutes, deadline_day, deadline_time, priority=2, depends_on=None, notes=""):
    deps = list(depends_on or [])
    for p in deps:
        _task(state, p)
    tid = state.new_task_id()
    state.tasks[tid] = Task(tid, title, _round_duration(duration_minutes), at(deadline_day, deadline_time), _prio(priority), deps, notes)
    t = state.tasks[tid]
    return f"added task {tid} '{title}' ({t.duration} min, due {fmt(t.deadline, True)})"


def update_task(state, task_id, duration_minutes=None, deadline_day=None, deadline_time=None, priority=None, depends_on=None):
    t = _task(state, task_id)
    changes = []
    if duration_minutes is not None:
        t.duration = _round_duration(duration_minutes)
        changes.append(f"duration {t.duration} min")
    if deadline_day is not None or deadline_time is not None:
        if t.deadline % 1440 == 0:  # stored as next midnight = "previous day 24:00"
            old_day, old_clock = t.deadline // 1440 - 1, 1440
        else:
            old_day, old_clock = divmod(t.deadline, 1440)
        day = deadline_day if deadline_day is not None else old_day
        clock = deadline_time if deadline_time is not None else old_clock
        t.deadline = at(day, clock)
        changes.append(f"deadline {fmt(t.deadline, True)}")
    if priority is not None:
        t.priority = _prio(priority)
        changes.append(f"priority {t.priority}")
    if depends_on is not None:
        for p in depends_on:
            _task(state, p)
        t.depends_on = list(depends_on)
        changes.append(f"depends_on {t.depends_on}")
    if not changes:
        raise OpError("update_task needs at least one field to change")
    return f"updated {task_id}: " + ", ".join(changes)


def remove_task(state, task_id):
    t = _task(state, task_id)
    del state.tasks[task_id]
    state.schedule.pop(task_id, None)
    for x in state.tasks.values():
        if task_id in x.depends_on:
            x.depends_on.remove(task_id)
    return f"removed task {task_id} '{t.title}'"


def _clock_or_none(v):
    if v is None:
        return "keep"
    if str(v).strip().lower() in ("none", "null", "", "off"):
        return None
    return parse_clock(v)


def update_preferences(state, no_work_after=None, no_work_before=None, no_work_days=None):
    p = state.prefs
    a = _clock_or_none(no_work_after)
    if a != "keep":
        p.no_work_after = a
    b = _clock_or_none(no_work_before)
    if b != "keep":
        p.no_work_before = b
    if no_work_days is not None:
        p.no_work_days = sorted({parse_day(d) for d in no_work_days})
    from .model import prefs_view
    return f"preferences now {prefs_view(p)}"


EDIT_OPS = {
    "add_event": add_event,
    "remove_event": remove_event,
    "move_event": move_event,
    "add_task": add_task,
    "update_task": update_task,
    "remove_task": remove_task,
    "update_preferences": update_preferences,
}


def apply_op(state: State, op: dict) -> str:
    op = dict(op)
    name = op.pop("op")
    fn = EDIT_OPS.get(name)
    if fn is None:
        raise OpError(f"unknown op {name}")
    try:
        return fn(state, **op)
    except OpError:
        raise
    except (TypeError, ValueError) as e:
        raise OpError(str(e)) from e


def apply_ops(state: State, ops: list[dict]) -> State:
    s = state.copy()
    for op in ops:
        apply_op(s, op)
    return s
