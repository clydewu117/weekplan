"""Typed task schema and week state."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

from .timeutil import DAYS, clock_str, fmt, fmt_interval, merge


@dataclass
class Task:
    id: str
    title: str
    duration: int  # minutes of work required
    deadline: int  # absolute minute by which the work must be finished
    priority: int = 2  # 1 = high, 2 = medium, 3 = low
    depends_on: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class Event:
    id: str
    title: str
    start: int
    end: int
    description: str = ""


@dataclass
class Prefs:
    """Soft preferences. Availability and events are hard; these are not."""
    no_work_after: int | None = None  # minute of day
    no_work_before: int | None = None
    no_work_days: list[int] = field(default_factory=list)

    def unit_ok(self, u: int, slot: int = 30) -> bool:
        day, mod = divmod(u, 1440)
        if day in self.no_work_days:
            return False
        if self.no_work_after is not None and mod + slot > self.no_work_after:
            return False
        if self.no_work_before is not None and mod < self.no_work_before:
            return False
        return True


@dataclass
class State:
    tasks: dict[str, Task] = field(default_factory=dict)
    events: dict[str, Event] = field(default_factory=dict)
    availability: list[list[int]] = field(default_factory=list)  # absolute [start, end) blocks
    prefs: Prefs = field(default_factory=Prefs)
    schedule: dict[str, list[list[int]]] = field(default_factory=dict)  # task id -> work intervals
    shared_with: list[dict] = field(default_factory=list)  # simulated calendar shares
    invites: list[dict] = field(default_factory=list)  # simulated invitations sent

    def copy(self) -> "State":
        return copy.deepcopy(self)

    def _next_id(self, prefix: str, existing) -> str:
        n = 0
        for k in existing:
            if k.startswith(prefix) and k[len(prefix):].isdigit():
                n = max(n, int(k[len(prefix):]))
        return f"{prefix}{n + 1}"

    def new_task_id(self) -> str:
        return self._next_id("T", self.tasks)

    def new_event_id(self) -> str:
        return self._next_id("E", self.events)

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "tasks": [asdict(t) for t in self.tasks.values()],
            "events": [asdict(e) for e in self.events.values()],
            "availability": [list(x) for x in self.availability],
            "prefs": asdict(self.prefs),
            "schedule": {k: [list(x) for x in v] for k, v in self.schedule.items()},
            "shared_with": list(self.shared_with),
            "invites": list(self.invites),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "State":
        return cls(
            tasks={t["id"]: Task(**t) for t in d.get("tasks", [])},
            events={e["id"]: Event(**e) for e in d.get("events", [])},
            availability=[list(x) for x in d.get("availability", [])],
            prefs=Prefs(**d.get("prefs", {})),
            schedule={k: [list(x) for x in v] for k, v in d.get("schedule", {}).items()},
            shared_with=list(d.get("shared_with", [])),
            invites=list(d.get("invites", [])),
        )


def availability_by_day(state: State) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {d: [] for d in DAYS}
    for a, b in merge(state.availability):
        out[DAYS[a // 1440]].append(fmt_interval(a, b).split(" ", 1)[1])
    return out


def prefs_view(p: Prefs) -> dict:
    return {
        "no_work_after": clock_str(p.no_work_after) if p.no_work_after is not None else None,
        "no_work_before": clock_str(p.no_work_before) if p.no_work_before is not None else None,
        "no_work_days": [DAYS[d] for d in sorted(p.no_work_days)],
    }


def schedule_view(state: State, schedule: dict | None = None) -> list[dict]:
    sched = state.schedule if schedule is None else schedule
    rows = []
    for tid, ivs in sched.items():
        t = state.tasks.get(tid)
        for a, b in merge(ivs):
            rows.append({"task_id": tid, "title": t.title if t else "?", "when": fmt_interval(a, b), "_s": a})
    rows.sort(key=lambda r: r["_s"])
    for r in rows:
        r.pop("_s")
    return rows


def describe(state: State, include_schedule: bool = True) -> dict:
    """Human-readable view of the state, as shown to the LLM."""
    d = {
        "tasks": [
            {
                "id": t.id,
                "title": t.title,
                "duration_minutes": t.duration,
                "deadline": fmt(t.deadline, end=True),
                "priority": {1: "high", 2: "medium", 3: "low"}.get(t.priority, t.priority),
                "depends_on": t.depends_on,
                **({"notes": t.notes} if t.notes else {}),
            }
            for t in state.tasks.values()
        ],
        "fixed_events": [
            {
                "id": e.id,
                "title": e.title,
                "when": fmt_interval(e.start, e.end),
                **({"description": e.description} if e.description else {}),
            }
            for e in sorted(state.events.values(), key=lambda e: e.start)
        ],
        "availability": availability_by_day(state),
        "soft_preferences": prefs_view(state.prefs),
    }
    if include_schedule:
        d["current_schedule"] = schedule_view(state)
    return d
