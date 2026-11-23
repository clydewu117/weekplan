"""Deterministic slot generator, earliest-deadline/earliest-fit allocator, and an exact feasibility oracle.

The allocator is the shared planning tool that every system (A, B, C) uses. The oracle is only used to
label generated scenarios (feasible / infeasible) and is never exposed to the LLM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .model import State
from .timeutil import SLOT, units_of, units_to_intervals


def hard_free_units(state: State) -> set[int]:
    """30-minute units inside availability and not overlapping a fixed event."""
    units: set[int] = set()
    for a, b in state.availability:
        start = -(-a // SLOT) * SLOT
        for u in range(start, b - SLOT + 1, SLOT):
            units.add(u)
    for e in state.events.values():
        for u in list(units):
            if u < e.end and u + SLOT > e.start:
                units.discard(u)
    return units


def usable_units(state: State, relax_preferences: bool) -> set[int]:
    hard = hard_free_units(state)
    if relax_preferences:
        return hard
    return {u for u in hard if state.prefs.unit_ok(u, SLOT)}


def find_cycle(state: State) -> list[str]:
    color: dict[str, int] = {}
    stack: list[str] = []

    def dfs(t: str) -> list[str]:
        color[t] = 1
        stack.append(t)
        for p in state.tasks[t].depends_on:
            if p not in state.tasks:
                continue
            if color.get(p) == 1:
                return stack[stack.index(p):]
            if color.get(p) is None:
                c = dfs(p)
                if c:
                    return c
        color[t] = 2
        stack.pop()
        return []

    for t in state.tasks:
        if color.get(t) is None:
            c = dfs(t)
            if c:
                return c
    return []


def modified_deadlines(state: State) -> dict[str, int]:
    """d'_i = min(d_i, min over successors j of d'_j - p_j). Assumes no cycles."""
    succ: dict[str, list[str]] = {t: [] for t in state.tasks}
    for t in state.tasks.values():
        for p in t.depends_on:
            if p in succ:
                succ[p].append(t.id)
    memo: dict[str, int] = {}

    def d(tid: str) -> int:
        if tid in memo:
            return memo[tid]
        t = state.tasks[tid]
        v = t.deadline
        for s in succ[tid]:
            v = min(v, d(s) - state.tasks[s].duration)
        memo[tid] = v
        return v

    return {t: d(t) for t in state.tasks}


def n_units(duration: int) -> int:
    return -(-duration // SLOT)


@dataclass
class AllocResult:
    schedule: dict[str, list[list[int]]]
    unscheduled: dict[str, str] = field(default_factory=dict)  # task id -> reason
    kept: list[str] = field(default_factory=list)
    options: dict = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.unscheduled


def allocate(
    state: State,
    allow_split: bool = False,
    relax_preferences: bool = False,
    keep_existing: bool = True,
) -> AllocResult:
    """Place every task. Tasks are taken in modified-deadline order (EDF) and put in the earliest fitting slot.

    allow_split: a task may be cut into several 30-minute-aligned pieces.
    relax_preferences: ignore soft preferences (evenings, weekends, early mornings).
    keep_existing: keep each task's current placement if it is still valid (minimises disruption).
    """
    opts = {"allow_split": allow_split, "relax_preferences": relax_preferences, "keep_existing": keep_existing}
    cycle = find_cycle(state)
    if cycle:
        return AllocResult({}, {t: f"dependency cycle: {' -> '.join(cycle)}" for t in cycle}, [], opts)

    usable = usable_units(state, relax_preferences)
    occupied: set[int] = set()
    schedule: dict[str, list[list[int]]] = {}
    finish: dict[str, int] = {}
    kept: list[str] = []

    if keep_existing and state.schedule:
        cand: dict[str, list[int]] = {}
        for tid, ivs in state.schedule.items():
            t = state.tasks.get(tid)
            if t is None or not ivs:
                continue
            us = units_of(ivs)
            if len(us) != n_units(t.duration):
                continue
            if any(u not in usable or u in occupied for u in us):
                continue
            if us[-1] + SLOT > t.deadline:
                continue
            cand[tid] = us
            occupied.update(us)
        changed = True
        while changed:
            changed = False
            for tid in list(cand):
                for p in state.tasks[tid].depends_on:
                    if p not in state.tasks:
                        continue
                    if p not in cand or cand[p][-1] + SLOT > cand[tid][0]:
                        occupied.difference_update(cand.pop(tid))
                        changed = True
                        break
        for tid, us in cand.items():
            schedule[tid] = units_to_intervals(us)
            finish[tid] = us[-1] + SLOT
            kept.append(tid)

    dmod = modified_deadlines(state)
    order = sorted(
        (t for t in state.tasks.values() if t.id not in schedule),
        key=lambda t: (dmod[t.id], t.priority, t.deadline, t.id),
    )
    unscheduled: dict[str, str] = {}
    for t in order:
        preds = [p for p in t.depends_on if p in state.tasks]
        blocked = [p for p in preds if p not in finish]
        if blocked:
            unscheduled[t.id] = f"waits for unscheduled task(s) {', '.join(blocked)}"
            continue
        est = max((finish[p] for p in preds), default=0)
        n = n_units(t.duration)
        free = sorted(u for u in usable if u not in occupied and u >= est and u + SLOT <= t.deadline)
        pick: list[int] = []
        if allow_split:
            if len(free) >= n:
                pick = free[:n]
        else:
            run: list[int] = []
            for u in free:
                if run and u == run[-1] + SLOT:
                    run.append(u)
                else:
                    run = [u]
                if len(run) == n:
                    pick = run
                    break
        if not pick:
            if len(free) < n:
                unscheduled[t.id] = f"only {len(free) * SLOT} usable free minutes before its deadline, needs {t.duration}"
            else:
                unscheduled[t.id] = f"no contiguous {t.duration}-minute block before its deadline (splitting is off)"
            continue
        occupied.update(pick)
        schedule[t.id] = units_to_intervals(pick)
        finish[t.id] = pick[-1] + SLOT

    ordered = {tid: schedule[tid] for tid in state.tasks if tid in schedule}
    return AllocResult(ordered, unscheduled, kept, opts)


def exact_feasible(state: State) -> tuple[bool, list[str]]:
    """Preemptive EDF over hard-free 30-minute units with precedence-modified deadlines.

    For a single worker, unit-length pieces, no release times and precedence constraints this is an
    exact feasibility test (ignores soft preferences). Returns (feasible, tasks that would miss).
    """
    cycle = find_cycle(state)
    if cycle:
        return False, cycle
    dmod = modified_deadlines(state)
    remaining = {t: n_units(x.duration) for t, x in state.tasks.items()}
    done_at: dict[str, int] = {}
    for u in sorted(hard_free_units(state)):
        elig = [
            t for t, r in remaining.items()
            if r > 0 and all(p not in state.tasks or (p in done_at and done_at[p] <= u) for p in state.tasks[t].depends_on)
        ]
        if not elig:
            continue
        t = min(elig, key=lambda x: (dmod[x], x))
        remaining[t] -= 1
        if remaining[t] == 0:
            done_at[t] = u + SLOT
    missed = [t for t, x in state.tasks.items() if remaining[t] > 0 or done_at.get(t, 1 << 30) > x.deadline]
    return not missed, missed


def blocking_tasks(state: State) -> list[str]:
    """Tasks that make the week infeasible: the first deadline group whose demand exceeds capacity,
    falling back to the oracle's missed set (e.g. when a dependency chain is the cause)."""
    free = sorted(hard_free_units(state))
    tasks = sorted(state.tasks.values(), key=lambda t: t.deadline)
    for t in tasks:
        D = t.deadline
        group = [x for x in tasks if x.deadline <= D]
        demand = sum(n_units(x.duration) for x in group)
        cap = sum(1 for u in free if u + SLOT <= D)
        if demand > cap:
            return [x.id for x in group]
    return exact_feasible(state)[1]
