"""Time helpers. All times are integer minutes since Monday 00:00 of the planning week."""
from __future__ import annotations

import re

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FULL_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SLOT = 30  # scheduling granularity in minutes
DAY_MIN = 1440
WEEK_MIN = 7 * DAY_MIN


def parse_day(s: str | int) -> int:
    if isinstance(s, int):
        if 0 <= s < 7:
            return s
        raise ValueError(f"day index out of range: {s}")
    key = str(s).strip().lower()[:3]
    for i, d in enumerate(DAYS):
        if d.lower() == key:
            return i
    raise ValueError(f"unknown day: {s!r} (use Mon..Sun)")


_CLOCK = re.compile(r"^(\d{1,2})(?::?(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$")


def parse_clock(s: str) -> int:
    """'14:30', '2pm', '2:30 pm', 'noon', '24:00', 'end of day' -> minutes after midnight."""
    t = str(s).strip().lower()
    if t in ("noon", "midday"):
        return 720
    if t in ("end of day", "eod", "24:00", "midnight end", "end"):
        return DAY_MIN
    m = _CLOCK.match(t)
    if not m:
        raise ValueError(f"cannot parse time: {s!r} (use HH:MM)")
    h = int(m.group(1))
    mi = int(m.group(2) or 0)
    ap = (m.group(3) or "").replace(".", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if not (0 <= h <= 24 and 0 <= mi < 60) or (h == 24 and mi):
        raise ValueError(f"time out of range: {s!r}")
    return h * 60 + mi


def at(day: str | int, clock: str | int) -> int:
    c = clock if isinstance(clock, int) else parse_clock(clock)
    return parse_day(day) * DAY_MIN + c


def parse_dt(s: str) -> int:
    """'Wed 14:30' / 'Wednesday 2pm' -> absolute minutes."""
    parts = str(s).strip().split(None, 1)
    if len(parts) != 2:
        raise ValueError(f"expected 'Day HH:MM', got {s!r}")
    return at(parts[0], parts[1])


def clock_str(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def fmt(t: int, end: bool = False) -> str:
    """Format absolute minutes. With end=True, midnight is shown as the previous day's 24:00."""
    if end and t > 0 and t % DAY_MIN == 0:
        return f"{DAYS[t // DAY_MIN - 1]} 24:00"
    d, m = divmod(t, DAY_MIN)
    if d >= 7:
        return f"Sun 24:00"
    return f"{DAYS[d]} {clock_str(m)}"


def fmt_interval(a: int, b: int) -> str:
    da = a // DAY_MIN
    db = (b - 1) // DAY_MIN
    end = clock_str(b - db * DAY_MIN)
    if da == db:
        return f"{DAYS[da]} {clock_str(a % DAY_MIN)}-{end}"
    return f"{fmt(a)}-{fmt(b, end=True)}"


def merge(intervals) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def units_of(intervals) -> list[int]:
    """30-minute unit start times covered by intervals (assumes aligned intervals)."""
    us = []
    for a, b in intervals:
        us.extend(range(a, b, SLOT))
    return sorted(set(us))


def units_to_intervals(units) -> list[list[int]]:
    return merge([(u, u + SLOT) for u in units])


def total(intervals) -> int:
    return sum(b - a for a, b in merge(intervals))
