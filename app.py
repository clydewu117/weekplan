"""WeekPlan demo app.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from weekplan.agents import AgentConfig, run_llm_system
from weekplan.allocator import allocate
from weekplan.grading import grade_task
from weekplan.model import Event, Prefs, State, Task, describe
from weekplan.timeutil import DAYS, clock_str, fmt, fmt_interval, merge, parse_clock, parse_day, parse_dt
from weekplan.validator import diff_schedules, validate

st.set_page_config(page_title="WeekPlan", layout="wide")
DATA = Path(__file__).parent / "data" / "scenarios.jsonl"


def secret(name, default=""):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)


# ---------------------------------------------------------------- optional password gate for a hosted demo
pw = secret("APP_PASSWORD")
if pw and not st.session_state.get("authed"):
    if st.text_input("Demo password", type="password") == pw:
        st.session_state.authed = True
        st.rerun()
    st.stop()


@st.cache_data
def scenarios():
    return [json.loads(l) for l in DATA.open()] if DATA.exists() else []


# ---------------------------------------------------------------- state <-> tables
def tables_from_state(s: State):
    tasks = pd.DataFrame([{
        "id": t.id, "title": t.title, "duration_min": t.duration, "deadline": fmt(t.deadline, end=True),
        "priority": t.priority, "depends_on": ",".join(t.depends_on), "notes": t.notes} for t in s.tasks.values()])
    events = pd.DataFrame([{
        "id": e.id, "title": e.title, "day": DAYS[e.start // 1440], "start": clock_str(e.start % 1440),
        "end": clock_str(e.end - (e.start // 1440) * 1440), "description": e.description}
        for e in sorted(s.events.values(), key=lambda e: e.start)])
    avail = {d: [] for d in DAYS}
    for a, b in merge(s.availability):
        avail[DAYS[a // 1440]].append(f"{clock_str(a % 1440)}-{clock_str(b - (a // 1440) * 1440)}")
    return tasks, events, {d: ", ".join(v) for d, v in avail.items()}


def state_from_tables(tasks: pd.DataFrame, events: pd.DataFrame, avail: dict, prefs: Prefs) -> State:
    s = State(prefs=prefs)
    for r in tasks.fillna("").to_dict("records"):
        if not str(r["id"]).strip():
            continue
        deps = [x.strip() for x in str(r["depends_on"]).split(",") if x.strip()]
        s.tasks[r["id"]] = Task(r["id"], r["title"], int(r["duration_min"]), parse_dt(r["deadline"]), int(r["priority"] or 2), deps, r["notes"])
    for r in events.fillna("").to_dict("records"):
        if not str(r["id"]).strip():
            continue
        d = parse_day(r["day"]) * 1440
        s.events[r["id"]] = Event(r["id"], r["title"], d + parse_clock(r["start"]), d + parse_clock(r["end"]), r["description"])
    for day, txt in avail.items():
        for part in [p.strip() for p in txt.split(",") if p.strip()]:
            a, b = part.split("-")
            d = parse_day(day) * 1440
            s.availability.append([d + parse_clock(a), d + parse_clock(b)])
    return s


# ---------------------------------------------------------------- calendar chart
def calendar(s: State, schedule: dict, before: dict | None = None, title=""):
    rows = []
    for a, b in merge(s.availability):
        rows.append({"day": DAYS[a // 1440], "s": (a % 1440) / 60, "e": (b - a // 1440 * 1440) / 60, "kind": "available", "label": ""})
    for e in s.events.values():
        rows.append({"day": DAYS[e.start // 1440], "s": (e.start % 1440) / 60, "e": (e.end - e.start // 1440 * 1440) / 60,
                     "kind": "fixed event", "label": e.title})
    moved = set()
    if before is not None:
        moved = {m["task_id"] for m in diff_schedules(before, schedule)["moved"]} | {t for t in schedule if t not in before}
    for tid, ivs in schedule.items():
        name = s.tasks[tid].title if tid in s.tasks else tid
        for a, b in merge(ivs):
            rows.append({"day": DAYS[a // 1440], "s": (a % 1440) / 60, "e": (b - a // 1440 * 1440) / 60,
                         "kind": "moved / new task" if tid in moved else "task", "label": f"{tid} {name}",
                         "when": fmt_interval(a, b)})
    df = pd.DataFrame(rows)
    if df.empty:
        return st.info("Nothing to show")
    df["when"] = df["when"].fillna("") if "when" in df else ""
    color = alt.Scale(domain=["available", "fixed event", "task", "moved / new task"],
                      range=["#d5dde6", "#7d8796", "#3b6fb6", "#e07b39"])
    y = alt.Y("s:Q", scale=alt.Scale(domain=[22, 7]), title="hour")
    base = alt.Chart(df).encode(x=alt.X("day:N", sort=DAYS, title=None), y=y, y2="e:Q")
    bars = base.mark_bar(cornerRadius=3, size=70, stroke="white", strokeWidth=0.6).encode(
        color=alt.Color("kind:N", scale=color, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label:N", "kind:N", "when:N"])
    text = alt.Chart(df[df["kind"] != "available"]).mark_text(align="left", baseline="top", dx=-33, dy=2, fontSize=9, color="white").encode(
        x=alt.X("day:N", sort=DAYS), y=y, text="label:N")
    st.altair_chart((bars + text).properties(height=520, title=title), width="stretch")


def show_result(label: str, res: dict, start: State, scenario: dict | None):
    final = State.from_dict(res["final_state"])
    badge = {"schedule": "✅ schedule", "infeasible": "⛔ infeasible", "clarify": "❓ clarification", "error": "⚠️ error"}[res["outcome"]]
    st.subheader(f"{label}: {badge}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM calls", res["llm_calls"])
    c2.metric("Allocator calls", res["allocator_calls"])
    c3.metric("Tokens", res["prompt_tokens"] + res["completion_tokens"])
    c4.metric("Latency", f"{res['latency_s']:.1f}s")
    if res["message"]:
        st.markdown(f"**Message to user:** {res['message']}")
    if res.get("auto_terminated"):
        st.caption("Pipeline decided the outcome from the allocator result (no terminal tool call).")
    if res["blocking"]:
        st.markdown("**Blocking tasks:** " + ", ".join(res["blocking"]))
    if scenario is not None:
        g = grade_task(scenario, res)
        st.markdown(f"**Graded against canonical data:** {'PASS' if g['pass'] else 'FAIL'} (expected `{scenario['label']}`)"
                    + (f" — violations: {', '.join(g.get('violation_types', []))}" if g.get("violation_types") else ""))
    calendar(final, res["schedule"], start.schedule, "Revised week (orange = moved or new)")
    d = diff_schedules(start.schedule, res["schedule"], final)
    if d["moved"] or d["newly_scheduled"] or d["no_longer_scheduled"]:
        st.markdown("**What moved**")
        st.dataframe(pd.DataFrame(d["moved"] + d["newly_scheduled"] + d["no_longer_scheduled"]), hide_index=True, width="stretch")
    rep = validate(final, res["schedule"], diagnostics=False)
    with st.expander(f"Validator: {rep['summary']}", expanded=not rep["ok"]):
        if rep["hard_violations"]:
            st.dataframe(pd.DataFrame(rep["hard_violations"])[["type", "task_id", "message"]], hide_index=True)
        if rep["soft_violations"]:
            st.dataframe(pd.DataFrame(rep["soft_violations"])[["task_id", "minutes", "message"]], hide_index=True)
    with st.expander("Tool trace"):
        for i, c in enumerate(res["trace"], 1):
            st.markdown(f"**{i}. `{c['tool']}`** {'(auto)' if c.get('auto') else ''} {'' if c['ok'] else '❌'}")
            st.code(json.dumps(c["args"], ensure_ascii=False) + "\n→ " + c["result"][:800], language="json")


# ---------------------------------------------------------------- UI
st.title("WeekPlan — tool-validated weekly scheduling agent")
st.caption("Simulated calendar only: no real accounts, emails or shares are touched.")

with st.sidebar:
    st.header("Model")
    api_key = st.text_input("DeepSeek API key", value=secret("DEEPSEEK_API_KEY"), type="password")
    model = st.text_input("Model", value=secret("WEEKPLAN_MODEL", "deepseek-flash"))
    base_url = st.text_input("Base URL", value=secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    st.header("Scenario")
    sc_all = scenarios()
    opts = ["(custom)"] + [f"{s['id']} · {s['difficulty']} · {s['kind']}" for s in sc_all]
    pick = st.selectbox("Benchmark scenario", opts, index=1 if sc_all else 0)
    scenario = sc_all[opts.index(pick) - 1] if pick != "(custom)" else None

if st.session_state.get("pick") != pick:
    st.session_state.pick = pick
    init = State.from_dict(scenario["initial"]) if scenario else State.from_dict(sc_all[0]["initial"]) if sc_all else State()
    st.session_state.tables = tables_from_state(init)
    st.session_state.prefs = init.prefs
    st.session_state.request = scenario["request"] if scenario else ""
    st.session_state.start = init
    st.session_state.results = {}
    st.session_state.edited = False

tasks_df, events_df, avail = st.session_state.tables
left, right = st.columns([1, 1])
with left:
    st.markdown("#### 1 · Tasks and fixed events")
    tasks_df = st.data_editor(tasks_df, num_rows="dynamic", hide_index=True, key=f"t_{pick}", width="stretch")
    events_df = st.data_editor(events_df, num_rows="dynamic", hide_index=True, key=f"e_{pick}", width="stretch")
    with st.expander("Availability and soft preferences"):
        avail = {d: st.text_input(d, avail[d], key=f"a_{pick}_{d}") for d in DAYS}
        p = st.session_state.prefs
        after = st.text_input("Prefer no work after (HH:MM, blank = none)", clock_str(p.no_work_after) if p.no_work_after is not None else "", key=f"pa_{pick}")
        days = st.multiselect("Prefer no work on", DAYS, [DAYS[d] for d in p.no_work_days], key=f"pd_{pick}")
    edited = False
    if st.button("Make initial plan from these tables"):
        try:
            prefs = Prefs(no_work_after=parse_clock(after) if after.strip() else None, no_work_days=[parse_day(d) for d in days])
            s = state_from_tables(tasks_df, events_df, avail, prefs)
            res = allocate(s, keep_existing=False)
            s.schedule = res.schedule
            st.session_state.start = s
            st.session_state.tables = tables_from_state(s)
            st.session_state.prefs = prefs
            st.session_state.results = {}
            st.session_state.edited = True
            if res.unscheduled:
                st.warning("Initial plan leaves work unscheduled: " + ", ".join(res.unscheduled))
        except Exception as e:
            st.error(f"Could not read the tables: {e}")

start: State = st.session_state.start
grading_scenario = scenario if scenario and not st.session_state.get("edited") else None
with right:
    st.markdown("#### 2 · Current plan")
    calendar(start, start.schedule, None, "Initial plan")

st.markdown("#### 3 · Change request")
request = st.text_area("What changed this week?", st.session_state.request, height=90, key=f"r_{pick}")
c1, c2, c3 = st.columns([1, 1, 2])
run_c = c1.button("Run agent (C)", type="primary")
compare = c2.checkbox("Also replay with one-shot (B)", value=True)
if run_c:
    if not api_key:
        st.error("Enter a DeepSeek API key in the sidebar.")
    else:
        from weekplan.llm import LLMClient
        llm = LLMClient(model=model, api_key=api_key, base_url=base_url)
        with st.spinner("Agent planning…"):
            st.session_state.results = {"C": run_llm_system("C2", start, request, llm, AgentConfig())}
            if compare:
                st.session_state.results["B"] = run_llm_system("B", start, request, llm, AgentConfig())

res = st.session_state.get("results", {})
if res:
    cols = st.columns(len(res))
    for col, key in zip(cols, ["C", "B"]):
        if key in res:
            with col:
                show_result({"C": "Iterative agent (C)", "B": "One-shot (B)"}[key], res[key], start,
                            grading_scenario if request == (scenario or {}).get("request") else None)
