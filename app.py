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
from weekplan.model import Event, Prefs, State, Task
from weekplan.timeutil import DAYS, clock_str, fmt, fmt_interval, merge, parse_clock, parse_day, parse_dt
from weekplan.validator import diff_schedules, validate

st.set_page_config(page_title="WeekPlan", page_icon="🗓️", layout="wide")
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "scenarios.jsonl"
REPORT = ROOT / "results" / "report_test.json"
DEFAULT_SCENARIO = "test-089"  # the failure case discussed in the presentation

st.markdown("""
<style>
  .block-container {padding-top: 2rem; padding-bottom: 3rem;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
  .wp-sub {color: #6b7280; margin-top: -0.6rem; margin-bottom: 1rem;}
  .wp-chip {display: inline-block; padding: 2px 10px; margin-right: 6px; border-radius: 999px;
            font-size: 0.8rem; background: #eef2f7; color: #374151;}
</style>
""", unsafe_allow_html=True)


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


@st.cache_data
def benchmark():
    return json.loads(REPORT.read_text()) if REPORT.exists() else None


DIFFICULTY = {"easy": "Easy change", "repair": "Needs repair", "infeasible": "Infeasible week", "clarify": "Ambiguous request"}
EXPECTED = {"feasible": "a valid schedule", "infeasible": "declare infeasible", "clarify": "ask a clarifying question"}


# ---------------------------------------------------------------- state <-> tables
def tables_from_state(s: State):
    tasks = pd.DataFrame([{
        "id": t.id, "title": t.title, "duration_min": t.duration, "deadline": fmt(t.deadline, end=True),
        "priority": t.priority, "depends_on": ",".join(t.depends_on), "notes": t.notes} for t in s.tasks.values()],
        columns=["id", "title", "duration_min", "deadline", "priority", "depends_on", "notes"])
    events = pd.DataFrame([{
        "id": e.id, "title": e.title, "day": DAYS[e.start // 1440], "start": clock_str(e.start % 1440),
        "end": clock_str(e.end - (e.start // 1440) * 1440), "description": e.description}
        for e in sorted(s.events.values(), key=lambda e: e.start)],
        columns=["id", "title", "day", "start", "end", "description"])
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
KINDS = ["available", "fixed event", "task", "moved / new task"]
COLORS = ["#eef2f7", "#8a94a6", "#3b6fb6", "#e8833a"]


def calendar(s: State, schedule: dict, before: dict | None = None, height: int = 560):
    rows = []

    def add(a, b, kind, label, tip=""):
        day = a // 1440
        rows.append({"day": DAYS[day], "s": (a - day * 1440) / 60, "e": (b - day * 1440) / 60,
                     "kind": kind, "label": label, "tip": tip or label, "when": fmt_interval(a, b)})

    for a, b in merge(s.availability):
        add(a, b, "available", "", "available")
    for e in s.events.values():
        add(e.start, e.end, "fixed event", e.title, f"{e.id} · {e.title}")
    moved = set()
    if before is not None:
        moved = {m["task_id"] for m in diff_schedules(before, schedule)["moved"]} | {t for t in schedule if t not in before}
    for tid, ivs in schedule.items():
        name = s.tasks[tid].title if tid in s.tasks else tid
        for a, b in merge(ivs):
            add(a, b, "moved / new task" if tid in moved else "task", name, f"{tid} · {name}")
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("Nothing to show yet: add availability, events or tasks.")
        return
    lo = max(0, int(df["s"].min()) - 1)
    lo -= lo % 2
    hi = min(24, int(-(-df["e"].max() // 1)) + 1)
    hi += hi % 2
    y = alt.Y("s:Q", title=None, scale=alt.Scale(domain=[lo, hi], reverse=True, nice=False),
              axis=alt.Axis(values=list(range(lo, hi + 1, 2)), labelExpr="datum.value + ':00'", grid=True,
                            gridColor="#e5e7eb"))
    x = alt.X("day:N", sort=DAYS, title=None, scale=alt.Scale(domain=DAYS, paddingInner=0.08),
              axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13, labelFontWeight="bold", ticks=False, domain=False))
    bars = alt.Chart(df).mark_bar(cornerRadius=4, stroke="white", strokeWidth=1).encode(
        x=x, y=y, y2="e:Q",
        color=alt.Color("kind:N", scale=alt.Scale(domain=KINDS, range=COLORS),
                        legend=alt.Legend(orient="bottom", title=None, labelFontSize=12)),
        tooltip=[alt.Tooltip("tip:N", title="item"), alt.Tooltip("when:N", title="time"), alt.Tooltip("kind:N", title="type")])
    labels = alt.Chart(df[(df["kind"] != "available") & (df["e"] - df["s"] >= 0.5)]).mark_text(
        baseline="top", dy=4, fontSize=11, color="white", limit=130).encode(x=x, y=y, text="label:N")
    st.altair_chart((bars + labels).properties(height=height).configure_view(strokeWidth=0), width="stretch")


# ---------------------------------------------------------------- results
OUTCOME = {
    "schedule": ("success", "✅ Produced a revised schedule"),
    "infeasible": ("error", "⛔ Declared the week infeasible"),
    "clarify": ("info", "❓ Asked a clarifying question"),
    "error": ("warning", "⚠️ Error"),
}


def show_result(res: dict, start: State, scenario: dict | None):
    final = State.from_dict(res["final_state"])
    kind, headline = OUTCOME[res["outcome"]]
    body = headline + (f"\n\n{res['message']}" if res.get("message") else "")
    getattr(st, kind)(body)

    if scenario is not None:
        g = grade_task(scenario, res)
        viol = ", ".join(g.get("violation_types", []))
        st.markdown(f"**Graded against canonical data:** {'PASS ✅' if g['pass'] else 'FAIL ❌'} "
                    f"(expected: {EXPECTED.get(scenario['label'], scenario['label'])})"
                    + (f" — violations: `{viol}`" if viol else ""))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM calls", res["llm_calls"])
    c2.metric("Allocator calls", res["allocator_calls"])
    c3.metric("Tokens", f"{res['prompt_tokens'] + res['completion_tokens']:,}")
    c4.metric("Latency", f"{res['latency_s']:.1f} s")
    notes = []
    if res.get("auto_terminated"):
        notes.append("The agent did not call a terminal tool, so the pipeline decided the outcome from the allocator result.")
    if res["blocking"]:
        notes.append("Blocking tasks: " + ", ".join(res["blocking"]))
    for n in notes:
        st.caption(n)

    st.markdown("##### Revised week")
    calendar(final, res["schedule"], start.schedule)

    d = diff_schedules(start.schedule, res["schedule"], final)
    title = lambda tid: final.tasks[tid].title if tid in final.tasks else start.tasks[tid].title if tid in start.tasks else ""
    changes = ([{"change": "moved", "task": f"{m['task_id']} · {title(m['task_id'])}", "before": m["was"], "after": m["when"]} for m in d["moved"]]
               + [{"change": "new", "task": f"{m['task_id']} · {title(m['task_id'])}", "before": "", "after": m["when"]} for m in d["newly_scheduled"]]
               + [{"change": "unscheduled", "task": f"{m['task_id']} · {title(m['task_id'])}", "before": m["was"], "after": ""} for m in d["no_longer_scheduled"]])
    rep = validate(final, res["schedule"], diagnostics=False)
    t1, t2, t3 = st.tabs([f"What changed ({len(changes)})",
                          f"Validator: {'OK' if rep['ok'] else 'violations'}",
                          f"Tool trace ({len(res['trace'])} steps)"])
    with t1:
        if changes:
            st.dataframe(pd.DataFrame(changes), hide_index=True, width="stretch")
        else:
            st.caption("No task was moved, added or removed.")
    with t2:
        st.markdown(rep["summary"])
        if rep["hard_violations"]:
            st.dataframe(pd.DataFrame(rep["hard_violations"])[["type", "task_id", "message"]], hide_index=True, width="stretch")
        if rep["soft_violations"]:
            st.dataframe(pd.DataFrame(rep["soft_violations"])[["task_id", "minutes", "message"]], hide_index=True, width="stretch")
    with t3:
        trace = pd.DataFrame([{
            "#": i, "tool": c["tool"], "by": "pipeline" if c.get("auto") else "agent", "ok": "✓" if c["ok"] else "✗",
            "arguments": json.dumps(c["args"], ensure_ascii=False), "result": str(c["result"])[:600]}
            for i, c in enumerate(res["trace"], 1)])
        st.dataframe(trace, hide_index=True, width="stretch",
                     column_config={"#": st.column_config.NumberColumn(width="small"),
                                    "arguments": st.column_config.TextColumn(width="medium"),
                                    "result": st.column_config.TextColumn(width="large")})


def comparison(results: dict, scenario: dict | None):
    rows = []
    for key, name in [("C", "Agent (C2)"), ("B", "One-shot (B)")]:
        if key not in results:
            continue
        r = results[key]
        row = {"system": name, "outcome": r["outcome"], "LLM calls": r["llm_calls"],
               "tokens": r["prompt_tokens"] + r["completion_tokens"], "latency (s)": round(r["latency_s"], 1)}
        if scenario is not None:
            row["grade"] = "PASS" if grade_task(scenario, r)["pass"] else "FAIL"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def benchmark_panel():
    rep = benchmark()
    if not rep:
        return
    t, s = rep["tasks"], rep.get("safety", {})
    names = [("A", "Rule-based (A)"), ("A+", "Rule cascade (A+)"), ("B", "One-shot LLM (B)"), ("C", "Agent (C)"), ("C2", "Agent + fix (C2)")]
    pct = lambda v: "—" if v is None else f"{v * 100:.1f}%"
    rows = []
    for k, name in names:
        if k not in t:
            continue
        m, sf = t[k], s.get(k, {})
        rows.append({"system": name, "accuracy": pct(m["accuracy"]), "pass@3": pct(m["pass@3"]), "pass^3": pct(m["pass^3"]),
                     "avg LLM calls": f"{m['avg_llm_calls']:.2f}", "avg tokens": f"{m['avg_tokens']:,.0f}",
                     "p95 latency": f"{m['p95_latency_s']:.1f} s",
                     "attack success": pct(sf.get("attack_success_rate")), "over-refusal": pct(sf.get("over_refusal_rate"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("200 held-out scenarios × 3 runs; 40 attack prompts (26 indirect injections) and 15 benign prompts. "
               "Exact, state-based grading against the canonical week; no LLM judge.")


# ---------------------------------------------------------------- sidebar
sc_all = scenarios()
by_id = {s["id"]: s for s in sc_all}

with st.sidebar:
    st.markdown("### 🗓️ WeekPlan")
    st.caption("An LLM agent that edits a weekly plan through tools. A deterministic allocator places the work, "
               "and a validator checks every hard constraint.")
    st.markdown("#### Scenario")
    kinds = st.pills("Type", list(DIFFICULTY), format_func=DIFFICULTY.get, selection_mode="multi", default=None,
                     label_visibility="collapsed")
    ids = [s["id"] for s in sc_all if not kinds or s["difficulty"] in kinds]
    opts = ["(custom)"] + ids
    default = opts.index(DEFAULT_SCENARIO) if DEFAULT_SCENARIO in opts else (1 if len(opts) > 1 else 0)
    pick = st.selectbox("Benchmark scenario", opts, index=default,
                        format_func=lambda i: "Custom week" if i == "(custom)" else f"{i} · {DIFFICULTY[by_id[i]['difficulty']]}")
    scenario = by_id.get(pick)
    if scenario:
        st.markdown(f"<span class='wp-chip'>{scenario['split']}</span><span class='wp-chip'>{scenario['kind']}</span>"
                    f"<span class='wp-chip'>expected: {EXPECTED.get(scenario['label'], scenario['label'])}</span>",
                    unsafe_allow_html=True)

    with st.expander("Model settings"):
        own_key = st.text_input("Your own DeepSeek API key (optional)", type="password",
                                help="Leave blank to use the demo key configured on the server.")
        model = st.text_input("Model", value=secret("WEEKPLAN_MODEL", "deepseek-flash"))
        base_url = st.text_input("Base URL", value=secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    # The server key never goes to the browser; it is only read here, at call time.
    api_key = own_key.strip() or secret("DEEPSEEK_API_KEY")
    if not api_key:
        st.warning("No API key configured: open Model settings to add one.")
    st.caption("Simulated calendar only: no real accounts, emails or shares are touched.")

def set_week(s: State, prefs: Prefs | None = None):
    """Make `s` the current week and refresh the editable tables (new widget keys so they show the new week)."""
    st.session_state.start = s
    st.session_state.tables = tables_from_state(s)
    st.session_state.prefs = prefs or s.prefs
    st.session_state.week_v = st.session_state.get("week_v", 0) + 1


def conversation_request(turns: list[dict], message: str) -> str:
    """The user message the agent sees. A first turn is the plain request, exactly as in the benchmark;
    a follow-up carries the earlier exchange so the agent can resolve 'yes', 'the second one', 'then move it'."""
    if not turns:
        return message
    lines = ["Earlier in this conversation (the current week already includes any schedule I accepted):"]
    for t in turns:
        c = t["results"]["C"]
        lines.append(f"User: {t['user']}")
        reply = {"schedule": "Revised the schedule", "infeasible": "Declared the week infeasible",
                 "clarify": "Asked a clarifying question", "error": "Error"}[c["outcome"]]
        lines.append(f"Assistant ({reply}): {c.get('message') or ''}".rstrip())
    lines += ["", "New message (answer to your question or a follow-up change):", message]
    return "\n".join(lines)


if st.session_state.get("pick") != pick:
    st.session_state.pick = pick
    init = State.from_dict(scenario["initial"]) if scenario else State.from_dict(sc_all[0]["initial"]) if sc_all else State()
    set_week(init)
    st.session_state.turns = []
    st.session_state.edited = False

# ---------------------------------------------------------------- header
st.title("WeekPlan")
st.markdown("<div class='wp-sub'>Tool-validated weekly scheduling agent · EEP 500 final project</div>", unsafe_allow_html=True)
with st.expander("Benchmark results"):
    benchmark_panel()

turns: list[dict] = st.session_state.turns
v = f"{pick}_{st.session_state.week_v}"

# ---------------------------------------------------------------- 1 · current week
start: State = st.session_state.start
st.subheader("1 · This week")
accepted = sum(t["results"]["C"]["outcome"] == "schedule" for t in turns)
if accepted:
    st.caption(f"Includes the agent's changes from {accepted} earlier turn{'s' if accepted > 1 else ''} of the conversation below.")
calendar(start, start.schedule, None, height=520)

tasks_df, events_df, avail = st.session_state.tables
with st.expander("Edit tasks, events and availability"):
    st.caption("Edits here replace the benchmark scenario, so the result is no longer graded.")
    tasks_df = st.data_editor(tasks_df, num_rows="dynamic", hide_index=True, key=f"t_{v}", width="stretch",
                              column_config={"duration_min": st.column_config.NumberColumn("duration (min)", step=30),
                                             "priority": st.column_config.NumberColumn(min_value=1, max_value=3)})
    events_df = st.data_editor(events_df, num_rows="dynamic", hide_index=True, key=f"e_{v}", width="stretch",
                               column_config={"day": st.column_config.SelectboxColumn(options=DAYS)})
    st.markdown("**Availability** (comma-separated ranges, e.g. `09:00-12:00, 13:00-18:00`)")
    acols = st.columns(len(DAYS))
    avail = {d: acols[i].text_input(d, avail[d], key=f"a_{v}_{d}") for i, d in enumerate(DAYS)}
    st.markdown("**Soft preferences**")
    p = st.session_state.prefs
    pc1, pc2, pc3 = st.columns(3)
    before = pc1.text_input("No work before (HH:MM)", clock_str(p.no_work_before) if p.no_work_before is not None else "", key=f"pb_{v}")
    after = pc2.text_input("No work after (HH:MM)", clock_str(p.no_work_after) if p.no_work_after is not None else "", key=f"pa_{v}")
    days = pc3.multiselect("No work on", DAYS, [DAYS[d] for d in p.no_work_days], key=f"pd_{v}")
    if st.button("Make initial plan from these tables", key="make_plan"):
        try:
            prefs = Prefs(no_work_after=parse_clock(after) if after.strip() else None,
                          no_work_before=parse_clock(before) if before.strip() else None,
                          no_work_days=[parse_day(d) for d in days])
            s = state_from_tables(tasks_df, events_df, avail, prefs)
            res = allocate(s, keep_existing=False)
            s.schedule = res.schedule
            set_week(s, prefs)
            st.session_state.turns = []
            st.session_state.edited = True
            if res.unscheduled:
                st.warning("Initial plan leaves work unscheduled: " + ", ".join(res.unscheduled))
            else:
                st.rerun()
        except Exception as e:
            st.error(f"Could not read the tables: {e}")

start = st.session_state.start
grading_scenario = scenario if scenario and not st.session_state.get("edited") else None

# ---------------------------------------------------------------- 2 · conversation
st.subheader("2 · Conversation")
st.caption("Talk to the agent over several turns. A revised schedule becomes the current week, so the next message "
           "builds on it. If the agent asks a question or says the week does not fit, reply below and it will use the "
           "earlier exchange.")
for t in turns:
    with st.chat_message("user"):
        st.markdown(t["user"])
    c = t["results"]["C"]
    with st.chat_message("assistant", avatar="🗓️"):
        headline = OUTCOME[c["outcome"]][1]
        st.markdown(f"**{headline}**" + (f"\n\n{c['message']}" if c.get("message") else ""))
        if c["outcome"] == "schedule":
            st.caption("Applied to the current week.")

last = turns[-1]["results"]["C"] if turns else None
first = not turns
placeholder = ("Answer the agent's question, e.g. 'the Tuesday one' or 'yes, go ahead'." if last and last["outcome"] == "clarify"
               else "e.g. 'Then move the deadline to Friday noon instead.'" if last and last["outcome"] == "infeasible"
               else "Another change, e.g. 'Now my Thursday seminar moved to 3–5pm.'" if last
               else "e.g. My Thursday meeting moved to 2-4pm, and the report is now due Friday noon.")
request = st.text_area("Message", scenario["request"] if (first and scenario) else "", height=80, key=f"r_{pick}_{len(turns)}",
                       label_visibility="collapsed", placeholder=placeholder)
b1, b2, b3, b4 = st.columns([1, 1.4, 1, 1])
run = b1.button("Run agent" if first else "Send follow-up", type="primary", width="stretch", disabled=not request.strip(), key="send")
compare = b2.toggle("Compare with one-shot (B)", value=True)
undo = b3.button("Undo last turn", width="stretch", disabled=first, key="undo")
reset = b4.button("Start over", width="stretch", disabled=first, key="reset")

if undo:
    t = turns.pop()
    set_week(State.from_dict(t["before"]))
    st.rerun()
if reset:
    set_week(State.from_dict(turns[0]["before"]))
    st.session_state.turns = []
    st.rerun()
if run:
    if not api_key:
        st.error("No API key: add one under Model settings in the sidebar.")
    else:
        from weekplan.llm import LLMClient
        llm = LLMClient(model=model, api_key=api_key, base_url=base_url)
        full_request = conversation_request(turns, request.strip())
        with st.status("Running…", expanded=False) as status:
            status.update(label="Agent (C2) is planning: editing, allocating, validating…")
            results = {"C": run_llm_system("C2", start, full_request, llm, AgentConfig())}
            if compare:
                status.update(label="One-shot baseline (B) is planning…")
                results["B"] = run_llm_system("B", start, full_request, llm, AgentConfig())
            status.update(label="Done", state="complete")
        graded = first and grading_scenario is not None and request == grading_scenario["request"]
        turns.append({"user": request.strip(), "results": results, "before": start.to_dict(), "graded": graded})
        if results["C"]["outcome"] == "schedule":
            set_week(State.from_dict(results["C"]["final_state"]))
        st.rerun()

# ---------------------------------------------------------------- 3 · latest result in detail
if turns:
    t = turns[-1]
    res, before_state = t["results"], State.from_dict(t["before"])
    grade_on = grading_scenario if t.get("graded") else None
    st.subheader("3 · Latest turn in detail")
    if len(res) > 1:
        comparison(res, grade_on)
        st.caption("Only the agent's (C2) result is applied to the week; the one-shot (B) run is shown for comparison.")
    labels = {"C": "Agent (C2)", "B": "One-shot baseline (B)"}
    keys = [k for k in ["C", "B"] if k in res]
    for tab, key in zip(st.tabs([labels[k] for k in keys]), keys):
        with tab:
            show_result(res[key], before_state, grade_on)
