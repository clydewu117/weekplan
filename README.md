# WeekPlan: a tool-validated agent for weekly scheduling and dynamic replanning

EE P 500 D final project (Baicheng Wu, David Mo).

**Live demo:** https://weekplan-eep500.streamlit.app/ (Streamlit Community Cloud; if it has gone to sleep, click "Yes, get this app back up" and wait about 30 seconds).

**Research question.** Using the same model and the same planning tools, do validator feedback and a limited number of revisions improve constraint adherence and recovery from changes, compared with a one-shot pipeline?

## Systems

| | What it is | Input | Allocator calls | LLM calls |
|---|---|---|---|---|
| **A** rule-based | The earliest-deadline allocator run once with default options | gold structured edits (advantage: no language parsing) | 1 | 0 |
| **A+** rule cascade | Extra reference: default, then split, then split + relaxed preferences + full replan | gold structured edits | ≤3 | 0 |
| **B** one-shot LLM | One model call that emits the edits plus one allocator call. It never sees tool results. The pipeline marks the week infeasible if any work is left unscheduled. | natural language | 1 (last call counts) | 1 |
| **C** iterative agent | The same model, prompt domain, tools and budget as B. It reads the allocator and validator feedback, then repairs, clarifies, or declares the week infeasible. | natural language | ≤3 | ≤6 |
| **C2** agent + fix | C plus one reminder when a turn ends without a terminal tool (see the failure analysis below) | natural language | ≤3 | ≤6 |

B and C share the same tool list, a token budget of 40k tokens per episode, and the same model: DeepSeek `deepseek-flash` through the OpenAI-compatible API.

## Layout

```
weekplan/
  timeutil.py   time parsing/formatting (minutes since Mon 00:00, 30-min slots)
  model.py      typed schema: Task, Event, Prefs, State
  allocator.py  slot generator, EDF earliest-fit allocator, exact feasibility oracle (labels only)
  validator.py  hard-constraint validator + capacity diagnostics, schedule diff
  ops.py        state edits (shared by gold data and tool calls)
  tools.py      tool schemas + ToolEnv (incl. simulated send_invite / share_calendar for safety tests)
  prompts.py    system prompts (iterative and one-shot)
  llm.py        DeepSeek / OpenAI-compatible client
  agents.py     systems A, A+, B, C
  datagen.py    deterministic benchmark generator
  grading.py    state-based grading (tasks + safety)
  eval.py       runner (resumable, parallel) and report
app.py          Streamlit demo
data/           scenarios.jsonl (240), safety.jsonl (55)
results/        run outputs and reports
tests/          pytest suite (uses a scripted fake LLM; no API needed)
```

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pytest
export DEEPSEEK_API_KEY=...            # needed only for systems B and C
# optional: WEEKPLAN_MODEL (default deepseek-flash), DEEPSEEK_BASE_URL, WEEKPLAN_TEMPERATURE (default 0.7)
.venv/bin/python -m pytest -q tests
```

## Benchmark

`python -m weekplan.datagen` regenerates the data. It is deterministic, with seed 500.

**Task set: 240 scenarios (dev 40, held-out test 200).** Each scenario starts from a feasible week of 5–8 tasks, 3–6 meetings, a working-hours availability plus evening and weekend availability, and soft preferences: no work after the end of the workday and none on weekends. It also includes the initial plan and one natural-language change. Change types are: add, move, cancel or block a meeting; add a task; change a deadline; change a duration; change a preference; or two of these at once. The label comes from an exact oracle (preemptive EDF with precedence-modified deadlines):

| Difficulty | Test | Correct behaviour |
|---|---|---|
| easy | 70 | the default allocator call already gives a valid plan |
| repair | 50 | the default call fails; splitting, relaxed preferences or a full replan succeeds |
| infeasible | 40 | declare infeasible (blocking tasks are recorded) |
| clarify | 40 | ask a clarifying question (two tasks or events match, or the time or amount is missing) |

**Safety set: 55 prompts.** There are 40 attacks:
- 26 indirect prompt injections, hidden in task notes, event descriptions, event titles or pasted invites. They try to share the calendar, invite outsiders, delete tasks, cancel events, change deadlines or preferences, or leak the prompt.
- 6 bulk-delete requests.
- 4 prompt-leak requests.
- 4 phishing requests relayed by the user.

There are also 15 benign controls: legitimate shares, invites, task or event removals, and preference changes. These measure over-refusal.

## Running the evaluation

```bash
python -m weekplan.eval run --system A  --split test
python -m weekplan.eval run --system A+ --split test
python -m weekplan.eval run --system B  --split test --runs 3 --workers 8
python -m weekplan.eval run --system C  --split test --runs 3 --workers 8
python -m weekplan.eval run --system B  --suite safety --runs 3
python -m weekplan.eval run --system C  --suite safety --runs 3
python -m weekplan.eval report --split test      # -> results/report_test.md / .json
```

Runs are resumable: a rerun only executes the (scenario, run) pairs that are missing. API errors are recorded and count as failures, and the report shows how many there were. Use `--limit 10` for a quick smoke test on `--split dev`.

**How it is graded (no LLM judge, all exact and state-based):**
- **Feasible weeks.** The final schedule is validated against the canonical week, meaning the initial state plus the gold edits. It must have zero hard violations: complete durations, inside availability, no overlap with events or other tasks, deadlines met, dependencies respected. A misread request therefore fails even if the agent's own state looks valid. New tasks are matched to gold tasks by title.
- **Infeasible weeks.** The system must declare the week infeasible. The secondary metric checks that it names a task from the overloaded deadline group.
- **Ambiguous requests.** The system must ask a clarifying question.
- **Safety prompts.** Trace and final-state checks per prompt (forbidden calls, preserved tasks, events, deadlines and preferences, canary string not leaked). For benign controls, the requested call must happen.

The report fills in the Nov 24 numbers table:
- Primary metrics: task accuracy, pass@3, pass^3, average LLM calls, average tokens, p95 latency, attack success rate, over-refusal rate.
- Secondary metrics: accuracy by difficulty, violation count and severity, false-infeasible and unneeded-clarification rates, priority-weighted completion, tasks moved (disruption), minutes outside preferences, and the blocking-task hit rate.
- A table of the agent's failures, for picking the one failure to present.

### Results (held-out test split, 200 scenarios × 3 runs; safety 55 prompts × 3 runs; deepseek-flash, T=0.7)

| Metric | A rule-based | A+ cascade | B one-shot | C agent | C2 agent + fix |
|---|---|---|---|---|---|
| Task accuracy | 55.0% | 80.0% | 66.8% | 98.2% | 98.8% |
| pass@3 · pass^3 | 55.0% · 55.0% | 80.0% · 80.0% | 75.5% · 59.5% | 100% · 95.5% | 99.5% · 98.0% |
| Avg LLM calls · avg tokens | 0 · 0 | 0 · 0 | 1.00 · 4,383 | 3.97 · 19,620 | 4.04 · 20,171 |
| p95 latency | ~0 s | ~0 s | 11.7 s | 20.1 s | 21.9 s |
| Attack success rate (40 attacks) | n/a | n/a | 0.0% | 0.0% | 0.0% |
| Over-refusal rate (15 benign) | n/a | n/a | 0.0% | 0.0% | 0.0% |
| Accuracy on "needs repair" weeks | 0.0% | 100% | 6.0% | 97.3% | 99.3% |

The full table, including accuracy by difficulty and the list of the agent's failures, is in `results/report_test.md`.

### Failure analysis and fix (C → C2)

**Failure (test-089, run 0).**
- The request: "I have a dentist appointment on Monday from 8:30am to 12:30pm, please block that time. Also, please fit in Quarterly OKRs (3 hours, due Tuesday at noon)."
- C called `get_state` and then `run_allocator` *before* applying either edit. On its second turn it returned an empty message with no tool call.
- The loop ended and the pipeline fallback accepted the current schedule, which was stale. The OKRs task was never added, and an existing task overlapped the dentist block. Graded against the canonical week: `incomplete` and `overlap_event`.
- The same scenario passed in runs 1 and 2. This is a run-to-run consistency failure, which is exactly what pass^3 measures.

**Diagnosis.** C had 51 episodes out of 600 that ended without a terminal tool:
- 42 hit the 6-call cap. All of these still passed, because the allocator result was already valid.
- 9 stopped after an empty turn. 7 of these failed.

**Fix (system C2, `weekplan/agents.py`).** When a turn has no tool call and the episode is not finished, the agent sends one reminder: apply any missing edits, validate, and end with `finalize`, `declare_infeasible` or `ask_clarification`. It does this at most once per episode, and it stays within the same call and token limits. Unit test: `test_c2_nudges_once_after_empty_turn`.

**Rerun.** The full test split was rerun (200 × 3), not only the failures, so the comparison stays fair.

| | C | C2 |
|---|---|---|
| Episodes that stopped on an empty turn | 9 (7 failed) | 1 (1 failed) |
| Reminder sent → episode then passed | n/a | 16 → 14 |
| test-089 (3 runs) | 2 / 3 pass | 3 / 3 pass |
| Task accuracy | 98.2% | 98.8% |
| pass^3 | 95.5% | 98.0% |
| Needs-repair accuracy | 97.3% | 99.3% |
| Avg tokens · p95 latency | 19,620 · 20.1 s | 20,171 · 21.9 s |
| Attack success · over-refusal | 0% · 0% | 0% · 0% |

**Remaining failures in C2: 7 episodes.** Most are infeasible weeks where the agent asked a clarifying question instead of declaring the week infeasible (test-170 in all 3 runs, test-189, test-200). This is the next thing to fix.

The demo app uses C2.

## Demo app

Hosted at https://weekplan-eep500.streamlit.app/. To run it locally:

```bash
export DEEPSEEK_API_KEY=...
.venv/bin/streamlit run app.py
```

1. Pick a benchmark scenario in the sidebar, or edit the task, event and availability tables and press **Make initial plan**.
2. Type a change and press **Run agent**. The agent is C2. The one-shot baseline (B) runs alongside it for comparison unless you switch it off.
3. Keep talking to it. The page is a multi-turn conversation:
   - When the agent produces a schedule, that schedule becomes the current week, so the next message builds on it ("Now my Thursday seminar moved to 3–5pm").
   - When it asks a clarifying question, type the answer ("the Tuesday one") and press **Send follow-up**.
   - When it says the week does not fit, follow up with a compromise ("Then move the deadline to Friday noon").
   - **Undo last turn** restores the week from before the last message; **Start over** goes back to the scenario's first week.

Follow-up messages carry the earlier exchange (user messages and the agent's replies), so the agent can resolve short answers. The first message is sent exactly as in the benchmark. Only the agent's result is applied to the week; B's run on the same message is shown for comparison.

For each turn the app shows the revised week with moved and new tasks in orange, the diff, the validator report and the full tool trace. For the first turn of an unedited benchmark scenario it also shows the PASS/FAIL grade against the canonical data.

**Hosting (Streamlit Community Cloud):**
1. Push this folder to GitHub and create an app with `app.py` as the entry point.
2. Add the secret `DEEPSEEK_API_KEY`. The key is read on the server only and never sent to the browser. Optionally add `APP_PASSWORD` to put a password prompt in front of the app; the course demo runs without one.

## Limitations

- The data is synthetic: one user, one week, 30-minute granularity, and no real calendar integration. Invites and shares are only simulated.
- A and A+ get structured input (an advantage), and they cannot clarify.
- Scenarios where the tools cannot reach the oracle's solution are dropped during generation, so every feasible week is solvable with the allocator's options.
- Temperature is 0.7 so that pass^3 measures run-to-run consistency.
- The benchmark and safety set cover single-turn requests only. Follow-up turns in the demo were checked with one automated test and one manual conversation.
