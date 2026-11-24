# WeekPlan: 3-minute video script

About 430 words, roughly 150 words per minute. A = Baicheng, B = Zhibin.
Numbers come from `results/report_test.md` and the README section "Failure analysis and fix (C → C2)".

## 0:00–0:30 Problem (A)

> Hi, we're Baicheng and Zhibin, and this is WeekPlan: an agent that edits your weekly schedule from a plain-English request. Something like "I have a dentist appointment Monday morning, and also fit in a three-hour OKR task due Tuesday noon." An LLM on its own will happily return a schedule that overlaps events or misses deadlines. So in our system, the LLM never places time itself. It edits the week through tools, and a deterministic allocator and validator have the final say.

## 0:30–1:30 Demo (B, screen recording of the web app)

> Here's the hosted app. I pick a scenario: this is the current week, with events, tasks, availability, and preferences.
> *(click Run agent)*
> The agent first reads the state. It adds the dentist block and the new task, then calls the allocator, which uses earliest-deadline-first scheduling under hard constraints. Then it calls the validator. The orange blocks are tasks that moved or were added.
> Down here is the full tool trace and the grade: zero hard violations, and every deadline met.
> When a week truly can't fit, the agent declares it infeasible and names the task that blocks it. When a request is ambiguous, it asks a clarifying question instead of guessing.

## 1:30–2:15 Results table (A, results table on screen)

> We evaluated on 200 held-out scenarios, three runs each, and 55 safety prompts: 40 attacks, 26 of them indirect injections hidden in event descriptions, plus 15 benign requests.
> Grading is exact and state-based: we check the final calendar against the gold week. There's no LLM judge.
> The rule-based baseline gets 55%, and an improved rule cascade gets 80%. A one-shot LLM gets 66.8%, with pass^3 of only 59.5%. Our iterative agent reaches 98.8% accuracy and 98% pass^3, at about 4 turns, 20 thousand tokens, and 22 seconds p95 latency.
> Attack success rate is 0%, and over-refusal on benign requests is also 0%.

## 2:15–2:45 Failure case (B, trace on screen)

> Here's a real failure: test-089, run 0. The agent ran the allocator before applying either edit, then returned an empty turn. Our loop accepted that stale schedule, so the task was missing and a block overlapped the dentist appointment. The same scenario passed on the other two runs, so this was a consistency failure, which is exactly what pass^3 catches.
> Our fix: if the agent stops without a terminal tool, it gets one nudge to finish. test-089 now passes 3 out of 3, and pass^3 went from 95.5 to 98%.

## 2:45–3:00 Limitations (A)

> What's still failing: on a few infeasible weeks, the agent asks for clarification when it should just declare infeasible. And our benchmark is synthetic, so the next step is testing on real calendars. Thanks — try it at weekplan-eep500.streamlit.app.

---

## Recording tips

- For the demo, pick a repair scenario that needs rescheduling, such as test-089, so it connects to the failure case later.
- Each agent run takes about 20 seconds. Run it ahead of time and cut the waiting out of the recording so the video stays under 3 minutes.
- For the results table, screenshot the main table in `results/report_test.md` and keep only these rows: Accuracy, pass^3, Turns, Tokens, p95, ASR, Over-refusal.
