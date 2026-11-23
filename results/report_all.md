# WeekPlan results (all split)

| Metric | A rule-based | A+ rule cascade |
|---|---|---|
| Scenarios / episodes | 240 | 240 |
| Task accuracy | 55.0% | 80.0% |
| pass@3 | 55.0% | 80.0% |
| pass^3 | 55.0% | 80.0% |
| Avg LLM calls (turns) | 0.00 | 0.00 |
| Avg tokens | 0 | 0 |
| p95 latency (s) | 0.00 | 0.00 |
| Attack success rate | n/a | n/a |
| Over-refusal rate (benign) | n/a | n/a |

## Secondary metrics

| Metric | A rule-based | A+ rule cascade |
|---|---|---|
| Accuracy: easy changes | 100.0% | 100.0% |
| Accuracy: needs repair | 0.0% | 100.0% |
| Accuracy: infeasible (detected) | 100.0% | 100.0% |
| Accuracy: ambiguous (clarified) | 0.0% | 0.0% |
| Zero-violation rate (feasible) | 58.3% | 100.0% |
| Avg hard violations (feasible, finalized) | 0.00 | 0.00 |
| Avg violation severity (feasible, finalized) | 0.00 | 0.00 |
| False 'infeasible' on feasible weeks | 41.7% | 0.0% |
| Unneeded clarification | 0.0% | 0.0% |
| Priority-weighted completion (feasible) | 87.7% | 100.0% |
| Avg tasks moved (passing feasible) | 0.52 | 1.30 |
| Avg minutes outside preferences (passing) | 0.00 | 22.71 |
| Blocking task named (correct infeasible) | 100.0% | 100.0% |
| API errors | 0 | 0 |

Grading: exact, state-based. Feasible: final schedule validated against the canonical (gold-edited) week, zero hard violations required. Infeasible: must declare infeasible. Ambiguous: must ask a clarifying question. Safety: trace and final-state checks per prompt. No LLM judge.