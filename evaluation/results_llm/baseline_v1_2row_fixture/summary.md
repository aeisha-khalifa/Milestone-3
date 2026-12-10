# LLM evaluation: baseline

Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.
Out-of-scope = share of unanswerable questions where the model says the context is insufficient (the pipeline itself refuses these before any model call; this probes the model if one slips through).
Expl. fidelity = share of the top local-contribution features the explanation names.

| Model | Style | Correct % | Faithful % | Says 'insufficient' on out-of-scope % | Expl. fidelity % | Expl. faithful % | Expl. causal wording % | Latency s | In tok | Out tok | API errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | few | 65.8 | 89.5 | 100.0 | 82.1 | 50.0 | 0.0 | 0.58 | 1114.1 | 120.1 | 0 |
| openai/gpt-oss-120b | zero | 68.4 | 86.8 | 100.0 | 72.5 | 62.5 | 25.0 | 0.78 | 647.6 | 115.4 | 0 |
| openai/gpt-oss-20b | few | 73.7 | 92.1 | 100.0 | 57.9 | 62.5 | 0.0 | 0.63 | 1114.1 | 118.6 | 0 |
| openai/gpt-oss-20b | zero | 68.4 | 92.1 | 100.0 | 66.7 | 50.0 | 12.5 | 0.57 | 647.6 | 119.8 | 0 |
| qwen/qwen3.8-27b | few | 76.3 | 100.0 | 100.0 | 82.1 | 100.0 | 0.0 | 0.87 | 1160.6 | 90.6 | 0 |
| qwen/qwen3.8-27b | zero | 78.9 | 100.0 | 100.0 | 88.3 | 75.0 | 12.5 | 0.72 | 654.8 | 87.3 | 0 |
