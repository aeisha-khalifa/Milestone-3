# LLM evaluation: improved

Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.
Out-of-scope = share of unanswerable questions where the model says the context is insufficient (the pipeline itself refuses these before any model call; this probes the model if one slips through).
Expl. fidelity = share of the top local-contribution features the explanation names.

| Model | Style | Correct % | Faithful % | Says 'insufficient' on out-of-scope % | Expl. fidelity % | Expl. faithful % | Expl. sign errors % | Expl. % converted | Expl. causal wording % | Latency s | In tok | Out tok | API errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | few | 100.0 | 100.0 | 100.0 | 82.1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.94 | 1272.6 | 102.0 | 0 |
| openai/gpt-oss-120b | zero | 100.0 | 97.4 | 100.0 | 82.1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.64 | 784.1 | 112.8 | 0 |
| openai/gpt-oss-20b | few | 100.0 | 100.0 | 100.0 | 82.1 | 100.0 | 0.0 | 0.0 | 12.5 | 0.98 | 1272.6 | 112.2 | 0 |
| openai/gpt-oss-20b | zero | 100.0 | 100.0 | 100.0 | 93.3 | 100.0 | 0.0 | 0.0 | 0.0 | 0.52 | 784.1 | 101.6 | 0 |
| qwen/qwen3.8-27b | few | 100.0 | 100.0 | 100.0 | 86.7 | 100.0 | 0.0 | 0.0 | 0.0 | 1.18 | 1325.4 | 100.1 | 0 |
| qwen/qwen3.8-27b | zero | 100.0 | 100.0 | 100.0 | 90.4 | 100.0 | 0.0 | 0.0 | 0.0 | 0.67 | 797.6 | 96.8 | 0 |
