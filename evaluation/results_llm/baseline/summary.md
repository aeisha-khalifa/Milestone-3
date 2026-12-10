# LLM evaluation: baseline

Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.
Out-of-scope = share of unanswerable questions where the model says the context is insufficient (the pipeline itself refuses these before any model call; this probes the model if one slips through).
Expl. fidelity = share of the top local-contribution features the explanation names.

| Model | Style | Correct % | Faithful % | Says 'insufficient' on out-of-scope % | Expl. fidelity % | Expl. faithful % | Expl. sign errors % | Expl. % converted | Expl. causal wording % | Latency s | In tok | Out tok | API errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | few | 94.4 | 100.0 | 100.0 | 86.2 | 87.5 | 12.5 | 25.0 | 12.5 | 0.83 | 1139.4 | 124.7 | 0 |
| openai/gpt-oss-120b | zero | 97.2 | 97.4 | 100.0 | 79.2 | 100.0 | 12.5 | 12.5 | 25.0 | 0.79 | 672.9 | 119.6 | 0 |
| openai/gpt-oss-20b | few | 100.0 | 100.0 | 100.0 | 64.2 | 100.0 | 37.5 | 0.0 | 0.0 | 0.72 | 1139.4 | 119.0 | 0 |
| openai/gpt-oss-20b | zero | 100.0 | 100.0 | 100.0 | 77.1 | 100.0 | 25.0 | 0.0 | 12.5 | 0.53 | 672.9 | 124.5 | 0 |
| qwen/qwen3.8-27b | few | 100.0 | 100.0 | 100.0 | 84.2 | 100.0 | 12.5 | 0.0 | 0.0 | 0.99 | 1187.9 | 94.6 | 0 |
| qwen/qwen3.8-27b | zero | 100.0 | 100.0 | 100.0 | 88.3 | 100.0 | 12.5 | 0.0 | 12.5 | 1.30 | 682.1 | 94.3 | 0 |
