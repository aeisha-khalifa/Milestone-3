# LLM evaluation: main_arith

Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.
Out-of-scope = share of unanswerable questions where the model says the context is insufficient (the pipeline itself refuses these before any model call; this probes the model if one slips through).
Expl. fidelity = share of the top local-contribution features the explanation names.

| Model | Style | Correct % | Faithful % | Says 'insufficient' on out-of-scope % | Expl. fidelity % | Expl. faithful % | Expl. sign errors % | Expl. % converted | Expl. causal wording % | Latency s | In tok | Out tok | API errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | zero | 97.2 | 100.0 | - | - | - | - | - | - | 0.71 | 615.1 | 87.0 | 0 |
| openai/gpt-oss-20b | zero | 100.0 | 100.0 | - | - | - | - | - | - | 0.41 | 615.1 | 98.7 | 0 |
| qwen/qwen3.8-27b | zero | 100.0 | 100.0 | - | - | - | - | - | - | 0.58 | 587.6 | 58.3 | 0 |
