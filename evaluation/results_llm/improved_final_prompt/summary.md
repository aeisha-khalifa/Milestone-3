# LLM evaluation: improved_final_prompt

Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.
Out-of-scope = share of unanswerable questions where the model says the context is insufficient (the pipeline itself refuses these before any model call; this probes the model if one slips through).
Expl. fidelity = share of the top local-contribution features the explanation names.

| Model | Style | Correct % | Faithful % | Says 'insufficient' on out-of-scope % | Expl. fidelity % | Expl. faithful % | Expl. sign errors % | Expl. % converted | Expl. causal wording % | Latency s | In tok | Out tok | API errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | few | - | - | - | 78.3 | 100.0 | 0.0 | 0.0 | 25.0 | 1.94 | 2279.8 | 468.5 | 0 |
| openai/gpt-oss-120b | zero | - | - | - | 82.1 | 87.5 | 0.0 | 0.0 | 0.0 | 1.99 | 2074.8 | 523.8 | 0 |
| openai/gpt-oss-20b | few | - | - | - | 87.1 | 100.0 | 0.0 | 0.0 | 25.0 | 0.95 | 2279.8 | 206.5 | 0 |
| openai/gpt-oss-20b | zero | - | - | - | 88.3 | 100.0 | 0.0 | 0.0 | 0.0 | 0.88 | 2074.8 | 214.4 | 0 |
| qwen/qwen3.8-27b | few | - | - | - | 82.1 | 100.0 | 0.0 | 0.0 | 0.0 | 1.57 | 2540.5 | 353.0 | 0 |
| qwen/qwen3.8-27b | zero | - | - | - | 86.2 | 100.0 | 0.0 | 0.0 | 25.0 | 1.54 | 2327.5 | 330.5 | 0 |
