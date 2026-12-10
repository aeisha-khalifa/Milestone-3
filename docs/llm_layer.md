# LLM layer (Part 3)

The language model only **verbalises** what the knowledge graph returned. The Cypher template (Part 2) retrieves rows;
`src/llm.py` turns them into an answer. If no rows come back, no model is called and the user gets
"The knowledge graph has no data for that question."

## Files
| File | Purpose |
|---|---|
| `src/llm.py` | prompts (Persona / Context / Task, zero- and few-shot), the Groq call, the fallback, `generate_answer`, `explain_prediction` |
| `src/turn_log.py` | one JSON line per model answer in `logs/turns.jsonl` (git-ignored) |
| `evaluation/run_llm_eval.py` | main evaluation: correctness, faithfulness, out-of-scope, explanation fidelity, latency, tokens |
| `evaluation/hard_eval.py` | 18 harder questions (arithmetic, runner-up, unanswerable) |
| `evaluation/validate_scorer.py` | injects known errors to measure what the scorer can and cannot catch |
| `evaluation/qualitative_sheet.py` | 40-item fluency / causal-wording sheet for two raters |
| `evaluation/make_fixtures.py` | rebuilds `evaluation/fixtures/qa_context.json` from Part 2's live templates (full rows) |
| `evaluation/results_llm/` | raw calls (`calls.jsonl`), `summary.md`, `per_item.csv` per run; `scorer_validation.md` |
| `evaluation/hand_check.md` | answers read by hand against their rows |

## Models (all on the free Groq tier, temperature 0)
`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (`llm.MODELS`). The key is read from `GROQ_API_KEY`
in `.env`, which is git-ignored.

## Using it from the app
```python
from src import llm
from src.turn_log import log_answers

retrieval = retrieve(...)                       # Part 2: the WHOLE dict (needs template, description, scope, rows)
results = llm.generate_answers(question, intent, entities, retrieval, chosen_models, style="zero")
                                                # one or two models in parallel, same context, retries=2 (fast failure)
for r in results:
    if r["error"]:                              # exactly "API connection error"
        show(r["error"])                        # the UI shows only this text ...
        show(r["answer"])                       # ... and r["answer"] holds a plain reading of the retrieved rows
    else:
        show(r["answer"])
log_answers(question, intent, entities, retrieval, results, session_id=sid)
```
Follow-ups: pass a standalone question when the pipeline can rewrite one ("How many races did Hamilton win in 2020?").
If it cannot, pass the user's latest message as `question` and the earlier question as `follow_up_of=...`; the prompt then
tells the model that the extracted entities already include the change. Without `follow_up_of` the prompt is unchanged.
(`src/pipeline.py` and `src/safe_backend.py` already do this.)

`generate_answer` never raises. Result keys: `model, answer, status ("success" | "error" | "no_data"), error,
error_detail, prompt, prompt_version, latency, input_tokens, output_tokens`.

Prediction explanation: `llm.explain_prediction(explanation_context(run_prediction(...)), model, style)` returns the same
result dict. It uses `src.predictor.build_explanation_prompt` and `fallback_explanation` when they are importable.

Style: `"zero"` is the default (and the recommended setting) (about 40 % fewer input tokens, similar quality); `"few"` adds worked examples.

## Prompt versions
`v1` = first prompt (baseline). `v2` = deployed: fenced examples with a clear "CONTEXT TO ANSWER NOW" marker, plain text,
no unit conversion, no causal wording, an explicit rule block for explanations. `PROMPT_VERSION` (env var) selects it.

## Running the evaluation
```
python evaluation/run_llm_eval.py --tag improved                 # ~310 calls, resumable, skips a model whose daily quota is spent
python evaluation/run_llm_eval.py --tag improved --report-only   # rescore saved answers, no API calls
python evaluation/hard_eval.py --selftest                        # free
python evaluation/hard_eval.py --run --tag hard
python evaluation/validate_scorer.py                             # free
python evaluation/qualitative_sheet.py --style zero --tags improved
python evaluation/qualitative_report.py --sheet evaluation/results_llm/qualitative_sheet_scored.csv --out evaluation/results_llm/qualitative_summary.md   # summarise the scored sheet
```
Groq's free tier allows about 200k tokens per day per model (per organisation); the harness stops and tells you when a
model's quota is used up, and a rerun resumes where it stopped.

## Known limits
* The evaluation scorer detects unsupported digits, capitalised names, number words and swapped numbers; it does not see a
  false claim written in lowercase words, wrong reasoning or a confused answer (`results_llm/scorer_validation.md`).
* The main QA set is easy (every model reaches about 100 %); the hard set separates the models.
* Fixtures are a snapshot of Part 2's templates; regenerate them with `make_fixtures.py` if the templates change.
* One run per cell, small samples (8 explanations per model and style).
* The API client is created once per process: after changing `GROQ_API_KEY` in `.env`, restart the app.
* `results_llm/baseline/summary_scorer_v1.md` is the baseline summary under the first, weaker scorer; `summary.md` is the current one.
* The explanation prompt evaluated here is `llm._local_explanation_prompt`. When Part 2's `predictor.build_explanation_prompt` is merged it is used instead, so re-run the explanation task (`run_llm_eval.py --tasks explain`) after the merge.
* Out-of-scope rows in the qualitative sheet are a refusal probe (the model is handed unrelated rows); in the app these questions are refused before any model call.

## Logging a prediction turn
`turn_log.log_turn({"turn_type": "prediction", "session_id": sid, "message": ..., "entities": <feature values>, "rows": <facts>, "prompt": r["prompt"], "answer": r["answer"], "model": r["model"], "status": r["status"], "error": r["error"], "latency_s": r["latency"], "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]})`
