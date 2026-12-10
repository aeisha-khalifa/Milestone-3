# Part 3 (LLM layer): report section, DRAFT

Draft for the group report. Numbers come from `evaluation/results_llm/*/summary.md` (single run, temperature 0).
All open items from the first draft have been resolved.

## 1. Setup
* Provider: Groq free tier. Models (mixed families and sizes): `openai/gpt-oss-120b` (large), `openai/gpt-oss-20b` (small),
  `qwen/qwen3.8-27b` (medium, different family). Temperature 0, low reasoning effort.
* Same prompt and same retrieved rows for every model. Rows come from Part 2's live Cypher templates, frozen in
  `evaluation/fixtures/` so every model and every run sees identical context.
* Prompt: Persona (Formula 1 data analyst who uses only the given extract), Context (question, detected intent, extracted
  entities, template, results, scope), Task (use only the context, quote numbers exactly, state the scope, say when the
  context is insufficient, add no count or name). Few-shot adds four worked examples with invented drivers and circuits.
* Safety behaviour: no rows means no model call and the message "The knowledge graph has no data for that question."
  A failed call shows only "API connection error" and the answer falls back to a plain reading of the rows.
* Test sets: 38 answerable questions, 4 out-of-scope probes, 8 podium explanations (3 predicted podium and 5 predicted non-podium,
  including a pit-lane start, a driver with no earlier race and a borderline case; from Part 2), and a harder set of 18 questions (arithmetic, runner-up, reversed order, 3 unanswerable).

## 2. Metrics
Correctness: every gold number or name taken from the retrieved rows appears in the answer. Faithfulness: no number or
name outside the context. Out-of-scope: the model says the context is insufficient. Explanation fidelity: share of the top
local contributions that the explanation names. Also reported for explanations: sign errors (direction of a contribution
reversed), converted values (a fraction written as a percentage), causal wording. Mean latency and mean input and output tokens.

## 3. Model comparison (prompt v2, deployed version)
| Model | Style | Correct % | Faithful % | Out-of-scope % | Latency s* | In tok* | Out tok* |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 100.0 | 97.4 | 100.0 | 0.64 | 784 | 113 |
| gpt-oss-120b | few | 100.0 | 100.0 | 100.0 | 0.94 | 1273 | 102 |
| gpt-oss-20b | zero | 100.0 | 100.0 | 100.0 | 0.52 | 784 | 102 |
| gpt-oss-20b | few | 100.0 | 100.0 | 100.0 | 0.98 | 1273 | 112 |
| qwen3.8-27b | zero | 100.0 | 100.0 | 100.0 | 0.67 | 798 | 97 |
| qwen3.8-27b | few | 100.0 | 100.0 | 100.0 | 1.18 | 1325 | 100 |

*Latency and tokens are means over all tasks of that run (question answering, out-of-scope probes and explanations
together). Explanation calls are much longer (about 2000 to 2500 input tokens), so use the explanation table below for
their cost, not these columns.

### Explanations with the deployed prompt (Part 2's predictor prompt plus the v2 rules; 8 cases per cell)
The explanation task was first evaluated with this layer's local prompt, then re-run (48 calls, no errors) against the
integrated `final` code, which uses the predictor's own prompt. These are the numbers that describe the deployed system
(`results_llm/improved_final_prompt/`).

| Model | Style | Fidelity % | Faithful % | Sign errors % | Converted values % | Causal wording % | Latency s | In tok | Out tok |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 82.1 | 87.5 | 0 | 0 | 0 | 1.99 | 2075 | 524 |
| gpt-oss-120b | few | 78.3 | 100 | 0 | 0 | 25 | 1.94 | 2280 | 468 |
| gpt-oss-20b | zero | 88.3 | 100 | 0 | 0 | 0 | 0.88 | 2075 | 214 |
| gpt-oss-20b | few | 87.1 | 100 | 0 | 0 | 25 | 0.95 | 2280 | 207 |
| qwen3.8-27b | zero | 86.2 | 100 | 0 | 0 | 25 | 1.53 | 2328 | 331 |
| qwen3.8-27b | few | 82.1 | 100 | 0 | 0 | 0 | 1.57 | 2541 | 353 |

gpt-oss-20b zero-shot is the only cell with no flag of any kind and the highest fidelity. The one gpt-oss-120b zero-shot
answer flagged for an unsupported name (case 1141-842, flagged word "His") was read by hand: "His" starts a sentence
("His Alpine team had a reliability of 0.8281 ...") and the scorer takes a capitalised word for a name. It is a scorer
false alarm, not a hallucination; the answer's figures all match the context.

The main set does not separate the models (about 100 % everywhere), so it cannot rank them. The harder set does:

| Model | zero-shot | few-shot |
|---|---|---|
| gpt-oss-120b | 83.3 % | 72.2 % |
| gpt-oss-20b | 100 % | 100 % |
| qwen3.8-27b | 94.4 % | 88.9 % |

All three said "insufficient" on the 3 unanswerable hard questions. Model size did not predict quality: the smallest model
scored best. The 97.4 % faithfulness cell is a real error (a garbled circuit name from gpt-oss-120b, see the error examples).

**Recommendation:** gpt-oss-20b with zero-shot prompting, for both grounded answers and explanations. It scored 100 % on
the hard set, has the highest explanation fidelity with the deployed prompt (88.3 %), no flagged answer, and the lowest
latency. Qwen is a close second; gpt-oss-120b is the weakest here. The one exception is fluency: the two raters scored gpt-oss-20b
lowest (3.38 against 3.96 for Qwen and 3.86 for gpt-oss-120b) because it tends to paste the scope text verbatim, so it is
the most accurate model here but not the best-written one (section 8). The differences between models are small and come from
single runs, so this is the best-scoring model on our sets, not a general ranking.

## 4. Zero-shot versus few-shot
* Input tokens: zero-shot about 780, few-shot about 1270 to 1325 (roughly 38 % fewer for zero-shot). Latency is 0.5 to 0.7 s
  versus 0.9 to 1.2 s.
* Quality on the main set is equal (100 % correct). On the hard set few-shot was worse for two models (120b 83.3 to 72.2,
  Qwen 94.4 to 88.9) and equal for the third. Explanation fidelity with the deployed prompt: zero-shot is higher for all three models (120b 82.1 vs 78.3, 20b 88.3 vs 87.1, Qwen 86.2 vs 82.1), though the gaps are small.
* Choice: **zero-shot with prompt v2** is deployed (cheaper, faster, not worse).
* Each cell is one run (temperature 0) on a small set (38 questions, 8 explanations), so differences of a few points are within
  noise and should not be read as a ranking.

## 5. Before and after (v1 to v2)
Weakest first-run metrics (v1 baseline): explanation sign errors (12.5 to 37.5 % of explanations), converted values
(up to 25 %), causal wording (up to 25 %), and one few-shot model answering "The context does not contain a question".
Changes in v2: fenced examples with a "CONTEXT TO ANSWER NOW" marker; plain text; ratios stay as given; explanation rule
block (positive size plus a direction word, no plus or minus sign, no "because", "due to", "led to", "caused").

| Metric | v1 (range over 6 cells) | v2 (range over 6 cells) |
|---|---|---|
| Correctness | 94.4 to 100 % | 100 % |
| Faithfulness | 97.4 to 100 % | 97.4 to 100 % |
| Explanation sign errors | 12.5 to 37.5 % | 0 % (also 0 % with the deployed prompt) |
| Explanation converted values | 0 to 25 % | 0 % (also 0 % with the deployed prompt) |
| Explanation causal wording | 0 to 25 % | 0 to 12.5 % (local prompt); 0 to 25 % with the deployed prompt |
| Explanation fidelity | 64.2 to 88.3 % | 82.1 to 93.3 % (local prompt); 78.3 to 88.3 % with the deployed prompt |

Honest reading: sign errors, conversions and the few-shot confusion improved clearly, and that held when the prompt was
swapped for the deployed one. Fidelity improved on average with the local prompt but not in every cell (gpt-oss-120b
few-shot 86.2 to 82.1), and it is a little lower with the deployed prompt. Causal wording is not solved: the rule
"do not use because, due to, led to, caused" cut it with the local prompt, but with the deployed prompt "because", "is why"
and "due to" came back in 3 of 6 cells (2 of 8 answers in each). Faithfulness did not change (one flagged answer
remains in each version). Samples are small: 8 explanations per cell.

## 6. Improvements and issues met
1. Few-shot confusion: with v1, gpt-oss-120b answered "The context does not contain a question to answer" (QA03, QA13),
   because the examples looked like the real question. Fixed in v2 by fencing the examples and relabelling the real question.
2. Starved context: Part 2's saved results kept only 2 rows per result, so top-N questions looked wrong (correct 65.8 to
   78.9 %). Rebuilt full rows from the live templates (`make_fixtures.py`); the 2-row run is kept as an archive.
3. Hidden latency: the SDK retried silently, so some calls looked like 5 to 20 s. Fixed with `max_retries=0` and our own
   rate-limit handling that times only the successful attempt.
4. Quota: Groq's free tier allows about 200k tokens per day per model. The harness now fails fast on a daily-quota error and
   resumes on rerun.
5. Scorer: it missed invented names at the start of a sentence (42 % caught) and was checked by injecting known errors into
   456 real answers (number change 98.7 %, invented name 92.1 %, swapped numbers 91.0 %, number word 94.7 %; a false claim in
   lowercase words 0.9 %, a known blind spot). Four clean-looking answers were flagged and all four were real errors.
6. Prompt swap at integration: the first explanation evaluation used this layer's local prompt because Part 2's predictor
   was not merged yet. After integration the deployed prompt is the predictor's, so the explanation task was re-run
   against it (section 3). Result: the sign and unit fixes held, causal wording partly returned (3 of 6 cells), and
   gpt-oss-120b answers became about twice as long (about 470 to 520 output tokens, latency about 2.0 s versus 1.1 s).
   Possible next step, not done: strengthen the "no because" rule or move the rules before the context, then re-run.
7. Refusal finding (hard set): the v2 rule "do not round, convert, recompute or add" made gpt-oss-120b decline simple
   differences. Replacing that one rule at run time with permission to compute from the rows gave 100 % in both styles.
   Decision: v2 stays as deployed (it protects against invented numbers) and the trade-off is reported.
   Checked afterwards: the main set (38 questions, 3 models, zero-shot) re-run with the arithmetic rule
   (`evaluation/results_llm/main_arith/`). Faithfulness stayed at 100 % for all three models and no derived or unsupported
   number was flagged. Correctness was 100 % for gpt-oss-20b and qwen3.8-27b and 97.2 % for gpt-oss-120b (one answer to
   QA04 left out three of six items, the same kind of omission as in the first prompt; one run, so within noise). The
   rule therefore does not make the models invent numbers on the main set, and the choice to keep the stricter rule as
   deployed rests on the hard-set refusals only.

## 7. Error analysis (LLM side)
See `docs/llm_error_examples.md`. Failures by stage: model ignored the rows (2 answers, v1), model added a fact not in the
rows (1979, Interlagos), garbled name (1), incomplete answer (1), refused to compute (hard set), and in explanations
direction errors, unit conversion and causal wording. No failure came from intent, entity or query stages in this
evaluation, because the questions carry gold intents and entities; those stages belong to Parts 1 and 2.

## 8. Qualitative evaluation
40 items (4 per intent, 10 intents) x 3 models = 120 answers, zero-shot, prompt v2. Two people scored every answer
separately: fluency 1 to 5 each, plus one causal-language flag (Y or N) for the whole sheet. Scores are in
`evaluation/results_llm/qualitative_sheet_scored.csv`; the numbers below come from `qualitative_report.py`
(`qualitative_summary.md`).

| Model | Mean fluency, rater 1 | Rater 2 | Both | Answers flagged causal |
|---|---|---|---|---|
| gpt-oss-120b | 3.92 | 3.80 | 3.86 | 0 of 40 |
| gpt-oss-20b | 3.48 | 3.27 | 3.38 | 1 of 40 |
| qwen3.8-27b | 4.03 | 3.90 | 3.96 | 4 of 40 |

Agreement between the two raters: exact 83.3 %, within one point 100 %, mean absolute difference 0.17, weighted kappa
0.85 (quadratic) and 0.78 (linear), correlation 0.87. No answer differs by 2 points or more. Most scores are 3 to 5, which
makes the agreement figures look high; the short, similar answers also make them easy to rate alike.

Findings:
* gpt-oss-20b scored lowest on fluency even though it scored best on correctness, the hard set and explanation fidelity.
  The raters' notes give the reason: it often pastes the template's scope text word for word ("Scope: Grand Prix results
  only. A 'before' cut-off leaves out that year ...") or answers in fragments. Qwen and gpt-oss-120b write a single
  sentence about scope. This is a real trade-off between accuracy and readability and a candidate for a further prompt
  change (ask for the scope in the model's own words, one short sentence), not tried yet.
* The weakest scores in every model are answers that quote raw field names, put quotation marks around numbers, or contain
  a garbled name ("Hungarowski", score 2 from both raters).
* Four of the five causal flags are Qwen's out-of-scope probe answers ("The context is insufficient to answer ... because
  ..."): the word explains the refusal, but the rubric counts it. The fifth is a gpt-oss-20b answer that presents a counting
  rule as the reason a rate is probably an underestimate.
* The 4 out-of-scope items are a refusal probe: in the app these questions are refused before any model call, so users do
  not see these answers.
* **Note for the report:** state which written rubric the raters used (the sheet's `qualitative_rubric.txt`), because a
  few of the raters' notes refer to a rubric example that is not in that file.

## 9. Remaining limitations
* Single run per cell; 8 explanations per cell; differences of a few points are not proof.
* The main set is saturated; the hard set has 18 items and its gold patterns were loosened three times after seeing answers
  (every remaining miss was read by hand).
* The scorer cannot see a false claim in lowercase words, wrong reasoning, or a confused answer (a gpt-oss-120b answer with
  visible scratch work was scored correct). Hand check: 10 of 10 sampled answers agreed with the scorer.
* The explanations were evaluated twice: with this layer's local prompt, and with the deployed predictor prompt (the
  second set describes the running system). The two differ in causal wording and fidelity, so conclusions about the
  explanation prompt depend on which one is read; both are reported.
* The explanation cases are 8 fixed driver-and-race cases from Part 2's snapshot, so a result such as "25 %" is two
  answers.
* The latency and token columns of the main summaries average all tasks together, so they are not the cost of one
  explanation; the explanation table gives that.
* Free-tier quotas and one provider (Groq); fixtures are a snapshot of Part 2's templates.
* Models can still produce an occasional garbled token; the scorer catches names, not every typo.
