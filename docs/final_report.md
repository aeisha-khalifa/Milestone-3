# Milestone 3 Report: A Graph-RAG Assistant for Formula 1

**Course project, Milestone 3.** Team: Rokia (Part 1, intent classification and entity extraction), Rahma (Part 2, graph retrieval, podium prediction, test sets and error analysis), Aeisha (Part 3, language-model layer), Nada (Part 4, session state, integration and interface).

---

## 1. Summary

We built a question-answering assistant for Formula 1 on top of the Neo4j knowledge graph from Milestone 2, and connected it to the podium-prediction model from Milestone 1. A user types a question in a Streamlit chat. The system works out the **intent** and the **entities** in the question, runs one of 32 fixed, parameterised **Cypher templates** on the graph, and hands the returned rows to two language models that put them into a sentence. A second page runs the saved Milestone 1 podium model on one driver and race, shows SHAP and LIME plots, and has a language model explain the estimate in plain words.

The design rule that runs through everything is that **the language model only verbalises what the graph returned.** It never writes Cypher, never calculates a number of its own, and is not called at all when the graph returns nothing. The graph schema is unchanged and every query is read-only.

Headline results (details in sections 5 to 11):

| Area | Result |
|---|---|
| Intent classification (74 labelled questions) | rule-based 71.6 %, embedding 62.2 %, **hybrid (deployed) 81.1 %** |
| Cypher templates | 32 templates over 10 intents; 89 of 89 verification cases match an independent computation from the CSV files |
| Question-answering test set (55 items) | 54 of 55 pass on the full pipeline; the failure (QA41) is reported below |
| Language models compared | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b, each zero-shot and few-shot, same prompts and same retrieved rows |
| Best model on our sets | gpt-oss-20b, zero-shot (100 % on the hard set, highest explanation fidelity, lowest latency); lowest fluency score from the human raters |
| Podium explanation cases | 8 cases, including predicted podiums and non-podiums, a false positive, a false negative and a borderline case |
| Before and after (prompt v1 to v2) | explanation sign errors 12.5 to 37.5 % down to 0 %; value conversions up to 25 % down to 0 % |

---

## 2. System architecture

![System architecture](architecture.png)

The pipeline has four stages and a separate prediction path. Questions and predictions share **one knowledge graph**.

1. **Preprocessing (Part 1).** `preprocess()` extracts entities first, then classifies the intent, and returns a *route*: retrieve, predict, clarify, out of scope or rephrase. Entities come out as graph IDs, so a template never fails on spelling.
2. **Session cache (Part 4).** A follow-up such as "And in 2020?" keeps the cached intent and replaces only the slots the message names. Pronouns ("he", "that team") take their value from the cache. A clarifying question is shown when a name or race is ambiguous.
3. **Retrieval (Part 2).** One of 32 templates is chosen by intent and entities, and run with parameters on Neo4j. The template returns named rows plus a plain-language scope note.
4. **Language-model layer (Part 3).** Two selected models answer in parallel from the same rows. If a call fails, the answer card shows only "API connection error", followed by a plain reading of the rows.
5. **Interface (Part 4).** Two labelled answers side by side, the retrieval trace (intent, entities, Cypher, parameters, raw rows, subgraph), the entity cache, and a refusal with no trace for out-of-domain questions.

The **prediction path** starts in the chat (a message such as "Predict Norris at the 2024 Miami Grand Prix") or on the prediction page directly. Fourteen pre-race features are filled from the stored Milestone 1 feature table or entered by hand and validated. The saved model gives a probability and class, SHAP and LIME give local contributions, graph facts from races strictly before the scored race are retrieved with the same templates, and a language model writes the explanation.

Every turn is written to `logs/turns.jsonl` (message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, tokens).

### A question end to end

*"How many races did Lewis Hamilton win in 2020?"* then *"And in 2019?"* (run on the integrated application):

| Step | What happens |
|---|---|
| Preprocess | route = retrieve, intent = driver_performance, entities = Lewis Hamilton (driver), 2020 (season) |
| Retrieve | template `driver_season_summary` with `driver_id` and `year`; the graph returns points 347, wins 11, podiums 14, races started 16 |
| Answer | both models say Lewis Hamilton won 11 races in 2020 and note that the figures are Grand Prix results only (no sprints) |
| Follow-up | "And in 2019?" is detected as a follow-up; the driver comes from the cache and is drawn with a cache mark; the intent is kept; the answer is 11 wins in 2019 |
| Trace | intent and entities, the template and its description, the Cypher text and parameters, the raw rows |

---

## 3. Knowledge graph and data

The graph is the Milestone 2 graph and is **not changed**. It has nine node labels (Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop) and six relationship types (`AT_CIRCUIT`, `IN_SEASON`, `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR`, `HAS_STATUS`) used in eleven label-to-label patterns, for example `(Result)-[:BY_DRIVER]->(Driver)`, `(Result)-[:FOR_RACE]->(Race)`, `(Race)-[:AT_CIRCUIT]->(Circuit)` and `(Result)-[:HAS_STATUS]->(Status)`. It covers 1950 to 2024 and holds about 51,000 nodes; pit-stop data starts in 2011.

`python -m evaluation.check_requirements` parses every template and checks it against the Milestone 2 schema (labels, properties, relationship directions), that it is read-only, that every multi-row template has a deterministic `ORDER BY`, and the brief's rules on hops and entities. It reports: 10 intents (8 retrieval intents plus podium prediction and out of scope), 32 templates, 30 of them crossing two or more relationships, 13 taking more than one entity, and 26 of 32 new relative to the five Milestone 2 queries. All checks pass.

Data the schema does not hold, such as championship standings, lap-by-lap times and sprint results, is **not used**; questions about it are refused (section 9.4).

---

## 4. Question types

Eight retrieval intents with four templates each, plus the two special intents `podium_prediction` and `out_of_scope`. The tenth intent beyond the original nine required by the brief is `retirements_status`, which uses the `Status` node.

| Intent | Entities needed | Example phrasing | Result of the matching template |
|---|---|---|---|
| driver_performance | driver (+ season or circuit) | How many podiums did Leclerc get in 2022? | `driver_season_summary`: 291.0 points, 3 wins, 11 podiums, 22 races started |
| constructor_performance | constructor (+ season range) | How many points did Ferrari score in 2022? | `constructor_season_summary`: 519.0 points, 4 wins, 20 podiums, 22 races |
| head_to_head | two drivers (+ constructor or seasons) | Who has more career wins, Senna or Prost? | `career_comparison`: Prost 51 wins, 106 podiums; Senna 41 wins, 80 podiums |
| race_circuit_facts | race (year + Grand Prix or circuit) or circuit | How many Grands Prix have been held at Monza? | `circuit_race_history`: 74 races, 1950 to 2024 |
| qualifying_grid | driver, race or circuit | How many pole positions did Hamilton get? | `driver_pole_positions`: 104 poles in 356 starts |
| pit_stops_strategy | race, driver or season | What was Hamilton's average pit stop time in 2021? | `driver_pit_stop_average`: 23.81 s over 47 stops (7 stops of 60 s or longer excluded) |
| season_history | season, two seasons, or driver | Who scored the most points in 2021? | `season_points_leaders`: Verstappen 388.5 points and 10 wins, Hamilton 385.5 |
| retirements_status | driver, constructor, season or race | What were the most common reasons for retiring in 2021? | `season_retirement_reasons`: Collision 20, Accident 6 |
| podium_prediction | driver and race | Predict Lando Norris at the 2024 Miami Grand Prix | no template: opens the prediction page; 49.7 % podium probability, class Podium, actual finish P1 |
| out_of_scope | none | What is the capital of France? | refused, no retrieval, no trace |

The full list of the 32 templates, with the entities each needs, one example question and its live result, is in Appendix A and in `evaluation/question_types.md` (regenerated by `python -m evaluation.report_tables`).

---

## 5. Intent classification and entity extraction (Part 1)

### 5.1 Two classifiers

* **Rule-based.** Weighted regular-expression cues per intent (specific cues such as "pole", "pit stop", "predict" weigh more than generic ones such as "points" or "wins"), plus entity-type hints applied only after a keyword fired (a second driver points to head-to-head; a constructor with no driver points to constructor performance). Ties are broken by a fixed priority order. An out-of-scope message needs an explicit cue at least as strong as every in-domain cue, so **a message is never marked out of scope by a low similarity alone**.
* **Neural (embedding similarity).** `all-MiniLM-L6-v2` sentence embeddings of 103 example phrasings (10 to 12 per intent), cosine similarity, intent score is the closest example, with a minimum score and a margin that make it answer "unsure" instead of guessing. It runs locally, is deterministic and free, unlike an LLM classifier that would need an API call per message and could return a label outside the list.
* **Hybrid (deployed).** The rules decide every question they recognise. Only when the rules are unsure is the embedding consulted, and only if the message names at least one entity (every template needs one). Otherwise the user is asked to rephrase.

### 5.2 Results

Labelled set: 74 questions (`evaluation/intent_testset.csv`): 70 intent rows across the 10 intents (6 to 8 per intent, 8 of them out of scope) plus 4 follow-ups, all worded differently from the example phrasings. Thresholds were tuned on a separate 22-question development set, never on the test set.

| | Rule-based | Embedding | Hybrid (deployed) |
|---|---|---|---|
| Accuracy, all 74 rows | 53 / 74 = 71.6 % | 46 / 74 = 62.2 % | **60 / 74 = 81.1 %** |
| Accuracy, 10 intents (70 rows) | 49 / 70 = 70.0 % | 43 / 70 = 61.4 % | **56 / 70 = 80.0 %** |
| Asked to rephrase ("unsure") | 15 (20.3 %) | 15 (20.3 %) | 4 (5.4 %) |
| Follow-ups detected | 4 / 4 | 3 / 4 | 4 / 4 |
| Time per question | 0.1 ms | 8.6 ms | 1.5 ms |

Correct answers per intent (rules / embedding / hybrid):

| Intent | Rules | Embedding | Hybrid |
|---|---|---|---|
| driver_performance (7) | 2 | 5 | 5 |
| constructor_performance (7) | 6 | 3 | 6 |
| head_to_head (7) | 7 | 6 | 7 |
| race_circuit_facts (7) | 6 | 4 | 6 |
| qualifying_grid (7) | 6 | 4 | 7 |
| pit_stops_strategy (7) | 7 | 5 | 7 |
| season_history (7) | 3 | 6 | 4 |
| retirements_status (7) | 3 | 3 | 5 |
| podium_prediction (6) | 6 | 5 | 6 |
| out_of_scope (8) | 3 | 2 | 3 |
| follow_up (4) | 4 | 3 | 4 |

Confusion matrices (rows are the true intent, columns the predicted one, including "unsure"):

| Rule-based | Embedding | Hybrid (deployed) |
|---|---|---|
| ![Rules](../evaluation/results/confusion_rules.png) | ![Embedding](../evaluation/results/confusion_embedding.png) | ![Hybrid](../evaluation/results/confusion_hybrid.png) |

The CSV versions and every prediction (with the embedding's nearest example) are in `evaluation/results/`.

### 5.3 Which one is deployed, and why

The first decision, before the hybrid existed, was the rules: higher accuracy than the embedding, fewer confidently wrong answers, awareness of entity types, determinism and speed. The error analysis then showed the two classifiers fail in **complementary** ways: the rules fail on unseen wording and mostly say "unsure" (safe), while the embedding fails on intents worded alike and is often confidently wrong. On 7 of the 15 questions where the rules said "unsure" the embedding was right (for example "Ocon's record at the Hungaroring", "top-three finishes", "dropped out"); on 4 it was wrong and on 4 it was unsure too. So we built the hybrid, checked it on the development set first (86.4 % against 77.3 % for rules), then on the test set (81.1 % against 71.6 %). **The hybrid is deployed.** It gives the best accuracy on both sets and cuts the "please rephrase" rate from 20.3 % to 5.4 %. The accepted cost is more confidently wrong labels than the rules alone (10 against 6), mostly out-of-scope questions that mention F1 names.

### 5.4 Entity extraction

The extractor builds a lexicon once from the graph (full names, surnames, constructor names and compact forms such as "redbull", circuit names, cities, countries, "Hungarian" style adjectives, and a few hand aliases such as Interlagos and Checo). It removes accents and possessives, matches the longest phrase first, uses each word once, and falls back to fuzzy matching for misspellings (0.85 similarity for a Capitalised word, 0.90 for a lower-case word). Names that are also ordinary words (Driver, Hill, May, March) only count when Capitalised. Years become a single season, a range ("between", "since", "until", "X-Y"), or a before or after cut-off. The extractor returns IDs, plus which slots the message actually named (so the cache replaces only those), pronoun references, and the reason each name was chosen.

**Missing and ambiguous entities never get a guess.** The rule, in order: one candidate, use it; if the message names seasons, keep candidates active in those seasons ("Schumacher in 2021" is Mick); if one candidate has at least ten times the race starts of all the others together, use it (Lewis Hamilton, 356 starts, against Duncan Hamilton, 5); otherwise ask, listing the candidates with their career years. A missing driver or race ("How many podiums did he get in 2022?") gets a clarifying question.

---

## 6. Graph retrieval (Part 2)

### 6.1 Templates

Every template is a parameterised, read-only Cypher query with named return columns, a deterministic `ORDER BY` with a tie-breaker where it returns more than one row, and a scope note that the language model must repeat (for example "Grand Prix results only (no sprints)"). Where a template can take a date cut-off, a `before_date` parameter keeps facts strictly before a race, which the prediction explanation needs. Template choice inside an intent is by keywords and entities, not learned.

### 6.2 Verification

* `check_requirements`: static checks against the Milestone 2 schema and the brief (section 3).
* `verify_templates`: **89 of 89** cases match an independent pandas computation made from the nine CSV files, so a template is checked against the data and not against itself.
* `test_selection`: 39 of 39 paraphrases choose the intended template, and 5 of 5 missing-entity cases are detected.

### 6.3 Empty and unanswerable cases

If a template returns no rows ("How many races did Lewis Hamilton win in 1955?"), **no model is called** and the user sees "The knowledge graph has no data for that question." The retrieval trace is still shown, since the question was in scope.

---

## 7. The language-model layer (Part 3)

### 7.1 Setup

* **Models (three, mixed families and sizes), all on Groq's free tier at temperature 0:** `openai/gpt-oss-120b` (large), `openai/gpt-oss-20b` (small), `qwen/qwen3.8-27b` (medium, a different family).
* **Same prompts, same retrieved context for every model.** The rows come from Part 2's live Cypher templates, saved once in `evaluation/fixtures/` so every model and every run sees identical context.
* **Prompt structure: Persona, Context, Task.** Persona: a Formula 1 data analyst who uses only the extract. Context: the question, the detected intent, the extracted entities, the template, its results and its scope. Task: use only the context, quote numbers and names exactly, state the scope in one sentence, say when the context is insufficient, add no count or name that is not in the context. Few-shot adds four worked examples built from invented drivers and circuits.
* **Safety.** No rows, no model call. A failed call shows only "API connection error" and the answer falls back to a plain reading of the rows. The function never raises.
* **Follow-ups.** The pipeline rewrites a follow-up into a standalone question ("And in 2019?" becomes "How many races did Lewis Hamilton win in 2019?"). When it cannot, the earlier question is passed as `follow_up_of`, and the prompt then tells the model that the extracted entities already include the change.
* **Test sets.** 38 answerable questions from the team set, 4 out-of-scope probes, 8 podium explanations from Part 2, and a harder set of 18 questions (arithmetic on retrieved values, runner-up, reversed order, three unanswerable).

### 7.2 Metrics

* **Answer correctness:** every gold number or name taken from the retrieved rows appears in the answer. The gold values are the rows returned by the correct template, never typed by hand.
* **Faithfulness:** no number or capitalised name appears that is not in the context.
* **Out-of-scope refusal:** the model says the context is insufficient (in the application these questions are refused before any model call, so this probes a model that was handed unrelated rows).
* **Explanation fidelity:** the share of the top local contributions whose features the explanation names. Also reported for explanations: sign errors (a downward contribution written as upward), converted values (a fraction written as a percentage) and causal wording.
* **Mean latency** and **mean input and output tokens.**

### 7.3 Model comparison (prompt v2, the deployed version)

Question answering and refusal probes (38 questions and 4 probes):

| Model | Style | Correct % | Faithful % | Out-of-scope % | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero-shot | 100.0 | 97.4 | 100.0 | 0.64 | 784 | 113 |
| gpt-oss-120b | few-shot | 100.0 | 100.0 | 100.0 | 0.94 | 1273 | 102 |
| gpt-oss-20b | zero-shot | 100.0 | 100.0 | 100.0 | 0.52 | 784 | 102 |
| gpt-oss-20b | few-shot | 100.0 | 100.0 | 100.0 | 0.98 | 1273 | 112 |
| qwen3.8-27b | zero-shot | 100.0 | 100.0 | 100.0 | 0.67 | 798 | 97 |
| qwen3.8-27b | few-shot | 100.0 | 100.0 | 100.0 | 1.18 | 1325 | 100 |

Latency and tokens are means over all tasks of the run (question answering, probes and explanations together).

Podium explanations with the **deployed** prompt (Part 2's explanation prompt plus the v2 rules; 8 cases per cell, 48 calls, no API errors):

| Model | Style | Fidelity % | Faithful % | Sign errors % | Converted values % | Causal wording % | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 82.1 | 87.5 | 0 | 0 | 0 | 1.99 | 2075 | 524 |
| gpt-oss-120b | few | 78.3 | 100 | 0 | 0 | 25 | 1.94 | 2280 | 468 |
| gpt-oss-20b | zero | 88.3 | 100 | 0 | 0 | 0 | 0.88 | 2075 | 214 |
| gpt-oss-20b | few | 87.1 | 100 | 0 | 0 | 25 | 0.95 | 2280 | 207 |
| qwen3.8-27b | zero | 86.2 | 100 | 0 | 0 | 25 | 1.53 | 2328 | 331 |
| qwen3.8-27b | few | 82.1 | 100 | 0 | 0 | 0 | 1.57 | 2541 | 353 |

The one flagged gpt-oss-120b answer (case 1141-842, flagged word "His") was read by hand: "His" starts a sentence ("His Alpine team had a reliability of 0.8281 ...") and the scorer takes a capitalised word for a name. It is a scorer false alarm and every figure in the answer matches the context.

The main question set is **saturated**: every model reaches about 100 %, so it cannot rank them. The harder set can:

| Model | Hard set, zero-shot | Hard set, few-shot |
|---|---|---|
| gpt-oss-120b | 83.3 % | 72.2 % |
| gpt-oss-20b | 100 % | 100 % |
| qwen3.8-27b | 94.4 % | 88.9 % |

All three models said "insufficient" on the three unanswerable hard questions. Model size did not predict quality: the smallest model scored best. The 97.4 % faithfulness cell is a real, if minor, error: gpt-oss-120b wrote the garbled circuit name "Hungarowski" where the row says Hungaroring.

**Recommendation.** gpt-oss-20b with zero-shot prompting, for both grounded answers and explanations: 100 % on the hard set, the highest explanation fidelity with the deployed prompt (88.3 %), no flagged answer and the lowest latency. Qwen is a close second and gpt-oss-120b is the weakest here. The exception is fluency (section 7.5): the human raters scored gpt-oss-20b lowest. The differences between models are small and come from single runs, so this is the best-scoring model on our sets, not a general ranking. The application defaults to gpt-oss-20b and qwen3.8-27b in the two columns.

### 7.4 Zero-shot against few-shot

On the same models and the same rows:

* **Cost.** Zero-shot uses about 780 input tokens, few-shot about 1270 to 1325 (roughly 38 % fewer), and latency is 0.5 to 0.7 s against 0.9 to 1.2 s.
* **Quality.** On the main set it is equal (100 % correct). On the hard set few-shot was worse for two models and equal for the third. For explanation fidelity zero-shot is higher in all three models (120b 82.1 against 78.3, 20b 88.3 against 87.1, Qwen 86.2 against 82.1), though the gaps are small.
* **Choice:** zero-shot with prompt v2 is deployed, since it is cheaper, faster and not worse.

Each cell is one run (temperature 0) on a small set, so differences of a few points are within noise.

### 7.5 Qualitative sheet

The brief asks for a 1 to 5 fluency rubric for two raters and a flag for causal language, covering every compared model's answers to the four questions per intent (40 questions in total). `evaluation/qualitative_sheet.py` writes the 40 items and the 120 answers (40 items by 3 models) into a sheet for the raters. Two people scored every answer separately, using the written rubric (`evaluation/results_llm/qualitative_rubric.txt`):

* **Fluency, 1 to 5:** 1 hard to read, 2 awkward, 3 acceptable but stilted or cluttered, 4 fluent with small blemishes, 5 excellent.
* **Causal language, Y or N:** Y if the answer presents a fact or a model feature as the cause of a result ("because", "due to", "led to"). "The model relies on X" is N.

`evaluation/qualitative_report.py` computes the figures:

| Model | Mean fluency, rater 1 | Rater 2 | Both | Answers flagged causal |
|---|---|---|---|---|
| gpt-oss-120b | 3.92 | 3.80 | 3.86 | 0 of 40 |
| gpt-oss-20b | 3.48 | 3.27 | 3.38 | 1 of 40 |
| qwen3.8-27b | 4.03 | 3.90 | 3.96 | 4 of 40 |

**Rater agreement:** exact 83.3 %, within one point 100 %, mean absolute difference 0.17, weighted kappa 0.85 (quadratic) and 0.78 (linear), correlation 0.87; no answer differs by two points or more. Most scores are 3 to 5, which inflates agreement figures, and the short, similar answers are easy to rate alike.

Findings:

* gpt-oss-20b scored lowest on fluency although it scored best on correctness, the hard set and explanation fidelity. The raters' notes give the reason: it often pastes the template's scope text word for word or answers in fragments, while Qwen and gpt-oss-120b write one sentence about scope. This is a real trade-off between accuracy and readability and a candidate for a further prompt change (ask for the scope in the model's own words, one short sentence), which we did not try.
* The weakest scores in every model are answers that quote raw field names, put quotation marks around numbers, or contain a garbled name ("Hungarowski", scored 2 by both raters).
* Four of the five causal flags are Qwen's out-of-scope probe answers ("The context is insufficient to answer ... because ..."): the word explains the refusal, but the rubric counts it. The fifth is a gpt-oss-20b answer that presents a counting rule as the reason a rate is probably an underestimate.

---

## 8. Podium prediction and explanation (Part 2 and Part 3)

### 8.1 The model and its features

The application runs the **saved Milestone 1 model** (`models/podium_model.joblib`: imputation, scaling, circuit one-hot and a neural network) with the Milestone 1 decision threshold, 0.3506. It never refits anything. The 14 pre-race features are:

* qualifying gaps to the fastest lap (`q1_gap_pct`, `q2_gap_pct`, `q3_gap_pct`, `q_gap_pct`) and qualifying position (`quali_pos_imp`, `has_quali`);
* grid slot (`grid_pos`, `grid_zero` for a pit-lane start);
* recent driver and team form (`drv_form3`, `drv_form5`, `cons_form3`, `cons_form5`), each a rolling mean over **earlier** races only (sorted by date, shifted by one race, so the scored race never contributes to its own feature);
* the circuit (`circuitId`) and the driver's `age`.

Qualifying and grid values are known before the start, and the race result is never an input. `drv_form3`, `cons_form3` and `age` were re-derived independently from the raw CSV files and match the stored table on all 24,686 scored starts. Season standings are not used because they are post-race values.

### 8.2 Input design and validation

For a known driver and race the stored row is looked up; otherwise the user enters the 14 values by hand. Each field on the prediction page shows where its value came from (the message, the stored data, a rule, or a default shown in gray). Every field has a valid range taken from the data. A missing or out-of-range value is **refused and no probability is shown**, with one message per problem, for example "Driver age on race day: -5 is outside the valid range 17 to 57 years." Tested refusals: negative age, a missing field, grid position 99, text in a number field, an empty form.

### 8.3 Explanations

SHAP (and LIME) are computed live with a fresh explainer and a fixed seed per row, so the same row gives identical contributions on a second call. The language model receives only the probability, the threshold, the top contributions (sign and size), the pre-race graph facts and the actual finish if known. The explanation must say which features pushed the probability up and down and by roughly how much, be readable for a non-technical fan, **not present a contribution as a cause**, and invent nothing. If the call fails, `fallback_explanation` gives the same facts in plain words, free of causal language.

Graph facts come from templates run with `before_date` set to the race date, so only earlier races count. A pair of cases one day apart (before 2024-05-05 and before 2024-05-06, the Miami Grand Prix date) both match the CSV computation.

### 8.4 The eight explanation cases

All eight come from the held-out seasons 2022 to 2024. The stored probabilities were reproduced exactly from the saved model.

| Case | Driver, race | Probability | Predicted | Actual |
|---|---|---|---|---|
| predicted podium, happened | Max Verstappen, 2023 Abu Dhabi GP | 0.837 | podium | P1 |
| predicted podium, did not happen | Charles Leclerc, 2022 Spanish GP | 0.782 | podium | P20 |
| not predicted, but a podium | Pierre Gasly, 2024 São Paulo GP | 0.000 | not podium | P3 |
| predicted non-podium, correct | Guanyu Zhou, 2023 Singapore GP | 0.000 | not podium | P12 |
| borderline (closest to threshold) | Lewis Hamilton, 2023 Belgian GP | 0.350 | not podium | P4 |
| pit-lane start | Sergio Pérez, 2023 Australian GP | 0.005 | not podium | P5 |
| no earlier race in the data | Oliver Bearman, 2024 Saudi Arabian GP | 0.101 | not podium | P7 |
| pole position, strong team | George Russell, 2022 São Paulo GP | 0.562 | podium | P1 |

That includes the required predicted podium and predicted non-podium. The fallback explanation named every top contribution in all eight cases (recall 1.0) and contained no causal wording. Explanation fidelity of the language-model answers is in section 7.3.

---

## 9. The interface and integration (Part 4)

### 9.1 Chat view

A Streamlit application with two pages. The chat view:

1. Shows the conversation history, including clarifying questions, in one thread.
2. Lets the user **choose two models** and compares their answers to the same question; each answer carries its model id, its latency and its token counts.
3. Shows the **retrieval trace** for an in-domain answer: detected intent and extracted entities, the template, the Cypher query and its parameters, and the raw results. When the results are graphical (nodes and edges) it also shows a drawing of the subgraph, a node table, an edge table and the relationship statements, for example `(Result)-[:BY_DRIVER]->(Driver)`. For a single value such as a maximum or an average it returns the value.
4. **Refuses** out-of-domain questions, those the graph cannot answer and those outside Formula 1, with no retrieval trace.
5. Shows the **entity cache** in the sidebar, and marks a value that came from the cache in the entity chips (for example "Lewis Hamilton ↺"), so a follow-up such as "And in 2020?" visibly uses the previous driver.

If the API key is missing or a call fails, both columns still show the wording taken from the retrieved results, and a failed call is reported only as "API connection error".

### 9.2 Prediction view

Arrive from the chat with the fields pre-filled, or enter the features through the validated form. The page shows the podium probability, the predicted class, the threshold and, when the race is in the data, the actual finish; then the SHAP plot (and LIME in an expander) beside the language-model explanation.

There is no screenshot upload, photo input, voice input or generated-chart path.

### 9.3 Clarification and follow-ups

Ambiguous names and races, and missing entities, produce a clarifying turn in the same thread; the user's answer is applied by ID and is never re-parsed (re-parsing "Max Verstappen (2015-2024)" would read the years as a range). A follow-up the pipeline can rewrite is stored as a standalone question; one it cannot rewrite passes the earlier question to the language model as `follow_up_of`.

### 9.4 What is refused

* **Out of scope**, with no retrieval: anything that is not about Formula 1 results, and anything the graph does not hold (lap-by-lap data, standings tables, sprint results, money, personal details, opinions, future events).
* **No data:** an in-scope question whose template returns no rows.
* **Clarification instead of a guess:** missing entity, ambiguous name, or two races at one circuit in one season (Silverstone 2020).
* **Prediction input** that is missing or out of range.

### 9.5 Integration check

The integrated application was run from a fresh clone of the repository with a clean environment, the live Neo4j graph and the live Groq models, driven through Streamlit's test harness. The following behaved as specified: a direct question with two labelled answers; a follow-up using the cache; a podium question with the subgraph, node table, edge table, relationship statements, Cypher and rows; an empty result; the Schumacher clarification; two out-of-domain refusals with no trace; a failed API call (an invalid key) showing "API connection error" in both columns with the plain reading of the rows; and the chat-to-prediction flow with pre-filled fields. The application suites pass: prediction 68 of 68, template selection 39 of 39, QA tools 20 of 20, QA runner 11 of 11, intent and entity cases 66 of 66.

---

## 10. Test sets and results

### 10.1 Question-answering set

`evaluation/qa_test_set.json` has **55 items** across the question types: 32 answerable (four per retrieval intent), 6 follow-ups, 6 out of scope, 3 ambiguous (two driver surnames, one race), 2 with a missing entity, 4 empty results, and 2 prediction requests. It includes ambiguous names, follow-ups, out-of-scope questions and empty results, as the brief requires. **The gold facts are the rows returned by the correct template at evaluation time**, not hand-written numbers, so the set does not go stale; a test checks that no gold number is stored in the file.

| Kind | Items | Passed (full pipeline) |
|---|---|---|
| answer | 32 | 32 |
| follow_up | 6 | 6 |
| out_of_scope | 6 | 6 |
| clarify_ambiguous | 3 | 2 |
| clarify_missing | 2 | 2 |
| no_data | 4 | 4 |
| predict | 2 | 2 |
| **Total** | **55** | **54** |

With the oracle intent and entities (checking retrieval and answer handling alone) all 55 pass.

### 10.2 Explanation cases

Eight driver-and-race cases (section 8.4), against the brief's minimum of five with one predicted podium and one predicted non-podium.

### 10.3 Intent set

Seventy-four labelled questions and a separate 22-question development set (section 5).

---

## 11. Error analysis

Failures are grouped by the stage that produced them. The language-model evaluation feeds the gold intent, entities and rows to the models, so it measures the last stage only; the earlier stages are analysed from their own evaluations.

### 11.1 Intent

* **Rules fail on unseen wording and mostly say "unsure"** (the safe failure): "points haul", "top-three finishes", "dropped out", "let them down", "failed to see the chequered flag". Six confidently wrong labels: "Total victories for Kimi Raikkonen across his career?" read as head-to-head; "Who topped the points table in 2009?" read as driver performance; "Who were the drivers on the grid in 2014?" read as qualifying; "Did any drivers switch teams between 2016 and 2017?" read as constructor performance.
* **The embedding fails on intents worded alike**, and often confidently (13 wrong labels): it cannot see entity types ("How many victories did McLaren take in 1988?" read as driver performance), and out-of-scope questions that mention F1 names land near F1 intents ("What is Leclerc's helmet design?" read as retirements).
* **Out-of-scope detection is the weakest intent for every method** (3 of 8 at best): F1-flavoured questions outside the graph ("Who will be champion in 2027?", "How much is a ticket to the Abu Dhabi Grand Prix?") look like in-domain questions.

### 11.2 Entity

* A name that is also a word matched the wrong driver: "Which **driver** gained ..." matched the 1960s driver Paddy Driver (fix: such names only count when Capitalised; F1 and question words are never a name on their own).
* Fuzzy matching read "better" as the driver Mike Beuttler (fix: stricter cut-off for lower-case words).
* "Senna or Prost" read Prost as the team Prost Grand Prix (fix: a context rule for team and surname clashes).
* Writing the test set showed that surnames used in the brief's own examples are ambiguous in the data: Hamilton (Lewis, Duncan), Verstappen (Max, Jos), Senna (Ayrton, Bruno), Rosberg (Nico, Keke), Schumacher (three drivers). A strict rule would ask about "Hamilton" in the headline example, so a documented dominance rule is used (section 5.4).
* **Open failure, QA41:** "How many podiums did Verstappen get in 2016?" is answered for Max Verstappen without asking, because the season rule keeps only candidates active in 2016 and Jos Verstappen retired in 2003. The test item expects a clarifying question ("Verstappen" with no first name is ambiguous in the data), so it counts as a failure against the test set, although the answer is the only one that fits the named season.

### 11.3 Template routing and query

* **Routing (D1, D2).** On 39 new paraphrases the first selector scored 29 of 39 (74 %): one year was expanded into a year range for every template; a template that could not use a named constructor was not penalised; the keyword "at " matched inside "what about". After the fixes: 39 of 39 (a few synonyms were added after seeing failures, so this is not a held-out figure). A later routing miss on the QA set ("Which circuits has Lewis Hamilton won at most often since 2015?") came from range words shared by two templates.
* **Query order (D3).** On Neo4j, 2 of 82 verification cases failed although the numbers were right: two templates had no deterministic `ORDER BY`, and Cypher guarantees no row order without one. Fix: a tie-breaker in every multi-row template and a lint rule that rejects a multi-row template without `ORDER BY`; the lint rule was shown to catch this exact bug.
* **Definitions (D4, D5).** Pole positions counted from qualifying position gave Hamilton 107; the published figure is 104. They are now counted from grid slot 1, which reproduces the published totals. An average pit-stop time of 214.77 s was wrecked by red-flag stops of over a minute stored as minutes and seconds; the average now covers stops under 60 s and reports the 7 excluded (23.81 s).
* **Cut-off (D6).** The explanation needs facts from races strictly before the scored race, but the templates filtered by year; an optional `before_date` fixed this.

### 11.4 Language model: the model misread the rows

| Run | Item | What happened |
|---|---|---|
| prompt v1, gpt-oss-120b, few-shot | QA03, QA13 | answered "The context does not contain a question to answer": the worked examples looked like the real question |
| prompt v1, gpt-oss-120b, zero-shot | QA04 (Hamilton's best circuits since 2015) | named only Silverstone, though the rows listed five circuits |
| prompt v2, gpt-oss-120b, zero-shot | QA04 (arithmetic-rule re-run) | again left out three of six items; one run, within noise |
| hard set, Qwen | H16 (gap between fastest and fifth-fastest pit stop) | wrote 4.003 seconds; the correct figure from the rows is 3.993 |
| hard set, gpt-oss-120b (v2) | H03, H04, H10, H16, H18 | said the context "does not provide" a simple difference or fraction, because the v2 rule "do not round, convert, recompute or add" made it refuse to subtract |

### 11.5 Language model: hallucination

| Run | Item | What happened |
|---|---|---|
| v1, gpt-oss-120b, zero-shot | QA04 | "shared drives before 1979 are excluded": the year 1979 is in no row |
| v1, gpt-oss-120b, few-shot | explanation 1095-847 | named a circuit "Interlagos" that the context gives under another name |
| v2, gpt-oss-120b, zero-shot | QA04 | the garbled circuit name "Hungarowski" for Hungaroring |
| v1, several | explanations | contributions written with the wrong sign (a downward contribution written "added -2.1"); a ratio 0.8621 written as 86.21 %; causal wording ("Because the probability is far under the cut-off ...") |

### 11.6 Prediction model

The model is not perfect and the explanation cases show where it fails honestly: Pierre Gasly at São Paulo 2024 was given a 0.000 probability and finished third (a surprise podium the pre-race features cannot see); Charles Leclerc at Spain 2022 was given 0.782 and finished 20th (a retirement); Lewis Hamilton at Belgium 2023 sat at 0.350 against a threshold of 0.351 and finished fourth.

### 11.7 What our evaluation cannot see

The scorer detects unsupported digits, capitalised names, number words and swapped numbers. Checked by injecting known errors into 456 real answers it caught a changed number 98.7 % of the time, an invented name 92.1 %, swapped numbers 91.0 % and a number word 94.7 %; it caught a false claim written in lowercase words only 0.9 % of the time, and it cannot see wrong reasoning or a confused answer. A hand check of 10 sampled answers agreed with the scorer in all 10. Four clean-looking answers flagged by the scorer were all real errors.

---

## 12. Before and after: improving the weakest metric

The weakest metrics on the first run (prompt v1) were in the **explanations**: sign errors in 12.5 to 37.5 % of explanations, converted values (a fraction written as a percentage) in up to 25 %, and causal wording in up to 25 %. In addition, one few-shot model answered "The context does not contain a question".

**Change (prompt v2):** the worked examples are fenced ("EXAMPLES ... do NOT answer these") and the real question is marked "CONTEXT TO ANSWER NOW"; plain text with no markdown; ratios stay as given ("write 0.8426, not 84.26 %"); "give every item in the results list"; and an explanation rule block: give each contribution as a positive size plus a direction word, no plus or minus sign, no "because", "due to", "led to" or "caused".

| Metric (range over the six model and style cells) | Before (v1) | After (v2) |
|---|---|---|
| Correctness, main set | 94.4 to 100 % | 100 % |
| Faithfulness, main set | 97.4 to 100 % | 97.4 to 100 % |
| Explanation sign errors | 12.5 to 37.5 % | 0 % (also 0 % with the deployed prompt) |
| Explanation converted values | 0 to 25 % | 0 % (also 0 % with the deployed prompt) |
| Explanation causal wording | 0 to 25 % | 0 to 12.5 % (local prompt); 0 to 25 % with the deployed prompt |
| Explanation fidelity | 64.2 to 88.3 % | 82.1 to 93.3 % (local prompt); 78.3 to 88.3 % with the deployed prompt |

**Honest reading.** The sign errors, conversions and the few-shot confusion improved clearly, and that held when the prompt was swapped for the deployed one. Fidelity improved on average with the local prompt but not in every cell, and it is a little lower with the deployed prompt. Causal wording is **not solved**: with the deployed prompt "because", "is why" and "due to" came back in 3 of 6 cells. Faithfulness did not change (one flagged answer remains in each version). Samples are small: 8 explanations per cell.

---

## 13. Improvements and issues met

Examples of limitations we ran into and the steps we took, across the parts:

1. **Entity ambiguity in the brief's own examples (Part 1, 2).** Writing the test set showed that "Hamilton", "Verstappen" and "Senna" match more than one driver. We added a documented dominance rule and kept clarifying questions for the real ambiguities.
2. **Non-deterministic row order (Part 2).** Two templates returned a different order on a different engine; fixed with tie-breakers and a lint rule (section 11.3).
3. **Starved context (Part 3).** Part 2's saved results kept only two rows per result, so top-N questions looked wrong (correctness 65.8 to 78.9 %). We rebuilt full rows from the live templates (`make_fixtures.py`) and kept the two-row run as an archive.
4. **Hidden latency (Part 3).** The SDK retried silently, so some calls looked like 5 to 20 s. Fixed with `max_retries=0` and our own rate-limit handling that times only the successful attempt.
5. **Free-tier quota (Part 3).** Groq allows about 200,000 tokens a day per model. The evaluation harness now fails fast on a daily-quota error and resumes on a rerun.
6. **A weak scorer (Part 3).** The first scorer missed invented names at the start of a sentence (42 % caught). We validated it by injecting known errors into real answers and improved it (section 11.7).
7. **Follow-up bug found in testing (Part 3, 4).** The pipeline joined the previous question and the follow-up into one string for the model, so a follow-up such as "What about Lando Norris?" lost its meaning and the model answered that it had no context. Fixed by rewriting the follow-up into a standalone question with tolerant name matching (so "Hamilton" in the earlier question matches "Lewis Hamilton"), plus a `follow_up_of` safety net in the prompt.
8. **Prompt swap at integration (Part 3).** The first explanation evaluation used the LLM layer's own prompt because the predictor was not yet merged. After integration we re-ran the explanations against the deployed prompt; the sign and unit fixes held and causal wording partly returned.
9. **The arithmetic trade-off (Part 3).** The strict rule "do not round, convert, recompute or add" made gpt-oss-120b refuse simple differences on the hard set. Replacing that one rule at run time with permission to compute from the rows gave 100 % on all 18 hard questions. Checked afterwards on the main set (38 questions, three models, zero-shot): faithfulness stayed at 100 % and no derived number was flagged; correctness was 100 % for two models and 97.2 % for gpt-oss-120b (one omitted list item). We kept the strict rule as deployed because it protects against invented numbers, and report the trade-off.
10. **Reproducibility (Part 4).** A fresh clone run showed that the `graphviz` package was missing from `requirements.txt` and that a pinned `shap==0.52.0` cannot be installed on Python 3.11; both were fixed.

---

## 14. Remaining limitations

* **Out-of-scope detection** is the weakest part of intent classification (3 of 8 for every method): F1-flavoured questions outside the graph look like in-domain ones. Better cues, more examples, or a check that the extracted entities fit the intent's template would help.
* **Unseen wording.** The rules need a new pattern for each new phrasing; the embedding has only about ten example phrasings per intent and cannot see entity types.
* **QA41** (a shared surname with a season named that only one candidate raced in) is answered without asking, while the test set expects a clarification.
* **Template choice** inside an intent is by keywords and entities, not learned.
* **Scope of the data.** Points are Grand Prix results only (no sprints), so a season total can differ from the official one; a shared drive can give a driver two results in a race (1950 to 1978); pit-stop data starts in 2011; standings, laps led and lap times are not in the graph.
* **Prediction.** SHAP and LIME show what the model relies on, not what causes a podium. A hypothetical race outside the data has no stored pre-race values, so its form starts from defaults and no graph facts are fetched without a race date. The model misses surprise podiums (Gasly 2024).
* **LLM evaluation.** One run per cell, 8 explanations per cell (so 25 % is two answers), a saturated main set, a hard set of only 18 items whose gold patterns were loosened three times after seeing answers, and a scorer that cannot see false claims in lowercase words. The explanations were evaluated with two prompts (local and deployed); conclusions depend on which is read, so both are reported. Latency and token columns average all tasks together.
* **Fluency against accuracy.** The most accurate model (gpt-oss-20b) was rated least fluent; the scope-text pasting is not yet fixed.
* **Causal wording** in explanations is reduced but not eliminated.
* **Infrastructure.** One provider (Groq free tier) with daily quotas; the language-model fixtures are a snapshot of Part 2's templates; the embedding model needs a first-run download.

---

## 15. Reproducing the work

The repository contains the preprocessing, the templates, the language-model layer, the prediction module, the interface, the evaluation scripts, the test sets and a README that explains how to run the application.

| To reproduce | Command |
|---|---|
| Run the application (needs Neo4j with the Milestone 2 graph, and a Groq key in `.env`) | `streamlit run app.py` |
| Template checks against the schema and the brief | `python -m evaluation.check_requirements` |
| Templates against an independent computation | `python -m evaluation.verify_templates` |
| QA set (oracle) and full pipeline | `python -m evaluation.run_qa` and `python -m evaluation.run_qa --pipeline app_adapter:answer_turn` |
| Intent classifiers and confusion matrices | `python -m evaluation.eval_intents` |
| Prediction tests and the 8 explanation cases | `python -m evaluation.test_predictor`, `python -m evaluation.explanation_cases` |
| Language-model comparison (resumable, free-tier quota aware) | `python evaluation/run_llm_eval.py --tag improved` |
| Harder set and scorer validation | `python evaluation/hard_eval.py --run --tag hard`, `python evaluation/validate_scorer.py` |
| Qualitative sheet and its statistics | `python evaluation/qualitative_sheet.py --style zero --tags improved`, `python evaluation/qualitative_report.py` |
| Error analysis by stage | `python -m evaluation.error_analysis` |

### Team contributions

| Part | Member | Main files |
|---|---|---|
| 1. Intent classification and entity extraction | Rokia | `src/preprocess.py`, `src/intents.py`, `src/entities.py` |
| 2. Graph retrieval, templates, podium prediction, QA test set, error analysis | Rahma | `src/retrieval.py`, `src/templates.py`, `src/catalog.py`, `src/predictor.py` |
| 3. Language-model layer: grounded answers, explanations, comparison, before and after | Aeisha | `src/llm.py`, `src/turn_log.py`, `evaluation/run_llm_eval.py` |
| 4. Session state, integration and interface | Nada | `app.py`, `src/pipeline.py`, `src/session_manager.py`, `src/safe_backend.py`, `src/*_view.py` |

---

## Appendix A. The 32 Cypher templates

| Intent | Template | Entities | Example question |
|---|---|---|---|
| driver_performance | `driver_season_summary` | driver, season | How many podiums did Leclerc get in 2022? |
| driver_performance | `driver_career_summary` | driver | How many career podiums does Hamilton have? |
| driver_performance | `driver_results_at_circuit` | driver, circuit | How many wins did Hamilton have at Silverstone before 2020? |
| driver_performance | `driver_best_circuits` | driver | Where has Verstappen won the most races? |
| constructor_performance | `constructor_season_summary` | constructor, season | How many points did Ferrari score in 2022? |
| constructor_performance | `constructor_reliability` | constructor, season range | How reliable was Williams between 2014 and 2021? |
| constructor_performance | `constructor_best_seasons` | constructor | What were McLaren's best seasons? |
| constructor_performance | `constructor_top_drivers` | constructor, season range | Which drivers scored the most points for Ferrari between 2010 and 2019? |
| head_to_head | `head_to_head_all_races` | two drivers | How often did Verstappen finish ahead of Hamilton? |
| head_to_head | `teammate_head_to_head` | two drivers, constructor | Who finished ahead more often, Norris or Ricciardo at McLaren? |
| head_to_head | `season_driver_comparison` | two drivers, season | Who scored more points in 2016, Hamilton or Rosberg? |
| head_to_head | `career_comparison` | two drivers | Who has more career wins, Senna or Prost? |
| race_circuit_facts | `race_podium` | race | Who won the 2019 German Grand Prix? |
| race_circuit_facts | `circuit_race_history` | circuit | How many Grands Prix have been held at Monza? |
| race_circuit_facts | `circuit_location` | circuit | Where is Suzuka located? |
| race_circuit_facts | `circuit_top_winners` | circuit | Who has won the most races at Monaco? |
| qualifying_grid | `race_biggest_gainers` | race | Which driver gained the most places from the grid at Monza in 2021? |
| qualifying_grid | `driver_pole_positions` | driver | How many pole positions did Hamilton get? |
| qualifying_grid | `circuit_front_row_conversion` | circuit | How often does a front-row start turn into a podium at Monaco? |
| qualifying_grid | `driver_q3_appearances` | driver, season | How many times did Alonso reach Q3 in 2018? |
| pit_stops_strategy | `race_fastest_pit_stops` | race | What was the fastest pit stop at the 2023 Qatar Grand Prix? |
| pit_stops_strategy | `race_pit_stop_summary` | race | How many pit stops were made at the 2021 Hungarian Grand Prix? |
| pit_stops_strategy | `driver_pit_stop_average` | driver, season | What was Hamilton's average pit stop time in 2021? |
| pit_stops_strategy | `season_fastest_pit_stops` | season | What was the fastest pit stop of 2022? |
| season_history | `season_points_leaders` | season | Who scored the most points in 2021? |
| season_history | `season_drivers` | season | How many drivers raced in 2019? |
| season_history | `team_changes_between_seasons` | two seasons | Which drivers changed teams between 2020 and 2021? |
| season_history | `driver_team_history` | driver | Which teams did Alonso drive for? |
| retirements_status | `driver_retirement_reasons` | driver | Why did Verstappen retire most often? |
| retirements_status | `constructor_mechanical_rate` | constructor, season range | What was McLaren's mechanical retirement rate between 2014 and 2021? |
| retirements_status | `season_retirement_reasons` | season | What were the most common reasons for retiring in 2021? |
| retirements_status | `race_retirements` | race | Who retired from the 2021 Monaco Grand Prix and why? |
