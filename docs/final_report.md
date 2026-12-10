# Milestone 3 Report: A Graph-RAG Formula 1 Assistant

CSEN 903 Advanced Computer Lab, German University in Cairo

| Part | Owner | Main files |
|---|---|---|
| 1. Intent classification and entity extraction | Roqa | `src/preprocess.py`, `src/intents.py`, `src/entities.py` |
| 2. Graph retrieval, templates, podium prediction, QA test set, error analysis | Rahma | `src/retrieval.py`, `src/templates.py`, `src/catalog.py`, `src/predictor.py` |
| 3. LLM layer: grounded answers, model comparison, prompting, metrics | Aeisha | `src/llm.py`, `src/turn_log.py` |
| 4. Session state, integration and Streamlit interface | Nada | `app.py`, `src/pipeline.py`, `src/session_manager.py`, `src/*_view.py`, `src/*_renderer.py` |

**Summary.** The assistant answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph and explains the Milestone 1 podium model. A question goes through four stages. Part 1 classifies the intent and extracts the entities. Part 2 runs one of 32 parameterised Cypher templates. In Part 3, two language models turn only the retrieved rows into sentences. Part 4 shows both answers next to the retrieval trace. Prediction requests go to a separate page. It loads the saved Milestone 1 model, computes SHAP and LIME live, and asks a language model to explain the estimate. That explanation uses the SHAP contributions and graph facts from races strictly before the scored race. The language model never writes Cypher and never produces a number of its own.

Headline results:

| What | Result |
|---|---|
| QA test set (55 items), full pipeline | **54 / 55** (one ambiguous surname is not clarified) |
| Intent classification, 74-question test set | rules 71.6 %, embedding 62.2 %, **hybrid (deployed) 81.1 %** |
| Cypher templates vs. an independent pandas computation | **89 / 89** cases match |
| LLM correctness / faithfulness on the main set, deployed prompt | 100 % / 97.4 to 100 % (all 3 models) |
| LLM hard set (18 items), zero-shot | gpt-oss-20b **100 %**, qwen3.8-27b 94.4 %, gpt-oss-120b 83.3 % |
| Explanation sign errors, first prompt → improved prompt | 12.5 to 37.5 % → **0 %** |

All figures come from single runs at temperature 0, recorded in `evaluation/`. On sets this small, a difference of a few points is within noise.

---

## 1. System architecture

![System architecture](architecture.png)

The diagram shows the question-answering path on the left and the podium-prediction path on the right. Each box is labelled with the part that owns it. Both paths read from **one shared knowledge graph**, in the middle. Dashed red arrows are replies to the user that need no retrieval: an out-of-scope refusal, a request to rephrase when the intent is unsure, and a clarifying question. Every turn and every prediction is written to `logs/turns.jsonl`. `docs/architecture.md` also has a Mermaid version of the pipeline.

**Question path.**

1. **Preprocessing (Part 1).** `preprocess(message)` extracts entities first, then classifies the intent. It returns one route: `retrieve`, `predict`, `clarify`, `out_of_scope`, `rephrase` or `follow_up`.
2. **Session cache (Part 4).** `apply_cache` fills missing slots from the previous turn. It replaces only the slots that the new message names. When a name or a race is ambiguous, it asks the user to choose.
3. **Retrieval (Part 2).** `retrieve()` picks one of the 32 templates for the intent. It runs that template on Neo4j with the entity IDs as query parameters. User text is never concatenated into Cypher. When no rows come back, the user gets "The knowledge graph has no data for that question." and no model is called.
4. **LLM layer (Part 3).** The two models the user selected answer in parallel, from the same prompt and the same rows. If a call fails, its card shows only "API connection error", followed by a plain reading of the rows.
5. **Interface (Part 4).** The app shows the two labelled answers side by side and the retrieval trace (intent, entities, Cypher with its parameters, raw rows, and the subgraph when the result is a graph). Each turn is logged to `logs/turns.jsonl`.

**Prediction path.** When a message is routed to `podium_prediction`, the app opens the prediction view with the form pre-filled. The user can also open the page directly and fill in the 14 features by hand. The input is validated, then the saved Milestone 1 pipeline returns a probability and a class (threshold 0.3506). SHAP and LIME are computed live. Graph facts are then retrieved through the same templates, with `before_date = race date`. Finally, a language model writes a non-causal explanation from all of this.

**Constraints respected.** The Milestone 2 schema is unchanged and nothing is written to the graph. `python -m evaluation.check_requirements` parses every template against the Milestone 2 labels, relationship types and directions. Standings are not used, because the final model features do not need them. The podium model is loaded from file and never refitted. The API key is read from `.env`, which is git-ignored.

---

## 2. Input preprocessing (Part 1)

### 2.1 Intent set

There are 10 labels: 8 retrieval intents, plus `podium_prediction` and `out_of_scope`. Seven of the retrieval intents are the rows of the brief's table. The eighth, `retirements_status`, uses the Status node: retirement reasons and mechanical failure rates.

### 2.2 Rule-based classifier (`RuleClassifier`)

* **Cues.** Each intent has weighted regex cues. Specific cues weigh 3 to 4 ("pole", "pit stop", "predict", "reliab…", "vs"). Generic cues weigh 1 ("points", "wins", "podiums", "how did X do") and are deliberately shared by the driver and constructor intents. Paraphrase patterns cover rewordings such as "dependable", "stood on top of the podium" and "switched teams".
* **Entity hints.** Entity types break ties, so entities are extracted before the intent. A second driver adds +2 to head-to-head. A constructor named without a driver adds +1 to constructor performance. A Grand Prix or circuit named without a driver adds +1 to race facts. These hints apply only after a keyword has fired, so "Hamilton 2019?" stays a follow-up.
* **Out of scope.** A message is out of scope when an explicit cue (salary, weather, tyres, sprint, laps led, "after round N", "who will win…") is at least as strong as every in-domain cue. It is also out of scope when it has no cue, no F1 vocabulary and no entity. Every other case is "unsure", and the user is asked to rephrase.

### 2.3 Neural classifier: embedding similarity (`EmbeddingClassifier`)

* **Model.** `sentence-transformers/all-MiniLM-L6-v2` is trained for sentence similarity. It is about 90 MB, local, free, fast on CPU and deterministic, which keeps the evaluation reproducible. The LLM-classifier option was rejected because it needs one API call per message, is not deterministic, and can return a label outside the list.
* **Examples.** 103 example phrasings, 10 to 12 per intent, are embedded once and normalised, so a dot product is the cosine similarity. An intent's score is its **closest** example, not the mean, because one intent covers several kinds of sub-question.
* **Minimum score and margin.** The thresholds are `MIN_SCORE = 0.375` and `MARGIN = 0.02`, tuned on a separate 22-question dev set, never on the test set. Before tuning they were 0.45 and 0.04, with 50.0 % dev accuracy; after tuning, dev accuracy is 63.6 %. If the best score is below the minimum, or too close to the second-best intent, the classifier returns "unsure".
* **Out of scope is never decided by similarity alone.** A low score gives "unsure", not `out_of_scope`. A message is out of scope only when its nearest examples are the out-of-scope examples.
* **Follow-ups.** A short message (5 words or fewer) that opens like a follow-up ("And in 2020?", "What about Norris?", "2021?") and names no new intent keeps the cached intent. This check runs before the thresholds. It was added after "And in 2020?" scored 0.4491, just under the old minimum, and nearly became `season_history`.

### 2.4 Labelled set and results

`evaluation/intent_testset.csv` has **74 questions**: 7 per retrieval intent, 6 for prediction, 8 out of scope, and 4 follow-ups. They are worded differently from the classifiers' examples and from the dev set (`python -m evaluation.eval_intents`).

| | Rules | Embedding | Hybrid (deployed) |
|---|---|---|---|
| Accuracy (all 74) | 71.6 % (53) | 62.2 % (46) | **81.1 % (60)** |
| Accuracy (70 intent rows) | 70.0 % | 61.4 % | **80.0 %** |
| Asked to rephrase ("unsure") | 15 | 15 | **4** |
| Confidently wrong intent | **6** | 13 | 10 |
| Follow-ups detected | 4/4 | 3/4 | 4/4 |
| Time per question | 0.1 ms | 8.6 ms | 1.5 ms |

Correct predictions per intent:

| Intent (n) | Rules | Embedding | Hybrid |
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

Confusion matrices (rows = gold, columns = predicted; "unsure" means the user was asked to rephrase):

| Rule-based | Embedding | Hybrid |
|---|---|---|
| ![Rules](../evaluation/results/confusion_rules.png) | ![Embedding](../evaluation/results/confusion_embedding.png) | ![Hybrid](../evaluation/results/confusion_hybrid.png) |

The raw matrices are in `evaluation/results/confusion_*.csv`. Every prediction, with the embedding's nearest example, is in `predictions.csv`.

**How the two approaches fail.**

* **The rules fail on unseen wording, and mostly safely.** Unknown phrases such as "points haul", "top-three finishes", "dropped out" or "let them down" give "unsure", so the app asks instead of guessing. There are 6 wrong labels, for example "drivers on the grid in 2014" → qualifying ("grid"), and "Who won the Champions League?" → season history ("who won").
* **The embedding fails on intents worded alike, often confidently.** It has 13 wrong labels. It cannot see entity types, so "How many victories did McLaren take in 1988?" became a driver question. About 10 examples per intent leave gaps, so "Did Norris qualify in the top ten often?" became a pit-stop question.
* **The errors are complementary.** On 7 of the 15 questions where the rules were unsure, the embedding was right; on 4 it was wrong, and on 4 it was unsure too.

### 2.5 Deployment decision

**The hybrid is deployed** (`DEPLOYED_METHOD = "hybrid"`). The rules decide every question they recognise, and the embedding runs only when the rules are unsure **and** the message names at least one entity, because every template needs one. The idea came from the error analysis above, so it was checked on the dev set first. There it reached 86.4 %, against 77.3 % for the rules and 63.6 % for the embedding. On the test set it gains 9.5 points over the rules, asks to rephrase 4 times instead of 15, and still detects every follow-up. The accepted cost is 4 more confidently wrong labels than the rules (10 against 6), mostly out-of-scope questions that mention F1 names. If confident mistakes mattered more than coverage, the rules alone would be the alternative.

### 2.6 Entity extraction

* **Lexicon from the graph.** The lexicon is built once from the graph, using Part 2's catalogue plus three read-only aggregation queries. It includes full names and surnames; constructor names, refs and compact aliases ("redbull", "mercedes amg"); circuit names, cities and countries; and Grand Prix adjectives ("Hungarian"). A few aliases are added by hand (Interlagos, COTA, Checo).
* **Matching.** Accents and possessives are removed, "GP" becomes "Grand Prix", the longest phrase wins, and each word is used once. A difflib fuzzy fallback catches misspellings, at 0.85 for capitalised words and 0.90 for lower-case words. Names that are also ordinary words (Driver, Hill, May) count only when capitalised.
* **Team or driver.** A word that is both a team and a surname (Williams, McLaren, Prost) is read as the team after "at / for / with". It is read as the driver when compared with another driver ("Senna or Prost").
* **Years.** "in X" → `year`. "between", "from-to" or "X-Y" → `year_from` and `year_to`. "before" → `before_year` (exclusive), "after" → `after_year`, "since" → `year_from`, "until" → `year_to`.
* **Output.** The extractor returns IDs, not names, so the templates never fail on spelling. It also returns `mentioned`, the slots the message named, which the cache replaces, and `references` ("he", "that team"), which the cache fills.
* **Ambiguity: never guess.** Resolution follows four steps:
  1. With one candidate, use it.
  2. Keep only candidates active in the named seasons. "Schumacher in 2021" gives Mick.
  3. Use a candidate with at least 10× the race starts of all the others together. Lewis Hamilton (356 starts) beats Duncan Hamilton (5).
  4. Otherwise, ask the user, with each candidate's career years shown on a button. "How many wins did Schumacher have?" lists Michael, Ralf and Mick.

A **missing** required entity ("How many podiums did he get?" in a new session) also produces a clarifying question.

**Follow-up conversation, verified on the real graph:**

| Message | Route / intent | Entities used | From cache |
|---|---|---|---|
| How many wins did Hamilton have at Silverstone before 2020? | retrieve / driver_performance | Hamilton, Silverstone, before 2020 | |
| And in 2020? | retrieve / driver_performance | Hamilton, Silverstone, 2020 | driver, circuit |
| What about Norris? | retrieve / driver_performance | Norris, Silverstone, 2020 | circuit, season |
| What is the weather in Cairo? | out_of_scope | none | cache unchanged |
| 2021? | retrieve / driver_performance | Norris, Silverstone, 2021 | driver, circuit |
| How many points did he score in 2019? | retrieve / driver_performance | Norris, 2019 | driver ("he") |
| How many wins did Schumacher have? | clarify | asks Michael / Ralf / Mick | |

On the 55-item QA test set (section 6), Part 1 alone gets the right route, intent and entities on **54 / 55** items (`python -m evaluation.run_qa_member1`).

---

## 3. Graph retrieval (Part 2)

### 3.1 Question types

There are 8 retrieval intents with **4 templates each (32 in total)**. The checks in `python -m evaluation.check_requirements` all pass:

| Requirement | Required | Ours |
|---|---|---|
| Intents, one in each row of the brief's table | ≥ 10 | 10 (8 retrieval + prediction + out of scope) |
| Templates crossing two or more hops | ≥ 3 | 30 of 32 |
| Templates taking more than one entity | ≥ 2 | 13 of 32 |
| New relative to the 5 Milestone 2 verification queries | ≥ 6 | 26 of 32 (the other 6 generalise the M2 queries to any driver, team or season) |

One example per intent, with the live result of the matching template (results shortened to the first rows; the full table of all 32 templates is in `evaluation/question_types.md`, written by `python -m evaluation.report_tables`):

| Intent | Templates | Entities needed | Example question | Result of the matching template |
|---|---|---|---|---|
| driver_performance | `driver_season_summary`, `driver_career_summary`, `driver_results_at_circuit`, `driver_best_circuits` | driver; season, circuit or range as needed | How many wins did Hamilton have at Silverstone before 2020? | Lewis Hamilton, Silverstone: wins 6, podiums 9, avg_finish 3.46, races_started 13 |
| constructor_performance | `constructor_season_summary`, `constructor_reliability`, `constructor_best_seasons`, `constructor_top_drivers` | constructor; season or range | How reliable was Williams between 2014 and 2021? | Williams: entries 320, classified 266, reliability 0.8313 |
| head_to_head | `head_to_head_all_races`, `teammate_head_to_head`, `season_driver_comparison`, `career_comparison` | two drivers; constructor or season | Who finished ahead more often, Norris or Ricciardo at McLaren? | Norris ahead 32, Ricciardo ahead 12, shared races 44 |
| race_circuit_facts | `race_podium`, `circuit_race_history`, `circuit_location`, `circuit_top_winners` | race (GP + year) or circuit | Who won the 2019 German Grand Prix? | P1 Max Verstappen (Red Bull), P2 Sebastian Vettel, … |
| qualifying_grid | `race_biggest_gainers`, `driver_pole_positions`, `circuit_front_row_conversion`, `driver_q3_appearances` | race, driver, circuit; season | Which driver gained the most places from the grid at Monza in 2021? | Valtteri Bottas, grid 19 → finish 3, +16 |
| pit_stops_strategy | `race_fastest_pit_stops`, `race_pit_stop_summary`, `driver_pit_stop_average`, `season_fastest_pit_stops` | race, or driver + season, or season | What was the fastest pit stop at the 2023 Qatar Grand Prix? | Oscar Piastri, stop 3, lap 43, 27.489 s |
| season_history | `season_points_leaders`, `season_drivers`, `team_changes_between_seasons`, `driver_team_history` | season (two for team changes) or driver | Which drivers changed teams between 2020 and 2021? | 6 drivers: Sainz McLaren → Ferrari, Ricciardo Renault → McLaren, … |
| retirements_status | `driver_retirement_reasons`, `constructor_mechanical_rate`, `season_retirement_reasons`, `race_retirements` | driver, constructor + range, season, or race | Who retired from the 2021 Monaco Grand Prix and why? | Bottas, wheel nut, 29 laps; Leclerc, driveshaft, 0 laps |
| podium_prediction | none; routes to the prediction view | driver, race | Predict Norris at the 2024 Miami Grand Prix | opens the pre-filled prediction form |
| out_of_scope | none; refusal | none | How much does Max Verstappen earn? | "I don't have the knowledge to answer that." (no retrieval trace) |

Each intent is a family of different questions, not one sentence. The four `driver_performance` templates answer a season summary, a career summary, a record at a circuit, and a driver's best circuits.

### 3.2 Cypher templates

* **Parameters only.** Every template is parameterised (`$driver_id`, `$year_from`, `$before_date`, …). User text never reaches the query string. Optional parameters (a range, a cut-off) are `null`-guarded inside one template, so one template answers many questions.
* **Schema.** Templates respect the Milestone 2 directions, for example `(Result)-[:BY_DRIVER]->(Driver)` and `(Result)-[:FOR_RACE]->(Race)-[:AT_CIRCUIT]->(Circuit)`.
* **Small results.** Every template ends with an aggregation or a `LIMIT`, and a lint rule in `check_requirements` enforces this. Every multi-row template has a deterministic `ORDER BY` with a tie-breaker, also enforced by a lint rule (see D3 in section 7).
* **Template choice.** Within an intent, the template is picked by keywords and by which entities are present. A template earns +1 for each entity it uses and loses 5 for each named entity it would ignore. On 39 paraphrases it picks correctly 39 / 39 (`python -m evaluation.test_selection`).
* **Definitions** are fixed in each template's scope text, which is passed to the model:
  * Points are from Grand Prix results only, without sprints.
  * A pole is a start from grid slot 1. This reproduces the published totals: Hamilton 104, Senna 65.
  * An average pit-stop time counts only stops under 60 s, and the number of longer (red-flag) stops is reported.
* **Empty results.** When a template returns no rows, the system answers "The knowledge graph has no data for that question." without calling a model. Examples: pit stops before 2011, and the 2030 Monaco GP.
* **Correctness.** `python -m evaluation.verify_templates` recomputes every template's answer independently from the CSVs with pandas: **89 / 89** cases match. Seven of these cases test the `before_date` cut-off, including two cut-offs one day apart.

---

## 4. LLM layer (Part 3)

### 4.1 Grounded-answer prompt

The prompt has the three parts the brief asks for. Below is the real zero-shot prompt (prompt v2, deployed) for QA01:

```
PERSONA
You are a Formula 1 data analyst. You answer fans' questions strictly from a short extract of a Formula 1
knowledge graph that is given to you, and you never use outside knowledge.

=== CONTEXT TO ANSWER NOW ===
QUESTION: How many points did Max Verstappen score in 2021?
DETECTED INTENT: driver_performance
EXTRACTED ENTITIES: {"driver_id": 830, "year": 2021}
QUERY TEMPLATE: driver_season_summary - A driver's races started, points, wins and podiums in one season.
RESULTS: [{"driver": "Max Verstappen", "season": 2021, "points": 388.5, "wins": 10, "podiums": 18, "races_started": 22}]
SCOPE: Grand Prix results only (no sprints). Podium = finishing position 1-3; win = position 1.
...
=== END OF CONTEXT ===

TASK
Answer ONLY the question in the section "CONTEXT TO ANSWER NOW", using ONLY the results in that section.
- Plain text only ...
- Quote every number and name exactly as it appears in the results. Do not round, convert, recompute or add.
- Name a driver, team, circuit or race only if it appears in the question or the results. Add no year, count or fact of your own.
- If the question asks for several items and the results list several, give every item the results list.
- State the scope of the figures in one short sentence, using the SCOPE line.
- If the results do not contain what is needed, say the context is insufficient and say what is missing.
- Describe results only; never say something happened "because of" or "due to" something else.
- Reply with the answer only, in one to three sentences.
```

The answer from gpt-oss-120b was: *"Max Verstappen scored 388.5 points in 2021. This figure covers Grand Prix results only and excludes sprint races."*

* **Few-shot prompting** adds four worked examples. They use invented drivers and circuits, so the model cannot copy a real fact from them, and they are fenced off as "EXAMPLES … do NOT answer these".
* **Follow-ups.** When the pipeline cannot rewrite a follow-up into a standalone question, the prompt receives the earlier question as `follow_up_of` and tells the model that the entities already include the change.
* **Failure handling.** `generate_answer` never raises an exception. On a failed call, the result carries exactly "API connection error", and its answer text is a plain reading of the rows.

### 4.2 Models and setup

All three models run on the free Groq tier at temperature 0. They mix families and sizes:

* `openai/gpt-oss-120b`: large
* `openai/gpt-oss-20b`: small, same family
* `qwen/qwen3.8-27b`: medium, different family

Every model sees the same prompt and the same rows. The rows come from Part 2's live templates, frozen in `evaluation/fixtures/` so that every run sees identical context.

There are four test sets:

* 38 answerable questions
* 4 out-of-scope probes
* 8 podium explanation cases (section 5.4)
* a harder set of 18 questions: arithmetic over the rows, "second-most", and 3 unanswerable questions

### 4.3 Metrics

| Metric | Definition |
|---|---|
| Correctness | every gold number or name from the retrieved rows appears in the answer |
| Faithfulness | no number or name appears that is not in the context |
| Out-of-scope refusal | on an unanswerable item, the model says the context is insufficient |
| Explanation fidelity | share of the top local contributions (SHAP) that the explanation names |
| Also for explanations | sign errors (a direction reversed), converted values (a ratio written as a %), causal wording |
| Cost | mean latency, mean input and output tokens |

The scorer was validated by injecting known errors into 456 real answers. It caught:

| Injected error | Caught |
|---|---|
| A number changed | 98.7 % |
| An invented name | 92.1 % |
| Two numbers swapped | 91.0 % |
| A number word changed | 94.7 % |
| A false claim written only in lowercase words | 0.9 % (a known blind spot) |

Of 456 clean answers, 4 were flagged; reading them by hand showed that all 4 were real model errors. A separate hand check of 10 sampled answers agreed with the scorer on all 10 (`evaluation/hand_check.md`).

### 4.4 Model comparison (deployed prompt v2)

Main question set and out-of-scope probes:

| Model | Style | Correct % | Faithful % | Out-of-scope refusal % | Latency s | In tok | Out tok |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 100.0 | 97.4 | 100.0 | 0.64 | 784 | 113 |
| gpt-oss-120b | few | 100.0 | 100.0 | 100.0 | 0.94 | 1273 | 102 |
| gpt-oss-20b | zero | 100.0 | 100.0 | 100.0 | 0.52 | 784 | 102 |
| gpt-oss-20b | few | 100.0 | 100.0 | 100.0 | 0.98 | 1273 | 112 |
| qwen3.8-27b | zero | 100.0 | 100.0 | 100.0 | 0.67 | 798 | 97 |
| qwen3.8-27b | few | 100.0 | 100.0 | 100.0 | 1.18 | 1325 | 100 |

Latency and token counts are means over all tasks in the run. The 97.4 % cell is a real error: gpt-oss-120b wrote the garbled circuit name "Hungarowski" (section 7).

The main set does not separate the models, so the **hard set** is used to rank them:

| Model | Zero-shot | Few-shot | "Insufficient" on the 3 unanswerable items |
|---|---|---|---|
| gpt-oss-120b | 83.3 % | 72.2 % | 3 / 3 |
| gpt-oss-20b | **100 %** | **100 %** | 3 / 3 |
| qwen3.8-27b | 94.4 % | 88.9 % | 3 / 3 |

Podium explanations, with the deployed predictor prompt (8 cases per cell, 48 calls, no API errors):

| Model | Style | Fidelity % | Faithful % | Sign errors % | Converted % | Causal wording % | Latency s | In tok | Out tok |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 82.1 | 87.5* | 0 | 0 | 0 | 1.99 | 2075 | 524 |
| gpt-oss-120b | few | 78.3 | 100 | 0 | 0 | 25 | 1.94 | 2280 | 468 |
| gpt-oss-20b | zero | **88.3** | 100 | 0 | 0 | 0 | **0.88** | 2075 | 214 |
| gpt-oss-20b | few | 87.1 | 100 | 0 | 0 | 25 | 0.95 | 2280 | 207 |
| qwen3.8-27b | zero | 86.2 | 100 | 0 | 0 | 25 | 1.54 | 2328 | 331 |
| qwen3.8-27b | few | 82.1 | 100 | 0 | 0 | 0 | 1.57 | 2541 | 353 |

\*The single flag was read by hand. The scorer took "His" at the start of a sentence for a name, so this is a scorer false alarm and not a hallucination.

**Choice.** We choose **gpt-oss-20b, zero-shot**. It scores 100 % on the hard set, has the highest explanation fidelity, has no flag in any explanation metric (qwen3.8-27b few-shot is also clean, but with lower fidelity, 82.1 %), and has the lowest latency. Model size did not predict quality: the smallest model scored best. Qwen is a close second. In the app, gpt-oss-20b and qwen3.8-27b are the default side-by-side pair, and the user can choose any two of the three models.

### 4.5 What the chat compares

The chat view has two model selectors. Both models answer the same question from the same rows, and each answer card is labelled with its model id. If the key is missing or a call fails, the card still shows the wording taken from the retrieved rows, under "API connection error".

Each turn is one JSON line in `logs/turns.jsonl`, with these fields: message, intent, entities, template, Cypher and parameters, retrieved rows, prompt, answer, model, latency, input and output tokens. A question answered by two models produces two lines. Refusals, clarifications, no-data turns and predictions are logged with their own `turn_type`.

---

## 5. Podium prediction explainer (Part 2, Section 4)

### 5.1 Input

**From the chat.** For example: "Will Max Verstappen finish on the podium at Monza in 2023 if he starts from P2?"

* The message is routed to `podium_prediction`, and the app switches to the prediction view.
* `prefill(entities)` fills each field and records where its value came from:
  * **user**: values from the message (P2 → grid position);
  * **dataset**: the stored pre-race row for that driver and race;
  * **rule**: derived values (a grid slot from the message also fills the qualifying position);
  * **default**: a median value.
* Defaults that nobody supplied are shown in gray. The user can edit any field, then presses Predict.

**Manual features.** The form follows `FEATURE_SPEC`, which gives each of the 14 features a label, an input type, a unit, help text and a valid range justified from the data. A missing or out-of-range value raises `InvalidFeatures`, with one clear message per problem, and **no probability is returned**.

| Feature | Input | Valid range | Why this range |
|---|---|---|---|
| `q1_gap_pct`, `q2_gap_pct`, `q3_gap_pct`, `q_gap_pct` | number, %, or "did not set a time" | 0 to 20 % | observed 0 to 19.77 % |
| `quali_pos_imp` | integer | 1 to 34 | grids of up to 34 cars in the early years |
| `has_quali` | yes / no | 0 or 1 | 0/1 flag; when 0, no lap-time gap is allowed |
| `grid_pos` | integer | 1 to 34 | observed 1 to 34; pit-lane starters are placed behind the last car |
| `grid_zero` | yes / no | 0 or 1 | pit-lane start (130 of 24,686 starts) |
| `drv_form3`, `drv_form5` | number, or "no earlier race" | 0 to 1 | a share of the race winner's points |
| `cons_form3`, `cons_form5` | number, or "no earlier race" | 0 to 2.25 | two cars together can exceed the winner (observed up to 2.21) |
| `circuitId` | selectbox | the 77 circuits | the circuits the Milestone 1 one-hot encoder knows |
| `age` | number, years | 17 to 57 | observed 17.45 to 56.78 |

**How the pre-race features are computed.** The features come from the Milestone 1 pipeline, stored in `models/feature_table.csv`. They are never recomputed in the app.

* The form features are rolling means over **earlier** races only: sorted by date and shifted by one race.
* Qualifying and grid values are known before the start. The race result is never an input.
* Standings are not used, so the graph needs no extension.
* `drv_form3`, `cons_form3` and `age` were re-derived independently from the raw CSVs. They match the stored table on all 24,686 scored starts.

### 5.2 Prediction

`models/podium_model.joblib` is the saved Milestone 1 pipeline:

* numeric features: median imputation, then a standard scaler;
* `circuitId`: one-hot encoding;
* model: `MLPClassifier` with layers (32, 16).

The app loads this pipeline and does not refit it. It returns the probability and the class, using the Milestone 1 threshold **0.3506** (from `models/model_meta.joblib`). When the race is in the data, the actual finish is shown next to the estimate.

### 5.3 Explanation

* **SHAP and LIME, live.** SHAP uses the Milestone 1 setup: `PermutationExplainer` with an independent masker over a 100-row training background, seed 0. A fresh explainer is created for each row, so the same row always gets the same values (D7 in section 7). LIME uses `LimeTabularExplainer` with 5000 samples and 8 features.
* **What the prompt receives.**
  * the probability and the threshold;
  * the feature values;
  * the top 3 positive and top 3 negative SHAP contributions, in percentage points;
  * the SHAP global importance ranking from Milestone 1 (grid position, qualifying position, driver form over 5 races first);
  * four graph facts, all retrieved with `before_date = race date`, so only races strictly before the scored race count: the driver at this circuit, the season so far, the career, and the team's reliability over 3 seasons.
* **Rules in the prompt.** Each contribution is given as a positive size plus a direction word ("pushed the estimate up by about 16 points"). Ratios stay as given. A contribution is described as what the model *relies on*, never as a cause. The words "because", "due to", "led to" and "caused" are not allowed.
* **In the view.** The SHAP or LIME plot is shown beside the language-model explanation. If the call fails, a rule-based `fallback_explanation` with the same facts is shown instead.

### 5.4 Explanation cases

The cases are listed in `evaluation/explanation_cases.json` (`python -m evaluation.explanation_cases`). There are **8 cases**: 3 predicted podium and 5 predicted non-podium.

| Case | Driver, race | Probability | Predicted | Actual |
|---|---|---|---|---|
| True positive | Max Verstappen, 2023 Abu Dhabi GP | 83.7 % | podium | P1 |
| False positive | Charles Leclerc, 2022 Spanish GP | 78.2 % | podium | P20 (retired) |
| Pole, strong team | George Russell, 2022 São Paulo GP | 56.2 % | podium | P1 |
| False negative | Pierre Gasly, 2024 São Paulo GP | 0.04 % | not podium | P3 |
| True negative | Guanyu Zhou, 2023 Singapore GP | ≈ 0 % | not podium | P12 |
| Borderline | Lewis Hamilton, 2023 Belgian GP | 35.0 % (threshold 35.1 %) | not podium | P4 |
| Pit-lane start | Sergio Pérez, 2023 Australian GP | 0.5 % | not podium | P5 |
| No earlier race | Oliver Bearman, 2024 Saudi Arabian GP | 10.1 % | not podium | P7 |

In the Verstappen case, the strongest upward contribution is driver form over the last 5 races, at about +19.6 points; the grid slot (P1) comes next. In the Pérez case, the pit-lane start pushes the estimate down by about 11.2 points. For Bearman, three of the four graph facts have no earlier data. The explanation says so instead of inventing a record.

---

## 6. User interface and QA test set (Parts 4 and 2)

### 6.1 Streamlit application

**Chat view.**

1. The conversation history stays in one thread, including clarifying questions. Ambiguous names appear as buttons that carry the driver ID, so the user's answer is not re-parsed (see issue 11 in section 8).
2. Two model selectors produce two labelled answers side by side.
3. A **retrieval trace** has the following tabs:
   * the intent and entity chips, marked when filled from the cache;
   * the Cypher query and its parameters;
   * the raw rows;
   * for results that form a graph, the subgraph: a Graphviz drawing, a node table, an edge table and relationship statements such as `(Result)-[:BY_DRIVER]->(Driver)`. Scalar results (an average, a maximum) are shown only as values.
4. An out-of-domain question gets a refusal with **no** retrieval trace.
5. The **session cache** panel in the sidebar shows the cached intent and entities, so a follow-up such as "And in 2020?" visibly reuses the previous driver.

**Prediction view.**

1. The form is pre-filled from the chat, with gray defaults, or filled in by hand with validation.
2. The view shows the probability, the predicted class and the actual finish when the race is known.
3. The SHAP or LIME plot is shown next to the LLM explanation.

There is no image input, voice input or generated-chart path.

### 6.2 QA test set (55 items)

`evaluation/qa_test_set.json` covers every kind of item the brief asks for. The gold facts are the rows returned by the correct template **at evaluation time**, not hand-written numbers.

| Kind | Items | What is checked |
|---|---|---|
| answer | 32 | intent, entities and template (4 per retrieval intent) |
| follow_up | 6 | the cache fills the missing slots |
| out_of_scope | 6 | refused, and the cache is unchanged |
| clarify_ambiguous | 3 | asks which driver or race (Schumacher, Verstappen, Silverstone 2020) |
| clarify_missing | 2 | asks for the missing driver or race |
| no_data | 4 | gives the no-data message (pit stops in 2005, the 2030 Monaco GP, …) |
| predict | 2 | routed to the podium prediction |

Results (`python -m evaluation.run_qa`):

| Mode | Result |
|---|---|
| Oracle (gold intent and entities; retrieval, clarification and refusal only) | 55 / 55 |
| Full pipeline (`--pipeline app_adapter:answer_turn`), re-run for this report | **54 / 55** |

The one failure is QA41, "How many podiums did Verstappen get in 2016?". The system answers for Max Verstappen instead of asking whether Max or Jos is meant (section 7).

### 6.3 Integration check

The integrated application was run from a clean clone of the repository, with the live Neo4j graph and the live Groq models, and driven through Streamlit's test harness. A direct question gave two labelled answers; a follow-up reused the cached driver; a podium question showed the subgraph drawing, node table, edge table, relationship statements, Cypher and raw rows; an empty result gave the no-data message; "Schumacher" asked which driver was meant; out-of-domain questions were refused with no trace; an invalid API key showed "API connection error" in both columns with the plain reading of the rows; and a prediction request opened the pre-filled prediction page (Norris at the 2024 Miami Grand Prix: podium, 49.7 %, actual P1).

---

## 7. Error analysis

The failures are grouped by the stage that produced them.

### 7.1 Intent stage (Part 1, test set)

| Example | Gold → predicted | Cause |
|---|---|---|
| "Who will be champion in 2027?" | out_of_scope → season_history | "champion" is a season-history cue; future events have no explicit cue yet |
| "What is Leclerc's helmet design?" | out_of_scope → retirements_status (hybrid) | rules unsure; the embedding puts F1-flavoured questions near F1 intents |
| "Who were the drivers on the grid in 2014?" | season_history → qualifying_grid | the word "grid" |
| "Total victories for Kimi Raikkonen across his career?" | driver_performance → head_to_head | a comparison-type ("more") cue fired |
| "What usually ended Alonso's races early?" | retirements_status → unsure | unseen wording; the user is asked to rephrase (safe) |

Out of scope is the weakest intent for every method: 3 of 8 correct.

### 7.2 Entity stage

* **QA41, "Verstappen" without a first name.** The system picks Max instead of asking. Max has many more race starts than Jos, but not 10× more, so the dominance rule does not fire. The season filter keeps only drivers active in 2016, and Jos had retired, so Max is the only candidate left. Strictly the answer is correct, but the test set expects a question, because the brief's example asks.
* Fixed during development: "Which **driver** gained…" matched the 1960s driver Paddy Driver. Fuzzy matching read "better" as Mike Beuttler. "Senna or Prost" read Prost as the team Prost Grand Prix. See issues 5, 6 and 9 in section 8.

### 7.3 Query stage (found and fixed)

* **D3.** Two templates had no deterministic order, so a different Neo4j version returned rows in another order (Silverstone 2020 had two races). The fix was `ORDER BY` with a tie-breaker everywhere, plus a lint rule.
* **D4.** "Pole" counted from qualifying position 1 gave Hamilton 107, and Senna only 3, because qualifying data starts in 1994. Redefining a pole as a start from grid slot 1 gives the published 104 and 65.
* **D5.** Hamilton's 2021 average pit stop came out at 214.77 s, because a few red-flag stops are stored as minutes. The fix averages stops under 60 s, giving 23.81 s, and reports the 7 longer stops.
* **D6.** The explanation facts were cut off by year, which drops earlier races of the same season. The fix is a `before_date` parameter (`ra.date < date($before_date)`).

### 7.4 Model misread the rows (Part 3)

| Run | Item | What happened |
|---|---|---|
| v1, gpt-oss-120b, few-shot | QA03, QA13 | "The context does not contain a question to answer." The worked examples looked like the real question. |
| v1, gpt-oss-120b, zero-shot | QA04 (Hamilton's best circuits since 2015) | named only Silverstone, although the rows list five circuits |
| hard set, Qwen | H16 (fastest vs. fifth-fastest stop of 2019) | 19.062 − 15.069 written as 4.003 instead of 3.993 |
| hard set, gpt-oss-120b | H03, H04, H10, H16, H18 | refused to subtract, because of the rule "do not recompute" |

### 7.5 Hallucination

| Run | Item | Answer | Why |
|---|---|---|---|
| v1, gpt-oss-120b | QA04 | "…shared drives before 1979 are excluded." | 1979 appears in no row and no scope text |
| v2, gpt-oss-120b | QA04 | "…and Hungarowski[…]ng (wins 4)" | garbled circuit name; the numbers are right |
| v1, gpt-oss-120b, few-shot | Russell explanation | "…no wins or podiums at Interlagos" | the context calls the circuit by its graph name, not "Interlagos" |
| v1 explanations | Bearman, Pérez | "added −2.1 points", "Because the probability is …" | sign wording and causal wording |

The full examples are in `docs/llm_error_examples.md`. No LLM-stage failure came from the intent, entity or query stages, because the LLM evaluation feeds gold intents and entities.

### 7.6 Prediction model

The explanation cases also show where the saved model is wrong. These are limits of the Milestone 1 model, not of the language model, and the explanations report them honestly.

* **Pierre Gasly, 2024 São Paulo GP**: probability 0.04 %, finished third. A surprise podium that the pre-race features (grid P13, a Q2 gap of 5.62 %) cannot predict.
* **Charles Leclerc, 2022 Spanish GP**: probability 78.2 %, finished 20th after retiring. A retirement is not visible before the race.
* **Lewis Hamilton, 2023 Belgian GP**: probability 35.0 % against a threshold of 35.1 %, so classed not podium, and he finished fourth. A borderline case the threshold decides by 0.1 point.

---

## 8. Experiments and improvements

### 8.1 Zero-shot vs. few-shot (same models, same rows)

| | Zero-shot | Few-shot |
|---|---|---|
| Input tokens (main set) | ≈ 780 | ≈ 1270 to 1325 |
| Latency (main set) | 0.52 to 0.67 s | 0.94 to 1.18 s |
| Correctness (main set) | 100 % (all 3 models) | 100 % (all 3 models) |
| Hard set | 120b 83.3 · 20b 100 · Qwen 94.4 | 120b 72.2 · 20b 100 · Qwen 88.9 |
| Explanation fidelity (deployed prompt) | 120b 82.1 · 20b 88.3 · Qwen 86.2 | 120b 78.3 · 20b 87.1 · Qwen 82.1 |

**Decision: zero-shot.** It uses about 38 % fewer input tokens and is faster. Quality is equal on the main set and equal or better on the hard set and on explanation fidelity, for all three models. With one run on small sets, the quality gaps of a few points are within noise; the cost difference is not.

### 8.2 Before and after: weakest metric on the first run

On the first run (prompt v1), the weakest metrics were in the explanations: **sign errors in 12.5 to 37.5 % of explanations**, converted values in up to 25 %, and causal wording in up to 25 %. There was also the few-shot confusion above. Prompt v2 made four changes:

1. The examples are fenced off, followed by a "CONTEXT TO ANSWER NOW" marker.
2. Answers are plain text.
3. Ratios stay as given.
4. An explanation rule block requires a positive size plus a direction word, with no + or − signs, and bans "because", "due to", "led to" and "caused".

| Metric (range over 6 model × style cells) | v1 (before) | v2 (after) |
|---|---|---|
| Correctness | 94.4 to 100 % | 100 % |
| Faithfulness | 97.4 to 100 % | 97.4 to 100 % |
| **Explanation sign errors** | **12.5 to 37.5 %** | **0 %** (also 0 % with the deployed prompt) |
| Converted values | 0 to 25 % | 0 % |
| Causal wording | 0 to 25 % | 0 to 12.5 % (local prompt); 0 to 25 % (deployed prompt) |
| Explanation fidelity | 64.2 to 88.3 % | 82.1 to 93.3 % (local); 78.3 to 88.3 % (deployed) |

Sign errors, unit conversions and the few-shot confusion are fixed, and the fix held after integration. Causal wording is only partly fixed. With the predictor's deployed prompt, "because" and "due to" came back in 3 of the 6 cells (2 of 8 answers in each).

### 8.3 Improvements made to overcome limitations

| # | Issue found | Step taken | Effect |
|---|---|---|---|
| 1 | The rules said "unsure" on unseen wording; the embedding was confidently wrong on look-alike intents | **Hybrid classifier**: rules first, embedding only when the rules are unsure and an entity is named; validated on the dev set first | test accuracy 71.6 → 81.1 %; asks to rephrase 15 → 4 times |
| 2 | The embedding thresholds were too strict | tuned `MIN_SCORE` and `MARGIN` on the dev set | dev accuracy 50.0 → 63.6 % |
| 3 | "And in 2020?" scored just under the minimum and nearly became season_history | short follow-up openers decided before the thresholds | follow-ups 4/4 |
| 4 | Team QA run: "laps led" and "standings after round 5" were answered from the wrong template | explicit out-of-scope cues for lap-level and round-by-round data | QA46 and QA49 refused |
| 5 | The template selector scored 29/39 on new paraphrases | entity credit and penalty; whole-word keywords; ranges only where optional | 39/39 |
| 6 | Saved results kept only 2 rows, so top-N questions looked wrong (correctness 65.8 to 78.9 %) | rebuilt full rows from the live templates (`make_fixtures.py`) | correctness 94.4 to 100 % |
| 7 | The SDK retried silently, so calls looked like 5 to 20 s | `max_retries=0` and our own rate-limit handling, timing only the successful attempt | real latencies of 0.5 to 2 s |
| 8 | The fallback explanation said "because of" a feature | reworded it; narrowed the causal detector | 8/8 fallbacks free of causal language |
| 9 | The same row gave different SHAP values on a second call | a fresh, seeded explainer per row | identical contributions |
| 10 | The scorer missed invented names at the start of a sentence | rewrote it and validated it with injected errors | invented names caught 92.1 % |
| 11 | Answering a clarification by typing "Max Verstappen (2015-2024)" re-parsed the years as a range | candidates shown as buttons that carry the driver ID | no re-parsing |
| 12 | A follow-up such as "What about Lando Norris?" reached the model joined to the earlier question and lost its meaning, so the model said it had no context | the pipeline rewrites the follow-up into a standalone question with tolerant name matching; a `follow_up_of` note in the prompt is the safety net | follow-ups answered correctly |

**One example in detail: the "laps led" question (issue 4).** During the team QA run, "How many laps did Lewis Hamilton lead at Silverstone in 2019?" was answered, because "led" matched the cue for "led the championship". The answer was faithful to the rows it got, but it did not answer the question, because the graph has no lap-by-lap data. We added explicit out-of-scope cues for "laps led", "fastest lap", "lap times" and "after round N", and re-ran the whole QA set. QA46 and QA49 are now refused.

**Accuracy vs. caution on the hard set.** The v2 rule "do not round, convert, recompute or add" made gpt-oss-120b refuse simple subtractions. Replacing that one rule with permission to compute from the rows gave 100 % on the hard set. A re-run of the main set with this rule kept faithfulness at 100 % for all three models. We still deploy the stricter v2 rule, because it protects against invented numbers, and the trade-off is reported here.

### 8.4 Qualitative sheet (two raters)

`evaluation/qualitative_sheet.py` writes the 40 items into a sheet: 4 per intent, for all 10 intents. Each of the 3 models answered all 40, zero-shot with prompt v2, giving **120 answers**. Two raters scored every answer separately for fluency from 1 to 5, and added a causal-language flag (Y/N). They used the written rubric in `evaluation/results_llm/qualitative_rubric.txt`, summarised here:

| Score | Fluency |
|---|---|
| 1 | hard to read: broken grammar or garbled text |
| 2 | awkward: understandable, but clumsy or confusing |
| 3 | acceptable: clear, but stilted, repetitive or cluttered |
| 4 | fluent: reads naturally, small blemishes only |
| 5 | excellent: natural, concise and well organised |

Causal flag = Y when the answer presents a fact or a feature as the *cause* of a result.

| Model | Rater 1 | Rater 2 | Mean | Causal flag |
|---|---|---|---|---|
| gpt-oss-120b | 3.92 | 3.80 | 3.86 | 0 / 40 |
| gpt-oss-20b | 3.48 | 3.27 | 3.38 | 1 / 40 |
| qwen3.8-27b | 4.03 | 3.90 | **3.96** | 4 / 40 |

The raters agreed closely:

| Measure | Value |
|---|---|
| Exact agreement | 83.3 % |
| Within one point | 100 % |
| Weighted kappa (quadratic) | 0.85 |
| Pearson correlation | 0.87 |

**Finding: accuracy and readability trade off.** gpt-oss-20b is the most accurate model but scored lowest on fluency. It often pastes the scope text word for word, or answers in fragments. Four of the five causal flags are Qwen refusing an out-of-scope probe with "… because …". In the app these questions are refused before any model is called, so users do not see these answers.

---

## 9. Remaining limitations

* **Out-of-scope detection is the weakest intent** (3 of 8 on the test set). F1-flavoured questions the graph cannot answer ("helmet design", "ticket price", "who will be champion in 2027") look like in-domain questions. Further work could add more out-of-scope cues and examples, or check that the extracted entities fit the chosen template.
* **QA41.** A bare "Verstappen" with a season is resolved by the season filter instead of being asked about.
* **The rules need a new pattern for every new phrasing.** The embedding has only about 10 examples per intent and cannot see entity types. The dev set has only 22 questions, so the thresholds are approximate.
* **The template choice inside an intent** uses keywords and entities; it is not learned.
* **Small, single-run evaluations.** There are 8 explanations per cell, so "25 %" means 2 answers. The main QA set is saturated (about 100 % everywhere), and only the 18-item hard set separates the models.
* **The scorer** cannot see a false claim written in lowercase words, wrong reasoning, or a confused answer whose final number is right.
* **Causal wording** still appears in some explanations with the deployed predictor prompt. The next step, not yet done, is to move the rule block before the context and re-run.
* **gpt-oss-20b's fluency.** Asking for the scope "in your own words, in one short sentence" might fix this; it has not been tested.
* **The prediction model** misses surprise podiums and retirements (section 7.6). SHAP and LIME describe what the model relies on, not what causes a podium. The explanations are written to say so.
* **Data scope.**
  * Points are Grand Prix results only, without sprints, so season totals can differ from official ones.
  * Pit-stop data starts in 2011.
  * A hypothetical race outside the data has no stored pre-race values, so its form starts from defaults and no graph facts are fetched.
* **Infrastructure.** One provider (Groq) with a free-tier quota of about 200k tokens per model per day. The LLM fixtures are a snapshot of Part 2's templates.

---

## Appendix: how to reproduce

```
streamlit run app.py                                           # the application (needs Neo4j, .env with GROQ_API_KEY)
python -m evaluation.eval_intents                              # intent accuracy and confusion matrices
python -m evaluation.run_qa_member1                            # Part 1 on the QA set
python -m evaluation.check_requirements                        # template rules and schema
python -m evaluation.verify_templates                          # templates vs. pandas, 89 cases
python -m evaluation.run_qa --pipeline app_adapter:answer_turn # 55-item QA set, full pipeline
python -m evaluation.explanation_cases                         # the 8 explanation cases
python evaluation/run_llm_eval.py --tag improved --report-only # LLM metrics from the saved answers
python evaluation/hard_eval.py --run --tag hard                # hard set
python evaluation/validate_scorer.py                           # scorer validation
python evaluation/qualitative_report.py --sheet evaluation/results_llm/qualitative_sheet_scored.csv
```
