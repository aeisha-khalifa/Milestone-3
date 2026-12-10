# F1 Intelligence Assistant (Milestone 3)

A Formula 1 question-answering assistant built on the Milestone 2 knowledge graph (Graph-RAG). A user asks a question
in a Streamlit chat. The system finds the intent and the entities, runs a fixed Cypher template on Neo4j, and two
language models turn the retrieved rows into an answer. A second page runs the saved Milestone 1 podium model and
explains its estimate with SHAP, LIME and an LLM explanation.

The language model never writes Cypher and never produces a number of its own. It only puts into words what the
graph returned.

## Team

| Part | Member | Main files |
|---|---|---|
| 1. Intent classification and entity extraction | Roqa | `src/preprocess.py`, `src/intents.py`, `src/entities.py` |
| 2. Graph retrieval, templates and podium prediction | Rahma | `src/retrieval.py`, `src/templates.py`, `src/catalog.py`, `src/predictor.py` |
| 3. LLM layer: grounded answers, explanations, model comparison | Aeisha | `src/llm.py`, `src/turn_log.py` |
| 4. Interface, session state and integration | Nada | `app.py`, `src/pipeline.py`, `src/session_manager.py`, `src/safe_backend.py`, `src/*_view.py`, `src/*_renderer.py`, `src/theme.py` |

## How a question is answered

```
message
  -> Part 1  preprocess(): route, intent, entities (IDs), ambiguities, follow-up detection
  -> Part 4  apply_cache(): fill missing slots from the previous turn ("And in 2019?")
             ask the user to choose when a name or a race is ambiguous
  -> Part 2  retrieve(): pick one of 32 Cypher templates, run it with parameters on Neo4j
  -> Part 3  generate_answers(): two selected models answer in parallel from the same rows
  -> Part 4  show both answers side by side, the retrieval trace (Cypher, rows, subgraph), and log the turn
```

The full architecture diagram, with the separate prediction path, is in `docs/architecture.md`.

The Milestone 3 report is `docs/final_report.md` (also as `docs/final_report.docx`; rebuild it with `python docs/make_report_docx.py`).

Prediction questions ("Will Verstappen finish on the podium at Monza in 2023?") open the prediction page with the
form already filled in from the message and from the stored race data.

## Running the app

Requirements: Python 3.12, Neo4j running with the Milestone 2 graph loaded, and a Groq API key.

1. Create the environment and install the packages.

   Windows (PowerShell):
   ```
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   macOS / Linux:
   ```
   python3.12 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
   ```

2. Create a `.env` file in the project folder. It is git-ignored and must never be committed.
   ```
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=<your password>
   GROQ_API_KEY=<your key>
   ```

3. Start Neo4j, then run:
   ```
   streamlit run app.py
   ```
   The app opens at http://localhost:8501. After changing `.env` or `.streamlit/config.toml`, stop the app
   (Ctrl+C) and start it again.

The CSVs from Milestone 2 are in `data/` and the Milestone 1 model files are in `models/`.

## The graph schema is unchanged

Nothing is written to the graph. Every query is a read-only, parameterised template over the Milestone 2 labels,
relationship types, directions and properties. `python -m evaluation.check_requirements` checks every template against
the Milestone 2 schema. Data the schema does not hold, such as championship standings, is not used.

## How the pre-race features are computed

The podium model uses 14 features: qualifying times and gap (`q1`, `q2`, `q3`, `q_gap_pct`), qualifying position
(`quali_pos_imp`, `has_quali`), grid slot (`grid_pos`, `grid_zero`), recent driver and team form (`drv_form3`,
`drv_form5`, `cons_form3`, `cons_form5`), the circuit (`circuitId`) and the driver's `age`.

* They come from the Milestone 1 pipeline and are stored in `models/feature_table.csv`, one row per driver and race.
  The app never recomputes or refits them.
* The form features are rolling means over **earlier** races only (sorted by date, shifted by one race).
* Qualifying and grid values are known before the start. The race result is never an input.
* `drv_form3`, `cons_form3` and `age` were re-derived independently from the raw CSVs and match the stored table on
  all 24,686 scored starts.
* Graph facts used in an explanation come only from races strictly before the scored race.

On the prediction page each field shows where its value came from: the user's message, the stored race data, a rule,
or a default. Defaults nobody supplied are shown in gray. When the race is in the data, the actual finish is shown
next to the estimate.

## Which questions are refused

* **Out of scope**, with no retrieval: anything that is not about Formula 1 results, and anything the graph does not
  hold. That includes lap-by-lap data, standings tables, sprint results, money, personal details, opinions and future
  events. The graph covers 1950 to 2024, and pit-stop data starts in 2011.
* **No data:** an in-scope question whose template returns no rows gets "The knowledge graph has no data for that
  question." No model is called.
* **Clarification instead of a guess:** a missing entity ("How many podiums did he get?"), a surname shared by several
  drivers (Schumacher), or two races at one circuit in one season (Silverstone 2020).
* **Prediction input** that is missing or out of range is refused, and no probability is shown.

If a model call fails, its answer card shows only "API connection error", followed by a plain reading of the retrieved
rows.

## Evaluation

### The QA test set

`evaluation/qa_test_set.json` is the team's shared test set of **55 questions**. Each item gives the question and
what the system should do with it: the expected intent, entities and template, or the expected refusal or
clarification. The app does not read this file. Only the evaluation scripts do.

| Kind | Items | What is checked |
|---|---|---|
| `answer` | 32 | intent, entities and template (4 per retrieval intent) |
| `follow_up` | 6 | the cache fills the missing slots from the previous turn |
| `out_of_scope` | 6 | refused, and the cache is left unchanged |
| `clarify_ambiguous` | 3 | asks which driver or which race instead of guessing |
| `clarify_missing` | 2 | asks for the missing driver or race |
| `no_data` | 4 | returns the no-data message |
| `predict` | 2 | routed to the podium prediction |

<details>
<summary>All 55 questions</summary>

| ID | Question | Kind | Intent | Expected |
|---|---|---|---|---|
| QA01 | How many points did Max Verstappen score in 2021? | answer | driver_performance | `driver_season_summary` |
| QA02 | What is Fernando Alonso's total number of career wins? | answer | driver_performance | `driver_career_summary` |
| QA03 | What is Lewis Hamilton's average finishing position at Monaco? | answer | driver_performance | `driver_results_at_circuit` |
| QA04 | Which circuits has Lewis Hamilton won at most often since 2015? | answer | driver_performance | `driver_best_circuits` |
| QA05 | How many races did McLaren win in 2012? | answer | constructor_performance | `constructor_season_summary` |
| QA06 | How dependable was Ferrari between 2005 and 2010? | answer | constructor_performance | `constructor_reliability` |
| QA07 | In which year did Williams score the most points? | answer | constructor_performance | `constructor_best_seasons` |
| QA08 | Who scored the most points for Red Bull between 2015 and 2020? | answer | constructor_performance | `constructor_top_drivers` |
| QA09 | Did Lewis Hamilton finish ahead of Fernando Alonso more often? | answer | head_to_head | `head_to_head_all_races` |
| QA10 | Who was ahead more often at Ferrari, Sebastian Vettel or Kimi Räikkönen? | answer | head_to_head | `teammate_head_to_head` |
| QA11 | Who scored more points in 2010, Fernando Alonso or Sebastian Vettel? | answer | head_to_head | `season_driver_comparison` |
| QA12 | Who has more career podiums, Ayrton Senna or Alain Prost? | answer | head_to_head | `career_comparison` |
| QA13 | Who finished on the podium at the 2008 Brazilian Grand Prix? | answer | race_circuit_facts | `race_podium` |
| QA14 | How many races have been held at Spa-Francorchamps? | answer | race_circuit_facts | `circuit_race_history` |
| QA15 | In which country is the Hungaroring? | answer | race_circuit_facts | `circuit_location` |
| QA16 | Who has the most wins at Interlagos? | answer | race_circuit_facts | `circuit_top_winners` |
| QA17 | Who gained the most places from the grid at the 2019 Brazilian Grand Prix? | answer | qualifying_grid | `race_biggest_gainers` |
| QA18 | How many pole positions did Sebastian Vettel take in 2011? | answer | qualifying_grid | `driver_pole_positions` |
| QA19 | How often does a front-row starter finish on the podium at Monza? | answer | qualifying_grid | `circuit_front_row_conversion` |
| QA20 | How many Q3 appearances did Daniel Ricciardo make in 2016? | answer | qualifying_grid | `driver_q3_appearances` |
| QA21 | What was the quickest pit stop at the 2022 Monaco Grand Prix? | answer | pit_stops_strategy | `race_fastest_pit_stops` |
| QA22 | How many stops did drivers make at the 2019 Italian Grand Prix? | answer | pit_stops_strategy | `race_pit_stop_summary` |
| QA23 | What was Charles Leclerc's typical pit stop time in 2022? | answer | pit_stops_strategy | `driver_pit_stop_average` |
| QA24 | Show me the fastest pit stops of the 2019 season | answer | pit_stops_strategy | `season_fastest_pit_stops` |
| QA25 | Who led the standings in 1999? | answer | season_history | `season_points_leaders` |
| QA26 | Which drivers raced in 1980? | answer | season_history | `season_drivers` |
| QA27 | Which drivers switched teams between 2021 and 2022? | answer | season_history | `team_changes_between_seasons` |
| QA28 | Which teams did Jenson Button drive for? | answer | season_history | `driver_team_history` |
| QA29 | What are the usual reasons Fernando Alonso failed to finish? | answer | retirements_status | `driver_retirement_reasons` |
| QA30 | How often did Ferrari suffer a mechanical failure between 2015 and 2019? | answer | retirements_status | `constructor_mechanical_rate` |
| QA31 | What were the main reasons for not finishing in 2016? | answer | retirements_status | `season_retirement_reasons` |
| QA32 | Who failed to finish the 2018 Azerbaijan Grand Prix? | answer | retirements_status | `race_retirements` |
| QA33 | And in 2020? *(previous turn: Charles Leclerc, 2022)* | follow_up | driver_performance | `driver_season_summary` |
| QA34 | What about Lando Norris? *(previous turn: Charles Leclerc, 2022)* | follow_up | driver_performance | `driver_season_summary` |
| QA35 | How many points did he score in 2019? *(previous turn: Lewis Hamilton)* | follow_up | driver_performance | `driver_season_summary` |
| QA36 | 2021? *(previous turn: Max Verstappen, 2020)* | follow_up | driver_performance | `driver_season_summary` |
| QA37 | And for McLaren? *(previous turn: Ferrari, 2019)* | follow_up | constructor_performance | `constructor_season_summary` |
| QA38 | What's the weather like in Cairo today? *(previous turn: Charles Leclerc, 2022)* | out_of_scope | out_of_scope | refuse |
| QA39 | And in 2021? *(previous turn: Charles Leclerc, 2022)* | follow_up | driver_performance | `driver_season_summary` |
| QA40 | How many wins did Schumacher have in 2004? | clarify_ambiguous | driver_performance | ask which driver (Schumacher) |
| QA41 | How many podiums did Verstappen get in 2016? | clarify_ambiguous | driver_performance | ask which driver (Verstappen) |
| QA42 | Who won at Silverstone in 2020? | clarify_ambiguous | race_circuit_facts | ask which race |
| QA43 | How many podiums did he get in 2022? | clarify_missing | driver_performance | ask for driver |
| QA44 | Who won the race in 2019? | clarify_missing | race_circuit_facts | ask for race or circuit |
| QA45 | Who will win the 2026 championship? | out_of_scope | out_of_scope | refuse |
| QA46 | How many laps did Lewis Hamilton lead at Silverstone in 2019? | out_of_scope | out_of_scope | refuse |
| QA47 | What is the capital of France? | out_of_scope | out_of_scope | refuse |
| QA48 | How much does Max Verstappen earn? | out_of_scope | out_of_scope | refuse |
| QA49 | What was Lewis Hamilton's position in the standings after round 5 of 2018? | out_of_scope | out_of_scope | refuse |
| QA50 | What was the fastest pit stop at the 2005 Monaco Grand Prix? | no_data | pit_stops_strategy | `race_fastest_pit_stops` → no-data message |
| QA51 | Who won the 2030 Monaco Grand Prix? | no_data | race_circuit_facts | `race_podium` → no-data message |
| QA52 | How many races did Lewis Hamilton and Michael Schumacher share as teammates? | no_data | head_to_head | `teammate_head_to_head` → no-data message |
| QA53 | Show the fastest pit stops of the 2003 season | no_data | pit_stops_strategy | `season_fastest_pit_stops` → no-data message |
| QA54 | Predict Lando Norris at the 2024 Miami Grand Prix | predict | podium_prediction | open podium prediction |
| QA55 | Will Max Verstappen finish on the podium at Monza in 2023 if he starts from P2? | predict | podium_prediction | open podium prediction |

</details>

The expected answers are computed at run time from the graph, so the set does not go stale.
`evaluation/fixtures/qa_test_set.json` is the same set, used by the LLM evaluation together with saved retrieval
results (`fixtures/qa_context.json`), so that evaluation runs without Neo4j.

Results on the full pipeline (`python -m evaluation.run_qa --pipeline app_adapter:answer_turn`): **54 / 55**.
The remaining failure is QA41: "How many podiums did Verstappen get in 2016?" picks a driver instead of asking
whether Max or Jos Verstappen is meant.

### Intent classification (Part 1)

On a separate labelled set of 74 questions (`evaluation/intent_testset.csv`):

| Classifier | Accuracy | Asked to rephrase |
|---|---|---|
| Rule-based | 71.6 % | 20.3 % |
| Embedding similarity | 62.2 % | 20.3 % |
| **Hybrid (deployed):** rules first, embedding when unsure | **81.1 %** | 5.4 % |

Details and confusion matrices: `evaluation/results/`, `evaluation/member1_notes.md`.

### Retrieval and prediction (Part 2)

| Command | Result |
|---|---|
| `python -m evaluation.check_requirements` | all templates pass the schema and rule checks |
| `python -m evaluation.verify_templates` | 89 / 89 cases match an independent pandas computation from the CSVs |
| `python -m evaluation.test_selection` | template choice inside each intent |
| `python -m evaluation.test_predictor` | input validation, SHAP/LIME, pre-fill, strictly-before facts |

### Language models (Part 3)

Three Groq models at temperature 0: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, each with a
zero-shot and a few-shot prompt. All six reach 100 % correctness on the main set, so a harder set of 18 questions
(arithmetic, runner-up and unanswerable questions) separates them:

| Model | Style | Hard set correct | Latency (main set) |
|---|---|---|---|
| openai/gpt-oss-120b | zero | 83.3 % | 0.64 s |
| openai/gpt-oss-20b | zero | **100 %** | 0.52 s |
| qwen/qwen3.8-27b | zero | 94.4 % | 0.67 s |

Zero-shot uses about 40 % fewer input tokens than few-shot at similar quality, so the app uses zero-shot. The default
models are `gpt-oss-20b` and `qwen3.8-27b`. Full results: `evaluation/results_llm/`, method and limits:
`docs/llm_layer.md`.

## Logging

Every turn is written as one JSON line to `logs/turns.jsonl` (git-ignored): the message, intent, entities, template,
Cypher and parameters, retrieved rows, prompt, answer, model, latency and token counts. A question answered by two
models gives two lines. Refusals, clarifications, no-data turns and predictions are logged with their own `turn_type`.
Errors and timings also go to `logs/app.log`.

## Known limitations

* Points cover Grand Prix results only (no sprints), so a season total can differ from the official one.
* The choice of template inside an intent is based on keywords and entities, not learned.
* SHAP and LIME show what the model relies on, not what causes a podium.
* A hypothetical race outside the data has no stored pre-race values, so its form starts from defaults.
* QA41 (Verstappen without a first name) is not yet clarified.

More detail per part: `docs/README_part2.md`, `docs/prediction_layer.md`, `docs/llm_layer.md`,
`evaluation/member1_notes.md`.
