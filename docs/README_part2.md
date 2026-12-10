## Graph retrieval, podium prediction and evaluation

This part answers questions from the Milestone 2 knowledge graph with fixed Cypher templates, and runs the saved
Milestone 1 podium model with a live explanation. The language model never writes Cypher and never produces a number:
it only turns retrieved rows, SHAP contributions and graph facts into sentences.

### Run it (macOS / Linux)
```
python3.12 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
cp .env.example .env          # then fill in the real Neo4j password and the LLM key; .env is never committed
```
Needs: Neo4j running with the Milestone 2 graph loaded (`Create_kg.py`), the nine Milestone 2 CSVs in `data/`, and the
Milestone 1 artefacts in `models/`.

### The graph schema is unchanged
Nothing is written to the graph. Every query is a read-only, parameterised template over the Milestone 2 labels,
relationship types, directions and properties; `evaluation/check_requirements.py` parses every template against the
Milestone 2 schema. Data that is not in the schema (standings) is not used: the final model features do not need it.

### How the pre-race features are computed
The 14 features come from the Milestone 1 pipeline, stored in `models/feature_table.csv` (one row per driver and race), and
are never recomputed or refitted in the app. Form features (`drv_form3/5`, `cons_form3/5`) are rolling means of **earlier**
races only (sorted by date, shifted by one race). Qualifying gaps, grid slot and qualifying position are known before the
start; the race result is never used. `drv_form3`, `cons_form3` and `age` were re-derived independently from the raw CSVs
and match the stored table on all 24,686 scored starts. Graph facts used in an explanation come only from races whose date
is strictly before the scored race (`before_date`).

### Which questions are refused
* **Out of scope** (no retrieval, no trace): anything not about Formula 1 results, and anything the graph does not hold:
  lap-by-lap data, championship standings tables, sprint results, constructor results, money, personal details, opinions,
  and future events (for example the 2026 champion). The graph covers 1950-2024; pit-stop data starts in 2011.
* **In scope but empty**: "The knowledge graph has no data for that question." The model is not asked to fill the gap.
* **Clarification instead of a guess**: a missing entity ("How many podiums did he get?") and an ambiguous one
  (a surname shared by several drivers, or two races at one circuit in a season).
* **Prediction input** that is missing or outside the valid range is refused and no probability is returned.

### Question types
8 retrieval intents with 4 templates each (32 in all), plus `podium_prediction` and `out_of_scope`.
`python -m evaluation.report_tables` writes the table of intents, entities, example questions and live results.

### Evaluation scripts
| Command | What it checks |
|---|---|
| `python -m evaluation.check_requirements` | the brief's rules on every template, statically (schema, directions, parameters, ordering) |
| `python -m evaluation.test_selection` | which template of an intent is chosen for a question |
| `python -m evaluation.verify_templates` | every template against an independent pandas computation from the CSVs |
| `python -m evaluation.test_predictor` | input validation, SHAP/LIME, pre-fill, strictly-before facts |
| `python -m evaluation.explanation_cases` | the explanation cases (predicted podium and non-podium) |
| `python -m evaluation.run_qa` | the 55-item question test set; gold computed at run time; `--pipeline` plugs in the full system |
| `python -m evaluation.error_analysis` | failures grouped by stage, plus the failures found and fixed during development |

### Known limitations
Points are Grand Prix results only (no sprints), so a season total can differ from the official one. A shared drive can
give a driver two results in a race. The template choice inside an intent is keyword-and-entity based, not learned.
The explanation features describe what the model relies on, not what causes a podium; a hypothetical race outside the data
has no stored pre-race values, so its form starts from defaults and no graph facts are fetched without a race date.