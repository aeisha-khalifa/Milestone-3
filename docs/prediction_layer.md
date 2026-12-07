# Podium prediction and explanation (Section 4)

## How the pre-race features are computed
The 14 features come from the Milestone 1 pipeline and are stored in `models/feature_table.csv` (one row per
driver and race). The application never refits anything: it loads `models/podium_model.joblib` (imputation, scaling,
circuit one-hot and the neural network) and the Milestone 1 threshold (0.3506) from file.

Leakage rules (same as Milestone 1):
* Every "last N races" feature (`drv_form3/5`, `cons_form3/5`) is a rolling mean of **earlier** races only: the values
  are sorted by race date and shifted by one race, so the scored race never contributes to its own feature.
* Qualifying gaps, grid slot and qualifying position are known before the lights go out; the race result is never used.
* Season standings are **not** used (they are post-race values), so no data outside the Milestone 2 schema is needed
  and the graph is not extended.
* Independent check: `drv_form3`, `cons_form3` and `age` were re-derived from the raw CSVs and match the stored table on
  100 % of the 24,686 scored starts.

For a known race, the stored row is looked up. For any other situation the user enters the 14 values by hand.

## The graph schema is unchanged
The prediction path only **reads** the graph, through the same Cypher templates as the question path. The Section 4
facts (driver at this circuit, season so far, career, team reliability) all receive `before_date = race date`, so only
races strictly earlier than the scored race are counted.

## What is refused
* A prediction request with a missing or out-of-range value: no probability is returned (`InvalidFeatures`, with one
  message per problem). Valid ranges come from the data (`FEATURE_SPEC` explains each one).
* Lap-time gaps with "no qualifying result".
* The language model is never asked for a number: it only turns the probability, the SHAP contributions and the
  retrieved facts into sentences. If the call fails, `fallback_explanation` shows the same facts.

## Functions the interface needs
`FEATURE_SPEC` (form design), `prefill(entities)` (chat -> form, with a `source` per field: user / dataset / rule /
default), `validate_features`, `run_prediction(values, context)`, `shap_figure`, `lime_figure`,
`explanation_context`, `build_explanation_prompt`, `fallback_explanation`.

## Tests
```
python -m evaluation.test_predictor        # validation, SHAP/LIME, pre-fill, strictly-before facts
python -m evaluation.explanation_cases     # the 8 explanation cases -> evaluation/explanation_cases.json
```