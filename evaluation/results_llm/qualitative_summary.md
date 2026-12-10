# Qualitative evaluation summary

Rows in the sheet: 120. Scored by rater 1: 120, by rater 2: 120, by both: 120. Causal flag filled: 120.
Answers are from prompt style(s): zero.

## Fluency (1 to 5) and causal language, per model

| Model | Answers | Mean rater 1 | Mean rater 2 | Mean of both | SD of both | Causal flag Y |
|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | 40 | 3.92 | 3.80 | 3.86 | 0.74 | 0 of 40 (0.0 %) |
| openai/gpt-oss-20b | 40 | 3.48 | 3.27 | 3.38 | 0.64 | 1 of 40 (2.5 %) |
| qwen/qwen3.8-27b | 40 | 4.03 | 3.90 | 3.96 | 0.68 | 4 of 40 (10.0 %) |
| ALL MODELS | 120 | 3.81 | 3.66 | 3.73 | 0.73 | 5 of 120 (4.2 %) |

## Mean fluency (both raters) per intent and model

| Intent | openai/gpt-oss-120b | openai/gpt-oss-20b | qwen/qwen3.8-27b |
|---|---|---|---|
| constructor_performance | 4.25 | 3.62 | 4.25 |
| driver_performance | 4.00 | 3.25 | 4.75 |
| head_to_head | 4.50 | 3.62 | 4.38 |
| out_of_scope | 3.75 | 4.00 | 3.00 |
| pit_stops_strategy | 3.75 | 3.00 | 3.50 |
| podium_prediction | 3.12 | 3.75 | 3.88 |
| qualifying_grid | 3.62 | 3.25 | 4.25 |
| race_circuit_facts | 3.62 | 2.75 | 3.38 |
| retirements_status | 3.88 | 3.25 | 3.88 |
| season_history | 4.12 | 3.25 | 4.38 |

## Agreement between the two raters (fluency)

| Measure | Value |
|---|---|
| Answers scored by both | 120 |
| Exact agreement | 83.3 % |
| Within one point | 100.0 % |
| Mean absolute difference | 0.17 |
| Weighted kappa (quadratic) | 0.85 |
| Weighted kappa (linear) | 0.78 |
| Pearson correlation | 0.87 |

Reading: kappa 0 is chance, 1 is perfect. About 0.4 to 0.6 is moderate, 0.6 to 0.8 substantial, above 0.8 almost perfect. With a 1 to 5 scale and short answers, 'within one point' is the figure most readers expect. If most answers get 4 or 5 from both raters, kappa can look low even though they agree; say so.

### Answers where the raters differ by 2 points or more (0)

None.

## Answers flagged as causal language (5)

| Sheet line | Item | Model |
|---|---|---|
| 78 | QA30 | openai/gpt-oss-20b |
| 100 | QA38 | qwen/qwen3.8-27b |
| 103 | QA45 | qwen/qwen3.8-27b |
| 106 | QA46 | qwen/qwen3.8-27b |
| 109 | QA47 | qwen/qwen3.8-27b |

## Problems found in the sheet

None.
