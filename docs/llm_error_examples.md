# LLM-side error examples (Part 3), grouped by pipeline stage

Source: `evaluation/results_llm/{baseline,improved,hard}/per_item.csv` and `calls.jsonl`, checked against `evaluation/hand_check.md`.
Quoted answers are exact. "v1" is the baseline prompt, "v2" the improved one. Single run, temperature 0.

Scope note: this evaluation feeds the language model the gold intent, entities and rows, so it measures the last stage only.
No failure below comes from the intent, entity or query stage; those errors (wrong intent, wrong entity, wrong or empty rows)
belong to Parts 1 and 2 and are analysed in their sections. Unsupported-claim and fidelity scores use the retrieved rows as truth.

## Stage 4a: the model ignored the rows
| Run | Item | Answer | Why it is a failure |
|---|---|---|---|
| v1, gpt-oss-120b, few-shot | QA03 "What is Lewis Hamilton's average finishing position..." | "The context does not contain a question to answer. Please provide the question you would like answered." | The rows held the answer (4.59). The worked examples looked like the real question and confused the model. Same on QA13 (podium of the 2008 Brazilian GP). |
Fix: v2 fences the examples ("EXAMPLES ... do NOT answer these", then "CONTEXT TO ANSWER NOW"). Both items are correct in v2.

## Stage 4b: the model added something that is not in the rows (hallucination)
| Run | Item | Answer | Why |
|---|---|---|---|
| v1, gpt-oss-120b, zero-shot | QA04 Hamilton's best circuits since 2015 | "...shared drives before 1979 are excluded." | The year 1979 is in no row and no scope text. |
| v1, gpt-oss-120b, few-shot | explanation 1095-847 (George Russell, 2022 Sao Paulo) | "...before this race Russell had no wins or podiums at Interlagos..." | The circuit is not named Interlagos in the context (the data uses another name). By the strict definition this is a name from outside the context. |
| v2, gpt-oss-120b, zero-shot | QA04 | "...Circuit de Spa-Francorchamps (wins "4") and Hungarowski[zero-width space]ng (wins "4")." | A garbled circuit name (the row says Hungaroring). Numbers are right. The scorer caught it ("Hungarowski"). |

## Stage 4c: the model misread or under-used the rows
| Run | Item | Answer | Why |
|---|---|---|---|
| v1, gpt-oss-120b, zero-shot | QA04 "Which circuits has Lewis Hamilton won at most often since 2015?" | "Lewis Hamilton has won most often at Silverstone Circuit with 7 wins (out of 11 races started) since 2015." | The rows list five circuits (Silverstone 7, Barcelona 5, Bahrain 4, Spa 4, Hungaroring 4). The answer gives only the first, so it is incomplete. Marked incorrect (missing 5, 4 and Barcelona). v2 added the rule "give every item the results list". |
| hard set, v2, Qwen (zero and few) | H16 "How much quicker was the fastest pit stop of the 2019 season than the fifth fastest?" | "The fastest pit stop ... was 15.069 seconds, while the fifth fastest was 19.062 seconds. The difference between them is 4.003 seconds." | Wrong arithmetic: 19.062 - 15.069 = 3.993. |
| hard set, v2, gpt-oss-120b (zero and few) | H03, H04, H10, H16, H18 (differences and a fraction) | says the context "does not provide" the difference or fraction | Both input numbers were listed. The v2 rule "do not round, convert, recompute or add" made it refuse to subtract. With that rule replaced at run time by permission to compute from the rows, gpt-oss-120b scored 100 % on all 18 (`results_llm/hard_arith`). |
| hard set, v2, gpt-oss-120b few-shot under the arithmetic rule | H16 | right number but with visible scratch work ("= 398? Wait correct calculation ... Let's recalc ... = 3993 ms") | Scored correct because the right number is present. The scorer cannot see a confused answer. |

## Stage 4d: explanation errors (podium predictions, 8 cases per cell)
| Run | Case | What the answer did | Type |
|---|---|---|---|
| v1, Qwen, zero-shot | 1122-860 (Oliver Bearman, no earlier race) | "...his qualifying position (P11), which added -2.1 points." and "...the lack of data on his recent form ... resulted in a -2.2 point adjustment." | Sign wording: a downward contribution written as "added -2.1". The scorer flagged contributions written with the wrong sign for this case in gpt-oss-20b (zero-shot) and in Qwen (zero- and few-shot) in v1. |
| v1, gpt-oss-120b, zero-shot | 1100-815 (Sergio Perez, pit-lane start) | "Because the probability is far under the cut-off, the model's estimate is 'not podium'." | Causal wording ("because"). Borderline: it explains the label from the probability, not a podium cause, but the instruction was to avoid causal words. Scorer also found a contribution written with the wrong sign. |
| v1, gpt-oss-120b, zero-shot | 1113-855 (Guanyu Zhou) | "Alfa Romeo's reliability over the prior three seasons was 86.21 %." | Unit conversion: the context gives a ratio (0.8621), the answer writes a percentage. |
| v1, gpt-oss-20b, few-shot | 1095-847 (George Russell) | a contribution that pushes DOWN written with a plus sign (the scorer flagged "pushed DOWN but written +3.9") | Direction error. |
| v2, gpt-oss-20b, few-shot | 1122-860 | one "because" in the explanation | The only causal wording left after v2 (1 of 48 explanation answers). |

Counts: v1 sign errors 12.5 to 37.5 % of the 8 explanations per cell, v2 0 %; unit conversions up to 25 % in v1 and 0 % in v2;
causal wording up to 25 % in v1 and 12.5 % in one cell of v2. v2 fixed these with an explanation rule block
(positive size plus a direction word, no signs, ratios as given, no "because", "due to", "led to" or "caused").

## What the scorer cannot see (so these errors, if present, are not counted)
* A false claim written without digits or capitalised words (caught in 0.9 % of injected cases).
* Wrong reasoning, or a confused answer whose final number is right.
* Explanation answers were not read one by one in the hand check.
