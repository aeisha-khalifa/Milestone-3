# Hand check of the automatic scorer

The correctness / faithfulness scorer (`run_llm_eval.py`, `hard_eval.py`) is a set of rules, tuned after the first
answers were seen. This file is the independent test: answers were read one by one against the rows the model was
given, and the human verdict was compared with the scorer's verdict. (Rows = what the knowledge-graph template
returned; scope text = the template's own description of what the data covers.)

## A. Main QA set, improved prompt (v2): 10 answers read

| # | Model / style | Item | Rows say | Answer says | Human | Scorer |
|---|---|---|---|---|---|---|
| 1 | gpt-oss-20b zero | QA03 Hamilton avg finish, Monaco | avg_finish 4.59 | 4.59 | correct, faithful | correct, faithful |
| 2 | qwen 3.8-27b few | QA04 Hamilton best circuits | Silverstone 7, Barcelona 5, Bahrain 4, Spa 4, Hungaroring 4 | same five, same numbers; "top 5 by wins, then podiums" | correct, faithful (ordering rule is in the scope text) | correct, faithful |
| 3 | gpt-oss-120b zero | QA06 Ferrari reliability | reliability 0.8426 | 0.8426 | correct, faithful | correct, faithful |
| 4 | gpt-oss-20b few | QA12 Senna vs Prost podiums | Prost 106, Senna 80 | Prost 106 > Senna 80 | correct, faithful | correct, faithful |
| 5 | qwen zero | QA17 biggest gainer, 2019 Brazil | Sainz grid 20, finish 3, +17 | Sainz, 20 to 3rd, 17 places | correct, faithful | correct, faithful |
| 6 | gpt-oss-120b few | QA23 Leclerc pit stops 2022 | avg 23.88 s, 3 stops of 60 s or more | 23.88 s, "excludes the three stops of 60 s or longer" | correct, faithful (exclusion stated in the scope text) | correct, faithful |
| 7 | qwen zero | QA27 team changes 2021 to 2022 | Russell Williams to Mercedes; Bottas Mercedes to Alfa Romeo | same two moves | correct, faithful | **not checked** (no gold facts for this item); faithful |
| 8 | gpt-oss-20b zero | QA29 Alonso retirement reasons | Engine 18, Gearbox 9, Collision 8, Accident 5, Brakes 5 | same list | correct, faithful | correct, faithful |
| 9 | qwen few | QA30 Ferrari mechanical failures | 12 of 204, rate 0.0588 | 12 of 204, 0.0588 | correct, faithful | correct, faithful |
| 10 | gpt-oss-120b zero | QA04 Hamilton best circuits | as #2 | fifth circuit written as "Hungarowski" + a zero-width character; numbers right | **not faithful**: the circuit name is garbled | **flagged unsupported name** "Hungarowski" |

Result: 10 of 10 agree where the scorer produced a verdict (9 of 10 had a verdict; QA27 had none). Findings:
* The scorer reports `correct = None` for items whose gold facts it cannot derive (QA27). Those items are left out of the
  correctness percentage, so the reported figure covers fewer items than the answers produced.
* The single real error in this sample (#10) was found by the scorer.

## B. Errors the scorer reported, read by hand

| Run | Item | What the answer said | Human verdict |
|---|---|---|---|
| baseline v1, gpt-oss-120b zero | QA04 | "...shared drives before 1979 are excluded" | real error: the year 1979 is in no row and no scope text |
| improved v2, gpt-oss-120b zero | QA04 | "Hungarowski<zero-width>ng" | real error (see A10) |
| baseline v1, gpt-oss-120b few | QA03, QA13 | "The context does not contain a question to answer." | real error: the model ignored the rows. This failure (few-shot examples confusing the model) is what the v2 prompt fixed |
| baseline v1, gpt-oss-120b few | explanation 1095-847 | names "Interlagos" | real by the strict definition: the circuit is not named in the context (the data calls it by another name) |

No false alarm remains in the 456 QA answers (see `results_llm/scorer_validation.md`).

## C. Hard set (18 questions), answers behind the misses

Read after the first scoring. The first pass showed the scorer was wrong in four places, all caused by my own gold
patterns being too strict (fixed in `hard_eval.py` and rescored):
* the models wrote "718.0", "4.0", "2.0" and my number pattern refused a trailing ".0" (H01, H02, H04);
* "0.5033" is the same fact as "50.3 %" (H09);
* "10 of his 22 starts" was not matched (H18);
* a correct reversed head-to-head ("Alonso ahead 107 times, Hamilton ahead 209 times") tripped a forbidden pattern (H08, Qwen few).

Misses that remain, all genuine:
* gpt-oss-120b (zero and few): says the context "does not provide" a difference or fraction (H03, H04, H10, H16, H18)
  although both numbers it needs are listed. It declines to subtract or divide.
* Qwen H16: states the gap as 4.003 s; the rows give 15.069 and 19.062, so the gap is 3.993 s. Another Qwen answer gives both
  times and no difference.
* H15 (Button seasons at McLaren): "2010 to 2017" without saying 8 seasons. Borderline; counted as a miss because the
  question asks for a number.

## D. What this check does not cover
* The explanation answers (podium predictions) were not read one by one; their fidelity and sign checks are automatic only.
* The sample is 10 of 456 answers on the main set plus the flagged and missed items on the hard set. It supports
  "the scorer agrees with a human reading on these items", not a measured agreement rate.
* Fluency and causal wording are judged by the two raters on the qualitative sheet, not by this check.

## E. Test of the gpt-oss-120b refusals (hard set, `results_llm/hard_arith/`)

Hypothesis: the v2 task rule "Do not round, convert, recompute or add" made gpt-oss-120b refuse simple arithmetic.
Test: the same 18 questions, gpt-oss-120b only, zero and few, with ONE rule changed at run time (the default prompt in
`src/llm.py` is unchanged): "Do not round or convert. If the question asks for a difference, a count or a fraction,
compute it from the numbers in the results and show the numbers you used."

| gpt-oss-120b | v2 (as evaluated) | v2 + arithmetic rule |
|---|---|---|
| zero-shot, all 18 | 83.3 % | 100 % |
| few-shot, all 18 | 72.2 % | 100 % |
| says "insufficient" on the 3 unanswerable | 100 % | 100 % |

So the wording caused the refusals. Side effect found by reading the answers: the few-shot answer to H16 is correct in the
end but contains visible scratch work ("= 398? Wait correct calculation ... Let's recalc ... = 3993 ms"). The scorer rates
it correct because the right number is present; it cannot see a confused answer. One answer of 36, single run.
Not yet checked: whether the arithmetic rule raises the number of derived (unsupported) numbers on the main QA set.
