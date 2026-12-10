# Scorer validation (injected errors)

Run on 456 real answers (baseline + improved, 3 models x 2 styles). Free, no API calls; reproduce with `python evaluation/validate_scorer.py`.

| Test | What was done | Caught | Rate |
|---|---|---|---|
| clean | unmodified answers (these should NOT be flagged) | 4 flagged of 456 | 0.9% |
| number | one number replaced by an unused value | 390 of 395 | 98.7% |
| name | one known name replaced by an invented name | 396 of 430 | 92.1% |
| swap | two entities' numbers exchanged | 81 of 89 | 91.0% |
| word | a number word replaced by another | 36 of 38 | 94.7% |
| lowercase | false claim in lowercase words only | 4 of 456 | 0.9% |

Clean answers that were flagged (each was read by hand):

- openai/gpt-oss-120b zero QA04
- openai/gpt-oss-120b few QA03
- openai/gpt-oss-120b few QA13
- openai/gpt-oss-120b zero QA04

Hand verdict on those flags (all four are real model errors, none is a scorer false alarm): QA03 and QA13 (gpt-oss-120b, few-shot, baseline v1 prompt) answered 'The context does not contain a question to answer'; QA04 (gpt-oss-120b, zero-shot) invented the year 1979 in the baseline run and wrote the garbled name 'Hungarowski<zero-width>ng' in the improved run.

Reading: the scorer finds changed or invented numbers and names and most swapped numbers. It cannot see a false claim that contains no digit and no capitalised word (lowercase test), nor wrong reasoning. A 100% score therefore means 'no unsupported digit / name / number word / swap detected', not 'no error'. The scorer was tuned after seeing the answers; the hand check (hand_check.md) is the independent test.
