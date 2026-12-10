# Error analysis

Failures are grouped by the stage that produced them. Stages: intent, entity, template routing, query, clarification,
refusal, model misread (the answer lost or changed values of the retrieved rows), hallucination (the answer added a number,
a name or a causal claim that is not in the context).

## 1. Question-answering test set

55/55 items passed.

| kind | passed | total |
|---|---|---|
| answer | 32 | 32 |
| follow_up | 6 | 6 |
| out_of_scope | 6 | 6 |
| clarify_ambiguous | 3 | 3 |
| clarify_missing | 2 | 2 |
| no_data | 4 | 4 |
| predict | 2 | 2 |

No failures in this run.

Intent classification, entity extraction and the language model were not part of this run (oracle mode).

## 2. Language-model answers: misreads and hallucinations

The language-model answers were scored by the LLM layer's own evaluation (`evaluation/run_llm_eval.py`), which compares every answer with the rows the template returned, and the flagged answers were then read by hand (`evaluation/hand_check.md`). Detailed examples are in `docs/llm_error_examples.md`.

Main question set, 38 questions x 3 models, zero-shot and few-shot:

| Prompt | Answers | Model ignored the rows or left values out | Added a fact not in the rows |
|---|---|---|---|
| v1 (first prompt) | 228 | 3 (gpt-oss-120b: two few-shot answers said "the context does not contain a question"; one zero-shot answer listed only one of five circuits) | 1 (an invented year, "1979") |
| v2 (deployed prompt) | 228 | 0 | 1 (a garbled circuit name, "Hungarowski") |

Podium explanations (8 cases per model and style): with the first prompt, 12.5 to 37.5 % had a contribution with the wrong sign and up to 25 % converted a fraction to a percentage. With the deployed prompt neither occurred, but causal wording ("because", "due to") appeared in 3 of 6 model/style cells.

`check_answer` in this file was tried on these answers and not used: it flags correct short answers as misreads and treats a curly apostrophe or a narrow space in a name as an invented name, so most of its flags were false alarms.

## 3. Failures found and fixed during development

**D1 (template routing (intent -> template))**
- Problem: On 39 new paraphrases the first selector scored 29/39 (74 %). Root causes: (a) one year was expanded into a year range for every template, so 'Who took part in 2005?' went to team_changes_between_seasons, which needs two different seasons; (b) a template that cannot use an entity the user named (a constructor) was not penalised; (c) the keyword 'at ' matched inside 'what about'.
- Fix: Range expansion only where the range is optional; +1 credit for a used entity and -5 for an ignored one; whole-word keyword matching; shared phrasing for both head-to-head templates.
- Evidence: 29/39 -> 39/39 paraphrases; 32/32 self-consistency; re-tested after every later change. Caveat: a few synonyms were added after seeing the failures, so 39/39 is not a held-out figure.

**D2 (template routing (intent -> template))**
- Problem: The new 55-item test set found 54/55 routing: 'Which circuits has Lewis Hamilton won at most often since 2015?' went to driver_career_summary. Both templates matched one keyword; 'since' and 'between' (range words I had put on the career template) made them tie.
- Fix: Removed the range words from the career template; added the missing synonyms ('won at most', 'most often', 'which track') to driver_best_circuits.
- Evidence: run_qa --validate-only: 1 problem -> 0 problems; selection suites unchanged (32/32, 39/39, 5/5).

**D3 (query)**
- Problem: On Neo4j 2 of 82 verification cases failed although the numbers were right: race_pit_stop_summary had no ORDER BY, and race_biggest_gainers broke ties arbitrarily, when a circuit hosted two races in one season (Silverstone 2020). Cypher guarantees no row order without ORDER BY, so a different engine returned another order. The first engine tested had hidden this by luck.
- Fix: A deterministic ORDER BY with a tie-breaker in every multi-row template, plus a lint rule that rejects a multi-row template without ORDER BY.
- Evidence: 80/82 on Neo4j; after the fix 82/82 against the independent CSV computation (re-run `python -m evaluation.verify_templates` on Neo4j to confirm); the lint rule was shown to catch the exact bug (mutation test).

**D4 (query (definition))**
- Problem: 'Pole positions' counted from qualifying position 1 gave Hamilton 107 poles; the published figure is 104. It also covers only 1994 onwards (Ayrton Senna: 3 instead of 65).
- Fix: Pole = starting from grid slot 1 (all seasons). Reproduces the published totals: Hamilton 104, Schumacher 68, Senna 65, Vettel 57, Prost 33, Alonso 22.
- Evidence: Formula 1's own driver page lists 104 poles for Hamilton; counts checked against the CSVs for 6 drivers.

**D5 (query (definition))**
- Problem: The average pit-stop time for Lewis Hamilton in 2021 came out at 214.77 s: a few red-flag stops of over a minute, stored as minutes:seconds, wrecked the mean.
- Fix: Average over stops shorter than 60 s; the number of longer stops is reported (7) and the scope text says so.
- Evidence: 214.77 s -> 23.81 s with 7 stops reported as excluded.

**D6 (query (cut-off))**
- Problem: The explanation must use facts from races strictly before the scored race, but the templates filtered by year, which wrongly drops earlier races of the same season (or includes later ones).
- Fix: An optional before_date on four templates (ra.date < date($before_date)); every fact query carries the race date.
- Evidence: A pair of cases one day apart (before 2024-05-05 and before 2024-05-06, the Miami Grand Prix date) both match the CSV computation; before 2024-05-05 Lando Norris had 5 race starts in 2024.

**D7 (explanation)**
- Problem: The same row explained twice gave different SHAP values: the explainer keeps a running random state.
- Fix: A fresh explainer with seed 0 per explained row (same set-up as Milestone 1).
- Evidence: test_predictor: 'the same row gives identical contributions on a second call' failed, then passed.

**D8 (hallucination (causal wording))**
- Problem: The plain fallback explanation said the estimate went up 'because of' a feature, which presents a contribution as a cause (forbidden by the brief). The causal-language detector also falsely flagged 'results in the graph'.
- Fix: Reworded the fallback; narrowed the detector to phrases that claim a cause.
- Evidence: On the 8 explanation cases generated on the project Neo4j: fallback text free of causal language 8/8, names every top contribution 8/8.

**D9 (entity)**
- Problem: Writing the test set showed that surnames used in the brief's own examples are ambiguous in the data: Hamilton (Lewis, Duncan), Verstappen (Max, Jos), Senna (Ayrton, Bruno), Rosberg (Nico, Keke), Schumacher (3 drivers). A strict 'ask when a name matches more than one driver' rule would also ask about 'Hamilton' in the headline example.
- Fix: Open decision for Member 1 (strict asking, or a documented tie-break such as 'the driver with the most race starts, named in the answer'). The test set uses full names for in-domain items and includes Schumacher and Verstappen as ambiguity items.
- Evidence: catalog.drivers_by_surname returns 2-3 drivers for each of these surnames.
