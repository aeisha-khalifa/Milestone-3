# Member 1 notes: intent classification and entity extraction

Running log of every design decision, result, issue and fix for Section 1.a and the extraction part of 1.b.
The report section is written from this file.

## 1. What Member 1 owns
| Brief requirement | Where |
|---|---|
| Rule-based classifier (keywords, patterns, paraphrases) | `src/intents.py` → `RuleClassifier` |
| Neural classifier: embedding similarity with minimum score and margin | `src/intents.py` → `EmbeddingClassifier` |
| Follow-ups keep the cached intent | `src/intents.py` → `is_follow_up` (the cache itself is Member 4's) |
| A low similarity alone never means out-of-scope | `EmbeddingClassifier.decide` |
| Labelled set ≥ 50 questions, ≥ 4 per intent, out-of-scope included, worded differently | `evaluation/intent_testset.csv` (74 rows) |
| Accuracy + confusion matrix per approach, deployment justified | `evaluation/eval_intents.py` → `evaluation/results/` |
| Entity extraction: drivers, constructors, circuits, races, seasons / ranges | `src/entities.py` → `extract` |
| Full name or surname, constructor aliases, circuit name or city | the lexicon in `src/entities.py` |
| Missing or ambiguous entity → ask, never guess | `ambiguous` + `clarification` (missing: Member 2's `MissingParameter`) |

## 2. Pipeline order and interfaces
- Order: **entities first, then the intent.** The rule-based classifier uses entity *types* as tie-breakers
  (two drivers → head-to-head; a constructor and no driver → constructor performance).
- Label set: `templates.INTENTS` (Member 2), 10 labels = 8 retrieval intents + `podium_prediction` + `out_of_scope`.
  The extra (10th) intent is `retirements_status` (uses the Status node).
- Extractor output keys (contract with Member 2): `driver_id, driver_id_2, constructor_id, circuit_id, gp_name,
  year, year_from, year_to, before_year (exclusive), after_year (exclusive)`. IDs, not names, so the templates
  never fail on spelling. Also returned: `names`, `mentioned` (slots the message named: the cache replaces only
  these), `ambiguous` (+ a ready-made `clarification` question), `references` (he / that team / that race /
  that circuit / that season → filled from the cache), `notes` (why each name was chosen).
- Classifier output: `{label, status: ok | unsure | follow_up, method, scores, candidates}`.
- `classify()` is the single entry point; `DEPLOYED_METHOD` selects the classifier; `get_classifier()` builds each
  classifier once (the embedding model takes seconds to load).

## 3. Rule-based classifier: design
- Weighted regex cues per intent: specific cues 3-4 ("pole", "pit stop", "predict", "reliab…", "vs"),
  generic cues 1 ("points", "wins", "podiums", "score", "how did X do"), shared by driver and constructor
  performance on purpose: the entity hint decides between them.
- Entity hints (+2 second driver → head-to-head; +1 driver; +1 constructor without driver; +1 GP name or circuit
  without driver). Applied only after a keyword fired, so "Hamilton 2019?" stays a follow-up.
  "he / his" counts as a driver; an *ambiguous* driver ("Schumacher") also counts (`hint_entities`).
- Ties: fixed PRIORITY order, most specific first; driver before constructor (a results question with no team
  named is about a driver).
- Out-of-scope: an explicit cue (salary, weather, tyres, sprint, "who will win…") at least as strong as every
  in-domain cue; or no cue + no F1 vocabulary + no entity. Otherwise "unsure" (ask to rephrase).

## 4. Embedding classifier: design
- Model `sentence-transformers/all-MiniLM-L6-v2`: trained for sentence similarity, ~90 MB, fast on CPU, local,
  free, deterministic (same question → same answer, so the evaluation is reproducible).
- 103 example phrasings (10-12 per intent) embedded once; `normalize_embeddings=True` → dot product = cosine.
- Intent score = similarity of its **closest** example (max, not mean: an intent covers different sub-questions).
- Minimum score and margin → "unsure". Out-of-scope only when the nearest examples are the out-of-scope ones.
- Why not the LLM-classifier option: an API call per message (latency, rate limits), not deterministic, can
  return a label outside the list; the embedding is local, free, fast and reproducible.

## 5. Entity extraction: design
- Lexicon built once from the graph: Member 2's `catalog.py` + three static read-only aggregation queries
  (driver career years and race count, constructor years and race count, which circuit hosted which race).
- Aliases generated from the graph (full name, surname, constructor name / ref / compact form "redbull",
  circuit name, city, country, GP adjective "Hungarian") + a few hand aliases (Interlagos, COTA, Checo, merc …).
- Matching: accents removed, possessives dropped, "GP" → "Grand Prix", longest phrase first, each word used once.
- Fuzzy fallback (difflib) for misspellings: 0.85 for a Capitalised word, 0.90 for a lower-case word.
- Names that are also ordinary / F1 words (Driver, Hill, May, March, Arrows …) only count when Capitalised.
- A word that is both a team and a surname (Williams, McLaren, Prost) is the **team** after "at / for / with"
  or when no other driver is named, and the **driver** when compared with another driver ("Senna or Prost").
- Years: in X → `year`; between / from-to / X-Y → `year_from`, `year_to`; before → `before_year`;
  after → `after_year`; since → `year_from`; until → `year_to`; two loose years → a range.

### Ambiguity rule (never guess)
1. one candidate → use it
2. the message names seasons → keep candidates active in those seasons ("Schumacher in 2021" → Mick;
   "Germany 2019" → Hockenheim, the only German circuit that hosted a race in 2019)
3. one candidate has ≥ `DOMINANCE` (10) × the race starts of all others together → use it
   (Lewis Hamilton 356 vs Duncan Hamilton 5)
4. otherwise ask, listing the candidates with their career years ("Schumacher": Michael / Ralf / Mick;
   "Verstappen": Max / Jos; "Senna": Ayrton / Bruno; "races in Italy": Monza / Imola / Pescara / Mugello)

## 6. Development checks (not the reported accuracy)
| Check | Result |
|---|---|
| Member 2's 32 template example questions (rules, with entities) | 32/32 |
| Member 2's 39 paraphrases (`evaluation/test_selection.py`), extract → classify | 39/39 |
| `evaluation/test_member1.py`: 66 hand-checked cases (entities + rule intent; 7 added after the team QA run) | 66/66 |
| Manual runs against the real graph (Hamilton, Schumacher, redbull, …) | all correct |

## 7. Issues found during development and how they were fixed
| # | Issue | Fix |
|---|---|---|
| 1 | Driver vs constructor questions tied without entities ("How many points did Ferrari…") | entity-type hints; PRIORITY driver before constructor |
| 2 | "How many races did Alonso win" read as race facts ("how many races") | pattern narrowed to "how many Grands Prix / held at" |
| 3 | Missing cues: "winner", "who was better", "score", "highest scoring", "raced for", "ended races", "how did X do", "better driver" | cues added (from dev questions and Member 2's paraphrases, never from the test set) |
| 4 | "And in 2020?" scored 0.4491, just under the minimum: one point higher and it would become `season_history` | short follow-up openers decided **before** the thresholds (≤ 5 words, unless a strong match ≥ 0.60) |
| 5 | "Which **driver** gained…" matched the 1960s driver Paddy Driver | names that are ordinary words only match when Capitalised |
| 6 | Fuzzy matching read "better" as the driver Mike Beuttler | stricter cut-off (0.90) for lower-case words; "better" added to the stop list |
| 7 | "the Hungarian circuit" not recognised | GP adjectives map to the circuits that hosted that Grand Prix |
| 8 | "Schumacher at Spa" classified as race facts: the ambiguous driver gave no hint | `hint_entities` counts ambiguous slots and pronouns as mentioned |
| 9 | "Senna or Prost" read Prost as the team Prost Grand Prix | context rule for team / surname clashes (see §5) |
| 10 | The `python -m src.intents` test tool classified without entities, unlike the app | the tool now extracts entities first |
| 11 | Answering a clarification by typing "Max Verstappen (2015-2024)" re-parsed the years as a range | integration rule for Member 4: candidates as buttons that fill the ID; never re-parse the answer |
| 12 | Embedding thresholds 0.45 / 0.04 too strict (asked to rephrase too often) | tuned on the DEV set (see §8) |
| 13 | Team QA run (QA10): "Vettel or Kimi Räikkönen at Ferrari" got no intent: two drivers but no comparison word | two named drivers with no other cue = head-to-head (unless it opens like a follow-up: "What about Norris and Piastri?") |
| 14 | Team QA run (QA46): "laps led" was answered (matched "led the championship") but the graph has no lap-by-lap data | explicit out-of-scope cues: laps led, fastest lap, lap times / records |
| 15 | Team QA run (QA49): "standings after round 5" was answered with the season total; the graph has no round-by-round standings | explicit out-of-scope cues: after round / race N, mid-season |
| 16 | "**Driver** standings…" at the start of a sentence matched the driver Paddy Driver (capitalised) | F1 / question words are never a name on their own, capitalised or not |
| 17 | App test: "Who is the best driver ever?" (rules unsure, no entity) → the embedding guessed an intent → the template asked "which circuit?" | hybrid uses the embedding only when the message names at least one entity (every template needs one); otherwise "please rephrase". None of the questions the hybrid fixed in the evaluation is affected (all name an entity) |

## 8. Threshold tuning (DEV set, 22 questions, never the test set)
| Setting | Dev accuracy |
|---|---|
| Before: `MIN_SCORE = 0.45`, `MARGIN = 0.04` | 50.0% |
| After: `MIN_SCORE = 0.375`, `MARGIN = 0.02` | 63.6% |

Several settings tied at 63.6%; the safer one (higher minimum, then higher margin) was chosen. A margin of 0
was rejected because the brief requires a margin check. Caveat: 22 questions, each ≈ 4.5%.

## 9. Test-set results (74 questions: 70 intent rows + 4 follow-ups)
| | Rules | Embedding | Hybrid |
|---|---|---|---|
| Accuracy (all 74) | 70.3% (52) | 62.2% (46) | **81.1% (60)** |
| Accuracy (10 intents, 70) | 68.6% (48) | 61.4% (43) | **80.0% (56)** |
| Asked to rephrase ("unsure") | 16 | 15 | **4** |
| Confidently wrong intent | **6** | 13 | 10 |
| Follow-ups detected | 4/4 | 3/4 | 4/4 |
| Time per question | 0.1 ms | 7.4 ms (20.7 ms first run) | 1.5 ms |

Per intent, correct of total (rules / embedding / hybrid):
| Intent | Rules | Embedding | Hybrid |
|---|---|---|---|
| driver_performance (7) | 2 | 5 | 5 |
| constructor_performance (7) | 6 | 3 | 6 |
| head_to_head (7) | 6 | 6 | 7 |
| race_circuit_facts (7) | 6 | 4 | 6 |
| qualifying_grid (7) | 6 | 4 | 7 |
| pit_stops_strategy (7) | 7 | 5 | 7 |
| season_history (7) | 3 | 6 | 4 |
| retirements_status (7) | 3 | 3 | 5 |
| podium_prediction (6) | 6 | 5 | 6 |
| out_of_scope (8) | 3 | 2 | 3 |
| follow_up (4) | 4 | 3 | 4 |

Confusion matrices: `evaluation/results/confusion_rules.png`, `confusion_embedding.png`, `confusion_hybrid.png`
(+ `.csv`); every prediction with the embedding's nearest example: `evaluation/results/predictions.csv`.

### Error analysis (intent stage)
- **Rules fail on unseen wording, and mostly safely ("unsure"):** "points haul", "top-three finishes",
  "dropped out", "let them down", "spots", "failed to see the chequered flag". Wrong labels (6): "Total
  victories … across his career" → head-to-head ("more"-type cue), "topped the points table" → driver,
  "drivers on the grid in 2014" → qualifying ("grid"), "switch teams" → constructor, "Who will be champion in
  2027?" and "Who won the Champions League?" → season history ("champion" / "who won").
- **The embedding fails on intents worded alike, and often confidently (13 wrong labels):** it cannot see entity
  types ("How many victories did McLaren take" → driver); ~10 examples per intent leave gaps ("Did Norris
  qualify in the top ten" → pit stops; "In which country is the Hungaroring?" → driver); out-of-scope
  questions that mention F1 names land near F1 intents ("Leclerc's helmet design" → retirements,
  "ticket to the Abu Dhabi GP" → race facts).
- **The failures are complementary:** on 8 questions where the rules said "unsure", the embedding was right.

## 10. Deployment decision
First decision (before the hybrid experiment): **rules**, because higher test accuracy (70.3% vs 62.2%), fewer
confidently wrong intents (6 vs 13; "unsure" makes the app ask instead of running the wrong query), it uses entity
types, and it is deterministic and ~200× faster.

**Improvement experiment: hybrid** (rules first; the embedding only when the rules are unsure). The idea came
from the test-set error analysis above, so it was checked on the DEV set first and is reported transparently.

| Dev set (22 questions) | Rules | Embedding | Hybrid |
|---|---|---|---|
| Accuracy | 77.3% | 63.6% | **86.4%** |
| Asked to rephrase | 5 | 2 | **1** |
| Confidently wrong | **0** | 6 | 2 |

Hybrid on the test set: **81.1%** (rules 70.3%, embedding 62.2%). The gain holds on both sets, so it is not a
lucky effect of the test set.
- Fixed by the hybrid (rules "unsure" → embedding right, 8): "Ocon's record at the Hungaroring", "venues … most
  dominant", "top-three finishes", "Leclerc against Sainz", "spots at Interlagos", "different drivers started a
  race", "failed to see the chequered flag", "dropped out".
- Cost (rules "unsure" → embedding wrong, 4): "Haas cars finish" → season history, "Top three finishers … Las
  Vegas" → prediction, "ticket to the Abu Dhabi GP" → race facts, "Leclerc's helmet design" → retirements.
  Dev set: "Where can I find the Baku circuit?" → prediction, "Who dropped out of the 2016 Spanish GP?" → pit stops.

### Final decision: deploy the hybrid (`DEPLOYED_METHOD = "hybrid"`)
Highest accuracy on both the test set (+10.8 points over rules) and the dev set (+9.1); the app asks the user to
rephrase 4 times instead of 16; follow-ups 4/4. Accepted cost: 4 more confidently wrong intents than the rules
(10 vs 6), mostly out-of-scope questions that mention F1 names. The rules alone remain the alternative if fewer
confident mistakes matter more than coverage. The rules still decide every question they recognise (fast,
deterministic, entity-aware); the embedding is only a fallback.

## 11. Integration: `src/preprocess.py` (hand-over to Member 4)
- `preprocess(message)` = `extract()` then `classify()` (deployed method), returning one `route`:
  `retrieve` (8 retrieval intents → Member 2's `retrieval.retrieve`) · `predict` (prediction view, pre-filled) ·
  `clarify` (ambiguous name; candidates as buttons) · `out_of_scope` (refusal, no trace) · `rephrase` (unsure) ·
  `follow_up`. Also returns everything the log / trace needs: intent, scores, entities, names, notes, timings.
- `apply_cache(pre, cache, chosen=None)`: reference implementation of the session cache rules (cache owned by M4):
  follow-ups keep the cached intent and replace only the slots the message names (a new season replaces the whole
  cached season / range); pronouns take that slot from the cache; out-of-scope / rephrase / clarify leave the cache
  unchanged; `chosen={"driver_id": 30}` resolves a clarification without re-parsing the user's answer (issue 11);
  a follow-up with no earlier question asks what the user wants.
- Verified conversation (rules, real data):

| Message | Route / intent | Entities | From cache |
|---|---|---|---|
| How many wins did Hamilton have at Silverstone before 2020? | retrieve / driver_performance | Hamilton, Silverstone, before 2020 | |
| And in 2020? | retrieve / driver_performance | Hamilton, Silverstone, 2020 | driver, circuit |
| What about Norris? | retrieve / driver_performance | Norris, Silverstone, 2020 | circuit, season |
| What is the weather in Cairo? | out_of_scope | (none) | cache unchanged |
| 2021? | retrieve / driver_performance | Norris, Silverstone, 2021 | driver, circuit |
| How many points did he score in 2019? | retrieve / driver_performance | Norris, 2019 | driver ("he") |
| How many wins did Schumacher have? | clarify | asks Michael / Ralf / Mick | |
| (user picks Michael) | retrieve / driver_performance | Michael Schumacher | |
| And at Spa? | retrieve / driver_performance | Michael Schumacher, Spa | driver |
| Predict Leclerc at the 2024 Monaco Grand Prix | predict / podium_prediction | Leclerc, Monaco GP, 2024 | |
| Who is the best driver ever? | rephrase | | |
| And in 2020? (new session) | rephrase ("no earlier question") | | |

## 12. Remaining limitations (for the report)
- **Out-of-scope detection is the weakest intent for every method** (≤ 3/8): F1-flavoured questions outside the
  graph ("helmet design", "ticket price", "who will be champion in 2027") look like in-domain questions. Further
  work: more out-of-scope cues and examples, tuned on the dev set; or a check that the extracted entities and the
  intent's template fit together.
- The rules miss unseen wording ("points haul", "let them down"); every new phrasing needs a new pattern.
- The embedding cannot see entity types, so driver vs constructor questions worded alike get confused.
- Only ~10 example phrasings per intent; more (or a fine-tuned model) would help the embedding.
- The dev set is small (22 questions, ≈ 4.5% each), so the tuned thresholds are approximate.
- Ambiguous common surnames ("Verstappen", "Senna") always ask when no season is given (by design).

## 13. Open items with the team
- `podium_prediction` has no template, so no `MissingParameter`: the prediction view must check driver + race.
- Clarifications: show candidates as buttons carrying the ID (issue 11).
- `DOMINANCE = 10` means "Verstappen" / "Senna" with no year ask which one (brief-compliant). Lower to 2-3 if the
  team prefers Max / Ayrton automatically.
- Error analysis (Member 2) groups failures by stage: the intent and entity examples in §7 and §9 belong there.