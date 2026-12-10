"""Intent classification (Member 1, Section 1.a of the Milestone 3 brief).

Two classifiers over the SAME label set, templates.INTENTS (8 retrieval intents + podium_prediction
+ out_of_scope):

  RuleClassifier       weighted keyword / regex patterns, plus entity-type hints as tie-breakers
  EmbeddingClassifier  nearest intent by cosine similarity to example phrasings, with a minimum
                       score and a margin; below either, it asks the user to rephrase

Both also detect follow-ups ("And in 2020?", "What about Norris?"): a message that names no intent
returns status "follow_up", and the app keeps the cached intent.

Entities are extracted BEFORE classification (see entities.py), so classify() can take them as a hint.
They are optional: both classifiers also work on the text alone (that is how they are evaluated).

Result of every classify() call:
  {"label": <intent or None>, "status": "ok" | "unsure" | "follow_up",
   "method": "rules" | "embedding", "scores": {intent: score}, "candidates": [top-2 intents]}
"""
from __future__ import annotations

import re
import unicodedata

from src.templates import INTENTS   # the shared label set, owned by Member 2

LABELS = list(INTENTS)
OOS = "out_of_scope"
DEPLOYED_METHOD = "hybrid"  # rules first, embedding when unsure: test 81.1% (rules 70.3%, embedding 62.2%)

REPHRASE_MESSAGE = ("I'm not sure what you're asking. Could you rephrase it? "
                    "For example: \"How many wins did Hamilton have in 2019?\"")
OUT_OF_SCOPE_MESSAGE = ("I don't have the knowledge to answer that. I can only answer questions about "
                        "Formula 1 race results, qualifying, pit stops and retirements from 1950 to 2024, "
                        "or predict a driver's podium chances.")


# ======================================================================================
# 0. Text normalisation (shared with entities.py)
# ======================================================================================
def normalize(text: str) -> str:
    """Lower-case, strip accents (Pérez -> perez), keep letters, digits, apostrophes and hyphens."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9'\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _present(entities: dict | None) -> set:
    """Entity keys that actually hold a value."""
    return {k for k, v in (entities or {}).items() if v not in (None, "", [], {})}


# ======================================================================================
# 1. Example phrasings: used by the embedding classifier (and as documentation of each intent).
#    The labelled TEST set (eval/intent_testset.csv) must be worded differently from these.
# ======================================================================================
EXAMPLES: dict[str, list[str]] = {
    "driver_performance": [
        "How many points did Leclerc score in 2022?",
        "How many races did Alonso win in 2005?",
        "How many podiums does Hamilton have in his career?",
        "What are Vettel's career wins?",
        "How did Verstappen do in the 2021 season?",
        "What is Norris's average finishing position at Silverstone?",
        "How many times has Hamilton won at the Hungaroring?",
        "Which circuits has Alonso won at the most?",
        "Where has Schumacher had the most success?",
        "How many points did Raikkonen get between 2015 and 2018?",
        "Show me Senna's results at Monaco",
    ],
    "constructor_performance": [
        "How many points did Ferrari score in 2022?",
        "How many wins did Red Bull get in 2023?",
        "How reliable was Williams between 2014 and 2021?",
        "What was McLaren's finishing rate in 2017?",
        "What were Mercedes' best seasons?",
        "Which year was Ferrari's strongest?",
        "Who scored the most points for Red Bull?",
        "Which drivers were most successful at Williams?",
        "How did Alpine perform as a team in 2022?",
        "How many podiums did the Mercedes team get in 2014?",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Hamilton vs Rosberg as teammates",
        "Compare Leclerc and Sainz at Ferrari",
        "Did Bottas ever beat Hamilton?",
        "Who scored more points in 2016, Hamilton or Rosberg?",
        "Who has more career wins, Senna or Prost?",
        "Verstappen versus Hamilton head to head",
        "How often did Vettel finish in front of Webber?",
        "Who had the better record, Alonso or Massa?",
        "Compare the careers of Lauda and Hunt",
    ],
    "race_circuit_facts": [
        "Who won the 2019 German Grand Prix?",
        "What was the podium of the 2021 Abu Dhabi Grand Prix?",
        "Who finished in the top three at Monza in 2020?",
        "How many Grands Prix have been held at Spa?",
        "When was the first race at Suzuka?",
        "Where is the Interlagos circuit?",
        "Which country is Albert Park in?",
        "Who has the most wins at Monaco?",
        "Which driver has won most often at Silverstone?",
        "Who took victory at the 2008 Singapore Grand Prix?",
    ],
    "qualifying_grid": [
        "How many pole positions does Hamilton have?",
        "How many times did Senna start from pole?",
        "Which driver gained the most places at Monza in 2021?",
        "Who made up the most positions from the grid at the 2022 Brazilian Grand Prix?",
        "How many times did Alonso reach Q3 in 2018?",
        "How many Q3 appearances did Russell have?",
        "How often does a front-row start become a podium at Monaco?",
        "What is the front row conversion rate at Silverstone?",
        "Who climbed the most positions in the 2019 German Grand Prix?",
        "How many times did Vettel qualify on pole in 2011?",
    ],
    "pit_stops_strategy": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
        "Who had the quickest stop in Brazil in 2019?",
        "How many pit stops were made at the 2021 Hungarian Grand Prix?",
        "What was the average number of stops per driver at Monza 2020?",
        "What was Hamilton's average pit stop time in 2021?",
        "How long were Verstappen's pit stops in 2022?",
        "What was the fastest pit stop of the 2019 season?",
        "Quickest stop of 2022",
        "What was the pit strategy at the 2021 Spanish Grand Prix?",
        "How many times did Norris pit in 2023?",
    ],
    "season_history": [
        "Who scored the most points in 2021?",
        "Who led the championship in 2008?",
        "Who won the 2016 title?",
        "What were the final standings in 1994?",
        "How many drivers raced in 2019?",
        "Which drivers took part in the 2005 season?",
        "Which drivers changed teams between 2020 and 2021?",
        "Who switched teams from 2018 to 2019?",
        "Which teams did Alonso drive for?",
        "What is Perez's team history?",
    ],
    "retirements_status": [
        "Why did Verstappen retire most often?",
        "What are the most common reasons Raikkonen did not finish?",
        "What was McLaren's mechanical retirement rate between 2014 and 2021?",
        "How often did Renault suffer engine failures?",
        "What were the most common reasons for retiring in 2021?",
        "Why did cars DNF in 2010?",
        "Who retired from the 2021 Monaco Grand Prix and why?",
        "Which drivers failed to finish the 2020 Austrian Grand Prix?",
        "How many technical failures did Ferrari have in 2022?",
        "What caused Leclerc's DNFs?",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix",
        "Will Leclerc finish on the podium at Monaco 2024?",
        "What are Verstappen's chances of a podium in Abu Dhabi?",
        "Can Hamilton get a top three finish if he starts fifth at Silverstone?",
        "Probability of Sainz finishing in the top 3 at Monza",
        "Is Piastri likely to be on the podium at the 2024 Hungarian Grand Prix?",
        "Run the podium model for Russell starting from pole at Spa",
        "Would Alonso make the podium from grid 8 in Bahrain?",
        "Forecast Perez's podium chances at the 2023 Japanese Grand Prix",
        "Predict whether Gasly finishes top three in Baku",
    ],
    "out_of_scope": [
        "What's the weather like in Cairo today?",
        "Recommend a good pizza place",
        "Who won the 2022 football World Cup?",
        "How much does Hamilton earn per year?",
        "Who is Verstappen's girlfriend?",
        "What tyre compound did Leclerc use in Monaco 2023?",
        "What is the top speed of an F1 car?",
        "Who will win the 2026 championship?",
        "Who won the sprint race in Brazil in 2023?",
        "What is the capital of France?",
        "Tell me a joke",
        "How much horsepower does a Ferrari engine have?",
    ],
}
assert set(EXAMPLES) == set(LABELS), "EXAMPLES must cover exactly templates.INTENTS"


# ======================================================================================
# 2. Rule-based classifier
#    Each intent has (regex, weight) cues. Strong, specific cues weigh 3-4, generic ones 1.
#    Generic cues (points, wins, podiums) are shared by driver and constructor performance on
#    purpose: the entity hint (driver vs constructor) then decides between them.
# ======================================================================================
_W = r"\b"   # word boundary shorthand
_GENERIC_RESULTS = [
    (r"\bpoints?\b", 1), (r"\b(wins?|won|victor(y|ies))\b", 1), (r"\bpodiums?\b", 1),
    (r"\b(results?|perform\w*|season)\b", 1), (r"\bscor\w*", 1), (r"\bhow (did|does|has|have) .*\b(do|done|go|gone|get on)\b", 1),
]
RULES: dict[str, list[tuple[str, int]]] = {
    "driver_performance": _GENERIC_RESULTS + [
        (r"\bcareer\b", 1),
        (r"\baverage (finish\w*|position)\b|\bavg finish\b", 3),
        (r"\b(best|favou?rite) (circuits?|tracks?)\b|\bwhich (circuits?|tracks?)\b", 3),
        (r"\bwhere (has|did|does) \w+ (won|win|had|have|score)", 3),
    ],
    "constructor_performance": _GENERIC_RESULTS + [
        (r"\breliab\w*|\bdependab\w*|\bfinish(ing)? rate\b", 3),
        (r"\b(best|strongest|peak|most successful) (seasons?|years?)\b|\bwhich year was\b", 3),
        (r"\b(scored the most|most points) for\b|\btop (drivers?|scorers?)\b|\bhighest[ -]scoring\b|\bmost successful at\b", 3),
        (r"\b(team|teams|constructors?)\b", 1),
    ],
    "head_to_head": [
        (r"\bvs\b|\bversus\b", 3), (r"\bhead[ -]to[ -]head\b", 3),
        (r"\b(ahead of|in front of)\b|\bfinish(ed)? ahead\b", 3),
        (r"\bteam ?-?mates?\b|\bsame (team|car)\b|\bpartners?\b", 2),
        (r"\bbeat\w*\b", 2), (r"\bcompar\w*", 2),
        (r"\bwho (has|had|scored|got|won) more\b|\bbetter record\b|\bwho (was|is) (the )?(better|faster|stronger)\b|\bbetter (driver|racer)\b|\bmore (career )?(wins|podiums|points)\b", 2),
    ],
    "race_circuit_facts": [
        (r"\bwho won the\b|\bwinners? of\b|\btook (the )?victory\b", 3), (r"\bwinners?\b", 2),
        (r"\bpodium (of|at|in) the\b|\b(finished|finish) in the top (3|three)\b", 2),
        (r"\bwhere is\b|\blocated\b|\blocation\b|\bwhich (country|city)\b|\bwhat country\b|\baltitude\b", 3),
        (r"\bheld (at|in)\b|\bhosted\b|\bhow many (grands? prix|gps)\b|\b(first|last) (race|grand prix) (at|in)\b", 3),
        (r"\bmost (wins|victories)\b|\bwon (the )?most\b|\bwinningest\b|\bwon most often\b", 2),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|\bpole positions?\b", 3), (r"\bqualif\w*", 2),
        (r"\bq3\b|\btop ten shootout\b", 3), (r"\bgrid\b", 2), (r"\bfront[ -]row\b", 3),
        (r"\b(gained|made up|climbed|moved up)\b.*\b(places?|positions?)\b|\bplaces gained\b|\bovertak\w*", 3),
    ],
    "pit_stops_strategy": [
        (r"\bpit(s|ted|ting)?\b|\bpit ?stops?\b|\bpit lane\b", 3), (r"\bstops?\b", 2), (r"\bstrateg\w*", 2),
    ],
    "season_history": [
        (r"\bchampion(ship)?s?\b|\btitles?\b|\bstandings\b|\bled the\b|\bpoints leader\b", 3),
        (r"\b(who|which driver) (scored|got|had) the most points\b|\bmost points in\b", 3),
        (r"\b(changed|switched|swapped|moved) teams?\b|\bteam changes?\b|\bnew team\b|\bdifferent team\b", 3),
        (r"\bwhich (teams|constructors)\b|\b(drive|drove|driven|race|raced|raced) for\b|\bteam history\b|\b(teams|constructors) did\b", 3),
        (r"\bhow many drivers\b|\bwhich drivers (raced|took part|competed)\b|\bwho (raced|competed)\b"
         r"|\btook part\b|\bparticipat\w*", 3),
    ],
    "retirements_status": [
        (r"\bretir\w*|\bdnfs?\b|\bdid ?n[o']?t finish\b|\bfailed to finish\b|\bended (his |her |their )?races?\b|\bnot finish\w*", 3),
        (r"\bmechanical\b|\b(engine|technical) failures?\b|\bbreakdowns?\b|\bfailures?\b", 3),
        (r"\bwhy\b|\breasons?\b|\bcaus\w*", 1), (r"\bcrash\w*", 2),
    ],
    "podium_prediction": [
        (r"\bpredict\w*|\bforecast\w*|\bprediction\b|\bpodium model\b", 4),
        (r"\bchances?\b|\bprobabilit\w*|\blikely\b|\blikelihood\b|\bodds\b", 3),
        (r"\b(will|would|can|could)\b.*\b(podium|top (3|three))\b", 3),
        (r"\bif (he|she) starts?\b|\bstarting (from|on|p\d)\b|\bfrom grid\b", 2),
    ],
    OOS: [
        # Not Formula 1 results at all
        (r"\bweather\b|\bpizza\b|\brecipe\b|\bfootball\b|\bsoccer\b|\bnba\b|\bmovies?\b|\bjoke\b|\bsongs?\b"
         r"|\bcapital of\b|\bstocks?\b|\bbitcoin\b|\bcrypto\b", 4),
        # About F1, but not in the knowledge graph
        (r"\bsalar(y|ies)\b|\bearn\w*|\bnet worth\b|\bpaid\b|\bcontracts?\b", 4),
        (r"\bgirlfriend\b|\bwife\b|\bmarried\b|\bchildren\b|\bheight\b|\binstagram\b", 4),
        (r"\btyres?\b|\btires?\b|\bcompounds?\b|\bsprints?\b|\bhorsepower\b|\btop speed\b|\bkm/?h\b|\bmph\b", 4),
        (r"\bwho will win\b|\bwill \w+ win the (championship|title)\b", 4),
        # Lap-level data and in-season standings are not in the graph (it has race results, not lap charts
        # or round-by-round standings), so these must be refused, not answered with a season total.
        (r"\blaps? led\b|\bled (the most |any |most |\d+ )?laps?\b|\blead(s|ing)? (the most |most )?laps?\b"
         r"|\blaps? (in the lead|leading)\b|\blaps? (did|has|have|had|was|were) .{0,40}\b(lead|led)\b"
         r"|\bfastest laps?\b|\blap (times?|records?)\b", 5),
        (r"\b(after|by|at|through|as of|following) (round|race) \d+\b|\bround \d+\b|\bmid[- ]?season\b"
         r"|\bhalfway (through|point)\b", 5),
    ],
}
_COMPILED = {intent: [(re.compile(p), w) for p, w in cues] for intent, cues in RULES.items()}
assert set(RULES) == set(LABELS), "RULES must cover exactly templates.INTENTS"

# When two intents tie, the more specific one wins (fixed, documented order).
PRIORITY = ["podium_prediction", "pit_stops_strategy", "qualifying_grid", "retirements_status",
            "head_to_head", "season_history", "race_circuit_facts", "driver_performance",
            "constructor_performance"]   # driver before constructor: with no team named, a results question is about a driver

# Any of these means the message is at least about Formula 1.
_F1_VOCAB = re.compile(
    r"\b(f1|formula|races?|racing|grand prix|grands prix|gp|drivers?|teams?|constructors?|circuits?|tracks?"
    r"|seasons?|championship|podiums?|poles?|pit|laps?|qualif\w*|wins?|won|points|grid|retir\w*|dnf)\b")
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
_FOLLOW_UP_START = re.compile(r"^(and|also|ok and|okay and|what about|how about|and what about|same for|now)\b")


_DRIVER_PRONOUN = re.compile(r"\b(he|his|him|she|her)\b")


def _entity_hints(entities: dict | None, text_norm: str = "") -> dict[str, int]:
    """Small bonuses from the entity TYPES in the message. Only used once some keyword has fired.
    'he' / 'his' counts as a driver mention (the cache supplies which driver)."""
    e = _present(entities)
    if _DRIVER_PRONOUN.search(text_norm) and "constructor_id" not in e:
        e.add("driver_id")
    hints: dict[str, int] = {}
    if "driver_id_2" in e:
        hints["head_to_head"] = 2
    elif "driver_id" in e:
        hints["driver_performance"] = 1
    if "constructor_id" in e and "driver_id" not in e:
        hints["constructor_performance"] = 1
    if "gp_name" in e or ("circuit_id" in e and "driver_id" not in e):
        hints["race_circuit_facts"] = 1
    return hints


def is_follow_up(text_norm: str, has_intent_cue: bool, entities: dict | None) -> bool:
    """A follow-up names no intent but does name a slot: 'And in 2020?', 'What about Norris?', '2021?'.

    `entities=None` means extraction was not run (classifier evaluated on text alone); then the
    opening phrase ('and', 'what about', ...) is enough.
    """
    if has_intent_cue:
        return False
    has_slot = bool(_present(entities)) or bool(_YEAR.search(text_norm))
    if _FOLLOW_UP_START.search(text_norm):
        return has_slot or entities is None
    return has_slot and len(text_norm.split()) <= 4


def _result(label, status, method, scores, ranked=None):
    return {"label": label, "status": status, "method": method,
            "scores": {k: round(float(v), 4) for k, v in scores.items()},
            "candidates": (ranked or [])[:2]}


class RuleClassifier:
    method = "rules"

    def keyword_scores(self, text_norm: str) -> dict[str, int]:
        return {intent: sum(w for rx, w in cues if rx.search(text_norm))
                for intent, cues in _COMPILED.items()}

    def classify(self, message: str, entities: dict | None = None) -> dict:
        text = normalize(message)
        kw = self.keyword_scores(text)
        oos = kw.pop(OOS)
        best_kw = max(kw.values())

        # 1. Explicit out-of-scope cue that outweighs every in-domain cue
        if oos and oos >= best_kw:
            return _result(OOS, "ok", self.method, {**kw, OOS: oos}, [OOS])
        # 2. No intent cue at all. Two drivers named together ("Vettel or Raikkonen at Ferrari") is itself a
        #    comparison; otherwise follow-up, clearly not F1, or unsure
        if best_kw == 0 and "driver_id_2" in _present(entities) and not _FOLLOW_UP_START.search(text):
            scores = {**kw, "head_to_head": 2}
            ranked = sorted(PRIORITY, key=lambda i: (-scores[i], PRIORITY.index(i)))
            return _result("head_to_head", "ok", self.method, {**scores, OOS: oos}, ranked)
        if best_kw == 0:
            if is_follow_up(text, False, entities):
                return _result(None, "follow_up", self.method, {**kw, OOS: oos})
            if not _F1_VOCAB.search(text) and not _present(entities):
                return _result(OOS, "ok", self.method, {**kw, OOS: oos}, [OOS])
            return _result(None, "unsure", self.method, {**kw, OOS: oos})
        # 3. Add entity hints, then take the highest score (ties -> PRIORITY order)
        scores = dict(kw)
        for intent, bonus in _entity_hints(entities, text).items():
            scores[intent] += bonus
        ranked = sorted(PRIORITY, key=lambda i: (-scores[i], PRIORITY.index(i)))
        return _result(ranked[0], "ok", self.method, {**scores, OOS: oos}, ranked)


# ======================================================================================
# 3. Embedding-similarity classifier
# ======================================================================================
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small (80 MB), fast on CPU, good for short questions
MIN_SCORE = 0.375  # best similarity below this -> ask to rephrase   (tuned on the DEV set: was 0.45)
MARGIN = 0.02      # best minus second-best below this -> ask to rephrase (tuned on the DEV set: was 0.04)
FOLLOW_UP_MAX_WORDS = 5   # "and ..." / "what about ..." messages up to this length are follow-ups ...
STRONG_SCORE = 0.60       # ... unless they match an intent this strongly


class EmbeddingClassifier:
    method = "embedding"

    def __init__(self, model_name: str = DEFAULT_MODEL, min_score: float = MIN_SCORE,
                 margin: float = MARGIN, examples: dict[str, list[str]] | None = None):
        from sentence_transformers import SentenceTransformer   # imported here so rules work without it
        self.model = SentenceTransformer(model_name)
        self.min_score, self.margin = min_score, margin
        examples = examples or EXAMPLES
        self.example_labels = [intent for intent, texts in examples.items() for _ in texts]
        self.example_texts = [t for texts in examples.values() for t in texts]
        # Embed every example ONCE; normalised vectors make the dot product equal to cosine similarity.
        self.example_vectors = self.model.encode(self.example_texts, normalize_embeddings=True)

    def similarity_scores(self, message: str) -> dict[str, float]:
        """Per intent: the similarity of its closest example phrasing."""
        vec = self.model.encode([message], normalize_embeddings=True)[0]
        sims = self.example_vectors @ vec
        scores: dict[str, float] = {}
        for label, sim in zip(self.example_labels, sims):
            scores[label] = max(scores.get(label, -1.0), float(sim))
        return scores

    def closest_example(self, message: str) -> tuple[str, str, float]:
        """(intent, example text, similarity) of the nearest example. Useful for the trace and error analysis."""
        vec = self.model.encode([message], normalize_embeddings=True)[0]
        sims = self.example_vectors @ vec
        i = int(sims.argmax())
        return self.example_labels[i], self.example_texts[i], float(sims[i])

    def classify(self, message: str, entities: dict | None = None) -> dict:
        return self.decide(message, self.similarity_scores(message), entities)

    def decide(self, message: str, scores: dict[str, float], entities: dict | None = None) -> dict:
        """The decision step alone, on precomputed similarity scores (lets the evaluation tune
        MIN_SCORE / MARGIN without re-embedding every question)."""
        text = normalize(message)
        ranked = sorted(scores, key=scores.get, reverse=True)
        best, second = scores[ranked[0]], scores[ranked[1]]

        # Short "And in 2020?" / "What about Norris?" messages: decided BEFORE the thresholds, so a
        # follow-up never depends on its similarity landing just below MIN_SCORE. A strong match
        # (e.g. "And the fastest pit stop?") still counts as naming a new intent.
        if (_FOLLOW_UP_START.search(text) and len(text.split()) <= FOLLOW_UP_MAX_WORDS
                and best < STRONG_SCORE and is_follow_up(text, False, entities)):
            return _result(None, "follow_up", self.method, scores, ranked)
        if best < self.min_score:
            # Low similarity alone never means out-of-scope (brief, 1.a): it is a follow-up or "unsure".
            if is_follow_up(text, False, entities):
                return _result(None, "follow_up", self.method, scores, ranked)
            return _result(None, "unsure", self.method, scores, ranked)
        if best - second < self.margin:
            return _result(None, "unsure", self.method, scores, ranked)
        # out_of_scope is only returned when the message is closest to the out_of_scope EXAMPLES.
        return _result(ranked[0], "ok", self.method, scores, ranked)


# ======================================================================================
# 4. Hybrid: rules first, embedding only when the rules are unsure
#    (added after the first test-set run showed the two classifiers fail on different questions:
#     rules fail safely on unseen wording ("unsure"), the embedding often handles that wording)
# ======================================================================================
class HybridClassifier:
    method = "hybrid"

    def __init__(self, rules: RuleClassifier | None = None, embedding: EmbeddingClassifier | None = None):
        self.rules = rules or RuleClassifier()
        self.embedding = embedding or EmbeddingClassifier()

    def classify(self, message: str, entities: dict | None = None) -> dict:
        r = self.rules.classify(message, entities)
        if r["status"] != "unsure":
            return {**r, "method": "hybrid", "decided_by": "rules"}
        # Every Cypher template needs at least one entity. With none named (and no pronoun / follow-up, which
        # count as entities via hint_entities), an embedding guess can only end in a pointless clarifying
        # question ("Who is the best driver ever?" -> "which circuit?"), so stay unsure: ask to rephrase.
        if entities is not None and not _present(entities):
            return {**r, "method": "hybrid", "decided_by": "rules (no entity: embedding not used)"}
        e = self.embedding.classify(message, entities)
        return {**e, "method": "hybrid", "decided_by": "embedding", "rule_scores": r["scores"]}


# ======================================================================================
# 5. Deployed entry point
# ======================================================================================
_classifiers: dict[str, object] = {}


def get_classifier(method: str = DEPLOYED_METHOD):
    """Build each classifier once (the embedding model takes a few seconds to load)."""
    if method not in _classifiers:
        if method == "rules":
            _classifiers[method] = RuleClassifier()
        elif method == "embedding":
            _classifiers[method] = EmbeddingClassifier()
        elif method == "hybrid":
            _classifiers[method] = HybridClassifier(get_classifier("rules"), get_classifier("embedding"))
        else:
            raise ValueError(f"unknown method {method!r}: use 'rules', 'embedding' or 'hybrid'")
    return _classifiers[method]


def classify(message: str, entities: dict | None = None, method: str = DEPLOYED_METHOD) -> dict:
    return get_classifier(method).classify(message, entities)


if __name__ == "__main__":
    import sys
    method = sys.argv[1] if len(sys.argv) > 1 else "rules"
    clf = get_classifier(method)
    try:   # classify like the app does: entities first, then the intent (falls back to text only)
        from src.entities import extract, hint_entities
    except Exception:
        extract = None
    print(f"Intent classifier ({method}){' with entities' if extract else ''}. Empty line to quit.")
    while (msg := input("> ").strip()):
        hints = hint_entities(extract(msg)) if extract else None
        r = clf.classify(msg, hints)
        top = ", ".join(f"{k}={r['scores'][k]}" for k in r["candidates"]) if r["candidates"] else ""
        print(f"  {r['status']:<9} {r['label']}   [{top}]")