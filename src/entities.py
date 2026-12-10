"""Entity extraction (Member 1, Section 1.b of the Milestone 3 brief).

Finds the drivers, constructors, circuits, races (Grand Prix name + year) and seasons / year ranges in a
message and returns them under the keys agreed with Member 2 (templates / retrieval layer):

    driver_id, driver_id_2, constructor_id, circuit_id, gp_name, year, year_from, year_to,
    before_year (exclusive), after_year (exclusive)

Names come from the knowledge graph: catalog.py (Member 2's name lists) plus three small, static,
read-only queries below (career years per driver / constructor, and which circuit hosted which race).
No user text is ever put into Cypher.

Never guesses. A name that fits several entities ("Schumacher") is returned under `ambiguous` with the
candidates and a ready-made clarifying question, and its slot is left empty. The narrowing rule:
    1. one candidate                                  -> use it
    2. the message names seasons                      -> keep candidates active in those seasons
    3. one candidate has >= DOMINANCE x the race starts of all the others together -> use it
       (Lewis Hamilton 356 starts vs Duncan Hamilton 5; Michael vs Ralf vs Mick Schumacher stays ambiguous)
    4. otherwise                                      -> ask the user
Missing entities are NOT decided here: which ones are required depends on the template, so the retrieval
layer raises MissingParameter and the app asks. Pronouns ("he", "that team") are reported in
`references` so the session cache (Member 4) can fill them.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

from src import db
from src.catalog import load_catalog

ENTITY_KEYS = ("driver_id", "driver_id_2", "constructor_id", "circuit_id", "gp_name",
               "year", "year_from", "year_to", "before_year", "after_year")
DOMINANCE = 10          # rule step 3: how dominant one candidate must be to be chosen without asking
FUZZY_CUTOFF = 0.85     # difflib similarity needed to accept a misspelt Capitalised name ("Hamiltn" -> Hamilton)
FUZZY_CUTOFF_LOWER = 0.90   # stricter for lower-case words, so "better" never becomes "Beuttler"
FUZZY_MIN_LEN = 5       # never fuzzy-match short words

# --------------------------------------------------------------------------------------
# Static, read-only Cypher (no parameters, no user text). Aggregations, so the result stays small.
# --------------------------------------------------------------------------------------
DRIVER_STATS_Q = """
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
RETURN d.driverId AS id, min(ra.year) AS first_year, max(ra.year) AS last_year, count(DISTINCT ra) AS races"""
CONSTRUCTOR_STATS_Q = """
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
RETURN c.constructorId AS id, min(ra.year) AS first_year, max(ra.year) AS last_year, count(DISTINCT ra) AS races"""
RACE_INDEX_Q = """
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
RETURN ra.name AS gp_name, ra.year AS year, ci.circuitId AS circuit_id"""

# --------------------------------------------------------------------------------------
# Hand-written aliases (everything else is generated from the graph's own names)
# --------------------------------------------------------------------------------------
CONSTRUCTOR_ALIASES = {   # alias -> exact Constructor.constructor_name
    "redbull": "Red Bull", "red bull racing": "Red Bull", "rbr": "Red Bull",
    "merc": "Mercedes", "mercedes amg": "Mercedes", "amg": "Mercedes", "silver arrows": "Mercedes",
    "scuderia ferrari": "Ferrari", "scuderia": "Ferrari",
    "alpine": "Alpine F1 Team", "haas": "Haas F1 Team",
    "racing bulls": "RB F1 Team", "visa cash app rb": "RB F1 Team", "vcarb": "RB F1 Team",
    "alpha tauri": "AlphaTauri", "toro rosso": "Toro Rosso", "str": "Toro Rosso",
    "aston": "Aston Martin", "alfa": "Alfa Romeo", "kick sauber": "Sauber", "stake": "Sauber",
}
CIRCUIT_ALIASES = {       # alias -> circuitId
    "interlagos": 18, "spa francorchamps": 13, "catalunya": 4, "barcelona catalunya": 4,
    "yas marina": 24, "cota": 69, "circuit of the americas": 69, "austin": 69, "paul ricard": 34,
    "magny cours": 8, "imola": 21, "montreal": 7, "gilles villeneuve": 7, "red bull ring": 70,
    "spielberg": 70, "a1 ring": 70, "sakhir": 3, "losail": 78, "lusail": 78, "jeddah": 77, "baku": 73,
    "marina bay": 15, "suzuka": 22, "sepang": 2, "shanghai": 17, "hungaroring": 11, "zandvoort": 39,
    "hockenheim": 10, "nurburgring": 20, "portimao": 75, "algarve": 75, "mugello": 76, "istanbul": 5,
    "sochi": 71, "mexico city": 32, "hermanos rodriguez": 32, "kyalami": 30, "albert park": 1,
    "melbourne": 1, "monte carlo": 6, "monaco": 6, "silverstone": 9, "monza": 14, "estoril": 27,
    "jerez": 26, "brands hatch": 38, "watkins glen": 46, "long beach": 43, "miami": 79,
}
COUNTRY_ALIASES = {       # alias -> Circuit.circuit_country (a country may have several circuits)
    "britain": "UK", "great britain": "UK", "england": "UK", "uk": "UK",
    "usa": "USA", "america": "USA", "united states": "USA", "uae": "UAE",
    "holland": "Netherlands", "the netherlands": "Netherlands",
}
DRIVER_NICKNAMES = {"checo": "Sergio Pérez", "kimi": "Kimi Räikkönen", "schumi": "Michael Schumacher",
                    "lando": "Lando Norris", "nando": "Fernando Alonso"}
# Names that are also ordinary English / F1 words: only matched when written with a capital letter.
# (Paddy Driver, Jim Hall, Tony Rolt are real drivers; March, Arrows, Shadow are real constructors.)
COMMON_WORD_SURNAMES = {"driver", "march", "arrows", "shadow", "spirit", "life", "eagle", "token", "ensign",
                        "pacific", "bell", "brown", "fry", "green", "hall", "hill", "hunt", "james", "jones", "love",
                        "miles", "moss", "rose", "stewart", "stuck", "taylor", "walker", "ward", "wilson",
                        "pace", "black", "white", "gray", "long", "king", "wood", "young", "small", "power"}
NEVER_SINGLE = {"may", "will", "can", "an", "de", "van", "von", "da", "dos", "le", "la"}  # never a name alone
_GENERIC_TEAM_WORDS = {"f1", "team", "racing", "formula", "one"}
# Words fuzzy matching must never touch (question words, F1 vocabulary).
_STOP = set("""a an the of at in on for from to by and or vs versus with without how many much what which who
whom whose why when where did does do is was were are has have had be been his her their he she they them
it its this that these those same more most less least than then also and about over under between before
after since until till up through during per each every all any some only ever never season seasons year
years race races racing grand prix grands gp driver drivers team teams constructor constructors circuit
circuits track tracks win wins won winner winners podium podiums pole poles points point lap laps pit pits
stop stops stopped fastest quickest average finish finished finishing ahead behind beat career total
retire retired retirement retirements reason reasons qualifying qualified grid front row place places
gained championship champion title standings history predict prediction chance chances probability
likely compare comparison teammate teammates result results reliable reliability mechanical failure
failures strategy start started starts first last best worst highest lowest number times often better
worse overall careers record records driven drove drive faster slower""".split())

_YEAR = r"(19[5-9]\d|20[0-4]\d)"
_DRIVER_PRONOUN = re.compile(r"\b(he|him|his|she|her)\b")
_TEAM_REF = re.compile(r"\b(that|the same|this) (team|constructor)\b|\b(they|their|them)\b")
_RACE_REF = re.compile(r"\b(that|the same|this) (race|grand prix)\b")
_CIRCUIT_REF = re.compile(r"\b(that|the same|this) (circuit|track)\b|\bthere\b")
_SEASON_REF = re.compile(r"\b(that|the same|this) (season|year)\b")


# ======================================================================================
# 1. Text handling
# ======================================================================================
def _strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("&amp;", "&"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokens(text: str, keep_case: bool = False) -> list[str]:
    """Words used for matching: accents removed, possessives dropped (Hamilton's -> Hamilton),
    hyphens split (Spa-Francorchamps -> spa francorchamps), 'GP' -> 'grand prix'."""
    t = _strip_accents(text).replace("’", "'")
    t = re.sub(r"'s\b|(?<=s)'", "", t, flags=re.I)
    t = re.sub(r"[^A-Za-z0-9\s]", " ", t)
    words = t.split()
    out: list[str] = []
    for w in words:
        if w.lower() == "gp":
            out += ["Grand", "Prix"] if keep_case else ["grand", "prix"]
        elif w.lower() == "gps":
            out += ["Grands", "Prix"] if keep_case else ["grands", "prix"]
        else:
            out.append(w if keep_case else w.lower())
    return out


def _key(text: str) -> tuple:
    return tuple(tokens(text))


# ======================================================================================
# 2. The lexicon: every alias -> the entities it can mean. Built once from the graph.
# ======================================================================================
class Lexicon:
    def __init__(self, run_query=None):
        run_query = run_query or db.run_query
        cat = load_catalog(run_query)
        self.drivers = {d["driver_id"]: d for d in cat["drivers"]}
        self.constructors = {c["constructor_id"]: c for c in cat["constructors"]}
        self.circuits = {c["circuit_id"]: c for c in cat["circuits"]}
        self.gp_names = [r["gp_name"] for r in cat["races"]]
        self.driver_stats = {r["id"]: r for r in run_query(DRIVER_STATS_Q, {})}
        self.constructor_stats = {r["id"]: r for r in run_query(CONSTRUCTOR_STATS_Q, {})}
        self.races = run_query(RACE_INDEX_Q, {})          # (gp_name, year, circuit_id) for every race
        self.circuit_years: dict[int, set] = {}
        for r in self.races:
            self.circuit_years.setdefault(r["circuit_id"], set()).add(r["year"])

        # alias tuple -> {kind: set(ids)}; kinds: driver, constructor, circuit, gp
        self.index: dict[tuple, dict[str, set]] = {}
        self._build()
        self.max_len = max(len(k) for k in self.index)
        self.single_word_aliases = {k[0]: k for k in self.index if len(k) == 1}

    def _add(self, alias, kind, value):
        key = _key(alias) if isinstance(alias, str) else alias
        if key:
            self.index.setdefault(key, {}).setdefault(kind, set()).add(value)

    def _build(self):
        by_name = {c["name"]: cid for cid, c in self.constructors.items()}
        for did, d in self.drivers.items():
            self._add(d["full_name"], "driver", did)
            self._add(d["surname"], "driver", did)
        for nick, full in DRIVER_NICKNAMES.items():
            for did, d in self.drivers.items():
                if _key(d["full_name"]) == _key(full):
                    self._add(nick, "driver", did)
        for cid, c in self.constructors.items():
            for alias in (c["name"], (c.get("ref") or "").replace("_", " ")):
                self._add(alias, "constructor", cid)
                words = [w for w in _key(alias) if w not in _GENERIC_TEAM_WORDS]
                if words:
                    self._add(tuple(words), "constructor", cid)          # "Haas F1 Team" -> "haas"
                    self._add(("".join(words),), "constructor", cid)    # "Red Bull" -> "redbull"
        for alias, name in CONSTRUCTOR_ALIASES.items():
            if name in by_name:
                self._add(alias, "constructor", by_name[name])
        for cid, c in self.circuits.items():
            self._add(c["name"], "circuit", cid)
            self._add(c["city"], "circuit", cid)
            self._add(c["country"], "circuit", cid)   # a country maps to ALL its circuits
        for alias, cid in CIRCUIT_ALIASES.items():
            if cid in self.circuits:
                self._add(alias, "circuit", cid)
        for alias, country in COUNTRY_ALIASES.items():
            for cid, c in self.circuits.items():
                if c["country"] == country:
                    self._add(alias, "circuit", cid)
        for gp in self.gp_names:
            self._add(gp, "gp", gp)
        # "the Hungarian circuit", "Italian race": the words before "Grand Prix" -> circuits that hosted it
        for r in self.races:
            adjective = _key(r["gp_name"])
            if adjective[-2:] == ("grand", "prix") and len(adjective) > 2:
                self._add(adjective[:-2], "circuit", r["circuit_id"])

    # ---- display helpers ----
    def driver_label(self, did):
        d, s = self.drivers[did], self.driver_stats.get(did)
        return f"{d['full_name']} ({s['first_year']}-{s['last_year']})" if s else d["full_name"]

    def constructor_label(self, cid):
        c, s = self.constructors[cid], self.constructor_stats.get(cid)
        return f"{c['name']} ({s['first_year']}-{s['last_year']})" if s else c["name"]

    def circuit_label(self, cid):
        c = self.circuits[cid]
        return f"{c['name']} ({c['city']}, {c['country']})"


_lexicon: Lexicon | None = None


def get_lexicon(run_query=None, refresh: bool = False) -> Lexicon:
    """Build the lexicon once per process (a few small queries), then reuse it."""
    global _lexicon
    if _lexicon is None or refresh:
        _lexicon = Lexicon(run_query)
    return _lexicon


# ======================================================================================
# 3. Years and ranges
# ======================================================================================
_RANGE_PATTERNS = [   # (regex on the lower-case text, slots); order matters, first match wins per span
    (rf"\bbetween {_YEAR} and {_YEAR}\b", ("year_from", "year_to")),
    (rf"\bfrom {_YEAR} (?:to|until|till|through|and) {_YEAR}\b", ("year_from", "year_to")),
    (rf"\b{_YEAR} ?(?:-|to|until|till|through) ?{_YEAR}\b", ("year_from", "year_to")),
    (rf"\b(?:before|prior to|earlier than) {_YEAR}\b", ("before_year",)),
    (rf"\b(?:after|later than) {_YEAR}\b", ("after_year",)),
    (rf"\b(?:since|from|starting(?: in| from)?) {_YEAR}\b", ("year_from",)),
    (rf"\b(?:until|till|up to|through|by) {_YEAR}\b", ("year_to",)),
]


def extract_years(text_lower: str) -> dict:
    """'in 2020' -> year; 'between 2014 and 2021' / '2014-2021' -> year_from, year_to;
    'before 2020' -> before_year (exclusive); 'after 2015' -> after_year (exclusive);
    'since 2018' -> year_from; 'until 2010' -> year_to. Two loose years -> a range."""
    found: dict = {}
    text = re.sub(r"[–—]", "-", text_lower)
    for pattern, slots in _RANGE_PATTERNS:
        for m in re.finditer(pattern, text):
            values = [int(v) for v in m.groups()]
            for slot, value in zip(slots, values):
                found.setdefault(slot, value)
            if len(values) == 2 and found.get("year_from", 0) > found.get("year_to", 9999):
                found["year_from"], found["year_to"] = found["year_to"], found["year_from"]
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]   # consume
    loose = [int(y) for y in re.findall(rf"\b{_YEAR}\b", text)]
    if len(loose) == 1 and not found:
        found["year"] = loose[0]
    elif len(loose) == 1:
        found.setdefault("year", loose[0])
    elif len(loose) >= 2:
        found.setdefault("year_from", min(loose))
        found.setdefault("year_to", max(loose))
    return found


def _year_window(years: dict) -> tuple[int, int] | None:
    """The season interval the message talks about, used to narrow ambiguous names."""
    if not years:
        return None
    if "year" in years:
        lo = hi = years["year"]
    else:
        lo = years.get("year_from", years["after_year"] + 1 if "after_year" in years else 1950)
        hi = years.get("year_to", years["before_year"] - 1 if "before_year" in years else 2100)
    return lo, hi


# ======================================================================================
# 4. Resolving a name that fits several entities
# ======================================================================================
def resolve(ids: set, stats: dict, window: tuple | None) -> tuple[list, str]:
    """Apply the narrowing rule. Returns (remaining candidates, reason)."""
    cands = sorted(ids)
    if len(cands) == 1:
        return cands, "unique"
    if window:
        lo, hi = window
        active = [i for i in cands if i in stats and stats[i]["first_year"] <= hi and stats[i]["last_year"] >= lo]
        if len(active) == 1:
            return active, "only one active in those seasons"
        if active:
            cands = active
    ranked = sorted(cands, key=lambda i: -stats.get(i, {}).get("races", 0))
    top = stats.get(ranked[0], {}).get("races", 0)
    rest = sum(stats.get(i, {}).get("races", 0) for i in ranked[1:])
    if top >= DOMINANCE * max(rest, 1):
        return ranked[:1], f"dominant ({top} races vs {rest})"
    return ranked, "ambiguous"


# ======================================================================================
# 5. Extraction
# ======================================================================================
def _find_mentions(lex: Lexicon, words: list[str], cased: list[str]) -> list[dict]:
    """Longest-first matching over word n-grams; each word is used by at most one mention."""
    used = [False] * len(words)
    mentions = []
    for n in range(min(lex.max_len, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            if any(used[i:i + n]):
                continue
            key = tuple(words[i:i + n])
            kinds = lex.index.get(key)
            if not kinds:
                continue
            if n == 1:
                w = key[0]
                if w in NEVER_SINGLE or w.isdigit():
                    continue
                if w in _STOP and "gp" not in kinds:
                    continue      # F1 / question words ("Driver standings ...") are never a name on their own
                if w in COMMON_WORD_SURNAMES and "gp" not in kinds and not cased[i][:1].isupper():
                    continue      # "uphill", "in march": ordinary words, not names (unless Capitalised)
            for j in range(i, i + n):
                used[j] = True
            mentions.append({"pos": i, "text": " ".join(cased[i:i + n]), "kinds": kinds, "fuzzy": False})
    # Fuzzy fallback for misspelt single words ("Hamiltn", "Verstapen", "Silverstne")
    vocab = list(lex.single_word_aliases)
    for i, w in enumerate(words):
        if used[i] or len(w) < FUZZY_MIN_LEN or w in _STOP or w.isdigit():
            continue
        cutoff = FUZZY_CUTOFF if cased[i][:1].isupper() else FUZZY_CUTOFF_LOWER
        close = difflib.get_close_matches(w, vocab, n=1, cutoff=cutoff)
        if close and close[0] not in COMMON_WORD_SURNAMES and close[0] not in _STOP:
            used[i] = True
            mentions.append({"pos": i, "text": cased[i], "kinds": lex.index[(close[0],)],
                             "fuzzy": True, "matched": close[0]})
    return sorted(mentions, key=lambda m: m["pos"])


_TEAM_CONTEXT = {"at", "for", "with", "joined", "drove", "drive", "drives", "driving", "raced"}


def _kind_of(kinds: dict, prev_word: str = "", other_driver_named: bool = False) -> str:
    """One mention, one kind. A Grand Prix name beats everything. A word that is both a constructor and
    a driver surname ('Williams', 'McLaren', 'Prost') is the constructor after 'at / for / with'
    ("Norris at McLaren") or when no other driver is named ("How reliable was Williams?"), and the
    driver when it is compared with another driver ("Senna or Prost")."""
    if "gp" in kinds:
        return "gp"
    if "constructor" in kinds and "driver" in kinds:
        return "driver" if other_driver_named and prev_word not in _TEAM_CONTEXT else "constructor"
    for kind in ("constructor", "circuit", "driver"):
        if kind in kinds:
            return kind
    raise ValueError(kinds)


def _question(kind, mention, labels):
    noun = {"driver": "driver", "constructor": "team", "circuit": "circuit"}[kind]
    opts = ", ".join(labels[:-1]) + f" or {labels[-1]}" if len(labels) > 1 else labels[0]
    return f"Which {noun} do you mean by \"{mention}\": {opts}?"


def extract(message: str, run_query=None) -> dict:
    """Extract every entity in `message`.

    Returns
      entities    {key: value or None} for all ENTITY_KEYS (the retrieval layer's parameters)
      names       {key: readable name} for the trace and the cache display
      mentioned   keys this message actually named (the cache replaces only these)
      ambiguous   [{slot, mention, candidates: [{id, label}], question}]  -> ask, do not guess
      references  pronouns to fill from the cache: "driver", "constructor", "race", "circuit", "season"
      notes       how each name was decided (fuzzy matches, narrowing), for the trace and error analysis
      clarification  the question to ask the user, or None
    """
    lex = get_lexicon(run_query)
    text_lower = " ".join(tokens(message))
    words, cased = tokens(message), tokens(message, keep_case=True)
    years = extract_years(" ".join(re.sub(r"[^\w\s–—-]", " ", _strip_accents(message)).lower().split()))
    window = _year_window(years)

    entities = {k: None for k in ENTITY_KEYS}
    entities.update(years)
    names, ambiguous, notes = {}, [], []
    drivers: list[int] = []

    mentions = _find_mentions(lex, words, cased)
    for m in mentions:
        others = any("driver" in o["kinds"] and "constructor" not in o["kinds"] for o in mentions if o is not m)
        kind = _kind_of(m["kinds"], words[m["pos"] - 1] if m["pos"] else "", others)
        ids = m["kinds"][kind]
        if m["fuzzy"]:
            notes.append(f"'{m['text']}' read as '{m['matched']}' (spelling)")

        if kind == "gp":
            if entities["gp_name"] is None:
                entities["gp_name"] = next(iter(ids))
                names["gp_name"] = entities["gp_name"]
            continue

        if kind == "driver":
            stats, label = lex.driver_stats, lex.driver_label
        elif kind == "constructor":
            stats, label = lex.constructor_stats, lex.constructor_label
        else:   # circuit: 'activity' = seasons in which it hosted a race
            stats = {cid: {"first_year": min(ys), "last_year": max(ys), "races": len(ys)}
                     for cid, ys in lex.circuit_years.items()}
            label = lex.circuit_label
            if window:   # a country + a season: keep circuits that hosted a race in that window
                lo, hi = window
                hosted = {c for c in ids if any(lo <= y <= hi for y in lex.circuit_years.get(c, ()))}
                ids = hosted or ids

        chosen, reason = resolve(set(ids), stats, window)
        if len(chosen) > 1:
            slot = {"driver": "driver_id_2" if drivers else "driver_id",
                    "constructor": "constructor_id", "circuit": "circuit_id"}[kind]
            labels = [label(i) for i in chosen]
            ambiguous.append({"slot": slot, "mention": m["text"], "kind": kind,
                              "candidates": [{"id": i, "label": l} for i, l in zip(chosen, labels)],
                              "question": _question(kind, m["text"], labels)})
            if kind == "driver":
                drivers.append(None)      # keep the position: the next driver is still driver_id_2
            continue
        value = chosen[0]
        if reason != "unique":
            notes.append(f"'{m['text']}' -> {label(value)}: {reason}")

        if kind == "driver":
            if value in drivers:
                continue                  # same driver named twice
            drivers.append(value)
            slot = "driver_id" if len(drivers) == 1 else "driver_id_2" if len(drivers) == 2 else None
            if slot:
                entities[slot], names[slot] = value, lex.drivers[value]["full_name"]
            else:
                notes.append(f"more than two drivers named; '{m['text']}' ignored")
        elif kind == "constructor" and entities["constructor_id"] is None:
            entities["constructor_id"], names["constructor_id"] = value, lex.constructors[value]["name"]
        elif kind == "circuit" and entities["circuit_id"] is None:
            entities["circuit_id"], names["circuit_id"] = value, lex.circuits[value]["name"]

    references = []
    if _DRIVER_PRONOUN.search(text_lower) and not drivers:
        references.append("driver")
    if _TEAM_REF.search(text_lower) and entities["constructor_id"] is None:
        references.append("constructor")
    if _RACE_REF.search(text_lower):
        references.append("race")
    if _CIRCUIT_REF.search(text_lower) and entities["circuit_id"] is None:
        references.append("circuit")
    if _SEASON_REF.search(text_lower) and not years:
        references.append("season")

    return {
        "entities": entities,
        "names": names,
        "mentioned": [k for k, v in entities.items() if v is not None],
        "ambiguous": ambiguous,
        "references": references,
        "notes": notes,
        "clarification": ambiguous[0]["question"] if ambiguous else None,
    }


def hint_entities(result: dict) -> dict:
    """Entities to pass to the intent classifier: the extracted values PLUS a placeholder for each
    ambiguous slot, so "How many wins did Schumacher have?" still counts as naming a driver."""
    hints = {k: v for k, v in result["entities"].items() if v is not None}
    for a in result["ambiguous"]:
        hints.setdefault(a["slot"], "ambiguous")
    for ref in result["references"]:
        hints.setdefault({"driver": "driver_id", "constructor": "constructor_id", "circuit": "circuit_id",
                          "race": "gp_name", "season": "year"}[ref], "from_cache")
    return hints


if __name__ == "__main__":
    import json
    print("Entity extractor. Empty line to quit.")
    while (msg := input("> ").strip()):
        r = extract(msg)
        shown = {k: v for k, v in r["entities"].items() if v is not None}
        print("  entities:", json.dumps(shown, ensure_ascii=False))
        for key in ("names", "references", "notes"):
            if r[key]:
                print(f"  {key}:", r[key])
        if r["clarification"]:
            print("  ASK:", r["clarification"])