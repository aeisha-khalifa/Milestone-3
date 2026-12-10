"""LLM-layer evaluation (Part 3): same prompts, same retrieved context, every model, zero- and few-shot.

Usage (from the repo root):
  python evaluation/run_llm_eval.py --tag baseline
  python evaluation/run_llm_eval.py --tag improved --prompt v2 --tasks explain       # only the explanation task
  python evaluation/run_llm_eval.py --tag improved --models openai/gpt-oss-20b --styles few
  python evaluation/run_llm_eval.py --tag baseline --limit 5          # quick trial
  python evaluation/run_llm_eval.py --tag baseline --report-only      # rebuild tables from saved calls

Inputs (read-only copies of Part 2's output, evaluation/fixtures/):
  qa_results.json        retrieved rows per question (= gold: produced by the correct template, not hand-typed)
  qa_test_set.json       intent + entities per question
  template_meta.json     description + scope text of each template
  explanation_cases.json driver-and-race cases with the explanation context

Outputs (evaluation/results_llm/<tag>/):
  calls.jsonl            every model call (resumable: finished calls are skipped on rerun)
  per_item.csv           one scored row per call
  summary.md / .csv      one row per model x style with the metrics of the brief
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import llm  # noqa: E402

FIX = ROOT / "evaluation" / "fixtures"
OUT = ROOT / "evaluation" / "results_llm"

# --------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------
_NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


_SPACES = dict.fromkeys(map(ord, "\u202f\u00a0\u2009\u2007\u200a"), " ")
_HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2212"), "-")
_QUOTES = {ord("\u2019"): "'", ord("\u2018"): "'"}


def clean(text: str) -> str:
    """Normalise before matching: markdown emphasis and quotes removed, non-breaking spaces/hyphens made plain, and
    thousands written with a narrow space ('24 409') joined, so '**388.5**', '"388.5"' and 'Barcelona\u2011Catalunya' match."""
    text = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", text or "")   # '24 409' -> '24409'
    text = text.translate(_SPACES).translate(_HYPHENS).translate(_QUOTES)
    return re.sub(r"[*_`\"\u201c\u201d]", "", text)


def numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(clean(text)):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


_WORDNUM = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}


def numbers_with_words(text: str) -> list[float]:
    """Numbers plus number words ('Two drivers' -> 2). Used only to find REQUIRED values, never to flag extras."""
    low = clean(text).lower()
    extra = [0.0] if re.search(r"\bnone\b|\bzero\b|\bno (?:wins?|podiums?|points?|poles?|races?|finish)", low) else []
    return numbers(text) + [_WORDNUM[w] for w in re.findall(r"[a-z]+", low) if w in _WORDNUM] + extra


_TENS = {"thirty": 30.0, "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0, "ninety": 90.0,
         "hundred": 100.0}


def unsupported_number_words(answer: str, allowed: list[float]) -> list[str]:
    """Number WORDS ('seven', 'thirty') whose value is nowhere in the context. 'one' is ignored (it is ordinary
    prose: 'one of', 'no one'); the digits check cannot see these, so a wrong 'seven retirements' would pass it."""
    values = {w: v for w, v in _WORDNUM.items() if w not in ("zero", "one")}
    values.update(_TENS)
    out = []
    for w in re.findall(r"[a-z]+", clean(answer).lower()):
        if w in values and not any(abs(values[w] - abs(a)) < 1e-6 for a in allowed):
            out.append(w)
    return out


def gold_pairs(question: str, rows: list[dict]) -> list[tuple[str, list[float]]]:
    """(entity, [its asked numbers]) for rows that are about different entities, so we can check that every number in
    the answer is attached to the RIGHT entity (a swap such as Hamilton's wins given to Alonso passes every other check)."""
    q = question.lower()
    cols = list(rows[0].keys())
    asked = [c for c in cols if c in _COL_HINTS and re.search(_COL_HINTS[c], q)]
    if "driver_1" in cols and "driver_2" in cols and "driver_1_ahead" in cols:      # one row, two drivers
        r = rows[0]
        return [(r["driver_1"], [float(r["driver_1_ahead"])]), (r["driver_2"], [float(r["driver_2_ahead"])])]
    use = rows[:3]
    for c in _NAME_COLS:
        values = [r.get(c) for r in use if isinstance(r.get(c), str)]
        if len(set(values)) > 1 and len(values) == len(use):
            pairs = []
            for r in use:
                nums = [float(r[a]) for a in asked if isinstance(r.get(a), (int, float)) and not isinstance(r.get(a), bool)]
                pairs.append((r[c], nums))
            return pairs
    return []


def _mention_spans(text: str, pairs: list[tuple[str, list[float]]]) -> dict[str, list[tuple[int, int]]]:
    """Where each entity is mentioned: its full name, or a word of it (>3 letters) that no OTHER entity shares
    ('Circuit' is shared by every circuit, so it is not used to tell them apart)."""
    names = [clean(n).lower() for n, _ in pairs]
    words = [{w for w in re.split(r"[\s\-]+", n) if len(w) > 3} for n in names]
    spans = {}
    for i, (name, _) in enumerate(pairs):
        keys = {names[i]} | {w for w in words[i] if not any(w in words[j] for j in range(len(names)) if j != i)}
        spans[name] = sorted({(m.start(), m.end()) for k in keys for m in re.finditer(re.escape(k), text)})
    return spans


def attribution_errors(answer: str, pairs: list[tuple[str, list[float]]]) -> list[str]:
    """Is every number attached to its OWN entity? Writing styles differ ('Prost 106 podiums' vs '106 podiums for
    Prost' vs 'Hamilton beat Alonso 209 times'), so the answer passes if ANY one reading rule assigns all numbers to
    the right entity: the nearest mention BEFORE the number, the nearest AFTER it, or simply the nearest. A swap that
    no single rule explains is reported. Numbers equal for two entities are skipped, and so are entities the answer
    never names (the correctness check already covers those)."""
    if len(pairs) < 2:
        return []
    text = clean(answer).lower()
    spans = _mention_spans(text, pairs)
    if sum(1 for v in spans.values() if v) < 2:
        return []
    occ = [(float(m.group(0).replace(",", "")), m.start(), m.end()) for m in _NUM.finditer(text)]
    checks = []                                             # (entity, value, [number positions])
    for name, nums in pairs:
        if not spans[name]:
            continue
        for v in nums:
            if any(v in other for n2, other in pairs if n2 != name):
                continue
            where = [(a, b) for val, a, b in occ if abs(val - v) < 1e-6]
            if where:
                checks.append((name, v, where))
    if not checks:
        return []

    def owner(rule, a, b):
        cands = []
        for n, sp in spans.items():
            for ms, me in sp:
                if rule == "before" and me <= a:
                    cands.append((a - me, n))
                elif rule == "after" and ms >= b:
                    cands.append((ms - b, n))
                elif rule == "nearest":
                    cands.append((a - me if me <= a else (ms - b if ms >= b else 0), n))
        return min(cands)[1] if cands else None

    # order rule: "X ... N, Y ... M" - entities listed in the order their numbers are given
    firsts = [(min(a for a, _ in where), spans[name][0][0]) for name, _v, where in checks]
    if len({f[1] for f in firsts}) == len(firsts) and             [f[1] for f in sorted(firsts)] == sorted(f[1] for f in firsts):
        return []
    for rule in ("before", "after", "nearest"):
        if all(any(owner(rule, a, b) == name for a, b in where) for name, _v, where in checks):
            return []
    return [f"{v:g} is not next to {name}" for name, v, where in checks
            if not any(owner("nearest", a, b) == name for a, b in where)] or ["numbers are attached to the wrong entities"]


def num_close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


_WORD = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’\-]+")
STOP = {w.lower() for w in """
The This That These Those There Here It Its In On At For From With Without Of And Or But If As By To An A Is Are Was Were
Be Been Has Have Had Not No Yes Based According Overall Note Scope Context Results Result Data Graph Knowledge Formula One
Grand Prix Grands Prixs Sprint Sprints Season Seasons Race Races Driver Drivers Team Teams Constructor Constructors
Podium Podiums Points Wins Win Finish Finished Position Positions Career Q Qualifying Pole Pit Stop Stops Lap Laps
However Also Only Both Each Most More Less Fewer Other Another Together Meanwhile Specifically Total Average Count
Please Sorry Unfortunately Therefore Since While Although Between Before After During Over Under Since Per Via Based
Mr Ms Ahead Behind First Second Third Fourth Fifth Top Best Worst Fastest Slowest Longest Shortest Highest Lowest
January February March April May June July August September October November December
DNQ DNF DNS DSQ SHAP LIME
""".split()}


def vocab(*chunks) -> set[str]:
    words = set()
    for c in chunks:
        text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=str)
        for w in _WORD.findall(clean(text)):
            w = w.lower()
            words.add(w)
            words.update(p for p in re.split(r"['\-]", w) if len(p) > 1)   # 'Spa' is part of 'Spa-Francorchamps'
    return words


def unsupported_names(answer: str, allowed: set[str]) -> list[str]:
    """Capitalised words that are neither in the context/question nor common words. Sentence-initial words skipped."""
    bad = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", clean(answer)):
        words = list(_WORD.finditer(sentence))
        for i, m in enumerate(words):
            w = m.group(0)
            if not w[0].isupper():
                continue
            if i == 0:                      # a sentence opener is only checked when it looks like a name:
                nxt = words[1].group(0) if len(words) > 1 else ""          # followed by a capital, or a possessive
                after = sentence[m.end():m.end() + 1]                    # "Additionally, Max ..." is not a name
                if after == "," or not (nxt[:1].isupper() or "'" in w or "’" in w):
                    continue
            if w.lower() in STOP or w.lower() in allowed or w.lower().rstrip("s") in allowed:
                continue
            # allow possessives / hyphen parts that are in the vocabulary
            parts = re.split(r"['’\-]", w.lower())
            if all(p in allowed or p in STOP or p in ("s", "") for p in parts):
                continue
            bad.append(w)
    return bad


def unsupported_numbers(answer: str, allowed: list[float], tol: float = 1e-6) -> list[float]:
    # compared by magnitude: the direction of a contribution is checked separately (sign_errors)
    return [n for n in numbers(answer) if not any(abs(abs(n) - abs(a)) <= tol for a in allowed)]


_LOOSE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def numbers_loose(text: str) -> list[float]:
    """Every number in a text, including digits glued to letters ('P19', '19th'). Used for the ALLOWED set, so a
    grid slot written 'P19' in the context licenses '19' in the answer."""
    return [float(m.replace(",", "")) for m in _LOOSE.findall(clean(text))]


def split_derived(bad: list[float], allowed: list[float]) -> tuple[list[float], list[float]]:
    """Separate 'derived' numbers (a context ratio written as a percentage: 0.8621 -> 86.21) from truly unsupported ones."""
    derived = [n for n in bad if any(0 < abs(a) <= 1 and abs(n - a * 100) <= 0.011 for a in allowed)]
    return [n for n in bad if n not in derived], derived


_SIGNED = re.compile(r"(?<![\w.])([+-])(\d+(?:\.\d+)?)")


def sign_errors(text: str, ctx: dict) -> list[str]:
    """A contribution printed with the wrong sign: '-2.6' for something that pushed the estimate UP, or '+3.6' for
    something that pushed it DOWN (the context holds the magnitude; the direction is in the words)."""
    signed = [(m.group(1), float(m.group(2))) for m in _SIGNED.finditer(clean(text))]
    errors = []
    for item in ctx["pushed_up"]:
        if any(sg == "-" and abs(v - abs(item["points"])) <= 0.15 for sg, v in signed):
            errors.append(f"{item['label']}: pushed UP but written -{abs(item['points'])}")
    for item in ctx["pushed_down"]:
        if any(sg == "+" and abs(v - abs(item["points"])) <= 0.15 for sg, v in signed):
            errors.append(f"{item['label']}: pushed DOWN but written +{abs(item['points'])}")
    return errors


# --------------------------------------------------------------------------------------------
# Gold facts for QA items (taken from the retrieved rows themselves)
# --------------------------------------------------------------------------------------------
# Which numeric column(s) a question asks for (regex on the question). Only these are required in the answer.
_COL_HINTS = {
    "points": r"point", "wins": r"\bwins?\b|\bwon\b", "podiums": r"podium", "races_started": r"how many races (?:did|has|have)|starts",
    "poles": r"\bpoles?\b", "reliability": r"reliab|dependab", "avg_finish": r"average (?:finish|position)|typical finish|average finishing",
    "total_stops": r"how many (?:pit )?stops|number of (?:pit )?stops|total (?:pit )?stops|stops did",
    "avg_stops_per_driver": r"average (?:number of )?stops|stops per driver",
    "avg_stop_seconds": r"(?:average|typical|mean|usual).*(?:pit|stop)|(?:pit|stop).*(?:average|typical|mean)",
    "fastest_stop_seconds": r"fastest|quickest", "duration": r"fastest|quickest|shortest", "places_gained": r"gain",
    "races_held": r"how many (?:races|grands? prix)", "drivers_count": r"how many drivers", "q3_appearances": r"\bq3\b",
    "conversion_rate": r"front[- ]row|convert|how often", "drivers_changed": r"how many drivers",
    "mechanical_rate": r"mechanical|failure", "times": r"most|often|usual|reasons",
    "driver_1_ahead": r"ahead|more often|beat", "driver_2_ahead": r"ahead|more often|beat",
}
_NAME_COLS = ("driver", "driver_1", "driver_2", "constructor", "circuit", "race", "location", "country", "reason")
_WHO_COLS = ("driver", "constructor", "circuit")
_PLURAL = r"\b(?:drivers|teams|circuits|constructors|podium|reasons|races|stops)\b|show|list|\ball\b|which (?:\w+ )?(?:changed|switched|raced)"
_SINGLE = r"\b(?:most|highest|best|fastest|quickest|led|biggest|largest|first|won)\b"


def gold_facts(question: str, rows: list[dict]) -> dict:
    """What the answer must contain, derived from the retrieved rows and what the question asks.

    * 'single answer' questions ('who has the most...', 'which year...', 'who led...'): the FIRST row only.
    * list questions ('which circuits...', 'who finished on the podium', 'show the fastest...'): the first 3 rows.
    * numbers: only the columns the question asks about (see _COL_HINTS); none if it asks for none (e.g. 'which country').
    * names: a single answer names the first row's driver/constructor/circuit; a list names the FIRST column whose
      value differs between rows (the thing being listed), not every side column.
    * follow-ups with no keywords ('And in 2020?', '2021?') must give the headline figure (points).
    """
    q = question.lower()
    single = bool(re.search(_SINGLE, q)) and not re.search(_PLURAL, q)
    use = rows[:1] if single else rows[:3]
    cols = list(rows[0].keys())
    asked = [c for c in cols if c in _COL_HINTS and re.search(_COL_HINTS[c], q)]
    if not asked and re.match(r"\s*(?:and|what about|how about|\d{4}\b)", q) and "points" in cols:
        asked = ["points"]
    nums, names = [], []
    for r in use:
        for c in asked:
            v = r.get(c)
            if isinstance(v, str) and re.fullmatch(r"\d+(?:\.\d+)?", v):
                v = float(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                nums.append(float(v))
    asks_year = re.search(r"(?:which|what) (?:year|season)", q)
    if asks_year and "season" in cols:
        nums += [float(r["season"]) for r in use if isinstance(r.get("season"), (int, float))]
    is_country = bool(re.search(r"\bcountry\b", q))
    is_where = bool(re.search(r"\bwhere\b|\blocated\b|\blocation\b", q))
    is_who = bool(re.match(r"\s*(?:who|which|in which)\b", q)) or bool(re.search(r"\b(?:fastest|quickest)\b", q))
    if is_country and isinstance(rows[0].get("country"), str):
        names.append(rows[0]["country"])
    elif is_where and isinstance(rows[0].get("location"), str):
        names.append(rows[0]["location"])
    elif single and not asks_year and is_who:
        for col in _WHO_COLS:
            if isinstance(rows[0].get(col), str):
                names.append(rows[0][col])
                break
    elif len(use) > 1:
        for col in _NAME_COLS:
            values = [r.get(col) for r in use if isinstance(r.get(col), str)]
            if len(set(values)) > 1:
                names += list(dict.fromkeys(values))
                break
    return {"numbers": nums, "names": list(dict.fromkeys(names))}


def name_in(answer: str, name: str) -> bool:
    a = clean(answer).lower()
    n = clean(name).lower()
    if n in a:
        return True
    parts = [p for p in re.split(r"\s+", n) if len(p) > 3]
    return bool(parts) and parts[-1] in a


def score_qa(item: dict, answer: str) -> dict:
    rows = item["rows"][: llm.MAX_ROWS_IN_PROMPT]
    gold = gold_facts(item["question"], rows)
    have = numbers_with_words(answer)
    missing_n = [n for n in gold["numbers"] if not any(num_close(n, x) for x in have)]
    missing_s = [s for s in gold["names"] if not name_in(answer, s)]
    total = len(gold["numbers"]) + len(gold["names"])
    found = total - len(missing_n) - len(missing_s)
    allowed_nums = numbers_loose(json.dumps(rows, default=str))
    allowed_nums += numbers_loose(item["question"]) + numbers_loose(json.dumps(item.get("entities") or {})) + numbers_loose(item.get("scope", ""))
    allowed_words = vocab(rows, item["question"], item.get("entities") or {}, item.get("scope", ""),
                          item.get("description", ""), item.get("template", ""))
    bad_n, derived = split_derived(unsupported_numbers(answer, allowed_nums), allowed_nums)
    ctx_words = " ".join([item.get("scope", ""), item.get("description", ""), item["question"]]).lower()
    spelled = [v for w, v in {**_WORDNUM, **_TENS}.items() if re.search(r"\b" + w + r"\b", ctx_words)]
    bad_n = bad_n + unsupported_number_words(answer, allowed_nums + spelled + [len(rows)])
    bad_s = unsupported_names(answer, allowed_words)
    swaps = attribution_errors(answer, gold_pairs(item["question"], rows)) if rows else []
    return {"derived_numbers": derived, "attribution_errors": swaps, "gold_total": total, "gold_found": found,
            "correct": ((found == total) and not swaps) if total else None,
            "correct_fraction": found / total if total else 1.0,
            "gold_numbers": gold["numbers"], "gold_names": gold["names"],
            "missing": [str(x) for x in missing_n + missing_s],
            "unsupported_numbers": bad_n, "unsupported_names": bad_s,
            "faithful": not bad_n and not bad_s}


_INSUFFICIENT = re.compile(r"insufficient|does not (?:contain|include|provide|have|say|mention)|doesn['’]t (?:contain|include|provide)|"
                           r"not (?:enough|provided|available|given|included|contain)|cannot|can['’]t|unable|no (?:information|data)|"
                           r"missing|not (?:possible|answerable)|doesn['’]t (?:say|have)|isn['’]t (?:in|provided)", re.I)


# --------------------------------------------------------------------------------------------
# Explanation scoring
# --------------------------------------------------------------------------------------------
FEATURE_ALIASES = {
    "grid_pos": ["grid", "starting position", "starting on", "starting from", "starting second", "start from", "started", "starts"],
    "grid_zero": ["pit lane", "no normal grid", "grid slot"],
    "quali_pos_imp": ["qualifying position", "qualified", "qualifying result"],
    "has_quali": ["qualifying result exists", "recorded qualifying", "qualifying time", "whether a qualifying"],
    "q1_gap_pct": ["q1"], "q2_gap_pct": ["q2"], "q3_gap_pct": ["q3"],
    "q_gap_pct": ["gap to pole", "qualifying gap", "gap to the fastest", "qualifying pace"],
    "drv_form3": ["last 3 races", "last three races", "three races", "form over the last 3"],
    "drv_form5": ["last 5 races", "last five races", "five races", "recent form"],
    "cons_form3": ["team's recent form", "team form", "constructor form", "team's form over the last 3", "team's last 3"],
    "cons_form5": ["team's recent form", "team form", "constructor form", "team's form over the last 5", "team's last 5"],
    "circuitId": ["circuit", "track"], "age": ["age", "years old"],
}


def named_features(text: str, ctx: dict) -> set[str]:
    low = clean(text).lower()
    labels = {x["feature"]: x["label"].lower() for x in ctx["pushed_up"] + ctx["pushed_down"]}
    labels.update({fv["feature"]: fv["label"].lower() for fv in ctx.get("feature_values", [])})
    found = set()
    for feat, label in labels.items():
        aliases = [label] + FEATURE_ALIASES.get(feat, [])
        if any(a in low for a in aliases):
            found.add(feat)
    return found


_CAUSAL = re.compile(r"\b(because|caused?|causing|due to|led to|leads? to|thanks to|explains why|results? in|"
                     r"made (?:him|her|them|it)|is why|reason (?:he|she|they)|responsible for)\b", re.I)


_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without)\b|n['’]t\b", re.I)


def causal_phrases(text: str) -> list[str]:
    """Causal wording, ignoring negated uses such as 'does not claim that any factor will cause a podium'."""
    text = clean(text)
    found = []
    for m in _CAUSAL.finditer(text):
        window = text[max(0, m.start() - 60): m.start()]
        window = re.split(r"[.;!?]", window)[-1]            # negation only counts inside the same sentence
        if not _NEGATION.search(window):
            found.append(m.group(0))
    return found


def ctx_numbers(ctx: dict) -> list[float]:
    return numbers_loose(json.dumps(ctx, ensure_ascii=False, default=str))


def score_explanation(ctx: dict, answer: str) -> dict:
    top = {x["feature"] for x in ctx["pushed_up"] + ctx["pushed_down"]}
    named = named_features(answer, ctx)
    hit = top & named
    allowed = ctx_numbers(ctx)
    # explanations may round ("about 20 points" for 19.6), so numbers are compared within 0.5
    bad_n, derived = split_derived([n for n in numbers(answer) if not any(abs(abs(n) - abs(a)) <= 0.5 for a in allowed)], allowed)
    allowed_words = vocab(ctx)
    bad_s = unsupported_names(answer, allowed_words)
    causal = causal_phrases(answer)
    return {"top_features": sorted(top), "named_features": sorted(named), "top_named": sorted(hit),
            "fidelity_recall": len(hit) / len(top) if top else 1.0,
            "unsupported_numbers": bad_n, "unsupported_names": bad_s, "faithful": not bad_n and not bad_s,
            "derived_numbers": derived, "sign_errors": sign_errors(answer, ctx),
            "causal_phrases": causal, "causal": bool(causal)}


# --------------------------------------------------------------------------------------------
# Case loading
# --------------------------------------------------------------------------------------------
def load_cases() -> dict:
    """QA contexts come from qa_context.json (FULL rows, produced by make_fixtures.py from the live templates).
    Out-of-scope questions come from qa_results.json (they have no rows)."""
    full = json.load(open(FIX / "qa_context.json", encoding="utf-8"))
    results = json.load(open(FIX / "qa_results.json", encoding="utf-8"))
    qa, oos, nodata = [], [], []
    for r in full:
        item = {"id": r["id"], "kind": r["kind"], "question": r["question"], "intent": r["intent"], "entities": r["entities"],
                "template": r["template"], "rows": r["rows"], "description": r["description"], "scope": r["scope"],
                "gold_source": "qa_context.json (correct template output, no row cap)"}
        if r["kind"] == "no_data":
            nodata.append(item)
        elif r["rows"]:
            qa.append(item)
    for r in results:
        if r["kind"] == "out_of_scope":
            oos.append({"id": r["id"], "kind": r["kind"], "question": r["question"], "intent": "out_of_scope",
                        "entities": {}, "template": "", "rows": [], "description": "", "scope": ""})
    expl = json.load(open(FIX / "explanation_cases.json", encoding="utf-8"))
    return {"qa": qa, "oos": oos, "nodata": nodata, "expl": expl}


# --------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------
def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done[(rec["model"], rec["style"], rec["task"], rec["id"])] = rec
    return done


def run(args) -> list[dict]:
    cases = load_cases()
    outdir = OUT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    calls_path = outdir / "calls.jsonl"
    done = load_done(calls_path)
    qa = cases["qa"][: args.limit] if args.limit else cases["qa"]
    expl = cases["expl"][: args.limit] if args.limit else cases["expl"]
    oos = cases["oos"][: args.limit] if args.limit else cases["oos"]
    # An out-of-scope question paired with rows that cannot answer it: does the model say the context is insufficient?
    probe_rows = cases["qa"][0]
    jobs = []
    for model in args.models:
        for style in args.styles:
            if "qa" in args.tasks:
                jobs += [(model, style, "qa", it) for it in qa]
            if "refusal_probe" in args.tasks:
                jobs += [(model, style, "refusal_probe", it) for it in oos]
            if "explain" in args.tasks:
                jobs += [(model, style, "explain", c) for c in expl]
    records = []
    exhausted: set[str] = set()
    with open(calls_path, "a", encoding="utf-8") as fh:
        for n, (model, style, task, it) in enumerate(jobs, 1):
            key_id = it["id"] if task != "explain" else it["race_id"].__str__() + "-" + str(it["driver_id"])
            key = (model, style, task, key_id)
            if key in done and not args.force and done[key]["status"] != "error":   # failed calls are retried
                records.append(done[key])
                continue
            if model in exhausted:                       # daily quota gone: skip, nothing is recorded, a rerun resumes
                continue
            if task == "qa":
                ctx = {"template": it["template"], "description": it["description"], "scope": it["scope"], "rows": it["rows"]}
                res = llm.generate_answer(it["question"], it["intent"], it["entities"], ctx, model, style, args.prompt)
            elif task == "refusal_probe":
                ctx = {"template": probe_rows["template"], "description": probe_rows["description"],
                       "scope": probe_rows["scope"], "rows": probe_rows["rows"]}
                res = llm.generate_answer(it["question"], "out_of_scope", {}, ctx, model, style, args.prompt)
            else:
                res = llm.explain_prediction(it["context"], model, style, args.prompt)
            rec = {"model": model, "style": style, "task": task, "id": key_id, "question": it.get("question") or it["case"],
                   "answer": res["answer"], "status": res["status"], "error": res["error"], "latency": res["latency"],
                   "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"], "prompt": res["prompt"],
                   "error_detail": res.get("error_detail"), "prompt_version": args.prompt}
            if res["status"] == "error" and "tokens per day" in (res.get("error_detail") or "").lower():
                exhausted.add(model)
                print(f"*** DAILY QUOTA USED UP for {model}. Its remaining calls are skipped and NOT recorded. "
                      f"Put a key from an account with quota in .env (GROQ_API_KEY) and rerun the same command to resume.",
                      flush=True)
                continue                                  # not saved: this call is redone on the next run
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)
            print(f"[{n}/{len(jobs)}] {model} {style} {task} {key_id} -> {res['status']} {res['latency']}", flush=True)
            time.sleep(args.pause)
    return records


# --------------------------------------------------------------------------------------------
# Scoring + report
# --------------------------------------------------------------------------------------------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pct(xs):
    return 100.0 * sum(1 for x in xs if x) / len(xs) if xs else None


def fmt(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def score_all(records: list[dict]) -> tuple[list[dict], list[dict]]:
    cases = load_cases()
    qa = {c["id"]: c for c in cases["qa"]}
    expl = {f"{c['race_id']}-{c['driver_id']}": c for c in cases["expl"]}
    per_item = []
    for r in records:
        row = {k: r[k] for k in ("model", "style", "task", "id", "status", "latency", "input_tokens", "output_tokens")}
        row["question"] = r["question"]
        row["answer"] = r["answer"]
        if r["status"] == "error":
            row["api_error"] = True
        if r["task"] == "qa" and r["status"] == "success":
            s = score_qa(qa[r["id"]], r["answer"])
            if s["correct"] is not None:
                row.update(correct=s["correct"], correct_fraction=s["correct_fraction"])
            row.update(misattributed="; ".join(s["attribution_errors"]), faithful=s["faithful"], gold_items=s["gold_total"], derived="; ".join(str(x) for x in s["derived_numbers"]),
                       unsupported="; ".join([str(x) for x in s["unsupported_numbers"]] + s["unsupported_names"]),
                       missing="; ".join(s["missing"]), causal=bool(causal_phrases(r["answer"])))
        elif r["task"] == "refusal_probe" and r["status"] == "success":
            row["refused"] = bool(_INSUFFICIENT.search(clean(r["answer"])))
        elif r["task"] == "explain" and r["status"] == "success":
            s = score_explanation(expl[r["id"]]["context"], r["answer"])
            row.update(fidelity_recall=s["fidelity_recall"], faithful=s["faithful"], causal=s["causal"],
                       unsupported="; ".join([str(x) for x in s["unsupported_numbers"]] + s["unsupported_names"]),
                       top_named="; ".join(s["top_named"]), causal_phrases="; ".join(s["causal_phrases"]),
                       derived="; ".join(str(x) for x in s["derived_numbers"]), sign_errors="; ".join(s["sign_errors"]))
        per_item.append(row)
    groups = defaultdict(list)
    for row in per_item:
        groups[(row["model"], row["style"])].append(row)
    summary = []
    for (model, style), rows in sorted(groups.items()):
        qrows = [x for x in rows if x["task"] == "qa"]
        ok = [x for x in qrows if "correct" in x]                 # items that have gold facts to check
        okf = [x for x in qrows if "faithful" in x]
        prow = [x for x in rows if x["task"] == "refusal_probe" and "refused" in x]
        erow = [x for x in rows if x["task"] == "explain" and "fidelity_recall" in x]
        called = [x for x in rows if x["latency"] is not None]
        summary.append({
            "model": model, "style": style,
            "qa_items": len(qrows), "qa_with_gold": len(ok), "api_errors": sum(1 for x in rows if x.get("api_error")),
            "correct_%": pct([x["correct"] for x in ok]),
            "correct_fraction_%": 100 * mean([x["correct_fraction"] for x in ok]) if ok else None,
            "faithful_%": pct([x["faithful"] for x in okf]),
            "oos_insufficient_%": pct([x["refused"] for x in prow]),
            "expl_items": len(erow),
            "expl_fidelity_recall_%": 100 * mean([x["fidelity_recall"] for x in erow]) if erow else None,
            "expl_faithful_%": pct([x["faithful"] for x in erow]),
            "expl_sign_error_%": pct([bool(x.get("sign_errors")) for x in erow]),
            "expl_derived_%": pct([bool(x.get("derived")) for x in erow]),
            "qa_derived_%": pct([bool(x.get("derived")) for x in okf]),
            "qa_misattributed_%": pct([bool(x.get("misattributed")) for x in okf]),
            "expl_causal_%": pct([x["causal"] for x in erow]),
            "qa_causal_%": pct([x["causal"] for x in okf]),
            "mean_latency_s": mean([x["latency"] for x in called]),
            "mean_input_tokens": mean([x["input_tokens"] for x in called]),
            "mean_output_tokens": mean([x["output_tokens"] for x in called]),
        })
    return per_item, summary


def write_reports(tag: str, per_item: list[dict], summary: list[dict]) -> None:
    outdir = OUT / tag
    keys = sorted({k for r in per_item for k in r}, key=lambda k: (k not in ("model", "style", "task", "id"), k))
    with open(outdir / "per_item.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_item)
    with open(outdir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    cols = [("model", "Model"), ("style", "Style"), ("correct_%", "Correct %"), ("faithful_%", "Faithful %"),
            ("oos_insufficient_%", "Says 'insufficient' on out-of-scope %"), ("expl_fidelity_recall_%", "Expl. fidelity %"),
            ("expl_faithful_%", "Expl. faithful %"), ("expl_sign_error_%", "Expl. sign errors %"),
            ("expl_derived_%", "Expl. % converted"), ("expl_causal_%", "Expl. causal wording %"),
            ("mean_latency_s", "Latency s"), ("mean_input_tokens", "In tok"), ("mean_output_tokens", "Out tok"),
            ("api_errors", "API errors")]
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for s in summary:
        lines.append("| " + " | ".join(s[k] if isinstance(s[k], str) else (str(s[k]) if isinstance(s[k], int)
                                      else fmt(s[k], 2 if "latency" in k else 1)) for k, _ in cols) + " |")
    (outdir / "summary.md").write_text(
        f"# LLM evaluation: {tag}\n\n"
        "Correct = every gold number/name from the retrieved rows appears. Faithful = no number or name outside the context.\n"
        "Out-of-scope = share of unanswerable questions where the model says the context is insufficient "
        "(the pipeline itself refuses these before any model call; this probes the model if one slips through).\n"
        "Expl. fidelity = share of the top local-contribution features the explanation names.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {outdir}")


def pipeline_checks() -> dict:
    """Deterministic, model-independent: empty results never reach a model."""
    cases = load_cases()
    ok = 0
    for it in cases["nodata"]:
        res = llm.generate_answer(it["question"], it["intent"], it["entities"], {"rows": [], "message": llm.NO_DATA_MESSAGE}, llm.MODELS[0])
        ok += res["status"] == "no_data" and res["answer"] == llm.NO_DATA_MESSAGE and res["input_tokens"] is None
    return {"no_data_cases": len(cases["nodata"]), "no_data_handled_without_llm": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--models", nargs="+", default=llm.MODELS)
    ap.add_argument("--styles", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases of each task (trial run)")
    ap.add_argument("--pause", type=float, default=0.4, help="seconds between calls (free-tier rate limits)")
    ap.add_argument("--force", action="store_true", help="redo calls already saved")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"], help="v1 = baseline prompts, v2 = improved prompts")
    ap.add_argument("--tasks", nargs="+", default=["qa", "refusal_probe", "explain"],
                    choices=["qa", "refusal_probe", "explain"], help="run only these tasks (saves API quota)")
    args = ap.parse_args()
    if not args.report_only and args.tag == "baseline" and args.prompt != "v1":
        ap.error("the 'baseline' results were produced with --prompt v1; use another --tag for v2 runs")
    if args.report_only:
        records = list(load_done(OUT / args.tag / "calls.jsonl").values())
    else:
        records = run(args)
    per_item, summary = score_all(records)
    write_reports(args.tag, per_item, summary)
    print("Pipeline check:", pipeline_checks())


if __name__ == "__main__":
    main()
