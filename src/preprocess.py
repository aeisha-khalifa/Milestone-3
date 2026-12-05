"""Input preprocessing: the single entry point from the chat to Member 1's part (Section 1 of the brief).

    from src.preprocess import preprocess, apply_cache

    pre = preprocess(message)                       # 1. entities, then the intent
    request, cache = apply_cache(pre, cache)        # 2. follow-ups / pronouns filled from the session cache
    if request["route"] == "retrieve": ...          # 3. Member 2: retrieval.retrieve(request["intent"], message, request["entities"])

`route` tells the app what to do next:
    "retrieve"      run the Cypher templates for request["intent"]          (8 retrieval intents)
    "predict"       open the prediction view pre-filled with request["entities"]
    "clarify"       ask request["user_message"] (ambiguous name); offer request["ambiguous"][0]["candidates"]
                    as buttons that fill the ID, then call apply_cache(pre, cache, chosen={slot: id})
    "out_of_scope"  show request["user_message"]; no retrieval trace; the cache is NOT cleared
    "rephrase"      show request["user_message"] (the classifier is unsure)
    "follow_up"     only from preprocess(); apply_cache() turns it into retrieve / predict with the cached intent
"""
from __future__ import annotations

import time

from src.entities import ENTITY_KEYS, extract, hint_entities
from src.intents import DEPLOYED_METHOD, OOS, OUT_OF_SCOPE_MESSAGE, REPHRASE_MESSAGE, get_classifier

RETRIEVE, PREDICT, CLARIFY, OUT_OF_SCOPE, REPHRASE, FOLLOW_UP = (
    "retrieve", "predict", "clarify", "out_of_scope", "rephrase", "follow_up")
NO_CONTEXT_MESSAGE = "What would you like to know? I don't have an earlier question to continue from."

# Slots that are replaced together: naming any season replaces the whole season / range of the cached question.
_YEAR_SLOTS = ("year", "year_from", "year_to", "before_year", "after_year")
_REFERENCE_SLOTS = {"driver": ("driver_id",), "constructor": ("constructor_id",), "circuit": ("circuit_id",),
                    "race": ("gp_name", "year", "circuit_id"), "season": _YEAR_SLOTS}


def _route(label: str | None, status: str, ambiguous: list) -> str:
    if status == "follow_up":
        return FOLLOW_UP
    if status == "unsure":
        return REPHRASE
    if label == OOS:
        return OUT_OF_SCOPE
    if ambiguous:
        return CLARIFY
    return PREDICT if label == "podium_prediction" else RETRIEVE


def _user_message(route: str, ambiguous: list) -> str | None:
    return {OUT_OF_SCOPE: OUT_OF_SCOPE_MESSAGE, REPHRASE: REPHRASE_MESSAGE,
            CLARIFY: ambiguous[0]["question"] if ambiguous else None}.get(route)


def preprocess(message: str, method: str | None = None) -> dict:
    """Entities first, then the intent (the rule-based part uses the entity types). Everything the log and the
    retrieval trace need is returned: intent, scores, entities, names, notes and timing."""
    t0 = time.perf_counter()
    ext = extract(message)
    t1 = time.perf_counter()
    cls = get_classifier(method or DEPLOYED_METHOD).classify(message, hint_entities(ext))
    t2 = time.perf_counter()
    route = _route(cls["label"], cls["status"], ext["ambiguous"])
    return {
        "message": message,
        "route": route,
        "intent": cls["label"],
        "user_message": _user_message(route, ext["ambiguous"]),
        "entities": ext["entities"],
        "names": ext["names"],
        "mentioned": ext["mentioned"],
        "ambiguous": ext["ambiguous"],
        "references": ext["references"],
        "notes": ext["notes"],
        "classification": cls,     # label, status, method, scores, candidates (+ decided_by for the hybrid)
        "timing_ms": {"entities": round((t1 - t0) * 1000, 1), "intent": round((t2 - t1) * 1000, 1)},
    }


# ------------------------------------------------------------------------------------------
# Session cache (reference implementation for Member 4; the cache is stored in the session state)
#   cache = {"intent": str | None, "entities": {key: value}, "names": {key: name}}
# ------------------------------------------------------------------------------------------
def empty_cache() -> dict:
    return {"intent": None, "entities": {k: None for k in ENTITY_KEYS}, "names": {}}


def apply_cache(pre: dict, cache: dict | None = None, chosen: dict | None = None) -> tuple[dict, dict]:
    """Combine this message with the session cache, following the brief (Section 1.b):
      * a follow-up keeps the cached intent and replaces ONLY the slots the new message names
        ("And in 2020?" keeps the driver, replaces the season; "What about Norris?" keeps the season)
      * a pronoun ("he", "that team", "that race") takes that slot from the cache
      * an out-of-domain question (or "rephrase" / "clarify") does not change the cache
      * `chosen` = the user's pick after a clarification, e.g. {"driver_id": 30}
    Returns (request, new_cache). request = pre with the final intent, entities and route."""
    cache = cache or empty_cache()
    request = {**pre, "entities": dict(pre["entities"]), "names": dict(pre["names"]),
               "ambiguous": list(pre["ambiguous"]), "filled_from_cache": []}

    if chosen:   # clarification answered: fill the slot, drop that ambiguity
        for slot, value in chosen.items():
            request["entities"][slot] = value
            request["mentioned"] = sorted(set(request["mentioned"]) | {slot})
        request["ambiguous"] = [a for a in request["ambiguous"] if a["slot"] not in chosen]

    route = request["route"]
    if route == FOLLOW_UP:
        if not cache["intent"]:
            request.update(route=REPHRASE, user_message=NO_CONTEXT_MESSAGE)
            return request, cache
        request["intent"] = cache["intent"]
    if route in (OUT_OF_SCOPE, REPHRASE):
        return request, cache                                    # the cache is kept unchanged

    # Which cached slots to carry over
    if route == FOLLOW_UP:
        named = set(request["mentioned"])
        if named & set(_YEAR_SLOTS):
            named |= set(_YEAR_SLOTS)                            # a new season replaces the old season / range
        carry = [k for k in ENTITY_KEYS if k not in named]
    else:
        carry = [slot for ref in request["references"] for slot in _REFERENCE_SLOTS[ref]
                 if request["entities"].get(slot) is None]
    for slot in carry:
        if request["entities"].get(slot) is None and cache["entities"].get(slot) is not None:
            request["entities"][slot] = cache["entities"][slot]
            if slot in cache["names"]:
                request["names"][slot] = cache["names"][slot]
            request["filled_from_cache"].append(slot)

    if request["ambiguous"]:
        request.update(route=CLARIFY, user_message=request["ambiguous"][0]["question"])
        return request, cache
    if route in (FOLLOW_UP, CLARIFY):
        request["route"] = PREDICT if request["intent"] == "podium_prediction" else RETRIEVE
        request["user_message"] = None

    new_cache = {"intent": request["intent"],
                 "entities": {k: request["entities"].get(k) for k in ENTITY_KEYS},
                 "names": {k: v for k, v in request["names"].items() if request["entities"].get(k) is not None}}
    return request, new_cache


if __name__ == "__main__":
    import json
    import sys
    method = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"Preprocessing ({method or DEPLOYED_METHOD}) with a session cache. Empty line to quit.")
    cache = empty_cache()
    while (msg := input("> ").strip()):
        request, cache = apply_cache(preprocess(msg, method), cache)
        shown = {k: v for k, v in request["entities"].items() if v is not None}
        print(f"  route: {request['route']}   intent: {request['intent']}")
        print(f"  entities: {json.dumps(shown, ensure_ascii=False)}")
        if request["filled_from_cache"]:
            print(f"  from cache: {request['filled_from_cache']}")
        if request["user_message"]:
            print(f"  says: {request['user_message']}")
        print(f"  cache now: intent={cache['intent']} {cache['names']}")