"""Run the team QA set (evaluation/qa_test_set.json) through Member 1's part only.

    python -m evaluation.run_qa_member1            # deployed classifier (hybrid)
    python -m evaluation.run_qa_member1 rules      # rule-based only (fast)

For each question it builds the session cache from `cache_before`, calls preprocess() + apply_cache(), and checks
what Member 1 hands to the rest of the app: the route, the intent and the entities (only Member 1's keys).
Missing entities (QA43, QA44) and two races at one circuit (QA42) are decided later by the retrieval layer, so here
they only need the right intent and entities.
"""
import json
import os
import sys

from src.entities import ENTITY_KEYS
from src.preprocess import apply_cache, empty_cache, preprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED_ROUTE = {"answer": "retrieve", "no_data": "retrieve", "follow_up": "retrieve", "clarify_missing": "retrieve",
                  "out_of_scope": "out_of_scope", "predict": "predict"}


def cache_from(before: dict | None) -> dict:
    cache = empty_cache()
    for k, v in (before or {}).items():
        if k == "intent":
            cache["intent"] = v
        elif k in ENTITY_KEYS:
            cache["entities"][k] = v
    return cache


def main(method=None):
    with open(os.path.join(HERE, "qa_test_set.json"), encoding="utf-8") as f:
        cases = json.load(f)
    passed = 0
    for c in cases:
        cache = cache_from(c.get("cache_before"))
        request, new_cache = apply_cache(preprocess(c["question"], method), cache)
        got = {k: v for k, v in request["entities"].items() if v is not None}
        want = {k: v for k, v in c["entities"].items() if k in ENTITY_KEYS}
        problems = []
        kind = c["kind"]
        if kind == "clarify_ambiguous" and c["ambiguous"]["type"] == "driver":
            if request["route"] != "clarify":
                problems.append(f"route {request['route']} (expected clarify: which {c['ambiguous']['surname']}?)")
        else:
            want_route = EXPECTED_ROUTE.get(kind, "retrieve")
            if request["route"] != want_route:
                problems.append(f"route {request['route']} != {want_route}")
            if kind != "out_of_scope" and request["intent"] != c["intent"]:
                problems.append(f"intent {request['intent']} != {c['intent']}")
            if kind not in ("out_of_scope",) and got != want:
                problems.append(f"entities {got} != {want}")
        if c.get("cache_unchanged") and new_cache != cache:
            problems.append("cache was changed")
        if problems:
            print(f"FAIL {c['id']}  {c['question']}")
            for p in problems:
                print(f"        {p}")
        else:
            passed += 1
            print(f"PASS {c['id']}  {c['question']}")
    print(f"\n{passed}/{len(cases)} passed (Member 1's part: route, intent, entities)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)