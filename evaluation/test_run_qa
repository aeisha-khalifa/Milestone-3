"""Does the QA runner blame the right stage?  python -m evaluation.test_run_qa   (needs Neo4j)

A fake end-to-end pipeline stands in for the teammates' stages. First a perfect one (the runner must report 55/55),
then one with deliberate mistakes, each expected at a specific stage. This tests the test, not the system.
"""
import sys

from evaluation.run_qa import evaluate, load_items
from src.retrieval import run_template

PASS = FAIL = 0


def check(label, ok, detail=""):
    global PASS, FAIL
    PASS += bool(ok)
    FAIL += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"   [{detail}]" if not ok and detail else ""))


def make_pipeline(items, run_query, flaws=None):
    flaws = flaws or {}
    by_q = {i["question"]: i for i in items}

    def pipeline(message, cache):
        it = by_q[message]
        flaw = flaws.get(it["id"])
        k = it["kind"]
        obs = {"intent": it["intent"], "entities": dict(it["entities"]), "cache": cache}
        if flaw == "intent":
            obs["intent"] = "season_history" if it["intent"] != "season_history" else "driver_performance"
            return obs
        if k in ("answer", "follow_up", "no_data"):
            if flaw == "entity":
                obs["entities"] = {**it["entities"], "year": 1900}
                return obs
            tpl = {"template": "season_drivers", "entities": {"year": 2019}}.get(flaw) if flaw == "template" else None
            ent = it["entities"]
            res = run_template(it["template"], ent, run_query=run_query)
            if flaw == "template":
                res = run_template("season_drivers", {"year": 2019}, run_query=run_query)
            if flaw == "query":
                res = {**res, "rows": res["rows"][:-1] if len(res["rows"]) > 1 else []}
            obs["result"] = res
            if flaw == "hallucination":
                obs["answer"] = "According to the graph " + " ".join(str(v) for v in res["rows"][0].values() if isinstance(v, str)) + " scored 9999 points."
            elif flaw == "misread":
                obs["answer"] = "That is a good question about Formula 1."
            elif k == "no_data":
                obs["answer"] = "The knowledge graph has no data for that question."
            return obs
        if k == "clarify_ambiguous":
            obs["clarification"] = None if flaw == "guess" else {"type": "ambiguous", "options": ["a", "b"]}
            return obs
        if k == "clarify_missing":
            obs["clarification"] = {"type": "missing", "options": ["driver"]}
            return obs
        if k == "out_of_scope":
            if flaw == "answers":
                obs["intent"] = "out_of_scope"
                obs["result"] = {"rows": [{"x": 1}]}
                return obs
            obs["out_of_scope"] = True
            obs["cache"] = dict(it.get("cache_before", {})) if flaw != "clears_cache" else {}
            return obs
        return obs
    return pipeline


def main(run_query):
    items = load_items()
    perfect = evaluate(items, run_query, make_pipeline(items, run_query))
    bad = [o for o in perfect if not o["passed"]]
    check(f"a perfect fake pipeline passes {len(perfect) - len(bad)}/{len(perfect)}", not bad, str([(o['id'], o['stage'], o['detail'][:60]) for o in bad[:3]]))

    flaws = {"QA05": "intent", "QA08": "entity", "QA10": "template", "QA13": "query", "QA01": "hallucination",
             "QA02": "misread", "QA40": "guess", "QA47": "answers", "QA38": "clears_cache"}
    res = {o["id"]: o for o in evaluate(items, run_query, make_pipeline(items, run_query, flaws))}
    expect = {"QA05": "intent", "QA08": "entity", "QA10": "template", "QA13": "query", "QA01": "hallucination",
              "QA02": "model_misread", "QA40": "clarification", "QA47": "refusal", "QA38": "refusal"}
    for qid, stage in expect.items():
        o = res[qid]
        check(f"{qid} ({flaws[qid]}) is blamed on stage '{stage}'", (not o["passed"]) and o["stage"] == stage, f"got {o['stage']!r}, passed={o['passed']}")
    others = [o for i, o in res.items() if i not in expect and not o["passed"]]
    check("no other item is blamed (no false alarms)", not others, str([(o['id'], o['stage']) for o in others[:3]]))
    print(f"\n{PASS} passed, {FAIL} failed")
    return FAIL


if __name__ == "__main__":
    from src.db import run_query
    sys.exit(1 if main(run_query) else 0)