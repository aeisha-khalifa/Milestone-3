"""Tests for the test-set tooling itself:  python -m evaluation.test_qa_tools   (no database needed)

A test set is only worth something if its own checks can fail. This runs the answer checker on made-up answers
(clearly synthetic, NOT language-model output) and checks the cache semantics from the brief.
"""
import sys

from evaluation.error_analysis import check_answer
from evaluation.run_qa import load_items, merge_cache, validate_items

PASS = FAIL = 0


def check(label, ok):
    global PASS, FAIL
    PASS += bool(ok)
    FAIL += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


RESULT = {"rows": [{"driver": "Lewis Hamilton", "circuit": "Silverstone Circuit", "wins": 6, "podiums": 9,
                    "avg_finish": 3.46, "races_started": 13}],
          "params": {"driver_id": 1, "circuit_id": 9, "year_to": 2019, "year_from": None}, "has_data": True,
          "scope": "Grand Prix results only (1950-2024). A 'before' cut-off leaves out that year."}
Q = "How many wins did Lewis Hamilton have at Silverstone before 2020?"
EMPTY = {"rows": [], "params": {"year": 2030}, "has_data": False, "scope": ""}


def main():
    print("== the entity cache semantics from the brief")
    c = {"driver_id": 844, "year": 2022}
    check("'And in 2020?' keeps the driver, replaces the season", merge_cache(c, {"year": 2020}) == {"driver_id": 844, "year": 2020})
    check("'What about Norris?' keeps the season, replaces the driver", merge_cache(c, {"driver_id": 846}) == {"driver_id": 846, "year": 2022})
    check("'2021?' reuses the cached driver", merge_cache(c, {"year": 2021})["driver_id"] == 844)
    check("a message that names nothing changes nothing", merge_cache(c, {}) == c)

    print("\n== answer checker on synthetic answers")
    good = "Lewis Hamilton won 6 races at Silverstone Circuit before 2020, with 9 podiums from 13 starts (average finish 3.46)."
    v = check_answer(good, RESULT, Q)
    check(f"a faithful answer is ok (recall {v['recall']})", v["verdict"] == "ok" and v["recall"] == 1.0)
    check("number words are accepted ('six')", check_answer("Lewis Hamilton won six races at Silverstone Circuit.", RESULT, Q)["verdict"] == "ok")
    v = check_answer("Lewis Hamilton won 7 races at Silverstone Circuit before 2020.", RESULT, Q)
    check(f"an invented number is a hallucination (extra {v['extra_numbers']})", v["verdict"] == "hallucination" and v["extra_numbers"] == [7.0])
    v = check_answer("Lewis Hamilton won 6 races at Silverstone Circuit, a total of 15 podiums and wins combined.", RESULT, Q)
    check("a number the model computed itself (6 + 9 = 15) is flagged", v["verdict"] == "hallucination" and 15.0 in v["extra_numbers"])
    v = check_answer("Lewis Hamilton won 6 races at Silverstone Circuit; Nico Rosberg was second most successful.", RESULT, Q)
    check(f"an invented name is a hallucination (extra {v['extra_names']})", v["verdict"] == "hallucination" and "Nico Rosberg" in v["extra_names"])
    v = check_answer("Silverstone is a famous circuit in England.", RESULT, Q)
    check("an answer that drops the values is a misread, not ok", v["verdict"] == "model_misread")
    check("scope numbers may be quoted (1950-2024)", check_answer(good + " Figures cover 1950-2024.", RESULT, Q)["verdict"] == "ok")
    pct = {"rows": [{"constructor": "Williams", "entries": 308, "classified": 243, "reliability": 0.789}], "params": {}, "has_data": True, "scope": ""}
    check("a fraction shown as a percentage is accepted (0.789 -> 78.9 %)", check_answer("Williams finished 243 of 308 entries, 78.9% reliable.", pct, "How reliable was Williams?")["verdict"] == "ok")
    check("empty result: 'no data' is the correct answer", check_answer("The knowledge graph has no data for that question.", EMPTY, "Who won the 2030 Monaco Grand Prix?")["verdict"] == "ok")
    v = check_answer("Max Verstappen won the 2030 Monaco Grand Prix after starting from 1.", EMPTY, "Who won the 2030 Monaco Grand Prix?")
    check("empty result: an invented winner is flagged", v["verdict"] == "hallucination")
    check("empty result: an answer that ignores the emptiness is a misread", check_answer("Monaco is a lovely place.", EMPTY, "Who won the 2030 Monaco Grand Prix?")["verdict"] == "model_misread")
    swapped = check_answer("Lewis Hamilton won 9 races at Silverstone Circuit, with 6 podiums from 13 starts (average finish 3.46).", RESULT, Q)
    print(f"      (known limit: swapped values {'are' if swapped['verdict'] != 'ok' else 'are NOT'} detected: verdict {swapped['verdict']})")

    print("\n== the test set itself")
    items = load_items()
    problems = validate_items(items)
    check(f"{len(items)} items, all static checks pass ({len(problems)} problems)", not problems)
    check("at least 30 items", len(items) >= 30)
    kinds = {i["kind"] for i in items}
    check("covers ambiguous names, follow-ups, out-of-scope questions and empty results",
          {"clarify_ambiguous", "follow_up", "out_of_scope", "no_data"} <= kinds)
    check("every template has a test item", {i.get("template") for i in items} >= {t for t in __import__("src.templates", fromlist=["x"]).TEMPLATES})
    check("no gold numbers are stored in the test set (gold is computed at run time)",
          not any(k in i for i in items for k in ("gold", "gold_rows", "expected_rows", "answer_text")))
    print(f"\n{PASS} passed, {FAIL} failed")
    return FAIL


if __name__ == "__main__":
    sys.exit(1 if main() else 0)