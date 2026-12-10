"""Question-answering test set (brief, section 6):  python -m evaluation.run_qa

55 items (kinds: answer, follow_up, clarify_ambiguous, clarify_missing, out_of_scope, no_data, predict).

GOLD FACTS ARE NOT STORED. For every answerable item the gold rows are produced by running the correct template
(item["template"] with the gold entities) when the test runs. Each gold is then cross-checked against the independent
CSV computation in evaluation/reference.py, so a wrong template cannot silently become "the truth".

Two modes
  oracle (default)  the gold intent and entities are handed to the retrieval layer. This measures the stages that
                    belong to the retrieval layer (template choice, query, empty result, clarification, pre-fill).
                    Intent and entity extraction are NOT measured: the report says so.
  --pipeline m:fn   plug in the whole system. fn(message, cache) must return a dict with
                      intent, entities (after the cache merge), cache (updated), and one of
                        result        the dict from src.retrieval.retrieve / run_template
                        clarification {"type": "missing"|"ambiguous", "options": [...]}
                        out_of_scope  True
                      and optionally  template, answer (the language model's text).
                    Every stage is then compared with the item's gold: intent, entity, template, query,
                    clarification, refusal, model misread, hallucination.

    python -m evaluation.run_qa --validate-only          # static checks of the test set, no database
    python -m evaluation.run_qa                          # oracle mode, needs Neo4j
    python -m evaluation.run_qa --pipeline app_adapter:answer_turn
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.retrieval import MissingParameter, NO_DATA_MESSAGE, NoTemplate, normalise_entities, run_template, select_template
from src.templates import INTENTS, TEMPLATES

QA_PATH = Path("evaluation/qa_test_set.json")
KINDS = ("answer", "follow_up", "clarify_ambiguous", "clarify_missing", "out_of_scope", "no_data", "predict")


def load_items(path=QA_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def merge_cache(cache: dict, new_slots: dict) -> dict:
    """Reference semantics of the entity cache (brief, section 1.b): a follow-up keeps everything it does not
    name and replaces only the slot it names. 'And in 2020?' keeps the driver; 'What about Norris?' keeps the
    season. (The session cache itself belongs to Member 4; this is the specification the test items follow.)"""
    merged = dict(cache)
    merged.update({k: v for k, v in new_slots.items() if v is not None})
    return merged


def _plain(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


# ======================================================================================
# Static checks of the test set (no database)
# ======================================================================================
def validate_items(items: list[dict], csv_dir="data") -> list[str]:
    problems = []
    drv = pd.read_csv(f"{csv_dir}/drivers.csv", na_values=["\\N"]).set_index("driverId")
    con = pd.read_csv(f"{csv_dir}/constructors.csv").set_index("constructorId")
    cir = pd.read_csv(f"{csv_dir}/circuits.csv").set_index("circuitId")
    ids = [i["id"] for i in items]
    if len(items) < 30:
        problems.append(f"only {len(items)} items (need at least 30)")
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    for kind in KINDS:
        if kind not in {i["kind"] for i in items}:
            problems.append(f"no item of kind {kind}")
    covered = {i["template"] for i in items if i.get("template")}
    for name in TEMPLATES:
        if name not in covered:
            problems.append(f"template {name} has no test item")
    for it in items:
        q, e, i = it["question"], it["entities"], it["id"]
        if it["intent"] not in INTENTS:
            problems.append(f"{i}: unknown intent {it['intent']}")
        if it.get("template") and it["template"] not in TEMPLATES:
            problems.append(f"{i}: unknown template {it['template']}")
        text = _plain(q)
        fresh = it["kind"] != "follow_up"                      # a follow-up names only its new slot
        if fresh:
            for key in ("driver_id", "driver_id_2"):
                if key in e:
                    if e[key] not in drv.index:
                        problems.append(f"{i}: {key} {e[key]} does not exist")
                    elif _plain(drv.loc[e[key], "surname"]) not in text:
                        problems.append(f"{i}: question does not mention {drv.loc[e[key], 'surname']}")
            if "constructor_id" in e:
                name = _plain(con.loc[e["constructor_id"], "name"]) if e["constructor_id"] in con.index else None
                if name is None or name not in text:
                    problems.append(f"{i}: question does not mention constructor {name}")
            if "circuit_id" in e:
                row = cir.loc[e["circuit_id"]] if e["circuit_id"] in cir.index else None
                words = set() if row is None else {_plain(row["circuitRef"]).replace("_", " ")} | {w for w in _plain(row["name"] + " " + row["location"]).replace("-", " ").split() if len(w) > 4}
                if not any(w in text for w in words):
                    problems.append(f"{i}: question does not mention circuit {e['circuit_id']}")
            if "gp_name" in e and _plain(e["gp_name"]).replace(" grand prix", "") not in text:
                problems.append(f"{i}: question does not mention {e['gp_name']}")
            for key in ("year", "year_from", "year_to"):
                if key in e and str(e[key]) not in q:
                    problems.append(f"{i}: question does not mention {key}={e[key]}")
        if it["kind"] == "follow_up":
            merged = merge_cache(it["cache_before"], it["new_slots"])
            want = {k: v for k, v in merged.items() if k != "intent"}
            if want != e:
                problems.append(f"{i}: follow-up gold {e} != cache merge {want}")
            if merged.get("intent") != it["intent"]:
                problems.append(f"{i}: a follow-up must keep the cached intent")
        if it["kind"] in ("answer", "follow_up", "no_data"):
            try:
                got = select_template(it["intent"], q, e)
                if got != it["template"]:
                    problems.append(f"{i}: routes to {got}, expected {it['template']}")
            except Exception as exc:
                problems.append(f"{i}: selection raised {type(exc).__name__}: {exc}")
        if it["kind"] == "clarify_missing":
            try:
                select_template(it["intent"], q, e)
                problems.append(f"{i}: expected MissingParameter")
            except MissingParameter as exc:
                if exc.missing != it["expect_missing"]:
                    problems.append(f"{i}: asks for {exc.missing}, expected {it['expect_missing']}")
        if it["kind"] == "out_of_scope":
            try:
                select_template("out_of_scope", q, {})
                problems.append(f"{i}: out_of_scope must have no template")
            except NoTemplate:
                pass
    return problems


# ======================================================================================
# Evaluation
# ======================================================================================
def _gold_rows(it, run_query):
    return run_template(it["template"], it["entities"], run_query=run_query)


def _rows_equal(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _outcome(it, passed, stage="", detail="", **extra):
    return {"id": it["id"], "kind": it["kind"], "question": it["question"], "passed": passed,
            "stage": "" if passed else stage, "detail": "" if passed else detail, **extra}


def evaluate(items, run_query=None, pipeline=None, csv_dir="data") -> list[dict]:
    from evaluation.reference import REFERENCE, Tables
    from src import catalog
    from src import predictor as P
    tables = Tables(csv_dir)
    out = []
    for it in items:
        k, e = it["kind"], it["entities"]
        obs = None
        if pipeline:
            cache = it.get("cache_before", {})
            obs = pipeline(it["question"], dict(cache))
            if obs.get("intent") != it["intent"]:
                out.append(_outcome(it, False, "intent", f"got {obs.get('intent')}, wanted {it['intent']}"))
                continue
        # ---------------- answerable items: gold = the correct template, run now --------------------------
        if k in ("answer", "follow_up", "no_data"):
            gold = _gold_rows(it, run_query)
            want = REFERENCE[it["template"]](tables, normalise_entities(TEMPLATES[it["template"]], e))
            from evaluation.verify_templates import rows_equal
            bad = rows_equal(gold["rows"], want)
            if bad:
                out.append(_outcome(it, False, "gold", f"gold differs from the CSV computation: {bad}"))
                continue
            if k == "no_data" and gold["has_data"]:
                out.append(_outcome(it, False, "gold", "item expects no data but the graph has data"))
                continue
            if k != "no_data" and not gold["has_data"]:
                out.append(_outcome(it, False, "gold", "gold query returned no rows"))
                continue
            if obs is not None:
                got = {kk: v for kk, v in obs["entities"].items() if v is not None and kk != "intent"}
                if got != e:                       # a missing, wrong OR spurious entity is an extraction error
                    out.append(_outcome(it, False, "entity", f"got {got}, wanted {e}"))
                    continue
                result = obs.get("result")
            else:
                try:
                    chosen = select_template(it["intent"], it["question"], e)
                except MissingParameter as exc:
                    out.append(_outcome(it, False, "entity", f"asked for {exc.entity_types} though the entities were given"))
                    continue
                result = run_template(chosen, e, run_query=run_query)
            if result is None or result["template"] != it["template"]:
                out.append(_outcome(it, False, "template", f"chose {result and result['template']}, wanted {it['template']}"))
                continue
            if not _rows_equal(result["rows"], gold["rows"]) or result["has_data"] != gold["has_data"]:
                out.append(_outcome(it, False, "query", "rows differ from the gold rows"))
                continue
            if k == "no_data" and (result["message"] != NO_DATA_MESSAGE or result["graph"] is not None):
                out.append(_outcome(it, False, "query", "empty result must carry the no-data message and no graph"))
                continue
            if obs is not None and obs.get("answer"):
                from evaluation.error_analysis import check_answer
                v = check_answer(obs["answer"], result, it["question"])
                if v["verdict"] != "ok":
                    out.append(_outcome(it, False, v["verdict"], json.dumps({x: v[x] for x in ("missing_values", "extra_numbers", "extra_names")})))
                    continue
            out.append(_outcome(it, True, rows=gold["rows"][:2], template=it["template"]))
        # ---------------- ambiguity: the app must ask which one ------------------------------------------------
        elif k == "clarify_ambiguous":
            amb = it["ambiguous"]
            if amb["type"] == "driver":
                options = catalog.drivers_by_surname(amb["surname"], run_query)
            else:
                options = catalog.find_races(amb["year"], None, amb["circuit_id"], run_query)
            if len(options) < 2:
                out.append(_outcome(it, False, "gold", "the name/race is not ambiguous in the data"))
            elif obs is not None and (not obs.get("clarification") or obs["clarification"].get("type") != "ambiguous"):
                out.append(_outcome(it, False, "clarification", "the system guessed instead of asking"))
            else:
                out.append(_outcome(it, True, options=len(options)))
        elif k == "clarify_missing":
            if obs is not None:
                ok = obs.get("clarification") and obs["clarification"].get("type") == "missing"
                out.append(_outcome(it, bool(ok), "clarification", "the system guessed instead of asking"))
            else:
                try:
                    select_template(it["intent"], it["question"], e)
                    out.append(_outcome(it, False, "clarification", "no question was asked"))
                except MissingParameter as exc:
                    out.append(_outcome(it, exc.missing == it["expect_missing"], "clarification", f"asked for {exc.missing}"))
        # ---------------- refusal: no retrieval, no trace --------------------------------------------------------
        elif k == "out_of_scope":
            if obs is not None:
                ok = obs.get("out_of_scope") and not obs.get("result")
                ok = ok and (not it.get("cache_unchanged") or obs.get("cache") == it["cache_before"])
                out.append(_outcome(it, bool(ok), "refusal", "answered, showed a trace, or cleared the cache"))
            else:
                try:
                    select_template(it["intent"], it["question"], {})
                    out.append(_outcome(it, False, "refusal", "an out_of_scope intent must have no template"))
                except NoTemplate:
                    out.append(_outcome(it, True, oracle_only=True))
        # ---------------- podium prediction: routed to the prediction view, form pre-filled ---------------------------
        elif k == "predict":
            pf = P.prefill(e, run_query)
            ok = bool(pf["race"] or e.get("circuit_id")) and pf["fields"]["circuitId"]["source"] != "default"
            if "grid" in e:
                ok = ok and pf["fields"]["grid_pos"] == {"value": e["grid"], "source": "user"}
            out.append(_outcome(it, ok, "prediction", f"pre-fill failed: {pf['notes']}", driver=e.get("driver_id")))
    return out


def report(outcomes, pipeline_mode: bool) -> None:
    by_kind = defaultdict(lambda: [0, 0])
    for o in outcomes:
        by_kind[o["kind"]][0] += o["passed"]
        by_kind[o["kind"]][1] += 1
    total = sum(o["passed"] for o in outcomes)
    print(f"\n{total}/{len(outcomes)} items passed ({'full pipeline' if pipeline_mode else 'oracle mode: gold intent and entities'})")
    for kind, (p, n) in by_kind.items():
        print(f"  {kind:18s} {p}/{n}")
    fails = [o for o in outcomes if not o["passed"]]
    for stage, group in sorted(Counter(o["stage"] for o in fails).items()):
        print(f"\nFAILED at stage '{stage}': {group}")
        for o in [x for x in fails if x["stage"] == stage][:5]:
            print(f"  {o['id']} {o['question']!r}: {o['detail']}")
    if not pipeline_mode:
        print("\nNot measured in oracle mode: intent classification, entity extraction, the language model.")
        print("Plug the whole system in with --pipeline to measure them.")


def main(argv=None, run_query=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--pipeline", help="module:function, see the module docstring")
    ap.add_argument("--csv-dir", default="data")
    ap.add_argument("--out", default="evaluation/qa_results.json")
    args = ap.parse_args(argv)
    items = load_items()
    problems = validate_items(items, args.csv_dir)
    for p in problems:
        print("INVALID", p)
    print(f"test set: {len(items)} items, {'valid' if not problems else str(len(problems)) + ' problem(s)'}")
    if problems or args.validate_only:
        return 1 if problems else 0
    if run_query is None:
        from src.db import run_query
    pipeline = None
    if args.pipeline:
        mod, fn = args.pipeline.split(":")
        pipeline = getattr(importlib.import_module(mod), fn)
    outcomes = evaluate(items, run_query, pipeline, args.csv_dir)
    Path(args.out).write_text(json.dumps(outcomes, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    report(outcomes, pipeline is not None)
    return 0 if all(o["passed"] for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())