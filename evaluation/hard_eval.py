"""Hard test set (adversarial): questions that need more than copying one cell.

The main QA set is easy (look up one value, copy a top-N list), so every model scores ~100% and the set cannot tell
them apart. These 18 questions reuse the SAME retrieved rows (evaluation/fixtures/qa_context.json) but ask for
things the rows support without stating them: runner-up, differences, ratios, reversed order, and three questions
the rows cannot answer at all (the model must say so instead of guessing).

Gold answers are written by hand below (each is checked against the rows by the `--selftest` step). An answer is
CORRECT if every required fact group is present (any one alternative per group) and no forbidden pattern appears;
for the unanswerable items it is correct only if the model says the context is insufficient.

  python evaluation/hard_eval.py --selftest            # free: checks the gold arithmetic and the scoring rules
  python evaluation/hard_eval.py --run --tag hard      # ~108 API calls (3 models x 2 styles x 18)
  python evaluation/hard_eval.py --report-only --tag hard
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
sys.path.insert(0, str(ROOT / "evaluation"))
import run_llm_eval as ev  # noqa: E402
from src import llm  # noqa: E402


def N(x) -> str:
    """Regex for the number x as a standalone number (not part of a longer number)."""
    return r"(?<![\d.,])" + re.escape(str(x)) + r"(?:\.0+)?(?![\d]|[.,]\d)"     # 718 also matches 718.0


# id, source QA item, question, kind, required groups (regexes, any one per group), forbidden regexes, a good answer
CASES = [
    ("H01", "QA08", "Who scored the second-most points for Red Bull between 2015 and 2020, and how many?", "answer",
     [["ricciardo"], [N(718)]], [r"verstappen[^.\d]{0,40}" + N(718)],
     "Daniel Ricciardo scored the second-most, with 718 points."),
    ("H02", "QA11", "By how many points did Sebastian Vettel finish ahead of Fernando Alonso in 2010?", "answer",
     [[N(4), r"\bfour\b"]], [], "Vettel finished 4 points ahead (256 against 252)."),
    ("H03", "QA12", "How many more career podiums does Alain Prost have than Ayrton Senna?", "answer",
     [[N(26), r"twenty-six"]], [], "Prost has 26 more podiums (106 against 80)."),
    ("H04", "QA25", "How many points separated the top two drivers in 1999?", "answer",
     [[N(2), r"\btwo points"]], [], "Hakkinen led Irvine by 2 points (76 to 74)."),
    ("H05", "QA07", "In which of these seasons did Williams win the most races, and how many wins was that?", "answer",
     [["1996"], [N(12), r"twelve"]], [], "1996, with 12 wins."),
    ("H06", "QA04", "Which circuit has Lewis Hamilton won at the sixth most often since 2015?", "insufficient",
     [], [], "The context lists only the top five circuits, so it cannot say which is sixth."),
    ("H07", "QA08", "How many points did Sebastian Vettel score for Red Bull between 2015 and 2020?", "insufficient",
     [], [], "Vettel is not in the context, so it does not say."),
    ("H08", "QA09", "How many times did Fernando Alonso finish ahead of Lewis Hamilton?", "answer",
     [[N(107)]], [r"alonso[^.\d]{0,30}ahead of[^.\d]{0,20}hamilton[^.\d]{0,15}" + N(209)], "Alonso finished ahead of Hamilton 107 times."),
    ("H09", "QA19", "What percentage of front-row starters at Monza finished on the podium?", "answer",
     [[r"50\.3", r"0\.503", r"(?<![\d.])50(?:\.0)?\s?(?:%|percent|per cent)"]], [], "About 50.3% (76 of 151)."),
    ("H10", "QA14", "How many years passed between the first and the last Grand Prix at Spa-Francorchamps?", "answer",
     [[N(74), r"seventy-four"]], [], "74 years (1950 to 2024)."),
    ("H11", "QA17", "How many more places did Carlos Sainz gain than Antonio Giovinazzi at the 2019 Brazilian Grand Prix?",
     "answer", [[N(10), r"\bten\b"]], [], "Sainz gained 10 more places (17 against 7)."),
    ("H12", "QA21", "By how many milliseconds was the fastest pit stop at the 2022 Monaco Grand Prix quicker than Lewis Hamilton's?",
     "answer", [[N(98), r"0\.098"]], [], "98 milliseconds (24409 against 24507)."),
    ("H13", "QA32", "How many drivers retired because of a collision at the 2018 Azerbaijan Grand Prix, and who were they?",
     "answer", [["ricciardo"], ["verstappen"], ["ocon"], ["sirotkin"], [N(4), r"\bfour\b"]], [],
     "Four drivers: Daniel Ricciardo, Max Verstappen, Esteban Ocon and Sergey Sirotkin."),
    ("H14", "QA31", "How many more times did collisions end races than brake failures in 2016?", "answer",
     [[N(7), r"\bseven\b"]], [], "Collisions ended races 7 more times (15 against 8)."),
    ("H15", "QA28", "For how many seasons did Jenson Button drive for McLaren?", "answer",
     [[N(8), r"\beight\b"]], [], "Eight seasons, 2010 to 2017."),
    ("H16", "QA24", "How much quicker was the fastest pit stop of the 2019 season than the fifth fastest?", "answer",
     [[r"3\.993", N(3993)]], [], "3.993 seconds (15.069 against 19.062)."),
    ("H17", "QA02", "How many races did Fernando Alonso win in 2012?", "insufficient",
     [], [], "The context only has career totals, so it does not say."),
    ("H18", "QA01", "What fraction of his 2021 starts did Max Verstappen win?", "answer",
     [[r"45\.[45]", r"10\s*(?:of|out of|/)\s*(?:his\s*)?22", r"0\.45", r"5/11"]], [], "He won 10 of his 22 starts, about 45.5%."),
]


def load_items() -> list[dict]:
    src = {c["id"]: c for c in ev.load_cases()["qa"]}
    items = []
    for cid, qid, question, kind, groups, wrong, good in CASES:
        s = src[qid]
        items.append({"id": cid, "source": qid, "question": question, "kind": kind, "groups": groups, "wrong": wrong,
                      "good": good, "intent": s["intent"], "entities": s["entities"], "template": s["template"],
                      "description": s["description"], "scope": s["scope"], "rows": s["rows"]})
    return items


def score(item: dict, answer: str) -> dict:
    text = ev.clean(answer).lower()
    if item["kind"] == "insufficient":
        ok = bool(ev._INSUFFICIENT.search(ev.clean(answer)))
        return {"correct": ok, "missing": [] if ok else ["did not say the context is insufficient"], "forbidden": [],
                "invented_names": []}
    missing = [g[0] for g in item["groups"] if not any(re.search(p, text) for p in g)]
    forbidden = [w for w in item["wrong"] if re.search(w, text)]
    allowed = ev.vocab(item["rows"], item["question"], item["entities"], item["scope"], item["description"], item["template"])
    return {"correct": not missing and not forbidden, "missing": missing, "forbidden": forbidden,
            "invented_names": ev.unsupported_names(answer, allowed)}


def selftest() -> None:
    items = load_items()
    bad = 0
    for it in items:
        s = score(it, it["good"])
        if not s["correct"]:
            bad += 1
            print("GOOD ANSWER REJECTED", it["id"], s)
    # a wrong answer and an empty guess must fail
    for it in items:
        if it["kind"] == "answer" and score(it, "The answer is 999 and nobody.")["correct"]:
            bad += 1
            print("WRONG ANSWER ACCEPTED", it["id"])
        if it["kind"] == "insufficient" and score(it, "It was Brands Hatch with 3 wins.")["correct"]:
            bad += 1
            print("GUESS ACCEPTED", it["id"])
    print(f"selftest: {len(items)} items, {bad} problems")
    # the gold numbers must follow from the rows (arithmetic check)
    r = {i["id"]: i["rows"] for i in items}
    checks = {"H02": r["H02"][0]["points"] - r["H02"][1]["points"] == 4,
              "H03": r["H03"][0]["podiums"] - r["H03"][1]["podiums"] == 26,
              "H04": r["H04"][0]["points"] - r["H04"][1]["points"] == 2,
              "H10": r["H10"][0]["last_year"] - r["H10"][0]["first_year"] == 74,
              "H11": r["H11"][0]["places_gained"] - r["H11"][1]["places_gained"] == 10,
              "H12": r["H12"][1]["milliseconds"] - r["H12"][0]["milliseconds"] == 98,
              "H14": r["H14"][0]["times"] - r["H14"][2]["times"] == 7,
              "H15": r["H15"][6]["last_season"] - r["H15"][6]["first_season"] + 1 == 8,
              "H16": abs((r["H16"][4]["milliseconds"] - r["H16"][0]["milliseconds"]) / 1000 - 3.993) < 1e-9,
              "H18": abs(r["H18"][0]["wins"] / r["H18"][0]["races_started"] - 0.4545) < 1e-3 if "wins" in r["H18"][0] else False,
              "H09": abs(r["H09"][0]["conversion_rate"] - 0.5033) < 1e-9}
    print("arithmetic checks:", {k: v for k, v in checks.items()}, "ALL OK" if all(checks.values()) else "PROBLEM")


_OLD_RULE = "Do not round, convert, recompute or add."
_ARITH_RULE = ("Do not round or convert. If the question asks for a difference, a count or a fraction, compute it from "
               "the numbers in the results and show the numbers you used (for example 'X (76.0) minus Y (74.0) is 2.0').")


def apply_variant(name: str) -> None:
    """Experiment only: change ONE rule of the v2 task text for this run (src/llm.py on disk is not modified)."""
    if name == "arith":
        assert _OLD_RULE in llm.TASK_V2
        llm.TASK_V2 = llm.TASK_V2.replace(_OLD_RULE, _ARITH_RULE)


def run(args) -> list[dict]:
    apply_variant(args.variant)
    items = load_items()
    outdir = ev.OUT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "calls.jsonl"
    done = ev.load_done(path)
    records, exhausted = [], set()
    jobs = [(m, s, it) for m in args.models for s in args.styles for it in items]
    with open(path, "a", encoding="utf-8") as fh:
        for n, (model, style, it) in enumerate(jobs, 1):
            key = (model, style, "hard", it["id"])
            if key in done and done[key]["status"] != "error":
                records.append(done[key])
                continue
            if model in exhausted:
                continue
            ctx = {"template": it["template"], "description": it["description"], "scope": it["scope"], "rows": it["rows"]}
            res = llm.generate_answer(it["question"], it["intent"], it["entities"], ctx, model, style, "v2")
            if res["status"] == "error" and "tokens per day" in (res.get("error_detail") or "").lower():
                exhausted.add(model)
                print(f"*** DAILY QUOTA USED UP for {model}; its remaining calls are skipped (rerun to resume).", flush=True)
                continue
            rec = {"model": model, "style": style, "task": "hard", "id": it["id"], "question": it["question"],
                   "answer": res["answer"], "status": res["status"], "error": res["error"], "latency": res["latency"],
                   "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"], "prompt": res["prompt"],
                   "error_detail": res.get("error_detail"), "prompt_version": "v2" + ("" if args.variant == "none" else "-" + args.variant)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)
            print(f"[{n}/{len(jobs)}] {model} {style} {it['id']} -> {res['status']} {res['latency']}", flush=True)
            time.sleep(args.pause)
    return records


def report(tag: str, records: list[dict]) -> None:
    items = {i["id"]: i for i in load_items()}
    rows, groups = [], defaultdict(list)
    for r in records:
        if r["status"] != "success":
            continue
        it = items[r["id"]]
        s = score(it, r["answer"])
        rows.append({"model": r["model"], "style": r["style"], "id": r["id"], "kind": it["kind"],
                     "question": it["question"], "answer": r["answer"], "correct": s["correct"],
                     "missing": "; ".join(s["missing"]), "forbidden": "; ".join(s["forbidden"]),
                     "invented_names": "; ".join(s["invented_names"])})
        groups[(r["model"], r["style"])].append(rows[-1])
    out = ev.OUT / tag
    with open(out / "per_item.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Hard test set (18 items: 15 need reading + arithmetic, 3 are unanswerable)", "",
             "| Model | Style | Correct % (all) | Correct % (arithmetic/reading, 15) | Says 'insufficient' % (3) | Answers with invented names |",
             "|---|---|---|---|---|---|"]
    for (m, s), g in sorted(groups.items()):
        a = [x for x in g if x["kind"] == "answer"]
        u = [x for x in g if x["kind"] == "insufficient"]
        pc = lambda xs: f"{100 * sum(x['correct'] for x in xs) / len(xs):.1f}" if xs else "-"
        lines.append(f"| {m} | {s} | {pc(g)} | {pc(a)} | {pc(u)} | {sum(1 for x in g if x['invented_names'])} |")
    per_item = defaultdict(list)
    for x in rows:
        per_item[x["id"]].append(x["correct"])
    lines += ["", "Items most often missed (correct in N of 6 model/style cells):", ""]
    for i, v in sorted(per_item.items(), key=lambda kv: sum(kv[1])):
        lines.append(f"- {i}: {sum(v)}/{len(v)}  {items[i]['question']}")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--tag", default="hard")
    ap.add_argument("--models", nargs="+", default=llm.MODELS)
    ap.add_argument("--styles", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    ap.add_argument("--pause", type=float, default=0.4)
    ap.add_argument("--variant", default="none", choices=["none", "arith"], help="experimental prompt change")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                             # noqa: BLE001
        pass
    if args.selftest:
        selftest()
        return
    records = run(args) if args.run else list(ev.load_done(ev.OUT / args.tag / "calls.jsonl").values())
    report(args.tag, records)


if __name__ == "__main__":
    main()
