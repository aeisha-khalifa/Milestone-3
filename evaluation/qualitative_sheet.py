"""Qualitative sheet (brief, section 6): fluency rubric for two raters + a causal-language flag, 40 items x every model.

  python evaluation/qualitative_sheet.py                       # print the items and write the CSV
  python evaluation/qualitative_sheet.py --style zero --tags baseline

The 40 items are fixed (no randomness) so the two raters always see the same questions:
  * 8 answerable intents x 4 questions (one question per distinct query template, in id order)
  * 4 out-of-scope questions (the model's reply when it is handed rows that cannot answer them)
  * 4 podium-prediction explanations (2 predicted podium, 2 predicted non-podium)
The answers are read from the saved evaluation calls (evaluation/results_llm/<tag>/calls.jsonl). With several --tags,
the first tag that holds a successful call for a model/item wins (default: the improved v2 run, then the v1 baseline).
The scores are filled in BY HAND in the CSV. `causal_hint` is only an automatic hint from a phrase list.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
import run_llm_eval as ev  # noqa: E402
from src import llm  # noqa: E402

RUBRIC = """FLUENCY (1-5), one score per answer, per rater:
  1  hard to read: broken grammar or garbled text
  2  awkward: understandable, but clumsy or confusing
  3  acceptable: clear, but stilted, repetitive or cluttered (markdown, odd symbols)
  4  fluent: reads naturally, small blemishes only
  5  excellent: natural, concise and well organised, like a good human answer
CAUSAL LANGUAGE (causal_flag, fill Y or N): Y if the answer presents a fact or a model feature as the CAUSE of a
result ('because', 'due to', 'led to', 'caused', 'thanks to', 'that is why ...'). 'The model relies on X' is N.
Score what the answer says, not whether the numbers are right (correctness is measured by the evaluation script)."""


def select_items() -> list[dict]:
    full = json.load(open(ev.FIX / "qa_context.json", encoding="utf-8"))
    results = json.load(open(ev.FIX / "qa_results.json", encoding="utf-8"))
    expl = json.load(open(ev.FIX / "explanation_cases.json", encoding="utf-8"))
    items = []
    seen = defaultdict(set)
    per_intent = defaultdict(list)
    for r in sorted(full, key=lambda x: x["id"]):
        if r["kind"] == "no_data" or not r["rows"]:
            continue
        if r["template"] in seen[r["intent"]] or len(per_intent[r["intent"]]) >= 4:
            continue
        seen[r["intent"]].add(r["template"])
        per_intent[r["intent"]].append(r)
    for intent in sorted(per_intent):
        for r in per_intent[intent]:
            items.append({"intent": intent, "id": r["id"], "task": "qa", "question": r["question"],
                          "context": json.dumps(r["rows"][:3], ensure_ascii=False, default=str)[:400]})
    for r in [x for x in results if x["kind"] == "out_of_scope"][:4]:
        items.append({"intent": "out_of_scope", "id": r["id"], "task": "refusal_probe", "question": r["question"],
                      "context": "(refusal probe: the model was handed unrelated rows from a different question and should say the context is insufficient; in the app these questions are refused before any model call)"})
    podium = [c for c in expl if c["predicted"] == "podium"][:2]
    non = [c for c in expl if c["predicted"] != "podium"][:2]
    for c in podium + non:
        items.append({"intent": "podium_prediction", "id": f"{c['race_id']}-{c['driver_id']}", "task": "explain",
                      "question": f"Explain the podium prediction for {c['driver']} at the {c['race']}",
                      "context": f"probability {c['probability']:.3f}, predicted {c['predicted']}, actual finish {c['actual_position']}"})
    return items


def pick(calls_by_tag: dict, tags: list[str], model: str, style: str, task: str, item_id: str):
    for tag in tags:
        rec = calls_by_tag.get(tag, {}).get((model, style, task, item_id))
        if rec and rec["status"] in ("success",):
            return tag, rec
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["improved", "baseline"], help="result folders, first match wins")
    ap.add_argument("--style", default="few", choices=["zero", "few"])
    ap.add_argument("--models", nargs="+", default=llm.MODELS)
    ap.add_argument("--out", default=str(ev.OUT / "qualitative_sheet.csv"))
    ap.add_argument("--quiet", action="store_true", help="write the CSV without printing every item")
    ap.add_argument("--force", action="store_true", help="overwrite a sheet that already contains hand-entered scores")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                             # noqa: BLE001
        pass

    calls = {t: ev.load_done(ev.OUT / t / "calls.jsonl") for t in args.tags}
    items = select_items()
    out_rows, missing = [], 0
    if not args.quiet:
        print(RUBRIC + "\n")
    for n, it in enumerate(items, 1):
        if not args.quiet:
            print(f"--- Item {n}/{len(items)} [{it['intent']}] {it['id']}: {it['question']}")
        for model in args.models:
            tag, rec = pick(calls, args.tags, model, args.style, it["task"], it["id"])
            answer = rec["answer"] if rec else "(no saved answer for this model: run the evaluation first)"
            missing += rec is None
            hint = ", ".join(ev.causal_phrases(answer)) if rec else ""
            version = (rec or {}).get("prompt_version") or ("v1" if tag == "baseline" else "")
            out_rows.append({"item_no": n, "intent": it["intent"], "item_id": it["id"], "question": it["question"],
                             "context": it["context"], "model": model, "style": args.style,
                             "source": f"{tag}/{version}" if tag else "", "answer": answer, "causal_hint": hint,
                             "fluency_rater1": "", "fluency_rater2": "", "causal_flag": "", "notes": ""})
            if not args.quiet:
                print(f"  [{model}] {answer}\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        old = list(csv.DictReader(open(out, encoding="utf-8-sig")))
        if any(r.get("fluency_rater1") or r.get("fluency_rater2") or r.get("causal_flag") for r in old):
            sys.exit(f"{out} already holds hand-entered scores; not overwriting. Use --out for a new file or --force.")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    (out.parent / "qualitative_rubric.txt").write_text(RUBRIC + "\n", encoding="utf-8")
    print(f"{len(items)} items x {len(args.models)} models = {len(out_rows)} rows -> {out}"
          + (f"  ({missing} rows have no saved answer yet)" if missing else ""))


if __name__ == "__main__":
    main()
