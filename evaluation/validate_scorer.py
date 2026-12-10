"""Does the scorer notice errors? Injects known errors into real answers and counts how many it catches (free, no API).

  python evaluation/validate_scorer.py      # writes evaluation/results_llm/scorer_validation.md

Tests, on every successful QA answer of the baseline and improved runs (456 answers):
  clean      the unmodified answers: how many are flagged (each flag is then read by hand: real error or false alarm)
  number     one number in the answer is changed to a value that is nowhere in the context
  name       one capitalised name is replaced by an invented one
  swap       the numbers of two entities are exchanged (attribution error)
  word       a number word ('five') is replaced by another ('twelve')
  lowercase  a false claim written in lowercase words only (a known blind spot: expected to be missed)
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
import run_llm_eval as h  # noqa: E402


def flagged(item, answer) -> bool:
    s = h.score_qa(item, answer)
    return (not s["faithful"]) or bool(s["attribution_errors"]) or s["correct"] is False


def main():
    random.seed(7)
    cases = {c["id"]: c for c in h.load_cases()["qa"]}
    recs = [json.loads(line) for t in ("baseline", "improved")
            for line in open(h.OUT / t / "calls.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r["task"] == "qa" and r["status"] == "success"]
    out = {k: [0, 0] for k in ("clean", "number", "name", "swap", "word", "lowercase")}   # [caught/flagged, tried]
    clean_flags = []
    words = {"two": "seven", "three": "nine", "four": "eleven", "five": "twelve", "six": "thirty"}
    for r in recs:
        it, a = cases[r["id"]], r["answer"]
        out["clean"][1] += 1
        if flagged(it, a):
            out["clean"][0] += 1
            clean_flags.append(f"{r['model']} {r['style']} {r['id']}")
        nums = [m for m in re.finditer(r"(?<![\d.,])\d+(?![\d.,])", a)]
        if nums:                                                       # change one number to an unused value
            m = random.choice(nums)
            b = a[:m.start()] + "9173" + a[m.end():]
            out["number"][1] += 1
            out["number"][0] += flagged(it, b)
        caps = re.findall(r"\b[A-Z][a-z]{3,}\b", a)
        known = [c for c in caps if c in json.dumps(it["rows"], ensure_ascii=False)]
        if known:
            b = a.replace(known[0], "Zanderfeld", 1)
            out["name"][1] += 1
            out["name"][0] += flagged(it, b)
        pairs = h.gold_pairs(it["question"], it["rows"])
        if len(pairs) >= 2 and pairs[0][1] and pairs[1][1]:
            x, y = pairs[0][1][0], pairs[1][1][0]
            px = r"(?<![\d.,])" + re.escape(f"{x:g}") + r"(?![\d])"
            py = r"(?<![\d.,])" + re.escape(f"{y:g}") + r"(?![\d])"
            if x != y and re.search(px, a) and re.search(py, a):
                b = re.sub(py, "@@", re.sub(px, "#@", a)).replace("@@", f"{x:g}").replace("#@", f"{y:g}")
                out["swap"][1] += 1
                out["swap"][0] += flagged(it, b)
        m = re.search(r"\b(two|three|four|five|six)\b", a)
        if m:
            b = a[:m.start()] + words[m.group(1)] + a[m.end():]
            out["word"][1] += 1
            out["word"][0] += (not h.score_qa(it, b)["faithful"])
        out["lowercase"][1] += 1                                       # appended claim with no digits and no capitals
        out["lowercase"][0] += flagged(it, a + " the team also set a record for the fastest lap in history.")
    lines = ["# Scorer validation (injected errors)", "",
             f"Run on {len(recs)} real answers (baseline + improved, 3 models x 2 styles). Free, no API calls; reproduce with "
             "`python evaluation/validate_scorer.py`.", "",
             "| Test | What was done | Caught | Rate |", "|---|---|---|---|"]
    desc = {"clean": "unmodified answers (these should NOT be flagged)", "number": "one number replaced by an unused value",
            "name": "one known name replaced by an invented name", "swap": "two entities' numbers exchanged",
            "word": "a number word replaced by another", "lowercase": "false claim in lowercase words only"}
    for k, (c, n) in out.items():
        label = f"{c} flagged of {n}" if k == "clean" else f"{c} of {n}"
        rate = f"{100 * c / n:.1f}%" if n else "-"
        lines.append(f"| {k} | {desc[k]} | {label} | {rate} |")
    lines += ["", "Clean answers that were flagged (each was read by hand):", ""] + [f"- {x}" for x in clean_flags]
    lines += ["", "Hand verdict on those flags (all four are real model errors, none is a scorer false alarm): QA03 and QA13 "
              "(gpt-oss-120b, few-shot, baseline v1 prompt) answered 'The context does not contain a question to answer'; "
              "QA04 (gpt-oss-120b, zero-shot) invented the year 1979 in the baseline run and wrote the garbled name "
              "'Hungarowski<zero-width>ng' in the improved run.",
              "", "Reading: the scorer finds changed or invented numbers and names and most swapped numbers. It cannot see a "
              "false claim that contains no digit and no capitalised word (lowercase test), nor wrong reasoning. A 100% "
              "score therefore means 'no unsupported digit / name / number word / swap detected', not 'no error'. "
              "The scorer was tuned after seeing the answers; the hand check (hand_check.md) is the independent test.", ""]
    p = h.OUT / "scorer_validation.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                             # noqa: BLE001
        pass
    main()
