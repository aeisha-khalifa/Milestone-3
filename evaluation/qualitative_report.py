"""Summarise the hand-scored qualitative sheet (brief, section 6): fluency per model, causal-language share, rater agreement.

  python evaluation/qualitative_report.py                       # reads evaluation/results_llm/qualitative_sheet.csv
  python evaluation/qualitative_report.py --sheet my_copy.csv --out evaluation/results_llm/qualitative_summary.md

Free: no API calls, standard library only. Columns used from the sheet:
  model, intent, item_id            who answered, which intent, which question
  fluency_rater1, fluency_rater2    1 to 5, one score per rater
  causal_flag                       Y or N (an optional causal_flag_rater2 column is used for agreement if present)
Rows with a missing or invalid score are skipped for that statistic and counted in the "Problems" section.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_SHEET = Path(__file__).resolve().parent / "results_llm" / "qualitative_sheet.csv"
SCALE = (1, 2, 3, 4, 5)


# --------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------
def read_sheet(path: Path) -> list[dict]:
    """Read the CSV the way Excel or Google Sheets may have saved it (BOM, Windows encoding, ';' separator)."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.split("\n", 1)[0]
    delim = max((",", ";", "\t"), key=first.count)
    rows = list(csv.DictReader(io.StringIO(text), delimiter=delim))
    return [{(k or "").strip().lstrip("﻿").lower(): (v or "").strip() for k, v in r.items()} for r in rows]


def to_score(value: str) -> int | None:
    """'4', '4.0' or ' 4 ' -> 4; anything else (blank, 0, 7, 'good') -> None."""
    try:
        f = float(str(value).replace(",", ".").strip())
    except ValueError:
        return None
    return int(f) if f == int(f) and int(f) in SCALE else None


def to_flag(value: str) -> bool | None:
    v = str(value).strip().lower()
    if v in ("y", "yes", "true", "1"):
        return True
    if v in ("n", "no", "false", "0"):
        return False
    return None


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def stdev(xs):
    xs = list(xs)
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def weighted_kappa(a: list[int], b: list[int], quadratic: bool = True) -> float | None:
    """Cohen's kappa with disagreement weights (quadratic by default): 1 = perfect, 0 = chance, <0 = worse than chance.
    None when it is undefined (no pairs, or both raters used one single score)."""
    n = len(a)
    if n == 0:
        return None
    k = len(SCALE)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[x - 1][y - 1] += 1
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) / (k - 1)) ** 2 if quadratic else abs(i - j) / (k - 1)
            num += w * observed[i][j]
            den += w * row[i] * col[j] / n
    return None if den == 0 else 1 - num / den


def pearson(a, b):
    if len(a) < 2:
        return None
    ma, mb = mean(a), mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return None if sa == 0 or sb == 0 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def binary_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def fmt(x, nd=2, pct=False):
    if x is None:
        return "n/a"
    return f"{x * 100:.1f} %" if pct else f"{x:.{nd}f}"


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def build_report(rows: list[dict]) -> str:
    out: list[str] = []
    problems: list[str] = []
    has_r2_flag = any("causal_flag_rater2" in r for r in rows)

    items = []
    for n, r in enumerate(rows, 2):                      # row 1 of the file is the header
        item = {"line": n, "model": r.get("model", ""), "intent": r.get("intent", ""), "id": r.get("item_id", ""),
                "style": r.get("style", ""), "r1": to_score(r.get("fluency_rater1", "")),
                "r2": to_score(r.get("fluency_rater2", "")), "flag": to_flag(r.get("causal_flag", "")),
                "flag2": to_flag(r.get("causal_flag_rater2", "")) if has_r2_flag else None}
        for key, col in (("r1", "fluency_rater1"), ("r2", "fluency_rater2")):
            raw = r.get(col, "")
            if raw and item[key] is None:
                problems.append(f"line {n}: {col} = {raw!r} is not a whole number from 1 to 5 ({item['model']}, {item['id']})")
        if r.get("causal_flag", "") and item["flag"] is None:
            problems.append(f"line {n}: causal_flag = {r['causal_flag']!r} is not Y or N ({item['model']}, {item['id']})")
        items.append(item)

    n_rows = len(items)
    n_r1 = sum(i["r1"] is not None for i in items)
    n_r2 = sum(i["r2"] is not None for i in items)
    n_both = sum(i["r1"] is not None and i["r2"] is not None for i in items)
    n_flag = sum(i["flag"] is not None for i in items)
    out.append("# Qualitative evaluation summary\n")
    out.append(f"Rows in the sheet: {n_rows}. Scored by rater 1: {n_r1}, by rater 2: {n_r2}, by both: {n_both}. "
               f"Causal flag filled: {n_flag}.")
    if n_both < n_rows or n_flag < n_rows:
        out.append("The sheet is not fully scored yet, so every number below uses only the rows that are filled in.")
    styles = sorted({i["style"] for i in items if i["style"]})
    if styles:
        out.append(f"Answers are from prompt style(s): {', '.join(styles)}.")
    out.append("")

    # ---- per model
    models = sorted({i["model"] for i in items})
    out.append("## Fluency (1 to 5) and causal language, per model\n")
    out.append("| Model | Answers | Mean rater 1 | Mean rater 2 | Mean of both | SD of both | Causal flag Y |")
    out.append("|---|---|---|---|---|---|---|")
    for m in models + ["ALL MODELS"]:
        sub = [i for i in items if m == "ALL MODELS" or i["model"] == m]
        r1 = [i["r1"] for i in sub if i["r1"] is not None]
        r2 = [i["r2"] for i in sub if i["r2"] is not None]
        both = r1 + r2
        flags = [i["flag"] for i in sub if i["flag"] is not None]
        flag_txt = f"{sum(flags)} of {len(flags)} ({fmt(sum(flags) / len(flags), pct=True)})" if flags else "n/a"
        out.append(f"| {m} | {len(sub)} | {fmt(mean(r1))} | {fmt(mean(r2))} | {fmt(mean(both))} | {fmt(stdev(both))} | {flag_txt} |")
    out.append("")

    # ---- per intent
    intents = sorted({i["intent"] for i in items})
    out.append("## Mean fluency (both raters) per intent and model\n")
    out.append("| Intent | " + " | ".join(models) + " |")
    out.append("|---|" + "---|" * len(models))
    for it in intents:
        cells = []
        for m in models:
            sc = [s for i in items if i["intent"] == it and i["model"] == m for s in (i["r1"], i["r2"]) if s is not None]
            cells.append(fmt(mean(sc)))
        out.append(f"| {it} | " + " | ".join(cells) + " |")
    out.append("")

    # ---- agreement
    pairs = [(i["r1"], i["r2"]) for i in items if i["r1"] is not None and i["r2"] is not None]
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    out.append("## Agreement between the two raters (fluency)\n")
    if pairs:
        exact = sum(x == y for x, y in pairs) / len(pairs)
        within1 = sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs)
        out.append("| Measure | Value |")
        out.append("|---|---|")
        out.append(f"| Answers scored by both | {len(pairs)} |")
        out.append(f"| Exact agreement | {fmt(exact, pct=True)} |")
        out.append(f"| Within one point | {fmt(within1, pct=True)} |")
        out.append(f"| Mean absolute difference | {fmt(mean(abs(x - y) for x, y in pairs))} |")
        out.append(f"| Weighted kappa (quadratic) | {fmt(weighted_kappa(a, b))} |")
        out.append(f"| Weighted kappa (linear) | {fmt(weighted_kappa(a, b, quadratic=False))} |")
        out.append(f"| Pearson correlation | {fmt(pearson(a, b))} |")
        out.append("")
        out.append("Reading: kappa 0 is chance, 1 is perfect. About 0.4 to 0.6 is moderate, 0.6 to 0.8 substantial, above 0.8 almost "
                   "perfect. With a 1 to 5 scale and short answers, 'within one point' is the figure most readers expect. "
                   "If most answers get 4 or 5 from both raters, kappa can look low even though they agree; say so.")
        out.append("")
        gaps = [i for i in items if i["r1"] is not None and i["r2"] is not None and abs(i["r1"] - i["r2"]) >= 2]
        out.append(f"### Answers where the raters differ by 2 points or more ({len(gaps)})\n")
        if gaps:
            out.append("Discuss these two raters together; do not change a score just to raise agreement.\n")
            out.append("| Sheet line | Item | Model | Rater 1 | Rater 2 |")
            out.append("|---|---|---|---|---|")
            for g in gaps:
                out.append(f"| {g['line']} | {g['id']} | {g['model']} | {g['r1']} | {g['r2']} |")
        else:
            out.append("None.")
        out.append("")
    else:
        out.append("No answer has a score from both raters yet.\n")

    if has_r2_flag:
        fp = [(i["flag"], i["flag2"]) for i in items if i["flag"] is not None and i["flag2"] is not None]
        if fp:
            out.append("## Agreement on the causal-language flag\n")
            out.append(f"Answers flagged by both raters: {len(fp)}. Exact agreement "
                       f"{fmt(sum(x == y for x, y in fp) / len(fp), pct=True)}. Cohen's kappa "
                       f"{fmt(binary_kappa([x for x, _ in fp], [y for _, y in fp]))}.\n")

    # ---- flagged answers
    flagged = [i for i in items if i["flag"]]
    out.append(f"## Answers flagged as causal language ({len(flagged)})\n")
    if flagged:
        out.append("| Sheet line | Item | Model |")
        out.append("|---|---|---|")
        for f in flagged:
            out.append(f"| {f['line']} | {f['id']} | {f['model']} |")
    else:
        out.append("None.")
    out.append("")

    out.append("## Problems found in the sheet\n")
    out.extend([f"* {p}" for p in problems] if problems else ["None."])
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=DEFAULT_SHEET, help="the filled-in CSV")
    ap.add_argument("--out", type=Path, default=None, help="also write the report to this .md file")
    args = ap.parse_args()
    if not args.sheet.exists():
        print(f"Sheet not found: {args.sheet}", file=sys.stderr)
        return 1
    rows = read_sheet(args.sheet)
    needed = {"model", "fluency_rater1", "fluency_rater2", "causal_flag"}
    if not rows or not needed <= set(rows[0]):
        print(f"The sheet needs the columns {sorted(needed)}; found {sorted(rows[0]) if rows else 'none'}.", file=sys.stderr)
        return 1
    report = build_report(rows)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                             # noqa: BLE001
        pass
    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"(written to {args.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
