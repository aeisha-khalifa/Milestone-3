"""Intent-classifier evaluation (Member 1, Section 1.a): accuracy + confusion matrix for both approaches.

Run from the project root:
    python -m evaluation.eval_intents                   # evaluate both classifiers on the TEST set
    python -m evaluation.eval_intents --tune            # tune MIN_SCORE / MARGIN on the DEV set (never the test set)
    python -m evaluation.eval_intents --rules-only      # skip the embedding model
    python -m evaluation.eval_intents --dataset evaluation/intent_devset.csv   # any other labelled CSV

How a prediction is scored
  * Entities are extracted first (entities.extract) and passed to the classifier, exactly as in the app.
  * status "ok"        -> the predicted label
  * status "follow_up" -> "follow_up"   (gold "follow_up" rows test follow-up detection)
  * status "unsure"    -> "unsure"      (the app asks the user to rephrase; counted as NOT correct)
Three methods: rules, embedding, and hybrid (rules first; the embedding only when the rules are unsure).
Outputs (evaluation/results/, or results_<dataset>/ for another CSV): confusion_<method>.png, confusion_<method>.csv, predictions.csv, summary.txt
"""
from __future__ import annotations

import argparse
import csv
import os
import time

from src.entities import extract, hint_entities
from src.intents import (LABELS, MARGIN, MIN_SCORE, EmbeddingClassifier, HybridClassifier, RuleClassifier)

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_SET = os.path.join(HERE, "intent_testset.csv")
DEV_SET = os.path.join(HERE, "intent_devset.csv")
OUT_DIR = os.path.join(HERE, "results")
ROWS = LABELS + ["follow_up"]               # gold labels
COLS = LABELS + ["follow_up", "unsure"]     # predicted labels


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    unknown = {r["gold_intent"] for r in rows} - set(ROWS)
    assert not unknown, f"unknown gold labels in {path}: {unknown}"
    return rows


def as_label(result: dict) -> str:
    if result["status"] == "ok":
        return result["label"]
    return result["status"]                 # "follow_up" or "unsure"


def check_counts(rows: list[dict]) -> list[str]:
    """The brief: >= 50 questions, >= 4 per intent, out-of-scope included."""
    counts = {lab: sum(r["gold_intent"] == lab for r in rows) for lab in ROWS}
    problems = [] if len(rows) >= 50 else [f"only {len(rows)} questions (need >= 50)"]
    problems += [f"{lab}: {n} questions (need >= 4)" for lab, n in counts.items() if lab in LABELS and n < 4]
    return problems


# ------------------------------------------------------------------------------------------
# Metrics and plots
# ------------------------------------------------------------------------------------------
def confusion(gold: list[str], pred: list[str]) -> list[list[int]]:
    m = [[0] * len(COLS) for _ in ROWS]
    for g, p in zip(gold, pred):
        m[ROWS.index(g)][COLS.index(p)] += 1
    return m


def summarise(name: str, gold: list[str], pred: list[str]) -> list[str]:
    n = len(gold)
    correct = sum(g == p for g, p in zip(gold, pred))
    intent_idx = [i for i, g in enumerate(gold) if g != "follow_up"]
    intent_ok = sum(gold[i] == pred[i] for i in intent_idx)
    unsure = sum(p == "unsure" for p in pred)
    fu_idx = [i for i, g in enumerate(gold) if g == "follow_up"]
    lines = [f"== {name} ==",
             f"accuracy (all {n} rows)              : {correct}/{n} = {correct / n:.1%}",
             f"accuracy (10 intents, {len(intent_idx)} rows)       : {intent_ok}/{len(intent_idx)} = {intent_ok / len(intent_idx):.1%}",
             f"asked to rephrase ('unsure')         : {unsure}/{n} = {unsure / n:.1%}"]
    if fu_idx:
        fu_ok = sum(pred[i] == "follow_up" for i in fu_idx)
        lines.append(f"follow-ups detected                  : {fu_ok}/{len(fu_idx)}")
    lines.append("per intent (correct / total):")
    for lab in ROWS:
        idx = [i for i, g in enumerate(gold) if g == lab]
        if idx:
            ok = sum(pred[i] == lab for i in idx)
            lines.append(f"   {lab:<24} {ok}/{len(idx)}")
    return lines


def save_confusion(name: str, matrix: list[list[int]], accuracy: float) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"confusion_{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted"] + COLS)
        for lab, row in zip(ROWS, matrix):
            w.writerow([lab] + row)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: confusion matrix saved as CSV only")
        return
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(COLS)), COLS, rotation=45, ha="right")
    ax.set_yticks(range(len(ROWS)), ROWS)
    top = max(max(r) for r in matrix) or 1
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, v, ha="center", va="center", color="white" if v > top / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(f"Intent confusion matrix: {name} (accuracy {accuracy:.1%})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"confusion_{name}.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Threshold tuning (dev set only)
# ------------------------------------------------------------------------------------------
def tune(emb: EmbeddingClassifier, rows: list[dict], hints: list[dict]) -> tuple[float, float]:
    """Grid-search MIN_SCORE and MARGIN on the DEV set. Similarities are computed once per question.
    Best = highest accuracy; ties -> the safer setting (higher minimum, then higher margin)."""
    scores = [emb.similarity_scores(r["question"]) for r in rows]
    gold = [r["gold_intent"] for r in rows]
    results = []
    for min_score in [round(0.30 + 0.025 * i, 3) for i in range(13)]:          # 0.30 .. 0.60
        for margin in [round(0.01 * i, 2) for i in range(11)]:                 # 0.00 .. 0.10
            emb.min_score, emb.margin = min_score, margin
            pred = [as_label(emb.decide(r["question"], s, h)) for r, s, h in zip(rows, scores, hints)]
            acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
            unsure = sum(p == "unsure" for p in pred) / len(pred)
            results.append((acc, min_score, margin, unsure))
    results.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    print("\nTop settings on the DEV set (accuracy, MIN_SCORE, MARGIN, unsure rate):")
    for acc, ms, mg, un in results[:8]:
        print(f"   {acc:.1%}   MIN_SCORE={ms:<6} MARGIN={mg:<5} unsure={un:.1%}")
    current = next(r for r in results if r[1] == round(MIN_SCORE, 3) and r[2] == round(MARGIN, 2))
    print(f"   current setting MIN_SCORE={MIN_SCORE}, MARGIN={MARGIN}: {current[0]:.1%}")
    best = results[0]
    print(f"\nRecommended: MIN_SCORE = {best[1]}, MARGIN = {best[2]}  (set them in src/intents.py)")
    return best[1], best[2]


# ------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="tune the embedding thresholds on the dev set")
    ap.add_argument("--rules-only", action="store_true", help="evaluate the rule-based classifier only")
    ap.add_argument("--dataset", default=None, help="CSV to evaluate (default: the test set)")
    args = ap.parse_args()

    if args.tune:
        rows = load(DEV_SET)
        hints = [hint_entities(extract(r["question"])) for r in rows]
        tune(EmbeddingClassifier(), rows, hints)
        return

    global OUT_DIR
    path = args.dataset or TEST_SET
    if args.dataset:      # keep test-set results separate from any other dataset's
        OUT_DIR = os.path.join(HERE, "results_" + os.path.splitext(os.path.basename(path))[0])
    rows = load(path)
    for p in check_counts(rows):
        print("WARNING:", p)
    print(f"Evaluating on {os.path.relpath(path)} ({len(rows)} questions)\n")

    extracted = [extract(r["question"]) for r in rows]
    hints = [hint_entities(e) for e in extracted]
    gold = [r["gold_intent"] for r in rows]

    methods = {"rules": RuleClassifier()}
    if not args.rules_only:
        methods["embedding"] = EmbeddingClassifier()
        methods["hybrid"] = HybridClassifier(methods["rules"], methods["embedding"])   # same models, reused

    preds, extra, lines = {}, {}, []
    for name, clf in methods.items():
        t0 = time.perf_counter()
        results = [clf.classify(r["question"], h) for r, h in zip(rows, hints)]
        ms = (time.perf_counter() - t0) * 1000 / len(rows)
        preds[name] = [as_label(res) for res in results]
        extra[name] = results
        matrix = confusion(gold, preds[name])
        acc = sum(g == p for g, p in zip(gold, preds[name])) / len(gold)
        save_confusion(name, matrix, acc)
        lines += summarise(name, gold, preds[name]) + [f"mean time per question: {ms:.1f} ms", ""]

    # One row per question: both predictions, the entities, and for the embedding the nearest example
    os.makedirs(OUT_DIR, exist_ok=True)
    emb = methods.get("embedding")
    with open(os.path.join(OUT_DIR, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["question", "gold"] + [f"{m}_pred" for m in methods] + ["entities", "clarification"]
        if emb:
            header += ["embedding_best_score", "embedding_nearest_example"]
        w.writerow(header)
        for i, r in enumerate(rows):
            ents = {k: v for k, v in extracted[i]["entities"].items() if v is not None}
            line = [r["question"], gold[i]] + [preds[m][i] for m in methods] + [ents, extracted[i]["clarification"] or ""]
            if emb:
                s = extra["embedding"][i]["scores"]
                _, example, _ = emb.closest_example(r["question"])
                line += [max(s.values()), example]
            w.writerow(line)

    lines.append("Errors (gold -> predicted):")
    for name in methods:
        for i, (g, p) in enumerate(zip(gold, preds[name])):
            if g != p:
                lines.append(f"   [{name}] {rows[i]['question']}   {g} -> {p}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved to {os.path.relpath(OUT_DIR)}/: summary.txt, predictions.csv, confusion_*.png / .csv")


if __name__ == "__main__":
    main()