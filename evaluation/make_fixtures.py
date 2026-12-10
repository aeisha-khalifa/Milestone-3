"""Rebuild the evaluation fixtures with FULL retrieved rows (the brief: gold = what the correct template returns now).

Part 2's saved qa_results.json keeps only the first 2 rows of each result (`rows=gold["rows"][:2]`), which starves
the language model of the top-N lists that the templates return. This script runs the same templates again,
with no row cap, against the live Neo4j graph and writes evaluation/fixtures/qa_context.json.

It does NOT merge anything: it imports Part 2's retrieval layer from a separate checkout of their branch.

  git archive origin/rahmaMilestone3 | tar -x -C <some-empty-folder>
  python evaluation/make_fixtures.py --repo <some-empty-folder>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "evaluation" / "fixtures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="folder holding a checkout of the retrieval layer (Part 2)")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")                      # Neo4j credentials; Part 2's db.py reads them from the environment
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from src.retrieval import run_template           # Part 2's code, imported from the other checkout
    from src.templates import TEMPLATES

    items = json.loads((repo / "evaluation" / "qa_test_set.json").read_text(encoding="utf-8"))
    out = []
    for it in items:
        if it["kind"] not in ("answer", "follow_up", "no_data"):
            continue
        res = run_template(it["template"], it["entities"])
        out.append({"id": it["id"], "kind": it["kind"], "question": it["question"], "intent": it["intent"],
                    "entities": it["entities"], "template": res["template"], "description": res["description"],
                    "scope": res["scope"], "params": res["params"], "has_data": res["has_data"],
                    "message": res["message"], "rows": res["rows"]})
    (FIX / "qa_context.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    meta = {n: {"intent": t.intent, "description": t.description, "scope": t.scope} for n, t in TEMPLATES.items()}
    (FIX / "template_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy(repo / "evaluation" / "qa_test_set.json", FIX / "qa_test_set.json")
    sizes = sorted({len(o["rows"]) for o in out})
    print(f"wrote {len(out)} items to {FIX / 'qa_context.json'}; row counts seen: {sizes}")


if __name__ == "__main__":
    main()
