"""Generate the report table 'question types and examples':  python -m evaluation.report_tables

For every template: intent, entities needed, one example phrasing, and the result of the matching template
run live against Neo4j. Writes evaluation/question_types.md (paste it into the report).
"""
import json

from src.retrieval import select_template, run_template
from src.templates import INTENTS, RETRIEVAL_INTENTS, TEMPLATES, templates_for


def short(rows, limit=230):
    if not rows:
        return "no rows (the graph has no data)"
    text = json.dumps(rows[:2] if len(rows) > 2 else rows, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " ..."


def main(out_path="evaluation/question_types.md", run_query=None):
    lines = ["# Question types, entities, examples and live results", "",
             "| Intent | Template | Entities needed | Example question | Result of the matching template |",
             "|---|---|---|---|---|"]
    for intent in RETRIEVAL_INTENTS:
        for t in templates_for(intent):
            chosen = select_template(t.intent, t.example_question, t.example_params)
            assert chosen == t.name, (t.name, chosen)
            res = run_template(t.name, t.example_params, run_query=run_query)
            ents = ", ".join(dict.fromkeys(t.entities)) + (" (x2)" if len(set(t.entities)) < len(t.entities) else "")
            lines.append(f"| {intent} | `{t.name}`{' (M2: ' + t.based_on_m2 + ')' if t.based_on_m2 else ''} | {ents} | "
                         f"{t.example_question} | `{short(res['rows'])}` |")
    lines += ["", "Special intents (no retrieval template):"]
    for i in ("podium_prediction", "out_of_scope"):
        lines.append(f"- `{i}`: {INTENTS[i]}")
    open(out_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"wrote {out_path} ({len(TEMPLATES)} templates)")


if __name__ == "__main__":
    main()