"""Error analysis (brief, section 6):  python -m evaluation.error_analysis

Groups failures by the stage that produced them: intent, entity, template, query, clarification, refusal,
model misread, hallucination, and shows examples. Three sources feed it:

  1. evaluation/qa_results.json   written by `python -m evaluation.run_qa`  (the 55-item test set)
  2. evaluation/llm_answers.json  optional: [{"id": "QA01", "model": "...", "answer": "..."}] from the LLM layer;
                                  every answer is checked against the gold rows with `check_answer`
  3. DEVELOPMENT_LOG below        real failures found and fixed while building the system, with the evidence

Writes evaluation/error_analysis.md.

check_answer: how it decides (a deterministic check, not a judgement by a model)
  * allowed numbers  = numbers in the retrieved rows, the template parameters, the question and the scope text,
                       the row count and the ranks 1..n. A percentage form of a fraction (0.7889 -> 78.89) is accepted.
  * allowed names    = text of the retrieved rows, the question, the parameters and the scope text.
  * hallucination    = the answer contains a number or a multi-word capitalised name that is not allowed.
  * model_misread    = no extra content, but fewer than half of the key values (numbers and names of the first rows)
                       appear, or an empty result is not reported as "no data".
  Limits: values are compared as a set, so two real numbers swapped between labels are NOT detected, and the name
  check only sees multi-word capitalised names. The hand-scored qualitative sheet covers what this cannot.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

NUM = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")
NAME = re.compile(r"\b[A-ZÀ-Ý][\wà-ÿ'’\-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’\-]+)+")
NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
                "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
GENERIC_NAMES = {"formula 1", "formula one", "grand prix", "grands prix", "knowledge graph", "world championship"}
NO_DATA = re.compile(r"no data|does not have|do not have|doesn't have|cannot find|can't find|not in the|no information|no record", re.I)


def _numbers(text: str) -> set[float]:
    found = {float(m.group(0).replace(",", "")) for m in NUM.finditer(text)}
    low = text.lower()
    for word, n in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            found.add(float(n))
    return found


def _cells(rows):
    nums, names = [], []
    for row in rows:
        for v in row.values():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                nums.append(float(v))
            elif isinstance(v, str):
                names.append(v)
            elif isinstance(v, list):
                names += [x for x in v if isinstance(x, str)]
    return nums, names


def _near(x: float, pool, tol=0.006) -> bool:
    return any(abs(x - y) <= tol or abs(x - y * 100) <= tol * 100 or abs(x * 100 - y) <= tol for y in pool)


def check_answer(answer: str, result: dict, question: str = "") -> dict:
    rows = result["rows"]
    nums, names = _cells(rows)
    context_text = " ".join([question, result.get("scope", ""), json.dumps(result.get("params", {}), default=str)]
                            + names + [str(v) for r in rows for v in r.values() if not isinstance(v, (list, dict))])
    allowed = set(nums) | {float(n) for n in _numbers(context_text)} | {float(len(rows))} | {float(i) for i in range(1, len(rows) + 1)}
    allowed |= {float(v) for v in result.get("params", {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    got = _numbers(answer)
    extra_numbers = sorted(x for x in got if not _near(x, allowed))
    ctx_low = context_text.lower()
    extra_names = sorted({m.group(0) for m in NAME.finditer(answer)
                          if m.group(0).lower() not in ctx_low and m.group(0).lower() not in GENERIC_NAMES})
    key_nums = [x for r in rows[:3] for v in r.values() if isinstance(v, (int, float)) and not isinstance(v, bool) for x in [float(v)]]
    key_names = [n for r in rows[:3] for v in r.values() for n in ([v] if isinstance(v, str) else v if isinstance(v, list) else [])
                 if isinstance(n, str)]
    missing = [x for x in key_nums if not _near(x, got)] + [n for n in key_names if n.lower() not in answer.lower()]
    total = len(key_nums) + len(key_names)
    recall = 1.0 if total == 0 else 1 - len(missing) / total
    if not result["has_data"]:
        recall = 1.0 if NO_DATA.search(answer) else 0.0
        missing = [] if recall else ["a statement that the graph has no data"]
    verdict = "hallucination" if (extra_numbers or extra_names) else ("model_misread" if recall < 0.5 else "ok")
    return {"verdict": verdict, "recall": round(recall, 3), "missing_values": missing,
            "extra_numbers": extra_numbers, "extra_names": extra_names}


# ======================================================================================
# Real failures found while building the system (each one has evidence and a fix)
# ======================================================================================
DEVELOPMENT_LOG = [
    {"stage": "template routing (intent -> template)", "id": "D1",
     "problem": "On 39 new paraphrases the first selector scored 29/39 (74 %). Root causes: (a) one year was expanded into a "
               "year range for every template, so 'Who took part in 2005?' went to team_changes_between_seasons, which needs two "
               "different seasons; (b) a template that cannot use an entity the user named (a constructor) was not penalised; "
               "(c) the keyword 'at ' matched inside 'what about'.",
     "fix": "Range expansion only where the range is optional; +1 credit for a used entity and -5 for an ignored one; whole-word "
            "keyword matching; shared phrasing for both head-to-head templates.",
     "evidence": "29/39 -> 39/39 paraphrases; 32/32 self-consistency; re-tested after every later change. Caveat: a few "
                 "synonyms were added after seeing the failures, so 39/39 is not a held-out figure."},
    {"stage": "template routing (intent -> template)", "id": "D2",
     "problem": "The new 55-item test set found 54/55 routing: 'Which circuits has Lewis Hamilton won at most often since 2015?' went to "
                "driver_career_summary. Both templates matched one keyword; 'since' and 'between' (range words I had put on the career "
                "template) made them tie.",
     "fix": "Removed the range words from the career template; added the missing synonyms ('won at most', 'most often', 'which track') "
            "to driver_best_circuits.",
     "evidence": "run_qa --validate-only: 1 problem -> 0 problems; selection suites unchanged (32/32, 39/39, 5/5)."},
    {"stage": "query", "id": "D3",
     "problem": "On Neo4j 2 of 82 verification cases failed although the numbers were right: race_pit_stop_summary had no ORDER BY, and "
                "race_biggest_gainers broke ties arbitrarily, when a circuit hosted two races in one season (Silverstone 2020). "
                "Cypher guarantees no row order without ORDER BY, so a different engine returned another order. The first engine "
                "tested had hidden this by luck.",
     "fix": "A deterministic ORDER BY with a tie-breaker in every multi-row template, plus a lint rule that rejects a multi-row template "
            "without ORDER BY.",
     "evidence": "80/82 on Neo4j; after the fix 82/82 against the independent CSV computation (re-run `python -m evaluation.verify_templates` on Neo4j to confirm); the lint rule was shown to catch the exact bug (mutation test)."},
    {"stage": "query (definition)", "id": "D4",
     "problem": "'Pole positions' counted from qualifying position 1 gave Hamilton 107 poles; the published figure is 104. It also covers "
                "only 1994 onwards (Ayrton Senna: 3 instead of 65).",
     "fix": "Pole = starting from grid slot 1 (all seasons). Reproduces the published totals: Hamilton 104, Schumacher 68, Senna 65, "
            "Vettel 57, Prost 33, Alonso 22.",
     "evidence": "Formula 1's own driver page lists 104 poles for Hamilton; counts checked against the CSVs for 6 drivers."},
    {"stage": "query (definition)", "id": "D5",
     "problem": "The average pit-stop time for Lewis Hamilton in 2021 came out at 214.77 s: a few red-flag stops of over a minute, stored as "
                "minutes:seconds, wrecked the mean.",
     "fix": "Average over stops shorter than 60 s; the number of longer stops is reported (7) and the scope text says so.",
     "evidence": "214.77 s -> 23.81 s with 7 stops reported as excluded."},
    {"stage": "query (cut-off)", "id": "D6",
     "problem": "The explanation must use facts from races strictly before the scored race, but the templates filtered by year, which "
                "wrongly drops earlier races of the same season (or includes later ones).",
     "fix": "An optional before_date on four templates (ra.date < date($before_date)); every fact query carries the race date.",
     "evidence": "A pair of cases one day apart (before 2024-05-05 and before 2024-05-06, the Miami Grand Prix date) both match the CSV computation; before 2024-05-05 Lando Norris had 5 race starts in 2024."},
    {"stage": "explanation", "id": "D7",
     "problem": "The same row explained twice gave different SHAP values: the explainer keeps a running random state.",
     "fix": "A fresh explainer with seed 0 per explained row (same set-up as Milestone 1).",
     "evidence": "test_predictor: 'the same row gives identical contributions on a second call' failed, then passed."},
    {"stage": "hallucination (causal wording)", "id": "D8",
     "problem": "The plain fallback explanation said the estimate went up 'because of' a feature, which presents a contribution as a "
                "cause (forbidden by the brief). The causal-language detector also falsely flagged 'results in the graph'.",
     "fix": "Reworded the fallback; narrowed the detector to phrases that claim a cause.",
     "evidence": "On the 8 explanation cases generated on the project Neo4j: fallback text free of causal language 8/8, names every top contribution 8/8."},
    {"stage": "entity", "id": "D9",
     "problem": "Writing the test set showed that surnames used in the brief's own examples are ambiguous in the data: Hamilton "
                "(Lewis, Duncan), Verstappen (Max, Jos), Senna (Ayrton, Bruno), Rosberg (Nico, Keke), Schumacher (3 drivers). A strict "
                "'ask when a name matches more than one driver' rule would also ask about 'Hamilton' in the headline example.",
     "fix": "Open decision for Member 1 (strict asking, or a documented tie-break such as 'the driver with the most race starts, "
            "named in the answer'). The test set uses full names for in-domain items and includes Schumacher and Verstappen as "
            "ambiguity items.",
     "evidence": "catalog.drivers_by_surname returns 2-3 drivers for each of these surnames."},
]


# Section 2 when no evaluation/llm_answers.json is given. The language-model answers were scored by the LLM layer's own
# evaluation (evaluation/run_llm_eval.py) and read by hand; this file's check_answer is deliberately not used on them
# (it flags short correct answers as misreads and treats a curly apostrophe or a narrow space in a name as an invented name).
LLM_SECTION_WITHOUT_ANSWERS_FILE = [
    "The language-model answers were scored by the LLM layer's own evaluation (`evaluation/run_llm_eval.py`), which compares "
    "every answer with the rows the template returned, and the flagged answers were then read by hand "
    "(`evaluation/hand_check.md`). Detailed examples are in `docs/llm_error_examples.md`.",
    "",
    "Main question set, 38 questions x 3 models, zero-shot and few-shot:",
    "",
    "| Prompt | Answers | Model ignored the rows or left values out | Added a fact not in the rows |",
    "|---|---|---|---|",
    "| v1 (first prompt) | 228 | 3 (gpt-oss-120b: two few-shot answers said \"the context does not contain a question\"; "
    "one zero-shot answer listed only one of five circuits) | 1 (an invented year, \"1979\") |",
    "| v2 (deployed prompt) | 228 | 0 | 1 (a garbled circuit name, \"Hungarowski\") |",
    "",
    "Podium explanations (8 cases per model and style): with the first prompt, 12.5 to 37.5 % had a contribution with the "
    "wrong sign and up to 25 % converted a fraction to a percentage. With the deployed prompt neither occurred, but causal "
    "wording (\"because\", \"due to\") appeared in 3 of 6 model/style cells.",
    "",
    "`check_answer` in this file was tried on these answers and not used: it flags correct short answers as misreads and "
    "treats a curly apostrophe or a narrow space in a name as an invented name, so most of its flags were false alarms.",
]


def build_report(qa_path="evaluation/qa_results.json", answers_path=None, run_query=None, out="evaluation/error_analysis.md"):
    lines = ["# Error analysis", "",
             "Failures are grouped by the stage that produced them. Stages: intent, entity, template routing, query, clarification,",
             "refusal, model misread (the answer lost or changed values of the retrieved rows), hallucination (the answer added a number,",
             "a name or a causal claim that is not in the context).", ""]
    # ---- 1. QA test set --------------------------------------------------------------------------------------
    lines += ["## 1. Question-answering test set", ""]
    if Path(qa_path).exists():
        res = json.loads(Path(qa_path).read_text(encoding="utf-8"))
        passed = sum(r["passed"] for r in res)
        lines.append(f"{passed}/{len(res)} items passed.")
        lines += ["", "| kind | passed | total |", "|---|---|---|"]
        kinds = defaultdict(lambda: [0, 0])
        for r in res:
            kinds[r["kind"]][0] += r["passed"]
            kinds[r["kind"]][1] += 1
        lines += [f"| {k} | {p} | {n} |" for k, (p, n) in kinds.items()]
        fails = [r for r in res if not r["passed"]]
        if fails:
            lines += ["", "Failures by stage:", ""]
            for stage in sorted({r["stage"] for r in fails}):
                lines.append(f"**{stage}**")
                lines += [f"- {r['id']} `{r['question']}`: {r['detail']}" for r in fails if r["stage"] == stage]
        else:
            lines += ["", "No failures in this run."]
        if all(r.get("oracle_only") or r["kind"] not in ("out_of_scope",) for r in res) and any(r.get("oracle_only") for r in res):
            lines += ["", "Intent classification, entity extraction and the language model were not part of this run (oracle mode)."]
    else:
        lines.append("Not run yet: `python -m evaluation.run_qa` writes evaluation/qa_results.json.")
    # ---- 2. LLM answers --------------------------------------------------------------------------------------
    lines += ["", "## 2. Language-model answers: misreads and hallucinations", ""]
    if answers_path and Path(answers_path).exists():
        from evaluation.run_qa import load_items
        from src.retrieval import run_template
        items = {i["id"]: i for i in load_items()}
        checked = defaultdict(list)
        for a in json.loads(Path(answers_path).read_text(encoding="utf-8")):
            it = items[a["id"]]
            if not it.get("template"):
                continue
            result = run_template(it["template"], it["entities"], run_query=run_query)
            v = check_answer(a["answer"], result, it["question"])
            checked[v["verdict"]].append((a, it, v))
        total = sum(len(x) for x in checked.values())
        lines.append(f"{total} answers checked: " + ", ".join(f"{k} {len(x)}" for k, x in checked.items()) + ".")
        for verdict in ("model_misread", "hallucination"):
            for a, it, v in checked.get(verdict, [])[:5]:
                lines += ["", f"**{verdict}**: {a.get('model', '')} on {it['id']} `{it['question']}`",
                          f"- answer: {a['answer']}", f"- missing: {v['missing_values']}; extra numbers: {v['extra_numbers']}; "
                          f"extra names: {v['extra_names']}"]
    else:
        lines += LLM_SECTION_WITHOUT_ANSWERS_FILE
    # ---- 3. failures found while building ---------------------------------------------------------------------------
    lines += ["", "## 3. Failures found and fixed during development", ""]
    for d in DEVELOPMENT_LOG:
        lines += [f"**{d['id']} ({d['stage']})**", f"- Problem: {d['problem']}", f"- Fix: {d['fix']}", f"- Evidence: {d['evidence']}", ""]
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="evaluation/qa_results.json")
    ap.add_argument("--answers", default="evaluation/llm_answers.json")
    args = ap.parse_args()
    rq = None
    if Path(args.answers).exists():
        from src.db import run_query as rq
    print("wrote", build_report(args.qa, args.answers, rq))
    sys.exit(0)