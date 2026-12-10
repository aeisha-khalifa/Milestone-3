"""LLM layer (Part 3): turns retrieved graph rows / podium-model output into sentences.

The model never writes Cypher and never answers from its own knowledge. It only verbalises the context it is given.

Public API
  MODELS                                  the three compared Groq models
  generate_answer(question, intent, entities, context, model, style="zero", retries=5) -> dict
  generate_answers(question, intent, entities, context, models, style="zero", retries=2) -> list[dict]  (parallel)
  explain_prediction(ctx, model, style="zero") -> dict
  fallback_answer(context) -> str          direct reading of the rows (no LLM)
  build_answer_prompt(...)                 Persona / Context / Task prompt (zero- or few-shot)

`context` is the retrieval result dict {template, intent, description, scope, cypher, params, rows, has_data, ...}.
A bare list of rows is also accepted.

Every call returns {model, answer, latency, input_tokens, output_tokens, prompt, status, error}.
On any failure `error` == "API connection error" (the only text the UI may show about the failure) and `answer`
holds the fallback reading of the retrieved results, so the user still sees the facts. Functions never raise.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # dotenv missing -> rely on the real environment
    pass

API_ERROR = "API connection error"
NO_DATA_MESSAGE = "The knowledge graph has no data for that question."

# Mixed families and sizes (the Groq account has no Llama models): OpenAI large, OpenAI small, Qwen medium.
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

MAX_ROWS_IN_PROMPT = 20
MAX_WAIT_S = 30.0
_client = None


# ----------------------------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------------------------
PERSONA = ("You are a Formula 1 data analyst. You answer fans' questions strictly from a short extract of a "
           "Formula 1 knowledge graph that is given to you, and you never use outside knowledge.")

TASK = """Answer the user's question in one to three conversational sentences, using ONLY the CONTEXT above.
- Quote every number and name exactly as it appears in the results. Do not round, convert or recompute.
- Do not add any count, name, year or fact that is not in the context. Do not do your own arithmetic.
- State the scope of the figures (what the data covers and excludes) briefly, using the SCOPE line.
- If the context does not contain what is needed to answer, say that the context is insufficient and say what is missing.
- Describe results only; never say that something happened "because of" or "due to" something else.
- Reply with the answer only."""

# Worked examples use invented drivers, circuits and numbers that do not appear in the evaluation set.
FEW_SHOT = """Example 1
QUESTION: How many wins did Anna Berg score at Valdora in 2011?
DETECTED INTENT: driver_performance
RESULTS: [{"driver": "Anna Berg", "circuit": "Valdora Circuit", "wins": 3, "podiums": 5, "races_started": 6}]
SCOPE: Grand Prix results only (no sprints).
ANSWER: Anna Berg won 3 times at Valdora Circuit, with 5 podiums from 6 starts. This covers Grand Prix results only, without sprint races.

Example 2
QUESTION: Which teams scored the most points in 1999?
DETECTED INTENT: season_history
RESULTS: [{"season": 1999, "constructor": "Northwind", "points": 120.0}, {"season": 1999, "constructor": "Kestrel", "points": 98.0}, {"season": 1999, "constructor": "Marlow", "points": 71.0}]
SCOPE: Top 3 constructors by points in the graph.
ANSWER: In 1999 Northwind led with 120.0 points, followed by Kestrel with 98.0 and Marlow with 71.0. Only the top three constructors are shown.

Example 3
QUESTION: Who was faster, Tom Reyes or Ida Novak, over their careers?
DETECTED INTENT: head_to_head
RESULTS: [{"driver": "Ida Novak", "wins": 12, "podiums": 30}, {"driver": "Tom Reyes", "wins": 7, "podiums": 22}]
SCOPE: Career totals in Grand Prix results only.
ANSWER: Ida Novak has more career wins (12) and podiums (30) than Tom Reyes (7 wins, 22 podiums). These are Grand Prix career totals only.

Example 4
QUESTION: How many pit stops did Leo Marsh make at Valdora in 2011?
DETECTED INTENT: pit_stops_strategy
RESULTS: [{"race": "Valdora Grand Prix", "total_stops": 41}]
SCOPE: Pit stop totals for the whole race, all drivers.
ANSWER: The context only gives 41 total pit stops for the whole Valdora Grand Prix, not a figure for Leo Marsh, so it is insufficient to answer for him specifically."""

# Few-shot example explanations for the podium explainer (invented driver and numbers).
FEW_SHOT_EXPLANATION = """Example
Context summary: driver Kai Moreno, probability 62.0 %, cut-off 35.1 %, predicted podium. Pushed up: starting grid position P2 (+14.0 points), qualifying position P2 (+9.5 points). Pushed down: age 36.2 (-1.2 points). No graph facts listed. Actual finish not given.
Explanation: The model puts Kai Moreno's podium chance at 62.0 %, well above its 35.1 % cut-off, so it calls this a podium. Starting second on the grid lifted the estimate by about 14 percentage points and qualifying second added roughly 9.5 more; the model leans heavily on those two. His age of 36.2 pulled it down slightly, by about 1.2 points. These contributions show what the model relies on for this estimate, not what decides a podium, and no knowledge-graph facts were available to add. It is a statistical estimate, not a forecast."""


def _rows_of(context) -> list[dict]:
    rows = context.get("rows") if isinstance(context, dict) else context
    return list(rows or [])


# ---- prompt version 2 (the improvement measured against the v1 baseline) --------------------------------------
# v1 stays exactly as written above so the baseline is reproducible. v2 fixes what the first evaluation found:
#   * few-shot confusion: examples and the real question shared the same labels, so gpt-oss-120b answered
#     "the context does not contain a question". v2 fences the examples off and relabels them.
#   * explanations: contributions printed with the wrong sign, ratios converted to percentages, causal wording.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v2")

TASK_V2 = """Answer ONLY the question in the section "CONTEXT TO ANSWER NOW", using ONLY the results in that section.
Never answer, quote or reuse the examples.
- Plain text only: no markdown, no bold, no quotation marks around values.
- Quote every number and name exactly as it appears in the results. Do not round, convert, recompute or add. Ratios and percentages stay as given (write 0.8426, not 84.26 %).
- Name a driver, team, circuit or race only if it appears in the question or the results. Add no year, count or fact of your own.
- If the question asks for several items and the results list several, give every item the results list.
- State the scope of the figures in one short sentence, using the SCOPE line (what the data covers and excludes).
- If the results do not contain what is needed, say the context is insufficient and say what is missing.
- Describe results only; never say something happened "because of" or "due to" something else.
- Reply with the answer only, in one to three sentences."""

_EXAMPLES_V2 = [  # invented drivers, circuits and numbers; none appear in the evaluation set
    ("How many wins did Anna Berg score at Valdora in 2011?", "driver_performance",
     [{"driver": "Anna Berg", "circuit": "Valdora Circuit", "wins": 3, "podiums": 5, "races_started": 6}],
     "Grand Prix results only (no sprints).",
     "Anna Berg won 3 times at Valdora Circuit, with 5 podiums from 6 starts. This covers Grand Prix results only, without sprint races."),
    ("Which teams scored the most points in 1999?", "season_history",
     [{"season": 1999, "constructor": "Northwind", "points": 120.0}, {"season": 1999, "constructor": "Kestrel", "points": 98.0},
      {"season": 1999, "constructor": "Marlow", "points": 71.0}],
     "Top 3 constructors by points in the graph.",
     "In 1999 Northwind led with 120.0 points, followed by Kestrel with 98.0 and Marlow with 71.0. Only the top three constructors are shown."),
    ("Who has more career wins, Tom Reyes or Ida Novak?", "head_to_head",
     [{"driver": "Ida Novak", "wins": 12, "podiums": 30}, {"driver": "Tom Reyes", "wins": 7, "podiums": 22}],
     "Career totals in Grand Prix results only.",
     "Ida Novak has more career wins (12) and podiums (30) than Tom Reyes (7 wins, 22 podiums). These are Grand Prix career totals only."),
    ("How many pit stops did Leo Marsh make at Valdora in 2011?", "pit_stops_strategy",
     [{"race": "Valdora Grand Prix", "total_stops": 41}],
     "Pit stop totals for the whole race, all drivers.",
     "The context only gives 41 total pit stops for the whole Valdora Grand Prix, not a figure for Leo Marsh, so it is insufficient to answer for him specifically."),
]


FOLLOW_UP_NOTE = ("NOTE: the user's message continues the earlier question above. The EXTRACTED ENTITIES below already "
                  "include the change the user asked for and replace the earlier values. Answer the earlier question for "
                  "those entities, and do not say the context is insufficient because of the earlier values.")


def _build_answer_prompt_v2(question, intent, entities, context, style, follow_up_of=None) -> str:
    ctx = context if isinstance(context, dict) else {}
    rows = _rows_of(context)
    shown = rows[:MAX_ROWS_IN_PROMPT]
    parts = [f"PERSONA\n{PERSONA}"]
    if style == "few":
        ex = []
        for i, (q, _intent, res, scope, ans) in enumerate(_EXAMPLES_V2, 1):
            ex.append(f"Example {i} - sample question: {q}\nExample {i} - sample results: {json.dumps(res, ensure_ascii=False)}\n"
                      f"Example {i} - sample scope: {scope}\nExample {i} - model answer: {ans}")
        parts.append("=== EXAMPLES (invented data, for format only; do NOT answer these) ===\n" + "\n\n".join(ex)
                     + "\n=== END OF EXAMPLES ===")
    parts.append(
        "=== CONTEXT TO ANSWER NOW ===\n"
        f"QUESTION: {question}\n"
        + (f"FOLLOW-UP OF: {follow_up_of}\n{FOLLOW_UP_NOTE}\n" if follow_up_of else "")
        + f"DETECTED INTENT: {intent}\n"
        f"EXTRACTED ENTITIES: {json.dumps(entities or {}, ensure_ascii=False, default=str)}\n"
        f"QUERY TEMPLATE: {ctx.get('template', '')} {('- ' + ctx['description']) if ctx.get('description') else ''}\n"
        f"RESULTS: {json.dumps(shown, ensure_ascii=False, default=str)}\n"
        f"SCOPE: {(ctx.get('scope') or 'Results come from the Formula 1 knowledge graph only.').strip()}"
        + (f"\n(Only the first {MAX_ROWS_IN_PROMPT} of {len(rows)} rows are shown.)" if len(rows) > len(shown) else "")
        + "\n=== END OF CONTEXT ===")
    parts.append(f"TASK\n{TASK_V2}")
    return "\n\n".join(parts)


EXPLANATION_RULES_V2 = """ADDITIONAL RULES (these override anything above)
- Plain text only: no markdown, no bold.
- Name only drivers, races, circuits and teams that appear in the context. Do not add venue or city names that are not listed.
- Quote every number as the context gives it. Write each contribution as a positive size with a direction word ("pulled it down by about 3.6 percentage points", "lifted it by about 2.6 percentage points"). Never put a plus or minus sign in front of it, and never swap the direction listed under pushed_up and pushed_down.
- Quote ratios and percentages as given; never convert a fraction into a percentage.
- Do not use the words "because", "due to", "led to" or "caused". Say "the model leaned on" or "the model gave weight to" instead."""


def build_answer_prompt(question: str, intent: str, entities: dict, context, style: str = "zero",
                        version: str | None = None, follow_up_of: str | None = None) -> str:
    """Persona / Context / Task, optionally with worked examples (few-shot). version 'v1' is the baseline layout,
    'v2' the improved one (default; see PROMPT_VERSION). `follow_up_of` (v2 only): the earlier question when the
    user's message is a follow-up that could not be rewritten into a standalone question; unset = prompt unchanged."""
    if (version or PROMPT_VERSION) == "v2":
        return _build_answer_prompt_v2(question, intent, entities, context, style, follow_up_of)
    ctx = context if isinstance(context, dict) else {}
    rows = _rows_of(context)
    shown = rows[:MAX_ROWS_IN_PROMPT]
    parts = [f"PERSONA\n{PERSONA}"]
    if style == "few":
        parts.append("EXAMPLES (invented data, for format only; never reuse their numbers or names)\n" + FEW_SHOT)
    parts.append(
        "CONTEXT\n"
        f"QUESTION: {question}\n"
        f"DETECTED INTENT: {intent}\n"
        f"EXTRACTED ENTITIES: {json.dumps(entities or {}, ensure_ascii=False, default=str)}\n"
        f"QUERY TEMPLATE: {ctx.get('template', '')} {('- ' + ctx['description']) if ctx.get('description') else ''}\n"
        f"RESULTS: {json.dumps(shown, ensure_ascii=False, default=str)}\n"
        f"SCOPE: {(ctx.get('scope') or 'Results come from the Formula 1 knowledge graph only.').strip()}"
        + (f"\n(Only the first {MAX_ROWS_IN_PROMPT} of {len(rows)} rows are shown.)" if len(rows) > len(shown) else ""))
    parts.append(f"TASK\n{TASK}")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------------------------
# Fallback: direct reading of the retrieved rows (no model)
# ----------------------------------------------------------------------------------------------
def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return str(v)


def fallback_answer(context) -> str:
    """Plain statement of the retrieved results. Used when the API fails or the key is missing. Never raises."""
    try:
        rows = _rows_of(context)
        if not rows:
            return (context.get("message") if isinstance(context, dict) and context.get("message") else NO_DATA_MESSAGE)
        lines = []
        for r in rows[:MAX_ROWS_IN_PROMPT]:
            if isinstance(r, dict):
                line = "; ".join(f"{str(k).replace('_', ' ')}: {_fmt(v)}" for k, v in r.items() if v is not None)
            else:
                line = _fmt(r)
            if line:
                lines.append(line)
        if not lines:
            return NO_DATA_MESSAGE
        text = "Retrieved from the knowledge graph: " + " | ".join(lines)
        if len(rows) > MAX_ROWS_IN_PROMPT:
            text += f" (first {MAX_ROWS_IN_PROMPT} of {len(rows)} rows)"
        scope = context.get("scope") if isinstance(context, dict) else None
        return text + (f". Scope: {scope.strip()}" if isinstance(scope, str) and scope.strip() else "")
    except Exception:                                             # noqa: BLE001
        return NO_DATA_MESSAGE


# ----------------------------------------------------------------------------------------------
# Groq call
# ----------------------------------------------------------------------------------------------
def _get_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("missing key")
        from groq import Groq
        # max_retries=0: the SDK would otherwise retry silently inside the timed call and inflate the latency;
        # our own loop in _call() retries rate limits and times only the successful attempt.
        _client = Groq(api_key=key, timeout=45.0, max_retries=0)
    return _client


def is_daily_quota_error(exc) -> bool:
    """True when Groq says the DAILY token allowance (TPD) is used up. Retrying within seconds is pointless."""
    text = str(exc).lower()
    return "tokens per day" in text or "(tpd)" in text


def _retry_wait(exc, attempt: int) -> float:
    """Seconds to wait after a rate limit: the server's Retry-After header if present, else exponential; capped."""
    try:
        ra = exc.response.headers.get("retry-after")
        if ra:
            return min(float(ra) + 0.5, MAX_WAIT_S)
    except Exception:                                             # noqa: BLE001
        pass
    return min(2 ** (attempt + 1), MAX_WAIT_S)


def _call(prompt: str, model: str, max_tokens: int = 1000, retries: int = 5) -> dict:
    """One chat completion. Retries rate limits (honouring Retry-After). Raises on failure (callers catch).
    Only the successful attempt is timed, so waiting out a rate limit does not inflate the latency."""
    client = _get_client()
    kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens)
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"
    elif model.startswith("qwen/"):
        kwargs["reasoning_effort"] = "none"
    last = None
    for attempt in range(retries + 1):
        try:
            start = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - start
            text = (resp.choices[0].message.content or "").strip()
            if "<think>" in text and "</think>" in text:       # strip any reasoning block
                text = text.split("</think>", 1)[1].strip()
            if not text:
                raise ValueError("empty completion")
            u = resp.usage
            return {"text": text, "latency": round(elapsed, 3),
                    "input_tokens": getattr(u, "prompt_tokens", None), "output_tokens": getattr(u, "completion_tokens", None)}
        except Exception as exc:                                  # noqa: BLE001
            last = exc
            if is_daily_quota_error(exc):                         # waiting seconds cannot help: fail at once
                break
            if getattr(exc, "status_code", None) == 429 or "429" in str(exc) or "rate limit" in str(exc).lower():
                time.sleep(_retry_wait(exc, attempt))
                continue
            if "reasoning_effort" in str(exc) and "reasoning_effort" in kwargs:   # model rejects the option
                kwargs.pop("reasoning_effort")
                continue
            break
    raise last  # type: ignore[misc]


def _result(model, prompt, status, answer, call=None, error=None, detail=None, version=None) -> dict:
    # `error_detail` is for logs and evaluation only; the UI shows just `error` ("API connection error").
    return {"model": model, "answer": answer, "status": status, "error": error, "error_detail": detail, "prompt": prompt, "prompt_version": version or PROMPT_VERSION,
            "latency": call["latency"] if call else None,
            "input_tokens": call["input_tokens"] if call else None,
            "output_tokens": call["output_tokens"] if call else None}


def _detail(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


def generate_answer(question: str, intent: str, entities: dict, context, model: str, style: str = "zero",
                    version: str | None = None, retries: int = 5, follow_up_of: str | None = None) -> dict:
    """Grounded answer for one model. No rows -> the no-data message and NO model call. Never raises.
    `retries`: rate-limit retries (evaluation keeps 5; the app should pass 1 or 2 so a failure shows fast).
    `follow_up_of`: the earlier question, when `question` is only the user's follow-up message (see build_answer_prompt)."""
    rows = _rows_of(context)
    if not rows:
        msg = context.get("message") if isinstance(context, dict) and context.get("message") else NO_DATA_MESSAGE
        return _result(model, "", "no_data", msg, version=version)
    prompt = build_answer_prompt(question, intent, entities, context, style, version, follow_up_of)
    try:
        call = _call(prompt, model, retries=retries)
        return _result(model, prompt, "success", call["text"], call, version=version)
    except Exception as exc:                                      # noqa: BLE001
        return _result(model, prompt, "error", fallback_answer(context), error=API_ERROR, detail=_detail(exc), version=version)


def _safe_explanation_fallback(fallback, ctx) -> str:
    """The fallback runs inside an except block: it must never raise, whatever shape ctx has."""
    for fn in (fallback, _local_explanation_fallback):
        try:
            return fn(ctx)
        except Exception:                                         # noqa: BLE001
            continue
    return "The model's estimate could not be explained from the data available."


def generate_answers(question: str, intent: str, entities: dict, context, models: list[str], style: str = "zero",
                     version: str | None = None, retries: int = 2, follow_up_of: str | None = None) -> list[dict]:
    """Answer the same question with several models IN PARALLEL (same prompt, same context). Results keep the order
    of `models`. Never raises. Default retries=2 so the app reports a failure quickly."""
    from concurrent.futures import ThreadPoolExecutor
    models = list(models)
    if not models:
        return []
    def one(m):
        try:
            return generate_answer(question, intent, entities, context, m, style, version, retries, follow_up_of)
        except Exception as exc:                                  # noqa: BLE001  belt and braces
            return _result(m, "", "error", fallback_answer(context), error=API_ERROR, detail=_detail(exc), version=version)
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        return list(pool.map(one, models))


def explain_prediction(ctx: dict, model: str, style: str = "zero", version: str | None = None, retries: int = 5) -> dict:
    """Plain-language explanation of one podium prediction. `ctx` comes from predictor.explanation_context().

    Uses predictor.build_explanation_prompt / fallback_explanation when the predictor module is available
    (Part 2); otherwise a local prompt of the same shape so this layer works on its own.
    """
    examples = FEW_SHOT_EXPLANATION if style == "few" else ""
    try:
        from src.predictor import build_explanation_prompt, fallback_explanation
        prompt = build_explanation_prompt(ctx, examples)
        fallback = fallback_explanation
    except Exception:                                             # noqa: BLE001
        prompt = _local_explanation_prompt(ctx, examples)
        fallback = _local_explanation_fallback
    if (version or PROMPT_VERSION) == "v2":
        prompt += "\n\n" + EXPLANATION_RULES_V2
    try:
        call = _call(prompt, model, max_tokens=1500, retries=retries)
        return _result(model, prompt, "success", call["text"], call, version=version)
    except Exception as exc:                                      # noqa: BLE001
        return _result(model, prompt, "error", _safe_explanation_fallback(fallback, ctx), error=API_ERROR, detail=_detail(exc), version=version)


# ---- minimal local equivalents (used only until Part 2's predictor module is merged) -----------------------
_EXPL_PERSONA = ("You are a Formula 1 race analyst who explains a statistical model's podium estimate to a fan who "
                 "does not know machine learning. You are careful and never overstate what the model knows.")
_EXPL_TASK = """Explain the estimate in one or two short paragraphs, using ONLY the context above.
- State the podium probability and whether it is above or below the decision threshold.
- Say which features pushed the probability UP and which pushed it DOWN, and by roughly how many percentage points.
- Use everyday Formula 1 words, not variable names.
- A contribution only shows what the model relies on. NEVER say a feature caused, made or led to a podium or a miss.
- Mention a knowledge-graph fact only if it is listed, quoting its numbers exactly and its period. If none are listed, invent none.
- Do not invent any feature, value, name or number. Say that this is a statistical estimate, not a forecast."""


def _local_explanation_prompt(ctx: dict, examples: str = "") -> str:
    context = json.dumps(ctx, indent=1, ensure_ascii=False, default=str)
    return (f"PERSONA\n{_EXPL_PERSONA}\n\nCONTEXT\n{context}\n\n"
            + (f"EXAMPLES\n{examples}\n\n" if examples else "") + f"TASK\n{_EXPL_TASK}")


def _local_explanation_fallback(ctx: dict) -> str:
    prob, thr = ctx.get("probability_percent"), ctx.get("threshold_percent")
    side = "above" if isinstance(prob, (int, float)) and isinstance(thr, (int, float)) and prob >= thr else "below"
    parts = [f"The model puts {ctx.get('driver') or 'the driver'}'s podium chance at {ctx.get('probability_percent')} %, "
             f"which is {side} its {ctx.get('threshold_percent')} % cut-off (call: {ctx.get('predicted')})."]
    for key, word in (("pushed_up", "up"), ("pushed_down", "down")):
        items = ctx.get(key) or []
        if items:
            parts.append(f"Pushed {word}: " + "; ".join(f"{x.get('label') or x.get('feature')} ({x.get('value')}), {x.get('points')} points" for x in items) + ".")
    parts.append("These show what the model relies on, not what decides a podium. It is a statistical estimate.")
    return " ".join(parts)
