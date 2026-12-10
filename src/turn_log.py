"""Structured turn log (brief, section 3): one JSON line per language-model answer.

Every turn records: the user message, the intent, the entities, the template, the Cypher (and its parameters), the
retrieved results, the prompt, the answer, the model, the latency and the token counts. When two models answer the
same question, the pipeline calls log_answers() once and each model gets its own line (same retrieval, own answer).

The file is logs/turns.jsonl (git-ignored). Logging must never break the app, so every function swallows I/O errors.

    from src.turn_log import log_answers
    log_answers(message, intent, entities, retrieval, [result_model_a, result_model_b], session_id="s1")

`retrieval` is the dict from retrieval.retrieve(); `results` are the dicts returned by llm.generate_answer().
For turns without a model call (clarification, refusal, empty result) use log_turn() with turn_type set.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(os.getenv("TURN_LOG_PATH") or Path(__file__).resolve().parent.parent / "logs" / "turns.jsonl")
MAX_ROWS_LOGGED = 50
_lock = threading.Lock()

FIELDS = ("timestamp", "session_id", "turn_type", "message", "intent", "entities", "template", "cypher", "params",
          "rows", "prompt", "prompt_version", "answer", "model", "status", "error", "error_detail",
          "latency_s", "input_tokens", "output_tokens")


def log_turn(record: dict, path: Path | None = None) -> bool:
    """Append one record (missing fields are written as null). Returns True if it was written."""
    try:
        row = {k: record.get(k) for k in FIELDS}
        row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = row.get("rows")
        if isinstance(rows, list) and len(rows) > MAX_ROWS_LOGGED:
            row["rows"] = rows[:MAX_ROWS_LOGGED]
            row["rows_truncated_from"] = len(rows)
        target = Path(path or LOG_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, default=str)
        with _lock, open(target, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return True
    except Exception:                                             # noqa: BLE001  logging must never break the app
        return False


def log_answers(message: str, intent: str, entities: dict, retrieval: dict | None, results: list[dict],
                session_id: str | None = None, turn_type: str = "qa", path: Path | None = None) -> int:
    """Log one line per model answer for the same question and retrieval. Returns how many lines were written."""
    retrieval = retrieval or {}
    written = 0
    for res in results or [{}]:
        written += log_turn({
            "session_id": session_id, "turn_type": turn_type, "message": message, "intent": intent,
            "entities": entities, "template": retrieval.get("template"), "cypher": retrieval.get("cypher"),
            "params": retrieval.get("params"), "rows": retrieval.get("rows"), "prompt": res.get("prompt"),
            "prompt_version": res.get("prompt_version"), "answer": res.get("answer"), "model": res.get("model"),
            "status": res.get("status"), "error": res.get("error"), "error_detail": res.get("error_detail"),
            "latency_s": res.get("latency"), "input_tokens": res.get("input_tokens"),
            "output_tokens": res.get("output_tokens")}, path)
    return written


def read_turns(path: Path | None = None) -> list[dict]:
    """Read the log back (used by tests and by the report)."""
    target = Path(path or LOG_PATH)
    if not target.exists():
        return []
    return [json.loads(line) for line in open(target, encoding="utf-8") if line.strip()]
