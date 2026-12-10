
import logging
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

LOG_DIR.mkdir(exist_ok=True)


logger = logging.getLogger("f1_assistant")

logger.setLevel(logging.INFO)

logger.propagate = False


if not logger.handlers:

    file_handler = logging.FileHandler(
        LOG_DIR / "app.log",
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)


# ==============================
# PER-TURN LOG (logs/turns.jsonl)
# ==============================
# One JSON line per chat turn or prediction: message, intent, entities,
# template, Cypher, retrieved results, prompt, answer, model, latency
# and token counts (brief, Section 3.b).

import json
from datetime import datetime


TURN_LOG = LOG_DIR / "turns.jsonl"


def log_turn(record):

    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}

    try:

        with open(TURN_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    except Exception:

        logger.exception("Could not write the turn log")

    logger.info(
        "Turn logged | Kind: %s | Intent: %s | Status: %s",
        record.get("kind"),
        record.get("intent"),
        record.get("status")
    )
