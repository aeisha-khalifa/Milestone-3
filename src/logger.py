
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

