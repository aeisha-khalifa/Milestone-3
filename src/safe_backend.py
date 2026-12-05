
from time import perf_counter

from src.logger import logger

from src.mock_backend import (
    retrieve_context,
    generate_answer,
    predict_podium
)


def safe_retrieve_context(intent, entities):

    start = perf_counter()

    try:

        logger.info(
            "Starting retrieval | Intent: %s",
            intent
        )

        result = retrieve_context(
            intent,
            entities
        )

        required_keys = {
            "cypher",
            "parameters",
            "results",
            "nodes",
            "edges"
        }

        if not isinstance(result, dict):
            raise ValueError(
                "Invalid retrieval response"
            )

        if not required_keys.issubset(result):
            raise ValueError(
                "Missing retrieval fields"
            )

        elapsed = perf_counter() - start

        logger.info(
            "Retrieval completed in %.3f seconds",
            elapsed
        )

        return result

    except Exception:

        logger.exception("Retrieval failed")

        return None


def safe_generate_answer(
    question,
    intent,
    entities,
    context,
    model
):

    start = perf_counter()

    try:

        logger.info(
            "Generating answer | Model: %s",
            model
        )

        result = generate_answer(
            question,
            intent,
            entities,
            context,
            model
        )

        if not isinstance(result, dict):
            raise ValueError(
                "Invalid model response"
            )

        if not isinstance(result.get("answer"), str):
            raise ValueError(
                "Missing or invalid model answer"
            )

        elapsed = perf_counter() - start

        result["model"] = model
        result["latency"] = round(elapsed, 3)
        result["status"] = "success"

        result.setdefault("input_tokens", None)
        result.setdefault("output_tokens", None)

        logger.info(
            "%s completed in %.3f seconds",
            model,
            elapsed
        )

        return result

    except Exception:

        logger.exception(
            "Model generation failed | Model: %s",
            model
        )

        return {
            "model": model,
            "status": "error",
            "answer": (
                "This model is temporarily unavailable. "
                "Please try again."
            ),
            "latency": None,
            "input_tokens": None,
            "output_tokens": None
        }


def safe_predict_podium(driver, circuit, year):

    try:

        logger.info("Starting podium prediction")

        result = predict_podium(
            driver,
            circuit,
            year
        )

        if not isinstance(result, dict):
            raise ValueError(
                "Invalid prediction response"
            )

        required_keys = {
            "driver",
            "circuit",
            "year",
            "prediction",
            "probability"
        }

        if not required_keys.issubset(result):
            raise ValueError(
                "Missing prediction fields"
            )

        probability = result["probability"]

        if not 0 <= probability <= 1:
            raise ValueError(
                "Invalid prediction probability"
            )

        if result["prediction"] not in [
            "Podium",
            "Non-Podium"
        ]:
            raise ValueError(
                "Invalid prediction label"
            )

        logger.info(
            "Prediction completed successfully"
        )

        return result

    except Exception:

        logger.exception("Prediction failed")

        return None
