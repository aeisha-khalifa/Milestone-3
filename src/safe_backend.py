"""Error-safe wrappers around the real backend (Member 1-3 code) for the Streamlit app.

Retrieval  -> src.retrieval (Cypher templates over Neo4j)
Prediction -> src.predictor (saved Milestone 1 model, SHAP, LIME, graph facts)
Answers    -> src.mock_backend.generate_answer  (placeholder until the LLM layer exists)
"""
from time import perf_counter

from src.logger import logger
from src.mock_backend import generate_answer
from src.retrieval import MissingParameter, NoTemplate, retrieve
from src import predictor


def _to_trace(res):
    """Rahma's run_template() output -> the shape the response renderer and graph renderer use."""

    graph = res.get("graph") or {}

    def node_key(label, node_id):
        # graphviz treats ':' as a port separator, so use '_'
        return f"{label}_{node_id}"

    nodes = [
        {
            "id": node_key(n["label"], n["id"]),
            "label": n["label"],
            "name": n["name"] if n["name"] is not None else str(n["id"]),
            "detail": n.get("detail")
        }
        for n in graph.get("nodes", [])
    ]

    edges = [
        {
            "source": e["source"].replace(":", "_", 1),
            "target": e["target"].replace(":", "_", 1),
            "relationship": e["type"]
        }
        for e in graph.get("edges", [])
    ]

    return {
        "template": res["template"],
        "description": res["description"],
        "scope": res["scope"],
        "cypher": res["cypher"].strip(),
        "parameters": res["params"],
        "results": res["rows"],
        "nodes": nodes,
        "edges": edges,
        "is_mock": False
    }


def safe_retrieve_context(intent, question, entities):
    """Returns the retrieval trace, or None if the knowledge base failed.

    MissingParameter is NOT swallowed: the pipeline turns it into a clarification question.
    """

    start = perf_counter()

    try:

        logger.info("Starting retrieval | Intent: %s", intent)

        result = _to_trace(retrieve(intent, question, entities))

        logger.info(
            "Retrieval completed in %.3f seconds | Template: %s | Rows: %d",
            perf_counter() - start,
            result["template"],
            len(result["results"])
        )

        return result

    except MissingParameter:

        raise

    except NoTemplate:

        logger.exception("No retrieval template for intent %s", intent)

        return None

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


def safe_prefill(entities):
    """Chat entities -> prediction form values (predictor.prefill). None on failure."""

    try:

        return predictor.prefill(entities)

    except Exception:

        logger.exception("Prediction prefill failed")

        return None


def safe_run_prediction(values, context):
    """Returns (result, errors).

    errors is a list of user-facing messages (invalid input or service failure); result is None then.
    """

    start = perf_counter()

    try:

        logger.info("Starting podium prediction")

        result = predictor.run_prediction(values, context)

        logger.info(
            "Prediction completed in %.3f seconds | p=%.3f",
            perf_counter() - start,
            result["prediction"]["probability"]
        )

        return result, []

    except predictor.InvalidFeatures as exc:

        logger.info("Prediction input refused: %s", exc)

        return None, exc.errors

    except Exception:

        logger.exception("Prediction failed")

        return None, [
            "The prediction service is temporarily unavailable. "
            "Please try again."
        ]
