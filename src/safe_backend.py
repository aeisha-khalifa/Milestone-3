"""Error-safe wrappers around the real backend (Member 1-3 code) for the Streamlit app.

Retrieval  -> src.retrieval (Cypher templates over Neo4j)
Prediction -> src.predictor (saved Milestone 1 model, SHAP, LIME, graph facts)
Answers    -> src.llm (Groq models; grounded answers and prediction explanations)
"""
from time import perf_counter

from src.logger import logger
from src import llm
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


def _llm_context(retrieval):
    """Renderer trace -> the retrieval dict shape Member 3's llm module expects."""

    return {
        "template": retrieval.get("template"),
        "description": retrieval.get("description"),
        "scope": retrieval.get("scope"),
        "cypher": retrieval.get("cypher"),
        "params": retrieval.get("parameters"),
        "rows": retrieval.get("results") or []
    }


def safe_generate_answers(question, intent, entities, retrieval, models, follow_up_of=None):
    """Grounded answers from every selected model, in parallel (Member 3: llm.generate_answers).

    On an API failure a result has error == "API connection error" and answer == plain reading of the rows.
    Never raises.
    """

    start = perf_counter()

    try:

        results = llm.generate_answers(
            question, intent, entities, _llm_context(retrieval), models, style="zero", follow_up_of=follow_up_of
        )

    except Exception as exc:

        logger.exception("LLM layer failed")

        results = [
            {
                "model": model, "status": "error", "error": llm.API_ERROR,
                "error_detail": f"{type(exc).__name__}: {exc}",
                "answer": llm.fallback_answer(_llm_context(retrieval)),
                "prompt": None, "latency": None, "input_tokens": None, "output_tokens": None
            }
            for model in models
        ]

    for r in results:
        if r.get("status") == "error":
            logger.warning("%s failed: %s", r.get("model"), r.get("error_detail"))

    logger.info("Answers from %s in %.3f seconds", ", ".join(models), perf_counter() - start)

    return results


def safe_explain_prediction(result, model):
    """LLM explanation of a podium prediction. Same result shape as an answer. Never raises."""

    try:

        return llm.explain_prediction(predictor.explanation_context(result), model, style="zero", retries=2)

    except Exception as exc:

        logger.exception("Prediction explanation failed")

        try:
            fallback = predictor.fallback_explanation(predictor.explanation_context(result))
        except Exception:
            fallback = "The model's estimate could not be explained from the data available."

        return {
            "model": model, "status": "error", "error": llm.API_ERROR,
            "error_detail": f"{type(exc).__name__}: {exc}", "answer": fallback,
            "prompt": None, "latency": None, "input_tokens": None, "output_tokens": None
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
