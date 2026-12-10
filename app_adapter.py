"""Full-pipeline hook for the question-answering test set:

    python -m evaluation.run_qa --pipeline app_adapter:answer_turn

Runs one message through the same stages as the Streamlit chat, without Streamlit:
preprocess -> apply_cache -> retrieve. The test set gives the session cache flat
({"intent": ..., "driver_id": ..., "year": ...}); it is converted to and from the
preprocessing cache here.
"""
from src.preprocess import apply_cache, empty_cache, preprocess
from src.pipeline import race_ambiguity
from src.retrieval import MissingParameter, retrieve


def _to_cache(flat):

    cache = empty_cache()

    cache["intent"] = flat.get("intent")

    for key, value in flat.items():
        if key in cache["entities"]:
            cache["entities"][key] = value

    return cache


def _to_flat(cache):

    flat = {
        key: value
        for key, value in cache["entities"].items()
        if value is not None
    }

    if cache["intent"]:
        flat = {"intent": cache["intent"], **flat}

    return flat


def answer_turn(message, cache):

    pre = preprocess(message)
    request, new_cache = apply_cache(pre, _to_cache(cache or {}))

    route = request["route"]

    obs = {
        "intent": request["intent"],
        "entities": dict(request["entities"]),
        "cache": _to_flat(new_cache)
    }

    if route in ("out_of_scope", "rephrase"):

        obs["out_of_scope"] = route == "out_of_scope"

        if route == "rephrase":
            obs["clarification"] = {"type": "rephrase", "options": []}

        return obs

    if route == "clarify":

        ambiguity = request["ambiguous"][0]

        obs["clarification"] = {
            "type": "ambiguous",
            "options": [c["label"] for c in ambiguity["candidates"]]
        }

        return obs

    if route == "predict":
        return obs

    ambiguity = race_ambiguity(request["intent"], message, request["entities"])

    if ambiguity is not None:

        obs["clarification"] = {
            "type": "ambiguous",
            "options": [c["label"] for c in ambiguity["candidates"]]
        }

        return obs

    try:

        result = retrieve(request["intent"], message, request["entities"])

    except MissingParameter as exc:

        obs["clarification"] = {"type": "missing", "options": exc.missing}

        return obs

    obs["result"] = result
    obs["template"] = result["template"]

    return obs
