"""Chat pipeline: Member 1 preprocessing -> Member 2/3 retrieval -> model answers."""
import streamlit as st

from src.preprocess import preprocess, apply_cache

from src.retrieval import NO_DATA_MESSAGE, MissingParameter, select_template
from src.templates import TEMPLATES
from src.catalog import find_races

from src.safe_backend import (
    safe_retrieve_context,
    safe_generate_answer
)

from src.logger import logger, log_turn


def race_ambiguity(intent, text, entities):
    """Two races at one circuit in one season (e.g. Silverstone 2020: British GP and
    70th Anniversary GP). For a race-level template the user must pick one, so this
    returns an ambiguity entry in the same shape as Member 1's; otherwise None."""

    year = entities.get("year")
    circuit_id = entities.get("circuit_id")

    if not (year and circuit_id) or entities.get("gp_name"):
        return None

    try:

        template = TEMPLATES[select_template(intent, text, entities)]

        if ("gp_name", "circuit_id") not in template.require_any:
            return None

        races = find_races(int(year), None, int(circuit_id))

    except Exception:

        return None

    if len(races) < 2:
        return None

    candidates = [
        {"id": r["name"], "label": f"{r['name']} ({r['race_date']})"}
        for r in races
    ]

    return {
        "slot": "gp_name",
        "mention": f"{year} race at this circuit",
        "kind": "race",
        "candidates": candidates,
        "question": (
            f"There were {len(races)} races at that circuit in {year}. Which one do you mean: "
            + " or ".join(c["label"] for c in candidates)
            + "?"
        )
    }


def process_question(question, models):

    pre = preprocess(question)

    request, cache = apply_cache(
        pre,
        st.session_state.cache
    )

    st.session_state.cache = cache

    st.session_state.last_intent = cache["intent"]

    st.session_state.entity_cache = {
        key: value
        for key, value in cache["entities"].items()
        if value is not None
    }

    logger.info(
        "Preprocessing completed | Intent: %s | Route: %s | Timing: %s",
        request["intent"],
        request["route"],
        request["timing_ms"]
    )

    return route_request(request, pre, models)


def route_request(request, pre, models):
    """Route one turn and write it to the per-turn log."""

    response = _route_request(request, pre, models)

    retrieval = response.get("retrieval") or {}

    log_turn({
        "kind": "chat",
        "message": request["message"],
        "route": request["route"],
        "intent": request["intent"],
        "entities": {
            key: value
            for key, value in request["entities"].items()
            if value is not None
        },
        "names": request["names"],
        "filled_from_cache": request.get("filled_from_cache", []),
        "status": response["status"],
        "response_message": response.get("message"),
        "template": retrieval.get("template"),
        "cypher": retrieval.get("cypher"),
        "parameters": retrieval.get("parameters"),
        "results": retrieval.get("results"),
        "answers": [
            {
                "model": a.get("model"),
                "prompt": a.get("prompt"),
                "answer": a.get("answer"),
                "status": a.get("status"),
                "latency": a.get("latency"),
                "input_tokens": a.get("input_tokens"),
                "output_tokens": a.get("output_tokens")
            }
            for a in response.get("answers", [])
        ],
        "preprocessing_ms": request.get("timing_ms")
    })

    return response


def _route_request(request, pre, models):

    route = request["route"]

    # ==============================
    # OUT OF SCOPE / REPHRASE
    # ==============================

    if route in ("out_of_scope", "rephrase"):

        st.session_state.pending_clarification = None

        return {
            "status": route,
            "message": request["user_message"]
        }

    # ==============================
    # CLARIFICATION
    # ==============================

    if route == "clarify":

        st.session_state.pending_clarification = {
            "pre": pre,
            "request": request,
            "models": models,
            "chosen": {}
        }

        return {
            "status": "clarification",
            "message": request["user_message"],
            "candidates": request["ambiguous"][0]["candidates"]
        }

    st.session_state.pending_clarification = None

    # ==============================
    # PODIUM PREDICTION
    # ==============================

    if route == "predict":

        return {
            "status": "prediction",
            "intent": request["intent"],
            "entities": {
                **request["entities"],
                "driver": request["names"].get("driver_id"),
                "circuit": request["names"].get("circuit_id")
            }
        }

    # ==============================
    # RETRIEVAL
    # ==============================

    intent = request["intent"]
    entities = request["entities"]

    # A follow-up ("And in 2019?") keeps the earlier question's
    # wording so the same template is chosen.
    text = request["message"]

    if pre["route"] == "follow_up" and st.session_state.get("last_question"):
        text = st.session_state.last_question + " " + text

    st.session_state.last_question = text

    # Two races at one circuit in a season: ask which one
    ambiguity = race_ambiguity(intent, text, entities)

    if ambiguity is not None:

        request = {
            **request,
            "route": "clarify",
            "ambiguous": [ambiguity],
            "user_message": ambiguity["question"]
        }

        st.session_state.pending_clarification = {
            "pre": pre,
            "request": request,
            "models": models,
            "chosen": {}
        }

        logger.info("Clarification required | Ambiguous race")

        return {
            "status": "clarification",
            "message": ambiguity["question"],
            "candidates": ambiguity["candidates"]
        }

    try:

        retrieval = safe_retrieve_context(
            intent,
            text,
            entities
        )

    except MissingParameter as exc:

        logger.info(
            "Clarification required | Missing: %s",
            exc.missing
        )

        return {
            "status": "clarification",
            "message": (
                "To answer that I need the "
                + " and the ".join(exc.entity_types)
                + ". Could you tell me?"
            )
        }

    if retrieval is None:

        return {
            "status": "error",
            "message": (
                "The knowledge base is temporarily "
                "unavailable. Please try again."
            )
        }

    # Readable names instead of IDs for display and the models
    shown_entities = {
        key: request["names"].get(key, value)
        for key, value in entities.items()
        if value is not None
    }

    if not retrieval["results"]:

        logger.warning("Retrieval returned no results")

        return {
            "status": "empty_results",
            "message": NO_DATA_MESSAGE,
            "intent": intent,
            "entities": shown_entities,
            "cached": request.get("filled_from_cache", []),
            "retrieval": retrieval
        }

    answers = [
        safe_generate_answer(
            text,
            intent,
            shown_entities,
            retrieval["results"],
            model
        )
        for model in models
    ]

    return {
        "status": "success",
        "intent": intent,
        "entities": shown_entities,
        "cached": request.get("filled_from_cache", []),
        "answers": answers,
        "retrieval": retrieval
    }


def resolve_clarification(candidate_id):

    pending = st.session_state.pending_clarification

    if pending is None:
        return {
            "status": "error",
            "message": "No pending clarification."
        }

    pre = pending["pre"].copy()
    pre["names"] = pre["names"].copy()

    models = pending["models"]

    ambiguity = pending["request"]["ambiguous"][0]
    slot = ambiguity["slot"]

    # Find the selected candidate
    candidate = next(
        (
            c for c in ambiguity["candidates"]
            if c["id"] == candidate_id
        ),
        None
    )

    if candidate is None:
        return {
            "status": "error",
            "message": "Invalid clarification option."
        }

    # Preserve the readable entity name
    name = candidate["label"].split(" (")[0]
    pre["names"][slot] = name

    chosen = pending.get("chosen", {}).copy()
    chosen[slot] = candidate_id

    request, cache = apply_cache(
        pre,
        st.session_state.cache,
        chosen=chosen
    )

    st.session_state.cache = cache
    st.session_state.last_intent = cache["intent"]

    st.session_state.entity_cache = {
        key: value
        for key, value in cache["entities"].items()
        if value is not None
    }

    response = route_request(request, pre, models)

    if st.session_state.pending_clarification is not None:
        st.session_state.pending_clarification["chosen"] = chosen

    logger.info(
        "Clarification resolved | Slot: %s | ID: %s | Name: %s",
        slot,
        candidate_id,
        name
    )

    return response


