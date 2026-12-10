"""Chat pipeline: Member 1 preprocessing -> Member 2/3 retrieval -> model answers."""
import re

import streamlit as st

from src.preprocess import preprocess, apply_cache

from src.retrieval import NO_DATA_MESSAGE, MissingParameter, select_template
from src.templates import TEMPLATES
from src.catalog import find_races

from src.safe_backend import (
    safe_retrieve_context,
    safe_generate_answers
)

from src.logger import logger
from src.turn_log import log_answers, log_turn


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


# Words that are part of an official name but rarely typed by the user
# ("Silverstone Circuit" -> "Silverstone", "Red Bull Racing" -> "Red Bull").
_GENERIC_WORDS = {"circuit", "grand", "prix", "gp", "autodromo", "autódromo", "international", "racing", "team",
                  "scuderia", "formula", "f1", "de", "di", "da", "del", "the", "of"}


def _label_variants(label):
    """Ways the user may have written a stored name, longest first.

    'Silverstone Circuit' -> ['Silverstone Circuit', 'Silverstone']
    'Red Bull Racing'     -> ['Red Bull Racing', 'Red Bull', 'Bull']
    'Lewis Hamilton'      -> ['Lewis Hamilton', 'Hamilton', 'Lewis']"""

    label = str(label)
    words = re.findall(r"[\w'-]+", label)
    core = [w for w in words if w.lower() not in _GENERIC_WORDS]
    variants = [label, " ".join(core)]
    variants += sorted((w for w in core if len(w) > 3), key=len, reverse=True)

    return [v for v in dict.fromkeys(variants) if v]


def _replace_word(text, old, new):
    """Replace a whole word or phrase, case-insensitive. Returns (text, replaced?)."""

    pattern = re.compile(r"\b" + re.escape(str(old)) + r"\b", re.IGNORECASE)
    result, count = pattern.subn(lambda _: str(new), text, count=1)
    return result, count > 0


def _rewrite_follow_up(previous, request):
    """'How many races did Hamilton win in 2021?' + 'and in 2020'
    -> ('How many races did Hamilton win in 2020?', False)

    Each value that changed is swapped into the earlier question, trying the
    full stored name first, then the shorter ways a user writes it
    ("Silverstone" for "Silverstone Circuit"). Returns (text, unplaced):
    unplaced is True when some changed value could not be put into the
    earlier wording (e.g. a slot the earlier question did not have)."""

    text = previous["text"]
    old_entities = previous["entities"]
    old_names = previous["names"]
    unplaced = False

    for slot, value in request["entities"].items():

        old_value = old_entities.get(slot)

        if value is None or value == old_value:
            continue

        if old_value is None:
            unplaced = True
            continue

        new_label = request["names"].get(slot, value)
        old_label = old_names.get(slot, old_value)

        done = False

        for variant in _label_variants(old_label):
            text, done = _replace_word(text, variant, new_label)
            if done:
                break

        unplaced = unplaced or not done

    return text, unplaced


def rewrite_follow_up(previous, request):
    """Same as _rewrite_follow_up, but when a value cannot be placed the
    follow-up is appended so no information is lost (used for retrieval)."""

    text, unplaced = _rewrite_follow_up(previous, request)

    if unplaced:
        text = f"{text} Follow-up: {request['message']}"

    return text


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

    _log(request, response)

    return response


def _log(request, response):
    """Member 3's turn log (logs/turns.jsonl): one line per model answer, one line for other turns."""

    entities = {key: value for key, value in request["entities"].items() if value is not None}
    retrieval = response.get("retrieval") or {}
    retrieval = {
        "template": retrieval.get("template"),
        "cypher": retrieval.get("cypher"),
        "params": retrieval.get("parameters"),
        "rows": retrieval.get("results")
    }
    session_id = st.session_state.get("session_id")

    if response.get("answers"):
        log_answers(request["message"], request["intent"], entities, retrieval,
                    response["answers"], session_id=session_id, turn_type="qa")
        return

    log_turn({
        "session_id": session_id,
        # refusal | rephrase | clarification | no_data | error
        "turn_type": {"out_of_scope": "refusal", "empty_results": "no_data"}.get(response["status"], response["status"]),
        "message": request["message"],
        "intent": request["intent"],
        "entities": entities,
        **retrieval,
        "answer": response.get("message"),
        "status": response["status"]
    })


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

    # A follow-up ("And in 2019?") is rewritten into the earlier question
    # with the new values, so the same template is chosen and the models
    # are asked one clear question.
    text = request["message"]
    previous = st.session_state.get("last_question")

    stored_text = text         # what the next follow-up will be rewritten from
    model_question = None      # None = the models get `text`
    follow_up_of = None

    if pre["route"] == "follow_up" and isinstance(previous, dict):
        text, unplaced = _rewrite_follow_up(previous, request)
        stored_text = text

        if unplaced:
            # A new value could not be folded into the earlier wording. Retrieval still gets both
            # sentences, but the models get only the latest message plus the earlier question,
            # so they do not see two conflicting questions at once.
            text = f"{text} Follow-up: {request['message']}"
            model_question = request["message"]
            follow_up_of = previous["text"]

    st.session_state.last_question = {
        "text": stored_text,
        "entities": dict(entities),
        "names": dict(request["names"])
    }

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

    answers = safe_generate_answers(
        model_question or text,
        intent,
        shown_entities,
        retrieval,
        models,
        follow_up_of=follow_up_of
    )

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


