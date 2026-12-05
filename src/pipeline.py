
import streamlit as st
from src.preprocess import preprocess, apply_cache

from src.mock_backend import (
    extract_entities,
    classify_intent,
    detect_ambiguity
)

from src.safe_backend import (
    safe_retrieve_context,
    safe_generate_answer
)

from src.logger import logger


REQUIRED_ENTITIES = {
    "driver_wins": ["driver", "year"],
    "driver_points": ["driver", "year"],
    "podium_prediction": ["driver", "circuit", "year"]
}


CLARIFICATION_QUESTIONS = {
    "driver": "Which driver are you asking about?",
    "year": "Which season are you asking about?",
    "circuit": "Which circuit are you asking about?"
}


def clarification_response(message):

    return {
        "status": "clarification",
        "message": message
    }





def complete_request(question, intent, entities, models):

    required = REQUIRED_ENTITIES.get(intent, [])

    for slot in required:

        if entities.get(slot) is None:

            st.session_state.pending_clarification = {
                "question": question,
                "intent": intent,
                "entities": entities.copy(),
                "missing_slot": slot,
                "options": []
            }

            logger.info(
                "Clarification required | Missing: %s",
                slot
            )

            return clarification_response(
                CLARIFICATION_QUESTIONS[slot]
            )

    st.session_state.entity_cache = entities.copy()
    st.session_state.last_intent = intent
    st.session_state.pending_clarification = None

    logger.info(
        "Request resolved | Intent: %s",
        intent
    )

    # Prediction routing
    if intent == "podium_prediction":

        logger.info("Routing to prediction page")

        return {
            "status": "prediction",
            "message": "Prediction request detected.",
            "intent": intent,
            "entities": entities.copy()
        }

    # Safe retrieval
    retrieval = safe_retrieve_context(
        intent,
        entities
    )

    # Retrieval failure
    if retrieval is None:

        return {
            "status": "error",
            "message": (
                "The knowledge base is temporarily "
                "unavailable. Please try again."
            )
        }

    # Empty results
    if not retrieval["results"]:

        logger.warning("Retrieval returned no results")

        return {
            "status": "empty_results",
            "message": (
                "No matching information was found "
                "in the knowledge base."
            ),
            "intent": intent,
            "entities": entities.copy(),
            "retrieval": retrieval
        }

    # Safe model generation
    answers = []

    for model in models:

        result = safe_generate_answer(
            question,
            intent,
            entities,
            retrieval["results"],
            model
        )

        answers.append(result)

    return {
        "status": "success",
        "intent": intent,
        "entities": entities.copy(),
        "answers": answers,
        "retrieval": retrieval
    }


def handle_clarification(question, models):

    pending = st.session_state.pending_clarification

    slot = pending["missing_slot"]
    options = pending["options"]

    entities = pending["entities"].copy()
    intent = pending["intent"]
    original_question = pending["question"]

    # Ambiguous entity
    if options:

        matches = [
            option for option in options
            if question.strip().lower() in [
                option.lower(),
                option.split()[0].lower()
            ]
        ]

        if len(matches) != 1:

            return clarification_response(
                "Please choose one of the following: "
                + " or ".join(options)
            )

        entities[slot] = matches[0]

    # Missing entity
    else:

        new_entities = extract_entities(question)

        if slot == "driver":

            ambiguous = detect_ambiguity(question)

            if ambiguous:

                pending["options"] = ambiguous

                return clarification_response(
                    "Do you mean "
                    + " or ".join(ambiguous)
                    + "?"
                )

        if slot not in new_entities:

            return clarification_response(
                CLARIFICATION_QUESTIONS[slot]
            )

        entities.update(new_entities)

    return complete_request(
        original_question,
        intent,
        entities,
        models
    )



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
    # RETRIEVAL (TEMPORARY TEST)
    # ==============================

    
    return {
        "status": "preprocessing_test",
        "message": "Preprocessing completed successfully.",
        "intent": request["intent"],
        "entities": request["entities"],
        "preprocessing": {
            "route": request["route"],
            "intent": request["intent"],
            "entities": request["entities"],
            "names": request["names"],
            "classification": request["classification"],
            "filled_from_cache": request["filled_from_cache"],
            "timing_ms": request["timing_ms"],
            "notes": request["notes"]
        }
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


