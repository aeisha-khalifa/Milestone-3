
import streamlit as st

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

    intent = classify_intent(question)

    # Out-of-scope question
    if intent == "out_of_scope":

        return {
            "status": "out_of_scope",
            "message": (
                "I do not have the knowledge "
                "to answer this question."
            )
        }

    # Pending clarification
    if st.session_state.pending_clarification is not None:

        return handle_clarification(question, models)

    # Extract entities
    new_entities = extract_entities(question)

    # Reuse previous intent
    if intent is None:
        intent = st.session_state.last_intent

    if intent is None:

        return clarification_response(
            "Could you rephrase your Formula 1 question?"
        )

    # Merge cached and new entities
    entities = st.session_state.entity_cache.copy()
    entities.update(new_entities)

    # Detect ambiguity
    ambiguous = detect_ambiguity(question)

    if ambiguous:

        entities.pop("driver", None)

        st.session_state.pending_clarification = {
            "question": question,
            "intent": intent,
            "entities": entities,
            "missing_slot": "driver",
            "options": ambiguous
        }

        return clarification_response(
            "Do you mean "
            + " or ".join(ambiguous)
            + "?"
        )

    return complete_request(
        question,
        intent,
        entities,
        models
    )
