
import streamlit as st

from src import llm

from src.session_manager import (
    initialize_session,
    clear_session,
    add_message
)

from src.pipeline import (
    process_question,
    resolve_clarification
)

from src.response_renderer import render_response
from src.prediction_view import render_prediction_view
from src.logger import logger
from src.theme import apply_styles, chips, hero, intent_label, label


st.set_page_config(
    page_title="F1 Intelligence Assistant",
    page_icon="🏎️",
    layout="wide"
)

initialize_session()

apply_styles()


# ==============================
# RESPONSE HANDLING
# ==============================

def handle_response(response):

    if response["status"] == "prediction":

        st.session_state.prediction_prefill = (
            response["entities"].copy()
        )

        st.session_state.prediction_result = None

        response["message"] = (
            "Opening the Podium Prediction page "
            "with your selected driver, circuit "
            "and year."
        )

        add_message("assistant", response)

        st.session_state.redirect_to_prediction = True

        st.rerun()

    add_message("assistant", response)


# ==============================
# AUTOMATIC NAVIGATION
# ==============================

if st.session_state.redirect_to_prediction:

    st.session_state.navigation = "Podium Prediction"

    st.session_state.redirect_to_prediction = False


st.sidebar.markdown(
    '<div class="f1-brand">🏎️ F1 Intelligence</div>',
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    ["Chat Assistant", "Podium Prediction"],
    key="navigation",
    label_visibility="collapsed"
)


# ==============================
# CHAT VIEW
# ==============================

if page == "Chat Assistant":

    hero(
        "Formula 1 Intelligence Assistant",
        "Ask about results, qualifying, pit stops and retirements from 1950 to 2024. "
        "Answers come only from the knowledge graph."
    )

    with st.sidebar:

        st.divider()
        label("Compare models")

        model_1 = st.selectbox("Model 1", llm.MODELS, index=llm.MODELS.index("openai/gpt-oss-20b"))

        model_2 = st.selectbox("Model 2", llm.MODELS, index=2)

    # The same model twice would make the same call twice
    models = list(dict.fromkeys([model_1, model_2]))
    st.session_state.models = models

    if not st.session_state.messages:

        label("Try asking")

        examples = st.columns(3)

        for column, example in zip(examples, [
            "How many races did Hamilton win in 2020?",
            "Who won at Silverstone in 2020?",
            "Predict Norris at the 2024 Miami Grand Prix"
        ]):
            with column:
                if st.button(example, icon=":material/chat_bubble:", use_container_width=True):
                    st.session_state.queued_question = example
                    st.rerun()


    # Display conversation history

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            if isinstance(message["content"], dict):

                render_response(message["content"])

            else:

                st.write(message["content"])


    # ==============================
    # CLARIFICATION BUTTONS
    # ==============================

    pending = st.session_state.pending_clarification

    if pending is not None:

        ambiguities = pending["request"]["ambiguous"]

        if ambiguities:

            ambiguity = ambiguities[0]

            with st.chat_message("assistant"):

                st.caption("Select an option:")

                for candidate in ambiguity["candidates"]:

                    if st.button(
                        candidate["label"],
                        key=(
                            f"clarify_{ambiguity['slot']}_"
                            f"{candidate['id']}"
                        ),
                        use_container_width=True
                    ):

                        add_message(
                            "user",
                            candidate["label"]
                        )

                        with st.spinner(
                            "Resolving clarification..."
                        ):

                            try:

                                logger.info(
                                    "Clarification selected | "
                                    "Slot: %s | ID: %s",
                                    ambiguity["slot"],
                                    candidate["id"]
                                )

                                response = resolve_clarification(
                                    candidate["id"]
                                )

                            except Exception:

                                logger.exception(
                                    "Clarification failed"
                                )

                                response = {
                                    "status": "error",
                                    "message": (
                                        "Unable to resolve the "
                                        "clarification. Please "
                                        "try again."
                                    )
                                }

                        handle_response(response)

                        st.rerun()


    # ==============================
    # NEW CHAT QUESTION
    # ==============================

    question = st.chat_input(
        "Ask a Formula 1 question"
    ) or st.session_state.pop("queued_question", None)

    if question:

        add_message("user", question)

        st.chat_message("user").write(question)

        with st.spinner("Processing question..."):

            try:

                logger.info(
                    "Processing new chat request"
                )

                response = process_question(
                    question,
                    models
                )

            except Exception:

                logger.exception(
                    "Unexpected pipeline error"
                )

                response = {
                    "status": "error",
                    "message": (
                        "Something went wrong while "
                        "processing your request. "
                        "Please try again."
                    )
                }

        handle_response(response)

        st.rerun()


# ==============================
# PREDICTION VIEW
# ==============================

else:

    render_prediction_view()


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.divider()

    label("Session cache")

    cache = st.session_state.cache

    active_entities = {
        key: value
        for key, value in cache["entities"].items()
        if value is not None
    }

    if cache["intent"]:
        st.markdown(f"**{intent_label(cache['intent'])}**")
    else:
        st.caption("No active intent")

    if active_entities:

        chips({
            key: (
                f"{cache['names'][key]} ({value})"
                if key in cache["names"] and str(cache["names"][key]) != str(value)
                else value
            )
            for key, value in active_entities.items()
        })

        with st.expander("Raw cache"):
            st.json({"intent": cache["intent"], "entities": active_entities, "names": cache["names"]})

    else:

        st.caption("Cache is empty")

    pending = st.session_state.pending_clarification

    if pending is not None and pending["request"]["ambiguous"]:

        label("Waiting for your choice")
        st.caption(pending["request"]["ambiguous"][0]["question"])

    # Clear conversation

    if st.button("Clear conversation", icon=":material/restart_alt:", use_container_width=True):

        clear_session()

        st.rerun()
