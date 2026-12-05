
import streamlit as st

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


st.set_page_config(
    page_title="F1 Intelligence Assistant",
    page_icon="🏎️",
    layout="wide"
)

initialize_session()

st.title("🏎️ Formula 1 Intelligence Assistant")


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


page = st.sidebar.radio(
    "Navigation",
    ["Chat Assistant", "Podium Prediction"],
    key="navigation"
)


# ==============================
# CHAT VIEW
# ==============================

if page == "Chat Assistant":

    st.header("Chat Assistant")

    col1, col2 = st.columns(2)

    with col1:

        model_1 = st.selectbox(
            "Model 1",
            ["Llama", "Qwen", "Gemma"]
        )

    with col2:

        model_2 = st.selectbox(
            "Model 2",
            ["Qwen", "Llama", "Gemma"]
        )

    models = [model_1, model_2]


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
    )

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

    st.subheader("Session State")

    cache = st.session_state.cache

    st.write("**Last Intent:**")

    st.write(cache["intent"] or "No active intent")


    # Readable entity names

    st.write("**Recognized Entities:**")

    if cache["names"]:

        st.json(cache["names"])

    else:

        st.caption("No recognized entities")


    # Entity IDs and years

    st.write("**Entity Cache:**")

    active_entities = {
        key: value
        for key, value in cache["entities"].items()
        if value is not None
    }

    if active_entities:

        st.json(active_entities)

    else:

        st.caption("Cache is empty")


    # Pending clarification

    st.write("**Pending Clarification:**")

    pending = st.session_state.pending_clarification

    if pending is not None:

        ambiguities = pending["request"]["ambiguous"]

        if ambiguities:

            ambiguity = ambiguities[0]

            st.warning(ambiguity["question"])

            st.json(ambiguity["candidates"])

    else:

        st.caption("No pending clarification")


    # Clear conversation

    if st.button("Clear Conversation"):

        clear_session()

        st.rerun()
