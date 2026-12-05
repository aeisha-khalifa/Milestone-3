
import streamlit as st

from src.session_manager import (
    initialize_session,
    clear_session,
    add_message
)

from src.pipeline import process_question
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


# Handle automatic navigation
# before creating the navigation widget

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

    question = st.chat_input(
        "Ask a Formula 1 question"
    )

    if question:

        add_message("user", question)

        st.chat_message("user").write(question)

        with st.spinner("Processing question..."):
            try:

                logger.info("Processing new chat request")

                response = process_question(
                    question,
                    models
                )

            except Exception:

                logger.exception("Unexpected pipeline error")

                response = {
                    "status": "error",
                    "message": (
                        "Something went wrong while processing "
                        "your request. Please try again."
                    )
                }

        # Handle prediction requests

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

        # Normal chat response

        add_message("assistant", response)

        with st.chat_message("assistant"):

            render_response(response)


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

    st.write("**Last Intent:**")
    st.write(st.session_state.last_intent)

    st.write("**Entity Cache:**")
    st.json(st.session_state.entity_cache)

    st.write("**Pending Clarification:**")

    if st.session_state.pending_clarification:

        st.json(
            st.session_state.pending_clarification
        )

    else:

        st.caption("No pending clarification")

    if st.button("Clear Conversation"):

        clear_session()
        st.rerun()
