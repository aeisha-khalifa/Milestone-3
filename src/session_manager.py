
import uuid

import streamlit as st

from src.preprocess import empty_cache


def initialize_session():

    defaults = {
        "messages": [],
        "cache": empty_cache(),
        "entity_cache": {},
        "last_intent": None,
        "last_question": None,
        "pending_clarification": None,
        "prediction_result": None,
        "prediction_explanation": None,
        "prediction_prefill": {},
        "navigation": "Chat Assistant",
        "redirect_to_prediction": False,
        "session_id": uuid.uuid4().hex[:12],
        "models": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def clear_session():

    st.session_state.messages = []
    st.session_state.cache = empty_cache()
    st.session_state.entity_cache = {}
    st.session_state.last_intent = None
    st.session_state.last_question = None
    st.session_state.pending_clarification = None
    st.session_state.prediction_result = None
    st.session_state.prediction_explanation = None
    st.session_state.prediction_prefill = {}
    st.session_state.redirect_to_prediction = False

    # Prediction page: the form is rebuilt with model defaults on the next run
    st.session_state.prediction_form_ready = False

    for key in ("loader_driver", "loader_circuit", "loader_year"):
        st.session_state.pop(key, None)


def add_message(role, content):

    st.session_state.messages.append({
        "role": role,
        "content": content
    })
