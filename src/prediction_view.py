"""Podium Prediction page: Rahma's predictor (saved Milestone 1 model + SHAP/LIME + graph facts).

The form has the model's 14 pre-race features (FEATURE_SPEC). It is filled
  * from the chat ("Will Verstappen get a podium at Monza 2023?"), or
  * from "Load a real race" (driver + circuit + season), or
  * by hand.
Values nobody supplied are training-season defaults and are marked as such.
"""
import streamlit as st

from src import predictor
from src import llm
from src.turn_log import log_turn
from src.theme import hero, label
from src.theme import label as label_
from src.safe_backend import safe_explain_prediction, safe_prefill, safe_run_prediction


FEATURE_GROUPS = [
    ("Race and driver", ["circuitId", "age"]),
    ("Qualifying", ["has_quali", "quali_pos_imp", "q_gap_pct", "q1_gap_pct", "q2_gap_pct", "q3_gap_pct"]),
    ("Starting grid", ["grid_pos", "grid_zero"]),
    ("Recent form", ["drv_form3", "drv_form5", "cons_form3", "cons_form5"])
]


SOURCE_TAGS = {
    "user": "from your question",
    "dataset": "stored pre-race value",
    "rule": "derived (Milestone 1 rule)",
    "default": "default, please check"
}


def _key(feature):

    return f"feat_{feature}"


def _cast(spec, value):

    if value is None:
        return None

    if spec.kind in ("int", "choice"):
        return int(value)

    return float(value)


def _apply_prefill(result, names):
    """Write prefill() output into the form widgets and remember the race context."""

    for feature, field in result["fields"].items():

        spec = predictor.FEATURE_SPEC[feature]
        st.session_state[_key(feature)] = _cast(spec, field["value"])

    st.session_state.prediction_sources = {
        feature: field["source"]
        for feature, field in result["fields"].items()
    }

    st.session_state.prediction_filled = {
        feature: st.session_state[_key(feature)]
        for feature in result["fields"]
    }

    st.session_state.prediction_notes = result["notes"]

    race = result.get("race") or {}
    row = result.get("row") or {}

    st.session_state.prediction_context = {
        "driver_id": result.get("driver_id"),
        "driver_name": names.get("driver_id"),
        "race_id": race.get("race_id"),
        "race_name": race.get("name"),
        "race_date": race.get("race_date"),
        "year": row.get("year"),
        "constructor_id": row.get("constructor_id"),
        "actual_position": row.get("actual_position"),
        "actual_podium": row.get("actual_podium"),
        "did_start": row.get("did_start")
    }

    if race and not st.session_state.prediction_context["year"]:
        st.session_state.prediction_context["year"] = int(race["race_date"][:4])


def _init_form():
    """First visit: fill every widget with the model defaults."""

    if st.session_state.get("prediction_form_ready"):
        return

    defaults = predictor.default_values()

    for feature, spec in predictor.FEATURE_SPEC.items():
        st.session_state[_key(feature)] = _cast(spec, defaults[feature])

    st.session_state.prediction_sources = {f: "default" for f in defaults}
    st.session_state.prediction_filled = {
        f: st.session_state[_key(f)] for f in defaults
    }
    st.session_state.prediction_notes = []
    st.session_state.prediction_context = {}
    st.session_state.prediction_form_ready = True


def _load_from_chat():

    prefill = st.session_state.get("prediction_prefill") or {}

    if not prefill:
        return

    st.session_state.prediction_prefill = {}

    names = {
        "driver_id": prefill.get("driver"),
        "circuit_id": prefill.get("circuit")
    }

    entities = {
        key: value
        for key, value in prefill.items()
        if key not in ("driver", "circuit") and value is not None
    }

    with st.spinner("Loading the race from your question..."):
        result = safe_prefill(entities)

    if result is None:

        st.error(
            "Could not load the race from your question. "
            "Please fill in the form."
        )

        return

    _apply_prefill(result, names)
    st.session_state.prediction_result = None
    st.session_state.prediction_explanation = None

    st.info("Prediction fields loaded from your chat request.")


def _race_loader():

    with st.expander("Load a real race (driver, circuit, season)"):

        drivers = _driver_choices()
        circuits = predictor.circuit_choices()

        col1, col2, col3 = st.columns([2, 2, 1])

        with col1:
            driver_id = st.selectbox(
                "Driver",
                list(drivers),
                index=None,
                format_func=drivers.get,
                placeholder="Select a driver",
                key="loader_driver"
            )

        with col2:
            circuit_id = st.selectbox(
                "Circuit",
                list(circuits),
                index=None,
                format_func=circuits.get,
                placeholder="Select a circuit",
                key="loader_circuit"
            )

        with col3:
            year = st.number_input(
                "Season",
                min_value=1950,
                max_value=2024,
                value=None,
                step=1,
                key="loader_year"
            )

        if st.button("Load stored pre-race values"):

            if not (driver_id and circuit_id and year):

                st.error("Choose a driver, a circuit and a season.")

                return

            result = safe_prefill({
                "driver_id": driver_id,
                "circuit_id": circuit_id,
                "year": int(year)
            })

            if result is None:

                st.error("Could not load that race. Please try again.")

                return

            _apply_prefill(result, {"driver_id": drivers[driver_id]})
            st.session_state.prediction_result = None
            st.session_state.prediction_explanation = None

            st.rerun()


@st.cache_data(show_spinner=False)
def _driver_choices():

    try:

        from src.catalog import load_catalog

        rows = load_catalog()["drivers"]

        return {r["driver_id"]: r["full_name"] for r in rows}

    except Exception:

        return {}


def _feature_widget(feature, spec):

    source = st.session_state.prediction_sources.get(feature, "default")

    label = spec.label

    if source in ("user", "rule"):
        label = f"{spec.label}  ·  {SOURCE_TAGS[source]}"
    help_text = f"{spec.help} {spec.why}"
    key = _key(feature)

    if spec.kind == "choice":

        options = (
            predictor.circuit_choices()
            if feature == "circuitId"
            else spec.choices
        )

        st.selectbox(
            label,
            list(options),
            format_func=lambda v: options.get(v, str(v)),
            help=help_text,
            key=key
        )

        return

    if spec.kind == "int":

        st.number_input(
            label,
            min_value=int(spec.minimum),
            max_value=int(spec.maximum),
            step=int(spec.step),
            help=help_text,
            key=key
        )

        return

    placeholder = spec.null_label if spec.nullable else None

    st.number_input(
        label,
        min_value=float(spec.minimum),
        max_value=float(spec.maximum),
        step=float(spec.step),
        format="%.2f",
        placeholder=placeholder,
        help=help_text,
        key=key
    )


def _gray_defaults():
    """Fields still holding a default nobody supplied are shown in gray (brief, Section 4.a)."""

    sources = st.session_state.prediction_sources
    filled = st.session_state.prediction_filled

    keys = [
        _key(f) for f, source in sources.items()
        if source == "default"
        and st.session_state.get(_key(f)) == filled.get(f)
    ]

    if not keys:
        return

    selectors = []

    for key in keys:
        selectors.append(f".st-key-{key} input")
        selectors.append(f'.st-key-{key} div[data-baseweb="select"] > div')

    st.markdown(
        "<style>"
        + ", ".join(selectors)
        + " { color: #9ca3af !important; background-color: #f3f4f6 !important; }"
        + "</style>",
        unsafe_allow_html=True
    )


def _render_form():

    context = st.session_state.prediction_context

    if context.get("race_name"):

        who = context.get("driver_name") or "Driver"

        st.write(f"**{who}** · {context['race_name']} ({context.get('race_date')})")

    for note in st.session_state.prediction_notes:
        st.warning(note)

    _gray_defaults()
    st.caption("Gray fields hold default values nobody supplied: check them before predicting.")

    with st.form("prediction_form"):

        grouped = [f for _, group in FEATURE_GROUPS for f in group]
        groups = FEATURE_GROUPS + [
            ("Other", [f for f in predictor.FEATURE_SPEC if f not in grouped])
        ]

        for title, group in groups:

            if not group:
                continue

            label(title)
            columns = st.columns(2)

            for i, feature in enumerate(group):

                with columns[i % 2]:
                    _feature_widget(feature, predictor.FEATURE_SPEC[feature])

        st.caption(
            "Lap-time gaps and form values may be left empty when "
            "they do not apply (hover the ? for the meaning of each field)."
        )

        submitted = st.form_submit_button(
            "Predict Podium Finish",
            use_container_width=True
        )

    if not submitted:
        return

    values = {
        feature: st.session_state[_key(feature)]
        for feature in predictor.FEATURE_SPEC
    }

    with st.spinner("Running the model and explanations..."):

        result, errors = safe_run_prediction(
            values,
            dict(st.session_state.prediction_context)
        )

    st.session_state.prediction_result = result

    explanation = None

    if result:

        model = (st.session_state.get("models") or ["openai/gpt-oss-20b"])[0]

        with st.spinner(f"Explaining the estimate with {model}..."):
            explanation = safe_explain_prediction(result, model)

    st.session_state.prediction_explanation = explanation

    log_turn({
        "session_id": st.session_state.get("session_id"),
        "turn_type": "prediction",
        "message": "podium prediction form",
        "intent": "podium_prediction",
        "entities": values,
        "rows": [
            {"template": f["template"], "params": f.get("params"), "rows": f["rows"]}
            for f in result["facts"]
        ] if result else None,
        "prompt": explanation.get("prompt") if explanation else None,
        "prompt_version": explanation.get("prompt_version") if explanation else None,
        "answer": explanation.get("answer") if explanation else "; ".join(errors),
        "model": explanation.get("model") if explanation else None,
        "status": explanation.get("status") if explanation else "refused",
        "error": explanation.get("error") if explanation else None,
        "error_detail": explanation.get("error_detail") if explanation else None,
        "latency_s": explanation.get("latency") if explanation else None,
        "input_tokens": explanation.get("input_tokens") if explanation else None,
        "output_tokens": explanation.get("output_tokens") if explanation else None
    })

    if errors:

        st.error("No prediction was made:")

        for error in errors:
            st.write(f"- {error}")


def _render_result(result):

    prediction = result["prediction"]
    probability = prediction["probability"]

    st.divider()
    label("Prediction")

    context = result.get("context") or {}

    card = st.container(border=True)

    col1, col2, col3, col4 = card.columns(4)

    with col4:

        if context.get("actual_position") is not None:
            st.metric(
                "Actual Finish",
                f"P{context['actual_position']}",
                "Podium" if context.get("actual_podium") else "No podium",
                delta_color="normal" if context.get("actual_podium") else "inverse"
            )
        elif context.get("did_start") is False:
            st.metric("Actual Finish", "Did not start")
        else:
            st.metric("Actual Finish", "Unknown")
            st.caption("Not a stored race")

    with col1:
        st.metric(
            "Predicted Outcome",
            "Podium" if prediction["predicted_podium"] else "Non-Podium"
        )

    with col2:
        st.metric("Podium Probability", f"{probability:.1%}")

    with col3:
        st.metric("Decision Threshold", f"{prediction['threshold']:.1%}")

    card.progress(
        min(max(probability, 0.0), 1.0),
        text=f"Podium probability {probability:.1%} (threshold {prediction['threshold']:.1%})"
    )

    explanation = predictor.explanation_context(result)

    left, right = st.columns(2)

    with left:
        label_("Explanation")

        with st.container(border=True):

            llm_result = st.session_state.get("prediction_explanation")

            if not llm_result:
                st.write(predictor.fallback_explanation(explanation))

            elif llm_result.get("status") == "error":
                # Brief: show only this text, then the plain reading
                st.error(llm_result.get("error") or "API connection error", icon=":material/cloud_off:")
                st.write(llm_result["answer"])

            else:
                st.markdown(
                    f'<div class="f1-model"><span class="dot"></span>{llm_result["model"]}</div>',
                    unsafe_allow_html=True
                )
                st.write(llm_result["answer"])
                latency = llm_result.get("latency")
                if latency is not None:
                    st.markdown(
                        f'<div class="f1-stats">⏱ {latency:.2f}s · {llm_result.get("input_tokens")} in · '
                        f'{llm_result.get("output_tokens")} out tokens</div>',
                        unsafe_allow_html=True
                    )

    with right:
        label_("SHAP: what moved this estimate")

        with st.container(border=True):
            st.pyplot(predictor.shap_figure(result["shap"], prediction))

    if result.get("lime"):

        with st.expander("LIME explanation"):
            st.pyplot(predictor.lime_figure(result["lime"]))

    with st.expander("Knowledge-graph facts (races before this one only)"):

        if result.get("facts_note"):
            st.caption(result["facts_note"])

        for fact in result.get("facts", []):

            st.write(f"**{fact['title']}**")

            if fact["has_data"]:
                st.dataframe(fact["rows"])
            else:
                st.caption("No data.")

            if fact.get("cypher"):
                st.code(fact["cypher"].strip(), language="cypher")


def render_prediction_view():

    hero(
        "Podium Prediction",
        "Estimate whether a driver finishes in the top three from the 14 pre-race "
        "features of the saved Milestone 1 model, with SHAP and LIME explanations.",
        tag="PREDICTION EXPLAINER"
    )

    try:
        _init_form()
    except Exception:
        st.error(
            "The prediction model could not be loaded. "
            "Check that the files in models/ are present."
        )
        return

    _load_from_chat()
    _race_loader()
    _render_form()

    result = st.session_state.get("prediction_result")

    if result is not None:
        _render_result(result)
