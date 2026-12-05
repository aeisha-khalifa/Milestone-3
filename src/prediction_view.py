
import streamlit as st

from src.safe_backend import safe_predict_podium


DRIVERS = [
    "Hamilton",
    "Norris",
    "Leclerc",
    "Verstappen",
    "Michael Schumacher",
    "Mick Schumacher"
]

CIRCUITS = [
    "Silverstone",
    "Monza",
    "Miami"
]

MIN_YEAR = 1950
MAX_YEAR = 2100


DRIVER_ALIASES = {
    "Lewis Hamilton": "Hamilton",
    "Lando Norris": "Norris",
    "Charles Leclerc": "Leclerc",
    "Max Verstappen": "Verstappen"
}

CIRCUIT_ALIASES = {
    "Silverstone Circuit": "Silverstone",
    "Autodromo Nazionale di Monza": "Monza",
    "Miami International Autodrome": "Miami"
}


def render_prediction_view():

    st.header("🏆 Podium Prediction")

    st.write(
        "Predict whether a driver will finish "
        "in the top three."
    )

    prefill = st.session_state.get(
        "prediction_prefill", {}
    )

    default_driver = prefill.get("driver")
    default_circuit = prefill.get("circuit")
    default_year = prefill.get("year")

    # Normalize names from Member 1

    default_driver = DRIVER_ALIASES.get(
        default_driver,
        default_driver
    )

    default_circuit = CIRCUIT_ALIASES.get(
        default_circuit,
        default_circuit
    )

    # Validate extracted entities

    if default_driver not in DRIVERS:
        default_driver = None

    if default_circuit not in CIRCUITS:
        default_circuit = None

    if (
        not isinstance(default_year, int)
        or not MIN_YEAR <= default_year <= MAX_YEAR
    ):
        default_year = None

    # Apply extracted values before creating widgets

    if prefill:

        st.session_state.prediction_driver = default_driver
        st.session_state.prediction_circuit = default_circuit
        st.session_state.prediction_year = default_year

        st.session_state.prediction_prefill = {}

        st.info(
            "Prediction fields loaded from "
            "your chat request."
        )

        if (
            default_driver is None
            or default_circuit is None
            or default_year is None
        ):
            st.warning(
                "Some prediction fields are missing "
                "or unsupported. Please complete them."
            )

    # Prediction form

    with st.form("prediction_form"):

        driver = st.selectbox(
            "Driver",
            DRIVERS,
            index=None,
            placeholder="Select a driver",
            key="prediction_driver"
        )

        col1, col2 = st.columns(2)

        with col1:

            circuit = st.selectbox(
                "Circuit",
                CIRCUITS,
                index=None,
                placeholder="Select a circuit",
                key="prediction_circuit"
            )

        with col2:

            year = st.number_input(
                "Year",
                min_value=MIN_YEAR,
                max_value=MAX_YEAR,
                value=None,
                placeholder="Enter a year",
                step=1,
                key="prediction_year"
            )

        submitted = st.form_submit_button(
            "Predict Podium Finish",
            use_container_width=True
        )

    if submitted:

        st.session_state.prediction_result = None

        # Input validation

        if not driver or not circuit:

            st.error(
                "Please select both a driver "
                "and a circuit."
            )

            return

        if year is None:

            st.error("Please enter a year.")

            return

        if not MIN_YEAR <= year <= MAX_YEAR:

            st.error("Please enter a valid year.")

            return

        with st.spinner("Generating prediction..."):

            result = safe_predict_podium(
                driver,
                circuit,
                int(year)
            )

        if result is None:

            st.error(
                "The prediction service is temporarily "
                "unavailable. Please try again."
            )

            return

        st.session_state.prediction_result = result

    result = st.session_state.get(
        "prediction_result"
    )

    if result is not None:

        st.divider()

        st.subheader("Prediction Results")

        if result.get("is_mock"):

            st.caption(
                "Mock prediction - ML model not connected"
            )

        st.write(
            f"**Driver:** {result['driver']}"
        )

        st.write(
            f"**Circuit:** {result['circuit']}"
        )

        st.write(
            f"**Year:** {result['year']}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Outcome",
                result["prediction"]
            )

        with col2:

            st.metric(
                "Podium Probability",
                f"{result['probability']:.1%}"
            )

        st.progress(result["probability"])

        if result["prediction"] == "Podium":

            st.success(
                "The model predicts a podium finish."
            )

        else:

            st.warning(
                "The model predicts a non-podium finish."
            )
