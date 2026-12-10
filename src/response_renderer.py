
import streamlit as st

from src.graph_renderer import render_graph
from src.theme import chips, label


def _value_summary(results):
    """A single aggregated value (e.g. a count or an average) is shown as metrics."""

    if len(results) != 1:
        return False

    row = results[0]
    numbers = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    if not numbers or len(numbers) > 6:
        return False

    labels = {k: v for k, v in row.items() if k not in numbers}

    if labels:
        st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in labels.items()))

    columns = st.columns(len(numbers))

    for column, (key, value) in zip(columns, numbers.items()):
        with column:
            st.metric(key.replace("_", " ").capitalize(), f"{value:g}" if isinstance(value, float) else value)

    return True


def render_retrieval_trace(response):

    retrieval = response["retrieval"]

    with st.expander("Retrieval trace", icon=":material/account_tree:"):

        tabs = ["Context", "Cypher", "Results"]

        if retrieval["nodes"]:
            tabs.append("Subgraph")

        tab_objects = st.tabs(tabs)

        with tab_objects[0]:

            label("Detected intent and entities")
            chips(response["entities"], response["intent"], response.get("cached", ()))

            if retrieval.get("template"):

                label("Template")
                st.markdown(f"`{retrieval['template']}` — {retrieval.get('description', '')}")

                if retrieval.get("scope"):
                    st.caption(retrieval["scope"])

        with tab_objects[1]:

            st.code(retrieval["cypher"], language="cypher")

            label("Parameters")
            st.json(retrieval["parameters"], expanded=True)

        with tab_objects[2]:

            if not retrieval["results"]:

                st.caption("The query returned no rows.")

            elif not _value_summary(retrieval["results"]):

                st.dataframe(retrieval["results"], use_container_width=True, hide_index=True)

            with st.popover("Raw JSON"):
                st.json(retrieval["results"])

        if retrieval["nodes"]:

            with tab_objects[3]:

                render_graph(retrieval["nodes"], retrieval["edges"])


def render_preprocessing_trace(response):

    trace = response.get("preprocessing")

    if not trace:
        return

    with st.expander("Preprocessing Trace"):

        st.subheader("Intent Classification")

        st.write("**Detected Intent:**", trace["intent"])
        st.write("**Route:**", trace["route"])

        classification = trace["classification"]

        st.write(
            "**Classification Method:**",
            classification.get("method", "N/A")
        )

        st.write(
            "**Decided By:**",
            classification.get("decided_by", "N/A")
        )

        st.write("**Classification Scores:**")
        st.json(classification.get("scores", {}))

        st.divider()

        st.subheader("Entity Extraction")

        entities = {
            key: value
            for key, value in trace["entities"].items()
            if value is not None
        }

        st.json(entities)

        st.write("**Recognized Names:**")
        st.json(trace["names"])

        st.write("**Filled From Session Cache:**")

        if trace["filled_from_cache"]:
            st.write(trace["filled_from_cache"])
        else:
            st.caption("No cached entities used")

        st.divider()

        st.subheader("Preprocessing Performance")

        timing = trace["timing_ms"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Entity Extraction",
                f"{timing.get('entities', 0):.1f} ms"
            )

        with col2:
            st.metric(
                "Intent Classification",
                f"{timing.get('intent', 0):.1f} ms"
            )

        if trace["notes"]:
            st.write("**Notes:**")
            st.write(trace["notes"])



def _answer_card(result):

    with st.container(border=True):

        st.markdown(
            f'<div class="f1-model"><span class="dot"></span>{result["model"]}</div>',
            unsafe_allow_html=True
        )

        if result.get("status") == "error":

            # Brief: show only this text, then the plain reading of the results
            st.error(result.get("error") or "API connection error", icon=":material/cloud_off:")
            st.caption("Retrieved results:")
            st.write(result["answer"])

            return

        st.write(result["answer"])

        latency = result.get("latency")
        input_tokens = result.get("input_tokens")
        output_tokens = result.get("output_tokens")

        stats = [
            f"⏱ {latency:.2f}s" if latency is not None else "⏱ n/a",
            f"{input_tokens if input_tokens is not None else 'n/a'} in",
            f"{output_tokens if output_tokens is not None else 'n/a'} out tokens"
        ]

        st.markdown(f'<div class="f1-stats">{" · ".join(stats)}</div>', unsafe_allow_html=True)


def render_response(response):

    status = response["status"]

    if status == "preprocessing_test":

        st.success(response["message"])
        render_preprocessing_trace(response)

        return

    if status == "error":

        st.error(response["message"], icon=":material/error:")

        return

    if status == "clarification":

        st.info(response["message"], icon=":material/help:")

        return

    if status == "rephrase":

        st.info(response["message"], icon=":material/edit_note:")

        return

    if status == "out_of_scope":

        st.warning(response["message"], icon=":material/block:")

        return

    if status == "prediction":

        st.success(response["message"], icon=":material/sports_score:")

        return

    if status == "empty_results":

        chips(response["entities"], response["intent"], response.get("cached", ()))
        st.warning(response["message"], icon=":material/search_off:")
        render_retrieval_trace(response)

        return

    if status != "success":

        st.write(response.get("message", ""))

        return

    chips(response["entities"], response["intent"], response.get("cached", ()))

    columns = st.columns(len(response["answers"]) or 1)

    for column, result in zip(columns, response["answers"]):

        with column:
            _answer_card(result)

    if all(result.get("status") == "error" for result in response["answers"]):

        st.warning("No model could be reached. The retrieved results are shown above.")

    render_retrieval_trace(response)
