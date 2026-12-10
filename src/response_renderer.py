
import streamlit as st

from src.graph_renderer import render_graph


def render_retrieval_trace(response):

    retrieval = response["retrieval"]

    with st.expander("Retrieval Trace"):

        if retrieval.get("is_mock"):
            st.caption("Mock retrieval — not connected to Neo4j")

        st.write("**Detected Intent:**")
        st.write(response["intent"])

        st.write("**Extracted Entities:**")
        st.json(response["entities"])

        st.divider()

        if retrieval.get("template"):

            st.write(f"**Template:** `{retrieval['template']}`")
            st.write(retrieval.get("description", ""))

            if retrieval.get("scope"):
                st.caption(retrieval["scope"])

        st.subheader("Cypher Query")

        st.code(
            retrieval["cypher"],
            language="cypher"
        )

        st.subheader("Query Parameters")
        st.json(retrieval["parameters"])

        st.subheader("Raw Results")
        st.json(retrieval["results"])

        # Display graph only when nodes exist
        if retrieval["nodes"]:

            st.divider()

            render_graph(
                retrieval["nodes"],
                retrieval["edges"]
            )

        elif retrieval["results"]:

            st.subheader("Retrieved Values")
            st.dataframe(retrieval["results"])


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



def render_response(response):

    status = response["status"]

    # Preprocessing trace
    if status == "preprocessing_test":

        st.success(response["message"])

        render_preprocessing_trace(response)

        return

    # General error
    if status == "error":

        st.error(response["message"])

        return

    # Clarification, refusal or prediction
    if status != "success":

        st.write(response["message"])

        if status == "empty_results":
            render_retrieval_trace(response)

        return

    # Side-by-side model responses
    columns = st.columns(2)

    for column, result in zip(
        columns,
        response["answers"]
    ):

        with column:

            st.subheader(result["model"])

            if result.get("status") == "error":

                st.error(result["answer"])

            else:

                st.write(result["answer"])

                latency = result.get("latency")
                input_tokens = result.get("input_tokens")
                output_tokens = result.get("output_tokens")

                st.divider()

                metric1, metric2, metric3 = st.columns(3)

                with metric1:

                    st.metric(
                        "Latency",
                        f"{latency:.3f}s"
                        if latency is not None
                        else "N/A"
                    )

                with metric2:

                    st.metric(
                        "Input Tokens",
                        input_tokens
                        if input_tokens is not None
                        else "N/A"
                    )

                with metric3:

                    st.metric(
                        "Output Tokens",
                        output_tokens
                        if output_tokens is not None
                        else "N/A"
                    )

    if all(
        result.get("status") == "error"
        for result in response["answers"]
    ):

        st.warning(
            "All selected models are currently unavailable."
        )

    render_retrieval_trace(response)
