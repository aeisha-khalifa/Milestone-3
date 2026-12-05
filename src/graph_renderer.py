
import streamlit as st
import graphviz


def render_graph(nodes, edges):

    if not nodes:
        st.info("No graph data available.")
        return

    graph = graphviz.Digraph()

    graph.attr(rankdir="LR")

    graph.attr(
        "node",
        shape="ellipse",
        style="filled",
        fontcolor="white"
    )

    colors = {
        "Driver": "#2563eb",
        "Race": "#d97706",
        "Result": "#7c3aed",
        "Constructor": "#0d9488",
        "Circuit": "#dc2626",
        "Season": "#64748b"
    }

    # Create nodes
    for node in nodes:

        graph.node(
            str(node["id"]),
            label=(
                f"{node['name']}\n"
                f"({node['label']})"
            ),
            fillcolor=colors.get(
                node["label"],
                "#64748b"
            )
        )

    # Create relationships
    for edge in edges:

        graph.edge(
            str(edge["source"]),
            str(edge["target"]),
            label=edge["relationship"]
        )

    # Display graph
    st.subheader("Retrieved Subgraph")

    st.graphviz_chart(graph)

    # Display node table
    st.subheader("Node Table")

    st.dataframe(nodes)

    # Display edge table
    st.subheader("Edge Table")

    st.dataframe(edges)

    # Display relationship statements
    st.subheader("Relationship Statements")

    node_labels = {
        node["id"]: node["label"]
        for node in nodes
    }

    for edge in edges:

        source = node_labels.get(
            edge["source"], "Unknown"
        )

        target = node_labels.get(
            edge["target"], "Unknown"
        )

        relationship = edge["relationship"]

        st.code(
            f"({source})-[:{relationship}]->({target})"
        )
