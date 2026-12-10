import streamlit as st
import graphviz

from src.theme import label


COLORS = {
    "Driver": "#2563EB",
    "Race": "#D97706",
    "Result": "#7C3AED",
    "Constructor": "#0D9488",
    "Circuit": "#E10600",
    "Season": "#64748B",
    "Status": "#475569",
    "PitStop": "#DB2777"
}


def render_graph(nodes, edges):

    if not nodes:
        st.info("No graph data available.")
        return

    graph = graphviz.Digraph()

    graph.attr(rankdir="LR", bgcolor="transparent", pad="0.2", nodesep="0.35", ranksep="0.6")

    graph.attr(
        "node",
        shape="box",
        style="rounded,filled",
        fontname="Helvetica",
        fontsize="10",
        fontcolor="white",
        color="white",
        penwidth="1.5",
        margin="0.15,0.07"
    )

    graph.attr("edge", fontname="Helvetica", fontsize="8", color="#9CA3AF", fontcolor="#6B7280", arrowsize="0.6")

    for node in nodes:

        graph.node(
            str(node["id"]),
            label=f"{node['name']}\n{node['label']}",
            fillcolor=COLORS.get(node["label"], "#64748B")
        )

    for edge in edges:

        graph.edge(str(edge["source"]), str(edge["target"]), label=edge["relationship"])

    st.graphviz_chart(graph, use_container_width=False)

    # Legend
    present = sorted({node["label"] for node in nodes})

    st.markdown(
        " ".join(
            f'<span class="f1-chip"><span style="display:inline-block;width:9px;height:9px;'
            f'border-radius:2px;background:{COLORS.get(name, "#64748B")}"></span>{name}</span>'
            for name in present
        ),
        unsafe_allow_html=True
    )

    by_id = {node["id"]: node for node in nodes}

    col1, col2 = st.columns(2)

    with col1:

        label("Nodes")

        st.dataframe(
            [
                {"label": n["label"], "name": n["name"], "detail": "" if n.get("detail") is None else str(n["detail"]), "id": n["id"]}
                for n in nodes
            ],
            use_container_width=True,
            hide_index=True
        )

    with col2:

        label("Edges")

        st.dataframe(
            [
                {
                    "source": by_id.get(e["source"], {}).get("name", e["source"]),
                    "relationship": e["relationship"],
                    "target": by_id.get(e["target"], {}).get("name", e["target"])
                }
                for e in edges
            ],
            use_container_width=True,
            hide_index=True
        )

    label("Relationship statements")

    schema = sorted({
        f"({by_id.get(e['source'], {}).get('label', '?')})-[:{e['relationship']}]->"
        f"({by_id.get(e['target'], {}).get('label', '?')})"
        for e in edges
    })

    instances = [
        f"({by_id.get(e['source'], {}).get('label', '?')} {by_id.get(e['source'], {}).get('name', '?')})"
        f"-[:{e['relationship']}]->"
        f"({by_id.get(e['target'], {}).get('label', '?')} {by_id.get(e['target'], {}).get('name', '?')})"
        for e in edges
    ]

    st.code("\n".join(schema), language="cypher")

    with st.popover(f"All {len(instances)} statements"):
        st.code("\n".join(instances), language="cypher")
