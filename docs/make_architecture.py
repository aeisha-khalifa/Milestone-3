"""Draw the system architecture diagram (brief, section 6):  python docs/make_architecture.py

Writes docs/architecture.png. Only needs matplotlib. The same pipeline is written as Mermaid in docs/architecture.md.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))

COLOURS = {"ui": "#DBEAFE", "p1": "#FEF3C7", "p2": "#DCFCE7", "p3": "#FCE7F3", "kg": "#E5E7EB", "pred": "#EDE9FE"}


def box(ax, x, y, w, h, title, lines=(), colour="#FFFFFF", bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=colour, ec="#374151", lw=1.2))
    top = y + h - 0.22
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=9.5, fontweight="bold" if bold else "normal")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.34 - i * 0.26, line, ha="center", va="top", fontsize=7.6, color="#111827")


def arrow(ax, p, q, label="", rad=0.0, style="-|>", colour="#111827", ls="-", lx=0, ly=0.12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.4, color=colour, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", fontsize=7.4, color=colour,
                bbox=dict(fc="white", ec="none", pad=0.6))


def main():
    fig, ax = plt.subplots(figsize=(15.4, 9))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 8.9)
    ax.axis("off")
    ax.text(7.7, 8.65, "F1 Graph-RAG assistant: question path and prediction path over one knowledge graph", ha="center",
            fontsize=13, fontweight="bold")

    # question path (top row)
    box(ax, 0.2, 5.6, 2.0, 1.9, "User", ["Streamlit chat view", "question, follow-up,", "choice of two models"], COLOURS["ui"])
    box(ax, 2.9, 5.6, 2.9, 1.9, "1. Preprocessing", ["route: answer / refuse / predict", "intent (rules + embeddings)", "entities (driver, race, year...)",
                                                    "ambiguity and missing slots"], COLOURS["p1"])
    box(ax, 6.5, 5.6, 2.8, 1.9, "2. Session cache", ["entity cache + last intent", "follow-up: 'And in 2020?'", "clarifying question when a",
                                                    "name or race is ambiguous"], COLOURS["ui"])
    box(ax, 10.0, 5.6, 2.2, 1.9, "3. Retrieval", ["pick 1 of 32 templates", "(10 intents)", "parameterised Cypher,", "read-only"], COLOURS["p2"])
    box(ax, 12.9, 5.6, 1.95, 1.9, "4. LLM layer", ["grounded prompt", "2 Groq models in", "parallel, same rows", "fallback on failure"], COLOURS["p3"])

    arrow(ax, (2.2, 6.55), (2.9, 6.55))
    arrow(ax, (5.8, 6.55), (6.5, 6.55))
    arrow(ax, (9.3, 6.55), (10.0, 6.55))
    arrow(ax, (12.2, 6.55), (12.9, 6.55), "rows")

    # knowledge graph (middle)
    box(ax, 5.0, 3.25, 6.8, 1.45, "Neo4j knowledge graph (Milestone 2, schema unchanged)",
        ["Driver, Constructor, Race, Circuit, Season, Result, Qualifying, PitStop, Status"], COLOURS["kg"])
    arrow(ax, (10.5, 5.6), (10.5, 4.7), "Cypher + parameters", lx=-0.95, ly=0.0)
    arrow(ax, (11.6, 4.7), (11.6, 5.6), "rows", lx=0.35, ly=0.0)

    # prediction path (bottom row)
    box(ax, 0.2, 0.55, 2.4, 1.9, "Prediction view", ["opened from chat with the", "fields pre-filled, or", "manual feature input", "(validated)"], COLOURS["ui"])
    box(ax, 3.3, 0.55, 2.7, 1.9, "Pre-race features", ["14 features from stored", "qualifying, grid, form,", "circuit, age", "range checks, no guessing"], COLOURS["pred"])
    box(ax, 6.7, 0.55, 2.6, 1.9, "Saved podium model", ["Milestone 1 pipeline", "probability, class,", "decision threshold", "(never refitted)"], COLOURS["pred"])
    box(ax, 10.0, 0.55, 2.2, 1.9, "SHAP + LIME", ["local contributions", "top up / top down", "+ graph facts before", "the race date"], COLOURS["pred"])
    box(ax, 12.9, 0.55, 1.95, 1.9, "LLM explanation", ["plain wording, no", "causal claims, same", "model choice and", "'API connection error'"], COLOURS["p3"])
    for a, b in [(2.6, 3.3), (6.0, 6.7), (9.3, 10.0), (12.2, 12.9)]:
        arrow(ax, (a, 1.5), (b, 1.5))
    arrow(ax, (11.1, 2.45), (11.1, 3.25), "pre-race facts (Cypher)", lx=-1.15, ly=-0.05)
    ax.text(0.2, 2.75, "Prediction path (separate from question answering, same graph)", fontsize=9, style="italic", color="#4C1D95")
    ax.text(0.2, 7.75, "Question path", fontsize=9, style="italic", color="#92400E")

    # chat -> prediction, results back to the interface
    arrow(ax, (3.7, 5.6), (1.4, 2.45), "route = predict", rad=0.25, colour="#6D28D9", lx=-0.9, ly=0.35)
    box(ax, 5.0, 7.62, 9.85, 0.62, "", [], COLOURS["ui"])
    ax.text(9.6, 7.93, "5. Interface:  two labelled answers  |  retrieval trace (intent, entities, Cypher, rows, subgraph)  |  refusal without trace",
            ha="center", va="center", fontsize=7.9, fontweight="bold")
    arrow(ax, (13.9, 7.5), (13.9, 7.62), "")
    ax.plot([14.85, 15.15, 15.15], [1.5, 1.5, 7.93], color="#6D28D9", lw=1.4, ls="--")
    arrow(ax, (15.15, 7.93), (14.85, 7.93), "", colour="#6D28D9")
    ax.text(15.2, 4.5, "explanation", rotation=90, ha="left", va="center", fontsize=7.6, color="#6D28D9")

    # turn log
    ax.text(7.7, 0.12, "Every turn (question, intent, entities, prompt, answer, model, tokens, latency) is written to logs/turns.jsonl",
            ha="center", fontsize=8, color="#374151")

    out = os.path.join(HERE, "architecture.png")
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
