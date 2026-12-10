"""Draw the system architecture diagram (brief, section 6):  python docs/make_architecture.py

Writes docs/architecture.png. Needs only matplotlib. The same pipeline is written as Mermaid in docs/architecture.md.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RED, BLACK, GREY, LINE = "#D70000", "#16161D", "#8A8A8A", "#222222"


def box(ax, x0, y0, x1, y1, title, lines=(), badge=None, dashed=False, fc="white", ec=LINE, tcolor="black", small=()):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=9", fc=fc, ec=ec, lw=1.1,
                                ls=(0, (3, 3)) if dashed else "-"))
    cx = (x0 + x1) / 2
    ax.text(cx, y0 + 24, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tcolor)
    y = y0 + 48
    for t in lines:
        ax.text(cx, y, t, ha="center", va="center", fontsize=8.6, color=tcolor)
        y += 21
    for t in small:
        ax.text(cx, y, t, ha="center", va="center", fontsize=7.8, color=GREY if tcolor == "black" else "#DDDDDD")
        y += 20
    if badge:
        w = 12 + 6.2 * len(badge)
        ax.add_patch(FancyBboxPatch((x1 - w - 12, y0 - 9), w, 19, boxstyle="round,pad=0,rounding_size=9", fc=BLACK, ec="white", lw=1))
        ax.text(x1 - w / 2 - 12, y0 + 0.5, badge, ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")


def path(ax, pts, colour=LINE, dashed=False, both=False, label=None, lpos=None, lw=1.6):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=colour, lw=lw, ls=(0, (4, 3)) if dashed else "-", solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, shrinkA=0, shrinkB=0,
                                                                  ls=(0, (4, 3)) if dashed else "-", mutation_scale=15))
    if both:
        ax.annotate("", xy=pts[0], xytext=pts[1], arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, shrinkA=0, shrinkB=0,
                                                                    mutation_scale=15))
    if label:
        ax.text(lpos[0], lpos[1], label, ha="center", va="center", fontsize=8, color="#333333",
                bbox=dict(fc="white", ec="none", pad=1.2))


def main():
    fig = plt.figure(figsize=(16, 13.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(1380, 0)
    ax.axis("off")

    # user
    ax.add_patch(FancyBboxPatch((640, 22), 320, 70, boxstyle="round,pad=0,rounding_size=34", fc=RED, ec=RED))
    ax.text(800, 45, "User", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    ax.text(800, 71, "Streamlit app · chat view and prediction view", ha="center", va="center", color="white", fontsize=8.8)

    box(ax, 480, 128, 1120, 220, "1 · Preprocessing", ["Entity extraction (drivers, constructors, circuits, races, seasons → IDs)",
                                                         "then intent classification (hybrid: rules first, embedding when unsure)"], "Part 1")
    box(ax, 480, 250, 1120, 320, "Session cache", ["Follow-ups reuse the cached entities and replace only the slot the message names"], "Part 4")
    ax.add_patch(FancyBboxPatch((640, 357), 320, 49, boxstyle="round,pad=0,rounding_size=12", fc=BLACK, ec=BLACK))
    ax.text(800, 382, "Route by intent", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    path(ax, [(800, 92), (800, 128)], label="question", lpos=(846, 110))
    path(ax, [(800, 220), (800, 250)])
    path(ax, [(800, 320), (800, 357)])

    # replies without retrieval
    box(ax, 40, 312, 440, 410, "Reply without retrieval", ["out of scope: outside F1 or not in the graph  →  refusal",
                                                            "unsure intent  →  please rephrase"], dashed=True)
    box(ax, 1160, 312, 1560, 410, "Clarifying question", ["missing entity, or a name / race with several matches"], dashed=True)
    path(ax, [(640, 382), (440, 382)], RED, True, label="out of scope / unsure", lpos=(540, 366))
    path(ax, [(960, 382), (1160, 382)], RED, True, label="missing / ambiguous", lpos=(1062, 366))
    path(ax, [(240, 312), (240, 57), (640, 57)], RED, True)
    path(ax, [(1360, 312), (1360, 57), (960, 57)], RED, True)

    # containers
    for x0, x1, lab in [(32, 628, "QUESTION ANSWERING"), (972, 1568, "PODIUM PREDICTION")]:
        ax.add_patch(FancyBboxPatch((x0, 470), x1 - x0, 790, boxstyle="round,pad=0,rounding_size=14", fc="#F7F7F5", ec="#BBBBBB", lw=1,
                                    ls=(0, (3, 3))))
        ax.text(x0 + 20, 493, lab, fontsize=9, fontweight="bold", color=RED, va="center")
    path(ax, [(720, 406), (720, 446), (331, 446), (331, 523)], label="8 question intents", lpos=(530, 434))
    path(ax, [(880, 406), (880, 446), (1269, 446), (1269, 523)], label="podium_prediction", lpos=(1080, 434))

    # question path
    box(ax, 76, 523, 586, 657, "2 · Retrieval", ["Pick 1 of 32 parameterised Cypher templates and run it with the",
                                                   "entities as parameters"],
        "Part 2", small=["returns named columns + the subgraph · no rows → \"no data\" message,", "no model call"])
    box(ax, 76, 726, 586, 860, "3 · Language model", ["Grounded prompt: Persona · Context (question, intent, entities, rows) · Task",
                                                        "Two chosen Groq models answer in parallel from the same rows"],
        "Part 3", small=["failure → \"API connection error\" + plain reading of the rows"])
    box(ax, 76, 960, 586, 1095, "4 · Chat view", ["Both answers side by side, labelled with the model id",
                                                    "Retrieval trace: intent, entities, Cypher, parameters, raw results,",
                                                    "subgraph drawing, node and edge tables, relationship statements",
                                                    "Entity cache shown in the sidebar"], "Part 4")
    path(ax, [(331, 657), (331, 726)], label="rows + scope", lpos=(385, 692))
    path(ax, [(331, 860), (331, 960)], label="answers", lpos=(372, 910))

    # prediction path
    box(ax, 1014, 523, 1525, 635, "A · Prediction form", ["Pre-filled from the chat entities and stored pre-race values, or entered manually",
                                                           "defaults in gray · missing or out-of-range values refused"], "Part 4")
    box(ax, 1014, 667, 1525, 779, "B · Saved Milestone 1 model", ["Loaded with its preprocessing (never refitted)",
                                                                   "Probability and class at the Milestone 1 threshold · live SHAP and LIME"], "Part 2")
    box(ax, 1014, 811, 1525, 880, "C · Pre-race graph facts", ["Cypher templates, only races strictly before the scored race"], "Part 2")
    box(ax, 1014, 929, 1525, 1019, "D · LLM explanation", ["What pushed the probability up and down, and by how much"],
        "Part 3", small=["no causal wording · nothing outside the context"])
    box(ax, 1014, 1072, 1525, 1163, "E · Prediction view", ["Probability · class · actual finish when the race is known",
                                                             "SHAP plot beside the language-model explanation (LIME in an expander)"], "Part 4")
    path(ax, [(1269, 635), (1269, 667)], label="one feature row", lpos=(1330, 651))
    path(ax, [(1269, 779), (1269, 811)])
    path(ax, [(1269, 880), (1269, 929)], label="features, SHAP, facts", lpos=(1340, 905))
    path(ax, [(1269, 1019), (1269, 1072)])

    # direct entry to the form
    box(ax, 1215, 424, 1560, 466, "", [], fc="#FFFFFF", ec="#888888", dashed=True)
    ax.text(1387, 445, "or the user opens the page and enters the 14 features by hand", ha="center", va="center", fontsize=7.4, color="#333333")
    path(ax, [(1427, 466), (1427, 523)], GREY)

    # knowledge graph
    ax.add_patch(Ellipse((800, 843), 290, 210, fc=BLACK, ec=RED, lw=2.4))
    ax.text(800, 795, "Neo4j knowledge graph", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    for i, t in enumerate(["Milestone 2 schema, read-only", "queried only through", "parameterised Cypher", "shared by both paths"]):
        ax.text(800, 822 + i * 21, t, ha="center", va="center", color="#DDDDDD", fontsize=8.4)
    path(ax, [(586, 590), (640, 590), (640, 810), (660, 810)], both=True)
    path(ax, [(940, 810), (960, 810), (960, 845), (1014, 845)], both=True)

    # turn log
    box(ax, 480, 1286, 1120, 1356, "Turn log · logs/turns.jsonl", ["message, intent, entities, template, Cypher, results, prompt, answer, model, latency, tokens"],
        fc="#EEEEEE", ec="#AAAAAA")
    path(ax, [(331, 1095), (331, 1322), (480, 1322)], GREY, label="every turn", lpos=(405, 1322))
    path(ax, [(1269, 1163), (1269, 1322), (1120, 1322)], GREY, label="every prediction", lpos=(1195, 1322))

    # legend
    ax.plot([32, 62], [1356, 1356], color=LINE, lw=1.6)
    ax.text(68, 1356, "main flow", fontsize=8, va="center", color="#444444")
    ax.plot([150, 180], [1356, 1356], color=RED, lw=1.6, ls=(0, (4, 3)))
    ax.text(186, 1356, "reply to the user without retrieval", fontsize=8, va="center", color="#444444")

    out = os.path.join(HERE, "architecture.png")
    fig.savefig(out, dpi=100, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
