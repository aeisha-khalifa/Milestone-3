"""Shared look for the Streamlit app: CSS, the page header and small HTML helpers.

Colours and fonts live in .streamlit/config.toml; this file only adds what the theme
options cannot express (header banner, chips, card spacing).
"""
from html import escape

import streamlit as st


F1_RED = "#E10600"
CARBON = "#15151E"

INTENT_LABELS = {
    "driver_performance": "Driver performance",
    "constructor_performance": "Constructor performance",
    "head_to_head": "Head-to-head",
    "race_circuit_facts": "Race & circuit facts",
    "qualifying_grid": "Qualifying & grid",
    "pit_stops_strategy": "Pit stops & strategy",
    "season_history": "Season & history",
    "retirements_status": "Retirements & status",
    "podium_prediction": "Podium prediction",
    "out_of_scope": "Out of scope"
}

SLOT_LABELS = {
    "driver_id": "Driver",
    "driver_id_2": "Second driver",
    "constructor_id": "Constructor",
    "circuit_id": "Circuit",
    "gp_name": "Grand Prix",
    "year": "Season",
    "year_from": "From",
    "year_to": "To",
    "before_year": "Before",
    "after_year": "After"
}


_CSS = f"""
<style>
/* page width and spacing */
.block-container {{ padding-top: 3.2rem; max-width: 1200px; }}

/* header banner */
.f1-hero {{
    background: linear-gradient(120deg, {CARBON} 0%, #2A2A36 70%, #3A0A0A 100%);
    border-radius: 14px;
    padding: 1.4rem 1.8rem 1.3rem;
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
}}
.f1-hero::before {{
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px;
    background: {F1_RED};
}}
.f1-hero::after {{
    content: ""; position: absolute; right: -40px; top: 0; bottom: 0; width: 220px;
    background: repeating-linear-gradient(115deg, rgba(225,6,0,.18) 0 14px, transparent 14px 28px);
}}
.f1-hero h1 {{
    color: #FFFFFF; font-size: 1.85rem; margin: 0; padding: 0; letter-spacing: -0.02em;
}}
.f1-hero p {{ color: #B9B9C3; margin: .35rem 0 0; font-size: .95rem; }}
.f1-hero .f1-tag {{
    display: inline-block; background: {F1_RED}; color: #fff; font-weight: 700;
    font-size: .7rem; letter-spacing: .12em; padding: .15rem .55rem; border-radius: 4px;
    margin-bottom: .55rem;
}}

/* chips */
.f1-chips {{ display: flex; flex-wrap: wrap; gap: .35rem; margin: .1rem 0 .4rem; }}
.f1-chip {{
    display: inline-flex; align-items: center; gap: .3rem;
    background: #FFFFFF; border: 1px solid #E4E4E0; border-radius: 999px;
    padding: .12rem .6rem; font-size: .8rem; color: {CARBON};
}}
.f1-chip b {{ font-weight: 600; color: #6B6B76; white-space: nowrap; }}
.f1-chip.intent {{ background: {CARBON}; color: #fff; border-color: {CARBON}; }}
.f1-chip.cache {{ background: #FFF4F3; border-color: #F7C9C6; }}

/* section label */
.f1-label {{
    font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
    color: #8A8A94; margin: .2rem 0 .35rem;
}}

/* model answer header */
.f1-model {{
    display: flex; align-items: center; gap: .5rem; font-weight: 700; font-size: .95rem;
    margin-bottom: .35rem;
}}
.f1-model .dot {{ width: 9px; height: 9px; border-radius: 50%; background: {F1_RED}; }}
.f1-stats {{ color: #8A8A94; font-size: .78rem; margin-top: .4rem; }}

/* sidebar */
section[data-testid="stSidebar"] .f1-chip {{
    background: #22222C; border-color: #2E2E3A; color: #F4F4F5;
}}
section[data-testid="stSidebar"] .f1-chip b {{ color: #9A9AA6; }}
section[data-testid="stSidebar"] .f1-label {{ color: #9A9AA6; }}
section[data-testid="stSidebar"] .f1-brand {{
    font-weight: 800; font-size: 1.05rem; color: #fff; letter-spacing: -0.01em;
    border-left: 4px solid {F1_RED}; padding-left: .6rem; margin: .2rem 0 1rem;
}}

/* chat messages a little roomier */
[data-testid="stChatMessage"] {{ padding: .9rem 1rem; border-radius: 12px; }}
</style>
"""


def apply_styles():

    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title, subtitle, tag="GRAPH-RAG · MILESTONE 3"):

    st.markdown(
        f'<div class="f1-hero"><span class="f1-tag">{escape(tag)}</span>'
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True
    )


def label(text):

    st.markdown(f'<div class="f1-label">{escape(text)}</div>', unsafe_allow_html=True)


def intent_label(intent):

    return INTENT_LABELS.get(intent, intent or "—")


def chips(entities, intent=None, cached=()):
    """Intent + entity chips. `cached` = slots that came from the session cache."""

    parts = []

    if intent:
        parts.append(f'<span class="f1-chip intent">{escape(intent_label(intent))}</span>')

    for key, value in (entities or {}).items():

        if value is None:
            continue

        css = "f1-chip cache" if key in cached else "f1-chip"
        name = SLOT_LABELS.get(key, key.replace("_", " ").title())
        suffix = " ↺" if key in cached else ""

        parts.append(
            f'<span class="{css}"><b>{escape(name)}</b>{escape(str(value))}{suffix}</span>'
        )

    if parts:
        st.markdown(f'<div class="f1-chips">{"".join(parts)}</div>', unsafe_allow_html=True)
