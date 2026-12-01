"""Retrieval layer: choose the template, validate the entities, run the Cypher, handle empty results.

Pipeline contract with the rest of the app
  input : intent (label from templates.INTENTS), the user message, and an `entities` dict
  output: a result dict (see run_template) that the LLM layer and the UI both consume.

Entity keys the extractor must use (all optional unless a template needs them):
  driver_id, driver_id_2, constructor_id, circuit_id, gp_name (canonical Race.name), year,
  year_from, year_to, before_year (exclusive), after_year (exclusive)
"""
from __future__ import annotations

import re

from src import db
from src.templates import TEMPLATES, Template, templates_for

NO_DATA_MESSAGE = "The knowledge graph has no data for that question."

# Parameter name -> entity type, used to ask the user a precise clarification question.
PARAM_TO_ENTITY = {
    "driver_id": "driver", "driver_id_2": "second driver", "constructor_id": "constructor",
    "circuit_id": "circuit", "gp_name": "Grand Prix name", "year": "season (year)",
    "year_from": "start season", "year_to": "end season",
}


class MissingParameter(ValueError):
    """A required entity is missing. The UI must ask the user instead of guessing."""

    def __init__(self, template: str, missing: list[str]):
        self.template = template
        self.missing = missing
        self.entity_types = [" or ".join(PARAM_TO_ENTITY.get(p, p) for p in m.split(" or ")) for m in missing]
        super().__init__(f"Template '{template}' still needs: {', '.join(self.entity_types)}")


class NoTemplate(LookupError):
    """The intent has no retrieval template (e.g. podium_prediction or out_of_scope)."""


# --------------------------------------------------------------------------------------
# 1. Entity normalisation
# --------------------------------------------------------------------------------------
def normalise_entities(template: Template, entities: dict) -> dict:
    """Map the extractor's output onto the parameters this template actually declares.

    * 'in 2020'            -> year=2020  becomes year_from=year_to=2020 for range templates
    * 'before 2020'        -> before_year=2020 becomes year_to=2019
    * 'after 2015'         -> after_year=2015  becomes year_from=2016
    * empty strings / None are treated as 'not provided'
    """
    e = {k: v for k, v in entities.items() if v not in (None, "")}
    declared = set(template.all_params)
    if "before_year" in e and "year_to" not in e:
        e["year_to"] = int(e["before_year"]) - 1
    if "after_year" in e and "year_from" not in e:
        e["year_from"] = int(e["after_year"]) + 1
    # 'in 2020' only becomes a one-year range for templates where the range is optional. A template
    # that REQUIRES two seasons (team changes) must not accept a single year.
    if "year" in e and "year" not in declared and {"year_from", "year_to"} <= set(template.optional):
        e.setdefault("year_from", e["year"])
        e.setdefault("year_to", e["year"])
    return e


def _missing(template: Template, e: dict) -> list[str]:
    missing = [p for p in template.required if p not in e]
    for group in template.require_any:
        if not any(p in e for p in group):
            missing.append(group[0] if len(group) == 1 else " or ".join(group))
    return missing


# --------------------------------------------------------------------------------------
# 2. Template selection inside an intent
# --------------------------------------------------------------------------------------
KNOWN_ENTITY_KEYS = set(PARAM_TO_ENTITY) | {"before_year", "after_year"}
_DERIVED_FROM = {"year": ("year_from", "year_to"), "before_year": ("year_to",), "after_year": ("year_from",)}
KEYWORD_WEIGHT, DIRECT_CREDIT, DERIVED_CREDIT, IGNORED_PENALTY = 3.0, 1.0, 0.5, -5.0


def _keyword_hits(template: Template, text: str) -> int:
    """Whole-word-start matching, so 'at' cannot fire inside 'what' while stems like 'reliab' still work."""
    return sum(1 for kw in template.keywords if re.search(r"(?<!\w)" + re.escape(kw.strip()), text))


def _entity_credit(template: Template, entities: dict) -> float:
    """Reward a template for using what the user said; punish it for ignoring an entity they gave.

      +1.0   the template declares that entity directly            (year -> template takes `year`)
      +0.5   the entity can be derived into a range it takes       (year -> optional year_from/year_to)
      -5.0   the template cannot use the entity at all             (constructor given, template has none)
    The penalty outweighs a keyword hit (3.0): ignoring a name the user typed is worse than missing a synonym.
    """
    declared, total = set(template.all_params), 0.0
    for key, value in entities.items():
        if value in (None, "") or key not in KNOWN_ENTITY_KEYS:
            continue
        if key in declared:
            total += DIRECT_CREDIT
        elif key in _DERIVED_FROM and all(k in template.optional for k in _DERIVED_FROM[key]):
            total += DERIVED_CREDIT
        else:
            total += IGNORED_PENALTY
    return total


def select_template(intent: str, message: str, entities: dict) -> str:
    """Pick the template of `intent` that best fits the message and the entities (deterministic, no model).

      runnable = every required entity is present (after normalisation)
      score    = 3 * keyword hits + entity credit (see _entity_credit)
    Highest score wins; ties go to the template with more required entities, then registration order.
    If no template is runnable, the closest one (fewest missing entities, then most keyword hits) is
    chosen and MissingParameter is raised so the UI can ask the user.
    """
    candidates = templates_for(intent)
    if not candidates:
        raise NoTemplate(f"Intent '{intent}' has no retrieval templates")
    text = " " + re.sub(r"\s+", " ", message.lower()) + " "
    scored = []
    for order, t in enumerate(candidates):
        hits = _keyword_hits(t, text)
        miss = _missing(t, normalise_entities(t, entities))
        score = KEYWORD_WEIGHT * hits + _entity_credit(t, entities)
        scored.append((t, hits, score, miss, order))
    runnable = [s for s in scored if not s[3]]
    if runnable:
        best = max(runnable, key=lambda s: (s[2], len(s[0].required), -s[4]))
        return best[0].name
    t, _h, _s, miss, _o = min(scored, key=lambda s: (len(s[3]), -s[1], s[4]))
    raise MissingParameter(t.name, miss)


# --------------------------------------------------------------------------------------
# 3. Running a template
# --------------------------------------------------------------------------------------
def _tidy_rows(rows: list[dict]) -> list[dict]:
    """Lists of text come back in arbitrary order from collect(); sort them so results are stable."""
    for row in rows:
        for k, v in row.items():
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                row[k] = sorted(v)
    return rows


def run_template(name: str, entities: dict, run_query=None) -> dict:
    """Run one template. Returns everything the LLM layer, UI and log need:

    {template, intent, description, scope, cypher, params, rows, has_data, message, graph}
      * rows == [] and has_data == False  -> say NO_DATA_MESSAGE; do NOT let the LLM answer from memory.
      * graph = {"nodes","edges","statements"} for list-style templates that return graph facts, else None.
    """
    run_query = run_query or db.run_query
    t = TEMPLATES[name]
    e = normalise_entities(t, entities)
    missing = _missing(t, e)
    if missing:
        raise MissingParameter(name, missing)

    params = {p: e.get(p) for p in t.all_params}      # absent optional -> None (Cypher null)
    params.update(dict(t.constants))
    rows = _tidy_rows(run_query(t.cypher, params))
    has_data = bool(rows)
    graph = None
    if has_data and t.graph_cypher:
        graph = build_subgraph(run_query(t.graph_cypher, params))
    return {
        "template": t.name, "intent": t.intent, "description": t.description, "scope": t.scope,
        "cypher": t.cypher, "params": params, "rows": rows, "has_data": has_data,
        "message": None if has_data else NO_DATA_MESSAGE, "graph": graph,
    }


def retrieve(intent: str, message: str, entities: dict, run_query=None) -> dict:
    """select_template + run_template in one call (what the app calls for an in-domain question)."""
    return run_template(select_template(intent, message, entities), entities, run_query)


# --------------------------------------------------------------------------------------
# 4. Subgraph for the retrieval trace (nodes, edges, relationship statements)
# --------------------------------------------------------------------------------------
# column prefix -> (label, id column, name column)
_NODE_COLUMNS = {
    "Result": ("result_id", None), "PitStop": ("event_id", None),
    "Race": ("race_id", "race_name"), "Driver": ("driver_id", "driver_name"),
    "Constructor": ("constructor_id", "constructor_name"), "Status": ("status_id", "status_name"),
}
# (source label, relationship, target label): directions exactly as in the Milestone 2 schema
_EDGE_TYPES = [
    ("Result", "FOR_RACE", "Race"), ("Result", "BY_DRIVER", "Driver"),
    ("Result", "FOR_CONSTRUCTOR", "Constructor"), ("Result", "HAS_STATUS", "Status"),
    ("PitStop", "FOR_RACE", "Race"), ("PitStop", "BY_DRIVER", "Driver"),
]


def build_subgraph(graph_rows: list[dict]) -> dict:
    nodes: dict[tuple, dict] = {}
    edges: list[dict] = []
    seen_edges = set()
    for row in graph_rows:
        present = {}
        for label, (id_col, name_col) in _NODE_COLUMNS.items():
            if row.get(id_col) is None:
                continue
            key = (label, row[id_col])
            name = row.get(name_col) if name_col else None
            detail = None
            if label == "Result":
                name = str(row[id_col])
                detail = row.get("finishing_position") or row.get("places_gained") or row.get("laps_completed")
            elif label == "PitStop":
                name = str(row[id_col])
                detail = row.get("milliseconds")
            nodes.setdefault(key, {"label": label, "id": row[id_col], "name": name, "detail": detail})
            present[label] = key
        for src, rel, dst in _EDGE_TYPES:
            if src in present and dst in present and (present[src], rel, present[dst]) not in seen_edges:
                seen_edges.add((present[src], rel, present[dst]))
                edges.append({"source": f"{src}:{present[src][1]}", "type": rel, "target": f"{dst}:{present[dst][1]}"})
    by_key = {f"{n['label']}:{n['id']}": n for n in nodes.values()}
    statements = sorted({f"({e['source'].split(':')[0]})-[:{e['type']}]->({e['target'].split(':')[0]})" for e in edges})
    instance_statements = [
        f"({by_key[e['source']]['label']} {by_key[e['source']]['name']})-[:{e['type']}]->"
        f"({by_key[e['target']]['label']} {by_key[e['target']]['name']})" for e in edges]
    return {"nodes": list(nodes.values()), "edges": edges,
            "statements": statements, "instance_statements": instance_statements}