"""Static checks of the Section 2 rules. No database needed:  python -m evaluation.check_requirements

Checks every template's Cypher text against the Milestone 3 brief and the Milestone 2 schema.
"""
import re

from src.templates import INTENTS, RETRIEVAL_INTENTS, TEMPLATES, templates_for

# ---- Milestone 2 schema, copied from the Milestone 2 brief (not from our own code) -------------
PROPS = {
    "Driver": "driverId driverRef number code forename surname dob nationality",
    "Constructor": "constructorId constructorRef constructor_name constructor_nationality",
    "Circuit": "circuitId circuitRef circuit_name circuit_loc circuit_country lat lng alt",
    "Season": "year", "Status": "statusId status",
    "Race": "raceId year round name date time",
    "Result": "resultId number grid position positionText positionOrder points laps time milliseconds fastestLap rank fastestLapTime fastestLapSpeed",
    "Qualifying": "qualifyId number position q1 q2 q3",
    "PitStop": "eventId stop lap time duration milliseconds",
}
PROPS = {k: set(v.split()) for k, v in PROPS.items()}
RELS = {("Race", "AT_CIRCUIT", "Circuit"), ("Race", "IN_SEASON", "Season"),
        ("Result", "FOR_RACE", "Race"), ("Result", "BY_DRIVER", "Driver"),
        ("Result", "FOR_CONSTRUCTOR", "Constructor"), ("Result", "HAS_STATUS", "Status"),
        ("Qualifying", "FOR_RACE", "Race"), ("Qualifying", "BY_DRIVER", "Driver"),
        ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"), ("PitStop", "FOR_RACE", "Race"),
        ("PitStop", "BY_DRIVER", "Driver")}
AGGREGATES = re.compile(r"\b(count|sum|avg|min|max|collect)\s*\(", re.I)
WRITE_CLAUSES = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|DETACH|LOAD CSV|CALL)\b")


def var_labels(cy):
    m = {}
    for var, label in re.findall(r"\((\w+):(\w+)", cy):
        m[var] = label
    return m


def check_schema(t):
    cy, errs = t.cypher, []
    labels = var_labels(cy)
    for label in set(labels.values()):
        if label not in PROPS:
            errs.append(f"unknown label {label}")
    for label, props in re.findall(r"\(\w+:(\w+)\s*\{([^}]*)\}\)", cy):
        for key in re.findall(r"(\w+)\s*:", props):
            if key not in PROPS.get(label, set()):
                errs.append(f"unknown property {label}.{key}")
    for var, prop in re.findall(r"\b(\w+)\.(\w+)\b", cy):
        if var in labels and labels[var] in PROPS and prop not in PROPS[labels[var]]:
            errs.append(f"unknown property {labels[var]}.{prop}")
    # relationship directions: every  (a)-[:R]->(b)  or  (a)<-[:R]-(b)
    for left, arrow_l, rel, arrow_r, right in re.findall(r"(?=\((\w+)[^()]*\)(<?)-\[:(\w+)\]-(>?)\((\w+))", cy):   # overlapping: checks EVERY link of a chain
        src, dst = (right, left) if arrow_l == "<" else (left, right)
        if not arrow_l and not arrow_r:
            errs.append(f"undirected relationship {rel}")
        if src in labels and dst in labels and (labels[src], rel, labels[dst]) not in RELS:
            errs.append(f"direction/type not in M2 schema: ({labels[src]})-[:{rel}]->({labels[dst]})")
    return errs


def split_top_level(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    return out + [cur]


def check_named_columns(t):
    ret = t.cypher.rsplit("RETURN", 1)[1]
    ret = re.split(r"\n\s*(ORDER BY|LIMIT)\b", ret)[0]
    errs = []
    for item in split_top_level(ret):
        item = item.strip()
        if item and " AS " not in item and not re.fullmatch(r"\w+", item):
            errs.append(f"unnamed column: {item[:50]}")
    return errs


# Templates that return at most ONE row by construction (every grouping key is fixed by an ID filter),
# so an ORDER BY would be meaningless. Every other template must sort fully: Cypher guarantees no row
# order without ORDER BY, so a missing one makes results differ between engines and between runs.
SINGLE_ROW = {"driver_season_summary", "driver_career_summary", "driver_results_at_circuit",
              "constructor_season_summary", "constructor_reliability", "head_to_head_all_races",
              "circuit_race_history", "circuit_location", "circuit_front_row_conversion",
              "driver_pole_positions", "driver_q3_appearances", "driver_pit_stop_average",
              "season_drivers", "team_changes_between_seasons", "constructor_mechanical_rate"}


def main():
    problems = []

    def fail(msg):
        problems.append(msg); print("FAIL", msg)

    # ---- counts required by the brief --------------------------------------------------------
    if len(INTENTS) < 10: fail(f"only {len(INTENTS)} intents")
    for i in ("podium_prediction", "out_of_scope"):
        if i not in INTENTS: fail(f"missing intent {i}")
    for i in RETRIEVAL_INTENTS:
        n = len(templates_for(i))
        if n < 4: fail(f"intent {i} has {n} templates (<4 different questions)")
    multi_hop = [t.name for t in TEMPLATES.values() if t.hops >= 2]
    multi_entity = [t.name for t in TEMPLATES.values() if len(t.entities) > 1]
    new = [t.name for t in TEMPLATES.values() if not t.based_on_m2]
    if len(multi_hop) < 3: fail("fewer than 3 templates cross 2+ hops")
    if len(multi_entity) < 2: fail("fewer than 2 templates take more than one entity")
    if len(new) < 6: fail("fewer than 6 templates new relative to Milestone 2")
    # ---- per template -------------------------------------------------------------------------
    for t in TEMPLATES.values():
        cy = t.cypher
        used = set(re.findall(r"\$(\w+)", cy))
        declared = set(t.all_params) | {k for k, _ in t.constants}
        if used - declared: fail(f"{t.name}: undeclared parameters {sorted(used - declared)}")
        if declared - used: fail(f"{t.name}: declared but unused parameters {sorted(declared - used)}")
        if "@" in cy or "{}" in cy or "%s" in cy: fail(f"{t.name}: unresolved placeholder in Cypher")
        if re.search(r"'[^']*\b(Hamilton|Verstappen|Leclerc|Silverstone|Monza)\b", cy): fail(f"{t.name}: hard-coded entity in Cypher")
        if WRITE_CLAUSES.search(cy): fail(f"{t.name}: contains a write/admin clause")
        if not re.search(r"\bLIMIT\s+\d+\s*$", cy) and not AGGREGATES.search(cy):
            fail(f"{t.name}: ends with neither LIMIT nor an aggregation")
        if t.name not in SINGLE_ROW and "ORDER BY" not in cy:
            fail(f"{t.name}: can return several rows but has no ORDER BY (row order would be undefined)")
        if t.name in SINGLE_ROW and "ORDER BY" in cy:
            fail(f"{t.name}: listed as single-row but has ORDER BY; update SINGLE_ROW")
        for e in check_schema(t): fail(f"{t.name}: {e}")
        for e in check_named_columns(t): fail(f"{t.name}: {e}")
        if not t.scope.strip(): fail(f"{t.name}: no scope text")
        if not t.example_question or not t.example_params: fail(f"{t.name}: no example")
        if t.graph_cypher:
            for e in check_schema(type("X", (), {"cypher": t.graph_cypher})()): fail(f"{t.name} (graph): {e}")
            if not re.search(r"\bLIMIT\s+\d+\s*$", t.graph_cypher): fail(f"{t.name}: graph query without LIMIT")
    print(f"intents: {len(INTENTS)} ({len(RETRIEVAL_INTENTS)} retrieval + podium_prediction + out_of_scope)")
    print(f"templates: {len(TEMPLATES)}; per intent: " + ", ".join(f"{i}={len(templates_for(i))}" for i in RETRIEVAL_INTENTS))
    print(f"templates crossing 2+ hops: {len(multi_hop)}; taking more than one entity: {len(multi_entity)}; "
          f"new relative to the 5 Milestone 2 queries: {len(new)} of {len(TEMPLATES)}")
    print("RESULT:", "all checks passed" if not problems else f"{len(problems)} problem(s)")
    return len(problems)


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)