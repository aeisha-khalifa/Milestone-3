"""Parameterised Cypher templates: Section 2 of the Milestone 3 brief.

Rules this file follows (all from the brief):
  * The language model never writes Cypher. Every template is fixed text; only $parameters change.
  * Milestone 2 schema and relationship directions are used unchanged:
      (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)      (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
      (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor) (Result)-[:HAS_STATUS]->(Status)
      (Race)-[:AT_CIRCUIT]->(Circuit)                       (Race)-[:IN_SEASON]->(Season)
  * Every template returns named columns and ends with an aggregation or a LIMIT.
  * Every template has a non-aggregated grouping column, so a match-less query returns ZERO rows
    (an aggregate-only query would return one row of zeros and hide the "no data" case).

Conventions inherited from Milestone 1 / 2 (stated again in each template's `scope`):
  * A win is Result.position = 1. A podium is Result.positionOrder <= 3 (the Milestone 1 label).
  * Points cover Grand Prix results only (sprints are not in the graph).
  * A race START is a Result whose status is not "Did not qualify", "Did not prequalify" or "Withdrew".
  * "Finished ahead" compares positionOrder.
"""
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# Intent labels (the label set shared with the intent classifiers: 8 retrieval + 2 special)
# --------------------------------------------------------------------------------------
INTENTS: dict[str, str] = {
    "driver_performance": "A driver's results: season or career points, wins and podiums; record or average finish at a circuit; best circuits.",
    "constructor_performance": "A team's results: season points, reliability over a period, best seasons, top drivers.",
    "head_to_head": "Comparing two drivers: teammate comparison in shared races, season or career comparison.",
    "race_circuit_facts": "Facts about a race or circuit: winner and podium, races held, location, most wins at a circuit.",
    "qualifying_grid": "Qualifying and grid: pole positions, places gained from the grid, Q3 appearances, front-row conversion.",
    "pit_stops_strategy": "Pit stops: fastest stops in a race or season, average stops per driver, stop counts.",
    "season_history": "Season-level history: points leader, drivers in a season, team changes, a driver's team history.",
    "retirements_status": "Why and how often cars did not finish: reasons for retiring, mechanical retirement rate, who retired in a race.",
    "podium_prediction": "A request to predict whether a driver finishes on the podium in a given race (routes to the prediction view).",
    "out_of_scope": "Anything the knowledge graph cannot answer, or that is not about Formula 1 results.",
}
RETRIEVAL_INTENTS = tuple(i for i in INTENTS if i not in ("podium_prediction", "out_of_scope"))

# --------------------------------------------------------------------------------------
# Reusable, fixed Cypher fragments (static text; never built from user input)
# --------------------------------------------------------------------------------------
_NON_STARTERS = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
_FRAGMENTS = {
    "@YEARS@": "($year_from IS NULL OR ra.year >= $year_from) AND ($year_to IS NULL OR ra.year <= $year_to)",
    "@RACE@": ("ra.year = $year AND ($gp_name IS NULL OR toLower(ra.name) = toLower($gp_name)) "
               "AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)"),
    "@BEFORE@": "($before_date IS NULL OR ra.date < date($before_date))",   # strictly before a race date (ISO text)
    "@STARTED@": f"NOT st.status IN {_NON_STARTERS}",
    "@DNF@": (f"st.status <> 'Finished' AND NOT (st.status STARTS WITH '+') AND NOT st.status IN {_NON_STARTERS}"),
}


def _q(text: str) -> str:
    for token, value in _FRAGMENTS.items():
        text = text.replace(token, value)
    return text.strip()


# Statuses counted as a mechanical failure: copied unchanged from the Milestone 1 notebook (Q3).
MECHANICAL_STATUSES = sorted({
    'Engine', 'Gearbox', 'Transmission', 'Clutch', 'Hydraulics', 'Electrical', 'Radiator',
    'Suspension', 'Brakes', 'Differential', 'Overheating', 'Mechanical', 'Throttle', 'Steering',
    'Technical', 'Electronics', 'Exhaust', 'Oil leak', 'Water leak', 'Fuel pressure', 'Fuel pump',
    'Oil pressure', 'Driveshaft', 'Drivetrain', 'Turbo', 'Power Unit', 'Power loss', 'ERS',
    'Water pressure', 'Fuel system', 'Cooling system', 'Brake duct', 'Vibrations', 'Battery',
    'Ignition', 'Pneumatics', 'Engine fire', 'Fuel leak', 'Oil pump', 'Water pump',
    'Spark plugs', 'CV joint', 'Halfshaft'})



def pattern_hops(cypher: str) -> int:
    """Diameter (in relationships) of the graph formed by the variables of the query's patterns."""
    edges = set()
    for left, right in re.findall(r"(?=\((\w+)[^()]*\)<?-\[:\w+\]-[>]?\((\w+))", cypher):
        edges.add((left, right))
    adj: dict[str, set] = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    best = 0
    for start in adj:                                   # BFS from every node; the patterns are tiny
        dist, queue = {start: 0}, [start]
        for node in queue:
            for nxt in adj[node]:
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        best = max(best, max(dist.values()))
    return best


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    description: str
    example_question: str
    example_params: dict          # what the entity extractor would hand over for example_question
    entities: tuple               # entity TYPES needed: driver / constructor / circuit / race / season
    cypher: str
    required: tuple = ()          # parameters that must be present
    optional: tuple = ()          # parameters that default to null
    require_any: tuple = ()       # groups: at least one parameter of each group must be present
    keywords: tuple = ()          # routing hints (lower-case substrings) used to choose between templates of an intent
    scope: str = ""               # what the figures cover / exclude; passed to the language model
    constants: tuple = ()         # (name, value) pairs passed as parameters, e.g. the mechanical-status list
    based_on_m2: str = ""         # which Milestone 2 verification query this generalises, "" = new
    graph_cypher: str = ""        # optional second query that returns edges, for drawing the subgraph

    @property
    def hops(self) -> int:
        """Longest chain of relationships in the MATCH pattern (the diameter of the pattern graph).

        Computed from the Cypher, not typed by hand. Result -> Race -> Circuit alone is 2; adding the
        Driver on the other side of the Result makes it 3.
        """
        return pattern_hops(self.cypher)

    @property
    def all_params(self) -> tuple:
        any_params = tuple(p for group in self.require_any for p in group)
        return tuple(dict.fromkeys(self.required + self.optional + any_params))


TEMPLATES: dict[str, Template] = {}


def _add(**kw) -> Template:
    kw["cypher"] = _q(kw["cypher"])
    if kw.get("graph_cypher"):
        kw["graph_cypher"] = _q(kw["graph_cypher"])
    t = Template(**kw)
    assert t.name not in TEMPLATES, t.name
    assert t.intent in RETRIEVAL_INTENTS, t.intent
    TEMPLATES[t.name] = t
    return t


_RACE_ARGS = dict(required=("year",), require_any=(("gp_name", "circuit_id"),))
_RACE_NOTE = ("A race is chosen by year plus Grand Prix name or circuit; if a circuit hosted two races "
              "that year (e.g. 2020), both are returned and labelled by race name. ")
_SHARED = "Shared drives (1950-1978) can give one driver more than one result in a race. "

# ======================================================================================
# 1. driver_performance
# ======================================================================================
_add(name="driver_season_summary", intent="driver_performance",
     description="A driver's races started, points, wins and podiums in one season.",
     example_question="How many podiums did Leclerc get in 2022?",
     example_params={"driver_id": 844, "year": 2022},
     entities=("driver", "season"), based_on_m2="Q1 (season points and wins, one driver)",
     required=("driver_id", "year"), optional=("before_date",),
     keywords=("season", "points", "wins", "podium", "score"),
     scope="Grand Prix results only (no sprints). Podium = finishing position 1-3; win = position 1. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_career_summary", intent="driver_performance",
     description="A driver's career (or year-range) races started, points, wins and podiums.",
     example_question="How many career podiums does Hamilton have?",
     example_params={"driver_id": 1},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to", "before_date"),
     keywords=("career", "overall", "in total", "all time", "ever"),
     scope="Grand Prix results in the graph only (1950-2024, no sprints). Podium = position 1-3. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver,
       min(ra.year) AS first_season, max(ra.year) AS last_season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_results_at_circuit", intent="driver_performance",
     description="A driver's starts, wins, podiums and average finishing position at one circuit.",
     example_question="How many wins did Hamilton have at Silverstone before 2020?",
     example_params={"driver_id": 1, "circuit_id": 9, "year_to": 2019},
     entities=("driver", "circuit"), based_on_m2="Q4 (average finish at a circuit), now for any driver",
     required=("driver_id", "circuit_id"), optional=("year_from", "year_to", "before_date"),
     keywords=("circuit", "track", "average finish", "avg finish", "average position", "average finishing"),
     scope="Grand Prix results only. A 'before' cut-off leaves out that year (or date) and everything after it. Average finish uses the final classification order. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver, ci.circuit_name AS circuit,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       round(avg(r.positionOrder) * 100) / 100.0 AS avg_finish,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_best_circuits", intent="driver_performance",
     description="The circuits where a driver won most often (top 5).",
     example_question="Where has Verstappen won the most races?",
     example_params={"driver_id": 830},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("where", "which circuit", "which track", "best circuit", "most successful", "favourite", "favorite",
               "won at most", "most often", "strongest track"),
     scope="Top 5 circuits by wins, then podiums, in Grand Prix results only. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver, ci.circuit_name AS circuit,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
ORDER BY wins DESC, podiums DESC, circuit ASC
LIMIT 5
""")

# ======================================================================================
# 2. constructor_performance
# ======================================================================================
_add(name="constructor_season_summary", intent="constructor_performance",
     description="A constructor's points, wins and podiums in one season.",
     example_question="How many points did Ferrari score in 2022?",
     example_params={"constructor_id": 6, "year": 2022},
     entities=("constructor", "season"), required=("constructor_id", "year"), keywords=("points", "season", "wins", "podium", "scored"),
     scope="Grand Prix results only (no sprints). Counts both cars; wins and podiums are per car result, so a 1-2 finish is 2 podiums.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year})
RETURN c.constructor_name AS constructor, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races
""")

_add(name="constructor_reliability", intent="constructor_performance",
     description="Share of a constructor's race entries that ended with a classified finish.",
     example_question="How reliable was Williams between 2014 and 2021?",
     example_params={"constructor_id": 3, "year_from": 2014, "year_to": 2021},
     entities=("constructor", "season"), based_on_m2="Q2 (reliability), now for any one constructor",
     required=("constructor_id",), optional=("year_from", "year_to", "before_date"),
     keywords=("reliab", "dependab", "finish rate", "classified", "how often did they finish"),
     scope="Entry = a car in a race. Classified = status 'Finished' or a lapped finish ('+N Laps'). Reliability = classified / entries (0 to 1). Grand Prix results only.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @BEFORE@
WITH c, count(r) AS entries,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified
RETURN c.constructor_name AS constructor, entries, classified,
       round(toFloat(classified) / entries * 10000) / 10000.0 AS reliability
""")

_add(name="constructor_best_seasons", intent="constructor_performance",
     description="A constructor's five highest-scoring seasons.",
     example_question="What were McLaren's best seasons?",
     example_params={"constructor_id": 1},
     entities=("constructor",), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("best season", "strongest season", "most successful season", "which season", "best year", "which year", "strongest year", "peak"),
     scope="Ranked by Grand Prix points (no sprints), then wins. Points systems changed over the years, so totals from different eras are not directly comparable.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE @YEARS@
RETURN c.constructor_name AS constructor, s.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, season ASC
LIMIT 5
""")

_add(name="constructor_top_drivers", intent="constructor_performance",
     description="The five drivers who scored the most points for a constructor.",
     example_question="Which drivers scored the most points for Ferrari between 2010 and 2019?",
     example_params={"constructor_id": 6, "year_from": 2010, "year_to": 2019},
     entities=("constructor", "season"), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("which driver", "who scored", "top driver", "best driver", "most points for", "drivers scored", "highest scoring", "top scorer", "scored the most", "highest-scoring"),
     scope="Points scored for that constructor only (a driver's points for other teams are not counted). Grand Prix results only.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@
RETURN c.constructor_name AS constructor, d.forename + ' ' + d.surname AS driver,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 3. head_to_head
# ======================================================================================
_add(name="head_to_head_all_races", intent="head_to_head",
     description="How often one driver finished ahead of another in races both entered (any team).",
     example_question="How often did Verstappen finish ahead of Hamilton?",
     example_params={"driver_id": 830, "driver_id_2": 1},
     entities=("driver", "driver"), required=("driver_id", "driver_id_2"), optional=("year_from", "year_to"),
     keywords=("finish ahead", "finished ahead", "ahead of", "beat", "more often", "head to head", "head-to-head"),
     scope="Only races where both drivers have a result. 'Ahead' compares the final classification order (positionOrder), so a retirement counts as behind a finisher. " + _SHARED,
     cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_id_2})
WHERE @YEARS@
RETURN d1.forename + ' ' + d1.surname AS driver_1, d2.forename + ' ' + d2.surname AS driver_2,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
       count(DISTINCT ra) AS shared_races
""")

_add(name="teammate_head_to_head", intent="head_to_head",
     description="Teammate comparison: shared races for the same constructor and who finished ahead.",
     example_question="Who finished ahead more often, Norris or Ricciardo at McLaren?",
     example_params={"driver_id": 846, "driver_id_2": 817, "constructor_id": 1},
     entities=("driver", "driver", "constructor"), based_on_m2="Q3 (Hamilton vs Bottas), now for any two drivers",
     required=("driver_id", "driver_id_2"), optional=("constructor_id", "year_from", "year_to"),
     keywords=("teammate", "team mate", "team-mate", "same team", "same car", "partner",
               "finish ahead", "finished ahead", "ahead of", "beat", "more often", "head to head", "head-to-head"),
     scope="Only races where both drove for the same constructor. 'Ahead' compares the final classification order (positionOrder). " + _SHARED,
     cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_id_2}),
      (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND @YEARS@
RETURN d1.forename + ' ' + d1.surname AS driver_1, d2.forename + ' ' + d2.surname AS driver_2,
       c.constructor_name AS constructor,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
       count(DISTINCT ra) AS shared_races
ORDER BY shared_races DESC, constructor ASC
LIMIT 10
""")

_add(name="season_driver_comparison", intent="head_to_head",
     description="Two drivers' points, wins and podiums in one season, side by side.",
     example_question="Who scored more points in 2016, Hamilton or Rosberg?",
     example_params={"driver_id": 1, "driver_id_2": 3, "year": 2016},
     entities=("driver", "driver", "season"), required=("driver_id", "driver_id_2", "year"),
     keywords=("who scored more", "more points", "in the season", "that season"),
     scope="Grand Prix results only (no sprints). One row per driver, ordered by points.",
     cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year})
WHERE d.driverId IN [$driver_id, $driver_id_2]
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 2
""")

_add(name="career_comparison", intent="head_to_head",
     description="Two drivers' career (or year-range) wins, podiums and points, side by side.",
     example_question="Who has more career wins, Senna or Prost?",
     example_params={"driver_id": 102, "driver_id_2": 117},
     entities=("driver", "driver"), required=("driver_id", "driver_id_2"), optional=("year_from", "year_to"),
     keywords=("career", "more wins", "more podiums", "all time", "better record", "who has more"),
     scope="Grand Prix results in the graph only (1950-2024, no sprints). One row per driver, ordered by wins. " + _SHARED,
     cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE d.driverId IN [$driver_id, $driver_id_2] AND @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(r.points) AS points,
       count(DISTINCT ra) AS races_started
ORDER BY wins DESC, podiums DESC, driver ASC
LIMIT 2
""")

# ======================================================================================
# 4. race_circuit_facts
# ======================================================================================
_add(name="race_podium", intent="race_circuit_facts",
     description="The podium (and so the winner) of one race.",
     example_question="Who won the 2019 German Grand Prix?",
     example_params={"year": 2019, "gp_name": "German Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("won", "winner", "who won", "podium", "first place", "victory"),
     scope=_RACE_NOTE + "Podium = finishing position 1-3 in the final classification.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE @RACE@ AND r.positionOrder <= 3
RETURN ra.name AS race, ra.year AS season, r.positionOrder AS finishing_position,
       d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor
ORDER BY ra.round ASC, finishing_position ASC
LIMIT 6
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE @RACE@ AND r.positionOrder <= 3
RETURN r.resultId AS result_id, r.positionOrder AS finishing_position,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name,
       c.constructorId AS constructor_id, c.constructor_name AS constructor_name
ORDER BY ra.round ASC, finishing_position ASC
LIMIT 6
""")

_add(name="circuit_race_history", intent="race_circuit_facts",
     description="How many Grands Prix were held at a circuit, and in which years.",
     example_question="How many Grands Prix have been held at Monza?",
     example_params={"circuit_id": 14},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("how many", "races held", "held at", "hosted", "grands prix", "first race", "last race"),
     scope="Races recorded in the graph (1950-2024) under that circuit; the same circuit can host different Grand Prix names.",
     cypher="""
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE @YEARS@
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       count(ra) AS races_held, min(ra.year) AS first_year, max(ra.year) AS last_year
""")

_add(name="circuit_location", intent="race_circuit_facts",
     description="Where a circuit is: city, country, coordinates and altitude.",
     example_question="Where is Suzuka located?",
     example_params={"circuit_id": 22},
     entities=("circuit",), required=("circuit_id",),
     keywords=("where is", "located", "location", "country", "city", "altitude", "coordinates", "which country"),
     scope="Circuit properties stored in the graph (latitude, longitude in degrees, altitude in metres).",
     cypher="""
MATCH (ci:Circuit {circuitId: $circuit_id})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       ci.lat AS latitude, ci.lng AS longitude, ci.alt AS altitude_m
LIMIT 1
""")

_add(name="circuit_top_winners", intent="race_circuit_facts",
     description="The drivers with the most race wins at a circuit (top 5).",
     example_question="Who has won the most races at Monaco?",
     example_params={"circuit_id": 6},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("most wins", "won the most", "most successful", "winningest", "record", "most victories"),
     scope="Counts races won (position 1) in Grand Prix results at that circuit; top 5 by wins.",
     cypher="""
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE @YEARS@ AND r.position = 1
RETURN ci.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver,
       count(DISTINCT ra) AS wins
ORDER BY wins DESC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 5. qualifying_grid
# ======================================================================================

_add(name="race_biggest_gainers", intent="qualifying_grid",
     description="Drivers who gained the most places from their grid slot to the finish in one race (top 5).",
     example_question="Which driver gained the most places from the grid at Monza in 2021?",
     example_params={"year": 2021, "circuit_id": 14},
     entities=("race",), **_RACE_ARGS,
     keywords=("gained", "places", "overtak", "from the grid", "moved up", "climbed"),
     scope=_RACE_NOTE + "Places gained = grid slot minus final classification order. Pit-lane starters (grid 0) and non-starters are excluded.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND r.grid > 0 AND @STARTED@
RETURN ra.name AS race,
       d.forename + ' ' + d.surname AS driver,
       r.grid AS grid,
       r.positionOrder AS finish,
       r.grid - r.positionOrder AS places_gained
ORDER BY places_gained DESC, driver ASC, ra.raceId ASC
LIMIT 5
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND r.grid > 0 AND @STARTED@
RETURN r.resultId AS result_id,
       r.grid - r.positionOrder AS places_gained,
       ra.raceId AS race_id,
       ra.name AS race_name,
       d.driverId AS driver_id,
       d.forename + ' ' + d.surname AS driver_name
ORDER BY places_gained DESC, driver_name ASC, race_id ASC
LIMIT 5
""")


_add(name="driver_pole_positions", intent="qualifying_grid",
     description="How many times a driver started a race from pole position (grid slot 1).",
     example_question="How many pole positions did Hamilton get?",
     example_params={"driver_id": 1},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("pole",),
     scope="Pole = starting a Grand Prix from grid slot 1 (all seasons 1950-2024). If a grid penalty moved the fastest qualifier back, the pole is credited to whoever started first. Counts race starts only.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver,
       sum(CASE WHEN r.grid = 1 THEN 1 ELSE 0 END) AS poles,
       count(DISTINCT ra) AS races_started
""")

_add(name="circuit_front_row_conversion", intent="qualifying_grid",
     description="How often a front-row starter (grid 1 or 2) finished on the podium at a circuit.",
     example_question="How often does a front-row start turn into a podium at Monaco?",
     example_params={"circuit_id": 6},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("front row", "front-row", "convert", "grid 1", "from pole", "start on the front"),
     scope="Front row = grid slot 1 or 2 (the slot actually used on the grid). Podium = classified 1-3. The 1950-1960 Indianapolis 500 is excluded, as in Milestone 1.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE @YEARS@ AND r.grid IN [1, 2] AND ra.name <> 'Indianapolis 500'
WITH ci, count(r) AS front_row_starts,
     sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
RETURN ci.circuit_name AS circuit, front_row_starts, podiums,
       round(toFloat(podiums) / front_row_starts * 10000) / 10000.0 AS conversion_rate
""")

_add(name="driver_q3_appearances", intent="qualifying_grid",
     description="How many times a driver reached the Q3 session.",
     example_question="How many times did Alonso reach Q3 in 2018?",
     example_params={"driver_id": 4, "year_from": 2018, "year_to": 2018},
     entities=("driver", "season"), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("q3", "reach q3", "made it to q3", "top ten shootout"),
     scope="Based on Qualifying records only (from 1994). A driver reached Q3 when a Q3 time is recorded; the three-part knockout format only exists from 2006, so earlier seasons have no Q3.",
     cypher="""
MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (q)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@
RETURN d.forename + ' ' + d.surname AS driver,
       count(q) AS qualifying_sessions_recorded,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances
""")

# ======================================================================================
# 6. pit_stops_strategy
# ======================================================================================
_add(name="race_fastest_pit_stops", intent="pit_stops_strategy",
     description="The five fastest pit stops of one race.",
     example_question="What was the fastest pit stop at the 2023 Qatar Grand Prix?",
     example_params={"year": 2023, "gp_name": "Qatar Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("fastest pit", "quickest pit", "fastest stop", "quickest stop"),
     scope=_RACE_NOTE + "Pit-stop data exists from 2011 only. 'duration' is the time in the pit lane as stored (seconds, or minutes:seconds for very long stops); ranking uses milliseconds.",
     cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
RETURN ra.name AS race, d.forename + ' ' + d.surname AS driver,
       p.stop AS stop_number, p.lap AS lap, p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver ASC
LIMIT 5
""",
     graph_cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
RETURN p.eventId AS event_id, p.stop AS stop_number, p.milliseconds AS milliseconds,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name
ORDER BY milliseconds ASC, driver_name ASC
LIMIT 5
""")

_add(name="race_pit_stop_summary", intent="pit_stops_strategy",
     description="Total pit stops, drivers who stopped and average stops per driver in one race.",
     example_question="How many pit stops were made at the 2021 Hungarian Grand Prix?",
     example_params={"year": 2021, "gp_name": "Hungarian Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("how many pit", "pit stops were", "total stops", "average stops", "avg stops", "strategy", "stops per driver", "how many stops", "stops did", "number of stops", "stops were made", "stops made"),
     scope=_RACE_NOTE + "Pit-stop data exists from 2011 only. Counts recorded stops; drivers with no recorded stop are not in the average.",
     cypher="""


MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
WITH ra, d, count(p) AS stops, min(p.milliseconds) AS fastest
WITH ra, sum(stops) AS total_stops,
     min(fastest) AS fastest_ms,
     count(d) AS drivers_stopped
RETURN ra.name AS race,
       total_stops,
       drivers_stopped,
       round(toFloat(total_stops) / drivers_stopped * 100) / 100.0 AS avg_stops_per_driver,
       fastest_ms
ORDER BY race ASC


""")

_add(name="driver_pit_stop_average", intent="pit_stops_strategy",
     description="A driver's number of stops and average stop duration in one season.",
     example_question="What was Hamilton's average pit stop time in 2021?",
     example_params={"driver_id": 1, "year": 2021},
     entities=("driver", "season"), required=("driver_id", "year"),
     keywords=("average pit", "avg pit", "pit stop time", "average stop", "typical stop"),
     scope="Pit-stop data exists from 2011 only. The average covers stops shorter than 60 seconds; stops of 60 seconds or longer (stored in minutes:seconds format, e.g. during red flags) are counted in total_stops but left out of the average and listed in stops_60s_or_longer.",
     cypher="""
MATCH (p:PitStop)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (p)-[:FOR_RACE]->(ra:Race {year: $year})
WITH d, ra, count(p) AS stops,
     sum(CASE WHEN p.milliseconds < 60000 THEN 1 ELSE 0 END) AS short_stops,
     sum(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds ELSE 0 END) AS short_ms,
     min(p.milliseconds) AS fastest
WITH d, sum(stops) AS total_stops, sum(short_stops) AS short_stops, sum(short_ms) AS short_ms,
     min(fastest) AS fastest_ms, count(ra) AS races_with_stops
RETURN d.forename + ' ' + d.surname AS driver, $year AS season, total_stops, races_with_stops,
       total_stops - short_stops AS stops_60s_or_longer,
       CASE WHEN short_stops = 0 THEN null ELSE round(toFloat(short_ms) / short_stops / 10.0) / 100.0 END AS avg_stop_seconds,
       round(fastest_ms / 10.0) / 100.0 AS fastest_stop_seconds
""")

_add(name="season_fastest_pit_stops", intent="pit_stops_strategy",
     description="The five fastest pit stops of a season.",
     example_question="What was the fastest pit stop of 2022?",
     example_params={"year": 2022},
     entities=("season",), required=("year",),
     keywords=("fastest pit stop of", "fastest pit stops in", "fastest pit", "quickest pit", "of the season", "season"),
     scope="Pit-stop data exists from 2011 only. Ranked by milliseconds across all races of the season.",
     cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year}), (p)-[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver,
       p.lap AS lap, p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 7. season_history
# ======================================================================================
_add(name="season_points_leaders", intent="season_history",
     description="The three drivers with the most points in a season.",
     example_question="Who scored the most points in 2021?",
     example_params={"year": 2021},
     entities=("season",), based_on_m2="Q1 (2021 points table), now for any season, top 3",
     required=("year",),
     keywords=("most points", "points leader", "champion", "led the championship", "top of the standings", "standings", "title"),
     scope="Sum of Grand Prix points only (no sprints), so it is not always the official champion; e.g. seasons with a best-results-only rule or sprint points can differ.",
     cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, d.forename + ' ' + d.surname AS driver,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 3
""")

_add(name="season_drivers", intent="season_history",
     description="How many drivers started a race in a season, and who they were.",
     example_question="How many drivers raced in 2019?",
     example_params={"year": 2019},
     entities=("season",), required=("year",),
     keywords=("how many drivers", "which drivers raced", "drivers took part", "who raced", "drivers in", "drivers competed", "took part", "competed", "participated", "entered the"),
     scope="Drivers with at least one race start in that season (non-qualifiers and withdrawals excluded); includes drivers who only drove part of the season.",
     cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @STARTED@
WITH s, collect(DISTINCT d.forename + ' ' + d.surname) AS names
RETURN s.year AS season, size(names) AS drivers_count, names AS drivers
""")

_add(name="team_changes_between_seasons", intent="season_history",
     description="Drivers whose main constructor differs between two seasons.",
     example_question="Which drivers changed teams between 2020 and 2021?",
     example_params={"year_from": 2020, "year_to": 2021},
     entities=("season", "season"), based_on_m2="Q5 (team changes 2020 to 2021), now for any two seasons",
     required=("year_from", "year_to"),
     keywords=("changed team", "changed teams", "switch", "moved", "team change", "different team", "new team"),
     scope="Main constructor = the one with most race entries for that driver in that season (ties: lower constructorId). Only drivers with entries in both seasons; a renamed team counts as a change.",
     cypher="""
MATCH (ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ra.year IN [$year_from, $year_to]
WITH d, ra.year AS yr, c, count(r) AS entries
WITH d, max(CASE WHEN yr = $year_from THEN entries * 1000 + (999 - c.constructorId) END) AS key_from,
        max(CASE WHEN yr = $year_to THEN entries * 1000 + (999 - c.constructorId) END) AS key_to
WHERE key_from IS NOT NULL AND key_to IS NOT NULL AND (key_from % 1000) <> (key_to % 1000)
MATCH (cf:Constructor {constructorId: 999 - (key_from % 1000)}), (ct:Constructor {constructorId: 999 - (key_to % 1000)})
RETURN count(d) AS drivers_changed,
       collect(d.forename + ' ' + d.surname + ': ' + cf.constructor_name + ' -> ' + ct.constructor_name) AS changes
""")

_add(name="driver_team_history", intent="season_history",
     description="The constructors a driver raced for, with first and last season and races started.",
     example_question="Which teams did Alonso drive for?",
     example_params={"driver_id": 4},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("which teams", "teams did", "drove for", "team history", "constructors did", "who did", "raced for"),
     scope="Race starts only. Constructors are listed by their name at the time, so a renamed team appears under each name.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race), (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       min(ra.year) AS first_season, max(ra.year) AS last_season, count(DISTINCT ra) AS races_started
ORDER BY first_season ASC, constructor ASC
LIMIT 15
""")

# ======================================================================================
# 8. retirements_status  (the extra, new intent that uses the Status node)
# ======================================================================================
_DNF_SCOPE = ("A did-not-finish is any status other than 'Finished' or a lapped finish ('+N Laps'); "
              "non-starters (did not qualify / prequalify, withdrew) are excluded. ")
_add(name="driver_retirement_reasons", intent="retirements_status",
     description="The most common reasons a driver did not finish (top 5).",
     example_question="Why did Verstappen retire most often?",
     example_params={"driver_id": 830},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("why", "retire", "dnf", "reasons", "failure", "did not finish"),
     scope=_DNF_SCOPE + "Disqualification and exclusion statuses are included as reasons.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@ AND @DNF@
RETURN d.forename + ' ' + d.surname AS driver, st.status AS reason, count(r) AS times
ORDER BY times DESC, reason ASC
LIMIT 5
""")

_add(name="constructor_mechanical_rate", intent="retirements_status",
     description="Share of a constructor's race starts that ended with a mechanical failure.",
     example_question="What was McLaren's mechanical retirement rate between 2014 and 2021?",
     example_params={"constructor_id": 1, "year_from": 2014, "year_to": 2021},
     entities=("constructor", "season"), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("mechanical", "engine failure", "retirement rate", "breakdown", "technical failure"),
     constants=(("mechanical_statuses", MECHANICAL_STATUSES),),
     scope="Start = a race entry whose status is not did-not-qualify / prequalify / withdrew. Mechanical = a status from the fixed component-failure list built in Milestone 1 (Engine, Gearbox, Hydraulics, ...); crashes, tyres, damage and ambiguous reasons are not counted, so the rate is probably an underestimate.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@ AND @STARTED@
WITH c, count(r) AS race_starts,
     sum(CASE WHEN st.status IN $mechanical_statuses THEN 1 ELSE 0 END) AS mechanical_retirements
RETURN c.constructor_name AS constructor, race_starts, mechanical_retirements,
       round(toFloat(mechanical_retirements) / race_starts * 10000) / 10000.0 AS mechanical_rate
""")

_add(name="season_retirement_reasons", intent="retirements_status",
     description="The most common reasons for not finishing in a season (top 5).",
     example_question="What were the most common reasons for retiring in 2021?",
     example_params={"year": 2021},
     entities=("season",), required=("year",),
     keywords=("most common", "reasons", "why do", "cause", "season"),
     scope=_DNF_SCOPE + "Counts car results, not drivers.",
     cypher="""
MATCH (r:Result)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year})
WHERE @DNF@
RETURN s.year AS season, st.status AS reason, count(r) AS times
ORDER BY times DESC, reason ASC
LIMIT 5
""")

_add(name="race_retirements", intent="retirements_status",
     description="Who did not finish a race, and why.",
     example_question="Who retired from the 2021 Monaco Grand Prix and why?",
     example_params={"year": 2021, "gp_name": "Monaco Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("retire", "did not finish", "dnf", "who retired", "crash", "who failed to finish"),
     scope=_RACE_NOTE + _DNF_SCOPE + "'laps_completed' is the lap count stored for the car.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND @DNF@
RETURN ra.name AS race, d.forename + ' ' + d.surname AS driver, st.status AS reason, r.laps AS laps_completed
ORDER BY ra.round ASC, laps_completed DESC, driver ASC
LIMIT 25
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND @DNF@
RETURN r.resultId AS result_id, r.laps AS laps_completed,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name,
       st.statusId AS status_id, st.status AS status_name
ORDER BY ra.round ASC, laps_completed DESC, driver_name ASC
LIMIT 25
""")


def templates_for(intent: str) -> list[Template]:
    return [t for t in TEMPLATES.values() if t.intent == intent]

"""Parameterised Cypher templates: Section 2 of the Milestone 3 brief.

Rules this file follows (all from the brief):
  * The language model never writes Cypher. Every template is fixed text; only $parameters change.
  * Milestone 2 schema and relationship directions are used unchanged:
      (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)      (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
      (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor) (Result)-[:HAS_STATUS]->(Status)
      (Race)-[:AT_CIRCUIT]->(Circuit)                       (Race)-[:IN_SEASON]->(Season)
  * Every template returns named columns and ends with an aggregation or a LIMIT.
  * Every template has a non-aggregated grouping column, so a match-less query returns ZERO rows
    (an aggregate-only query would return one row of zeros and hide the "no data" case).

Conventions inherited from Milestone 1 / 2 (stated again in each template's `scope`):
  * A win is Result.position = 1. A podium is Result.positionOrder <= 3 (the Milestone 1 label).
  * Points cover Grand Prix results only (sprints are not in the graph).
  * A race START is a Result whose status is not "Did not qualify", "Did not prequalify" or "Withdrew".
  * "Finished ahead" compares positionOrder.
"""
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# Intent labels (the label set shared with the intent classifiers: 8 retrieval + 2 special)
# --------------------------------------------------------------------------------------
INTENTS: dict[str, str] = {
    "driver_performance": "A driver's results: season or career points, wins and podiums; record or average finish at a circuit; best circuits.",
    "constructor_performance": "A team's results: season points, reliability over a period, best seasons, top drivers.",
    "head_to_head": "Comparing two drivers: teammate comparison in shared races, season or career comparison.",
    "race_circuit_facts": "Facts about a race or circuit: winner and podium, races held, location, most wins at a circuit.",
    "qualifying_grid": "Qualifying and grid: pole positions, places gained from the grid, Q3 appearances, front-row conversion.",
    "pit_stops_strategy": "Pit stops: fastest stops in a race or season, average stops per driver, stop counts.",
    "season_history": "Season-level history: points leader, drivers in a season, team changes, a driver's team history.",
    "retirements_status": "Why and how often cars did not finish: reasons for retiring, mechanical retirement rate, who retired in a race.",
    "podium_prediction": "A request to predict whether a driver finishes on the podium in a given race (routes to the prediction view).",
    "out_of_scope": "Anything the knowledge graph cannot answer, or that is not about Formula 1 results.",
}
RETRIEVAL_INTENTS = tuple(i for i in INTENTS if i not in ("podium_prediction", "out_of_scope"))

# --------------------------------------------------------------------------------------
# Reusable, fixed Cypher fragments (static text; never built from user input)
# --------------------------------------------------------------------------------------
_NON_STARTERS = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
_FRAGMENTS = {
    "@YEARS@": "($year_from IS NULL OR ra.year >= $year_from) AND ($year_to IS NULL OR ra.year <= $year_to)",
    "@RACE@": ("ra.year = $year AND ($gp_name IS NULL OR toLower(ra.name) = toLower($gp_name)) "
               "AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)"),
    "@BEFORE@": "($before_date IS NULL OR ra.date < date($before_date))",   # strictly before a race date (ISO text)
    "@STARTED@": f"NOT st.status IN {_NON_STARTERS}",
    "@DNF@": (f"st.status <> 'Finished' AND NOT (st.status STARTS WITH '+') AND NOT st.status IN {_NON_STARTERS}"),
}


def _q(text: str) -> str:
    for token, value in _FRAGMENTS.items():
        text = text.replace(token, value)
    return text.strip()


# Statuses counted as a mechanical failure: copied unchanged from the Milestone 1 notebook (Q3).
MECHANICAL_STATUSES = sorted({
    'Engine', 'Gearbox', 'Transmission', 'Clutch', 'Hydraulics', 'Electrical', 'Radiator',
    'Suspension', 'Brakes', 'Differential', 'Overheating', 'Mechanical', 'Throttle', 'Steering',
    'Technical', 'Electronics', 'Exhaust', 'Oil leak', 'Water leak', 'Fuel pressure', 'Fuel pump',
    'Oil pressure', 'Driveshaft', 'Drivetrain', 'Turbo', 'Power Unit', 'Power loss', 'ERS',
    'Water pressure', 'Fuel system', 'Cooling system', 'Brake duct', 'Vibrations', 'Battery',
    'Ignition', 'Pneumatics', 'Engine fire', 'Fuel leak', 'Oil pump', 'Water pump',
    'Spark plugs', 'CV joint', 'Halfshaft'})



def pattern_hops(cypher: str) -> int:
    """Diameter (in relationships) of the graph formed by the variables of the query's patterns."""
    edges = set()
    for left, right in re.findall(r"(?=\((\w+)[^()]*\)<?-\[:\w+\]-[>]?\((\w+))", cypher):
        edges.add((left, right))
    adj: dict[str, set] = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    best = 0
    for start in adj:                                   # BFS from every node; the patterns are tiny
        dist, queue = {start: 0}, [start]
        for node in queue:
            for nxt in adj[node]:
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        best = max(best, max(dist.values()))
    return best


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    description: str
    example_question: str
    example_params: dict          # what the entity extractor would hand over for example_question
    entities: tuple               # entity TYPES needed: driver / constructor / circuit / race / season
    cypher: str
    required: tuple = ()          # parameters that must be present
    optional: tuple = ()          # parameters that default to null
    require_any: tuple = ()       # groups: at least one parameter of each group must be present
    keywords: tuple = ()          # routing hints (lower-case substrings) used to choose between templates of an intent
    scope: str = ""               # what the figures cover / exclude; passed to the language model
    constants: tuple = ()         # (name, value) pairs passed as parameters, e.g. the mechanical-status list
    based_on_m2: str = ""         # which Milestone 2 verification query this generalises, "" = new
    graph_cypher: str = ""        # optional second query that returns edges, for drawing the subgraph

    @property
    def hops(self) -> int:
        """Longest chain of relationships in the MATCH pattern (the diameter of the pattern graph).

        Computed from the Cypher, not typed by hand. Result -> Race -> Circuit alone is 2; adding the
        Driver on the other side of the Result makes it 3.
        """
        return pattern_hops(self.cypher)

    @property
    def all_params(self) -> tuple:
        any_params = tuple(p for group in self.require_any for p in group)
        return tuple(dict.fromkeys(self.required + self.optional + any_params))


TEMPLATES: dict[str, Template] = {}


def _add(**kw) -> Template:
    kw["cypher"] = _q(kw["cypher"])
    if kw.get("graph_cypher"):
        kw["graph_cypher"] = _q(kw["graph_cypher"])
    t = Template(**kw)
    assert t.name not in TEMPLATES, t.name
    assert t.intent in RETRIEVAL_INTENTS, t.intent
    TEMPLATES[t.name] = t
    return t


_RACE_ARGS = dict(required=("year",), require_any=(("gp_name", "circuit_id"),))
_RACE_NOTE = ("A race is chosen by year plus Grand Prix name or circuit; if a circuit hosted two races "
              "that year (e.g. 2020), both are returned and labelled by race name. ")
_SHARED = "Shared drives (1950-1978) can give one driver more than one result in a race. "

# ======================================================================================
# 1. driver_performance
# ======================================================================================
_add(name="driver_season_summary", intent="driver_performance",
     description="A driver's races started, points, wins and podiums in one season.",
     example_question="How many podiums did Leclerc get in 2022?",
     example_params={"driver_id": 844, "year": 2022},
     entities=("driver", "season"), based_on_m2="Q1 (season points and wins, one driver)",
     required=("driver_id", "year"), optional=("before_date",),
     keywords=("season", "points", "wins", "podium", "score"),
     scope="Grand Prix results only (no sprints). Podium = finishing position 1-3; win = position 1. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_career_summary", intent="driver_performance",
     description="A driver's career (or year-range) races started, points, wins and podiums.",
     example_question="How many career podiums does Hamilton have?",
     example_params={"driver_id": 1},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to", "before_date"),
     keywords=("career", "overall", "in total", "all time", "ever"),
     scope="Grand Prix results in the graph only (1950-2024, no sprints). Podium = position 1-3. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver,
       min(ra.year) AS first_season, max(ra.year) AS last_season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_results_at_circuit", intent="driver_performance",
     description="A driver's starts, wins, podiums and average finishing position at one circuit.",
     example_question="How many wins did Hamilton have at Silverstone before 2020?",
     example_params={"driver_id": 1, "circuit_id": 9, "year_to": 2019},
     entities=("driver", "circuit"), based_on_m2="Q4 (average finish at a circuit), now for any driver",
     required=("driver_id", "circuit_id"), optional=("year_from", "year_to", "before_date"),
     keywords=("circuit", "track", "average finish", "avg finish", "average position", "average finishing"),
     scope="Grand Prix results only. A 'before' cut-off leaves out that year (or date) and everything after it. Average finish uses the final classification order. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@ AND @BEFORE@
RETURN d.forename + ' ' + d.surname AS driver, ci.circuit_name AS circuit,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       round(avg(r.positionOrder) * 100) / 100.0 AS avg_finish,
       count(DISTINCT ra) AS races_started
""")

_add(name="driver_best_circuits", intent="driver_performance",
     description="The circuits where a driver won most often (top 5).",
     example_question="Where has Verstappen won the most races?",
     example_params={"driver_id": 830},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("where", "which circuit", "which track", "best circuit", "most successful", "favourite", "favorite",
               "won at most", "most often", "strongest track"),
     scope="Top 5 circuits by wins, then podiums, in Grand Prix results only. " + _SHARED,
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver, ci.circuit_name AS circuit,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races_started
ORDER BY wins DESC, podiums DESC, circuit ASC
LIMIT 5
""")

# ======================================================================================
# 2. constructor_performance
# ======================================================================================
_add(name="constructor_season_summary", intent="constructor_performance",
     description="A constructor's points, wins and podiums in one season.",
     example_question="How many points did Ferrari score in 2022?",
     example_params={"constructor_id": 6, "year": 2022},
     entities=("constructor", "season"), required=("constructor_id", "year"), keywords=("points", "season", "wins", "podium", "scored"),
     scope="Grand Prix results only (no sprints). Counts both cars; wins and podiums are per car result, so a 1-2 finish is 2 podiums.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year})
RETURN c.constructor_name AS constructor, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races
""")

_add(name="constructor_reliability", intent="constructor_performance",
     description="Share of a constructor's race entries that ended with a classified finish.",
     example_question="How reliable was Williams between 2014 and 2021?",
     example_params={"constructor_id": 3, "year_from": 2014, "year_to": 2021},
     entities=("constructor", "season"), based_on_m2="Q2 (reliability), now for any one constructor",
     required=("constructor_id",), optional=("year_from", "year_to", "before_date"),
     keywords=("reliab", "dependab", "finish rate", "classified", "how often did they finish"),
     scope="Entry = a car in a race. Classified = status 'Finished' or a lapped finish ('+N Laps'). Reliability = classified / entries (0 to 1). Grand Prix results only.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @BEFORE@
WITH c, count(r) AS entries,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified
RETURN c.constructor_name AS constructor, entries, classified,
       round(toFloat(classified) / entries * 10000) / 10000.0 AS reliability
""")

_add(name="constructor_best_seasons", intent="constructor_performance",
     description="A constructor's five highest-scoring seasons.",
     example_question="What were McLaren's best seasons?",
     example_params={"constructor_id": 1},
     entities=("constructor",), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("best season", "strongest season", "most successful season", "which season", "best year", "which year", "strongest year", "peak"),
     scope="Ranked by Grand Prix points (no sprints), then wins. Points systems changed over the years, so totals from different eras are not directly comparable.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE @YEARS@
RETURN c.constructor_name AS constructor, s.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, season ASC
LIMIT 5
""")

_add(name="constructor_top_drivers", intent="constructor_performance",
     description="The five drivers who scored the most points for a constructor.",
     example_question="Which drivers scored the most points for Ferrari between 2010 and 2019?",
     example_params={"constructor_id": 6, "year_from": 2010, "year_to": 2019},
     entities=("constructor", "season"), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("which driver", "who scored", "top driver", "best driver", "most points for", "drivers scored", "highest scoring", "top scorer", "scored the most", "highest-scoring"),
     scope="Points scored for that constructor only (a driver's points for other teams are not counted). Grand Prix results only.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@
RETURN c.constructor_name AS constructor, d.forename + ' ' + d.surname AS driver,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 3. head_to_head
# ======================================================================================
_add(name="head_to_head_all_races", intent="head_to_head",
     description="How often one driver finished ahead of another in races both entered (any team).",
     example_question="How often did Verstappen finish ahead of Hamilton?",
     example_params={"driver_id": 830, "driver_id_2": 1},
     entities=("driver", "driver"), required=("driver_id", "driver_id_2"), optional=("year_from", "year_to"),
     keywords=("finish ahead", "finished ahead", "ahead of", "beat", "more often", "head to head", "head-to-head"),
     scope="Only races where both drivers have a result. 'Ahead' compares the final classification order (positionOrder), so a retirement counts as behind a finisher. " + _SHARED,
     cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_id_2})
WHERE @YEARS@
RETURN d1.forename + ' ' + d1.surname AS driver_1, d2.forename + ' ' + d2.surname AS driver_2,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
       count(DISTINCT ra) AS shared_races
""")

_add(name="teammate_head_to_head", intent="head_to_head",
     description="Teammate comparison: shared races for the same constructor and who finished ahead.",
     example_question="Who finished ahead more often, Norris or Ricciardo at McLaren?",
     example_params={"driver_id": 846, "driver_id_2": 817, "constructor_id": 1},
     entities=("driver", "driver", "constructor"), based_on_m2="Q3 (Hamilton vs Bottas), now for any two drivers",
     required=("driver_id", "driver_id_2"), optional=("constructor_id", "year_from", "year_to"),
     keywords=("teammate", "team mate", "team-mate", "same team", "same car", "partner",
               "finish ahead", "finished ahead", "ahead of", "beat", "more often", "head to head", "head-to-head"),
     scope="Only races where both drove for the same constructor. 'Ahead' compares the final classification order (positionOrder). " + _SHARED,
     cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_id_2}),
      (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND @YEARS@
RETURN d1.forename + ' ' + d1.surname AS driver_1, d2.forename + ' ' + d2.surname AS driver_2,
       c.constructor_name AS constructor,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
       count(DISTINCT ra) AS shared_races
ORDER BY shared_races DESC, constructor ASC
LIMIT 10
""")

_add(name="season_driver_comparison", intent="head_to_head",
     description="Two drivers' points, wins and podiums in one season, side by side.",
     example_question="Who scored more points in 2016, Hamilton or Rosberg?",
     example_params={"driver_id": 1, "driver_id_2": 3, "year": 2016},
     entities=("driver", "driver", "season"), required=("driver_id", "driver_id_2", "year"),
     keywords=("who scored more", "more points", "in the season", "that season"),
     scope="Grand Prix results only (no sprints). One row per driver, ordered by points.",
     cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {year: $year})
WHERE d.driverId IN [$driver_id, $driver_id_2]
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       count(DISTINCT ra) AS races
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 2
""")

_add(name="career_comparison", intent="head_to_head",
     description="Two drivers' career (or year-range) wins, podiums and points, side by side.",
     example_question="Who has more career wins, Senna or Prost?",
     example_params={"driver_id": 102, "driver_id_2": 117},
     entities=("driver", "driver"), required=("driver_id", "driver_id_2"), optional=("year_from", "year_to"),
     keywords=("career", "more wins", "more podiums", "all time", "better record", "who has more"),
     scope="Grand Prix results in the graph only (1950-2024, no sprints). One row per driver, ordered by wins. " + _SHARED,
     cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE d.driverId IN [$driver_id, $driver_id_2] AND @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(r.points) AS points,
       count(DISTINCT ra) AS races_started
ORDER BY wins DESC, podiums DESC, driver ASC
LIMIT 2
""")

# ======================================================================================
# 4. race_circuit_facts
# ======================================================================================
_add(name="race_podium", intent="race_circuit_facts",
     description="The podium (and so the winner) of one race.",
     example_question="Who won the 2019 German Grand Prix?",
     example_params={"year": 2019, "gp_name": "German Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("won", "winner", "who won", "podium", "first place", "victory"),
     scope=_RACE_NOTE + "Podium = finishing position 1-3 in the final classification.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE @RACE@ AND r.positionOrder <= 3
RETURN ra.name AS race, ra.year AS season, r.positionOrder AS finishing_position,
       d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor
ORDER BY ra.round ASC, finishing_position ASC
LIMIT 6
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE @RACE@ AND r.positionOrder <= 3
RETURN r.resultId AS result_id, r.positionOrder AS finishing_position,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name,
       c.constructorId AS constructor_id, c.constructor_name AS constructor_name
ORDER BY ra.round ASC, finishing_position ASC
LIMIT 6
""")

_add(name="circuit_race_history", intent="race_circuit_facts",
     description="How many Grands Prix were held at a circuit, and in which years.",
     example_question="How many Grands Prix have been held at Monza?",
     example_params={"circuit_id": 14},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("how many", "races held", "held at", "hosted", "grands prix", "first race", "last race"),
     scope="Races recorded in the graph (1950-2024) under that circuit; the same circuit can host different Grand Prix names.",
     cypher="""
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE @YEARS@
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       count(ra) AS races_held, min(ra.year) AS first_year, max(ra.year) AS last_year
""")

_add(name="circuit_location", intent="race_circuit_facts",
     description="Where a circuit is: city, country, coordinates and altitude.",
     example_question="Where is Suzuka located?",
     example_params={"circuit_id": 22},
     entities=("circuit",), required=("circuit_id",),
     keywords=("where is", "located", "location", "country", "city", "altitude", "coordinates", "which country"),
     scope="Circuit properties stored in the graph (latitude, longitude in degrees, altitude in metres).",
     cypher="""
MATCH (ci:Circuit {circuitId: $circuit_id})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       ci.lat AS latitude, ci.lng AS longitude, ci.alt AS altitude_m
LIMIT 1
""")

_add(name="circuit_top_winners", intent="race_circuit_facts",
     description="The drivers with the most race wins at a circuit (top 5).",
     example_question="Who has won the most races at Monaco?",
     example_params={"circuit_id": 6},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("most wins", "won the most", "most successful", "winningest", "record", "most victories"),
     scope="Counts races won (position 1) in Grand Prix results at that circuit; top 5 by wins.",
     cypher="""
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE @YEARS@ AND r.position = 1
RETURN ci.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver,
       count(DISTINCT ra) AS wins
ORDER BY wins DESC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 5. qualifying_grid
# ======================================================================================

_add(name="race_biggest_gainers", intent="qualifying_grid",
     description="Drivers who gained the most places from their grid slot to the finish in one race (top 5).",
     example_question="Which driver gained the most places from the grid at Monza in 2021?",
     example_params={"year": 2021, "circuit_id": 14},
     entities=("race",), **_RACE_ARGS,
     keywords=("gained", "places", "overtak", "from the grid", "moved up", "climbed"),
     scope=_RACE_NOTE + "Places gained = grid slot minus final classification order. Pit-lane starters (grid 0) and non-starters are excluded.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND r.grid > 0 AND @STARTED@
RETURN ra.name AS race,
       d.forename + ' ' + d.surname AS driver,
       r.grid AS grid,
       r.positionOrder AS finish,
       r.grid - r.positionOrder AS places_gained
ORDER BY places_gained DESC, driver ASC, ra.raceId ASC
LIMIT 5
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND r.grid > 0 AND @STARTED@
RETURN r.resultId AS result_id,
       r.grid - r.positionOrder AS places_gained,
       ra.raceId AS race_id,
       ra.name AS race_name,
       d.driverId AS driver_id,
       d.forename + ' ' + d.surname AS driver_name
ORDER BY places_gained DESC, driver_name ASC, race_id ASC
LIMIT 5
""")


_add(name="driver_pole_positions", intent="qualifying_grid",
     description="How many times a driver started a race from pole position (grid slot 1).",
     example_question="How many pole positions did Hamilton get?",
     example_params={"driver_id": 1},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("pole",),
     scope="Pole = starting a Grand Prix from grid slot 1 (all seasons 1950-2024). If a grid penalty moved the fastest qualifier back, the pole is credited to whoever started first. Counts race starts only.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver,
       sum(CASE WHEN r.grid = 1 THEN 1 ELSE 0 END) AS poles,
       count(DISTINCT ra) AS races_started
""")

_add(name="circuit_front_row_conversion", intent="qualifying_grid",
     description="How often a front-row starter (grid 1 or 2) finished on the podium at a circuit.",
     example_question="How often does a front-row start turn into a podium at Monaco?",
     example_params={"circuit_id": 6},
     entities=("circuit",), required=("circuit_id",), optional=("year_from", "year_to"),
     keywords=("front row", "front-row", "convert", "grid 1", "from pole", "start on the front"),
     scope="Front row = grid slot 1 or 2 (the slot actually used on the grid). Podium = classified 1-3. The 1950-1960 Indianapolis 500 is excluded, as in Milestone 1.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE @YEARS@ AND r.grid IN [1, 2] AND ra.name <> 'Indianapolis 500'
WITH ci, count(r) AS front_row_starts,
     sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
RETURN ci.circuit_name AS circuit, front_row_starts, podiums,
       round(toFloat(podiums) / front_row_starts * 10000) / 10000.0 AS conversion_rate
""")

_add(name="driver_q3_appearances", intent="qualifying_grid",
     description="How many times a driver reached the Q3 session.",
     example_question="How many times did Alonso reach Q3 in 2018?",
     example_params={"driver_id": 4, "year_from": 2018, "year_to": 2018},
     entities=("driver", "season"), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("q3", "reach q3", "made it to q3", "top ten shootout"),
     scope="Based on Qualifying records only (from 1994). A driver reached Q3 when a Q3 time is recorded; the three-part knockout format only exists from 2006, so earlier seasons have no Q3.",
     cypher="""
MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (q)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@
RETURN d.forename + ' ' + d.surname AS driver,
       count(q) AS qualifying_sessions_recorded,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances
""")

# ======================================================================================
# 6. pit_stops_strategy
# ======================================================================================
_add(name="race_fastest_pit_stops", intent="pit_stops_strategy",
     description="The five fastest pit stops of one race.",
     example_question="What was the fastest pit stop at the 2023 Qatar Grand Prix?",
     example_params={"year": 2023, "gp_name": "Qatar Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("fastest pit", "quickest pit", "fastest stop", "quickest stop"),
     scope=_RACE_NOTE + "Pit-stop data exists from 2011 only. 'duration' is the time in the pit lane as stored (seconds, or minutes:seconds for very long stops); ranking uses milliseconds.",
     cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
RETURN ra.name AS race, d.forename + ' ' + d.surname AS driver,
       p.stop AS stop_number, p.lap AS lap, p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver ASC
LIMIT 5
""",
     graph_cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
RETURN p.eventId AS event_id, p.stop AS stop_number, p.milliseconds AS milliseconds,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name
ORDER BY milliseconds ASC, driver_name ASC
LIMIT 5
""")

_add(name="race_pit_stop_summary", intent="pit_stops_strategy",
     description="Total pit stops, drivers who stopped and average stops per driver in one race.",
     example_question="How many pit stops were made at the 2021 Hungarian Grand Prix?",
     example_params={"year": 2021, "gp_name": "Hungarian Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("how many pit", "pit stops were", "total stops", "average stops", "avg stops", "strategy", "stops per driver", "how many stops", "stops did", "number of stops", "stops were made", "stops made"),
     scope=_RACE_NOTE + "Pit-stop data exists from 2011 only. Counts recorded stops; drivers with no recorded stop are not in the average.",
     cypher="""


MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@
WITH ra, d, count(p) AS stops, min(p.milliseconds) AS fastest
WITH ra, sum(stops) AS total_stops,
     min(fastest) AS fastest_ms,
     count(d) AS drivers_stopped
RETURN ra.name AS race,
       total_stops,
       drivers_stopped,
       round(toFloat(total_stops) / drivers_stopped * 100) / 100.0 AS avg_stops_per_driver,
       fastest_ms
ORDER BY race ASC


""")

_add(name="driver_pit_stop_average", intent="pit_stops_strategy",
     description="A driver's number of stops and average stop duration in one season.",
     example_question="What was Hamilton's average pit stop time in 2021?",
     example_params={"driver_id": 1, "year": 2021},
     entities=("driver", "season"), required=("driver_id", "year"),
     keywords=("average pit", "avg pit", "pit stop time", "average stop", "typical stop"),
     scope="Pit-stop data exists from 2011 only. The average covers stops shorter than 60 seconds; stops of 60 seconds or longer (stored in minutes:seconds format, e.g. during red flags) are counted in total_stops but left out of the average and listed in stops_60s_or_longer.",
     cypher="""
MATCH (p:PitStop)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (p)-[:FOR_RACE]->(ra:Race {year: $year})
WITH d, ra, count(p) AS stops,
     sum(CASE WHEN p.milliseconds < 60000 THEN 1 ELSE 0 END) AS short_stops,
     sum(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds ELSE 0 END) AS short_ms,
     min(p.milliseconds) AS fastest
WITH d, sum(stops) AS total_stops, sum(short_stops) AS short_stops, sum(short_ms) AS short_ms,
     min(fastest) AS fastest_ms, count(ra) AS races_with_stops
RETURN d.forename + ' ' + d.surname AS driver, $year AS season, total_stops, races_with_stops,
       total_stops - short_stops AS stops_60s_or_longer,
       CASE WHEN short_stops = 0 THEN null ELSE round(toFloat(short_ms) / short_stops / 10.0) / 100.0 END AS avg_stop_seconds,
       round(fastest_ms / 10.0) / 100.0 AS fastest_stop_seconds
""")

_add(name="season_fastest_pit_stops", intent="pit_stops_strategy",
     description="The five fastest pit stops of a season.",
     example_question="What was the fastest pit stop of 2022?",
     example_params={"year": 2022},
     entities=("season",), required=("year",),
     keywords=("fastest pit stop of", "fastest pit stops in", "fastest pit", "quickest pit", "of the season", "season"),
     scope="Pit-stop data exists from 2011 only. Ranked by milliseconds across all races of the season.",
     cypher="""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year}), (p)-[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver,
       p.lap AS lap, p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver ASC
LIMIT 5
""")

# ======================================================================================
# 7. season_history
# ======================================================================================
_add(name="season_points_leaders", intent="season_history",
     description="The three drivers with the most points in a season.",
     example_question="Who scored the most points in 2021?",
     example_params={"year": 2021},
     entities=("season",), based_on_m2="Q1 (2021 points table), now for any season, top 3",
     required=("year",),
     keywords=("most points", "points leader", "champion", "led the championship", "top of the standings", "standings", "title"),
     scope="Sum of Grand Prix points only (no sprints), so it is not always the official champion; e.g. seasons with a best-results-only rule or sprint points can differ.",
     cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, d.forename + ' ' + d.surname AS driver,
       sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 3
""")

_add(name="season_drivers", intent="season_history",
     description="How many drivers started a race in a season, and who they were.",
     example_question="How many drivers raced in 2019?",
     example_params={"year": 2019},
     entities=("season",), required=("year",),
     keywords=("how many drivers", "which drivers raced", "drivers took part", "who raced", "drivers in", "drivers competed", "took part", "competed", "participated", "entered the"),
     scope="Drivers with at least one race start in that season (non-qualifiers and withdrawals excluded); includes drivers who only drove part of the season.",
     cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE @STARTED@
WITH s, collect(DISTINCT d.forename + ' ' + d.surname) AS names
RETURN s.year AS season, size(names) AS drivers_count, names AS drivers
""")

_add(name="team_changes_between_seasons", intent="season_history",
     description="Drivers whose main constructor differs between two seasons.",
     example_question="Which drivers changed teams between 2020 and 2021?",
     example_params={"year_from": 2020, "year_to": 2021},
     entities=("season", "season"), based_on_m2="Q5 (team changes 2020 to 2021), now for any two seasons",
     required=("year_from", "year_to"),
     keywords=("changed team", "changed teams", "switch", "moved", "team change", "different team", "new team"),
     scope="Main constructor = the one with most race entries for that driver in that season (ties: lower constructorId). Only drivers with entries in both seasons; a renamed team counts as a change.",
     cypher="""
MATCH (ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ra.year IN [$year_from, $year_to]
WITH d, ra.year AS yr, c, count(r) AS entries
WITH d, max(CASE WHEN yr = $year_from THEN entries * 1000 + (999 - c.constructorId) END) AS key_from,
        max(CASE WHEN yr = $year_to THEN entries * 1000 + (999 - c.constructorId) END) AS key_to
WHERE key_from IS NOT NULL AND key_to IS NOT NULL AND (key_from % 1000) <> (key_to % 1000)
MATCH (cf:Constructor {constructorId: 999 - (key_from % 1000)}), (ct:Constructor {constructorId: 999 - (key_to % 1000)})
RETURN count(d) AS drivers_changed,
       collect(d.forename + ' ' + d.surname + ': ' + cf.constructor_name + ' -> ' + ct.constructor_name) AS changes
""")

_add(name="driver_team_history", intent="season_history",
     description="The constructors a driver raced for, with first and last season and races started.",
     example_question="Which teams did Alonso drive for?",
     example_params={"driver_id": 4},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("which teams", "teams did", "drove for", "team history", "constructors did", "who did", "raced for"),
     scope="Race starts only. Constructors are listed by their name at the time, so a renamed team appears under each name.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race), (r)-[:HAS_STATUS]->(st:Status)
WHERE @YEARS@ AND @STARTED@
RETURN d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       min(ra.year) AS first_season, max(ra.year) AS last_season, count(DISTINCT ra) AS races_started
ORDER BY first_season ASC, constructor ASC
LIMIT 15
""")

# ======================================================================================
# 8. retirements_status  (the extra, new intent that uses the Status node)
# ======================================================================================
_DNF_SCOPE = ("A did-not-finish is any status other than 'Finished' or a lapped finish ('+N Laps'); "
              "non-starters (did not qualify / prequalify, withdrew) are excluded. ")
_add(name="driver_retirement_reasons", intent="retirements_status",
     description="The most common reasons a driver did not finish (top 5).",
     example_question="Why did Verstappen retire most often?",
     example_params={"driver_id": 830},
     entities=("driver",), required=("driver_id",), optional=("year_from", "year_to"),
     keywords=("why", "retire", "dnf", "reasons", "failure", "did not finish"),
     scope=_DNF_SCOPE + "Disqualification and exclusion statuses are included as reasons.",
     cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@ AND @DNF@
RETURN d.forename + ' ' + d.surname AS driver, st.status AS reason, count(r) AS times
ORDER BY times DESC, reason ASC
LIMIT 5
""")

_add(name="constructor_mechanical_rate", intent="retirements_status",
     description="Share of a constructor's race starts that ended with a mechanical failure.",
     example_question="What was McLaren's mechanical retirement rate between 2014 and 2021?",
     example_params={"constructor_id": 1, "year_from": 2014, "year_to": 2021},
     entities=("constructor", "season"), required=("constructor_id",), optional=("year_from", "year_to"),
     keywords=("mechanical", "engine failure", "retirement rate", "breakdown", "technical failure"),
     constants=(("mechanical_statuses", MECHANICAL_STATUSES),),
     scope="Start = a race entry whose status is not did-not-qualify / prequalify / withdrew. Mechanical = a status from the fixed component-failure list built in Milestone 1 (Engine, Gearbox, Hydraulics, ...); crashes, tyres, damage and ambiguous reasons are not counted, so the rate is probably an underestimate.",
     cypher="""
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE @YEARS@ AND @STARTED@
WITH c, count(r) AS race_starts,
     sum(CASE WHEN st.status IN $mechanical_statuses THEN 1 ELSE 0 END) AS mechanical_retirements
RETURN c.constructor_name AS constructor, race_starts, mechanical_retirements,
       round(toFloat(mechanical_retirements) / race_starts * 10000) / 10000.0 AS mechanical_rate
""")

_add(name="season_retirement_reasons", intent="retirements_status",
     description="The most common reasons for not finishing in a season (top 5).",
     example_question="What were the most common reasons for retiring in 2021?",
     example_params={"year": 2021},
     entities=("season",), required=("year",),
     keywords=("most common", "reasons", "why do", "cause", "season"),
     scope=_DNF_SCOPE + "Counts car results, not drivers.",
     cypher="""
MATCH (r:Result)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year})
WHERE @DNF@
RETURN s.year AS season, st.status AS reason, count(r) AS times
ORDER BY times DESC, reason ASC
LIMIT 5
""")

_add(name="race_retirements", intent="retirements_status",
     description="Who did not finish a race, and why.",
     example_question="Who retired from the 2021 Monaco Grand Prix and why?",
     example_params={"year": 2021, "gp_name": "Monaco Grand Prix"},
     entities=("race",), **_RACE_ARGS,
     keywords=("retire", "did not finish", "dnf", "who retired", "crash", "who failed to finish"),
     scope=_RACE_NOTE + _DNF_SCOPE + "'laps_completed' is the lap count stored for the car.",
     cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND @DNF@
RETURN ra.name AS race, d.forename + ' ' + d.surname AS driver, st.status AS reason, r.laps AS laps_completed
ORDER BY ra.round ASC, laps_completed DESC, driver ASC
LIMIT 25
""",
     graph_cypher="""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit),
      (r)-[:BY_DRIVER]->(d:Driver), (r)-[:HAS_STATUS]->(st:Status)
WHERE @RACE@ AND @DNF@
RETURN r.resultId AS result_id, r.laps AS laps_completed,
       ra.raceId AS race_id, ra.name AS race_name,
       d.driverId AS driver_id, d.forename + ' ' + d.surname AS driver_name,
       st.statusId AS status_id, st.status AS status_name
ORDER BY ra.round ASC, laps_completed DESC, driver_name ASC
LIMIT 25
""")


def templates_for(intent: str) -> list[Template]:
    return [t for t in TEMPLATES.values() if t.intent == intent]