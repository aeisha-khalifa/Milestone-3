"""Name lists for the entity extractor (Member 1) and the UI drop-downs.

Static Cypher (no user text). Loaded once and cached. The extractor matches the user's words against
these lists and hands IDs / canonical names to the templates:
  drivers      -> driver_id          constructors -> constructor_id
  circuits     -> circuit_id         races        -> gp_name (the exact Race.name)
"""
from src import db

_QUERIES = {
    "drivers": """
MATCH (d:Driver)
RETURN d.driverId AS driver_id, d.forename AS forename, d.surname AS surname,
       d.forename + ' ' + d.surname AS full_name, d.nationality AS nationality
ORDER BY surname ASC, forename ASC
LIMIT 2000""",
    "constructors": """
MATCH (c:Constructor)
RETURN c.constructorId AS constructor_id, c.constructor_name AS name, c.constructorRef AS ref
ORDER BY name ASC
LIMIT 1000""",
    "circuits": """
MATCH (ci:Circuit)
RETURN ci.circuitId AS circuit_id, ci.circuit_name AS name, ci.circuit_loc AS city, ci.circuit_country AS country
ORDER BY name ASC
LIMIT 1000""",
    "races": """
MATCH (ra:Race)
RETURN ra.name AS gp_name, min(ra.year) AS first_year, max(ra.year) AS last_year
ORDER BY gp_name ASC
LIMIT 1000""",
}
_cache: dict = {}


def load_catalog(run_query=None, refresh=False) -> dict:
    if _cache and not refresh:
        return _cache
    run_query = run_query or db.run_query
    _cache.clear()
    _cache.update({k: run_query(q, {}) for k, q in _QUERIES.items()})
    return _cache


def drivers_by_surname(surname: str, run_query=None) -> list[dict]:
    """All drivers with this surname (case-insensitive). More than one => the app must ask which one."""
    wanted = surname.strip().lower()
    return [d for d in load_catalog(run_query)["drivers"] if d["surname"].lower() == wanted]

_FIND_RACES = """
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ra.year = $year AND ($gp_name IS NULL OR toLower(ra.name) = toLower($gp_name))
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
RETURN ra.raceId AS race_id, ra.name AS name, ra.date AS race_date, ci.circuitId AS circuit_id
ORDER BY ra.round ASC
LIMIT 5"""


def find_races(year: int, gp_name: str | None = None, circuit_id: int | None = None, run_query=None) -> list[dict]:
    """Races of a season matching a Grand Prix name and/or a circuit. More than one row means the question is
    ambiguous (e.g. two races at Silverstone in 2020): the app must ask which one. Dates come back as ISO text."""
    run_query = run_query or db.run_query
    rows = run_query(_FIND_RACES, {"year": year, "gp_name": gp_name, "circuit_id": circuit_id})
    return [{**r, "race_date": str(r["race_date"])} for r in rows]