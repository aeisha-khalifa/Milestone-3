"""Check every Cypher template against an independent pandas computation.

Run from the repo root with Neo4j running and the Milestone 2 CSVs in data/ :
    python -m evaluation.verify_templates                # example question of every template + extra cases
    python -m evaluation.verify_templates --csv-dir "path/to/Milestone 2"

A template PASSES when the rows returned by the graph equal the rows computed from the CSVs
(numbers within rounding, lists compared as sorted lists). This is a correctness check of the
templates themselves; it is not the question-answering test set.
"""
import argparse
import math
import sys

from evaluation.reference import REFERENCE, Tables
from src.retrieval import run_template
from src.templates import TEMPLATES

# Extra cases beyond each template's own example question: different entities, shared drives,
# two races at one circuit in a year, and empty results.
EXTRA_CASES = [
    ("driver_season_summary", {"driver_id": 1, "year": 2008}),
    ("driver_season_summary", {"driver_id": 579, "year": 1954}),                 # Fangio: shared drives era
    ("driver_season_summary", {"driver_id": 1, "year": 1900}),                   # empty
    ("driver_career_summary", {"driver_id": 579}),
    ("driver_career_summary", {"driver_id": 20, "year": 2013}),                  # single year -> range
    ("driver_results_at_circuit", {"driver_id": 30, "circuit_id": 13}),          # M. Schumacher at Spa
    ("driver_results_at_circuit", {"driver_id": 1, "circuit_id": 6, "before_year": 2020}),
    ("driver_results_at_circuit", {"driver_id": 817, "circuit_id": 22}),         # maybe-empty combos are fine
    ("driver_best_circuits", {"driver_id": 1, "year_from": 2014, "year_to": 2020}),
    ("constructor_season_summary", {"constructor_id": 9, "year": 2023}),
    ("constructor_reliability", {"constructor_id": 6}),
    ("constructor_best_seasons", {"constructor_id": 6, "year_from": 2000}),
    ("constructor_top_drivers", {"constructor_id": 9}),
    ("head_to_head_all_races", {"driver_id": 1, "driver_id_2": 822, "year_from": 2017, "year_to": 2021}),
    ("teammate_head_to_head", {"driver_id": 1, "driver_id_2": 822}),
    ("teammate_head_to_head", {"driver_id": 1, "driver_id_2": 30}),              # never teammates -> empty
    ("season_driver_comparison", {"driver_id": 830, "driver_id_2": 1, "year": 2021}),
    ("career_comparison", {"driver_id": 1, "driver_id_2": 30, "year_from": 2007}),
    ("race_podium", {"year": 2020, "circuit_id": 9}),                           # two races at Silverstone in 2020
    ("race_podium", {"year": 2019, "gp_name": "german grand prix"}),            # lower-case name still matches
    ("race_podium", {"year": 1950, "gp_name": "Indianapolis 500"}),
    ("race_podium", {"year": 2019, "gp_name": "Atlantis Grand Prix"}),          # empty
    ("circuit_race_history", {"circuit_id": 9, "year_from": 2000, "year_to": 2010}),
    ("circuit_location", {"circuit_id": 78}),
    ("circuit_top_winners", {"circuit_id": 9, "year_to": 2019}),
    ("race_biggest_gainers", {"year": 2020, "circuit_id": 9}),
    ("race_biggest_gainers", {"year": 2022, "gp_name": "Monaco Grand Prix"}),
    ("driver_pole_positions", {"driver_id": 20, "year_from": 2009, "year_to": 2013}),
    ("driver_pole_positions", {"driver_id": 102}),                               # Senna (pre-1994 qualifying data is missing, grid is not)
    ("circuit_front_row_conversion", {"circuit_id": 9, "year_from": 2014}),
    ("circuit_front_row_conversion", {"circuit_id": 22}),
    ("driver_q3_appearances", {"driver_id": 30}),
    ("driver_q3_appearances", {"driver_id": 1, "year": 2019}),
    ("race_fastest_pit_stops", {"year": 2021, "circuit_id": 14}),
    ("race_fastest_pit_stops", {"year": 2005, "gp_name": "Monaco Grand Prix"}),  # no pit data before 2011 -> empty
    ("race_pit_stop_summary", {"year": 2020, "circuit_id": 9}),                  # two races
    ("driver_pit_stop_average", {"driver_id": 830, "year": 2022}),
    ("season_fastest_pit_stops", {"year": 2019}),
    ("season_fastest_pit_stops", {"year": 2003}),                                # empty
    ("season_points_leaders", {"year": 1988}),
    ("season_drivers", {"year": 1950}),
    ("team_changes_between_seasons", {"year_from": 2021, "year_to": 2022}),
    ("team_changes_between_seasons", {"year_from": 2010, "year_to": 2011}),
    ("driver_team_history", {"driver_id": 1}),
    ("driver_team_history", {"driver_id": 817, "year_from": 2015}),
    ("driver_retirement_reasons", {"driver_id": 1, "year_from": 2015, "year_to": 2024}),
    ("constructor_mechanical_rate", {"constructor_id": 131, "year_from": 2014, "year_to": 2021}),
    ("constructor_mechanical_rate", {"constructor_id": 6, "year": 2009}),        # single year -> range
    ("season_retirement_reasons", {"year": 2009}),
    ("race_retirements", {"year": 2022, "circuit_id": 6}),
    # Section 4: facts must come from races STRICTLY BEFORE the scored race (a date, not just a year).
    ("driver_season_summary", {"driver_id": 846, "year": 2024, "before_date": "2024-05-05"}),   # before Miami GP
    ("driver_season_summary", {"driver_id": 846, "year": 2024, "before_date": "2024-05-06"}),   # one day later: Miami now counts
    ("driver_season_summary", {"driver_id": 846, "year": 2024, "before_date": "2024-01-01"}),   # nothing yet -> empty
    ("driver_career_summary", {"driver_id": 846, "before_date": "2024-05-05"}),
    ("driver_results_at_circuit", {"driver_id": 1, "circuit_id": 9, "before_date": "2019-07-14"}),   # day of the 2019 British GP: excluded
    ("driver_results_at_circuit", {"driver_id": 1, "circuit_id": 9, "before_date": "2019-07-15"}),   # day after: included
    ("constructor_reliability", {"constructor_id": 1, "year_from": 2022, "before_date": "2024-05-05"}),
]


def _num_eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0051)
    return a == b


def rows_equal(got, want):
    """Return None if equal, else a short description of the first difference."""
    if len(got) != len(want):
        return f"row count: graph {len(got)} vs csv {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        if set(g) != set(w):
            return f"row {i}: columns differ {sorted(set(g) ^ set(w))}"
        for k in w:
            gv, wv = g[k], w[k]
            if isinstance(wv, list):
                if sorted(gv) != sorted(wv):
                    return f"row {i} column {k}: graph {gv} vs csv {wv}"
            elif not _num_eq(gv, wv):
                return f"row {i} column {k}: graph {gv!r} vs csv {wv!r}"
    return None


def main(csv_dir="data", run_query=None):
    T = Tables(csv_dir)
    cases = [(n, t.example_params, "example") for n, t in TEMPLATES.items()] + [(n, p, "extra") for n, p in EXTRA_CASES]
    failures = 0
    for name, params, kind in cases:
        t = TEMPLATES[name]
        out = run_template(name, params, run_query=run_query)
        # the reference sees the same normalised parameters the template saw
        from src.retrieval import normalise_entities
        want = REFERENCE[name](T, normalise_entities(t, params))
        problem = rows_equal(out["rows"], want)
        status = "PASS" if problem is None else "FAIL"
        failures += problem is not None
        flag = "" if out["rows"] else "  (empty result: graph and csv agree there is no data)" if problem is None else ""
        print(f"{status}  {name:30s} [{kind}] {params}{flag}" + (f"\n      -> {problem}" if problem else ""))
    print(f"\n{len(cases) - failures}/{len(cases)} cases match the independent CSV computation")
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="data")
    sys.exit(1 if main(ap.parse_args().csv_dir) else 0)