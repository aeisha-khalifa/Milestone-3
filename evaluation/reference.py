"""Independent pandas implementation of every Cypher template, computed straight from the CSVs.

Purpose: a template can run without error and still be wrong. These functions answer the same
questions from the raw Milestone 2 CSVs (no graph, no Cypher), and evaluation/verify_templates.py
compares the two. They are a TEST ORACLE, not part of the application.
"""
import math
import os

import pandas as pd

from src.templates import MECHANICAL_STATUSES

NON_STARTERS = ["Did not qualify", "Did not prequalify", "Withdrew"]


def half_up(x, nd):
    """Round half away from zero (what Cypher round() does); Python's round() is half-to-even."""
    f = 10 ** nd
    return math.floor(x * f + 0.5) / f


class Tables:
    def __init__(self, csv_dir):
        rd = lambda f: pd.read_csv(os.path.join(csv_dir, f), na_values=["\\N"], keep_default_na=False)
        drivers, cons, circ = rd("drivers.csv"), rd("constructors.csv"), rd("circuits.csv")
        races, status = rd("races.csv"), rd("status.csv")
        drivers["driver"] = drivers["forename"] + " " + drivers["surname"]
        races = races.rename(columns={"name": "race"})
        races["date"] = pd.to_datetime(races["date"])
        self.circuits = circ.rename(columns={"name": "circuit", "location": "location_", "country": "country_"})
        self.races = races
        base = races[["raceId", "year", "round", "race", "circuitId", "date"]]
        res = (rd("results.csv")
               .merge(base, on="raceId").merge(drivers[["driverId", "driver"]], on="driverId")
               .merge(cons[["constructorId", "name"]].rename(columns={"name": "constructor"}), on="constructorId")
               .merge(status, on="statusId").merge(circ[["circuitId", "name"]].rename(columns={"name": "circuit"}), on="circuitId"))
        self.res = res
        q = (rd("qualifying.csv").merge(base, on="raceId").merge(drivers[["driverId", "driver"]], on="driverId"))
        self.q = q
        p = (rd("pit_stops.csv").merge(base, on="raceId").merge(drivers[["driverId", "driver"]], on="driverId")
             .merge(circ[["circuitId"]], on="circuitId"))
        self.pit = p
        self.drivers, self.cons = drivers, cons


def _years(df, p):
    if p.get("year_from") is not None:
        df = df[df["year"] >= p["year_from"]]
    if p.get("year_to") is not None:
        df = df[df["year"] <= p["year_to"]]
    return df


def _before(df, p):
    """Strictly before a race date (the Section 4 rule: no race on or after the scored race)."""
    if p.get("before_date") is not None:
        df = df[df["date"] < pd.Timestamp(p["before_date"])]
    return df


def _started(df):
    return df[~df["status"].isin(NON_STARTERS)]


def _dnf(df):
    s = df["status"]
    return df[(s != "Finished") & ~s.str.startswith("+") & ~s.isin(NON_STARTERS)]


def _race_sel(df, p):
    df = df[df["year"] == p["year"]]
    if p.get("gp_name"):
        df = df[df["race"].str.lower() == p["gp_name"].lower()]
    if p.get("circuit_id") is not None:
        df = df[df["circuitId"] == p["circuit_id"]]
    return df


def _wins(df): return int((df["position"] == 1).sum())
def _pods(df): return int((df["positionOrder"] <= 3).sum())
def _f(x): return float(x)


# ---------------------------------------------------------------- driver_performance
def driver_season_summary(T, p):
    d = _before(_started(T.res[(T.res.driverId == p["driver_id"]) & (T.res.year == p["year"])]), p)
    if d.empty: return []
    return [dict(driver=d.driver.iloc[0], season=p["year"], points=_f(d.points.sum()), wins=_wins(d),
                 podiums=_pods(d), races_started=int(d.raceId.nunique()))]

def driver_career_summary(T, p):
    d = _before(_started(_years(T.res[T.res.driverId == p["driver_id"]], p)), p)
    if d.empty: return []
    return [dict(driver=d.driver.iloc[0], first_season=int(d.year.min()), last_season=int(d.year.max()),
                 points=_f(d.points.sum()), wins=_wins(d), podiums=_pods(d), races_started=int(d.raceId.nunique()))]

def driver_results_at_circuit(T, p):
    d = _before(_started(_years(T.res[(T.res.driverId == p["driver_id"]) & (T.res.circuitId == p["circuit_id"])], p)), p)
    if d.empty: return []
    return [dict(driver=d.driver.iloc[0], circuit=d.circuit.iloc[0], wins=_wins(d), podiums=_pods(d),
                 avg_finish=half_up(d.positionOrder.mean(), 2), races_started=int(d.raceId.nunique()))]

def driver_best_circuits(T, p):
    d = _started(_years(T.res[T.res.driverId == p["driver_id"]], p))
    g = d.groupby("circuit").apply(lambda x: pd.Series(dict(wins=_wins(x), podiums=_pods(x), races_started=x.raceId.nunique())), include_groups=False).reset_index()
    g = g.sort_values(["wins", "podiums", "circuit"], ascending=[False, False, True]).head(5)
    return [dict(driver=d.driver.iloc[0], circuit=r.circuit, wins=int(r.wins), podiums=int(r.podiums),
                 races_started=int(r.races_started)) for r in g.itertuples()] if not d.empty else []

# ---------------------------------------------------------------- constructor_performance
def constructor_season_summary(T, p):
    d = T.res[(T.res.constructorId == p["constructor_id"]) & (T.res.year == p["year"])]
    if d.empty: return []
    return [dict(constructor=d.constructor.iloc[0], season=p["year"], points=_f(d.points.sum()), wins=_wins(d),
                 podiums=_pods(d), races=int(d.raceId.nunique()))]

def constructor_reliability(T, p):
    d = _before(_years(T.res[T.res.constructorId == p["constructor_id"]], p), p)
    if d.empty: return []
    cls = int(((d.status == "Finished") | d.status.str.startswith("+")).sum())
    return [dict(constructor=d.constructor.iloc[0], entries=len(d), classified=cls, reliability=half_up(cls / len(d), 4))]

def constructor_best_seasons(T, p):
    d = _years(T.res[T.res.constructorId == p["constructor_id"]], p)
    g = d.groupby("year").apply(lambda x: pd.Series(dict(points=x.points.sum(), wins=_wins(x))), include_groups=False).reset_index()
    g = g.sort_values(["points", "wins", "year"], ascending=[False, False, True]).head(5)
    return [dict(constructor=d.constructor.iloc[0], season=int(r.year), points=_f(r.points), wins=int(r.wins)) for r in g.itertuples()]

def constructor_top_drivers(T, p):
    d = _years(T.res[T.res.constructorId == p["constructor_id"]], p)
    g = d.groupby("driver").apply(lambda x: pd.Series(dict(points=x.points.sum(), wins=_wins(x))), include_groups=False).reset_index()
    g = g.sort_values(["points", "wins", "driver"], ascending=[False, False, True]).head(5)
    return [dict(constructor=d.constructor.iloc[0], driver=r.driver, points=_f(r.points), wins=int(r.wins)) for r in g.itertuples()]

# ---------------------------------------------------------------- head_to_head
def _pairs(T, p):
    a = _years(T.res[T.res.driverId == p["driver_id"]], p)[["raceId", "driver", "positionOrder", "constructorId", "constructor"]]
    b = T.res[T.res.driverId == p["driver_id_2"]][["raceId", "driver", "positionOrder", "constructorId"]]
    return a.merge(b, on="raceId", suffixes=("_1", "_2"))

def head_to_head_all_races(T, p):
    m = _pairs(T, p)
    if m.empty: return []
    return [dict(driver_1=m.driver_1.iloc[0], driver_2=m.driver_2.iloc[0],
                 driver_1_ahead=int((m.positionOrder_1 < m.positionOrder_2).sum()),
                 driver_2_ahead=int((m.positionOrder_2 < m.positionOrder_1).sum()), shared_races=int(m.raceId.nunique()))]

def teammate_head_to_head(T, p):
    m = _pairs(T, p)
    m = m[m.constructorId_1 == m.constructorId_2]
    if p.get("constructor_id") is not None: m = m[m.constructorId_1 == p["constructor_id"]]
    out = [dict(driver_1=g.driver_1.iloc[0], driver_2=g.driver_2.iloc[0], constructor=c,
                driver_1_ahead=int((g.positionOrder_1 < g.positionOrder_2).sum()),
                driver_2_ahead=int((g.positionOrder_2 < g.positionOrder_1).sum()), shared_races=int(g.raceId.nunique()))
           for c, g in m.groupby("constructor")]
    return sorted(out, key=lambda r: (-r["shared_races"], r["constructor"]))[:10]

def season_driver_comparison(T, p):
    d = T.res[(T.res.year == p["year"]) & T.res.driverId.isin([p["driver_id"], p["driver_id_2"]])]
    out = [dict(driver=n, season=p["year"], points=_f(g.points.sum()), wins=_wins(g), podiums=_pods(g), races=int(g.raceId.nunique()))
           for n, g in d.groupby("driver")]
    return sorted(out, key=lambda r: (-r["points"], -r["wins"], r["driver"]))[:2]

def career_comparison(T, p):
    d = _started(_years(T.res[T.res.driverId.isin([p["driver_id"], p["driver_id_2"]])], p))
    out = [dict(driver=n, wins=_wins(g), podiums=_pods(g), points=_f(g.points.sum()), races_started=int(g.raceId.nunique()))
           for n, g in d.groupby("driver")]
    return sorted(out, key=lambda r: (-r["wins"], -r["podiums"], r["driver"]))[:2]

# ---------------------------------------------------------------- race_circuit_facts
def race_podium(T, p):
    d = _race_sel(T.res, p); d = d[d.positionOrder <= 3].sort_values(["round", "positionOrder"]).head(6)
    return [dict(race=r.race, season=int(r.year), finishing_position=int(r.positionOrder), driver=r.driver, constructor=r.constructor) for r in d.itertuples()]

def circuit_race_history(T, p):
    r = _years(T.races[T.races.circuitId == p["circuit_id"]], p)
    c = T.circuits[T.circuits.circuitId == p["circuit_id"]]
    if r.empty: return []
    return [dict(circuit=c.circuit.iloc[0], location=c.location_.iloc[0], country=c.country_.iloc[0],
                 races_held=len(r), first_year=int(r.year.min()), last_year=int(r.year.max()))]

def circuit_location(T, p):
    c = T.circuits[T.circuits.circuitId == p["circuit_id"]]
    if c.empty: return []
    c = c.iloc[0]
    return [dict(circuit=c.circuit, location=c.location_, country=c.country_, latitude=_f(c.lat), longitude=_f(c.lng), altitude_m=int(c.alt))]

def circuit_top_winners(T, p):
    d = _years(T.res[(T.res.circuitId == p["circuit_id"]) & (T.res.position == 1)], p)
    g = d.groupby("driver").raceId.nunique().reset_index(name="wins").sort_values(["wins", "driver"], ascending=[False, True]).head(5)
    return [dict(circuit=d.circuit.iloc[0], driver=r.driver, wins=int(r.wins)) for r in g.itertuples()] if not d.empty else []

# ---------------------------------------------------------------- qualifying_grid
def race_biggest_gainers(T, p):
    d = _started(_race_sel(T.res, p)); d = d[d.grid > 0].copy(); d["gain"] = d.grid - d.positionOrder
    d = d.sort_values(["gain", "driver"], ascending=[False, True]).head(5)
    return [dict(race=r.race, driver=r.driver, grid=int(r.grid), finish=int(r.positionOrder), places_gained=int(r.gain)) for r in d.itertuples()]

def driver_pole_positions(T, p):
    d = _started(_years(T.res[T.res.driverId == p["driver_id"]], p))
    if d.empty: return []
    return [dict(driver=d.driver.iloc[0], poles=int((d.grid == 1).sum()), races_started=int(d.raceId.nunique()))]

def circuit_front_row_conversion(T, p):
    d = _years(T.res[(T.res.circuitId == p["circuit_id"]) & T.res.grid.isin([1, 2]) & (T.res.race != "Indianapolis 500")], p)
    if d.empty: return []
    pods = _pods(d)
    return [dict(circuit=d.circuit.iloc[0], front_row_starts=len(d), podiums=pods, conversion_rate=half_up(pods / len(d), 4))]

def driver_q3_appearances(T, p):
    d = _years(T.q[T.q.driverId == p["driver_id"]], p)
    if d.empty: return []
    return [dict(driver=d.driver.iloc[0], qualifying_sessions_recorded=len(d), q3_appearances=int(d.q3.notna().sum()))]

# ---------------------------------------------------------------- pit_stops_strategy
def race_fastest_pit_stops(T, p):
    d = _race_sel(T.pit, p).sort_values(["milliseconds", "driver"]).head(5)
    return [dict(race=r.race, driver=r.driver, stop_number=int(r.stop), lap=int(r.lap), duration=str(r.duration), milliseconds=int(r.milliseconds)) for r in d.itertuples()]

def race_pit_stop_summary(T, p):
    d = _race_sel(T.pit, p)
    out = []
    for race, g in d.groupby("race"):
        out.append(dict(race=race, total_stops=len(g), drivers_stopped=int(g.driverId.nunique()),
                        avg_stops_per_driver=half_up(len(g) / g.driverId.nunique(), 2), fastest_ms=int(g.milliseconds.min())))
    return out

def driver_pit_stop_average(T, p):
    d = T.pit[(T.pit.driverId == p["driver_id"]) & (T.pit.year == p["year"])]
    if d.empty: return []
    short = d[d.milliseconds < 60000]
    return [dict(driver=d.driver.iloc[0], season=p["year"], total_stops=len(d), races_with_stops=int(d.raceId.nunique()),
                 stops_60s_or_longer=len(d) - len(short),
                 avg_stop_seconds=None if short.empty else half_up(short.milliseconds.sum() / len(short) / 10.0, 0) / 100.0,
                 fastest_stop_seconds=half_up(d.milliseconds.min() / 10.0, 0) / 100.0)]

def season_fastest_pit_stops(T, p):
    d = T.pit[T.pit.year == p["year"]].sort_values(["milliseconds", "driver"]).head(5)
    return [dict(season=p["year"], race=r.race, driver=r.driver, lap=int(r.lap), duration=str(r.duration), milliseconds=int(r.milliseconds)) for r in d.itertuples()]

# ---------------------------------------------------------------- season_history
def season_points_leaders(T, p):
    d = T.res[T.res.year == p["year"]]
    g = d.groupby("driver").apply(lambda x: pd.Series(dict(points=x.points.sum(), wins=_wins(x))), include_groups=False).reset_index()
    g = g.sort_values(["points", "wins", "driver"], ascending=[False, False, True]).head(3)
    return [dict(season=p["year"], driver=r.driver, points=_f(r.points), wins=int(r.wins)) for r in g.itertuples()]

def season_drivers(T, p):
    d = _started(T.res[T.res.year == p["year"]])
    if d.empty: return []
    names = sorted(d.driver.unique())
    return [dict(season=p["year"], drivers_count=len(names), drivers=names)]

def team_changes_between_seasons(T, p):
    d = T.res[T.res.year.isin([p["year_from"], p["year_to"]])]
    e = d.groupby(["driverId", "driver", "year", "constructorId", "constructor"]).size().reset_index(name="n")
    e = e.sort_values(["n", "constructorId"], ascending=[False, True])              # most entries, then lowest id
    main = e.groupby(["driverId", "driver", "year"]).first().reset_index()
    a = main[main.year == p["year_from"]].set_index("driverId"); b = main[main.year == p["year_to"]].set_index("driverId")
    both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    ch = both[both.constructorId_a != both.constructorId_b]
    if ch.empty: return [dict(drivers_changed=0, changes=[])]
    moves = sorted(f"{r.driver_a}: {r.constructor_a} -> {r.constructor_b}" for r in ch.itertuples())
    return [dict(drivers_changed=len(ch), changes=moves)]

def driver_team_history(T, p):
    d = _started(_years(T.res[T.res.driverId == p["driver_id"]], p))
    out = [dict(driver=d.driver.iloc[0], constructor=c, first_season=int(g.year.min()), last_season=int(g.year.max()), races_started=int(g.raceId.nunique()))
           for c, g in d.groupby("constructor")]
    return sorted(out, key=lambda r: (r["first_season"], r["constructor"]))[:15]

# ---------------------------------------------------------------- retirements_status
def driver_retirement_reasons(T, p):
    d = _dnf(_years(T.res[T.res.driverId == p["driver_id"]], p))
    g = d.groupby("status").size().reset_index(name="times").sort_values(["times", "status"], ascending=[False, True]).head(5)
    return [dict(driver=d.driver.iloc[0], reason=r.status, times=int(r.times)) for r in g.itertuples()] if not d.empty else []

def constructor_mechanical_rate(T, p):
    d = _started(_years(T.res[T.res.constructorId == p["constructor_id"]], p))
    if d.empty: return []
    mech = int(d.status.isin(MECHANICAL_STATUSES).sum())
    return [dict(constructor=d.constructor.iloc[0], race_starts=len(d), mechanical_retirements=mech, mechanical_rate=half_up(mech / len(d), 4))]

def season_retirement_reasons(T, p):
    d = _dnf(T.res[T.res.year == p["year"]])
    g = d.groupby("status").size().reset_index(name="times").sort_values(["times", "status"], ascending=[False, True]).head(5)
    return [dict(season=p["year"], reason=r.status, times=int(r.times)) for r in g.itertuples()]

def race_retirements(T, p):
    d = _dnf(_race_sel(T.res, p)).sort_values(["round", "laps", "driver"], ascending=[True, False, True]).head(25)
    return [dict(race=r.race, driver=r.driver, reason=r.status, laps_completed=int(r.laps)) for r in d.itertuples()]


REFERENCE = {f.__name__: f for f in [
    driver_season_summary, driver_career_summary, driver_results_at_circuit, driver_best_circuits,
    constructor_season_summary, constructor_reliability, constructor_best_seasons, constructor_top_drivers,
    head_to_head_all_races, teammate_head_to_head, season_driver_comparison, career_comparison,
    race_podium, circuit_race_history, circuit_location, circuit_top_winners,
    race_biggest_gainers, driver_pole_positions, circuit_front_row_conversion, driver_q3_appearances,
    race_fastest_pit_stops, race_pit_stop_summary, driver_pit_stop_average, season_fastest_pit_stops,
    season_points_leaders, season_drivers, team_changes_between_seasons, driver_team_history,
    driver_retirement_reasons, constructor_mechanical_rate, season_retirement_reasons, race_retirements]}