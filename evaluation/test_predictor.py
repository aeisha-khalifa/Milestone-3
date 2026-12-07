"""Tests for the prediction module (Section 4):  python -m evaluation.test_predictor

Needs the saved model files in models/ and the CSVs in data/. Neo4j is needed only for the graph-fact tests
(skipped with a message if it is not reachable).
"""
import math
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src import predictor as P

PASS = FAIL = 0


def check(label, ok, detail=""):
    global PASS, FAIL
    PASS += bool(ok)
    FAIL += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"   [{detail}]" if detail and not ok else ""))


def sample_rows(n=40, seed=0):
    t = P._artifacts()["table"]
    t = t[(t.year >= 2022) & ~t.index.isin(list(P._non_starters()))]
    return t.sample(n, random_state=seed)


def as_values(row):
    return {f: (None if pd.isna(row[f]) else (int(row[f]) if P.FEATURE_SPEC[f].kind != "float" else float(row[f])))
            for f in P.FEATURE_SPEC}


def main(run_query=None):
    art = P._artifacts()
    table = art["table"]
    starters = table[~table.index.isin(list(P._non_starters()))]

    print("== 1. The input design: ranges come from the data")
    for f, spec in P.FEATURE_SPEC.items():
        if spec.kind == "float" or spec.kind == "int":
            s = starters[f].dropna()
            ok = spec.minimum <= s.min() and s.max() <= spec.maximum
            slack = (spec.maximum - s.max()) / max(spec.maximum - spec.minimum, 1e-9)
            check(f"{f}: limits {spec.minimum:g}-{spec.maximum:g} cover the observed {s.min():.2f}-{s.max():.2f}", ok)
            m1_cap = f.endswith("_gap_pct") and spec.maximum == 20          # Milestone 1 sets gaps above 20 % to missing
            check(f"{f}: upper limit is tight, or is Milestone 1's documented 20 % cap", slack <= 0.15 or m1_cap, f"slack {slack:.0%}")
    check("circuit choices = the circuits that appear in the data", set(P.circuit_choices()) == set(starters.circuitId.astype(int)))
    rows = sample_rows(300, 1)
    bad = sum(P.validate_features(as_values(r))[1] != [] for _, r in rows.iterrows())
    check("every real pre-race row in the data passes the validator (300 sampled)", bad == 0, f"{bad} rejected")

    print("\n== 2. Refusals: no probability is returned")
    good = as_values(rows.iloc[0])
    cases = {
        "a missing feature": {k: v for k, v in good.items() if k != "grid_pos"},
        "a blank required value": {**good, "age": ""},
        "None for a required feature": {**good, "grid_pos": None},
        "grid slot below the range": {**good, "grid_pos": 0},
        "grid slot above the range": {**good, "grid_pos": 35},
        "a fractional grid slot": {**good, "grid_pos": 3.5},
        "a gap above 20 %": {**good, "q1_gap_pct": 25.0, "has_quali": 1},
        "a negative gap": {**good, "q_gap_pct": -1.0, "has_quali": 1},
        "age out of range": {**good, "age": 12},
        "text instead of a number": {**good, "age": "abc"},
        "NaN": {**good, "age": float("nan")},
        "a circuit that does not exist": {**good, "circuitId": 9999},
        "a 0/1 flag set to 2": {**good, "grid_zero": 2},
        "lap-time gaps without a qualifying result": {**good, "has_quali": 0, "q1_gap_pct": 1.0},
    }
    for label, vals in cases.items():
        try:
            P.predict(vals)
            check(f"refuses {label}", False, "a probability was returned")
        except P.InvalidFeatures as e:
            check(f"refuses {label}: '{e.errors[0][:70]}'", len(e.errors) >= 1)
    try:
        P.predict({k: v for k, v in good.items() if k not in ("age", "grid_pos")})
    except P.InvalidFeatures as e:
        check("reports every problem at once (2 missing fields -> 2 messages)", len(e.errors) == 2, str(e.errors))
    ok_null = P.predict({**good, "q3_gap_pct": None, "drv_form3": None, "drv_form5": None})
    check("an explicit 'not applicable' (None) is accepted for nullable features", 0 <= ok_null["probability"] <= 1)

    print("\n== 3. Prediction = the saved pipeline + the Milestone 1 threshold")
    ok = True
    for _, r in rows.head(40).iterrows():
        pr = P.predict(as_values(r))
        direct = float(art["model"].predict_proba(r[art["features"]].to_frame().T.astype("float64"))[0, 1])
        ok &= math.isclose(pr["probability"], direct, abs_tol=1e-12)
        ok &= pr["predicted_podium"] == (pr["probability"] >= art["threshold"])
    check("probability equals the pipeline's own predict_proba, class uses the saved threshold (40 rows)", ok)
    check(f"threshold is the Milestone 1 value ({art['threshold']:.4f})", math.isclose(art["threshold"], 0.3505903915276453))

    print("\n== 4. SHAP: additivity, determinism, same set-up as Milestone 1")
    maxerr, same = 0.0, True
    t0 = time.time()
    for _, r in rows.head(10).iterrows():
        v = as_values(r)
        pr, s1 = P.predict(v), P.shap_explain(v)
        maxerr = max(maxerr, abs(s1["reconstructed_probability"] - pr["probability"]))
    check(f"base value + sum of contributions = the model probability (10 rows, max error {maxerr:.1e})", maxerr < 1e-6)
    v = as_values(rows.iloc[3])
    a = P.shap_explain(v)
    P.shap_explain(as_values(rows.iloc[4]))                               # another row in between
    b = P.shap_explain(v)
    check("the same row gives identical contributions on a second call", all(math.isclose(x["shap"], y["shap"], abs_tol=1e-12) for x, y in zip(a["contributions"], b["contributions"])))
    check("top_positive are positive, top_negative are negative, each at least 0.5 points",
          all(c["shap"] >= P.MIN_EFFECT for c in a["top_positive"]) and all(c["shap"] <= -P.MIN_EFFECT for c in a["top_negative"]))
    # the explainer's global behaviour should agree with Milestone 1's saved global ranking
    agg = pd.DataFrame([{c["feature"]: abs(c["shap"]) for c in P.shap_explain(as_values(r))["contributions"]} for _, r in sample_rows(40, 2).iterrows()]).mean()
    g = art["global"]["mean |SHAP|"]
    rho = pd.Series(agg).rank().corr(g.rank(), method="pearson")
    top3_m1, top3_here = set(g.sort_values(ascending=False).index[:3]), set(agg.sort_values(ascending=False).index[:3])
    check(f"mean |SHAP| over 40 test rows correlates with the Milestone 1 global ranking (rank corr {rho:.2f})", rho > 0.6, f"{rho:.2f}")
    check(f"top-3 global features overlap Milestone 1's top 3 ({sorted(top3_here & top3_m1)})", len(top3_here & top3_m1) >= 2)
    print(f"      (SHAP time for 10 rows + 40 rows: {time.time() - t0:.1f}s)")

    print("\n== 5. LIME")
    l1, l2 = P.lime_explain(v), P.lime_explain(v)
    check("the same row gives the same LIME weights on a second call", [round(w, 9) for _, w in l1["rules"]] == [round(w, 9) for _, w in l2["rules"]])
    check(f"LIME returns 8 rules; local R^2 {l1['r2']:.2f}", len(l1["rules"]) == 8)
    fig = P.lime_figure(l1)
    sfig = P.shap_figure(a, P.predict(v))
    check("both explanation figures are produced", fig is not None and sfig is not None)

    print("\n== 6. Known races: lookup, pre-fill, actual result")
    r = table.loc[(1100, 830)] if (1100, 830) in table.index else None
    row = P.lookup_row(830, 1100)
    check("a stored driver-race returns its features, constructor, date and actual finish", row is not None and row["actual_position"] is not None, str(row)[:80])
    check("a driver who was not in that race returns None", P.lookup_row(830, 1) is None)
    fd = P.default_values()
    check("defaults are valid and consistent (they pass the validator)", P.validate_features(fd)[1] == [], str(P.validate_features(fd)[1]))
    if run_query is not None:
        pf = P.prefill({"driver_id": 846, "year": 2024, "gp_name": "Miami Grand Prix"}, run_query)
        f = pf["fields"]
        check("chat pre-fill finds the race and loads stored pre-race values (source 'dataset')", pf["race"] and f["grid_pos"]["source"] == "dataset", str(pf["notes"]))
        check("the race's actual result is attached for the prediction view", pf["row"] and pf["row"]["actual_position"] is not None)
        pf2 = P.prefill({"driver_id": 846, "year": 2024, "gp_name": "Miami Grand Prix", "grid": 3}, run_query)
        check("a value stated in the message wins over the dataset (source 'user')", pf2["fields"]["grid_pos"] == {"value": 3, "source": "user"})
        pf3 = P.prefill({"driver_id": 846, "circuit_id": 9, "grid": 2}, run_query)
        check("no known race: unsupplied fields stay 'default' (grey); stated ones are 'user'",
              pf3["fields"]["grid_pos"]["source"] == "user" and pf3["fields"]["age"]["source"] == "default" and pf3["fields"]["circuitId"]["source"] == "user")
        check("grid slot also fills the qualifying position by the Milestone 1 rule (source 'rule')", pf3["fields"]["quali_pos_imp"]["source"] == "rule")
        pf4 = P.prefill({"driver_id": 846, "year": 2020, "circuit_id": 9}, run_query)
        check("two races at one circuit in a season -> ask which one", pf4["race"] is None and any("More than one" in n for n in pf4["notes"]))
        pf5 = P.prefill({"driver_id": 846, "year": 2024, "gp_name": "Miami Grand Prix"}, run_query, use_dataset=False)
        check("use_dataset=False shows defaults for everything the message did not state", pf5["fields"]["grid_pos"]["source"] == "default")

        print("\n== 7. Graph facts: only races strictly before the scored race")
        ctx = {"driver_id": 846, "driver_name": "Lando Norris", "constructor_id": 1, "race_name": "Miami Grand Prix",
               "year": 2024, "race_date": "2024-05-05", **{k: pf["row"][k] for k in ("actual_position", "actual_podium")}}
        res = P.run_prediction(pf["row"]["features"], ctx, run_query)
        check("every fact query carried the race date as its cut-off", res["facts"] and all(f["params"].get("before_date") == "2024-05-05" for f in res["facts"]))
        season = next(f for f in res["facts"] if f["template"] == "driver_season_summary")
        csv_races = pd.read_csv("data/races.csv")
        before = csv_races[(csv_races.year == 2024) & (pd.to_datetime(csv_races.date) < "2024-05-05")].raceId
        n_expected = int(pd.read_csv("data/results.csv").query("driverId == 846").raceId.isin(before).sum())
        check(f"season-so-far counts only the {n_expected} races before 2024-05-05 (not Miami, not later)", season["rows"] and season["rows"][0]["races_started"] == n_expected, str(season["rows"]))
        ctxd = P.explanation_context(res)
        text = P.fallback_explanation(ctxd)
        check("fallback explanation has no causal language", P.flag_causal_language(text) == [], str(P.flag_causal_language(text)))
        check("fallback names every top contribution (fidelity recall = 1)", P.explanation_fidelity(text, ctxd)["recall"] == 1.0, str(P.explanation_fidelity(text, ctxd)))
        prompt = P.build_explanation_prompt(ctxd)
        check("prompt has the three parts: persona, context, task", all(h in prompt for h in ("PERSONA", "CONTEXT", "TASK")))
        check("prompt forbids causal wording and invented facts", "NEVER say" in prompt and "Do not invent" in prompt)
        res2 = P.run_prediction(pf["row"]["features"], {**ctx, "race_date": None}, run_query)
        check("without a race date no graph facts are fetched (and the note says why)", res2["facts"] == [] and res2["facts_note"])
        try:
            P.run_prediction({**pf["row"]["features"], "grid_pos": 99}, ctx, run_query)
            check("an invalid row never reaches the explainer", False)
        except P.InvalidFeatures:
            check("an invalid row never reaches the explainer or the graph", True)
    else:
        print("   (graph tests skipped: no run_query given)")
    print(f"\n{PASS} passed, {FAIL} failed")
    return FAIL


if __name__ == "__main__":
    try:                                       # use the real graph when Neo4j is reachable
        from src.db import run_query
        run_query("RETURN 1 AS ok", {})
    except Exception as exc:
        print(f"(Neo4j not reachable: {type(exc).__name__}; graph tests will be skipped)")
        run_query = None
    sys.exit(1 if main(run_query=run_query) else 0)