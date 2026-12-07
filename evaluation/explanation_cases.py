"""Build the driver-and-race explanation cases (brief, section 6):  python -m evaluation.explanation_cases

Picks cases from the held-out test seasons (2022-2024, never used to train the model), covering every kind of
outcome: predicted podium that happened, predicted podium that did not, a surprise podium the model did not
expect, and clear non-podiums, plus a pit-lane start and a driver with no race history.

For each case it runs the live prediction (saved model, live SHAP, graph facts strictly before the race) and
writes evaluation/explanation_cases.json with the prediction, the explanation context, the exact prompt for the
language model and the plain fallback text. Needs Neo4j for the graph facts.
"""
import json
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
from src import predictor as P

TEST_FROM = 2022


def pick_cases():
    art = P._artifacts()
    t = art["table"]
    t = t[(t.year >= TEST_FROM) & ~t.index.isin(list(P._non_starters()))].copy()
    t["p"] = P._artifacts()["model"].predict_proba(t[art["features"]])[:, 1]
    thr = art["threshold"]
    t["pred"] = t.p >= thr
    cases, used = [], set()

    def take(label, df, key, ascending=False):
        df = df[~df.index.isin(used)].sort_values(key, ascending=ascending)
        # one case per driver and race weekend, and keep the cases varied across drivers
        for idx, r in df.iterrows():
            if r.driverId not in {c[1].driverId for c in cases}:
                cases.append((label, r)); used.add(idx); return

    take("predicted podium, and it happened (true positive)", t[t.pred & (t.podium == 1)], "p")
    take("predicted podium, but it did not happen (false positive)", t[t.pred & (t.podium == 0)], "p")
    take("not predicted, but the driver did finish on the podium (false negative)", t[~t.pred & (t.podium == 1)], "p", True)
    take("predicted non-podium, and it was (true negative)", t[~t.pred & (t.podium == 0)], "p", True)
    take("borderline: probability closest to the threshold", t.assign(d=(t.p - thr).abs()), "d", True)
    take("starts from the pit lane (no normal grid slot)", t[t.grid_zero == 1], "p")
    take("no earlier race in the data (form features not available)", t[t.drv_form3.isna()], "p")
    take("pole position, strong team", t[(t.grid_pos == 1)], "p", True)
    return cases


def main(run_query=None, out_path="evaluation/explanation_cases.json", with_lime=True):
    races = pd.read_csv(P.DATA / "races.csv").set_index("raceId")
    drivers = pd.read_csv(P.DATA / "drivers.csv").set_index("driverId")
    out = []
    for label, r in pick_cases():
        race_id, driver_id = int(r.raceId), int(r.driverId)
        row = P.lookup_row(driver_id, race_id)
        name = f"{drivers.loc[driver_id, 'forename']} {drivers.loc[driver_id, 'surname']}"
        ctx = {"driver_id": driver_id, "driver_name": name, "constructor_id": row["constructor_id"],
               "race_id": race_id, "race_name": f"{int(races.loc[race_id, 'year'])} {races.loc[race_id, 'name']}",
               "year": row["year"], "race_date": row["race_date"],
               "actual_position": row["actual_position"], "actual_podium": row["actual_podium"]}
        res = P.run_prediction(row["features"], ctx, run_query, with_lime=with_lime)
        ectx = P.explanation_context(res)
        out.append({"case": label, "driver": name, "race": ctx["race_name"], "driver_id": driver_id, "race_id": race_id,
                    "features": row["features"], "probability": res["prediction"]["probability"],
                    "predicted": res["prediction"]["label"], "actual_position": row["actual_position"],
                    "actual_podium": row["actual_podium"], "top_up": ectx["pushed_up"], "top_down": ectx["pushed_down"],
                    "facts_with_data": [f["title"] for f in res["facts"] if f["has_data"]],
                    "facts_without_data": ectx["facts_without_data"],
                    "lime_top": res["lime"]["rules"][:3] if res["lime"] else None,
                    "context": ectx, "prompt": P.build_explanation_prompt(ectx),
                    "fallback_explanation": P.fallback_explanation(ectx)})
    json.dump(out, open(out_path, "w"), indent=1, ensure_ascii=False, default=str)
    kinds = {o["predicted"] for o in out}
    assert {"podium", "not podium"} <= kinds, "need at least one predicted podium and one predicted non-podium"
    return out


if __name__ == "__main__":
    from src.db import run_query
    for o in main(run_query):
        print(f"\n[{o['case']}]\n  {o['driver']} - {o['race']}: {o['probability']:.1%} -> {o['predicted']} | actual P{o['actual_position']}")
        print("  up:  ", [(x['label'], x['points']) for x in o['top_up']])
        print("  down:", [(x['label'], x['points']) for x in o['top_down']])
    print("\nwrote evaluation/explanation_cases.json")