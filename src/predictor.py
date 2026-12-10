"""Podium prediction and explanation (Section 4 of the Milestone 3 brief).

What this module does, in the order a prediction flows through it
  1. FEATURE_SPEC / validate_features : the manual-input design. A value that is missing or outside its
                                         valid range is refused, and no probability is returned.
  2. prefill                           : chat -> prediction view. Fills the form from the entities found in
                                         the message; unsupplied fields get defaults (marked 'default').
  3. predict                           : the SAVED Milestone 1 pipeline + the Milestone 1 threshold.
                                         Nothing is fitted here: the model and its preprocessing are loaded.
  4. shap_explain / lime_explain       : live local explanations with the same explainer set-up as Milestone 1.
  5. graph_facts                       : supporting facts from the knowledge graph (Cypher templates), using
                                         only races whose date is STRICTLY BEFORE the scored race.
  6. explanation_context / build_explanation_prompt / fallback_explanation : what the language model receives,
                                         and the plain reading shown when the API call fails.

The language model only turns these facts into sentences; it never produces a number.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "data"

# An effect smaller than this (0.5 percentage points of probability) is treated as "no real push".
MIN_EFFECT = 0.005
TOP_K = 3


# ======================================================================================
# 1. The manual-input design
# ======================================================================================
@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str                       # what the form shows
    friendly: str                    # how explanations name it for a fan
    kind: str                        # "float" | "int" | "choice"
    help: str                        # one sentence that guides the user
    why: str                         # where the valid range comes from (the data)
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    unit: str = ""
    nullable: bool = False           # None is an explicit, allowed answer ("not applicable")
    null_label: str = ""
    choices: dict = field(default_factory=dict)   # value -> label, for kind == "choice"
    aliases: tuple = ()              # words a fan would use for this feature in an explanation


_GAP_WHY = ("Observed {obs} in the 1994-2024 data; Milestone 1 sets gaps above 20 % to missing "
            "because they are broken or partial laps, so 20 is the upper limit.")

FEATURE_SPEC: dict[str, FeatureSpec] = {s.name: s for s in [
    FeatureSpec("q1_gap_pct", "Q1 gap to the fastest lap", "gap to the fastest Q1 lap", "float",
                "How much slower the driver's best Q1 lap was than the fastest Q1 lap of the weekend.",
                _GAP_WHY.format(obs="0.00-19.67 %"), 0, 20, 0.01, "%", True, "Did not set a Q1 time",
                aliases=("q1",)),
    FeatureSpec("q2_gap_pct", "Q2 gap to the fastest lap", "gap to the fastest Q2 lap", "float",
                "Same, for Q2. Leave empty if the driver was knocked out in Q1.",
                _GAP_WHY.format(obs="0.00-16.13 %"), 0, 20, 0.01, "%", True, "Did not reach Q2",
                aliases=("q2",)),
    FeatureSpec("q3_gap_pct", "Q3 gap to the fastest lap", "gap to the fastest Q3 lap", "float",
                "Same, for Q3. Leave empty if the driver did not reach Q3.",
                _GAP_WHY.format(obs="0.00-18.68 %"), 0, 20, 0.01, "%", True, "Did not reach Q3",
                aliases=("q3",)),
    FeatureSpec("q_gap_pct", "Best qualifying lap vs pole", "overall qualifying gap to pole", "float",
                "How much slower the driver's best qualifying lap was than the pole lap (0 = pole).",
                _GAP_WHY.format(obs="0.00-19.77 %"), 0, 20, 0.01, "%", True, "No qualifying lap time",
                aliases=("gap to pole", "qualifying gap", "gap to the pole")),
    FeatureSpec("quali_pos_imp", "Qualifying position", "qualifying position", "int",
                "Where the driver qualified (1 = pole). If there was no qualifying result, enter the grid slot.",
                "Observed 1-34 (grids of 34 cars existed in the early years; modern grids have 20-22).",
                1, 34, 1, "position", aliases=("qualifying position", "qualified")),
    FeatureSpec("has_quali", "Qualifying result exists?", "whether a qualifying result exists", "choice",
                "Choose 'Yes' if a qualifying position or lap time is known for this race.",
                "A 0/1 flag in the training data. When it is 0, no lap-time gap exists (0 exceptions in the data).",
                choices={0: "No qualifying result recorded", 1: "Qualifying result recorded"},
                aliases=("qualifying result exists",)),
    FeatureSpec("grid_pos", "Starting grid position", "starting grid position", "int",
                "The slot the driver starts from (1 = pole).",
                "Observed 1-34. A pit-lane starter is placed behind the last car (16-28 in the data).",
                1, 34, 1, "position", aliases=("grid position", "starting position", "grid slot", "started from", "starting from")),
    FeatureSpec("grid_zero", "Starts from the pit lane?", "pit-lane start", "choice",
                "Choose 'Yes' if the driver has no normal grid slot (pit-lane start).",
                "A 0/1 flag: 130 of 24,686 scored starts in the data are pit-lane starts.",
                choices={0: "Normal grid slot", 1: "Pit-lane start / no grid slot"},
                aliases=("pit-lane", "pit lane")),
    FeatureSpec("drv_form3", "Driver form, last 3 races", "driver's recent form (last 3 races)", "float",
                "Average share of the race winner's points the driver scored in his previous 3 races "
                "(1 = won them all, 0 = scored nothing). Leave empty for a driver's first race.",
                "Observed 0.00-1.00, because it is a share of the winner's points.",
                0, 1, 0.01, "share of winner's points", True, "No earlier race (first race)",
                aliases=("last 3 races", "form over the last three", "three-race form")),
    FeatureSpec("drv_form5", "Driver form, last 5 races", "driver's recent form (last 5 races)", "float",
                "Same, over the previous 5 races.",
                "Observed 0.00-1.00 (share of the winner's points).",
                0, 1, 0.01, "share of winner's points", True, "No earlier race (first race)",
                aliases=("last 5 races", "form over the last five", "recent form", "driver form")),
    FeatureSpec("cons_form3", "Team form, last 3 races", "team's recent form (last 3 races)", "float",
                "Average of the team's combined points as a share of the winner's points, previous 3 races. "
                "A team with two strong cars can exceed 1.",
                "Observed 0.00-2.21 (two cars can together score more than the winner); limit set to 2.25.",
                0, 2.25, 0.01, "share of winner's points", True, "No earlier race for this team",
                aliases=("team form over the last three", "team's last 3")),
    FeatureSpec("cons_form5", "Team form, last 5 races", "team's recent form (last 5 races)", "float",
                "Same, over the previous 5 races.",
                "Observed 0.00-2.13; limit set to 2.25 to match the 3-race feature.",
                0, 2.25, 0.01, "share of winner's points", True, "No earlier race for this team",
                aliases=("team form", "team's recent form", "constructor form", "team's last 5")),
    FeatureSpec("circuitId", "Circuit", "circuit", "choice",
                "The circuit of the race.",
                "The 77 circuits that appear in the scored races (Milestone 1 one-hot encodes them).",
                aliases=("circuit", "track")),
    FeatureSpec("age", "Driver age on race day", "driver's age", "float",
                "Age in years on the day of the race.",
                "Observed 17.45-56.78 years.", 17, 57, 0.1, "years", aliases=("age", "years old")),
]}


class InvalidFeatures(ValueError):
    """Raised instead of returning a probability when the input is missing or out of range."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@lru_cache(maxsize=1)
def circuit_choices() -> dict:
    """circuitId -> circuit name, for the 77 circuits that appear in the scored races."""
    ids = sorted(int(c) for c in _artifacts()["table"]["circuitId"].dropna().unique())
    names = {}
    p = DATA / "circuits.csv"
    if p.exists():
        c = pd.read_csv(p, na_values=["\\N"])
        names = dict(zip(c["circuitId"].astype(int), c["name"]))
    return {i: names.get(i, f"Circuit {i}") for i in ids}


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def validate_features(values: dict) -> tuple[dict, list[str]]:
    """Check a complete feature dict. Returns (clean_values, errors); `errors == []` means valid.

    * every feature must be present: a missing key is refused;
    * None is accepted only for features marked nullable (an explicit "not applicable" answer);
    * numbers must be finite and inside the valid range; integers must be whole numbers;
    * choices must be one of the allowed values;
    * cross-check from the data: with no qualifying result, no lap-time gap can exist.
    """
    errors, clean = [], {}
    choices_circuit = circuit_choices()
    for name, spec in FEATURE_SPEC.items():
        if name not in values:
            errors.append(f"{spec.label}: missing. Please enter a value.")
            continue
        v = values[name]
        if _is_missing(v):
            if spec.nullable:
                clean[name] = None
            else:
                errors.append(f"{spec.label}: required. Please enter a value.")
            continue
        try:
            if isinstance(v, bool):
                raise ValueError
            x = float(v)
        except (TypeError, ValueError):
            errors.append(f"{spec.label}: '{v}' is not a number.")
            continue
        if not math.isfinite(x):
            errors.append(f"{spec.label}: '{v}' is not a finite number.")
            continue
        if spec.kind == "choice":
            allowed = choices_circuit if name == "circuitId" else spec.choices
            if x != int(x) or int(x) not in allowed:
                errors.append(f"{spec.label}: {v!r} is not one of the allowed options "
                              f"({'the 77 listed circuits' if name == 'circuitId' else ', '.join(map(str, allowed))}).")
                continue
            clean[name] = int(x)
            continue
        if spec.kind == "int" and x != int(x):
            errors.append(f"{spec.label}: {x:g} must be a whole number.")
            continue
        if not (spec.minimum <= x <= spec.maximum):
            unit = f" {spec.unit}" if spec.unit else ""
            errors.append(f"{spec.label}: {x:g} is outside the valid range {spec.minimum:g} to {spec.maximum:g}{unit}.")
            continue
        clean[name] = int(x) if spec.kind == "int" else x
    if clean.get("has_quali") == 0:
        gaps = [n for n in ("q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "q_gap_pct") if clean.get(n) is not None]
        if gaps:
            errors.append("Lap-time gaps were entered but 'Qualifying result exists?' is No. "
                          "Choose Yes, or clear the gaps.")
    return clean, errors


# ======================================================================================
# 2. Saved artefacts (loaded once, never fitted)
# ======================================================================================
@lru_cache(maxsize=1)
def _artifacts() -> dict:
    meta = joblib.load(MODELS / "model_meta.joblib")
    features = list(meta["features"])
    if features != list(FEATURE_SPEC):
        raise RuntimeError(f"FEATURE_SPEC does not match the saved model's features: {features}")
    table = pd.read_csv(MODELS / "feature_table.csv", parse_dates=["date"])
    fill = pd.Series(meta["fill_values"])
    lime_train = pd.read_csv(MODELS / "lime_train.csv")[features].fillna(fill)      # same as Milestone 1
    return {
        "model": joblib.load(MODELS / "podium_model.joblib"),
        "meta": meta, "features": features, "threshold": float(meta["threshold"]), "fill": fill,
        "background": pd.read_csv(MODELS / "shap_background.csv")[features].astype("float64"),
        "lime_train": lime_train.to_numpy(dtype="float64"),
        "global": pd.read_csv(MODELS / "shap_global_importance.csv", index_col=0),
        "table": table.drop_duplicates(["raceId", "driverId"]).set_index(["raceId", "driverId"], drop=False),
    }


def _row(clean: dict) -> pd.DataFrame:
    """One-row float frame in the model's training order; None -> NaN (the pipeline imputes it)."""
    cols = _artifacts()["features"]
    return pd.DataFrame([[np.nan if clean[c] is None else float(clean[c]) for c in cols]], columns=cols)


# ======================================================================================
# 3. Prediction with the saved pipeline
# ======================================================================================
def predict(values: dict) -> dict:
    """Podium probability and class from the SAVED Milestone 1 pipeline and threshold. Never refits."""
    clean, errors = validate_features(values)
    if errors:
        raise InvalidFeatures(errors)
    art = _artifacts()
    p = float(art["model"].predict_proba(_row(clean))[0, 1])
    return {"probability": p, "threshold": art["threshold"], "predicted_podium": p >= art["threshold"],
            "label": "podium" if p >= art["threshold"] else "not podium", "features": clean}


# ======================================================================================
# 4. Live local explanations (same set-up as Milestone 1)
# ======================================================================================
def _f_proba(X) -> np.ndarray:
    art = _artifacts()
    return art["model"].predict_proba(pd.DataFrame(np.asarray(X, dtype="float64"), columns=art["features"]))[:, 1]


def _shap_explainer():
    """Milestone 1 set-up: PermutationExplainer, Independent masker on a 100-row training-season background, seed 0.
    Built fresh for every explained row: the explainer keeps a running random state, so a shared one would give a
    slightly different explanation for the same row on a second click. A fresh one is reproducible."""
    import shap
    return shap.PermutationExplainer(_f_proba, shap.maskers.Independent(_artifacts()["background"], max_samples=100), seed=0)


def shap_explain(values: dict) -> dict:
    """Local SHAP contributions for ONE row, in probability units (x100 = percentage points)."""
    clean, errors = validate_features(values)
    if errors:
        raise InvalidFeatures(errors)
    art, n = _artifacts(), len(_artifacts()["features"])
    X = _row(clean)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = _shap_explainer()(X, max_evals=2 * n + 1, silent=True)          # Milestone 1: max_evals = 2 * n_features + 1
    base, vals = float(sv.base_values[0]), sv.values[0]
    contributions = []
    for f, v in zip(art["features"], vals):
        contributions.append({"feature": f, "label": FEATURE_SPEC[f].friendly, "value": clean[f],
                              "shap": float(v), "points": float(v) * 100})
    contributions.sort(key=lambda c: -abs(c["shap"]))
    pos = [c for c in contributions if c["shap"] >= MIN_EFFECT][:TOP_K]
    neg = [c for c in sorted(contributions, key=lambda c: c["shap"]) if c["shap"] <= -MIN_EFFECT][:TOP_K]
    return {"base_value": base, "contributions": contributions, "top_positive": pos, "top_negative": neg,
            "reconstructed_probability": base + float(vals.sum())}


def lime_explain(values: dict) -> dict:
    """Local LIME explanation for ONE row (Milestone 1 settings: 8 features, 5000 samples, random_state 0)."""
    from lime.lime_tabular import LimeTabularExplainer
    clean, errors = validate_features(values)
    if errors:
        raise InvalidFeatures(errors)
    art = _artifacts()
    cat_idx = [art["features"].index(c) for c in art["meta"]["lime_categorical"]]
    # Rebuilt on every call so the same row always gives the same explanation (LIME keeps a running RNG).
    explainer = LimeTabularExplainer(art["lime_train"], feature_names=art["features"],
                                     class_names=["no podium", "podium"], categorical_features=cat_idx,
                                     mode="classification", random_state=0)
    row = _row(clean).iloc[0].fillna(art["fill"]).to_numpy(dtype="float64")      # LIME cannot take NaN: pipeline medians
    exp = explainer.explain_instance(
        row, lambda X: art["model"].predict_proba(pd.DataFrame(X, columns=art["features"])),
        num_features=8, num_samples=5000)
    return {"rules": [(r, float(w)) for r, w in exp.as_list()], "local_prediction": float(exp.local_pred[0]),
            "r2": float(exp.score), "_exp": exp}


def shap_figure(shap_result: dict, prediction: dict, title: str = ""):
    """Horizontal bar chart of one row's SHAP contributions (green = pushes the probability up)."""
    from matplotlib.figure import Figure
    items = sorted(shap_result["contributions"], key=lambda c: abs(c["shap"]))[-10:]     # the 10 largest
    fig = Figure(figsize=(8, 4.6))
    ax = fig.subplots()
    colours = ["#2e8b57" if c["shap"] >= 0 else "#c0392b" for c in items]
    labels = [f"{c['label']} = {format_value(c['feature'], c['value'])}" for c in items]
    ax.barh(range(len(items)), [c["points"] for c in items], color=colours)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("effect on the podium probability (percentage points)")
    ax.set_title(title or f"SHAP: model estimate {prediction['probability']:.0%} "
                          f"(average on the background {shap_result['base_value']:.0%})", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def lime_figure(lime_result: dict):
    import matplotlib.pyplot as plt
    fig = lime_result["_exp"].as_pyplot_figure()
    fig.set_size_inches(8, 4)
    fig.axes[0].set_title("LIME (green = towards podium, red = away)", fontsize=10, loc="left")
    fig.tight_layout()
    plt.close(fig)
    return fig


# ======================================================================================
# 5. Looking up a known driver-race, and pre-filling the form from the chat
# ======================================================================================
@lru_cache(maxsize=1)
def _non_starters() -> frozenset:
    """(raceId, driverId) pairs that never started: Milestone 1 removed them before modelling."""
    r, s = DATA / "results.csv", DATA / "status.csv"
    if not (r.exists() and s.exists()):
        return frozenset()
    res = pd.read_csv(r, na_values=["\\N"]).merge(pd.read_csv(s), on="statusId")
    bad = res[res["status"].isin(["Did not qualify", "Did not prequalify", "Withdrew"])]
    return frozenset(zip(bad["raceId"], bad["driverId"]))


def lookup_row(driver_id: int, race_id: int) -> dict | None:
    """The stored pre-race features of one driver in one race (Milestone 1 feature table), plus what happened."""
    table = _artifacts()["table"]
    if (race_id, driver_id) not in table.index:
        return None
    row = table.loc[(race_id, driver_id)]
    feats = {f: (None if pd.isna(row[f]) else (int(row[f]) if FEATURE_SPEC[f].kind in ("int", "choice") else float(row[f])))
             for f in _artifacts()["features"]}
    started = (race_id, driver_id) not in _non_starters()
    return {"features": feats, "constructor_id": int(row["constructorId"]), "race_id": int(race_id),
            "driver_id": int(driver_id), "year": int(row["year"]), "race_date": row["date"].strftime("%Y-%m-%d"),
            "circuit_id": int(row["circuitId"]), "did_start": started,
            "actual_position": int(row["positionOrder"]) if started else None,
            "actual_podium": bool(row["podium"]) if started else None}


def default_values() -> dict:
    """Values used for anything the user did not supply (shown in grey). They are consistent with each other:
    no qualifying result and therefore no lap-time gaps, and the training-season medians for the rest."""
    art = _artifacts()
    d = {f: float(art["fill"][f]) for f in art["features"] if f in art["fill"]}
    for g in ("q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "q_gap_pct"):
        d[g] = None
    for i in ("quali_pos_imp", "grid_pos", "has_quali", "grid_zero"):
        d[i] = int(d[i])
    train = art["table"][art["table"]["year"] <= 2019]
    d["circuitId"] = int(train["circuitId"].mode().iloc[0])                       # the most frequent training circuit
    return d


_ALIASES = {"grid": "grid_pos", "grid_position": "grid_pos", "quali_position": "quali_pos_imp",
            "qualifying_position": "quali_pos_imp"}


def prefill(entities: dict, run_query=None, use_dataset: bool = True) -> dict:
    """Chat -> prediction view. Returns every form field with its value and where the value came from:
         'user'     the message said it (e.g. 'starting P3', a circuit)       -> normal style
         'dataset'  stored pre-race value of this driver in this known race   -> normal style, tagged
         'rule'     derived by a Milestone 1 row rule (qualifying pos <- grid)  -> normal style, tagged
         'default'  nothing supplied: training-season default                  -> GREY
    Set use_dataset=False to show defaults for everything that the message did not state.
    """
    from src import catalog
    notes, race, row = [], None, None
    defaults = default_values()
    fields = {f: {"value": v, "source": "default"} for f, v in defaults.items()}

    year, gp, cid = entities.get("year"), entities.get("gp_name"), entities.get("circuit_id")
    if year and (gp or cid):
        races = catalog.find_races(year, gp, cid, run_query)
        if len(races) > 1:
            notes.append("More than one race matches (" + "; ".join(r["name"] for r in races) + "): ask which one.")
        elif races:
            race = races[0]
        else:
            notes.append("No such race in the knowledge graph: the form keeps its defaults.")
    if race and entities.get("driver_id") and use_dataset:
        row = lookup_row(int(entities["driver_id"]), int(race["race_id"]))
        if row:
            for f, v in row["features"].items():
                fields[f] = {"value": v, "source": "dataset"}
        else:
            notes.append("This driver has no stored pre-race row for that race: defaults are shown.")
    if race:
        fields["circuitId"] = {"value": int(race["circuit_id"]), "source": "dataset" if row else "user"}
    elif cid:
        fields["circuitId"] = {"value": int(cid), "source": "user"}

    supplied = {}
    for k, v in entities.items():
        k = _ALIASES.get(k, k)
        if k in FEATURE_SPEC and v is not None:
            supplied[k] = v
    for k, v in supplied.items():
        fields[k] = {"value": v, "source": "user"}
    if "grid_pos" in supplied and "quali_pos_imp" not in supplied and fields["quali_pos_imp"]["source"] == "default":
        fields["quali_pos_imp"] = {"value": supplied["grid_pos"], "source": "rule"}
        notes.append("Qualifying position set to the grid slot (Milestone 1 rule when no qualifying result is given).")
    return {"fields": fields, "race": race, "row": row, "notes": notes,
            "driver_id": entities.get("driver_id")}


# ======================================================================================
# 6. Supporting facts from the knowledge graph (strictly before the scored race)
# ======================================================================================
def graph_facts(driver_id, circuit_id, constructor_id, race_date: str, year: int, run_query=None) -> list[dict]:
    """Pre-race facts from the Cypher templates. EVERY query receives before_date = race_date, so only races
    whose date is strictly earlier than the scored race are counted. A fact whose entities are unknown is skipped;
    a failed or empty query is reported, never invented.
    """
    from src.retrieval import run_template
    plan = []
    if driver_id and circuit_id:
        plan.append(("driver_results_at_circuit", f"The driver's record at this circuit before this race",
                     {"driver_id": driver_id, "circuit_id": circuit_id}))
    if driver_id and year:
        plan.append(("driver_season_summary", "The driver's season so far, before this race",
                     {"driver_id": driver_id, "year": year}))
    if driver_id:
        plan.append(("driver_career_summary", "The driver's career before this race", {"driver_id": driver_id}))
    if constructor_id:
        plan.append(("constructor_reliability", "The team's reliability over the last three seasons, before this race",
                     {"constructor_id": constructor_id, "year_from": year - 2 if year else None}))
    facts = []
    for template, title, ents in plan:
        ents = {**ents, "before_date": race_date}
        try:
            res = run_template(template, ents, run_query=run_query)
        except Exception as exc:                                    # a missing fact must never break the prediction
            facts.append({"title": title, "template": template, "has_data": False, "rows": [], "scope": "",
                          "error": type(exc).__name__, "params": ents})
            continue
        assert res["params"].get("before_date") == race_date, "pre-race cut-off not applied"
        facts.append({"title": title, "template": template, "has_data": res["has_data"], "rows": res["rows"],
                      "scope": res["scope"], "cypher": res["cypher"], "params": res["params"], "error": None})
    return facts


# ======================================================================================
# 7. One call for the prediction view
# ======================================================================================
def run_prediction(values: dict, context: dict | None = None, run_query=None, with_lime: bool = True) -> dict:
    """Validate -> predict -> SHAP (+ LIME) -> graph facts. No language model is called here.

    context (all optional): driver_id, driver_name, constructor_id, race_id, race_name, year, race_date,
    actual_position, actual_podium. Graph facts need driver_id and race_date; without a race date they are skipped.
    """
    pred = predict(values)                                          # raises InvalidFeatures: no probability returned
    shap_res = shap_explain(pred["features"])
    lime_res = lime_explain(pred["features"]) if with_lime else None
    ctx = dict(context or {})
    facts, facts_note = [], None
    if ctx.get("driver_id") and ctx.get("race_date"):
        facts = graph_facts(ctx["driver_id"], pred["features"]["circuitId"], ctx.get("constructor_id"),
                            ctx["race_date"], ctx.get("year"), run_query)
    else:
        facts_note = "No race date is known, so no pre-race facts were retrieved from the knowledge graph."
    return {"prediction": pred, "shap": shap_res, "lime": lime_res, "facts": facts, "facts_note": facts_note,
            "context": ctx}


# ======================================================================================
# 8. What the language model receives, and the plain reading used when it fails
# ======================================================================================
def format_value(feature: str, value) -> str:
    if value is None:
        return "not available"
    if feature == "circuitId":
        return circuit_choices().get(int(value), f"circuit {int(value)}")
    if feature in ("grid_pos", "quali_pos_imp"):
        return f"P{int(value)}"
    if feature in ("has_quali", "grid_zero"):
        return "yes" if int(value) else "no"
    if feature.endswith("_gap_pct"):
        return f"{value:.2f} % slower than the fastest"
    if feature.endswith(("form3", "form5")):
        return f"{value:.2f} of the winner's points"
    if feature == "age":
        return f"{value:.1f} years"
    return f"{value:g}"


def global_importance(top: int = 5) -> list[dict]:
    """The Milestone 1 global SHAP findings (mean |SHAP| on the validation seasons), strongest first."""
    g = _artifacts()["global"].sort_values("shap_rank").head(top)
    return [{"feature": f, "label": FEATURE_SPEC[f].friendly, "mean_abs_shap": float(r["mean |SHAP|"]),
             "rank": int(r["shap_rank"])} for f, r in g.iterrows()]


def explanation_context(result: dict) -> dict:
    """Everything the explanation may use. The prompt and the fallback are built ONLY from this dict."""
    pred, sh = result["prediction"], result["shap"]
    c = result["context"]
    return {
        "driver": c.get("driver_name"), "race": c.get("race_name"), "race_date": c.get("race_date"),
        "probability_percent": round(pred["probability"] * 100, 1),
        "threshold_percent": round(pred["threshold"] * 100, 1),
        "predicted": pred["label"],
        "average_percent": round(sh["base_value"] * 100, 1),
        "actual_position": c.get("actual_position"), "actual_podium": c.get("actual_podium"),
        "feature_values": [{"feature": f, "label": FEATURE_SPEC[f].friendly, "value": format_value(f, v)}
                           for f, v in pred["features"].items()],
        "pushed_up": [{"feature": x["feature"], "label": x["label"], "value": format_value(x["feature"], x["value"]),
                       "points": round(x["points"], 1)} for x in sh["top_positive"]],
        "pushed_down": [{"feature": x["feature"], "label": x["label"], "value": format_value(x["feature"], x["value"]),
                         "points": round(x["points"], 1)} for x in sh["top_negative"]],
        "global_importance": global_importance(),
        "facts": [{"title": f["title"], "rows": f["rows"], "scope": f["scope"]} for f in result["facts"] if f["has_data"]],
        "facts_without_data": [f["title"] for f in result["facts"] if not f["has_data"]],
        "facts_note": result["facts_note"],
    }


PERSONA = ("You are a Formula 1 race analyst who explains a statistical model's podium estimate to a fan who "
           "does not know machine learning. You are careful, plain-spoken and never overstate what the model knows.")

TASK = """Explain the estimate in a short paragraph or two, using ONLY the context above.
- State the podium probability and whether it is above or below the model's decision threshold.
- Say which features pushed the probability UP and which pushed it DOWN, and by roughly how many percentage points (use the numbers given, rounded sensibly).
- Describe features in everyday Formula 1 words (starting position, qualifying pace, recent form), not as variable names.
- A feature's contribution only shows what the model relies on for this estimate. NEVER say a feature caused, made or led to a podium or a miss.
- Mention a knowledge-graph fact only if it is listed, quote its numbers exactly, and say what period it covers. If no facts are listed, do not invent any.
- If the actual result is given, mention it once, plainly. Do not invent any feature, value, name or number that is not in the context.
- Say that this is a statistical estimate, not a prediction of what will happen."""


def build_explanation_prompt(ctx: dict, examples: str = "") -> str:
    """Persona / Context / Task, as the brief asks. `examples` lets the LLM layer add few-shot answers."""
    import json
    context = json.dumps(ctx, indent=1, ensure_ascii=False, default=str)
    return (f"PERSONA\n{PERSONA}\n\nCONTEXT\n{context}\n\n"
            + (f"EXAMPLES\n{examples}\n\n" if examples else "") + f"TASK\n{TASK}")


def _points(x: float) -> str:
    return f"{abs(x):.1f} percentage point{'s' if round(abs(x), 1) != 1 else ''}"


def fallback_explanation(ctx: dict) -> str:
    """A plain, deterministic reading of the same context. Used when the language model call fails, so the user
    still sees the facts. Careful wording: contributions describe what the model relies on, never a cause."""
    who = ctx["driver"] or "The driver"
    where = f" at the {ctx['race']}" if ctx["race"] else ""
    side = "above" if ctx["probability_percent"] >= ctx["threshold_percent"] else "below"
    parts = [f"The model puts {who}'s podium chance{where} at {ctx['probability_percent']:.1f} %, which is {side} its "
             f"{ctx['threshold_percent']:.1f} % cut-off, so it calls this '{ctx['predicted']}'. "
             f"For comparison, the average estimate on its reference sample is {ctx['average_percent']:.1f} %."]
    if ctx["pushed_up"]:
        parts.append("The estimate went up mainly on: " + "; ".join(
            f"{x['label']} ({x['value']}), about {_points(x['points'])} higher" for x in ctx["pushed_up"]) + ".")
    if ctx["pushed_down"]:
        parts.append("The estimate went down on: " + "; ".join(
            f"{x['label']} ({x['value']}), about {_points(x['points'])} lower" for x in ctx["pushed_down"]) + ".")
    parts.append("These contributions show what the model relies on for this estimate; they do not show what "
                 "decides a podium. It is a statistical estimate, not a forecast.")
    for f in ctx["facts"]:
        if f["rows"]:
            parts.append(f"{f['title']}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in f["rows"][0].items())
                         + f". ({f['scope'].strip()})")
    if ctx["actual_position"] is not None:
        parts.append(f"In the actual race the driver finished P{ctx['actual_position']}"
                     + (" (a podium)." if ctx["actual_podium"] else " (no podium)."))
    return " ".join(parts)


# ---- helpers for the evaluation of explanations (used by the LLM-layer metrics) -----------------------
_CAUSAL = re.compile(r"\b(because|caused?|causing|due to|led to|leads? to|thanks to|explains why|"
                     r"result(?:ed|s)? in (?:a |an |the )?(?:podium|win|top|better|higher|lower|his|her)|"
                     r"reason (?:he|she|they) (?:finish|won|got)|made (?:him|her|them) (?:finish|win|get))\b", re.I)


def flag_causal_language(text: str) -> list[str]:
    """Phrases that present a feature as a cause. The brief forbids them; the qualitative sheet counts them."""
    return [m.group(0) for m in _CAUSAL.finditer(text)]


def mentioned_features(text: str) -> set[str]:
    """Which model features an explanation names (by the fan-friendly names and aliases used in the prompt)."""
    low, found = text.lower(), set()
    for name, spec in FEATURE_SPEC.items():
        if any(a in low for a in (spec.friendly.lower(),) + tuple(a.lower() for a in spec.aliases)):
            found.add(name)
    return found


def explanation_fidelity(text: str, ctx: dict, k: int = TOP_K) -> dict:
    """Do the features the text names match the strongest local contributions? (brief, section 6)"""
    top = {x["feature"] for x in ctx["pushed_up"] + ctx["pushed_down"]}
    named = mentioned_features(text)
    hit = top & named
    return {"top_features": sorted(top), "named_features": sorted(named), "top_named": sorted(hit),
            "recall": len(hit) / len(top) if top else 1.0}