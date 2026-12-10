"""Member 1 checks: entity extraction + rule-based intent classification on known cases.

Run from the project root:   python -m evaluation.test_member1
(add  --embedding  to also check the embedding classifier's intent on the same questions)

These are development checks (the expected answers were worked out by hand from the graph).
They are NOT the labelled test set used for accuracy / confusion matrices.
"""
import sys

from src.entities import extract, hint_entities
from src.intents import RuleClassifier, get_classifier

# (message, expected entities (only the non-empty ones), expected ambiguity slot or None, expected intent)
# expected intent "follow_up" means status follow_up; "unsure" means status unsure.
CASES = [
    # --- drivers: surname, full name, nickname, accents, typos, possessives
    ("How many podiums did Leclerc get in 2022?", {"driver_id": 844, "year": 2022}, None, "driver_performance"),
    ("What are Lewis Hamilton's career wins?", {"driver_id": 1}, None, "driver_performance"),
    ("How many points did Checo score in 2023?", {"driver_id": 815, "year": 2023}, None, "driver_performance"),
    ("Perez points in 2021", {"driver_id": 815, "year": 2021}, None, "driver_performance"),
    ("How many poles does Hamiltn have?", {"driver_id": 1}, None, "qualifying_grid"),
    ("Verstapen wins in 2023", {"driver_id": 830, "year": 2023}, None, "driver_performance"),
    # --- ambiguous names: ask, or narrow by season / dominance
    ("How many wins did Schumacher have?", {}, "driver_id", "driver_performance"),
    ("How many wins did Schumacher have in 2021?", {"driver_id": 854, "year": 2021}, None, "driver_performance"),
    ("Rosberg wins in 2016", {"driver_id": 3, "year": 2016}, None, "driver_performance"),
    ("Rosberg wins", {}, "driver_id", "driver_performance"),
    ("How many poles did Senna get?", {}, "driver_id", "qualifying_grid"),
    ("Damon Hill podiums", {"driver_id": 71}, None, "driver_performance"),
    # --- constructors and aliases
    ("How reliable was Williams between 2014 and 2021?", {"constructor_id": 3, "year_from": 2014, "year_to": 2021}, None, "constructor_performance"),
    ("redbull points in 2023", {"constructor_id": 9, "year": 2023}, None, "constructor_performance"),
    ("How did mercedes amg do in 2014?", {"constructor_id": 131, "year": 2014}, None, "constructor_performance"),
    ("What were Ferrari's best seasons?", {"constructor_id": 6}, None, "constructor_performance"),
    ("Haas points 2018", {"constructor_id": 210, "year": 2018}, None, "constructor_performance"),
    ("Lotus wins in 1978", {"constructor_id": 32, "year": 1978}, None, "constructor_performance"),
    # --- head to head (two drivers, order kept)
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", {"driver_id": 846, "driver_id_2": 817, "constructor_id": 1}, None, "head_to_head"),
    ("Hamilton vs Rosberg 2014-2016", {"driver_id": 1, "driver_id_2": 3, "year_from": 2014, "year_to": 2016}, None, "head_to_head"),
    ("Who has more career wins, Senna or Prost?", {"driver_id_2": 117}, "driver_id", "head_to_head"),
    ("Hunt vs Lauda 1976", {"driver_id": 231, "driver_id_2": 182, "year": 1976}, None, "head_to_head"),
    # --- races and circuits
    ("Who won the 2019 German Grand Prix?", {"gp_name": "German Grand Prix", "year": 2019}, None, "race_circuit_facts"),
    ("Who won the 2021 Abu Dhabi GP?", {"gp_name": "Abu Dhabi Grand Prix", "year": 2021}, None, "race_circuit_facts"),
    ("Where is Suzuka?", {"circuit_id": 22}, None, "race_circuit_facts"),
    ("How many Grands Prix have been held at Interlagos?", {"circuit_id": 18}, None, "race_circuit_facts"),
    ("Who has won the most races at Monaco?", {"circuit_id": 6}, None, "race_circuit_facts"),
    ("Germany 2019 winner", {"circuit_id": 10, "year": 2019}, None, "race_circuit_facts"),
    ("How many races were held in Italy?", {}, "circuit_id", "race_circuit_facts"),
    # --- qualifying, pit stops, season, retirements
    ("Which driver gained the most places at Monza in 2021?", {"circuit_id": 14, "year": 2021}, None, "qualifying_grid"),
    ("How many times did Alonso reach Q3 in 2018?", {"driver_id": 4, "year": 2018}, None, "qualifying_grid"),
    ("What was the fastest pit stop at the 2023 Qatar GP?", {"gp_name": "Qatar Grand Prix", "year": 2023}, None, "pit_stops_strategy"),
    ("What was Hamilton's average pit stop time in 2021?", {"driver_id": 1, "year": 2021}, None, "pit_stops_strategy"),
    ("Who scored the most points in 2021?", {"year": 2021}, None, "season_history"),
    ("Which drivers changed teams between 2020 and 2021?", {"year_from": 2020, "year_to": 2021}, None, "season_history"),
    ("Which teams did Alonso drive for?", {"driver_id": 4}, None, "season_history"),
    ("Why did Verstappen retire most often?", {}, "driver_id", "retirements_status"),   # Max or Jos: asks
    ("Why did Max Verstappen retire most often?", {"driver_id": 830}, None, "retirements_status"),
    ("Verstappen retirements since 2015", {"driver_id": 830, "year_from": 2015}, None, "retirements_status"),
    ("Who finished ahead more often, Norris or Sainz at McLaren?", {"driver_id": 846, "driver_id_2": 832, "constructor_id": 1}, None, "head_to_head"),
    ("How reliable was McLaren in 2018?", {"constructor_id": 1, "year": 2018}, None, "constructor_performance"),
    ("Who retired from the 2021 Monaco Grand Prix?", {"gp_name": "Monaco Grand Prix", "year": 2021}, None, "retirements_status"),
    # --- year phrasing
    ("Hamilton wins at Silverstone before 2020", {"driver_id": 1, "circuit_id": 9, "before_year": 2020}, None, "driver_performance"),
    ("Ferrari reliability after 2015", {"constructor_id": 6, "after_year": 2015}, None, "constructor_performance"),
    ("Alonso podiums since 2010", {"driver_id": 4, "year_from": 2010}, None, "driver_performance"),
    ("Ferrari reliability 2010–2015", {"constructor_id": 6, "year_from": 2010, "year_to": 2015}, None, "constructor_performance"),
    # --- prediction
    ("Predict Norris at the 2024 Miami Grand Prix", {"driver_id": 846, "gp_name": "Miami Grand Prix", "year": 2024}, None, "podium_prediction"),
    ("What are Leclerc's chances of a podium at Monaco?", {"driver_id": 844, "circuit_id": 6}, None, "podium_prediction"),
    # --- follow-ups (cache fills the rest)
    ("And in 2020?", {"year": 2020}, None, "follow_up"),
    ("What about Norris?", {"driver_id": 846}, None, "follow_up"),
    ("2021?", {"year": 2021}, None, "follow_up"),
    ("How many points did he score in 2019?", {"year": 2019}, None, "driver_performance"),
    # --- words that look like names but are not
    ("Which driver won the most titles?", {}, None, "season_history"),
    ("Is the track uphill at Spa?", {"circuit_id": 13}, None, None),   # intent not checked
    ("Who was the better driver, Vettel or Alonso?", {"driver_id": 20, "driver_id_2": 4}, None, "head_to_head"),
    # --- found by the team's QA run through the full pipeline (QA10, QA46, QA49)
    ("Vettel or Kimi Räikkönen at Ferrari", {"driver_id": 20, "driver_id_2": 8, "constructor_id": 6}, None, "head_to_head"),
    ("How many laps did Hamilton lead in 2020?", {"driver_id": 1, "year": 2020}, None, "out_of_scope"),
    ("Who led the most laps in 2021?", {"year": 2021}, None, "out_of_scope"),
    ("What were the standings after round 5 in 2021?", {"year": 2021}, None, "out_of_scope"),
    ("Driver standings after race 3 of 2022", {"year": 2022}, None, "out_of_scope"),
    ("Who led the championship in 2008?", {"year": 2008}, None, "season_history"),
    ("What about Norris and Piastri?", {"driver_id": 846, "driver_id_2": 857}, None, "follow_up"),
    # --- out of scope
    ("What's the weather in Cairo?", {}, None, "out_of_scope"),
    ("How much does Hamilton earn?", {"driver_id": 1}, None, "out_of_scope"),
    ("Tell me a joke", {}, None, "out_of_scope"),
    ("Who won the sprint in Brazil 2023?", {"circuit_id": 18, "year": 2023}, None, "out_of_scope"),
]


def _intent_ok(result, expected):
    if expected is None:
        return True
    if expected in ("follow_up", "unsure"):
        return result["status"] == expected
    return result["status"] == "ok" and result["label"] == expected


def main(check_embedding=False):
    rules = RuleClassifier()
    emb = get_classifier("embedding") if check_embedding else None
    passed = failed = emb_ok = 0
    for message, want, want_ambiguous, want_intent in CASES:
        r = extract(message)
        got = {k: v for k, v in r["entities"].items() if v is not None}
        got_amb = r["ambiguous"][0]["slot"] if r["ambiguous"] else None
        intent = rules.classify(message, hint_entities(r))
        problems = []
        if got != want:
            problems.append(f"entities {got} != expected {want}")
        if got_amb != want_ambiguous:
            problems.append(f"ambiguous slot {got_amb} != expected {want_ambiguous}")
        if not _intent_ok(intent, want_intent):
            problems.append(f"rules intent {intent['status']}/{intent['label']} != expected {want_intent}")
        line = ""
        if emb is not None and want_intent is not None:
            e = emb.classify(message, hint_entities(r))
            ok = _intent_ok(e, want_intent)
            emb_ok += ok
            line = f"   [embedding: {e['status']}/{e['label']}{'' if ok else '  <- differs'}]"
        if problems:
            failed += 1
            print(f"FAIL  {message}")
            for p in problems:
                print(f"        {p}")
        else:
            passed += 1
            print(f"PASS  {message}{line}")
        if problems and line:
            print("      " + line)
    print(f"\n{passed} passed, {failed} failed (entities + rule-based intent), {len(CASES)} cases")
    if emb is not None:
        n = sum(1 for c in CASES if c[3] is not None)
        print(f"embedding intent matched on {emb_ok}/{n} cases (informative; not a pass/fail check)")


if __name__ == "__main__":
    main(check_embedding="--embedding" in sys.argv)