"""Template-selection tests (no database needed):  python -m evaluation.test_selection

1. Self-consistency: every template's example question + example entities selects that template.
2. Paraphrases: differently worded questions (not used to write the keywords) pick the right template.
3. Missing entities raise MissingParameter (the UI must ask), and intents without templates raise NoTemplate.
"""
from src.retrieval import MissingParameter, NoTemplate, select_template
from src.templates import TEMPLATES

PARAPHRASES = [
    # (intent, message, entities, expected template)
    ("driver_performance", "How many races has Hamilton won in his career?", {"driver_id": 1}, "driver_career_summary"),
    ("driver_performance", "What was Verstappen's points total in 2023?", {"driver_id": 830, "year": 2023}, "driver_season_summary"),
    ("driver_performance", "Tell me Alonso's average finishing position at Monaco", {"driver_id": 4, "circuit_id": 6}, "driver_results_at_circuit"),
    ("driver_performance", "Which tracks suit Vettel best?", {"driver_id": 20}, "driver_best_circuits"),
    ("driver_performance", "How many wins did Schumacher take at Spa before 2000?", {"driver_id": 30, "circuit_id": 13, "before_year": 2000}, "driver_results_at_circuit"),
    ("constructor_performance", "What did Red Bull score in 2023?", {"constructor_id": 9, "year": 2023}, "constructor_season_summary"),
    ("constructor_performance", "How dependable were Ferrari's cars from 2010 to 2015?", {"constructor_id": 6, "year_from": 2010, "year_to": 2015}, "constructor_reliability"),
    ("constructor_performance", "Which year was Williams at its peak?", {"constructor_id": 3}, "constructor_best_seasons"),
    ("constructor_performance", "Who were Mercedes' highest scoring drivers since 2013?", {"constructor_id": 131, "after_year": 2012}, "constructor_top_drivers"),
    ("head_to_head", "Did Leclerc beat Sainz more often at Ferrari?", {"driver_id": 844, "driver_id_2": 832, "constructor_id": 6}, "teammate_head_to_head"),
    ("head_to_head", "Compare Verstappen and Perez in 2022", {"driver_id": 830, "driver_id_2": 815, "year": 2022}, "season_driver_comparison"),
    ("head_to_head", "Who is the better driver overall, Vettel or Alonso? Compare their careers", {"driver_id": 20, "driver_id_2": 4}, "career_comparison"),
    ("head_to_head", "How often did Vettel finish ahead of Hamilton?", {"driver_id": 20, "driver_id_2": 1}, "head_to_head_all_races"),
    ("head_to_head", "Who had more points in 2019, Hamilton or Bottas?", {"driver_id": 1, "driver_id_2": 822, "year": 2019}, "season_driver_comparison"),
    ("race_circuit_facts", "Who took victory at the 2021 Monaco Grand Prix?", {"year": 2021, "gp_name": "Monaco Grand Prix"}, "race_podium"),
    ("race_circuit_facts", "Which country is Spa in?", {"circuit_id": 13}, "circuit_location"),
    ("race_circuit_facts", "How many times has the Hungarian circuit hosted a race?", {"circuit_id": 11}, "circuit_race_history"),
    ("race_circuit_facts", "Who is the winningest driver at Silverstone?", {"circuit_id": 9}, "circuit_top_winners"),
    ("qualifying_grid", "Who climbed the most places in the 2022 Belgian Grand Prix?", {"year": 2022, "gp_name": "Belgian Grand Prix"}, "race_biggest_gainers"),
    ("qualifying_grid", "How many poles has Senna got?", {"driver_id": 102}, "driver_pole_positions"),
    ("qualifying_grid", "How often does the front row convert to a podium at Spa?", {"circuit_id": 13}, "circuit_front_row_conversion"),
    ("qualifying_grid", "How many times did Norris make it to Q3 in 2023?", {"driver_id": 846, "year": 2023}, "driver_q3_appearances"),
    ("pit_stops_strategy", "Who had the quickest stop at the 2022 Dutch Grand Prix?", {"year": 2022, "gp_name": "Dutch Grand Prix"}, "race_fastest_pit_stops"),
    ("pit_stops_strategy", "How many stops did drivers make at Monza in 2019?", {"year": 2019, "circuit_id": 14}, "race_pit_stop_summary"),
    ("pit_stops_strategy", "What is Verstappen's typical stop time in 2022?", {"driver_id": 830, "year": 2022}, "driver_pit_stop_average"),
    ("pit_stops_strategy", "Show the fastest pit stops of the 2021 season", {"year": 2021}, "season_fastest_pit_stops"),
    ("season_history", "Who finished top of the standings in 1988?", {"year": 1988}, "season_points_leaders"),
    ("season_history", "Who took part in the 2005 season?", {"year": 2005}, "season_drivers"),
    ("season_history", "Who moved to a different team between 2022 and 2023?", {"year_from": 2022, "year_to": 2023}, "team_changes_between_seasons"),
    ("season_history", "Which constructors did Ricciardo race for?", {"driver_id": 817}, "driver_team_history"),
    ("season_history", "How many drivers competed in 1950?", {"year": 1950}, "season_drivers"),
    ("retirements_status", "Why did Hamilton retire most often?", {"driver_id": 1}, "driver_retirement_reasons"),
    ("retirements_status", "How often did McLaren have a technical failure between 2010 and 2014?", {"constructor_id": 1, "year_from": 2010, "year_to": 2014}, "constructor_mechanical_rate"),
    ("retirements_status", "What most commonly ended races in 2018?", {"year": 2018}, "season_retirement_reasons"),
    ("retirements_status", "Who failed to finish the 2019 Austrian Grand Prix?", {"year": 2019, "gp_name": "Austrian Grand Prix"}, "race_retirements"),
    # follow-up style: the cache supplies the driver, the new message names only the season
    ("driver_performance", "And in 2020?", {"driver_id": 1, "year": 2020}, "driver_season_summary"),
    ("constructor_performance", "What about 2019?", {"constructor_id": 6, "year": 2019}, "constructor_season_summary"),
    ("pit_stops_strategy", "And the fastest stop of that race?", {"year": 2023, "gp_name": "Qatar Grand Prix"}, "race_fastest_pit_stops"),
    ("head_to_head", "What about Norris and Piastri?", {"driver_id": 846, "driver_id_2": 857}, "head_to_head_all_races"),
]

MISSING = [
    # (intent, message, entities, expected missing parameter(s) in the error)
    ("driver_performance", "How many podiums did he get in 2022?", {"year": 2022}, ["driver_id"]),
    ("head_to_head", "Who finished ahead more often, Norris or Ricciardo?", {"driver_id": 846}, ["driver_id_2"]),
    ("race_circuit_facts", "Who won in 2019?", {"year": 2019}, ["gp_name or circuit_id"]),
    ("season_history", "Which drivers changed teams since 2020?", {"year_from": 2020}, ["year_to"]),
    ("qualifying_grid", "How many poles did he get?", {}, ["driver_id"]),
]


def main():
    bad = 0
    for name, t in TEMPLATES.items():
        got = select_template(t.intent, t.example_question, t.example_params)
        if got != name:
            bad += 1
            print(f"FAIL self  {name}: picked {got}")
    print(f"self-consistency: {len(TEMPLATES) - bad}/{len(TEMPLATES)}")
    wrong = 0
    for intent, msg, ents, want in PARAPHRASES:
        got = select_template(intent, msg, ents)
        if got != want:
            wrong += 1
            print(f"FAIL para  {msg!r}: picked {got}, wanted {want}")
    print(f"paraphrases: {len(PARAPHRASES) - wrong}/{len(PARAPHRASES)}")
    miss_bad = 0
    for intent, msg, ents, want in MISSING:
        try:
            select_template(intent, msg, ents)
            miss_bad += 1
            print(f"FAIL missing  {msg!r}: no MissingParameter raised")
        except MissingParameter as e:
            if e.missing != want:
                miss_bad += 1
                print(f"FAIL missing  {msg!r}: asked for {e.missing}, wanted {want}")
    print(f"missing-entity cases: {len(MISSING) - miss_bad}/{len(MISSING)}")
    for intent in ("podium_prediction", "out_of_scope"):
        try:
            select_template(intent, "x", {})
            print(f"FAIL {intent} should have no template")
            bad += 1
        except NoTemplate:
            pass
    print("podium_prediction / out_of_scope have no retrieval template: OK")
    return bad + wrong + miss_bad


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)