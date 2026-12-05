
import re


def extract_entities(question):

    entities = {}
    question = question.lower()

    driver_aliases = {
        "hamilton": "Hamilton",
        "norris": "Norris",
        "leclerc": "Leclerc",
        "verstappen": "Verstappen",
        "michael schumacher": "Michael Schumacher",
        "michael": "Michael Schumacher",
        "mick schumacher": "Mick Schumacher",
        "mick": "Mick Schumacher"
    }

    # Extract driver using alias matching
    for alias, driver in driver_aliases.items():

        if re.search(r"\b" + re.escape(alias) + r"\b", question):
            entities["driver"] = driver
            break

    # Extract circuit
    circuits = ["Silverstone", "Monza", "Miami"]

    for circuit in circuits:
        if circuit.lower() in question:
            entities["circuit"] = circuit

    # Extract year
    year = re.search(r"\b(19\d{2}|20\d{2})\b", question)

    if year:
        entities["year"] = int(year.group())

    return entities


def classify_intent(question):

    question = question.lower()

    if "pasta" in question or "weather" in question:
        return "out_of_scope"

    if "predict" in question:
        return "podium_prediction"

    if "win" in question or "victories" in question:
        return "driver_wins"

    if "points" in question:
        return "driver_points"

    return None


def detect_ambiguity(question):

    question = question.lower()

    if (
        "schumacher" in question
        and "michael" not in question
        and "mick" not in question
    ):
        return [
            "Michael Schumacher",
            "Mick Schumacher"
        ]

    return []


def generate_answer(
    question,
    intent,
    entities,
    context,
    model
):

    return {
        "model": model,
        "answer": (
            f"Mock response from {model}.\n\n"
            f"Retrieved facts: {context}"
        ),
        "latency": None,
        "input_tokens": None,
        "output_tokens": None
    }
def retrieve_context(intent, entities):

    driver = entities.get("driver")
    year = entities.get("year")
    circuit = entities.get("circuit")

    # Mock test dataset
    mock_data = {
        ("Hamilton", 2020): {
            "wins": 11,
            "points": 347
        }
    }

    record = mock_data.get((driver, year))

    parameters = {
        "driver": driver,
        "year": year
    }

    # Mock graph retrieval
    if intent == "driver_wins" and circuit:

        parameters["circuit"] = circuit

        cypher = """
        MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:IN_RACE]->(race:Race)
        MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
        WHERE d.name = $driver
          AND race.year = $year
          AND c.name = $circuit
          AND r.position = 1
        RETURN r, d, race, c
        LIMIT 20
        """

        nodes = []
        edges = []
        results = []

        # One predefined graph fixture
        if (
            driver == "Hamilton"
            and year == 2020
            and circuit == "Silverstone"
        ):

            nodes = [
                {
                    "id": 1,
                    "label": "Driver",
                    "name": "Hamilton"
                },
                {
                    "id": 2,
                    "label": "Result",
                    "name": "P1"
                },
                {
                    "id": 3,
                    "label": "Race",
                    "name": "British GP 2020"
                },
                {
                    "id": 4,
                    "label": "Circuit",
                    "name": "Silverstone"
                }
            ]

            edges = [
                {
                    "source": 2,
                    "target": 1,
                    "relationship": "BY_DRIVER"
                },
                {
                    "source": 2,
                    "target": 3,
                    "relationship": "IN_RACE"
                },
                {
                    "source": 3,
                    "target": 4,
                    "relationship": "AT_CIRCUIT"
                }
            ]

            results = [
                {
                    "driver": driver,
                    "race": "British GP",
                    "circuit": circuit,
                    "year": year,
                    "position": 1
                }
            ]

        return {
            "cypher": cypher.strip(),
            "parameters": parameters,
            "results": results,
            "nodes": nodes,
            "edges": edges,
            "is_mock": True
        }

    # Mock aggregated retrieval
    metric = {
        "driver_wins": "wins",
        "driver_points": "points"
    }.get(intent)

    results = []

    if record is not None and metric is not None:

        results = [
            {
                "driver": driver,
                "year": year,
                metric: record[metric]
            }
        ]

    if intent == "driver_wins":

        cypher = """
        MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:IN_RACE]->(race:Race)
        WHERE d.name = $driver
          AND race.year = $year
        RETURN count(
            CASE WHEN r.position = 1 THEN 1 END
        ) AS wins
        """

    else:

        cypher = """
        MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:IN_RACE]->(race:Race)
        WHERE d.name = $driver
          AND race.year = $year
        RETURN sum(r.points) AS points
        """

    return {
        "cypher": cypher.strip(),
        "parameters": parameters,
        "results": results,
        "nodes": [],
        "edges": [],
        "is_mock": True
    }
def predict_podium(driver, circuit, year):
    return {
        "driver": driver,
        "circuit": circuit,
        "year": year,
        "prediction": "Podium",
        "probability": 0.78,
        "is_mock": True
    }