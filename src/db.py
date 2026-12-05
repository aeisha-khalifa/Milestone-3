"""Neo4j access for the whole app. Credentials come from .env (never hard-code them)."""
import os
from decimal import Decimal

from dotenv import load_dotenv
from neo4j import GraphDatabase, RoutingControl
from neo4j.time import Date, DateTime, Time

load_dotenv()

_driver = None


def get_driver():
    """Create the driver once and reuse it (creating one per query is slow)."""
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )
    return _driver


def _plain(value):
    """Turn Neo4j date objects into text so rows are JSON / LLM friendly."""
    if isinstance(value, (Date, DateTime, Time)):
        return value.iso_format()
    if isinstance(value, Decimal):          # never returned by Neo4j; harmless safeguard
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def run_query(cypher: str, params: dict) -> list[dict]:
    """Run a READ query with parameters and return rows as plain dicts.

    `params` are Cypher parameters ($name). User text must NEVER be concatenated into
    `cypher` itself: that is a hard rule of the assignment.
    """
    records, _summary, _keys = get_driver().execute_query(
        cypher, parameters_=params, routing_=RoutingControl.READ
    )
    return [{k: _plain(v) for k, v in r.data().items()} for r in records]