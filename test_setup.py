import os, joblib
from dotenv import load_dotenv
from neo4j import GraphDatabase
from groq import Groq

load_dotenv()

# 1) Neo4j
driver = GraphDatabase.driver(os.getenv("NEO4J_URI"),
                              auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")))
with driver.session() as s:
    print("Neo4j nodes:", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])

# 2) Groq: also prints which models you can use
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
print("Groq models:", [m.id for m in client.models.list().data])

# 3) Podium model
model = joblib.load("models/podium_model.joblib")
print("Model loaded:", type(model).__name__)