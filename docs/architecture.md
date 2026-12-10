# System architecture

![Architecture](architecture.png)

`docs/make_architecture.py` redraws the picture (matplotlib only). The same pipeline as a Mermaid diagram, which GitHub
renders:

```mermaid
flowchart LR
    U[User: Streamlit chat view] --> P1[1. Preprocessing<br/>route, intent, entities, ambiguity]
    P1 --> C[2. Session cache<br/>follow-ups and clarifying questions]
    C --> R[3. Retrieval<br/>1 of 32 Cypher templates]
    R <-->|Cypher + parameters / rows| KG[(Neo4j knowledge graph<br/>Milestone 2, schema unchanged)]
    R --> L[4. LLM layer<br/>two Groq models, same rows,<br/>fallback + API connection error]
    L --> UI[5. Interface<br/>two labelled answers, retrieval trace,<br/>refusal without trace]
    P1 -- route = predict --> PV[Prediction view<br/>pre-filled or manual input]
    PV --> F[Pre-race features<br/>14 features, validated]
    F --> M[Saved Milestone 1 podium model<br/>probability, class, threshold]
    M --> X[SHAP + LIME local explanation]
    X -- pre-race facts --> KG
    X --> LE[LLM explanation<br/>no causal claims]
    LE --> UI
    UI -. every turn .-> LOG[(logs/turns.jsonl)]
```

| Stage | Owner | Main files |
|---|---|---|
| 1. Preprocessing | Part 1 | `src/preprocess.py`, `src/intents.py`, `src/entities.py` |
| 2. Session cache, interface, integration | Part 4 | `src/pipeline.py`, `src/session_manager.py`, `app.py`, `src/*_view.py` |
| 3. Retrieval, templates, prediction | Part 2 | `src/retrieval.py`, `src/templates.py`, `src/predictor.py` |
| 4. LLM layer | Part 3 | `src/llm.py`, `src/turn_log.py` |
