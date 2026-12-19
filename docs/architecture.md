# Single-Agent Architecture & Workflow

```mermaid
flowchart TD
    UI["Streamlit Live Demo UI (app.py) - Chat, PyDeck Map, Battery %"] --> Agent["Single-Agent Orchestrator (src/agent.py) - State + Ollama LLM"]
    Agent --> CheckLoc{"Location & Connector Known?"}

    CheckLoc -- No --> Clarify["Ask Clarifying Question / Quick Choices (Status: Additional information required)"]
    CheckLoc -- Yes --> Guards["Code-Enforced Safety Guards (Guard 0/1/2 + TR/EN Overrides)"]

    subgraph Deterministic Execution Layer
        Guards --> T1["resolve_location (39 Istanbul districts + WGS84 coords)"]
        Guards --> T2["get_user_profile (Pseudonymous users.json)"]
        Guards --> T3["search_and_rank_stations (Haversine + Battery Range + Hard Filter + Weighted Score)"]
        Guards --> T4["update_user_profile (Requires explicit user_confirmed=True)"]
    end

    T3 --> Battery{"Battery Range Sufficient?"}
    Battery -- No --> Roadside["Battery Alert + Roadside Assistance (Status: No suitable station)"]
    Battery -- Yes --> Found{"Eligible Candidates >= 1?"}
    Found -- "No & Radius < 60 km" --> Expand["Auto-Expand Radius (3 -> 6 -> 10 -> 15 -> 30 -> 60 km)"]
    Expand --> T3
    Found -- "No & Exhausted" --> NotFound["Status: No suitable station under the specified conditions"]
    Found -- Yes --> Rank["Keep +5 km Window & Format Top >= 2 Alternatives + Score Breakdown + Timestamp Disclaimer"]

    Rank --> Final["Structured Final Response (TR/EN + Exact English Status Line)"]
```
