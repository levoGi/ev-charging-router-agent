# Single-Agent Architecture & Workflow

```mermaid
flowchart TD
    User([User Query]) --> Agent[Single-Agent Orchestrator<br/>State + Local Ollama LLM]
    Agent --> CheckLoc{Location & Connector<br/>Known?}
    
    CheckLoc -- No --> Clarify[Ask Clarifying Question<br/>Status: Additional info required]
    CheckLoc -- Yes --> Tools[Deterministic Python Tools]
    
    subgraph Deterministic Execution Layer
        Tools --> T1[resolve_location]
        Tools --> T2[get_user_profile]
        Tools --> T3[search_and_rank_stations<br/>Haversine + Hard Filter + Weighted Score]
        Tools --> T4[update_user_profile<br/>Requires user_confirmed=True]
    end
    
    T3 --> Found{Candidates >= 1?}
    Found -- No & Radius < 15km --> Expand[Expand Radius up to 15km Cap]
    Expand --> T3
    Found -- No & Radius == 15km --> NotFound[Status: No suitable station found]
    Found -- Yes --> Rank[Format Top >= 2 Alternatives<br/>+ Score Breakdown + Timestamp Disclaimer]
    
    Rank --> Final([Structured Final Response])