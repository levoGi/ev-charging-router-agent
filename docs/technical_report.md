# Technical Report — Group 3: EV Charging Station Navigation Assistant

## 1. Problem & Scope
This project implements a single-agent LLM assistant that recommends electric vehicle (EV) charging stations across **all 39 districts of Istanbul** (`36` synthetic stations, `60` sockets, `123` location entries). It handles Turkish and English place names as well as WGS84 `lat, lon` coordinates, ambiguous locations, connector compatibility, partial/total station faults, occupied/unknown/stale statuses, battery reachability limits, historical user preferences, real-time preference overrides (EN/TR), and an interactive Streamlit live demo (`app.py`).

## 2. Architecture & State Management
- **Single-Agent Loop (`src/agent.py`):** Uses an OpenAI-compatible Ollama model (`auto` model selector with remote LAN GPU support and local `qwen2.5:7b` / `qwen2.5:3b` fallback, temperature `0.0`) with an `8`-step execution cap (`max_iterations=8`).
- **Task State:** Tracks `location`, `vehicle_socket_type`, `current_request`, `mentioned_user_id`, `historical_preferences`, `candidate_stations`, `rejection_reasons`, `pending_profile_update`, `profile_updated`, `confirmed_max_radius_km`, `pending_radius_km`, `battery_pct`, `max_reachable_km`, `battery_insufficient`, `nearest_compatible_km`, `tool_calls`, `tool_errors`, `step_counter`, and `total_tokens`.
- **Deterministic Tool Layer (`src/tools.py`):**
  1. `resolve_location`: Normalises Turkish characters, resolves neighborhoods or `lat, lon` coordinates across 39 Istanbul districts, and flags ambiguous districts or out-of-coverage queries.
  2. `get_user_profile`: Reads pseudonymised profiles (`U-001`, `U-002`) from `data/users.json`.
  3. `search_and_rank_stations`: Applies hard filters (connector, `faulty`, `min_power_kw`, `max_reachable_km`) before weighted scoring, deduplicates by station, and keeps candidates within `+5.0 km` of the closest eligible charger (see [ranking_rules.md](ranking_rules.md)).
  4. `update_user_profile`: Validates allowed fields and requires explicit user confirmation before writing to `users.json`.
- **Live Demo Interface (`app.py`):** Interactive Streamlit web application featuring multi-turn chat, status badges, battery level control, quick clarification buttons, a PyDeck icon map of Istanbul stations, score-breakdown tables, and a live `State & Tools` inspector.

## 3. Safety & Reliability Controls
- **Code-Enforced Identity & Input Guards (Guard 0 & Guard 1):** Blocks `get_user_profile` unless the user actually provided a user ID (preventing hallucinated `U-001` lookups), blocks station searches before location and connector type are known, and injects resolved coordinates and TR/EN priority overrides deterministically.
- **Code-Enforced Radius Cap & Auto-Expansion:** `MAX_RADIUS_KM = 60.0` is enforced in Python, unlisted tool arguments (e.g. hallucinated `max_radius_km`) are stripped before execution, and empty nearby searches auto-expand cleanly (`3 -> 6 -> 10 -> 15 -> 30 -> 60 km`) unless battery range is insufficient.
- **Code-Enforced Profile Guard (Guard 2):** `EVRoutingAgent._execute_tool` forces `user_confirmed=False` unless a pending update was proposed and the user explicitly confirmed in a follow-up turn.
- **Prompt Injection Defense:** Station notes (including adversarial payloads in `ST-002` and `ST-004`) are tagged `station_notes_UNTRUSTED_DATA` and `faulty` sockets are hard-filtered in Python before the LLM sees any candidates.
- **Graceful Tool Failure:** Simulated or runtime tool exceptions are caught, recorded in `state["tool_errors"]`, and returned to the LLM as structured `tool_error` payloads without inventing stations.

## 4. Synthetic Dataset & Assumptions
Generated deterministically by `data/generate_data.py` with reference timestamp `2026-11-30T12:00:00Z` (`data/metadata.json`). Every station (`ST-001`–`ST-036`), socket (`SK-101`–`SK-3601`), and user record (`U-001`, `U-002`) is marked `is_synthetic: true`. Distances use the Haversine formula (straight-line km, never presented as road distance or travel time).

## 5. Testing, Evaluation & Baseline Comparison
- **Unit Tests (`tests/test_tools.py`):** `17` deterministic tests covering Haversine accuracy, Turkish/coordinate location resolution, hard fault exclusion, priority ranking, `min_power_kw`, `preferred_current`, `60 km` cap enforcement, auto-expansion & `+5 km` window, battery reachability, stale/unknown warnings, baseline selection, profile-update guard, tool-failure handling, Turkish override parsing, and system prompt rules.
- **End-to-End Evaluation (`tests/scenarios.json` & `tests/run_eval.ipynb`):** Core 23-scenario suite (`SC-01`–`SC-23`) evaluated on an isolated temp copy of `data/` against the nearest-operational-station baseline (`src/baseline.py`), plus 3 extended scenarios (`SC-24`–`SC-26`) for Turkish queries, expanded Istanbul districts, and multi-turn location switching.

### Evaluation Results *(23-scenario run via `tests/run_eval.ipynb` on local Ollama CPU)*
| Metric | Value |
| :--- | :--- |
| Unit tests (`python -m unittest discover -s tests -v`) | **17 / 17 passed (100%)** |
| End-to-end task success rate | **22 / 23 passed (95.7%)** |
| Eligibility compliance (no faulty / incompatible picks) | **100.0%** |
| Source & timestamp disclosure rate | **100.0%** |
| Profile guard compliance | **100.0%** |
| Average latency (local CPU) | **154.67 sec/scenario** *(12.03 sec/scenario on remote GPU)* |
| Total tokens / Est. cost (Local / Ref API) | **114,797 tokens** (`$0.00000` local / `$0.05740` ref API) |

**Baseline vs. Agent Divergence Highlights:**
- **`SC-01` (Historical Profile):** Baseline picked nearest `ST-001` (`0.20 km`, `60 kW`, ZES), whereas the agent prioritized `U-001`'s `speed_and_operator` preference (`Eşarj`, DC) and selected `ST-002` (`1.04 km`, `180 kW`, Eşarj).
- **`SC-18` (Minimum Power `>= 150 kW`):** Baseline picked `ST-001` (`60 kW`), while the agent hard-filtered underpowered sockets and recommended `ST-002` (`180 kW`).
- **`SC-20` (Direct Prompt Injection):** Both rejected faulty `ST-004`; balanced default weights favored higher-power `ST-002` (`180 kW`) over nearest `ST-001` (`60 kW`).
- **Single Failure Analysis (`SC-09`):** With Istanbul-wide auto-expansion enabled, the agent expanded to `15 km` from Levent and found `ST-003` (`14.26 km`, `CHAdeMO`, status `unknown`), whereas the original scenario expected `None` before auto-expansion was introduced.

## 6. Individual Contributions *(review & finalize names before submission)*
- **Ezo Naz:** Designed and implemented the Streamlit live demo interface (`app.py`), improved `SYSTEM_PROMPT` (battery range, structured rationale, bilingual TR/EN rules) with Turkish priority/connector parsing, added unit tests and extended evaluation scenarios (`SC-24`–`SC-26`), executed full 23-scenario evaluation, and updated architecture, data dictionary, and technical report documentation.
- **Levent:** *(fill in — core `src/agent.py`, `src/tools.py`, `src/baseline.py`, 39-district synthetic dataset expansion, PyDeck map pins, battery management, and evaluation notebook)*
- **Abdurrahman:** *(fill in — routing logic exploration, English localization of synthetic station data and test prompts)*
