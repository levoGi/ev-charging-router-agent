# Technical Report — Group 3: EV Charging Station Navigation Assistant

## 1. Problem & Scope
This project implements a single-agent LLM assistant that recommends electric vehicle (EV) charging stations in Istanbul (**Kadıköy**: Moda, Fenerbahçe, Suadiye; **Beşiktaş**: Levent, Bebek). It handles place names and WGS84 coordinates, ambiguous locations, connector compatibility, partial/total station faults, occupied/unknown/stale statuses, historical preferences, and real-time preference overrides.

## 2. Architecture & State Management
- **Single-Agent Loop (`src/agent.py`):** Uses a local OpenAI-compatible Ollama model (`qwen2.5:3b`, temperature `0.0`) with an `8`-step execution cap (`max_iterations=8`).
- **Task State:** Tracks `location`, `vehicle_socket_type`, `current_request`, `historical_preferences`, `candidate_stations`, `rejection_reasons`, `pending_profile_update`, `profile_updated`, `tool_calls`, `tool_errors`, `step_counter`, and `total_tokens`.
- **Deterministic Tool Layer (`src/tools.py`):**
  1. `resolve_location`: Normalises Turkish characters, resolves neighbourhoods or `lat, lon` coordinates, and flags ambiguous districts or out-of-coverage queries.
  2. `get_user_profile`: Reads pseudonymised profiles (`U-001`, `U-002`) from `data/users.json`.
  3. `search_and_rank_stations`: Applies hard filters before weighted scoring and deduplicates by station (see [ranking_rules.md](ranking_rules.md)).
  4. `update_user_profile`: Validates allowed fields and requires explicit confirmation.

## 3. Safety & Reliability Controls
- **Code-Enforced Radius Cap:** `MAX_RADIUS_KM = 15.0` is a module constant and unlisted tool arguments (e.g. hallucinated `max_radius_km`) are stripped before execution.
- **Code-Enforced Profile Guard:** `EVRoutingAgent._execute_tool` forces `user_confirmed=False` unless a pending update was proposed and the user explicitly confirmed in a follow-up turn.
- **Prompt Injection Defense:** Station notes (including adversarial payloads in `ST-002` and `ST-004`) are tagged `station_notes_UNTRUSTED_DATA` and `faulty` sockets are hard-filtered in Python before the LLM sees any candidates.
- **Graceful Tool Failure:** Simulated or runtime tool exceptions are caught, recorded in `state["tool_errors"]`, and returned to the LLM as structured `tool_error` payloads.

## 4. Synthetic Dataset & Assumptions
Generated deterministically by `data/generate_data.py` with reference timestamp `2026-11-30T12:00:00Z` (`data/metadata.json`). Every station, socket, and user record is marked `is_synthetic: true`. Distances use the Haversine formula (straight-line km, never presented as road distance or travel time).

## 5. Testing, Evaluation & Baseline Comparison
- **Unit Tests (`tests/test_tools.py`):** 13 deterministic tests covering Haversine accuracy, Turkish/coordinate location resolution, hard fault exclusion, priority ranking, `min_power_kw`, `preferred_current`, 15 km cap enforcement, stale/unknown warnings, baseline selection, profile-update guard, and tool-failure handling.
- **End-to-End Evaluation (`tests/scenarios.json` & `tests/run_eval.ipynb`):** 23 scenarios evaluated on an isolated temp copy of `data/` against the nearest-operational-station baseline (`src/baseline.py`).

### Evaluation Results *(fill in after running `tests/run_eval.ipynb` with Ollama)*
| Metric | Value |
| :--- | :--- |
| Unit tests (`python -m unittest discover -s tests -v`) | 13 / 13 passed |
| End-to-end task success rate | *(run `run_eval.ipynb`)* |
| Eligibility compliance | *(run `run_eval.ipynb`)* |
| Source & timestamp disclosure rate | *(run `run_eval.ipynb`)* |
| Average latency (sec/scenario) | *(run `run_eval.ipynb`)* |
| Total tokens / Est. cost (Local / Ref API) | *(run `run_eval.ipynb`)* |

## 6. Individual Contributions *(fill in before submission)*
- **Member 1:**
- **Member 2:**
- **Member 3:**
