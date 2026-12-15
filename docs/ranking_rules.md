# Eligibility Filtering & Ranking Rules

All filtering, distance calculation, and scoring are executed deterministically in [`src/tools.py`](../src/tools.py) (`search_and_rank_stations`). The LLM never computes scores or distances.

## 1. Search Radius & Expansion
- **Initial radius:** `3.0 km`
- **Incremental expansion:** `3.0 km -> 6.0 km -> 10.0 km -> 15.0 km -> 30.0 km -> 60.0 km` when fewer than 2 eligible stations are found nearby (covering all of Istanbul only when needed).
- **Hard cap:** `60.0 km` (`MAX_RADIUS_KM`), enforced in Python regardless of LLM arguments.

## 2. Mandatory Hard Filters (Applied Before Scoring)
A socket is **excluded** (and logged in `excluded`) if any of the following hold:
1. **Out of radius:** Haversine distance from user coordinates > `radius_km`.
2. **Incompatible connector:** Canonical connector type does not match user's vehicle connector (e.g. `CCS2`, `Type 2`, `CHAdeMO`).
3. **Faulty socket:** `status == "faulty"`. Other working sockets at the same station remain eligible.
4. **Minimum power:** `power_kw < min_power_kw` when the user specifies a minimum kW threshold.

> Historical preferences (operator, current type, priority) can **never** override a hard filter.

## 3. Sub-Score Normalisation (0–100)
- **Distance ($S_{\text{dist}}$):** $\max\bigl(0,\, 100 \times (1 - d / R)\bigr)$ where $d$ is Haversine straight-line distance (km) and $R$ is the active `radius_km`.
- **Price ($S_{\text{price}}$):** $\text{clamp}\bigl(100 \times (1 - (p - 5.0) / 10.0),\, 0,\, 100\bigr)$ where $p$ is `unit_price_tl` (5.00 TL/kWh = 100, 15.00 TL/kWh = 0).
- **Power ($S_{\text{power}}$):** $\min\bigl(100,\, 100 \times \text{power\_kw} / 180.0\bigr)$.
- **Operator ($S_{\text{op}}$):** `100.0` if `station.operator == preferred_operator`, else `0.0`.
- **Current type ($S_{\text{cur}}$):** `100.0` if `socket.current_type == preferred_current` (`AC`/`DC`), else `0.0`.

## 4. Priority Weight Table

| Priority profile | Distance | Price | Power | Operator | Current (AC/DC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `balanced` (default) | 0.35 | 0.25 | 0.15 | 0.15 | 0.10 |
| `price` | 0.20 | 0.60 | 0.05 | 0.05 | 0.10 |
| `speed` | 0.20 | 0.10 | 0.50 | 0.10 | 0.10 |
| `distance` | 0.65 | 0.10 | 0.10 | 0.05 | 0.10 |
| `speed_and_operator` | 0.15 | 0.10 | 0.35 | 0.30 | 0.10 |

## 5. Final Score & Station Deduplication
$$\text{Total Score} = M_{\text{status}} \times \sum_{i} w_i S_i$$
- **Status multiplier ($M_{\text{status}}$):** `1.0` for `operational`; `0.75` for `occupied` or `unknown`.
- **Stale / unknown disclosure:** Sockets older than `12` hours relative to `metadata.json -> snapshot_time`, or with `unknown` / `occupied` status, carry explicit `status_warnings` in the tool output.
- **Distinct stations:** Eligible sockets are sorted by `(-total_score, distance_km)` and deduplicated by `station_id` (keeping the highest-scoring socket per station) so "top 2 alternatives" always represent distinct stations.
