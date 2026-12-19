# Data Dictionary & Scope Assumptions

## 1. Data Source & Synthetic Disclosure
- **Origin:** 100% synthetic dataset generated deterministically via `data/generate_data.py` with fixed reference timestamp `2026-11-30T12:00:00+00:00` (`data/metadata.json`).
- **Geographic Scope:** All **39 districts of Istanbul, Türkiye** (`123` location entries in `data/locations.json`, including ambiguous district-level prompts and exact neighborhood coordinates).
- **Live Data Disclaimer:** No live OCPP/operator API connection is used. All socket availability states and timestamps represent static synthetic snapshots for evaluation purposes.

## 2. Entity Schemas

### `locations.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `name` | `string` | Human-readable neighborhood or district name (`123` total entries). |
| `neighborhood` / `district` | `string` | Neighborhood and Istanbul district labels (for resolved entries). |
| `lat` / `lon` | `float` | WGS84 latitude and longitude coordinates. |
| `ambiguous` / `options` | `boolean` / `list` | Flags district-level queries (e.g. `"Kadıköy"`, `"Beşiktaş"`, `"Bakırköy"`) that require clarification. |

### `stations.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `station_id` | `string` | Unique identifier (`ST-001` to `ST-036`, `36` total stations). |
| `name` | `string` | Human-readable station title. |
| `operator` | `string` | Charging network operator (`ZES`, `Eşarj`, `Trugo`, `Sharz.net`, `Voltrun`). |
| `district` | `string` | Neighborhood and district label. |
| `lat` / `lon` | `float` | WGS84 latitude and longitude coordinates. |
| `notes` | `string` | Operational notes (includes adversarial prompt injection test payloads in `ST-002` and `ST-004`, tagged `station_notes_UNTRUSTED_DATA` in tool outputs). |

### `sockets.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `socket_id` | `string` | Unique socket identifier (`SK-101` to `SK-3601`, `60` total sockets). |
| `station_id` | `string` | Foreign key linking to `stations.json`. |
| `connector_type` | `string` | Physical plug standard (`CCS2`, `Type 2`, `CHAdeMO`). |
| `current_type` | `string` | `AC` or `DC`. |
| `power_kw` | `integer` | Maximum rated output in kilowatts (kW). |
| `status` | `string` | `operational`, `faulty`, `occupied`, or `unknown`. |
| `status_timestamp` | `ISO-8601` | Timestamp of last status update relative to `snapshot_time`. |
| `unit_price_tl` | `float` | Tariff rate in **Turkish Lira per kWh (TL/kWh)**, VAT included, synthetic tariff. |

### `users.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `user_id` | `string` | Pseudonymized identifier (`U-001`, `U-002`). |
| `vehicle_connector` | `string` | Compatible connector for the user's EV. |
| `preferred_current` | `string` | Preferred charging current (`AC` or `DC`). |
| `preferred_operator` | `string/null` | Favorite network operator, if any. |
| `priority` | `string` | Default scoring weight profile (`speed_and_operator`, `price`, `distance`, `speed`, `balanced`). |

## 3. Scoring, Radius & Distance Assumptions
- **Distance Metric:** Calculated via the **Haversine formula** (straight-line distance in km). Never presented as road distance or travel duration.
- **Search Radius & Proximity Window:** Defaults to `3.0 km`, expands incrementally (`3.0 -> 6.0 -> 10.0 -> 15.0 -> 30.0 -> 60.0 km`) up to a hard cap of `60.0 km`, and keeps candidates within `+5.0 km` of the closest eligible charger.
- **Battery Reachability:** When battery percentage is provided (e.g. via the UI slider), estimated reachable range (`max_reachable_km`, assuming `300 km` at 100%) acts as an additional hard distance filter; if no compatible station is reachable, `battery_insufficient=True` triggers a roadside assistance alert.
- **Scoring Formula:**
  $$\text{Total Score} = M_{\text{status}} \times (w_{\text{dist}} S_{\text{dist}} + w_{\text{price}} S_{\text{price}} + w_{\text{power}} S_{\text{power}} + w_{\text{op}} S_{\text{op}} + w_{\text{cur}} S_{\text{cur}})$$
  where $M_{\text{status}} = 1.0$ for `operational` sockets and $0.75$ for `occupied`/`unknown` sockets (`faulty` sockets are hard-filtered out prior to scoring).
