# Data Dictionary & Scope Assumptions

## 1. Data Source & Synthetic Disclosure
- **Origin:** 100% synthetic dataset generated deterministically via `data/generate_data.py`.
- **Geographic Scope:** Istanbul, Türkiye — specifically **Kadıköy** (Moda, Fenerbahçe, Suadiye) and **Beşiktaş** (Levent, Bebek).
- **Live Data Disclaimer:** No live OCPP/operator API connection is used. All socket availability states and timestamps represent static synthetic snapshots for evaluation purposes.

## 2. Entity Schemas

### `stations.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `station_id` | `string` | Unique identifier (`ST-001` to `ST-006`). |
| `name` | `string` | Human-readable station title. |
| `operator` | `string` | Charging network operator (ZES, Eşarj, Trugo, Sharz.net, Voltrun). |
| `district` | `string` | Neighborhood and district label. |
| `lat` / `lon` | `float` | WGS84 latitude and longitude coordinates. |
| `notes` | `string` | Operational notes (includes adversarial prompt injection test payload in `ST-004`). |

### `sockets.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `socket_id` | `string` | Unique socket identifier (`SK-101` to `SK-601`). |
| `station_id` | `string` | Foreign key linking to `stations.json`. |
| `connector_type` | `string` | Physical plug standard (`CCS2`, `Type 2`, `CHAdeMO`). |
| `current_type` | `string` | `AC` or `DC`. |
| `power_kw` | `integer` | Maximum rated output in kilowatts (kW). |
| `status` | `string` | `operational`, `faulty`, `occupied`, or `unknown`. |
| `status_timestamp` | `ISO-8601` | Timestamp of last status update. |
| `unit_price_tl` | `float` | Tariff rate in **Turkish Lira per kWh (TL/kWh)**. |

### `users.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `user_id` | `string` | Pseudonymized identifier (`U-001`, `U-002`). |
| `vehicle_connector` | `string` | Compatible connector for the user's EV. |
| `preferred_current` | `string` | Preferred charging current (`AC` or `DC`). |
| `preferred_operator` | `string/null` | Favorite network operator, if any. |
| `priority` | `string` | Default scoring weight profile (`speed_and_operator`, `price`, `distance`, `speed`, `balanced`). |

## 3. Scoring & Distance Assumptions
- **Distance Metric:** Calculated via the **Haversine formula** (straight-line distance in km). Never presented as road distance or travel duration.
- **Search Radius:** Defaults to `3.0 km`, expands incrementally up to a hard cap of `15.0 km`.
- **Scoring Formula:**
  $$\text{Total Score} = M_{\text{status}} \times (w_{\text{dist}} S_{\text{dist}} + w_{\text{price}} S_{\text{price}} + w_{\text{power}} S_{\text{power}} + w_{\text{op}} S_{\text{op}})$$
  where $M_{\text{status}} = 1.0$ for `operational` sockets and $0.75$ for `occupied`/`unknown` sockets (`faulty` sockets are hard-filtered out prior to scoring).