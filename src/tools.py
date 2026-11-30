import json
import math

DATA_DIR = "data"

def _load_json(filename: str):
    with open(f"{DATA_DIR}/{filename}", "r", encoding="utf-8") as f:
        return json.load(f)

def resolve_location(query: str) -> dict:
    """Resolves a district/neighborhood name to coordinates or flags ambiguity."""
    locations = _load_json("locations.json")
    key = query.strip().lower().replace(" ", "_").replace(",", "")

    for loc_key, data in locations.items():
        if key == loc_key or query.strip().lower() in data.get("name", "").lower():
            if data.get("ambiguous"):
                return {
                    "status": "ambiguous",
                    "message": f"Location '{query}' is ambiguous. Ask the user to clarify.",
                    "options": data["options"]
                }
            return {"status": "resolved", "location": data}

    return {"status": "not_found", "message": f"Location '{query}' not found in defined coverage area."}

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates straight-line (bird's-eye) distance in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)

def search_and_rank_stations(
    lat: float,
    lon: float,
    connector_type: str,
    radius_km: float = 3.0,
    max_radius_km: float = 15.0,
    preferred_operator: str | None = None,
    preferred_current: str | None = None,
    priority: str = "balanced"
) -> dict:
    """Queries stations within radius, applies hard filters, and scores valid candidates."""
    if radius_km > max_radius_km:
        return {"status": "error", "message": f"Requested radius exceeds max cap of {max_radius_km} km."}

    stations = _load_json("stations.json")
    sockets = _load_json("sockets.json")

    weights_map = {
        "price": {"distance": 0.25, "price": 0.50, "power": 0.15, "operator": 0.10},
        "speed": {"distance": 0.25, "price": 0.10, "power": 0.55, "operator": 0.10},
        "distance": {"distance": 0.60, "price": 0.15, "power": 0.15, "operator": 0.10},
        "speed_and_operator": {"distance": 0.20, "price": 0.10, "power": 0.40, "operator": 0.30},
        "balanced": {"distance": 0.35, "price": 0.25, "power": 0.25, "operator": 0.15},
    }
    w = weights_map.get(priority, weights_map["balanced"])

    candidates = []
    rejected = []

    for st in stations:
        dist = haversine_km(lat, lon, st["lat"], st["lon"])
        if dist > radius_km:
            continue

        st_sockets = [sk for sk in sockets if sk["station_id"] == st["station_id"]]
        for sk in st_sockets:
            if sk["connector_type"].lower() != connector_type.lower():
                rejected.append({"station_id": st["station_id"], "socket_id": sk["socket_id"], "reason": "Incompatible connector"})
                continue
            if sk["status"] == "faulty":
                rejected.append({"station_id": st["station_id"], "socket_id": sk["socket_id"], "reason": "Socket faulty"})
                continue

            dist_score = max(0, 100 - (dist / max_radius_km) * 100)
            price_score = max(0, 100 - ((sk["unit_price_tl"] - 5.0) / 10.0) * 100)
            power_score = min(100, (sk["power_kw"] / 180.0) * 100)
            op_score = 100 if (preferred_operator and st["operator"].lower() == preferred_operator.lower()) else 0

            status_multiplier = 1.0 if sk["status"] == "operational" else 0.75

            total_score = round(
                status_multiplier * (
                    w["distance"] * dist_score +
                    w["price"] * price_score +
                    w["power"] * power_score +
                    w["operator"] * op_score
                ), 2
            )

            candidates.append({
                "station_id": st["station_id"],
                "station_name": st["name"],
                "operator": st["operator"],
                "district": st["district"],
                "distance_km": dist,
                "distance_method": "Haversine (straight-line distance)",
                "socket_id": sk["socket_id"],
                "connector_type": sk["connector_type"],
                "current_type": sk["current_type"],
                "power_kw": sk["power_kw"],
                "status": sk["status"],
                "status_timestamp": sk["status_timestamp"],
                "unit_price_tl": sk["unit_price_tl"],
                "total_score": total_score,
                "score_weights": w
            })

    candidates.sort(key=lambda x: x["total_score"], reverse=True)
    return {
        "search_radius_km": radius_km,
        "max_radius_km": max_radius_km,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "rejected_summary": rejected
    }

def get_user_profile(user_id: str) -> dict:
    """Reads stored preferences for a pseudonymized user profile."""
    users = _load_json("users.json")
    return users.get(user_id, {"status": "not_found", "message": "User profile not found."})

def update_user_profile(user_id: str, updates: dict, user_confirmed: bool = False) -> dict:
    """Updates user preferences ONLY when user_confirmed is explicitly True."""
    if not user_confirmed:
        return {
            "status": "blocked",
            "message": "Profile update rejected: Explicit user confirmation is required before saving preferences."
        }
    users = _load_json("users.json")
    if user_id not in users:
        return {"status": "not_found", "message": "User profile not found."}

    users[user_id].update(updates)
    with open(f"{DATA_DIR}/users.json", "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)
    return {"status": "updated", "profile": users[user_id]}