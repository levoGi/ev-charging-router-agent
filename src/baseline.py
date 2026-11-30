from src.tools import _load_json, haversine_km

def run_baseline(lat: float, lon: float, connector_type: str, max_radius_km: float = 15.0) -> dict | None:
    """Baseline: Returns only the nearest station with an operational, compatible socket."""
    stations = _load_json("stations.json")
    sockets = _load_json("sockets.json")
    valid_options = []

    for st in stations:
        dist = haversine_km(lat, lon, st["lat"], st["lon"])
        if dist > max_radius_km:
            continue
        for sk in sockets:
            if (
                sk["station_id"] == st["station_id"]
                and sk["connector_type"].lower() == connector_type.lower()
                and sk["status"] == "operational"
            ):
                valid_options.append({
                    "station_id": st["station_id"],
                    "station_name": st["name"],
                    "operator": st["operator"],
                    "distance_km": dist,
                    "socket_id": sk["socket_id"],
                    "power_kw": sk["power_kw"],
                    "unit_price_tl": sk["unit_price_tl"]
                })

    if not valid_options:
        return None
    valid_options.sort(key=lambda x: x["distance_km"])
    return valid_options[0]