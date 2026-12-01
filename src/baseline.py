"""Nearest-station baseline using the same dataset and Haversine distance method."""
from __future__ import annotations

from src.tools import MAX_RADIUS_KM, _load_json, connectors_match, haversine_km


def run_baseline(lat: float, lon: float, connector_type: str, max_radius_km: float = MAX_RADIUS_KM) -> dict | None:
    """Return the nearest station with an operational, compatible socket (no preferences)."""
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
                and connectors_match(sk["connector_type"], connector_type)
                and sk["status"] == "operational"
            ):
                valid_options.append({
                    "station_id": st["station_id"],
                    "station_name": st["name"],
                    "operator": st["operator"],
                    "distance_km": dist,
                    "distance_method": "Haversine straight-line distance",
                    "socket_id": sk["socket_id"],
                    "connector_type": sk["connector_type"],
                    "current_type": sk["current_type"],
                    "power_kw": sk["power_kw"],
                    "status": sk["status"],
                    "unit_price_tl": sk["unit_price_tl"],
                })

    if not valid_options:
        return None
    valid_options.sort(key=lambda x: (x["distance_km"], -x["power_kw"]))
    return valid_options[0]
