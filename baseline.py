from __future__ import annotations

from typing import Any

from router_core import ChargingRouterStore, TaskState, haversine_km


def baseline_nearest_compatible(
    store: ChargingRouterStore,
    state: TaskState,
    max_radius_km: float = 15.0,
) -> dict[str, Any]:
    """Selects the nearest station with at least one operational, compatible socket.

    Uses the same coordinates, snapshot_time, and Haversine distance as the agent,
    without applying personalization weights or preference ranking.
    """
    if state.lat is None or state.lon is None:
        return {
            "outcome": "Additional information required",
            "missing_fields": ["location"],
            "selected": None,
        }
    if not state.connector_type:
        return {
            "outcome": "Additional information required",
            "missing_fields": ["connector_type"],
            "selected": None,
        }

    preferred_current = (
        state.current_request_overrides.get("current_type")
        or state.current_type
        or state.historical_preferences.get("preferred_current")
    )

    sockets_by_station: dict[str, list[dict[str, Any]]] = {}
    for sock in store.sockets:
        sockets_by_station.setdefault(sock["station_id"], []).append(sock)

    eligible_stations: list[dict[str, Any]] = []

    for st in store.stations:
        dist_km = haversine_km(state.lat, state.lon, st["lat"], st["lon"])
        if dist_km > max_radius_km:
            continue

        matching_sockets = [
            sock
            for sock in sockets_by_station.get(st["station_id"], [])
            if sock["connector_type"].lower() == state.connector_type.lower()
            and (not preferred_current or sock["current_type"].upper() == preferred_current.upper())
            and sock["status"] == "operational"
        ]

        if matching_sockets:
            best_sock = max(matching_sockets, key=lambda s: s["power_kw"])
            is_stale, age_hours = store.is_stale(best_sock["status_timestamp"])
            eligible_stations.append({
                "station_id": st["station_id"],
                "station_name": st["name"],
                "operator": st["operator"],
                "distance_km": dist_km,
                "distance_method": "straight-line distance (Haversine, km)",
                "socket": best_sock,
                "is_stale": is_stale,
                "status_age_hours": age_hours,
            })

    if not eligible_stations:
        return {
            "outcome": "No suitable station found under defined conditions",
            "selected": None,
        }

    eligible_stations.sort(key=lambda x: x["distance_km"])
    return {
        "outcome": "Suitable station found",
        "policy": "nearest_operational_compatible_only",
        "selected": eligible_stations[0],
        "all_eligible_by_distance": eligible_stations,
    }


def compare_agent_vs_baseline(
    agent_result: dict[str, Any],
    baseline_result: dict[str, Any],
) -> dict[str, Any]:
    """Produces a structured comparison between the agent's top pick and the baseline pick."""
    agent_top = (agent_result.get("ranked_options") or [None])[0]
    base_top = baseline_result.get("selected")

    if not agent_top or not base_top:
        return {
            "same_station": agent_top is None and base_top is None,
            "agent_outcome": agent_result.get("outcome"),
            "baseline_outcome": baseline_result.get("outcome"),
            "tradeoff_explanation": "At least one method did not return a valid station.",
        }

    same_station = agent_top["station_id"] == base_top["station_id"]
    extra_distance_km = round(max(0.0, agent_top["distance_km"] - base_top["distance_km"]), 3)

    if same_station:
        tradeoff = (
            f"Both selected {agent_top['station_name']} ({agent_top['distance_km']} km); "
            f"proximity and preference criteria aligned."
        )
    else:
        reasons = ", ".join(agent_top.get("personalization_reasons", []))
        tradeoff = (
            f"Baseline picked closer {base_top['station_name']} ({base_top['distance_km']} km), "
            f"while agent picked {agent_top['station_name']} ({agent_top['distance_km']} km, "
            f"+{extra_distance_km} km farther) because it satisfied: {reasons}."
        )

    return {
        "same_station": same_station,
        "agent_station_id": agent_top["station_id"],
        "baseline_station_id": base_top["station_id"],
        "agent_distance_km": agent_top["distance_km"],
        "baseline_distance_km": base_top["distance_km"],
        "extra_distance_km": extra_distance_km,
        "tradeoff_explanation": tradeoff,
    }