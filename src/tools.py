"""Deterministic tools for the EV charging routing agent.

All distance, eligibility, scoring and profile-validation logic lives here so the
LLM never computes these itself. Every function returns plain JSON-serialisable dicts.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration (documented in docs/ranking_rules.md)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Resolved at call time, so tests/evaluation can point it to an isolated copy.
DATA_DIR: Path = Path(os.getenv("EV_DATA_DIR", PROJECT_ROOT / "data"))

DEFAULT_RADIUS_KM = 3.0
MAX_RADIUS_KM = 60.0  # hard cap covering all of Istanbul, not overridable by the LLM
RADIUS_STEPS_KM = (3.0, 6.0, 10.0, 15.0, 30.0, 60.0)
MIN_ALTERNATIVES = 2
STALE_AFTER_HOURS = 12.0

PRICE_FLOOR_TL = 5.0   # price score 100 at or below this TL/kWh
PRICE_CEIL_TL = 15.0   # price score 0 at or above this TL/kWh
POWER_CAP_KW = 180.0   # power score 100 at or above this kW

STATUS_MULTIPLIER = {"operational": 1.0, "occupied": 0.75, "unknown": 0.75}  # faulty = hard excluded

# Weights per priority profile. Each row sums to 1.0.
WEIGHTS = {
    "price":              {"distance": 0.20, "price": 0.60, "power": 0.05, "operator": 0.05, "current": 0.10},
    "speed":              {"distance": 0.20, "price": 0.10, "power": 0.50, "operator": 0.10, "current": 0.10},
    "distance":           {"distance": 0.65, "price": 0.10, "power": 0.10, "operator": 0.05, "current": 0.10},
    "speed_and_operator": {"distance": 0.15, "price": 0.10, "power": 0.35, "operator": 0.30, "current": 0.10},
    "balanced":           {"distance": 0.35, "price": 0.25, "power": 0.15, "operator": 0.15, "current": 0.10},
}

KNOWN_CONNECTORS = {"ccs2": "CCS2", "ccs": "CCS2", "type2": "Type 2", "chademo": "CHAdeMO", "type1": "Type 1", "j1772": "Type 1", "gbt": "GB/T"}

# Rough bounding box of the covered Istanbul area for coordinate input.
COVERAGE_BBOX = {"lat_min": 40.80, "lat_max": 41.45, "lon_min": 27.95, "lon_max": 29.95}

PROFILE_FIELD_RULES = {
    "vehicle_connector": set(KNOWN_CONNECTORS.values()),
    "preferred_current": {"AC", "DC", None},
    "preferred_operator": None,  # free text or null
    "priority": set(WEIGHTS),
}

DATA_DISCLAIMER = (
    "All station, socket and status data is SYNTHETIC and a static snapshot, not live. "
    "Availability cannot be guaranteed; distances are Haversine straight-line, not road distance or travel time."
)


class ToolUnavailableError(RuntimeError):
    """Raised when a (simulated) data service is unavailable."""


# ---------------------------------------------------------------------------
# Fault injection (used by tests / evaluation to simulate tool failures)
# ---------------------------------------------------------------------------
_FAULTS: dict[str, int] = {}


def inject_fault(tool_name: str, times: int = 1) -> None:
    """Make the next `times` calls of `tool_name` raise ToolUnavailableError."""
    _FAULTS[tool_name] = times


def clear_faults() -> None:
    _FAULTS.clear()


def _maybe_fail(tool_name: str) -> None:
    remaining = _FAULTS.get(tool_name, 0)
    if remaining > 0:
        _FAULTS[tool_name] = remaining - 1
        raise ToolUnavailableError(f"{tool_name}: simulated data service outage")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _data_path(filename: str) -> Path:
    return Path(DATA_DIR) / filename


def _load_json(filename: str):
    with open(_data_path(filename), "r", encoding="utf-8") as f:
        return json.load(f)


_TR_MAP = str.maketrans({"ı": "i", "İ": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
                         "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"})


def normalize_text(text: str) -> str:
    """Lowercase, fold Turkish/accents to ASCII, collapse punctuation to single spaces."""
    text = (text or "").translate(_TR_MAP).lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def canonical_connector(value: str | None) -> str | None:
    if not value:
        return None
    key = normalize_text(value).replace(" ", "")
    return KNOWN_CONNECTORS.get(key, value.strip())


def connectors_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return normalize_text(canonical_connector(a)).replace(" ", "") == normalize_text(canonical_connector(b)).replace(" ", "")


def _parse_ts(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def get_reference_time() -> datetime:
    """Reference 'now' for staleness: EV_REFERENCE_TIME env > dataset snapshot_time > wall clock."""
    env = os.getenv("EV_REFERENCE_TIME")
    if env:
        return _parse_ts(env)
    try:
        return _parse_ts(_load_json("metadata.json")["snapshot_time"])
    except (FileNotFoundError, KeyError, ValueError):
        return datetime.now(timezone.utc)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle straight-line distance in km (Earth radius 6371 km), rounded to 0.01 km."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# Tool: location resolution
# ---------------------------------------------------------------------------
_COORD_RE = re.compile(r"^\s*\(?\s*(-?\d{1,3}(?:\.\d+)?)\s*[,;\s]\s*(-?\d{1,3}(?:\.\d+)?)\s*\)?\s*$")
_LOCATION_STOPWORDS = {
    "istanbul", "turkey", "turkiye", "near", "at", "in", "im", "i", "am", "the",
    "mahallesi", "mah", "district", "area", "ccs2", "ccs", "type2", "type", "chademo",
}


def _in_coverage(lat: float, lon: float) -> bool:
    b = COVERAGE_BBOX
    return b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]


def resolve_location(query: str) -> dict:
    """Resolve a place name OR 'lat, lon' coordinates. Detects ambiguity and out-of-coverage input."""
    _maybe_fail("resolve_location")
    if not query or not str(query).strip():
        return {"status": "missing", "message": "No location provided. Ask the user for their neighbourhood or coordinates."}

    locations = _load_json("locations.json")
    named = {k: v for k, v in locations.items() if not v.get("ambiguous")}
    covered = [v["name"] for v in named.values()]

    m = _COORD_RE.match(str(query))
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return {"status": "invalid", "message": f"Coordinates ({lat}, {lon}) are not valid WGS84 values."}
        if not _in_coverage(lat, lon):
            return {"status": "out_of_coverage", "message": f"Coordinates ({lat}, {lon}) are outside the covered area.", "covered_areas": covered}
        nearest = min(named.values(), key=lambda v: haversine_km(lat, lon, v["lat"], v["lon"]))
        return {"status": "resolved", "location": {
            "name": f"Coordinates ({lat:.5f}, {lon:.5f})", "lat": lat, "lon": lon,
            "source": "user_coordinates", "nearest_known_area": nearest["name"]}}

    q_tokens = set(normalize_text(query).split()) - _LOCATION_STOPWORDS
    if not q_tokens:
        return {"status": "missing", "message": "No usable location in the query. Ask the user for their neighbourhood or coordinates."}

    matches = [v for v in named.values() if q_tokens <= set(normalize_text(v["name"]).split())]
    if len(matches) == 1:
        loc = dict(matches[0])
        loc["source"] = "predefined_location_list"
        return {"status": "resolved", "location": loc}
    if len(matches) > 1:
        return {"status": "ambiguous", "message": f"Location '{query}' is ambiguous. Ask the user which one they mean.",
                "options": [v["name"] for v in matches]}
    return {"status": "not_found", "message": f"Location '{query}' is not in the covered area.", "covered_areas": covered}


# ---------------------------------------------------------------------------
# Tool: station search, eligibility filtering and ranking
# ---------------------------------------------------------------------------
def _status_info(socket: dict, ref: datetime) -> dict:
    age_h = round((ref - _parse_ts(socket["status_timestamp"])).total_seconds() / 3600, 1)
    warnings = []
    if age_h > STALE_AFTER_HOURS:
        warnings.append(f"STALE: status last updated {age_h} hours before the data snapshot (> {STALE_AFTER_HOURS:g} h).")
    if socket["status"] == "unknown":
        warnings.append("UNKNOWN: operating status is unknown; the socket may not be usable.")
    if socket["status"] == "occupied":
        warnings.append("OCCUPIED at snapshot time; no waiting-time estimate is available.")
    return {"status_age_hours": age_h, "is_stale": age_h > STALE_AFTER_HOURS, "status_warnings": warnings}


def _next_radius(radius: float) -> float | None:
    for step in RADIUS_STEPS_KM:
        if step > radius + 1e-9:
            return step
    return None


def search_and_rank_stations(
    lat: float,
    lon: float,
    connector_type: str,
    radius_km: float = DEFAULT_RADIUS_KM,
    priority: str = "balanced",
    preferred_operator: str | None = None,
    preferred_current: str | None = None,
    min_power_kw: float | None = None,
    max_reachable_km: float | None = None,
) -> dict:
    """Retrieve stations within radius, hard-filter sockets (connector, fault, min power), then score.

    Mandatory eligibility checks run BEFORE scoring; preferences can never make a faulty or
    incompatible socket eligible.
    """
    _maybe_fail("search_and_rank_stations")
    notices = []
    try:
        lat, lon, radius_km = float(lat), float(lon), float(radius_km)
    except (TypeError, ValueError):
        return {"status": "error", "message": "lat, lon and radius_km must be numbers."}
    if not connector_type:
        return {"status": "error", "message": "connector_type is required. Ask the user for their vehicle connector."}
    if radius_km <= 0:
        radius_km = DEFAULT_RADIUS_KM
        notices.append(f"Invalid radius replaced with default {DEFAULT_RADIUS_KM} km.")
    if radius_km > MAX_RADIUS_KM:
        notices.append(f"Requested radius {radius_km} km exceeds the hard cap; searched {MAX_RADIUS_KM} km instead.")
        radius_km = MAX_RADIUS_KM
    if priority not in WEIGHTS:
        notices.append(f"Unknown priority '{priority}', used 'balanced'.")
        priority = "balanced"
    pref_current = (preferred_current or "").strip().upper() or None
    if pref_current not in ("AC", "DC"):
        pref_current = None
    min_power = float(min_power_kw) if min_power_kw not in (None, "") else None
    max_reach = float(max_reachable_km) if max_reachable_km not in (None, "") else None

    w = WEIGHTS[priority]
    ref = get_reference_time()
    stations = _load_json("stations.json")
    sockets = _load_json("sockets.json")

    eligible, excluded = [], []
    nearest_compatible_km: float | None = None
    closest_faulty: dict | None = None
    for st in stations:
        dist = haversine_km(lat, lon, st["lat"], st["lon"])
        st_sockets = [s for s in sockets if s["station_id"] == st["station_id"]]
        has_working_compat = False
        has_faulty_compat = False
        for sk in st_sockets:
            if connectors_match(sk["connector_type"], connector_type) and (min_power is None or sk["power_kw"] >= min_power):
                if sk["status"] != "faulty":
                    has_working_compat = True
                    if nearest_compatible_km is None or dist < nearest_compatible_km:
                        nearest_compatible_km = dist
                else:
                    has_faulty_compat = True
        if has_faulty_compat and not has_working_compat:
            if closest_faulty is None or dist < closest_faulty["distance_km"]:
                closest_faulty = {
                    "station_id": st["station_id"],
                    "station_name": st["name"],
                    "operator": st["operator"],
                    "distance_km": dist,
                }

        if dist > radius_km:
            continue
        if max_reach is not None and dist > max_reach:
            excluded.append({"station_id": st["station_id"], "socket_id": "-", "reason": f"Out of battery range ({dist} km > {max_reach:g} km reachable)"})
            continue
        for sk in (s for s in sockets if s["station_id"] == st["station_id"]):
            reason = None
            if not connectors_match(sk["connector_type"], connector_type):
                reason = f"Incompatible connector ({sk['connector_type']})"
            elif sk["status"] == "faulty":
                reason = "Socket faulty"
            elif min_power is not None and sk["power_kw"] < min_power:
                reason = f"Below minimum power ({sk['power_kw']} kW < {min_power:g} kW)"
            if reason:
                excluded.append({"station_id": st["station_id"], "socket_id": sk["socket_id"], "reason": reason})
                continue

            sub = {
                "distance": round(_clamp(100 * (1 - dist / radius_km)), 2),
                "price": round(_clamp(100 * (1 - (sk["unit_price_tl"] - PRICE_FLOOR_TL) / (PRICE_CEIL_TL - PRICE_FLOOR_TL))), 2),
                "power": round(_clamp(100 * sk["power_kw"] / POWER_CAP_KW), 2),
                "operator": 100.0 if preferred_operator and normalize_text(st["operator"]) == normalize_text(preferred_operator) else 0.0,
                "current": 100.0 if pref_current and sk["current_type"].upper() == pref_current else 0.0,
            }
            contrib = {k: round(w[k] * sub[k], 2) for k in w}
            mult = STATUS_MULTIPLIER.get(sk["status"], 0.75)
            total = round(mult * sum(w[k] * sub[k] for k in w), 2)

            si = _status_info(sk, ref)
            if st.get("spot_status") == "full" and st.get("total_spots"):
                si["status_warnings"].append(f"FULL: 0 of {st['total_spots']} spots available at snapshot time.")

            eligible.append({
                "station_id": st["station_id"],
                "station_name": st["name"],
                "operator": st["operator"],
                "district": st["district"],
                "total_spots": st.get("total_spots"),
                "occupied_spots": st.get("occupied_spots"),
                "available_spots": st.get("available_spots"),
                "spot_status": st.get("spot_status"),
                "distance_km": dist,
                "distance_method": "Haversine straight-line distance (not road distance or travel time)",
                "socket_id": sk["socket_id"],
                "connector_type": sk["connector_type"],
                "current_type": sk["current_type"],
                "power_kw": sk["power_kw"],
                "status": sk["status"],
                "status_timestamp": sk["status_timestamp"],
                **si,
                "unit_price_tl_per_kwh": sk["unit_price_tl"],
                "total_score": total,
                "score_breakdown": {
                    "priority_profile": priority,
                    "weights": w,
                    "sub_scores_0_100": sub,
                    "weighted_contributions": contrib,
                    "status_multiplier": mult,
                },
                "is_synthetic": sk.get("is_synthetic", True),
                "data_source": sk.get("data_source", "synthetic"),
                "station_notes_UNTRUSTED_DATA": st.get("notes", ""),
            })

    eligible.sort(key=lambda c: (-c["total_score"], c["distance_km"]))
    # One entry per station (its best socket), so "alternatives" are distinct stations.
    candidates, seen = [], {}
    for c in eligible:
        if c["station_id"] in seen:
            seen[c["station_id"]]["other_eligible_sockets"].append(c["socket_id"])
            continue
        c = dict(c, other_eligible_sockets=[])
        seen[c["station_id"]] = c
        candidates.append(c)
    for rank, c in enumerate(candidates, 1):
        c["rank"] = rank

    # Keep only stations within +5.0 km of the closest eligible charger (and never beyond battery range)
    if candidates:
        closest_km = min(c["distance_km"] for c in candidates)
        window_km = round(closest_km + 5.0, 2)
        if max_reach is not None:
            window_km = min(window_km, max_reach)
        kept = []
        for c in candidates:
            if c["distance_km"] <= window_km:
                kept.append(c)
            else:
                excluded.append({
                    "station_id": c["station_id"],
                    "socket_id": c["socket_id"],
                    "reason": f"Beyond +5 km of closest charger ({c['distance_km']} km > {window_km} km)",
                })
        candidates = kept
        for rank, c in enumerate(candidates, 1):
            c["rank"] = rank

    summary: dict[str, int] = {}
    for e in excluded:
        key = e["reason"].split(" (")[0]
        summary[key] = summary.get(key, 0) + 1

    battery_insufficient = (
        not candidates
        and max_reach is not None
        and (nearest_compatible_km is None or nearest_compatible_km > max_reach)
    )
    next_r = _next_radius(radius_km) if (len(candidates) < MIN_ALTERNATIVES and not battery_insufficient) else None
    if next_r is not None and max_reach is not None and max_reach < next_r and not candidates:
        next_r = max_reach if max_reach > radius_km else None
    if not candidates:
        if battery_insufficient:
            gap = f" (nearest compatible charger is {nearest_compatible_km} km away vs. {max_reach:g} km battery range)" if nearest_compatible_km is not None else ""
            hint = f"Battery range is too low to reach any compatible charger{gap}. Recommend calling roadside assistance."
        elif next_r:
            hint = f"No eligible candidates. Call again with radius_km={next_r}."
        else:
            hint = "No eligible candidates within the maximum radius. Report 'No suitable station under the specified conditions'."
    elif next_r:
        hint = f"Only {len(candidates)} candidate(s). Optionally call again with radius_km={next_r} to find more alternatives."
    else:
        hint = "Enough candidates found. Present the top alternatives."

    if closest_faulty is not None and nearest_compatible_km is not None and closest_faulty["distance_km"] >= nearest_compatible_km:
        closest_faulty = None

    return {
        "status": "ok" if candidates else "no_candidates",
        "search_radius_km": radius_km,
        "max_radius_km": MAX_RADIUS_KM,
        "max_reachable_km": max_reach,
        "nearest_compatible_km": nearest_compatible_km,
        "closest_faulty_station": closest_faulty,
        "battery_insufficient": battery_insufficient,
        "search_exhausted": radius_km >= MAX_RADIUS_KM or battery_insufficient,
        "suggested_next_radius_km": next_r,
        "next_step_hint": hint,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "excluded": excluded,
        "excluded_summary": summary,
        "notices": notices,
        "reference_time": ref.isoformat(),
        "disclaimer": DATA_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Tools: user profile
# ---------------------------------------------------------------------------
def get_user_profile(user_id: str) -> dict:
    """Read stored (historical) preferences for a pseudonymous user ID."""
    _maybe_fail("get_user_profile")
    users = _load_json("users.json")
    profile = users.get(str(user_id).strip().upper())
    if not profile:
        return {"status": "not_found", "message": f"User profile '{user_id}' not found. Ask the user for their vehicle connector."}
    return {"status": "found", **profile}


def validate_profile_updates(updates: dict) -> tuple[dict, list[str]]:
    """Return (clean_updates, errors). Only whitelisted fields with valid values are kept."""
    clean, errors = {}, []
    if not isinstance(updates, dict) or not updates:
        return {}, ["updates must be a non-empty object."]
    for key, value in updates.items():
        if key not in PROFILE_FIELD_RULES:
            errors.append(f"Field '{key}' cannot be updated.")
            continue
        if key == "vehicle_connector":
            value = canonical_connector(value)
        elif key == "preferred_current" and value is not None:
            value = str(value).upper()
        allowed = PROFILE_FIELD_RULES[key]
        if allowed is not None and value not in allowed:
            errors.append(f"Invalid value {value!r} for '{key}'. Allowed: {sorted(a for a in allowed if a)}")
            continue
        clean[key] = value
    return clean, errors


def update_user_profile(user_id: str, updates: dict, user_confirmed: bool = False) -> dict:
    """Persist profile changes. Without confirmation, returns a pending proposal instead of writing."""
    _maybe_fail("update_user_profile")
    clean, errors = validate_profile_updates(updates)
    if errors:
        return {"status": "invalid", "errors": errors}
    users = _load_json("users.json")
    uid = str(user_id).strip().upper()
    if uid not in users:
        return {"status": "not_found", "message": "User profile not found."}
    if not user_confirmed:
        return {"status": "pending_confirmation", "proposed_updates": clean,
                "message": "NOT saved. Ask the user to explicitly confirm (e.g. 'yes, save it') before saving."}
    users[uid].update(clean)
    with open(_data_path("users.json"), "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)
    return {"status": "updated", "profile": users[uid]}


def reserve_spot(station_id: str) -> dict:
    """Reserve one charging spot at a station (simulated: increments occupied_spots by 1)."""
    stations = _load_json("stations.json")
    target = next((s for s in stations if s["station_id"] == station_id), None)
    if not target:
        return {"status": "not_found", "message": f"Station '{station_id}' not found."}
    if target.get("spot_status") == "faulty":
        return {"status": "faulty", "message": f"Station '{station_id}' is faulty and cannot be reserved."}
    avail = int(target.get("available_spots", 0))
    if avail <= 0:
        return {"status": "full", "message": f"Station '{station_id}' is already FULL."}

    target["occupied_spots"] = int(target.get("occupied_spots", 0)) + 1
    target["available_spots"] = avail - 1
    target["spot_status"] = "full" if target["available_spots"] == 0 else "partial"
    with open(_data_path("stations.json"), "w", encoding="utf-8") as f:
        json.dump(stations, f, ensure_ascii=False, indent=2)
    return {"status": "reserved", "station": target}
