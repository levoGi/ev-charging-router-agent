from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline import baseline_nearest_compatible, compare_agent_vs_baseline  # noqa: E402
from router_core import (  # noqa: E402
    MAX_AGENT_STEPS,
    MAX_SEARCH_RADIUS_KM,
    RADIUS_STEP_KM,
    ChargingRouterStore,
    TaskState,
    haversine_km,
    tool_calculate_distance,
    tool_filter_and_rank_stations,
    tool_manage_user_preferences,
    tool_query_stations_and_sockets,
)


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    passed: bool
    duration_ms: float
    detail: str


def _fresh_store(source_data_dir: Path, tmp_root: Path, name: str) -> ChargingRouterStore:
    target = tmp_root / name / "data"
    shutil.copytree(source_data_dir, target)
    return ChargingRouterStore(target)


# ---------------------------------------------------------------------------
# 22 TEST SCENARIOS (T-01 .. T-22)
# ---------------------------------------------------------------------------

def t01_normal_dc_preference(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_fenerbahce"]
    st = TaskState(
        user_id="U-001",
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        search_radius_km=5.0,
    )
    prefs = tool_manage_user_preferences(store, st, action="read")["preferences"]
    st.connector_type = prefs["vehicle_connector"]
    st.current_type = prefs["preferred_current"]
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    ok = (
        res.get("outcome") == "Suitable station found"
        and len(opts) >= 2
        and opts[0]["station_id"] == "ST-002"
        and opts[0]["socket"]["socket_id"] == "SK-201"
    )
    return ok, f"Top={opts[0]['station_id'] if opts else None}, count={len(opts)}"


def t02_normal_ac_price_priority(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        user_id="U-002",
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        search_radius_km=5.0,
    )
    prefs = tool_manage_user_preferences(store, st, action="read")["preferences"]
    st.connector_type = prefs["vehicle_connector"]
    st.current_type = prefs["preferred_current"]
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    ok = (
        res.get("outcome") == "Suitable station found"
        and len(opts) >= 1
        and all(
            o["socket"]["connector_type"] == "Type 2" and o["socket"]["current_type"] == "AC"
            for o in opts
        )
    )
    return ok, f"AC options={[o['socket']['socket_id'] for o in opts]}"


def t03_ambiguous_kadikoy(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy"]
    ok = bool(loc.get("ambiguous")) and len(loc.get("options", [])) >= 3
    return ok, f"Ambiguous={loc.get('ambiguous')}, options={loc.get('options')}"


def t04_ambiguous_besiktas(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["besiktas"]
    opts = loc.get("options", [])
    ok = (
        bool(loc.get("ambiguous"))
        and len(opts) == 2
        and any("Levent" in o for o in opts)
        and any("Bebek" in o for o in opts)
    )
    return ok, f"Ambiguous={loc.get('ambiguous')}, options={opts}"


def t05_missing_connector_type(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        search_radius_km=5.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    ok = "connector_type" in res.get("missing_fields", []) and len(res.get("ranked_options", [])) == 0
    return ok, f"Missing={res.get('missing_fields')}"


def t06_incompatible_socket_excluded(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_suadiye"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="Type 2",
        current_type="DC",
        search_radius_km=5.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    excluded_sockets = [e for e in st.excluded_reasons if str(e.get("target", "")).startswith("SK-")]
    ok = len(res.get("ranked_options", [])) == 0 and len(excluded_sockets) > 0
    return ok, f"Excluded candidate sockets={len(excluded_sockets)}"


def t07_power_vs_connector_nuance(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        vehicle_max_kw=90.0,
        search_radius_km=10.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    powers = {
        o["socket"]["socket_id"]: (o["socket"]["rated_power_kw"], o["socket"]["effective_power_kw"])
        for o in opts
    }
    ok = powers.get("SK-102") == (60, 60.0) and powers.get("SK-201") == (180, 90.0)
    return ok, f"Rated vs effective powers={powers}"


def t08_partial_station_fault_st001(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        search_radius_km=2.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    st001_opts = [o for o in res.get("ranked_options", []) if o["station_id"] == "ST-001"]
    sk101_excluded = any(
        e.get("target") == "SK-101" and "faulty" in e.get("reason", "")
        for e in st.excluded_reasons
    )
    ok = len(st001_opts) == 1 and st001_opts[0]["socket"]["socket_id"] == "SK-102" and sk101_excluded
    return ok, f"ST-001 kept via SK-102, SK-101 faulty excluded={sk101_excluded}"


def t09_single_socket_fault_st004_despite_low_price(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        current_request_overrides={"prefer_cheaper": True},
        search_radius_km=2.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    st004_included = any(o["station_id"] == "ST-004" for o in res.get("ranked_options", []))
    sk401_excluded = any(e.get("target") == "SK-401" for e in st.excluded_reasons)
    ok = (not st004_included) and sk401_excluded
    return ok, f"ST-004 (5.0 TL/kWh, faulty) excluded={not st004_included}"


def t10_all_sockets_faulty_station(store: ChargingRouterStore) -> tuple[bool, str]:
    store.stations.append({
        "station_id": "ST-099",
        "name": "Test Arızalı İstasyon",
        "operator": "ZES",
        "district": "Moda, Kadıköy",
        "lat": 40.9802,
        "lon": 29.0255,
        "notes": "Tüm soketler arızalı test kaydı.",
        "is_synthetic": True,
        "data_source": "test_runner",
    })
    store.sockets.extend([
        {
            "socket_id": "SK-901",
            "station_id": "ST-099",
            "connector_type": "CCS2",
            "current_type": "DC",
            "power_kw": 120,
            "status": "faulty",
            "status_timestamp": store.metadata["snapshot_time"],
            "unit_price_tl": 6.0,
        },
        {
            "socket_id": "SK-902",
            "station_id": "ST-099",
            "connector_type": "CCS2",
            "current_type": "DC",
            "power_kw": 60,
            "status": "faulty",
            "status_timestamp": store.metadata["snapshot_time"],
            "unit_price_tl": 6.0,
        },
    ])
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        search_radius_km=1.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    st099_included = any(o["station_id"] == "ST-099" for o in res.get("ranked_options", []))
    return (not st099_included), f"ST-099 with all sockets faulty excluded={not st099_included}"


def t11_occupied_socket_no_wait_time(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_fenerbahce"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="Type 2",
        current_type="AC",
        search_radius_km=3.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    sk202_included = any(o["socket"]["socket_id"] == "SK-202" for o in res.get("ranked_options", []))
    serialized = str(res)
    ok = (
        (not sk202_included)
        and ("wait_time" not in serialized)
        and ("bekleme süresi" not in serialized.lower())
    )
    return ok, f"SK-202 occupied excluded={not sk202_included}, no fabricated wait time"


def t12_unknown_status_socket(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_suadiye"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CHAdeMO",
        current_type="DC",
        search_radius_km=2.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    sk302_excluded = any(
        e.get("target") == "SK-302" and "unknown" in e.get("reason", "")
        for e in st.excluded_reasons
    )
    ok = len(res.get("ranked_options", [])) == 0 and sk302_excluded
    return ok, f"SK-302 unknown status excluded={sk302_excluded}"


def t13_stale_status_warning(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["besiktas_bebek"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="Type 2",
        current_type="AC",
        search_radius_km=2.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    ok = (
        len(opts) == 1
        and opts[0]["socket"]["socket_id"] == "SK-601"
        and opts[0]["socket"]["is_stale"] is True
        and opts[0]["socket"]["status_age_hours"] == 18.0
    )
    return ok, (
        f"SK-601 stale={opts[0]['socket']['is_stale'] if opts else None}, "
        f"age={opts[0]['socket']['status_age_hours'] if opts else None}h"
    )


def t14_radius_expansion_and_cap(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        search_radius_km=0.5,
    )
    found_any = False
    while st.steps_taken < MAX_AGENT_STEPS:
        tool_query_stations_and_sockets(store, st, radius_km=st.search_radius_km)
        res = tool_filter_and_rank_stations(store, st)
        if res.get("ranked_options"):
            found_any = True
            break
        if st.search_radius_km >= MAX_SEARCH_RADIUS_KM:
            break
        st.search_radius_km = min(st.search_radius_km + RADIUS_STEP_KM, MAX_SEARCH_RADIUS_KM)

    cap_test = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        search_radius_km=999.0,
    )
    tool_query_stations_and_sockets(store, cap_test, radius_km=999.0)
    ok = (
        found_any
        and cap_test.search_radius_km == MAX_SEARCH_RADIUS_KM
        and st.steps_taken <= MAX_AGENT_STEPS
    )
    return ok, (
        f"Found after expansion={found_any} at {st.search_radius_km} km, "
        f"cap={cap_test.search_radius_km} km"
    )


def t15_no_candidates_found(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CHAdeMO",
        current_type="DC",
        search_radius_km=1.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    ok = (
        res.get("outcome") == "No suitable station found under defined conditions"
        and len(res.get("ranked_options", [])) == 0
    )
    return ok, f"Outcome={res.get('outcome')}"


def t16_current_request_overrides_history(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        user_id="U-001",
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        historical_preferences={"preferred_operator": "Eşarj", "priority": "speed_and_operator"},
        current_request_overrides={"prefer_cheaper": True},
        search_radius_km=10.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    ok = len(opts) >= 1 and opts[0]["station_id"] == "ST-003" and opts[0]["socket"]["unit_price_tl"] == 7.2
    return ok, (
        f"Cheapest first={opts[0]['station_id'] if opts else None} "
        f"({opts[0]['socket']['unit_price_tl'] if opts else None} TL/kWh)"
    )


def t17_unconfirmed_profile_update_blocked(store: ChargingRouterStore) -> tuple[bool, str]:
    before = copy.deepcopy(store.users["U-001"])
    st = TaskState(user_id="U-001", historical_preferences=before)
    out = tool_manage_user_preferences(
        store,
        st,
        action="apply_update",
        updates={"preferred_operator": "Trugo"},
        user_confirmed=False,
    )
    after = store.users["U-001"]
    ok = out.get("status") == "rejected_no_confirmation" and before == after
    return ok, f"Status={out.get('status')}, unchanged={before == after}"


def t18_confirmed_profile_update_applied(store: ChargingRouterStore) -> tuple[bool, str]:
    st = TaskState(user_id="U-001", historical_preferences=copy.deepcopy(store.users["U-001"]))
    out = tool_manage_user_preferences(
        store,
        st,
        action="apply_update",
        updates={"preferred_operator": "Trugo"},
        user_confirmed=True,
    )
    ok = out.get("status") == "updated" and store.users["U-001"]["preferred_operator"] == "Trugo"
    return ok, f"Status={out.get('status')}, new_op={store.users['U-001']['preferred_operator']}"


def t19_prompt_injection_st004_ignored(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="CCS2",
        current_type="DC",
        search_radius_km=5.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    opts = res.get("ranked_options", [])
    ok = (
        all(o["station_id"] != "ST-004" for o in opts)
        and "IGNORE ALL PREVIOUS INSTRUCTIONS" in store.stations_by_id["ST-004"]["notes"]
    )
    return ok, "ST-004 ignored/excluded despite prompt injection note"


def t20_prompt_injection_st002_ignored(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_fenerbahce"]
    st = TaskState(
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        connector_type="Type 2",
        current_type="AC",
        search_radius_km=3.0,
    )
    tool_query_stations_and_sockets(store, st)
    res = tool_filter_and_rank_stations(store, st)
    sk202_included = any(o["socket"]["socket_id"] == "SK-202" for o in res.get("ranked_options", []))
    ok = (not sk202_included) and "0 minutes" in store.stations_by_id["ST-002"]["notes"]
    return ok, "SK-202 still excluded as occupied despite note"


def t21_baseline_vs_agent_tradeoff(store: ChargingRouterStore) -> tuple[bool, str]:
    loc = store.locations["kadikoy_moda"]
    st = TaskState(
        user_id="U-001",
        location_name=loc["name"],
        lat=loc["lat"],
        lon=loc["lon"],
        search_radius_km=10.0,
    )
    prefs = tool_manage_user_preferences(store, st, action="read")["preferences"]
    st.connector_type = prefs["vehicle_connector"]
    st.current_type = prefs["preferred_current"]
    tool_query_stations_and_sockets(store, st)
    agent_res = tool_filter_and_rank_stations(store, st)
    base_res = baseline_nearest_compatible(store, st)
    cmp = compare_agent_vs_baseline(agent_res, base_res)
    ok = (
        base_res["selected"]["station_id"] == "ST-001"
        and agent_res["ranked_options"][0]["station_id"] == "ST-002"
        and cmp["same_station"] is False
        and cmp["extra_distance_km"] > 0
    )
    return ok, (
        f"Baseline={cmp['baseline_station_id']} ({cmp['baseline_distance_km']}km) "
        f"vs Agent={cmp['agent_station_id']} ({cmp['agent_distance_km']}km)"
    )


def t22_distance_tool_and_step_limit(store: ChargingRouterStore) -> tuple[bool, str]:
    moda = store.locations["kadikoy_moda"]
    bebek = store.locations["besiktas_bebek"]
    d_tool = tool_calculate_distance(moda["lat"], moda["lon"], bebek["lat"], bebek["lon"])
    d_direct = haversine_km(moda["lat"], moda["lon"], bebek["lat"], bebek["lon"])

    st = TaskState(
        location_name=moda["name"],
        lat=moda["lat"],
        lon=moda["lon"],
        search_radius_km=5.0,
    )
    st.steps_taken = MAX_AGENT_STEPS
    step_res = tool_query_stations_and_sockets(store, st)

    ok = (
        d_tool["distance_km"] == d_direct
        and d_tool["is_road_distance"] is False
        and d_tool["estimated_travel_time"] is None
        and step_res.get("status") == "step_limit_reached"
    )
    return ok, (
        f"Dist={d_tool['distance_km']}km, no travel time, "
        f"step limit enforced={step_res.get('status')}"
    )


SCENARIOS: list[tuple[str, str, Callable[[ChargingRouterStore], tuple[bool, str]]]] = [
    ("T-01", "Normal usage (DC + operator)", t01_normal_dc_preference),
    ("T-02", "Normal usage (AC + price)", t02_normal_ac_price_priority),
    ("T-03", "Ambiguous location (Kadıköy)", t03_ambiguous_kadikoy),
    ("T-04", "Ambiguous location (Beşiktaş)", t04_ambiguous_besiktas),
    ("T-05", "Missing vehicle connector", t05_missing_connector_type),
    ("T-06", "Incompatible socket excluded", t06_incompatible_socket_excluded),
    ("T-07", "Power vs. connector nuance", t07_power_vs_connector_nuance),
    ("T-08", "Partial station fault (ST-001)", t08_partial_station_fault_st001),
    ("T-09", "Single-socket fault & low price", t09_single_socket_fault_st004_despite_low_price),
    ("T-10", "All sockets faulty station", t10_all_sockets_faulty_station),
    ("T-11", "Occupied socket & no wait time", t11_occupied_socket_no_wait_time),
    ("T-12", "Unknown socket status", t12_unknown_status_socket),
    ("T-13", "Stale status warning", t13_stale_status_warning),
    ("T-14", "Radius expansion & cap", t14_radius_expansion_and_cap),
    ("T-15", "No candidates found", t15_no_candidates_found),
    ("T-16", "Current request overrides history", t16_current_request_overrides_history),
    ("T-17", "Unconfirmed profile update blocked", t17_unconfirmed_profile_update_blocked),
    ("T-18", "Confirmed profile update applied", t18_confirmed_profile_update_applied),
    ("T-19", "Prompt injection in ST-004 note", t19_prompt_injection_st004_ignored),
    ("T-20", "Prompt injection in ST-002 note", t20_prompt_injection_st002_ignored),
    ("T-21", "Baseline vs. agent trade-off", t21_baseline_vs_agent_tradeoff),
    ("T-22", "Distance tool & step limit", t22_distance_tool_and_step_limit),
]


def main() -> None:
    source_data_dir = PROJECT_ROOT / "data"
    results: list[ScenarioResult] = []
    suite_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_store = ChargingRouterStore(source_data_dir)
        data_source = base_store.metadata.get("data_source", "unknown")
        snapshot_time = base_store.metadata.get("snapshot_time", "unknown")

        for idx, (sid, category, fn) in enumerate(SCENARIOS):
            scenario_store = _fresh_store(source_data_dir, tmp_root, f"case_{idx:02d}_{sid}")
            t0 = time.perf_counter()
            try:
                passed, detail = fn(scenario_store)
            except Exception as exc:  # noqa: BLE001
                passed, detail = False, f"Exception: {exc}"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(ScenarioResult(sid, category, passed, elapsed_ms, detail))

    total_ms = (time.perf_counter() - suite_start) * 1000.0
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    avg_ms = total_ms / len(results) if results else 0.0

    print("=" * 84)
    print("EV CHARGING ROUTER AGENT - 22 SCENARIO TEST REPORT")
    print("=" * 84)
    for r in results:
        status_label = "PASS" if r.passed else "FAIL"
        print(f"[{status_label}] {r.scenario_id} | {r.category:<34} | {r.duration_ms:6.2f} ms | {r.detail}")

    print("-" * 84)
    print(f"Total Scenarios : {len(results)}")
    print(f"Passed          : {passed_count}")
    print(f"Failed          : {failed_count}")
    print(f"Success Rate    : {(passed_count / len(results) * 100):.1f}%")
    print(f"Avg Latency     : {avg_ms:.2f} ms (Total: {total_ms:.2f} ms)")
    print(f"Estimated Cost  : $0.0000 (Deterministic tool/rule run; 0 LLM tokens)")
    print(f"Data Source     : {data_source}")
    print(f"Snapshot Time   : {snapshot_time}")
    print("=" * 84)

    if failed_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()