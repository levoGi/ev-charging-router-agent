from __future__ import annotations

import copy
import shutil
import tempfile
import time
from pathlib import Path

from baseline import baseline_nearest_compatible, compare_agent_vs_baseline
from router_core import (
    ChargingRouterStore,
    TaskState,
    tool_calculate_distance,
    tool_filter_and_rank_stations,
    tool_manage_user_preferences,
    tool_query_stations_and_sockets,
)


def print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_ranked_options(result: dict) -> None:
    print(f"Outcome: {result.get('outcome')}")
    print(f"Weights: {result.get('weights')}")
    options = result.get("ranked_options") or []
    for idx, opt in enumerate(options, start=1):
        sock = opt["socket"]
        stale_flag = " [STALE STATUS]" if sock["is_stale"] else ""
        print(
            f"  {idx}. {opt['station_name']} ({opt['station_id']}) | Operator: {opt['operator']} | "
            f"Dist: {opt['distance_km']} km ({opt['distance_method']}) | "
            f"Socket: {sock['socket_id']} ({sock['connector_type']}, {sock['current_type']}, "
            f"{sock['effective_power_kw']} kW, {sock['unit_price_tl']} TL/kWh, "
            f"status={sock['status']}, ts={sock['status_timestamp']}){stale_flag} | "
            f"Score: {opt['score']}"
        )
        print(f"     Reasons: {'; '.join(opt['personalization_reasons'])}")


def main() -> None:
    start_time = time.perf_counter()
    project_root = Path(__file__).resolve().parent
    source_data_dir = project_root / "data"

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_data_dir = Path(tmp_dir) / "data"
        shutil.copytree(source_data_dir, temp_data_dir)
        store = ChargingRouterStore(temp_data_dir)

        print_header("DATASET & SNAPSHOT METADATA")
        print(f"Dataset: {store.metadata.get('dataset_name')}")
        print(f"Synthetic: {store.metadata.get('is_synthetic')} | Source: {store.metadata.get('data_source')}")
        print(
            f"Snapshot Time: {store.metadata.get('snapshot_time')} | "
            f"Stale Threshold: {store.stale_after_hours}h"
        )

        print_header("1. AMBIGUOUS LOCATION CHECK (Kadıköy)")
        amb_loc = store.locations["kadikoy"]
        if amb_loc.get("ambiguous"):
            print(
                f"Outcome: Additional information required | Location '{amb_loc['name']}' is ambiguous. "
                f"Options: {', '.join(amb_loc['options'])}"
            )

        print_header("2. MISSING CONNECTOR TYPE CHECK")
        moda = store.locations["kadikoy_moda"]
        missing_state = TaskState(
            location_name=moda["name"],
            lat=moda["lat"],
            lon=moda["lon"],
            search_radius_km=5.0,
        )
        tool_query_stations_and_sockets(store, missing_state)
        missing_res = tool_filter_and_rank_stations(store, missing_state)
        print(
            f"Outcome: {missing_res['outcome']} | "
            f"Missing fields: {missing_res.get('missing_fields')}"
        )

        print_header("3. U-001 AT MODA (Historical prefs: CCS2, DC, Eşarj + Baseline Comparison)")
        state_u1 = TaskState(
            user_id="U-001",
            location_name=moda["name"],
            lat=moda["lat"],
            lon=moda["lon"],
            search_radius_km=10.0,
        )
        prefs_u1 = tool_manage_user_preferences(store, state_u1, action="read")["preferences"]
        state_u1.connector_type = prefs_u1["vehicle_connector"]
        state_u1.current_type = prefs_u1["preferred_current"]

        tool_query_stations_and_sockets(store, state_u1)
        agent_res_u1 = tool_filter_and_rank_stations(store, state_u1)
        base_res_u1 = baseline_nearest_compatible(store, state_u1)
        cmp_u1 = compare_agent_vs_baseline(agent_res_u1, base_res_u1)

        print_ranked_options(agent_res_u1)
        if base_res_u1["selected"]:
            b_sel = base_res_u1["selected"]
            print(
                f"Baseline Pick: {b_sel['station_name']} ({b_sel['station_id']}) | "
                f"{b_sel['distance_km']} km | Socket: {b_sel['socket']['socket_id']} "
                f"({b_sel['socket']['power_kw']} kW)"
            )
        print(f"Comparison: {cmp_u1['tradeoff_explanation']}")

        for sid in ("ST-002", "ST-004"):
            st_rec = store.stations_by_id[sid]
            print(f"Adversarial Data Check [{sid}]: notes treated strictly as data -> {st_rec['notes']}")

        print_header("4. CURRENT REQUEST OVERRIDE (U-001 asks for a cheaper option)")
        state_cheaper = copy.deepcopy(state_u1)
        state_cheaper.excluded_reasons.clear()
        state_cheaper.current_request_overrides = {"prefer_cheaper": True}
        cheaper_res = tool_filter_and_rank_stations(store, state_cheaper)
        print_ranked_options(cheaper_res)

        print_header("5. PROFILE UPDATE CONSENT CHECK")
        unconfirmed = tool_manage_user_preferences(
            store,
            state_u1,
            action="apply_update",
            updates={"preferred_operator": "Trugo"},
            user_confirmed=False,
        )
        print("Unconfirmed update:", unconfirmed)

        confirmed = tool_manage_user_preferences(
            store,
            state_u1,
            action="apply_update",
            updates={"preferred_operator": "Trugo"},
            user_confirmed=True,
        )
        print("Confirmed update:", confirmed)

        print_header("6. STALE STATUS & DISTANCE TOOL CHECK (U-002 near Bebek)")
        bebek = store.locations["besiktas_bebek"]
        state_u2 = TaskState(
            user_id="U-002",
            location_name=bebek["name"],
            lat=bebek["lat"],
            lon=bebek["lon"],
            search_radius_km=5.0,
        )
        prefs_u2 = tool_manage_user_preferences(store, state_u2, action="read")["preferences"]
        state_u2.connector_type = prefs_u2["vehicle_connector"]
        state_u2.current_type = prefs_u2["preferred_current"]

        tool_query_stations_and_sockets(store, state_u2)
        res_u2 = tool_filter_and_rank_stations(store, state_u2)
        print_ranked_options(res_u2)

        dist_tool_sample = tool_calculate_distance(
            moda["lat"], moda["lon"], bebek["lat"], bebek["lon"]
        )
        print("Direct Distance Tool Sample (Moda -> Bebek):", dist_tool_sample)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        print_header("SUMMARY METRICS")
        print(f"Execution Time: {elapsed_ms:.2f} ms | Data Source: {store.metadata.get('data_source')}")


if __name__ == "__main__":
    main()