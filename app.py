"""Interactive Streamlit Live Demo for the EV Charging Station Navigation Assistant.

Run from the project folder:
    streamlit run app.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pydeck as pdk
import streamlit as st

# Ensure `src` imports work regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import EVRoutingAgent  # noqa: E402
from src.tools import (  # noqa: E402
    DATA_DISCLAIMER,
    RADIUS_STEPS_KM,
    WEIGHTS,
    _load_json,
    reserve_spot,
    resolve_location,
    search_and_rank_stations,
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Charging Navigation Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .badge-ok {
        background-color: rgba(16, 185, 129, 0.16);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-warn {
        background-color: rgba(245, 158, 11, 0.16);
        color: #D97706;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .badge-err {
        background-color: rgba(239, 68, 68, 0.16);
        color: #DC2626;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .hero-subtitle {
        color: #6B7280;
        font-size: 0.95rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_status_badge(reply: str) -> tuple[str, str] | None:
    """Return (label, css_class) for the mandatory trailing status line."""
    if "Status: Suitable station found" in reply:
        return "Suitable station found", "badge-ok"
    if "Status: Additional information required" in reply:
        return "Additional information required", "badge-warn"
    if "Status: No suitable station under the specified conditions" in reply:
        return "No suitable station under the specified conditions", "badge-err"
    return None


def infer_active_connector(state: dict[str, Any]) -> str | None:
    """Determine the connector type from agent state, recent tool calls, or candidates."""
    if state.get("vehicle_socket_type"):
        return state["vehicle_socket_type"]
    for call in reversed(state.get("tool_calls", [])):
        if call.get("tool") == "search_and_rank_stations":
            conn = (call.get("args") or {}).get("connector_type")
            if conn:
                return conn
    candidates = state.get("candidate_stations") or []
    if candidates:
        return candidates[0].get("connector_type")
    return None


def init_session() -> None:
    """Initialise persistent agent and chat state in Streamlit session_state."""
    if "agent" not in st.session_state or not hasattr(st.session_state.agent, "set_battery_level"):
        st.session_state.agent = EVRoutingAgent()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "battery_pct" not in st.session_state:
        st.session_state.battery_pct = 80
    st.session_state.agent.set_battery_level(st.session_state.battery_pct)


def _clarification_choices(agent_obj: EVRoutingAgent) -> tuple[str, list[str]]:
    """Return (prompt_label, options) when the agent asks for additional information."""
    # -1. Full-station confirmation (keep full station vs redirect to next best)
    full_st = agent_obj.state.get("pending_full_station")
    if full_st is not None and not agent_obj.state.get("full_station_decided"):
        return f"{full_st['station_id']} is FULL — what would you like to do?", [
            f"Yes, keep {full_st['station_id']} (full)",
            "No, redirect to next best",
        ]

    # 0. Radius expansion confirmation (after 15 km or 30 km)
    pending_r = agent_obj.state.get("pending_radius_km")
    if pending_r is not None:
        return f"Expand search radius to {int(pending_r)} km?", [
            f"Yes, expand to {int(pending_r)} km",
            "No, stop here",
        ]

    # 1. Check if the latest resolve_location tool call returned ambiguous options.
    for m in reversed(agent_obj.messages):
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("name") == "resolve_location":
            try:
                payload = json.loads(m.get("content", "{}"))
                if payload.get("status") == "ambiguous" and payload.get("options"):
                    return "Choose a neighbourhood:", payload["options"]
            except Exception:
                pass
            break

    # 2. Missing / out-of-coverage location
    if agent_obj.state.get("location") is None:
        return "Choose a location:", [
            "Moda, Kadıköy",
            "Fenerbahçe, Kadıköy",
            "Levent, Beşiktaş",
            "Altunizade, Üsküdar",
            "Mecidiyeköy, Şişli",
            "Ataköy, Bakırköy",
        ]

    # 3. Missing vehicle connector
    return "Choose your vehicle connector:", ["CCS2", "Type 2", "CHAdeMO"]


def reset_conversation() -> None:
    st.session_state.agent = EVRoutingAgent()
    st.session_state.agent.set_battery_level(st.session_state.get("battery_pct", 80))
    st.session_state.chat_history = []


def send_user_message(prompt: str) -> None:
    """Execute one agent turn and append both messages to chat history."""
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    try:
        result = st.session_state.agent.run_turn(prompt)
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result["reply"],
                "meta": {
                    "latency_sec": result["latency_sec"],
                    "steps_taken": result["steps_taken"],
                    "total_tokens": result["total_tokens"],
                },
            }
        )
    except Exception as exc:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": (
                    f"**Connection / Runtime Error:** `{exc}`\n\n"
                    "Make sure Ollama is running (`ollama serve`) and the model is pulled "
                    f"(`ollama pull {st.session_state.agent.model}`), or configure a cloud endpoint in `.env`."
                ),
                "meta": {"latency_sec": 0.0, "steps_taken": 0, "total_tokens": 0},
            }
        )


ICON_DIR = PROJECT_ROOT / "assets" / "icons"


def _load_icon_data(filename: str) -> dict[str, Any]:
    """Load a PNG pin icon as a PyDeck icon_data dict with bottom-tip anchor."""
    raw = (ICON_DIR / filename).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    w = 104 if "user" in filename else 107
    h = 140
    return {
        "url": f"data:image/png;base64,{b64}",
        "width": w,
        "height": h,
        "anchorX": w // 2,
        "anchorY": h,
    }


def build_map_dataframe(state: dict[str, Any]) -> pd.DataFrame:
    """Build icon-coded map points for user location, ranked chargers, and other chargers."""
    stations = _load_json("stations.json")
    sockets = _load_json("sockets.json")
    sockets_by_station: dict[str, list[dict[str, Any]]] = {}
    for sk in sockets:
        sockets_by_station.setdefault(sk["station_id"], []).append(sk)
    candidate_ids = {c["station_id"]: c for c in (state.get("candidate_stations") or [])}
    green_icon = _load_icon_data("charger_green_pin.png")
    yellow_icon = _load_icon_data("charger_yellow_pin.png")
    grey_icon = _load_icon_data("charger_grey_pin.png")
    red_icon = _load_icon_data("charger_red_pin.png")
    user_icon = _load_icon_data("user_pin.png")
    rows: list[dict[str, Any]] = []

    for st_rec in stations:
        sid = st_rec["station_id"]
        st_sockets = sockets_by_station.get(sid, [])
        sock_str = ", ".join(
            f"{sk['connector_type']} {sk['power_kw']}kW ({sk['status']})" for sk in st_sockets
        ) or "No sockets"
        all_faulty = bool(st_sockets) and all(sk["status"] == "faulty" for sk in st_sockets)
        total_sp = st_rec.get("total_spots")
        avail_sp = st_rec.get("available_spots")
        sp_state = (st_rec.get("spot_status") or "").upper()
        spot_str = f"\nSpots: {avail_sp}/{total_sp} free ({sp_state})" if total_sp is not None else ""
        if sid in candidate_ids:
            rank = candidate_ids[sid]["rank"]
            icon_data = yellow_icon if st_rec.get("spot_status") in ("partial", "full") else green_icon
            size = 46 if rank == 1 else 38
            label = f"#{rank} {sid} · {st_rec['name']} ({st_rec['operator']})\nSockets: {sock_str}{spot_str}"
        elif all_faulty:
            icon_data = red_icon
            size = 34
            label = f"[FAULTY] {sid} · {st_rec['name']} ({st_rec['operator']})\nSockets: {sock_str}{spot_str}"
        else:
            icon_data = grey_icon
            size = 30
            label = f"{sid} · {st_rec['name']} ({st_rec['operator']})\nSockets: {sock_str}{spot_str}"
        rows.append(
            {
                "lat": st_rec["lat"],
                "lon": st_rec["lon"],
                "icon_data": icon_data,
                "size": size,
                "label": label,
            }
        )

    loc = state.get("location")
    if loc and loc.get("lat") is not None and loc.get("lon") is not None:
        rows.append(
            {
                "lat": loc["lat"],
                "lon": loc["lon"],
                "icon_data": user_icon,
                "size": 46,
                "label": f"User Location: {loc.get('name', 'Resolved')}",
            }
        )
    return pd.DataFrame(rows)


def render_station_map(map_df: pd.DataFrame, state: dict[str, Any]) -> None:
    """Render PyDeck IconLayer map with custom pin icons and hover tooltips."""
    loc = state.get("location") or {}
    center_lat = loc.get("lat", 41.025)
    center_lon = loc.get("lon", 29.02)
    zoom = 12.5 if loc.get("lat") is not None else 10.5

    icon_layer = pdk.Layer(
        "IconLayer",
        data=map_df,
        get_icon="icon_data",
        get_position="[lon, lat]",
        get_size="size",
        size_scale=1,
        pickable=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[icon_layer],
            initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=zoom),
            tooltip={"text": "{label}"},
        ),
        height=280,
    )


# ---------------------------------------------------------------------------
# App Rendering
# ---------------------------------------------------------------------------
init_session()
agent: EVRoutingAgent = st.session_state.agent
state: dict[str, Any] = agent.state

# --- Header ----------------------------------------------------------------
hdr_left, hdr_right = st.columns([6, 1], vertical_alignment="center")
with hdr_left:
    st.title("⚡ EV Charging Station Navigation Assistant")
    st.markdown(
        '<p class="hero-subtitle">'
        "Istanbul (All 39 Districts) · Single-Agent LLM Router"
        "</p>",
        unsafe_allow_html=True,
    )
with hdr_right:
    if st.button("🔄 Reset Chat", width="stretch", type="secondary"):
        reset_conversation()
        st.rerun()

st.divider()

# --- Main Two-Column Layout ------------------------------------------------
col_chat, col_inspect = st.columns([1.15, 1.0], gap="large")

with col_chat:
    st.subheader("💬 Assistant Chat")

    chat_container = st.container(height=540, border=True)
    with chat_container:
        if not st.session_state.chat_history:
            st.info(
                "Ask for a nearby EV charging station anywhere in **Istanbul** (all 39 districts), "
                "or provide `lat, lon` coordinates (e.g., `I'm U-001 at Moda, Kadıköy. Find the best charger.`)."
            )
        for msg_idx, msg in enumerate(st.session_state.chat_history):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    badge = extract_status_badge(msg["content"])
                    if badge:
                        label, css_cls = badge
                        st.markdown(
                            f'<span class="status-badge {css_cls}">{label}</span>',
                            unsafe_allow_html=True,
                        )
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("meta"):
                    m = msg["meta"]
                    if m["steps_taken"] > 0:
                        st.caption(
                            f"Latency: {m['latency_sec']:.2f}s · "
                            f"Steps: {m['steps_taken']} · "
                            f"Cumulative Tokens: {m['total_tokens']:,}"
                        )
                is_last = msg_idx == len(st.session_state.chat_history) - 1
                if is_last and msg["role"] == "assistant" and state.get("battery_insufficient") and not state.get("roadside_help_requested"):
                    if st.button("🚨 Call Roadside Assistance (Road Help)", key=f"road_help_chat_{msg_idx}", type="primary"):
                        state["roadside_help_requested"] = True
                        loc_name = (state.get("location") or {}).get("name", "your location")
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": (
                                f"🚑 **Help is on the way! (Simulated Roadside Assistance)**\n"
                                f"- **Location:** {loc_name}\n"
                                f"- **Battery Level:** {state.get('battery_pct')}% (~{state.get('max_reachable_km')} km range)\n"
                                f"- **Nearest Compatible Charger:** {state.get('nearest_compatible_km')} km away (out of range)\n"
                                "A towing / mobile charging unit has been dispatched to your location."
                            ),
                        })
                        st.rerun()
                if is_last and msg["role"] == "assistant" and "Status: Additional information required" in msg["content"]:
                    q_label, choices = _clarification_choices(agent)
                    st.markdown(f"**{q_label}**")
                    cols = st.columns(min(len(choices), 3))
                    for c_idx, opt in enumerate(choices):
                        if cols[c_idx % len(cols)].button(opt, key=f"clarify_{msg_idx}_{c_idx}", width="stretch"):
                            with st.spinner("Agent is reasoning and calling tools..."):
                                send_user_message(opt)
                            st.rerun()

    user_input = st.chat_input("e.g., I'm U-001 at Moda, Kadıköy. Find the best charger...")
    if user_input:
        with st.spinner("Agent is reasoning and calling tools..."):
            send_user_message(user_input)
        st.rerun()

    st.caption(f"ℹ️ {DATA_DISCLAIMER}")

with col_inspect:
    st.subheader("🧭 Live Agent Inspector")

    tab_map, tab_state = st.tabs(
        ["Map & Ranking", "State & Tools"]
    )

    # --- Tab 1: Map & Ranked Candidates ------------------------------------
    with tab_map:
        map_df = build_map_dataframe(state)
        render_station_map(map_df, state)
        st.caption("🔵 User (Car) · 🟢 Ranked (Empty) · 🟡 Ranked (Partial/Full) · 🔴 Broken · ⚫ Other")

        candidates = state.get("candidate_stations") or []
        if candidates:
            table_rows = [
                {
                    "Rank": c["rank"],
                    "Station": f"{c['station_id']} · {c['station_name']}",
                    "Operator": c["operator"],
                    "Socket": f"{c['connector_type']} ({c['current_type']})",
                    "Power (kW)": c["power_kw"],
                    "Price (TL/kWh)": c["unit_price_tl_per_kwh"],
                    "Dist (km)": c["distance_km"],
                    "Free Spots": (
                        f"{c.get('available_spots', '?')}/{c.get('total_spots', '?')} ({(c.get('spot_status') or '').upper()})"
                        if c.get("total_spots") is not None else "N/A"
                    ),
                    "Status": c["status"],
                    "Score": c["total_score"],
                }
                for c in candidates
            ]
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

            st.markdown("##### Reserve a Charging Spot")
            for c in candidates:
                avail = c.get("available_spots", 0) or 0
                tot = c.get("total_spots", 0) or 0
                is_full = c.get("spot_status") == "full" or avail <= 0
                rc1, rc2 = st.columns([3, 1.4], vertical_alignment="center")
                rc1.write(
                    f"**#{c['rank']} {c['station_id']}** · {c['station_name']} — "
                    f"**{avail}/{tot}** free (`{(c.get('spot_status') or '').upper()}`)"
                )
                if rc2.button(
                    "Full" if is_full else "🎟️ Reserve Spot",
                    key=f"reserve_{c['station_id']}_{c['rank']}",
                    disabled=is_full,
                    width="stretch",
                ):
                    r_res = reserve_spot(c["station_id"])
                    if r_res.get("status") == "reserved":
                        updated = r_res["station"]
                        c["occupied_spots"] = updated["occupied_spots"]
                        c["available_spots"] = updated["available_spots"]
                        c["spot_status"] = updated["spot_status"]
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": (
                                f"🎟️ **Spot reserved (simulated)** at **{updated['station_id']} · {updated['name']}** — "
                                f"now **{updated['available_spots']}/{updated['total_spots']}** spots free "
                                f"(`{updated['spot_status'].upper()}`)."
                            ),
                        })
                        st.rerun()
                    else:
                        st.warning(r_res.get("message", "Could not reserve spot."))

            with st.expander("Score Breakdown & Warnings (Top Alternatives)", expanded=True):
                for c in candidates[:2]:
                    sb = c["score_breakdown"]
                    st.markdown(
                        f"**#{c['rank']} {c['station_id']} — {c['station_name']}** "
                        f"(Priority: `{sb['priority_profile']}`, Multiplier: `{sb['status_multiplier']}x`, "
                        f"Total: **{c['total_score']}**)"
                    )
                    breakdown_df = pd.DataFrame(
                        {
                            "Component": list(sb["weights"].keys()),
                            "Weight": list(sb["weights"].values()),
                            "Sub-Score (0-100)": [sb["sub_scores_0_100"][k] for k in sb["weights"]],
                            "Contribution": [sb["weighted_contributions"][k] for k in sb["weights"]],
                        }
                    )
                    st.dataframe(breakdown_df, width="stretch", hide_index=True)
                    if c.get("status_warnings"):
                        for w in c["status_warnings"]:
                            st.warning(w)
        else:
            st.info("No ranked candidates yet. Send a query with a location and connector type to inspect rankings.")

    # --- Tab 2: Task State, Tool Calls & Rejection Reasons -----------------
    with tab_state:
        st.markdown("#### 🔋 Vehicle Battery & Reachability")
        new_batt = st.slider(
            "Current Battery Level (%)",
            min_value=0,
            max_value=100,
            value=int(st.session_state.battery_pct),
            step=1,
            help="Filters out chargers farther than your estimated reachable range (based on 300 km full-charge range).",
        )
        if new_batt != st.session_state.battery_pct:
            st.session_state.battery_pct = new_batt
            agent.set_battery_level(new_batt)
            state["roadside_help_requested"] = False
            reach = state.get("max_reachable_km")
            loc_now = state.get("location")
            conn_now = infer_active_connector(state)
            if loc_now and conn_now:
                hist = state.get("historical_preferences") or {}
                res = None
                for step_r in RADIUS_STEPS_KM:
                    res = search_and_rank_stations(
                        lat=loc_now["lat"],
                        lon=loc_now["lon"],
                        connector_type=conn_now,
                        radius_km=step_r,
                        priority=hist.get("priority", "balanced"),
                        preferred_operator=hist.get("preferred_operator"),
                        preferred_current=hist.get("preferred_current"),
                        max_reachable_km=reach,
                    )
                    if res["candidates"] or res.get("battery_insufficient"):
                        break
                if res:
                    state["candidate_stations"] = res["candidates"]
                    state["rejection_reasons"] = res.get("excluded", [])
                    state["battery_insufficient"] = bool(res.get("battery_insufficient"))
                    state["nearest_compatible_km"] = res.get("nearest_compatible_km")
            agent.messages.append({
                "role": "system",
                "content": f"Battery level updated to {new_batt}% (~{reach} km reachable range).",
            })
            st.rerun()
        st.caption(f"Estimated reachable range: **{state.get('max_reachable_km', 0.0)} km** (300 km full-charge baseline)")

        if state.get("battery_insufficient"):
            if state.get("roadside_help_requested"):
                st.success("🚑 Help is on the way! Simulated roadside assistance / towing has been dispatched.")
            else:
                st.error(
                    f"Battery too low ({state.get('battery_pct')}%, ~{state.get('max_reachable_km')} km) "
                    f"to reach the nearest compatible charger ({state.get('nearest_compatible_km')} km)."
                )
                if st.button("🚨 Call Roadside Assistance (Road Help)", key="road_help_tab", type="primary"):
                    state["roadside_help_requested"] = True
                    loc_name = (state.get("location") or {}).get("name", "your location")
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": (
                            f"🚑 **Help is on the way! (Simulated Roadside Assistance)**\n"
                            f"- **Location:** {loc_name}\n"
                            f"- **Battery Level:** {state.get('battery_pct')}% (~{state.get('max_reachable_km')} km range)\n"
                            f"- **Nearest Compatible Charger:** {state.get('nearest_compatible_km')} km away (out of range)\n"
                            "A towing / mobile charging unit has been dispatched to your location."
                        ),
                    })
                    st.rerun()

        st.markdown("#### Current Task State")
        s1, s2 = st.columns(2)
        loc = state.get("location")
        s1.write(f"**Location:** {loc['name'] if loc else 'Not resolved'}")
        s1.write(f"**Vehicle Socket:** {infer_active_connector(state) or 'Unknown'}")
        hist = state.get("historical_preferences")
        s2.write(f"**User Profile:** {hist['user_id'] if hist else 'Guest / None'}")
        s2.write(f"**Profile Updated:** {'Yes' if state.get('profile_updated') else 'No'}")

        if state.get("pending_profile_update"):
            st.warning(f"Pending Profile Update (awaiting user confirmation): `{state['pending_profile_update']}`")

        st.markdown("#### Tool Calls Timeline")
        tool_calls = state.get("tool_calls") or []
        if tool_calls:
            tc_rows = [
                {
                    "#": idx,
                    "Tool": tc["tool"],
                    "Status": tc.get("status", ""),
                    "Arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
                }
                for idx, tc in enumerate(tool_calls, 1)
            ]
            st.dataframe(pd.DataFrame(tc_rows), width="stretch", hide_index=True)
        else:
            st.caption("No tools called yet.")

        st.markdown("#### Excluded Sockets (Hard Filters)")
        excluded = state.get("rejection_reasons") or []
        if excluded:
            st.dataframe(pd.DataFrame(excluded), width="stretch", hide_index=True)
        else:
            st.caption("No excluded sockets recorded in the last search.")

        if state.get("tool_errors"):
            st.markdown("#### Tool Errors")
            st.error(state["tool_errors"])

# --- Collapsible Sidebar: Admin Panel & All Stations ----------------------
with st.sidebar:
    locations_data = _load_json("locations.json")
    named_locs = sorted(v["name"] for v in locations_data.values() if not v.get("ambiguous"))
    ambig_locs = sorted(v["name"] for v in locations_data.values() if v.get("ambiguous"))
    stations_data = _load_json("stations.json")
    sockets_data = _load_json("sockets.json")
    users_data = _load_json("users.json")

    sb_admin_tab, sb_stations_tab = st.tabs(["🛠️ Admin", "📋 All Stations"])

    with sb_stations_tab:
        st.markdown("### 📋 All Stations")
        socks_by_st: dict[str, list[dict[str, Any]]] = {}
        for sk in sockets_data:
            socks_by_st.setdefault(sk["station_id"], []).append(sk)

        counts = {"empty": 0, "partial": 0, "full": 0, "faulty": 0}
        for s in stations_data:
            k = s.get("spot_status", "partial")
            counts[k] = counts.get(k, 0) + 1
        st.caption(
            f"🟢 Empty: **{counts['empty']}** · 🟡 Partial: **{counts['partial']}** · "
            f"🟠 Full: **{counts['full']}** · 🔴 Faulty: **{counts['faulty']}**"
        )

        st_filter = st.selectbox(
            "Filter by status",
            ["All", "Available (Empty/Partial)", "Empty", "Partial", "Full", "Faulty"],
            key="sb_station_filter",
        )
        all_rows = []
        for s in stations_data:
            sp_status = s.get("spot_status", "partial")
            if st_filter == "Available (Empty/Partial)" and sp_status not in ("empty", "partial"):
                continue
            if st_filter == "Empty" and sp_status != "empty":
                continue
            if st_filter == "Partial" and sp_status != "partial":
                continue
            if st_filter == "Full" and sp_status != "full":
                continue
            if st_filter == "Faulty" and sp_status != "faulty":
                continue
            st_socks = socks_by_st.get(s["station_id"], [])
            sock_summary = ", ".join(
                f"{sk['connector_type']} {sk['power_kw']}kW ({sk['status']})" for sk in st_socks
            )
            all_rows.append({
                "ID": s["station_id"],
                "Station": s["name"],
                "District": s["district"],
                "Status": sp_status.upper(),
                "Slots": f"{s.get('available_spots', 0)}/{s.get('total_spots', 0)}",
                "Sockets": sock_summary,
            })
        if all_rows:
            st.dataframe(pd.DataFrame(all_rows), width="stretch", hide_index=True, height=480)
        else:
            st.info("No stations match this filter.")

    with sb_admin_tab:
        st.markdown("### 🛠️ Admin Panel")
        st.caption("Pick inputs from the dropdowns to test instantly or send a prompt to the AI agent.")

        operators = ["Any"] + sorted({s["operator"] for s in stations_data})
        user_opts = ["Guest / None"] + sorted(users_data.keys())
        loc_opts = named_locs + [f"{d} (ambiguous district)" for d in ambig_locs]
        default_loc_idx = loc_opts.index("Moda, Kadıköy") if "Moda, Kadıköy" in loc_opts else 0

        sel_user = st.selectbox("User Profile", user_opts, index=0, key="admin_user")
        sel_loc_raw = st.selectbox("Location", loc_opts, index=default_loc_idx, key="admin_loc")
        sel_loc = sel_loc_raw.replace(" (ambiguous district)", "")
        sel_conn = st.selectbox("Socket / Connector Type", ["CCS2", "Type 2", "CHAdeMO", "Type 1"], index=0, key="admin_conn")
        sel_prio = st.selectbox("Priority Profile", list(WEIGHTS.keys()), index=0, key="admin_prio")
        sel_op = st.selectbox("Preferred Operator", operators, index=0, key="admin_op")
        sel_curr = st.selectbox("Preferred Current (AC/DC)", ["Any", "DC", "AC"], index=0, key="admin_curr")
        sel_min_kw = st.selectbox("Minimum Power (kW)", ["None", 22, 50, 60, 90, 120, 150, 180], index=0, key="admin_min_kw")
        cur_km = state.get("max_reachable_km")
        sel_max_km = st.number_input(
            "Max Distance (km)",
            min_value=0.0,
            max_value=300.0,
            value=float(cur_km if cur_km is not None else 240.0),
            step=0.5,
            format="%.2f",
            key="admin_max_km",
        )

        if st.button("▶ Run Direct Tool Search", key="admin_run_direct", width="stretch", type="primary"):
            pct = int(round(min(100.0, (float(sel_max_km) / 300.0) * 100.0)))
            st.session_state.battery_pct = pct
            agent.set_battery_level(pct)
            state["max_reachable_km"] = float(sel_max_km)
            state["roadside_help_requested"] = False
            state["vehicle_socket_type"] = sel_conn
            if sel_user != "Guest / None":
                prof = users_data[sel_user]
                state["mentioned_user_id"] = sel_user
                state["historical_preferences"] = {"status": "found", **prof}
            else:
                state["mentioned_user_id"] = None
                state["historical_preferences"] = None

            loc_res = resolve_location(sel_loc)
            state["tool_calls"].append({"tool": "resolve_location", "args": {"query": sel_loc}, "status": loc_res.get("status")})
            if loc_res.get("status") == "resolved":
                loc_obj = loc_res["location"]
                state["location"] = loc_obj
                pref_op = None if sel_op == "Any" else sel_op
                pref_cur = None if sel_curr == "Any" else sel_curr
                min_kw = None if sel_min_kw == "None" else float(sel_min_kw)
                res = None
                for step_r in RADIUS_STEPS_KM:
                    res = search_and_rank_stations(
                        lat=loc_obj["lat"],
                        lon=loc_obj["lon"],
                        connector_type=sel_conn,
                        radius_km=step_r,
                        priority=sel_prio,
                        preferred_operator=pref_op,
                        preferred_current=pref_cur,
                        min_power_kw=min_kw,
                        max_reachable_km=state.get("max_reachable_km"),
                    )
                    if res["candidates"] or res.get("battery_insufficient"):
                        break
                if res:
                    state["tool_calls"].append({
                        "tool": "search_and_rank_stations",
                        "args": {
                            "lat": loc_obj["lat"],
                            "lon": loc_obj["lon"],
                            "connector_type": sel_conn,
                            "radius_km": res["search_radius_km"],
                            "priority": sel_prio,
                            "preferred_operator": pref_op,
                            "preferred_current": pref_cur,
                            "min_power_kw": min_kw,
                            "max_reachable_km": state.get("max_reachable_km"),
                        },
                        "status": res.get("status"),
                    })
                    state["candidate_stations"] = res["candidates"]
                    state["rejection_reasons"] = res.get("excluded", [])
                    state["battery_insufficient"] = bool(res.get("battery_insufficient"))
                    state["nearest_compatible_km"] = res.get("nearest_compatible_km")
                    state["closest_faulty_station"] = res.get("closest_faulty_station")
            else:
                state["location"] = None
                state["candidate_stations"] = []
                state["battery_insufficient"] = False
                state["closest_faulty_station"] = None
            st.rerun()

        if st.button("💬 Send to AI Agent", key="admin_send_llm", width="stretch"):
            pct = int(round(min(100.0, (float(sel_max_km) / 300.0) * 100.0)))
            st.session_state.battery_pct = pct
            agent.set_battery_level(pct)
            state["max_reachable_km"] = float(sel_max_km)
            state["roadside_help_requested"] = False
            parts = []
            if sel_user != "Guest / None":
                parts.append(f"I'm {sel_user}")
            parts.append(f"at {sel_loc}")
            parts.append(f"with a {sel_conn} car")
            if sel_prio != "balanced":
                parts.append(f"prioritizing {sel_prio.replace('_', ' ')}")
            if sel_op != "Any":
                parts.append(f"preferring operator {sel_op}")
            if sel_curr != "Any":
                parts.append(f"preferring {sel_curr} charging")
            if sel_min_kw != "None":
                parts.append(f"requiring at least {sel_min_kw} kW")
            composed_prompt = " ".join(parts) + ". Find the best charging station."
            with st.spinner("Agent is reasoning and calling tools..."):
                send_user_message(composed_prompt)
            st.rerun()

        faulty_count = sum(1 for sk in sockets_data if sk["status"] == "faulty")
        occ_count = sum(1 for sk in sockets_data if sk["status"] == "occupied")
        st.divider()
        st.caption(
            f"**{len(stations_data)} stations** · **{len(sockets_data)} sockets** "
            f"({faulty_count} faulty, {occ_count} occupied) · **{len(named_locs)} neighborhoods** "
            f"across **{len(ambig_locs)} districts**"
        )
