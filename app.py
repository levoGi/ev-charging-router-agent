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
from src.tools import DATA_DISCLAIMER, RADIUS_STEPS_KM, _load_json, search_and_rank_stations  # noqa: E402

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
    sockets_by_station: dict[str, list[str]] = {}
    for sk in sockets:
        sockets_by_station.setdefault(sk["station_id"], []).append(
            f"{sk['connector_type']} {sk['power_kw']}kW ({sk['status']})"
        )
    candidate_ids = {c["station_id"]: c for c in (state.get("candidate_stations") or [])}
    green_icon = _load_icon_data("charger_green_pin.png")
    grey_icon = _load_icon_data("charger_grey_pin.png")
    user_icon = _load_icon_data("user_pin.png")
    rows: list[dict[str, Any]] = []

    for st_rec in stations:
        sid = st_rec["station_id"]
        sock_str = ", ".join(sockets_by_station.get(sid, [])) or "No sockets"
        if sid in candidate_ids:
            rank = candidate_ids[sid]["rank"]
            icon_data = green_icon
            size = 46 if rank == 1 else 38
            label = f"#{rank} {sid} · {st_rec['name']} ({st_rec['operator']})\nSockets: {sock_str}"
        else:
            icon_data = grey_icon
            size = 30
            label = f"{sid} · {st_rec['name']} ({st_rec['operator']})\nSockets: {sock_str}"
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
        st.caption("🔵 User (Electric Car) · 🟢 Ranked Chargers · ⚫ Other Chargers")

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
                    "Status": c["status"],
                    "Score": c["total_score"],
                }
                for c in candidates
            ]
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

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
