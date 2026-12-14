"""Interactive Streamlit Live Demo for the EV Charging Station Navigation Assistant.

Run from the project folder:
    streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure `src` imports work regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import EVRoutingAgent  # noqa: E402
from src.tools import DATA_DISCLAIMER, _load_json  # noqa: E402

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
    if "agent" not in st.session_state:
        st.session_state.agent = EVRoutingAgent()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def reset_conversation() -> None:
    st.session_state.agent = EVRoutingAgent()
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


def build_map_dataframe(state: dict[str, Any]) -> pd.DataFrame:
    """Build colour-coded map points for user location, candidates, and other stations."""
    stations = _load_json("stations.json")
    candidate_ids = {c["station_id"]: c for c in (state.get("candidate_stations") or [])}
    rows: list[dict[str, Any]] = []

    for st_rec in stations:
        sid = st_rec["station_id"]
        if sid in candidate_ids:
            rank = candidate_ids[sid]["rank"]
            color = "#10B981" if rank == 1 else "#34D399"
            size = 130 if rank == 1 else 100
        else:
            color = "#9CA3AF"
            size = 75
        rows.append(
            {
                "lat": st_rec["lat"],
                "lon": st_rec["lon"],
                "color": color,
                "size": size,
            }
        )

    loc = state.get("location")
    if loc and loc.get("lat") is not None and loc.get("lon") is not None:
        rows.append(
            {
                "lat": loc["lat"],
                "lon": loc["lon"],
                "color": "#2563EB",
                "size": 140,
            }
        )
    return pd.DataFrame(rows)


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
        "Istanbul (Kadıköy & Beşiktaş) · Single-Agent LLM Router"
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
                "Ask for a nearby EV charging station in **Kadıköy** or **Beşiktaş**, "
                "or provide `lat, lon` coordinates (e.g., `I'm U-001 at Moda, Kadıköy. Find the best charger.`)."
            )
        for msg in st.session_state.chat_history:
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
        st.map(map_df, latitude="lat", longitude="lon", color="color", size="size", height=260)
        st.caption("🔵 Resolved User Location · 🟢 Ranked Candidates · ⚪ Other Stations")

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
