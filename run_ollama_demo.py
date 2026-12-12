from __future__ import annotations

import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from agent import AgentSessionState, EVChargingAgent
from router_core import ChargingRouterStore


def check_ollama_health(base_url: str = "http://localhost:11434") -> tuple[bool, list[str]]:
    """Checks whether the local Ollama daemon is reachable and lists available models."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False, []


def run_turn_and_inspect(agent: EVChargingAgent, session: AgentSessionState, user_msg: str) -> None:
    t0 = time.perf_counter()
    out = agent.handle_turn(user_msg, session)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print("-" * 76)
    print(f"User ({dt_ms:.1f} ms): {user_msg}")
    print(f"Output Type: {out.get('type')} | Outcome: {out.get('outcome')}")
    print(f"Agent Reply:\n{out.get('reply')}")
    if out.get("type") == "recommendation":
        opts = out.get("ranked_options") or []
        print(f"Candidate Count: {len(opts)} | Data Source: {out.get('data_source')}")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_data_dir = project_root / "data"

    ollama_up, installed_models = check_ollama_health()
    print("=" * 76)
    print("OLLAMA CONNECTION CHECK")
    print("=" * 76)
    print(f"Ollama Reachable : {ollama_up}")
    print(f"Installed Models : {installed_models if installed_models else 'None found / Unreachable'}")

    # Prefer qwen2.5:3b if installed; otherwise fall back to the first detected model or agent default
    chosen_model = (
        "qwen2.5:3b"
        if "qwen2.5:3b" in installed_models
        else (installed_models[0] if installed_models else None)
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_data_dir = Path(tmp_dir) / "data"
        shutil.copytree(source_data_dir, temp_data_dir)
        store = ChargingRouterStore(temp_data_dir)

        agent = EVChargingAgent(
            store=store,
            ollama_model=chosen_model,
            use_llm=True,
        )
        print(f"Selected Model   : {agent.ollama_model} | use_llm={agent.use_llm}")

        # 1. Ambiguous location -> sub-location selection -> recommendation + baseline comparison
        print("\n=== SCENARIO A: AMBIGUOUS LOCATION & RECOMMENDATION (use_llm=True) ===")
        s_a = agent.create_session(user_id="U-001")
        for msg in [
            "I need to charge my EV in Kadıköy",
            "Moda, Kadıköy",
        ]:
            run_turn_and_inspect(agent, s_a, msg)

        # 2. Missing connector type -> user provides connector & current type
        print("\n=== SCENARIO B: MISSING CONNECTOR INFORMATION (use_llm=True) ===")
        s_b = agent.create_session()
        for msg in [
            "Looking for a charging station near Bebek",
            "CCS2 DC",
        ]:
            run_turn_and_inspect(agent, s_b, msg)

        # 3. Current-turn override ('cheaper') and confirmed persistent profile update
        print("\n=== SCENARIO C: CURRENT-TURN OVERRIDE ('CHEAPER') & PROFILE CONFIRMATION ===")
        s_c = agent.create_session(user_id="U-001")
        for msg in [
            "I am looking for a cheaper charging point near Moda, Kadıköy",
            "From now on always use Trugo",
            "I confirm",
        ]:
            run_turn_and_inspect(agent, s_c, msg)


if __name__ == "__main__":
    main()