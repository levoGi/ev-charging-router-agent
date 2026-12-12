from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from agent import AgentSessionState, EVChargingAgent
from router_core import ChargingRouterStore


def print_turn(agent: EVChargingAgent, session: AgentSessionState, user_msg: str) -> None:
    out = agent.handle_turn(user_msg, session)
    print("-" * 76)
    print(f"User : {user_msg}")
    print(f"Type : {out.get('type')} | Outcome: {out.get('outcome')}")
    print(f"Agent:\n{out.get('reply')}")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_data_dir = project_root / "data"

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_data_dir = Path(tmp_dir) / "data"
        shutil.copytree(source_data_dir, temp_data_dir)
        store = ChargingRouterStore(temp_data_dir)

        # Run in purely deterministic mode (use_llm=False)
        agent = EVChargingAgent(store=store, use_llm=False)

        print("=" * 76)
        print("DETERMINISTIC DEMO (use_llm=False)")
        print("=" * 76)

        # 1. Ambiguous location -> sub-location clarification -> recommendation + baseline comparison
        print("\n=== SCENARIO 1: AMBIGUOUS LOCATION & RECOMMENDATION ===")
        s1 = agent.create_session(user_id="U-001")
        for msg in [
            "I need to charge my car in Kadıköy",
            "Moda, Kadıköy",
        ]:
            print_turn(agent, s1, msg)

        # 2. Missing connector information -> user provides connector & current type
        print("\n=== SCENARIO 2: MISSING CONNECTOR INFORMATION ===")
        s2 = agent.create_session()
        for msg in [
            "Looking for a charger near Bebek",
            "CCS2 DC",
        ]:
            print_turn(agent, s2, msg)

        # 3. Current-turn override ('cheaper') + explicit confirmation for profile update
        print("\n=== SCENARIO 3: CURRENT-TURN OVERRIDE & PROFILE CONFIRMATION ===")
        s3 = agent.create_session(user_id="U-001")
        for msg in [
            "Find a cheaper charging option near Moda, Kadıköy",
            "From now on always use Trugo",
            "I confirm",
        ]:
            print_turn(agent, s3, msg)


if __name__ == "__main__":
    main()