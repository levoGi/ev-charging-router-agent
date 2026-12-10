from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from agent import EVChargingAgent
from router_core import ChargingRouterStore


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_data_dir = project_root / "data"

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_data_dir = Path(tmp_dir) / "data"
        shutil.copytree(source_data_dir, temp_data_dir)
        store = ChargingRouterStore(temp_data_dir)

        # Yerel Ollama çalışıyorsa use_llm=True yapabilirsin;
        # kapalıysa veya hızlı deterministik akışı görmek istiyorsan use_llm=False kullan.
        agent = EVChargingAgent(store=store, use_llm=False)

        # --- Akış 1: Belirsiz konum -> Alt bölge seçimi -> Öneri ---
        print("\n=== AKIŞ 1: BELİRSİZ KONUM & ÖNERİ ===")
        s1 = agent.create_session(user_id="U-001")
        for msg in ["Kadıköy'de şarj lazım", "Moda, Kadıköy"]:
            out = agent.handle_turn(msg, s1)
            print(f"Kullanıcı: {msg}")
            print(f"Agent ({out['type']}):\n{out['reply']}\n")

        # --- Akış 2: Eksik soket bilgisi -> Soket bilgisi verilmesi ---
        print("=== AKIŞ 2: EKSİK SOKET BİLGİSİ ===")
        s2 = agent.create_session()
        for msg in ["Bebek yakınında şarj arıyorum", "CCS2 DC"]:
            out = agent.handle_turn(msg, s2)
            print(f"Kullanıcı: {msg}")
            print(f"Agent ({out['type']}):\n{out['reply']}\n")

        # --- Akış 3: Profil güncelleme onayı ---
        print("=== AKIŞ 3: PROFİL GÜNCELLEME ONAYI ===")
        s3 = agent.create_session(user_id="U-001")
        for msg in ["Bundan sonra hep Trugo olsun", "onaylıyorum"]:
            out = agent.handle_turn(msg, s3)
            print(f"Kullanıcı: {msg}")
            print(f"Agent ({out['type']}):\n{out['reply']}\n")


if __name__ == "__main__":
    main()