from __future__ import annotations

import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from agent import EVChargingAgent
from router_core import ChargingRouterStore


def check_ollama_health(base_url: str = "http://localhost:11434") -> tuple[bool, list[str]]:
    """Checks if Ollama daemon is reachable and lists installed local models."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False, []


def run_turn_and_inspect(agent: EVChargingAgent, session, user_msg: str) -> None:
    t0 = time.perf_counter()
    out = agent.handle_turn(user_msg, session)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print("-" * 76)
    print(f"Kullanıcı ({dt_ms:.1f} ms): {user_msg}")
    print(f"Çıktı Tipi: {out.get('type')} | Outcome: {out.get('outcome')}")
    print(f"Agent Yanıtı:\n{out.get('reply')}")
    if out.get("type") == "recommendation":
        opts = out.get("ranked_options") or []
        print(f"Aday Sayısı: {len(opts)} | Veri Kaynağı: {out.get('data_source')}")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_data_dir = project_root / "data"

    ollama_up, installed_models = check_ollama_health()
    print("=" * 76)
    print("OLLAMA BAĞLANTI KONTROLÜ")
    print("=" * 76)
    print(f"Ollama Aktif mi : {ollama_up}")
    print(f"Yüklü Modeller  : {installed_models if installed_models else 'Bulunamadı / Erişilemedi'}")

    # Yüklü modeller varsa ilkini varsayılan seç; yoksa EVChargingAgent varsayılanını kullan
    chosen_model = installed_models[0] if installed_models else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_data_dir = Path(tmp_dir) / "data"
        shutil.copytree(source_data_dir, temp_data_dir)
        store = ChargingRouterStore(temp_data_dir)

        agent = EVChargingAgent(
            store=store,
            ollama_model=chosen_model,
            use_llm=True,
        )
        print(f"Kullanılan Model : {agent.ollama_model} | use_llm={agent.use_llm}")

        # 1. Belirsiz konum -> alt bölge seçimi -> öneri + baseline karşılaştırması
        print("\n=== SENARYO A: BELİRSİZ KONUM & ÖNERİ (use_llm=True) ===")
        s_a = agent.create_session(user_id="U-001")
        for msg in ["Kadıköy'de şarj lazım", "Moda, Kadıköy"]:
            run_turn_and_inspect(agent, s_a, msg)

        # 2. Eksik soket bilgisi -> soket bilgisi verilmesi
        print("\n=== SENARYO B: EKSİK SOKET BİLGİSİ (use_llm=True) ===")
        s_b = agent.create_session()
        for msg in ["Bebek yakınında şarj arıyorum", "CCS2 DC"]:
            run_turn_and_inspect(agent, s_b, msg)

        # 3. Güncel istek önceliği ("daha ucuz") ve profil güncelleme onayı
        print("\n=== SENARYO C: GÜNCEL İSTEK ('DAHA UCUZ') & PROFİL ONAYI ===")
        s_c = agent.create_session(user_id="U-001")
        for msg in [
            "Moda, Kadıköy civarında daha ucuz bir şarj noktası arıyorum",
            "Bundan sonra hep Trugo olsun",
            "onaylıyorum",
        ]:
            run_turn_and_inspect(agent, s_c, msg)


if __name__ == "__main__":
    main()