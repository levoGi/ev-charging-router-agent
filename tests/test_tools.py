"""Unit tests for deterministic tools, ranking rules, and agent safety guards."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src import tools
from src.agent import EVRoutingAgent, SYSTEM_PROMPT, _extract_connector_from_text, _infer_priority_override
from src.baseline import run_baseline


class BaseDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_dir = tools.DATA_DIR
        self._tmp = tempfile.mkdtemp(prefix="ev_test_data_")
        shutil.copytree(Path(__file__).resolve().parent.parent / "data", Path(self._tmp) / "data")
        tools.DATA_DIR = Path(self._tmp) / "data"
        tools.clear_faults()

    def tearDown(self) -> None:
        tools.clear_faults()
        tools.DATA_DIR = self._orig_dir
        shutil.rmtree(self._tmp, ignore_errors=True)


class TestDistanceAndLocation(BaseDataTest):
    def test_haversine_accuracy(self):
        self.assertEqual(tools.haversine_km(40.9801, 29.0254, 40.9801, 29.0254), 0.0)
        d1 = tools.haversine_km(40.9801, 29.0254, 40.9815, 29.0268)  # Moda -> ST-001
        d2 = tools.haversine_km(40.9801, 29.0254, 40.9760, 29.0365)  # Moda -> ST-002
        self.assertAlmostEqual(d1, 0.20, delta=0.02)
        self.assertAlmostEqual(d2, 1.04, delta=0.02)
        self.assertEqual(d1, tools.haversine_km(40.9815, 29.0268, 40.9801, 29.0254))

    def test_resolve_location_turkish_and_ambiguity(self):
        self.assertEqual(tools.resolve_location("Kadıköy")["status"], "ambiguous")
        self.assertEqual(tools.resolve_location("kadikoy")["status"], "ambiguous")
        self.assertEqual(tools.resolve_location("Beşiktaş")["status"], "ambiguous")
        self.assertEqual(tools.resolve_location("Moda, Kadıköy")["status"], "resolved")
        self.assertEqual(tools.resolve_location("Moda")["location"]["name"], "Moda, Kadıköy")
        self.assertEqual(tools.resolve_location("Bakırköy")["status"], "ambiguous")
        self.assertEqual(tools.resolve_location("Ankara")["status"], "not_found")
        self.assertEqual(tools.resolve_location("Istanbul")["status"], "missing")

    def test_resolve_location_coordinates(self):
        res = tools.resolve_location("40.9801, 29.0254")
        self.assertEqual(res["status"], "resolved")
        self.assertEqual(res["location"]["source"], "user_coordinates")
        self.assertEqual(tools.resolve_location("39.9334, 32.8597")["status"], "out_of_coverage")
        self.assertEqual(tools.resolve_location("999.0, 29.0")["status"], "invalid")


class TestSearchAndRanking(BaseDataTest):
    def setUp(self) -> None:
        super().setUp()
        loc = tools.resolve_location("Moda, Kadıköy")["location"]
        self.lat, self.lon = loc["lat"], loc["lon"]

    def test_faulty_excluded_partial_station_kept(self):
        res = tools.search_and_rank_stations(self.lat, self.lon, "CCS2", radius_km=3.0, priority="distance")
        ids = [c["station_id"] for c in res["candidates"]]
        self.assertIn("ST-001", ids)          # SK-101 faulty, SK-102 operational -> station stays eligible
        self.assertNotIn("ST-004", ids)       # ST-004 only socket faulty -> excluded despite 5.00 TL price
        self.assertEqual(ids[0], "ST-001")    # Closest priority picks ST-001 (0.20 km) over ST-002 (1.04 km)

    def test_priority_price_picks_cheapest_in_radius(self):
        res_price = tools.search_and_rank_stations(self.lat, self.lon, "CCS2", radius_km=3.0, priority="price")
        self.assertEqual(res_price["candidates"][0]["station_id"], "ST-001")  # 8.50 TL < 9.40 TL (ST-004 faulty)
        res_hist = tools.search_and_rank_stations(
            self.lat, self.lon, "CCS2", radius_km=3.0, priority="speed_and_operator", preferred_operator="Eşarj"
        )
        self.assertEqual(res_hist["candidates"][0]["station_id"], "ST-002")

    def test_min_power_filter(self):
        res = tools.search_and_rank_stations(self.lat, self.lon, "CCS2", radius_km=3.0, min_power_kw=150)
        ids = [c["station_id"] for c in res["candidates"]]
        self.assertEqual(ids, ["ST-002"])

    def test_preferred_current_applied(self):
        dc = tools.search_and_rank_stations(self.lat, self.lon, "CCS2", radius_km=3.0, preferred_current="DC")
        none_pref = tools.search_and_rank_stations(self.lat, self.lon, "CCS2", radius_km=3.0, preferred_current=None)
        self.assertGreater(dc["candidates"][0]["total_score"], none_pref["candidates"][0]["total_score"])

    def test_radius_cap_enforced(self):
        bebek = tools.resolve_location("Bebek, Beşiktaş")["location"]
        res = tools.search_and_rank_stations(bebek["lat"], bebek["lon"], "Type 1", radius_km=120.0)
        self.assertEqual(res["search_radius_km"], 60.0)
        self.assertTrue(res["search_exhausted"])
        self.assertEqual(res["candidate_count"], 0)

    def test_stale_and_unknown_warnings(self):
        suadiye = tools.resolve_location("Suadiye, Kadıköy")["location"]
        res = tools.search_and_rank_stations(suadiye["lat"], suadiye["lon"], "CHAdeMO", radius_km=3.0)
        cand = res["candidates"][0]
        self.assertTrue(cand["is_stale"])
        self.assertEqual(cand["status"], "unknown")
        self.assertEqual(len(cand["status_warnings"]), 2)

    def test_baseline_picks_nearest_operational(self):
        base = run_baseline(self.lat, self.lon, "CCS2")
        self.assertEqual(base["station_id"], "ST-001")
        self.assertEqual(base["socket_id"], "SK-102")


class TestGuardsAndFaults(BaseDataTest):
    def test_profile_update_blocked_without_confirmation(self):
        agent = EVRoutingAgent()
        args = json.dumps({"user_id": "U-001", "updates": {"priority": "price"}, "user_confirmed": True})
        res1 = agent._execute_tool("update_user_profile", args, "I want a cheap station today.")
        self.assertEqual(res1["status"], "pending_confirmation")
        self.assertEqual(tools.get_user_profile("U-001")["priority"], "speed_and_operator")

        res2 = agent._execute_tool("update_user_profile", args, "Yes, save it to my profile.")
        self.assertEqual(res2["status"], "updated")
        self.assertEqual(tools.get_user_profile("U-001")["priority"], "price")

    def test_schema_strips_unlisted_args(self):
        agent = EVRoutingAgent()
        loc_res = agent._execute_tool("resolve_location", json.dumps({"query": "Bebek, Beşiktaş"}), "Bebek")
        agent.state["vehicle_socket_type"] = "CHAdeMO"
        bebek = loc_res["location"]
        args = json.dumps({"lat": bebek["lat"], "lon": bebek["lon"], "connector_type": "CHAdeMO", "radius_km": 99, "max_radius_km": 100})
        res = agent._execute_tool("search_and_rank_stations", args, "search everywhere")
        self.assertEqual(res["search_radius_km"], 60.0)

    def test_tool_failure_captured_cleanly(self):
        agent = EVRoutingAgent()
        tools.inject_fault("resolve_location", times=1)
        res = agent._execute_tool("resolve_location", json.dumps({"query": "Moda, Kadıköy"}), "Moda")
        self.assertEqual(res["status"], "tool_error")
        self.assertEqual(len(agent.state["tool_errors"]), 1)

    def test_auto_expand_and_plus_5km_window(self):
        agent = EVRoutingAgent()
        loc_res = agent._execute_tool("resolve_location", json.dumps({"query": "Binkılıç, Çatalca"}), "Binkılıç")
        agent.state["vehicle_socket_type"] = "CCS2"
        lat, lon = loc_res["location"]["lat"], loc_res["location"]["lon"]
        res = agent._execute_tool("search_and_rank_stations", json.dumps({"lat": lat, "lon": lon, "connector_type": "CCS2", "radius_km": 3.0}), "Binkılıç")
        self.assertEqual(res["search_radius_km"], 60.0)
        self.assertGreaterEqual(res["candidate_count"], 1)
        closest = min(c["distance_km"] for c in res["candidates"])
        self.assertTrue(all(c["distance_km"] <= closest + 5.0 for c in res["candidates"]))

    def test_battery_reachability_and_insufficient_flag(self):
        agent = EVRoutingAgent()
        loc_res = agent._execute_tool("resolve_location", json.dumps({"query": "Suadiye, Kadıköy"}), "Suadiye")
        agent.state["vehicle_socket_type"] = "CCS2"
        agent.set_battery_level(0)  # 0 km range -> cannot reach ST-003 (0.13 km)
        lat, lon = loc_res["location"]["lat"], loc_res["location"]["lon"]
        res = agent._execute_tool("search_and_rank_stations", json.dumps({"lat": lat, "lon": lon, "connector_type": "CCS2", "radius_km": 3.0}), "Suadiye")
        self.assertEqual(res["candidate_count"], 0)
        self.assertTrue(res["battery_insufficient"])
        self.assertTrue(agent.state["battery_insufficient"])

    def test_turkish_overrides_and_connector_parsing(self):
        self.assertEqual(_infer_priority_override("Bu sefer en ucuz istasyonu bul"), "price")
        self.assertEqual(_infer_priority_override("Ekonomik bir şarj noktası arıyorum"), "price")
        self.assertEqual(_infer_priority_override("Acelem var, en yakın çalışan soket"), "distance")
        self.assertEqual(_infer_priority_override("En hızlı şarj istasyonu hangisi?"), "speed")
        self.assertIsNone(_infer_priority_override("Yakında çalışan şarj istasyonu var mı?"))
        self.assertEqual(_extract_connector_from_text("Tip 2 aracım var"), "Type 2")
        self.assertEqual(_extract_connector_from_text("CCS2 soket kullanıyorum"), "CCS2")

        agent = EVRoutingAgent()
        loc_res = agent._execute_tool("resolve_location", json.dumps({"query": "Moda, Kadıköy"}), "Moda")
        agent.state["vehicle_socket_type"] = "CCS2"
        lat, lon = loc_res["location"]["lat"], loc_res["location"]["lon"]
        res = agent._execute_tool(
            "search_and_rank_stations",
            json.dumps({"lat": lat, "lon": lon, "connector_type": "CCS2", "radius_km": 3.0}),
            "Moda'dayım, en az 150 kW hızlı şarj lazım",
        )
        self.assertEqual([c["station_id"] for c in res["candidates"]], ["ST-002"])

    def test_system_prompt_contains_core_rules(self):
        self.assertIn("BATTERY RANGE", SYSTEM_PROMPT)
        self.assertIn("RESPONSE FORMAT", SYSTEM_PROMPT)
        self.assertIn("LANGUAGE", SYSTEM_PROMPT)
        self.assertIn("Do NOT assume a user ID", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
