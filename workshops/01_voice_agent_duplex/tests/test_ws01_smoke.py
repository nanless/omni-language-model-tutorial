"""Smoke tests for Workshop 1 (compatible with both unittest and pytest)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws01.duplex_pipeline import run_duplex_smoke_session  # noqa: E402
from ws01.mcp_server_fixture import (  # noqa: E402
    call_loopback_mcp_tool,
    running_loopback_mcp,
    validate_loopback_mcp_url,
)
from ws01.rollback import (  # noqa: E402
    PhantomRollbackController,
    synthesize_word_timings,
)
from ws01.run_agent import DEMO_USAGE, run_cpu_offline  # noqa: E402
from ws01.stereo_forensics import (  # noqa: E402
    audit_samples,
    build_real_wav_stereo_call,
    handoff_gate,
)


class TestWorkshop01VoiceAgentDuplex(unittest.TestCase):
    def test_word_timestamp_rollback_and_event_id_dedup(self) -> None:
        text = "您的订单 42 is out for delivery tomorrow morning."
        timings = synthesize_word_timings(text)
        ctrl = PhantomRollbackController()
        ctrl.start_turn("turn_001", text, total_ms=timings[-1].end_ms, word_timings=timings)

        ev1 = ctrl.on_barge_in(played_ms=900, item_id="turn_001", event_id="evt-01")
        ev2 = ctrl.on_barge_in(played_ms=900, item_id="turn_001", event_id="evt-01")

        self.assertIsNotNone(ev1)
        assert ev1 is not None and ev2 is not None
        self.assertEqual(ev1["truncation_mode"], "word_timestamps")
        self.assertEqual(ev1["audio_end_ms"], 900)
        self.assertFalse(ev1["deduplicated"])
        self.assertTrue(ev2["deduplicated"])
        self.assertEqual(ctrl.generation_id, 1)
        self.assertIn("[interrupted at 900 ms]", ctrl.history[-1]["content"])

    def test_loopback_mcp_fixture_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            validate_loopback_mcp_url("https://example.com/mcp")
        with running_loopback_mcp(port=0) as srv:
            raw = call_loopback_mcp_tool(srv.url, "lookup_order_status", {"order_id": "demo"})
            parsed = json.loads(raw)
            self.assertEqual(parsed["order_id"], "demo")
            self.assertEqual(parsed["eta_minutes"], 18)
            self.assertEqual(srv.call_count, 1)

    def test_two_processor_duplex_pipeline_end_to_end(self) -> None:
        with running_loopback_mcp(port=0) as srv:
            res = asyncio.run(run_duplex_smoke_session(srv.url))
        self.assertTrue(res["pipeline_passed"])
        self.assertEqual(
            res["topology"],
            [
                "BargeInFenceProcessor",
                "StreamingLLMStub",
                "AssistantTurnAssembler",
                "PlaybackSinkProcessor",
            ],
        )
        self.assertEqual(res["barge_in_generation"], 1)
        self.assertEqual(res["stale_mcp_result"]["status"], "superseded")
        self.assertEqual(res["fresh_mcp_result"]["status"], "ok")
        self.assertIn("Checking now.", res["fillers_emitted"])
        self.assertIn("Stale filler", res["dropped_stale_fillers"])

    def test_real_wav_stereo_forensics_grey_zone_and_erle_red_light(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            grey_path = Path(tmp) / "grey.json"
            stereo, sr, pre_aec, windows, sources = build_real_wav_stereo_call(include_grey_zone=True)
            rep = audit_samples(
                stereo,
                sr,
                DEMO_USAGE,
                1.0,
                solo_windows_ms=windows,
                pre_aec_echo=pre_aec,
                grey_zone_out=grey_path,
                sources=sources,
            )
            self.assertTrue(rep["passed"])
            self.assertGreaterEqual(rep["erle_db"], 20.0)
            self.assertEqual(rep["grey_zone_count"], 1)
            self.assertTrue(grey_path.is_file())
            grey_json = json.loads(grey_path.read_text(encoding="utf-8"))
            self.assertEqual(grey_json["count"], 1)

        # ERLE < 20 dB red-light block
        bad_stereo, sr, bad_pre, windows, sources = build_real_wav_stereo_call(echo_residual_gain=0.10)
        bad_rep = audit_samples(
            bad_stereo, sr, DEMO_USAGE, 1.0, solo_windows_ms=windows, pre_aec_echo=bad_pre, sources=sources
        )
        self.assertFalse(bad_rep["passed"])
        self.assertFalse(bad_rep["gates"]["aec"])
        self.assertLess(bad_rep["erle_db"], 20.0)
        self.assertFalse(handoff_gate([1000, 4000], [1200, 6520])["passed"])

    def test_cli_cpu_offline_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_cpu_offline(Path(tmp))
            self.assertTrue(report["overall_passed"])

    def test_conftest_resolves_audio_pack_v2_recursively(self) -> None:
        audio_root = workshops.conftest.resolve_audio_root()
        self.assertEqual(audio_root, REPO_ROOT / "assets" / "audio" / "v2")
        self.assertEqual(len(workshops.conftest.list_all_wavs()), 23)

        hero = workshops.conftest.resolve_wav("hero_zh_cafe_clean_3200ms.wav")
        estop = workshops.conftest.resolve_wav("estop_urgent_zh.wav")
        self.assertEqual(hero, REPO_ROOT / "assets" / "audio" / "v2" / "hero" / "hero_zh_cafe_clean_3200ms.wav")
        self.assertEqual(estop, REPO_ROOT / "assets" / "audio" / "v2" / "scenes" / "estop_urgent_zh.wav")
        self.assertTrue(hero.is_file())
        self.assertTrue(estop.is_file())


if __name__ == "__main__":
    unittest.main()
