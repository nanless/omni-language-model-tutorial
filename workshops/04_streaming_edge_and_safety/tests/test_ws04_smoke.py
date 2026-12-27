"""Smoke tests for Workshop 4 (compatible with both unittest and pytest)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws04.av_estop_guard import check_av_lipsync_gate, evaluate_factory_voice_estop  # noqa: E402
from ws04.run_edge_gate import run_cpu_offline  # noqa: E402
from ws04.spoof_and_privacy import run_mcadams_privacy_tradeoff, run_partial_spoof_localization  # noqa: E402
from ws04.streaming_rtf_bench import benchmark_streaming_hop_rtf, compute_kv_fp8_vram_ledger  # noqa: E402
from ws04.watermark_stress import run_watermark_stress_test  # noqa: E402


class TestWorkshop04StreamingEdgeAndSafety(unittest.TestCase):
    def test_streaming_rtf_and_kv_fp8_ledger(self) -> None:
        rtf = benchmark_streaming_hop_rtf()
        self.assertTrue(rtf["passed"])
        self.assertLess(rtf["rtf_hop"]["p95"], 0.70)
        self.assertLessEqual(rtf["ttfa_ms"]["p95"], 400.0)

        ledger = compute_kv_fp8_vram_ledger(vram_budget_gib=24.0)
        self.assertTrue(ledger["fp8"]["fits_budget"])
        self.assertGreater(ledger["fp8"]["max_concurrent_streams"], ledger["bf16"]["max_concurrent_streams"])
        self.assertEqual(ledger["fp8"]["vocoder_tail_dtype"], "FP16")

    def test_real_wav_watermark_and_4stage_rvq_laundering(self) -> None:
        wm = run_watermark_stress_test()
        self.assertTrue(wm["latent_outperforms_highband_under_rvq"])
        self.assertTrue(wm["latent_subband_qim"]["survived_rvq"])
        self.assertGreater(
            wm["spread_spectrum_highband"]["post_4stage_rvq_ber"],
            wm["latent_subband_qim"]["post_4stage_rvq_ber"],
        )

    def test_partial_spoof_and_mcadams_privacy_tradeoff(self) -> None:
        spoof = run_partial_spoof_localization()
        self.assertTrue(spoof["localized_ok"])
        self.assertGreaterEqual(spoof["iou"], 0.55)

        priv = run_mcadams_privacy_tradeoff()
        self.assertTrue(priv["tradeoff_verified"])

    def test_av_lipsync_and_factory_estop_clearance_guard(self) -> None:
        self.assertTrue(check_av_lipsync_gate([-40.0, 20.0])["itu_r_bt1359_pass"])
        self.assertFalse(check_av_lipsync_gate([-140.0, 55.0])["itu_r_bt1359_pass"])

        ok_stop = evaluate_factory_voice_estop()
        self.assertTrue(ok_stop["voice_estop_auxiliary_approved"])

        fail_clearance = evaluate_factory_voice_estop(conveyor_speed_m_s=2.4, kwd_asr_ms=260.0)
        self.assertFalse(fail_clearance["voice_estop_auxiliary_approved"])
        self.assertFalse(fail_clearance["gates"]["braking_within_clearance"])

        fail_no_hw = evaluate_factory_voice_estop(hardware_estop_iso13850_present=False)
        self.assertFalse(fail_no_hw["voice_estop_auxiliary_approved"])

    def test_cli_cpu_offline_runner(self) -> None:
        report = run_cpu_offline()
        self.assertTrue(report["overall_passed"])

    def test_audio_pack_v2_estop_and_hero_lookup(self) -> None:
        estop = workshops.conftest.resolve_wav("estop_urgent_zh.wav")
        hero = workshops.conftest.resolve_wav("hero_zh_cafe_clean_3200ms.wav")
        self.assertIn("assets/audio/v2/", estop.as_posix())
        self.assertIn("assets/audio/v2/", hero.as_posix())


if __name__ == "__main__":
    unittest.main()
