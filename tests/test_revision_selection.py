"""Exercise the distinction between missing measurements and rejected systems."""
import unittest

from codes.chapters.ch14.chapter14_experiments import run_all_experiments
from codes.chapters.ch14.core.license_and_selection import (
    build_selection_scenarios,
    pareto_frontier_select,
)


class ProtocolTests(unittest.TestCase):
    def test_legacy_and_wer_only(self):
        s = build_selection_scenarios()["S4_private_enterprise_meeting_asr"]
        def frontier(obj):
            return pareto_frontier_select(s["candidates"], s["constraints"], obj)
        result = frontier(s["objectives"])
        self.assertEqual(result["n_feasible"], 4)
        self.assertEqual(result["pending_measurements"], {"Qwen3-ASR-1.7B+Pyannote-MIT": ["rtfx"]})
        self.assertEqual(result["pareto_names"], [
            "Canary-Qwen-2.5B+Pyannote-MIT", "Parakeet-TDT-0.6B-v2+Pyannote-MIT",
        ])
        self.assertEqual(frontier([("open_asr_wer", "min")])["pareto_names"],
                         ["Qwen3-ASR-1.7B+Pyannote-MIT"])

    def test_audio_first_packet_cutoff(self):
        s = build_selection_scenarios()["S3_studio_multilingual_tts"]
        self.assertEqual(s["candidates"][0]["ttfa_ms"], 97 + 4)
        for limit, count in [(100, 0), (101, 1), (200, 2)]:
            rules = dict(s["constraints"], max_ttfa_ms=limit)
            result = pareto_frontier_select(s["candidates"], rules, s["objectives"])
            self.assertEqual(result["n_pareto"], count)

    def test_pf_denominator(self):
        out = run_all_experiments()["E14-08"]
        self.assertAlmostEqual(out["macro_pf_pct"], 0.5133)
        self.assertIsNone(out["qwen25_omni_ts_to_pf_retention"])
