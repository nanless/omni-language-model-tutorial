"""Exercise the distinction between missing measurements and rejected systems."""
import unittest

from codes.chapters.ch05.chapter05_experiments import _run_e05_05
from codes.chapters.ch14.chapter14_experiments import run_all_experiments
from codes.chapters.ch14.core.license_and_selection import (
    build_selection_scenarios,
    pareto_frontier_select,
)


class ProtocolTests(unittest.TestCase):
    def test_table_three_rows_and_separate_june_card(self):
        output = _run_e05_05()
        self.assertEqual([r["name"] for r in output["legacy_8set"]], [
            "Canary-Qwen-2.5B", "Granite-Speech-3.3-8B", "Phi-4-Multimodal-Instruct",
            "Parakeet-TDT-0.6B-v2", "Parakeet-TDT-0.6B-v3", "Whisper-large-v3",
        ])
        self.assertEqual([(r["wer"], r["rtfx"]) for r in output["legacy_8set"]], [
            (5.63, 418.28), (5.74, 145.42), (6.02, 151.1),
            (6.05, 3386.02), (6.32, 3332.74), (7.44, 145.51),
        ])
        self.assertEqual(output["pareto_frontier_with_rtfx"], ["Canary-Qwen-2.5B", "Parakeet-TDT-0.6B-v2"])
        rates = [9.26, 9.88, 7.25, 1.24, 2.92, 2.58, 5.99]
        self.assertEqual(output["separate_7set"]["hf_2026_06_26_avg7_wer_pct"], round(sum(rates) / 7, 2))

    def test_legacy_and_wer_only(self):
        s = build_selection_scenarios()["S4_private_enterprise_meeting_asr"]
        name = "Qwen3-ASR-1.7B+Pyannote-MIT"
        qwen = next(c for c in s["candidates"] if c["name"] == name)
        self.assertIsNone(qwen["open_asr_wer"])
        self.assertEqual(qwen["hf_2026_06_26_avg7_wer_pct"], 5.59)

        def frontier(obj):
            return pareto_frontier_select(s["candidates"], s["constraints"], obj)

        result = frontier(s["objectives"])
        self.assertEqual(result["n_feasible"], 3)
        self.assertEqual(result["n_rejected"], 2)
        self.assertEqual(result["pending_constraints"], {name: ["open_asr_wer"]})
        self.assertEqual(result["pending_measurements"], {name: ["open_asr_wer", "rtfx"]})
        self.assertEqual(result["pareto_names"], [
            "Canary-Qwen-2.5B+Pyannote-MIT", "Parakeet-TDT-0.6B-v2+Pyannote-MIT",
        ])
        wer_only = frontier([("open_asr_wer", "min")])
        self.assertEqual(wer_only["pending_measurements"], {name: ["open_asr_wer"]})
        self.assertEqual(wer_only["pareto_names"], ["Canary-Qwen-2.5B+Pyannote-MIT"])
        # An artificial throughput cannot replace the missing hard constraint.
        qwen["rtfx"] = 10000
        self.assertNotIn(name, frontier([("rtfx", "max")])["pareto_names"])
        # After measurement of WER alone, the system can only enter the single-objective comparison.
        qwen.update(open_asr_wer=5.0, rtfx=None)
        self.assertEqual(frontier([("open_asr_wer", "min")])["pareto_names"], [name])
        dual = frontier(s["objectives"])
        self.assertEqual(dual["pending_measurements"], {name: ["rtfx"]})
        self.assertEqual(dual["n_pending_constraints"], 0)
        # A known disqualifying condition takes precedence over a missing measurement.
        qwen.update(open_asr_wer=None, on_prem=False)
        self.assertEqual(frontier(s["objectives"])["n_rejected"], 3)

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
