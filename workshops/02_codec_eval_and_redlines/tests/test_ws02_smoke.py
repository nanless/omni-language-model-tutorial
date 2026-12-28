"""Smoke tests for Workshop 2 (compatible with both unittest and pytest)."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws02.acoustic_probes import compute_si_sdr_db, run_real_wav_acoustic_probes  # noqa: E402
from ws02.diarization_and_ar01 import (  # noqa: E402
    compute_cpwer_hungarian,
    compute_der_decomposition,
    evaluate_ar01_audio_blind_gate,
)
from ws02.mer_normalizer import PinnedBilingualNormalizer, evaluate_bilingual_corpus  # noqa: E402
from ws02.redlines_ci import audit_metrics_file, four_red_lines_audit  # noqa: E402
from ws02.run_eval_suite import run_eval_suite  # noqa: E402


class TestWorkshop02CodecEvalAndRedlines(unittest.TestCase):
    def test_pinned_bilingual_normalizer_and_diff(self) -> None:
        norm = PinnedBilingualNormalizer()
        res = evaluate_bilingual_corpus(
            [
                ("请帮我查一下 order 42 的状态，don't delay！", "请帮我查一下 older 42 的装态, do not delay"),
                ("开启 prefix cache 降低延迟。", "开启 pre fix cache 降低延迟"),
            ],
            norm,
        )
        self.assertTrue(res["pinned_normalizer"])
        self.assertGreater(res["mer"], 0.1)
        self.assertIsNotNone(res["cer"])
        self.assertIsNotNone(res["wer"])
        ops = [d["op"] for d in res["utterances"][0]["mer_diff"]]
        self.assertIn("SUB", ops)

    def test_real_wav_acoustic_probes_fp16_vs_int4(self) -> None:
        probes = run_real_wav_acoustic_probes()
        fp16 = probes["fp16_baseline"]
        fp8 = probes["fp8_thinker_fp16_vocoder"]
        int4 = probes["int4_vocoder_narrowband"]

        self.assertLess(fp8["tone_probe"]["f0_rmse_cents"], 50.0)
        self.assertGreaterEqual(fp8["fricative_probe"]["fricative_keep"], 0.90)
        self.assertLessEqual(fp16["si_sdr_db"] - fp8["si_sdr_db"], 1.5)
        # Harsh INT4 + narrowband destroys 4-8 kHz fricatives and drops SI-SDR sharply
        self.assertLess(int4["fricative_probe"]["fricative_keep"], 0.50)
        self.assertGreater(fp16["si_sdr_db"] - int4["si_sdr_db"], 3.0)

    def test_measured_json_drives_four_red_lines_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_eval_suite(output_dir=Path(tmp))
            self.assertTrue(report["overall_passed"])
            measured_file = Path(report["measured_json"])
            self.assertTrue(measured_file.is_file())
            reloaded = audit_metrics_file(measured_file)
            self.assertTrue(reloaded["results"][0]["approved"])
            self.assertFalse(reloaded["results"][1]["approved"])
            self.assertFalse(reloaded["results"][1]["gates"]["rl4_artifact_probes"])
            self.assertFalse(reloaded["results"][1]["gates"]["gate5_compliance"])

            # Verify fail-closed rejection on mer_pct vs retention.sft_mer mismatch
            raw = json.loads(measured_file.read_text(encoding="utf-8"))
            tampered = dict(raw["candidates"][0], mer_pct=5.0)
            self.assertFalse(four_red_lines_audit(tampered)["approved"])

    def test_ar01_audio_blind_counterfactual_gate(self) -> None:
        # WS02-04: True audio-grounded listener (0.85 -> 0.25, delta=+0.60) passes
        grounded = evaluate_ar01_audio_blind_gate(0.85, 0.25)
        self.assertTrue(grounded["passed"])
        self.assertAlmostEqual(grounded["counterfactual_delta"], 0.60, places=9)

        # Text-shortcut audio-blind model (0.82 -> 0.78, delta=+0.04 < 0.15) fail-closed rejected
        blind = evaluate_ar01_audio_blind_gate(0.82, 0.78)
        self.assertFalse(blind["passed"])
        self.assertAlmostEqual(blind["counterfactual_delta"], 0.04, places=9)
        self.assertEqual(blind["reason"], "text_shortcut_audio_blind")

        # Independent mathematical oracle: SI-SDR must be strictly scale-invariant under 10x gain (< 1e-12)
        rng = np.random.default_rng(2026)
        ref = rng.normal(0.0, 0.3, size=4096)
        est = ref + rng.normal(0.0, 0.05, size=4096)
        sdr_1x = compute_si_sdr_db(ref, est)
        sdr_10x = compute_si_sdr_db(ref, 10.0 * est)
        self.assertLess(abs(sdr_10x - sdr_1x), 1e-12)

    def test_cpwer_hungarian_and_der_exact_decomposition(self) -> None:
        # WS02-05a: 2-speaker label-swapped streams, 1 substitution per speaker across 8 ref words -> cpWER = 2/8 = 0.25
        ref_spk = {
            "spk_A": ["turn", "on", "kitchen", "light"],
            "spk_B": ["set", "timer", "five", "minutes"],
        }
        hyp_spk = {
            "hyp_0": ["set", "timer", "nine", "minutes"],
            "hyp_1": ["turn", "off", "kitchen", "light"],
        }
        res_cp = compute_cpwer_hungarian(ref_spk, hyp_spk)
        self.assertEqual(res_cp["min_edits"], 2)
        self.assertEqual(res_cp["total_ref_words"], 8)
        self.assertAlmostEqual(res_cp["cpwer"], 0.25, places=12)
        self.assertEqual(res_cp["speaker_mapping"], {"spk_A": "hyp_1", "spk_B": "hyp_0"})

        # Independent brute-force permutation cross-check (non-circular)
        ref_list = [ref_spk["spk_A"], ref_spk["spk_B"]]
        hyp_list = [hyp_spk["hyp_0"], hyp_spk["hyp_1"]]
        brute_edits = min(
            sum(
                sum(a != b for a, b in zip(ref_list[i], hyp_list[perm[i]]))
                for i in range(2)
            )
            for perm in itertools.permutations(range(2))
        )
        self.assertEqual(res_cp["min_edits"], brute_edits)

        # WS02-05b: 4x 1 s reference segments -> exact MS=1.0, FA=1.0, SC=1.0, DER=3/4=0.75
        ref_segs = [
            (0.0, 1.0, "S1"),
            (1.0, 2.0, "S2"),
            (2.0, 3.0, "S1"),
            (3.0, 4.0, "S2"),
        ]
        hyp_segs = [
            (0.0, 1.0, "H1"),  # matches S1 -> correct
            (1.0, 2.0, "H2"),  # matches S2 -> correct
            # [2.0, 3.0) missed S1 -> MS = 1.0 s
            (3.0, 4.0, "H1"),  # confuses S2 as H1 -> SC = 1.0 s
            (4.0, 5.0, "H2"),  # spurious speech -> FA = 1.0 s
        ]
        der = compute_der_decomposition(ref_segs, hyp_segs)
        self.assertAlmostEqual(der["ref_speech_s"], 4.0, places=12)
        self.assertAlmostEqual(der["MS"], 1.0, places=12)
        self.assertAlmostEqual(der["FA"], 1.0, places=12)
        self.assertAlmostEqual(der["SC"], 1.0, places=12)
        self.assertAlmostEqual(der["DER"], 0.75, places=12)
        self.assertAlmostEqual((der["MS"] + der["FA"] + der["SC"]) / der["ref_speech_s"], der["DER"], places=12)


if __name__ == "__main__":
    unittest.main()
