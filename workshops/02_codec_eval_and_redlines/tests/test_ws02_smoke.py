"""Smoke tests for Workshop 2 (compatible with both unittest and pytest)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws02.acoustic_probes import run_real_wav_acoustic_probes  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
