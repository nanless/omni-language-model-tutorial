"""Independent unit tests for Chapter 0 zero-GPU math core, quickstart, and E00-01..08."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

from codes.chapters.ch00.chapter00_exercises import run_all_exercises
from codes.chapters.ch00.io_contracts import strict_json_loads, write_json_report
from codes.chapters.ch00.upstream import fetch_upstreams
from codes.chapters.ch00.core.math_foundations import (
    cfg_velocity,
    conv1d_receptive_field,
    cross_entropy,
    ctc_forward_logprob,
    delay_pattern_schedule,
    fsq_quantize,
    gqa_attention,
    istft_1d,
    kl_divergence,
    kv_cache_bytes,
    ot_cfm_euler_1d,
    pcm_sqnr_db,
    rope_1d,
    rvq_encode_decode,
    scaled_dot_product_attention,
    stable_softmax,
    stft_1d,
    tmrope_3d_position_ids,
)
from codes.chapters.ch00.quickstart_demo import run_quickstart


class TestChapter00Core(unittest.TestCase):
    def test_sqnr_and_softmax_invariance(self):
        self.assertAlmostEqual(pcm_sqnr_db(16), 98.090511, places=4)
        logits = np.array([1.5, -0.5, 0.25])
        p1 = stable_softmax(logits)
        p2 = stable_softmax(logits + 1e5)
        self.assertAlmostEqual(float(np.sum(p1)), 1.0, places=12)
        self.assertLess(float(np.max(np.abs(p1 - p2))), 1e-12)
        with self.assertRaises(ValueError):
            stable_softmax(np.array([1.0 + 1.0j, 2.0]))

    def test_kl_nonnegativity_and_ce(self):
        p = np.array([0.7, 0.3])
        self.assertAlmostEqual(kl_divergence(p, p), 0.0, places=12)
        self.assertGreater(kl_divergence(p, np.array([0.5, 0.5])), 0.0)
        self.assertAlmostEqual(cross_entropy(np.array([0.0, 0.0]), 0), math.log(2.0), places=12)
        self.assertAlmostEqual(cross_entropy([1e16, 1e16], 0), math.log(2))
        self.assertAlmostEqual(kl_divergence([1, 0], [1e-320, 1]), -math.log(1e-320))
        with self.assertRaises(ValueError):
            cross_entropy([0, math.nan], 0)

    def test_stft_istft_cola_identity(self):
        n = 400 + 10 * 160
        x = np.sin(2.0 * np.pi * 310.0 * np.arange(n) / 16000.0)
        spec = stft_1d(x, n_fft=400, hop_length=160)
        rec = istft_1d(spec, hop_length=160, length=n)
        self.assertLess(float(np.max(np.abs(x[400:-400] - rec[400:-400]))), 1e-13)

    def test_receptive_field_known_architectures(self):
        # wav2vec 2.0 exact feature extractor: stride=320, RF=400
        w2v = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
        self.assertEqual(conv1d_receptive_field(w2v), (320, 400))
        # Mimi 25 Hz 10-layer SEANet pre-attention chain: S=960, RF=4280 samples (178.33 ms) + post-attn s=2 -> 1920
        mimi_seanet = [
            (7, 1, 1),
            (3, 1, 1), (8, 4, 1),
            (3, 1, 1), (10, 5, 1),
            (3, 1, 1), (12, 6, 1),
            (3, 1, 1), (16, 8, 1),
            (3, 1, 1),
        ]
        self.assertEqual(conv1d_receptive_field(mimi_seanet), (960, 4280))
        self.assertEqual(conv1d_receptive_field(mimi_seanet)[0] * 2, 1920)

    def test_attention_causal_and_gqa_and_kv_bytes(self):
        q = np.eye(3)
        k = np.eye(3)
        v = np.array([[1.0], [2.0], [3.0]])
        out, w = scaled_dot_product_attention(q, k, v, causal=True)
        self.assertAlmostEqual(float(w[0, 1]), 0.0, places=12)
        self.assertAlmostEqual(float(w[0, 2]), 0.0, places=12)
        self.assertAlmostEqual(float(out[0, 0]), 1.0, places=12)
        gqa = gqa_attention(np.ones((4, 2, 2)), np.ones((2, 2, 2)), np.ones((2, 2, 2)), causal=True)
        self.assertEqual(gqa.shape, (4, 2, 2))
        self.assertEqual(kv_cache_bytes(32, 8, 128, 4096, batch_size=1, bytes_per_elem=2), 512 * 1024 * 1024)

    def test_rope_relative_invariance_and_tmrope(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal(8)
        b = rng.standard_normal(8)
        self.assertAlmostEqual(float(np.dot(rope_1d(a, 2), rope_1d(b, 9))),
                               float(np.dot(rope_1d(a, 15), rope_1d(b, 22))), places=12)
        aud, vid = tmrope_3d_position_ids(2.0, audio_hz=25.0, video_fps=2.0, tick_ms=40.0)
        self.assertEqual(aud.size, 50)
        self.assertEqual(vid.tolist(), [0, 12, 25, 38])

    def test_rvq_fsq_ctc_delay_and_ot_cfm(self):
        z = np.array([[1.0, 0.0], [0.0, 1.0]])
        cb = np.array([[1.0, 0.0], [0.0, 1.0]])
        idx, rec = rvq_encode_decode(z, [cb])
        self.assertEqual(idx[:, 0].tolist(), [0, 1])
        self.assertAlmostEqual(float(np.max(np.abs(z - rec))), 0.0, places=12)

        ids, _ = fsq_quantize(np.array([[0.0, 0.0, 0.0]]), levels=[3, 3, 3])
        self.assertEqual(int(ids[0]), 13)
        # Even-level FSQ must populate all 4 bins {-1.5, -0.5, +0.5, +1.5}
        even_z = np.array([[-3.0], [-0.4], [0.4], [3.0]])
        even_ids, _ = fsq_quantize(even_z, levels=[4])
        self.assertEqual(even_ids.tolist(), [0, 1, 2, 3])
        # NeuCodec 8D FSQ [4]*8 -> 4^8 = 65536 codes (min=0, max=65535); 6D input must fail
        neu_ids, neu_q = fsq_quantize(np.array([[-5.0] * 8, [5.0] * 8]), levels=[4] * 8)
        self.assertEqual(neu_ids.tolist(), [0, 65535])
        self.assertEqual(neu_q.shape, (2, 8))
        with self.assertRaises(ValueError):
            fsq_quantize(np.zeros((1, 6)), levels=[4] * 8)

        # Brute-force check for CTC target [1] over T=3 frames
        probs = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]])
        dp = math.exp(ctc_forward_logprob(np.log(probs), [1], blank=0))
        exact = 1.0 - 0.5 * 0.4 * 0.7 - 0.5 * 0.4 * 0.3
        self.assertAlmostEqual(dp, exact, places=12)

        grid = delay_pattern_schedule(4, 4)
        self.assertEqual(grid.shape, (7, 4))
        self.assertEqual(grid[3].tolist(), [3, 2, 1, 0])

        self.assertAlmostEqual(float(ot_cfm_euler_1d(-2.0, 4.0, n_steps=1)[-1]), 4.0, places=12)
        self.assertAlmostEqual(float(cfg_velocity(np.array([2.0]), np.array([0.5]), 1.0)[0]), 2.0, places=12)

    def test_quickstart_monotonic_rvq_and_latency(self):
        res = run_quickstart(seed=2026)
        snrs = [row["mel_snr_db"] for row in res["rvq_rows"]]
        self.assertEqual(len(snrs), 4)
        self.assertTrue(all(snrs[i] < snrs[i + 1] for i in range(len(snrs) - 1)))
        self.assertEqual(res["total_cascaded_ms"], 1150.0)
        self.assertEqual(res["total_duplex_ms"], 320.0)

    def test_all_8_ch00_exercises(self):
        res = run_all_exercises()
        self.assertEqual(len(res), 8)
        self.assertLess(res["E00-04"]["interior_max_err"], 1e-13)
        self.assertGreaterEqual(res["E00-04"]["zero_overlap_max_err"], 0.5)  # seam half-amplitude loss is exactly 0.5
        self.assertAlmostEqual(res["E00-02"]["ce_t1_nats"], 0.065884, places=5)
        self.assertAlmostEqual(res["E00-02"]["ce_t2_nats"], 0.306356, places=5)
        self.assertEqual(res["E00-02"]["shift_err"], 0.0)
        self.assertEqual(res["E00-06"]["cum_stride_samples"], 512)
        self.assertEqual(res["E00-06"]["receptive_field_samples"], 1104)
        self.assertEqual(res["E00-07"]["mimi_seanet_stride"], 960)
        self.assertEqual(res["E00-07"]["mimi_rf_samples"], 4280)
        self.assertLess(res["E00-08"]["rope_shift_err"], 1e-14)
        # The two signed plane contributions catch a shared rotation-sign error.
        expected = (-2.5 * math.cos(3) + 2.5 * math.sin(3)
                    - 1.5 * math.cos(0.03) + 2 * math.sin(0.03))
        self.assertAlmostEqual(res["E00-08"]["rope_dot"], expected, places=11)
        self.assertAlmostEqual(res["E00-02"]["ppl_t2"], 1 + math.exp(-1.5) + math.exp(-2), places=6)
        self.assertTrue(res["E00-02"]["fp16_sum_overflow"])
        self.assertEqual(res["E00-02"]["fp32_sum"], 70000)
        np.testing.assert_array_equal(stable_softmax(np.array([2, 2, 1]), temperature=1e-5),
                                      [0.5, 0.5, 0])
        # Periodic Hann is sin²(πm/N). Enumerate shifted supports, independently of FFT.
        envelope = [sum(math.sin(math.pi * m / 400)**4 for m in range(n, 400, 160))
                    for n in range(160)]
        self.assertAlmostEqual(res["E00-04"]["min_w2_h160"], min(envelope), places=12)
        self.assertAlmostEqual(res["E00-04"]["max_w2_h160"], max(envelope), places=12)
        self.assertEqual(res["E00-04"]["min_w2_h400"], 0)
        self.assertAlmostEqual(res["E00-04"]["zero_overlap_max_err"], 0.5, places=12)

    def test_p0_p1_regressions_io_lf_fsq_softmax_istft(self):
        # P1-01: write_json_report must force LF newlines via os.fdopen(..., newline="\n")
        seen_newlines: list[object] = []
        real_fdopen = os.fdopen

        def _spy_fdopen(*args, **kwargs):
            seen_newlines.append(kwargs.get("newline"))
            return real_fdopen(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "report.json"
            with mock.patch("codes.chapters.ch00.io_contracts.os.fdopen", side_effect=_spy_fdopen):
                write_json_report(out_path, {"a": 1, "b": [2, 3]})
            raw = out_path.read_bytes()
            self.assertNotIn(b"\r\n", raw)
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual(seen_newlines, ["\n"])

        # P0-02: fsq_quantize validates levels >= 2 and LFQ (L=2) maps cleanly to {-1.0, +1.0}
        ids_lfq, q_lfq = fsq_quantize(np.array([[-3.0, 3.0], [2.5, -2.5]]), levels=[2, 2])
        self.assertEqual(ids_lfq.tolist(), [1, 2])
        self.assertTrue(np.allclose(q_lfq, np.array([[-1.0, 1.0], [1.0, -1.0]]), atol=1e-15))
        for bad_levels in ([1], [3, 1], [0], [-2], [], [2.5], [True]):
            with self.assertRaises(ValueError):
                fsq_quantize(np.zeros((1, max(1, len(bad_levels)))), levels=bad_levels)  # type: ignore[arg-type]

        # P1-02: stable_softmax subtracts max BEFORE dividing by tiny temperature (no NaN)
        p_tiny = stable_softmax(np.array([1.0, 2.5, 2.5, -3.0]), temperature=1e-310)
        self.assertTrue(np.all(np.isfinite(p_tiny)))
        self.assertTrue(np.allclose(p_tiny, np.array([0.0, 0.5, 0.5, 0.0]), atol=1e-15))

        # P1-03: istft_1d pads or trims strictly to requested length
        x_1600 = np.sin(2.0 * np.pi * 440.0 * np.arange(1600) / 16000.0)
        spec_1600 = stft_1d(x_1600, n_fft=400, hop_length=160)
        rec_pad = istft_1d(spec_1600, hop_length=160, length=1600)
        rec_trim = istft_1d(spec_1600, hop_length=160, length=1000)
        self.assertEqual(rec_pad.shape, (1600,))
        self.assertEqual(rec_trim.shape, (1000,))
        self.assertTrue(np.all(rec_pad[1520:] == 0.0))


class TestFetchUpstreamsStrongCopyleft(unittest.TestCase):
    """Unit tests for the strong_copyleft license tier in fetch_upstreams.py."""

    @staticmethod
    def _synthetic_copyleft_entry(
        *,
        fetch_enabled: bool = False,
        fetch_status: str = "pinned",
        commit_sha: str | None = "a" * 40,
    ) -> dict[str, object]:
        return {
            "id": "C9-99",
            "category": "Cat 2 - TTS & Voice Conversion",
            "name": "Plachtaa/seed-vc",
            "org": "Plachtaa",
            "url": "https://github.com/Plachtaa/seed-vc",
            "code_license": "GPL-3.0",
            "weight_license": "GPL-3.0",
            "license_tier": "strong_copyleft",
            "fetch_status": fetch_status,
            "fetch_enabled": fetch_enabled,
            "commit_sha": commit_sha,
            "commit_verified_date": "2026-12-15",
            "entrypoints": ["README.md"],
            "source_paths": ["modules/"],
        }

    def test_strong_copyleft_tier_validation(self):
        self.assertIn("strong_copyleft", fetch_upstreams.VALID_LICENSE_TIERS)
        ok_entry = self._synthetic_copyleft_entry(fetch_enabled=False)
        self.assertEqual(fetch_upstreams.validate_entry(ok_entry), [])

        bad_entry = self._synthetic_copyleft_entry(fetch_enabled=True)
        errors = fetch_upstreams.validate_entry(bad_entry)
        self.assertTrue(
            any("strong_copyleft" in err and "fetch_enabled=true" in err for err in errors),
            f"Expected strong_copyleft fetch_enabled rejection, got {errors}",
        )

    def test_strong_copyleft_fetch_policy_and_cli(self):
        entry = self._synthetic_copyleft_entry(fetch_enabled=False)

        # Refused by default and NOT unlocked by --allow-non-commercial
        refusal_default = fetch_upstreams.check_fetch_policy(entry)
        self.assertIsNotNone(refusal_default)
        self.assertIn("REFUSED", refusal_default)
        self.assertIn("--allow-copyleft", refusal_default)

        refusal_nc_only = fetch_upstreams.check_fetch_policy(entry, allow_non_commercial=True)
        self.assertIsNotNone(refusal_nc_only)
        self.assertIn("--allow-copyleft", refusal_nc_only)

        # fetch_entry must refuse without allow_copyleft=True
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, r"REFUSED.*--allow-copyleft"):
                fetch_upstreams.fetch_entry(entry, Path(td), allow_non_commercial=True)

        # Explicitly unlocked ONLY with allow_copyleft=True
        self.assertIsNone(fetch_upstreams.check_fetch_policy(entry, allow_copyleft=True))

        # Unverified strong_copyleft entry remains refused even with allow_copyleft=True
        unver_entry = self._synthetic_copyleft_entry(
            fetch_enabled=False, fetch_status="unverified_upstream", commit_sha=None
        )
        refusal_unver = fetch_upstreams.check_fetch_policy(unver_entry, allow_copyleft=True)
        self.assertIsNotNone(refusal_unver)
        self.assertIn("unverified_upstream", refusal_unver)

        # Closed API remains refused even when both opt-in flags are True
        closed_entry = {
            "id": "API-99",
            "name": "Closed API",
            "license_tier": "closed_api_metadata_only",
            "fetch_status": "metadata_only",
            "fetch_enabled": False,
            "commit_sha": None,
            "url": "https://example.org/closed",
        }
        refusal_closed = fetch_upstreams.check_fetch_policy(
            closed_entry, allow_non_commercial=True, allow_copyleft=True
        )
        self.assertIsNotNone(refusal_closed)
        self.assertIn("REFUSED", refusal_closed)

        # CLI argument parser & report summary tier counter
        args = fetch_upstreams.parse_args(["--dry-run", "--tier", "strong_copyleft", "--allow-copyleft"])
        self.assertEqual(args.tier, "strong_copyleft")
        self.assertTrue(args.allow_copyleft)

        # Subprocess CLI verification: --verify passes and --dry-run --tier strong_copyleft refuses
        script = Path(fetch_upstreams.__file__).resolve()
        proc_verify = subprocess.run(
            [sys.executable, str(script), "--verify"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc_verify.returncode, 0, msg=proc_verify.stderr)
        summary = strict_json_loads(proc_verify.stdout)
        self.assertIn("strong_copyleft", summary["license_tiers"])

        proc_refuse = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--tier", "strong_copyleft"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc_refuse.returncode, 2)
        self.assertIn("REFUSED", proc_refuse.stderr)
        self.assertIn("--allow-copyleft", proc_refuse.stderr)

        proc_opt_in = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--tier", "strong_copyleft", "--allow-copyleft"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc_opt_in.returncode, 0, msg=proc_opt_in.stderr)

    def test_first_omni_lab_frame_buffer_and_nola_boundary(self):
        from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

        res_50 = run_first_omni_lab(pool=2, quiet=True)
        self.assertAlmostEqual(res_50["token_rate_hz"], 50.0, places=6)
        self.assertAlmostEqual(res_50["frame_buf_ms"], 20.0, places=6)
        self.assertTrue(all(st["frame_buf_ms"] == 20.0 for st in res_50["stages"]))

        res_125 = run_first_omni_lab(pool=8, quiet=True)
        self.assertAlmostEqual(res_125["token_rate_hz"], 12.5, places=6)
        self.assertAlmostEqual(res_125["frame_buf_ms"], 80.0, places=6)
        self.assertTrue(all(st["frame_buf_ms"] == 80.0 for st in res_125["stages"]))

        # Verify NOLA vs zero-overlap breakdown on periodic Hann STFT/WOLA (P0-08)
        n = 400 + 8 * 400
        x = np.sin(2.0 * np.pi * 440.0 * np.arange(n) / 16000.0) + 0.5 * np.cos(
            2.0 * np.pi * 1000.0 * np.arange(n) / 16000.0
        )
        for hop_ok in (160, 250):
            rec_ok = istft_1d(stft_1d(x, n_fft=400, hop_length=hop_ok), hop_length=hop_ok, length=n)
            self.assertLess(float(np.max(np.abs(x[400:-400] - rec_ok[400:-400]))), 1e-13)
        rec_zero_ov = istft_1d(stft_1d(x, n_fft=400, hop_length=400), hop_length=400, length=n)
        self.assertGreater(float(np.max(np.abs(x[400:-400] - rec_zero_ov[400:-400]))), 0.1)


if __name__ == "__main__":
    unittest.main()
