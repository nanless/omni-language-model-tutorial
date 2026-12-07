"""Independent unit tests for Chapter 0 zero-GPU math core, quickstart, and E00-01..16."""
from __future__ import annotations

import math
import unittest
import numpy as np

from codes.chapters.ch00.chapter00_exercises import run_all_exercises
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
        # Mimi stride chain: 4*5*6*8*2 = 1920
        mimi = [(8, 4, 1), (10, 5, 1), (12, 6, 1), (16, 8, 1), (4, 2, 1)]
        self.assertEqual(conv1d_receptive_field(mimi)[0], 1920)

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

    def test_all_16_ch00_exercises(self):
        res = run_all_exercises()
        self.assertEqual(len(res), 16)
        self.assertLess(res["E00-04"]["interior_max_err"], 1e-13)
        self.assertLess(res["E00-13"]["err"], 1e-12)


if __name__ == "__main__":
    unittest.main()
