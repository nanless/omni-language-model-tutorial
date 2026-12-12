"""Independent numerical witnesses for Chapter 8."""
import math
import unittest

import numpy as np

from codes.chapters.ch08 import chapter08_experiments as lab
from codes.chapters.ch08.core.av_sync_sam_audio import estimate_av_desync_ms, si_sdr_db


class Chapter8Checks(unittest.TestCase):
    def test_inversion(self):
        results = lab._run_e08_02()
        for t, key in [(0.05, '005'), (0.5, '050')]:
            a, b = math.sin(t * math.pi/2), math.cos(t * math.pi/2)
            eps = ((0.7 - b * 0.201) / a - (0.7 - b * 0.2) / a) / 0.001
            vel = ((a * 0.7 - b * 0.201) - (a * 0.7 - b * 0.2)) / 0.001
            self.assertAlmostEqual(results['eps_pred_z1_amp_at_tau' + key], abs(eps), places=4)
            if t == 0.05:
                self.assertAlmostEqual(results['v_pred_z1_amp_at_tau005'], abs(vel), places=4)
                self.assertAlmostEqual(results['eps_to_v_gain_ratio_at_tau005'], eps / vel, places=4)

    def test_blind_inpainting(self):
        truth = np.ones((32, 6))
        for steps, expected in [(1, 1.0), (2, 0.75)]:
            result = lab._boundary_inpaint(truth, np.zeros_like(truth), steps, "euler")
            self.assertAlmostEqual(result["integration_rmse"], abs(expected - (1 - math.exp(-1))))
            changed = truth.copy()
            changed[10:22] = -5
            other = lab._boundary_inpaint(changed, np.zeros_like(truth), steps, "euler")
            np.testing.assert_array_equal(other["z_final"], result["z_final"])
            np.testing.assert_array_equal(other["z_final"][10:22], expected)
            self.assertEqual(other["unmasked_max_err"], 0)
            self.assertGreater(np.linalg.norm(other["z_final"] - changed), np.linalg.norm(result["z_final"] - truth))

    def test_repa_by_finite_differences(self):
        rng = np.random.default_rng(807)
        x, y, w = (rng.normal(size=s) for s in [(24, 10), (24, 8), (8, 10)])
        w *= .2
        y /= np.linalg.norm(y, axis=1, keepdims=True)

        def cosine(weights):
            z = x @ weights.swapaxes(-1, -2)
            return ((z*y).sum(-1) / np.linalg.norm(z, axis=-1)).mean(-1)

        trajectory = [cosine(w)]
        delta = np.eye(80).reshape(80, 8, 10) * 1e-6
        for _ in range(60):
            w += .5 * ((cosine(w+delta)-cosine(w-delta))/2e-6).reshape(8, 10)
            trajectory.append(cosine(w))
        changes = np.diff(trajectory)
        result = lab._run_e08_07()
        self.assertEqual(result["decrease_count"], np.count_nonzero(changes < 0))
        self.assertEqual(result["largest_drop_at_step"], 1 + np.argmin(changes))
        self.assertAlmostEqual(result["largest_drop"], -min(changes), places=6)
        self.assertAlmostEqual(result["final_mean_cosine"], trajectory[-1], places=4)

    def test_center_and_normalize(self):
        s, est = np.array([1., -1.]), np.array([2., 0.])
        self.assertEqual(np.dot(s, s), np.dot(est-s, est-s))
        self.assertAlmostEqual(10*math.log10(np.dot(s, s)/1e-12), 123.0103, 4)
        self.assertAlmostEqual(si_sdr_db(s, est), 120)
        self.assertEqual(si_sdr_db(s, np.ones(2)), -math.inf)
        with self.assertRaises(ValueError):
            si_sdr_db(np.ones(2), est)

    def test_signed_sync(self):
        visual, audio = np.zeros(1000), np.zeros(1000)
        visual[404] = audio[524] = 1.
        for x, y, expected in [(visual, audio, -120), (audio, visual, 120)]:
            result = estimate_av_desync_ms(x, y, 1000, sub_sample_parabolic=False)
            self.assertEqual(result["delta_av_ms"], expected)
            self.assertEqual(result["offset_ms"], -expected)
