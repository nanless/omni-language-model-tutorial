"""Independent small cases for the bilingual explanations in chapters 4, 11 and 16."""
import math
import unittest

import numpy as np

from codes.chapters.ch04.core.attention_kv_cache import gated_deltanet_step
from codes.chapters.ch11.core.duplex_state_machine import personaplex_440hz_sentinel_separation
from codes.chapters.ch16.core.continuous_ar_vae import melle_composite_loss


class ExampleBoundaries(unittest.TestCase):
    def test_partial_overwrite_does_not_protect_orthogonal_value_from_decay(self):
        arguments = dict(state_prev=[[2., 5.]], k_t=[1., 0.], v_t=[3.], q_t=[1., 0.])
        partial = gated_deltanet_step(**arguments, alpha_t=.9, beta_t=.7)
        np.testing.assert_allclose(partial['state'], [[.27 * 2 + .7 * 3, .9 * 5]])
        full = gated_deltanet_step(**arguments, alpha_t=1., beta_t=1.)
        np.testing.assert_allclose(full['state'], [[3., 5.]])

    def test_440hz_toy_gate_uses_rms_and_concentration(self):
        result = personaplex_440hz_sentinel_separation(seed=912)
        # The sine RMS is above the saturation point. More than 99.999%
        # of the power lies in the band, so the score rounds to -7.4.
        self.assertGreater(result['sentinel_440hz_concentration'], .99999)
        self.assertAlmostEqual(result['premature_speak_prob_440hz'], 1 / (1 + math.exp(7.4)), places=6)
        # For the Gaussian background, use only the documented RNG seed and
        # concentration to reconstruct the gate score independently.
        noise = np.random.default_rng(912).standard_normal(5120) * .003
        rms = math.sqrt(sum(x*x for x in noise) / len(noise))
        self.assertLess(rms, .15)
        score = 1.8 - 4 * rms / .15 - 5.2 * .003730
        self.assertAlmostEqual(result['premature_speak_prob_silence'], 1 / (1 + math.exp(-score)), delta=1e-6)

    def test_zero_target_and_distinct_flux_argument(self):
        zeros = np.zeros((2, 1))
        # The prior centre equals the origin for both frames.
        base = melle_composite_loss(zeros, zeros, zeros, zeros, zeros)
        self.assertEqual(base['l_kl'], 0.)
        # Only the second mean differs, contributing (2^2 / 2) / 2
        # to the mean KL. There is just one transition.
        for last_pre in (3., 7.):
            actual = melle_composite_loss(zeros, [[0.], [last_pre]], zeros, [[0.], [2.]], zeros)
            self.assertEqual(actual['l_kl'], 1.)
            self.assertEqual(actual['l_flux'], -2.)
