"""Dialogue event denominators and explicit joint-state counterexamples."""
import itertools
import math
import unittest

import numpy as np

from codes.chapters.ch11 import chapter11_experiments as lab
from codes.chapters.ch11.core.duplex_state_machine import (
    pack_vap_state, unpack_vap_states, vap_projection_probabilities,
)
from codes.chapters.ch11.core.vad_eot_hangover import eot_timeout_summary


class Chapter11Checks(unittest.TestCase):
    def test_vap_state_numbering(self):
        for bits in itertools.product((0, 1), repeat=8):
            state = int("".join(map(str, reversed(bits))), 2)
            self.assertEqual(pack_vap_state(bits[:4], bits[4:]), state)
            u, s = unpack_vap_states(state)
            self.assertEqual(tuple(u)+tuple(s), bits)
            logits = np.full(256, -1000.)
            logits[state] = 0
            scores = vap_projection_probabilities(logits)
            gap = sum((bits[k]-bits[k+4]) * (k+1) for k in range(4))
            self.assertEqual(scores["p_hold_usr"], float(gap > 0))
            self.assertEqual(scores["p_shift_to_sys"], float(gap < 0))
        self.assertEqual(pack_vap_state([0, 1, 1, 1], [0]*4), 14)
        self.assertEqual(pack_vap_state([0]*4, [0, 1, 1, 1]), 224)
        self.assertEqual(pack_vap_state([0]*4, [1]*4), 240)
        self.assertEqual(pack_vap_state([0]*4, [1, 1, 1, 0]), 112)
        self.assertNotIn(1, [12, 13, 14, 15])  # first-bin only, outside the paper's hold subset

    def test_identical_marginals_different_joint_decisions(self):
        marginals = np.array([.32, .76, .88, .91, .08, .06, .05, .04])
        states = np.array([list(map(int, f"{k:08b}"[::-1])) for k in range(256)])
        independent = np.where(states, marginals, 1-marginals).prod(axis=1)
        # A common uniform draw must be below every active threshold and above every inactive one.
        upper = np.where(states, marginals, 1.).min(axis=1)
        lower = np.where(states, 0., marginals).max(axis=1)
        shared = np.maximum(upper - lower, 0)
        for dist, expected in [(independent, .993471), (shared, .87)]:
            np.testing.assert_allclose(dist@states, marginals)
            result = vap_projection_probabilities(np.log(np.maximum(dist, 1e-100)))
            self.assertAlmostEqual(result["p_hold_usr"], expected)

    def test_thresholds(self):
        result = lab._run_e09_03()
        self.assertEqual(result["eot_positive_count"], 200)
        self.assertEqual(result["eot_tp_count"], 182)
        self.assertEqual(result["eot_mean_positive_timeout_ms"], 269.69)
        self.assertEqual(result["eot_mean_tp_timeout_ms"], 261.19)
        empty = eot_timeout_summary([1, 1, 0], [False, False, True], [200, 400, 600])
        self.assertEqual(empty["eot_mean_positive_timeout_ms"], 300.)
        self.assertIsNone(empty["eot_mean_tp_timeout_ms"])

    def test_eviction(self):
        counts = lab._run_e09_11()["fifo_edge_counts"]
        for t in [63, 64, 78, 79]:
            self.assertEqual(counts[str(t)], len(set(range(16)).intersection(range(t-63, t+1))))
        self.assertEqual(((2048-300)/12.5, 2048/12.5), (139.84, 163.84))

    def test_first_exit_and_occupancy(self):
        # Uniformization at rate 5/s gives a Poisson(0.5) mixture of k-step probabilities.
        transition = np.array([[.1, .3, .6, 0], [.32, .6, 0, .08],
                               [.28, 0, .56, .16], [.04, .56, .4, 0]])
        occ = sum(math.exp(-.5)*.5**k/math.factorial(k)*np.linalg.matrix_power(transition, k)[0, 2]
                  for k in range(18))
        result = lab._run_e09_17()
        self.assertAlmostEqual(result["sys_only_at_100ms"], occ, 6)
        self.assertAlmostEqual(result["first_jump_silence_to_sys_by_100ms"], (1-math.exp(-.45))*2/3)
        self.assertAlmostEqual(result["silence_to_sys_competing_prob"], 2/3, 6)

    def test_silence_substitution_denominator(self):
        # Input activity and output equivalence are different measurements.
        records = [(True, (1, 2), (1, 2)), (False, (3,), (3,)), (True, (4,), (5,))]
        self.assertEqual(sum(actual == draft for _, actual, draft in records), 2)
        self.assertEqual(sum(not voiced for voiced, _, _ in records), 1)
