"""Boundary cases for the six Appendix C sections, independent of plot and CLI rounding."""
import math
from itertools import product
import unittest

import numpy as np

from codes.chapters.appendix_c import verify_gate3 as gate


class GateThreeBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = gate.verify_all()["sections"]

    def test_section_ranges_and_aliases(self):
        for i, (spec, ends) in enumerate(zip(gate.EXERCISE_SPECS, [(1, 14), (15, 23), (24, 34),
                                                                   (35, 44), (45, 52), (53, 60)]), 1):
            self.assertEqual(spec.equations, (f"Eq. 23-{ends[0]}..23-{ends[1]}",))
            self.assertEqual(spec.id, self.sections[f"23.{i}"]["section"])
            self.assertIn(f"21.{i}", spec.aliases)

    def test_k3_lost_reference_mass_and_rare_outcomes(self):
        def values(p, k):
            return [math.log(2 * a) + (0.5 / a - 1 if k == 3 else 0) for a in p if a > 0]
        self.assertEqual(values([1, 0], 3)[0], math.log(2) - 0.5)
        p = [0.99, 0.01]
        expected = []
        for k in (1, 3):
            a, b = values(p, k)
            expected.append(p[0] * p[1] * (a - b)**2)
        np.testing.assert_allclose(self.sections["23.1"]["skew_k1_k3_variances"], expected)
        self.assertGreater(expected[1], 90 * expected[0])

    def test_hard_and_soft_derivatives(self):
        # Integrate directly in normalized noise, not via the verifier's soft-output grid.
        t = (np.arange(16000) + 0.5) / 200 - 40
        s = 1 / (1 + np.exp(-t))
        noise = t * 1e-4
        weight = s * (1 - s) * np.exp(-noise) / (1 + np.exp(-noise))**2 / 200
        for key, output, limit in (("soft", s, 0.25), ("st", (t > 0).astype(float), 0.375)):
            integral = np.sum(3 * output**2 * weight)
            self.assertAlmostEqual(integral, limit, places=7)
            self.assertAlmostEqual(self.sections["23.1"][f"binary_cubic_{key}_grad"], integral, places=7)

    def test_parallel_factorization_has_two_sources_of_error(self):
        # Two identical fair bits. First predicted marginal biased, second correct.
        true = np.diag([0.5, 0.5])
        predicted = np.outer([0.75, 0.25], [0.5, 0.5])
        total = sum(a * math.log(a / b) for a, b in zip(true.flat, predicted.flat) if a)
        self.assertAlmostEqual(total, math.log(2) + self.sections["23.2"]["one_position_prediction_kl"])
        self.assertAlmostEqual(total - math.log(2), 0.143841, places=6)

    def test_infonce_constant_and_bad_scores(self):
        for score in (lambda t: t, lambda t: 0):
            loss = sum(math.log1p(math.exp(score(b) - score(a))) for a, b in product(range(2), repeat=2)) / 4
            bound = math.log(2) - loss
            if score(1):
                self.assertAlmostEqual(bound, self.sections["23.3"]["indep_variable_score_bound"])
                self.assertAlmostEqual(bound, -0.060057, places=6)
            else:
                self.assertEqual(bound, 0.0)

    def test_two_sample_gaussian_fad_and_degenerate_case(self):
        # Numerical first and second moments of |N(0,1)|, avoiding Monte Carlo tolerances.
        grid = (np.arange(20000) + 0.5) / 2000
        mass = math.sqrt(2 / math.pi) * np.exp(-grid**2 / 2) / 2000
        expected = 1 + 2 * (np.sum(mass * grid**2) - np.sum(mass * grid)**2)
        self.assertAlmostEqual(self.sections["23.3"]["fad_two_gaussian_pairs_expectation"], expected, places=7)
        zero = np.zeros((1, 1))
        value, _ = gate._psd_fad(np.ones(1), zero, np.ones(1), zero)
        self.assertEqual(value, 0.0)

    def test_norm_preservation_does_not_ensure_equivariance(self):
        ex, ey, ez = np.eye(3)
        for transform, expected in ((np.eye(3), 0), (np.diag([1, -1, -1]), 2)):
            left, right = transform @ ey, np.cross(ez, transform @ ex)
            self.assertEqual(np.linalg.norm(left), np.linalg.norm(right))
            self.assertEqual(np.linalg.norm(left - right), expected)
        self.assertEqual(self.sections["23.4"]["norm_only_direction_error"], 2)

    def test_first_exit_with_and_without_deadline(self):
        r = self.sections["23.5"]
        t = (np.arange(10000) + 0.5) / 40000
        self.assertAlmostEqual(r["p_sys_takeover_by_250ms"], np.mean(2.8 * np.exp(-4 * t)) / 4, places=6)
        self.assertEqual(r["p_sys_takeover"], 0.7)

    def test_discrete_candidates_and_continuous_budget(self):
        r = self.sections["23.6"]
        self.assertAlmostEqual(r["continuous_storage_mbit"], 44040)
        self.assertEqual(r["best_feasible_listed_bits"], [6, 6, 6])
        for row in r["discrete_candidates"]:
            a, b, c = row["bits"]
            cost = 7000 * a + 300 * b + 40 * c
            self.assertEqual(row["storage_mbit"], cost)
            self.assertEqual(row["feasible"], cost <= 44040)
            self.assertEqual(row["proxy_loss"], 7000 / 4**a + 4800 / 4**b + 163840 / 4**c)
        self.assertEqual(r["kkt_loss_reduction_x"], 20.42)

    def test_two_to_eight_bit_sweep(self):
        rng = np.random.default_rng(2026)
        gauss = rng.standard_normal(50000)
        tail = rng.random(50000) < 0.02
        mixed = np.where(tail, 7 * rng.standard_normal(50000), rng.standard_normal(50000))
        gaps = []
        for b in range(2, 9):
            scores = []
            for x in (gauss, mixed / np.std(mixed)):
                step = max(abs(x.min()), abs(x.max())) * 2 / (2**b - 1)
                # Direct nearest level via bin-edge search on a two's-complement grid.
                grid = np.arange(-2**(b - 1), 2**(b - 1)) * step
                indices = np.searchsorted((grid[1:] + grid[:-1]) / 2, x)
                error = x - grid[indices]
                sqnr = 10 * math.log10(np.sum(x*x) / np.sum(error*error))
                self.assertAlmostEqual(gate.sym_quant_sqnr_db(x, b), sqnr)
                scores.append(sqnr)
            gaps.append(scores[0] - scores[1])
        self.assertTrue(all(d > 0 for d in gaps))
        self.assertAlmostEqual(gaps[2], 11.23148, places=5)
        self.assertGreater(gaps[3], gaps[4])
