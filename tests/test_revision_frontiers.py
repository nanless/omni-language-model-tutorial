"""Independent counterexamples and small numerical references for Ch 19 and Apps A–B."""
from decimal import Decimal
import math
from pathlib import Path
from statistics import NormalDist
import unittest
from unittest.mock import patch

import numpy as np

from codes.chapters.ch05.core.s2st_waitk_diarize import compute_cpwer
from codes.chapters.ch19.chapter19_experiments import run_all_experiments
from codes.chapters.ch19.core.clinical_stutter_respiratory import clinical_confounding_shortcut_sim
from codes.chapters.ch19.core.neuro_bio_industrial import perch_prototype_transfer_sim
from codes.chapters.appendix_a.core.numerical_traps import trap_12_causal_vs_symmetric_conv1d
from codes.chapters.appendix_b.core import cascade_triage
from scripts.portable_figure_report_checks import _oracle_fig81, _oracle_fig83


class FrontiersRegressionTests(unittest.TestCase):
    def test_fixed_tail_and_per_block_gate(self):
        rng = np.random.default_rng(1804)
        duration = np.exp(rng.normal(6.75, 0.45, 200))
        cont, dis = rng.uniform(0.68, 0.96, 200), rng.uniform(0.55, 0.95, 200)
        adaptive = np.minimum(2000, 600 + 1400 * cont * (1 + dis / 2))
        result = run_all_experiments()["E20-01"]
        for threshold, count, field, digits in ((600, 150, "default", 4), (1500, 20, "fixed", 6)):
            theory = 1 - NormalDist(6.75, 0.45).cdf(math.log(threshold))
            self.assertEqual(round(theory, digits), result[f"theory_cutoff_prob_{threshold}ms"])
            self.assertEqual(np.count_nonzero(duration > threshold), count)
            self.assertEqual(result[f"{field}_{threshold}ms_cutoff_rate"], count / 200)
        self.assertEqual(result["mean_adaptive_hangover_ms"], round(np.mean(adaptive), 2))
        self.assertEqual(result["adaptive_cutoff_rate"], np.mean(duration > adaptive))
        self.assertEqual(result["adaptive_cutoff_rate"], 9 / 200)

    def test_augmented_least_squares_and_pairwise_auc(self):
        rng = np.random.default_rng(1806)
        y = np.repeat([False, True], 200)

        def draw(p):
            d = rng.random(400) < np.where(y, p, 1 - p)
            blocks = []
            for labels, strength, direction in ((y, 0.55, [1, 0.7, -0.5, 0.4]),
                                                 (d, 3.2, [1, -0.8, 0.6, -0.5])):
                mu = np.outer(labels.astype(float) - 0.5, direction) * strength / np.linalg.norm(direction)
                blocks.append(rng.normal(size=(400, 4)) + mu)
            return np.hstack(blocks), d

        x, d = draw(0.9)
        conf, (bal, device), inv = draw(0.9)[0], draw(0.5), draw(0.1)[0]
        direction = sum(x[(y == c) & d].mean(0) - x[(y == c) & ~d].mean(0) for c in (0, 1))
        # Fit in an orthonormal basis of the complement by SVD, without forming the projector.
        complement = np.linalg.svd(direction[None, :])[2][1:].T
        auc = {}
        for key, basis in (("naive_auc", np.eye(8)), ("deconf_auc", complement)):
            a = (x - x.mean(0)) @ basis
            aug = np.vstack([a, np.eye(a.shape[1])])
            w = np.linalg.lstsq(aug, np.r_[2 * y - 1, np.zeros(a.shape[1])], rcond=None)[0]
            auc[key] = {}
            for split, data, label in (("random", conf, y), ("device_leak", bal, device),
                                       ("balanced", bal, y), ("inverted", inv, y)):
                scores = data @ basis @ w
                pairs = scores[label, None] - scores[None, ~label]
                auc[key][split] = float(np.mean(pairs > 0) + 0.5 * np.mean(pairs == 0))
        raw = clinical_confounding_shortcut_sim()
        projected = auc["deconf_auc"]
        self.assertAlmostEqual(raw["deconfounded_auc_random_split"], projected["random"])
        self.assertAlmostEqual(raw["deconfounded_device_leakage_auc"], projected["device_leak"])
        self.assertAlmostEqual(projected["random"], 0.534325)
        self.assertAlmostEqual(projected["device_leak"], 0.57626777)
        result = run_all_experiments()["E20-03"]
        report = {k: {s: float(round(Decimal(str(v)), 4)) for s, v in splits.items()} for k, splits in auc.items()}
        self.assertEqual(sorted(result.values()), sorted(v for scores in report.values() for v in scores.values()))
        report.update(stutter_600ms_theory_pct=78.3656, stutter_1500ms_theory_pct=10.5358,
                      stutter_600ms_cutoff_pct=75.0, stutter_1500ms_cutoff_pct=10.0,
                      stutter_adaptive_cutoff_pct=4.5, stutter_adaptive_mean_ms=1989.18, stutter_rescued_pct=94.0)
        _oracle_fig81(report, Path())
        report["stutter_1500ms_theory_pct"] = 8.2
        with self.assertRaises(ValueError):
            _oracle_fig81(report, Path())

    def test_projection_and_covariance_spectra(self):
        projection = np.diag([1.0] * 2 + [0.08] * 14)

        def ratio(matrix):
            gram = matrix.T @ matrix
            return np.trace(gram) ** 2 / np.trace(gram @ gram)

        result = perch_prototype_transfer_sim()
        self.assertAlmostEqual(ratio(projection), result["coarse_effective_rank"])
        self.assertAlmostEqual(ratio(projection), 2.18259, places=5)
        self.assertAlmostEqual(ratio(projection @ projection.T), 2.00115, places=5)
        self.assertAlmostEqual(ratio(np.eye(16)), result["fine_grained_effective_rank"])

    def test_rvq_cell_average_vs_sample(self):
        residual = np.array([0.1, 1.9])
        center = residual.mean()
        self.assertAlmostEqual(np.mean(residual**2), 1.81)
        self.assertAlmostEqual(np.mean((residual - center)**2), 0.81)
        self.assertGreater((residual[0] - center)**2, residual[0]**2)
        nearest = np.min((residual[:, None] - [0, center])**2, axis=1)
        self.assertTrue(np.all(nearest <= residual**2))

    def test_hop_queue_and_idle_time(self):
        queue = np.zeros(3)
        for _ in range(125):
            queue = np.maximum(0, queue + [64.8, 80, 100] - 80)
        np.testing.assert_array_equal(queue, [0, 0, 2500])
        report = dict(n_traps=15, fsq_4d_dead_code_pct=68.3594, wer_norm_swing_pp=100.0,
                      rtf_10s_backlog_ms=float(queue[2]), rtf_safe_10s_backlog_ms=float(queue[0]),
                      rtf_safe_slack_ms=80 - 64.8)
        _oracle_fig83(report, Path())
        with self.assertRaises(ValueError):
            _oracle_fig83(dict(report, rtf_safe_10s_backlog_ms=15.0), Path())

    def test_insert_zeros_correlate_impulse_and_step(self):
        rng = np.random.default_rng(2026)
        rng.standard_normal(40)
        kernels = rng.normal(0, 0.5, (3, 3))
        result = trap_12_causal_vs_symmetric_conv1d()
        for name, end, peak in (("future", 22, 1.410685), ("step", 40, 5.450844)):
            for padding in ("causal", "symmetric"):
                # Linearity lets us propagate the difference alone.
                h = np.zeros(40)
                h[21:end] = 5
                for d, w in zip((1, 2, 4), kernels):
                    kernel = np.zeros(2 * d + 1)
                    kernel[::d] = w
                    pad = (2 * d, 0) if padding == "causal" else (d, d)
                    h = np.correlate(np.pad(h, pad), kernel, mode="valid")
                leak = np.abs(h[:21])
                self.assertEqual(np.count_nonzero(leak), 0 if padding == "causal" else 7)
                self.assertEqual(round(leak.max(), 6), 0 if padding == "causal" else peak)
                self.assertEqual(result[f"{padding}_{name}_leak_max"], round(leak.max(), 6))

    def test_cpwer_minimizes_track_assignment(self):
        ref = {"a": ["yes"], "b": ["no"]}
        hyp = {"a": ["no"], "b": ["yes"]}
        self.assertEqual(compute_cpwer(ref, hyp)["cpwer"], 0.0)
        hyp["b"] = ["maybe"]
        self.assertEqual(compute_cpwer(ref, hyp)["cpwer"], 0.5)

    def test_latency_quantiles_after_summation(self):
        rng = np.random.default_rng(2026)
        def stages(pairs):
            return np.column_stack([m * np.exp(s * rng.standard_normal(4000)) for m, s in pairs])
        cascade = stages([(380, 0.22), (160, 0.25), (260, 0.35), (140, 0.25), (60, 0.30)])
        duplex = stages([(20, 0.15), (40, 0.2), (40, 0.18), (60, 0.3)])
        result = cascade_triage.e20_10_v2v_tail_latency_attribution()
        self.assertEqual(round(np.median(cascade, axis=0).sum(), 1), result["casc_sum_stage_p50_ms"])
        for prefix, totals in (("casc", cascade.sum(1)), ("dupl", 160 + duplex.sum(1))):
            for q in (50, 95, 99):
                self.assertEqual(round(np.quantile(totals, q / 100), 1), result[f"{prefix}_p{q}_ms"])
        x = np.array([1] * 9 + [10])
        self.assertEqual(np.median(x[:, None] + x), 2 * np.median(x))

    def test_layer_hits_survive_bad_codes_joint_hits_do_not(self):
        diagnose = cascade_triage.diagnose_voice_fault
        self.assertEqual(diagnose({})["fault_code"], "NO_ACTIVE_FAULT")
        self.assertEqual(cascade_triage.run_six_layer_triage_suite()["joint_correct"], 12)
        a, b = "AEC_REFERENCE_BYPASS", "HFP_OR_PSTN_NARROWBAND"
        for expected in (10, 0):
            def corrupt(tel):
                p = diagnose(tel)
                code = p["fault_code"]
                return dict(p, fault_code={a: b, b: a}.get(code, code) if expected else "ERR")
            with patch.object(cascade_triage, "diagnose_voice_fault", side_effect=corrupt):
                result = cascade_triage.run_six_layer_triage_suite()
                self.assertEqual(result["correct"], 12)
                self.assertEqual(result["joint_correct"], expected)
                self.assertEqual(result["joint_accuracy"], round(expected / 12, 4))
