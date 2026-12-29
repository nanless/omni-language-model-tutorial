"""Independent checks for the bilingual examples in chapters 16–18."""
import math
from pathlib import Path
import re
import unittest
from unittest.mock import patch
import wave

import numpy as np

from codes.chapters.ch16.core.absorbing_mdlm_block import absorbing_mask_schedule
from codes.chapters.ch16.core.continuous_ar_vae import (
    asymmetric_vae_bandwidth_calculator, melle_composite_loss,
)
from codes.chapters.ch17.chapter17_experiments import _run_e16_14
from codes.chapters.ch17.core import spoof_tdcf_hysteresis as spoof

ROOT = Path(__file__).resolve().parents[1]


class TestTeachingExamples(unittest.TestCase):
    def test_distinct_flux_denominator(self):
        y = np.array([[0.], [1.]])
        zero = np.zeros_like(y)
        res = melle_composite_loss(y, zero, y, y, zero, lam_flux=.5)
        # One nonzero scalar causes unit L1 and squared errors. Only one adjacent pair.
        self.assertEqual(res["l_reg"], 1.)
        self.assertEqual(res["l_flux"], -1.)
        self.assertEqual(res["total_loss"], .5)
        self.assertNotEqual(2 * res["total_loss"], 1.5)
        self.assertEqual(melle_composite_loss(y, zero, y, zero, zero)["l_flux"], 0.)

    def test_reconstruct_clock_and_final_transition(self):
        cfg = asymmetric_vae_bandwidth_calculator()
        self.assertEqual(divmod(64000 // cfg["r_enc"], 4), (25, 0))
        self.assertEqual(divmod(16000 // cfg["r_enc"], 4), (6, 1))
        self.assertEqual(100 * cfg["r_dec"], 192000)
        for name, expected in [("linear", 1), ("cosine", 1.9958859727)]:
            state = absorbing_mask_schedule(.1, schedule=name)
            self.assertAlmostEqual((1-state["alpha"]) / state["mask_prob"], 1.)
            self.assertAlmostEqual(state["elbo_weight"] * .1, expected)

    def test_tandem_cost_endpoints(self):
        costs = spoof.compute_min_tdcf(np.ones(4), np.array([0,1,1,0]))
        # Independent trial accounting without collecting terms in the affine form.
        passed = .9405 * .05 + .0095 * 10 * .01 + .05 * 10 * .2
        rejected = .9405
        self.assertAlmostEqual(costs["c0"] + costs["c2"], passed)
        self.assertAlmostEqual(costs["c0"] + costs["c1"], rejected)
        self.assertAlmostEqual(costs["min_tdcf"], 1.)
        self.assertAlmostEqual(rejected / passed, 6.3558033452)
        for lang, ex_dir in [("chapters", "exercises"), ("chapters_en", "exercises_en")]:
            s27 = next((ROOT / lang).glob("27_*.md")).read_text(encoding="utf-8")
            s28 = next((ROOT / lang).glob("28_*.md")).read_text(encoding="utf-8")
            ex28 = next((ROOT / ex_dir).glob("ex28_*.md")).read_text(encoding="utf-8")
            self.assertNotIn(r"\mathrm{tDCF}(\theta) = C_0 +", s27 + "\n" + s28)
            self.assertIn("min-tDCF", s28 + "\n" + ex28)
            self.assertIn("ASVspoof 5", s28 + "\n" + ex28)

    def test_temporal_grouping_and_ece_independence(self):
        for mask, sf1 in [("1111110000", 1), ("1100110011", 0)]:
            result = spoof.compute_tfl_metrics(np.array(list(map(int, mask))), np.ones(10))
            self.assertAlmostEqual(result["frame_iou"], .6)
            self.assertEqual(result["segment_f1"], sf1)
        ref = spoof.simulate_partial_spoof_cross_domain_collapse(seed=1602)
        self.assertEqual(ref["calibration_fit_frames"], 400)
        self.assertEqual(ref["calibration_eval_frames"], 1200)
        self.assertEqual(ref["sal_fsm_frames"], 1600)
        with patch.object(spoof, "_platt_calibrate_probs", return_value=(0.,0.,np.ones((12,100)))):
            altered = spoof.simulate_partial_spoof_cross_domain_collapse(seed=1602)
        self.assertNotEqual(ref["ood_ece_after_platt"], altered["ood_ece_after_platt"])
        self.assertEqual(ref["ood_sal_fsm_tfl"], altered["ood_sal_fsm_tfl"])

    def test_projection_covariance_and_capacity_scale(self):
        p = np.array([1., -1., 0., 0.]) / math.sqrt(2)
        for scales, expected in [([1,1,1,1], 1.), ([1,3,1,1], 2.)]:
            # Equiprobable ± basis with exactly the required diagonal covariance.
            x = np.vstack([np.eye(4), -np.eye(4)]) * (2*np.sqrt(scales))
            self.assertAlmostEqual(np.var(x @ p), expected)
            self.assertAlmostEqual(np.sum((x @ p)**2) / np.sum(x*x), expected / sum(scales))
        self.assertAlmostEqual(10*math.log10(.1**2/2), -23.0103, places=4)
        self.assertAlmostEqual(2000*math.log2(1+10**(-14/10)), 112.642, places=3)

    def test_splice_and_verdict_coverage(self):
        def pcm(name):
            with wave.open(str(ROOT/"codes/chapters/ch17/audio"/name), "rb") as f:
                self.assertEqual((f.getframerate(), f.getnframes()), (16000, 40960))
                return np.frombuffer(f.readframes(40960), dtype="<i2")
        changed = pcm("ch17_partial_spoof_spliced.wav") != pcm("ch17_authentic_ref.wav")
        self.assertFalse(changed[:16960].any() or changed[24000:].any())
        self.assertTrue(changed[16960:24000].any())
        actual = {v for k,v in _run_e16_14().items() if k.endswith("_verdict")}
        options = {"PROHIBITED", "NON_COMPLIANT", "HIGH_RISK_SINGLE_LAYER", "COMPLIANT"}
        self.assertEqual(actual, options)
        for ex_dir in ("exercises", "exercises_en"):
            ex28 = next((ROOT / ex_dir).glob("ex28_*.md")).read_text(encoding="utf-8")
            block = ex28.split('<a id="e28-07"></a>')[1].split('<a id="e28-08"></a>')[0]
            self.assertIn("run E16-14 --trace", block)
            found = set(re.findall(r"`(PROHIBITED|NON_COMPLIANT|HIGH_RISK_SINGLE_LAYER|COMPLIANT)`", block))
            self.assertEqual(found, options)
