"""Independent finite differences, analytical limits and counterexamples."""
import math
import unittest

import numpy as np

from codes.chapters.ch10 import chapter10_experiments as lab


class Chapter10Checks(unittest.TestCase):
    def test_dpo_gradient(self):
        actual = lab._run_e11_08()
        def loss(w, l):
            return math.log1p(math.exp(-.1*((w+163.2)-(l+113.6))))
        h = 1e-5
        dw = (loss(-176+h, -108)-loss(-176-h, -108))/(2*h)
        dl = (loss(-176, -108+h)-loss(-176, -108-h))/(2*h)
        self.assertAlmostEqual(actual["dpo_skewed_grad_w"], dw)
        self.assertAlmostEqual(actual["dpo_skewed_grad_l"], dl)
        swapped = lab.dpo_loss_and_grad(-108, -176, -113.6, -163.2, beta=.1)
        self.assertGreater(swapped["grad_logp_l"], 0)

    def test_tie(self):
        actual = lab._run_e11_11()
        shifts = np.array([[.10, .05, 0], [.25, 0, 0], [-.1, 0, 0], [-.3, 0, 0]])
        self.assertEqual(actual['tie_grad_norm'], 0)
        self.assertAlmostEqual(actual['tie_with_kl_grad_norm'],
                               np.linalg.norm(.04/12 * (1 - np.exp(-.05-shifts))), places=12)
        old = np.full_like(shifts, -2)
        self.assertEqual(lab.grpo_group_advantage_and_objective(
            np.ones(4), old+shifts, old, old+shifts, beta_kl=.04)["grad_l2_norm"], 0)

    def test_surrogate_quadrants(self):
        h = 1e-6
        old = np.full((2, 1), -2.)
        for ratio in (.7, 1.3):
            result = lab.grpo_group_advantage_and_objective(
                np.array([1., 0.]), old+math.log(ratio), old, eps_clip=.2, beta_kl=0, delta_std=0)
            for i, advantage in enumerate([1, -1]):
                def proxy(r):
                    return min(r*advantage, min(max(r, .8), 1.2)*advantage)
                fd = (proxy(ratio+h)-proxy(ratio-h))/(2*h)
                self.assertAlmostEqual(-result["grad_loss_logp_new"][i, 0]*2/ratio, fd)

    def test_k3_sampling(self):
        for first in [.6, .99]:
            p = np.array([first, 1-first])
            values = []
            for x in p:
                lp = np.log([[x]])
                values.append(lab.grpo_group_advantage_and_objective(
                    np.ones(1), lp, lp, np.log([[.5]]), beta_kl=1.)["mean_kl"])
            self.assertAlmostEqual(p@values, p@np.log(2*p))
            def variance(x):
                return np.prod(p) * (x[0]-x[1])**2
            self.assertEqual(variance(values) < variance(np.log(2*p)), first < .9)
            if first == .99:
                self.assertAlmostEqual(np.mean(values), 22.63806, 5)
                self.assertAlmostEqual(variance(values), 19.95835, 5)

    def test_reward_trajectory_by_complex_step(self):
        def objective(c, d):
            return 1-.012-.18*np.exp(-.85*c-.55*d)+.045*np.log1p(d)-.0005*((c-.1)**2+d*d)
        for n in (0, 90):
            result = lab.audio_reward_hacking_sim(n_steps=n, lr=.45, prosody_weight=0, beta_kl=.001)
            c, d, h = .1, 0., 1e-20
            for _ in range(n):
                c, d = (c+.45*objective(c+h*1j, d).imag/h,
                        d+.45*objective(c, d+h*1j).imag/h)
            self.assertAlmostEqual(result["final_u_drawl"], d)
            self.assertAlmostEqual(result["final_u_clarity"], c)
            np.testing.assert_allclose(result["traj_style"][-1], [c, d])
            self.assertEqual(len(result['traj_mos']), n+1)
            if n:
                self.assertAlmostEqual(result["final_mos"], 3.2672, 4)

    def test_fixed_semantic_positions(self):
        x = np.array([0., 1.])
        old = np.full((2, 10), -2.)
        mask = np.zeros_like(old)
        mask[:, 2:5] = 1
        def evaluate(window, positions=None):
            return lab.duplexpo_fcdr_windowed_update(
                x, x, x, x, (1., 0., 1.), old, old, window, semantic_eval_mask=positions)
        self.assertEqual(evaluate(mask)['semantic_grad_leakage'], 0)
        full = np.ones_like(mask)
        self.assertIsNone(evaluate(full)['semantic_grad_leakage'])
        expanded = evaluate(full, mask == 0)
        self.assertEqual(expanded['semantic_eval_count'], 14)
        self.assertAlmostEqual(expanded["semantic_grad_leakage"], 1/20)
        def kl(logit):
            p = 1/(1+math.exp(-logit))
            return p*math.log(2*p)+(1-p)*math.log(2*(1-p))
        h, z = 1e-5, math.log(4)
        self.assertAlmostEqual((kl(z+h)-kl(z-h))/(2*h), .16*z)
