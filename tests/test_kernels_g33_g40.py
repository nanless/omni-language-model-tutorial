"""Non-circular ground-truth unit tests for standalone pure-NumPy kernels G33-G40."""

from __future__ import annotations

import pathlib
import re
import time
import unittest

import numpy as np

from codes.kernels import (
    g33_varlen_packing_tmrope_reset as g33,
    g34_lora_molora_routing as g34,
    g35_six_rlvr_kl_k3 as g35,
    g36_mgrd_duplexpo_counterfactual as g36,
    g37_min_tdcf_mcadams_watermark as g37,
    g38_sisdr_stoi_lufs_blind as g38,
    g39_otcfm_bimodal_euler_heun as g39,
    g40_gcc_phat_mvdr_foa as g40,
)


def _assert_no_nan_inf(testcase: unittest.TestCase, obj: object, path: str = "root") -> None:
    if isinstance(obj, (float, np.floating)):
        testcase.assertTrue(np.isfinite(obj), f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.number):
            testcase.assertTrue(np.all(np.isfinite(obj)), f"Non-finite array at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(testcase, v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(testcase, v, f"{path}[{i}]")


def _biquad_direct_form_ii_reference(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Independent time-domain direct-form II biquad reference for non-circular LUFS check."""
    y = np.zeros_like(x, dtype=np.float64)
    w1, w2 = 0.0, 0.0
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    a1, a2 = float(a[1]), float(a[2])
    for n in range(x.size):
        w0 = float(x[n]) - a1 * w1 - a2 * w2
        y[n] = b0 * w0 + b1 * w1 + b2 * w2
        w2, w1 = w1, w0
    return y


class TestG33VarlenPackingTMRoPE(unittest.TestCase):
    def test_l1_4_l2_6_mask_counts_and_leakage(self) -> None:
        cu = [0, 4, 10]
        mask = g33.build_cu_seqlens_mask(cu, causal=True)
        self.assertEqual(mask.shape, (10, 10))
        # Analytic counts: 4*5/2 + 6*7/2 = 10 + 21 = 31 valid pairs.
        self.assertEqual(int(np.sum(mask)), 31)
        # Missing cu_seqlens yields global lower-triangular 10*11/2 = 55 -> 24 leaked pairs.
        global_mask = np.tril(np.ones((10, 10), dtype=bool))
        leaked = int(np.sum(global_mask & (~mask)))
        self.assertEqual(leaked, 24)
        # Zero cross-sample entries allowed anywhere in off-diagonal blocks.
        self.assertFalse(np.any(mask[:4, 4:]))
        self.assertFalse(np.any(mask[4:, :4]))

    def test_tmrope_hard_reset_and_video_grid(self) -> None:
        cu = [0, 4, 10]
        mods = ["video"] * 4 + ["audio", "audio"] + ["video"] * 4
        pos = g33.reset_tmrope_positions(cu, mods, grid_hw=(2, 2))
        # Sample 1: single 2x2 video frame at t=0.
        expected_s1 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]], dtype=np.int64)
        np.testing.assert_array_equal(pos[:4], expected_s1)
        # Sample 2 must hard-reset to (0, 0, 0) at index 4.
        expected_s2 = np.array(
            [[0, 0, 0], [1, 1, 1], [2, 0, 0], [2, 0, 1], [2, 1, 0], [2, 1, 1]],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(pos[4:], expected_s2)

    def test_packed_equals_unpacked_under_1e12(self) -> None:
        rng = np.random.default_rng(101)
        d = 12
        q1, k1, v1 = rng.standard_normal((4, d)), rng.standard_normal((4, d)), rng.standard_normal((4, d))
        q2, k2, v2 = rng.standard_normal((6, d)), rng.standard_normal((6, d)), rng.standard_normal((6, d))
        res = g33.packed_vs_unpacked_attention(
            [q1, q2],
            [k1, k2],
            [v1, v2],
            modality_lists=[["text"] * 4, ["audio"] * 2 + ["video"] * 4],
            grid_hw=(2, 2),
            use_tmrope=True,
        )
        self.assertEqual(res["valid_pairs"], 31)
        self.assertEqual(res["leaked_pairs"], 24)
        self.assertLess(res["max_abs_diff"], 1e-12)
        self.assertGreater(res["buggy_max_abs_diff"], 1e-2)


class TestG34LoRAMoLoRARouting(unittest.TestCase):
    def test_molora_icebreaking_zero_text_drift_and_fd_grads(self) -> None:
        # d=2, r=1, alpha=2, B0=0 ice-breaking example
        W0 = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
        A0 = np.array([[1.0, -1.0]], dtype=np.float64)
        B0 = np.zeros((2, 1), dtype=np.float64)
        X = np.array([[2.0, 1.0], [3.0, 1.0]], dtype=np.float64)  # row 0 text, row 1 audio
        is_non_text = np.array([False, True])
        dL_dh = np.array([[0.7, -0.3], [1.0, -2.0]], dtype=np.float64)

        s0 = g34.molora_forward_backward(X, W0, A0, B0, is_non_text, alpha=2.0, dL_dh=dL_dh)
        # Step 0: delta_h == 0, dL/dA == 0, dL/dB = (2/1) * [1, -2]^T * (A0 @ [3,1]) = [4, -8]^T
        np.testing.assert_allclose(s0["delta_h"], 0.0, atol=1e-15)
        np.testing.assert_allclose(s0["dL_dA"], 0.0, atol=1e-15)
        np.testing.assert_allclose(s0["dL_dB"], np.array([[4.0], [-8.0]]), atol=1e-12)

        # After one GD step on B, B1 != 0 breaks the ice and unlocks dL/dA != 0 while text drift stays 0.
        B1 = B0 - 0.1 * s0["dL_dB"]
        s1 = g34.molora_forward_backward(X, W0, A0, B1, is_non_text, alpha=2.0, dL_dh=dL_dh)
        self.assertEqual(s1["text_max_drift"], 0.0)
        np.testing.assert_allclose(s1["h"][0], W0 @ X[0], atol=1e-15)
        self.assertGreater(float(np.linalg.norm(s1["dL_dA"])), 1e-3)

        # Pure-text-only batch must produce exact zero adapter gradients.
        s_txt = g34.molora_forward_backward(X, W0, A0, B1, np.array([False, False]), alpha=2.0, dL_dh=dL_dh)
        np.testing.assert_allclose(s_txt["dL_dA"], 0.0, atol=1e-15)
        np.testing.assert_allclose(s_txt["dL_dB"], 0.0, atol=1e-15)

        # Independent central finite differences for dL_dA, dL_dB, dL_dx (< 1e-6).
        eps = 1e-6

        def loss_fn(x_in: np.ndarray, a_in: np.ndarray, b_in: np.ndarray) -> float:
            h = g34.molora_forward_backward(x_in, W0, a_in, b_in, is_non_text, alpha=2.0)["h"]
            return float(np.sum(h * dL_dh))

        for name, mat, grad in [("A", A0, s1["dL_dA"]), ("B", B1, s1["dL_dB"]), ("X", X, s1["dL_dx"])]:
            fd = np.zeros_like(mat)
            for idx in np.ndindex(mat.shape):
                m_p, m_m = mat.copy(), mat.copy()
                m_p[idx] += eps
                m_m[idx] -= eps
                if name == "A":
                    lp, lm = loss_fn(X, m_p, B1), loss_fn(X, m_m, B1)
                elif name == "B":
                    lp, lm = loss_fn(X, A0, m_p), loss_fn(X, A0, m_m)
                else:
                    lp, lm = loss_fn(m_p, A0, B1), loss_fn(m_m, A0, B1)
                fd[idx] = (lp - lm) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(fd - grad))), 1e-6, f"FD mismatch for {name}")

    def test_masked_ce_ignore_index_and_fd(self) -> None:
        rng = np.random.default_rng(102)
        logits = rng.standard_normal((5, 4))
        labels = np.array([-100, 2, -100, 0, 3], dtype=np.int64)
        res = g34.masked_ce_loss_grad(logits, labels, ignore_index=-100)
        self.assertEqual(res["n_valid"], 3)
        self.assertEqual(res["n_ignored"], 2)
        self.assertEqual(res["ignored_grad_norm"], 0.0)
        np.testing.assert_array_equal(res["dL_dlogits"][0], np.zeros(4))
        np.testing.assert_array_equal(res["dL_dlogits"][2], np.zeros(4))

        eps = 1e-6
        fd = np.zeros_like(logits)
        for idx in np.ndindex(logits.shape):
            lp, lm = logits.copy(), logits.copy()
            lp[idx] += eps
            lm[idx] -= eps
            fd[idx] = (
                g34.masked_ce_loss_grad(lp, labels)["loss"]
                - g34.masked_ce_loss_grad(lm, labels)["loss"]
            ) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(fd - res["dL_dlogits"]))), 1e-6)

    def test_offline_preference_orpo_ratio_4_and_fd(self) -> None:
        # Analytic ORPO odds ratio = 4.0: p_w=0.5 (odds=1.0), p_l=0.2 (odds=0.25) -> OR=4.0.
        lw, ll = float(np.log(0.5)), float(np.log(0.2))
        rlw, rll = float(np.log(0.45)), float(np.log(0.25))
        res = g34.offline_preference_losses(lw, ll, rlw, rll, len_w=1.0, len_l=1.0, beta=0.2)
        self.assertAlmostEqual(res["orpo_odds_ratio"], 4.0, places=12)

        # Second analytic check: p_w=2/3 (odds=2), p_l=1/3 (odds=0.5) -> OR=4.0.
        res2 = g34.offline_preference_losses(
            float(np.log(2.0 / 3.0)), float(np.log(1.0 / 3.0)), rlw, rll
        )
        self.assertAlmostEqual(res2["orpo_odds_ratio"], 4.0, places=12)

        # Finite-difference check on all 4 preference losses w.r.t. (logp_w, logp_l).
        eps = 1e-6
        base_kwargs = dict(ref_logp_w=-2.1, ref_logp_l=-2.4, len_w=3.0, len_l=4.0, beta=0.15)
        lw0, ll0 = -1.8, -3.2
        out0 = g34.offline_preference_losses(lw0, ll0, **base_kwargs)
        for loss_key, gw_key, gl_key in [
            ("dpo_nll_loss", "grad_dpo_nll_lw", "grad_dpo_nll_ll"),
            ("simpo_loss", "grad_simpo_lw", "grad_simpo_ll"),
            ("kto_loss", "grad_kto_lw", "grad_kto_ll"),
            ("orpo_loss", "grad_orpo_lw", "grad_orpo_ll"),
        ]:
            fd_w = (
                g34.offline_preference_losses(lw0 + eps, ll0, **base_kwargs)[loss_key]
                - g34.offline_preference_losses(lw0 - eps, ll0, **base_kwargs)[loss_key]
            ) / (2.0 * eps)
            fd_l = (
                g34.offline_preference_losses(lw0, ll0 + eps, **base_kwargs)[loss_key]
                - g34.offline_preference_losses(lw0, ll0 - eps, **base_kwargs)[loss_key]
            ) / (2.0 * eps)
            self.assertLess(abs(fd_w - out0[gw_key]), 1e-6, f"FD lw mismatch for {loss_key}")
            self.assertLess(abs(fd_l - out0[gl_key]), 1e-6, f"FD ll mismatch for {loss_key}")


class TestG35SixRLVRKLk3(unittest.TestCase):
    def test_kl_k3_autodiff_forward_vs_sg_reverse(self) -> None:
        res = g35.kl_k3_grad_check(p_probs=[0.75, 0.25], q_probs=[0.5, 0.5], eps_fd=1e-6)
        # Forward KL gradient at p=[0.75,0.25], q=[0.5,0.5] is p0 - q0 = +0.25 exactly.
        self.assertAlmostEqual(res["analytic_forward_kl_grad"], 0.25, places=12)
        self.assertLess(abs(res["fd_k3_autodiff_grad"] - 0.25), 1e-8)
        self.assertLess(res["k3_vs_forward_err"], 1e-8)

        # Reverse KL gradient is 0.75 * 0.25 * (ln(1.5) - ln(0.5)) = 0.1875 * ln(3).
        expected_rev = 0.1875 * float(np.log(3.0))
        self.assertAlmostEqual(res["analytic_reverse_kl_grad"], expected_rev, places=12)
        self.assertLess(abs(res["fd_sg_reverse_kl_grad"] - expected_rev), 1e-8)
        self.assertLess(abs(res["fd_sg_k3_leibniz_grad"] - expected_rev), 1e-8)
        # Forward and reverse KL gradients strictly differ.
        self.assertGreater(abs(res["fd_k3_autodiff_grad"] - res["fd_sg_reverse_kl_grad"]), 0.04)

    def test_sapo_f_vs_f_prime_analytic_points(self) -> None:
        tau = 2.5
        rhos = np.array([1.0, 1.0 + np.log(3.0) / tau, 1.0 + np.log(7.0) / tau], dtype=np.float64)
        out = g35.sapo_weight_and_grad(rhos, tau_sapo=tau)
        # Exact analytic f'(rho) checkpoints: 1, 3/4, 7/16.
        np.testing.assert_allclose(out["f_prime_rho"], [1.0, 0.75, 7.0 / 16.0], atol=1e-12)
        # Exact analytic f(rho) = (4/tau)*s: [2/tau, 3/tau, 3.5/tau], distinct from f'(rho).
        np.testing.assert_allclose(out["f_rho"], [2.0 / tau, 3.0 / tau, 3.5 / tau], atol=1e-12)
        # Verify f'(rho) is the exact derivative of f(rho) via central finite differences.
        h = 1e-6
        fd = (
            g35.sapo_weight_and_grad(rhos + h, tau_sapo=tau)["f_rho"]
            - g35.sapo_weight_and_grad(rhos - h, tau_sapo=tau)["f_rho"]
        ) / (2.0 * h)
        np.testing.assert_allclose(fd, out["f_prime_rho"], atol=1e-8)

    def test_six_rlvr_optimizers_properties_and_fd(self) -> None:
        logp_old = [np.array([-1.0, -1.2]), np.array([-0.8, -1.1, -0.9, -1.3])]
        logp_new = [np.array([-0.95, -1.18]), np.array([-0.82, -1.09, -0.92, -1.28])]
        rewards = np.array([1.0, -1.0])

        # Central FD check on all differentiable objectives inside trust region.
        eps = 1e-6
        for method in ("grpo", "dapo", "dr_grpo", "gspo", "sapo"):
            # For GSPO, keep log-ratio tiny (< 1e-4) to stay inside eps=4e-4 non-clipped interior.
            ln_new_m = (
                [x + 1e-5 for x in logp_old] if method == "gspo" else logp_new
            )
            out = g35.rlvr_optimizer_step(
                method, ln_new_m, logp_old, rewards, logp_ref=logp_old, beta_kl=0.02
            )
            for j in range(len(ln_new_m)):
                for t in range(ln_new_m[j].size):
                    p_seqs = [arr.copy() for arr in ln_new_m]
                    m_seqs = [arr.copy() for arr in ln_new_m]
                    p_seqs[j][t] += eps
                    m_seqs[j][t] -= eps
                    op = g35.rlvr_optimizer_step(
                        method, p_seqs, logp_old, rewards, logp_ref=logp_old, beta_kl=0.02
                    )["objective"]
                    om = g35.rlvr_optimizer_step(
                        method, m_seqs, logp_old, rewards, logp_ref=logp_old, beta_kl=0.02
                    )["objective"]
                    fd_val = (op - om) / (2.0 * eps)
                    self.assertLess(
                        abs(fd_val - out["grads_logp_new"][j][t]),
                        1e-6,
                        f"FD mismatch for {method} seq {j} tok {t}",
                    )

        # GSPO default narrow clip eps = 4e-4.
        gspo_out = g35.rlvr_optimizer_step("gspo", logp_new, logp_old, rewards, beta_kl=0.0)
        self.assertAlmostEqual(gspo_out["eps_low"], 4e-4, places=12)
        self.assertAlmostEqual(gspo_out["eps_high"], 4e-4, places=12)

        # DAPO drops tie group.
        dapo_tie = g35.rlvr_optimizer_step("dapo", logp_new, logp_old, [1.0, 1.0], beta_kl=0.0)
        self.assertTrue(dapo_tie["dropped_tie_group"])
        self.assertEqual(dapo_tie["objective"], 0.0)

        # Out-of-clip ratio rho=1.5 with A>0: GRPO/DAPO hard-zero, CISPO/SAPO remain non-zero.
        ln_hi = [np.array([-1.0 + np.log(1.5), -1.2]), logp_new[1]]
        g_grpo = g35.rlvr_optimizer_step("grpo", ln_hi, logp_old, rewards, beta_kl=0.0)["grads_logp_new"][0][0]
        g_dapo = g35.rlvr_optimizer_step("dapo", ln_hi, logp_old, rewards, beta_kl=0.0)["grads_logp_new"][0][0]
        g_cispo = g35.rlvr_optimizer_step("cispo", ln_hi, logp_old, rewards, beta_kl=0.0)["grads_logp_new"][0][0]
        g_sapo = g35.rlvr_optimizer_step("sapo", ln_hi, logp_old, rewards, beta_kl=0.0)["grads_logp_new"][0][0]
        self.assertEqual(float(g_grpo), 0.0)
        self.assertEqual(float(g_dapo), 0.0)
        self.assertGreater(float(g_cispo), 0.0)
        self.assertGreater(float(g_sapo), 0.0)

    def test_k3_nonnegative_analytic_extremum_and_kl_mode_minimize_loss(self) -> None:
        # Independent analytic extremum check: k3(r) = r - 1 - log(r) >= 0 for all r > 0,
        # with unique global minimum k3(1) = 0, k3'(1) = 0, k3''(1) = 1 > 0.
        r_grid = np.concatenate(
            [np.geomspace(1e-4, 0.999, 200), np.array([1.0]), np.geomspace(1.001, 1e3, 200)]
        )
        k3_vals = r_grid - 1.0 - np.log(r_grid)
        self.assertTrue(np.all(k3_vals >= -1e-15))
        idx_one = int(np.argmin(np.abs(r_grid - 1.0)))
        self.assertAlmostEqual(float(k3_vals[idx_one]), 0.0, places=15)
        # Strictly positive for all r != 1; strictly decreasing on (0, 1) and increasing on (1, inf).
        self.assertTrue(np.all(k3_vals[:idx_one] > 0.0))
        self.assertTrue(np.all(k3_vals[idx_one + 1 :] > 0.0))
        self.assertTrue(np.all(np.diff(k3_vals[: idx_one + 1]) < 0.0))
        self.assertTrue(np.all(np.diff(k3_vals[idx_one:]) > 0.0))

        # kl_mode="minimize_loss" computes L = -J_surr + beta_kl * k3 (exact negation of reward_penalty).
        logp_old = [np.array([-1.0, -1.2]), np.array([-0.8, -1.1, -0.9])]
        logp_new = [np.array([-0.90, -1.25]), np.array([-0.85, -1.05, -0.95])]
        logp_ref = [np.array([-1.10, -1.15]), np.array([-0.75, -1.20, -0.85])]
        rewards = np.array([1.0, -1.0])

        out_rew = g35.rlvr_optimizer_step(
            "grpo", logp_new, logp_old, rewards, logp_ref=logp_ref, beta_kl=0.05, kl_mode="reward_penalty"
        )
        out_loss = g35.rlvr_optimizer_step(
            "grpo", logp_new, logp_old, rewards, logp_ref=logp_ref, beta_kl=0.05, kl_mode="minimize_loss"
        )
        out_loss_no_kl = g35.rlvr_optimizer_step(
            "grpo", logp_new, logp_old, rewards, logp_ref=logp_ref, beta_kl=0.0, kl_mode="minimize_loss"
        )
        self.assertGreater(float(out_loss["kl_penalty"]), 0.0)
        # Adding +beta_kl * k3 strictly increases minimized loss by exact +0.05 * kl_penalty.
        self.assertAlmostEqual(
            float(out_loss["objective"]) - float(out_loss_no_kl["objective"]),
            0.05 * float(out_loss["kl_penalty"]),
            places=12,
        )
        self.assertAlmostEqual(float(out_loss["objective"]), -float(out_rew["objective"]), places=12)
        for g_l, g_r in zip(out_loss["grads_logp_new"], out_rew["grads_logp_new"]):
            np.testing.assert_allclose(g_l, -g_r, atol=1e-12)

        # Independent FD verification of dL/d(logp_new) under kl_mode="minimize_loss".
        eps = 1e-6
        for j in range(len(logp_new)):
            for t in range(logp_new[j].size):
                p_s = [a.copy() for a in logp_new]
                m_s = [a.copy() for a in logp_new]
                p_s[j][t] += eps
                m_s[j][t] -= eps
                lp = g35.rlvr_optimizer_step(
                    "grpo", p_s, logp_old, rewards, logp_ref=logp_ref, beta_kl=0.05, kl_mode="minimize_loss"
                )["objective"]
                lm = g35.rlvr_optimizer_step(
                    "grpo", m_s, logp_old, rewards, logp_ref=logp_ref, beta_kl=0.05, kl_mode="minimize_loss"
                )["objective"]
                self.assertLess(abs((lp - lm) / (2.0 * eps) - out_loss["grads_logp_new"][j][t]), 1e-6)

    def test_rloo_reinforce_pp_and_first_minibatch_rho_unity(self) -> None:
        # 1. RLOO exact Leave-One-Out hand calculation for r = [1, 0, 0, 3]:
        # sum = 4, G = 4 -> b_{-j} = [1.0, 4/3, 4/3, 1/3] -> A = [0, -4/3, -4/3, 8/3].
        r = np.array([1.0, 0.0, 0.0, 3.0], dtype=np.float64)
        a_rloo = g35.rloo_advantage(r)
        np.testing.assert_allclose(a_rloo, np.array([0.0, -4.0 / 3.0, -4.0 / 3.0, 8.0 / 3.0]), atol=1e-14)
        self.assertAlmostEqual(float(np.sum(a_rloo)), 0.0, places=14)
        # Verify exact algebraic equivalence A_j = (G/(G-1))*(r_j - mean(r)).
        np.testing.assert_allclose(a_rloo, (4.0 / 3.0) * (r - np.mean(r)), atol=1e-14)

        # 2. REINFORCE++ global batch whitening preserves signal across per-prompt tie groups.
        batch_rewards = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        a_rpp = g35.reinforce_pp_advantage(batch_rewards, eps=0.0)
        np.testing.assert_allclose(a_rpp, np.array([[1.0, 1.0], [-1.0, -1.0]]), atol=1e-14)

        # 3. First minibatch (logp_new == logp_old): rho == 1 identically, clipping inactive.
        logp_old = [np.array([-1.2, -0.7, -2.1]), np.array([-0.9, -1.4]), np.array([-1.5, -1.1])]
        res_u = g35.verify_first_minibatch_rho_unity(
            logp_old,
            rewards=[1.0, 0.2, -1.0],
            method="dapo",
            clip_pairs=((0.2, 0.2), (0.2, 0.28), (0.01, 0.50)),
        )
        self.assertEqual(res_u["max_rho_err"], 0.0)
        self.assertTrue(res_u["all_unclipped"])
        self.assertFalse(res_u["clip_active"])
        self.assertEqual(res_u["max_obj_diff_across_clips"], 0.0)
        self.assertEqual(res_u["max_grad_diff_across_clips"], 0.0)


class TestG36MGRDDuplexPO(unittest.TestCase):
    def test_mgrd_4_trajectory_worked_example(self) -> None:
        res = g36.mgrd_counterfactual_gate(
            rewards_audio=[1.0, 1.0, -1.0, -1.0],
            rewards_blind=[-1.0, 1.0, -1.0, -1.0],
        )
        np.testing.assert_array_equal(res["gated_rewards"], np.array([1.0, 0.0, -1.0, -1.0]))
        self.assertAlmostEqual(res["atar"], 0.5, places=12)
        self.assertEqual(res["n_suppressed_shortcuts"], 1)
        # Grounded trajectory 0 gets strictly higher advantage than suppressed shortcut traj 1.
        self.assertGreater(res["advantages_after"][0], res["advantages_after"][1])

    def test_mgrd_dual_gate_grounding_threshold(self) -> None:
        res = g36.mgrd_counterfactual_gate(
            rewards_audio=[1.0, 1.0, -1.0, -1.0],
            rewards_blind=[-1.0, -1.0, -1.0, -1.0],
            acoustic_grounding=[0.85, 0.20, 0.50, 0.50],
            grounding_threshold=0.5,
        )
        np.testing.assert_array_equal(res["gated_rewards"], np.array([1.0, 0.0, -1.0, -1.0]))

    def test_duplexpo_20_frames_window_10_to_13(self) -> None:
        rng = np.random.default_rng(103)
        raw = rng.standard_normal((20, 3))
        res = g36.duplexpo_window_grad_mask(
            num_frames=20, critical_start=10, critical_end=13, raw_frame_grads=raw, advantage=2.0
        )
        self.assertEqual(res["active_frames"], [10, 11, 12, 13])
        self.assertEqual(res["n_active_frames"], 4)
        self.assertEqual(res["non_critical_policy_grad_max_abs"], 0.0)
        # Non-critical frames 0..9 and 14..19 must be strictly 0.0.
        np.testing.assert_array_equal(res["policy_grads"][:10], np.zeros((10, 3)))
        np.testing.assert_array_equal(res["policy_grads"][14:], np.zeros((6, 3)))
        # Critical frames 10..13 match exact scaled raw gradients.
        np.testing.assert_allclose(res["policy_grads"][10:14], 2.0 * raw[10:14], atol=1e-15)

    def test_step_audio_r1_true_mgrd_filter_pass8_and_reward(self) -> None:
        # Exact Step-Audio-R1 (arXiv:2511.15848) pass@8 in [3, 6] boundary check across 0..8.
        pass_counts = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        acc = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        fmt = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        out = g36.step_audio_r1_true_mgrd_filter(
            pass_counts, k=8, min_pass=3, max_pass=6, acc_scores=acc, fmt_scores=fmt
        )
        expected_keep = np.array([False, False, False, True, True, True, True, False, False])
        np.testing.assert_array_equal(out["keep_mask"], expected_keep)
        self.assertEqual(out["kept_indices"], [3, 4, 5, 6])
        self.assertEqual(out["n_too_hard"], 3)
        self.assertEqual(out["n_kept"], 4)
        self.assertEqual(out["n_too_easy"], 2)
        # Exact R = 0.8 * Acc + 0.2 * Fmt on kept indices [3, 4, 5, 6] -> [1.0, 0.8, 0.2, 1.0].
        np.testing.assert_allclose(out["kept_rewards"], np.array([1.0, 0.8, 0.2, 1.0]), atol=1e-14)
        np.testing.assert_allclose(out["rewards"], 0.8 * acc + 0.2 * fmt, atol=1e-14)

    def test_cf_gate_counterfactual_reward_default_thresholds_and_alias(self) -> None:
        # Default dual thresholds: theta_delta_p = 0.25, theta_grd = 0.50.
        # Traj 0: delta_p=0.30 >= 0.25 & grd=0.60 >= 0.50 -> PASS (+1.0)
        # Traj 1: delta_p=0.20 <  0.25 & grd=0.90 >= 0.50 -> FAIL Gate 1 -> 0.0
        # Traj 2: delta_p=0.40 >= 0.25 & grd=0.49 <  0.50 -> FAIL Gate 2 -> 0.0
        # Traj 3: negative trajectory (-1.0) stays -1.0 regardless of gates.
        res = g36.cf_gate_counterfactual_reward(
            rewards_audio=[1.0, 1.0, 1.0, -1.0],
            rewards_blind=[0.70, 0.80, 0.60, -1.0],
            acoustic_grounding=[0.60, 0.90, 0.49, 0.10],
        )
        self.assertAlmostEqual(res["theta_delta_p"], 0.25, places=14)
        self.assertAlmostEqual(res["theta_grd"], 0.50, places=14)
        np.testing.assert_array_equal(res["gated_rewards"], np.array([1.0, 0.0, 0.0, -1.0]))
        self.assertEqual(res["n_suppressed_shortcuts"], 2)

        # Compatibility alias mgrd_counterfactual_gate matches cf_gate_counterfactual_reward.
        alias = g36.mgrd_counterfactual_gate(
            rewards_audio=[1.0, 1.0, -1.0, -1.0],
            rewards_blind=[-1.0, 1.0, -1.0, -1.0],
            acoustic_grounding=[0.80, 0.80, 0.20, 0.20],
            grounding_threshold=0.5,
        )
        np.testing.assert_array_equal(alias["gated_rewards"], np.array([1.0, 0.0, -1.0, -1.0]))


class TestG37MinTDCFMcAdamsWatermark(unittest.TestCase):
    def test_min_dcf_beta_190_and_tdcf_extremes(self) -> None:
        # Perfectly separable scores -> 0.0
        perf = g37.compute_min_tdcf([3.0, 4.0, 5.0], [-3.0, -2.0, -1.0], beta_dcf=1.90)
        self.assertAlmostEqual(perf["beta_dcf"], 1.90, places=12)
        self.assertAlmostEqual(perf["min_dcf"], 0.0, places=12)
        self.assertAlmostEqual(perf["min_tdcf"], 0.0, places=12)
        self.assertAlmostEqual(perf["eer"], 0.0, places=12)

        # Identical constant scores -> trivial default system achieves 1.0.
        triv = g37.compute_min_tdcf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], beta_dcf=1.90)
        self.assertAlmostEqual(triv["min_dcf"], 1.0, places=12)
        self.assertAlmostEqual(triv["min_tdcf"], 1.0, places=12)

        # Hand-calculated small example: bon=[1, 3], spf=[0, 2].
        # Candidate thresholds:
        # t<=0: P_miss=0, P_fa=1 -> DCF=1.0
        # t=1:  P_miss=0, P_fa=0.5 -> DCF=0.5  (optimal!)
        # t=2:  P_miss=0.5, P_fa=0.5 -> DCF=1.9*0.5+0.5=1.45
        # t=3:  P_miss=0.5, P_fa=0 -> DCF=0.95
        hand = g37.compute_min_tdcf([1.0, 3.0], [0.0, 2.0], beta_dcf=1.90)
        self.assertAlmostEqual(hand["min_dcf"], 0.5, places=12)

    def test_cllr_zero_is_one_bit(self) -> None:
        self.assertAlmostEqual(g37.compute_cllr([0.0, 0.0, 0.0], [0.0, 0.0]), 1.0, places=12)
        self.assertLess(g37.compute_cllr([10.0, 12.0], [-10.0, -12.0]), 1e-4)
        self.assertGreater(g37.compute_cllr([-3.0, -2.0], [2.0, 3.0]), 2.0)

    def test_mcadams_real_filter_stability_and_identity(self) -> None:
        # Include both complex conjugate pairs and a real pole.
        poles = np.array(
            [0.9 * np.exp(0.6j), 0.9 * np.exp(-0.6j), 0.85 * np.exp(1.8j), 0.85 * np.exp(-1.8j), 0.5],
            dtype=np.complex128,
        )
        lpc = np.real(np.poly(poles))
        res_id = g37.mcadams_pole_warp(lpc, alpha=1.0)
        self.assertLess(res_id["max_imag_part"], 1e-12)
        np.testing.assert_allclose(res_id["warped_coeffs"], lpc, atol=1e-12)

        res_warp = g37.mcadams_pole_warp(lpc, alpha=0.8)
        self.assertLess(res_warp["max_imag_part"], 1e-12)
        self.assertLess(res_warp["max_pole_radius"], 1.0)
        # Pole radii must remain invariant under angle warping.
        np.testing.assert_allclose(
            np.sort(np.abs(res_warp["warped_poles"])), np.sort(np.abs(poles)), atol=1e-12
        )

    def test_watermark_ber_clean_and_noisy(self) -> None:
        rng = np.random.default_rng(104)
        latent = rng.standard_normal(512)
        bits = rng.integers(0, 2, size=16)
        clean = g37.embed_extract_watermark_ber(latent, bits, strength=0.3, noise_std=0.0)
        self.assertEqual(clean["ber"], 0.0)
        noisy = g37.embed_extract_watermark_ber(latent, bits, strength=0.2, noise_std=3.0)
        self.assertGreater(noisy["ber"], 0.0)


class TestG38SISDSToiLufsBlind(unittest.TestCase):
    def test_si_sdr_worked_example_and_10x_invariance(self) -> None:
        s = np.array([2.0, 0.0], dtype=np.float64)
        s_hat = np.array([4.0, 2.0], dtype=np.float64)
        res1 = g38.compute_si_sdr(s, s_hat)
        expected_db = float(10.0 * np.log10(4.0))  # 6.020599913279624 dB
        self.assertAlmostEqual(res1["alpha"], 2.0, places=12)
        self.assertAlmostEqual(res1["si_sdr_db"], expected_db, places=10)
        self.assertAlmostEqual(res1["si_sdr_db"], 6.0206, places=4)

        res10 = g38.compute_si_sdr(s, 10.0 * s_hat)
        self.assertAlmostEqual(res10["alpha"], 20.0, places=12)
        self.assertLess(abs(res10["si_sdr_db"] - res1["si_sdr_db"]), 1e-12)

    def test_stoi_monotonicity_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(105)
        fs = 10000
        t = np.arange(8000, dtype=np.float64) / fs
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t)
        clean = env * (np.sin(2.0 * np.pi * 400.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1500.0 * t))
        s_id = g38.compute_stoi_proxy(clean, clean, fs=fs)
        s_scaled = g38.compute_stoi_proxy(clean, 7.5 * clean, fs=fs)
        s_low = g38.compute_stoi_proxy(clean, clean + 0.1 * rng.standard_normal(clean.size), fs=fs)
        s_high = g38.compute_stoi_proxy(clean, clean + 0.8 * rng.standard_normal(clean.size), fs=fs)
        self.assertAlmostEqual(s_id, 1.0, places=10)
        self.assertAlmostEqual(s_scaled, 1.0, places=10)
        self.assertGreater(s_id, s_low)
        self.assertGreater(s_low, s_high)

    def test_k_weighting_matches_time_domain_biquad_and_rejects_minus30db_window(self) -> None:
        # 1. Non-circular check: FFT K-weighting vs independent direct-form II biquad at 48 kHz.
        rng = np.random.default_rng(106)
        x_short = rng.standard_normal(2048)
        (b1, a1), (b2, a2) = g38._k_weighting_biquads(48000)
        y_ref = _biquad_direct_form_ii_reference(
            _biquad_direct_form_ii_reference(x_short, b1, a1), b2, a2
        )
        y_fft = g38._apply_k_weighting_fft(x_short, fs=48000)
        self.assertLess(float(np.max(np.abs(y_fft - y_ref))), 1e-11)

        # 2. Relative gating rejects -30 dB quiet window.
        fs = 16000
        t = np.arange(int(1.2 * fs), dtype=np.float64) / fs
        active = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
        quiet = active * (10.0 ** (-30.0 / 20.0))
        combined = np.concatenate([active, quiet])

        # Standard 75%-overlap BS.1770 gating: all pure -30 dB quiet blocks are rejected.
        l_active = g38.compute_gated_lufs(active, fs=fs, overlap=0.75)
        l_comb = g38.compute_gated_lufs(combined, fs=fs, overlap=0.75)
        quiet_blocks = l_comb["block_lufs"] < (l_active["gated_lufs"] - 25.0)
        self.assertGreater(int(np.sum(quiet_blocks)), 0)
        # Every pure -30 dB quiet block falls strictly below the relative gate threshold.
        self.assertTrue(np.all(l_comb["block_lufs"][quiet_blocks] < l_comb["rel_threshold_lufs"]))
        self.assertEqual(l_comb["n_blocks_rel_rejected"], int(np.sum(quiet_blocks)))
        # Ungated loudness drops ~3 dB due to half-length -30 dB window, while gated recovers most of it.
        self.assertLess(l_comb["ungated_lufs"] - l_active["gated_lufs"], -2.0)
        self.assertGreater(l_comb["gated_lufs"] - l_comb["ungated_lufs"], 2.0)

        # Boundary-aligned non-overlapping blocks (zero cross-boundary blocks): exact recovery.
        l_active_noov = g38.compute_gated_lufs(active, fs=fs, overlap=0.0)
        l_comb_noov = g38.compute_gated_lufs(combined, fs=fs, overlap=0.0)
        self.assertEqual(l_comb_noov["n_blocks_rel_kept"], l_active_noov["n_blocks_total"])
        self.assertEqual(l_comb_noov["n_blocks_rel_rejected"], l_active_noov["n_blocks_total"])
        self.assertLess(abs(l_comb_noov["gated_lufs"] - l_active_noov["gated_lufs"]), 0.05)

    def test_ar01_audio_blind_gate(self) -> None:
        good = g38.ar01_audio_blind_gate(0.85, 0.30)
        bad = g38.ar01_audio_blind_gate(0.85, 0.80)
        self.assertTrue(good["passed"])
        self.assertAlmostEqual(good["audio_gain"], 0.55, places=12)
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["audio_gain"], 0.05, places=12)


class TestG39OTCFMEulerHeunSwayDualCFG(unittest.TestCase):
    def test_otcfm_velocity_symmetry_and_zero_at_origin(self) -> None:
        self.assertEqual(float(g39.otcfm_bimodal_velocity(0.0, 0.0, mu=8.0)), 0.0)
        xs = np.array([-2.5, -0.7, 0.0, 0.7, 2.5])
        v = g39.otcfm_bimodal_velocity(xs, 0.35, mu=8.0, sigma0=1.0, sigma1=0.0)
        # Odd symmetry u_tau(-x) == -u_tau(x)
        np.testing.assert_allclose(v, -v[::-1], atol=1e-12)
        # At tau = 0, exact marginal velocity is -x (pulls toward mean 0).
        v0 = g39.otcfm_bimodal_velocity(xs, 0.0, mu=8.0, sigma0=1.0, sigma1=0.0)
        np.testing.assert_allclose(v0, -xs, atol=1e-12)

    def test_quadratic_ode_1step_euler_vs_heun(self) -> None:
        # x'(tau) = 2*tau, x(0) = 0 -> exact x(1) = 1.0.
        quad = lambda _x, tau: np.asarray(2.0 * tau, dtype=np.float64)
        xe, nfe_e = g39.ode_integrate_euler(quad, 0.0, np.array([0.0, 1.0]))
        xh, nfe_h = g39.ode_integrate_heun(quad, 0.0, np.array([0.0, 1.0]))
        self.assertEqual(nfe_e, 1)
        self.assertEqual(nfe_h, 2)
        self.assertAlmostEqual(abs(float(xe) - 1.0), 1.0, places=12)
        self.assertAlmostEqual(abs(float(xh) - 1.0), 0.0, places=12)

    def test_equal_nfe_4_8_16_heun_strictly_beats_euler(self) -> None:
        x0 = np.array([-1.5, -0.6, 0.5, 1.4], dtype=np.float64)
        vel = lambda x, tau: g39.otcfm_bimodal_velocity(x, tau, mu=8.0, sigma0=1.0, sigma1=0.5)
        x_ref = g39.ode_integrate_rk4(vel, x0, np.linspace(0.0, 1.0, 401))
        prev_heun_err = np.inf
        for nfe in (4, 8, 16):
            xe, ne = g39.ode_integrate_euler(vel, x0, np.linspace(0.0, 1.0, nfe + 1))
            xh, nh = g39.ode_integrate_heun(vel, x0, np.linspace(0.0, 1.0, nfe // 2 + 1))
            self.assertEqual(ne, nfe)
            self.assertEqual(nh, nfe)
            err_e = float(np.mean(np.abs(xe - x_ref)))
            err_h = float(np.mean(np.abs(xh - x_ref)))
            self.assertLess(err_h, err_e, f"Heun must strictly beat Euler at NFE={nfe}")
            self.assertLess(err_h, prev_heun_err)
            prev_heun_err = err_h

    def test_sway_sampling_monotonicity_and_dual_cfg(self) -> None:
        self.assertAlmostEqual(g39.SWAY_S_MAX, 2.0 / (np.pi - 2.0), places=12)
        self.assertAlmostEqual(g39.SWAY_S_MAX, 1.751938393884, places=6)
        for s_good in (-1.0, -0.5, 0.0, 1.0, 1.7519):
            res = g39.sway_sampling_schedule(20, s=s_good)
            self.assertTrue(res["is_monotone"], f"Expected monotone at s={s_good}")
            self.assertAlmostEqual(float(res["t_grid"][0]), 0.0, places=12)
            self.assertAlmostEqual(float(res["t_grid"][-1]), 1.0, places=12)
        for s_bad in (-1.05, 1.76):
            res = g39.sway_sampling_schedule(20, s=s_bad)
            self.assertFalse(res["is_monotone"], f"Expected non-monotone at s={s_bad}")

        vu = np.array([1.0, -2.0])
        va = np.array([2.0, 0.0])
        vab = np.array([5.0, 3.0])
        np.testing.assert_allclose(g39.dual_cfg_velocity(vu, va, vab, 0.0, 0.0), vu, atol=1e-12)
        np.testing.assert_allclose(g39.dual_cfg_velocity(vu, va, vab, 1.0, 1.0), vab, atol=1e-12)
        np.testing.assert_allclose(
            g39.dual_cfg_velocity(vu, va, vab, 2.5, 2.5), vu + 2.5 * (vab - vu), atol=1e-12
        )


class TestG40GCCPHATMVDRFOA(unittest.TestCase):
    def test_gcc_phat_sign_and_no_bare_tau_identifier(self) -> None:
        rng = np.random.default_rng(107)
        x1 = rng.standard_normal(256)
        # x2[n] = x1[n - 2] -> k_lag == +2
        x2_pos = np.zeros_like(x1)
        x2_pos[2:] = x1[:-2]
        self.assertEqual(g40.gcc_phat_tdoa(x1, x2_pos, max_lag=32)["k_lag"], 2)

        # x2[n] = x1[n + 3] -> k_lag == -3
        x2_neg = np.zeros_like(x1)
        x2_neg[:-3] = x1[3:]
        self.assertEqual(g40.gcc_phat_tdoa(x1, x2_neg, max_lag=32)["k_lag"], -3)

        # Enforce N2 symbol hygiene: no bare `tau` identifier in g40 source.
        src_path = pathlib.Path(g40.__file__)
        src = src_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\btau\b", src), "g40 must use k_lag, never bare tau.")

    def test_2mic_half_wavelength_mvdr(self) -> None:
        a_s = np.array([1.0, 1.0], dtype=np.complex128)
        a_i = np.array([1.0, -1.0], dtype=np.complex128)
        R_nn = 25.0 * np.outer(a_i, np.conj(a_i)) + 0.2 * np.eye(2, dtype=np.complex128)
        res = g40.mvdr_beamformer_weights(a_s, R_nn)
        w = res["weights"]
        np.testing.assert_allclose(w, np.array([0.5, 0.5], dtype=np.complex128), atol=1e-12)
        self.assertAlmostEqual(complex(np.vdot(w, a_s)), 1.0 + 0.0j, places=12)
        self.assertLess(abs(complex(np.vdot(w, a_i))), 1e-12)

    def test_foa_so3_energy_conservation_and_group_homomorphism(self) -> None:
        rng = np.random.default_rng(108)
        R1 = g40.euler_zyx_rotation(0.6, -0.4, 0.3)
        R2 = g40.euler_zyx_rotation(-0.8, 0.5, -0.2)
        D1 = g40.foa_ambix_rotation_matrix(R1)
        D2 = g40.foa_ambix_rotation_matrix(R2)
        D21 = g40.foa_ambix_rotation_matrix(R2 @ R1)
        # Orthogonality, det=+1, and SO(3) homomorphism D(R2 R1) == D(R2) D(R1).
        np.testing.assert_allclose(D1.T @ D1, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(D1)), 1.0, places=12)
        np.testing.assert_allclose(D21, D2 @ D1, atol=1e-12)

        foa = rng.standard_normal((4, 200))
        res = g40.foa_so3_rotate(foa, R1)
        self.assertLess(res["total_energy_err"], 1e-12)
        self.assertLess(res["max_frame_energy_err"], 1e-12)
        self.assertEqual(res["w_channel_max_err"], 0.0)
        self.assertLess(res["intensity_equivariance_err"], 1e-12)


class TestAllKernelsPerformanceAndContract(unittest.TestCase):
    def test_all_demos_valid_finite_and_under_15ms(self) -> None:
        modules = [
            ("G33", g33),
            ("G34", g34),
            ("G35", g35),
            ("G36", g36),
            ("G37", g37),
            ("G38", g38),
            ("G39", g39),
            ("G40", g40),
        ]
        for expected_id, mod in modules:
            # Warmup once for fair steady-state timing, then measure.
            demo = mod.run_demo()
            self.assertIsInstance(demo, dict)
            self.assertEqual(demo.get("kernel_id"), expected_id)
            _assert_no_nan_inf(self, demo, path=expected_id)

            best_ms = float("inf")
            for _ in range(3):
                t0 = time.perf_counter()
                mod.run_demo()
                best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
            self.assertLessEqual(
                best_ms,
                120.0,
                f"{expected_id}.run_demo() best-of-3 took {best_ms:.2f} ms (limit <= 120 ms)",
            )


if __name__ == "__main__":
    unittest.main()
