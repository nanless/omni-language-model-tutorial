"""Independent unit tests for Chapter 10 zero-GPU cores and E10-01..E10-18."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch10.chapter10_experiments import run_all_experiments
from codes.chapters.ch10.core.data_curriculum_mixer import (
    cross_modal_grad_clip_sim,
    distributed_memory_budget,
    emilia_quality_funnel_sim,
    emilia_threshold_sweep,
    lhotse_dynamic_bucket_and_varlen,
    molora_activation_distill_compare,
    multistream_ce_loss_masked,
    temperature_scaled_mix,
    voice_tax_replay_retention,
)
from codes.chapters.ch10.core.grpo_dpo_diffro_toy import (
    audio_reward_hacking_sim,
    diffro_gumbel_softmax_step,
    diffro_temperature_bias_variance,
    dpo_duration_bias_demo,
    dpo_loss_and_grad,
    duplexpo_fcdr_windowed_update,
    duplexpo_pareto_sim,
    grpo_group_advantage_and_objective,
    grpo_zero_variance_collapse_sim,
    gspo_vs_grpo_moe_stability,
    kto_loss_and_grad,
    mgrd_rejection_and_distill_loop,
    simpo_loss_and_grad,
    simulate_moe_routing_jitter_compare,
)


class TestCh11CurriculumAndData(unittest.TestCase):
    def test_temperature_scaled_mix_exact_limits_and_boost(self):
        # 1. Exact hand-worked case: N = [100, 1], T_mix = 2 -> sqrt([100, 1]) = [10, 1] -> [10/11, 1/11]
        res_2 = temperature_scaled_mix(np.array([100.0, 1.0]), t_mix=2.0)
        self.assertAlmostEqual(float(res_2["probs"][0]), 10.0 / 11.0, places=12)
        self.assertAlmostEqual(float(res_2["probs"][1]), 1.0 / 11.0, places=12)
        self.assertAlmostEqual(res_2["low_resource_boost"], (1.0 / 11.0) / (1.0 / 101.0), places=12)

        # 2. T_mix = 1.0 recovers exact natural corpus proportions
        sizes = np.array([1200.0, 300.0, 100.0, 20.0])
        res_1 = temperature_scaled_mix(sizes, t_mix=1.0)
        self.assertTrue(np.allclose(res_1["probs"], sizes / np.sum(sizes), atol=1e-12))
        self.assertAlmostEqual(res_1["low_resource_boost"], 1.0, places=12)

        # 3. High temperature T_mix -> inf approaches uniform 1/D and maximum entropy ln(D)
        res_hot = temperature_scaled_mix(sizes, t_mix=1e5)
        self.assertLess(res_hot["l1_to_uniform"], 1e-4)
        self.assertAlmostEqual(res_hot["entropy_nats"], math.log(4.0), places=6)

        # 4. Monotonicity: raising T_mix strictly increases minority domain share
        p_t1 = float(temperature_scaled_mix(sizes, t_mix=1.0)["probs"][3])
        p_t2 = float(temperature_scaled_mix(sizes, t_mix=2.0)["probs"][3])
        p_t5 = float(temperature_scaled_mix(sizes, t_mix=5.0)["probs"][3])
        self.assertLess(p_t1, p_t2)
        self.assertLess(p_t2, p_t5)
        for temperature in (1e-3, 1e-310):
            with self.subTest(temperature=temperature), np.errstate(invalid="raise", over="raise"):
                tied = temperature_scaled_mix(np.array([20., 20., 2.]), temperature)
                np.testing.assert_allclose(tied["probs"], [.5, .5, 0.], atol=1e-12)
                self.assertAlmostEqual(tied["entropy_nats"], math.log(2.))

    def test_voice_tax_replay_boundaries_and_antiforgetting(self):
        # Exact ODE boundary conditions: rho=1 => zero text forgetting, zero audio learned
        vt = voice_tax_replay_retention(np.array([0.0, 0.5, 1.0]), n_steps=1000, text_base_acc=0.80)
        self.assertAlmostEqual(float(vt["text_acc"][2]), 0.80, places=12)
        self.assertAlmostEqual(float(vt["voice_tax_drop"][2]), 0.0, places=12)
        self.assertAlmostEqual(float(vt["audio_acc"][2]), 0.0, places=12)
        # rho=0 suffers severe forgetting compared to rho=0.5
        self.assertLess(float(vt["text_acc"][0]), float(vt["text_acc"][1]) - 0.15)
        # 50% replay beats both extremes on joint harmonic score
        self.assertGreater(float(vt["joint_harmonic"][1]), float(vt["joint_harmonic"][0]))
        self.assertGreater(float(vt["joint_harmonic"][1]), float(vt["joint_harmonic"][2]))
        # The same 5% replay share can be on either side of a 15-point loss.
        for steps, expected in ((100, .09646193), (1000, .39204377)):
            with self.subTest(steps=steps):
                actual = voice_tax_replay_retention(np.array([.05]), n_steps=steps)
                self.assertAlmostEqual(actual["voice_tax_drop"][0], expected, places=7)

        # Five anti-forgetting mechanisms: MoLoRA has strictly zero text-route KL drift
        af = molora_activation_distill_compare(seed=2026)
        self.assertAlmostEqual(af["molora_frozen"]["text_kl_drift"], 0.0, places=12)
        self.assertAlmostEqual(af["molora_frozen"]["text_acc"], af["base_text_acc"], places=12)
        # All 4 defenses retain much more text accuracy than naive full FT
        self.assertGreater(af["text_replay_50"]["text_acc"], af["naive_full_ft"]["text_acc"] + 0.10)
        self.assertGreater(af["self_gen_kl_distill"]["text_acc"], af["naive_full_ft"]["text_acc"] + 0.15)
        self.assertGreater(af["self_gen_kl_distill"]["audio_acc"], 0.80)

    def test_emilia_funnel_multistream_masking_and_packing(self):
        # Funnel survival must be monotonically non-increasing; purity must rise dramatically
        fn = emilia_quality_funnel_sim(n_clips=2000, dnsmos_threshold=3.0, seed=2026)
        counts = [s["clips"] for s in fn["stages"]]
        self.assertTrue(all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1)))
        self.assertGreater(fn["final_clean_precision"], fn["raw_clean_precision"] + 0.30)
        self.assertLess(fn["final_noise_contamination"], 0.15)
        self.assertGreaterEqual(fn["final_mean_dnsmos"], 3.0)

        # Sweeping DNSMOS threshold upward reduces hour retention while raising final mean MOS
        sw = emilia_threshold_sweep(thresholds=(2.2, 3.0, 3.8), n_clips=2000, seed=2026)
        rets = [r["hour_retention_ratio"] for r in sw["rows"]]
        mos = [r["final_mean_dnsmos"] for r in sw["rows"]]
        self.assertTrue(rets[0] >= rets[1] >= rets[2])
        self.assertTrue(mos[0] <= mos[1] <= mos[2])

        # Multi-stream masking: audio_loss_enabled=False zeroes audio loss & semantic share exactly
        rng = np.random.default_rng(11)
        lt = rng.normal(0.0, 1.0, size=(10, 16))
        tt = rng.integers(0, 16, size=10)
        pm = np.array([False, True] * 5)
        lr = rng.normal(0.0, 1.0, size=(8, 10, 32))
        tr = rng.integers(0, 32, size=(8, 10))
        s1 = multistream_ce_loss_masked(lt, tt, pm, lr, tr, audio_loss_enabled=False)
        s2 = multistream_ce_loss_masked(lt, tt, pm, lr, tr, alpha_sem=10.0, alpha_aco=1.0, audio_loss_enabled=True)
        self.assertEqual(s1["loss_audio_weighted"], 0.0)
        self.assertEqual(s1["sem_weight_share"], 0.0)
        self.assertAlmostEqual(s2["sem_weight_share"], 10.0 / 17.0, places=12)

        # P1-17: guard alpha_sem=alpha_aco=0, all-pad text zero weight, and Eq. (10-7) joint weight scaling
        s_zero_aud = multistream_ce_loss_masked(
            lt, tt, pm, lr, tr, alpha_txt=1.0, alpha_sem=0.0, alpha_aco=0.0, audio_loss_enabled=True
        )
        self.assertFalse(math.isnan(s_zero_aud["total_loss"]))
        self.assertAlmostEqual(s_zero_aud["loss_audio_weighted"], 0.0, places=12)
        self.assertAlmostEqual(s_zero_aud["total_loss"], s_zero_aud["loss_txt_weighted"], places=12)

        pm_all_pad = np.ones(10, dtype=bool)
        s_all_pad = multistream_ce_loss_masked(
            lt, tt, pm_all_pad, lr, tr, alpha_txt=1.0, alpha_sem=2.0, alpha_aco=1.0, pad_weight=0.0, audio_loss_enabled=True
        )
        self.assertFalse(math.isnan(s_all_pad["loss_txt_weighted"]))
        self.assertFalse(math.isnan(s_all_pad["total_loss"]))
        self.assertAlmostEqual(s_all_pad["loss_txt_weighted"], 0.0, places=12)
        self.assertAlmostEqual(s_all_pad["total_loss"], s_all_pad["loss_audio_weighted"], places=12)

        # Scaling (alpha_sem, alpha_aco) jointly by 10x must move total_loss closer to loss_audio_weighted per Eq. (10-7)
        s_small_a = multistream_ce_loss_masked(
            lt, tt, pm, lr, tr, alpha_txt=1.0, alpha_sem=0.1, alpha_aco=0.01, audio_loss_enabled=True
        )
        s_big_a = multistream_ce_loss_masked(
            lt, tt, pm, lr, tr, alpha_txt=1.0, alpha_sem=10.0, alpha_aco=1.0, audio_loss_enabled=True
        )
        self.assertAlmostEqual(s_small_a["loss_audio_weighted"], s_big_a["loss_audio_weighted"], places=10)
        self.assertLess(
            abs(s_big_a["total_loss"] - s_big_a["loss_audio_weighted"]),
            abs(s_small_a["total_loss"] - s_small_a["loss_audio_weighted"]),
        )

        # Lhotse DynamicCutSampler & FlashAttention varlen packing beat naive fixed batching
        durs = np.clip(rng.lognormal(1.8, 0.8, size=300), 1.0, 40.0)
        pk = lhotse_dynamic_bucket_and_varlen(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=120.0)
        self.assertLess(pk["lhotse_pad_waste"], pk["naive_pad_waste"] * 0.5)
        self.assertLess(pk["varlen_pad_waste"], pk["lhotse_pad_waste"])
        self.assertGreater(pk["attn_flop_speedup_varlen_vs_naive"], 2.0)
        self.assertEqual(pk["cross_example_leakage"], 0.0)
        # A truncated sequence would falsely turn 8^2 / 4^2 into a 4x speedup.
        with self.assertRaises(ValueError):
            lhotse_dynamic_bucket_and_varlen([8.], token_rate_hz=1, pack_context_tokens=4)
        exact = lhotse_dynamic_bucket_and_varlen([8.], token_rate_hz=1, pack_context_tokens=8)
        self.assertEqual(exact["sample_cu_seqlens"], [0, 8])
        self.assertEqual(exact["attn_flop_speedup_varlen_vs_naive"], 1.)

        # Distributed memory exact 16 B/param static floor for 7B = 112.0 decimal GB
        m7_0 = distributed_memory_budget(7.0, n_gpus=1, zero_stage=0)
        m7_2 = distributed_memory_budget(7.0, n_gpus=4, zero_stage=2)
        m7_3 = distributed_memory_budget(7.0, n_gpus=4, zero_stage=3)
        self.assertAlmostEqual(m7_0["static_decimal_gb_total"], 112.0, places=6)
        self.assertGreater(m7_0["total_gib"], m7_2["total_gib"])
        self.assertGreater(m7_2["total_gib"], m7_3["total_gib"])
        self.assertTrue(m7_3["zero3_audio_head_caution"])
        self.assertFalse(m7_2["zero3_audio_head_caution"])

        gc = cross_modal_grad_clip_sim(seed=2026)
        self.assertTrue(gc["unbalanced_diverged"])
        self.assertLess(gc["balanced_final_loss"], gc["init_loss"] * 0.15)
        self.assertGreater(gc["clipped_steps"], 0)


class TestCh11OfflinePreferenceOptimization(unittest.TestCase):
    def test_dpo_simpo_kto_closed_form_and_finite_diff_gradients(self):
        # 1. DPO hand-worked closed form:
        # lw=-10, rw=-12 -> diff_w=+2; ll=-14, rl=-13 -> diff_l=-1; beta=0.2 => margin = 0.2*(2 - (-1)) = 0.6
        # loss = ln(1 + exp(-0.6))
        dpo = dpo_loss_and_grad(-10.0, -14.0, -12.0, -13.0, beta=0.2)
        self.assertAlmostEqual(float(dpo["margin"]), 0.6, places=12)
        self.assertAlmostEqual(float(dpo["loss"]), math.log(1.0 + math.exp(-0.6)), places=12)
        # Degenerate pi == pi_ref => exact loss = ln(2)
        dpo_eq = dpo_loss_and_grad(-12.0, -13.0, -12.0, -13.0, beta=0.2)
        self.assertAlmostEqual(float(dpo_eq["loss"]), math.log(2.0), places=12)

        # Finite-difference check for DPO vectorized batch
        rng = np.random.default_rng(19)
        lw = rng.uniform(-20.0, -5.0, size=4)
        ll = rng.uniform(-20.0, -5.0, size=4)
        rw = rng.uniform(-20.0, -5.0, size=4)
        rl = rng.uniform(-20.0, -5.0, size=4)
        res = dpo_loss_and_grad(lw, ll, rw, rl, beta=0.15)
        eps = 1e-6
        for i in range(4):
            lwp, lwm = lw.copy(), lw.copy()
            lwp[i] += eps
            lwm[i] -= eps
            num_w = (dpo_loss_and_grad(lwp, ll, rw, rl, 0.15)["loss"] - dpo_loss_and_grad(lwm, ll, rw, rl, 0.15)["loss"]) / (2.0 * eps)
            self.assertAlmostEqual(float(res["grad_logp_w"][i]), num_w, places=7)

            llp, llm = ll.copy(), ll.copy()
            llp[i] += eps
            llm[i] -= eps
            num_l = (dpo_loss_and_grad(lw, llp, rw, rl, 0.15)["loss"] - dpo_loss_and_grad(lw, llm, rw, rl, 0.15)["loss"]) / (2.0 * eps)
            self.assertAlmostEqual(float(res["grad_logp_l"][i]), num_l, places=7)

        # 2. SimPO exact length-scaling invariance & gradient check
        s1 = simpo_loss_and_grad(-176.0, -108.0, 160, 80, beta=2.0, gamma=0.3)
        s2 = simpo_loss_and_grad(-352.0, -216.0, 320, 160, beta=2.0, gamma=0.3)
        # avg_w = -1.10, avg_l = -1.35 -> margin = 2.0 * (-1.10 - (-1.35)) - 0.3 = 0.2
        self.assertAlmostEqual(float(s1["margin"]), 0.2, places=12)
        self.assertAlmostEqual(float(s1["loss"]), float(s2["loss"]), places=12)
        num_sw = (
            simpo_loss_and_grad(-176.0 + eps, -108.0, 160, 80, 2.0, 0.3)["loss"]
            - simpo_loss_and_grad(-176.0 - eps, -108.0, 160, 80, 2.0, 0.3)["loss"]
        ) / (2.0 * eps)
        self.assertAlmostEqual(float(s1["grad_logp_w"]), num_sw, places=7)

        # Duration bias demo: raw sum favors short losing clip while SimPO favors expressive winner
        db = dpo_duration_bias_demo()
        self.assertLess(db["raw_seq_gap"], 0.0)
        self.assertGreater(db["simpo_margin"], 0.0)

        # 3. KTO gradient check with fixed z_ref (stop-gradient baseline)
        lp = np.array([-8.0, -10.0, -12.0, -9.0])
        rp = np.array([-8.5, -9.5, -11.0, -9.5])
        des = np.array([True, False, False, True])
        kto = kto_loss_and_grad(lp, rp, des, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.1)
        for i in range(lp.size):
            lpp, lpm = lp.copy(), lp.copy()
            lpp[i] += eps
            lpm[i] -= eps
            num = (
                kto_loss_and_grad(lpp, rp, des, 0.2, 1.0, 1.33, z_ref=0.1)["loss"]
                - kto_loss_and_grad(lpm, rp, des, 0.2, 1.0, 1.33, z_ref=0.1)["loss"]
            ) / (2.0 * eps)
            self.assertAlmostEqual(float(kto["grad_logp"][i]), num, places=7)


class TestCh11OnlineRLDiffRODuplexMGRD(unittest.TestCase):
    def test_grpo_collapse_schulman_kl_and_reward_hacking(self):
        # 1. Exact hand-worked advantages for r = [1, 1, 0, 0]: mu=0.5, sigma=0.5 => A = [+1, +1, -1, -1]
        r = np.array([1.0, 1.0, 0.0, 0.0])
        lp_old = np.full((4, 3), -1.5)
        lp_new = lp_old + np.array([[0.05, 0.02, -0.01], [0.03, 0.01, 0.00], [-0.04, 0.02, 0.00], [-0.02, -0.03, 0.01]])
        lp_ref = lp_old - 0.10
        res = grpo_group_advantage_and_objective(r, lp_new, lp_old, token_logp_ref=lp_ref, eps_clip=0.2, beta_kl=0.05, delta_std=0.0)
        self.assertTrue(np.allclose(res["advantages"], [1.0, 1.0, -1.0, -1.0], atol=1e-12))
        # Both likelihood ratios must ignore padding before any exponentiation.
        for pad in (-1000., 1000., -np.inf):
            with self.subTest(pad=pad), np.errstate(invalid="raise", over="raise"):
                padded = grpo_group_advantage_and_objective(
                    r, np.pad(lp_new, ((0, 0), (0, 1)), constant_values=pad),
                    np.pad(lp_old, ((0, 0), (0, 1))), np.pad(lp_ref, ((0, 0), (0, 1))),
                    mask=np.tile([1, 1, 1, 0], (4, 1)), beta_kl=.05, delta_std=0.,
                )
                for field in ("loss", "grad_l2_norm", "mean_kl", "clipped_frac"):
                    self.assertAlmostEqual(padded[field], res[field], places=12)
                np.testing.assert_allclose(padded["grad_loss_logp_new"][:, :3], res["grad_loss_logp_new"])
                self.assertTrue(np.all(padded["grad_loss_logp_new"][:, 3] == 0))
        # Schulman k3 KL is strictly non-negative everywhere
        self.assertGreaterEqual(res["mean_kl"], 0.0)

        # Finite-difference gradient check inside unclipped interior
        eps = 1e-6
        for j in range(4):
            for t in range(3):
                p_mat, m_mat = lp_new.copy(), lp_new.copy()
                p_mat[j, t] += eps
                m_mat[j, t] -= eps
                num = (
                    grpo_group_advantage_and_objective(r, p_mat, lp_old, lp_ref, eps_clip=0.2, beta_kl=0.05, delta_std=0.0)["loss"]
                    - grpo_group_advantage_and_objective(r, m_mat, lp_old, lp_ref, eps_clip=0.2, beta_kl=0.05, delta_std=0.0)["loss"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(res["grad_loss_logp_new"][j, t]), num, places=7)

        # 2. Zero-variance collapse: all-equal rewards => zero advantage & zero gradient (when beta_kl=0)
        tie = grpo_group_advantage_and_objective(np.full(4, 1.0), lp_new, lp_old, token_logp_ref=None, beta_kl=0.0)
        self.assertTrue(tie["zero_variance_collapse"])
        self.assertEqual(tie["grad_l2_norm"], 0.0)

        # Analytic collapse probability P = p^G + (1-p)^G at p=0.5, G=8 is 2*(0.5^8) = 1/128
        coll = grpo_zero_variance_collapse_sim(np.array([0.5]), group_size=8, n_trials=2000, seed=7)
        self.assertAlmostEqual(float(coll["analytic_collapse_prob"][0]), 1.0 / 128.0, places=12)
        self.assertLess(coll["max_mc_err"], 0.02)

        # 3. Reward hacking: WER-only lowers WER further but suffers MOS collapse vs balanced guardrail
        hack = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.0, beta_kl=0.001)
        safe = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.8, beta_kl=0.025)
        self.assertLess(hack["final_wer"], hack["start_wer"])
        self.assertGreater(hack["mos_drop_from_peak"], 0.30)
        self.assertGreater(safe["final_mos"], hack["final_mos"] + 0.35)

    def test_gspo_moe_stability_and_diffro_gradients(self):
        old = np.full((2, 1), -2.)
        for width, expected in ((.2, .05), (.0004, .0002)):
            with self.subTest(width=width):
                step = gspo_vs_grpo_moe_stability(
                    old + np.log([[1.1], [1.]]), old, [1., 0.], eps_gspo=width, delta_std=0.,
                )
                np.testing.assert_allclose(step["seq_ratios"], step["token_ratios"][:, 0])
                self.assertAlmostEqual(step["j_grpo"], .05)
                self.assertAlmostEqual(step["j_gspo"], expected)

        # GSPO exact sequence ratio: log-diffs [1.0, -1.0] have mean 0 -> s_seq == 1.0 despite token spike e^1
        lp_old = np.zeros((2, 2))
        lp_new = np.array([[1.0, -1.0], [-0.8, 0.8]])
        g = gspo_vs_grpo_moe_stability(lp_new, lp_old, np.array([1.0, 0.0]), eps_grpo=0.2, eps_gspo=4e-4)
        self.assertTrue(np.allclose(g["seq_ratios"], [1.0, 1.0], atol=1e-12))
        self.assertAlmostEqual(g["token_ratio_max"], math.e, places=12)

        # Finite-diff gradient check for GSPO inside clipping window
        lp_small = np.array([[1e-4, -5e-5], [-1e-4, 5e-5]])
        g_in = gspo_vs_grpo_moe_stability(lp_small, lp_old, np.array([1.0, 0.0]), eps_gspo=4e-4)
        eps = 1e-6
        for j in range(2):
            for t in range(2):
                pp, pm = lp_small.copy(), lp_small.copy()
                pp[j, t] += eps
                pm[j, t] -= eps
                num = (
                    gspo_vs_grpo_moe_stability(pp, lp_old, np.array([1.0, 0.0]), eps_gspo=4e-4)["loss_gspo"]
                    - gspo_vs_grpo_moe_stability(pm, lp_old, np.array([1.0, 0.0]), eps_gspo=4e-4)["loss_gspo"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(g_in["grad_loss_gspo"][j, t]), num, places=7)

        # P0-10: Monte Carlo MoE routing jitter without artificial zero-mean centering:
        # genuine O(sqrt(L)) CLT std reduction (~25-35x for L=128) and sqrt(L) scaling when L quadruples
        mc = simulate_moe_routing_jitter_compare(group_size=8, seq_len=128, jitter_prob=0.10, seed=2026)
        self.assertGreater(mc["std_reduction_factor"], 20.0)
        self.assertLess(mc["std_reduction_factor"], 50.0)
        mc_long = simulate_moe_routing_jitter_compare(group_size=8, seq_len=512, jitter_prob=0.10, seed=2026)
        self.assertLess(mc_long["mean_seq_ratio_std"], mc["mean_seq_ratio_std"] * 0.65)

        # DiffRO soft Gumbel-Softmax exact analytical gradient vs finite difference (MTR + KL)
        rng = np.random.default_rng(42)
        z = rng.normal(0.0, 0.6, size=(2, 5))
        z_ref = rng.normal(0.0, 0.4, size=(2, 5))
        e_mtr = rng.normal(0.0, 0.8, size=(5, 3))
        e_tgt = rng.normal(0.0, 0.5, size=(2, 3))
        g_noise = rng.normal(0.0, 0.5, size=(2, 5))
        d_res = diffro_gumbel_softmax_step(
            z, e_mtr, e_tgt, t_g=0.7, ref_logits=z_ref, beta_kl=0.15, gumbel_noise=g_noise, straight_through=False
        )
        for t in range(2):
            for v in range(5):
                zp, zm = z.copy(), z.copy()
                zp[t, v] += eps
                zm[t, v] -= eps
                num = (
                    diffro_gumbel_softmax_step(
                        zp, e_mtr, e_tgt, t_g=0.7, ref_logits=z_ref, beta_kl=0.15,
                        gumbel_noise=g_noise, straight_through=False,
                    )["loss_total"]
                    - diffro_gumbel_softmax_step(
                        zm, e_mtr, e_tgt, t_g=0.7, ref_logits=z_ref, beta_kl=0.15,
                        gumbel_noise=g_noise, straight_through=False,
                    )["loss_total"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(d_res["grad_z"][t, v]), num, places=7)

        # P0-11: DiffRO temperature sweep explicitly exposes separate soft vs ST variance reduction ratios
        bv = diffro_temperature_bias_variance(z[:1], e_mtr, e_tgt[:1], temps=(0.1, 1.0, 4.0), n_mc=300, seed=2026)
        v_01 = bv["rows"][0]["st_var"]
        v_10 = bv["rows"][1]["st_var"]
        self.assertGreater(v_01, v_10 * 5.0)
        row_10 = bv["rows"][1]
        self.assertIn("soft_var_reduction_vs_reinforce", row_10)
        self.assertIn("st_var_reduction_vs_reinforce", row_10)
        self.assertAlmostEqual(
            row_10["soft_var_reduction_vs_reinforce"],
            bv["reinforce_var"] / row_10["soft_var"],
            places=10,
        )
        self.assertAlmostEqual(
            row_10["st_var_reduction_vs_reinforce"],
            bv["reinforce_var"] / row_10["st_var"],
            places=10,
        )
        self.assertGreater(row_10["soft_var_reduction_vs_reinforce"], row_10["st_var_reduction_vs_reinforce"])

    def test_duplexpo_fcdr_window_isolation_and_mgrd_filter(self):
        # DuplexPO critical-window masking guarantees exact 0.0 gradient leakage on semantic tokens
        w_mask = np.zeros((4, 8), dtype=np.float64)
        w_mask[:, 2:4] = 1.0
        lp_old = np.full((4, 8), -1.5)
        lp_new = lp_old + 0.02
        dp = duplexpo_fcdr_windowed_update(
            np.array([0.0, 2.0, 4.0, 6.0]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 3.0, 6.0]),
            np.array([0.0, 0.0, 1.0, 2.0]),
            event_masks=(1.0, 0.0, 1.0),
            token_logp_new=lp_new,
            token_logp_old=lp_old,
            critical_window_mask=w_mask,
        )
        self.assertEqual(dp["semantic_grad_leakage"], 0.0)
        self.assertGreater(dp["window_grad_norm"], 0.0)
        self.assertTrue(np.all(np.abs(dp["advantages_clipped"]) <= 5.0))

        # A large log ratio outside the window must never enter exp.
        a = np.array([0., 1.])
        z = np.zeros(2)
        window = np.array([[1., 0.], [1., 0.]])
        lp = np.full((2, 2), -1.)
        old = lp.copy()
        old[1, 1] = -1000.
        with np.errstate(over="raise", invalid="raise"):
            masked = duplexpo_fcdr_windowed_update(a, z, z, z, (1, 0, 1), lp, old, window)
        self.assertAlmostEqual(masked["loss"], 0., places=12)
        self.assertEqual(masked["semantic_grad_leakage"], 0.)
        np.testing.assert_allclose(masked["grad_loss"], [[-.25, 0.], [.25, 0.]], atol=1e-7)
        full = np.ones_like(window)
        empty = duplexpo_fcdr_windowed_update(a, z, z, z, (1, 0, 1), lp, lp, full)
        self.assertIsNone(empty["semantic_grad_leakage"])
        fixed = duplexpo_fcdr_windowed_update(
            a, z, z, z, (1, 0, 1), lp, lp, full, semantic_eval_mask=(window == 0),
        )
        self.assertAlmostEqual(fixed["semantic_grad_leakage"], .25, places=7)

        par = duplexpo_pareto_sim(n_steps=50)
        self.assertGreaterEqual(par["final_yield_duplexpo"], 0.987)
        self.assertGreater(par["reasoning_saved_pp"], 5.0)

        # MGRD flips lucky surrogate advantage below acoustic-grounded advantage & purifies retained set
        mgrd = mgrd_rejection_and_distill_loop(
            np.array([1, 1, 1, 0, 0]),
            np.array([0.90, 0.85, 0.20, 0.50, 0.20]),
            np.array([1, 1, 1, 1, 1]),
            grounding_threshold=0.65,
        )
        self.assertEqual(mgrd["n_naive_keep"], 3)
        self.assertEqual(mgrd["n_mgrd_keep"], 2)
        self.assertEqual(mgrd["n_surrogate_rejected"], 1)
        self.assertGreater(mgrd["att_mean_adv_mgrd"], mgrd["surrogate_mean_adv_mgrd"] + 0.5)


class TestCh11AllExperimentsRunner(unittest.TestCase):
    def test_all_18_experiments_fast_and_complete(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 18)
        for eid in [*(f"E12-{i:02d}" for i in range(1, 11)), *(f"E13-{i:02d}" for i in range(1, 9))]:
            self.assertIn(eid, res)
        self.assertLessEqual(elapsed, 5.0, f"Chapter 10 experiments took {elapsed:.3f} s (> 5.0 s budget)")
        self.assertLess(res["E12-08"]["grad_fd_err"], 1e-8)
        self.assertLess(res["E12-08"]["ref_limit_err"], 1e-12)
        self.assertLess(res["E12-09"]["length_scale_invariance_err"], 1e-12)
        self.assertLess(res["E12-10"]["grad_fd_max_err"], 1e-8)
        self.assertLess(res["E13-04"]["soft_grad_fd_max_err"], 1e-8)
        self.assertEqual(res["E13-05"]["semantic_grad_leakage"], 0.0)


if __name__ == "__main__":
    unittest.main()
