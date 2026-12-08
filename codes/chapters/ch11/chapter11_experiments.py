"""Chapter 11 runnable zero-GPU experiments E11-01 through E11-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments
"""
from __future__ import annotations

import math

import numpy as np

from codes.chapters.ch11.core.data_curriculum_mixer import (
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
from codes.chapters.ch11.core.grpo_dpo_diffro_toy import (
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


def run_all_experiments() -> dict[str, dict]:
    """Execute E11-01..E11-18 deterministically on CPU (<= 0.5 s) and return summaries."""
    out: dict[str, dict] = {}
    rng = np.random.default_rng(2026)

    # -----------------------------------------------------------------------
    # Section 11.1: Multi-Stage Curriculum, Temperature Mixing & Anti-Forgetting
    # -----------------------------------------------------------------------

    # E11-01: Temperature-scaled multi-domain mixing p_d ~ N_d^(1 / T_mix)
    # 4 domains in billions of tokens: Text 2600B, Speech 1800B, General Audio 400B, Dialect 50B
    domain_sizes = np.array([2600.0, 1800.0, 400.0, 50.0], dtype=np.float64)
    mix_t1 = temperature_scaled_mix(domain_sizes, t_mix=1.0)
    mix_t2 = temperature_scaled_mix(domain_sizes, t_mix=2.0)
    mix_t5 = temperature_scaled_mix(domain_sizes, t_mix=5.0)
    mix_tinf = temperature_scaled_mix(domain_sizes, t_mix=1000.0)
    # Hand-calculable 2-domain toy: N = [100, 1], T_mix = 2 -> sqrt([100, 1]) = [10, 1] -> [10/11, 1/11]
    toy_mix = temperature_scaled_mix(np.array([100.0, 1.0]), t_mix=2.0)
    out["E11-01"] = {
        "toy_p_small_t2": round(float(toy_mix["probs"][1]), 6),
        "toy_boost_t2": round(float(toy_mix["low_resource_boost"]), 6),
        "dialect_share_t1": round(float(mix_t1["probs"][3]), 5),
        "dialect_share_t2": round(float(mix_t2["probs"][3]), 5),
        "dialect_share_t5": round(float(mix_t5["probs"][3]), 5),
        "dialect_boost_t2": round(float(mix_t2["low_resource_boost"]), 4),
        "dialect_boost_t5": round(float(mix_t5["low_resource_boost"]), 4),
        "l1_to_uniform_t1000": round(float(mix_tinf["l1_to_uniform"]), 6),
    }

    # E11-02: Voice Tax text-replay retention dynamics across rho_txt in [0, 1]
    rhos = np.array([0.0, 0.1, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    vt = voice_tax_replay_retention(rhos, n_steps=1000)
    fine_rhos = np.linspace(0.0, 1.0, 101)
    vt_fine = voice_tax_replay_retention(fine_rhos, n_steps=1000)
    out["E11-02"] = {
        "text_acc_rho00": round(float(vt["text_acc"][0]), 4),
        "audio_acc_rho00": round(float(vt["audio_acc"][0]), 4),
        "voice_tax_drop_rho00": round(float(vt["voice_tax_drop"][0]), 4),
        "text_acc_rho50": round(float(vt["text_acc"][3]), 4),
        "audio_acc_rho50": round(float(vt["audio_acc"][3]), 4),
        "voice_tax_drop_rho50": round(float(vt["voice_tax_drop"][3]), 4),
        "text_acc_rho100": round(float(vt["text_acc"][5]), 4),
        "audio_acc_rho100": round(float(vt["audio_acc"][5]), 4),
        "optimal_replay_ratio": round(float(vt_fine["optimal_replay_ratio"]), 2),
        "optimal_joint_score": round(float(vt_fine["optimal_joint_score"]), 4),
    }

    # E11-03: Five anti-forgetting defenses head-to-head
    af = molora_activation_distill_compare(seed=2026)
    out["E11-03"] = {
        "naive_text_acc": round(af["naive_full_ft"]["text_acc"], 4),
        "naive_audio_acc": round(af["naive_full_ft"]["audio_acc"], 4),
        "replay50_text_acc": round(af["text_replay_50"]["text_acc"], 4),
        "replay50_audio_acc": round(af["text_replay_50"]["audio_acc"], 4),
        "molora_text_acc": round(af["molora_frozen"]["text_acc"], 4),
        "molora_text_kl_drift": round(af["molora_frozen"]["text_kl_drift"], 8),
        "molora_audio_acc": round(af["molora_frozen"]["audio_acc"], 4),
        "salmonn_text_acc": round(af["salmonn_act_tune"]["text_acc"], 4),
        "salmonn_audio_acc": round(af["salmonn_act_tune"]["audio_acc"], 4),
        "distill_text_acc": round(af["self_gen_kl_distill"]["text_acc"], 4),
        "distill_audio_acc": round(af["self_gen_kl_distill"]["audio_acc"], 4),
        "distill_xmod_kl": round(af["self_gen_kl_distill"]["cross_modal_kl"], 4),
    }

    # -----------------------------------------------------------------------
    # Section 11.2: Emilia-Pipe Funnel, Multi-Stream Masking & Sequence Packing
    # -----------------------------------------------------------------------

    # E11-04: Emilia-Pipe 6-stage quality funnel simulation
    fn = emilia_quality_funnel_sim(n_clips=4000, dnsmos_threshold=3.0, seed=2026)
    out["E11-04"] = {
        "raw_hours": round(fn["total_raw_hours"], 2),
        "retained_hours": round(fn["final_retained_hours"], 2),
        "hour_retention_ratio": round(fn["hour_retention_ratio"], 4),
        "raw_clean_precision": round(fn["raw_clean_precision"], 4),
        "final_clean_precision": round(fn["final_clean_precision"], 4),
        "raw_noise_contamination": round(fn["raw_noise_contamination"], 4),
        "final_noise_contamination": round(fn["final_noise_contamination"], 4),
        "raw_mean_dnsmos": round(fn["raw_mean_dnsmos"], 3),
        "final_mean_dnsmos": round(fn["final_mean_dnsmos"], 3),
        "final_mean_wer": round(fn["final_mean_wer"], 4),
    }

    # E11-05: Emilia DNSMOS threshold Pareto sweep
    sw = emilia_threshold_sweep(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0), n_clips=4000, seed=2026)
    out["E11-05"] = {
        f"thr_{r['dnsmos_threshold']:.1f}": {
            "hour_ret": round(r["hour_retention_ratio"], 4),
            "precision": round(r["final_clean_precision"], 4),
            "mean_mos": round(r["final_mean_dnsmos"], 3),
        }
        for r in sw["rows"]
    }

    # E11-06: Multi-stream masked CE (Moshi padding/semantic weighting + MiMo Stage-1 vs Stage-2)
    t_ms, v_txt, q_cb, v_aud = 20, 32, 8, 64
    logits_txt = rng.normal(0.0, 1.0, size=(t_ms, v_txt))
    targets_txt = rng.integers(0, v_txt, size=t_ms)
    pad_mask = np.arange(t_ms) % 2 == 1  # 50% padding tokens
    logits_rvq = rng.normal(0.0, 1.0, size=(q_cb, t_ms, v_aud))
    targets_rvq = rng.integers(0, v_aud, size=(q_cb, t_ms))
    # Give semantic codebook slightly lower loss to highlight weighting cleanly
    logits_rvq[0, np.arange(t_ms), targets_rvq[0]] += 1.5
    ms_s1 = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=10.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=False,
    )
    ms_s2 = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=10.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=True,
    )
    ms_s2_equal = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=1.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=True,
    )
    out["E11-06"] = {
        "stage1_txt_loss": round(ms_s1["loss_txt_weighted"], 5),
        "stage1_audio_loss": round(ms_s1["loss_audio_weighted"], 5),
        "stage2_sem_loss_raw": round(ms_s2["loss_sem_raw"], 5),
        "stage2_aco_loss_raw": round(ms_s2["loss_aco_raw"], 5),
        "stage2_weighted_audio_loss": round(ms_s2["loss_audio_weighted"], 5),
        "stage2_equal_audio_loss": round(ms_s2_equal["loss_audio_weighted"], 5),
        "stage2_sem_weight_share": round(ms_s2["sem_weight_share"], 4),
        "stage2_total_loss_eq11_7": round(ms_s2["total_loss"], 5),
    }

    # E11-07: Lhotse DynamicCutSampler vs Naive fixed batching vs FlashAttention varlen packing
    durs = np.clip(rng.lognormal(mean=1.85, sigma=0.78, size=512), 1.0, 45.0)
    pk = lhotse_dynamic_bucket_and_varlen(
        durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=120.0,
        pack_context_tokens=2048, n_buckets=8,
    )
    out["E11-07"] = {
        "naive_pad_waste": round(pk["naive_pad_waste"], 4),
        "lhotse_pad_waste": round(pk["lhotse_pad_waste"], 4),
        "varlen_pad_waste": round(pk["varlen_pad_waste"], 4),
        "varlen_utilization": round(pk["varlen_utilization"], 4),
        "attn_flop_speedup_lhotse": round(pk["attn_flop_speedup_lhotse_vs_naive"], 2),
        "attn_flop_speedup_varlen": round(pk["attn_flop_speedup_varlen_vs_naive"], 2),
        "cross_example_leakage": pk["cross_example_leakage"],
    }

    # -----------------------------------------------------------------------
    # Section 11.3: Offline Preference Optimization (DPO, SimPO, KTO)
    # -----------------------------------------------------------------------

    # E11-08: DPO 1D hand-worked toy, reference limit ln(2), finite-diff grad & duration bias
    dpo_toy = dpo_loss_and_grad(logp_w=-10.0, logp_l=-14.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=0.2)
    dpo_ref = dpo_loss_and_grad(logp_w=-12.0, logp_l=-13.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=0.2)
    eps = 1e-6
    num_gw = (
        dpo_loss_and_grad(-10.0 + eps, -14.0, -12.0, -13.0, beta=0.2)["loss"]
        - dpo_loss_and_grad(-10.0 - eps, -14.0, -12.0, -13.0, beta=0.2)["loss"]
    ) / (2.0 * eps)
    dur_bias = dpo_duration_bias_demo()
    out["E11-08"] = {
        "toy_margin": round(float(dpo_toy["margin"]), 6),
        "toy_loss": round(float(dpo_toy["loss"]), 6),
        "toy_grad_w": round(float(dpo_toy["grad_logp_w"]), 6),
        "grad_fd_err": abs(float(dpo_toy["grad_logp_w"]) - num_gw),
        "ref_limit_loss": round(float(dpo_ref["loss"]), 6),
        "ref_limit_err": abs(float(dpo_ref["loss"]) - math.log(2.0)),
        "raw_seq_gap_duration_bias": round(dur_bias["raw_seq_gap"], 2),
        "dpo_skewed_margin": round(dur_bias["dpo_skewed_margin"], 4),
    }

    # E11-09: SimPO length-normalized margin & exact length-scaling invariance
    simpo_1x = simpo_loss_and_grad(logp_w=-176.0, logp_l=-108.0, len_w=160, len_l=80, beta=2.0, gamma=0.3)
    simpo_2x = simpo_loss_and_grad(logp_w=-352.0, logp_l=-216.0, len_w=320, len_l=160, beta=2.0, gamma=0.3)
    out["E11-09"] = {
        "norm_r_w": round(float(simpo_1x["norm_r_w"]), 4),
        "norm_r_l": round(float(simpo_1x["norm_r_l"]), 4),
        "simpo_margin": round(float(simpo_1x["margin"]), 6),
        "simpo_loss": round(float(simpo_1x["loss"]), 6),
        "length_scale_invariance_err": abs(float(simpo_1x["loss"]) - float(simpo_2x["loss"])),
    }

    # E11-10: KTO unpaired preference optimization & loss aversion asymmetry
    lp_kto = np.array([-8.0, -9.5, -11.0, -10.5, -13.0, -12.0], dtype=np.float64)
    rp_kto = np.array([-9.0, -9.5, -10.5, -11.5, -12.0, -11.5], dtype=np.float64)
    des_kto = np.array([True, True, False, False, False, False], dtype=bool)
    kto_res = kto_loss_and_grad(lp_kto, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)
    num_gkto = np.zeros_like(lp_kto)
    for i in range(lp_kto.size):
        lp_p, lp_m = lp_kto.copy(), lp_kto.copy()
        lp_p[i] += eps
        lp_m[i] -= eps
        num_gkto[i] = (
            kto_loss_and_grad(lp_p, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)["loss"]
            - kto_loss_and_grad(lp_m, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)["loss"]
        ) / (2.0 * eps)
    out["E11-10"] = {
        "kto_loss": round(kto_res["loss"], 6),
        "desirable_loss_mean": round(kto_res["desirable_loss_mean"], 6),
        "undesirable_loss_mean": round(kto_res["undesirable_loss_mean"], 6),
        "grad_fd_max_err": float(np.max(np.abs(kto_res["grad_logp"] - num_gkto))),
    }

    # -----------------------------------------------------------------------
    # Section 11.4: GRPO, Zero-Variance Collapse, Reward Hacking, GSPO, DiffRO
    # -----------------------------------------------------------------------

    # E11-11: GRPO 1D hand-worked group advantage, Schulman KL & zero-variance tie collapse
    r_hand = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lp_old_4 = np.full((4, 3), -2.0, dtype=np.float64)
    lp_new_4 = lp_old_4 + np.array([[0.10, 0.05, 0.00], [0.25, 0.00, 0.00], [-0.10, 0.00, 0.00], [-0.30, 0.00, 0.00]])
    lp_ref_4 = lp_old_4 - 0.05
    grpo_ok = grpo_group_advantage_and_objective(
        r_hand, lp_new_4, lp_old_4, token_logp_ref=lp_ref_4, eps_clip=0.2, beta_kl=0.04, delta_std=0.0
    )
    grpo_tie = grpo_group_advantage_and_objective(
        np.ones(4), lp_new_4, lp_old_4, token_logp_ref=None, eps_clip=0.2, beta_kl=0.0
    )
    # Collapse probability analytic vs Monte Carlo across difficulty p
    coll = grpo_zero_variance_collapse_sim(
        np.array([0.05, 0.20, 0.50, 0.80, 0.95]), group_size=8, n_trials=2000, seed=2026
    )
    out["E11-11"] = {
        "hand_advantages": [round(float(x), 4) for x in grpo_ok["advantages"]],
        "hand_j_grpo": round(grpo_ok["j_grpo"], 6),
        "hand_mean_kl": round(grpo_ok["mean_kl"], 6),
        "hand_clipped_frac": round(grpo_ok["clipped_frac"], 4),
        "tie_zero_var_flag": grpo_tie["zero_variance_collapse"],
        "tie_grad_norm": grpo_tie["grad_l2_norm"],
        "collapse_p05_g8": round(float(coll["analytic_collapse_prob"][0]), 4),
        "collapse_p50_g8": round(float(coll["analytic_collapse_prob"][2]), 4),
        "collapse_p95_g8": round(float(coll["analytic_collapse_prob"][4]), 4),
        "collapse_mc_max_err": round(coll["max_mc_err"], 4),
    }

    # E11-12: Audio RL WER-only reward hacking destroying prosody vs balanced guardrail
    rh_hack = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.0, beta_kl=0.001)
    rh_safe = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.8, beta_kl=0.025)
    out["E11-12"] = {
        "hack_start_wer": round(rh_hack["start_wer"], 4),
        "hack_final_wer": round(rh_hack["final_wer"], 4),
        "hack_peak_mos": round(rh_hack["peak_mos"], 4),
        "hack_final_mos": round(rh_hack["final_mos"], 4),
        "hack_mos_drop": round(rh_hack["mos_drop_from_peak"], 4),
        "hack_final_drawl": round(rh_hack["final_u_drawl"], 3),
        "safe_final_wer": round(rh_safe["final_wer"], 4),
        "safe_final_mos": round(rh_safe["final_mos"], 4),
        "safe_final_drawl": round(rh_safe["final_u_drawl"], 3),
    }

    # E11-13: GSPO sequence-level importance ratio vs GRPO under sparse MoE routing jitter
    # Hand-calculable 2-sequence, 4-token toy where routing spikes [+1.2, -1.2] cancel along sequence
    lp_old_g = np.zeros((2, 4), dtype=np.float64)
    lp_new_g = np.array([[1.20, -1.20, 0.0002, 0.0002], [-0.90, 0.90, -0.0002, -0.0002]], dtype=np.float64)
    gspo_hand = gspo_vs_grpo_moe_stability(lp_new_g, lp_old_g, np.array([1.0, 0.0]), eps_grpo=0.2, eps_gspo=4e-4)
    moe_mc = simulate_moe_routing_jitter_compare(group_size=8, seq_len=128, jitter_prob=0.10, seed=2026)
    out["E11-13"] = {
        "hand_tok_ratio_max": round(gspo_hand["token_ratio_max"], 4),
        "hand_seq_ratio_max": round(gspo_hand["seq_ratio_max"], 6),
        "mc_tok_ratio_std": round(moe_mc["mean_token_ratio_std"], 4),
        "mc_seq_ratio_std": round(moe_mc["mean_seq_ratio_std"], 6),
        "mc_std_reduction_x": round(moe_mc["std_reduction_factor"], 1),
        "mc_max_tok_spike": round(moe_mc["max_token_ratio_spike"], 2),
        "mc_max_seq_spike": round(moe_mc["max_seq_ratio_spike"], 6),
        "grpo_clipped_frac": round(moe_mc["grpo_mean_clipped_frac"], 4),
        "gspo_clipped_frac": round(moe_mc["gspo_mean_clipped_frac"], 4),
    }

    # E11-14: DiffRO Straight-Through Gumbel-Softmax finite-diff check & temperature T_g sweep
    z_d = np.array([[0.8, 0.2, -0.4, 0.5, -0.9, 0.1]], dtype=np.float64)
    z_ref_d = np.zeros_like(z_d)
    e_mtr = rng.normal(0.0, 0.8, size=(6, 4))
    e_tgt = e_mtr[0:1] + 0.1 * rng.normal(0.0, 1.0, size=(1, 4))
    g_fixed = np.array([[0.45, -0.20, 0.10, 0.30, -0.50, 0.05]], dtype=np.float64)
    diff_soft = diffro_gumbel_softmax_step(
        z_d, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
        gumbel_noise=g_fixed, straight_through=False,
    )
    num_gd = np.zeros_like(z_d)
    for v in range(z_d.shape[1]):
        zp, zm = z_d.copy(), z_d.copy()
        zp[0, v] += eps
        zm[0, v] -= eps
        num_gd[0, v] = (
            diffro_gumbel_softmax_step(
                zp, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
                gumbel_noise=g_fixed, straight_through=False,
            )["loss_total"]
            - diffro_gumbel_softmax_step(
                zm, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
                gumbel_noise=g_fixed, straight_through=False,
            )["loss_total"]
        ) / (2.0 * eps)
    bv = diffro_temperature_bias_variance(
        z_d, e_mtr, e_tgt, temps=(0.1, 0.3, 0.5, 1.0, 2.0, 4.0), n_mc=350, seed=2026
    )
    out["E11-14"] = {
        "soft_grad_fd_max_err": float(np.max(np.abs(diff_soft["grad_z"] - num_gd))),
        "reinforce_var": round(bv["reinforce_var"], 5),
        "temp_sweep": {
            f"Tg_{r['t_g']:.1f}": {
                "soft_var": round(r["soft_var"], 5),
                "st_bias": round(r["st_bias_l2"], 5),
                "st_var": round(r["st_var"], 5),
                "st_cos": round(r["st_grad_cos"], 4),
                "soft_var_red_vs_rf": round(r["soft_var_reduction_vs_reinforce"], 2),
                "st_var_red_vs_rf": round(r["st_var_reduction_vs_reinforce"], 2),
            }
            for r in bv["rows"]
        },
    }

    # -----------------------------------------------------------------------
    # Section 11.5 [★★]: DuplexPO FCDR, MGRD Filtering & Distributed Systems
    # -----------------------------------------------------------------------

    # E11-15: DuplexPO FCDR critical-window masking & Pareto frontier
    onset_err = np.array([0.0, 1.0, 3.0, 6.0], dtype=np.float64)
    bc_hit = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    tail_f = np.array([0.0, 1.0, 4.0, 8.0], dtype=np.float64)
    chatter = np.array([0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    lp_old_dp = np.full((4, 10), -1.8, dtype=np.float64)
    lp_new_dp = lp_old_dp + rng.normal(0.0, 0.05, size=(4, 10))
    # Only tokens [2, 3, 4] belong to Dynamics-Critical Window W_i; tokens [0,1,5..9] are semantic
    w_mask = np.zeros((4, 10), dtype=np.float64)
    w_mask[:, 2:5] = 1.0
    dp_upd = duplexpo_fcdr_windowed_update(
        onset_err, bc_hit, tail_f, chatter, event_masks=(1.0, 0.0, 1.0),
        token_logp_new=lp_new_dp, token_logp_old=lp_old_dp, critical_window_mask=w_mask,
    )
    dp_par = duplexpo_pareto_sim(n_steps=50)
    out["E11-15"] = {
        "r_fcd": [round(float(x), 4) for x in dp_upd["r_fcd"]],
        "adv_clipped": [round(float(x), 4) for x in dp_upd["advantages_clipped"]],
        "semantic_grad_leakage": dp_upd["semantic_grad_leakage"],
        "window_grad_norm": round(dp_upd["window_grad_norm"], 5),
        "naive_final_yield": round(dp_par["final_yield_naive"], 4),
        "naive_final_sem": round(dp_par["final_sem_naive"], 4),
        "duplexpo_final_yield": round(dp_par["final_yield_duplexpo"], 4),
        "duplexpo_final_sem": round(dp_par["final_sem_duplexpo"], 4),
        "reasoning_saved_pp": round(dp_par["reasoning_saved_pp"], 2),
    }

    # E11-16: MGRD acoustic-grounded rejection filter & composite RLVR separation
    # 8 rollouts: 3 true acoustic-grounded correct, 2 lucky text-surrogate shortcuts, 3 wrong
    acc_m = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=np.float64)
    grd_m = np.array([0.92, 0.85, 0.78, 0.22, 0.18, 0.60, 0.30, 0.15], dtype=np.float64)
    fmt_m = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float64)
    mgrd = mgrd_rejection_and_distill_loop(acc_m, grd_m, fmt_m, grounding_threshold=0.65)
    out["E11-16"] = {
        "n_naive_keep": mgrd["n_naive_keep"],
        "n_mgrd_keep": mgrd["n_mgrd_keep"],
        "n_surrogate_rejected": mgrd["n_surrogate_rejected"],
        "naive_mean_grounding": round(mgrd["naive_mean_grounding"], 4),
        "mgrd_mean_grounding": round(mgrd["mgrd_mean_grounding"], 4),
        "surrogate_adv_naive": round(mgrd["surrogate_mean_adv_naive"], 4),
        "surrogate_adv_mgrd": round(mgrd["surrogate_mean_adv_mgrd"], 4),
        "att_adv_mgrd": round(mgrd["att_mean_adv_mgrd"], 4),
    }

    # E11-17: 7B & 30B-A3B MoE BF16 distributed VRAM budget (ZeRO-0/2/3, LoRA, EP)
    m7_z0 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=1, zero_stage=0, act_checkpoint=True)
    m7_z2 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=4, zero_stage=2, act_checkpoint=True)
    m7_z3 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=4, zero_stage=3, act_checkpoint=True)
    m7_lora = distributed_memory_budget(7.0, seq_len=8192, n_gpus=1, zero_stage=0, use_lora=True, act_checkpoint=True)
    m30_ep4 = distributed_memory_budget(
        30.0, seq_len=8192, n_layers=48, d_model=2048, n_gpus=8, zero_stage=2,
        ep_size=4, expert_param_frac=0.88, act_checkpoint=True,
    )
    out["E11-17"] = {
        "7b_static_decimal_gb": round(m7_z0["static_decimal_gb_total"], 1),
        "7b_zero0_1gpu_gib": round(m7_z0["total_gib"], 2),
        "7b_zero2_4gpu_gib": round(m7_z2["total_gib"], 2),
        "7b_zero3_4gpu_gib": round(m7_z3["total_gib"], 2),
        "7b_lora_1gpu_gib": round(m7_lora["total_gib"], 2),
        "30b_moe_ep4_z2_8gpu_gib": round(m30_ep4["total_gib"], 2),
    }

    # E11-18: Cross-modal gradient norm balancing & global norm clipping
    gc = cross_modal_grad_clip_sim(seed=2026)
    out["E11-18"] = {
        "init_loss": round(gc["init_loss"], 4),
        "unbalanced_diverged": gc["unbalanced_diverged"],
        "balanced_final_loss": round(gc["balanced_final_loss"], 4),
        "clipped_steps": gc["clipped_steps"],
        "max_llm_step_unbal": round(gc["max_llm_step_unbal"], 2),
        "max_llm_step_bal": round(gc["max_llm_step_bal"], 4),
    }

    return out


if __name__ == "__main__":
    results = run_all_experiments()
    for eid, summary in results.items():
        print(f"[{eid}] {summary}")
