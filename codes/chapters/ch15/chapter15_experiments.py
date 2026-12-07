"""Chapter 15 runnable zero-GPU experiments E15-01 through E15-14 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments
"""
from __future__ import annotations

import math
import time

import numpy as np

from codes.chapters.ch15.core.discrete_diffusion_toy import (
    absorbing_forward_corrupt,
    absorbing_mask_schedule,
    asymmetric_vae_bandwidth_calculator,
    block_diffusion_streaming_metrics,
    continuous_ar_exposure_bias_rollout,
    discrete_diffusion_iterative_unmask,
    discrete_vs_continuous_capacity_budget,
    exact_vs_elbo_toy_mdm,
    gaussian_ar_nll_and_kl,
    llada_tts_edit_span_mask,
    lsd_flow_map_vs_cfm,
    melle_composite_loss,
    sigma_vae_encode,
    vibevoice_stride_and_horizon,
    voxcpm_fsq_quantize_ste,
    vrpo_elbo_dpo_loss_and_grad,
    vrpo_variance_reduction_audit,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E15-01..E15-14 deterministically on CPU and return verified summaries."""
    out: dict[str, dict] = {}

    # E15-01: Discrete multi-codebook RVQ overhead vs. continuous latent capacity budget
    cap = discrete_vs_continuous_capacity_budget(
        sample_rate=24000,
        frame_rate_hz=12.5,
        n_codebooks=8,
        codebook_size=2048,
        cont_latent_dim=32,
        latent_snr_db=20.0,
        duration_s=10.0,
    )
    out["E15-01"] = {
        "compression_ratio": int(cap["compression_ratio"]),
        "discrete_bitrate_bps": round(float(cap["discrete_bitrate_bps"]), 1),
        "delay_pattern_lag_ms": round(float(cap["delay_pattern_lag_ms"]), 1),
        "flattened_10s_tokens": int(cap["flattened_token_count"]),
        "continuous_10s_frames": int(cap["continuous_frame_count"]),
        "continuous_capacity_bps": round(float(cap["continuous_capacity_bps"]), 1),
        "capacity_ratio_cont_to_disc": round(float(cap["capacity_ratio_cont_to_disc"]), 3),
    }

    # E15-02: Diagonal vs. isotropic Gaussian AR NLL & MELLE Spectrogram Flux Loss
    rng2 = np.random.default_rng(1502)
    t_mel, d_mel = 24, 16
    grid = np.linspace(0.0, 2.0 * math.pi, t_mel)[:, None]
    freq_idx = np.arange(1, d_mel + 1, dtype=np.float64)[None, :]
    y_gt = np.sin(grid * 1.2 + 0.3 * freq_idx) + 0.25 * np.cos(grid * 2.1 - 0.15 * freq_idx)
    # Isotropic vs diagonal NLL identity check on a toy frame
    z_frame = np.array([[1.2, -0.4, 0.8, -0.6]], dtype=np.float64)
    mu_frame = np.array([[1.0, -0.5, 0.6, -0.3]], dtype=np.float64)
    sigma_iso = 0.5
    lv_iso = np.full_like(z_frame, math.log(sigma_iso ** 2))
    g_diag = gaussian_ar_nll_and_kl(z_frame, mu_frame, lv_iso, prior_std=1.0)
    nll_iso_closed = 0.5 * z_frame.shape[1] * math.log(2.0 * math.pi * sigma_iso ** 2) + (
        float(np.sum((z_frame - mu_frame) ** 2)) / (2.0 * sigma_iso ** 2)
    )
    # MELLE anti-stagnation test: copying previous frame y_gt[t-1] vs dynamic trajectory prediction
    y_stagnant = np.vstack([y_gt[0:1], y_gt[:-1]])
    y_dynamic = y_gt + 0.08 * rng2.standard_normal(y_gt.shape)
    lv_zero = np.full_like(y_gt, math.log(0.25))
    loss_stag = melle_composite_loss(y_gt, y_stagnant, y_stagnant, y_stagnant, lv_zero, lam_kl=0.01, lam_flux=0.5)
    loss_dyn = melle_composite_loss(y_gt, y_dynamic, y_dynamic, y_dynamic, lv_zero, lam_kl=0.01, lam_flux=0.5)
    out["E15-02"] = {
        "iso_reduction_err": abs(float(g_diag["mean_nll"]) - nll_iso_closed),
        "stagnant_l_flux": round(loss_stag["l_flux"], 6),
        "dynamic_l_flux": round(loss_dyn["l_flux"], 6),
        "stagnant_total_loss": round(loss_stag["total_loss"], 4),
        "dynamic_total_loss": round(loss_dyn["total_loss"], 4),
    }

    # E15-03: Exposure-bias drift (no sigma-VAE) vs. sigma-VAE Lyapunov stabilization & posterior collapse
    t_roll, d_roll = 120, 8
    t_vec = np.linspace(0.0, 4.0 * math.pi, t_roll)[:, None]
    z_clean = np.sin(t_vec + np.linspace(0.0, 1.5, d_roll)[None, :])
    r_no_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.0, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_opt_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.35, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_huge_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=2.0, step_noise_std=0.035, n_trials=40, seed=1503
    )
    sv_enc = sigma_vae_encode(z_clean, c_sigma=0.35, rng=np.random.default_rng(15031))
    out["E15-03"] = {
        "critical_sigma_min": round(float(r_no_sig["critical_sigma_min"]), 4),
        "no_sigma_lambda_cl": round(float(r_no_sig["lambda_closed_loop"]), 4),
        "no_sigma_final_rms": round(float(r_no_sig["final_rms"]), 4),
        "opt_sigma_lambda_cl": round(float(r_opt_sig["lambda_closed_loop"]), 4),
        "opt_sigma_final_rms": round(float(r_opt_sig["final_rms"]), 4),
        "huge_sigma_capacity_bits_per_dim": round(float(r_huge_sig["capacity_bits_per_dim"]), 4),
        "sigma_vae_sample_snr_db": round(float(sv_enc["latent_snr_db"]), 3),
    }

    # E15-04: Microsoft VibeVoice exact [8, 5, 5, 4, 2, 2] stride chain & 90-minute 64k horizon
    vv = vibevoice_stride_and_horizon(
        sample_rate=24000, strides=(8, 5, 5, 4, 2, 2), context_tokens=65536, text_overhead_fraction=0.20
    )
    out["E15-04"] = {
        "compression_ratio": int(vv["compression_ratio"]),
        "frame_rate_hz": float(vv["frame_rate_hz"]),
        "frame_duration_ms": round(float(vv["frame_duration_ms"]), 3),
        "frames_for_90min": int(vv["frames_for_90min"]),
        "max_min_vibevoice_64k": round(float(vv["max_minutes_vibevoice_7p5hz"]), 2),
        "max_min_12p5hz_64k": round(float(vv["max_minutes_12p5hz_single_stream"]), 2),
        "max_min_50hz_8rvq_flat_64k": round(float(vv["max_minutes_50hz_8rvq_flat"]), 2),
    }

    # E15-05: Kyutai CALM LSD (arXiv:2505.18825) 1-step flow map vs. multi-step CFM ODE
    z_tgt = np.array([1.1, -0.7, 0.85, -1.25], dtype=np.float64)
    e0 = np.array([-0.6, 1.0, -0.4, 0.75], dtype=np.float64)
    lsd = lsd_flow_map_vs_cfm(z_tgt, e0, omega=2.4, cfm_steps=(1, 2, 4, 8, 16), temp_scale=0.7, cfg_weight=2.0)
    out["E15-05"] = {
        "lsd_1step_err": float(lsd["lsd_1step_err"]),
        "semigroup_err": float(lsd["semigroup_err"]),
        "lagrangian_pde_err": float(lsd["lagrangian_pde_err"]),
        "cfm_euler_1step_err": round(lsd["cfm_errors"][1]["euler_err"], 6),
        "cfm_euler_4step_err": round(lsd["cfm_errors"][4]["euler_err"], 6),
        "cfm_euler_16step_err": round(lsd["cfm_errors"][16]["euler_err"], 6),
        "cfm_midpoint_4step_err": round(lsd["cfm_errors"][4]["midpoint_err"], 6),
        "cfm_midpoint_16step_err": round(lsd["cfm_errors"][16]["midpoint_err"], 6),
    }

    # E15-06: Pocket-TTS Gaussian temperature prior (T=0.7), latent CFG & CPU real-time RTF
    out["E15-06"] = {
        "temp_0p7_std": round(float(lsd["temp_std"]), 6),
        "cfg_velocity_norm": round(float(lsd["cfg_velocity_norm"]), 4),
        "rtf_lsd_1step": round(float(lsd["rtf_lsd_1step"]), 4),
        "rtfx_lsd_1step": round(float(lsd["rtfx_lsd_1step"]), 3),
        "rtf_cfm_16step_cfg": round(float(lsd["rtf_cfm_16step_cfg"]), 4),
        "speedup_ratio": round(float(lsd["speedup_ratio"]), 3),
    }

    # E15-07: OpenBMB VoxCPM2 asymmetric 16 kHz -> 48 kHz AudioVAE V2 & 512-d L=9 FSQ
    vox = asymmetric_vae_bandwidth_calculator(
        fs_in=16000,
        fs_out=48000,
        enc_strides=(2, 5, 8, 8),
        dec_strides=(8, 6, 5, 2, 2, 2),
        patch_size=4,
        latent_dim=64,
        fsq_dim=512,
        fsq_levels=9,
    )
    rng7 = np.random.default_rng(1507)
    fsq_res = voxcpm_fsq_quantize_ste(rng7.standard_normal((16, 512)) * 1.4, levels=9)
    out["E15-07"] = {
        "r_enc": int(vox["r_enc"]),
        "r_dec": int(vox["r_dec"]),
        "asymmetry_ratio": float(vox["asymmetry_ratio"]),
        "latent_rate_hz": float(vox["latent_rate_hz"]),
        "lm_patch_rate_hz": float(vox["lm_patch_rate_hz"]),
        "bandwidth_extension_khz": float(vox["bandwidth_extension_khz"]),
        "fsq_bits_per_patch": round(float(vox["fsq_bits_per_patch"]), 2),
        "fsq_unique_levels_used": int(fsq_res["unique_levels_used"]),
    }

    # E15-08: Absorbing-mask schedule (linear vs. cosine) & forward marginal corruption check
    lin_025 = absorbing_mask_schedule(0.25, schedule="linear")
    cos_025 = absorbing_mask_schedule(0.25, schedule="cosine")
    cos_050 = absorbing_mask_schedule(0.50, schedule="cosine")
    rng8 = np.random.default_rng(1508)
    x0_big = rng8.integers(0, 16, size=20000)
    _, is_m_lin = absorbing_forward_corrupt(x0_big, tau=0.40, mask_id=16, rng=rng8, schedule="linear")
    _, is_m_cos = absorbing_forward_corrupt(x0_big, tau=0.50, mask_id=16, rng=rng8, schedule="cosine")
    out["E15-08"] = {
        "linear_tau025_weight": round(float(lin_025["elbo_weight"]), 4),
        "cosine_tau025_mask_prob": round(float(cos_025["mask_prob"]), 4),
        "cosine_tau025_weight": round(float(cos_025["elbo_weight"]), 4),
        "cosine_tau050_mask_prob": round(float(cos_050["mask_prob"]), 4),
        "empirical_mask_rate_lin040": round(float(np.mean(is_m_lin)), 4),
        "empirical_mask_rate_cos050": round(float(np.mean(is_m_cos)), 4),
    }

    # E15-09: Parallel iterative unmasking (S=1,2,4,8,16) & confidence vs. entropy vs. random
    seq_len_9, vocab_9, mask_9 = 64, 12, 12
    # Smooth structured acoustic token trajectory
    tgt_9 = (np.round(4.0 + 3.5 * np.sin(np.linspace(0.0, 3.0 * math.pi, seq_len_9))).astype(np.int64)) % vocab_9
    acc_by_steps: dict[int, float] = {}
    for st in (1, 2, 4, 8, 16):
        accs = [
            discrete_diffusion_iterative_unmask(
                tgt_9, vocab_9, mask_9, n_steps=st, schedule="cosine", strategy="confidence", seed=1509 + k
            )["token_accuracy"]
            for k in range(12)
        ]
        acc_by_steps[st] = round(float(np.mean(accs)), 4)
    ent_8 = float(np.mean([
        discrete_diffusion_iterative_unmask(
            tgt_9, vocab_9, mask_9, n_steps=8, schedule="cosine", strategy="entropy", seed=1509 + k
        )["token_accuracy"]
        for k in range(12)
    ]))
    rnd_8 = float(np.mean([
        discrete_diffusion_iterative_unmask(
            tgt_9, vocab_9, mask_9, n_steps=8, schedule="cosine", strategy="random", seed=1509 + k
        )["token_accuracy"]
        for k in range(12)
    ]))
    out["E15-09"] = {
        "confidence_acc_by_steps": acc_by_steps,
        "entropy_8step_acc": round(ent_8, 4),
        "random_8step_acc": round(rnd_8, 4),
    }

    # E15-10: Omni-Diffusion position penalty (gamma_p=0.5) & LLaDA-TTS zero-shot word editing
    seq_len_10 = 140
    tgt_10 = (np.arange(seq_len_10) // 4) % 12
    no_pen = discrete_diffusion_iterative_unmask(
        tgt_10, 12, 12, n_steps=10, schedule="linear", strategy="entropy",
        position_penalty_gamma=0.0, tail_start=100, seed=1510,
    )
    with_pen = discrete_diffusion_iterative_unmask(
        tgt_10, 12, 12, n_steps=10, schedule="linear", strategy="entropy",
        position_penalty_gamma=0.5, tail_start=100, seed=1510,
    )
    # Tail mean unmask step should shift later when position penalty gamma_p=0.5 is active
    tail_step_no_pen = float(np.mean(no_pen["unmask_order"][100:]))
    tail_step_with_pen = float(np.mean(with_pen["unmask_order"][100:]))
    # LLaDA-TTS zero-shot substitution span [40, 52) with C=5 boundary margin -> [35, 57) = 22 tokens
    edit_m = llada_tts_edit_span_mask(seq_len=100, word_start=40, word_end=52, mode="substitution", margin_sub=5)
    tgt_edit = (np.arange(100) // 3) % 12
    edit_res = discrete_diffusion_iterative_unmask(
        tgt_edit, 12, 12, n_steps=8, schedule="cosine", strategy="confidence", edit_mask=edit_m, seed=15101
    )
    out["E15-10"] = {
        "tail_unmask_step_no_penalty": round(tail_step_no_pen, 3),
        "tail_unmask_step_gamma0p5": round(tail_step_with_pen, 3),
        "edit_span_tokens_with_c5": int(np.sum(edit_m)),
        "edit_outside_changes": int(edit_res["outside_changes"]),
        "edit_infill_accuracy": round(float(edit_res["token_accuracy"]), 4),
    }

    # E15-11: Block Diffusion streaming KV cache & TTFA vs. full-sequence diffusion & AR
    bd = block_diffusion_streaming_metrics(
        seq_len=128, block_size=16, steps_per_block=4, full_diff_steps=32, frame_rate_hz=12.5, prompt_len=32
    )
    # Boundary reduction checks: B=1, S_blk=1 -> AR; B=L, S_blk=S_full (prompt_len=0) -> Full Diffusion
    bd_as_ar = block_diffusion_streaming_metrics(
        seq_len=64, block_size=1, steps_per_block=1, full_diff_steps=16, frame_rate_hz=12.5, prompt_len=16
    )
    bd_as_full = block_diffusion_streaming_metrics(
        seq_len=64, block_size=64, steps_per_block=16, full_diff_steps=16, frame_rate_hz=12.5, prompt_len=0
    )
    out["E15-11"] = {
        "full_diff_ttfa_ms": round(float(bd["full_diff_ttfa_ms"]), 2),
        "block_diff_ttfa_ms": round(float(bd["block_diff_ttfa_ms"]), 2),
        "ar_ttfa_ms": round(float(bd["ar_ttfa_ms"]), 2),
        "ttfa_speedup_block_vs_full": round(float(bd["ttfa_speedup_block_vs_full"]), 2),
        "attn_flops_reduction_block_vs_full": round(float(bd["attn_flops_reduction_block_vs_full"]), 2),
        "b1_matches_ar_total_err": abs(float(bd_as_ar["block_diff_total_ms"]) - float(bd_as_ar["ar_total_ms"])),
        "bl_matches_full_ttfa_err": abs(float(bd_as_full["block_diff_ttfa_ms"]) - float(bd_as_full["full_diff_ttfa_ms"])),
    }

    # E15-12: VRPO DPO-ELBO loss & exact analytical gradient check via central finite differences
    rng12 = np.random.default_rng(1512)
    n_mc_12, len_12, vocab_12 = 4, 6, 5
    tw = rng12.standard_normal((n_mc_12, len_12, vocab_12)) * 0.6
    tl = rng12.standard_normal((n_mc_12, len_12, vocab_12)) * 0.6
    rw = rng12.standard_normal((n_mc_12, len_12, vocab_12)) * 0.6
    rl = rng12.standard_normal((n_mc_12, len_12, vocab_12)) * 0.6
    yw = rng12.integers(0, vocab_12, size=len_12)
    yl = rng12.integers(0, vocab_12, size=len_12)
    taus_12 = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
    mw_12 = rng12.random((n_mc_12, len_12)) < taus_12[:, None]
    ml_12 = rng12.random((n_mc_12, len_12)) < taus_12[:, None]
    mw_12[:, 0] = True
    ml_12[:, 1] = True

    vrpo_res = vrpo_elbo_dpo_loss_and_grad(tw, tl, rw, rl, yw, yl, taus_12, mw_12, ml_12, beta=0.15)
    eps_fd = 1e-6
    max_fd_err = 0.0
    for idx_tuple in [(0, 0, 2), (2, 3, 1), (3, 0, 4)]:
        tw_p, tw_m = tw.copy(), tw.copy()
        tw_p[idx_tuple] += eps_fd
        tw_m[idx_tuple] -= eps_fd
        fd_w = (
            vrpo_elbo_dpo_loss_and_grad(tw_p, tl, rw, rl, yw, yl, taus_12, mw_12, ml_12, beta=0.15)["loss"]
            - vrpo_elbo_dpo_loss_and_grad(tw_m, tl, rw, rl, yw, yl, taus_12, mw_12, ml_12, beta=0.15)["loss"]
        ) / (2.0 * eps_fd)
        max_fd_err = max(max_fd_err, abs(float(vrpo_res["grad_theta_w"][idx_tuple]) - fd_w))
    for idx_tuple in [(1, 1, 0), (3, 1, 3)]:
        tl_p, tl_m = tl.copy(), tl.copy()
        tl_p[idx_tuple] += eps_fd
        tl_m[idx_tuple] -= eps_fd
        fd_l = (
            vrpo_elbo_dpo_loss_and_grad(tw, tl_p, rw, rl, yw, yl, taus_12, mw_12, ml_12, beta=0.15)["loss"]
            - vrpo_elbo_dpo_loss_and_grad(tw, tl_m, rw, rl, yw, yl, taus_12, mw_12, ml_12, beta=0.15)["loss"]
        ) / (2.0 * eps_fd)
        max_fd_err = max(max_fd_err, abs(float(vrpo_res["grad_theta_l"][idx_tuple]) - fd_l))
    out["E15-12"] = {
        "dpo_elbo_loss": round(float(vrpo_res["loss"]), 6),
        "elbo_margin": round(float(vrpo_res["elbo_margin"]), 6),
        "max_grad_fd_err": max_fd_err,
    }

    # E15-13: VRPO variance & Jensen-bias reduction under fixed budget N=8 (1x8 vs 8x1 vs Antithetic)
    vrpo_var = vrpo_variance_reduction_audit(seq_len=16, vocab_size=8, budget_n=8, beta=0.25, n_trials=240, seed=1513)
    out["E15-13"] = {
        "var_naive_1x8": round(vrpo_var["var_naive_1x8"], 4),
        "var_optimal_8x1": round(vrpo_var["var_optimal_8x1"], 4),
        "var_vrpo_antithetic": round(vrpo_var["var_vrpo_antithetic"], 4),
        "var_reduction_anti_vs_naive": round(vrpo_var["var_reduction_anti_vs_naive"], 2),
        "antithetic_pair_corr": round(vrpo_var["antithetic_pair_corr"], 4),
        "jensen_bias_naive": round(vrpo_var["jensen_bias_naive"], 5),
        "jensen_bias_anti": round(vrpo_var["jensen_bias_anti"], 5),
    }

    # E15-14: [★★] Continuous-time absorbing-mask ELBO exact tightness on correlated 2-token joint
    p_joint = np.array(
        [
            [0.34, 0.04, 0.01, 0.01],
            [0.03, 0.22, 0.04, 0.01],
            [0.01, 0.03, 0.14, 0.02],
            [0.01, 0.01, 0.02, 0.06],
        ],
        dtype=np.float64,
    )
    elbo_lin = exact_vs_elbo_toy_mdm(p_joint, schedule="linear")
    elbo_cos = exact_vs_elbo_toy_mdm(p_joint, schedule="cosine")
    out["E15-14"] = {
        "exact_nll_h_joint_nats": round(elbo_lin["exact_nll_h_joint"], 6),
        "mutual_info_nats": round(elbo_lin["mutual_info_nats"], 6),
        "linear_bayes_elbo_gap": elbo_lin["bayes_elbo_gap"],
        "cosine_bayes_elbo_gap": elbo_cos["bayes_elbo_gap"],
        "factorized_elbo_nats": round(elbo_lin["elbo_factorized"], 6),
        "factorized_excess_vs_mi_err": abs(elbo_lin["factorized_excess_over_h_joint"] - elbo_lin["expected_excess_mi"]),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"=== Chapter 15 Zero-GPU Experiments (E15-01 .. E15-14) | elapsed={elapsed:.3f}s ===")
    for key, val in results.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
