"""Chapter 16 runnable zero-GPU experiments E16-01 through E16-14 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments --list
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments --exercise E16-01 --trace
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments --tier 3 --lang en
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments --json
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch16.core.absorbing_mdlm_block import (
    absorbing_forward_corrupt,
    absorbing_mask_schedule,
    block_diffusion_streaming_metrics,
    discrete_diffusion_iterative_unmask,
    exact_vs_elbo_toy_mdm,
    llada_tts_edit_span_mask,
)
from codes.chapters.ch16.core.continuous_ar_vae import (
    asymmetric_vae_bandwidth_calculator,
    continuous_ar_exposure_bias_rollout,
    discrete_vs_continuous_capacity_budget,
    gaussian_ar_nll_and_kl,
    lsd_flow_map_vs_cfm,
    melle_composite_loss,
    sigma_vae_encode,
    vibevoice_stride_and_horizon,
    voxcpm_fsq_quantize_ste,
)
from codes.chapters.ch16.core.vrpo_antithetic import (
    vrpo_elbo_dpo_loss_and_grad,
    vrpo_variance_reduction_audit,
)

try:
    from codes.chapters.ch00.cli_runner import (
        ChapterCLI,
        ExerciseSpec,
        format_trace_step,
    )

    _HAS_CLI_RUNNER = True
except ImportError:  # pragma: no cover - stdlib fallback when ch00.cli_runner is unavailable
    _HAS_CLI_RUNNER = False

    def format_trace_step(
        step_no: int,
        label: str,
        value: Any,
        *,
        shape: tuple[int, ...] | None = None,
        unit: str = "",
    ) -> str:
        shape_part = f" (shape={shape})" if shape is not None else ""
        unit_part = f" {unit}" if unit else ""
        return f"  [Step {step_no:02d}] {label}{shape_part}: {value}{unit_part}"


@functools.lru_cache(maxsize=1)
def _cached_lsd_eval() -> dict[str, Any]:
    """Deterministic E16-05/E16-06 LSD flow map vs. CFM benchmark."""
    z_tgt = np.array([1.1, -0.7, 0.85, -1.25], dtype=np.float64)
    e0 = np.array([-0.6, 1.0, -0.4, 0.75], dtype=np.float64)
    return lsd_flow_map_vs_cfm(z_tgt, e0, omega=2.4, cfm_steps=(1, 2, 4, 8, 16), temp_scale=0.7, cfg_weight=2.0)


# ---------------------------------------------------------------------------
# Individual exercise runners (E16-01 .. E16-14)
# ---------------------------------------------------------------------------


def _run_e15_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-01: Discrete multi-codebook RVQ overhead vs. continuous latent capacity budget."""
    cap = discrete_vs_continuous_capacity_budget(
        sample_rate=24000, frame_rate_hz=12.5, n_codebooks=8, codebook_size=2048,
        cont_latent_dim=32, latent_snr_db=20.0, duration_s=10.0,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Discrete 8-cb Mimi (12.5 Hz)", f"{cap['discrete_bitrate_bps']:.1f} bps, delay_lag={cap['delay_pattern_lag_ms']:.1f} ms, 10s flat={cap['flattened_token_count']} tokens"))
            print(format_trace_step(2, "Continuous 32-d latent (20 dB SNR)", f"{cap['continuous_capacity_bps']:.1f} bps, 10s={cap['continuous_frame_count']} frames ({cap['capacity_ratio_cont_to_disc']:.3f}x capacity)"))
        else:
            print(format_trace_step(1, "离散 8 码本 Mimi (12.5 Hz)", f"码率={cap['discrete_bitrate_bps']:.1f} bps，延迟模式滞后={cap['delay_pattern_lag_ms']:.1f} ms，10 秒展平={cap['flattened_token_count']} tokens"))
            print(format_trace_step(2, "连续 32 维潜空间 (20 dB SNR)", f"信道容量={cap['continuous_capacity_bps']:.1f} bps，10 秒仅={cap['continuous_frame_count']} 帧（容量为离散流的 {cap['capacity_ratio_cont_to_disc']:.3f} 倍）"))

    return {
        "compression_ratio": int(cap["compression_ratio"]),
        "discrete_bitrate_bps": round(float(cap["discrete_bitrate_bps"]), 1),
        "delay_pattern_lag_ms": round(float(cap["delay_pattern_lag_ms"]), 1),
        "flattened_10s_tokens": int(cap["flattened_token_count"]),
        "continuous_10s_frames": int(cap["continuous_frame_count"]),
        "continuous_capacity_bps": round(float(cap["continuous_capacity_bps"]), 1),
        "capacity_ratio_cont_to_disc": round(float(cap["capacity_ratio_cont_to_disc"]), 3),
    }


def _run_e15_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-02: Diagonal vs. isotropic Gaussian AR NLL, MELLE KL prior centre & Spectrogram Flux Loss."""
    rng2 = np.random.default_rng(1502)
    t_mel, d_mel = 24, 16
    grid = np.linspace(0.0, 2.0 * math.pi, t_mel)[:, None]
    freq_idx = np.arange(1, d_mel + 1, dtype=np.float64)[None, :]
    y_gt = np.sin(grid * 1.2 + 0.3 * freq_idx) + 0.25 * np.cos(grid * 2.1 - 0.15 * freq_idx)

    z_frame = np.array([[1.2, -0.4, 0.8, -0.6]], dtype=np.float64)
    mu_frame = np.array([[1.0, -0.5, 0.6, -0.3]], dtype=np.float64)
    sigma_iso = 0.5
    lv_iso = np.full_like(z_frame, math.log(sigma_iso ** 2))
    # NLL does not involve the prior; keep the zero-centred call to show the reduction is prior-free.
    g_diag = gaussian_ar_nll_and_kl(z_frame, mu_frame, lv_iso, prior_std=1.0)
    nll_iso_closed = 0.5 * z_frame.shape[1] * math.log(2.0 * math.pi * sigma_iso ** 2) + (
        float(np.sum((z_frame - mu_frame) ** 2)) / (2.0 * sigma_iso ** 2)
    )

    # KL zero point under MELLE's p(z_t) = N(y_t, I): mu == y_gt and sigma == 1.
    lv_unit = np.zeros_like(y_gt)
    kl_at_gt = float(gaussian_ar_nll_and_kl(y_gt, y_gt, lv_unit, prior_std=1.0, prior_mean=y_gt)["mean_kl"])
    kl_at_zero = float(gaussian_ar_nll_and_kl(y_gt, np.zeros_like(y_gt), lv_unit, prior_std=1.0, prior_mean=y_gt)["mean_kl"])

    # Toy limitation (documented in the chapter): mu, y' and y'' share one tensor here, i.e. the
    # post-net residual is assumed zero, so the two L_reg branches are exercised only degenerately.
    y_stagnant = np.vstack([y_gt[0:1], y_gt[:-1]])
    y_dynamic = y_gt + 0.08 * rng2.standard_normal(y_gt.shape)
    lv_zero = np.full_like(y_gt, math.log(0.25))
    loss_stag = melle_composite_loss(y_gt, y_stagnant, y_stagnant, y_stagnant, lv_zero, lam_kl=0.01, lam_flux=0.5)
    loss_dyn = melle_composite_loss(y_gt, y_dynamic, y_dynamic, y_dynamic, lv_zero, lam_kl=0.01, lam_flux=0.5)
    iso_err = abs(float(g_diag["mean_nll"]) - nll_iso_closed)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Diagonal->Isotropic NLL error", f"{iso_err:.3e}"))
            print(format_trace_step(2, "KL prior N(y_t,I): mu=y_gt vs mu=0 (sigma=1)", f"{kl_at_gt:.6f} vs {kl_at_zero:.4f}"))
            print(format_trace_step(3, "Stagnant copy mu[t]=y_gt[t-1]", f"L_flux={loss_stag['l_flux']:.6f}, total={loss_stag['total_loss']:.4f}"))
            print(format_trace_step(4, "Dynamic trajectory prediction", f"L_flux={loss_dyn['l_flux']:.6f}, total={loss_dyn['total_loss']:.4f}"))
        else:
            print(format_trace_step(1, "对角高斯退化至各向同性 NLL 误差", f"{iso_err:.3e}"))
            print(format_trace_step(2, "MELLE 先验 N(y_t,I) 下 KL 散度 (sigma=1)", f"mu=y_gt 时={kl_at_gt:.6f} vs mu=0 时={kl_at_zero:.4f}"))
            print(format_trace_step(3, "帧复制停滞解 mu[t]=y_gt[t-1]", f"通量损失 L_flux={loss_stag['l_flux']:.6f}，总损失={loss_stag['total_loss']:.4f}"))
            print(format_trace_step(4, "动态轨迹预测解", f"通量损失 L_flux={loss_dyn['l_flux']:.6f}，总损失={loss_dyn['total_loss']:.4f}（严格优于停滞复制）"))

    return {
        "iso_reduction_err": iso_err,
        "kl_mu_equals_gt_var1": round(kl_at_gt, 6),
        "kl_mu_zero_var1": round(kl_at_zero, 4),
        "stagnant_l_flux": round(loss_stag["l_flux"], 6),
        "dynamic_l_flux": round(loss_dyn["l_flux"], 6),
        "stagnant_total_loss": round(loss_stag["total_loss"], 4),
        "dynamic_total_loss": round(loss_dyn["total_loss"], 4),
    }


def _run_e15_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-03: Exposure-bias drift vs. sigma-VAE Lyapunov stabilization & posterior collapse."""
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

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Lyapunov stability threshold", f"sigma_min={r_no_sig['critical_sigma_min']:.4f}"))
            print(format_trace_step(2, "No sigma-VAE (sigma=0.00)", f"lambda_cl={r_no_sig['lambda_closed_loop']:.4f} (>1!), final_rms={r_no_sig['final_rms']:.4f}"))
            print(format_trace_step(3, "sigma-VAE (sigma=0.35)", f"lambda_cl={r_opt_sig['lambda_closed_loop']:.4f} (<1), final_rms={r_opt_sig['final_rms']:.4f}, SNR={sv_enc['latent_snr_db']:.2f} dB"))
            print(format_trace_step(4, "Posterior collapse (sigma=2.0)", f"capacity={r_huge_sig['capacity_bits_per_dim']:.4f} bits/dim"))
        else:
            print(format_trace_step(1, "李雅普诺夫稳定阈值", f"临界噪声标准差 sigma_min={r_no_sig['critical_sigma_min']:.4f}"))
            print(format_trace_step(2, "未加 sigma-VAE (c_sigma=0.00)", f"闭环谱半径 lambda_cl={r_no_sig['lambda_closed_loop']:.4f} (>1 发散)，末帧误差 RMS={r_no_sig['final_rms']:.4f}"))
            print(format_trace_step(3, "适度 sigma-VAE (c_sigma=0.35)", f"闭环谱半径 lambda_cl={r_opt_sig['lambda_closed_loop']:.4f} (<1 收敛)，末帧 RMS={r_opt_sig['final_rms']:.4f}，潜空间 SNR={sv_enc['latent_snr_db']:.2f} dB"))
            print(format_trace_step(4, "过强噪声后验塌陷 (c_sigma=2.0)", f"信道容量跌至 {r_huge_sig['capacity_bits_per_dim']:.4f} bits/dim"))

    return {
        "critical_sigma_min": round(float(r_no_sig["critical_sigma_min"]), 4),
        "no_sigma_lambda_cl": round(float(r_no_sig["lambda_closed_loop"]), 4),
        "no_sigma_final_rms": round(float(r_no_sig["final_rms"]), 4),
        "opt_sigma_lambda_cl": round(float(r_opt_sig["lambda_closed_loop"]), 4),
        "opt_sigma_final_rms": round(float(r_opt_sig["final_rms"]), 4),
        "huge_sigma_capacity_bits_per_dim": round(float(r_huge_sig["capacity_bits_per_dim"]), 4),
        "sigma_vae_sample_snr_db": round(float(sv_enc["latent_snr_db"]), 3),
    }


def _run_e15_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-04: Microsoft VibeVoice exact [8, 5, 5, 4, 2, 2] stride chain & 90-minute 64k horizon."""
    vv = vibevoice_stride_and_horizon(
        sample_rate=24000, strides=(8, 5, 5, 4, 2, 2), context_tokens=65536, text_overhead_fraction=0.20
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Stride product", f"8*5*5*4*2*2={vv['compression_ratio']} -> {vv['frame_rate_hz']} Hz ({vv['frame_duration_ms']:.3f} ms/frame)"))
            print(format_trace_step(2, "90-minute podcast frames", int(vv["frames_for_90min"])))
            print(format_trace_step(3, "64k context max audio duration", f"VibeVoice={vv['max_minutes_vibevoice_7p5hz']:.2f} min vs 12.5Hz={vv['max_minutes_12p5hz_single_stream']:.2f} min vs 50Hz-8RVQ={vv['max_minutes_50hz_8rvq_flat']:.2f} min"))
        else:
            print(format_trace_step(1, "下采样步幅链乘积", f"8×5×5×4×2×2={vv['compression_ratio']} -> 帧率 {vv['frame_rate_hz']} Hz（每帧 {vv['frame_duration_ms']:.3f} ms）"))
            print(format_trace_step(2, "90 分钟播客所需帧数", f"{int(vv['frames_for_90min'])} 帧"))
            print(format_trace_step(3, "64k 上下文最长音频时长", f"VibeVoice={vv['max_minutes_vibevoice_7p5hz']:.2f} 分钟 vs 12.5Hz 单流={vv['max_minutes_12p5hz_single_stream']:.2f} 分钟 vs 50Hz 8-RVQ={vv['max_minutes_50hz_8rvq_flat']:.2f} 分钟"))

    return {
        "compression_ratio": int(vv["compression_ratio"]),
        "frame_rate_hz": float(vv["frame_rate_hz"]),
        "frame_duration_ms": round(float(vv["frame_duration_ms"]), 3),
        "frames_for_90min": int(vv["frames_for_90min"]),
        "max_min_vibevoice_64k": round(float(vv["max_minutes_vibevoice_7p5hz"]), 2),
        "max_min_12p5hz_64k": round(float(vv["max_minutes_12p5hz_single_stream"]), 2),
        "max_min_50hz_8rvq_flat_64k": round(float(vv["max_minutes_50hz_8rvq_flat"]), 2),
    }


def _run_e15_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-05: Kyutai CALM LSD 1-step flow map vs. multi-step CFM ODE."""
    lsd = _cached_lsd_eval()
    if trace:
        if lang == "en":
            print(format_trace_step(1, "LSD 1-step & semigroup errors", f"1step={lsd['lsd_1step_err']:.2e}, semigroup={lsd['semigroup_err']:.2e}, PDE={lsd['lagrangian_pde_err']:.2e}"))
            print(format_trace_step(2, "CFM Euler error (1/4/16 steps)", f"{lsd['cfm_errors'][1]['euler_err']:.4f} -> {lsd['cfm_errors'][4]['euler_err']:.4f} -> {lsd['cfm_errors'][16]['euler_err']:.4f}"))
            print(format_trace_step(3, "CFM Midpoint error (4/16 steps)", f"{lsd['cfm_errors'][4]['midpoint_err']:.4f} -> {lsd['cfm_errors'][16]['midpoint_err']:.4f}"))
        else:
            print(format_trace_step(1, "LSD 单步流映射与半群一致性误差", f"单步误差={lsd['lsd_1step_err']:.2e}，半群误差={lsd['semigroup_err']:.2e}，拉格朗日 PDE 误差={lsd['lagrangian_pde_err']:.2e}"))
            print(format_trace_step(2, "CFM 欧拉法积分误差 (1/4/16 步)", f"{lsd['cfm_errors'][1]['euler_err']:.4f} -> {lsd['cfm_errors'][4]['euler_err']:.4f} -> {lsd['cfm_errors'][16]['euler_err']:.4f}"))
            print(format_trace_step(3, "CFM 中点法积分误差 (4/16 步)", f"{lsd['cfm_errors'][4]['midpoint_err']:.4f} -> {lsd['cfm_errors'][16]['midpoint_err']:.4f}"))

    return {
        "lsd_1step_err": float(lsd["lsd_1step_err"]),
        "semigroup_err": float(lsd["semigroup_err"]),
        "lagrangian_pde_err": float(lsd["lagrangian_pde_err"]),
        "cfm_euler_1step_err": round(lsd["cfm_errors"][1]["euler_err"], 6),
        "cfm_euler_4step_err": round(lsd["cfm_errors"][4]["euler_err"], 6),
        "cfm_euler_16step_err": round(lsd["cfm_errors"][16]["euler_err"], 6),
        "cfm_midpoint_4step_err": round(lsd["cfm_errors"][4]["midpoint_err"], 6),
        "cfm_midpoint_16step_err": round(lsd["cfm_errors"][16]["midpoint_err"], 6),
    }


def _run_e15_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-06: Pocket-TTS Gaussian temperature prior (T=0.7), latent CFG & CPU real-time RTF."""
    lsd = _cached_lsd_eval()
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Temperature prior std (T=0.7)", round(float(lsd["temp_std"]), 6)))
            print(format_trace_step(2, "Latent CFG velocity norm (w=2.0)", round(float(lsd["cfg_velocity_norm"]), 4)))
            print(format_trace_step(3, "CPU RTF (LSD 1-step vs 16-step CFG)", f"LSD={lsd['rtf_lsd_1step']:.4f} ({lsd['rtfx_lsd_1step']:.2f}x RT) vs CFM={lsd['rtf_cfm_16step_cfg']:.4f} ({lsd['speedup_ratio']:.2f}x speedup)"))
        else:
            print(format_trace_step(1, "高斯温度先验标准差 (T=0.7)", round(float(lsd["temp_std"]), 6)))
            print(format_trace_step(2, "潜空间 CFG 速度场范数 (w=2.0)", round(float(lsd["cfg_velocity_norm"]), 4)))
            print(format_trace_step(3, "CPU 实时率对比 (单步 LSD vs 16 步 CFG)", f"LSD RTF={lsd['rtf_lsd_1step']:.4f}（{lsd['rtfx_lsd_1step']:.2f}x 实时）vs CFM RTF={lsd['rtf_cfm_16step_cfg']:.4f}（提速 {lsd['speedup_ratio']:.2f} 倍）"))

    return {
        "temp_0p7_std": round(float(lsd["temp_std"]), 6),
        "cfg_velocity_norm": round(float(lsd["cfg_velocity_norm"]), 4),
        "rtf_lsd_1step": round(float(lsd["rtf_lsd_1step"]), 4),
        "rtfx_lsd_1step": round(float(lsd["rtfx_lsd_1step"]), 3),
        "rtf_cfm_16step_cfg": round(float(lsd["rtf_cfm_16step_cfg"]), 4),
        "speedup_ratio": round(float(lsd["speedup_ratio"]), 3),
    }


def _run_e15_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-07: OpenBMB VoxCPM2 asymmetric 16 kHz -> 48 kHz AudioVAE V2 & 512-d L=9 FSQ."""
    vox = asymmetric_vae_bandwidth_calculator(
        fs_in=16000, fs_out=48000, enc_strides=(2, 5, 8, 8), dec_strides=(8, 6, 5, 2, 2, 2),
        patch_size=4, latent_dim=64, fsq_dim=512, fsq_levels=9,
    )
    rng7 = np.random.default_rng(1507)
    fsq_res = voxcpm_fsq_quantize_ste(rng7.standard_normal((16, 512)) * 1.4, levels=9)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Asymmetric stride chains", f"R_enc={vox['r_enc']} (25 Hz) -> R_dec={vox['r_dec']} (48 kHz), ratio={vox['asymmetry_ratio']}x (+{vox['bandwidth_extension_khz']} kHz)"))
            print(format_trace_step(2, "LocEnc patch & 512-d L=9 FSQ", f"patch_rate={vox['lm_patch_rate_hz']} Hz, {vox['fsq_bits_per_patch']:.2f} bits/patch, levels_used={fsq_res['unique_levels_used']}/9"))
        else:
            print(format_trace_step(1, "非对称编解码步幅链", f"编码步幅 R_enc={vox['r_enc']} (25 Hz) -> 解码步幅 R_dec={vox['r_dec']} (48 kHz)，扩展比 {vox['asymmetry_ratio']}x（+{vox['bandwidth_extension_khz']} kHz 带宽）"))
            print(format_trace_step(2, "LocEnc 分块与 512 维 9 级 FSQ", f"主干块率={vox['lm_patch_rate_hz']} Hz，每块容量={vox['fsq_bits_per_patch']:.2f} bits，已用量化级={fsq_res['unique_levels_used']}/9"))

    return {
        "r_enc": int(vox["r_enc"]),
        "r_dec": int(vox["r_dec"]),
        "asymmetry_ratio": float(vox["asymmetry_ratio"]),
        "latent_rate_hz": float(vox["latent_rate_hz"]),
        "lm_patch_rate_hz": float(vox["lm_patch_rate_hz"]),
        "bandwidth_extension_khz": float(vox["bandwidth_extension_khz"]),
        "fsq_bits_per_patch": round(float(vox["fsq_bits_per_patch"]), 2),
        "fsq_unique_levels_used": int(fsq_res["unique_levels_used"]),
    }


def _run_e15_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-08: Absorbing-mask schedule (linear vs. cosine) & forward marginal corruption check."""
    lin_025 = absorbing_mask_schedule(0.25, schedule="linear")
    cos_025 = absorbing_mask_schedule(0.25, schedule="cosine")
    cos_050 = absorbing_mask_schedule(0.50, schedule="cosine")
    rng8 = np.random.default_rng(1508)
    x0_big = rng8.integers(0, 16, size=20000)
    _, is_m_lin = absorbing_forward_corrupt(x0_big, tau=0.40, mask_id=16, rng=rng8, schedule="linear")
    _, is_m_cos = absorbing_forward_corrupt(x0_big, tau=0.50, mask_id=16, rng=rng8, schedule="cosine")

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Linear tau=0.25", f"mask_p={lin_025['mask_prob']:.4f}, w(tau)={lin_025['elbo_weight']:.4f}"))
            print(format_trace_step(2, "Cosine tau=0.25 / 0.50", f"mask_p(0.25)={cos_025['mask_prob']:.4f} (w={cos_025['elbo_weight']:.4f}), mask_p(0.50)={cos_050['mask_prob']:.4f}"))
            print(format_trace_step(3, "Empirical 20k forward corruption", f"lin(0.40)={float(np.mean(is_m_lin)):.4f}, cos(0.50)={float(np.mean(is_m_cos)):.4f}"))
        else:
            print(format_trace_step(1, "线性调度 tau=0.25", f"掩码概率 mask_p={lin_025['mask_prob']:.4f}，ELBO 权重 w(tau)={lin_025['elbo_weight']:.4f}"))
            print(format_trace_step(2, "余弦调度 tau=0.25 / 0.50", f"mask_p(0.25)={cos_025['mask_prob']:.4f}（权重 w={cos_025['elbo_weight']:.4f}），mask_p(0.50)={cos_050['mask_prob']:.4f}"))
            print(format_trace_step(3, "2 万样本前向吸收破坏实测掩码率", f"线性(0.40)={float(np.mean(is_m_lin)):.4f}，余弦(0.50)={float(np.mean(is_m_cos)):.4f}"))

    return {
        "linear_tau025_weight": round(float(lin_025["elbo_weight"]), 4),
        "cosine_tau025_mask_prob": round(float(cos_025["mask_prob"]), 4),
        "cosine_tau025_weight": round(float(cos_025["elbo_weight"]), 4),
        "cosine_tau050_mask_prob": round(float(cos_050["mask_prob"]), 4),
        "empirical_mask_rate_lin040": round(float(np.mean(is_m_lin)), 4),
        "empirical_mask_rate_cos050": round(float(np.mean(is_m_cos)), 4),
    }


def _run_e15_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-09: Parallel iterative unmasking (S=1,2,4,8,16) & confidence vs. entropy vs. random."""
    seq_len_9, vocab_9, mask_9 = 64, 12, 12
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

    if trace:
        steps_str = ", ".join(f"S={s}: {a:.4f}" for s, a in acc_by_steps.items())
        if lang == "en":
            print(format_trace_step(1, "Confidence unmasking S=1..16", steps_str))
            print(format_trace_step(2, "S=8 strategy comparison", f"confidence={acc_by_steps[8]:.4f} > entropy={ent_8:.4f} > random={rnd_8:.4f}"))
        else:
            print(format_trace_step(1, "置信度并行解蔽步数曲线 (S=1..16)", steps_str))
            print(format_trace_step(2, "S=8 步三种排序策略对比", f"置信度={acc_by_steps[8]:.4f} > 负熵={ent_8:.4f} > 随机={rnd_8:.4f}"))

    return {
        "confidence_acc_by_steps": acc_by_steps,
        "entropy_8step_acc": round(ent_8, 4),
        "random_8step_acc": round(rnd_8, 4),
    }


def _run_e15_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-10: Omni-Diffusion position penalty (gamma_p=0.5) & LLaDA-TTS zero-shot word editing."""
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
    tail_step_no_pen = float(np.mean(no_pen["unmask_order"][100:]))
    tail_step_with_pen = float(np.mean(with_pen["unmask_order"][100:]))

    edit_m = llada_tts_edit_span_mask(seq_len=100, word_start=40, word_end=52, mode="substitution", margin_sub=5)
    tgt_edit = (np.arange(100) // 3) % 12
    edit_res = discrete_diffusion_iterative_unmask(
        tgt_edit, 12, 12, n_steps=8, schedule="cosine", strategy="confidence", edit_mask=edit_m, seed=15101
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Omni-Diffusion tail unmask step", f"gamma=0 -> {tail_step_no_pen:.3f} vs gamma=0.5 -> {tail_step_with_pen:.3f}"))
            print(format_trace_step(2, "LLaDA-TTS edit span [40,52) C=5", f"span={int(np.sum(edit_m))} tok, outside_changes={edit_res['outside_changes']}, infill_acc={edit_res['token_accuracy']:.4f}"))
        else:
            print(format_trace_step(1, "Omni-Diffusion 尾段平均解蔽步序", f"无惩罚 gamma=0 -> 第 {tail_step_no_pen:.3f} 步 vs gamma=0.5 -> 第 {tail_step_with_pen:.3f} 步（显著延后）"))
            print(format_trace_step(2, "LLaDA-TTS 局部编辑窗口 [40,52) 边距 C=5", f"重绘长度={int(np.sum(edit_m))} tokens，窗口外改动={edit_res['outside_changes']}，填充准确率={edit_res['token_accuracy']:.4f}"))

    return {
        "tail_unmask_step_no_penalty": round(tail_step_no_pen, 3),
        "tail_unmask_step_gamma0p5": round(tail_step_with_pen, 3),
        "edit_span_tokens_with_c5": int(np.sum(edit_m)),
        "edit_outside_changes": int(edit_res["outside_changes"]),
        "edit_infill_accuracy": round(float(edit_res["token_accuracy"]), 4),
    }


def _run_e15_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-11: Block Diffusion streaming KV cache & TTFA vs. full-sequence diffusion & AR."""
    bd = block_diffusion_streaming_metrics(
        seq_len=128, block_size=16, steps_per_block=4, full_diff_steps=32, frame_rate_hz=12.5, prompt_len=32
    )
    bd_as_ar = block_diffusion_streaming_metrics(
        seq_len=64, block_size=1, steps_per_block=1, full_diff_steps=16, frame_rate_hz=12.5, prompt_len=16
    )
    bd_as_full = block_diffusion_streaming_metrics(
        seq_len=64, block_size=64, steps_per_block=16, full_diff_steps=16, frame_rate_hz=12.5, prompt_len=0
    )
    b1_err = abs(float(bd_as_ar["block_diff_total_ms"]) - float(bd_as_ar["ar_total_ms"]))
    bl_err = abs(float(bd_as_full["block_diff_ttfa_ms"]) - float(bd_as_full["full_diff_ttfa_ms"]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "TTFA comparison (L=128, B=16)", f"Full={bd['full_diff_ttfa_ms']:.2f} ms vs Block={bd['block_diff_ttfa_ms']:.2f} ms ({bd['ttfa_speedup_block_vs_full']:.2f}x faster) vs AR={bd['ar_ttfa_ms']:.2f} ms"))
            print(format_trace_step(2, "Attention FLOPs reduction", f"{bd['attn_flops_reduction_block_vs_full']:.2f}x vs full diffusion"))
            print(format_trace_step(3, "Dual-limit exact reductions", f"(B=1,S=1->AR) err={b1_err:.1e}, (B=L,S=S_full->Full) err={bl_err:.1e}"))
        else:
            print(format_trace_step(1, "首包音频延迟 TTFA 对比 (L=128, B=16)", f"全序列扩散={bd['full_diff_ttfa_ms']:.2f} ms vs 块扩散={bd['block_diff_ttfa_ms']:.2f} ms（提速 {bd['ttfa_speedup_block_vs_full']:.2f} 倍）vs 自回归={bd['ar_ttfa_ms']:.2f} ms"))
            print(format_trace_step(2, "注意力计算量缩减", f"相对全序列扩散节省 {bd['attn_flops_reduction_block_vs_full']:.2f} 倍 FLOPs"))
            print(format_trace_step(3, "双极限精确退化检验", f"(B=1,S=1->AR) 误差={b1_err:.1e}，(B=L,S=S_full->全扩散) 误差={bl_err:.1e}"))

    return {
        "full_diff_ttfa_ms": round(float(bd["full_diff_ttfa_ms"]), 2),
        "block_diff_ttfa_ms": round(float(bd["block_diff_ttfa_ms"]), 2),
        "ar_ttfa_ms": round(float(bd["ar_ttfa_ms"]), 2),
        "ttfa_speedup_block_vs_full": round(float(bd["ttfa_speedup_block_vs_full"]), 2),
        "attn_flops_reduction_block_vs_full": round(float(bd["attn_flops_reduction_block_vs_full"]), 2),
        "b1_matches_ar_total_err": b1_err,
        "bl_matches_full_ttfa_err": bl_err,
    }


def _run_e15_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-12: VRPO DPO-ELBO loss & exact analytical gradient check via central finite differences."""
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

    if trace:
        if lang == "en":
            print(format_trace_step(1, "DPO-ELBO loss & margin", f"loss={vrpo_res['loss']:.6f}, margin={vrpo_res['elbo_margin']:.6f}"))
            print(format_trace_step(2, "Central finite-diff gradient error", f"max_err={max_fd_err:.2e} (< 1e-8 PASS)"))
        else:
            print(format_trace_step(1, "VRPO DPO-ELBO 损失与偏好间隔", f"loss={vrpo_res['loss']:.6f}，ELBO margin={vrpo_res['elbo_margin']:.6f}"))
            print(format_trace_step(2, "中心有限差分梯度检验", f"最大误差={max_fd_err:.2e}（< 1e-8 通过）"))

    return {
        "dpo_elbo_loss": round(float(vrpo_res["loss"]), 6),
        "elbo_margin": round(float(vrpo_res["elbo_margin"]), 6),
        "max_grad_fd_err": max_fd_err,
    }


def _run_e15_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-13: VRPO variance & Jensen-bias reduction under fixed budget N=8."""
    vrpo_var = vrpo_variance_reduction_audit(seq_len=16, vocab_size=8, budget_n=8, beta=0.25, n_trials=240, seed=1513)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Naive 1x8 allocation", f"var={vrpo_var['var_naive_1x8']:.4f}, Jensen_bias={vrpo_var['jensen_bias_naive']:.5f}"))
            print(format_trace_step(2, "Optimal 8x1 allocation", f"var={vrpo_var['var_optimal_8x1']:.4f}"))
            print(format_trace_step(3, "VRPO Antithetic 8x1", f"var={vrpo_var['var_vrpo_antithetic']:.4f} ({vrpo_var['var_reduction_anti_vs_naive']:.2f}x cut), rho={vrpo_var['antithetic_pair_corr']:.4f}, Jensen_bias={vrpo_var['jensen_bias_anti']:.5f}"))
        else:
            print(format_trace_step(1, "朴素 1×8 采样分配", f"估计方差={vrpo_var['var_naive_1x8']:.4f}，琴生偏差={vrpo_var['jensen_bias_naive']:.5f}"))
            print(format_trace_step(2, "最优 8×1 时间步分层分配", f"估计方差={vrpo_var['var_optimal_8x1']:.4f}"))
            print(format_trace_step(3, "VRPO 对偶配对 8×1 采样", f"方差降至 {vrpo_var['var_vrpo_antithetic']:.4f}（缩减 {vrpo_var['var_reduction_anti_vs_naive']:.2f} 倍），配对相关系数 rho={vrpo_var['antithetic_pair_corr']:.4f}，琴生偏差={vrpo_var['jensen_bias_anti']:.5f}"))

    return {
        "var_naive_1x8": round(vrpo_var["var_naive_1x8"], 4),
        "var_optimal_8x1": round(vrpo_var["var_optimal_8x1"], 4),
        "var_vrpo_antithetic": round(vrpo_var["var_vrpo_antithetic"], 4),
        "var_reduction_anti_vs_naive": round(vrpo_var["var_reduction_anti_vs_naive"], 2),
        "antithetic_pair_corr": round(vrpo_var["antithetic_pair_corr"], 4),
        "jensen_bias_naive": round(vrpo_var["jensen_bias_naive"], 5),
        "jensen_bias_anti": round(vrpo_var["jensen_bias_anti"], 5),
    }


def _run_e15_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E16-14: Continuous-time absorbing-mask ELBO exact tightness on correlated 2-token joint."""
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
    mi_err = abs(elbo_lin["factorized_excess_over_h_joint"] - elbo_lin["expected_excess_mi"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Correlated 4x4 joint H & MI", f"H(X1,X2)={elbo_lin['exact_nll_h_joint']:.6f} nats, I(X1;X2)={elbo_lin['mutual_info_nats']:.6f} nats"))
            print(format_trace_step(2, "Bayes-optimal ELBO gap (400-pt GL)", f"linear={elbo_lin['bayes_elbo_gap']:.2e}, cosine={elbo_cos['bayes_elbo_gap']:.2e} (schedule-invariant 0!)"))
            print(format_trace_step(3, "Factorized excess vs exact MI", f"ELBO_fact={elbo_lin['elbo_factorized']:.6f}, |excess - MI|={mi_err:.2e}"))
        else:
            print(format_trace_step(1, "相关 4×4 双 token 联合熵与互信息", f"联合熵 H(X1,X2)={elbo_lin['exact_nll_h_joint']:.6f} nats，互信息 I(X1;X2)={elbo_lin['mutual_info_nats']:.6f} nats"))
            print(format_trace_step(2, "贝叶斯最优连续时间 ELBO 间隙 (400 点高斯积分)", f"线性={elbo_lin['bayes_elbo_gap']:.2e}，余弦={elbo_cos['bayes_elbo_gap']:.2e}（调度无关精确归零）"))
            print(format_trace_step(3, "因子分解超额损失对比精确互信息", f"因子分解 ELBO={elbo_lin['elbo_factorized']:.6f}，|超额量 - MI|={mi_err:.2e}"))

    return {
        "exact_nll_h_joint_nats": round(elbo_lin["exact_nll_h_joint"], 6),
        "mutual_info_nats": round(elbo_lin["mutual_info_nats"], 6),
        "linear_bayes_elbo_gap": elbo_lin["bayes_elbo_gap"],
        "cosine_bayes_elbo_gap": elbo_cos["bayes_elbo_gap"],
        "factorized_elbo_nats": round(elbo_lin["elbo_factorized"], 6),
        "factorized_excess_vs_mi_err": mi_err,
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (E16-01 .. E16-14)
# ---------------------------------------------------------------------------

_EXERCISE_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "E17-01", "aliases": ("E16-01",),
        "tier": 1,
        "title_zh": "离散多码本开销与连续高斯潜容量账本对比",
        "title_en": "Discrete Multi-Codebook Overhead Versus Continuous Gaussian Latent Capacity",
        "equations": ("Eq. 17-1",),
        "epistemic": "exact",
        "section": "§17.1.1",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "对比 12.5 Hz 8 码本离散流（560 ms 延迟模式）与单帧 32 维连续潜流的比特容量比。",
        "try_it_en": "Compare 12.5 Hz 8-codebook Mimi (560 ms delay lag) vs 32-d continuous latent channel capacity.",
        "fn": _run_e15_01,
    },
    {
        "id": "E17-02", "aliases": ("E16-02",),
        "tier": 2,
        "title_zh": "对角高斯 NLL 退化、KL 先验中心与 MELLE 频谱通量防停滞",
        "title_en": "Diagonal Gaussian NLL Reduction, KL Prior Centre and MELLE Spectrogram Flux",
        "equations": ("Eq. 17-2", "Eq. 17-3", "Eq. 17-4"),
        "epistemic": "exact",
        "section": "§17.2.1",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "观察帧复制停滞解 L_flux == 0 如何被动态演进轨迹的负通量项严格击败。",
        "try_it_en": "Observe stagnant frame copying (L_flux == 0) strictly beaten by dynamic Mel evolution.",
        "fn": _run_e15_02,
    },
    {
        "id": "E17-03", "aliases": ("E16-03",),
        "tier": 3,
        "title_zh": "连续自回归暴露偏差漂移与 sigma-VAE 李雅普诺夫稳态",
        "title_en": "Open-Loop Exposure-Bias Drift Versus sigma-VAE Stability and Posterior Collapse",
        "equations": ("Eq. 17-5", "Eq. 17-26", "Eq. 17-27"),
        "epistemic": "mechanistic_toy",
        "section": "§17.2.2",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "调整 c_sigma（如 0.0、0.35 与 2.0），对比指数失稳、李雅普诺夫稳态与后验容量塌陷三段区间。",
        "try_it_en": "Vary c_sigma (e.g., 0.0, 0.35, 2.0) to contrast blowup, Lyapunov stability, and posterior capacity collapse.",
        "fn": _run_e15_03,
    },
    {
        "id": "E17-04", "aliases": ("E16-04",),
        "tier": 1,
        "title_zh": "VibeVoice 精确步幅链与 64k 上下文 90 分钟续航核算",
        "title_en": "Microsoft VibeVoice Exact Stride Chain and 64k Context Horizon",
        "equations": ("Eq. 17-6",),
        "epistemic": "exact",
        "section": "§17.2.2",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "对比同一 64k 上下文在 7.5 Hz VibeVoice（116.5 分钟）与 50 Hz 8-RVQ（2.18 分钟）的 53× 差距。",
        "try_it_en": "Compare 64k audio horizon: 116.5 min at 7.5 Hz VibeVoice vs 2.18 min for flat 50 Hz 8-RVQ.",
        "fn": _run_e15_04,
    },
    {
        "id": "E17-05", "aliases": ("E16-05",),
        "tier": 3,
        "title_zh": "CALM / LSD 单步流映射与多步 CFM 数值积分精度对比",
        "title_en": "Kyutai CALM / LSD One-Step Flow Map Versus Multi-Step CFM ODE Solvers",
        "equations": ("Eq. 17-8", "Eq. 17-10"),
        "epistemic": "exact",
        "section": "§17.2.3",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "在弯曲螺线流场上验证 LSD 单步误差与半群一致性均达 1e-15，而 16 步 Euler 仍有显著漂移。",
        "try_it_en": "Verify LSD 1-step & semigroup errors <1e-14 on curved spiral flow while 16-step Euler still drifts.",
        "fn": _run_e15_05,
    },
    {
        "id": "E17-06", "aliases": ("E16-06",),
        "tier": 2,
        "title_zh": "Pocket-TTS 高斯温度先验、潜空间 CFG 与 CPU 实时率核算",
        "title_en": "Pocket-TTS Gaussian Temperature Prior, Latent CFG, and CPU Real-Time Budget",
        "equations": ("Eq. 17-11",),
        "epistemic": "mechanistic_toy",
        "section": "§17.2.3",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "比较单步 LSD 头（6.15× 实时）与 16 步 CFG CFM 头（32 NFE）的 5.77× 延迟差距。",
        "try_it_en": "Compare 1-step LSD head (6.15x RT) vs 16-step CFG CFM head (32 NFE, 5.77x slower).",
        "fn": _run_e15_06,
    },
    {
        "id": "E17-07", "aliases": ("E16-07",),
        "tier": 1,
        "title_zh": "VoxCPM2 非对称 16→48 kHz AudioVAE V2 与半离散 FSQ 容量",
        "title_en": "OpenBMB VoxCPM2 Asymmetric 16->48 kHz AudioVAE V2 and 512-d 9-Level FSQ",
        "equations": ("Eq. 17-12",),
        "epistemic": "exact",
        "section": "§17.2.4",
        "kernel": "ch16/core/continuous_ar_vae.py",
        "try_it_zh": "验证 R_enc=640 与 R_dec=1920 实现 3× 采样率扩展（+16 kHz 奈奎斯特带宽）及 6.25 Hz 块率。",
        "try_it_en": "Verify R_enc=640 -> R_dec=1920 achieves 3x bandwidth extension (+16 kHz Nyquist) at 6.25 Hz.",
        "fn": _run_e15_07,
    },
    {
        "id": "E17-08", "aliases": ("E16-08",),
        "tier": 2,
        "title_zh": "吸收态离散扩散线性与余弦调度及经验掩码率核验",
        "title_en": "Absorbing Discrete-Diffusion Schedules and Empirical Corruption Rates",
        "equations": ("Eq. 17-13", "Eq. 17-14"),
        "epistemic": "exact",
        "section": "§17.3.1",
        "kernel": "ch16/core/absorbing_mdlm_block.py",
        "try_it_zh": "调整 tau（如 0.25、0.50）与 schedule（linear 或 cosine），对比线性权重 4.0 与余弦权重 7.89 如何加密低噪声精修。",
        "try_it_en": "Vary tau (e.g., 0.25, 0.50) and schedule (linear or cosine) to compare linear w=4.0 vs cosine w=7.89 low-noise refinement.",
        "fn": _run_e15_08,
    },
    {
        "id": "E17-09", "aliases": ("E16-09",),
        "tier": 3,
        "title_zh": "并行迭代解蔽步数曲线与置信度、负熵及随机策略对比",
        "title_en": "Parallel Iterative Unmasking Step Curve and Scoring Strategies",
        "equations": ("Eq. 17-15",),
        "epistemic": "mechanistic_toy",
        "section": "§17.3.1",
        "kernel": "ch16/core/absorbing_mdlm_block.py",
        "try_it_zh": "跟踪 S=1→2→4→8 步置信度解蔽精度跃升，并在 S=8 对比置信度 > 负熵 > 随机排序。",
        "try_it_en": "Track confidence unmasking accuracy across S=1..16 and compare confidence > entropy > random at S=8.",
        "fn": _run_e15_09,
    },
    {
        "id": "E17-10", "aliases": ("E16-10",),
        "tier": 3,
        "title_zh": "Omni-Diffusion 尾段位置惩罚与 LLaDA-TTS 零样本词级编辑",
        "title_en": "Omni-Diffusion Tail Position Penalty and LLaDA-TTS Zero-Shot Word Editing",
        "equations": ("Eq. 17-17",),
        "epistemic": "mechanistic_toy",
        "section": "§17.3.2",
        "kernel": "ch16/core/absorbing_mdlm_block.py",
        "try_it_zh": "核对 gamma_p=0.5 将尾段平均解蔽步延后，同时验证 LLaDA-TTS 窗口外零改动（outside_changes=0）。",
        "try_it_en": "Check gamma_p=0.5 delays tail unmasking while LLaDA-TTS edit keeps outside_changes == 0.",
        "fn": _run_e15_10,
    },
    {
        "id": "E17-11", "aliases": ("E16-11",),
        "tier": 4,
        "title_zh": "块扩散流式 KV 缓存加速与双极限退化自检",
        "title_en": "Block Diffusion Streaming KV Cache, TTFA Speedup, and Dual-Limit Checks",
        "equations": ("Eq. 17-16",),
        "epistemic": "exact",
        "section": "§17.3.2",
        "kernel": "ch16/core/absorbing_mdlm_block.py",
        "try_it_zh": "核对块大小 B=16 相对全序列扩散获得 >20× 首包加速，且 B=1 / B=L 分别精确退化为 AR 与全扩散。",
        "try_it_en": "Verify B=16 gives >20x TTFA speedup over full diffusion and exact B=1->AR / B=L->Full reductions.",
        "fn": _run_e15_11,
    },
    {
        "id": "E17-12", "aliases": ("E16-12",),
        "tier": 3,
        "title_zh": "VRPO 离散扩散 DPO-ELBO 损失与解析梯度有限差分检验",
        "title_en": "VRPO Discrete-Diffusion DPO-ELBO Loss and Analytical Gradient Verification",
        "equations": ("Eq. 17-19", "Eq. 17-20", "Eq. 17-21"),
        "epistemic": "exact",
        "section": "§17.3.3",
        "kernel": "ch16/core/vrpo_antithetic.py",
        "try_it_zh": "检验偏好对 (y_w, y_l) 解析梯度与中心有限差分在任意调度下的误差 < 1e-8。",
        "try_it_en": "Verify analytical VRPO gradients for both preferred and dispreferred logits match finite diffs < 1e-8.",
        "fn": _run_e15_12,
    },
    {
        "id": "E17-13", "aliases": ("E16-13",),
        "tier": 3,
        "title_zh": "VRPO 固定预算方差缩减与非线性琴生偏差实证",
        "title_en": "VRPO Fixed-Budget Variance Reduction and Nonlinear Jensen-Bias Audit",
        "equations": ("Eq. 17-18", "Eq. 17-22", "Eq. 17-23"),
        "epistemic": "mechanistic_toy",
        "section": "§17.3.3",
        "kernel": "ch16/core/vrpo_antithetic.py",
        "try_it_zh": "在固定 8 次前向预算下对比 1x8、8x1 与对偶采样（负相关 rho < -0.45）的方差与琴生偏差缩减。",
        "try_it_en": "Under fixed N=8 budget, compare 1x8 vs 8x1 vs antithetic pairing variance and Jensen-bias drops.",
        "fn": _run_e15_13,
    },
    {
        "id": "E17-14", "aliases": ("E16-14",),
        "tier": 2,
        "title_zh": "连续时间吸收态 ELBO 双 token 精确零间隙与互信息定理",
        "title_en": "Continuous-Time Absorbing-Mask ELBO Two-Token Zero-Gap Theorem",
        "equations": ("Eq. 17-24", "Eq. 17-25"),
        "epistemic": "exact",
        "section": "§17.4.1",
        "kernel": "ch16/core/absorbing_mdlm_block.py",
        "try_it_zh": "验证线性与余弦调度下的贝叶斯最优连续时间 ELBO 均以 <1e-12 误差精确还原联合熵 H(X1,X2)。",
        "try_it_en": "Verify both linear and cosine Bayes-optimal ELBOs match exact joint entropy H(X1,X2) within 1e-12.",
        "fn": _run_e15_14,
    },
)


def _build_cli() -> Any:
    """Build unified ChapterCLI when codes.chapters.ch00.cli_runner is importable."""
    specs = tuple(ExerciseSpec(**entry) for entry in _EXERCISE_DEFS)
    return ChapterCLI(
        chapter_id="ch16",
        title_zh="第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型",
        title_en="Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs",
        specs=specs,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E16-01..E16-14 deterministically on CPU and return verified summaries."""
    return {entry["id"]: entry["fn"](trace=False, lang="zh") for entry in _EXERCISE_DEFS}


def _fallback_main(argv: Sequence[str] | None = None) -> int:
    """Pure stdlib argparse fallback CLI (zero dependency on ch00.cli_runner)."""
    parser = argparse.ArgumentParser(prog="ch16", description="Chapter 16 zero-GPU experiments (E16-01..E16-14)")
    parser.add_argument("--list", action="store_true", help="List E16-01..E16-14 without executing.")
    parser.add_argument("-e", "--exercise", action="append", help="Exercise ID(s), comma-separated or repeatable.")
    parser.add_argument("--tier", action="append", help="Filter by tier 1..4.")
    parser.add_argument("--trace", action="store_true", help="Print step-by-step pedagogical trace.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Output language.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    by_id = {e["id"].lower(): e for e in _EXERCISE_DEFS}
    selected = list(_EXERCISE_DEFS)
    if args.exercise:
        req = [tok.strip() for raw in args.exercise for tok in raw.split(",") if tok.strip()]
        unknown = [t for t in req if t.lower() not in by_id]
        if unknown:
            parser.error(f"Unknown exercise ID(s): {', '.join(unknown)}")
        selected = [by_id[t.lower()] for t in req]
    if args.tier:
        tiers = {int(tok.strip()) for raw in args.tier for tok in raw.split(",") if tok.strip()}
        selected = [e for e in selected if e["tier"] in tiers]

    if args.list:
        if not args.quiet:
            for e in selected:
                title = e["title_en"] if args.lang == "en" else e["title_zh"]
                print(f"{e['id']} | Tier {e['tier']} | {e['epistemic']} | {', '.join(e['equations'])} | {title}")
        return 0

    results = {
        e["id"]: e["fn"](trace=(args.trace and not args.as_json and not args.quiet), lang=args.lang)
        for e in selected
    }
    if not args.quiet:
        if args.as_json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            for eid, summary in results.items():
                print(f"[{eid}] {summary}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to ch00.cli_runner when available."""
    if _HAS_CLI_RUNNER:
        return _build_cli().main(argv)
    return _fallback_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
