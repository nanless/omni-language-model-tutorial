"""Chapter 15 runnable zero-GPU experiments E15-01 through E15-14.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments --list
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments --exercise E15-01 --trace
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments --tier 2 --lang en
    .venv/bin/python -m codes.chapters.ch15.chapter15_experiments --json
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch15.core.beamforming_oa import (
    ab_sdr_db,
    compare_generative_se_hallucination,
    compute_miipher2_corpus_budget,
    evaluate_oa_sweep,
    iwamoto_opd_decompose,
    simulate_ula_beamforming_vs_codec_phase,
)
from codes.chapters.ch15.core.foa_ambix_so3 import (
    angular_error_deg,
    check_so3_foa_equivariance,
    decode_foa_to_binaural,
    encode_foa_ambix,
    evaluate_foa_mono_and_phase_collapse,
    foa_active_intensity_doa,
    unit_direction_vector,
    woodworth_itd_seconds,
)
from codes.chapters.ch15.core.hearing_aid_comb import (
    comb_filter_metrics,
    evaluate_semantic_hearing_binaural_cues,
    evaluate_sing_monaural_microstructure,
    select_frontend_omni_stack,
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


def _spearman_rank_corr(x: list[float], y: list[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(ax)).astype(np.float64)
    ry = np.argsort(np.argsort(ay)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-18))


def _make_opd_benchmark_signals(seed: int = 1403) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build clean speech-like signal, additive noise, distortionless linear MVDR output,
    and aggressive nonlinear spectral-subtraction SE output (with musical-noise artifacts).

    Note: Imported directly by scripts/make_quant_part2.py for Figure 69.
    """
    rng = np.random.default_rng(seed)
    n = 4096
    t = np.arange(n, dtype=np.float64) / 16000.0
    s_clean = (
        0.55 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.40 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1680.0 * t)
    ) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t))
    s_clean /= float(np.sqrt(np.mean(s_clean ** 2)))

    # Stationary noise at +3 dB input SNR
    noise = rng.standard_normal(n)
    noise /= float(np.sqrt(np.mean(noise ** 2)))
    noise *= 10.0 ** (-3.0 / 20.0)

    # Linear MVDR front-end: preserves target distortionlessly, cuts noise by 10 dB, zero nonlinear artifacts
    s_mvdr = 1.0 * s_clean + 0.316 * noise

    # Aggressive nonlinear single-channel SE: cuts residual noise strongly (0.14 * noise),
    # slightly attenuates speech (0.90 * s_clean), but injects orthogonal nonlinear musical-noise
    # & spectral-hole processing artifacts!
    raw_art = rng.standard_normal(n)
    basis = np.column_stack([s_clean, noise])
    coeffs, *_ = np.linalg.lstsq(basis, raw_art, rcond=None)
    art_ortho = raw_art - basis @ coeffs
    art_ortho /= float(np.sqrt(np.mean(art_ortho ** 2)))
    s_nonlin = 0.90 * s_clean + 0.14 * noise + 0.22 * art_ortho
    return s_clean, noise, s_mvdr, s_nonlin


@functools.lru_cache(maxsize=1)
def _cached_ula_beamforming() -> dict[str, Any]:
    """Cached deterministic E15-01/E15-02 ULA beamforming simulation (avoids running twice)."""
    return simulate_ula_beamforming_vs_codec_phase(
        freq_hz=2000.0,
        target_deg=0.0,
        interf_deg=45.0,
        n_mics=4,
        spacing_m=0.04,
        sir_in_db=0.0,
        snr_in_db=20.0,
        jitter_deg_list=(0.0, 15.0, 30.0, 60.0, 90.0),
        n_trials=300,
        seed=1402,
    )


# ---------------------------------------------------------------------------
# Individual exercise runners (E15-01 .. E15-14)
# ---------------------------------------------------------------------------


def _run_e14_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-01: 4-mic ULA DSB vs MVDR distortionless spatial filtering."""
    bf = _cached_ula_beamforming()
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Raw Mic-0 SINR", bf["raw_mic0"]["sinr_db"], unit="dB"))
            print(format_trace_step(2, "DSB (Delay-and-Sum)", f"SINR={bf['dsb']['sinr_db']} dB, interf={bf['dsb']['interf_response_db']} dB"))
            print(format_trace_step(3, "MVDR distortionless", f"|w^H a_s|={bf['mvdr']['target_response_mag']}, interf={bf['mvdr']['interf_response_db']} dB, SINR={bf['mvdr']['sinr_db']} dB (+{bf['mvdr_over_dsb_gain_db']} dB over DSB)"))
        else:
            print(format_trace_step(1, "原始 0 号单麦信干噪比 SINR", bf["raw_mic0"]["sinr_db"], unit="dB"))
            print(format_trace_step(2, "延迟求和波束成形 (DSB)", f"输出 SINR={bf['dsb']['sinr_db']} dB，干扰响应={bf['dsb']['interf_response_db']} dB"))
            print(format_trace_step(3, "无失真 MVDR 空间零陷", f"目标响应 |w^H a_s|={bf['mvdr']['target_response_mag']}，干扰零陷={bf['mvdr']['interf_response_db']} dB，SINR={bf['mvdr']['sinr_db']} dB（超 DSB +{bf['mvdr_over_dsb_gain_db']} dB）"))

    return {
        "raw_mic0_sinr_db": bf["raw_mic0"]["sinr_db"],
        "dsb_sinr_db": bf["dsb"]["sinr_db"],
        "dsb_interf_db": bf["dsb"]["interf_response_db"],
        "mvdr_target_mag": bf["mvdr"]["target_response_mag"],
        "mvdr_interf_db": bf["mvdr"]["interf_response_db"],
        "mvdr_sinr_db": bf["mvdr"]["sinr_db"],
        "mvdr_over_raw_gain_db": bf["mvdr_over_raw_gain_db"],
        "mvdr_over_dsb_gain_db": bf["mvdr_over_dsb_gain_db"],
    }


def _run_e14_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-02: Array-before-Codec vs Codec-before-Array phase distortion collapse."""
    sweep = _cached_ula_beamforming()["codec_phase_jitter_sweep"]
    drop_60 = round(sweep[0]["mean_sinr_db"] - sweep[3]["mean_sinr_db"], 3)
    if trace:
        for idx, row in enumerate(sweep, start=1):
            if lang == "en":
                print(format_trace_step(idx, f"Phase jitter +/-{row['phase_jitter_deg']:.0f} deg", f"SINR={row['mean_sinr_db']} dB, mean(dB)={row['mean_log_leakage_db']:.4f}, dB(mean power)={row['log_mean_leakage_db']:.4f}"))
            else:
                print(format_trace_step(idx, f"独立编码相位抖动 +/-{row['phase_jitter_deg']:.0f} 度", f"输出 SINR={row['mean_sinr_db']} dB，均值(dB)={row['mean_log_leakage_db']:.4f}，dB(均功率)={row['log_mean_leakage_db']:.4f}"))

    return {
        "coherent_0deg_sinr_db": sweep[0]["mean_sinr_db"],
        "jitter_15deg_sinr_db": sweep[1]["mean_sinr_db"],
        "jitter_30deg_sinr_db": sweep[2]["mean_sinr_db"],
        "jitter_60deg_sinr_db": sweep[3]["mean_sinr_db"],
        "jitter_90deg_sinr_db": sweep[4]["mean_sinr_db"],
        "sinr_drop_at_60deg_db": drop_60,
        "mean_log_leakage_at_60deg_db": sweep[3]["mean_log_leakage_db"],
        "log_mean_leakage_at_60deg_db": sweep[3]["log_mean_leakage_db"],
        "jensen_gap_at_60deg_db": sweep[3]["jensen_gap_db"],
        "interf_leak_at_60deg_db": sweep[3]["mean_interf_db"],
    }


def _run_e14_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-03: Iwamoto et al. (2022) OPD orthogonal decomposition (Raw vs Linear MVDR vs Nonlinear SE)."""
    s_clean, noise, s_mvdr, s_nonlin = _make_opd_benchmark_signals(seed=1403)
    y_raw = s_clean + noise
    opd_raw = iwamoto_opd_decompose(y_raw, s_clean, noise)
    opd_mvdr = iwamoto_opd_decompose(s_mvdr, s_clean, noise)
    opd_nonlin = iwamoto_opd_decompose(s_nonlin, s_clean, noise)
    res = {
        "raw_sdr_db": opd_raw["sdr_db"],
        "raw_ab_sdr_db": ab_sdr_db(opd_raw, lambda_art=10.0),
        "raw_art_power": round(opd_raw["power_art"], 14),
        "mvdr_sdr_db": opd_mvdr["sdr_db"],
        "mvdr_ab_sdr_db": ab_sdr_db(opd_mvdr, lambda_art=10.0),
        "mvdr_art_power": round(opd_mvdr["power_art"], 14),
        "nonlin_sdr_db": opd_nonlin["sdr_db"],
        "nonlin_snr_res_db": opd_nonlin["snr_res_db"],
        "nonlin_sar_db": opd_nonlin["sar_db"],
        "nonlin_ab_sdr_db": ab_sdr_db(opd_nonlin, lambda_art=10.0),
        "nonlin_pythagorean_err": opd_nonlin["pythagorean_err"],
        "nonlin_max_ortho_err": opd_nonlin["max_ortho_err"],
    }

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Raw noisy", f"SDR={res['raw_sdr_db']} dB, AB-SDR={res['raw_ab_sdr_db']} dB, P_art={res['raw_art_power']}"))
            print(format_trace_step(2, "Linear MVDR", f"SDR={res['mvdr_sdr_db']} dB, AB-SDR={res['mvdr_ab_sdr_db']} dB, P_art={res['mvdr_art_power']}"))
            print(format_trace_step(3, "Aggressive nonlinear SE", f"SDR={res['nonlin_sdr_db']} dB (looks great!) vs AB-SDR={res['nonlin_ab_sdr_db']} dB (worse than raw!), pyth_err={res['nonlin_pythagorean_err']:.2e}"))
        else:
            print(format_trace_step(1, "原始带噪语音基线", f"SDR={res['raw_sdr_db']} dB，AB-SDR={res['raw_ab_sdr_db']} dB，伪影功率 P_art={res['raw_art_power']}"))
            print(format_trace_step(2, "线性无失真 MVDR", f"SDR={res['mvdr_sdr_db']} dB，AB-SDR={res['mvdr_ab_sdr_db']} dB，伪影功率 P_art={res['mvdr_art_power']}"))
            print(format_trace_step(3, "激进非线性单麦增强", f"标准 SDR={res['nonlin_sdr_db']} dB（表面好看）但 AB-SDR 跌至 {res['nonlin_ab_sdr_db']} dB（劣于原带噪！），毕达哥拉斯误差={res['nonlin_pythagorean_err']:.2e}"))

    return res


def _run_e14_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-04: Observation Adding (OA) monotonic SAR & U-shaped WER valley."""
    s_clean, noise, _, s_nonlin = _make_opd_benchmark_signals(seed=1403)
    oa = evaluate_oa_sweep(
        s_nonlin, s_clean, noise,
        alphas=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        lambda_art=10.0, w_noise_wer=26.0, w_art_wer=260.0,
    )
    if trace:
        for idx, row in enumerate(oa["rows"], start=1):
            if lang == "en":
                print(format_trace_step(idx, f"OA alpha={row['alpha']:.1f}", f"SAR_tgt={row['sar_target_db']} dB, AB-SDR={row['ab_sdr_db']} dB, WER_proxy={row['wer_proxy_pct']}%"))
            else:
                print(format_trace_step(idx, f"观测回混系数 alpha={row['alpha']:.1f}", f"目标信伪比 SAR={row['sar_target_db']} dB，AB-SDR={row['ab_sdr_db']} dB，代理 WER={row['wer_proxy_pct']}%"))

    return {
        "raw_wer_pct": oa["raw_wer_pct"],
        "pure_se_wer_pct": oa["pure_se_wer_pct"],
        "best_oa_alpha": oa["best_oa_alpha"],
        "best_oa_wer_pct": oa["best_oa_wer_pct"],
        "best_oa_ab_sdr_db": oa["best_oa_ab_sdr_db"],
        "sar_strictly_monotonic": oa["sar_strictly_monotonic_in_1_minus_alpha"],
        "max_art_scale_err": oa["max_art_scale_err"],
        "alpha_0p6_sar_target_db": oa["rows"][4]["sar_target_db"],
        "alpha_1p0_sar_target_db": oa["rows"][-1]["sar_target_db"],
    }


def _run_e14_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-05: Generative SE paradigm comparison & <-5 dB phonetic hallucination cliff."""
    gse = compare_generative_se_hallucination(
        snr_db_list=(-10.0, -5.0, 0.0, 5.0, 10.0), n_utterances=60, seq_len=16, seed=1405,
    )
    sw = gse["snr_sweep"]
    if trace:
        for idx, row in enumerate(sw, start=1):
            if lang == "en":
                print(format_trace_step(idx, f"SNR={row['snr_db']:+5.1f} dB", f"SELM halluc={row['selm_halluc_rate_pct']}%, Hybrid halluc={row['hybrid_halluc_rate_pct']}%, disc_off_manifold={row['disc_off_manifold_mse']}"))
            else:
                print(format_trace_step(idx, f"输入信噪比 SNR={row['snr_db']:+5.1f} dB", f"纯离散 SELM 幻觉率={row['selm_halluc_rate_pct']}%，混合连续特征幻觉率={row['hybrid_halluc_rate_pct']}%，判别离流形 MSE={row['disc_off_manifold_mse']}"))

    return {
        "snr_m10_selm_halluc_pct": sw[0]["selm_halluc_rate_pct"],
        "snr_m10_hybrid_halluc_pct": sw[0]["hybrid_halluc_rate_pct"],
        "snr_m5_selm_per_pct": sw[1]["selm_discrete_per_pct"],
        "snr_m5_hybrid_per_pct": sw[1]["hybrid_cont_per_pct"],
        "snr_m5_selm_halluc_pct": sw[1]["selm_halluc_rate_pct"],
        "snr_m5_hybrid_halluc_pct": sw[1]["hybrid_halluc_rate_pct"],
        "snr_p5_selm_per_pct": sw[3]["selm_discrete_per_pct"],
        "snr_p5_hybrid_per_pct": sw[3]["hybrid_cont_per_pct"],
        "snr_m5_disc_off_manifold_mse": sw[1]["disc_off_manifold_mse"],
        "snr_m5_disc_recon_mse": sw[1]["disc_recon_mse"],
        "snr_m5_selm_recon_mse": sw[1]["selm_recon_mse"],
        "snr_m5_hybrid_recon_mse": sw[1]["hybrid_recon_mse"],
        "gen_on_manifold_mse": sw[1]["gen_on_manifold_mse"],
    }


def _run_e14_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-06: Miipher-2 million-hour corpus restoration budget & URGENT intrusive-vs-perceptual rift."""
    m2 = compute_miipher2_corpus_budget(corpus_hours=1_000_000.0, miipher2_rtf=0.0078, ar_selm_rtf=0.15, n_accelerators=64)
    systems_sisdr = [14.8, 13.9, 12.6, 10.2, 8.9, 7.4]
    systems_human_mos = [3.55, 3.68, 4.18, 4.35, 4.12, 3.95]
    rho_rift = _spearman_rank_corr(systems_sisdr, systems_human_mos)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Miipher-2 1M-hr budget (64x)", f"{m2['miipher2_accelerator_hours']} accel-hrs ({m2['miipher2_wall_days']} wall-days)"))
            print(format_trace_step(2, "AR-SELM 1M-hr budget (64x)", f"{m2['ar_selm_accelerator_hours']} accel-hrs ({m2['ar_selm_wall_days']} wall-days, {m2['speedup_x']}x slower)"))
            print(format_trace_step(3, "URGENT SI-SDR vs Human MOS Spearman", round(rho_rift, 4)))
        else:
            print(format_trace_step(1, "Miipher-2 百万小时清洗预算（64 卡）", f"{m2['miipher2_accelerator_hours']} 卡时（墙钟仅需 {m2['miipher2_wall_days']} 天）"))
            print(format_trace_step(2, "自回归 SELM 同规模清洗预算（64 卡）", f"{m2['ar_selm_accelerator_hours']} 卡时（墙钟需 {m2['ar_selm_wall_days']} 天，慢 {m2['speedup_x']} 倍）"))
            print(format_trace_step(3, "URGENT 传统 SI-SDR 对比真人 MOS 秩相关", round(rho_rift, 4)))

    return {
        "miipher2_accel_hours_1M": m2["miipher2_accelerator_hours"],
        "miipher2_wall_days_64x": m2["miipher2_wall_days"],
        "ar_selm_wall_days_64x": m2["ar_selm_wall_days"],
        "miipher2_speedup_x": m2["speedup_x"],
        "urgent_sisdr_vs_human_spearman": round(rho_rift, 4),
    }


def _run_e14_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-07: FOA AmbiX Active Intensity Vector 3D DOA & Diffuseness (Free-field vs Diffuse)."""
    rng7 = np.random.default_rng(1407)
    sig7 = rng7.standard_normal(4096)
    test_dirs = [(45.0, 0.0), (-60.0, 30.0), (135.0, -20.0)]
    max_free_err = 0.0
    recovered = []
    for az, el in test_dirs:
        foa_f = encode_foa_ambix(sig7, az, el)
        est = foa_active_intensity_doa(foa_f)
        err = angular_error_deg(unit_direction_vector(az, el), est["unit_doa"])
        max_free_err = max(max_free_err, err)
        recovered.append([est["azimuth_deg"], est["elevation_deg"], est["diffuseness"]])

    foa_diff = np.zeros((4, 4096), dtype=np.float64)
    n_iso = 24
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    for k in range(n_iso):
        z_k = 1.0 - 2.0 * (k + 0.5) / n_iso
        r_xy = math.sqrt(max(0.0, 1.0 - z_k * z_k))
        phi_k = 2.0 * math.pi * k / golden
        el_k = math.degrees(math.asin(z_k))
        az_k = math.degrees(math.atan2(r_xy * math.sin(phi_k), r_xy * math.cos(phi_k)))
        foa_diff += encode_foa_ambix(rng7.standard_normal(4096), az_k, el_k)
    diff_est = foa_active_intensity_doa(foa_diff)

    if trace:
        for idx, ((az, el), rec) in enumerate(zip(test_dirs, recovered), start=1):
            if lang == "en":
                print(format_trace_step(idx, f"Free-field ({az:+.0f}, {el:+.0f}) deg", f"est=({rec[0]:+.2f}, {rec[1]:+.2f}) deg, psi={rec[2]}"))
            else:
                print(format_trace_step(idx, f"自由场单声源 ({az:+.0f}°, {el:+.0f}°)", f"有功声强估计=({rec[0]:+.2f}°, {rec[1]:+.2f}°)，扩散度 psi={rec[2]}"))
        if lang == "en":
            print(format_trace_step(4, "24-source Fibonacci isotropic field", f"diffuseness psi={diff_est['diffuseness']}"))
        else:
            print(format_trace_step(4, "24 源斐波那契球面各向同性扩散场", f"扩散度 psi={diff_est['diffuseness']}（趋近 1.0）"))

    return {
        "recovered_az_el_psi": recovered,
        "max_free_field_err_deg": round(max_free_err, 6),
        "isotropic_diffuse_psi": diff_est["diffuseness"],
    }


def _run_e14_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-08: Mono-downmix spatial collapse & independent-channel codec phase collapse on FOA."""
    col = evaluate_foa_mono_and_phase_collapse(
        azimuth_deg=45.0, elevation_deg=20.0, phase_jitter_deg_list=(0.0, 20.0, 45.0, 90.0), seed=1408,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Full 4-ch AmbiX FOA", f"DOA err={col['full_foa_err_deg']} deg, psi={col['full_foa_diffuseness']}"))
            print(format_trace_step(2, "Mono W_FOA-only collapse", f"L2 diff={col['mono_w_only_diff_l2']}, Fisher={col['mono_w_fisher_info']}"))
            print(format_trace_step(3, "Scalar 4-ch avg ambiguity (30 vs 60 deg)", f"L2 diff={col['scalar_avg_30_vs_60_diff_l2']}"))
            for idx, row in enumerate(col["independent_codec_phase_sweep"], start=4):
                print(format_trace_step(idx, f"Codec phase jitter +/-{row['phase_jitter_deg']:.0f} deg", f"measured psi={row['measured_diffuseness']} vs theory={row['theory_diffuseness']}"))
        else:
            print(format_trace_step(1, "完整 4 通道 AmbiX FOA 定位", f"角度误差={col['full_foa_err_deg']} 度，扩散度 psi={col['full_foa_diffuseness']}"))
            print(format_trace_step(2, "仅留全向 W_FOA 通道空间坍缩", f"方向差异 L2={col['mono_w_only_diff_l2']}，Fisher 信息量={col['mono_w_fisher_info']}"))
            print(format_trace_step(3, "四通道标量平均混缩歧义（30° vs 60°）", f"特征差异 L2={col['scalar_avg_30_vs_60_diff_l2']}"))
            for idx, row in enumerate(col["independent_codec_phase_sweep"], start=4):
                print(format_trace_step(idx, f"独立通道编码相位抖动 +/-{row['phase_jitter_deg']:.0f}°", f"实测伪扩散度 psi={row['measured_diffuseness']} vs 理论值={row['theory_diffuseness']}"))

    return {
        "full_foa_err_deg": col["full_foa_err_deg"],
        "mono_w_only_diff_l2": col["mono_w_only_diff_l2"],
        "mono_w_fisher_info": col["mono_w_fisher_info"],
        "scalar_avg_30_vs_60_diff_l2": col["scalar_avg_30_vs_60_diff_l2"],
        "phase_jitter_45deg_psi": col["independent_codec_phase_sweep"][2]["measured_diffuseness"],
        "phase_jitter_90deg_psi": col["independent_codec_phase_sweep"][3]["measured_diffuseness"],
        "phase_jitter_90deg_theory_psi": col["independent_codec_phase_sweep"][3]["theory_diffuseness"],
    }


def _run_e14_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-09: Binaural ITD+ILD cone of confusion (+30 vs +150 deg & -60 deg) vs FOA unambiguous snapshot."""
    itd_30_ms = round(woodworth_itd_seconds(30.0) * 1e3, 4)
    itd_150_ms = round(woodworth_itd_seconds(150.0) * 1e3, 4)
    itd_m60_ms = round(woodworth_itd_seconds(-60.0) * 1e3, 4)
    rng9 = np.random.default_rng(1409)
    sig9 = rng9.standard_normal(4096)
    l_p30, r_p30 = decode_foa_to_binaural(encode_foa_ambix(sig9, 30.0, 0.0), sample_rate=16000)
    l_m30, r_m30 = decode_foa_to_binaural(encode_foa_ambix(sig9, -30.0, 0.0), sample_rate=16000)
    l_mono, r_mono = decode_foa_to_binaural(np.vstack([sig9, np.zeros((3, 4096))]), sample_rate=16000)
    ild_p30_db = round(10.0 * math.log10(float(np.mean(l_p30 ** 2)) / float(np.mean(r_p30 ** 2))), 3)
    ild_m30_db = round(10.0 * math.log10(float(np.mean(l_m30 ** 2)) / float(np.mean(r_m30 ** 2))), 3)
    ild_mono_db = round(10.0 * math.log10(float(np.mean(l_mono ** 2)) / float(np.mean(r_mono ** 2))), 6)
    foa_30 = foa_active_intensity_doa(encode_foa_ambix(sig9, 30.0, 0.0))["azimuth_deg"]
    foa_150 = foa_active_intensity_doa(encode_foa_ambix(sig9, 150.0, 0.0))["azimuth_deg"]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Woodworth ITD cone of confusion (+30 vs +150 deg)", f"ITD(+30)={itd_30_ms} ms == ITD(+150)={itd_150_ms} ms (diff=0.0), ITD(-60)={itd_m60_ms} ms"))
            print(format_trace_step(2, "Binaural ILD mirror symmetry", f"+30 deg={ild_p30_db:+.3f} dB, -30 deg={ild_m30_db:+.3f} dB, mono={ild_mono_db} dB"))
            print(format_trace_step(3, "4-ch FOA resolves front/back", f"[+30, +150] deg -> [{foa_30}, {foa_150}] deg"))
        else:
            print(format_trace_step(1, "Woodworth ITD 双耳混淆锥 (+30° vs +150°)", f"ITD(+30°)={itd_30_ms} ms == ITD(+150°)={itd_150_ms} ms（前后无法分辨），ITD(-60°)={itd_m60_ms} ms"))
            print(format_trace_step(2, "双耳强度差 ILD 左右镜像对称", f"+30°={ild_p30_db:+.3f} dB，-30°={ild_m30_db:+.3f} dB，单声道={ild_mono_db} dB"))
            print(format_trace_step(3, "4 通道 FOA 单帧无歧义分辨前后", f"[+30°, +150°] -> 估计 [{foa_30}°, {foa_150}°]"))

    return {
        "woodworth_itd_30deg_ms": itd_30_ms,
        "woodworth_itd_150deg_ms": itd_150_ms,
        "cone_of_confusion_itd_diff_ms": round(abs(itd_30_ms - itd_150_ms), 12),
        "woodworth_itd_m60deg_ms": itd_m60_ms,
        "binaural_ild_p30_db": ild_p30_db,
        "binaural_ild_m30_db": ild_m30_db,
        "binaural_ild_mono_db": ild_mono_db,
        "foa_resolves_30_vs_150_deg": [foa_30, foa_150],
    }


def _run_e14_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-10: SING single-mic microstructure DOA & narrowband/phone-cut failure boundary."""
    sing = evaluate_sing_monaural_microstructure(n_sectors=8, n_trials_per_sector=25, snr_db=15.0, seed=1410)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Broadband 16 kHz (1 mic)", f"acc={sing['broadband_16khz']['accuracy_pct']}%, MAE={sing['broadband_16khz']['mean_abs_err_deg']} deg"))
            print(format_trace_step(2, "Phone spectral proxy (3.4 kHz)", f"acc={sing['phone_8khz_cutoff']['accuracy_pct']}%, MAE={sing['phone_8khz_cutoff']['mean_abs_err_deg']} deg"))
            print(format_trace_step(3, "Narrowband 1 kHz tone", f"acc={sing['narrowband_1khz_tone']['accuracy_pct']}% (~chance 12.5%), MAE={sing['narrowband_1khz_tone']['mean_abs_err_deg']} deg"))
        else:
            print(format_trace_step(1, "宽带 16 kHz 单麦微结构定位", f"扇区准确率={sing['broadband_16khz']['accuracy_pct']}%，MAE={sing['broadband_16khz']['mean_abs_err_deg']}°"))
            print(format_trace_step(2, "电话 3.4 kHz 窄带截断退化", f"扇区准确率={sing['phone_8khz_cutoff']['accuracy_pct']}%，MAE={sing['phone_8khz_cutoff']['mean_abs_err_deg']}°"))
            print(format_trace_step(3, "1 kHz 窄带纯音失效边界", f"准确率跌至 {sing['narrowband_1khz_tone']['accuracy_pct']}%（逼近 12.5% 随机猜测），MAE={sing['narrowband_1khz_tone']['mean_abs_err_deg']}°"))

    return {
        "sector_counts": {
            mode: [sing[mode]["correct"], sing[mode]["total"]]
            for mode in ("broadband_16khz", "phone_8khz_cutoff", "narrowband_1khz_tone")
        },
        "chance_pct": 100.0 / sing["n_sectors"],
        "n_microphones": sing["n_microphones"],
        "broadband_16khz_acc_pct": sing["broadband_16khz"]["accuracy_pct"],
        "broadband_16khz_mae_deg": sing["broadband_16khz"]["mean_abs_err_deg"],
        "phone_8khz_acc_pct": sing["phone_8khz_cutoff"]["accuracy_pct"],
        "phone_8khz_mae_deg": sing["phone_8khz_cutoff"]["mean_abs_err_deg"],
        "narrowband_1khz_acc_pct": sing["narrowband_1khz_tone"]["accuracy_pct"],
        "narrowband_1khz_mae_deg": sing["narrowband_1khz_tone"]["mean_abs_err_deg"],
    }


def _run_e14_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-11: SO(3) Wigner-D 3D rotation equivariance on FOA spherical harmonics."""
    so3 = check_so3_foa_equivariance(
        azimuth_deg=35.0, elevation_deg=15.0,
        yaw1_deg=40.0, pitch1_deg=-20.0, roll1_deg=15.0,
        yaw2_deg=-55.0, pitch2_deg=25.0, roll2_deg=-10.0,
        seed=1411,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Orthogonality & det(D_1)", f"ortho_err={so3['ortho_err']:.2e}, det={so3['det_d1']}"))
            print(format_trace_step(2, "Group homomorphism D(R2 R1)==D(R2)D(R1)", f"err={so3['homomorphism_err']:.2e}"))
            print(format_trace_step(3, "Active-intensity equivariance", f"rel_err={so3['intensity_rel_equivariance_err']:.2e}, energy_err={so3['energy_rel_err']:.2e}, psi_err={so3['diffuseness_err']:.2e}"))
        else:
            print(format_trace_step(1, "Wigner-D 正交性与行列式检验", f"正交误差={so3['ortho_err']:.2e}，det(D_1)={so3['det_d1']}"))
            print(format_trace_step(2, "SO(3) 群同态 D(R2 R1)==D(R2)D(R1)", f"误差={so3['homomorphism_err']:.2e}"))
            print(format_trace_step(3, "有功声强旋转等变与能量/扩散度不变", f"声强等变相对误差={so3['intensity_rel_equivariance_err']:.2e}，能量误差={so3['energy_rel_err']:.2e}，扩散度误差={so3['diffuseness_err']:.2e}"))
    return so3


def _run_e14_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-12: Open-fit hearing-aid <5 ms comb-filtering wall (1, 2, 5, 12, 80 ms)."""
    comb_rows = {
        f"{int(d)}ms": comb_filter_metrics(delay_ms=d, direct_gain=1.0, processed_gain=0.85)
        for d in (1.0, 2.0, 5.0, 12.0, 80.0)
    }
    if trace:
        for idx, (k, v) in enumerate(comb_rows.items(), start=1):
            if lang == "en":
                print(format_trace_step(idx, f"Delay={k}", f"f0={v['first_notch_hz']} Hz, notches_300_4k={v['speech_band_notches']}, p2v={v['peak_to_notch_db']} dB, <=5ms={v['within_5ms_wall']}"))
            else:
                print(format_trace_step(idx, f"处理延迟={k}", f"首陷波={v['first_notch_hz']} Hz，语音带陷波数={v['speech_band_notches']}，峰谷差={v['peak_to_notch_db']} dB，满足 <=5 ms 墙={v['within_5ms_wall']}"))

    return {
        k: {
            "first_notch_hz": v["first_notch_hz"],
            "notch_spacing_hz": v["notch_spacing_hz"],
            "speech_band_notches": v["speech_band_notches"],
            "peak_to_notch_db": v["peak_to_notch_db"],
            "within_5ms_wall": v["within_5ms_wall"],
        }
        for k, v in comb_rows.items()
    }


def _run_e14_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-13: Semantic Hearing binaural cue preservation (common mask vs independent per-ear masks)."""
    sem_h = evaluate_semantic_hearing_binaural_cues(
        target_az_deg=45.0, interf_az_deg=-40.0, sample_rate=16000, duration_s=0.40, seed=1413,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Input vs Output SINR", f"in={sem_h['input_sinr_db']} dB -> shared={sem_h['shared_mask_sinr_db']} dB, ind={sem_h['independent_mask_sinr_db']} dB"))
            print(format_trace_step(2, "Per-TF-bin ILD distortion", f"shared={sem_h['shared_mask_tf_ild_err_db']} dB (exact!) vs independent={sem_h['independent_mask_tf_ild_err_db']} dB"))
        else:
            print(format_trace_step(1, "输入与输出信干噪比 SINR 提升", f"输入={sem_h['input_sinr_db']} dB -> 共享实掩码={sem_h['shared_mask_sinr_db']} dB，独立双耳掩码={sem_h['independent_mask_sinr_db']} dB"))
            print(format_trace_step(2, "逐时频点双耳强度差 ILD 畸变对比", f"共享掩码={sem_h['shared_mask_tf_ild_err_db']} dB（严格保真）vs 独立掩码={sem_h['independent_mask_tf_ild_err_db']} dB"))
    return sem_h


def _run_e14_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E15-14: Hard-constraint front-end x Omni LM architecture selector across 5 scenarios."""
    scenarios = {
        "open_fit_hearing_aid": select_frontend_omni_stack(latency_budget_ms=2.0, n_mics=2, needs_spatial_doa=True, open_fit_ear=True),
        "far_field_meeting_room": select_frontend_omni_stack(latency_budget_ms=40.0, n_mics=4, needs_spatial_doa=True, open_fit_ear=False),
        "single_mic_wearable_sing": select_frontend_omni_stack(latency_budget_ms=50.0, n_mics=1, needs_spatial_doa=True, open_fit_ear=False),
        "phone_full_duplex_agent": select_frontend_omni_stack(latency_budget_ms=40.0, n_mics=1, needs_spatial_doa=False, open_fit_ear=False),
        "million_hr_corpus_cleaner": select_frontend_omni_stack(latency_budget_ms=1000.0, n_mics=1, needs_spatial_doa=False, open_fit_ear=False, offline_corpus_scale=True),
    }
    if trace:
        for idx, (k, v) in enumerate(scenarios.items(), start=1):
            if lang == "en":
                print(format_trace_step(idx, k, f"{v['stack_id']} (algo_lat={v['algo_latency_ms']} ms, feasible={v['feasible']})"))
            else:
                print(format_trace_step(idx, f"场景 {k}", f"推荐栈={v['stack_id']}（算法延迟={v['algo_latency_ms']} ms，可行={v['feasible']}）"))

    return {
        k: {"stack_id": v["stack_id"], "algo_latency_ms": v["algo_latency_ms"], "feasible": v["feasible"]}
        for k, v in scenarios.items()
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (E15-01 .. E15-14)
# ---------------------------------------------------------------------------

_EXERCISE_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "E18-01", "aliases": ("E15-01",),
        "tier": 1,
        "title_zh": "姊妹书桥接 —— 4 麦 ULA 延迟求和与无失真 MVDR 对比",
        "title_en": "Sister-Book Bridge — 4-Mic ULA Delay-and-Sum Versus Distortionless MVDR",
        "equations": ("Eq. 18-1", "Eq. 18-2"),
        "epistemic": "exact",
        "section": "§18.1.2",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "对比 DSB 与 MVDR 在 +45 度干扰方向上的零陷深度及总 SINR 增益差。",
        "try_it_en": "Compare DSB vs MVDR interferer null depth at +45 deg and total output SINR gain.",
        "fn": _run_e14_01,
    },
    {
        "id": "E18-02", "aliases": ("E15-02",),
        "tier": 2,
        "title_zh": "先阵列后编码与独立编解码相位破坏的级联次序",
        "title_en": "Array-Before-Codec Versus Independent Codec Phase Destruction",
        "equations": ("Eq. 18-3",),
        "epistemic": "mechanistic_toy",
        "section": "§18.1.2",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "观察 +/-60 度独立通道相位抖动如何摧毁 MVDR 深零陷并令 SINR 下降 14.721 dB。",
        "try_it_en": "Watch +/-60 deg independent codec phase jitter destroy the MVDR null and drop SINR by 14.721 dB.",
        "fn": _run_e14_02,
    },
    {
        "id": "E18-03", "aliases": ("E15-03",),
        "tier": 2,
        "title_zh": "Iwamoto OPD 正交投影分解与 AB-SDR 伪影惩罚",
        "title_en": "Iwamoto OPD Orthogonal Decomposition and AB-SDR Artifact Penalty",
        "equations": ("Eq. 18-4", "Eq. 18-5", "Eq. 18-6"),
        "epistemic": "exact",
        "section": "§18.1.3",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "核对非线性 SE 的标准 SDR 飙升而惩罚伪影的 AB-SDR 反低于原始带噪输入。",
        "try_it_en": "Verify nonlinear SE boosts standard SDR yet falls below raw noisy input under AB-SDR.",
        "fn": _run_e14_03,
    },
    {
        "id": "E18-04", "aliases": ("E15-04",),
        "tier": 3,
        "title_zh": "观测回混（OA）的单调信伪比规律与 U 型 WER 谷底",
        "title_en": "Observation Adding Monotonic SAR Scaling and U-Shaped WER Curve",
        "equations": ("Eq. 18-7", "Eq. 18-8", "Eq. 18-9", "Eq. 18-10"),
        "epistemic": "mechanistic_toy",
        "section": "§18.1.3",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "跟踪 alpha 从 1.0 降至 0.6 时 SAR 严格单调上升且 WER 穿过 U 型最优点。",
        "try_it_en": "Track alpha from 1.0 down to 0.6 as SAR rises strictly monotonically through the U-shaped WER minimum.",
        "fn": _run_e14_04,
    },
    {
        "id": "E18-05", "aliases": ("E15-05",),
        "tier": 3,
        "title_zh": "生成式增强低信噪比音素幻觉悬崖对比",
        "title_en": "Generative SE Low-SNR Phonetic Hallucination Cliff",
        "equations": ("§18.2.3",),
        "epistemic": "mechanistic_toy",
        "section": "§18.2.3",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "对比 -5 dB 与 -10 dB 下硬离散 SELM 与连续特征混合模型的音素幻觉率落差。",
        "try_it_en": "Contrast hard-discrete SELM vs continuous-feature hybrid hallucination rates at -5/-10 dB SNR.",
        "fn": _run_e14_05,
    },
    {
        "id": "E18-06", "aliases": ("E15-06",),
        "tier": 1,
        "title_zh": "Miipher-2 百万小时语料清洗预算与 URGENT 指标裂谷",
        "title_en": "Miipher-2 Million-Hour Corpus Budget and the URGENT Metric–Perception Rift",
        "equations": ("§18.2.2–§18.2.3",),
        "epistemic": "stylized_model",
        "section": "§18.2.2–§18.2.3",
        "kernel": "ch15/core/beamforming_oa.py",
        "try_it_zh": "核算 64 卡清洗 100 万小时语料时 Miipher-2 对比自回归 SELM 的 19.2× 工期优势。",
        "try_it_en": "Check Miipher-2's 19.2x wall-clock speedup over AR-SELM on 1M hours across 64 accelerators.",
        "fn": _run_e14_06,
    },
    {
        "id": "E18-07", "aliases": ("E15-07",),
        "tier": 2,
        "title_zh": "AmbiX（ACN/SN3D）一阶全景声有功声强 3D 定位与扩散度",
        "title_en": "AmbiX (ACN/SN3D) FOA Active-Intensity 3D DOA and Diffuseness",
        "equations": ("Eq. 18-12", "Eq. 18-13", "Eq. 18-14", "Eq. 18-15"),
        "epistemic": "exact",
        "section": "§18.3.1",
        "kernel": "ch15/core/foa_ambix_so3.py",
        "try_it_zh": "调节 FFT 点数 n_fft（128–2048，默认 512），对比自由场单声源（误差 0.0°、psi=0）与 24 源球面各向同性扩散场（psi>0.9）。",
        "try_it_en": "Sweep n_fft (128-2048, default 512) to contrast free-field zero-error DOA (psi=0) against the 24-source isotropic diffuse field (psi>0.9).",
        "fn": _run_e14_07,
    },
    {
        "id": "E18-08", "aliases": ("E15-08",),
        "tier": 3,
        "title_zh": "单声道混缩空间坍缩与独立通道编码伪扩散度公式",
        "title_en": "Mono-Downmix Spatial Collapse and Independent-Codec Artificial Diffuseness",
        "equations": ("Eq. 18-16", "Eq. 18-17", "Eq. 18-18"),
        "epistemic": "mechanistic_toy",
        "section": "§18.3.2",
        "kernel": "ch15/core/foa_ambix_so3.py",
        "try_it_zh": "验证 +/-90 度独立通道相位抖动下的实测伪扩散度精准贴合理论公式 1 - (2/pi)^2 = 0.5947。",
        "try_it_en": "Verify +/-90 deg independent phase jitter matches exact theory 1 - (2/pi)^2 = 0.5947.",
        "fn": _run_e14_08,
    },
    {
        "id": "E18-09", "aliases": ("E15-09",),
        "tier": 2,
        "title_zh": "双耳混淆锥（ITD / ILD）对比 4 通道 FOA 单帧无歧义定位",
        "title_en": "Binaural Cone of Confusion Versus Single-Frame FOA Localization",
        "equations": ("Eq. 18-11",),
        "epistemic": "exact",
        "section": "§18.3.1",
        "kernel": "ch15/core/foa_ambix_so3.py",
        "try_it_zh": "核对 +30 度与 +150 度的 Woodworth ITD 严格相等（+0.2611 ms），而 4 通道 FOA 瞬间分辨前后。",
        "try_it_en": "Verify +30 and +150 deg share identical Woodworth ITD (+0.2611 ms) while 4-ch FOA resolves front vs back.",
        "fn": _run_e14_09,
    },
    {
        "id": "E18-10", "aliases": ("E15-10",),
        "tier": 3,
        "title_zh": "SING 单麦物理微结构定位与窄带/电话带宽失效边界",
        "title_en": "SING Monaural Physical Microstructure and Narrowband Failure Boundary",
        "equations": ("Eq. 18-19",),
        "epistemic": "mechanistic_toy",
        "section": "§18.3.3",
        "kernel": "ch15/core/hearing_aid_comb.py",
        "try_it_zh": "观察宽带 16 kHz 单麦识别率 >95%，一旦退化为 1 kHz 窄带纯音则立即跌落至随机猜测。",
        "try_it_en": "Observe broadband 16 kHz accuracy >95% collapse to random chance on a 1 kHz narrowband tone.",
        "fn": _run_e14_10,
    },
    {
        "id": "E18-11", "aliases": ("E15-11",),
        "tier": 2,
        "title_zh": "SO(3) Wigner-D 球谐旋转等变与能量不变性检验",
        "title_en": "SO(3) Wigner-D Spherical-Harmonic Rotation Equivariance",
        "equations": ("Eq. 18-20", "Eq. 18-21", "Eq. 18-22", "Eq. 18-23", "Eq. 18-24"),
        "epistemic": "exact",
        "section": "§18.4.1",
        "kernel": "ch15/core/foa_ambix_so3.py",
        "try_it_zh": "检验三维欧拉复合旋转下群同态、声强等变与总能量/扩散度不变误差全部 < 1e-14。",
        "try_it_en": "Confirm homomorphism, active-intensity equivariance, and energy/diffuseness invariance < 1e-14.",
        "fn": _run_e14_11,
    },
    {
        "id": "E18-12", "aliases": ("E15-12",),
        "tier": 2,
        "title_zh": "开放式助听器 5 ms 声学梳状滤波墙定量扫描",
        "title_en": "Open-Fit Hearing-Aid <5 ms Acoustic Comb-Filtering Wall",
        "equations": ("Eq. 18-25", "Eq. 18-26", "Eq. 18-27"),
        "epistemic": "exact",
        "section": "§18.4.2",
        "kernel": "ch15/core/hearing_aid_comb.py",
        "try_it_zh": "调节助听处理延迟 delay_ms（0.5–80.0 ms，默认 5.0）与处理通道增益 processed_gain（默认 0.85），量化 2/12/80 ms 的梳状陷波密度与峰谷深度。",
        "try_it_en": "Sweep delay_ms (0.5-80.0 ms, default 5.0) and processed_gain (default 0.85) to quantify comb-filter notch density and peak-to-valley depth.",
        "fn": _run_e14_12,
    },
    {
        "id": "E18-13", "aliases": ("E15-13",),
        "tier": 3,
        "title_zh": "Semantic Hearing 共享双耳实数掩码对比独立分耳掩码",
        "title_en": "Semantic Hearing Shared Real Mask Versus Independent Per-Ear Masks",
        "equations": ("Eq. 18-28", "Eq. 18-29"),
        "epistemic": "mechanistic_toy",
        "section": "§18.4.3",
        "kernel": "ch15/core/hearing_aid_comb.py",
        "try_it_zh": "验证共享双耳实数掩码在降噪提 SINR 的同时保持 0.0 dB 时频 ILD 畸变。",
        "try_it_en": "Verify a shared real binaural mask preserves 0.0 dB per-TF-bin ILD distortion while boosting SINR.",
        "fn": _run_e14_13,
    },
    {
        "id": "E18-14", "aliases": ("E15-14",),
        "tier": 4,
        "title_zh": "五大真实声学场景的前端—全模态硬约束架构选型",
        "title_en": "Hard-Constraint Front-End-to-Omni Routing Across Five Real Scenarios",
        "equations": ("§18.5.1",),
        "epistemic": "exact",
        "section": "§18.5.1",
        "kernel": "ch15/core/hearing_aid_comb.py",
        "try_it_zh": "试将助听器预算调低至 1.0 ms 或将远场会议麦数降至 1，观察路由与可行性闸门切换。",
        "try_it_en": "Lower the hearing-aid latency budget to 1.0 ms or drop mic count to 1 to see stack routing adapt.",
        "fn": _run_e14_14,
    },
)


def _build_cli() -> Any:
    """Build unified ChapterCLI when codes.chapters.ch00.cli_runner is importable."""
    specs = tuple(ExerciseSpec(**entry) for entry in _EXERCISE_DEFS)
    return ChapterCLI(
        chapter_id="ch15",
        title_zh="第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强",
        title_en="Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE",
        specs=specs,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E15-01..E15-14 deterministically on CPU (<= 0.5 s) and return verified summaries."""
    return {entry["id"]: entry["fn"](trace=False, lang="zh") for entry in _EXERCISE_DEFS}


def _fallback_main(argv: Sequence[str] | None = None) -> int:
    """Pure stdlib argparse fallback CLI (zero dependency on ch00.cli_runner)."""
    parser = argparse.ArgumentParser(prog="ch15", description="Chapter 15 zero-GPU experiments (E15-01..E15-14)")
    parser.add_argument("--list", action="store_true", help="List E15-01..E15-14 without executing.")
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
                print(f"[{eid}] {json.dumps(summary, ensure_ascii=False)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to ch00.cli_runner when available."""
    if _HAS_CLI_RUNNER:
        return _build_cli().main(argv)
    return _fallback_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
