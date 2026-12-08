"""Chapter 14 runnable zero-GPU experiments E14-01 through E14-14.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from codes.chapters.ch14.core.spatial_foa_bridge import (
    ab_sdr_db,
    angular_error_deg,
    check_so3_foa_equivariance,
    comb_filter_metrics,
    compare_generative_se_hallucination,
    compute_miipher2_corpus_budget,
    decode_foa_to_binaural,
    encode_foa_ambix,
    evaluate_foa_mono_and_phase_collapse,
    evaluate_oa_sweep,
    evaluate_semantic_hearing_binaural_cues,
    evaluate_sing_monaural_microstructure,
    foa_active_intensity_doa,
    iwamoto_opd_decompose,
    select_frontend_omni_stack,
    simulate_ula_beamforming_vs_codec_phase,
    unit_direction_vector,
    woodworth_itd_seconds,
)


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
    # slightly attenuates speech (0.88 * s_clean), but injects orthogonal nonlinear musical-noise
    # & spectral-hole processing artifacts!
    raw_art = rng.standard_normal(n)
    # Orthogonalize artifact against span{s_clean, noise}
    basis = np.column_stack([s_clean, noise])
    coeffs, *_ = np.linalg.lstsq(basis, raw_art, rcond=None)
    art_ortho = raw_art - basis @ coeffs
    art_ortho /= float(np.sqrt(np.mean(art_ortho ** 2)))
    # Artifact power ~ -12.6 dB relative to clean speech: raises standard SDR to +11.4 dB
    # (far above +3 dB raw), yet orthogonal artifacts degrade ASR worse than raw noisy input!
    s_nonlin = 0.90 * s_clean + 0.14 * noise + 0.22 * art_ortho
    return s_clean, noise, s_mvdr, s_nonlin


def run_all_experiments() -> dict[str, dict]:
    """Run E14-01..E14-14 deterministically on CPU (<= 0.5 s) and return verified summaries."""
    out: dict[str, dict] = {}

    # E14-01: 4-mic ULA DSB vs MVDR distortionless spatial filtering (sister-book bridge)
    bf = simulate_ula_beamforming_vs_codec_phase(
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
    out["E14-01"] = {
        "raw_mic0_sinr_db": bf["raw_mic0"]["sinr_db"],
        "dsb_sinr_db": bf["dsb"]["sinr_db"],
        "dsb_interf_db": bf["dsb"]["interf_response_db"],
        "mvdr_target_mag": bf["mvdr"]["target_response_mag"],
        "mvdr_interf_db": bf["mvdr"]["interf_response_db"],
        "mvdr_sinr_db": bf["mvdr"]["sinr_db"],
        "mvdr_over_raw_gain_db": bf["mvdr_over_raw_gain_db"],
        "mvdr_over_dsb_gain_db": bf["mvdr_over_dsb_gain_db"],
    }

    # E14-02: Array-before-Codec vs Codec-before-Array phase distortion collapse
    sweep = bf["codec_phase_jitter_sweep"]
    out["E14-02"] = {
        "coherent_0deg_sinr_db": sweep[0]["mean_sinr_db"],
        "jitter_15deg_sinr_db": sweep[1]["mean_sinr_db"],
        "jitter_30deg_sinr_db": sweep[2]["mean_sinr_db"],
        "jitter_60deg_sinr_db": sweep[3]["mean_sinr_db"],
        "jitter_90deg_sinr_db": sweep[4]["mean_sinr_db"],
        "sinr_drop_at_60deg_db": round(sweep[0]["mean_sinr_db"] - sweep[3]["mean_sinr_db"], 3),
        "interf_leak_at_60deg_db": sweep[3]["mean_interf_db"],
    }

    # E14-03: Iwamoto et al. (2022) OPD orthogonal decomposition (Raw vs Linear MVDR vs Nonlinear SE)
    s_clean, noise, s_mvdr, s_nonlin = _make_opd_benchmark_signals(seed=1403)
    y_raw = s_clean + noise
    opd_raw = iwamoto_opd_decompose(y_raw, s_clean, noise)
    opd_mvdr = iwamoto_opd_decompose(s_mvdr, s_clean, noise)
    opd_nonlin = iwamoto_opd_decompose(s_nonlin, s_clean, noise)
    out["E14-03"] = {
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

    # E14-04: Observation Adding (OA) y_hat = alpha * s_hat + (1 - alpha) * y monotonic SAR & U-shaped WER
    oa = evaluate_oa_sweep(
        s_nonlin,
        s_clean,
        noise,
        alphas=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        lambda_art=10.0,
        w_noise_wer=26.0,
        w_art_wer=260.0,
    )
    out["E14-04"] = {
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

    # E14-05: Generative SE paradigm comparison & <-5 dB phonetic hallucination cliff (SELM vs LLaSE-G1/UniPASE)
    gse = compare_generative_se_hallucination(
        snr_db_list=(-10.0, -5.0, 0.0, 5.0, 10.0),
        n_utterances=60,
        seq_len=16,
        seed=1405,
    )
    sw = gse["snr_sweep"]
    out["E14-05"] = {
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

    # E14-06: Miipher-2 million-hour corpus restoration budget & URGENT intrusive-vs-perceptual rift
    m2 = compute_miipher2_corpus_budget(corpus_hours=1_000_000.0, miipher2_rtf=0.0078, ar_selm_rtf=0.15, n_accelerators=64)
    # Stylized 6-system URGENT-style benchmark panel illustrating metric-vs-human rank inversion:
    # Discriminative models score highest on intrusive SI-SDR, whereas generative/hybrid models top human preference!
    systems_sisdr = [14.8, 13.9, 12.6, 10.2, 8.9, 7.4]
    systems_human_mos = [3.55, 3.68, 4.18, 4.35, 4.12, 3.95]
    rho_rift = _spearman_rank_corr(systems_sisdr, systems_human_mos)
    out["E14-06"] = {
        "miipher2_accel_hours_1M": m2["miipher2_accelerator_hours"],
        "miipher2_wall_days_64x": m2["miipher2_wall_days"],
        "ar_selm_wall_days_64x": m2["ar_selm_wall_days"],
        "miipher2_speedup_x": m2["speedup_x"],
        "urgent_sisdr_vs_human_spearman": round(rho_rift, 4),
    }

    # E14-07: FOA AmbiX (W_FOA, Y, Z, X) Active Intensity Vector 3D DOA & Diffuseness (Free-field vs Diffuse)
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

    # Isotropic 3D diffuse field: sum of 24 uncorrelated sources on Fibonacci sphere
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
    out["E14-07"] = {
        "recovered_az_el_psi": recovered,
        "max_free_field_err_deg": round(max_free_err, 6),
        "isotropic_diffuse_psi": diff_est["diffuseness"],
    }

    # E14-08: Mono-downmix spatial collapse & independent-channel codec phase collapse on FOA
    col = evaluate_foa_mono_and_phase_collapse(
        azimuth_deg=45.0,
        elevation_deg=20.0,
        phase_jitter_deg_list=(0.0, 20.0, 45.0, 90.0),
        seed=1408,
    )
    out["E14-08"] = {
        "full_foa_err_deg": col["full_foa_err_deg"],
        "mono_w_only_diff_l2": col["mono_w_only_diff_l2"],
        "mono_w_fisher_info": col["mono_w_fisher_info"],
        "scalar_avg_30_vs_60_diff_l2": col["scalar_avg_30_vs_60_diff_l2"],
        "phase_jitter_45deg_psi": col["independent_codec_phase_sweep"][2]["measured_diffuseness"],
        "phase_jitter_90deg_psi": col["independent_codec_phase_sweep"][3]["measured_diffuseness"],
        "phase_jitter_90deg_theory_psi": col["independent_codec_phase_sweep"][3]["theory_diffuseness"],
    }

    # E14-09: Spatial-AST / BAT binaural ITD+ILD cone of confusion vs FOA unambiguous snapshot
    itd_45_ms = round(woodworth_itd_seconds(45.0) * 1e3, 4)
    itd_135_ms = round(woodworth_itd_seconds(135.0) * 1e3, 4)
    itd_m45_ms = round(woodworth_itd_seconds(-45.0) * 1e3, 4)
    rng9 = np.random.default_rng(1409)
    sig9 = rng9.standard_normal(4096)
    l_p45, r_p45 = decode_foa_to_binaural(encode_foa_ambix(sig9, 45.0, 0.0), sample_rate=16000)
    l_m45, r_m45 = decode_foa_to_binaural(encode_foa_ambix(sig9, -45.0, 0.0), sample_rate=16000)
    l_mono, r_mono = decode_foa_to_binaural(np.vstack([sig9, np.zeros((3, 4096))]), sample_rate=16000)
    ild_p45_db = round(10.0 * math.log10(float(np.mean(l_p45 ** 2)) / float(np.mean(r_p45 ** 2))), 3)
    ild_m45_db = round(10.0 * math.log10(float(np.mean(l_m45 ** 2)) / float(np.mean(r_m45 ** 2))), 3)
    ild_mono_db = round(10.0 * math.log10(float(np.mean(l_mono ** 2)) / float(np.mean(r_mono ** 2))), 6)
    foa_45 = foa_active_intensity_doa(encode_foa_ambix(sig9, 45.0, 0.0))["azimuth_deg"]
    foa_135 = foa_active_intensity_doa(encode_foa_ambix(sig9, 135.0, 0.0))["azimuth_deg"]
    out["E14-09"] = {
        "woodworth_itd_45deg_ms": itd_45_ms,
        "woodworth_itd_135deg_ms": itd_135_ms,
        "cone_of_confusion_itd_diff_ms": round(abs(itd_45_ms - itd_135_ms), 12),
        "woodworth_itd_m45deg_ms": itd_m45_ms,
        "binaural_ild_p45_db": ild_p45_db,
        "binaural_ild_m45_db": ild_m45_db,
        "binaural_ild_mono_db": ild_mono_db,
        "foa_resolves_45_vs_135_deg": [foa_45, foa_135],
    }

    # E14-10: SING (2504.08907) single-mic microstructure DOA & narrowband/phone-cut failure boundary
    sing = evaluate_sing_monaural_microstructure(n_sectors=8, n_trials_per_sector=25, snr_db=15.0, seed=1410)
    out["E14-10"] = {
        "n_microphones": sing["n_microphones"],
        "broadband_16khz_acc_pct": sing["broadband_16khz"]["accuracy_pct"],
        "broadband_16khz_mae_deg": sing["broadband_16khz"]["mean_abs_err_deg"],
        "phone_8khz_acc_pct": sing["phone_8khz_cutoff"]["accuracy_pct"],
        "phone_8khz_mae_deg": sing["phone_8khz_cutoff"]["mean_abs_err_deg"],
        "narrowband_1khz_acc_pct": sing["narrowband_1khz_tone"]["accuracy_pct"],
        "narrowband_1khz_mae_deg": sing["narrowband_1khz_tone"]["mean_abs_err_deg"],
    }

    # E14-11: [★★] SO(3) Wigner-D 3D rotation equivariance on FOA spherical harmonics
    so3 = check_so3_foa_equivariance(
        azimuth_deg=35.0,
        elevation_deg=15.0,
        yaw1_deg=40.0,
        pitch1_deg=-20.0,
        roll1_deg=15.0,
        yaw2_deg=-55.0,
        pitch2_deg=25.0,
        roll2_deg=-10.0,
        seed=1411,
    )
    out["E14-11"] = so3

    # E14-12: [★★] Open-fit hearing-aid <5 ms comb-filtering wall (1, 2, 5, 12, 80 ms)
    comb_rows = {
        f"{int(d)}ms": comb_filter_metrics(delay_ms=d, direct_gain=1.0, processed_gain=0.85)
        for d in (1.0, 2.0, 5.0, 12.0, 80.0)
    }
    out["E14-12"] = {
        k: {
            "first_notch_hz": v["first_notch_hz"],
            "notch_spacing_hz": v["notch_spacing_hz"],
            "speech_band_notches": v["speech_band_notches"],
            "peak_to_notch_db": v["peak_to_notch_db"],
            "within_5ms_wall": v["within_5ms_wall"],
        }
        for k, v in comb_rows.items()
    }

    # E14-13: [★★] Semantic Hearing binaural cue preservation (common mask vs independent per-ear masks)
    sem_h = evaluate_semantic_hearing_binaural_cues(
        target_az_deg=45.0, interf_az_deg=-40.0, sample_rate=16000, duration_s=0.40, seed=1413
    )
    out["E14-13"] = sem_h

    # E14-14: Hard-constraint front-end x Omni LM architecture selector across 5 real-world scenarios
    scenarios = {
        "open_fit_hearing_aid": select_frontend_omni_stack(
            latency_budget_ms=2.0, n_mics=2, needs_spatial_doa=True, open_fit_ear=True
        ),
        "far_field_meeting_room": select_frontend_omni_stack(
            latency_budget_ms=40.0, n_mics=4, needs_spatial_doa=True, open_fit_ear=False
        ),
        "single_mic_wearable_sing": select_frontend_omni_stack(
            latency_budget_ms=50.0, n_mics=1, needs_spatial_doa=True, open_fit_ear=False
        ),
        "phone_full_duplex_agent": select_frontend_omni_stack(
            latency_budget_ms=40.0, n_mics=1, needs_spatial_doa=False, open_fit_ear=False
        ),
        "million_hr_corpus_cleaner": select_frontend_omni_stack(
            latency_budget_ms=1000.0, n_mics=1, needs_spatial_doa=False, open_fit_ear=False, offline_corpus_scale=True
        ),
    }
    out["E14-14"] = {
        k: {"stack_id": v["stack_id"], "algo_latency_ms": v["algo_latency_ms"], "feasible": v["feasible"]}
        for k, v in scenarios.items()
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"Chapter 14 zero-GPU experiments completed: {len(results)} exercises in {elapsed:.4f} s")
    for key in sorted(results.keys()):
        print(f"  {key}: {json.dumps(results[key], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
