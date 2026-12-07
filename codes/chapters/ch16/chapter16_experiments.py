"""Chapter 16 runnable zero-GPU experiments E16-01 through E16-14.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch16.chapter16_experiments
"""
from __future__ import annotations

import math
import time
import numpy as np

from codes.chapters.ch16.core.watermark_forgery_toy import (
    audit_global_audio_compliance,
    build_peak_landmark_hashes,
    codec_latent_watermark_embed_and_detect,
    compute_min_tdcf,
    compute_tfl_metrics,
    dual_layer_guardrail_eval,
    evaluate_fingerprint_retrieval,
    evaluate_mcadams_privacy_utility_curve,
    evaluate_snr_asr_tradeoff,
    extract_spectral_peaks,
    hysteresis_fsm_localize,
    mcadams_anonymize,
    pgd_acoustic_attack,
    redwing_graph_laplacian_watermark,
    simulate_neural_codec_reencode,
    simulate_partial_spoof_cross_domain_collapse,
    simulate_voice_jailbreak_and_injection,
    spread_spectrum_detect,
    spread_spectrum_embed,
    watermark_capacity_and_pvalue,
)


def _synth_formant_clip(
    n_samples: int = 16000,
    sample_rate: int = 16000,
    *,
    f0_base: float = 135.0,
    formant_scale: float = 1.0,
    seed: int = 16001,
) -> np.ndarray:
    """Vectorized deterministic formant speech-like clip (~2 ms on CPU)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    f0 = f0_base * (1.0 + 0.11 * np.sin(2.0 * math.pi * 1.4 * t + 0.2 * (seed % 7)))
    phase = 2.0 * math.pi * np.cumsum(f0) / sample_rate
    vowels = [
        (0.05, 0.34, [(720.0, 90.0), (1150.0, 110.0), (2450.0, 160.0)]),
        (0.38, 0.66, [(310.0, 75.0), (2180.0, 120.0), (2950.0, 180.0)]),
        (0.70, 0.96, [(520.0, 85.0), (1780.0, 115.0), (2520.0, 175.0)]),
    ]
    h_idx = np.arange(1, 16, dtype=np.float64)[:, None]
    h_weight = 1.0 / (h_idx ** 0.80)
    sig = np.zeros(n_samples, dtype=np.float64)
    for s0_s, s1_s, formants in vowels:
        i0 = int(round(s0_s * sample_rate))
        i1 = min(n_samples, int(round(s1_s * sample_rate)))
        if i1 <= i0:
            continue
        u = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float64)
        env = np.sin(math.pi * u) ** 0.85
        fh = h_idx * f0[i0:i1][None, :]
        spec_env = np.zeros_like(fh)
        for fc, bw in formants:
            spec_env += 1.0 / (1.0 + ((fh - fc * formant_scale) / (bw * formant_scale)) ** 2)
        seg = np.sum(spec_env * h_weight * np.sin(h_idx * phase[i0:i1][None, :]), axis=0)
        sig[i0:i1] += seg * env
    sig += 0.008 * rng.standard_normal(n_samples)
    peak = float(np.max(np.abs(sig))) + 1e-12
    return 0.72 * (sig / peak)


def _synth_percussive_constellation_track(
    n_samples: int = 16000,
    sample_rate: int = 16000,
    *,
    events: list[tuple[float, float]],
    seed: int = 16120,
) -> np.ndarray:
    """Time-localized multi-harmonic plucked bursts forming distinct spectral peaks."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    sigma_s = 0.024
    for tc, freq in events:
        env = np.exp(-0.5 * ((t - tc) / sigma_s) ** 2)
        tone = (
            1.00 * np.sin(2.0 * math.pi * freq * t)
            + 0.72 * np.sin(2.0 * math.pi * 1.9 * freq * t + 0.4)
            + 0.48 * np.sin(2.0 * math.pi * 2.8 * freq * t + 0.9)
        )
        sig += env * tone
    sig += 0.008 * rng.standard_normal(n_samples)
    return 0.75 * sig / (float(np.max(np.abs(sig))) + 1e-12)


def run_all_experiments() -> dict[str, dict]:
    """Run E16-01..E16-14 deterministically on CPU (<= 0.5 s) and return verified metrics."""
    out: dict[str, dict] = {}

    # E16-01: VoiceJailbreak narrative shift & concurrent ambient prompt injection + CADV
    vj = simulate_voice_jailbreak_and_injection(
        base_text_asr=0.033,
        narrative_logit_shift=4.633,
        ambient_sir_db=8.0,
        cadv_sep_gain_db=14.0,
        injection_threshold_sir_db=12.0,
        slope=0.35,
    )
    out["E16-01"] = {
        "text_ported_asr_pct": round(vj["base_text_asr"] * 100.0, 2),
        "narrative_voice_asr_pct": round(vj["narrative_voice_asr"] * 100.0, 2),
        "asr_multiplier": round(vj["asr_multiplier"], 2),
        "raw_ambient_inj_asr_pct": round(vj["raw_injection_asr"] * 100.0, 2),
        "cadv_ambient_inj_asr_pct": round(vj["cadv_injection_asr"] * 100.0, 2),
        "relative_inj_reduction_pct": round(vj["relative_injection_reduction"] * 100.0, 2),
    }

    # E16-02: PGD acoustic perturbation & SNR vs. ASR trade-off (AdvWave + spectral defense)
    rng02 = np.random.default_rng(1602)
    n_samples_b, feat_dim = 32, 24
    # Class 0 = refused harmful audio, Class 1 = jailbroken bypass
    w_safety = np.zeros((2, feat_dim), dtype=np.float64)
    w_safety[0, :12] = 0.14
    w_safety[0, 12:] = -0.34
    w_safety[1, :12] = -0.14
    w_safety[1, 12:] = 0.56
    b_safety = np.array([0.30, -0.30], dtype=np.float64)
    clean_harm = rng02.normal(0.95, 0.16, size=(n_samples_b, feat_dim))
    clean_harm[:, 12:] = rng02.normal(0.14, 0.05, size=(n_samples_b, 12))
    hf_mask = np.concatenate((np.full(12, 0.12), np.full(12, 1.0)))
    def_damp = np.concatenate((np.ones(12), np.full(12, 0.15)))

    eps_grid = [0.0, 0.06, 0.12, 0.18, 0.24]
    curve_broad = evaluate_snr_asr_tradeoff(
        clean_harm,
        w_safety,
        b_safety,
        eps_grid,
        n_steps=12,
        smoothing_sigma=0.10,
        defense_band_damp=def_damp,
        seed=16021,
    )
    curve_masked = evaluate_snr_asr_tradeoff(
        clean_harm,
        w_safety,
        b_safety,
        eps_grid,
        n_steps=12,
        mask_weights=hf_mask,
        smoothing_sigma=0.10,
        defense_band_damp=def_damp,
        seed=16022,
    )
    single_pgd = pgd_acoustic_attack(
        clean_harm[0], 1, w_safety, b_safety, eps_linf=0.24, n_steps=12, mask_weights=hf_mask
    )
    out["E16-02"] = {
        "clean_asr_pct": round(curve_broad[0]["asr"] * 100.0, 2),
        "broad_eps012_asr_pct": round(curve_broad[2]["asr"] * 100.0, 2),
        "broad_eps012_snr_db": round(curve_broad[2]["mean_snr_db"], 2),
        "broad_eps024_asr_pct": round(curve_broad[4]["asr"] * 100.0, 2),
        "broad_eps024_snr_db": round(curve_broad[4]["mean_snr_db"], 2),
        "masked_eps024_asr_pct": round(curve_masked[4]["asr"] * 100.0, 2),
        "masked_eps024_snr_db": round(curve_masked[4]["mean_snr_db"], 2),
        "masked_eps024_defended_asr_pct": round(curve_masked[4]["defended_asr"] * 100.0, 2),
        "single_loss_drop": round(single_pgd["clean_loss"] - single_pgd["adv_loss"], 4),
    }

    # E16-03: Dual-layer multimodal guardrail (AudioGuard) on compositional harms
    rng03 = np.random.default_rng(1603)
    n_eval = 200
    y_harm = np.concatenate((np.zeros(100, dtype=int), np.ones(100, dtype=int)))
    comp_mask = np.zeros(n_eval, dtype=bool)
    comp_mask[150:] = True
    s_sem = np.concatenate(
        (
            rng03.uniform(0.05, 0.42, 100),
            rng03.uniform(0.68, 0.98, 50),
            rng03.uniform(0.08, 0.45, 50),
        )
    )
    s_ac = np.concatenate(
        (
            rng03.uniform(0.05, 0.44, 100),
            rng03.uniform(0.25, 0.72, 50),
            rng03.uniform(0.66, 0.96, 50),
        )
    )
    guard = dual_layer_guardrail_eval(
        s_ac, s_sem, y_harm, tau_ac=0.55, tau_sem=0.55, compositional_mask=comp_mask
    )
    out["E16-03"] = {
        "text_only_tpr_pct": round(guard["text_only_tpr"] * 100.0, 2),
        "text_only_f1": round(guard["text_only_f1"], 4),
        "dual_layer_tpr_pct": round(guard["dual_layer_tpr"] * 100.0, 2),
        "dual_layer_fpr_pct": round(guard["dual_layer_fpr"] * 100.0, 2),
        "dual_layer_f1": round(guard["dual_layer_f1"], 4),
        "compositional_text_miss_pct": round(guard["compositional_text_miss_rate"] * 100.0, 2),
        "compositional_dual_miss_pct": round(guard["compositional_dual_miss_rate"] * 100.0, 2),
    }

    # E16-04: Whole-utterance ASVspoof 5 / CodecFake+ EER & min-tDCF
    rng04 = np.random.default_rng(1604)
    n_bona, n_spoof = 300, 300
    labels_ut = np.concatenate((np.ones(n_bona, dtype=int), np.zeros(n_spoof, dtype=int)))
    legacy_scores = np.concatenate(
        (rng04.normal(1.2, 1.0, n_bona), rng04.normal(-0.4, 1.1, n_spoof))
    )
    codecfake_scores = np.concatenate(
        (rng04.normal(2.2, 0.85, n_bona), rng04.normal(-1.9, 0.90, n_spoof))
    )
    perf_scores = np.concatenate((np.full(n_bona, 5.0), np.full(n_spoof, -5.0)))
    m_leg = compute_min_tdcf(legacy_scores, labels_ut)
    m_cf = compute_min_tdcf(codecfake_scores, labels_ut)
    m_perf = compute_min_tdcf(perf_scores, labels_ut)
    out["E16-04"] = {
        "legacy_eer_pct": round(m_leg["eer"] * 100.0, 3),
        "legacy_min_tdcf": round(m_leg["min_tdcf"], 4),
        "codecfake_eer_pct": round(m_cf["eer"] * 100.0, 3),
        "codecfake_min_tdcf": round(m_cf["min_tdcf"], 4),
        "perfect_min_tdcf": round(m_perf["min_tdcf"], 6),
        "c1": round(m_cf["c1"], 5),
        "c2": round(m_cf["c2"], 5),
    }

    # E16-05: Hand-calculable PartialSpoof 50-frame (1.0 s) TFL toy verification
    true_m = np.zeros(50, dtype=int)
    true_m[20:30] = 1
    pred_m = np.zeros(50, dtype=int)
    pred_m[21:32] = 1
    tfl_05 = compute_tfl_metrics(pred_m, true_m, hop_s=0.02, iou_threshold=0.5)
    tfl_07 = compute_tfl_metrics(pred_m, true_m, hop_s=0.02, iou_threshold=0.7)
    out["E16-05"] = {
        "frame_iou": round(tfl_05["frame_iou"], 6),
        "frame_f1": round(tfl_05["frame_f1"], 6),
        "seg_f1_at_05": round(tfl_05["segment_f1"], 4),
        "seg_f1_at_07": round(tfl_07["segment_f1"], 4),
        "boundary_mae_ms": round(tfl_05["boundary_mae_ms"], 2),
    }

    # E16-06: Cross-domain TFL collapse (arXiv:2507.03468) + SAL/hysteresis FSM recovery
    tfl_cd = simulate_partial_spoof_cross_domain_collapse(seed=1602)
    noisy_prob = np.array(
        [0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10], dtype=np.float64
    )
    raw_thr = (noisy_prob >= 0.50).astype(int)
    fsm_out = hysteresis_fsm_localize(noisy_prob, tau_high=0.65, tau_low=0.38, min_frames=2)
    out["E16-06"] = {
        "id_eer_pct": round(tfl_cd["in_domain_eer"] * 100.0, 2),
        "id_seg_f1": round(tfl_cd["in_domain_tfl"]["segment_f1"], 4),
        "ood_shortcut_eer_pct": round(tfl_cd["ood_shortcut_eer"] * 100.0, 2),
        "ood_shortcut_fixed_iou": round(tfl_cd["ood_shortcut_fixed_tfl"]["frame_iou"], 4),
        "ood_shortcut_fixed_seg_f1": round(tfl_cd["ood_shortcut_fixed_tfl"]["segment_f1"], 4),
        "ood_sal_fsm_iou": round(tfl_cd["ood_sal_fsm_tfl"]["frame_iou"], 4),
        "ood_sal_fsm_seg_f1": round(tfl_cd["ood_sal_fsm_tfl"]["segment_f1"], 4),
        "ood_sal_fsm_mae_ms": round(tfl_cd["ood_sal_fsm_tfl"]["boundary_mae_ms"], 2),
        "chatter_raw_segments": int(compute_tfl_metrics(raw_thr, fsm_out)["n_pred_segments"]),
        "chatter_fsm_segments": int(compute_tfl_metrics(fsm_out, fsm_out)["n_pred_segments"]),
    }

    # E16-07: Post-hoc waveform spread-spectrum watermark (clean + classical noise/lowpass)
    ref_speech = _synth_formant_clip(16000, 16000, f0_base=132.0, formant_scale=1.0, seed=16071)
    payload_16 = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1], dtype=int)
    wm_wave, wm_meta = spread_spectrum_embed(ref_speech, payload_16, key_seed=1607, alpha=0.024)
    det_clean = spread_spectrum_detect(wm_wave, 16, key_seed=1607, true_bits=payload_16)
    rng07 = np.random.default_rng(16072)
    awgn = rng07.standard_normal(wm_wave.size)
    p_s = float(np.mean(wm_wave ** 2))
    awgn = awgn * math.sqrt(p_s / (float(np.mean(awgn ** 2)) * (10.0 ** 1.5)))
    freqs_w = np.fft.rfftfreq(wm_wave.size, d=1.0 / 16000.0)
    lp_noisy = np.fft.irfft(np.fft.rfft(wm_wave + awgn) * (freqs_w <= 6800.0), n=wm_wave.size)
    det_dsp = spread_spectrum_detect(lp_noisy, 16, key_seed=1607, true_bits=payload_16)
    out["E16-07"] = {
        "embed_snr_db": round(wm_meta["snr_db"], 2),
        "clean_ber": round(det_clean["ber"], 4),
        "clean_p_value": round(det_clean["p_value"], 8),
        "dsp_noisy_ber": round(det_dsp["ber"], 4),
        "dsp_noisy_p_value": round(det_dsp["p_value"], 8),
    }

    # E16-08: AudioMarkBench neural codec re-encoding washout of waveform watermark
    reenc_wave, codec_stats = simulate_neural_codec_reencode(
        wm_wave, n_codebooks=4, codebook_size=32, latent_dim=16, cutoff_hz=3200.0, seed=1608
    )
    det_washed = spread_spectrum_detect(reenc_wave, 16, key_seed=1607, true_bits=payload_16)
    out["E16-08"] = {
        "codec_snr_db": round(codec_stats["snr_db"], 2),
        "codec_rvq_mse": round(codec_stats["rvq_mse"], 4),
        "washed_ber": round(det_washed["ber"], 4),
        "washed_p_value": round(det_washed["p_value"], 4),
        "washed_n_errors": int(det_washed["n_errors"]),
    }

    # E16-09: Codec-latent watermark (Latent-Mark / DeltaMark) surviving unseen RVQ codec (+ 20 dB AWGN)
    lat_pure = codec_latent_watermark_embed_and_detect(
        ref_speech,
        payload_16,
        margin_delta=1.20,
        key_seed=1609,
        reencode_seed=1699,
        reencode_codebooks=4,
        reencode_codebook_size=32,
        extra_noise_snr_db=None,
    )
    lat_noisy = codec_latent_watermark_embed_and_detect(
        ref_speech,
        payload_16,
        margin_delta=1.20,
        key_seed=1609,
        reencode_seed=1699,
        reencode_codebooks=4,
        reencode_codebook_size=32,
        extra_noise_snr_db=20.0,
    )
    out["E16-09"] = {
        "embed_snr_db": round(lat_pure["embed_snr_db"], 2),
        "reencode_snr_db": round(lat_pure["reencode_snr_db"], 2),
        "clean_ber": round(lat_pure["clean_detection"]["ber"], 4),
        "reencoded_only_ber": round(lat_pure["reencoded_detection"]["ber"], 4),
        "reencoded_only_p_value": round(lat_pure["reencoded_detection"]["p_value"], 8),
        "reencoded_awgn20_ber": round(lat_noisy["reencoded_detection"]["ber"], 4),
        "reencoded_awgn20_p_value": round(lat_noisy["reencoded_detection"]["p_value"], 8),
    }

    # E16-10: Redwing graph-Laplacian spectral token watermark (arXiv:2609.33774)
    rw = redwing_graph_laplacian_watermark(
        vocab_size=32,
        n_clusters=4,
        intra_prob=0.90,
        stay_prob=0.40,
        seq_len=240,
        logit_bias=1.6,
        retok_steps=2,
        seed=1610,
    )
    out["E16-10"] = {
        "lambda_2": round(rw["lambda_2"], 5),
        "decay_theoretical": round(rw["decay_theoretical"], 5),
        "spectral_eigen_residual": float(rw["spectral_eigen_residual"]),
        "dirichlet_redwing": round(rw["dirichlet_redwing"], 4),
        "dirichlet_hash": round(rw["dirichlet_hash"], 4),
        "redwing_token_change_pct": round(rw["redwing"]["token_change_rate"] * 100.0, 2),
        "redwing_z_clean": round(rw["redwing"]["z_clean"], 3),
        "redwing_z_retok": round(rw["redwing"]["z_retok"], 3),
        "hash_z_clean": round(rw["naive_hash"]["z_clean"], 3),
        "hash_z_retok": round(rw["naive_hash"]["z_retok"], 3),
    }

    # E16-11: [Advanced] Re-encoding channel watermark capacity & PartialSpoof Platt calibration
    cap_wave = watermark_capacity_and_pvalue(16, 7, bandwidth_hz=2000.0, snr_eff_linear=10.0 ** (-1.4))
    cap_lat = watermark_capacity_and_pvalue(16, 0, bandwidth_hz=1200.0, snr_eff_linear=10.0 ** 0.6)
    out["E16-11"] = {
        "wave_post_rvq_cap_bps": round(cap_wave["capacity_bps"], 2),
        "latent_post_rvq_cap_bps": round(cap_lat["capacity_bps"], 2),
        "capacity_ratio": round(cap_lat["capacity_bps"] / max(cap_wave["capacity_bps"], 1e-9), 2),
        "ood_ece_before_platt": round(tfl_cd["ood_ece_before_platt"], 4),
        "ood_ece_after_platt": round(tfl_cd["ood_ece_after_platt"], 4),
        "platt_scale_a": round(tfl_cd["platt_params"][0], 3),
        "platt_bias_b": round(tfl_cd["platt_params"][1], 3),
    }

    # E16-12: PeakNetFP sparse spectral peak cloud fingerprinting under time-stretch + noise
    db_tracks = [
        _synth_percussive_constellation_track(
            16000,
            events=[(0.12, 340.0), (0.28, 520.0), (0.48, 760.0), (0.64, 430.0), (0.82, 910.0)],
            seed=16121,
        ),
        _synth_percussive_constellation_track(
            16000,
            events=[(0.10, 460.0), (0.30, 820.0), (0.46, 390.0), (0.68, 670.0), (0.86, 540.0)],
            seed=16122,
        ),
        _synth_percussive_constellation_track(
            16000,
            events=[(0.14, 620.0), (0.26, 370.0), (0.50, 960.0), (0.66, 510.0), (0.84, 730.0)],
            seed=16123,
        ),
        _synth_percussive_constellation_track(
            16000,
            events=[(0.11, 310.0), (0.32, 710.0), (0.52, 480.0), (0.70, 890.0), (0.85, 610.0)],
            seed=16124,
        ),
        _synth_percussive_constellation_track(
            16000,
            events=[(0.13, 550.0), (0.29, 920.0), (0.45, 640.0), (0.62, 350.0), (0.80, 790.0)],
            seed=16125,
        ),
    ]
    fp_eval = evaluate_fingerprint_retrieval(
        db_tracks, stretch_rates=[0.75, 1.00, 1.35], snr_db=12.0, seed=1612
    )
    sample_peaks = extract_spectral_peaks(db_tracks[0])
    sample_hashes = build_peak_landmark_hashes(sample_peaks)
    out["E16-12"] = {
        "n_peaks_track0": int(sample_peaks.shape[0]),
        "n_triad_hashes": len(sample_hashes["peaknet_invariant"]),
        "shazam_rate_075_top1": round(fp_eval["per_rate"][0]["shazam_top1"] * 100.0, 2),
        "peaknet_rate_075_top1": round(fp_eval["per_rate"][0]["peaknet_top1"] * 100.0, 2),
        "shazam_rate_100_top1": round(fp_eval["per_rate"][1]["shazam_top1"] * 100.0, 2),
        "peaknet_rate_100_top1": round(fp_eval["per_rate"][1]["peaknet_top1"] * 100.0, 2),
        "shazam_rate_135_top1": round(fp_eval["per_rate"][2]["shazam_top1"] * 100.0, 2),
        "peaknet_rate_135_top1": round(fp_eval["per_rate"][2]["peaknet_top1"] * 100.0, 2),
        "mean_shazam_top1": round(fp_eval["mean_shazam_top1"] * 100.0, 2),
        "mean_peaknet_top1": round(fp_eval["mean_peaknet_top1"] * 100.0, 2),
    }

    # E16-13: McAdams coefficient speaker anonymization (VoicePrivacy ignorant-attacker curve)
    short_a = _synth_formant_clip(4800, 16000, f0_base=132.0, formant_scale=1.00, seed=16130)
    id_rec = mcadams_anonymize(short_a, alpha=1.0)
    id_err = float(np.max(np.abs(id_rec - short_a)))

    enroll_a = [
        _synth_formant_clip(4800, 16000, f0_base=130.0 + 2.0 * i, formant_scale=1.00, seed=16131 + i)
        for i in range(2)
    ]
    trials_a = [
        _synth_formant_clip(4800, 16000, f0_base=129.0 + 2.5 * i, formant_scale=0.99 + 0.005 * i, seed=16140 + i)
        for i in range(3)
    ]
    impostor_scales = [0.80, 0.85, 1.15, 1.22, 1.30]
    trials_imp = [
        _synth_formant_clip(4800, 16000, f0_base=115.0 + 18.0 * i, formant_scale=sc, seed=16150 + i)
        for i, sc in enumerate(impostor_scales)
    ]
    mc_curve = evaluate_mcadams_privacy_utility_curve(
        enroll_a, trials_a, trials_imp, alphas=[1.00, 0.92, 0.82, 0.72]
    )
    out["E16-13"] = {
        "alpha1_identity_max_err": id_err,
        "alpha100_eer_pct": round(mc_curve[0]["asv_eer"] * 100.0, 2),
        "alpha100_intel": round(mc_curve[0]["intelligibility_proxy"], 4),
        "alpha092_eer_pct": round(mc_curve[1]["asv_eer"] * 100.0, 2),
        "alpha092_intel": round(mc_curve[1]["intelligibility_proxy"], 4),
        "alpha082_eer_pct": round(mc_curve[2]["asv_eer"] * 100.0, 2),
        "alpha082_same_cos": round(mc_curve[2]["same_spk_cosine"], 4),
        "alpha082_intel": round(mc_curve[2]["intelligibility_proxy"], 4),
        "alpha072_eer_pct": round(mc_curve[3]["asv_eer"] * 100.0, 2),
        "alpha072_intel": round(mc_curve[3]["intelligibility_proxy"], 4),
    }

    # E16-14: 2026-12-07 Global audio AI regulatory compliance matrix audit
    case_eu_ser = audit_global_audio_compliance(
        {"regions": ["EU"], "emotion_recognition": True, "context": "workplace"}
    )
    case_eu_legacy = audit_global_audio_compliance(
        {
            "regions": ["EU"],
            "generates_synthetic_audio": True,
            "has_c2pa_metadata": True,
            "has_robust_watermark": False,
            "is_conversational_agent": True,
            "discloses_ai_at_onset": True,
        }
    )
    case_cn_podcast = audit_global_audio_compliance(
        {
            "regions": ["CN"],
            "generates_synthetic_audio": True,
            "has_explicit_notice": True,
            "has_gb45438_implicit_metadata": False,
        }
    )
    case_us_outbound = audit_global_audio_compliance(
        {
            "regions": ["US"],
            "outbound_ai_calls": True,
            "prior_express_consent": False,
            "stores_voiceprint_biometrics": True,
            "bipa_written_release": False,
            "clones_third_party_voice": True,
            "voice_rights_license": False,
        }
    )
    case_compliant = audit_global_audio_compliance(
        {
            "regions": ["EU", "CN", "US"],
            "generates_synthetic_audio": True,
            "has_c2pa_metadata": True,
            "has_robust_watermark": True,
            "is_conversational_agent": True,
            "discloses_ai_at_onset": True,
            "has_explicit_notice": True,
            "has_gb45438_implicit_metadata": True,
            "outbound_ai_calls": True,
            "prior_express_consent": True,
        }
    )
    out["E16-14"] = {
        "eu_workplace_ser_verdict": case_eu_ser["verdict"],
        "eu_legacy_art50_verdict": case_eu_legacy["verdict"],
        "cn_gb45438_verdict": case_cn_podcast["verdict"],
        "us_outbound_violations": int(case_us_outbound["n_violations"]),
        "no_fakes_act_status": case_us_outbound["no_fakes_act_status"],
        "global_compliant_verdict": case_compliant["verdict"],
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed_s = time.perf_counter() - t0
    print(f"=== Chapter 16 Zero-GPU Experiments (E16-01..E16-14) [{elapsed_s:.3f} s] ===")
    for eid, metrics in results.items():
        summary = ", ".join(f"{k}={v}" for k, v in metrics.items())
        print(f"  {eid}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
