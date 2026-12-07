"""Chapter 18 runnable zero-GPU experiments E18-01 through E18-14 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments
"""
from __future__ import annotations

import math
import time

import numpy as np

from codes.chapters.ch18.core.tonal_clinical_bio_toy import (
    analytical_vad_cutoff_prob,
    articulatory_inverse_mapping,
    articulatory_rate_comparison,
    bearing_bpfo_hz,
    clinical_confounding_shortcut_sim,
    code_switching_fertility_and_lid_drift,
    dcase_domain_shift_anomaly_eval,
    ecog_streaming_latency_budget,
    envelope_spectrum_bpfo_probe,
    hz_to_semitones,
    mandarin_four_tone_f0_contours,
    mel_local_bandwidth_hz,
    nyquist_foldover_hz,
    perch_prototype_transfer_sim,
    respiratory_acoustic_features,
    simulate_tonal_quantization_collapse,
    stuttering_vad_cutoff_simulator,
    synthesize_bearing_signal,
    vowel_space_area_and_fcr,
    whisper_chunk_truncation_audit,
)
from codes.chapters.ch18.examples.generate_ch18_audio import (
    N_SAMPLES,
    SAMPLE_RATE,
    synthesize_respiratory_cough_and_wheeze,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E18-01..E18-14 deterministically on CPU and return verified summaries."""
    out: dict[str, dict] = {}

    # E18-01: Mandarin 4-tone f_0 contours & speaker-transposition semitone invariance
    c_male = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=130.0)
    c_female = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=230.0)
    max_invariance_err = max(
        float(np.max(np.abs(hz_to_semitones(c_male[t]["f0_hz"], 130.0) - hz_to_semitones(c_female[t]["f0_hz"], 230.0))))
        for t in ("T1_55", "T2_35", "T3_214", "T4_51")
    )
    out["E18-01"] = {
        "t1_mean_st": round(float(c_male["T1_55"]["mean_st"]), 4),
        "t2_slope_st": round(float(c_male["T2_35"]["slope_st"]), 4),
        "t3_curv_st": round(float(c_male["T3_214"]["curv_st"]), 4),
        "t4_slope_st": round(float(c_male["T4_51"]["slope_st"]), 4),
        "male_t1_hz": round(float(c_male["T1_55"]["f0_hz"][0]), 2),
        "female_t1_hz": round(float(c_female["T1_55"]["f0_hz"][0]), 2),
        "speaker_transposition_err_st": max_invariance_err,
    }

    # E18-02: Low-bitrate semantic quantization tone collapse vs ToneUnit FSQ & residual pitch VQ
    tonal_res = simulate_tonal_quantization_collapse(
        n_per_tone=30,
        f_ref_hz=160.0,
        n_semantic_clusters=4,
        pitch_weight_semantic=0.05,
        fsq_levels=(5, 5, 5),
        n_residual_codes=16,
        seed=1802,
    )
    out["E18-02"] = {
        "semantic_f0_rmse_st": round(float(tonal_res["semantic_f0_rmse_st"]), 4),
        "semantic_tone_acc": round(float(tonal_res["semantic_tone_acc"]), 4),
        "semantic_f0_var_retained": round(float(tonal_res["semantic_f0_var_retained"]), 4),
        "toneunit_fsq_f0_rmse_st": round(float(tonal_res["toneunit_fsq_f0_rmse_st"]), 4),
        "toneunit_fsq_tone_acc": round(float(tonal_res["toneunit_fsq_tone_acc"]), 4),
        "residual_vq_f0_rmse_st": round(float(tonal_res["residual_vq_f0_rmse_st"]), 4),
        "residual_vq_tone_acc": round(float(tonal_res["residual_vq_tone_acc"]), 4),
    }

    # E18-03: Code-switching BPE token fertility, CMI & monolingual LID prior drift vs LAL
    cs_res = code_switching_fertility_and_lid_drift()
    out["E18-03"] = {
        "fertility_yoruba_vs_en": round(float(cs_res["fertility_ratio_yoruba_vs_en"]), 3),
        "audio_to_text_en": cs_res["audio_to_text_token_ratio_12p5hz"]["english_mono"],
        "audio_to_text_zh_en": cs_res["audio_to_text_token_ratio_12p5hz"]["zh_en_codeswitch"],
        "audio_to_text_yoruba": cs_res["audio_to_text_token_ratio_12p5hz"]["low_resource_yoruba"],
        "cmi_zh_en_percent": round(float(cs_res["cmi_zh_en_percent"]), 2),
        "mono_lid_margin": round(float(cs_res["mono_lid_margin_en_minus_zh"]), 4),
        "mono_lid_correct": bool(cs_res["mono_lid_correct"]),
        "lal_margin": round(float(cs_res["lal_margin_en_minus_zh"]), 4),
        "lal_correct": bool(cs_res["lal_correct"]),
    }

    # E18-04: Stuttering silent-block VAD premature cutoff vs adaptive patient-hangover rescue
    rng4 = np.random.default_rng(1804)
    n_stut = 200
    # Log-normal silent block durations (median exp(6.75) = 854 ms, heavy tail up to ~2.5 s)
    blocks_ms = rng4.lognormal(mean=6.75, sigma=0.45, size=n_stut)
    p_cont = rng4.uniform(0.68, 0.96, size=n_stut)  # mid-clause syntactic incompleteness
    s_disf = rng4.uniform(0.55, 0.95, size=n_stut)  # SED tension/prolongation confidence
    vad_res = stuttering_vad_cutoff_simulator(
        blocks_ms,
        p_cont,
        s_disf,
        default_hangover_ms=600.0,
        adaptive_base_ms=600.0,
        adaptive_max_extra_ms=1400.0,
    )
    theory_p_cut_600 = analytical_vad_cutoff_prob(600.0, mu_log=6.75, sigma_log=0.45)
    theory_p_cut_1800 = analytical_vad_cutoff_prob(1800.0, mu_log=6.75, sigma_log=0.45)
    out["E18-04"] = {
        "theory_cutoff_prob_600ms": round(theory_p_cut_600, 4),
        "theory_cutoff_prob_1800ms": round(theory_p_cut_1800, 4),
        "default_600ms_cutoff_rate": round(float(vad_res["default_cutoff_rate"]), 4),
        "adaptive_cutoff_rate": round(float(vad_res["adaptive_cutoff_rate"]), 4),
        "rescued_fraction": round(float(vad_res["rescued_fraction_of_cutoffs"]), 4),
        "fluent_turn_end_hangover_ms": round(float(vad_res["fluent_turn_end_hangover_ms"]), 1),
    }

    # E18-05: Dysarthric Vowel Space Area (VSA) collapse, FCR elevation & Whisper 30 s truncation
    # Canonical adult healthy corner vowels (/a/, /i/, /u/) vs moderate-severe centralized dysarthria
    healthy_v = vowel_space_area_and_fcr(730.0, 1090.0, 270.0, 2290.0, 300.0, 870.0)
    dys_v = vowel_space_area_and_fcr(580.0, 1260.0, 380.0, 1790.0, 400.0, 1140.0)
    vsa_retention = dys_v["vsa_hz2"] / healthy_v["vsa_hz2"]
    w_healthy = whisper_chunk_truncation_audit(n_words=35, speaking_rate_wpm=140.0, chunk_sec=30.0)
    w_dys = whisper_chunk_truncation_audit(n_words=35, speaking_rate_wpm=48.0, chunk_sec=30.0)
    out["E18-05"] = {
        "healthy_vsa_hz2": round(healthy_v["vsa_hz2"], 1),
        "dysarthric_vsa_hz2": round(dys_v["vsa_hz2"], 1),
        "vsa_collapse_percent": round(100.0 * (1.0 - vsa_retention), 2),
        "healthy_fcr": round(healthy_v["fcr"], 4),
        "dysarthric_fcr": round(dys_v["fcr"], 4),
        "healthy_35w_sec": round(float(w_healthy["utterance_sec"]), 2),
        "dysarthric_35w_sec": round(float(w_dys["utterance_sec"]), 2),
        "dysarthric_truncated_frac": round(float(w_dys["truncated_fraction"]), 4),
    }

    # E18-06: Coppock (2024) clinical respiratory shortcut-learning confounding simulation
    conf_res = clinical_confounding_shortcut_sim(
        n_train=400,
        n_test=400,
        bio_effect=0.55,
        confound_prob=0.90,
        device_shift=3.2,
        seed=1806,
    )
    out["E18-06"] = {
        "naive_spurious_auc_random": round(conf_res["naive_spurious_auc_random_split"], 4),
        "naive_auc_balanced_deconf": round(conf_res["naive_auc_balanced_deconfounded"], 4),
        "naive_auc_device_inverted": round(conf_res["naive_auc_device_inverted_site"], 4),
        "naive_device_leakage_auc": round(conf_res["naive_device_leakage_auc"], 4),
        "deconf_proj_auc_balanced": round(conf_res["deconfounded_auc_balanced"], 4),
        "deconf_proj_auc_inverted": round(conf_res["deconfounded_auc_device_inverted"], 4),
    }

    # E18-07: Synthetic respiratory dry cough vs expiratory wheeze acoustic feature separability
    cough_wav, wheeze_wav = synthesize_respiratory_cough_and_wheeze(N_SAMPLES, SAMPLE_RATE)
    fc = respiratory_acoustic_features(cough_wav, SAMPLE_RATE)
    fw = respiratory_acoustic_features(wheeze_wav, SAMPLE_RATE)
    out["E18-07"] = {
        "cough_excess_kurtosis": round(fc["excess_kurtosis"], 3),
        "wheeze_excess_kurtosis": round(fw["excess_kurtosis"], 3),
        "cough_crest_factor": round(fc["crest_factor"], 3),
        "wheeze_crest_factor": round(fw["crest_factor"], 3),
        "cough_spectral_flatness": round(fc["spectral_flatness"], 4),
        "wheeze_spectral_flatness": round(fw["spectral_flatness"], 4),
        "cough_tonal_peak_db": round(fc["tonal_peak_to_median_db"], 3),
        "wheeze_tonal_peak_db": round(fw["tonal_peak_to_median_db"], 3),
    }

    # E18-08: 80 ms causal streaming ECoG brain-to-voice latency vs utterance batching & hearing aid
    ecog = ecog_streaming_latency_budget(
        increment_ms=80.0,
        encoder_ms=28.0,
        transducer_ms=22.0,
        vocoder_ms=45.0,
        playback_buf_ms=35.0,
        utterance_dur_ms=3500.0,
        hearing_aid_wall_ms=5.0,
    )
    out["E18-08"] = {
        "streaming_onset_ms": round(float(ecog["streaming_onset_ms"]), 1),
        "utterance_batch_ms": round(float(ecog["utterance_batch_ms"]), 1),
        "latency_reduction_x": round(float(ecog["latency_reduction_ratio"]), 2),
        "sub_1s_streaming": bool(ecog["sub_1s_streaming"]),
        "vs_hearing_aid_5ms_ratio": round(float(ecog["exceeds_hearing_aid_wall_ratio"]), 1),
    }

    # E18-09: SPARC ill-conditioned Acoustic-to-Articulatory Inversion (AAI) with kinematic smoothing
    rng9 = np.random.default_rng(1809)
    t_aai = 50  # 1.0 s at 50 Hz
    tt_aai = np.linspace(0.0, 1.0, t_aai, dtype=np.float64)
    # 4 smooth articulatory tracks (band-limited 2-6 Hz, realistic tongue/lip kinematics)
    u_true = np.stack(
        [
            np.sin(2.0 * math.pi * 2.0 * tt_aai),
            np.cos(2.0 * math.pi * 3.0 * tt_aai + 0.4),
            0.8 * np.sin(2.0 * math.pi * 4.5 * tt_aai - 0.3),
            0.7 * np.cos(2.0 * math.pi * 2.5 * tt_aai + 1.1),
        ],
        axis=1,
    )
    # Ill-conditioned acoustic forward matrix A (6 acoustic dims x 4 articulators, cond ~ 25)
    u_svd, _, vt_svd = np.linalg.svd(rng9.standard_normal((6, 4)), full_matrices=False)
    s_vals = np.array([1.5, 0.9, 0.35, 0.06], dtype=np.float64)
    a_fwd = u_svd @ np.diag(s_vals) @ vt_svd
    y_noisy = u_true @ a_fwd.T + rng9.normal(0.0, 0.08, size=(t_aai, 6))

    inv_unreg = articulatory_inverse_mapping(y_noisy, a_fwd, lambda_kin=0.0)
    inv_smooth = articulatory_inverse_mapping(y_noisy, a_fwd, lambda_kin=0.35)
    rmse_unreg = float(np.sqrt(np.mean((inv_unreg["u_hat"] - u_true) ** 2)))
    rmse_smooth = float(np.sqrt(np.mean((inv_smooth["u_hat"] - u_true) ** 2)))
    out["E18-09"] = {
        "forward_cond_number": round(float(s_vals[0] / s_vals[-1]), 2),
        "unreg_aai_rmse": round(rmse_unreg, 4),
        "smooth_aai_rmse": round(rmse_smooth, 4),
        "rmse_reduction_x": round(rmse_unreg / rmse_smooth, 2),
        "kkt_grad_norm": float(inv_smooth["kkt_grad_norm"]),
    }

    # E18-10: SPARC (50 Hz) vs Sylber 2.0 (4.5 Hz) token count & bitrate ladder over 60 s speech
    rates = articulatory_rate_comparison(duration_s=60.0)
    out["E18-10"] = {
        "ssl_50hz_frames_60s": int(rates["ssl_hubert_50hz"]["tokens_or_frames"]),
        "sparc_50hz_frames_60s": int(rates["sparc_50hz_14ch"]["tokens_or_frames"]),
        "mimi_12p5hz_frames_60s": int(rates["mimi_12p5hz_8cb"]["tokens_or_frames"]),
        "sylber2_4p5hz_units_60s": int(rates["sylber2_4p5hz_syllabic"]["tokens_or_frames"]),
        "compression_vs_50hz_x": round(
            rates["ssl_hubert_50hz"]["tokens_or_frames"] / rates["sylber2_4p5hz_syllabic"]["tokens_or_frames"], 2
        ),
        "sylber2_est_bps": round(rates["sylber2_4p5hz_syllabic"]["bps"], 1),
    }

    # E18-11: High-frequency birdsong/ultrasonic Nyquist aliasing & 80-bin Mel bandwidth coarsening
    bw_300 = float(mel_local_bandwidth_hz(300.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_6000 = float(mel_local_bandwidth_hz(6000.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_7500 = float(mel_local_bandwidth_hz(7500.0, n_mels=80, f_min=0.0, f_max=8000.0))
    # Perch-style higher resolution 128-bin / 32 kHz front-end local width at 6 kHz vs speech 80-bin
    bw_perch_256 = float(mel_local_bandwidth_hz(6000.0, n_mels=256, f_min=0.0, f_max=16000.0))
    out["E18-11"] = {
        "mel80_bw_300hz": round(bw_300, 2),
        "mel80_bw_6000hz": round(bw_6000, 2),
        "mel80_bw_7500hz": round(bw_7500, 2),
        "coarsening_ratio_6k_vs_300": round(bw_6000 / bw_300, 3),
        "fine256_bw_6000hz": round(bw_perch_256, 2),
        "bird_6p2khz_at_8khz_alias_hz": round(nyquist_foldover_hz(6200.0, 8000.0), 1),
        "bat_45khz_at_16khz_alias_hz": round(nyquist_foldover_hz(45000.0, 16000.0), 1),
    }

    # E18-12: Perch 2.0 "Bittern Lesson" fine-grained prototype transfer to unseen marine taxa
    perch = perch_prototype_transfer_sim(
        n_seen_species=48,
        n_unseen_taxa=6,
        embed_dim=16,
        coarse_rank=2,
        shots_per_class=5,
        n_query_per_class=25,
        seed=1812,
    )
    out["E18-12"] = {
        "fine_effective_rank": round(float(perch["fine_grained_effective_rank"]), 2),
        "coarse_effective_rank": round(float(perch["coarse_effective_rank"]), 2),
        "fine_unseen_marine_acc": round(float(perch["fine_grained_unseen_acc"]), 4),
        "coarse_unseen_marine_acc": round(float(perch["coarse_unseen_acc"]), 4),
        "transfer_gain_pp": round(float(perch["transfer_gain_pp"]), 2),
    }

    # E18-13: Industrial rolling bearing BPFO kinematics & Hilbert envelope-spectrum fault detection
    bpfo = bearing_bpfo_hz(n_balls=9, shaft_hz=30.0, ball_diam_mm=8.2, pitch_diam_mm=40.0, contact_angle_deg=0.0)
    sig_h = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.0, seed=1813)
    sig_f = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.72, seed=1813)
    pr_h = envelope_spectrum_bpfo_probe(sig_h, SAMPLE_RATE, bpfo)
    pr_f = envelope_spectrum_bpfo_probe(sig_f, SAMPLE_RATE, bpfo)
    out["E18-13"] = {
        "analytic_bpfo_hz": round(bpfo, 3),
        "detected_fault_bpfo_hz": round(pr_f["detected_bpfo_hz"], 3),
        "healthy_bpfo_1x_snr_db": round(pr_h["bpfo_1x_snr_db"], 2),
        "fault_bpfo_1x_snr_db": round(pr_f["bpfo_1x_snr_db"], 2),
        "fault_bpfo_2x_snr_db": round(pr_f["bpfo_2x_snr_db"], 2),
        "healthy_kurtosis": round(pr_h["waveform_excess_kurtosis"], 3),
        "fault_kurtosis": round(pr_f["waveform_excess_kurtosis"], 3),
    }

    # E18-14: DCASE Task 2 Mahalanobis & PCA-AE under domain shift + DCASE 2026 dual-mic noise awareness
    dc = dcase_domain_shift_anomaly_eval(seed=1814)
    out["E18-14"] = {
        "src_mahal_auc": round(dc["src_mahal_auc"], 4),
        "src_mahal_pauc01": round(dc["src_mahal_pauc01"], 4),
        "mixed_unadapt_mahal_pauc01": round(dc["mixed_unadapt_mahal_pauc01"], 4),
        "mixed_adapt_mahal_pauc01": round(dc["mixed_adapt_mahal_pauc01"], 4),
        "mixed_unadapt_ae_auc": round(dc["mixed_unadapt_ae_auc"], 4),
        "mixed_adapt_ae_auc": round(dc["mixed_adapt_ae_auc"], 4),
        "analytic_shift_inflation": round(dc["analytic_mahal_shift_inflation"], 2),
        "empirical_shift_inflation": round(dc["empirical_mahal_shift_inflation"], 2),
        "dcase26_single_mic_pauc01": round(dc["dcase26_single_mic_noisy_pauc01"], 4),
        "dcase26_dual_mic_pauc01": round(dc["dcase26_dual_mic_clean_pauc01"], 4),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"=== Chapter 18 Zero-GPU Experiments (E18-01 .. E18-14) | elapsed={elapsed:.3f}s ===")
    for key, val in results.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
