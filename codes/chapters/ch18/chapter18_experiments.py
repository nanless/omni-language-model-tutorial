"""Chapter 18 runnable zero-GPU experiments E18-01 through E18-14 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --list
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --exercise E18-01 --trace
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --tier 3 --lang en
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step
from codes.chapters.ch18.core.clinical_stutter_respiratory import (
    analytical_vad_cutoff_prob,
    clinical_confounding_shortcut_sim,
    respiratory_acoustic_features,
    stuttering_vad_cutoff_simulator,
    vowel_space_area_and_fcr,
    whisper_chunk_truncation_audit,
)
from codes.chapters.ch18.core.neuro_bio_industrial import (
    articulatory_inverse_mapping,
    articulatory_rate_comparison,
    bearing_bpfo_hz,
    dcase_domain_shift_anomaly_eval,
    ecog_streaming_latency_budget,
    envelope_spectrum_bpfo_probe,
    mel_local_bandwidth_hz,
    nyquist_foldover_hz,
    perch_prototype_transfer_sim,
    synthesize_bearing_signal,
)
from codes.chapters.ch18.core.tonal_codeswitch import (
    code_switching_fertility_and_lid_drift,
    hz_to_semitones,
    mandarin_four_tone_f0_contours,
    simulate_tonal_quantization_collapse,
)
from codes.chapters.ch18.examples.generate_ch18_audio import (
    N_SAMPLES,
    SAMPLE_RATE,
    synthesize_respiratory_cough_and_wheeze,
)


# ---------------------------------------------------------------------------
# Individual exercise runners (E18-01 .. E18-14)
# ---------------------------------------------------------------------------

def _run_e18_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    c_male = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=130.0)
    c_female = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=230.0)
    max_invariance_err = max(
        float(np.max(np.abs(hz_to_semitones(c_male[t]["f0_hz"], 130.0) - hz_to_semitones(c_female[t]["f0_hz"], 230.0))))
        for t in ("T1_55", "T2_35", "T3_214", "T4_51")
    )
    if trace:
        print(format_trace_step(1, "4-tone descriptors (st)", f"T1_mean={c_male['T1_55']['mean_st']:.2f}, T2_slope={c_male['T2_35']['slope_st']:+.2f}, T3_curv={c_male['T3_214']['curv_st']:+.2f}, T4_slope={c_male['T4_51']['slope_st']:+.2f}"))
        print(format_trace_step(2, "Speaker transposition (130 vs 230 Hz)", f"male T1={c_male['T1_55']['f0_hz'][0]:.1f} Hz vs female={c_female['T1_55']['f0_hz'][0]:.1f} Hz -> max semitone err={max_invariance_err:.2e}"))
    return {
        "t1_mean_st": round(float(c_male["T1_55"]["mean_st"]), 4),
        "t2_slope_st": round(float(c_male["T2_35"]["slope_st"]), 4),
        "t3_curv_st": round(float(c_male["T3_214"]["curv_st"]), 4),
        "t4_slope_st": round(float(c_male["T4_51"]["slope_st"]), 4),
        "male_t1_hz": round(float(c_male["T1_55"]["f0_hz"][0]), 2),
        "female_t1_hz": round(float(c_female["T1_55"]["f0_hz"][0]), 2),
        "speaker_transposition_err_st": max_invariance_err,
    }


def _run_e18_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    tonal_res = simulate_tonal_quantization_collapse(
        n_per_tone=30, f_ref_hz=160.0, n_semantic_clusters=4,
        pitch_weight_semantic=0.05, fsq_levels=(5, 5, 5), n_residual_codes=16, seed=1802,
    )
    if trace:
        print(format_trace_step(1, "Coarse semantic K-means collapse", f"tone_acc={tonal_res['semantic_tone_acc']*100:.1f}%, RMSE={tonal_res['semantic_f0_rmse_st']:.2f} st, var_retained={tonal_res['semantic_f0_var_retained']*100:.2f}%"))
        print(format_trace_step(2, "ToneUnit FSQ & Residual Pitch VQ", f"FSQ acc={tonal_res['toneunit_fsq_tone_acc']*100:.1f}% (RMSE {tonal_res['toneunit_fsq_f0_rmse_st']:.2f} st) | RVQ acc={tonal_res['residual_vq_tone_acc']*100:.1f}% (RMSE {tonal_res['residual_vq_f0_rmse_st']:.2f} st)"))
    return {
        "semantic_f0_rmse_st": round(float(tonal_res["semantic_f0_rmse_st"]), 4),
        "semantic_tone_acc": round(float(tonal_res["semantic_tone_acc"]), 4),
        "semantic_f0_var_retained": round(float(tonal_res["semantic_f0_var_retained"]), 4),
        "toneunit_fsq_f0_rmse_st": round(float(tonal_res["toneunit_fsq_f0_rmse_st"]), 4),
        "toneunit_fsq_tone_acc": round(float(tonal_res["toneunit_fsq_tone_acc"]), 4),
        "residual_vq_f0_rmse_st": round(float(tonal_res["residual_vq_f0_rmse_st"]), 4),
        "residual_vq_tone_acc": round(float(tonal_res["residual_vq_tone_acc"]), 4),
    }


def _run_e18_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    cs_res = code_switching_fertility_and_lid_drift()
    if trace:
        print(format_trace_step(1, "BPE fertility & CMI", f"Yoruba/EN={cs_res['fertility_ratio_yoruba_vs_en']:.2f}x, ZH-EN CMI={cs_res['cmi_zh_en_percent']:.1f}%"))
        print(format_trace_step(2, "Monolingual LID vs LAL", f"mono margin={cs_res['mono_lid_margin_en_minus_zh']:+.2f} (ok={cs_res['mono_lid_correct']}) -> LAL margin={cs_res['lal_margin_en_minus_zh']:+.2f} (ok={cs_res['lal_correct']})"))
    return {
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


def _run_e18_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng4 = np.random.default_rng(1804)
    n_stut = 200
    blocks_ms = rng4.lognormal(mean=6.75, sigma=0.45, size=n_stut)
    p_cont = rng4.uniform(0.68, 0.96, size=n_stut)
    s_disf = rng4.uniform(0.55, 0.95, size=n_stut)
    vad_res = stuttering_vad_cutoff_simulator(
        blocks_ms, p_cont, s_disf, default_hangover_ms=600.0, adaptive_base_ms=600.0, adaptive_max_extra_ms=1400.0
    )
    theory_p_cut_600 = analytical_vad_cutoff_prob(600.0, mu_log=6.75, sigma_log=0.45)
    theory_p_cut_1800 = analytical_vad_cutoff_prob(1800.0, mu_log=6.75, sigma_log=0.45)
    if trace:
        print(format_trace_step(1, "Analytic log-normal tail P(T>hang)", f"600 ms={theory_p_cut_600*100:.1f}% -> 1800 ms={theory_p_cut_1800*100:.1f}%"))
        print(format_trace_step(2, "Adaptive patient-hangover rescue", f"cutoff {vad_res['default_cutoff_rate']*100:.1f}% -> {vad_res['adaptive_cutoff_rate']*100:.1f}% (rescued {vad_res['rescued_fraction_of_cutoffs']*100:.1f}%, fluent end={vad_res['fluent_turn_end_hangover_ms']:.0f} ms)"))
    return {
        "theory_cutoff_prob_600ms": round(theory_p_cut_600, 4),
        "theory_cutoff_prob_1800ms": round(theory_p_cut_1800, 4),
        "default_600ms_cutoff_rate": round(float(vad_res["default_cutoff_rate"]), 4),
        "adaptive_cutoff_rate": round(float(vad_res["adaptive_cutoff_rate"]), 4),
        "rescued_fraction": round(float(vad_res["rescued_fraction_of_cutoffs"]), 4),
        "fluent_turn_end_hangover_ms": round(float(vad_res["fluent_turn_end_hangover_ms"]), 1),
    }


def _run_e18_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    healthy_v = vowel_space_area_and_fcr(730.0, 1090.0, 270.0, 2290.0, 300.0, 870.0)
    dys_v = vowel_space_area_and_fcr(580.0, 1260.0, 380.0, 1790.0, 400.0, 1140.0)
    vsa_retention = dys_v["vsa_hz2"] / healthy_v["vsa_hz2"]
    w_healthy = whisper_chunk_truncation_audit(n_words=35, speaking_rate_wpm=140.0, chunk_sec=30.0)
    w_dys = whisper_chunk_truncation_audit(n_words=35, speaking_rate_wpm=48.0, chunk_sec=30.0)
    if trace:
        print(format_trace_step(1, "VSA collapse & FCR elevation", f"VSA {healthy_v['vsa_hz2']:.0f} -> {dys_v['vsa_hz2']:.0f} Hz^2 (-{100*(1-vsa_retention):.1f}%), FCR {healthy_v['fcr']:.3f} -> {dys_v['fcr']:.3f}"))
        print(format_trace_step(2, "Whisper 30 s window (35 words)", f"healthy {w_healthy['utterance_sec']:.1f} s vs dysarthric {w_dys['utterance_sec']:.1f} s (truncated {w_dys['truncated_fraction']*100:.1f}%)"))
    return {
        "healthy_vsa_hz2": round(healthy_v["vsa_hz2"], 1),
        "dysarthric_vsa_hz2": round(dys_v["vsa_hz2"], 1),
        "vsa_collapse_percent": round(100.0 * (1.0 - vsa_retention), 2),
        "healthy_fcr": round(healthy_v["fcr"], 4),
        "dysarthric_fcr": round(dys_v["fcr"], 4),
        "healthy_35w_sec": round(float(w_healthy["utterance_sec"]), 2),
        "dysarthric_35w_sec": round(float(w_dys["utterance_sec"]), 2),
        "dysarthric_truncated_frac": round(float(w_dys["truncated_fraction"]), 4),
    }


def _run_e18_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    conf_res = clinical_confounding_shortcut_sim(
        n_train=400, n_test=400, bio_effect=0.55, confound_prob=0.90, device_shift=3.2, seed=1806
    )
    if trace:
        print(format_trace_step(1, "Naive classifier under device confounding", f"random={conf_res['naive_spurious_auc_random_split']:.4f}, balanced={conf_res['naive_auc_balanced_deconfounded']:.4f}, inverted={conf_res['naive_auc_device_inverted_site']:.4f} (device leak={conf_res['naive_device_leakage_auc']:.4f})"))
        print(format_trace_step(2, "Orthogonal de-confounded projection", f"balanced={conf_res['deconfounded_auc_balanced']:.4f}, inverted={conf_res['deconfounded_auc_device_inverted']:.4f}"))
    return {
        "naive_spurious_auc_random": round(conf_res["naive_spurious_auc_random_split"], 4),
        "naive_auc_balanced_deconf": round(conf_res["naive_auc_balanced_deconfounded"], 4),
        "naive_auc_device_inverted": round(conf_res["naive_auc_device_inverted_site"], 4),
        "naive_device_leakage_auc": round(conf_res["naive_device_leakage_auc"], 4),
        "deconf_proj_auc_balanced": round(conf_res["deconfounded_auc_balanced"], 4),
        "deconf_proj_auc_inverted": round(conf_res["deconfounded_auc_device_inverted"], 4),
    }


def _run_e18_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    cough_wav, wheeze_wav = synthesize_respiratory_cough_and_wheeze(N_SAMPLES, SAMPLE_RATE)
    fc = respiratory_acoustic_features(cough_wav, SAMPLE_RATE)
    fw = respiratory_acoustic_features(wheeze_wav, SAMPLE_RATE)
    if trace:
        print(format_trace_step(1, "Dry cough impulsive broadband", f"kurtosis={fc['excess_kurtosis']:.2f}, flatness={fc['spectral_flatness']:.4f}, tonal_peak={fc['tonal_peak_to_median_db']:.2f} dB"))
        print(format_trace_step(2, "Expiratory wheeze narrowband", f"kurtosis={fw['excess_kurtosis']:.2f}, flatness={fw['spectral_flatness']:.4f}, tonal_peak={fw['tonal_peak_to_median_db']:.2f} dB"))
    return {
        "cough_excess_kurtosis": round(fc["excess_kurtosis"], 3),
        "wheeze_excess_kurtosis": round(fw["excess_kurtosis"], 3),
        "cough_crest_factor": round(fc["crest_factor"], 3),
        "wheeze_crest_factor": round(fw["crest_factor"], 3),
        "cough_spectral_flatness": round(fc["spectral_flatness"], 4),
        "wheeze_spectral_flatness": round(fw["spectral_flatness"], 4),
        "cough_tonal_peak_db": round(fc["tonal_peak_to_median_db"], 3),
        "wheeze_tonal_peak_db": round(fw["tonal_peak_to_median_db"], 3),
    }


def _run_e18_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    ecog = ecog_streaming_latency_budget(
        increment_ms=80.0, encoder_ms=28.0, transducer_ms=22.0,
        vocoder_ms=45.0, playback_buf_ms=35.0, utterance_dur_ms=3500.0, hearing_aid_wall_ms=5.0,
    )
    if trace:
        print(format_trace_step(1, "80 ms causal streaming vs 3.5 s batch", f"{ecog['streaming_onset_ms']:.1f} ms vs {ecog['utterance_batch_ms']:.1f} ms ({ecog['latency_reduction_ratio']:.2f}x faster, {ecog['exceeds_hearing_aid_wall_ratio']:.1f}x hearing-aid 5 ms wall)"))
    return {
        "streaming_onset_ms": round(float(ecog["streaming_onset_ms"]), 1),
        "utterance_batch_ms": round(float(ecog["utterance_batch_ms"]), 1),
        "latency_reduction_x": round(float(ecog["latency_reduction_ratio"]), 2),
        "sub_1s_streaming": bool(ecog["sub_1s_streaming"]),
        "vs_hearing_aid_5ms_ratio": round(float(ecog["exceeds_hearing_aid_wall_ratio"]), 1),
    }


def _run_e18_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng9 = np.random.default_rng(1809)
    t_aai = 50
    tt_aai = np.linspace(0.0, 1.0, t_aai, dtype=np.float64)
    u_true = np.stack([
        np.sin(2.0 * math.pi * 2.0 * tt_aai),
        np.cos(2.0 * math.pi * 3.0 * tt_aai + 0.4),
        0.8 * np.sin(2.0 * math.pi * 4.5 * tt_aai - 0.3),
        0.7 * np.cos(2.0 * math.pi * 2.5 * tt_aai + 1.1),
    ], axis=1)
    u_svd, _, vt_svd = np.linalg.svd(rng9.standard_normal((6, 4)), full_matrices=False)
    s_vals = np.array([1.5, 0.9, 0.35, 0.06], dtype=np.float64)
    a_fwd = u_svd @ np.diag(s_vals) @ vt_svd
    y_noisy = u_true @ a_fwd.T + rng9.normal(0.0, 0.08, size=(t_aai, 6))

    inv_unreg = articulatory_inverse_mapping(y_noisy, a_fwd, lambda_kin=0.0)
    inv_smooth = articulatory_inverse_mapping(y_noisy, a_fwd, lambda_kin=0.35)
    rmse_unreg = float(np.sqrt(np.mean((inv_unreg["u_hat"] - u_true) ** 2)))
    rmse_smooth = float(np.sqrt(np.mean((inv_smooth["u_hat"] - u_true) ** 2)))
    if trace:
        print(format_trace_step(1, "Ill-conditioned A (cond=25) AAI", f"unreg RMSE={rmse_unreg:.4f} -> smooth RMSE={rmse_smooth:.4f} ({rmse_unreg/rmse_smooth:.2f}x drop), KKT grad={inv_smooth['kkt_grad_norm']:.2e}"))
    return {
        "forward_cond_number": round(float(s_vals[0] / s_vals[-1]), 2),
        "unreg_aai_rmse": round(rmse_unreg, 4),
        "smooth_aai_rmse": round(rmse_smooth, 4),
        "rmse_reduction_x": round(rmse_unreg / rmse_smooth, 2),
        "kkt_grad_norm": float(inv_smooth["kkt_grad_norm"]),
    }


def _run_e18_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rates = articulatory_rate_comparison(duration_s=60.0)
    comp_x = rates["ssl_hubert_50hz"]["tokens_or_frames"] / rates["sylber2_4p5hz_syllabic"]["tokens_or_frames"]
    if trace:
        print(format_trace_step(1, "60 s sequence count ladder", f"50 Hz SSL={int(rates['ssl_hubert_50hz']['tokens_or_frames'])} -> Mimi 12.5 Hz={int(rates['mimi_12p5hz_8cb']['tokens_or_frames'])} -> Sylber 2.0 4.5 Hz={int(rates['sylber2_4p5hz_syllabic']['tokens_or_frames'])} ({comp_x:.2f}x)"))
    return {
        "ssl_50hz_frames_60s": int(rates["ssl_hubert_50hz"]["tokens_or_frames"]),
        "sparc_50hz_frames_60s": int(rates["sparc_50hz_14ch"]["tokens_or_frames"]),
        "mimi_12p5hz_frames_60s": int(rates["mimi_12p5hz_8cb"]["tokens_or_frames"]),
        "sylber2_4p5hz_units_60s": int(rates["sylber2_4p5hz_syllabic"]["tokens_or_frames"]),
        "compression_vs_50hz_x": round(comp_x, 2),
        "sylber2_est_bps": round(rates["sylber2_4p5hz_syllabic"]["bps"], 1),
    }


def _run_e18_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    bw_300 = float(mel_local_bandwidth_hz(300.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_6000 = float(mel_local_bandwidth_hz(6000.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_7500 = float(mel_local_bandwidth_hz(7500.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_perch_256 = float(mel_local_bandwidth_hz(6000.0, n_mels=256, f_min=0.0, f_max=16000.0))
    alias_bird = nyquist_foldover_hz(6200.0, 8000.0)
    alias_bat = nyquist_foldover_hz(45000.0, 16000.0)
    if trace:
        print(format_trace_step(1, "80-bin HTK Mel bin width", f"300 Hz={bw_300:.2f} Hz -> 6000 Hz={bw_6000:.2f} Hz ({bw_6000/bw_300:.3f}x coarser); 256-bin={bw_perch_256:.2f} Hz"))
        print(format_trace_step(2, "Nyquist aliasing foldover", f"bird 6.2 kHz @ 8 kHz -> {alias_bird:.0f} Hz; bat 45 kHz @ 16 kHz -> {alias_bat:.0f} Hz"))
    return {
        "mel80_bw_300hz": round(bw_300, 2),
        "mel80_bw_6000hz": round(bw_6000, 2),
        "mel80_bw_7500hz": round(bw_7500, 2),
        "coarsening_ratio_6k_vs_300": round(bw_6000 / bw_300, 3),
        "fine256_bw_6000hz": round(bw_perch_256, 2),
        "bird_6p2khz_at_8khz_alias_hz": round(alias_bird, 1),
        "bat_45khz_at_16khz_alias_hz": round(alias_bat, 1),
    }


def _run_e18_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    perch = perch_prototype_transfer_sim(
        n_seen_species=48, n_unseen_taxa=6, embed_dim=16, coarse_rank=2,
        shots_per_class=5, n_query_per_class=25, seed=1812,
    )
    if trace:
        print(format_trace_step(1, "Effective rank & unseen marine 5-shot acc", f"fine rank={perch['fine_grained_effective_rank']:.1f} (acc {perch['fine_grained_unseen_acc']*100:.1f}%) vs coarse rank={perch['coarse_effective_rank']:.1f} (acc {perch['coarse_unseen_acc']*100:.1f}%, gain=+{perch['transfer_gain_pp']:.1f} pp)"))
    return {
        "fine_effective_rank": round(float(perch["fine_grained_effective_rank"]), 2),
        "coarse_effective_rank": round(float(perch["coarse_effective_rank"]), 2),
        "fine_unseen_marine_acc": round(float(perch["fine_grained_unseen_acc"]), 4),
        "coarse_unseen_marine_acc": round(float(perch["coarse_unseen_acc"]), 4),
        "transfer_gain_pp": round(float(perch["transfer_gain_pp"]), 2),
    }


def _run_e18_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    bpfo = bearing_bpfo_hz(n_balls=9, shaft_hz=30.0, ball_diam_mm=8.2, pitch_diam_mm=40.0, contact_angle_deg=0.0)
    sig_h = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.0, seed=1813)
    sig_f = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.72, seed=1813)
    pr_h = envelope_spectrum_bpfo_probe(sig_h, SAMPLE_RATE, bpfo)
    pr_f = envelope_spectrum_bpfo_probe(sig_f, SAMPLE_RATE, bpfo)
    if trace:
        print(format_trace_step(1, "Analytic vs detected BPFO", f"{bpfo:.3f} Hz vs {pr_f['detected_bpfo_hz']:.3f} Hz"))
        print(format_trace_step(2, "Envelope 1x BPFO SNR", f"healthy={pr_h['bpfo_1x_snr_db']:.2f} dB -> fault={pr_f['bpfo_1x_snr_db']:.2f} dB (2x={pr_f['bpfo_2x_snr_db']:.2f} dB)"))
    return {
        "analytic_bpfo_hz": round(bpfo, 3),
        "detected_fault_bpfo_hz": round(pr_f["detected_bpfo_hz"], 3),
        "healthy_bpfo_1x_snr_db": round(pr_h["bpfo_1x_snr_db"], 2),
        "fault_bpfo_1x_snr_db": round(pr_f["bpfo_1x_snr_db"], 2),
        "fault_bpfo_2x_snr_db": round(pr_f["bpfo_2x_snr_db"], 2),
        "healthy_kurtosis": round(pr_h["waveform_excess_kurtosis"], 3),
        "fault_kurtosis": round(pr_f["waveform_excess_kurtosis"], 3),
    }


def _run_e18_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    dc = dcase_domain_shift_anomaly_eval(seed=1814)
    if trace:
        print(format_trace_step(1, "Mahalanobis domain-shift collapse & adapt", f"src pAUC={dc['src_mahal_pauc01']:.4f} -> unadapt={dc['mixed_unadapt_mahal_pauc01']:.4f} -> adapt={dc['mixed_adapt_mahal_pauc01']:.4f} (inflation {dc['empirical_mahal_shift_inflation']:.1f} vs theory {dc['analytic_mahal_shift_inflation']:.1f})"))
        print(format_trace_step(2, "DCASE 2026 dual-mic ambient cancellation", f"single-mic pAUC={dc['dcase26_single_mic_noisy_pauc01']:.4f} -> dual-mic={dc['dcase26_dual_mic_clean_pauc01']:.4f}"))
    return {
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


# ---------------------------------------------------------------------------
# Declarative Exercise Registry & Unified ChapterCLI
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E18-01", tier=1,
        title_zh="普通话四声基频轮廓与说话人归一化半音不变性",
        title_en="Mandarin Four-Tone f0 Contours and Speaker-Normalized Semitone Invariance",
        equations=("Eq. 18-1", "Eq. 18-2"), epistemic="exact",
        section="§18.1.3", kernel="ch18/core/tonal_codeswitch.py", fn=_run_e18_01,
        try_it_zh="将 f_ref_hz 换成童声 290 Hz，验证半音描述符误差仍严格为 0。",
        try_it_en="Change f_ref_hz to a child voice (290 Hz) and verify zero semitone error.",
    ),
    ExerciseSpec(
        id="E18-02", tier=3,
        title_zh="低码率语义量化声调坍塌 vs. ToneUnit FSQ 与残差基频恢复",
        title_en="Low-Bitrate Semantic Tone Collapse vs. ToneUnit FSQ and Residual Pitch Recovery",
        equations=("Eq. 18-3", "Eq. 18-4"), epistemic="mechanistic_toy",
        section="§18.1.3", kernel="ch18/core/tonal_codeswitch.py", fn=_run_e18_02,
        try_it_zh="提高 pitch_weight_semantic 至 1.0，观察语义聚类如何重新兼顾声调。",
        try_it_en="Raise pitch_weight_semantic to 1.0 to see semantic clustering regain tonal contrast.",
    ),
    ExerciseSpec(
        id="E18-03", tier=2,
        title_zh="语码转换（ZH–EN）BPE token 膨胀、CMI 与单语 LID 先验漂移",
        title_en="Code-Switching (ZH-EN) BPE Fertility, CMI, and Monolingual LID Prior Drift",
        equations=("Eq. 18-5",), epistemic="mechanistic_toy",
        section="§18.1.3", kernel="ch18/core/tonal_codeswitch.py", fn=_run_e18_03,
        try_it_zh="调小 lm_weight 至 0.25，观察声学似然何时压过单语 LID 先验偏置。",
        try_it_en="Lower lm_weight to 0.25 to see when acoustic likelihood beats monolingual LID bias.",
    ),
    ExerciseSpec(
        id="E18-04", tier=2,
        title_zh="口吃静默阻塞默认 VAD 误截 vs. 自适应宽容挂起救援",
        title_en="Stuttering Silent-Block Default VAD Cutoffs vs. Adaptive Hangover Rescue",
        equations=("Eq. 18-6", "Eq. 18-7"), epistemic="mechanistic_toy",
        section="§18.2.3", kernel="ch18/core/clinical_stutter_respiratory.py", fn=_run_e18_04,
        try_it_zh="将 default_hangover_ms 提高到 1000 ms，比较固定延迟代价与自适应救援收益。",
        try_it_en="Raise default_hangover_ms to 1000 ms to compare fixed lag cost vs. adaptive rescue.",
    ),
    ExerciseSpec(
        id="E18-05", tier=1,
        title_zh="构音障碍元音空间面积塌缩、FCR 抬升与 30 秒截断审计",
        title_en="Dysarthric Vowel Space Area Collapse, FCR Elevation, and 30 s Truncation",
        equations=("Eq. 18-8",), epistemic="exact",
        section="§18.2.2–18.2.3", kernel="ch18/core/clinical_stutter_respiratory.py", fn=_run_e18_05,
        try_it_zh="将三元音共振峰全部收拢到中性央元音 (500, 1500) Hz，检验 VSA=0、FCR=2.0。",
        try_it_en="Collapse all three corner vowels to schwa (500, 1500) Hz to verify VSA=0, FCR=2.0.",
    ),
    ExerciseSpec(
        id="E18-06", tier=3,
        title_zh="Coppock（2024）临床设备混杂捷径复现与正交去混杂",
        title_en="Coppock (2024) Clinical Device Confounding Shortcut and Orthogonal Deconfounding",
        equations=("Eq. 18-9", "Eq. 18-10"), epistemic="mechanistic_toy",
        section="§18.2.3", kernel="ch18/core/clinical_stutter_respiratory.py", fn=_run_e18_06,
        try_it_zh="将 confound_prob 降到 0.50（无混杂），确认随机拆分与平衡集 AUC 重合。",
        try_it_en="Set confound_prob=0.50 (unconfounded) to confirm random and balanced AUCs agree.",
    ),
    ExerciseSpec(
        id="E18-07", tier=3,
        title_zh="干咳冲击与呼气哮鸣音窄带谐波声学特征探针",
        title_en="Synthetic Dry-Cough Impulses vs. Expiratory Wheeze Narrowband Harmonics",
        equations=("§18.2.2",), epistemic="exact",
        section="§18.2.2", kernel="ch18/core/clinical_stutter_respiratory.py", fn=_run_e18_07,
        try_it_zh="对比两段音频的超额峰度与谱平坦度，量化冲击宽带与窄带哨音分离度。",
        try_it_en="Compare excess kurtosis and spectral flatness between impulsive cough and wheeze.",
    ),
    ExerciseSpec(
        id="E18-08", tier=1,
        title_zh="80 ms 因果流式 ECoG 脑机语音 vs. 整句缓存端到端延迟预算",
        title_en="80 ms Causal Streaming ECoG vs. Utterance-Buffered Latency Budget",
        equations=("Eq. 18-11", "Eq. 18-12"), epistemic="exact",
        section="§18.3.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_08,
        try_it_zh="将 increment_ms 缩至 40 ms，核验 causal_step_rtf 何时跨过实时红线 1.0。",
        try_it_en="Shrink increment_ms to 40 ms to see when causal_step_rtf crosses the 1.0 wall.",
    ),
    ExerciseSpec(
        id="E18-09", tier=4,
        title_zh="SPARC 病态声学—构音反演（AAI）与二阶差分运动学平滑解",
        title_en="SPARC Ill-Posed Acoustic-to-Articulatory Inversion and Kinematic Smoothing",
        equations=("Eq. 18-13", "Eq. 18-14", "Eq. 18-15"), epistemic="exact",
        section="§18.3.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_09,
        try_it_zh="扫描 lambda_kin in [0.05, 0.35, 2.0]，观察欠平滑噪声放大与过平滑偏差权衡。",
        try_it_en="Sweep lambda_kin in [0.05, 0.35, 2.0] to trace noise amplification vs. oversmoothing.",
    ),
    ExerciseSpec(
        id="E18-10", tier=2,
        title_zh="SPARC（50 Hz）vs. Sylber 2.0（4.5 Hz）60 秒序列长度与信息率账本",
        title_en="SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence and Bitrate Ledger",
        equations=("§18.3.2",), epistemic="exact",
        section="§18.3.2", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_10,
        try_it_zh="将时长设为 600 s（10 分钟播客），核算音节级压缩对上下文窗口的节省。",
        try_it_en="Set duration_s=600 (10 min podcast) to see syllabic context-window compression.",
    ),
    ExerciseSpec(
        id="E18-11", tier=2,
        title_zh="高频鸟鸣/超声奈奎斯特折叠与 80 维梅尔带宽高频展宽定理",
        title_en="High-Frequency Birdsong/Ultrasound Aliasing and 80-Bin Mel Broadening Law",
        equations=("Eq. 18-16",), epistemic="exact",
        section="§18.4.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_11,
        try_it_zh="把 n_mels 提高到 256 并扩展 f_max=16 kHz，对比 6 kHz 处局部分辨率改善。",
        try_it_en="Raise n_mels=256 with f_max=16 kHz to compare local resolution at 6 kHz.",
    ),
    ExerciseSpec(
        id="E18-12", tier=3,
        title_zh="Perch 2.0“麻鳽教训”细粒度多物种原型嵌入跨类群迁移仿真",
        title_en="Perch 2.0 'Bittern Lesson' Cross-Taxa Prototype Transfer Simulation",
        equations=("§18.4.2",), epistemic="mechanistic_toy",
        section="§18.4.2–18.4.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_12,
        try_it_zh="将 coarse_rank 设为 6，观察有效秩抬升如何逐步缩小跨类群迁移差距。",
        try_it_en="Raise coarse_rank to 6 to see higher effective rank narrow the transfer gap.",
    ),
    ExerciseSpec(
        id="E18-13", tier=3,
        title_zh="滚动轴承外圈故障频率（BPFO）解析计算与希尔伯特包络谱检出",
        title_en="Rolling-Bearing BPFO Analytical Calculation and Hilbert Envelope Detection",
        equations=("Eq. 18-17",), epistemic="exact",
        section="§18.4.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_13,
        try_it_zh="把 fault_severity 降至 0.25，验证高频包络解调在早期微弱剥落时的灵敏度。",
        try_it_en="Lower fault_severity to 0.25 to test envelope demodulation on early micro-spalls.",
    ),
    ExerciseSpec(
        id="E18-14", tier=4,
        title_zh="DCASE Task 2 域偏移异常检测与双麦噪声抵消",
        title_en="DCASE Task 2 Domain-Shift Anomaly Detection and Dual-Mic Noise Cancellation",
        equations=("Eq. 18-18", "Eq. 18-19", "Eq. 18-20"), epistemic="mechanistic_toy",
        section="§18.4.3", kernel="ch18/core/neuro_bio_industrial.py", fn=_run_e18_14,
        try_it_zh="将 n_tgt_adapt 减至 4 条目标域正常样本，检验少样本双中心适配下界。",
        try_it_en="Reduce n_tgt_adapt to 4 normal clips to test the few-shot dual-center limit.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch18",
        title_zh="第 18 章 · 声调与语码转换、无障碍临床、脑机语音与非人声声学",
        title_en="Chapter 18: Tonal, Clinical, Neural BCI, Bioacoustics & Industrial Audio",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E18-01..E18-14 deterministically on CPU and return verified summaries."""
    return _build_cli().run_all()


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
