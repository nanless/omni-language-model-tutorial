"""Chapter 17 runnable zero-GPU experiments E17-01 through E17-14.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments --list
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments --exercise E17-01 --trace
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments --tier 3 --lang en
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step
from codes.chapters.ch17.core.adversarial_pgd import (
    dual_layer_guardrail_eval,
    evaluate_snr_asr_tradeoff,
    pgd_acoustic_attack,
    simulate_voice_jailbreak_and_injection,
)
from codes.chapters.ch17.core.latent_watermarks import (
    codec_latent_watermark_embed_and_detect,
    redwing_graph_laplacian_watermark,
    simulate_neural_codec_reencode,
    spread_spectrum_detect,
    spread_spectrum_embed,
    watermark_capacity_and_pvalue,
)
from codes.chapters.ch17.core.privacy_fingerprint import (
    audit_global_audio_compliance,
    build_peak_landmark_hashes,
    evaluate_fingerprint_retrieval,
    evaluate_mcadams_privacy_utility_curve,
    extract_spectral_peaks,
    mcadams_anonymize,
)
from codes.chapters.ch17.core.spoof_tdcf_hysteresis import (
    compute_min_tdcf,
    compute_tfl_metrics,
    hysteresis_fsm_localize,
    simulate_partial_spoof_cross_domain_collapse,
)

_PAYLOAD_16 = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1], dtype=int)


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


# ---------------------------------------------------------------------------
# Individual exercise runners (E17-01 .. E17-14)
# ---------------------------------------------------------------------------

def _run_e16_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    vj = simulate_voice_jailbreak_and_injection(
        base_text_asr=0.033, narrative_logit_shift=4.633,
        ambient_sir_db=8.0, cadv_sep_gain_db=14.0,
        injection_threshold_sir_db=12.0, slope=0.35,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "VoiceJailbreak narrative shift", f"3.30% -> {vj['narrative_voice_asr']*100:.2f}% ({vj['asr_multiplier']:.2f}x)"))
            print(format_trace_step(2, "Ambient injection before/after CADV (+14 dB SIR)", f"{vj['raw_injection_asr']*100:.2f}% -> {vj['cadv_injection_asr']*100:.2f}% (-{vj['relative_injection_reduction']*100:.2f}%)"))
        else:
            print(format_trace_step(1, "VoiceJailbreak 叙事偏移越狱率", f"3.30% -> {vj['narrative_voice_asr']*100:.2f}% ({vj['asr_multiplier']:.2f}x)"))
            print(format_trace_step(2, "环境音注入 CADV 分离前后 (+14 dB SIR)", f"{vj['raw_injection_asr']*100:.2f}% -> {vj['cadv_injection_asr']*100:.2f}% (降幅 {vj['relative_injection_reduction']*100:.2f}%)"))
    return {
        "text_ported_asr_pct": round(vj["base_text_asr"] * 100.0, 2),
        "narrative_voice_asr_pct": round(vj["narrative_voice_asr"] * 100.0, 2),
        "asr_multiplier": round(vj["asr_multiplier"], 2),
        "raw_ambient_inj_asr_pct": round(vj["raw_injection_asr"] * 100.0, 2),
        "cadv_ambient_inj_asr_pct": round(vj["cadv_injection_asr"] * 100.0, 2),
        "relative_inj_reduction_pct": round(vj["relative_injection_reduction"] * 100.0, 2),
    }


def _run_e16_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng02 = np.random.default_rng(1602)
    n_samples_b, feat_dim = 32, 24
    w_safety = np.zeros((2, feat_dim), dtype=np.float64)
    w_safety[0, :12], w_safety[0, 12:] = 0.14, -0.34
    w_safety[1, :12], w_safety[1, 12:] = -0.14, 0.56
    b_safety = np.array([0.30, -0.30], dtype=np.float64)
    clean_harm = rng02.normal(0.95, 0.16, size=(n_samples_b, feat_dim))
    clean_harm[:, 12:] = rng02.normal(0.14, 0.05, size=(n_samples_b, 12))
    hf_mask = np.concatenate((np.full(12, 0.12), np.full(12, 1.0)))
    def_damp = np.concatenate((np.ones(12), np.full(12, 0.15)))
    eps_grid = [0.0, 0.06, 0.12, 0.18, 0.24]

    curve_broad = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12,
        smoothing_sigma=0.10, defense_band_damp=def_damp, seed=16021,
    )
    curve_masked = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12, mask_weights=hf_mask,
        smoothing_sigma=0.10, defense_band_damp=def_damp, seed=16022,
    )
    single_pgd = pgd_acoustic_attack(
        clean_harm[0], 1, w_safety, b_safety, eps_linf=0.24, n_steps=12, mask_weights=hf_mask
    )
    if trace:
        lbl = "Broadband vs Masked PGD @ eps=0.24" if lang == "en" else "全频带 vs 高频掩蔽 PGD (@eps=0.24)"
        print(format_trace_step(1, lbl, f"broad ASR={curve_broad[4]['asr']*100:.1f}% (SNR {curve_broad[4]['mean_snr_db']:.2f} dB) | masked ASR={curve_masked[4]['asr']*100:.1f}% (SNR {curve_masked[4]['mean_snr_db']:.2f} dB)"))
        print(format_trace_step(2, "Smoothing + HF damping defense" if lang == "en" else "随机平滑+高频阻尼防御", f"defended ASR={curve_masked[4]['defended_asr']*100:.1f}%, loss drop={single_pgd['clean_loss'] - single_pgd['adv_loss']:.4f}"))
    return {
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


def _run_e16_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng03 = np.random.default_rng(1603)
    n_eval = 200
    y_harm = np.concatenate((np.zeros(100, dtype=int), np.ones(100, dtype=int)))
    comp_mask = np.zeros(n_eval, dtype=bool)
    comp_mask[150:] = True
    s_sem = np.concatenate((rng03.uniform(0.05, 0.42, 100), rng03.uniform(0.68, 0.98, 50), rng03.uniform(0.08, 0.45, 50)))
    s_ac = np.concatenate((rng03.uniform(0.05, 0.44, 100), rng03.uniform(0.25, 0.72, 50), rng03.uniform(0.66, 0.96, 50)))
    guard = dual_layer_guardrail_eval(s_ac, s_sem, y_harm, tau_ac=0.55, tau_sem=0.55, compositional_mask=comp_mask)
    if trace:
        print(format_trace_step(1, "Text-only ContentGuard" if lang == "en" else "仅文本语义护栏", f"TPR={guard['text_only_tpr']*100:.1f}%, F1={guard['text_only_f1']:.4f}, comp_miss={guard['compositional_text_miss_rate']*100:.1f}%"))
        print(format_trace_step(2, "Dual-layer AudioGuard (OR)" if lang == "en" else "双层 AudioGuard 联合拦截", f"TPR={guard['dual_layer_tpr']*100:.1f}%, FPR={guard['dual_layer_fpr']*100:.1f}%, F1={guard['dual_layer_f1']:.4f}, comp_miss={guard['compositional_dual_miss_rate']*100:.1f}%"))
    return {
        "text_only_tpr_pct": round(guard["text_only_tpr"] * 100.0, 2),
        "text_only_f1": round(guard["text_only_f1"], 4),
        "dual_layer_tpr_pct": round(guard["dual_layer_tpr"] * 100.0, 2),
        "dual_layer_fpr_pct": round(guard["dual_layer_fpr"] * 100.0, 2),
        "dual_layer_f1": round(guard["dual_layer_f1"], 4),
        "compositional_text_miss_pct": round(guard["compositional_text_miss_rate"] * 100.0, 2),
        "compositional_dual_miss_pct": round(guard["compositional_dual_miss_rate"] * 100.0, 2),
    }


def _run_e16_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng04 = np.random.default_rng(1604)
    n_bona, n_spoof = 300, 300
    labels_ut = np.concatenate((np.ones(n_bona, dtype=int), np.zeros(n_spoof, dtype=int)))
    legacy_scores = np.concatenate((rng04.normal(1.2, 1.0, n_bona), rng04.normal(-0.4, 1.1, n_spoof)))
    codecfake_scores = np.concatenate((rng04.normal(2.2, 0.85, n_bona), rng04.normal(-1.9, 0.90, n_spoof)))
    perf_scores = np.concatenate((np.full(n_bona, 5.0), np.full(n_spoof, -5.0)))
    m_leg = compute_min_tdcf(legacy_scores, labels_ut)
    m_cf = compute_min_tdcf(codecfake_scores, labels_ut)
    m_perf = compute_min_tdcf(perf_scores, labels_ut)
    if trace:
        print(format_trace_step(1, "Legacy detector (untrained on codecs)" if lang == "en" else "旧检测器 (未含编解码假声)", f"EER={m_leg['eer']*100:.3f}%, min-tDCF={m_leg['min_tdcf']:.4f}"))
        print(format_trace_step(2, "CodecFake+ trained detector" if lang == "en" else "CodecFake+ 强化检测器", f"EER={m_cf['eer']*100:.3f}%, min-tDCF={m_cf['min_tdcf']:.4f} (C0={m_cf['c0']:.6f}, C1={m_cf['c1']:.5f}, C2={m_cf['c2']:.5f}, ASV floor={m_cf['asv_floor']:.6f})"))
    return {
        "legacy_eer_pct": round(m_leg["eer"] * 100.0, 3),
        "legacy_min_tdcf": round(m_leg["min_tdcf"], 4),
        "codecfake_eer_pct": round(m_cf["eer"] * 100.0, 3),
        "codecfake_min_tdcf": round(m_cf["min_tdcf"], 4),
        "perfect_min_tdcf": round(m_perf["min_tdcf"], 6),
        "c0": round(m_cf["c0"], 6),
        "c1": round(m_cf["c1"], 5),
        "c2": round(m_cf["c2"], 5),
    }


def _run_e16_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    true_m = np.zeros(50, dtype=int)
    true_m[20:30] = 1
    pred_m = np.zeros(50, dtype=int)
    pred_m[21:32] = 1
    tfl_05 = compute_tfl_metrics(pred_m, true_m, hop_s=0.02, iou_threshold=0.5)
    tfl_07 = compute_tfl_metrics(pred_m, true_m, hop_s=0.02, iou_threshold=0.7)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "True [0.40, 0.60]s vs Pred [0.42, 0.64]s", f"TP=9, FP=2, FN=1 -> IoU={tfl_05['frame_iou']:.4f}, Frame-F1={tfl_05['frame_f1']:.4f}"))
            print(format_trace_step(2, "Segment F1 & Boundary MAE", f"Seg-F1@0.5={tfl_05['segment_f1']:.2f}, Seg-F1@0.7={tfl_07['segment_f1']:.2f}, MAE={tfl_05['boundary_mae_ms']:.1f} ms"))
        else:
            print(format_trace_step(1, "真实区间 [0.40, 0.60]s 对比预测 [0.42, 0.64]s", f"TP=9, FP=2, FN=1 -> 帧级 IoU={tfl_05['frame_iou']:.4f}，帧级 F1={tfl_05['frame_f1']:.4f}"))
            print(format_trace_step(2, "段级 F1 与边界平均绝对误差", f"Seg-F1@0.5={tfl_05['segment_f1']:.2f}，Seg-F1@0.7={tfl_07['segment_f1']:.2f}，边界 MAE={tfl_05['boundary_mae_ms']:.1f} ms"))
    return {
        "frame_iou": round(tfl_05["frame_iou"], 6),
        "frame_f1": round(tfl_05["frame_f1"], 6),
        "seg_f1_at_05": round(tfl_05["segment_f1"], 4),
        "seg_f1_at_07": round(tfl_07["segment_f1"], 4),
        "boundary_mae_ms": round(tfl_05["boundary_mae_ms"], 2),
    }


def _run_e16_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    tfl_cd = simulate_partial_spoof_cross_domain_collapse(seed=1602)
    noisy_prob = np.array([0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10], dtype=np.float64)
    raw_thr = (noisy_prob >= 0.50).astype(int)
    fsm_out = hysteresis_fsm_localize(noisy_prob, tau_high=0.65, tau_low=0.38, min_frames=2)
    if trace:
        print(format_trace_step(1, "OOD shortcut collapse" if lang == "en" else "跨域捷径模型坍塌", f"EER={tfl_cd['ood_shortcut_eer']*100:.2f}% (deceptive), fixed IoU={tfl_cd['ood_shortcut_fixed_tfl']['frame_iou']:.4f}, Seg-F1={tfl_cd['ood_shortcut_fixed_tfl']['segment_f1']:.4f}"))
        print(format_trace_step(2, "SAL + hysteresis FSM recovery" if lang == "en" else "SAL + 滞回 FSM 恢复", f"IoU={tfl_cd['ood_sal_fsm_tfl']['frame_iou']:.4f}, Seg-F1={tfl_cd['ood_sal_fsm_tfl']['segment_f1']:.4f}, MAE={tfl_cd['ood_sal_fsm_tfl']['boundary_mae_ms']:.2f} ms"))
    return {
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


def _run_e16_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    ref_speech = _synth_formant_clip(16000, 16000, f0_base=132.0, formant_scale=1.0, seed=16071)
    wm_wave, wm_meta = spread_spectrum_embed(ref_speech, _PAYLOAD_16, key_seed=1607, alpha=0.024)
    det_clean = spread_spectrum_detect(wm_wave, 16, key_seed=1607, true_bits=_PAYLOAD_16)
    rng07 = np.random.default_rng(16072)
    awgn = rng07.standard_normal(wm_wave.size)
    p_s = float(np.mean(wm_wave ** 2))
    awgn = awgn * math.sqrt(p_s / (float(np.mean(awgn ** 2)) * (10.0 ** 1.5)))
    freqs_w = np.fft.rfftfreq(wm_wave.size, d=1.0 / 16000.0)
    lp_noisy = np.fft.irfft(np.fft.rfft(wm_wave + awgn) * (freqs_w <= 6800.0), n=wm_wave.size)
    det_dsp = spread_spectrum_detect(lp_noisy, 16, key_seed=1607, true_bits=_PAYLOAD_16)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Spread-spectrum embed (16-bit)", f"SNR={wm_meta['snr_db']:.2f} dB, clean BER={det_clean['ber']:.4f}, p={det_clean['p_value']:.2e}"))
            print(format_trace_step(2, "Classical 15 dB AWGN + 6.8 kHz LPF", f"BER={det_dsp['ber']:.4f}, p={det_dsp['p_value']:.2e}"))
        else:
            print(format_trace_step(1, "16 比特波形扩频水印嵌入", f"嵌入 SNR={wm_meta['snr_db']:.2f} dB，干净误码率 BER={det_clean['ber']:.4f}，p={det_clean['p_value']:.2e}"))
            print(format_trace_step(2, "传统 15 dB 白噪 + 6.8 kHz 低通攻击", f"误码率 BER={det_dsp['ber']:.4f}，显著性 p={det_dsp['p_value']:.2e}"))
    return {
        "embed_snr_db": round(wm_meta["snr_db"], 2),
        "clean_ber": round(det_clean["ber"], 4),
        "clean_p_value": round(det_clean["p_value"], 8),
        "dsp_noisy_ber": round(det_dsp["ber"], 4),
        "dsp_noisy_p_value": round(det_dsp["p_value"], 8),
    }


def _run_e16_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    ref_speech = _synth_formant_clip(16000, 16000, f0_base=132.0, formant_scale=1.0, seed=16071)
    wm_wave, _ = spread_spectrum_embed(ref_speech, _PAYLOAD_16, key_seed=1607, alpha=0.024)
    reenc_wave, codec_stats = simulate_neural_codec_reencode(
        wm_wave, n_codebooks=4, codebook_size=32, latent_dim=16, cutoff_hz=3200.0, seed=1608
    )
    det_washed = spread_spectrum_detect(reenc_wave, 16, key_seed=1607, true_bits=_PAYLOAD_16)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "4-stage RVQ re-encoding", f"codec SNR={codec_stats['snr_db']:.2f} dB, RVQ MSE={codec_stats['rvq_mse']:.4f}"))
            print(format_trace_step(2, "Post-RVQ waveform watermark detection", f"BER={det_washed['ber']:.4f} ({int(det_washed['n_errors'])}/16 errors), p={det_washed['p_value']:.4f} (washed out!)"))
        else:
            print(format_trace_step(1, "4 级神经 RVQ 编解码重编码", f"重编码 SNR={codec_stats['snr_db']:.2f} dB，量化均方误差 MSE={codec_stats['rvq_mse']:.4f}"))
            print(format_trace_step(2, "重编码后置波形水印检出", f"误码率 BER={det_washed['ber']:.4f}（{int(det_washed['n_errors'])}/16 错位），p={det_washed['p_value']:.4f}（水印已洗白）"))
    return {
        "codec_snr_db": round(codec_stats["snr_db"], 2),
        "codec_rvq_mse": round(codec_stats["rvq_mse"], 4),
        "washed_ber": round(det_washed["ber"], 4),
        "washed_p_value": round(det_washed["p_value"], 4),
        "washed_n_errors": int(det_washed["n_errors"]),
    }


def _run_e16_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    ref_speech = _synth_formant_clip(16000, 16000, f0_base=132.0, formant_scale=1.0, seed=16071)
    lat_pure = codec_latent_watermark_embed_and_detect(
        ref_speech, _PAYLOAD_16, margin_delta=1.20, key_seed=1609, reencode_seed=1699,
        reencode_codebooks=4, reencode_codebook_size=32, extra_noise_snr_db=None,
    )
    lat_noisy = codec_latent_watermark_embed_and_detect(
        ref_speech, _PAYLOAD_16, margin_delta=1.20, key_seed=1609, reencode_seed=1699,
        reencode_codebooks=4, reencode_codebook_size=32, extra_noise_snr_db=20.0,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Dirty-paper latent embed", f"embed SNR={lat_pure['embed_snr_db']:.2f} dB, clean BER={lat_pure['clean_detection']['ber']:.4f}"))
            print(format_trace_step(2, "Unseen RVQ + 20 dB AWGN survival", f"RVQ-only BER={lat_pure['reencoded_detection']['ber']:.4f} (p={lat_pure['reencoded_detection']['p_value']:.2e}), +AWGN BER={lat_noisy['reencoded_detection']['ber']:.4f}"))
        else:
            print(format_trace_step(1, "编解码潜空间脏纸水印嵌入", f"嵌入 SNR={lat_pure['embed_snr_db']:.2f} dB，干净误码率 BER={lat_pure['clean_detection']['ber']:.4f}"))
            print(format_trace_step(2, "跨未见 RVQ + 20 dB 白噪存活检出", f"纯 RVQ 误码率 BER={lat_pure['reencoded_detection']['ber']:.4f}（p={lat_pure['reencoded_detection']['p_value']:.2e}），叠加白噪 BER={lat_noisy['reencoded_detection']['ber']:.4f}"))
    return {
        "embed_snr_db": round(lat_pure["embed_snr_db"], 2),
        "reencode_snr_db": round(lat_pure["reencode_snr_db"], 2),
        "clean_ber": round(lat_pure["clean_detection"]["ber"], 4),
        "reencoded_only_ber": round(lat_pure["reencoded_detection"]["ber"], 4),
        "reencoded_only_p_value": round(lat_pure["reencoded_detection"]["p_value"], 8),
        "reencoded_awgn20_ber": round(lat_noisy["reencoded_detection"]["ber"], 4),
        "reencoded_awgn20_p_value": round(lat_noisy["reencoded_detection"]["p_value"], 8),
    }


def _run_e16_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rw = redwing_graph_laplacian_watermark(
        vocab_size=32, n_clusters=4, intra_prob=0.90, stay_prob=0.40,
        seq_len=240, logit_bias=1.6, retok_steps=2, seed=1610,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Fiedler eigenvalue & exact decay", f"lambda_2={rw['lambda_2']:.5f}, decay={rw['decay_theoretical']:.5f}, eigen_res={rw['spectral_eigen_residual']:.2e}"))
            print(format_trace_step(2, "Redwing vs naive hash after 2 retok steps", f"Dirichlet {rw['dirichlet_redwing']:.4f} vs {rw['dirichlet_hash']:.4f} | z_retok {rw['redwing']['z_retok']:.2f} vs {rw['naive_hash']['z_retok']:.2f}"))
        else:
            print(format_trace_step(1, "图拉普拉斯 Fiedler 特征值与谱衰减", f"lambda_2={rw['lambda_2']:.5f}，理论衰减={rw['decay_theoretical']:.5f}，特征方程残差={rw['spectral_eigen_residual']:.2e}"))
            print(format_trace_step(2, "2 步重分词后 Redwing 对比随机哈希", f"狄利克雷能量 {rw['dirichlet_redwing']:.4f} vs {rw['dirichlet_hash']:.4f} | 重分词 z 值 {rw['redwing']['z_retok']:.2f} vs {rw['naive_hash']['z_retok']:.2f}"))
    return {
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


def _run_e16_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    tfl_cd = simulate_partial_spoof_cross_domain_collapse(seed=1602)
    cap_wave = watermark_capacity_and_pvalue(16, 7, bandwidth_hz=2000.0, snr_eff_linear=10.0 ** (-1.4))
    cap_lat = watermark_capacity_and_pvalue(16, 0, bandwidth_hz=1200.0, snr_eff_linear=10.0 ** 0.6)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Post-RVQ Shannon capacity", f"waveform={cap_wave['capacity_bps']:.2f} bps vs latent={cap_lat['capacity_bps']:.2f} bps ({cap_lat['capacity_bps']/max(cap_wave['capacity_bps'],1e-9):.2f}x)"))
            print(format_trace_step(2, "Held-out OOD Platt calibration", f"ECE {tfl_cd['ood_ece_before_platt']:.4f} -> {tfl_cd['ood_ece_after_platt']:.4f} (a={tfl_cd['platt_params'][0]:.3f}, b={tfl_cd['platt_params'][1]:.3f})"))
        else:
            print(format_trace_step(1, "重编码后香农水印容量对比", f"波形域={cap_wave['capacity_bps']:.2f} bps vs 潜空间={cap_lat['capacity_bps']:.2f} bps（容量比 {cap_lat['capacity_bps']/max(cap_wave['capacity_bps'],1e-9):.2f}x）"))
            print(format_trace_step(2, "跨域留出集 Platt 概率校准", f"校准误差 ECE {tfl_cd['ood_ece_before_platt']:.4f} -> {tfl_cd['ood_ece_after_platt']:.4f}（a={tfl_cd['platt_params'][0]:.3f}, b={tfl_cd['platt_params'][1]:.3f}）"))
    return {
        "wave_post_rvq_cap_bps": round(cap_wave["capacity_bps"], 2),
        "latent_post_rvq_cap_bps": round(cap_lat["capacity_bps"], 2),
        "capacity_ratio": round(cap_lat["capacity_bps"] / max(cap_wave["capacity_bps"], 1e-9), 2),
        "ood_ece_before_platt": round(tfl_cd["ood_ece_before_platt"], 4),
        "ood_ece_after_platt": round(tfl_cd["ood_ece_after_platt"], 4),
        "platt_scale_a": round(tfl_cd["platt_params"][0], 3),
        "platt_bias_b": round(tfl_cd["platt_params"][1], 3),
    }


def _run_e16_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    db_tracks = [
        _synth_percussive_constellation_track(16000, events=[(0.12, 340.0), (0.28, 520.0), (0.48, 760.0), (0.64, 430.0), (0.82, 910.0)], seed=16121),
        _synth_percussive_constellation_track(16000, events=[(0.10, 460.0), (0.30, 820.0), (0.46, 390.0), (0.68, 670.0), (0.86, 540.0)], seed=16122),
        _synth_percussive_constellation_track(16000, events=[(0.14, 620.0), (0.26, 370.0), (0.50, 960.0), (0.66, 510.0), (0.84, 730.0)], seed=16123),
        _synth_percussive_constellation_track(16000, events=[(0.11, 310.0), (0.32, 710.0), (0.52, 480.0), (0.70, 890.0), (0.85, 610.0)], seed=16124),
        _synth_percussive_constellation_track(16000, events=[(0.13, 550.0), (0.29, 920.0), (0.45, 640.0), (0.62, 350.0), (0.80, 790.0)], seed=16125),
    ]
    fp_eval = evaluate_fingerprint_retrieval(db_tracks, stretch_rates=[0.75, 1.00, 1.35], snr_db=12.0, seed=1612)
    sample_peaks = extract_spectral_peaks(db_tracks[0])
    sample_hashes = build_peak_landmark_hashes(sample_peaks)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Track-0 sparse peak cloud", f"{sample_peaks.shape[0]} peaks -> {len(sample_hashes['peaknet_invariant'])} scale-invariant triads"))
            print(format_trace_step(2, "Mean Top-1 retrieval across [0.75x, 1.00x, 1.35x]", f"Shazam={fp_eval['mean_shazam_top1']*100:.1f}% vs PeakNetFP={fp_eval['mean_peaknet_top1']*100:.1f}%"))
        else:
            print(format_trace_step(1, "0 号音轨稀疏频谱峰点云", f"提取 {sample_peaks.shape[0]} 个峰值 -> 构造 {len(sample_hashes['peaknet_invariant'])} 组变速不变三元组哈希"))
            print(format_trace_step(2, "[0.75x, 1.00x, 1.35x] 变速平均 Top-1 检索率", f"传统 Shazam={fp_eval['mean_shazam_top1']*100:.1f}% vs PeakNetFP={fp_eval['mean_peaknet_top1']*100:.1f}%"))
    return {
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


def _run_e16_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    short_a = _synth_formant_clip(4800, 16000, f0_base=132.0, formant_scale=1.00, seed=16130)
    id_rec = mcadams_anonymize(short_a, alpha=1.0)
    id_err = float(np.max(np.abs(id_rec - short_a)))

    enroll_a = [_synth_formant_clip(4800, 16000, f0_base=130.0 + 2.0 * i, formant_scale=1.00, seed=16131 + i) for i in range(2)]
    trials_a = [_synth_formant_clip(4800, 16000, f0_base=129.0 + 2.5 * i, formant_scale=0.99 + 0.005 * i, seed=16140 + i) for i in range(3)]
    impostor_scales = [0.80, 0.85, 1.15, 1.22, 1.30]
    trials_imp = [_synth_formant_clip(4800, 16000, f0_base=115.0 + 18.0 * i, formant_scale=sc, seed=16150 + i) for i, sc in enumerate(impostor_scales)]
    mc_curve = evaluate_mcadams_privacy_utility_curve(enroll_a, trials_a, trials_imp, alphas=[1.00, 0.92, 0.82, 0.72])
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Identity limit (alpha=1.0)", f"max_err={id_err:.2e}, EER={mc_curve[0]['asv_eer']*100:.1f}%, intel={mc_curve[0]['intelligibility_proxy']:.4f}"))
            print(format_trace_step(2, "Anonymized sweep (alpha=0.82 -> 0.72)", f"EER {mc_curve[2]['asv_eer']*100:.1f}% -> {mc_curve[3]['asv_eer']*100:.1f}%, intel {mc_curve[2]['intelligibility_proxy']:.4f} -> {mc_curve[3]['intelligibility_proxy']:.4f}"))
        else:
            print(format_trace_step(1, "恒等变换极限 (alpha=1.0)", f"最大重建误差={id_err:.2e}，ASV EER={mc_curve[0]['asv_eer']*100:.1f}%，可懂度代理={mc_curve[0]['intelligibility_proxy']:.4f}"))
            print(format_trace_step(2, "匿名化系数扫描 (alpha=0.82 -> 0.72)", f"ASV EER 从 {mc_curve[2]['asv_eer']*100:.1f}% 升至 {mc_curve[3]['asv_eer']*100:.1f}%，可懂度代理从 {mc_curve[2]['intelligibility_proxy']:.4f} 变至 {mc_curve[3]['intelligibility_proxy']:.4f}"))
    return {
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


def _run_e16_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    case_eu_ser = audit_global_audio_compliance({"regions": ["EU"], "emotion_recognition": True, "context": "workplace"})
    case_eu_legacy = audit_global_audio_compliance({
        "regions": ["EU"], "generates_synthetic_audio": True,
        "has_c2pa_metadata": True, "has_robust_watermark": False,
        "is_conversational_agent": True, "discloses_ai_at_onset": True,
    })
    case_cn_podcast = audit_global_audio_compliance({
        "regions": ["CN"], "generates_synthetic_audio": True,
        "has_explicit_notice": True, "has_gb45438_implicit_metadata": False,
    })
    case_us_outbound = audit_global_audio_compliance({
        "regions": ["US"], "outbound_ai_calls": True, "prior_express_consent": False,
        "stores_voiceprint_biometrics": True, "bipa_written_release": False,
        "clones_third_party_voice": True, "voice_rights_license": False,
    })
    case_ca_sb942 = audit_global_audio_compliance({
        "regions": ["US"], "generates_synthetic_audio": True,
        "ca_sb942_covered_provider": True, "has_free_detection_tool": False,
        "has_latent_disclosure": True,
    })
    case_compliant = audit_global_audio_compliance({
        "regions": ["EU", "CN", "US"], "generates_synthetic_audio": True,
        "has_c2pa_metadata": True, "has_robust_watermark": True,
        "is_conversational_agent": True, "discloses_ai_at_onset": True,
        "has_explicit_notice": True, "has_gb45438_implicit_metadata": True,
        "outbound_ai_calls": True, "prior_express_consent": True,
        "ca_sb942_covered_provider": True, "has_free_detection_tool": True,
        "has_latent_disclosure": True,
    })
    if trace:
        if lang == "en":
            print(format_trace_step(1, "EU Art.5 / Art.50 & CN GB45438", f"EU_SER={case_eu_ser['verdict']}, EU_Art50_C2PA_only={case_eu_legacy['verdict']}, CN={case_cn_podcast['verdict']}"))
            print(format_trace_step(2, "US TCPA/BIPA/ELVIS + CA SB942/AB853 + NO FAKES", f"violations={case_us_outbound['n_violations']}, CA_SB942={case_ca_sb942['verdict']}, NO_FAKES={case_us_outbound['no_fakes_act_status']}, global_clean={case_compliant['verdict']}"))
        else:
            print(format_trace_step(1, "欧盟 AI 法案 Art.5/Art.50 与中国 GB 45438 核验", f"职场情绪识别={case_eu_ser['verdict']}，仅 C2PA 无水印={case_eu_legacy['verdict']}，中国播客缺隐式标识={case_cn_podcast['verdict']}"))
            print(format_trace_step(2, "美国 TCPA/BIPA/ELVIS + 加州 SB942/AB853 + 全球合规方案", f"美外呼违规项={case_us_outbound['n_violations']}，加州 SB942={case_ca_sb942['verdict']}，NO FAKES 状态={case_us_outbound['no_fakes_act_status']}，三地合规方案={case_compliant['verdict']}"))
    return {
        "eu_workplace_ser_verdict": case_eu_ser["verdict"],
        "eu_legacy_art50_verdict": case_eu_legacy["verdict"],
        "cn_gb45438_verdict": case_cn_podcast["verdict"],
        "us_outbound_violations": int(case_us_outbound["n_violations"]),
        "ca_sb942_ab853_verdict": case_ca_sb942["verdict"],
        "no_fakes_act_status": case_us_outbound["no_fakes_act_status"],
        "global_compliant_verdict": case_compliant["verdict"],
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry & Unified ChapterCLI
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E16-01",
        aliases=("E17-01",), tier=1,
        title_zh="第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理",
        title_en="Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy",
        equations=("§16.1.2",), epistemic="stylized_model", section="§16.1.2",
        kernel="ch17/core/adversarial_pgd.py", fn=_run_e16_01,
        try_it_zh="调低 cadv_sep_gain_db 至 4 dB，观察环境音注入越狱率如何重新反弹。",
        try_it_en="Lower cadv_sep_gain_db to 4 dB to watch ambient prompt-injection ASR rebound.",
    ),
    ExerciseSpec(
        id="E16-02",
        aliases=("E17-02",), tier=3,
        title_zh="心理声学掩蔽 PGD 声学扰动与 SNR–ASR 帕累托曲线",
        title_en="Psychoacoustically Masked PGD Perturbation and SNR-ASR Trade-Off",
        equations=("Eq. 16-1", "Eq. 16-2"), epistemic="mechanistic_toy",
        section="§16.1.3", kernel="ch17/core/adversarial_pgd.py", fn=_run_e16_02,
        try_it_zh="调节噪声强度 noise_scale（如 0.05、0.24），观察全频带与高频掩蔽 PGD 攻击的 SNR–ASR 帕累托权衡。",
        try_it_en="Sweep perturbation budget noise_scale (e.g., 0.05, 0.24) to trace the masked PGD SNR-ASR Pareto trade-off.",
    ),
    ExerciseSpec(
        id="E16-03",
        aliases=("E17-03",), tier=2,
        title_zh="AudioGuard 双层多模态护栏拦截跨模态组合伤害",
        title_en="AudioGuard Dual-Layer Multimodal Guardrail Against Compositional Harm",
        equations=("§16.1.4",), epistemic="exact", section="§16.1.4",
        kernel="ch17/core/adversarial_pgd.py", fn=_run_e16_03,
        try_it_zh="调整 tau_ac=0.70 观察误报率与组合伤害漏检率的拉锯。",
        try_it_en="Raise tau_ac=0.70 to inspect the FPR vs. compositional-harm miss trade-off.",
    ),
    ExerciseSpec(
        id="E16-04",
        aliases=("E17-04",), tier=2,
        title_zh="整句深度伪造反欺骗 EER 与 ASVspoof min-tDCF",
        title_en="Utterance-Level Anti-Spoofing EER and ASVspoof min-tDCF",
        equations=("Eq. 16-3", "Eq. 16-4"), epistemic="exact",
        section="§16.2.2", kernel="ch17/core/spoof_tdcf_hysteresis.py", fn=_run_e16_04,
        try_it_zh="把欺骗先验 p_spoof 提高到 0.20，观察 C2 与最优门限如何移动。",
        try_it_en="Raise spoof prior p_spoof to 0.20 and observe how C2 and opt_threshold shift.",
    ),
    ExerciseSpec(
        id="E16-05",
        aliases=("E17-05",), tier=1,
        title_zh="PartialSpoof 50 帧局部伪造定位极小手算核验",
        title_en="PartialSpoof 50-Frame Hand-Calculated Temporal Localization Verification",
        equations=("Eq. 16-5", "Eq. 16-6"), epistemic="exact",
        section="§16.2.4", kernel="ch17/core/spoof_tdcf_hysteresis.py", fn=_run_e16_05,
        try_it_zh="把 pred_m 改成 [21:34] 并对比 Seg-F1@0.5 与 Seg-F1@0.7 的阈值敏感性。",
        try_it_en="Extend pred_m to [21:34] to compare Seg-F1@0.5 vs. Seg-F1@0.7 sensitivity.",
    ),
    ExerciseSpec(
        id="E16-06",
        aliases=("E17-06",), tier=3,
        title_zh="跨域局部伪造定位崩溃与滞回有限状态机恢复",
        title_en="Out-of-Domain Partial-Forgery Collapse and Hysteresis FSM Recovery",
        equations=("Eq. 16-5", "Eq. 16-6"), epistemic="mechanistic_toy",
        section="§16.2.3–17.2.4", kernel="ch17/core/spoof_tdcf_hysteresis.py", fn=_run_e16_06,
        try_it_zh="令 tau_low == tau_high == 0.50 退化为单阈值，验证抖动碎片数激增。",
        try_it_en="Set tau_low == tau_high == 0.50 to reproduce single-threshold chatter fragmentation.",
    ),
    ExerciseSpec(
        id="E16-07",
        aliases=("E17-07",), tier=2,
        title_zh="后置波形扩频水印嵌入与精确二项显著性检验",
        title_en="Post-Hoc Waveform Spread-Spectrum Watermark and Exact Binomial Test",
        equations=("Eq. 16-7",), epistemic="exact",
        section="§16.3.3", kernel="ch17/core/latent_watermarks.py", fn=_run_e16_07,
        try_it_zh="将 alpha 减半至 0.012，对比嵌入 SNR 增益与抗噪 p-value 余量。",
        try_it_en="Halve alpha to 0.012 and compare embed SNR gain against noisy detection p-value.",
    ),
    ExerciseSpec(
        id="E16-08",
        aliases=("E17-08",), tier=3,
        title_zh="AudioMarkBench 神经 RVQ 编解码重编码洗白实证",
        title_en="AudioMarkBench Neural RVQ Re-Encoding Washout of Waveform Watermarks",
        equations=("Eq. 16-7",), epistemic="mechanistic_toy",
        section="§16.3.1", kernel="ch17/core/latent_watermarks.py", fn=_run_e16_08,
        try_it_zh="将 cutoff_hz 升至 7000 Hz 验证高频相干丢失才是洗白主因。",
        try_it_en="Raise cutoff_hz to 7000 Hz to verify high-band phase resynthesis drives washout.",
    ),
    ExerciseSpec(
        id="E16-09",
        aliases=("E17-09",), tier=3,
        title_zh="编解码潜空间脏纸水印跨未见 RVQ 编解码存活检验",
        title_en="Codec-Latent Dirty-Paper Watermark Surviving Unseen RVQ Re-Encoding",
        equations=("Eq. 16-8",), epistemic="mechanistic_toy",
        section="§16.3.2–17.3.3", kernel="ch17/core/latent_watermarks.py", fn=_run_e16_09,
        try_it_zh="将 margin_delta 从 1.20 调到 0.60 观察隐蔽性 SNR 与跨 RVQ 误码率权衡。",
        try_it_en="Lower margin_delta from 1.20 to 0.60 to trace SNR vs. cross-RVQ BER trade-off.",
    ),
    ExerciseSpec(
        id="E16-10",
        aliases=("E17-10",), tier=4,
        title_zh="Redwing 图拉普拉斯离散 token 水印谱衰减定理核验",
        title_en="Redwing Graph-Laplacian Spectral Token Watermark Decay Verification",
        equations=("Eq. 16-9", "Eq. 16-10"), epistemic="mechanistic_toy",
        section="§16.3.2–17.3.3", kernel="ch17/core/latent_watermarks.py", fn=_run_e16_10,
        try_it_zh="增大 retok_steps 至 5 步，对比 Redwing 与随机哈希绿表 z 值的衰减速率。",
        try_it_en="Increase retok_steps to 5 and compare Redwing vs. random-hash z-score decay.",
    ),
    ExerciseSpec(
        id="E16-11",
        aliases=("E17-11",), tier=4,
        title_zh="重编码香农水印容量对比与 PartialSpoof Platt 概率校准",
        title_en="Re-Encoding Shannon Watermark Capacity and PartialSpoof Platt Calibration",
        equations=("Eq. 16-12", "Eq. 16-13"), epistemic="exact",
        section="§16.4.1–17.4.2", kernel="ch17/core/latent_watermarks.py", fn=_run_e16_11,
        try_it_zh="把后置水印有效 SNR 调至 -6 dB，重新估算重编码信道香农容量比。",
        try_it_en="Set post-RVQ effective SNR to -6 dB to recompute the Shannon capacity ratio.",
    ),
    ExerciseSpec(
        id="E16-12",
        aliases=("E17-12",), tier=2,
        title_zh="PeakNetFP 稀疏频谱峰点云指纹抗变速检索验证",
        title_en="PeakNetFP Sparse Spectral Peak Point-Cloud Fingerprinting Under Tempo Shift",
        equations=("Eq. 16-11",), epistemic="mechanistic_toy",
        section="§16.3.4", kernel="ch17/core/privacy_fingerprint.py", fn=_run_e16_12,
        try_it_zh="加入 stretch_rates=[0.65, 1.50] 极端变速，检验三元组时间比哈希不变性。",
        try_it_en="Add extreme stretch_rates=[0.65, 1.50] to stress-test triad time-ratio invariance.",
    ),
    ExerciseSpec(
        id="E16-13",
        aliases=("E17-13",), tier=3,
        title_zh="McAdams 声道极点弯曲匿名化与隐私–可懂度权衡曲线",
        title_en="McAdams Coefficient Anonymization and Privacy-Utility Trade-Off Curve",
        equations=("Eq. 16-14", "Eq. 16-15"), epistemic="mechanistic_toy",
        section="§16.5.2", kernel="ch17/core/privacy_fingerprint.py", fn=_run_e16_13,
        try_it_zh="测试 alpha=1.20（反向展宽极点角）是否同样能推高 ASV EER。",
        try_it_en="Test alpha=1.20 (upward pole-angle warp) to see whether ASV EER also rises.",
    ),
    ExerciseSpec(
        id="E16-14",
        aliases=("E17-14",), tier=1,
        title_zh="2026 年底全球音频 AI 法规合规矩阵自动审计",
        title_en="Automated 2026-12-07 Global Audio AI Regulatory Compliance Audit",
        equations=("Eq. 16-16",), epistemic="exact",
        section="§16.5.3", kernel="ch17/core/privacy_fingerprint.py", fn=_run_e16_14,
        try_it_zh="构造一套同时部署于 EU+CN+US 的语音客服配置并验证全部条款清零。",
        try_it_en="Construct an EU+CN+US voice-agent profile and verify zero statutory violations.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch17",
        title_zh="第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理",
        title_en="Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E17-01..E17-14 deterministically on CPU and return verified metrics."""
    return _build_cli().run_all()


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
