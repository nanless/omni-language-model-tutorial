"""Chapter 2 runnable zero-GPU experiments E02-01 through E02-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments --list
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments --exercise E02-01 --trace
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments --tier 4 --lang en
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch00.core.math_foundations import (
    conv1d_receptive_field,
    istft_1d,
    log_mel_spectrogram,
    stft_1d,
)
from codes.chapters.ch02.core.receptive_field import (
    analyze_conv1d_chain,
    analyze_conv2d_chain,
    build_standard_frontend_profiles,
)
from codes.chapters.ch02.core.ssl_kmeans_projector import (
    cif_adapter,
    cluster_purity,
    compare_adapter_costs,
    frame_stack_mlp_adapter,
    gated_cross_attention_adapter,
    hubert_masked_ce_loss,
    kmeans_fit_deterministic,
    strided_conv1d_adapter,
    wav2vec2_infonce_loss,
    window_qformer_adapter,
)
from codes.chapters.ch02.core.stft_mel import (
    compare_htk_slaney,
    dct_ii_matrix,
    estimate_f0_autocorr,
    extract_mfcc,
    frame_rms_energy,
    mel_inversion_probe,
    offdiag_cov_ratio,
)


@lru_cache(maxsize=2)
def _toy_voiced_signal(fs: int = 16000, n_frames: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Fast deterministic 0.815 s voiced vowel trajectory with known ground-truth f0(t)."""
    n = 400 + (n_frames - 1) * 160
    t = np.arange(n, dtype=np.float64) / fs
    f0 = 150.0 + 25.0 * np.sin(2.0 * np.pi * 1.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs
    vowels = [
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],
        [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)],
        [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)],
        [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)],
    ]
    seg = np.minimum((t / (n / fs) * 4.0).astype(int), 3)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 20):
        freq_h = h * f0
        env = np.zeros(n, dtype=np.float64)
        for fi in range(3):
            fc = np.array([vowels[s][fi][0] for s in seg])
            bw = np.array([vowels[s][fi][1] for s in seg])
            env += 1.0 / (1.0 + ((freq_h - fc) / bw) ** 2)
        sig += (env / (h ** 0.7)) * np.sin(h * phase)
    sig /= np.max(np.abs(sig)) + 1e-12
    return 0.7 * sig, f0


def _rng_for_stage(stage: str) -> np.random.Generator:
    """Reproduce exact canonical RNG stream offsets so standalone & full runs match bit-for-bit."""
    rng = np.random.default_rng(2026)
    if stage == "E02-11":
        return rng
    # Advance past E02-11 draws: (64, 4) + (64, 4)
    rng.standard_normal((64, 4))
    rng.standard_normal((64, 4))
    if stage == "E02-12":
        return rng
    # Advance past E02-12 draws: (2,100,16), (64,32), (32,24), (24,16,5)
    rng.standard_normal((2, 100, 16))
    rng.standard_normal((4 * 16, 32))
    rng.standard_normal((32, 24))
    rng.standard_normal((24, 16, 5))
    if stage == "E02-13":
        return rng
    # Advance past E02-13 draws: (1,102,16), (1,12), (16,12), (16,12), (12,24)
    rng.standard_normal((1, 102, 16))
    rng.standard_normal((1, 12))
    rng.standard_normal((16, 12))
    rng.standard_normal((16, 12))
    rng.standard_normal((12, 24))
    return rng


# ---------------------------------------------------------------------------
# Standalone per-exercise runners (E02-01 .. E02-16)
# ---------------------------------------------------------------------------


def _run_e02_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-01: 128-Mel HTK and Slaney empty bands on four identical FFT grids."""
    from codes.chapters.ch00.core.math_foundations import hz_to_mel_htk, mel_filterbank, mel_to_hz_htk
    from codes.chapters.ch02.core.stft_mel import hz_to_mel_slaney, mel_filterbank_slaney, mel_to_hz_slaney
    fb_htk_256 = mel_filterbank(16000, 256, n_mels=128, f_min=0.0, f_max=8000.0)
    fb_htk_400 = mel_filterbank(16000, 400, n_mels=128, f_min=0.0, f_max=8000.0)
    fb_htk_512 = mel_filterbank(16000, 512, n_mels=128, f_min=0.0, f_max=8000.0)
    fb_htk_1024 = mel_filterbank(16000, 1024, n_mels=128, f_min=0.0, f_max=8000.0)
    fb_slaney_256 = mel_filterbank_slaney(16000, 256, n_mels=128, f_min=0.0, f_max=8000.0, area_norm=True)
    fb_slaney_400 = mel_filterbank_slaney(16000, 400, n_mels=128, f_min=0.0, f_max=8000.0, area_norm=True)
    fb_slaney_512 = mel_filterbank_slaney(16000, 512, n_mels=128, f_min=0.0, f_max=8000.0, area_norm=True)
    fb_slaney_1024 = mel_filterbank_slaney(16000, 1024, n_mels=128, f_min=0.0, f_max=8000.0, area_norm=True)
    empty_256 = int(np.sum(np.sum(fb_htk_256, axis=1) <= 1e-12))
    empty_400 = int(np.sum(np.sum(fb_htk_400, axis=1) <= 1e-12))
    empty_512 = int(np.sum(np.sum(fb_htk_512, axis=1) <= 1e-12))
    empty_1024 = int(np.sum(np.sum(fb_htk_1024, axis=1) <= 1e-12))
    slaney_empty_256 = int(np.sum(np.sum(fb_slaney_256, axis=1) <= 1e-12))
    slaney_empty_400 = int(np.sum(np.sum(fb_slaney_400, axis=1) <= 1e-12))
    slaney_empty_512 = int(np.sum(np.sum(fb_slaney_512, axis=1) <= 1e-12))
    slaney_empty_1024 = int(np.sum(np.sum(fb_slaney_1024, axis=1) <= 1e-12))
    htk_edges = mel_to_hz_htk(np.linspace(float(hz_to_mel_htk(0.0)), float(hz_to_mel_htk(8000.0)), 130))
    slaney_edges = mel_to_hz_slaney(np.linspace(float(hz_to_mel_slaney(0.0)), float(hz_to_mel_slaney(8000.0)), 130))
    htk_low_step_hz = float(htk_edges[1] - htk_edges[0])
    htk_first_width_hz = float(htk_edges[2] - htk_edges[0])
    slaney_low_step_hz = float(slaney_edges[1] - slaney_edges[0])
    slaney_first_width_hz = float(slaney_edges[2] - slaney_edges[0])
    df_256_hz = 16000.0 / 256.0
    df_400_hz = 16000.0 / 400.0
    df_1024_hz = 16000.0 / 1024.0
    cmp = compare_htk_slaney(sample_rate=16000, n_fft=1024, n_mels=128, f_min=0.0, f_max=8000.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "128-Mel HTK W0 vs N_fft=256/400/512", f"W0={htk_first_width_hz:.2f} Hz < df_400={df_400_hz:.1f} Hz -> empty_256={empty_256}, empty_400={empty_400}, empty_512={empty_512}"))
            print(format_trace_step(2, "128-Mel Slaney W0 vs N_fft=256/400/512", f"W0={slaney_first_width_hz:.2f} Hz -> empty_256={slaney_empty_256} (df=62.5 Hz), empty_400={slaney_empty_400}, empty_512={slaney_empty_512}"))
            print(format_trace_step(3, "Zero-padding to N_fft=1024 & white-noise tilt", f"df_1024={df_1024_hz:.3f} Hz -> empty={empty_1024}/{slaney_empty_1024}, Slaney={cmp['slaney_white_noise_hi_lo_ratio']:.3f}x vs HTK={cmp['htk_white_noise_hi_lo_ratio']:.3f}x"))
        else:
            print(format_trace_step(1, "128-Mel HTK 首三角底宽 vs N_fft=256/400/512", f"W0={htk_first_width_hz:.2f} Hz < df_400={df_400_hz:.1f} Hz -> 空带(256)={empty_256}, 空带(400)={empty_400}, 空带(512)={empty_512}"))
            print(format_trace_step(2, "128-Mel Slaney 首三角底宽 vs N_fft=256/400/512", f"W0={slaney_first_width_hz:.2f} Hz -> 空带(256)={slaney_empty_256} (df=62.5 Hz), 空带(400)={slaney_empty_400}, 空带(512)={slaney_empty_512}"))
            print(format_trace_step(3, "零填充至 N_fft=1024 与白噪声平坦度", f"df_1024={df_1024_hz:.3f} Hz -> 空带={empty_1024}/{slaney_empty_1024}, Slaney={cmp['slaney_white_noise_hi_lo_ratio']:.3f}x vs HTK={cmp['htk_white_noise_hi_lo_ratio']:.3f}x"))
    return {
        "df_256_hz": df_256_hz,
        "df_400_hz": df_400_hz,
        "df_1024_hz": df_1024_hz,
        "low_band_step_hz": round(htk_first_width_hz, 4),
        "htk_low_step_hz": round(htk_low_step_hz, 4),
        "htk_first_width_hz": round(htk_first_width_hz, 4),
        "slaney_low_step_hz": round(slaney_low_step_hz, 4),
        "slaney_first_width_hz": round(slaney_first_width_hz, 4),
        "empty_filters_nfft256": empty_256,
        "df_512_hz": 16000.0 / 512,
        "empty_filters_nfft400": empty_400,
        "empty_filters_nfft512": empty_512,
        "empty_filters_nfft1024": empty_1024,
        "slaney_empty_nfft256": slaney_empty_256,
        "slaney_empty_nfft400": slaney_empty_400,
        "slaney_empty_nfft512": slaney_empty_512,
        "slaney_empty_nfft1024": slaney_empty_1024,
        "slaney_white_hi_lo_ratio": round(cmp["slaney_white_noise_hi_lo_ratio"], 3),
        "htk_white_hi_lo_ratio": round(cmp["htk_white_noise_hi_lo_ratio"], 3),
    }


def _run_e02_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-02: STFT WOLA / NOLA exact reconstruction & time-frequency resolution grid."""
    sig, _ = _toy_voiced_signal(fs=16000, n_frames=80)
    spec = stft_1d(sig, n_fft=400, hop_length=160)
    rec = istft_1d(spec, hop_length=160, length=sig.size)
    cola_err = float(np.max(np.abs(sig[400:-400] - rec[400:-400])))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "STFT complex spectrogram (n_fft=400, hop=160)", f"shape={spec.shape}", shape=spec.shape))
            print(format_trace_step(2, "Interior WOLA / NOLA max reconstruction error", cola_err))
            print(format_trace_step(3, "Frequency bin spacing df=16000/N_fft", "256->62.5 Hz, 512->31.25 Hz, 1024->15.625 Hz"))
        else:
            print(format_trace_step(1, "Hann STFT 复谱 (n_fft=400, hop=160)", f"shape={spec.shape}", shape=spec.shape))
            print(format_trace_step(2, "内部区 WOLA / NOLA 最大重建误差", cola_err))
            print(format_trace_step(3, "频率分辨率 df=16000/N_fft", "256->62.5 Hz, 512->31.25 Hz, 1024->15.625 Hz"))
    return {
        "spec_shape": list(spec.shape),
        "interior_cola_err": cola_err,
        "df_256_hz": round(16000.0 / 256, 2),
        "df_512_hz": round(16000.0 / 512, 2),
        "df_1024_hz": round(16000.0 / 1024, 2),
    }


def _run_e02_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-03: Orthonormal DCT-II & 39D MFCC decorrelation vs 40-bin Log-Mel."""
    sig, _ = _toy_voiced_signal(fs=16000, n_frames=80)
    c_mat = dct_ii_matrix(40, 40)
    ortho_err = float(np.max(np.abs(c_mat @ c_mat.T - np.eye(40))))
    lmel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    cep40 = c_mat @ lmel
    mfcc39 = extract_mfcc(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13, include_deltas=True)
    off_mel = offdiag_cov_ratio(lmel)
    off_dct = offdiag_cov_ratio(cep40)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "40x40 DCT-II orthonormality ||C C^T - I||_inf", ortho_err))
            print(format_trace_step(2, "39D MFCC+Delta+Delta2 tensor", f"shape={mfcc39.shape}", shape=mfcc39.shape))
            print(format_trace_step(3, "Off-diagonal covariance energy ratio", f"Log-Mel={off_mel:.4f} -> DCT-40={off_dct:.4f}"))
        else:
            print(format_trace_step(1, "40x40 DCT-II 正交误差 ||C C^T - I||_inf", ortho_err))
            print(format_trace_step(2, "39 维 MFCC+一阶/二阶差分张量", f"shape={mfcc39.shape}", shape=mfcc39.shape))
            print(format_trace_step(3, "非对角协方差能量占比 (去相关效应)", f"Log-Mel={off_mel:.4f} -> DCT-40={off_dct:.4f}"))
    return {
        "dct_ortho_err": ortho_err,
        "mfcc39_shape": list(mfcc39.shape),
        "mel_offdiag_cov_ratio": round(off_mel, 4),
        "dct40_offdiag_cov_ratio": round(off_dct, 4),
    }


def _run_e02_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-04: Frame energy, autocorrelation f0 pitch MAE, and 40-bin vs 8-bin Mel inversion LSD."""
    sig, f0_true = _toy_voiced_signal(fs=16000, n_frames=80)
    _, rms_db = frame_rms_energy(sig, win_length=400, hop_length=160)
    f0_est, voiced, _ = estimate_f0_autocorr(sig, sample_rate=16000, win_length=512, hop_length=160)
    centers = np.arange(f0_est.size) * 160 + 256
    f0_ref = f0_true[centers]
    f0_mae = float(np.mean(np.abs(f0_est[voiced] - f0_ref[voiced])))
    inv40 = mel_inversion_probe(sig, n_mels=40, n_iter=16, seed=2026)
    inv8 = mel_inversion_probe(sig, n_mels=8, n_iter=16, seed=2026)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Mean frame RMS energy", round(float(np.mean(rms_db)), 2), unit="dB"))
            print(format_trace_step(2, "Autocorrelation f0 tracker", f"voiced={float(np.mean(voiced))*100:.1f}%, MAE={f0_mae:.3f} Hz"))
            print(format_trace_step(3, "Griffin-Lim Mel inversion LSD", f"40-Mel={inv40['lsd_db']:.3f} dB vs 8-Mel={inv8['lsd_db']:.3f} dB"))
        else:
            print(format_trace_step(1, "帧均方根能量均值", round(float(np.mean(rms_db)), 2), unit="dB"))
            print(format_trace_step(2, "归一化自相关基频追踪", f"清浊音判定率={float(np.mean(voiced))*100:.1f}%, MAE={f0_mae:.3f} Hz"))
            print(format_trace_step(3, "Mel 伪逆 + Griffin-Lim 频谱失真 LSD", f"40通道={inv40['lsd_db']:.3f} dB vs 8通道={inv8['lsd_db']:.3f} dB"))
    return {
        "mean_rms_db": round(float(np.mean(rms_db)), 2),
        "voiced_ratio": round(float(np.mean(voiced)), 3),
        "f0_mae_hz": round(f0_mae, 3),
        "mel40_lsd_db": round(inv40["lsd_db"], 3),
        "mel8_lsd_db": round(inv8["lsd_db"], 3),
    }


def _run_e02_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-05: Qwen3.5-Omni AuT 4-stage Conv2D (k=3, s=2) 16x Mel downsampling stride & waveform RF."""
    from codes.chapters.ch02.core.receptive_field import mel_rf_to_waveform_samples
    aut4_layers_1d = [(3, 2, 1)] * 4
    aut4_t, aut4_f = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * 4, mode="centered")
    ch00_s, ch00_rf = conv1d_receptive_field(aut4_layers_1d)
    wav_rf_samples = mel_rf_to_waveform_samples(aut4_t.receptive_field, stft_win_samples=400, stft_hop_samples=160)
    wav_hop_samples = aut4_t.cum_stride * 160
    if trace:
        for i, (s, r) in enumerate(zip(aut4_t.layer_strides, aut4_t.layer_rfs), start=1):
            w_smp = mel_rf_to_waveform_samples(r, stft_win_samples=400, stft_hop_samples=160)
            lbl = f"Conv2D Stage {i}" if lang == "en" else f"第 {i} 级 Conv2D"
            print(format_trace_step(i, lbl, f"mel_stride={s}x ({100.0/s:.2f} Hz), mel_RF={r}f, wav_RF={w_smp} smp ({w_smp/16.0:.1f} ms)"))
    return {
        "mel_stride": aut4_t.cum_stride,
        "mel_rf_frames": aut4_t.receptive_field,
        "freq_rf_bins": aut4_f.receptive_field,
        "frame_rate_hz": round(100.0 / aut4_t.cum_stride, 4),
        "frame_hop_ms": round(wav_hop_samples / 16.0, 2),
        "rf_waveform_samples": wav_rf_samples,
        "rf_waveform_ms": round(wav_rf_samples / 16.0, 2),
        "overlap_ms": round((wav_rf_samples - wav_hop_samples) / 16.0, 2),
        "matches_ch00": (aut4_t.cum_stride == ch00_s and aut4_t.receptive_field == ch00_rf),
    }


def _run_e02_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-06: Whisper Encoder vs SenseVoice LFR (lfr_m=7, lfr_n=6)."""
    profiles = build_standard_frontend_profiles()
    wh = profiles["whisper"]
    sv = profiles["sensevoice_lfr"]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Whisper 2x Conv1D on 100 Hz Mel", f"rate={wh.frame_rate_hz} Hz, hop={wh.frame_hop_ms} ms, wav RF={wh.rf_waveform_ms} ms"))
            print(format_trace_step(2, "SenseVoice LFR (m=7, n=6)", f"rate={sv.frame_rate_hz:.4f} Hz, hop={sv.frame_hop_ms} ms, wav RF={sv.rf_waveform_ms} ms, dim={7*80}"))
        else:
            print(format_trace_step(1, "Whisper 编码器 (100 Hz Mel 接 2 层 Conv1D)", f"帧率={wh.frame_rate_hz} Hz, 步移={wh.frame_hop_ms} ms, 波形视野={wh.rf_waveform_ms} ms"))
            print(format_trace_step(2, "SenseVoice LFR (m=7, n=6)", f"帧率={sv.frame_rate_hz:.4f} Hz, 步移={sv.frame_hop_ms} ms, 波形视野={sv.rf_waveform_ms} ms, 维数={7*80}"))
    return {
        "whisper_hz": wh.frame_rate_hz,
        "whisper_rf_ms": wh.rf_waveform_ms,
        "sensevoice_hz": round(sv.frame_rate_hz, 4),
        "sensevoice_hop_ms": sv.frame_hop_ms,
        "sensevoice_rf_ms": sv.rf_waveform_ms,
        "sensevoice_lfr_dim": 7 * 80,
    }


def _run_e02_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-07: Qwen3-Omni AuT (3x Conv2D 8x) vs Voxtral Realtime (2L causal stem 65ms + 32L 15s attn + 4x MLP)."""
    profiles = build_standard_frontend_profiles()
    aut_t, aut_f = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * 3, mode="centered")
    aut = profiles["qwen3_omni_aut"]
    vox = profiles["voxtral_realtime"]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Qwen3-Omni AuT (3x Conv2D 8x)", f"rate={aut.frame_rate_hz} Hz, Mel RF=({aut_t.receptive_field}t x {aut_f.receptive_field}f), wav RF={aut.rf_waveform_ms} ms"))
            print(format_trace_step(2, "Voxtral Realtime (2L Causal Stem + 4x MLP)", f"rate={vox.frame_rate_hz} Hz, stem wav RF={vox.rf_waveform_ms} ms ({vox.rf_waveform_samples} smp), conv lookahead={vox.conv_lookahead_ms} ms"))
        else:
            print(format_trace_step(1, "Qwen3-Omni AuT (3x Conv2D 8 倍下采样)", f"帧率={aut.frame_rate_hz} Hz, Mel视野=({aut_t.receptive_field}时 x {aut_f.receptive_field}频), 波形视野={aut.rf_waveform_ms} ms"))
            print(format_trace_step(2, "Voxtral Realtime 2层因果Stem+4×帧拼接", f"接口帧率={vox.frame_rate_hz} Hz, Stem波形视野={vox.rf_waveform_ms} ms ({vox.rf_waveform_samples} 点), 卷积前瞻={vox.conv_lookahead_ms} ms"))
    return {
        "aut_hz": aut.frame_rate_hz,
        "aut_rf_mel_t": aut_t.receptive_field,
        "aut_rf_mel_f": aut_f.receptive_field,
        "aut_rf_wav_ms": aut.rf_waveform_ms,
        "voxtral_hz": vox.frame_rate_hz,
        "voxtral_stem_rf_mel_frames": vox.rf_frames_or_samples,
        "voxtral_rf_wav_samples": vox.rf_waveform_samples,
        "voxtral_rf_wav_ms": vox.rf_waveform_ms,
        "voxtral_lookahead_ms": vox.conv_lookahead_ms,
    }


def _run_e02_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-08: Causal vs Centered lookahead intervals & naive 50 Hz vs 12.5 Hz spectral distortion."""
    sig, _ = _toy_voiced_signal(fs=16000, n_frames=80)
    spec = stft_1d(sig, n_fft=400, hop_length=160)
    c_causal = analyze_conv1d_chain([(3, 2, 1), (3, 2, 1), (3, 2, 1)], mode="causal")
    c_center = analyze_conv1d_chain([(3, 2, 1), (3, 2, 1), (3, 2, 1)], mode="centered")
    mag = np.abs(spec)
    n8 = (mag.shape[1] // 8) * 8
    mag_c = mag[:, :n8]
    mag_50 = np.repeat(mag_c.reshape(mag.shape[0], -1, 2).mean(axis=2), 2, axis=1)
    mag_12 = np.repeat(mag_c.reshape(mag.shape[0], -1, 8).mean(axis=2), 8, axis=1)
    err_50 = float(np.linalg.norm(mag_c - mag_50) / np.linalg.norm(mag_c))
    err_12 = float(np.linalg.norm(mag_c - mag_12) / np.linalg.norm(mag_c))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Output frame t=2 input interval", f"causal={c_causal.input_interval(2)} (la={c_causal.right_lookahead}) vs centered={c_center.input_interval(2)} (la={c_center.right_lookahead})"))
            print(format_trace_step(2, "Naive temporal block-averaging spectral error", f"50 Hz={err_50:.4f} vs 12.5 Hz={err_12:.4f}"))
        else:
            print(format_trace_step(1, "输出帧 t=2 对应输入区间", f"因果={c_causal.input_interval(2)} (前瞻={c_causal.right_lookahead}) vs 居中={c_center.input_interval(2)} (前瞻={c_center.right_lookahead})"))
            print(format_trace_step(2, "朴素时间块平均相对幅度谱误差", f"50 Hz={err_50:.4f} vs 12.5 Hz={err_12:.4f}"))
    return {
        "causal_interval_t2": list(c_causal.input_interval(2)),
        "centered_interval_t2": list(c_center.input_interval(2)),
        "causal_lookahead_frames": c_causal.right_lookahead,
        "centered_lookahead_frames": c_center.right_lookahead,
        "rel_mag_err_50hz": round(err_50, 4),
        "rel_mag_err_12hz": round(err_12, 4),
    }


def _run_e02_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-09: Deterministic k-means monotonic inertia & 4-vowel purity."""
    sig, _ = _toy_voiced_signal(fs=16000, n_frames=80)
    lmel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    x_km = lmel.T  # (80, 40)
    true_vowel = np.repeat(np.arange(4), x_km.shape[0] // 4)
    km = kmeans_fit_deterministic(x_km, k=4, n_iters=25, seed=2026)
    hist = km["inertia_history"]
    monotone = all(hist[i + 1] <= hist[i] + 1e-9 for i in range(len(hist) - 1))
    purity = cluster_purity(km["assignments"], true_vowel)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Input Log-Mel frames for k-means++ (k=4)", x_km))
            print(format_trace_step(2, "Inertia trajectory", f"start={hist[0]:.2f} -> end={hist[-1]:.2f} in {len(hist)} steps (monotone={monotone})"))
            print(format_trace_step(3, "4-vowel cluster purity", round(purity, 4)))
        else:
            print(format_trace_step(1, "输入 k-means++ 的对数梅尔帧矩阵 (k=4)", x_km))
            print(format_trace_step(2, "平方惯量收敛轨迹", f"初始={hist[0]:.2f} -> 终态={hist[-1]:.2f}（共 {len(hist)} 步，单调下降={monotone}）"))
            print(format_trace_step(3, "四元音聚类纯度", round(purity, 4)))
    return {
        "n_steps": len(hist),
        "inertia_start": round(hist[0], 2),
        "inertia_end": round(hist[-1], 2),
        "monotone_nonincreasing": monotone,
        "vowel_purity": round(purity, 4),
    }


def _run_e02_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-10: wav2vec 2.0 masked contrastive InfoNCE & orthogonal degenerate limit."""
    ctx = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    neg = np.array([
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    ])
    loss_aligned, _ = wav2vec2_infonce_loss(ctx, pos, neg, temperature=0.1)
    ctx_orth = np.array([[0.0, 0.0, 0.0, 1.0]])
    pos_orth = np.array([[1.0, 0.0, 0.0, 0.0]])
    neg_orth = np.array([[[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]])
    loss_orth, _ = wav2vec2_infonce_loss(ctx_orth, pos_orth, neg_orth, temperature=0.1)
    limit_err = abs(loss_orth - math.log(4.0))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Aligned positive (sim=1, 3 orth negs, kappa=0.1)", round(loss_aligned, 6), unit="nats"))
            print(format_trace_step(2, "Orthogonal degenerate limit vs exact ln(4)", f"loss={loss_orth:.6f}, ln(4)={math.log(4.0):.6f}, err={limit_err:.2e}"))
        else:
            print(format_trace_step(1, "正样本对齐 InfoNCE (kappa=0.1, 3 负样本)", round(loss_aligned, 6), unit="nats"))
            print(format_trace_step(2, "全正交退化极限对比解析值 ln(4)", f"实测={loss_orth:.6f}, ln(4)={math.log(4.0):.6f}, 误差={limit_err:.2e}"))
    return {
        "aligned_loss_k01": round(loss_aligned, 6),
        "orth_loss": round(loss_orth, 6),
        "exact_ln4": round(math.log(4.0), 6),
        "limit_err": limit_err,
    }


def _run_e02_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-11: HuBERT masked CE & synthetic 3-layer acoustic->phoneme purity hierarchy."""
    rng = _rng_for_stage("E02-11")
    n_tok = 64
    phoneme_ids = np.repeat(np.arange(4), n_tok // 4)
    speaker_ids = np.tile(np.arange(4), n_tok // 4)
    ph_proto = np.eye(4)[phoneme_ids]
    sp_proto = np.eye(4)[speaker_ids]
    noise = 0.15 * rng.standard_normal((n_tok, 4))
    layer_early = 0.85 * sp_proto + 0.15 * ph_proto + noise
    layer_mid = 0.15 * sp_proto + 0.85 * ph_proto + noise
    layer_top = 0.35 * sp_proto + 0.65 * ph_proto + 0.25 * rng.standard_normal((n_tok, 4))
    assignments = [
        kmeans_fit_deterministic(layer, 4, seed=7)["assignments"]
        for layer in (layer_early, layer_mid, layer_top)
    ]
    p_early, p_mid, p_top = [cluster_purity(ids, phoneme_ids) for ids in assignments]
    speakers = [cluster_purity(ids, speaker_ids) for ids in assignments]
    hub_loss = hubert_masked_ce_loss(
        context=layer_mid,
        proj_w=np.eye(4),
        codebook=np.eye(4),
        target_clusters=phoneme_ids,
        mask=(np.arange(n_tok) % 2 == 0),
        temperature=0.1,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Phoneme purity inverted-U (early -> mid -> top)", [round(p_early, 4), round(p_mid, 4), round(p_top, 4)]))
            print(format_trace_step(2, "Speaker purity (early -> mid -> top)", speakers))
            print(format_trace_step(3, "HuBERT masked CE on mid layer (T=0.1)", round(hub_loss, 5), unit="nats"))
        else:
            print(format_trace_step(1, "音素聚类纯度倒 U 曲线 (浅层 -> 中层 -> 顶层)", [round(p_early, 4), round(p_mid, 4), round(p_top, 4)]))
            print(format_trace_step(2, "说话人纯度 (浅层 -> 中层 -> 顶层)", speakers))
            print(format_trace_step(3, "中层 HuBERT 掩码交叉熵 (T=0.1)", round(hub_loss, 5), unit="nats"))
    return {
        "hubert_masked_ce": round(hub_loss, 5),
        "phoneme_purity_early_mid_top": [round(p_early, 4), round(p_mid, 4), round(p_top, 4)],
        "speaker_purity_early_mid": [round(x, 4) for x in speakers[:2]],
        "speaker_purity_early_mid_top": speakers,
    }


def _run_e02_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-12: Adapter 1 (Frame-Stack MLP) & Adapter 2 (Strided Conv1D causality test)."""
    rng = _rng_for_stage("E02-12")
    h_in = rng.standard_normal((2, 100, 16))
    w1 = rng.standard_normal((4 * 16, 32)) * 0.1
    b1 = np.zeros(32)
    w2 = rng.standard_normal((32, 24)) * 0.1
    b2 = np.zeros(24)
    z_mlp = frame_stack_mlp_adapter(h_in, stack_factor=4, w1=w1, b1=b1, w2=w2, b2=b2)

    w_conv = rng.standard_normal((24, 16, 5)) * 0.1
    b_conv = np.zeros(24)
    z_causal_a = strided_conv1d_adapter(h_in, w_conv, b_conv, stride=4, causal=True)
    z_flushed = strided_conv1d_adapter(h_in, w_conv, b_conv, stride=4, causal=True, flush_tail=True)
    h_pert = h_in.copy()
    h_pert[:, 41:, :] += 10.0  # Perturb strictly after input index 40 (out step 10 uses <= 40)
    z_causal_b = strided_conv1d_adapter(h_pert, w_conv, b_conv, stride=4, causal=True)
    causal_leak = float(np.max(np.abs(z_causal_a[:, :11, :] - z_causal_b[:, :11, :])))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Frame-Stack MLP (r=4) output", f"shape={z_mlp.shape}", shape=z_mlp.shape))
            print(format_trace_step(2, "Causal Strided Conv1D (k=5, s=4) output", f"shape={z_causal_a.shape}, flush_tail=True: {z_flushed.shape}", shape=z_causal_a.shape))
            print(format_trace_step(3, "Future perturbation (+10 on t>=41) leak on out[:11]", causal_leak))
        else:
            print(format_trace_step(1, "帧堆叠 MLP (r=4) 输出", f"shape={z_mlp.shape}", shape=z_mlp.shape))
            print(format_trace_step(2, "严格因果步幅 Conv1D (k=5, s=4) 输出", f"shape={z_causal_a.shape}, flush_tail=True: {z_flushed.shape}", shape=z_causal_a.shape))
            print(format_trace_step(3, "未来扰动 (+10 @ t>=41) 向 out[:11] 的泄漏量", causal_leak))
    return {
        "mlp_out_shape": list(z_mlp.shape),
        "conv_out_shape": list(z_causal_a.shape),
        "conv_flushed_shape": list(z_flushed.shape),
        "causal_future_leak": causal_leak,
    }


def _run_e02_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-13: Adapter 3 (Window Q-Former SALMONN style: W=17, Nq=1)."""
    rng = _rng_for_stage("E02-13")
    h_qf = rng.standard_normal((1, 102, 16))
    q_bank = rng.standard_normal((1, 12)) * 0.2
    wk = rng.standard_normal((16, 12)) * 0.2
    wv = rng.standard_normal((16, 12)) * 0.2
    wo = rng.standard_normal((12, 24)) * 0.2
    z_qf, qf_w = window_qformer_adapter(h_qf, q_bank, wk, wv, wo, window_size=17)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Window Q-Former (102 frames, W=17, N_q=1)", f"shape={z_qf.shape}, compression={102/z_qf.shape[1]:.1f}x", shape=z_qf.shape))
            print(format_trace_step(2, "Window-0 cross-attention sum", round(float(np.sum(qf_w[0])), 6)))
        else:
            print(format_trace_step(1, "窗口 Q-Former (102 帧, W=17, N_q=1)", f"shape={z_qf.shape}, 压缩比={102/z_qf.shape[1]:.1f}x", shape=z_qf.shape))
            print(format_trace_step(2, "第 0 窗口交叉注意力权重和", round(float(np.sum(qf_w[0])), 6)))
    return {
        "input_frames": 102,
        "output_shape": list(z_qf.shape),
        "compression_ratio": round(102 / z_qf.shape[1], 2),
        "attn_sum_w0": round(float(np.sum(qf_w[0])), 6),
    }


def _run_e02_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-14: Adapter 4 (CIF / C-Former silence skipping & exact weight conservation)."""
    h_cif = np.arange(1, 11, dtype=np.float64)[:, None] * np.ones((1, 4))
    alphas = np.array([0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70])
    cif_res = cif_adapter(h_cif, w_proj=np.eye(4), alphas=alphas, beta=1.0)
    conserved = len(cif_res["fire_indices"]) * 1.0 + cif_res["residual_weight"]
    err = abs(conserved - cif_res["total_alpha"])
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Per-frame alphas (silence=0.05, speech=0.3..0.7)", alphas.tolist()))
            print(format_trace_step(2, "Emitted tokens & firing indices (beta=1.0)", f"n={len(cif_res['fire_indices'])}, fire_indices={cif_res['fire_indices']}, residual={cif_res['residual_weight']:.4f}"))
            print(format_trace_step(3, "Exact mass conservation |n*beta + rem - sum(alpha)|", err))
        else:
            print(format_trace_step(1, "逐帧权重 alphas (静音=0.05, 语音=0.3..0.7)", alphas.tolist()))
            print(format_trace_step(2, "发射 token 与触发帧下标 (beta=1.0)", f"发射数={len(cif_res['fire_indices'])}, 触发帧={cif_res['fire_indices']}, 剩余权重={cif_res['residual_weight']:.4f}"))
            print(format_trace_step(3, "精确权重守恒误差 |n*beta + rem - sum(alpha)|", err))
    return {
        "total_alpha": round(cif_res["total_alpha"], 4),
        "num_emitted": len(cif_res["fire_indices"]),
        "fire_indices": cif_res["fire_indices"],
        "residual_weight": round(cif_res["residual_weight"], 4),
        "conservation_err": err,
    }


def _run_e02_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-15: Adapter 5 (Gated Cross-Attention XATTN-Dense zero-init identity & active injection)."""
    rng = _rng_for_stage("E02-15")
    x_txt = rng.standard_normal((1, 8, 16))
    z_aud = rng.standard_normal((1, 25, 16))
    wq = rng.standard_normal((16, 16)) * 0.2
    wk_g = rng.standard_normal((16, 16)) * 0.2
    wv_g = rng.standard_normal((16, 16)) * 0.2
    wo_g = rng.standard_normal((16, 16)) * 0.2
    y_zero, _ = gated_cross_attention_adapter(x_txt, z_aud, wq, wk_g, wv_g, wo_g, gate_gamma=0.0)
    y_open, w_open = gated_cross_attention_adapter(x_txt, z_aud, wq, wk_g, wv_g, wo_g, gate_gamma=0.8)
    zero_diff = float(np.max(np.abs(y_zero - x_txt)))
    open_diff = float(np.max(np.abs(y_open - x_txt)))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Zero-init gate_gamma=0.0 (tanh=0) max |y - x_txt|", zero_diff))
            print(format_trace_step(2, "Active gate_gamma=0.8 (tanh=0.6640) max |y - x_txt|", round(open_diff, 5)))
            print(format_trace_step(3, "Cross-attention matrix (L_txt x T_aud)", f"shape={w_open.shape}", shape=w_open.shape))
        else:
            print(format_trace_step(1, "零初始化 gate_gamma=0.0 最大偏移 |y - x_txt|", zero_diff))
            print(format_trace_step(2, "开启门控 gate_gamma=0.8 (tanh=0.6640) 最大偏移", round(open_diff, 5)))
            print(format_trace_step(3, "交叉注意力权重矩阵 (L_txt x T_aud)", f"shape={w_open.shape}", shape=w_open.shape))
    return {
        "zero_gate_diff": zero_diff,
        "open_gate_diff": round(open_diff, 5),
        "attn_shape": list(w_open.shape),
    }


def _run_e02_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E02-16: Chapter 2 Capstone — 10-minute (600 s) audio across all 5 adapters."""
    cost_rows = compare_adapter_costs(duration_s=600.0, encoder_hz=50.0, text_tokens=128)
    raw_pairs = cost_rows[0]["attn_pairs"]
    mlp12_pairs = cost_rows[1]["attn_pairs"]
    xattn_pairs = cost_rows[-1]["attn_pairs"]
    if trace:
        for idx, row in enumerate(cost_rows, start=1):
            if lang == "en":
                print(
                    format_trace_step(
                        idx,
                        row["adapter"],
                        f"tokens={row['audio_tokens']:,} ({row['eff_hz']} Hz), pairs={row['attn_pairs']:,}, self_KV={row['self_kv_mib']} MiB",
                    )
                )
            else:
                print(
                    format_trace_step(
                        idx,
                        f"适配器 {row['adapter']}",
                        f"音频步数={row['audio_tokens']:,} ({row['eff_hz']} Hz), 注意力对={row['attn_pairs']:,}, 自注意力 KV={row['self_kv_mib']} MiB",
                    )
                )
    return {
        "raw_50hz_tokens": cost_rows[0]["audio_tokens"],
        "mlp_12hz_tokens": cost_rows[1]["audio_tokens"],
        "qformer_tokens": cost_rows[4]["audio_tokens"],
        "mlp12_vs_raw_attn_reduction": round(raw_pairs / mlp12_pairs, 2),
        "xattn_vs_raw_attn_reduction": round(raw_pairs / xattn_pairs, 1),
        "mlp12_kv_mib": cost_rows[1]["self_kv_mib"],
        "xattn_self_kv_mib": cost_rows[-1]["self_kv_mib"],
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (aligned 1:1 with Ch 02 §2.5.3 T1-T4 Roadmap)
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E02-01",
        tier=1,
        title_zh="128 通道 HTK/Slaney 梅尔滤波器组空带陷阱（N_fft=256/400/512）与 N_fft=1024 修复",
        title_en="128-Band HTK/Slaney Mel Empty-Filter Trap (N_fft=256/400/512) & N_fft=1024 Rescue",
        equations=("Eq. 2-1", "Eq. 2-2"),
        epistemic="exact",
        fn=_run_e02_01,
        section="§2.1.2",
        kernel="ch02/core/stft_mel.py",
        try_it_zh="调节通道数 n_mels（如从默认 128 改为 80 或 192），对比 HTK 与 Slaney 在 N_fft=256/400/512 下的空带数量及 N_fft=1024 修复效果。",
        try_it_en="Vary n_mels (e.g., 80 or 192 vs. default 128) to compare HTK and Slaney empty filters across N_fft=256/400/512 and N_fft=1024 rescue.",
    ),
    ExerciseSpec(
        id="E02-02",
        tier=1,
        title_zh="STFT 汉宁窗 WOLA 完美重建与频率分辨率网格",
        title_en="STFT Hann WOLA Perfect Reconstruction & Frequency Grid",
        equations=("Eq. 0-7", "Eq. 0-8"),
        epistemic="exact",
        fn=_run_e02_02,
        section="§2.1.1",
        kernel="ch02/core/stft_mel.py",
        try_it_zh="比较 N_fft=256/512/1024 下频点间隔 df 与时间窗长的时频测不准权衡。",
        try_it_en="Compare bin width df at N_fft=256/512/1024 against time-window duration.",
    ),
    ExerciseSpec(
        id="E02-03",
        tier=1,
        title_zh="正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证",
        title_en="Orthonormal Type-II DCT & 39D MFCC Covariance Decorrelation",
        equations=("§2.1.3",),
        epistemic="exact",
        fn=_run_e02_03,
        section="§2.1.3",
        kernel="ch02/core/stft_mel.py",
        try_it_zh="观察 DCT-II 将对数梅尔 0.85+ 的通道强相关大幅压低至倒谱域去相关状态。",
        try_it_en="Observe how DCT-II sharply reduces Log-Mel off-diagonal channel correlation.",
    ),
    ExerciseSpec(
        id="E02-04",
        tier=1,
        title_zh="帧能量、自相关基频追踪与 40/8 通道梅尔反演探针",
        title_en="Frame Energy, Autocorrelation f0 Tracking & 40/8-Band Mel Inversion",
        equations=("§2.1.3",),
        epistemic="exact",
        fn=_run_e02_04,
        section="§2.1.4",
        kernel="ch02/core/stft_mel.py",
        try_it_zh="配合试听 ch02_mel_40bin_inv.wav 与 ch02_mel_8bin_coarse.wav 对比 LSD 落差。",
        try_it_en="Listen to ch02_mel_40bin_inv.wav vs ch02_mel_8bin_coarse.wav alongside LSD.",
    ),
    ExerciseSpec(
        id="E02-05",
        tier=2,
        title_zh="Qwen3.5-Omni AuT 四级二维梅尔卷积 16× 下采样与波形感受野",
        title_en="Qwen3.5-Omni AuT 4-Stage 2D Mel Conv 16x Stride & Waveform Receptive Field",
        equations=("Eq. 2-5",),
        epistemic="exact",
        fn=_run_e02_05,
        section="§2.2.2",
        kernel="ch02/core/receptive_field.py",
        try_it_zh="改变二维卷积级数参数 n_stages（默认 4 级对应 31 帧梅尔视野 / 325.0 ms 波形视野），观察帧率与步移的指数变化。",
        try_it_en="Change n_stages (default 4 -> 31 Mel frames / 325.0 ms waveform RF) to observe how frame rate and hop scale exponentially.",
    ),
    ExerciseSpec(
        id="E02-06",
        tier=2,
        title_zh="Whisper 编码器与 SenseVoice LFR 前端的帧率及波形视野对比",
        title_en="Whisper Encoder vs. SenseVoice LFR Frame Rates & Waveform RF",
        equations=("Eq. 2-5",),
        epistemic="exact",
        fn=_run_e02_06,
        section="§2.2.2",
        kernel="ch02/core/receptive_field.py",
        try_it_zh="观察 SenseVoice 用零参数 LFR(m=7,n=6) 一步将 100 Hz 压到 16.67 Hz (560 维)。",
        try_it_en="See how parameter-free LFR(m=7,n=6) cuts 100 Hz Mel straight to 16.67 Hz (560D).",
    ),
    ExerciseSpec(
        id="E02-07",
        tier=2,
        title_zh="Qwen3-Omni AuT 二维下采样 vs. Voxtral Realtime 严格因果前端",
        title_en="Qwen3-Omni AuT 2D Downsampling vs. Voxtral Realtime Strict Causality",
        equations=("Eq. 2-4", "Eq. 2-5"),
        epistemic="exact",
        fn=_run_e02_07,
        section="§2.2.2",
        kernel="ch02/core/receptive_field.py",
        try_it_zh="对比两者同为 12.5 Hz，但 Voxtral 严格因果卷积前瞻为 0.0 ms。",
        try_it_en="Note both output 12.5 Hz, yet Voxtral keeps conv lookahead strictly at 0.0 ms.",
    ),
    ExerciseSpec(
        id="E02-08",
        tier=2,
        title_zh="因果与居中填充的输入区间差异及朴素时间下采样失真",
        title_en="Causal vs. Centered Input Spans & Naive Temporal Averaging Error",
        equations=("Eq. 2-4",),
        epistemic="exact",
        fn=_run_e02_08,
        section="§2.2.1",
        kernel="ch02/core/receptive_field.py",
        try_it_zh="试听 ch02_stride_50hz.wav vs ch02_stride_12hz.wav，感受 80 ms 块平均对爆发音的抹平。",
        try_it_en="Listen to ch02_stride_50hz.wav vs ch02_stride_12hz.wav to hear plosive smearing.",
    ),
    ExerciseSpec(
        id="E02-09",
        tier=3,
        title_zh="确定性 k-means++ 惯量单调下降与四元音聚类纯度",
        title_en="Deterministic k-means++ Inertia Monotonicity & Four-Vowel Purity",
        equations=("Eq. 2-6",),
        epistemic="exact",
        fn=_run_e02_09,
        section="§2.3.1",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="增大聚类数 k 到 8 或 16，观察惯量进一步下降而聚类纯度保持高位。",
        try_it_en="Raise k to 8 or 16 and watch inertia drop while vowel purity stays high.",
    ),
    ExerciseSpec(
        id="E02-10",
        tier=3,
        title_zh="wav2vec 2.0 掩码对比 InfoNCE 与正交退化极限",
        title_en="wav2vec 2.0 Masked Contrastive InfoNCE & Orthogonal Limit",
        equations=("Eq. 2-7",),
        epistemic="exact",
        fn=_run_e02_10,
        section="§2.3.2",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="将负样本数 N_neg 从 3 扩到 100，验证正交极限精确等于 ln(1 + N_neg)。",
        try_it_en="Increase N_neg from 3 to 100 and confirm orthogonal loss hits ln(1 + N_neg).",
    ),
    ExerciseSpec(
        id="E02-11",
        tier=3,
        title_zh="HuBERT 掩码交叉熵与浅、中、顶三层表征纯度演化",
        title_en="HuBERT Masked Cross-Entropy & Three-Layer Representation Hierarchy",
        equations=("Eq. 2-6", "Eq. 2-8"),
        epistemic="mechanistic_toy",
        fn=_run_e02_11,
        section="§2.3.2–2.3.4",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="观察浅层编码说话人、中层音素纯度达峰、顶层回落的典型倒 U 层级规律。",
        try_it_en="Observe early speaker dominance, mid-layer phoneme peak, and top-layer dip.",
    ),
    ExerciseSpec(
        id="E02-12",
        tier=4,
        title_zh="帧堆叠 MLP 与严格因果步幅 Conv1D 的未来泄漏测试",
        title_en="Frame-Stack MLP & Strictly Causal Strided Conv1D Leakage Test",
        equations=("Eq. 2-12",),
        epistemic="exact",
        fn=_run_e02_12,
        section="§2.4.1–2.4.2",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="将 causal=False 改为居中卷积，立即观察未来扰动向 out[:11] 泄漏非零误差。",
        try_it_en="Flip causal=False to watch future perturbation leak non-zero error into out[:11].",
    ),
    ExerciseSpec(
        id="E02-13",
        tier=4,
        title_zh="SALMONN 风格窗口 Q-Former 压缩比与注意力归一化",
        title_en="SALMONN-Style Window Q-Former Compression & Attention Normalization",
        equations=("Eq. 2-13",),
        epistemic="exact",
        fn=_run_e02_13,
        section="§2.4.3",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="把查询数 N_q 从 1 增到 2，观察输出序列加倍而压缩比从 17x 变为 8.5x。",
        try_it_en="Double N_q from 1 to 2 to trade 17x compression for 8.5x richer per-window capacity.",
    ),
    ExerciseSpec(
        id="E02-14",
        tier=4,
        title_zh="CIF 自适应静音跳过与权重精确守恒验证",
        title_en="CIF Adaptive Silence Skipping & Exact Weight Conservation",
        equations=("Eq. 2-14",),
        epistemic="exact",
        fn=_run_e02_14,
        section="§2.4.4",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="把阈值 beta 调小至 0.4，验证单帧连续发射仍严格满足 n*beta + rem == sum(alpha)。",
        try_it_en="Lower beta to 0.4 and confirm multi-fire frames still obey exact mass conservation.",
    ),
    ExerciseSpec(
        id="E02-15",
        tier=4,
        title_zh="门控交叉注意力 XATTN-Dense 的零初始化恒等性检验",
        title_en="Gated Cross-Attention XATTN-Dense Zero-Initialization Identity",
        equations=("Eq. 2-15",),
        epistemic="exact",
        fn=_run_e02_15,
        section="§2.4.5",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="确认 gate_gamma=0.0 时文本隐状态零扰动，保护冻结 LLM 初始零语音税。",
        try_it_en="Verify zero text drift at gate_gamma=0.0, protecting frozen LLM priors at step 0.",
    ),
    ExerciseSpec(
        id="E02-16",
        tier=4,
        title_zh="全章综合——10 分钟音频下五类适配器的算力与 KV 缓存总账",
        title_en="Chapter Capstone: 10-Minute Compute & KV-Cache Ledger Across 5 Adapters",
        equations=("Eq. 2-16",),
        epistemic="exact",
        fn=_run_e02_16,
        section="§2.4.5",
        kernel="ch02/core/ssl_kmeans_projector.py",
        try_it_zh="对比 4x 帧堆叠削减 15.6x 自注意力与 XATTN 将自注意力 KV 锁死在 16 MiB。",
        try_it_en="Compare 4x frame-stack (15.6x attn savings) vs XATTN locking self-KV at 16 MiB.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 2 CLI runner."""
    return ChapterCLI(
        chapter_id="ch02",
        title_zh="第 2 章 · 听觉前端、自监督表征与跨模态投影适配器",
        title_en="Chapter 2: Acoustic Front-Ends, SSL & Cross-Modal Projectors",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Execute E02-01..E02-16 deterministically on CPU and return numerical summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
