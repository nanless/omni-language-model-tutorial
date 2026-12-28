"""G06 (Ch03): Spectral Subtraction, Wiener Filtering & Oversubtraction Musical-Noise Diagnostics.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact MMSE Wiener gain ``G(xi) = xi / (1 + xi)`` (``xi=3 -> 0.75``, ``xi=1 -> 0.5``).
2. Generalized power spectral subtraction (Berouti) with oversubtraction factor ``alpha``
   and spectral floor ``beta``, plus musical-noise residual kurtosis / peak-to-mean
   diagnostics in noise-only frames.
3. Decision-Directed (Ephraim-Malah) Wiener speech enhancement suppressing musical noise
   while improving output SNR.
"""
from __future__ import annotations

import math
import numpy as np

from codes.kernels.g01_stft_cola_ola import istft, stft


def wiener_gain(xi: np.ndarray | float) -> np.ndarray | float:
    """Compute exact MMSE Wiener gain ``G(xi) = xi / (1 + xi)`` for ``xi >= 0``."""
    scalar = np.ndim(xi) == 0
    x = np.asarray(xi, dtype=np.float64)
    if np.any(x < 0.0) or not np.all(np.isfinite(x)):
        raise ValueError("a priori SNR xi must be finite and non-negative")
    gain = x / (1.0 + x)
    return float(gain) if scalar else gain


def _musical_noise_metrics(mag_sq: np.ndarray, noise_frame_count: int) -> dict:
    """Measure residual spectral spikiness (musical noise proxy) in noise-only frames."""
    n_nf = max(1, min(int(noise_frame_count), mag_sq.shape[1]))
    region = mag_sq[:, :n_nf]
    mean_val = float(np.mean(region))
    if mean_val <= 1e-18:
        return {"noise_peak_to_mean": 0.0, "noise_spectral_kurtosis": 0.0}
    max_val = float(np.max(region))
    centered = region - mean_val
    var = float(np.mean(centered * centered))
    kurt = float(np.mean(centered ** 4) / (var * var)) if var > 1e-30 else 0.0
    return {
        "noise_peak_to_mean": max_val / mean_val,
        "noise_spectral_kurtosis": kurt,
    }


def spectral_subtraction_enhance(
    noisy_signal: np.ndarray,
    noise_psd: np.ndarray | None = None,
    *,
    n_fft: int = 256,
    hop_length: int = 64,
    alpha: float = 1.0,
    beta: float = 0.02,
    noise_frames: int = 6,
) -> dict:
    """Enhance a noisy 1D waveform via generalized power spectral subtraction.

    Implements ``|S_hat|^2 = max(|Y|^2 - alpha * lambda_d, beta * lambda_d)``
    keeping the noisy phase, and returns both the enhanced waveform and
    musical-noise diagnostics.
    """
    y = np.asarray(noisy_signal, dtype=np.float64)
    if y.ndim != 1 or y.size < n_fft or not np.all(np.isfinite(y)):
        raise ValueError("noisy_signal must be finite 1D with len >= n_fft")
    if alpha < 0.0 or beta < 0.0:
        raise ValueError("alpha and beta must be non-negative")

    spec = stft(y, n_fft=n_fft, hop_length=hop_length, periodic=True, center=True)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    n_nf = max(1, min(int(noise_frames), spec.shape[1]))

    if noise_psd is None:
        lam_d = np.mean(power[:, :n_nf], axis=1, keepdims=True)
    else:
        lam_d = np.asarray(noise_psd, dtype=np.float64).reshape(-1, 1)
        if lam_d.shape[0] != spec.shape[0] or np.any(lam_d < 0.0):
            raise ValueError("noise_psd must match frequency bins and be non-negative")

    lam_d = np.maximum(lam_d, 1e-18)
    raw_sub = power - alpha * lam_d
    floor_val = beta * lam_d
    floor_hit_ratio = float(np.mean(raw_sub <= floor_val))
    clean_pow = np.maximum(raw_sub, floor_val)

    gain = np.sqrt(clean_pow / np.maximum(power, 1e-18))
    enhanced_spec = gain * spec
    enhanced = istft(enhanced_spec, hop_length=hop_length, length=y.size, periodic=True, center=True)
    diag = _musical_noise_metrics(clean_pow, n_nf)

    return {
        "enhanced": enhanced,
        "gain": gain,
        "floor_hit_ratio": floor_hit_ratio,
        "noise_peak_to_mean": float(diag["noise_peak_to_mean"]),
        "noise_spectral_kurtosis": float(diag["noise_spectral_kurtosis"]),
    }


def wiener_enhance_signal(
    noisy_signal: np.ndarray,
    noise_psd: np.ndarray | None = None,
    *,
    n_fft: int = 256,
    hop_length: int = 64,
    dd_alpha: float = 0.92,
    xi_min: float = 1e-4,
    gain_floor: float = 0.05,
    noise_frames: int = 6,
) -> dict:
    """Enhance a noisy 1D waveform via Decision-Directed (Ephraim-Malah) Wiener filtering."""
    y = np.asarray(noisy_signal, dtype=np.float64)
    if y.ndim != 1 or y.size < n_fft or not np.all(np.isfinite(y)):
        raise ValueError("noisy_signal must be finite 1D with len >= n_fft")
    if not (0.0 <= dd_alpha < 1.0) or xi_min <= 0.0 or not (0.0 <= gain_floor <= 1.0):
        raise ValueError("invalid DD Wiener parameters")

    spec = stft(y, n_fft=n_fft, hop_length=hop_length, periodic=True, center=True)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    n_bins, n_frames = power.shape
    n_nf = max(1, min(int(noise_frames), n_frames))

    if noise_psd is None:
        lam_d = np.mean(power[:, :n_nf], axis=1)
    else:
        lam_d = np.asarray(noise_psd, dtype=np.float64).reshape(-1)
        if lam_d.shape[0] != n_bins or np.any(lam_d < 0.0):
            raise ValueError("noise_psd must match frequency bins and be non-negative")

    lam_d = np.maximum(lam_d, 1e-18)
    gains = np.empty((n_bins, n_frames), dtype=np.float64)
    clean_pow = np.empty((n_bins, n_frames), dtype=np.float64)

    prev_clean_pow = np.zeros(n_bins, dtype=np.float64)
    for ell in range(n_frames):
        gamma = power[:, ell] / lam_d
        inst_xi = np.maximum(gamma - 1.0, 0.0)
        if ell == 0:
            xi = np.maximum(inst_xi, xi_min)
        else:
            xi = np.maximum(dd_alpha * (prev_clean_pow / lam_d) + (1.0 - dd_alpha) * inst_xi, xi_min)
        g = np.maximum(wiener_gain(xi), gain_floor)
        gains[:, ell] = g
        prev_clean_pow = (g * g) * power[:, ell]
        clean_pow[:, ell] = prev_clean_pow

    enhanced_spec = gains * spec
    enhanced = istft(enhanced_spec, hop_length=hop_length, length=y.size, periodic=True, center=True)
    diag = _musical_noise_metrics(clean_pow, n_nf)

    return {
        "enhanced": enhanced,
        "gain": gains,
        "noise_peak_to_mean": float(diag["noise_peak_to_mean"]),
        "noise_spectral_kurtosis": float(diag["noise_spectral_kurtosis"]),
    }


def _snr_db(clean: np.ndarray, est: np.ndarray) -> float:
    sig_p = float(np.mean(clean * clean))
    err_p = float(np.mean((clean - est) ** 2))
    return 10.0 * math.log10(sig_p / max(err_p, 1e-18))


def run_demo() -> dict:
    """Run deterministic G06 Wiener & oversubtraction musical-noise diagnostics."""
    g_xi3 = float(wiener_gain(3.0))
    g_xi1 = float(wiener_gain(1.0))

    rng = np.random.default_rng(202606)
    sr = 16000
    n_total = 2048
    t = np.arange(n_total, dtype=np.float64) / sr
    clean = np.zeros(n_total, dtype=np.float64)
    # Leading 640 samples (~10 frames at hop=64) are noise-only for PSD estimation & musical noise probe.
    speech_sl = slice(640, 1792)
    ts = t[speech_sl]
    clean[speech_sl] = (
        0.55 * np.sin(2.0 * np.pi * 320.0 * ts)
        + 0.35 * np.sin(2.0 * np.pi * 960.0 * ts)
        + 0.20 * np.sin(2.0 * np.pi * 1600.0 * ts)
    )
    noise = 0.14 * rng.standard_normal(n_total)
    noisy = clean + noise

    in_snr = _snr_db(clean[speech_sl], noisy[speech_sl])
    over_sub = spectral_subtraction_enhance(noisy, n_fft=256, hop_length=64, alpha=3.0, beta=0.0, noise_frames=8)
    mild_sub = spectral_subtraction_enhance(noisy, n_fft=256, hop_length=64, alpha=1.2, beta=0.02, noise_frames=8)
    dd_wien = wiener_enhance_signal(noisy, n_fft=256, hop_length=64, dd_alpha=0.92, gain_floor=0.05, noise_frames=8)

    return {
        "kernel_id": "G06",
        "wiener_gain_xi3": round(g_xi3, 12),
        "wiener_gain_xi1": round(g_xi1, 12),
        "input_snr_db": round(in_snr, 4),
        "oversub_snr_db": round(_snr_db(clean[speech_sl], over_sub["enhanced"][speech_sl]), 4),
        "mild_sub_snr_db": round(_snr_db(clean[speech_sl], mild_sub["enhanced"][speech_sl]), 4),
        "wiener_snr_db": round(_snr_db(clean[speech_sl], dd_wien["enhanced"][speech_sl]), 4),
        "oversub_noise_kurtosis": round(over_sub["noise_spectral_kurtosis"], 4),
        "wiener_noise_kurtosis": round(dd_wien["noise_spectral_kurtosis"], 4),
        "oversub_floor_hit_ratio": round(over_sub["floor_hit_ratio"], 4),
    }


__all__ = [
    "wiener_gain",
    "spectral_subtraction_enhance",
    "wiener_enhance_signal",
    "run_demo",
]
