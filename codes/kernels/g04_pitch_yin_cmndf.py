"""G04 (Ch02): YIN Pitch (f0) Estimation & CMNDF Valley Search.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact difference function ``d[k_lag]`` and Cumulative Mean Normalized
   Difference Function (CMNDF) ``d'[k_lag]`` using ``k_lag`` exclusively
   to prevent naming collision with continuous flow-matching time.
2. Safe bounded ``while`` valley descent guarded by ``k_max`` against infinite
   loops or out-of-bounds access.
3. Three-point parabolic interpolation achieving ``< 0.5 Hz`` accuracy on
   synthetic 125 Hz and 200 Hz multi-harmonic voiced frames.
"""
from __future__ import annotations

import numpy as np


def yin_cmndf(
    frame: np.ndarray,
    k_max: int | None = None,
    *,
    window_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute YIN difference function ``d[k_lag]`` and CMNDF ``d'[k_lag]``.

    Parameters
    ----------
    frame : np.ndarray
        1D real audio frame of length ``L``.
    k_max : int | None
        Maximum lag ``k_lag`` to evaluate (inclusive). Defaults to ``L // 2``.
    window_size : int | None
        Integration window ``W`` satisfying ``W + k_max <= L``. Defaults to ``L - k_max``.

    Returns
    -------
    diff : np.ndarray
        Difference function ``d[0..k_max]`` of shape ``(k_max + 1,)``.
    cmndf : np.ndarray
        Cumulative mean normalized difference ``d'[0..k_max]`` with ``d'[0] = 1.0``.
    """
    x = np.asarray(frame, dtype=np.float64)
    if x.ndim != 1 or x.size < 4 or not np.all(np.isfinite(x)):
        raise ValueError("frame must be a finite 1D array with length >= 4")

    n_len = x.size
    lag_limit = (n_len // 2) if k_max is None else int(k_max)
    if lag_limit < 1 or lag_limit >= n_len:
        raise ValueError("require 1 <= k_max < len(frame)")

    w_len = (n_len - lag_limit) if window_size is None else int(window_size)
    if w_len < 1 or (w_len + lag_limit) > n_len:
        raise ValueError("require 1 <= window_size <= len(frame) - k_max")

    # Fast exact O(L log L) difference function via prefix energy + FFT cross-correlation,
    # with clean zero clamping when a periodic waveform yields exact cancellation.
    x0 = x[:w_len]
    sq = x * x
    csum_sq = np.concatenate(([0.0], np.cumsum(sq)))
    lags = np.arange(lag_limit + 1, dtype=np.intp)
    e0 = csum_sq[w_len]
    ek = csum_sq[lags + w_len] - csum_sq[lags]

    # Cross-correlation sum_{j=0}^{W-1} x[j] * x[j + k_lag] via zero-padded real FFT.
    fft_n = 1 << int(np.ceil(np.log2(n_len + w_len)))
    fx = np.fft.rfft(x, n=fft_n)
    fx0 = np.fft.rfft(x0, n=fft_n)
    r_corr = np.fft.irfft(fx * np.conj(fx0), n=fft_n)[: lag_limit + 1]

    diff = e0 + ek - 2.0 * r_corr
    diff[0] = 0.0
    # Clamp sub-epsilon floating-point rounding residuals around exact periodic zeros.
    tol = 1e-12 * max(float(e0), 1.0)
    diff = np.where(diff <= tol, 0.0, diff)

    cmndf = np.ones(lag_limit + 1, dtype=np.float64)
    if lag_limit >= 1:
        running_sum = np.cumsum(diff[1:])
        k_idx = np.arange(1, lag_limit + 1, dtype=np.float64)
        mean_so_far = running_sum / k_idx
        nonzero = mean_so_far > 0.0
        cmndf_tail = np.ones(lag_limit, dtype=np.float64)
        cmndf_tail[nonzero] = diff[1:][nonzero] / mean_so_far[nonzero]
        cmndf[1:] = cmndf_tail

    return diff, cmndf


def estimate_f0_yin(
    frame: np.ndarray,
    sample_rate: float = 16000.0,
    *,
    f_min: float = 60.0,
    f_max: float = 500.0,
    threshold: float = 0.10,
    cmndf_override: np.ndarray | None = None,
) -> dict:
    """Estimate fundamental frequency ``f0`` using YIN CMNDF bounded valley search.

    Parameters
    ----------
    frame : np.ndarray
        1D real audio frame.
    sample_rate : float
        Sampling rate in Hz.
    f_min, f_max : float
        Search pitch bounds in Hz (``0 < f_min < f_max <= sample_rate / 2``).
    threshold : float
        Absolute CMNDF threshold for selecting the first pitch valley.
    cmndf_override : np.ndarray | None
        Optional precomputed CMNDF array (useful for testing boundary safety).
    """
    if sample_rate <= 0.0 or not (0.0 < f_min < f_max <= sample_rate / 2.0):
        raise ValueError("require 0 < f_min < f_max <= sample_rate / 2")

    k_min = max(2, int(np.floor(sample_rate / f_max)))
    if cmndf_override is not None:
        cmndf = np.asarray(cmndf_override, dtype=np.float64)
        if cmndf.ndim != 1 or cmndf.size <= k_min or not np.all(np.isfinite(cmndf)):
            raise ValueError("cmndf_override must be finite 1D with len > k_min")
        k_max = min(cmndf.size - 1, int(np.ceil(sample_rate / f_min)))
        diff = None
    else:
        x = np.asarray(frame, dtype=np.float64)
        k_max = min(x.size // 2, int(np.ceil(sample_rate / f_min)))
        if k_max <= k_min:
            raise ValueError("frame too short for requested f_min/f_max range")
        diff, cmndf = yin_cmndf(x, k_max=k_max)

    # Bounded first-below-threshold valley search (guarded by k_max against infinite loops).
    k_lag = -1
    for cand in range(k_min, k_max + 1):
        if cmndf[cand] < threshold:
            k_lag = cand
            while k_lag + 1 <= k_max and cmndf[k_lag + 1] < cmndf[k_lag]:
                k_lag += 1
            break

    voiced = k_lag != -1
    if not voiced:
        k_lag = int(k_min + np.argmin(cmndf[k_min : k_max + 1]))

    # Three-point parabolic refinement when valley is strictly interior.
    k_lag_refined = float(k_lag)
    if k_min < k_lag < k_max:
        y_prev = float(cmndf[k_lag - 1])
        y_curr = float(cmndf[k_lag])
        y_next = float(cmndf[k_lag + 1])
        denom = y_prev - 2.0 * y_curr + y_next
        if denom > 1e-15:
            delta = 0.5 * (y_prev - y_next) / denom
            delta = float(np.clip(delta, -0.5, 0.5))
            k_lag_refined = float(k_lag) + delta

    f0_hz = float(sample_rate / k_lag_refined) if k_lag_refined > 0.0 else 0.0
    return {
        "k_min": int(k_min),
        "k_max": int(k_max),
        "k_lag_int": int(k_lag),
        "k_lag_refined": float(k_lag_refined),
        "cmndf_min": float(cmndf[k_lag]),
        "voiced": bool(voiced),
        "f0_hz": float(f0_hz),
        "has_diff": diff is not None,
    }


def _synth_harmonic_frame(f0_hz: float, sample_rate: float = 16000.0, n_samples: int = 1024) -> np.ndarray:
    """Synthesize a deterministic multi-harmonic voiced frame."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    return (
        1.00 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.60 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t + 0.4)
        + 0.35 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t + 1.1)
        + 0.20 * np.sin(2.0 * np.pi * 4.0 * f0_hz * t + 2.0)
    )


def run_demo() -> dict:
    """Run deterministic G04 square-wave & 125/200 Hz harmonic YIN pitch demo."""
    sq_wave = np.tile(np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64), 8)
    sq_diff, sq_cmndf = yin_cmndf(sq_wave, k_max=12)

    frame_125 = _synth_harmonic_frame(125.0, sample_rate=16000.0, n_samples=1024)
    frame_200 = _synth_harmonic_frame(200.0, sample_rate=16000.0, n_samples=1024)
    est_125 = estimate_f0_yin(frame_125, sample_rate=16000.0)
    est_200 = estimate_f0_yin(frame_200, sample_rate=16000.0)

    return {
        "kernel_id": "G04",
        "square_p4_d_at_4": float(sq_diff[4]),
        "square_p4_cmndf_at_4": float(sq_cmndf[4]),
        "square_p4_cmndf_at_0": float(sq_cmndf[0]),
        "est_125hz_f0": round(est_125["f0_hz"], 6),
        "est_125hz_abs_err_hz": round(abs(est_125["f0_hz"] - 125.0), 6),
        "est_200hz_f0": round(est_200["f0_hz"], 6),
        "est_200hz_abs_err_hz": round(abs(est_200["f0_hz"] - 200.0), 6),
    }


__all__ = ["yin_cmndf", "estimate_f0_yin", "run_demo"]
