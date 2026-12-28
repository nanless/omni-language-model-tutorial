"""G01 (Ch02): STFT/ISTFT & Periodic vs Symmetric Squared-Hann COLA Diagnostics.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact periodic (DFT-even) vs symmetric Hann windows.
2. Squared-window (WOLA) and linear-window (OLA) overlap-add envelopes,
   comparing ``(N=4, H=1)``, ``(N=4, H=2)``, and ``(N=16, H=4)``.
3. Vectorized real STFT and WOLA-normalized ISTFT with machine-precision
   perfect reconstruction whenever NOLA holds.
"""
from __future__ import annotations

import numpy as np


def _hann_window(win_length: int, *, periodic: bool = True) -> np.ndarray:
    """Return a periodic (DFT-even) or symmetric Hann window of length ``win_length``."""
    if win_length < 2:
        raise ValueError("win_length must be >= 2")
    denom = float(win_length if periodic else (win_length - 1))
    n = np.arange(win_length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def cola_envelope(
    win_length: int,
    hop_length: int,
    n_frames: int = 8,
    *,
    periodic: bool = True,
    power: int = 2,
) -> dict:
    """Compute overlap-add window sum envelope and steady-state COLA diagnostics.

    Parameters
    ----------
    win_length : int
        Window length ``N >= 2``.
    hop_length : int
        Frame hop ``H >= 1``.
    n_frames : int
        Number of shifted frames to overlap (must cover steady state).
    periodic : bool
        If True use periodic Hann (denominator ``N``); else symmetric (``N - 1``).
    power : int
        Window exponent: ``2`` for WOLA (analysis * synthesis), ``1`` for OLA.

    Returns
    -------
    dict
        Contains ``envelope``, ``steady_slice``, ``steady_min``, ``steady_max``,
        ``steady_mean``, ``ripple``, ``is_cola``, and ``is_nola``.
    """
    if win_length < 2 or hop_length < 1:
        raise ValueError("require win_length >= 2 and hop_length >= 1")
    if power < 1:
        raise ValueError("power must be >= 1")
    min_frames = max(2, int(np.ceil(win_length / hop_length)) + 2)
    frames = max(int(n_frames), min_frames)

    win = _hann_window(win_length, periodic=periodic)
    win_p = win ** power
    total_len = win_length + (frames - 1) * hop_length
    env = np.zeros(total_len, dtype=np.float64)
    for ell in range(frames):
        start = ell * hop_length
        env[start : start + win_length] += win_p

    # Steady-state interior: every sample overlaps the full periodic set of frames.
    steady_start = win_length - 1
    steady_end = (frames - 1) * hop_length + 1
    steady = env[steady_start:steady_end]

    s_min = float(np.min(steady))
    s_max = float(np.max(steady))
    s_mean = float(np.mean(steady))
    ripple = s_max - s_min
    return {
        "win_length": int(win_length),
        "hop_length": int(hop_length),
        "periodic": bool(periodic),
        "power": int(power),
        "envelope": env,
        "steady_slice": steady,
        "steady_min": s_min,
        "steady_max": s_max,
        "steady_mean": s_mean,
        "ripple": float(ripple),
        "is_cola": bool(ripple <= 1e-12),
        "is_nola": bool(s_min > 1e-12),
    }


def stft(
    signal: np.ndarray,
    n_fft: int = 256,
    hop_length: int = 64,
    win_length: int | None = None,
    *,
    periodic: bool = True,
    center: bool = True,
) -> np.ndarray:
    """Compute single-channel real STFT of shape ``(n_fft // 2 + 1, n_frames)``."""
    raw = np.asarray(signal)
    if raw.ndim != 1 or np.iscomplexobj(raw):
        raise ValueError("signal must be a 1D real array")
    x = np.asarray(raw, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("signal must be non-empty and finite")

    wl = n_fft if win_length is None else int(win_length)
    if n_fft < 2 or hop_length < 1 or wl < 2 or wl > n_fft:
        raise ValueError("require n_fft >= 2, hop_length >= 1, 2 <= win_length <= n_fft")

    if center:
        pad = n_fft // 2
        x_proc = np.pad(x, (pad, pad), mode="constant", constant_values=0.0)
    else:
        x_proc = x

    if x_proc.size < wl:
        raise ValueError("signal shorter than win_length")

    n_frames = 1 + (x_proc.size - wl) // hop_length
    win = _hann_window(wl, periodic=periodic)

    # Vectorized framing via strided view
    idx = np.arange(wl, dtype=np.intp)[None, :] + (np.arange(n_frames, dtype=np.intp) * hop_length)[:, None]
    frames = np.zeros((n_frames, n_fft), dtype=np.float64)
    frames[:, :wl] = x_proc[idx] * win[None, :]
    return np.fft.rfft(frames, n=n_fft, axis=1).T


def istft(
    spec: np.ndarray,
    hop_length: int = 64,
    win_length: int | None = None,
    length: int | None = None,
    *,
    periodic: bool = True,
    center: bool = True,
) -> np.ndarray:
    """Compute WOLA-normalized inverse real STFT from ``(n_bins, n_frames)``."""
    s = np.asarray(spec, dtype=np.complex128)
    if s.ndim != 2 or not np.all(np.isfinite(s)):
        raise ValueError("spec must be a finite 2D complex array")

    n_bins, n_frames = s.shape
    n_fft = (n_bins - 1) * 2
    wl = n_fft if win_length is None else int(win_length)
    if n_fft < 2 or n_frames < 1 or hop_length < 1 or wl < 2 or wl > n_fft:
        raise ValueError("invalid STFT dimensions or hop/window parameters")

    win = _hann_window(wl, periodic=periodic)
    win_sq = win * win
    time_frames = np.fft.irfft(s.T, n=n_fft, axis=1)[:, :wl]

    out_len = wl + (n_frames - 1) * hop_length
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    for ell in range(n_frames):
        start = ell * hop_length
        y[start : start + wl] += time_frames[ell] * win
        wsum[start : start + wl] += win_sq

    if center:
        pad = n_fft // 2
        end = out_len - pad if length is None else (pad + int(length))
        if end > out_len:
            raise ValueError("requested length exceeds reconstructed buffer")
        y_crop = y[pad:end]
        w_crop = wsum[pad:end]
    else:
        end = out_len if length is None else min(int(length), out_len)
        y_crop = y[:end]
        w_crop = wsum[:end]

    nonzero = w_crop > 1e-12
    out = np.zeros_like(y_crop)
    out[nonzero] = y_crop[nonzero] / w_crop[nonzero]
    return out


def run_demo() -> dict:
    """Run deterministic G01 COLA/WOLA diagnostics and STFT/ISTFT reconstruction."""
    c_n4_h1_per = cola_envelope(4, 1, n_frames=10, periodic=True, power=2)
    c_n4_h2_per = cola_envelope(4, 2, n_frames=10, periodic=True, power=2)
    c_n4_h2_lin = cola_envelope(4, 2, n_frames=10, periodic=True, power=1)
    c_n4_h1_sym = cola_envelope(4, 1, n_frames=10, periodic=False, power=2)
    c_n16_h4_per = cola_envelope(16, 4, n_frames=10, periodic=True, power=2)
    c_n16_h4_sym = cola_envelope(16, 4, n_frames=10, periodic=False, power=2)

    rng = np.random.default_rng(202601)
    x = rng.standard_normal(512)
    spec_16 = stft(x, n_fft=16, hop_length=4, periodic=True, center=True)
    x_hat_16 = istft(spec_16, hop_length=4, length=x.size, periodic=True, center=True)
    max_err_16 = float(np.max(np.abs(x - x_hat_16)))

    spec_256 = stft(x, n_fft=256, hop_length=64, periodic=True, center=True)
    x_hat_256 = istft(spec_256, hop_length=64, length=x.size, periodic=True, center=True)
    max_err_256 = float(np.max(np.abs(x - x_hat_256)))

    return {
        "kernel_id": "G01",
        "n4_h1_periodic_sq_mean": round(c_n4_h1_per["steady_mean"], 12),
        "n4_h1_periodic_sq_ripple": c_n4_h1_per["ripple"],
        "n4_h1_periodic_sq_is_cola": c_n4_h1_per["is_cola"],
        "n4_h2_periodic_sq_min": round(c_n4_h2_per["steady_min"], 12),
        "n4_h2_periodic_sq_max": round(c_n4_h2_per["steady_max"], 12),
        "n4_h2_periodic_sq_ripple": round(c_n4_h2_per["ripple"], 12),
        "n4_h2_periodic_sq_is_cola": c_n4_h2_per["is_cola"],
        "n4_h2_periodic_lin_is_cola": c_n4_h2_lin["is_cola"],
        "n4_h1_symmetric_sq_mean": round(c_n4_h1_sym["steady_mean"], 12),
        "n16_h4_periodic_sq_mean": round(c_n16_h4_per["steady_mean"], 12),
        "n16_h4_periodic_sq_ripple": c_n16_h4_per["ripple"],
        "n16_h4_periodic_sq_is_cola": c_n16_h4_per["is_cola"],
        "n16_h4_symmetric_sq_ripple": round(c_n16_h4_sym["ripple"], 6),
        "n16_h4_symmetric_sq_is_cola": c_n16_h4_sym["is_cola"],
        "recon_max_abs_err_n16_h4": max_err_16,
        "recon_max_abs_err_n256_h64": max_err_256,
    }


__all__ = ["stft", "istft", "cola_envelope", "run_demo"]
