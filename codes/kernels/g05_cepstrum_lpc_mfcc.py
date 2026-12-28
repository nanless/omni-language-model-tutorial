"""G05 (Ch02): Real Cepstrum, Levinson-Durbin LPC & Orthonormal DCT-II MFCC.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Levinson-Durbin O(p^2) Toeplitz recursion for Yule-Walker AR/LPC modeling
   (verifying 1st-order AR ``r = [4, 2] -> a1 = -0.5, E1 = 3.0``).
2. Orthonormal Type-II DCT basis matrix satisfying ``D @ D.T == I`` to machine
   precision.
3. Real cepstrum via inverse RFFT of log magnitude spectrum (for pitch/formant
   homomorphic deconvolution).
4. Pure-NumPy MFCC extraction and covariance decorrelation check.
"""
from __future__ import annotations

import math
import numpy as np

from codes.kernels.g01_stft_cola_ola import stft
from codes.kernels.g02_mel_filterbank_diag import build_mel_filterbank


def levinson_durbin(r: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve order-``p`` Yule-Walker equations via Levinson-Durbin recursion.

    Solves ``sum_{k=1..p} a_k r[|m - k|] = -r[m]`` for ``m = 1..p``, returning
    the monic prediction-error filter ``a = [1.0, a_1, ..., a_p]``, reflection
    (PARCOR) coefficients ``k_refl = [k_1, ..., k_p]``, and final prediction
    error energy ``E_p``.
    """
    acf = np.asarray(r, dtype=np.float64)
    if acf.ndim != 1 or not np.all(np.isfinite(acf)):
        raise ValueError("r must be a finite 1D autocorrelation array")
    if order < 1 or acf.size < order + 1:
        raise ValueError("require order >= 1 and len(r) >= order + 1")
    if acf[0] <= 0.0:
        raise ValueError("r[0] must be strictly positive")

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    k_refl = np.zeros(order, dtype=np.float64)
    err = float(acf[0])

    for m in range(1, order + 1):
        # Prediction residual numerator: r[m] + sum_{j=1}^{m-1} a_j * r[m - j]
        acc = float(acf[m])
        if m > 1:
            acc += float(np.dot(a[1:m], acf[m - 1 : 0 : -1]))
        km = -acc / err
        if abs(km) >= 1.0 + 1e-12:
            raise ValueError("autocorrelation sequence is not positive-definite")
        k_refl[m - 1] = km

        a_prev = a[1:m].copy()
        a[1:m] = a_prev + km * a_prev[::-1]
        a[m] = km
        err = err * (1.0 - km * km)
        if err <= 0.0:
            raise ValueError("non-positive prediction error encountered during recursion")

    return a, k_refl, float(err)


def ortho_dct2_matrix(n_out: int, n_in: int | None = None) -> np.ndarray:
    """Construct orthonormal Type-II DCT matrix ``D`` of shape ``(n_out, n_in)``.

    Satisfies ``D @ D.T == I_{n_out}`` (and ``D.T @ D == I`` when square).
    """
    m = n_out if n_in is None else int(n_in)
    if n_out < 1 or m < 1 or n_out > m:
        raise ValueError("require 1 <= n_out <= n_in")
    c = np.arange(n_out, dtype=np.float64)[:, None]
    b = np.arange(m, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * c * (2.0 * b + 1.0) / (2.0 * m))
    scale = np.full((n_out, 1), math.sqrt(2.0 / m), dtype=np.float64)
    scale[0, 0] = math.sqrt(1.0 / m)
    return scale * mat


def real_cepstrum(
    frame: np.ndarray,
    n_fft: int | None = None,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute real cepstrum ``c[q] = IRFFT(log(max(|RFFT(x)|, eps)))``."""
    x = np.asarray(frame, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("frame must be a finite 1D array of length >= 2")
    n = x.size if n_fft is None else int(n_fft)
    if n < x.size or n % 2 != 0:
        raise ValueError("n_fft must be an even integer >= len(frame)")
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive")

    mag = np.abs(np.fft.rfft(x, n=n))
    log_mag = np.log(np.maximum(mag, eps))
    return np.fft.irfft(log_mag, n=n)


def compute_mfcc(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
    n_mfcc: int = 13,
    *,
    scale: str = "slaney",
    eps: float = 1e-10,
) -> np.ndarray:
    """Compute static MFCC matrix of shape ``(n_mfcc, n_frames)`` via orthonormal DCT-II."""
    spec = stft(signal, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, periodic=True, center=False)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, scale=scale)
    log_mel = np.log(np.maximum(fb @ power, eps))
    dct = ortho_dct2_matrix(n_mfcc, n_mels)
    return dct @ log_mel


def run_demo() -> dict:
    """Run deterministic G05 LPC, DCT-II orthogonality, real cepstrum & MFCC demo."""
    # 1. Analytical 1st-order AR test: r = [4, 2] -> a1 = -0.5, E1 = 3.0
    a1_vec, k1_vec, e1 = levinson_durbin(np.array([4.0, 2.0]), order=1)

    # 2. Orthonormal DCT-II check
    d_mat = ortho_dct2_matrix(13, 40)
    orth_err = float(np.max(np.abs(d_mat @ d_mat.T - np.eye(13))))

    # 3. Real cepstrum pitch peak on a 160 Hz pulse train at 16 kHz (period = 100 samples)
    sr = 16000
    n_frame = 512
    pulse = np.zeros(n_frame, dtype=np.float64)
    pulse[::100] = 1.0
    # Pass through a simple damped 1-pole vocal tract filter y[n] = x[n] + 0.7 y[n-1]
    voiced = np.zeros(n_frame, dtype=np.float64)
    for n in range(n_frame):
        voiced[n] = pulse[n] + (0.7 * voiced[n - 1] if n > 0 else 0.0)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_frame) / n_frame)
    ceps = real_cepstrum(voiced * win, n_fft=512)
    quef_peak = int(40 + np.argmax(ceps[40:200]))

    # 4. Compact MFCC extraction on 0.1 s deterministic synthetic speech-like signal
    t = np.arange(1600, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 220.0 * t) + 0.3 * np.sin(2.0 * np.pi * 660.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1980.0 * t)
    mfcc = compute_mfcc(sig, sample_rate=sr, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13)

    return {
        "kernel_id": "G05",
        "ar1_a1": round(float(a1_vec[1]), 12),
        "ar1_k1": round(float(k1_vec[0]), 12),
        "ar1_E1": round(float(e1), 12),
        "dct_ortho_max_err": orth_err,
        "cepstrum_quefrency_peak_samples": quef_peak,
        "mfcc_shape": [int(mfcc.shape[0]), int(mfcc.shape[1])],
        "mfcc_c0_mean": round(float(np.mean(mfcc[0])), 6),
    }


__all__ = [
    "levinson_durbin",
    "ortho_dct2_matrix",
    "real_cepstrum",
    "compute_mfcc",
    "run_demo",
]
