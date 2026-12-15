"""Chapter 2 pure-NumPy acoustic front-end core (zero GPU).

Pedagogical Map (Ch 02 §2.1, ``chapters/02_acoustic-frontends-ssl.md``):
- §2.1.1 (Eq. 2-1): Reuses Hann STFT/iSTFT WOLA / NOLA from ``ch00/core/math_foundations.py``.
- §2.1.2 (Eq. 2-2..2-5): Slaney (auditory-toolbox / librosa) Mel warp & area-normalized
  filterbank vs HTK unit-peak filterbank white-noise spectral tilt comparison.
- §2.1.3 (Eq. 2-6..2-8): Orthonormal Type-II DCT, 39D MFCC (+ delta, + delta-delta),
  and Frobenius off-diagonal covariance decorrelation ratio.
- §2.1.4 (Eq. 2-9..2-11): Frame RMS energy, normalized-autocorrelation f0 pitch tracker,
  and damped Mel pseudo-inverse + deterministic Griffin-Lim phase inversion probe.

Epistemic Layer:
- ``[Exact Algorithm]`` across all spectral, cepstral, pitch, and Griffin-Lim routines.
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    hann_window,
    hz_to_mel_htk,
    istft_1d,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz_htk,
    stft_1d,
)

# Slaney (1998) Auditory Toolbox constants: linear below 1 kHz, log above 1 kHz.
_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP  # exact 15.0
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


# ---------------------------------------------------------------------------
# 1. Slaney Mel Scale & HTK vs Slaney Comparison
# ---------------------------------------------------------------------------

def hz_to_mel_slaney(freq_hz: np.ndarray | float) -> np.ndarray | float:
    """[Exact Algorithm] Hz-to-Slaney Mel warp (Ch 02 §2.1.2, Eq. 2-3).

    Linear below 1 kHz (200/3 Hz per Mel) and logarithmic above 1 kHz so both pieces meet
    continuously at ``(1000 Hz, 15.0 Mel)``.
    """
    scalar = np.ndim(freq_hz) == 0
    f = np.asarray(freq_hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("freq_hz must be finite and non-negative")
    mel = np.where(
        f < _SLANEY_MIN_LOG_HZ,
        f / _SLANEY_F_SP,
        _SLANEY_MIN_LOG_MEL + np.log(np.maximum(f, _SLANEY_MIN_LOG_HZ) / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP,
    )
    return float(mel) if scalar else mel


def mel_to_hz_slaney(mel: np.ndarray | float) -> np.ndarray | float:
    """[Exact Algorithm] Inverse Slaney Mel-to-Hz warp (Ch 02 §2.1.2, Eq. 2-3)."""
    scalar = np.ndim(mel) == 0
    m = np.asarray(mel, dtype=np.float64)
    if np.any(m < 0.0) or not np.all(np.isfinite(m)):
        raise ValueError("mel must be finite and non-negative")
    hz = np.where(
        m < _SLANEY_MIN_LOG_MEL,
        m * _SLANEY_F_SP,
        _SLANEY_MIN_LOG_HZ * np.exp(_SLANEY_LOGSTEP * np.maximum(m - _SLANEY_MIN_LOG_MEL, 0.0)),
    )
    return float(hz) if scalar else hz


def mel_filterbank_slaney(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    area_norm: bool = True,
) -> np.ndarray:
    """[Exact Algorithm] Slaney triangular Mel filterbank ``(B_mel, F)`` (Ch 02 §2.1.2, Eq. 2-4).

    When ``area_norm=True`` (librosa default), each filter m spanning ``[f_m, f_{m+2}]``
    is scaled by ``2 / (f_{m+2} - f_m)`` so continuous area equals 1 and white noise
    produces nearly flat energy across low and high Mel bands.
    """
    fmax = (sample_rate / 2.0) if f_max is None else float(f_max)
    if not (0.0 <= f_min < fmax <= sample_rate / 2.0):
        raise ValueError("require 0 <= f_min < f_max <= fs / 2")
    if n_mels < 1 or n_fft < 2:
        raise ValueError("n_mels >= 1 and n_fft >= 2 required")
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)  # (F,)
    mel_pts = np.linspace(float(hz_to_mel_slaney(f_min)), float(hz_to_mel_slaney(fmax)), n_mels + 2)
    hz_pts = np.asarray(mel_to_hz_slaney(mel_pts), dtype=np.float64)  # (B_mel + 2,)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)  # (B_mel, F)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        tri = np.maximum(0.0, np.minimum(up, down))
        if area_norm:
            # Divide by triangle area (right - left)/2 so wider high-freq bands do not boost white noise.
            tri = tri * (2.0 / max(right - left, 1e-12))
        fb[m] = tri
    return fb


def log_mel_spectrogram_slaney(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    eps: float = 1e-10,
    *,
    area_norm: bool = True,
) -> np.ndarray:
    """[Exact Algorithm] Slaney log-Mel power spectrogram ``(B_mel, T_frames)`` (Ch 02 §2.1.2, Eq. 2-5)."""
    spec = stft_1d(signal, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)  # (F, T_frames)
    power = np.abs(spec) ** 2  # (F, T_frames)
    fb = mel_filterbank_slaney(sample_rate, n_fft, n_mels=n_mels, area_norm=area_norm)  # (B_mel, F)
    return np.log(np.maximum(fb @ power, eps))  # (B_mel, T_frames)


def compare_htk_slaney(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> dict:
    """[Exact Algorithm] Compare HTK unit-peak vs Slaney unit-area Mel filterbanks (Ch 02 §2.1.2, Eq. 2-2..2-4)."""
    fmax = (sample_rate / 2.0) if f_max is None else float(f_max)
    fb_htk = mel_filterbank(sample_rate, n_fft, n_mels=n_mels, f_min=f_min, f_max=fmax)
    fb_slaney = mel_filterbank_slaney(sample_rate, n_fft, n_mels=n_mels, f_min=f_min, f_max=fmax, area_norm=True)

    htk_mel_pts = np.linspace(float(hz_to_mel_htk(f_min)), float(hz_to_mel_htk(fmax)), n_mels + 2)
    htk_centers = np.asarray(mel_to_hz_htk(htk_mel_pts[1:-1]), dtype=np.float64)
    slaney_mel_pts = np.linspace(float(hz_to_mel_slaney(f_min)), float(hz_to_mel_slaney(fmax)), n_mels + 2)
    slaney_centers = np.asarray(mel_to_hz_slaney(slaney_mel_pts[1:-1]), dtype=np.float64)

    # White-noise flat power spectrum P[k] = 1 -> filter output equals row sum
    htk_row_sums = np.sum(fb_htk, axis=1)
    slaney_row_sums = np.sum(fb_slaney, axis=1)
    q = max(1, n_mels // 4)
    htk_tilt = float(np.mean(htk_row_sums[-q:]) / max(np.mean(htk_row_sums[:q]), 1e-12))
    slaney_tilt = float(np.mean(slaney_row_sums[-q:]) / max(np.mean(slaney_row_sums[:q]), 1e-12))

    return {
        "n_mels": n_mels,
        "htk_centers_hz": htk_centers,
        "slaney_centers_hz": slaney_centers,
        "htk_below_1khz": int(np.sum(htk_centers < 1000.0)),
        "slaney_below_1khz": int(np.sum(slaney_centers < 1000.0)),
        "htk_1khz_mel": float(hz_to_mel_htk(1000.0)),
        "slaney_1khz_mel": float(hz_to_mel_slaney(1000.0)),
        "htk_white_noise_hi_lo_ratio": htk_tilt,
        "slaney_white_noise_hi_lo_ratio": slaney_tilt,
        "htk_row_sums": htk_row_sums,
        "slaney_row_sums": slaney_row_sums,
    }


# ---------------------------------------------------------------------------
# 2. Orthonormal DCT-II & 39D MFCC (+ Delta / Delta-Delta)
# ---------------------------------------------------------------------------

def dct_ii_matrix(n_out: int, n_in: int) -> np.ndarray:
    """[Exact Algorithm] Orthonormal Type-II DCT basis matrix ``(n_out, n_in)`` (Ch 02 §2.1.3, Eq. 2-6).

    Row 0 uses ``sqrt(1 / n_in)`` and rows ``c >= 1`` use ``sqrt(2 / n_in)`` so ``C C^T = I``.
    """
    if n_out < 1 or n_in < 1 or n_out > n_in:
        raise ValueError("require 1 <= n_out <= n_in")
    c = np.arange(n_out, dtype=np.float64)[:, None]  # (n_out, 1)
    b = np.arange(n_in, dtype=np.float64)[None, :]  # (1, n_in)
    mat = np.cos(np.pi * c * (2.0 * b + 1.0) / (2.0 * n_in))  # (n_out, n_in)
    scale = np.full((n_out, 1), math.sqrt(2.0 / n_in), dtype=np.float64)
    scale[0, 0] = math.sqrt(1.0 / n_in)
    return scale * mat


def compute_deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """[Exact Algorithm] HTK/Kaldi linear-regression temporal deltas along axis=1 (Ch 02 §2.1.3, Eq. 2-7)."""
    feat = np.asarray(features, dtype=np.float64)  # (D, T)
    if feat.ndim != 2:
        raise ValueError("features must have shape (D, T)")
    if width < 1:
        raise ValueError("width must be >= 1")
    # Edge-replicate padding keeps boundary frames finite without injecting artificial zero drops.
    padded = np.pad(feat, ((0, 0), (width, width)), mode="edge")  # (D, T + 2*width)
    denom = 2.0 * sum(d * d for d in range(1, width + 1))
    out = np.zeros_like(feat)  # (D, T)
    t_len = feat.shape[1]
    for d in range(1, width + 1):
        out += d * (padded[:, width + d : width + d + t_len] - padded[:, width - d : width - d + t_len])
    return out / denom


def extract_mfcc(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
    n_mfcc: int = 13,
    *,
    include_deltas: bool = True,
    scale: str = "htk",
) -> np.ndarray:
    """[Exact Algorithm] Static MFCCs ``(n_mfcc, T)`` or 39D MFCC+Delta+Delta2 (Ch 02 §2.1.3, Eq. 2-6 & 2-7)."""
    if scale == "htk":
        log_mel = log_mel_spectrogram(signal, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    elif scale == "slaney":
        log_mel = log_mel_spectrogram_slaney(signal, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    else:
        raise ValueError("scale must be 'htk' or 'slaney'")
    basis = dct_ii_matrix(n_mfcc, n_mels)
    mfcc = basis @ log_mel
    if not include_deltas:
        return mfcc
    d1 = compute_deltas(mfcc, width=2)
    d2 = compute_deltas(d1, width=2)
    return np.vstack([mfcc, d1, d2])


def offdiag_cov_ratio(features: np.ndarray) -> float:
    """[Exact Algorithm] Off-diagonal covariance ratio ``||Sigma - diag||_F / ||Sigma||_F`` (Ch 02 §2.1.3, Eq. 2-8)."""
    feat = np.asarray(features, dtype=np.float64)  # (D, T)
    if feat.ndim != 2 or feat.shape[0] < 2 or feat.shape[1] < 2:
        raise ValueError("features must have shape (D >= 2, T >= 2)")
    centered = feat - np.mean(feat, axis=1, keepdims=True)  # (D, T)
    cov = (centered @ centered.T) / float(centered.shape[1])  # (D, D)
    total_norm = float(np.linalg.norm(cov, ord="fro"))
    if total_norm <= 1e-15:
        return 0.0
    off = cov - np.diag(np.diag(cov))
    return float(np.linalg.norm(off, ord="fro")) / total_norm


def mean_abs_offdiag_corr(features: np.ndarray) -> float:
    """[Exact Algorithm] Mean absolute off-diagonal Pearson correlation across ``(D, T)`` (Ch 02 §2.1.3)."""
    feat = np.asarray(features, dtype=np.float64)
    if feat.ndim != 2 or feat.shape[0] < 2 or feat.shape[1] < 2:
        raise ValueError("features must have shape (D >= 2, T >= 2)")
    centered = feat - np.mean(feat, axis=1, keepdims=True)
    stds = np.std(centered, axis=1, keepdims=True)
    valid = (stds[:, 0] > 1e-12)
    centered = centered[valid]
    stds = stds[valid]
    if centered.shape[0] < 2:
        return 0.0
    corr = (centered @ centered.T) / (centered.shape[1] * (stds @ stds.T))
    d = corr.shape[0]
    mask = ~np.eye(d, dtype=bool)
    return float(np.mean(np.abs(corr[mask])))


# ---------------------------------------------------------------------------
# 3. Frame RMS Energy & Autocorrelation f0 Pitch Estimator
# ---------------------------------------------------------------------------

def frame_rms_energy(
    signal: np.ndarray,
    win_length: int = 400,
    hop_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Frame RMS energy ``(rms_linear, rms_db)`` (Ch 02 §2.1.4, Eq. 2-9)."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < win_length or hop_length < 1:
        raise ValueError("invalid signal or framing parameters")
    n_frames = 1 + (x.size - win_length) // hop_length
    rms = np.empty(n_frames, dtype=np.float64)
    for ell in range(n_frames):
        seg = x[ell * hop_length : ell * hop_length + win_length]
        rms[ell] = math.sqrt(float(np.mean(seg * seg)))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return rms, rms_db


def estimate_f0_autocorr(
    signal: np.ndarray,
    sample_rate: int = 16000,
    win_length: int = 512,
    hop_length: int = 160,
    f0_min: float = 70.0,
    f0_max: float = 400.0,
    voiced_thresh: float = 0.45,
    rms_thresh: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[Exact Algorithm] Normalized autocorrelation f0 tracker with parabolic refinement (Ch 02 §2.1.4, Eq. 2-10).

    Returns:
        f0_hz: estimated f0 per frame (0.0 for unvoiced frames), shape ``(n_frames,)``
        voiced: boolean voicing decision per frame, shape ``(n_frames,)``
        peak_r: normalized autocorrelation peak in ``[-1, 1]``, shape ``(n_frames,)``
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < win_length or hop_length < 1 or not np.all(np.isfinite(x)):
        raise ValueError("require finite 1D signal, at least one full frame and a positive hop")
    if not (0.0 < f0_min < f0_max < sample_rate / 2.0):
        raise ValueError("require 0 < f0_min < f0_max < fs / 2")

    # Include the nearest integer to a fractional period at either boundary.
    # The outer samples below support interpolation only, never peak selection.
    lag_min = int(math.ceil(sample_rate / f0_max - 0.5))
    lag_max = min(win_length - 2, int(math.floor(sample_rate / f0_min + 0.5)))
    if lag_min > lag_max:
        raise ValueError("f0 range incompatible with win_length and sample_rate")

    n_frames = 1 + (x.size - win_length) // hop_length
    f0_hz = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    peak_r = np.zeros(n_frames, dtype=np.float64)

    lags = np.arange(lag_min - 1, lag_max + 2, dtype=int)
    for ell in range(n_frames):
        seg = x[ell * hop_length : ell * hop_length + win_length]
        rms = math.sqrt(float(np.mean(seg * seg)))
        if rms < rms_thresh:
            continue
        zm = seg - float(np.mean(seg))
        r_vals = np.empty(lags.size, dtype=np.float64)
        for idx, tau in enumerate(lags):
            a = zm[: win_length - tau]
            b = zm[tau:]
            denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-12
            r_vals[idx] = float(np.dot(a, b)) / denom

        max_r = float(np.max(r_vals[1:-1]))
        # Guard against octave halving: pick the earliest strong local peak >= 0.92 * max_r
        best_idx = 1 + int(np.argmax(r_vals[1:-1]))
        for idx in range(1, r_vals.size - 1):
            if r_vals[idx] >= r_vals[idx - 1] and r_vals[idx] >= r_vals[idx + 1] and r_vals[idx] >= 0.92 * max_r:
                best_idx = idx
                break

        peak = float(r_vals[best_idx])
        peak_r[ell] = peak
        if peak >= voiced_thresh:
            tau_star = float(lags[best_idx])
            y_l, y_c, y_r = r_vals[best_idx - 1 : best_idx + 2]
            denom_p = y_l - 2.0 * y_c + y_r
            if denom_p < -1e-12:
                delta = 0.5 * (y_l - y_r) / denom_p
                tau_star += float(np.clip(delta, -0.5, 0.5))
            f0_hz[ell] = np.clip(sample_rate / tau_star, f0_min, f0_max)
            voiced[ell] = True

    return f0_hz, voiced, peak_r


# ---------------------------------------------------------------------------
# 4. Mel Reconstruction Probe (Damped Pseudo-Inverse + Griffin-Lim)
# ---------------------------------------------------------------------------

def griffin_lim(
    target_mag: np.ndarray,
    hop_length: int = 160,
    win_length: int | None = None,
    n_iter: int = 32,
    length: int | None = None,
    seed: int = 2026,
) -> np.ndarray:
    """[Exact Algorithm] Deterministic Griffin-Lim phase reconstruction (Ch 02 §2.1.4, Eq. 2-11).

    Pads ``target_mag`` ``(F, T_frames)`` with silent boundary frames so every active sample
    lies strictly inside the Hann WOLA / NOLA interior where ``wsum`` is bounded away from zero.
    """
    mag = np.maximum(np.asarray(target_mag, dtype=np.float64), 0.0)
    if mag.ndim != 2:
        raise ValueError("target_mag must have shape (n_bins, n_frames)")
    n_fft = (mag.shape[0] - 1) * 2
    wl = win_length or n_fft
    pad_frames = math.ceil(wl / hop_length)
    mag_pad = np.pad(mag, ((0, 0), (pad_frames, pad_frames)), mode="constant")
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag_pad.shape))
    spec = mag_pad * phase
    for _ in range(n_iter):
        wav = istft_1d(spec, hop_length=hop_length, win_length=wl)
        re_spec = stft_1d(wav, n_fft=n_fft, hop_length=hop_length, win_length=wl)
        m_frames = min(re_spec.shape[1], mag_pad.shape[1])
        re_phase = re_spec[:, :m_frames] / np.maximum(np.abs(re_spec[:, :m_frames]), 1e-12)
        spec = mag_pad[:, :m_frames] * re_phase
    wav_pad = istft_1d(spec, hop_length=hop_length, win_length=wl)
    start = pad_frames * hop_length
    orig_len = wl + hop_length * (mag.shape[1] - 1)
    out = wav_pad[start : start + orig_len]
    return out[:length] if length is not None else out


def mel_inversion_probe(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
    n_iter: int = 32,
    ridge: float = 1e-4,
    seed: int = 2026,
) -> dict:
    """[Exact Algorithm] Mel damped pseudo-inverse + Griffin-Lim LSD probe (Ch 02 §2.1.4, Eq. 2-11).

    Compresses ``signal (N,)`` into ``n_mels`` HTK Mel power bins ``(B_mel, T_frames)`` and
    inverts back via Tikhonov-damped right pseudo-inverse + Griffin-Lim, returning
    reconstructed waveform, spectral convergence, and Log-Spectral Distance (dB).
    """
    x = np.asarray(signal, dtype=np.float64)
    spec_ref = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    mag_ref = np.abs(spec_ref)
    pow_ref = mag_ref ** 2

    fb = mel_filterbank(sample_rate, n_fft, n_mels=n_mels)
    mel_pow = fb @ pow_ref
    # Damped right pseudo-inverse: M^T (M M^T + ridge * I)^{-1}
    gram = fb @ fb.T + ridge * np.eye(n_mels, dtype=np.float64)
    fb_pinv = fb.T @ np.linalg.solve(gram, np.eye(n_mels, dtype=np.float64))
    pow_hat = np.maximum(fb_pinv @ mel_pow, 0.0)
    mag_hat = np.sqrt(pow_hat)

    wav_hat = griffin_lim(mag_hat, hop_length=hop_length, win_length=n_fft, n_iter=n_iter, length=x.size, seed=seed)
    spec_rec = stft_1d(wav_hat, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    m_frames = min(spec_rec.shape[1], mag_ref.shape[1])
    mag_rec = np.abs(spec_rec[:, :m_frames])
    mag_ref_c = mag_ref[:, :m_frames]

    spec_conv = float(
        np.linalg.norm(mag_ref_c - mag_rec, ord="fro") / max(np.linalg.norm(mag_ref_c, ord="fro"), 1e-12)
    )
    log_ref = 20.0 * np.log10(np.maximum(mag_ref_c, 1e-5))
    log_rec = 20.0 * np.log10(np.maximum(mag_rec, 1e-5))
    lsd_db = float(np.mean(np.sqrt(np.mean((log_ref - log_rec) ** 2, axis=0))))

    return {
        "n_mels": n_mels,
        "wav_hat": wav_hat,
        "mag_hat": mag_hat,
        "spectral_convergence": spec_conv,
        "lsd_db": lsd_db,
    }
