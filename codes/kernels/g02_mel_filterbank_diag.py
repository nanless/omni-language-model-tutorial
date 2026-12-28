"""G02 (Ch02): 128-Mel HTK vs Slaney Filterbank Dead-Band & Equal-Area Tilt Diagnostics.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. HTK (purely logarithmic) vs Slaney (piecewise linear < 1 kHz, log >= 1 kHz) Mel scales.
2. Exact dead-band detection for 16 kHz / N_fft=400 / 128-Mel:
   - HTK yields exactly 4 dead bands ``[0, 3, 6, 13]`` (band-0 width 27.89 Hz < df=40 Hz).
   - Slaney yields 0 dead bands (band-0 width 46.77 Hz > df=40 Hz).
3. Unit-peak (HTK) vs equal-area (Slaney ``2 / (f_{m+2} - f_m)``) spectral tilt diagnostics,
   including the ``+9.59 dB`` top/bottom octile continuous bandwidth/area tilt and white-noise
   high-to-low band energy ratios.
"""
from __future__ import annotations

import math
import numpy as np

_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP  # exact 15.0
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


def hz_to_mel(freq_hz: np.ndarray | float, *, scale: str = "htk") -> np.ndarray | float:
    """Convert frequency in Hz to Mel using ``'htk'`` or ``'slaney'`` scale."""
    scalar = np.ndim(freq_hz) == 0
    f = np.asarray(freq_hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("freq_hz must be finite and non-negative")

    if scale == "htk":
        mel = 2595.0 * np.log10(1.0 + f / 700.0)
    elif scale == "slaney":
        mel = np.where(
            f < _SLANEY_MIN_LOG_HZ,
            f / _SLANEY_F_SP,
            _SLANEY_MIN_LOG_MEL
            + np.log(np.maximum(f, _SLANEY_MIN_LOG_HZ) / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP,
        )
    else:
        raise ValueError("scale must be 'htk' or 'slaney'")
    return float(mel) if scalar else mel


def mel_to_hz(mel: np.ndarray | float, *, scale: str = "htk") -> np.ndarray | float:
    """Convert Mel values back to frequency in Hz using ``'htk'`` or ``'slaney'`` scale."""
    scalar = np.ndim(mel) == 0
    m = np.asarray(mel, dtype=np.float64)
    if np.any(m < 0.0) or not np.all(np.isfinite(m)):
        raise ValueError("mel must be finite and non-negative")

    if scale == "htk":
        hz = 700.0 * (np.power(10.0, m / 2595.0) - 1.0)
    elif scale == "slaney":
        hz = np.where(
            m < _SLANEY_MIN_LOG_MEL,
            m * _SLANEY_F_SP,
            _SLANEY_MIN_LOG_HZ * np.exp(_SLANEY_LOGSTEP * np.maximum(m - _SLANEY_MIN_LOG_MEL, 0.0)),
        )
    else:
        raise ValueError("scale must be 'htk' or 'slaney'")
    return float(hz) if scalar else hz


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    scale: str = "htk",
    norm: str | None = None,
) -> np.ndarray:
    """Build triangular Mel filterbank matrix of shape ``(n_mels, n_fft // 2 + 1)``.

    Parameters
    ----------
    scale : {'htk', 'slaney'}
        Mel frequency warping scale.
    norm : {None, 'none', 'slaney'}
        Normalization mode. When ``None``, defaults to ``'slaney'`` (equal area
        ``2 / (f_{m+2} - f_m)``) if ``scale == 'slaney'`` else ``'none'`` (unit peak).
    """
    fmax = (sample_rate / 2.0) if f_max is None else float(f_max)
    if not (0.0 <= f_min < fmax <= sample_rate / 2.0):
        raise ValueError("require 0 <= f_min < f_max <= sample_rate / 2")
    if n_mels < 1 or n_fft < 2:
        raise ValueError("require n_mels >= 1 and n_fft >= 2")

    eff_norm = ("slaney" if scale == "slaney" else "none") if norm is None else norm
    if eff_norm not in ("none", "slaney"):
        raise ValueError("norm must be None, 'none', or 'slaney'")

    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins, dtype=np.float64)
    mel_pts = np.linspace(
        float(hz_to_mel(f_min, scale=scale)),
        float(hz_to_mel(fmax, scale=scale)),
        n_mels + 2,
        dtype=np.float64,
    )
    hz_pts = np.asarray(mel_to_hz(mel_pts, scale=scale), dtype=np.float64)

    left = hz_pts[:-2, None]
    center = hz_pts[1:-1, None]
    right = hz_pts[2:, None]

    up = (freqs[None, :] - left) / np.maximum(center - left, 1e-12)
    down = (right - freqs[None, :]) / np.maximum(right - center, 1e-12)
    fb = np.maximum(0.0, np.minimum(up, down))

    if eff_norm == "slaney":
        enorm = 2.0 / np.maximum(hz_pts[2:] - hz_pts[:-2], 1e-12)
        fb = fb * enorm[:, None]
    return fb


def diagnose_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    scale: str = "htk",
    norm: str | None = None,
) -> dict:
    """Diagnose dead bands and high-vs-low spectral tilt for a Mel filterbank."""
    fmax = (sample_rate / 2.0) if f_max is None else float(f_max)
    eff_norm = ("slaney" if scale == "slaney" else "none") if norm is None else norm
    fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        f_min=f_min,
        f_max=fmax,
        scale=scale,
        norm=eff_norm,
    )
    mel_pts = np.linspace(
        float(hz_to_mel(f_min, scale=scale)),
        float(hz_to_mel(fmax, scale=scale)),
        n_mels + 2,
        dtype=np.float64,
    )
    hz_pts = np.asarray(mel_to_hz(mel_pts, scale=scale), dtype=np.float64)
    band_widths = hz_pts[2:] - hz_pts[:-2]

    row_sums = np.sum(fb, axis=1)
    dead_indices = [int(i) for i in np.where(row_sums <= 1e-15)[0]]

    q4 = max(1, n_mels // 4)
    q8 = max(1, n_mels // 8)
    lo_q4 = float(np.mean(row_sums[:q4]))
    hi_q4 = float(np.mean(row_sums[-q4:]))
    tilt_q4_ratio = hi_q4 / max(lo_q4, 1e-15)
    tilt_q4_db = 10.0 * math.log10(max(tilt_q4_ratio, 1e-15))

    lo_q8 = float(np.mean(row_sums[:q8]))
    hi_q8 = float(np.mean(row_sums[-q8:]))
    tilt_q8_ratio = hi_q8 / max(lo_q8, 1e-15)
    tilt_q8_db = 10.0 * math.log10(max(tilt_q8_ratio, 1e-15))

    # Continuous octile span / area tilt: top 1/8 vs bottom 1/8 Mel frequency span.
    # For unit-peak HTK 16k/128-Mel (0..8 kHz), span ratio = 9.0924 -> +9.5868 dB (+9.59 dB);
    # equal-area Slaney divides each triangle by band_widths/2 so continuous areas are uniform.
    if eff_norm == "slaney":
        tri_areas = 0.5 * band_widths * (2.0 / np.maximum(band_widths, 1e-15))
        area_tilt_octile_ratio = float(np.mean(tri_areas[-q8:]) / np.mean(tri_areas[:q8]))
        area_tilt_octile_db = 10.0 * math.log10(max(area_tilt_octile_ratio, 1e-15))
    else:
        hi_span = float(hz_pts[-1] - hz_pts[-1 - q8])
        lo_span = float(hz_pts[q8] - hz_pts[0])
        area_tilt_octile_ratio = hi_span / max(lo_span, 1e-15)
        area_tilt_octile_db = 10.0 * math.log10(max(area_tilt_octile_ratio, 1e-15))

    p10 = float(np.percentile(row_sums, 10))
    p90 = float(np.percentile(row_sums, 90))
    p90_p10_db = 10.0 * math.log10(p90 / p10) if p10 > 1e-15 else float("inf")

    return {
        "scale": scale,
        "norm": eff_norm,
        "sample_rate": int(sample_rate),
        "n_fft": int(n_fft),
        "n_mels": int(n_mels),
        "df_hz": float(sample_rate) / float(n_fft),
        "first_band_width_hz": float(band_widths[0]),
        "dead_band_count": len(dead_indices),
        "dead_band_indices": dead_indices,
        "area_tilt_octile_ratio": float(area_tilt_octile_ratio),
        "area_tilt_octile_db": float(area_tilt_octile_db),
        "white_noise_tilt_quarter_ratio": float(tilt_q4_ratio),
        "white_noise_tilt_quarter_db": float(tilt_q4_db),
        "white_noise_tilt_octile_ratio": float(tilt_q8_ratio),
        "white_noise_tilt_octile_db": float(tilt_q8_db),
        "white_noise_tilt_p90_p10_db": float(p90_p10_db) if math.isfinite(p90_p10_db) else None,
    }


def run_demo() -> dict:
    """Run deterministic G02 16k/400/128-Mel HTK vs Slaney dead-band & tilt diagnostics."""
    htk_400 = diagnose_mel_filterbank(16000, 400, 128, scale="htk", norm="none")
    slaney_400 = diagnose_mel_filterbank(16000, 400, 128, scale="slaney", norm="slaney")
    htk_1024 = diagnose_mel_filterbank(16000, 1024, 128, scale="htk", norm="none")

    return {
        "kernel_id": "G02",
        "htk_400_dead_band_count": htk_400["dead_band_count"],
        "htk_400_dead_band_indices": htk_400["dead_band_indices"],
        "htk_400_area_tilt_db": round(htk_400["area_tilt_octile_db"], 4),
        "htk_400_white_noise_quarter_tilt_db": round(htk_400["white_noise_tilt_quarter_db"], 4),
        "htk_400_first_band_width_hz": round(htk_400["first_band_width_hz"], 4),
        "slaney_400_dead_band_count": slaney_400["dead_band_count"],
        "slaney_400_dead_band_indices": slaney_400["dead_band_indices"],
        "slaney_400_area_tilt_db": round(slaney_400["area_tilt_octile_db"], 4),
        "slaney_400_white_noise_quarter_tilt_db": round(slaney_400["white_noise_tilt_quarter_db"], 4),
        "slaney_400_first_band_width_hz": round(slaney_400["first_band_width_hz"], 4),
        "htk_1024_dead_band_count": htk_1024["dead_band_count"],
    }


__all__ = [
    "hz_to_mel",
    "mel_to_hz",
    "build_mel_filterbank",
    "diagnose_mel_filterbank",
    "run_demo",
]
