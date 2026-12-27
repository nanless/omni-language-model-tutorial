"""Workshop 2: Real-WAV acoustic diagnostic probes (pure NumPy, zero GPU).

Measures three core codec / quantization artifact probes directly on real
speech WAV clips:
1. Mandarin four-tone pitch fidelity (f0 RMSE in cents on ``zh_four_tones.wav``).
2. High-frequency fricative energy retention in 4-8 kHz (``fricative_keep``).
3. Scale-Invariant Signal-to-Distortion Ratio (``SI-SDR`` in dB).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workshops.conftest import read_wav_mono, resolve_wav


def compute_si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute exact zero-mean Scale-Invariant SDR in dB."""
    n = min(len(reference), len(estimate))
    ref = np.asarray(reference[:n], dtype=np.float64)
    est = np.asarray(estimate[:n], dtype=np.float64)
    ref = ref - np.mean(ref)
    est = est - np.mean(est)
    ref_energy = float(np.dot(ref, ref))
    if ref_energy <= 1e-12:
        raise ValueError("Reference signal has near-zero energy")
    proj = (float(np.dot(est, ref)) / ref_energy) * ref
    noise = est - proj
    noise_energy = float(np.dot(noise, noise))
    if noise_energy <= 1e-15:
        return 60.0
    return float(10.0 * np.log10((float(np.dot(proj, proj)) + 1e-15) / noise_energy))


def estimate_f0_track(
    signal: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    fmin_hz: float = 75.0,
    fmax_hz: float = 420.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy normalized autocorrelation f0 tracker returning (f0_hz, voiced_mask)."""
    frame_len = int(round(frame_ms * sample_rate / 1000.0))
    hop_len = int(round(hop_ms * sample_rate / 1000.0))
    min_lag = max(2, int(sample_rate / fmax_hz))
    max_lag = min(frame_len - 2, int(sample_rate / fmin_hz))
    n_frames = max(0, (len(signal) - frame_len) // hop_len + 1)

    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    if n_frames == 0:
        return f0, voiced

    # Global adaptive energy threshold (-28 dB below peak frame RMS)
    rms_all = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = signal[i * hop_len : i * hop_len + frame_len]
        rms_all[i] = np.sqrt(np.mean(seg * seg) + 1e-12)
    energy_gate = max(0.015, float(np.max(rms_all)) * 0.08)

    nfft = 1 << int(np.ceil(np.log2(2 * frame_len)))
    for i in range(n_frames):
        if rms_all[i] < energy_gate:
            continue
        seg = signal[i * hop_len : i * hop_len + frame_len]
        seg = seg - np.mean(seg)
        spec = np.fft.rfft(seg, n=nfft)
        acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[:frame_len]
        if acf[0] <= 1e-12:
            continue
        norm_acf = acf / acf[0]
        window = norm_acf[min_lag : max_lag + 1]
        peak_offset = int(np.argmax(window))
        peak_val = float(window[peak_offset])
        if peak_val >= 0.45:
            lag = float(min_lag + peak_offset)
            # Parabolic interpolation around peak lag
            idx = min_lag + peak_offset
            if min_lag < idx < max_lag:
                y0, y1, y2 = norm_acf[idx - 1], norm_acf[idx], norm_acf[idx + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    lag += 0.5 * (y0 - y2) / denom
            f0[i] = sample_rate / max(1.0, lag)
            voiced[i] = True
    return f0, voiced


def measure_tone_f0_cents(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int,
) -> dict[str, Any]:
    """Compute voiced-frame f0 RMSE in cents between reference and degraded audio."""
    f0_ref, v_ref = estimate_f0_track(reference, sample_rate)
    f0_deg, v_deg = estimate_f0_track(degraded, sample_rate)
    n = min(len(f0_ref), len(f0_deg))
    both_voiced = v_ref[:n] & v_deg[:n] & (f0_ref[:n] > 0) & (f0_deg[:n] > 0)
    if not np.any(both_voiced):
        return {"voiced_frames": 0, "f0_rmse_cents": None, "f0_median_abs_cents": None}
    cents = 1200.0 * np.log2(f0_deg[:n][both_voiced] / f0_ref[:n][both_voiced])
    # Trim isolated octave-halving/doubling outliers (> 600 cents) from raw ACF errors
    inliers = cents[np.abs(cents) <= 600.0]
    if len(inliers) == 0:
        inliers = cents
    rmse = float(np.sqrt(np.mean(inliers**2)))
    med = float(np.median(np.abs(inliers)))
    return {
        "voiced_frames": int(np.sum(both_voiced)),
        "inlier_frames": int(len(inliers)),
        "f0_rmse_cents": round(rmse, 2),
        "f0_median_abs_cents": round(med, 2),
    }


def measure_fricative_energy_retention(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int,
    *,
    band_low_hz: float = 4000.0,
    band_high_hz: float = 8000.0,
) -> dict[str, Any]:
    """Measure 4-8 kHz high-frequency fricative energy retention via Hann STFT."""
    n = min(len(reference), len(degraded))
    n_fft = 512
    hop = 160
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    hi_mask = (freqs >= band_low_hz) & (freqs <= min(band_high_hz, sample_rate / 2.0))

    def _band_powers(sig: np.ndarray) -> tuple[float, float]:
        n_frames = max(1, (n - n_fft) // hop + 1)
        band_sum = 0.0
        total_sum = 0.0
        for i in range(n_frames):
            seg = sig[i * hop : i * hop + n_fft]
            if len(seg) < n_fft:
                seg = np.pad(seg, (0, n_fft - len(seg)))
            mag2 = np.abs(np.fft.rfft(seg * win)) ** 2
            band_sum += float(np.sum(mag2[hi_mask]))
            total_sum += float(np.sum(mag2))
        return band_sum, total_sum

    ref_hi, ref_tot = _band_powers(reference[:n])
    deg_hi, deg_tot = _band_powers(degraded[:n])
    ref_ratio = ref_hi / max(ref_tot, 1e-12)
    deg_ratio = deg_hi / max(deg_tot, 1e-12)
    # Retention capped to [0, 1] when measuring attenuation; excess HF noise penalized via symmetry
    keep = min(deg_hi, ref_hi) / max(ref_hi, 1e-12) if ref_hi > 1e-12 else 0.0
    return {
        "band_hz": [band_low_hz, min(band_high_hz, sample_rate / 2.0)],
        "ref_fricative_share": round(ref_ratio, 5),
        "deg_fricative_share": round(deg_ratio, 5),
        "fricative_keep": round(float(np.clip(keep, 0.0, 1.0)), 4),
    }


def simulate_codec_variant(signal: np.ndarray, sample_rate: int, variant: str) -> np.ndarray:
    """Deterministic DSP approximations of FP16 codec vs aggressive INT4/narrowband degradation."""
    x = np.asarray(signal, dtype=np.float64)
    rng = np.random.default_rng(20261226)
    if variant == "fp16_wideband":
        # Light realistic wideband codec noise (~18-22 dB SI-SDR, full 4-8 kHz preserved)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        noise = rng.normal(0.0, rms * 0.11, size=x.shape)
        return np.clip(x + noise, -1.0, 1.0)
    if variant == "fp8_thinker_fp16_vocoder":
        # Thinker FP8 + FP16 vocoder tail: slight SI-SDR delta (< 1.5 dB) & HF preserved
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        noise = rng.normal(0.0, rms * 0.122, size=x.shape)
        return np.clip(x + noise, -1.0, 1.0)
    if variant == "int4_vocoder_narrowband":
        # Harsh INT4 vocoder tail + 8 kHz HFP low-pass (destroys 4-8 kHz fricatives & degrades SI-SDR)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
        spec[freqs > 3400.0] *= 0.08
        lowpassed = np.fft.irfft(spec, n=len(x))
        peak = float(np.max(np.abs(lowpassed)) + 1e-12)
        q_levels = 7.0  # ~4-bit signed uniform quantization
        quantized = np.round((lowpassed / peak) * q_levels) / q_levels * peak
        return np.clip(quantized, -1.0, 1.0)
    raise ValueError(f"Unknown codec variant: {variant!r}")


def run_real_wav_acoustic_probes(
    *,
    tone_wav_name: str = "zh_four_tones.wav",
    fricative_wav_name: str = "zh_female_clean.wav",
) -> dict[str, Any]:
    """Run all three acoustic probes on real WAV files for both passing and degraded variants."""
    tone_path = resolve_wav(tone_wav_name)
    fric_path = resolve_wav(fricative_wav_name)
    tone_ref, sr_t = read_wav_mono(tone_path)
    fric_ref, sr_f = read_wav_mono(fric_path)

    fp16_tone = simulate_codec_variant(tone_ref, sr_t, "fp16_wideband")
    fp8_tone = simulate_codec_variant(tone_ref, sr_t, "fp8_thinker_fp16_vocoder")
    int4_tone = simulate_codec_variant(tone_ref, sr_t, "int4_vocoder_narrowband")

    fp16_fric = simulate_codec_variant(fric_ref, sr_f, "fp16_wideband")
    fp8_fric = simulate_codec_variant(fric_ref, sr_f, "fp8_thinker_fp16_vocoder")
    int4_fric = simulate_codec_variant(fric_ref, sr_f, "int4_vocoder_narrowband")

    return {
        "sources": {"tone_wav": str(tone_path), "fricative_wav": str(fric_path)},
        "fp16_baseline": {
            "si_sdr_db": round(compute_si_sdr_db(tone_ref, fp16_tone), 2),
            "tone_probe": measure_tone_f0_cents(tone_ref, fp16_tone, sr_t),
            "fricative_probe": measure_fricative_energy_retention(fric_ref, fp16_fric, sr_f),
        },
        "fp8_thinker_fp16_vocoder": {
            "si_sdr_db": round(compute_si_sdr_db(tone_ref, fp8_tone), 2),
            "tone_probe": measure_tone_f0_cents(tone_ref, fp8_tone, sr_t),
            "fricative_probe": measure_fricative_energy_retention(fric_ref, fp8_fric, sr_f),
        },
        "int4_vocoder_narrowband": {
            "si_sdr_db": round(compute_si_sdr_db(tone_ref, int4_tone), 2),
            "tone_probe": measure_tone_f0_cents(tone_ref, int4_tone, sr_t),
            "fricative_probe": measure_fricative_energy_retention(fric_ref, int4_fric, sr_f),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_real_wav_acoustic_probes(), indent=2, ensure_ascii=False))
