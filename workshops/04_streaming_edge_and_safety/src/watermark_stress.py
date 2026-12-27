"""Workshop 4: Real-WAV Spread-Spectrum vs Latent Watermarking & 4-stage RVQ laundering stress test.

Demonstrates on real speech WAVs why fragile high-frequency spread-spectrum
watermarks fail under neural codec re-encoding (simulated via bandwidth-limited
4-stage Residual Vector Quantization), whereas structured mid/low-band latent
watermarks survive with low Bit Error Rate (BER).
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


def _snr_db(clean: np.ndarray, modified: np.ndarray) -> float:
    n = min(len(clean), len(modified))
    err = modified[:n] - clean[:n]
    return float(10.0 * np.log10((np.mean(clean[:n] ** 2) + 1e-12) / (np.mean(err**2) + 1e-12)))


def embed_highband_spread_spectrum(
    signal: np.ndarray,
    sample_rate: int,
    bits: np.ndarray,
    *,
    strength: float = 0.012,
    seed: int = 101,
) -> np.ndarray:
    """Embed bits via high-band (4.0-7.0 kHz) BPSK spread spectrum (imperceptible but codec-fragile)."""
    x = np.asarray(signal, dtype=np.float64).copy()
    n_bits = len(bits)
    seg_len = len(x) // n_bits
    rng = np.random.default_rng(seed)

    for idx, bit in enumerate(bits):
        st = idx * seg_len
        ed = st + seg_len
        seg = x[st:ed]
        spec = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
        mask = (freqs >= 4000.0) & (freqs <= 7000.0)
        pn = rng.choice([-1.0, 1.0], size=int(np.sum(mask)))
        sign = 1.0 if int(bit) == 1 else -1.0
        scale = strength * np.sqrt(len(seg))
        spec[mask] += sign * scale * pn
        x[st:ed] = np.fft.irfft(spec, n=len(seg))
    return np.clip(x, -1.0, 1.0)


def detect_highband_spread_spectrum(
    signal: np.ndarray,
    sample_rate: int,
    n_bits: int,
    *,
    seed: int = 101,
) -> np.ndarray:
    """Matched-filter correlation detector for high-band spread-spectrum watermark."""
    x = np.asarray(signal, dtype=np.float64)
    seg_len = len(x) // n_bits
    rng = np.random.default_rng(seed)
    decoded = np.zeros(n_bits, dtype=np.int64)
    for idx in range(n_bits):
        seg = x[idx * seg_len : (idx + 1) * seg_len]
        spec = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
        mask = (freqs >= 4000.0) & (freqs <= 7000.0)
        pn = rng.choice([-1.0, 1.0], size=int(np.sum(mask)))
        corr = float(np.dot(np.real(spec[mask]), pn))
        decoded[idx] = 1 if corr >= 0.0 else 0
    return decoded


def _interleaved_core_masks(n_bins: int, sample_rate: int, seg_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved 200 Hz subband pairs in 400-2800 Hz (naturally balanced energy, codec-resilient)."""
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / sample_rate)
    in_core = (freqs >= 400.0) & (freqs <= 2800.0)
    band_idx = np.floor((freqs - 400.0) / 200.0).astype(np.int64)
    even_m = in_core & ((band_idx % 2) == 0)
    odd_m = in_core & ((band_idx % 2) == 1)
    return even_m, odd_m


def embed_latent_subband_qim(
    signal: np.ndarray,
    sample_rate: int,
    bits: np.ndarray,
    *,
    delta: float = 0.45,
) -> np.ndarray:
    """Embed bits into interleaved speech-core (400-2800 Hz) log-energy pairs (codec-resilient latent proxy)."""
    x = np.asarray(signal, dtype=np.float64).copy()
    n_bits = len(bits)
    seg_len = len(x) // n_bits
    b0, b1 = _interleaved_core_masks(seg_len // 2 + 1, sample_rate, seg_len)

    for idx, bit in enumerate(bits):
        st = idx * seg_len
        ed = st + seg_len
        seg = x[st:ed]
        spec = np.fft.rfft(seg)
        e0 = float(np.mean(np.abs(spec[b0]) ** 2) + 1e-12)
        e1 = float(np.mean(np.abs(spec[b1]) ** 2) + 1e-12)
        ratio = float(np.log(e0 / e1))
        target = abs(delta) if int(bit) == 1 else -abs(delta)
        if (int(bit) == 1 and ratio < target) or (int(bit) == 0 and ratio > target):
            diff = target - ratio
            g0 = float(np.clip(np.exp(0.5 * diff), 0.45, 2.2))
            g1 = float(np.clip(np.exp(-0.5 * diff), 0.45, 2.2))
            spec[b0] *= g0
            spec[b1] *= g1
            x[st:ed] = np.fft.irfft(spec, n=len(seg))
    return np.clip(x, -1.0, 1.0)


def detect_latent_subband_qim(signal: np.ndarray, sample_rate: int, n_bits: int) -> np.ndarray:
    """Decode bits from the relative log-energy sign across interleaved speech-core subbands."""
    x = np.asarray(signal, dtype=np.float64)
    seg_len = len(x) // n_bits
    b0, b1 = _interleaved_core_masks(seg_len // 2 + 1, sample_rate, seg_len)
    decoded = np.zeros(n_bits, dtype=np.int64)
    for idx in range(n_bits):
        seg = x[idx * seg_len : (idx + 1) * seg_len]
        spec = np.fft.rfft(seg)
        e0 = float(np.mean(np.abs(spec[b0]) ** 2) + 1e-12)
        e1 = float(np.mean(np.abs(spec[b1]) ** 2) + 1e-12)
        decoded[idx] = 1 if e0 >= e1 else 0
    return decoded


def rvq_4stage_launder(
    signal: np.ndarray,
    sample_rate: int,
    *,
    num_stages: int = 4,
    codebook_size: int = 32,
    cutoff_hz: float = 3400.0,
    seed: int = 2026,
) -> np.ndarray:
    """Deterministic 4-stage Residual Vector Quantization + low-pass neural codec laundering attack."""
    x = np.asarray(signal, dtype=np.float64)
    # 1) Neural low-bitrate codec bandwidth compression (attenuates > 3.4 kHz strongly)
    full_spec = np.fft.rfft(x)
    full_freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    full_spec[full_freqs > cutoff_hz] *= 0.04
    bandlimited = np.fft.irfft(full_spec, n=len(x))

    # 2) Frame-level 4-stage RVQ on 20 ms DCT/FFT-compressed frames (dimension D=16)
    frame_len = int(round(0.02 * sample_rate))
    n_frames = len(bandlimited) // frame_len
    trimmed = bandlimited[: n_frames * frame_len].reshape(n_frames, frame_len)
    f_spec = np.fft.rfft(trimmed, axis=1)
    # Keep first 72 bins (up to 3.6 kHz) grouped into 18 blocks of 4 complex bins -> 36-dim real vector
    n_keep = min(72, f_spec.shape[1])
    z_real = np.concatenate([np.real(f_spec[:, :n_keep]), np.imag(f_spec[:, :n_keep])], axis=1)

    # Normalize vectors before deterministic multi-stage RVQ
    norms = np.linalg.norm(z_real, axis=1, keepdims=True) + 1e-8
    unit_z = z_real / norms

    rng = np.random.default_rng(seed)
    residual = unit_z.copy()
    recon_unit = np.zeros_like(unit_z)
    dim = unit_z.shape[1]

    for stage in range(num_stages):
        # Construct deterministic unit-scaled random codebook per stage + refine centroids by 1-step k-means
        scale = 0.65**stage
        cb = rng.normal(0.0, scale / np.sqrt(dim), size=(codebook_size, dim))
        # Nearest-neighbor assignment
        dists = (
            np.sum(residual**2, axis=1, keepdims=True)
            - 2.0 * (residual @ cb.T)
            + np.sum(cb**2, axis=1)[None, :]
        )
        assign = np.argmin(dists, axis=1)
        # Update non-empty centroids once on this utterance (simulates trained codec codebook)
        for k in range(codebook_size):
            members = residual[assign == k]
            if len(members) > 0:
                cb[k] = members.mean(axis=0)
        q_vec = cb[assign]
        recon_unit += q_vec
        residual = residual - q_vec

    recon_z = recon_unit * norms
    recon_spec = np.zeros_like(f_spec)
    recon_spec[:, :n_keep] = recon_z[:, :n_keep] + 1j * recon_z[:, n_keep:]
    recon_frames = np.fft.irfft(recon_spec, n=frame_len, axis=1)
    out = bandlimited.copy()
    out[: n_frames * frame_len] = recon_frames.reshape(-1)
    # Add subtle synthesis phase jitter typical of vocoder re-synthesis
    out += rng.normal(0.0, 0.002, size=out.shape)
    return np.clip(out, -1.0, 1.0)


def run_watermark_stress_test(wav_name: str = "zh_female_clean.wav") -> dict[str, Any]:
    """Compare high-band spread-spectrum vs latent subband QIM under 4-stage RVQ laundering."""
    wav_path = resolve_wav(wav_name)
    clean, sr = read_wav_mono(wav_path)
    payload = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int64)

    ss_wm = embed_highband_spread_spectrum(clean, sr, payload)
    ss_clean_ber = float(np.mean(detect_highband_spread_spectrum(ss_wm, sr, len(payload)) != payload))
    ss_laundered = rvq_4stage_launder(ss_wm, sr)
    ss_rvq_ber = float(np.mean(detect_highband_spread_spectrum(ss_laundered, sr, len(payload)) != payload))

    lat_wm = embed_latent_subband_qim(clean, sr, payload)
    lat_clean_ber = float(np.mean(detect_latent_subband_qim(lat_wm, sr, len(payload)) != payload))
    lat_laundered = rvq_4stage_launder(lat_wm, sr)
    lat_rvq_ber = float(np.mean(detect_latent_subband_qim(lat_laundered, sr, len(payload)) != payload))

    return {
        "source_wav": str(wav_path),
        "payload_bits": len(payload),
        "spread_spectrum_highband": {
            "embed_snr_db": round(_snr_db(clean, ss_wm), 2),
            "clean_ber": round(ss_clean_ber, 4),
            "post_4stage_rvq_ber": round(ss_rvq_ber, 4),
            "survived_rvq": ss_rvq_ber <= 0.125,
        },
        "latent_subband_qim": {
            "embed_snr_db": round(_snr_db(clean, lat_wm), 2),
            "clean_ber": round(lat_clean_ber, 4),
            "post_4stage_rvq_ber": round(lat_rvq_ber, 4),
            "survived_rvq": lat_rvq_ber <= 0.125,
        },
        "latent_outperforms_highband_under_rvq": lat_rvq_ber < ss_rvq_ber and lat_rvq_ber <= 0.125,
    }


if __name__ == "__main__":
    print(json.dumps(run_watermark_stress_test(), indent=2, ensure_ascii=False))
