"""Workshop 4: PartialSpoof splice localization & McAdams voice anonymization tradeoff.

1. PartialSpoof localization: constructs a real two-speaker spliced utterance
   from real WAV clips and localizes the tampered time span via frame-level
   spectral-envelope outlier scoring (pure NumPy).
2. McAdams anonymization: performs pure-NumPy Levinson-Durbin LPC pole
   extraction and raises pole angles to power ``alpha`` (McAdams coefficient),
   quantifying the privacy-shift vs intelligibility-preservation frontier.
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


def _frame_spectral_features(signal: np.ndarray, sample_rate: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    """Extract 4-D frame signature: sub-220Hz share, centroid, absolute 5-7.8kHz log-floor, log-RMS."""
    frame_len = int(round(frame_ms * sample_rate / 1000.0))
    hop_len = int(round(hop_ms * sample_rate / 1000.0))
    n_frames = max(1, (len(signal) - frame_len) // hop_len + 1)
    win = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)
    low_m = (freqs >= 75.0) & (freqs <= 220.0)
    hf_floor_m = (freqs >= 5000.0) & (freqs <= 7800.0)

    feats = np.zeros((n_frames, 4), dtype=np.float64)
    for i in range(n_frames):
        seg = signal[i * hop_len : i * hop_len + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-9
        pwr = mag * mag
        tot = float(np.sum(pwr)) + 1e-12
        feats[i, 0] = float(np.sum(pwr[low_m]) / tot)
        feats[i, 1] = float(np.sum(freqs * pwr) / tot) / 4000.0
        # Absolute 5-7.8 kHz log-power captures recording-channel / vocoder bandwidth discontinuity
        feats[i, 2] = float(np.log(float(np.mean(pwr[hf_floor_m])) + 1e-12))
        feats[i, 3] = float(np.log(np.sqrt(np.mean(seg * seg) + 1e-12)))
    return feats


def run_partial_spoof_localization(
    *,
    host_wav_name: str = "zh_female_clean.wav",
    spoof_wav_name: str = "zh_male_clean.wav",
    splice_start_s: float = 1.10,
    splice_end_s: float = 2.20,
) -> dict[str, Any]:
    """Splice a real second speaker into a host WAV and localize the spoofed interval."""
    host_path = resolve_wav(host_wav_name)
    spoof_path = resolve_wav(spoof_wav_name)
    host, sr = read_wav_mono(host_path)
    spoof, sr_s = read_wav_mono(spoof_path)
    if sr != sr_s:
        raise ValueError("Host and spoof WAV sample rates must match")

    st = int(round(splice_start_s * sr))
    ed = min(len(host), int(round(splice_end_s * sr)))
    splice_len = ed - st
    # Pick an active voiced slice from spoof speaker (skip leading silence) and match host RMS
    spoof_offset = min(int(0.6 * sr), max(0, len(spoof) - splice_len))
    spoof_seg = spoof[spoof_offset : spoof_offset + splice_len].copy()
    host_rms = float(np.sqrt(np.mean(host[st:ed] ** 2) + 1e-12))
    spoof_rms = float(np.sqrt(np.mean(spoof_seg**2) + 1e-12))
    spoof_seg = spoof_seg * (host_rms / spoof_rms)
    # Apply typical neural-TTS vocoder bandwidth roll-off (> 4.8 kHz attenuated)
    s_spec = np.fft.rfft(spoof_seg)
    s_freqs = np.fft.rfftfreq(len(spoof_seg), d=1.0 / sr)
    s_spec[s_freqs > 4800.0] *= 0.04
    spoof_seg = np.fft.irfft(s_spec, n=len(spoof_seg))

    spliced = host.copy()
    spliced[st:ed] = spoof_seg

    hop_ms = 10.0
    feats = _frame_spectral_features(spliced, sr, frame_ms=25.0, hop_ms=hop_ms)
    # Estimate host channel baseline from utterance edges (first/last 22% frames)
    n_f = len(feats)
    edge = max(10, int(0.22 * n_f))
    ref_hf = np.concatenate([feats[:edge, 2], feats[-edge:, 2]])
    hf_med = float(np.median(ref_hf))
    hf_mad = float(np.median(np.abs(ref_hf - hf_med))) + 0.25
    # Directional HF floor drop detects neural splice bandwidth discontinuity across voiced & pause frames
    z_dist = np.maximum(0.0, (hf_med - feats[:, 2]) / hf_mad)

    # Smooth with a 15-frame (150 ms) moving average and bridge short gaps (<= 150 ms)
    k = 15
    kernel = np.ones(k, dtype=np.float64) / k
    smooth_z = np.convolve(z_dist, kernel, mode="same")
    peak_z = float(np.max(smooth_z))
    mask = (smooth_z >= 0.45 * peak_z).copy()

    max_gap = 15
    idx = 0
    while idx < len(mask):
        if not mask[idx]:
            j = idx
            while j < len(mask) and not mask[j]:
                j += 1
            if idx > 0 and j < len(mask) and (j - idx) <= max_gap:
                mask[idx:j] = True
            idx = j
        else:
            idx += 1

    # Find longest contiguous positive span
    best_span = (0, 0)
    cur_start: int | None = None
    for idx, flag in enumerate(mask):
        if flag and cur_start is None:
            cur_start = idx
        elif not flag and cur_start is not None:
            if idx - cur_start > best_span[1] - best_span[0]:
                best_span = (cur_start, idx)
            cur_start = None
    if cur_start is not None and len(mask) - cur_start > best_span[1] - best_span[0]:
        best_span = (cur_start, len(mask))

    pred_start_ms = round(best_span[0] * hop_ms, 1)
    pred_end_ms = round(best_span[1] * hop_ms, 1)
    gt_start_ms = round(splice_start_s * 1000.0, 1)
    gt_end_ms = round(splice_end_s * 1000.0, 1)

    inter = max(0.0, min(pred_end_ms, gt_end_ms) - max(pred_start_ms, gt_start_ms))
    union = max(1e-6, (pred_end_ms - pred_start_ms) + (gt_end_ms - gt_start_ms) - inter)
    iou = round(inter / union, 4)
    return {
        "host_wav": str(host_path),
        "spoof_wav": str(spoof_path),
        "ground_truth_ms": [gt_start_ms, gt_end_ms],
        "predicted_ms": [pred_start_ms, pred_end_ms],
        "iou": iou,
        "localized_ok": iou >= 0.55,
    }


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker equations returning LPC polynomial [1, a_1, ..., a_p]."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    if r[0] <= 1e-12:
        return a
    e = float(r[0])
    for m in range(1, order + 1):
        acc = float(r[m]) + float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
        k = -acc / max(e, 1e-12)
        k = float(np.clip(k, -0.99, 0.99))
        a_prev = a[1:m].copy()
        a[1:m] = a_prev + k * a_prev[::-1]
        a[m] = k
        e *= max(1e-6, 1.0 - k * k)
    return a


def _lpc_filter_residual(frame: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Compute FIR analysis residual e[n] = sum_k a[k] x[n-k]."""
    return np.convolve(frame, a, mode="full")[: len(frame)]


def _lpc_synthesize(residual: np.ndarray, a_new: np.ndarray) -> np.ndarray:
    """Compute IIR all-pole synthesis y[n] = e[n] - sum_{k>=1} a_new[k] y[n-k]."""
    n = len(residual)
    order = len(a_new) - 1
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = residual[i]
        lim = min(order, i)
        for k in range(1, lim + 1):
            acc -= a_new[k] * y[i - k]
        y[i] = acc
    return y


def mcadams_anonymize(signal: np.ndarray, sample_rate: int, alpha: float, lpc_order: int = 12) -> np.ndarray:
    """Apply McAdams LPC pole-angle exponentiation ``phi' = phi^alpha`` frame-by-frame."""
    if abs(alpha - 1.0) < 1e-9:
        return np.asarray(signal, dtype=np.float64).copy()
    frame_len = int(round(0.025 * sample_rate))
    hop_len = frame_len // 2
    win = np.hanning(frame_len)
    n_frames = max(1, (len(signal) - frame_len) // hop_len + 1)
    out = np.zeros(len(signal), dtype=np.float64)
    wsum = np.zeros(len(signal), dtype=np.float64)

    for i in range(n_frames):
        st = i * hop_len
        seg = signal[st : st + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        windowed = seg * win
        acf = np.correlate(windowed, windowed, mode="full")[frame_len - 1 : frame_len + lpc_order]
        a = _levinson_durbin(acf, lpc_order)
        roots = np.roots(a)
        new_roots = []
        for r in roots:
            mag = min(0.985, float(np.abs(r)))
            ang = float(np.angle(r))
            if abs(np.imag(r)) > 1e-7:
                sign = 1.0 if ang >= 0.0 else -1.0
                # Map pole angle within (0, pi) nonlinearly via McAdams power law
                scaled = np.pi * ((abs(ang) / np.pi) ** alpha)
                new_ang = sign * float(np.clip(scaled, 0.02, np.pi - 0.02))
                new_roots.append(mag * np.exp(1j * new_ang))
            else:
                new_roots.append(r)
        a_new = np.real(np.poly(new_roots))
        res = _lpc_filter_residual(windowed, a)
        synth = _lpc_synthesize(res, a_new)
        # Match frame RMS to avoid gain spikes
        orig_rms = float(np.sqrt(np.mean(windowed**2) + 1e-12))
        syn_rms = float(np.sqrt(np.mean(synth**2) + 1e-12))
        synth = synth * (orig_rms / syn_rms) * win
        ed = min(len(signal), st + frame_len)
        out[st:ed] += synth[: ed - st]
        wsum[st:ed] += (win * win)[: ed - st]

    return np.clip(out / np.maximum(wsum, 1e-6), -1.0, 1.0)


def _privacy_and_intelligibility_metrics(ref: np.ndarray, anon: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute spectral-formant shift (privacy proxy) & temporal-envelope correlation (intelligibility proxy)."""
    n_fft = 512
    hop = 160
    win = np.hanning(n_fft)
    n_frames = max(1, (min(len(ref), len(anon)) - n_fft) // hop + 1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    speech_band = (freqs >= 200.0) & (freqs <= 3600.0)

    ref_env = np.zeros((n_frames, int(np.sum(speech_band))), dtype=np.float64)
    anon_env = np.zeros_like(ref_env)
    for i in range(n_frames):
        r_s = np.abs(np.fft.rfft(ref[i * hop : i * hop + n_fft] * win))[speech_band]
        a_s = np.abs(np.fft.rfft(anon[i * hop : i * hop + n_fft] * win))[speech_band]
        ref_env[i] = np.log(r_s + 1e-6)
        anon_env[i] = np.log(a_s + 1e-6)

    # Privacy proxy: cosine distance between mean log-spectral vocal-tract profiles
    v_ref = ref_env.mean(axis=0)
    v_anon = anon_env.mean(axis=0)
    v_ref = v_ref - v_ref.mean()
    v_anon = v_anon - v_anon.mean()
    cos_sim = float(
        np.dot(v_ref, v_anon)
        / (np.linalg.norm(v_ref) * np.linalg.norm(v_anon) + 1e-12)
    )
    privacy_shift = round(float(np.clip(1.0 - cos_sim, 0.0, 2.0)), 4)

    # Intelligibility proxy: temporal modulation correlation across speech-band frames
    t_ref = ref_env.mean(axis=1)
    t_anon = anon_env.mean(axis=1)
    corr = float(
        np.corrcoef(t_ref, t_anon)[0, 1]
    ) if np.std(t_ref) > 1e-9 and np.std(t_anon) > 1e-9 else 1.0
    intelligibility_proxy = round(float(np.clip(corr, -1.0, 1.0)), 4)
    return privacy_shift, intelligibility_proxy


def run_mcadams_privacy_tradeoff(
    *,
    wav_name: str = "zh_female_clean.wav",
    alphas: tuple[float, ...] = (1.0, 0.90, 0.80, 0.72),
) -> dict[str, Any]:
    """Sweep McAdams coefficient alpha on a real speech WAV and return privacy-vs-intelligibility curve."""
    wav_path = resolve_wav(wav_name)
    full_audio, sr = read_wav_mono(wav_path)
    # Use 1.2 s voiced slice for fast deterministic CPU sweep (< 0.25 s total)
    clip = full_audio[: int(1.2 * sr)]
    sweep: list[dict[str, Any]] = []
    for alpha in alphas:
        anon = mcadams_anonymize(clip, sr, alpha=alpha)
        priv, intel = _privacy_and_intelligibility_metrics(clip, anon, sr)
        sweep.append(
            {
                "alpha": alpha,
                "vocal_tract_shift": priv,
                "intelligibility_proxy": intel,
            }
        )
    # Verify monotonic privacy increase as alpha moves away from 1.0 and smooth intelligibility tradeoff
    monotonic_privacy = (
        sweep[-1]["vocal_tract_shift"] > sweep[2]["vocal_tract_shift"]
        > sweep[1]["vocal_tract_shift"] > sweep[0]["vocal_tract_shift"]
    )
    monotonic_intel_tradeoff = (
        sweep[0]["intelligibility_proxy"] > sweep[1]["intelligibility_proxy"] >= 0.78
        and sweep[2]["intelligibility_proxy"] >= 0.70
        and sweep[2]["intelligibility_proxy"] > sweep[-1]["intelligibility_proxy"]
    )
    return {
        "source_wav": str(wav_path),
        "sweep": sweep,
        "tradeoff_verified": monotonic_privacy and monotonic_intel_tradeoff,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "partial_spoof": run_partial_spoof_localization(),
                "mcadams_anonymization": run_mcadams_privacy_tradeoff(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
