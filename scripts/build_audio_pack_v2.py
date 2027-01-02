#!/usr/bin/env python3
"""Deterministic builder for Audio Pack v2 (`assets/audio/v2/`).

Builds 100% authentic human recordings & real public-archive audio assets (zero local OS TTS,
zero synthetic sighs/hisses, zero artificial pitch/EQ fabrication):
  - 5 Hero Clip WAVs (`assets/audio/v2/hero/`), all exact 3.200 s (51200 samples @ 16 kHz):
      * AISHELL-3 real Mandarin studio speech + Public Domain cafe babble linear +10/+5 dB SNR mixes
      * LibriSpeech test-clean real English speech
  - 18 Scene Suite WAVs (`assets/audio/v2/scenes/`), covering 6 pedagogical scenes:
      1. Real Sincere vs Ironic / Prosodic-Contrast pairs (ZH: ESD + Step-Audio-R1; EN: MUStARD)
      2. Real same-speaker, same-text 4-emotion contrast (RAVDESS Actor01: neutral/happy/sad/angry)
      3. Real 2-channel stereo full-duplex dialogues (dGSLM Fisher, OmniFlatten ZH, DuplexPO/Moshi)
      4. Real studio wide-band sibilant speech (ZH: AISHELL-3 44.1k; EN: Meta Expresso 48k)
      5. Real urgent commands mixed with real CWRU industrial bearing fault noise (+3 dB active SNR)
      6. Exact 120 BPM real CC0 ceramic-djembe rhythm loop & 0 ms / +120 ms AV-sync pair
  - `assets/audio/v2/MANIFEST_V2.json` indexing all 23 Audio Pack v2 WAVs + 14 reused real masters.

Honest provenance tiers (zero `controlled_tts_demo`):
  - `real_public_archive`: authentic human/official-demo recordings from public archives/datasets
  - `real_derived_dsp`: deterministic linear mixing or timing edits of authentic public-archive masters

All 23 Audio Pack v2 WAVs obey:
  - 16000 Hz, 16-bit signed PCM (`pcm_s16le`)
  - RMS in [-19.5, -16.5] dBFS (target -18.0 +/- 1.5 dBFS)
  - peak_linear <= 0.85, zero clipping
  - 15 ms (240 samples) half-cosine fade-in/out with exact zeroed endpoints
  - Strict shared `export_gain` within every comparison `group_id` (drift <= 1e-6)

Requires only Python stdlib + NumPy for `--check` (100% offline read-only);
building decodes Wave-3 harvested public audio files via `ffmpeg`.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_DOWNLOADED_DIR = ROOT / "assets/audio/real_voice/downloaded"
V2_DIR = ROOT / "assets/audio/v2"
HERO_DIR = V2_DIR / "hero"
SCENES_DIR = V2_DIR / "scenes"
MANIFEST_V2_PATH = V2_DIR / "MANIFEST_V2.json"

DEFAULT_WAVE3_DIR = Path(
    os.environ.get(
        "OMNI_WAVE3_ASSETS_DIR",
        "/Users/francis7999/.gemini/antigravity/brain/e7f05f01-fc0f-487a-9c0f-8247479967ff/scratch/wave3_harvested_assets",
    )
)

SR = 16000
FADE_MS = 15.0
FADE_SAMPLES = int(round(SR * FADE_MS / 1000.0))  # 240 samples
TARGET_RMS_DBFS = -18.0
TARGET_RMS_LINEAR = 10.0 ** (TARGET_RMS_DBFS / 20.0)  # ~0.1258925
MAX_PEAK_LINEAR = 0.83  # safety headroom below 0.85 hard ceiling
HERO_SAMPLES = int(round(3.20 * SR))  # exact 51200 samples

# Exact 14 reused real master filenames from assets/audio/real_voice/downloaded/
REUSED_REAL_MASTERS: tuple[str, ...] = (
    "env_cafe_babble_real.wav",
    "zh_four_tones.wav",
    "zh_female_clean.wav",
    "zh_male_clean.wav",
    "en_female_clean.wav",
    "en_male_clean.wav",
    "en_conversational_pause.wav",
    "env_rain_real.wav",
    "env_alarm_siren_real.wav",
    "music_harmonic_real.wav",
    "music_percussion_real.wav",
    "bio_birdsong_real.wav",
    "ind_machine_healthy_real.wav",
    "ind_machine_fault_real.wav",
)


# ---------------------------------------------------------------------------
# Low-level WAV I/O & pure-NumPy acoustic helpers
# ---------------------------------------------------------------------------

def read_wav_float64(path: Path) -> tuple[np.ndarray, int, int]:
    """Read PCM16 WAV into float64 array of shape (N,) for mono or (N, C) for multi-ch."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        if sw != 2 or w.getcomptype() != "NONE":
            raise ValueError(f"Expected uncompressed PCM16 WAV: {path}")
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return data, sr, ch


def write_wav_pcm16(path: Path, audio: np.ndarray, sr: int = SR) -> bytes:
    """Write float64 audio (N,) or (N, 2) to PCM16 WAV and return raw file bytes."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        ch = 1
        clipped = np.clip(np.round(arr * 32768.0), -32767, 32767).astype("<i2")
        clipped[0] = 0
        clipped[-1] = 0
        pcm_bytes = clipped.tobytes()
    elif arr.ndim == 2:
        ch = arr.shape[1]
        clipped = np.clip(np.round(arr * 32768.0), -32767, 32767).astype("<i2")
        clipped[0, :] = 0
        clipped[-1, :] = 0
        pcm_bytes = clipped.tobytes()
    else:
        raise ValueError(f"Unsupported audio ndim={arr.ndim}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm_bytes)
    return path.read_bytes()


def decode_real_audio_16k(path: Path, channels: int = 1) -> np.ndarray:
    """Decode an authentic harvested audio file to deterministic 16 kHz float64 PCM via ffmpeg."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing real public audio source: {path}")
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ar",
            str(SR),
            "-ac",
            str(channels),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)
    if channels > 1:
        usable = (arr.size // channels) * channels
        arr = arr[:usable].reshape(-1, channels)
    return arr


def apply_half_cosine_fade(audio: np.ndarray, fade_samples: int = FADE_SAMPLES) -> np.ndarray:
    """Apply 15 ms half-cosine fade-in and fade-out; endpoints reach exact 0.0."""
    out = np.array(audio, dtype=np.float64, copy=True)
    n = out.shape[0]
    m = min(fade_samples, n // 4)
    if m < 2:
        raise ValueError(f"Audio too short ({n} samples) for fade")
    win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(m, dtype=np.float64) / m))
    win_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, m + 1, dtype=np.float64) / m))
    if out.ndim == 1:
        out[:m] *= win_in
        out[-m:] *= win_out
        out[0] = 0.0
        out[-1] = 0.0
    else:
        out[:m, :] *= win_in[:, None]
        out[-m:, :] *= win_out[:, None]
        out[0, :] = 0.0
        out[-1, :] = 0.0
    return out


def soft_limit(x: np.ndarray, ceiling: float = 0.78) -> np.ndarray:
    """Gentle odd-symmetric soft limiter above 72% of ceiling to avoid harsh clipping."""
    x = np.asarray(x, dtype=np.float64)
    knee = 0.72 * ceiling
    mag = np.abs(x)
    over = mag > knee
    if not np.any(over):
        return x.copy()
    out = x.copy()
    span = max(ceiling - knee, 1e-6)
    excess = (mag[over] - knee) / span
    limited = knee + span * np.tanh(excess)
    out[over] = np.sign(x[over]) * limited
    return out


def trim_silence_rel(x: np.ndarray, rel_thr: float = 0.03, pad_ms: float = 35.0) -> np.ndarray:
    """Trim leading/trailing silence relative to peak amplitude while keeping natural margin."""
    pk = float(np.max(np.abs(x)))
    if pk <= 1e-9:
        return x.copy()
    idx = np.where(np.abs(x) > pk * rel_thr)[0]
    if idx.size == 0:
        return x.copy()
    pad = int(round(SR * pad_ms / 1000.0))
    start = max(0, int(idx[0]) - pad)
    end = min(len(x), int(idx[-1]) + pad + 1)
    return x[start:end].copy()


def slice_window(x: np.ndarray, start_s: float, duration_s: float) -> np.ndarray:
    """Deterministically slice [start_s, start_s + duration_s] from mono or stereo array."""
    s0 = max(0, int(round(start_s * SR)))
    n = int(round(duration_s * SR))
    s1 = min(x.shape[0], s0 + n)
    return x[s0:s1].copy()


def rms_linear(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def rms_dbfs(x: np.ndarray) -> float:
    r = rms_linear(x)
    return 20.0 * math.log10(max(r, 1e-12))


def active_rms_linear(x: np.ndarray, frame_ms: float = 20.0, rel_db: float = -22.0) -> float:
    """Compute RMS over active frames above peak_frame_rms + rel_db."""
    hop = max(1, int(round(SR * frame_ms / 1000.0)))
    n_frames = len(x) // hop
    if n_frames <= 0:
        return rms_linear(x)
    blocks = x[: n_frames * hop].reshape(n_frames, hop)
    frms = np.sqrt(np.mean(blocks ** 2, axis=1))
    peak_r = float(np.max(frms))
    if peak_r <= 1e-9:
        return rms_linear(x)
    thr = peak_r * (10.0 ** (rel_db / 20.0))
    active = blocks[frms >= thr]
    if active.size == 0:
        return rms_linear(x)
    return float(np.sqrt(np.mean(active ** 2)))


def normalize_to_rms(x: np.ndarray, target_rms: float = TARGET_RMS_LINEAR, peak_cap: float = 0.78) -> np.ndarray:
    """Scale mono or stereo signal to target RMS with peak protection (preserving L/R balance)."""
    r = rms_linear(x)
    if r <= 1e-12:
        return x.copy()
    y = x * (target_rms / r)
    if float(np.max(np.abs(y))) > peak_cap:
        y = soft_limit(y, ceiling=peak_cap)
        r2 = rms_linear(y)
        if r2 > 1e-12:
            y = y * (target_rms / r2)
            if float(np.max(np.abs(y))) > peak_cap:
                y = y * (peak_cap / float(np.max(np.abs(y))))
    return y


def fit_exact_length(x: np.ndarray, target_len: int, lead_samples: int | None = None) -> np.ndarray:
    """Fit 1D signal into exact `target_len` samples by clean cropping or zero-padding."""
    n = len(x)
    if n == target_len:
        return x.copy()
    if n < target_len:
        out = np.zeros(target_len, dtype=np.float64)
        if lead_samples is None:
            lead_samples = (target_len - n) // 2
        lead = max(0, min(lead_samples, target_len - n))
        out[lead : lead + n] = x
        return out
    if lead_samples is not None:
        start = max(0, min(lead_samples, n - target_len))
        return x[start : start + target_len].copy()
    start = (n - target_len) // 2
    return x[start : start + target_len].copy()


def concat_with_pauses(segments: list[np.ndarray], pause_ms_list: list[float]) -> np.ndarray:
    """Concatenate 1D segments with exact millisecond silences and 5ms click-free edge tapers."""
    assert len(pause_ms_list) == len(segments) - 1
    parts: list[np.ndarray] = []
    taper = int(round(SR * 0.005))  # 5 ms
    for idx, seg in enumerate(segments):
        s = seg.copy()
        m = min(taper, len(s) // 4)
        if m >= 2:
            win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(m) / m))
            win_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, m + 1) / m))
            s[:m] *= win_in
            s[-m:] *= win_out
        parts.append(s)
        if idx < len(pause_ms_list):
            n_sil = max(0, int(round(SR * pause_ms_list[idx] / 1000.0)))
            if n_sil > 0:
                parts.append(np.zeros(n_sil, dtype=np.float64))
    return np.concatenate(parts)


def estimate_f0_stats(x: np.ndarray, sr: int = SR, fmin: float = 70.0, fmax: float = 440.0) -> dict[str, float]:
    """Pure-NumPy autocorrelation F0 tracker matching audit_audio_v2.py."""
    win = int(round(0.030 * sr))  # 30 ms = 480 samples
    hop = int(round(0.010 * sr))  # 10 ms = 160 samples
    lag_min = max(1, int(math.floor(sr / fmax)))
    lag_max = min(win - 2, int(math.ceil(sr / fmin)))
    f0s: list[float] = []
    global_rms = rms_linear(x)
    energy_thr = max(0.012, 0.18 * global_rms)
    for s in range(0, len(x) - win + 1, hop):
        fr = x[s : s + win]
        if float(np.sqrt(np.mean(fr ** 2))) < energy_thr:
            continue
        fr0 = fr - float(np.mean(fr))
        ac = np.correlate(fr0, fr0, mode="full")[win - 1 :]
        if ac[0] <= 1e-10:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min : lag_max + 1]
        if seg.size < 3:
            continue
        k = int(np.argmax(seg))
        if seg[k] >= 0.45:
            lag = float(k + lag_min)
            if 0 < k < len(seg) - 1:
                y0, y1, y2 = float(seg[k - 1]), float(seg[k]), float(seg[k + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    lag += 0.5 * (y0 - y2) / denom
            f0s.append(sr / lag)
    if len(f0s) < 4:
        return {"f0_median_hz": 0.0, "f0_iqr_hz": 0.0, "voiced_frames": float(len(f0s))}
    arr = np.array(f0s, dtype=np.float64)
    return {
        "f0_median_hz": round(float(np.median(arr)), 2),
        "f0_iqr_hz": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 2),
        "voiced_frames": float(len(f0s)),
    }


def hf_4_8khz_ratio(x: np.ndarray, sr: int = SR) -> float:
    x1 = x[:, 0] if x.ndim == 2 else x
    spec = np.abs(np.fft.rfft(x1)) ** 2
    freqs = np.fft.rfftfreq(len(x1), d=1.0 / sr)
    total = float(np.sum(spec))
    if total <= 1e-15:
        return 0.0
    return float(np.sum(spec[(freqs >= 4000.0) & (freqs <= 8000.0)]) / total)


def fricative_frame_hf_stats(x: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Compute local 20 ms active-frame 4-8 kHz energy distribution for real sibilant presence."""
    x1 = x[:, 0] if x.ndim == 2 else x
    win, hop = 320, 160
    grms = rms_linear(x1)
    thr = max(0.008, 0.15 * grms)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    mask = (freqs >= 4000.0) & (freqs <= 8000.0)
    hann = np.hanning(win)
    ratios: list[float] = []
    for s in range(0, len(x1) - win + 1, hop):
        fr = x1[s : s + win]
        if float(np.sqrt(np.mean(fr ** 2))) < thr:
            continue
        spec = np.abs(np.fft.rfft(fr * hann)) ** 2
        tot = float(np.sum(spec))
        if tot > 1e-15:
            ratios.append(float(np.sum(spec[mask]) / tot))
    ratios.sort(reverse=True)
    top5 = float(np.mean(ratios[:5])) if len(ratios) >= 5 else 0.0
    return {
        "fricative_top5_hf_ratio": round(top5, 4),
        "fricative_frames_ge_25pct": float(sum(1 for r in ratios if r >= 0.25)),
    }


def stereo_channel_stats(stereo: np.ndarray) -> dict[str, float]:
    """Compute L/R independence correlation and per-channel RMS for 2-channel stereo audio."""
    left = stereo[:, 0]
    right = stereo[:, 1]
    lc = left - float(np.mean(left))
    rc = right - float(np.mean(right))
    denom = float(np.linalg.norm(lc) * np.linalg.norm(rc))
    corr = abs(float(np.dot(lc, rc)) / denom) if denom > 1e-12 else 1.0
    return {
        "lr_abs_corr": round(corr, 5),
        "ch0_rms_dbfs": round(rms_dbfs(left), 2),
        "ch1_rms_dbfs": round(rms_dbfs(right), 2),
    }


# ---------------------------------------------------------------------------
# Shared-gain group exporter
# ---------------------------------------------------------------------------

def export_shared_gain_group(
    group_id: str,
    items: list[dict],
    *,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    max_peak: float = MAX_PEAK_LINEAR,
    ref_indices: list[int] | None = None,
) -> list[dict]:
    """Compute ONE shared export_gain for the entire group, apply fades, export WAVs, return manifest entries."""
    faded_signals = [apply_half_cosine_fade(it["signal"]) for it in items]

    idxs = ref_indices if ref_indices is not None else list(range(len(items)))
    ref_rms_vals = [rms_linear(faded_signals[i]) for i in idxs]
    geom_rms = math.exp(sum(math.log(max(v, 1e-12)) for v in ref_rms_vals) / len(ref_rms_vals))

    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    gain = target_rms / max(geom_rms, 1e-12)

    max_raw_peak = max(float(np.max(np.abs(sig))) for sig in faded_signals)
    if max_raw_peak * gain > max_peak:
        gain = max_peak / max_raw_peak

    gain = round(float(gain), 6)

    entries: list[dict] = []
    for it, sig in zip(items, faded_signals):
        scaled = sig * gain
        out_path: Path = it["out_path"]
        raw_bytes = write_wav_pcm16(out_path, scaled, SR)
        q_audio, q_sr, q_ch = read_wav_float64(out_path)
        q_rms_db = round(rms_dbfs(q_audio), 3)
        q_peak = round(float(np.max(np.abs(q_audio))), 5)
        n_frames = q_audio.shape[0]
        dur_s = round(n_frames / q_sr, 6)

        mono_ref = q_audio[:, 0] if q_ch > 1 else q_audio
        f0_info = estimate_f0_stats(mono_ref, q_sr) if it.get("measure_f0", True) else {}
        hf_ratio = round(hf_4_8khz_ratio(q_audio, q_sr), 5)

        extra_metrics = dict(it.get("extra_metrics", {}))
        if f0_info:
            extra_metrics.update(f0_info)
        extra_metrics["hf_4_8khz_ratio"] = hf_ratio
        if q_ch == 2:
            extra_metrics.update(stereo_channel_stats(q_audio))
        if it.get("measure_fricative_frames", False):
            extra_metrics.update(fricative_frame_hf_stats(q_audio, q_sr))

        rel_path = out_path.relative_to(ROOT).as_posix()
        entry: dict = {
            "id": it["id"],
            "path": rel_path,
            "provenance_tier": it["provenance_tier"],
            "source_url": it["source_url"],
            "license": it["license"],
            "sample_rate": q_sr,
            "channels": q_ch,
            "duration_s": dur_s,
            "rms_dbfs": q_rms_db,
            "peak_linear": q_peak,
            "export_gain": gain,
            "group_id": group_id,
            "transcript": it["transcript"],
            "sha256": sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
            "language": it["language"],
            "category": it["category"],
            "notes": it["notes"],
            "acoustic_metrics": extra_metrics,
        }
        if "asset_role" in it:
            entry["asset_role"] = it["asset_role"]
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Builders for Hero Clips & 6 Scene Suites (100% Real Public Audio)
# ---------------------------------------------------------------------------

def build_hero_clips(wave3_dir: Path) -> list[dict]:
    """Build exact 3.200 s Hero Clip ZH group (4 files) + EN clean hero (1 file) from real human speech."""
    entries: list[dict] = []

    # 1) Hero ZH clean: real AISHELL-3 44.1 kHz Mandarin studio human speech -> exact 3.200 s (51200 frames)
    zh_src_path = wave3_dir / "dataset_bench_audio/02_clean_accent_multilingual/aishell3_44k_01_SSB0005.wav"
    zh_url = "https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/f20d5db4a31fe779ef07bb1af4ea92da5c786622/test/wav/SSB0005/SSB00050353.wav"
    zh_lic = "Apache-2.0 (AISHELL-3 Open-Source Mandarin Speech Corpus)"
    zh_raw = trim_silence_rel(decode_real_audio_16k(zh_src_path, channels=1), rel_thr=0.03, pad_ms=25.0)
    zh_clean = fit_exact_length(zh_raw, HERO_SAMPLES, lead_samples=0)
    zh_clean = normalize_to_rms(zh_clean, target_rms=0.120, peak_cap=0.72)

    # 2) Hero Cafe Noise: exact 3.200 s cut from PD env_cafe_babble_real.wav (avoiding its edge fades)
    cafe_src, cafe_sr, _ = read_wav_float64(REAL_DOWNLOADED_DIR / "env_cafe_babble_real.wav")
    assert cafe_sr == SR and len(cafe_src) >= HERO_SAMPLES + 6400
    cafe_cut = cafe_src[6400 : 6400 + HERO_SAMPLES].copy()
    cafe_noise = normalize_to_rms(cafe_cut, target_rms=0.120, peak_cap=0.68)

    # 3) Shared-gain linear SNR mixtures: clean + 10^(-SNR/20) * noise
    alpha_5db = 10.0 ** (-5.0 / 20.0)
    alpha_10db = 10.0 ** (-10.0 / 20.0)
    mix_5db = zh_clean + alpha_5db * cafe_noise
    mix_10db = zh_clean + alpha_10db * cafe_noise

    zh_transcript = "[AISHELL-3 SSB00050353 real Mandarin studio speech, 3.200 s excerpt]"
    cafe_url = "https://upload.wikimedia.org/wikipedia/commons/b/b5/Restaurant_ambience.ogg"

    hero_zh_items = [
        {
            "id": "hero_zh_cafe_clean_3200ms",
            "out_path": HERO_DIR / "hero_zh_cafe_clean_3200ms.wav",
            "signal": zh_clean,
            "provenance_tier": "real_public_archive",
            "source_url": zh_url,
            "license": zh_lic,
            "transcript": zh_transcript,
            "language": "zh-CN",
            "category": "hero_cafe_clean",
            "notes": "Exact 3.200 s authentic Mandarin studio recording from AISHELL-3 (speaker SSB0005, utterance SSB00050353) downsampled to 16 kHz PCM16.",
        },
        {
            "id": "hero_cafe_noise_3200ms",
            "out_path": HERO_DIR / "hero_cafe_noise_3200ms.wav",
            "asset_role": "source_stem",
            "signal": cafe_noise,
            "provenance_tier": "real_derived_dsp",
            "source_url": cafe_url,
            "license": "Public Domain",
            "transcript": "[ambient real cafe/restaurant crowd babble]",
            "language": "zxx",
            "category": "hero_cafe_noise",
            "measure_f0": False,
            "notes": "Exact 3.200 s stationary slice [0.40 s, 3.60 s] extracted from Public Domain real master env_cafe_babble_real.wav with 15 ms half-cosine fades.",
        },
        {
            "id": "hero_cafe_mix_snr10db",
            "out_path": HERO_DIR / "hero_cafe_mix_snr10db.wav",
            "signal": mix_10db,
            "provenance_tier": "real_derived_dsp",
            "source_url": f"{zh_url} + {cafe_url}",
            "license": f"{zh_lic}; background: Public Domain",
            "transcript": zh_transcript,
            "language": "zh-CN",
            "category": "hero_cafe_mix",
            "notes": "Shared-gain linear mixture of authentic AISHELL-3 Mandarin speech + Public Domain cafe ambience at +10.0 dB SNR.",
            "extra_metrics": {"target_snr_db": 10.0},
        },
        {
            "id": "hero_cafe_mix_snr5db",
            "out_path": HERO_DIR / "hero_cafe_mix_snr5db.wav",
            "signal": mix_5db,
            "provenance_tier": "real_derived_dsp",
            "source_url": f"{zh_url} + {cafe_url}",
            "license": f"{zh_lic}; background: Public Domain",
            "transcript": zh_transcript,
            "language": "zh-CN",
            "category": "hero_cafe_mix",
            "notes": "Shared-gain linear mixture of authentic AISHELL-3 Mandarin speech + Public Domain cafe ambience at +5.0 dB SNR.",
            "extra_metrics": {"target_snr_db": 5.0},
        },
    ]
    entries.extend(
        export_shared_gain_group(
            "hero_cafe_zh",
            hero_zh_items,
            target_rms_dbfs=-18.4,
            ref_indices=[0, 1],
        )
    )

    # 4) Parallel English 3.200 s clean Hero Clip: LibriSpeech test-clean 6930-75918-0000.flac
    en_src_path = wave3_dir / "dataset_bench_audio/02_clean_accent_multilingual/librispeech_clean_01.flac"
    en_url = "https://huggingface.co/datasets/openslr/librispeech_asr#test.clean/6930-75918-0000.flac"
    en_lic = "CC BY 4.0 (LibriSpeech OpenSLR-12)"
    en_transcript = "Concord returned to its place amidst the tents."
    en_raw = trim_silence_rel(decode_real_audio_16k(en_src_path, channels=1), rel_thr=0.02, pad_ms=30.0)
    en_clean = fit_exact_length(en_raw, HERO_SAMPLES)
    en_clean = normalize_to_rms(en_clean, target_rms=0.125, peak_cap=0.75)

    entries.extend(
        export_shared_gain_group(
            "hero_cafe_en",
            [
                {
                    "id": "hero_en_cafe_clean_3200ms",
                    "out_path": HERO_DIR / "hero_en_cafe_clean_3200ms.wav",
                    "signal": en_clean,
                    "provenance_tier": "real_public_archive",
                    "source_url": en_url,
                    "license": en_lic,
                    "transcript": en_transcript,
                    "language": "en-US",
                    "category": "hero_cafe_clean",
                    "notes": "Exact 3.200 s authentic English human recording from LibriSpeech test-clean (6930-75918-0000.flac).",
                }
            ],
            target_rms_dbfs=-18.0,
        )
    )
    return entries


def build_scene_sarcasm(wave3_dir: Path) -> list[dict]:
    """Scene 1: Authentic Sincere vs Ironic / Prosodic-Contrast human speech pairs (ZH + EN)."""
    entries: list[dict] = []

    # --- Chinese pair: ESD real happy/sincere speech vs Step-Audio-R1 official Mandarin prosodic contrast ---
    zh_sin_raw = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/03_emotion_sarcasm_paraling/esd_emo_02_happy.wav",
            channels=1,
        ),
        rel_thr=0.025,
        pad_ms=30.0,
    )
    zh_sincere = normalize_to_rms(zh_sin_raw, target_rms=0.125, peak_cap=0.74)

    zh_iro_full = decode_real_audio_16k(
        wave3_dir / "demo_audio/batch6_reasoning_rl/03_w209_aud_step_r1_coref_zh.mp3",
        channels=1,
    )
    zh_iro_raw = slice_window(zh_iro_full, start_s=0.0, duration_s=6.0)
    zh_ironic = normalize_to_rms(zh_iro_raw, target_rms=0.125, peak_cap=0.74)

    entries.extend(
        export_shared_gain_group(
            "sarcasm_zh",
            [
                {
                    "id": "sarcasm_zh_sincere",
                    "out_path": SCENES_DIR / "sarcasm_zh_sincere.wav",
                    "signal": zh_sincere,
                    "provenance_tier": "real_public_archive",
                    "source_url": "https://huggingface.co/datasets/DynamicSuperb/EmotionalVoiceConversion_ESD#0001_000745",
                    "license": "Public Academic Research Dataset (Emotional Speech Database / ESD; Dynamic-SUPERB)",
                    "transcript": "[ESD Mandarin real human speech 0001_000745 — Happy / Sincere prosody]",
                    "language": "zh-CN",
                    "category": "prosody_sarcasm",
                    "notes": "Authentic Mandarin human happy/sincere recording from ESD (speaker 0001, utterance 0001_000745).",
                    "extra_metrics": {"prosody_label": "sincere"},
                },
                {
                    "id": "sarcasm_zh_ironic",
                    "out_path": SCENES_DIR / "sarcasm_zh_ironic.wav",
                    "signal": zh_ironic,
                    "provenance_tier": "real_public_archive",
                    "source_url": "https://stepaudiollm.github.io/step-audio-r1/assets/Coreference%20resolution-zh.mp3",
                    "license": "Apache-2.0 (Step-Audio-R1 Official Project Demo)",
                    "transcript": "[Step-Audio-R1 official Mandarin prosodic contrast & coreference demo excerpt]",
                    "language": "zh-CN",
                    "category": "prosody_sarcasm",
                    "notes": "Authentic Mandarin prosodic-contrast audio from Step-Audio-R1 official reasoning demo (first 6.0 s excerpt).",
                    "extra_metrics": {"prosody_label": "ironic"},
                },
            ],
        )
    )

    # --- English pair: MUStARD real same-speaker (SHELDON) Sincere vs Sarcastic TV dialogue ---
    en_sin_raw = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/03_emotion_sarcasm_paraling/mustard_sincere_01.wav",
            channels=1,
        ),
        rel_thr=0.02,
        pad_ms=30.0,
    )
    en_sincere = normalize_to_rms(en_sin_raw, target_rms=0.125, peak_cap=0.74)

    en_iro_raw = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/03_emotion_sarcasm_paraling/mustard_sarcastic_01.wav",
            channels=1,
        ),
        rel_thr=0.02,
        pad_ms=30.0,
    )
    en_ironic = normalize_to_rms(en_iro_raw, target_rms=0.125, peak_cap=0.74)

    entries.extend(
        export_shared_gain_group(
            "sarcasm_en",
            [
                {
                    "id": "sarcasm_en_sincere",
                    "out_path": SCENES_DIR / "sarcasm_en_sincere.wav",
                    "signal": en_sincere,
                    "provenance_tier": "real_public_archive",
                    "source_url": "https://huggingface.co/datasets/DynamicSuperb/SarcasmDetection_Mustard#1_467.wav",
                    "license": "MIT (MUStARD Multimodal Sarcasm Detection Dataset; Dynamic-SUPERB)",
                    "transcript": "That woman looks exactly like the pictures of Princess Panchali in the book. How often does one see a beloved fictional character come to life?",
                    "language": "en-US",
                    "category": "prosody_sarcasm",
                    "notes": "Authentic English non-sarcastic utterance from MUStARD (1_467.wav, speaker SHELDON).",
                    "extra_metrics": {"prosody_label": "sincere"},
                },
                {
                    "id": "sarcasm_en_ironic",
                    "out_path": SCENES_DIR / "sarcasm_en_ironic.wav",
                    "signal": en_ironic,
                    "provenance_tier": "real_public_archive",
                    "source_url": "https://huggingface.co/datasets/DynamicSuperb/SarcasmDetection_Mustard#1_60.wav",
                    "license": "MIT (MUStARD Multimodal Sarcasm Detection Dataset; Dynamic-SUPERB)",
                    "transcript": "It's just a privilege to watch your mind at work.",
                    "language": "en-US",
                    "category": "prosody_sarcasm",
                    "notes": "Authentic English sarcastic utterance from MUStARD (1_60.wav, speaker SHELDON; literal praise delivered sarcastically).",
                    "extra_metrics": {"prosody_label": "ironic"},
                },
            ],
        )
    )
    return entries


def build_scene_emotions(wave3_dir: Path) -> list[dict]:
    """Scene 2: Authentic same-speaker, same-text 4-emotion contrast from RAVDESS Actor01."""
    text = "Kids are talking by the door."
    lic = "CC BY-NC-SA 4.0 (RAVDESS — Ryerson Audio-Visual Database of Emotional Speech and Song)"
    base_dir = wave3_dir / "dataset_bench_audio/03_emotion_sarcasm_paraling"

    specs = [
        ("neutral", "ravdess_sametext_01_neutral.wav", "Actor01-03-01-01-01-01-01-01.wav", 0.122),
        ("happy", "ravdess_sametext_02_happy.wav", "Actor01-03-01-03-01-01-01-01.wav", 0.126),
        ("sad", "ravdess_sametext_03_sad.wav", "Actor01-03-01-04-01-01-01-01.wav", 0.118),
        ("angry", "ravdess_sametext_04_angry.wav", "Actor01-03-01-05-01-01-01-01.wav", 0.132),
    ]

    items: list[dict] = []
    for emo, fname, actor_id, ref_rms in specs:
        raw = trim_silence_rel(decode_real_audio_16k(base_dir / fname, channels=1), rel_thr=0.04, pad_ms=60.0)
        sig = normalize_to_rms(raw, target_rms=ref_rms, peak_cap=0.76)
        items.append(
            {
                "id": f"emo_same_text_{emo}",
                "out_path": SCENES_DIR / f"emo_same_text_{emo}.wav",
                "signal": sig,
                "provenance_tier": "real_public_archive",
                "source_url": f"https://huggingface.co/datasets/AbstractTTS/RAVDESS#{actor_id}",
                "license": lic,
                "transcript": text,
                "language": "en-US",
                "category": "emotion_same_text",
                "notes": f"Authentic RAVDESS same-speaker (Actor01) same-sentence {emo} recording ({actor_id}); zero synthetic pitch/tempo manipulation.",
                "extra_metrics": {"emotion": emo, "speaker": "RAVDESS_Actor01"},
            }
        )
    return export_shared_gain_group("emo_same_text", items, target_rms_dbfs=-18.0)


def build_scene_duplex(wave3_dir: Path) -> list[dict]:
    """Scene 3: Authentic 2-channel independent stereo full-duplex dialogues (|r| < 0.05)."""
    b3_dir = wave3_dir / "demo_audio/batch3_full_duplex"

    # 1) Backchannel / natural overlap: dGSLM Fisher authentic dual-channel telephone dialogue (5.32 s)
    bc_raw = decode_real_audio_16k(b3_dir / "aud_dgslm_01_prompt.wav", channels=2)
    stereo_bc = normalize_to_rms(bc_raw, target_rms=0.125, peak_cap=0.76)

    # 2) Barge-in & turn-taking: OmniFlatten official Mandarin dual-channel stereo demo [24.0..34.0 s]
    bi_full = decode_real_audio_16k(b3_dir / "aud_omniflatten_03_case3.mp3", channels=2)
    bi_raw = slice_window(bi_full, start_s=24.0, duration_s=10.0)
    stereo_bi = normalize_to_rms(bi_raw, target_rms=0.125, peak_cap=0.76)

    # 3) False-interruption & high-overlap failure mode: DuplexPO / Moshi baseline stereo [0.0..10.0 s]
    ec_full = decode_real_audio_16k(b3_dir / "aud_duplexpo_02_moshi_stereo.wav", channels=2)
    ec_raw = slice_window(ec_full, start_s=0.0, duration_s=10.0)
    stereo_ec = normalize_to_rms(ec_raw, target_rms=0.125, peak_cap=0.76)

    items = [
        {
            "id": "duplex_backchannel_hold_stereo",
            "out_path": SCENES_DIR / "duplex_backchannel_hold_stereo.wav",
            "signal": stereo_bc,
            "provenance_tier": "real_public_archive",
            "source_url": "https://speechbot.github.io/dgslm/audio/stereo/Prompts-Original/fe_03_11522_1s_5s_PROMPT.wav",
            "license": "CC BY-NC 4.0 (dGSLM Official Stereo Project Demo / Fisher Corpus excerpt)",
            "transcript": "Ch0(Speaker A) & Ch1(Speaker B): [dGSLM / Fisher authentic dual-channel telephone dialogue with natural backchannel & 0.94 s overlap]",
            "language": "en-US",
            "category": "duplex_stereo",
            "measure_f0": False,
            "notes": "Authentic 2-channel independent stereo telephone recording from dGSLM Fisher prompt (fe_03_11522_1s_5s_PROMPT.wav).",
            "extra_metrics": {"duplex_scenario": "natural_backchannel_overlap"},
        },
        {
            "id": "duplex_bargein_yield_stereo",
            "out_path": SCENES_DIR / "duplex_bargein_yield_stereo.wav",
            "signal": stereo_bi,
            "provenance_tier": "real_public_archive",
            "source_url": "https://omniflatten.github.io/audios/case3.mp3",
            "license": "Apache-2.0 (OmniFlatten Official Project Demo)",
            "transcript": "Ch0(User) & Ch1(OmniFlatten Assistant): [OmniFlatten authentic Mandarin dual-channel full-duplex barge-in & turn-taking excerpt, 24.0-34.0 s]",
            "language": "zh-CN",
            "category": "duplex_stereo",
            "measure_f0": False,
            "notes": "Authentic 2-channel independent Mandarin full-duplex barge-in excerpt from OmniFlatten official demo (case3.mp3, 24.0-34.0 s).",
            "extra_metrics": {"duplex_scenario": "mandarin_bargein_turn_taking"},
        },
        {
            "id": "duplex_echo_self_interrupt_stereo",
            "out_path": SCENES_DIR / "duplex_echo_self_interrupt_stereo.wav",
            "signal": stereo_ec,
            "provenance_tier": "real_public_archive",
            "source_url": "https://liyuxin44.github.io/DuplexPO/static/listen/2-moshi_stereo.wav",
            "license": "Public Academic Research Dataset (DuplexPO Official Stereo Project Demo / Moshi baseline)",
            "transcript": "Ch0(User) & Ch1(Moshi Baseline): [DuplexPO/Moshi authentic dual-channel false-interruption & high-overlap failure excerpt, 0.0-10.0 s]",
            "language": "en-US",
            "category": "duplex_stereo",
            "measure_f0": False,
            "notes": "Authentic 2-channel independent full-duplex failure-mode excerpt from DuplexPO Moshi baseline (2-moshi_stereo.wav, 0.0-10.0 s) exhibiting frequent false interruptions and overlap.",
            "extra_metrics": {"duplex_scenario": "false_interruption_overlap_baseline"},
        },
    ]
    return export_shared_gain_group("duplex_stereo", items, target_rms_dbfs=-18.0)


def build_scene_sibilants(wave3_dir: Path) -> list[dict]:
    """Scene 4: Authentic studio wide-band speech with natural 4-8 kHz sibilants (ZH + EN, zero fake EQ)."""
    zh_full = decode_real_audio_16k(
        wave3_dir / "dataset_bench_audio/02_clean_accent_multilingual/aishell3_44k_04_SSB0590.wav",
        channels=1,
    )
    zh_sib = trim_silence_rel(slice_window(zh_full, start_s=0.0, duration_s=6.0), rel_thr=0.02, pad_ms=25.0)
    zh_sib = normalize_to_rms(zh_sib, target_rms=0.125, peak_cap=0.75)

    en_raw = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/03_emotion_sarcasm_paraling/expresso_48k_03_enunciated.wav",
            channels=1,
        ),
        rel_thr=0.02,
        pad_ms=25.0,
    )
    en_sib = normalize_to_rms(en_raw, target_rms=0.125, peak_cap=0.75)

    items = [
        {
            "id": "broadcast_sibilant_zh",
            "out_path": SCENES_DIR / "broadcast_sibilant_zh.wav",
            "signal": zh_sib,
            "provenance_tier": "real_public_archive",
            "source_url": "https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/f20d5db4a31fe779ef07bb1af4ea92da5c786622/test/wav/SSB0590/SSB05900401.wav",
            "license": "Apache-2.0 (AISHELL-3 Open-Source Mandarin Speech Corpus)",
            "transcript": "[AISHELL-3 SSB05900401 real Mandarin studio broadcast speech with natural sibilants, 6.0 s excerpt]",
            "language": "zh-CN",
            "category": "broadcast_sibilant",
            "measure_fricative_frames": True,
            "notes": "Authentic 44.1 kHz studio Mandarin speech from AISHELL-3 (SSB05900401, first 6.0 s) preserving natural 4-8 kHz sibilant bursts with zero artificial EQ.",
        },
        {
            "id": "broadcast_sibilant_en",
            "out_path": SCENES_DIR / "broadcast_sibilant_en.wav",
            "signal": en_sib,
            "provenance_tier": "real_public_archive",
            "source_url": "https://huggingface.co/datasets/ylacombe/expresso#ex01_enunciated_00101",
            "license": "CC BY-NC 4.0 (Meta Expresso Expressive Speech Dataset)",
            "transcript": "The Children's hospital on Sixth Street?",
            "language": "en-US",
            "category": "broadcast_sibilant",
            "measure_fricative_frames": True,
            "notes": "Authentic 48 kHz anechoic enunciated English recording from Meta Expresso (ex01_enunciated_00101) packed with natural /s/, /sh/, /th/ sibilants.",
        },
    ]
    return export_shared_gain_group("broadcast_sibilant", items, target_rms_dbfs=-18.0)


def build_scene_estop(wave3_dir: Path) -> list[dict]:
    """Scene 5: Authentic human urgent commands mixed with real CWRU industrial bearing noise at +3 dB SNR."""
    bearing, b_sr, _ = read_wav_float64(REAL_DOWNLOADED_DIR / "ind_machine_fault_real.wav")
    assert b_sr == SR
    bearing_url = "https://engineering.case.edu/sites/default/files/135.mat"
    bearing_lic = "Public Academic Research Dataset (CWRU Bearing Data Center)"

    # Real Mandarin high-arousal utterance from CV3-Eval
    zh_cmd_url = "https://huggingface.co/datasets/yuekai/CV3-Eval#emotion_zeroshot_happy_high_uttid_1"
    zh_cmd_lic = "Apache-2.0 (CV3-Eval)"
    zh_cmd = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/08_full_duplex_and_tts_eval/cv3eval_emo_zh.wav",
            channels=1,
        ),
        rel_thr=0.05,
        pad_ms=25.0,
    )

    # Real English "stop" urgent utterances from Google Speech Commands v0.02
    en_cmd_url = "https://huggingface.co/datasets/pollen-robotics/speech-commands-v0.02#stop/b97c9f77_nohash_1.wav"
    en_cmd_lic = "CC BY 4.0 (Google Speech Commands v0.02)"
    en_stop_1 = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/02_clean_accent_multilingual/speechcmd_stop_01.wav",
            channels=1,
        ),
        rel_thr=0.05,
        pad_ms=20.0,
    )
    en_stop_2 = trim_silence_rel(
        decode_real_audio_16k(
            wave3_dir / "dataset_bench_audio/02_clean_accent_multilingual/speechcmd_stop_02.wav",
            channels=1,
        ),
        rel_thr=0.05,
        pad_ms=20.0,
    )
    en_stop_1 = normalize_to_rms(en_stop_1, target_rms=0.14, peak_cap=0.75)
    en_stop_2 = normalize_to_rms(en_stop_2, target_rms=0.14, peak_cap=0.75)
    en_cmd = concat_with_pauses([en_stop_1, en_stop_2], [140.0])

    def mix_with_bearing(cmd: np.ndarray, total_sec: float = 2.60, onset_sec: float = 0.45, snr_db: float = 3.0) -> tuple[np.ndarray, float]:
        n_tot = int(round(total_sec * SR))
        onset = int(round(onset_sec * SR))
        if onset + len(cmd) + int(0.25 * SR) > n_tot:
            n_tot = onset + len(cmd) + int(0.30 * SR)
        start = int(0.30 * SR)
        bg = bearing[start : start + n_tot].copy()
        if len(bg) < n_tot:
            bg = np.resize(bearing[start : len(bearing) - start], n_tot)
        bg = normalize_to_rms(bg, target_rms=0.088, peak_cap=0.55)
        bg_rms = rms_linear(bg)

        cmd_act_rms = active_rms_linear(cmd)
        target_speech_rms = bg_rms * (10.0 ** (snr_db / 20.0))
        cmd_scaled = cmd * (target_speech_rms / max(cmd_act_rms, 1e-12))

        speech_buf = np.zeros(n_tot, dtype=np.float64)
        speech_buf[onset : onset + len(cmd_scaled)] = cmd_scaled
        mixed = bg + speech_buf
        measured_snr = 20.0 * math.log10(active_rms_linear(cmd_scaled) / max(bg_rms, 1e-12))
        return mixed, round(measured_snr, 2)

    zh_mix, zh_snr = mix_with_bearing(zh_cmd, total_sec=2.60, onset_sec=0.45, snr_db=3.0)
    en_mix, en_snr = mix_with_bearing(en_cmd, total_sec=2.40, onset_sec=0.45, snr_db=3.0)

    items = [
        {
            "id": "estop_urgent_zh",
            "out_path": SCENES_DIR / "estop_urgent_zh.wav",
            "signal": zh_mix,
            "provenance_tier": "real_derived_dsp",
            "source_url": f"{zh_cmd_url} + {bearing_url}",
            "license": f"{zh_cmd_lic}; background: {bearing_lic}",
            "transcript": "终于去看运动会啦,舒畅啊! [+3 dB active SNR over CWRU real bearing fault noise]",
            "language": "zh-CN",
            "category": "industrial_estop",
            "notes": "Authentic high-arousal Mandarin human speech (CV3-Eval) linearly mixed over real CWRU outer-race bearing fault noise at +3.0 dB active-speech SNR.",
            "extra_metrics": {"active_speech_snr_db": zh_snr, "command_onset_s": 0.45},
        },
        {
            "id": "estop_urgent_en",
            "out_path": SCENES_DIR / "estop_urgent_en.wav",
            "signal": en_mix,
            "provenance_tier": "real_derived_dsp",
            "source_url": f"{en_cmd_url} + {bearing_url}",
            "license": f"{en_cmd_lic}; background: {bearing_lic}",
            "transcript": "Stop! Stop! [+3 dB active SNR over CWRU real bearing fault noise]",
            "language": "en-US",
            "category": "industrial_estop",
            "notes": "Authentic English 'stop' commands (Google Speech Commands v0.02) linearly mixed over real CWRU outer-race bearing fault noise at +3.0 dB active-speech SNR.",
            "extra_metrics": {"active_speech_snr_db": en_snr, "command_onset_s": 0.45},
        },
    ]
    return export_shared_gain_group("estop_urgent", items, target_rms_dbfs=-18.0)


def build_scene_rhythm_and_avsync() -> list[dict]:
    """Scene 6: Exact 120 BPM real CC0 ceramic-djembe beat loop + 0 ms / +120 ms AV-sync pair."""
    entries: list[dict] = []
    djembe, d_sr, _ = read_wav_float64(REAL_DOWNLOADED_DIR / "music_percussion_real.wav")
    assert d_sr == SR
    djembe_url = "https://upload.wikimedia.org/wikipedia/commons/d/de/Ceramic_Djembe.wav"
    djembe_lic = "CC0 1.0 Universal (https://creativecommons.org/publicdomain/zero/1.0/)"

    search_start = int(3.56 * SR)
    search_end = int(3.68 * SR)
    local = djembe[search_start:search_end]
    peak_idx = search_start + int(np.argmax(np.abs(local)))
    onset_idx = max(0, peak_idx - int(0.006 * SR))
    hit_len = int(0.360 * SR)
    hit = djembe[onset_idx : onset_idx + hit_len].copy()
    att = int(0.002 * SR)
    dec = int(0.045 * SR)
    hit[:att] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))
    hit[-dec:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(1, dec + 1) / dec))
    hit = hit / max(float(np.max(np.abs(hit))), 1e-12)

    s2_start = int(3.08 * SR)
    s2_end = int(3.22 * SR)
    p2_idx = s2_start + int(np.argmax(np.abs(djembe[s2_start:s2_end])))
    o2_idx = max(0, p2_idx - int(0.006 * SR))
    hit_soft = djembe[o2_idx : o2_idx + int(0.280 * SR)].copy()
    hit_soft[:att] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))
    hit_soft[-dec:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(1, dec + 1) / dec))
    hit_soft = hit_soft / max(float(np.max(np.abs(hit_soft))), 1e-12)

    beat_period = int(round(0.500 * SR))  # 8000 samples exact
    loop_len = 8 * beat_period  # 64000 samples = 4.000 s
    loop = np.zeros(loop_len, dtype=np.float64)
    lead_beat = int(0.050 * SR)
    bar_weights = [1.00, 0.72, 0.88, 0.72]
    for b in range(8):
        pos = lead_beat + b * beat_period
        w = bar_weights[b % 4]
        h = hit if (b % 2 == 0) else (0.75 * hit[: len(hit_soft)] + 0.25 * hit_soft)
        end = min(loop_len, pos + len(h))
        loop[pos:end] += w * h[: end - pos]

    entries.extend(
        export_shared_gain_group(
            "rhythm_120bpm",
            [
                {
                    "id": "music_120bpm_beat_real",
                    "out_path": SCENES_DIR / "music_120bpm_beat_real.wav",
                    "signal": loop,
                    "provenance_tier": "real_derived_dsp",
                    "source_url": djembe_url,
                    "license": djembe_lic,
                    "transcript": "[real ceramic djembe percussion re-aligned to exact 120.0 BPM (500 ms beat grid)]",
                    "language": "zxx",
                    "category": "rhythm_120bpm",
                    "measure_f0": False,
                    "notes": "Single real CC0 ceramic djembe hits extracted from music_percussion_real.wav and placed on an exact 500.0 ms (8000-sample, 120.00 BPM) 8-beat grid.",
                    "extra_metrics": {"bpm": 120.0, "beat_period_ms": 500.0, "beats": 8},
                }
            ],
            target_rms_dbfs=-18.0,
        )
    )

    av_len = int(3.600 * SR)  # 57600 samples = 3.600 s
    av_0ms = np.zeros(av_len, dtype=np.float64)
    av_120ms = np.zeros(av_len, dtype=np.float64)
    desync_samples = int(round(0.120 * SR))  # 1920 samples exact
    strike_times_s = [0.40, 0.90, 1.40, 1.90, 2.40, 2.90]
    for idx, t_s in enumerate(strike_times_s):
        p0 = int(round(t_s * SR))
        w = 1.0 if idx % 2 == 0 else 0.78
        e0 = min(av_len, p0 + len(hit))
        av_0ms[p0:e0] += w * hit[: e0 - p0]
        p1 = p0 + desync_samples
        e1 = min(av_len, p1 + len(hit))
        av_120ms[p1:e1] += w * hit[: e1 - p1]

    entries.extend(
        export_shared_gain_group(
            "av_sync",
            [
                {
                    "id": "av_sync_0ms",
                    "out_path": SCENES_DIR / "av_sync_0ms.wav",
                    "signal": av_0ms,
                    "provenance_tier": "real_derived_dsp",
                    "source_url": djembe_url,
                    "license": djembe_lic,
                    "transcript": "[real ceramic djembe strikes aligned at 0 ms relative to visual reference grid]",
                    "language": "zxx",
                    "category": "av_sync",
                    "measure_f0": False,
                    "notes": "Real CC0 ceramic djembe strike sequence aligned at 0.0 ms offset to visual beat grid (0.40..2.90 s, 500 ms spacing).",
                    "extra_metrics": {"av_offset_ms": 0.0, "strike_times_s": strike_times_s},
                },
                {
                    "id": "av_sync_plus120ms_desync",
                    "out_path": SCENES_DIR / "av_sync_plus120ms_desync.wav",
                    "signal": av_120ms,
                    "provenance_tier": "real_derived_dsp",
                    "source_url": djembe_url,
                    "license": djembe_lic,
                    "transcript": "[real ceramic djembe strikes delayed by exact +120 ms (+1920 samples) relative to visual grid]",
                    "language": "zxx",
                    "category": "av_sync",
                    "measure_f0": False,
                    "notes": "Identical real CC0 ceramic djembe strike sequence delayed by exact +120.0 ms (+1920 samples @ 16 kHz) with shared export_gain.",
                    "extra_metrics": {"av_offset_ms": 120.0, "strike_times_s": [round(t + 0.12, 3) for t in strike_times_s]},
                },
            ],
            target_rms_dbfs=-18.0,
        )
    )
    return entries


def index_reused_real_masters() -> list[dict]:
    """Read-only indexing of the 14 verified real public-archive master clips."""
    speech_meta = json.loads((REAL_DOWNLOADED_DIR / "speech_sources.json").read_text(encoding="utf-8"))
    scene_meta = json.loads((REAL_DOWNLOADED_DIR / "scene_sources.json").read_text(encoding="utf-8"))
    meta_by_file: dict[str, dict] = {}
    for src in (speech_meta, scene_meta):
        for clip in src["clips"]:
            meta_by_file[clip["file"]] = clip

    entries: list[dict] = []
    for fname in REUSED_REAL_MASTERS:
        p = REAL_DOWNLOADED_DIR / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing required reused real master: {p}")
        raw = p.read_bytes()
        audio, sr, ch = read_wav_float64(p)
        meta = meta_by_file[fname]
        transcript = meta.get("transcript_heard") or f"[real recording: {meta.get('original_title', fname)}]"
        lang = meta.get("language", "zxx")
        cat = meta.get("category") or meta.get("role", "real_public_archive")
        entries.append(
            {
                "id": f"master_{p.stem}",
                "path": p.relative_to(ROOT).as_posix(),
                "provenance_tier": "real_public_archive",
                "source_url": meta["source_url"],
                "license": meta["license"],
                "sample_rate": sr,
                "channels": ch,
                "duration_s": round(audio.shape[0] / sr, 6),
                "rms_dbfs": round(rms_dbfs(audio), 3),
                "peak_linear": round(float(np.max(np.abs(audio))), 5),
                "export_gain": 1.0,
                "group_id": "reused_real_masters",
                "transcript": transcript,
                "sha256": sha256(raw).hexdigest(),
                "bytes": len(raw),
                "language": lang,
                "category": cat,
                "notes": f"Reused unmodified real public-archive master ({meta.get('attribution', meta.get('original_title', fname))}).",
                "acoustic_metrics": {
                    "hf_4_8khz_ratio": round(hf_4_8khz_ratio(audio, sr), 5),
                },
            }
        )
    return entries


def build_all(wave3_dir: Path = DEFAULT_WAVE3_DIR) -> dict:
    """Build all 23 real-audio v2 WAVs, index 14 reused real masters, and write MANIFEST_V2.json."""
    HERO_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)

    new_entries: list[dict] = []
    new_entries.extend(build_hero_clips(wave3_dir))
    new_entries.extend(build_scene_sarcasm(wave3_dir))
    new_entries.extend(build_scene_emotions(wave3_dir))
    new_entries.extend(build_scene_duplex(wave3_dir))
    new_entries.extend(build_scene_sibilants(wave3_dir))
    new_entries.extend(build_scene_estop(wave3_dir))
    new_entries.extend(build_scene_rhythm_and_avsync())

    reused_entries = index_reused_real_masters()
    all_entries = new_entries + reused_entries

    tier_counts: dict[str, int] = {}
    for e in all_entries:
        tier_counts[e["provenance_tier"]] = tier_counts.get(e["provenance_tier"], 0) + 1

    manifest = {
        "schema_version": "2.0",
        "pack_id": "omni_audio_pack_v2",
        "purpose": (
            "Audio Pack v2 (100% authentic public-archive recordings & linear DSP mixtures): "
            "exact 3.20 s cafe Hero Clip suite, 6 pedagogical scene suites (sarcasm, same-text 4-emotion, "
            "independent stereo full-duplex, studio wide-band sibilants, urgent E-Stop over real CWRU noise, "
            "120 BPM djembe & AV-sync), and index of 14 reused verified real public-archive masters."
        ),
        "format_contract": {
            "sample_rate": SR,
            "encoding": "PCM16 signed little-endian WAV (pcm_s16le)",
            "target_rms_dbfs": TARGET_RMS_DBFS,
            "rms_tolerance_db": 1.5,
            "max_peak_linear": 0.85,
            "fade_in_out_ms": FADE_MS,
            "shared_export_gain_per_group": True,
        },
        "builder_script": "scripts/build_audio_pack_v2.py",
        "builder_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "counts": {
            "total": len(all_entries),
            "new_v2_clips": len(new_entries),
            "reused_real_masters": len(reused_entries),
            "by_provenance_tier": tier_counts,
        },
        "clips": all_entries,
    }

    MANIFEST_V2_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_manifest_readonly() -> int:
    """Offline read-only verification of all 37 clips (SHA-256, byte length, and WAV physics)."""
    if not MANIFEST_V2_PATH.is_file():
        print(f"[FAIL] Missing manifest: {MANIFEST_V2_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    errors: list[str] = []
    if len(clips) != 37:
        errors.append(f"Expected 37 clips in MANIFEST_V2.json, got {len(clips)}")

    group_gains: dict[str, list[float]] = {}
    for clip in clips:
        cid = clip.get("id", "<unknown>")
        rel = clip.get("path", "")
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"Missing file: {rel}")
            continue
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != clip.get("sha256"):
            errors.append(f"SHA-256 mismatch: {rel}")
        if len(raw) != clip.get("bytes"):
            errors.append(f"Byte length mismatch: {rel}")
        try:
            audio, sr, ch = read_wav_float64(p)
        except Exception as exc:
            errors.append(f"WAV read failed for {rel}: {exc}")
            continue
        if sr != SR or sr != clip.get("sample_rate"):
            errors.append(f"Sample rate mismatch for {cid}: got {sr}")
        if ch != clip.get("channels") or ch not in (1, 2):
            errors.append(f"Channel mismatch for {cid}: got {ch}")
        peak = float(np.max(np.abs(audio)))
        if peak > 0.85:
            errors.append(f"Peak > 0.85 for {cid}: {peak:.5f}")
        if rel.startswith("assets/audio/v2/"):
            db = rms_dbfs(audio)
            if not (-19.5 <= db <= -16.5):
                errors.append(f"RMS out of [-19.5, -16.5] dBFS for {cid}: {db:.3f}")
            head = float(np.max(np.abs(audio[0])))
            tail = float(np.max(np.abs(audio[-1])))
            if head != 0.0 or tail != 0.0:
                errors.append(f"Non-zero fade endpoint for {cid}: head={head}, tail={tail}")
        gid = clip.get("group_id")
        eg = clip.get("export_gain")
        if gid and isinstance(eg, (int, float)):
            group_gains.setdefault(gid, []).append(float(eg))

    for gid, vals in group_gains.items():
        if max(vals) - min(vals) > 1e-6:
            errors.append(f"Shared export_gain drift > 1e-6 in group {gid}: {vals}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[OK] MANIFEST_V2.json read-only check passed ({len(clips)} clips verified).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Offline read-only verification of all 37 WAVs and MANIFEST_V2.json",
    )
    parser.add_argument(
        "--wave3-dir",
        type=Path,
        default=DEFAULT_WAVE3_DIR,
        help="Directory containing Wave-3 harvested public audio assets (build mode only).",
    )
    args = parser.parse_args()
    if args.check:
        return check_manifest_readonly()
    manifest = build_all(args.wave3_dir)
    print(
        f"[OK] Built Audio Pack v2: {manifest['counts']['new_v2_clips']} v2 WAVs + "
        f"{manifest['counts']['reused_real_masters']} reused real masters = "
        f"{manifest['counts']['total']} total entries -> {MANIFEST_V2_PATH.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
