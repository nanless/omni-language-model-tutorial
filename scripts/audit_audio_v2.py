#!/usr/bin/env python3
"""Read-only automated acoustic & provenance gate for Audio Pack v2 (`assets/audio/v2/`).

Pure Python stdlib + NumPy (runs offline without external binaries).

Hard gates enforced:
  1. Manifest schema completeness (all 14 required fields per entry, exact counts)
  2. SHA-256 & byte-length integrity across all 37 indexed entries (23 v2 + 14 reused masters)
  3. Format lock: 16000 Hz, uncompressed 16-bit signed PCM WAV (mono or 2-ch stereo)
  4. Loudness & zero-clipping lock:
       - All 23 v2 clips: RMS in [-19.5, -16.5] dBFS (-18.0 +/- 1.5 dBFS), peak <= 0.85, 0 rail samples
       - All 14 reused real masters: peak <= 0.85, 0 rail samples
  5. Click-free endpoint fade lock:
       - All 23 v2 clips: exact 0 head/tail PCM samples, boundary 2 ms max abs <= 0.04
  6. Shared-gain group lock:
       - Every member inside the same `group_id` shares an identical finite positive `export_gain` (<= 1e-6)
  7. Open/research license whitelist & zero synthetic TTS (`controlled_tts_demo` banned)
  8. Non-circular physical acoustic probes directly re-computed from WAV PCM:
       - Probe A: Hero 3.200 s exact length (51200 frames) & linear SNR mix physics (+5 dB / +10 dB)
       - Probe B: Sarcasm vs Sincere (ZH + EN) authentic voiced speech & prosodic separation
       - Probe C: Same-text 4-emotion (RAVDESS) authentic arousal F0/IQR separation & non-cloned waveforms
       - Probe D: Full-duplex 2-channel stereo independence (|r| < 0.75) & dual-track activity
       - Probe E: Studio sibilant 4-8 kHz broadband & local 20 ms fricative burst presence
       - Probe F: Urgent E-Stop real human commands over real CWRU bearing noise contrast
       - Probe G: Exact 120.0 BPM ceramic djembe rhythm autocorrelation & +120.0 ms AV-sync lag
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "assets/audio/v2"
MANIFEST_V2_PATH = V2_DIR / "MANIFEST_V2.json"

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "path",
    "provenance_tier",
    "source_url",
    "license",
    "sample_rate",
    "channels",
    "duration_s",
    "rms_dbfs",
    "peak_linear",
    "export_gain",
    "group_id",
    "transcript",
    "sha256",
)

# Audio Pack v2 forbids local OS TTS (`controlled_tts_demo`)
ALLOWED_TIERS = frozenset(
    {
        "real_public_archive",
        "real_derived_dsp",
        "pure_physics",
    }
)

# Explicitly disallowed closed/proprietary license markers
FORBIDDEN_LICENSE_RE = re.compile(
    r"\b(?:All\s+Rights\s+Reserved|Proprietary|Closed[\s\-]*Source|Confidential)\b",
    re.IGNORECASE,
)

# Whitelisted open-source, Creative Commons, public-domain & public academic research licenses
ALLOWED_LICENSE_PREFIXES = (
    "Public Domain",
    "CC0",
    "CC BY ",
    "CC-BY",
    "CC BY-NC",
    "MIT",
    "Apache-2.0",
    "Apache 2.0",
    "BSD",
    "Public Academic Research Dataset",
)


def read_wav_pcm(path: Path) -> tuple[np.ndarray, int, int]:
    """Read uncompressed PCM16 WAV into int32 array of shape (N, C)."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        if sw != 2 or w.getcomptype() != "NONE" or n <= 0 or sr <= 0:
            raise ValueError(f"Invalid PCM16 WAV: {path}")
        raw = w.readframes(n)
    if len(raw) != n * ch * 2:
        raise ValueError(f"Truncated PCM data in {path}")
    pcm = np.frombuffer(raw, dtype="<i2").reshape(n, ch).astype(np.int32)
    return pcm, sr, ch


def estimate_f0_stats(x: np.ndarray, sr: int = 16000, fmin: float = 70.0, fmax: float = 440.0) -> dict[str, float]:
    """Pure-NumPy autocorrelation F0 tracker (30 ms window, 10 ms hop)."""
    win = int(round(0.030 * sr))
    hop = int(round(0.010 * sr))
    lag_min = max(1, int(math.floor(sr / fmax)))
    lag_max = min(win - 2, int(math.ceil(sr / fmin)))
    global_rms = float(np.sqrt(np.mean(x ** 2)))
    energy_thr = max(0.012, 0.18 * global_rms)
    f0s: list[float] = []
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


def hf_4_8khz_ratio(x: np.ndarray, sr: int = 16000) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    total = float(np.sum(spec))
    if total <= 1e-15:
        return 0.0
    return float(np.sum(spec[(freqs >= 4000.0) & (freqs <= 8000.0)]) / total)


def fricative_frame_hf_stats(x: np.ndarray, sr: int = 16000) -> dict[str, float]:
    """Compute local 20 ms active-frame 4-8 kHz energy ratio distribution for authentic sibilants."""
    win, hop = 320, 160
    grms = float(np.sqrt(np.mean(x ** 2)))
    thr = max(0.008, 0.15 * grms)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    mask = (freqs >= 4000.0) & (freqs <= 8000.0)
    hann = np.hanning(win)
    ratios: list[float] = []
    for s in range(0, len(x) - win + 1, hop):
        fr = x[s : s + win]
        if float(np.sqrt(np.mean(fr ** 2))) < thr:
            continue
        spec = np.abs(np.fft.rfft(fr * hann)) ** 2
        tot = float(np.sum(spec))
        if tot > 1e-15:
            ratios.append(float(np.sum(spec[mask]) / tot))
    ratios.sort(reverse=True)
    top5 = float(np.mean(ratios[:5])) if len(ratios) >= 5 else 0.0
    return {
        "top5_fricative_hf_ratio": round(top5, 4),
        "fricative_frames_ge_25pct": int(sum(1 for r in ratios if r >= 0.25)),
    }


def _abs_waveform_corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 32:
        return 0.0
    xa = a[:n] - float(np.mean(a[:n]))
    xb = b[:n] - float(np.mean(b[:n]))
    denom = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    if denom <= 1e-12:
        return 0.0
    return abs(float(np.dot(xa, xb)) / denom)


def _channel_active_ratio(x: np.ndarray, sr: int = 16000, frame_ms: float = 20.0, thr_dbfs: float = -40.0) -> float:
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = len(x) // hop
    if n_frames <= 0:
        return 0.0
    blocks = x[: n_frames * hop].reshape(n_frames, hop)
    frms = np.sqrt(np.mean(blocks ** 2, axis=1))
    thr = 10.0 ** (thr_dbfs / 20.0)
    return float(np.mean(frms >= thr))


def _split_top_level_semicolons(text: str) -> list[str]:
    """Split string on ';' outside parentheses so parenthetical notes stay attached."""
    clauses: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ";" and depth == 0:
            part = "".join(buf).strip()
            if part:
                clauses.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        clauses.append(tail)
    return clauses


def validate_license_string(lic: str) -> str | None:
    """Return error string if license is empty, closed/proprietary, or outside open/research whitelist."""
    if not isinstance(lic, str) or not lic.strip():
        return "Empty license string"
    if FORBIDDEN_LICENSE_RE.search(lic):
        return f"Forbidden closed/proprietary license detected: {lic!r}"
    clauses = _split_top_level_semicolons(lic)
    for clause in clauses:
        cleaned = re.sub(r"^(?:background|foreground)\s*:\s*", "", clause, flags=re.IGNORECASE).strip()
        if not any(cleaned.startswith(pref) for pref in ALLOWED_LICENSE_PREFIXES):
            return f"License clause not in whitelist: {clause!r}"
    return None


def audit_audio_pack_v2(manifest_path: Path = MANIFEST_V2_PATH, root: Path = ROOT) -> dict:
    """Run all hard gates and non-circular physical probes; return structured audit report."""
    errors: list[str] = []
    probes: dict[str, dict] = {}

    if not manifest_path.is_file():
        return {"passed": False, "errors": [f"Missing manifest: {manifest_path}"], "probes": {}}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    if not isinstance(clips, list) or not clips:
        return {"passed": False, "errors": ["Manifest `clips` list is empty"], "probes": {}}

    by_id: dict[str, dict] = {}
    groups: dict[str, list[dict]] = {}
    pcm_cache: dict[str, tuple[np.ndarray, int, int]] = {}

    for idx, entry in enumerate(clips):
        cid = entry.get("id", f"<idx:{idx}>")
        missing = [k for k in REQUIRED_FIELDS if k not in entry]
        if missing:
            errors.append(f"{cid}: missing required fields {missing}")
            continue
        if cid in by_id:
            errors.append(f"{cid}: duplicate clip id")
            continue
        by_id[cid] = entry
        groups.setdefault(entry["group_id"], []).append(entry)

        if entry["provenance_tier"] not in ALLOWED_TIERS:
            errors.append(f"{cid}: invalid or disallowed provenance_tier {entry['provenance_tier']!r}")
        lic_err = validate_license_string(entry["license"])
        if lic_err:
            errors.append(f"{cid}: {lic_err}")
        if not isinstance(entry["transcript"], str) or not entry["transcript"].strip():
            errors.append(f"{cid}: empty transcript")
        if not isinstance(entry["source_url"], str) or not entry["source_url"].strip():
            errors.append(f"{cid}: empty source_url")
        elif "local://" in entry["source_url"].lower() or "macos-say" in entry["source_url"].lower():
            errors.append(f"{cid}: disallowed local/TTS source_url {entry['source_url']!r}")

        wav_path = root / entry["path"]
        if not wav_path.is_file():
            errors.append(f"{cid}: missing WAV file {entry['path']}")
            continue
        raw = wav_path.read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != entry["sha256"]:
            errors.append(f"{cid}: SHA-256 mismatch (manifest={entry['sha256'][:12]}, actual={digest[:12]})")

        try:
            pcm, sr, ch = read_wav_pcm(wav_path)
        except Exception as exc:
            errors.append(f"{cid}: WAV decode failed ({exc})")
            continue
        pcm_cache[cid] = (pcm, sr, ch)

        is_new_v2 = entry["path"].startswith("assets/audio/v2/")
        x = pcm.astype(np.float64) / 32768.0
        dur_s = pcm.shape[0] / sr
        actual_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-12))
        actual_peak = float(np.max(np.abs(x)))
        rail_samples = int(np.count_nonzero((pcm <= -32768) | (pcm >= 32767)))

        if sr != 16000 or entry["sample_rate"] != 16000:
            errors.append(f"{cid}: sample_rate must be 16000 Hz (got actual={sr}, manifest={entry['sample_rate']})")
        if ch != entry["channels"] or ch not in (1, 2):
            errors.append(f"{cid}: channel mismatch (actual={ch}, manifest={entry['channels']})")
        if abs(dur_s - float(entry["duration_s"])) > 0.002:
            errors.append(f"{cid}: duration mismatch (actual={dur_s:.6f}s, manifest={entry['duration_s']}s)")
        if abs(actual_rms_db - float(entry["rms_dbfs"])) > 0.15:
            errors.append(f"{cid}: rms_dbfs mismatch (actual={actual_rms_db:.3f}, manifest={entry['rms_dbfs']})")
        if abs(actual_peak - float(entry["peak_linear"])) > 0.002:
            errors.append(f"{cid}: peak_linear mismatch (actual={actual_peak:.5f}, manifest={entry['peak_linear']})")
        if rail_samples > 0:
            errors.append(f"{cid}: clipping detected ({rail_samples} rail samples)")
        if actual_peak > 0.85:
            errors.append(f"{cid}: peak_linear {actual_peak:.5f} exceeds 0.85 ceiling")

        if is_new_v2:
            if not (-19.5 <= actual_rms_db <= -16.5):
                errors.append(f"{cid}: rms_dbfs {actual_rms_db:.3f} outside [-19.5, -16.5] dBFS")
            head_max = int(np.max(np.abs(pcm[0, :])))
            tail_max = int(np.max(np.abs(pcm[-1, :])))
            if head_max != 0 or tail_max != 0:
                errors.append(f"{cid}: non-zero endpoints head={head_max}, tail={tail_max}")
            edge_n = min(32, pcm.shape[0] // 8)
            head_2ms = float(np.max(np.abs(x[:edge_n, :])))
            tail_2ms = float(np.max(np.abs(x[-edge_n:, :])))
            if head_2ms > 0.04 or tail_2ms > 0.04:
                errors.append(f"{cid}: abrupt fade edge (head_2ms={head_2ms:.4f}, tail_2ms={tail_2ms:.4f})")

    # 5) Shared export_gain per group_id
    for gid, members in groups.items():
        gains = [m["export_gain"] for m in members]
        if any(not isinstance(g, (int, float)) or not math.isfinite(g) or g <= 0 for g in gains):
            errors.append(f"group {gid}: invalid export_gain values {gains}")
            continue
        if max(gains) - min(gains) > 1e-6:
            errors.append(f"group {gid}: inconsistent shared export_gain across members ({gains})")

    def _sig(cid: str) -> np.ndarray | None:
        if cid not in pcm_cache:
            return None
        pcm, _, _ = pcm_cache[cid]
        return pcm.astype(np.float64) / 32768.0

    # ------------------------------------------------------------------
    # 6) Non-circular physical acoustic probes computed from WAV PCM
    # ------------------------------------------------------------------

    # Probe A: Hero Clip exact 3.200 s (51200 frames) & linear shared-gain SNR mixing
    hero_ids = (
        "hero_zh_cafe_clean_3200ms",
        "hero_cafe_noise_3200ms",
        "hero_cafe_mix_snr10db",
        "hero_cafe_mix_snr5db",
        "hero_en_cafe_clean_3200ms",
    )
    if all(cid in pcm_cache for cid in hero_ids):
        for cid in hero_ids:
            n_frames = pcm_cache[cid][0].shape[0]
            if n_frames != 51200:
                errors.append(f"probe hero_length: {cid} has {n_frames} frames, expected exact 51200 (3.200 s)")
        clean = _sig("hero_zh_cafe_clean_3200ms")[:, 0]
        noise = _sig("hero_cafe_noise_3200ms")[:, 0]
        mix10 = _sig("hero_cafe_mix_snr10db")[:, 0]
        mix5 = _sig("hero_cafe_mix_snr5db")[:, 0]
        res10 = mix10 - clean
        res5 = mix5 - clean
        r10 = float(np.corrcoef(res10, noise)[0, 1])
        r5 = float(np.corrcoef(res5, noise)[0, 1])
        snr10_meas = 20.0 * math.log10(float(np.sqrt(np.mean(clean ** 2))) / max(float(np.sqrt(np.mean(res10 ** 2))), 1e-12))
        snr5_meas = 20.0 * math.log10(float(np.sqrt(np.mean(clean ** 2))) / max(float(np.sqrt(np.mean(res5 ** 2))), 1e-12))
        probes["hero_cafe_snr"] = {
            "corr_res10_noise": round(r10, 6),
            "corr_res5_noise": round(r5, 6),
            "measured_snr10_db": round(snr10_meas, 3),
            "measured_snr5_db": round(snr5_meas, 3),
        }
        if r10 < 0.99 or r5 < 0.99:
            errors.append(f"probe hero_cafe_snr: residual correlation too low (r10={r10:.4f}, r5={r5:.4f})")
        if abs(snr10_meas - 10.0) > 0.5 or abs(snr5_meas - 5.0) > 0.5:
            errors.append(f"probe hero_cafe_snr: SNR drift (snr10={snr10_meas:.2f} dB, snr5={snr5_meas:.2f} dB)")
    else:
        errors.append("probe hero_cafe_snr: missing one or more hero clip files")

    # Probe B: Authentic Sarcasm vs Sincere (ZH + EN) voiced speech & prosodic separation
    for lang, sin_id, iro_id in (
        ("zh", "sarcasm_zh_sincere", "sarcasm_zh_ironic"),
        ("en", "sarcasm_en_sincere", "sarcasm_en_ironic"),
    ):
        if sin_id in pcm_cache and iro_id in pcm_cache:
            s_sin = _sig(sin_id)[:, 0]
            s_iro = _sig(iro_id)[:, 0]
            d_sin = len(s_sin) / 16000.0
            d_iro = len(s_iro) / 16000.0
            f_sin = estimate_f0_stats(s_sin)
            f_iro = estimate_f0_stats(s_iro)
            f0_abs_diff = abs(f_sin["f0_median_hz"] - f_iro["f0_median_hz"])
            iqr_abs_diff = abs(f_sin["f0_iqr_hz"] - f_iro["f0_iqr_hz"])
            pair_corr = _abs_waveform_corr(s_sin, s_iro)
            probes[f"sarcasm_{lang}"] = {
                "sincere_dur_s": round(d_sin, 3),
                "ironic_dur_s": round(d_iro, 3),
                "sincere_f0_median_hz": f_sin["f0_median_hz"],
                "ironic_f0_median_hz": f_iro["f0_median_hz"],
                "sincere_f0_iqr_hz": f_sin["f0_iqr_hz"],
                "ironic_f0_iqr_hz": f_iro["f0_iqr_hz"],
                "f0_abs_diff_hz": round(f0_abs_diff, 2),
                "iqr_abs_diff_hz": round(iqr_abs_diff, 2),
                "waveform_abs_corr": round(pair_corr, 4),
            }
            if d_sin < 1.0 or d_iro < 1.0:
                errors.append(f"probe sarcasm_{lang}: clips too short (sin={d_sin:.2f}s, iro={d_iro:.2f}s)")
            if f_sin["voiced_frames"] < 25 or f_iro["voiced_frames"] < 25:
                errors.append(
                    f"probe sarcasm_{lang}: insufficient voiced human speech frames "
                    f"(sin={f_sin['voiced_frames']}, iro={f_iro['voiced_frames']})"
                )
            if not (75.0 <= f_sin["f0_median_hz"] <= 420.0) or not (75.0 <= f_iro["f0_median_hz"] <= 420.0):
                errors.append(
                    f"probe sarcasm_{lang}: f0_median outside human speech range [75, 420] Hz "
                    f"(sin={f_sin['f0_median_hz']}, iro={f_iro['f0_median_hz']})"
                )
            if pair_corr >= 0.80:
                errors.append(f"probe sarcasm_{lang}: sincere and ironic waveforms appear duplicated (|r|={pair_corr:.4f})")
            if f0_abs_diff < 10.0 and iqr_abs_diff < 20.0:
                errors.append(
                    f"probe sarcasm_{lang}: insufficient prosodic separation "
                    f"(|Δf0|={f0_abs_diff:.1f} Hz, |ΔIQR|={iqr_abs_diff:.1f} Hz)"
                )
        else:
            errors.append(f"probe sarcasm_{lang}: missing files")

    # Probe C: Authentic same-text 4-emotion (RAVDESS) physical arousal & pitch separation
    emo_order = ("sad", "neutral", "happy", "angry")
    emo_ids = [f"emo_same_text_{e}" for e in emo_order]
    if all(cid in pcm_cache for cid in emo_ids):
        emo_metrics: dict[str, dict] = {}
        transcripts = {by_id[cid]["transcript"] for cid in emo_ids}
        if len(transcripts) != 1:
            errors.append(f"probe emo_same_text: transcripts differ across emotions ({transcripts})")
        sigs: list[np.ndarray] = []
        for e, cid in zip(emo_order, emo_ids):
            sig = _sig(cid)[:, 0]
            sigs.append(sig)
            f0 = estimate_f0_stats(sig)
            emo_metrics[e] = {
                "duration_s": round(len(sig) / 16000.0, 3),
                "f0_median_hz": f0["f0_median_hz"],
                "f0_iqr_hz": f0["f0_iqr_hz"],
                "voiced_frames": int(f0["voiced_frames"]),
            }
            if f0["voiced_frames"] < 30 or not (75.0 <= f0["f0_median_hz"] <= 420.0):
                errors.append(f"probe emo_same_text: {cid} invalid human voiced F0 stats ({f0})")

        # Pairwise non-cloning check across all 4 authentic recordings
        max_pair_corr = 0.0
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                c_ij = _abs_waveform_corr(sigs[i], sigs[j])
                if c_ij > max_pair_corr:
                    max_pair_corr = c_ij
        if max_pair_corr >= 0.85:
            errors.append(f"probe emo_same_text: duplicated waveforms detected (max |r|={max_pair_corr:.4f})")

        low_arousal_f0 = 0.5 * (emo_metrics["neutral"]["f0_median_hz"] + emo_metrics["sad"]["f0_median_hz"])
        high_arousal_f0 = 0.5 * (emo_metrics["happy"]["f0_median_hz"] + emo_metrics["angry"]["f0_median_hz"])
        arousal_f0_gap = high_arousal_f0 - low_arousal_f0
        f0_span = max(emo_metrics[e]["f0_median_hz"] for e in emo_order) - min(
            emo_metrics[e]["f0_median_hz"] for e in emo_order
        )
        emo_metrics["summary"] = {
            "low_arousal_mean_f0_hz": round(low_arousal_f0, 2),
            "high_arousal_mean_f0_hz": round(high_arousal_f0, 2),
            "arousal_f0_gap_hz": round(arousal_f0_gap, 2),
            "f0_median_span_hz": round(f0_span, 2),
            "max_pair_abs_corr": round(max_pair_corr, 4),
        }
        probes["emo_same_text"] = emo_metrics

        if arousal_f0_gap < 15.0:
            errors.append(
                f"probe emo_same_text: high-arousal (happy/angry) F0 elevation too small ({arousal_f0_gap:.2f} Hz < 15.0 Hz)"
            )
        if f0_span < 20.0:
            errors.append(f"probe emo_same_text: F0 median span across 4 emotions too narrow ({f0_span:.2f} Hz < 20.0 Hz)")
        if not (
            emo_metrics["angry"]["f0_median_hz"] > emo_metrics["neutral"]["f0_median_hz"]
            and emo_metrics["angry"]["f0_median_hz"] > emo_metrics["sad"]["f0_median_hz"]
            and emo_metrics["angry"]["f0_iqr_hz"] > emo_metrics["neutral"]["f0_iqr_hz"]
            and emo_metrics["angry"]["f0_iqr_hz"] > emo_metrics["sad"]["f0_iqr_hz"]
        ):
            errors.append(
                f"probe emo_same_text: angry does not exceed neutral & sad in both F0 median and IQR ({emo_metrics})"
            )
    else:
        errors.append("probe emo_same_text: missing emotion files")

    # Probe D: Authentic 2-channel stereo full-duplex independence & dual-track activity
    duplex_ids = (
        "duplex_backchannel_hold_stereo",
        "duplex_bargein_yield_stereo",
        "duplex_echo_self_interrupt_stereo",
    )
    if all(cid in pcm_cache for cid in duplex_ids):
        duplex_report: dict[str, dict] = {}
        for cid in duplex_ids:
            if pcm_cache[cid][2] != 2:
                errors.append(f"probe duplex: {cid} must be 2-channel stereo")
                continue
            st = _sig(cid)
            dur = st.shape[0] / 16000.0
            left = st[:, 0]
            right = st[:, 1]
            rms_l = 20.0 * math.log10(max(float(np.sqrt(np.mean(left ** 2))), 1e-12))
            rms_r = 20.0 * math.log10(max(float(np.sqrt(np.mean(right ** 2))), 1e-12))
            lr_corr = _abs_waveform_corr(left, right)
            act_l = _channel_active_ratio(left, 16000)
            act_r = _channel_active_ratio(right, 16000)
            duplex_report[cid] = {
                "duration_s": round(dur, 3),
                "lr_abs_corr": round(lr_corr, 5),
                "ch0_rms_dbfs": round(rms_l, 2),
                "ch1_rms_dbfs": round(rms_r, 2),
                "ch0_active_ratio": round(act_l, 4),
                "ch1_active_ratio": round(act_r, 4),
            }
            if dur < 2.0:
                errors.append(f"probe duplex: {cid} too short ({dur:.2f} s < 2.0 s)")
            if rms_l <= -35.0 or rms_r <= -35.0:
                errors.append(f"probe duplex: {cid} inactive/silent channel (ch0={rms_l:.2f} dB, ch1={rms_r:.2f} dB)")
            if act_l < 0.05 or act_r < 0.05:
                errors.append(f"probe duplex: {cid} insufficient channel speech activity (act_l={act_l:.3f}, act_r={act_r:.3f})")
            if lr_corr >= 0.75:
                errors.append(f"probe duplex: {cid} channels not independent (|r|={lr_corr:.4f} >= 0.75)")
        probes["duplex_stereo"] = duplex_report
    else:
        errors.append("probe duplex_stereo: missing stereo duplex files")

    # Probe E: Authentic studio sibilant 4-8 kHz broadband & local fricative burst probe
    sib_probe: dict[str, dict] = {}
    for cid in ("broadcast_sibilant_zh", "broadcast_sibilant_en"):
        if cid in pcm_cache:
            sig = _sig(cid)[:, 0]
            hf = hf_4_8khz_ratio(sig, 16000)
            fric = fricative_frame_hf_stats(sig, 16000)
            sib_probe[cid] = {
                "global_hf_4_8khz": round(hf, 5),
                "top5_fricative_hf_ratio": fric["top5_fricative_hf_ratio"],
                "fricative_frames_ge_25pct": fric["fricative_frames_ge_25pct"],
            }
            if hf < 0.003:
                errors.append(f"probe broadcast_sibilant: {cid} global 4-8 kHz energy ratio {hf:.5f} < 0.003 (band-limited)")
            if fric["top5_fricative_hf_ratio"] < 0.50 or fric["fricative_frames_ge_25pct"] < 5:
                errors.append(
                    f"probe broadcast_sibilant: {cid} weak 4-8 kHz fricative bursts "
                    f"(top5={fric['top5_fricative_hf_ratio']:.3f}, n>=0.25={fric['fricative_frames_ge_25pct']})"
                )
        else:
            errors.append(f"probe broadcast_sibilant: missing {cid}")
    probes["broadcast_sibilant_hf_4_8khz"] = sib_probe

    # Probe F: Urgent E-Stop command contrast over real CWRU bearing background
    estop_probe: dict[str, dict] = {}
    for cid in ("estop_urgent_zh", "estop_urgent_en"):
        if cid in pcm_cache:
            sig = _sig(cid)[:, 0]
            bg_rms = float(np.sqrt(np.mean(sig[int(0.05 * 16000) : int(0.38 * 16000)] ** 2)))
            cmd_region = sig[int(0.45 * 16000) : int(1.90 * 16000)]
            hop = 320
            blocks = cmd_region[: (len(cmd_region) // hop) * hop].reshape(-1, hop)
            frms = np.sqrt(np.mean(blocks ** 2, axis=1))
            top_rms = float(np.sqrt(np.mean(np.sort(frms)[-max(1, len(frms) // 3) :] ** 2)))
            boost_db = 20.0 * math.log10(max(top_rms, 1e-12) / max(bg_rms, 1e-12))
            estop_probe[cid] = {
                "bg_rms": round(bg_rms, 4),
                "cmd_top_rms": round(top_rms, 4),
                "cmd_over_bg_db": round(boost_db, 2),
            }
            if bg_rms < 0.03 or boost_db < 3.0:
                errors.append(
                    f"probe estop: {cid} insufficient background or speech contrast (bg={bg_rms:.4f}, boost={boost_db:.2f} dB)"
                )
        else:
            errors.append(f"probe estop: missing {cid}")
    probes["estop_urgent"] = estop_probe

    # Probe G: Exact 120 BPM djembe rhythm & +120 ms AV-sync lag
    if "music_120bpm_beat_real" in pcm_cache:
        sig = _sig("music_120bpm_beat_real")[:, 0]
        hop = 80
        env = np.array([float(np.sqrt(np.mean(sig[i : i + hop] ** 2))) for i in range(0, len(sig) - hop + 1, hop)])
        lag_range = range(80, 121)
        lag_scores: list[tuple[int, float]] = []
        for lag in lag_range:
            a = env[:-lag] - float(np.mean(env[:-lag]))
            b = env[lag:] - float(np.mean(env[lag:]))
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            score = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
            lag_scores.append((lag, score))
        best_idx, peak_ac = max(lag_scores, key=lambda kv: kv[1])
        period_ms = best_idx * 5.0
        bpm = 60000.0 / period_ms
        probes["rhythm_120bpm"] = {"period_ms": period_ms, "measured_bpm": round(bpm, 2), "env_autocorr": round(peak_ac, 4)}
        if abs(bpm - 120.0) > 1.0 or peak_ac < 0.75:
            errors.append(f"probe rhythm_120bpm: measured {bpm:.2f} BPM (autocorr={peak_ac:.3f}), expected 120.0 BPM")
    else:
        errors.append("probe rhythm_120bpm: missing music_120bpm_beat_real")

    if "av_sync_0ms" in pcm_cache and "av_sync_plus120ms_desync" in pcm_cache:
        s0 = _sig("av_sync_0ms")[:, 0]
        s1 = _sig("av_sync_plus120ms_desync")[:, 0]
        n_fft = 1 << int(math.ceil(math.log2(len(s0) + len(s1) - 1)))
        cc = np.fft.irfft(np.fft.rfft(s1, n_fft) * np.conj(np.fft.rfft(s0, n_fft)), n_fft)
        best_lag = int(np.argmax(cc[:4001]))
        lag_ms = best_lag / 16.0
        corr_val = float(cc[best_lag]) / max(float(np.linalg.norm(s0) * np.linalg.norm(s1)), 1e-12)
        probes["av_sync_desync"] = {"lag_samples": best_lag, "lag_ms": round(lag_ms, 3), "norm_corr": round(corr_val, 5)}
        if abs(lag_ms - 120.0) > 1.0 or corr_val < 0.95:
            errors.append(f"probe av_sync: measured lag {lag_ms:.2f} ms (corr={corr_val:.4f}), expected +120.0 ms")
    else:
        errors.append("probe av_sync: missing av_sync files")

    return {
        "passed": len(errors) == 0,
        "manifest": str(manifest_path.relative_to(root) if manifest_path.is_relative_to(root) else manifest_path),
        "total_clips": len(clips),
        "new_v2_clips": sum(1 for c in clips if c.get("path", "").startswith("assets/audio/v2/")),
        "reused_real_masters": sum(1 for c in clips if not c.get("path", "").startswith("assets/audio/v2/")),
        "controlled_tts_demo_count": sum(1 for c in clips if c.get("provenance_tier") == "controlled_tts_demo"),
        "error_count": len(errors),
        "errors": errors,
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V2_PATH)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args()

    report = audit_audio_pack_v2(args.manifest.resolve(), ROOT)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[{status}] Audio Pack v2 Audit: {report['total_clips']} clips "
            f"({report['new_v2_clips']} new v2 + {report['reused_real_masters']} reused real masters, "
            f"controlled_tts_demo={report['controlled_tts_demo_count']}), "
            f"{report['error_count']} errors."
        )
        for name, data in report["probes"].items():
            print(f"  - probe {name}: {json.dumps(data, ensure_ascii=False)}")
        for err in report["errors"]:
            print(f"  [ERROR] {err}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
