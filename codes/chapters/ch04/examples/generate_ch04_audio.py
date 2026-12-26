"""Generate deterministic Chapter 4 audio demonstrations + MANIFEST.json (zero GPU).

Group A (multistream_delay_alignment, shared export gain):
    - ch04_multistream_aligned.wav    : 4-syllable utterance with aligned q=1 semantic base + q=2..8 fine harmonics (0 ms offset)
    - ch04_multistream_misaligned.wav : Same utterance with q=2..8 fine harmonics delayed +80 ms (1 Mimi frame) + phase smear

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio
    .venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
    .venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch00.real_audio_loader import (
    apply_edge_fade,
    load_real_audio,
    merge_generator_inputs,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202604

SYLLABLE_ONSETS_S = (0.04, 0.64, 1.32, 1.92)
FRAME_MISALIGNMENT_MS = 80.0  # Exact 1-frame shift at 12.5 Hz Mimi codec rate

INPUTS = generator_inputs(__file__)
REAL_AUDIO_SOURCES = ("zh_female_clean.wav", "zh_male_clean.wav")
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch04_multistream_aligned.wav",
    "ch04_multistream_misaligned.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _shift_signal(sig: np.ndarray, shift_samples: int) -> np.ndarray:
    """Causal zero-padded integer-sample delay (positive shift delays signal in time)."""
    out = np.zeros_like(sig)
    if shift_samples == 0:
        return sig.copy()
    if shift_samples > 0:
        if shift_samples < sig.size:
            out[shift_samples:] = sig[:-shift_samples]
    else:
        k = -shift_samples
        if k < sig.size:
            out[:-k] = sig[k:]
    return out


def _band_envelope(sig: np.ndarray, sample_rate: int, f_lo: float, f_hi: float, frame_hz: float = 100.0) -> np.ndarray:
    """Compute band-limited RMS amplitude envelope at frame_hz for cross-band lag audit."""
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate)
    band = np.where((freqs >= f_lo) & (freqs <= f_hi), spec, 0.0)
    x_band = np.fft.irfft(band, n=sig.size)
    hop = int(round(sample_rate / frame_hz))
    n_frames = sig.size // hop
    frames = x_band[: n_frames * hop].reshape(n_frames, hop)
    return np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)


def _crossband_lag_and_corr(sig: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Measure lag (ms) of high-band (>1.4 kHz) relative to low-band (<950 Hz) and zero-lag corr."""
    env_lo = _band_envelope(sig, sample_rate, 80.0, 950.0, frame_hz=100.0)
    env_hi = _band_envelope(sig, sample_rate, 1400.0, 7200.0, frame_hz=100.0)
    a = env_lo - np.mean(env_lo)
    b = env_hi - np.mean(env_hi)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    zero_lag_corr = float(np.dot(a, b) / denom)

    max_lag = 20  # +/- 200 ms at 100 Hz
    best_lag = 0
    best_val = -1e9
    n = a.size
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            c = float(np.dot(a[: n - k], b[k:n]) / denom)
        else:
            c = float(np.dot(a[-k:n], b[: n + k]) / denom)
        if c > best_val:
            best_val = c
            best_lag = k
    return float(best_lag * 10.0), zero_lag_corr


def _synthesize_multistream_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose real Mandarin female + male speech into q=1 semantic base vs q=2..8 fine streams."""
    seg_len = int(round(1.20 * sample_rate))  # 1.20 s each
    zh_f = load_real_audio(
        "zh_female_clean.wav",
        target_sr=sample_rate,
        target_samples=seg_len,
        offset_s=0.0,
        do_remove_dc=True,
        target_rms=0.18,
        max_peak=0.88,
        fade_ms=20.0,
    )
    zh_m = load_real_audio(
        "zh_male_clean.wav",
        target_sr=sample_rate,
        target_samples=seg_len,
        offset_s=0.30,
        do_remove_dc=True,
        target_rms=0.18,
        max_peak=0.88,
        fade_ms=20.0,
    )

    phrase = np.zeros(n_samples, dtype=np.float64)
    s_f = int(round(0.04 * sample_rate))
    s_m = int(round(1.32 * sample_rate))
    phrase[s_f : s_f + seg_len] += zh_f
    phrase[s_m : min(n_samples, s_m + seg_len)] += zh_m[: min(seg_len, n_samples - s_m)]
    phrase /= float(np.max(np.abs(phrase))) + 1e-12
    phrase *= 0.85

    # Exact zero-phase frequency-domain partition of unity (w_base + w_mid + w_high == 1.0):
    # q=1 semantic base (< 950 Hz), q=2..4 mid formants (950-2350 Hz), q=5..8 fine harmonics/fricatives (> 2350 Hz)
    spec = np.fft.rfft(phrase)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    w_base = 1.0 / (1.0 + np.exp((freqs - 950.0) / 85.0))
    w_high = 1.0 / (1.0 + np.exp((2350.0 - freqs) / 140.0))
    w_mid = np.clip(1.0 - w_base - w_high, 0.0, 1.0)
    w_sum = w_base + w_mid + w_high
    w_base /= w_sum
    w_mid /= w_sum
    w_high /= w_sum

    base_stream = np.fft.irfft(spec * w_base, n=n_samples)
    mid_stream = np.fft.irfft(spec * w_mid, n=n_samples)
    high_stream = np.fft.irfft(spec * w_high, n=n_samples)

    # Proper Delay Pattern alignment: all codebooks de-staggered to exact 0 ms lock
    aligned = apply_edge_fade(base_stream + mid_stream + high_stream, sample_rate, fade_ms=20.0)

    # Misaligned multi-stream decoding: fine codebooks q=2..8 shifted by +1 Mimi frame (+80 ms)
    # plus subtle inter-codebook metallic phase dispersion (+12 ms stagger between q=2..4 and q=5..8)
    shift_1frame = int(round((FRAME_MISALIGNMENT_MS / 1000.0) * sample_rate))  # 1280 samples
    shift_fine_spread = int(round(0.012 * sample_rate))  # 12 ms extra metallic comb smear on top codebooks
    mid_delayed = _shift_signal(mid_stream, shift_1frame)
    high_delayed = 0.74 * _shift_signal(high_stream, shift_1frame) - 0.32 * _shift_signal(
        high_stream, shift_1frame + shift_fine_spread
    )
    misaligned = apply_edge_fade(base_stream + mid_delayed + high_delayed, sample_rate, fade_ms=20.0)

    return aligned, misaligned


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _signal_stats(sig: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    peak = float(np.max(np.abs(sig))) + 1e-12
    return round(20.0 * math.log10(rms), 3), round(20.0 * math.log10(peak), 3)


def synthesize_all_ch04_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 2 deterministic Chapter 4 WAVs + MANIFEST dict in memory."""
    aligned_raw, misaligned_raw = _synthesize_multistream_pair(N_SAMPLES, SAMPLE_RATE)
    group_a_raw = {
        "ch04_multistream_aligned.wav": aligned_raw,
        "ch04_multistream_misaligned.wav": misaligned_raw,
    }
    peak_a = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_a = round(0.85 / max(peak_a, 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    al_lag_ms, al_corr0 = _crossband_lag_and_corr(group_a["ch04_multistream_aligned.wav"], SAMPLE_RATE)
    mis_lag_ms, mis_corr0 = _crossband_lag_and_corr(group_a["ch04_multistream_misaligned.wav"], SAMPLE_RATE)

    meta_desc = {
        "ch04_multistream_aligned.wav": (
            "multistream_delay_alignment",
            gain_a,
            "16 kHz real Mandarin female + male speech (zh_female_clean.wav + zh_male_clean.wav) with properly aligned q=1 base and q=2..8 fine acoustic codebooks (0 ms offset)",
        ),
        "ch04_multistream_misaligned.wav": (
            "multistream_delay_alignment",
            gain_a,
            "Same real Mandarin female + male speech with q=2..8 fine harmonics and consonant bursts misaligned by +80 ms (1 Mimi frame) causing ghostly double-echo phase smear",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = group_a[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
            "syllable_onsets_s": list(SYLLABLE_ONSETS_S),
        }
        if fname == "ch04_multistream_aligned.wav":
            entry["codebook_misalignment_ms"] = 0.0
            entry["measured_crossband_lag_ms"] = round(al_lag_ms, 2)
            entry["zero_lag_band_corr"] = round(al_corr0, 4)
        else:
            entry["codebook_misalignment_ms"] = FRAME_MISALIGNMENT_MS
            entry["measured_crossband_lag_ms"] = round(mis_lag_ms, 2)
            entry["zero_lag_band_corr"] = round(mis_corr0, 4)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": merge_generator_inputs(input_digests(INPUTS), REAL_AUDIO_SOURCES),
        "schema_version": "1.0",
        "chapter": "ch04",
        "generator": "codes/chapters/ch04/examples/generate_ch04_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "multistream_delay_alignment": gain_a,
        },
        "physical_diagnostics": {
            "frame_rate_hz": 12.5,
            "frame_misalignment_ms": FRAME_MISALIGNMENT_MS,
            "aligned_crossband_lag_ms": round(al_lag_ms, 2),
            "misaligned_crossband_lag_ms": round(mis_lag_ms, 2),
            "aligned_zero_lag_corr": round(al_corr0, 4),
            "misaligned_zero_lag_corr": round(mis_corr0, 4),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wav-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_audio(output_dir: Path = AUDIO_DIR) -> dict:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_bytes_map, manifest = synthesize_all_ch04_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch04_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening instructions for Chapter 6 (package ch04)."""
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 6 Blind-Listening Guide (Shared Export Gain, 16 kHz, Real Mandarin Speech) ===",
                "",
                "[Group A: Multi-Stream RVQ Delay Pattern Alignment vs. 1-Frame (80 ms) Misalignment]",
                "  Files: ch04_multistream_aligned.wav -> ch04_multistream_misaligned.wav",
                "  1. Play ch04_multistream_aligned.wav first, then ch04_multistream_misaligned.wav, focusing on the real Mandarin female phrase (0.04-1.24 s) and male phrase (1.32-2.52 s).",
                "  2. Listen for how crisp consonant attacks and upper harmonics fuse cleanly in the aligned clip, whereas in the misaligned clip every spoken syllable splits into a muffled low-band vowel followed 80 ms later by a ghostly double-echo metallic smear.",
                "  3. Even a single 80 ms frame slip between semantic codebook q=1 and acoustic codebooks q=2..8 destroys perceptual fusion, which is why multi-stream Omni LMs require exact Delay Pattern staggering or RQ-Transformer depth conditioning.",
            ]
        )
    return "\n".join(
        [
            "=== 第 6 章盲听导览指南（组内共享导出增益，16 kHz，真实中文男女声母源） ===",
            "",
            "【A 组：多流 RVQ 延迟模式对齐 vs. 错位 1 帧（80 ms）】",
            "  文件：ch04_multistream_aligned.wav -> ch04_multistream_misaligned.wav",
            "  1. 先播放 ch04_multistream_aligned.wav，再播放 ch04_multistream_misaligned.wav，重点关注前半段真实女声（0.04-1.24 s，zh_female_clean.wav）与后半段真实男声（1.32-2.52 s，zh_male_clean.wav）的字音起音。",
            "  2. 对齐版本中辅音爆发与高频谐波自然融合；错位版本中每个音节都会分裂成先出的闷低频基音和晚到 80 ms 的重影金属拖尾。",
            "  3. 仅 1 帧（80 ms）的语义码本 q=1 与声学码本 q=2..8 错位就足以破坏听觉融合，这正是多流全模态大模型必须严格执行 Delay Pattern 交错或 RQ-Transformer 深度条件化的原因。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch04 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    diag = manifest["physical_diagnostics"]
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(
        f"  Cross-band lag: aligned={diag['aligned_crossband_lag_ms']:+.1f} ms (r0={diag['aligned_zero_lag_corr']:.3f})"
        f" vs misaligned={diag['misaligned_crossband_lag_ms']:+.1f} ms (r0={diag['misaligned_zero_lag_corr']:.3f})"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
