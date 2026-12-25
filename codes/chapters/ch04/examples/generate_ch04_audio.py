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

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202604

SYLLABLE_ONSETS_S = (0.16, 0.76, 1.36, 1.96)
FRAME_MISALIGNMENT_MS = 80.0  # Exact 1-frame shift at 12.5 Hz Mimi codec rate

INPUTS = generator_inputs(__file__)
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
    """Synthesize a 4-syllable /pa-ti-ke-so/ phrase decomposed into q=1 base vs q=2..8 fine streams."""
    rng = np.random.default_rng(SEED)
    t_all = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Expressive continuous pitch contour across the 4 syllables
    f0_all = (
        154.0
        + 26.0 * np.sin(math.pi * t_all / DURATION_S)
        + 12.0 * np.sin(2.0 * math.pi * 0.95 * t_all + 0.3)
        + 2.5 * np.sin(2.0 * math.pi * 5.2 * t_all)
    )
    phase_all = 2.0 * math.pi * np.cumsum(f0_all) / sample_rate

    # 4 distinct syllables: (onset_s, dur_s, consonant_type, [(fc, bw, gain), ...])
    syllables = [
        (0.16, 0.46, "plosive_p", [(730.0, 85.0, 1.0), (1120.0, 110.0, 0.85), (2450.0, 160.0, 0.55), (3550.0, 220.0, 0.32)]),
        (0.76, 0.46, "plosive_t", [(310.0, 70.0, 0.95), (2260.0, 120.0, 0.90), (3050.0, 175.0, 0.62), (3900.0, 230.0, 0.38)]),
        (1.36, 0.46, "plosive_k", [(515.0, 80.0, 1.0), (1860.0, 115.0, 0.88), (2540.0, 165.0, 0.58), (3620.0, 220.0, 0.35)]),
        (1.96, 0.46, "sibilant_s", [(545.0, 82.0, 1.0), (920.0, 105.0, 0.85), (2420.0, 160.0, 0.52), (3460.0, 215.0, 0.30)]),
    ]

    # Separate voiced harmonics into semantic base (q=1: < 950 Hz) vs fine acoustic detail (q=2..8: >= 950 Hz + consonants)
    base_stream = np.zeros(n_samples, dtype=np.float64)
    mid_stream = np.zeros(n_samples, dtype=np.float64)
    high_stream = np.zeros(n_samples, dtype=np.float64)

    for onset_s, dur_s, cons_kind, formants in syllables:
        s0 = int(round(onset_s * sample_rate))
        seg_n = int(round(dur_s * sample_rate))
        s1 = min(n_samples, s0 + seg_n)
        ln = s1 - s0
        if ln <= 0:
            continue

        # Consonant onset (lives strictly in fine acoustic codebooks q=2..8)
        if cons_kind == "sibilant_s":
            c_len = min(int(round(0.085 * sample_rate)), ln)
            raw_c = rng.standard_normal(c_len)
            sp_c = np.fft.rfft(raw_c)
            fr_c = np.fft.rfftfreq(c_len, d=1.0 / sample_rate)
            bp_c = np.exp(-0.5 * ((fr_c - 5400.0) / 1100.0) ** 2)
            cons = np.fft.irfft(sp_c * bp_c, n=c_len)
            cons /= float(np.max(np.abs(cons))) + 1e-12
            cons *= 0.48 * (np.sin(math.pi * np.linspace(0.0, 1.0, c_len)) ** 0.55)
            high_stream[s0 : s0 + c_len] += cons
            v_delay = int(round(0.065 * sample_rate))
        else:
            c_len = min(int(round(0.024 * sample_rate)), ln)
            raw_c = rng.standard_normal(c_len)
            sp_c = np.fft.rfft(raw_c)
            fr_c = np.fft.rfftfreq(c_len, d=1.0 / sample_rate)
            center_hz = {"plosive_p": 1650.0, "plosive_t": 3900.0, "plosive_k": 2550.0}[cons_kind]
            bw_hz = {"plosive_p": 850.0, "plosive_t": 1150.0, "plosive_k": 900.0}[cons_kind]
            bp_c = np.exp(-0.5 * ((fr_c - center_hz) / bw_hz) ** 2)
            cons = np.fft.irfft(sp_c * bp_c, n=c_len)
            cons /= float(np.max(np.abs(cons))) + 1e-12
            tc = np.arange(c_len, dtype=np.float64) / sample_rate
            cons *= 0.54 * (1.0 - np.exp(-tc / 0.0015)) * np.exp(-tc / 0.0065)
            high_stream[s0 : s0 + c_len] += cons
            v_delay = int(round(0.014 * sample_rate))

        vs0 = s0 + v_delay
        v_len = s1 - vs0
        if v_len <= 0:
            continue
        u = np.linspace(0.0, 1.0, v_len, dtype=np.float64)
        v_env = np.clip(u / 0.07, 0.0, 1.0) * (np.sin(math.pi * u) ** 0.60)
        f0_seg = f0_all[vs0:s1]
        ph_seg = phase_all[vs0:s1]

        v_base = np.zeros(v_len, dtype=np.float64)
        v_mid = np.zeros(v_len, dtype=np.float64)
        v_high = np.zeros(v_len, dtype=np.float64)
        for h in range(1, 32):
            fh = h * f0_seg
            if float(np.min(fh)) > 6400.0:
                break
            spec_env = np.zeros(v_len, dtype=np.float64)
            for fc, bw, g in formants:
                spec_env += g / (1.0 + ((fh - fc) / bw) ** 2)
            harm_wave = (spec_env / (h ** 0.68)) * np.sin(h * ph_seg)
            # Smooth soft crossover across semantic q=1 (< 950 Hz), mid q=2..4 (950-2400 Hz), fine q=5..8 (> 2400 Hz)
            w_base = 1.0 / (1.0 + np.exp((fh - 950.0) / 85.0))
            w_high = 1.0 / (1.0 + np.exp((2350.0 - fh) / 140.0))
            w_mid = np.clip(1.0 - w_base - w_high, 0.0, 1.0)
            v_base += w_base * harm_wave
            v_mid += w_mid * harm_wave
            v_high += w_high * harm_wave

        norm_v = float(np.max(np.abs(v_base + v_mid + v_high))) + 1e-12
        base_stream[vs0:s1] += (v_base / norm_v) * 0.78 * v_env
        mid_stream[vs0:s1] += (v_mid / norm_v) * 0.78 * v_env
        high_stream[vs0:s1] += (v_high / norm_v) * 0.78 * v_env

    # Proper Delay Pattern alignment: all codebooks de-staggered to exact 0 ms lock
    aligned = base_stream + mid_stream + high_stream

    # Misaligned multi-stream decoding: fine codebooks q=2..8 shifted by +1 Mimi frame (+80 ms)
    # plus subtle inter-codebook metallic phase dispersion (+12 ms stagger between q=2..4 and q=5..8)
    shift_1frame = int(round((FRAME_MISALIGNMENT_MS / 1000.0) * sample_rate))  # 1280 samples
    shift_fine_spread = int(round(0.012 * sample_rate))  # 12 ms extra metallic comb smear on top codebooks
    mid_delayed = _shift_signal(mid_stream, shift_1frame)
    high_delayed = 0.74 * _shift_signal(high_stream, shift_1frame) - 0.32 * _shift_signal(
        high_stream, shift_1frame + shift_fine_spread
    )
    misaligned = base_stream + mid_delayed + high_delayed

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
            "16 kHz 4-syllable /pa-ti-ke-so/ utterance with properly aligned q=1 base and q=2..8 fine acoustic codebooks (0 ms offset)",
        ),
        "ch04_multistream_misaligned.wav": (
            "multistream_delay_alignment",
            gain_a,
            "Same 4-syllable utterance with q=2..8 fine harmonics and consonant bursts misaligned by +80 ms (1 Mimi frame) causing ghostly double-echo phase smear",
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
        "generator_inputs": input_digests(INPUTS),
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
                "=== Chapter 6 Blind-Listening Guide (Shared Export Gain, 16 kHz) ===",
                "",
                "[Group A: Multi-Stream RVQ Delay Pattern Alignment vs. 1-Frame (80 ms) Misalignment]",
                "  Files: ch04_multistream_aligned.wav -> ch04_multistream_misaligned.wav",
                "  1. Play ch04_multistream_aligned.wav first, then ch04_multistream_misaligned.wav, focusing on the four syllable attacks at 0.16 (/pa/), 0.76 (/ti/), 1.36 (/ke/), and 1.96 s (/so/).",
                "  2. Listen for how crisp consonant attacks and upper harmonics fuse cleanly in the aligned clip, whereas in the misaligned clip every syllable splits into a muffled vowel followed 80 ms later by a ghostly double-echo metallic smear (especially obvious on /t/ at 0.76->0.84 s and /s/ at 1.96->2.04 s).",
                "  3. Even a single 80 ms frame slip between semantic codebook q=1 and acoustic codebooks q=2..8 destroys perceptual fusion, which is why multi-stream Omni LMs require exact Delay Pattern staggering or RQ-Transformer depth conditioning.",
            ]
        )
    return "\n".join(
        [
            "=== 第 6 章盲听导览指南（组内共享导出增益，16 kHz） ===",
            "",
            "【A 组：多流 RVQ 延迟模式对齐 vs. 错位 1 帧（80 ms）】",
            "  文件：ch04_multistream_aligned.wav -> ch04_multistream_misaligned.wav",
            "  1. 先播放 ch04_multistream_aligned.wav，再播放 ch04_multistream_misaligned.wav，重点关注 0.16 s（/pa/）、0.76 s（/ti/）、1.36 s（/ke/）、1.96 s（/so/）四个音节起音。",
            "  2. 对齐版本中辅音爆发与高频谐波自然融合；错位版本中每个音节都会分裂成先出的闷元音和晚到 80 ms 的重影金属拖尾（在 0.76->0.84 s 的 /t/ 与 1.96->2.04 s 的 /s/ 处尤为明显）。",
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
