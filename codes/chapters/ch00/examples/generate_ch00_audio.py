"""Generate deterministic Chapter 0 listening WAVs, or verify them read-only.

Run from the repository root:
    .venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio
    .venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check

--check compares generator inputs, MANIFEST.json metadata, and exact WAV byte
content without creating or modifying any files.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.core.math_foundations import pcm_sqnr_db  # noqa: E402
from codes.chapters.ch00.io_contracts import (  # noqa: E402
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    validate_parent_chain,
)

SEED = 2026
DEFAULT_AUDIO_DIR = ROOT / "codes" / "chapters" / "ch00" / "audio"

INPUTS = [
    "codes/chapters/ch00/examples/generate_ch00_audio.py",
    "codes/chapters/ch00/core/math_foundations.py",
    "codes/chapters/ch00/io_contracts.py",
]

EXPECTED_WAVS = (
    "ch00_alias_clean_16k.wav",
    "ch00_alias_folded_4k.wav",
    "ch00_pcm_16bit.wav",
    "ch00_pcm_4bit_quant.wav",
)


def _fade_envelope(n_samples: int, sample_rate: int, fade_s: float = 0.02) -> np.ndarray:
    """Squared-sine fade-in and fade-out envelope (endpoints included)."""
    env = np.ones(n_samples, dtype=np.float64)
    n_fade = min(int(round(fade_s * sample_rate)), n_samples // 4)
    if n_fade > 1:
        ramp = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n_fade, dtype=np.float64)) ** 2
        env[:n_fade] = ramp
        env[-n_fade:] = ramp[::-1]
    return env


def _encode_pcm16_wav(signal: np.ndarray, sample_rate: int, export_gain: float) -> tuple[bytes, dict]:
    """Encode a 1D float64 waveform with explicit shared export_gain into PCM16 WAV bytes."""
    scaled = np.asarray(signal, dtype=np.float64) * float(export_gain)
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Waveform contains non-finite values")
    peak_linear = float(np.max(np.abs(scaled)))
    if peak_linear > 0.999:
        raise ValueError(f"Shared export gain causes clipping (peak={peak_linear:.4f})")
    pcm_int = np.clip(np.rint(scaled * 32768.0), -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_int.tobytes())
    blob = buf.getvalue()
    quant_float = pcm_int.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(quant_float ** 2)))
    peak = float(np.max(np.abs(quant_float)))
    stats = {
        "sample_rate_hz": int(sample_rate),
        "channels": 1,
        "sample_width_bytes": 2,
        "n_samples": int(pcm_int.size),
        "duration_s": round(pcm_int.size / float(sample_rate), 6),
        "export_gain": float(export_gain),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "byte_size": len(blob),
    }
    return blob, stats


def _quantize_uniform_pcm(signal: np.ndarray, bits: int) -> np.ndarray:
    """Two's-complement uniform B-bit PCM quantization on [-1, 1] (no dither)."""
    half_levels = 2 ** (bits - 1)
    step = 1.0 / half_levels  # delta_q = 2 / 2^B
    codes = np.clip(np.rint(signal / step), -half_levels, half_levels - 1)
    return codes * step


def _synthesize_chirp_16k(duration_s: float = 2.0, fs: int = 16000) -> np.ndarray:
    """Linear frequency sweep 400 Hz -> 3600 Hz at 16 kHz (crosses 4 kHz Nyquist at t=1.0 s)."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    f_start = 400.0
    f_end = 3600.0
    sweep_rate = (f_end - f_start) / duration_s
    phase = 2.0 * np.pi * (f_start * t + 0.5 * sweep_rate * (t ** 2))
    x = np.sin(phase) * _fade_envelope(n, fs, fade_s=0.02)
    return x


def _synthesize_vowel_phrase_16k(duration_s: float = 2.0, fs: int = 16000) -> np.ndarray:
    """Deterministic speech-like harmonic vowel sequence with pitch contour for PCM SQNR demo."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    vowels = [(730.0, 1090.0, 2440.0), (270.0, 2290.0, 3010.0), (300.0, 870.0, 2240.0)]
    f0 = 150.0 + 25.0 * np.sin(2.0 * np.pi * 1.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs
    seg = np.clip(t / (duration_s / len(vowels)), 0.0, len(vowels) - 1e-6)
    i0 = np.floor(seg).astype(int)
    i1 = np.minimum(i0 + 1, len(vowels) - 1)
    alpha = 0.5 * (1.0 - np.cos(np.pi * (seg - i0)))
    f1 = np.array([vowels[i][0] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][0] for i in i1]) * alpha
    f2 = np.array([vowels[i][1] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][1] for i in i1]) * alpha
    f3 = np.array([vowels[i][2] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][2] for i in i1]) * alpha

    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 22):
        hf = h * f0
        amp = (
            1.0 / np.sqrt(1.0 + ((hf - f1) / 45.0) ** 2)
            + 0.7 / np.sqrt(1.0 + ((hf - f2) / 60.0) ** 2)
            + 0.4 / np.sqrt(1.0 + ((hf - f3) / 80.0) ** 2)
        ) / math.sqrt(h)
        sig += amp * np.sin(h * phase)

    # Gentle dynamic contour so listener hears quantization noise in both loud and soft passages
    contour = (0.35 + 0.65 * (np.sin(np.pi * t / duration_s) ** 2)) * _fade_envelope(n, fs, fade_s=0.02)
    sig = sig * contour
    sig /= float(np.max(np.abs(sig)))
    return sig


def prepare_exports() -> tuple[dict[str, tuple[bytes, dict]], dict[str, dict]]:
    """Build all 4 Chapter 0 synthetic WAV payloads and group metadata deterministically."""
    alias_gain = 0.50
    pcm_gain = 0.65

    # Group 1: Nyquist sampling vs naive 4x decimation aliasing (same shared export gain)
    chirp_16k = _synthesize_chirp_16k(duration_s=2.0, fs=16000)
    chirp_4k_aliased = chirp_16k[::4]

    blob_clean_16k, info_clean_16k = _encode_pcm16_wav(chirp_16k, 16000, alias_gain)
    blob_folded_4k, info_folded_4k = _encode_pcm16_wav(chirp_4k_aliased, 4000, alias_gain)
    info_clean_16k.update({
        "group": "aliasing_nyquist",
        "description": "400 Hz to 3600 Hz linear chirp sampled cleanly at 16 kHz (Nyquist 8 kHz).",
    })
    info_folded_4k.update({
        "group": "aliasing_nyquist",
        "description": "Naive 4x decimation to 4 kHz (Nyquist 2 kHz) without anti-aliasing filter; 2000-3600 Hz folds back down to 2000-400 Hz.",
    })

    # Group 2: 16-bit vs 4-bit uniform PCM quantization (same shared export gain)
    phrase_ref = _synthesize_vowel_phrase_16k(duration_s=2.0, fs=16000)
    phrase_16bit = _quantize_uniform_pcm(phrase_ref, bits=16)
    phrase_4bit = _quantize_uniform_pcm(phrase_ref, bits=4)

    sig_pow = float(np.mean(phrase_ref ** 2))
    err_16 = float(np.mean((phrase_ref - phrase_16bit) ** 2))
    err_4 = float(np.mean((phrase_ref - phrase_4bit) ** 2))
    sqnr_16_meas = 10.0 * math.log10(sig_pow / max(err_16, 1e-18))
    sqnr_4_meas = 10.0 * math.log10(sig_pow / max(err_4, 1e-18))

    blob_pcm16, info_pcm16 = _encode_pcm16_wav(phrase_16bit, 16000, pcm_gain)
    blob_pcm4, info_pcm4 = _encode_pcm16_wav(phrase_4bit, 16000, pcm_gain)
    info_pcm16.update({
        "group": "pcm_bitdepth_sqnr",
        "quant_bits": 16,
        "theoretical_fullscale_sine_sqnr_db": round(pcm_sqnr_db(16), 2),
        "measured_sqnr_db": round(sqnr_16_meas, 2),
        "description": "Speech-like formant phrase quantized to 16-bit uniform PCM.",
    })
    info_pcm4.update({
        "group": "pcm_bitdepth_sqnr",
        "quant_bits": 4,
        "theoretical_fullscale_sine_sqnr_db": round(pcm_sqnr_db(4), 2),
        "measured_sqnr_db": round(sqnr_4_meas, 2),
        "description": "Same phrase quantized to 4-bit (16-level) uniform PCM and stored in 16-bit WAV at identical export gain.",
    })

    groups = {
        "aliasing_nyquist": {
            "export_gain": alias_gain,
            "normalization": "shared_group_gain_no_per_file_peak_norm",
            "signal": "2.0 s linear chirp 400 Hz -> 3600 Hz with 20 ms squared-sine fade",
        },
        "pcm_bitdepth_sqnr": {
            "export_gain": pcm_gain,
            "normalization": "shared_group_gain_no_per_file_peak_norm",
            "signal": "2.0 s 3-vowel harmonic formant phrase at 16 kHz with dynamic contour",
            "crest_factor_db": round(20.0 * math.log10(1.0 / math.sqrt(sig_pow)), 2),
        },
    }
    files = {
        "ch00_alias_clean_16k.wav": (blob_clean_16k, info_clean_16k),
        "ch00_alias_folded_4k.wav": (blob_folded_4k, info_folded_4k),
        "ch00_pcm_16bit.wav": (blob_pcm16, info_pcm16),
        "ch00_pcm_4bit_quant.wav": (blob_pcm4, info_pcm4),
    }
    return files, groups


def build_manifest(files: dict[str, tuple[bytes, dict]], groups: dict[str, dict]) -> dict:
    records = []
    for filename in EXPECTED_WAVS:
        blob, info = files[filename]
        records.append({
            "file": filename,
            "chapter": "ch00",
            "sha256": hashlib.sha256(blob).hexdigest(),
            **info,
        })
    return {
        "schema_version": 1,
        "chapter": "ch00",
        "seed": SEED,
        "origin": "original deterministic mathematical synthesis (pure NumPy)",
        "environment": {
            "backend": "pure_numpy",
            "float_dtype": "float64",
            "pcm_format": "int16_le",
        },
        "rights": "Original mathematical synthesis under repository MIT license; no third-party recordings.",
        "pcm": "signed little-endian 16-bit, round-to-nearest-even; no dither; shared per-group export gain",
        "listening": "Start at low device volume. No automatic playback. Controlled pedagogical synthesis only.",
        "generator_inputs": {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in INPUTS
        },
        "groups": groups,
        "files": records,
    }


def generate(destination: Path = DEFAULT_AUDIO_DIR, check: bool = False) -> dict:
    if type(check) is not bool:
        raise ValueError("check must be bool")
    destination = validate_parent_chain(destination)
    expected_members = set(EXPECTED_WAVS) | {"MANIFEST.json"}
    validate_asset_directory(destination, expected_members, check=check)

    files, groups = prepare_exports()
    manifest = build_manifest(files, groups)
    manifest_path = destination / "MANIFEST.json"

    if check:
        if not manifest_path.is_file():
            raise ValueError("MANIFEST.json is missing; run generator without --check")
        actual_manifest = strict_json_loads(manifest_path.read_bytes())
        if not same_metadata(actual_manifest, manifest):
            raise ValueError("MANIFEST.json differs from expected deterministic metadata")
        for filename, (expected_blob, _) in files.items():
            wav_path = destination / filename
            if not wav_path.is_file() or wav_path.read_bytes() != expected_blob:
                raise ValueError(f"WAV byte content differs: {filename}")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        for filename, (blob, _) in files.items():
            (destination / filename).write_bytes(blob)
        manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        strict_json_loads(manifest_text)
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")

    try:
        dest_label = destination.relative_to(ROOT).as_posix()
    except ValueError:
        dest_label = destination.as_posix()

    return {
        "destination": dest_label,
        "files": len(files),
        "groups": len(groups),
        "total_wav_bytes": sum(len(blob) for blob, _ in files.values()),
        "checked": check,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--check", action="store_true", help="Read-only verification without writing")
    args = parser.parse_args(argv)
    summary = generate(args.output, check=args.check)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
