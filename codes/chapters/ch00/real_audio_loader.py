"""Deterministic loader and provenance tracker for real downloaded/recorded audio masters.

Loads real 16-bit PCM WAV masters from ``assets/audio/real_voice/downloaded/`` and
``assets/audio/real_voice/rv_*.wav`` using only Python stdlib + NumPy:
- deterministic bandlimited FFT resampling
- exact-length slicing or crossfaded loop stitching
- DC offset removal
- exact RMS normalization (linear or dBFS) with optional peak ceiling
- 15 ms (configurable) zero-endpoint squared-sine edge taper (anti-click)
- automatic SHA-256 provenance tracking for ``manifest["generator_inputs"]``
"""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from typing import Mapping, Sequence
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REAL_VOICE_DIR = ROOT / "assets" / "audio" / "real_voice"
DOWNLOADED_VOICE_DIR = REAL_VOICE_DIR / "downloaded"


def resolve_real_audio_path(name: str | Path) -> Path:
    """Resolve a real audio master name to its verified path under assets/audio/real_voice/."""
    raw = Path(name)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(DOWNLOADED_VOICE_DIR / raw)
        candidates.append(REAL_VOICE_DIR / raw)
        candidates.append(ROOT / raw)
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            if not resolved.is_relative_to(REAL_VOICE_DIR.resolve()):
                raise ValueError(f"Real audio path must reside under {REAL_VOICE_DIR}: {resolved}")
            return resolved
    raise FileNotFoundError(
        f"Real audio master not found for {name!r}; searched {DOWNLOADED_VOICE_DIR} and {REAL_VOICE_DIR}"
    )


def real_audio_relpath(name: str | Path) -> str:
    """Return checkout-independent POSIX relative path for a real audio master."""
    return resolve_real_audio_path(name).relative_to(ROOT.resolve()).as_posix()


def real_audio_digests(names: Sequence[str | Path]) -> dict[str, str]:
    """Compute SHA-256 digests keyed by repository-relative POSIX path for real audio masters."""
    digests: dict[str, str] = {}
    for name in names:
        path = resolve_real_audio_path(name)
        rel = path.relative_to(ROOT.resolve()).as_posix()
        digests[rel] = sha256(path.read_bytes()).hexdigest()
    return dict(sorted(digests.items()))


def merge_generator_inputs(
    base_digests: Mapping[str, str],
    audio_names: Sequence[str | Path],
) -> dict[str, str]:
    """Merge Python generator input digests with real-audio master SHA-256 dependencies."""
    merged = dict(base_digests)
    merged.update(real_audio_digests(audio_names))
    return dict(sorted(merged.items()))


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed PCM16 WAV file as float64 mono in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2 or wf.getcomptype() != "NONE" or n_frames <= 0 or sample_rate <= 0:
            raise ValueError(f"Expected non-empty PCM16 WAV: {path}")
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        samples = samples.reshape(n_frames, channels).mean(axis=1)
    return samples, int(sample_rate)


def remove_dc(signal: np.ndarray) -> np.ndarray:
    """Subtract DC mean from a 1D float64 waveform."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return arr - float(np.mean(arr))


def resample_deterministic(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Deterministic pure-NumPy bandlimited FFT resampling."""
    arr = np.asarray(signal, dtype=np.float64)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive: orig_sr={orig_sr}, target_sr={target_sr}")
    if orig_sr == target_sr or arr.size == 0:
        return arr.copy()
    n_in = arr.size
    n_out = max(1, int(round(n_in * (float(target_sr) / float(orig_sr)))))
    spec_in = np.fft.rfft(arr)
    n_bins_out = n_out // 2 + 1
    spec_out = np.zeros(n_bins_out, dtype=np.complex128)
    n_copy = min(spec_in.size, n_bins_out)
    spec_out[:n_copy] = spec_in[:n_copy]
    if n_in % 2 == 0 and n_copy == spec_in.size and n_bins_out > spec_in.size:
        spec_out[n_copy - 1] *= 0.5
    if n_out % 2 == 0 and n_copy == n_bins_out and spec_in.size > n_bins_out:
        spec_out[-1] = spec_out[-1].real
    out = np.fft.irfft(spec_out, n=n_out) * (float(n_out) / float(n_in))
    return out


def apply_edge_fade(
    signal: np.ndarray,
    sample_rate: int,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Apply zero-endpoint squared-sine fade-in and fade-out (default 15 ms)."""
    out = np.array(signal, dtype=np.float64, copy=True)
    if fade_ms <= 0.0 or out.size == 0:
        return out
    n_fade = min(int(round((fade_ms / 1000.0) * sample_rate)), out.size // 2)
    if n_fade > 1:
        ramp = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, n_fade, dtype=np.float64)) ** 2
        out[:n_fade] *= ramp
        out[-n_fade:] *= ramp[::-1]
    elif n_fade == 1:
        out[0] = 0.0
        out[-1] = 0.0
    return out


def fit_to_length(
    signal: np.ndarray,
    target_samples: int,
    sample_rate: int,
    *,
    offset_s: float = 0.0,
    crossfade_ms: float = 40.0,
) -> np.ndarray:
    """Deterministically slice or crossfade-stitch a 1D waveform to exact target_samples."""
    arr = np.asarray(signal, dtype=np.float64)
    if target_samples <= 0:
        raise ValueError(f"target_samples must be positive, got {target_samples}")
    if arr.size == 0:
        raise ValueError("Cannot fit empty waveform")

    n_src = arr.size
    start = int(round(offset_s * sample_rate)) % n_src
    if start + target_samples <= n_src:
        return arr[start : start + target_samples].copy()

    # Build a seamlessly wrapped/extended stream via complementary Hann crossfade
    rotated = np.concatenate([arr[start:], arr[:start]]) if start > 0 else arr.copy()
    if rotated.size >= target_samples:
        # Smooth the single wrap boundary between arr[start:] and arr[:start]
        xfade = min(
            int(round((crossfade_ms / 1000.0) * sample_rate)),
            n_src - start,
            start,
            n_src // 4,
        )
        if xfade > 1:
            part_a = arr[start:]
            part_b = arr[:start]
            u = np.linspace(0.0, 1.0, xfade, dtype=np.float64)
            w_out = 0.5 * (1.0 + np.cos(math.pi * u))
            w_in = 1.0 - w_out
            stitched = np.concatenate([
                part_a[:-xfade],
                part_a[-xfade:] * w_out + part_b[:xfade] * w_in,
                part_b[xfade:],
            ])
            if stitched.size >= target_samples:
                return stitched[:target_samples].copy()
            rotated = stitched
        else:
            return rotated[:target_samples].copy()

    # Repeatedly crossfade-append until reaching target_samples
    xfade = min(int(round((crossfade_ms / 1000.0) * sample_rate)), max(1, rotated.size // 4))
    u = np.linspace(0.0, 1.0, xfade, dtype=np.float64)
    w_out = 0.5 * (1.0 + np.cos(math.pi * u))
    w_in = 1.0 - w_out
    buf = rotated.copy()
    while buf.size < target_samples:
        if xfade > 1 and buf.size > xfade and rotated.size > xfade:
            overlap = buf[-xfade:] * w_out + rotated[:xfade] * w_in
            buf = np.concatenate([buf[:-xfade], overlap, rotated[xfade:]])
        else:
            buf = np.concatenate([buf, rotated])
    return buf[:target_samples].copy()


def normalize_rms(
    signal: np.ndarray,
    target_rms: float | None = None,
    *,
    target_dbfs: float | None = None,
    max_peak: float | None = 0.95,
) -> np.ndarray:
    """Scale waveform to exact RMS (linear or dBFS), with optional hard peak ceiling."""
    arr = np.asarray(signal, dtype=np.float64)
    if target_rms is None and target_dbfs is None:
        return arr.copy()
    if target_rms is not None and target_dbfs is not None:
        raise ValueError("Specify at most one of target_rms or target_dbfs")
    desired_rms = float(target_rms) if target_rms is not None else 10.0 ** (float(target_dbfs) / 20.0)
    if desired_rms <= 0.0 or not math.isfinite(desired_rms):
        raise ValueError(f"Invalid target RMS: {desired_rms}")
    cur_rms = math.sqrt(float(np.mean(arr * arr)))
    if cur_rms <= 1e-12:
        return arr.copy()
    out = arr * (desired_rms / cur_rms)
    if max_peak is not None:
        peak = float(np.max(np.abs(out)))
        if peak > float(max_peak):
            out = out * (float(max_peak) / peak)
    return out


def load_real_audio(
    name: str | Path,
    *,
    target_sr: int = 16000,
    target_samples: int | None = None,
    offset_s: float = 0.0,
    crossfade_ms: float = 40.0,
    do_remove_dc: bool = True,
    target_rms: float | None = None,
    target_dbfs: float | None = None,
    max_peak: float | None = None,
    peak_normalize: float | None = None,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Load and deterministically condition a real audio master for tutorial demos."""
    path = resolve_real_audio_path(name)
    sig, sr = read_wav_mono(path)
    if sr != target_sr:
        sig = resample_deterministic(sig, sr, target_sr)
    if target_samples is not None:
        sig = fit_to_length(sig, target_samples, target_sr, offset_s=offset_s, crossfade_ms=crossfade_ms)
    if do_remove_dc:
        sig = remove_dc(sig)
    if target_rms is not None or target_dbfs is not None:
        sig = normalize_rms(sig, target_rms=target_rms, target_dbfs=target_dbfs, max_peak=max_peak)
    if peak_normalize is not None:
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-12:
            sig = sig * (float(peak_normalize) / peak)
    if fade_ms > 0.0:
        sig = apply_edge_fade(sig, target_sr, fade_ms=fade_ms)
    return sig
