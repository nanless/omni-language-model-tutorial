#!/usr/bin/env python3
"""Extract compact normalized waveform peaks for all repository WAV files using Python stdlib only.

Scans every `.wav` under `codes/` and `assets/` (including all 23 v2 audio assets under
`assets/audio/v2/hero/*.wav` and `assets/audio/v2/scenes/*.wav`, covering 162 WAVs total)
using `wave` + `struct` (zero third-party dependencies), computes 160 normalized peak
integers in `[0..100]`, optionally merges precomputed Opus peaks from
`assets/audio/real_bench/audio_peaks_opus.json` when non-empty, and writes a compact JSON
catalog at `assets/audio/audio_peaks.json` (< 256 KiB) for Web Canvas waveform scrubbing.

Strictly isolated from PDF generation.

Usage:
    python3 scripts/build_audio_peaks.py
    python3 scripts/build_audio_peaks.py --check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import wave

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = Path("assets/audio/audio_peaks.json")
DEFAULT_OPUS_PEAKS = Path("assets/audio/real_bench/audio_peaks_opus.json")
DEFAULT_BINS = 160
MAX_OUTPUT_BYTES = 256 * 1024  # 256 KiB hard ceiling (262144 bytes)
SCAN_DIRS = ("codes", "assets")
V2_AUDIO_SUBDIRS = ("assets/audio/v2/hero", "assets/audio/v2/scenes")


def _decode_frame_abs_amplitudes(raw: bytes, sampwidth: int, nchannels: int) -> list[int]:
    """Decode raw PCM bytes into per-frame peak absolute sample amplitude across channels."""
    frame_size = sampwidth * nchannels
    if frame_size <= 0 or not raw:
        return []
    nframes = len(raw) // frame_size
    if nframes == 0:
        return []

    if sampwidth == 2:
        total_samples = nframes * nchannels
        samples = struct.unpack(f"<{total_samples}h", raw[: total_samples * 2])
        if nchannels == 1:
            return [abs(s) for s in samples]
        out: list[int] = []
        for idx in range(0, total_samples, nchannels):
            peak = 0
            for c in range(nchannels):
                val = abs(samples[idx + c])
                if val > peak:
                    peak = val
            out.append(peak)
        return out

    if sampwidth == 1:
        # 8-bit PCM WAV is unsigned [0..255] centered at 128
        total_samples = nframes * nchannels
        buf = raw[:total_samples]
        if nchannels == 1:
            return [abs(b - 128) for b in buf]
        out = []
        for idx in range(0, total_samples, nchannels):
            peak = 0
            for c in range(nchannels):
                val = abs(buf[idx + c] - 128)
                if val > peak:
                    peak = val
            out.append(peak)
        return out

    if sampwidth == 3:
        # 24-bit signed little-endian PCM
        out = []
        mv = memoryview(raw)
        for frame_idx in range(nframes):
            base = frame_idx * frame_size
            peak = 0
            for c in range(nchannels):
                off = base + c * 3
                val = int.from_bytes(mv[off : off + 3], byteorder="little", signed=True)
                aval = abs(val)
                if aval > peak:
                    peak = aval
            out.append(peak)
        return out

    if sampwidth == 4:
        total_samples = nframes * nchannels
        samples = struct.unpack(f"<{total_samples}i", raw[: total_samples * 4])
        if nchannels == 1:
            return [abs(s) for s in samples]
        out = []
        for idx in range(0, total_samples, nchannels):
            peak = 0
            for c in range(nchannels):
                val = abs(samples[idx + c])
                if val > peak:
                    peak = val
            out.append(peak)
        return out

    raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")


def extract_wav_peaks(wav_path: Path, num_bins: int = DEFAULT_BINS) -> dict[str, object]:
    """Read a WAV file with stdlib `wave` + `struct` and return metadata + normalized peaks."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    with wave.open(str(wav_path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    duration_sec = round(nframes / framerate, 4) if framerate > 0 else 0.0
    amps = _decode_frame_abs_amplitudes(raw, sampwidth, nchannels)

    if not amps:
        peaks = [0] * num_bins
    else:
        total = len(amps)
        raw_bins: list[int] = []
        for b in range(num_bins):
            start = (b * total) // num_bins
            end = ((b + 1) * total) // num_bins
            if end <= start:
                end = min(total, start + 1)
            if start >= total:
                raw_bins.append(0)
            else:
                raw_bins.append(max(amps[start:end]))

        max_amp = max(raw_bins) if raw_bins else 0
        if max_amp <= 0:
            peaks = [0] * num_bins
        else:
            peaks = [
                max(0, min(100, int(round((val / max_amp) * 100))))
                for val in raw_bins
            ]

    return {
        "duration_sec": duration_sec,
        "sample_rate": int(framerate),
        "channels": int(nchannels),
        "peaks": peaks,
    }


def discover_wav_files(root: Path) -> list[Path]:
    """Find all `.wav` files under `codes/` and `assets/` (incl. v2 hero/scenes), sorted by POSIX path."""
    seen: set[Path] = set()
    wavs: list[Path] = []
    for sub in (*SCAN_DIRS, *V2_AUDIO_SUBDIRS):
        base = root / sub
        if not base.is_dir():
            continue
        for p in base.rglob("*.wav"):
            if p.is_file():
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    wavs.append(p)
    wavs.sort(key=lambda p: p.relative_to(root).as_posix())
    return wavs


def load_opus_peaks(
    root: Path = DEFAULT_ROOT,
    opus_peaks_path: Path = DEFAULT_OPUS_PEAKS,
    num_bins: int = DEFAULT_BINS,
) -> dict[str, dict[str, object]]:
    """Load precomputed Opus peak envelopes from `assets/audio/real_bench/audio_peaks_opus.json`.

    Returns an empty dict when the catalog is absent or its `peaks` mapping is empty so
    the generated `assets/audio/audio_peaks.json` stays bit-identical to the WAV baseline.
    """
    resolved = opus_peaks_path if opus_peaks_path.is_absolute() else (root / opus_peaks_path)
    if not resolved.is_file():
        return {}
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Opus peaks catalog must be a JSON object: {resolved}")
    raw_peaks = data.get("peaks")
    if raw_peaks is None:
        return {}
    if not isinstance(raw_peaks, dict):
        raise ValueError(f"Opus peaks catalog `peaks` must be a JSON object: {resolved}")
    if not raw_peaks:
        return {}

    declared_bins = data.get("num_bins")
    if declared_bins is not None and (
        not isinstance(declared_bins, int) or isinstance(declared_bins, bool) or declared_bins != num_bins
    ):
        raise ValueError(
            f"Opus peaks catalog num_bins={declared_bins!r} does not match expected num_bins={num_bins}"
        )

    merged: dict[str, dict[str, object]] = {}
    for rel_key, entry in sorted(raw_peaks.items()):
        if not isinstance(rel_key, str) or not rel_key.strip():
            raise ValueError(f"Invalid Opus peaks key in {resolved}: {rel_key!r}")
        if isinstance(entry, dict):
            bins = entry.get("peaks")
            duration_sec = entry.get("duration_sec", 0.0)
            sample_rate = entry.get("sample_rate", 48000)
            channels = entry.get("channels", 1)
        elif isinstance(entry, list):
            bins = entry
            duration_sec = 0.0
            sample_rate = 48000
            channels = 1
        else:
            raise ValueError(f"Opus peaks entry for {rel_key!r} must be a dict or list")

        if not isinstance(bins, list) or len(bins) != num_bins:
            raise ValueError(
                f"Opus peaks for {rel_key!r} must have {num_bins} bins "
                f"(got {len(bins) if isinstance(bins, list) else type(bins).__name__})"
            )
        norm_bins: list[int] = []
        for idx, val in enumerate(bins):
            if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 100):
                raise ValueError(f"Opus peak bin {idx} for {rel_key!r} must be int in [0..100], got {val!r}")
            norm_bins.append(val)

        merged[rel_key] = {
            "duration_sec": round(float(duration_sec), 4),
            "sample_rate": int(sample_rate),
            "channels": int(channels),
            "peaks": norm_bins,
        }
    return merged


def build_audio_peaks_payload(
    root: Path = DEFAULT_ROOT,
    num_bins: int = DEFAULT_BINS,
    opus_peaks_path: Path = DEFAULT_OPUS_PEAKS,
) -> dict[str, object]:
    """Build the full audio peaks JSON dictionary for the repository."""
    wavs = discover_wav_files(root)
    files_map: dict[str, dict[str, object]] = {}
    for wav_path in wavs:
        rel_key = wav_path.relative_to(root).as_posix()
        files_map[rel_key] = extract_wav_peaks(wav_path, num_bins=num_bins)

    opus_map = load_opus_peaks(root=root, opus_peaks_path=opus_peaks_path, num_bins=num_bins)
    if opus_map:
        for rel_key, entry in opus_map.items():
            if rel_key in files_map:
                raise ValueError(f"Duplicate audio peaks key between WAV and Opus catalogs: {rel_key}")
            files_map[rel_key] = entry
        files_map = dict(sorted(files_map.items()))

    return {
        "version": 1,
        "num_bins": int(num_bins),
        "count": len(files_map),
        "files": files_map,
    }


def serialize_compact_json(payload: dict[str, object]) -> bytes:
    """Serialize payload as compact UTF-8 JSON with trailing newline."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    return text.encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Repository root directory (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path relative to root or absolute (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--opus-peaks",
        type=Path,
        default=DEFAULT_OPUS_PEAKS,
        help=f"Optional Opus peaks catalog relative to root or absolute (default: {DEFAULT_OPUS_PEAKS})",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help=f"Normalized peak bins per WAV file (default: {DEFAULT_BINS})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing JSON matches fresh extraction and stays < 256 KiB without modifying disk.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_path = args.output if args.output.is_absolute() else (root / args.output)
    payload = build_audio_peaks_payload(
        root=root,
        num_bins=args.bins,
        opus_peaks_path=args.opus_peaks,
    )
    encoded = serialize_compact_json(payload)
    size_bytes = len(encoded)

    if size_bytes >= MAX_OUTPUT_BYTES:
        print(
            f"ERROR: generated audio_peaks.json is {size_bytes} bytes (>= {MAX_OUTPUT_BYTES} bytes limit)",
            file=sys.stderr,
        )
        return 1

    if args.check:
        if not out_path.is_file():
            print(f"ERROR: missing {out_path}", file=sys.stderr)
            return 1
        actual = out_path.read_bytes()
        if actual != encoded:
            print(
                f"ERROR: {out_path} is out of date (expected {size_bytes} bytes, found {len(actual)} bytes)",
                file=sys.stderr,
            )
            return 1
        print(
            f"OK: {out_path.relative_to(root).as_posix()} verified "
            f"({payload['count']} clips, {args.bins} bins, {size_bytes} bytes / {size_bytes / 1024:.2f} KiB)"
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encoded)
    rel_out = out_path.relative_to(root).as_posix() if out_path.is_relative_to(root) else str(out_path)
    print(
        f"Wrote {rel_out}: {payload['count']} clips, {args.bins} bins/file, "
        f"{size_bytes} bytes ({size_bytes / 1024:.2f} KiB < 256 KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
