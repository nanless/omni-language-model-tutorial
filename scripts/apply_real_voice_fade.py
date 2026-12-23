#!/usr/bin/env python3
"""Deterministic 15 ms (240-sample @ 16 kHz) half-cosine tail fade-out for real_voice clips.

Preserves RIFF `fmt ` and `LIST/INFO` attribution chunks byte-for-byte while
eliminating hard-cut tail discontinuities (`pcm[-1] == 0`) and synchronizing
`assets/audio/real_voice/MANIFEST.json` SHA-256 digests.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FADE_MS = 15.0


def _locate_data_chunk(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE file")
    pos = 12
    rate = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body_start = pos + 8
        body_end = body_start + csz
        if body_end > len(raw):
            raise ValueError(f"Truncated RIFF chunk {cid!r}")
        if cid == b"fmt ":
            fmt_tag, channels, sample_rate, _byte_rate, _align, bits = struct.unpack(
                "<HHIIHH", raw[body_start : body_start + 16]
            )
            if fmt_tag != 1 or channels != 1 or bits != 16:
                raise ValueError("Expected mono 16-bit PCM WAVE")
            rate = int(sample_rate)
        elif cid == b"data":
            if rate is None:
                raise ValueError("Encountered data chunk before fmt chunk")
            return rate, body_start, csz
        pos = body_end + (csz % 2)
    raise ValueError("Missing data chunk in WAVE file")


def apply_fade_to_wav_bytes(raw: bytes, *, fade_ms: float = FADE_MS) -> tuple[bytes, dict[str, int | float]]:
    rate, data_offset, data_size = _locate_data_chunk(raw)
    pcm = np.frombuffer(raw[data_offset : data_offset + data_size], dtype="<i2").astype(np.float64).copy()
    n_fade = max(1, int(round(rate * (fade_ms / 1000.0))))
    if len(pcm) <= 2 * n_fade:
        raise ValueError(f"Clip too short ({len(pcm)} samples) for {n_fade}-sample fade")

    # Apply 15 ms half-cosine fade-in ONLY if head sample is non-zero; always apply 15 ms tail fade-out to zero.
    if abs(pcm[0]) > 0:
        win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fade, dtype=np.float64) / n_fade))
        pcm[:n_fade] = np.round(pcm[:n_fade] * win_in)
    win_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, n_fade + 1, dtype=np.float64) / n_fade))
    orig_last = int(pcm[-1])
    pcm[-n_fade:] = np.round(pcm[-n_fade:] * win_out)
    pcm_i16 = np.clip(pcm, -32768, 32767).astype("<i2")
    assert int(pcm_i16[0]) == 0 and int(pcm_i16[-1]) == 0

    new_raw = raw[:data_offset] + pcm_i16.tobytes() + raw[data_offset + data_size :]
    assert len(new_raw) == len(raw)
    return new_raw, {"rate": rate, "n_fade": n_fade, "orig_last": orig_last, "new_last": int(pcm_i16[-1])}


def process_real_voice(root: Path = ROOT, *, write: bool = False) -> int:
    rv_dir = root / "assets/audio/real_voice"
    manifest_path = rv_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    bad_endpoints: list[str] = []
    updated = 0
    for entry in manifest["clips"]:
        wav_path = rv_dir / entry["file"]
        raw = wav_path.read_bytes()
        rate, data_offset, data_size = _locate_data_chunk(raw)
        pcm = np.frombuffer(raw[data_offset : data_offset + data_size], dtype="<i2")
        if not write:
            if abs(int(pcm[0])) > 0 or abs(int(pcm[-1])) > 0:
                bad_endpoints.append(f"{entry['file']}: head={int(pcm[0])}, tail={int(pcm[-1])}")
            if sha256(raw).hexdigest() != entry["sha256"]:
                bad_endpoints.append(f"{entry['file']}: sha256 mismatch with MANIFEST.json")
            continue

        new_raw, info = apply_fade_to_wav_bytes(raw)
        new_sha = sha256(new_raw).hexdigest()
        if new_raw != raw or entry["sha256"] != new_sha or entry["bytes"] != len(new_raw):
            wav_path.write_bytes(new_raw)
            entry["sha256"] = new_sha
            entry["bytes"] = len(new_raw)
            updated += 1
            print(f"[FADED] {entry['file']}: {info['n_fade']} samples ({FADE_MS:.0f} ms @ {rate} Hz), tail {info['orig_last']} -> 0")

    if not write:
        if bad_endpoints:
            for msg in bad_endpoints:
                print(f"[FAIL] {msg}", file=sys.stderr)
            return 1
        print(f"[OK] All {len(manifest['clips'])} real_voice clips have clean zeroed endpoints and matching SHA-256.")
        return 0

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Updated {updated}/{len(manifest['clips'])} real_voice WAVs and synced MANIFEST.json.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify zeroed endpoints and MANIFEST digests")
    mode.add_argument("--write", action="store_true", help="Apply 15 ms half-cosine tail fade-out and sync MANIFEST")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    return process_real_voice(args.root.resolve(), write=args.write)


if __name__ == "__main__":
    raise SystemExit(main())
