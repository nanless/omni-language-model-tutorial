"""Read-only, generator-independent inventory and PCM16 probes for the listening sets."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def measure_pcm(raw: bytes) -> dict:
    """Decode actual frame data, keeping stereo channels separate."""
    with wave.open(BytesIO(raw), "rb") as reader:
        rate = reader.getframerate()
        frames = reader.getnframes()
        channels = reader.getnchannels()
        if reader.getsampwidth() != 2 or reader.getcomptype() != "NONE" or not frames or rate <= 0:
            raise ValueError("Expected nonempty uncompressed PCM16")
        pcm = reader.readframes(frames)
    if len(pcm) != 2 * channels * frames:
        raise ValueError("Truncated PCM")
    samples = np.frombuffer(pcm, dtype="<i2").reshape(frames, channels).astype(np.int32)
    probes = []
    for x in samples.T:
        delta = np.abs(np.diff(x))
        probes.append({
            "rail_samples": int(np.count_nonzero((x == -32768) | (x == 32767))),
            "peak_linear": float(np.max(np.abs(x)) / 32768),
            "rms_linear": float(np.sqrt(np.mean(x.astype(float)**2)) / 32768),
            "max_step_linear": float(delta.max(initial=0) / 32768),
            "max_step_frame": int(np.argmax(delta)) + 1 if delta.size else None,
        })
    return {"rate": rate, "frames": frames, "channels": channels, "duration_s": frames / rate,
            "pcm_sha256": sha256(pcm).hexdigest(), "channel_probes": probes}


def verify(raw: bytes, entry: dict, manifest: dict, real: bool) -> dict:
    digest = sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("WAV SHA-256 mismatch")
    if entry.get("bytes", entry.get("byte_size", len(raw))) != len(raw):
        raise ValueError("WAV size mismatch")
    measured = measure_pcm(raw)
    rate = entry.get("sample_rate_hz", entry.get("sample_rate", manifest.get("sample_rate")))
    channels = entry.get("channels", manifest.get("channels", 1))
    if (rate != measured["rate"] or channels != measured["channels"]
            or entry.get("sample_width_bytes", 2) != 2):
        raise ValueError("PCM format mismatch")
    duration = entry["duration_seconds" if real else "duration_s"]
    if abs(duration * rate - measured["frames"]) > .5 or not math.isfinite(duration):
        raise ValueError("Duration mismatch")
    result = {"sha256": digest, **measured}
    if real:
        fields = ("source_item", "source_file", "source_url", "license", "attribution")
        if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in fields):
            raise ValueError("Missing source or attribution")
        if not entry["source_url"].endswith("/" + entry["source_item"] + "/" + entry["source_file"]):
            raise ValueError("Source URL mismatch")
        start = entry["offset_seconds"]
        if not math.isfinite(start) or start < 0:
            raise ValueError("Invalid source offset")
        result.update({k: entry[k] for k in fields})
        result.update(kind="recorded", start_s=start, end_s=start + duration,
                      description=f"LibriVox, {entry['source_file']}, {start}–{start + duration:g} s")
    else:
        if entry.get("n_frames", entry.get("n_samples")) != measured["frames"]:
            raise ValueError("Frame count mismatch")
        group = entry.get("group", "all")
        if "groups" in manifest:
            gain = manifest["groups"][group]["export_gain"]
        elif "shared_group_gains" in manifest:
            gain = manifest["shared_group_gains"][group]
        else:
            gain = manifest["shared_export_gain"]
        if not math.isfinite(gain) or gain <= 0 or entry.get("export_gain", gain) != gain:
            raise ValueError("Inconsistent shared gain")
        result.update(kind="synthetic", group=manifest["chapter"] + "/" + group,
                      export_gain=gain, description=entry["description"])
    return result


def audit(root: Path = ROOT) -> dict:
    synthetic = sorted((root / "codes/chapters").glob("ch*/audio/MANIFEST.json"))
    recorded = root / "assets/audio/real_voice/MANIFEST.json"
    paths = set()
    rows = []
    for path in [*synthetic, recorded]:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        real = path == recorded
        entries = manifest["clips" if real else "files"]
        if real and len(entries) != manifest["count"]:
            raise ValueError("Recording count differs from manifest")
        for entry in entries:
            name = entry.get("filename", entry.get("file"))
            if Path(name).name != name or not name.endswith(".wav"):
                raise ValueError(f"Invalid WAV name: {name}")
            wav = path.with_name(name)
            if wav in paths or wav.is_symlink():
                raise ValueError(f"Duplicate or symlink: {wav}")
            paths.add(wav)
            try:
                row = verify(wav.read_bytes(), entry, manifest, real)
            except (ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
                raise ValueError(f"{wav}: {exc}") from exc
            rows.append({"path": wav.relative_to(root).as_posix(), **row})
    actual = set((root / "codes/chapters").glob("*/audio/*.wav")) | set(recorded.parent.glob("*.wav"))
    if paths != actual:
        raise ValueError(f"WAV membership differs: {sorted(paths ^ actual)}")
    human = sum(r["kind"] == "recorded" for r in rows)
    counts = {"synthetic_manifests": len(synthetic), "synthetic": len(rows) - human, "recorded": human}
    if (len(synthetic), len(rows) - human, human) != (18, 112, 9):
        raise ValueError(f"Unexpected edition inventory: {counts}")
    return {"counts": counts, "listening_panel": "unverified", "files": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include per-clip provenance and channel probes")
    args = parser.parse_args()
    report = audit()
    if not args.json:
        report.pop("files")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
