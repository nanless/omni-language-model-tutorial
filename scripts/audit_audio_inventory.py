"""Read-only, generator-independent inventory and PCM16 probes for the listening sets."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.audio_inputs import discover_real_audio_inputs
from codes.chapters.ch00.io_contracts import strict_json_loads

# Only these three *source* files are used by the nine recorded excerpts.
# Downloaded from https://archive.org/details/sestinas_1808_librivox and
# compared with the Archive metadata on 2026-12-13. No network access in CI.
SOURCE_SHA256 = {
    "sestinas_001_various_64kb.mp3": "eb5b2fbcbf35f7790f9977f51565d3a016f237073af0f152967f06c8bae2e59c",
    "sestinas_002_various_64kb.mp3": "78b087ff0d199f34fd2f9ba8752729b3fcddb8cd402c3e836dbed9f8e1071ad5",
    "sestinas_003_various_64kb.mp3": "b7c2b337c4e977adb6849d22c713f342086448bd3b340345f4400c017e99e062",
}
DOWNLOADED_SOURCE_MANIFESTS = ("speech_sources.json", "scene_sources.json")
PURE_PHYSICS_GROUPS = frozenset({"ch00/aliasing_nyquist", "ch19/clinical_respiratory"})


def source_match(source_dir: Path, row: dict, clip: bytes) -> dict:
    """Compare the declared excerpt at zero lag. No peak matching or time search."""
    name = row["source_file"]
    path = source_dir / name
    if sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256[name]:
        raise ValueError(f"Unexpected original MP3: {name}")
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(row["start_s"]), "-i", str(path.resolve()),
        "-t", str(row["duration_s"]), "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
    ], timeout=30)
    x = np.frombuffer(pcm, dtype="<i2").astype(float)
    with wave.open(BytesIO(clip), "rb") as reader:
        y = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(float)
    if x.shape != y.shape or not x.std() or not y.std():
        raise ValueError("Original and excerpt need equal lengths and nonconstant PCM")
    # Exclude 15 ms (240-sample @ 16 kHz) boundary fade-in/out windows when comparing against untapered source decode
    edge = min(240, len(x) // 10)
    x_cmp = x[edge:-edge] if edge > 0 else x
    y_cmp = y[edge:-edge] if edge > 0 else y
    correlation = float(np.corrcoef(x_cmp, y_cmp)[0, 1])
    if not correlation >= 0.999:
        raise ValueError(f"Check source position or decoder: {name}, r={correlation}")
    return {"original_sha256": SOURCE_SHA256[name], "zero_lag_r": correlation,
            "fitted_gain": float((x_cmp @ y_cmp) / (x_cmp @ x_cmp))}


def tone_probe(x: np.ndarray) -> list[list[float]]:
    """Local autocorrelation estimates only for the known 16 kHz four-/ma/ fixture."""
    tracks = []
    for start in (0.08, 0.72, 1.36, 2.00):
        track = []
        for offset in (0.09, 0.15, 0.22, 0.27, 0.33, 0.41):
            mid = round(16000 * (start + offset))
            frame = x[mid - 320:mid + 320].astype(float)
            if len(frame) != 640:
                raise ValueError("Short tone window")
            frame -= frame.mean()
            cov = np.correlate(frame, frame, mode="full")[639:]
            peaks = [k for k in range(40, 180) if cov[k-1] < cov[k] >= cov[k+1]]
            best = max((cov[k] for k in peaks), default=0)
            if best <= 0 or best < 0.5 * cov[0]:
                raise ValueError("Insufficient periodicity in the synthetic tone window")
            lag = next(k for k in peaks if cov[k] >= 0.9 * best)
            track.append(16000 / lag)
        tracks.append(track)
    return tracks


def artifact_probes(x: np.ndarray, rate: int) -> dict:
    """Describe high-frequency energy and pauses without assigning perceptual scores."""
    # A real-valued input has equal positive and negative frequency energy
    # except for DC and (for even lengths) Nyquist.
    power = np.abs(np.fft.rfft(x)) ** 2
    stop = -1 if len(x) % 2 == 0 else None
    power[1:stop] *= 2
    bins = np.fft.rfftfreq(len(x), d=1/rate)
    high = float(power[bins > 4000].sum() / power.sum()) if rate > 8000 and power.sum() else None
    hop = max(1, round(rate * 0.02))
    blocks = x[:len(x) // hop * hop].astype(float).reshape(-1, hop)
    quiet = np.mean(blocks**2, axis=1) <= 32768**2 * 1e-5
    return {"above_4khz_fraction": high, "quiet_20ms_blocks": int(quiet.sum()),
            "full_20ms_blocks": len(blocks)}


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
            **artifact_probes(x, rate),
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
    if (type(rate) is not int or type(channels) is not int
            or rate != measured["rate"] or channels != measured["channels"]
            or any(entry[k] != rate for k in ("sample_rate", "sample_rate_hz") if k in entry)
            or manifest.get("sample_rate", rate) != rate or manifest.get("channels", channels) != channels
            or entry.get("sample_width_bytes", 2) != 2):
        raise ValueError("PCM format mismatch")
    duration = entry["duration_seconds" if real else "duration_s"]
    if (type(duration) not in (int, float) or not math.isfinite(duration)
            or abs(duration * rate - measured["frames"]) > 0.5):
        raise ValueError("Duration mismatch")
    result = {"sha256": digest, **measured}
    if real:
        fields = ("source_item", "source_file", "source_url", "license", "attribution")
        if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in fields):
            raise ValueError("Missing source or attribution")
        name = re.fullmatch(r"rv_(00[123])_(20|50|80)\.wav", entry["file"])
        start = entry["offset_seconds"]
        if not name or type(start) is not int or start != int(name[2]) or duration != 2.4:
            raise ValueError("Invalid source offset, duration or excerpt ID")
        source = f"sestinas_{name[1]}_various_64kb.mp3"
        if (entry["source_item"] != "sestinas_1808_librivox" or entry["source_file"] != source
                or entry["source_url"] != "https://archive.org/download/sestinas_1808_librivox/" + source
                or entry["license"] != "Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)"
                or channels != 1 or rate != 16000):
            raise ValueError("Source URL, license tag or format mismatch")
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
        declared = entry.get("export_gain", gain if "shared_export_gain" in manifest else None)
        if (type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0
                or type(declared) not in (int, float) or declared != gain):
            raise ValueError("Inconsistent shared gain")
        prefixes = {"ch11": ("ch0_user_", "ch1_sys_"), "ch15": ("ch0_left_", "ch1_right_")}
        labels = prefixes.get(manifest["chapter"], ("",))
        if channels != len(labels) or (channels == 2 and entry.get("channel_layout") != manifest["channel_layout"]):
            raise ValueError("Channel layout mismatch")
        for label, probe in zip(labels, measured["channel_probes"]):
            for key in ("rms", "peak"):
                level = entry[label + key + "_dbfs"]
                measured_db = 20 * math.log10(max(probe[key + "_linear"], 1e-12))
                # Ch00 rounds to 0.01 dB. Allow for rounding and PCM16 conversion.
                tolerance = 0.006 if manifest["chapter"] == "ch00" else 0.002
                if type(level) not in (int, float) or not math.isclose(level, measured_db, abs_tol=tolerance):
                    raise ValueError(f"Incorrect {label}{key} dBFS")
        if group == "tonal_f0_collapse":
            with wave.open(BytesIO(raw), "rb") as reader:
                result["tone_f0_hz"] = tone_probe(np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2"))
        result.update(kind="synthetic", group=manifest["chapter"] + "/" + group,
                      export_gain=gain, description=entry["description"])
    return result


def verify_downloaded_master(raw: bytes, entry: dict, manifest_name: str) -> dict:
    """Verify one downloaded real-source master WAV under assets/audio/real_voice/downloaded/."""
    digest = sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("Downloaded master WAV SHA-256 mismatch")
    if entry.get("bytes", len(raw)) != len(raw):
        raise ValueError("Downloaded master WAV size mismatch")
    measured = measure_pcm(raw)
    rate = entry.get("sample_rate")
    channels = entry.get("channels")
    bit_depth = entry.get("bit_depth", 16)
    if (
        type(rate) is not int
        or type(channels) is not int
        or rate != measured["rate"]
        or channels != measured["channels"]
        or rate != 16000
        or channels != 1
        or bit_depth != 16
    ):
        raise ValueError("Downloaded master PCM format mismatch")
    duration = entry["duration_seconds"]
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or abs(duration * rate - measured["frames"]) > 0.5
    ):
        raise ValueError("Downloaded master duration mismatch")
    fields = ("source_url", "license", "attribution", "original_title")
    if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in fields):
        raise ValueError("Missing source_url, license, attribution or original_title")
    return {
        "sha256": digest,
        **measured,
        **{k: entry[k] for k in fields},
        "kind": "downloaded_master",
        "manifest": manifest_name,
    }


def audit(root: Path = ROOT, *, source_dir: Path | None = None) -> dict:
    synthetic = sorted((root / "codes/chapters").glob("ch*/audio/MANIFEST.json"))
    recorded = root / "assets/audio/real_voice/MANIFEST.json"
    paths = set()
    rows = []
    real_audio_dependency_refs = 0
    for path in [*synthetic, recorded]:
        manifest = strict_json_loads(path.read_bytes())
        real = path == recorded
        if not real and manifest["chapter"] != path.parent.parent.name:
            raise ValueError(f"Chapter mismatch: {path}")
        if not real:
            chapter = manifest["chapter"]
            gen_script = root / "codes" / "chapters" / chapter / "examples" / f"generate_{chapter}_audio.py"
            if not gen_script.is_file():
                raise ValueError(f"Missing generator script for {chapter}: {gen_script}")
            gen_inputs = manifest.get("generator_inputs")
            if not isinstance(gen_inputs, dict) or not gen_inputs:
                raise ValueError(f"Missing or empty generator_inputs: {path}")
            for rel_input, expected_digest in gen_inputs.items():
                if not isinstance(rel_input, str) or not isinstance(expected_digest, str):
                    raise ValueError(f"Malformed generator_inputs entry in {path}: {rel_input!r}")
                input_path = (root / rel_input).resolve()
                if not input_path.is_relative_to(root.resolve()) or not input_path.is_file():
                    raise ValueError(f"Missing generator input {rel_input} referenced by {path}")
                actual_digest = sha256(input_path.read_bytes()).hexdigest()
                if actual_digest != expected_digest:
                    raise ValueError(
                        f"Stale generator_inputs SHA-256 for {rel_input} in {path}: "
                        f"expected {expected_digest[:12]}, got {actual_digest[:12]}"
                    )
            expected_real_wavs = {
                p.relative_to(root.resolve()).as_posix()
                for p in discover_real_audio_inputs(gen_script)
            }
            missing_real_wavs = sorted(expected_real_wavs - set(gen_inputs.keys()))
            if missing_real_wavs:
                raise ValueError(
                    f"Missing real-voice master WAV dependencies in {path}: {missing_real_wavs}"
                )
            real_audio_dependency_refs += len(expected_real_wavs)
        entries = manifest["clips" if real else "files"]
        if not real and any(k in manifest for k in ("groups", "shared_group_gains")):
            groups = manifest.get("groups", manifest.get("shared_group_gains"))
            if set(groups) != {e.get("group") for e in entries}:
                raise ValueError(f"Missing or unused gain group: {path}")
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
                raw = wav.read_bytes()
                row = verify(raw, entry, manifest, real)
                if real and source_dir is not None:
                    row["source_check"] = source_match(source_dir, row, raw)
            except (ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
                raise ValueError(f"{wav}: {exc}") from exc
            rows.append({"path": wav.relative_to(root).as_posix(), **row})
    actual = set((root / "codes/chapters").glob("*/audio/*.wav")) | set(recorded.parent.glob("*.wav"))
    if paths != actual:
        raise ValueError(f"WAV membership differs: {sorted(paths ^ actual)}")

    downloaded_dir = recorded.parent / "downloaded"
    downloaded_paths: set[Path] = set()
    downloaded_rows: list[dict] = []
    for manifest_name in DOWNLOADED_SOURCE_MANIFESTS:
        mpath = downloaded_dir / manifest_name
        if not mpath.is_file():
            raise ValueError(f"Missing downloaded master manifest: {mpath}")
        dmanifest = strict_json_loads(mpath.read_bytes())
        dclips = dmanifest["clips"]
        if len(dclips) != dmanifest["count"]:
            raise ValueError(f"Downloaded clip count differs from manifest: {mpath}")
        for entry in dclips:
            name = entry.get("file")
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".wav"):
                raise ValueError(f"Invalid downloaded WAV name: {name!r}")
            wav = downloaded_dir / name
            if wav in downloaded_paths or wav.is_symlink():
                raise ValueError(f"Duplicate or symlink downloaded WAV: {wav}")
            downloaded_paths.add(wav)
            try:
                raw = wav.read_bytes()
                drow = verify_downloaded_master(raw, entry, manifest_name)
            except (ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
                raise ValueError(f"{wav}: {exc}") from exc
            downloaded_rows.append({"path": wav.relative_to(root).as_posix(), **drow})
    actual_downloaded = set(downloaded_dir.glob("*.wav"))
    if downloaded_paths != actual_downloaded:
        raise ValueError(f"Downloaded WAV membership differs: {sorted(downloaded_paths ^ actual_downloaded)}")

    v2_manifest_path = root / "assets/audio/v2/MANIFEST_V2.json"
    v2_new_paths: set[Path] = set()
    if v2_manifest_path.is_file():
        v2_manifest = strict_json_loads(v2_manifest_path.read_bytes())
        for entry in v2_manifest.get("clips", []):
            rel_v2 = entry.get("path")
            if isinstance(rel_v2, str) and rel_v2.startswith("assets/audio/v2/") and rel_v2.endswith(".wav"):
                wav_v2 = root / rel_v2
                if not wav_v2.is_file() or wav_v2.is_symlink():
                    raise ValueError(f"Missing or symlink Audio Pack v2 WAV: {wav_v2}")
                expected_sha = entry.get("sha256")
                if expected_sha and sha256(wav_v2.read_bytes()).hexdigest() != expected_sha:
                    raise ValueError(f"Audio Pack v2 SHA-256 mismatch: {rel_v2}")
                v2_new_paths.add(wav_v2)
        actual_v2 = set((root / "assets/audio/v2").glob("*/*.wav"))
        if v2_new_paths != actual_v2:
            raise ValueError(f"Audio Pack v2 WAV membership differs: {sorted(v2_new_paths ^ actual_v2)}")
    audio_pack_v2_new = len(v2_new_paths)

    human = sum(r["kind"] == "recorded" for r in rows)
    chapter_comparison = len(rows) - human
    pure_physics = sum(
        r["kind"] == "synthetic" and r.get("group") in PURE_PHYSICS_GROUPS for r in rows
    )
    real_derived = chapter_comparison - pure_physics
    downloaded_count = len(downloaded_rows)
    real_voice_masters = human + downloaded_count
    bundled_total = chapter_comparison + real_voice_masters + audio_pack_v2_new
    counts = {
        "synthetic_manifests": len(synthetic),
        "synthetic": chapter_comparison,
        "recorded": human,
        "downloaded_real_voice": downloaded_count,
        "real_voice_masters": real_voice_masters,
        "audio_pack_v2_new": audio_pack_v2_new,
        "chapter_comparison": chapter_comparison,
        "chapter_comparison_real_derived": real_derived,
        "chapter_comparison_pure_physics": pure_physics,
        "bundled_total": bundled_total,
    }
    from scripts.manifest_utils import quality_floors

    expected_bundled_floor = quality_floors().get("min_bundled_audio_wavs", 139)
    if (len(synthetic), chapter_comparison, real_derived, pure_physics, human, downloaded_count, bundled_total) != (
        18, 112, 108, 4, 9, 18, expected_bundled_floor
    ):
        raise ValueError(f"Unexpected edition inventory: {counts} (expected bundled floor={expected_bundled_floor})")
    report = {
        "counts": counts,
        "inventory_breakdown": {
            "bundled_total": bundled_total,
            "audio_pack_v2_new": audio_pack_v2_new,
            "chapter_comparison": {
                "total": chapter_comparison,
                "real_derived": real_derived,
                "pure_physics": pure_physics,
            },
            "real_voice_masters": {
                "total": real_voice_masters,
                "librivox": human,
                "downloaded": downloaded_count,
            },
        },
        "listening_panel": "unverified",
        "files": rows,
        "downloaded_real_voice_files": downloaded_rows,
        "gain_groups": len({r["group"] for r in rows if "group" in r}),
        "matched_recordings": sum("source_check" in r for r in rows),
        "real_audio_dependency_refs": real_audio_dependency_refs,
    }
    if report["gain_groups"] != 36:
        raise ValueError("Unexpected synthetic gain group count")
    if source_dir is not None:
        report["decoder"] = subprocess.check_output(["ffmpeg", "-version"], text=True, timeout=10).splitlines()[0]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include per-clip provenance and channel probes")
    parser.add_argument("--source-dir", type=Path, help="Also compare the three archived MP3 files with FFmpeg")
    args = parser.parse_args()
    report = audit(source_dir=args.source_dir)
    if not args.json:
        report.pop("files")
        report.pop("downloaded_real_voice_files")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
