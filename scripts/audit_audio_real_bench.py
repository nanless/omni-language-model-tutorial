#!/usr/bin/env python3
"""Read-only automated gate for real-world Opus audio benchmark clips (`assets/audio/real_bench/`).

Pure Python stdlib only (no third-party dependencies).

Hard gates enforced:
  1. Physical isolation: `assets/audio/v2/MANIFEST_V2.json` must not reference any
     `.ogg` local clip path or `real_bench/` asset.
  2. Manifest & peaks catalog validity: `MANIFEST_REAL.json` and
     `audio_peaks_opus.json` must exist, parse as JSON objects, and maintain
     consistent counts and `num_bins == 160`.
  3. Empty scaffold support (Wave 0): when `clips` is empty and isolation/schema
     checks pass, prints `[OK] 0 registered real_bench opus clips (Wave 0 scaffold)`
     and exits 0.
  4. Per-clip strict checks (when `clips` is non-empty):
       (1) `.ogg` file exists under repo root, byte length (if declared) matches,
           and SHA-256 matches manifest `sha256` exactly.
       (2) File header carries Ogg/Opus magic bytes (`b"OggS"` at offset 0 and
           `b"OpusHead"` within the first Ogg header window).
       (3) License provenance is non-empty and excludes forbidden markers
           (`SPDX=NONE`, `CC BY-NC-ND`, `LDC`).
       (4) Shared export gain per `group_id`: every clip carries a finite positive
           `export_gain` and within each `group_id` the spread satisfies
           `max(export_gain) - min(export_gain) <= 1e-6`.
       (5) `audio_peaks_opus.json` contains an entry for the clip whose `sha256`
           matches the actual file digest and whose `peaks` array has exact
           length 160 with integer values in `[0..100]`.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = Path("assets/audio/real_bench/MANIFEST_REAL.json")
DEFAULT_PEAKS_PATH = Path("assets/audio/real_bench/audio_peaks_opus.json")
DEFAULT_V2_MANIFEST_PATH = Path("assets/audio/v2/MANIFEST_V2.json")

EXPECTED_PEAK_BINS = 160
MAX_GROUP_GAIN_SPREAD = 1e-6
OPUS_HEADER_SCAN_BYTES = 300
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Forbidden license markers for real_bench redistribution/derivation
FORBIDDEN_LICENSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "SPDX=NONE",
        re.compile(
            r"(?:\bSPDX\s*[=:]\s*NONE\b|^\s*(?:NONE|NOASSERTION)\s*$)",
            re.IGNORECASE,
        ),
    ),
    (
        "CC BY-NC-ND",
        re.compile(
            r"(?:\bCC[\s\-_]*BY[\s\-_]*NC[\s\-_]*ND\b|\bBY[\s\-_]*NC[\s\-_]*ND\b|\bNC[\s\-_]*ND\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "LDC",
        re.compile(
            r"(?:\bLDC(?:\d|\b)|Linguistic\s+Data\s+Consortium)",
            re.IGNORECASE,
        ),
    ),
)

CORE_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "group_id",
    "path",
    "license",
    "sha256",
    "export_gain",
)

COVERAGE_SEARCH_GLOBS: tuple[str, ...] = (
    "chapters/*.md",
    "chapters_en/*.md",
    "exercises/*.md",
    "exercises_en/*.md",
    "codes/chapters/ch00/research/*.md",
    "codes/chapters/ch00/research_en/*.md",
    "docs/*.md",
    "docs/extensions/*.md",
    "ecosystem/*.md",
    "assets/readme/lab/*.html",
    "assets/readme/lab/*.js",
    "assets/readme/lab/*.md",
    "scripts/course_home/*.html",
    "scripts/course_home_en/*.html",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _resolve_repo_path(root: Path, rel_or_abs: Path) -> Path:
    return rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)


def _safe_clip_path(root: Path, rel_path: str) -> Path | None:
    """Resolve a repo-relative POSIX clip path and reject absolute or escaping paths."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    if rel_path.startswith("/") or "\\" in rel_path:
        return None
    parts = Path(rel_path).parts
    if any(p in ("", ".", "..") for p in parts):
        return None
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def check_v2_isolation(v2_manifest_path: Path) -> list[str]:
    """Verify `assets/audio/v2/MANIFEST_V2.json` contains no `.ogg` clips or `real_bench/` entries."""
    errors: list[str] = []
    if not v2_manifest_path.is_file():
        return [f"Missing v2 manifest for isolation check: {v2_manifest_path}"]

    try:
        raw_text = v2_manifest_path.read_text(encoding="utf-8")
        v2_data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Failed to read/parse v2 manifest {v2_manifest_path}: {exc}"]

    if not isinstance(v2_data, dict):
        return [f"v2 manifest root must be a JSON object: {v2_manifest_path}"]

    if "real_bench/" in raw_text.lower():
        errors.append("Physical isolation breach: `real_bench/` reference found in MANIFEST_V2.json")

    clips = v2_data.get("clips", [])
    if not isinstance(clips, list):
        errors.append("v2 manifest `clips` must be a JSON list")
        return errors

    for idx, entry in enumerate(clips):
        if not isinstance(entry, dict):
            errors.append(f"MANIFEST_V2.json clips[{idx}] is not a JSON object")
            continue
        cid = str(entry.get("id", f"<idx:{idx}>"))
        for key in ("path", "file", "audio_path", "opus_path"):
            val = entry.get(key)
            if isinstance(val, str):
                low = val.lower()
                if low.endswith(".ogg") or ".ogg" in low:
                    errors.append(
                        f"Physical isolation breach: MANIFEST_V2.json clip {cid} has `.ogg` in `{key}` ({val!r})"
                    )
                if "real_bench/" in low or "real_bench" in Path(val).parts:
                    errors.append(
                        f"Physical isolation breach: MANIFEST_V2.json clip {cid} references `real_bench/` in `{key}` ({val!r})"
                    )
        for key in ("id", "group_id"):
            val = entry.get(key)
            if isinstance(val, str) and "real_bench" in val.lower():
                errors.append(
                    f"Physical isolation breach: MANIFEST_V2.json clip {cid} references `real_bench` in `{key}` ({val!r})"
                )

    return errors


def validate_license_field(entry: dict[str, Any]) -> str | None:
    """Validate license provenance on a clip entry; return error string or None."""
    candidate_fields = ("license", "spdx", "spdx_id", "license_spdx")
    values: list[tuple[str, str]] = []
    for field in candidate_fields:
        if field in entry and entry[field] is not None:
            val = entry[field]
            if not isinstance(val, str):
                return f"field `{field}` must be a string"
            if val.strip():
                values.append((field, val.strip()))

    if not values:
        return "missing or empty license field"

    for field, text in values:
        for label, pattern in FORBIDDEN_LICENSE_PATTERNS:
            if pattern.search(text):
                return f"forbidden license marker {label!r} in `{field}` ({text!r})"
    return None


def validate_ogg_opus_magic(raw: bytes) -> str | None:
    """Verify Ogg container capture pattern (`OggS`) and Opus ID header (`OpusHead`)."""
    if len(raw) < 36:
        return f"file too small to be a valid Ogg/Opus stream ({len(raw)} bytes)"
    if not raw.startswith(b"OggS"):
        return f"missing OggS magic at offset 0 (found {raw[:4]!r})"
    header_window = raw[:OPUS_HEADER_SCAN_BYTES]
    if b"OpusHead" not in header_window:
        return f"missing OpusHead magic within first {OPUS_HEADER_SCAN_BYTES} bytes"
    return None


def _extract_peaks_map(peaks_doc: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Locate the clip-to-peaks mapping inside `audio_peaks_opus.json`."""
    for key in ("peaks", "files", "clips"):
        if key in peaks_doc:
            val = peaks_doc[key]
            if isinstance(val, dict):
                return val, None
            return None, f"audio_peaks_opus.json `{key}` must be a JSON object"
    return None, "audio_peaks_opus.json must contain a `peaks` (or `files`) JSON object"


def check_real_bench_coverage(
    root: Path,
    clips: list[Any],
    errors: list[str],
) -> tuple[bool, int, int]:
    """Read-only coverage check: every registered .ogg clip must be referenced at least once
    in tutorial prose or offline browser tools (0 orphans).

    Skips gracefully on minimal synthetic audio-only test fixtures lacking prose/lab dirs.
    Returns (coverage_checked, referenced_count, orphan_count).
    """
    source_files: list[Path] = []
    seen: set[Path] = set()
    for pat in COVERAGE_SEARCH_GLOBS:
        for p in sorted(root.glob(pat)):
            rp = p.resolve()
            if p.is_file() and rp not in seen:
                seen.add(rp)
                source_files.append(p)

    is_main_repo = root.resolve() == ROOT.resolve()
    if not source_files and not is_main_repo:
        return False, 0, 0

    corpus_parts: list[str] = []
    for p in source_files:
        try:
            corpus_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    corpus = "\n".join(corpus_parts)

    referenced = 0
    orphans = 0
    for idx, entry in enumerate(clips):
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("id", f"<idx:{idx}>"))
        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            continue
        basename = Path(rel_path).name
        if rel_path in corpus or basename in corpus:
            referenced += 1
        else:
            orphans += 1
            errors.append(
                f"{cid}: orphan real_bench Opus clip ({rel_path}) is not referenced "
                f"in any tutorial prose or browser lab tool (0 orphans required)"
            )
    return True, referenced, orphans


def audit_audio_real_bench(
    manifest_path: Path,
    peaks_path: Path,
    v2_manifest_path: Path,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Execute all real_bench Opus audio gates and return a structured report."""
    errors: list[str] = []

    # Gate 0: Physical isolation against Audio Pack v2 manifest (always enforced)
    errors.extend(check_v2_isolation(v2_manifest_path))

    # Load MANIFEST_REAL.json
    manifest: dict[str, Any] | None = None
    if not manifest_path.is_file():
        errors.append(f"Missing manifest: {manifest_path}")
    else:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                errors.append(f"Manifest root must be a JSON object: {manifest_path}")
            else:
                manifest = loaded
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Failed to read/parse manifest {manifest_path}: {exc}")

    # Load audio_peaks_opus.json
    peaks_doc: dict[str, Any] | None = None
    peaks_map: dict[str, Any] | None = None
    if not peaks_path.is_file():
        errors.append(f"Missing peaks catalog: {peaks_path}")
    else:
        try:
            loaded_peaks = json.loads(peaks_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_peaks, dict):
                errors.append(f"Peaks catalog root must be a JSON object: {peaks_path}")
            else:
                peaks_doc = loaded_peaks
                if "num_bins" in peaks_doc:
                    if not _is_strict_int(peaks_doc["num_bins"]) or peaks_doc["num_bins"] != EXPECTED_PEAK_BINS:
                        errors.append(
                            f"audio_peaks_opus.json `num_bins` must be {EXPECTED_PEAK_BINS} (got {peaks_doc['num_bins']!r})"
                        )
                peaks_map, map_err = _extract_peaks_map(peaks_doc)
                if map_err:
                    errors.append(map_err)
                elif "count" in peaks_doc:
                    if not _is_strict_int(peaks_doc["count"]) or peaks_doc["count"] != len(peaks_map):
                        errors.append(
                            f"audio_peaks_opus.json `count` mismatch (declared={peaks_doc['count']!r}, actual={len(peaks_map)})"
                        )
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Failed to read/parse peaks catalog {peaks_path}: {exc}")

    if manifest is None:
        return {
            "passed": False,
            "scaffold_empty": False,
            "total_clips": 0,
            "groups_checked": 0,
            "error_count": len(errors),
            "errors": errors,
        }

    clips = manifest.get("clips")
    if not isinstance(clips, list):
        errors.append("MANIFEST_REAL.json `clips` must be a JSON list")
        return {
            "passed": False,
            "scaffold_empty": False,
            "total_clips": 0,
            "groups_checked": 0,
            "error_count": len(errors),
            "errors": errors,
        }

    if "count" in manifest:
        if not _is_strict_int(manifest["count"]) or manifest["count"] != len(clips):
            errors.append(
                f"MANIFEST_REAL.json `count` mismatch (declared={manifest['count']!r}, actual={len(clips)})"
            )

    # Wave 0 empty scaffold path
    if len(clips) == 0:
        if peaks_map is not None and len(peaks_map) != 0:
            errors.append(
                f"audio_peaks_opus.json has {len(peaks_map)} entries while MANIFEST_REAL.json has 0 clips"
            )
        return {
            "passed": len(errors) == 0,
            "scaffold_empty": True,
            "total_clips": 0,
            "groups_checked": 0,
            "error_count": len(errors),
            "errors": errors,
        }

    # Non-empty clips: enforce all 5 strict gates
    declared_required = manifest.get("required_clip_fields", [])
    required_fields: list[str] = list(CORE_REQUIRED_FIELDS)
    if isinstance(declared_required, list):
        for field in declared_required:
            if isinstance(field, str) and field not in required_fields:
                required_fields.append(field)

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    group_gains: dict[str, list[tuple[str, float]]] = {}

    for idx, entry in enumerate(clips):
        if not isinstance(entry, dict):
            errors.append(f"clips[{idx}]: entry must be a JSON object")
            continue

        cid = str(entry.get("id", f"<idx:{idx}>"))
        missing = [f for f in required_fields if f not in entry]
        if missing:
            errors.append(f"{cid}: missing required fields {missing}")

        if not isinstance(entry.get("id"), str) or not entry["id"].strip():
            errors.append(f"clips[{idx}]: `id` must be a non-empty string")
        elif entry["id"] in seen_ids:
            errors.append(f"{cid}: duplicate clip `id`")
        else:
            seen_ids.add(entry["id"])

        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            errors.append(f"{cid}: `path` must be a non-empty string")
            clip_file = None
        else:
            if rel_path in seen_paths:
                errors.append(f"{cid}: duplicate clip `path` ({rel_path})")
            else:
                seen_paths.add(rel_path)
            if not rel_path.lower().endswith(".ogg"):
                errors.append(f"{cid}: clip `path` must end with `.ogg` (got {rel_path!r})")
            clip_file = _safe_clip_path(root, rel_path)
            if clip_file is None:
                errors.append(f"{cid}: invalid or escaping clip `path` ({rel_path!r})")

        # Gate (3): License provenance check
        lic_err = validate_license_field(entry)
        if lic_err:
            errors.append(f"{cid}: license check failed: {lic_err}")

        # Gate (4): Collect group_id and export_gain
        gid = entry.get("group_id")
        gain = entry.get("export_gain")
        if not isinstance(gid, str) or not gid.strip():
            errors.append(f"{cid}: `group_id` must be a non-empty string")
        if not _is_finite_number(gain) or float(gain) <= 0.0:
            errors.append(f"{cid}: `export_gain` must be a finite positive number (got {gain!r})")
        elif isinstance(gid, str) and gid.strip():
            group_gains.setdefault(gid, []).append((cid, float(gain)))

        # Validate manifest sha256 syntax
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not SHA256_HEX_RE.match(expected_sha.lower()):
            errors.append(f"{cid}: `sha256` must be a 64-char hex string (got {expected_sha!r})")
            expected_sha_norm = None
        else:
            expected_sha_norm = expected_sha.lower()

        # Gate (1) & (2): File existence, byte size, SHA-256, Ogg/Opus magic
        actual_sha: str | None = None
        if clip_file is not None:
            if not clip_file.is_file():
                errors.append(f"{cid}: missing Opus file {rel_path}")
            else:
                raw = clip_file.read_bytes()
                actual_sha = sha256(raw).hexdigest()
                if expected_sha_norm is not None and actual_sha != expected_sha_norm:
                    errors.append(
                        f"{cid}: SHA-256 mismatch (manifest={expected_sha_norm[:12]}, actual={actual_sha[:12]})"
                    )
                if "bytes" in entry:
                    if not _is_strict_int(entry["bytes"]) or entry["bytes"] != len(raw):
                        errors.append(
                            f"{cid}: byte length mismatch (manifest={entry['bytes']!r}, actual={len(raw)})"
                        )
                magic_err = validate_ogg_opus_magic(raw)
                if magic_err:
                    errors.append(f"{cid}: Ogg/Opus magic check failed: {magic_err}")

        # Gate (5): Waveform peaks catalog verification (sha256 + 160 bins in [0..100])
        if peaks_map is not None:
            peak_entry: Any = None
            if isinstance(rel_path, str) and rel_path in peaks_map:
                peak_entry = peaks_map[rel_path]
            elif isinstance(entry.get("id"), str) and entry["id"] in peaks_map:
                peak_entry = peaks_map[entry["id"]]

            if peak_entry is None:
                errors.append(f"{cid}: missing entry in audio_peaks_opus.json (key={rel_path!r} or {cid!r})")
            elif not isinstance(peak_entry, dict):
                errors.append(f"{cid}: audio_peaks_opus.json entry must be a JSON object")
            else:
                peak_sha = peak_entry.get("sha256")
                if not isinstance(peak_sha, str) or not SHA256_HEX_RE.match(peak_sha.lower()):
                    errors.append(f"{cid}: audio_peaks_opus.json missing valid `sha256`")
                else:
                    ref_sha = actual_sha or expected_sha_norm
                    if ref_sha is not None and peak_sha.lower() != ref_sha:
                        errors.append(
                            f"{cid}: audio_peaks_opus.json sha256 mismatch (peaks={peak_sha[:12]}, file={ref_sha[:12]})"
                        )

                bins = peak_entry.get("peaks")
                if not isinstance(bins, list) or len(bins) != EXPECTED_PEAK_BINS:
                    got_len = len(bins) if isinstance(bins, list) else type(bins).__name__
                    errors.append(
                        f"{cid}: audio_peaks_opus.json `peaks` must be a {EXPECTED_PEAK_BINS}-element list (got {got_len})"
                    )
                else:
                    bad_bins = [
                        (b_idx, val)
                        for b_idx, val in enumerate(bins)
                        if not _is_strict_int(val) or not (0 <= val <= 100)
                    ]
                    if bad_bins:
                        sample = bad_bins[:3]
                        errors.append(
                            f"{cid}: audio_peaks_opus.json `peaks` contains values outside integer [0..100] (e.g. {sample})"
                        )

    # Gate (4) Group-level shared export_gain invariant
    for gid, members in sorted(group_gains.items()):
        gains = [g for _, g in members]
        spread = max(gains) - min(gains)
        if spread > MAX_GROUP_GAIN_SPREAD:
            detail = ", ".join(f"{cid}={g}" for cid, g in members)
            errors.append(
                f"group {gid}: shared export_gain violation (max-min={spread:.3e} > {MAX_GROUP_GAIN_SPREAD:.0e}; "
                f"per-file peak normalization / loudnorm is forbidden; values: {detail})"
            )

    # Gate (6) Prose & browser-tool reference coverage (120/120, 0 orphans)
    coverage_checked, referenced_clips, orphan_clips = check_real_bench_coverage(
        root, clips, errors
    )

    return {
        "passed": len(errors) == 0,
        "scaffold_empty": False,
        "total_clips": len(clips),
        "groups_checked": len(group_gains),
        "coverage_checked": coverage_checked,
        "referenced_clips": referenced_clips,
        "orphan_clips": orphan_clips,
        "error_count": len(errors),
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit real-world Opus benchmark audio clips under assets/audio/real_bench/."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help=f"Repository root directory (default: {ROOT})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to MANIFEST_REAL.json (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--peaks",
        type=Path,
        default=DEFAULT_PEAKS_PATH,
        help=f"Path to audio_peaks_opus.json (default: {DEFAULT_PEAKS_PATH})",
    )
    parser.add_argument(
        "--v2-manifest",
        type=Path,
        default=DEFAULT_V2_MANIFEST_PATH,
        help=f"Path to Audio Pack v2 MANIFEST_V2.json for isolation check (default: {DEFAULT_V2_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = args.root.resolve()
    manifest_path = _resolve_repo_path(root, args.manifest)
    peaks_path = _resolve_repo_path(root, args.peaks)
    v2_manifest_path = _resolve_repo_path(root, args.v2_manifest)

    report = audit_audio_real_bench(
        manifest_path=manifest_path,
        peaks_path=peaks_path,
        v2_manifest_path=v2_manifest_path,
        root=root,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif report["passed"] and report["scaffold_empty"]:
        print("[OK] 0 registered real_bench opus clips (Wave 0 scaffold)")
    elif report["passed"]:
        cov_str = (
            f", coverage={report['referenced_clips']}/{report['total_clips']}"
            if report.get("coverage_checked")
            else ""
        )
        print(
            f"[OK] {report['total_clips']} real_bench opus clips verified across "
            f"{report['groups_checked']} shared-gain group(s){cov_str}, 0 errors."
        )
    else:
        print(
            f"[FAIL] real_bench opus audio audit failed ({report['error_count']} error(s)):",
            file=sys.stderr,
        )
        for err in report["errors"]:
            print(f"  [ERROR] {err}", file=sys.stderr)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
