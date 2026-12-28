"""Create and verify an immutable inventory of one staged course bundle.

Keep the record outside the bundle. A successful comparison establishes byte
identity with a known candidate, not the quality or origin of that candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    VALID_PDF_DELIVERY_MODES,
    active_volume_keys,
    pdf_delivery_mode,
)

PDF_MANIFEST_REL = "dist/PDF_MANIFEST.json"
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def inventory(directory: Path) -> dict[str, str]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected an existing, real bundle directory")
    result = {}
    for path in sorted(directory.rglob("*"), key=lambda item: item.relative_to(directory).parts):
        if path.is_symlink():
            raise ValueError(f"Untracked link in release: {path}")
        if not path.is_file():
            continue
        with path.open("rb") as src:
            result[path.relative_to(directory).as_posix()] = hashlib.file_digest(src, "sha256").hexdigest()
    if not result:
        raise ValueError("Empty bundle")
    return result


def _validate_pdf_manifest(
    directory: Path,
    files: dict[str, str],
    book_manifest: dict,
    resolved_mode: str,
) -> dict:
    """Validate _pages/dist/PDF_MANIFEST.json and return normalized metadata for the release record."""
    if PDF_MANIFEST_REL not in files:
        raise ValueError(f"Missing course asset: {PDF_MANIFEST_REL}")
    manifest_path = directory / PDF_MANIFEST_REL
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {PDF_MANIFEST_REL}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{PDF_MANIFEST_REL} root must be a JSON object")

    raw_volumes = data.get("volumes")
    if not isinstance(raw_volumes, list) or not raw_volumes:
        raise ValueError(f"{PDF_MANIFEST_REL} must contain a non-empty 'volumes' list")

    declared_count = data.get("count")
    if declared_count is not None and (
        not isinstance(declared_count, int)
        or isinstance(declared_count, bool)
        or declared_count != len(raw_volumes)
    ):
        raise ValueError(
            f"{PDF_MANIFEST_REL} count mismatch (declared={declared_count!r}, actual={len(raw_volumes)})"
        )

    volume_hashes: dict[str, str] = {}
    covered_pairs: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_volumes):
        if not isinstance(entry, dict):
            raise ValueError(f"{PDF_MANIFEST_REL} volumes[{idx}] must be a JSON object")
        fname = entry.get("file") or entry.get("filename")
        if not isinstance(fname, str) or not fname.endswith(".pdf") or "/" in fname or "\\" in fname:
            raise ValueError(f"{PDF_MANIFEST_REL} volumes[{idx}] has invalid file: {fname!r}")
        if fname in volume_hashes:
            raise ValueError(f"{PDF_MANIFEST_REL} contains duplicate volume file: {fname!r}")
        entry_id = entry.get("id")
        if entry_id is not None:
            if not isinstance(entry_id, str) or not entry_id.strip():
                raise ValueError(f"{PDF_MANIFEST_REL} volumes[{idx}] has invalid id: {entry_id!r}")
            if entry_id in seen_ids:
                raise ValueError(f"{PDF_MANIFEST_REL} contains duplicate volume id: {entry_id!r}")
            seen_ids.add(entry_id)
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha.lower()):
            raise ValueError(f"{PDF_MANIFEST_REL} volumes[{idx}] ({fname}) has invalid sha256: {sha!r}")
        sha_lower = sha.lower()
        volume_hashes[fname] = sha_lower
        lang = entry.get("lang") or entry.get("language")
        vol_key = entry.get("volume") or entry.get("vol")
        if isinstance(lang, str) and isinstance(vol_key, str):
            covered_pairs.add((lang, vol_key))
        if resolved_mode == "local":
            rel_pdf = f"dist/{fname}"
            if rel_pdf not in files:
                raise ValueError(f"Missing local PDF listed in {PDF_MANIFEST_REL}: {rel_pdf}")
            if files[rel_pdf] != sha_lower:
                raise ValueError(
                    f"SHA-256 mismatch for {rel_pdf}: bundle={files[rel_pdf][:12]} "
                    f"vs manifest={sha_lower[:12]}"
                )

    expected_vols = active_volume_keys(book_manifest)
    if expected_vols:
        missing_pairs = [
            f"{lang}:{vkey}"
            for lang in ("zh", "en")
            for vkey in expected_vols
            if (lang, vkey) not in covered_pairs
        ]
        if missing_pairs:
            raise ValueError(f"{PDF_MANIFEST_REL} missing expected volume entries: {missing_pairs}")

    return {
        "schema_version": data.get("schema_version"),
        "mode": data.get("mode", resolved_mode),
        "edition": data.get("edition"),
        "count": len(raw_volumes),
        "sha256": files[PDF_MANIFEST_REL],
        "volumes": volume_hashes,
    }


def verify(directory: Path, record: Path) -> None:
    expected = json.loads(record.read_text(encoding="utf-8"))
    if expected.get("schema") != 1 or not isinstance(expected.get("sha256"), dict):
        raise ValueError("Unknown release record format")
    files = expected["sha256"]
    found = inventory(directory)
    diffs = sorted(k for k in files.keys() | found.keys() if files.get(k) != found.get(k))
    if diffs:
        raise ValueError(f"Bundle differs in {len(diffs)} file(s): {diffs[:10]}")
    expected_manifest_sha = expected.get("pdf_manifest_sha256")
    if expected_manifest_sha is not None and found.get(PDF_MANIFEST_REL) != expected_manifest_sha:
        raise ValueError(f"Bundle {PDF_MANIFEST_REL} SHA-256 does not match release record")


def record(directory: Path, dest: Path, *, pdf_mode: str | None = None) -> None:
    if dest.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Store the release record outside the bundle")
    git = ["git", "-C", str(ROOT)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"]))
    files = inventory(directory)
    manifest = json.loads((directory / "scripts/book_manifest.json").read_text(encoding="utf-8"))
    if pdf_mode is None:
        resolved_mode = pdf_delivery_mode(manifest)
    else:
        if pdf_mode not in VALID_PDF_DELIVERY_MODES:
            raise ValueError(
                f"Invalid pdf_mode: {pdf_mode!r} (expected one of {sorted(VALID_PDF_DELIVERY_MODES)})"
            )
        resolved_mode = pdf_mode

    for site_index in ("site/index.html", "site_en/index.html"):
        if site_index not in files:
            raise ValueError(f"Missing course asset: {site_index}")

    pdf_manifest_info: dict | None = None
    if resolved_mode == "local":
        for lang in ("zh", "en"):
            required_pdf = "dist/" + manifest["pdf_filename_" + lang]
            if required_pdf not in files:
                raise ValueError(f"Missing course asset: {required_pdf}")
        has_full_manifest_contract = (
            "pdf_delivery_mode" in manifest
            or isinstance(manifest.get("v2_architecture"), dict)
            or isinstance(manifest.get("v3_architecture"), dict)
        )
        if PDF_MANIFEST_REL in files or has_full_manifest_contract:
            pdf_manifest_info = _validate_pdf_manifest(directory, files, manifest, resolved_mode)
    else:
        pdf_manifest_info = _validate_pdf_manifest(directory, files, manifest, resolved_mode)

    payload: dict = {
        "schema": 1,
        "revision": revision,
        "tracked_changes": dirty,
        "python": sys.version.split()[0],
        "host": platform.system(),
        "pdf_delivery_mode": resolved_mode,
        "sha256": files,
    }
    if pdf_manifest_info is not None:
        payload["pdf_manifest_sha256"] = pdf_manifest_info["sha256"]
        payload["pdf_manifest"] = pdf_manifest_info
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--create", action="store_true", help="Create once and immediately compare")
    parser.add_argument(
        "--pdf-mode",
        choices=("auto", "local", "release-manifest"),
        default="auto",
        help="PDF delivery mode ('auto' reads scripts/book_manifest.json)",
    )
    args = parser.parse_args()
    override_mode = None if args.pdf_mode == "auto" else args.pdf_mode
    if args.create:
        record(args.directory, args.record, pdf_mode=override_mode)
    verify(args.directory, args.record)
    print("Exact file set and SHA-256 match:", args.record)


if __name__ == "__main__":
    main()
