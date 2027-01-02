#!/usr/bin/env python3
"""Manifest validator, remote HEAD verifier, and SHA-256 verified PDF downloader for `dist/PDF_MANIFEST.json`.

Pure Python stdlib only (`argparse`, `hashlib`, `json`, `urllib.request`).

Supported workflows:
  - `--check-manifest`: offline Schema & required-field validation; when
    `mode == "local"`, also verifies every `dist/<file>` exists with exact
    byte length and SHA-256 match.
  - `--verify-remote`: when `mode == "release-manifest"`, sends HTTP `HEAD`
    requests to every selected release URL and checks HTTP 200 + `Content-Length`.
  - `--all` / `--vol <key>` / `--lang {zh,en,both}`: downloads missing or
    outdated PDFs on demand and verifies exact byte length and SHA-256 before
    atomically placing them into `dist/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = Path("dist/PDF_MANIFEST.json")
DEFAULT_DIST_DIR = Path("dist")
BOOK_MANIFEST_REL = Path("scripts/book_manifest.json")

VALID_MODES = frozenset({"local", "release-manifest"})
VALID_LANGS = frozenset({"zh", "en"})
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
VOL_SHORTHAND_RE = re.compile(r"^vol[.\-_]?(\d+)$", re.IGNORECASE)
VOL_KEY_PREFIX_RE = re.compile(r"^(vol\d+)(?:_|$)", re.IGNORECASE)
CHUNK_SIZE = 64 * 1024
DEFAULT_TIMEOUT_S = 30.0
USER_AGENT = "omni-language-model-tutorial-download-pdfs/1.0"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_path(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def compute_file_sha256_and_size(path: Path) -> tuple[str, int]:
    """Stream-hash a file to compute `(hex_sha256, byte_size)`."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _extract_entries(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Extract the list of PDF volume entries from `PDF_MANIFEST.json`."""
    for container_key in ("volumes", "pdfs", "files", "artifacts"):
        if container_key in manifest:
            raw = manifest[container_key]
            if isinstance(raw, list):
                if not all(isinstance(item, dict) for item in raw):
                    return None, f"`{container_key}` must contain only JSON objects"
                return raw, None
            if isinstance(raw, dict):
                out: list[dict[str, Any]] = []
                for k, v in raw.items():
                    if not isinstance(v, dict):
                        return None, f"`{container_key}[{k!r}]` must be a JSON object"
                    merged = dict(v)
                    merged.setdefault("id", str(k))
                    out.append(merged)
                return out, None
            return None, f"`{container_key}` must be a JSON list or object"
    return None, "Manifest must contain a `volumes` (or `pdfs`/`files`) collection"


def _normalize_entry(entry: dict[str, Any], idx: int) -> dict[str, Any]:
    """Extract normalized canonical fields from a manifest volume entry."""
    file_name = entry.get("file") or entry.get("filename")
    rel_path = entry.get("path")
    if not file_name and isinstance(rel_path, str) and rel_path.strip():
        file_name = Path(rel_path).name

    entry_id = entry.get("id") or entry.get("key") or entry.get("volume_key")
    volume_key = entry.get("volume") or entry.get("vol") or entry_id
    slug = entry.get("slug")
    lang = entry.get("lang") or entry.get("language")
    size_bytes = entry.get("bytes")
    if size_bytes is None:
        size_bytes = entry.get("size_bytes")
    if size_bytes is None:
        size_bytes = entry.get("size")
    sha = entry.get("sha256")
    url = entry.get("release_url") or entry.get("download_url") or entry.get("url")
    role = entry.get("role") or ("compat_default" if isinstance(entry_id, str) and entry_id.endswith("-default") else "volume")

    return {
        "index": idx,
        "id": entry_id,
        "file": file_name,
        "path": rel_path,
        "lang": lang,
        "volume": volume_key,
        "slug": slug,
        "role": role,
        "bytes": size_bytes,
        "sha256": sha,
        "url": url,
        "raw": entry,
    }


def _is_safe_filename(name: Any) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    if "/" in name or "\\" in name or name in (".", ".."):
        return False
    return name.lower().endswith(".pdf")


def _is_valid_http_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlsplit(url.strip())
    return parsed.scheme in ("https", "http") and bool(parsed.netloc)


def load_and_validate_manifest(
    manifest_path: Path,
    dist_dir: Path,
    check_local_files: bool = True,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    """Load `dist/PDF_MANIFEST.json`, validate schema & required fields, and optionally check local PDFs."""
    errors: list[str] = []
    if not manifest_path.is_file():
        return None, [], [f"Missing PDF manifest: {manifest_path}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [], [f"Failed to read/parse PDF manifest {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return None, [], [f"PDF manifest root must be a JSON object: {manifest_path}"]

    if "schema_version" not in manifest or not isinstance(manifest["schema_version"], str) or not manifest["schema_version"].strip():
        errors.append("Manifest missing required non-empty string field `schema_version`")

    mode = manifest.get("mode")
    if mode not in VALID_MODES:
        errors.append(f"Manifest `mode` must be one of {sorted(VALID_MODES)} (got {mode!r})")

    raw_entries, extract_err = _extract_entries(manifest)
    if extract_err or raw_entries is None:
        errors.append(extract_err or "Unable to extract manifest entries")
        return manifest, [], errors

    if len(raw_entries) == 0:
        errors.append("Manifest contains 0 PDF entries")
        return manifest, [], errors

    if "count" in manifest:
        if not _is_strict_int(manifest["count"]) or manifest["count"] != len(raw_entries):
            errors.append(
                f"Manifest `count` mismatch (declared={manifest['count']!r}, actual={len(raw_entries)})"
            )

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()

    for idx, raw_entry in enumerate(raw_entries):
        item = _normalize_entry(raw_entry, idx)
        label = str(item["id"] or item["file"] or f"<idx:{idx}>")

        if not isinstance(item["id"], str) or not item["id"].strip():
            errors.append(f"{label}: missing required non-empty string field `id`")
        elif item["id"] in seen_ids:
            errors.append(f"{label}: duplicate entry `id`")
        else:
            seen_ids.add(item["id"])

        if not _is_safe_filename(item["file"]):
            errors.append(f"{label}: `file` must be a bare `.pdf` filename (got {item['file']!r})")
        elif item["file"] in seen_files:
            errors.append(f"{label}: duplicate `file` ({item['file']!r})")
        else:
            seen_files.add(item["file"])

        if item["path"] is not None:
            if not isinstance(item["path"], str) or ".." in Path(item["path"]).parts or Path(item["path"]).is_absolute():
                errors.append(f"{label}: invalid `path` ({item['path']!r})")
            elif _is_safe_filename(item["file"]) and Path(item["path"]).name != item["file"]:
                errors.append(f"{label}: `path` basename ({Path(item['path']).name!r}) does not match `file` ({item['file']!r})")

        if item["lang"] not in VALID_LANGS:
            errors.append(f"{label}: `lang` must be one of {sorted(VALID_LANGS)} (got {item['lang']!r})")

        if not isinstance(item["volume"], str) or not item["volume"].strip():
            errors.append(f"{label}: missing required non-empty string field `volume`")

        if not _is_strict_int(item["bytes"]) or item["bytes"] <= 0:
            errors.append(f"{label}: `bytes` must be a positive integer (got {item['bytes']!r})")

        sha_val = item["sha256"]
        if not isinstance(sha_val, str) or not SHA256_HEX_RE.match(sha_val.lower()):
            errors.append(f"{label}: `sha256` must be a 64-char hex string (got {sha_val!r})")
        else:
            item["sha256"] = sha_val.lower()

        if "pages" in raw_entry and (not _is_strict_int(raw_entry["pages"]) or raw_entry["pages"] <= 0):
            errors.append(f"{label}: `pages` must be a positive integer (got {raw_entry['pages']!r})")

        if mode == "release-manifest":
            if not _is_valid_http_url(item["url"]):
                errors.append(f"{label}: `release-manifest` mode requires a valid http(s) `url` (got {item['url']!r})")
        elif item["url"] is not None and not _is_valid_http_url(item["url"]):
            errors.append(f"{label}: invalid optional `url` ({item['url']!r})")

        normalized.append(item)

        if check_local_files and mode == "local" and _is_safe_filename(item["file"]):
            local_pdf = dist_dir / item["file"]
            if not local_pdf.is_file():
                errors.append(f"{label}: missing local PDF {local_pdf}")
            else:
                actual_sha, actual_size = compute_file_sha256_and_size(local_pdf)
                if _is_strict_int(item["bytes"]) and actual_size != item["bytes"]:
                    errors.append(
                        f"{label}: local byte length mismatch for {item['file']} "
                        f"(manifest={item['bytes']}, actual={actual_size})"
                    )
                if isinstance(item["sha256"], str) and SHA256_HEX_RE.match(item["sha256"]) and actual_sha != item["sha256"]:
                    errors.append(
                        f"{label}: local SHA-256 mismatch for {item['file']} "
                        f"(manifest={item['sha256'][:12]}, actual={actual_sha[:12]})"
                    )

    return manifest, normalized, errors


def _normalize_vol_shorthand(token: str) -> str | None:
    """Normalize shorthand selectors like `vol0`, `Vol.1`, `vol-8` into `vol<N>`."""
    m = VOL_SHORTHAND_RE.fullmatch(token.strip())
    return f"vol{m.group(1)}" if m else None


def _load_book_manifest_volume_aliases(root: Path | None) -> dict[str, list[str]]:
    """Build dynamic shorthand -> volume_key aliases from `scripts/book_manifest.json`."""
    aliases: dict[str, list[str]] = {}
    if root is None:
        return aliases
    bm_path = root / BOOK_MANIFEST_REL
    if not bm_path.is_file():
        return aliases
    try:
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return aliases
    if not isinstance(bm, dict):
        return aliases

    v4_arch = bm.get("v4_architecture")
    v3_arch = bm.get("v3_architecture")
    v2_arch = bm.get("v2_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        arch_order = (v4_arch, v3_arch, v2_arch)
    elif isinstance(v3_arch, dict) and v3_arch.get("active") is True:
        arch_order = (v3_arch, v4_arch, v2_arch)
    else:
        arch_order = (v2_arch, v4_arch, v3_arch)

    for arch in arch_order:
        if not isinstance(arch, dict):
            continue
        vol_items: list[tuple[str, dict[str, Any]]] = []
        pdf_vols = arch.get("pdf_volumes")
        if isinstance(pdf_vols, dict):
            for k, v in pdf_vols.items():
                if isinstance(v, dict):
                    vol_items.append((str(k), v))
        raw_vols = arch.get("volumes")
        if isinstance(raw_vols, list):
            for idx, item in enumerate(raw_vols):
                if isinstance(item, dict):
                    k = str(item.get("key") or f"vol{idx:02d}")
                    vol_items.append((k, item))
        elif isinstance(raw_vols, dict):
            for k, v in raw_vols.items():
                if isinstance(v, dict):
                    vol_items.append((str(k), v))
        for vol_key, meta in vol_items:
            vkey = str(vol_key).strip().lower()
            if not vkey:
                continue
            cand_aliases: list[str] = []
            raw_slug = str(meta.get("slug") or "").strip().lower()
            if raw_slug:
                cand_aliases.append(raw_slug)
            raw_code = str(meta.get("volume_code") or "").strip().lower()
            if raw_code:
                cand_aliases.append(raw_code)
                norm_code = _normalize_vol_shorthand(raw_code)
                if norm_code:
                    cand_aliases.append(norm_code)
            pref_m = VOL_KEY_PREFIX_RE.match(vkey)
            if pref_m:
                pref_tok = pref_m.group(1).lower()
                cand_aliases.append(pref_tok)
                norm_pref = _normalize_vol_shorthand(pref_tok)
                if norm_pref:
                    cand_aliases.append(norm_pref)
                    num_part = norm_pref[3:]
                    if num_part.isdigit():
                        num_val = int(num_part)
                        cand_aliases.append(f"vol{num_val}")
                        cand_aliases.append(f"vol{num_val:02d}")
            for alias in cand_aliases:
                bucket = aliases.setdefault(alias, [])
                if vkey not in bucket:
                    bucket.append(vkey)
    return aliases


def _prefer_primary_volumes(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    non_compat = [e for e in matches if e["role"] != "compat_default"]
    return non_compat if non_compat else matches


def select_entries(
    entries: list[dict[str, Any]],
    lang: str = "both",
    vols: list[str] | None = None,
    select_all: bool = False,
    *,
    root: Path | None = ROOT,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter manifest entries by `--lang`, `--vol`, and `--all`.

    Dynamically resolves volume shorthands (`vol0`..`vol8`, `Vol.0`..`Vol.8`,
    full keys like `vol1_core` / `vol1_perception_asr`, slugs, and entry IDs)
    from the current manifest `entries` first and `scripts/book_manifest.json`
    second, without any hardcoded edition-specific volume map.
    """
    errors: list[str] = []
    if lang == "both":
        lang_pool = list(entries)
    else:
        lang_pool = [e for e in entries if e["lang"] == lang]

    if select_all or not vols:
        return lang_pool, errors

    requested_tokens: list[str] = []
    for raw in vols:
        for tok in raw.split(","):
            cleaned = tok.strip()
            if cleaned:
                requested_tokens.append(cleaned)

    bm_aliases = _load_book_manifest_volume_aliases(root)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    for token in requested_tokens:
        low = token.lower()
        norm_vol = _normalize_vol_shorthand(low)

        # 1) Exact match on id or filename
        matches = [
            e
            for e in lang_pool
            if str(e["id"]).lower() == low or str(e["file"]).lower() == low
        ]
        # 2) Match `default` alias to compat_default role
        if not matches and low == "default":
            matches = [e for e in lang_pool if e["role"] == "compat_default"]
        # 3) Exact match on entry `volume` or `slug`
        if not matches:
            exact_vol = [
                e
                for e in lang_pool
                if str(e["volume"]).lower() == low
                or (e.get("slug") is not None and str(e["slug"]).strip().lower() == low)
            ]
            matches = _prefer_primary_volumes(exact_vol)
        # 4) Dynamic shorthand match directly against current `entries`
        #    (e.g. `vol0` -> `vol0_*` or slug == `vol0`, `vol1` -> `vol1_core` in v2
        #    or `vol1_perception_asr` in v3, `vol8` -> `vol8_*`).
        if not matches and norm_vol is not None:
            dyn_matches = [
                e
                for e in lang_pool
                if str(e["volume"]).lower() == norm_vol
                or str(e["volume"]).lower().startswith(f"{norm_vol}_")
                or (e.get("slug") is not None and str(e["slug"]).strip().lower() == norm_vol)
                or str(e["id"]).lower().endswith(f"-{norm_vol}")
            ]
            matches = _prefer_primary_volumes(dyn_matches)
        # 5) Dynamic alias fallback from `scripts/book_manifest.json` (`v2_architecture` / `v3_architecture`)
        if not matches:
            mapped_keys: list[str] = []
            for key_cand in (low, norm_vol):
                if key_cand and key_cand in bm_aliases:
                    for vkey in bm_aliases[key_cand]:
                        if vkey not in mapped_keys:
                            mapped_keys.append(vkey)
            if mapped_keys:
                bm_matches = [
                    e
                    for e in lang_pool
                    if str(e["volume"]).lower() in mapped_keys
                ]
                matches = _prefer_primary_volumes(bm_matches)

        if not matches:
            avail = ", ".join(str(e["id"]) for e in lang_pool)
            errors.append(
                f"Unknown volume selector {token!r} for lang={lang!r} (available ids: {avail})"
            )
            continue

        for entry in matches:
            eid = str(entry["id"])
            if eid not in selected_ids:
                selected_ids.add(eid)
                selected.append(entry)

    return selected, errors


def verify_remote_entries(
    entries: list[dict[str, Any]],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[str]:
    """Send HTTP HEAD to every entry URL and verify HTTP 200 + exact Content-Length."""
    errors: list[str] = []
    for entry in entries:
        label = str(entry["id"])
        url = entry["url"]
        expected_bytes = entry["bytes"]
        if not _is_valid_http_url(url):
            errors.append(f"{label}: missing or invalid remote URL ({url!r})")
            continue

        req = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": USER_AGENT},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                cl_raw = resp.headers.get("Content-Length")
        except urllib.error.HTTPError as exc:
            errors.append(f"{label}: HTTP HEAD failed with status {exc.code} for {url}")
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{label}: HTTP HEAD network error for {url}: {exc}")
            continue

        if status != 200:
            errors.append(f"{label}: expected HTTP 200 from HEAD {url}, got {status}")
            continue
        if cl_raw is None:
            errors.append(f"{label}: HTTP 200 response missing Content-Length header for {url}")
            continue
        try:
            actual_cl = int(cl_raw.strip())
        except ValueError:
            errors.append(f"{label}: invalid Content-Length header {cl_raw!r} for {url}")
            continue
        if actual_cl != expected_bytes:
            errors.append(
                f"{label}: Content-Length mismatch for {url} "
                f"(manifest={expected_bytes}, remote={actual_cl})"
            )
            continue
        print(f"[OK] HEAD 200 {label}: {entry['file']} ({actual_cl} bytes)")

    return errors


def download_entries(
    entries: list[dict[str, Any]],
    mode: str,
    dist_dir: Path,
    force: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[str]:
    """Download selected PDFs on demand and verify exact byte length + SHA-256."""
    errors: list[str] = []
    dist_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        label = str(entry["id"])
        file_name = str(entry["file"])
        expected_bytes = int(entry["bytes"])
        expected_sha = str(entry["sha256"]).lower()
        dest_path = dist_dir / file_name

        # Check existing local file first unless --force is set
        if not force and dest_path.is_file():
            actual_sha, actual_size = compute_file_sha256_and_size(dest_path)
            if actual_size == expected_bytes and actual_sha == expected_sha:
                print(
                    f"[OK] Verified existing {label}: {file_name} "
                    f"({actual_size} bytes, sha256={actual_sha[:12]}...)"
                )
                continue
            if mode == "local" and not _is_valid_http_url(entry["url"]):
                errors.append(
                    f"{label}: local file {dest_path} failed integrity check "
                    f"(size={actual_size}/{expected_bytes}, sha256={actual_sha[:12]}/{expected_sha[:12]}) "
                    f"and manifest mode is 'local' without a remote URL"
                )
                continue

        if mode == "local" and not _is_valid_http_url(entry["url"]):
            errors.append(
                f"{label}: missing local PDF {dest_path} and manifest mode is 'local' without a remote URL"
            )
            continue

        url = entry["url"]
        if not _is_valid_http_url(url):
            errors.append(f"{label}: cannot download without a valid http(s) URL (got {url!r})")
            continue

        tmp_path = dist_dir / f".{file_name}.tmp.{os.getpid()}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            h = hashlib.sha256()
            total = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out_fh:
                status = getattr(resp, "status", None) or resp.getcode()
                if status != 200:
                    raise RuntimeError(f"unexpected HTTP status {status}")
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
            actual_sha = h.hexdigest()
            if total != expected_bytes:
                tmp_path.unlink(missing_ok=True)
                errors.append(
                    f"{label}: downloaded byte length mismatch for {file_name} "
                    f"(expected={expected_bytes}, got={total})"
                )
                continue
            if actual_sha != expected_sha:
                tmp_path.unlink(missing_ok=True)
                errors.append(
                    f"{label}: downloaded SHA-256 mismatch for {file_name} "
                    f"(expected={expected_sha[:12]}, got={actual_sha[:12]})"
                )
                continue
            os.replace(tmp_path, dest_path)
            print(
                f"[OK] Downloaded & verified {label}: {file_name} "
                f"({total} bytes, sha256={actual_sha[:12]}...)"
            )
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            errors.append(f"{label}: download failed for {url}: {exc}")

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate dist/PDF_MANIFEST.json, verify GitHub Releases PDF URLs via HTTP HEAD, "
            "and download/verify tutorial PDF volumes on demand."
        )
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
        help=f"Path to PDF_MANIFEST.json (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=DEFAULT_DIST_DIR,
        help=f"Target directory for PDF files (default: {DEFAULT_DIST_DIR})",
    )
    parser.add_argument(
        "--check-manifest",
        action="store_true",
        help=(
            "Validate PDF_MANIFEST.json schema and required fields offline; when mode=='local', "
            "also verify every dist/<file> exists with exact byte length and SHA-256."
        ),
    )
    parser.add_argument(
        "--verify-remote",
        action="store_true",
        help=(
            "When mode=='release-manifest', send HTTP HEAD to each selected entry URL and verify "
            "HTTP 200 and Content-Length match."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download/verify all PDF volumes matching --lang.",
    )
    parser.add_argument(
        "--vol",
        action="append",
        default=None,
        metavar="KEY",
        help=(
            "Download/verify specific volume key (repeatable or comma-separated, e.g. "
            "zh-vol1, en-vol2, vol0, vol1, vol8, vol1_core, default)."
        ),
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en", "both"),
        default=None,
        help="Filter PDF volumes by language: zh, en, or both (default: both).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even when a matching local PDF already exists.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Network timeout in seconds for HTTP HEAD/GET (default: {DEFAULT_TIMEOUT_S}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_download_action = bool(args.all or args.vol or (args.lang is not None and not args.check_manifest and not args.verify_remote))
    if not (args.check_manifest or args.verify_remote or has_download_action):
        parser.print_help()
        return 2

    root = args.root.resolve()
    manifest_path = _resolve_path(root, args.manifest)
    dist_dir = _resolve_path(root, args.dist_dir)
    lang = args.lang or "both"

    manifest, entries, schema_errors = load_and_validate_manifest(
        manifest_path=manifest_path,
        dist_dir=dist_dir,
        check_local_files=args.check_manifest,
    )
    if schema_errors or manifest is None:
        print(
            f"[FAIL] PDF manifest check failed ({len(schema_errors)} error(s)):",
            file=sys.stderr,
        )
        for err in schema_errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1

    mode = str(manifest["mode"])

    if args.check_manifest:
        extra = " + local byte/SHA-256 verified" if mode == "local" else " (release-manifest schema verified)"
        print(f"[OK] {manifest_path.name}: mode={mode}, {len(entries)} PDF entries{extra}")

    selected, select_errors = select_entries(
        entries=entries,
        lang=lang,
        vols=args.vol,
        select_all=args.all or (not args.vol),
        root=root,
    )
    if select_errors:
        for err in select_errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1

    action_errors: list[str] = []

    if args.verify_remote:
        if mode != "release-manifest":
            print(
                f"[OK] Manifest mode is {mode!r}; remote HTTP HEAD check skipped "
                "(applies only to 'release-manifest' mode)."
            )
        else:
            action_errors.extend(verify_remote_entries(selected, timeout_s=args.timeout))

    if has_download_action:
        action_errors.extend(
            download_entries(
                entries=selected,
                mode=mode,
                dist_dir=dist_dir,
                force=args.force,
                timeout_s=args.timeout,
            )
        )

    if action_errors:
        print(f"[FAIL] Completed with {len(action_errors)} error(s):", file=sys.stderr)
        for err in action_errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
