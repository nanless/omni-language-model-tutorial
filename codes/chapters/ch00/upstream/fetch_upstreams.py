#!/usr/bin/env python3
"""Lockfile verifier and allow-listed sparse source fetcher for Layer-2 upstreams.

This script reads `codes/chapters/ch00/SOURCES.lock.json`, validates lockfile
integrity offline, inspects any locally fetched checkouts against pinned 40-hex
Git commit SHAs, and optionally performs source-only sparse checkouts into
`codes/chapters/ch00/upstream/_downloads/`.

It never installs, builds, imports, or executes upstream code, models, or datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if __package__ in (None, "") and str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _fallback_strict_json_loads(data: str | bytes):
    """Fallback strict UTF-8 JSON parser rejecting duplicate keys and non-finite values."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def number(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("JSON number exceeds finite float range")
        return value

    def constant(text: str):
        raise ValueError(f"nonfinite JSON constant: {text}")

    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)


try:
    from codes.chapters.ch00.io_contracts import (
        strict_json_loads,
        validate_parent_chain,
        validate_report_destination,
        write_json_report,
    )
except ImportError:
    strict_json_loads = _fallback_strict_json_loads

    def validate_parent_chain(path) -> Path:
        p = Path(path)
        if ".." in p.parts:
            raise ValueError("path must not contain lexical parent traversal")
        return p.absolute()

    def validate_report_destination(path, *, forbidden_roots=()) -> Path:
        p = validate_parent_chain(path)
        if p.exists() and not p.is_file():
            raise ValueError("report destination must be an ordinary file")
        for root in forbidden_roots:
            r = Path(root).absolute().resolve()
            t = p.resolve()
            if t == r or r in t.parents or t in r.parents:
                raise ValueError(f"report destination overlaps a protected path: {root}")
        return p

    def write_json_report(path, data, *, forbidden_roots=()) -> None:
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        strict_json_loads(text)
        p = validate_report_destination(path, forbidden_roots=forbidden_roots)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".report-", dir=p.parent)
        tmp_path = Path(tmp)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.replace(tmp_path, p)
        finally:
            tmp_path.unlink(missing_ok=True)


LOCK_FILE = Path(__file__).resolve().parents[1] / "SOURCES.lock.json"
SHARED_IO_FILE = LOCK_FILE.parent / "io_contracts.py"
DEFAULT_DESTINATION = Path(__file__).resolve().parent / "_downloads"

ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
FULL_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DATE_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9_. \-/]+$")

VALID_LICENSE_TIERS = (
    "permissive",
    "weak_copyleft",
    "strong_copyleft",
    "non_commercial_research",
    "closed_api_metadata_only",
)
VALID_FETCH_STATUSES = (
    "pinned",
    "metadata_only",
    "unverified_upstream",
)
REQUIRED_TEXT_FIELDS = (
    "id",
    "category",
    "name",
    "org",
    "url",
    "code_license",
    "weight_license",
)

# 41 omitted binary/model/audio/video/archive extensions + *.tar.* = 42 sparse exclusions.
OMITTED_EXTENSIONS = (
    "wav", "flac", "mp3", "mp4", "ogg", "m4a", "opus",
    "pt", "pth", "ckpt", "safetensors", "onnx", "tflite",
    "gguf", "ggml", "bin", "pb", "pkl", "pickle", "weights",
    "h5", "hdf5", "npz", "npy", "mat", "parquet", "arrow",
    "so", "dll", "dylib", "whl", "a", "o", "exe", "wasm",
    "zip", "tar", "tgz", "gz", "bz2", "xz",
)


def checkout_slug(entry: dict[str, object]) -> str:
    """Deterministic, safe, collision-free checkout directory name under `_downloads/`."""
    entry_id = str(entry["id"]).lower()
    raw_name = str(entry.get("name", "")).split("/")[-1].lower()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", raw_name).strip("-._")
    slug = f"{entry_id}-{cleaned}" if cleaned else entry_id
    return slug[:72].rstrip("-._")


def short_category(category: str) -> str:
    match = re.match(r"^(Cat\s+\d+)", category)
    return match.group(1) if match else category[:12]


def sparse_patterns(entry: dict[str, object]) -> list[str]:
    """Ordered sparse-checkout rules used for new checkouts, dry-run output, and verification."""
    source_paths = entry.get("source_paths")
    includes = ["/" + str(p) for p in source_paths] if source_paths else ["/*"]
    excludes = [f"!**/*.{ext}" for ext in OMITTED_EXTENSIONS] + ["!**/*.tar.*"]
    return includes + excludes


def validate_entry(entry: dict[str, object]) -> list[str]:
    """Validate one lockfile repository entry and return a list of integrity errors."""
    errors: list[str] = []
    entry_id = entry.get("id")
    label = str(entry_id) if isinstance(entry_id, str) and entry_id else "<missing-id>"

    if not isinstance(entry_id, str) or not ENTRY_ID_RE.fullmatch(entry_id):
        errors.append(f"{label}: id must match {ENTRY_ID_RE.pattern}")

    for field in REQUIRED_TEXT_FIELDS:
        val = entry.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{label}: missing or empty required field '{field}'")

    url = entry.get("url")
    if isinstance(url, str):
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            errors.append(f"{label}: url must be an unauthenticated https URL: {url!r}")

    tier = entry.get("license_tier")
    if tier not in VALID_LICENSE_TIERS:
        errors.append(f"{label}: invalid license_tier {tier!r} (expected one of {VALID_LICENSE_TIERS})")

    fetch_status = entry.get("fetch_status")
    if fetch_status not in VALID_FETCH_STATUSES:
        errors.append(
            f"{label}: invalid fetch_status {fetch_status!r} (expected one of {VALID_FETCH_STATUSES})"
        )

    fetch_enabled = entry.get("fetch_enabled")
    if not isinstance(fetch_enabled, bool):
        errors.append(f"{label}: fetch_enabled must be a boolean")

    commit_sha = entry.get("commit_sha")
    if fetch_status == "pinned":
        if not isinstance(commit_sha, str) or not FULL_GIT_SHA_RE.fullmatch(commit_sha):
            errors.append(f"{label}: pinned entry must have a valid 40-char lowercase hex commit_sha")
        if tier == "closed_api_metadata_only":
            errors.append(f"{label}: closed_api_metadata_only entry cannot have fetch_status='pinned'")
    elif fetch_status in ("metadata_only", "unverified_upstream"):
        if commit_sha is not None:
            errors.append(f"{label}: {fetch_status} entry must have commit_sha=null")
        if fetch_enabled is True:
            errors.append(f"{label}: {fetch_status} entry must have fetch_enabled=false")

    if tier in ("strong_copyleft", "non_commercial_research", "closed_api_metadata_only") and fetch_enabled is True:
        errors.append(f"{label}: {tier} entry must not have fetch_enabled=true by default")

    verified_date = entry.get("commit_verified_date")
    if not isinstance(verified_date, str) or not DATE_ISO_RE.fullmatch(verified_date):
        errors.append(f"{label}: commit_verified_date must be YYYY-MM-DD")

    entrypoints = entry.get("entrypoints")
    if not isinstance(entrypoints, list):
        errors.append(f"{label}: entrypoints must be a list")
    else:
        for path in entrypoints:
            if (
                not isinstance(path, str)
                or not path
                or path.startswith("/")
                or ".." in Path(path).parts
                or not SAFE_REL_PATH_RE.fullmatch(path)
            ):
                errors.append(f"{label}: invalid entrypoint path {path!r}")

    source_paths = entry.get("source_paths", [])
    if not isinstance(source_paths, list):
        errors.append(f"{label}: source_paths must be a list")
    else:
        for path in source_paths:
            if (
                not isinstance(path, str)
                or not path
                or path.startswith("/")
                or ".." in Path(path).parts
                or not SAFE_REL_PATH_RE.fullmatch(path)
            ):
                errors.append(f"{label}: invalid source_paths entry {path!r}")

    return errors


def load_lockfile(lock_path: Path = LOCK_FILE) -> tuple[dict[str, object], dict[str, dict[str, object]], list[str]]:
    """Load and validate SOURCES.lock.json strictly without network access."""
    errors: list[str] = []
    raw_bytes = lock_path.read_bytes()
    data = strict_json_loads(raw_bytes)
    if not isinstance(data, dict):
        raise ValueError("SOURCES.lock.json: root must be a JSON object")

    repos = data.get("repositories")
    if not isinstance(repos, list):
        raise ValueError("SOURCES.lock.json: 'repositories' must be a list")

    declared_total = data.get("total_repositories")
    if declared_total is not None and declared_total != len(repos):
        errors.append(
            f"SOURCES.lock.json: total_repositories={declared_total} does not match len(repositories)={len(repos)}"
        )

    by_id: dict[str, dict[str, object]] = {}
    seen_urls: set[str] = set()
    seen_slugs: set[str] = set()

    for idx, entry in enumerate(repos):
        if not isinstance(entry, dict):
            errors.append(f"SOURCES.lock.json: repositories[{idx}] must be an object")
            continue
        errors.extend(validate_entry(entry))
        entry_id = str(entry.get("id", f"index-{idx}"))
        if entry_id in by_id:
            errors.append(f"SOURCES.lock.json: duplicate repository id '{entry_id}'")
        else:
            by_id[entry_id] = entry

        url = entry.get("url")
        if isinstance(url, str):
            if url in seen_urls:
                errors.append(f"SOURCES.lock.json: duplicate repository url '{url}'")
            seen_urls.add(url)

        slug = checkout_slug(entry)
        if slug in seen_slugs:
            errors.append(f"SOURCES.lock.json: duplicate checkout slug '{slug}'")
        seen_slugs.add(slug)

    return data, by_id, errors


def clean_git_env() -> dict[str, str]:
    """Strip outer GIT_* variables so outer repository state cannot redirect checkouts."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_LFS_SKIP_SMUDGE="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )
    return env


def run_git(arguments: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        ["git", "-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false", *arguments],
        cwd=cwd,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=240,
        env=clean_git_env(),
    )
    return completed.stdout.strip()


def normalize_git_url(url: str) -> str:
    return url.rstrip("/").removesuffix(".git")


def inspect_entry(entry: dict[str, object], destination: Path) -> dict[str, object]:
    """Read-only inspection of one lockfile entry and any local checkout under destination."""
    slug = checkout_slug(entry)
    fetch_status = str(entry["fetch_status"])
    license_tier = str(entry["license_tier"])
    commit_sha = entry.get("commit_sha")

    record: dict[str, object] = {
        "id": entry["id"],
        "name": entry["name"],
        "url": entry["url"],
        "license_tier": license_tier,
        "fetch_status": fetch_status,
        "fetch_enabled": bool(entry["fetch_enabled"]),
        "commit_sha": commit_sha,
        "checkout_slug": slug,
        "execution": "not_run",
        "dependency_validation": "not_run",
    }
    if "unverified_reason" in entry:
        record["unverified_reason"] = entry["unverified_reason"]

    root = validate_parent_chain(destination).resolve()
    target = root / slug
    if target.is_symlink():
        raise ValueError(f"{entry['id']}: refusing symlink checkout: {target}")
    target.resolve().relative_to(root)

    if not target.exists():
        if fetch_status == "metadata_only" or license_tier == "closed_api_metadata_only":
            record["checkout_status"] = "metadata_only"
        elif fetch_status == "unverified_upstream":
            record["checkout_status"] = "unverified_upstream"
        elif not entry["fetch_enabled"]:
            record["checkout_status"] = "not_fetched_opt_in_required"
        else:
            record["checkout_status"] = "not_fetched"
        return record

    if fetch_status != "pinned" or not isinstance(commit_sha, str):
        raise ValueError(
            f"{entry['id']}: unexpected local checkout exists for non-pinned entry ({fetch_status}): {target}"
        )
    if not (target / ".git").is_dir():
        raise ValueError(f"{entry['id']}: not an independent Git checkout: {target}")

    actual_sha = run_git(["rev-parse", "HEAD"], cwd=target)
    origin_url = run_git(["remote", "get-url", "origin"], cwd=target)
    if actual_sha != commit_sha:
        raise ValueError(
            f"{entry['id']}: checkout HEAD {actual_sha} does not match pinned commit_sha {commit_sha}"
        )
    if normalize_git_url(origin_url) != normalize_git_url(str(entry["url"])):
        raise ValueError(
            f"{entry['id']}: checkout origin {origin_url!r} does not match lockfile url {entry['url']!r}"
        )

    dirty = run_git(["status", "--porcelain"], cwd=target)
    if dirty:
        raise ValueError(f"{entry['id']}: local uncommitted changes exist in {target}; preserve and inspect")

    entrypoints = entry.get("entrypoints", [])
    missing_eps = [p for p in entrypoints if not (target / str(p)).exists()]

    sparse_file = target / ".git" / "info" / "sparse-checkout"
    is_sparse = sparse_file.exists()
    observed_patterns = sparse_file.read_text(encoding="utf-8").splitlines() if is_sparse else []
    expected_patterns = sparse_patterns(entry)
    scope_matches = (observed_patterns == expected_patterns) if is_sparse else (not entry.get("source_paths"))

    checkout_status = "source_verified"
    if missing_eps:
        checkout_status = "entrypoints_missing"
    elif not scope_matches:
        checkout_status = "source_selection_mismatch"

    record.update(
        checkout_status=checkout_status,
        missing_entrypoints=missing_eps,
        asset_policy="sparse_source_checkout" if is_sparse else "existing_checkout_preserved",
        requested_source_paths=entry.get("source_paths", ["repository"]),
        observed_sparse_patterns=observed_patterns,
        expected_sparse_patterns=expected_patterns if is_sparse else [],
        source_selection_verified=bool(scope_matches),
    )
    return record


def dry_run_commands(entry: dict[str, object], destination: Path) -> list[str]:
    """Return the exact copy-pasteable offline-safe Git command sequence for one entry."""
    target = destination / checkout_slug(entry)
    url = str(entry["url"])
    commit_sha = str(entry["commit_sha"])
    patterns = sparse_patterns(entry)
    quoted_patterns = " ".join(shlex.quote(p) for p in patterns)
    quoted_target = shlex.quote(str(target))
    quoted_url = shlex.quote(url)
    return [
        (
            "GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null "
            f"git -c core.hooksPath=/dev/null -c core.fsmonitor=false "
            f"clone --filter=blob:none --no-checkout --no-recurse-submodules {quoted_url} {quoted_target}"
        ),
        (
            f"git -C {quoted_target} -c core.hooksPath=/dev/null -c core.fsmonitor=false "
            f"sparse-checkout set --no-cone {quoted_patterns}"
        ),
        (
            "GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null "
            f"git -C {quoted_target} -c core.hooksPath=/dev/null -c core.fsmonitor=false "
            f"fetch --depth 1 --filter=blob:none origin {commit_sha}"
        ),
        (
            "GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null "
            f"git -C {quoted_target} -c core.hooksPath=/dev/null -c core.fsmonitor=false "
            f"checkout --detach {commit_sha}"
        ),
    ]


def check_fetch_policy(
    entry: dict[str, object],
    *,
    allow_non_commercial: bool = False,
    allow_copyleft: bool = False,
) -> str | None:
    """Return a clear refusal reason if fetching this entry is disallowed, else None."""
    rid = str(entry["id"])
    tier = str(entry["license_tier"])
    status = str(entry["fetch_status"])

    if tier == "closed_api_metadata_only" or status == "metadata_only":
        return (
            f"{rid} ({entry['name']}): REFUSED — closed_api_metadata_only / metadata_only entry has no "
            "public Git source tree and cannot be fetched."
        )
    if status == "unverified_upstream" or not entry.get("commit_sha"):
        reason = entry.get("unverified_reason", "upstream commit SHA is not pinned")
        return f"{rid} ({entry['name']}): REFUSED — unverified_upstream ({reason})"
    if tier == "strong_copyleft" and not allow_copyleft:
        return (
            f"{rid} ({entry['name']}): REFUSED — license_tier='strong_copyleft' (e.g. GPL/AGPL) is disabled by default "
            "(pass --allow-copyleft to acknowledge strong copyleft share-alike obligations)."
        )
    if tier == "non_commercial_research" and not allow_non_commercial:
        return (
            f"{rid} ({entry['name']}): REFUSED — license_tier='non_commercial_research' is disabled by default "
            "(pass --allow-non-commercial to acknowledge non-commercial/gated/restricted four-layer terms)."
        )
    return None


def fetch_entry(
    entry: dict[str, object],
    destination: Path,
    *,
    allow_non_commercial: bool = False,
    allow_copyleft: bool = False,
) -> dict[str, object]:
    """Fetch one allowed repository at its exact pinned 40-char Git SHA using sparse checkout."""
    refusal = check_fetch_policy(
        entry,
        allow_non_commercial=allow_non_commercial,
        allow_copyleft=allow_copyleft,
    )
    if refusal is not None:
        raise ValueError(refusal)

    entry_id = str(entry["id"])
    slug = checkout_slug(entry)
    url = str(entry["url"])
    commit_sha = str(entry["commit_sha"])

    root = validate_parent_chain(destination).resolve()
    target = root / slug
    if target.is_symlink():
        raise ValueError(f"{entry_id}: refusing symlink checkout: {target}")
    target = target.resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{entry_id}: target escapes destination: {target}") from error

    if target.exists():
        record = inspect_entry(entry, root)
        print(f"{entry_id} ({slug}): existing {record['checkout_status']}", flush=True)
        return record

    root.mkdir(parents=True, exist_ok=True)
    try:
        print(f"{entry_id} ({slug}): cloning blobless metadata and checking out {commit_sha}", flush=True)
        run_git(
            ["clone", "--filter=blob:none", "--no-checkout", "--no-recurse-submodules", url, str(target)],
            cwd=root,
        )
        run_git(["sparse-checkout", "set", "--no-cone", *sparse_patterns(entry)], cwd=target)
        try:
            run_git(["fetch", "--depth", "1", "--filter=blob:none", "origin", commit_sha], cwd=target)
        except subprocess.SubprocessError:
            pass
        run_git(["checkout", "--detach", commit_sha], cwd=target)
        actual_sha = run_git(["rev-parse", "HEAD"], cwd=target)
        if actual_sha != commit_sha:
            raise RuntimeError(f"{entry_id}: revision mismatch ({actual_sha} != {commit_sha})")
    except Exception:
        print(f"incomplete checkout retained for inspection: {target}", file=sys.stderr)
        raise

    record = inspect_entry(entry, root)
    print(f"{entry_id} ({slug}): {actual_sha} ({record['checkout_status']}) -> {target}", flush=True)
    return record


def select_entries(
    by_id: dict[str, dict[str, object]],
    *,
    ids_arg: list[str] | None,
    project_arg: str | None,
    tier_arg: str | None,
    default_only_enabled: bool,
) -> tuple[list[dict[str, object]], list[str]]:
    """Resolve user-selected entries by --ids / --project / --tier."""
    unknown: list[str] = []
    explicit_ids: list[str] = []
    if project_arg:
        explicit_ids.append(project_arg.strip())
    if ids_arg:
        for chunk in ids_arg:
            for item in chunk.split(","):
                cleaned = item.strip()
                if cleaned:
                    explicit_ids.append(cleaned)

    if explicit_ids:
        selected: list[dict[str, object]] = []
        seen: set[str] = set()
        for rid in explicit_ids:
            if rid in seen:
                continue
            seen.add(rid)
            if rid not in by_id:
                unknown.append(rid)
            else:
                selected.append(by_id[rid])
        if tier_arg and tier_arg != "all":
            selected = [e for e in selected if e.get("license_tier") == tier_arg]
        return selected, unknown

    entries = list(by_id.values())
    if tier_arg and tier_arg != "all":
        return [e for e in entries if e.get("license_tier") == tier_arg], unknown
    if default_only_enabled:
        return [e for e in entries if e.get("fetch_enabled") is True], unknown
    return entries, unknown


def format_list_table(entries: list[dict[str, object]]) -> str:
    lines = [
        f"{'ID':<6} {'Cat':<6} {'Tier':<24} {'Status':<19} {'SHA / Note':<12} {'URL'}",
        "-" * 116,
    ]
    for e in entries:
        rid = str(e["id"])
        cat = short_category(str(e["category"]))
        tier = str(e["license_tier"])
        status = str(e["fetch_status"])
        sha = e.get("commit_sha")
        sha_col = str(sha)[:10] if isinstance(sha, str) else status[:10]
        url = str(e["url"])
        lines.append(f"{rid:<6} {cat:<6} {tier:<24} {status:<19} {sha_col:<12} {url}")

    total = len(entries)
    pinned = sum(1 for e in entries if e.get("fetch_status") == "pinned")
    meta = sum(1 for e in entries if e.get("fetch_status") == "metadata_only")
    unver = sum(1 for e in entries if e.get("fetch_status") == "unverified_upstream")
    enabled = sum(1 for e in entries if e.get("fetch_enabled") is True)
    lines.append("-" * 116)
    lines.append(
        f"Summary: total={total} pinned={pinned} metadata_only={meta} "
        f"unverified_upstream={unver} fetch_enabled={enabled}"
    )
    return "\n".join(lines)


def build_report_payload(
    lock_data: dict[str, object],
    lock_errors: list[str],
    records: list[dict[str, object]],
) -> dict[str, object]:
    report_sources: dict[str, str] = {}
    for path in (Path(__file__).resolve(), SHARED_IO_FILE):
        if path.is_file():
            try:
                rel = path.relative_to(REPOSITORY_ROOT).as_posix()
            except ValueError:
                rel = path.name
            report_sources[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    tier_counts = {
        tier: sum(1 for r in records if r.get("license_tier") == tier)
        for tier in VALID_LICENSE_TIERS
    }
    fetch_status_counts = {
        st: sum(1 for r in records if r.get("fetch_status") == st)
        for st in VALID_FETCH_STATUSES
    }
    checkout_status_counts: dict[str, int] = {}
    for rec in records:
        st = str(rec.get("checkout_status", "unknown"))
        checkout_status_counts[st] = checkout_status_counts.get(st, 0) + 1

    return {
        "schema_version": lock_data.get("schema_version", "2.0"),
        "lockfile": LOCK_FILE.relative_to(REPOSITORY_ROOT).as_posix(),
        "lock_sha256": hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest(),
        "verified_date": lock_data.get("verified_date"),
        "commit_verified_date": lock_data.get("commit_verified_date"),
        "report_sources": report_sources,
        "omitted_extension_count": len(OMITTED_EXTENSIONS) + 1,
        "lockfile_valid": len(lock_errors) == 0,
        "lockfile_errors": lock_errors,
        "summary": {
            "total_repositories": len(records),
            "pinned": fetch_status_counts["pinned"],
            "metadata_only": fetch_status_counts["metadata_only"],
            "unverified_upstream": fetch_status_counts["unverified_upstream"],
            "fetch_enabled": sum(1 for r in records if r.get("fetch_enabled") is True),
            "license_tiers": tier_counts,
            "checkout_statuses": dict(sorted(checkout_status_counts.items())),
        },
        "repositories": records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print summary table of lockfile entries without network")
    mode.add_argument(
        "--verify",
        action="store_true",
        help="read-only verification of lockfile integrity and any present local checkouts",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print exact blobless sparse-checkout commands without touching network or disk",
    )
    mode.add_argument(
        "--pin-heads",
        action="store_true",
        help="resolve live 40-hex HEAD commit SHAs via git ls-remote and update SOURCES.lock.json atomically",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="fetch every default-enabled pinned repository (or all allowed entries in --tier)",
    )
    parser.add_argument(
        "--project",
        help="single lockfile entry ID (e.g. C1-01) for fetching, dry-run, listing, or verification",
    )
    parser.add_argument(
        "--ids",
        action="append",
        help="comma-separated lockfile entry IDs (e.g. C1-01,C1-02); may be repeated",
    )
    parser.add_argument(
        "--tier",
        choices=(*VALID_LICENSE_TIERS, "all"),
        help=(
            "filter by license tier (permissive, weak_copyleft, strong_copyleft, "
            "non_commercial_research, closed_api_metadata_only, all)"
        ),
    )
    parser.add_argument(
        "--allow-copyleft",
        action="store_true",
        help=(
            "explicitly opt in to fetching pinned strong_copyleft (e.g. GPL/AGPL) entries "
            "(never allows closed_api_metadata_only)"
        ),
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="explicitly opt in to fetching pinned non_commercial_research entries (never allows closed_api_metadata_only)",
    )
    parser.add_argument(
        "--report",
        nargs="?",
        const="-",
        default=None,
        help="emit structured JSON report (bare `--report` writes to stdout; `--report PATH` writes atomically to PATH)",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help="download root (default: codes/chapters/ch00/upstream/_downloads)",
    )
    args = parser.parse_args(argv)
    if not (args.list or args.verify or args.dry_run or args.pin_heads or args.all or args.project or args.ids):
        parser.error("specify one of --list, --verify, --dry-run, --pin-heads, --all, --project, or --ids")
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    args = parse_args(argv)
    lock_data, by_id, lock_errors = load_lockfile(LOCK_FILE)

    # 1. --list mode (pure read-only table)
    if args.list:
        if lock_errors:
            for err in lock_errors:
                print(f"LOCKFILE ERROR: {err}", file=sys.stderr)
            return 1
        selected, unknown = select_entries(
            by_id,
            ids_arg=args.ids,
            project_arg=args.project,
            tier_arg=args.tier,
            default_only_enabled=False,
        )
        if unknown:
            print(f"unknown repository id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        print(format_list_table(selected))
        return 0

    # 1b. --pin-heads mode (live git ls-remote HEAD resolution + atomic lockfile update)
    if args.pin_heads:
        if lock_errors:
            for err in lock_errors:
                print(f"LOCKFILE ERROR: {err}", file=sys.stderr)
            return 1
        if args.ids or args.project or args.tier:
            selected, unknown = select_entries(
                by_id,
                ids_arg=args.ids,
                project_arg=args.project,
                tier_arg=args.tier,
                default_only_enabled=False,
            )
            if unknown:
                print(f"unknown repository id(s): {', '.join(unknown)}", file=sys.stderr)
                return 2
        else:
            selected = [e for e in by_id.values() if e.get("fetch_status") == "unverified_upstream"]

        for entry in selected:
            if entry.get("license_tier") == "closed_api_metadata_only":
                print(
                    f"REFUSED: {entry.get('id')} is closed_api_metadata_only and has no public Git HEAD",
                    file=sys.stderr,
                )
                return 2

        verified_date = str(lock_data.get("commit_verified_date") or "2026-12-08")
        updated_records: list[dict[str, object]] = []
        for entry in selected:
            url = str(entry["url"])
            try:
                ls_out = run_git(["ls-remote", url, "HEAD"])
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"{entry['id']}: git ls-remote failed for {url}: {exc}", file=sys.stderr)
                return 1
            first_token = ls_out.split()[0].strip().lower() if ls_out.split() else ""
            if not FULL_GIT_SHA_RE.fullmatch(first_token):
                print(
                    f"{entry['id']}: invalid HEAD SHA from git ls-remote for {url}: {ls_out!r}",
                    file=sys.stderr,
                )
                return 1
            tier = str(entry["license_tier"])
            entry["commit_sha"] = first_token
            entry["fetch_status"] = "pinned"
            entry["fetch_enabled"] = tier in ("permissive", "weak_copyleft")
            entry["commit_verified_date"] = verified_date
            entry.pop("unverified_reason", None)
            entry_errors = validate_entry(entry)
            if entry_errors:
                for err in entry_errors:
                    print(f"VALIDATION ERROR: {err}", file=sys.stderr)
                return 1
            updated_records.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "license_tier": tier,
                    "fetch_enabled": entry["fetch_enabled"],
                    "commit_sha": first_token,
                }
            )

        repos_list = lock_data.get("repositories")
        if isinstance(repos_list, list):
            lock_data["total_repositories"] = len(repos_list)
        write_json_report(LOCK_FILE, lock_data, forbidden_roots=())
        _, _, post_errors = load_lockfile(LOCK_FILE)
        if post_errors:
            for err in post_errors:
                print(f"POST-WRITE LOCKFILE ERROR: {err}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "pinned_updated": len(updated_records),
                    "total_repositories": lock_data.get("total_repositories"),
                    "entries": updated_records,
                },
                ensure_ascii=False,
            )
        )
        return 0

    protected = (
        args.destination,
        DEFAULT_DESTINATION,
        Path(__file__).resolve().parent,
        LOCK_FILE,
        SHARED_IO_FILE,
    )
    report_path: Path | None = None
    emit_report_stdout = args.report == "-"
    if args.report and not emit_report_stdout:
        report_path = validate_report_destination(Path(args.report), forbidden_roots=protected)

    # 2. --verify mode (offline lockfile integrity + present checkout audit)
    if args.verify:
        selected, unknown = select_entries(
            by_id,
            ids_arg=args.ids,
            project_arg=args.project,
            tier_arg=args.tier,
            default_only_enabled=False,
        )
        if unknown:
            print(f"unknown repository id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2

        records: list[dict[str, object]] = []
        ok_checkout_statuses = {
            "source_verified",
            "not_fetched",
            "not_fetched_opt_in_required",
            "metadata_only",
            "unverified_upstream",
        }
        for entry in selected:
            try:
                rec = inspect_entry(entry, args.destination)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                rec = {
                    "id": entry.get("id"),
                    "name": entry.get("name"),
                    "url": entry.get("url"),
                    "license_tier": entry.get("license_tier"),
                    "fetch_status": entry.get("fetch_status"),
                    "fetch_enabled": bool(entry.get("fetch_enabled", False)),
                    "commit_sha": entry.get("commit_sha"),
                    "checkout_slug": checkout_slug(entry),
                    "checkout_status": "failed",
                    "error": str(error),
                    "execution": "not_run",
                    "dependency_validation": "not_run",
                }
                print(f"{entry.get('id')}: {error}", file=sys.stderr, flush=True)
            records.append(rec)

        payload = build_report_payload(lock_data, lock_errors, records)
        if report_path is not None:
            write_json_report(report_path, payload, forbidden_roots=protected)
        if emit_report_stdout:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            if lock_errors:
                for err in lock_errors:
                    print(f"LOCKFILE ERROR: {err}", file=sys.stderr)
            print(json.dumps(payload["summary"], ensure_ascii=False))

        all_ok = (len(lock_errors) == 0) and all(
            r.get("checkout_status") in ok_checkout_statuses for r in records
        )
        return 0 if all_ok else 1

    # All fetch / dry-run modes require a valid lockfile first.
    if lock_errors:
        for err in lock_errors:
            print(f"LOCKFILE ERROR: {err}", file=sys.stderr)
        return 1

    # Explicit tier refusal for closed_api_metadata_only
    if args.tier == "closed_api_metadata_only":
        print(
            "REFUSED: license_tier='closed_api_metadata_only' entries have no public Git repository and "
            "cannot be fetched (commercial API baselines are archived in reports/snapshots/2026-12.json).",
            file=sys.stderr,
        )
        return 2
    if args.tier == "strong_copyleft" and not args.allow_copyleft:
        print(
            "REFUSED: license_tier='strong_copyleft' (e.g. GPL/AGPL) is disabled by default; "
            "pass --allow-copyleft to acknowledge strong copyleft share-alike obligations.",
            file=sys.stderr,
        )
        return 2
    if args.tier == "non_commercial_research" and not args.allow_non_commercial:
        print(
            "REFUSED: license_tier='non_commercial_research' is disabled by default; "
            "pass --allow-non-commercial to acknowledge four-layer NC/gated/restricted terms.",
            file=sys.stderr,
        )
        return 2

    explicit_selection = bool(args.ids or args.project)
    selected, unknown = select_entries(
        by_id,
        ids_arg=args.ids,
        project_arg=args.project,
        tier_arg=args.tier,
        default_only_enabled=not explicit_selection and args.tier is None,
    )
    if unknown:
        print(f"unknown repository id(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    # 3. --dry-run mode (zero network, zero disk writes)
    if args.dry_run:
        planned = 0
        skipped: list[str] = []
        refused: list[str] = []
        print(
            f"# Dry-run sparse-checkout plan ({len(OMITTED_EXTENSIONS) + 1} binary/weight/media exclusions, "
            f"GIT_LFS_SKIP_SMUDGE=1, destination={args.destination})"
        )
        for entry in selected:
            reason = check_fetch_policy(
                entry,
                allow_non_commercial=args.allow_non_commercial,
                allow_copyleft=args.allow_copyleft,
            )
            if reason is not None:
                if explicit_selection:
                    refused.append(reason)
                    print(f"# {reason}", file=sys.stderr)
                else:
                    skipped.append(reason)
                    print(f"# SKIP {reason}")
                continue
            planned += 1
            print(f"\n# [{entry['id']}] {entry['name']} ({entry['license_tier']}, commit={entry['commit_sha']})")
            for cmd in dry_run_commands(entry, args.destination):
                print(cmd)
        print(f"\n# Dry-run summary: planned={planned} skipped={len(skipped)} refused={len(refused)}")
        return 1 if refused else 0

    # 4. Actual fetch mode (--all / --project / --ids)
    records = []
    for entry in selected:
        try:
            rec = fetch_entry(
                entry,
                args.destination,
                allow_non_commercial=args.allow_non_commercial,
                allow_copyleft=args.allow_copyleft,
            )
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            rec = {
                "id": entry["id"],
                "name": entry["name"],
                "url": entry["url"],
                "license_tier": entry["license_tier"],
                "fetch_status": entry["fetch_status"],
                "fetch_enabled": bool(entry["fetch_enabled"]),
                "commit_sha": entry.get("commit_sha"),
                "checkout_slug": checkout_slug(entry),
                "checkout_status": "failed",
                "error": str(error),
                "execution": "not_run",
                "dependency_validation": "not_run",
            }
            print(f"{entry['id']}: {error}", file=sys.stderr, flush=True)
        records.append(rec)

    payload = build_report_payload(lock_data, lock_errors, records)
    if report_path is not None:
        write_json_report(report_path, payload, forbidden_roots=protected)
    if emit_report_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0 if all(r.get("checkout_status") == "source_verified" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
