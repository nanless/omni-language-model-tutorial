#!/usr/bin/env python3
"""Build the Chinese and English PDFs concurrently.

Both editions are independent processes over the same sources, so running them at
the same time nearly halves wall-clock time compared with doing them in sequence.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_both.py --fast --skip-if-unchanged
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-25 --min-pages 950
"""
from __future__ import annotations

import argparse
import datetime
from contextlib import contextmanager
import os
import re
import shutil
import tempfile
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = str(ROOT / ".venv" / "bin" / "python")
try:
    if not Path(PY).exists() or not os.access(PY, os.X_OK):
        PY = sys.executable
except OSError:
    PY = sys.executable


def run(script: str, argv: list[str], label: str) -> tuple[str, int, float, str]:
    started = time.monotonic()
    proc = subprocess.run(
        [PY, str(ROOT / "scripts" / script), *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - started
    tail = (proc.stdout or "").strip().splitlines()
    out = tail[-1] if tail else ""
    if proc.returncode != 0 and proc.stderr:
        err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        non_diag = [ln for ln in err_lines if not ln.startswith("[DIAG]")]
        fatal_line = non_diag[-1] if non_diag else (err_lines[-1] if err_lines else "")
        fatal_prefix = f"FATAL: {fatal_line}\n" if fatal_line else ""
        out = (out + "\n" + fatal_prefix + proc.stderr.strip()[-800:]).strip()
    print(f"[{label}] exit={proc.returncode} {elapsed:.1f}s :: {out}", flush=True)
    return label, proc.returncode, elapsed, out


DIST_DIR = ROOT / "dist"


def cleanup_dist_temp_files(
    dist_dir: Path | None = None,
    *,
    keep_drafts: bool = False,
) -> list[Path]:
    """Remove intermediate HTML and scratch/draft PDF artifacts from ``dist/``.

    Cleans ``printed-*.pdf``, ``validated-*.pdf``, ``combined*.html``, and
    (unless ``keep_drafts=True`` for explicit ``--fast`` draft builds)
    ``draft-*.pdf``.
    """
    # Compatibility only for explicitly owned, isolated scratch directories.
    # Never glob the live publication directory, even if explicitly supplied.
    if dist_dir is None or Path(dist_dir).resolve() == DIST_DIR.resolve():
        return []
    target_dir = Path(dist_dir)
    if not target_dir.is_dir():
        return []

    patterns: list[str] = [
        "printed-*.pdf",
        "validated-*.pdf",
        "combined*.html",
    ]
    if not keep_drafts:
        patterns.insert(0, "draft-*.pdf")

    removed: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for candidate in sorted(target_dir.glob(pattern)):
            if not re.fullmatch(r"(?:printed|validated)-(?:en-)?[0-9]+\.pdf|combined(?:_en)?\.html|draft-(?:zh|en)\.pdf", candidate.name):
                continue
            if candidate in seen or not candidate.is_file():
                continue
            seen.add(candidate)
            candidate.unlink(missing_ok=True)
            removed.append(candidate)
    return removed


@contextmanager
def publication_lock(output: Path):
    """Serialize final validation and replacement only. The OS releases locks on exit."""
    # Keep the lock inode stable even when another publisher is already waiting.
    with (output / ".publication.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def publish_pair(staged: Path, names: list[str], output: Path, *, verify=None) -> None:
    with publication_lock(output):
        if verify is not None:
            verify()
        _replace_pair(staged, names, output)


def _replace_pair(staged: Path, names: list[str], output: Path) -> None:
    """Install both validated files, rolling back a failed second replacement."""
    replaced = []
    try:
        for name in names:
            target = output / name
            backup = staged / (name + ".previous")
            if target.exists():
                shutil.copy2(target, backup)
            os.replace(staged / name, target)
            replaced.append((target, backup))
    except BaseException:
        for target, backup in reversed(replaced):
            if backup.exists():
                os.replace(backup, target)
            else:
                target.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    from scripts.build_pdf import (
        DEFAULT_PDF_VOLUME,
        THREE_VOLUME_KEYS,
        VOLUME_CHOICES,
        pdf_source_digest,
        volume_pdf_filename,
        volume_sync_default_filename,
    )
    from scripts.build_pdf_en import pdf_en_source_digest
    from scripts.manifest_utils import load_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument(
        "--volume",
        choices=VOLUME_CHOICES,
        default=DEFAULT_PDF_VOLUME,
        help="Target hardcover volume (vol1_core|vol2_frontiers_handbooks|vol3_workbook_reference|all|legacy)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max concurrent Chrome/Python builder subprocesses (default: 2 for single volume, up to 4 for --volume all)",
    )
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-if-unchanged", action="store_true")
    args = parser.parse_args(argv)

    if not args.build_date and not os.environ.get("SOURCE_DATE_EPOCH"):
        args.build_date = datetime.date.today().isoformat()

    base_passthrough: list[str] = []
    if args.build_date:
        base_passthrough += ["--build-date", args.build_date]
    if args.fast:
        base_passthrough.append("--fast")
    if args.skip_if_unchanged:
        base_passthrough.append("--skip-if-unchanged")

    volumes = list(THREE_VOLUME_KEYS) if args.volume == "all" else [args.volume]
    started = time.monotonic()

    DIST_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST_DIR, prefix=".pair-") as temp:
        staged = Path(temp)
        manifest = load_manifest()
        stage_args: list[str] = []
        before_digests: list[tuple[str, str]] = []
        staged_names: list[str] = []
        if not args.fast:
            stage_args = ["--stage-directory", str(staged)]
            for vol in volumes:
                before_digests.append(
                    (
                        pdf_source_digest(manifest, volume=vol),
                        pdf_en_source_digest(manifest, volume=vol),
                    )
                )
                for is_en in (False, True):
                    primary = volume_pdf_filename(manifest, vol, english=is_en)
                    if primary not in staged_names:
                        staged_names.append(primary)
                    synced = volume_sync_default_filename(manifest, vol, english=is_en)
                    if synced and synced not in staged_names:
                        staged_names.append(synced)

        jobs: list[tuple[str, list[str], str]] = []
        for vol in volumes:
            vol_min_pages = args.min_pages if (len(volumes) == 1 or vol == "vol1_core") else min(args.min_pages, 20)
            vol_args = [*base_passthrough, "--volume", vol, *stage_args]
            if vol_min_pages != 1:
                vol_args += ["--min-pages", str(vol_min_pages)]
            jobs.append(("build_pdf.py", vol_args, f"zh:{vol}"))
            jobs.append(("build_pdf_en.py", vol_args, f"en:{vol}"))

        default_workers = min(len(jobs), 4 if len(volumes) > 1 else 2)
        max_workers = max(1, args.workers if args.workers is not None else default_workers)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(run, script, job_argv, label) for script, job_argv, label in jobs]
            results = [f.result() for f in futures]

        if not args.fast and all(result[1] == 0 for result in results):
            def verify_inputs():
                after_digests = [
                    (
                        pdf_source_digest(manifest, volume=vol),
                        pdf_en_source_digest(manifest, volume=vol),
                    )
                    for vol in volumes
                ]
                if before_digests != after_digests:
                    raise RuntimeError("Publication inputs changed during bilingual build")

            publish_pair(staged, staged_names, DIST_DIR, verify=verify_inputs)

    total = time.monotonic() - started
    failed = [r[0] for r in results if r[1] != 0]
    summary = ", ".join(f"{r[0]} {r[2]:.0f}s" for r in results)
    print(
        f"PARALLEL PDF BUILD {'FAILED: ' + ','.join(failed) if failed else 'OK'} "
        f"in {total:.1f}s ({summary})"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
