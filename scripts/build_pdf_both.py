#!/usr/bin/env python3
"""Build the Chinese and English PDFs concurrently.

Both editions are independent processes over the same sources, so running them at
the same time nearly halves wall-clock time compared with doing them in sequence.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-14
    .venv/bin/python scripts/build_pdf_both.py --fast --skip-if-unchanged
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-14 --min-pages 1100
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-if-unchanged", action="store_true")
    args = parser.parse_args(argv)

    passthrough: list[str] = []
    if not args.build_date and not os.environ.get("SOURCE_DATE_EPOCH"):
        args.build_date = datetime.date.today().isoformat()
    if args.build_date:
        passthrough += ["--build-date", args.build_date]
    if args.min_pages != 1:
        passthrough += ["--min-pages", str(args.min_pages)]
    if args.fast:
        passthrough.append("--fast")
    if args.skip_if_unchanged:
        passthrough.append("--skip-if-unchanged")

    started = time.monotonic()
    from scripts.build_pdf import pdf_source_digest
    from scripts.build_pdf_en import pdf_en_source_digest
    from scripts.manifest_utils import load_manifest

    DIST_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST_DIR, prefix=".pair-") as temp:
        staged = Path(temp)
        if not args.fast:
            manifest = load_manifest()
            before = (pdf_source_digest(), pdf_en_source_digest())
            passthrough += ["--stage-directory", str(staged)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run, "build_pdf.py", passthrough, "zh"),
                pool.submit(run, "build_pdf_en.py", passthrough, "en"),
            ]
            results = [f.result() for f in futures]
        if not args.fast and all(result[1] == 0 for result in results):
            def verify_inputs():
                if before != (pdf_source_digest(), pdf_en_source_digest()):
                    raise RuntimeError("Publication inputs changed during bilingual build")
            publish_pair(staged, [manifest["pdf_filename_zh"], manifest["pdf_filename_en"]],
                         DIST_DIR, verify=verify_inputs)

    total = time.monotonic() - started
    failed = [r[0] for r in results if r[1] != 0]
    print(f"PARALLEL PDF BUILD {'FAILED: ' + ','.join(failed) if failed else 'OK'} in {total:.1f}s "
          f"(zh {results[0][2]:.0f}s, en {results[1][2]:.0f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
