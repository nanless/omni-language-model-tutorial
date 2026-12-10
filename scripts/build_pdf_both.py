#!/usr/bin/env python3
"""Build the Chinese and English PDFs concurrently.

Both editions are independent processes over the same sources, so running them at
the same time nearly halves wall-clock time compared with doing them in sequence.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-09
    .venv/bin/python scripts/build_pdf_both.py --fast --skip-if-unchanged
    .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-09 --min-pages 1200
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
if not Path(PY).exists():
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
        out = (out + "\n" + proc.stderr.strip()[-800:]).strip()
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
    target_dir = DIST_DIR if dist_dir is None else Path(dist_dir)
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
            if candidate in seen or not candidate.is_file():
                continue
            seen.add(candidate)
            candidate.unlink(missing_ok=True)
            removed.append(candidate)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-if-unchanged", action="store_true")
    args = parser.parse_args(argv)

    passthrough: list[str] = []
    if args.build_date:
        passthrough += ["--build-date", args.build_date]
    if args.min_pages != 1:
        passthrough += ["--min-pages", str(args.min_pages)]
    if args.fast:
        passthrough.append("--fast")
    if args.skip_if_unchanged:
        passthrough.append("--skip-if-unchanged")

    started = time.monotonic()
    removed: list[Path] = []
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run, "build_pdf.py", passthrough, "zh"),
                pool.submit(run, "build_pdf_en.py", passthrough, "en"),
            ]
            results = [f.result() for f in futures]
    finally:
        removed = cleanup_dist_temp_files(DIST_DIR, keep_drafts=args.fast)

    if removed:
        names = ", ".join(p.name for p in removed)
        print(f"[cleanup] removed {len(removed)} temporary dist artifact(s): {names}", flush=True)

    total = time.monotonic() - started
    failed = [r[0] for r in results if r[1] != 0]
    print(f"PARALLEL PDF BUILD {'FAILED: ' + ','.join(failed) if failed else 'OK'} in {total:.1f}s "
          f"(zh {results[0][2]:.0f}s, en {results[1][2]:.0f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
