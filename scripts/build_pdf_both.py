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
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(run, "build_pdf.py", passthrough, "zh"),
            pool.submit(run, "build_pdf_en.py", passthrough, "en"),
        ]
        results = [f.result() for f in futures]

    total = time.monotonic() - started
    failed = [r[0] for r in results if r[1] != 0]
    print(f"PARALLEL PDF BUILD {'FAILED: ' + ','.join(failed) if failed else 'OK'} in {total:.1f}s "
          f"(zh {results[0][2]:.0f}s, en {results[1][2]:.0f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
