#!/usr/bin/env python3
"""Detect wrapped preformatted lines in the compiled PDFs.

A <pre> line that exceeds the A4 text column is wrapped by the browser. The
typical fingerprint in the extracted text is a stray fragment made only of
rule characters (``======``) directly under a full-width rule line. The check
is read-only and prints every suspicious page so it can be inspected as a PNG.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RULE_ONLY = re.compile(r"^[\s=\-─━_*~]{3,}$")
VOLUMES = (
    "omni-lm-tutorial-vol1.pdf", "omni-lm-tutorial-vol2.pdf", "omni-lm-tutorial-vol3.pdf",
    "omni-lm-tutorial-en-vol1.pdf", "omni-lm-tutorial-en-vol2.pdf", "omni-lm-tutorial-en-vol3.pdf",
)


def suspicious_pages(pdf: Path) -> list[tuple[int, str, str]]:
    found: list[tuple[int, str, str]] = []
    for number, page in enumerate(PdfReader(str(pdf)).pages, 1):
        lines = [ln.rstrip() for ln in (page.extract_text() or "").splitlines()]
        for idx in range(1, len(lines)):
            prev, cur = lines[idx - 1], lines[idx]
            if not RULE_ONLY.match(cur) or RULE_ONLY.match(prev) is None:
                continue
            # A short rule fragment right below a much longer rule line = wrapped rule.
            if 3 <= len(cur.strip()) <= 20 and len(prev.strip()) >= 60:
                found.append((number, prev.strip()[:24] + "…", cur.strip()))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    total = 0
    missing = [name for name in VOLUMES if not (args.dist / name).is_file()]
    if missing:
        print(f"ERROR: missing PDF(s) under {args.dist}: {', '.join(missing)}", file=sys.stderr)
        return 2
    for name in VOLUMES:
        pages = suspicious_pages(args.dist / name)
        total += len(pages)
        print(f"{name}: {len(pages)} wrapped rule line(s)")
        for number, prev, cur in pages:
            print(f"  p.{number}: {prev}  /  {cur!r}")
    print(f"TOTAL wrapped rule lines: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
