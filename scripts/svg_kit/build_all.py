#!/usr/bin/env python3
"""Unified renderer and read-only byte-parity verifier for all 45 instructional SVGs.

Aggregates all six upstream SVG builder modules in scripts/svg_kit/:
  - render_mvp_svgs.py      (8 SVGs)
  - render_pedagogy_svgs.py (8 SVGs)
  - render_wave2_svgs.py    (8 SVGs)
  - render_wave3_svgs.py    (6 SVGs)
  - render_wave4_svgs.py    (9 SVGs)
  - render_wave5_svgs.py    (6 SVGs)

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/build_all.py          # Render all 45 SVGs into figures/svg/
    .venv/bin/python scripts/svg_kit/build_all.py --check  # Read-only in-memory byte-parity check
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Callable
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.svg_kit import (
    render_mvp_svgs,
    render_pedagogy_svgs,
    render_wave2_svgs,
    render_wave3_svgs,
    render_wave4_svgs,
    render_wave5_svgs,
)
from scripts.svg_kit.layouts import SvgCanvas, validate_svg_xml

OUT_DIR = ROOT / "figures" / "svg"

BANNED_TERMS: tuple[str, ...] = (
    "踩坑",
    "喂给",
    "硬核",
    "兜底",
    "鲁棒",
    "词元",
    "批大小",
    "倒置缩放",
)

RENDERER_MODULES: tuple[tuple[str, list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]]], ...] = (
    ("render_mvp_svgs", render_mvp_svgs.MVP_SPECS),
    ("render_pedagogy_svgs", render_pedagogy_svgs.PEDAGOGY_SPECS),
    ("render_wave2_svgs", render_wave2_svgs.WAVE2_SPECS),
    ("render_wave3_svgs", render_wave3_svgs.WAVE3_SPECS),
    ("render_wave4_svgs", render_wave4_svgs.WAVE4_SPECS),
    ("render_wave5_svgs", render_wave5_svgs.WAVE5_SPECS),
)


def _validate_rendered_svg(filename: str, svg_text: str, canvas: SvgCanvas) -> list[str]:
    failures: list[str] = []
    try:
        root = validate_svg_xml(svg_text)
    except ET.ParseError as exc:
        return [f"{filename}: XML ParseError: {exc}"]

    role = root.attrib.get("role")
    has_title = root.find("{http://www.w3.org/2000/svg}title") is not None
    if role != "img" or not has_title:
        failures.append(f"{filename}: missing role='img' or <title>")
    if "http://" in svg_text.replace("http://www.w3.org/2000/svg", "") or "https://" in svg_text:
        failures.append(f"{filename}: unexpected external URL detected")
    if "_{" in svg_text:
        failures.append(f"{filename}: raw LaTeX subscript '_{{' detected")
    for term in BANNED_TERMS:
        if re.search(re.escape(term), svg_text):
            failures.append(f"{filename}: banned colloquial term {term!r} detected")
    for issue in canvas.validate_bounds(tol=3.0):
        failures.append(f"{filename}: {issue}")
    return failures


def run(*, check: bool = False, out_dir: Path = OUT_DIR) -> int:
    seen_names: set[str] = set()
    failures: list[str] = []
    mismatches: list[str] = []
    rendered_count = 0

    if not check:
        out_dir.mkdir(parents=True, exist_ok=True)

    for module_name, specs in RENDERER_MODULES:
        for filename, builder in specs:
            if filename in seen_names:
                failures.append(f"{filename}: duplicate SVG spec registered in {module_name}")
                continue
            seen_names.add(filename)

            svg_text, canvas = builder()
            rendered_count += 1
            failures.extend(_validate_rendered_svg(filename, svg_text, canvas))

            out_path = out_dir / filename
            expected_bytes = svg_text.encode("utf-8")
            if check:
                if not out_path.is_file():
                    mismatches.append(f"{filename}: missing on disk at {out_path.relative_to(ROOT)}")
                else:
                    actual_bytes = out_path.read_bytes()
                    if actual_bytes != expected_bytes:
                        mismatches.append(
                            f"{filename}: byte mismatch (disk={len(actual_bytes)} B, rendered={len(expected_bytes)} B)"
                        )
            else:
                out_path.write_bytes(expected_bytes)

    if check and out_dir.is_dir():
        disk_names = {p.name for p in out_dir.glob("*.svg")}
        extra = sorted(disk_names - seen_names)
        if extra:
            mismatches.append(f"Unexpected extra SVG files in {out_dir.relative_to(ROOT)}: {extra}")

    if failures or mismatches:
        for msg in failures:
            print(f"[SVG-FAIL] {msg}", file=sys.stderr)
        for msg in mismatches:
            print(f"[SVG-DIFF] {msg}", file=sys.stderr)
        print(
            f"[SVG-BUILD] FAILED ({len(failures)} validation error(s), {len(mismatches)} parity mismatch(es)).",
            file=sys.stderr,
        )
        return 1

    if check:
        print(
            f"[SVG-BUILD] CHECK PASS: {rendered_count}/{rendered_count} Chinese SVGs "
            f"byte-identical to upstream builders, valid XML, 0 bounds/hygiene issues."
        )
    else:
        print(
            f"[SVG-BUILD] Rendered {rendered_count}/{rendered_count} Chinese SVGs "
            f"into {out_dir.relative_to(ROOT)} with 0 validation errors."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only mode: render all 45 SVGs in memory and verify byte parity with figures/svg/*.svg",
    )
    args = parser.parse_args(argv)
    return run(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
