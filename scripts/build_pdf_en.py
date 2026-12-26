#!/usr/bin/env python3
"""Manifest-driven English A4 tagged PDF hardcover builder (3-volume + legacy).

Uses offline MathJax 3.2.2 SVG + SRE 4.0.6 MathSpeak + Chrome --export-tagged-pdf
+ PDF/UA accessibility post-processing (/Formula, /ActualText, /LBody, /RoleMap, XMP)
+ lossless Form XObject glyph deduplication, PNG Up image recompression, and /ObjStm streams.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --html-only --build-date 2026-12-25
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_pdf import (
    DEFAULT_PDF_VOLUME,
    OUT,
    THREE_VOLUME_KEYS,
    VOLUME_CHOICES,
    _build_single_volume,
    _resolve_build_date,
    build_combined_html_for_edition,
    check_mathjax_assets,
    pdf_source_digest,
)
from scripts.manifest_utils import load_manifest

SRC_EN = ROOT / "chapters_en"

PDF_EN_EXTRA_CSS = """
body {
  font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-size: 15.5px;
  line-height: 1.62;
}
code, pre {
  font-family: Menlo, Monaco, Consolas, "DejaVu Sans Mono", "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", monospace;
}
mjx-container[jax="SVG"] svg text {
  font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important;
}
"""


def pdf_en_source_digest(
    manifest: dict | None = None,
    *,
    root: Path = ROOT,
    volume: str = DEFAULT_PDF_VOLUME,
) -> str:
    return pdf_source_digest(manifest, root=root, volume=volume, english=True)


def build_combined_html_en(
    build_date: str,
    manifest: dict | None = None,
    *,
    volume: str = DEFAULT_PDF_VOLUME,
) -> tuple[str, list[dict]]:
    cfg = manifest or load_manifest()
    digest = pdf_en_source_digest(cfg, volume=volume)
    return build_combined_html_for_edition(
        build_date,
        cfg,
        english=True,
        digest=digest,
        extra_css=PDF_EN_EXTRA_CSS,
        volume=volume,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument(
        "--volume",
        choices=VOLUME_CHOICES,
        default=DEFAULT_PDF_VOLUME,
        help="Target hardcover volume (vol1_core|vol2_frontiers_handbooks|vol3_workbook_reference|all|legacy)",
    )
    parser.add_argument("--fast", action="store_true",
                        help="Draft build: skip PDF/UA tagging, verification and lossless optimization; writes dist/draft-en.pdf")
    parser.add_argument("--skip-if-unchanged", action="store_true",
                        help="Skip rebuilding when the target PDF matches /SourceDigest and /HTMLInputSHA256 (or dist/.build-cache-en.json in --fast mode)")
    parser.add_argument("--stage-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    check_mathjax_assets()
    manifest = load_manifest()
    build_date = _resolve_build_date(args)
    OUT.mkdir(parents=True, exist_ok=True)

    volumes = list(THREE_VOLUME_KEYS) if args.volume == "all" else [args.volume]
    for vol in volumes:
        min_p = args.min_pages if (len(volumes) == 1 or vol == "vol1_core") else min(args.min_pages, 20)
        rc = _build_single_volume(
            args,
            manifest,
            build_date,
            volume=vol,
            english=True,
            html_builder=build_combined_html_en,
            digest_builder=pdf_en_source_digest,
            min_pages_override=min_p,
        )
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
