#!/usr/bin/env python3
"""Manifest-driven English A4 tagged PDF hardcover builder (3-volume, 9-volume v3, 12-volume v4, and legacy).

Uses offline MathJax 3.2.2 SVG + SRE 4.0.6 MathSpeak + Chrome --export-tagged-pdf
+ PDF/UA accessibility post-processing (/Formula, /ActualText, /LBody, /RoleMap, XMP)
+ lossless Form XObject glyph deduplication, PNG Up image recompression, and /ObjStm streams.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --volume vol0 --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --html-only --build-date 2026-12-25
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_pdf import (
    DEFAULT_PDF_VOLUME,
    NINE_VOLUME_KEYS,
    OUT,
    THREE_VOLUME_KEYS,
    VOLUME_CHOICES,
    _EN_FIGURE_PATH_RE,
    _build_single_volume,
    _resolve_build_date,
    _resolve_volume_min_pages,
    active_or_default_volume_keys,
    build_combined_html_for_edition,
    check_mathjax_assets,
    normalize_pdf_volume,
    pdf_source_digest,
    rewrite_en_figure_srcs,
    update_pdf_manifest_entry,
)
from scripts.manifest_utils import active_volume_keys, load_manifest, volume_pdf_gates

SRC_EN = ROOT / "chapters_en"
EN_FIGURE_REWRITE_RE = re.compile(r"(?<!papers/)\.\./figures/(?!papers/)")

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


def rewrite_en_figure_path(raw: str) -> str:
    """Rewrite authored ../figures/ paths to ../figures_en/ while never touching shared ../figures/papers/."""
    return EN_FIGURE_REWRITE_RE.sub("../figures_en/", raw)


def pdf_en_source_digest(
    manifest: dict | None = None,
    *,
    root: Path = ROOT,
    volume: str = DEFAULT_PDF_VOLUME,
) -> str:
    cfg = manifest if manifest is not None else load_manifest(root)
    vol = normalize_pdf_volume(volume, cfg)
    return pdf_source_digest(cfg, root=root, volume=vol, english=True)


def build_combined_html_en(
    build_date: str,
    manifest: dict | None = None,
    *,
    volume: str = DEFAULT_PDF_VOLUME,
) -> tuple[str, list[dict]]:
    cfg = manifest or load_manifest()
    vol = normalize_pdf_volume(volume, cfg)
    digest = pdf_en_source_digest(cfg, volume=vol)
    return build_combined_html_for_edition(
        build_date,
        cfg,
        english=True,
        digest=digest,
        extra_css=PDF_EN_EXTRA_CSS,
        volume=vol,
    )


def main(argv: list[str] | None = None) -> int:
    manifest = load_manifest()
    active_keys = active_or_default_volume_keys(manifest)
    dynamic_choices = tuple(dict.fromkeys([*VOLUME_CHOICES, *active_keys]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument(
        "--volume",
        choices=dynamic_choices,
        default=None,
        help="Target hardcover volume (all|vol0..vol11|v3 9-vol or v4 12-vol keys|legacy v2 keys|legacy)",
    )
    parser.add_argument("--fast", action="store_true",
                        help="Draft build: skip PDF/UA tagging, verification and lossless optimization; writes dist/draft-en.pdf")
    parser.add_argument("--skip-if-unchanged", action="store_true",
                        help="Skip rebuilding when the target PDF matches /SourceDigest and /HTMLInputSHA256 (or dist/.build-cache-en.json in --fast mode)")
    parser.add_argument("--stage-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    check_mathjax_assets()
    build_date = _resolve_build_date(args)
    OUT.mkdir(parents=True, exist_ok=True)

    raw_vol = args.volume if args.volume is not None else active_keys[0]
    volumes = list(active_keys) if raw_vol == "all" else [normalize_pdf_volume(raw_vol, manifest)]
    for vol in volumes:
        min_p = _resolve_volume_min_pages(manifest, vol, args.min_pages, len(volumes))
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
