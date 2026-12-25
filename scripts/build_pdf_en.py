#!/usr/bin/env python3
"""Manifest-driven English A4 tagged PDF monograph builder (dist/omni-lm-tutorial-en.pdf).

Uses offline MathJax 3.2.2 SVG + SRE 4.0.6 MathSpeak + Chrome --export-tagged-pdf
+ PDF/UA accessibility post-processing (/Formula, /ActualText, /LBody, /RoleMap, XMP)
+ lossless Form XObject glyph deduplication, PNG Up image recompression, and /ObjStm streams.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf_en.py --html-only --build-date 2026-12-25
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_pdf import (
    INLINE_LAYOUT_SCRIPT,
    publish_edition,
    OUT,
    PDF_MATH_SCRIPT,
    build_combined_html_for_edition,
    check_mathjax_assets,
    postprocess_and_validate_pdf,
    print_pdf_with_chrome,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import (
    authored_chapters,
    edition_cutoff_date,
    load_manifest,
    pdf_manifest_digest_bytes,
)
from scripts.pdf_input_identity import (
    PDFInputIdentity,
    html_input_identity,
    require_unchanged_pdf_input,
    verify_canonical_html_input,
)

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


def pdf_en_source_digest(manifest: dict | None = None, *, root: Path = ROOT) -> str:
    base = Path(root)
    cfg = manifest if manifest is not None else load_manifest(base)
    h = hashlib.sha256()
    h.update(b"scripts/book_manifest.json\0")
    h.update(pdf_manifest_digest_bytes(cfg))
    h.update(b"\0")
    paths = [
        base / "scripts" / "build_pdf.py",
        base / "scripts" / "build_pdf_en.py",
        base / "scripts" / "shared_content_render.py",
        base / "scripts" / "build_markdown_helpers.py",
        base / "scripts" / "pdf_optimize.py",
        base / "scripts" / "pdf_input_identity.py",
        base / "scripts" / "pdf_math.js",
        base / "scripts" / "inline_layout.js",
    ]
    for ch in authored_chapters(cfg):
        paths.append(base / "chapters_en" / ch["file"])
    paths.extend(publication_assets(base, cfg, english=True))
    for p in paths:
        h.update(p.relative_to(base).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def build_combined_html_en(build_date: str, manifest: dict | None = None) -> tuple[str, list[dict]]:
    cfg = manifest or load_manifest()
    digest = pdf_en_source_digest(cfg)
    return build_combined_html_for_edition(
        build_date,
        cfg,
        english=True,
        digest=digest,
        extra_css=PDF_EN_EXTRA_CSS,
    )


def add_bookmarks_and_metadata_en(
    raw_pdf: Path,
    final_pdf: Path,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
    *,
    html_text: str,
    min_pages: int = 1,
) -> int:
    stats = postprocess_and_validate_pdf(
        raw_pdf,
        final_pdf,
        html_text=html_text,
        outline=outline,
        identity=identity,
        manifest=manifest,
        lang="en-US",
        creator_tool="scripts/build_pdf_en.py",
        expected_font_size=15.5,
        min_pages=min_pages,
    )
    return int(stats["bookmark_total"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument("--fast", action="store_true",
                        help="Draft build: skip PDF/UA tagging, verification and lossless optimization; writes dist/draft-en.pdf")
    parser.add_argument("--skip-if-unchanged", action="store_true",
                        help="Skip when the source digest matches dist/.build-cache-en.json and the target exists")
    parser.add_argument("--stage-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    check_mathjax_assets()
    manifest = load_manifest()
    if args.build_date:
        build_date = args.build_date
    elif os.environ.get("SOURCE_DATE_EPOCH"):
        build_date = datetime.datetime.fromtimestamp(
            int(os.environ["SOURCE_DATE_EPOCH"]), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%d")
    else:
        build_date = datetime.date.today().isoformat()

    OUT.mkdir(parents=True, exist_ok=True)
    html_text, outline = build_combined_html_en(build_date, manifest)
    html_bytes = html_text.encode("utf-8")
    if args.fast:
        identity = html_input_identity(html_bytes)
    else:
        identity = verify_canonical_html_input(
            html_bytes,
            lambda d: build_combined_html_en(d, manifest),
            lambda: pdf_en_source_digest(manifest),
        )

    return publish_edition(
        args, manifest, identity, html_text, outline, "en", lambda: pdf_en_source_digest(manifest)
    )


if __name__ == "__main__":
    raise SystemExit(main())
