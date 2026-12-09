#!/usr/bin/env python3
"""Manifest-driven English A4 tagged PDF monograph builder (dist/omni-lm-tutorial-en.pdf).

Uses offline MathJax 3.2.2 SVG + SRE 4.0.6 MathSpeak + Chrome --export-tagged-pdf
+ PDF/UA accessibility post-processing (/Formula, /ActualText, /LBody, /RoleMap, XMP)
+ lossless Form XObject glyph deduplication, PNG Up image recompression, and /ObjStm streams.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-08
    .venv/bin/python scripts/build_pdf_en.py --html-only --build-date 2026-12-08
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
    OUT,
    PDF_MATH_SCRIPT,
    build_combined_html_for_edition,
    check_mathjax_assets,
    postprocess_and_validate_pdf,
    print_pdf_with_chrome,
)
from scripts.manifest_utils import authored_chapters, load_manifest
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


def pdf_en_source_digest(manifest: dict | None = None) -> str:
    cfg = manifest or load_manifest()
    h = hashlib.sha256()
    paths = [
        ROOT / "scripts" / "book_manifest.json",
        ROOT / "scripts" / "build_pdf.py",
        ROOT / "scripts" / "build_pdf_en.py",
        ROOT / "scripts" / "build_markdown_helpers.py",
        ROOT / "scripts" / "pdf_optimize.py",
        ROOT / "scripts" / "pdf_input_identity.py",
        PDF_MATH_SCRIPT,
        INLINE_LAYOUT_SCRIPT,
    ]
    for ch in authored_chapters(cfg):
        paths.append(SRC_EN / ch["file"])
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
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

    combined_html = OUT / "combined_en.html"
    combined_html.write_bytes(html_bytes)
    if args.html_only:
        print(f"Wrote {combined_html.relative_to(ROOT)} (digest={identity.source_digest}, date={build_date})")
        return 0

    if args.fast:
        import json as _json
        draft_pdf = OUT / "draft-en.pdf"
        cache = OUT / ".build-cache-en.json"
        if args.skip_if_unchanged and draft_pdf.exists() and cache.exists():
            try:
                if _json.loads(cache.read_text()).get("source_digest") == identity.source_digest:
                    print(f"Skip (unchanged): {draft_pdf.relative_to(ROOT)} digest={identity.source_digest}")
                    return 0
            except Exception:
                pass
        tmp = OUT / f"printed-en-{os.getpid()}.pdf"
        t0 = datetime.datetime.now()
        try:
            print_pdf_with_chrome(combined_html, tmp)
            os.replace(tmp, draft_pdf)
        finally:
            tmp.unlink(missing_ok=True)
        cache.write_text(_json.dumps({"source_digest": identity.source_digest, "build_date": build_date}))
        secs = (datetime.datetime.now() - t0).total_seconds()
        print(f"Draft {draft_pdf.relative_to(ROOT)}: {draft_pdf.stat().st_size / 1024:.1f} KiB in {secs:.1f}s (no UA tagging)")
        return 0

    tmp_pdf = OUT / f"printed-en-{os.getpid()}.pdf"
    val_pdf = OUT / f"validated-en-{os.getpid()}.pdf"
    target_pdf = OUT / manifest["pdf_filename_en"]
    try:
        require_unchanged_pdf_input(identity, combined_html, lambda: pdf_en_source_digest(manifest))
        print_pdf_with_chrome(combined_html, tmp_pdf)
        require_unchanged_pdf_input(identity, combined_html, lambda: pdf_en_source_digest(manifest))
        stats = postprocess_and_validate_pdf(
            tmp_pdf,
            val_pdf,
            html_text=html_text,
            outline=outline,
            identity=identity,
            manifest=manifest,
            lang="en-US",
            creator_tool="scripts/build_pdf_en.py",
            expected_font_size=15.5,
            min_pages=args.min_pages,
        )
        require_unchanged_pdf_input(identity, combined_html, lambda: pdf_en_source_digest(manifest))
        os.replace(val_pdf, target_pdf)
        print(
            f"Built {target_pdf.relative_to(ROOT)}: {stats['pages']['pages']} pages, "
            f"{stats['bookmark_total']} bookmarks, {stats['final_bytes'] / 1024:.1f} KiB, "
            f"digest={identity.source_digest}, date={build_date}"
        )
    finally:
        tmp_pdf.unlink(missing_ok=True)
        val_pdf.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
