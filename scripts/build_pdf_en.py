#!/usr/bin/env python3
"""Manifest-driven English A4 tagged PDF monograph builder (dist/omni-lm-tutorial-en.pdf).

Uses offline MathJax 3.2.2 SVG + SRE 4.0.6 MathSpeak + Chrome --export-tagged-pdf
+ lossless Form XObject glyph deduplication and ISO 32000-1 /ObjStm compression.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-07
    .venv/bin/python scripts/build_pdf_en.py --html-only --build-date 2026-12-07
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re
import sys

from pypdf import PdfReader, PdfWriter
from pypdf.generic import Fit, NameObject, TextStringObject

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    render_markdown,
    validate_url_schemes,
)
from scripts.build_pdf import (
    HEADING_HTML_RE,
    INLINE_LAYOUT_SCRIPT,
    NUM_PREFIX_RE,
    OUT,
    PDF_CSS,
    PDF_MATH_SCRIPT,
    _instrument_math_sources,
    _rewrite_pdf_links,
    _strip_tags,
    check_mathjax_assets,
    print_pdf_with_chrome,
)
from scripts.manifest_utils import authored_chapters, load_manifest
from scripts.pdf_input_identity import (
    PDFInputIdentity,
    verify_canonical_html_input,
)
from scripts.pdf_optimize import write_pdf_with_object_streams

SRC_EN = ROOT / "chapters_en"

PDF_EN_EXTRA_CSS = """
body {
  font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif;
  font-size: 15.5px;
  line-height: 1.62;
}
code, pre {
  font-family: Menlo, Monaco, Consolas, "DejaVu Sans Mono", monospace;
}
mjx-container[jax="SVG"] svg text {
  font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif !important;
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
    chapters = authored_chapters(cfg)
    ch_id_by_file = {ch["file"]: f"ch-{ch['id']}" for ch in chapters}
    digest = pdf_en_source_digest(cfg)

    math_sources: list[dict] = []
    outline: list[dict] = []
    chapter_blocks: list[str] = []

    for ch in chapters:
        ch_anchor = f"ch-{ch['id']}"
        raw_md = (SRC_EN / ch["file"]).read_text(encoding="utf-8")
        body_html = render_markdown(raw_md)
        body_html = _rewrite_pdf_links(body_html, ch_id_by_file)

        seen: Counter = Counter()
        h2_children: list[dict] = []
        current_h2: dict | None = None

        def assign_h(match: re.Match) -> str:
            nonlocal current_h2
            level = int(match.group(1))
            inner = match.group(2)
            plain = _strip_tags(inner)
            if level == 1:
                return f'<h1 id="{ch_anchor}">{inner}</h1>'
            m = NUM_PREFIX_RE.match(plain)
            base = f"{ch_anchor}-sec-" + m.group(1).replace(".", "-") if m else f"{ch_anchor}-h{level}-{len(seen)}"
            seen[base] += 1
            hid = base if seen[base] == 1 else f"{base}-{seen[base]}"
            if level == 2:
                node = {"id": hid, "title": plain, "children": []}
                h2_children.append(node)
                current_h2 = node
            elif level == 3 and current_h2 is not None:
                current_h2["children"].append({"id": hid, "title": plain})
            return f'<h{level} id="{hid}">{inner}</h{level}>'

        body_html = HEADING_HTML_RE.sub(assign_h, body_html)
        body_html = _instrument_math_sources(body_html, ch["id"], math_sources)
        outline.append({"id": ch_anchor, "title": ch["title_en"], "children": h2_children})
        chapter_blocks.append(f'<section class="chap" data-chapter-id="{ch["id"]}">\n{body_html}\n</section>')

    toc_lines = ['<section class="toc-page"><h2>Table of Contents</h2><ul class="toc-list">']
    for item in outline:
        toc_lines.append(f'<li><a href="#{item["id"]}"><strong>{escape(item["title"])}</strong></a></li>')
        for sec in item["children"]:
            toc_lines.append(f'<li class="toc-l2"><a href="#{sec["id"]}">{escape(sec["title"])}</a></li>')
            for sub in sec["children"]:
                toc_lines.append(f'<li class="toc-l3"><a href="#{sub["id"]}">{escape(sub["title"])}</a></li>')
    toc_lines.append("</ul></section>")
    toc_html = _instrument_math_sources("".join(toc_lines), "toc", math_sources)

    pdf_math_js = PDF_MATH_SCRIPT.read_text(encoding="utf-8")
    inline_js = INLINE_LAYOUT_SCRIPT.read_text(encoding="utf-8")
    sources_json = json.dumps(math_sources, ensure_ascii=False)
    end_banner = "— End of Monograph —"

    html = f"""<!doctype html>
<html lang="en" data-tutorial-print-layout="a4">
<head>
<meta charset="utf-8">
<meta name="tutorial-source-digest" content="{digest}">
<meta name="tutorial-build-date" content="{build_date}">
<title>{escape(cfg["title_en"])}</title>
<style>{PDF_CSS}\n{PDF_EN_EXTRA_CSS}</style>
<script id="pdf-math-sources" type="application/json">{sources_json}</script>
<script>{inline_js}</script>
<script>{pdf_math_js}</script>
<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>
</head>
<body>
<section class="cover">
  <p class="cover-kicker">OPEN-SOURCE MONOGRAPH &amp; ZERO-GPU LAB</p>
  <h1>{escape(cfg["title_en"])}</h1>
  <p class="cover-sub">{escape(cfg["title_zh"])}</p>
  <div class="cover-meta">
    <div>Edition: <strong>{escape(cfg["phase"])}</strong> ({len(chapters)} chapters + 7 Layer-2 source handbooks + 6 zero-install browser labs)</div>
    <div>Build Date: {escape(build_date)} · Source Digest: <code>{digest}</code></div>
    <div>License: Code MIT | Prose &amp; Figures CC BY-NC-SA 4.0</div>
  </div>
</section>
{toc_html}
{"".join(chapter_blocks)}
<p class="end-mark">{end_banner}</p>
</body>
</html>
"""
    validate_url_schemes(html)
    return html, outline


def add_bookmarks_and_metadata_en(
    raw_pdf: Path,
    final_pdf: Path,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
) -> int:
    reader = PdfReader(str(raw_pdf))
    omni_math_count = 0
    visited_ids: set[int] = set()

    def _count_math_alts(node):
        nonlocal omni_math_count
        if hasattr(node, "get_object"):
            node = node.get_object()
        if isinstance(node, list):
            for item in node:
                _count_math_alts(item)
            return
        if not isinstance(node, dict):
            return
        nid = id(node)
        if nid in visited_ids:
            return
        visited_ids.add(nid)
        alt = node.get("/Alt")
        if alt and str(alt).startswith("OMNI-MATH:"):
            omni_math_count += 1
        if "/K" in node:
            _count_math_alts(node["/K"])

    if "/StructTreeRoot" in reader.trailer["/Root"]:
        _count_math_alts(reader.trailer["/Root"]["/StructTreeRoot"])
    if omni_math_count < 100 and len(outline) >= 10:
        raise RuntimeError(f"Expected OMNI-MATH Alt tags in EN PDF StructTreeRoot, found only {omni_math_count}")
    print(f"Verified {omni_math_count} OMNI-MATH SVG Alt accessibility tags in EN PDF StructTreeRoot")

    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    named = reader.named_destinations

    def add_heading(title: str, anchor_id: str, parent=None):
        dest = named.get(anchor_id) or named.get("/" + anchor_id)
        if dest is None:
            raise RuntimeError(f"Missing EN PDF named destination for heading id={anchor_id!r}")
        page_num = reader.get_destination_page_number(dest)
        target = dest.dest_array
        return writer.add_outline_item(
            title, page_num, parent=parent, fit=Fit(str(target[1]), tuple(target[2:]))
        )

    count = 0
    for ch in outline:
        parent = add_heading(ch["title"], ch["id"])
        count += 1
        for sec in ch["children"]:
            sec_item = add_heading(sec["title"], sec["id"], parent=parent)
            count += 1
            for sub in sec["children"]:
                add_heading(sub["title"], sub["id"], parent=sec_item)
                count += 1

    meta = {
        "/Title": manifest["title_en"],
        "/Author": "omni-language-model-tutorial contributors",
        "/Creator": "omni-language-model-tutorial build_pdf_en.py",
        **identity.metadata(),
    }
    writer.add_metadata(meta)
    writer.root_object[NameObject("/Lang")] = TextStringObject("en-US")
    writer.pdf_header = "%PDF-1.7"
    with final_pdf.open("wb") as fh:
        opt = write_pdf_with_object_streams(writer, fh)
    print(
        f"EN PDF optimized losslessly: {opt['forms_deduplicated']} glyph forms, "
        f"{opt['images_recompressed']} images (-{opt['image_bytes_saved'] / 1024:.1f} KiB)"
    )
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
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

    tmp_pdf = OUT / f"printed-en-{os.getpid()}.pdf"
    val_pdf = OUT / f"validated-en-{os.getpid()}.pdf"
    target_pdf = OUT / manifest["pdf_filename_en"]
    try:
        print_pdf_with_chrome(combined_html, tmp_pdf)
        bm_count = add_bookmarks_and_metadata_en(tmp_pdf, val_pdf, outline, identity, manifest)
        size = val_pdf.stat().st_size
        max_bytes = int(manifest["pdf_max_bytes"])
        if size >= max_bytes:
            raise RuntimeError(f"EN PDF size {size} exceeds budget {max_bytes}")
        os.replace(val_pdf, target_pdf)
        pages = len(PdfReader(str(target_pdf)).pages)
        print(
            f"Built {target_pdf.relative_to(ROOT)}: {pages} pages, {bm_count} bookmarks, "
            f"{size / 1024:.1f} KiB, digest={identity.source_digest}, date={build_date}"
        )
    finally:
        tmp_pdf.unlink(missing_ok=True)
        val_pdf.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
