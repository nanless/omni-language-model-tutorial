#!/usr/bin/env python3
"""Manifest-driven A4 tagged PDF monograph builder using offline MathJax 3.2.2 SVG + Chrome + pypdf.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf.py --build-date 2026-12-08
    .venv/bin/python scripts/build_pdf.py --html-only --build-date 2026-12-08
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import html as html_lib
from html import escape, unescape
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from urllib.parse import urlsplit
from xml.sax.saxutils import escape as xml_escape

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    ContentStream,
    DecodedStreamObject,
    DictionaryObject,
    Fit,
    NameObject,
    NullObject,
    TextStringObject,
    read_object,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    HTML_TAG_RE,
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    protect_code,
    restore_code,
    shield_math,
    unshield_math,
    validate_url_schemes,
)
from scripts.build_site import (
    ALT_SUBFIG_EN_RE,
    ALT_SUBFIG_ZH_RE,
    EXERCISE_H4_RE,
    FIG_NUM_IN_SRC_RE,
    ID_ATTR_RE,
    IMG_ALT_RE,
    IMG_SRC_RE,
    STANDALONE_IMG_P_RE,
    anchor_numbered_equations,
    enhance_details,
    link_equation_references,
    link_figure_references,
    render_markdown,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import authored_chapters, authored_research, load_manifest
from scripts.pdf_input_identity import (
    PDFInputIdentity,
    html_input_identity,
    require_unchanged_pdf_input,
    verify_canonical_html_input,
)
from scripts.pdf_optimize import (
    compress_pdf_page_streams_losslessly,
    deduplicate_pdf_vector_glyphs,
    pdf_content_bytes_losslessly,
    preserve_pdf_float_values,
    recompress_pdf_images_losslessly,
    write_pdf_with_object_streams,
)

SRC = ROOT / "chapters"
OUT = ROOT / "dist"
MATHJAX_DIR = ROOT / "scripts" / "vendor" / "mathjax-3.2.2"
MATHJAX_SCRIPT = MATHJAX_DIR / "tex-svg.js"
PDF_MATH_SCRIPT = ROOT / "scripts" / "pdf_math.js"
INLINE_LAYOUT_SCRIPT = ROOT / "scripts" / "inline_layout.js"
MATHJAX_FONT_DIR = MATHJAX_DIR / "output" / "chtml" / "fonts" / "woff-v2"
MATHJAX_METRICS_FONT = MATHJAX_FONT_DIR / "MathJax_Math-Regular.woff"

REPO_BLOB_BASE = "https://github.com/nanless/omni-language-model-tutorial/blob/main/"
PUBLISHED_PAGES_BASE = "https://nanless.github.io/omni-language-model-tutorial/"

MATHJAX_SHA256 = {
    "tex-svg.js": "d4295dc33744836935c1399feece5159577b34c5c8ffb9f1c6324cd82e03a882",
    "input/tex/extensions/boldsymbol.js": "d6771fee0772db2657796c8d0e20e1878bb3237f6d3ed1e828e1834a4ff743ca",
    "a11y/sre.js": "a41dc487037b75d6dae75677e36fe2f03d1d2684f232d96f0422a11b35051660",
    "sre/mathmaps/base.json": "83311887b069476a6a4d0c6afe7f8e55075c85b44b029588739c0d835fc912b8",
    "sre/mathmaps/en.json": "19d9b309dc0d25d2bde2d3130bd3772b6d7c3f8316ebbd85306bef55ac89b2a7",
    "SRE-LICENSE": "0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594",
    "output/chtml/fonts/woff-v2/MathJax_Math-Regular.woff": "c01d3321e89b403c4b811aa153c4e618eda3421f92d8a072a02c8d190782a191",
}

PDF_CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
@font-face {
  font-family: "OMNI TeX Metrics";
  src: url("../scripts/vendor/mathjax-3.2.2/output/chtml/fonts/woff-v2/MathJax_Math-Regular.woff") format("woff");
  font-weight: normal;
  font-style: normal;
}
span[data-pdf-math-id], mjx-container[jax="SVG"] {
  font-family: "OMNI TeX Metrics"; font-weight: normal; font-style: normal; font-synthesis: none;
}
* { box-sizing: border-box; }
html { margin: 0; padding: 0; background: #fff; }
body {
  margin: 0 auto; padding: 0; max-width: 180mm; background: #fff; color: #1C1E21;
  font-family: "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-variant-ligatures: none; font-size: 16px; line-height: 1.72;
}
.cover {
  page-break-after: always; padding: 24mm 6mm 10mm; border-top: 4px solid #1F5A92;
}
.cover-kicker { color: #B84A2E; font-weight: 700; font-size: 11pt; letter-spacing: .08em; margin: 0 0 8mm; }
.cover h1 { font-size: 24pt; line-height: 1.28; margin: 0 0 6mm; color: #121518; border: none; padding: 0; }
.cover-sub { font-size: 12pt; color: #5A554D; margin: 0 0 14mm; }
.cover-meta { font-size: 10pt; color: #3D3A35; border-top: 1px solid #DDD7CB; padding-top: 6mm; line-height: 1.8; }
.toc-page { page-break-after: always; }
.toc-page h2 { font-size: 16pt; border-bottom: 1.5px solid #1F5A92; padding-bottom: 3mm; margin: 0 0 5mm; }
.toc-list { list-style: none; padding: 0; margin: 0; font-size: 10pt; line-height: 1.72; }
.toc-list a { color: #1C1E21; text-decoration: none; }
.toc-l1 { break-after: avoid; page-break-after: avoid; }
.toc-l2 { padding-left: 14pt; color: #4A4640; font-size: 9.4pt; }
.toc-l3 { padding-left: 28pt; color: #6B655D; font-size: 8.8pt; }
.chap { page-break-before: always; }
.chap:first-of-type { page-break-before: auto; }
h1 { font-size: 24px; line-height: 1.28; margin: 0 0 12px; color: #121518; border-top: 2.5px solid #1F5A92; border-bottom: 1.5px solid #262A30; padding: 8px 0 6px; break-after: avoid; }
h2 { font-size: 19.5px; margin: 24px 0 10px; color: #16191D; border-left: 3.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; padding: 1px 0 5px 10px; break-after: avoid; }
h3 { font-size: 17px; margin: 20px 0 8px; color: #1F5A92; break-after: avoid; }
h4 { font-size: 15.5px; margin: 16px 0 6px; color: #2D333B; border-left: 2.5px solid #B84A2E; padding-left: 8px; break-after: avoid; }
p { margin: 0 0 0.96em; orphans: 3; widows: 3; }
ul, ol { margin: 0.45em 0 1em; padding-left: 1.55em; }
li { margin: 0.24em 0; }
ol.tutorial-bib-list, ul.tutorial-bib-list { font-size: 0.89em; line-height: 1.40; }
ol.tutorial-bib-list li, ul.tutorial-bib-list li { margin: 0.08em 0; orphans: 3; widows: 3; }
/* Per-chapter bibliography fine-fit for isolated 2–4 line chapter-end tails (scoped by lang & chapter). */
html[lang="zh-CN"] section.chap[data-chapter-id="ch02"] .tutorial-bib-list,
html[lang="zh-CN"] section.chap[data-chapter-id="ch16"] .tutorial-bib-list,
html[lang="zh-CN"] section.chap[data-chapter-id="ch18"] .tutorial-bib-list,
html[lang="en"] section.chap[data-chapter-id="ch10"] .tutorial-bib-list {
  font-size: 0.84em; line-height: 1.32;
}
html[lang="zh-CN"] section.chap[data-chapter-id="ch02"] .tutorial-bib-list li,
html[lang="zh-CN"] section.chap[data-chapter-id="ch16"] .tutorial-bib-list li,
html[lang="zh-CN"] section.chap[data-chapter-id="ch18"] .tutorial-bib-list li,
html[lang="en"] section.chap[data-chapter-id="ch10"] .tutorial-bib-list li {
  margin: 0.03em 0;
}
a { color: #1F5A92; text-decoration: none; overflow-wrap: anywhere; }
a[href^="#e"], a[href*="-eq-"], a[href^="#eq-"], a.eq-ref { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
blockquote { margin: 12px 0; padding: 8px 12px; background: #F5F7F5; border-left: 3.5px solid #237263; break-inside: auto; }
figure, .callout, .metric-box { break-inside: avoid; }
pre { background: #F4F1EA; border: 1px solid #DDD7CB; border-radius: 3px; margin: 0.65em 0; padding: 8px 11px; font-size: 12.5px; line-height: 1.48; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; break-inside: auto; }
code { font-family: Menlo, Monaco, Consolas, "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", monospace; font-variant-ligatures: none; font-size: 0.86em; background: #F4F1EA; padding: 1px 4px; border-radius: 2px; overflow-wrap: anywhere; word-break: break-word; }
code.tutorial-ex-id, .tutorial-nowrap-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
pre code { background: none; padding: 0; font-size: 1em; }
table { width: 100%; max-width: 100%; border-collapse: collapse; margin: 0.65em 0; font-size: 12.5px; border-top: 1.4px solid #262A30; border-bottom: 1.4px solid #262A30; table-layout: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { font-size: inherit; padding: 5px 7px; border-bottom: 0.6px solid #E2DDD2; text-align: left; vertical-align: top; word-break: normal; overflow-wrap: break-word; }
td code, th code { font-size: 0.90em; }
td code, th code, td a, th a { overflow-wrap: break-word; word-break: normal; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; word-break: keep-all; overflow-wrap: normal; }
img { max-width: 100%; max-height: 220mm; height: auto; display: block; margin: 12px auto; object-fit: contain; }
mjx-container { font-size: 100% !important; max-width: 100%; min-width: 0 !important; break-inside: avoid; page-break-inside: avoid; }
mjx-container[jax="SVG"][display="true"] { display: block !important; width: 100%; max-width: 100%; min-width: 0 !important; text-align: center; padding: 4px 0; box-sizing: border-box; }
mjx-container[jax="SVG"][display="true"] svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"]:not([display="true"]) { display: inline-block; max-width: 100%; min-width: 0 !important; padding-block: 1px; }
mjx-container[jax="SVG"]:not([display="true"]) svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"] svg text { font-family: "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important; }
body mjx-assistive-mml { width: 1px !important; max-width: 1px !important; min-width: 0 !important; height: 1px !important; overflow: hidden !important; }
td mjx-container[jax="SVG"], th mjx-container[jax="SVG"] { max-width: 100%; overflow: visible; }
td mjx-container[jax="SVG"] svg, th mjx-container[jax="SVG"] svg { max-width: 100%; height: auto; }
.pdf-table-header-math { display: inline-block; max-width: 100%; height: auto; margin: 0; padding: 0; border: 0; background: none; }
.anchor-alias { position: relative; display: inline-block; width: 0; height: 0; overflow: hidden; pointer-events: none; }
.pdf-anchor-references { position: absolute; top: -10000px; left: -10000px; font-size: 1px; line-height: 1px; color: transparent; pointer-events: none; }
.pdf-anchor-references a { color: transparent; }
.tutorial-math-tail { display: inline-block; white-space: nowrap; overflow-wrap: normal; vertical-align: baseline; overflow: visible; }
.tutorial-math-tail mjx-assistive-mml { max-width: 1px !important; min-width: 0 !important; white-space: normal; }
.tutorial-table-label { white-space: nowrap; overflow-wrap: normal; }
.tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; font-family: Menlo, Monaco, Consolas, monospace; font-size: .92em; color: #B84A2E; }
a .tutorial-exercise-id { color: inherit; }
td a .tutorial-exercise-id, th a .tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
.toc-list .tutorial-exercise-id { color: inherit; font-size: inherit; font-family: inherit; }
h3.tutorial-worked-heading { background: #FAF8F3; border-top: 1.5px solid #237263; border-bottom: 1px solid #E2DDD2; border-left: 3.5px solid #237263; color: #1A574B; padding: 5px 11px; border-radius: 2px; }
h3.tutorial-exercise-heading, h4.tutorial-exercise-heading { background: #F5F2EB; border-top: 1.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; border-left: 4px solid #1F5A92; color: #14171A; padding: 6px 12px; border-radius: 2px; }
p.tutorial-exercise-lead { background: #F5F2EB; border-top: 1.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; border-left: 4px solid #1F5A92; padding: 8px 12px; border-radius: 2px; }
.tutorial-exercise-card { background: #FAF8F3; border: 1px solid #E0DBD0; border-left: 3.5px solid #1F5A92; border-radius: 3px; padding: 9px 13px; }
.tutorial-exercise-card > :first-child { margin-top: 0; }
.tutorial-exercise-card > :last-child { margin-bottom: 0; }
.tutorial-problem-box { margin: 8px 0 10px; padding: 7px 11px; border-left: 3px solid #1F5A92; background: #F7FAFC; border-radius: 0 3px 3px 0; break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
.tutorial-problem-box > :first-child { margin-top: 0; }
.tutorial-problem-box > :last-child { margin-bottom: 0; }
.tutorial-problem-box > p.tutorial-problem-lead { border-left: none; padding-left: 0; background: none; }
.tutorial-solution-box { margin: 8px 0 14px; padding: 7px 11px; border-left: 3.5px solid #237263; background: #F3F6F4; border-radius: 0 3px 3px 0; break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
.tutorial-solution-box > :first-child { margin-top: 0; }
.tutorial-solution-box > :last-child { margin-bottom: 0; }
.tutorial-solution-box > p.tutorial-solution-lead { border-left: none; padding: 0; background: none; }
details.tutorial-disclosure,
.tutorial-hint-box {
  margin: 8px 0 12px; padding: 7px 11px;
  border: 0.75px solid #DDD7CB; border-left: 3.5px solid #1F5A92;
  background: #FAF8F3; border-radius: 0 3px 3px 0;
  break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3;
}
details.tutorial-hint,
.tutorial-hint-box {
  border-color: #E7D7B9; border-left: 3.5px solid #B87324; background: #FDF8EE;
}
details.tutorial-solution,
details.tutorial-solution-box {
  margin: 8px 0 14px; padding: 7px 11px;
  border: 0.75px solid #CFE0DA; border-left: 3.5px solid #237263;
  background: #F3F6F4; border-radius: 0 3px 3px 0;
  break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3;
}
details > summary {
  display: block; list-style: none; font-weight: 700; font-size: 0.96em; line-height: 1.45;
  margin: 0 0 6px; padding: 0 0 4px;
  border-bottom: 0.75px solid rgba(28, 30, 33, 0.10);
  color: #184775;
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
details > summary::-webkit-details-marker { display: none; }
details > summary::marker { content: ""; }
details.tutorial-hint > summary,
.tutorial-hint-box > summary { color: #7A4B0C; border-bottom-color: rgba(184, 115, 36, 0.22); }
details.tutorial-solution > summary,
details.tutorial-solution-box > summary { color: #1D5E51; border-bottom-color: rgba(35, 114, 99, 0.22); }
details > summary + * { margin-top: 0; }
details > :last-child { margin-bottom: 0; }
details.tutorial-disclosure > p.tutorial-solution-lead,
details.tutorial-disclosure > p.tutorial-problem-lead { border-left: none; padding: 0; background: none; }
.tutorial-disclosure-toolbar { display: none !important; }
p.tutorial-solution-lead { background: #F3F6F4; border-left: 3.5px solid #237263; padding: 6px 11px; border-radius: 0 3px 3px 0; }
p.tutorial-solution-lead > strong:first-child { color: #1D5E51; }
p.tutorial-problem-lead { border-left: 2.5px solid #1F5A92; padding-left: 10px; }
p.tutorial-problem-lead > strong:first-child { color: #1F5A92; }
p.tutorial-solution-lead,
p.tutorial-problem-lead,
p.tutorial-short-lead,
details > summary,
.tutorial-problem-box > p:first-child:not(:last-child),
.tutorial-solution-box > p:first-child:not(:last-child),
blockquote > p:first-child:not(:last-child) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
p:has(+ pre),
.tutorial-solution-box > p:has(+ table),
.tutorial-problem-box > p:has(+ table),
details > p:has(+ table),
details > p:has(+ ol),
details > p:has(+ ul),
blockquote > p:has(+ ol),
blockquote > p:has(+ ul),
blockquote > p:has(+ table) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
.tutorial-problem-box > p.tutorial-problem-lead:last-child,
.tutorial-solution-box > p.tutorial-solution-lead:last-child,
details.tutorial-disclosure > p.tutorial-solution-lead:last-child { break-after: auto; page-break-after: auto; }
.book-ending { break-inside: avoid; page-break-inside: avoid; }
.book-end-list { margin-top: 0; }
.book-end, .end-mark { margin-top: 16px; margin-bottom: 4px; text-align: center; font-weight: 700; color: #5A554D; border-top: 1px solid #DDD7CB; padding-top: 8px; break-before: avoid; page-break-before: avoid; }
@media print {
  body { max-width: none; margin: 0; padding: 0; }
  h1, h2, h3, h4 { break-after: avoid; break-inside: avoid; page-break-inside: avoid; }
  details > summary { break-after: avoid; page-break-after: avoid; break-inside: avoid; page-break-inside: avoid; }
  .chap p.tutorial-anchor-only { margin: 0; break-after: avoid; page-break-after: avoid; }
  .chap p.tutorial-short-lead, p.tutorial-exercise-lead,
  p.tutorial-solution-lead, p.tutorial-problem-lead, p.tutorial-short-lead,
  .tutorial-problem-box > p:first-child:not(:last-child),
  .tutorial-solution-box > p:first-child:not(:last-child),
  blockquote > p:first-child:not(:last-child) {
    break-inside: avoid; page-break-inside: avoid;
    break-after: avoid; page-break-after: avoid;
  }
  p:has(+ pre),
.tutorial-solution-box > p:has(+ table),
.tutorial-problem-box > p:has(+ table),
details > p:has(+ table),
details > p:has(+ ol),
details > p:has(+ ul),
blockquote > p:has(+ ol),
blockquote > p:has(+ ul),
blockquote > p:has(+ table) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
  .tutorial-problem-box > p.tutorial-problem-lead:last-child,
  .tutorial-solution-box > p.tutorial-solution-lead:last-child,
  details.tutorial-disclosure > p.tutorial-solution-lead:last-child { break-after: auto; page-break-after: auto; }
  .tutorial-problem-box, .tutorial-solution-box, .tutorial-hint-box, details { orphans: 3; widows: 3; break-inside: auto; page-break-inside: auto; }
  .cover, .cover *, h1, h2, h3, h4, th, td, code, pre, blockquote,
  .tutorial-exercise-id, .tutorial-exercise-lead, .tutorial-exercise-card,
  .tutorial-problem-box, .tutorial-solution-box, .tutorial-solution-lead,
  .tutorial-hint-box, details, details > summary {
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }
}
"""

HEADING_HTML_RE = re.compile(r"<h([1-4])(\b[^>]*)>(.*?)</h\1>", re.S)
HEADING_ANY_HTML_RE = re.compile(r"<h([1-6])(\b[^>]*)>(.*?)</h\1>", re.S | re.I)
NUM_PREFIX_RE = re.compile(r"^(\d+[a-z]?(?:\.\d+)*)\b")


def check_mathjax_assets() -> None:
    for rel, expected in MATHJAX_SHA256.items():
        path = MATHJAX_DIR / rel
        if not path.is_file():
            raise SystemExit(f"Missing local MathJax asset: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"MathJax asset SHA-256 mismatch for {rel}: {digest}")
    fonts = sorted(MATHJAX_FONT_DIR.glob("MathJax_*.woff"))
    if len(fonts) != 23 or any(p.stat().st_size == 0 for p in fonts):
        raise SystemExit(f"Incomplete local MathJax WOFF fonts: found {len(fonts)}/23")
    if not (MATHJAX_DIR / "LICENSE").is_file():
        raise SystemExit("Missing local MathJax LICENSE file")


def pdf_source_digest(manifest: dict | None = None) -> str:
    cfg = manifest or load_manifest()
    h = hashlib.sha256()
    paths = [
        ROOT / "scripts" / "book_manifest.json",
        ROOT / "scripts" / "build_pdf.py",
        ROOT / "scripts" / "build_markdown_helpers.py",
        ROOT / "scripts" / "pdf_optimize.py",
        ROOT / "scripts" / "pdf_input_identity.py",
        PDF_MATH_SCRIPT,
        INLINE_LAYOUT_SCRIPT,
    ]
    for ch in authored_chapters(cfg):
        paths.append(SRC / ch["file"])
    paths.extend(publication_assets(ROOT, cfg, english=False))
    paths.append(ROOT / "scripts/build_site.py")
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def _strip_tags(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


def plain_text(raw_html: str) -> str:
    """Strip HTML tags and normalize whitespace while preserving HTML entities and inline TeX."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", raw_html)).strip()


def norm_text(text: str) -> str:
    """Normalize extracted PDF text for matching (NFKC + CJK radical folding + strip punctuation)."""
    s = unicodedata.normalize("NFKC", text)
    s = s.translate(str.maketrans({"⻅": "见", "⻨": "麦", "⻛": "风", "⻚": "页", "⻆": "角"}))
    s = re.sub(r"[\s·]+", "", s)
    return re.sub(r"[：:，,。；;、“”‘’「」『』（）()—–\-]", "", s)


_BOOKMARK_SUPERSCRIPT = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_BOOKMARK_SUBSCRIPT = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
_BOOKMARK_STYLE_CMDS = (
    "mathrm", "mathbf", "mathcal", "mathbb", "mathsf", "mathit", "mathtt",
    "mathfrak", "boldsymbol", "bm", "text", "textrm", "textbf", "textit",
    "operatorname*", "operatorname",
)
_BOOKMARK_OPERATORS = {
    "log", "ln", "exp", "sin", "cos", "tan", "max", "min", "arg", "det",
    "dim", "ker", "lim", "sup", "inf", "Pr", "deg", "gcd", "hom", "mod",
    "sec", "csc", "cot", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
}
_BOOKMARK_GREEK_AND_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "varpi": "π", "rho": "ρ", "varrho": "ρ",
    "sigma": "σ", "varsigma": "σ", "tau": "τ", "upsilon": "υ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "ell": "ℓ", "infty": "∞", "partial": "∂", "nabla": "∇",
    "hbar": "ℏ", "Re": "Re", "Im": "Im", "emptyset": "∅", "varnothing": "∅",
    "forall": "∀", "exists": "∃", "angle": "∠", "degree": "°",
    "sum": "∑", "prod": "∏", "int": "∫",
}
_BOOKMARK_RELATIONS = {
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷",
    "otimes": "⊗", "odot": "⊙", "oplus": "⊕",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆",
    "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩",
    "lt": "<", "gt": ">",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
    "ne": "≠", "neq": "≠", "approx": "≈", "equiv": "≡",
    "sim": "∼", "simeq": "≃", "cong": "≅", "propto": "∝",
    "perp": "⊥", "parallel": "‖", "prec": "≺", "succ": "≻",
    "preceq": "≼", "succeq": "≽",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "iff": "⇔",
    "mapsto": "↦", "dots": "…", "ldots": "…", "cdots": "⋯",
    "ast": "*", "star": "★", "dagger": "†", "circ": "∘",
}
_BOOKMARK_DELIMS = {
    "lvert": "|", "rvert": "|", "vert": "|", "mid": "|",
    "lVert": "‖", "rVert": "‖", "Vert": "‖",
    "langle": "⟨", "rangle": "⟩",
    "lceil": "⌈", "rceil": "⌉", "lfloor": "⌊", "rfloor": "⌋",
}


def _read_braced_group(text: str, pos: int):
    if pos >= len(text) or text[pos] != "{":
        return None
    depth = 0
    for idx in range(pos, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1:idx], idx + 1
    return None


def _replace_tex_command_arg(text: str, cmd: str, transform) -> str:
    token = "\\" + cmd
    out = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(token, i)
        if idx < 0:
            out.append(text[i:])
            break
        end_cmd = idx + len(token)
        if not cmd.endswith("*") and end_cmd < n and text[end_cmd].isalpha():
            out.append(text[i:end_cmd])
            i = end_cmd
            continue
        out.append(text[i:idx])
        j = end_cmd
        while j < n and text[j] == " ":
            j += 1
        braced = _read_braced_group(text, j)
        if braced is not None:
            inner, next_pos = braced
            out.append(transform(inner))
            i = next_pos
        elif j < n and (text[j].isalnum() or text[j] in "+-"):
            out.append(transform(text[j]))
            i = j + 1
        else:
            out.append(token)
            i = end_cmd
    return "".join(out)


def _replace_tex_fractions(text: str) -> str:
    for cmd in ("dfrac", "tfrac", "frac"):
        token = "\\" + cmd
        out = []
        i = 0
        n = len(text)
        while i < n:
            idx = text.find(token, i)
            if idx < 0:
                out.append(text[i:])
                break
            end_cmd = idx + len(token)
            if end_cmd < n and text[end_cmd].isalpha():
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            j = end_cmd
            while j < n and text[j] == " ":
                j += 1
            num = _read_braced_group(text, j)
            if num is None:
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            k = num[1]
            while k < n and text[k] == " ":
                k += 1
            den = _read_braced_group(text, k)
            if den is None:
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            out.append(text[i:idx])
            a, b = num[0].strip(), den[0].strip()
            a_fmt = f"({a})" if any(ch in a for ch in "+- ") else a
            b_fmt = f"({b})" if any(ch in b for ch in "+- ") else b
            out.append(f"{a_fmt}/{b_fmt}")
            i = den[1]
        text = "".join(out)
    return text


def _tex_math_to_plain(expr: str) -> str:
    s = expr.strip()
    s = re.sub(
        r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big|bigg|Bigg)(?![A-Za-z])",
        "", s,
    )
    s = re.sub(r"\\(?:quad|qquad)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\[,;: ]", " ", s)
    s = s.replace("\\!", "")
    s = s.replace("\\{", "\ue001").replace("\\}", "\ue002")
    s = re.sub(r"\\([%&#_])", r"\1", s)
    for _ in range(4):
        prev = s
        for cmd in _BOOKMARK_STYLE_CMDS:
            s = _replace_tex_command_arg(s, cmd, lambda inner: inner)
        if s == prev:
            break
    s = _replace_tex_fractions(s)
    s = _replace_tex_command_arg(
        s, "sqrt",
        lambda inner: (
            f"√{inner.strip()}"
            if re.fullmatch(r"[A-Za-z0-9]+", inner.strip())
            else f"√({inner.strip()})"
        ),
    )
    for cmd, comb in (
        ("widehat", "\u0302"), ("hat", "\u0302"),
        ("widetilde", "\u0303"), ("tilde", "\u0303"),
        ("overline", "\u0304"), ("bar", "\u0304"),
    ):
        s = _replace_tex_command_arg(
            s, cmd, lambda inner, c=comb: (inner[0] + c + inner[1:]) if inner else ""
        )
    s = _replace_tex_command_arg(s, "vec", lambda inner: inner)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ(?![A-Za-z])", "°", s)
    s = re.sub(r"\^\s*\{\s*\\top\s*\}|\^\s*\\top(?![A-Za-z])", "ᵀ", s)

    def _op_repl(match: re.Match) -> str:
        name = match.group(1)
        before = s[match.start() - 1] if match.start() > 0 else ""
        after = s[match.end()] if match.end() < len(s) else ""
        pre = " " if before and before.isalnum() else ""
        post = " " if after and after.isalnum() else ""
        return pre + name + post

    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_OPERATORS, key=len, reverse=True)) + r")(?![A-Za-z])",
        _op_repl, s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_RELATIONS, key=len, reverse=True)) + r")(?![A-Za-z])",
        lambda m: _BOOKMARK_RELATIONS[m.group(1)], s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_DELIMS, key=len, reverse=True)) + r")(?![A-Za-z])",
        lambda m: _BOOKMARK_DELIMS[m.group(1)], s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_GREEK_AND_SYMBOLS, key=len, reverse=True))
        + r")(?![A-Za-z])([ \t]+(?=[A-Za-z0-9(]))?",
        lambda m: _BOOKMARK_GREEK_AND_SYMBOLS[m.group(1)], s,
    )

    out = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("^", "_") and i + 1 < n:
            j = i + 1
            while j < n and s[j] == " ":
                j += 1
            braced = _read_braced_group(s, j)
            if braced is not None:
                arg, next_pos = braced
                arg = arg.strip()
            elif j < n:
                arg, next_pos = s[j], j + 1
            else:
                out.append(ch)
                i += 1
                continue
            if ch == "^":
                if arg and all(c in "0123456789+-=()ni" for c in arg):
                    out.append(arg.translate(_BOOKMARK_SUPERSCRIPT))
                else:
                    out.append("^" + arg)
            else:
                if arg and all(c in "0123456789+-" for c in arg):
                    out.append(arg.translate(_BOOKMARK_SUBSCRIPT))
                else:
                    out.append("_" + arg)
            i = next_pos
        else:
            out.append(ch)
            i += 1
    s = "".join(out)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\ue001", "{").replace("\ue002", "}")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = s.replace("\\", "")
    return re.sub(r"\s+", " ", s).strip()


def bookmark_plain_text(html_or_text: str) -> str:
    """Convert HTML/inline-LaTeX heading titles into clean Unicode for PDF /Outlines."""
    t = re.sub(r"<[^>]+>", "", html_or_text)
    t = html_lib.unescape(t)
    t = re.sub(
        r"\$\$(.+?)\$\$|\$([^$]+?)\$",
        lambda m: _tex_math_to_plain(m.group(1) if m.group(1) is not None else m.group(2)),
        t,
        flags=re.S,
    )
    if "\\" in t:
        t = _tex_math_to_plain(t)
    t = t.replace("$", "")
    return re.sub(r"\s+", " ", t).strip()


def toc_label(title: str) -> str:
    """Wrap standalone exercise IDs (E01-01) so TOC never splits them across lines."""
    def identifier_char(char: str) -> bool:
        return bool(char) and (char == "_" or unicodedata.category(char)[0] in "LNM")

    def protect(match: re.Match) -> str:
        before = title[match.start() - 1] if match.start() else ""
        after = title[match.end():match.end() + 1]
        suffix = title[match.end() + 1:match.end() + 2]
        if (
            identifier_char(before)
            or before in ("/", "\\", ".", "-")
            or identifier_char(after)
            or after in ("/", "\\", "-")
            or (after == "." and identifier_char(suffix))
        ):
            return match.group(0)
        return f'<span class="tutorial-exercise-id">{match.group(0)}</span>'

    return re.sub(r"E[0-9]{2}-[0-9]{2}", protect, title)


HTML_CODE_RE = re.compile(r"<(pre|code|script|style)\b[^>]*>.*?</\1>", re.S | re.I)
A_HREF_RE = re.compile(r'(<a\b[^>]*?\bhref=)(["\'])([^"\']+)\2', re.S | re.I)
PER_CHAPTER_NAV_BQ_RE = re.compile(
    r"<blockquote>\s*<p>(?:(?!</p>).)*(?:前篇：.*?后篇：|Previous:.*?Next:).*?</p>\s*</blockquote>",
    re.S,
)
PAGE_INFO_BQ_RE = re.compile(r"<blockquote>\s*<p>📄.*?</p>\s*</blockquote>", re.S)
PAGE_INFO_P_RE = re.compile(r"<p>📄\s*(?:Page Info|Document Info|本篇信息).*?</p>", re.S)


def _html_code_and_tag_ranges(html_body: str, *, include_tags: bool = True) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges for <pre>/<code>/<script>/<style> and optionally HTML tags/comments."""
    stack: list[tuple[str, int]] = []
    ranges: list[tuple[int, int]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        raw = match.group(0)
        if raw.startswith("<!--"):
            if include_tags:
                ranges.append((match.start(), match.end()))
            continue
        tag_m = re.match(r"</?([A-Za-z][A-Za-z0-9:-]*)", raw)
        if tag_m and tag_m.group(1).lower() in {"pre", "code", "script", "style"}:
            tag = tag_m.group(1).lower()
            if raw.startswith("</"):
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0] == tag:
                        _, start = stack[idx]
                        del stack[idx:]
                        ranges.append((start, match.end()))
                        break
            elif not raw.endswith("/>"):
                stack.append((tag, match.start()))
        elif include_tags:
            ranges.append((match.start(), match.end()))
    ranges.extend((start, len(html_body)) for _, start in stack)
    return _merge_ranges(ranges)


def strip_terminal_rule(html_body: str) -> str:
    """Omit decorative chapter-end <hr> rules before forced page breaks."""
    return re.sub(r"(?:\s*<hr\s*/?>\s*)+$", "", html_body, flags=re.I)


def strip_per_chapter_chrome(html_body: str) -> str:
    """Remove per-chapter prev/next nav bars, page-info callouts, and trailing <hr> rules."""
    html_body = PER_CHAPTER_NAV_BQ_RE.sub("", html_body)
    html_body = PAGE_INFO_BQ_RE.sub("", html_body)
    html_body = PAGE_INFO_P_RE.sub("", html_body)
    return strip_terminal_rule(html_body).strip()


def monograph_end_banner(manifest: dict, *, english: bool = False) -> str:
    if english:
        return "— End of Monograph —"
    if manifest.get("phase") in ("chinese_complete", "bilingual_complete"):
        return "—— 全书完 · End of Monograph ——"
    return "—— 本阶段合订本完 · End of Edition ——"


def append_book_end(html_body: str, banner: str) -> str:
    """Keep the final closing block and end-of-monograph colophon on the same page."""
    stripped = strip_terminal_rule(html_body).rstrip()
    colophon = f'<p class="book-end">{escape(banner)}</p>'
    para_pattern = r"(<p\b[^>]*>(?:(?!</?p\b).)*?</p>\s*)$"
    result, count = re.subn(
        para_pattern,
        rf'<div class="book-ending">\1{colophon}</div>',
        stripped,
        flags=re.S,
    )
    if count == 1:
        return result
    # If the final chapter ends with <ol> or <ul>, keep the last list item glued to the colophon.
    list_m = re.search(r"(<(ol|ul)\b[^>]*>)((?:(?!</?\2\b).)*?)(</\2>\s*)$", stripped, flags=re.S)
    if list_m:
        tag = list_m.group(2)
        list_inner = list_m.group(3)
        li_matches = list(re.finditer(r"<li\b[^>]*>.*?</li>", list_inner, flags=re.S))
        if li_matches:
            last_li = li_matches[-1]
            before_last = list_inner[:last_li.start()].rstrip()
            tail_open = f'<{tag} start="{len(li_matches)}" class="book-end-list">' if tag == "ol" else f'<{tag} class="book-end-list">'
            prefix_list = f"{list_m.group(1)}{before_last}</{tag}>\n" if before_last.strip() else ""
            return (
                stripped[:list_m.start()]
                + prefix_list
                + f'<div class="book-ending">{tail_open}{last_li.group(0)}</{tag}>{colophon}</div>'
            )
    return f"{stripped}\n{colophon}"


def anchor_pdf_figures(html_body: str, *, english: bool = False) -> tuple[str, dict[str, str]]:
    """Anchor numbered figure paragraphs with id='fig-N' without adding local file:// zoom links."""
    existing_ids = {m.group(2) for m in ID_ATTR_RE.finditer(html_body)}
    fig_map: dict[str, str] = {}
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        img_tag = match.group(1)
        src_m = IMG_SRC_RE.search(img_tag)
        if not src_m:
            return match.group(0)
        num_m = FIG_NUM_IN_SRC_RE.search(unescape(src_m.group(2)))
        if not num_m:
            return match.group(0)
        fig_num_key = f"{int(num_m.group(1))}{num_m.group(2)}"
        fig_id = f"fig-{fig_num_key}"
        id_attr = ""
        if fig_id not in existing_ids:
            existing_ids.add(fig_id)
            id_attr = f' id="{fig_id}"'
            fig_map[fig_num_key] = fig_id
        alt_m = IMG_ALT_RE.search(img_tag)
        alt_text = unescape(alt_m.group(2)).strip() if alt_m else ""
        if id_attr and alt_text:
            sub_m = (ALT_SUBFIG_EN_RE if english else ALT_SUBFIG_ZH_RE).match(alt_text)
            if sub_m and sub_m.group(1) not in fig_map:
                fig_map[sub_m.group(1)] = fig_id
        return f'<p{id_attr} class="pdf-figure">{img_tag}</p>'

    return STANDALONE_IMG_P_RE.sub(repl, html_body), fig_map


def _prefix_explicit_ids(html_body: str, ch_anchor: str) -> str:
    """Prefix explicit HTML id attributes inside a chapter with '{ch_anchor}-' outside code blocks."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        quote_ch, raw_id = match.group(1), match.group(2)
        if raw_id.startswith(f"{ch_anchor}-") or raw_id == ch_anchor:
            return match.group(0)
        return f"id={quote_ch}{ch_anchor}-{raw_id}{quote_ch}"

    return ID_ATTR_RE.sub(repl, html_body)


def _rewrite_pdf_links(
    html_body: str,
    ch_id_by_file: dict[str, str],
    *,
    ch_anchor: str | None = None,
    source_path: Path | None = None,
    english: bool = False,
) -> str:
    """Rewrite chapter-local, cross-chapter, and repository links for portable A4 PDF export."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def fix(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        prefix, q, raw_href = match.group(1), match.group(2), match.group(3)
        href = unescape(raw_href).strip()
        if href.startswith(("http://", "https://", "mailto:")):
            return match.group(0)
        if href.startswith("#"):
            frag = href[1:]
            if not frag:
                return match.group(0)
            if ch_anchor and not frag.startswith(f"{ch_anchor}-") and frag != ch_anchor and not frag.startswith("ch-"):
                return f"{prefix}{q}#{ch_anchor}-{frag}{q}"
            return match.group(0)
        parsed = urlsplit(href)
        base = parsed.path
        frag = parsed.fragment
        frag_suffix = f"#{frag}" if frag else ""
        # 1. Cross-chapter markdown links (direct or under chapters/ or chapters_en/)
        cand_name = base
        if cand_name.startswith(("./", "chapters/", "chapters_en/")):
            cand_name = Path(cand_name).name
        if cand_name in ch_id_by_file and not parsed.query:
            target_ch = ch_id_by_file[cand_name]
            target = f"#{target_ch}-{frag}" if frag else f"#{target_ch}"
            return f"{prefix}{q}{target}{q}"
        # 2. Published interactive labs & site course-cases links -> GitHub Pages HTTPS
        if source_path is not None and base:
            resolved = (source_path.parent / base).resolve()
            try:
                rel_posix = resolved.relative_to(ROOT).as_posix()
            except ValueError:
                rel_posix = ""
            if rel_posix.startswith("assets/readme/lab/") and rel_posix.endswith(".html"):
                query = "?lang=en" if english else (f"?{parsed.query}" if parsed.query else "")
                url = f"{PUBLISHED_PAGES_BASE}{rel_posix}{query}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if rel_posix in ("site/index.html", "site_en/index.html"):
                site_dir = rel_posix.split("/", 1)[0]
                url = f"{PUBLISHED_PAGES_BASE}{site_dir}/{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if rel_posix:
                url = f"{REPO_BLOB_BASE}{rel_posix}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
        return match.group(0)

    return A_HREF_RE.sub(fix, html_body)


def validate_combined_html_links(html_text: str) -> None:
    """Fail fast before Chrome printing if any internal anchor is broken or any <a> uses a local path."""
    code_ranges = _html_code_and_tag_ranges(html_text, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    all_ids = {
        m.group(2)
        for m in ID_ATTR_RE.finditer(html_text)
        if not _inside_sorted_ranges(c_starts, c_ends, m.start())
    }
    broken_internal: list[str] = []
    local_hrefs: list[str] = []
    for m in A_HREF_RE.finditer(html_text):
        if _inside_sorted_ranges(c_starts, c_ends, m.start()):
            continue
        href = unescape(m.group(3)).strip()
        if href.startswith("#"):
            target = href[1:]
            if target and target not in all_ids:
                broken_internal.append(href)
        elif not href.startswith(("http://", "https://", "mailto:")):
            local_hrefs.append(href)
    if broken_internal:
        raise ValueError(
            f"Combined PDF HTML has {len(broken_internal)} broken internal link(s): {broken_internal[:10]}"
        )
    if local_hrefs:
        raise ValueError(
            f"Combined PDF HTML has {len(local_hrefs)} non-portable local link(s): {local_hrefs[:10]}"
        )


def label_pdf_math_sources(page: str) -> str:
    """Bind each rendered HTML math occurrence to its exact authored TeX bytes and SHA-256.

    Uses HTML tag/code boundaries (never Markdown backtick scanning on rendered HTML)
    so literal backticks inside <code> cannot swallow neighboring equations.
    """
    head, body = page.split("<body>", 1)
    protected = _html_code_and_tag_ranges(body, include_tags=True)
    pieces: list[str] = []
    cursor = 0
    for start, end in protected:
        pieces.append(body[cursor:start])
        pieces.append(re.sub(r"[^\n]", " ", body[start:end]))
        cursor = end
    pieces.append(body[cursor:])
    masked = "".join(pieces)

    math_spans = _math_ranges(masked)
    sources: list[dict[str, str]] = []
    out: list[str] = []
    cursor = 0
    for start, end in math_spans:
        raw = body[start:end]
        if HTML_TAG_RE.search(raw):
            raise ValueError(f"Matched math span unexpectedly contains HTML markup: {raw[:120]!r}")
        identity = f"{len(sources) + 1:06d}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        sources.append({"id": identity, "sha256": digest, "tex": raw})
        out.append(body[cursor:start])
        out.append(
            f'<span data-pdf-math-id="{identity}" data-pdf-math-sha="{digest}">'
            + raw.replace("<", r"\lt ")
            + "</span>"
        )
        cursor = end
    out.append(body[cursor:])
    labeled_body = "".join(out)
    data = json.dumps(sources, ensure_ascii=False).replace("<", "\\u003c")
    return (
        head
        + '<body><script type="application/json" id="pdf-math-sources">'
        + data
        + "</script>"
        + labeled_body
    )


def pdf_math_sources(html_text: str) -> list[dict[str, str]]:
    """Extract and verify the sequential math source ledger from combined HTML."""
    match = re.search(r'<script type="application/json" id="pdf-math-sources">(.*?)</script>', html_text, re.S)
    if match is None:
        raise SystemExit("Combined PDF HTML is missing #pdf-math-sources ledger")
    sources = json.loads(match.group(1))
    if (
        not isinstance(sources, list)
        or [item.get("id") for item in sources] != [f"{i + 1:06d}" for i in range(len(sources))]
    ):
        raise SystemExit("Combined PDF HTML #pdf-math-sources IDs are non-contiguous or invalid")
    for item in sources:
        if hashlib.sha256(item["tex"].encode("utf-8")).hexdigest() != item["sha256"]:
            raise SystemExit(f"Combined PDF HTML math source digest mismatch for {item.get('id')}")
    return sources


def pdf_heading_id(level: int, inner_html: str, seen: Counter, used_ids: set[str]) -> str:
    """Return a pure-ASCII deterministic heading ID for PDF named destinations (/Dests).

    Chrome percent-escapes non-ASCII IDs in PDF /Dests names; numbered sections keep
    exact ``sec-X-Y`` IDs, exercises keep ``eXX-YY``, and unnumbered headings use a
    stable ASCII SHA-1 digest ``sec-u-<10hex>`` (matching sister-repo heading_anchor).
    """
    plain = plain_text(inner_html)
    if level == 4:
        ex_m = EXERCISE_H4_RE.match(plain)
        if ex_m:
            ex_id = ex_m.group(1).lower()
            if ex_id not in used_ids:
                seen[ex_id] += 1
                used_ids.add(ex_id)
                return ex_id
            base = f"{ex_id}-heading"
            seen[base] += 1
            cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
            while cand in used_ids:
                seen[base] += 1
                cand = f"{base}-{seen[base]}"
            used_ids.add(cand)
            return cand
    m = NUM_PREFIX_RE.match(plain)
    if m:
        base = "sec-" + m.group(1).replace(".", "-")
    elif plain:
        base = "sec-u-" + hashlib.sha1(plain.encode("utf-8")).hexdigest()[:10]
    else:
        base = f"h{level}-section"
    seen[base] += 1
    cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
    while cand in used_ids:
        seen[base] += 1
        cand = f"{base}-{seen[base]}"
    used_ids.add(cand)
    return cand


def normalize_heading_hierarchy(html_body: str) -> str:
    """Eliminate heading-level skips inside a chapter body for strict PDF/UA-1 compliance.

    Keeps <h1> reserved for the chapter title and clamps skipped subheadings (plus their
    same-level siblings) so every heading satisfies `level <= prev_level + 1`, while
    preserving all `id`, `class`, and HTML attributes verbatim.
    """
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    stack: list[tuple[int, int]] = []
    h1_seen = False

    def repl(match: re.Match) -> str:
        nonlocal h1_seen
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        raw_level = int(match.group(1))
        attrs = match.group(2)
        inner = match.group(3)
        if raw_level == 1:
            if not h1_seen:
                h1_seen = True
                stack[:] = [(1, 1)]
                mapped = 1
            else:
                stack[:] = [(1, 1), (2, 2)]
                mapped = 2
        else:
            while stack and stack[-1][0] >= raw_level:
                stack.pop()
            parent_mapped = stack[-1][1] if stack else 1
            mapped = min(raw_level, parent_mapped + 1)
            stack.append((raw_level, mapped))
        return f"<h{mapped}{attrs}>{inner}</h{mapped}>"

    return HEADING_ANY_HTML_RE.sub(repl, html_body)


def force_open_pdf_details(html_body: str) -> str:
    """Force every content <details> open in PDF print HTML and attach hint/solution box classes."""
    return enhance_details(html_body, force_open=True, pdf_box_classes=True)


def build_combined_html_for_edition(
    build_date: str,
    manifest: dict | None = None,
    *,
    english: bool = False,
    digest: str | None = None,
    extra_css: str = "",
) -> tuple[str, list[dict]]:
    """Shared combined-HTML monograph builder for Chinese and English A4 tagged PDFs."""
    cfg = manifest or load_manifest()
    chapters = authored_chapters(cfg)
    src_dir = (ROOT / "chapters_en") if english else SRC
    source_digest_val = digest if digest is not None else pdf_source_digest(cfg)
    ch_id_by_file = {ch["file"]: f"ch-{ch['id']}" for ch in chapters}
    title_key = "title_en" if english else "title_zh"
    end_banner = monograph_end_banner(cfg, english=english)

    outline: list[dict] = []
    chapter_blocks: list[str] = []

    # Pass 1: Render and anchor equations & figures across all chapters to build book-wide
    # target maps so cross-chapter citations (e.g. (0-23), (8-12), Figure 0) resolve cleanly.
    staged_chapters: list[tuple[dict, str, Path, str]] = []
    all_eq_targets: dict[str, str] = {}
    all_fig_targets: dict[str, str] = {}
    for ch in chapters:
        ch_anchor = f"ch-{ch['id']}"
        md_path = src_dir / ch["file"]
        raw_md = md_path.read_text(encoding="utf-8")
        body_html = render_markdown(raw_md)
        body_html = strip_per_chapter_chrome(body_html)
        body_html = force_open_pdf_details(body_html)
        body_html, eq_ids = anchor_numbered_equations(body_html)
        body_html, fig_map = anchor_pdf_figures(body_html, english=english)
        for eq_id in eq_ids:
            all_eq_targets.setdefault(eq_id, f"{ch_anchor}-{eq_id}")
        for fig_key, fig_id in fig_map.items():
            all_fig_targets.setdefault(fig_key, f"{ch_anchor}-{fig_id}")
        staged_chapters.append((ch, ch_anchor, md_path, body_html))

    # Pass 2: Link equations & figures with book-wide maps, prefix chapter IDs, and rewrite links.
    for pos, (ch, ch_anchor, md_path, body_html) in enumerate(staged_chapters):
        body_html = link_equation_references(body_html, all_eq_targets, english=english)
        body_html = link_figure_references(body_html, all_fig_targets, english=english)
        body_html = _prefix_explicit_ids(body_html, ch_anchor)

        code_ranges = _html_code_and_tag_ranges(body_html, include_tags=False)
        c_starts = [a for a, _ in code_ranges]
        c_ends = [b for _, b in code_ranges]
        used_ids = {
            m.group(2)
            for m in ID_ATTR_RE.finditer(body_html)
            if not _inside_sorted_ranges(c_starts, c_ends, m.start())
        }
        seen_local: Counter = Counter()
        h2_children: list[dict] = []
        current_h2: dict | None = None
        h1_assigned = False

        def assign_h(match: re.Match) -> str:
            nonlocal current_h2, h1_assigned
            if _inside_sorted_ranges(c_starts, c_ends, match.start()):
                return match.group(0)
            level = int(match.group(1))
            attrs = match.group(2)
            inner = match.group(3)
            label_html = plain_text(inner)
            existing_m = ID_ATTR_RE.search(attrs)
            if level == 1 and not h1_assigned:
                h1_assigned = True
                used_ids.add(ch_anchor)
                clean_attrs = ID_ATTR_RE.sub("", attrs)
                return f'<h1 id="{ch_anchor}"{clean_attrs}>{inner}</h1>'
            if existing_m:
                hid = existing_m.group(2)
            else:
                local_used = {uid.removeprefix(f"{ch_anchor}-") for uid in used_ids if uid.startswith(f"{ch_anchor}-")}
                local_id = pdf_heading_id(level, inner, seen_local, local_used)
                hid = f"{ch_anchor}-{local_id}"
                used_ids.add(hid)
            if level == 2:
                node = {"id": hid, "title": label_html, "children": []}
                h2_children.append(node)
                current_h2 = node
            elif level == 3 and current_h2 is not None:
                current_h2["children"].append({"id": hid, "title": label_html})
            if existing_m:
                return f"<h{level}{attrs}>{inner}</h{level}>"
            return f'<h{level} id="{hid}"{attrs}>{inner}</h{level}>'

        body_html = HEADING_HTML_RE.sub(assign_h, body_html)
        body_html = normalize_heading_hierarchy(body_html)
        body_html = _rewrite_pdf_links(
            body_html,
            ch_id_by_file,
            ch_anchor=ch_anchor,
            source_path=md_path,
            english=english,
        )
        if english:
            body_html = body_html.replace('src="../figures/', 'src="../figures_en/')
        if pos == len(chapters) - 1:
            body_html = append_book_end(body_html, end_banner)

        outline.append({"id": ch_anchor, "title": ch[title_key], "children": h2_children})
        sec_id_attr = "" if h1_assigned else f' id="{ch_anchor}"'
        chapter_blocks.append(f'<section class="chap"{sec_id_attr} data-chapter-id="{ch["id"]}">\n{body_html}\n</section>')

    toc_heading = "Table of Contents" if english else "目录"
    toc_lines = [f'<section class="toc-page"><h2>{toc_heading}</h2><ul class="toc-list">']
    for item in outline:
        toc_lines.append(f'<li class="toc-l1"><a href="#{item["id"]}"><strong>{escape(item["title"])}</strong></a></li>')
        for sec in item["children"]:
            toc_lines.append(f'<li class="toc-l2"><a href="#{sec["id"]}">{toc_label(sec["title"])}</a></li>')
            for sub in sec["children"]:
                toc_lines.append(f'<li class="toc-l3"><a href="#{sub["id"]}">{toc_label(sub["title"])}</a></li>')
    toc_lines.append("</ul></section>")
    toc_html = "".join(toc_lines)

    chapters_joined = "\n".join(chapter_blocks)
    # Chrome only emits named destinations (/Dests) for IDs referenced by at least one <a href="#...">
    ref_code_ranges = _html_code_and_tag_ranges(chapters_joined, include_tags=False)
    rc_starts = [a for a, _ in ref_code_ranges]
    rc_ends = [b for _, b in ref_code_ranges]
    real_ids: list[str] = []
    seen_real: set[str] = set()
    for m in ID_ATTR_RE.finditer(chapters_joined):
        if _inside_sorted_ranges(rc_starts, rc_ends, m.start()):
            continue
        ident = m.group(2)
        if ident not in seen_real:
            seen_real.add(ident)
            real_ids.append(ident)
    anchor_refs = (
        '<div class="pdf-anchor-references" aria-hidden="true">'
        + "".join(f'<a href="#{ident}">.</a>' for ident in real_ids)
        + "</div>"
    )

    pdf_math_js = PDF_MATH_SCRIPT.read_text(encoding="utf-8")
    inline_js = INLINE_LAYOUT_SCRIPT.read_text(encoding="utf-8")
    lang_attr = "en" if english else "zh-CN"
    doc_title = cfg["title_en"] if english else cfg["title_zh"]
    style_text = f"{PDF_CSS}\n{extra_css}" if extra_css else PDF_CSS
    if english:
        cover_html = (
            '<section class="cover">\n'
            '  <p class="cover-kicker">OPEN-SOURCE MONOGRAPH &amp; ZERO-GPU LAB</p>\n'
            f'  <h1>{escape(cfg["title_en"])}</h1>\n'
            f'  <p class="cover-sub">{escape(cfg["title_zh"])}</p>\n'
            '  <div class="cover-meta">\n'
            f'    <div>Edition: <strong>Bilingual Edition · Zero-GPU Textbook &amp; Lab</strong> ({len(chapters)} chapters + {len(authored_research(cfg))} Layer-2 source handbooks + 6 zero-install browser labs)</div>\n'
            f'    <div>Build Date: {escape(build_date)} · Source Digest: <code>{source_digest_val}</code></div>\n'
            '    <div><strong>Information Cutoff: 2026-12-08</strong>. This monograph incorporates only papers, models, benchmarks, pinned repository snapshots, and pricing published on or before 2026-12-08; releases, API changes, or price updates after this date are not included.</div>\n'
            '    <div>License: Code MIT | Prose &amp; Figures CC BY-NC-SA 4.0</div>\n'
            '  </div>\n'
            '</section>'
        )
    else:
        cover_html = (
            '<section class="cover">\n'
            '  <p class="cover-kicker">OMNI, SPEECH &amp; AUDIO LANGUAGE MODELS · 开源系统教材</p>\n'
            f'  <h1>{escape(cfg["title_zh"])}</h1>\n'
            f'  <p class="cover-sub">{escape(cfg["title_en"])}</p>\n'
            '  <div class="cover-meta">\n'
            f'    <div>版本状态：<strong>双语完整版 · 零 GPU 教学实验台</strong>（收录全书 {len(chapters)} 篇正文 + {len(authored_research(cfg))} 篇 Layer-2 源码研究手册 + 6 个免安装交互实验室）</div>\n'
            f'    <div>构建日期：{escape(build_date)} · 源指纹：<code>{source_digest_val}</code></div>\n'
            '    <div><strong>信息截止日期：2026-12-08</strong>。本书仅采用 2026-12-08 及之前公开发布的论文、模型、基准、代码快照与商业价格信息；该日期之后的模型发布、接口变更或价格调整不在覆盖范围内。</div>\n'
            '    <div>许可协议：代码 MIT ｜ 正文与插图 CC BY-NC-SA 4.0</div>\n'
            '  </div>\n'
            '</section>'
        )

    page = (
        f'<!doctype html>\n<html lang="{lang_attr}" data-tutorial-print-layout="a4">\n<head>\n'
        '<meta charset="utf-8">\n'
        f'<meta name="tutorial-source-digest" content="{source_digest_val}">\n'
        f'<meta name="tutorial-build-date" content="{build_date}">\n'
        f"<title>{escape(doc_title)}</title>\n"
        f"<style>{style_text}</style>\n"
        f"<script>\n{inline_js}\n</script>\n"
        f"<script>\n{pdf_math_js}\n</script>\n"
        '<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>\n'
        "</head>\n<body>"
        f"{anchor_refs}\n"
        f"{cover_html}\n"
        f"{toc_html}\n"
        f"{chapters_joined}\n"
        "</body>\n</html>\n"
    )
    page = label_pdf_math_sources(page)
    validate_url_schemes(page)
    validate_combined_html_links(page)
    return page, outline


def build_combined_html(build_date: str, manifest: dict | None = None) -> tuple[str, list[dict]]:
    return build_combined_html_for_edition(build_date, manifest, english=False)


def find_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    mac_default = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_default.is_file():
        return str(mac_default)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("Chrome binary not found; set CHROME_BIN to build PDF.")


def print_pdf_with_chrome(html_path: Path, pdf_path: Path, timeout_sec: int = 1800) -> None:
    chrome = find_chrome()
    with tempfile.TemporaryDirectory(prefix="chrome-pdf-profile-") as udd:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--user-data-dir={udd}",
            "--no-pdf-header-footer",
            "--export-tagged-pdf",
            "--timeout=1500000",
            "--virtual-time-budget=120000",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        start = time.monotonic()
        last_size = -1
        stable_since: float | None = None
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        err = proc.stderr.read().decode("utf-8", "replace")
                        raise RuntimeError(f"Chrome exited with {rc}: {err[:500]}")
                    break
                if pdf_path.is_file():
                    size = pdf_path.stat().st_size
                    if size > 1024 and size == last_size:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        elif time.monotonic() - stable_since >= 8.0:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                    else:
                        last_size = size
                        stable_since = None
                if time.monotonic() - start > timeout_sec:
                    proc.kill()
                    raise TimeoutError(f"Chrome print-to-pdf timed out after {timeout_sec}s")
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                proc.kill()
    if not pdf_path.is_file() or pdf_path.stat().st_size < 1024:
        raise RuntimeError("Chrome produced missing or empty PDF")
    with pdf_path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise RuntimeError("Chrome output is not a PDF")
        stream.seek(-1024, os.SEEK_END)
        if not stream.read().rstrip().endswith(b"%%EOF"):
            raise RuntimeError("Chrome returned a truncated PDF")


def verified_layout_space_font(font) -> bool:
    """Prove CID 0003 is a Unicode space (U+0020) with no TrueType outline and positive advance.

    Only the fixed Chrome Identity-H / CIDFontType2 / bfchar+bfrange form is accepted.
    Unsupported font contracts remain semantic content.
    """
    from fontTools.ttLib import TTFont, TTLibError

    try:
        font = font.get_object()
        if font.get("/Subtype") != "/Type0" or font.get("/Encoding") != "/Identity-H":
            return False
        descendants = font["/DescendantFonts"]
        if len(descendants) != 1:
            return False
        descendant = descendants[0].get_object()
        if descendant.get("/Subtype") != "/CIDFontType2" or descendant.get("/CIDToGIDMap") != "/Identity":
            return False
        default_width = descendant.get("/DW", 1000)
        if (
            isinstance(default_width, bool)
            or not isinstance(default_width, (int, float))
            or not math.isfinite(default_width)
        ):
            return False
        space_width = default_width
        widths = descendant.get("/W", [])
        if not isinstance(widths, list):
            return False
        position, intervals = 0, []
        while position < len(widths):
            first = widths[position]
            if (
                isinstance(first, bool)
                or not isinstance(first, int)
                or not 0 <= first <= 65535
                or position + 1 >= len(widths)
            ):
                return False
            next_value = widths[position + 1]
            if isinstance(next_value, list):
                if not next_value:
                    return False
                last = first + len(next_value) - 1
                values = next_value
                position += 2
                if first <= 3 <= last:
                    space_width = values[3 - first]
            else:
                last = next_value
                if isinstance(last, bool) or not isinstance(last, int) or position + 2 >= len(widths):
                    return False
                values = [widths[position + 2]]
                position += 3
                if first <= 3 <= last:
                    space_width = values[0]
            if not first <= last <= 65535:
                return False
            if any(not (last < lower or first > upper) for lower, upper in intervals):
                return False
            intervals.append((first, last))
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in values
            ):
                return False
        if space_width <= 0:
            return False
        cmap = font["/ToUnicode"].get_data()
        ranges = re.findall(rb"(\d+)\s+beginbfrange(.*?)endbfrange", cmap, re.S)
        if cmap.count(b"beginbfrange") != len(ranges):
            return False
        parsed_ranges = []
        range_mappings = []
        for count, block in ranges:
            rows = [line.strip() for line in block.splitlines() if line.strip()]
            if len(rows) != int(count):
                return False
            for row in rows:
                bounds = re.fullmatch(rb"<([0-9a-fA-F]{4})>\s*<([0-9a-fA-F]{4})>\s*<([0-9a-fA-F]{4})>", row)
                if bounds is None:
                    return False
                lower, upper, start = (int(value, 16) for value in bounds.groups())
                if lower > upper or start + (upper - lower) > 0xFFFF:
                    return False
                if any(not (upper < prev_lo or lower > prev_hi) for prev_lo, prev_hi in parsed_ranges):
                    return False
                parsed_ranges.append((lower, upper))
                if lower <= 3 <= upper:
                    range_mappings.append(f"{start + (3 - lower):04X}".encode("ascii"))
        char_mappings = [
            value.upper()
            for block in re.findall(rb"\d+\s+beginbfchar(.*?)endbfchar", cmap, re.S)
            for key, value in re.findall(rb"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", block)
            if int(key, 16) == 3
        ]
        if char_mappings + range_mappings != [b"0020"]:
            return False
        data = descendant["/FontDescriptor"]["/FontFile2"].get_data()
        with TTFont(BytesIO(data)) as embedded:
            glyph = embedded.getGlyphOrder()[3]
            return "glyf" in embedded and embedded["glyf"][glyph].numberOfContours == 0 and embedded["hmtx"][glyph][0] > 0
    except (KeyError, IndexError, ValueError, TypeError, OSError, TTLibError):
        return False


def _mark_orphan_layout_span_spaces(writer: PdfWriter) -> int:
    """Convert proven orphan /Span << /ActualText ( ) >> layout spaces to /Artifact /Layout."""
    proofs: dict[tuple[str, int], bool] = {}
    fixed_total = 0
    for page in writer.pages:
        raw_stream = page.get_contents()
        if raw_stream is None:
            continue
        raw_data = raw_stream.get_data()
        if b"/Span" not in raw_data or b"/ActualText" not in raw_data:
            continue
        content = ContentStream(raw_stream, writer)
        operations = content.operations
        font, font_stack, marks, replacements = None, [], [], []
        shown_fonts = {}
        balanced = True
        for index, (operands, operation) in enumerate(operations):
            if operation == b"q":
                font_stack.append(font)
            elif operation == b"Q":
                if not font_stack:
                    balanced = False
                    break
                font = font_stack.pop()
            elif operation == b"Tf":
                font = operands[0] if len(operands) == 2 else None
            elif operation == b"gs":
                font = None
            if operation == b"Tj":
                shown_fonts[index] = font
            if operation in (b"BDC", b"BMC"):
                props = operands[1] if operation == b"BDC" and len(operands) == 2 else None
                semantic = operands[0] == "/Artifact" or (isinstance(props, dict) and "/MCID" in props)
                protected = semantic or any(mark[2] for mark in marks)
                marks.append((index, props, protected))
            elif operation == b"EMC":
                if not marks:
                    balanced = False
                    break
                start, props, protected = marks.pop()
                if (
                    protected
                    or operations[start][0][0] != "/Span"
                    or not isinstance(props, dict)
                    or set(props) != {"/ActualText"}
                    or props["/ActualText"] != " "
                ):
                    continue
                block = operations[start + 1:index]
                if block and block[0][1] == b"Tf":
                    block = block[1:]
                if (
                    len(block) != 2
                    or block[0][1] not in (b"Tm", b"Td")
                    or len(block[0][0]) != (6 if block[0][1] == b"Tm" else 2)
                    or block[1][1] != b"Tj"
                    or len(block[1][0]) != 1
                    or getattr(block[1][0][0], "_original_bytes", None) != b"\x00\x03"
                ):
                    continue
                active_font = shown_fonts.get(index - 1)
                resource = page.get("/Resources", {}).get("/Font", {}).get(active_font)
                if resource is None:
                    continue
                resolved = resource.get_object()
                reference = getattr(resolved, "indirect_reference", None)
                key = ("indirect", reference.idnum) if reference else ("direct", id(resolved))
                if key not in proofs:
                    proofs[key] = verified_layout_space_font(resource)
                if proofs[key]:
                    replacements.append(start)
        if not balanced or marks or font_stack or not replacements:
            continue
        for start in replacements:
            operations[start] = (
                [NameObject("/Artifact"), DictionaryObject({NameObject("/Type"): NameObject("/Layout")})],
                b"BDC",
            )
        content.operations = operations
        stream = DecodedStreamObject()
        stream.set_data(pdf_content_bytes_losslessly(operations, writer))
        page[NameObject("/Contents")] = writer._add_object(stream.flate_encode(9))
        fixed_total += len(replacements)
    return fixed_total


def pdf_formula_paint_locations(node, *, in_table_header: bool = False) -> list[tuple[int, int]]:
    """Read Chrome's single paint MCID or repeated table-header /MCR paint references."""
    parent_page, content = node.get("/Pg"), node.get("/K")

    def location(page, mcid) -> tuple[int, int]:
        resolved = page.get_object() if hasattr(page, "get_object") else page
        reference = getattr(resolved, "indirect_reference", None)
        if reference is None or isinstance(mcid, bool) or not isinstance(mcid, int) or mcid < 0:
            raise ValueError("PDF formula is missing a valid page reference or MCID")
        return reference.idnum, int(mcid)

    if not isinstance(content, list):
        return [location(parent_page, content)]
    if not in_table_header or len(content) < 2:
        raise ValueError("Multiple paint locations are only permitted for repeated table-header formulas")
    locations = [location(parent_page, content[0])]
    for child in content[1:]:
        record = child.get_object() if hasattr(child, "get_object") else child
        if not isinstance(record, dict) or set(record) != {"/Type", "/Pg", "/MCID"} or record["/Type"] != "/MCR":
            raise ValueError("Repeated table-header formula contains a non-standard /MCR reference")
        locations.append(location(record["/Pg"], record["/MCID"]))
    if len({page for page, _ in locations}) != len(locations):
        raise ValueError("Repeated table-header formula painted twice on the same page")
    return locations


def tag_pdf_formulas(writer: PdfWriter, sources: list[dict[str, str]]) -> int:
    """Promote source-labelled MathJax SVG /Figure nodes to /Formula with /ActualText and /Alt.

    Verifies 100% source coverage, SHA-256 identity, MCID/ParentTree linkage, actual visible
    paint operators, and marks orphan verified contourless layout spaces as /Artifact /Layout.
    """
    expected = {item["id"]: item for item in sources}
    found: dict[str, DictionaryObject] = {}
    by_page: dict[int, dict[int, tuple[str, str]]] = {}

    def visit(value, in_table_header: bool = False) -> None:
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child, in_table_header)
            return
        if not isinstance(node, dict):
            return
        in_table_header = in_table_header or node.get("/S") == "/TH"
        alt = str(node.get("/Alt", ""))
        if alt.startswith("OMNI-MATH:"):
            match = re.fullmatch(r"OMNI-MATH:(\d{6}):([0-9a-f]{64}):(.+)", alt, re.S)
            if match is None or node.get("/S") != "/Figure":
                raise SystemExit(f"Invalid OMNI-MATH marker or role ({node.get('/S')}): {alt[:80]!r}")
            identity, digest, speech = match.groups()
            if re.search(r"[\u3400-\u9fff]", speech):
                raise SystemExit(f"PDF formula {identity}: untranslated CJK in English ActualText")
            if (
                identity not in expected
                or identity in found
                or digest != expected[identity]["sha256"]
                or not speech.strip()
            ):
                raise SystemExit(f"PDF formula missing, duplicated, or SHA-256 mismatch: {identity}")
            try:
                locations = pdf_formula_paint_locations(node, in_table_header=in_table_header)
            except ValueError as exc:
                raise SystemExit(f"Invalid PDF formula paint reference for {identity}: {exc}") from exc
            for page_id, mcid in locations:
                slots = by_page.setdefault(page_id, {})
                if mcid in slots:
                    raise SystemExit(f"Duplicate formula MCID {mcid} on page object {page_id}")
                slots[mcid] = (identity, speech)
            found[identity] = node
        if "/K" in node:
            visit(node["/K"], in_table_header)

    tree = writer.root_object.get("/StructTreeRoot")
    if tree is None:
        raise SystemExit("PDF missing /StructTreeRoot; cannot tag formulas")
    visit(tree)
    if set(found) != set(expected):
        missing = sorted(set(expected) - set(found))
        raise SystemExit(f"Incomplete PDF formula tagging: {len(found)}/{len(expected)}; missing {missing[:8]}")
    page_ids = {page.indirect_reference.idnum for page in writer.pages}
    if set(by_page) - page_ids:
        raise SystemExit("PDF formula references a page outside this document")

    parent_map: dict[int, object] = {}

    def _collect_parent_tree(number_tree) -> None:
        node = number_tree.get_object()
        numbers = node.get("/Nums", [])
        for i in range(0, len(numbers), 2):
            parent_map[int(numbers[i])] = numbers[i + 1].get_object()
        for child in node.get("/Kids", []):
            _collect_parent_tree(child)

    _collect_parent_tree(tree.get_object()["/ParentTree"])

    font_proofs: dict[tuple[str, int], bool] = {}
    layout_spaces = 0
    for page in writer.pages:
        slots = by_page.get(page.indirect_reference.idnum, {})
        if slots and "/StructParents" not in page:
            raise SystemExit("PDF formula page is missing /StructParents")
        parents = parent_map.get(int(page["/StructParents"])) if slots else None
        for mcid, (identity, _) in slots.items():
            if (
                not isinstance(parents, list)
                or mcid < 0
                or mcid >= len(parents)
                or parents[mcid].get_object().indirect_reference != found[identity].indirect_reference
            ):
                raise SystemExit(f"PDF formula MCID {mcid} does not match /ParentTree for {identity}")
        content = ContentStream(page.get_contents(), writer)
        stack: list[int | None] = []
        entries: dict[int, int] = {}
        paints: dict[int, int] = {}
        font, font_stack, corrected, page_spaces = None, [], [], 0
        for operands, operation in content.operations:
            if operation == b"q":
                font_stack.append(font)
            elif operation == b"Q":
                if not font_stack:
                    raise SystemExit("Unbalanced graphics state stack (q/Q) while tagging formulas")
                font = font_stack.pop()
            elif operation == b"Tf":
                font = operands[0] if len(operands) == 2 else None
            elif operation == b"gs":
                font = None
            if operation == b"BDC":
                props = operands[-1]
                mcid = props.get("/MCID") if isinstance(props, dict) else None
                stack.append(mcid)
                if mcid in slots:
                    entries[mcid] = entries.get(mcid, 0) + 1
                    operands[0] = NameObject("/Formula")
                    props[NameObject("/ActualText")] = TextStringObject(slots[mcid][1])
            elif operation == b"BMC":
                stack.append(None)
            elif operation == b"EMC":
                if not stack:
                    raise SystemExit("Unbalanced marked-content stack (BDC/EMC) while tagging formulas")
                stack.pop()
            elif operation in (b"f", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*", b"Do", b"Tj", b"TJ"):
                for mcid in stack:
                    if mcid in slots:
                        paints[mcid] = paints.get(mcid, 0) + 1
            if (
                operation == b"Tj"
                and not stack
                and len(operands) == 1
                and getattr(operands[0], "_original_bytes", None) == b"\x00\x03"
            ):
                resource = page.get("/Resources", {}).get("/Font", {}).get(font)
                if resource is not None:
                    resolved = resource.get_object()
                    reference = getattr(resolved, "indirect_reference", None)
                    key = ("indirect", reference.idnum) if reference else ("direct", id(resolved))
                    if key not in font_proofs:
                        font_proofs[key] = verified_layout_space_font(resource)
                    if font_proofs[key]:
                        corrected.extend([
                            ([NameObject("/Artifact"), DictionaryObject({NameObject("/Type"): NameObject("/Layout")})], b"BDC"),
                            (operands, operation),
                            ([], b"EMC"),
                        ])
                        page_spaces += 1
                        continue
            corrected.append((operands, operation))
        if stack or any(entries.get(mcid) != 1 or not paints.get(mcid) for mcid in slots):
            raise SystemExit("PDF formula structure lacks unique visible paint operations")
        if font_stack:
            raise SystemExit("Unclosed graphics state stack (q/Q) while tagging formulas")
        if not slots and not page_spaces:
            continue
        content.operations = corrected
        layout_spaces += page_spaces
        serialized = DecodedStreamObject()
        serialized.set_data(pdf_content_bytes_losslessly(content.operations, writer))
        page[NameObject("/Contents")] = writer._add_object(serialized.flate_encode(1))
        for mcid, (identity, speech) in slots.items():
            node = found[identity]
            node[NameObject("/T")] = TextStringObject("pdf-math-" + identity)
            node[NameObject("/S")] = NameObject("/Formula")
            node[NameObject("/Alt")] = TextStringObject(speech)
            node[NameObject("/ActualText")] = TextStringObject(speech)
            node[NameObject("/Lang")] = TextStringObject("en")
    writer.compress_identical_objects(remove_duplicates=False, remove_unreferenced=True)
    print(f"Tagged {len(found)}/{len(expected)} /Formula nodes with /ActualText (layout spaces marked: {layout_spaces})")
    return len(found)


_PDF_17_STANDARD_ROLES = frozenset({
    "/Document", "/Part", "/Art", "/Sect", "/Div", "/BlockQuote", "/Caption",
    "/TOC", "/TOCI", "/Index", "/NonStruct", "/Private",
    "/P", "/H", "/H1", "/H2", "/H3", "/H4", "/H5", "/H6",
    "/L", "/LI", "/Lbl", "/LBody",
    "/Table", "/TR", "/TH", "/TD", "/THead", "/TBody", "/TFoot",
    "/Span", "/Quote", "/Note", "/Reference", "/BibEntry", "/Code",
    "/Link", "/Annot", "/Ruby", "/Warichu",
    "/Figure", "/Formula", "/Form",
})
_ROLE_FALLBACK_MAP = {
    "/Strong": "/Span",
    "/Em": "/Span",
    "/Sub": "/Span",
    "/Sup": "/Span",
    "/Mark": "/Span",
    "/Strike": "/Span",
    "/Del": "/Span",
    "/Ins": "/Span",
    "/Title": "/H1",
    "/Main": "/Sect",
    "/Nav": "/Sect",
    "/Aside": "/Sect",
    "/Header": "/Sect",
    "/Footer": "/Sect",
    "/Details": "/Sect",
    "/Summary": "/P",
    "/DocumentFragment": "/Sect",
    "/Artifact": "/NonStruct",
}


def normalize_pdf_semantics(
    writer: PdfWriter,
    outline: list[dict],
    *,
    lang: str = "zh-CN",
    creator_tool: str = "scripts/build_pdf.py",
    default_title: str = "",
    author: str = "omni-language-model-tutorial contributors",
    aliases: dict[str, str] | None = None,
) -> dict[str, int]:
    """Repair Chrome PDF export semantic omissions for publication-grade accessibility.

    - Marks verified orphan layout spaces as /Artifact /Layout
    - Ensures /MarkInfo /Marked true, /Lang, and /ViewerPreferences /DisplayDocTitle true
    - Populates /StructTreeRoot /RoleMap for HTML5/Chrome roles (/Strong, /Em, etc.)
    - Wraps /LI list body children in /LBody while preserving MCIDs and ParentTree links
    - Sets /Tabs /S on all pages and populates /Contents descriptions on tagged /Link annotations
    - Writes valid UTF-8 XMP /Metadata packet (/Type /Metadata, /Subtype /XML)
    """
    english = lang.lower().startswith("en")
    orphan_spaces = _mark_orphan_layout_span_spaces(writer)

    mark_info = writer.root_object.get("/MarkInfo")
    mark_dict = mark_info.get_object() if mark_info is not None and hasattr(mark_info, "get_object") else DictionaryObject()
    if not isinstance(mark_dict, DictionaryObject):
        mark_dict = DictionaryObject()
    mark_dict[NameObject("/Marked")] = BooleanObject(True)
    writer.root_object[NameObject("/MarkInfo")] = mark_dict
    writer.root_object[NameObject("/Lang")] = TextStringObject(lang)

    vp = writer.root_object.get("/ViewerPreferences")
    vp_dict = vp.get_object() if vp is not None and hasattr(vp, "get_object") else DictionaryObject()
    if not isinstance(vp_dict, DictionaryObject):
        vp_dict = DictionaryObject()
    vp_dict[NameObject("/DisplayDocTitle")] = BooleanObject(True)
    writer.root_object[NameObject("/ViewerPreferences")] = vp_dict

    tree = writer.root_object.get("/StructTreeRoot")
    if tree is None:
        raise SystemExit("PDF missing /StructTreeRoot; cannot normalize semantics")
    tree = tree.get_object()
    role_map = tree.get("/RoleMap", DictionaryObject())
    role_map = role_map.get_object() if hasattr(role_map, "get_object") else role_map
    if not isinstance(role_map, DictionaryObject):
        role_map = DictionaryObject()
    for role in ("/Strong", "/Em"):
        if role in role_map and str(role_map[role]) != "/Span":
            raise SystemExit(f"PDF /RoleMap conflict for {role}: {role_map[role]}")
        role_map[NameObject(role)] = NameObject("/Span")

    lbody_added = 0
    seen_roles: set[str] = set()

    def visit(value) -> None:
        nonlocal lbody_added
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child)
            return
        if not isinstance(node, dict):
            return
        role = node.get("/S")
        if role is not None:
            seen_roles.add(str(role))
        if role == "/LI":
            children = node.get("/K", [])
            children = children if isinstance(children, list) else [children]
            resolved = [item.get_object() if hasattr(item, "get_object") else item for item in children]
            types = [str(item.get("/S")) if isinstance(item, dict) and "/S" in item else None for item in resolved]
            if any(kind not in ("/Lbl", "/LBody") for kind in types) and "/LBody" not in types:
                body_children = [item for item, kind in zip(children, types) if kind != "/Lbl"]
                if body_children:
                    body = DictionaryObject({
                        NameObject("/Type"): NameObject("/StructElem"),
                        NameObject("/S"): NameObject("/LBody"),
                        NameObject("/P"): node.indirect_reference,
                        NameObject("/K"): ArrayObject(body_children),
                    })
                    if "/Pg" in node:
                        body[NameObject("/Pg")] = node.raw_get("/Pg")
                    body_ref = writer._add_object(body)
                    for item in body_children:
                        item_obj = item.get_object() if hasattr(item, "get_object") else item
                        if isinstance(item_obj, dict):
                            item_obj[NameObject("/P")] = body_ref
                    labels = [item for item, kind in zip(children, types) if kind == "/Lbl"]
                    node[NameObject("/K")] = ArrayObject(labels + [body_ref])
                    lbody_added += 1
        if "/K" in node:
            visit(node["/K"])

    visit(tree.get("/K", []))

    for role in sorted(seen_roles):
        if role not in _PDF_17_STANDARD_ROLES and role not in role_map:
            mapped = _ROLE_FALLBACK_MAP.get(role, "/Span")
            role_map[NameObject(role)] = NameObject(mapped)
    tree[NameObject("/RoleMap")] = role_map

    real_targets = {str(key).removeprefix("/") for key in writer.named_destinations}
    titles: dict[str, str] = {}
    for ch in outline:
        titles[ch["id"]] = bookmark_plain_text(ch["title"])
        for sec in ch.get("children", []):
            titles[sec["id"]] = bookmark_plain_text(sec["title"])
            for sub in sec.get("children", []):
                titles[sub["id"]] = bookmark_plain_text(sub["title"])
    for alias, target in (aliases or {}).items():
        if target in titles:
            titles[alias] = titles[target]

    links_described = 0
    for page in writer.pages:
        page[NameObject("/Tabs")] = NameObject("/S")
        for reference in page.get("/Annots", []):
            annotation = reference.get_object()
            if (
                annotation.get("/Subtype") != "/Link"
                or "/StructParent" not in annotation
                or annotation.get("/Contents")
            ):
                continue
            action = annotation.get("/A", {})
            if hasattr(action, "get_object"):
                action = action.get_object()
            if isinstance(action, dict) and action.get("/S") == "/URI" and action.get("/URI"):
                uri = str(action["/URI"])
                description = ("Open external link: " if english else "打开外部链接：") + uri
            else:
                target = str(annotation.get("/Dest", "")).removeprefix("/")
                if target not in real_targets:
                    raise SystemExit(f"PDF internal link target missing from named destinations: {target!r}")
                resolved_target = (aliases or {}).get(target, target)
                if target in titles:
                    description = ("Jump to: " if english else "跳转到：") + titles[target]
                elif (ex_m := re.search(r"e\d{2}[a-z]?-\d{2}$", resolved_target, re.I)) is not None:
                    description = ("View exercise: " if english else "查看练习：") + ex_m.group(0).upper()
                elif (eq_m := re.search(r"eq-(\d+[a-z]?-\d+)$", resolved_target)) is not None:
                    description = (
                        f"Jump to: Equation ({eq_m.group(1)})" if english else f"跳转到：公式 ({eq_m.group(1)})"
                    )
                elif (fig_m := re.search(r"fig-(\d+[a-z]?)$", resolved_target)) is not None:
                    description = (
                        f"Jump to: Figure {fig_m.group(1)}" if english else f"跳转到：图 {fig_m.group(1)}"
                    )
                else:
                    description = ("Jump to section: " if english else "跳转到节：") + target
            annotation[NameObject("/Contents")] = TextStringObject(description)
            links_described += 1

    writer.pdf_header = "%PDF-1.7"
    producer_str = "omni-language-model-tutorial pypdf pipeline"
    info_meta = dict(writer.metadata or {})
    title_str = str(info_meta.get("/Title") or default_title)
    subject_str = str(info_meta.get("/Subject") or "")
    author_str = str(info_meta.get("/Author") or author)
    build_date_str = str(info_meta.get("/BuildDate") or "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", build_date_str):
        xmp_date = f"{build_date_str}T00:00:00Z"
        pdf_date = f"D:{build_date_str.replace('-', '')}000000Z"
    else:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        xmp_date = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        pdf_date = now_utc.strftime("D:%Y%m%d%H%M%SZ")
    writer.add_metadata({
        "/Producer": producer_str,
        "/Creator": creator_tool,
        "/CreationDate": pdf_date,
        "/ModDate": pdf_date,
    })
    attr_esc = lambda value: xml_escape(value, {'"': "&quot;"})
    desc_xml = (
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        + xml_escape(subject_str)
        + "</rdf:li></rdf:Alt></dc:description>"
        if subject_str
        else ""
    )
    writer.xmp_metadata = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:pdf="http://ns.adobe.com/pdf/1.3/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/" '
        f'xmp:CreatorTool="{attr_esc(creator_tool)}" '
        f'xmp:CreateDate="{attr_esc(xmp_date)}" '
        f'xmp:ModifyDate="{attr_esc(xmp_date)}" '
        f'pdf:Producer="{attr_esc(producer_str)}">'
        "<pdfuaid:part>1</pdfuaid:part>"
        '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
        + xml_escape(title_str)
        + "</rdf:li></rdf:Alt></dc:title>"
        + desc_xml
        + "<dc:creator><rdf:Seq><rdf:li>"
        + xml_escape(author_str)
        + "</rdf:li></rdf:Seq></dc:creator>"
        f"<dc:language><rdf:Bag><rdf:li>{xml_escape(lang)}</rdf:li></rdf:Bag></dc:language>"
        "</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    ).encode("utf-8")
    metadata = writer.root_object["/Metadata"]
    metadata[NameObject("/Type")] = NameObject("/Metadata")
    metadata[NameObject("/Subtype")] = NameObject("/XML")
    return {
        "orphan_spaces": orphan_spaces,
        "lbody_added": lbody_added,
        "links_described": links_described,
        "role_map_size": len(role_map),
    }


def heading_destination(reader: PdfReader, heading_id: str, *, destinations=None, page_by_idnum=None):
    """Resolve an exact printed HTML anchor from Chrome's PDF named destinations."""
    if destinations is None:
        destinations = reader.named_destinations
    matches = [destinations[key] for key in (heading_id, "/" + heading_id) if key in destinations]
    if not matches:
        raise SystemExit(f"PDF missing named destination for heading id={heading_id!r}")
    signatures = []
    for destination in matches:
        try:
            page_ref = destination.page
            if page_by_idnum is not None and hasattr(page_ref, "idnum") and page_ref.idnum in page_by_idnum:
                page = page_by_idnum[page_ref.idnum]
            else:
                page = reader.get_destination_page_number(destination)
        except Exception as exc:
            raise SystemExit(f"PDF named destination unresolvable: {heading_id!r}") from exc
        if page is None or not 0 <= page < len(reader.pages):
            raise SystemExit(f"PDF named destination out of range: {heading_id!r} -> {page}")
        signatures.append((page, tuple(destination.dest_array[1:])))
    if any(sig != signatures[0] for sig in signatures[1:]):
        raise SystemExit(f"Ambiguous PDF named destination: {heading_id!r}")
    return matches[0], signatures[0][0]


def add_bookmarks(writer: PdfWriter, reader: PdfReader, outline: list[dict]) -> tuple[int, int, int]:
    """Attach exact 3-level (H1/H2/H3) PDF outline bookmarks with clean Unicode titles and (page, y) destinations."""
    n_ch, n_sec, n_sub = 0, 0, 0
    destinations = reader.named_destinations
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }

    def add_heading(title: str, heading_id: str, parent=None):
        dest, page_idx = heading_destination(
            reader, heading_id, destinations=destinations, page_by_idnum=page_by_idnum
        )
        target = dest.dest_array
        return writer.add_outline_item(
            bookmark_plain_text(title),
            page_idx,
            parent=parent,
            fit=Fit(str(target[1]), tuple(target[2:])),
        )

    for ch in outline:
        ch_item = add_heading(ch["title"], ch["id"])
        n_ch += 1
        for sec in ch.get("children", []):
            sec_item = add_heading(sec["title"], sec["id"], parent=ch_item)
            n_sec += 1
            for sub in sec.get("children", []):
                add_heading(sub["title"], sub["id"], parent=sec_item)
                n_sub += 1
    return n_ch, n_sec, n_sub


def contains_unrendered_math(text: str) -> bool:
    """Detect genuine unrendered TeX/MathJax traces in PDF text without flagging currency ($0.06/min)
    or Appendix A's documented Markdown delimiter rule ('仅使用 $ 与 $$ 定界符' / 'use only $ and $$ delimiters')."""
    cleaned = re.sub(
        r"仅\s*使\s*用\s*\$\s*与\s*\$\$\s*定\s*界\s*符|use\s+only\s+\$\s+and\s+\$\$\s+de\s*lim\s*it\s*ers",
        "",
        text,
        flags=re.I,
    )
    if "MathJax" in cleaned or "$$" in cleaned:
        return True
    # Inline $...$ containing TeX commands or math syntax (not currency like $0.06/min or $0.15/$0.075)
    for m in re.finditer(r"(?<!\\)\$([^$\n]{1,160})(?<!\\)\$", cleaned):
        inner = m.group(1)
        if re.search(r"\\[A-Za-z]+|[_^=]|\\\{", inner):
            return True
    return bool(
        re.search(
            r"\\(?:begin|end|left|right|quad|qquad|frac|dfrac|tfrac|"
            r"mathbf|mathcal|sum_|prod_|int_|leq|geq|"
            r"alpha|beta|gamma|theta|lambda|mu|sigma|omega|varepsilon)(?![A-Za-z])",
            cleaned,
        )
    )


def pdf_marked_true(reader: PdfReader) -> bool:
    """Require a parsed PDF BooleanObject(True) at /Root /MarkInfo /Marked."""
    mark_info = reader.trailer["/Root"].get("/MarkInfo")
    if mark_info is None or not hasattr(mark_info, "get_object"):
        return False
    mark_info = mark_info.get_object()
    if not isinstance(mark_info, DictionaryObject):
        return False
    marked = mark_info.get("/Marked")
    if marked is not None and hasattr(marked, "get_object"):
        marked = marked.get_object()
    return isinstance(marked, BooleanObject) and marked.value is True


def validate_pdf_text_codepoints(text: str) -> None:
    """Reject CJK radical codepoint corruption (U+2E80..U+2FDF) from broken font ToUnicode maps."""
    radicals = re.findall(r"[\u2e80-\u2eff\u2f00-\u2fdf]", text)
    if radicals:
        codes = sorted({f"U+{ord(ch):04X}" for ch in radicals})
        raise SystemExit(f"PDF text layer contains corrupted CJK radical codepoints: {codes}")


def pdf_page_is_empty(extracted_text: str, image_count: int) -> bool:
    """Flag a page with neither searchable text nor raster/formula content."""
    return not extracted_text.strip() and image_count == 0


def pdf_page_is_sparse(extracted_text: str, image_count: int, page_no: int, *, min_chars: int = 120) -> bool:
    """Flag near-empty body pages (e.g., orphan split paragraphs or lone closing lines)."""
    visible = re.sub(r"\s+", "", extracted_text)
    return page_no > 5 and image_count == 0 and 0 < len(visible) < min_chars


def pdf_formula_index(reader: PdfReader) -> dict[int, list[tuple[int, str]]]:
    """Index verified /Formula nodes per page so vector-math pages are not misclassified as empty."""
    tree = reader.trailer["/Root"].get("/StructTreeRoot")
    if tree is None:
        return {}
    tree = tree.get_object()
    pages = {page.indirect_reference.idnum: i for i, page in enumerate(reader.pages)}
    parent_entries: dict[int, object] = {}

    def walk_nums(value) -> None:
        obj = value.get_object()
        items = obj.get("/Nums", [])
        for i in range(0, len(items), 2):
            key = int(items[i])
            if key in parent_entries:
                raise ValueError(f"Duplicate /ParentTree key {key}")
            parent_entries[key] = items[i + 1].get_object()
        for child in obj.get("/Kids", []):
            walk_nums(child)

    if "/ParentTree" in tree:
        walk_nums(tree["/ParentTree"])

    index: dict[int, list[tuple[int, str]]] = {}
    identities: set[str] = set()
    visited: set[tuple[str, int]] = set()

    def visit(value, in_table_header: bool = False) -> None:
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child, in_table_header)
            return
        if not isinstance(node, dict):
            return
        ref = getattr(node, "indirect_reference", None)
        key = ("indirect", ref.idnum) if ref else ("direct", id(node))
        if key in visited:
            raise ValueError("Cycle or duplicate node in /StructTreeRoot")
        visited.add(key)
        in_table_header = in_table_header or node.get("/S") == "/TH"
        if node.get("/S") == "/Formula":
            identity, speech = str(node.get("/T", "")), str(node.get("/Alt", ""))
            if (
                not re.fullmatch(r"pdf-math-\d{6}", identity)
                or identity in identities
                or not speech.strip()
                or re.search(r"[\u3400-\u9fff]", speech)
                or node.get("/ActualText") != speech
                or node.get("/Lang") != "en"
                or ref is None
            ):
                page_id = getattr(node.get("/Pg"), "idnum", None)
                raise ValueError(f"Invalid /Formula metadata for {identity!r} on page {pages.get(page_id, -1)+1}")
            for page_id, mcid in pdf_formula_paint_locations(node, in_table_header=in_table_header):
                if page_id not in pages:
                    raise ValueError(f"Formula {identity} references non-existent page")
                page_no = pages[page_id]
                parents = parent_entries.get(int(reader.pages[page_no].get("/StructParents", -1)))
                if (
                    not isinstance(parents, list)
                    or not 0 <= mcid < len(parents)
                    or parents[mcid].get_object().indirect_reference != ref
                ):
                    raise ValueError(f"Formula {identity} /ParentTree mismatch on page {page_no + 1}")
                index.setdefault(page_no, []).append((mcid, speech))
            identities.add(identity)
        if "/K" in node:
            visit(node["/K"], in_table_header)

    visit(tree.get("/K", []))
    return index


def pdf_formula_page_text(reader: PdfReader, page_no: int, nodes: list[tuple[int, str]]) -> str:
    """Return structural formula speech on page_no only when each MCID has verified paint."""
    expected = dict(nodes)
    if len(expected) != len(nodes):
        raise ValueError("Duplicate formula MCID on page")
    if not expected:
        return ""
    stack: list[int | None] = []
    entries: dict[int, int] = {}
    paint: set[int] = set()
    for operands, operation in ContentStream(reader.pages[page_no].get_contents(), reader).operations:
        if operation == b"BDC":
            props = operands[-1]
            mcid = props.get("/MCID") if isinstance(props, dict) else None
            stack.append(mcid)
            if mcid in expected:
                if operands[0] != "/Formula" or props.get("/ActualText") != expected[mcid]:
                    raise ValueError("Formula BDC role or /ActualText mismatch in page stream")
                entries[mcid] = entries.get(mcid, 0) + 1
        elif operation == b"BMC":
            stack.append(None)
        elif operation == b"EMC":
            if not stack:
                raise ValueError("Unbalanced BDC/EMC in page stream")
            stack.pop()
        elif operation in (b"f", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*", b"Do", b"Tj", b"TJ"):
            paint.update(mcid for mcid in stack if mcid in expected)
    if stack or any(entries.get(mcid) != 1 or mcid not in paint for mcid in expected):
        raise ValueError("Formula lacks unique visible paint in page stream")
    return "\n".join(expected.values())


def verify_formula_text(reader: PdfReader, page_no: int, entries: list[tuple[int, str]]) -> None:
    """Check serialized formula labels against page-local MCIDs after optimization.

    The writer emits inline dictionaries at line starts. Parse each dictionary with
    pypdf (including escaped strings). Fall back to the full operator parser when
    the layout differs. This avoids decoding every glyph path a second time.
    """
    stream = reader.pages[page_no].get_contents()
    raw = stream.get_data() if stream is not None else b""
    markers = list(re.finditer(rb"(?m)^/Formula[ \t]+(?=<<)", raw))
    if len(markers) != len(entries):
        pdf_formula_page_text(reader, page_no, entries)
        return
    expected = dict(entries)
    buf = BytesIO(raw)
    for marker in markers:
        buf.seek(marker.end())
        props = read_object(buf, reader)
        mcid = props.get("/MCID")
        if (mcid not in expected or props.get("/ActualText") != expected.pop(mcid)
                or not raw.startswith(b" BDC", buf.tell())):
            raise ValueError(f"PDF page {page_no + 1} formula MCID {mcid}: marked text mismatch")


def check_a4_page(page, page_no: int) -> None:
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    crop = getattr(page, "cropbox", page.mediabox)
    cw, ch = float(crop.width), float(crop.height)
    if float(getattr(page, "user_unit", 1)) != 1:
        raise SystemExit(f"PDF page {page_no}: unexpected physical scale")
    if hasattr(crop, "left"):
        for edge in ("left", "bottom", "right", "top"):
            diff = float(getattr(crop, edge)) - float(getattr(page.mediabox, edge))
            if not math.isfinite(diff) or abs(diff) > 2.5:
                raise SystemExit(f"PDF page {page_no}: displaced CropBox")
    rotation = int(getattr(page, "rotation", 0)) % 360
    if rotation in (90, 270):
        cw, ch = ch, cw
    if any(not math.isfinite(x) or abs(x - limit) > 2.5
           for x, limit in ((width, 595.28), (height, 841.89), (cw, 595.28), (ch, 841.89))):
        raise SystemExit(f"PDF page {page_no} is not portrait A4: media {width}x{height}, "
                         f"visible {cw}x{ch} pt, rotation {rotation}")


def validate_pdf_structure_tags(
    reader: PdfReader,
    *,
    expected_formulas: int | None = None,
) -> dict[str, object]:
    """Verify PDF/UA structural accessibility tags, /RoleMap, /Formula, /ActualText, /LBody, and XMP."""
    root = reader.trailer["/Root"]
    if not pdf_marked_true(reader):
        raise SystemExit("PDF missing /MarkInfo /Marked true")
    tree = root.get("/StructTreeRoot")
    if not tree:
        raise SystemExit("PDF missing /StructTreeRoot")
    structure = tree.get_object()
    if not structure.get("/K") or not structure.get("/ParentTree"):
        raise SystemExit("PDF /StructTreeRoot missing /K or /ParentTree")
    role_map = structure.get("/RoleMap")
    role_map_obj = role_map.get_object() if role_map is not None and hasattr(role_map, "get_object") else role_map
    if not isinstance(role_map_obj, dict) or not role_map_obj:
        raise SystemExit("PDF /StructTreeRoot missing non-empty /RoleMap")
    if not any("/StructParents" in page for page in reader.pages):
        raise SystemExit("PDF pages missing /StructParents")
    if not root.get("/Lang"):
        raise SystemExit("PDF catalog missing /Lang")
    vp = root.get("/ViewerPreferences")
    vp_obj = vp.get_object() if vp is not None and hasattr(vp, "get_object") else vp
    display_title = vp_obj.get("/DisplayDocTitle") if isinstance(vp_obj, dict) else None
    if hasattr(display_title, "get_object"):
        display_title = display_title.get_object()
    if not (isinstance(display_title, BooleanObject) and display_title.value is True):
        raise SystemExit("PDF missing /ViewerPreferences /DisplayDocTitle true")
    meta_ref = root.get("/Metadata")
    meta_obj = meta_ref.get_object() if meta_ref is not None and hasattr(meta_ref, "get_object") else None
    if (
        meta_obj is None
        or meta_obj.get("/Type") != "/Metadata"
        or meta_obj.get("/Subtype") != "/XML"
        or not meta_obj.get_data().strip()
    ):
        raise SystemExit("PDF catalog missing valid XMP /Metadata XML stream")
    xmp_text = meta_obj.get_data().decode("utf-8", "replace")
    if (
        'xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/"' not in xmp_text
        or "<pdfuaid:part>1</pdfuaid:part>" not in xmp_text
    ):
        raise SystemExit("PDF XMP /Metadata missing PDF/UA-1 declaration (<pdfuaid:part>1</pdfuaid:part>)")

    for page_no, page in enumerate(reader.pages, 1):
        check_a4_page(page, page_no)
    for page_no, entries in pdf_formula_index(reader).items():
        verify_formula_text(reader, page_no, entries)
    formula_count = 0
    other_actual_text_count = 0
    actual_text_count = 0
    lbody_count = 0
    li_count = 0
    visited: set[tuple[str, int]] = set()

    def walk(value) -> None:
        nonlocal formula_count, actual_text_count, other_actual_text_count, lbody_count, li_count
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        ref = getattr(node, "indirect_reference", None)
        key = ("indirect", ref.idnum) if ref else ("direct", id(node))
        if key in visited:
            return
        visited.add(key)
        role = node.get("/S")
        if role == "/Formula":
            formula_count += 1
        elif role == "/LBody":
            lbody_count += 1
        elif role == "/LI":
            li_count += 1
        if str(node.get("/ActualText", "")).strip():
            if role == "/Formula":
                actual_text_count += 1
            else:
                other_actual_text_count += 1
        if "/K" in node:
            walk(node["/K"])

    walk(structure.get("/K", []))

    if expected_formulas is not None:
        if formula_count != expected_formulas:
            raise SystemExit(f"PDF /Formula count mismatch: found {formula_count}, expected {expected_formulas}")
        if expected_formulas > 0 and actual_text_count < expected_formulas:
            raise SystemExit(f"PDF /ActualText count {actual_text_count} < expected {expected_formulas}")
    else:
        if formula_count <= 0:
            raise SystemExit("PDF has 0 /Formula structure nodes")
        if actual_text_count <= 0:
            raise SystemExit("PDF has 0 /ActualText nodes")
    if li_count > 0 and lbody_count <= 0:
        raise SystemExit(f"PDF has {li_count} /LI list items but 0 /LBody wrappers")

    return {
        "marked": True,
        "formula_count": formula_count,
        "actual_text_count": actual_text_count,
        "other_actual_text_count": other_actual_text_count,
        "li_count": li_count,
        "lbody_count": lbody_count,
        "role_map_keys": sorted(str(k) for k in role_map_obj),
        "has_xmp": True,
        "pdfua_part": "1",
        "lang": str(root.get("/Lang")),
    }


def _collect_body_scale_samples(
    reader: PdfReader,
    *,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
) -> list[tuple[int, float]]:
    english = lang.lower().startswith("en")
    tol = 0.1 if english else 0.05
    samples: list[tuple[int, float]] = []
    for page_number, page in enumerate(reader.pages, 1):
        def inspect(text, cm, tm, _font, font_size, _pno=page_number):
            if abs(font_size - expected_font_size) >= tol or abs(cm[1]) >= 1e-6 or abs(tm[1]) >= 1e-6:
                return
            if english:
                if len(re.findall(r"[A-Za-z]", text)) >= 12:
                    samples.append((_pno, abs(cm[0] * tm[0])))
            else:
                if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8:
                    samples.append((_pno, abs(cm[0] * tm[0])))

        page.extract_text(visitor_text=inspect)
    return samples


def validate_pdf_body_scale(
    reader: PdfReader,
    *,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
    samples: list[tuple[int, float]] | None = None,
) -> float:
    """Reject Chrome whole-document shrink-to-fit (normal 96px->72pt CTM is 0.75; require >= 0.74)."""
    if samples is None:
        samples = _collect_body_scale_samples(reader, expected_font_size=expected_font_size, lang=lang)
    if not samples:
        raise SystemExit(f"PDF missing body text scale samples at {expected_font_size}px (lang={lang})")
    too_small = [(page, round(scale, 4)) for page, scale in samples if scale < 0.74]
    if too_small:
        raise SystemExit(f"PDF body shrunk by Chrome (CTM < 0.74): {too_small[:5]}")
    return min(scale for _, scale in samples)


def validate_pdf_pages(
    reader: PdfReader,
    *,
    end_marker: str,
    min_pages: int = 1,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
    strict_sparse: bool = False,
) -> dict[str, object]:
    """Verify page count, A4 size, body scale CTM, non-empty pages, clean trailing colophon, TeX, and codepoints."""
    npages = len(reader.pages)
    if npages < min_pages:
        raise SystemExit(f"PDF page count too small: {npages} < {min_pages}")
    english = lang.lower().startswith("en")
    tol = 0.1 if english else 0.05
    scale_samples: list[tuple[int, float]] = []
    page_texts: list[str] = []
    formula_idx: dict[int, list[tuple[int, str]]] | None = None
    sparse_pages: list[int] = []

    for page_no, page in enumerate(reader.pages, 1):
        check_a4_page(page, page_no)

        def _visit(text, cm, tm, _font, font_size, _pno=page_no):
            if abs(font_size - expected_font_size) >= tol or abs(cm[1]) >= 1e-6 or abs(tm[1]) >= 1e-6:
                return
            if english:
                if len(re.findall(r"[A-Za-z]", text)) >= 12:
                    scale_samples.append((_pno, abs(cm[0] * tm[0])))
            else:
                if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8:
                    scale_samples.append((_pno, abs(cm[0] * tm[0])))

        text = page.extract_text(visitor_text=_visit) or ""
        page_texts.append(text)
        image_count = len(page.images)
        assessment = text
        if image_count == 0 and (not text.strip() or pdf_page_is_sparse(text, 0, page_no)):
            if formula_idx is None:
                formula_idx = pdf_formula_index(reader)
            formula_speech = pdf_formula_page_text(reader, page_no - 1, formula_idx.get(page_no - 1, []))
            if not text.strip() or len(re.sub(r"\s+", "", formula_speech)) >= 320:
                assessment = text + "\n" + formula_speech
        if pdf_page_is_empty(assessment, image_count):
            raise SystemExit(f"PDF page {page_no} is empty (no text, images, or vector formulas)")
        if pdf_page_is_sparse(assessment, image_count, page_no):
            sparse_pages.append(page_no)

    last_text = page_texts[-1]
    if norm_text(end_marker) not in norm_text(last_text):
        raise SystemExit(f"PDF final page (p{npages}) missing end marker {end_marker!r}")
    if norm_text(last_text) == norm_text(end_marker):
        raise SystemExit(f"PDF final page (p{npages}) contains ONLY the end marker (orphan trailing page)")
    last_without_marker = norm_text(last_text).replace(norm_text(end_marker), "")
    if len(last_without_marker) < 20 and len(reader.pages[-1].images) == 0:
        raise SystemExit(f"PDF final page (p{npages}) is ultra-sparse besides end marker ({len(last_without_marker)} chars)")

    if sparse_pages:
        if strict_sparse:
            raise SystemExit(f"PDF contains sparse body pages (<120 chars, 0 images): {sparse_pages[:10]}")
        print(f"[WARN] Sparse body pages (<120 chars, 0 images): {sparse_pages[:10]}")

    raw_math_pages = [(i + 1, t) for i, t in enumerate(page_texts) if contains_unrendered_math(t)]
    if raw_math_pages:
        samples_str = [
            f"p{p}: " + " | ".join(line for line in t.splitlines() if contains_unrendered_math(line))
            for p, t in raw_math_pages[:5]
        ]
        raise SystemExit("PDF text layer contains unrendered TeX:\n" + "\n".join(samples_str))

    validate_pdf_text_codepoints("\n".join(page_texts))
    min_ctm = validate_pdf_body_scale(
        reader, expected_font_size=expected_font_size, lang=lang, samples=scale_samples
    )
    return {
        "pages": npages,
        "min_ctm": min_ctm,
        "scale_sample_count": len(scale_samples),
        "sparse_pages": sparse_pages,
    }


def validate_destination(dest, reader: PdfReader, named: dict, pages: set) -> None:
    """Validate local PDF explicit destinations, including nullable XYZ operands."""
    dest = dest.get_object() if hasattr(dest, "get_object") else dest
    if not isinstance(dest, list):
        key = str(dest).removeprefix("/")
        if key not in named:
            raise ValueError(f"unknown destination {key}")
        dest = named[key].dest_array
    if len(dest) < 2 or dest[0] not in pages:
        raise ValueError("destination missing its local page")
    mode = str(dest[1])
    counts = {"/XYZ": 3, "/Fit": 0, "/FitB": 0, "/FitH": 1, "/FitV": 1,
              "/FitBH": 1, "/FitBV": 1, "/FitR": 4}
    if counts.get(mode) != len(dest) - 2:
        raise ValueError(f"invalid operands for {mode}")
    for coord in dest[2:]:
        if isinstance(coord, NullObject) and mode != "/FitR":
            continue
        if not isinstance(coord, (int, float)) or not math.isfinite(coord):
            raise ValueError(f"invalid coordinate for {mode}")


def validate_pdf_links(pdf_path: Path, *, reader: PdfReader | None = None) -> dict[str, int]:
    """Verify zero file:// URIs, zero broken internal /Dest links, and clean valid outline bookmarks."""
    pdf_reader = reader or PdfReader(str(pdf_path))
    named = {str(k).removeprefix("/"): v for k, v in pdf_reader.named_destinations.items()}
    page_refs = {page.indirect_reference for page in pdf_reader.pages}
    bad_file_uris: list[tuple[int, str]] = []
    broken_internal: list[tuple[int, str]] = []
    total_uri_links = 0
    total_internal_links = 0

    for page_no, page in enumerate(pdf_reader.pages, 1):
        for ref in page.get("/Annots", []):
            obj = ref.get_object()
            if obj.get("/Subtype") != "/Link":
                continue
            action = obj.get("/A")
            if action is not None and hasattr(action, "get_object"):
                action = action.get_object()
            if isinstance(action, dict) and action.get("/URI"):
                uri = str(action.get("/URI"))
                total_uri_links += 1
                if uri.startswith("file:"):
                    bad_file_uris.append((page_no, uri))
            elif "/Dest" in obj or (isinstance(action, dict) and action.get("/S") == "/GoTo"):
                total_internal_links += 1
                dest = obj.get("/Dest") if "/Dest" in obj else action.get("/D")
                try:
                    validate_destination(dest, pdf_reader, named, page_refs)
                except (ValueError, TypeError) as exc:
                    broken_internal.append((page_no, f"{dest}: {exc}"))

    if bad_file_uris:
        sample = "\n".join(f"p{p}: {u}" for p, u in bad_file_uris[:5])
        raise SystemExit(f"PDF contains {len(bad_file_uris)} local file:// link(s):\n{sample}")
    if broken_internal:
        sample = "\n".join(f"p{p}: {t}" for p, t in broken_internal[:10])
        raise SystemExit(f"PDF contains {len(broken_internal)} broken internal link(s):\n{sample}")

    bookmark_count = 0
    bad_bookmarks: list[str] = []

    def check_outline(items) -> None:
        nonlocal bookmark_count
        for item in items:
            if isinstance(item, list):
                check_outline(item)
                continue
            bookmark_count += 1
            title = str(getattr(item, "title", ""))
            if "$" in title or "\\" in title or "&amp;" in title:
                bad_bookmarks.append(f"raw syntax in title: {title!r}")
            try:
                pno = pdf_reader.get_destination_page_number(item)
            except Exception as exc:
                bad_bookmarks.append(f"unresolvable destination for {title!r}: {exc}")
                continue
            if pno is None or not 0 <= pno < len(pdf_reader.pages):
                bad_bookmarks.append(f"out-of-range page {pno} for {title!r}")

    check_outline(pdf_reader.outline)
    if bad_bookmarks:
        raise SystemExit("PDF bookmark validation failed:\n" + "\n".join(bad_bookmarks[:10]))

    return {
        "uri_links": total_uri_links,
        "internal_links": total_internal_links,
        "bookmarks": bookmark_count,
    }


def postprocess_and_validate_pdf(
    raw_pdf: Path,
    final_pdf: Path,
    *,
    html_text: str,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
    lang: str = "zh-CN",
    creator_tool: str = "scripts/build_pdf.py",
    expected_font_size: float = 16.0,
    min_pages: int = 1,
    strict_sparse: bool = False,
) -> dict[str, object]:
    """Run full PDF/UA accessibility tagging, lossless optimization, bookmarks, and self-verification."""
    english = lang.lower().startswith("en")
    sources = pdf_math_sources(html_text)
    raw_size = raw_pdf.stat().st_size

    reader = PdfReader(str(raw_pdf))
    writer = PdfWriter(clone_from=reader)

    doc_title = manifest["title_en"] if english else manifest["title_zh"]
    doc_subject = (
        "From Foundations to Real-Time Voice Agents — Omni & Speech Language Model Tutorial"
        if english
        else "从底层原理到 Voice Agent 工程实践——全模态与语音语言模型教程"
    )
    meta = {
        "/Title": doc_title,
        "/Subject": doc_subject,
        "/Author": "omni-language-model-tutorial contributors",
        "/Creator": creator_tool,
        "/Producer": "omni-language-model-tutorial pypdf pipeline",
        **identity.metadata(),
    }
    writer.add_metadata(meta)

    tagged_formulas = tag_pdf_formulas(writer, sources)
    sem_stats = normalize_pdf_semantics(
        writer,
        outline,
        lang=lang,
        creator_tool=creator_tool,
        default_title=doc_title,
    )
    n_ch, n_sec, n_sub = add_bookmarks(writer, reader, outline)

    with final_pdf.open("wb") as fh:
        opt = write_pdf_with_object_streams(writer, fh)

    final_size = final_pdf.stat().st_size
    max_bytes = int(manifest["pdf_max_bytes"])
    if final_size >= max_bytes:
        raise RuntimeError(f"PDF size {final_size} exceeds budget {max_bytes}")

    final_reader = PdfReader(str(final_pdf))
    if PDFInputIdentity.from_metadata(final_reader.metadata or {}) != identity:
        raise RuntimeError("PDF lost its canonical HTML input identity after post-processing")
    page1_text = (final_reader.pages[0].extract_text() or "") if final_reader.pages else ""
    if "bilingual_complete" in page1_text:
        raise RuntimeError("PDF cover page (p1) contains raw internal phase token 'bilingual_complete'")
    if str((final_reader.metadata or {}).get("/Producer", "")) != "omni-language-model-tutorial pypdf pipeline":
        raise RuntimeError("PDF /Info /Producer does not match XMP pdf:Producer")

    tag_stats = validate_pdf_structure_tags(final_reader, expected_formulas=len(sources))
    end_marker = monograph_end_banner(manifest, english=english)
    page_stats = validate_pdf_pages(
        final_reader,
        end_marker=end_marker,
        min_pages=min_pages,
        expected_font_size=expected_font_size,
        lang=lang,
        strict_sparse=strict_sparse,
    )
    link_stats = validate_pdf_links(final_pdf, reader=final_reader)

    ratio = (1.0 - final_size / raw_size) * 100.0 if raw_size > 0 else 0.0
    print(
        f"PDF optimized losslessly: {raw_size / 1024:.1f} KiB -> {final_size / 1024:.1f} KiB "
        f"(-{ratio:.1f}%), {opt['forms_deduplicated']} glyph forms, "
        f"{opt['images_recompressed']} images (-{opt['image_bytes_saved'] / 1024:.1f} KiB)"
    )
    print(
        f"PDF/UA verified: /Formula={tag_stats['formula_count']}, /ActualText={tag_stats['actual_text_count']}, "
        f"/LBody={tag_stats['lbody_count']}, /RoleMap={len(tag_stats['role_map_keys'])}, "
        f"XMP={tag_stats['has_xmp']}, min_CTM={page_stats['min_ctm']:.4f}, "
        f"bookmarks={n_ch}/{n_sec}/{n_sub} ({link_stats['bookmarks']} total), "
        f"links={link_stats['internal_links']} internal + {link_stats['uri_links']} external"
    )
    return {
        "raw_bytes": raw_size,
        "final_bytes": final_size,
        "compression_pct": ratio,
        "tagged_formulas": tagged_formulas,
        "bookmarks": (n_ch, n_sec, n_sub),
        "bookmark_total": n_ch + n_sec + n_sub,
        "semantics": sem_stats,
        "optimize": opt,
        "tags": tag_stats,
        "pages": page_stats,
        "links": link_stats,
    }


def add_bookmarks_and_metadata(
    raw_pdf: Path,
    final_pdf: Path,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
    *,
    html_text: str,
    min_pages: int = 1,
) -> int:
    """Backward-compatible wrapper around postprocess_and_validate_pdf for ZH PDF."""
    stats = postprocess_and_validate_pdf(
        raw_pdf,
        final_pdf,
        html_text=html_text,
        outline=outline,
        identity=identity,
        manifest=manifest,
        lang="zh-CN",
        creator_tool="scripts/build_pdf.py",
        expected_font_size=16.0,
        min_pages=min_pages,
    )
    return int(stats["bookmark_total"])


def draft_signature(identity: PDFInputIdentity, draft: Path) -> dict[str, str]:
    return {**identity.metadata(), "file_sha256": hashlib.sha256(draft.read_bytes()).hexdigest()}


def draft_current(cache: Path, draft: Path, identity: PDFInputIdentity) -> bool:
    try:
        return json.loads(cache.read_text(encoding="utf-8")) == draft_signature(identity, draft)
    except (OSError, ValueError):
        return False


def publish_edition(args, manifest, identity, html_text, outline, language, digest_fn) -> int:
    """Only explicit --html-only writes a shared, inspectable HTML. Print inputs are private."""
    english = language == "en"
    if args.html_only:
        dest = OUT / ("combined_en.html" if english else "combined.html")
        dest.write_bytes(html_text.encode("utf-8"))
        print(f"Wrote {dest.relative_to(ROOT)} (digest={identity.source_digest}, date={identity.build_date})")
        return 0

    # A private HTML beside dist PDFs preserves the ../scripts and ../figures URLs.
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".print-") as temp:
        work = Path(temp)
        raw, validated = work / "printed.pdf", work / "validated.pdf"
        with tempfile.NamedTemporaryFile(dir=OUT, prefix="combined-", suffix=".html", delete=False) as f:
            combined = Path(f.name)
        try:
            combined.write_bytes(html_text.encode("utf-8"))
            require_unchanged_pdf_input(identity, combined, digest_fn)
            if args.fast:
                draft = OUT / f"draft-{language}.pdf"
                cache = OUT / f".build-cache-{language}.json"
                if args.skip_if_unchanged and draft_current(cache, draft, identity):
                    print(f"Skip (unchanged): {draft.name} digest={identity.source_digest}")
                    return 0
            print_pdf_with_chrome(combined, raw)
            require_unchanged_pdf_input(identity, combined, digest_fn)
            if args.fast:
                record = work / "cache.json"
                record.write_text(json.dumps(draft_signature(identity, raw)), encoding="utf-8")
                os.replace(raw, draft)
                os.replace(record, cache)
                print(f"Draft {draft.name}: {draft.stat().st_size / 1024:.1f} KiB (no UA tagging)")
                return 0
            stats = postprocess_and_validate_pdf(
                raw, validated, html_text=html_text, outline=outline, identity=identity, manifest=manifest,
                lang="en-US" if english else "zh-CN",
                creator_tool="scripts/build_pdf_en.py" if english else "scripts/build_pdf.py",
                expected_font_size=15.5 if english else 16.0, min_pages=args.min_pages,
            )
            from scripts.build_pdf_both import publication_lock
            target = (args.stage_directory or OUT) / manifest[f"pdf_filename_{language}"]
            with publication_lock(target.parent):
                require_unchanged_pdf_input(identity, combined, digest_fn)
                os.replace(validated, target)
            print(f"Built {target.name}: {stats['pages']['pages']} pages, "
                  f"{stats['bookmark_total']} bookmarks, {stats['final_bytes']/1024:.1f} KiB, "
                  f"digest={identity.source_digest}, date={identity.build_date}")
            return 0
        finally:
            combined.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument("--fast", action="store_true",
                        help="Draft build: skip PDF/UA tagging, verification and lossless optimization; writes dist/draft-zh.pdf")
    parser.add_argument("--skip-if-unchanged", action="store_true",
                        help="Skip when the source digest matches dist/.build-cache-zh.json and the target exists")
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
    html_text, outline = build_combined_html(build_date, manifest)
    html_bytes = html_text.encode("utf-8")
    if args.fast:
        # Fast draft path skips the expensive canonical re-build verification.
        identity = html_input_identity(html_bytes)
    else:
        identity = verify_canonical_html_input(
            html_bytes,
            lambda d: build_combined_html(d, manifest),
            lambda: pdf_source_digest(manifest),
        )

    return publish_edition(
        args, manifest, identity, html_text, outline, "zh", lambda: pdf_source_digest(manifest)
    )


if __name__ == "__main__":
    raise SystemExit(main())
