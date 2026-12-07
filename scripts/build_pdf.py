#!/usr/bin/env python3
"""Manifest-driven A4 tagged PDF monograph builder using offline MathJax 3.2.2 SVG + Chrome + pypdf.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf.py --build-date 2026-12-07
    .venv/bin/python scripts/build_pdf.py --html-only --build-date 2026-12-07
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
import shutil
import subprocess
import sys
import tempfile
import time

from pypdf import PdfReader, PdfWriter
from pypdf.generic import Fit, NameObject, TextStringObject

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    protect_code,
    render_markdown,
    restore_code,
    shield_math,
    unshield_math,
    validate_url_schemes,
)
from scripts.manifest_utils import authored_chapters, load_manifest
from scripts.pdf_input_identity import (
    PDFInputIdentity,
    html_input_identity,
    verify_canonical_html_input,
)
from scripts.pdf_optimize import write_pdf_with_object_streams

SRC = ROOT / "chapters"
OUT = ROOT / "dist"
MATHJAX_DIR = ROOT / "scripts" / "vendor" / "mathjax-3.2.2"
MATHJAX_SCRIPT = MATHJAX_DIR / "tex-svg.js"
PDF_MATH_SCRIPT = ROOT / "scripts" / "pdf_math.js"
INLINE_LAYOUT_SCRIPT = ROOT / "scripts" / "inline_layout.js"
MATHJAX_FONT_DIR = MATHJAX_DIR / "output" / "chtml" / "fonts" / "woff-v2"
MATHJAX_METRICS_FONT = MATHJAX_FONT_DIR / "MathJax_Math-Regular.woff"

MATHJAX_SHA256 = {
    "tex-svg.js": "d4295dc33744836935c1399feece5159577b34c5c8ffb9f1c6324cd82e03a882",
    "input/tex/extensions/boldsymbol.js": "d6771fee0772db2657796c8d0e20e1878bb3237f6d3ed1e828e1834a4ff743ca",
    "a11y/sre.js": "a41dc487037b75d6dae75677e36fe2f03d1d2684f232d96f0422a11b35051660",
    "sre/mathmaps/base.json": "83311887b069476a6a4d0c6afe7f8e55075c85b44b029588739c0d835fc912b8",
    "sre/mathmaps/en.json": "19d9b309dc0d25d2bde2d3130bd3772b6d7c3f8316ebbd85306bef55ac89b2a7",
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
.toc-l2 { padding-left: 14pt; color: #4A4640; font-size: 9.4pt; }
.toc-l3 { padding-left: 28pt; color: #6B655D; font-size: 8.8pt; }
.chap { page-break-before: always; }
.chap:first-of-type { page-break-before: auto; }
h1 { font-size: 24px; line-height: 1.28; margin: 0 0 12px; color: #121518; border-top: 2.5px solid #1F5A92; border-bottom: 1.5px solid #262A30; padding: 8px 0 6px; break-after: avoid; }
h2 { font-size: 19.5px; margin: 24px 0 10px; color: #16191D; border-left: 3.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; padding: 1px 0 5px 10px; break-after: avoid; }
h3 { font-size: 17px; margin: 20px 0 8px; color: #1F5A92; break-after: avoid; }
h4 { font-size: 15.5px; margin: 16px 0 6px; color: #2D333B; border-left: 2.5px solid #B84A2E; padding-left: 8px; break-after: avoid; }
p { margin: 0 0 1em; orphans: 2; widows: 2; }
ul, ol { margin: 0.45em 0 1em; padding-left: 1.55em; }
li { margin: 0.32em 0; }
a { color: #1F5A92; text-decoration: none; overflow-wrap: anywhere; }
blockquote { margin: 12px 0; padding: 8px 12px; background: #F5F7F5; border-left: 3.5px solid #237263; break-inside: avoid; }
pre { background: #F4F1EA; border: 1px solid #DDD7CB; border-radius: 3px; padding: 9px 12px; font-size: 12.5px; line-height: 1.48; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; break-inside: avoid; }
code { font-family: Menlo, Monaco, Consolas, "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", monospace; font-variant-ligatures: none; font-size: 12.5px; background: #F4F1EA; padding: 1px 4px; border-radius: 2px; overflow-wrap: anywhere; word-break: break-word; }
pre code { background: none; padding: 0; }
table { width: 100%; max-width: 100%; border-collapse: collapse; margin: 12px 0 14px; font-size: 12.5px; border-top: 1.4px solid #262A30; border-bottom: 1.4px solid #262A30; table-layout: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { font-size: inherit; padding: 5px 7px; border-bottom: 0.6px solid #E2DDD2; text-align: left; vertical-align: top; word-break: normal; overflow-wrap: break-word; }
td code, th code, td a, th a { overflow-wrap: anywhere; word-break: break-word; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; }
img { max-width: 100%; max-height: 220mm; height: auto; display: block; margin: 12px auto; object-fit: contain; }
mjx-container { font-size: 100% !important; max-width: 100%; min-width: 0 !important; break-inside: avoid; page-break-inside: avoid; }
mjx-container[jax="SVG"][display="true"] { display: block !important; width: 100%; max-width: 100%; min-width: 0 !important; text-align: center; padding: 4px 0; box-sizing: border-box; }
mjx-container[jax="SVG"][display="true"] svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"]:not([display="true"]) { display: inline-block; max-width: 100%; min-width: 0 !important; padding-block: 1px; }
mjx-container[jax="SVG"]:not([display="true"]) svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"] svg text { font-family: "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important; }
td mjx-container[jax="SVG"], th mjx-container[jax="SVG"] { max-width: 100%; overflow: visible; }
td mjx-container[jax="SVG"] svg, th mjx-container[jax="SVG"] svg { max-width: 100%; height: auto; }
.pdf-table-header-math { display: inline-block; max-width: 100%; height: auto; margin: 0; padding: 0; border: 0; background: none; }
.end-mark { margin-top: 24px; text-align: center; font-weight: 700; color: #5A554D; border-top: 1px solid #DDD7CB; padding-top: 10px; }
@media print {
  body { max-width: none; margin: 0; padding: 0; }
}
"""

HEADING_HTML_RE = re.compile(r"<h([1-4])>(.*?)</h\1>", re.S)
NUM_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\b")


def check_mathjax_assets() -> None:
    for rel, expected in MATHJAX_SHA256.items():
        path = MATHJAX_DIR / rel
        if not path.is_file():
            raise SystemExit(f"Missing local MathJax asset: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"MathJax asset SHA-256 mismatch for {rel}: {digest}")
    if not (MATHJAX_DIR / "LICENSE").is_file():
        raise SystemExit("Missing local MathJax LICENSE file")


def pdf_source_digest(manifest: dict | None = None) -> str:
    cfg = manifest or load_manifest()
    h = hashlib.sha256()
    paths = [
        ROOT / "scripts" / "book_manifest.json",
        ROOT / "scripts" / "build_pdf.py",
        ROOT / "scripts" / "build_markdown_helpers.py",
        PDF_MATH_SCRIPT,
        INLINE_LAYOUT_SCRIPT,
    ]
    for ch in authored_chapters(cfg):
        paths.append(SRC / ch["file"])
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def _strip_tags(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


HTML_CODE_RE = re.compile(r"<(pre|code|script|style)\b[^>]*>.*?</\1>", re.S | re.I)


def _instrument_math_sources(html_body: str, chapter_key: str, sources: list[dict]) -> str:
    """Wrap raw TeX delimiters in rendered HTML so pdf_math.js verifies every SVG."""
    saved: list[str] = []

    def hide_html_code(match: re.Match) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"\x00HTMLCODE{idx}\x00"

    protected = HTML_CODE_RE.sub(hide_html_code, html_body)
    pattern = re.compile(r"(?<!\\)(\$\$?)(?!\$)(.+?)(?<!\\)\1(?!\$)", re.S)

    def wrap(match: re.Match) -> str:
        tex = match.group(0)
        idx = len(sources)
        mid = f"{chapter_key}-m{idx}"
        sha = hashlib.sha256(tex.encode("utf-8")).hexdigest()[:16]
        sources.append({"id": mid, "sha256": sha, "tex": tex})
        return f'<span data-pdf-math-id="{mid}" data-pdf-math-sha="{sha}">{tex}</span>'

    wrapped = pattern.sub(wrap, protected)
    return re.sub(r"\x00HTMLCODE(\d+)\x00", lambda m: saved[int(m.group(1))], wrapped)


def _rewrite_pdf_links(html_body: str, ch_id_by_file: dict[str, str]) -> str:
    def fix(match: re.Match) -> str:
        attr, q, href = match.group(1), match.group(2), match.group(3)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        base, frag = (href.split("#", 1) + [""])[:2]
        if base in ch_id_by_file:
            target = f"#{ch_id_by_file[base]}-{frag}" if frag else f"#{ch_id_by_file[base]}"
            return f"{attr}={q}{target}{q}"
        return match.group(0)

    return re.sub(r'(href|src)=(["\'])([^"\']+)\2', fix, html_body)


def build_combined_html(build_date: str, manifest: dict | None = None) -> tuple[str, list[dict]]:
    cfg = manifest or load_manifest()
    chapters = authored_chapters(cfg)
    digest = pdf_source_digest(cfg)
    ch_id_by_file = {ch["file"]: f"ch-{ch['id']}" for ch in chapters}

    math_sources: list[dict] = []
    outline: list[dict] = []
    chapter_blocks: list[str] = []

    for ch in chapters:
        ch_anchor = f"ch-{ch['id']}"
        raw_md = (SRC / ch["file"]).read_text(encoding="utf-8")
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
        outline.append({"id": ch_anchor, "title": ch["title_zh"], "children": h2_children})
        chapter_blocks.append(f'<section class="chap" data-chapter-id="{ch["id"]}">\n{body_html}\n</section>')

    toc_lines = ['<section class="toc-page"><h2>目录</h2><ul class="toc-list">']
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

    end_banner = (
        "—— 全书完 · End of Monograph ——"
        if cfg.get("phase") in ("chinese_complete", "bilingual_complete")
        else "—— 本阶段合订本完 · End of Edition ——"
    )
    html = f"""<!doctype html>
<html lang="zh-CN" data-tutorial-print-layout="a4">
<head>
<meta charset="utf-8">
<meta name="tutorial-source-digest" content="{digest}">
<meta name="tutorial-build-date" content="{build_date}">
<title>{escape(cfg["title_zh"])}</title>
<style>{PDF_CSS}</style>
<script id="pdf-math-sources" type="application/json">{sources_json}</script>
<script>{inline_js}</script>
<script>{pdf_math_js}</script>
<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>
</head>
<body>
<section class="cover">
  <p class="cover-kicker">OMNI, SPEECH &amp; AUDIO LANGUAGE MODELS · 开源系统教材</p>
  <h1>{escape(cfg["title_zh"])}</h1>
  <p class="cover-sub">{escape(cfg["title_en"])}</p>
  <div class="cover-meta">
    <div>版本状态：<strong>{escape(cfg["phase"])}</strong>（收录全书 {len(chapters)} 篇正文 + 7 篇 Layer-2 源码研究手册 + 6 个免安装交互实验室）</div>
    <div>构建日期：{escape(build_date)} · 源指纹：<code>{digest}</code></div>
    <div>许可协议：代码 MIT ｜ 正文与插图 CC BY-NC-SA 4.0</div>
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


def print_pdf_with_chrome(html_path: Path, pdf_path: Path, timeout_sec: int = 600) -> None:
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        "--export-tagged-pdf",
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
                if rc != 0 and not (pdf_path.is_file() and pdf_path.stat().st_size > 1024):
                    err = proc.stderr.read().decode("utf-8", "replace")
                    raise RuntimeError(f"Chrome exited with {rc}: {err[:500]}")
                break
            if pdf_path.is_file():
                size = pdf_path.stat().st_size
                if size > 1024 and size == last_size:
                    if stable_since is None:
                        stable_since = time.monotonic()
                    elif time.monotonic() - stable_since >= 6.0:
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


def add_bookmarks_and_metadata(
    raw_pdf: Path,
    final_pdf: Path,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
) -> int:
    reader = PdfReader(str(raw_pdf))
    # Verify pdf_math.js completed cleanly by checking OMNI-MATH Alt tags in StructTreeRoot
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
        raise RuntimeError(f"Expected OMNI-MATH Alt tags in StructTreeRoot, found only {omni_math_count}")
    print(f"Verified {omni_math_count} OMNI-MATH SVG Alt accessibility tags in PDF StructTreeRoot")
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    named = reader.named_destinations

    def add_heading(title: str, anchor_id: str, parent=None):
        dest = named.get(anchor_id) or named.get("/" + anchor_id)
        if dest is None:
            raise RuntimeError(f"Missing PDF named destination for heading id={anchor_id!r}")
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
        "/Title": manifest["title_zh"],
        "/Author": "omni-language-model-tutorial contributors",
        "/Creator": "omni-language-model-tutorial build_pdf.py",
        **identity.metadata(),
    }
    writer.add_metadata(meta)
    writer.root_object[NameObject("/Lang")] = TextStringObject("zh-CN")
    writer.pdf_header = "%PDF-1.7"
    with final_pdf.open("wb") as fh:
        opt = write_pdf_with_object_streams(writer, fh)
    print(
        f"PDF optimized losslessly: {opt['forms_deduplicated']} glyph forms, "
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
    html_text, outline = build_combined_html(build_date, manifest)
    html_bytes = html_text.encode("utf-8")
    identity = verify_canonical_html_input(
        html_bytes,
        lambda d: build_combined_html(d, manifest),
        lambda: pdf_source_digest(manifest),
    )

    combined_html = OUT / "combined.html"
    combined_html.write_bytes(html_bytes)
    if args.html_only:
        print(f"Wrote {combined_html.relative_to(ROOT)} (digest={identity.source_digest}, date={build_date})")
        return 0

    tmp_pdf = OUT / f"printed-{os.getpid()}.pdf"
    val_pdf = OUT / f"validated-{os.getpid()}.pdf"
    target_pdf = OUT / manifest["pdf_filename_zh"]
    try:
        print_pdf_with_chrome(combined_html, tmp_pdf)
        bm_count = add_bookmarks_and_metadata(tmp_pdf, val_pdf, outline, identity, manifest)
        size = val_pdf.stat().st_size
        max_bytes = int(manifest["pdf_max_bytes"])
        if size >= max_bytes:
            raise RuntimeError(f"PDF size {size} exceeds budget {max_bytes}")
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
