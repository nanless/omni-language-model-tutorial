#!/usr/bin/env python3
"""Manifest-driven static course website builder for omni-language-model-tutorial.

Usage (from repository root):
    .venv/bin/python scripts/build_site.py
"""
from __future__ import annotations

from collections import Counter
import hashlib
from html import escape
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    render_markdown,
    validate_url_schemes,
)
from scripts.manifest_utils import (
    authored_chapters,
    authored_research,
    load_manifest,
)

SRC = ROOT / "chapters"
RESEARCH_SRC = ROOT / "codes" / "chapters" / "ch00" / "research"
OUT = ROOT / "site"
INLINE_LAYOUT_PATH = ROOT / "scripts" / "inline_layout.js"

SITE_CSS = """
:root {
  color-scheme: light;
  --bg: #F6F4EF;
  --panel: #FFFFFF;
  --panel-soft: #FAF8F3;
  --ink: #1C1E21;
  --muted: #5A554D;
  --accent: #1F5A92;
  --accent-warm: #B84A2E;
  --ok: #237263;
  --line: #DDD7CB;
  --code-bg: #F3EFE6;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16px/1.72 system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
}
.layout { display: grid; grid-template-columns: 292px minmax(0, 1fr); min-height: 100vh; }
.sidebar {
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  background: var(--panel-soft); border-right: 1px solid var(--line);
  padding: 1.2rem 1rem 2rem; font-size: .9rem;
}
.brand { display: block; font-weight: 780; font-size: 1.02rem; color: var(--ink); text-decoration: none; margin-bottom: .35rem; }
.brand-sub { color: var(--muted); font-size: .8rem; margin: 0 0 .9rem; }
.nav-part { font-size: .76rem; font-weight: 700; letter-spacing: .05em; color: var(--accent-warm); margin: 1rem 0 .35rem; text-transform: uppercase; }
.nav-list { list-style: none; padding: 0; margin: 0; }
.nav-list li { margin: .18rem 0; }
.nav-list a {
  display: block; padding: .28rem .48rem; border-radius: .34rem;
  color: var(--ink); text-decoration: none; line-height: 1.38;
}
.nav-list a:hover { background: #EDE8DD; color: var(--accent); }
.nav-list a.active { background: var(--accent); color: #fff; font-weight: 650; }
.nav-planned { display: block; padding: .22rem .48rem; color: #8A8378; font-size: .84rem; }
.toc-sub { list-style: none; padding-left: .8rem; margin: .2rem 0 .45rem; border-left: 2px solid var(--line); }
.toc-sub a { font-size: .82rem; color: var(--muted); padding: .16rem .4rem; }
.main { max-width: 900px; width: 100%; margin: 0 auto; padding: 1.8rem clamp(1.2rem, 3.2vw, 2.8rem) 3.6rem; background: var(--panel); border-left: 1px solid var(--line); border-right: 1px solid var(--line); }
.breadcrumb { font-size: .86rem; color: var(--muted); padding-bottom: .8rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }
.breadcrumb a { color: var(--accent); text-decoration: none; }
.lang-pill { display: inline-flex; gap: .38rem; align-items: center; }
.lang-pill a { padding: .12rem .48rem; border: 1px solid var(--line); border-radius: 999px; background: var(--panel-soft); font-size: .82rem; }
.lang-pill a:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
h1 { font-size: clamp(1.65rem, 3vw, 2.15rem); line-height: 1.22; margin: 0 0 1rem; color: #121518; }
h2 { font-size: 1.38rem; margin: 2.1rem 0 .75rem; padding-bottom: .32rem; border-bottom: 1.5px solid var(--line); color: #16191D; }
h3 { font-size: 1.14rem; margin: 1.55rem 0 .55rem; color: #1E2329; }
h4 { font-size: 1.02rem; margin: 1.2rem 0 .4rem; color: #2D333B; }
p { margin: .78rem 0; }
a { color: var(--accent); text-underline-offset: .2em; }
blockquote { margin: 1rem 0; padding: .75rem 1rem; background: #F5F7F5; border-left: 3.5px solid var(--ok); border-radius: .32rem; color: #262A30; }
blockquote p { margin: .35rem 0; }
pre { background: var(--code-bg); border: 1px solid var(--line); border-radius: .42rem; padding: .85rem 1rem; overflow-x: auto; font-size: .88rem; line-height: 1.5; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .9em; background: var(--code-bg); padding: .1rem .32rem; border-radius: .24rem; }
pre code { background: none; padding: 0; }
table { width: 100%; border-collapse: collapse; margin: 1rem 0 1.2rem; font-size: .92rem; border-top: 1.5px solid #2A2E34; border-bottom: 1.5px solid #2A2E34; }
th, td { padding: .48rem .6rem; border-bottom: 1px solid #E4DFD4; text-align: left; vertical-align: top; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; }
img { max-width: 100%; height: auto; display: block; margin: 1rem auto; border: 1px solid var(--line); border-radius: .35rem; background: #fff; }
audio { width: 100%; max-width: 520px; margin: .4rem 0; display: block; }
.pager { display: flex; justify-content: space-between; gap: 1rem; margin-top: 2.5rem; padding-top: 1.1rem; border-top: 1px solid var(--line); font-size: .94rem; }
.pager a { text-decoration: none; font-weight: 600; }
.footer-meta { margin-top: 1.8rem; font-size: .82rem; color: var(--muted); border-top: 1px dashed var(--line); padding-top: .8rem; }
mjx-container[display="true"] { overflow-x: auto; overflow-y: hidden; padding: .25rem 0; }
@media (max-width: 920px) {
  .layout { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--line); }
  .main { border: none; }
}
"""

HEADING_HTML_RE = re.compile(r"<h([2-4])>(.*?)</h\1>", re.S)
NUM_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\b")


def strip_tags(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


def heading_id_for(level: int, inner_html: str, seen: Counter) -> str:
    plain = strip_tags(inner_html)
    m = NUM_PREFIX_RE.match(plain)
    if m:
        base = "sec-" + m.group(1).replace(".", "-")
    else:
        slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", plain).strip("-").lower()
        base = f"h{level}-{slug[:36]}" if slug else f"h{level}-section"
    seen[base] += 1
    return base if seen[base] == 1 else f"{base}-{seen[base]}"


def assign_heading_ids(html_body: str) -> tuple[str, list[tuple[int, str, str]]]:
    seen: Counter = Counter()
    toc: list[tuple[int, str, str]] = []

    def repl(match: re.Match) -> str:
        level = int(match.group(1))
        inner = match.group(2)
        hid = heading_id_for(level, inner, seen)
        toc.append((level, hid, strip_tags(inner)))
        return f'<h{level} id="{hid}">{inner}</h{level}>'

    updated = HEADING_HTML_RE.sub(repl, html_body)
    return updated, toc


def rewrite_links_for_site(html_body: str, manifest: dict, *, in_research: bool = False) -> str:
    chapter_map = {ch["file"]: ch["html"] for ch in manifest["chapters"] if ch.get("authored")}
    research_map = {hb["file"]: hb["html"] for hb in manifest["research_handbooks"] if hb.get("authored")}

    def fix_href(match: re.Match) -> str:
        attr, quote_ch, href = match.group(1), match.group(2), match.group(3)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        base, frag = (href.split("#", 1) + [""])[:2]
        frag_part = f"#{frag}" if frag else ""
        if not in_research:
            if base in chapter_map:
                return f'{attr}={quote_ch}{chapter_map[base]}{frag_part}{quote_ch}'
            if base.startswith("chapters/") and base[len("chapters/"):] in chapter_map:
                return f'{attr}={quote_ch}{chapter_map[base[len("chapters/"):]]}{frag_part}{quote_ch}'
            if base == "../codes/chapters/ch00/research/README.md":
                return f'{attr}={quote_ch}research/index.html{frag_part}{quote_ch}'
            if base.startswith("../codes/chapters/ch00/research/"):
                fname = Path(base).name
                if fname in research_map:
                    return f'{attr}={quote_ch}research/{research_map[fname]}{frag_part}{quote_ch}'
        else:
            if base in research_map:
                return f'{attr}={quote_ch}{research_map[base]}{frag_part}{quote_ch}'
            if base.startswith("../../../../chapters/"):
                fname = Path(base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}../{chapter_map[fname]}{frag_part}{quote_ch}'
            if base.startswith("../../../../"):
                return f'{attr}={quote_ch}../../{base[len("../../../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../") and not base.startswith("../../"):
                return f'{attr}={quote_ch}../../codes/chapters/ch00/{base[len("../"):]}{frag_part}{quote_ch}'
        return match.group(0)

    return re.sub(r'(href|src)=(["\'])([^"\']+)\2', fix_href, html_body)


def render_sidebar(manifest: dict, current_html: str, toc: list[tuple[int, str, str]], *, in_research: bool = False) -> str:
    prefix = "../" if in_research else ""
    parts_html = [
        f'<a class="brand" href="{prefix}index.html">{escape(manifest["short_title_zh"])}</a>',
        f'<p class="brand-sub">Phase: {escape(manifest["phase"])} · 零 GPU 教学实验台</p>',
    ]
    current_part = None
    in_list = False
    for ch in manifest["chapters"]:
        if ch["part_zh"] != current_part:
            if in_list:
                parts_html.append("</ul>")
            current_part = ch["part_zh"]
            parts_html.append(f'<div class="nav-part">{escape(current_part)}</div><ul class="nav-list">')
            in_list = True
        if ch.get("authored"):
            active = (not in_research) and (ch["html"] == current_html)
            cls = ' class="active"' if active else ""
            parts_html.append(f'<li><a href="{prefix}{ch["html"]}"{cls}>{escape(ch["title_zh"])}</a>')
            if active and toc:
                parts_html.append('<ul class="toc-sub">')
                for level, hid, label in toc:
                    if level <= 3:
                        parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                parts_html.append("</ul>")
            parts_html.append("</li>")
        else:
            parts_html.append(f'<li><span class="nav-planned">{escape(ch["title_zh"])}（规划中）</span></li>')
    if in_list:
        parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">Layer-2 源码复现手册</div><ul class="nav-list">')
    for hb in manifest["research_handbooks"]:
        if hb.get("authored"):
            active = in_research and (hb["html"] == current_html)
            cls = ' class="active"' if active else ""
            href = hb["html"] if in_research else f'research/{hb["html"]}'
            parts_html.append(f'<li><a href="{href}"{cls}>{escape(hb["title_zh"])}</a></li>')
        else:
            parts_html.append(f'<li><span class="nav-planned">{escape(hb["title_zh"])}（规划中）</span></li>')
    parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">免安装浏览器实验室</div><ul class="nav-list">')
    for lab in manifest["browser_labs"]:
        if lab.get("authored"):
            lab_prefix = "../../" if in_research else "../"
            parts_html.append(f'<li><a href="{lab_prefix}{lab["file"]}">{escape(lab["title_zh"])}</a></li>')
    parts_html.append("</ul>")
    return "\n".join(parts_html)


def site_source_digest(manifest: dict) -> str:
    h = hashlib.sha256()
    paths = [
        ROOT / "scripts" / "book_manifest.json",
        ROOT / "scripts" / "build_site.py",
        ROOT / "scripts" / "build_markdown_helpers.py",
        INLINE_LAYOUT_PATH,
    ]
    for ch in authored_chapters(manifest):
        paths.append(SRC / ch["file"])
    for hb in authored_research(manifest):
        paths.append(RESEARCH_SRC / hb["file"])
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def render_page(
    *,
    title: str,
    body_html: str,
    sidebar_html: str,
    breadcrumb_label: str,
    digest: str,
    en_counterpart_rel: str = "../site_en/index.html",
    pager_html: str = "",
    in_research: bool = False,
) -> str:
    prefix = "../" if in_research else ""
    mathjax_local = f"{prefix}../scripts/vendor/mathjax-3.2.2/tex-svg.js"
    inline_js = INLINE_LAYOUT_PATH.read_text(encoding="utf-8")
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="tutorial-source-digest" content="{digest}">
<title>{escape(title)} · 全模态与语音语言模型教程</title>
<style>{SITE_CSS}</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]], displayMath: [["$$", "$$"]] }},
  svg: {{ fontCache: "global" }}
}};
</script>
<script defer src="{mathjax_local}"></script>
</head>
<body>
<div class="layout">
  <aside class="sidebar" aria-label="全书目录导航">
    {sidebar_html}
  </aside>
  <main class="main">
    <nav class="breadcrumb" aria-label="当前位置">
      <span><a href="{prefix}index.html">首页</a> / {escape(breadcrumb_label)}</span>
      <span class="lang-pill">
        <a href="{escape(en_counterpart_rel)}">English</a>
        <a href="{prefix}../dist/omni-lm-tutorial.pdf">下载合订本 PDF</a>
      </span>
    </nav>
    {body_html}
    {pager_html}
    <footer class="footer-meta">
      代码采用 MIT 许可，正文与插图采用 CC BY-NC-SA 4.0 许可 · 构建指纹 <code>{digest}</code>
    </footer>
  </main>
</div>
<script>{inline_js}</script>
</body>
</html>
"""
    validate_url_schemes(page)
    return page


def build() -> int:
    manifest = load_manifest()
    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    digest = site_source_digest(manifest)

    tmp_dir = Path(tempfile.mkdtemp(prefix=".site-build-", dir=ROOT))
    try:
        (tmp_dir / "research").mkdir(parents=True, exist_ok=True)
        for idx, ch in enumerate(chapters):
            md_path = SRC / ch["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=False)
            html_body, toc = assign_heading_ids(html_body)
            sidebar = render_sidebar(manifest, ch["html"], toc, in_research=False)

            pager = ""
            if idx > 0:
                prev_ch = chapters[idx - 1]
                prev_link = f'<a href="{prev_ch["html"]}">← {escape(prev_ch["title_zh"])}</a>'
                next_link = (
                    f'<a href="{chapters[idx + 1]["html"]}">{escape(chapters[idx + 1]["title_zh"])} →</a>'
                    if idx + 1 < len(chapters) else "<span></span>"
                )
                pager = f'<nav class="pager" aria-label="章节翻页">{prev_link}{next_link}</nav>'

            page_html = render_page(
                title=ch["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=ch["title_zh"],
                digest=digest,
                en_counterpart_rel=f'../site_en/{ch["html"]}',
                pager_html=pager,
                in_research=False,
            )
            (tmp_dir / ch["html"]).write_text(page_html, encoding="utf-8")

        for hb in handbooks:
            md_path = RESEARCH_SRC / hb["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=True)
            html_body, toc = assign_heading_ids(html_body)
            sidebar = render_sidebar(manifest, hb["html"], toc, in_research=True)
            page_html = render_page(
                title=hb["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f'源码手册 / {hb["title_zh"]}',
                digest=digest,
                en_counterpart_rel=f'../../site_en/research/{hb["html"]}',
                in_research=True,
            )
            (tmp_dir / "research" / hb["html"]).write_text(page_html, encoding="utf-8")

        backup = None
        if OUT.exists():
            backup = Path(tempfile.mkdtemp(prefix=".publish-backup-", dir=ROOT)) / "site"
            shutil.move(str(OUT), str(backup))
        try:
            shutil.move(str(tmp_dir), str(OUT))
        except Exception:
            if backup and backup.exists():
                shutil.move(str(backup), str(OUT))
            raise
        finally:
            if backup and backup.parent.exists():
                shutil.rmtree(backup.parent, ignore_errors=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Built site/: {len(chapters)} chapters + {len(handbooks)} research pages (digest={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
