#!/usr/bin/env python3
"""Manifest-driven English static course website builder (site_en/).

Usage (from repository root):
    .venv/bin/python scripts/build_site_en.py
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
    validate_url_schemes,
)
from scripts.build_site import (
    LEGACY_HTML_REDIRECTS,
    load_redirect_spec,
    render_in_page_fragment_redirect_script,
    _render_legacy_redirect_html,
    render_legacy_redirect_html,
    COURSE_HOME_FILES,
    INLINE_LAYOUT_PATH,
    SITE_CSS,
    WEB_MATH_FIT_JS,
    anchor_numbered_equations,
    assign_heading_ids,
    enhance_body_html,
    enhance_details,
    enhance_tables,
    inject_audio_players,
    link_equation_references,
    link_figure_references,
    load_course_home,
    render_markdown,
    render_topbar,
    wrap_and_anchor_figures,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import (
    authored_chapters,
    authored_research,
    load_manifest,
)

SRC_EN = ROOT / "chapters_en"
RESEARCH_SRC_EN = ROOT / "codes" / "chapters" / "ch00" / "research_en"
OUT_EN = ROOT / "site_en"
COURSE_HOME_EN_ROOT = ROOT / "scripts" / "course_home_en"

PART_EN_MAP = {
    "导读与预备": "Overview & Foundations",
    "第一部分 · 底层原理与核心架构": "Part I · Core Principles & Architectures",
    "第二部分 · 核心任务体系": "Part II · Core Speech & Audio Tasks",
    "第三部分 · 训练、实时对话与生产工程": "Part III · Training, Full-Duplex Dialogue & Production",
    "第四部分 · 前沿扩展专题": "Part IV · Frontier Extension Topics",
    "第五部分 · 附录工具箱": "Part V · Appendix Toolbox",
}

HB_TITLE_EN = {
    "hb00": "Source & GPU Reproduction Handbooks Index",
    "hb01": "HB-01 · Neural Audio Codecs & Speech Tokenizers",
    "hb02": "HB-02 · ASR, TTS & Open-Weight Omni Inference",
    "hb03": "HB-03 · Pre-Training, SFT & Audio RL (ms-swift / verl-omni)",
    "hb04": "HB-04 · Streaming Serving, llama.cpp-omni & Gander / LiveKit",
    "hb05": "HB-05 · 338 Zero-GPU Exercises, 112 Audio Clips & 6 Browser Labs",
    "hb06": "HB-06 · Corpora Catalog, 2026-12 Snapshots & 251-Repo Licenses",
    "hb07": "HB-07 · End-to-End Capstone: WebRTC Voice Agent & Omni LoRA",
}

LAB_TITLE_EN = {
    "lab01": "Lab 1 · Mel Spectrogram & RVQ Bitrate-Distortion",
    "lab02": "Lab 2 · Multi-Stream Delay Pattern & 3D TMRoPE",
    "lab03": "Lab 3 · OT-CFM Flow Matching, CFG & Few-Step Distillation",
    "lab04": "Lab 4 · Full-Duplex Barge-In, Backchannels & V2V Latency",
    "lab05": "Lab 5 · GRPO/GSPO, DiffRO & DuplexPO Alignment",
    "lab06": "Lab 6 · Heterogeneous Quantization, VRAM & FOA Spatial Collapse",
}

SITE_EN_EXTRA_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Roboto, Arial, sans-serif; }
.lang-pill { display: inline-flex; gap: .35rem; align-items: center; }
.lang-pill a { padding: .12rem .48rem; border: 1px solid var(--line); border-radius: 999px; background: var(--panel-soft); font-size: .82rem; }
.lang-pill a:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
"""


def rewrite_links_for_site_en(html_body: str, manifest: dict, *, in_research: bool = False) -> str:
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
            if base.startswith(("chapters_en/", "chapters/")):
                fname = Path(base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}{chapter_map[fname]}{frag_part}{quote_ch}'
            if base in ("../codes/chapters/ch00/research_en/README.md", "../codes/chapters/ch00/research/README.md"):
                return f'{attr}={quote_ch}research/index.html{frag_part}{quote_ch}'
            if base.startswith(("../codes/chapters/ch00/research_en/", "../codes/chapters/ch00/research/")):
                fname = Path(base).name
                if fname in research_map:
                    return f'{attr}={quote_ch}research/{research_map[fname]}{frag_part}{quote_ch}'
            if base.startswith("../assets/readme/lab/lab0") and base.endswith(".html"):
                return f'{attr}={quote_ch}{base}?lang=en{frag_part}{quote_ch}'
        else:
            if base in research_map:
                return f'{attr}={quote_ch}{research_map[base]}{frag_part}{quote_ch}'
            if base.startswith(("../../../../chapters_en/", "../../../../chapters/")):
                fname = Path(base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}../{chapter_map[fname]}{frag_part}{quote_ch}'
            if base.startswith("../../../../assets/readme/lab/lab0") and base.endswith(".html"):
                return f'{attr}={quote_ch}../../{base[len("../../../../"):]}?lang=en{frag_part}{quote_ch}'
            if base.startswith("../../../../"):
                return f'{attr}={quote_ch}../../{base[len("../../../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../../../"):
                return f'{attr}={quote_ch}../../codes/{base[len("../../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../../"):
                return f'{attr}={quote_ch}../../codes/chapters/{base[len("../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../"):
                return f'{attr}={quote_ch}../../codes/chapters/ch00/{base[len("../"):]}{frag_part}{quote_ch}'
        return match.group(0)

    return re.sub(r'(href|src)=(["\'])([^"\']+)\2', fix_href, html_body)


def render_sidebar_en(
    manifest: dict, current_html: str, toc: list[tuple[int, str, str]], *, in_research: bool = False
) -> str:
    prefix = "../" if in_research else ""
    parts_html = [
        f'<a class="brand" href="{prefix}index.html">{escape(manifest["short_title_en"])}</a>',
        '<p class="brand-sub">Bilingual Edition · Zero-GPU Textbook &amp; Lab · Cutoff 2026-12-15</p>',
        '<details class="sidebar-drawer" open>',
        '<summary class="sidebar-toggle">Chapters &amp; Lab Navigation</summary>',
        '<nav class="sidebar-nav" aria-label="Chapters and Lab Navigation">',
    ]
    current_part = None
    in_list = False
    for ch in manifest["chapters"]:
        part_label = ch.get("part_en") or PART_EN_MAP.get(ch["part_zh"], ch["part_zh"])
        if part_label != current_part:
            if in_list:
                parts_html.append("</ul>")
            current_part = part_label
            parts_html.append(f'<div class="nav-part">{escape(current_part)}</div><ul class="nav-list">')
            in_list = True
        title = ch.get("title_en") or ch["title_zh"]
        if ch.get("authored"):
            active = (not in_research) and (ch["html"] == current_html)
            cls = ' class="active"' if active else ""
            parts_html.append(f'<li><a href="{prefix}{ch["html"]}"{cls}>{escape(title)}</a>')
            if active and toc:
                parts_html.append('<ul class="toc-sub">')
                for level, hid, label in toc:
                    if level <= 3:
                        parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                parts_html.append("</ul>")
            parts_html.append("</li>")
        else:
            parts_html.append(f'<li><span class="nav-planned">{escape(title)} (Planned)</span></li>')
    if in_list:
        parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">Layer-2 Source Handbooks</div><ul class="nav-list">')
    for hb in manifest["research_handbooks"]:
        title = hb.get("title_en") or HB_TITLE_EN.get(hb["id"], hb["title_zh"])
        if hb.get("authored"):
            active = in_research and (hb["html"] == current_html)
            cls = ' class="active"' if active else ""
            href = hb["html"] if in_research else f'research/{hb["html"]}'
            parts_html.append(f'<li><a href="{href}"{cls}>{escape(title)}</a></li>')
    parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">Zero-Install Browser Labs</div><ul class="nav-list">')
    for lab in manifest["browser_labs"]:
        if lab.get("authored"):
            title = lab.get("title_en") or LAB_TITLE_EN.get(lab["id"], lab["title_zh"])
            lab_prefix = "../../" if in_research else "../"
            parts_html.append(f'<li><a href="{lab_prefix}{lab["file"]}?lang=en">{escape(title)}</a></li>')
    parts_html.append("</ul>")
    parts_html.append("</nav></details>")
    return "\n".join(parts_html)


def site_en_source_digest(manifest: dict, *, root: Path = ROOT) -> str:
    base = Path(root)
    h = hashlib.sha256()
    paths = [
        base / "scripts" / "book_manifest.json",
        base / "scripts" / "legacy_redirects.json",
        base / "scripts" / "legacy_redirects.py",
        base / "scripts" / "build_site.py",
        base / "scripts" / "build_site_en.py",
        base / "scripts" / "shared_content_render.py",
        base / "scripts" / "build_markdown_helpers.py",
        base / "scripts" / "site_search.py",
        base / "docs" / "glossary.md",
        base / "scripts" / "inline_layout.js",
    ]
    course_home_en_root = base / "scripts" / "course_home_en"
    for name in COURSE_HOME_FILES:
        candidate = course_home_en_root / name
        if candidate.is_file():
            paths.append(candidate)
    for ch in authored_chapters(manifest):
        paths.append(base / "chapters_en" / ch["file"])
    for hb in authored_research(manifest):
        paths.append(base / "codes" / "chapters" / "ch00" / "research_en" / hb["file"])
    paths.extend(publication_assets(base, manifest, english=True))
    for p in paths:
        h.update(p.relative_to(base).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def render_page_en(
    *,
    title: str,
    body_html: str,
    sidebar_html: str,
    breadcrumb_label: str,
    digest: str,
    zh_counterpart_rel: str,
    pager_html: str = "",
    in_research: bool = False,
    course_home: tuple[str, str, str] | None = None,
    site_title: str = "Omni & Speech LM Tutorial",
    topbar_html: str | None = None,
) -> str:
    prefix = "../" if in_research else ""
    mathjax_local = f"{prefix}../scripts/vendor/mathjax-3.2.2/tex-svg.js"
    inline_js = INLINE_LAYOUT_PATH.read_text(encoding="utf-8")
    body_class = ""
    course_html = ""
    extra_css = ""
    course_script_tag = ""
    if course_home is not None:
        course_html, home_css, home_js = course_home
        body_class = ' class="course-page"'
        if home_css:
            extra_css = "\n" + home_css
        if home_js:
            course_script_tag = f"\n<script>{home_js}</script>"
        if re.search(r"<h1\b", course_html, re.I):
            body_html = re.sub(r"<h1(\b[^>]*>.*?)</h1>", r"<h2\1</h2>", body_html, count=1, flags=re.S)
    if topbar_html is None:
        topbar_html = render_topbar(
            load_manifest(),
            in_research=in_research,
            counterpart_rel=zh_counterpart_rel,
            english=True,
        )
    main_open = '<main class="main">' if course_home is not None else '<main class="main" id="main-content" tabindex="-1">'
    content_open = '<div id="main-content" class="content" tabindex="-1">' if course_home is not None else '<div class="content">'
    course_block = f"\n    {course_html}" if course_html.strip() else ""
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="tutorial-source-digest" content="{digest}">
<title>{escape(title)} · {escape(site_title)}</title>
<style>{SITE_CSS}\n{SITE_EN_EXTRA_CSS}{extra_css}</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]], displayMath: [["$$", "$$"]] }},
  svg: {{ fontCache: "global" }},
  startup: {{
    pageReady: function () {{
      return MathJax.startup.defaultPageReady().then(function () {{
        if (window.OmniTutorialLayout) window.OmniTutorialLayout.apply();
        if (window.fitWideDisplayMath) window.fitWideDisplayMath();
      }});
    }}
  }}
}};
</script>
<script defer src="{mathjax_local}"></script>
</head>
<body{body_class}>
<a class="skip-link" href="#main-content">Skip to main content</a>
<div class="layout">
  <aside class="sidebar" aria-label="Book Navigation">
    {sidebar_html}
  </aside>
  <script>(function(){{if(window.matchMedia&&window.matchMedia("(max-width: 920px)").matches){{var d=document.querySelector(".sidebar-drawer");if(d)d.removeAttribute("open");}}}})();</script>
  <div class="page-col">
  {topbar_html}
  {main_open}{course_block}
    <nav class="breadcrumb" aria-label="Breadcrumb">
      <span><a href="{prefix}index.html">Home</a> / {escape(breadcrumb_label)}</span>
      <span class="lang-pill">
        <a href="{escape(zh_counterpart_rel)}" lang="zh-CN" hreflang="zh-CN">简体中文</a>
        <a href="{prefix}../dist/omni-lm-tutorial-en.pdf">Download PDF (EN)</a>
      </span>
    </nav>
    {content_open}
      {body_html}
    </div>
    {pager_html}
    <footer class="footer-meta">
      <div>Information cutoff: 2026-12-15</div>
      <div>Code licensed under MIT; prose &amp; figures under CC BY-NC-SA 4.0 · Build digest <code>{digest}</code></div>
    </footer>
  </main>
  </div>
</div>
<script>{inline_js}</script><script>{WEB_MATH_FIT_JS}</script>{course_script_tag}
<script defer src="{prefix}site_search.js"></script>
</body>
</html>
"""
    validate_url_schemes(page)
    return page


def build() -> int:
    manifest = load_manifest()
    redirect_spec = load_redirect_spec(manifest=manifest)
    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    digest = site_en_source_digest(manifest)
    course_home = load_course_home(COURSE_HOME_EN_ROOT)

    tmp_dir = Path(tempfile.mkdtemp(prefix=".site-en-build-", dir=ROOT))
    os.chmod(tmp_dir, 0o755)
    try:
        (tmp_dir / "research").mkdir(parents=True, exist_ok=True)
        os.chmod(tmp_dir / "research", 0o755)
        for idx, ch in enumerate(chapters):
            md_path = SRC_EN / ch["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site_en(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=True)
            sidebar = render_sidebar_en(manifest, ch["html"], toc, in_research=False)

            pager = ""
            if idx > 0:
                prev_ch = chapters[idx - 1]
                prev_link = f'<a href="{prev_ch["html"]}">← {escape(prev_ch["title_en"])}</a>'
                next_link = (
                    f'<a href="{chapters[idx + 1]["html"]}">{escape(chapters[idx + 1]["title_en"])} →</a>'
                    if idx + 1 < len(chapters) else "<span></span>"
                )
                pager = f'<nav class="pager" aria-label="Chapter Pagination">{prev_link}{next_link}</nav>'

            page_html = render_page_en(
                title=ch["title_en"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=ch["title_en"],
                digest=digest,
                zh_counterpart_rel=f'../site/{ch["html"]}',
                pager_html=pager,
                in_research=False,
                course_home=course_home if ch["html"] == "index.html" else None,
                site_title=manifest["short_title_en"],
                topbar_html=render_topbar(manifest, ch["html"], in_research=False, counterpart_rel=f'../site/{ch["html"]}', english=True),
            )
            in_page_js = render_in_page_fragment_redirect_script(
                ch["html"], redirect_spec["in_page_fragment_redirects"]
            )
            if in_page_js:
                page_html = page_html.replace("</body>", f"{in_page_js}\n</body>", 1)
            (tmp_dir / ch["html"]).write_text(page_html, encoding="utf-8")

        for hb in handbooks:
            md_path = RESEARCH_SRC_EN / hb["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site_en(html_body, manifest, in_research=True)
            html_body, toc = enhance_body_html(html_body, english=True)
            sidebar = render_sidebar_en(manifest, hb["html"], toc, in_research=True)
            title = hb.get("title_en") or HB_TITLE_EN.get(hb["id"], hb["title_zh"])
            page_html = render_page_en(
                title=title,
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f"Research Handbooks / {title}",
                digest=digest,
                zh_counterpart_rel=f'../../site/research/{hb["html"]}',
                in_research=True,
                site_title=manifest["short_title_en"],
                topbar_html=render_topbar(manifest, hb["html"], in_research=True, counterpart_rel=f'../../site/research/{hb["html"]}', english=True),
            )
            (tmp_dir / "research" / hb["html"]).write_text(page_html, encoding="utf-8")

        from scripts import site_search
        site_search.build_search_assets(tmp_dir, manifest, english=True, root=ROOT, site_digest=digest)

        for old_html in redirect_spec["active_redirects"]:
            (tmp_dir / old_html).write_text(
                _render_legacy_redirect_html(
                    old_html,
                    english=True,
                    active_redirects=redirect_spec["active_redirects"],
                ),
                encoding="utf-8",
            )

        backup = None
        if OUT_EN.exists():
            backup = Path(tempfile.mkdtemp(prefix=".publish-backup-", dir=ROOT)) / "site_en"
            shutil.move(str(OUT_EN), str(backup))
        try:
            shutil.move(str(tmp_dir), str(OUT_EN))
        except Exception:
            if backup and backup.exists():
                shutil.move(str(backup), str(OUT_EN))
            raise
        finally:
            if backup and backup.parent.exists():
                shutil.rmtree(backup.parent, ignore_errors=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Built site_en/: {len(chapters)} chapters + {len(handbooks)} research pages (digest={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
