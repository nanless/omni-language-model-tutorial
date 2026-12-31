#!/usr/bin/env python3
"""Shared frontend shell & asset bundler for the offline course website (`site/` and `site_en/`).

Provides the unified API consumed by `scripts/build_site.py`, `scripts/build_site_en.py`,
and standalone pages (`labs.html`, `glossary.html`, `ecosystem.html`):
    - `copy_site_assets(site_dir, rel_prefix)`
    - `render_topbar(active_tab, lang, rel_prefix, ...)`
    - `site_head_links(rel_prefix, ...)`
    - `site_body_scripts(rel_prefix, ...)`
    - `render_page_tools_bar(lang)`
"""
from __future__ import annotations

from html import escape
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
SITE_ASSETS_SRC = Path(__file__).resolve().parent / "site_assets"
SITE_ASSET_FILES: tuple[str, ...] = ("site.css", "site.js", "highlight.js")
GITHUB_REPO_URL = "https://github.com/nanless/omni-language-model-tutorial"

_SEARCH_ICON_SVG = (
    '<svg class="topnav-search-icon" viewBox="0 0 16 16" width="13" height="13" '
    'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="7" cy="7" r="4.8"/>'
    '<path d="M10.7 10.7 14 14"/></svg>'
)

_GITHUB_ICON_SVG = (
    '<svg class="topnav-github-icon" viewBox="0 0 16 16" width="14" height="14" '
    'fill="currentColor" aria-hidden="true">'
    '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
    '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 '
    '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
    '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 '
    '1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 '
    '3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 '
    '8c0-4.42-3.58-8-8-8z"/></svg>'
)

# Pre-paint anti-FOUC theme, content-zoom & reading-mode bootstrap (tiny inline snippet)
_THEME_PREPAINT_JS = (
    "(function(){try{"
    "var r=document.documentElement;"
    "var t=localStorage.getItem('omni_tutorial_theme');"
    "if(t==='dark'||t==='light')r.dataset.theme=t;"
    "var z=parseInt(localStorage.getItem('omni_content_zoom')||'',10);"
    "if(z>=70&&z<=150&&z!==100){"
    "r.dataset.contentZoom=String(z);"
    "r.style.setProperty('--omni-content-zoom',String(z/100));"
    "}"
    "var d='';"
    "var m=localStorage.getItem('omni_reading_mode')||'';"
    "var raw=localStorage.getItem('omni_progress_v1');"
    "if(raw){var p=JSON.parse(raw);"
    "if(p&&typeof p.readingMode==='string'&&!m)m=p.readingMode;"
    "if(p&&typeof p.readingDepth==='string')d=p.readingDepth;}"
    "if(!d&&localStorage.getItem('omni_tutorial_beginner')==='1')d='beginner';"
    "if(d==='beginner'||d==='delta'||d==='full'){"
    "r.dataset.readingDepth=d;"
    "if(d==='beginner')r.classList.add('beginner-mode');"
    "}"
    "if(m!=='compact'&&m!=='full')m=(d==='full')?'full':'compact';"
    "r.dataset.readingMode=m;"
    "}catch(e){try{document.documentElement.dataset.readingMode='compact';}catch(_){}}})();"
)


def _norm_prefix(rel_prefix: str) -> str:
    if not rel_prefix:
        return ""
    p = str(rel_prefix).replace("\\", "/")
    if p == ".":
        return ""
    if p.startswith("./"):
        p = p[2:]
    return p if (not p or p.endswith("/")) else f"{p}/"


def resolve_asset_prefix(
    rel_prefix: str = "",
    *,
    asset_prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
) -> str:
    """Resolve relative asset prefix (``""`` / ``"../"`` / ``"../../"``) deterministically."""
    if asset_prefix:
        return _norm_prefix(asset_prefix)
    if page_depth is not None:
        depth = max(0, int(page_depth))
        return "../" * depth
    norm_rel = _norm_prefix(rel_prefix)
    if norm_rel:
        return norm_rel
    norm_cur = str(current_html or "").replace("\\", "/").strip()
    while norm_cur.startswith("./"):
        norm_cur = norm_cur[2:]
    norm_cur = norm_cur.lstrip("/")
    if "/" in norm_cur:
        depth = norm_cur.count("/")
        return "../" * depth
    return ""


def render_html_open(
    lang: str = "zh",
    *,
    rel_prefix: str = "",
    asset_prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
    extra_attrs: dict[str, str] | None = None,
) -> str:
    """Render ``<html lang="..." data-asset-prefix="...">`` for depth 0/1/2+ pages."""
    english = str(lang).lower().startswith("en")
    lang_attr = "en" if english else "zh-CN"
    resolved = resolve_asset_prefix(
        rel_prefix,
        asset_prefix=asset_prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    attrs = [f'lang="{lang_attr}"', f'data-asset-prefix="{escape(resolved, quote=True)}"']
    if extra_attrs:
        for k, v in extra_attrs.items():
            if k in ("lang", "data-asset-prefix"):
                continue
            attrs.append(f'{escape(str(k), quote=True)}="{escape(str(v), quote=True)}"')
    return f"<html {' '.join(attrs)}>"


def copy_site_assets(site_dir: str | Path, rel_prefix: str = "") -> list[Path]:
    """Copy shared `site.css`, `site.js`, and `highlight.js` into `<site_dir>/assets/`.

    Args:
        site_dir: Root build directory for the site (e.g. `site/` or a staging temp dir).
        rel_prefix: Optional caller-passed site prefix (retained for contract parity; files
            are always written strictly inside `<site_dir>/assets/`).

    Returns:
        List of destination paths written under `<site_dir>/assets/`.
    """
    _ = rel_prefix
    base = Path(site_dir)
    dest_dir = base / "assets"
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fname in SITE_ASSET_FILES:
        src = SITE_ASSETS_SRC / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing site asset source: {src}")
        dst = dest_dir / fname
        shutil.copyfile(src, dst)
        written.append(dst)
    return written


def render_topbar(
    active_tab: str = "home",
    lang: str = "zh",
    rel_prefix: str = "",
    *,
    manifest: dict | None = None,
    counterpart_href: str | None = None,
    current_html: str = "",
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Render the streamlined 5-entry top navigation bar with global reading-mode switch.

    Primary left navigation strictly contains 5 direct entries:
        ZH: `首页` (index.html) | `课程大纲` (00_overview.html) | `实验室` (labs.html) |
            `生态选型` (ecosystem.html) | `术语问答` (glossary.html)
        EN: `Home` | `Syllabus` | `Labs` | `Ecosystem` | `Glossary`
    Right controls (6):
        `精简阅读 / 完整展开` (`Compact / Full`) | `搜索/提问 /` | `EN`/`ZH` | `- / 100% / +` | `暗黑`/`Dark` | `GitHub`
    """
    _ = manifest
    english = str(lang).lower().startswith("en")
    prefix = resolve_asset_prefix(
        rel_prefix,
        asset_prefix=asset_prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    repo_prefix = f"{prefix}../"
    active = str(active_tab or "").strip().lower()
    norm_cur_raw = str(current_html or "").replace("\\", "/").strip()
    while norm_cur_raw.startswith("./"):
        norm_cur_raw = norm_cur_raw[2:]
    norm_cur_raw = norm_cur_raw.lstrip("/")
    cur_page = norm_cur_raw.lower()

    if counterpart_href is None:
        other_site = "site" if english else "site_en"
        if cur_page == "architectures.html" or (not cur_page and active == "architectures"):
            target_name = "architectures.html"
        else:
            target_name = norm_cur_raw or "index.html"
        counterpart_href = f"{repo_prefix}{other_site}/{target_name}"

    if english:
        nav_aria = "Primary navigation"
        rail_label = "Menu"
        home_lbl = "Home"
        overview_lbl = "Syllabus"
        labs_lbl = "Labs"
        eco_lbl = "Ecosystem"
        gloss_lbl = "Glossary"
        compact_lbl = "Compact"
        full_lbl = "Full"
        depth_aria = "Toggle reading density: currently Compact (skippable math deep-dives collapsed); click for Full"
        depth_title = "Compact: collapse [Deep Math · Skippable] blocks; Full: expand all derivations"
        search_lbl = "Search / Q&A"
        search_aria = "Open offline full-text search and Q&A (shortcut / or Ctrl+K)"
        lang_lbl = "ZH"
        lang_code = "zh-CN"
        lang_aria = "Switch to Chinese edition"
        dark_lbl = "Dark"
        dark_aria = "Toggle dark theme"
        zoom_group_aria = "Page content zoom"
        zoom_out_aria = "Zoom out content"
        zoom_out_title = "Zoom out content (Alt+-)"
        zoom_reset_aria = "Content zoom 100%, click to reset"
        zoom_reset_title = "Reset content zoom to 100% (Alt+0)"
        zoom_in_aria = "Zoom in content"
        zoom_in_title = "Zoom in content (Alt+=)"
        github_aria = "Open GitHub repository (opens in a new tab)"
    else:
        nav_aria = "主导航"
        rail_label = "目录"
        home_lbl = "首页"
        overview_lbl = "课程大纲"
        labs_lbl = "实验室"
        eco_lbl = "生态选型"
        gloss_lbl = "术语问答"
        compact_lbl = "精简阅读"
        full_lbl = "完整展开"
        depth_aria = "切换阅读模式：当前为精简阅读（已收起数学深潜块），点击切至完整展开"
        depth_title = "精简阅读：自动收起 [数学深潜·可跳过] 块；完整展开：展示全量推导"
        search_lbl = "搜索/提问"
        search_aria = "打开离线全文搜索与术语问答（快捷键 / 或 Ctrl+K）"
        lang_lbl = "EN"
        lang_code = "en"
        lang_aria = "切换到英文版"
        dark_lbl = "暗黑"
        dark_aria = "切换暗黑模式"
        zoom_group_aria = "页面内容整体缩放"
        zoom_out_aria = "缩小页面内容"
        zoom_out_title = "缩小页面内容（Alt+-）"
        zoom_reset_aria = "当前页面缩放 100%，点击重置为 100%"
        zoom_reset_title = "点击重置页面缩放为 100%（Alt+0）"
        zoom_in_aria = "放大页面内容"
        zoom_in_title = "放大页面内容（Alt+=）"
        github_aria = "打开 GitHub 开源仓库（新标签页）"

    if cur_page == "architectures.html" and active in ("", "home"):
        active = "architectures"
    elif not active:
        if cur_page == "index.html":
            active = "home"
        elif cur_page == "00_overview.html":
            active = "overview"
        elif cur_page == "labs.html":
            active = "labs"
        elif cur_page == "ecosystem.html" or cur_page.startswith("ecosystem/"):
            active = "ecosystem"
        elif cur_page == "glossary.html":
            active = "glossary"

    def _is_active(name: str) -> bool:
        if name == "overview":
            return active in ("overview", "syllabus", "curriculum")
        return active == name

    def _tab_attrs(name: str) -> str:
        if _is_active(name):
            return ' class="topnav-link is-active" aria-current="page"'
        return ' class="topnav-link"'

    return (
        '<header class="site-topbar">'
        f'<nav class="site-topnav" aria-label="{escape(nav_aria)}">'
        '<div class="topnav-left">'
        f'<button type="button" class="topnav-rail-btn" data-toggle-rail aria-expanded="false">{escape(rail_label)}</button>'
        '<div class="topnav-links">'
        f'<a{_tab_attrs("home")} href="{escape(prefix + "index.html")}"><span>{escape(home_lbl)}</span></a>'
        f'<a{_tab_attrs("overview")} href="{escape(prefix + "00_overview.html")}"><span>{escape(overview_lbl)}</span></a>'
        f'<a{_tab_attrs("labs")} href="{escape(prefix + "labs.html")}"><span>{escape(labs_lbl)}</span></a>'
        f'<a{_tab_attrs("ecosystem")} href="{escape(prefix + "ecosystem.html")}"><span>{escape(eco_lbl)}</span></a>'
        f'<a{_tab_attrs("glossary")} href="{escape(prefix + "glossary.html")}"><span>{escape(gloss_lbl)}</span></a>'
        "</div>"
        "</div>"
        '<div class="topnav-actions">'
        '<button type="button" class="topnav-depth-switch" data-toggle-reading-mode '
        'data-mode="compact" aria-pressed="false" '
        f'aria-label="{escape(depth_aria)}" title="{escape(depth_title)}">'
        f'<span class="depth-opt is-compact">{escape(compact_lbl)}</span>'
        '<span class="depth-sep" aria-hidden="true">/</span>'
        f'<span class="depth-opt is-full">{escape(full_lbl)}</span></button>'
        '<button type="button" class="topnav-search-btn" data-open-omni-search '
        f'aria-label="{escape(search_aria)}" aria-haspopup="dialog">'
        f'{_SEARCH_ICON_SVG}<span>{escape(search_lbl)}</span> <kbd>/</kbd></button>'
        f'<a class="topnav-lang" href="{escape(counterpart_href)}" '
        f'lang="{escape(lang_code)}" hreflang="{escape(lang_code)}" '
        f'aria-label="{escape(lang_aria)}">{escape(lang_lbl)}</a>'
        '<div class="topnav-zoom" role="group" '
        f'aria-label="{escape(zoom_group_aria)}">'
        '<button type="button" class="topnav-zoom-btn" data-zoom-step="-1" '
        f'aria-label="{escape(zoom_out_aria)}" title="{escape(zoom_out_title)}">&minus;</button>'
        '<button type="button" class="topnav-zoom-val" data-zoom-reset '
        f'aria-label="{escape(zoom_reset_aria)}" title="{escape(zoom_reset_title)}">100%</button>'
        '<button type="button" class="topnav-zoom-btn" data-zoom-step="1" '
        f'aria-label="{escape(zoom_in_aria)}" title="{escape(zoom_in_title)}">+</button>'
        '</div>'
        f'<button type="button" class="topnav-toggle-btn" data-toggle-theme aria-pressed="false" '
        f'aria-label="{escape(dark_aria)}">{escape(dark_lbl)}</button>'
        f'<a class="topnav-github" href="{escape(GITHUB_REPO_URL)}" target="_blank" '
        f'rel="noopener noreferrer" aria-label="{escape(github_aria)}" title="GitHub">'
        f'{_GITHUB_ICON_SVG}<span class="topnav-github-label">GitHub</span></a>'
        "</div>"
        "</nav>"
        "</header>"
    )


def site_head_links(
    rel_prefix: str = "",
    *,
    repo_root_rel: str | None = None,
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Return `<meta>`, anti-FOUC pre-paint script, and shared `<link rel="stylesheet">` tags."""
    prefix = resolve_asset_prefix(rel_prefix, asset_prefix=asset_prefix, page_depth=page_depth)
    repo_rel = _norm_prefix(repo_root_rel) if repo_root_rel is not None else f"{prefix}../"
    css_href = f"{prefix}assets/site.css"
    escaped_prefix_js = prefix.replace("\\", "\\\\").replace("'", "\\'")
    prepaint_with_prefix = (
        f"(function(){{var r=document.documentElement;"
        f"if(!r.hasAttribute('data-asset-prefix'))r.dataset.assetPrefix='{escaped_prefix_js}';}})();"
        f"{_THEME_PREPAINT_JS}"
    )
    return "\n".join(
        [
            f'<meta name="omni-site-root" content="{escape(prefix, quote=True)}">',
            f'<meta name="omni-asset-prefix" content="{escape(prefix, quote=True)}">',
            f'<meta name="omni-repo-root" content="{escape(repo_rel, quote=True)}">',
            f"<script>{prepaint_with_prefix}</script>",
            f'<link rel="stylesheet" href="{escape(css_href, quote=True)}">',
        ]
    )


def site_body_scripts(
    rel_prefix: str = "",
    *,
    include_glossary_data: bool = True,
    include_search: bool = True,
    include_highlight: bool = True,
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Return deferred `<script>` tags for highlight, glossary tooltips, site runtime, and search."""
    prefix = resolve_asset_prefix(rel_prefix, asset_prefix=asset_prefix, page_depth=page_depth)
    tags: list[str] = []
    if include_highlight:
        tags.append(f'<script defer src="{escape(prefix + "assets/highlight.js", quote=True)}"></script>')
    if include_glossary_data:
        tags.append(f'<script defer src="{escape(prefix + "assets/glossary_data.js", quote=True)}"></script>')
    tags.append(f'<script defer src="{escape(prefix + "assets/site.js", quote=True)}"></script>')
    if include_search:
        tags.append(f'<script defer src="{escape(prefix + "site_search.js", quote=True)}"></script>')
    return "\n".join(tags)


def render_page_tools_bar(lang: str = "zh") -> str:
    """Render the chapter-top 3-tier reading depth capsule, status notice, and derivation toggle."""
    english = str(lang).lower().startswith("en")
    if english:
        bar_aria = "Reading depth and page tools"
        depth_lbl = "Reading Depth"
        group_aria = "Select reading depth tier"
        opt_beginner = "Foundations"
        opt_delta = "LLM Delta"
        opt_full = "Full Research"
        banner_txt = "Foundations mode active: advanced derivations and extended readings are collapsed."
        switch_txt = "Switch to Full Research"
        proof_txt = "Expand derivations"
    else:
        bar_aria = "阅读深度与页面工具"
        depth_lbl = "阅读深度"
        group_aria = "切换阅读深度档位"
        opt_beginner = "零基础精读"
        opt_delta = "LLM 工程师 Delta"
        opt_full = "研究全量"
        banner_txt = "当前为「零基础精读」模式：已折叠高阶推导证明与进阶延伸块，可随时切换深度。"
        switch_txt = "切回研究全量"
        proof_txt = "展开本页推导"

    return (
        f'<div class="page-tools-bar" role="region" aria-label="{escape(bar_aria)}">'
        '<div class="reading-depth-bar">'
        f'<span class="reading-depth-label">{escape(depth_lbl)}</span>'
        f'<div class="depth-capsule" role="radiogroup" aria-label="{escape(group_aria)}">'
        f'<button type="button" class="depth-pill" role="radio" data-reading-depth="beginner" aria-checked="false">{escape(opt_beginner)}</button>'
        f'<button type="button" class="depth-pill" role="radio" data-reading-depth="delta" aria-checked="false">{escape(opt_delta)}</button>'
        f'<button type="button" class="depth-pill is-active" role="radio" data-reading-depth="full" aria-checked="true">{escape(opt_full)}</button>'
        "</div>"
        "</div>"
        '<div class="page-tools-inline">'
        f'<button type="button" class="page-tool-btn" data-toggle-proofs aria-expanded="false">{escape(proof_txt)}</button>'
        "</div>"
        "</div>"
        '<div class="beginner-banner depth-banner" role="status">'
        f'<span class="depth-banner-text">{escape(banner_txt)}</span>'
        f'<button type="button" class="page-tool-btn" data-reading-depth-reset="full">{escape(switch_txt)}</button>'
        "</div>"
    )
