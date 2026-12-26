#!/usr/bin/env python3
"""Shared frontend shell & asset bundler for the offline course website (`site/` and `site_en/`).

Provides the unified API consumed by `scripts/build_site.py`, `scripts/build_site_en.py`,
and standalone pages (`glossary.html`, `ecosystem.html`):
    - `copy_site_assets(site_dir, rel_prefix)`
    - `render_topbar(active_tab, lang, rel_prefix, ...)`
    - `site_head_links(rel_prefix, ...)`
    - `site_body_scripts(rel_prefix, ...)`
    - `render_page_tools_bar(lang)`
"""
from __future__ import annotations

from html import escape
from pathlib import Path
import re
import shutil

from scripts.manifest_utils import load_manifest

ROOT = Path(__file__).resolve().parent.parent
SITE_ASSETS_SRC = Path(__file__).resolve().parent / "site_assets"
SITE_ASSET_FILES: tuple[str, ...] = ("site.css", "site.js", "highlight.js")
GITHUB_REPO_URL = "https://github.com/nanless/omni-language-model-tutorial"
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

# Pre-paint anti-FOUC theme & beginner-mode bootstrap (tiny inline snippet)
_THEME_PREPAINT_JS = (
    "(function(){try{"
    "var t=localStorage.getItem('omni_tutorial_theme');"
    "if(t==='dark'||t==='light')document.documentElement.dataset.theme=t;"
    "if(localStorage.getItem('omni_tutorial_beginner')==='1')"
    "document.documentElement.classList.add('beginner-mode');"
    "}catch(e){}})();"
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


def _hb_code(hb: dict, idx: int) -> str:
    hb_id = str(hb.get("id", "")).strip()
    m = re.match(r"^hb(\d+)$", hb_id, re.I)
    if m:
        return f"HB-{int(m.group(1)):02d}"
    return f"HB-{idx:02d}"


def _clean_item_title(entry: dict, *, english: bool, code: str) -> str:
    raw = str(entry.get("title_en" if english else "title_zh") or entry.get("title") or code).strip()
    cleaned = re.sub(rf"^{re.escape(code)}\s*[·:：—–-]?\s*", "", raw, flags=re.I)
    if not english:
        cleaned = re.sub(r"^手册\s*0?\d+\s*[·:：—–-]?\s*", "", cleaned)
    return cleaned or raw


def render_topbar(
    active_tab: str = "home",
    lang: str = "zh",
    rel_prefix: str = "",
    *,
    manifest: dict | None = None,
    counterpart_href: str | None = None,
    current_html: str = "",
) -> str:
    """Render the unified 5-item top navigation bar.

    Chinese left navigation strictly contains 5 items / 17 CJK characters:
        `首页` | `实战手册 ▾` | `实验室 ▾` | `生态图谱` | `术语词典`
    Right controls:
        `全文搜索 /` | `GitHub` | `EN` (or `ZH`) | `暗黑` | `新手模式`
    """
    english = str(lang).lower().startswith("en")
    prefix = _norm_prefix(rel_prefix)
    repo_prefix = f"{prefix}../"
    data = manifest if manifest is not None else load_manifest()
    active = str(active_tab or "").strip().lower()

    if counterpart_href is None:
        other_site = "site" if english else "site_en"
        target_name = current_html or "index.html"
        counterpart_href = f"{repo_prefix}{other_site}/{target_name}"

    lab_query = "?lang=en" if english else ""

    if english:
        nav_aria = "Primary navigation"
        rail_label = "Menu"
        home_lbl = "Home"
        hb_lbl = "Handbooks"
        hb_aria = "Research handbooks menu"
        lab_lbl = "Labs"
        lab_aria = "Interactive browser labs menu"
        eco_lbl = "Ecosystem"
        gloss_lbl = "Glossary"
        search_lbl = "Search"
        search_aria = "Open offline full-text search (shortcut / or Ctrl+K)"
        lang_lbl = "ZH"
        lang_code = "zh-CN"
        lang_aria = "Switch to Chinese edition"
        dark_lbl = "Dark"
        dark_aria = "Toggle dark theme"
        beginner_lbl = "Beginner"
        beginner_aria = "Toggle beginner concise mode"
        github_aria = "Open GitHub repository (opens in a new tab)"
    else:
        nav_aria = "主导航"
        rail_label = "目录"
        home_lbl = "首页"
        hb_lbl = "实战手册"
        hb_aria = "实战手册菜单"
        lab_lbl = "实验室"
        lab_aria = "交互实验室菜单"
        eco_lbl = "生态图谱"
        gloss_lbl = "术语词典"
        search_lbl = "全文搜索"
        search_aria = "打开离线全文搜索（快捷键 / 或 Ctrl+K）"
        lang_lbl = "EN"
        lang_code = "en"
        lang_aria = "切换到英文版"
        dark_lbl = "暗黑"
        dark_aria = "切换暗黑模式"
        beginner_lbl = "新手模式"
        beginner_aria = "切换新手精简 / 完整推导模式"
        github_aria = "打开 GitHub 开源仓库（新标签页）"

    in_research = prefix == "../"
    hb_items: list[str] = []
    for idx, hb in enumerate(data.get("research_handbooks", [])):
        if not hb.get("authored"):
            continue
        hb_html = str(hb["html"])
        href = hb_html if in_research else f"{prefix}research/{hb_html}"
        code = _hb_code(hb, idx)
        title = _clean_item_title(hb, english=english, code=code)
        cur_attr = ' aria-current="page"' if (active == "handbooks" and current_html == hb_html) else ""
        hb_items.append(
            f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}"{cur_attr}>'
            f'<span class="topnav-badge">{escape(code)}</span>'
            f'<span class="topnav-item-title">{escape(title)}</span></a>'
        )

    lab_items: list[str] = []
    full_labs = [lab for lab in data.get("browser_labs", []) if lab.get("authored") is not False]
    micro_sims = [sim for sim in data.get("micro_simulators", []) if sim.get("authored") is not False]
    grp_style_first = (
        "padding:4px 9px 3px;font-size:11px;font-weight:700;letter-spacing:.04em;"
        "color:var(--ink-3);text-transform:uppercase;"
    )
    grp_style_next = (
        grp_style_first
        + "margin-top:5px;padding-top:7px;border-top:1px solid var(--line);"
    )
    if full_labs:
        full_lbl = f"Full Browser Labs ({len(full_labs)})" if english else f"综合浏览器实验室（{len(full_labs)}）"
        lab_items.append(f'<div class="topnav-menu-group" role="presentation" style="{grp_style_first}">{escape(full_lbl)}</div>')
        for idx, lab in enumerate(full_labs, start=1):
            lab_file = str(lab["file"]).lstrip("/")
            href = f"{repo_prefix}{lab_file}{lab_query}"
            code = f"Lab {idx}"
            title = _clean_item_title(lab, english=english, code=code)
            title = re.sub(rf"^(?:Lab\s*0?{idx}|实验室\s*0?{idx})\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
            lab_items.append(
                f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}">'
                f'<span class="topnav-badge topnav-badge--lab">{escape(code)}</span>'
                f'<span class="topnav-item-title">{escape(title)}</span></a>'
            )
    if micro_sims:
        sim_lbl = f"Chapter Micro-Simulators ({len(micro_sims)})" if english else f"章节微模拟器（{len(micro_sims)}）"
        lab_items.append(f'<div class="topnav-menu-group" role="presentation" style="{grp_style_next}">{escape(sim_lbl)}</div>')
        for idx, sim in enumerate(micro_sims, start=1):
            sim_file = str(sim["file"]).lstrip("/")
            href = f"{repo_prefix}{sim_file}{lab_query}"
            code = str(sim.get("badge") or f"Sim-{idx:02d}").strip()
            title = _clean_item_title(sim, english=english, code=code)
            title = re.sub(r"^Sim[-\s]*0?\d+\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
            lab_items.append(
                f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}">'
                f'<span class="topnav-badge topnav-badge--lab">{escape(code)}</span>'
                f'<span class="topnav-item-title">{escape(title)}</span></a>'
            )

    def _tab_cls(name: str) -> str:
        return " is-active" if active == name else ""

    def _page_aria(name: str) -> str:
        return ' aria-current="page"' if active == name else ""

    return (
        '<header class="site-topbar">'
        f'<nav class="site-topnav" aria-label="{escape(nav_aria)}">'
        '<div class="topnav-left">'
        f'<button type="button" class="topnav-rail-btn" data-toggle-rail aria-expanded="false">{escape(rail_label)}</button>'
        '<div class="topnav-links">'
        f'<a class="topnav-link{_tab_cls("home")}" href="{escape(prefix + "index.html")}"{_page_aria("home")}>'
        f'<span>{escape(home_lbl)}</span></a>'
        f'<details class="topnav-dropdown{_tab_cls("handbooks")}" data-topnav-menu="handbooks">'
        f'<summary class="topnav-btn" aria-label="{escape(hb_aria)}">'
        f'<span>{escape(hb_lbl)}</span> <span class="topnav-caret" aria-hidden="true">▾</span></summary>'
        f'<div class="topnav-menu" role="menu">{"".join(hb_items)}</div>'
        "</details>"
        f'<details class="topnav-dropdown{_tab_cls("labs")}" data-topnav-menu="labs">'
        f'<summary class="topnav-btn" aria-label="{escape(lab_aria)}">'
        f'<span>{escape(lab_lbl)}</span> <span class="topnav-caret" aria-hidden="true">▾</span></summary>'
        f'<div class="topnav-menu" role="menu">{"".join(lab_items)}</div>'
        "</details>"
        f'<a class="topnav-link{_tab_cls("ecosystem")}" href="{escape(prefix + "ecosystem.html")}"{_page_aria("ecosystem")}>'
        f'<span>{escape(eco_lbl)}</span></a>'
        f'<a class="topnav-link{_tab_cls("glossary")}" href="{escape(prefix + "glossary.html")}"{_page_aria("glossary")}>'
        f'<span>{escape(gloss_lbl)}</span></a>'
        "</div>"
        "</div>"
        '<div class="topnav-actions">'
        '<button type="button" class="topnav-search-btn" data-open-omni-search '
        f'aria-label="{escape(search_aria)}" aria-haspopup="dialog">'
        f'<span>{escape(search_lbl)}</span> <kbd>/</kbd></button>'
        f'<a class="topnav-github" href="{escape(GITHUB_REPO_URL)}" target="_blank" '
        f'rel="noopener noreferrer" aria-label="{escape(github_aria)}" title="GitHub">'
        f'{_GITHUB_ICON_SVG}<span class="topnav-github-label">GitHub</span></a>'
        f'<a class="topnav-lang" href="{escape(counterpart_href)}" '
        f'lang="{escape(lang_code)}" hreflang="{escape(lang_code)}" '
        f'aria-label="{escape(lang_aria)}">{escape(lang_lbl)}</a>'
        f'<button type="button" class="topnav-toggle-btn" data-toggle-theme aria-pressed="false" '
        f'aria-label="{escape(dark_aria)}">{escape(dark_lbl)}</button>'
        f'<button type="button" class="topnav-toggle-btn" data-toggle-beginner aria-pressed="false" '
        f'aria-label="{escape(beginner_aria)}">{escape(beginner_lbl)}</button>'
        "</div>"
        "</nav>"
        "</header>"
    )


def site_head_links(
    rel_prefix: str = "",
    *,
    repo_root_rel: str | None = None,
) -> str:
    """Return `<meta>`, anti-FOUC pre-paint script, and shared `<link rel="stylesheet">` tags."""
    prefix = _norm_prefix(rel_prefix)
    repo_rel = _norm_prefix(repo_root_rel) if repo_root_rel is not None else f"{prefix}../"
    css_href = f"{prefix}assets/site.css"
    return "\n".join(
        [
            f'<meta name="omni-site-root" content="{escape(prefix, quote=True)}">',
            f'<meta name="omni-repo-root" content="{escape(repo_rel, quote=True)}">',
            f"<script>{_THEME_PREPAINT_JS}</script>",
            f'<link rel="stylesheet" href="{escape(css_href, quote=True)}">',
        ]
    )


def site_body_scripts(
    rel_prefix: str = "",
    *,
    include_glossary_data: bool = True,
    include_search: bool = True,
    include_highlight: bool = True,
) -> str:
    """Return deferred `<script>` tags for highlight, glossary tooltips, site runtime, and search."""
    prefix = _norm_prefix(rel_prefix)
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
    """Render the page-top beginner-mode notice banner and 'Expand/Collapse derivations' button."""
    english = str(lang).lower().startswith("en")
    if english:
        banner_txt = "Beginner concise mode active: advanced proofs and extended readings are hidden."
        switch_txt = "Show full derivations"
        proof_txt = "Expand derivations"
    else:
        banner_txt = "当前为新手精简模式：已隐藏高阶推导证明与扩展阅读，可随时切回完整视图。"
        switch_txt = "切回完整推导"
        proof_txt = "展开本页推导"
    return (
        '<div class="beginner-banner" role="status">'
        f"<span>{escape(banner_txt)}</span>"
        f'<button type="button" class="page-tool-btn" data-toggle-beginner>{escape(switch_txt)}</button>'
        "</div>"
        '<div class="page-tools-inline">'
        f'<button type="button" class="page-tool-btn" data-toggle-proofs aria-expanded="false">{escape(proof_txt)}</button>'
        "</div>"
    )
