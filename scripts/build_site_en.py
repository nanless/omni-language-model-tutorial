#!/usr/bin/env python3
"""Manifest-driven English static course website builder (site_en/).

Mirrors the modern architecture of `scripts/build_site.py` while keeping every
UI label, interactive workbench (`glossary.html`, `ecosystem.html`), and data
bundle (`glossary_data.js`, `ecosystem_data.js`, `labs_data.js`) strictly English
(zero CJK leakage).

Usage (from repository root):
    .venv/bin/python scripts/build_site_en.py
    .venv/bin/python scripts/build_site_en.py --out-dir /tmp/site_en
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
from html import escape
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    validate_url_schemes,
)
from scripts.build_site import (
    CHAPTER_TRACK_TAGS,
    COURSE_HEADER_STRIP_RE,
    COURSE_HOME_FILES,
    FALLBACK_HIGHLIGHT_JS,
    FALLBACK_SITE_HELPER_JS,
    FAVICON_SVG,
    INLINE_LAYOUT_PATH,
    LAB_META_BY_ID,
    LEGACY_HTML_REDIRECTS,
    SIDEBAR_GROUPS,
    SITE_CSS,
    V2_OVERRIDES_CSS,
    V2_SHELL_ENHANCER_JS,
    WEB_MATH_FIT_JS,
    WORKBENCH_CSS,
    _active_edition_label,
    _active_volumes_map,
    _chapter_vol_slug_map,
    _collect_v3_extra_pages,
    _is_multi_volume_active,
    _render_html_open_tag,
    _render_legacy_redirect_html,
    _render_pdf_download_link,
    _render_retired_lab_redirects_section,
    _resolve_page_depth,
    _resolve_page_prefix,
    _rewrite_js_chapter_links,
    _safe_load_redirect_spec,
    _v3_chapter_track_tags_map,
    _volume_range_label,
    anchor_numbered_equations,
    assign_heading_ids,
    chapter_site_html,
    enhance_body_html,
    enhance_details,
    enhance_tables,
    inject_audio_players,
    inject_ssot_counts,
    link_equation_references,
    link_figure_references,
    load_audio_v2_manifest,
    load_counts_ssot,
    load_course_home,
    load_micro_toys_metadata,
    load_redirect_spec,
    render_in_page_fragment_redirect_script,
    render_legacy_redirect_html,
    render_markdown,
    render_topbar,
    resolve_chapter_html,
    resolve_chapter_route,
    sync_audio_v2_assets,
    wrap_and_anchor_figures,
    write_site_runtime_data_js,
)
from scripts.manifest_utils import (
    active_architecture,
    active_volume_keys,
    all_appendix_entries,
    authored_chapters,
    authored_exercise_docs,
    authored_research,
    edition_cutoff_date,
    exercise_doc_path,
    is_v3_active,
    is_v4_active,
    load_manifest,
    pdf_delivery_mode,
    retired_lab_redirects,
    v3_architecture,
    workflow_stage,
)
from scripts.publication_inputs import publication_assets
from scripts.shared_content_render import enhance_callouts, expand_ecosystem_slices
from scripts import site_data_bundle

try:
    from scripts import site_shell as _site_shell
except Exception:
    _site_shell = None

SRC_EN = ROOT / "chapters_en"
RESEARCH_SRC_EN = ROOT / "codes" / "chapters" / "ch00" / "research_en"
OUT_EN = ROOT / "site_en"
COURSE_HOME_EN_ROOT = ROOT / "scripts" / "course_home_en"

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_GLOSSARY_NUM_RE = re.compile(r"^#?(\d{1,4})$")

PART_EN_MAP = {
    "导读与预备": "Overview & Foundations",
    "第 0 部分 · 零 GPU 入门与全景导览": "Part 0: Zero-GPU Entry & Panoramic Navigation",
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
    "hb05": "HB-05 · 18 Micro-Toys, 420 Exercises, G01–G40 Kernels, 18 Interactive Tools & 5 Workshops",
    "hb06": "HB-06 · Corpora Catalog, 2026-12 Snapshots & 278-Repo Licenses",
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


def _strip_cjk(text: str) -> str:
    """Remove any stray CJK characters and tidy punctuation/whitespace for strict EN output."""
    if not text:
        return ""
    cleaned = _CJK_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_cjk_deep(obj: Any) -> Any:
    if isinstance(obj, str):
        return _strip_cjk(obj)
    if isinstance(obj, list):
        return [_strip_cjk_deep(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strip_cjk_deep(v) for k, v in obj.items()}
    return obj


def _call_shell_compat(fn_name: str, *args, **kwargs):
    """Safely invoke an optional helper exported by scripts/site_shell.py."""
    if _site_shell is None:
        return None
    fn = getattr(_site_shell, fn_name, None)
    if not callable(fn):
        return None
    try:
        sig = inspect.signature(fn)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        filtered_kw = kwargs if accepts_var_kw else {k: v for k, v in kwargs.items() if k in sig.parameters}
        return fn(*args, **filtered_kw)
    except Exception:
        return None


def _append_lang_en(url_without_frag: str) -> str:
    """Append lang=en query parameter cleanly without duplicating existing lang params."""
    if re.search(r"(?:^|[?&])lang=", url_without_frag, re.I):
        return url_without_frag
    sep = "&" if "?" in url_without_frag else "?"
    return f"{url_without_frag}{sep}lang=en"


_SELF_PAGES_SITE_EN_RE = re.compile(
    r"^https://nanless\.github\.io/omni-language-model-tutorial/(site|site_en)/(.*)$",
    re.IGNORECASE,
)
# Negative lookahead strictly protects ../figures/papers/ from ever being rewritten to ../figures_en/papers/
_FIGURES_TO_EN_RE = re.compile(r"((?:\.\./)+|^)figures/(?!papers/)")
_FIGURES_EN_PAPERS_UNDO_RE = re.compile(r"((?:\.\./)+|^)figures_en/papers/")
_LAB_HTML_REL_RE = re.compile(r"(?:^|/)assets/readme/lab/[^/?#]+\.html$", re.IGNORECASE)


def _rewrite_figures_to_en_preserving_papers(url_path: str, *, root: Path = ROOT) -> str:
    """Rewrite self-drawn figures/ paths to figures_en/ when available, strictly preserving figures/papers/."""
    # Guardrail: undo any accidental figures_en/papers/ back to shared figures/papers/
    if _FIGURES_EN_PAPERS_UNDO_RE.search(url_path):
        return _FIGURES_EN_PAPERS_UNDO_RE.sub(r"\1figures/papers/", url_path)
    m = _FIGURES_TO_EN_RE.search(url_path)
    if not m:
        return url_path
    suffix = url_path[m.end():]
    if (Path(root) / "figures_en" / suffix).is_file():
        return _FIGURES_TO_EN_RE.sub(r"\1figures_en/", url_path, count=1)
    return url_path


def rewrite_links_for_site_en(
    html_body: str,
    manifest: dict,
    *,
    in_research: bool = False,
    page_rel_dir: str = "",
    page_depth: int | None = None,
) -> str:
    chapter_map = {ch["file"]: chapter_site_html(ch) for ch in manifest["chapters"] if ch.get("authored")}
    research_map = {hb["file"]: hb["html"] for hb in manifest["research_handbooks"] if hb.get("authored")}
    exercise_map = {
        ex["file"]: ex["html"]
        for ex in authored_exercise_docs(manifest)
        if exercise_doc_path(ex, english=True, root=ROOT).is_file()
    }
    extra_pages_map: dict[str, str] = {}
    v3 = active_architecture(manifest)
    for key in ("ecosystem_pages", "extension_pages"):
        for item in (v3.get(key) or []):
            if isinstance(item, str) and item.endswith(".md"):
                norm_item = item.replace("\\", "/").lstrip("/")
                extra_pages_map[norm_item] = norm_item[:-3] + ".html"
                extra_pages_map[norm_item[:-3] + "_EN.md"] = norm_item[:-3] + ".html"

    rel_dir_clean = str(page_rel_dir or "").replace("\\", "/").strip("/")
    if not rel_dir_clean and in_research:
        rel_dir_clean = "research"
    resolved_depth = (
        max(0, int(page_depth))
        if page_depth is not None
        else (len(rel_dir_clean.split("/")) if rel_dir_clean else (1 if in_research else 0))
    )
    site_root_prefix = "../" * resolved_depth
    repo_root_prefix = "../" * (resolved_depth + 1)

    def _finalize_rel_target(target_with_q: str, frag_part: str) -> str:
        t_base, t_q = (target_with_q.split("?", 1) + [""])[:2]
        t_base = _rewrite_figures_to_en_preserving_papers(t_base, root=ROOT)
        rebuilt = f"{t_base}?{t_q}" if t_q else t_base
        if _LAB_HTML_REL_RE.search(t_base):
            rebuilt = _append_lang_en(rebuilt)
        return f"{rebuilt}{frag_part}"

    def fix_href(match: re.Match) -> str:
        attr, quote_ch, href = match.group(1), match.group(2), match.group(3)
        self_m = _SELF_PAGES_SITE_EN_RE.match(href)
        if self_m:
            target_site, rest = self_m.group(1).lower(), self_m.group(2)
            path_q, frag = (rest.split("#", 1) + [""])[:2]
            path_q = path_q.lstrip("/") or "index.html"
            if path_q.endswith("/"):
                path_q += "index.html"
            frag_part = f"#{frag}" if frag else ""
            if target_site == "site_en":
                rel_prefix = site_root_prefix
            else:
                rel_prefix = f"{repo_root_prefix}site/"
            return f"{attr}={quote_ch}{rel_prefix}{path_q}{frag_part}{quote_ch}"
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        base_with_q, frag = (href.split("#", 1) + [""])[:2]
        base, query = (base_with_q.split("?", 1) + [""])[:2]
        norm_base = base[2:] if base.startswith("./") else base
        query_part = f"?{query}" if query else ""
        frag_part = f"#{frag}" if frag else ""
        if not in_research and not rel_dir_clean:
            if norm_base in chapter_map:
                return f'{attr}={quote_ch}{chapter_map[norm_base]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("chapters_en/", "chapters/", "../chapters_en/", "../chapters/")):
                fname = Path(norm_base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}{chapter_map[fname]}{query_part}{frag_part}{quote_ch}'
            if norm_base in exercise_map:
                return f'{attr}={quote_ch}{exercise_map[norm_base]}{query_part}{frag_part}{quote_ch}'
            if norm_base in ("README.md", "README_EN.md") and exercise_map:
                first_ex = (
                    "ex01_problem-definition.html"
                    if "ex01_problem-definition.html" in exercise_map.values()
                    else next(iter(exercise_map.values()))
                )
                return f'{attr}={quote_ch}{first_ex}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("exercises_en/", "../exercises_en/", "exercises/", "../exercises/")):
                fname = Path(norm_base).name
                if fname in exercise_map:
                    return f'{attr}={quote_ch}{exercise_map[fname]}{query_part}{frag_part}{quote_ch}'
                if fname in ("README.md", "README_EN.md") and exercise_map:
                    first_ex = (
                        "ex01_problem-definition.html"
                        if "ex01_problem-definition.html" in exercise_map.values()
                        else next(iter(exercise_map.values()))
                    )
                    return f'{attr}={quote_ch}{first_ex}{query_part}{frag_part}{quote_ch}'
            if norm_base in ("../codes/chapters/ch00/research_en/README.md", "../codes/chapters/ch00/research/README.md"):
                return f'{attr}={quote_ch}research/index.html{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("../codes/chapters/ch00/research_en/", "../codes/chapters/ch00/research/")):
                fname = Path(norm_base).name
                if fname in research_map:
                    return f'{attr}={quote_ch}research/{research_map[fname]}{query_part}{frag_part}{quote_ch}'
            stripped_rel = norm_base[3:] if norm_base.startswith("../") else norm_base
            if stripped_rel in extra_pages_map and (is_v3_active(manifest) or is_v4_active(manifest)):
                return f'{attr}={quote_ch}{extra_pages_map[stripped_rel]}{query_part}{frag_part}{quote_ch}'
            if _LAB_HTML_REL_RE.search(norm_base) or "figures/" in norm_base or "figures_en/papers/" in norm_base:
                final_target = _finalize_rel_target(base_with_q, frag_part)
                return f"{attr}={quote_ch}{final_target}{quote_ch}"
        elif in_research:
            if norm_base in research_map:
                return f'{attr}={quote_ch}{research_map[norm_base]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("../../../../chapters_en/", "../../../../chapters/")):
                fname = Path(norm_base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}../{chapter_map[fname]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("../../../../exercises_en/", "../../../../exercises/")):
                fname = Path(norm_base).name
                if fname in exercise_map:
                    return f'{attr}={quote_ch}../{exercise_map[fname]}{query_part}{frag_part}{quote_ch}'
                if fname in ("README.md", "README_EN.md") and exercise_map:
                    first_ex = next(iter(exercise_map.values()))
                    return f'{attr}={quote_ch}../{first_ex}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../../../../"):
                rel_mapped = f"../../{base_with_q[len('../../../../'):]}"
                return f'{attr}={quote_ch}{_finalize_rel_target(rel_mapped, frag_part)}{quote_ch}'
            if norm_base.startswith("../../../"):
                return f'{attr}={quote_ch}../../codes/{base_with_q[len("../../../"):]}{frag_part}{quote_ch}'
            if norm_base.startswith("../../"):
                return f'{attr}={quote_ch}../../codes/chapters/{base_with_q[len("../../"):]}{frag_part}{quote_ch}'
            if norm_base.startswith("../"):
                return f'{attr}={quote_ch}../../codes/chapters/ch00/{base_with_q[len("../"):]}{frag_part}{quote_ch}'
        else:
            # Subdirectory pages such as ecosystem/*.md (depth=1) or docs/extensions/*.md (depth=2)
            repo_rel = os.path.normpath(f"{rel_dir_clean}/{norm_base}").replace("\\", "/")
            if repo_rel.startswith(("chapters_en/", "chapters/")):
                fname = Path(repo_rel).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}{site_root_prefix}{chapter_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel.startswith(("exercises_en/", "exercises/")):
                fname = Path(repo_rel).name
                if fname in exercise_map:
                    return f'{attr}={quote_ch}{site_root_prefix}{exercise_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel in ("codes/chapters/ch00/research_en/README.md", "codes/chapters/ch00/research/README.md"):
                return f'{attr}={quote_ch}{site_root_prefix}research/index.html{query_part}{frag_part}{quote_ch}'
            if repo_rel.startswith(("codes/chapters/ch00/research_en/", "codes/chapters/ch00/research/")):
                fname = Path(repo_rel).name
                if fname in research_map:
                    return f'{attr}={quote_ch}{site_root_prefix}research/{research_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel in extra_pages_map:
                return f'{attr}={quote_ch}{site_root_prefix}{extra_pages_map[repo_rel]}{query_part}{frag_part}{quote_ch}'
            if not repo_rel.startswith("../"):
                rel_mapped = f"{repo_root_prefix}{repo_rel}{query_part}"
                return f'{attr}={quote_ch}{_finalize_rel_target(rel_mapped, frag_part)}{quote_ch}'
        return match.group(0)

    return re.sub(r'(href|src|data-sim-src)=(["\'])([^"\']+)\2', fix_href, html_body)


def render_topbar_en(
    manifest: dict,
    current_html: str = "",
    *,
    in_research: bool = False,
    counterpart_rel: str = "../site/index.html",
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Render unified English 5-item top navigation bar via site_shell (zero CJK)."""
    prefix = _resolve_page_prefix(
        in_research=in_research,
        asset_prefix=asset_prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    resolved_depth = _resolve_page_depth(
        in_research=in_research,
        asset_prefix=prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    active_tab = (
        "home"
        if (not in_research and current_html == "index.html")
        else (
            "handbooks"
            if in_research
            else (
                "labs"
                if current_html == "labs.html"
                else (
                    "architectures"
                    if current_html == "architectures.html"
                    else (
                        "ecosystem"
                        if (current_html == "ecosystem.html" or current_html.startswith("ecosystem/"))
                        else ("glossary" if current_html == "glossary.html" else "")
                    )
                )
            )
        )
    )
    shell_bar = _call_shell_compat(
        "render_topbar",
        active_tab=active_tab,
        lang="en",
        rel_prefix=prefix,
        asset_prefix=prefix,
        page_depth=resolved_depth,
        manifest=manifest,
        counterpart_href=counterpart_rel,
        current_html=current_html,
    )
    if isinstance(shell_bar, str) and shell_bar.strip():
        return shell_bar
    return render_topbar(
        manifest,
        current_html,
        in_research=in_research,
        counterpart_rel=counterpart_rel,
        english=True,
        asset_prefix=prefix,
        page_depth=resolved_depth,
    )


def _count_interactive_tools(manifest: dict, *, root: Path = ROOT) -> int:
    seen_files: set[str] = set()
    seen_ids: set[str] = set()
    retired_names = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if (is_v3_active(manifest) or is_v4_active(manifest))
        else set()
    )
    for group_key in ("browser_labs", "micro_simulators"):
        for item in manifest.get(group_key, []):
            if not isinstance(item, dict) or not item.get("authored"):
                continue
            rel = str(item.get("file") or "").lstrip("/")
            eid = str(item.get("id") or "").strip().lower()
            if rel and Path(rel).name in retired_names:
                continue
            if rel:
                seen_files.add(rel)
            if eid:
                seen_ids.add(eid)
    lab_dir = root / "assets" / "readme" / "lab"
    if lab_dir.is_dir():
        for sim_path in sorted(lab_dir.glob("sim*.html")):
            if sim_path.name in retired_names:
                continue
            rel = f"assets/readme/lab/{sim_path.name}"
            m_id = re.match(r"^(sim\d+)", sim_path.stem, re.IGNORECASE)
            sid = m_id.group(1).lower() if m_id else sim_path.stem.lower()
            if rel not in seen_files and sid not in seen_ids:
                seen_files.add(rel)
                seen_ids.add(sid)
    return len(seen_files)


def _count_architecture_exhibits(*, root: Path = ROOT) -> int:
    ssot_path = root / "schema" / "architectures_ssot.json"
    if not ssot_path.is_file():
        return 59
    try:
        raw = json.loads(ssot_path.read_text(encoding="utf-8"))
        exhibits = raw.get("exhibits") or []
        return len(exhibits) if exhibits else 59
    except Exception:
        return 59


def render_sidebar_en(
    manifest: dict,
    current_html: str,
    toc: list[tuple[int, str, str]],
    *,
    in_research: bool = False,
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Render dynamic collapsible English accordion sidebar (6-group v2 in Step A; 9-volume Vol.0-Vol.8 in v3)."""
    prefix = _resolve_page_prefix(
        in_research=in_research,
        asset_prefix=asset_prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    cutoff = edition_cutoff_date(manifest)
    v3_mode = _is_multi_volume_active(manifest)
    edition_str = _active_edition_label(manifest)
    chapters_by_id = {ch["id"]: ch for ch in manifest.get("chapters", [])}
    handbooks_by_id = {hb["id"]: hb for hb in manifest.get("research_handbooks", []) if hb.get("authored")}
    ex_docs_all = authored_exercise_docs(manifest)
    ex_docs_en = [ex for ex in ex_docs_all if exercise_doc_path(ex, english=True, root=ROOT).is_file()]
    ex_by_html = {ex["html"]: ex for ex in ex_docs_en}
    active_ex = ex_by_html.get(current_html) if not in_research else None
    active_ex_ch_id = str(active_ex.get("chapter_id") or "") if active_ex else ""
    ch_to_vol = _chapter_vol_slug_map(manifest)

    brand_sub = (
        f"{escape(edition_str)} Bilingual Edition · Cutoff {escape(cutoff)}"
        if v3_mode
        else f"2.0 Bilingual Edition · Cutoff {escape(cutoff)}"
    )
    track_pills_html = (
        [
            '    <button type="button" class="sidebar-track-pill is-active" data-sidebar-track="all" aria-pressed="true">All</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="zero_ramp" aria-pressed="false">Ramp</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="llm_builder" aria-pressed="false">Agent</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="tech_lead" aria-pressed="false">Lead</button>',
        ]
        if v3_mode
        else [
            '    <button type="button" class="sidebar-track-pill is-active" data-sidebar-track="all" aria-pressed="true">All</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="weekend" aria-pressed="false">Fast</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="agent" aria-pressed="false">Agent</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="research" aria-pressed="false">Deep</button>',
        ]
    )

    parts_html = [
        f'<a class="brand" href="{prefix}index.html">{escape(manifest["short_title_en"])}</a>',
        f'<p class="brand-sub">{brand_sub}</p>',
        '<details class="sidebar-drawer" open>',
        '<summary class="sidebar-toggle">Chapters &amp; Lab Navigation</summary>',
        '<nav class="sidebar-nav" aria-label="Chapters and Lab Navigation">',
        '<div class="sidebar-track-slot" data-sidebar-track-slot>',
        '  <div class="sidebar-track-pills" role="group" aria-label="Filter syllabus by study track">',
        *track_pills_html,
        "  </div>",
        '  <div class="sidebar-progress" data-sidebar-progress>',
        '    <span class="sidebar-progress-text" data-sidebar-progress-text>Progress: Ready</span>',
        '    <span class="sidebar-progress-bar" aria-hidden="true"><span data-sidebar-progress-fill style="width:0%"></span></span>',
        "  </div>",
        "</div>",
    ]

    if v3_mode:
        v3_track_tags = _v3_chapter_track_tags_map(manifest)
        pdf_vols = _active_volumes_map(manifest)
        vol_keys = list(pdf_vols.keys())
        for vol_key in vol_keys:
            vol_spec = pdf_vols.get(vol_key)
            if not isinstance(vol_spec, dict):
                continue
            vol_slug = str(vol_spec.get("slug") or vol_key).strip().lower()
            vol_code = str(vol_spec.get("volume_code") or vol_slug.upper()).strip()
            vol_title_raw = _strip_cjk(str(vol_spec.get("title_en") or vol_code)).strip() or vol_code
            vol_label = vol_title_raw if vol_code in vol_title_raw else f"{vol_code} · {vol_title_raw}"
            vol_chapters = [chapters_by_id[cid] for cid in (vol_spec.get("chapters") or []) if cid in chapters_by_id]
            vol_hbs = [handbooks_by_id[hid] for hid in (vol_spec.get("research_handbooks") or []) if hid in handbooks_by_id]
            has_ex_books = bool(vol_spec.get("include_exercise_books")) and bool(ex_docs_en)
            has_standalone_capstones = (
                bool(vol_spec.get("include_capstones"))
                and "capstones.html" not in ex_by_html
                and (ROOT / "exercises_en" / "capstones.md").is_file()
            )
            item_count = (
                len(vol_chapters)
                + len(vol_hbs)
                + (len(ex_docs_en) if has_ex_books else 0)
                + (1 if has_standalone_capstones else 0)
            )
            if item_count == 0:
                continue

            is_group_open = False
            for ch in vol_chapters:
                if not in_research and chapter_site_html(ch) == current_html:
                    is_group_open = True
                    break
            if not is_group_open and in_research:
                for hb in vol_hbs:
                    if hb["html"] == current_html:
                        is_group_open = True
                        break
            if not is_group_open and has_ex_books and active_ex is not None:
                is_group_open = True
            if not is_group_open and has_standalone_capstones and (not in_research) and current_html == "capstones.html":
                is_group_open = True

            open_attr = " open" if is_group_open else ""
            parts_html.append(f'<details class="nav-group" data-group="{escape(vol_slug)}" data-vol="{escape(vol_slug)}"{open_attr}>')
            parts_html.append(
                f'<summary class="nav-group-summary">'
                f'<span class="nav-group-title">{escape(vol_label)}</span>'
                f'<span class="nav-group-count">{item_count}</span>'
                f"</summary>"
            )
            parts_html.append('<ul class="nav-list">')
            for ch in vol_chapters:
                ch_html = chapter_site_html(ch)
                tracks = v3_track_tags.get(ch_html, "full_research")
                title = _strip_cjk(ch.get("title_en") or ch["title_zh"])
                if ch.get("authored"):
                    active = (not in_research) and (ch_html == current_html)
                    cls = ' class="active"' if active else ""
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-ch-html="{escape(ch_html)}" '
                        f'data-vol="{escape(vol_slug)}" data-tracks="{escape(tracks)}">'
                        f'<a href="{prefix}{escape(ch_html)}"{cls}>{escape(title)}</a>'
                    )
                    if active and toc:
                        parts_html.append('<ul class="toc-sub">')
                        for level, hid, label in toc:
                            if level <= 3:
                                parts_html.append(f'<li><a href="#{hid}">{escape(_strip_cjk(label))}</a></li>')
                        parts_html.append("</ul>")
                    parts_html.append("</li>")
                else:
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-vol="{escape(vol_slug)}" data-tracks="{escape(tracks)}">'
                        f'<span class="nav-planned">{escape(title)} (Planned)</span></li>'
                    )
            for hb in vol_hbs:
                hb_href = hb["html"] if in_research else f"{prefix}research/{hb['html']}"
                hb_title = _strip_cjk(hb.get("title_en") or HB_TITLE_EN.get(hb["id"], hb["title_zh"]))
                active = in_research and (hb["html"] == current_html)
                cls = ' class="active"' if active else ""
                parts_html.append(
                    f'<li data-ch-id="{escape(hb["id"])}" data-vol="{escape(vol_slug)}">'
                    f'<a href="{escape(hb_href)}"{cls}>{escape(hb_title)}</a>'
                )
                if active and toc:
                    parts_html.append('<ul class="toc-sub">')
                    for level, hid, label in toc:
                        if level <= 3:
                            parts_html.append(f'<li><a href="#{hid}">{escape(_strip_cjk(label))}</a></li>')
                    parts_html.append("</ul>")
                parts_html.append("</li>")
            if has_ex_books:
                for ex in ex_docs_en:
                    active = (not in_research) and (ex["html"] == current_html)
                    cls = ' class="active"' if active else ""
                    short_lbl = _strip_cjk(re.sub(r"^Workbook\s*·\s*", "", ex.get("title_en") or ex["id"]))
                    parts_html.append(
                        f'<li data-ch-id="{escape(ex["id"])}" data-ch-html="{escape(ex["html"])}" data-vol="{escape(vol_slug)}">'
                        f'<a href="{prefix}{escape(ex["html"])}"{cls}>{escape(short_lbl)}</a></li>'
                    )
            if has_standalone_capstones:
                cap_active = (not in_research) and (current_html == "capstones.html")
                cap_cls = ' class="active"' if cap_active else ""
                parts_html.append(
                    f'<li data-ch-id="capstones" data-ch-html="capstones.html" data-vol="{escape(vol_slug)}">'
                    f'<a href="{prefix}capstones.html"{cap_cls}>System Design Capstones (CAP-01–CAP-16)</a></li>'
                )
            parts_html.append("</ul></details>")
    else:
        for group_id, _label_zh, label_en, ch_ids in SIDEBAR_GROUPS:
            group_chapters = [chapters_by_id[cid] for cid in ch_ids if cid in chapters_by_id]
            if not group_chapters:
                continue
            is_group_open = False
            for ch in group_chapters:
                ch_html = chapter_site_html(ch)
                if (not in_research and ch_html == current_html) or (
                    active_ex_ch_id and ch["id"] == active_ex_ch_id
                ):
                    is_group_open = True
                    break
            open_attr = " open" if is_group_open else ""
            first_vol = ch_to_vol.get(str(group_chapters[0]["id"]), "vol1")
            parts_html.append(
                f'<details class="nav-group" data-group="{group_id}" data-vol="{escape(first_vol)}"{open_attr}>'
            )
            parts_html.append(
                f'<summary class="nav-group-summary">'
                f'<span class="nav-group-title">{escape(label_en)}</span>'
                f'<span class="nav-group-count">{len(group_chapters)}</span>'
                f"</summary>"
            )
            parts_html.append('<ul class="nav-list">')
            for ch in group_chapters:
                ch_html = chapter_site_html(ch)
                tracks = CHAPTER_TRACK_TAGS.get(ch["id"], "research")
                title = _strip_cjk(ch.get("title_en") or ch["title_zh"])
                if ch.get("authored"):
                    active = (not in_research) and (ch_html == current_html)
                    cls = ' class="active"' if active else ""
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-ch-html="{escape(ch_html)}" data-tracks="{escape(tracks)}">'
                        f'<a href="{prefix}{escape(ch_html)}"{cls}>{escape(title)}</a>'
                    )
                    if active and toc:
                        parts_html.append('<ul class="toc-sub">')
                        for level, hid, label in toc:
                            if level <= 3:
                                parts_html.append(f'<li><a href="#{hid}">{escape(_strip_cjk(label))}</a></li>')
                        parts_html.append("</ul>")
                    parts_html.append("</li>")
                else:
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-tracks="{escape(tracks)}">'
                        f'<span class="nav-planned">{escape(title)} (Planned)</span></li>'
                    )
            parts_html.append("</ul></details>")

    hb_count = len(authored_research(manifest))
    lab_count = _count_interactive_tools(manifest, root=ROOT)
    arch_count = _count_architecture_exhibits(root=ROOT)
    ex_href = (
        f"{prefix}{ex_docs_en[0]['html']}"
        if ex_docs_en
        else f"{prefix}research/05_exercises_audio_and_labs.html"
    )
    ex_label = f"📝 {len(ex_docs_en)} Exercise Workbooks" if ex_docs_en else "📝 Exercises &amp; Lab Guide (HB-05)"

    parts_html.append('<div class="sidebar-shortcuts" aria-label="Quick resources">')
    parts_html.append('<div class="sidebar-shortcuts-title">Quick Shortcuts</div>')
    parts_html.append('<ul class="nav-list sidebar-shortcut-list">')
    parts_html.append(
        f'<li><a href="{prefix}research/index.html"'
        + (' class="active"' if in_research else "")
        + f">📘 {hb_count} GPU Source Handbooks</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}labs.html"'
        + (' class="active"' if (not in_research and current_html == "labs.html") else "")
        + f">🧪 {lab_count} Interactive Labs Hub</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}architectures.html"'
        + (' class="active"' if (not in_research and current_html == "architectures.html") else "")
        + f">🏛️ Architecture Atlas ({arch_count} Exhibits)</a></li>"
    )
    parts_html.append(
        f'<li><a href="{escape(ex_href)}"'
        + (' class="active"' if active_ex is not None else "")
        + f">{ex_label}</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}ecosystem.html"'
        + (' class="active"' if (not in_research and current_html == "ecosystem.html") else "")
        + ">📊 Ecosystem &amp; 3-Track Cost</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}glossary.html"'
        + (' class="active"' if (not in_research and current_html == "glossary.html") else "")
        + ">📖 Interactive Glossary</a></li>"
    )
    parts_html.append("</ul>")

    if in_research and not v3_mode:
        parts_html.append('<details class="nav-group nav-group--compact" open>')
        parts_html.append('<summary class="nav-group-summary"><span class="nav-group-title">Source Handbooks</span></summary>')
        parts_html.append('<ul class="nav-list">')
        for hb in manifest.get("research_handbooks", []):
            if not hb.get("authored"):
                continue
            title = _strip_cjk(hb.get("title_en") or HB_TITLE_EN.get(hb["id"], hb["title_zh"]))
            cls = ' class="active"' if hb["html"] == current_html else ""
            parts_html.append(f'<li><a href="{escape(hb["html"])}"{cls}>{escape(title)}</a></li>')
        parts_html.append("</ul></details>")

    if active_ex is not None and ex_docs_en and not v3_mode:
        parts_html.append('<details class="nav-group nav-group--compact" open>')
        parts_html.append(f'<summary class="nav-group-summary"><span class="nav-group-title">All {len(ex_docs_en)} Workbooks</span></summary>')
        parts_html.append('<ul class="nav-list">')
        for ex in ex_docs_en:
            cls = ' class="active"' if ex["html"] == current_html else ""
            short_lbl = _strip_cjk(re.sub(r"^Workbook\s*·\s*", "", ex.get("title_en") or ex["id"]))
            parts_html.append(f'<li><a href="{prefix}{escape(ex["html"])}"{cls}>{escape(short_lbl)}</a></li>')
        parts_html.append("</ul></details>")

    parts_html.append("</div></nav></details>")
    return "\n".join(parts_html)


# ---------------------------------------------------------------------------
# Strict Zero-CJK English Data Bundles (glossary_data.js, ecosystem_data.js, labs_data.js)
# ---------------------------------------------------------------------------

_LIFECYCLE_EN_SUPPLEMENTS: list[dict[str, Any]] = [
    {
        "provider": "OpenAI",
        "apis": ["Sora 2", "Sora 2 Pro"],
        "status": "permanently_shutdown",
        "effective_date": "2026-09-24",
        "recommended_replacement": "OpenMOSS MOVA / LTX-2.5 / Kling 4.5 Preview",
        "note": "Hard shutdown on 2026-09-24; retained only as a historical joint audio-video generation reference.",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["lyria-realtime-exp"],
        "status": "permanently_shutdown",
        "effective_date": "2026-12-15",
        "recommended_replacement": "Lyria 4 ($0.10/track, 48 kHz stereo)",
        "note": "Hard shutdown on 2026-12-15; superseded by GA Lyria 4.",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"],
        "status": "price_change_upcoming",
        "scheduled_shutdown": "2027-01-01",
        "recommended_replacement": "New official rate card effective 2027-01-01 (2x adjustment)",
        "note": "Flash TTS increases from $9 to $18 / 1M audio output tokens; Flash-Lite TTS from $6 to $12 / 1M.",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-4o", "gpt-4.1 (audio/chat legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-14",
        "recommended_replacement": "gpt-live-1.2 / gpt-realtime-2.1",
        "note": "OpenAI 2027 Q1 retirement wave 2; migrate legacy audio chat entrypoints ahead of cutoff.",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-realtime (legacy)", "gpt-audio (legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-20",
        "recommended_replacement": "gpt-live-1.2 / gpt-realtime-2.1",
        "note": "OpenAI 2027 Q1 retirement wave 3; legacy realtime and audio endpoints sunset.",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-3.1-flash-tts-preview"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-30",
        "recommended_replacement": "gemini-3.8-flash-tts",
        "note": "Official deprecation window extended to 2027-01-30 (still in transition as of 2026-12-25).",
    },
    {
        "provider": "OpenAI",
        "apis": ["whisper-1", "gpt-4o-transcribe (legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-02-26",
        "recommended_replacement": "gpt-transcribe ($0.0045/min) / gpt-live-transcribe ($0.017/min)",
        "note": "OpenAI 2027 Q1 retirement wave 4; classic whisper-1 hosted API retires.",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-live-1", "gemini-live-duplex-1"],
        "status": "active",
        "release_date": "2026-12-16",
        "recommended_replacement": "GA production flagship",
        "note": "gemini-live-1 offers 95% implicit context caching and 1 FPS video at $0.015/min; gemini-live-duplex-1 bills per-second linearly ($0.09/min audio, $0.105/min A/V, $0.02/min standby).",
    },
    {
        "provider": "Meta",
        "apis": ["muse-realtime-voice-1.0 (Meta Muse)"],
        "status": "active",
        "release_date": "2026-12-17",
        "recommended_replacement": "GA production flagship",
        "note": "Meta's native full-duplex S2S API (wss://api.meta.ai/v1/voice/realtime) at $0.02/min with async background task delegation.",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-live-1.2"],
        "status": "active",
        "release_date": "2026-12-18",
        "recommended_replacement": "GA production flagship",
        "note": "Native full-duplex audio, video, and screen sharing at $0.05/min audio, $0.07/min A/V, and $0.02/min standby (backend LLM tokens billed separately).",
    },
    {
        "provider": "Mistral AI",
        "apis": ["Voxtral 3.1 (Transcribe / Realtime / Mini TTS 3.1)"],
        "status": "active",
        "release_date": "2026-12-21",
        "recommended_replacement": "Replaces Voxtral 3",
        "note": "Mini Transcribe 3.1 $0.0035/min, Realtime 3.1 $0.008/min, and Mini TTS 3.1 $13/1M chars across 39 languages / 43 voices.",
    },
    {
        "provider": "Alibaba",
        "apis": ["qwen3.8-omni-flash-realtime"],
        "status": "active",
        "release_date": "2026-12-23",
        "recommended_replacement": "Model Studio OpenAI-compatible Realtime API",
        "note": "Sub-second multimodal realtime audio endpoint (distinct from text-output qwen3.8-omni-flash).",
    },
]

_METRIC_RULERS_EN: list[dict[str, Any]] = [
    {
        "id": "wer",
        "name": "WER / CER / MER (Word / Char / Mixed Error Rate)",
        "direction": "Lower is better (↓)",
        "unit": "%",
        "tiers": [
            {"level": "excellent", "label": "Excellent", "range": "< 3% (clean) / < 7% (complex)", "feel": "Virtually zero manual cleanup; occasional rare named-entity spelling slips."},
            {"level": "good", "label": "Production-Ready", "range": "3%-6% (clean) / 7%-12% (noisy)", "feel": "Fluent daily dialogue and captions; long-tail domain terms benefit from hotwords/RAG."},
            {"level": "warn", "label": "Caution", "range": "12%-20%", "feel": "1-3 wrong words per utterance; downstream LLM intent understanding starts drifting."},
            {"level": "bad", "label": "Unusable", "range": "> 20%", "feel": "Severe semantic gaps causing repeated clarification loops in voice agents."},
        ],
        "redline": "Lock the exact text normalizer (e.g. Whisper Normalizer) across systems; report MER on code-switching rather than English-only WER.",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "v2v",
        "name": "V2V End-to-End Latency / TTFA (Time-to-First-Audio)",
        "direction": "Lower is better (↓)",
        "unit": "ms",
        "tiers": [
            {"level": "excellent", "label": "Live Phone Feel", "range": "V2V < 350 ms / TTFA < 180 ms", "feel": "Matches natural ~200 ms human turn-taking cadence with almost zero perceived pause."},
            {"level": "good", "label": "Smooth Dialogue", "range": "V2V 350-550 ms / TTFA 180-300 ms", "feel": "Responsive conversation; feels natural when paired with <=150 ms barge-in yield."},
            {"level": "warn", "label": "Noticeable Lag", "range": "V2V 600-1000 ms", "feel": "Users often think the agent missed them and speak again, causing double barge-ins."},
            {"level": "bad", "label": "Walkie-Talkie Dead Air", "range": "V2V > 1100 ms", "feel": "Classic 3-stage serial cascade pause that breaks natural conversational flow."},
        ],
        "redline": "Always report P50/P95/P99 tail latencies over the full pipeline (including VAD/EOT and network jitter), not single-module first-frame time.",
        "chapter_url": "18_full-duplex-16step-webrtc-svad.html",
    },
    {
        "id": "utmos",
        "name": "Blind Human MOS / UTMOS Proxy Naturalness",
        "direction": "Higher is better (↑)",
        "unit": "1-5 scale",
        "tiers": [
            {"level": "excellent", "label": "Near-Human", "range": ">= 4.2", "feel": "Rich timbre and fluid prosody; difficult to distinguish from human speech in blind tests."},
            {"level": "good", "label": "Commercial Quality", "range": "3.8-4.2", "feel": "Clean and intelligible; subtle flatness may appear on long emotional shifts or breaths."},
            {"level": "warn", "label": "Audible Synthesis", "range": "3.2-3.8", "feel": "Metallic sheen, flat intonation, or splice seams cause listener fatigue over long sessions."},
            {"level": "bad", "label": "Severe Degradation", "range": "< 3.2", "feel": "Robotic buzzing, muffled syllables, or tone collapse unsuitable for live dialogue."},
        ],
        "redline": "Redline 1: Never compare absolute MOS across separate listening panels. Redline 2: Proxy scores (UTMOS/FAD/LLM judges) never replace blind human listening.",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "sim",
        "name": "SIM-o (Speaker Similarity vs. Original Reference)",
        "direction": "Higher is better (↑)",
        "unit": "Cosine [-1, 1]",
        "tiers": [
            {"level": "excellent", "label": "High Fidelity", "range": ">= 0.72", "feel": "Timbre, vocal tract placement, and voiceprint closely match the enrolled speaker."},
            {"level": "good", "label": "Clearly Recognizable", "range": "0.60-0.72", "feel": "Identifiable as the same speaker, with mild drift under strong emotion or cross-lingual transfer."},
            {"level": "warn", "label": "Loose Resemblance", "range": "0.45-0.60", "feel": "Only gender and rough age match; familiar listeners notice a different voice."},
            {"level": "bad", "label": "Identity Lost", "range": "< 0.45", "feel": "Collapses back toward the model's average default voice."},
        ],
        "redline": "Always lock cross-model comparisons to SIM-o (original reference waveform); never inflate scores using SIM-r (codec-reconstructed reference).",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "rtf",
        "name": "Hop-Normalized RTF / RTFx (Real-Time Factor)",
        "direction": "RTF lower is better (↓) / RTFx higher is better (↑)",
        "unit": "ratio / speedup",
        "tiers": [
            {"level": "excellent", "label": "High-Concurrency Headroom", "range": "RTF < 0.10 (RTFx > 10x)", "feel": "One GPU sustains dozens of concurrent streaming sessions with rock-solid tail latency."},
            {"level": "good", "label": "Stable Real-Time", "range": "RTF 0.10-0.50 (RTFx 2-10x)", "feel": "Handles single to moderate concurrent streaming without queue buildup."},
            {"level": "warn", "label": "Queue Edge", "range": "RTF 0.50-0.95", "feel": "Minor traffic bursts trigger backlog accumulation and chunk-to-chunk jitter spikes."},
            {"level": "bad", "label": "Non-Real-Time", "range": "RTF >= 1.0 (RTFx <= 1x)", "feel": "Slower than playback; lag grows linearly as (RTF - 1)*T over continuous speech."},
        ],
        "redline": "Redline 3: Streaming RTF must divide by newly emitted hop duration D_hop, never by overlapped window duration D_win.",
        "chapter_url": "22_streaming-serving-quant-rollback.html",
    },
    {
        "id": "erle",
        "name": "ERLE (Echo Return Loss Enhancement)",
        "direction": "Higher is better (↑)",
        "unit": "dB",
        "tiers": [
            {"level": "excellent", "label": "Clean Full-Duplex", "range": ">= 25 dB", "feel": "Loudspeaker playback rarely bleeds into the mic; safe for simultaneous talk-and-listen."},
            {"level": "good", "label": "Production Acceptable", "range": "15-25 dB", "feel": "Reliable at normal room volume; residual echo suppression handles close-mic peaks."},
            {"level": "warn", "label": "Echo Leakage", "range": "8-15 dB", "feel": "High speaker volume frequently triggers false self-barge-in interruptions."},
            {"level": "bad", "label": "Self-Barge-In Loop", "range": "< 8 dB", "feel": "Agent cuts itself off within 100 ms of speaking, causing stutter loops."},
        ],
        "redline": "Verify on real speakerphone / laptop loudspeaker hardware (not headphones alone) to catch WebAudio AEC bypass bugs.",
        "chapter_url": "21_voice-agents-frameworks-edge-cases.html",
    },
    {
        "id": "sync",
        "name": "Audio-Visual Sync Offset Δ_sync (ITU-R BT.1359)",
        "direction": "Closer to 0 ms is better",
        "unit": "ms (- = audio late, + = audio early)",
        "tiers": [
            {"level": "excellent", "label": "Imperceptible", "range": "-45 ms to +15 ms", "feel": "Broadcast-grade lip-sync lock between speech acoustics and visemes."},
            {"level": "good", "label": "Acceptable Window", "range": "-125 ms to +45 ms", "feel": "Within ITU-R BT.1359 acceptability bounds (humans tolerate lagging audio more than early audio)."},
            {"level": "warn", "label": "Visible Drift", "range": "-185 to -125 ms or +45 to +90 ms", "feel": "Viewers immediately notice lip-movement mismatch, hurting immersion."},
            {"level": "bad", "label": "Desynchronized", "range": "< -185 ms or > +90 ms", "feel": "Audio and visual channels feel detached, degrading comprehension and trust."},
        ],
        "redline": "Human perception is sharply asymmetric: audio leading video by +45 ms already feels broken, far stricter than audio lag.",
        "chapter_url": "37_elective-spatial-arrays-avatars-embodied.html",
    },
]

_SOTA_META_EN: dict[str, tuple[str, str]] = {
    "matrix_1_open_asr_leaderboard": ("ASR & Multilingual Transcription", "Ch 06-08 / Ch 32"),
    "matrix_2_seed_tts_and_emergent_tts": ("TTS & Zero-Shot Voice Cloning", "Ch 17 / Ch 35 / Ch 34"),
    "matrix_3_neural_codec_reconstruction": ("Neural Audio Codecs & Low-Bitrate Reconstruction", "Ch 17 / Ch 34"),
    "matrix_4_audio_understanding_and_reasoning": ("Audio Understanding & Acoustic Reasoning (MMAU / MMAR)", "Ch 10-11 / Ch 15 / Ch 33"),
    "matrix_5_full_duplex_and_voice_agent": ("Full-Duplex Dialogue & Voice Agents (Tau / FDB)", "Ch 18-21 / Ch 33"),
    "matrix_6_omni_modal_and_long_audio": ("Omni-Modal Understanding & Long Audio (Video-MME)", "Ch 12-15 / Ch 33"),
    "matrix_7_audiogen_v2a_music_sep": ("Music, SFX, Video-to-Audio & Separation", "Ch 36 / Ch 32"),
}

_SOTA_SUBTABLE_EN: dict[str, str] = {
    "entries": "Core Leaderboard",
    "granite_speech_5_0_paper_7set": "7-Set Paper Harness (Granite 5.0)",
    "revised_2026_9set_with_urgent24": "Revised 2026 9-Set (with URGENT24 Noise)",
    "same_harness_multilingual_qwen3_asr_tab3": "Same-Harness Multilingual (Qwen3-ASR Tab.3)",
    "same_harness_mandarin_4set_firered": "Same-Harness Mandarin 4-Set (FireRed)",
    "hf_2026_06_26_7set_no_tedlium": "HF 2026-06 7-Set (excl. TEDLIUM)",
    "seed_tts_eval": "Seed-TTS-Eval Zero-Shot",
    "minimax_multilingual_tts_fish_s2": "Multilingual TTS Same-Harness",
    "edge_and_expressive_tts_2026": "2026 Edge & Expressive TTS",
    "emergent_tts_eval_winrate_vs_gpt4o_mini_tts_alloy": "EmergentTTS-Eval Win Rate (vs. 2025-05 Baseline)",
    "static_subjective_scores": "TTSDS2 Static Subjective Scores",
    "artificial_analysis_voice_arena_2026_12": "Artificial Analysis Voice Arena (2026-12)",
    "signal_and_perceptual_table": "Signal Reconstruction & Perceptual Metrics",
    "librispeech_2026_transformer_codecs": "2026 Transformer Codecs",
    "specialized_and_continuous_codecs_2026": "Low-Frame-Rate & Continuous Latent Codecs",
    "ultra_low_bitrate_generative_codecs": "Ultra-Low-Bitrate Generative Codecs",
    "full_duplex_bench_v1_v15": "Full-Duplex-Bench v1 / v1.5",
    "full_duplex_2026_frontier": "2026 Full-Duplex Frontier",
    "full_duplex_bench_v3": "Full-Duplex-Bench v3",
    "voice_agent_bench_table3": "VoiceAgentBench",
    "tau3_voice_late_2026": "Tau-Voice / Tau3 Late-2026",
    "long_audio_benchmarks": "Long-Audio Benchmarks",
    "subtable_a_v2a_foley": "A. Video-to-Audio / Foley",
    "subtable_b_full_song_music": "B. Full-Song Music Generation",
    "subtable_c_prompted_separation_and_se": "C. Prompted Separation & SE",
    "vggsound_mmaudio_tab1": "A1. VGGSound (MMAudio Tab.1)",
    "thinksound_cot_tab1": "A2. ThinkSound CoT (Tab.1)",
    "kling_audio_eval_and_moviegen_hunyuan": "A3. Kling / MovieGen / Hunyuan",
    "vggsound_audiox_tab3": "A4. VGGSound (AudioX Tab.3)",
    "wildsongbench_yue2_tab1_tab2": "B1. WildSongBench (YuE2 Tab.1/2)",
    "ace_step_15_tab1_and_diffrhythm2": "B2. ACE-Step 1.5 / DiffRhythm 2",
}


def _classify_license_traffic_light_en(code: str, trap: str) -> tuple[str, list[str]]:
    low = f"{code} {trap}".lower()
    layers: list[str] = []
    if any(k in low for k in ("gpl", "agpl", "copyleft", "code")):
        layers.append("Code")
    if any(k in low for k in ("weight", "checkpoint", "research", "nc", "non-commercial", "cpml", "revenue", "mau", "rail", "community", "facl", "closed")):
        layers.append("Weights")
    if any(k in low for k in ("dataset", "corpus", "emilia", "wham", "ears", "indicvoices", "provenance", "taint", "data")):
        layers.append("Data")
    if any(k in low for k in ("dep", "whisper", "hubert", "wavlm", "muq", "phonemizer", "espeak", "llama", "gemma")):
        layers.append("Dependencies")
    if not layers:
        layers.append("Weights")

    if any(
        k in low
        for k in (
            "non-commercial",
            "cc-by-nc",
            "gpl-3",
            "agpl",
            "cpml",
            "research license",
            "oneway nc",
            "closed",
            "prohibits",
            "no free commercial",
        )
    ):
        light = "red"
    elif any(
        k in low
        for k in ("revenue", "mau", "threshold", "terms of use", "aup", "gated", "attribution", "community", "hosted", "clause", "sa-4.0", "mit/apache")
    ):
        light = "yellow"
    else:
        light = "green"
    return light, layers


def parse_glossary_bundle_en(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Parse docs/glossary.md (EN section) + Appendix A dynamically via manifest_utils (strictly 0 CJK)."""
    cutoff = edition_cutoff_date(manifest)
    chapter_by_num = site_data_bundle._build_chapter_num_map(manifest)
    appendix_map = site_data_bundle._appendix_letter_map(manifest)
    strip_md = site_data_bundle._strip_md
    split_row = site_data_bundle._split_md_table_row
    tex_plain = site_data_bundle._tex_to_readable_plain
    initial_bucket = site_data_bundle._initial_bucket
    resolve_ref = site_data_bundle._resolve_ref_url
    classify_term = site_data_bundle._classify_glossary_term

    glossary_path = root / "docs" / "glossary.md"
    glossary_text = glossary_path.read_text(encoding="utf-8") if glossary_path.is_file() else ""

    in_english = False
    in_az = False
    current_group = 0
    az_abbr_by_zh: dict[str, str] = {}
    zh_meta_by_num: dict[str, dict[str, Any]] = {}
    en_rows: dict[str, dict[str, Any]] = {}

    for raw_line in glossary_text.splitlines():
        line = raw_line.strip()
        if re.match(r"^##\s+English\b", line, re.IGNORECASE):
            in_english = True
            in_az = False
            current_group = 0
            continue
        if ("A–Z" in line or "A-Z" in line) and line.startswith("##"):
            in_az = True
            continue
        if line.startswith("## "):
            in_az = False
            gm = re.match(r"^##\s+([一二三四五六七])、(.+)$", line)
            if gm:
                cn_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7}
                current_group = cn_map.get(gm.group(1), 0)
            continue
        if not line.startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) < 4 or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        if in_az and not in_english and len(cells) >= 2:
            abbr = _strip_cjk(strip_md(cells[0]))
            zh_name = strip_md(cells[1])
            if abbr and zh_name and abbr.lower() != "abbreviation":
                az_abbr_by_zh[zh_name] = abbr
            continue

        num_raw = strip_md(cells[0])
        num_m = _GLOSSARY_NUM_RE.match(num_raw)
        if not num_m:
            continue
        num = num_m.group(1).zfill(3)

        if not in_english and len(cells) >= 5:
            zh_name = strip_md(cells[1])
            en_name = _strip_cjk(strip_md(cells[2]))
            ref = _strip_cjk(strip_md(cells[4]))
            zh_meta_by_num[num] = {
                "group": current_group,
                "en": en_name,
                "ref": ref,
                "abbr": az_abbr_by_zh.get(zh_name, ""),
            }
        elif in_english and len(cells) >= 4:
            en_rows[num] = {
                "en": _strip_cjk(strip_md(cells[1])),
                "def_en": _strip_cjk(strip_md(cells[2])),
                "ref": _strip_cjk(strip_md(cells[3])),
            }

    # Load schema/glossary_ssot.json for EN plain takeaways, related labs, and group metadata
    gl_ssot_path = root / "schema" / "glossary_ssot.json"
    gl_ssot_by_num: dict[str, dict[str, Any]] = {}
    if gl_ssot_path.is_file():
        gl_ssot_raw = json.loads(gl_ssot_path.read_text(encoding="utf-8"))
        for st in gl_ssot_raw.get("terms") or []:
            if not isinstance(st, dict):
                continue
            sid = str(st.get("id") or "").strip().zfill(3)
            if sid:
                gl_ssot_by_num[sid] = st

    terms: list[dict[str, Any]] = []
    for num in sorted(set(en_rows.keys()) | set(zh_meta_by_num.keys()), key=int):
        zm = zh_meta_by_num.get(num, {})
        er = en_rows.get(num, {})
        sr = gl_ssot_by_num.get(num, {})
        en_term = er.get("en") or zm.get("en") or _strip_cjk(strip_md(str(sr.get("term_en") or ""))) or f"Term #{num}"
        def_en = er.get("def_en") or _strip_cjk(strip_md(str(sr.get("definition_en") or ""))) or en_term
        ref = er.get("ref") or zm.get("ref") or _strip_cjk(strip_md(str(sr.get("canonical_chapter") or ""))) or ""
        ref_clean = re.sub(r"\bCh\s*20\s*§\s*21\.3\b", "Ch 20 §20.3", ref)
        abbr = _strip_cjk(strip_md(str(sr.get("abbrev") or ""))) or zm.get("abbr") or site_data_bundle._extract_abbr(en_term, {})
        abbr = _strip_cjk(abbr)
        cat = classify_term(int(zm.get("group") or 0), ref_clean, en_term)
        url = resolve_ref(ref_clean, chapter_by_num, appendix_map=appendix_map)
        initial = initial_bucket(abbr or en_term)
        plain_en = _strip_cjk(tex_plain(strip_md(str(sr.get("plain_en") or "")) or def_en))
        related_labs = [
            _strip_cjk(strip_md(str(lid))).lower()
            for lid in (sr.get("related_labs") or [])
            if str(lid).strip()
        ]
        terms.append(
            {
                "id": f"gl-{num}",
                "num": num,
                "term": en_term,
                "en": en_term,
                "abbr": abbr,
                "cat": cat,
                "category": cat,
                "group_en": _strip_cjk(strip_md(str(sr.get("group_en") or ""))),
                "def_en": def_en,
                "plain": plain_en,
                "plain_en": plain_en,
                "related_labs": related_labs,
                "ssot_anchor": _strip_cjk(strip_md(str(sr.get("anchor") or f"term-{num}"))),
                "ref": ref_clean,
                "url": url,
                "initial": initial,
            }
        )

    # Parse English Appendix A dynamically via manifest_utils.all_appendix_entries()
    appendix_path, appendix_html, appendix_sec_prefix = site_data_bundle._appendix_a_info(
        manifest, root=root, english=True
    )
    if appendix_path is None:
        for app_entry in all_appendix_entries(manifest):
            fname = str(app_entry.get("file") or "")
            cand = root / "chapters_en" / fname
            if fname and cand.is_file():
                appendix_path = cand
                appendix_html = str(app_entry.get("html") or (Path(fname).stem + ".html"))
                break
    appendix_text = appendix_path.read_text(encoding="utf-8") if appendix_path else ""
    appendix_collisions_url = (
        f"{appendix_html}#sec-{appendix_sec_prefix.lower()}-1-2"
        if appendix_html
        else "index.html"
    )

    rules_n1_n9: list[dict[str, str]] = []
    collisions: list[dict[str, Any]] = []
    symbols: list[dict[str, Any]] = []

    section_mode = ""
    current_domain = ""
    sym_idx = 0
    _h3_rules_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.1\b")
    _h3_collisions_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.2\b")
    _h3_symbols_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.3\b")
    _h2_end_re = re.compile(r"^##\s+(?:[A-Z]|\d+)\.[23]\b")

    for raw_line in appendix_text.splitlines():
        line = raw_line.strip()
        if _h3_rules_re.match(line):
            section_mode = "rules"
            continue
        if _h3_collisions_re.match(line):
            section_mode = "collisions"
            continue
        if _h3_symbols_re.match(line):
            section_mode = "symbols"
            continue
        if _h2_end_re.match(line):
            section_mode = ""
            continue
        if section_mode == "symbols" and line.startswith("#### "):
            heading = _strip_cjk(strip_md(line[5:]))
            if "reverse-lookup" in heading.lower() or "reverse lookup" in heading.lower():
                section_mode = ""
            else:
                current_domain = heading
            continue
        if not section_mode or not line.startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) < 4 or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        h0 = _strip_cjk(strip_md(cells[0])).lower()
        if h0 in (
            "rule",
            "rule id",
            "colliding symbol",
            "original colliding symbol",
            "raw colliding symbol",
            "symbol",
            "letter / greek block",
        ):
            continue

        if section_mode == "rules":
            rules_n1_n9.append(
                {
                    "id": _strip_cjk(strip_md(cells[0])),
                    "dimension": _strip_cjk(strip_md(cells[1])),
                    "convention": _strip_cjk(strip_md(cells[2])),
                    "anti_collision": _strip_cjk(strip_md(cells[3])),
                }
            )
        elif section_mode == "collisions":
            sym_tex = _strip_cjk(strip_md(cells[0]))
            sym_plain = _strip_cjk(strip_md(tex_plain(sym_tex)))
            conflict_clean = _strip_cjk(strip_md(cells[1]))
            canonical_clean = _strip_cjk(strip_md(cells[2]))
            chapters_clean = _strip_cjk(strip_md(cells[3]))
            collisions.append(
                {
                    "id": f"col-{len(collisions) + 1:02d}",
                    "symbol_tex": sym_tex,
                    "symbol": sym_plain,
                    "conflict": conflict_clean,
                    "canonical": canonical_clean,
                    "plain": _strip_cjk(
                        tex_plain(f"Common conflict: {conflict_clean}. Unified book convention: {canonical_clean}")
                    ),
                    "chapters": chapters_clean,
                    "cat": "symbols",
                    "initial": initial_bucket(sym_plain),
                    "url": appendix_collisions_url,
                }
            )
        elif section_mode == "symbols":
            sym_idx += 1
            sym_tex = _strip_cjk(strip_md(cells[0]))
            sym_plain = _strip_cjk(strip_md(tex_plain(sym_tex)))
            meaning_clean = _strip_cjk(strip_md(cells[1]))
            anchor_clean = _strip_cjk(strip_md(cells[2]))
            ref_clean = _strip_cjk(strip_md(cells[3]))
            intuition_clean = _strip_cjk(strip_md(cells[4])) if len(cells) >= 5 else ""
            plain_parts = [meaning_clean]
            if anchor_clean:
                plain_parts.append(f"({anchor_clean})")
            if intuition_clean:
                plain_parts.append(f"— {intuition_clean}")
            symbols.append(
                {
                    "id": f"sym-{sym_idx:03d}",
                    "symbol_tex": sym_tex,
                    "symbol": sym_plain,
                    "meaning": meaning_clean,
                    "anchor": anchor_clean,
                    "intuition": intuition_clean,
                    "plain": _strip_cjk(tex_plain(" ".join(plain_parts))),
                    "ref": ref_clean,
                    "domain": current_domain,
                    "cat": "symbols",
                    "category": "Symbols",
                    "initial": initial_bucket(sym_plain),
                    "url": resolve_ref(ref_clean, chapter_by_num, appendix_map=appendix_map),
                }
            )

    # Load schema/symbols_ssot.json (strictly zero-CJK EN projection)
    sym_ssot_path = root / "schema" / "symbols_ssot.json"
    symbols_ssot_items: list[dict[str, Any]] = []
    symbol_capsules: dict[str, dict[str, Any]] = {}
    symbols_ssot_rules: list[dict[str, str]] = []
    symbols_ssot_ruling: dict[str, Any] = {}
    if sym_ssot_path.is_file():
        sym_ssot_raw = json.loads(sym_ssot_path.read_text(encoding="utf-8"))

        def _project_en_only(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {
                    k: _project_en_only(v)
                    for k, v in obj.items()
                    if not k.endswith("_zh")
                }
            if isinstance(obj, list):
                return [_project_en_only(v) for v in obj]
            if isinstance(obj, str):
                return _strip_cjk(strip_md(obj))
            return obj

        symbols_ssot_ruling = _project_en_only(sym_ssot_raw.get("red_team_ruling") or {})
        symbols_ssot_rules = _project_en_only(sym_ssot_raw.get("global_rules_n1_n9") or [])
        for s_item in sym_ssot_raw.get("symbols") or []:
            if not isinstance(s_item, dict):
                continue
            sid = _strip_cjk(strip_md(str(s_item.get("id") or "")))
            latex_raw = _strip_cjk(strip_md(str(s_item.get("latex") or "")))
            sym_plain = _strip_cjk(tex_plain(latex_raw))
            prim_ch = _strip_cjk(strip_md(str(s_item.get("primary_chapter") or "")))
            capsule = {
                "id": sid,
                "latex": latex_raw,
                "symbol": sym_plain,
                "role": _strip_cjk(strip_md(str(s_item.get("role") or ""))),
                "name_en": _strip_cjk(strip_md(str(s_item.get("name_en") or ""))),
                "plain_en": _strip_cjk(tex_plain(strip_md(str(s_item.get("plain_en") or "")))),
                "unit_en": _strip_cjk(tex_plain(strip_md(str(s_item.get("unit_en") or "")))),
                "forbidden_bare": bool(s_item.get("forbidden_bare", False)),
                "primary_chapter": prim_ch,
                "url": resolve_ref(prim_ch, chapter_by_num, appendix_map=appendix_map),
                "disambiguation_en": _strip_cjk(tex_plain(strip_md(str(s_item.get("disambiguation_en") or "")))),
            }
            symbols_ssot_items.append(capsule)
            if sid:
                symbol_capsules[sid] = capsule

    # Build strictly-English labs lookup so glossary cards link directly to interactive labs/sims
    labs_lookup: dict[str, dict[str, str]] = {}
    for lab_rec in site_data_bundle.extract_lab_records(manifest, root=root):
        lid = str(lab_rec["id"]).lower()
        rel_file = str(lab_rec["file"]).lstrip("/")
        labs_lookup[lid] = {
            "id": lid,
            "badge": _strip_cjk(str(lab_rec["badge"])),
            "title_en": _strip_cjk(str(lab_rec["title_en"])),
            "chapters": _strip_cjk(str(lab_rec.get("chapters", ""))),
            "file": rel_file,
            "url_en": _append_lang_en(f"../{rel_file}"),
        }

    tooltip_map: dict[str, dict[str, str]] = {}
    for t in terms:
        entry = {
            "id": t["id"],
            "title": _strip_cjk(tex_plain(t["en"])),
            "def": t["plain"],
            "plain_en": t["plain_en"],
            "ref": t["ref"],
            "url": f"glossary.html#{t['id']}",
            "chapter_url": t["url"],
            "cat": t["cat"],
        }
        if t["abbr"] and len(t["abbr"]) >= 2:
            tooltip_map.setdefault(t["abbr"], entry)
        if t["en"] and 2 <= len(t["en"]) <= 36:
            tooltip_map.setdefault(t["en"], entry)
    for col in collisions:
        key = col["symbol"].split(",")[0].strip()
        if key and key not in tooltip_map:
            tooltip_map[key] = {
                "id": col["id"],
                "title": _strip_cjk(tex_plain(f"Symbol Collision · {col['symbol']}")),
                "def": col["plain"],
                "ref": col["chapters"],
                "url": f"glossary.html#{col['id']}",
                "chapter_url": col["url"],
                "cat": "symbols",
            }

    categories_en = [
        {"id": c["id"], "label_en": c["label_en"]}
        for c in site_data_bundle.GLOSSARY_CATEGORIES
    ]
    payload: dict[str, Any] = {
        "schema": site_data_bundle.SCHEMA_VERSION,
        "lang": "en",
        "cutoff_date": cutoff,
        "categories": categories_en,
        "counts": {
            "terms": len(terms),
            "symbols": len(symbols),
            "symbols_ssot": len(symbols_ssot_items),
            "collisions": len(collisions),
            "rules": len(rules_n1_n9),
            "tooltips": len(tooltip_map),
            "labs": len(labs_lookup),
        },
        "terms": terms,
        "symbols": symbols,
        "symbols_ssot": {
            "count": len(symbols_ssot_items),
            "red_team_ruling": symbols_ssot_ruling,
            "global_rules_n1_n9": symbols_ssot_rules,
            "symbols": symbols_ssot_items,
            "capsules": symbol_capsules,
        },
        "labs_lookup": labs_lookup,
        "collisions": collisions,
        "rules_n1_n9": rules_n1_n9,
        "tooltip_map": tooltip_map,
    }
    payload["bundle_sha256"] = site_data_bundle._canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


def _normalize_lifecycle_en(snapshot_notices: list[dict[str, Any]], cutoff: str) -> list[dict[str, Any]]:
    strip_md = site_data_bundle._strip_md
    canon_tok = site_data_bundle._canonical_api_token
    items: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    key_to_item: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def _days_until(target_date_str: str) -> int | None:
        try:
            return (date.fromisoformat(target_date_str) - date.fromisoformat(cutoff)).days
        except Exception:
            return None

    def _add(raw: dict[str, Any], source_tag: str) -> None:
        provider = _strip_cjk(strip_md(str(raw.get("provider") or "")))
        apis_raw = raw.get("apis") or (
            [raw["api"]] if raw.get("api") else raw.get("models") or ([raw["product"]] if raw.get("product") else [])
        )
        apis = [_strip_cjk(strip_md(str(a))) for a in apis_raw if str(a).strip()]
        if not apis:
            return
        status = str(raw.get("status") or "active").strip()
        target_date = str(
            raw.get("scheduled_shutdown")
            or raw.get("effective_date")
            or raw.get("release_date")
            or raw.get("notice_date")
            or ""
        ).strip()

        norm_tokens = [canon_tok(a) for a in apis]
        norm_tokens = [tok for tok in norm_tokens if tok]
        exact_key = f"{provider.lower()}::{status}::{target_date}::{'|'.join(norm_tokens)}"
        if exact_key in seen_exact:
            return

        matched_existing: dict[str, Any] | None = None
        for tok in norm_tokens:
            k = (provider.lower(), status, target_date, tok)
            if k in key_to_item:
                matched_existing = key_to_item[k]
                break

        if matched_existing is not None:
            existing_norms = {canon_tok(a) for a in matched_existing["apis"]}
            for a in apis:
                nt = canon_tok(a)
                if nt and nt not in existing_norms:
                    matched_existing["apis"].append(a)
                    existing_norms.add(nt)
                    key_to_item[(provider.lower(), status, target_date, nt)] = matched_existing
            seen_exact.add(exact_key)
            return

        seen_exact.add(exact_key)

        days_left = _days_until(target_date) if target_date and status in ("deprecated", "price_change_upcoming") else None
        if status in ("permanently_shutdown", "deprecated_auto_routed"):
            urgency = "shutdown"
        elif status == "deprecated":
            urgency = "critical" if (days_left is not None and days_left <= 30) else "warn"
        elif status == "price_change_upcoming":
            urgency = "critical" if (days_left is not None and days_left <= 14) else "warn"
        elif status in ("archived_unmaintained", "active_no_native_audio_input"):
            urgency = "caution"
        else:
            urgency = "active"

        rec = {
            "provider": provider,
            "apis": apis,
            "status": status,
            "urgency": urgency,
            "target_date": target_date,
            "days_left": days_left,
            "replacement": _strip_cjk(strip_md(str(raw.get("recommended_replacement") or ""))),
            "note": _strip_cjk(strip_md(str(raw.get("note") or ""))),
            "source_tag": source_tag,
        }
        items.append(rec)
        for tok in norm_tokens:
            key_to_item[(provider.lower(), status, target_date, tok)] = rec

    valid_snapshot = [entry for entry in snapshot_notices if isinstance(entry, dict)]
    if valid_snapshot:
        for entry in valid_snapshot:
            _add(entry, "snapshot")
    else:
        for entry in _LIFECYCLE_EN_SUPPLEMENTS:
            _add(entry, cutoff)

    urgency_rank = {"shutdown": 0, "critical": 1, "warn": 2, "caution": 3, "active": 4}
    items.sort(
        key=lambda x: (
            urgency_rank.get(x["urgency"], 9),
            x["days_left"] if isinstance(x["days_left"], int) else 99999,
            x["provider"],
        )
    )
    return items


def _clean_sota_matrices_en(raw_matrices: dict[str, Any]) -> list[dict[str, Any]]:
    strip_md = site_data_bundle._strip_md
    strip_deep = site_data_bundle._strip_md_deep

    def _append_table_rows_en(t_key: str, t_label: str, row_list: list[Any], tables_acc: list[dict[str, Any]]) -> None:
        if not (isinstance(row_list, list) and row_list and all(isinstance(r, dict) for r in row_list)):
            return
        cols: list[str] = []
        rows: list[dict[str, Any]] = []
        for row in row_list:
            flat: dict[str, Any] = {}
            for rk, rv in row.items():
                if isinstance(rv, (dict, list)):
                    flat[rk] = _strip_cjk(json.dumps(strip_deep(rv), ensure_ascii=False))
                elif isinstance(rv, str):
                    flat[rk] = _strip_cjk(strip_md(rv))
                else:
                    flat[rk] = rv
                if rk not in cols:
                    cols.append(rk)
            rows.append(flat)
        tables_acc.append(
            {
                "key": t_key,
                "label": _strip_cjk(t_label),
                "columns": cols,
                "rows": rows,
            }
        )

    out: list[dict[str, Any]] = []
    for idx, (m_key, m_val) in enumerate(raw_matrices.items(), start=1):
        if not isinstance(m_val, dict):
            continue
        title, ch_ref = _SOTA_META_EN.get(m_key, (m_key, "Ch 15"))
        proto = m_val.get("protocol_8_elements") or {}
        tables: list[dict[str, Any]] = []
        for sub_key, sub_val in m_val.items():
            if sub_key == "protocol_8_elements":
                continue
            if isinstance(sub_val, list):
                _append_table_rows_en(sub_key, _SOTA_SUBTABLE_EN.get(sub_key, sub_key), sub_val, tables)
            elif isinstance(sub_val, dict):
                if isinstance(sub_val.get("entries"), list):
                    _append_table_rows_en(sub_key, _SOTA_SUBTABLE_EN.get(sub_key, sub_key), sub_val["entries"], tables)
                else:
                    for nested_key, nested_val in sub_val.items():
                        if isinstance(nested_val, dict) and isinstance(nested_val.get("entries"), list):
                            _append_table_rows_en(
                                f"{sub_key}__{nested_key}",
                                _SOTA_SUBTABLE_EN.get(nested_key, nested_key),
                                nested_val["entries"],
                                tables,
                            )
                        elif isinstance(nested_val, list):
                            _append_table_rows_en(
                                f"{sub_key}__{nested_key}",
                                _SOTA_SUBTABLE_EN.get(nested_key, nested_key),
                                nested_val,
                                tables,
                            )
        out.append(
            {
                "id": f"m{idx}",
                "key": m_key,
                "title": title,
                "chapter_ref": ch_ref,
                "protocol": {
                    "dataset": _strip_cjk(strip_md(str(proto.get("dataset_and_split") or ""))),
                    "metric": _strip_cjk(strip_md(str(proto.get("metric_definition") or ""))),
                    "baseline": _strip_cjk(strip_md(str(proto.get("baseline") or ""))),
                    "caveat": _strip_cjk(strip_md(str(proto.get("stats_caveat") or ""))),
                    "hardware": _strip_cjk(strip_md(str(proto.get("hardware_context") or ""))),
                },
                "tables": tables,
                "total_rows": sum(len(t["rows"]) for t in tables),
            }
        )
    return out


def parse_labs_bundle_en(manifest: dict[str, Any], *, root: Path = ROOT) -> dict[str, Any]:
    cutoff = edition_cutoff_date(manifest)
    raw_labs = site_data_bundle.extract_lab_records(manifest, root=root)
    labs_en: list[dict[str, Any]] = []
    for rec in raw_labs:
        labs_en.append(
            {
                "id": rec["id"],
                "badge": _strip_cjk(rec["badge"]),
                "file": rec["file"],
                "chapters": _strip_cjk(rec.get("chapters") or ""),
                "title_en": _strip_cjk(rec["title_en"]),
                "summary_en": _strip_cjk(rec["summary_en"]),
                "keywords_en": _strip_cjk(rec["keywords_en"]),
                "authored": bool(rec.get("authored", True)),
            }
        )
    payload: dict[str, Any] = {
        "schema": site_data_bundle.SCHEMA_VERSION,
        "lang": "en",
        "cutoff_date": cutoff,
        "count": len(labs_en),
        "labs": labs_en,
    }
    payload["bundle_sha256"] = site_data_bundle._canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


def parse_ecosystem_bundle_en(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
    labs_count: int = 14,
) -> dict[str, Any]:
    """Build strictly-English ecosystem_data.js from SOURCES.lock.json + reports/snapshots/2026-12.json + HB-06."""
    cutoff = edition_cutoff_date(manifest)
    strip_md = site_data_bundle._strip_md

    sources_path = root / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    sources_raw = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.is_file() else {}
    snap_path = root / "reports" / "snapshots" / "2026-12.json"
    snap_raw = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.is_file() else {}

    repos: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    for r in sources_raw.get("repositories", []):
        if not isinstance(r, dict):
            continue
        url = str(r.get("url") or "").strip()
        if not site_data_bundle._is_safe_url(url):
            url = ""
        cat_raw = str(r.get("category") or "Other").strip()
        cat_m = re.match(r"^(Cat\s*\d+)\s*:\s*([^(]+)", cat_raw)
        cat_code = cat_m.group(1).replace(" ", "") if cat_m else "Other"
        cat_label = _strip_cjk(strip_md(cat_m.group(2) if cat_m else cat_raw)) or "Other"
        tier = str(r.get("license_tier") or "unknown").strip()
        cat_counts[cat_label] = cat_counts.get(cat_label, 0) + 1
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        sha = str(r.get("commit_sha") or "").strip()
        repos.append(
            {
                "id": _strip_cjk(strip_md(str(r.get("id") or ""))),
                "cat_code": cat_code,
                "cat_label": cat_label,
                "name": _strip_cjk(strip_md(str(r.get("name") or ""))),
                "org": _strip_cjk(strip_md(str(r.get("org") or ""))),
                "url": url,
                "lang": _strip_cjk(strip_md(str(r.get("language") or ""))),
                "code_license": _strip_cjk(strip_md(str(r.get("code_license") or ""))),
                "weight_license": _strip_cjk(strip_md(str(r.get("weight_license") or ""))),
                "license_tier": tier,
                "notes": _strip_cjk(strip_md(str(r.get("data_or_dep_notes") or ""))),
                "capabilities": _strip_cjk(strip_md(str(r.get("capabilities") or ""))),
                "sha_short": sha[:10] if sha else "",
                "verified_date": str(r.get("verified_date") or ""),
            }
        )

    sota_matrices = _clean_sota_matrices_en(snap_raw.get("sota_matrices") or {})

    license_gotchas: list[dict[str, Any]] = []
    for item in snap_raw.get("four_layer_license_gotchas") or []:
        if not isinstance(item, dict):
            continue
        lid = _strip_cjk(strip_md(str(item.get("id") or "")))
        proj = _strip_cjk(strip_md(str(item.get("project") or "")))
        code_lic = _strip_cjk(strip_md(str(item.get("code") or "")))
        trap = _strip_cjk(strip_md(str(item.get("weight_or_dep_trap") or "")))
        light, layers = _classify_license_traffic_light_en(code_lic, trap)
        license_gotchas.append(
            {
                "id": lid,
                "project": proj,
                "code": code_lic,
                "trap": trap,
                "light": light,
                "layers": layers,
            }
        )

    api_lifecycle = _normalize_lifecycle_en(snap_raw.get("api_lifecycle_notices") or [], cutoff)

    cp = snap_raw.get("commercial_voice_pricing_2026_12") or {}
    be = cp.get("self_hosted_breakeven_monthly_minutes") or {}
    pricing_tracks = {
        "cutoff_date": cutoff,
        "defaults": {
            "turns_k": 10,
            "turn_sec": 30,
            "cache_hit_pct": 95,
            "video_enabled": False,
            "standby_ratio_pct": 15,
            "monthly_minutes": 300000,
        },
        "self_hosted": {
            "mlops_fte_usd_per_month": float(be.get("assumed_mlops_fte_usd_per_month", 15000)),
            "dual_gpu_ha_fixed_usd_per_month": 3600.0,
            "marginal_compute_transport_usd_per_min": float(
                be.get("assumed_self_host_compute_transport_usd_per_min", 0.006)
            ),
            "note": "Dual-GPU HA monthly fixed cost = MLOps FTE ($15,000) + Dual-GPU HA floor ($3,600) = $18,600/mo, plus $0.006/min elastic compute & WebRTC transport.",
        },
        "reference_tables": _strip_cjk_deep(
            {
                "streaming_stt": site_data_bundle._strip_md_deep(cp.get("streaming_stt_usd_per_min") or []),
                "streaming_tts": site_data_bundle._strip_md_deep(cp.get("streaming_tts_rates") or []),
                "architecture_comparison": site_data_bundle._strip_md_deep(
                    cp.get("architecture_cost_comparison_usd_per_min") or []
                ),
            }
        ),
    }

    regulations: list[dict[str, Any]] = []
    for r in site_data_bundle.parse_hb06_regulations(root=root):
        regulations.append(
            {
                "id": _strip_cjk(str(r.get("id") or "")),
                "status": _strip_cjk(str(r.get("status") or "")),
                "jurisdiction_en": _strip_cjk(str(r.get("jurisdiction_en") or "")),
                "statute_en": _strip_cjk(str(r.get("statute_en") or "")),
                "effective_en": _strip_cjk(str(r.get("effective_en") or "")),
                "scope_en": _strip_cjk(str(r.get("scope_en") or "")),
                "action_en": _strip_cjk(str(r.get("action_en") or "")),
                "chapter_ref": _strip_cjk(str(r.get("chapter_ref") or "")),
            }
        )

    extended_catalog: list[dict[str, Any]] = []
    for item in site_data_bundle.parse_hb06_extended_catalog(root=root):
        extended_catalog.append(
            {
                "id": _strip_cjk(str(item.get("id") or "")),
                "name": _strip_cjk(str(item.get("name") or "")),
                "chapter": _strip_cjk(str(item.get("chapter") or "")),
                "category_en": _strip_cjk(str(item.get("category_en") or "")),
                "source_en": _strip_cjk(str(item.get("source_en") or "")),
                "license_en": _strip_cjk(str(item.get("license_en") or "")),
                "summary_en": _strip_cjk(str(item.get("summary_en") or "")),
            }
        )

    datasets_benchmarks_raw = site_data_bundle.parse_datasets_benchmarks_ssot(root=root, lang="en")
    cleaned_ds_items: list[dict[str, Any]] = []
    for ds_item in datasets_benchmarks_raw.get("items") or []:
        if not isinstance(ds_item, dict):
            continue
        en_item = {
            k: _strip_cjk_deep(v)
            for k, v in ds_item.items()
            if not str(k).endswith("_zh")
        }
        cleaned_ds_items.append(en_item)
    datasets_benchmarks = _strip_cjk_deep(
        {
            **datasets_benchmarks_raw,
            "items": cleaned_ds_items,
        }
    )

    chapter_links = _strip_cjk_deep(site_data_bundle.build_chapter_links(manifest, lang="en"))
    topic_html = chapter_links.get("by_topic") or {}
    _ruler_topic_anchor_en: dict[str, tuple[str, str]] = {
        "wer": ("evaluation", ""),
        "v2v": ("duplex", ""),
        "utmos": ("evaluation", ""),
        "sim": ("evaluation", ""),
        "rtf": ("serving", ""),
        "erle": ("agent", ""),
        "sync": ("embodied", ""),
    }
    metric_rulers_bound_en: list[dict[str, Any]] = []
    for ruler in _METRIC_RULERS_EN:
        rc = dict(ruler)
        rid = str(rc.get("id") or "")
        fallback_url = str(rc.get("chapter_url") or "00_overview.html")
        if rid in _ruler_topic_anchor_en:
            tkey, default_frag = _ruler_topic_anchor_en[rid]
            target_html = topic_html.get(tkey)
            if target_html:
                rc["chapter_url"] = f"{resolve_chapter_html(manifest, target_html, fallback=target_html)}{default_frag}"
            else:
                rc["chapter_url"] = resolve_chapter_html(manifest, fallback_url, fallback=fallback_url)
        else:
            rc["chapter_url"] = resolve_chapter_html(manifest, fallback_url, fallback=fallback_url)
        metric_rulers_bound_en.append(rc)

    payload: dict[str, Any] = {
        "schema": site_data_bundle.SCHEMA_VERSION,
        "lang": "en",
        "cutoff_date": cutoff,
        "snapshot_date": str(snap_raw.get("snapshot_date") or cutoff),
        "counts": {
            "repos": len(repos),
            "sota_matrices": len(sota_matrices),
            "sota_rows": sum(m["total_rows"] for m in sota_matrices),
            "license_gotchas": len(license_gotchas),
            "regulations": len(regulations),
            "extended_catalog": len(extended_catalog),
            "datasets_benchmarks": len(datasets_benchmarks["items"]),
            "datasets_benchmarks_active": int((datasets_benchmarks.get("counts") or {}).get("active_total", 0)),
            "api_lifecycle": len(api_lifecycle),
            "notice_count": len(api_lifecycle),
            "metric_rulers": len(metric_rulers_bound_en),
            "interactive_labs": labs_count,
        },
        "repo_categories": sorted(
            [{"label": k, "count": v} for k, v in cat_counts.items()],
            key=lambda x: -x["count"],
        ),
        "license_tiers": tier_counts,
        "repos": repos,
        "sota_matrices": sota_matrices,
        "license_gotchas": license_gotchas,
        "regulations": regulations,
        "extended_catalog": extended_catalog,
        "datasets_benchmarks": datasets_benchmarks,
        "chapter_links": chapter_links,
        "api_lifecycle": api_lifecycle,
        "pricing_tracks": pricing_tracks,
        "metric_rulers": metric_rulers_bound_en,
    }
    payload["bundle_sha256"] = site_data_bundle._canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


def parse_architectures_bundle_en(*, root: Path = ROOT) -> dict[str, Any]:
    """Compile strictly-English architectures_data.js payload from schema/architectures_ssot.json."""
    payload = site_data_bundle.parse_architectures_bundle_data(root=root, lang="en")
    ssot_path = root / "schema" / "architectures_ssot.json"
    if ssot_path.is_file():
        try:
            raw_ssot = json.loads(ssot_path.read_text(encoding="utf-8"))
        except Exception:
            raw_ssot = {}
        en_cat_labels: dict[str, str] = {}
        for rc in raw_ssot.get("categories") or []:
            if not isinstance(rc, dict):
                continue
            cid = str(rc.get("id") or "").strip()
            lbl = _strip_cjk(
                site_data_bundle._strip_md(
                    str(rc.get("label_en") or rc.get("en") or rc.get("title_en") or rc.get("name_en") or "")
                )
            )
            if cid and lbl:
                en_cat_labels[cid] = lbl
        changed = False
        for cat in payload.get("categories") or []:
            if not isinstance(cat, dict):
                continue
            cid = str(cat.get("id") or "").strip()
            cur_lbl = _strip_cjk(str(cat.get("label") or ""))
            if (not cur_lbl or cur_lbl == cid) and cid in en_cat_labels:
                cat["label"] = en_cat_labels[cid]
                changed = True
            elif cur_lbl != cat.get("label"):
                cat["label"] = cur_lbl or cid
                changed = True
        if changed:
            payload["bundle_sha256"] = site_data_bundle._canonical_sha256(
                {k: v for k, v in payload.items() if k != "bundle_sha256"}
            )
    payload["lang"] = "en"
    return payload


def build_data_bundles_en(
    out_dir: Path,
    *,
    manifest: dict[str, Any],
    root: Path = ROOT,
) -> dict[str, dict[str, Any]]:
    """Write strictly-English glossary_data.js, ecosystem_data.js, labs_data.js, and architectures_data.js."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labs = parse_labs_bundle_en(manifest, root=root)
    glossary = parse_glossary_bundle_en(manifest, root=root)
    ecosystem = parse_ecosystem_bundle_en(manifest, root=root, labs_count=int(labs["count"]))
    architectures = parse_architectures_bundle_en(root=root)

    files = (
        ("glossary_data.js", "OMNI_GLOSSARY_DATA", glossary, "English glossary & Appendix A symbols data"),
        ("ecosystem_data.js", "OMNI_ECOSYSTEM_DATA", ecosystem, "English ecosystem workbench data"),
        ("labs_data.js", "OMNI_LABS_DATA", labs, "English interactive labs & micro-simulators catalog"),
        (
            "architectures_data.js",
            "OMNI_ARCHITECTURES_DATA",
            architectures,
            "English interactive architecture gallery & comparison bundle",
        ),
    )
    for fname, var_name, payload, comment in files:
        js_text = site_data_bundle.serialize_window_bundle(var_name, payload, comment=comment)
        if _CJK_RE.search(js_text):
            raise ValueError(f"Stray CJK character detected in English data bundle {fname}")
        (out_dir / fname).write_text(js_text, encoding="utf-8")
    return {
        "glossary": glossary,
        "ecosystem": ecosystem,
        "labs": labs,
        "architectures": architectures,
    }


# ---------------------------------------------------------------------------
# English Interactive Workbench Apps (strictly 0 CJK, pure DOM API)
# ---------------------------------------------------------------------------

GLOSSARY_APP_EN_JS = r"""/* Interactive English Glossary & Symbol Collision App (pure DOM API, zero innerHTML, zero CJK) */
(function () {
  "use strict";
  var data = window.OMNI_GLOSSARY_DATA;
  if (!data) return;

  var rootEl = document.getElementById("glossary-app");
  if (!rootEl) return;

  var searchInput = document.getElementById("gl-search");
  var catRow = document.getElementById("gl-cats");
  var letterRow = document.getElementById("gl-letters");
  var statusEl = document.getElementById("gl-status");
  var gridEl = document.getElementById("gl-grid");
  var rulesEl = document.getElementById("gl-rules-body");

  var state = {
    cat: "all",
    letter: "ALL",
    q: "",
    targetId: ""
  };

  var mathTimer = null;
  var mathChain = Promise.resolve();
  var mathPendingTargets = [];
  var mathStartupBound = false;
  var mathGridEpoch = 0;

  function addMathTargets(targets) {
    for (var i = 0; i < targets.length; i++) {
      var el = targets[i];
      if (el && mathPendingTargets.indexOf(el) === -1) {
        mathPendingTargets.push(el);
      }
    }
  }

  function safeTypesetClear(nodes) {
    var mjx = window.MathJax;
    if (!mjx || typeof mjx.typesetClear !== "function" || !nodes || !nodes.length) return;
    try {
      mjx.typesetClear(nodes);
    } catch (_e) {}
  }

  function flushMathTypeset() {
    var mjx = window.MathJax;
    if (!mjx) return;
    if (typeof mjx.typesetPromise !== "function") {
      if (mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
        if (!mathStartupBound) {
          mathStartupBound = true;
          mjx.startup.promise.then(function () {
            mathStartupBound = false;
            flushMathTypeset();
          }, function () {
            mathStartupBound = false;
          });
        }
      } else if (!mathStartupBound) {
        mathStartupBound = true;
        var tries = 0;
        var poll = setInterval(function () {
          tries += 1;
          var cur = window.MathJax;
          if (cur && typeof cur.typesetPromise === "function") {
            clearInterval(poll);
            mathStartupBound = false;
            flushMathTypeset();
          } else if (cur && cur.startup && cur.startup.promise && typeof cur.startup.promise.then === "function") {
            clearInterval(poll);
            cur.startup.promise.then(function () {
              mathStartupBound = false;
              flushMathTypeset();
            }, function () {
              mathStartupBound = false;
            });
          } else if (tries >= 50) {
            clearInterval(poll);
            mathStartupBound = false;
          }
        }, 80);
      }
      return;
    }

    var batch = mathPendingTargets.slice();
    mathPendingTargets = [];
    if (!batch.length) return;

    var capturedEpoch = mathGridEpoch;
    var startReady = (mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function")
      ? mjx.startup.promise
      : Promise.resolve();

    mathChain = mathChain
      .then(function () { return startReady; })
      .then(function () {
        var cur = window.MathJax;
        if (!cur || typeof cur.typesetPromise !== "function") return;
        var live = [];
        for (var j = 0; j < batch.length; j++) {
          var node = batch[j];
          if (!node || node.isConnected === false) continue;
          if (node === gridEl && capturedEpoch !== mathGridEpoch) continue;
          live.push(node);
        }
        if (!live.length) return;
        safeTypesetClear(live);
        return cur.typesetPromise(live);
      })
      .catch(function () {});
  }

  function scheduleMathTypeset(targets, debounceMs) {
    if (!targets || !targets.length) return;
    addMathTargets(targets);
    if (mathTimer) {
      clearTimeout(mathTimer);
      mathTimer = null;
    }
    var delay = typeof debounceMs === "number" ? debounceMs : 0;
    if (delay > 0) {
      mathTimer = setTimeout(function () {
        mathTimer = null;
        flushMathTypeset();
      }, delay);
    } else {
      flushMathTypeset();
    }
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function norm(s) {
    return String(s || "").toLowerCase().trim();
  }

  function buildAllItems() {
    var items = [];
    var terms = Array.isArray(data.terms) ? data.terms : [];
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      items.push({
        kind: "term",
        id: t.id,
        badge: "#" + t.num,
        subBadge: t.abbr || "",
        title: t.en || t.term || "",
        sub: t.abbr ? ("Abbreviation: " + t.abbr) : "",
        def: t.def_en || t.plain || "",
        ref: t.ref,
        url: t.url,
        cat: t.cat,
        initial: t.initial || "#",
        searchBlob: norm(t.num + " " + t.en + " " + t.abbr + " " + t.def_en + " " + (t.plain || "") + " " + t.ref)
      });
    }
    var cols = Array.isArray(data.collisions) ? data.collisions : [];
    for (var c = 0; c < cols.length; c++) {
      var col = cols[c];
      items.push({
        kind: "collision",
        id: col.id,
        badge: "Collision Alert",
        subBadge: col.symbol,
        title: "High-Collision Symbol: " + (col.symbol_tex || col.symbol),
        sub: "Literature Conflict: " + col.conflict,
        def: "Unified Book Disambiguation: " + col.canonical,
        ref: col.chapters,
        url: col.url,
        cat: "symbols",
        initial: col.initial || "#",
        searchBlob: norm(col.symbol + " " + col.conflict + " " + col.canonical + " " + (col.plain || "") + " " + col.chapters + " collision symbol")
      });
    }
    var syms = Array.isArray(data.symbols) ? data.symbols : [];
    for (var s = 0; s < syms.length; s++) {
      var sym = syms[s];
      var defText = "Units & Anchor: " + (sym.anchor || "See Appendix A");
      if (sym.intuition) defText += " — " + sym.intuition;
      items.push({
        kind: "symbol",
        id: sym.id,
        badge: "Core Symbol",
        subBadge: sym.symbol,
        title: (sym.symbol_tex || sym.symbol) + " — " + sym.meaning,
        sub: sym.domain || "",
        def: defText,
        ref: sym.ref,
        url: sym.url,
        cat: "symbols",
        initial: sym.initial || "#",
        searchBlob: norm(sym.symbol + " " + sym.meaning + " " + sym.anchor + " " + (sym.intuition || "") + " " + (sym.plain || "") + " " + sym.ref + " " + sym.domain)
      });
    }
    return items;
  }

  var ALL_ITEMS = buildAllItems();

  function renderRules() {
    if (!rulesEl) return;
    safeTypesetClear([rulesEl]);
    clear(rulesEl);
    var rules = Array.isArray(data.rules_n1_n9) ? data.rules_n1_n9 : [];
    for (var i = 0; i < rules.length; i++) {
      var r = rules[i];
      var tr = document.createElement("tr");
      var cells = [r.id, r.dimension, r.convention, r.anti_collision];
      for (var j = 0; j < cells.length; j++) {
        var td = document.createElement("td");
        td.textContent = cells[j] || "";
        tr.appendChild(td);
      }
      rulesEl.appendChild(tr);
    }
    scheduleMathTypeset([rulesEl], 16);
  }

  function renderCategoryButtons() {
    clear(catRow);
    var cats = Array.isArray(data.categories) ? data.categories : [];
    var q = norm(state.q);
    for (var i = 0; i < cats.length; i++) {
      (function (catInfo) {
        var cnt = 0;
        for (var k = 0; k < ALL_ITEMS.length; k++) {
          var it = ALL_ITEMS[k];
          if (q && it.searchBlob.indexOf(q) === -1) continue;
          if (catInfo.id === "all" || it.cat === catInfo.id) cnt += 1;
        }
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (state.cat === catInfo.id ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", state.cat === catInfo.id ? "true" : "false");
        btn.textContent = catInfo.label_en + " (" + cnt + ")";
        btn.addEventListener("click", function () {
          state.cat = catInfo.id;
          render();
        });
        catRow.appendChild(btn);
      })(cats[i]);
    }
  }

  function renderLetters() {
    clear(letterRow);
    var letters = ["ALL"];
    for (var code = 65; code <= 90; code++) letters.push(String.fromCharCode(code));
    letters.push("Greek", "#");
    for (var i = 0; i < letters.length; i++) {
      (function (L) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-letter" + (state.letter === L ? " is-active" : "");
        btn.textContent = L === "ALL" ? "All" : L;
        btn.addEventListener("click", function () {
          state.letter = L;
          render();
        });
        letterRow.appendChild(btn);
      })(letters[i]);
    }
  }

  function renderCards() {
    mathGridEpoch += 1;
    safeTypesetClear([gridEl]);
    clear(gridEl);
    var q = norm(state.q);
    var matched = [];
    for (var i = 0; i < ALL_ITEMS.length; i++) {
      var it = ALL_ITEMS[i];
      if (state.cat !== "all" && it.cat !== state.cat) continue;
      if (state.letter !== "ALL" && it.initial !== state.letter) continue;
      if (q && it.searchBlob.indexOf(q) === -1) continue;
      matched.push(it);
    }

    statusEl.textContent =
      "Showing " + matched.length + " / " + ALL_ITEMS.length + " entries (" +
      (data.counts ? data.counts.terms : 0) + " terms + " +
      (data.counts ? data.counts.symbols : 0) + " core symbols + " +
      (data.counts ? data.counts.collisions : 0) + " collision alerts)";

    if (!matched.length) {
      var empty = document.createElement("p");
      empty.textContent = "No matching entries found. Clear filters or try an acronym (e.g., RVQ, OT-CFM, GRPO, FOA).";
      gridEl.appendChild(empty);
      return;
    }

    for (var j = 0; j < matched.length; j++) {
      var item = matched[j];
      var card = document.createElement("article");
      card.id = item.id;
      card.className = "gl-card" + (item.kind === "collision" ? " is-collision" : "") + (state.targetId === item.id ? " is-target" : "");

      var head = document.createElement("div");
      head.className = "gl-card-head";
      var badges = document.createElement("div");
      badges.className = "gl-badges";
      var b1 = document.createElement("span");
      b1.className = "gl-badge" + (item.kind === "collision" ? " gl-badge--warn" : (item.kind === "symbol" ? " gl-badge--ok" : ""));
      b1.textContent = item.badge;
      badges.appendChild(b1);
      if (item.subBadge) {
        var b2 = document.createElement("span");
        b2.className = "gl-badge";
        b2.textContent = item.subBadge;
        badges.appendChild(b2);
      }
      head.appendChild(badges);

      var letterTag = document.createElement("span");
      letterTag.className = "gl-en";
      letterTag.textContent = item.initial;
      head.appendChild(letterTag);
      card.appendChild(head);

      var titleEl = document.createElement("div");
      titleEl.className = "gl-title";
      titleEl.textContent = item.title;
      card.appendChild(titleEl);

      if (item.sub) {
        var subEl = document.createElement("div");
        subEl.className = "gl-en";
        subEl.textContent = item.sub;
        card.appendChild(subEl);
      }

      var defEl = document.createElement("p");
      defEl.className = "gl-def";
      defEl.textContent = item.def;
      card.appendChild(defEl);

      var foot = document.createElement("div");
      foot.className = "gl-foot";
      var refSpan = document.createElement("span");
      refSpan.textContent = "Home: " + (item.ref || "Monograph");
      foot.appendChild(refSpan);
      if (item.url) {
        var link = document.createElement("a");
        link.href = item.url;
        link.textContent = "Go to chapter →";
        foot.appendChild(link);
      }
      card.appendChild(foot);
      gridEl.appendChild(card);
    }
  }

  function render(typesetDebounceMs) {
    renderCategoryButtons();
    renderLetters();
    renderCards();
    scheduleMathTypeset([gridEl], typeof typesetDebounceMs === "number" ? typesetDebounceMs : 16);
  }

  function applyHash() {
    var h = (window.location.hash || "").replace(/^#/, "");
    if (!h) return;
    state.cat = "all";
    state.letter = "ALL";
    state.q = "";
    if (searchInput) searchInput.value = "";
    state.targetId = h;
    render(16);
    var target = document.getElementById(h);
    if (target && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", function () {
      state.q = searchInput.value || "";
      state.targetId = "";
      render(90);
    });
  }
  var rulesDetails = rulesEl ? rulesEl.closest("details") : null;
  if (rulesDetails) {
    rulesDetails.addEventListener("toggle", function () {
      if (rulesDetails.open && rulesEl && !rulesEl.querySelector("mjx-container")) {
        scheduleMathTypeset([rulesEl], 0);
      }
    });
  }
  window.addEventListener("hashchange", applyHash);
  renderRules();
  render(16);
  applyHash();
})();
"""

ECOSYSTEM_APP_EN_JS = r"""/* Interactive 5-Tab English Ecosystem Workbench & 3-Track Live Cost Calculator (pure DOM API, zero CJK) */
(function () {
  "use strict";
  var data = window.OMNI_ECOSYSTEM_DATA;
  if (!data) return;

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }
  function norm(s) {
    return String(s || "").toLowerCase().trim();
  }
  function fmtUsd(v) {
    return "$" + Number(v || 0).toFixed(4);
  }
  function fmtMoney(v) {
    return "$" + Math.round(Number(v || 0)).toLocaleString("en-US");
  }

  /* ---- Tab Controller ---- */
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll("[data-eco-tab]"));
  var tabPanels = Array.prototype.slice.call(document.querySelectorAll("[data-eco-panel]"));

  function activateTab(tabId, updateHash) {
    var matched = false;
    for (var i = 0; i < tabButtons.length; i++) {
      var id = tabButtons[i].getAttribute("data-eco-tab");
      var active = id === tabId;
      if (active) matched = true;
      tabButtons[i].classList.toggle("is-active", active);
      tabButtons[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    if (!matched && tabButtons.length) {
      tabId = tabButtons[0].getAttribute("data-eco-tab");
      tabButtons[0].classList.add("is-active");
      tabButtons[0].setAttribute("aria-selected", "true");
    }
    for (var p = 0; p < tabPanels.length; p++) {
      var pid = tabPanels[p].getAttribute("data-eco-panel");
      tabPanels[p].hidden = pid !== tabId;
    }
    if (updateHash && window.history && window.history.replaceState) {
      window.history.replaceState(null, "", "#" + tabId);
    }
  }

  for (var tb = 0; tb < tabButtons.length; tb++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-eco-tab"), true);
      });
    })(tabButtons[tb]);
  }

  /* ---- Tab 1: Open-Source Repo Library ---- */
  var repoQ = document.getElementById("repo-q");
  var repoCat = document.getElementById("repo-cat");
  var repoTier = document.getElementById("repo-tier");
  var repoStatus = document.getElementById("repo-status");
  var repoBody = document.getElementById("repo-body");

  var TIER_META = {
    permissive: { label: "Permissive Commercial", cls: "eco-pill--green" },
    weak_copyleft: { label: "Weak Copyleft", cls: "eco-pill--yellow" },
    community_threshold: { label: "Revenue / Community Gate", cls: "eco-pill--yellow" },
    strong_copyleft: { label: "Strong Copyleft GPL/AGPL", cls: "eco-pill--red" },
    non_commercial_research: { label: "Non-Commercial Research", cls: "eco-pill--red" }
  };

  function initRepoFilters() {
    if (!repoCat) return;
    var cats = Array.isArray(data.repo_categories) ? data.repo_categories : [];
    for (var i = 0; i < cats.length; i++) {
      var opt = document.createElement("option");
      opt.value = cats[i].label;
      opt.textContent = cats[i].label + " (" + cats[i].count + ")";
      repoCat.appendChild(opt);
    }
  }

  function renderRepos() {
    if (!repoBody) return;
    clear(repoBody);
    var repos = Array.isArray(data.repos) ? data.repos : [];
    var q = norm(repoQ ? repoQ.value : "");
    var cat = repoCat ? repoCat.value : "ALL";
    var tier = repoTier ? repoTier.value : "ALL";
    var hits = [];
    for (var i = 0; i < repos.length; i++) {
      var r = repos[i];
      if (cat !== "ALL" && r.cat_label !== cat) continue;
      if (tier !== "ALL" && r.license_tier !== tier) continue;
      if (q) {
        var blob = norm(r.id + " " + r.name + " " + r.org + " " + r.cat_label + " " + r.code_license + " " + r.weight_license + " " + r.capabilities + " " + r.notes);
        if (blob.indexOf(q) === -1) continue;
      }
      hits.push(r);
    }
    if (repoStatus) {
      repoStatus.textContent = "Matched " + hits.length + " / " + repos.length + " pinned upstream repositories (cutoff " + data.cutoff_date + ")";
    }
    for (var k = 0; k < hits.length; k++) {
      var item = hits[k];
      var tr = document.createElement("tr");

      var tdId = document.createElement("td");
      var codeId = document.createElement("code");
      codeId.textContent = item.id;
      tdId.appendChild(codeId);
      tr.appendChild(tdId);

      var tdName = document.createElement("td");
      if (item.url && /^https?:\/\//i.test(item.url)) {
        var a = document.createElement("a");
        a.href = item.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = item.name;
        tdName.appendChild(a);
      } else {
        tdName.textContent = item.name;
      }
      if (item.org) {
        var orgDiv = document.createElement("div");
        orgDiv.className = "gl-en";
        orgDiv.textContent = item.org + " · " + item.cat_code;
        tdName.appendChild(orgDiv);
      }
      tr.appendChild(tdName);

      var tdLic = document.createElement("td");
      var tm = TIER_META[item.license_tier] || { label: item.license_tier, cls: "eco-pill--blue" };
      var pill = document.createElement("span");
      pill.className = "eco-pill " + tm.cls;
      pill.textContent = tm.label;
      tdLic.appendChild(pill);
      var licText = document.createElement("div");
      licText.className = "gl-en";
      licText.textContent = "Code: " + item.code_license + " | Weights: " + item.weight_license;
      tdLic.appendChild(licText);
      tr.appendChild(tdLic);

      var tdCap = document.createElement("td");
      tdCap.textContent = item.capabilities + (item.notes ? " (Note: " + item.notes + ")" : "");
      tr.appendChild(tdCap);

      var tdSha = document.createElement("td");
      var shaCode = document.createElement("code");
      shaCode.textContent = item.sha_short || "—";
      tdSha.appendChild(shaCode);
      tr.appendChild(tdSha);

      repoBody.appendChild(tr);
    }
  }

  /* ---- Tab 2: 7 SOTA Matrices ---- */
  var sotaChips = document.getElementById("sota-chips");
  var sotaProto = document.getElementById("sota-proto");
  var sotaSubChips = document.getElementById("sota-subchips");
  var sotaFilter = document.getElementById("sota-filter");
  var sotaHead = document.getElementById("sota-thead");
  var sotaBody = document.getElementById("sota-tbody");
  var sotaState = { mIdx: 0, tIdx: 0 };

  function renderSota() {
    var mats = Array.isArray(data.sota_matrices) ? data.sota_matrices : [];
    if (!mats.length || !sotaChips) return;
    if (sotaState.mIdx >= mats.length) sotaState.mIdx = 0;
    var mat = mats[sotaState.mIdx];

    clear(sotaChips);
    for (var i = 0; i < mats.length; i++) {
      (function (idx, m) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (idx === sotaState.mIdx ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", idx === sotaState.mIdx ? "true" : "false");
        btn.textContent = (idx + 1) + ". " + m.title + " (" + m.total_rows + ")";
        btn.addEventListener("click", function () {
          sotaState.mIdx = idx;
          sotaState.tIdx = 0;
          renderSota();
        });
        sotaChips.appendChild(btn);
      })(i, mats[i]);
    }

    if (sotaProto) {
      clear(sotaProto);
      var p1 = document.createElement("p");
      p1.textContent = "Home Chapter: " + mat.chapter_ref + " | Dataset & Split: " + (mat.protocol.dataset || "See source table");
      var p2 = document.createElement("p");
      p2.textContent = "Metrics: " + (mat.protocol.metric || "—") + " | Baseline: " + (mat.protocol.baseline || "—");
      var p3 = document.createElement("p");
      p3.textContent = "Same-Harness Guard: " + (mat.protocol.caveat || "Compare only under identical test splits and decoding conditions.");
      sotaProto.appendChild(p1);
      sotaProto.appendChild(p2);
      sotaProto.appendChild(p3);
    }

    var tables = Array.isArray(mat.tables) ? mat.tables : [];
    if (sotaState.tIdx >= tables.length) sotaState.tIdx = 0;
    if (sotaSubChips) {
      clear(sotaSubChips);
      for (var t = 0; t < tables.length; t++) {
        (function (tidx, tbl) {
          var b = document.createElement("button");
          b.type = "button";
          b.className = "wb-chip" + (tidx === sotaState.tIdx ? " is-active" : "");
          b.setAttribute("role", "tab");
          b.setAttribute("aria-selected", tidx === sotaState.tIdx ? "true" : "false");
          b.textContent = tbl.label + " (" + tbl.rows.length + ")";
          b.addEventListener("click", function () {
            sotaState.tIdx = tidx;
            renderSota();
          });
          sotaSubChips.appendChild(b);
        })(t, tables[t]);
      }
    }

    clear(sotaHead);
    clear(sotaBody);
    if (!tables.length) return;
    var tbl = tables[sotaState.tIdx];
    var cols = tbl.columns || [];
    var trH = document.createElement("tr");
    for (var c = 0; c < cols.length; c++) {
      var th = document.createElement("th");
      th.scope = "col";
      th.textContent = cols[c];
      trH.appendChild(th);
    }
    sotaHead.appendChild(trH);

    var q = norm(sotaFilter ? sotaFilter.value : "");
    for (var r = 0; r < tbl.rows.length; r++) {
      var row = tbl.rows[r];
      if (q) {
        var rowBlob = "";
        for (var ci = 0; ci < cols.length; ci++) rowBlob += " " + String(row[cols[ci]] || "");
        if (norm(rowBlob).indexOf(q) === -1) continue;
      }
      var tr = document.createElement("tr");
      for (var cj = 0; cj < cols.length; cj++) {
        var td = document.createElement("td");
        var val = row[cols[cj]];
        td.textContent = val === null || val === undefined ? "—" : String(val);
        tr.appendChild(td);
      }
      sotaBody.appendChild(tr);
    }
  }

  /* ---- Tab 3: Four-Layer License Traffic Light ---- */
  var licLight = "ALL";
  var licLayer = "ALL";
  var licQ = document.getElementById("lic-q");
  var licLightRow = document.getElementById("lic-lights");
  var licLayerRow = document.getElementById("lic-layers");
  var licBody = document.getElementById("lic-body");
  var licStatus = document.getElementById("lic-status");

  var LIGHT_LABEL = {
    ALL: "All Traffic Lights",
    red: "Red · Non-Commercial / Strong Copyleft",
    yellow: "Yellow · Threshold / Clause Guard",
    green: "Green · Commercial-Friendly"
  };

  function renderLicenses() {
    if (!licBody) return;
    var items = Array.isArray(data.license_gotchas) ? data.license_gotchas : [];
    if (licLightRow && !licLightRow.children.length) {
      ["ALL", "red", "yellow", "green"].forEach(function (lk) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (licLight === lk ? " is-active" : "");
        btn.textContent = LIGHT_LABEL[lk];
        btn.addEventListener("click", function () {
          licLight = lk;
          Array.prototype.forEach.call(licLightRow.children, function (b, idx) {
            b.classList.toggle("is-active", ["ALL", "red", "yellow", "green"][idx] === licLight);
          });
          renderLicenses();
        });
        licLightRow.appendChild(btn);
      });
    }
    if (licLayerRow && !licLayerRow.children.length) {
      ["ALL", "Code", "Weights", "Data", "Dependencies"].forEach(function (ly) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (licLayer === ly ? " is-active" : "");
        btn.textContent = ly === "ALL" ? "All 4 Layers" : ly;
        btn.addEventListener("click", function () {
          licLayer = ly;
          Array.prototype.forEach.call(licLayerRow.children, function (b, idx) {
            b.classList.toggle("is-active", ["ALL", "Code", "Weights", "Data", "Dependencies"][idx] === licLayer);
          });
          renderLicenses();
        });
        licLayerRow.appendChild(btn);
      });
    }

    clear(licBody);
    var q = norm(licQ ? licQ.value : "");
    var shown = 0;
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (licLight !== "ALL" && it.light !== licLight) continue;
      if (licLayer !== "ALL" && (!Array.isArray(it.layers) || it.layers.indexOf(licLayer) === -1)) continue;
      if (q && norm(it.id + " " + it.project + " " + it.code + " " + it.trap).indexOf(q) === -1) continue;
      shown += 1;

      var tr = document.createElement("tr");
      var td0 = document.createElement("td");
      var c0 = document.createElement("code");
      c0.textContent = it.id;
      td0.appendChild(c0);
      tr.appendChild(td0);

      var td1 = document.createElement("td");
      var pill = document.createElement("span");
      pill.className = "eco-pill eco-pill--" + (it.light === "red" ? "red" : (it.light === "yellow" ? "yellow" : "green"));
      pill.textContent = it.light === "red" ? "Red" : (it.light === "yellow" ? "Yellow" : "Green");
      td1.appendChild(pill);
      tr.appendChild(td1);

      var td2 = document.createElement("td");
      td2.textContent = it.project;
      var lyDiv = document.createElement("div");
      lyDiv.className = "gl-en";
      lyDiv.textContent = "Layers: " + (it.layers || []).join(" / ") + " · Code: " + it.code;
      td2.appendChild(lyDiv);
      tr.appendChild(td2);

      var td3 = document.createElement("td");
      td3.textContent = it.trap;
      tr.appendChild(td3);

      licBody.appendChild(tr);
    }
    if (licStatus) licStatus.textContent = "Showing " + shown + " / " + items.length + " four-layer license audit rules";
  }

  /* ---- Tab 4: API Sunset Countdown & Three-Track Live Cost Calculator ---- */
  var lifeBody = document.getElementById("life-body");
  var calcBars = document.getElementById("calc-bars");
  var calcBeBody = document.getElementById("calc-be-body");

  var inTurns = document.getElementById("calc-turns");
  var inTurnSec = document.getElementById("calc-turnsec");
  var inCache = document.getElementById("calc-cache");
  var inVideo = document.getElementById("calc-video");
  var inStandby = document.getElementById("calc-standby");
  var inMonthly = document.getElementById("calc-monthly");
  var inHa = document.getElementById("calc-ha");

  function renderLifecycle() {
    if (!lifeBody) return;
    clear(lifeBody);
    var items = Array.isArray(data.api_lifecycle) ? data.api_lifecycle : [];
    var badgeText = {
      shutdown: { txt: "Shut Down", cls: "eco-pill--red" },
      critical: { txt: "Urgent Countdown", cls: "eco-pill--red" },
      warn: { txt: "Deprecation Notice", cls: "eco-pill--yellow" },
      caution: { txt: "Boundary Note", cls: "eco-pill--yellow" },
      active: { txt: "Active GA", cls: "eco-pill--green" }
    };
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var tr = document.createElement("tr");

      var tdSt = document.createElement("td");
      var bm = badgeText[it.urgency] || badgeText.active;
      var sp = document.createElement("span");
      sp.className = "eco-pill " + bm.cls;
      if (typeof it.days_left === "number") {
        sp.textContent = bm.txt + " · " + it.days_left + "d left";
      } else {
        sp.textContent = bm.txt;
      }
      tdSt.appendChild(sp);
      tr.appendChild(tdSt);

      var tdApi = document.createElement("td");
      var strong = document.createElement("strong");
      strong.textContent = it.provider + " · " + (it.apis || []).join(" / ");
      tdApi.appendChild(strong);
      tr.appendChild(tdApi);

      var tdDate = document.createElement("td");
      tdDate.textContent = it.target_date || "—";
      tr.appendChild(tdDate);

      var tdNote = document.createElement("td");
      tdNote.textContent = (it.note || "") + (it.replacement ? " [Recommended: " + it.replacement + "]" : "");
      tr.appendChild(tdNote);

      lifeBody.appendChild(tr);
    }
  }

  function updateCalculator() {
    if (!calcBars || !data.pricing_tracks) return;
    var K = Number(inTurns ? inTurns.value : 10);
    var turnSec = Number(inTurnSec ? inTurnSec.value : 30);
    var cachePct = Number(inCache ? inCache.value : 95);
    var videoOn = Boolean(inVideo && inVideo.checked);
    var standbyPct = Number(inStandby ? inStandby.value : 15);
    var monthlyMins = Number(inMonthly ? inMonthly.value : 300000);
    var dualHa = Boolean(!inHa || inHa.checked);

    var lblMap = {
      "val-turns": K + " turns",
      "val-turnsec": turnSec + " s/turn (total " + ((K * turnSec) / 60).toFixed(1) + " min)",
      "val-cache": cachePct + "%",
      "val-standby": standbyPct + "%",
      "val-monthly": Math.round(monthlyMins / 1000).toLocaleString("en-US") + "k min/mo"
    };
    Object.keys(lblMap).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.textContent = lblMap[id];
    });

    var callMins = Math.max(0.5, (K * turnSec) / 60.0);
    var activeFrac = Math.max(0.2, 1.0 - standbyPct / 100.0);
    var standbyFrac = 1.0 - activeFrac;

    var tokPerSec = 32.0;
    var userTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysPromptTok = 1000.0;
    var uncachedFactor = 1.0 - (cachePct / 100.0) * 0.90;
    var replayInTok = 0.0;
    for (var t = 1; t <= K; t++) {
      var historyTok = sysPromptTok + (t - 1) * (userTokPerTurn + sysTokPerTurn);
      replayInTok += historyTok * uncachedFactor + userTokPerTurn;
    }
    var totalOutTok = K * sysTokPerTurn;
    var geminiLive1PerMin =
      ((replayInTok / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins +
      (videoOn ? 0.015 : 0.0);

    var rawReplay = 0.0;
    for (var t2 = 1; t2 <= K; t2++) {
      rawReplay += sysPromptTok + (t2 - 1) * (userTokPerTurn + sysTokPerTurn) + userTokPerTurn;
    }
    var geminiLive1NoCache = ((rawReplay / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins + (videoOn ? 0.015 : 0.0);

    var geminiDuplex1 = activeFrac * (videoOn ? 0.105 : 0.09) + standbyFrac * 0.02;
    var gptLive12 = activeFrac * (videoOn ? 0.07 : 0.05) + standbyFrac * 0.02 + 0.008;
    var metaMuse = activeFrac * 0.02 + standbyFrac * 0.008;
    var xaiGrok = activeFrac * 0.08 + standbyFrac * 0.02;

    var sh = data.pricing_tracks.self_hosted || {};
    var fixedMonth = (sh.mlops_fte_usd_per_month || 15000) + (dualHa ? (sh.dual_gpu_ha_fixed_usd_per_month || 3600) : 0);
    var marginal = sh.marginal_compute_transport_usd_per_min || 0.006;
    var selfHostPerMin = fixedMonth / Math.max(1000, monthlyMins) + marginal;

    var rows = [
      {
        name: "Meta Muse Realtime Voice (Per-Second Audio)",
        cost: metaMuse,
        detail: videoOn
          ? "Audio-only full-duplex (no native video input) · $0.02/min + async task delegation"
          : "Linear $0.02/min per-second billing; does not scale quadratically with turn count K"
      },
      {
        name: "Google gemini-live-1 (Token + " + cachePct + "% Implicit Cache)",
        cost: geminiLive1PerMin,
        detail: "Without cache (0%), same session costs " + fmtUsd(geminiLive1NoCache) + "/min" + (videoOn ? " (incl. 1 FPS video $0.015/min)" : "")
      },
      {
        name: "OpenAI gpt-live-1.2 (" + (videoOn ? "A/V $0.07/min" : "Audio $0.05/min") + " + Backend LLM)",
        cost: gptLive12,
        detail: "Per-second front-end + $0.02/min standby + ~$0.008/min cached backend LLM tokens"
      },
      {
        name: "xAI Grok Voice 3.0 (Per-Second $0.08/min)",
        cost: xaiGrok,
        detail: "Includes ZDR / DTMF / remote MCP" + (videoOn ? " (audio-only, no native video)" : "")
      },
      {
        name: "Google gemini-live-duplex-1 (" + (videoOn ? "A/V $0.105/min" : "Audio $0.09/min") + ")",
        cost: geminiDuplex1,
        detail: "True full-duplex linear per-second billing + $0.02/min standby (excludes background thinking tokens)"
      },
      {
        name: "Self-Hosted Open-Weight Omni (" + (dualHa ? "Dual-GPU HA Fixed " : "Single-Node Floor ") + fmtMoney(fixedMonth) + "/mo)",
        cost: selfHostPerMin,
        detail: "Amortized across " + Math.round(monthlyMins / 1000).toLocaleString("en-US") + "k min/mo + " + fmtUsd(marginal) + "/min compute & transport"
      }
    ];

    var maxCost = 0.01;
    var minCost = 999;
    for (var r = 0; r < rows.length; r++) {
      if (rows[r].cost > maxCost) maxCost = rows[r].cost;
      if (rows[r].cost < minCost) minCost = rows[r].cost;
    }

    clear(calcBars);
    for (var j = 0; j < rows.length; j++) {
      var item = rows[j];
      var wrap = document.createElement("div");
      wrap.className = "calc-bar-row";

      var top = document.createElement("div");
      top.className = "calc-bar-top";
      var nm = document.createElement("span");
      nm.textContent = item.name;
      var val = document.createElement("span");
      val.textContent = fmtUsd(item.cost) + " / min (~" + fmtMoney(item.cost * monthlyMins) + "/mo)";
      top.appendChild(nm);
      top.appendChild(val);
      wrap.appendChild(top);

      var track = document.createElement("div");
      track.className = "calc-bar-track";
      var fill = document.createElement("div");
      var pct = Math.max(4, Math.min(100, (item.cost / maxCost) * 100));
      var cls = "calc-bar-fill";
      if (item.cost <= minCost * 1.15) cls += " calc-bar-fill--best";
      else if (item.cost >= 0.08) cls += " calc-bar-fill--high";
      else if (item.cost >= 0.05) cls += " calc-bar-fill--warn";
      fill.className = cls;
      fill.style.width = pct.toFixed(1) + "%";
      track.appendChild(fill);
      wrap.appendChild(track);

      var sub = document.createElement("div");
      sub.className = "calc-bar-sub";
      sub.textContent = item.detail;
      wrap.appendChild(sub);

      calcBars.appendChild(wrap);
    }

    if (calcBeBody) {
      clear(calcBeBody);
      for (var b = 0; b < rows.length - 1; b++) {
        var apiRow = rows[b];
        var tr = document.createElement("tr");
        var td1 = document.createElement("td");
        td1.textContent = apiRow.name;
        var td2 = document.createElement("td");
        td2.textContent = fmtUsd(apiRow.cost) + "/min";
        var td3 = document.createElement("td");
        var diff = apiRow.cost - marginal;
        if (diff <= 0.0005) {
          td3.textContent = "Self-hosting never breaks even (API below marginal cost)";
        } else {
          var mStar = Math.ceil(fixedMonth / diff);
          var verdict = monthlyMins >= mStar ? "Current scale: Self-hosted cheaper" : "Current scale: API cheaper";
          td3.textContent = Math.round(mStar).toLocaleString("en-US") + " min/mo (" + verdict + ")";
        }
        tr.appendChild(td1);
        tr.appendChild(td2);
        tr.appendChild(td3);
        calcBeBody.appendChild(tr);
      }
    }
  }

  /* ---- Tab 5: Evaluation Metric Rulers ---- */
  function renderMetricRulers() {
    var box = document.getElementById("metric-rulers");
    if (!box) return;
    clear(box);
    var list = Array.isArray(data.metric_rulers) ? data.metric_rulers : [];
    for (var i = 0; i < list.length; i++) {
      var m = list[i];
      var card = document.createElement("article");
      card.className = "ruler-card";

      var head = document.createElement("div");
      head.className = "ruler-head";
      var h3 = document.createElement("h3");
      h3.textContent = m.name;
      var dir = document.createElement("span");
      dir.className = "gl-badge";
      dir.textContent = m.direction + " · Unit: " + m.unit;
      head.appendChild(h3);
      head.appendChild(dir);
      card.appendChild(head);

      var tiers = document.createElement("div");
      tiers.className = "ruler-tiers";
      for (var t = 0; t < (m.tiers || []).length; t++) {
        var trItem = m.tiers[t];
        var tdv = document.createElement("div");
        tdv.className = "ruler-tier ruler-tier--" + trItem.level;
        var st = document.createElement("strong");
        st.textContent = trItem.label + " · " + trItem.range;
        var desc = document.createElement("div");
        desc.textContent = trItem.feel;
        tdv.appendChild(st);
        tdv.appendChild(desc);
        tiers.appendChild(tdv);
      }
      card.appendChild(tiers);

      var rl = document.createElement("p");
      rl.className = "ruler-redline";
      rl.textContent = "Evaluation Redline: " + m.redline + " ";
      if (m.chapter_url) {
        var a = document.createElement("a");
        a.href = m.chapter_url;
        a.textContent = "Read chapter →";
        rl.appendChild(a);
      }
      card.appendChild(rl);
      box.appendChild(card);
    }
  }

  /* ---- Tab 1: Scenario Selection Wizard ---- */
  var wizTask = document.getElementById("wiz-task");
  var wizLatency = document.getElementById("wiz-latency");
  var wizDeploy = document.getElementById("wiz-deploy");
  var wizResult = document.getElementById("eco-wizard-result");

  var WIZARD_RECIPES = [
    {
      task: "voice-agent",
      latency: "sub-400",
      deploy: "cloud-api",
      title: "Native Full-Duplex Realtime APIs (gpt-live-1.2 / gemini-live-duplex-1 / Meta Muse)",
      badge: "Sub-400 ms Flagship",
      summary: "For pure voice at scale, pick Meta Muse ($0.02/min) or gemini-live-1 with 95% implicit caching. For native 1 FPS video/screen sharing and barge-in rollback, use gpt-live-1.2 ($0.07/min) or gemini-live-duplex-1 ($0.105/min).",
      guard: "Validate NLMS-AEC (ERLE >= 25 dB) on physical loudspeakers and roll back unplayed context using client played_ms.",
      links: [["Ch 18 Full-Duplex", "18_full-duplex-16step-webrtc-svad.html"], ["Ch 21 Unit Economics", "21_voice-agents-frameworks-edge-cases.html"], ["HB-07 Capstone", "research/07_capstone_voice_agent_and_omni_sft.html"]]
    },
    {
      task: "voice-agent",
      latency: "sub-400",
      deploy: "self-host-commercial",
      title: "Self-Hosted Commercial Full-Duplex (Moshi / PersonaPlex / Qwen-Omni + LiveKit)",
      badge: "Private Deployment",
      summary: "Pair a 12.5 Hz causal codec with Thinker-Talker streaming on A100/H100 using mixed precision (W4A16/INT8 backbone + FP32 vocoder tail) to hold V2V latency under 350 ms.",
      guard: "Dual-GPU HA fixed costs typically break even above ~300k-500k monthly minutes; verify all 4 license layers in Tab 4 first.",
      links: [["Ch 12 Multi-Stream", "12_omni-backbone-tmrope-deltanet.html"], ["Ch 22 Streaming Serving", "22_streaming-serving-quant-rollback.html"], ["HB-04 Serving", "research/04_serving_edge_and_voice_agents.html"]]
    },
    {
      task: "asr-subtitle",
      latency: "any",
      deploy: "any",
      title: "Multilingual ASR & Simultaneous ST (Qwen3-ASR / FireRedASR / Parakeet-TDT / Voxtral 3.1)",
      badge: "Transcription & ST",
      summary: "Use streaming RNN-T / TDT (Parakeet-TDT / Voxtral Realtime 3.1) for live captions, and Qwen3-ASR or FireRedASR with a post-ASR stabilizer for high-accuracy multilingual transcription.",
      guard: "Lock an identical text normalizer across systems and report MER on code-switched speech.",
      links: [["Ch 06-08 ASR & ST", "06_streaming-asr-core-algorithms.html"], ["Ch 31 Redlines", "31_eval-principles-anti-shortcuts.html"]]
    },
    {
      task: "tts-clone",
      latency: "any",
      deploy: "any",
      title: "Zero-Shot Voice Cloning & Streaming TTS (CosyVoice / F5-TTS / VoxCPM2 / VibeVoice)",
      badge: "Speech Synthesis",
      summary: "Use causal streaming AR + few-step OT-CFM vocoders for lowest TTFA, or continuous-latent conversational models for multi-speaker long-form podcasts.",
      guard: "Lock speaker similarity to SIM-o (original reference) and check weight licenses before commercial use.",
      links: [["Ch 17 Speech Output", "17_pluggable-speech-output-codecs.html"], ["Ch 35 Acoustic Generation", "35_elective-modern-acoustic-generation.html"]]
    },
    {
      task: "audio-reasoning",
      latency: "any",
      deploy: "any",
      title: "General Audio Understanding & Reasoning (Audio Flamingo 3 / Step-Audio-R1 / Qwen-Omni)",
      badge: "Prosody & Reasoning",
      summary: "Keep high-fidelity acoustic encoders intact so sarcasm, sighs, and ambient cues survive; watch for Audio-CoT inverted scaling beyond optimal chain lengths.",
      guard: "Audit with blind human checks under noisy backgrounds to catch text-prior shortcuts.",
      links: [["Ch 15 Audio Reasoning", "15_acoustic-reasoning-long-memory.html"], ["Ch 31 Eval Principles", "31_eval-principles-anti-shortcuts.html"]]
    },
    {
      task: "music-av",
      latency: "any",
      deploy: "any",
      title: "Music, Foley SFX & Native A/V Generation (ACE-Step 1.5 / YuE2 / MMAudio / SAM Audio)",
      badge: "Music & A/V",
      summary: "Choose beat-anchored DiTs (ACE-Step / YuE2) for full songs, frame-locked MMAudio / ThinkSound for video-to-audio Foley, and Meta SAM Audio for prompted stem separation.",
      guard: "Respect ITU-R BT.1359 asymmetric lip-sync bounds (+45 ms early audio feels broken) and verify corpus rights.",
      links: [["Ch 36 Music & A/V", "36_elective-music-sfx-av-separation.html"], ["Ch 37 Spatial & Embodied", "37_elective-spatial-arrays-avatars-embodied.html"]]
    }
  ];

  function renderWizard() {
    if (!wizResult) return;
    clear(wizResult);
    var t = wizTask ? wizTask.value : "voice-agent";
    var d = wizDeploy ? wizDeploy.value : "cloud-api";
    var picks = WIZARD_RECIPES.filter(function (r) {
      return r.task === t && (r.deploy === "any" || r.deploy === d);
    });
    if (!picks.length) picks = WIZARD_RECIPES.filter(function (r) { return r.task === t; });
    if (!picks.length) picks = [WIZARD_RECIPES[0]];

    for (var i = 0; i < picks.length; i++) {
      var rec = picks[i];
      var card = document.createElement("article");
      card.className = "eco-wizard-card";

      var head = document.createElement("div");
      head.className = "gl-card-head";
      var h3 = document.createElement("h3");
      h3.textContent = rec.title;
      var badge = document.createElement("span");
      badge.className = "eco-pill eco-pill--blue";
      badge.textContent = rec.badge;
      head.appendChild(h3);
      head.appendChild(badge);
      card.appendChild(head);

      var p1 = document.createElement("p");
      p1.className = "gl-def";
      p1.textContent = rec.summary;
      card.appendChild(p1);

      var p2 = document.createElement("p");
      p2.className = "ruler-redline";
      p2.textContent = "Production Guardrail: " + rec.guard;
      card.appendChild(p2);

      var foot = document.createElement("div");
      foot.className = "eco-wizard-links";
      for (var k = 0; k < rec.links.length; k++) {
        var a = document.createElement("a");
        a.href = rec.links[k][1];
        a.textContent = rec.links[k][0] + " →";
        foot.appendChild(a);
      }
      card.appendChild(foot);
      wizResult.appendChild(card);
    }
  }

  function renderPricingRefTables() {
    var box = document.getElementById("pricing-ref-tables");
    if (!box || !data.pricing_tracks || !data.pricing_tracks.reference_tables) return;
    clear(box);
    var ref = data.pricing_tracks.reference_tables;
    var groups = [
      { key: "architecture_comparison", title: "Architecture Per-Minute Cost Reference" },
      { key: "streaming_stt", title: "Streaming STT Commercial Rate Reference" },
      { key: "streaming_tts", title: "Streaming TTS Commercial Rate Reference" }
    ];
    for (var g = 0; g < groups.length; g++) {
      var rows = ref[groups[g].key];
      if (!Array.isArray(rows) || !rows.length) continue;
      var h3 = document.createElement("h3");
      h3.textContent = groups[g].title;
      box.appendChild(h3);
      var wrap = document.createElement("div");
      wrap.className = "table-wrap";
      wrap.setAttribute("tabindex", "0");
      var tbl = document.createElement("table");
      tbl.className = "eco-table";
      var cols = Object.keys(rows[0]);
      var thead = document.createElement("thead");
      var trh = document.createElement("tr");
      for (var c = 0; c < cols.length; c++) {
        var th = document.createElement("th");
        th.scope = "col";
        th.textContent = cols[c];
        trh.appendChild(th);
      }
      thead.appendChild(trh);
      tbl.appendChild(thead);
      var tbody = document.createElement("tbody");
      for (var r = 0; r < rows.length; r++) {
        var tr = document.createElement("tr");
        for (var ci = 0; ci < cols.length; ci++) {
          var td = document.createElement("td");
          var v = rows[r][cols[ci]];
          td.textContent = v === null || v === undefined ? "—" : (typeof v === "object" ? JSON.stringify(v) : String(v));
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody);
      wrap.appendChild(tbl);
      box.appendChild(wrap);
    }
  }

  function renderChangelog() {
    var box = document.getElementById("eco-changelog");
    if (!box) return;
    clear(box);
    var items = Array.isArray(data.api_lifecycle) ? data.api_lifecycle : [];
    var dated = items.filter(function (x) { return Boolean(x.target_date); }).slice(0, 10);
    if (!dated.length) return;
    var ul = document.createElement("ul");
    ul.className = "eco-changelog-list";
    for (var i = 0; i < dated.length; i++) {
      var it = dated[i];
      var li = document.createElement("li");
      var dt = document.createElement("code");
      dt.textContent = it.target_date;
      var txt = document.createElement("span");
      txt.textContent = " " + it.provider + " · " + (it.apis || []).join(" / ") + " — " + (it.note || it.status);
      li.appendChild(dt);
      li.appendChild(txt);
      ul.appendChild(li);
    }
    box.appendChild(ul);
  }

  initRepoFilters();
  renderWizard();
  renderRepos();
  renderSota();
  renderLicenses();
  renderLifecycle();
  renderChangelog();
  renderPricingRefTables();
  updateCalculator();
  renderMetricRulers();

  [wizTask, wizLatency, wizDeploy].forEach(function (ctrl) {
    if (!ctrl) return;
    ctrl.addEventListener("change", renderWizard);
  });
  if (repoQ) repoQ.addEventListener("input", renderRepos);
  if (repoCat) repoCat.addEventListener("change", renderRepos);
  if (repoTier) repoTier.addEventListener("change", renderRepos);
  if (sotaFilter) sotaFilter.addEventListener("input", renderSota);
  if (licQ) licQ.addEventListener("input", renderLicenses);

  [inTurns, inTurnSec, inCache, inVideo, inStandby, inMonthly, inHa].forEach(function (ctrl) {
    if (!ctrl) return;
    ctrl.addEventListener("input", updateCalculator);
    ctrl.addEventListener("change", updateCalculator);
  });

  function syncTabFromHash() {
    var h = (window.location.hash || "").replace(/^#/, "");
    if (h === "tab-repos") h = "tab-ops";
    if (h && /^tab-/.test(h)) {
      activateTab(h, false);
    } else {
      activateTab("tab-wizard", false);
    }
  }
  window.addEventListener("hashchange", syncTabFromHash);
  syncTabFromHash();
})();
"""


def copy_shared_assets_en(
    site_dir: Path,
    manifest: dict,
    *,
    root: Path = ROOT,
    course_home: tuple[str, str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Copy/sync shared site_en/assets/* and compile strictly-English JS data bundles."""
    assets_dir = site_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    _call_shell_compat("copy_site_assets", site_dir)

    site_css_path = assets_dir / "site.css"
    if not site_css_path.is_file():
        site_css_path.write_text(SITE_CSS.strip() + "\n" + SITE_EN_EXTRA_CSS.strip() + "\n", encoding="utf-8")

    site_js_path = assets_dir / "site.js"
    if not site_js_path.is_file():
        inline_js = INLINE_LAYOUT_PATH.read_text(encoding="utf-8") if INLINE_LAYOUT_PATH.is_file() else ""
        site_js_path.write_text(
            inline_js + "\n" + WEB_MATH_FIT_JS + "\n" + FALLBACK_SITE_HELPER_JS,
            encoding="utf-8",
        )

    hl_js_path = assets_dir / "highlight.js"
    if not hl_js_path.is_file():
        hl_js_path.write_text(FALLBACK_HIGHLIGHT_JS, encoding="utf-8")

    peaks_src = root / "assets" / "audio" / "audio_peaks.json"
    peaks_dst = assets_dir / "audio_peaks.json"
    if peaks_src.is_file() and not peaks_dst.is_file():
        shutil.copy2(peaks_src, peaks_dst)
    # Opus peaks are merged into audio_peaks.json; clean up any stale standalone copy
    stale_opus_peaks = assets_dir / "audio_peaks_opus.json"
    if stale_opus_peaks.is_file():
        stale_opus_peaks.unlink(missing_ok=True)

    write_site_runtime_data_js(assets_dir, manifest, english=True, root=root)

    (assets_dir / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    (assets_dir / "workbench.css").write_text(
        WORKBENCH_CSS.strip() + "\n",
        encoding="utf-8",
    )
    (assets_dir / "v2_overrides.css").write_text(V2_OVERRIDES_CSS, encoding="utf-8")
    (assets_dir / "v2_shell_enhancer.js").write_text(V2_SHELL_ENHANCER_JS, encoding="utf-8")

    ext_glossary = root / "scripts" / "site_assets" / "glossary_app.js"
    if ext_glossary.is_file():
        shutil.copy2(ext_glossary, assets_dir / "glossary_app.js")
    else:
        (assets_dir / "glossary_app.js").write_text(GLOSSARY_APP_EN_JS, encoding="utf-8")

    ext_ecosystem = root / "scripts" / "site_assets" / "ecosystem_app.js"
    if ext_ecosystem.is_file():
        eco_js_src = ext_ecosystem.read_text(encoding="utf-8")
        (assets_dir / "ecosystem_app.js").write_text(
            _rewrite_js_chapter_links(eco_js_src, manifest),
            encoding="utf-8",
        )
    else:
        (assets_dir / "ecosystem_app.js").write_text(
            _rewrite_js_chapter_links(ECOSYSTEM_APP_EN_JS, manifest),
            encoding="utf-8",
        )

    ext_architectures = root / "scripts" / "site_assets" / "architectures_app.js"
    if ext_architectures.is_file():
        shutil.copy2(ext_architectures, assets_dir / "architectures_app.js")

    sync_audio_v2_assets(site_dir, root=root)

    if course_home is not None:
        _, home_css, home_js = course_home
        if home_css:
            (assets_dir / "home.css").write_text(home_css, encoding="utf-8")
        if home_js:
            (assets_dir / "home.js").write_text(home_js, encoding="utf-8")

    return build_data_bundles_en(assets_dir, manifest=manifest, root=root)


def sync_figures_en_assets(
    site_dir: Path,
    *,
    root: Path = ROOT,
    copy_png: bool = False,
    copy_svg: bool = False,
) -> tuple[int, int]:
    """Optionally sync figures_en/svg/*.svg and figures_en/*.png into site_en/assets/figures_en/."""
    svg_copied = 0
    png_copied = 0
    if copy_svg:
        src_svg_dir = root / "figures_en" / "svg"
        if src_svg_dir.is_dir():
            dst_svg_dir = site_dir / "assets" / "figures_en" / "svg"
            dst_svg_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(src_svg_dir.glob("*.svg")):
                if p.is_file():
                    shutil.copy2(p, dst_svg_dir / p.name)
                    svg_copied += 1
    if copy_png:
        src_png_dir = root / "figures_en"
        if src_png_dir.is_dir():
            dst_png_dir = site_dir / "assets" / "figures_en"
            dst_png_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(src_png_dir.glob("*.png")):
                if p.is_file():
                    shutil.copy2(p, dst_png_dir / p.name)
                    png_copied += 1
    return svg_copied, png_copied


def _render_head_links_en(
    *,
    prefix: str,
    extra_stylesheets: tuple[str, ...] = (),
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    resolved_prefix = _resolve_page_prefix(asset_prefix=asset_prefix or prefix, page_depth=page_depth)
    resolved_depth = _resolve_page_depth(asset_prefix=resolved_prefix, page_depth=page_depth)
    shell_links = _call_shell_compat(
        "site_head_links",
        rel_prefix=resolved_prefix,
        asset_prefix=resolved_prefix,
        page_depth=resolved_depth,
    )
    if isinstance(shell_links, str) and shell_links.strip():
        base_links = shell_links.strip()
    else:
        base_links = f'<link rel="stylesheet" href="{resolved_prefix}assets/site.css">'
    extras = [
        f'<link rel="stylesheet" href="{resolved_prefix}{href}">'
        for href in extra_stylesheets
        if href
    ]
    return "\n".join([base_links, *extras])


def _render_body_scripts_en(
    *,
    prefix: str,
    extra_scripts: tuple[str, ...] = (),
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    resolved_prefix = _resolve_page_prefix(asset_prefix=asset_prefix or prefix, page_depth=page_depth)
    resolved_depth = _resolve_page_depth(asset_prefix=resolved_prefix, page_depth=page_depth)
    runtime_tag = f'<script defer src="{resolved_prefix}assets/site_runtime_data.js"></script>'
    shell_scripts = _call_shell_compat(
        "site_body_scripts",
        rel_prefix=resolved_prefix,
        asset_prefix=resolved_prefix,
        page_depth=resolved_depth,
        include_glossary_data=True,
        include_search=True,
        include_highlight=True,
    )
    if isinstance(shell_scripts, str) and shell_scripts.strip():
        base_scripts = shell_scripts.strip()
    else:
        base_scripts = "\n".join(
            [
                f'<script defer src="{resolved_prefix}assets/site.js"></script>',
                f'<script defer src="{resolved_prefix}assets/highlight.js"></script>',
                f'<script defer src="{resolved_prefix}assets/glossary_data.js"></script>',
            ]
        )
    parts = [runtime_tag, base_scripts]
    for src in extra_scripts:
        if src and src not in base_scripts:
            parts.append(f'<script defer src="{resolved_prefix}{src}"></script>')
    if f"{resolved_prefix}site_search.js" not in base_scripts:
        parts.append(f'<script defer src="{resolved_prefix}site_search.js"></script>')
    return "\n".join(parts)


def site_en_source_digest(manifest: dict, *, root: Path = ROOT) -> str:
    base = Path(root)
    h = hashlib.sha256()
    paths = [
        base / "scripts" / "book_manifest.json",
        base / "scripts" / "legacy_redirects.json",
        base / "scripts" / "legacy_redirects.py",
        base / "scripts" / "build_site.py",
        base / "scripts" / "build_site_en.py",
        base / "scripts" / "site_data_bundle.py",
        base / "scripts" / "shared_content_render.py",
        base / "scripts" / "build_markdown_helpers.py",
        base / "scripts" / "site_search.py",
        base / "docs" / "glossary.md",
        base / "schema" / "glossary_ssot.json",
        base / "schema" / "symbols_ssot.json",
        base / "schema" / "architectures_ssot.json",
        base / "schema" / "counts_ssot.json",
        base / "dist" / "PDF_MANIFEST.json",
        base / "figures" / "papers" / "MANIFEST.json",
        base / "assets" / "audio" / "real_bench" / "MANIFEST_REAL.json",
        base / "reports" / "snapshots" / "2026-12.json",
        base / "codes" / "chapters" / "ch00" / "SOURCES.lock.json",
        base / "scripts" / "inline_layout.js",
    ]
    shell_path = base / "scripts" / "site_shell.py"
    if shell_path.is_file():
        paths.append(shell_path)
    for ext_name in ("glossary_app.js", "ecosystem_app.js", "architectures_app.js"):
        ext_p = base / "scripts" / "site_assets" / ext_name
        if ext_p.is_file():
            paths.append(ext_p)
    course_home_en_root = base / "scripts" / "course_home_en"
    for name in COURSE_HOME_FILES:
        candidate = course_home_en_root / name
        if candidate.is_file():
            paths.append(candidate)
    for ch in authored_chapters(manifest):
        paths.append(base / "chapters_en" / ch["file"])
    for ex_doc in authored_exercise_docs(manifest):
        ex_p = exercise_doc_path(ex_doc, english=True, root=base)
        if ex_p.is_file():
            paths.append(ex_p)
    for hb in authored_research(manifest):
        paths.append(base / "codes" / "chapters" / "ch00" / "research_en" / hb["file"])
    if is_v3_active(manifest) or is_v4_active(manifest):
        for ep in _collect_v3_extra_pages(manifest, english=True, root=base):
            paths.append(ep["src_path"])
    audio_v2_manifest = base / "assets" / "audio" / "v2" / "MANIFEST_V2.json"
    if audio_v2_manifest.is_file():
        paths.append(audio_v2_manifest)
    paths.extend(publication_assets(base, manifest, english=True))
    for p in paths:
        if p.is_file():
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
    cutoff_date: str | None = None,
    extra_stylesheets: tuple[str, ...] = (),
    extra_scripts: tuple[str, ...] = (),
    load_mathjax: bool = True,
    show_page_tools: bool | None = None,
    manifest: dict | None = None,
    asset_prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
) -> str:
    resolved_manifest = manifest if manifest is not None else load_manifest()
    prefix = _resolve_page_prefix(
        in_research=in_research,
        asset_prefix=asset_prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    resolved_depth = _resolve_page_depth(
        in_research=in_research,
        asset_prefix=prefix,
        page_depth=page_depth,
        current_html=current_html,
    )
    mathjax_local = f"{prefix}../scripts/vendor/mathjax-3.2.2/tex-svg.js"
    resolved_cutoff = cutoff_date or edition_cutoff_date(resolved_manifest)
    body_class = ""
    course_html = ""
    stylesheets = ["assets/v2_overrides.css", *[s for s in extra_stylesheets if s != "assets/v2_overrides.css"]]
    scripts = ["assets/v2_shell_enhancer.js", *[s for s in extra_scripts if s != "assets/v2_shell_enhancer.js"]]

    if course_home is not None:
        raw_course_html, home_css, home_js = course_home
        course_html = COURSE_HEADER_STRIP_RE.sub("", raw_course_html, count=1)
        body_class = ' class="course-page"'
        if home_css and "assets/home.css" not in stylesheets:
            stylesheets.append("assets/home.css")
        if home_js and "assets/home.js" not in scripts:
            scripts.append("assets/home.js")
        if body_html.strip() and re.search(r"<h1\b", course_html, re.I):
            body_html = re.sub(r"<h1(\b[^>]*>.*?)</h1>", r"<h2\1</h2>", body_html, count=1, flags=re.S)

    if topbar_html is None:
        topbar_html = render_topbar_en(
            resolved_manifest,
            current_html,
            in_research=in_research,
            counterpart_rel=zh_counterpart_rel,
            asset_prefix=prefix,
            page_depth=resolved_depth,
        )

    page_tools_block = ""
    want_page_tools = (course_home is None and load_mathjax) if show_page_tools is None else bool(show_page_tools)
    if want_page_tools:
        tools_html = _call_shell_compat("render_page_tools_bar", lang="en")
        if isinstance(tools_html, str) and tools_html.strip():
            page_tools_block = f"    {tools_html}\n"

    has_body = bool(body_html.strip())
    main_open = (
        '<main class="main">'
        if (course_home is not None and has_body)
        else '<main class="main" id="main-content" tabindex="-1">'
    )
    content_block = ""
    if has_body:
        content_open = (
            '<div id="main-content" class="content" tabindex="-1">'
            if course_home is not None
            else '<div class="content">'
        )
        content_block = f"    {content_open}\n      {body_html}\n    </div>\n"
    course_block = f"\n    {course_html}" if course_html.strip() else ""
    pdf_link_html = _render_pdf_download_link(resolved_manifest, prefix=prefix, english=True)
    breadcrumb_block = (
        ""
        if course_home is not None
        else (
            f'    <nav class="breadcrumb" aria-label="Breadcrumb">\n'
            f'      <span><a href="{prefix}index.html">Home</a> / {escape(breadcrumb_label)}</span>\n'
            f'      <span class="lang-pill">\n'
            f'        <a href="{escape(zh_counterpart_rel)}" lang="zh-CN" hreflang="zh-CN">Chinese (ZH)</a>\n'
            f'        {pdf_link_html}\n'
            f'      </span>\n'
            f'    </nav>\n'
        )
    )
    mathjax_block = ""
    if load_mathjax:
        mathjax_block = f"""<script>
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
<script defer src="{mathjax_local}"></script>"""

    head_links = _render_head_links_en(
        prefix=prefix,
        extra_stylesheets=tuple(stylesheets),
        asset_prefix=prefix,
        page_depth=resolved_depth,
    )
    body_scripts = _render_body_scripts_en(
        prefix=prefix,
        extra_scripts=tuple(scripts),
        asset_prefix=prefix,
        page_depth=resolved_depth,
    )
    html_open = _render_html_open_tag(
        lang="en",
        prefix=prefix,
        page_depth=resolved_depth,
        current_html=current_html,
    )

    page = f"""<!doctype html>
{html_open}
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="tutorial-source-digest" content="{digest}">
<link rel="icon" type="image/svg+xml" href="{prefix}assets/favicon.svg">
<title>{escape(title)} · {escape(site_title)}</title>
{head_links}
{mathjax_block}
</head>
<body{body_class}>
<a class="skip-link" href="#main-content">Skip to main content</a>
<div class="layout">
  <aside id="site-sidebar-rail" class="sidebar" aria-label="Book Navigation">
    {sidebar_html}
  </aside>
  <div class="page-col">
  {topbar_html}
  {main_open}{course_block}
{breadcrumb_block}{page_tools_block}{content_block}    {pager_html}
    <footer class="footer-meta">
      <div>Information cutoff: {escape(resolved_cutoff)}</div>
      <div>Code licensed under MIT; prose &amp; figures under CC BY-NC-SA 4.0 · <a href="{prefix}../THIRD_PARTY.md">Third-Party &amp; Real-Audio Licenses</a> · Build digest <code>{digest}</code></div>
    </footer>
  </main>
  </div>
</div>
{body_scripts}
</body>
</html>
"""
    page = inject_ssot_counts(page, manifest=resolved_manifest)
    validate_url_schemes(page)
    return page


def load_micro_toys_metadata_en(
    *, manifest: dict | None = None, root: Path = ROOT
) -> list[dict[str, str]]:
    """Return all authored single-file pure-NumPy micro-toys with verified line counts (0 CJK)."""
    resolved_manifest = manifest
    if resolved_manifest is None:
        try:
            resolved_manifest = load_manifest(root=root)
        except Exception:
            resolved_manifest = None
    base_toys = [
        dict(t)
        for t in load_micro_toys_metadata(manifest=resolved_manifest, root=root)
    ]
    for rec in base_toys:
        rec["title_en"] = _strip_cjk(str(rec.get("title_en") or ""))
        rec["ch_lbl"] = _strip_cjk(str(rec.get("ch_lbl") or ""))
    base_toys.sort(key=lambda x: int(str(x.get("num") or "0")))
    return base_toys


def _infer_sim_topic(chapters_label: str) -> str:
    m = re.search(r"\b(\d{1,2})\b", chapters_label or "")
    if not m:
        return "architecture"
    num = int(m.group(1))
    if num in (0, 2, 3):
        return "codec"
    if num in (9, 10, 11, 12, 13):
        return "duplex"
    if num in (14, 15, 16, 18, 19, 20):
        return "deploy"
    return "architecture"


def render_labs_page_en(manifest: dict, digest: str, bundles: dict[str, dict[str, Any]]) -> str:
    """Build the strictly-English site_en/labs.html hub (browser tools + micro-toys + Audio Pack v2)."""
    cutoff = edition_cutoff_date(manifest)
    svg_pairs = int(((load_counts_ssot(root=ROOT) or {}).get("figures") or {}).get("bilingual_svg_pairs") or 145)
    sidebar = render_sidebar_en(manifest, "labs.html", [], in_research=False)
    topbar = render_topbar_en(
        manifest,
        "labs.html",
        in_research=False,
        counterpart_rel="../site/labs.html",
    )
    arch_counts = (bundles.get("architectures") or {}).get("counts") or {}
    arch_count = int(arch_counts.get("exhibits") or _count_architecture_exhibits(root=ROOT))
    chapter_by_num = site_data_bundle._build_chapter_num_map(manifest)
    labs_bundle_by_id = {
        str(rec.get("id") or "").lower(): rec
        for rec in ((bundles.get("labs") or {}).get("labs") or [])
        if isinstance(rec, dict)
    }

    retired_names = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if (is_v3_active(manifest) or is_v4_active(manifest))
        else set()
    )
    full_labs = [
        l for l in manifest.get("browser_labs", [])
        if l.get("authored") and Path(str(l.get("file") or "")).name not in retired_names
    ]
    micro_sims = [
        s for s in manifest.get("micro_simulators", [])
        if s.get("authored") and Path(str(s.get("file") or "")).name not in retired_names
    ]
    seen_sim_ids = {str(s.get("id") or "").lower() for s in micro_sims}
    seen_sim_files = {str(s.get("file") or "").lstrip("/") for s in micro_sims}
    for rec in ((bundles.get("labs") or {}).get("labs") or []):
        if not isinstance(rec, dict) or not rec.get("authored", True):
            continue
        rid = str(rec.get("id") or "").lower()
        rfile = str(rec.get("file") or "").lstrip("/")
        if (
            rid.startswith("sim")
            and Path(rfile).name not in retired_names
            and rid not in seen_sim_ids
            and rfile not in seen_sim_files
        ):
            micro_sims.append(
                {
                    "id": rid,
                    "badge": rec.get("badge") or rid,
                    "file": rfile,
                    "chapters": rec.get("chapters") or "",
                    "title_en": rec.get("title_en") or rec.get("badge") or rid,
                    "description_en": rec.get("summary_en") or "",
                    "authored": True,
                }
            )
            seen_sim_ids.add(rid)
            seen_sim_files.add(rfile)

    lab_cards_html: list[str] = []
    for idx, lab in enumerate(full_labs, start=1):
        meta = dict(LAB_META_BY_ID.get(lab["id"], {}))
        bundle_rec = labs_bundle_by_id.get(str(lab["id"]).lower(), {})
        topic = meta.get("topic", "architecture")
        lvl = meta.get("level_en", "Intermediate")
        tags = f"full {topic} {'beginner' if lvl == 'Beginner' else 'advanced'}"
        title = _strip_cjk(lab.get("title_en") or LAB_TITLE_EN.get(lab["id"], f"Lab {idx}"))
        desc_en = _strip_cjk(meta.get("desc_en") or lab.get("description_en") or bundle_rec.get("summary_en") or "")
        raw_ch_href = meta.get("ch_href", "00_overview.html")
        resolved_ch_href, ch_obj = resolve_chapter_route(manifest, raw_ch_href, fallback="00_overview.html")
        ch_lbl_en = meta.get("ch_en", "Text")
        if resolved_ch_href != raw_ch_href and isinstance(ch_obj, dict):
            m_n = re.match(r"^(\d+)_", resolved_ch_href)
            if m_n:
                ch_lbl_en = f"Ch {int(m_n.group(1)):02d}"
        lab_href = _append_lang_en(f"../{lab['file']}")
        lab_cards_html.append(
            f'<article class="lab-hub-card" data-lab-card data-lab-kind="full" data-lab-tags="{escape(tags)}">'
            f'<div class="lab-hub-top"><span class="gl-badge">Full Browser Lab {idx}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(lvl)}</span></div>'
            f"<h3>{escape(title)}</h3>"
            f"<p>{escape(desc_en)}</p>"
            f'<div class="lab-hub-foot">'
            f'<a href="{escape(resolved_ch_href)}">Chapter: {escape(ch_lbl_en)}</a>'
            f'<a class="lab-open-btn" href="{escape(lab_href, quote=True)}">Launch Lab →</a>'
            f"</div></article>"
        )
    for sim in micro_sims:
        sim_id = str(sim.get("id") or "")
        meta = dict(LAB_META_BY_ID.get(sim_id, {}))
        bundle_rec = labs_bundle_by_id.get(sim_id.lower(), {})
        ch_label = _strip_cjk(meta.get("ch_en") or sim.get("chapters") or bundle_rec.get("chapters") or "Text")
        topic = meta.get("topic") or _infer_sim_topic(ch_label)
        lvl = meta.get("level_en", "Intermediate")
        badge = _strip_cjk(sim.get("badge") or sim_id)
        title = _strip_cjk(sim.get("title_en") or bundle_rec.get("title_en") or badge)
        desc_en = _strip_cjk(
            meta.get("desc_en")
            or sim.get("description_en")
            or sim.get("summary_en")
            or bundle_rec.get("summary_en")
            or ""
        )
        raw_sim_href = meta.get("ch_href") or site_data_bundle._resolve_ref_url(ch_label, chapter_by_num).split("#", 1)[0]
        if not raw_sim_href or raw_sim_href == "index.html":
            raw_sim_href = "00_overview.html"
        ch_href, sim_ch_obj = resolve_chapter_route(manifest, raw_sim_href, fallback="00_overview.html")
        if ch_href != raw_sim_href and isinstance(sim_ch_obj, dict):
            m_n = re.match(r"^(\d+)_", ch_href)
            if m_n:
                ch_label = f"Ch {int(m_n.group(1)):02d}"
        tags = f"sim {topic} {'beginner' if lvl == 'Beginner' else 'advanced'}"
        sim_href = _append_lang_en(f"../{sim['file']}")
        lab_cards_html.append(
            f'<article class="lab-hub-card" data-lab-card data-lab-kind="sim" data-lab-tags="{escape(tags)}">'
            f'<div class="lab-hub-top"><span class="gl-badge gl-badge--ok">Micro-Simulator {escape(badge)}</span>'
            f'<span class="gl-badge">{escape(lvl)}</span></div>'
            f"<h3>{escape(title)}</h3>"
            f"<p>{escape(desc_en)}</p>"
            f'<div class="lab-hub-foot">'
            f'<a href="{escape(ch_href)}">Chapter: {escape(ch_label)}</a>'
            f'<a class="lab-open-btn" href="{escape(sim_href, quote=True)}">Open Simulator →</a>'
            f"</div></article>"
        )

    toys = load_micro_toys_metadata_en(manifest=manifest, root=ROOT)
    toy_cards_html: list[str] = []
    for t in toys:
        cmd = f".venv/bin/python scripts/omni_lab.py toy {t['num']}"
        toy_cards_html.append(
            f'<article class="toy-card">'
            f'<div class="lab-hub-top"><span class="gl-badge">Toy {escape(t["num"])}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(t["lines"])} lines · Pure NumPy</span></div>'
            f'<h3>{escape(t["title_en"])}</h3>'
            f'<div class="toy-cmd-row"><code>{escape(cmd)}</code>'
            f'<button type="button" class="toy-copy-btn" data-copy-cmd="{escape(cmd, quote=True)}">Copy</button></div>'
            f'<div class="toy-foot">'
            f'<a href="{escape(t["ch"])}">Read {escape(t["ch_lbl"])} →</a>'
            f'<a href="../codes/toys/{escape(t["file"])}">View Source</a>'
            f"</div></article>"
        )

    audio_v2 = load_audio_v2_manifest(root=ROOT)
    v2_clips = [c for c in audio_v2.get("clips", []) if str(c.get("path", "")).startswith("assets/audio/v2/")]
    hero_clips = [c for c in v2_clips if str(c.get("path", "")).startswith("assets/audio/v2/hero/")]
    scene_groups = (
        ("prosody_sarcasm", "Scene 1 · Sarcasm vs. Sincere Controlled Pairs (4 clips)"),
        ("emotion_same_text", "Scene 2 · Same-Sentence 4-Emotion Monotonic Contrast (4 clips)"),
        ("duplex_stereo", "Scene 3 · Stereo Full-Duplex Channels (3 clips — Headphones Recommended)"),
        ("broadcast_sibilant", "Scene 4 · Broadcast Dense Sibilant Probes (2 clips for INT4 testing)"),
        ("industrial_estop", "Scene 5 · Urgent Voice E-Stop Over Bearing Fault Noise (2 clips, +3 dB SNR)"),
        ("rhythm_120bpm", "Scene 6A · Exact 120 BPM Real Ceramic Djembe Loop (1 clip)"),
        ("av_sync", "Scene 6B · 0 ms vs. +120 ms Audio-Visual Sync Contrast (2 clips)"),
    )

    def _clip_card_en(c: dict) -> str:
        rel_path = str(c.get("path", ""))
        dur = f'{float(c.get("duration_s", 0.0)):.2f} s'
        ch_lbl = "Stereo 2ch" if int(c.get("channels", 1)) == 2 else "Mono 16 kHz"
        rms = f'{float(c.get("rms_dbfs", -18.0)):.1f} dBFS'
        tier = str(c.get("provenance_tier", ""))
        tier_en = {"controlled_tts_demo": "Controlled Offline TTS Demo", "real_derived_dsp": "Real Public-Archive DSP"}.get(tier, _strip_cjk(tier))
        desc = _strip_cjk(str(c.get("notes") or c.get("transcript") or ""))
        cid = _strip_cjk(str(c.get("id", "")))
        return (
            f'<article class="v2-audio-card">'
            f'<div class="lab-hub-top"><span class="gl-badge">{escape(cid)}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(tier_en)}</span></div>'
            f"<p>{escape(desc)}</p>"
            f'<audio controls preload="none" aria-label="{escape(cid, quote=True)}" src="../{escape(rel_path, quote=True)}"></audio>'
            f'<div class="v2-audio-meta">{escape(ch_lbl)} · {escape(dur)} · RMS {escape(rms)}</div>'
            f"</article>"
        )

    hero_html = "".join(_clip_card_en(c) for c in hero_clips)
    scenes_blocks: list[str] = []
    for cat_key, heading in scene_groups:
        grp = [c for c in v2_clips if c.get("category") == cat_key]
        if not grp:
            continue
        scenes_blocks.append(
            f'<h3>{escape(heading)}</h3><div class="v2-audio-grid">{"".join(_clip_card_en(c) for c in grp)}</div>'
        )

    total_tools = len(full_labs) + len(micro_sims)
    retired_redirects_html = _render_retired_lab_redirects_section(manifest, english=True)
    _, vol_range_en = _volume_range_label(manifest)
    body_html = f"""<div id="labs-hub" data-lang="en">
  <section class="wb-hero" aria-labelledby="labs-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">Interactive Labs Hub · {total_tools} Interactive Tools · {len(toys)} Micro-Toys · Audio Pack v2</span>
      <span class="wb-cutoff-badge">Cutoff: {escape(cutoff)}</span>
    </div>
    <h1 id="labs-page-title">Interactive Labs Hub &amp; Acoustic Listening Room</h1>
    <p>Every hands-on asset in one place: {total_tools} zero-install offline browser tools ({len(full_labs)} Browser Labs + {len(micro_sims)} Micro-Simulators), {len(toys)} single-file (&lt;120-line) pure-NumPy audible-collapse micro-toys, and the Audio Pack v2 3.20 s cafe Hero Clip plus 6 pedagogical scene suites.</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{total_tools} Tools</strong><span>{len(full_labs)} Browser Labs + {len(micro_sims)} Micro-Simulators</span></div>
      <div class="wb-kpi"><strong>{len(toys)} Toys</strong><span>&lt;120-Line Pure-NumPy Collapse Demos</span></div>
      <div class="wb-kpi"><strong>{len(v2_clips)} Clips</strong><span>Audio Pack v2 Hero &amp; 6 Scene Suites</span></div>
      <div class="wb-kpi"><strong>0 GPU</strong><span>Runs Offline on Any Laptop CPU</span></div>
    </div>
  </section>

  <aside class="lab-hub-card" aria-label="Architecture Atlas banner" style="margin:0 0 1.25rem;border-left:4px solid var(--accent,#1F5A92);">
    <div class="lab-hub-top">
      <span class="gl-badge">Architecture Atlas · {arch_count} Exhibits</span>
      <span class="gl-badge gl-badge--ok">12 Tracks · 5-Slot Side-by-Side Compare</span>
    </div>
    <h2 style="margin:.15rem 0 .25rem;font-size:1.08rem;">Explore the Interactive System Architecture Atlas ({arch_count} Exhibits)</h2>
    <p>Inspect full-size architecture SVGs and concept maps across {escape(vol_range_en)}, filter by track or model family, and compare any two systems across Input Front-End, Frame Rate &amp; Bitrate, Backbone &amp; Control, Output &amp; Decoding, and Failure Boundary.</p>
    <div class="lab-hub-foot">
      <span>Synced with chapters, {svg_pairs}+{svg_pairs} bilingual SVGs, and GPU handbooks</span>
      <a class="lab-open-btn" href="architectures.html">Open Architecture Atlas ({arch_count} Exhibits) →</a>
    </div>
  </aside>

  <section id="labs-browser" aria-labelledby="labs-browser-h2">
    <h2 id="labs-browser-h2">1. All {total_tools} Zero-Install Interactive Browser Tools ({len(full_labs)} Browser Labs + {len(micro_sims)} Micro-Simulators)</h2>
    <div id="labs-filter-row" class="wb-chips" role="group" aria-label="Filter interactive browser tools">
      <button type="button" class="wb-chip is-active" data-lab-filter="all" aria-pressed="true">All ({total_tools})</button>
      <button type="button" class="wb-chip" data-lab-filter="full" aria-pressed="false">Browser Labs ({len(full_labs)})</button>
      <button type="button" class="wb-chip" data-lab-filter="sim" aria-pressed="false">Micro-Simulators ({len(micro_sims)})</button>
      <button type="button" class="wb-chip" data-lab-filter="beginner" aria-pressed="false">Beginner Friendly</button>
      <button type="button" class="wb-chip" data-lab-filter="codec" aria-pressed="false">Front-Ends &amp; Codecs</button>
      <button type="button" class="wb-chip" data-lab-filter="architecture" aria-pressed="false">Backbones &amp; Generation</button>
      <button type="button" class="wb-chip" data-lab-filter="duplex" aria-pressed="false">Full-Duplex &amp; Alignment</button>
      <button type="button" class="wb-chip" data-lab-filter="deploy" aria-pressed="false">Serving, Eval &amp; Safety</button>
    </div>
    <div id="labs-filter-status" class="wb-status" aria-live="polite">Showing {total_tools} / {total_tools} interactive tools</div>
    <div class="labs-grid">{"".join(lab_cards_html)}</div>
    {retired_redirects_html}
  </section>

  <section id="labs-toys" aria-labelledby="labs-toys-h2">
    <h2 id="labs-toys-h2">2. {len(toys)} Single-File (&lt;120 Lines) Audible-Collapse Micro-Toys</h2>
    <p>Each script uses only Python stdlib + NumPy and exports shared-gain -18 dBFS A/B contrast WAV clips. Copy any command to run from the repository root:</p>
    <div class="toys-grid">{"".join(toy_cards_html)}</div>
  </section>

  <section id="labs-audio-v2" aria-labelledby="labs-audio-v2-h2">
    <h2 id="labs-audio-v2-h2">3. Audio Pack v2 Listening Room (3.20 s Cafe Hero Clip + 6 Scene Suites)</h2>
    <blockquote><p><strong>Safe Listening &amp; Provenance:</strong> Lower device volume before pressing play; autoplay is strictly disabled and only one track plays at a time. Headphones are recommended for stereo full-duplex tracks. Provenance tiers (<code>controlled_tts_demo</code> and <code>real_derived_dsp</code>) are documented in <a href="../assets/audio/v2/MANIFEST_V2.json">MANIFEST_V2.json</a>.</p></blockquote>
    <h3>Hero Clip Suite · Exact 3.200 s Cafe Speech &amp; +10 / +5 dB Mixtures (5 clips)</h3>
    <div class="v2-audio-grid">{hero_html}</div>
    {"".join(scenes_blocks)}
  </section>
</div>"""

    page = render_page_en(
        title="Interactive Labs Hub",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="Labs Hub",
        digest=digest,
        zh_counterpart_rel="../site/labs.html",
        in_research=False,
        site_title=manifest["short_title_en"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        load_mathjax=False,
        show_page_tools=False,
        manifest=manifest,
        current_html="labs.html",
    )
    if _CJK_RE.search(page):
        raise ValueError("Stray CJK character detected in rendered site_en/labs.html")
    return page


def render_architectures_page_en(manifest: dict, digest: str, bundles: dict[str, dict[str, Any]]) -> str:
    """Build the strictly-English interactive site_en/architectures.html Architecture Atlas."""
    cutoff = edition_cutoff_date(manifest)
    arch_counts = (bundles.get("architectures") or {}).get("counts") or {}
    exhibit_count = int(arch_counts.get("exhibits") or _count_architecture_exhibits(root=ROOT))
    category_count = int(arch_counts.get("categories") or 12)
    by_kind = arch_counts.get("by_kind") or {}
    svg_count = int(by_kind.get("svg") or 47)
    png_count = int(by_kind.get("png") or max(0, exhibit_count - svg_count))

    sidebar = render_sidebar_en(manifest, "architectures.html", [], in_research=False)
    topbar = render_topbar_en(
        manifest,
        "architectures.html",
        in_research=False,
        counterpart_rel="../site/architectures.html",
    )
    _, vol_range_en = _volume_range_label(manifest)
    body_html = f"""<div id="architectures-page" data-lang="en">
  <section class="wb-hero" aria-labelledby="arch-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">Interactive Architecture Atlas · {exhibit_count} Exhibits · {category_count} Tracks · 5-Slot Side-by-Side Compare</span>
      <span class="wb-cutoff-badge">Cutoff: {escape(cutoff)}</span>
    </div>
    <h1 id="arch-page-title">System Architecture Atlas &amp; Side-by-Side Comparator</h1>
    <p>Browse all {exhibit_count} full-system architecture diagrams and concept maps spanning {category_count} technical tracks across {escape(vol_range_en)}. Filter by volume, track, or model family, open full-size diagrams in the accessible zoom/pan lightbox, and pin any two exhibits to compare Input Front-End, Frame Rate &amp; Bitrate, Backbone &amp; Control, Output &amp; Decoding, and Failure Boundary side-by-side.</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{exhibit_count} Exhibits</strong><span>{svg_count} Arch SVGs + {png_count} Concept Maps</span></div>
      <div class="wb-kpi"><strong>{category_count} Tracks</strong><span>Front-Ends to Serving &amp; Frontiers</span></div>
      <div class="wb-kpi"><strong>5 Slots</strong><span>Dual-System Side-by-Side Diff</span></div>
      <div class="wb-kpi"><strong>{escape(vol_range_en)}</strong><span>Deep-Linked to Chapters &amp; Handbooks</span></div>
    </div>
  </section>

  <div id="arch-museum-root" data-lang="en"></div>
</div>"""

    page = render_page_en(
        title="System Architecture Atlas",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="Architecture Atlas",
        digest=digest,
        zh_counterpart_rel="../site/architectures.html",
        in_research=False,
        site_title=manifest["short_title_en"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/architectures_data.js", "assets/architectures_app.js"),
        load_mathjax=False,
        show_page_tools=False,
        manifest=manifest,
        current_html="architectures.html",
    )
    if _CJK_RE.search(page):
        raise ValueError("Stray CJK character detected in rendered site_en/architectures.html")
    return page


def render_glossary_page_en(manifest: dict, digest: str, bundles: dict[str, dict[str, Any]]) -> str:
    """Build the strictly-English interactive site_en/glossary.html workbench."""
    cutoff = edition_cutoff_date(manifest)
    gl_counts = (bundles.get("glossary") or {}).get("counts") or {}
    sidebar = render_sidebar_en(manifest, "glossary.html", [], in_research=False)
    topbar = render_topbar_en(
        manifest,
        "glossary.html",
        in_research=False,
        counterpart_rel="../site/glossary.html",
    )
    body_html = f"""<div id="glossary-app" data-lang="en">
  <section class="wb-hero" aria-labelledby="gl-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">Interactive Glossary · Appendix A Global Notation &amp; Collision Disambiguation</span>
      <span class="wb-cutoff-badge">Cutoff: {escape(cutoff)}</span>
    </div>
    <h1 id="gl-page-title">Interactive Glossary &amp; Symbol Disambiguation</h1>
    <p>Combines the full English glossary from <code>docs/glossary.md</code> with Appendix A core mathematical symbols and cross-domain collision alerts. Filter across 8 technical tracks, jump by A-Z or Greek initials, search offline, and inspect rendered MathJax equations.</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{int(gl_counts.get("terms", 151))}</strong><span>Core Glossary Terms</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("symbols", 94))}</strong><span>Appendix A Core Symbols</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("collisions", 18))}</strong><span>High-Collision Symbol Alerts</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("rules", 9))}</strong><span>N1-N9 Global Rules</span></div>
    </div>
  </section>

  <div class="wb-toolbar">
    <input id="gl-search" class="wb-search" type="search" autocomplete="off" spellcheck="false"
      placeholder="Filter by term, acronym, symbol, or chapter (e.g., RVQ, OT-CFM, GRPO, FOA, collision)..."
      aria-label="Filter glossary terms and symbols">
  </div>
  <div id="gl-cats" class="wb-chips" role="tablist" aria-label="Filter by topic category"></div>
  <div id="gl-letters" class="wb-letters" role="navigation" aria-label="Jump by initial letter"></div>
  <div id="gl-status" class="wb-status" aria-live="polite">Loading offline glossary bundle...</div>
  <div id="gl-grid" class="gl-grid"></div>

  <details class="tutorial-disclosure" style="margin-top:1.5rem;">
    <summary>Quick Reference: Nine Global Conflict-Free Notation Rules (N1-N9)</summary>
    <div class="table-wrap" tabindex="0" role="region" aria-label="N1 through N9 Global Notation Rules">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">Rule</th><th scope="col">Domain Scope</th><th scope="col">Unified Book Notation &amp; Units</th><th scope="col">Anti-Collision Guards</th></tr>
        </thead>
        <tbody id="gl-rules-body"></tbody>
      </table>
    </div>
  </details>
</div>"""

    page = render_page_en(
        title="Interactive Glossary & Symbol Disambiguation",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="Glossary",
        digest=digest,
        zh_counterpart_rel="../site/glossary.html",
        in_research=False,
        site_title=manifest["short_title_en"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/glossary_app.js",),
        load_mathjax=True,
        show_page_tools=False,
        manifest=manifest,
        current_html="glossary.html",
    )
    if _CJK_RE.search(page):
        raise ValueError("Stray CJK character detected in rendered site_en/glossary.html")
    return page


def render_ecosystem_page_en(manifest: dict, digest: str, bundles: dict[str, dict[str, Any]]) -> str:
    """Build the strictly-English 6-tab interactive site_en/ecosystem.html workbench."""
    cutoff = edition_cutoff_date(manifest)
    eco_bundle = bundles.get("ecosystem") or {}
    eco_counts = eco_bundle.get("counts") or {}
    repo_count = int(eco_counts.get("repos", 278))
    labs_count = int(eco_counts.get("interactive_labs", 14))
    ds_counts = (eco_bundle.get("datasets_benchmarks") or {}).get("counts") or {}
    ds_active = int(ds_counts.get("active_total", eco_counts.get("datasets_benchmarks_active", 269)))
    ds_corpora = int(ds_counts.get("corpora_active", 144))
    ds_benchmarks = int(ds_counts.get("benchmarks_active", 125))
    sidebar = render_sidebar_en(manifest, "ecosystem.html", [], in_research=False)
    topbar = render_topbar_en(
        manifest,
        "ecosystem.html",
        in_research=False,
        counterpart_rel="../site/ecosystem.html",
    )
    body_html = f"""<div id="ecosystem-app" data-lang="en">
  <section class="wb-hero" aria-labelledby="eco-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">Ecosystem Workbench · Wizard / Full Pricing / SOTA / {ds_active} Datasets &amp; Benchmarks / Licenses / Rulers / {repo_count} Repos</span>
      <span class="wb-cutoff-badge">Cutoff: {escape(cutoff)}</span>
    </div>
    <h1 id="eco-page-title">Omni &amp; Speech Ecosystem Dashboard &amp; Selection Workbench</h1>
    <p>Compiled from single-source <code>SOURCES.lock.json</code>, <code>schema/datasets_benchmarks_ssot.json</code>, and <code>reports/snapshots/2026-12.json</code> to isolate dated ecosystem snapshots from timeless textbook derivations. Explore the scenario selection wizard, 3-track live pricing, 7 same-harness SOTA matrices, {ds_active} active datasets &amp; benchmarks ({ds_corpora} corpora + {ds_benchmarks} benchmarks), 4-layer license traffic lights, metric rulers, API sunsets, and {repo_count} pinned repos alongside {labs_count} browser tools.</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{repo_count}</strong><span>Pinned Open-Source Repos</span></div>
      <div class="wb-kpi"><strong>{ds_active}</strong><span>{ds_corpora} Corpora + {ds_benchmarks} Benchmarks</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("sota_matrices", 7))} Tracks</strong><span>{int(eco_counts.get("sota_rows", 137))} Same-Harness Rows</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("license_gotchas", 29))} Rules</strong><span>4-Layer License Gotchas</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("api_lifecycle", 27))} Notices</strong><span>API Lifecycle &amp; Sunset Ledger</span></div>
    </div>
  </section>

  <div class="wb-tabs" role="tablist" aria-label="Ecosystem workbench tabs">
    <button type="button" class="wb-tab is-active" role="tab" aria-selected="true" data-eco-tab="tab-wizard">1. Scenario Wizard</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-pricing">2. Full Pricing &amp; 3-Track Calc</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-sota">3. 7 SOTA Matrices</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-datasets">3b. Datasets &amp; Benchmarks ({ds_active})</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-license">4. 4-Layer License Audit</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-metrics">5. Metric Rulers</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-ops">6. Sunsets · Changelog · {repo_count} Repos</button>
  </div>

  <section id="tab-wizard" class="eco-panel" data-eco-panel="tab-wizard" aria-label="Scenario Selection Wizard">
    <p>Filter across Scenario × Hardware Budget × Commercial License × Language to get matched open-source stacks, commercial API benchmarks, latency budgets, and chapter/lab links.</p>
    <div id="eco-wizard" class="eco-wizard-grid">
      <label class="eco-wizard-field">
        <span>Target Scenario</span>
        <select id="wiz-scene" class="wb-select" aria-label="Select target scenario">
          <option value="ALL">All Scenarios</option>
          <option value="voice_agent">Full-Duplex Voice Agent / Support</option>
          <option value="asr">High-Accuracy Streaming ASR</option>
          <option value="tts">Zero-Shot &amp; Streaming TTS</option>
          <option value="omni">Omni-Modal AV Understanding</option>
          <option value="music_av">Music, Foley SFX &amp; AV Generation</option>
          <option value="edge_offline">Mobile / On-Device Offline Stack</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>Hardware Budget</span>
        <select id="wiz-hw" class="wb-select" aria-label="Select hardware budget">
          <option value="ALL">Any Hardware Budget</option>
          <option value="api_only">Zero GPU (Commercial API Only)</option>
          <option value="edge_cpu_8g">Edge CPU / Mobile / &lt;= 8 GB VRAM</option>
          <option value="single_24g">Single 24 GB GPU (RTX 4090 / L4)</option>
          <option value="datacenter_80g">Datacenter 80 GB+ (A100 / H100)</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>Commercial License</span>
        <select id="wiz-lic" class="wb-select" aria-label="Select commercial license boundary">
          <option value="ALL">Any License</option>
          <option value="strict_commercial">Strict Commercial (Green Apache/MIT)</option>
          <option value="threshold_ok">Threshold / Community OK (Green+Yellow)</option>
          <option value="research_only">Academic / Research OK</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>Language Scope</span>
        <select id="wiz-lang" class="wb-select" aria-label="Select language scope">
          <option value="ALL">All Languages</option>
          <option value="zh_en">Mandarin + ZH/EN Code-Switching</option>
          <option value="en_only">English Primary</option>
          <option value="multilingual">Multilingual (30+ languages)</option>
        </select>
      </label>
    </div>
    <div id="wiz-status" class="wb-status" aria-live="polite">Loading scenario recommendations...</div>
    <div id="wiz-results" class="eco-recipe-list"></div>
  </section>

  <section id="tab-pricing" class="eco-panel" data-eco-panel="tab-pricing" aria-label="Full Pricing and Three-Track Cost Calculator" hidden>
    <h2>Three-Track Live Cost Calculator (Cutoff {escape(cutoff)})</h2>
    <p>Adjust dialogue turns <strong>K</strong>, implicit cache hit rate, live 1 FPS video toggle, and monthly call volume to compare Track A (token + 95% implicit cache), Track B (linear per-second full-duplex APIs), and Track C (self-hosted dual-GPU HA breakeven).</p>
    <div class="calc-grid">
      <label class="calc-field">
        <span class="calc-field-head"><span>Dialogue Turns K</span><span id="val-turns">10 turns</span></span>
        <input id="calc-turns" type="range" min="1" max="40" step="1" value="10">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>Duration per Turn</span><span id="val-turnsec">30 s/turn</span></span>
        <input id="calc-turnsec" type="range" min="10" max="60" step="5" value="30">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>Implicit Cache Hit Rate (gemini-live-1)</span><span id="val-cache">95%</span></span>
        <input id="calc-cache" type="range" min="0" max="95" step="5" value="95">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>Standby / Silence Share</span><span id="val-standby">15%</span></span>
        <input id="calc-standby" type="range" min="0" max="50" step="5" value="15">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>Monthly Call Volume</span><span id="val-monthly">300k min/mo</span></span>
        <input id="calc-monthly" type="range" min="50000" max="2000000" step="50000" value="300000">
      </label>
      <div class="calc-field">
        <label class="calc-toggle"><input id="calc-video" type="checkbox"><span>Enable live 1 FPS video / screen sharing</span></label>
        <label class="calc-toggle"><input id="calc-ha" type="checkbox" checked><span>Include dual-GPU HA redundancy (+$3,600/mo)</span></label>
      </div>
    </div>

    <div id="calc-bars" class="calc-bars" aria-live="polite"></div>

    <h3>Self-Hosted Dual-GPU HA Breakeven Volume (Monthly Minutes M*)</h3>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Self-hosted breakeven comparison table">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">Commercial API Baseline</th><th scope="col">Est. Rate / Min</th><th scope="col">Breakeven Threshold M* &amp; Verdict</th></tr>
        </thead>
        <tbody id="calc-be-body"></tbody>
      </table>
    </div>
    <div id="pricing-ref-tables"></div>
  </section>

  <section id="tab-sota" class="eco-panel" data-eco-panel="tab-sota" aria-label="Seven SOTA Matrices" hidden>
    <div id="sota-chips" class="wb-chips" role="tablist" aria-label="Select benchmark track"></div>
    <div id="sota-proto" class="eco-proto"></div>
    <div id="sota-subchips" class="wb-chips" role="tablist" aria-label="Select same-harness subtable"></div>
    <div class="wb-toolbar">
      <input id="sota-filter" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="Filter rows by model or metric (e.g., Qwen, Parakeet, VibeVoice, Gemini, Mimi)..." aria-label="Filter SOTA rows">
    </div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Same-harness SOTA comparison table">
      <table class="eco-table">
        <thead id="sota-thead"></thead>
        <tbody id="sota-tbody"></tbody>
      </table>
    </div>
  </section>

  <section id="tab-datasets" class="eco-panel" data-eco-panel="tab-datasets" aria-label="Datasets and Benchmarks Instant Search" hidden>
    <p>Loading {ds_active} active datasets &amp; benchmarks ({ds_corpora} corpora + {ds_benchmarks} benchmarks)...</p>
  </section>

  <section id="tab-license" class="eco-panel" data-eco-panel="tab-license" aria-label="Four-Layer License Traffic Light" hidden>
    <p>Before commercial deployment, audit all four layers: <strong>Code, Weights, Training Data, and External Dependencies</strong>. An Apache-2.0 codebase does not imply commercially unrestricted weights or training corpora.</p>
    <div class="wb-toolbar">
      <input id="lic-q" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="Search project, ID, or clause (e.g., L01, Qwen, Fish, Voxtral, LTX, Emilia, GPL)..." aria-label="Filter four-layer license gotchas">
    </div>
    <div id="lic-lights" class="wb-chips" role="group" aria-label="Filter by traffic light"></div>
    <div id="lic-layers" class="wb-chips" role="group" aria-label="Filter by triggered layer"></div>
    <div id="lic-status" class="wb-status" aria-live="polite"></div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Four-layer license traffic light table">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">ID</th><th scope="col">Status</th><th scope="col">Project &amp; Triggered Layers</th><th scope="col">Restriction &amp; Mitigation Details</th></tr>
        </thead>
        <tbody id="lic-body"></tbody>
      </table>
    </div>
  </section>

  <section id="tab-metrics" class="eco-panel" data-eco-panel="tab-metrics" aria-label="Evaluation Metric Rulers" hidden>
    <p>Build practical intuition for audio evaluation metrics: what does a specific WER, UTMOS, RTF, ERLE, or lip-sync offset actually sound and feel like in production? Includes the four non-negotiable audio evaluation redlines.</p>
    <div id="metric-rulers" class="ruler-list"></div>
  </section>

  <section id="tab-ops" class="eco-panel" data-eco-panel="tab-ops" aria-label="API Sunsets, Changelog and Open-Source Repositories" hidden>
    <h2>1. Commercial API Sunset Countdown &amp; Lifecycle Ledger (Reference Date {escape(cutoff)})</h2>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Commercial API lifecycle and sunset countdown">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">Status / Countdown</th><th scope="col">Provider &amp; Endpoints</th><th scope="col">Key Date</th><th scope="col">Change Summary &amp; Migration Path</th></tr>
        </thead>
        <tbody id="life-body"></tbody>
      </table>
    </div>

    <h2>2. Ecosystem Release Changelog</h2>
    <div id="eco-changelog"></div>

    <h2 id="tab-repos">3. {repo_count} Pinned Open-Source Repositories</h2>
    <div class="wb-toolbar">
      <input id="repo-q" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="Search repo, organization, capability, or license (e.g., moshi, Qwen, Mimi, vLLM, Apache)..." aria-label="Filter open-source repositories">
      <select id="repo-cat" class="wb-select" aria-label="Filter by domain category"><option value="ALL">All 9 Domains</option></select>
      <select id="repo-tier" class="wb-select" aria-label="Filter by license tier">
        <option value="ALL">All License Tiers</option>
        <option value="permissive">Permissive Commercial</option>
        <option value="weak_copyleft">Weak Copyleft (LGPL/MPL)</option>
        <option value="community_threshold">Revenue / Community Gate</option>
        <option value="strong_copyleft">Strong Copyleft (GPL/AGPL)</option>
        <option value="non_commercial_research">Non-Commercial Research (NC)</option>
      </select>
    </div>
    <div id="repo-status" class="wb-status" aria-live="polite"></div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Pinned open-source repositories table">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">ID</th><th scope="col">Repository &amp; Org</th><th scope="col">License Tier (Code / Weights)</th><th scope="col">Capabilities &amp; Data/Dependency Notes</th><th scope="col">Pinned SHA</th></tr>
        </thead>
        <tbody id="repo-body"></tbody>
      </table>
    </div>
  </section>
</div>"""

    page = render_page_en(
        title="Ecosystem Dashboard & Selection Workbench",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="Ecosystem",
        digest=digest,
        zh_counterpart_rel="../site/ecosystem.html",
        in_research=False,
        site_title=manifest["short_title_en"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/ecosystem_data.js", "assets/ecosystem_app.js"),
        load_mathjax=False,
        manifest=manifest,
        current_html="ecosystem.html",
    )
    if _CJK_RE.search(page):
        raise ValueError("Stray CJK character detected in rendered site_en/ecosystem.html")
    return page


def build(*, out_dir: Path | None = None, copy_figures: bool = False, include_v3_pages: bool = False) -> int:
    manifest = load_manifest()
    redirect_spec = _safe_load_redirect_spec(manifest)
    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    exercise_docs = authored_exercise_docs(manifest)
    chapters_by_id = {ch["id"]: ch for ch in chapters}
    digest = site_en_source_digest(manifest)
    cutoff = edition_cutoff_date(manifest)
    course_home = load_course_home(COURSE_HOME_EN_ROOT)
    target_out = Path(out_dir).resolve() if out_dir is not None else OUT_EN

    tmp_parent = target_out.parent if target_out.parent.exists() else ROOT
    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".site-en-build-", dir=tmp_parent))
    os.chmod(tmp_dir, 0o755)
    try:
        (tmp_dir / "research").mkdir(parents=True, exist_ok=True)
        os.chmod(tmp_dir / "research", 0o755)

        bundles = copy_shared_assets_en(tmp_dir, manifest, root=ROOT, course_home=course_home)
        svg_n, png_n = sync_figures_en_assets(tmp_dir, root=ROOT, copy_png=copy_figures)

        # 1. Standalone Immersive English Landing Page (site_en/index.html)
        home_sidebar = render_sidebar_en(manifest, "index.html", [], in_research=False)
        home_html = render_page_en(
            title="Home",
            body_html="",
            sidebar_html=home_sidebar,
            breadcrumb_label="Home",
            digest=digest,
            zh_counterpart_rel="../site/index.html",
            in_research=False,
            course_home=course_home,
            site_title=manifest["short_title_en"],
            topbar_html=render_topbar_en(
                manifest,
                "index.html",
                in_research=False,
                counterpart_rel="../site/index.html",
            ),
            cutoff_date=cutoff,
            load_mathjax=False,
            show_page_tools=False,
            manifest=manifest,
            current_html="index.html",
        )
        home_redirect_js = render_in_page_fragment_redirect_script(
            "index.html", redirect_spec["in_page_fragment_redirects"]
        )
        if home_redirect_js:
            home_html = home_html.replace("</body>", f"{home_redirect_js}\n</body>", 1)
        (tmp_dir / "index.html").write_text(home_html, encoding="utf-8")

        # 2. All Authored English Chapters (including standalone 00_overview.html)
        stage = workflow_stage(manifest)
        en_chapters = [
            ch for ch in chapters
            if (SRC_EN / ch["file"]).is_file() or stage != "zh_rewrite"
        ]
        for idx, ch in enumerate(en_chapters):
            ch_html_name = chapter_site_html(ch)
            md_path = SRC_EN / ch["file"]
            raw_md = expand_ecosystem_slices(md_path.read_text(encoding="utf-8"), english=True)
            html_body = render_markdown(raw_md)
            html_body = enhance_callouts(html_body)
            html_body = rewrite_links_for_site_en(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=True)
            sidebar = render_sidebar_en(manifest, ch_html_name, toc, in_research=False)

            prev_link = (
                f'<a href="{chapter_site_html(en_chapters[idx - 1])}">← {escape(en_chapters[idx - 1]["title_en"])}</a>'
                if idx > 0
                else '<a href="index.html">← Back to Course Home</a>'
            )
            next_link = (
                f'<a href="{chapter_site_html(en_chapters[idx + 1])}">{escape(en_chapters[idx + 1]["title_en"])} →</a>'
                if idx + 1 < len(en_chapters)
                else "<span></span>"
            )
            pager = f'<nav class="pager" aria-label="Chapter Pagination">{prev_link}{next_link}</nav>'

            page_html = render_page_en(
                title=ch["title_en"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=ch["title_en"],
                digest=digest,
                zh_counterpart_rel=f"../site/{ch_html_name}",
                pager_html=pager,
                in_research=False,
                course_home=None,
                site_title=manifest["short_title_en"],
                topbar_html=render_topbar_en(
                    manifest,
                    ch_html_name,
                    in_research=False,
                    counterpart_rel=f"../site/{ch_html_name}",
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html=ch_html_name,
            )
            in_page_js = render_in_page_fragment_redirect_script(
                ch_html_name, redirect_spec["in_page_fragment_redirects"]
            )
            if in_page_js:
                page_html = page_html.replace("</body>", f"{in_page_js}\n</body>", 1)
            (tmp_dir / ch_html_name).write_text(page_html, encoding="utf-8")

        # 3. Standalone English Exercise Workbooks (when exercises_en/ exists)
        en_ex_docs = [ex for ex in exercise_docs if exercise_doc_path(ex, english=True, root=ROOT).is_file()]
        ex_built = 0
        for idx, ex_doc in enumerate(en_ex_docs):
            ex_md_path = exercise_doc_path(ex_doc, english=True, root=ROOT)
            ex_html_name = str(ex_doc["html"])
            raw_md = expand_ecosystem_slices(ex_md_path.read_text(encoding="utf-8"), english=True)
            html_body = render_markdown(raw_md)
            html_body = enhance_callouts(html_body)
            html_body = rewrite_links_for_site_en(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=True)
            sidebar = render_sidebar_en(manifest, ex_html_name, toc, in_research=False)

            parent_ch = chapters_by_id.get(str(ex_doc.get("chapter_id") or ""))
            prev_link = (
                f'<a href="{escape(en_ex_docs[idx - 1]["html"])}">← {escape(en_ex_docs[idx - 1]["title_en"])}</a>'
                if idx > 0
                else (
                    f'<a href="{chapter_site_html(parent_ch)}">← Back to {escape(parent_ch["title_en"])}</a>'
                    if parent_ch
                    else "<span></span>"
                )
            )
            next_link = (
                f'<a href="{escape(en_ex_docs[idx + 1]["html"])}">{escape(en_ex_docs[idx + 1]["title_en"])} →</a>'
                if idx + 1 < len(en_ex_docs)
                else "<span></span>"
            )
            pager = f'<nav class="pager" aria-label="Workbook Pagination">{prev_link}{next_link}</nav>'

            page_html = render_page_en(
                title=ex_doc["title_en"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f'Workbooks / {ex_doc["title_en"]}',
                digest=digest,
                zh_counterpart_rel=f"../site/{ex_html_name}",
                pager_html=pager,
                in_research=False,
                site_title=manifest["short_title_en"],
                topbar_html=render_topbar_en(
                    manifest,
                    ex_html_name,
                    in_research=False,
                    counterpart_rel=f"../site/{ex_html_name}",
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html=ex_html_name,
            )
            (tmp_dir / ex_html_name).write_text(page_html, encoding="utf-8")
            ex_built += 1

        # 4. Layer-2 English Research Handbooks (depth=1 under site_en/research/)
        for hb in handbooks:
            md_path = RESEARCH_SRC_EN / hb["file"]
            raw_md = expand_ecosystem_slices(md_path.read_text(encoding="utf-8"), english=True)
            html_body = render_markdown(raw_md)
            html_body = enhance_callouts(html_body)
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
                topbar_html=render_topbar_en(
                    manifest,
                    hb["html"],
                    in_research=True,
                    counterpart_rel=f'../../site/research/{hb["html"]}',
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html=f'research/{hb["html"]}',
            )
            (tmp_dir / "research" / hb["html"]).write_text(page_html, encoding="utf-8")

        # 4b. Optional v3/v4 ecosystem/*.md & docs/extensions/*.md English pages (depth=1 / depth=2)
        if _is_multi_volume_active(manifest) or include_v3_pages:
            for ep in _collect_v3_extra_pages(manifest, english=True, root=ROOT):
                out_rel_html = str(ep["out_rel_html"])
                depth = int(ep["depth"])
                rel_dir = str(ep["rel_dir"])
                ep_prefix = "../" * depth
                peer_href = f"{'../' * (depth + 1)}site/{out_rel_html}"
                raw_md = expand_ecosystem_slices(ep["src_path"].read_text(encoding="utf-8"), english=True)
                html_body = render_markdown(raw_md)
                html_body = enhance_callouts(html_body)
                html_body = rewrite_links_for_site_en(
                    html_body,
                    manifest,
                    in_research=False,
                    page_rel_dir=rel_dir,
                    page_depth=depth,
                )
                html_body, toc = enhance_body_html(html_body, english=True)
                sidebar = render_sidebar_en(
                    manifest,
                    out_rel_html,
                    toc,
                    in_research=False,
                    asset_prefix=ep_prefix,
                    page_depth=depth,
                )
                sec_lbl = "Ecosystem" if ep["section"] == "ecosystem" else "Extensions"
                ep_title = _strip_cjk(str(ep["title"])) or Path(out_rel_html).stem
                page_html = render_page_en(
                    title=ep_title,
                    body_html=html_body,
                    sidebar_html=sidebar,
                    breadcrumb_label=f"{sec_lbl} / {ep_title}",
                    digest=digest,
                    zh_counterpart_rel=peer_href,
                    in_research=False,
                    site_title=manifest["short_title_en"],
                    topbar_html=render_topbar_en(
                        manifest,
                        out_rel_html,
                        in_research=False,
                        counterpart_rel=peer_href,
                        asset_prefix=ep_prefix,
                        page_depth=depth,
                    ),
                    cutoff_date=cutoff,
                    manifest=manifest,
                    asset_prefix=ep_prefix,
                    page_depth=depth,
                    current_html=out_rel_html,
                )
                out_file = tmp_dir / out_rel_html
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(page_html, encoding="utf-8")

        # 5. Dedicated strictly-English interactive hub & workbenches
        (tmp_dir / "labs.html").write_text(
            render_labs_page_en(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "architectures.html").write_text(
            render_architectures_page_en(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "glossary.html").write_text(
            render_glossary_page_en(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "ecosystem.html").write_text(
            render_ecosystem_page_en(manifest, digest, bundles),
            encoding="utf-8",
        )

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
        if target_out.exists():
            backup = Path(tempfile.mkdtemp(prefix=".publish-backup-", dir=tmp_parent)) / target_out.name
            shutil.move(str(target_out), str(backup))
        try:
            shutil.move(str(tmp_dir), str(target_out))
        except Exception:
            if backup and backup.exists():
                shutil.move(str(backup), str(target_out))
            raise
        finally:
            if backup and backup.parent.exists():
                shutil.rmtree(backup.parent, ignore_errors=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        f"Built {target_out}: index.html + {len(chapters)} chapters (incl. 00_overview.html) + "
        f"{ex_built} exercise workbooks + {len(handbooks)} research pages + "
        f"labs.html + architectures.html + glossary.html + ecosystem.html (cutoff={cutoff}, digest={digest}, svg={svg_n}, png={png_n})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory (default: site_en/)")
    parser.add_argument("--copy-figures", action="store_true", help="Also copy figures_en/*.png into assets/figures_en/")
    args = parser.parse_args(argv)
    return build(out_dir=args.out_dir, copy_figures=args.copy_figures)


if __name__ == "__main__":
    raise SystemExit(main())
