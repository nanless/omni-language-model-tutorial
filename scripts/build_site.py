#!/usr/bin/env python3
"""Manifest-driven static course website builder for omni-language-model-tutorial.

Usage (from repository root):
    .venv/bin/python scripts/build_site.py
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import argparse
import hashlib
import inspect
import json
from html import escape, unescape
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
from typing import Sequence
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    HTML_TAG_RE,
    INLINE_CODE_RE,
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    code_block_ranges,
    render_markdown as _base_render_markdown,
    validate_url_schemes,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import (
    active_architecture,
    active_volume_keys,
    all_appendix_entries,
    authored_chapters,
    authored_exercise_docs,
    authored_research,
    exercise_doc_path,
    is_v3_active,
    is_v3_or_v4_active,
    load_manifest,
    pdf_delivery_mode,
    retired_lab_redirects,
    v3_architecture,
    workflow_stage,
)
from scripts import site_data_bundle

try:
    from scripts import site_shell as _site_shell
except Exception:
    _site_shell = None

DEFAULT_RELEASES_URL = "https://github.com/nanless/omni-language-model-tutorial/releases"
_PAPER_FIG_PATH_RE = re.compile(r"(?:^|/)figures/papers/", re.I)
_SSOT_COUNT_ELEM_RE = re.compile(
    r'(<([A-Za-z][A-Za-z0-9:-]*)\b([^>]*\bdata-ssot-count=(["\'])([A-Za-z0-9_.-]+)\4[^>]*)>)([^<]*)(</\2>)',
    re.S,
)
_SSOT_FORMAT_ATTR_RE = re.compile(r'\bdata-ssot-format=(["\'])([^"\']+)\1', re.I)
_CJK_STRIP_RUNTIME_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


def edition_cutoff_date(manifest: dict | None = None, *, root: Path = ROOT) -> str:
    """Dynamically resolve edition_cutoff_date from book_manifest.json (default 2026-12-25)."""
    return site_data_bundle.resolve_cutoff_date(manifest, root=root)


def _norm_rel_prefix(raw: str) -> str:
    if not raw:
        return ""
    p = str(raw).replace("\\", "/")
    if p == ".":
        return ""
    if p.startswith("./"):
        p = p[2:]
    return p if (not p or p.endswith("/")) else f"{p}/"


def _resolve_page_depth(
    *,
    in_research: bool = False,
    asset_prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
) -> int:
    if page_depth is not None:
        return max(0, int(page_depth))
    if asset_prefix:
        norm = _norm_rel_prefix(asset_prefix)
        return norm.count("../")
    if in_research:
        return 1
    norm_cur = str(current_html or "").replace("\\", "/").strip()
    while norm_cur.startswith("./"):
        norm_cur = norm_cur[2:]
    norm_cur = norm_cur.lstrip("/")
    if "/" in norm_cur:
        return norm_cur.count("/")
    return 0


def _resolve_page_prefix(
    *,
    in_research: bool = False,
    asset_prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
) -> str:
    if asset_prefix:
        return _norm_rel_prefix(asset_prefix)
    depth = _resolve_page_depth(
        in_research=in_research,
        asset_prefix="",
        page_depth=page_depth,
        current_html=current_html,
    )
    return "../" * depth


def _render_html_open_tag(
    *,
    lang: str = "zh",
    prefix: str = "",
    page_depth: int | None = None,
    current_html: str = "",
) -> str:
    english = str(lang).lower().startswith("en")
    data_lang = "en" if english else "zh"
    tag = _call_shell_compat(
        "render_html_open",
        lang="en" if english else "zh",
        rel_prefix=prefix,
        asset_prefix=prefix,
        page_depth=page_depth,
        current_html=current_html,
        extra_attrs={"data-lang": data_lang},
    )
    if isinstance(tag, str) and tag.startswith("<html"):
        return tag
    lang_attr = "en" if english else "zh-CN"
    resolved = _resolve_page_prefix(asset_prefix=prefix, page_depth=page_depth, current_html=current_html)
    return f'<html lang="{lang_attr}" data-asset-prefix="{escape(resolved, quote=True)}" data-lang="{data_lang}">'


def load_counts_ssot(*, root: Path = ROOT) -> dict:
    p = Path(root) / "schema" / "counts_ssot.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def load_pdf_manifest(*, root: Path = ROOT) -> dict:
    p = Path(root) / "dist" / "PDF_MANIFEST.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def build_ssot_count_map(counts_ssot: dict | None, manifest: dict | None = None) -> dict[str, int]:
    """Flatten schema/counts_ssot.json + semantic aliases for build-time [data-ssot-count] substitution."""
    out: dict[str, int] = {}
    data = counts_ssot if isinstance(counts_ssot, dict) else {}
    for sec_key, sec_val in data.items():
        if isinstance(sec_val, int) and not isinstance(sec_val, bool):
            out[sec_key] = sec_val
        elif isinstance(sec_val, dict):
            for k, v in sec_val.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    out[f"{sec_key}.{k}"] = v
                    out.setdefault(k, v)

    docs = data.get("documents") if isinstance(data.get("documents"), dict) else {}
    figs = data.get("figures") if isinstance(data.get("figures"), dict) else {}
    audio = data.get("audio") if isinstance(data.get("audio"), dict) else {}
    tools = data.get("interactive_tools") if isinstance(data.get("interactive_tools"), dict) else {}
    code_ws = data.get("code_and_workshops") if isinstance(data.get("code_and_workshops"), dict) else {}
    upstream = data.get("upstream_and_data") if isinstance(data.get("upstream_and_data"), dict) else {}
    ex_sec = data.get("exercises") if isinstance(data.get("exercises"), dict) else {}

    alias_candidates: dict[str, object] = {
        "chapters_total": docs.get("chapters_zh"),
        "chapters_en_total": docs.get("chapters_en"),
        "exercise_books_total": docs.get("exercise_books_zh"),
        "research_handbooks_total": docs.get("research_handbooks_zh"),
        "capstone_books_total": docs.get("capstone_books_zh"),
        "svg_pairs_total": figs.get("bilingual_svg_pairs"),
        "svg_arch_pairs_total": figs.get("bilingual_svg_arch_pairs"),
        "svg_teaching_pairs_total": figs.get("bilingual_svg_teaching_pairs"),
        "self_drawn_png_total": figs.get("self_drawn_png_zh"),
        "paper_figures_total": figs.get("paper_figures_total"),
        "paper_figures_tier1": figs.get("paper_figures_tier1"),
        "paper_figures_tier2": figs.get("paper_figures_tier2"),
        "active_labs_total": tools.get("active_browser_tools"),
        "active_browser_labs": tools.get("active_labs"),
        "active_micro_simulators": tools.get("active_micro_simulators"),
        "retired_lab_redirects_total": tools.get("redirect_shells"),
        "micro_toys_total": code_ws.get("micro_toys"),
        "workshops_total": code_ws.get("workshops"),
        "bundled_wav_total": audio.get("bundled_wav_total"),
        "bundled_opus_total": audio.get("bundled_opus_total"),
        "audio_pack_v2_wavs": audio.get("audio_pack_v2_wavs"),
        "upstream_locked_repos": upstream.get("upstream_locked_repos"),
        "datasets_benchmarks_active": upstream.get("datasets_benchmarks_active_total"),
        "datasets_active": upstream.get("datasets_active"),
        "benchmarks_active": upstream.get("benchmarks_active"),
        "registered_exercises_total": ex_sec.get("registered_textbook_exercises"),
    }
    if manifest is not None:
        vols = list(_active_volumes_map(manifest).keys()) or active_volume_keys(manifest)
        if vols:
            alias_candidates["pdf_volumes_count"] = len(vols)
            alias_candidates["pdf_books_bilingual_total"] = len(vols) * 2
    for alias, val in alias_candidates.items():
        if isinstance(val, int) and not isinstance(val, bool):
            out[alias] = val
    return out


def inject_ssot_counts(
    html_text: str,
    counts_ssot: dict | None = None,
    manifest: dict | None = None,
    *,
    root: Path = ROOT,
) -> str:
    """Statically replace `[data-ssot-count="<key>"]` element inner text with authoritative counts."""
    if "data-ssot-count" not in html_text:
        return html_text
    loaded_counts = counts_ssot if counts_ssot is not None else load_counts_ssot(root=root)
    flat = build_ssot_count_map(loaded_counts, manifest=manifest)
    if not flat:
        return html_text

    def _repl(match: re.Match) -> str:
        open_tag, attrs, key, old_val, close_tag = (
            match.group(1),
            match.group(3),
            match.group(5),
            match.group(6),
            match.group(7),
        )
        if key not in flat:
            return match.group(0)
        val = flat[key]
        fmt_m = _SSOT_FORMAT_ATTR_RE.search(attrs)
        if fmt_m and fmt_m.group(2).strip().lower() == "comma":
            rendered = f"{val:,}"
        else:
            rendered = str(val)
        return f"{open_tag}{rendered}{close_tag}"

    return _SSOT_COUNT_ELEM_RE.sub(_repl, html_text)


def _strip_cjk_runtime(val: object) -> object:
    if isinstance(val, str):
        return re.sub(r"\s+", " ", _CJK_STRIP_RUNTIME_RE.sub(" ", val)).strip()
    if isinstance(val, list):
        return [_strip_cjk_runtime(x) for x in val]
    if isinstance(val, dict):
        return {k: _strip_cjk_runtime(v) for k, v in val.items()}
    return val


_JS_CHAPTER_HTML_LITERAL_RE = re.compile(r'"(\d{2}[a-z]?_[A-Za-z0-9][A-Za-z0-9_-]*\.html)"')
_IMG_CLASS_ATTR_RE = re.compile(r'\bclass=(["\'])([^"\']*)\1', re.I)
_IMG_WIDTH_ATTR_RE = re.compile(r'\bwidth=(["\']?)(\d+(?:\.\d+)?)\1', re.I)
_IMG_HEIGHT_ATTR_RE = re.compile(r'\bheight=(["\']?)(\d+(?:\.\d+)?)\1', re.I)
_PAPER_FIG_WIDE_AR = 2.6
_PAPER_FIG_ULTRAWIDE_AR = 3.2


def _active_volumes_map(manifest: dict | None) -> dict[str, dict]:
    """Return ordered active volume definitions across v4_architecture / volumes / active_architecture."""
    if not isinstance(manifest, dict):
        return {}
    v4_arch = manifest.get("v4_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        v4_vols = v4_arch.get("pdf_volumes") or v4_arch.get("volumes")
        if isinstance(v4_vols, dict) and v4_vols:
            return {str(k): v for k, v in v4_vols.items() if isinstance(v, dict)}
        if isinstance(v4_vols, list) and v4_vols:
            out: dict[str, dict] = {}
            for idx, item in enumerate(v4_vols):
                if isinstance(item, dict):
                    key = str(item.get("key") or item.get("id") or item.get("slug") or f"vol{idx}")
                    out[key] = item
            if out:
                return out
    arch = active_architecture(manifest)
    vols = (arch.get("pdf_volumes") or arch.get("volumes")) if isinstance(arch, dict) else None
    if isinstance(vols, dict) and vols:
        return {str(k): v for k, v in vols.items() if isinstance(v, dict)}
    top_vols = manifest.get("volumes")
    if isinstance(top_vols, dict) and top_vols:
        return {str(k): v for k, v in top_vols.items() if isinstance(v, dict)}
    if isinstance(top_vols, list) and top_vols:
        out = {}
        for idx, item in enumerate(top_vols):
            if isinstance(item, dict):
                key = str(item.get("key") or item.get("id") or item.get("slug") or f"vol{idx}")
                out[key] = item
        if out:
            return out
    return {}


def _is_multi_volume_active(manifest: dict | None) -> bool:
    """True for v3 (9-volume) and v4 (12-volume) multi-volume layouts."""
    if not isinstance(manifest, dict):
        return False
    v4_arch = manifest.get("v4_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        return True
    if is_v3_active(manifest):
        return True
    return len(_active_volumes_map(manifest)) > 3


def _active_edition_label(manifest: dict | None) -> str:
    if not isinstance(manifest, dict):
        return "3.0"
    v4_arch = manifest.get("v4_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        return str(v4_arch.get("edition") or "4.0")
    arch = active_architecture(manifest)
    ed = str(arch.get("edition") or "").strip() if isinstance(arch, dict) else ""
    if ed:
        return ed
    vol_count = len(_active_volumes_map(manifest))
    if vol_count >= 12:
        return "4.0"
    return "3.0" if is_v3_active(manifest) else "2.0"


def _volume_range_label(manifest: dict | None) -> tuple[int, str]:
    """Return `(volume_count, 'Vol.0–Vol.N')` derived dynamically from manifest."""
    vol_map = _active_volumes_map(manifest)
    if not vol_map:
        return 9, "Vol.0–Vol.8"
    codes: list[str] = []
    for idx, (vkey, vspec) in enumerate(vol_map.items()):
        code = str(vspec.get("volume_code") or "").strip()
        if not code:
            slug = str(vspec.get("slug") or "").strip().lower()
            m_slug = re.match(r"^vol(\d+)$", slug)
            if m_slug:
                code = f"Vol.{m_slug.group(1)}"
            else:
                m_key = re.match(r"^vol(\d+)", str(vkey).lower())
                code = f"Vol.{m_key.group(1)}" if m_key else f"Vol.{idx}"
        codes.append(code)
    return len(vol_map), f"{codes[0]}–{codes[-1]}"


def _chapter_route_index(manifest: dict | None) -> tuple[dict[str, str], dict[str, dict]]:
    """Build dynamic chapter lookup covering current id, html, file stem, and v3_legacy_ids."""
    if not isinstance(manifest, dict):
        return {}, {}
    chapters = authored_chapters(manifest)
    if not chapters:
        chapters = [ch for ch in (manifest.get("chapters") or []) if isinstance(ch, dict)]
    route_to_html: dict[str, str] = {}
    html_to_ch: dict[str, dict] = {}

    for ch in chapters:
        ch_html = chapter_site_html(ch)
        html_to_ch[ch_html] = ch
        cid = str(ch.get("id") or "").strip()
        if cid:
            route_to_html[cid] = ch_html
            route_to_html[cid.lower()] = ch_html
        route_to_html[ch_html] = ch_html
        ch_file = str(ch.get("file") or "").strip()
        if ch_file:
            route_to_html[ch_file] = ch_html
            route_to_html[Path(ch_file).stem] = ch_html

    for ch in chapters:
        ch_html = chapter_site_html(ch)
        topic_no = ch.get("topic_no")
        if isinstance(topic_no, int) and not isinstance(topic_no, bool):
            route_to_html.setdefault(f"ch{topic_no:02d}", ch_html)
            route_to_html.setdefault(f"ch{topic_no}", ch_html)
        for legacy_field in ("v3_legacy_ids", "legacy_ids", "v3_legacy_html", "v3_legacy_files", "v3_source_file"):
            raw_vals = ch.get(legacy_field)
            if isinstance(raw_vals, str):
                vals = [raw_vals]
            elif isinstance(raw_vals, (list, tuple)):
                vals = [str(v) for v in raw_vals if v]
            else:
                vals = []
            for raw_v in vals:
                key = raw_v.strip()
                if not key:
                    continue
                route_to_html.setdefault(key, ch_html)
                route_to_html.setdefault(key.lower(), ch_html)
                if key.endswith((".md", ".html")):
                    route_to_html.setdefault(Path(key).stem, ch_html)
                    route_to_html.setdefault(f"{Path(key).stem}.html", ch_html)

    return route_to_html, html_to_ch


def resolve_chapter_route(
    manifest: dict | None,
    ref: str,
    *,
    fallback: str = "00_overview.html",
) -> tuple[str, dict | None]:
    """Resolve a chapter id, v3 legacy id, or legacy `.html` filename to its live `.html` and chapter entry."""
    raw = str(ref or "").strip()
    if not raw:
        return fallback, None
    # Preserve non-chapter relative pages (research/, ecosystem/, docs/, external URLs)
    if raw.startswith(("research/", "ecosystem/", "docs/", "../", "http://", "https://", "#")):
        return raw, None
    frag = ""
    base = raw
    if "#" in base:
        base, frag = base.split("#", 1)
        frag = f"#{frag}"
    route_to_html, html_to_ch = _chapter_route_index(manifest)
    if not route_to_html:
        return f"{base}{frag}", None

    def _hit(key: str) -> tuple[str, dict | None] | None:
        resolved = route_to_html.get(key) or route_to_html.get(key.lower())
        if resolved:
            return f"{resolved}{frag}", html_to_ch.get(resolved)
        return None

    direct = _hit(base)
    if direct:
        return direct
    if base.endswith((".html", ".md")):
        stem = Path(base).stem
        by_stem = _hit(stem)
        if by_stem:
            return by_stem
        if stem == "00_overview":
            h = _hit("overview")
            if h:
                return h
        elif stem.startswith("00a_"):
            h = _hit("quickstart")
            if h:
                return h
        m_pref = re.match(r"^(\d{2}[a-z]?)_", stem, re.I)
        if m_pref:
            pref = m_pref.group(1).lower()
            for cand in (f"ch{pref}", f"ch{pref.lstrip('0') or '0'}"):
                h = _hit(cand)
                if h:
                    return h

    if fallback in html_to_ch:
        return f"{fallback}{frag}", html_to_ch[fallback]
    if base in html_to_ch:
        return f"{base}{frag}", html_to_ch[base]
    first_html = next(iter(html_to_ch.keys()), fallback)
    return f"{first_html}{frag}", html_to_ch.get(first_html)


def resolve_chapter_html(
    manifest: dict | None,
    ref: str,
    *,
    fallback: str = "00_overview.html",
) -> str:
    """Resolve a chapter id / legacy id / `.html` filename to the live manifest `.html` route."""
    return resolve_chapter_route(manifest, ref, fallback=fallback)[0]


def _rewrite_js_chapter_links(js_text: str, manifest: dict | None) -> str:
    """Dynamically remap quoted chapter `.html` routes in JS bundles via manifest (v3 & v4 safe)."""
    if not isinstance(manifest, dict) or not js_text:
        return js_text
    _, html_to_ch = _chapter_route_index(manifest)
    if not html_to_ch:
        return js_text

    def _repl(match: re.Match) -> str:
        raw_html = match.group(1)
        if raw_html in html_to_ch:
            return match.group(0)
        resolved = resolve_chapter_html(manifest, raw_html, fallback=raw_html)
        return f'"{resolved}"'

    return _JS_CHAPTER_HTML_LITERAL_RE.sub(_repl, js_text)


def _probe_image_dimensions(
    src_clean: str,
    *,
    root: Path = ROOT,
    img_tag: str = "",
) -> tuple[int, int] | None:
    """Probe natural pixel dimensions `(width, height)` for local PNG/JPEG/WebP figures."""
    rel = str(src_clean or "").strip().replace("\\", "/")
    candidates: list[Path] = []
    if rel:
        stripped = rel.lstrip("/")
        while stripped.startswith("../"):
            stripped = stripped[3:]
        while stripped.startswith("./"):
            stripped = stripped[2:]
        candidates.append((root / stripped).resolve())
        candidates.append((root / "site" / rel).resolve())
        m_paper = _PAPER_FIG_PATH_RE.search(rel)
        if m_paper:
            paper_tail = rel[m_paper.start() :].lstrip("/")
            candidates.append((root / paper_tail).resolve())

    img_path: Path | None = None
    for cand in candidates:
        if cand.is_file():
            img_path = cand
            break

    if img_path is not None:
        try:
            with img_path.open("rb") as fh:
                head = fh.read(64)
                # PNG: 8-byte sig + IHDR chunk (width/height at bytes 16..24)
                if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                    w, h = struct.unpack(">II", head[16:24])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                # WebP: RIFF....WEBP
                if len(head) >= 30 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                    chunk = head[12:16]
                    if chunk == b"VP8X" and len(head) >= 30:
                        w = 1 + int.from_bytes(head[24:27], "little")
                        h = 1 + int.from_bytes(head[27:30], "little")
                        if w > 0 and h > 0:
                            return w, h
                    elif chunk == b"VP8 " and len(head) >= 30:
                        w = struct.unpack("<H", head[26:28])[0] & 0x3FFF
                        h = struct.unpack("<H", head[28:30])[0] & 0x3FFF
                        if w > 0 and h > 0:
                            return int(w), int(h)
                    elif chunk == b"VP8L" and len(head) >= 25:
                        bits = struct.unpack("<I", head[21:25])[0]
                        w = (bits & 0x3FFF) + 1
                        h = ((bits >> 14) & 0x3FFF) + 1
                        if w > 0 and h > 0:
                            return int(w), int(h)
                # JPEG: scan SOF markers
                if len(head) >= 2 and head[:2] == b"\xff\xd8":
                    fh.seek(2)
                    while True:
                        byte = fh.read(1)
                        if not byte:
                            break
                        if byte != b"\xff":
                            continue
                        marker = fh.read(1)
                        while marker == b"\xff":
                            marker = fh.read(1)
                        if not marker:
                            break
                        mval = marker[0]
                        if mval in (0xD8, 0xD9) or 0xD0 <= mval <= 0xD7:
                            continue
                        seg_len_b = fh.read(2)
                        if len(seg_len_b) < 2:
                            break
                        seg_len = struct.unpack(">H", seg_len_b)[0]
                        if seg_len < 2:
                            break
                        if mval in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                            sof = fh.read(5)
                            if len(sof) == 5:
                                h, w = struct.unpack(">HH", sof[1:5])
                                if w > 0 and h > 0:
                                    return int(w), int(h)
                            break
                        fh.seek(seg_len - 2, os.SEEK_CUR)
        except OSError:
            pass
        try:
            from PIL import Image

            with Image.open(img_path) as im:
                w, h = im.size
                if w > 0 and h > 0:
                    return int(w), int(h)
        except Exception:
            pass

    if img_tag:
        wm = _IMG_WIDTH_ATTR_RE.search(img_tag)
        hm = _IMG_HEIGHT_ATTR_RE.search(img_tag)
        if wm and hm:
            try:
                w = int(float(wm.group(2)))
                h = int(float(hm.group(2)))
                if w > 0 and h > 0:
                    return w, h
            except ValueError:
                pass
    return None


def _resolve_en_counterpart_rel(
    rel_html: str,
    en_src_path: Path | None,
    *,
    depth: int = 0,
) -> str:
    """Return EN peer link when EN source exists, else degrade cleanly to site_en/index.html (zero 404)."""
    en_root_prefix = f"{'../' * (depth + 1)}site_en/"
    if en_src_path is not None and en_src_path.is_file():
        return f"{en_root_prefix}{rel_html.lstrip('/')}"
    return f"{en_root_prefix}index.html"


def _append_img_classes(img_tag: str, extra_classes: Sequence[str]) -> str:
    """Append CSS classes onto an `<img ...>` tag without duplicating attributes or class tokens."""
    extras = [c.strip() for c in extra_classes if c and c.strip()]
    if not extras:
        return img_tag
    m_cls = _IMG_CLASS_ATTR_RE.search(img_tag)
    if m_cls:
        existing = m_cls.group(2).split()
        merged = list(existing)
        for c in extras:
            if c not in merged:
                merged.append(c)
        quote_ch = m_cls.group(1)
        return (
            img_tag[: m_cls.start()]
            + f'class={quote_ch}{" ".join(merged)}{quote_ch}'
            + img_tag[m_cls.end() :]
        )
    return re.sub(r"<img\b", f'<img class="{" ".join(extras)}"', img_tag, count=1, flags=re.I)


def build_site_tracks_payload(manifest: dict, *, english: bool = False) -> dict[str, dict]:
    """Build dynamic `window.OMNI_SITE_TRACKS` compatible with site.js for v2 (3-vol), v3 (9-vol) & v4 (12-vol)."""
    chapters = authored_chapters(manifest)
    all_htmls = [chapter_site_html(ch) for ch in chapters]
    vol_map = _active_volumes_map(manifest)

    if _is_multi_volume_active(manifest):
        def _dedup(seq: Sequence[str]) -> list[str]:
            seen: set[str] = set()
            out: list[str] = []
            for item in seq:
                if item and item not in seen:
                    seen.add(item)
                    out.append(item)
            return out

        def _vol_chapters_matching(
            preferred_keys: Sequence[str],
            slug_tokens: Sequence[str],
        ) -> list[str]:
            matched_cids: list[str] = []
            for pk in preferred_keys:
                spec = vol_map.get(pk)
                if isinstance(spec, dict):
                    matched_cids.extend(str(c) for c in (spec.get("chapters") or []))
            if not matched_cids:
                for vkey, spec in vol_map.items():
                    if not isinstance(spec, dict):
                        continue
                    hay = f"{vkey} {spec.get('slug', '')} {spec.get('title_en', '')} {spec.get('title_zh', '')}".lower()
                    if any(tok in hay for tok in slug_tokens):
                        matched_cids.extend(str(c) for c in (spec.get("chapters") or []))
            return _dedup(
                [resolve_chapter_html(manifest, cid, fallback="") for cid in matched_cids]
            )

        vol0_chs = _vol_chapters_matching(("vol0_beginner_ramp",), ("vol0", "beginner", "ramp", "入门"))
        duplex_chs = _vol_chapters_matching(
            ("vol3_duplex_agent_serving",),
            ("duplex", "agent", "serving", "全双工", "智能体"),
        )
        zero_chs = vol0_chs or all_htmls[:4]
        llm_seed = _dedup(
            [
                resolve_chapter_html(manifest, cid, fallback="")
                for cid in ("ch00c", "ch06", "ch07")
            ]
        )
        llm_chs = _dedup([*llm_seed, *duplex_chs])
        if not llm_chs:
            llm_chs = all_htmls[:8]
        lead_chs = _dedup(
            [
                resolve_chapter_html(manifest, cid, fallback="")
                for cid in ("quickstart", "ch24", "ch27", "ch28", "ch31")
            ]
        )
        lead_chs.append("ecosystem.html")
        vol_count = len(vol_map) or 9
        raw_tracks = {
            "zero_ramp": {
                "id": "zero_ramp",
                "labelZh": "零基础入门 · 3.5 小时通关",
                "shortZh": "零基础",
                "labelEn": "Zero-Prerequisite Ramp · 3.5 h",
                "shortEn": "Zero-Ramp",
                "chapters": zero_chs,
                "isFull": False,
            },
            "llm_builder": {
                "id": "llm_builder",
                "labelZh": "LLM / 后端老兵 · 3 天搭语音助手",
                "shortZh": "Agent",
                "labelEn": "LLM / Backend Builder · 3 Days",
                "shortEn": "Builder",
                "chapters": llm_chs,
                "isFull": False,
            },
            "tech_lead": {
                "id": "tech_lead",
                "labelZh": "技术负责人 / 业务落地 · 2 天见效",
                "shortZh": "选型落地",
                "labelEn": "Tech Lead & Production · 2 Days",
                "shortEn": "Tech Lead",
                "chapters": lead_chs,
                "isFull": False,
            },
            "full_research": {
                "id": "full_research",
                "labelZh": f"全量研究路线（全书 {vol_count} 卷）",
                "shortZh": "全量",
                "labelEn": f"Full Research Edition (All {vol_count} Vols)",
                "shortEn": "Full",
                "chapters": all_htmls,
                "isFull": True,
            },
        }
    else:
        weekend_chs = [
            chapter_site_html(ch)
            for ch in chapters
            if "weekend" in CHAPTER_TRACK_TAGS.get(str(ch["id"]), "").split()
        ]
        agent_chs = [
            chapter_site_html(ch)
            for ch in chapters
            if "agent" in CHAPTER_TRACK_TAGS.get(str(ch["id"]), "").split()
        ]
        raw_tracks = {
            "weekend": {
                "id": "weekend",
                "labelZh": "周末速览",
                "shortZh": "速览",
                "labelEn": "Weekend Fast Track",
                "shortEn": "Fast",
                "chapters": weekend_chs,
                "isFull": False,
            },
            "agent": {
                "id": "agent",
                "labelZh": "Voice Agent 实战",
                "shortZh": "Agent",
                "labelEn": "Voice Agent Track",
                "shortEn": "Agent",
                "chapters": agent_chs,
                "isFull": False,
            },
            "research": {
                "id": "research",
                "labelZh": "算法深研全本",
                "shortZh": "深研",
                "labelEn": "Full Research Track",
                "shortEn": "Deep",
                "chapters": all_htmls,
                "isFull": True,
            },
        }

    if english:
        en_tracks: dict[str, dict] = {}
        for tid, item in raw_tracks.items():
            en_tracks[tid] = {
                "id": item["id"],
                "labelZh": item["labelEn"],
                "shortZh": item["shortEn"],
                "labelEn": item["labelEn"],
                "shortEn": item["shortEn"],
                "chapters": item["chapters"],
                "isFull": item["isFull"],
            }
        return en_tracks
    return raw_tracks


def _v3_chapter_track_tags_map(manifest: dict) -> dict[str, str]:
    """Derive space-separated sidebar data-tracks tokens per chapter HTML from v3 tracks payload."""
    tracks_payload = build_site_tracks_payload(manifest, english=False)
    by_html: dict[str, list[str]] = {}
    for track_id, spec in tracks_payload.items():
        for html_name in (spec.get("chapters") or []):
            key = str(html_name)
            tags = by_html.setdefault(key, [])
            if track_id not in tags:
                tags.append(track_id)
    return {html_name: " ".join(tags) for html_name, tags in by_html.items()}


def write_site_runtime_data_js(
    assets_dir: Path,
    manifest: dict,
    *,
    english: bool = False,
    root: Path = ROOT,
) -> Path:
    """Write assets/site_runtime_data.js exposing OMNI_SITE_TRACKS, OMNI_CHAPTER_TITLES, OMNI_COUNTS_SSOT & OMNI_PDF_MANIFEST."""
    tracks = build_site_tracks_payload(manifest, english=english)
    chapter_titles: dict[str, dict[str, str]] = {}
    for ch in authored_chapters(manifest):
        html_name = chapter_site_html(ch)
        if english:
            en_title = str(_strip_cjk_runtime(ch.get("title_en") or html_name)).strip() or html_name
            chapter_titles[html_name] = {"zh": en_title, "en": en_title}
        else:
            zh_title = str(ch.get("title_zh") or ch.get("title_en") or html_name).strip() or html_name
            en_title = str(ch.get("title_en") or zh_title).strip() or zh_title
            chapter_titles[html_name] = {"zh": zh_title, "en": en_title}
    counts_raw = load_counts_ssot(root=root)
    counts_payload = dict(counts_raw) if isinstance(counts_raw, dict) else {}
    counts_payload["flat"] = build_ssot_count_map(counts_raw, manifest=manifest)
    pdf_raw = load_pdf_manifest(root=root)
    pdf_payload = dict(pdf_raw) if isinstance(pdf_raw, dict) else {}
    delivery_mode = pdf_delivery_mode(manifest)
    if delivery_mode == "release-manifest":
        pdf_payload["mode"] = "release-manifest"
    else:
        pdf_payload.setdefault("mode", delivery_mode)
    if is_v3_or_v4_active(manifest) and delivery_mode == "release-manifest":
        lang_code = "en" if english else "zh"
        existing_vols = [v for v in (pdf_payload.get("volumes") or []) if isinstance(v, dict)]
        covered = {
            str(v.get("volume") or "")
            for v in existing_vols
            if str(v.get("lang") or "").lower() == lang_code and v.get("role") != "compat_default"
        }
        v3_cfg = active_architecture(manifest)
        release_tag = (
            str(
                (v3_cfg.get("pdf_release_tag") if isinstance(v3_cfg, dict) else None)
                or manifest.get("pdf_release_tag")
                or "v3.0.0"
            ).strip()
            or "v3.0.0"
        )
        v3_vols = v3_cfg.get("pdf_volumes") or {}
        for vkey, vspec in v3_vols.items():
            if not isinstance(vspec, dict) or vkey in covered:
                continue
            slug = str(vspec.get("slug") or vkey).strip()
            stem = "omni-lm-tutorial-en" if english else "omni-lm-tutorial"
            fname = f"{stem}-{slug}.pdf"
            vtitle = str(vspec.get("title_en" if english else "title_zh") or vkey)
            existing_vols.append(
                {
                    "id": f"{lang_code}-{slug}",
                    "file": fname,
                    "path": f"dist/{fname}",
                    "lang": lang_code,
                    "volume": vkey,
                    "slug": slug,
                    "role": "volume",
                    "title": vtitle,
                    "release_url": f"{DEFAULT_RELEASES_URL}/download/{release_tag}/{fname}",
                }
            )
        pdf_payload["volumes"] = existing_vols
        pdf_payload["count"] = len(existing_vols)
    if english:
        counts_payload = _strip_cjk_runtime(counts_payload)  # type: ignore[assignment]
        sanitized_vols = []
        for vol in pdf_payload.get("volumes") or []:
            if not isinstance(vol, dict):
                continue
            vcopy = dict(vol)
            if str(vcopy.get("lang") or "").lower() != "en":
                vcopy["title"] = f"{vcopy.get('volume', 'volume')} ({vcopy.get('file', 'PDF')})"
            else:
                vcopy["title"] = _strip_cjk_runtime(vcopy.get("title") or "")
            sanitized_vols.append(_strip_cjk_runtime(vcopy))
        pdf_payload = _strip_cjk_runtime(pdf_payload)  # type: ignore[assignment]
        if sanitized_vols:
            pdf_payload["volumes"] = sanitized_vols

    def _dump_safe(obj: object) -> str:
        raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return site_data_bundle._escape_js_json_text(raw)

    js_lines = [
        "/* Auto-generated site runtime metadata (tracks, chapter titles, counts SSOT, PDF manifest); DO NOT EDIT */",
        f"window.OMNI_SITE_TRACKS = {_dump_safe(tracks)};",
        f"window.OMNI_CHAPTER_TITLES = {_dump_safe(chapter_titles)};",
        f"window.OMNI_COUNTS_SSOT = {_dump_safe(counts_payload)};",
        f"window.OMNI_PDF_MANIFEST = {_dump_safe(pdf_payload)};",
        "",
    ]
    js_text = "\n".join(js_lines)
    if english and _CJK_STRIP_RUNTIME_RE.search(js_text):
        raise ValueError("Stray CJK character detected in English site_runtime_data.js")
    out_path = assets_dir / "site_runtime_data.js"
    out_path.write_text(js_text, encoding="utf-8")
    return out_path


def _render_pdf_download_link(
    manifest: dict,
    *,
    prefix: str,
    english: bool = False,
    root: Path = ROOT,
) -> str:
    """Render breadcrumb PDF download link(s) according to manifest_utils.pdf_delivery_mode()."""
    mode = pdf_delivery_mode(manifest)
    if mode == "release-manifest":
        pdf_meta = load_pdf_manifest(root=root)
        release_url = str(
            pdf_meta.get("release_url")
            or pdf_meta.get("releases_url")
            or DEFAULT_RELEASES_URL
        ).strip()
        if not release_url.startswith(("https://", "http://")):
            release_url = DEFAULT_RELEASES_URL
        manifest_href = f"{prefix}../dist/PDF_MANIFEST.json"
        if english:
            return (
                f'<a href="{escape(release_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                f"Download Releases PDF</a>\n"
                f'        <a href="{escape(manifest_href, quote=True)}">PDF Manifest</a>'
            )
        return (
            f'<a href="{escape(release_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f"下载 Releases PDF</a>\n"
            f'        <a href="{escape(manifest_href, quote=True)}">PDF 验签清单</a>'
        )
    if english:
        pdf_name = str(manifest.get("pdf_filename_en") or "omni-lm-tutorial-en.pdf")
        return f'<a href="{escape(prefix + "../dist/" + pdf_name, quote=True)}">Download PDF (EN)</a>'
    pdf_name = str(manifest.get("pdf_filename_zh") or "omni-lm-tutorial.pdf")
    return f'<a href="{escape(prefix + "../dist/" + pdf_name, quote=True)}">下载合订本 PDF</a>'


def _extract_md_title(md_text: str, fallback: str) -> str:
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return re.sub(r"[`*]+", "", s[2:]).strip() or fallback
    return fallback


def _collect_v3_extra_pages(
    manifest: dict,
    *,
    english: bool = False,
    root: Path = ROOT,
) -> list[dict]:
    """Collect authored ecosystem/*.md and docs/extensions/*.md pages declared in active architecture."""
    arch = active_architecture(manifest)
    pages: list[dict] = []
    seen_out: set[str] = set()
    eco_specs: list[str] = [
        x for x in (arch.get("ecosystem_pages") or []) if isinstance(x, str) and x.strip()
    ]
    if is_v3_or_v4_active(manifest):
        eco_dir = Path(root) / "ecosystem"
        if eco_dir.is_dir():
            for md_p in sorted(eco_dir.glob("*.md")):
                if md_p.name.endswith("_EN.md"):
                    continue
                rel_p = f"ecosystem/{md_p.name}"
                if rel_p not in eco_specs:
                    eco_specs.append(rel_p)
    ext_specs: list[str] = [
        x for x in (arch.get("extension_pages") or []) if isinstance(x, str) and x.strip()
    ]
    for raw_list, section_kind in ((eco_specs, "ecosystem"), (ext_specs, "extensions")):
        for rel_spec in raw_list:
            if not isinstance(rel_spec, str) or not rel_spec.strip():
                continue
            rel_norm = rel_spec.replace("\\", "/").lstrip("/")
            if not rel_norm.endswith(".md"):
                continue
            zh_path = Path(root) / rel_norm
            if english:
                en_rel = rel_norm[:-3] + "_EN.md"
                en_path = Path(root) / en_rel
                src_path = en_path if en_path.is_file() else zh_path
            else:
                src_path = zh_path
            if not src_path.is_file():
                continue
            out_rel_html = rel_norm[:-3] + ".html"
            if out_rel_html in seen_out:
                continue
            seen_out.add(out_rel_html)
            rel_dir = str(Path(out_rel_html).parent.as_posix())
            if rel_dir == ".":
                rel_dir = ""
            depth = out_rel_html.count("/")
            pages.append(
                {
                    "section": section_kind,
                    "src_path": src_path,
                    "out_rel_html": out_rel_html,
                    "rel_dir": rel_dir,
                    "depth": depth,
                    "title": _extract_md_title(src_path.read_text(encoding="utf-8"), Path(out_rel_html).stem),
                }
            )
    return pages


def _append_lang_en_url(url_without_frag: str) -> str:
    if re.search(r"(?:^|[?&])lang=", url_without_frag, re.I):
        return url_without_frag
    sep = "&" if "?" in url_without_frag else "?"
    return f"{url_without_frag}{sep}lang=en"


def _render_retired_lab_redirects_section(
    manifest: dict,
    *,
    english: bool = False,
) -> str:
    """Render a collapsed disclosure listing retired_lab_redirects without inflating active tool counts."""
    redirects = retired_lab_redirects(manifest)
    if not redirects:
        return ""
    rows: list[str] = []
    for old_name in sorted(redirects.keys()):
        spec = redirects[old_name]
        if not isinstance(spec, dict):
            continue
        target = str(spec.get("default_target") or "").strip()
        if not target:
            continue
        href = f"../assets/readme/lab/{target}"
        if english:
            href = _append_lang_en_url(href)
        note = str(spec.get("note") or "").strip()
        preserve = ", ".join(str(p) for p in (spec.get("preserve_params") or []) if str(p).strip())
        if english:
            detail_parts = [f"Redirects to <code>{escape(target)}</code>"]
            if preserve:
                detail_parts.append(f"preserves <code>{escape(preserve)}</code>")
            if note:
                detail_parts.append(escape(_strip_cjk_runtime(note)))  # type: ignore[arg-type]
            rows.append(
                f'<li><code>{escape(old_name)}</code> → '
                f'<a href="{escape(href, quote=True)}">{escape(target)}</a> '
                f'<span>({"; ".join(detail_parts)})</span></li>'
            )
        else:
            detail_parts = [f"自动跳转至 <code>{escape(target)}</code>"]
            if preserve:
                detail_parts.append(f"透传参数 <code>{escape(preserve)}</code>")
            if note:
                detail_parts.append(escape(note))
            rows.append(
                f'<li><code>{escape(old_name)}</code> → '
                f'<a href="{escape(href, quote=True)}">{escape(target)}</a> '
                f'<span>（{"；".join(detail_parts)}）</span></li>'
            )
    if not rows:
        return ""
    if english:
        summary = f"Retired &amp; Consolidated Simulator Redirects ({len(rows)} legacy URLs, excluded from active tool count)"
        intro = "Legacy bookmark URLs below forward automatically in 1 hop to their consolidated labs while preserving query parameters:"
    else:
        summary = f"退役与合并微模拟器重定向说明（共 {len(rows)} 个兼容入口，不计入活跃工具总数）"
        intro = "以下旧版书签链接在合并进综合实验室后保留 1-hop 自动重定向并透传查询参数："
    return (
        f'<details class="tutorial-disclosure labs-redirects-box" data-retired-redirects="{len(rows)}">'
        f"<summary>{summary}</summary>"
        f"<p>{intro}</p>"
        f'<ul class="labs-redirects-list">{"".join(rows)}</ul>'
        f"</details>"
    )

SRC = ROOT / "chapters"
RESEARCH_SRC = ROOT / "codes" / "chapters" / "ch00" / "research"
OUT = ROOT / "site"
INLINE_LAYOUT_PATH = ROOT / "scripts" / "inline_layout.js"
COURSE_HOME_ROOT = ROOT / "scripts" / "course_home"
COURSE_HOME_FILES = ("index.html", "home.css", "home.js")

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
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
html:has(:target) { scroll-behavior: auto; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16px/1.72 system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
}
.skip-link {
  position: absolute; left: -9999px; top: auto; width: 1px; height: 1px; overflow: hidden;
}
.skip-link:focus {
  position: fixed; left: 12px; top: 10px; width: auto; height: auto; overflow: visible;
  z-index: 1000; padding: .48rem .9rem; border-radius: 999px;
  background: var(--accent); color: #fff; font-weight: 700; font-size: .88rem;
  text-decoration: none; box-shadow: 0 4px 14px rgba(0,0,0,.18);
  outline: 2.5px solid var(--accent-warm); outline-offset: 2px;
}
.layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); min-height: 100vh; }
.sidebar, .main { min-width: 0; max-width: 100%; }
.sidebar {
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  background: var(--panel-soft); border-right: 1px solid var(--line);
  padding: 1.2rem 1rem 2rem; font-size: .9rem;
}
.sidebar-drawer { display: block; }
.sidebar-toggle { display: none; }
.sidebar-toggle:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
.content { min-width: 0; max-width: 100%; }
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
.brand:focus-visible,
.nav-list a:focus-visible,
.lang-pill a:focus-visible,
.breadcrumb a:focus-visible,
.main a:focus-visible { outline: 2.5px solid #B24C2A; outline-offset: 2px; border-radius: 3px; }
.nav-planned { display: block; padding: .22rem .48rem; color: #8A8378; font-size: .84rem; }
.toc-sub { list-style: none; padding-left: .8rem; margin: .2rem 0 .45rem; border-left: 2px solid var(--line); }
.toc-sub a { font-size: .82rem; color: var(--muted); padding: .16rem .4rem; }
.main { max-width: 900px; width: 100%; margin: 0 auto; padding: 1.8rem clamp(1.2rem, 3.2vw, 2.8rem) 3.6rem; background: var(--panel); border-left: 1px solid var(--line); border-right: 1px solid var(--line); }
body.course-page .main { max-width: none; padding: 0; background: var(--bg); border-left: none; border-right: none; }
body.course-page #main-content {
  max-width: 900px; width: min(100% - 32px, 900px); margin: 2rem auto 0;
  padding: 1.8rem clamp(1.2rem, 3.2vw, 2.8rem) 2.4rem;
  background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
}
body.course-page .footer-meta {
  max-width: 900px; width: min(100% - 32px, 900px); margin: 1.4rem auto 2.6rem;
  padding: .85rem .25rem 0;
}
.breadcrumb { font-size: .86rem; color: var(--muted); padding-bottom: .8rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }
.breadcrumb a { color: var(--accent); text-decoration: none; }
.lang-pill { display: inline-flex; gap: .38rem; align-items: center; }
.lang-pill a { padding: .12rem .48rem; border: 1px solid var(--line); border-radius: 999px; background: var(--panel-soft); font-size: .82rem; }
.lang-pill a:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
h1, h2, h3, h4, .equation-anchor, .book-figure, #main-content, a[id^="e"] { scroll-margin-top: 72px; }
#main-content:focus { outline: none; }
h1 { font-size: clamp(1.65rem, 3vw, 2.15rem); line-height: 1.22; margin: 0 0 1rem; color: #121518; }
h2 { font-size: 1.38rem; margin: 2.1rem 0 .75rem; padding-bottom: .32rem; border-bottom: 1.5px solid var(--line); color: #16191D; }
h3 { font-size: 1.14rem; margin: 1.55rem 0 .55rem; color: #1E2329; }
h4 { font-size: 1.02rem; margin: 1.2rem 0 .4rem; color: #2D333B; }
p { margin: .78rem 0; }
p, li, blockquote { overflow-wrap: break-word; min-width: 0; }
a { color: var(--accent); text-underline-offset: .2em; }
a.eq-ref, a.fig-ref { text-decoration: none; border-bottom: 1px dashed rgba(31, 90, 146, .48); white-space: nowrap; }
a.eq-ref:hover, a.fig-ref:hover { border-bottom-style: solid; color: var(--accent-warm); }
a[href^="#e"], a[href*="-eq-"], a[href^="#eq-"] { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
span.equation-anchor { display: block; }
.equation-anchor { max-width: 100%; min-width: 0; }
.equation-anchor:target, .book-figure:target { background: #FDF7EC; border-radius: 6px; outline: 2px solid #D9B78E; outline-offset: 4px; }
blockquote { margin: 1rem 0; padding: .75rem 1rem; background: #F5F7F5; border-left: 3.5px solid var(--ok); border-radius: .32rem; color: #262A30; }
blockquote p { margin: .35rem 0; }
pre { background: var(--code-bg); border: 1px solid var(--line); border-radius: .42rem; padding: .85rem 1rem; overflow-x: auto; max-width: 100%; min-width: 0; font-size: .88rem; line-height: 1.5; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .9em; background: var(--code-bg); padding: .1rem .32rem; border-radius: .24rem; overflow-wrap: anywhere; }
code.tutorial-ex-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
.table-wrap td code, .table-wrap th code { overflow-wrap: normal; word-break: keep-all; }
pre code { background: none; padding: 0; overflow-wrap: normal; }
.table-wrap { overflow-x: auto; max-width: 100%; margin: 1rem 0 1.2rem; -webkit-overflow-scrolling: touch; }
.table-wrap:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
table { width: 100%; border-collapse: collapse; margin: 1rem 0 1.2rem; font-size: .92rem; border-top: 1.5px solid #2A2E34; border-bottom: 1.5px solid #2A2E34; }
.table-wrap > table { margin: 0; }
th, td { padding: .48rem .6rem; border-bottom: 1px solid #E4DFD4; text-align: left; vertical-align: top; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; white-space: normal; word-break: keep-all; overflow-wrap: normal; }
img { max-width: 100%; height: auto; display: block; margin: 1rem auto; border: 1px solid var(--line); border-radius: .35rem; background: #fff; }
.book-figure {
  margin: 1.25rem 0 1.4rem; padding: .65rem .75rem .75rem;
  background: var(--panel-soft); border: 1px solid var(--line); border-radius: .45rem;
  text-align: center;
}
.book-figure .figure-original { display: block; text-decoration: none; }
.book-figure img { margin: 0 auto; border: none; border-radius: .28rem; }
.book-figure figcaption { margin-top: .55rem; font-size: .88rem; line-height: 1.5; color: var(--muted); text-align: left; }
audio { max-width: 100%; display: block; }
.audio-sample {
  display: block; width: min(100%, 480px); max-width: 480px; height: 36px;
  margin: .42rem 0 .65rem; border-radius: 8px;
}
.audio-sample:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
td .audio-sample { width: 260px; min-width: 240px; max-width: 100%; height: 34px; margin: .35rem 0 .12rem; }
.pager { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-top: 2.5rem; padding-top: 1.1rem; border-top: 1px solid var(--line); font-size: .94rem; }
.pager a { text-decoration: none; font-weight: 600; }
.footer-meta { margin-top: 1.8rem; font-size: .82rem; color: var(--muted); border-top: 1px dashed var(--line); padding-top: .8rem; }
mjx-container[jax="SVG"][display="true"],
mjx-container[display="true"] {
  display: flex !important;
  justify-content: safe center;
  overflow-x: auto;
  overflow-y: hidden;
  max-width: 100%;
  min-width: 0 !important;
  padding: 4px 2px;
  -webkit-overflow-scrolling: touch;
}
mjx-container[display="true"] > svg {
  flex: 0 0 auto;
  max-width: none;
}
@media screen {
  .equation-anchor[data-stacked-tag] mjx-container[display="true"] > svg {
    min-width: 0 !important;
  }
  .equation-anchor[data-stacked-tag] svg[data-labels="true"] { visibility: hidden; }
  .equation-anchor[data-stacked-tag]::after {
    display: block;
    text-align: right;
    content: attr(data-stacked-tag);
    margin-top: -.5em;
    font-variant-numeric: tabular-nums;
  }
}
mjx-container[display="true"].math-scrollable {
  justify-content: flex-start;
  padding: 4px 2px 9px;
  border-radius: 4px;
  box-shadow: inset -12px 0 10px -10px rgba(31, 90, 146, .30);
}
@supports (-moz-appearance: none) {
  mjx-container[display="true"].math-scrollable {
    scrollbar-width: thin;
    scrollbar-color: rgba(31, 90, 146, .48) rgba(221, 215, 203, .55);
  }
}
mjx-container[display="true"].math-scrollable.math-scrolled-end {
  box-shadow: inset 12px 0 10px -10px rgba(31, 90, 146, .24);
}
mjx-container[display="true"].math-scrollable:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar {
  height: 6px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-track {
  background: rgba(221, 215, 203, .55);
  border-radius: 999px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-thumb {
  background: rgba(31, 90, 146, .48);
  border-radius: 999px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-thumb:hover {
  background: rgba(31, 90, 146, .72);
}
mjx-container:not([display="true"]) {
  max-width: 100%;
}
mjx-container:not([display="true"]) > svg {
  max-width: 100%;
  height: auto;
}
mjx-assistive-mml {
  width: 1px !important;
  height: 1px !important;
  overflow: hidden !important;
  max-width: 1px !important;
}
.tutorial-math-tail { display: inline-block; white-space: nowrap; overflow-wrap: normal; vertical-align: baseline; overflow: visible; }
.tutorial-math-tail mjx-assistive-mml { max-width: 1px !important; min-width: 0 !important; white-space: normal; }
.tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .92em; color: var(--accent-warm); }
a .tutorial-exercise-id { color: inherit; }
h3.tutorial-worked-heading { background: var(--panel-soft); border-top: 1.5px solid var(--ok); border-bottom: 1px solid #E2DDD2; border-left: 3.5px solid var(--ok); color: #1A574B; padding: .38rem .75rem; border-radius: 3px; }
h3.tutorial-exercise-heading, h4.tutorial-exercise-heading { background: #F5F2EB; border-top: 1.5px solid var(--accent); border-bottom: 1px solid var(--line); border-left: 4px solid var(--accent); color: #14171A; padding: .42rem .8rem; border-radius: 3px; margin-top: 1.55rem; }
p.tutorial-exercise-lead { background: #F5F2EB; border-top: 1.5px solid var(--accent); border-bottom: 1px solid var(--line); border-left: 4px solid var(--accent); padding: .5rem .8rem; border-radius: 3px; }
.tutorial-exercise-card { background: var(--panel-soft); border: 1px solid #E0DBD0; border-left: 3.5px solid var(--accent); border-radius: 4px; padding: .6rem .85rem; }
.tutorial-exercise-card > :first-child { margin-top: 0; }
.tutorial-exercise-card > :last-child { margin-bottom: 0; }
.tutorial-problem-box { margin: .55rem 0 .75rem; padding: .55rem .9rem; border-left: 3px solid var(--accent); background: #F7FAFC; border-radius: 0 4px 4px 0; }
.tutorial-problem-box > :first-child { margin-top: 0; }
.tutorial-problem-box > :last-child { margin-bottom: 0; }
p.tutorial-problem-lead { border-left: 2.5px solid var(--accent); padding-left: .65rem; }
p.tutorial-problem-lead > strong:first-child { color: var(--accent); }
.tutorial-problem-box > p.tutorial-problem-lead { border-left: none; padding-left: 0; background: none; }
.tutorial-solution-box { margin: .55rem 0 1.05rem; padding: .65rem .95rem; border-left: 3.5px solid var(--ok); background: #F3F7F5; border-radius: 0 4px 4px 0; }
.tutorial-solution-box > :first-child { margin-top: 0; }
.tutorial-solution-box > :last-child { margin-bottom: 0; }
p.tutorial-solution-lead { background: #F3F6F4; border-left: 3.5px solid var(--ok); padding: .45rem .75rem; border-radius: 0 4px 4px 0; }
p.tutorial-solution-lead > strong:first-child { color: #1D5E51; }
.tutorial-solution-box > p.tutorial-solution-lead { border-left: none; padding: 0; background: none; }
details.tutorial-disclosure,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) {
  margin: .62rem 0 .92rem;
  padding: .62rem .95rem;
  border: 1px solid var(--line);
  border-left: 3.5px solid var(--accent);
  border-radius: 0 5px 5px 0;
  background: var(--panel-soft);
  min-width: 0;
  max-width: 100%;
}
details.tutorial-disclosure > summary,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary {
  position: relative;
  display: block;
  margin: -.62rem -.95rem;
  padding: .54rem 2.3rem .54rem .95rem;
  list-style: none;
  cursor: pointer;
  font-weight: 650;
  line-height: 1.45;
  color: #184775;
  border-radius: 0 4px 4px 0;
  user-select: none;
  transition: background-color .14s ease, color .14s ease;
}
details.tutorial-disclosure > summary::-webkit-details-marker,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::-webkit-details-marker { display: none; }
details.tutorial-disclosure > summary::marker,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::marker { content: ""; }
details.tutorial-disclosure > summary::after,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::after {
  content: "▸";
  position: absolute;
  right: .85rem;
  top: 50%;
  transform: translateY(-50%);
  font-size: .92em;
  color: currentColor;
  opacity: .78;
  transition: transform .16s ease;
}
details.tutorial-disclosure[open] > summary,
.main details:not(.sidebar-drawer):not(.topnav-dropdown)[open] > summary {
  margin-bottom: .65rem;
  border-bottom: 1px solid rgba(28, 30, 33, .10);
  border-radius: 0 4px 0 0;
}
details.tutorial-disclosure[open] > summary::after,
.main details:not(.sidebar-drawer):not(.topnav-dropdown)[open] > summary::after {
  transform: translateY(-50%) rotate(90deg);
}
details.tutorial-disclosure > summary:hover,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary:hover { background: rgba(31, 90, 146, .06); }
details.tutorial-disclosure > summary:focus-visible,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary:focus-visible {
  outline: 2.5px solid var(--accent-warm);
  outline-offset: 2px;
}
details.tutorial-disclosure > summary + *,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary + * { margin-top: 0; }
details.tutorial-disclosure > :last-child,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > :last-child { margin-bottom: 0; }
details.tutorial-disclosure > p.tutorial-solution-lead,
details.tutorial-disclosure > p.tutorial-problem-lead,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > p.tutorial-solution-lead,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > p.tutorial-problem-lead { border-left: none; padding: 0; background: none; }
details.tutorial-hint,
.tutorial-hint-box {
  border-color: #E7D7B9;
  border-left-color: #B87324;
  background: #FDF8EE;
}
details.tutorial-hint > summary,
.tutorial-hint-box > summary { color: #7A4B0C; }
details.tutorial-hint > summary:hover,
.tutorial-hint-box > summary:hover { background: rgba(184, 115, 36, .09); }
details.tutorial-hint[open] > summary,
.tutorial-hint-box[open] > summary { border-bottom-color: rgba(184, 115, 36, .22); }
details.tutorial-solution,
details.tutorial-solution-box {
  border-color: #CFE0DA;
  border-left-color: var(--ok);
  background: #F3F7F5;
}
details.tutorial-solution > summary,
details.tutorial-solution-box > summary { color: #1D5E51; }
details.tutorial-solution > summary:hover,
details.tutorial-solution-box > summary:hover { background: rgba(35, 114, 99, .08); }
details.tutorial-solution[open] > summary,
details.tutorial-solution-box[open] > summary { border-bottom-color: rgba(35, 114, 99, .22); }
.tutorial-disclosure-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .5rem;
  margin: .85rem 0 1rem;
  padding: .48rem .72rem;
  background: var(--panel-soft);
  border: 1px solid var(--line);
  border-radius: 6px;
}
.tutorial-disclosure-btn {
  appearance: none;
  font: inherit;
  font-size: .84rem;
  font-weight: 600;
  line-height: 1.3;
  padding: .32rem .72rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--panel);
  color: var(--ink);
  cursor: pointer;
  transition: background-color .14s ease, border-color .14s ease, color .14s ease;
}
.tutorial-disclosure-btn:hover { background: #EDE8DD; border-color: #C9C1B2; }
.tutorial-disclosure-btn[data-kind="hint"] { border-color: #E3CFA8; color: #7A4B0C; background: #FDF8EE; }
.tutorial-disclosure-btn[data-kind="hint"]:hover,
.tutorial-disclosure-btn[data-kind="hint"][aria-pressed="true"] { background: #F6E9CE; border-color: #B87324; }
.tutorial-disclosure-btn[data-kind="solution"] { border-color: #C3D9D1; color: #1D5E51; background: #F3F7F5; }
.tutorial-disclosure-btn[data-kind="solution"]:hover,
.tutorial-disclosure-btn[data-kind="solution"][aria-pressed="true"] { background: #E1EFEA; border-color: var(--ok); }
.tutorial-disclosure-btn:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
@media print {
  .tutorial-disclosure-toolbar { display: none !important; }
  details.tutorial-disclosure,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) { break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
  details.tutorial-disclosure > summary,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary { break-after: avoid; page-break-after: avoid; }
  details.tutorial-disclosure > summary::after,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::after { display: none; }
}
@media (max-width: 920px) {
  .layout { grid-template-columns: minmax(0, 1fr); }
  .sidebar { position: static; height: auto; padding: .75rem 1rem; border-right: none; border-bottom: 1px solid var(--line); }
  .brand { margin-bottom: .15rem; font-size: .98rem; }
  .brand-sub { margin: 0 0 .5rem; font-size: .78rem; }
  .sidebar-toggle {
    display: flex; align-items: center; justify-content: space-between; gap: .5rem;
    width: 100%; padding: .52rem .75rem; border: 1px solid var(--line); border-radius: .42rem;
    background: var(--panel); color: var(--ink); font-weight: 650; font-size: .88rem;
    cursor: pointer; list-style: none; user-select: none;
  }
  .sidebar-toggle::-webkit-details-marker { display: none; }
  .sidebar-toggle::after { content: "▾"; font-size: .85em; color: var(--accent); transition: transform .15s ease; }
  .sidebar-drawer[open] > .sidebar-toggle::after { transform: rotate(180deg); }
  .sidebar-drawer[open] > .sidebar-nav { margin-top: .5rem; max-height: 65vh; overflow-y: auto; padding-right: .25rem; }
  .main { border: none; padding: 1.25rem 1rem 2.6rem; }
  .main, .content, #main-content, article, section, pre, .table-wrap, figure, details { min-width: 0; max-width: 100%; box-sizing: border-box; }
}

.page-col { min-width: 0; max-width: 100%; display: flex; flex-direction: column; }
.site-topbar {
  position: sticky; top: 0; z-index: 40;
  background: rgba(255, 255, 255, 0.96); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line, #DDD7CB);
  padding: 0.45rem 1rem; width: 100%; box-sizing: border-box;
}
.site-topnav {
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.45rem 0.7rem; flex-wrap: wrap; max-width: 1200px; margin: 0 auto;
}
.topnav-links, .topnav-actions {
  display: flex; align-items: center; gap: 0.32rem; flex-wrap: wrap; min-width: 0;
}
.topnav-link, .topnav-btn, .topnav-search-btn, .topnav-lang {
  display: inline-flex; align-items: center; gap: 0.3rem;
  padding: 0.3rem 0.58rem; border-radius: 7px; border: 1px solid transparent;
  font-size: 0.85rem; line-height: 1.25; color: var(--ink, #1C1E21);
  background: transparent; text-decoration: none; white-space: nowrap;
  cursor: pointer; font-family: inherit;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}
.topnav-link:hover, .topnav-btn:hover, .topnav-search-btn:hover, .topnav-lang:hover {
  background: var(--panel-soft, #FAF8F3); border-color: var(--line, #DDD7CB); color: var(--accent, #1F5A92);
}
.topnav-link[aria-current="page"], .topnav-menu-item[aria-current="page"] {
  background: var(--panel-soft, #FAF8F3); border-color: var(--accent, #1F5A92);
  color: var(--accent, #1F5A92); font-weight: 600;
}
.topnav-dropdown {
  position: relative; display: inline-block; margin: 0; padding: 0; border: 0; background: transparent;
}
.topnav-btn { list-style: none; font-weight: 500; }
.topnav-btn::-webkit-details-marker { display: none; }
.topnav-btn::marker { content: ""; }
.topnav-btn::after { content: "▾"; font-size: 0.72em; opacity: 0.72; margin-left: 0.1rem; }
.topnav-dropdown[open] > .topnav-btn {
  background: var(--panel-soft, #FAF8F3); border-color: var(--accent, #1F5A92); color: var(--accent, #1F5A92);
}
.topnav-menu {
  position: absolute; top: calc(100% + 6px); left: 0; z-index: 90;
  min-width: 280px; max-width: min(390px, calc(100vw - 24px));
  max-height: min(68vh, 440px); overflow-y: auto; padding: 0.38rem;
  border-radius: 10px; border: 1px solid var(--line, #DDD7CB);
  background: var(--panel, #FFFFFF); box-shadow: 0 12px 30px rgba(28, 30, 33, 0.12);
  display: flex; flex-direction: column; gap: 0.18rem;
}
.topnav-dropdown[data-topnav-menu="labs"] > .topnav-menu {
  left: auto; right: 0;
}
.topnav-menu-item {
  display: flex; align-items: baseline; gap: 0.5rem;
  padding: 0.42rem 0.55rem; border-radius: 7px; border: 1px solid transparent;
  font-size: 0.84rem; line-height: 1.32; color: var(--ink, #1C1E21); text-decoration: none;
}
.topnav-menu-item:hover { background: var(--panel-soft, #FAF8F3); color: var(--accent, #1F5A92); }
.topnav-badge {
  flex: 0 0 auto; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
  padding: 0.1rem 0.38rem; border-radius: 4px;
  background: rgba(31, 90, 146, 0.1); color: var(--accent, #1F5A92);
}
.topnav-badge--lab { background: rgba(184, 74, 46, 0.1); color: var(--accent-warm, #B84A2E); }
.topnav-item-title { min-width: 0; overflow-wrap: anywhere; }
.topnav-search-btn {
  border-color: var(--line, #DDD7CB); background: var(--panel-soft, #FAF8F3); color: var(--ink, #1C1E21);
}
.topnav-search-btn kbd {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.72rem;
  padding: 0.05rem 0.32rem; border-radius: 4px; border: 1px solid var(--line, #DDD7CB);
  background: var(--panel, #FFFFFF); color: var(--ink, #1C1E21);
}
.topnav-lang { border-color: var(--line, #DDD7CB); font-weight: 600; color: var(--accent, #1F5A92); }
.topnav-link:focus-visible, .topnav-btn:focus-visible, .topnav-search-btn:focus-visible,
.topnav-lang:focus-visible, .topnav-menu-item:focus-visible {
  outline: 2.5px solid var(--accent-warm, #B84A2E); outline-offset: 2px;
}
@media (max-width: 920px) {
  h1, h2, h3, h4, .equation-anchor, .book-figure, #main-content, a[id^="e"] { scroll-margin-top: 112px; }
  .site-topbar { flex-wrap: wrap; gap: 0.38rem; padding: 0.48rem 0.75rem; }
  .site-topnav { gap: 0.36rem; }
  .topnav-menu,
  .topnav-dropdown[data-topnav-menu="labs"] > .topnav-menu {
    position: fixed; left: 12px; right: 12px; top: auto; width: auto;
    max-width: calc(100vw - 24px); max-height: min(68vh, 440px); overflow-y: auto; z-index: 90;
  }
}
@media (max-width: 639px) {
  .topnav-search-btn kbd { display: none; }
  .topnav-link, .topnav-btn, .topnav-search-btn, .topnav-lang { padding: 0.28rem 0.46rem; font-size: 0.81rem; }
}
@media print {
  .site-topbar, .omni-search-backdrop { display: none !important; }
}

/* Offline Site Search Modal (zero-CDN, mobile-friendly, matches SITE_CSS tokens) */
html.omni-search-open,
html.omni-search-open body {
  overflow: hidden;
}

.omni-search-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: max(12px, 5vh) 10px 16px;
  background: rgba(15, 23, 42, 0.56);
  backdrop-filter: blur(4px);
  -webkit-backdrop-filter: blur(4px);
  box-sizing: border-box;
}

.omni-search-backdrop[hidden] {
  display: none !important;
}

.omni-search-dialog {
  width: min(720px, calc(100vw - 20px));
  max-height: min(82vh, 680px);
  display: flex;
  flex-direction: column;
  background: var(--card, var(--surface, #ffffff));
  color: var(--text, #0f172a);
  border: 1px solid var(--border, #dbe3ee);
  border-radius: 14px;
  box-shadow: 0 24px 64px rgba(15, 23, 42, 0.28);
  overflow: hidden;
  box-sizing: border-box;
}

.omni-search-header {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--border, #dbe3ee);
  flex-shrink: 0;
  background: var(--card, var(--surface, #ffffff));
}

.omni-search-input {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 16px; /* Prevents iOS Safari auto-zoom on focus */
  line-height: 1.4;
  padding: 8px 10px;
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 8px;
  background: var(--bg, #f8fafc);
  color: var(--text, #0f172a);
  outline: none;
  box-sizing: border-box;
}

.omni-search-input:focus {
  border-color: var(--accent, #2563eb);
  box-shadow: 0 0 0 3px var(--accent-soft, rgba(37, 99, 235, 0.16));
}

.omni-search-clear,
.omni-search-close {
  flex: 0 0 auto;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.2;
  color: var(--muted, #475569);
  background: var(--bg, #f1f5f9);
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 7px;
  cursor: pointer;
}

.omni-search-clear:hover,
.omni-search-close:hover {
  color: var(--text, #0f172a);
  border-color: var(--accent, #2563eb);
}

.omni-search-chips {
  display: flex;
  align-items: center;
  flex-wrap: nowrap;
  gap: 6px;
  padding: 8px 14px;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  border-bottom: 1px solid var(--border, #e2e8f0);
  flex-shrink: 0;
  scrollbar-width: thin;
}

.omni-search-chip {
  flex: 0 0 auto;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 500;
  line-height: 1.25;
  color: var(--muted, #475569);
  background: transparent;
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
}

.omni-search-chip:hover {
  border-color: var(--accent, #2563eb);
  color: var(--text, #0f172a);
}

.omni-search-chip.is-active {
  background: var(--accent, #2563eb);
  border-color: var(--accent, #2563eb);
  color: #ffffff;
}

.omni-search-status {
  padding: 6px 14px;
  font-size: 12px;
  color: var(--muted, #64748b);
  flex-shrink: 0;
  min-height: 18px;
}

.omni-search-results {
  flex: 1 1 auto;
  overflow-y: auto;
  overscroll-behavior: contain;
  padding: 4px 10px 12px;
  box-sizing: border-box;
}

.omni-search-item {
  display: block;
  padding: 10px 12px;
  margin-bottom: 6px;
  border: 1px solid transparent;
  border-radius: 10px;
  text-decoration: none;
  color: inherit;
  background: transparent;
  overflow-wrap: anywhere;
  word-break: break-word;
  transition: background-color 0.12s ease, border-color 0.12s ease;
}

.omni-search-item:hover,
.omni-search-item.is-active {
  background: var(--accent-soft, rgba(37, 99, 235, 0.08));
  border-color: var(--accent, rgba(37, 99, 235, 0.35));
}

.omni-search-meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 3px;
}

.omni-search-badge {
  display: inline-block;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.3;
  border-radius: 5px;
  color: var(--accent, #1d4ed8);
  background: var(--accent-soft, rgba(37, 99, 235, 0.12));
}

.omni-search-doc {
  font-size: 11px;
  color: var(--muted, #64748b);
}

.omni-search-title {
  font-size: 14px;
  font-weight: 600;
  line-height: 1.4;
  color: var(--text, #0f172a);
}

.omni-search-snippet {
  margin-top: 3px;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--muted, #475569);
}

.omni-search-mark {
  background: rgba(250, 204, 21, 0.42);
  color: inherit;
  border-radius: 2px;
  padding: 0 2px;
}

.omni-search-empty {
  padding: 18px 12px;
  text-align: center;
  color: var(--muted, #64748b);
  font-size: 13px;
}

.omni-search-hint {
  margin: 0 0 12px;
}

.omni-search-quick {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}

.omni-search-quick-btn {
  padding: 6px 12px;
  font-size: 12.5px;
  color: var(--text, #0f172a);
  background: var(--bg, #f1f5f9);
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 999px;
  cursor: pointer;
}

.omni-search-quick-btn:hover {
  border-color: var(--accent, #2563eb);
  color: var(--accent, #2563eb);
}

.omni-search-footer {
  padding: 8px 14px;
  font-size: 11.5px;
  color: var(--muted, #64748b);
  border-top: 1px solid var(--border, #e2e8f0);
  flex-shrink: 0;
  text-align: center;
}

@media (max-width: 640px) {
  .omni-search-backdrop {
    padding: 8px 6px 12px;
  }

  .omni-search-dialog {
    width: calc(100vw - 12px);
    max-height: 88vh;
    border-radius: 12px;
  }

  .omni-search-header {
    padding: 10px;
  }

  .omni-search-chips {
    padding: 6px 10px;
  }

  .omni-search-footer {
    display: none;
  }
}
"""

WEB_MATH_FIT_JS = """(function () {
  "use strict";
  const MIN_SCALE = 0.76;
  const TARGET_TAG_GAP_PX = 16;
  const MIN_TAG_GAP_PX = 14;
  let fitScheduled = false;
  let fitPrinting = false;

  function syncScrollHint(container) {
    const atEnd = container.scrollLeft + container.clientWidth >= container.scrollWidth - 2;
    container.classList.toggle("math-scrolled-end", atEnd && container.scrollLeft > 0);
  }

  function measureLabeledEquation(svg) {
    let worst = null;
    for (const lblSvg of svg.querySelectorAll('svg[data-labels="true"]')) {
      const parentG = lblSvg.parentElement;
      const tblSvg = parentG ? parentG.querySelector(':scope > svg[data-table="true"]') : null;
      if (!tblSvg) continue;
      const bodyRect = tblSvg.getBoundingClientRect();
      const labelRect = lblSvg.getBoundingClientRect();
      if (bodyRect.width <= 0 || labelRect.width <= 0) continue;
      const gap = labelRect.left - bodyRect.right;
      if (!worst || gap < worst.gap) {
        worst = {tblSvg, lblSvg, bodyRect, labelRect, gap};
      }
    }
    if (worst) return worst;
    for (const row of svg.querySelectorAll('g[data-mml-node="mlabeledtr"]')) {
      const cells = Array.from(row.children).filter(el => el.getAttribute("data-mml-node") === "mtd");
      const rects = cells.map(c => c.getBoundingClientRect()).filter(r => r.width > 0);
      if (rects.length < 2) continue;
      rects.sort((a, b) => a.left - b.left);
      const labelRect = rects[rects.length - 1];
      const bodyLeft = Math.min(...rects.slice(0, -1).map(r => r.left));
      const bodyRight = Math.max(...rects.slice(0, -1).map(r => r.right));
      const bodyRect = {left: bodyLeft, right: bodyRight, width: bodyRight - bodyLeft};
      const gap = labelRect.left - bodyRect.right;
      if (!worst || gap < worst.gap) {
        worst = {tblSvg: null, lblSvg: null, bodyRect, labelRect, gap};
      }
    }
    return worst;
  }

  function restoreLabeledViewBoxes(svg) {
    for (const tblSvg of svg.querySelectorAll('svg[data-table="true"]')) {
      if (tblSvg.dataset.origViewBox) {
        tblSvg.setAttribute("viewBox", tblSvg.dataset.origViewBox);
      }
    }
  }

  function nudgeLabeledTableLeft(tblSvg, outerRect, shiftPx) {
    if (!tblSvg || shiftPx <= 0 || outerRect.height <= 0) return false;
    const vbAttr = tblSvg.getAttribute("viewBox");
    if (!vbAttr) return false;
    const parts = vbAttr.trim().split(/[\\s,]+/).map(Number);
    if (parts.length !== 4 || parts.some(v => !Number.isFinite(v)) || parts[3] <= 0) return false;
    if (!tblSvg.dataset.origViewBox) tblSvg.dataset.origViewBox = vbAttr;
    const unitsPerPx = parts[3] / outerRect.height;
    parts[0] = +(parts[0] + shiftPx * unitsPerPx).toFixed(2);
    tblSvg.setAttribute("viewBox", parts.join(" "));
    return true;
  }

  function fitWideDisplayMath() {
    if (fitPrinting) return 0;
    const containers = Array.from(document.querySelectorAll('mjx-container[display="true"]'));
    if (!containers.length) return 0;

    const items = [];
    for (const c of containers) {
      const svg = c.querySelector(":scope > svg");
      if (!svg) continue;
      const anchor = c.closest(".equation-anchor");
      if (anchor) delete anchor.dataset.stackedTag;
      c.style.removeProperty("font-size");
      svg.style.removeProperty("width");
      restoreLabeledViewBoxes(svg);
      c.classList.remove("math-scrollable", "math-scrolled-end");
      items.push({c, svg});
    }
    if (!items.length) return 0;

    const plans = [];
    const labeledItems = [];
    for (const {c, svg} of items) {
      const cs = getComputedStyle(c);
      const padX = parseFloat(cs.paddingLeft || 0) + parseFloat(cs.paddingRight || 0);
      const availW = c.clientWidth - padX;
      if (availW <= 40) continue;
      const labeled = measureLabeledEquation(svg);
      if (labeled) {
        const outerR = svg.getBoundingClientRect();
        const effW = Math.min(availW, outerR.width || availW);
        const leftGap0 = labeled.bodyRect.left - outerR.left;
        if (
          labeled.gap < TARGET_TAG_GAP_PX ||
          leftGap0 < -0.5 ||
          labeled.bodyRect.width > effW ||
          outerR.width > availW + 1 ||
          c.scrollWidth > c.clientWidth + 2
        ) {
          const neededW = Math.max(
            outerR.width,
            c.scrollWidth - padX,
            labeled.bodyRect.width + 2 * (labeled.labelRect.width + TARGET_TAG_GAP_PX)
          );
          const rawScale = (availW - 6) / Math.max(neededW, 1);
          const scale = Math.max(MIN_SCALE, Math.min(1, rawScale));
          plans.push({c, svg, scale, availW, isLabeled: true});
          labeledItems.push({c, svg, scale, availW});
        }
        continue;
      }
      let naturalW = svg.getBoundingClientRect().width;
      for (const child of svg.children) {
        const cw = child.getBoundingClientRect().width;
        if (cw > naturalW) naturalW = cw;
      }
      if (naturalW > availW + 1) {
        const rawScale = (availW - 4) / naturalW;
        const scale = Math.max(MIN_SCALE, Math.min(1, rawScale));
        plans.push({c, svg, scale, availW, isLabeled: false});
      }
    }

    for (const {c, scale} of plans) {
      c.style.setProperty("font-size", (scale * 100).toFixed(2) + "%", "important");
    }

    // Refine labeled equations (up to 2 passes + left-nudge / mobile scroll-width guard) so tag never collides.
    for (const item of labeledItems) {
      const {c, svg, availW} = item;
      let scale = item.scale;
      for (let pass = 0; pass < 2; pass++) {
        const afterOuter = svg.getBoundingClientRect();
        const after = measureLabeledEquation(svg);
        if (!after) break;
        const afterLeft = after.bodyRect.left - afterOuter.left;
        const afterOverflow = afterOuter.width > availW + 1 || c.scrollWidth > c.clientWidth + 2;
        if (after.gap >= MIN_TAG_GAP_PX && afterLeft >= -0.5 && !afterOverflow) break;
        if (scale > MIN_SCALE) {
          const denom = Math.max(
            afterOuter.width,
            after.bodyRect.width + 2 * after.labelRect.width,
            1
          );
          const targetSpan = afterOverflow ? availW - 6 : availW - 2 * TARGET_TAG_GAP_PX;
          const ratio = targetSpan / denom;
          const nextScale = Math.max(MIN_SCALE, Math.min(scale - 0.01, scale * ratio));
          if (nextScale < scale - 0.001) {
            scale = nextScale;
            c.style.setProperty("font-size", (scale * 100).toFixed(2) + "%", "important");
            continue;
          }
        }
        break;
      }
      const floorOuter = svg.getBoundingClientRect();
      const floorPair = measureLabeledEquation(svg);
      if (floorPair && floorPair.gap < MIN_TAG_GAP_PX) {
        const leftSlack = floorPair.bodyRect.left - floorOuter.left;
        const asymNeeded = floorPair.bodyRect.width + floorPair.labelRect.width + TARGET_TAG_GAP_PX + 8;
        if (floorPair.tblSvg && leftSlack > 6 && asymNeeded <= floorOuter.width + 1) {
          const shiftPx = Math.min(TARGET_TAG_GAP_PX - floorPair.gap, leftSlack - 6);
          if (shiftPx > 0.5) nudgeLabeledTableLeft(floorPair.tblSvg, floorOuter, shiftPx);
        } else {
          // Narrow viewport (e.g. mobile): expand SVG width so body and tag never overlap, enabling horizontal scroll.
          const minSvgW = Math.ceil(floorPair.bodyRect.width + 2 * (floorPair.labelRect.width + TARGET_TAG_GAP_PX));
          if (minSvgW > floorOuter.width + 1) {
            svg.style.width = minSvgW + "px";
          }
        }
      }
    }

    // Preserve MathJax's own label (including the assistive tree). If only
    // reserving the side columns causes overflow, show its tag on a second line.
    for (const {c, svg} of items) {
      const anchor = c.closest(".equation-anchor");
      const pair = anchor && measureLabeledEquation(svg);
      if (!pair || !pair.tblSvg || !/^eq-(?:[0-9]+[a-z]?|[ABC]|S[0-9]+|H[0-9]+)-[0-9]+[a-z]?$/.test(anchor.id)) continue;
      const width = c.clientWidth;
      if (width < 48 || c.scrollWidth <= width + 2 || pair.bodyRect.width > width - 14) continue;
      const oldWidth = svg.style.width;
      const oldBox = pair.tblSvg.getAttribute("viewBox");
      restoreLabeledViewBoxes(svg);
      anchor.dataset.stackedTag = "(" + anchor.id.slice(3) + ")";
      svg.style.width = (width - 6) + "px";
      const box = pair.tblSvg.getBoundingClientRect(), bounds = c.getBoundingClientRect();
      if (box.left < bounds.left || box.right > bounds.right) {
        delete anchor.dataset.stackedTag;
        svg.style.width = oldWidth;
        if (oldBox) pair.tblSvg.setAttribute("viewBox", oldBox);
      }
    }
    for (const {c} of items) {
      if (c.scrollWidth > c.clientWidth + 2) {
        c.classList.add("math-scrollable");
        if (!c.hasAttribute("tabindex")) c.setAttribute("tabindex", "0");
        if (!c.dataset.mathScrollBound) {
          c.dataset.mathScrollBound = "1";
          c.addEventListener("scroll", () => syncScrollHint(c), {passive: true});
        }
        syncScrollHint(c);
      }
    }
    return plans.length;
  }

  function scheduleFit() {
    if (fitScheduled || fitPrinting) return;
    fitScheduled = true;
    requestAnimationFrame(() => {
      fitScheduled = false;
      fitWideDisplayMath();
    });
  }

  window.fitWideDisplayMath = fitWideDisplayMath;
  window.addEventListener("resize", scheduleFit);
  document.addEventListener("toggle", (event) => {
    const target = event.target;
    if (target && target.tagName === "DETAILS" && target.open) scheduleFit();
  }, true);
  if (document.fonts && typeof document.fonts.addEventListener === "function") {
    document.fonts.addEventListener("loadingdone", scheduleFit);
  }
  window.addEventListener("beforeprint", () => {
    fitPrinting = true;
    for (const c of document.querySelectorAll('mjx-container[display="true"]')) {
      c.style.removeProperty("font-size");
      const svg = c.querySelector(":scope > svg");
      if (svg) {
        svg.style.removeProperty("width");
        restoreLabeledViewBoxes(svg);
      }
      c.classList.remove("math-scrollable", "math-scrolled-end");
    }
  });
  window.addEventListener("afterprint", () => {
    fitPrinting = false;
    scheduleFit();
  });

  const bootFit = () => {
    const mjx = window.MathJax;
    if (mjx && mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
      mjx.startup.promise.then(scheduleFit, scheduleFit);
    } else {
      scheduleFit();
    }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootFit, {once: true});
  } else {
    bootFit();
  }
})();"""

from scripts.shared_content_render import (
    ALT_SUBFIG_EN_RE,
    ALT_SUBFIG_ZH_RE,
    DISPLAY_EQ_ANY_RE,
    DISPLAY_EQ_P_RE,
    EQ_REF_EN_RE,
    EQ_REF_ZH_RE,
    EQ_TAG_RE,
    EXERCISE_H4_RE,
    FIG_NUM_IN_SRC_RE,
    FIG_REF_EN_RE,
    FIG_REF_ZH_RE,
    ID_ATTR_RE,
    IMG_ALT_RE,
    IMG_SRC_RE,
    STANDALONE_IMG_P_RE,
    TAG_NAME_RE,
    _CLASS_ATTR_RE,
    _EQ_CONN_EN_PAT,
    _EQ_CONN_ZH_PAT,
    _EQ_TOKEN_PAT,
    _EQ_TOKEN_RE,
    _FIG_CONN_EN_PLURAL_PAT,
    _FIG_CONN_EN_SING_PAT,
    _FIG_CONN_ZH_PAT,
    _FIG_NORM_RE,
    _FIG_TOKEN_PAT,
    _FIG_TOKEN_RE,
    _HINT_SUMMARY_RE,
    _LANG_BAR_IN_DETAILS_RE,
    _LEADING_SUMMARY_RE,
    _OPEN_ATTR_RE,
    _QUOTED_ATTR_VAL_RE,
    _SOLUTION_SUMMARY_RE,
    _classify_details_kind,
    _collect_existing_ids,
    _dedent_by_prefix,
    _inline_and_block_code_ranges,
    _mask_ranges,
    _overlaps_sorted_ranges,
    _prose_protected_ranges,
    _safe_summary_math,
    _tag_block_ranges,
    _update_details_open_tag,
    anchor_numbered_equations,
    enhance_details,
    extract_svg_figure_keys,
    link_equation_references,
    link_figure_references,
    normalize_figure_key,
    render_markdown,
    strip_tags,
)

HEADING_HTML_RE = re.compile(r"<h([2-4])(\b[^>]*)>(.*?)</h\1>", re.S)
NUM_PREFIX_RE = re.compile(r"^(\d+[a-z]?(?:\.\d+)*)\b")
WAV_LINK_RE = re.compile(r'<a\b[^>]*\bhref=(["\'])([^"\']+)\1[^>]*>(.*?)</a>', re.S | re.I)
THEAD_RE = re.compile(r"(<thead\b[^>]*>)(.*?)(</thead>)", re.S | re.I)
TH_NO_SCOPE_RE = re.compile(r"<th(?=[\s>])(?![^>]*\bscope=)([^>]*)>", re.S | re.I)
TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)


def inject_audio_players(html_body: str, *, english: bool = False) -> str:
    """Append an inline accessible <audio controls preload="none"> player after every local .wav or .ogg link."""
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    fallback_wav = "Use the WAV link above to download." if english else "请使用上方 WAV 链接下载。"
    fallback_ogg = "Use the OGG audio link above to download." if english else "请使用上方 OGG 音频链接下载。"

    def add_player(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        href = unescape(match.group(2)).strip()
        parsed = urlsplit(href)
        path_lower = parsed.path.lower()
        if parsed.scheme or parsed.netloc or not path_lower.endswith((".wav", ".ogg")):
            return match.group(0)
        if html_body[match.end():match.end() + 24].lstrip().lower().startswith("<audio"):
            return match.group(0)
        raw_label = unescape(re.sub(r"<[^>]+>", "", match.group(3)))
        clean_label = re.sub(r"\s+", " ", raw_label).strip() or Path(parsed.path).name
        safe_href = escape(href, quote=True)
        safe_label = escape(clean_label, quote=True)
        fallback = fallback_ogg if path_lower.endswith(".ogg") else fallback_wav
        return (
            f"{match.group(0)}"
            f'<audio class="audio-sample" controls preload="none" '
            f'aria-label="{safe_label}" src="{safe_href}">{fallback}</audio>'
        )

    return WAV_LINK_RE.sub(add_player, html_body)



def wrap_and_anchor_figures(html_body: str, *, english: bool = False) -> tuple[str, dict[str, str]]:
    """Wrap numbered PNG, teaching SVG, and primary-paper (figures/papers/) figures in <figure class="book-figure">."""
    existing_ids = _collect_existing_ids(html_body)
    fig_map: dict[str, str] = {}
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    zoom_title = "Open full-size figure" if english else "点击查看原尺寸图"

    def wrap_fig(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        img_tag = match.group(1)
        src_m = IMG_SRC_RE.search(img_tag)
        if not src_m:
            return match.group(0)
        src = unescape(src_m.group(2))
        src_clean = src.split("?", 1)[0]
        is_svg = src_clean.lower().endswith(".svg")
        is_paper_fig = bool(_PAPER_FIG_PATH_RE.search(src_clean)) and not src.lower().startswith(("http://", "https://"))
        alt_m = IMG_ALT_RE.search(img_tag)
        alt_text = unescape(alt_m.group(2)).strip() if alt_m else ""
        num_m = FIG_NUM_IN_SRC_RE.search(src) if not is_paper_fig else None
        if not num_m:
            if is_paper_fig:
                stem = re.sub(r"[^0-9A-Za-z_-]+", "-", Path(src_clean).stem).strip("-").lower()
                fig_id = f"fig-{stem}" if stem.startswith("pf-") else f"fig-pf-{stem or 'paper'}"
                id_attr = ""
                if fig_id not in existing_ids:
                    existing_ids.add(fig_id)
                    id_attr = f' id="{fig_id}"'
            elif is_svg and not src.lower().startswith(("http://", "https://")):
                stem = re.sub(r"[^0-9A-Za-z_-]+", "-", Path(src_clean).stem).strip("-").lower()
                fig_id = f"fig-{stem}" if stem.startswith("svg") else f"fig-svg-{stem or 'diagram'}"
                id_attr = ""
                if fig_id not in existing_ids:
                    existing_ids.add(fig_id)
                    id_attr = f' id="{fig_id}"'
                if id_attr and alt_text:
                    for svg_key in extract_svg_figure_keys(alt_text, english=english):
                        fig_map.setdefault(svg_key, fig_id)
            else:
                return match.group(0)
        else:
            fig_num_key = f"{int(num_m.group(1))}{num_m.group(2)}"
            fig_id = f"fig-{fig_num_key}"
            id_attr = ""
            if fig_id not in existing_ids:
                existing_ids.add(fig_id)
                id_attr = f' id="{fig_id}"'
                fig_map[fig_num_key] = fig_id
            if id_attr and alt_text:
                sub_m = (ALT_SUBFIG_EN_RE if english else ALT_SUBFIG_ZH_RE).match(alt_text)
                if sub_m and sub_m.group(1) not in fig_map:
                    fig_map[sub_m.group(1)] = fig_id
        safe_src = escape(src, quote=True)
        fmt_attr = ' data-figure-format="svg"' if is_svg else ""
        if not is_svg and "loading=" not in img_tag.lower():
            img_tag = re.sub(r"<img\b", '<img loading="lazy"', img_tag, count=1, flags=re.I)
        if is_paper_fig:
            dims = _probe_image_dimensions(src_clean, root=ROOT, img_tag=img_tag)
            ar = (dims[0] / dims[1]) if (dims and dims[1] > 0) else 0.0
            fig_classes = ["book-figure", "book-figure--paper"]
            if ar > _PAPER_FIG_WIDE_AR:
                fig_classes.append("book-figure--wide")
            if ar > _PAPER_FIG_ULTRAWIDE_AR:
                fig_classes.append("book-figure--ultrawide")
            ar_attr = f' data-aspect-ratio="{ar:.2f}"' if ar > 0 else ""
            paper_zoom_title = (
                "Click to zoom primary paper figure in fullscreen lightbox"
                if english
                else "点击在无障碍灯箱中放大查看原论文高清图"
            )
            scroll_aria = (
                "Horizontally scrollable primary paper figure container"
                if english
                else "原论文宽图横向滚动容器"
            )
            orig_label = "Open original image ↗" if english else "新窗口查看原图 ↗"
            zoom_img_tag = _append_img_classes(img_tag, ("omni-zoomable", "paper-figure-zoom"))
            if "data-paper-figure=" not in zoom_img_tag.lower():
                zoom_img_tag = re.sub(
                    r"<img\b",
                    '<img data-paper-figure="true"',
                    zoom_img_tag,
                    count=1,
                    flags=re.I,
                )
            if "tabindex=" not in zoom_img_tag.lower():
                zoom_img_tag = re.sub(r"<img\b", '<img tabindex="0"', zoom_img_tag, count=1, flags=re.I)
            if "title=" not in zoom_img_tag.lower():
                zoom_img_tag = re.sub(
                    r"<img\b",
                    f'<img title="{escape(paper_zoom_title, quote=True)}"',
                    zoom_img_tag,
                    count=1,
                    flags=re.I,
                )
            orig_link_html = (
                f' <a class="figure-original-link" href="{safe_src}" target="_blank" '
                f'rel="noopener" title="{zoom_title}">{orig_label}</a>'
            )
            if alt_text:
                caption_html = f"<figcaption>{escape(alt_text)}{orig_link_html}</figcaption>"
            else:
                caption_html = f"<figcaption>{orig_link_html.strip()}</figcaption>"
            return (
                f'<figure{id_attr} class="{" ".join(fig_classes)}"{fmt_attr}{ar_attr}>'
                f'<div class="book-figure-scroll paper-figure-scroll" tabindex="0" role="region" '
                f'aria-label="{escape(scroll_aria, quote=True)}">{zoom_img_tag}</div>'
                f"{caption_html}</figure>"
            )
        fig_cls = "book-figure"
        caption_html = f"<figcaption>{escape(alt_text)}</figcaption>" if alt_text else ""
        return (
            f'<figure{id_attr} class="{fig_cls}"{fmt_attr}>'
            f'<a class="figure-original" href="{safe_src}" title="{zoom_title}">{img_tag}</a>'
            f"{caption_html}</figure>"
        )

    html_body = STANDALONE_IMG_P_RE.sub(wrap_fig, html_body)
    return html_body, fig_map



def enhance_tables(html_body: str, *, english: bool = False) -> str:
    """Add scope='col' on <thead> <th> cells and wrap every <table> in an accessible .table-wrap region."""
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def add_thead_scope(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        inner = TH_NO_SCOPE_RE.sub(r'<th scope="col"\1>', match.group(2))
        return f"{match.group(1)}{inner}{match.group(3)}"

    html_body = THEAD_RE.sub(add_thead_scope, html_body)

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    base_label = "Data table" if english else "数据表"
    ordinal = 0

    def plain_header(markup: str) -> str:
        text = unescape(re.sub(r"<[^>]+>", "", markup))
        text = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", "", text)
        return " ".join(text.split())

    def wrap_table(match: re.Match) -> str:
        nonlocal ordinal
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        preceding = html_body[max(0, match.start() - 160):match.start()]
        if re.search(r'<div\b[^>]*class="[^"]*\btable-wrap\b[^"]*"[^>]*>\s*$', preceding):
            return match.group(0)
        ordinal += 1
        table_html = match.group(0)
        row_m = re.search(r"<tr\b[^>]*>(.*?)</tr>", table_html, re.S | re.I)
        headers = re.findall(r"<th\b[^>]*>(.*?)</th>", row_m.group(1), re.S | re.I) if row_m else []
        labels = [lbl for lbl in (plain_header(h) for h in headers) if lbl]
        ctx = " / ".join(labels[:2])
        if ctx:
            aria = f"{base_label} {ordinal} ({ctx})" if english else f"{base_label} {ordinal}（{ctx}）"
        else:
            aria = f"{base_label} {ordinal}"
        return (
            f'<div class="table-wrap" tabindex="0" role="region" '
            f'aria-label="{escape(aria, quote=True)}">{table_html}</div>'
        )

    return TABLE_RE.sub(wrap_table, html_body)


def heading_id_for(level: int, inner_html: str, seen: Counter, used_ids: set[str] | None = None) -> str:
    plain = strip_tags(inner_html)
    if level == 4:
        ex_m = EXERCISE_H4_RE.match(plain)
        if ex_m:
            ex_id = ex_m.group(1).lower()
            if used_ids is None or ex_id not in used_ids:
                seen[ex_id] += 1
                if used_ids is not None:
                    used_ids.add(ex_id)
                return ex_id
            base = f"{ex_id}-heading"
            seen[base] += 1
            cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
            while used_ids is not None and cand in used_ids:
                seen[base] += 1
                cand = f"{base}-{seen[base]}"
            if used_ids is not None:
                used_ids.add(cand)
            return cand
    m = NUM_PREFIX_RE.match(plain)
    if m:
        base = "sec-" + m.group(1).replace(".", "-")
    else:
        slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", plain).strip("-").lower()
        base = f"h{level}-{slug[:36]}" if slug else f"h{level}-section"
    seen[base] += 1
    cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
    while used_ids is not None and cand in used_ids:
        seen[base] += 1
        cand = f"{base}-{seen[base]}"
    if used_ids is not None:
        used_ids.add(cand)
    return cand


def assign_heading_ids(html_body: str) -> tuple[str, list[tuple[int, str, str]]]:
    seen: Counter = Counter()
    used_ids = _collect_existing_ids(html_body)
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    toc: list[tuple[int, str, str]] = []

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        level = int(match.group(1))
        attrs = match.group(2)
        inner = match.group(3)
        plain = strip_tags(inner)
        existing_m = ID_ATTR_RE.search(attrs)
        if existing_m:
            hid = existing_m.group(2)
            toc.append((level, hid, plain))
            return match.group(0)
        hid = heading_id_for(level, inner, seen, used_ids)
        toc.append((level, hid, plain))
        return f'<h{level} id="{hid}"{attrs}>{inner}</h{level}>'

    updated = HEADING_HTML_RE.sub(repl, html_body)
    return updated, toc


def enhance_body_html(html_body: str, *, english: bool = False) -> tuple[str, list[tuple[int, str, str]]]:
    """Run all site HTML enhancements (disclosures, audio, equations, figures, tables, heading/exercise IDs)."""
    html_body = enhance_details(html_body, force_open=False, pdf_box_classes=False)
    html_body = inject_audio_players(html_body, english=english)
    html_body, eq_ids = anchor_numbered_equations(html_body)
    html_body = link_equation_references(html_body, eq_ids, english=english)
    html_body, fig_map = wrap_and_anchor_figures(html_body, english=english)
    html_body = link_figure_references(html_body, fig_map, english=english)
    html_body = enhance_tables(html_body, english=english)
    html_body, toc = assign_heading_ids(html_body)
    return html_body, toc


def load_course_home(course_home_dir: Path) -> tuple[str, str, str] | None:
    """Load optional (html_fragment, home_css, home_js) for the interactive course landing page."""
    index_path = course_home_dir / "index.html"
    if not index_path.is_file():
        return None
    html_fragment = index_path.read_text(encoding="utf-8")
    css_path = course_home_dir / "home.css"
    js_path = course_home_dir / "home.js"
    home_css = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""
    home_js = js_path.read_text(encoding="utf-8") if js_path.is_file() else ""
    return html_fragment, home_css, home_js


_SELF_PAGES_SITE_RE = re.compile(
    r"^https://nanless\.github\.io/omni-language-model-tutorial/(site|site_en)/(.*)$",
    re.IGNORECASE,
)


SIDEBAR_GROUPS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("g1", "1 · 入门与声音底座", "1 · Entry & Sound Foundations", ("overview", "quickstart", "ch00", "ch01")),
    ("g2", "2 · 听觉前端与编解码", "2 · Front-Ends & Codecs", ("ch02", "ch03")),
    ("g3", "3 · 核心任务与全模态主干", "3 · Core Tasks & Omni Backbones", ("ch04", "ch05", "ch06", "ch07", "ch08")),
    ("g4", "4 · 全双工与 Voice Agent", "4 · Full-Duplex & Voice Agents", ("ch09", "ch10")),
    ("g5", "5 · 训练对齐与生产部署", "5 · Training, RL & Production", ("ch11", "ch12", "ch13", "ch14", "ch15", "ch16")),
    ("g6", "6 · 前沿专题与按需附录", "6 · Frontiers & Reference Appendices", ("ch17", "ch18", "ch19", "ch20", "appendix_a", "appendix_b", "appendix_c")),
)

CHAPTER_TRACK_TAGS: dict[str, str] = {
    "overview": "weekend agent research",
    "quickstart": "weekend agent research",
    "ch00": "research",
    "ch01": "weekend agent research",
    "ch02": "agent research",
    "ch03": "agent research",
    "ch04": "agent research",
    "ch05": "agent research",
    "ch06": "weekend agent research",
    "ch07": "research",
    "ch08": "research",
    "ch09": "weekend agent research",
    "ch10": "agent research",
    "ch11": "research",
    "ch12": "research",
    "ch13": "research",
    "ch14": "agent research",
    "ch15": "weekend agent research",
    "ch16": "research",
    "ch17": "research",
    "ch18": "research",
    "ch19": "research",
    "ch20": "research",
    "appendix_a": "agent research",
    "appendix_b": "weekend agent research",
    "appendix_c": "research",
}


def chapter_site_html(ch: dict) -> str:
    """Resolve rendered HTML filename for a chapter (00_overview.md -> 00_overview.html)."""
    if ch.get("id") == "overview" or ch.get("file") == "00_overview.md":
        return "00_overview.html"
    return str(ch["html"])


def rewrite_links_for_site(
    html_body: str,
    manifest: dict,
    *,
    in_research: bool = False,
    page_rel_dir: str = "",
    page_depth: int | None = None,
) -> str:
    chapter_map = {ch["file"]: chapter_site_html(ch) for ch in manifest["chapters"] if ch.get("authored")}
    research_map = {hb["file"]: hb["html"] for hb in manifest["research_handbooks"] if hb.get("authored")}
    exercise_map = {ex["file"]: ex["html"] for ex in authored_exercise_docs(manifest)}
    if is_v3_or_v4_active(manifest) and "capstones.md" not in exercise_map and (ROOT / "exercises" / "capstones.md").is_file():
        exercise_map["capstones.md"] = "capstones.html"
    extra_pages_map: dict[str, str] = {}
    arch = active_architecture(manifest)
    for key in ("ecosystem_pages", "extension_pages"):
        for item in (arch.get(key) or []):
            if isinstance(item, str) and item.endswith(".md"):
                norm_item = item.replace("\\", "/").lstrip("/")
                extra_pages_map[norm_item] = norm_item[:-3] + ".html"
    if is_v3_or_v4_active(manifest):
        eco_dir = ROOT / "ecosystem"
        if eco_dir.is_dir():
            for md_p in sorted(eco_dir.glob("*.md")):
                if not md_p.name.endswith("_EN.md"):
                    rel_p = f"ecosystem/{md_p.name}"
                    extra_pages_map.setdefault(rel_p, rel_p[:-3] + ".html")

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

    def fix_href(match: re.Match) -> str:
        attr, quote_ch, href = match.group(1), match.group(2), match.group(3)
        self_m = _SELF_PAGES_SITE_RE.match(href)
        if self_m:
            target_site, rest = self_m.group(1).lower(), self_m.group(2)
            path_q, frag = (rest.split("#", 1) + [""])[:2]
            path_q = path_q.lstrip("/") or "index.html"
            if path_q.endswith("/"):
                path_q += "index.html"
            frag_part = f"#{frag}" if frag else ""
            if target_site == "site":
                rel_prefix = site_root_prefix
            else:
                rel_prefix = f"{repo_root_prefix}site_en/"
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
            if norm_base.startswith(("chapters/", "../chapters/")):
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
            if norm_base.startswith(("exercises/", "../exercises/", "exercises_en/", "../exercises_en/")):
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
            if norm_base == "../codes/chapters/ch00/research/README.md":
                return f'{attr}={quote_ch}research/index.html{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../codes/chapters/ch00/research/"):
                fname = Path(norm_base).name
                if fname in research_map:
                    return f'{attr}={quote_ch}research/{research_map[fname]}{query_part}{frag_part}{quote_ch}'
            stripped_rel = norm_base[3:] if norm_base.startswith("../") else norm_base
            if stripped_rel in extra_pages_map and is_v3_or_v4_active(manifest):
                return f'{attr}={quote_ch}{extra_pages_map[stripped_rel]}{query_part}{frag_part}{quote_ch}'
        elif in_research:
            if norm_base in research_map:
                return f'{attr}={quote_ch}{research_map[norm_base]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../../../../chapters/"):
                fname = Path(norm_base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}../{chapter_map[fname]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith(("../../../../exercises/", "../../../../exercises_en/")):
                fname = Path(norm_base).name
                if fname in exercise_map:
                    return f'{attr}={quote_ch}../{exercise_map[fname]}{query_part}{frag_part}{quote_ch}'
                if fname in ("README.md", "README_EN.md") and exercise_map:
                    first_ex = next(iter(exercise_map.values()))
                    return f'{attr}={quote_ch}../{first_ex}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../../../../"):
                return f'{attr}={quote_ch}../../{norm_base[len("../../../../"):]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../../../"):
                return f'{attr}={quote_ch}../../codes/{norm_base[len("../../../"):]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../../"):
                return f'{attr}={quote_ch}../../codes/chapters/{norm_base[len("../../"):]}{query_part}{frag_part}{quote_ch}'
            if norm_base.startswith("../"):
                return f'{attr}={quote_ch}../../codes/chapters/ch00/{norm_base[len("../"):]}{query_part}{frag_part}{quote_ch}'
        else:
            # Subdirectory pages such as ecosystem/*.md (depth=1) or docs/extensions/*.md (depth=2)
            repo_rel = os.path.normpath(f"{rel_dir_clean}/{norm_base}").replace("\\", "/")
            if repo_rel.startswith("chapters/"):
                fname = Path(repo_rel).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}{site_root_prefix}{chapter_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel.startswith(("exercises/", "exercises_en/")):
                fname = Path(repo_rel).name
                if fname in exercise_map:
                    return f'{attr}={quote_ch}{site_root_prefix}{exercise_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel == "codes/chapters/ch00/research/README.md":
                return f'{attr}={quote_ch}{site_root_prefix}research/index.html{query_part}{frag_part}{quote_ch}'
            if repo_rel.startswith("codes/chapters/ch00/research/"):
                fname = Path(repo_rel).name
                if fname in research_map:
                    return f'{attr}={quote_ch}{site_root_prefix}research/{research_map[fname]}{query_part}{frag_part}{quote_ch}'
            if repo_rel in extra_pages_map:
                return f'{attr}={quote_ch}{site_root_prefix}{extra_pages_map[repo_rel]}{query_part}{frag_part}{quote_ch}'
            if not repo_rel.startswith("../"):
                return f'{attr}={quote_ch}{repo_root_prefix}{repo_rel}{query_part}{frag_part}{quote_ch}'
        return match.group(0)

    return re.sub(r'(href|src|data-sim-src)=(["\'])([^"\']+)\2', fix_href, html_body)


def _chapter_vol_slug_map(manifest: dict) -> dict[str, str]:
    vols = _active_volumes_map(manifest)
    if not vols:
        return {}
    mapping: dict[str, str] = {}
    for vol_key, vol_spec in vols.items():
        if not isinstance(vol_spec, dict):
            continue
        slug = str(vol_spec.get("slug") or "").strip().lower()
        if not slug:
            m = re.match(r"^(vol\d+)", str(vol_key).lower())
            slug = m.group(1) if m else str(vol_key).lower()
        for cid in vol_spec.get("chapters") or []:
            mapping[str(cid)] = slug
    return mapping


def render_sidebar(
    manifest: dict,
    current_html: str,
    toc: list[tuple[int, str, str]],
    *,
    in_research: bool = False,
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Render dynamic collapsible accordion sidebar (6-group v2; 9-vol v3; 12-vol v4)."""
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
    ex_docs = authored_exercise_docs(manifest)
    ex_by_html = {ex["html"]: ex for ex in ex_docs}
    active_ex = ex_by_html.get(current_html) if not in_research else None
    active_ex_ch_id = str(active_ex.get("chapter_id") or "") if active_ex else ""
    ch_to_vol = _chapter_vol_slug_map(manifest)

    brand_sub = (
        f"{escape(edition_str)} 双语全本 · 信息截止 {escape(cutoff)}"
        if v3_mode
        else f"2.0 沉浸双语版 · 信息截止 {escape(cutoff)}"
    )
    track_pills_html = (
        [
            '    <button type="button" class="sidebar-track-pill is-active" data-sidebar-track="all" aria-pressed="true">全部</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="zero_ramp" aria-pressed="false">零基础</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="llm_builder" aria-pressed="false">Agent</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="tech_lead" aria-pressed="false">落地</button>',
        ]
        if v3_mode
        else [
            '    <button type="button" class="sidebar-track-pill is-active" data-sidebar-track="all" aria-pressed="true">全部</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="weekend" aria-pressed="false">速览</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="agent" aria-pressed="false">Agent</button>',
            '    <button type="button" class="sidebar-track-pill" data-sidebar-track="research" aria-pressed="false">深研</button>',
        ]
    )

    parts_html = [
        f'<a class="brand" href="{prefix}index.html">{escape(manifest["short_title_zh"])}</a>',
        f'<p class="brand-sub">{brand_sub}</p>',
        '<details class="sidebar-drawer" open>',
        '<summary class="sidebar-toggle">章节目录与实验导航</summary>',
        '<nav class="sidebar-nav" aria-label="章节与实验导航">',
        '<div class="sidebar-track-slot" data-sidebar-track-slot>',
        '  <div class="sidebar-track-pills" role="group" aria-label="按学习路线筛选目录">',
        *track_pills_html,
        "  </div>",
        '  <div class="sidebar-progress" data-sidebar-progress>',
        '    <span class="sidebar-progress-text" data-sidebar-progress-text>阅读进度 · 就绪</span>',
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
            vol_title_raw = str(vol_spec.get("title_zh") or vol_code).strip()
            vol_label = vol_title_raw if vol_code in vol_title_raw else f"{vol_code} · {vol_title_raw}"
            vol_chapters = [chapters_by_id[cid] for cid in (vol_spec.get("chapters") or []) if cid in chapters_by_id]
            vol_hbs = [handbooks_by_id[hid] for hid in (vol_spec.get("research_handbooks") or []) if hid in handbooks_by_id]
            has_ex_books = bool(vol_spec.get("include_exercise_books")) and bool(ex_docs)
            has_standalone_capstones = (
                bool(vol_spec.get("include_capstones"))
                and "capstones.html" not in ex_by_html
                and (ROOT / "exercises" / "capstones.md").is_file()
            )
            item_count = (
                len(vol_chapters)
                + len(vol_hbs)
                + (len(ex_docs) if has_ex_books else 0)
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
                if ch.get("authored"):
                    active = (not in_research) and (ch_html == current_html)
                    cls = ' class="active"' if active else ""
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-ch-html="{escape(ch_html)}" '
                        f'data-vol="{escape(vol_slug)}" data-tracks="{escape(tracks)}">'
                        f'<a href="{prefix}{escape(ch_html)}"{cls}>{escape(ch["title_zh"])}</a>'
                    )
                    if active and toc:
                        parts_html.append('<ul class="toc-sub">')
                        for level, hid, label in toc:
                            if level <= 3:
                                parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                        parts_html.append("</ul>")
                    parts_html.append("</li>")
                else:
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-vol="{escape(vol_slug)}" data-tracks="{escape(tracks)}">'
                        f'<span class="nav-planned">{escape(ch["title_zh"])}（规划中）</span></li>'
                    )
            for hb in vol_hbs:
                hb_href = hb["html"] if in_research else f"{prefix}research/{hb['html']}"
                active = in_research and (hb["html"] == current_html)
                cls = ' class="active"' if active else ""
                parts_html.append(
                    f'<li data-ch-id="{escape(hb["id"])}" data-vol="{escape(vol_slug)}">'
                    f'<a href="{escape(hb_href)}"{cls}>{escape(hb["title_zh"])}</a>'
                )
                if active and toc:
                    parts_html.append('<ul class="toc-sub">')
                    for level, hid, label in toc:
                        if level <= 3:
                            parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                    parts_html.append("</ul>")
                parts_html.append("</li>")
            if has_ex_books:
                for ex in ex_docs:
                    active = (not in_research) and (ex["html"] == current_html)
                    cls = ' class="active"' if active else ""
                    short_lbl = re.sub(r"^习题册\s*·\s*", "", ex["title_zh"])
                    parts_html.append(
                        f'<li data-ch-id="{escape(ex["id"])}" data-ch-html="{escape(ex["html"])}" data-vol="{escape(vol_slug)}">'
                        f'<a href="{prefix}{escape(ex["html"])}"{cls}>{escape(short_lbl)}</a></li>'
                    )
            if has_standalone_capstones:
                cap_active = (not in_research) and (current_html == "capstones.html")
                cap_cls = ' class="active"' if cap_active else ""
                parts_html.append(
                    f'<li data-ch-id="capstones" data-ch-html="capstones.html" data-vol="{escape(vol_slug)}">'
                    f'<a href="{prefix}capstones.html"{cap_cls}>系统设计大题全集（CAP-01～CAP-16）</a></li>'
                )
            parts_html.append("</ul></details>")
    else:
        for group_id, label_zh, _label_en, ch_ids in SIDEBAR_GROUPS:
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
                f'<span class="nav-group-title">{escape(label_zh)}</span>'
                f'<span class="nav-group-count">{len(group_chapters)}</span>'
                f"</summary>"
            )
            parts_html.append('<ul class="nav-list">')
            for ch in group_chapters:
                ch_html = chapter_site_html(ch)
                tracks = CHAPTER_TRACK_TAGS.get(ch["id"], "research")
                if ch.get("authored"):
                    active = (not in_research) and (ch_html == current_html)
                    cls = ' class="active"' if active else ""
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-ch-html="{escape(ch_html)}" data-tracks="{escape(tracks)}">'
                        f'<a href="{prefix}{escape(ch_html)}"{cls}>{escape(ch["title_zh"])}</a>'
                    )
                    if active and toc:
                        parts_html.append('<ul class="toc-sub">')
                        for level, hid, label in toc:
                            if level <= 3:
                                parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                        parts_html.append("</ul>")
                    parts_html.append("</li>")
                else:
                    parts_html.append(
                        f'<li data-ch-id="{escape(ch["id"])}" data-tracks="{escape(tracks)}">'
                        f'<span class="nav-planned">{escape(ch["title_zh"])}（规划中）</span></li>'
                    )
            parts_html.append("</ul></details>")

    # Bottom fixed shortcuts
    hb_count = len(authored_research(manifest))
    full_labs_side, micro_sims_side = _collect_site_labs(manifest, root=ROOT)
    lab_count = len(full_labs_side) + len(micro_sims_side)
    arch_count = _architectures_exhibit_count(root=ROOT)
    ex_count = len(ex_docs)
    first_ex_html = ex_docs[0]["html"] if ex_docs else "00_overview.html"

    parts_html.append('<div class="sidebar-shortcuts" aria-label="快捷工具与独立资源入口">')
    parts_html.append('<div class="sidebar-shortcuts-title">固定快捷入口</div>')
    parts_html.append('<ul class="nav-list sidebar-shortcut-list">')
    parts_html.append(
        f'<li><a href="{prefix}architectures.html"'
        + (' class="active"' if (not in_research and current_html == "architectures.html") else "")
        + f">🏛️ {arch_count} 件系统架构图鉴</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}research/index.html"'
        + (' class="active"' if in_research else "")
        + f">📘 {hb_count} 篇 GPU 源码手册</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}labs.html"'
        + (' class="active"' if (not in_research and current_html == "labs.html") else "")
        + f">🧪 {lab_count} 枚实验室大厅</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}{escape(first_ex_html)}"'
        + (' class="active"' if active_ex is not None else "")
        + f">📝 {ex_count} 份独立习题册</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}ecosystem.html"'
        + (' class="active"' if (not in_research and current_html == "ecosystem.html") else "")
        + ">📊 生态图谱与成本看板</a></li>"
    )
    parts_html.append(
        f'<li><a href="{prefix}glossary.html"'
        + (' class="active"' if (not in_research and current_html == "glossary.html") else "")
        + ">📖 交互术语词典</a></li>"
    )
    parts_html.append("</ul>")

    if in_research and not v3_mode:
        parts_html.append('<details class="nav-group nav-group--compact" open>')
        parts_html.append('<summary class="nav-group-summary"><span class="nav-group-title">源码手册目录</span></summary>')
        parts_html.append('<ul class="nav-list">')
        for hb in manifest.get("research_handbooks", []):
            if not hb.get("authored"):
                continue
            cls = ' class="active"' if hb["html"] == current_html else ""
            parts_html.append(f'<li><a href="{escape(hb["html"])}"{cls}>{escape(hb["title_zh"])}</a></li>')
        parts_html.append("</ul></details>")

    if active_ex is not None and ex_docs and not v3_mode:
        parts_html.append('<details class="nav-group nav-group--compact" open>')
        parts_html.append(f'<summary class="nav-group-summary"><span class="nav-group-title">全部 {ex_count} 份习题册</span></summary>')
        parts_html.append('<ul class="nav-list">')
        for ex in ex_docs:
            cls = ' class="active"' if ex["html"] == current_html else ""
            short_lbl = re.sub(r"^习题册\s*·\s*", "", ex["title_zh"])
            parts_html.append(f'<li><a href="{prefix}{escape(ex["html"])}"{cls}>{escape(short_lbl)}</a></li>')
        parts_html.append("</ul></details>")

    parts_html.append("</div></nav></details>")
    return "\n".join(parts_html)



def _topnav_hb_code(hb: dict, idx: int) -> str:
    raw = str(hb.get("id") or "").strip().upper()
    if raw.startswith("HB-"):
        return raw
    if raw.startswith("HB") and raw[2:].isdigit():
        return f"HB-{int(raw[2:]):02d}"
    return f"HB-{idx:02d}"


def _topnav_label(item: dict, *, english: bool, fallback: str) -> str:
    if english:
        val = str(item.get("title_en") or "").strip()
        if val and not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", val):
            return val
        return fallback
    return str(item.get("title_zh") or item.get("title") or fallback).strip()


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


def render_topbar(
    manifest: dict,
    current_html: str = "",
    *,
    in_research: bool = False,
    counterpart_rel: str = "../site_en/index.html",
    english: bool = False,
    asset_prefix: str = "",
    page_depth: int | None = None,
) -> str:
    """Render concise 5-item sticky top-bar navigation (delegating to site_shell if available)."""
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
    if not english:
        active_tab = (
            "home"
            if (not in_research and current_html == "index.html")
            else (
                "handbooks"
                if in_research
                else (
                    "ecosystem"
                    if (current_html == "ecosystem.html" or current_html.startswith("ecosystem/"))
                    else (
                        "glossary"
                        if current_html == "glossary.html"
                        else (
                            "labs"
                            if current_html == "labs.html"
                            else ("architectures" if current_html == "architectures.html" else "")
                        )
                    )
                )
            )
        )
        shell_bar = _call_shell_compat(
            "render_topbar",
            active_tab=active_tab,
            lang="zh",
            rel_prefix=prefix,
            asset_prefix=prefix,
            page_depth=resolved_depth,
            manifest=manifest,
            counterpart_href=counterpart_rel,
            current_html=current_html,
        )
        if isinstance(shell_bar, str) and shell_bar.strip():
            return shell_bar

    lab_prefix = f"{prefix}../"
    lab_query = "?lang=en" if english else ""

    if english:
        nav_aria = "Primary navigation"
        home_label = "Home"
        hb_trigger = "Handbooks"
        hb_aria = "Research handbooks menu"
        lab_trigger = "Labs"
        lab_aria = "Interactive browser labs menu"
        eco_label = "Ecosystem"
        glossary_label = "Glossary"
        search_label = "Search"
        search_aria = "Open offline full-text search (shortcut / or Ctrl+K)"
        lang_text = "ZH"
        lang_attr = "zh-CN"
        lang_aria = "Switch to Chinese edition"
    else:
        nav_aria = "主导航"
        home_label = "首页"
        hb_trigger = "实战手册"
        hb_aria = "实战研究手册菜单"
        lab_trigger = "实验室"
        lab_aria = "免安装浏览器实验室菜单"
        eco_label = "生态图谱"
        glossary_label = "术语词典"
        search_label = "全文搜索"
        search_aria = "打开离线全文搜索 (快捷键 / 或 Ctrl+K)"
        lang_text = "EN"
        lang_attr = "en"
        lang_aria = "切换到英文版"

    def _is_active(target_name: str, *, expect_research: bool = False) -> str:
        if expect_research == in_research and current_html == target_name:
            return ' aria-current="page"'
        return ""

    hb_items: list[str] = []
    for idx, hb in enumerate(manifest.get("research_handbooks", [])):
        if not hb.get("authored"):
            continue
        hb_html = str(hb["html"])
        href = hb_html if in_research else f"research/{hb_html}"
        code = _topnav_hb_code(hb, idx)
        title = _topnav_label(hb, english=english, fallback=code)
        title = re.sub(rf"^{re.escape(code)}\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
        if not english:
            title = re.sub(r"^手册\s*0?\d+\s*[·:：—–-]?\s*", "", title) or title
        active_attr = _is_active(hb_html, expect_research=True)
        hb_items.append(
            f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}"{active_attr}>'
            f'<span class="topnav-badge">{escape(code)}</span>'
            f'<span class="topnav-item-title">{escape(title)}</span></a>'
        )

    lab_items: list[str] = []
    retired_names = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if is_v3_or_v4_active(manifest)
        else set()
    )
    full_labs = [
        lab
        for lab in manifest.get("browser_labs", [])
        if lab.get("authored") is not False and Path(str(lab.get("file") or "")).name not in retired_names
    ]
    micro_sims = [
        sim
        for sim in manifest.get("micro_simulators", [])
        if sim.get("authored") is not False and Path(str(sim.get("file") or "")).name not in retired_names
    ]
    grp_style_first = (
        "padding:4px 9px 3px;font-size:11px;font-weight:700;letter-spacing:.04em;"
        "color:var(--ink-3);text-transform:uppercase;"
    )
    grp_style_next = grp_style_first + "margin-top:5px;padding-top:7px;border-top:1px solid var(--line);"
    if full_labs:
        full_lbl = f"Full Browser Labs ({len(full_labs)})" if english else f"综合浏览器实验室（{len(full_labs)}）"
        lab_items.append(f'<div class="topnav-menu-group" style="{grp_style_first}">{escape(full_lbl)}</div>')
        for idx, lab in enumerate(full_labs, start=1):
            lab_file = str(lab["file"]).lstrip("/")
            href = f"{lab_prefix}{lab_file}{lab_query}"
            code = f"Lab {idx}"
            title = _topnav_label(lab, english=english, fallback=code)
            title = re.sub(rf"^(?:Lab\s*0?{idx}|实验室\s*0?{idx})\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
            lab_items.append(
                f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}">'
                f'<span class="topnav-badge topnav-badge--lab">{escape(code)}</span>'
                f'<span class="topnav-item-title">{escape(title)}</span></a>'
            )
    if micro_sims:
        sim_lbl = f"Chapter Micro-Simulators ({len(micro_sims)})" if english else f"章节微模拟器（{len(micro_sims)}）"
        lab_items.append(f'<div class="topnav-menu-group" style="{grp_style_next}">{escape(sim_lbl)}</div>')
        for idx, sim in enumerate(micro_sims, start=1):
            sim_file = str(sim["file"]).lstrip("/")
            href = f"{lab_prefix}{sim_file}{lab_query}"
            code = str(sim.get("badge") or f"Sim-{idx:02d}").strip()
            title = _topnav_label(sim, english=english, fallback=code)
            title = re.sub(r"^Sim[-\s]*0?\d+\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
            lab_items.append(
                f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}">'
                f'<span class="topnav-badge topnav-badge--lab">{escape(code)}</span>'
                f'<span class="topnav-item-title">{escape(title)}</span></a>'
            )

    home_href = f"{prefix}index.html"
    eco_href = f"{prefix}ecosystem.html"
    glossary_href = (
        f"{lab_prefix}docs/glossary.md#english"
        if english
        else f"{prefix}glossary.html"
    )

    return (
        '<header class="site-topbar">'
        f'<nav class="site-topnav" aria-label="{escape(nav_aria)}">'
        '<div class="topnav-links">'
        f'<a class="topnav-link" href="{escape(home_href)}"{_is_active("index.html")}>'
        f'<span>{escape(home_label)}</span></a>'
        '<details class="topnav-dropdown" data-topnav-menu="handbooks">'
        f'<summary class="topnav-btn" aria-label="{escape(hb_aria)}">'
        f'<span>{escape(hb_trigger)}</span></summary>'
        '<div class="topnav-menu" role="menu">'
        + "".join(hb_items)
        + "</div></details>"
        '<details class="topnav-dropdown" data-topnav-menu="labs">'
        f'<summary class="topnav-btn" aria-label="{escape(lab_aria)}">'
        f'<span>{escape(lab_trigger)}</span></summary>'
        '<div class="topnav-menu" role="menu">'
        + "".join(lab_items)
        + "</div></details>"
        f'<a class="topnav-link" href="{escape(eco_href)}"{_is_active("ecosystem.html")}>'
        f'<span>{escape(eco_label)}</span></a>'
        f'<a class="topnav-link" href="{escape(glossary_href)}"{_is_active("glossary.html")}>'
        f'<span>{escape(glossary_label)}</span></a>'
        "</div>"
        '<div class="topnav-actions">'
        '<button type="button" class="topnav-search-btn" data-open-omni-search '
        f'aria-label="{escape(search_aria)}" aria-haspopup="dialog">'
        f'<span>{escape(search_label)}</span> <kbd>/</kbd></button>'
        f'<a class="topnav-lang" href="{escape(counterpart_rel)}" '
        f'lang="{escape(lang_attr)}" hreflang="{escape(lang_attr)}" '
        f'aria-label="{escape(lang_aria)}">{escape(lang_text)}</a>'
        "</div></nav></header>"
    )


def site_source_digest(manifest: dict, *, root: Path = ROOT) -> str:
    base = Path(root)
    h = hashlib.sha256()
    paths = [
        base / "scripts" / "book_manifest.json",
        base / "scripts" / "legacy_redirects.json",
        base / "scripts" / "legacy_redirects.py",
        base / "scripts" / "build_site.py",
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
    course_home_root = base / "scripts" / "course_home"
    for name in COURSE_HOME_FILES:
        candidate = course_home_root / name
        if candidate.is_file():
            paths.append(candidate)
    for ch in authored_chapters(manifest):
        paths.append(base / "chapters" / ch["file"])
    for ex_doc in authored_exercise_docs(manifest):
        ex_p = exercise_doc_path(ex_doc, english=False, root=base)
        if ex_p.is_file():
            paths.append(ex_p)
    for hb in authored_research(manifest):
        paths.append(base / "codes" / "chapters" / "ch00" / "research" / hb["file"])
    if is_v3_or_v4_active(manifest):
        cap_p = base / "exercises" / "capstones.md"
        if cap_p.is_file() and cap_p not in paths:
            paths.append(cap_p)
        for ep in _collect_v3_extra_pages(manifest, english=False, root=base):
            paths.append(ep["src_path"])
    audio_v2_manifest = base / "assets" / "audio" / "v2" / "MANIFEST_V2.json"
    if audio_v2_manifest.is_file():
        paths.append(audio_v2_manifest)
    svg_dir = base / "figures" / "svg"
    if svg_dir.is_dir():
        paths.extend(sorted(p for p in svg_dir.glob("*.svg") if p.is_file()))
    paths.extend(publication_assets(base, manifest, english=False))
    for p in paths:
        if p.is_file():
            h.update(p.relative_to(base).as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:12]


COURSE_HEADER_STRIP_RE = re.compile(
    r'<header\b[^>]*class="[^"]*\bcourse-header\b[^"]*"[^>]*>.*?</header>\s*',
    re.S | re.I,
)

WORKBENCH_CSS = """/* Shared styles for interactive glossary.html & ecosystem.html workbenches */
.wb-hero {
  background: linear-gradient(135deg, #FAF8F3 0%, #F1EDE4 100%);
  border: 1px solid var(--line, #DDD7CB);
  border-left: 4px solid var(--accent, #1F5A92);
  border-radius: 10px;
  padding: 1.15rem 1.35rem;
  margin: 0 0 1.25rem;
}
.wb-hero-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: .5rem 1rem;
  margin-bottom: .45rem;
}
.wb-kicker {
  font-size: .78rem;
  font-weight: 700;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: var(--accent-warm, #B84A2E);
}
.wb-cutoff-badge {
  display: inline-flex;
  align-items: center;
  gap: .35rem;
  padding: .22rem .72rem;
  border-radius: 999px;
  background: #16436E;
  color: #FFFFFF;
  font-size: .78rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.wb-hero h1 { margin: .15rem 0 .45rem; font-size: clamp(1.45rem, 2.6vw, 1.85rem); }
.wb-hero p { margin: 0; color: var(--muted, #5A554D); font-size: .94rem; }
.wb-kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: .65rem;
  margin: 1rem 0 0;
}
.wb-kpi {
  background: #FFFFFF;
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 8px;
  padding: .62rem .78rem;
}
.wb-kpi strong {
  display: block;
  font-size: 1.22rem;
  color: var(--ink, #1C1E21);
  font-variant-numeric: tabular-nums;
}
.wb-kpi span { font-size: .78rem; color: var(--muted, #5A554D); }

/* Controls, filters, chips & letter jump */
.wb-toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: .55rem;
  align-items: center;
  margin: .9rem 0 .75rem;
}
.wb-search {
  flex: 1 1 260px;
  min-width: 0;
  padding: .52rem .78rem;
  border: 1px solid #C8C0B2;
  border-radius: 8px;
  background: #FFFFFF;
  color: var(--ink, #1C1E21);
  font: inherit;
  font-size: .92rem;
}
.wb-search:focus { outline: 2px solid var(--accent, #1F5A92); outline-offset: 1px; }
.wb-select {
  padding: .48rem .68rem;
  border: 1px solid #C8C0B2;
  border-radius: 8px;
  background: #FFFFFF;
  color: var(--ink, #1C1E21);
  font: inherit;
  font-size: .86rem;
}
.wb-status {
  font-size: .84rem;
  color: var(--muted, #5A554D);
  margin: .2rem 0 .75rem;
  font-variant-numeric: tabular-nums;
}
.wb-chips, .wb-letters, .wb-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: .38rem;
  margin: .6rem 0 .85rem;
}
.wb-chip, .wb-letter, .wb-tab {
  appearance: none;
  border: 1px solid var(--line, #DDD7CB);
  background: #FAF8F3;
  color: var(--ink, #1C1E21);
  padding: .34rem .72rem;
  border-radius: 999px;
  font: inherit;
  font-size: .82rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color .14s ease, border-color .14s ease, color .14s ease;
}
.wb-letter { padding: .22rem .52rem; border-radius: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.wb-tab { border-radius: 8px; padding: .48rem .92rem; font-size: .88rem; }
.wb-chip:hover, .wb-letter:hover, .wb-tab:hover { border-color: var(--accent, #1F5A92); color: var(--accent, #1F5A92); }
.wb-chip.is-active, .wb-letter.is-active, .wb-tab.is-active {
  background: var(--accent, #1F5A92);
  border-color: var(--accent, #1F5A92);
  color: #FFFFFF;
}

/* Glossary cards & collision alert grid */
.gl-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 360px), 1fr));
  gap: .8rem;
  margin-top: .75rem;
}
.gl-card {
  background: #FFFFFF;
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 8px;
  padding: .82rem .95rem;
  display: flex;
  flex-direction: column;
  gap: .38rem;
}
.gl-card.is-target {
  border-color: var(--accent-warm, #B84A2E);
  box-shadow: 0 0 0 2px rgba(184, 74, 46, .22);
  background: #FFFDF8;
}
.gl-card.is-collision {
  border-left: 4px solid #B84A2E;
  background: #FFF9F7;
}
.gl-card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: .35rem;
}
.gl-badges { display: flex; flex-wrap: wrap; gap: .3rem; align-items: center; }
.gl-badge {
  display: inline-block;
  font-size: .72rem;
  font-weight: 700;
  padding: .12rem .45rem;
  border-radius: 4px;
  background: rgba(31, 90, 146, .10);
  color: #1F5A92;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.gl-badge--warn { background: rgba(184, 74, 46, .13); color: #A13A20; }
.gl-badge--ok { background: rgba(35, 114, 99, .12); color: #1C6053; }
.gl-title { font-size: .98rem; font-weight: 700; color: var(--ink, #1C1E21); line-height: 1.35; }
.gl-en { font-size: .82rem; color: var(--muted, #5A554D); }
.gl-def { font-size: .88rem; line-height: 1.56; color: #262A30; margin: 0; }
.gl-card mjx-container, #gl-rules-body mjx-container { max-width: 100%; overflow-x: auto; overflow-y: hidden; }
.gl-foot {
  margin-top: auto;
  padding-top: .35rem;
  border-top: 1px dashed #E6E0D4;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: .4rem;
  font-size: .78rem;
  color: var(--muted, #5A554D);
}

/* Ecosystem tabs & tables */
.eco-panel[hidden] { display: none !important; }
.eco-table {
  width: 100%;
  table-layout: auto;
  font-size: .84rem;
}
.eco-table th { white-space: nowrap; }
.eco-table td { overflow-wrap: anywhere; }
.eco-pill {
  display: inline-block;
  padding: .12rem .5rem;
  border-radius: 999px;
  font-size: .74rem;
  font-weight: 700;
  white-space: nowrap;
}
.eco-pill--green { background: #E4F4EE; color: #185A4A; border: 1px solid #B9DFD2; }
.eco-pill--yellow { background: #FEF4DF; color: #8A5A0B; border: 1px solid #EBD19A; }
.eco-pill--red { background: #FCEAE6; color: #9E2F18; border: 1px solid #E9B9AF; }
.eco-pill--blue { background: #E9F1FA; color: #194D80; border: 1px solid #BDD2EA; }

/* Protocol box */
.eco-proto {
  background: #FAF8F3;
  border: 1px solid var(--line, #DDD7CB);
  border-left: 3.5px solid var(--ok, #237263);
  border-radius: 6px;
  padding: .72rem .92rem;
  margin: .65rem 0 1rem;
  font-size: .84rem;
  line-height: 1.52;
}
.eco-proto p { margin: .25rem 0; }

/* Three-track cost calculator */
.calc-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: .75rem;
  background: #FAF8F3;
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 8px;
  padding: .95rem 1.05rem;
  margin: .75rem 0 1rem;
}
.calc-field { display: flex; flex-direction: column; gap: .28rem; font-size: .84rem; }
.calc-field-head { display: flex; justify-content: space-between; font-weight: 650; }
.calc-field input[type="range"] { width: 100%; accent-color: var(--accent, #1F5A92); }
.calc-toggle { display: flex; align-items: center; gap: .45rem; font-weight: 650; cursor: pointer; padding-top: .35rem; }
.calc-bars { display: flex; flex-direction: column; gap: .58rem; margin: .85rem 0 1rem; }
.calc-bar-row {
  background: #FFFFFF;
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 7px;
  padding: .58rem .78rem;
}
.calc-bar-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: .4rem;
  font-size: .86rem;
  font-weight: 650;
  margin-bottom: .32rem;
}
.calc-bar-track {
  width: 100%;
  height: 12px;
  background: #EEE9DF;
  border-radius: 999px;
  overflow: hidden;
}
.calc-bar-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--accent, #1F5A92);
  transition: width .16s ease;
}
.calc-bar-fill--best { background: #237263; }
.calc-bar-fill--warn { background: #C27B1A; }
.calc-bar-fill--high { background: #B84A2E; }
.calc-bar-sub { font-size: .78rem; color: var(--muted, #5A554D); margin-top: .24rem; }

/* Metric ruler cards */
.ruler-list { display: flex; flex-direction: column; gap: .9rem; margin-top: .75rem; }
.ruler-card {
  background: #FFFFFF;
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 8px;
  padding: .9rem 1rem;
}
.ruler-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: .4rem;
  margin-bottom: .55rem;
}
.ruler-head h3 { margin: 0; font-size: 1rem; }
.ruler-tiers {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: .5rem;
}
.ruler-tier {
  border-radius: 6px;
  padding: .52rem .66rem;
  font-size: .8rem;
  line-height: 1.44;
  border: 1px solid var(--line, #DDD7CB);
}
.ruler-tier--excellent { background: #EAF6F1; border-color: #B4DDD0; }
.ruler-tier--good { background: #EEF4FA; border-color: #C2D7EC; }
.ruler-tier--warn { background: #FEF6E4; border-color: #ECD39C; }
.ruler-tier--bad { background: #FCECE8; border-color: #EABBB1; }
.ruler-tier strong { display: block; margin-bottom: .18rem; font-variant-numeric: tabular-nums; }
.ruler-redline {
  margin: .55rem 0 0;
  padding-top: .45rem;
  border-top: 1px dashed #E2DDD2;
  font-size: .8rem;
  color: #8C331D;
}

/* Dark-mode overrides for glossary.html & ecosystem.html workbenches */
[data-theme="dark"] .wb-hero {
  background: linear-gradient(135deg, #1A222C 0%, #151B23 100%);
  border-color: var(--line, #2A333E);
}
[data-theme="dark"] .wb-kpi,
[data-theme="dark"] .gl-card,
[data-theme="dark"] .calc-bar-row,
[data-theme="dark"] .ruler-card {
  background: var(--bg-panel, #171D25);
  border-color: var(--line, #2A333E);
  color: var(--ink, #EAE6DC);
}
[data-theme="dark"] .gl-card.is-target {
  background: #1F242B;
  border-color: var(--vermilion, #F07A6A);
  box-shadow: 0 0 0 2px rgba(240, 122, 106, 0.28);
}
[data-theme="dark"] .gl-card.is-collision {
  background: rgba(240, 122, 106, 0.08);
  border-left-color: var(--vermilion, #F07A6A);
}
[data-theme="dark"] .gl-badge {
  background: rgba(121, 174, 242, 0.16);
  color: #8FC0F9;
}
[data-theme="dark"] .gl-badge--warn {
  background: rgba(240, 122, 106, 0.18);
  color: #FF9485;
}
[data-theme="dark"] .gl-badge--ok {
  background: rgba(73, 184, 174, 0.16);
  color: #5DD2C7;
}
[data-theme="dark"] .gl-def { color: var(--ink-2, #C8D1DC); }
[data-theme="dark"] .gl-foot { border-top-color: var(--line, #2A333E); }
[data-theme="dark"] .gl-card mjx-container,
[data-theme="dark"] #gl-rules-body mjx-container { color: var(--ink, #EAE6DC); }
[data-theme="dark"] .wb-search,
[data-theme="dark"] .wb-select {
  background: var(--bg-soft, #1C242E);
  border-color: var(--line-strong, #3E4B5B);
  color: var(--ink, #EAE6DC);
}
[data-theme="dark"] .wb-chip,
[data-theme="dark"] .wb-letter,
[data-theme="dark"] .wb-tab,
[data-theme="dark"] .eco-proto,
[data-theme="dark"] .calc-grid {
  background: var(--bg-soft, #1C242E);
  border-color: var(--line, #2A333E);
  color: var(--ink, #EAE6DC);
}
[data-theme="dark"] .wb-chip:hover,
[data-theme="dark"] .wb-letter:hover,
[data-theme="dark"] .wb-tab:hover {
  border-color: var(--cobalt, #79AEF2);
  color: var(--cobalt, #79AEF2);
}
[data-theme="dark"] .wb-chip.is-active,
[data-theme="dark"] .wb-letter.is-active,
[data-theme="dark"] .wb-tab.is-active {
  background: var(--cobalt, #79AEF2);
  border-color: var(--cobalt, #79AEF2);
  color: #101419;
}
[data-theme="dark"] .eco-pill--green { background: rgba(73, 184, 174, 0.16); color: #5DD2C7; border-color: rgba(73, 184, 174, 0.40); }
[data-theme="dark"] .eco-pill--yellow { background: rgba(233, 166, 77, 0.16); color: #F3B962; border-color: rgba(233, 166, 77, 0.40); }
[data-theme="dark"] .eco-pill--red { background: rgba(240, 122, 106, 0.16); color: #FF9485; border-color: rgba(240, 122, 106, 0.42); }
[data-theme="dark"] .eco-pill--blue { background: rgba(121, 174, 242, 0.16); color: #8FC0F9; border-color: rgba(121, 174, 242, 0.40); }
[data-theme="dark"] .calc-bar-track { background: #26303D; }
[data-theme="dark"] .ruler-tier--excellent { background: rgba(73, 184, 174, 0.14); border-color: rgba(73, 184, 174, 0.36); }
[data-theme="dark"] .ruler-tier--good { background: rgba(121, 174, 242, 0.14); border-color: rgba(121, 174, 242, 0.36); }
[data-theme="dark"] .ruler-tier--warn { background: rgba(233, 166, 77, 0.14); border-color: rgba(233, 166, 77, 0.36); }
[data-theme="dark"] .ruler-tier--bad { background: rgba(240, 122, 106, 0.14); border-color: rgba(240, 122, 106, 0.36); }
[data-theme="dark"] .ruler-redline { color: #F07A6A; border-top-color: #2A333E; }
"""

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#1C4A86"/>'
    '<path d="M5 17c2.4-7 4.8-7 7.2 0s4.8 7 7.2 0 4.8-7 7.6 0" '
    'fill="none" stroke="#FAF8F2" stroke-width="2.8" stroke-linecap="round"/>'
    "</svg>\n"
)

FALLBACK_HIGHLIGHT_JS = """/* Lightweight zero-CDN code copy + syntax helper (fallback when site_shell is absent) */
(function () {
  "use strict";
  function attachCopyButtons() {
    var pres = document.querySelectorAll("pre");
    for (var i = 0; i < pres.length; i++) {
      var pre = pres[i];
      if (pre.dataset.omniCopyBound) continue;
      pre.dataset.omniCopyBound = "1";
      var wrap = pre.parentElement;
      if (wrap && !wrap.classList.contains("omni-code-wrap")) {
        var box = document.createElement("div");
        box.className = "omni-code-wrap";
        wrap.insertBefore(box, pre);
        box.appendChild(pre);
        wrap = box;
      }
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "omni-code-copy";
      btn.textContent = "复制";
      (function (codePre, button) {
        button.addEventListener("click", function () {
          var txt = codePre.textContent || "";
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(txt).then(function () {
              button.textContent = "已复制";
              setTimeout(function () { button.textContent = "复制"; }, 1400);
            }, function () {});
          }
        });
      })(pre, btn);
      if (wrap) wrap.appendChild(btn);
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attachCopyButtons, { once: true });
  } else {
    attachCopyButtons();
  }
})();
"""

FALLBACK_SITE_HELPER_JS = """
/* Ensure ancestor <details> open for hash targets + glossary hover tooltips */
(function () {
  "use strict";
  function ensureArchiveOpenForTarget(el) {
    if (!el) return;
    var node = el;
    var opened = false;
    while (node && node !== document.body) {
      if (node.tagName === "DETAILS" && !node.open) {
        node.open = true;
        opened = true;
      }
      node = node.parentNode;
    }
    if (opened && typeof window.fitWideDisplayMath === "function") {
      requestAnimationFrame(function () { window.fitWideDisplayMath(); });
    }
  }
  window.ensureArchiveOpenForTarget = ensureArchiveOpenForTarget;

  function openHashTarget() {
    var raw = window.location.hash || "";
    if (!raw || raw.length < 2) return;
    var id = raw.slice(1);
    try { id = decodeURIComponent(id); } catch (_e) {}
    var el = document.getElementById(id);
    if (el) ensureArchiveOpenForTarget(el);
  }
  window.addEventListener("hashchange", openHashTarget);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", openHashTarget, { once: true });
  } else {
    openHashTarget();
  }

  /* Mutual exclusion for topnav dropdowns */
  document.addEventListener("click", function (e) {
    var dds = document.querySelectorAll("details.topnav-dropdown[open]");
    for (var i = 0; i < dds.length; i++) {
      if (!dds[i].contains(e.target)) dds[i].removeAttribute("open");
    }
  });

  /* Lightweight glossary hover tooltip on inline <code> matching glossary terms */
  var tipEl = null;
  function showTip(target, item) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.className = "omni-tooltip-pop";
      tipEl.hidden = true;
      document.body.appendChild(tipEl);
    }
    while (tipEl.firstChild) tipEl.removeChild(tipEl.firstChild);
    var st = document.createElement("strong");
    st.textContent = item.title || "";
    var p = document.createElement("div");
    p.textContent = item.def || "";
    tipEl.appendChild(st);
    tipEl.appendChild(p);
    var r = target.getBoundingClientRect();
    tipEl.style.left = Math.max(12, Math.min(window.innerWidth - 372, r.left)) + "px";
    tipEl.style.top = Math.min(window.innerHeight - 110, r.bottom + 8) + "px";
    tipEl.hidden = false;
  }
  function hideTip() {
    if (tipEl) tipEl.hidden = true;
  }
  document.addEventListener("mouseover", function (e) {
    var t = e.target;
    if (!t || t.tagName !== "CODE") return;
    var map = window.OMNI_GLOSSARY_DATA && window.OMNI_GLOSSARY_DATA.tooltip_map;
    if (!map) return;
    var key = (t.textContent || "").trim();
    if (key && Object.prototype.hasOwnProperty.call(map, key)) {
      showTip(t, map[key]);
    }
  });
  document.addEventListener("mouseout", function (e) {
    if (e.target && e.target.tagName === "CODE") hideTip();
  });
})();
"""

GLOSSARY_APP_JS = r"""/* Interactive Glossary & Symbol Collision App (pure DOM API, zero innerHTML) */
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

  /* Safe serialized MathJax typesetter for dynamically rendered cards & rules */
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
    } catch (_e) {
      /* ignore detached-node cleanup errors */
    }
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
        title: t.zh,
        en: t.en,
        def: t.def_zh,
        ref: t.ref,
        url: t.url,
        cat: t.cat,
        initial: t.initial || "#",
        searchBlob: norm(t.num + " " + t.zh + " " + t.en + " " + t.abbr + " " + t.def_zh + " " + (t.plain || "") + " " + t.ref)
      });
    }
    var cols = Array.isArray(data.collisions) ? data.collisions : [];
    for (var c = 0; c < cols.length; c++) {
      var col = cols[c];
      items.push({
        kind: "collision",
        id: col.id,
        badge: "撞车警示",
        subBadge: col.symbol,
        title: "高频易混符号：" + (col.symbol_tex || col.symbol),
        en: "跨领域冲突：" + col.conflict,
        def: "本书唯一消歧约定：" + col.canonical,
        ref: col.chapters,
        url: col.url,
        cat: "symbols",
        initial: col.initial || "#",
        searchBlob: norm(col.symbol + " " + col.conflict + " " + col.canonical + " " + (col.plain || "") + " " + col.chapters + " 撞车 符号 collision")
      });
    }
    var syms = Array.isArray(data.symbols) ? data.symbols : [];
    for (var s = 0; s < syms.length; s++) {
      var sym = syms[s];
      items.push({
        kind: "symbol",
        id: sym.id,
        badge: "核心符号",
        subBadge: sym.symbol,
        title: (sym.symbol_tex || sym.symbol) + " — " + sym.meaning,
        en: sym.domain || "",
        def: "典型单位与数值锚点：" + (sym.anchor || "见附录 A"),
        ref: sym.ref,
        url: sym.url,
        cat: "symbols",
        initial: sym.initial || "#",
        searchBlob: norm(sym.symbol + " " + sym.meaning + " " + sym.anchor + " " + (sym.plain || "") + " " + sym.ref + " " + sym.domain)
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
        btn.textContent = catInfo.label_zh + " (" + cnt + ")";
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
        btn.textContent = L === "ALL" ? "全部" : L;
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
      "当前显示 " + matched.length + " / " + ALL_ITEMS.length + " 条（含 " +
      (data.counts ? data.counts.terms : 0) + " 条术语 + " +
      (data.counts ? data.counts.symbols : 0) + " 个核心符号 + " +
      (data.counts ? data.counts.collisions : 0) + " 组撞车警示）";

    if (!matched.length) {
      var empty = document.createElement("p");
      empty.textContent = "未找到匹配词条，请清空筛选或尝试英文缩写（如 RVQ / OT-CFM / GRPO / FOA）。";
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

      if (item.en) {
        var enEl = document.createElement("div");
        enEl.className = "gl-en";
        enEl.textContent = item.en;
        card.appendChild(enEl);
      }

      var defEl = document.createElement("p");
      defEl.className = "gl-def";
      defEl.textContent = item.def;
      card.appendChild(defEl);

      var foot = document.createElement("div");
      foot.className = "gl-foot";
      var refSpan = document.createElement("span");
      refSpan.textContent = "归属：" + (item.ref || "全书");
      foot.appendChild(refSpan);
      if (item.url) {
        var link = document.createElement("a");
        link.href = item.url;
        link.textContent = "前往对应章节 →";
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

ECOSYSTEM_APP_JS = r"""/* Interactive 5-Tab Ecosystem Workbench & 3-Track Live Cost Calculator (pure DOM API) */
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
    permissive: { label: "宽松商用", cls: "eco-pill--green" },
    weak_copyleft: { label: "弱著佐权", cls: "eco-pill--yellow" },
    community_threshold: { label: "营收门槛", cls: "eco-pill--yellow" },
    strong_copyleft: { label: "强著佐权 GPL/AGPL", cls: "eco-pill--red" },
    non_commercial_research: { label: "仅限非商研究", cls: "eco-pill--red" }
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
      repoStatus.textContent = "命中 " + hits.length + " / " + repos.length + " 个上游锁定仓库（信息截止 " + data.cutoff_date + "）";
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
      licText.textContent = "代码: " + item.code_license + " | 权重: " + item.weight_license;
      tdLic.appendChild(licText);
      tr.appendChild(tdLic);

      var tdCap = document.createElement("td");
      tdCap.textContent = item.capabilities + (item.notes ? "（备注：" + item.notes + "）" : "");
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
      p1.textContent = "归属章节：" + mat.chapter_ref + " ｜ 数据集与划分：" + (mat.protocol.dataset || "见原表");
      var p2 = document.createElement("p");
      p2.textContent = "指标口径：" + (mat.protocol.metric || "—") + " ｜ 基线：" + (mat.protocol.baseline || "—");
      var p3 = document.createElement("p");
      p3.textContent = "同口径警示：" + (mat.protocol.caveat || "仅在相同测试集与推理条件下对比。");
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
    ALL: "全部红绿灯",
    red: "红灯 · 禁商/强传染",
    yellow: "黄灯 · 门槛/条款约束",
    green: "绿灯 · 商用友好"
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
      ["ALL", "代码层", "权重层", "数据层", "依赖层"].forEach(function (ly) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (licLayer === ly ? " is-active" : "");
        btn.textContent = ly === "ALL" ? "全部四层" : ly;
        btn.addEventListener("click", function () {
          licLayer = ly;
          Array.prototype.forEach.call(licLayerRow.children, function (b, idx) {
            b.classList.toggle("is-active", ["ALL", "代码层", "权重层", "数据层", "依赖层"][idx] === licLayer);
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
      pill.textContent = it.light === "red" ? "红灯" : (it.light === "yellow" ? "黄灯" : "绿灯");
      td1.appendChild(pill);
      tr.appendChild(td1);

      var td2 = document.createElement("td");
      td2.textContent = it.project;
      var lyDiv = document.createElement("div");
      lyDiv.className = "gl-en";
      lyDiv.textContent = "触发层：" + (it.layers || []).join(" / ") + " · 代码：" + it.code;
      td2.appendChild(lyDiv);
      tr.appendChild(td2);

      var td3 = document.createElement("td");
      td3.textContent = it.trap;
      tr.appendChild(td3);

      licBody.appendChild(tr);
    }
    if (licStatus) licStatus.textContent = "当前展示 " + shown + " / " + items.length + " 条四层许可红绿灯排查规则";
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
      shutdown: { txt: "已硬停服", cls: "eco-pill--red" },
      critical: { txt: "高危倒计时", cls: "eco-pill--red" },
      warn: { txt: "退市预警", cls: "eco-pill--yellow" },
      caution: { txt: "边界提醒", cls: "eco-pill--yellow" },
      active: { txt: "现役主力", cls: "eco-pill--green" }
    };
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var tr = document.createElement("tr");

      var tdSt = document.createElement("td");
      var bm = badgeText[it.urgency] || badgeText.active;
      var sp = document.createElement("span");
      sp.className = "eco-pill " + bm.cls;
      if (typeof it.days_left === "number") {
        sp.textContent = bm.txt + " · 剩 " + it.days_left + " 天";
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
      tdNote.textContent = (it.note || "") + (it.replacement ? " 【建议替代：" + it.replacement + "】" : "");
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
      "val-turns": K + " 轮",
      "val-turnsec": turnSec + " 秒/轮（总计 " + ((K * turnSec) / 60).toFixed(1) + " 分钟）",
      "val-cache": cachePct + "%",
      "val-standby": standbyPct + "%",
      "val-monthly": Math.round(monthlyMins / 10000) + " 万分钟/月"
    };
    Object.keys(lblMap).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.textContent = lblMap[id];
    });

    var callMins = Math.max(0.5, (K * turnSec) / 60.0);
    var activeFrac = Math.max(0.2, 1.0 - standbyPct / 100.0);
    var standbyFrac = 1.0 - activeFrac;

    /* Track A: gemini-live-1 token + implicit context cache model */
    var tokPerSec = 32.0;
    var userTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysPromptTok = 1000.0;
    /* Cumulative context replay across K turns: O(K^2) prefix growth mitigated by cachePct */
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

    var geminiLive1NoCache = 0.0;
    var rawReplay = 0.0;
    for (var t2 = 1; t2 <= K; t2++) {
      rawReplay += sysPromptTok + (t2 - 1) * (userTokPerTurn + sysTokPerTurn) + userTokPerTurn;
    }
    geminiLive1NoCache = ((rawReplay / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins + (videoOn ? 0.015 : 0.0);

    /* Track B: per-second linear full-duplex APIs */
    var geminiDuplex1 = activeFrac * (videoOn ? 0.105 : 0.09) + standbyFrac * 0.02;
    var gptLive12 = activeFrac * (videoOn ? 0.07 : 0.05) + standbyFrac * 0.02 + 0.008;
    var metaMuse = activeFrac * 0.02 + standbyFrac * 0.008;
    var xaiGrok = activeFrac * 0.08 + standbyFrac * 0.02;

    /* Track C: self-hosted GPU (Dual-GPU HA vs single floor) */
    var sh = data.pricing_tracks.self_hosted || {};
    var fixedMonth = (sh.mlops_fte_usd_per_month || 15000) + (dualHa ? (sh.dual_gpu_ha_fixed_usd_per_month || 3600) : 0);
    var marginal = sh.marginal_compute_transport_usd_per_min || 0.006;
    var selfHostPerMin = fixedMonth / Math.max(1000, monthlyMins) + marginal;

    var rows = [
      {
        name: "Meta Muse Realtime Voice（纯语音按秒）",
        cost: metaMuse,
        detail: videoOn ? "仅支持纯语音全双工（不含原生视频输入）· $0.02/min + 异步委派" : "按秒线性 $0.02/min，不随轮次 K 膨胀",
        noteVideoNA: videoOn
      },
      {
        name: "Google gemini-live-1（Token + " + cachePct + "% 隐式缓存）",
        cost: geminiLive1PerMin,
        detail: "若关缓存（0%）同参数将涨至 " + fmtUsd(geminiLive1NoCache) + "/min" + (videoOn ? "（含 1 FPS 视频 $0.015/min）" : "")
      },
      {
        name: "OpenAI gpt-live-1.2（" + (videoOn ? "音视频 $0.07/min" : "纯音频 $0.05/min") + " + 后端 LLM）",
        cost: gptLive12,
        detail: "前端按秒 + 待机 $0.02/min + 后端缓存 LLM 约 $0.008/min"
      },
      {
        name: "xAI Grok Voice 3.0（按秒 $0.08/min）",
        cost: xaiGrok,
        detail: "含 ZDR 零留存 / DTMF / 远程 MCP" + (videoOn ? "（纯语音，不含视频）" : "")
      },
      {
        name: "Google gemini-live-duplex-1（" + (videoOn ? "音视频 $0.105/min" : "纯音频 $0.09/min") + "）",
        cost: geminiDuplex1,
        detail: "真全双工按秒线性计费 + 待机 $0.02/min（不含后台思考 token）"
      },
      {
        name: "自建开源全模态（" + (dualHa ? "双卡 HA 固定 " : "理论单卡下限 ") + fmtMoney(fixedMonth) + "/月）",
        cost: selfHostPerMin,
        detail: "按月通话 " + Math.round(monthlyMins / 10000) + " 万分钟摊薄 + 边际算力传输 " + fmtUsd(marginal) + "/min"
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
      val.textContent = fmtUsd(item.cost) + " / 分钟（月账单约 " + fmtMoney(item.cost * monthlyMins) + "）";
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
          td3.textContent = "自建永不回本（API 低于边际成本）";
        } else {
          var mStar = Math.ceil(fixedMonth / diff);
          var verdict = monthlyMins >= mStar ? "当前规模：自建更省" : "当前规模：用 API 更省";
          td3.textContent = Math.round(mStar).toLocaleString("en-US") + " 分钟/月（" + verdict + "）";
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
      dir.textContent = m.direction + " · 单位：" + m.unit;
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
      rl.textContent = "评测红线：" + m.redline + " ";
      if (m.chapter_url) {
        var a = document.createElement("a");
        a.href = m.chapter_url;
        a.textContent = "查看对应章节 →";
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
      title: "原生全双工实时 API（gpt-live-1.2 / gemini-live-duplex-1 / Meta Muse）",
      badge: "亚 400 ms 首选",
      summary: "纯语音高并发首选 Meta Muse ($0.02/min) 或 gemini-live-1 + 95% 隐式缓存；需要 1 FPS 屏幕/视频与原生抢话回滚优先 gpt-live-1.2 ($0.07/min) 或 gemini-live-duplex-1 ($0.105/min)。",
      guard: "上线前务必在实机扬声器验证 NLMS-AEC（ERLE >= 25 dB），并按客户端 played_ms 回滚未播上下文。",
      links: [["第 18 章全双工", "18_full-duplex-16step-webrtc-svad.html"], ["第 21 章成本账本", "21_voice-agents-frameworks-edge-cases.html"], ["HB-07 实战", "research/07_capstone_voice_agent_and_omni_sft.html"]]
    },
    {
      task: "voice-agent",
      latency: "sub-400",
      deploy: "self-host-commercial",
      title: "开源商用级全双工自建（Moshi / PersonaPlex / Qwen-Omni + Gander / LiveKit）",
      badge: "私有化商用",
      summary: "采用 12.5 Hz 因果 Codec + Thinker-Talker 双流自建，单卡 A100/H100 结合异构量化（骨干 W4A16/INT8 + 声码器尾段 FP32）稳控 < 350 ms。",
      guard: "月通话量超过约 30–50 万分钟后双卡 HA 固定成本方低于商用 API；商用前先过 Tab 4 四层许可红绿灯。",
      links: [["第 12 章多流主干", "12_omni-backbone-tmrope-deltanet.html"], ["第 22 章流式部署", "22_streaming-serving-quant-rollback.html"], ["HB-04 服务化", "research/04_serving_edge_and_voice_agents.html"]]
    },
    {
      task: "asr-subtitle",
      latency: "any",
      deploy: "any",
      title: "高准确多语 ASR / 同传管线（Qwen3-ASR / FireRedASR / Parakeet-TDT / Voxtral 3.1）",
      badge: "听写与同传",
      summary: "低延迟字幕用 RNN-T / TDT 流式模型（Parakeet-TDT / Voxtral Realtime 3.1）；离线高精多语与中英混说优先 Qwen3-ASR 或 FireRedASR + 文本后处理稳定器。",
      guard: "跨模型比较必须锁死同一 Whisper Normalizer，中英混说一律报 MER 而非单一 WER。",
      links: [["第 6–8 章 ASR 与同传", "06_streaming-asr-core-algorithms.html"], ["第 31 章评测红线", "31_eval-principles-anti-shortcuts.html"]]
    },
    {
      task: "tts-clone",
      latency: "any",
      deploy: "any",
      title: "高自然度零样本克隆与流式 TTS（CosyVoice / F5-TTS / VoxCPM2 / VibeVoice）",
      badge: "发声与克隆",
      summary: "极速首包选因果流式自回归 + 少步 OT-CFM 声码器；长文多角色有声书与播客选连续潜空间 / 对话式 TTS（如 VibeVoice / Fish Speech S2）。",
      guard: "对比说话人相似度锁定 SIM-o（原参考波形），并严禁将非商权重直接带入商用管线。",
      links: [["第 17 章语音输出", "17_pluggable-speech-output-codecs.html"], ["第 35 章声学生成", "35_elective-modern-acoustic-generation.html"]]
    },
    {
      task: "audio-reasoning",
      latency: "any",
      deploy: "any",
      title: "通用音频理解、副语言与声学推理（Audio Flamingo 3 / Step-Audio-R1 / Qwen-Omni）",
      badge: "副语言与推理",
      summary: "反讽、情绪、环境声事件与长录音推理须保留高保真声学编码器而非走 ASR 文本窄口；注意 Audio-CoT 存在倒置缩放拐点，不宜盲目拉长思考链。",
      guard: "在真实背景噪声与多声源叠加下做盲听核验，避免纯文本先验猜题虚高。",
      links: [["第 15 章声学推理", "15_acoustic-reasoning-long-memory.html"], ["第 31 章评测原则", "31_eval-principles-anti-shortcuts.html"]]
    },
    {
      task: "music-av",
      latency: "any",
      deploy: "any",
      title: "音乐、Foley 音效与原生音画同步（ACE-Step 1.5 / YuE2 / MMAudio / Meta SAM Audio）",
      badge: "音乐与音画",
      summary: "整曲生成选 DiT + 语义节拍锚定（ACE-Step / YuE2）；视频配音选同步帧条件模型（MMAudio / ThinkSound）；指令式人声/器乐分离优先 Meta SAM Audio。",
      guard: "遵循 ITU-R BT.1359 不对称唇音容限（音频提前 > +45 ms 即明显出戏），并核查音频训练语料版权边界。",
      links: [["第 36 章音乐与音画", "36_elective-music-sfx-av-separation.html"], ["第 37 章空间与具身", "37_elective-spatial-arrays-avatars-embodied.html"]]
    }
  ];

  function renderWizard() {
    if (!wizResult) return;
    clear(wizResult);
    var t = wizTask ? wizTask.value : "voice-agent";
    var l = wizLatency ? wizLatency.value : "sub-400";
    var d = wizDeploy ? wizDeploy.value : "cloud-api";
    var picks = WIZARD_RECIPES.filter(function (r) {
      if (r.task !== t) return false;
      if (r.latency !== "any" && l !== "any" && r.latency !== l && t === "voice-agent" && l === "sub-400") return true;
      return (r.deploy === "any" || r.deploy === d);
    });
    if (!picks.length) {
      picks = WIZARD_RECIPES.filter(function (r) { return r.task === t; });
    }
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
      p2.textContent = "工程避坑红线：" + rec.guard;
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

  /* ---- Tab 2 Extra: Commercial Rate Reference Tables ---- */
  function renderPricingRefTables() {
    var box = document.getElementById("pricing-ref-tables");
    if (!box || !data.pricing_tracks || !data.pricing_tracks.reference_tables) return;
    clear(box);
    var ref = data.pricing_tracks.reference_tables;
    var groups = [
      { key: "architecture_comparison", title: "主流语音架构每分钟成本参考" },
      { key: "streaming_stt", title: "流式 STT 商业 API 单价参考" },
      { key: "streaming_tts", title: "流式 TTS 商业 API 单价参考" }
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

  /* ---- Tab 6 Extra: Changelog Timeline ---- */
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

  /* Bind events */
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

V2_OVERRIDES_CSS = """/* 2.0 Architecture UI Extensions: 6-Group Accordion Sidebar, Labs Hub, 6-Tab Wizard */
body.course-page #main-content {
  max-width: none;
  width: 100%;
  margin: 0;
  padding: 0;
  background: transparent;
  border: 0;
  border-radius: 0;
}
body.course-page .footer-meta {
  max-width: 1180px;
  width: min(100% - 48px, 1180px);
  margin: 0 auto 2.2rem;
  padding: 1rem .25rem 0;
}

/* Sidebar Track Slot & Progress Bar */
.sidebar-track-slot {
  margin: 6px 4px 10px;
  padding: 8px;
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.09);
}
.sidebar-track-pills {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 4px;
}
.sidebar-track-pill {
  appearance: none;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: transparent;
  color: #B7C3D0;
  border-radius: 5px;
  padding: 4px 3px;
  font: inherit;
  font-size: 11px;
  font-weight: 650;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.14s, color 0.14s, border-color 0.14s;
}
.sidebar-track-pill:hover { color: #FFFFFF; border-color: rgba(121, 174, 242, 0.65); }
.sidebar-track-pill.is-active {
  background: #2C5E9E;
  border-color: #5E97DD;
  color: #FFFFFF;
}
.sidebar-progress {
  margin-top: 7px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.sidebar-progress-text {
  font-size: 11px;
  color: #9FB0C2;
  font-variant-numeric: tabular-nums;
}
.sidebar-progress-bar {
  display: block;
  height: 5px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.10);
  overflow: hidden;
}
.sidebar-progress-bar > span {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: #49B8AE;
  transition: width 0.2s ease;
}

/* 6-Group Collapsible Accordion */
.sidebar .nav-group {
  margin: 4px 2px;
  border-radius: 7px;
  border: 1px solid rgba(255, 255, 255, 0.07);
  background: rgba(255, 255, 255, 0.025);
}
.sidebar .nav-group[open] {
  border-color: rgba(121, 174, 242, 0.26);
  background: rgba(255, 255, 255, 0.04);
}
.sidebar .nav-group-summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 7px 8px;
  cursor: pointer;
  list-style: none;
  font-size: 12px;
  font-weight: 700;
  color: #E7EDF4;
  user-select: none;
}
.sidebar .nav-group-summary::-webkit-details-marker { display: none; }
.sidebar .nav-group-summary::before {
  content: "▸";
  font-size: 11px;
  color: #94A6BA;
  transition: transform 0.14s ease;
  flex-shrink: 0;
}
.sidebar .nav-group[open] > .nav-group-summary::before {
  transform: rotate(90deg);
  color: #79AEF2;
}
.sidebar .nav-group-title { flex: 1 1 auto; min-width: 0; line-height: 1.32; }
.sidebar .nav-group-count {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px;
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
  color: #A8B6C6;
}
.sidebar .nav-group > .nav-list {
  padding: 2px 4px 6px;
}
.sidebar .nav-list li.is-track-dim > a {
  opacity: 0.42;
}
.sidebar .nav-list li.is-visited > a::after {
  content: " ✓";
  color: #49B8AE;
  font-weight: 700;
}

/* Bottom Fixed Shortcuts */
.sidebar-shortcuts {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid rgba(255, 255, 255, 0.12);
}
.sidebar-shortcuts-title {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #E37C6A;
  padding: 2px 8px 6px;
}
.sidebar-shortcut-list a {
  font-weight: 600;
}
.sidebar .nav-group--compact { margin-top: 8px; }

/* Labs Hub Page (site/labs.html & site_en/labs.html) */
.labs-grid,
.toys-grid,
.v2-audio-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr));
  gap: 14px;
  margin: 14px 0 24px;
}
.lab-hub-card,
.toy-card,
.v2-audio-card {
  background: var(--panel, #FFFFFF);
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 10px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.lab-hub-card { border-left: 4px solid var(--accent, #1F5A92); }
.lab-hub-card[data-lab-kind="sim"] { border-left-color: var(--ok, #237263); }
.lab-hub-card[hidden] { display: none !important; }
.lab-hub-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}
.lab-hub-card h3,
.toy-card h3,
.v2-audio-card h3 {
  margin: 0;
  font-size: 1rem;
  line-height: 1.35;
}
.lab-hub-card p,
.toy-card p,
.v2-audio-card p {
  margin: 0;
  font-size: .86rem;
  color: var(--muted, #5A554D);
  line-height: 1.54;
}
.lab-hub-foot,
.toy-foot {
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px dashed var(--line, #DDD7CB);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: .82rem;
}
.lab-open-btn {
  display: inline-flex;
  align-items: center;
  padding: 5px 12px;
  border-radius: 7px;
  background: var(--accent, #1F5A92);
  color: #FFFFFF !important;
  font-weight: 680;
  text-decoration: none;
  font-size: .82rem;
}
.lab-open-btn:hover { opacity: 0.92; }
.toy-cmd-row {
  display: flex;
  align-items: center;
  gap: 6px;
  background: var(--code-bg, #F3EFE6);
  border: 1px solid var(--line, #DDD7CB);
  border-radius: 7px;
  padding: 6px 8px;
}
.toy-cmd-row code {
  flex: 1 1 auto;
  min-width: 0;
  background: transparent;
  padding: 0;
  font-size: .78rem;
  overflow-x: auto;
  white-space: nowrap;
}
.toy-copy-btn {
  flex-shrink: 0;
  appearance: none;
  border: 1px solid var(--line, #DDD7CB);
  background: var(--panel, #FFFFFF);
  color: var(--ink, #1C1E21);
  border-radius: 5px;
  padding: 3px 8px;
  font: inherit;
  font-size: .75rem;
  font-weight: 650;
  cursor: pointer;
}
.toy-copy-btn:hover { border-color: var(--accent, #1F5A92); color: var(--accent, #1F5A92); }
.v2-audio-card audio { width: 100%; height: 36px; margin-top: 2px; }
.v2-audio-meta {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: .74rem;
  color: var(--muted, #5A554D);
}

/* Ecosystem 6-Tab Wizard & Changelog */
.eco-wizard-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 12px;
  padding: 14px 16px;
  border-radius: 10px;
  background: var(--panel-soft, #FAF8F3);
  border: 1px solid var(--line, #DDD7CB);
  margin: 10px 0 16px;
}
.eco-wizard-field { display: flex; flex-direction: column; gap: 5px; font-size: .85rem; font-weight: 650; }
.eco-wizard-result { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; }
.eco-wizard-card {
  background: var(--panel, #FFFFFF);
  border: 1px solid var(--line, #DDD7CB);
  border-left: 4px solid var(--accent, #1F5A92);
  border-radius: 9px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.eco-wizard-card h3 { margin: 0; font-size: 1.02rem; }
.eco-wizard-links { display: flex; flex-wrap: wrap; gap: 8px; }
.eco-wizard-links a {
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--panel-soft, #FAF8F3);
  border: 1px solid var(--line, #DDD7CB);
  font-size: .8rem;
  font-weight: 650;
  text-decoration: none;
}
.eco-changelog-list { margin: 8px 0 18px; padding-left: 1.2rem; font-size: .86rem; line-height: 1.62; }
.eco-changelog-list li { margin: 5px 0; }

/* Labs Top Banner to System Architecture Museum */
.labs-arch-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 14px;
  margin: 0 0 1.25rem;
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid var(--cobalt-border, #BCCFE9);
  border-left: 4px solid var(--accent, #1F5A92);
  background: var(--cobalt-soft, #E9F0FA);
}
.labs-arch-banner-copy {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
  flex: 1 1 280px;
}
.labs-arch-banner-copy strong {
  font-size: .95rem;
  color: var(--ink, #1C1E21);
}
.labs-arch-banner-copy span {
  font-size: .84rem;
  color: var(--muted, #5A554D);
  line-height: 1.48;
}
.labs-arch-banner-cta {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 14px;
  border-radius: 8px;
  background: var(--accent, #1F5A92);
  color: #FFFFFF !important;
  font-size: .85rem;
  font-weight: 680;
  text-decoration: none;
  white-space: nowrap;
}
.labs-arch-banner-cta:hover { opacity: 0.92; }

/* Dark Mode for V2 Extensions */
[data-theme="dark"] .labs-arch-banner {
  background: rgba(31, 90, 146, 0.16);
  border-color: rgba(121, 174, 242, 0.36);
}
[data-theme="dark"] .labs-arch-banner-copy strong { color: #EAE6DC; }
[data-theme="dark"] .labs-arch-banner-copy span { color: #B8C4D4; }
[data-theme="dark"] .lab-hub-card,
[data-theme="dark"] .toy-card,
[data-theme="dark"] .v2-audio-card,
[data-theme="dark"] .eco-wizard-card {
  background: var(--bg-panel, #171D25);
  border-color: var(--line, #2A333E);
  color: var(--ink, #EAE6DC);
}
[data-theme="dark"] .eco-wizard-controls {
  background: var(--bg-soft, #1C242E);
  border-color: var(--line, #2A333E);
}
[data-theme="dark"] .toy-cmd-row {
  background: #12171E;
  border-color: #2E3A49;
}
[data-theme="dark"] .toy-copy-btn {
  background: #1C242E;
  border-color: #3E4B5B;
  color: #EAE6DC;
}
[data-theme="dark"] .eco-wizard-links a {
  background: #1C242E;
  border-color: #364456;
  color: #8FC0F9;
}

/* Primary-paper figures (figures/papers/): horizontal scroll wrapper & fullscreen zoomable hint */
.book-figure-scroll {
  overflow-x: auto;
  max-width: 100%;
  -webkit-overflow-scrolling: touch;
  padding-bottom: 4px;
}
.book-figure-scroll:focus-visible {
  outline: 2.5px solid var(--accent-warm, #B45309);
  outline-offset: 2px;
  border-radius: 6px;
}
.book-figure--paper img.paper-figure-zoom {
  cursor: zoom-in;
  max-width: 100%;
  height: auto;
}
.book-figure--ultrawide .book-figure-scroll img.paper-figure-zoom {
  max-width: none;
  width: auto;
  min-height: 220px;
  height: clamp(220px, 34vh, 360px);
}
.book-figure .figure-original-link {
  display: inline-block;
  margin-left: 6px;
  font-size: .82rem;
  font-weight: 600;
  white-space: nowrap;
}
@media print {
  .book-figure-scroll { overflow: visible !important; }
  .book-figure--ultrawide .book-figure-scroll img.paper-figure-zoom {
    max-width: 100% !important;
    min-height: 0 !important;
    height: auto !important;
  }
}
"""

V2_SHELL_ENHANCER_JS = r"""/* Sidebar Track Filter, Progress Tracking (omni_progress_v1) & Labs Hub Filter */
(function () {
  "use strict";
  var PROGRESS_KEY = "omni_progress_v1";
  var TRACK_COMPAT_KEY = "omni_guided_track";
  var isEn = (document.documentElement.getAttribute("data-lang") || "").toLowerCase() === "en";

  var V3_ALIAS_MAP = {
    zero_ramp: "zero_ramp",
    llm_builder: "llm_builder",
    tech_lead: "tech_lead",
    full_research: "full_research",
    sprint: "tech_lead",
    weekend: "tech_lead",
    builder: "llm_builder",
    agent: "llm_builder",
    research: "full_research",
    all: "full_research"
  };

  var V2_ALIAS_MAP = {
    weekend: "weekend",
    agent: "agent",
    research: "research",
    sprint: "weekend",
    tech_lead: "weekend",
    builder: "agent",
    llm_builder: "agent",
    zero_ramp: "agent",
    full_research: "research",
    all: "research"
  };

  function getSiteTracksMap() {
    var raw = window.OMNI_SITE_TRACKS;
    return (raw && typeof raw === "object" && Object.keys(raw).length > 0) ? raw : null;
  }

  function getDefaultFullTrackId() {
    var map = getSiteTracksMap();
    if (map && map.full_research) return "full_research";
    if (map && map.research) return "research";
    return "full_research";
  }

  function normalizeCanonicalTrack(rawId) {
    var clean = String(rawId || "").toLowerCase().trim();
    if (!clean) return "";
    var map = getSiteTracksMap();
    if (map) {
      if (map[clean]) return clean;
      var v3c = V3_ALIAS_MAP[clean];
      if (v3c && map[v3c]) return v3c;
      var v2c = V2_ALIAS_MAP[clean];
      if (v2c && map[v2c]) return v2c;
      return "";
    }
    return V3_ALIAS_MAP[clean] || "";
  }

  function mergeUniqueStrings(lists) {
    var out = [];
    var seen = Object.create(null);
    for (var i = 0; i < lists.length; i++) {
      var arr = lists[i];
      if (!Array.isArray(arr)) continue;
      for (var j = 0; j < arr.length; j++) {
        var item = String(arr[j] || "").trim();
        if (item && !seen[item]) {
          seen[item] = true;
          out.push(item);
        }
      }
    }
    return out;
  }

  function readProgress() {
    try {
      var raw = localStorage.getItem(PROGRESS_KEY);
      if (!raw) return {};
      var parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_e) {
      return {};
    }
  }

  function resolveSavedTrack(prog) {
    var raw = (prog && (prog.track || prog.activeTrack)) || "";
    if (!raw) {
      try { raw = localStorage.getItem(TRACK_COMPAT_KEY) || ""; } catch (_e) {}
    }
    return normalizeCanonicalTrack(raw) || getDefaultFullTrackId();
  }

  function writeProgress(patch, opts) {
    var prev = readProgress();
    var next = Object.assign({ version: 1 }, prev, patch || {});
    var rawTrack = (patch && (patch.track || patch.activeTrack)) || prev.track || prev.activeTrack || "";
    var normTrack = normalizeCanonicalTrack(rawTrack);
    if (normTrack) {
      next.track = normTrack;
      next.activeTrack = normTrack;
      var map = getSiteTracksMap();
      if (map && map[normTrack] && Array.isArray(map[normTrack].chapters)) {
        next.trackStops = map[normTrack].chapters.slice();
      }
    }
    var prevVisited = Array.isArray(prev.visited) ? prev.visited : [];
    var patchVisited = patch && Array.isArray(patch.visited) ? patch.visited : [];
    var prevCompleted = mergeUniqueStrings([prev.completedChapters, prev.completed]);
    var patchCompleted = mergeUniqueStrings([patch && patch.completedChapters, patch && patch.completed]);
    next.completedChapters = mergeUniqueStrings([prevCompleted, patchCompleted]);
    next.completed = next.completedChapters.slice();
    next.visited = mergeUniqueStrings([prevVisited, patchVisited, next.completedChapters]);

    var page = (patch && patch.lastPage) || (patch && patch.lastVisited && patch.lastVisited.page) || next.lastPage || (next.lastVisited && next.lastVisited.page) || "";
    var title = (patch && patch.lastTitle) || (patch && patch.lastVisited && patch.lastVisited.title) || next.lastTitle || (next.lastVisited && next.lastVisited.title) || "";
    if (page) {
      next.lastPage = page;
      if (title) next.lastTitle = title;
      var prevLv = prev.lastVisited && typeof prev.lastVisited === "object" ? prev.lastVisited : null;
      var keepScroll = (prevLv && prevLv.page === page && typeof prevLv.scrollPct === "number") ? prevLv.scrollPct : 0;
      var patchScroll = (patch && patch.lastVisited && typeof patch.lastVisited.scrollPct === "number") ? patch.lastVisited.scrollPct : keepScroll;
      next.lastVisited = {
        page: page,
        title: title || page,
        scrollPct: patchScroll,
        timestamp: Date.now()
      };
    }
    next.updatedAt = Date.now();
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      if (next.track) localStorage.setItem(TRACK_COMPAT_KEY, String(next.track));
    } catch (_e) {}
    if (!(opts && opts.silentEvent)) {
      try {
        window.dispatchEvent(new CustomEvent("omni:progress-change", {
          detail: { source: "v2-enhancer", track: next.track || "" }
        }));
      } catch (_e) {}
    }
    return next;
  }

  /* Record chapter/exercise/handbook visits cleanly (skip index.html so new visitors stay clean) */
  var pathName = (window.location.pathname || "").split("/").pop() || "";
  var isTrackablePage = /^(?:\d{2}[a-z]?_|ex\d{2}_)/.test(pathName) && pathName.endsWith(".html");
  if (isTrackablePage) {
    var cur = readProgress();
    var visited = mergeUniqueStrings([cur.visited, cur.completedChapters, [pathName]]);
    var h1 = document.querySelector(".main h1");
    var pageTitle = h1 ? (h1.textContent || "").trim() : document.title;
    writeProgress({ visited: visited, lastPage: pathName, lastTitle: pageTitle }, { silentEvent: true });
  }

  /* Sidebar Track Filter & Progress Slot */
  var trackSlot = document.querySelector("[data-sidebar-track-slot]");
  if (trackSlot) {
    var pills = Array.prototype.slice.call(trackSlot.querySelectorAll("[data-sidebar-track]"));
    var progText = trackSlot.querySelector("[data-sidebar-progress-text]");
    var progFill = trackSlot.querySelector("[data-sidebar-progress-fill]");
    var navItems = Array.prototype.slice.call(document.querySelectorAll(".sidebar .nav-list li[data-ch-id]"));
    var availablePillIds = pills.map(function (b) {
      return b.getAttribute("data-sidebar-track") || "";
    });

    function canonicalToPillId(canonicalId) {
      var norm = normalizeCanonicalTrack(canonicalId) || getDefaultFullTrackId();
      if (availablePillIds.indexOf(norm) !== -1) return norm;
      if (norm === "full_research" || norm === "research") {
        if (availablePillIds.indexOf("all") !== -1) return "all";
      }
      var map = getSiteTracksMap();
      if (map && map[norm] && map[norm].isFull && availablePillIds.indexOf("all") !== -1) {
        return "all";
      }
      return availablePillIds.indexOf("all") !== -1 ? "all" : (availablePillIds[0] || "all");
    }

    function pillToCanonicalId(pillId) {
      if (!pillId || pillId === "all") return getDefaultFullTrackId();
      return normalizeCanonicalTrack(pillId) || getDefaultFullTrackId();
    }

    function applySidebarTrack(canonicalTrackId) {
      var normTrack = normalizeCanonicalTrack(canonicalTrackId) || getDefaultFullTrackId();
      var activePillId = canonicalToPillId(normTrack);
      var prog = readProgress();
      var donePages = mergeUniqueStrings([prog.visited, prog.completedChapters]);
      var map = getSiteTracksMap();
      var trackObj = (map && map[normTrack]) ? map[normTrack] : null;
      var isFull = !trackObj ? (activePillId === "all") : Boolean(trackObj.isFull || normTrack === "full_research" || normTrack === "research");
      var trackChapters = (trackObj && Array.isArray(trackObj.chapters)) ? trackObj.chapters : null;
      var trackSet = null;
      if (trackChapters) {
        trackSet = Object.create(null);
        for (var t = 0; t < trackChapters.length; t++) trackSet[trackChapters[t]] = true;
      }

      for (var i = 0; i < pills.length; i++) {
        var active = pills[i].getAttribute("data-sidebar-track") === activePillId;
        pills[i].classList.toggle("is-active", active);
        pills[i].setAttribute("aria-pressed", active ? "true" : "false");
      }

      var navTotal = 0;
      var navDone = 0;
      for (var j = 0; j < navItems.length; j++) {
        var li = navItems[j];
        var tags = (li.getAttribute("data-tracks") || "").split(/\s+/);
        var chHtml = li.getAttribute("data-ch-html") || "";
        var inTrack = isFull || (trackSet ? Boolean(chHtml && trackSet[chHtml]) : (tags.indexOf(normTrack) !== -1 || tags.indexOf(activePillId) !== -1));
        li.classList.toggle("is-track-dim", !inTrack);
        var isDone = Boolean(chHtml && donePages.indexOf(chHtml) !== -1);
        li.classList.toggle("is-visited", isDone);
        if (inTrack) {
          navTotal += 1;
          if (isDone) navDone += 1;
        }
      }

      var total = trackChapters ? trackChapters.length : navTotal;
      var done = 0;
      if (trackChapters) {
        for (var c = 0; c < trackChapters.length; c++) {
          if (donePages.indexOf(trackChapters[c]) !== -1) done += 1;
        }
      } else {
        done = navDone;
      }
      var pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      if (progFill) progFill.style.width = pct + "%";
      if (progText) {
        progText.textContent = isEn
          ? ("Progress: " + done + " / " + total + " (" + pct + "%)")
          : ("已读进度：" + done + " / " + total + "（" + pct + "%）");
      }
    }

    applySidebarTrack(resolveSavedTrack(readProgress()));

    pills.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var pillId = btn.getAttribute("data-sidebar-track") || "all";
        var canonicalId = pillToCanonicalId(pillId);
        writeProgress({ track: canonicalId, activeTrack: canonicalId });
        applySidebarTrack(canonicalId);
      });
    });

    window.addEventListener("omni:progress-change", function (ev) {
      if (ev && ev.detail && ev.detail.source === "v2-enhancer") return;
      applySidebarTrack(resolveSavedTrack(readProgress()));
    });
    window.addEventListener("storage", function (ev) {
      if (ev && ev.key && ev.key !== PROGRESS_KEY && ev.key !== TRACK_COMPAT_KEY) return;
      applySidebarTrack(resolveSavedTrack(readProgress()));
    });
  }

  /* Labs Hub Filter Chips & Micro-Toy Command Copy */
  var labFilterRow = document.getElementById("labs-filter-row");
  if (labFilterRow) {
    var filterBtns = Array.prototype.slice.call(labFilterRow.querySelectorAll("[data-lab-filter]"));
    var labCards = Array.prototype.slice.call(document.querySelectorAll("[data-lab-card]"));
    var labStatus = document.getElementById("labs-filter-status");
    filterBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var key = btn.getAttribute("data-lab-filter") || "all";
        filterBtns.forEach(function (b) {
          var on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", on ? "true" : "false");
        });
        var shown = 0;
        labCards.forEach(function (card) {
          var tags = (card.getAttribute("data-lab-tags") || "").split(/\s+/);
          var match = key === "all" || tags.indexOf(key) !== -1;
          card.hidden = !match;
          if (match) shown += 1;
        });
        if (labStatus) {
          labStatus.textContent = isEn
            ? ("Showing " + shown + " / " + labCards.length + " interactive tools")
            : ("当前显示 " + shown + " / " + labCards.length + " 枚交互浏览器工具");
        }
      });
    });
  }

  var copyBtns = Array.prototype.slice.call(document.querySelectorAll("[data-copy-cmd]"));
  copyBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var cmd = btn.getAttribute("data-copy-cmd") || "";
      if (!cmd) return;
      var orig = btn.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmd).then(function () {
          btn.textContent = isEn ? "Copied" : "已复制";
          setTimeout(function () { btn.textContent = orig; }, 1300);
        }, function () {});
      }
    });
  });
})();
"""


def sync_audio_v2_assets(site_dir: Path, *, root: Path = ROOT) -> int:
    """Site HTML references repo-root ../assets/audio/v2/ directly; avoid triplicating 23 WAVs.

    Removes any stale site_dir/assets/audio/v2/ copy left by earlier builds and returns 0.
    """
    _ = root
    dst_dir = site_dir / "assets" / "audio" / "v2"
    if dst_dir.is_dir():
        shutil.rmtree(dst_dir, ignore_errors=True)
    return 0


def copy_shared_assets(
    site_dir: Path,
    manifest: dict,
    *,
    root: Path = ROOT,
    course_home: tuple[str, str, str] | None = None,
) -> dict[str, dict]:
    """Copy or synthesize shared site/assets/* files (delegating to site_shell when present)."""
    assets_dir = site_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Delegate to Slot W0-08 site_shell.copy_site_assets(site_dir) when available
    _call_shell_compat("copy_site_assets", site_dir)

    # 2. Graceful fallback for site.css, site.js, highlight.js, audio_peaks.json
    site_css_path = assets_dir / "site.css"
    if not site_css_path.is_file():
        site_css_path.write_text(SITE_CSS.strip() + "\n", encoding="utf-8")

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

    # 2b. Runtime tracks, counts SSOT, and PDF manifest globals
    write_site_runtime_data_js(assets_dir, manifest, english=False, root=root)

    # 3. Workbench CSS, 2.0 UI extensions, favicon & external-first interactive page scripts
    (assets_dir / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    (assets_dir / "workbench.css").write_text(WORKBENCH_CSS, encoding="utf-8")
    (assets_dir / "v2_overrides.css").write_text(V2_OVERRIDES_CSS, encoding="utf-8")
    (assets_dir / "v2_shell_enhancer.js").write_text(V2_SHELL_ENHANCER_JS, encoding="utf-8")

    ext_glossary = root / "scripts" / "site_assets" / "glossary_app.js"
    if ext_glossary.is_file():
        shutil.copy2(ext_glossary, assets_dir / "glossary_app.js")
    else:
        (assets_dir / "glossary_app.js").write_text(GLOSSARY_APP_JS, encoding="utf-8")

    ext_ecosystem = root / "scripts" / "site_assets" / "ecosystem_app.js"
    if ext_ecosystem.is_file():
        eco_js_src = ext_ecosystem.read_text(encoding="utf-8")
        (assets_dir / "ecosystem_app.js").write_text(
            _rewrite_js_chapter_links(eco_js_src, manifest),
            encoding="utf-8",
        )
    else:
        (assets_dir / "ecosystem_app.js").write_text(
            _rewrite_js_chapter_links(ECOSYSTEM_APP_JS, manifest),
            encoding="utf-8",
        )

    ext_architectures = root / "scripts" / "site_assets" / "architectures_app.js"
    if ext_architectures.is_file():
        shutil.copy2(ext_architectures, assets_dir / "architectures_app.js")

    # 4. Audio Pack v2 packaged assets
    sync_audio_v2_assets(site_dir, root=root)

    # 5. Externalize course_home CSS/JS so index.html stays lightweight
    if course_home is not None:
        _, home_css, home_js = course_home
        if home_css:
            (assets_dir / "home.css").write_text(home_css, encoding="utf-8")
        if home_js:
            (assets_dir / "home.js").write_text(home_js, encoding="utf-8")

    # 6. Compile glossary_data.js, ecosystem_data.js, labs_data.js, architectures_data.js
    bundle_sig = inspect.signature(site_data_bundle.build_data_bundles)
    if "include_architectures" in bundle_sig.parameters:
        return site_data_bundle.build_data_bundles(
            assets_dir,
            manifest=manifest,
            root=root,
            include_architectures=True,
        )
    bundles = site_data_bundle.build_data_bundles(assets_dir, manifest=manifest, root=root)
    if hasattr(site_data_bundle, "build_architectures_bundle"):
        bundles["architectures"] = site_data_bundle.build_architectures_bundle(
            assets_dir,
            root=root,
            lang="zh",
        )
    return bundles


def sync_figures_assets(
    site_dir: Path,
    *,
    root: Path = ROOT,
    copy_png: bool = False,
    copy_svg: bool = False,
) -> tuple[int, int]:
    """Optionally sync figures/svg/*.svg and figures/*.png into site/assets/figures/."""
    svg_copied = 0
    png_copied = 0
    if copy_svg:
        src_svg_dir = root / "figures" / "svg"
        if src_svg_dir.is_dir():
            dst_svg_dir = site_dir / "assets" / "figures" / "svg"
            dst_svg_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(src_svg_dir.glob("*.svg")):
                if p.is_file():
                    shutil.copy2(p, dst_svg_dir / p.name)
                    svg_copied += 1
    if copy_png:
        src_png_dir = root / "figures"
        if src_png_dir.is_dir():
            dst_png_dir = site_dir / "assets" / "figures"
            dst_png_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(src_png_dir.glob("*.png")):
                if p.is_file():
                    shutil.copy2(p, dst_png_dir / p.name)
                    png_copied += 1
    return svg_copied, png_copied


def _render_head_links(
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


def _render_body_scripts(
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
    if f'{resolved_prefix}site_search.js' not in base_scripts:
        parts.append(f'<script defer src="{resolved_prefix}site_search.js"></script>')
    return "\n".join(parts)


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
    course_home: tuple[str, str, str] | None = None,
    site_title: str = "全模态与语音语言模型教程",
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
        # Remove redundant secondary <header class="course-header"> on site/index.html
        # to eliminate 3+1 navigation bar stacking while keeping portable exports intact.
        course_html = COURSE_HEADER_STRIP_RE.sub("", raw_course_html, count=1)
        body_class = ' class="course-page"'
        if home_css and "assets/home.css" not in stylesheets:
            stylesheets.append("assets/home.css")
        if home_js and "assets/home.js" not in scripts:
            scripts.append("assets/home.js")
        if body_html.strip() and re.search(r"<h1\b", course_html, re.I):
            body_html = re.sub(r"<h1(\b[^>]*>.*?)</h1>", r"<h2\1</h2>", body_html, count=1, flags=re.S)

    if topbar_html is None:
        topbar_html = render_topbar(
            resolved_manifest,
            current_html,
            in_research=in_research,
            counterpart_rel=en_counterpart_rel,
            english=False,
            asset_prefix=prefix,
            page_depth=resolved_depth,
        )

    page_tools_block = ""
    want_page_tools = (course_home is None and load_mathjax) if show_page_tools is None else bool(show_page_tools)
    if want_page_tools:
        tools_html = _call_shell_compat("render_page_tools_bar", lang="zh")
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
    pdf_link_html = _render_pdf_download_link(resolved_manifest, prefix=prefix, english=False)
    breadcrumb_block = (
        ""
        if course_home is not None
        else (
            f'    <nav class="breadcrumb" aria-label="当前位置">\n'
            f'      <span><a href="{prefix}index.html">首页</a> / {escape(breadcrumb_label)}</span>\n'
            f'      <span class="lang-pill">\n'
            f'        <a href="{escape(en_counterpart_rel)}" lang="en" hreflang="en">English</a>\n'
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

    head_links = _render_head_links(
        prefix=prefix,
        extra_stylesheets=tuple(stylesheets),
        asset_prefix=prefix,
        page_depth=resolved_depth,
    )
    body_scripts = _render_body_scripts(
        prefix=prefix,
        extra_scripts=tuple(scripts),
        asset_prefix=prefix,
        page_depth=resolved_depth,
    )
    html_open = _render_html_open_tag(
        lang="zh",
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
<a class="skip-link" href="#main-content">跳至正文</a>
<div class="layout">
  <aside id="site-sidebar-rail" class="sidebar" aria-label="全书目录导航">
    {sidebar_html}
  </aside>
  <div class="page-col">
  {topbar_html}
  {main_open}{course_block}
{breadcrumb_block}{page_tools_block}{content_block}    {pager_html}
    <footer class="footer-meta">
      <div>信息更新截止：{escape(resolved_cutoff)}</div>
      <div>代码采用 MIT 许可，正文与插图采用 CC BY-NC-SA 4.0 许可 · <a href="{prefix}../THIRD_PARTY.md">第三方组件与真实音频原许可</a> · 构建指纹 <code>{digest}</code></div>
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


# ---------------------------------------------------------------------------
# Labs Hub Shared Metadata & Renderer (Browser Tools + 14 Micro-Toys + Audio Pack v2)
# ---------------------------------------------------------------------------


def _architectures_exhibit_count(*, root: Path = ROOT) -> int:
    ssot = root / "schema" / "architectures_ssot.json"
    if ssot.is_file():
        try:
            raw = json.loads(ssot.read_text(encoding="utf-8"))
            exhibits = raw.get("exhibits") or []
            if isinstance(exhibits, list) and exhibits:
                return len(exhibits)
        except Exception:
            pass
    return 59


def _collect_site_labs(
    manifest: dict,
    *,
    bundles: dict[str, dict] | None = None,
    root: Path = ROOT,
) -> tuple[list[dict], list[dict]]:
    """Collect authored browser labs + micro-simulators, merging any auto-discovered sim*.html."""
    full_labs: list[dict] = []
    micro_sims: list[dict] = []
    seen_files: set[str] = set()
    seen_ids: set[str] = set()
    retired_names = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if is_v3_or_v4_active(manifest)
        else set()
    )

    for lab in manifest.get("browser_labs", []):
        if not lab.get("authored"):
            continue
        rel = str(lab.get("file") or "").lstrip("/")
        lid = str(lab.get("id") or "").strip().lower()
        if not rel or rel in seen_files or Path(rel).name in retired_names:
            continue
        seen_files.add(rel)
        if lid:
            seen_ids.add(lid)
        full_labs.append(dict(lab))

    for sim in manifest.get("micro_simulators", []):
        if not sim.get("authored"):
            continue
        rel = str(sim.get("file") or "").lstrip("/")
        sid = str(sim.get("id") or "").strip().lower()
        if not rel or rel in seen_files or Path(rel).name in retired_names:
            continue
        seen_files.add(rel)
        if sid:
            seen_ids.add(sid)
        micro_sims.append(dict(sim))

    bundle_labs = ((bundles or {}).get("labs") or {}).get("labs") or []
    for rec in bundle_labs:
        if not isinstance(rec, dict) or not rec.get("authored", True):
            continue
        rel = str(rec.get("file") or "").lstrip("/")
        rid = str(rec.get("id") or "").strip().lower()
        if not rel or rel in seen_files or Path(rel).name in retired_names or (rid and rid in seen_ids):
            continue
        seen_files.add(rel)
        if rid:
            seen_ids.add(rid)
        if rid.startswith("lab"):
            full_labs.append(dict(rec))
        else:
            micro_sims.append(dict(rec))

    lab_dir = root / "assets" / "readme" / "lab"
    if lab_dir.is_dir():
        for sim_path in sorted(lab_dir.glob("sim*.html")):
            rel = f"assets/readme/lab/{sim_path.name}"
            if rel in seen_files or sim_path.name in retired_names:
                continue
            m_id = re.match(r"^(sim\d+)", sim_path.stem, re.I)
            sid = m_id.group(1).lower() if m_id else sim_path.stem.lower()
            if sid in seen_ids:
                continue
            seen_files.add(rel)
            seen_ids.add(sid)
            num_part = sid[3:] if sid.startswith("sim") and sid[3:].isdigit() else sid
            micro_sims.append(
                {
                    "id": sid,
                    "badge": f"Sim-{num_part}" if num_part != sid else sid,
                    "file": rel,
                    "title_zh": f"Sim-{num_part} 章节微模拟器",
                    "title_en": f"Sim-{num_part} Chapter Micro-Simulator",
                    "chapters": "",
                    "authored": True,
                }
            )

    return full_labs, micro_sims


def _resolve_lab_card_meta(
    item: dict,
    *,
    bundle_by_id: dict[str, dict],
    chapter_by_num: dict[int, str],
    manifest: dict | None = None,
) -> dict[str, str]:
    """Resolve card metadata for a browser lab or micro-simulator with dynamic v3/v4 route lookup."""
    lid = str(item.get("id") or "").strip().lower()
    if lid in LAB_META_BY_ID:
        meta = dict(LAB_META_BY_ID[lid])
        if manifest is not None:
            raw_href = meta.get("ch_href", "00_overview.html")
            resolved_href, ch_obj = resolve_chapter_route(manifest, raw_href, fallback=raw_href)
            meta["ch_href"] = resolved_href
            if resolved_href != raw_href and isinstance(ch_obj, dict):
                m_num = re.match(r"^(\d+)_", resolved_href)
                if m_num:
                    n = int(m_num.group(1))
                    meta["ch_zh"] = f"第 {n} 章"
                    meta["ch_en"] = f"Ch {n:02d}"
        return meta

    rec = bundle_by_id.get(lid) or {}
    chapters_str = str(item.get("chapters") or rec.get("chapters") or "").strip()
    ch_nums = [int(n) for n in re.findall(r"(?:Ch\s*|第\s*)(\d+)", chapters_str, re.I)]
    first_num = ch_nums[0] if ch_nums else None
    ch_href = chapter_by_num.get(first_num, "00_overview.html") if first_num is not None else "00_overview.html"
    if manifest is not None:
        ch_href = resolve_chapter_html(
            manifest,
            f"ch{first_num:02d}" if first_num is not None else ch_href,
            fallback=ch_href,
        )
    ch_zh = (
        f"第 {first_num} 章"
        if first_num is not None
        else (chapters_str or "正文")
    )
    if first_num in (0, 2, 3):
        topic = "codec"
    elif first_num in (4, 5, 6, 7, 8, 17):
        topic = "architecture"
    elif first_num in (9, 10, 11, 12, 13):
        topic = "duplex"
    elif first_num in (14, 15, 16, 18, 19, 20):
        topic = "deploy"
    else:
        topic = "architecture"

    desc_zh = str(
        item.get("summary_zh")
        or item.get("description")
        or rec.get("summary_zh")
        or ""
    ).strip()
    return {
        "topic": topic,
        "level_zh": str(item.get("level_zh") or "进阶"),
        "level_en": str(item.get("level_en") or "Intermediate"),
        "ch_href": ch_href,
        "ch_zh": ch_zh,
        "ch_en": f"Ch {first_num:02d}" if first_num is not None else (chapters_str or "Chapter"),
        "desc_zh": desc_zh,
        "desc_en": str(item.get("summary_en") or rec.get("summary_en") or "").strip(),
    }

LAB_META_BY_ID: dict[str, dict[str, str]] = {
    "lab01": {
        "topic": "codec",
        "level_zh": "入门",
        "level_en": "Beginner",
        "ch_href": "17_pluggable-speech-output-codecs.html",
        "ch_zh": "第 17 章",
        "ch_en": "Ch 17",
        "desc_zh": "拖动 RVQ 码本层数与比特率，实时听见金属电音、普通话四声拉平与 160 ms 硬切咔哒爆音。",
        "desc_en": "Sweep RVQ depth and bitrate to hear metallic artifacts, Mandarin tone flattening, and 160 ms hard-cut clicks.",
    },
    "lab02": {
        "topic": "architecture",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "12_omni-backbone-tmrope-deltanet.html",
        "ch_zh": "第 12 章",
        "ch_en": "Ch 12",
        "desc_zh": "交互排布 Delay Pattern 阶梯错位与 3D TMRoPE 时空时钟，对比音画同步与多流 KV 增长。",
        "desc_en": "Explore Delay Pattern staircases and 3D TMRoPE clocks across audio, text, and video streams.",
    },
    "lab03": {
        "topic": "architecture",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "35_elective-modern-acoustic-generation.html",
        "ch_zh": "第 35 章",
        "ch_en": "Ch 35",
        "desc_zh": "动态调节 OT-CFM 欧拉步数 NFE 与 CFG 引导强度 w，听清低 w 发闷与高 w 共振峰过冲。",
        "desc_en": "Adjust OT-CFM Euler NFE steps and CFG guidance w to compare muffled low-w vs. overshoot distortion.",
    },
    "lab04": {
        "topic": "duplex",
        "level_zh": "入门",
        "level_en": "Beginner",
        "ch_href": "18_full-duplex-16step-webrtc-svad.html",
        "ch_zh": "第 18 章",
        "ch_en": "Ch 18",
        "desc_zh": "亲手触发轻声附和“嗯”与真实抢话打断，观察五态机切换、320 ms vs 1,150 ms 瀑布与 KV 回滚。",
        "desc_en": "Trigger backchannels and decisive barge-ins to inspect 5-state turn-taking, V2V waterfalls, and KV rollback.",
    },
    "lab05": {
        "topic": "duplex",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "25_audio-online-rl-optimizers.html",
        "ch_zh": "第 25 / 26 章",
        "ch_en": "Ch 25 / 26",
        "desc_zh": "可视化 GRPO/GSPO 重要性比值方差、DiffRO 可微奖励与 DuplexPO 抢话对齐曲线。",
        "desc_en": "Visualize GRPO/GSPO ratio variance, DiffRO differentiable rewards, and DuplexPO interruption alignment.",
    },
    "lab06": {
        "topic": "deploy",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "22_streaming-serving-quant-rollback.html",
        "ch_zh": "第 22 / 37 章",
        "ch_en": "Ch 22 / 37",
        "desc_zh": "听辨声码器全 INT4 电流蜂鸣 vs 尾段 FP32 保真，并实时核算显存与 FOA 空间坍缩。",
        "desc_en": "Audition full-INT4 vocoder buzz vs. FP32-tail recovery alongside VRAM budgeting and FOA spatial collapse.",
    },
    "sim01": {
        "topic": "codec",
        "level_zh": "入门",
        "level_en": "Beginner",
        "ch_href": "02_audio-io-physics-classical-features.html",
        "ch_zh": "第 2 章",
        "ch_en": "Ch 02",
        "desc_zh": "交互验证奈奎斯特混叠 FFT、STFT 窗长时频测不准权衡与 RoPE 复平面旋转。",
        "desc_en": "Interactive Nyquist aliasing FFT, STFT time-frequency uncertainty trade-off, and RoPE complex rotation.",
    },
    "sim02": {
        "topic": "codec",
        "level_zh": "入门",
        "level_en": "Beginner",
        "ch_href": "04_continuous-audio-encoders-alignment.html",
        "ch_zh": "第 2 / 4 章",
        "ch_en": "Ch 02 / 04",
        "desc_zh": "对比 HTK 与 Slaney 梅尔滤波器组频率响应，动态计算扩张卷积有效感受野。",
        "desc_en": "Compare HTK vs. Slaney Mel filterbanks and compute dilated convolution receptive fields live.",
    },
    "sim04": {
        "topic": "architecture",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "06_streaming-asr-core-algorithms.html",
        "ch_zh": "第 6 章",
        "ch_en": "Ch 06",
        "desc_zh": "逐步演练 CTC 空白路径折叠与 RNN-T / TDT 二维格点动态规划转移。",
        "desc_en": "Step through CTC blank-path collapsing and RNN-T / TDT 2D lattice dynamic programming.",
    },
    "sim09": {
        "topic": "duplex",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "23_data-pipelines-omni-pretraining.html",
        "ch_zh": "第 23 / 24 章",
        "ch_en": "Ch 23 / 24",
        "desc_zh": "调节多域采样温度、文本回放防遗忘 ODE 与 DPO / SimPO 长度偏置曲线。",
        "desc_en": "Tune temperature domain mixing, text-replay forgetting ODEs, and DPO vs. SimPO length bias.",
    },
    "sim12": {
        "topic": "deploy",
        "level_zh": "入门",
        "level_en": "Beginner",
        "ch_href": "31_eval-principles-anti-shortcuts.html",
        "ch_zh": "第 31 章",
        "ch_en": "Ch 31",
        "desc_zh": "亲手输入中英混说句子，真实 Levenshtein Diff 暴露归一化陷阱对 WER / CER / MER 的影响。",
        "desc_en": "Test code-switched utterances with live Levenshtein diffs exposing WER / CER / MER normalization traps.",
    },
    "sim13": {
        "topic": "deploy",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "28_forgery-localization-watermarks.html",
        "ch_zh": "第 28 章",
        "ch_en": "Ch 28",
        "desc_zh": "对比三代音频水印抗神经 Codec 攻击存活率、McAdams 声纹匿名化与合规审计清单。",
        "desc_en": "Test 3-gen watermark survival under codec washout, McAdams anonymization, and compliance checklists.",
    },
    "sim14": {
        "topic": "architecture",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "35_elective-modern-acoustic-generation.html",
        "ch_zh": "第 35 章",
        "ch_en": "Ch 35",
        "desc_zh": "演示吸收态离散扩散并行解蔽、1/τ ELBO 拉平与 σ-VAE 连续潜空间方差护栏。",
        "desc_en": "Visualize absorbing-mask parallel unmasking, 1/τ ELBO equalization, and σ-VAE variance guards.",
    },
    "sim16": {
        "topic": "deploy",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "37_elective-spatial-arrays-avatars-embodied.html",
        "ch_zh": "第 37 章",
        "ch_en": "Ch 37",
        "desc_zh": "体验 ITU-R BT.1359 唇音同步不对称容限，并演算具身机器人语音急停制动净空。",
        "desc_en": "Experience asymmetric ITU-R BT.1359 lip-sync bounds and embodied robot voice E-Stop braking clearance.",
    },
    "sim17": {
        "topic": "architecture",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "11_paralinguistics-emotion-asa.html",
        "ch_zh": "第 11 / 15 / 16 章",
        "ch_en": "Ch 11 / 15 / 16",
        "desc_zh": "拆解音频反讽与副语言声学线索（f0 / 停顿 / 气声），对比 Audio-CoT 推理链与 SARSteer 注意力引导。",
        "desc_en": "Inspect paralinguistic sarcasm cues (f0, pauses, breathiness) alongside Audio-CoT reasoning and SARSteer steering.",
    },
    "sim18": {
        "topic": "duplex",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "18_full-duplex-16step-webrtc-svad.html",
        "ch_zh": "第 18 / 19 章",
        "ch_en": "Ch 18 / 19",
        "desc_zh": "毫秒级并排透视五类全双工架构的听/说/停顿时间轴，定位附和词保流与抢话打断切口。",
        "desc_en": "Compare five full-duplex architectures on a millisecond timeline to inspect backchannel holding and barge-in cuts.",
    },
    "sim19": {
        "topic": "deploy",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "22_streaming-serving-quant-rollback.html",
        "ch_zh": "第 22 / 25 章",
        "ch_en": "Ch 22 / 25",
        "desc_zh": "交互式演算 200 ms 流式推理延迟预算、离群通道量化失真，以及 GRPO 复合奖励裁判权重权衡。",
        "desc_en": "Explore 200 ms streaming serving latency budgets, outlier-channel quantization distortion, and GRPO composite judge weights.",
    },
    "sim21": {
        "topic": "duplex",
        "level_zh": "进阶",
        "level_en": "Intermediate",
        "ch_href": "23_data-pipelines-omni-pretraining.html",
        "ch_zh": "第 23 / 24 / 30 章",
        "ch_en": "Ch 23 / 24 / 30",
        "desc_zh": "交互对比音频-文本打包策略、块对角注意力掩码防串话与多流样本格式拼接开销。",
        "desc_en": "Explore audio-text sequence packing, block-diagonal attention masks, and multi-stream training format overhead.",
    },
}

MICRO_TOYS_SPEC: tuple[dict[str, str], ...] = (
    {"num": "01", "file": "toy01_aliasing_stft.py", "ch": "02_audio-io-physics-classical-features.html", "ch_lbl": "Ch 02", "title_zh": "混叠怪音与 STFT 4 ms vs 128 ms 测不准拖尾", "title_en": "Aliasing Ghost Tones & STFT 4 ms vs. 128 ms Uncertainty Smear"},
    {"num": "02", "file": "toy02_rvq_metal.py", "ch": "17_pluggable-speech-output-codecs.html", "ch_lbl": "Ch 17", "title_zh": "RVQ Q=1 金属电音 vs Q=4 清晰人声与硬切咔哒", "title_en": "RVQ Q=1 Metallic Buzz vs. Q=4 Clean & 160 ms Hard-Cut Clicks"},
    {"num": "03", "file": "toy03_tonal_collapse.py", "ch": "17_pluggable-speech-output-codecs.html", "ch_lbl": "Ch 17", "title_zh": "粗粒度语义量化抹平普通话四声基频", "title_en": "Coarse Semantic Quantization Flattening Mandarin Four-Tone f0"},
    {"num": "04", "file": "toy04_ctc_collapse.py", "ch": "06_streaming-asr-core-algorithms.html", "ch_lbl": "Ch 06", "title_zh": "CTC 贪心路径坍缩 vs 前缀 DP 与静音循环幻觉", "title_en": "CTC Greedy Collapse vs. Prefix DP Marginal & Silence-Loop Hallucination"},
    {"num": "05", "file": "toy05_cfg_overshoot.py", "ch": "35_elective-modern-acoustic-generation.html", "ch_lbl": "Ch 35", "title_zh": "OT-CFM 流匹配 CFG w=1 发闷 vs w=3 甜点 vs w=8 过冲", "title_en": "OT-CFM CFG w=1 Muffled vs. w=3 Sweet Spot vs. w=8 Overshoot"},
    {"num": "06", "file": "toy06_delay_desync.py", "ch": "12_omni-backbone-tmrope-deltanet.html", "ch_lbl": "Ch 12", "title_zh": "多流 Delay Pattern 鬼影错位 vs 因果阶梯对齐", "title_en": "Multi-Stream Delay Pattern Ghost Desync vs. Causal Staircase Alignment"},
    {"num": "07", "file": "toy07_duplex_collision.py", "ch": "18_full-duplex-16step-webrtc-svad.html", "ch_lbl": "Ch 18", "title_zh": "立体声全双工碰撞：附和误断、回声自打断与 AEC 护航", "title_en": "Stereo Full-Duplex Collision: Backchannel Cut, Echo Loop & AEC Barge-In"},
    {"num": "08", "file": "toy08_data_collapse.py", "ch": "23_data-pipelines-omni-pretraining.html", "ch_lbl": "Ch 23", "title_zh": "8 代递归合成数据塌缩 vs 50% 真人数据锚定", "title_en": "8-Generation Recursive Synthetic Collapse vs. 50% Real-Data Anchor"},
    {"num": "09", "file": "toy09_grpo_chanting.py", "ch": "25_audio-online-rl-optimizers.html", "ch_lbl": "Ch 25", "title_zh": "GRPO 纯 WER 刷分机械念经 vs 韵律+KL 护栏", "title_en": "GRPO WER-Only Reward Hacking (Chanting) vs. Prosody + KL Guard"},
    {"num": "10", "file": "toy10_int4_vocoder_buzz.py", "ch": "22_streaming-serving-quant-rollback.html", "ch_lbl": "Ch 22", "title_zh": "声码器尾层强压 INT4 齿擦音蜂鸣 vs 混合精度保真", "title_en": "INT4 Last-Layer Vocoder Sibilant Buzz vs. Mixed-Precision Recovery"},
    {"num": "11", "file": "toy11_spatial_comb_se.py", "ch": "37_elective-spatial-arrays-avatars-embodied.html", "ch_lbl": "Ch 37", "title_zh": "过度降噪空洞水声与 2 ms 双麦梳状滤波铁桶音", "title_en": "Over-Suppression Hollow SE Distortion & 2 ms Dual-Mic Comb-Filter Barrel"},
    {"num": "12", "file": "toy12_watermark_wash.py", "ch": "28_forgery-localization-watermarks.html", "ch_lbl": "Ch 28", "title_zh": "扩频水印遭 RVQ 洗白 vs 潜空间水印存活与 120 ms 音画失步", "title_en": "Spread-Spectrum RVQ Washout vs. Latent Watermark Survival & 120 ms Desync"},
    {"num": "13", "file": "toy13_sarcasm_audio_blind.py", "ch": "11_paralinguistics-emotion-asa.html", "ch_lbl": "Ch 11", "title_zh": "副语言反讽 vs Audio-Blind 纯文本失明（f0 / 停顿 / 气声线索探针）", "title_en": "Paralinguistic Sarcasm vs. Audio-Blind Text-Only Shortcut"},
    {"num": "14", "file": "toy14_eval_trap_norm_simr.py", "ch": "31_eval-principles-anti-shortcuts.html", "ch_lbl": "Ch 31", "title_zh": "评测三大陷阱：单边归一化幽灵 WER / 静音复读 >100% / SIM-r 染色反转", "title_en": "Three Eval Traps: Asymmetric Norm Ghost WER, >100% Silence Loop & SIM-r Inversion"},
    {"num": "15", "file": "toy15_audio_zoom_and_mgrd_rl.py", "ch": "15_acoustic-reasoning-long-memory.html", "ch_lbl": "Ch 15 / 26", "title_zh": "Audio-Zoom 12.5 Hz 漏检 vs 100 Hz 精细分辨与 MGRD 反事实静音门控", "title_en": "Audio-Zoom 12.5 Hz Miss vs. 100 Hz Resolve & MGRD Counterfactual Mute Gate"},
    {"num": "16", "file": "toy16_tmrope_ruler_scale.py", "ch": "12_omni-backbone-tmrope-deltanet.html", "ch_lbl": "Ch 12", "title_zh": "3D TMRoPE 标尺尺度：6.40 s 毫米尺 vs 112.52 h 公里尺与轮次碰撞", "title_en": "3D TMRoPE Ruler Scale: 6.40 s mm-Ruler vs. 112.52 h km-Ruler & Turn Collision"},
    {"num": "17", "file": "toy17_audiosae_sarsteer_defense.py", "ch": "16_mechanistic-interp-audiosae-steer.html", "ch_lbl": "Ch 16 / 27", "title_zh": "AudioSAE 残差保持干预与 SARSteer 正交安全防线", "title_en": "AudioSAE Residual-Preserving Intervention & SARSteer Orthogonal Safety Defense"},
    {"num": "18", "file": "toy18_deltanet_rollback_and_transport.py", "ch": "22_streaming-serving-quant-rollback.html", "ch_lbl": "Ch 12 / 18 / 22", "title_zh": "DeltaNet 8 快照抢话回滚（96 MiB/路）与 WebRTC vs TCP 600 ms 黑洞", "title_en": "DeltaNet 8-Snapshot Barge-in Rollback (96 MiB/stream) & WebRTC vs. TCP 600 ms Blackhole"},
)


def load_micro_toys_metadata(*, manifest: dict | None = None, root: Path = ROOT) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    toys_dir = root / "codes" / "toys"
    spec_by_file = {item["file"]: item for item in MICRO_TOYS_SPEC}
    if manifest is not None and _is_multi_volume_active(manifest) and isinstance(manifest.get("micro_toys"), list):
        ch_by_id = {str(ch["id"]): chapter_site_html(ch) for ch in authored_chapters(manifest)}
        for item in manifest["micro_toys"]:
            if not isinstance(item, dict) or not item.get("authored", True):
                continue
            fname = Path(str(item.get("file") or "")).name
            if not fname:
                continue
            base_rec = dict(spec_by_file.get(fname, {}))
            m_num = re.search(r"(\d{2})", str(item.get("id") or fname))
            num = base_rec.get("num") or (m_num.group(1) if m_num else "00")
            explicit_v4_ch = str(item.get("chapter_v4") or "").split("/")[0].strip()
            explicit_v3_ch = str(item.get("chapter_v3") or "").split("/")[0].strip()
            raw_ch = str(item.get("chapter") or "").split("/")[0].strip()
            if explicit_v4_ch:
                ch_href = resolve_chapter_html(manifest, explicit_v4_ch, fallback="00_overview.html")
                ch_lbl = explicit_v4_ch.replace("ch", "Ch ") if explicit_v4_ch.startswith("ch") else (base_rec.get("ch_lbl") or "正文")
            elif explicit_v3_ch and explicit_v3_ch in ch_by_id:
                ch_href = ch_by_id[explicit_v3_ch]
                ch_lbl = explicit_v3_ch.replace("ch", "Ch ") if explicit_v3_ch.startswith("ch") else (base_rec.get("ch_lbl") or "正文")
            elif explicit_v3_ch:
                ch_href = resolve_chapter_html(manifest, explicit_v3_ch, fallback=base_rec.get("ch") or "00_overview.html")
                ch_lbl = base_rec.get("ch_lbl") or (explicit_v3_ch.replace("ch", "Ch ") if explicit_v3_ch.startswith("ch") else "正文")
            elif base_rec.get("ch"):
                ch_href = resolve_chapter_html(manifest, base_rec["ch"], fallback=base_rec["ch"])
                ch_lbl = base_rec.get("ch_lbl") or "正文"
            else:
                ch_href = resolve_chapter_html(manifest, raw_ch, fallback="00_overview.html")
                ch_lbl = raw_ch.replace("ch", "Ch ") if raw_ch.startswith("ch") else "正文"
            p = toys_dir / fname
            line_count = len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0
            out.append(
                {
                    "num": num,
                    "file": fname,
                    "ch": ch_href,
                    "ch_lbl": ch_lbl,
                    "title_zh": str(item.get("title_zh") or base_rec.get("title_zh") or fname),
                    "title_en": str(item.get("title_en") or base_rec.get("title_en") or fname),
                    "lines": str(line_count),
                }
            )
        if out:
            return out
    for item in MICRO_TOYS_SPEC:
        p = toys_dir / item["file"]
        line_count = len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0
        rec = dict(item)
        if manifest is not None:
            rec["ch"] = resolve_chapter_html(manifest, rec["ch"], fallback=rec["ch"])
        rec["lines"] = str(line_count)
        out.append(rec)
    return out


def load_audio_v2_manifest(*, root: Path = ROOT) -> dict:
    p = root / "assets" / "audio" / "v2" / "MANIFEST_V2.json"
    if not p.is_file():
        return {"clips": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"clips": []}


def render_labs_page(manifest: dict, digest: str, bundles: dict[str, dict]) -> str:
    """Build the dedicated site/labs.html hub: browser labs/sims + micro-toys + Audio Pack v2 gallery."""
    cutoff = edition_cutoff_date(manifest)
    sidebar = render_sidebar(manifest, "labs.html", [], in_research=False)
    topbar = render_topbar(
        manifest,
        "labs.html",
        in_research=False,
        counterpart_rel="../site_en/labs.html",
        english=False,
    )

    full_labs, micro_sims = _collect_site_labs(manifest, bundles=bundles, root=ROOT)
    bundle_by_id = {
        str(rec.get("id") or "").strip().lower(): rec
        for rec in (((bundles or {}).get("labs") or {}).get("labs") or [])
        if isinstance(rec, dict) and rec.get("id")
    }
    chapter_by_num: dict[int, str] = {}
    for ch in authored_chapters(manifest):
        ch_html = chapter_site_html(ch)
        topic_no = ch.get("topic_no")
        if isinstance(topic_no, int):
            chapter_by_num[topic_no] = ch_html
        else:
            m_no = re.match(r"^(\d+)_", ch_html)
            if m_no:
                chapter_by_num[int(m_no.group(1))] = ch_html

    lab_cards_html: list[str] = []
    for idx, lab in enumerate(full_labs, start=1):
        meta = _resolve_lab_card_meta(lab, bundle_by_id=bundle_by_id, chapter_by_num=chapter_by_num, manifest=manifest)
        topic = meta.get("topic", "architecture")
        lvl = meta.get("level_zh", "进阶")
        tags = f"full {topic} {'beginner' if lvl == '入门' else 'advanced'}"
        lab_cards_html.append(
            f'<article class="lab-hub-card" data-lab-card data-lab-kind="full" data-lab-tags="{escape(tags)}">'
            f'<div class="lab-hub-top"><span class="gl-badge">综合实验室 Lab {idx}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(lvl)}</span></div>'
            f'<h3>{escape(lab["title_zh"])}</h3>'
            f'<p>{escape(meta.get("desc_zh", ""))}</p>'
            f'<div class="lab-hub-foot">'
            f'<a href="{escape(meta.get("ch_href", "00_overview.html"))}">关联章节：{escape(meta.get("ch_zh", "正文"))}</a>'
            f'<a class="lab-open-btn" href="../{escape(lab["file"])}">打开实验室 →</a>'
            f"</div></article>"
        )
    for sim in micro_sims:
        meta = _resolve_lab_card_meta(sim, bundle_by_id=bundle_by_id, chapter_by_num=chapter_by_num, manifest=manifest)
        topic = meta.get("topic", "architecture")
        lvl = meta.get("level_zh", "进阶")
        badge = sim.get("badge") or sim["id"]
        tags = f"sim {topic} {'beginner' if lvl == '入门' else 'advanced'}"
        sim_title = (
            sim.get("title_zh")
            or (bundle_by_id.get(str(sim.get("id") or "").lower()) or {}).get("title_zh")
            or str(badge)
        )
        lab_cards_html.append(
            f'<article class="lab-hub-card" data-lab-card data-lab-kind="sim" data-lab-tags="{escape(tags)}">'
            f'<div class="lab-hub-top"><span class="gl-badge gl-badge--ok">章节微模拟器 {escape(badge)}</span>'
            f'<span class="gl-badge">{escape(lvl)}</span></div>'
            f'<h3>{escape(sim_title)}</h3>'
            f'<p>{escape(meta.get("desc_zh", ""))}</p>'
            f'<div class="lab-hub-foot">'
            f'<a href="{escape(meta.get("ch_href", "00_overview.html"))}">关联章节：{escape(meta.get("ch_zh", sim.get("chapters", "正文")))}</a>'
            f'<a class="lab-open-btn" href="../{escape(sim["file"])}">打开微模拟器 →</a>'
            f"</div></article>"
        )

    toys = load_micro_toys_metadata(manifest=manifest, root=ROOT)
    toy_cards_html: list[str] = []
    for t in toys:
        cmd = f".venv/bin/python scripts/omni_lab.py toy {t['num']}"
        toy_cards_html.append(
            f'<article class="toy-card">'
            f'<div class="lab-hub-top"><span class="gl-badge">Toy {escape(t["num"])}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(t["lines"])} 行 · 纯 NumPy</span></div>'
            f'<h3>{escape(t["title_zh"])}</h3>'
            f'<div class="toy-cmd-row"><code>{escape(cmd)}</code>'
            f'<button type="button" class="toy-copy-btn" data-copy-cmd="{escape(cmd, quote=True)}">复制</button></div>'
            f'<div class="toy-foot">'
            f'<a href="{escape(t["ch"])}">对应章节 {escape(t["ch_lbl"])} →</a>'
            f'<a href="../codes/toys/{escape(t["file"])}">查看源码</a>'
            f"</div></article>"
        )

    audio_v2 = load_audio_v2_manifest(root=ROOT)
    v2_clips = [c for c in audio_v2.get("clips", []) if str(c.get("path", "")).startswith("assets/audio/v2/")]
    hero_clips = [c for c in v2_clips if str(c.get("path", "")).startswith("assets/audio/v2/hero/")]
    scene_groups = (
        ("prosody_sarcasm", "场景 1 · 反讽 vs 真诚同句对照（中英 4 段）"),
        ("emotion_same_text", "场景 2 · 同句四情绪单调对比（4 段）"),
        ("duplex_stereo", "场景 3 · 立体声全双工分轨（3 段，推荐戴耳机：左=你 / 右=助手）"),
        ("broadcast_sibilant", "场景 4 · 播音级密集齿擦音干声（2 段，测 INT4 擦音塌陷）"),
        ("industrial_estop", "场景 5 · 工业轴承噪声紧迫急停指令（2 段，+3 dB SNR）"),
        ("rhythm_120bpm", "场景 6A · 精确 120 BPM 真实陶鼓节拍环（1 段）"),
        ("av_sync", "场景 6B · 0 ms vs +120 ms 音画同步对照（2 段）"),
    )

    def _clip_card(c: dict) -> str:
        rel_path = str(c.get("path", ""))
        dur = f'{float(c.get("duration_s", 0.0)):.2f} s'
        ch_lbl = "立体声 2ch" if int(c.get("channels", 1)) == 2 else "单声道 16 kHz"
        rms = f'{float(c.get("rms_dbfs", -18.0)):.1f} dBFS'
        tier = str(c.get("provenance_tier", ""))
        tier_zh = {"controlled_tts_demo": "受控离线合成对照", "real_derived_dsp": "真实公开母源派生"}.get(tier, tier)
        transcript = str(c.get("transcript", ""))
        cid = str(c.get("id", ""))
        return (
            f'<article class="v2-audio-card">'
            f'<div class="lab-hub-top"><span class="gl-badge">{escape(cid)}</span>'
            f'<span class="gl-badge gl-badge--ok">{escape(tier_zh)}</span></div>'
            f'<p>{escape(transcript)}</p>'
            f'<audio controls preload="none" aria-label="{escape(cid + " " + transcript, quote=True)}" src="../{escape(rel_path, quote=True)}"></audio>'
            f'<div class="v2-audio-meta">{escape(ch_lbl)} · {escape(dur)} · RMS {escape(rms)}</div>'
            f"</article>"
        )

    hero_html = "".join(_clip_card(c) for c in hero_clips)
    scenes_blocks: list[str] = []
    for cat_key, heading in scene_groups:
        grp = [c for c in v2_clips if c.get("category") == cat_key]
        if not grp:
            continue
        scenes_blocks.append(
            f'<h3>{escape(heading)}</h3><div class="v2-audio-grid">{"".join(_clip_card(c) for c in grp)}</div>'
        )

    arch_counts = ((bundles or {}).get("architectures") or {}).get("counts") or {}
    arch_total = int(arch_counts.get("exhibits") or _architectures_exhibit_count(root=ROOT))
    arch_cats = int(arch_counts.get("categories") or 12)
    total_tools = len(full_labs) + len(micro_sims)
    retired_redirects_html = _render_retired_lab_redirects_section(manifest, english=False)
    body_html = f"""<div id="labs-hub" data-lang="zh">
  <section class="wb-hero" aria-labelledby="labs-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">交互实验大厅 · 免安装浏览器工具 · {len(toys)} 套微玩具 · Audio Pack v2 试听馆</span>
      <span class="wb-cutoff-badge">信息更新截止：{escape(cutoff)}</span>
    </div>
    <h1 id="labs-page-title">全模态语音交互实验室大厅</h1>
    <p>把全书最核心的可听、可视、可交互资产集中在一页：无需配置 GPU 或下载大模型，点开浏览器即可拖动滑块听清原理，或复制一行命令在笔记本上跑出可听崩塌对照。</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{total_tools} 枚</strong><span>免安装浏览器工具（{len(full_labs)} 综合 + {len(micro_sims)} 微模拟器）</span></div>
      <div class="wb-kpi"><strong>{len(toys)} 套</strong><span>&lt;120 行纯 NumPy 可听崩塌微玩具</span></div>
      <div class="wb-kpi"><strong>{len(v2_clips)} 段</strong><span>Audio Pack v2 3.20s Hero + 6 大场景 WAV</span></div>
      <div class="wb-kpi"><strong>0 GPU</strong><span>离线纯浏览器与 CPU 秒级可复现</span></div>
    </div>
  </section>

  <aside class="labs-arch-banner" aria-label="系统架构图鉴快捷引导">
    <div class="labs-arch-banner-copy">
      <strong>🏛️ 全书系统架构图鉴 · {arch_total} 件矢量架构与全景图谱展品</strong>
      <span>覆盖 {arch_cats} 大技术赛道，支持按分卷与关键词实时检索、无障碍灯箱缩放，以及双系统 5 槽位并排对比。</span>
    </div>
    <a class="labs-arch-banner-cta" href="architectures.html">打开系统架构图鉴 →</a>
  </aside>

  <section id="labs-browser" aria-labelledby="labs-browser-h2">
    <h2 id="labs-browser-h2">1. 全部 {total_tools} 枚免安装交互浏览器实验室</h2>
    <div id="labs-filter-row" class="wb-chips" role="group" aria-label="按主题与难度筛选实验室">
      <button type="button" class="wb-chip is-active" data-lab-filter="all" aria-pressed="true">全部 ({total_tools})</button>
      <button type="button" class="wb-chip" data-lab-filter="full" aria-pressed="false">综合实验室 ({len(full_labs)})</button>
      <button type="button" class="wb-chip" data-lab-filter="sim" aria-pressed="false">章节微模拟器 ({len(micro_sims)})</button>
      <button type="button" class="wb-chip" data-lab-filter="beginner" aria-pressed="false">入门推荐</button>
      <button type="button" class="wb-chip" data-lab-filter="codec" aria-pressed="false">前端与编解码</button>
      <button type="button" class="wb-chip" data-lab-filter="architecture" aria-pressed="false">主干与生成</button>
      <button type="button" class="wb-chip" data-lab-filter="duplex" aria-pressed="false">全双工与对齐</button>
      <button type="button" class="wb-chip" data-lab-filter="deploy" aria-pressed="false">部署、评测与安全</button>
    </div>
    <div id="labs-filter-status" class="wb-status" aria-live="polite">当前显示 {total_tools} / {total_tools} 枚交互浏览器工具</div>
    <div class="labs-grid">{"".join(lab_cards_html)}</div>
    {retired_redirects_html}
  </section>

  <section id="labs-toys" aria-labelledby="labs-toys-h2">
    <h2 id="labs-toys-h2">2. {len(toys)} 套 &lt;120 行可听崩塌微玩具命令卡</h2>
    <p>每套微玩具均为单文件纯 NumPy 实现（≤ 120 行），运行即自动加载随仓音频并导出共享增益 <code>-18 dBFS</code> A/B 对照 WAV。点击“复制”在仓库根目录终端直接运行：</p>
    <div class="toys-grid">{"".join(toy_cards_html)}</div>
  </section>

  <section id="labs-audio-v2" aria-labelledby="labs-audio-v2-h2">
    <h2 id="labs-audio-v2-h2">3. Audio Pack v2 声学试听馆（3.20 s 咖啡馆 Hero Clip + 6 大场景）</h2>
    <blockquote><p><strong>安全音量与来源说明：</strong>点击播放前请先调低音量；全站禁用自动播放，一次仅播放一条音轨。立体声全双工分轨推荐佩戴耳机。受控离线合成对照音轨（<code>controlled_tts_demo</code>）与真实公开母源派生音轨（<code>real_derived_dsp</code>）均按实标注，完整哈希与声学指标见 <a href="../assets/audio/v2/MANIFEST_V2.json">MANIFEST_V2.json</a>。</p></blockquote>
    <h3>Hero Clip 双轨组 · 精确 3.200 s 咖啡馆口语与 +10 / +5 dB 混音（5 段）</h3>
    <div class="v2-audio-grid">{hero_html}</div>
    {"".join(scenes_blocks)}
  </section>
</div>"""

    return render_page(
        title="交互实验室大厅",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="实验室大厅",
        digest=digest,
        en_counterpart_rel="../site_en/labs.html",
        in_research=False,
        site_title=manifest["short_title_zh"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        load_mathjax=False,
        show_page_tools=False,
        manifest=manifest,
        current_html="labs.html",
    )


def render_architectures_page(manifest: dict, digest: str, bundles: dict[str, dict]) -> str:
    """Build the interactive site/architectures.html museum driven by architectures_data.js & architectures_app.js."""
    cutoff = edition_cutoff_date(manifest)
    arch_data = (bundles or {}).get("architectures") or {}
    if not arch_data and hasattr(site_data_bundle, "parse_architectures_bundle_data"):
        arch_data = site_data_bundle.parse_architectures_bundle_data(root=ROOT, lang="zh")
    counts = arch_data.get("counts") or {}
    total_exhibits = int(counts.get("exhibits") or _architectures_exhibit_count(root=ROOT))
    total_cats = int(counts.get("categories") or len(arch_data.get("categories") or []) or 12)
    by_kind = counts.get("by_kind") or {}
    svg_arch_count = int(by_kind.get("svg") or 47)
    png_arch_count = int(by_kind.get("png") or max(0, total_exhibits - svg_arch_count))

    sidebar = render_sidebar(manifest, "architectures.html", [], in_research=False)
    topbar = render_topbar(
        manifest,
        "architectures.html",
        in_research=False,
        counterpart_rel="../site_en/architectures.html",
        english=False,
    )
    vol_count, vol_range = _volume_range_label(manifest)
    vol_zh_words = {9: "九卷", 12: "十二卷"}.get(vol_count, f"{vol_count} 卷")
    body_html = f"""<div id="architectures-page" data-lang="zh">
  <section class="wb-hero" aria-labelledby="arch-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">交互式系统架构图鉴 · {total_cats} 大赛道 · 双系统 5 槽位并排对比 · 离线灯箱</span>
      <span class="wb-cutoff-badge">信息更新截止：{escape(cutoff)}</span>
    </div>
    <h1 id="arch-page-title">全模态与语音系统架构图鉴</h1>
    <p>全书系统架构图单源汇总自 <code>schema/architectures_ssot.json</code>，包含 {svg_arch_count} 张原生矢量架构 SVG 与 {png_arch_count} 张核心全景图谱（共 {total_exhibits} 件展品）。支持按模型名、帧率与关键词实时检索、按分卷与赛道筛选、全尺寸灯箱缩放平移，以及任选两座系统展开 5 槽位（输入前端 / 帧率码率 / 主干控制 / 输出解码 / 失效边界）并排对比。</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{total_exhibits} 件</strong><span>系统架构与全景图谱展品</span></div>
      <div class="wb-kpi"><strong>{svg_arch_count} 张</strong><span>原生可缩放系统架构 SVG</span></div>
      <div class="wb-kpi"><strong>{total_cats} 大赛道</strong><span>覆盖全书 {escape(vol_range)} {vol_zh_words}主线</span></div>
      <div class="wb-kpi"><strong>5 槽位对比</strong><span>双系统并排拆解与章节直达</span></div>
    </div>
  </section>

  <div id="arch-museum-root" data-lang="zh">
    <p class="wb-status">正在加载离线系统架构图鉴数据…</p>
  </div>
</div>"""

    return render_page(
        title="系统架构图鉴",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="系统架构图鉴",
        digest=digest,
        en_counterpart_rel="../site_en/architectures.html",
        in_research=False,
        site_title=manifest["short_title_zh"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/architectures_data.js", "assets/architectures_app.js"),
        load_mathjax=False,
        show_page_tools=False,
        manifest=manifest,
        current_html="architectures.html",
    )


def render_glossary_page(manifest: dict, digest: str, bundles: dict[str, dict]) -> str:
    """Build the interactive site/glossary.html page driven by assets/glossary_data.js."""
    cutoff = edition_cutoff_date(manifest)
    gl_counts = (bundles.get("glossary") or {}).get("counts") or {}
    sidebar = render_sidebar(manifest, "glossary.html", [], in_research=False)
    topbar = render_topbar(
        manifest,
        "glossary.html",
        in_research=False,
        counterpart_rel="../site_en/glossary.html",
        english=False,
    )
    body_html = f"""<div id="glossary-app" data-lang="zh">
  <section class="wb-hero" aria-labelledby="gl-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">交互白话词典 · 附录 A 全局符号与撞车消歧</span>
      <span class="wb-cutoff-badge">信息更新截止：{escape(cutoff)}</span>
    </div>
    <h1 id="gl-page-title">全书交互术语词典与易混符号速查</h1>
    <p>融合 <code>docs/glossary.md</code> 全量双语术语与附录 A 核心数学符号、{int(gl_counts.get("collisions", 18))} 组跨领域撞车警示。支持实时搜索、按 8 大技术板块筛选与 A–Z / 希腊字母首字母跳转；正文内遇到专业术语代码胶囊时也会自动悬浮展示此词典定义。</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{int(gl_counts.get("terms", 151))}</strong><span>双语核心术语</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("symbols", 94))}</strong><span>附录 A 核心符号</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("collisions", 18))}</strong><span>高频撞车消歧警示</span></div>
      <div class="wb-kpi"><strong>{int(gl_counts.get("rules", 9))}</strong><span>N1–N9 全局铁律</span></div>
    </div>
  </section>

  <div class="wb-toolbar">
    <input id="gl-search" class="wb-search" type="search" autocomplete="off" spellcheck="false"
      placeholder="输入中英文术语、缩写、符号或章节（如 RVQ / OT-CFM / GRPO / 基频 / 撞车）…"
      aria-label="筛选术语与符号">
  </div>
  <div id="gl-cats" class="wb-chips" role="tablist" aria-label="术语类别筛选"></div>
  <div id="gl-letters" class="wb-letters" role="navigation" aria-label="首字母快速跳转"></div>
  <div id="gl-status" class="wb-status" aria-live="polite">正在加载离线词典数据…</div>
  <div id="gl-grid" class="gl-grid"></div>

  <details class="tutorial-disclosure" style="margin-top:1.5rem;">
    <summary>展开速查：全书九条全局符号无冲突铁律（N1–N9）</summary>
    <div class="table-wrap" tabindex="0" role="region" aria-label="N1 至 N9 全局符号铁律">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">规则</th><th scope="col">规范维度</th><th scope="col">统一记号与量纲</th><th scope="col">防混用红线</th></tr>
        </thead>
        <tbody id="gl-rules-body"></tbody>
      </table>
    </div>
  </details>
</div>"""

    return render_page(
        title="交互术语词典与符号消歧",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="术语词典",
        digest=digest,
        en_counterpart_rel="../site_en/glossary.html",
        in_research=False,
        site_title=manifest["short_title_zh"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/glossary_app.js",),
        load_mathjax=True,
        show_page_tools=False,
        manifest=manifest,
        current_html="glossary.html",
    )


def render_ecosystem_page(manifest: dict, digest: str, bundles: dict[str, dict]) -> str:
    """Build the 6-tab interactive site/ecosystem.html workbench driven by assets/ecosystem_data.js."""
    cutoff = edition_cutoff_date(manifest)
    eco_bundle = bundles.get("ecosystem") or {}
    eco_counts = eco_bundle.get("counts") or {}
    repo_count = int(eco_counts.get("repos", 278))
    ds_counts = (eco_bundle.get("datasets_benchmarks") or {}).get("counts") or {}
    ds_active = int(ds_counts.get("active_total", eco_counts.get("datasets_benchmarks_active", 269)))
    ds_corpora = int(ds_counts.get("corpora_active", 144))
    ds_benchmarks = int(ds_counts.get("benchmarks_active", 125))
    sidebar = render_sidebar(manifest, "ecosystem.html", [], in_research=False)
    topbar = render_topbar(
        manifest,
        "ecosystem.html",
        in_research=False,
        counterpart_rel="../site_en/ecosystem.html",
        english=False,
    )
    body_html = f"""<div id="ecosystem-app" data-lang="zh">
  <section class="wb-hero" aria-labelledby="eco-page-title">
    <div class="wb-hero-top">
      <span class="wb-kicker">生态工作台 · 场景向导 / 全价目计算器 / SOTA / {ds_active} 语料基准 / 四层许可 / 指标尺 / {repo_count} 仓</span>
      <span class="wb-cutoff-badge">信息更新截止：{escape(cutoff)}</span>
    </div>
    <h1 id="eco-page-title">全模态与语音生态图谱与选型看板</h1>
    <p>数据单源编译自仓内 <code>SOURCES.lock.json</code>、<code>schema/datasets_benchmarks_ssot.json</code> 与 <code>reports/snapshots/2026-12.json</code>，严格隔离动态生态快照与主教材底层原理。下方交互标签页覆盖场景选型向导、全价目与三轨计算器、七大赛道同口径榜单、{ds_active} 项语料与基准秒搜（{ds_corpora} 语料 + {ds_benchmarks} 基准）、四层许可红绿灯、评测指标尺以及 API 停服倒计时与 {repo_count} 个锁定仓库。</p>
    <div class="wb-kpi-strip">
      <div class="wb-kpi"><strong>{repo_count}</strong><span>锁定上游开源仓</span></div>
      <div class="wb-kpi"><strong>{ds_active} 项</strong><span>{ds_corpora} 语料 + {ds_benchmarks} 基准</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("sota_matrices", 7))} 大赛道</strong><span>{int(eco_counts.get("sota_rows", 137))} 行同口径基准</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("license_gotchas", 29))} 条</strong><span>四层许可红绿灯</span></div>
      <div class="wb-kpi"><strong>{int(eco_counts.get("api_lifecycle", 27))} 项</strong><span>API 停服与新发台账</span></div>
    </div>
  </section>

  <div class="wb-tabs" role="tablist" aria-label="生态看板模块">
    <button type="button" class="wb-tab is-active" role="tab" aria-selected="true" data-eco-tab="tab-wizard">1. 场景选型向导</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-pricing">2. 全价目与三轨计算器</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-sota">3. 七大赛道 SOTA</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-datasets">3b. 语料与基准秒搜 ({ds_active})</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-license">4. 四层许可红绿灯</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-metrics">5. 评测指标体感尺</button>
    <button type="button" class="wb-tab" role="tab" aria-selected="false" data-eco-tab="tab-ops">6. 停服 · 更新日志 · {repo_count} 仓</button>
  </div>

  <section id="tab-wizard" class="eco-panel" data-eco-panel="tab-wizard" aria-label="场景选型向导">
    <p>按「目标场景 × 硬件预算 × 商用许可 × 语言」四维筛选，实时匹配开源组合、商业 API 对标、延迟预期与教程章节/实验室入口。</p>
    <div id="eco-wizard" class="eco-wizard-grid">
      <label class="eco-wizard-field">
        <span>目标场景</span>
        <select id="wiz-scene" class="wb-select" aria-label="选择目标场景">
          <option value="ALL">全部场景</option>
          <option value="voice_agent">全双工 Voice Agent / 实时客服</option>
          <option value="asr">高精度 ASR 转写 / 中英混说</option>
          <option value="tts">零样本语音合成 / 流式 TTS</option>
          <option value="omni">全模态音视频理解与推理</option>
          <option value="music_av">音乐 / 音效 / 音视频联合生成</option>
          <option value="edge_offline">手机与端侧离线低显存部署</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>硬件预算</span>
        <select id="wiz-hw" class="wb-select" aria-label="选择硬件预算">
          <option value="ALL">全部硬件预算</option>
          <option value="api_only">零 GPU（纯商业 API）</option>
          <option value="edge_cpu_8g">端侧 CPU / 手机 / ≤ 8 GB 显存</option>
          <option value="single_24g">单卡 24 GB（RTX 4090 / L4）</option>
          <option value="datacenter_80g">数据中心 80 GB+（A100 / H100）</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>商用许可</span>
        <select id="wiz-lic" class="wb-select" aria-label="选择商用许可">
          <option value="ALL">全部许可要求</option>
          <option value="strict_commercial">严格可商用（绿灯 Apache/MIT）</option>
          <option value="threshold_ok">接受营收/社区条款（绿灯+黄灯）</option>
          <option value="research_only">学术/研究不限</option>
        </select>
      </label>
      <label class="eco-wizard-field">
        <span>语言需求</span>
        <select id="wiz-lang" class="wb-select" aria-label="选择语言需求">
          <option value="ALL">全部语言</option>
          <option value="zh_en">中文 + 中英混说优先</option>
          <option value="en_only">纯英文优先</option>
          <option value="multilingual">多语种（30+ 语）</option>
        </select>
      </label>
    </div>
    <div id="wiz-status" class="wb-status" aria-live="polite">正在加载选型方案…</div>
    <div id="wiz-results" class="eco-recipe-list"></div>
  </section>

  <section id="tab-pricing" class="eco-panel" data-eco-panel="tab-pricing" aria-label="全价目与三轨成本计算器" hidden>
    <h2>三轨实时成本计算器（按 {escape(cutoff)} 口径）</h2>
    <p>拖动滑块调整对话轮次 <strong>K</strong>、上下文缓存命中率、实时视频开关与月通话规模，横向对比轨道 A（Token + 95% 隐式缓存）、轨道 B（按秒线性全双工 API）与轨道 C（自建双卡高可用盈亏线）。</p>
    <div class="calc-grid">
      <label class="calc-field">
        <span class="calc-field-head"><span>对话轮次 K</span><span id="val-turns">10 轮</span></span>
        <input id="calc-turns" type="range" min="1" max="40" step="1" value="10">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>单轮时长</span><span id="val-turnsec">30 秒/轮</span></span>
        <input id="calc-turnsec" type="range" min="10" max="60" step="5" value="30">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>隐式缓存命中率（gemini-live-1）</span><span id="val-cache">95%</span></span>
        <input id="calc-cache" type="range" min="0" max="95" step="5" value="95">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>静默/待机占比</span><span id="val-standby">15%</span></span>
        <input id="calc-standby" type="range" min="0" max="50" step="5" value="15">
      </label>
      <label class="calc-field">
        <span class="calc-field-head"><span>月总通话分钟数</span><span id="val-monthly">30 万分钟/月</span></span>
        <input id="calc-monthly" type="range" min="50000" max="2000000" step="50000" value="300000">
      </label>
      <div class="calc-field">
        <label class="calc-toggle"><input id="calc-video" type="checkbox"><span>开启实时 1 FPS 视频 / 屏幕共享</span></label>
        <label class="calc-toggle"><input id="calc-ha" type="checkbox" checked><span>自建计入双卡 HA 冗余（+$3,600/月）</span></label>
      </div>
    </div>

    <div id="calc-bars" class="calc-bars" aria-live="polite"></div>

    <h3>自建双卡 HA 盈亏平衡线（月通话分钟数 M*）</h3>
    <div class="table-wrap" tabindex="0" role="region" aria-label="自建盈亏平衡对照表">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">对比商业 API</th><th scope="col">当前单分钟估算</th><th scope="col">自建回本门槛 M* 与结论</th></tr>
        </thead>
        <tbody id="calc-be-body"></tbody>
      </table>
    </div>
    <div id="pricing-ref-tables"></div>
  </section>

  <section id="tab-sota" class="eco-panel" data-eco-panel="tab-sota" aria-label="七大赛道 SOTA 榜单" hidden>
    <div id="sota-chips" class="wb-chips" role="tablist" aria-label="选择赛道"></div>
    <div id="sota-proto" class="eco-proto"></div>
    <div id="sota-subchips" class="wb-chips" role="tablist" aria-label="选择同口径子表"></div>
    <div class="wb-toolbar">
      <input id="sota-filter" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="表内关键词过滤（如 Qwen / Parakeet / VibeVoice / Gemini / Mimi）…" aria-label="过滤 SOTA 表格">
    </div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="SOTA 同口径对比表">
      <table class="eco-table">
        <thead id="sota-thead"></thead>
        <tbody id="sota-tbody"></tbody>
      </table>
    </div>
  </section>

  <section id="tab-datasets" class="eco-panel" data-eco-panel="tab-datasets" aria-label="语料与基准秒搜" hidden>
    <p>正在加载 {ds_active} 项语料与评测基准索引（{ds_corpora} 语料 + {ds_benchmarks} 基准）…</p>
  </section>

  <section id="tab-license" class="eco-panel" data-eco-panel="tab-license" aria-label="四层许可红绿灯体检器" hidden>
    <p>商用落地前必须同时排查<strong>代码层、权重层、训练数据层、外部依赖层</strong>四道关卡：代码写 Apache-2.0 并不代表权重或上游数据允许商用。</p>
    <div class="wb-toolbar">
      <input id="lic-q" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="搜索项目、编号或条款（如 L01 / Qwen / Fish / Voxtral / LTX / Emilia / GPL）…" aria-label="筛选四层许可">
    </div>
    <div id="lic-lights" class="wb-chips" role="group" aria-label="红绿灯筛选"></div>
    <div id="lic-layers" class="wb-chips" role="group" aria-label="触发层级筛选"></div>
    <div id="lic-status" class="wb-status" aria-live="polite"></div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="四层许可红绿灯表">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">编号</th><th scope="col">红绿灯</th><th scope="col">项目与触发层</th><th scope="col">具体限制与避坑说明</th></tr>
        </thead>
        <tbody id="lic-body"></tbody>
      </table>
    </div>
  </section>

  <section id="tab-metrics" class="eco-panel" data-eco-panel="tab-metrics" aria-label="评测指标体感尺" hidden>
    <p>帮初学者与产品团队建立数字体感：看到一个 WER、UTMOS、RTF 或 ERLE 数值时，耳朵与真实对话到底是什么体验？同时列出不可逾越的四条音频评测红线。</p>
    <div id="metric-rulers" class="ruler-list"></div>
  </section>

  <section id="tab-ops" class="eco-panel" data-eco-panel="tab-ops" aria-label="商业 API 停服倒计时、更新日志与开源仓检索库" hidden>
    <h2>1. 商业 API 停服倒计时与生命周期台账（基准日 {escape(cutoff)}）</h2>
    <div class="table-wrap" tabindex="0" role="region" aria-label="商业 API 生命周期与停服倒计时">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">状态 / 倒计时</th><th scope="col">厂商与 API 端点</th><th scope="col">关键日期</th><th scope="col">变更说明与替代方案</th></tr>
        </thead>
        <tbody id="life-body"></tbody>
      </table>
    </div>

    <h2>2. 生态版本关键变更日志</h2>
    <div id="eco-changelog"></div>

    <h2 id="tab-repos">3. {repo_count} 个锁定上游开源仓检索库</h2>
    <div class="wb-toolbar">
      <input id="repo-q" class="wb-search" type="search" autocomplete="off" spellcheck="false"
        placeholder="搜索仓库名、机构、能力或协议（如 moshi / Qwen / Mimi / vLLM / Apache）…" aria-label="筛选开源仓库">
      <select id="repo-cat" class="wb-select" aria-label="按领域筛选"><option value="ALL">全部 9 大领域</option></select>
      <select id="repo-tier" class="wb-select" aria-label="按许可梯队筛选">
        <option value="ALL">全部许可梯队</option>
        <option value="permissive">宽松商用 (Permissive)</option>
        <option value="weak_copyleft">弱著佐权 (LGPL/MPL)</option>
        <option value="community_threshold">营收门槛 / 社区许可</option>
        <option value="strong_copyleft">强著佐权 (GPL/AGPL)</option>
        <option value="non_commercial_research">仅限非商研究 (NC)</option>
      </select>
    </div>
    <div id="repo-status" class="wb-status" aria-live="polite"></div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="开源仓库表">
      <table class="eco-table">
        <thead>
          <tr><th scope="col">编号</th><th scope="col">仓库与机构</th><th scope="col">许可分级（代码 / 权重）</th><th scope="col">核心能力与数据/依赖提示</th><th scope="col">锁定 SHA</th></tr>
        </thead>
        <tbody id="repo-body"></tbody>
      </table>
    </div>
  </section>
</div>"""

    return render_page(
        title="生态图谱与选型看板",
        body_html=body_html,
        sidebar_html=sidebar,
        breadcrumb_label="生态图谱",
        digest=digest,
        en_counterpart_rel="../site_en/ecosystem.html",
        in_research=False,
        site_title=manifest["short_title_zh"],
        topbar_html=topbar,
        cutoff_date=cutoff,
        extra_stylesheets=("assets/workbench.css",),
        extra_scripts=("assets/ecosystem_data.js", "assets/ecosystem_app.js"),
        load_mathjax=False,
        manifest=manifest,
        current_html="ecosystem.html",
    )


from scripts.legacy_redirects import (
    active_legacy_html_redirects,
    legacy_fragments_for,
    load_redirect_spec,
    render_in_page_fragment_redirect_script,
    render_legacy_redirect_html as _render_legacy_redirect_html,
)

def _safe_active_legacy_html_redirects() -> dict[str, str]:
    try:
        return active_legacy_html_redirects()
    except ValueError:
        return {}


def _safe_load_redirect_spec(manifest: dict) -> dict[str, dict]:
    try:
        return load_redirect_spec(manifest=manifest)
    except ValueError:
        if workflow_stage(manifest) == "zh_rewrite":
            return {"active_redirects": {}, "in_page_fragment_redirects": {}}
        raise


LEGACY_HTML_REDIRECTS: dict[str, str] = _safe_active_legacy_html_redirects()


def legacy_fragments(old_or_target_html: str) -> dict[str, str]:
    return legacy_fragments_for(old_or_target_html)


def render_legacy_redirect_html(old_or_target_html: str, *, english: bool = False) -> str:
    return _render_legacy_redirect_html(old_or_target_html, english=english)


def build(*, out_dir: Path | None = None, copy_figures: bool = False, include_v3_pages: bool = False) -> int:
    manifest = load_manifest()
    redirect_spec = _safe_load_redirect_spec(manifest)
    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    exercise_docs = authored_exercise_docs(manifest)
    chapters_by_id = {ch["id"]: ch for ch in chapters}
    digest = site_source_digest(manifest)
    cutoff = edition_cutoff_date(manifest)
    course_home = load_course_home(COURSE_HOME_ROOT)
    target_out = Path(out_dir).resolve() if out_dir is not None else OUT

    tmp_parent = target_out.parent if target_out.parent.exists() else ROOT
    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".site-build-", dir=tmp_parent))
    os.chmod(tmp_dir, 0o755)
    try:
        (tmp_dir / "research").mkdir(parents=True, exist_ok=True)
        os.chmod(tmp_dir / "research", 0o755)

        # Shared static assets & compiled JS data bundles (glossary_data / ecosystem_data / labs_data)
        bundles = copy_shared_assets(tmp_dir, manifest, root=ROOT, course_home=course_home)
        svg_n, png_n = sync_figures_assets(tmp_dir, root=ROOT, copy_png=copy_figures)

        # 1. Standalone 2.0 Immersive Landing Page (site/index.html — decoupled from 00_overview.md)
        home_sidebar = render_sidebar(manifest, "index.html", [], in_research=False)
        home_html = render_page(
            title="首页",
            body_html="",
            sidebar_html=home_sidebar,
            breadcrumb_label="首页",
            digest=digest,
            en_counterpart_rel="../site_en/index.html",
            in_research=False,
            course_home=course_home,
            site_title=manifest["short_title_zh"],
            topbar_html=render_topbar(
                manifest,
                "index.html",
                in_research=False,
                counterpart_rel="../site_en/index.html",
                english=False,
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

        # 2. All Authored Chapters (including standalone 00_overview.html)
        for idx, ch in enumerate(chapters):
            ch_html_name = chapter_site_html(ch)
            md_path = SRC / ch["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=False)
            sidebar = render_sidebar(manifest, ch_html_name, toc, in_research=False)

            prev_link = (
                f'<a href="{chapter_site_html(chapters[idx - 1])}">← {escape(chapters[idx - 1]["title_zh"])}</a>'
                if idx > 0
                else '<a href="index.html">← 返回课程首页</a>'
            )
            next_link = (
                f'<a href="{chapter_site_html(chapters[idx + 1])}">{escape(chapters[idx + 1]["title_zh"])} →</a>'
                if idx + 1 < len(chapters)
                else "<span></span>"
            )
            pager = f'<nav class="pager" aria-label="章节翻页">{prev_link}{next_link}</nav>'

            en_ch_path = ROOT / "chapters_en" / ch["file"]
            ch_en_rel = _resolve_en_counterpart_rel(ch_html_name, en_ch_path, depth=0)
            page_html = render_page(
                title=ch["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=ch["title_zh"],
                digest=digest,
                en_counterpart_rel=ch_en_rel,
                pager_html=pager,
                in_research=False,
                course_home=None,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(
                    manifest,
                    ch_html_name,
                    in_research=False,
                    counterpart_rel=ch_en_rel,
                    english=False,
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

        # 3. Standalone Exercise Workbooks (flat site/exXX_*.html)
        ex_built = 0
        for idx, ex_doc in enumerate(exercise_docs):
            ex_md_path = exercise_doc_path(ex_doc, english=False, root=ROOT)
            if not ex_md_path.is_file():
                continue
            ex_html_name = str(ex_doc["html"])
            raw_md = ex_md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=False)
            sidebar = render_sidebar(manifest, ex_html_name, toc, in_research=False)

            parent_ch = chapters_by_id.get(str(ex_doc.get("chapter_id") or ""))
            prev_link = (
                f'<a href="{escape(exercise_docs[idx - 1]["html"])}">← {escape(exercise_docs[idx - 1]["title_zh"])}</a>'
                if idx > 0
                else (
                    f'<a href="{chapter_site_html(parent_ch)}">← 返回主干：{escape(parent_ch["title_zh"])}</a>'
                    if parent_ch
                    else "<span></span>"
                )
            )
            next_link = (
                f'<a href="{escape(exercise_docs[idx + 1]["html"])}">{escape(exercise_docs[idx + 1]["title_zh"])} →</a>'
                if idx + 1 < len(exercise_docs)
                else "<span></span>"
            )
            pager = f'<nav class="pager" aria-label="习题册翻页">{prev_link}{next_link}</nav>'

            en_ex_path = exercise_doc_path(ex_doc, english=True, root=ROOT)
            if en_ex_path.is_file():
                en_rel = f"../site_en/{ex_html_name}"
            elif parent_ch and (ROOT / "chapters_en" / parent_ch["file"]).is_file():
                en_rel = f"../site_en/{chapter_site_html(parent_ch)}"
            else:
                en_rel = "../site_en/index.html"
            page_html = render_page(
                title=ex_doc["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f'独立习题册 / {ex_doc["title_zh"]}',
                digest=digest,
                en_counterpart_rel=en_rel,
                pager_html=pager,
                in_research=False,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(
                    manifest,
                    ex_html_name,
                    in_research=False,
                    counterpart_rel=en_rel,
                    english=False,
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html=ex_html_name,
            )
            (tmp_dir / ex_html_name).write_text(page_html, encoding="utf-8")
            ex_built += 1

        # 3b. Standalone Unified System-Design Capstones (exercises/capstones.md -> site/capstones.html)
        cap_md_path = ROOT / "exercises" / "capstones.md"
        if (_is_multi_volume_active(manifest) or include_v3_pages) and cap_md_path.is_file() and not (tmp_dir / "capstones.html").is_file():
            cap_raw_md = cap_md_path.read_text(encoding="utf-8")
            cap_title = _extract_md_title(cap_raw_md, "Vol.7 统一系统设计大题全集（CAP-01 ～ CAP-16）")
            cap_body = render_markdown(cap_raw_md)
            cap_body = rewrite_links_for_site(cap_body, manifest, in_research=False)
            cap_body, cap_toc = enhance_body_html(cap_body, english=False)
            cap_sidebar = render_sidebar(manifest, "capstones.html", cap_toc, in_research=False)
            cap_en_rel = (
                "../site_en/capstones.html"
                if (ROOT / "exercises_en" / "capstones.md").is_file()
                else "../site_en/index.html"
            )
            cap_page_html = render_page(
                title=cap_title,
                body_html=cap_body,
                sidebar_html=cap_sidebar,
                breadcrumb_label=f"系统设计大题 / {cap_title}",
                digest=digest,
                en_counterpart_rel=cap_en_rel,
                in_research=False,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(
                    manifest,
                    "capstones.html",
                    in_research=False,
                    counterpart_rel=cap_en_rel,
                    english=False,
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html="capstones.html",
            )
            (tmp_dir / "capstones.html").write_text(cap_page_html, encoding="utf-8")

        # 4. Layer-2 Research Handbooks (depth=1 under site/research/)
        for hb in handbooks:
            md_path = RESEARCH_SRC / hb["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=True)
            html_body, toc = enhance_body_html(html_body, english=False)
            sidebar = render_sidebar(manifest, hb["html"], toc, in_research=True)
            en_hb_path = ROOT / "codes" / "chapters" / "ch00" / "research_en" / hb["file"]
            hb_en_rel = _resolve_en_counterpart_rel(f'research/{hb["html"]}', en_hb_path, depth=1)
            page_html = render_page(
                title=hb["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f'源码手册 / {hb["title_zh"]}',
                digest=digest,
                en_counterpart_rel=hb_en_rel,
                in_research=True,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(
                    manifest,
                    hb["html"],
                    in_research=True,
                    counterpart_rel=hb_en_rel,
                    english=False,
                ),
                cutoff_date=cutoff,
                manifest=manifest,
                current_html=f'research/{hb["html"]}',
            )
            (tmp_dir / "research" / hb["html"]).write_text(page_html, encoding="utf-8")

        # 4b. Optional v3/v4 ecosystem/*.md & docs/extensions/*.md pages (depth=1 / depth=2)
        if _is_multi_volume_active(manifest) or include_v3_pages:
            en_extra_htmls = {
                str(ep_en["out_rel_html"])
                for ep_en in _collect_v3_extra_pages(manifest, english=True, root=ROOT)
            }
            for ep in _collect_v3_extra_pages(manifest, english=False, root=ROOT):
                out_rel_html = str(ep["out_rel_html"])
                depth = int(ep["depth"])
                rel_dir = str(ep["rel_dir"])
                ep_prefix = "../" * depth
                peer_href = (
                    f"{'../' * (depth + 1)}site_en/{out_rel_html}"
                    if out_rel_html in en_extra_htmls
                    else f"{'../' * (depth + 1)}site_en/index.html"
                )
                raw_md = ep["src_path"].read_text(encoding="utf-8")
                html_body = render_markdown(raw_md)
                html_body = rewrite_links_for_site(
                    html_body,
                    manifest,
                    in_research=False,
                    page_rel_dir=rel_dir,
                    page_depth=depth,
                )
                html_body, toc = enhance_body_html(html_body, english=False)
                sidebar = render_sidebar(
                    manifest,
                    out_rel_html,
                    toc,
                    in_research=False,
                    asset_prefix=ep_prefix,
                    page_depth=depth,
                )
                sec_lbl = "生态选型" if ep["section"] == "ecosystem" else "进阶扩展"
                page_html = render_page(
                    title=str(ep["title"]),
                    body_html=html_body,
                    sidebar_html=sidebar,
                    breadcrumb_label=f'{sec_lbl} / {ep["title"]}',
                    digest=digest,
                    en_counterpart_rel=peer_href,
                    in_research=False,
                    site_title=manifest["short_title_zh"],
                    topbar_html=render_topbar(
                        manifest,
                        out_rel_html,
                        in_research=False,
                        counterpart_rel=peer_href,
                        english=False,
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

        # 5. Dedicated Interactive Hub & Workbenches: labs.html, architectures.html, glossary.html & ecosystem.html
        (tmp_dir / "labs.html").write_text(
            render_labs_page(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "architectures.html").write_text(
            render_architectures_page(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "glossary.html").write_text(
            render_glossary_page(manifest, digest, bundles),
            encoding="utf-8",
        )
        (tmp_dir / "ecosystem.html").write_text(
            render_ecosystem_page(manifest, digest, bundles),
            encoding="utf-8",
        )

        from scripts import site_search
        site_search.build_search_assets(tmp_dir, manifest, english=False, root=ROOT, site_digest=digest)

        for old_html in redirect_spec["active_redirects"]:
            (tmp_dir / old_html).write_text(
                _render_legacy_redirect_html(
                    old_html,
                    english=False,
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
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory (default: site/)")
    parser.add_argument("--copy-figures", action="store_true", help="Also copy figures/*.png into assets/figures/")
    args = parser.parse_args(argv)
    return build(out_dir=args.out_dir, copy_figures=args.copy_figures)


if __name__ == "__main__":
    raise SystemExit(main())
