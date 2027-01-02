#!/usr/bin/env python3
"""Compile structured frontend data bundles for the offline tutorial site.

Generates three XSS-hardened, zero-CDN JS bundles under ``site/assets/``:
  1. ``glossary_data.js``  -> ``window.OMNI_GLOSSARY_DATA``
     151+ bilingual glossary terms (``docs/glossary.md``) + Appendix A core
     symbols & 16 cross-domain collision alerts (``chapters/21_appendix-symbols-*.md``).
  2. ``ecosystem_data.js`` -> ``window.OMNI_ECOSYSTEM_DATA``
     268+ pinned open-source repos (``SOURCES.lock.json``), 7 SOTA matrices,
     25+ four-layer license gotchas, full API sunset countdowns, 3-track live
     pricing parameters, and evaluation metric rulers (``reports/snapshots/2026-12.json``).
  3. ``labs_data.js``      -> ``window.OMNI_LABS_DATA``
     Browser labs & micro-simulator catalog with real extracted text for both
     navigation menus and offline search indexing.

Usage:
    python3 scripts/site_data_bundle.py --check
    python3 scripts/site_data_bundle.py --out-dir /tmp/omni_assets
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    DEFAULT_EDITION_CUTOFF_DATE,
    active_architecture,
    active_volume_keys,
    all_appendix_entries,
    edition_cutoff_date,
    is_v3_active,
    is_v4_active,
    retired_lab_redirects,
)


def _is_v3_or_newer(manifest: dict[str, Any]) -> bool:
    """Return True when either v3 or v4 architecture is active."""
    return is_v3_active(manifest) or is_v4_active(manifest)

DEFAULT_CUTOFF_DATE = DEFAULT_EDITION_CUTOFF_DATE
SCHEMA_VERSION = 2

_WS_RE = re.compile(r"\s+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_BOLD_RE = re.compile(r"\*\*((?:(?!\*\*).)+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")
_MD_CODE_RE = re.compile(r"`([^`]*)`")
_SIM_ID_RE = re.compile(r"^(sim\d+)", re.IGNORECASE)
_CHAPTER_FILE_PREFIX_RE = re.compile(r"^(00[a-c]|[0-9]{2})_", re.IGNORECASE)
_GLOSSARY_NUM_RE = re.compile(r"^#?(\d{1,4})$")
_GLOSSARY_REF_RE = re.compile(
    r"(?:Ch\s*(0?[0-9][a-c]|\d{1,2})|App(?:\s*([A-C]))?(?:\s*(\d{1,2}))?)\s*§\s*((?:0?[a-c]|[A-C]|\d{1,2})(?:\.\d+)*)",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_CJK_STRIP_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_ALIAS_MATH_PAIR_RE = re.compile(r"\$([^$\n]*\\to[^$\n]*)\$")


def _strip_cjk(text: str) -> str:
    return _norm_ws(_CJK_STRIP_RE.sub(" ", text or ""))


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _strip_md(text: str) -> str:
    s = html.unescape(text or "").strip()
    s = _MD_LINK_RE.sub(r"\1", s)
    # Protect inline code spans first so glob/math '*' inside `...` (e.g.
    # `studio/*`, `unsloth_cli/*`, `[4]*8`) cannot break **bold** unwrapping
    # or get mistakenly consumed as *italic* delimiters.
    code_spans: list[str] = []

    def _save_code(m: re.Match[str]) -> str:
        idx = len(code_spans)
        code_spans.append(m.group(1))
        return f"\x00CODE{idx}\x00"

    s = _MD_CODE_RE.sub(_save_code, s)
    prev = None
    while prev != s:
        prev = s
        s = _MD_BOLD_RE.sub(r"\1", s)
    s = _MD_ITALIC_RE.sub(r"\1", s)
    for idx, inner in enumerate(code_spans):
        s = s.replace(f"\x00CODE{idx}\x00", inner)
    if "`" in s:
        s = s.replace("`", "")
    return _norm_ws(s)


def _strip_md_deep(obj: Any) -> Any:
    """Recursively strip markdown markers from strings while preserving scalars."""
    if isinstance(obj, str):
        return _strip_md(obj)
    if isinstance(obj, list):
        return [_strip_md_deep(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strip_md_deep(v) for k, v in obj.items()}
    return obj


_TEX_INLINE_RE = re.compile(r"\$([^$\n]+?)\$")
_TEX_MATHBB_MAP = {
    "R": "ℝ",
    "C": "ℂ",
    "Z": "ℤ",
    "E": "𝔼",
    "N": "ℕ",
    "Q": "ℚ",
}
_TEX_SIMPLE_REPL: tuple[tuple[str, str], ...] = (
    ("\\Rightarrow", "⇒"),
    ("\\varepsilon", "ε"),
    ("\\varnothing", "∅"),
    ("\\downarrow", "↓"),
    ("\\uparrow", "↑"),
    ("\\approx", "≈"),
    ("\\Delta", "Δ"),
    ("\\alpha", "α"),
    ("\\theta", "θ"),
    ("\\kappa", "κ"),
    ("\\sigma", "σ"),
    ("\\times", "×"),
    ("\\infty", "∞"),
    ("\\beta", "β"),
    ("\\gamma", "γ"),
    ("\\delta", "δ"),
    ("\\cdot", "·"),
    ("\\dots", "…"),
    ("\\prod", "∏"),
    ("\\top", "^T"),
    ("\\sim", "~"),
    ("\\sum", "∑"),
    ("\\tau", "τ"),
    ("\\phi", "φ"),
    ("\\psi", "ψ"),
    ("\\rho", "ρ"),
    ("\\ell", "ℓ"),
    ("\\le", "≤"),
    ("\\ge", "≥"),
    ("\\in", "∈"),
    ("\\to", "→"),
    ("\\equiv", "≡"),
    ("\\pi", "π"),
    ("\\%", "%"),
)
_TEX_OP_NAMES = ("max", "min", "log", "ln", "det", "sin", "cos", "exp", "arg", "sup", "inf")
_TEX_SUP_MAP = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"}


def _convert_tex_fragment(expr: str) -> str:
    """Convert a single inline LaTeX math fragment into clean, readable Unicode."""
    s = expr or ""
    # Preserve escaped literal braces \{ and \} across TeX group stripping
    s = s.replace("\\{", "\x00LBRACE\x00").replace("\\}", "\x00RBRACE\x00")
    s = re.sub(r"\^\s*\\top(?![A-Za-z])", "^T", s)
    # Math spacing commands
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ").replace("\\!", "").replace("\\ ", " ")
    # Named math operators (must run before generic \cmd stripping; avoid \b since '_' is \w)
    for op in _TEX_OP_NAMES:
        s = re.sub(rf"\\{op}(?![A-Za-z])", op, s)
    # Blackboard bold sets
    s = re.sub(
        r"\\mathbb\{([A-Za-z])\}",
        lambda m: _TEX_MATHBB_MAP.get(m.group(1), m.group(1)),
        s,
    )
    # Accents and square roots
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    s = re.sub(r"\\(?:hat|widehat)\{([^{}]+)\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", lambda m: m.group(1) + "\u0304", s)
    s = re.sub(r"\\vec\{([^{}]+)\}", lambda m: m.group(1) + "\u20d7", s)
    # Unwrap font/style commands iteratively to handle nesting
    wrapper_re = re.compile(
        r"\\(?:mathbf|boldsymbol|mathrm|mathcal|mathbb|operatorname|text|tilde)\{([^{}]*)\}"
    )
    prev = None
    while prev != s:
        prev = s
        s = wrapper_re.sub(r"\1", s)
    # Greek letters, relations, operators
    for cmd, repl in _TEX_SIMPLE_REPL:
        s = s.replace(cmd, repl)
    # Remove any remaining unknown TeX commands
    s = re.sub(r"\\[A-Za-z]+", "", s)
    # Clean TeX grouping braces while keeping subscript/superscript readability
    s = s.replace("^{*}", "*")
    s = s.replace("^*", "*")
    s = re.sub(r"\^\{([0-9])\}", lambda m: _TEX_SUP_MAP.get(m.group(1), "^" + m.group(1)), s)
    s = re.sub(r"\^([0-9])(?![0-9])", lambda m: _TEX_SUP_MAP.get(m.group(1), "^" + m.group(1)), s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\x00LBRACE\x00", "{").replace("\x00RBRACE\x00", "}")
    # Tidy spacing around operators like 9~15 or T·Q
    s = re.sub(r"\s*~\s*", "~", s)
    s = re.sub(r"\s*·\s*", "·", s)
    return _norm_ws(s)


def _tex_to_readable_plain(text: str) -> str:
    """Convert inline $...$ LaTeX expressions into clean readable Unicode plain text.

    Intended for plain-text hover tooltips (``textContent``) and search indices
    where MathJax does not run, while preserving raw ``$...$`` in main glossary
    card fields so ``glossary.html`` can render publication-grade MathJax SVG.
    """
    raw = text or ""
    if "$" not in raw and "\\" not in raw:
        return _norm_ws(raw)
    if "$" in raw:
        s = _TEX_INLINE_RE.sub(lambda m: _convert_tex_fragment(m.group(1)), raw)
        if "\\" in s:
            s = _convert_tex_fragment(s)
        return _norm_ws(s)
    return _convert_tex_fragment(raw)


def _strip_tex_for_plain(text: str) -> str:
    """Convert light inline LaTeX markers into readable plain text for search/sort."""
    return _tex_to_readable_plain(text)


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    cells = re.split(r"(?<!\\)\|", stripped[1:-1])
    return [c.replace("\\|", "|").strip() for c in cells]


def _escape_js_json_text(serialized: str) -> str:
    """Escape characters that could break out of <script> or JS string contexts."""
    return (
        serialized.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def serialize_window_bundle(var_name: str, payload: dict[str, Any], *, comment: str) -> str:
    """Serialize payload deterministically into an XSS-safe window.* JS assignment."""
    if (
        var_name == "OMNI_GLOSSARY_DATA"
        and isinstance(payload, dict)
        and payload.get("lang") == "en"
        and (
            not payload.get("labs_lookup")
            or not payload.get("symbols_ssot")
            or len(payload.get("symbols") or []) < 40
            or len(payload.get("collisions") or []) < 18
            or len(payload.get("rules_n1_n9") or []) != 9
        )
    ):
        payload = enrich_english_glossary_payload(payload)
    raw_json = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    safe_json = _escape_js_json_text(raw_json)
    return (
        f"/* {comment} (auto-generated by scripts/site_data_bundle.py; DO NOT EDIT) */\n"
        f"window.{var_name} = {safe_json};\n"
    )


def _is_safe_url(url: str) -> bool:
    u = (url or "").strip().lower()
    if not u:
        return True
    if u.startswith(("javascript:", "data:", "vbscript:")):
        return False
    return True


def resolve_cutoff_date(manifest: dict[str, Any] | None = None, *, root: Path = ROOT) -> str:
    """Read edition_cutoff_date dynamically from book_manifest.json via manifest_utils."""
    if manifest is None:
        m_path = root / "scripts" / "book_manifest.json"
        if m_path.is_file():
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
        else:
            manifest = {}
    return edition_cutoff_date(manifest)


def _appendix_letter_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map appendix letters ``A``/``B``/``C`` dynamically from ``manifest_utils.all_appendix_entries``."""
    entries = all_appendix_entries(manifest)
    by_letter: dict[str, dict[str, Any]] = {}
    for entry in entries:
        cid = str(entry.get("id") or "").strip().lower()
        m = re.match(r"^appendix_([a-z])$", cid)
        if m:
            by_letter[m.group(1).upper()] = entry
    # Fill any missing A/B/C slots in manifest order
    for idx, letter in enumerate(("A", "B", "C")):
        if letter not in by_letter and idx < len(entries):
            by_letter[letter] = entries[idx]
    return by_letter


def _appendix_a_info(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
    english: bool = False,
) -> tuple[Path | None, str, str]:
    """Return ``(md_path, html_name, section_prefix)`` for Appendix A dynamically."""
    folder = "chapters_en" if english else "chapters"
    app_map = _appendix_letter_map(manifest)
    entry = app_map.get("A")
    md_path: Path | None = None
    html_name = ""
    sec_prefix = ""

    if isinstance(entry, dict):
        fname = str(entry.get("file") or "").strip()
        html_name = str(entry.get("html") or (Path(fname).stem + ".html" if fname else "")).strip()
        if fname:
            cand = root / folder / fname
            if cand.is_file():
                md_path = cand
            m_num = _CHAPTER_FILE_PREFIX_RE.match(fname)
            if m_num:
                raw_p = m_num.group(1).lstrip("0")
                sec_prefix = raw_p if raw_p else "0"

    if md_path is None:
        ch_dir = root / folder
        if ch_dir.is_dir():
            for cand in sorted(ch_dir.glob("*_appendix-symbols-*.md")):
                md_path = cand
                if not html_name:
                    html_name = cand.stem + ".html"
                if not sec_prefix:
                    m_num = _CHAPTER_FILE_PREFIX_RE.match(cand.name)
                    if m_num:
                        raw_p = m_num.group(1).lstrip("0")
                        sec_prefix = raw_p if raw_p else "0"
                break

    if not html_name and md_path is not None:
        html_name = md_path.stem + ".html"
    if not sec_prefix:
        sec_prefix = "A"
    return md_path, html_name, sec_prefix


def _build_chapter_num_map(manifest: dict[str, Any]) -> dict[int | str, str]:
    """Build dynamic chapter lookup covering ``00a/00b/00c``, ``00..38+``, and ``App A/B/C``."""
    mapping: dict[int | str, str] = {}
    for ch in manifest.get("chapters", []):
        if not ch.get("authored"):
            continue
        html_file = str(ch["html"])
        raw_prefix = ""
        m = _CHAPTER_FILE_PREFIX_RE.match(html_file)
        if m:
            raw_prefix = m.group(1).lower()
            if raw_prefix.isdigit():
                mapping[int(raw_prefix)] = html_file
                mapping[str(int(raw_prefix))] = html_file
                mapping[raw_prefix] = html_file
            else:
                # e.g. 00a / 00b / 00c -> register both "00a" and "0a"
                mapping[raw_prefix] = html_file
                short_p = raw_prefix.lstrip("0")
                mapping[f"0{short_p}"] = html_file
        topic_no = ch.get("topic_no")
        if isinstance(topic_no, int) and topic_no >= 0:
            mapping.setdefault(topic_no, html_file)
            mapping.setdefault(str(topic_no), html_file)
        elif isinstance(topic_no, str) and topic_no.strip():
            tn = topic_no.strip().lower()
            mapping.setdefault(tn, html_file)

    for letter, app_entry in _appendix_letter_map(manifest).items():
        app_html = str(app_entry.get("html") or "").strip()
        if app_html:
            mapping[letter] = app_html
            mapping[letter.lower()] = app_html
    return mapping


def _chapter_to_volume_slug_map(manifest: dict[str, Any]) -> dict[str, str]:
    """Map authored chapter IDs & HTML filenames to active volume slugs (e.g. ``vol0``..``vol8``)."""
    arch = active_architecture(manifest)
    pdf_vols = arch.get("pdf_volumes") if isinstance(arch, dict) else None
    if not isinstance(pdf_vols, dict):
        return {}
    by_id = {str(ch.get("id") or ""): str(ch.get("html") or "") for ch in manifest.get("chapters") or [] if isinstance(ch, dict)}
    ch_to_vol: dict[str, str] = {}
    for vol_key, vol_spec in pdf_vols.items():
        if not isinstance(vol_spec, dict):
            continue
        slug = str(vol_spec.get("slug") or "").strip().lower()
        if not slug:
            m_slug = re.match(r"^(vol\d+)", str(vol_key).lower())
            slug = m_slug.group(1) if m_slug else str(vol_key).lower()
        for cid in vol_spec.get("chapters") or []:
            cid_s = str(cid).strip()
            if cid_s:
                ch_to_vol[cid_s] = slug
                html_name = by_id.get(cid_s)
                if html_name:
                    ch_to_vol[html_name] = slug
    return ch_to_vol


def _resolve_ref_url(
    ref: str,
    chapter_by_num: dict[int | str, str],
    *,
    appendix_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Resolve a chapter/section reference like 'Ch 3 §3.2', 'Ch 00b §0b.1', or 'App A §21.1'."""
    if not ref:
        return "index.html"

    def _lookup_ch(token: str | int) -> str | None:
        if isinstance(token, int):
            return chapter_by_num.get(token) or chapter_by_num.get(str(token))
        tok = str(token).strip()
        if not tok:
            return None
        if tok.isdigit():
            return chapter_by_num.get(int(tok)) or chapter_by_num.get(tok)
        low = tok.lower()
        if low in chapter_by_num:
            return chapter_by_num[low]
        if tok.upper() in chapter_by_num:
            return chapter_by_num[tok.upper()]
        if re.fullmatch(r"0[a-c]", low):
            return chapter_by_num.get(f"0{low}")
        return None

    def _lookup_appendix(letter: str) -> str | None:
        up = letter.upper()
        if appendix_map and up in appendix_map:
            h = str(appendix_map[up].get("html") or "").strip()
            if h:
                return h
        return chapter_by_num.get(up)

    app_m = re.search(r"App\s*([A-C])\b", ref, re.IGNORECASE)
    m = _GLOSSARY_REF_RE.search(ref)
    if not m:
        if app_m:
            return _lookup_appendix(app_m.group(1)) or "index.html"
        ch_only = re.search(r"Ch\s*(0?[0-9][a-c]|\d{1,2})\b", ref, re.IGNORECASE)
        if ch_only:
            return _lookup_ch(ch_only.group(1)) or "index.html"
        return "index.html"

    raw_ch = m.group(1) or m.group(3)
    sec_dotted = m.group(4)
    ch_html: str | None = None
    if raw_ch:
        ch_html = _lookup_ch(raw_ch)
    elif m.group(2):
        ch_html = _lookup_appendix(m.group(2))
    elif app_m:
        ch_html = _lookup_appendix(app_m.group(1))
    else:
        lead = sec_dotted.split(".", 1)[0]
        ch_html = _lookup_ch(lead)
    if not ch_html:
        return "index.html"
    return f"{ch_html}#sec-{sec_dotted.lower().replace('.', '-')}"


# ---------------------------------------------------------------------------
# 1. Glossary + Appendix A Symbols Bundle
# ---------------------------------------------------------------------------

GLOSSARY_CATEGORIES = [
    {"id": "all", "label_zh": "全部", "label_en": "All"},
    {"id": "frontend", "label_zh": "声学前端", "label_en": "Acoustic Front-Ends"},
    {"id": "codec", "label_zh": "Codec 编解码", "label_en": "Codecs & Tokenizers"},
    {"id": "asr_tts", "label_zh": "ASR / TTS", "label_en": "ASR & TTS"},
    {"id": "omni", "label_zh": "全模态", "label_en": "Omni & Multi-Stream"},
    {"id": "duplex", "label_zh": "全双工", "label_en": "Full-Duplex & Agents"},
    {"id": "rl_deploy", "label_zh": "RL 与部署", "label_en": "Data, RL & Serving"},
    {"id": "safety_frontier", "label_zh": "安全法规与前沿", "label_en": "Safety & Frontiers"},
    {"id": "symbols", "label_zh": "易混符号", "label_en": "Symbols & Collisions"},
]


def _classify_glossary_term(group_idx: int, ref: str, en_term: str) -> str:
    low_ref = (ref or "").lower()
    low_en = (en_term or "").lower()
    if group_idx == 1:
        return "frontend"
    if group_idx == 2:
        return "codec"
    if group_idx == 3:
        if any(k in low_ref for k in ("ch 6", "ch 7", "ch 8")) or any(
            k in low_en for k in ("omni", "tmrope", "thinker", "clap", "dit", "moe", "gqa", "sae", "delay")
        ):
            return "omni"
        return "asr_tts"
    if group_idx == 4:
        return "rl_deploy"
    if group_idx == 5:
        return "duplex"
    if group_idx == 6:
        return "rl_deploy"
    if group_idx == 7:
        return "safety_frontier"
    return "frontend"


def _extract_abbr(en_term: str, az_map: dict[str, str]) -> str:
    m = re.search(r"\(([A-Za-z0-9/+\-]{2,18})\)", en_term)
    if m:
        return m.group(1)
    for abbr, zh in az_map.items():
        if zh and zh in en_term:
            return abbr
    # Check if en_term starts with an acronym token
    tok = en_term.split(" ", 1)[0].strip("(),.;:")
    if 2 <= len(tok) <= 14 and any(c.isupper() for c in tok) and re.fullmatch(r"[A-Za-z0-9/+\-]+", tok):
        if sum(1 for c in tok if c.isupper()) >= 2 or "-" in tok or "/" in tok:
            return tok
    return ""


def _initial_bucket(text: str) -> str:
    clean = _strip_tex_for_plain(text)
    for ch in clean:
        if "A" <= ch.upper() <= "Z":
            return ch.upper()
    if any(ch in clean for ch in "αβγΔδεθκπρστφψℓ∅"):
        return "Greek"
    return "#"


def parse_glossary_bundle_data(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Parse docs/glossary.md + Appendix A symbols/collisions into glossary_data.js."""
    cutoff_date = resolve_cutoff_date(manifest, root=root)
    chapter_by_num = _build_chapter_num_map(manifest)
    appendix_map = _appendix_letter_map(manifest)
    ch_to_vol = _chapter_to_volume_slug_map(manifest)

    glossary_path = root / "docs" / "glossary.md"
    glossary_text = glossary_path.read_text(encoding="utf-8") if glossary_path.is_file() else ""

    in_english = False
    in_az = False
    current_group = 0
    current_group_title = ""
    az_zh_to_abbr: dict[str, str] = {}
    zh_rows: dict[str, dict[str, Any]] = {}
    en_rows: dict[str, dict[str, Any]] = {}

    for raw_line in glossary_text.splitlines():
        line = raw_line.strip()
        if re.match(r"^##\s+English\b", line, re.IGNORECASE):
            in_english = True
            in_az = False
            current_group = 0
            continue
        if "A–Z" in line or "A-Z" in line:
            if line.startswith("##"):
                in_az = True
                continue
        if line.startswith("## "):
            in_az = False
            gm = re.match(r"^##\s+([一二三四五六七])、(.+)$", line)
            if gm:
                cn_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7}
                current_group = cn_map.get(gm.group(1), 0)
                current_group_title = _strip_md(gm.group(2))
            continue
        if not line.startswith("|"):
            continue
        cells = _split_md_table_row(line)
        if len(cells) < 4 or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue

        if in_az and not in_english and len(cells) >= 2:
            abbr = _strip_md(cells[0])
            zh_name = _strip_md(cells[1])
            if abbr and zh_name and abbr != "英文缩写":
                az_zh_to_abbr[zh_name] = abbr
            continue

        num_raw = _strip_md(cells[0])
        num_m = _GLOSSARY_NUM_RE.match(num_raw)
        if not num_m:
            continue
        num = num_m.group(1).zfill(3)

        if not in_english and len(cells) >= 5:
            zh_term = _strip_md(cells[1])
            en_term = _strip_md(cells[2])
            zh_def = _strip_md(cells[3])
            ref = _strip_md(cells[4])
            zh_rows[num] = {
                "num": num,
                "zh": zh_term,
                "en": en_term,
                "def_zh": zh_def,
                "ref": ref,
                "group": current_group,
                "group_title": current_group_title,
            }
        elif in_english and len(cells) >= 4:
            en_rows[num] = {
                "en": _strip_md(cells[1]),
                "def_en": _strip_md(cells[2]),
                "ref": _strip_md(cells[3]),
            }

    # Load schema/glossary_ssot.json (plain_zh / plain_en / related_labs / group metadata)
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
    for num in sorted(set(zh_rows.keys()) | set(en_rows.keys()), key=int):
        zr = zh_rows.get(num, {})
        er = en_rows.get(num, {})
        sr = gl_ssot_by_num.get(num, {})
        zh_term = zr.get("zh") or _strip_md(str(sr.get("term_zh") or "")) or er.get("en") or ""
        en_term = er.get("en") or zr.get("en") or _strip_md(str(sr.get("term_en") or "")) or ""
        ref = zr.get("ref") or er.get("ref") or _strip_md(str(sr.get("canonical_chapter") or "")) or ""
        ref_clean = ref
        abbr = _strip_md(str(sr.get("abbrev") or "")) or az_zh_to_abbr.get(zh_term) or _extract_abbr(en_term, az_zh_to_abbr)
        cat = _classify_glossary_term(int(zr.get("group") or 0), ref_clean, en_term)
        url = _resolve_ref_url(ref_clean, chapter_by_num, appendix_map=appendix_map)
        initial = _initial_bucket(abbr or en_term or zh_term)
        def_zh = zr.get("def_zh") or _strip_md(str(sr.get("definition_zh") or "")) or er.get("def_en") or ""
        def_en = er.get("def_en") or _strip_md(str(sr.get("definition_en") or "")) or zr.get("def_zh") or ""
        plain_zh = _strip_md(str(sr.get("plain_zh") or "")) or _tex_to_readable_plain(def_zh)
        plain_en = _strip_md(str(sr.get("plain_en") or "")) or _tex_to_readable_plain(def_en)
        related_labs = [
            _strip_md(str(lid)).lower()
            for lid in (sr.get("related_labs") or [])
            if str(lid).strip()
        ]
        url_page = url.split("#", 1)[0]
        raw_vol = _strip_md(str(sr.get("volume") or "")).lower()
        term_vol = raw_vol or ch_to_vol.get(url_page, "")
        raw_top18 = sr.get("top18_rank")
        top18_rank = int(raw_top18) if isinstance(raw_top18, int) and not isinstance(raw_top18, bool) else None
        terms.append(
            {
                "id": f"gl-{num}",
                "num": num,
                "zh": zh_term,
                "en": en_term,
                "abbr": abbr,
                "cat": cat,
                "volume": term_vol,
                "top18_rank": top18_rank,
                "group_title": zr.get("group_title", ""),
                "group_zh": _strip_md(str(sr.get("group_zh") or zr.get("group_title") or "")),
                "group_en": _strip_md(str(sr.get("group_en") or "")),
                "def_zh": def_zh,
                "def_en": def_en,
                "plain": _tex_to_readable_plain(def_zh),
                "plain_zh": _tex_to_readable_plain(plain_zh),
                "plain_en": _tex_to_readable_plain(plain_en),
                "related_labs": related_labs,
                "ssot_anchor": _strip_md(str(sr.get("anchor") or f"term-{num}")),
                "ref": ref_clean,
                "url": url,
                "initial": initial,
            }
        )

    # Parse Appendix A dynamically from manifest_utils.all_appendix_entries()
    appendix_path, appendix_html, appendix_sec_prefix = _appendix_a_info(manifest, root=root, english=False)
    appendix_text = appendix_path.read_text(encoding="utf-8") if appendix_path else ""
    rules_n1_n9, collisions, symbols, _appendix_collisions_url = _parse_appendix_a_tables(
        appendix_text,
        appendix_html=appendix_html,
        appendix_sec_prefix=appendix_sec_prefix,
        chapter_by_num=chapter_by_num,
        appendix_map=appendix_map,
        english=False,
    )

    # Load schema/symbols_ssot.json (lightweight block-level symbol capsule dictionary)
    sym_ssot_path = root / "schema" / "symbols_ssot.json"
    symbols_ssot_items: list[dict[str, Any]] = []
    symbol_capsules: dict[str, dict[str, Any]] = {}
    symbols_ssot_rules: list[dict[str, str]] = []
    symbols_ssot_ruling: dict[str, Any] = {}
    if sym_ssot_path.is_file():
        sym_ssot_raw = json.loads(sym_ssot_path.read_text(encoding="utf-8"))
        symbols_ssot_ruling = _strip_md_deep(sym_ssot_raw.get("red_team_ruling") or {})
        symbols_ssot_rules = _strip_md_deep(sym_ssot_raw.get("global_rules_n1_n9") or [])
        for s_item in sym_ssot_raw.get("symbols") or []:
            if not isinstance(s_item, dict):
                continue
            sid = _strip_md(str(s_item.get("id") or ""))
            latex_raw = _strip_md(str(s_item.get("latex") or ""))
            sym_plain = _tex_to_readable_plain(latex_raw)
            prim_ch = _strip_md(str(s_item.get("primary_chapter") or ""))
            capsule = {
                "id": sid,
                "latex": latex_raw,
                "symbol": sym_plain,
                "role": _strip_md(str(s_item.get("role") or "")),
                "name_zh": _strip_md(str(s_item.get("name_zh") or "")),
                "name_en": _strip_md(str(s_item.get("name_en") or "")),
                "plain_zh": _tex_to_readable_plain(_strip_md(str(s_item.get("plain_zh") or ""))),
                "plain_en": _tex_to_readable_plain(_strip_md(str(s_item.get("plain_en") or ""))),
                "unit_zh": _tex_to_readable_plain(_strip_md(str(s_item.get("unit_zh") or ""))),
                "unit_en": _tex_to_readable_plain(_strip_md(str(s_item.get("unit_en") or ""))),
                "forbidden_bare": bool(s_item.get("forbidden_bare", False)),
                "primary_chapter": prim_ch,
                "url": _resolve_ref_url(prim_ch, chapter_by_num, appendix_map=appendix_map),
                "disambiguation_zh": _tex_to_readable_plain(_strip_md(str(s_item.get("disambiguation_zh") or ""))),
                "disambiguation_en": _tex_to_readable_plain(_strip_md(str(s_item.get("disambiguation_en") or ""))),
            }
            symbols_ssot_items.append(capsule)
            if sid:
                symbol_capsules[sid] = capsule

    # Build lightweight labs lookup so glossary cards can link directly to interactive labs/sims
    labs_lookup: dict[str, dict[str, Any]] = {}
    for lab_rec in extract_lab_records(manifest, root=root):
        lid = str(lab_rec["id"]).lower()
        rel_file = str(lab_rec["file"]).lstrip("/")
        labs_lookup[lid] = {
            "id": lid,
            "badge": lab_rec["badge"],
            "title": lab_rec["title_zh"],
            "title_zh": lab_rec["title_zh"],
            "title_en": lab_rec["title_en"],
            "chapters": lab_rec.get("chapters", ""),
            "file": rel_file,
            "hasV2Audio": bool(lab_rec.get("hasV2Audio", False)),
            "url_zh": f"../{rel_file}",
            "url_en": f"../{rel_file}?lang=en",
        }

    # Compact tooltip map for inline hover tooltips in site.js (plain text only: no raw $...$ LaTeX)
    tooltip_map: dict[str, dict[str, str]] = {}
    for t in terms:
        title_raw = f"{t['zh']} ({t['en']})" if t["en"] and t["en"] != t["zh"] else t["zh"]
        entry = {
            "id": t["id"],
            "title": _tex_to_readable_plain(title_raw),
            "def": _tex_to_readable_plain(t["def_zh"]),
            "plain_zh": _tex_to_readable_plain(t.get("plain_zh") or t["plain"]),
            "plain_en": _tex_to_readable_plain(t.get("plain_en") or t["def_en"]),
            "ref": t["ref"],
            "url": f"glossary.html#{t['id']}",
            "chapter_url": t["url"],
            "cat": t["cat"],
        }
        if t["abbr"] and len(t["abbr"]) >= 2:
            tooltip_map.setdefault(t["abbr"], entry)
        if t["zh"] and 2 <= len(t["zh"]) <= 14:
            tooltip_map.setdefault(t["zh"], entry)
    for col in collisions:
        key = col["symbol"].split(",")[0].strip()
        if key and key not in tooltip_map:
            tooltip_map[key] = {
                "id": col["id"],
                "title": _tex_to_readable_plain(f"撞车警示 · 符号 {col['symbol']}"),
                "def": _tex_to_readable_plain(f"常见冲突：{col['conflict']}。本书唯一约定：{col['canonical']}"),
                "ref": col["chapters"],
                "url": f"glossary.html#{col['id']}",
                "chapter_url": col["url"],
                "cat": "symbols",
            }

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "cutoff_date": cutoff_date,
        "categories": GLOSSARY_CATEGORIES,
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
    payload["bundle_sha256"] = _canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


def _normalize_appendix_symbol_ref(
    raw_ref: str,
    chapter_by_num: dict[int | str, str],
    *,
    appendix_map: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Normalize v3 compact chapter refs (e.g. ``'02'``, ``'09 / 28'``, ``'Ext'``) and resolve URLs."""
    ref = _strip_md(raw_ref or "")
    if not ref:
        return "", "index.html"
    if ref.lower() == "ext":
        return "Ext", "docs/extensions/clinical-neuro-scientific-acoustics.html"
    if re.fullmatch(r"\d{1,2}(?:\s*/\s*\d{1,2})*", ref):
        nums = [p.strip() for p in ref.split("/") if p.strip()]
        display = " / ".join(f"Ch {n}" for n in nums)
        url = _resolve_ref_url(f"Ch {nums[0]}", chapter_by_num, appendix_map=appendix_map)
        return display, url
    return ref, _resolve_ref_url(ref, chapter_by_num, appendix_map=appendix_map)


def _is_v3_appendix_a_layout(appendix_text: str) -> bool:
    """Detect v3 Appendix A layout (``### A.1.1`` rules, ``## A.2`` / ``### A.2.1..6`` symbols, ``## A.3`` collisions)."""
    if not appendix_text:
        return False
    return bool(
        re.search(r"^##\s+(?:[A-Z]|\d+)\.2\b", appendix_text, re.MULTILINE)
        and re.search(r"^###\s+(?:[A-Z]|\d+)\.2\.1\b", appendix_text, re.MULTILINE)
        and re.search(r"^##\s+(?:[A-Z]|\d+)\.3\b", appendix_text, re.MULTILINE)
    )


def _parse_appendix_a_tables(
    appendix_text: str,
    *,
    appendix_html: str,
    appendix_sec_prefix: str,
    chapter_by_num: dict[int | str, str],
    appendix_map: dict[str, dict[str, Any]],
    english: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Parse Appendix A rules (N1–N9), canonical symbols, and anti-collision alerts.

    Supports both:
      - v3 layout (``38_appendix-symbols-math.md``): ``### A.1.1`` (9 rules),
        ``### A.1.2`` (P3 retired aliases, excluded from ``rules_n1_n9``),
        ``## A.2`` / ``### A.2.1``–``### A.2.6`` (137 canonical symbols, stopping
        before ``### A.2.7`` Tier C), ``## A.3`` (30 red-team collision alerts,
        anchored at ``#sec-38-3``), and stops scanning at ``## A.4``/``A.5``/``A.6``.
      - legacy v2 layout (``21_appendix-symbols-*.md``): ``### 21.1.1`` rules,
        ``### 21.1.2`` collisions + inline ``\\to`` alias retirements (``#sec-21-1-2``),
        ``### 21.1.3`` symbols under ``####`` domain headings.
    """
    def _clean(text: str) -> str:
        val = _strip_md(text)
        return _strip_cjk(val) if english else val

    def _clean_plain(text: str) -> str:
        val = _tex_to_readable_plain(text)
        return _strip_cjk(val) if english else val

    is_v3_layout = _is_v3_appendix_a_layout(appendix_text)
    if appendix_html:
        sec_slug = f"sec-{appendix_sec_prefix.lower()}-3" if is_v3_layout else f"sec-{appendix_sec_prefix.lower()}-1-2"
        appendix_collisions_url = f"{appendix_html}#{sec_slug}"
    else:
        appendix_collisions_url = "index.html"

    rules_n1_n9: list[dict[str, str]] = []
    collisions: list[dict[str, Any]] = []
    symbols: list[dict[str, Any]] = []

    section_mode = ""
    current_domain = ""
    sym_idx = 0

    _h3_rules_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.1\b")
    _h3_1_2_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.2\b")
    _h3_1_3_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.3\b")
    _h2_a2_re = re.compile(r"^##\s+(?:[A-Z]|\d+)\.2\b")
    _h3_a2_sym_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.2\.([1-6])\b")
    _h3_a2_stop_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.2\.(?:[7-9]|\d{2,})\b")
    _h2_a3_re = re.compile(r"^##\s+(?:[A-Z]|\d+)\.3\b")
    _h2_v3_stop_re = re.compile(r"^##\s+(?:[A-Z]|\d+)\.(?:[4-9]|\d{2,})\b")
    _h2_v2_end_re = re.compile(r"^##\s+(?:[A-Z]|\d+)\.[23]\b")
    _ssot_id_suffix_re = re.compile(r"\s*\(([a-z0-9_]+)\)\s*$")

    _RULE_HEADERS = {
        "规则编号",
        "编号",
        "rule",
        "rule id",
        "#",
    }
    _COLLISION_HEADERS = {
        "原始撞车符号",
        "colliding symbol",
        "original colliding symbol",
        "raw colliding symbol",
        "#",
        "序号",
        "no",
        "no.",
    }
    _SYMBOL_HEADERS = {
        "符号",
        "symbol",
        "章节",
        "chapters",
        "字母 / 希腊区段",
        "letter / greek block",
    }

    for raw_line in appendix_text.splitlines():
        line = raw_line.strip()
        if is_v3_layout:
            if _h3_rules_re.match(line):
                section_mode = "rules"
                continue
            if _h3_1_2_re.match(line):
                # v3 A.1.2 is P3 retired aliases; never mix into rules_n1_n9.
                section_mode = ""
                continue
            if _h3_a2_sym_re.match(line):
                section_mode = "symbols"
                current_domain = _clean(line[4:])
                continue
            if _h3_a2_stop_re.match(line):
                # Stop before A.2.7 Tier C local-scope table so canonical symbols stay exact (137).
                section_mode = ""
                continue
            if _h2_a2_re.match(line):
                section_mode = ""
                continue
            if _h2_a3_re.match(line):
                section_mode = "collisions"
                continue
            if _h2_v3_stop_re.match(line) or line.startswith("## "):
                section_mode = ""
                continue
        else:
            if _h3_rules_re.match(line):
                section_mode = "rules"
                continue
            if _h3_1_2_re.match(line):
                section_mode = "collisions"
                continue
            if _h3_1_3_re.match(line):
                section_mode = "symbols"
                continue
            if _h2_v2_end_re.match(line):
                section_mode = ""
                continue
            if section_mode == "symbols" and line.startswith("#### "):
                heading = _clean(line[5:])
                low_h = heading.lower()
                if "反查索引" in heading or "reverse-lookup" in low_h or "reverse lookup" in low_h:
                    section_mode = ""
                else:
                    current_domain = heading
                continue
            if (
                not english
                and section_mode == "collisions"
                and any(k in line for k in ("历史旧别名收口", "旧别名收口", "别名对照", "symbols_ssot.json"))
                and "\\to" in line
            ):
                alias_part = line.split("——", 1)[-1].rstrip("。.")
                for seg in [p.strip() for p in alias_part.split("、") if "\\to" in p]:
                    lhs, rhs = seg.split("\\to", 1)
                    lhs_tex = lhs.strip().lstrip("$").strip()
                    rhs_tex = rhs.strip().rstrip("$").strip()
                    lhs_plain = _strip_tex_for_plain(f"${lhs_tex}$")
                    rhs_plain = _strip_tex_for_plain(f"${rhs_tex}$")
                    conflict_clean = f"历史旧别名 ${lhs_tex}$ 易与其他章节记号冲突"
                    canonical_clean = f"统一收口为权威记号 ${rhs_tex}$"
                    collisions.append(
                        {
                            "id": f"col-{len(collisions) + 1:02d}",
                            "symbol_tex": f"${lhs_tex} \\to {rhs_tex}$",
                            "symbol": f"{lhs_plain} → {rhs_plain}",
                            "conflict": conflict_clean,
                            "canonical": canonical_clean,
                            "plain": _tex_to_readable_plain(
                                f"旧别名收口：{lhs_plain} 统一改写为 {rhs_plain}（与 schema/symbols_ssot.json 一致）"
                            ),
                            "chapters": "全书 · P3 旧别名收口",
                            "cat": "symbols",
                            "initial": _initial_bucket(lhs_plain),
                            "url": appendix_collisions_url,
                        }
                    )
                continue

        if not section_mode or not line.startswith("|"):
            continue
        cells = _split_md_table_row(line)
        if not cells or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        h0 = _clean(cells[0])
        h0_low = h0.lower()

        if section_mode == "rules":
            if len(cells) < 4 or h0_low in _RULE_HEADERS:
                continue
            rules_n1_n9.append(
                {
                    "id": h0,
                    "dimension": _clean(cells[1]),
                    "convention": _clean(cells[2]),
                    "anti_collision": _clean(cells[3]),
                }
            )
        elif section_mode == "collisions":
            if is_v3_layout:
                if len(cells) < 5 or h0_low in _COLLISION_HEADERS or not re.fullmatch(r"\d+", h0):
                    continue
                raw_sym_cell = _clean(cells[1])
                m_sid = _ssot_id_suffix_re.search(raw_sym_cell)
                if m_sid:
                    sym_tex_clean = raw_sym_cell[: m_sid.start()].strip()
                else:
                    sym_tex_clean = raw_sym_cell
                sym_plain = _clean_plain(sym_tex_clean)
                confusable = _clean(cells[2])
                rule_text = _clean(cells[3])
                consequence = _clean(cells[4])
                if english:
                    conflict_clean = (
                        f"{confusable} (misuse: {consequence})" if consequence else confusable
                    )
                    plain_text = _clean_plain(
                        f"Common conflict: {conflict_clean}. Unified book convention: {rule_text}"
                    )
                    chapters_clean = "Appendix A §A.3"
                else:
                    conflict_clean = (
                        f"{confusable}（误用后果：{consequence}）" if consequence else confusable
                    )
                    plain_text = _clean_plain(
                        f"常见冲突：{conflict_clean}。本书唯一约定：{rule_text}"
                    )
                    chapters_clean = "附录 A §A.3"
                collisions.append(
                    {
                        "id": f"col-{len(collisions) + 1:02d}",
                        "symbol_tex": sym_tex_clean,
                        "symbol": sym_plain,
                        "conflict": conflict_clean,
                        "canonical": rule_text,
                        "plain": plain_text,
                        "chapters": chapters_clean,
                        "cat": "symbols",
                        "initial": _initial_bucket(sym_plain),
                        "url": appendix_collisions_url,
                    }
                )
            else:
                if len(cells) < 4 or h0_low in _COLLISION_HEADERS:
                    continue
                sym_tex_clean = _clean(cells[0])
                sym_plain = _clean_plain(sym_tex_clean)
                conflict_clean = _clean(cells[1])
                canonical_clean = _clean(cells[2])
                chapters_clean = _clean(cells[3])
                plain_text = (
                    _clean_plain(
                        f"Common conflict: {conflict_clean}. Unified book convention: {canonical_clean}"
                    )
                    if english
                    else _clean_plain(
                        f"常见冲突：{conflict_clean}。本书唯一约定：{canonical_clean}"
                    )
                )
                collisions.append(
                    {
                        "id": f"col-{len(collisions) + 1:02d}",
                        "symbol_tex": sym_tex_clean,
                        "symbol": sym_plain,
                        "conflict": conflict_clean,
                        "canonical": canonical_clean,
                        "plain": plain_text,
                        "chapters": chapters_clean,
                        "cat": "symbols",
                        "initial": _initial_bucket(sym_plain),
                        "url": appendix_collisions_url,
                    }
                )
        elif section_mode == "symbols":
            if h0_low in _SYMBOL_HEADERS:
                continue
            if is_v3_layout:
                if len(cells) < 3:
                    continue
                sym_idx += 1
                raw_sym = _clean(cells[0])
                sym_tex_clean = _norm_ws(raw_sym.replace("★", ""))
                sym_plain = _clean_plain(sym_tex_clean)
                meaning_clean = _clean(cells[1])
                anchor_clean = ""
                ref_clean, sym_url = _normalize_appendix_symbol_ref(
                    _clean(cells[2]),
                    chapter_by_num,
                    appendix_map=appendix_map,
                )
                sym_rec: dict[str, Any] = {
                    "id": f"sym-{sym_idx:03d}",
                    "symbol_tex": sym_tex_clean,
                    "symbol": sym_plain,
                    "meaning": meaning_clean,
                    "anchor": anchor_clean,
                    "plain": _clean_plain(meaning_clean),
                    "ref": ref_clean,
                    "domain": current_domain,
                    "cat": "symbols",
                    "initial": _initial_bucket(sym_plain),
                    "url": sym_url,
                }
                if english:
                    sym_rec["intuition"] = ""
                    sym_rec["category"] = "Symbols"
                symbols.append(sym_rec)
            else:
                if len(cells) < 4:
                    continue
                sym_idx += 1
                sym_tex_clean = _clean(cells[0])
                sym_plain = _clean_plain(sym_tex_clean)
                meaning_clean = _clean(cells[1])
                anchor_clean = _clean(cells[2])
                ref_clean = _clean(cells[3])
                intuition_clean = _clean(cells[4]) if (english and len(cells) >= 5) else ""
                if english:
                    plain_parts = [meaning_clean]
                    if anchor_clean:
                        plain_parts.append(f"({anchor_clean})")
                    if intuition_clean:
                        plain_parts.append(f"— {intuition_clean}")
                    plain_val = _clean_plain(" ".join(plain_parts))
                else:
                    plain_val = _clean_plain(
                        f"{meaning_clean}（{anchor_clean}）" if anchor_clean else meaning_clean
                    )
                sym_rec = {
                    "id": f"sym-{sym_idx:03d}",
                    "symbol_tex": sym_tex_clean,
                    "symbol": sym_plain,
                    "meaning": meaning_clean,
                    "anchor": anchor_clean,
                    "plain": plain_val,
                    "ref": ref_clean,
                    "domain": current_domain,
                    "cat": "symbols",
                    "initial": _initial_bucket(sym_plain),
                    "url": _resolve_ref_url(ref_clean, chapter_by_num, appendix_map=appendix_map),
                }
                if english:
                    sym_rec["intuition"] = intuition_clean
                    sym_rec["category"] = "Symbols"
                symbols.append(sym_rec)

    return rules_n1_n9, collisions, symbols, appendix_collisions_url


def _parse_en_legacy_alias_collisions(
    *,
    manifest: dict[str, Any] | None = None,
    root: Path = ROOT,
) -> list[dict[str, str]]:
    """Extract the P3 legacy-alias retirement rows from English Appendix A dynamically (0 CJK)."""
    if manifest is None:
        m_path = root / "scripts" / "book_manifest.json"
        manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
    appendix_path, appendix_html, appendix_sec_prefix = _appendix_a_info(manifest, root=root, english=True)
    if appendix_path is None:
        return []
    appendix_collisions_url = (
        f"{appendix_html}#sec-{appendix_sec_prefix.lower()}-1-2"
        if appendix_html
        else "index.html"
    )
    appendix_text = appendix_path.read_text(encoding="utf-8")
    in_collisions = False
    out: list[dict[str, str]] = []
    _h3_collisions_re = re.compile(r"^###\s+(?:[A-Z]|\d+)\.1\.2\b")
    _h3_end_re = re.compile(r"^(?:###\s+(?:[A-Z]|\d+)\.1\.3|##\s+(?:[A-Z]|\d+)\.2)\b")
    for raw_line in appendix_text.splitlines():
        line = raw_line.strip()
        if _h3_collisions_re.match(line):
            in_collisions = True
            continue
        if _h3_end_re.match(line):
            break
        if not in_collisions or "\\to" not in line:
            continue
        low_line = line.lower()
        if not any(k in low_line for k in ("legacy alias", "alias retirement", "alias lookup", "symbols_ssot.json")):
            continue
        for seg in _ALIAS_MATH_PAIR_RE.findall(line):
            lhs_tex, rhs_tex = seg.split("\\to", 1)
            lhs_tex = _strip_cjk(lhs_tex).strip()
            rhs_tex = _strip_cjk(rhs_tex).strip()
            if not lhs_tex or not rhs_tex:
                continue
            lhs_plain = _strip_cjk(_strip_tex_for_plain(f"${lhs_tex}$"))
            rhs_plain = _strip_cjk(_strip_tex_for_plain(f"${rhs_tex}$"))
            out.append(
                {
                    "symbol_tex": f"${lhs_tex} \\to {rhs_tex}$",
                    "symbol": f"{lhs_plain} → {rhs_plain}",
                    "conflict": f"Legacy draft alias ${lhs_tex}$ could collide across chapters",
                    "canonical": f"Unified onto canonical symbol ${rhs_tex}$",
                    "plain": _strip_cjk(
                        _tex_to_readable_plain(
                            f"Legacy alias retired: {lhs_plain} unified onto {rhs_plain} (matching schema/symbols_ssot.json)."
                        )
                    ),
                    "chapters": "Full book · P3 Legacy Alias Retirement",
                    "cat": "symbols",
                    "initial": _initial_bucket(lhs_plain),
                    "url": appendix_collisions_url,
                }
            )
    return out


def enrich_english_glossary_payload(
    payload: dict[str, Any],
    *,
    manifest: dict[str, Any] | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Ensure English glossary_data.js has full parity with ZH (0 CJK):

    - Merges schema/glossary_ssot.json (plain_en, related_labs, group_en, volume, top18_rank, ssot_anchor)
    - Appends the P3 legacy-alias collision entries dynamically from Appendix A
    - Attaches strictly-English symbols_ssot and active labs_lookup (with hasV2Audio)
    - Recomputes counts and bundle_sha256 deterministically
    """
    if manifest is None:
        m_path = root / "scripts" / "book_manifest.json"
        manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
    chapter_by_num = _build_chapter_num_map(manifest)
    appendix_map = _appendix_letter_map(manifest)
    ch_to_vol = _chapter_to_volume_slug_map(manifest)

    out = dict(payload)
    out["lang"] = "en"

    # 1. Merge glossary_ssot.json English metadata onto terms
    gl_ssot_path = root / "schema" / "glossary_ssot.json"
    gl_ssot_by_num: dict[str, dict[str, Any]] = {}
    if gl_ssot_path.is_file():
        gl_ssot_raw = json.loads(gl_ssot_path.read_text(encoding="utf-8"))
        for st in gl_ssot_raw.get("terms") or []:
            if isinstance(st, dict):
                sid = str(st.get("id") or "").strip().zfill(3)
                if sid:
                    gl_ssot_by_num[sid] = st

    terms: list[dict[str, Any]] = []
    for raw_t in payload.get("terms") or []:
        t = dict(raw_t)
        num = str(t.get("num") or "").strip().zfill(3)
        sr = gl_ssot_by_num.get(num, {})
        plain_en = _strip_cjk(_tex_to_readable_plain(_strip_md(str(sr.get("plain_en") or ""))))
        if not plain_en:
            plain_en = _strip_cjk(str(t.get("plain_en") or t.get("plain") or t.get("def_en") or ""))
        related_labs = [
            _strip_cjk(_strip_md(str(lid))).lower()
            for lid in (sr.get("related_labs") or t.get("related_labs") or [])
            if str(lid).strip()
        ]
        url_page = str(t.get("url") or "").split("#", 1)[0]
        raw_vol = _strip_cjk(_strip_md(str(sr.get("volume") or t.get("volume") or ""))).lower()
        term_vol = raw_vol or ch_to_vol.get(url_page, "")
        raw_top18 = sr.get("top18_rank") if "top18_rank" in sr else t.get("top18_rank")
        top18_rank = int(raw_top18) if isinstance(raw_top18, int) and not isinstance(raw_top18, bool) else None
        t["plain_en"] = plain_en
        t["volume"] = term_vol
        t["top18_rank"] = top18_rank
        t["related_labs"] = related_labs
        t["group_en"] = _strip_cjk(_strip_md(str(sr.get("group_en") or t.get("group_en") or "")))
        t["ssot_anchor"] = _strip_cjk(_strip_md(str(sr.get("anchor") or t.get("ssot_anchor") or f"term-{num}")))
        terms.append(t)

    # 2. Ensure Appendix A rules/symbols/collisions (supports both v3 A.1.1/A.2/A.3 and v2 21.1.1..3)
    appendix_path_en, appendix_html_en, appendix_sec_prefix_en = _appendix_a_info(
        manifest, root=root, english=True
    )
    appendix_text_en = appendix_path_en.read_text(encoding="utf-8") if appendix_path_en else ""
    tooltip_map = {k: dict(v) for k, v in (payload.get("tooltip_map") or {}).items()}

    if _is_v3_appendix_a_layout(appendix_text_en) or (
        not out.get("symbols") or not out.get("collisions") or len(out.get("rules_n1_n9") or []) != 9
    ):
        en_rules, en_collisions, en_symbols, _ = _parse_appendix_a_tables(
            appendix_text_en,
            appendix_html=appendix_html_en,
            appendix_sec_prefix=appendix_sec_prefix_en,
            chapter_by_num=chapter_by_num,
            appendix_map=appendix_map,
            english=True,
        )
        out["rules_n1_n9"] = en_rules
        out["symbols"] = en_symbols
        collisions = en_collisions
        for col_rec in collisions:
            key = col_rec["symbol"].split(",")[0].strip()
            if key and key not in tooltip_map:
                tooltip_map[key] = {
                    "id": col_rec["id"],
                    "title": _strip_cjk(_tex_to_readable_plain(f"Symbol Collision · {col_rec['symbol']}")),
                    "def": col_rec["plain"],
                    "ref": col_rec["chapters"],
                    "url": f"glossary.html#{col_rec['id']}",
                    "chapter_url": col_rec["url"],
                    "cat": "symbols",
                }
    else:
        collisions = [dict(c) for c in (payload.get("collisions") or [])]

    existing_symbols = {str(c.get("symbol") or "").strip() for c in collisions}
    if not _is_v3_appendix_a_layout(appendix_text_en):
        for alias_col in _parse_en_legacy_alias_collisions(manifest=manifest, root=root):
            if alias_col["symbol"] in existing_symbols:
                continue
            col_rec = {"id": f"col-{len(collisions) + 1:02d}", **alias_col}
            collisions.append(col_rec)
            existing_symbols.add(col_rec["symbol"])
            key = col_rec["symbol"].split(",")[0].strip()
            if key and key not in tooltip_map:
                tooltip_map[key] = {
                    "id": col_rec["id"],
                    "title": _strip_cjk(_tex_to_readable_plain(f"Symbol Collision · {col_rec['symbol']}")),
                    "def": col_rec["plain"],
                    "ref": col_rec["chapters"],
                    "url": f"glossary.html#{col_rec['id']}",
                    "chapter_url": col_rec["url"],
                    "cat": "symbols",
                }

    # Add plain_en to term tooltips
    term_by_id = {t["id"]: t for t in terms if t.get("id")}
    for tip in tooltip_map.values():
        t_match = term_by_id.get(str(tip.get("id") or ""))
        if t_match and t_match.get("plain_en"):
            tip["plain_en"] = t_match["plain_en"]

    # 3. Strictly-English symbols_ssot (0 CJK)
    sym_ssot_path = root / "schema" / "symbols_ssot.json"
    symbols_ssot_items: list[dict[str, Any]] = []
    symbol_capsules: dict[str, dict[str, Any]] = {}
    symbols_ssot_rules: list[dict[str, str]] = []
    symbols_ssot_ruling: dict[str, Any] = {}
    if sym_ssot_path.is_file():
        sym_ssot_raw = json.loads(sym_ssot_path.read_text(encoding="utf-8"))
        def _clean_en_ruling(val: Any) -> Any:
            if isinstance(val, dict):
                cleaned_dict: dict[str, Any] = {}
                for dk, dv in val.items():
                    if str(dk).endswith("_zh"):
                        continue
                    cleaned_dict[dk] = _clean_en_ruling(dv)
                return cleaned_dict
            if isinstance(val, list):
                return [_clean_en_ruling(item) for item in val]
            if isinstance(val, str):
                return _strip_cjk(_strip_md(val))
            if isinstance(val, (int, float, bool)) or val is None:
                return val
            return _strip_cjk(_strip_md(str(val)))

        raw_ruling = sym_ssot_raw.get("red_team_ruling") or {}
        if isinstance(raw_ruling, dict):
            symbols_ssot_ruling = _clean_en_ruling(raw_ruling)
        for rule in sym_ssot_raw.get("global_rules_n1_n9") or []:
            if isinstance(rule, dict):
                symbols_ssot_rules.append(
                    {
                        "id": _strip_cjk(_strip_md(str(rule.get("id") or ""))),
                        "title_en": _strip_cjk(_strip_md(str(rule.get("title_en") or ""))),
                    }
                )
        for s_item in sym_ssot_raw.get("symbols") or []:
            if not isinstance(s_item, dict):
                continue
            sid = _strip_cjk(_strip_md(str(s_item.get("id") or "")))
            latex_raw = _strip_cjk(_strip_md(str(s_item.get("latex") or "")))
            sym_plain = _strip_cjk(_tex_to_readable_plain(latex_raw))
            prim_ch = _strip_cjk(_strip_md(str(s_item.get("primary_chapter") or "")))
            capsule = {
                "id": sid,
                "latex": latex_raw,
                "symbol": sym_plain,
                "role": _strip_cjk(_strip_md(str(s_item.get("role") or ""))),
                "name_en": _strip_cjk(_strip_md(str(s_item.get("name_en") or ""))),
                "plain_en": _strip_cjk(_tex_to_readable_plain(_strip_md(str(s_item.get("plain_en") or "")))),
                "unit_en": _strip_cjk(_tex_to_readable_plain(_strip_md(str(s_item.get("unit_en") or "")))),
                "forbidden_bare": bool(s_item.get("forbidden_bare", False)),
                "primary_chapter": prim_ch,
                "url": _resolve_ref_url(prim_ch, chapter_by_num, appendix_map=appendix_map),
                "disambiguation_en": _strip_cjk(
                    _tex_to_readable_plain(_strip_md(str(s_item.get("disambiguation_en") or "")))
                ),
            }
            symbols_ssot_items.append(capsule)
            if sid:
                symbol_capsules[sid] = capsule

    # 4. Strictly-English labs_lookup (0 CJK)
    labs_lookup: dict[str, dict[str, Any]] = {}
    for lab_rec in extract_lab_records(manifest, root=root):
        lid = str(lab_rec["id"]).lower()
        rel_file = str(lab_rec["file"]).lstrip("/")
        title_en_clean = _strip_cjk(lab_rec["title_en"])
        labs_lookup[lid] = {
            "id": lid,
            "badge": _strip_cjk(lab_rec["badge"]),
            "title": title_en_clean,
            "title_en": title_en_clean,
            "chapters": _strip_cjk(lab_rec.get("chapters", "")),
            "file": rel_file,
            "hasV2Audio": bool(lab_rec.get("hasV2Audio", False)),
            "url_en": f"../{rel_file}?lang=en",
        }

    counts = dict(payload.get("counts") or {})
    counts["terms"] = len(terms)
    counts["symbols"] = len(out.get("symbols") or [])
    counts["symbols_ssot"] = len(symbols_ssot_items)
    counts["collisions"] = len(collisions)
    counts["rules"] = len(out.get("rules_n1_n9") or [])
    counts["tooltips"] = len(tooltip_map)
    counts["labs"] = len(labs_lookup)

    out["counts"] = counts
    out["terms"] = terms
    out["collisions"] = collisions
    out["symbols_ssot"] = {
        "count": len(symbols_ssot_items),
        "red_team_ruling": symbols_ssot_ruling,
        "global_rules_n1_n9": symbols_ssot_rules,
        "symbols": symbols_ssot_items,
        "capsules": symbol_capsules,
    }
    out["labs_lookup"] = labs_lookup
    out["tooltip_map"] = tooltip_map
    out["bundle_sha256"] = _canonical_sha256(
        {k: v for k, v in out.items() if k != "bundle_sha256"}
    )
    return out


def parse_glossary_bundle_data_en(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Compile the strictly-English glossary bundle with full parity against ZH."""
    from scripts import build_site_en

    base = build_site_en.parse_glossary_bundle_en(manifest, root=root)
    return enrich_english_glossary_payload(base, manifest=manifest, root=root)


# ---------------------------------------------------------------------------
# 2. Ecosystem Workbench Bundle (5 interactive tabs for ecosystem.html)
# ---------------------------------------------------------------------------

# 2026-12-25 curated official lifecycle notices & 3-track pricing baselines
# merged cleanly with reports/snapshots/2026-12.json so the dashboard reflects
# the 2026-12-25 edition even before or after snapshot refreshes.
_LIFECYCLE_2026_12_25_SUPPLEMENTS: list[dict[str, Any]] = [
    {
        "provider": "OpenAI",
        "apis": ["Sora 2", "Sora 2 Pro"],
        "status": "permanently_shutdown",
        "effective_date": "2026-09-24",
        "recommended_replacement": "OpenMOSS MOVA / LTX-2.5 / Kling 4.5 Preview",
        "note": "已于 2026-09-24 硬停服，仅留作视频+音频联合生成历史参照。",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["lyria-realtime-exp"],
        "status": "permanently_shutdown",
        "effective_date": "2026-12-15",
        "recommended_replacement": "Lyria 4 ($0.10/曲, 48 kHz 立体声)",
        "note": "2026-12-15 同日硬停服，由 Lyria 4 正式接棒。",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"],
        "status": "price_change_upcoming",
        "scheduled_shutdown": "2027-01-01",
        "recommended_replacement": "2027-01-01 起按官方新价表执行（2× 调价）",
        "note": "Flash TTS 由 $9 → $18 / 1M 音频输出 token；Flash-Lite TTS 由 $6 → $12 / 1M。",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-4o", "gpt-4.1 (audio/chat legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-14",
        "recommended_replacement": "gpt-live-1.2 / gpt-realtime-2.1",
        "note": "OpenAI 2027 Q1 退市潮第 2 批，请提前完成音频入口迁移。",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-realtime (legacy)", "gpt-audio (legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-20",
        "recommended_replacement": "gpt-live-1.2 / gpt-realtime-2.1",
        "note": "OpenAI 2027 Q1 退市潮第 3 批，旧版实时与音频端点下线。",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-3.1-flash-tts-preview"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-01-30",
        "recommended_replacement": "gemini-3.8-flash-tts",
        "note": "官方停服窗口顺延至 2027-01-30（截至 2026-12-25 仍在过渡期）。",
    },
    {
        "provider": "OpenAI",
        "apis": ["whisper-1", "gpt-4o-transcribe (legacy)"],
        "status": "deprecated",
        "scheduled_shutdown": "2027-02-26",
        "recommended_replacement": "gpt-transcribe ($0.0045/min) / gpt-live-transcribe ($0.017/min)",
        "note": "OpenAI 2027 Q1 退市潮第 4 批，经典 whisper-1 API 正式退出。",
    },
    {
        "provider": "Google DeepMind",
        "apis": ["gemini-live-1", "gemini-live-duplex-1"],
        "status": "active",
        "release_date": "2026-12-16",
        "recommended_replacement": "GA 现役主力",
        "note": "gemini-live-1 支持 95% 隐式上下文缓存与 1 FPS 视频 $0.015/min；gemini-live-duplex-1 采用按秒线性计费（音频 $0.09/min、音视频 $0.105/min、待机 $0.02/min）。",
    },
    {
        "provider": "Meta",
        "apis": ["muse-realtime-voice-1.0 (Meta Muse)"],
        "status": "active",
        "release_date": "2026-12-17",
        "recommended_replacement": "GA 现役主力",
        "note": "Meta 首款开发者原生全双工 S2S API（wss://api.meta.ai/v1/voice/realtime），定价 $0.02/min，支持异步后台任务委派。",
    },
    {
        "provider": "OpenAI",
        "apis": ["gpt-live-1.2"],
        "status": "active",
        "release_date": "2026-12-18",
        "recommended_replacement": "GA 现役主力",
        "note": "原生全双工音视频与屏幕共享，纯音频 $0.05/min、音视频 $0.07/min、待机 $0.02/min（后端 LLM 另计）。",
    },
    {
        "provider": "Mistral AI",
        "apis": ["Voxtral 3.1 (Transcribe / Realtime / Mini TTS 3.1)"],
        "status": "active",
        "release_date": "2026-12-21",
        "recommended_replacement": "替代 Voxtral 3",
        "note": "Mini Transcribe 3.1 $0.0035/min、Realtime 3.1 $0.008/min、Mini TTS 3.1 统一 $13/1M 字符（39 语/43 音色）。",
    },
    {
        "provider": "Alibaba",
        "apis": ["qwen3.8-omni-flash-realtime"],
        "status": "active",
        "release_date": "2026-12-23",
        "recommended_replacement": "Model Studio OpenAI 兼容 Realtime API",
        "note": "亚秒级全模态实时语音流节点（注意与纯文本输出 qwen3.8-omni-flash 区分）。",
    },
]

_METRIC_RULERS: list[dict[str, Any]] = [
    {
        "id": "wer",
        "name": "WER / CER / MER（词/字/混说错率）",
        "name_en": "WER / CER / MER (Word / Character / Mixed Error Rate)",
        "direction": "越低越好 (↓)",
        "direction_en": "Lower is better (↓)",
        "unit": "%",
        "unit_en": "%",
        "tiers": [
            {"level": "excellent", "label": "优秀", "label_en": "Excellent", "range": "< 3% (干净) / < 7% (复杂)", "range_en": "< 3% (clean) / < 7% (noisy)", "feel": "几乎无需人工校对，专业术语偶发拼写偏差。", "feel_en": "Virtually publication-ready; rare proper-noun slips."},
            {"level": "good", "label": "可用", "label_en": "Usable", "range": "3%–6% (干净) / 7%–12% (噪声)", "range_en": "3%–6% (clean) / 7%–12% (noisy)", "feel": "日常对话与字幕通顺，长尾专有名词需热词/RAG 纠偏。", "feel_en": "Smooth daily dialogue/captions; long-tail terms benefit from hotwords or RAG."},
            {"level": "warn", "label": "警戒", "label_en": "Caution", "range": "12%–20%", "range_en": "12%–20%", "feel": "每句出现 1–3 个错词，下游 LLM 意图理解开始频繁跑偏。", "feel_en": "1–3 wrong words per utterance; downstream LLM intent drifts frequently."},
            {"level": "bad", "label": "不可用", "label_en": "Unusable", "range": "> 20%", "range_en": "> 20%", "feel": "语义残缺严重，语音智能体进入频繁反问死循环。", "feel_en": "Severe meaning loss; voice agent enters endless clarification loops."},
        ],
        "redline": "必须锁定同一文本归一化器（如 Whisper Normalizer）；中英混说必须报 MER，不可只报英文 WER。",
        "redline_en": "Lock one identical text normalizer (e.g., Whisper Normalizer); report MER for code-switching rather than English-only WER.",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "v2v",
        "name": "V2V 端到端响应延迟 / TTFA 首音延迟",
        "name_en": "V2V End-to-End Turn Latency / TTFA",
        "direction": "越低越好 (↓)",
        "direction_en": "Lower is better (↓)",
        "unit": "ms",
        "unit_en": "ms",
        "tiers": [
            {"level": "excellent", "label": "电话级自然", "label_en": "Human-Like", "range": "V2V < 350 ms / TTFA < 180 ms", "range_en": "V2V < 350 ms / TTFA < 180 ms", "feel": "接近人类面对面 ~200 ms 接话节拍，几乎感觉不到机器停顿。", "feel_en": "Matches human ~200 ms turn-taking cadence with no perceptible stall."},
            {"level": "good", "label": "流畅对话", "label_en": "Fluid", "range": "V2V 350–550 ms / TTFA 180–300 ms", "range_en": "V2V 350–550 ms / TTFA 180–300 ms", "feel": "交互顺畅，搭配真实打断（≤150 ms 收声）体感优秀。", "feel_en": "Responsive conversation; feels crisp when paired with <=150 ms barge-in stop."},
            {"level": "warn", "label": "明显停顿", "label_en": "Noticeable Lag", "range": "V2V 600–1000 ms", "range_en": "V2V 600–1000 ms", "feel": "用户常误以为系统没听见而重复开口，触发二次误打断。", "feel_en": "Users assume the system did not hear them and speak again, causing double barge-in."},
            {"level": "bad", "label": "对讲机死寂", "label_en": "Walkie-Talkie Stall", "range": "V2V > 1100 ms", "range_en": "V2V > 1100 ms", "feel": "传统三级级联典型死寂等待，自然聊天节奏彻底破坏。", "feel_en": "Classic 3-stage cascade dead air that breaks natural dialogue rhythm."},
        ],
        "redline": "必须给出 P50/P95/P99 尾延迟与完整链路（含 VAD/EOT + 网络抖动），不能只报单模块首帧时间。",
        "redline_en": "Report P50/P95/P99 tail latency over the full pipeline (including VAD/EOT and network jitter), not single-module TTFT.",
        "chapter_url": "18_full-duplex-16step-webrtc-svad.html",
    },
    {
        "id": "utmos",
        "name": "MOS 真人盲听 / UTMOS 代理自然度",
        "name_en": "Human Blind MOS / UTMOS Proxy Naturalness",
        "direction": "越高越好 (↑)",
        "direction_en": "Higher is better (↑)",
        "unit": "1–5 分",
        "unit_en": "1–5 scale",
        "tiers": [
            {"level": "excellent", "label": "接近真人", "label_en": "Near-Human", "range": "≥ 4.2", "range_en": ">= 4.2", "feel": "音色饱满自然、韵律流畅，盲听难辨人机。", "feel_en": "Rich timbre and fluid prosody; hard to distinguish from human speech in blind listening."},
            {"level": "good", "label": "商用可听", "label_en": "Commercial Ready", "range": "3.8–4.2", "range_en": "3.8–4.2", "feel": "清晰顺耳，但长句重音、情感转折或呼吸感偶显平淡。", "feel_en": "Clean and pleasant, though long-form emphasis or breathiness can sound slightly flat."},
            {"level": "warn", "label": "明显合成感", "label_en": "Synthetic Artifacts", "range": "3.2–3.8", "range_en": "3.2–3.8", "feel": "出现轻度金属味、平调或接缝不连贯，久听易疲劳。", "feel_en": "Mild metallic timbre, flat intonation, or chunk seams; fatiguing over long sessions."},
            {"level": "bad", "label": "严重劣化", "label_en": "Degraded", "range": "< 3.2", "range_en": "< 3.2", "feel": "电音蜂鸣、吞字糊音或声调坍缩，无法用于对话交付。", "feel_en": "Buzzing, slurred syllables, or tonal collapse; unsuitable for delivery."},
        ],
        "redline": "红线 1：严禁跨听测面板直接比较绝对 MOS 分；红线 2：UTMOS 等代理分绝不等同真人盲听。",
        "redline_en": "Redline 1: Never compare absolute MOS across different panels; Redline 2: UTMOS proxies never replace human blind listening.",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "sim",
        "name": "SIM-o（原始参考说话人相似度）",
        "name_en": "SIM-o (Original-Reference Speaker Similarity)",
        "direction": "越高越好 (↑)",
        "direction_en": "Higher is better (↑)",
        "unit": "余弦 [-1, 1]",
        "unit_en": "cosine [-1, 1]",
        "tiers": [
            {"level": "excellent", "label": "高度像本人", "label_en": "Strong Match", "range": "≥ 0.72", "range_en": ">= 0.72", "feel": "音色、发声位置与声纹特征高度贴合参考人。", "feel_en": "Timbre, vocal placement, and speaker identity closely track the original reference."},
            {"level": "good", "label": "明显相似", "label_en": "Clear Resemblance", "range": "0.60–0.72", "range_en": "0.60–0.72", "feel": "听得出是同一人，但强情绪或跨语种时音色略漂移。", "feel_en": "Recognizable as the same speaker, with slight drift under strong emotion or cross-lingual transfer."},
            {"level": "warn", "label": "似是而非", "label_en": "Loose Match", "range": "0.45–0.60", "range_en": "0.45–0.60", "feel": "仅性别与大致年龄相近，熟人一听即知换人。", "feel_en": "Only gender and rough age match; familiar listeners immediately notice a different speaker."},
            {"level": "bad", "label": "音色丢失", "label_en": "Identity Lost", "range": "< 0.45", "range_en": "< 0.45", "feel": "完全退化为模型默认音色。", "feel_en": "Collapses back to the model's generic default voice."},
        ],
        "redline": "跨模型比较必须锁定 SIM-o（对比原始参考波形），严禁用 SIM-r（对比编解码重建波形）虚高刷分。",
        "redline_en": "Always compare SIM-o against the raw reference waveform; never report inflated SIM-r against codec-reconstructed audio.",
        "chapter_url": "31_eval-principles-anti-shortcuts.html",
    },
    {
        "id": "rtf",
        "name": "帧移归一化 RTF / RTFx（实时率）",
        "name_en": "Hop-Normalized RTF / RTFx (Real-Time Factor)",
        "direction": "RTF 越低越好 (↓) / RTFx 越高越好 (↑)",
        "direction_en": "Lower RTF (↓) / Higher RTFx (↑)",
        "unit": "倍速",
        "unit_en": "ratio / x real-time",
        "tiers": [
            {"level": "excellent", "label": "高并发余量", "label_en": "High Concurrency", "range": "RTF < 0.10 (RTFx > 10×)", "range_en": "RTF < 0.10 (RTFx > 10x)", "feel": "单卡可稳定承载数十路并发流式会话，尾延迟极稳。", "feel_en": "One GPU serves dozens of concurrent streaming sessions with stable tail latency."},
            {"level": "good", "label": "稳定实时", "label_en": "Steady Real-Time", "range": "RTF 0.10–0.50 (RTFx 2–10×)", "range_en": "RTF 0.10–0.50 (RTFx 2–10x)", "feel": "满足单路至中并发实时流式播报，不积压队列。", "feel_en": "Handles single to medium concurrency cleanly without queue build-up."},
            {"level": "warn", "label": "队列临界", "label_en": "Queue Critical", "range": "RTF 0.50–0.95", "range_en": "RTF 0.50–0.95", "feel": "轻度流量尖峰即引发队列积压，首帧与块间抖动飙升。", "feel_en": "Small traffic bursts cause queue backlog and sharp TTFA/jitter spikes."},
            {"level": "bad", "label": "无法实时", "label_en": "Non-Real-Time", "range": "RTF ≥ 1.0 (RTFx ≤ 1×)", "range_en": "RTF >= 1.0 (RTFx <= 1x)", "feel": "算得比播放慢，持续说话时滞后按 (RTF−1)·T 线性雪崩。", "feel_en": "Slower than playback; lag snowballs linearly as (RTF - 1) * T."},
        ],
        "redline": "红线 3：流式 RTF 必须按新增帧移时长 D_hop 归一化，严禁除以重叠窗长 D_win 虚报实时性。",
        "redline_en": "Redline 3: Normalize streaming RTF by new hop duration D_hop, never by overlapping window D_win.",
        "chapter_url": "22_streaming-serving-quant-rollback.html",
    },
    {
        "id": "erle",
        "name": "ERLE（回声返回损耗增强）",
        "name_en": "ERLE (Echo Return Loss Enhancement)",
        "direction": "越高越好 (↑)",
        "direction_en": "Higher is better (↑)",
        "unit": "dB",
        "unit_en": "dB",
        "tiers": [
            {"level": "excellent", "label": "干净免自打断", "label_en": "Self-Barge-In Free", "range": "≥ 25 dB", "range_en": ">= 25 dB", "feel": "外放播报几乎不串回麦克风，全双工可放心边说边听。", "feel_en": "Loudspeaker playback barely leaks into the mic; safe for true full-duplex."},
            {"level": "good", "label": "商用合格", "label_en": "Production OK", "range": "15–25 dB", "range_en": "15–25 dB", "feel": "正常室内音量下稳定工作，极端贴近喇叭偶需残余抑制。", "feel_en": "Stable at normal room volume; close-mic playback may need residual suppression."},
            {"level": "warn", "label": "回声渗漏", "label_en": "Echo Leakage", "range": "8–15 dB", "range_en": "8–15 dB", "feel": "大音量外放时助手频繁被自己声音触发虚假打断。", "feel_en": "Loud playback repeatedly triggers false self-barge-in interruptions."},
            {"level": "bad", "label": "自打断死循环", "label_en": "Self-Interrupt Loop", "range": "< 8 dB", "range_en": "< 8 dB", "feel": "刚开口 100 ms 就被回声打断收声，彻底结巴失效。", "feel_en": "Echo cuts off the assistant within 100 ms of speaking, causing stuttering failure."},
        ],
        "redline": "真机验收必须在扬声器与麦克风共存（免提/蓝牙/会议室混响）场景实测，不可仅靠耳机环境过关。",
        "redline_en": "Validate on real speaker+mic devices (speakerphone, Bluetooth, reverberant rooms), never headphones alone.",
        "chapter_url": "21_voice-agents-frameworks-edge-cases.html",
    },
    {
        "id": "sync",
        "name": "音画同步偏移 Δ_sync（ITU-R BT.1359）",
        "name_en": "Audio-Visual Sync Offset Δ_sync (ITU-R BT.1359)",
        "direction": "越接近 0 ms 越好",
        "direction_en": "Closer to 0 ms is better",
        "unit": "ms（负=音晚，正=音早）",
        "unit_en": "ms (negative=audio late, positive=audio early)",
        "tiers": [
            {"level": "excellent", "label": "难以察觉", "label_en": "Imperceptible", "range": "−45 ms 至 +15 ms", "range_en": "-45 ms to +15 ms", "feel": "口型与声音严丝合缝，广播级数字人标准。", "feel_en": "Broadcast-grade lip sync where audio and mouth motion feel locked."},
            {"level": "good", "label": "安全可接受", "label_en": "Acceptable", "range": "−125 ms 至 +45 ms", "range_en": "-125 ms to +45 ms", "feel": "符合 ITU-R BT.1359 容忍窗（人耳对声音滞后更宽容）。", "feel_en": "Within ITU-R BT.1359 tolerance (humans tolerate late audio far better than early audio)."},
            {"level": "warn", "label": "明显对不上嘴", "label_en": "Visible Drift", "range": "−185 至 −125 ms 或 +45 至 +90 ms", "range_en": "-185 to -125 ms or +45 to +90 ms", "feel": "观众直观感到口型漂移，沉浸感显著下降。", "feel_en": "Viewers immediately notice lip-sync drift and lose immersion."},
            {"level": "bad", "label": "声画割裂", "label_en": "Desynced", "range": "< −185 ms 或 > +90 ms", "range_en": "< -185 ms or > +90 ms", "feel": "声音与画面明显脱节，严重影响理解与信任度。", "feel_en": "Audio and video feel disconnected, harming comprehension and trust."},
        ],
        "redline": "人眼与人耳对音画偏移高度不对称：声音超前 +45 ms 即已出戏，远比滞后敏感。",
        "redline_en": "AV perception is strongly asymmetric: audio leading by +45 ms already feels broken, much tighter than lag.",
        "chapter_url": "37_elective-spatial-arrays-avatars-embodied.html",
    },
]


def _classify_license_traffic_light(code: str, trap: str) -> tuple[str, list[str]]:
    low = f"{code} {trap}".lower()
    layers: list[str] = []
    if any(k in low for k in ("gpl", "agpl", "copyleft", "code")):
        layers.append("代码层")
    if any(k in low for k in ("weight", "checkpoint", "research", "nc", "non-commercial", "cpml", "revenue", "mau", "rail", "community", "facl", "closed")):
        layers.append("权重层")
    if any(k in low for k in ("dataset", "corpus", "emilia", "wham", "ears", "indicvoices", "provenance", "taint", "data")):
        layers.append("数据层")
    if any(k in low for k in ("dep", "whisper", "hubert", "wavlm", "muq", "phonemizer", "espeak", "llama", "gemma")):
        layers.append("依赖层")
    if not layers:
        layers.append("权重层")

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
            "0 免费商用",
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


def _days_until(target_date_str: str, cutoff_str: str) -> int | None:
    try:
        t = date.fromisoformat(target_date_str)
        c = date.fromisoformat(cutoff_str)
        return (t - c).days
    except Exception:
        return None


def _canonical_api_token(name: str) -> str:
    """Normalize an API endpoint label for cross-source deduplication."""
    s = re.sub(r"\([^)]*\)", " ", str(name or ""))
    s = re.sub(r"\bstack\b", " ", s, flags=re.IGNORECASE)
    return _norm_ws(s).lower()


def _normalize_lifecycle_entries(
    snapshot_notices: list[dict[str, Any]],
    cutoff_date: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    key_to_item: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def _add(raw: dict[str, Any], source_tag: str) -> None:
        provider = _strip_md(str(raw.get("provider") or ""))
        apis_raw = raw.get("apis") or ([raw["api"]] if raw.get("api") else raw.get("models") or ([raw["product"]] if raw.get("product") else []))
        apis = [_strip_md(str(a)) for a in apis_raw if str(a).strip()]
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

        norm_tokens = [_canonical_api_token(a) for a in apis]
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
            existing_norms = {_canonical_api_token(a) for a in matched_existing["apis"]}
            for a in apis:
                nt = _canonical_api_token(a)
                if nt and nt not in existing_norms:
                    matched_existing["apis"].append(a)
                    existing_norms.add(nt)
                    key_to_item[(provider.lower(), status, target_date, nt)] = matched_existing
            seen_exact.add(exact_key)
            return

        seen_exact.add(exact_key)

        days_left = _days_until(target_date, cutoff_date) if target_date and status in ("deprecated", "price_change_upcoming") else None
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
            "replacement": _strip_md(str(raw.get("recommended_replacement") or "")),
            "note": _strip_md(str(raw.get("note") or "")),
            "source_tag": source_tag,
        }
        items.append(rec)
        for tok in norm_tokens:
            key_to_item[(provider.lower(), status, target_date, tok)] = rec

    # Align strictly with reports/snapshots/2026-12.json (27 authoritative notices);
    # only fall back to curated supplements when snapshot notices are absent.
    valid_snapshot = [entry for entry in snapshot_notices if isinstance(entry, dict)]
    if valid_snapshot:
        for entry in valid_snapshot:
            _add(entry, "snapshot")
    else:
        for entry in _LIFECYCLE_2026_12_25_SUPPLEMENTS:
            _add(entry, cutoff_date)

    urgency_rank = {"shutdown": 0, "critical": 1, "warn": 2, "caution": 3, "active": 4}
    items.sort(
        key=lambda x: (
            urgency_rank.get(x["urgency"], 9),
            x["days_left"] if isinstance(x["days_left"], int) else 99999,
            x["provider"],
        )
    )
    return items


def _clean_sota_matrices(raw_matrices: dict[str, Any]) -> list[dict[str, Any]]:
    meta_map = {
        "matrix_1_open_asr_leaderboard": ("ASR 语音识别与多语转写", "Ch 06–08 / Ch 32"),
        "matrix_2_seed_tts_and_emergent_tts": ("TTS 语音合成与零样本克隆", "Ch 17 / Ch 35 / Ch 34"),
        "matrix_3_neural_codec_reconstruction": ("神经音频 Codec 重建与低码率", "Ch 17 / Ch 34"),
        "matrix_4_audio_understanding_and_reasoning": ("音频理解与声学推理（MMAU / MMAR）", "Ch 10–11 / Ch 15 / Ch 33"),
        "matrix_5_full_duplex_and_voice_agent": ("全双工对话与 Voice Agent（Tau / FDB）", "Ch 18–21 / Ch 33"),
        "matrix_6_omni_modal_and_long_audio": ("全模态理解与长音频（Omni / Video-MME）", "Ch 12–15 / Ch 33"),
        "matrix_7_audiogen_v2a_music_sep": ("音乐、音效与音视频联合生成", "Ch 36 / Ch 32"),
    }
    subtable_labels = {
        "entries": "核心主表",
        "granite_speech_5_0_paper_7set": "7 集论文口径（Granite 5.0）",
        "revised_2026_9set_with_urgent24": "2026 修订 9 集（含 URGENT24 噪声）",
        "same_harness_multilingual_qwen3_asr_tab3": "多语同口径（Qwen3-ASR Tab.3）",
        "same_harness_mandarin_4set_firered": "中文 4 集同口径（FireRed）",
        "hf_2026_06_26_7set_no_tedlium": "HF 2026-06 7 集（不含 TEDLIUM）",
        "seed_tts_eval": "Seed-TTS-Eval 零样本评测",
        "minimax_multilingual_tts_fish_s2": "多语种 TTS 同口径对照",
        "edge_and_expressive_tts_2026": "2026 端侧与表现力 TTS",
        "emergent_tts_eval_winrate_vs_gpt4o_mini_tts_alloy": "EmergentTTS-Eval 胜率（2025-05 基线）",
        "static_subjective_scores": "TTSDS2 静态主观校准分",
        "artificial_analysis_voice_arena_2026_12": "Artificial Analysis 语音竞技场（2026-12）",
        "signal_and_perceptual_table": "信号重建与感知指标主表",
        "librispeech_2026_transformer_codecs": "2026 Transformer Codec",
        "specialized_and_continuous_codecs_2026": "低帧率与连续潜空间 Codec",
        "ultra_low_bitrate_generative_codecs": "超低码率生成式 Codec",
        "full_duplex_bench_v1_v15": "Full-Duplex-Bench v1 / v1.5",
        "full_duplex_2026_frontier": "2026 全双工前沿对照",
        "full_duplex_bench_v3": "Full-Duplex-Bench v3",
        "voice_agent_bench_table3": "VoiceAgentBench",
        "tau3_voice_late_2026": "Tau-Voice / Tau3 2026 下半年",
        "long_audio_benchmarks": "长音频基准",
        "subtable_a_v2a_foley": "A. 视听拟音 V2A / Foley",
        "subtable_b_full_song_music": "B. 全曲音乐生成",
        "subtable_c_prompted_separation_and_se": "C. 提示分离与语音增强",
        "vggsound_mmaudio_tab1": "A1. VGGSound (MMAudio 表 1)",
        "thinksound_cot_tab1": "A2. ThinkSound CoT (表 1)",
        "kling_audio_eval_and_moviegen_hunyuan": "A3. Kling / MovieGen / Hunyuan",
        "vggsound_audiox_tab3": "A4. VGGSound (AudioX 表 3)",
        "wildsongbench_yue2_tab1_tab2": "B1. WildSongBench (YuE2 表 1/2)",
        "ace_step_15_tab1_and_diffrhythm2": "B2. ACE-Step 1.5 / DiffRhythm 2",
    }

    def _append_table_rows(t_key: str, t_label: str, row_list: list[Any], tables_acc: list[dict[str, Any]]) -> None:
        if not (isinstance(row_list, list) and row_list and all(isinstance(r, dict) for r in row_list)):
            return
        cols: list[str] = []
        rows: list[dict[str, Any]] = []
        for row in row_list:
            flat: dict[str, Any] = {}
            for rk, rv in row.items():
                if isinstance(rv, (dict, list)):
                    flat[rk] = json.dumps(_strip_md_deep(rv), ensure_ascii=False)
                elif isinstance(rv, str):
                    flat[rk] = _strip_md(rv)
                else:
                    flat[rk] = rv
                if rk not in cols:
                    cols.append(rk)
            rows.append(flat)
        tables_acc.append(
            {
                "key": t_key,
                "label": t_label,
                "columns": cols,
                "rows": rows,
            }
        )

    out: list[dict[str, Any]] = []
    for idx, (m_key, m_val) in enumerate(raw_matrices.items(), start=1):
        if not isinstance(m_val, dict):
            continue
        title, ch_ref = meta_map.get(m_key, (m_key, "Ch 15"))
        proto = m_val.get("protocol_8_elements") or {}
        tables: list[dict[str, Any]] = []
        for sub_key, sub_val in m_val.items():
            if sub_key == "protocol_8_elements":
                continue
            if isinstance(sub_val, list):
                _append_table_rows(sub_key, subtable_labels.get(sub_key, sub_key), sub_val, tables)
            elif isinstance(sub_val, dict):
                if isinstance(sub_val.get("entries"), list):
                    _append_table_rows(sub_key, subtable_labels.get(sub_key, sub_key), sub_val["entries"], tables)
                else:
                    for nested_key, nested_val in sub_val.items():
                        if isinstance(nested_val, dict) and isinstance(nested_val.get("entries"), list):
                            _append_table_rows(
                                f"{sub_key}__{nested_key}",
                                subtable_labels.get(nested_key, nested_key),
                                nested_val["entries"],
                                tables,
                            )
                        elif isinstance(nested_val, list):
                            _append_table_rows(
                                f"{sub_key}__{nested_key}",
                                subtable_labels.get(nested_key, nested_key),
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
                    "dataset": _strip_md(str(proto.get("dataset_and_split") or "")),
                    "metric": _strip_md(str(proto.get("metric_definition") or "")),
                    "baseline": _strip_md(str(proto.get("baseline") or "")),
                    "caveat": _strip_md(str(proto.get("stats_caveat") or "")),
                    "hardware": _strip_md(str(proto.get("hardware_context") or "")),
                },
                "tables": tables,
                "total_rows": sum(len(t["rows"]) for t in tables),
            }
        )
    return out


def parse_errata_changelog(*, root: Path = ROOT) -> list[dict[str, Any]]:
    """Parse docs/errata-*.md files into a structured reverse-chronological changelog timeline."""
    docs_dir = root / "docs"
    if not docs_dir.is_dir():
        return []
    editions: list[dict[str, Any]] = []
    errata_files = sorted(docs_dir.glob("errata-*.md"), reverse=True)
    for path in errata_files:
        raw_text = path.read_text(encoding="utf-8")
        m_date = re.search(r"errata-(\d{4}-\d{2}-\d{2})\.md$", path.name)
        ed_date = m_date.group(1) if m_date else path.stem
        title_zh = ed_date
        title_en = f"{ed_date} Edition Notes"
        summary_zh = ""
        summary_en = ""
        items: list[dict[str, str]] = []
        current_section = ""

        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if line.startswith("# ") and title_zh == ed_date:
                heading = _strip_md(line[2:])
                if "·" in heading:
                    p_zh, p_en = heading.split("·", 1)
                    title_zh = _norm_ws(p_zh)
                    title_en = _norm_ws(p_en) or title_zh
                else:
                    title_zh = heading
                    title_en = heading
                continue
            if line.startswith("## "):
                current_section = _strip_md(line[3:])
                continue
            if not summary_zh and line and not line.startswith((">", "#", "|", "-", "1.", "2.", "3.")):
                cleaned = _strip_md(line)
                if _CJK_RE.search(cleaned):
                    summary_zh = cleaned
                elif not summary_en:
                    summary_en = cleaned
                continue
            if not summary_en and line and not line.startswith((">", "#", "|", "-", "1.", "2.", "3.")):
                cleaned = _strip_md(line)
                if not _CJK_RE.search(cleaned) and len(cleaned) >= 24:
                    summary_en = cleaned
                continue
            if not line.startswith("|"):
                continue
            cells = _split_md_table_row(line)
            if len(cells) < 4 or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                continue
            c0 = _strip_md(cells[0])
            if not re.fullmatch(r"\d{1,3}", c0):
                continue
            items.append(
                {
                    "num": c0.zfill(2),
                    "section": current_section,
                    "location": _strip_md(cells[1]),
                    "summary_zh": _strip_md(cells[2]),
                    "check_en": _strip_md(cells[3]),
                }
            )

        editions.append(
            {
                "date": ed_date,
                "file": f"docs/{path.name}",
                "title_zh": title_zh,
                "title_en": title_en,
                "summary_zh": summary_zh or f"{ed_date} 版次勘误与口径说明。",
                "summary_en": summary_en or f"Edition notes and verification log for {ed_date}.",
                "item_count": len(items),
                "items": items,
            }
        )
    return editions


def _parse_hb06_table_rows(
    md_path: Path,
    heading_prefix: str,
    id_pattern: str,
    min_cols: int,
) -> list[list[str]]:
    """Extract cleaned Markdown table rows under a specific ### heading in HB-06."""
    if not md_path.is_file():
        return []
    rows: list[list[str]] = []
    in_section = False
    id_re = re.compile(id_pattern)
    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("### "):
            if line.startswith(heading_prefix):
                in_section = True
                continue
            if in_section:
                break
        elif line.startswith("## ") and in_section:
            break
        if not in_section or not line.startswith("|"):
            continue
        cells = _split_md_table_row(line)
        if len(cells) < min_cols or all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        cleaned = [_strip_md(c) for c in cells]
        if not id_re.fullmatch(cleaned[0]):
            continue
        rows.append(cleaned)
    return rows


def _classify_regulation_status(status_zh: str, status_en: str) -> str:
    blob = f"{status_zh} {status_en}".lower()
    if any(tok in blob for tok in ("pending", "not enacted", "审议中", "未颁布", "待决")):
        return "pending"
    if any(tok in blob for tok in ("enacted", "已签署")) and "in force" not in blob:
        return "enacted"
    if "已签署/已生效" in blob or "enacted / in force" in blob:
        return "enacted"
    return "in_force"


def parse_hb06_regulations(*, root: Path = ROOT) -> list[dict[str, Any]]:
    """Parse global audio AI regulatory schedule (HB-06 §3.4, ZH + EN single source)."""
    zh_path = root / "codes" / "chapters" / "ch00" / "research" / "06_benchmarks_errata_and_licenses.md"
    en_path = root / "codes" / "chapters" / "ch00" / "research_en" / "06_benchmarks_errata_and_licenses.md"
    zh_rows = _parse_hb06_table_rows(zh_path, "### 3.4 ", r"REG-\d{2}", 6)
    en_rows = _parse_hb06_table_rows(en_path, "### 3.4 ", r"REG-\d{2}", 6)
    en_by_id = {row[0]: row for row in en_rows}

    records: list[dict[str, Any]] = []
    for row in zh_rows:
        rid = row[0]
        en_row = en_by_id.get(rid)
        jurisdiction_zh, statute_zh, effective_zh, scope_zh, action_zh = row[1:6]
        if en_row:
            jurisdiction_en, statute_en, effective_en, scope_en, action_en = en_row[1:6]
        else:
            jurisdiction_en = _strip_cjk(jurisdiction_zh) or rid
            statute_en = _strip_cjk(statute_zh) or rid
            effective_en = _strip_cjk(effective_zh)
            scope_en = _strip_cjk(scope_zh)
            action_en = _strip_cjk(action_zh)
        records.append(
            {
                "id": rid,
                "status": _classify_regulation_status(effective_zh, effective_en),
                "jurisdiction_zh": jurisdiction_zh,
                "jurisdiction_en": _norm_ws(_CJK_STRIP_RE.sub(" ", jurisdiction_en)),
                "statute_zh": statute_zh,
                "statute_en": _norm_ws(_CJK_STRIP_RE.sub(" ", statute_en)),
                "effective_zh": effective_zh,
                "effective_en": _norm_ws(_CJK_STRIP_RE.sub(" ", effective_en)),
                "scope_zh": scope_zh,
                "scope_en": _norm_ws(_CJK_STRIP_RE.sub(" ", scope_en)),
                "action_zh": action_zh,
                "action_en": _norm_ws(_CJK_STRIP_RE.sub(" ", action_en)),
                "chapter_ref": "Ch27–28",
            }
        )
    return records


def parse_hb06_extended_catalog(*, root: Path = ROOT) -> list[dict[str, Any]]:
    """Parse extended book-wide model/framework/benchmark catalog (HB-06 §2.3, ZH + EN)."""
    zh_path = root / "codes" / "chapters" / "ch00" / "research" / "06_benchmarks_errata_and_licenses.md"
    en_path = root / "codes" / "chapters" / "ch00" / "research_en" / "06_benchmarks_errata_and_licenses.md"
    zh_rows = _parse_hb06_table_rows(zh_path, "### 2.3 ", r"EXT-\d{2,3}", 7)
    en_rows = _parse_hb06_table_rows(en_path, "### 2.3 ", r"EXT-\d{2,3}", 7)
    en_by_id = {row[0]: row for row in en_rows}

    records: list[dict[str, Any]] = []
    for row in zh_rows:
        eid = row[0]
        en_row = en_by_id.get(eid)
        name, chapter, cat_zh, source_zh, license_zh, summary_zh = row[1:7]
        if en_row:
            _, _, cat_en, source_en, license_en, summary_en = en_row[1:7]
        else:
            cat_en = _strip_cjk(cat_zh)
            source_en = _strip_cjk(source_zh)
            license_en = _strip_cjk(license_zh)
            summary_en = _strip_cjk(summary_zh)
        records.append(
            {
                "id": eid,
                "name": name,
                "chapter": chapter,
                "category_zh": cat_zh,
                "category_en": _norm_ws(_CJK_STRIP_RE.sub(" ", cat_en)),
                "source_zh": source_zh,
                "source_en": _norm_ws(_CJK_STRIP_RE.sub(" ", source_en)),
                "license_zh": license_zh,
                "license_en": _norm_ws(_CJK_STRIP_RE.sub(" ", license_en)),
                "summary_zh": summary_zh,
                "summary_en": _norm_ws(_CJK_STRIP_RE.sub(" ", summary_en)),
            }
        )
    return records


_CHAPTER_TOPIC_MATCHERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("overview", ("overview",)),
    ("quickstart", ("quickstart", "first-listening-lab", "roadmap-and-tracks")),
    ("math", ("math-foundations", "dsp-foundations", "audio-io-physics")),
    ("problem", ("problem-definition",)),
    ("frontend", ("acoustic-frontends", "frontends-ssl", "front-end-enhancement")),
    ("encoder", ("continuous-audio-encoders", "neural-bridge-continuous-encoders")),
    ("ssl", ("self-supervised-speech", "ssl-jepa-sylber")),
    ("codec", ("discrete-quantization-neural-codecs", "neural-audio-codecs", "speech-output-codecs", "codec")),
    ("asr", ("streaming-asr", "asr-ctc", "asr-translation", "flagship-asr", "speech-recognition")),
    ("speaker", ("speaker-verification-diarization", "speaker-diarization")),
    ("tts", ("pluggable-talker", "pluggable-speech-output", "tts-speech-generation", "ar-hybrid-codec-tts", "voice-cloning")),
    ("omni", ("omni-backbone", "multistream-omni", "omni-architectures")),
    ("understanding", ("general-audio-sed", "audio-understanding", "paralinguistic", "acoustic-reasoning")),
    ("reasoning", ("acoustic-reasoning",)),
    ("interpretability", ("mechanistic-interp",)),
    ("audiogen", ("broadband-sfx", "music-sfx", "av-generation", "audiogen", "mss-v2a")),
    ("duplex", ("full-duplex", "duplex-dialogue", "webrtc-svad")),
    ("agent", ("voice-agent",)),
    ("data", ("data-pipelines", "multimodal-data", "pretraining")),
    ("sft", ("multimodal-sft", "fine-tuning", "sft")),
    ("rl", ("audio-online-rl", "reinforcement-learning", "audio-rl", "grpo")),
    ("serving", ("streaming-serving", "quant-rollback", "serving")),
    ("corpora", ("corpora-multilingual-asr", "corpora-asr")),
    ("evaluation", ("eval-first-principles", "eval-principles", "evaluation-benchmarks", "benchmarks-selection", "case-studies")),
    ("benchmarks", ("benchmarks-tracks",)),
    ("safety", ("safety-attacks-guardrails", "safety-guardrails", "safety-watermarking", "safety-privacy", "watermark")),
    ("diffusion", ("continuous-ar-discrete-diffusion", "continuous-latents", "diffusion-lm", "modern-acoustic-generation", "otcfm-flow")),
    ("spatial", ("spatial-audio", "spatial-arrays", "array")),
    ("embodied", ("embodied-av", "embodied-audiovla", "avatars", "gui-agents")),
    ("clinical", ("clinical-neuro",)),
    ("appendix_a", ("appendix-symbols",)),
    ("appendix_b", ("appendix-guide", "appendix-triage")),
    ("appendix_c", ("appendix-proofs", "appendix-advanced")),
)


def build_chapter_links(
    manifest: dict[str, Any],
    *,
    lang: str = "zh",
) -> dict[str, Any]:
    """Build dynamic chapter links map (``by_id`` & ``by_topic``) from ``book_manifest.json``."""
    is_en = str(lang or "zh").lower().startswith("en")
    by_id: dict[str, dict[str, Any]] = {}
    by_topic: dict[str, str] = {}

    for ch in manifest.get("chapters") or []:
        if not isinstance(ch, dict) or not ch.get("authored"):
            continue
        cid = str(ch.get("id") or "").strip()
        ch_html = str(ch.get("html") or "").strip()
        if not cid or not ch_html:
            continue
        title_zh = _strip_md(str(ch.get("title_zh") or ch.get("title") or cid))
        title_en = _strip_cjk(_strip_md(str(ch.get("title_en") or ch.get("title") or cid))) or cid
        rec: dict[str, Any] = {
            "id": cid,
            "html": ch_html,
            "topic_no": ch.get("topic_no"),
            "title": title_en if is_en else title_zh,
        }
        if not is_en:
            rec["title_zh"] = title_zh
        rec["title_en"] = title_en
        by_id[cid] = rec

        haystack = f"{cid} {ch_html} {title_en}".lower()
        for topic_key, needles in _CHAPTER_TOPIC_MATCHERS:
            if topic_key not in by_topic and any(n in haystack for n in needles):
                by_topic[topic_key] = ch_html

    if "clinical" not in by_topic and _is_v3_or_newer(manifest):
        by_topic["clinical"] = "docs/extensions/clinical-neuro-scientific-acoustics.html"

    return {"by_id": by_id, "by_topic": by_topic}


_DS_TRACK_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "track_1",
        "num": 1,
        "label_zh": "Track 1 · ASR、多语、会议与声学前端",
        "label_en": "Track 1 · ASR, Multilingual, Meeting & Front-End",
        "task_zh": "ASR / 多语转写 / 会议 / 声纹 / AVSR / 前端分离",
        "task_en": "ASR / Multilingual / Meeting / Speaker / AVSR / Front-End",
    },
    {
        "id": "track_2",
        "num": 2,
        "label_zh": "Track 2 · 通用音频、声学事件与副语言",
        "label_en": "Track 2 · General Audio, Events & Paralinguistics",
        "task_zh": "通用音频 / 声学事件 / 音乐 / 视听理解 / 副语言",
        "task_en": "General Audio / Sound Events / Music / AV / Paralinguistics",
    },
    {
        "id": "track_3",
        "num": 3,
        "label_zh": "Track 3 · 听觉推理、长音频与多模态理解",
        "label_en": "Track 3 · Audio Reasoning, Long-Audio & Multimodal",
        "task_zh": "声学推理 / Audio-CoT / 长音频 / 跨模态理解",
        "task_en": "Audio Reasoning / Audio-CoT / Long-Audio / Multimodal",
    },
    {
        "id": "track_4",
        "num": 4,
        "label_zh": "Track 4 · 口语对话、副语言语料与语音智能体",
        "label_en": "Track 4 · Spoken Dialogue, Paralinguistics & Voice Agents",
        "task_zh": "口语对话 / 情绪韵律 / 语音智能体 / 工具调用",
        "task_en": "Spoken Dialogue / Emotion & Prosody / Voice Agents / Tool Use",
    },
    {
        "id": "track_5",
        "num": 5,
        "label_zh": "Track 5 · 全双工实时交互与打断",
        "label_en": "Track 5 · Full-Duplex Interaction & Turn-Taking",
        "task_zh": "全双工 / 实时打断 / 回馈词 / 话轮切换",
        "task_en": "Full-Duplex / Barge-In / Backchannel / Turn-Taking",
    },
    {
        "id": "track_6",
        "num": 6,
        "label_zh": "Track 6 · 安全、幻觉、防伪与临床无障碍",
        "label_en": "Track 6 · Safety, Hallucination, Anti-Spoof & Clinical",
        "task_zh": "音频安全 / 幻觉检测 / 深伪防伪 / 水印 / 临床无障碍",
        "task_en": "Audio Safety / Hallucination / Anti-Spoofing / Watermark / Clinical",
    },
    {
        "id": "track_7",
        "num": 7,
        "label_zh": "Track 7 · 语音合成、神经编解码与语音增强",
        "label_en": "Track 7 · TTS, Neural Codecs & Speech Enhancement",
        "task_zh": "TTS 合成 / 零样本克隆 / 神经 Codec / 语音增强 / MOS",
        "task_en": "TTS / Zero-Shot Cloning / Neural Codecs / Speech Enhancement / MOS",
    },
)

_DS_TRACK_BY_ID: dict[str, dict[str, Any]] = {d["id"]: d for d in _DS_TRACK_DEFS}

_DS_RAW_TRACK_TO_CANONICAL: dict[str, str] = {
    "T1_asr_multilingual": "track_1",
    "T2_frontend_meeting_sv_avsr": "track_1",
    "track_1_asr_meeting_sv": "track_1",
    "track_1": "track_1",
    "T3_audio_events_music_av": "track_2",
    "track_2_general_audio_paraling": "track_2",
    "track_2": "track_2",
    "track_3_reasoning_long_av": "track_3",
    "track_3": "track_3",
    "T4_paralinguistics_duplex_dialog": "track_4",
    "track_4_spoken_dialog_agent": "track_4",
    "track_4": "track_4",
    "track_5_full_duplex": "track_5",
    "track_5": "track_5",
    "T6_safety_spoof_clinical": "track_6",
    "track_6_safety_halluc_spoof": "track_6",
    "track_6": "track_6",
    "T5_tts_codec_mos": "track_7",
    "track_7_tts_codec_enhancement": "track_7",
    "track_7": "track_7",
}

_DS_LICENSE_TOKEN_RE = re.compile(
    r"\b("
    r"CC0(?:\s*1\.0)?"
    r"|CC[\s\-]BY[\s\-]NC[\s\-]SA(?:\s*\d\.\d)?"
    r"|CC[\s\-]BY[\s\-]NC(?:\s*\d\.\d)?"
    r"|CC[\s\-]BY[\s\-]SA(?:\s*\d\.\d)?"
    r"|CC[\s\-]BY(?:\s*\d\.\d)?"
    r"|Apache[\s\-]2\.0"
    r"|MIT"
    r"|BSD[\s\-]?\d?"
    r"|GPL(?:v\d)?"
    r"|LGPL"
    r"|LDC"
    r"|ODbL"
    r"|Rail-M"
    r"|Gated(?:\s+research)?"
    r")\b",
    re.IGNORECASE,
)

_DS_LANG_COUNT_RE = re.compile(r"\b(\d{1,3})\+?\s*(?:languages?|langs?)\b", re.IGNORECASE)
_DS_ZH_LANG_COUNT_RE = re.compile(r"(\d{1,3})\+?\s*(?:种语言|语种|语)")


def _canonical_dataset_track(raw_track: str) -> str:
    t = str(raw_track or "").strip()
    if t in _DS_RAW_TRACK_TO_CANONICAL:
        return _DS_RAW_TRACK_TO_CANONICAL[t]
    m = re.match(r"^(?:track|t)[_\-]?([1-7])\b", t, re.IGNORECASE)
    if m:
        return f"track_{m.group(1)}"
    return "track_1"


def _extract_ds_license_label(
    explicit_license: str,
    finding_en: str,
    finding_zh: str,
    light: str,
    *,
    is_en: bool,
) -> str:
    if explicit_license:
        return _strip_cjk(explicit_license) if is_en else explicit_license
    m = _DS_LICENSE_TOKEN_RE.search(finding_en or "") or _DS_LICENSE_TOKEN_RE.search(finding_zh or "")
    if m:
        tok = _norm_ws(m.group(1))
        return _strip_cjk(tok) if is_en else tok
    if light == "green":
        return "Commercial (Green)" if is_en else "商用友好（绿灯）"
    if light == "red":
        return "Non-Commercial / Gated (Red)" if is_en else "仅限非商/门控（红灯）"
    return "Check Clause (Yellow)" if is_en else "核查条款（黄灯）"


def _extract_ds_languages_hint(
    explicit_langs: str,
    finding_en: str,
    finding_zh: str,
    *,
    is_en: bool,
) -> str:
    if explicit_langs:
        return _strip_cjk(explicit_langs) if is_en else explicit_langs
    m_en = _DS_LANG_COUNT_RE.search(finding_en or "")
    if m_en:
        n = m_en.group(1)
        return f"{n} languages" if is_en else f"{n} 语种"
    m_zh = _DS_ZH_LANG_COUNT_RE.search(finding_zh or "")
    if m_zh:
        n = m_zh.group(1)
        return f"{n} languages" if is_en else f"{n} 语种"
    blob = f"{finding_en} {finding_zh}".lower()
    tags: list[str] = []
    if any(k in blob for k in ("multilingual", "cross-lingual", "多语", "多语言")):
        tags.append("Multilingual" if is_en else "多语种")
    if any(k in blob for k in ("mandarin", "chinese", "中文", "普通话", "汉语", "粤语", "cantonese", "方言")):
        tags.append("ZH" if is_en else "中文/方言")
    if any(k in blob for k in ("english", "英语", "英文")):
        tags.append("EN" if is_en else "英文")
    if any(k in blob for k in ("code-switch", "混说", "语码转换")):
        tags.append("Code-Switch" if is_en else "中英混说")
    return " / ".join(tags)


def _load_eval_recipes_by_catalog_id(*, root: Path = ROOT) -> dict[str, list[dict[str, str]]]:
    """Index assets/eval_recipes/benchmarks_cli.json recipes by catalog ID (e.g., B50 -> [Q-01, ...])."""
    cli_path = root / "assets" / "eval_recipes" / "benchmarks_cli.json"
    if not cli_path.is_file():
        return {}
    try:
        raw = json.loads(cli_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    by_id: dict[str, list[dict[str, str]]] = {}
    for rec in raw.get("benchmarks") or []:
        if not isinstance(rec, dict):
            continue
        qid = _strip_md(str(rec.get("id") or ""))
        if not qid:
            continue
        meta = {
            "id": qid,
            "task": _strip_md(str(rec.get("task") or "")),
            "metric": _strip_md(str(rec.get("primary_metric") or "")),
        }
        for cid in rec.get("catalog_ids") or []:
            key = _strip_md(str(cid or "")).upper()
            if not key:
                continue
            bucket = by_id.setdefault(key, [])
            if not any(x["id"] == qid for x in bucket):
                bucket.append(meta)
    return by_id


def _clean_ds_plain(text: str) -> str:
    """Strip markdown and convert inline LaTeX (e.g. ``$\\tau$-Voice``) to clean Unicode text."""
    return _tex_to_readable_plain(_strip_md(text))


def parse_datasets_benchmarks_ssot(
    *,
    root: Path = ROOT,
    lang: str = "zh",
) -> dict[str, Any]:
    """Load and clean ``schema/datasets_benchmarks_ssot.json`` for the ecosystem search workbench.

    Emits strictly the 269 active catalog entries (144 corpora + 125 active benchmarks) in
    ``items`` while preserving tombstoned slots (e.g., B46) separately in ``tombstones``,
    ``tombstone_records``, and ``counts.tombstone_count``.
    """
    is_en = str(lang or "zh").lower().startswith("en")
    ssot_path = root / "schema" / "datasets_benchmarks_ssot.json"
    if not ssot_path.is_file():
        return {
            "schema_version": "3.0",
            "cutoff_date": DEFAULT_CUTOFF_DATE,
            "target_active_v3": 269,
            "tombstones": [],
            "tombstone_records": {},
            "tracks": [],
            "counts": {
                "corpora_total": 0,
                "corpora_active": 0,
                "benchmarks_total": 0,
                "benchmarks_active": 0,
                "tombstone_count": 0,
                "active_total": 0,
                "total_slots": 0,
                "book_featured": 0,
                "site_only": 0,
            },
            "items": [],
        }

    raw = json.loads(ssot_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid datasets_benchmarks_ssot.json root: {type(raw).__name__}")

    recipes_by_cid = _load_eval_recipes_by_catalog_id(root=root)

    items: list[dict[str, Any]] = []
    tombstone_records: dict[str, dict[str, Any]] = {}
    corpora_total = 0
    corpora_active = 0
    benchmarks_total = 0
    benchmarks_active = 0
    book_featured_count = 0
    track_counts: dict[str, dict[str, int]] = {
        d["id"]: {"total": 0, "corpora": 0, "benchmarks": 0} for d in _DS_TRACK_DEFS
    }

    for group_key, default_kind in (("corpora", "corpus"), ("benchmarks", "benchmark")):
        for entry in raw.get(group_key) or []:
            if not isinstance(entry, dict):
                continue
            eid = _strip_md(str(entry.get("id") or ""))
            if not eid:
                continue
            kind = _strip_md(str(entry.get("kind") or default_kind)).lower()
            status_clean = _strip_md(str(entry.get("status") or "active"))
            is_active = bool(entry.get("active", True)) and status_clean.lower() != "retracted_tombstone"
            is_featured = bool(entry.get("book_featured", False))
            if kind == "corpus":
                corpora_total += 1
                if is_active:
                    corpora_active += 1
            else:
                benchmarks_total += 1
                if is_active:
                    benchmarks_active += 1

            src_url = str(entry.get("source_url") or "").strip()
            if not _is_safe_url(src_url):
                src_url = ""
            name_clean = _clean_ds_plain(str(entry.get("name") or eid))
            finding_zh = _clean_ds_plain(str(entry.get("finding_zh") or ""))
            finding_en = _strip_cjk(_clean_ds_plain(str(entry.get("finding_en") or entry.get("locator") or "")))
            tombstone_reason = (
                _clean_ds_plain(str(entry.get("tombstone_reason") or ""))
                if entry.get("tombstone_reason")
                else ""
            )

            # Exclude tombstoned/inactive slots (e.g. B46) from active items; keep rich metadata in tombstone_records
            if not is_active:
                t_rec: dict[str, Any] = {
                    "id": _strip_cjk(eid) if is_en else eid,
                    "kind": _strip_cjk(kind) if is_en else kind,
                    "name": _strip_cjk(name_clean) if is_en else name_clean,
                    "status": _strip_cjk(status_clean) if is_en else status_clean,
                    "source_url": src_url,
                }
                if is_en:
                    t_rec["reason_en"] = _strip_cjk(tombstone_reason or finding_en)
                    t_rec["note_en"] = _strip_cjk(finding_en or tombstone_reason)
                else:
                    t_rec["reason_zh"] = finding_zh or tombstone_reason
                    t_rec["reason_en"] = _strip_cjk(tombstone_reason or finding_en)
                    t_rec["note_zh"] = finding_zh or tombstone_reason
                    t_rec["note_en"] = _strip_cjk(finding_en or tombstone_reason)
                tombstone_records[eid.upper()] = t_rec
                continue

            if is_featured:
                book_featured_count += 1

            arxiv_id = _strip_md(str(entry.get("arxiv_id") or "")) if entry.get("arxiv_id") else ""
            raw_track = _clean_ds_plain(str(entry.get("track") or ""))
            track_id = _canonical_dataset_track(raw_track)
            track_def = _DS_TRACK_BY_ID[track_id]
            track_counts[track_id]["total"] += 1
            if kind == "corpus":
                track_counts[track_id]["corpora"] += 1
            else:
                track_counts[track_id]["benchmarks"] += 1

            lic_light_raw = _strip_md(
                str(entry.get("license_traffic_light") or entry.get("license_light") or "")
            ).lower()
            if lic_light_raw not in ("green", "yellow", "red"):
                lic_light_raw = "yellow"
            explicit_lic = _clean_ds_plain(str(entry.get("license") or ""))
            lic_label = _extract_ds_license_label(
                explicit_lic, finding_en, finding_zh, lic_light_raw, is_en=is_en
            )
            langs_hint = _extract_ds_languages_hint(
                _clean_ds_plain(str(entry.get("languages") or "")), finding_en, finding_zh, is_en=is_en
            )

            linked_recipes = recipes_by_cid.get(eid.upper(), [])
            recipe_ids = [r["id"] for r in linked_recipes]
            recipe_metrics = [_clean_ds_plain(r["metric"]) for r in linked_recipes if r.get("metric")]

            book_ch = _clean_ds_plain(str(entry.get("book_chapter") or "")) if entry.get("book_chapter") else ""
            ch_ref = f"{book_ch} · HB-06" if book_ch else "HB-06"
            ch_href = str(entry.get("chapter_href") or "").strip()
            if not ch_href or not _is_safe_url(ch_href):
                ch_href = "research/06_benchmarks_errata_and_licenses.html"

            tier_clean = _strip_md(str(entry.get("tier") or ("book_featured" if is_featured else "site_only")))
            task_label = track_def["task_en"] if is_en else track_def["task_zh"]
            track_label = track_def["label_en"] if is_en else track_def["label_zh"]

            rec: dict[str, Any] = {
                "id": _strip_cjk(eid) if is_en else eid,
                "kind": _strip_cjk(kind) if is_en else kind,
                "name": _strip_cjk(name_clean) if is_en else name_clean,
                "status": _strip_cjk(status_clean) if is_en else status_clean,
                "active": True,
                "book_featured": is_featured,
                "tier": _strip_cjk(tier_clean) if is_en else tier_clean,
                "source_url": src_url,
                "arxiv_id": _strip_cjk(arxiv_id) if is_en else arxiv_id,
                "catalog_origin": _strip_cjk(_strip_md(str(entry.get("catalog_origin") or "")))
                if is_en
                else _strip_md(str(entry.get("catalog_origin") or "")),
                "track": _strip_cjk(raw_track) if is_en else raw_track,
                "track_id": track_id,
                "track_num": int(track_def["num"]),
                "track_label": track_label,
                "task": task_label,
                "license": lic_label,
                "license_light": lic_light_raw,
                "license_traffic_light": lic_light_raw,
                "languages": langs_hint,
                "chapter_ref": _strip_cjk(ch_ref) if is_en else ch_ref,
                "chapter_href": ch_href,
            }
            if book_ch:
                rec["book_chapter"] = _strip_cjk(book_ch) if is_en else book_ch
            if recipe_ids:
                rec["eval_recipes"] = recipe_ids
            if recipe_metrics:
                rec["metrics"] = _strip_cjk(" / ".join(recipe_metrics[:2])) if is_en else " / ".join(recipe_metrics[:2])

            if is_en:
                rec["finding_en"] = finding_en or _strip_cjk(finding_zh)
            else:
                rec["finding_zh"] = finding_zh
                if finding_en:
                    rec["finding_en"] = finding_en
            items.append(rec)

    tombstones = [
        _strip_cjk(_strip_md(str(t))) if is_en else _strip_md(str(t))
        for t in (raw.get("tombstones") or [])
        if str(t).strip()
    ]
    tracks_summary: list[dict[str, Any]] = []
    for tdef in _DS_TRACK_DEFS:
        tid = tdef["id"]
        tc = track_counts[tid]
        tracks_summary.append(
            {
                "id": tid,
                "num": int(tdef["num"]),
                "label": tdef["label_en"] if is_en else tdef["label_zh"],
                "task": tdef["task_en"] if is_en else tdef["task_zh"],
                "total": tc["total"],
                "corpora": tc["corpora"],
                "benchmarks": tc["benchmarks"],
            }
        )

    active_total = corpora_active + benchmarks_active
    raw_counts = raw.get("counts") if isinstance(raw.get("counts"), dict) else {}
    total_slots = corpora_total + benchmarks_total
    result = {
        "schema_version": _strip_md(str(raw.get("schema_version") or "3.0")),
        "cutoff_date": _strip_md(str(raw.get("cutoff_date") or DEFAULT_CUTOFF_DATE)),
        "target_active_v3": int(raw.get("target_active_v3") or 269),
        "tombstones": tombstones,
        "tombstone_records": tombstone_records,
        "tracks": tracks_summary,
        "counts": {
            "corpora_total": corpora_total,
            "corpora_active": corpora_active,
            "benchmarks_total": benchmarks_total,
            "benchmarks_active": benchmarks_active,
            "tombstone_count": int(raw_counts.get("tombstone_count", len(tombstones))),
            "active_total": active_total,
            "total_slots": total_slots,
            "book_featured": book_featured_count,
            "site_only": max(0, active_total - book_featured_count),
        },
        "items": items,
    }
    if is_en:
        _assert_zero_cjk_text(
            json.dumps(result, ensure_ascii=False, sort_keys=True),
            "ecosystem_data.js datasets_benchmarks (EN payload)",
        )
    return result


def parse_ecosystem_bundle_data(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Build ecosystem_data.js from SOURCES.lock.json + reports/snapshots/2026-12.json + HB-06 + datasets_benchmarks_ssot."""
    cutoff_date = resolve_cutoff_date(manifest, root=root)

    sources_path = root / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    sources_raw = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.is_file() else {}
    snap_path = root / "reports" / "snapshots" / "2026-12.json"
    snap_raw = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.is_file() else {}

    # 1. Open-source repositories
    repos: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    for r in sources_raw.get("repositories", []):
        if not isinstance(r, dict):
            continue
        url = str(r.get("url") or "").strip()
        if not _is_safe_url(url):
            url = ""
        cat_raw = str(r.get("category") or "Other").strip()
        cat_m = re.match(r"^(Cat\s*\d+)\s*:\s*([^(]+)", cat_raw)
        cat_code = cat_m.group(1).replace(" ", "") if cat_m else "Other"
        cat_label = _strip_md(cat_m.group(2) if cat_m else cat_raw)
        tier = str(r.get("license_tier") or "unknown").strip()
        cat_counts[cat_label] = cat_counts.get(cat_label, 0) + 1
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        sha = str(r.get("commit_sha") or "").strip()
        repos.append(
            {
                "id": _strip_md(str(r.get("id") or "")),
                "cat_code": cat_code,
                "cat_label": cat_label,
                "name": _strip_md(str(r.get("name") or "")),
                "org": _strip_md(str(r.get("org") or "")),
                "url": url,
                "lang": _strip_md(str(r.get("language") or "")),
                "code_license": _strip_md(str(r.get("code_license") or "")),
                "weight_license": _strip_md(str(r.get("weight_license") or "")),
                "license_tier": tier,
                "notes": _strip_md(str(r.get("data_or_dep_notes") or "")),
                "capabilities": _strip_md(str(r.get("capabilities") or "")),
                "sha_short": sha[:10] if sha else "",
                "verified_date": str(r.get("verified_date") or ""),
            }
        )

    # 2. Seven SOTA matrices
    sota_matrices = _clean_sota_matrices(snap_raw.get("sota_matrices") or {})

    # 3. Four-layer license traffic lights (25+ items)
    license_gotchas: list[dict[str, Any]] = []
    for item in snap_raw.get("four_layer_license_gotchas") or []:
        if not isinstance(item, dict):
            continue
        lid = _strip_md(str(item.get("id") or ""))
        proj = _strip_md(str(item.get("project") or ""))
        code_lic = _strip_md(str(item.get("code") or ""))
        trap = _strip_md(str(item.get("weight_or_dep_trap") or ""))
        light, layers = _classify_license_traffic_light(code_lic, trap)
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

    # 4. API lifecycle & sunset countdown
    api_lifecycle = _normalize_lifecycle_entries(
        snap_raw.get("api_lifecycle_notices") or [],
        cutoff_date,
    )

    # 5. Three-track live pricing parameters (2026-12-25)
    cp = snap_raw.get("commercial_voice_pricing_2026_12") or {}
    be = cp.get("self_hosted_breakeven_monthly_minutes") or {}
    pricing_tracks = {
        "cutoff_date": cutoff_date,
        "defaults": {
            "turns_k": 10,
            "turn_sec": 30,
            "cache_hit_pct": 95,
            "video_enabled": False,
            "standby_ratio_pct": 15,
            "monthly_minutes": 300000,
        },
        "models": [
            {
                "id": "gemini-live-1",
                "track": "track_a_token_cache",
                "name": "Google gemini-live-1 (Token + 95% 隐式缓存)",
                "billing_basis": "Token 计费 + 95% 隐式上下文缓存（$3/1M 音频入，$12/1M 音频出；1 FPS 视频 $0.015/min）",
                "audio_in_usd_per_1m": 3.0,
                "audio_out_usd_per_1m": 12.0,
                "audio_tokens_per_sec": 32.0,
                "video_usd_per_min": 0.015,
                "default_cache_pct": 95,
                "system_prompt_tokens": 1000,
                "note": "开启 95% 隐式缓存后消除长对话 O(K²) 阶梯失控；关闭缓存时随轮次 K 显著爬坡。",
            },
            {
                "id": "gemini-live-duplex-1",
                "track": "track_b_per_second",
                "name": "Google gemini-live-duplex-1 (真全双工按秒)",
                "billing_basis": "按秒线性双表：音频 $0.09/min、音视频 $0.105/min、待机 $0.02/min",
                "audio_usd_per_min": 0.09,
                "av_usd_per_min": 0.105,
                "standby_usd_per_min": 0.02,
                "backend_llm_usd_per_min": 0.0,
                "note": "不随对话轮次 K 平方膨胀，适合超长多轮音视频全双工会话。",
            },
            {
                "id": "gpt-live-1.2",
                "track": "track_b_per_second",
                "name": "OpenAI gpt-live-1.2 (音视频全双工按秒)",
                "billing_basis": "按秒线性：纯音频 $0.05/min、音视频 $0.07/min、待机 $0.02/min + 后端 LLM (~$0.008/min)",
                "audio_usd_per_min": 0.05,
                "av_usd_per_min": 0.07,
                "standby_usd_per_min": 0.02,
                "backend_llm_usd_per_min": 0.008,
                "note": "2026-12-18 新增原生实时视频与屏幕共享；后端推理 LLM Token 另行计费。",
            },
            {
                "id": "meta-muse-realtime",
                "track": "track_b_per_second",
                "name": "Meta Muse Realtime Voice ($0.02/min)",
                "billing_basis": "按秒线性：$0.02/min 纯语音全双工 + 异步后台委派",
                "audio_usd_per_min": 0.02,
                "av_usd_per_min": 0.02,
                "standby_usd_per_min": 0.008,
                "backend_llm_usd_per_min": 0.0,
                "supports_video": False,
                "note": "2026-12-17 发布，当前纯语音全双工 API 价格击穿点（不含原生视频输入）。",
            },
            {
                "id": "xai-grok-voice-3",
                "track": "track_b_per_second",
                "name": "xAI Grok Voice 3.0 ($0.08/min)",
                "billing_basis": "按秒线性：$0.08/min（含 ZDR / DTMF / 远程 MCP）",
                "audio_usd_per_min": 0.08,
                "av_usd_per_min": 0.08,
                "standby_usd_per_min": 0.02,
                "backend_llm_usd_per_min": 0.0,
                "supports_video": False,
                "note": "支持零数据留存（ZDR）与电话网 DTMF，文本注入另计 $0.004/条。",
            },
        ],
        "self_hosted": {
            "mlops_fte_usd_per_month": float(be.get("assumed_mlops_fte_usd_per_month", 15000)),
            "dual_gpu_ha_fixed_usd_per_month": 3600.0,
            "dual_h100_ha_floor_usd_per_month": float(
                be.get("assumed_dual_h100_ha_floor_usd_per_month", 5110)
            ),
            "marginal_compute_transport_usd_per_min": float(
                be.get("assumed_self_host_compute_transport_usd_per_min", 0.006)
            ),
            "primary_basis": _strip_md(str(be.get("primary_basis") or "")),
            "note": "双卡高可用（2×H100 / HA 兜底）月固定成本 = MLOps 人力 ($15,000) + 双卡冗余底座 ($3,600；全额 2×H100 按需口径 $5,110) = $18,600/月，叠加 $0.006/min 弹性算力与 WebRTC 传输；若不含双卡冗余（H_HA=0 理论下限）则固定成本为 $15,000/月。",
        },
        "reference_tables": {
            "reference_workload": _strip_md_deep(cp.get("reference_workload") or {}),
            "streaming_stt": _strip_md_deep(cp.get("streaming_stt_usd_per_min") or []),
            "streaming_stt_usd_per_min": _strip_md_deep(cp.get("streaming_stt_usd_per_min") or []),
            "streaming_tts": _strip_md_deep(cp.get("streaming_tts_rates") or []),
            "streaming_tts_rates": _strip_md_deep(cp.get("streaming_tts_rates") or []),
            "native_s2s_apis": _strip_md_deep(cp.get("native_s2s_apis") or []),
            "architecture_comparison": _strip_md_deep(cp.get("architecture_cost_comparison_usd_per_min") or []),
            "architecture_cost_comparison_usd_per_min": _strip_md_deep(
                cp.get("architecture_cost_comparison_usd_per_min") or []
            ),
            "orchestration_platforms": _strip_md_deep(cp.get("orchestration_platforms") or []),
            "self_hosted_breakeven_monthly_minutes": _strip_md_deep(be),
        },
    }

    commercial_pricing = {
        "reference_workload": _strip_md_deep(cp.get("reference_workload") or {}),
        "streaming_stt_usd_per_min": _strip_md_deep(cp.get("streaming_stt_usd_per_min") or []),
        "streaming_tts_rates": _strip_md_deep(cp.get("streaming_tts_rates") or []),
        "native_s2s_apis": _strip_md_deep(cp.get("native_s2s_apis") or []),
        "architecture_cost_comparison_usd_per_min": _strip_md_deep(
            cp.get("architecture_cost_comparison_usd_per_min") or []
        ),
        "orchestration_platforms": _strip_md_deep(cp.get("orchestration_platforms") or []),
        "self_hosted_breakeven_monthly_minutes": _strip_md_deep(be),
    }

    changelog_errata = parse_errata_changelog(root=root)
    regulations = parse_hb06_regulations(root=root)
    extended_catalog = parse_hb06_extended_catalog(root=root)
    datasets_benchmarks = parse_datasets_benchmarks_ssot(root=root, lang="zh")
    chapter_links = build_chapter_links(manifest, lang="zh")

    # Dynamically rebind metric ruler chapter links via manifest chapter_links
    topic_html = chapter_links["by_topic"]
    _ruler_topic_anchor: dict[str, tuple[str, str]] = {
        "wer": ("evaluation", ""),
        "v2v": ("duplex", ""),
        "utmos": ("evaluation", ""),
        "sim": ("evaluation", ""),
        "rtf": ("serving", ""),
        "erle": ("agent", ""),
        "sync": ("embodied", ""),
    }
    metric_rulers_bound: list[dict[str, Any]] = []
    for ruler in _METRIC_RULERS:
        rc = dict(ruler)
        rid = str(rc.get("id") or "")
        if rid in _ruler_topic_anchor:
            tkey, default_frag = _ruler_topic_anchor[rid]
            target_html = topic_html.get(tkey)
            if target_html:
                rc["chapter_url"] = f"{target_html}{default_frag}"
        metric_rulers_bound.append(rc)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "cutoff_date": cutoff_date,
        "snapshot_date": str(snap_raw.get("snapshot_date") or cutoff_date),
        "counts": {
            "repos": len(repos),
            "sota_matrices": len(sota_matrices),
            "sota_rows": sum(m["total_rows"] for m in sota_matrices),
            "license_gotchas": len(license_gotchas),
            "regulations": len(regulations),
            "extended_catalog": len(extended_catalog),
            "datasets_benchmarks": len(datasets_benchmarks["items"]),
            "datasets_benchmarks_active": int(datasets_benchmarks["counts"]["active_total"]),
            "api_lifecycle": len(api_lifecycle),
            "notice_count": len(api_lifecycle),
            "metric_rulers": len(metric_rulers_bound),
            "pricing_tables": 6,
            "streaming_stt": len(commercial_pricing["streaming_stt_usd_per_min"]),
            "streaming_tts": len(commercial_pricing["streaming_tts_rates"]),
            "native_s2s_apis": len(commercial_pricing["native_s2s_apis"]),
            "architecture_comparison": len(commercial_pricing["architecture_cost_comparison_usd_per_min"]),
            "orchestration_platforms": len(commercial_pricing["orchestration_platforms"]),
            "changelog_editions": len(changelog_errata),
            "changelog_items": sum(e["item_count"] for e in changelog_errata),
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
        "commercial_pricing": commercial_pricing,
        "changelog_errata": changelog_errata,
        "metric_rulers": metric_rulers_bound,
    }
    payload["bundle_sha256"] = _canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


# ---------------------------------------------------------------------------
# 3. Labs & Micro-Simulators Metadata Extractor (fixes 0 B lab search text!)
# ---------------------------------------------------------------------------


class _LabHtmlTextExtractor(HTMLParser):
    """Extract clean human-readable headings, summary, and text from a standalone lab HTML."""

    _SKIP = frozenset({"script", "style", "noscript", "svg", "canvas", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._cur_tag = ""
        self.title_parts: list[str] = []
        self.headings: list[str] = []
        self.paragraphs: list[str] = []
        self.all_text: list[str] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        if t in ("h1", "h2", "h3", "p", "li", "button", "label"):
            self._cur_tag = t
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        if t == self._cur_tag and self._buf:
            txt = _norm_ws("".join(self._buf))
            if txt:
                if t in ("h1", "h2", "h3"):
                    self.headings.append(txt)
                elif t in ("p", "li"):
                    self.paragraphs.append(txt)
                self.all_text.append(txt)
            self._buf = []
            self._cur_tag = ""

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._cur_tag:
            self._buf.append(data)


_LAB_ENRICHED_FALLBACK: dict[str, dict[str, str]] = {
    "lab01": {
        "chapters": "00a / Ch 02 / Ch 03 / Ch 20",
        "summary_zh": "实时调节残差向量量化（RVQ）码本层数 Q=1–8 与 Mel 频带，对比码率压缩与声调/共振峰清晰度；支持一键触发极低码率下普通话四声坍缩为平调的反例试听。",
        "summary_en": "Interactive Mel spectrogram and RVQ codebook depth (Q=1-8) lab comparing bitrate distortion and Mandarin four-tone F0 collapse with shared-gain WebAudio playback.",
        "keywords": "Mel 梅尔谱 RVQ FSQ 码本 比特率 量化 声调 f0 频谱图 codec bitrate tone collapse",
    },
    "lab02": {
        "chapters": "Ch 06",
        "summary_zh": "逐格演示展平（Flatten）、并行（Parallel）、斜梯延迟模式（Delay Pattern）、两代 3D TMRoPE（40/80 ms）以及 Qwen3.8-Omni-Flash 51.2B O(1) Engram 查表与 6B 激活计算显存分解（含主机 RAM 卸载与 BF16/FP8/INT4 精度），一键触发 10 分钟展平撑爆显存反例。",
        "summary_en": "Interactive grid comparing Flatten, Parallel, Delay Pattern, two generations of 3D TMRoPE (40/80 ms), and Qwen3.8-Omni-Flash 51.2B O(1) Engram compute-vs-lookup memory decomposition (with host-RAM offload and BF16/FP8/INT4 precision), plus a 10-minute VRAM overflow failure toggle.",
        "keywords": "Delay Pattern TMRoPE 延迟模式 多流 全模态 位置编码 显存 flatten parallel multistream Qwen3.8-Omni-Flash Engram 51.2B O(1) 查表 RAM offload",
    },
    "lab03": {
        "chapters": "Ch 05 / Ch 08 / Ch 14",
        "summary_zh": "实时求解五种声学生成常微分方程与少步蒸馏核（OT-CFM 直线流、弯曲扩散 VP-SDE、2 步 MeanFlow、LongCat-AudioDiT2 2 步蒸馏与 MeanFlowSE 1-NFE 单步），拖动步数 NFE 与 CFG 权重对比轨迹误差与 16 kHz 元音合成，一键触发高 CFG 金属过冲与 2 步弯曲塌缩。",
        "summary_en": "Solve five acoustic generative ODEs and few-step distillation kernels (OT-CFM straight flow, curved VP-SDE diffusion, 2-step MeanFlow, LongCat-AudioDiT2 2-step distilled, and MeanFlowSE 1-NFE single-step), tuning NFE and CFG with live 16 kHz formant synthesis and failure toggles.",
        "keywords": "OT-CFM 流匹配 CFG 无分类器引导 扩散 ODE 少步蒸馏 TTS 语音合成 flow matching distillation MeanFlow LongCat-AudioDiT2 2-NFE MeanFlowSE 1-NFE",
    },
    "lab04": {
        "chapters": "00a / Ch 09 / Ch 10",
        "summary_zh": "对比 1150 ms 级联管线、FireRedVAD（0.6M DFSMN · 160 ms）与 Parakeet-Realtime-EOU（120 ms）端点预设及 320 ms 原生全双工 V2V 延迟瀑布，模拟回馈词 DUAL 保流与 150 ms 精准回滚，并用 2026-12-25 公开费率核算三轨实时计费与双 H100 HA 盈亏平衡。",
        "summary_en": "Compare 1150 ms cascaded pipelines, FireRedVAD (0.6M DFSMN, 160 ms) and Parakeet-Realtime-EOU (120 ms) endpointing presets, and 320 ms native full-duplex V2V latency waterfalls with DUAL backchannel hold, 150 ms rollback, and 2026-12-25 three-track realtime billing plus dual-H100 HA breakeven.",
        "keywords": "全双工 打断 barge-in 回馈词 backchannel V2V 延迟 级联 回滚 AEC duplex latency rollback FireRedVAD Parakeet-Realtime-EOU EOU 三轨计费 3-track billing H100 HA",
    },
    "lab05": {
        "chapters": "Ch 13 / App C",
        "summary_zh": "调节采样组大小 G、KL 护栏与奖励权重，演示 GRPO / GSPO / DiffRO / DuplexPO 及音频原生 FlowTTS-GRPO、DiffusionNFT、AudioRubrics-7B 对齐预设的动力学权衡，一键触发组内方差归零与单盯 WER 的机械平调 Reward Hacking。",
        "summary_en": "Explore GRPO, GSPO, DiffRO, DuplexPO, and audio-native FlowTTS-GRPO, DiffusionNFT, and AudioRubrics-7B alignment dynamics with zero-variance collapse and monotone WER reward-hacking failure toggles.",
        "keywords": "GRPO GSPO DiffRO DuplexPO FlowTTS-GRPO DiffusionNFT AudioRubrics 强化学习 RL 奖励 词错率 WER reward hacking 韵律 alignment",
    },
    "lab06": {
        "chapters": "Ch 14 / Ch 18",
        "summary_zh": "核算 FP16/FP8/INT8/INT4 与 1.6-bit 三值量化（KittenTTS 2）下大模型并发与显存占用，开启声码器 FP16 保护开关与 TensorRT-Edge-LLM / SGLang-Omni v0.3.0 / MediaTek NeuroPilot 预设，并拖拽 2D 声源罗盘体验 FOA AmbiX 空间定位。",
        "summary_en": "Budget heterogeneous quantization VRAM across FP16/FP8/INT8/INT4 and 1.6-bit ternary (KittenTTS 2) with vocoder FP16 protection and TensorRT-Edge-LLM / SGLang-Omni v0.3.0 / MediaTek NeuroPilot presets, plus a 2D FOA spatial compass.",
        "keywords": "异构量化 量化 INT4 INT8 FP8 1.6-bit 三值量化 KittenTTS TensorRT-Edge-LLM SGLang-Omni NeuroPilot 显存 VRAM 并发 声码器 FOA AmbiX 空间音频 quantization spatial",
    },
    "sim09": {
        "badge": "Sim-09",
        "chapters": "Ch 11 / Ch 12",
        "title_zh": "Sim-09 · 温度缩放多域混合、文本回放遗忘 ODE 与 DPO/SimPO 长度偏置台",
        "title_en": "Sim-09 · Temperature Domain Mixing, Text-Replay ODE & DPO vs SimPO Length Bias",
        "summary_zh": "基于第 11–12 章真实数学核的离线微模拟器，支持交互调节温度混合 T_mix 与有效域数、观察闭式文本回放防遗忘 ODE 与双模态调和均值膝点，并实时演示长语音 DPO 长度偏置翻号与 SimPO 长度归一化扶正。",
        "summary_en": "Offline true-kernel Ch 11–12 micro-simulator for temperature-scaled multi-domain mixing, closed-form text-replay anti-forgetting ODE and harmonic-mean Pareto knees, and live long-audio DPO length-bias sign-flip vs SimPO normalization.",
        "keywords": "Sim-09 温度缩放 多域混合 T_mix 文本回放 防遗忘 ODE 调和均值 DPO SimPO 长度偏置 偏好对齐 Ch11 Ch12",
    },
    "sim13": {
        "badge": "Sim-13",
        "chapters": "Ch 16",
        "title_zh": "Sim-13 · 三代水印抗 Codec 攻击、McAdams 声纹匿名化与全球合规审计台",
        "title_en": "Sim-13 · Three-Gen Watermarks, McAdams Anonymization & Global Compliance Audit",
        "summary_zh": "基于第 16 章真实数学与法规核的离线微模拟器，精确计算三代音频水印抗重编码 BER 与精确二项 p 值、演示 Deepfake-Eval-2024 野外 AUC 暴跌 48% 压测、McAdams 共振峰极角弯曲及 2026-12-25 CA SB 1000 / BIPA SB 2979 / C2PA 2.5 合规审计。",
        "summary_en": "Offline true-kernel Ch 16 micro-simulator computing exact binomial watermark p-values across 3 generations under codec attacks, Deepfake-Eval-2024 in-the-wild 48% AUC drop stress tests, McAdams formant pole warping, and 2026-12-25 CA SB 1000 / BIPA SB 2979 / C2PA 2.5 compliance auditing.",
        "keywords": "Sim-13 音频水印 Codec 洗白 二项检验 Deepfake-Eval-2024 McAdams 声纹匿名化 CA SB 1000 BIPA SB 2979 C2PA 2.5 SynthID 合规 Ch16",
    },
    "sim14": {
        "badge": "Sim-14",
        "chapters": "Ch 17",
        "title_zh": "Sim-14 · 吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台",
        "title_en": "Sim-14 · Absorbing-Mask Parallel Unmasking, 1/τ ELBO Equalization & σ-VAE Band Lab",
        "summary_zh": "基于第 17 章真实数学核的离线微模拟器，逐步可视化吸收态掩码离散扩散（MDLM）的并行解蔽与置信度重掩码，精确验证 4 字短语在任意遮罩率 τ 下 1/τ 加权考分恒等拉平（2.7726 nats），并检核 σ-VAE 单路 1 kbps 严带 [0.1414, 0.172] 与 VibeVoice 双路 500 bps 残差带 [0.172, 0.393]。",
        "summary_en": "Offline true-kernel Ch 17 micro-simulator visualizing absorbing-mask discrete diffusion (MDLM) parallel unmasking with confidence remasking, verifying exact 1/τ ELBO equalization (2.7726 nats) on a 4-token phrase, and auditing the σ-VAE single-stream 1 kbps strict band [0.1414, 0.172] vs VibeVoice dual-stream 500 bps residual band [0.172, 0.393].",
        "keywords": "Sim-14 MDLM 吸收态掩码 离散扩散 并行解蔽 重掩码 ELBO 1/τ σ-VAE 双级带 VibeVoice 1 kbps 500 bps 暴露偏差 Ch17",
    },
    "sim16": {
        "badge": "Sim-16",
        "chapters": "Ch 19",
        "title_zh": "Sim-16 · ITU-R BT.1359 音画同步感知器与具身机器人语音急停阻尼净空台",
        "title_en": "Sim-16 · ITU-R BT.1359 Lip-Sync Perceptor & Embodied Voice E-Stop Clearance Lab",
        "summary_zh": "基于第 19 章多时钟同步数学核的离线微模拟器，滑动音画偏移 Δ_AV ∈ [-250, +150] ms 实时对照 EBU R37 [-60, +40] ms 与 ITU-R BT.1359-1 [-125, +45] ms 非对称容忍窗，配静音安全光声节拍演示，并精确计算具身机器人语音急停轨迹、25→90 Hz 重采样抖动与安全净空余量。",
        "summary_en": "Offline true-kernel Ch 19 multi-clock sync micro-simulator sweeping AV offset Δ_AV in [-250, +150] ms against EBU R37 [-60, +40] ms and ITU-R BT.1359-1 [-125, +45] ms asymmetric windows with a mute-safe flash+click demo, plus embodied robot voice E-stop kinematics, 25→90 Hz resampling jitter, and clearance margins.",
        "keywords": "Sim-16 ITU-R BT.1359 EBU R37 音画同步 Lip-Sync 非对称窗 具身机器人 Audio-VLA VoiceGuard 语音急停 E-Stop 25Hz 90Hz 重采样 ZOH 净空 Ch19",
    },
    "sim01": {
        "badge": "Sim-01",
        "chapters": "Ch 00",
        "title_zh": "Sim-01 · 采样混叠真 FFT、STFT 窗长权衡与 RoPE 复平面旋转",
        "title_en": "Sim-01 · Nyquist Aliasing FFT, STFT Window Trade-off & RoPE Rotation",
        "summary_zh": "基于真实 Cooley-Tukey Radix-2 FFT、均匀量化器、周期 Hann STFT 与 1D RoPE 正交旋转矩阵的离线微模拟器，实时交互观察奈奎斯特混叠折返、每减 1 bit 量化噪底抬升 6.02 dB、Gabor 时频测不准与 RoPE 相对距离内积不变性。",
        "summary_en": "Offline true-kernel micro-simulator using Cooley-Tukey Radix-2 FFT, uniform quantization (6.02 dB/bit SQNR), periodic Hann STFT spectrograms, and 1D RoPE complex-plane rotation to explore Nyquist aliasing, Gabor time-frequency trade-offs, and relative-position inner-product invariance.",
        "keywords": "Sim-01 采样混叠 奈奎斯特 Nyquist aliasing FFT Radix-2 SQNR 均匀量化 STFT 窗长 Hann 频谱泄漏 Gabor RoPE 复平面旋转 相对位置内积 Ch00",
    },
    "sim02": {
        "badge": "Sim-02",
        "chapters": "Ch 02",
        "title_zh": "Sim-02 · HTK/Slaney 梅尔滤波器与扩张卷积感受野",
        "title_en": "Sim-02 · HTK/Slaney Mel Filterbanks & Dilated Conv Receptive Field",
        "summary_zh": "基于第 2 章真实数学核的离线微模拟器，精确对比 HTK 单位峰与 Slaney 单位面积梅尔三角滤波器组及其白噪声高频倾斜效应，并逐层核算 wav2vec 2.0、Whisper、SenseVoice LFR、Qwen3-Omni AuT 与 Voxtral Realtime 扩张卷积栈的累计步长、精确感受野与居中填充右侧前瞻泄露。",
        "summary_en": "Offline true-kernel Chapter 2 micro-simulator comparing HTK unit-peak vs Slaney area-normalized triangular Mel filterbanks and white-noise spectral tilt, plus exact multi-layer Conv1D cumulative stride, receptive field, and centered-padding right-side lookahead leakage across wav2vec 2.0, Whisper, SenseVoice LFR, Qwen3-Omni AuT, and Voxtral Realtime.",
        "keywords": "Sim-02 Sim 02 HTK Slaney Mel 梅尔滤波器组 filterbank 白噪声高频倾斜 spectral tilt Conv1D 因果卷积 扩张卷积 dilated convolution 感受野 receptive field 前瞻 lookahead wav2vec Whisper SenseVoice Qwen3-Omni AuT Voxtral Ch02",
    },
    "sim04": {
        "badge": "Sim-04",
        "chapters": "Ch 04",
        "title_zh": "Sim-04 · CTC 路径折叠与 RNN-T / TDT 二维格点动态规划实验室",
        "title_en": "Sim-04 · CTC Path Collapse & RNN-T / TDT 2D Lattice DP Lab",
        "summary_zh": "浏览器本地精确对数域 Forward-Backward 与二维 (t, u) 格点动态规划微模拟器，直观拆解 CTC 空白符 ε 分隔双写字母与条件独立假设，对比 RNN-T 纵轴历史依赖与 TDT 跨帧跳步加速的几何本质。",
        "summary_en": "Exact log-domain Forward-Backward and 2D (t, u) lattice dynamic programming micro-simulator illustrating why CTC requires blank epsilon tokens, how RNN-T breaks conditional independence and U <= T length limits, and how TDT duration skipping accelerates decoding.",
        "keywords": "Sim-04 CTC 路径折叠 空白符 blank Forward-Backward 对数域 DP RNN-T TDT 二维格点 lattice 动态规划 跨帧跳步 ASR Ch04",
    },
    "sim12": {
        "badge": "Sim-12",
        "chapters": "Ch 15",
        "title_zh": "Sim-12 · 中英混说 WER / CER / MER 归一化陷阱真编辑距离 Diff",
        "title_en": "Sim-12 · Code-Switching WER / CER / MER Normalization Traps & Levenshtein Diff",
        "summary_zh": "真 Levenshtein 动态规划逐词对齐微模拟器，内置 6 枚独立幂等文本归一化开关（大小写、标点、中英切分与数字读法），实时对比归一化前后 WER、CER 与中英混合 MER 的误差暴跌与单边归一化刷分陷阱。",
        "summary_en": "True Levenshtein dynamic-programming alignment micro-simulator with 6 independent idempotent text-normalization switches to diagnose WER, CER, and mixed-language MER discrepancies and expose formatting inflation and one-sided normalization traps.",
        "keywords": "Sim-12 WER CER MER 中英混说 code-switching 文本归一化 normalization Levenshtein 编辑距离 Diff 替换 删除 插入 ASR 评测 Ch15",
    },
    "sim17": {
        "badge": "Sim-17",
        "chapters": "Ch 07",
        "title_zh": "Sim-17 · 音频反讽推理与 Audio-CoT / SARSteer 仿真器",
        "title_en": "Sim-17 · Audio Sarcasm Reasoning & Audio-CoT / SARSteer Simulator",
        "summary_zh": "基于第 7 章副语言推理与机理可解释性核的离线微模拟器，联动调节基频 f0 斜率、语速停顿与气息比，直观复现纯文本 Audio-Blind 反讽失明、Audio-CoT 倒置缩放拐点以及 SARSteer 激活向量干预如何扭转情绪与反讽判断。",
        "summary_en": "Offline Ch 07 paralinguistic reasoning and mechanistic interpretability micro-simulator tuning f0 contour, pause ratio, and breathiness to contrast Audio-Blind text shortcuts, Audio-CoT inverted scaling inflection points, and SARSteer activation steering on sarcasm verdicts.",
        "keywords": "Sim-17 反讽 sarcasm 副语言 prosody Audio-Blind Audio-CoT 倒置缩放 inverted scaling SARSteer 激活干预 机理可解释性 情感 SER MMAU MMAR Ch07",
    },
    "sim18": {
        "badge": "Sim-18",
        "chapters": "Ch 09",
        "title_zh": "Sim-18 · 全双工 5 架构时间轴显微镜",
        "title_en": "Sim-18 · Full-Duplex 5-Architecture Timeline Microscope",
        "summary_zh": "基于第 9 章全双工对话时序契约的离线微模拟器，在毫秒级并排显微镜下对比级联 VAD 管线、Moshi 12.5 Hz 同步双流、MiniCPM-o 4.5 1 Hz TDM 时分、Freeze-Omni/FlexDuo 旁路门控与 PersonaPlex KV Prefill 五类全双工架构在插话打断与回馈词保流下的帧级响应。",
        "summary_en": "Offline Ch 09 millisecond-resolution full-duplex timeline microscope comparing five architectures side by side—cascaded VAD, Moshi 12.5 Hz synchronized dual-stream, MiniCPM-o 4.5 1 Hz TDM, Freeze-Omni/FlexDuo sidecar gating, and PersonaPlex KV prefill—under barge-in and backchannel overlap.",
        "keywords": "Sim-18 全双工 full-duplex 5架构 时间轴 timeline Moshi MiniCPM-o TDM Freeze-Omni FlexDuo PersonaPlex KV prefill 打断 barge-in 回馈词 backchannel TRP Ch09",
    },
    "sim19": {
        "badge": "Sim-19",
        "chapters": "Ch 13 / Ch 14",
        "title_zh": "Sim-19 · 200 ms 推理延迟预算、异常值量化与 GRPO 复合裁判沙盒",
        "title_en": "Sim-19 · 200 ms Serving Latency Budget, Outlier Quantization & GRPO Composite Judge Sandbox",
        "summary_zh": "联动第 13–14 章在线强化学习与流式服务工程核的离线微模拟器，在 200 ms 端到端延迟硬红线下拆解 Prefill/Decode 与声码器耗时预算、模拟异常值通道 INT4/W4A16 量化崩坏与混合精度保真，并实时演练 GRPO 复合裁判（WER + 韵律 + KL 护栏）如何抑制奖励投机。",
        "summary_en": "Offline Ch 13-14 serving and audio RL sandbox budgeting end-to-end 200 ms streaming latency across prefill, decode, and vocoder stages, simulating outlier-channel INT4/W4A16 quantization collapse vs mixed-precision protection, and testing GRPO composite judges (WER + prosody + KL guard) against reward hacking.",
        "keywords": "Sim-19 200ms 延迟预算 latency budget Prefill Decode 异常值量化 outlier quantization INT4 W4A16 声码器 GRPO 复合裁判 composite judge WER 韵律 KL 护栏 reward hacking Ch13 Ch14",
    },
}


def extract_lab_records(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> list[dict[str, Any]]:
    """Extract rich metadata & real searchable text for all active browser labs & micro-sims."""
    records: list[dict[str, Any]] = []
    labs_raw: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    seen_ids: set[str] = set()
    retired_names: set[str] = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if _is_v3_or_newer(manifest)
        else set()
    )

    def _enqueue(entry: dict[str, Any]) -> None:
        if entry.get("authored") is False:
            return
        rel = str(entry.get("file") or "").lstrip("/")
        if not rel or rel in seen_files:
            return
        if Path(rel).name in retired_names:
            return
        eid = str(entry.get("id") or "").strip().lower()
        if eid and eid in seen_ids:
            return
        seen_files.add(rel)
        if eid:
            seen_ids.add(eid)
        labs_raw.append(entry)

    # 1. Preserve declared lab01..lab06 order & fields 100% unchanged
    for lab in manifest.get("browser_labs") or []:
        if isinstance(lab, dict) and lab.get("file"):
            _enqueue(lab)

    # 2. Include any explicitly declared micro_simulators in manifest
    for sim in manifest.get("micro_simulators") or []:
        if isinstance(sim, dict) and sim.get("file"):
            _enqueue(sim)

    # 3. Auto-discover Tier A standalone micro-simulators (assets/readme/lab/sim*.html)
    lab_dir = root / "assets" / "readme" / "lab"
    if lab_dir.is_dir():
        for sim_path in sorted(lab_dir.glob("sim*.html")):
            if sim_path.name in retired_names:
                continue
            rel_file = f"assets/readme/lab/{sim_path.name}"
            if rel_file in seen_files:
                continue
            m_id = _SIM_ID_RE.match(sim_path.stem)
            sim_id = m_id.group(1).lower() if m_id else sim_path.stem.lower()
            if sim_id in seen_ids:
                continue
            fb_sim = _LAB_ENRICHED_FALLBACK.get(sim_id, {})
            num_part = sim_id[3:] if sim_id.startswith("sim") and sim_id[3:].isdigit() else sim_id
            default_badge = fb_sim.get("badge") or (f"Sim-{num_part}" if num_part != sim_id else sim_id)
            _enqueue(
                {
                    "id": sim_id,
                    "badge": default_badge,
                    "file": rel_file,
                    "title_zh": fb_sim.get("title_zh", ""),
                    "title_en": fb_sim.get("title_en", ""),
                    "chapters": fb_sim.get("chapters", ""),
                    "authored": True,
                }
            )

    for idx, lab in enumerate(labs_raw, start=1):
        if not isinstance(lab, dict) or not lab.get("file"):
            continue
        lab_id = str(lab.get("id") or f"lab{idx:02d}").strip()
        rel_file = str(lab["file"]).lstrip("/")
        abs_path = root / rel_file
        extracted_title = ""
        extracted_text = ""
        extracted_headings: list[str] = []
        raw_html = ""
        if abs_path.is_file():
            try:
                raw_html = abs_path.read_text(encoding="utf-8", errors="replace")
                parser = _LabHtmlTextExtractor()
                parser.feed(raw_html)
                parser.close()
                extracted_title = _norm_ws("".join(parser.title_parts))
                extracted_headings = parser.headings[:8]
                extracted_text = _norm_ws(" ".join(parser.paragraphs[:10] or parser.all_text[:18]))
            except Exception:
                extracted_text = ""

        if "hasV2Audio" in lab:
            has_v2_audio = bool(lab.get("hasV2Audio"))
        elif "has_v2_audio" in lab:
            has_v2_audio = bool(lab.get("has_v2_audio"))
        else:
            has_v2_audio = "v2-audio-strip" in raw_html

        fb = _LAB_ENRICHED_FALLBACK.get(lab_id.lower(), {})
        badge = str(lab.get("badge") or fb.get("badge") or f"Lab {idx}").strip()
        title_zh = str(lab.get("title_zh") or lab.get("title") or fb.get("title_zh") or extracted_title or lab_id).strip()
        title_en_raw = str(lab.get("title_en") or fb.get("title_en") or "").strip()
        if not title_en_raw:
            title_en_raw = _norm_ws(_CJK_RE.sub(" ", extracted_title or title_zh)) or badge
        title_en = _norm_ws(_CJK_RE.sub(" ", title_en_raw)) or badge

        # Keep language-clean summaries so EN search index stays strictly zero-CJK
        extracted_zh = extracted_text[:360] if extracted_text else ""
        extracted_en_only = _norm_ws(_CJK_RE.sub(" ", extracted_text))[:320] if extracted_text else ""

        summary_zh = _norm_ws(
            str(lab.get("description") or lab.get("summary") or fb.get("summary_zh") or extracted_zh)
        )
        if extracted_zh and len(summary_zh) < 160:
            summary_zh = _norm_ws(f"{summary_zh} {extracted_zh}")[:420]

        summary_en = _norm_ws(
            str(lab.get("description_en") or fb.get("summary_en") or extracted_en_only or title_en)
        )
        # Ensure EN summary never contains stray CJK
        summary_en = _norm_ws(_CJK_RE.sub(" ", summary_en))
        if not summary_en:
            summary_en = title_en

        kw_raw = lab.get("keywords") or []
        kw_list = kw_raw if isinstance(kw_raw, list) else [str(kw_raw)]
        kw_zh = _norm_ws(" ".join([lab_id, badge, fb.get("keywords", ""), *kw_list]))
        kw_en = _norm_ws(_CJK_RE.sub(" ", kw_zh))

        records.append(
            {
                "id": lab_id,
                "badge": badge,
                "file": rel_file,
                "chapters": str(lab.get("chapters") or fb.get("chapters") or ""),
                "title_zh": title_zh,
                "title_en": title_en,
                "summary_zh": summary_zh[:420],
                "summary_en": summary_en[:420],
                "headings": extracted_headings,
                "keywords_zh": kw_zh,
                "keywords_en": kw_en,
                "hasV2Audio": has_v2_audio,
                "authored": bool(lab.get("authored", True)),
            }
        )
    return records


def parse_labs_bundle_data(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    cutoff_date = resolve_cutoff_date(manifest, root=root)
    labs = extract_lab_records(manifest, root=root)
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "cutoff_date": cutoff_date,
        "count": len(labs),
        "labs": labs,
    }
    payload["bundle_sha256"] = _canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )
    return payload


# ---------------------------------------------------------------------------
# 4. Interactive Architecture Gallery & Comparison Bundle (architectures_data.js)
# ---------------------------------------------------------------------------


def _normalize_arch_asset_path(
    raw_path: str,
    *,
    lang: str,
    from_zh_fallback: bool = False,
) -> str:
    """Normalize an exhibit figure path relative to site/ (zh) or site_en/ (en)."""
    p = (raw_path or "").strip()
    if not p or not _is_safe_url(p):
        return ""
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    if lang == "en":
        if p.startswith("../figures_en/"):
            return p
        if p.startswith("figures_en/"):
            return f"../{p}"
        if p.startswith("../figures/"):
            if from_zh_fallback:
                return f"../figures_en/{p[len('../figures/'):]}"
            return p
        if p.startswith("figures/"):
            if from_zh_fallback:
                return f"../figures_en/{p[len('figures/'):]}"
            return f"../{p}"
        if p.startswith("../"):
            return p
        return f"../figures_en/{p}"

    if p.startswith("../figures/"):
        return p
    if p.startswith("figures/"):
        return f"../{p}"
    if p.startswith("../"):
        return p
    return f"../figures/{p}"


def _localize_arch_value(obj: Any, *, lang: str) -> Any:
    """Recursively localize bilingual dict/list fields and strip Markdown markers."""
    if isinstance(obj, str):
        return _strip_md(obj)
    if isinstance(obj, list):
        return [_localize_arch_value(v, lang=lang) for v in obj]
    if isinstance(obj, dict):
        # Pure bilingual leaf {"zh": ..., "en": ...}
        if obj and set(obj.keys()).issubset({"zh", "en"}):
            chosen = obj.get(lang)
            if chosen is None and lang == "zh":
                chosen = obj.get("en", "")
            elif chosen is None:
                chosen = ""
            return _localize_arch_value(chosen, lang=lang)

        out: dict[str, Any] = {}
        suffix_keep = f"_{lang}"
        suffix_drop = "_en" if lang == "zh" else "_zh"
        bases_with_keep = {
            k[: -len(suffix_keep)]
            for k in obj
            if isinstance(k, str) and k.endswith(suffix_keep) and len(k) > len(suffix_keep)
        }
        for k, v in obj.items():
            if not isinstance(k, str):
                continue
            if k.endswith(suffix_drop) and len(k) > len(suffix_drop):
                # Never emit *_zh keys into English output; drop opposite-lang suffix keys
                continue
            if k.endswith(suffix_keep) and len(k) > len(suffix_keep):
                base = k[: -len(suffix_keep)]
                out[base] = _localize_arch_value(v, lang=lang)
                continue
            if k in bases_with_keep:
                continue
            out[k] = _localize_arch_value(v, lang=lang)
        return out
    return obj


def _pick_bilingual_str(
    item: dict[str, Any],
    base: str,
    *,
    lang: str,
    fallback_keys: tuple[str, ...] = (),
) -> str:
    """Pick a localized string field from an exhibit/category dict cleanly."""
    candidates: list[str] = [f"{base}_{lang}", base, *fallback_keys]
    if lang == "zh":
        candidates.append(f"{base}_en")
    for key in candidates:
        val = item.get(key)
        if val is not None and str(val).strip():
            return _strip_md(str(val))
    return ""


def _pick_bilingual_tags(item: dict[str, Any], *, lang: str) -> list[str]:
    raw_tags = item.get(f"tags_{lang}")
    if raw_tags is None:
        raw_tags = item.get("tags")
    if raw_tags is None and lang == "zh":
        raw_tags = item.get("tags_en")
    if isinstance(raw_tags, str):
        parts = [p.strip() for p in re.split(r"[,;，；]+", raw_tags) if p.strip()]
    elif isinstance(raw_tags, list):
        parts = [str(p) for p in raw_tags if p is not None and str(p).strip()]
    else:
        parts = []
    return [_strip_md(p) for p in parts if _strip_md(p)]


def _assert_zero_cjk_text(text: str, context: str) -> None:
    """Raise ValueError if any CJK or fullwidth punctuation appears in an EN artifact."""
    m = _CJK_STRIP_RE.search(text)
    if m:
        start = max(0, m.start() - 32)
        end = min(len(text), m.end() + 32)
        snippet = text[start:end]
        raise ValueError(f"Stray CJK character detected in {context}: {snippet!r}")


def _normalize_volume_slug(raw_vol: Any) -> str:
    """Normalize volume indicators such as ``'Vol.1'``, ``'vol0_beginner_ramp'``, or ``1`` -> ``'vol1'``."""
    if isinstance(raw_vol, int) and not isinstance(raw_vol, bool):
        return f"vol{raw_vol}"
    s = str(raw_vol or "").strip().lower()
    m = re.match(r"^vol\.?\s*(\d+)", s)
    if m:
        return f"vol{m.group(1)}"
    return s


def _build_architectures_volumes(
    manifest: dict[str, Any],
    vol_counts: dict[str, int],
    *,
    lang: str = "zh",
) -> list[dict[str, Any]]:
    """Build dynamic volume filter list from ``manifest_utils.active_volume_keys()``."""
    is_en = lang == "en"
    arch = active_architecture(manifest)
    pdf_vols = arch.get("pdf_volumes") if isinstance(arch, dict) else {}
    if not isinstance(pdf_vols, dict):
        pdf_vols = {}

    norm_counts: dict[str, int] = {}
    for raw_k, cnt in vol_counts.items():
        nk = _normalize_volume_slug(raw_k)
        if nk:
            norm_counts[nk] = norm_counts.get(nk, 0) + int(cnt)

    volumes: list[dict[str, Any]] = []
    for vol_key in active_volume_keys(manifest):
        spec = pdf_vols.get(vol_key) if isinstance(pdf_vols.get(vol_key), dict) else {}
        slug = _normalize_volume_slug(spec.get("slug") or vol_key)
        code = str(spec.get("volume_code") or "").strip()
        if not code:
            m_num = re.match(r"^vol(\d+)$", slug)
            code = f"Vol.{m_num.group(1)}" if m_num else slug.upper()
        title_raw = spec.get("title_en" if is_en else "title_zh") or spec.get("title_en") or code
        label = _strip_md(str(title_raw))
        if is_en:
            label = _strip_cjk(label) or code
        volumes.append(
            {
                "key": _strip_cjk(vol_key) if is_en else vol_key,
                "slug": slug,
                "code": _strip_cjk(code) if is_en else code,
                "label": label,
                "count": norm_counts.get(slug, 0),
            }
        )
    return volumes


def _build_chapter_lookup_for_arch(manifest: dict[str, Any] | None) -> dict[str, tuple[str, str]]:
    """Map normalized chapter id (e.g. ``'ch07'``) -> ``(chapter_html, volume_code)``."""
    if not isinstance(manifest, dict):
        return {}
    arch = active_architecture(manifest)
    pdf_vols = arch.get("pdf_volumes") if isinstance(arch, dict) else {}
    ch_to_vol: dict[str, str] = {}
    if isinstance(pdf_vols, dict):
        for vol_key in active_volume_keys(manifest):
            spec = pdf_vols.get(vol_key) if isinstance(pdf_vols.get(vol_key), dict) else {}
            slug = _normalize_volume_slug(spec.get("slug") or vol_key)
            code = str(spec.get("volume_code") or "").strip()
            if not code:
                m_num = re.match(r"^vol(\d+)$", slug)
                code = f"Vol.{m_num.group(1)}" if m_num else slug.upper()
            for ch_id in spec.get("chapters") or []:
                norm_cid = str(ch_id or "").strip().lower()
                if norm_cid:
                    ch_to_vol[norm_cid] = code

    lookup: dict[str, tuple[str, str]] = {}
    for ch in manifest.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or "").strip().lower()
        html_name = str(ch.get("html") or "").strip()
        if not cid or not html_name:
            continue
        vol_code = ch_to_vol.get(cid, "")
        lookup[cid] = (html_name, vol_code)
    return lookup


# Explicit high-precision mapping from exhibit id -> config_specimens id
# (only emitted when the target specimen id is present in CONFIGS_MANIFEST.json).
_EXHIBIT_CONFIG_SPECIMEN_MAP: dict[str, str] = {
    "fig93-five-model-boundaries": "cfg-01-qwen3-omni",
    "fig94-six-paradigms-io": "cfg-01-qwen3-omni",
    "fig97-five-adapters": "cfg-18-voxtral-mini-4b-realtime-2602",
    "fig99-mimi-split-rvq": "cfg-08-kyutai-mimi",
    "fig100-code2wav-vs-dit": "cfg-19-qwen3-tts-12hz-1-7b",
    "fig102-qwen3-omni": "cfg-01-qwen3-omni",
    "fig107-ar-cfm-maskgct": "cfg-19-qwen3-tts-12hz-1-7b",
    "fig108-pre-tts-text-hygiene": "cfg-05-minicpm-o-4-5",
    "fig119-gander-dual-brain": "cfg-05-minicpm-o-4-5",
    "arch-02-aut-salmonn-adapters": "cfg-18-voxtral-mini-4b-realtime-2602",
    "arch-04-mimi-moss-focalcodec": "cfg-08-kyutai-mimi",
    "arch-05-whisper-parakeet-qwen3asr": "cfg-16-qwen3-asr-1-7b",
    "arch-07-cosyvoice3-qwen3tts-pipeline": "cfg-19-qwen3-tts-12hz-1-7b",
    "arch-10-glm4voice-stepaudio2-kimiaudio": "cfg-14-kimi-audio-7b",
    "arch-11-qwen-omni-evolution-25-to-35": "cfg-02-qwen2-5-omni",
    "arch-12-lalm-clap-af3-emotion2vec": "cfg-10-audio-flamingo-3",
    "arch15-duplex-roots-dgslm-omniflatten-lslm": "cfg-14-kimi-audio-7b",
    "arch16-moshi-personaplex": "cfg-08-kyutai-mimi",
    "arch17-minicpmo45-tdm": "cfg-05-minicpm-o-4-5",
    "arch19-variants-syncllm-salmonn-voicechat": "cfg-17-fun-audio-chat-8b",
    "arch22-lhotse-varlen-5stage-pretrain": "cfg-15-mimo-audio-7b",
    "arch27-continuous-diffusion-full-map": "cfg-12-vibevoice-1-5b",
    "arch31-hb01-codec-tensor-axis-contract": "cfg-08-kyutai-mimi",
    "arch32-hb01-vocoders-bigvgan-vocos-code2wav": "cfg-19-qwen3-tts-12hz-1-7b",
    "arch33-hb02-thinker-talker-asr-source-flow": "cfg-09-sensevoice-small",
    "arch34-hb02-s2st-seamless-hibiki": "cfg-08-kyutai-mimi",
    "arch36-hb02-edge-omni-gemma3n-phi4-voxtral": "cfg-06-phi4-multimodal",
    "arch38-hb03-msswift-verlomni-zero-topology": "cfg-01-qwen3-omni",
    "arch40-hb04-minicpmo45-gateway-worker-deploy": "cfg-05-minicpm-o-4-5",
    "arch41-hb04-llamacpp-omni-gguf-threads": "cfg-05-minicpm-o-4-5",
    "arch42-hb04-gander-taskledger-mcp-arch": "cfg-05-minicpm-o-4-5",
}


def _resolve_exhibit_config_id(
    ex_id: str,
    raw_config_id: str,
    valid_config_ids: set[str],
) -> str:
    """Return an explicit or mapped config_specimen id validated against CONFIGS_MANIFEST."""
    explicit = str(raw_config_id or "").strip()
    if explicit and explicit in valid_config_ids:
        return explicit
    mapped = _EXHIBIT_CONFIG_SPECIMEN_MAP.get(ex_id, "")
    if mapped and mapped in valid_config_ids:
        return mapped
    return ""


def _load_paper_figures_manifest(
    *,
    root: Path = ROOT,
    lang: str = "zh",
    manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load curated primary-paper figures from ``figures/papers/MANIFEST.json`` (``[]`` if empty)."""
    manifest_path = root / "figures" / "papers" / "MANIFEST.json"
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    items_raw = raw.get("figures") if isinstance(raw.get("figures"), list) else raw.get("items")
    if not isinstance(items_raw, list):
        return []
    if manifest is None:
        m_path = root / "scripts" / "book_manifest.json"
        manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
    ch_lookup = _build_chapter_lookup_for_arch(manifest)

    out: list[dict[str, Any]] = []
    for item in items_raw:
        if not isinstance(item, dict):
            continue
        localized = _localize_arch_value(item, lang=lang)
        if not isinstance(localized, dict):
            continue
        asset_raw = str(localized.get("asset") or localized.get("path") or "").strip()
        file_raw = str(localized.get("file") or "").strip()
        if not asset_raw and file_raw:
            clean_f = file_raw.lstrip("./")
            if clean_f.startswith("../figures/"):
                asset_raw = clean_f
            elif clean_f.startswith("figures/"):
                asset_raw = f"../{clean_f}"
            else:
                asset_raw = f"../figures/papers/{clean_f}"
        if asset_raw and _is_safe_url(asset_raw):
            clean_p = asset_raw.lstrip("./")
            if clean_p.startswith("figures/"):
                localized["asset"] = f"../{clean_p}"
            elif clean_p.startswith("../figures/"):
                localized["asset"] = clean_p
            else:
                localized["asset"] = clean_p
        ch_id_norm = str(localized.get("chapter_id") or "").strip().lower()
        if ch_id_norm in ch_lookup:
            ch_html, ch_vol = ch_lookup[ch_id_norm]
            if not str(localized.get("chapter_href") or "").strip() and ch_html and _is_safe_url(ch_html):
                localized["chapter_href"] = ch_html
            if not str(localized.get("volume") or "").strip() and ch_vol:
                localized["volume"] = ch_vol
        raw_src_url = str(localized.get("source_url") or localized.get("url") or "").strip()
        if raw_src_url and _is_safe_url(raw_src_url):
            localized["source_url"] = raw_src_url
        if lang == "en":
            localized = json.loads(_strip_cjk(json.dumps(localized, ensure_ascii=False))) if _CJK_STRIP_RE.search(json.dumps(localized, ensure_ascii=False)) else localized
        out.append(localized)
    return out


def _load_config_specimens_manifest(*, root: Path = ROOT, lang: str = "zh") -> list[dict[str, Any]]:
    """Load upstream config specimens from ``assets/configs/specimens/CONFIGS_MANIFEST.json`` (``[]`` if empty)."""
    manifest_path = root / "assets" / "configs" / "specimens" / "CONFIGS_MANIFEST.json"
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    items_raw = raw.get("configs")
    if not isinstance(items_raw, list):
        items_raw = raw.get("specimens") if isinstance(raw.get("specimens"), list) else raw.get("items")
    if not isinstance(items_raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items_raw:
        if not isinstance(item, dict):
            continue
        localized = _localize_arch_value(item, lang=lang)
        if not isinstance(localized, dict):
            continue
        if lang == "en":
            def _clean_en(v: Any) -> Any:
                if isinstance(v, str):
                    return _strip_cjk(v)
                if isinstance(v, list):
                    return [_clean_en(x) for x in v]
                if isinstance(v, dict):
                    return {k: _clean_en(val) for k, val in v.items()}
                return v
            localized = _clean_en(localized)
        out.append(localized)
    return out


def parse_architectures_bundle_data(
    *,
    root: Path = ROOT,
    lang: str = "zh",
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile schema/architectures_ssot.json into a lightweight frontend architectures bundle.

    Gracefully returns an empty canonical structure if ``schema/architectures_ssot.json``
    has not yet been generated during parallel wave execution.
    """
    norm_lang = (lang or "zh").strip().lower()
    if norm_lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang for architectures bundle: {lang!r}")

    if manifest is None:
        m_path = root / "scripts" / "book_manifest.json"
        manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}

    ssot_path = root / "schema" / "architectures_ssot.json"
    raw = json.loads(ssot_path.read_text(encoding="utf-8")) if ssot_path.is_file() else {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid architectures_ssot.json root type: {type(raw).__name__}")

    cutoff_date = str(raw.get("cutoff_date") or resolve_cutoff_date(manifest, root=root)).strip()
    schema_version = str(raw.get("schema_version") or "1.0.0").strip()

    config_specimens = _load_config_specimens_manifest(root=root, lang=norm_lang)
    valid_config_ids = {
        str(spec.get("id") or "").strip()
        for spec in config_specimens
        if isinstance(spec, dict) and str(spec.get("id") or "").strip()
    }

    exhibits: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    vol_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}

    for raw_ex in raw.get("exhibits") or []:
        if not isinstance(raw_ex, dict):
            continue
        ex_id = _strip_md(str(raw_ex.get("id") or ""))
        code = _strip_md(str(raw_ex.get("code") or ""))
        kind = _strip_md(str(raw_ex.get("kind") or ""))
        category = _strip_md(str(raw_ex.get("category") or ""))
        vol_raw = raw_ex.get("volume")
        volume: int | str = vol_raw if isinstance(vol_raw, int) else _strip_md(str(vol_raw or ""))

        raw_asset = raw_ex.get(f"asset_{norm_lang}") or raw_ex.get("asset") or ""
        from_zh_fb = False
        if norm_lang == "en" and not str(raw_asset).strip() and raw_ex.get("asset_zh"):
            raw_asset = raw_ex.get("asset_zh")
            from_zh_fb = True
        asset = _normalize_arch_asset_path(
            str(raw_asset or ""),
            lang=norm_lang,
            from_zh_fallback=from_zh_fb,
        )

        title = _pick_bilingual_str(raw_ex, "title", lang=norm_lang)
        summary = _pick_bilingual_str(raw_ex, "summary", lang=norm_lang)

        ch_href_raw = str(
            raw_ex.get(f"chapter_href_{norm_lang}") or raw_ex.get("chapter_href") or ""
        ).strip()
        chapter_href = ch_href_raw if _is_safe_url(ch_href_raw) else ""

        hb_href_raw = str(
            raw_ex.get(f"hb_href_{norm_lang}") or raw_ex.get("hb_href") or ""
        ).strip()
        hb_href = hb_href_raw if _is_safe_url(hb_href_raw) else ""

        raw_systems = raw_ex.get("systems")
        if isinstance(raw_systems, str):
            systems: Any = [_strip_md(raw_systems)] if _strip_md(raw_systems) else []
        elif raw_systems is None:
            systems = []
        else:
            systems = _localize_arch_value(raw_systems, lang=norm_lang)

        raw_slots = raw_ex.get("compare_slots")
        compare_slots = (
            _localize_arch_value(raw_slots, lang=norm_lang)
            if isinstance(raw_slots, (dict, list))
            else {}
        )
        tags = _pick_bilingual_tags(raw_ex, lang=norm_lang)

        if category:
            cat_counts[category] = cat_counts.get(category, 0) + 1
        vol_key = str(volume) if volume != "" else ""
        if vol_key:
            vol_counts[vol_key] = vol_counts.get(vol_key, 0) + 1
        if kind:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1

        config_id = _resolve_exhibit_config_id(
            ex_id,
            str(raw_ex.get("config_id") or ""),
            valid_config_ids,
        )

        ex_entry: dict[str, Any] = {
            "id": ex_id,
            "code": code,
            "kind": kind,
            "asset": asset,
            "category": category,
            "volume": volume,
            "title": title,
            "summary": summary,
            "systems": systems,
            "compare_slots": compare_slots,
            "chapter_href": chapter_href,
            "hb_href": hb_href,
            "tags": tags,
        }
        if config_id:
            ex_entry["config_id"] = config_id
        exhibits.append(ex_entry)

    categories: list[dict[str, Any]] = []
    for raw_cat in raw.get("categories") or []:
        if isinstance(raw_cat, str):
            cid = _strip_md(raw_cat)
            if cid:
                categories.append(
                    {
                        "id": cid,
                        "label": cid,
                        "count": cat_counts.get(cid, 0),
                    }
                )
        elif isinstance(raw_cat, dict):
            cid = _strip_md(str(raw_cat.get("id") or ""))
            label = (
                _pick_bilingual_str(
                    raw_cat,
                    "label",
                    lang=norm_lang,
                    fallback_keys=(norm_lang, f"title_{norm_lang}", f"name_{norm_lang}", "title", "name"),
                )
                or cid
            )
            cat_entry: dict[str, Any] = {
                "id": cid,
                "label": label,
                "count": cat_counts.get(cid, 0),
            }
            desc = _pick_bilingual_str(raw_cat, "description", lang=norm_lang)
            if desc:
                cat_entry["description"] = desc
            categories.append(cat_entry)

    volumes = _build_architectures_volumes(manifest, vol_counts, lang=norm_lang)
    paper_figures = _load_paper_figures_manifest(root=root, lang=norm_lang, manifest=manifest)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "schema_version": schema_version,
        "lang": norm_lang,
        "cutoff_date": cutoff_date,
        "counts": {
            "exhibits": len(exhibits),
            "categories": len(categories),
            "volumes": len(volumes),
            "paper_figures": len(paper_figures),
            "config_specimens": len(config_specimens),
            "by_category": cat_counts,
            "by_volume": vol_counts,
            "by_kind": kind_counts,
        },
        "volumes": volumes,
        "categories": categories,
        "exhibits": exhibits,
        "paper_figures": paper_figures,
        "config_specimens": config_specimens,
    }
    payload["bundle_sha256"] = _canonical_sha256(
        {k: v for k, v in payload.items() if k != "bundle_sha256"}
    )

    if norm_lang == "en":
        _assert_zero_cjk_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            "architectures_data.js (EN payload)",
        )
    return payload


def build_architectures_bundle(
    out_dir: Path,
    *,
    root: Path = ROOT,
    lang: str = "zh",
) -> dict[str, Any]:
    """Compile and write architectures_data.js (window.OMNI_ARCHITECTURES_DATA) into out_dir."""
    norm_lang = (lang or "zh").strip().lower()
    payload = parse_architectures_bundle_data(root=root, lang=norm_lang)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comment = (
        "Interactive architecture gallery & comparison bundle"
        if norm_lang == "zh"
        else "English interactive architecture gallery & comparison bundle"
    )
    js_text = serialize_window_bundle(
        "OMNI_ARCHITECTURES_DATA",
        payload,
        comment=comment,
    )
    if norm_lang == "en":
        _assert_zero_cjk_text(js_text, "architectures_data.js (EN JS)")
    (out_dir / "architectures_data.js").write_text(js_text, encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Build & Check Entrypoints
# ---------------------------------------------------------------------------


def build_data_bundles(
    assets_dir: Path,
    *,
    manifest: dict[str, Any] | None = None,
    root: Path = ROOT,
    include_architectures: bool = True,
    lang: str = "zh",
) -> dict[str, dict[str, Any]]:
    """Compile and write glossary_data.js, ecosystem_data.js, labs_data.js into assets_dir.

    By default (``include_architectures=True``), also writes ``architectures_data.js``
    and includes the ``"architectures"`` key in the returned mapping.
    """
    if manifest is None:
        manifest = json.loads((root / "scripts" / "book_manifest.json").read_text(encoding="utf-8"))
    assets_dir.mkdir(parents=True, exist_ok=True)

    glossary_payload = parse_glossary_bundle_data(manifest, root=root)
    ecosystem_payload = parse_ecosystem_bundle_data(manifest, root=root)
    labs_payload = parse_labs_bundle_data(manifest, root=root)

    (assets_dir / "glossary_data.js").write_text(
        serialize_window_bundle(
            "OMNI_GLOSSARY_DATA",
            glossary_payload,
            comment="Interactive glossary + Appendix A symbols bundle",
        ),
        encoding="utf-8",
    )
    (assets_dir / "ecosystem_data.js").write_text(
        serialize_window_bundle(
            "OMNI_ECOSYSTEM_DATA",
            ecosystem_payload,
            comment="Three-track ecosystem workbench bundle",
        ),
        encoding="utf-8",
    )
    (assets_dir / "labs_data.js").write_text(
        serialize_window_bundle(
            "OMNI_LABS_DATA",
            labs_payload,
            comment="Browser labs & micro-simulators metadata bundle",
        ),
        encoding="utf-8",
    )
    built: dict[str, dict[str, Any]] = {
        "glossary": glossary_payload,
        "ecosystem": ecosystem_payload,
        "labs": labs_payload,
    }
    if include_architectures:
        built["architectures"] = build_architectures_bundle(
            assets_dir,
            root=root,
            lang=lang,
        )
    return built


def check_data_bundles(*, root: Path = ROOT) -> list[str]:
    """Read-only self-check verifying all three bundles compile cleanly and safely."""
    errors: list[str] = []
    manifest = json.loads((root / "scripts" / "book_manifest.json").read_text(encoding="utf-8"))

    gl = parse_glossary_bundle_data(manifest, root=root)
    eco = parse_ecosystem_bundle_data(manifest, root=root)
    labs = parse_labs_bundle_data(manifest, root=root)

    if gl["counts"]["terms"] < 151:
        errors.append(f"glossary terms {gl['counts']['terms']} < 151")
    if gl["counts"]["symbols"] < 40:
        errors.append(f"appendix symbols {gl['counts']['symbols']} < 40")
    if gl["counts"]["collisions"] < 16:
        errors.append(f"symbol collisions {gl['counts']['collisions']} < 16")
    if gl["counts"].get("symbols_ssot", 0) < 100:
        errors.append(f"symbols_ssot count {gl['counts'].get('symbols_ssot', 0)} < 100")
    for t_item in gl.get("terms") or []:
        if not t_item.get("plain_zh") or not t_item.get("plain_en"):
            errors.append(f"glossary term {t_item.get('id')} missing plain_zh/plain_en")
            break
    for tip_key, tip_val in (gl.get("tooltip_map") or {}).items():
        for field in ("title", "def", "plain_zh", "plain_en"):
            val = str(tip_val.get(field) or "")
            if "$" in val or re.search(r"\\[A-Za-z]+", val):
                errors.append(f"raw LaTeX leak in glossary tooltip_map[{tip_key!r}].{field}: {val[:100]!r}")
    if eco["counts"]["repos"] < 250:
        errors.append(f"ecosystem repos {eco['counts']['repos']} < 250")
    if eco["counts"]["sota_matrices"] < 7:
        errors.append(f"sota matrices {eco['counts']['sota_matrices']} < 7")
    if eco["counts"]["license_gotchas"] < 25:
        errors.append(f"license gotchas {eco['counts']['license_gotchas']} < 25")
    regs = eco.get("regulations") or []
    if len(regs) < 7:
        errors.append(f"ecosystem regulations count {len(regs)} < 7")
    for reg in regs:
        for en_field in ("jurisdiction_en", "statute_en", "effective_en", "scope_en", "action_en"):
            val = str(reg.get(en_field) or "")
            if not val:
                errors.append(f"regulation {reg.get('id')} missing {en_field}")
            elif _CJK_STRIP_RE.search(val):
                errors.append(f"regulation {reg.get('id')}.{en_field} contains stray CJK")
    ext_cat = eco.get("extended_catalog") or []
    if len(ext_cat) < 88:
        errors.append(f"ecosystem extended_catalog count {len(ext_cat)} < 88")
    for ext_item in ext_cat:
        for en_field in ("name", "chapter", "category_en", "source_en", "license_en", "summary_en"):
            val = str(ext_item.get(en_field) or "")
            if not val:
                errors.append(f"extended_catalog {ext_item.get('id')} missing {en_field}")
            elif _CJK_STRIP_RE.search(val):
                errors.append(f"extended_catalog {ext_item.get('id')}.{en_field} contains stray CJK")

    def _scan_raw_md(obj: Any, path: str) -> list[str]:
        leaks: list[str] = []
        if isinstance(obj, str):
            if "**" in obj or "`" in obj:
                leaks.append(f"{path}: {obj[:120]!r}")
        elif isinstance(obj, list):
            for idx_item, val in enumerate(obj):
                leaks.extend(_scan_raw_md(val, f"{path}[{idx_item}]"))
        elif isinstance(obj, dict):
            for key_item, val in obj.items():
                leaks.extend(_scan_raw_md(val, f"{path}.{key_item}"))
        return leaks

    # Verify datasets_benchmarks SSOT bundle dynamically against schema/datasets_benchmarks_ssot.json
    ds_ssot_path = root / "schema" / "datasets_benchmarks_ssot.json"
    if ds_ssot_path.is_file():
        ds_raw_counts = (json.loads(ds_ssot_path.read_text(encoding="utf-8")).get("counts") or {})
        expected_corpora = int(ds_raw_counts.get("corpora_active", 144))
        expected_benchmarks = int(ds_raw_counts.get("benchmarks_active", 125))
        expected_active = int(ds_raw_counts.get("active_total", expected_corpora + expected_benchmarks))
        ds_zh = eco.get("datasets_benchmarks") or {}
        ds_zh_items = ds_zh.get("items") or []
        ds_zh_counts = ds_zh.get("counts") or {}
        if expected_corpora < 144 or expected_benchmarks < 125 or expected_active != expected_corpora + expected_benchmarks:
            errors.append(
                f"datasets_benchmarks SSOT floor violation: {expected_corpora}+{expected_benchmarks}!={expected_active}"
            )
        if len(ds_zh_items) != expected_active:
            errors.append(f"datasets_benchmarks (ZH) active items {len(ds_zh_items)} != {expected_active}")
        if int(ds_zh_counts.get("corpora_active", 0)) != expected_corpora:
            errors.append(f"datasets_benchmarks (ZH) corpora_active {ds_zh_counts.get('corpora_active')} != {expected_corpora}")
        if int(ds_zh_counts.get("benchmarks_active", 0)) != expected_benchmarks:
            errors.append(f"datasets_benchmarks (ZH) benchmarks_active {ds_zh_counts.get('benchmarks_active')} != {expected_benchmarks}")
        if int(ds_zh_counts.get("active_total", 0)) != expected_active:
            errors.append(f"datasets_benchmarks (ZH) active_total {ds_zh_counts.get('active_total')} != {expected_active}")
        if int(ds_zh_counts.get("tombstone_count", 0)) != 1:
            errors.append(f"datasets_benchmarks (ZH) tombstone_count {ds_zh_counts.get('tombstone_count')} != 1")
        if any((not it.get("active", True)) or str(it.get("id", "")).upper() == "B46" for it in ds_zh_items):
            errors.append("datasets_benchmarks (ZH) items must exclude inactive/tombstoned B46")
        if len(ds_zh.get("tracks") or []) != 7:
            errors.append(f"datasets_benchmarks (ZH) tracks count {len(ds_zh.get('tracks') or [])} != 7")
        valid_track_ids = {f"track_{n}" for n in range(1, 8)}
        _ds_tex_leak_re = re.compile(r"\$[^$\n]+\$|\\[A-Za-z]+")
        for it in ds_zh_items:
            if it.get("track_id") not in valid_track_ids:
                errors.append(f"datasets_benchmarks item {it.get('id')} has invalid track_id {it.get('track_id')!r}")
                break
            if it.get("license_light") not in ("green", "yellow", "red"):
                errors.append(f"datasets_benchmarks item {it.get('id')} has invalid license_light {it.get('license_light')!r}")
                break
            for k, v in it.items():
                if isinstance(v, str) and k not in ("source_url", "chapter_href") and _ds_tex_leak_re.search(v):
                    errors.append(f"datasets_benchmarks (ZH) raw LaTeX leak in {it.get('id')}.{k}: {v[:80]!r}")
                    break
        try:
            ds_en = parse_datasets_benchmarks_ssot(root=root, lang="en")
        except Exception as exc:
            errors.append(f"failed to compile datasets_benchmarks (EN): {exc}")
        else:
            if len(ds_en.get("items") or []) != expected_active:
                errors.append(f"datasets_benchmarks (EN) active items {len(ds_en.get('items') or [])} != {expected_active}")
            ds_en_json = json.dumps(ds_en, ensure_ascii=False, sort_keys=True)
            if _CJK_STRIP_RE.search(ds_en_json):
                errors.append("datasets_benchmarks (EN) contains stray CJK characters")
            for leak in _scan_raw_md(ds_en, "datasets_benchmarks (EN)")[:10]:
                errors.append(f"raw markdown leak in {leak}")
            for it in ds_en.get("items") or []:
                for k, v in it.items():
                    if isinstance(v, str) and k not in ("source_url", "chapter_href") and _ds_tex_leak_re.search(v):
                        errors.append(f"datasets_benchmarks (EN) raw LaTeX leak in {it.get('id')}.{k}: {v[:80]!r}")
                        break
    cp_out = eco.get("commercial_pricing") or {}
    for tbl_key in (
        "streaming_stt_usd_per_min",
        "streaming_tts_rates",
        "native_s2s_apis",
        "architecture_cost_comparison_usd_per_min",
        "orchestration_platforms",
        "self_hosted_breakeven_monthly_minutes",
    ):
        if not cp_out.get(tbl_key):
            errors.append(f"ecosystem commercial_pricing missing {tbl_key}")
    if not (eco.get("changelog_errata") or []):
        errors.append("ecosystem changelog_errata is empty")
    if eco["cutoff_date"] != edition_cutoff_date(manifest):
        errors.append(f"unexpected cutoff_date: {eco['cutoff_date']}")
    retired_names = (
        {Path(k).name for k in retired_lab_redirects(manifest).keys()}
        if _is_v3_or_newer(manifest)
        else set()
    )
    active_declared_labs = [
        item
        for item in (*(manifest.get("browser_labs") or []), *(manifest.get("micro_simulators") or []))
        if isinstance(item, dict)
        and item.get("authored", True)
        and item.get("file")
        and Path(str(item["file"])).name not in retired_names
    ]
    min_expected_labs = max(6, len(active_declared_labs))
    if labs["count"] < min_expected_labs:
        errors.append(f"labs count {labs['count']} < {min_expected_labs}")
    for item in labs["labs"]:
        if len(item.get("summary_zh", "")) < 20 or len(item.get("summary_en", "")) < 20:
            errors.append(f"lab {item.get('id')} has insufficient extracted text")
        if _CJK_RE.search(item.get("title_en", "")):
            errors.append(f"lab {item.get('id')} title_en contains stray CJK")
        if _CJK_RE.search(item.get("summary_en", "")):
            errors.append(f"lab {item.get('id')} summary_en contains stray CJK")
        if _CJK_RE.search(item.get("keywords_en", "")):
            errors.append(f"lab {item.get('id')} keywords_en contains stray CJK")

    for name, var_name, payload in (
        ("glossary_data.js", "OMNI_GLOSSARY_DATA", gl),
        ("ecosystem_data.js", "OMNI_ECOSYSTEM_DATA", eco),
        ("labs_data.js", "OMNI_LABS_DATA", labs),
    ):
        md_leaks = _scan_raw_md(payload, name)
        for leak in md_leaks[:10]:
            errors.append(f"raw markdown leak in {leak}")
        js = serialize_window_bundle(var_name, payload, comment=name)
        if "</script" in js.lower() or "<script" in js.lower():
            errors.append(f"{name} contains unescaped <script> tag")
        if "\u2028" in js or "\u2029" in js:
            errors.append(f"{name} contains raw line/paragraph separator")

    # Verify English glossary symmetry (terms/symbols/collisions/symbols_ssot/labs_lookup + 0 CJK)
    try:
        gl_en = parse_glossary_bundle_data_en(manifest, root=root)
    except Exception as exc:
        errors.append(f"failed to compile English glossary bundle: {exc}")
    else:
        for count_key in ("terms", "symbols", "symbols_ssot", "collisions", "rules", "labs"):
            if gl_en["counts"].get(count_key) != gl["counts"].get(count_key):
                errors.append(
                    f"EN/ZH glossary count mismatch for {count_key}: "
                    f"EN={gl_en['counts'].get(count_key)} vs ZH={gl['counts'].get(count_key)}"
                )
        if not gl_en.get("labs_lookup"):
            errors.append("EN glossary bundle missing labs_lookup")
        if not (gl_en.get("symbols_ssot") or {}).get("symbols"):
            errors.append("EN glossary bundle missing symbols_ssot")
        en_ruling = (gl_en.get("symbols_ssot") or {}).get("red_team_ruling") or {}
        for arr_key in ("allowed_cross_chapter_reuse", "locked_pathology_classes"):
            arr_val = en_ruling.get(arr_key)
            if not isinstance(arr_val, list) or not arr_val or not all(isinstance(x, dict) for x in arr_val):
                errors.append(
                    f"EN symbols_ssot.red_team_ruling.{arr_key} must be a non-empty list of dicts"
                )
        js_en = serialize_window_bundle("OMNI_GLOSSARY_DATA", gl_en, comment="glossary_data.js (EN)")
        if _CJK_STRIP_RE.search(js_en):
            errors.append("EN glossary_data.js contains stray CJK characters")

    # Optional architectures gallery SSOT check (activated as soon as schema/architectures_ssot.json lands)
    arch_ssot_path = root / "schema" / "architectures_ssot.json"
    if arch_ssot_path.is_file():
        arch_bundles: dict[str, dict[str, Any]] = {}
        for arch_lang in ("zh", "en"):
            try:
                arch_payload = parse_architectures_bundle_data(root=root, lang=arch_lang)
            except Exception as exc:
                errors.append(f"failed to compile architectures bundle ({arch_lang}): {exc}")
                continue
            arch_bundles[arch_lang] = arch_payload
            bundle_label = f"architectures_data.js ({arch_lang.upper()})"
            for leak in _scan_raw_md(arch_payload, bundle_label)[:10]:
                errors.append(f"raw markdown leak in {leak}")
            js_arch = serialize_window_bundle(
                "OMNI_ARCHITECTURES_DATA",
                arch_payload,
                comment=bundle_label,
            )
            if "</script" in js_arch.lower() or "<script" in js_arch.lower():
                errors.append(f"{bundle_label} contains unescaped <script> tag")
            if "\u2028" in js_arch or "\u2029" in js_arch:
                errors.append(f"{bundle_label} contains raw line/paragraph separator")
            if arch_lang == "en" and _CJK_STRIP_RE.search(js_arch):
                errors.append("EN architectures_data.js contains stray CJK characters")
            expected_prefix = "../figures_en/" if arch_lang == "en" else "../figures/"
            spec_ids = {
                str(sp.get("id") or "").strip()
                for sp in (arch_payload.get("config_specimens") or [])
                if isinstance(sp, dict) and str(sp.get("id") or "").strip()
            }
            config_linked_exhibits = 0
            for ex in arch_payload.get("exhibits") or []:
                asset_val = str(ex.get("asset") or "")
                if asset_val and not asset_val.startswith(expected_prefix):
                    errors.append(
                        f"{bundle_label} exhibit {ex.get('id')!r} asset {asset_val!r} "
                        f"does not start with {expected_prefix!r}"
                    )
                cid = str(ex.get("config_id") or "").strip()
                if cid:
                    if cid not in spec_ids:
                        errors.append(
                            f"{bundle_label} exhibit {ex.get('id')!r} references unknown config_id {cid!r}"
                        )
                    else:
                        config_linked_exhibits += 1
            if spec_ids and config_linked_exhibits == 0:
                errors.append(f"{bundle_label} has 0 exhibits linked to config_specimens")
            for pf in arch_payload.get("paper_figures") or []:
                pf_asset = str(pf.get("asset") or "")
                if not pf_asset.startswith("../figures/papers/"):
                    errors.append(
                        f"{bundle_label} paper_figure {pf.get('id')!r} missing valid ../figures/papers/ asset: {pf_asset!r}"
                    )
                else:
                    pf_disk = root / pf_asset[len("../"):]
                    if not pf_disk.is_file():
                        errors.append(
                            f"{bundle_label} paper_figure {pf.get('id')!r} asset missing on disk: {pf_disk}"
                        )
                if not str(pf.get("chapter_href") or "").strip():
                    errors.append(
                        f"{bundle_label} paper_figure {pf.get('id')!r} missing chapter_href"
                    )
                if not str(pf.get("volume") or "").strip():
                    errors.append(
                        f"{bundle_label} paper_figure {pf.get('id')!r} missing volume"
                    )
        if "zh" in arch_bundles and "en" in arch_bundles:
            zh_n = arch_bundles["zh"]["counts"]["exhibits"]
            en_n = arch_bundles["en"]["counts"]["exhibits"]
            if zh_n != en_n:
                errors.append(
                    f"EN/ZH architectures exhibit count mismatch: EN={en_n} vs ZH={zh_n}"
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compile in memory and validate all bundles")
    parser.add_argument("--out-dir", type=Path, help="Output directory for generated *_data.js files")
    args = parser.parse_args()

    if args.check:
        errs = check_data_bundles(root=ROOT)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        manifest = json.loads((ROOT / "scripts" / "book_manifest.json").read_text(encoding="utf-8"))
        gl = parse_glossary_bundle_data(manifest, root=ROOT)
        eco = parse_ecosystem_bundle_data(manifest, root=ROOT)
        labs = parse_labs_bundle_data(manifest, root=ROOT)
        arch = parse_architectures_bundle_data(root=ROOT, lang="zh")
        ds_counts = (eco.get("datasets_benchmarks") or {}).get("counts") or {}
        print(
            f"[OK] site_data_bundle check passed (cutoff={eco['cutoff_date']}): "
            f"glossary={gl['counts']['terms']} terms + {gl['counts']['symbols']} symbols + {gl['counts']['collisions']} collisions; "
            f"ecosystem={eco['counts']['repos']} repos + {eco['counts']['sota_matrices']} matrices ({eco['counts']['sota_rows']} rows) + "
            f"{eco['counts']['license_gotchas']} licenses + {eco['counts']['regulations']} regulations + "
            f"{eco['counts']['extended_catalog']} extended models + "
            f"{eco['counts']['datasets_benchmarks']} datasets/benchmarks "
            f"({ds_counts.get('corpora_active', 0)} corpora + {ds_counts.get('benchmarks_active', 0)} benchmarks, "
            f"{ds_counts.get('tombstone_count', 0)} tombstone) + "
            f"{eco['counts']['api_lifecycle']} API notices; "
            f"labs={labs['count']} labs (all non-empty); "
            f"architectures={arch['counts']['exhibits']} exhibits ({arch['counts']['categories']} categories)"
        )
        return 0

    out_dir = args.out_dir or (ROOT / "site" / "assets")
    res = build_data_bundles(out_dir, root=ROOT)
    for key, fname in (
        ("glossary", "glossary_data.js"),
        ("ecosystem", "ecosystem_data.js"),
        ("labs", "labs_data.js"),
        ("architectures", "architectures_data.js"),
    ):
        if key not in res:
            continue
        sz = (out_dir / fname).stat().st_size
        print(f"Wrote {out_dir / fname} ({sz:,} bytes, sha={res[key]['bundle_sha256'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
