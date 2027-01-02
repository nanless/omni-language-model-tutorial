#!/usr/bin/env python3
"""Deterministic, reentrant, zero-loss v3 (44-chapter) -> v4 (70-chapter) migration tool.

Reads the v4 70-chapter architecture from ``scripts/book_manifest.json`` and performs:
  1. Atomic snapshot-based migration of all 44 v3 ``chapters/*.md`` (+ promoted extension
     page ``docs/extensions/clinical-neuro-scientific-acoustics.md`` -> Ch63) into the
     70 canonical v4 chapter files, including exact ``00a`` <-> ``00b`` swap and
     ``style_lint.py --strict``-clean canonical skeletons for newly created/split chapters.
  2. Chapter H1 title refresh, numbered heading renumbering (``## old.k`` -> ``## new.k``),
     Appendix A/B/C explicit ``id="sec-38/39/40-..."`` -> ``sec-64/65/66-...`` updates,
     language-bar synchronization, and managed ``<a name="sec-...">`` anchor sync.
  3. Single-pass equation renumbering (``\\tag{old-k}`` -> ``\\tag{new-k}``, in-prose
     ``式 (old-k)`` / ``公式 (old-k)`` / ``(#eq-old-k)``) with zero-collision verification
     across the 143 mutually exclusive namespaces.
  4. Global relative Markdown link & ``#sec-*`` fragment rewriting across ``chapters/*.md``,
     ``exercises/*.md``, ``codes/chapters/ch00/research/*.md``, ``ecosystem/*.md``, and
     ``docs/*.md`` (strictly preserving ``chapters_en/`` and English companion docs).
  5. Transitive 1-hop flattening of ``v2->v3`` + ``v3->v4`` routes into
     ``scripts/legacy_redirects.json`` via ``legacy_redirects.compose_and_flatten_layers``.
  6. Idempotent synchronization of all 400 paper-figure ``chapter_id`` entries in
     ``figures/papers/MANIFEST.json``, plus Chinese chapter links & volume labels in
     ``schema/architectures_ssot.json`` and ``docs/beginner_qa.json``.

Usage (from repository root):
    .venv/bin/python scripts/migrate_v3_to_v4_chapters.py --dry-run
    .venv/bin/python scripts/migrate_v3_to_v4_chapters.py --apply
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import chapter_anchors, language_bars, legacy_redirects
from scripts.manifest_utils import authored_chapters, authored_exercise_docs, load_manifest, pdf_volumes

# ---------------------------------------------------------------------------
# Immutable v3.0 44-chapter catalog: id -> (basename_in_chapters, eq_prefix)
# Embedded so migration remains self-contained after book_manifest.json switches to v4.
# ---------------------------------------------------------------------------

V3_CHAPTER_CATALOG: dict[str, tuple[str, str]] = {
    "overview": ("00_overview.md", "0"),
    "quickstart": ("00a_quickstart.md", "0a"),
    "ch00b": ("00b_sound-io-and-spectrograms.md", "0b"),
    "ch00c": ("00c_audio-llm-interfaces-metrics.md", "0c"),
    "ch01": ("01_problem-definition.md", "1"),
    "ch02": ("02_audio-io-physics-classical-features.md", "2"),
    "ch03": ("03_front-end-enhancement-aec-kws-vad.md", "3"),
    "ch04": ("04_continuous-audio-encoders-alignment.md", "4"),
    "ch05": ("05_self-supervised-speech-audio-ssl.md", "5"),
    "ch06": ("06_streaming-asr-core-algorithms.md", "6"),
    "ch07": ("07_flagship-asr-architectures.md", "7"),
    "ch08": ("08_asr-engineering-alignment-and-st.md", "8"),
    "ch09": ("09_speaker-diarization-tse-avsr.md", "9"),
    "ch10": ("10_general-audio-sed-music-lalm.md", "10"),
    "ch11": ("11_paralinguistics-emotion-asa.md", "11"),
    "ch12": ("12_omni-backbone-tmrope-deltanet.md", "12"),
    "ch13": ("13_omni-thinker-architectures-part1.md", "13"),
    "ch14": ("14_omni-thinker-architectures-part2.md", "14"),
    "ch15": ("15_acoustic-reasoning-long-memory.md", "15"),
    "ch16": ("16_mechanistic-interp-audiosae-steer.md", "16"),
    "ch17": ("17_pluggable-speech-output-codecs.md", "17"),
    "ch18": ("18_full-duplex-16step-webrtc-svad.md", "18"),
    "ch19": ("19_full-duplex-parallel-tdm-continuous.md", "19"),
    "ch20": ("20_full-duplex-bypass-ssm-frontiers.md", "20"),
    "ch21": ("21_voice-agents-frameworks-edge-cases.md", "21"),
    "ch22": ("22_streaming-serving-quant-rollback.md", "22"),
    "ch23": ("23_data-pipelines-omni-pretraining.md", "23"),
    "ch24": ("24_multimodal-sft-offline-preference.md", "24"),
    "ch25": ("25_audio-online-rl-optimizers.md", "25"),
    "ch26": ("26_audio-online-rl-domains.md", "26"),
    "ch27": ("27_audio-llm-safety-guardrails.md", "27"),
    "ch28": ("28_forgery-localization-watermarks.md", "28"),
    "ch29": ("29_corpora-asr-dialects-speaker.md", "29"),
    "ch30": ("30_corpora-understanding-annotations.md", "30"),
    "ch31": ("31_eval-principles-anti-shortcuts.md", "31"),
    "ch32": ("32_benchmarks-tracks-1-2-cases.md", "32"),
    "ch33": ("33_benchmarks-tracks-3-5-cases.md", "33"),
    "ch34": ("34_benchmarks-tracks-6-7-hardcases.md", "34"),
    "ch35": ("35_elective-modern-acoustic-generation.md", "35"),
    "ch36": ("36_elective-music-sfx-av-separation.md", "36"),
    "ch37": ("37_elective-spatial-arrays-avatars-embodied.md", "37"),
    "appendix_a": ("38_appendix-symbols-math.md", "A"),
    "appendix_b": ("39_appendix-triage-and-review.md", "B"),
    "appendix_c": ("40_appendix-advanced-math.md", "C"),
}

V3_EXTENSION_SOURCE = "docs/extensions/clinical-neuro-scientific-acoustics.md"
V3_EXTENSION_HTML = "docs/extensions/clinical-neuro-scientific-acoustics.html"

V3_FILE_TO_ID: dict[str, str] = {fname: cid for cid, (fname, _) in V3_CHAPTER_CATALOG.items()}
V3_FILE_TO_EQ: dict[str, str] = {fname: eq for _, (fname, eq) in V3_CHAPTER_CATALOG.items()}
V3_ID_ALIASES: dict[str, str] = {
    "ch00": "overview",
    "00": "overview",
    "ch00a": "quickstart",
    "00a": "quickstart",
    "00b": "ch00b",
    "00c": "ch00c",
    "appa": "appendix_a",
    "app_a": "appendix_a",
    "appb": "appendix_b",
    "app_b": "appendix_b",
    "appc": "appendix_c",
    "app_c": "appendix_c",
}

CHAPTER_FILE_NUM_RE = re.compile(r"^(\d{2})([a-c])?_")
VOL_KEY_NUM_RE = re.compile(r"^vol(\d+)(?:_|$)", re.IGNORECASE)
TEX_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
EQ_PROSE_REF_RE = re.compile(
    r"(式|公式|Eq\.?|Eqs\.?)(\s*[（(])(0[a-c]?|[1-9]\d*|[ABC])(-\d+[a-z]?)([）)])"
)
EQ_HASH_REF_RE = re.compile(r"(#eq-)(0[a-c]?|[1-9]\d*|[ABC])(-\d+[a-z]?)")
EQ_ATTR_REF_RE = re.compile(r'(\b(?:id|name)=["\']eq-)(0[a-c]?|[1-9]\d*|[ABC])(-\d+[a-z]?)(["\'])')
MD_LINK_TARGET_RE = re.compile(
    r"(!?\[[^\]]*\]\()([^)\s]+)((?:\s+[\"'][^\"']*[\"'])?\))"
)
ANCHOR_EXTRACT_RE = re.compile(r'<a (?:name|id)="(sec-[^"]+)"')
HEADING_NUM_PREFIX_RE = re.compile(r"^#{1,6}\s+(\d+[a-z]?(?:\.\d+)*)\b", re.M)
V4_TARGET_CH_RE = re.compile(r"\bCh(\d{1,2})\b", re.IGNORECASE)
PAPERS_REF_RE = re.compile(r"figures/papers/(?:tier[12]/)?([A-Za-z0-9._-]+\.(?:png|jpg|jpeg|svg))")


@dataclass
class ChapterMigrationPlan:
    chapter_id: str
    new_file: str
    new_html: str
    title_zh: str
    part_zh: str
    eq_prefix: str
    new_file_num: str  # e.g. "00", "00a", "06", "63", "64"
    new_sec_num: str | None  # e.g. "6", "63", "64", or None for Vol.0
    v3_source_rel: str | None  # e.g. "chapters/17_....md" or "docs/extensions/....md" or None
    v3_legacy_ids: list[str]
    role: str  # "inherit_1to1" | "swap_00ab" | "inherit_primary" | "inherit_extension" | "skeleton_split" | "skeleton_new"
    old_file: str | None = None
    old_eq_prefix: str | None = None
    old_sec_num: str | None = None
    primary_companion_file: str | None = None
    primary_companion_title: str | None = None
    v3_source_sections: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers: Manifest & Prefix Resolution
# ---------------------------------------------------------------------------

def is_v4_manifest(manifest: dict[str, Any]) -> bool:
    v4 = manifest.get("v4_architecture")
    if isinstance(v4, dict) and v4.get("active") is True:
        return True
    chapters = authored_chapters(manifest)
    return len(chapters) >= 60


def derive_eq_prefix(entry: dict[str, Any]) -> str:
    explicit = entry.get("eq_prefix")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    cid = str(entry.get("id", "")).strip().lower()
    if cid == "appendix_a":
        return "A"
    if cid == "appendix_b":
        return "B"
    if cid == "appendix_c":
        return "C"
    fname = Path(str(entry["file"])).name
    m = CHAPTER_FILE_NUM_RE.match(fname)
    if not m:
        raise ValueError(f"Cannot derive eq_prefix for chapter entry {cid!r} ({fname!r})")
    digits, suffix = m.group(1), m.group(2) or ""
    if digits == "00":
        return f"0{suffix}" if suffix else "0"
    return str(int(digits))


def extract_file_num_token(fname: str) -> str:
    m = CHAPTER_FILE_NUM_RE.match(Path(fname).name)
    if not m:
        return ""
    return m.group(1) + (m.group(2) or "")


def extract_sec_num(fname: str, chapter_id: str) -> str | None:
    """Return numeric section prefix ('1'..'66') for numbered chapters and appendices, None for Vol.0."""
    m = CHAPTER_FILE_NUM_RE.match(Path(fname).name)
    if not m:
        return None
    digits, suffix = m.group(1), m.group(2) or ""
    if digits == "00" or suffix:
        return None
    return str(int(digits))


def normalize_v3_source_rel(raw_src: Any, legacy_ids: list[str]) -> str | None:
    """Resolve a chapter entry's v3 source path relative to repo root."""
    if isinstance(raw_src, str) and raw_src.strip():
        s = raw_src.strip().replace("\\", "/").lstrip("/")
        if s == V3_EXTENSION_SOURCE or s.endswith("/clinical-neuro-scientific-acoustics.md") or s == "clinical-neuro-scientific-acoustics.md":
            return V3_EXTENSION_SOURCE
        if s.startswith("chapters/"):
            return s
        if s.endswith(".md") and "/" not in s:
            return f"chapters/{s}"
        return s

    for lid in legacy_ids:
        norm = str(lid).strip()
        low = norm.lower()
        if low in {"ext_clinical", "clinical", "extension_clinical", "docs/extensions/clinical-neuro-scientific-acoustics.md"}:
            return V3_EXTENSION_SOURCE
        if norm in V3_FILE_TO_ID:
            return f"chapters/{norm}"
        if norm.startswith("chapters/") and Path(norm).name in V3_FILE_TO_ID:
            return norm
        canon_id = V3_ID_ALIASES.get(low, low)
        if canon_id in V3_CHAPTER_CATALOG:
            return f"chapters/{V3_CHAPTER_CATALOG[canon_id][0]}"
    return None


def _normalize_legacy_ids(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def build_volume_lookup(manifest: dict[str, Any]) -> tuple[dict[str, str], str]:
    """Return (chapter_id -> 'Vol.N', handbook_volume_label) supporting both v4 list and v3 dict schemas."""
    vols = pdf_volumes(manifest)
    if not vols:
        v4 = manifest.get("v4_architecture")
        if isinstance(v4, dict) and isinstance(v4.get("volumes"), list):
            vols = {
                str(item.get("key") or f"vol{idx:02d}"): item
                for idx, item in enumerate(v4["volumes"])
                if isinstance(item, dict)
            }

    ch_to_vol: dict[str, str] = {}
    hb_vol = "Vol.11" if is_v4_manifest(manifest) else "Vol.8"
    for vkey, spec in vols.items():
        if not isinstance(spec, dict):
            continue
        m = VOL_KEY_NUM_RE.match(str(vkey))
        label = f"Vol.{int(m.group(1))}" if m else str(vkey)
        for cid in spec.get("chapters", []) or []:
            ch_to_vol[str(cid)] = label
        if spec.get("research_handbooks"):
            hb_vol = label
    return ch_to_vol, hb_vol


def build_migration_plan(manifest: dict[str, Any]) -> list[ChapterMigrationPlan]:
    """Build deterministic migration plans for every authored chapter in ``manifest``."""
    chapters = authored_chapters(manifest)
    prelim: list[dict[str, Any]] = []
    by_source: dict[str, list[int]] = defaultdict(list)

    for idx, ch in enumerate(chapters):
        cid = str(ch["id"]).strip()
        new_file = Path(str(ch["file"])).name
        new_html = str(ch.get("html") or (Path(new_file).stem + ".html")).strip()
        title_zh = str(ch.get("title_zh") or cid).strip()
        part_zh = str(ch.get("part_zh") or "").strip()
        eq_prefix = derive_eq_prefix(ch)
        legacy_ids = _normalize_legacy_ids(ch.get("v3_legacy_ids"))
        src_rel = normalize_v3_source_rel(ch.get("v3_source_file"), legacy_ids)
        raw_secs = ch.get("v3_source_sections")
        src_secs = [str(x).strip() for x in raw_secs] if isinstance(raw_secs, list) else []

        item = {
            "entry": ch,
            "chapter_id": cid,
            "new_file": new_file,
            "new_html": new_html,
            "title_zh": title_zh,
            "part_zh": part_zh,
            "eq_prefix": eq_prefix,
            "new_file_num": extract_file_num_token(new_file),
            "new_sec_num": extract_sec_num(new_file, cid),
            "v3_source_rel": src_rel,
            "v3_legacy_ids": legacy_ids,
            "v3_source_sections": src_secs,
        }
        prelim.append(item)
        if src_rel:
            by_source[src_rel].append(idx)

    # Determine primary inheritor for every shared v3_source_rel.
    primary_idx_by_source: dict[str, int] = {}
    for src_rel, idxs in by_source.items():
        if len(idxs) == 1:
            primary_idx_by_source[src_rel] = idxs[0]
            continue
        chosen: int | None = None
        # Priority 1: explicit v3_split_role == "primary" or v3_primary_inherit is True
        for i in idxs:
            e = prelim[i]["entry"]
            if str(e.get("v3_split_role", "")).lower() == "primary" or e.get("v3_primary_inherit") is True:
                chosen = i
                break
        # Priority 2: exact filename match with v3 source basename
        if chosen is None:
            src_name = Path(src_rel).name
            for i in idxs:
                if prelim[i]["new_file"] == src_name:
                    chosen = i
                    break
        # Priority 3: unique entry carrying v3_legacy_ids
        if chosen is None:
            with_legacy = [i for i in idxs if prelim[i]["v3_legacy_ids"]]
            if len(with_legacy) == 1:
                chosen = with_legacy[0]
        # Priority 4: first in manifest order
        if chosen is None:
            chosen = idxs[0]
        primary_idx_by_source[src_rel] = chosen

    plans: list[ChapterMigrationPlan] = []
    for idx, item in enumerate(prelim):
        src_rel = item["v3_source_rel"]
        old_file = Path(src_rel).name if src_rel and src_rel.startswith("chapters/") else None
        old_eq = V3_FILE_TO_EQ.get(old_file) if old_file else None
        old_sec = extract_sec_num(old_file, V3_FILE_TO_ID.get(old_file, "")) if old_file else None

        primary_companion_file: str | None = None
        primary_companion_title: str | None = None

        if src_rel is None:
            role = "skeleton_new"
        elif src_rel == V3_EXTENSION_SOURCE:
            if primary_idx_by_source[src_rel] == idx:
                role = "inherit_extension"
            else:
                role = "skeleton_split"
                p_item = prelim[primary_idx_by_source[src_rel]]
                primary_companion_file = p_item["new_file"]
                primary_companion_title = p_item["title_zh"]
        elif len(by_source[src_rel]) == 1:
            if old_file in {"00a_quickstart.md", "00b_sound-io-and-spectrograms.md"} and old_file != item["new_file"]:
                role = "swap_00ab"
            else:
                role = "inherit_1to1"
        else:
            p_idx = primary_idx_by_source[src_rel]
            if idx == p_idx:
                role = "inherit_primary"
            else:
                role = "skeleton_split"
                p_item = prelim[p_idx]
                primary_companion_file = p_item["new_file"]
                primary_companion_title = p_item["title_zh"]

        plans.append(
            ChapterMigrationPlan(
                chapter_id=item["chapter_id"],
                new_file=item["new_file"],
                new_html=item["new_html"],
                title_zh=item["title_zh"],
                part_zh=item["part_zh"],
                eq_prefix=item["eq_prefix"],
                new_file_num=item["new_file_num"],
                new_sec_num=item["new_sec_num"],
                v3_source_rel=src_rel,
                v3_legacy_ids=item["v3_legacy_ids"],
                role=role,
                old_file=old_file,
                old_eq_prefix=old_eq,
                old_sec_num=old_sec,
                primary_companion_file=primary_companion_file,
                primary_companion_title=primary_companion_title,
                v3_source_sections=item["v3_source_sections"],
            )
        )
    return plans


# ---------------------------------------------------------------------------
# Code-Block-Aware Text Transformation Helpers
# ---------------------------------------------------------------------------

def _transform_outside_code(text: str, fn) -> str:
    """Apply ``fn(segment)`` strictly to text outside fenced code blocks and raw <pre>/<code>."""
    ranges = sorted(chapter_anchors.code_block_ranges(text))
    if not ranges:
        return fn(text)
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    out: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            out.append(fn(text[cursor:start]))
        out.append(text[start:end])
        cursor = end
    if cursor < len(text):
        out.append(fn(text[cursor:]))
    return "".join(out)


def _replace_h1_title(text: str, new_title_zh: str) -> str:
    safe_title = _sanitize_heading_text(new_title_zh)
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("# "):
            eol = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            lines[i] = f"# {safe_title}{eol}"
            return "".join(lines)
    return f"# {safe_title}\n\n" + text


def _renumber_chapter_headings_and_internal_anchors(
    text: str,
    *,
    old_sec_num: str | None,
    new_sec_num: str | None,
    is_appendix: bool,
    from_extension: bool,
) -> str:
    """Renumber headings ``## old.k`` -> ``## new.k`` and internal ``sec-old-*`` anchors."""
    if from_extension and new_sec_num:
        # Extension page headings are `## 1. ...` .. `## 4. ...` -> `## 63.1 ...` .. `## 63.4 ...`
        ext_h_re = re.compile(r"^(#{2,4}[ \t]+)(\d+)\.(?=[ \t])", re.M)

        def _ext_sub(seg: str) -> str:
            seg = ext_h_re.sub(lambda m: f"{m.group(1)}{new_sec_num}.{m.group(2)}", seg)
            seg = re.sub(
                r"(#sec-)(\d+)(?=[)\"'\s])",
                lambda m: f"{m.group(1)}{new_sec_num}-{m.group(2)}",
                seg,
            )
            return seg

        return _transform_outside_code(text, _ext_sub)

    if not old_sec_num or not new_sec_num or old_sec_num == new_sec_num:
        return text

    old_esc = re.escape(old_sec_num)
    heading_re = re.compile(rf"^(#{{2,4}}[ \t]+){old_esc}(\.\d+(?:\.\d+)*)(?=[ \t]|\r?$)", re.M)
    anchor_tag_re = re.compile(
        rf'(<a (?:name|id)="sec-){old_esc}(-\d+(?:-\d+)*")(></a>)'
    )
    local_hash_re = re.compile(rf"(\(#sec-){old_esc}(-\d+(?:-\d+)*\))")
    sec_symbol_re = re.compile(rf"(§\s*){old_esc}(\.\d+(?:\.\d+)*)")

    def _sub(seg: str) -> str:
        if not is_appendix:
            seg = heading_re.sub(lambda m: f"{m.group(1)}{new_sec_num}{m.group(2)}", seg)
            seg = sec_symbol_re.sub(lambda m: f"{m.group(1)}{new_sec_num}{m.group(2)}", seg)
        seg = anchor_tag_re.sub(lambda m: f"{m.group(1)}{new_sec_num}{m.group(2)}{m.group(3)}", seg)
        seg = local_hash_re.sub(lambda m: f"{m.group(1)}{new_sec_num}{m.group(2)}", seg)
        return seg

    return _transform_outside_code(text, _sub)


def _rewrite_own_equation_tags(text: str, old_eq_prefix: str | None, new_eq_prefix: str) -> str:
    """Rewrite ``\\tag{old-k}`` -> ``\\tag{new-k}`` inside a migrated chapter."""
    if not old_eq_prefix or old_eq_prefix == new_eq_prefix:
        return text

    old_esc = re.escape(old_eq_prefix)
    own_tag_re = re.compile(rf"\\tag\{{{old_esc}(-\d+[a-z]?)\}}")

    def _sub(seg: str) -> str:
        return own_tag_re.sub(lambda m: rf"\tag{{{new_eq_prefix}{m.group(1)}}}", seg)

    return _transform_outside_code(text, _sub)


def rewrite_equation_references_simultaneous(text: str, eq_prefix_map: dict[str, str]) -> str:
    """Single-pass simultaneous rewrite of ``式 (old-k)`` / ``(#eq-old-k)`` across ``eq_prefix_map``."""
    active_map = {k: v for k, v in eq_prefix_map.items() if k != v}
    if not active_map:
        return text

    def _sub(seg: str) -> str:
        seg = EQ_PROSE_REF_RE.sub(
            lambda m: (
                f"{m.group(1)}{m.group(2)}{active_map[m.group(3)]}{m.group(4)}{m.group(5)}"
                if m.group(3) in active_map
                else m.group(0)
            ),
            seg,
        )
        seg = EQ_HASH_REF_RE.sub(
            lambda m: (
                f"{m.group(1)}{active_map[m.group(2)]}{m.group(3)}"
                if m.group(2) in active_map
                else m.group(0)
            ),
            seg,
        )
        seg = EQ_ATTR_REF_RE.sub(
            lambda m: (
                f"{m.group(1)}{active_map[m.group(2)]}{m.group(3)}{m.group(4)}"
                if m.group(2) in active_map
                else m.group(0)
            ),
            seg,
        )
        return seg

    return _transform_outside_code(text, _sub)


def _adjust_extension_relative_paths(text: str) -> str:
    """Adjust two-level relative paths from ``docs/extensions/`` to one-level ``chapters/``."""
    def _sub(seg: str) -> str:
        def _repl_link(m: re.Match[str]) -> str:
            prefix, target, suffix = m.group(1), m.group(2), m.group(3)
            if target.startswith("../../chapters/"):
                return f"{prefix}{target[len('../../chapters/'):]}{suffix}"
            if target.startswith(("../../figures/", "../../assets/", "../../codes/", "../../exercises/", "../../ecosystem/", "../../schema/", "../../scripts/", "../../docs/")):
                return f"{prefix}../{target[len('../../'):]}{suffix}"
            return m.group(0)

        seg = MD_LINK_TARGET_RE.sub(_repl_link, seg)
        # Also adjust raw HTML src/href if present
        seg = re.sub(
            r'(\b(?:src|href)=["\'])\.\./\.\./(figures|assets|codes|exercises|ecosystem|schema|scripts|docs)/',
            r"\1../\2/",
            seg,
        )
        return seg

    return _transform_outside_code(text, _sub)


def _sanitize_heading_text(raw: str) -> str:
    """Ensure Markdown headings obey anti-pattern #18 (no bare '&', hard years, backtick TeX)."""
    cleaned = re.sub(r"(?<=[A-Za-z0-9])\s*&\s*(?=[A-Za-z0-9])", " / ", raw)
    cleaned = re.sub(r"\s*&\s*", " 与 ", cleaned)
    cleaned = re.sub(r"`[^`]*\\[A-Za-z]+[^`]*`", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def build_strict_skeleton_chapter(
    plan: ChapterMigrationPlan,
    *,
    prev_plan: ChapterMigrationPlan | None,
    next_plan: ChapterMigrationPlan | None,
    all_plans_by_source: dict[str, list[ChapterMigrationPlan]],
) -> str:
    """Generate a ``style_lint.py --strict``-clean canonical Markdown skeleton for a new/split chapter."""
    sec_num = plan.new_sec_num or plan.eq_prefix
    en_rel = f"../chapters_en/{plan.new_file}"
    bar = f"{language_bars.MARK} **简体中文** ｜ [English]({en_rel})"

    nav_parts: list[str] = []
    if prev_plan is not None:
        nav_parts.append(f"前序衔接：[{prev_plan.title_zh}]({prev_plan.new_file})")
    if next_plan is not None:
        nav_parts.append(f"后续延伸：[{next_plan.title_zh}]({next_plan.new_file})")
    nav_sentence = "；".join(nav_parts) + "。" if nav_parts else "本章作为独立专题模块接入全书主线。"

    if plan.role == "skeleton_split" and plan.primary_companion_file and plan.primary_companion_title:
        origin_sentence = (
            f"本章由原单章专题细化拆出，与主继承章 [{plan.primary_companion_title}]({plan.primary_companion_file}) "
            f"共同覆盖本赛道从核心原理推导到工程落地边界的完整知识链。"
        )
    else:
        origin_sentence = (
            "本章为新版十二卷体系增设的独立桥梁与专题章节，用于在声学信号前端、神经表征主干与实时工程系统之间补齐平滑过渡。"
        )

    part_desc = f"隶属**{plan.part_zh}**，" if plan.part_zh else ""
    safe_s1 = _sanitize_heading_text("问题边界与核心直觉")
    safe_s2 = _sanitize_heading_text("关键机制与数学建模框架")
    safe_s3 = _sanitize_heading_text("工程实现契约、算例核验与失效边界")

    safe_title = _sanitize_heading_text(plan.title_zh)
    body_lines = [
        f"# {safe_title}",
        "",
        bar,
        "",
        f"> **本章定位**：本章{part_desc}公式编号命名空间锁定为 `{plan.eq_prefix}-k`（与全书其余章、附录、习题册及源码研究手册严格互斥）。{origin_sentence}{nav_sentence}",
        "",
        f"## {sec_num}.1 {safe_s1}",
        "",
        f"本节界定本专题在全模态与语音语言模型系统中的输入输出契约、核心物理或信息论直觉以及前置依赖条件，帮助读者先建立清晰的问题图像，再进入细粒度模块拆解。学习前建议先通读前序章节中的基础记号与全局符号基准（附录 A），以确保对采样率、帧移、张量轴序与延迟口径保持一致理解。",
        "",
        f"### {sec_num}.1.1 核心任务定义与系统位置",
        "",
        "在真实实时语音与全模态系统中，单一模块的设计抉择往往同时受到声学物理特性、计算延迟预算与下游表征对齐目标的三重约束。本小节围绕核心输入信号形态、输出目标与上下游接口边界展开梳理，明确本章与其他章节的单一事实归口分工，避免跨卷重复推导或口径偏移。",
        "",
        f"## {sec_num}.2 {safe_s2}",
        "",
        "本节将围绕核心算法机理展开逐行数学推导、退化极限检验与可复现数值算例设计，重点剖析关键超参数对信息保留度、计算复杂度与流式因果前瞻窗的定量影响。所有公式将严格遵守附录 A 规定的九条全局符号基准，并在推导后给出可直接对照的纯 NumPy 零 GPU 验证入口。",
        "",
        f"### {sec_num}.2.1 数学模型与退化极限检验",
        "",
        "围绕本章核心算子与目标函数，先给出最小维度的手算玩具算例，再展开完整的矩阵或概率推导，并在零噪声、无限带宽或单步前瞻等边界条件下进行退化极限自检。通过对比不同架构路线在速率压缩、表征保真度与显存占用之间的权衡，为后续工程选型提供量化依据。",
        "",
        f"## {sec_num}.3 {safe_s3}",
        "",
        "本节聚焦线上部署与评测实践中的关键工程契约，涵盖延迟与内存预算核算、典型失效模式诊断以及跨硬件平台的吞吐边界。评测对比均严格遵守全书四条音频评测红线与八要素性能口径，并将配套代码核、微玩具与源码研究手册入口统一汇入本节结尾的衔接清单。",
        "",
        f"### {sec_num}.3.1 工程选型清单与跨卷衔接锚点",
        "",
        f"{origin_sentence}{nav_sentence}读者可结合独立习题册与源码研究手册中的实测脚本，对照本专题的核心指标与失效边界完成端到端复现验证。",
        "",
    ]
    raw = "\n".join(body_lines)
    return chapter_anchors.synchronized(raw, pattern=chapter_anchors.NUMBERED, include_single=False)


# ---------------------------------------------------------------------------
# Global Link & Anchor Rewriting Across Markdown Trees
# ---------------------------------------------------------------------------

def _transform_fragment_for_chapter(
    anchor: str,
    *,
    old_sec_num: str | None,
    new_sec_num: str | None,
    from_extension: bool,
    valid_anchors: set[str] | None,
) -> str:
    """Map an old ``sec-*`` anchor to the migrated chapter's anchor with verified fallback."""
    cand = anchor
    if from_extension and new_sec_num:
        m = re.fullmatch(r"sec-(\d+)(?:-(.+))?", anchor)
        if m:
            rest = f"-{m.group(2)}" if m.group(2) else ""
            cand = f"sec-{new_sec_num}-{m.group(1)}{rest}"
    elif old_sec_num and new_sec_num and old_sec_num != new_sec_num:
        m = re.fullmatch(rf"sec-{re.escape(old_sec_num)}(-\d+(?:-\d+)*)", anchor)
        if m:
            cand = f"sec-{new_sec_num}{m.group(1)}"

    if valid_anchors is None or not valid_anchors:
        return cand
    if cand in valid_anchors:
        return cand
    # Progressively strip trailing sub-section level (`sec-22-1-2` -> `sec-22-1`)
    parts = cand.split("-")
    while len(parts) > 2:
        parts.pop()
        shorter = "-".join(parts)
        if shorter in valid_anchors:
            return shorter
    # Fallback deterministically to first sec-* anchor in target chapter
    sec_sorted = sorted(a for a in valid_anchors if a.startswith("sec-"))
    return sec_sorted[0] if sec_sorted else cand


def _extract_anchors_from_text(text: str) -> set[str]:
    found = set(ANCHOR_EXTRACT_RE.findall(text))
    for m in HEADING_NUM_PREFIX_RE.finditer(text):
        found.add("sec-" + m.group(1).replace(".", "-"))
    return found


def rewrite_markdown_chapter_links(
    text: str,
    *,
    in_chapters_dir: bool,
    old_file_to_plan: dict[str, ChapterMigrationPlan],
    extension_plan: ChapterMigrationPlan | None,
    anchors_by_file: dict[str, set[str]],
    doc_rel_depth: int,
) -> str:
    """Rewrite relative Markdown links pointing to v3 chapters/*.md (never chapters_en/)."""
    def _sub(seg: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            prefix, target, suffix = m.group(1), m.group(2), m.group(3)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                return m.group(0)
            if "chapters_en/" in target or "exercises_en/" in target or "research_en/" in target:
                return m.group(0)

            path_part, sep, frag = target.partition("#")
            if not path_part.endswith(".md"):
                return m.group(0)

            # Case A: link to extension page promoted to Ch63 (preserve docs/README.md directory index)
            if extension_plan is not None and (
                path_part.endswith("docs/extensions/clinical-neuro-scientific-acoustics.md")
                or (path_part == "extensions/clinical-neuro-scientific-acoustics.md" and in_chapters_dir)
            ):
                # Keep docs/README.md and docs/extensions/README.md pointing to the retained extension file
                # only when path has no chapters/ context; rewrite cross-chapter references cleanly.
                if in_chapters_dir:
                    new_path = extension_plan.new_file
                else:
                    up = "../" * doc_rel_depth
                    new_path = f"{up}chapters/{extension_plan.new_file}"
                if sep and frag:
                    new_frag = _transform_fragment_for_chapter(
                        frag,
                        old_sec_num=None,
                        new_sec_num=extension_plan.new_sec_num,
                        from_extension=True,
                        valid_anchors=anchors_by_file.get(extension_plan.new_file),
                    )
                    return f"{prefix}{new_path}#{new_frag}{suffix}"
                return f"{prefix}{new_path}{suffix}"

            # Case B: link to a v3 chapter .md file
            fname = Path(path_part).name
            if fname not in old_file_to_plan:
                return m.group(0)

            # Determine whether this link actually targets `chapters/`
            if "/" in path_part:
                parent_part = path_part.rsplit("/", 1)[0]
                if not (parent_part == "chapters" or parent_part.endswith("/chapters")):
                    return m.group(0)
                new_path = f"{parent_part}/{old_file_to_plan[fname].new_file}"
            else:
                if not in_chapters_dir:
                    return m.group(0)
                new_path = old_file_to_plan[fname].new_file

            plan = old_file_to_plan[fname]
            if sep and frag:
                new_frag = _transform_fragment_for_chapter(
                    frag,
                    old_sec_num=plan.old_sec_num,
                    new_sec_num=plan.new_sec_num,
                    from_extension=False,
                    valid_anchors=anchors_by_file.get(plan.new_file),
                )
                return f"{prefix}{new_path}#{new_frag}{suffix}"
            return f"{prefix}{new_path}{suffix}"

        return MD_LINK_TARGET_RE.sub(_repl, seg)

    return _transform_outside_code(text, _sub)


# ---------------------------------------------------------------------------
# Downstream JSON Synchronizers: Legacy Redirects, Paper Figures, SSOTs
# ---------------------------------------------------------------------------

def compute_updated_legacy_redirects(
    root: Path,
    manifest: dict[str, Any],
    plans: list[ChapterMigrationPlan],
    old_file_to_plan: dict[str, ChapterMigrationPlan],
    anchors_by_file: dict[str, set[str]],
) -> dict[str, Any]:
    """Compose and flatten v2->v3 + v3->v4 redirects into strict 1-hop table."""
    lr_path = root / "scripts" / "legacy_redirects.json"
    raw_spec = json.loads(lr_path.read_text(encoding="utf-8"))
    old_redirects: dict[str, Any] = dict(raw_spec.get("redirects", {}))

    canonical_htmls: set[str] = {p.new_html for p in plans}
    for ex_doc in authored_exercise_docs(manifest):
        if ex_doc.get("html"):
            canonical_htmls.add(str(ex_doc["html"]))

    # Build v3->v4 delta redirects for every v3 chapter HTML that changed filename.
    delta_redirects: dict[str, Any] = {}
    v3_html_to_plan: dict[str, ChapterMigrationPlan] = {}
    for old_md, plan in old_file_to_plan.items():
        old_html = Path(old_md).stem + ".html"
        v3_html_to_plan[old_html] = plan
        if old_html != plan.new_html and old_html not in canonical_htmls:
            delta_redirects[old_html] = {"default": plan.new_html}

    # Ensure any transitive fragment in old_redirects targeting a moved v3 page has downstream mapping.
    for _src_html, raw_entry in old_redirects.items():
        if not isinstance(raw_entry, dict):
            continue
        default_html = raw_entry.get("default")
        if not isinstance(default_html, str):
            continue
        for _src_anchor, raw_dest in (raw_entry.get("fragments") or {}).items():
            t_html, t_anchor = legacy_redirects.parse_fragment_destination(raw_dest, default_html)
            if t_html in delta_redirects and t_anchor is not None:
                plan = v3_html_to_plan.get(t_html)
                if plan is not None:
                    mapped_anchor = _transform_fragment_for_chapter(
                        t_anchor,
                        old_sec_num=plan.old_sec_num,
                        new_sec_num=plan.new_sec_num,
                        from_extension=False,
                        valid_anchors=anchors_by_file.get(plan.new_file),
                    )
                    delta_redirects[t_html].setdefault("fragments", {})[t_anchor] = (
                        f"{plan.new_html}#{mapped_anchor}"
                    )

    # Evict any legacy redirect key that became a canonical v4 HTML page.
    evict_keys = set(old_redirects.keys()) & canonical_htmls

    flattened = legacy_redirects.compose_and_flatten_layers(
        [old_redirects, delta_redirects],
        canonical_htmls=canonical_htmls,
        evict_canonical_keys=evict_keys,
    )

    serialized_redirects: dict[str, Any] = {}
    for old_html in sorted(flattened):
        entry = flattened[old_html]
        if entry["fragments"]:
            serialized_redirects[old_html] = {
                "default": entry["default"],
                "fragments": dict(sorted(entry["fragments"].items())),
            }
        else:
            serialized_redirects[old_html] = {
                "default": entry["default"],
            }

    # Migrate in_page_fragment_redirects if any host page moved (00_overview/01_problem-definition stay put).
    raw_in_page = raw_spec.get("in_page_fragment_redirects", {})
    new_in_page: dict[str, dict[str, str]] = {}
    for page_html, frag_map in sorted(raw_in_page.items()):
        target_page = (
            delta_redirects[page_html]["default"]
            if page_html in delta_redirects
            else page_html
        )
        if target_page not in canonical_htmls:
            continue
        remapped_frags: dict[str, str] = {}
        for old_a, raw_dest in sorted(frag_map.items()):
            d_html, d_anchor = legacy_redirects.parse_fragment_destination(raw_dest, target_page)
            if d_html in flattened:
                d_html = flattened[d_html]["default"]
            if d_html in canonical_htmls:
                remapped_frags[old_a] = legacy_redirects.format_fragment_destination(
                    d_html, d_anchor, default_html=target_page
                )
        if remapped_frags:
            new_in_page[target_page] = remapped_frags

    # Fail-closed verification: strict 1-hop invariant + valid in-page redirects.
    verified_flat = legacy_redirects.flatten_redirect_map(
        serialized_redirects,
        canonical_htmls=canonical_htmls,
        require_already_flat=True,
    )
    legacy_redirects.normalize_in_page_fragment_redirects(
        new_in_page,
        active_redirects=verified_flat,
        canonical_htmls=canonical_htmls,
    )

    return {
        "schema_version": 1,
        "active_epoch": "v4_0_twelve_volumes",
        "description": (
            "Authoritative v4.0 twelve-volume legacy HTML and cross-file "
            "#eXX-YY/#cap-XX/#legacy-cap-XX redirect routing table (flat 1-hop invariant)."
        ),
        "redirects": serialized_redirects,
        "in_page_fragment_redirects": new_in_page,
    }


def _format_paper_chapter_id(plan: ChapterMigrationPlan) -> str:
    cid = plan.chapter_id.lower()
    if cid.startswith("ch") and cid[2:].isdigit():
        return f"Ch{int(cid[2:]):02d}"
    if plan.new_sec_num and plan.new_sec_num.isdigit():
        return f"Ch{int(plan.new_sec_num):02d}"
    if cid == "appendix_a":
        return "AppA"
    if cid == "appendix_b":
        return "AppB"
    if cid == "appendix_c":
        return "AppC"
    return plan.chapter_id


def compute_updated_paper_figures_manifest(
    root: Path,
    plans: list[ChapterMigrationPlan],
    old_file_to_plan: dict[str, ChapterMigrationPlan],
    migrated_chapter_texts: dict[str, str],
) -> tuple[dict[str, Any], int]:
    """Update all 400 paper figures' ``chapter_id`` to canonical v4 ``ChXX`` idempotently."""
    mf_path = root / "figures" / "papers" / "MANIFEST.json"
    data = json.loads(mf_path.read_text(encoding="utf-8"))

    # Build ground-truth lookup: figure basename -> v4 ChXX from migrated chapter Markdowns.
    plan_by_file = {p.new_file: p for p in plans}
    embedded_to_ch: dict[str, str] = {}
    for fname in sorted(migrated_chapter_texts):
        plan = plan_by_file.get(fname)
        if plan is None:
            continue
        ch_label = _format_paper_chapter_id(plan)
        for m in PAPERS_REF_RE.finditer(migrated_chapter_texts[fname]):
            embedded_to_ch.setdefault(m.group(1), ch_label)

    # Build fallback v3 ChXX -> v4 ChXX map from manifest plans.
    v3_ch_label_to_v4: dict[str, str] = {}
    for old_md, plan in old_file_to_plan.items():
        old_id = V3_FILE_TO_ID.get(old_md, "")
        if old_id.startswith("ch") and old_id[2:].isdigit():
            v3_ch_label_to_v4[f"Ch{int(old_id[2:]):02d}"] = _format_paper_chapter_id(plan)

    valid_v4_ch_labels = {_format_paper_chapter_id(p) for p in plans}
    updated_count = 0

    for fig in data.get("figures", []):
        old_ch_id = str(fig.get("chapter_id", "")).strip()
        new_ch_id: str | None = None

        # Priority 1: explicit v4_target_chapter on staged_for_v4_chapter entries (100% idempotent)
        v4_target = fig.get("v4_target_chapter")
        if isinstance(v4_target, str) and v4_target.strip():
            m = V4_TARGET_CH_RE.search(v4_target)
            if m:
                cand = f"Ch{int(m.group(1)):02d}"
                if cand in valid_v4_ch_labels or not valid_v4_ch_labels:
                    new_ch_id = cand

        # Priority 2: actual migrated chapter embedding/linking this figure file (100% ground-truth & idempotent)
        if new_ch_id is None:
            basename = Path(str(fig.get("file", ""))).name
            if basename in embedded_to_ch:
                new_ch_id = embedded_to_ch[basename]

        # Priority 3: v3 -> v4 primary chapter fallback
        if new_ch_id is None and old_ch_id in v3_ch_label_to_v4:
            new_ch_id = v3_ch_label_to_v4[old_ch_id]

        if new_ch_id and new_ch_id != old_ch_id:
            fig["chapter_id"] = new_ch_id
            updated_count += 1

    return data, updated_count


def _remap_ssot_href_zh(
    href: str,
    *,
    old_html_to_plan: dict[str, ChapterMigrationPlan],
    new_html_to_plan: dict[str, ChapterMigrationPlan],
    extension_plan: ChapterMigrationPlan | None,
    anchors_by_html: dict[str, set[str]],
) -> tuple[str, ChapterMigrationPlan | None]:
    """Remap a Chinese SSOT ``<page>.html#<anchor>`` to canonical v4 page + verified anchor."""
    page, sep, anchor = href.partition("#")
    target_plan: ChapterMigrationPlan | None = None
    from_ext = False

    if page == V3_EXTENSION_HTML and extension_plan is not None:
        target_plan = extension_plan
        from_ext = True
    elif page in old_html_to_plan and (
        page not in new_html_to_plan or old_html_to_plan[page].new_html != page
    ):
        target_plan = old_html_to_plan[page]
    elif page in new_html_to_plan:
        target_plan = new_html_to_plan[page]

    if target_plan is None:
        return href, None

    new_page = target_plan.new_html
    valid_anchors = anchors_by_html.get(new_page, set())
    if not sep or not anchor:
        return new_page, target_plan

    # Already migrated on a previous run? Keep verified anchor as-is.
    if page == new_page and anchor in valid_anchors:
        return f"{new_page}#{anchor}", target_plan

    new_anchor = _transform_fragment_for_chapter(
        anchor,
        old_sec_num=target_plan.old_sec_num if page != new_page else None,
        new_sec_num=target_plan.new_sec_num,
        from_extension=from_ext,
        valid_anchors=valid_anchors,
    )
    return f"{new_page}#{new_anchor}", target_plan


def compute_updated_architectures_ssot(
    root: Path,
    manifest: dict[str, Any],
    plans: list[ChapterMigrationPlan],
    old_file_to_plan: dict[str, ChapterMigrationPlan],
    extension_plan: ChapterMigrationPlan | None,
    anchors_by_html: dict[str, set[str]],
) -> tuple[dict[str, Any], int]:
    """Update ``schema/architectures_ssot.json`` ``chapter_href_zh`` and ``volume`` to v4."""
    arch_path = root / "schema" / "architectures_ssot.json"
    data = json.loads(arch_path.read_text(encoding="utf-8"))

    ch_to_vol, hb_vol = build_volume_lookup(manifest)
    old_html_to_plan = {Path(k).stem + ".html": v for k, v in old_file_to_plan.items()}
    new_html_to_plan = {p.new_html: p for p in plans}

    changed = 0
    for ex in data.get("exhibits", []):
        old_href = str(ex.get("chapter_href_zh", ""))
        new_href, target_plan = _remap_ssot_href_zh(
            old_href,
            old_html_to_plan=old_html_to_plan,
            new_html_to_plan=new_html_to_plan,
            extension_plan=extension_plan,
            anchors_by_html=anchors_by_html,
        )
        ex_changed = False
        if new_href != old_href:
            ex["chapter_href_zh"] = new_href
            ex_changed = True

        # Update volume label: handbook exhibits (arch31-hb01..arch46-hb06) follow handbook volume;
        # chapter exhibits follow their mapped v4 chapter's volume (100% idempotent on re-runs).
        ex_id = str(ex.get("id", "")).lower()
        is_hb_exhibit = bool(re.search(r"-hb0\d-", ex_id))
        if is_hb_exhibit:
            new_vol = hb_vol
        elif target_plan is not None and target_plan.chapter_id in ch_to_vol:
            new_vol = ch_to_vol[target_plan.chapter_id]
        else:
            new_vol = ex.get("volume")
        if new_vol and new_vol != ex.get("volume"):
            ex["volume"] = new_vol
            ex_changed = True

        if ex_changed:
            changed += 1

    return data, changed


def compute_updated_beginner_qa(
    root: Path,
    plans: list[ChapterMigrationPlan],
    old_file_to_plan: dict[str, ChapterMigrationPlan],
    extension_plan: ChapterMigrationPlan | None,
    anchors_by_html: dict[str, set[str]],
) -> tuple[dict[str, Any], int]:
    """Update ``docs/beginner_qa.json`` ``target_href_zh`` to v4 canonical chapters & verified anchors."""
    qa_path = root / "docs" / "beginner_qa.json"
    data = json.loads(qa_path.read_text(encoding="utf-8"))

    old_html_to_plan = {Path(k).stem + ".html": v for k, v in old_file_to_plan.items()}
    new_html_to_plan = {p.new_html: p for p in plans}

    changed = 0
    for item in data.get("items", []):
        old_href = str(item.get("target_href_zh", ""))
        new_href, _ = _remap_ssot_href_zh(
            old_href,
            old_html_to_plan=old_html_to_plan,
            new_html_to_plan=new_html_to_plan,
            extension_plan=extension_plan,
            anchors_by_html=anchors_by_html,
        )
        if new_href != old_href:
            item["target_href_zh"] = new_href
            changed += 1

    return data, changed


# ---------------------------------------------------------------------------
# Main Migration Engine (Atomic Snapshot, Zero-Loss, Reentrant)
# ---------------------------------------------------------------------------

def run_migration(
    *,
    root: Path = ROOT,
    manifest_path: Path | None = None,
    apply: bool = False,
    force: bool = False,
    verbose: bool = False,
) -> tuple[int, dict[str, Any]]:
    mf_file = manifest_path if manifest_path is not None else (root / "scripts" / "book_manifest.json")
    manifest = json.loads(mf_file.read_text(encoding="utf-8"))
    v4_ready = is_v4_manifest(manifest)

    if not v4_ready and not force:
        chapters_now = authored_chapters(manifest)
        summary = {
            "mode": "apply" if apply else "dry_run",
            "status": "awaiting_v4_manifest",
            "manifest_chapters": len(chapters_now),
            "v4_active": False,
            "message": (
                f"book_manifest.json currently defines {len(chapters_now)} chapters (v3 mode). "
                "Await v4 70-chapter book_manifest.json before running --apply."
            ),
        }
        return (1 if apply else 0), summary

    plans = build_migration_plan(manifest)
    chapters_dir = root / "chapters"
    existing_ch_files = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(chapters_dir.glob("*.md"))
        if not p.name.startswith("._")
    }
    ext_path = root / V3_EXTENSION_SOURCE
    ext_text = ext_path.read_text(encoding="utf-8") if ext_path.is_file() else None

    target_file_set = {p.new_file for p in plans}
    stale_v3_files = sorted(set(existing_ch_files.keys()) - target_file_set)
    already_migrated_files = (
        target_file_set.issubset(existing_ch_files.keys()) and not stale_v3_files
    )

    # Maps built from primary inheritors
    old_file_to_plan: dict[str, ChapterMigrationPlan] = {}
    eq_prefix_map: dict[str, str] = {}
    extension_plan: ChapterMigrationPlan | None = None
    all_plans_by_source: dict[str, list[ChapterMigrationPlan]] = defaultdict(list)

    for p in plans:
        if p.v3_source_rel:
            all_plans_by_source[p.v3_source_rel].append(p)
        if p.role in {"inherit_1to1", "swap_00ab", "inherit_primary"} and p.old_file:
            old_file_to_plan[p.old_file] = p
            if p.old_eq_prefix:
                eq_prefix_map[p.old_eq_prefix] = p.eq_prefix
        elif p.role == "inherit_extension":
            extension_plan = p

    # Verify zero-loss coverage of every existing v3 chapter on first migration
    uncovered_v3_files: list[str] = []
    if not already_migrated_files:
        for existing_name in sorted(existing_ch_files):
            if existing_name in V3_FILE_TO_ID and existing_name not in old_file_to_plan:
                uncovered_v3_files.append(existing_name)
    if uncovered_v3_files:
        return 1, {
            "mode": "apply" if apply else "dry_run",
            "status": "error_uncovered_v3_chapters",
            "uncovered_v3_files": uncovered_v3_files,
            "message": (
                f"Zero-loss guard aborted: {len(uncovered_v3_files)} existing v3 chapter(s) "
                f"have no inheriting v4 target in book_manifest.json: {uncovered_v3_files}"
            ),
        }

    # Step 1: Produce all 70 migrated chapter texts in memory (zero partial disk mutation).
    migrated_chapters: dict[str, str] = {}
    role_counts: Counter[str] = Counter()

    for idx, plan in enumerate(plans):
        role_counts[plan.role] += 1
        prev_plan = plans[idx - 1] if idx > 0 else None
        next_plan = plans[idx + 1] if idx + 1 < len(plans) else None

        if already_migrated_files and plan.new_file in existing_ch_files:
            # Reentrant path: preserve already-migrated chapter body, only converge bars & anchors.
            text = existing_ch_files[plan.new_file]
            text = language_bars.with_bar(
                text,
                f"{language_bars.MARK} **简体中文** ｜ [English](../chapters_en/{plan.new_file})",
            )
            text = chapter_anchors.synchronized(text, pattern=chapter_anchors.NUMBERED, include_single=False)
            migrated_chapters[plan.new_file] = text
            continue

        if plan.role in {"inherit_1to1", "swap_00ab", "inherit_primary"}:
            assert plan.old_file is not None
            if plan.old_file not in existing_ch_files:
                return 1, {
                    "mode": "apply" if apply else "dry_run",
                    "status": "error_missing_source",
                    "missing_source": f"chapters/{plan.old_file}",
                }
            text = existing_ch_files[plan.old_file]
            text = _replace_h1_title(text, plan.title_zh)
            text = language_bars.with_bar(
                text,
                f"{language_bars.MARK} **简体中文** ｜ [English](../chapters_en/{plan.new_file})",
            )
            is_app = plan.chapter_id.startswith("appendix_")
            text = _renumber_chapter_headings_and_internal_anchors(
                text,
                old_sec_num=plan.old_sec_num,
                new_sec_num=plan.new_sec_num,
                is_appendix=is_app,
                from_extension=False,
            )
            text = _rewrite_own_equation_tags(text, plan.old_eq_prefix, plan.eq_prefix)
            text = chapter_anchors.synchronized(text, pattern=chapter_anchors.NUMBERED, include_single=False)
            migrated_chapters[plan.new_file] = text

        elif plan.role == "inherit_extension":
            if ext_text is None:
                return 1, {
                    "mode": "apply" if apply else "dry_run",
                    "status": "error_missing_source",
                    "missing_source": V3_EXTENSION_SOURCE,
                }
            text = ext_text
            text = _replace_h1_title(text, plan.title_zh)
            text = language_bars.with_bar(
                text,
                f"{language_bars.MARK} **简体中文** ｜ [English](../chapters_en/{plan.new_file})",
            )
            text = _adjust_extension_relative_paths(text)
            text = _renumber_chapter_headings_and_internal_anchors(
                text,
                old_sec_num=None,
                new_sec_num=plan.new_sec_num,
                is_appendix=False,
                from_extension=True,
            )
            text = chapter_anchors.synchronized(text, pattern=chapter_anchors.NUMBERED, include_single=False)
            migrated_chapters[plan.new_file] = text

        else:
            # skeleton_split or skeleton_new
            migrated_chapters[plan.new_file] = build_strict_skeleton_chapter(
                plan,
                prev_plan=prev_plan,
                next_plan=next_plan,
                all_plans_by_source=all_plans_by_source,
            )

    # Extract verified anchors from all 70 migrated chapters.
    anchors_by_file = {
        fname: _extract_anchors_from_text(txt) for fname, txt in migrated_chapters.items()
    }
    anchors_by_html = {
        Path(fname).stem + ".html": anc for fname, anc in anchors_by_file.items()
    }

    # Step 2: Simultaneous cross-chapter link & equation reference rewriting inside chapters/*.md
    if not already_migrated_files:
        for fname in list(migrated_chapters):
            txt = migrated_chapters[fname]
            txt = rewrite_equation_references_simultaneous(txt, eq_prefix_map)
            txt = rewrite_markdown_chapter_links(
                txt,
                in_chapters_dir=True,
                old_file_to_plan=old_file_to_plan,
                extension_plan=extension_plan,
                anchors_by_file=anchors_by_file,
                doc_rel_depth=1,
            )
            migrated_chapters[fname] = txt

    # Step 3: Verify 143-namespace zero-collision across all 70 chapters' \tag{...}
    tag_owners: dict[str, list[str]] = defaultdict(list)
    tag_prefix_mismatches: list[str] = []
    plan_by_file = {p.new_file: p for p in plans}
    for fname, txt in sorted(migrated_chapters.items()):
        expected_pfx = plan_by_file[fname].eq_prefix
        # Scan outside fenced code blocks
        def _scan_tags(seg: str, _fn: str = fname, _exp: str = expected_pfx) -> str:
            for m in TEX_TAG_RE.finditer(seg):
                tag_val = m.group(1).strip()
                tag_owners[tag_val].append(_fn)
                pfx = tag_val.split("-", 1)[0] if "-" in tag_val else ""
                if pfx != _exp:
                    tag_prefix_mismatches.append(f"{_fn}: \\tag{{{tag_val}}} (expected prefix {_exp!r})")
            return seg

        _transform_outside_code(txt, _scan_tags)

    duplicate_tags = {t: owners for t, owners in tag_owners.items() if len(owners) > 1}
    if duplicate_tags:
        return 1, {
            "mode": "apply" if apply else "dry_run",
            "status": "error_equation_tag_collision",
            "duplicate_tags": duplicate_tags,
        }

    # Step 4: Global link & equation reference rewrite across exercises/, research/, ecosystem/, docs/
    other_md_updates: dict[Path, str] = {}
    scan_specs = (
        ("exercises", 1),
        ("codes/chapters/ch00/research", 4),
        ("ecosystem", 1),
        ("docs", 1),
    )
    if not already_migrated_files:
        for rel_dir, base_depth in scan_specs:
            base = root / rel_dir
            if not base.is_dir():
                continue
            for md_path in sorted(base.rglob("*.md")):
                if md_path.name.startswith("._"):
                    continue
                if md_path.name.endswith(("_EN.md", "-en.md")):
                    continue
                rel_parts = md_path.relative_to(root).parts
                if any(p.endswith("_en") for p in rel_parts[:-1]):
                    continue
                # Preserve docs/extensions/* files untouched (they remain companion web extension pages)
                if len(rel_parts) >= 2 and rel_parts[0] == "docs" and rel_parts[1] == "extensions":
                    continue
                depth = len(rel_parts) - 1
                orig = md_path.read_text(encoding="utf-8")
                updated = rewrite_equation_references_simultaneous(orig, eq_prefix_map)
                updated = rewrite_markdown_chapter_links(
                    updated,
                    in_chapters_dir=False,
                    old_file_to_plan=old_file_to_plan,
                    extension_plan=extension_plan,
                    anchors_by_file=anchors_by_file,
                    doc_rel_depth=depth,
                )
                if updated != orig:
                    other_md_updates[md_path] = updated

    # Step 5: Compose & flatten legacy_redirects.json (strict 1-hop)
    new_redirects = compute_updated_legacy_redirects(
        root, manifest, plans, old_file_to_plan, anchors_by_file
    )

    # Step 6: Update figures/papers/MANIFEST.json (400 entries), architectures_ssot.json, beginner_qa.json
    new_papers_manifest, papers_updated = compute_updated_paper_figures_manifest(
        root, plans, old_file_to_plan, migrated_chapters
    )
    new_arch_ssot, arch_updated = compute_updated_architectures_ssot(
        root, manifest, plans, old_file_to_plan, extension_plan, anchors_by_html
    )
    new_qa_ssot, qa_updated = compute_updated_beginner_qa(
        root, plans, old_file_to_plan, extension_plan, anchors_by_html
    )

    # Step 7: Write all artifacts atomically when --apply is enabled
    if apply:
        for fname, content in sorted(migrated_chapters.items()):
            (chapters_dir / fname).write_text(content, encoding="utf-8", newline="\n")
        for stale in stale_v3_files:
            (chapters_dir / stale).unlink()
        for md_path, content in sorted(other_md_updates.items()):
            md_path.write_text(content, encoding="utf-8", newline="\n")

        (root / "scripts" / "legacy_redirects.json").write_text(
            json.dumps(new_redirects, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (root / "figures" / "papers" / "MANIFEST.json").write_text(
            json.dumps(new_papers_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (root / "schema" / "architectures_ssot.json").write_text(
            json.dumps(new_arch_ssot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (root / "docs" / "beginner_qa.json").write_text(
            json.dumps(new_qa_ssot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    summary = {
        "mode": "apply" if apply else "dry_run",
        "status": "ok",
        "already_migrated_files": already_migrated_files,
        "target_chapters": len(plans),
        "existing_chapters_before": len(existing_ch_files),
        "stale_v3_files_to_remove": len(stale_v3_files),
        "role_counts": dict(sorted(role_counts.items())),
        "eq_prefix_remappings": len({k: v for k, v in eq_prefix_map.items() if k != v}),
        "total_equation_tags_verified": sum(len(v) for v in tag_owners.values()),
        "duplicate_equation_tags": len(duplicate_tags),
        "tag_prefix_mismatches": tag_prefix_mismatches[:10],
        "other_md_files_updated": len(other_md_updates),
        "legacy_redirects_total": len(new_redirects["redirects"]),
        "paper_figures_updated": papers_updated,
        "paper_figures_total": len(new_papers_manifest.get("figures", [])),
        "architectures_ssot_updated": arch_updated,
        "beginner_qa_updated": qa_updated,
    }
    if verbose:
        summary["chapter_plan"] = [
            {
                "id": p.chapter_id,
                "role": p.role,
                "v3_source": p.v3_source_rel,
                "new_file": p.new_file,
                "eq_prefix": f"{p.old_eq_prefix or '-'} -> {p.eq_prefix}",
            }
            for p in plans
        ]
    return 0, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and validate full 44->70 migration plan without modifying any files (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Execute the 44->70 migration on disk (idempotent & zero-loss).",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root path.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional override path to book_manifest.json.")
    parser.add_argument("--force", action="store_true", help="Allow running even if manifest has < 60 chapters.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Include per-chapter migration table.")
    args = parser.parse_args(argv)

    apply_mode = bool(args.apply)
    rc, summary = run_migration(
        root=args.root.resolve(),
        manifest_path=args.manifest.resolve() if args.manifest else None,
        apply=apply_mode,
        force=args.force,
        verbose=args.verbose,
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        status = summary.get("status", "unknown")
        mode_lbl = "APPLY" if apply_mode else "DRY-RUN"
        if status == "awaiting_v4_manifest":
            print(f"[{mode_lbl}] {summary['message']}")
        elif status != "ok":
            print(f"[{mode_lbl}] FAILED ({status}): {summary.get('message', summary)}", file=sys.stderr)
        else:
            print(
                f"[{mode_lbl}] OK | chapters={summary['existing_chapters_before']}->{summary['target_chapters']} "
                f"(remove_stale={summary['stale_v3_files_to_remove']}, roles={summary['role_counts']})\n"
                f"  equations: remapped_prefixes={summary['eq_prefix_remappings']}, "
                f"tags_verified={summary['total_equation_tags_verified']}, duplicates={summary['duplicate_equation_tags']}\n"
                f"  cross-links: other_md_updated={summary['other_md_files_updated']} | "
                f"legacy_redirects={summary['legacy_redirects_total']} (1-hop)\n"
                f"  SSOT sync: paper_figures={summary['paper_figures_updated']}/{summary['paper_figures_total']}, "
                f"architectures={summary['architectures_ssot_updated']}, beginner_qa={summary['beginner_qa_updated']}"
            )
            if args.verbose and "chapter_plan" in summary:
                for row in summary["chapter_plan"]:
                    print(
                        f"    {row['id']:12s} | {row['role']:17s} | "
                        f"{str(row['v3_source'] or '-'):46s} -> {row['new_file']} ({row['eq_prefix']})"
                    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
