#!/usr/bin/env python3
"""Validate and synchronize v2 bilingual SSOT artifacts (symbols, glossary, beginner Q&A).

Capabilities:
  1. Validate ``schema/symbols_ssot.json``, ``schema/glossary_ssot.json``,
     ``schema/architectures_ssot.json``, and ``docs/beginner_qa.json`` against
     repository sources (``docs/glossary.md``, ``chapters/*.md``,
     ``chapters_en/*.md``, figure assets, and interactive lab IDs).
  2. Render ``schema/symbols_ssot.json`` into a clean Markdown quick-reference
     table fragment (ZH or EN) ready for Appendix A or chapter embeds.
  3. Export a deterministic, XSS-safe web bundle (``ssot_v2_data.js`` plus
     rendered Markdown fragments) into an explicitly specified directory for
     offline site consumption.

Usage:
    python scripts/sync_ssot_artifacts.py --check
    python scripts/sync_ssot_artifacts.py --render-symbols-md --lang zh
    python scripts/sync_ssot_artifacts.py --export-dir /tmp/v2_ssot_export
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    active_architecture,
    active_volume_keys,
    authored_labs,
    authored_micro_simulators,
    authored_micro_toys,
    load_manifest,
    retired_lab_redirects,
    v3_architecture,
    workflow_stage,
)

DEFAULT_VALID_LABS = frozenset({"lab01", "lab02", "lab03", "lab04", "lab05", "lab06"})
DEFAULT_VALID_TOYS = frozenset(
    {
        "sim01",
        "sim02",
        "sim04",
        "sim09",
        "sim12",
        "sim13",
        "sim14",
        "sim16",
        "sim17",
        "sim18",
        "sim19",
    }
)
DEFAULT_VALID_MICRO_TOYS = frozenset(f"toy{i:02d}" for i in range(1, 15))
DEFAULT_VALID_ARCHITECTURE_VOLUMES = frozenset({"Vol.1", "Vol.2", "Vol.3"})

_VOL_KEY_NUM_RE = re.compile(r"^vol(\d+)(?:_|$)", re.I)
_VOL_LABEL_RE = re.compile(r"^Vol\.(\d+)$")
_TOY_FILE_RE = re.compile(r"^(toy\d{2,})(?:_|\.py$)")


def _load_manifest_safe(root: Path = ROOT) -> dict[str, Any] | None:
    manifest_file = Path(root) / "scripts" / "book_manifest.json"
    if not manifest_file.is_file():
        return None
    return load_manifest(root)


def _get_workflow_stage(root: Path = ROOT, manifest: dict[str, Any] | None = None) -> str:
    data = manifest if manifest is not None else _load_manifest_safe(root)
    if data is None:
        return "bilingual_release"
    return workflow_stage(data)


def _volume_key_to_label(key: str) -> str | None:
    if _VOL_LABEL_RE.fullmatch(key):
        return key
    m = _VOL_KEY_NUM_RE.match(key)
    if m:
        return f"Vol.{int(m.group(1))}"
    return None


def valid_architecture_volumes(
    manifest: dict[str, Any] | None = None,
    *,
    root: Path = ROOT,
) -> frozenset[str]:
    """Derive valid Vol.N labels dynamically from book_manifest.json / active_volume_keys()."""
    data = manifest if manifest is not None else _load_manifest_safe(root)
    if data is None:
        return DEFAULT_VALID_ARCHITECTURE_VOLUMES

    labels: set[str] = set()
    for key in active_volume_keys(data):
        lbl = _volume_key_to_label(str(key))
        if lbl:
            labels.add(lbl)

    # During zh_rewrite transition, also accept v3_architecture volume keys (Vol.0..Vol.8).
    if _get_workflow_stage(root, data) == "zh_rewrite":
        v3_vols = v3_architecture(data).get("pdf_volumes")
        if isinstance(v3_vols, dict):
            for key in v3_vols.keys():
                lbl = _volume_key_to_label(str(key))
                if lbl:
                    labels.add(lbl)

    return frozenset(labels) if labels else DEFAULT_VALID_ARCHITECTURE_VOLUMES


def derive_valid_tool_sets(
    root: Path = ROOT,
    manifest: dict[str, Any] | None = None,
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Derive (labs, sims, micro_toys, tools, retired_sims) dynamically from manifest + codes/toys/."""
    data = manifest if manifest is not None else _load_manifest_safe(root)
    if data is None:
        labs = set(DEFAULT_VALID_LABS)
        sims = set(DEFAULT_VALID_TOYS)
        micro_toys = set(DEFAULT_VALID_MICRO_TOYS)
        return labs, sims, micro_toys, labs | sims, set()

    labs = {
        str(item["id"])
        for item in authored_labs(data)
        if isinstance(item, dict) and item.get("id")
    } or set(DEFAULT_VALID_LABS)
    sims = {
        str(item["id"])
        for item in authored_micro_simulators(data)
        if isinstance(item, dict) and item.get("id")
    }
    retired_sims = {
        str(spec["id"])
        for spec in retired_lab_redirects(data).values()
        if isinstance(spec, dict) and spec.get("id")
    }
    micro_toys = {
        str(item["id"])
        for item in authored_micro_toys(data)
        if isinstance(item, dict) and item.get("id")
    }
    toys_dir = Path(root) / "codes" / "toys"
    if toys_dir.is_dir():
        for py_file in sorted(toys_dir.glob("toy*.py")):
            m = _TOY_FILE_RE.match(py_file.name)
            if m:
                micro_toys.add(m.group(1))
    if not micro_toys:
        micro_toys = set(DEFAULT_VALID_MICRO_TOYS)
    return labs, sims, micro_toys, labs | sims, retired_sims


VALID_LABS, VALID_TOYS, VALID_MICRO_TOYS, VALID_TOOLS, RETIRED_SIM_IDS = derive_valid_tool_sets(ROOT)

SYMBOL_REQUIRED_FIELDS = (
    "id",
    "latex",
    "role",
    "name_zh",
    "name_en",
    "plain_zh",
    "plain_en",
    "unit_zh",
    "unit_en",
    "forbidden_bare",
    "primary_chapter",
    "disambiguation_zh",
    "disambiguation_en",
)

GLOSSARY_REQUIRED_FIELDS = (
    "id",
    "anchor",
    "group_id",
    "term_zh",
    "term_en",
    "definition_zh",
    "definition_en",
    "plain_zh",
    "plain_en",
    "canonical_chapter",
    "related_labs",
    "avoid_en",
)

QA_REQUIRED_FIELDS = (
    "id",
    "stage",
    "q_zh",
    "q_en",
    "aliases_zh",
    "aliases_en",
    "answer_1line_zh",
    "answer_1line_en",
    "target_href_zh",
    "target_href_en",
    "related_lab",
    "related_toy",
)

ARCHITECTURE_REQUIRED_FIELDS = (
    "id",
    "code",
    "kind",
    "asset_zh",
    "asset_en",
    "category",
    "volume",
    "title_zh",
    "title_en",
    "summary_zh",
    "summary_en",
    "systems",
    "compare_slots",
    "chapter_href_zh",
    "chapter_href_en",
    "hb_href_zh",
    "hb_href_en",
    "tags_zh",
    "tags_en",
)

ARCHITECTURE_COMPARE_SLOT_FIELDS = (
    "input_zh",
    "input_en",
    "rate_zh",
    "rate_en",
    "backbone_zh",
    "backbone_en",
    "output_zh",
    "output_en",
    "boundary_zh",
    "boundary_en",
)

VALID_ARCHITECTURE_KINDS = frozenset({"png", "svg"})
VALID_ARCHITECTURE_VOLUMES = valid_architecture_volumes(root=ROOT)
CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

RED_TEAM_REQUIRED_SYMBOL_IDS = (
    "tau_flow",
    "tau_rev",
    "tau_mask",
    "sigma_r_std",
    "sigmoid_fn",
    "sigma_inj",
    "m_hops",
    "m_vol",
    "s_step",
    "s_spec",
    "s_sm_part",
    "q_attn",
    "q_int_tensor",
    "q_rot_matrix",
    "n_h",
    "n_kv",
    "vram_kv",
    "t_temp",
)

REQUIRED_AVOID_EN_GLOBAL = (
    "Six Gauntlet Gates",
    "curved marginal road",
    "sole primary home",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _escape_md_cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def render_symbols_markdown(
    symbols_data: dict[str, Any],
    *,
    lang: str = "zh",
    include_red_team: bool = True,
) -> str:
    """Render schema/symbols_ssot.json into a clean Markdown quick-reference fragment."""
    if lang not in {"zh", "en"}:
        raise ValueError(f"Unsupported lang: {lang!r}")

    symbols = symbols_data.get("symbols", [])
    lines: list[str] = []

    if lang == "zh":
        lines.append("## 全书核心符号速查表（由 `schema/symbols_ssot.json` 自动生成）")
        lines.append("")
        lines.append(
            f"> 收录 **{len(symbols)}** 组核心数学与系统符号（版本 `{symbols_data.get('schema_version', '2.0.0')}`，"
            f"截止 `{symbols_data.get('cutoff_date', '2026-12-25')}`）。"
        )
        if include_red_team and symbols_data.get("red_team_ruling", {}).get("summary_zh"):
            lines.append("")
            lines.append(
                f"**红队符号裁决**：{symbols_data['red_team_ruling']['summary_zh']}"
            )
        lines.append("")
        lines.append("| 符号 | 名称 | 零基础一句人话 | 单位 / 范围 | 禁裸写 | 主讲章节 | 消歧与防撞车说明 |")
        lines.append("|---|---|---|---|---|---|---|")
        for sym in symbols:
            bare_flag = "是" if sym.get("forbidden_bare") else "否"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"${sym['latex']}$",
                        _escape_md_cell(sym["name_zh"]),
                        _escape_md_cell(sym["plain_zh"]),
                        _escape_md_cell(sym["unit_zh"]),
                        bare_flag,
                        f"`{sym['primary_chapter']}`",
                        _escape_md_cell(sym["disambiguation_zh"]),
                    ]
                )
                + " |"
            )
    else:
        lines.append("## Core Notation Quick Reference (Generated from `schema/symbols_ssot.json`)")
        lines.append("")
        lines.append(
            f"> Catalogs **{len(symbols)}** canonical math and system symbols "
            f"(schema `{symbols_data.get('schema_version', '2.0.0')}`, cutoff `{symbols_data.get('cutoff_date', '2026-12-25')}`)."
        )
        if include_red_team and symbols_data.get("red_team_ruling", {}).get("summary_en"):
            lines.append("")
            lines.append(
                f"**Red-Team Notation Policy**: {symbols_data['red_team_ruling']['summary_en']}"
            )
        lines.append("")
        lines.append("| Symbol | Name | Plain-English Intuition | Units / Range | No Bare Form | Primary Ch. | Disambiguation |")
        lines.append("|---|---|---|---|---|---|---|")
        for sym in symbols:
            bare_flag = "Yes" if sym.get("forbidden_bare") else "No"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"${sym['latex']}$",
                        _escape_md_cell(sym["name_en"]),
                        _escape_md_cell(sym["plain_en"]),
                        _escape_md_cell(sym["unit_en"]),
                        bare_flag,
                        f"`{sym['primary_chapter']}`",
                        _escape_md_cell(sym["disambiguation_en"]),
                    ]
                )
                + " |"
            )

    lines.append("")
    return "\n".join(lines)


def _parse_glossary_md(glossary_md: Path) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    txt = glossary_md.read_text(encoding="utf-8")
    zh_rows = re.findall(
        r"^\|\s*`(\d{3})`\s*\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*`(.+?)`\s*\|$",
        txt,
        re.M,
    )
    en_rows = re.findall(
        r"^\|\s*`#(\d{3})`\s*\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|\s*`(.+?)`\s*\|$",
        txt,
        re.M,
    )
    zh_map = {r[0]: (r[1], r[3]) for r in zh_rows}
    en_map = {r[0]: (r[1], r[2]) for r in en_rows}
    return zh_map, en_map


_HEADING_NUM_PREFIX_RE = re.compile(r"^#{1,6}\s+(\d+[a-z]?(?:\.\d+)*)\b", re.M)


def _extract_md_sec_anchors(txt: str) -> set[str]:
    found = set(re.findall(r'<a (?:name|id)="(sec-[^"]+)"', txt))
    for m in _HEADING_NUM_PREFIX_RE.finditer(txt):
        found.add("sec-" + m.group(1).replace(".", "-"))
    return found


def _load_chapter_anchors(chapters_dir: Path) -> dict[str, set[str]]:
    anchors: dict[str, set[str]] = {}
    if not chapters_dir.is_dir():
        return anchors
    for md in sorted(chapters_dir.glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        anchors[md.stem + ".html"] = set(re.findall(r'<a (?:name|id)="(sec-[^"]+)"', txt))
    return anchors


def _load_extra_page_anchors(root: Path, *, english: bool = False) -> dict[str, set[str]]:
    """Load section anchors for authored v3/v4 extra pages (docs/extensions/*.md, ecosystem/*.md)."""
    anchors: dict[str, set[str]] = {}
    rel_specs: list[str] = []
    manifest = _load_manifest_safe(root)
    if manifest is not None:
        arch = active_architecture(manifest)
        for key in ("extension_pages", "ecosystem_pages"):
            for raw in arch.get(key) or []:
                if isinstance(raw, str) and raw.strip():
                    rel_norm = raw.replace("\\", "/").lstrip("/")
                    if rel_norm not in rel_specs:
                        rel_specs.append(rel_norm)
    for extra_dir in (root / "docs" / "extensions", root / "ecosystem"):
        if extra_dir.is_dir():
            for md_p in sorted(extra_dir.glob("*.md")):
                if md_p.name.endswith("_EN.md"):
                    continue
                rel_norm = md_p.relative_to(root).as_posix()
                if rel_norm not in rel_specs:
                    rel_specs.append(rel_norm)
    for rel_norm in rel_specs:
        if not rel_norm.endswith(".md"):
            continue
        zh_path = root / rel_norm
        if english:
            en_path = root / (rel_norm[:-3] + "_EN.md")
            src_path = en_path if en_path.is_file() else zh_path
        else:
            src_path = zh_path
        if not src_path.is_file():
            continue
        out_html = rel_norm[:-3] + ".html"
        anchors[out_html] = _extract_md_sec_anchors(src_path.read_text(encoding="utf-8"))
    return anchors


def validate_symbols_ssot(symbols_data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    symbols = symbols_data.get("symbols")
    if not isinstance(symbols, list) or len(symbols) < 60:
        errors.append(f"symbols_ssot: expected >= 60 symbols, got {len(symbols) if isinstance(symbols, list) else type(symbols)}")
        return errors

    seen_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for idx, sym in enumerate(symbols):
        if not isinstance(sym, dict):
            errors.append(f"symbols_ssot[{idx}]: entry is not an object")
            continue
        for key in SYMBOL_REQUIRED_FIELDS:
            if key not in sym:
                errors.append(f"symbols_ssot[{idx}]: missing key {key!r}")
            elif key == "forbidden_bare":
                if not isinstance(sym[key], bool):
                    errors.append(f"symbols_ssot[{sym.get('id', idx)}]: forbidden_bare must be bool")
            elif not isinstance(sym[key], str) or not sym[key].strip():
                errors.append(f"symbols_ssot[{sym.get('id', idx)}]: {key!r} must be a non-empty string")
        if "v3_primary_chapter" in sym and sym["v3_primary_chapter"] is not None:
            if not isinstance(sym["v3_primary_chapter"], str) or not sym["v3_primary_chapter"].strip():
                errors.append(
                    f"symbols_ssot[{sym.get('id', idx)}]: 'v3_primary_chapter' must be a non-empty string"
                )
        if "red_team_required" in sym and not isinstance(sym["red_team_required"], bool):
            errors.append(f"symbols_ssot[{sym.get('id', idx)}]: 'red_team_required' must be bool")
        sid = sym.get("id")
        if isinstance(sid, str):
            if sid in seen_ids:
                errors.append(f"symbols_ssot: duplicate symbol id {sid!r}")
            seen_ids.add(sid)
            by_id[sid] = sym

    for req_id in RED_TEAM_REQUIRED_SYMBOL_IDS:
        if req_id not in by_id:
            errors.append(f"symbols_ssot: missing required red-team symbol id {req_id!r}")

    if "t_temp" in by_id and not by_id["t_temp"].get("forbidden_bare"):
        errors.append("symbols_ssot: t_temp must set forbidden_bare=true")
    if "tau_rev" in by_id and not by_id["tau_rev"].get("forbidden_bare"):
        errors.append("symbols_ssot: tau_rev must set forbidden_bare=true")

    return errors


def validate_glossary_ssot(
    glossary_data: dict[str, Any],
    *,
    root: Path = ROOT,
    stage: str | None = None,
) -> list[str]:
    errors: list[str] = []
    terms = glossary_data.get("terms")
    if not isinstance(terms, list) or len(terms) < 151:
        errors.append(f"glossary_ssot: expected >= 151 terms, got {len(terms) if isinstance(terms, list) else type(terms)}")
        return errors

    active_stage = stage or _get_workflow_stage(root)
    _labs, _sims, valid_micro_toys, valid_tools, retired_sims = derive_valid_tool_sets(root)
    allowed_related = valid_tools | valid_micro_toys | retired_sims

    avoid_global = glossary_data.get("avoid_en_global", [])
    for phrase in REQUIRED_AVOID_EN_GLOBAL:
        if phrase not in avoid_global:
            errors.append(f"glossary_ssot: avoid_en_global missing required phrase {phrase!r}")

    seen_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for idx, term in enumerate(terms):
        if not isinstance(term, dict):
            errors.append(f"glossary_ssot[{idx}]: entry is not an object")
            continue
        for key in GLOSSARY_REQUIRED_FIELDS:
            if key not in term:
                errors.append(f"glossary_ssot[{idx}]: missing key {key!r}")
            elif key in {"related_labs", "avoid_en"}:
                if not isinstance(term[key], list):
                    errors.append(f"glossary_ssot[{term.get('id', idx)}]: {key!r} must be a list")
            elif not isinstance(term[key], str) or not term[key].strip():
                errors.append(f"glossary_ssot[{term.get('id', idx)}]: {key!r} must be non-empty string")
        if "volume" in term and term["volume"] is not None:
            if not isinstance(term["volume"], str) or not term["volume"].strip():
                errors.append(f"glossary_ssot[{term.get('id', idx)}]: 'volume' must be a non-empty string")
        if "top18_rank" in term and term["top18_rank"] is not None:
            rank = term["top18_rank"]
            if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or rank > 18:
                errors.append(f"glossary_ssot[{term.get('id', idx)}]: 'top18_rank' must be int in 1..18")
        for lab in term.get("related_labs", []):
            if lab not in allowed_related:
                errors.append(f"glossary_ssot[{term.get('id', idx)}]: unknown lab/sim id {lab!r}")
        tid = term.get("id")
        if isinstance(tid, str):
            if tid in seen_ids:
                errors.append(f"glossary_ssot: duplicate term id {tid!r}")
            seen_ids.add(tid)
            by_id[tid] = term

    glossary_md = root / "docs" / "glossary.md"
    if glossary_md.is_file():
        zh_map, en_map = _parse_glossary_md(glossary_md)
        for tid, (zh_term, zh_def) in zh_map.items():
            if tid not in by_id:
                errors.append(f"glossary_ssot: missing docs/glossary.md term id {tid}")
                continue
            if by_id[tid]["term_zh"] != zh_term:
                errors.append(f"glossary_ssot[{tid}]: term_zh mismatch with docs/glossary.md")
            if by_id[tid]["definition_zh"] != zh_def:
                errors.append(f"glossary_ssot[{tid}]: definition_zh mismatch with docs/glossary.md")
        for tid, (en_term, en_def) in en_map.items():
            if tid not in by_id:
                continue
            if active_stage == "zh_rewrite" and not by_id[tid].get("term_en"):
                continue
            if by_id[tid]["term_en"] != en_term:
                errors.append(f"glossary_ssot[{tid}]: term_en mismatch with docs/glossary.md")
            if by_id[tid]["definition_en"] != en_def:
                errors.append(f"glossary_ssot[{tid}]: definition_en mismatch with docs/glossary.md")

    return errors


def validate_beginner_qa(
    qa_data: dict[str, Any],
    *,
    root: Path = ROOT,
    stage: str | None = None,
) -> list[str]:
    errors: list[str] = []
    items = qa_data.get("items")
    if not isinstance(items, list) or len(items) < 65:
        errors.append(f"beginner_qa: expected >= 65 items, got {len(items) if isinstance(items, list) else type(items)}")
        return errors

    active_stage = stage or _get_workflow_stage(root)
    valid_labs, valid_sims, valid_micro_toys, _valid_tools, retired_sims = derive_valid_tool_sets(root)
    allowed_toys = valid_sims | valid_micro_toys | retired_sims

    zh_anchors = _load_chapter_anchors(root / "chapters")
    zh_anchors.update(_load_extra_page_anchors(root, english=False))
    en_anchors = _load_chapter_anchors(root / "chapters_en")
    en_anchors.update(_load_extra_page_anchors(root, english=True))
    stages_seen: set[int] = set()
    seen_ids: set[str] = set()

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"beginner_qa[{idx}]: item is not an object")
            continue
        for key in QA_REQUIRED_FIELDS:
            if key not in item:
                errors.append(f"beginner_qa[{idx}]: missing key {key!r}")
        iid = item.get("id")
        if isinstance(iid, str):
            if iid in seen_ids:
                errors.append(f"beginner_qa: duplicate id {iid!r}")
            seen_ids.add(iid)
        stage_num = item.get("stage")
        if isinstance(stage_num, int):
            stages_seen.add(stage_num)
        for text_k in ("q_zh", "q_en", "answer_1line_zh", "answer_1line_en", "target_href_zh", "target_href_en"):
            val = item.get(text_k)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"beginner_qa[{iid}]: {text_k!r} must be a non-empty string")
        for list_k in ("aliases_zh", "aliases_en"):
            val = item.get(list_k)
            if not isinstance(val, list) or not val:
                errors.append(f"beginner_qa[{iid}]: {list_k!r} must be a non-empty list")

        lab = item.get("related_lab")
        if lab is not None and lab != "" and lab not in valid_labs:
            errors.append(f"beginner_qa[{iid}]: invalid related_lab {lab!r}")
        toy = item.get("related_toy")
        if toy is not None and toy != "" and toy not in allowed_toys:
            errors.append(f"beginner_qa[{iid}]: invalid related_toy {toy!r}")

        for href_k, anchor_map in (("target_href_zh", zh_anchors), ("target_href_en", en_anchors)):
            href = item.get(href_k, "")
            if "#" not in href:
                errors.append(f"beginner_qa[{iid}]: {href_k} missing #anchor ({href!r})")
                continue
            page, anchor = href.split("#", 1)
            if anchor_map:
                if page not in anchor_map:
                    if href_k == "target_href_en" and active_stage == "zh_rewrite":
                        continue
                    errors.append(f"beginner_qa[{iid}]: {href_k} unknown page {page!r}")
                elif anchor not in anchor_map[page]:
                    if href_k == "target_href_en" and active_stage == "zh_rewrite":
                        continue
                    errors.append(f"beginner_qa[{iid}]: {href_k} unknown anchor #{anchor} in {page}")

    for s in range(0, 7):
        if s not in stages_seen:
            errors.append(f"beginner_qa: missing coverage for Stage {s}")

    return errors


def _has_cjk(text: str) -> bool:
    return bool(CJK_CHAR_RE.search(text))


def validate_architectures_ssot(
    root: Path = ROOT,
    *,
    stage: str | None = None,
) -> list[str]:
    """Validate schema/architectures_ssot.json structure, assets, categories, and EN CJK cleanliness."""
    arch_path = root / "schema" / "architectures_ssot.json"
    if not arch_path.is_file():
        return [f"Missing required SSOT file: {arch_path}"]

    try:
        arch_data = load_json(arch_path)
    except Exception as exc:
        return [f"architectures_ssot: invalid JSON ({exc})"]

    if not isinstance(arch_data, dict):
        return ["architectures_ssot: top-level value must be a JSON object"]

    active_stage = stage or _get_workflow_stage(root)
    allowed_volumes = valid_architecture_volumes(root=root)

    errors: list[str] = []
    for top_k in ("schema_version", "cutoff_date"):
        val = arch_data.get(top_k)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"architectures_ssot: {top_k!r} must be a non-empty string")

    categories = arch_data.get("categories")
    category_ids: set[str] = set()
    if not isinstance(categories, list) or not categories:
        errors.append("architectures_ssot: 'categories' must be a non-empty list")
    else:
        for idx, cat in enumerate(categories):
            if not isinstance(cat, dict):
                errors.append(f"architectures_ssot.categories[{idx}]: entry must be an object")
                continue
            for ck in ("id", "zh", "en"):
                cval = cat.get(ck)
                if not isinstance(cval, str) or not cval.strip():
                    errors.append(f"architectures_ssot.categories[{idx}]: {ck!r} must be a non-empty string")
            cid = cat.get("id")
            if isinstance(cid, str) and cid.strip():
                if cid in category_ids:
                    errors.append(f"architectures_ssot: duplicate category id {cid!r}")
                category_ids.add(cid)
            cen = cat.get("en")
            if isinstance(cen, str) and _has_cjk(cen):
                errors.append(f"architectures_ssot.categories[{cid or idx}]: 'en' contains CJK characters")

    exhibits = arch_data.get("exhibits")
    if not isinstance(exhibits, list) or not exhibits:
        errors.append("architectures_ssot: 'exhibits' must be a non-empty list")
        return errors

    zh_anchors = _load_chapter_anchors(root / "chapters")
    zh_anchors.update(_load_extra_page_anchors(root, english=False))
    en_anchors = _load_chapter_anchors(root / "chapters_en")
    en_anchors.update(_load_extra_page_anchors(root, english=True))
    seen_ids: set[str] = set()
    seen_codes: set[str] = set()

    for idx, ex in enumerate(exhibits):
        if not isinstance(ex, dict):
            errors.append(f"architectures_ssot.exhibits[{idx}]: entry must be an object")
            continue
        eid = ex.get("id")
        label = eid if isinstance(eid, str) and eid.strip() else str(idx)

        for key in ARCHITECTURE_REQUIRED_FIELDS:
            if key not in ex:
                errors.append(f"architectures_ssot[{label}]: missing required key {key!r}")

        if isinstance(eid, str) and eid.strip():
            if eid in seen_ids:
                errors.append(f"architectures_ssot: duplicate exhibit id {eid!r}")
            seen_ids.add(eid)
        else:
            errors.append(f"architectures_ssot[{idx}]: 'id' must be a non-empty string")

        code = ex.get("code")
        if isinstance(code, str) and code.strip():
            if code in seen_codes:
                errors.append(f"architectures_ssot: duplicate exhibit code {code!r}")
            seen_codes.add(code)
        else:
            errors.append(f"architectures_ssot[{label}]: 'code' must be a non-empty string")

        kind = ex.get("kind")
        if kind not in VALID_ARCHITECTURE_KINDS:
            errors.append(f"architectures_ssot[{label}]: invalid kind {kind!r} (expected one of {sorted(VALID_ARCHITECTURE_KINDS)})")

        volume = ex.get("volume")
        if volume not in allowed_volumes:
            errors.append(
                f"architectures_ssot[{label}]: invalid volume {volume!r} "
                f"(expected one of {sorted(allowed_volumes)})"
            )

        category = ex.get("category")
        if not isinstance(category, str) or category not in category_ids:
            errors.append(f"architectures_ssot[{label}]: category {category!r} not in categories")

        for req_str_k in (
            "asset_zh",
            "asset_en",
            "title_zh",
            "title_en",
            "summary_zh",
            "summary_en",
            "chapter_href_zh",
            "chapter_href_en",
        ):
            val = ex.get(req_str_k)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"architectures_ssot[{label}]: {req_str_k!r} must be a non-empty string")

        for opt_str_k in ("hb_href_zh", "hb_href_en"):
            val = ex.get(opt_str_k)
            if not isinstance(val, str):
                errors.append(f"architectures_ssot[{label}]: {opt_str_k!r} must be a string")

        for asset_k in ("asset_zh", "asset_en"):
            rel_asset = ex.get(asset_k)
            if isinstance(rel_asset, str) and rel_asset.strip():
                asset_file = root / rel_asset
                if not asset_file.is_file():
                    if asset_k == "asset_en" and active_stage == "zh_rewrite":
                        continue
                    errors.append(f"architectures_ssot[{label}]: {asset_k} file does not exist: {rel_asset}")

        for list_k in ("systems", "tags_zh", "tags_en"):
            val = ex.get(list_k)
            if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
                errors.append(f"architectures_ssot[{label}]: {list_k!r} must be a non-empty list of non-empty strings")

        slots = ex.get("compare_slots")
        if not isinstance(slots, dict):
            errors.append(f"architectures_ssot[{label}]: 'compare_slots' must be an object")
        else:
            for sk in ARCHITECTURE_COMPARE_SLOT_FIELDS:
                sval = slots.get(sk)
                if not isinstance(sval, str) or not sval.strip():
                    errors.append(f"architectures_ssot[{label}]: compare_slots.{sk} must be a non-empty string")
                elif sk.endswith("_en") and _has_cjk(sval):
                    errors.append(f"architectures_ssot[{label}]: compare_slots.{sk} contains CJK characters")

        for en_str_k in ("asset_en", "title_en", "summary_en", "chapter_href_en", "hb_href_en"):
            val = ex.get(en_str_k)
            if isinstance(val, str) and _has_cjk(val):
                errors.append(f"architectures_ssot[{label}]: {en_str_k!r} contains CJK characters")

        tags_en = ex.get("tags_en")
        if isinstance(tags_en, list):
            for tag in tags_en:
                if isinstance(tag, str) and _has_cjk(tag):
                    errors.append(f"architectures_ssot[{label}]: tags_en entry {tag!r} contains CJK characters")

        systems = ex.get("systems")
        if isinstance(systems, list):
            for sys_name in systems:
                if isinstance(sys_name, str) and _has_cjk(sys_name):
                    errors.append(f"architectures_ssot[{label}]: systems entry {sys_name!r} contains CJK characters")

        for href_k, anchor_map in (("chapter_href_zh", zh_anchors), ("chapter_href_en", en_anchors)):
            href = ex.get(href_k, "")
            if isinstance(href, str) and "#" in href and anchor_map:
                page, anchor = href.split("#", 1)
                if page in anchor_map and anchor not in anchor_map[page]:
                    if href_k == "chapter_href_en" and active_stage == "zh_rewrite":
                        continue
                    errors.append(f"architectures_ssot[{label}]: {href_k} unknown anchor #{anchor} in {page}")

    return errors


def validate_all_ssot(root: Path = ROOT) -> tuple[list[str], dict[str, Any]]:
    symbols_path = root / "schema" / "symbols_ssot.json"
    glossary_path = root / "schema" / "glossary_ssot.json"
    qa_path = root / "docs" / "beginner_qa.json"
    arch_path = root / "schema" / "architectures_ssot.json"

    errors: list[str] = []
    for p in (symbols_path, glossary_path, qa_path, arch_path):
        if not p.is_file():
            errors.append(f"Missing required SSOT file: {p}")
    if errors:
        return errors, {}

    symbols_data = load_json(symbols_path)
    glossary_data = load_json(glossary_path)
    qa_data = load_json(qa_path)
    active_stage = _get_workflow_stage(root)

    errors.extend(validate_symbols_ssot(symbols_data))
    errors.extend(validate_glossary_ssot(glossary_data, root=root, stage=active_stage))
    errors.extend(validate_beginner_qa(qa_data, root=root, stage=active_stage))
    arch_errors = validate_architectures_ssot(root=root, stage=active_stage)
    errors.extend(arch_errors)

    arch_data: dict[str, Any] = {}
    if not arch_errors:
        arch_data = load_json(arch_path)

    return errors, {
        "symbols": symbols_data,
        "glossary": glossary_data,
        "beginner_qa": qa_data,
        "architectures": arch_data,
    }


def _escape_js_json(serialized: str) -> str:
    return (
        serialized.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_site_payload(datasets: dict[str, Any]) -> dict[str, Any]:
    symbols_data = datasets["symbols"]
    glossary_data = datasets["glossary"]
    qa_data = datasets["beginner_qa"]

    core = {
        "schema_version": symbols_data.get("schema_version", "2.0.0"),
        "cutoff_date": symbols_data.get("cutoff_date", "2026-12-25"),
        "counts": {
            "symbols": len(symbols_data["symbols"]),
            "glossary_terms": len(glossary_data["terms"]),
            "beginner_qa": len(qa_data["items"]),
        },
        "symbols": symbols_data["symbols"],
        "red_team_ruling": symbols_data.get("red_team_ruling", {}),
        "glossary_terms": glossary_data["terms"],
        "avoid_en_global": glossary_data.get("avoid_en_global", []),
        "beginner_qa": qa_data["items"],
    }
    canonical = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    core["bundle_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return core


def export_site_artifacts(datasets: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_site_payload(datasets)
    raw_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    js_text = (
        "/* Auto-generated by scripts/sync_ssot_artifacts.py; DO NOT EDIT */\n"
        f"window.OMNI_V2_SSOT_DATA = {_escape_js_json(raw_json)};\n"
    )
    js_path = out_dir / "ssot_v2_data.js"
    js_path.write_text(js_text, encoding="utf-8")

    md_zh_path = out_dir / "symbols_quickref_zh.md"
    md_zh_path.write_text(render_symbols_markdown(datasets["symbols"], lang="zh"), encoding="utf-8")

    md_en_path = out_dir / "symbols_quickref_en.md"
    md_en_path.write_text(render_symbols_markdown(datasets["symbols"], lang="en"), encoding="utf-8")

    return {
        "js_bundle": js_path,
        "symbols_md_zh": md_zh_path,
        "symbols_md_en": md_en_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, render, and export v2 bilingual SSOT artifacts."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate all four SSOT artifacts and exit non-zero on error.",
    )
    parser.add_argument(
        "--render-symbols-md",
        action="store_true",
        help="Render schema/symbols_ssot.json to a Markdown quick-reference fragment.",
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="zh",
        help="Language for --render-symbols-md (default: zh).",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Export validated site JS bundle and ZH/EN Markdown fragments into this directory.",
    )
    args = parser.parse_args(argv)

    errors, datasets = validate_all_ssot(args.root)
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if args.render_symbols_md:
        print(render_symbols_markdown(datasets["symbols"], lang=args.lang))
        return 0

    if args.export_dir is not None:
        written = export_site_artifacts(datasets, args.export_dir)
        for label, path in written.items():
            print(f"exported {label}: {path}")
        return 0

    counts = {
        "symbols": len(datasets["symbols"]["symbols"]),
        "glossary_terms": len(datasets["glossary"]["terms"]),
        "beginner_qa": len(datasets["beginner_qa"]["items"]),
        "architectures": len(datasets["architectures"].get("exhibits", [])),
    }
    print(
        f"sync_ssot_artifacts: OK | symbols={counts['symbols']} | "
        f"glossary={counts['glossary_terms']} | beginner_qa={counts['beginner_qa']} | "
        f"architectures={counts['architectures']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
