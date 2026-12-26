#!/usr/bin/env python3
"""Programmatic Phase 2 conservation baseline generator and verifier.

This script extracts an authoritative, tamper-evident conservation fingerprint
directly from the repository tree (never hand-edited) and verifies zero silent
asset loss or corruption across Phase 2 restructuring batches:

- ``--mode baseline``: strict 1-to-1 path, identifier, and SHA-256 lock against
  the signed-off ``2996be9`` baseline tree (zero drift allowed).
- ``--mode migration``: renumbering-invariant content-multiset and mapping lock
  for structural chapter reorder/split batches (Batches 2-4), ensuring zero
  dropped/mutated/injected equations, zero dropped/swapped/misplaced exercises,
  zero misassigned figures across chapters, and 100% preservation of student
  TODOs, quantitative JSON reports, audio WAV inventories, ``SOURCES.lock.json``,
  and all 1,131 evidence locks.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import edition_cutoff_date
from scripts.quality_check import ALL_TAG_RE, EXERCISE_ANCHOR_RE, FULL_GIT_SHA_RE, mask_fenced_code

DEFAULT_BASELINE_REL = Path("reports/phase2_conservation_baseline_2996be9.json")
DEFAULT_MAPPING_REL = Path("reports/carbon_phase2_chapter_mapping_2026-12-21.json")
SCHEMA_VERSION = "phase2_conservation_v1"

NUMERIC_TAG_INNER_RE = re.compile(r"^(\d+[a-z]?)-(\d+)([a-z]?)$")
CHAPTER_PREFIX_RE = re.compile(r"^0*(\d+[a-z]?)_")
CHAPTER_RAW_PREFIX_RE = re.compile(r"^(\d{2}[a-z]?)_")
EXERCISE_ID_PREFIX_RE = re.compile(r"^e(\d{2}[a-z]?)-\d{2}$")
LOCATOR_PATH_LINE_RE = re.compile(r"^([^:]+):(\d+)(?:-(\d+))?$")
INLINE_CODE_RE = re.compile(r"`+[^`\n]*`+")
DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.S)
SECTION_ANCHOR_RE = re.compile(r'<a\s+(?:id|name)="(sec-[^"]+)"[^>]*>\s*</a>', re.I)
EXERCISE_HEADING_RE = re.compile(r"^#{3,4}\s+(E\d{2}[a-z]?-\d{2})\b(.*)$", re.M)
DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>(.*?)</details>", re.S | re.I)
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_APPROVED_DELTA_KEYS = frozenset(
    {
        "batch",
        "baseline_commit",
        "rationale",
        "figures",
        "figure_locks",
        "quant_report_locks",
        "equations",
        "equation_locks",
        "untagged_equations",
        "added_untagged_equations",
        "exercises",
        "exercise_locks",
        "student_stubs",
        "student_stub_locks",
        "audio",
        "audio_locks",
        "claims",
        "claim_locks",
        "paper_readings",
        "paper_locks",
        "added_paper_readings",
        "added_paper_locks",
        "catalog_readings",
        "catalog_locks",
        "resigned_baseline_anchor",
    }
)


def _is_real_file(path: Path) -> bool:
    """Exclude macOS AppleDouble ``._*`` sidecar files."""
    return path.is_file() and not path.name.startswith("._")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_payload_fingerprint(payload: dict[str, Any]) -> str:
    """Compute tamper-evident SHA-256 over canonical payload excluding ``fingerprint_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "fingerprint_sha256"}
    return _sha256_bytes(_canonical_json_bytes(stripped))


def mask_fenced_and_inline_code(text: str) -> str:
    """Mask fenced/HTML code blocks and single-line inline backtick spans while preserving offsets."""
    masked = mask_fenced_code(text)
    return INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), masked)


def normalize_equation_raw(tex_body: str) -> str:
    """Collapse whitespace while keeping ``\\tag{...}`` intact."""
    return re.sub(r"\s+", " ", tex_body.strip())


def normalize_equation_renumber_invariant(tex_body: str) -> str:
    """Strip ``\\tag{...}`` and ``\\label{...}`` and collapse all whitespace for migration checks."""
    body = re.sub(r"\\tag\{[^}]+\}", "", tex_body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    return re.sub(r"\s+", "", body)


def normalize_exercise_for_migration(text: str) -> str:
    """Normalize renumberable IDs/cross-references while preserving mathematical, summary, and pedagogical prose."""
    out = EXERCISE_ANCHOR_RE.sub("", text)
    out = re.sub(r"^(#{3,4}\s+)E\d{2}[a-z]?-\d{2}\s*[:：·\-—]?\s*", r"\1", out.strip(), count=1)
    out = re.sub(r"\b\d{2}[a-z]?_[a-z0-9-]+\.(?:md|html)", "CH_DOC", out)
    out = re.sub(r"#sec-\d+[a-z]?(?:-\d+)*", "#sec-X", out)
    out = re.sub(r"#(?:ch-[a-z0-9]+-)?eq-\d+[a-z]?-\d+[a-z]?\b", "#eq-C-K", out)
    out = re.sub(r"#e\d{2}[a-z]?-\d{2}\b", "#exx-yy", out)
    out = re.sub(r"\bE\d{2}[a-z]?-\d{2}\b", "EXX-YY", out)
    out = re.sub(r"\be\d{2}[a-z]?-\d{2}\b", "exx-yy", out)
    out = re.sub(r"\\tag\{\d+[a-z]?-\d+[a-z]?\}", r"\\tag{C-K}", out)
    out = re.sub(
        r"((?:式|公式|Eq\.?|Eqs\.?|Equation|Equations)\s*`?)\(\d+[a-z]?-\d+[a-z]?\)",
        r"\1(C-K)",
        out,
    )
    out = re.sub(r"第\s*\d+\s*章", "第X章", out)
    out = re.sub(r"\bChapters?\s+\d+\b", "Chapter X", out)
    out = re.sub(r"\bCh\.?\s*\d+\b", "Ch X", out)
    out = re.sub(r"\bSections?\s+\d+(?:\.\d+)+", "Section X", out)
    out = re.sub(r"\b\d+(?:\.\d+)+\s*节", "X节", out)
    out = re.sub(r"§\s*\d+(?:\.\d+)+", "§X", out)
    out = re.sub(r"\b(?:表|Table)\s*\d+-\d+\b", "Table X-Y", out)
    return re.sub(r"\s+", " ", out).strip()


def _expected_chapter_tag_prefix(filename: str) -> str | None:
    if filename == "00_overview.md":
        return None
    m = CHAPTER_PREFIX_RE.match(filename)
    if not m:
        return None
    raw = m.group(1)
    m_num = re.fullmatch(r"(\d+)([a-z]?)", raw)
    if not m_num:
        return raw
    return f"{int(m_num.group(1))}{m_num.group(2)}"


def _expected_chapter_exercise_prefix(filename: str) -> str | None:
    if filename == "00_overview.md":
        return None
    m = CHAPTER_RAW_PREFIX_RE.match(filename)
    return m.group(1) if m else None


def _detect_git_metadata(root: Path, git_head_override: str | None = None) -> tuple[str, str]:
    if git_head_override:
        head = git_head_override.strip()
    else:
        try:
            head = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
        except Exception:
            head = "unknown"
    try:
        cdate = subprocess.check_output(
            ["git", "-C", str(root), "show", "-s", "--format=%cs", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        cdate = edition_cutoff_date()
    return head, cdate


def _extract_language_markdown_inventory(
    root: Path,
    chapter_dir_name: str,
    figure_dir_name: str,
) -> dict[str, Any]:
    cdir = root / chapter_dir_name
    if not cdir.is_dir():
        raise ValueError(f"Missing chapter directory: {cdir}")
    md_files = sorted(p for p in cdir.glob("*.md") if _is_real_file(p))

    chapters_meta: list[dict[str, Any]] = []
    all_tags: list[dict[str, Any]] = []
    tagged_display_eqs: list[dict[str, Any]] = []
    untagged_display_hashes: list[str] = []
    exercises: list[dict[str, Any]] = []
    figure_bindings: list[dict[str, Any]] = []
    total_details = 0

    fig_ref_re = re.compile(rf"!\[[^\]]*\]\((?:\.\./)?{re.escape(figure_dir_name)}/([^)\s]+)\)")

    for md_path in md_files:
        raw_bytes = md_path.read_bytes()
        raw = raw_bytes.decode("utf-8")
        fenced_masked = mask_fenced_code(raw)
        code_masked = mask_fenced_and_inline_code(raw)

        chapters_meta.append(
            {
                "file": md_path.name,
                "bytes": len(raw_bytes),
                "lines": len(raw.splitlines()),
                "sha256": _sha256_bytes(raw_bytes),
            }
        )
        total_details += len(re.findall(r"<details\b", fenced_masked, flags=re.I))

        sec_positions = [(m.start(), m.group(1)) for m in SECTION_ANCHOR_RE.finditer(fenced_masked)]

        def nearest_section(offset: int) -> str:
            sec = "top"
            for pos, anchor in sec_positions:
                if pos <= offset:
                    sec = anchor
                else:
                    break
            return sec

        display_spans: list[tuple[int, int]] = []
        for dm in DISPLAY_MATH_RE.finditer(code_masked):
            display_spans.append((dm.start(), dm.end()))
            tex_body = raw[dm.start() + 2 : dm.end() - 2]
            tags_in_block = [t.strip() for t in ALL_TAG_RE.findall(tex_body)]
            line_no = raw[: dm.start()].count("\n") + 1
            raw_norm = normalize_equation_raw(tex_body)
            inv_norm = normalize_equation_renumber_invariant(tex_body)
            if not inv_norm:
                raise ValueError(f"Empty equation body after tag strip in {md_path.name}:{line_no}")
            if tags_in_block:
                for tag_val in tags_in_block:
                    tagged_display_eqs.append(
                        {
                            "file": md_path.name,
                            "line": line_no,
                            "section": nearest_section(dm.start()),
                            "tag": tag_val,
                            "is_numeric": bool(NUMERIC_TAG_INNER_RE.fullmatch(tag_val)),
                            "raw_math_sha256": _sha256_text(raw_norm),
                            "invariant_math_sha256": _sha256_text(inv_norm),
                        }
                    )
            else:
                untagged_display_hashes.append(_sha256_text(inv_norm))

        for tm in ALL_TAG_RE.finditer(fenced_masked):
            tag_val = tm.group(1).strip()
            in_disp = any(s <= tm.start() < e for s, e in display_spans)
            all_tags.append(
                {
                    "file": md_path.name,
                    "line": raw[: tm.start()].count("\n") + 1,
                    "tag": tag_val,
                    "is_numeric": bool(NUMERIC_TAG_INNER_RE.fullmatch(tag_val)),
                    "in_display_math": in_disp,
                }
            )

        anchors = list(EXERCISE_ANCHOR_RE.finditer(fenced_masked))
        for idx, am in enumerate(anchors):
            ex_id = am.group(1)
            start = am.start()
            end = anchors[idx + 1].start() if idx + 1 < len(anchors) else len(raw)
            chunk_raw = raw[start:end]
            chunk_fenced = fenced_masked[start:end]
            next_sec = re.search(r"\n#{1,3}\s+", chunk_fenced[1:])
            if next_sec:
                cut = next_sec.start() + 1
                chunk_raw = chunk_raw[:cut]
                chunk_fenced = chunk_fenced[:cut]

            det_matches = list(DETAILS_BLOCK_RE.finditer(chunk_fenced))
            first_det_pos = det_matches[0].start() if det_matches else len(chunk_raw)
            stem_raw = chunk_raw[:first_det_pos].strip()
            hm = EXERCISE_HEADING_RE.search(stem_raw)
            heading_id = hm.group(1) if hm else ""

            drawer_raw_hashes: list[str] = []
            drawer_mig_hashes: list[str] = []
            for dm in det_matches:
                d_raw = chunk_raw[dm.start() : dm.end()]
                drawer_raw_hashes.append(_sha256_text(re.sub(r"\s+", " ", d_raw.strip())))
                # Preserve <summary>...</summary> inside migration drawer hash so summary corruption fails
                drawer_mig_hashes.append(_sha256_text(normalize_exercise_for_migration(d_raw)))

            exercises.append(
                {
                    "file": md_path.name,
                    "line": raw[:start].count("\n") + 1,
                    "section": nearest_section(start),
                    "id": ex_id,
                    "heading_code": heading_id,
                    "details_count": len(det_matches),
                    "raw_chunk_sha256": _sha256_text(re.sub(r"\s+", " ", chunk_raw.strip())),
                    "raw_stem_sha256": _sha256_text(re.sub(r"\s+", " ", stem_raw)),
                    "drawer_raw_sha256s": drawer_raw_hashes,
                    "migration_stem_sha256": _sha256_text(normalize_exercise_for_migration(stem_raw)),
                    "migration_drawers_sha256s": drawer_mig_hashes,
                    "migration_answer_sha256": drawer_mig_hashes[-1] if drawer_mig_hashes else "",
                }
            )

        for fm in fig_ref_re.finditer(fenced_masked):
            figure_bindings.append(
                {
                    "figure": fm.group(1),
                    "chapter": md_path.name,
                    "line": raw[: fm.start()].count("\n") + 1,
                    "section": nearest_section(fm.start()),
                }
            )

    return {
        "chapters": chapters_meta,
        "total_details": total_details,
        "all_tags": all_tags,
        "tagged_display_equations": tagged_display_eqs,
        "untagged_display_count": len(untagged_display_hashes),
        "untagged_display_multiset_sha256": _sha256_bytes(_canonical_json_bytes(sorted(untagged_display_hashes))),
        "untagged_display_hashes": sorted(untagged_display_hashes),
        "exercises": exercises,
        "figure_bindings": figure_bindings,
    }


def extract_repo_state(root: Path, *, git_head_override: str | None = None) -> dict[str, Any]:
    """Programmatically extract full conservation state from ``root``."""
    root = root.resolve()
    git_head, git_date = _detect_git_metadata(root, git_head_override)

    manifest_path = root / "scripts/book_manifest.json"
    book_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_doc_ids = sorted(
        {c["id"] for c in book_manifest.get("chapters", [])}
        | {h["id"] for h in book_manifest.get("research_handbooks", [])}
    )

    zh_inv = _extract_language_markdown_inventory(root, "chapters", "figures")
    en_inv = _extract_language_markdown_inventory(root, "chapters_en", "figures_en")

    handbooks: dict[str, list[dict[str, Any]]] = {}
    for lang, rel_dir in (("zh", "codes/chapters/ch00/research"), ("en", "codes/chapters/ch00/research_en")):
        hdir = root / rel_dir
        items = []
        for hp in sorted(p for p in hdir.glob("*.md") if _is_real_file(p)):
            b = hp.read_bytes()
            items.append({"file": hp.name, "bytes": len(b), "sha256": _sha256_bytes(b)})
        handbooks[lang] = items

    lab_dir = root / "assets/readme/lab"
    labs = []
    for lp in sorted(p for p in lab_dir.glob("*.html") if _is_real_file(p)):
        b = lp.read_bytes()
        labs.append({"file": lp.name, "bytes": len(b), "sha256": _sha256_bytes(b)})

    zh_pngs = {p.name: p for p in sorted((root / "figures").glob("*.png")) if _is_real_file(p)}
    en_pngs = {p.name: p for p in sorted((root / "figures_en").glob("*.png")) if _is_real_file(p)}
    manifest_fig_map = {
        Path(entry["file"]).name: {
            "id": entry["id"],
            "chapter": entry["chapter"],
            "script": entry.get("script", ""),
        }
        for entry in book_manifest.get("figures", [])
    }

    zh_bind_by_fig: dict[str, list[dict[str, Any]]] = {}
    for b in zh_inv["figure_bindings"]:
        zh_bind_by_fig.setdefault(b["figure"], []).append(b)
    en_bind_by_fig: dict[str, list[dict[str, Any]]] = {}
    for b in en_inv["figure_bindings"]:
        en_bind_by_fig.setdefault(b["figure"], []).append(b)

    all_fig_names = sorted(set(zh_pngs) | set(en_pngs) | set(manifest_fig_map))
    figures_records: list[dict[str, Any]] = []
    for fname in all_fig_names:
        zb = zh_pngs[fname].read_bytes() if fname in zh_pngs else None
        eb = en_pngs[fname].read_bytes() if fname in en_pngs else None
        z_binds = zh_bind_by_fig.get(fname, [])
        e_binds = en_bind_by_fig.get(fname, [])
        m_info = manifest_fig_map.get(fname, {})
        figures_records.append(
            {
                "filename": fname,
                "id": m_info.get("id", ""),
                "manifest_chapter": m_info.get("chapter", ""),
                "zh_exists": zb is not None,
                "en_exists": eb is not None,
                "zh_bytes": len(zb) if zb is not None else 0,
                "en_bytes": len(eb) if eb is not None else 0,
                "zh_sha256": _sha256_bytes(zb) if zb is not None else "",
                "en_sha256": _sha256_bytes(eb) if eb is not None else "",
                "zh_chapters": [x["chapter"] for x in z_binds],
                "en_chapters": [x["chapter"] for x in e_binds],
                "zh_sections": [x["section"] for x in z_binds],
                "en_sections": [x["section"] for x in e_binds],
            }
        )

    quant_reports: list[dict[str, Any]] = []
    for qp in sorted(p for p in (root / "codes/chapters").glob("*/reports/figure*.json") if _is_real_file(p)):
        raw_b = qp.read_bytes()
        parsed = json.loads(raw_b.decode("utf-8"))
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError(f"Invalid or empty quantitative report JSON: {qp}")
        quant_reports.append(
            {
                "path": qp.relative_to(root).as_posix(),
                "bytes": len(raw_b),
                "sha256": _sha256_bytes(raw_b),
                "canonical_sha256": _sha256_bytes(_canonical_json_bytes(parsed)),
            }
        )

    stub_files: list[dict[str, Any]] = []
    todos: list[dict[str, Any]] = []
    for sp in sorted(p for p in (root / "codes/chapters").glob("*/student/stubs.py") if _is_real_file(p)):
        raw_b = sp.read_bytes()
        src = raw_b.decode("utf-8")
        tree = ast.parse(src, filename=str(sp))
        rel_sp = sp.relative_to(root).as_posix()
        file_todo_names: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("todo_"):
                pos_args = [a.arg for a in node.args.args]
                kw_args = [a.arg for a in node.args.kwonlyargs]
                # Require a direct top-level raise StudentTodoError(...) in node.body (not dead-code `if False:`)
                raises_todo = any(
                    isinstance(stmt, ast.Raise)
                    and stmt.exc is not None
                    and "StudentTodoError" in ast.unparse(stmt.exc)
                    for stmt in node.body
                )
                file_todo_names.append(node.name)
                todos.append(
                    {
                        "file": rel_sp,
                        "name": node.name,
                        "args": pos_args,
                        "kwonlyargs": kw_args,
                        "raises_student_todo_error": raises_todo,
                    }
                )
        stub_files.append(
            {
                "path": rel_sp,
                "sha256": _sha256_bytes(raw_b),
                "todo_count": len(file_todo_names),
            }
        )

    synth_manifests = sorted(
        p for p in (root / "codes/chapters").glob("ch*/audio/MANIFEST.json") if _is_real_file(p)
    )
    rec_manifest_path = root / "assets/audio/real_voice/MANIFEST.json"
    audio_files: list[dict[str, Any]] = []
    gain_groups: set[str] = set()
    declared_wav_paths: set[str] = set()

    for mp in synth_manifests:
        mdata = json.loads(mp.read_text(encoding="utf-8"))
        chap = mdata["chapter"]
        for entry in mdata["files"]:
            wname = entry.get("filename", entry.get("file"))
            wpath = mp.with_name(wname)
            rel_w = wpath.relative_to(root).as_posix()
            declared_wav_paths.add(rel_w)
            raw_w = wpath.read_bytes()
            with wave.open(str(wpath), "rb") as wf:
                rate, ch, width, frames = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
            grp = f"{chap}/{entry.get('group', 'all')}"
            gain_groups.add(grp)
            audio_files.append(
                {
                    "path": rel_w,
                    "kind": "synthetic",
                    "group": grp,
                    "bytes": len(raw_w),
                    "sha256": _sha256_bytes(raw_w),
                    "manifest_sha256": entry["sha256"],
                    "rate": rate,
                    "channels": ch,
                    "sampwidth": width,
                    "frames": frames,
                }
            )

    rec_data = json.loads(rec_manifest_path.read_text(encoding="utf-8"))
    for entry in rec_data["clips"]:
        wname = entry["file"]
        wpath = rec_manifest_path.with_name(wname)
        rel_w = wpath.relative_to(root).as_posix()
        declared_wav_paths.add(rel_w)
        raw_w = wpath.read_bytes()
        with wave.open(str(wpath), "rb") as wf:
            rate, ch, width, frames = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        audio_files.append(
            {
                "path": rel_w,
                "kind": "recorded",
                "group": "real_voice",
                "bytes": len(raw_w),
                "sha256": _sha256_bytes(raw_w),
                "manifest_sha256": entry["sha256"],
                "rate": rate,
                "channels": ch,
                "sampwidth": width,
                "frames": frames,
            }
        )

    disk_wav_paths = sorted(
        p.relative_to(root).as_posix()
        for p in list((root / "codes/chapters").glob("*/audio/*.wav"))
        + list((root / "assets/audio/real_voice").glob("*.wav"))
        if _is_real_file(p)
    )

    lock_path = root / "codes/chapters/ch00/SOURCES.lock.json"
    lock_raw = lock_path.read_bytes()
    lock_json = json.loads(lock_raw.decode("utf-8"))
    lock_repos = [
        {
            "id": r["id"],
            "name": r["name"],
            "url": r["url"],
            "fetch_status": r.get("fetch_status", ""),
            "commit_sha": r.get("commit_sha", ""),
        }
        for r in lock_json.get("repositories", [])
    ]

    paper_path = root / "reports/paper_readings.tsv"
    paper_rows: list[dict[str, str]] = []
    with paper_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            paper_rows.append(
                {
                    "zh": row["zh"],
                    "en": row["en"],
                    "reference": row["reference"],
                    "reading_sha256": row["reading_sha256"],
                }
            )

    catalog_path = root / "reports/catalog_readings.tsv"
    catalog_rows: list[dict[str, str]] = []
    with catalog_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            catalog_rows.append(
                {
                    "id": row["id"],
                    "zh": row["zh"],
                    "en": row["en"],
                    "name": row["name"],
                    "reading_sha256": row["reading_sha256"],
                }
            )

    claim_path = root / "reports/claim_readings.json"
    claim_json = json.loads(claim_path.read_text(encoding="utf-8"))
    claim_rows: list[dict[str, Any]] = []
    for item in claim_json.get("claims", []):
        claim_rows.append(
            {
                "id": item["id"],
                "document": item["document"],
                "reference": item["reference"],
                "reading_sha256": item["reading_sha256"],
                "text_sha256": item["text_sha256"],
            }
        )

    zh_num_tags = sum(1 for t in zh_inv["all_tags"] if t["is_numeric"])
    zh_sym_tags = sum(1 for t in zh_inv["all_tags"] if not t["is_numeric"])
    en_num_tags = sum(1 for t in en_inv["all_tags"] if t["is_numeric"])
    en_sym_tags = sum(1 for t in en_inv["all_tags"] if not t["is_numeric"])
    synth_wav_count = sum(1 for a in audio_files if a["kind"] == "synthetic")
    rec_wav_count = sum(1 for a in audio_files if a["kind"] == "recorded")

    summary_counts = {
        "chapters_zh": len(zh_inv["chapters"]),
        "chapters_en": len(en_inv["chapters"]),
        "manifest_chapters": len(book_manifest.get("chapters", [])),
        "research_handbooks_zh": len(handbooks["zh"]),
        "research_handbooks_en": len(handbooks["en"]),
        "browser_labs": len(labs),
        "equation_tags_total_zh": len(zh_inv["all_tags"]),
        "equation_tags_numeric_zh": zh_num_tags,
        "equation_tags_symbolic_zh": zh_sym_tags,
        "equation_tags_total_en": len(en_inv["all_tags"]),
        "equation_tags_numeric_en": en_num_tags,
        "equation_tags_symbolic_en": en_sym_tags,
        "display_equations_tagged_zh": len(zh_inv["tagged_display_equations"]),
        "display_equations_untagged_zh": zh_inv["untagged_display_count"],
        "display_equations_tagged_en": len(en_inv["tagged_display_equations"]),
        "display_equations_untagged_en": en_inv["untagged_display_count"],
        "exercises_zh": len(zh_inv["exercises"]),
        "exercises_en": len(en_inv["exercises"]),
        "details_total_zh": zh_inv["total_details"],
        "details_total_en": en_inv["total_details"],
        "student_stub_files": len(stub_files),
        "student_todos": len(todos),
        "figures_zh": len(zh_pngs),
        "figures_en": len(en_pngs),
        "figures_manifest": len(book_manifest.get("figures", [])),
        "quant_reports": len(quant_reports),
        "audio_synthetic_manifests": len(synth_manifests),
        "audio_gain_groups": len(gain_groups),
        "audio_synthetic_wavs": synth_wav_count,
        "audio_recorded_wavs": rec_wav_count,
        # Fixed conservation scope: 112 chapter reference WAVs + 9 LibriVox recorded clips = 121
        # (the additional 18 downloaded real-speech source masters under assets/audio/real_voice/downloaded/
        # are audited separately by scripts/audit_audio_inventory.py; do not alter this count or
        # reports/phase2_conservation_batch5.json signatures will break).
        "audio_total_wavs": len(audio_files),
        "lockfile_repositories": len(lock_repos),
        "evidence_paper_readings": len(paper_rows),
        "evidence_catalog_readings": len(catalog_rows),
        "evidence_claim_readings": len(claim_rows),
        "evidence_locks_total": len(paper_rows) + len(catalog_rows) + len(claim_rows),
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "baseline_git_head": git_head,
        "baseline_commit_date": git_date,
        "summary_counts": summary_counts,
        "manifest_doc_ids": manifest_doc_ids,
        "zh": zh_inv,
        "en": en_inv,
        "handbooks": handbooks,
        "browser_labs": labs,
        "figures": figures_records,
        "quant_reports": quant_reports,
        "student_stubs": {
            "files": stub_files,
            "todos": todos,
        },
        "audio": {
            "synthetic_manifest_count": len(synth_manifests),
            "gain_group_count": len(gain_groups),
            "gain_groups": sorted(gain_groups),
            "declared_wav_paths": sorted(declared_wav_paths),
            "disk_wav_paths": disk_wav_paths,
            "files": audio_files,
        },
        "sources_lock": {
            "sha256": _sha256_bytes(lock_raw),
            "repositories": lock_repos,
        },
        "evidence_locks": {
            "paper_readings": paper_rows,
            "catalog_readings": catalog_rows,
            "claim_readings": claim_rows,
        },
    }

    pending_external_fixes: dict[str, Any] = {}
    pending_fig_anomalies: dict[str, Any] = {}
    for frec in figures_records:
        if not (
            frec["zh_exists"]
            and frec["en_exists"]
            and len(frec["zh_chapters"]) == 1
            and len(frec["en_chapters"]) == 1
            and frec["zh_chapters"][0] == frec["en_chapters"][0] == frec["manifest_chapter"]
        ):
            pending_fig_anomalies[frec["filename"]] = {
                "zh_chapters": frec["zh_chapters"],
                "en_chapters": frec["en_chapters"],
                "manifest_chapter": frec["manifest_chapter"],
            }
    if pending_fig_anomalies:
        pending_external_fixes["figures"] = pending_fig_anomalies

    pr_oob_count = 0
    pr_syntax_or_missing = False
    _pr_line_cache: dict[str, int | None] = {}
    for row in paper_rows:
        for col in ("zh", "en"):
            loc = row.get(col, "")
            m_loc = LOCATOR_PATH_LINE_RE.match(loc)
            if not m_loc:
                pr_syntax_or_missing = True
                continue
            rel_p, s_str, e_str = m_loc.group(1), m_loc.group(2), m_loc.group(3)
            if rel_p not in _pr_line_cache:
                fp = root / rel_p
                _pr_line_cache[rel_p] = len(fp.read_text(encoding="utf-8").splitlines()) if _is_real_file(fp) else None
            max_l = _pr_line_cache[rel_p]
            if max_l is None:
                pr_syntax_or_missing = True
                continue
            st_l = int(s_str)
            en_l = int(e_str) if e_str else st_l
            if st_l < 1 or en_l < st_l:
                pr_syntax_or_missing = True
            elif en_l > max_l:
                pr_oob_count += 1
    if pr_oob_count > 0 and not pr_syntax_or_missing:
        pending_external_fixes["paper_readings_out_of_range"] = {
            "out_of_range_count": pr_oob_count,
            "tsv_sha256": _sha256_bytes(paper_path.read_bytes()),
        }
    if pending_external_fixes:
        payload["known_pending_external_fixes"] = pending_external_fixes

    payload["fingerprint_sha256"] = compute_payload_fingerprint(payload)
    return payload


def _parse_source_to_targets(mapping_json: dict[str, Any] | None) -> dict[str, set[str]]:
    source_to_targets: dict[str, set[str]] = {}
    if mapping_json and isinstance(mapping_json.get("option_c_chapters"), list):
        for row in mapping_json["option_c_chapters"]:
            new_file = row.get("new_file", "")
            for raw_src in row.get("old_sources", []):
                m = re.match(r"^(\d{2}[a-z]?_[a-z0-9-]+\.md)\b", raw_src.strip())
                if m and new_file:
                    source_to_targets.setdefault(m.group(1), set()).add(new_file)
    return source_to_targets


def _build_allowed_figure_targets(
    baseline_figures: list[dict[str, Any]],
    mapping_json: dict[str, Any] | None,
) -> dict[str, set[str]]:
    """Derive allowed target chapter filenames per figure from baseline + Option C mapping JSON."""
    source_to_targets = _parse_source_to_targets(mapping_json)
    allowed: dict[str, set[str]] = {}
    for fig in baseline_figures:
        fname = fig["filename"]
        orig_ch = fig["manifest_chapter"]
        targets = {orig_ch}
        if orig_ch in source_to_targets:
            if orig_ch == "10_sft-preference-and-audio-rl.md":
                sec = fig["zh_sections"][0] if fig.get("zh_sections") else ""
                if re.match(r"^sec-10-[123]\b", sec):
                    targets.add("12_multimodal-sft-and-preference.md")
                else:
                    targets.add("13_audio-reinforcement-learning.md")
            elif orig_ch == "00_math-foundations.md":
                targets.add("00_math-foundations.md")
            else:
                targets |= source_to_targets[orig_ch]
        allowed[fname] = targets
    return allowed


def _build_allowed_exercise_targets(
    baseline_exercises: list[dict[str, Any]],
    mapping_json: dict[str, Any] | None,
) -> dict[tuple[str, tuple[str, ...]], set[str]]:
    """Derive allowed target chapter filenames for each normalized exercise content signature."""
    source_to_targets = _parse_source_to_targets(mapping_json)
    allowed: dict[tuple[str, tuple[str, ...]], set[str]] = {}
    for ex in baseline_exercises:
        sig = (ex["migration_stem_sha256"], tuple(ex["migration_drawers_sha256s"]))
        orig_ch = ex["file"]
        targets = {orig_ch}
        if orig_ch in source_to_targets:
            if orig_ch == "10_sft-preference-and-audio-rl.md":
                m_num = re.match(r"^e10-(\d{2})$", ex["id"])
                ex_no = int(m_num.group(1)) if m_num else 0
                if 1 <= ex_no <= 10:
                    targets.add("12_multimodal-sft-and-preference.md")
                else:
                    targets.add("13_audio-reinforcement-learning.md")
            elif orig_ch == "00_math-foundations.md":
                targets.add("00_math-foundations.md")
            else:
                targets |= source_to_targets[orig_ch]
        allowed.setdefault(sig, set()).update(targets)
    return allowed


def _build_allowed_rel_path_targets(mapping_json: dict[str, Any] | None) -> dict[str, set[str]]:
    """Map baseline relative chapter paths (chapters/*.md, chapters_en/*.md) to allowed target paths."""
    source_to_targets = _parse_source_to_targets(mapping_json)
    out: dict[str, set[str]] = {}
    for old_fn, new_fns in source_to_targets.items():
        for prefix in ("chapters", "chapters_en"):
            old_rel = f"{prefix}/{old_fn}"
            out[old_rel] = {old_rel} | {f"{prefix}/{nf}" for nf in new_fns}
    return out


def _build_allowed_doc_id_targets(
    baseline: dict[str, Any],
    current: dict[str, Any],
    mapping_json: dict[str, Any] | None,
) -> dict[str, set[str]]:
    """Map baseline manifest document IDs (e.g. ch05) to allowed target document IDs (e.g. {ch05, ch04})."""
    source_to_targets = _parse_source_to_targets(mapping_json)

    def _fn_to_doc_id(fn: str) -> str | None:
        if fn == "00_overview.md":
            return "overview"
        if fn == "00a_quickstart.md":
            return "quickstart"
        m = CHAPTER_RAW_PREFIX_RE.match(fn)
        if not m:
            return None
        if fn.endswith("_appendix-symbols-math.md"):
            return "appendix_a"
        if fn.endswith("_appendix-guide.md"):
            return "appendix_b"
        if fn.endswith("_appendix-advanced-math.md"):
            return "appendix_c"
        p = m.group(1)
        return f"ch{p}"

    valid_cur_ids = set(current.get("manifest_doc_ids", []))
    allowed: dict[str, set[str]] = {did: {did} for did in baseline.get("manifest_doc_ids", [])}
    for ch_rec in baseline.get("zh", {}).get("chapters", []):
        old_fn = ch_rec["file"]
        old_did = _fn_to_doc_id(old_fn)
        if not old_did:
            continue
        targets = allowed.setdefault(old_did, {old_did})
        for new_fn in source_to_targets.get(old_fn, set()):
            new_did = _fn_to_doc_id(new_fn)
            if new_did and (not valid_cur_ids or new_did in valid_cur_ids):
                targets.add(new_did)
    return allowed


def _validate_approved_deltas(
    approved_deltas: dict[str, Any],
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> list[str]:
    """Fail closed if approved_deltas contains unknown keys or bogus ungrounded placeholder IDs."""
    errs: list[str] = []
    unknown_keys = sorted(set(approved_deltas) - ALLOWED_APPROVED_DELTA_KEYS)
    if unknown_keys:
        errs.append(f"Unknown keys in approved_deltas: {unknown_keys}")

    known_figs = (
        {f["filename"] for f in baseline["figures"]}
        | {f["id"] for f in baseline["figures"] if f.get("id")}
        | {r["path"] for r in baseline["quant_reports"]}
    )
    for item in approved_deltas.get("figures", []):
        if item not in known_figs:
            errs.append(f"approved_deltas['figures'] references unknown figure/report {item!r}")

    fig_locks = approved_deltas.get("figure_locks")
    if fig_locks is not None:
        if not isinstance(fig_locks, dict):
            errs.append("approved_deltas['figure_locks'] must be a dict keyed by figure filename")
        else:
            known_fig_fnames = {f["filename"] for f in baseline["figures"]}
            for fn, lk in sorted(fig_locks.items()):
                if fn not in known_fig_fnames or fn not in set(approved_deltas.get("figures", [])):
                    errs.append(f"figure_locks key {fn!r} must be an approved figure filename")
                elif not (
                    isinstance(lk, dict)
                    and set(lk.keys()) == {"zh_sha256", "en_sha256"}
                    and SHA256_HEX_RE.fullmatch(str(lk.get("zh_sha256", "")))
                    and SHA256_HEX_RE.fullmatch(str(lk.get("en_sha256", "")))
                ):
                    errs.append(f"figure_locks[{fn!r}] must pin 64-hex zh_sha256 and en_sha256")

    qrep_locks = approved_deltas.get("quant_report_locks")
    if qrep_locks is not None:
        if not isinstance(qrep_locks, dict):
            errs.append("approved_deltas['quant_report_locks'] must be a dict keyed by quant report path")
        else:
            known_qrep_paths = {r["path"] for r in baseline["quant_reports"]}
            for qp, sha in sorted(qrep_locks.items()):
                if qp not in known_qrep_paths or qp not in set(approved_deltas.get("figures", [])):
                    errs.append(f"quant_report_locks key {qp!r} must be an approved quant report path")
                elif not SHA256_HEX_RE.fullmatch(str(sha)):
                    errs.append(f"quant_report_locks[{qp!r}] must be a 64-hex canonical_sha256")

    if bool(approved_deltas.get("figures")):
        locked_fig_keys = set(fig_locks.keys()) if isinstance(fig_locks, dict) else set()
        locked_qrep_keys = set(qrep_locks.keys()) if isinstance(qrep_locks, dict) else set()
        if locked_fig_keys & locked_qrep_keys:
            errs.append("figure_locks and quant_report_locks keys must be disjoint")
        if (locked_fig_keys | locked_qrep_keys) != set(approved_deltas.get("figures", [])):
            errs.append(
                "approved_deltas['figures'] requires every entry to be pinned in figure_locks or quant_report_locks"
            )

    known_eqs = (
        {t["tag"] for t in baseline["zh"]["all_tags"]}
        | {t["tag"] for t in current["zh"]["all_tags"]}
    )
    for item in approved_deltas.get("equations", []):
        if item not in known_eqs:
            errs.append(f"approved_deltas['equations'] references unknown equation tag {item!r}")

    eq_locks = approved_deltas.get("equation_locks")
    if bool(approved_deltas.get("equations")) and eq_locks is None:
        errs.append("approved_deltas['equations'] requires matching approved_deltas['equation_locks']")
    if eq_locks is not None:
        if not isinstance(eq_locks, dict):
            errs.append("approved_deltas['equation_locks'] must be a dict keyed by current equation tag")
        else:
            if set(eq_locks.keys()) != set(approved_deltas.get("equations", [])):
                errs.append("approved_deltas['equation_locks'] keys must match approved_deltas['equations'] exactly")
            cur_tags = {e["tag"] for e in current["zh"]["tagged_display_equations"]}
            for etag, lk in sorted(eq_locks.items()):
                if etag not in cur_tags:
                    errs.append(f"equation_locks key {etag!r} not found in current tagged equations")
                if not isinstance(lk, dict):
                    errs.append(f"equation_locks[{etag!r}] must be an object")
                    continue
                _allowed_eq_keys = frozenset({
                    "file", "zh_invariant_math_sha256", "en_invariant_math_sha256", "reason",
                })
                _extra_eq = sorted(set(lk.keys()) - _allowed_eq_keys)
                if _extra_eq:
                    errs.append(f"equation_locks[{etag!r}] has unknown keys: {_extra_eq}")
                for sha_k in ("zh_invariant_math_sha256", "en_invariant_math_sha256"):
                    if not SHA256_HEX_RE.fullmatch(str(lk.get(sha_k, ""))):
                        errs.append(f"equation_locks[{etag!r}].{sha_k} is not a 64-hex SHA-256")
                if not str(lk.get("file", "")).endswith(".md") or not str(lk.get("reason", "")).strip():
                    errs.append(f"equation_locks[{etag!r}] missing valid file or non-empty reason")

    known_untagged = set(baseline["zh"]["untagged_display_hashes"]) | set(baseline["en"]["untagged_display_hashes"])
    for item in approved_deltas.get("untagged_equations", []):
        if item not in known_untagged:
            errs.append(f"approved_deltas['untagged_equations'] references unknown baseline hash {item!r}")

    if bool(approved_deltas.get("untagged_equations")) and "added_untagged_equations" not in approved_deltas:
        errs.append("approved_deltas['untagged_equations'] requires matching approved_deltas['added_untagged_equations']")
    if "added_untagged_equations" in approved_deltas:
        added_un = approved_deltas.get("added_untagged_equations")
        if not isinstance(added_un, list):
            errs.append("approved_deltas['added_untagged_equations'] must be a list of 64-hex SHA-256 digests")
        else:
            cur_untagged_all = set(current["zh"]["untagged_display_hashes"]) | set(current["en"]["untagged_display_hashes"])
            for item in added_un:
                if not SHA256_HEX_RE.fullmatch(str(item)):
                    errs.append(f"approved_deltas['added_untagged_equations'] contains non-SHA256 entry {item!r}")
                elif item not in cur_untagged_all:
                    errs.append(f"approved_deltas['added_untagged_equations'] references absent current hash {item!r}")

    known_exs = (
        {e["id"] for e in baseline["zh"]["exercises"]}
        | {e["id"] for e in current["zh"]["exercises"]}
    )
    for item in approved_deltas.get("exercises", []):
        if item not in known_exs:
            errs.append(f"approved_deltas['exercises'] references unknown exercise ID {item!r}")

    known_stubs = {f["path"] for f in baseline["student_stubs"]["files"]}
    for item in approved_deltas.get("student_stubs", []):
        if item not in known_stubs:
            errs.append(f"approved_deltas['student_stubs'] references unknown stub path {item!r}")

    known_wavs = {w["path"] for w in baseline["audio"]["files"]}
    for item in approved_deltas.get("audio", []):
        if item not in known_wavs:
            errs.append(f"approved_deltas['audio'] references unknown WAV path {item!r}")

    stub_locks = approved_deltas.get("student_stub_locks")
    if bool(approved_deltas.get("student_stubs")) and stub_locks is None:
        errs.append("approved_deltas['student_stubs'] requires matching approved_deltas['student_stub_locks']")
    if stub_locks is not None:
        if not isinstance(stub_locks, dict) or set(stub_locks.keys()) != set(approved_deltas.get("student_stubs", [])):
            errs.append("student_stub_locks keys must match approved_deltas['student_stubs'] exactly")
        else:
            for sp, sha in sorted(stub_locks.items()):
                if not SHA256_HEX_RE.fullmatch(str(sha)):
                    errs.append(f"student_stub_locks[{sp!r}] is not a 64-hex SHA-256")

    aud_locks = approved_deltas.get("audio_locks")
    if bool(approved_deltas.get("audio")) and aud_locks is None:
        errs.append("approved_deltas['audio'] requires matching approved_deltas['audio_locks']")
    if aud_locks is not None:
        if not isinstance(aud_locks, dict) or set(aud_locks.keys()) != set(approved_deltas.get("audio", [])):
            errs.append("audio_locks keys must match approved_deltas['audio'] exactly")
        else:
            for wp, sha in sorted(aud_locks.items()):
                if not SHA256_HEX_RE.fullmatch(str(sha)):
                    errs.append(f"audio_locks[{wp!r}] is not a 64-hex SHA-256")

    known_claims = {c["id"] for c in baseline["evidence_locks"]["claim_readings"]}
    for item in approved_deltas.get("claims", []):
        if item not in known_claims:
            errs.append(f"approved_deltas['claims'] references unknown claim ID {item!r}")

    known_papers = {p["reference"] for p in baseline["evidence_locks"]["paper_readings"]}
    for item in approved_deltas.get("paper_readings", []):
        if item not in known_papers:
            errs.append(f"approved_deltas['paper_readings'] references unknown paper reference {item!r}")

    ex_locks = approved_deltas.get("exercise_locks")
    if bool(approved_deltas.get("exercises")) and ex_locks is None:
        errs.append("approved_deltas['exercises'] requires matching approved_deltas['exercise_locks']")
    if ex_locks is not None:
        if not isinstance(ex_locks, dict):
            errs.append("approved_deltas['exercise_locks'] must be a dict keyed by new exercise ID")
        else:
            if set(ex_locks.keys()) != set(approved_deltas.get("exercises", [])):
                errs.append("approved_deltas['exercise_locks'] keys must match approved_deltas['exercises'] exactly")
            b_ex_ids = {e["id"] for e in baseline["zh"]["exercises"]}
            c_ex_ids = {e["id"] for e in current["zh"]["exercises"]}
            seen_old_ids: set[str] = set()
            for new_id, lk in sorted(ex_locks.items()):
                if new_id not in c_ex_ids:
                    errs.append(f"exercise_locks key {new_id!r} not found in current exercises")
                if not isinstance(lk, dict):
                    errs.append(f"exercise_locks[{new_id!r}] must be an object")
                    continue
                _allowed_ex_keys = frozenset({
                    "old_id", "old_file", "new_file",
                    "zh_raw_chunk_sha256", "en_raw_chunk_sha256", "reason",
                })
                _extra_ex = sorted(set(lk.keys()) - _allowed_ex_keys)
                if _extra_ex:
                    errs.append(f"exercise_locks[{new_id!r}] has unknown keys: {_extra_ex}")
                old_id = lk.get("old_id", "")
                if old_id not in b_ex_ids:
                    errs.append(f"exercise_locks[{new_id!r}].old_id {old_id!r} not found in baseline exercises")
                if old_id in seen_old_ids:
                    errs.append(f"Duplicate old_id {old_id!r} in exercise_locks")
                seen_old_ids.add(old_id)
                for sha_k in ("zh_raw_chunk_sha256", "en_raw_chunk_sha256"):
                    if not SHA256_HEX_RE.fullmatch(str(lk.get(sha_k, ""))):
                        errs.append(f"exercise_locks[{new_id!r}].{sha_k} is not a 64-hex SHA-256")
                if not str(lk.get("reason", "")).strip():
                    errs.append(f"exercise_locks[{new_id!r}] missing non-empty reason")

    cl_locks = approved_deltas.get("claim_locks")
    if bool(approved_deltas.get("claims")) and cl_locks is None:
        errs.append("approved_deltas['claims'] requires matching approved_deltas['claim_locks']")
    if cl_locks is not None:
        if not isinstance(cl_locks, dict):
            errs.append("approved_deltas['claim_locks'] must be a dict keyed by claim ID")
        else:
            b_claims_map = {c["id"]: c for c in baseline["evidence_locks"]["claim_readings"]}
            changed_text_claims = {
                cid for cid, lk in cl_locks.items() if isinstance(lk, dict) and bool(lk.get("text_sha256_changed"))
            }
            if changed_text_claims != set(approved_deltas.get("claims", [])):
                errs.append(
                    "approved_deltas['claims'] must match claim_locks entries with text_sha256_changed=true exactly"
                )
            for cid, lk in sorted(cl_locks.items()):
                if cid not in known_claims:
                    errs.append(f"claim_locks references unknown claim ID {cid!r}")
                    continue
                if not isinstance(lk, dict):
                    errs.append(f"claim_locks[{cid!r}] must be an object")
                    continue
                _allowed_cl_keys = frozenset({
                    "old_document", "new_document", "reading_sha256",
                    "text_sha256", "text_sha256_changed", "reason",
                })
                _extra_cl = sorted(set(lk.keys()) - _allowed_cl_keys)
                if _extra_cl:
                    errs.append(f"claim_locks[{cid!r}] has unknown keys: {_extra_cl}")
                b_cl_orig = b_claims_map[cid]
                if lk.get("old_document") != b_cl_orig["document"]:
                    errs.append(
                        f"claim_locks[{cid!r}].old_document {lk.get('old_document')!r} != baseline {b_cl_orig['document']!r}"
                    )
                if not SHA256_HEX_RE.fullmatch(str(lk.get("reading_sha256", ""))):
                    errs.append(f"claim_locks[{cid!r}].reading_sha256 is not a 64-hex SHA-256")
                tsha = lk.get("text_sha256", {})
                if not (
                    isinstance(tsha, dict)
                    and SHA256_HEX_RE.fullmatch(str(tsha.get("zh", "")))
                    and SHA256_HEX_RE.fullmatch(str(tsha.get("en", "")))
                ):
                    errs.append(f"claim_locks[{cid!r}].text_sha256 must have valid 64-hex zh/en digests")
                elif bool(lk.get("text_sha256_changed")) != (tsha != b_cl_orig.get("text_sha256")):
                    errs.append(f"claim_locks[{cid!r}].text_sha256_changed does not match baseline text_sha256 delta")
                if not str(lk.get("reason", "")).strip():
                    errs.append(f"claim_locks[{cid!r}] missing non-empty reason")

    p_locks = approved_deltas.get("paper_locks")
    if bool(approved_deltas.get("paper_readings")) and p_locks is None:
        errs.append("approved_deltas['paper_readings'] requires matching approved_deltas['paper_locks']")
    if p_locks is not None:
        if not isinstance(p_locks, list):
            errs.append("approved_deltas['paper_locks'] must be a list of locked paper row objects")
        else:
            b_paper_list = baseline["evidence_locks"]["paper_readings"]
            lock_refs = {str(item.get("reference", "")) for item in p_locks if isinstance(item, dict)}
            if lock_refs != set(approved_deltas.get("paper_readings", [])):
                errs.append("paper_locks reference set must match approved_deltas['paper_readings'] exactly")
            seen_p_indices: set[int] = set()
            for idx_item, lk in enumerate(p_locks):
                if not isinstance(lk, dict):
                    errs.append(f"paper_locks[{idx_item}] must be an object")
                    continue
                _allowed_p_keys = frozenset({
                    "index", "reference", "old_zh", "old_en",
                    "new_zh", "new_en", "reading_sha256", "reason",
                })
                _extra_p = sorted(set(lk.keys()) - _allowed_p_keys)
                if _extra_p:
                    errs.append(f"paper_locks[{idx_item}] has unknown keys: {_extra_p}")
                raw_idx = lk.get("index")
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not (0 <= raw_idx < len(b_paper_list)):
                    errs.append(f"paper_locks[{idx_item}].index {raw_idx!r} out of range")
                    continue
                if raw_idx in seen_p_indices:
                    errs.append(f"Duplicate index {raw_idx} in paper_locks")
                seen_p_indices.add(raw_idx)
                b_prow = b_paper_list[raw_idx]
                if lk.get("reference") not in known_papers or lk.get("reference") != b_prow["reference"]:
                    errs.append(
                        f"paper_locks[{idx_item}] reference {lk.get('reference')!r} != baseline[{raw_idx}] {b_prow['reference']!r}"
                    )
                if lk.get("old_zh") != b_prow["zh"] or lk.get("old_en") != b_prow["en"]:
                    errs.append(
                        f"paper_locks[{idx_item}] old_zh/old_en ({lk.get('old_zh')!r}, {lk.get('old_en')!r}) "
                        f"!= baseline[{raw_idx}] ({b_prow['zh']!r}, {b_prow['en']!r})"
                    )
                if not SHA256_HEX_RE.fullmatch(str(lk.get("reading_sha256", ""))):
                    errs.append(f"paper_locks[{idx_item}].reading_sha256 is not a 64-hex SHA-256")
                if not str(lk.get("reason", "")).strip():
                    errs.append(f"paper_locks[{idx_item}] missing non-empty reason")

    add_p_refs = approved_deltas.get("added_paper_readings")
    add_p_locks = approved_deltas.get("added_paper_locks")
    if bool(add_p_refs) and add_p_locks is None:
        errs.append("approved_deltas['added_paper_readings'] requires matching approved_deltas['added_paper_locks']")
    if add_p_locks is not None:
        if not isinstance(add_p_locks, list):
            errs.append("approved_deltas['added_paper_locks'] must be a list of locked added paper row objects")
        else:
            c_paper_list = current["evidence_locks"]["paper_readings"]
            add_lock_refs = {str(item.get("reference", "")) for item in add_p_locks if isinstance(item, dict)}
            if add_lock_refs != set(add_p_refs or []):
                errs.append("added_paper_locks reference set must match approved_deltas['added_paper_readings'] exactly")
            seen_add_indices: set[int] = set()
            for idx_item, lk in enumerate(add_p_locks):
                if not isinstance(lk, dict):
                    errs.append(f"added_paper_locks[{idx_item}] must be an object")
                    continue
                _allowed_ap_keys = frozenset({
                    "index", "reference", "zh", "en", "reading_sha256", "reason",
                })
                _extra_ap = sorted(set(lk.keys()) - _allowed_ap_keys)
                if _extra_ap:
                    errs.append(f"added_paper_locks[{idx_item}] has unknown keys: {_extra_ap}")
                raw_idx = lk.get("index")
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not (0 <= raw_idx < len(c_paper_list)):
                    errs.append(f"added_paper_locks[{idx_item}].index {raw_idx!r} out of range for paper_readings (len={len(c_paper_list)})")
                    continue
                if raw_idx in seen_add_indices:
                    errs.append(f"Duplicate index {raw_idx} in added_paper_locks")
                seen_add_indices.add(raw_idx)
                for loc_col in ("zh", "en"):
                    if not LOCATOR_PATH_LINE_RE.match(str(lk.get(loc_col, ""))):
                        errs.append(f"added_paper_locks[{idx_item}].{loc_col} has invalid path:line locator")
                if not SHA256_HEX_RE.fullmatch(str(lk.get("reading_sha256", ""))):
                    errs.append(f"added_paper_locks[{idx_item}].reading_sha256 is not a 64-hex SHA-256")
                if not str(lk.get("reason", "")).strip():
                    errs.append(f"added_paper_locks[{idx_item}] missing non-empty reason")

    known_catalogs = {r["id"]: r for r in baseline["evidence_locks"]["catalog_readings"]}
    for item in approved_deltas.get("catalog_readings", []):
        if item not in known_catalogs:
            errs.append(f"approved_deltas['catalog_readings'] references unknown catalog ID {item!r}")

    cat_locks = approved_deltas.get("catalog_locks")
    if "catalog_readings" in approved_deltas and cat_locks is None:
        errs.append("approved_deltas['catalog_readings'] requires matching approved_deltas['catalog_locks']")
    if cat_locks is not None:
        if not isinstance(cat_locks, dict):
            errs.append("approved_deltas['catalog_locks'] must be a dict keyed by catalog ID")
        else:
            if "catalog_readings" in approved_deltas and set(cat_locks.keys()) != set(
                approved_deltas.get("catalog_readings", [])
            ):
                errs.append("catalog_locks keys must match approved_deltas['catalog_readings'] exactly")
            for cid, lk in sorted(cat_locks.items()):
                if cid not in known_catalogs:
                    errs.append(f"catalog_locks references unknown catalog ID {cid!r}")
                    continue
                if not isinstance(lk, dict):
                    errs.append(f"catalog_locks[{cid!r}] must be an object")
                    continue
                _allowed_cat_keys = frozenset({
                    "name", "old_zh", "old_en", "old_reading_sha256",
                    "zh", "en", "reading_sha256", "reason",
                })
                _extra_cat = sorted(set(lk.keys()) - _allowed_cat_keys)
                if _extra_cat:
                    errs.append(f"catalog_locks[{cid!r}] has unknown keys: {_extra_cat}")
                b_crow = known_catalogs[cid]
                if lk.get("name") != b_crow["name"]:
                    errs.append(
                        f"catalog_locks[{cid!r}].name {lk.get('name')!r} != baseline {b_crow['name']!r}"
                    )
                if lk.get("old_zh") != b_crow["zh"] or lk.get("old_en") != b_crow["en"]:
                    errs.append(
                        f"catalog_locks[{cid!r}] old_zh/old_en ({lk.get('old_zh')!r}, {lk.get('old_en')!r}) "
                        f"!= baseline ({b_crow['zh']!r}, {b_crow['en']!r})"
                    )
                if lk.get("old_reading_sha256") != b_crow["reading_sha256"]:
                    errs.append(
                        f"catalog_locks[{cid!r}].old_reading_sha256 {lk.get('old_reading_sha256')!r} "
                        f"!= baseline {b_crow['reading_sha256']!r}"
                    )
                for loc_col in ("zh", "en"):
                    if not LOCATOR_PATH_LINE_RE.match(str(lk.get(loc_col, ""))):
                        errs.append(f"catalog_locks[{cid!r}].{loc_col} has invalid path:line locator")
                if not SHA256_HEX_RE.fullmatch(str(lk.get("reading_sha256", ""))):
                    errs.append(f"catalog_locks[{cid!r}].reading_sha256 is not a 64-hex SHA-256")
                elif lk.get("reading_sha256") == b_crow["reading_sha256"]:
                    errs.append(f"catalog_locks[{cid!r}] reading_sha256 unchanged from baseline (redundant delta)")
                if not str(lk.get("reason", "")).strip():
                    errs.append(f"catalog_locks[{cid!r}] missing non-empty reason")

    anchor = approved_deltas.get("resigned_baseline_anchor")
    if anchor is not None:
        if not isinstance(anchor, dict):
            errs.append("approved_deltas['resigned_baseline_anchor'] must be an object")
        else:
            _allowed_anchor_keys = frozenset(
                {
                    "edition",
                    "snapshot_path",
                    "snapshot_file_sha256",
                    "snapshot_fingerprint_sha256",
                    "source_baseline_fingerprint_sha256",
                    "approved_structural_deltas",
                }
            )
            if set(anchor.keys()) != _allowed_anchor_keys:
                errs.append(
                    f"resigned_baseline_anchor keys mismatch: got {sorted(anchor.keys())}, "
                    f"expected {sorted(_allowed_anchor_keys)}"
                )
            if not isinstance(anchor.get("edition"), str) or not anchor["edition"].strip():
                errs.append("resigned_baseline_anchor.edition must be a non-empty string")
            snap_rel = anchor.get("snapshot_path")
            if (
                not isinstance(snap_rel, str)
                or not snap_rel.endswith(".json")
                or Path(snap_rel).is_absolute()
                or ".." in Path(snap_rel).parts
            ):
                errs.append(f"resigned_baseline_anchor.snapshot_path is invalid: {snap_rel!r}")
            for sha_k in (
                "snapshot_file_sha256",
                "snapshot_fingerprint_sha256",
                "source_baseline_fingerprint_sha256",
            ):
                if not SHA256_HEX_RE.fullmatch(str(anchor.get(sha_k, ""))):
                    errs.append(f"resigned_baseline_anchor.{sha_k} is not a 64-hex SHA-256")
            if anchor.get("source_baseline_fingerprint_sha256") != baseline.get("fingerprint_sha256"):
                errs.append(
                    "resigned_baseline_anchor.source_baseline_fingerprint_sha256 does not match baseline fingerprint"
                )
            sd = anchor.get("approved_structural_deltas")
            if not isinstance(sd, dict):
                errs.append("resigned_baseline_anchor.approved_structural_deltas must be an object")
            else:
                _allowed_sd_keys = frozenset({"browser_labs_added", "lockfile_repositories_added", "summary_counts"})
                if set(sd.keys()) != _allowed_sd_keys:
                    errs.append(
                        f"approved_structural_deltas keys mismatch: got {sorted(sd.keys())}, "
                        f"expected {sorted(_allowed_sd_keys)}"
                    )
                for list_k in ("browser_labs_added", "lockfile_repositories_added"):
                    if not isinstance(sd.get(list_k), list) or not all(isinstance(x, str) and x for x in sd[list_k]):
                        errs.append(f"approved_structural_deltas.{list_k} must be a list of non-empty strings")
                sc_pin = sd.get("summary_counts")
                _req_sc = frozenset(
                    {
                        "chapters_zh",
                        "chapters_en",
                        "equation_tags_total_zh",
                        "equation_tags_total_en",
                        "exercises_zh",
                        "exercises_en",
                        "figures_zh",
                        "figures_en",
                        "quant_reports",
                        "student_stub_files",
                        "student_todos",
                        "audio_total_wavs",
                        "lockfile_repositories",
                        "evidence_locks_total",
                    }
                )
                if not isinstance(sc_pin, dict) or not _req_sc.issubset(sc_pin.keys()):
                    errs.append("approved_structural_deltas.summary_counts missing required pinned counts")
                elif not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in sc_pin.values()):
                    errs.append("approved_structural_deltas.summary_counts values must be non-negative integers")

    return errs


def _verify_tsv_file_locators(
    root: Path,
    rows: list[dict[str, str]],
    ledger_name: str,
    *,
    allow_out_of_range: bool = False,
) -> list[str]:
    """Verify every ``path:line`` locator in ``zh`` and ``en`` columns points to an existing file and valid line."""
    errs: list[str] = []
    line_count_cache: dict[str, int | None] = {}
    for idx, row in enumerate(rows, 1):
        for col in ("zh", "en"):
            loc = row.get(col, "")
            m = LOCATOR_PATH_LINE_RE.match(loc)
            if not m:
                errs.append(f"{ledger_name}[{idx}].{col} has invalid path:line locator: {loc!r}")
                continue
            rel_path, line_s, end_s = m.group(1), m.group(2), m.group(3)
            if rel_path not in line_count_cache:
                fp = root / rel_path
                line_count_cache[rel_path] = len(fp.read_text(encoding="utf-8").splitlines()) if _is_real_file(fp) else None
            max_line = line_count_cache[rel_path]
            if max_line is None:
                errs.append(f"{ledger_name}[{idx}].{col} references missing file: {rel_path!r}")
                continue
            line_no = int(line_s)
            end_no = int(end_s) if end_s else line_no
            if line_no < 1 or end_no < line_no or (not allow_out_of_range and end_no > max_line):
                errs.append(
                    f"{ledger_name}[{idx}].{col} line {loc!r} out of range (file has {max_line} lines)"
                )
    return errs[:10]


def verify_conservation(
    root: Path,
    baseline: dict[str, Any],
    *,
    mode: str = "baseline",
    mapping_json: dict[str, Any] | None = None,
    approved_deltas: dict[str, Any] | None = None,
    extracted_state: dict[str, Any] | None = None,
) -> list[str]:
    """Verify current ``root`` state against ``baseline`` and return a list of violation messages."""
    if mode not in ("baseline", "migration"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    errors: list[str] = []

    expected_fp = baseline.get("fingerprint_sha256", "")
    actual_fp = compute_payload_fingerprint(baseline)
    if not expected_fp or expected_fp != actual_fp:
        errors.append(
            f"Baseline JSON fingerprint_sha256 tamper/mismatch: expected {expected_fp!r}, computed {actual_fp!r}"
        )
        return errors

    if mode == "migration" and mapping_json is None:
        errors.append("Migration mode requires a valid Option C chapter mapping JSON (got None)")
        return errors

    approved_deltas = approved_deltas or {}

    if extracted_state is not None:
        current = extracted_state
    else:
        try:
            current = extract_repo_state(root)
        except Exception as exc:
            return [f"Failed to extract repository conservation state: {exc}"]

    errors.extend(_validate_approved_deltas(approved_deltas, baseline, current))
    if errors:
        return errors

    if mode == "migration" and "resigned_baseline_anchor" in approved_deltas:
        anchor = approved_deltas["resigned_baseline_anchor"]
        snap_rel_p = Path(anchor["snapshot_path"])
        if snap_rel_p.is_absolute() or ".." in snap_rel_p.parts:
            return [f"resigned_baseline_anchor.snapshot_path escapes repository root: {anchor['snapshot_path']!r}"]
        snap_path = root / snap_rel_p
        if not _is_real_file(snap_path):
            return [f"resigned_baseline_anchor snapshot file not found: {anchor['snapshot_path']!r}"]
        snap_bytes = snap_path.read_bytes()
        actual_snap_file_sha = _sha256_bytes(snap_bytes)
        if actual_snap_file_sha != anchor["snapshot_file_sha256"]:
            return [
                f"resigned_baseline_anchor snapshot_file_sha256 tamper/mismatch: "
                f"expected {anchor['snapshot_file_sha256']!r}, computed {actual_snap_file_sha!r}"
            ]
        target_baseline = json.loads(snap_bytes.decode("utf-8"))
        target_fp = compute_payload_fingerprint(target_baseline)
        if (
            target_baseline.get("fingerprint_sha256") != target_fp
            or target_fp != anchor["snapshot_fingerprint_sha256"]
        ):
            return [
                f"resigned_baseline_anchor snapshot_fingerprint_sha256 tamper/mismatch: "
                f"expected {anchor['snapshot_fingerprint_sha256']!r}, got {target_baseline.get('fingerprint_sha256')!r} (computed {target_fp!r})"
            ]
        sd = anchor["approved_structural_deltas"]
        b_lab_set = {x["file"] for x in baseline["browser_labs"]}
        t_lab_set = {x["file"] for x in target_baseline["browser_labs"]}
        added_labs = set(sd["browser_labs_added"])
        if (b_lab_set & added_labs) or t_lab_set != (b_lab_set | added_labs):
            errors.append(
                f"resigned_baseline_anchor browser_labs mismatch: "
                f"target_diff={sorted(t_lab_set ^ (b_lab_set | added_labs))}"
            )
        b_repo_set = {r["id"] for r in baseline["sources_lock"]["repositories"]}
        t_repo_set = {r["id"] for r in target_baseline["sources_lock"]["repositories"]}
        added_repos = set(sd["lockfile_repositories_added"])
        if (b_repo_set & added_repos) or t_repo_set != (b_repo_set | added_repos):
            errors.append(
                f"resigned_baseline_anchor lockfile_repositories mismatch: "
                f"target_diff={sorted(t_repo_set ^ (b_repo_set | added_repos))}"
            )
        t_sc = target_baseline.get("summary_counts", {})
        for sc_k, sc_exp in sorted(sd["summary_counts"].items()):
            if t_sc.get(sc_k) != sc_exp:
                errors.append(
                    f"resigned_baseline_anchor summary_counts[{sc_k!r}] mismatch: "
                    f"target={t_sc.get(sc_k)!r} != pinned={sc_exp!r}"
                )
        if errors:
            return errors
        return verify_conservation(
            root,
            target_baseline,
            mode="baseline",
            mapping_json=mapping_json,
            approved_deltas=None,
            extracted_state=current,
        )

    approved_fig_sha_overrides: set[str] = set(approved_deltas.get("figures", []))
    approved_eq_tags: set[str] = set(approved_deltas.get("equations", []))
    equation_locks: dict[str, Any] = approved_deltas.get("equation_locks") or {}
    approved_untagged_eqs: set[str] = set(approved_deltas.get("untagged_equations", []))
    approved_exercises: set[str] = set(approved_deltas.get("exercises", []))
    approved_stubs: set[str] = set(approved_deltas.get("student_stubs", []))
    approved_claims: set[str] = set(approved_deltas.get("claims", []))
    approved_papers: set[str] = set(approved_deltas.get("paper_readings", []))
    exercise_locks: dict[str, Any] = approved_deltas.get("exercise_locks") or {}
    claim_locks: dict[str, Any] = approved_deltas.get("claim_locks") or {}
    paper_locks: list[dict[str, Any]] = approved_deltas.get("paper_locks") or []
    added_paper_locks: list[dict[str, Any]] = approved_deltas.get("added_paper_locks") or []
    catalog_locks: dict[str, Any] = (
        approved_deltas.get("catalog_locks") if isinstance(approved_deltas.get("catalog_locks"), dict) else {}
    )

    b_counts = baseline["summary_counts"]
    c_counts = current["summary_counts"]

    # 1. Chapters, Research Handbooks, and Browser Labs
    if mode == "baseline":
        for lang in ("zh", "en"):
            if current[lang]["chapters"] != baseline[lang]["chapters"]:
                errors.append(f"[{lang}] Chapter file list or SHA-256 drifted from baseline")
    else:
        if c_counts["chapters_zh"] != c_counts["chapters_en"]:
            errors.append(
                f"Bilingual chapter count mismatch: zh={c_counts['chapters_zh']} != en={c_counts['chapters_en']}"
            )
        if c_counts["chapters_zh"] not in (b_counts["chapters_zh"], b_counts["chapters_zh"] + 1):
            errors.append(
                f"Unexpected chapter count in migration mode: {c_counts['chapters_zh']} "
                f"(expected {b_counts['chapters_zh']} or {b_counts['chapters_zh'] + 1})"
            )
        if c_counts["manifest_chapters"] != c_counts["chapters_zh"]:
            errors.append(
                f"book_manifest chapters ({c_counts['manifest_chapters']}) != markdown chapters ({c_counts['chapters_zh']})"
            )

    for lang in ("zh", "en"):
        b_hb = {h["file"]: h for h in baseline["handbooks"][lang]}
        c_hb = {h["file"]: h for h in current["handbooks"][lang]}
        if set(b_hb) != set(c_hb):
            errors.append(f"[{lang}] Research handbook file set changed: {sorted(set(b_hb) ^ set(c_hb))}")
        elif mode == "baseline" and b_hb != c_hb:
            errors.append(f"[{lang}] Research handbook SHA-256 drifted in baseline mode")

    b_labs = {x["file"]: x for x in baseline["browser_labs"]}
    c_labs = {x["file"]: x for x in current["browser_labs"]}
    if set(b_labs) != set(c_labs):
        errors.append(f"Browser lab file set changed: {sorted(set(b_labs) ^ set(c_labs))}")
    elif mode == "baseline" and b_labs != c_labs:
        errors.append("Browser lab HTML SHA-256 drifted in baseline mode")

    # 2. Equations (549 total tags = 548 numeric + 1 symbolic `c-k`, uniqueness, prefix, LaTeX conservation)
    for lang in ("zh", "en"):
        for key in (
            "equation_tags_total",
            "equation_tags_numeric",
            "equation_tags_symbolic",
            "display_equations_tagged",
        ):
            k_full = f"{key}_{lang}"
            if c_counts[k_full] != b_counts[k_full]:
                errors.append(f"[{lang}] {key} mismatch: current={c_counts[k_full]} != baseline={b_counts[k_full]}")

        lang_tag_list = [t["tag"] for t in current[lang]["all_tags"]]
        if len(lang_tag_list) != len(set(lang_tag_list)):
            dups = sorted([k for k, v in Counter(lang_tag_list).items() if v > 1])
            errors.append(f"[{lang}] Duplicate equation \\tag{{...}} detected: {dups[:10]}")

        for t_rec in current[lang]["all_tags"]:
            if t_rec["is_numeric"]:
                m_num = NUMERIC_TAG_INNER_RE.fullmatch(t_rec["tag"])
                exp_pref = _expected_chapter_tag_prefix(t_rec["file"])
                if m_num and exp_pref is not None and m_num.group(1) != exp_pref:
                    errors.append(
                        f"[{lang}] Equation \\tag{{{t_rec['tag']}}} in {t_rec['file']}:{t_rec['line']} "
                        f"has chapter prefix {m_num.group(1)!r} != expected {exp_pref!r}"
                    )

        b_eqs = baseline[lang]["tagged_display_equations"]
        c_eqs = current[lang]["tagged_display_equations"]
        if mode == "baseline":
            b_tag_tuples = [(e["file"], e["tag"]) for e in b_eqs]
            c_tag_tuples = [(e["file"], e["tag"]) for e in c_eqs]
            if b_tag_tuples != c_tag_tuples:
                errors.append(f"[{lang}] Tagged equation (file, tag) sequence changed in baseline mode")
            b_raw_hashes = [(e["file"], e["tag"], e["raw_math_sha256"], e["invariant_math_sha256"]) for e in b_eqs]
            c_raw_hashes = [(e["file"], e["tag"], e["raw_math_sha256"], e["invariant_math_sha256"]) for e in c_eqs]
            if b_raw_hashes != c_raw_hashes:
                diff = sorted(set(b_raw_hashes) ^ set(c_raw_hashes))[:5]
                errors.append(f"[{lang}] Tagged equation LaTeX content mutated in baseline mode: {diff}")
            if current[lang]["all_tags"] != baseline[lang]["all_tags"]:
                errors.append(f"[{lang}] Equation \\tag{{...}} inventory (including symbolic tags) drifted")
            if (
                current[lang]["untagged_display_multiset_sha256"] != baseline[lang]["untagged_display_multiset_sha256"]
                or sorted(current[lang]["untagged_display_hashes"]) != sorted(baseline[lang]["untagged_display_hashes"])
            ):
                errors.append(f"[{lang}] Untagged display equation multiset drifted in baseline mode")
        else:
            b_sym = [t["tag"] for t in baseline[lang]["all_tags"] if not t["is_numeric"]]
            c_sym = [t["tag"] for t in current[lang]["all_tags"] if not t["is_numeric"]]
            if b_sym != c_sym:
                errors.append(f"[{lang}] Symbolic equation tags changed: {c_sym} != {b_sym}")

            eq_src_to_targets = _parse_source_to_targets(mapping_json)
            cur_ch_files = {ch_rec["file"] for ch_rec in current[lang]["chapters"]}
            c_eq_by_ft = {(e["file"], e["tag"]): e for e in c_eqs}
            unapproved_b_counter: Counter[str] = Counter()
            approved_c_tags_matched: set[tuple[str, str]] = set()

            redirect_active: dict[str, Any] = {}
            redirect_in_page: dict[str, Any] = {}
            if _is_real_file(root / "scripts/legacy_redirects.json"):
                try:
                    from scripts import legacy_redirects as _lr_mod

                    _lr_spec = _lr_mod.load_redirect_spec(root / "scripts/legacy_redirects.json")
                    redirect_active = _lr_spec.get("active_redirects", {})
                    redirect_in_page = _lr_spec.get("in_page_fragment_redirects", {})
                except Exception as exc:
                    errors.append(f"[{lang}] Invalid scripts/legacy_redirects.json: {exc}")
                    redirect_active = {}
                    redirect_in_page = {}

            def _resolve_exact_split_eq_target(src_md: str, old_tag: str) -> tuple[str, str] | None:
                src_html = src_md[:-3] + ".html" if src_md.endswith(".md") else ""
                frag_key = f"eq-{old_tag}"
                in_p = redirect_in_page.get(src_html, {})
                if frag_key in in_p:
                    t_html, t_frag = in_p[frag_key]
                    if t_html.endswith(".html") and t_frag.startswith("eq-"):
                        return (t_html[:-5] + ".md", t_frag[3:])
                act_e = redirect_active.get(src_html)
                if act_e and frag_key in act_e.get("parsed_fragments", {}):
                    t_html, t_frag = act_e["parsed_fragments"][frag_key]
                    if t_html.endswith(".html") and t_frag and t_frag.startswith("eq-"):
                        return (t_html[:-5] + ".md", t_frag[3:])
                if src_md in cur_ch_files and src_html in redirect_in_page:
                    return (src_md, old_tag)
                return None

            split_unapproved_expected: Counter[tuple[frozenset[str], str]] = Counter()
            split_live_groups: set[frozenset[str]] = set()

            for b_eq in b_eqs:
                bf = b_eq["file"]
                bt = b_eq["tag"]
                binv = b_eq["invariant_math_sha256"]
                allowed_eq_files = ({bf} | eq_src_to_targets.get(bf, set())) & cur_ch_files
                if not allowed_eq_files:
                    allowed_eq_files = {bf} | eq_src_to_targets.get(bf, set())
                m_bt = NUMERIC_TAG_INNER_RE.fullmatch(bt)
                exact_split_target = _resolve_exact_split_eq_target(bf, bt) if len(allowed_eq_files) > 1 else None
                if exact_split_target is not None and exact_split_target[0] in allowed_eq_files:
                    mapped_candidates = [exact_split_target]
                else:
                    mapped_candidates = []
                    for cand_f in sorted(allowed_eq_files):
                        exp_p = _expected_chapter_tag_prefix(cand_f)
                        cand_t = f"{exp_p}-{bt.split('-', 1)[1]}" if (m_bt and exp_p is not None and "-" in bt) else bt
                        mapped_candidates.append((cand_f, cand_t))
                is_eq_approved = (bt in approved_eq_tags) or any(ct in approved_eq_tags for _, ct in mapped_candidates)
                if is_eq_approved:
                    for cf_ct in mapped_candidates:
                        if cf_ct in c_eq_by_ft:
                            approved_c_tags_matched.add(cf_ct)
                    continue

                unapproved_b_counter[binv] += 1
                if len(mapped_candidates) == 1:
                    exp_f, exp_t = mapped_candidates[0]
                    c_match = c_eq_by_ft.get((exp_f, exp_t))
                    if c_match is None:
                        errors.append(
                            f"[{lang}] Renumber-invariant tagged equation missing at ({exp_f!r}, {exp_t!r}) "
                            f"(from baseline {bf!r} \tag{{{bt}}})"
                        )
                    elif c_match["invariant_math_sha256"] != binv:
                        errors.append(
                            f"[{lang}] Renumber-invariant tagged equation LaTeX mismatch at ({exp_f!r}, {exp_t!r}) "
                            f"(from baseline {bf!r} \tag{{{bt}}})"
                        )
                else:
                    grp = frozenset(allowed_eq_files)
                    split_live_groups.add(grp)
                    split_unapproved_expected[(grp, binv)] += 1

            for grp in sorted(split_live_groups, key=lambda g: sorted(g)):
                c_grp_counter: Counter[str] = Counter(
                    e["invariant_math_sha256"]
                    for e in c_eqs
                    if e["file"] in grp and (e["file"], e["tag"]) not in approved_c_tags_matched
                )
                exp_grp_counter: Counter[str] = Counter(
                    {h: cnt for (g2, h), cnt in split_unapproved_expected.items() if g2 == grp}
                )
                if c_grp_counter != exp_grp_counter:
                    errors.append(
                        f"[{lang}] Split-chapter tagged equation LaTeX mismatch across {sorted(grp)}"
                    )

            if equation_locks:
                for etag, lk in sorted(equation_locks.items()):
                    exp_f = lk.get("file", "")
                    exp_sha = lk.get(f"{lang}_invariant_math_sha256", "")
                    c_eq_locked = c_eq_by_ft.get((exp_f, etag))
                    if c_eq_locked is None or c_eq_locked["invariant_math_sha256"] != exp_sha:
                        errors.append(
                            f"[{lang}] Approved tagged equation LaTeX mismatch from pinned equation_locks at ({exp_f!r}, {etag!r})"
                        )

            b_untagged = Counter(baseline[lang]["untagged_display_hashes"])
            c_untagged = Counter(current[lang]["untagged_display_hashes"])
            approved_untagged_counter = Counter(approved_deltas.get("untagged_equations", []))
            missing_untagged_counter = b_untagged - c_untagged
            actual_added_untagged_counter = c_untagged - b_untagged
            added_untagged = sum(actual_added_untagged_counter.values())
            unapproved_missing_untagged = missing_untagged_counter - approved_untagged_counter
            if "added_untagged_equations" in approved_deltas:
                added_approved_counter = Counter(approved_deltas.get("added_untagged_equations", []))
                if (
                    missing_untagged_counter != approved_untagged_counter
                    or actual_added_untagged_counter != added_approved_counter
                ):
                    errors.append(
                        f"[{lang}] Untagged display equation multiset mismatch / unapproved hash mutation "
                        f"(unapproved_missing={list(unapproved_missing_untagged.keys())[:3]}, "
                        f"unapproved_added={list((actual_added_untagged_counter - added_approved_counter).keys())[:3]})"
                    )
            elif not approved_untagged_eqs and b_untagged != c_untagged:
                errors.append(
                    f"[{lang}] Untagged display equation multiset mismatch "
                    f"(missing={sum(missing_untagged_counter.values())}, added={added_untagged})"
                )
            elif approved_untagged_eqs and (
                unapproved_missing_untagged or added_untagged > sum(approved_untagged_counter.values())
            ):
                errors.append(
                    f"[{lang}] Untagged display equation delta contains unapproved hash mutation "
                    f"(unapproved_missing={list(unapproved_missing_untagged.keys())[:3]}, added={added_untagged})"
                )

    zh_tag_set = {t["tag"] for t in current["zh"]["all_tags"]}
    en_tag_set = {t["tag"] for t in current["en"]["all_tags"]}
    if zh_tag_set != en_tag_set:
        errors.append(f"ZH/EN equation \\tag set parity mismatch: diff={sorted(zh_tag_set ^ en_tag_set)[:10]}")

    # 3. Exercises (338 anchors, drawers incl. summary, prefix + authorized chapter binding, content conservation)
    for lang in ("zh", "en"):
        b_exs = baseline[lang]["exercises"]
        c_exs = current[lang]["exercises"]
        if len(c_exs) != len(b_exs):
            errors.append(f"[{lang}] Exercise count mismatch: current={len(c_exs)} != baseline={len(b_exs)}")
        baseline_all_3 = bool(b_exs) and all(e.get("details_count") == 3 for e in b_exs)
        if baseline_all_3:
            bad_drawers = [e["id"] for e in c_exs if e["details_count"] != 3]
            if bad_drawers:
                errors.append(f"[{lang}] Exercises without exactly 3 <details> drawers: {bad_drawers[:10]}")
        else:
            bad_drawers = [e["id"] for e in c_exs if not (0 <= e["details_count"] <= 3)]
            if bad_drawers:
                errors.append(f"[{lang}] Exercises with out-of-range <details> drawer count: {bad_drawers[:10]}")
        bad_headings = [
            (e["id"], e["heading_code"])
            for e in c_exs
            if e["heading_code"].lower() != e["id"].lower()
        ]
        if bad_headings:
            errors.append(f"[{lang}] Exercise anchor/heading ID mismatch: {bad_headings[:10]}")

        for e_rec in c_exs:
            m_ep = EXERCISE_ID_PREFIX_RE.match(e_rec["id"])
            exp_ep = _expected_chapter_exercise_prefix(e_rec["file"])
            if m_ep and exp_ep is not None and m_ep.group(1) != exp_ep:
                errors.append(
                    f"[{lang}] Exercise {e_rec['id']} in {e_rec['file']} has prefix {m_ep.group(1)!r} != expected {exp_ep!r}"
                )

        if mode == "baseline":
            b_ex_tuples = [
                (
                    e["file"],
                    e["id"],
                    e["details_count"],
                    e["raw_chunk_sha256"],
                    e["raw_stem_sha256"],
                    tuple(e["drawer_raw_sha256s"]),
                )
                for e in b_exs
            ]
            c_ex_tuples = [
                (
                    e["file"],
                    e["id"],
                    e["details_count"],
                    e["raw_chunk_sha256"],
                    e["raw_stem_sha256"],
                    tuple(e["drawer_raw_sha256s"]),
                )
                for e in c_exs
            ]
            if b_ex_tuples != c_ex_tuples:
                errors.append(f"[{lang}] Exercise text, ordering, or drawer content drifted in baseline mode")
        else:
            allowed_ex_targets = _build_allowed_exercise_targets(b_exs, mapping_json)
            source_to_targets_ex = _parse_source_to_targets(mapping_json)
            if exercise_locks:
                b_by_id = {e["id"]: e for e in b_exs}
                c_by_id = {e["id"]: e for e in c_exs}
                locked_old_ids = {lk["old_id"] for lk in exercise_locks.values()}
                for new_id, lk in sorted(exercise_locks.items()):
                    old_rec = b_by_id.get(lk["old_id"])
                    cur_rec = c_by_id.get(new_id)
                    if old_rec is None or cur_rec is None:
                        errors.append(f"[{lang}] Missing exercise for exercise_locks {lk.get('old_id')} -> {new_id}")
                        continue
                    if old_rec["file"] != lk.get("old_file"):
                        errors.append(
                            f"[{lang}] exercise_locks[{new_id!r}] old_file mismatch: "
                            f"{lk.get('old_file')!r} != baseline {old_rec['file']!r}"
                        )
                    allowed_files_for_locked = {old_rec["file"]} | source_to_targets_ex.get(old_rec["file"], set())
                    if cur_rec["file"] != lk.get("new_file") or cur_rec["file"] not in allowed_files_for_locked:
                        errors.append(
                            f"[{lang}] Approved exercise {new_id} in unauthorized chapter {cur_rec['file']!r} "
                            f"(expected {lk.get('new_file')!r} in {sorted(allowed_files_for_locked)})"
                        )
                    exp_raw_sha = lk.get(f"{lang}_raw_chunk_sha256")
                    if cur_rec["raw_chunk_sha256"] != exp_raw_sha:
                        errors.append(
                            f"[{lang}] Approved exercise {new_id} raw_chunk_sha256 drifted from pinned lock "
                            f"({cur_rec['raw_chunk_sha256']} != {exp_raw_sha})"
                        )
                b_u_pairs = Counter(
                    (e["migration_stem_sha256"], tuple(e["migration_drawers_sha256s"]))
                    for e in b_exs
                    if e["id"] not in locked_old_ids
                )
                c_u_pairs = Counter(
                    (e["migration_stem_sha256"], tuple(e["migration_drawers_sha256s"]))
                    for e in c_exs
                    if e["id"] not in exercise_locks
                )
                u_missing = sum((b_u_pairs - c_u_pairs).values())
                u_added = sum((c_u_pairs - b_u_pairs).values())
                if u_missing != 0 or u_added != 0:
                    errors.append(
                        f"[{lang}] Unapproved exercise (stem, drawers) multiset mismatch: "
                        f"missing={u_missing}, added={u_added} (zero unapproved drift allowed)"
                    )
                for e_rec in c_exs:
                    if e_rec["id"] in exercise_locks:
                        continue
                    sig = (e_rec["migration_stem_sha256"], tuple(e_rec["migration_drawers_sha256s"]))
                    if sig in allowed_ex_targets and e_rec["file"] not in allowed_ex_targets[sig]:
                        errors.append(
                            f"[{lang}] Exercise {e_rec['id']} moved to unauthorized chapter {e_rec['file']!r} "
                            f"(allowed: {sorted(allowed_ex_targets[sig])})"
                        )
            else:
                b_pairs = Counter((e["migration_stem_sha256"], tuple(e["migration_drawers_sha256s"])) for e in b_exs)
                c_pairs = Counter(
                    (e["migration_stem_sha256"], tuple(e["migration_drawers_sha256s"]))
                    for e in c_exs
                    if e["id"] not in approved_exercises
                )
                unapproved_unknown = sum((c_pairs - b_pairs).values())
                all_c_pairs = Counter((e["migration_stem_sha256"], tuple(e["migration_drawers_sha256s"])) for e in c_exs)
                missing_ex = sum((b_pairs - all_c_pairs).values())
                added_ex = sum((all_c_pairs - b_pairs).values())
                if unapproved_unknown > 0 or max(missing_ex, added_ex) > len(approved_exercises):
                    errors.append(
                        f"[{lang}] Exercise (stem, drawers) multiset mismatch: missing={missing_ex}, added={added_ex}, "
                        f"unapproved_unknown={unapproved_unknown} (approved={len(approved_exercises)})"
                    )
                all_mapped_targets = {
                    t for ts in source_to_targets_ex.values() for t in ts
                }
                for e_rec in c_exs:
                    if e_rec["id"] in approved_exercises:
                        if all_mapped_targets and e_rec["file"] not in all_mapped_targets:
                            errors.append(
                                f"[{lang}] Approved exercise {e_rec['id']} in unmapped chapter {e_rec['file']!r}"
                            )
                        continue
                    sig = (e_rec["migration_stem_sha256"], tuple(e_rec["migration_drawers_sha256s"]))
                    if sig in allowed_ex_targets and e_rec["file"] not in allowed_ex_targets[sig]:
                        errors.append(
                            f"[{lang}] Exercise {e_rec['id']} moved to unauthorized chapter {e_rec['file']!r} "
                            f"(allowed: {sorted(allowed_ex_targets[sig])})"
                        )

    zh_ex_ids = [e["id"] for e in current["zh"]["exercises"]]
    en_ex_ids = [e["id"] for e in current["en"]["exercises"]]
    if len(zh_ex_ids) != len(set(zh_ex_ids)):
        errors.append("Duplicate exercise anchor IDs detected in ZH chapters")
    if len(en_ex_ids) != len(set(en_ex_ids)):
        errors.append("Duplicate exercise anchor IDs detected in EN chapters")
    if set(zh_ex_ids) != set(en_ex_ids):
        errors.append(f"ZH/EN exercise anchor parity mismatch: {sorted(set(zh_ex_ids) ^ set(en_ex_ids))[:10]}")
    else:
        zh_ex_drawers = {e["id"]: e["details_count"] for e in current["zh"]["exercises"]}
        en_ex_drawers = {e["id"]: e["details_count"] for e in current["en"]["exercises"]}
        if zh_ex_drawers != en_ex_drawers:
            diff_d = sorted(k for k in zh_ex_drawers if zh_ex_drawers[k] != en_ex_drawers[k])
            errors.append(f"ZH/EN exercise <details> drawer count parity mismatch: {diff_d[:10]}")

    # 4. Figures (169 ZH + 169 EN PNGs, unique 1-to-1 chapter bindings, no misassigned figures)
    b_figs = {f["filename"]: f for f in baseline["figures"]}
    c_figs = {f["filename"]: f for f in current["figures"]}
    pending_figs = (
        (baseline.get("known_pending_external_fixes") or {}).get("figures", {})
        if mode == "baseline"
        else {}
    )
    if set(b_figs) != set(c_figs):
        errors.append(f"Figure filename inventory changed: {sorted(set(b_figs) ^ set(c_figs))}")
    else:
        allowed_targets = _build_allowed_figure_targets(baseline["figures"], mapping_json)
        for fname, bf in b_figs.items():
            cf = c_figs[fname]
            if not cf["zh_exists"] or not cf["en_exists"]:
                errors.append(f"Missing bilingual PNG file on disk for {fname}")
                continue
            if fname in pending_figs:
                pf_rec = pending_figs[fname]
                if (
                    pf_rec.get("zh_chapters") != bf["zh_chapters"]
                    or pf_rec.get("en_chapters") != bf["en_chapters"]
                    or pf_rec.get("manifest_chapter") != bf["manifest_chapter"]
                ):
                    errors.append(f"Figure {fname} pending external fix metadata disagrees with baseline")
                    continue
                if (
                    cf["zh_chapters"] != bf["zh_chapters"]
                    or cf["en_chapters"] != bf["en_chapters"]
                    or cf["manifest_chapter"] != bf["manifest_chapter"]
                ):
                    errors.append(
                        f"Figure {fname} misassigned or drifted from locked pending binding: "
                        f"zh={cf['zh_chapters']}, en={cf['en_chapters']}, manifest={cf['manifest_chapter']!r}"
                    )
                if cf["zh_sha256"] != bf["zh_sha256"] or cf["en_sha256"] != bf["en_sha256"]:
                    errors.append(f"Figure {fname} PNG bytes/SHA-256 mutated in baseline mode")
                continue
            if len(cf["zh_chapters"]) != 1 or len(cf["en_chapters"]) != 1:
                errors.append(
                    f"Figure {fname} must be bound uniquely once in ZH and EN chapters; "
                    f"got zh={cf['zh_chapters']}, en={cf['en_chapters']}"
                )
                continue
            zh_ch = cf["zh_chapters"][0]
            en_ch = cf["en_chapters"][0]
            man_ch = cf["manifest_chapter"]
            if not (zh_ch == en_ch == man_ch):
                errors.append(
                    f"Figure {fname} chapter binding disagreement: zh={zh_ch!r}, en={en_ch!r}, manifest={man_ch!r}"
                )
            if mode == "baseline":
                if zh_ch != bf["manifest_chapter"]:
                    errors.append(
                        f"Figure {fname} misassigned to {zh_ch!r} (expected baseline {bf['manifest_chapter']!r})"
                    )
                if cf["zh_sha256"] != bf["zh_sha256"] or cf["en_sha256"] != bf["en_sha256"]:
                    errors.append(f"Figure {fname} PNG bytes/SHA-256 mutated in baseline mode")
            else:
                if zh_ch not in allowed_targets.get(fname, {bf["manifest_chapter"]}):
                    errors.append(
                        f"Figure {fname} misassigned to unauthorized chapter {zh_ch!r} "
                        f"(allowed: {sorted(allowed_targets.get(fname, {bf['manifest_chapter']}))})"
                    )
                fig_locks_map: dict[str, Any] = approved_deltas.get("figure_locks") or {}
                if fname in fig_locks_map:
                    flk = fig_locks_map[fname]
                    if cf["zh_sha256"] != flk.get("zh_sha256") or cf["en_sha256"] != flk.get("en_sha256"):
                        errors.append(f"Figure {fname} PNG SHA-256 drifted from pinned figure_locks")
                elif fname not in approved_fig_sha_overrides and cf["id"] not in approved_fig_sha_overrides:
                    if cf["zh_sha256"] != bf["zh_sha256"] or cf["en_sha256"] != bf["en_sha256"]:
                        errors.append(f"Figure {fname} PNG SHA-256 mutated without approved figure delta")

    # 5. Quantitative JSON Reports (99 figure*.json)
    b_qrep = {r["path"]: r for r in baseline["quant_reports"]}
    c_qrep = {r["path"]: r for r in current["quant_reports"]}
    if set(b_qrep) != set(c_qrep):
        errors.append(f"Quantitative report JSON set changed: {sorted(set(b_qrep) ^ set(c_qrep))}")
    else:
        for qpath, br in b_qrep.items():
            cr = c_qrep[qpath]
            if mode == "baseline" and cr["sha256"] != br["sha256"]:
                errors.append(f"Quantitative report mutated in baseline mode: {qpath}")
            elif mode == "migration":
                qrep_locks_map: dict[str, Any] = approved_deltas.get("quant_report_locks") or {}
                if qpath in qrep_locks_map:
                    if cr["canonical_sha256"] != qrep_locks_map[qpath]:
                        errors.append(f"Quantitative report JSON drifted from pinned quant_report_locks: {qpath}")
                elif qpath not in approved_fig_sha_overrides and cr["canonical_sha256"] != br["canonical_sha256"]:
                    errors.append(f"Quantitative report JSON mutated without approved delta: {qpath}")

    # 6. Student TODO Stubs (20 files, 48 def todo_* with top-level StudentTodoError + file SHA lock)
    b_todos = {(t["file"], t["name"]): t for t in baseline["student_stubs"]["todos"]}
    c_todos = {(t["file"], t["name"]): t for t in current["student_stubs"]["todos"]}
    if set(b_todos) != set(c_todos):
        errors.append(f"Student todo_* function inventory changed: {sorted(set(b_todos) ^ set(c_todos))}")
    else:
        for key, bt in b_todos.items():
            ct = c_todos[key]
            if not ct["raises_student_todo_error"]:
                errors.append(f"Student stub {key[0]}::{key[1]} no longer has top-level raise StudentTodoError")
            if ct["args"] != bt["args"] or ct["kwonlyargs"] != bt["kwonlyargs"]:
                errors.append(
                    f"Student stub {key[0]}::{key[1]} signature changed: "
                    f"({ct['args']}, {ct['kwonlyargs']}) != ({bt['args']}, {bt['kwonlyargs']})"
                )
    b_stub_files = {f["path"]: f for f in baseline["student_stubs"]["files"]}
    c_stub_files = {f["path"]: f for f in current["student_stubs"]["files"]}
    if set(b_stub_files) != set(c_stub_files):
        errors.append(f"Student stubs.py file set changed: {sorted(set(b_stub_files) ^ set(c_stub_files))}")
    else:
        for spath, bf_s in b_stub_files.items():
            cf_s = c_stub_files[spath]
            if mode == "baseline" and cf_s != bf_s:
                errors.append(f"Student stubs.py file SHA-256 drifted in baseline mode: {spath}")
            elif mode == "migration":
                stub_locks_map: dict[str, Any] = approved_deltas.get("student_stub_locks") or {}
                if spath in stub_locks_map:
                    if cf_s["sha256"] != stub_locks_map[spath]:
                        errors.append(f"Student stubs.py drifted from pinned student_stub_locks: {spath}")
                elif spath not in approved_stubs and cf_s["sha256"] != bf_s["sha256"]:
                    errors.append(f"Student stubs.py mutated without approved student_stubs delta: {spath}")

    # 7. Audio Inventory (18 synthetic manifests, 36 exact gain groups, 112 synthetic + 9 recorded = 121 WAVs)
    b_aud = baseline["audio"]
    c_aud = current["audio"]
    if c_aud["declared_wav_paths"] != c_aud["disk_wav_paths"]:
        diff = sorted(set(c_aud["declared_wav_paths"]) ^ set(c_aud["disk_wav_paths"]))
        errors.append(f"Audio WAV manifest vs disk membership mismatch: {diff}")
    if c_aud.get("gain_groups") != b_aud.get("gain_groups"):
        errors.append(
            f"Audio synthetic gain_groups set drifted: {sorted(set(c_aud.get('gain_groups', [])) ^ set(b_aud.get('gain_groups', [])))}"
        )
    if (
        c_aud["synthetic_manifest_count"],
        c_aud["gain_group_count"],
        c_counts["audio_synthetic_wavs"],
        c_counts["audio_recorded_wavs"],
    ) != (
        b_aud["synthetic_manifest_count"],
        b_aud["gain_group_count"],
        b_counts["audio_synthetic_wavs"],
        b_counts["audio_recorded_wavs"],
    ):
        errors.append(
            "Audio inventory counts drifted: "
            f"current=({c_aud['synthetic_manifest_count']}, {c_aud['gain_group_count']}, "
            f"{c_counts['audio_synthetic_wavs']}, {c_counts['audio_recorded_wavs']}) != "
            f"baseline=({b_aud['synthetic_manifest_count']}, {b_aud['gain_group_count']}, "
            f"{b_counts['audio_synthetic_wavs']}, {b_counts['audio_recorded_wavs']})"
        )
    b_wavs = {w["path"]: w for w in b_aud["files"]}
    c_wavs = {w["path"]: w for w in c_aud["files"]}
    if set(b_wavs) != set(c_wavs):
        errors.append(f"Audio WAV path set changed: {sorted(set(b_wavs) ^ set(c_wavs))}")
    else:
        for wpath, bw in b_wavs.items():
            cw = c_wavs[wpath]
            if cw["sha256"] != cw["manifest_sha256"]:
                errors.append(f"WAV SHA-256 does not match its MANIFEST.json entry: {wpath}")
            if cw["sampwidth"] != 2:
                errors.append(f"WAV is not 16-bit PCM: {wpath}")
            if mode == "baseline" and cw["sha256"] != bw["sha256"]:
                errors.append(f"WAV bytes mutated in baseline mode: {wpath}")
            elif mode == "migration":
                aud_locks_map: dict[str, Any] = approved_deltas.get("audio_locks") or {}
                if wpath in aud_locks_map:
                    if cw["sha256"] != aud_locks_map[wpath]:
                        errors.append(f"WAV bytes drifted from pinned audio_locks: {wpath}")
                elif wpath not in set(approved_deltas.get("audio", [])) and cw["sha256"] != bw["sha256"]:
                    errors.append(f"WAV bytes mutated without approved audio delta: {wpath}")

    # 8. SOURCES.lock.json (268 pinned repositories with 40-lowercase-hex commit_sha)
    b_repos = {r["id"]: r for r in baseline["sources_lock"]["repositories"]}
    c_repos = {r["id"]: r for r in current["sources_lock"]["repositories"]}
    if set(b_repos) != set(c_repos):
        errors.append(f"SOURCES.lock.json repository ID set changed: {sorted(set(b_repos) ^ set(c_repos))}")
    else:
        for rid, br in b_repos.items():
            cr = c_repos[rid]
            if not FULL_GIT_SHA_RE.fullmatch(cr["commit_sha"]):
                errors.append(f"SOURCES.lock.json {rid} has invalid 40-hex commit_sha: {cr['commit_sha']!r}")
            if (cr["name"], cr["url"], cr["commit_sha"], cr["fetch_status"]) != (
                br["name"],
                br["url"],
                br["commit_sha"],
                br["fetch_status"],
            ):
                errors.append(f"SOURCES.lock.json {rid} pinned repository record mutated")
    if mode == "baseline" and current["sources_lock"]["sha256"] != baseline["sources_lock"]["sha256"]:
        errors.append("SOURCES.lock.json file SHA-256 drifted in baseline mode")

    # 9. Evidence Locks (863+added paper + 176 catalog + 92 claim reading_sha256 locks + live file:line checks)
    b_ev = baseline["evidence_locks"]
    c_ev = current["evidence_locks"]

    for ev_key in ("paper_readings", "catalog_readings", "claim_readings"):
        exp_ev_count = len(b_ev[ev_key]) + (
            len(added_paper_locks) if (mode == "migration" and ev_key == "paper_readings") else 0
        )
        if len(c_ev[ev_key]) != exp_ev_count:
            errors.append(
                f"Evidence ledger {ev_key} count mismatch: current={len(c_ev[ev_key])} != baseline={exp_ev_count}"
            )
        for idx, row in enumerate(c_ev[ev_key]):
            if not SHA256_HEX_RE.fullmatch(row.get("reading_sha256", "")):
                errors.append(f"Invalid reading_sha256 in {ev_key}[{idx}]: {row.get('reading_sha256')!r}")

    allow_pr_oob = False
    if mode == "baseline":
        pending_pr = (baseline.get("known_pending_external_fixes") or {}).get("paper_readings_out_of_range")
        pr_path = root / "reports/paper_readings.tsv"
        if (
            isinstance(pending_pr, dict)
            and _is_real_file(pr_path)
            and c_ev["paper_readings"] == b_ev["paper_readings"]
            and _sha256_bytes(pr_path.read_bytes()) == pending_pr.get("tsv_sha256")
        ):
            allow_pr_oob = True

    errors.extend(
        _verify_tsv_file_locators(
            root, c_ev["paper_readings"], "paper_readings.tsv", allow_out_of_range=allow_pr_oob
        )
    )
    errors.extend(_verify_tsv_file_locators(root, c_ev["catalog_readings"], "catalog_readings.tsv"))

    valid_doc_ids = set(current.get("manifest_doc_ids", []))
    for row in c_ev["claim_readings"]:
        if row.get("document") not in valid_doc_ids:
            errors.append(
                f"claim_readings.json {row.get('id')} references unknown manifest document ID {row.get('document')!r}"
            )

    if mode == "baseline":
        if c_ev != b_ev:
            errors.append("Evidence lock ledgers (paper/catalog/claim) drifted in baseline mode")
    else:
        allowed_rel_targets = _build_allowed_rel_path_targets(mapping_json)
        allowed_doc_targets = _build_allowed_doc_id_targets(baseline, current, mapping_json)
        needs_live_seal_verify = False

        b_paper = b_ev["paper_readings"]
        c_paper = c_ev["paper_readings"]
        added_paper_by_cidx = {int(lk["index"]): lk for lk in added_paper_locks if "index" in lk}
        retained_c_paper = [(c_idx, r) for c_idx, r in enumerate(c_paper) if c_idx not in added_paper_by_cidx]
        if [r["reference"] for r in b_paper] != [r["reference"] for _, r in retained_c_paper]:
            errors.append("paper_readings.tsv reference sequence/multiset drifted")
        else:
            for c_idx, lk in sorted(added_paper_by_cidx.items()):
                c_row = c_paper[c_idx]
                if (
                    c_row["reference"] != lk.get("reference")
                    or c_row["zh"] != lk.get("zh")
                    or c_row["en"] != lk.get("en")
                    or c_row["reading_sha256"] != lk.get("reading_sha256")
                ):
                    errors.append(
                        f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) drifted from pinned added_paper_locks entry"
                    )
                needs_live_seal_verify = True

            paper_locks_by_idx = {int(lk["index"]): lk for lk in paper_locks if "index" in lk}
            for idx, (b_row, (c_idx, c_row)) in enumerate(zip(b_paper, retained_c_paper)):
                for col in ("zh", "en"):
                    b_f = b_row[col].split(":", 1)[0]
                    c_f = c_row[col].split(":", 1)[0]
                    allowed_f = allowed_rel_targets.get(b_f, {b_f})
                    if c_f not in allowed_f:
                        errors.append(
                            f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) {col} moved to unauthorized file "
                            f"{c_f!r} (allowed: {sorted(allowed_f)})"
                        )
                if idx in paper_locks_by_idx:
                    lk = paper_locks_by_idx[idx]
                    if (
                        c_row["reference"] != lk.get("reference")
                        or c_row["zh"] != lk.get("new_zh")
                        or c_row["en"] != lk.get("new_en")
                        or c_row["reading_sha256"] != lk.get("reading_sha256")
                    ):
                        errors.append(
                            f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) drifted from pinned paper_locks entry"
                        )
                    needs_live_seal_verify = True
                elif (c_row["zh"], c_row["en"]) == (b_row["zh"], b_row["en"]):
                    if c_row["reading_sha256"] != b_row["reading_sha256"]:
                        if c_row["reference"] not in approved_papers or paper_locks:
                            errors.append(
                                f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) reading_sha256 mutated at stationary "
                                f"locator {c_row['zh']} without pinned paper_locks approval"
                            )
                        else:
                            needs_live_seal_verify = True
                else:
                    if c_row["reading_sha256"] != b_row["reading_sha256"]:
                        needs_live_seal_verify = True

            # Verify cryptographic record_digest & citation span on every moved/mutated/added paper_readings row (even when extracted_state is passed)
            paper_tsv_path = root / "reports/paper_readings.tsv"
            if _is_real_file(paper_tsv_path):
                from scripts import paper_readings as _pr_mod

                with paper_tsv_path.open("r", encoding="utf-8", newline="") as _pf:
                    disk_pr_rows = list(csv.DictReader(_pf, delimiter="\t"))
                line_cache_pr: dict[str, list[str] | None] = {}

                def _lines_for(rel_p: str) -> list[str] | None:
                    if rel_p not in line_cache_pr:
                        fp = root / rel_p
                        line_cache_pr[rel_p] = fp.read_text(encoding="utf-8").splitlines() if _is_real_file(fp) else None
                    return line_cache_pr[rel_p]

                if len(disk_pr_rows) == len(c_paper):
                    retained_b_by_cidx = {c_idx: b_row for b_row, (c_idx, _) in zip(b_paper, retained_c_paper)}
                    for c_idx, (c_row, d_row) in enumerate(zip(c_paper, disk_pr_rows)):
                        b_row_opt = retained_b_by_cidx.get(c_idx)
                        if b_row_opt is not None and (c_row["zh"], c_row["en"], c_row["reading_sha256"]) == (
                            b_row_opt["zh"],
                            b_row_opt["en"],
                            b_row_opt["reading_sha256"],
                        ):
                            continue
                        src_m = _pr_mod.SOURCE.fullmatch(d_row.get("source", ""))
                        base_id = src_m[1] if src_m else c_row["reference"].split("v", 1)[0]
                        spans_check: list[str] = []
                        span_ok = True
                        for col in ("zh", "en"):
                            loc_m = LOCATOR_PATH_LINE_RE.match(c_row.get(col, ""))
                            if not loc_m:
                                errors.append(f"paper_readings.tsv[{c_idx}] invalid {col} locator {c_row.get(col)!r}")
                                span_ok = False
                                break
                            rp, s_str, e_str = loc_m.group(1), loc_m.group(2), loc_m.group(3)
                            flines = _lines_for(rp)
                            st_no = int(s_str)
                            en_no = int(e_str) if e_str else st_no
                            if flines is None or not (1 <= st_no <= en_no <= len(flines)) or (en_no - st_no > 8):
                                errors.append(
                                    f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) out-of-range {col} span {c_row.get(col)!r}"
                                )
                                span_ok = False
                                break
                            span_txt = "\n".join(flines[st_no - 1 : en_no])
                            if not re.search(r"(?<![.\d])" + re.escape(base_id) + r"(?!\d)", span_txt):
                                errors.append(
                                    f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) missing citation {base_id!r} at {c_row.get(col)!r}"
                                )
                                span_ok = False
                                break
                            spans_check.append(span_txt)
                        if span_ok:
                            eff_row = dict(d_row)
                            eff_row["zh"] = c_row["zh"]
                            eff_row["en"] = c_row["en"]
                            eff_row["reference"] = c_row["reference"]
                            exp_digest = _pr_mod.record_digest(eff_row, spans_check)
                            if c_row["reading_sha256"] != exp_digest:
                                errors.append(
                                    f"paper_readings.tsv[{c_idx}] ({c_row['reference']}) cryptographic reading_sha256 mismatch "
                                    f"at ({c_row['zh']}, {c_row['en']})"
                                )

        b_cat_rows = b_ev["catalog_readings"]
        c_cat_rows = c_ev["catalog_readings"]
        if [(r["id"], r["name"]) for r in b_cat_rows] != [(r["id"], r["name"]) for r in c_cat_rows]:
            errors.append("catalog_readings.tsv (id, name, reading_sha256) set drifted: ID/name sequence changed")
        else:
            disk_cat_by_id: dict[str, dict[str, str]] = {}
            cat_tsv_path = root / "reports/catalog_readings.tsv"
            if catalog_locks and _is_real_file(cat_tsv_path):
                with cat_tsv_path.open("r", encoding="utf-8", newline="") as _cf:
                    for _drow in csv.DictReader(_cf, delimiter="	"):
                        disk_cat_by_id[_drow["id"]] = _drow
            cat_line_cache: dict[str, list[str] | None] = {}

            def _cat_line_at(locator: str) -> str | None:
                m_loc = LOCATOR_PATH_LINE_RE.match(locator)
                if not m_loc or m_loc.group(3) is not None:
                    return None
                rel_p, lno = m_loc.group(1), int(m_loc.group(2))
                if rel_p not in cat_line_cache:
                    fp = root / rel_p
                    cat_line_cache[rel_p] = fp.read_text(encoding="utf-8").splitlines() if _is_real_file(fp) else None
                fl = cat_line_cache[rel_p]
                if fl is None or not (1 <= lno <= len(fl)):
                    return None
                return fl[lno - 1]

            for b_crow, c_crow in zip(b_cat_rows, c_cat_rows):
                cid = c_crow["id"]
                if cid in catalog_locks:
                    lk = catalog_locks[cid]
                    if (
                        c_crow["name"] != lk.get("name")
                        or c_crow["zh"] != lk.get("zh")
                        or c_crow["en"] != lk.get("en")
                        or c_crow["reading_sha256"] != lk.get("reading_sha256")
                    ):
                        errors.append(
                            f"catalog_readings.tsv (id, name, reading_sha256) set drifted: {cid} drifted from pinned catalog_locks entry"
                        )
                    elif disk_cat_by_id:
                        from scripts.relocate_evidence_lines import catalog_record_digest as _cat_digest

                        d_crow = disk_cat_by_id.get(cid)
                        zh_ln = _cat_line_at(c_crow["zh"])
                        en_ln = _cat_line_at(c_crow["en"])
                        if d_crow is None or zh_ln is None or en_ln is None:
                            errors.append(
                                f"catalog_readings.tsv (id, name, reading_sha256) set drifted: {cid} missing disk locator line"
                            )
                        else:
                            eff_cat = dict(d_crow)
                            eff_cat["zh"] = c_crow["zh"]
                            eff_cat["en"] = c_crow["en"]
                            eff_cat["name"] = c_crow["name"]
                            exp_cat_sha = _cat_digest(eff_cat, [zh_ln, en_ln])
                            if c_crow["reading_sha256"] != exp_cat_sha:
                                errors.append(
                                    f"catalog_readings.tsv (id, name, reading_sha256) set drifted: {cid} cryptographic reading_sha256 mismatch"
                                )
                    needs_live_seal_verify = True
                elif c_crow["reading_sha256"] != b_crow["reading_sha256"]:
                    errors.append(
                        f"catalog_readings.tsv (id, name, reading_sha256) set drifted: unapproved reading_sha256 mutation on {cid}"
                    )

        b_claims_by_id = {r["id"]: r for r in b_ev["claim_readings"]}
        c_claims_by_id = {r["id"]: r for r in c_ev["claim_readings"]}
        if set(b_claims_by_id) != set(c_claims_by_id):
            errors.append(f"claim_readings.json ID set changed: {sorted(set(b_claims_by_id) ^ set(c_claims_by_id))}")
        else:
            for cid, b_cl in b_claims_by_id.items():
                c_cl = c_claims_by_id[cid]
                if c_cl["reference"] != b_cl["reference"]:
                    errors.append(f"claim_readings.json {cid} reference mutated")
                allowed_docs = allowed_doc_targets.get(b_cl["document"], {b_cl["document"]})
                if c_cl["document"] not in allowed_docs:
                    errors.append(
                        f"claim_readings.json {cid} moved to unauthorized document {c_cl['document']!r} "
                        f"(allowed: {sorted(allowed_docs)})"
                    )
                tsha = c_cl.get("text_sha256", {})
                if not (SHA256_HEX_RE.fullmatch(tsha.get("zh", "")) and SHA256_HEX_RE.fullmatch(tsha.get("en", ""))):
                    errors.append(f"claim_readings.json {cid} has invalid zh/en text_sha256")
                elif cid not in approved_claims and tsha != b_cl.get("text_sha256"):
                    errors.append(f"claim_readings.json {cid} text_sha256 mutated without approved claim delta")

                if cid in claim_locks:
                    lk = claim_locks[cid]
                    if (
                        c_cl["document"] != lk.get("new_document")
                        or c_cl["reading_sha256"] != lk.get("reading_sha256")
                        or tsha != lk.get("text_sha256")
                    ):
                        errors.append(f"claim_readings.json {cid} drifted from pinned claim_locks entry")
                    needs_live_seal_verify = True
                elif claim_locks and (
                    c_cl["document"] != b_cl["document"] or c_cl["reading_sha256"] != b_cl["reading_sha256"]
                ):
                    errors.append(
                        f"claim_readings.json {cid} moved or resealed without pinned claim_locks approval"
                    )
                elif c_cl["document"] == b_cl["document"] and cid not in approved_claims:
                    if c_cl["reading_sha256"] != b_cl["reading_sha256"]:
                        errors.append(f"claim_readings.json {cid} reference/reading_sha256 mutated")
                else:
                    needs_live_seal_verify = True

        if extracted_state is None and needs_live_seal_verify:
            from scripts import relocate_evidence_lines as _reloc

            reloc_res = _reloc.relocate_workspace(root, mode="check")
            r_status = getattr(reloc_res, "status", None) if not isinstance(reloc_res, dict) else reloc_res.get("status")
            r_errors = getattr(reloc_res, "errors", []) if not isinstance(reloc_res, dict) else reloc_res.get("errors", [])
            err_cnt = len(r_errors) if isinstance(r_errors, (list, tuple)) else int(r_errors)
            if r_status != "ok" or err_cnt != 0:
                errors.append(
                    f"Live cryptographic evidence digest check failed (status={r_status!r}, error_count={err_cnt})"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=f"Baseline JSON path (defaults to <root>/{DEFAULT_BASELINE_REL.as_posix()})",
    )
    parser.add_argument(
        "--generate-baseline",
        action="store_true",
        help="Programmatically extract and write the baseline conservation JSON from --root",
    )
    parser.add_argument(
        "--git-head",
        type=str,
        default=None,
        help="Optional explicit git commit SHA when generating from a clean archive snapshot without .git",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify --root against --baseline (default action when --generate-baseline is not set)",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "migration"),
        default="baseline",
        help="Verification strictness mode: 'baseline' (exact 2996be9 lock) or 'migration' (renumber-invariant)",
    )
    parser.add_argument(
        "--chapter-mapping",
        type=Path,
        default=None,
        help="Optional Option C chapter mapping JSON for migration figure/exercise binding checks",
    )
    parser.add_argument(
        "--allow-approved-deltas",
        type=Path,
        default=None,
        help="Optional JSON declaring supervisor-approved Batch 5 symbol/figure/WAV deltas",
    )
    parser.add_argument(
        "--generate-resigned-deltas",
        type=Path,
        default=None,
        help="When combined with --generate-baseline, also write an anchored approved-deltas JSON referencing --source-baseline",
    )
    parser.add_argument(
        "--source-baseline",
        type=Path,
        default=None,
        help=f"Source frozen baseline JSON for --generate-resigned-deltas (defaults to <root>/{DEFAULT_BASELINE_REL.as_posix()})",
    )
    parser.add_argument(
        "--edition",
        type=str,
        default="2026-12-25",
        help="Edition label recorded in resigned_baseline_anchor when using --generate-resigned-deltas",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON verification summary")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    baseline_path = args.baseline.resolve() if args.baseline else (root / DEFAULT_BASELINE_REL)

    if args.generate_baseline:
        payload = extract_repo_state(root, git_head_override=args.git_head)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        snap_text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n"
        baseline_path.write_text(snap_text, encoding="utf-8")
        out_summary: dict[str, Any] = {
            "status": "generated",
            "baseline": str(baseline_path),
            "baseline_git_head": payload["baseline_git_head"],
            "fingerprint_sha256": payload["fingerprint_sha256"],
            "summary_counts": payload["summary_counts"],
        }
        if args.generate_resigned_deltas is not None:
            src_path = args.source_baseline.resolve() if args.source_baseline else (root / DEFAULT_BASELINE_REL)
            if not src_path.is_file():
                print(f"ERROR: Source baseline file not found: {src_path}", file=sys.stderr)
                return 2
            src_base = json.loads(src_path.read_text(encoding="utf-8"))
            snap_rel = baseline_path.relative_to(root).as_posix()
            src_labs = {x["file"] for x in src_base["browser_labs"]}
            cur_labs = {x["file"] for x in payload["browser_labs"]}
            src_repos = {r["id"] for r in src_base["sources_lock"]["repositories"]}
            cur_repos = {r["id"] for r in payload["sources_lock"]["repositories"]}
            sc = payload["summary_counts"]
            deltas_payload = {
                "batch": f"phase2_{args.edition.replace('-', '_')}_bilingual_resign",
                "baseline_commit": src_base["baseline_git_head"],
                "rationale": (
                    f"Authorized {args.edition} full bilingual conservation baseline re-signoff anchored to "
                    f"frozen {src_base['baseline_git_head'][:7]} baseline: "
                    f"{sc['chapters_zh']}+{sc['chapters_en']} chapters, "
                    f"{sc['research_handbooks_zh']}+{sc['research_handbooks_en']} handbooks, "
                    f"{sc['browser_labs']} browser labs (+{len(cur_labs - src_labs)}), "
                    f"{sc['equation_tags_total_zh']}+{sc['equation_tags_total_en']} equation tags "
                    f"({sc['equation_tags_numeric_zh']} numeric + {sc['equation_tags_symbolic_zh']} symbolic), "
                    f"{sc['exercises_zh']}+{sc['exercises_en']} exercises, "
                    f"{sc['figures_zh']}+{sc['figures_en']} figures, {sc['quant_reports']} quant reports, "
                    f"{sc['student_todos']}/{sc['student_stub_files']} student TODO stubs, "
                    f"{sc['audio_synthetic_wavs']}+{sc['audio_recorded_wavs']} WAVs, "
                    f"{sc['lockfile_repositories']} pinned upstream repositories (+{len(cur_repos - src_repos)}), "
                    f"and {sc['evidence_locks_total']} evidence locks. "
                    f"Cryptographically pins {snap_rel} file SHA-256 and payload fingerprint_sha256 for zero-drift tamper detection."
                ),
                "resigned_baseline_anchor": {
                    "edition": args.edition,
                    "snapshot_path": snap_rel,
                    "snapshot_file_sha256": _sha256_bytes(snap_text.encode("utf-8")),
                    "snapshot_fingerprint_sha256": payload["fingerprint_sha256"],
                    "source_baseline_fingerprint_sha256": src_base["fingerprint_sha256"],
                    "approved_structural_deltas": {
                        "browser_labs_added": sorted(cur_labs - src_labs),
                        "lockfile_repositories_added": sorted(cur_repos - src_repos),
                        "summary_counts": dict(sc),
                    },
                },
            }
            deltas_out = args.generate_resigned_deltas.resolve()
            deltas_out.parent.mkdir(parents=True, exist_ok=True)
            deltas_out.write_text(
                json.dumps(deltas_payload, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            out_summary["resigned_deltas"] = str(deltas_out)
            out_summary["snapshot_file_sha256"] = deltas_payload["resigned_baseline_anchor"]["snapshot_file_sha256"]
        print(json.dumps(out_summary, ensure_ascii=False, indent=2))
        return 0

    if not baseline_path.is_file():
        print(f"ERROR: Baseline fingerprint file not found: {baseline_path}", file=sys.stderr)
        return 2

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    mapping_path = args.chapter_mapping
    if mapping_path is not None and not mapping_path.is_file():
        print(f"ERROR: Chapter mapping file not found: {mapping_path}", file=sys.stderr)
        return 2
    if mapping_path is None and (root / DEFAULT_MAPPING_REL).is_file():
        mapping_path = root / DEFAULT_MAPPING_REL
    mapping_json = json.loads(mapping_path.read_text(encoding="utf-8")) if mapping_path and mapping_path.is_file() else None
    if args.allow_approved_deltas is not None and not args.allow_approved_deltas.is_file():
        print(f"ERROR: Approved deltas file not found: {args.allow_approved_deltas}", file=sys.stderr)
        return 2
    deltas_json = (
        json.loads(args.allow_approved_deltas.read_text(encoding="utf-8"))
        if args.allow_approved_deltas
        else None
    )

    errors = verify_conservation(
        root,
        baseline,
        mode=args.mode,
        mapping_json=mapping_json,
        approved_deltas=deltas_json,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "status": "PASS" if not errors else "FAIL",
                    "mode": args.mode,
                    "error_count": len(errors),
                    "errors": errors,
                    "baseline_fingerprint_sha256": baseline.get("fingerprint_sha256", ""),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        if errors:
            print(f"[FAIL] Phase 2 conservation check ({args.mode}) found {len(errors)} violation(s):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        else:
            sc = baseline["summary_counts"]
            edition_note = ""
            if args.mode == "migration" and isinstance(deltas_json, dict) and "resigned_baseline_anchor" in deltas_json:
                anchor = deltas_json["resigned_baseline_anchor"]
                snap_p = (root / anchor["snapshot_path"]).resolve()
                if snap_p.is_file():
                    sc = json.loads(snap_p.read_text(encoding="utf-8"))["summary_counts"]
                edition_note = f" [anchored={anchor.get('edition', '')}]"
            print(
                f"[PASS] Phase 2 conservation check ({args.mode}{edition_note}): "
                f"chapters={sc['chapters_zh']}+{sc['chapters_en']}, "
                f"eq_tags={sc['equation_tags_total_zh']} ({sc['equation_tags_numeric_zh']}+{sc['equation_tags_symbolic_zh']}), "
                f"exercises={sc['exercises_zh']}+{sc['exercises_en']}, "
                f"todos={sc['student_todos']}/{sc['student_stub_files']}, "
                f"figs={sc['figures_zh']}+{sc['figures_en']}, "
                f"reports={sc['quant_reports']}, "
                f"audio={sc['audio_synthetic_wavs']}+{sc['audio_recorded_wavs']}, "
                f"locks={sc['lockfile_repositories']}, "
                f"evidence={sc['evidence_locks_total']}"
            )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
