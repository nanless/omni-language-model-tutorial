#!/usr/bin/env python3
"""Global unique-key SSOT counter & registry guard (Wave 0 · Guard N-02).

Pure Python stdlib script that:
  1. Recomputes all core repository asset counts directly from disk unique keys
     into ``schema/counts_ssot.json`` (never trusting stale summary numbers).
  2. Enforces ``validate_datasets_benchmarks_ssot()`` against
     ``schema/datasets_benchmarks_ssot.json`` and ``reports/catalog_readings.tsv``
     (unique primary keys, ``B46`` tombstone, ``B57=FLEURS-R``,
     ``B59=Seed-TTS-Eval``, zero loss/redefinition of all 176 legacy keys, and
     zero denylisted arXiv IDs).
  3. Enforces ``validate_exercise_registry()`` against
     ``schema/exercise_registry_v3.json`` and all 23 physical exercise suites
     (plus any future v3 suites under ``codes/kernels/exercises/``): every
     ``legacy_cli_spec_id`` resolves to a real ``ExerciseSpec`` with zero
     duplicates and 100% coverage of all 338 legacy specs.
  4. Hard-asserts ``reports/`` contains exactly 21 files (no scratch markdown
     leaks and no accidental deletions).

Usage:
    python3 scripts/sync_counts_ssot.py --write
    python3 scripts/sync_counts_ssot.py --check
    python3 scripts/sync_counts_ssot.py --bootstrap-registries
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

REPORTS_EXPECTED_COUNT = 21
CATALOG_TSV_REL = Path("reports/catalog_readings.tsv")
COUNTS_SSOT_REL = Path("schema/counts_ssot.json")
DATASETS_SSOT_REL = Path("schema/datasets_benchmarks_ssot.json")
EXERCISE_REG_REL = Path("schema/exercise_registry_v3.json")
SOURCES_LOCK_REL = Path("codes/chapters/ch00/SOURCES.lock.json")
MANIFEST_REL = Path("scripts/book_manifest.json")

_CORPUS_ID_RE = re.compile(r"^D\d+[a-z]?$")
_BENCH_ID_RE = re.compile(r"^B\d+[a-z]?$")
_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_LAB_HTML_RE = re.compile(r"^(lab|sim)\d+.*\.html$", re.IGNORECASE)
_TOY_PY_RE = re.compile(r"^toy\d{2}_.+\.py$")
_WORKSHOP_DIR_RE = re.compile(r"^\d{2}_.+$")
_EX_MD_RE = re.compile(r"^ex\d+_.+\.md$")
_EXPORT_ARRAY_RE = re.compile(r"\bconst\s+(?:LABS|SIMS)\s*=\s*\[")
_META_REFRESH_RE = re.compile(r'<meta\s+[^>]*http-equiv=["\']refresh["\']', re.IGNORECASE)
_REDIRECT_SHELL_HINT_RE = re.compile(
    r'data-redirect-target|window\.location\.replace\s*\(|location\.href\s*=',
    re.IGNORECASE,
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_arxiv_id(text: str) -> str | None:
    if not text:
        return None
    m = _ARXIV_ID_RE.search(text)
    if not m:
        return None
    # Only extract when URL clearly points to arXiv or explicit arXiv: prefix
    low = text.lower()
    if "arxiv.org" in low or "arxiv:" in low or re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", text.strip()):
        return m.group(1)
    return None


def _load_denylisted_arxiv_ids(root: Path) -> set[str]:
    manifest_path = root / MANIFEST_REL
    if not manifest_path.is_file():
        return set()
    manifest = _load_json(manifest_path)
    return {str(x).strip() for x in manifest.get("denylisted_arxiv_ids", []) if str(x).strip()}


def _load_cutoff_date(root: Path) -> str:
    manifest_path = root / MANIFEST_REL
    if manifest_path.is_file():
        manifest = _load_json(manifest_path)
        val = str(manifest.get("edition_cutoff_date") or "").strip()
        if val:
            return val
    return "2026-12-25"


def _load_catalog_tsv(root: Path) -> list[dict[str, str]]:
    tsv_path = root / CATALOG_TSV_REL
    if not tsv_path.is_file():
        raise FileNotFoundError(f"Missing baseline catalog TSV: {tsv_path}")
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        return [dict(row) for row in reader if (row.get("id") or "").strip()]


# ---------------------------------------------------------------------------
# Physical Exercise Suite Discovery (stdlib importlib over real ChapterCLIs)
# ---------------------------------------------------------------------------


def _discover_suite_paths(root: Path) -> tuple[list[Path], list[Path]]:
    ch_root = root / "codes" / "chapters"
    legacy_paths = sorted(ch_root.glob("ch*/chapter*.py")) + sorted(
        ch_root.glob("appendix_*/verify_*.py")
    )
    v3_root = root / "codes" / "kernels" / "exercises"
    v3_paths = sorted(v3_root.glob("vol*_v3_exercises.py")) if v3_root.is_dir() else []
    return legacy_paths, v3_paths


def _load_cli_from_path(root: Path, path: Path) -> tuple[str, Any]:
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    module_name = ".".join(path.relative_to(root).with_suffix("").parts)
    module = importlib.import_module(module_name)
    if hasattr(module, "CLI"):
        cli = module.CLI
    elif hasattr(module, "build_cli"):
        cli = module.build_cli()
    elif hasattr(module, "_build_cli"):
        cli = module._build_cli()
    else:
        raise AttributeError(f"Module {module_name} does not expose CLI / build_cli / _build_cli")
    return module_name, cli


def _discover_student_tasks(root: Path) -> dict[str, str]:
    """Map student task ID -> physical package name (e.g. 'E00-01' -> 'ch00')."""
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    task_map: dict[str, str] = {}
    ch_root = root / "codes" / "chapters"
    for student_dir in sorted(ch_root.glob("ch*/student")):
        if not student_dir.is_dir() or not (student_dir / "__init__.py").is_file():
            continue
        pkg_name = student_dir.parent.name
        mod = importlib.import_module(f"codes.chapters.{pkg_name}.student")
        raw = getattr(mod, "STUDENT_TASKS", None)
        if raw is None:
            continue
        tasks = list(raw.values()) if isinstance(raw, dict) else list(raw)
        for task in tasks:
            tid = str(getattr(task, "id", "")).strip()
            if tid:
                task_map[tid] = pkg_name
    return task_map


def _load_legacy_case_keys(root: Path) -> set[str]:
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        mod = importlib.import_module("scripts.exercise_numeric_checks")
        cases = getattr(mod, "CASES", {})
        return set(cases.keys()) if isinstance(cases, dict) else set()
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# Bootstrap Generators (only invoked via explicit --bootstrap-registries)
# ---------------------------------------------------------------------------


def bootstrap_datasets_benchmarks_ssot(root: Path = ROOT) -> dict[str, Any]:
    """Generate the initial 176-row baseline for schema/datasets_benchmarks_ssot.json."""
    rows = _load_catalog_tsv(root)
    corpora: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
    tombstones: list[str] = []

    for row in rows:
        item_id = row["id"].strip()
        name = row["name"].strip()
        source_url = row["source"].strip()
        arxiv_id = _extract_arxiv_id(source_url)
        is_tombstone = item_id == "B46"
        if is_tombstone:
            tombstones.append(item_id)

        entry: dict[str, Any] = {
            "id": item_id,
            "kind": "corpus" if item_id.startswith("D") else "benchmark",
            "name": name,
            "status": "retracted_tombstone" if is_tombstone else "active",
            "active": not is_tombstone,
            "source_url": source_url,
            "arxiv_id": arxiv_id,
            "locator": row.get("locator", "").strip(),
            "finding_zh": row.get("finding", "").strip(),
            "scope": row.get("scope", "").strip(),
            "reading_sha256": row.get("reading_sha256", "").strip(),
            "hb06_ref_zh": row.get("zh", "").strip(),
            "hb06_ref_en": row.get("en", "").strip(),
            "catalog_origin": "v2_baseline",
            "book_featured": False,
        }
        if is_tombstone:
            entry["tombstone_reason"] = (
                "Withdrawn ICLR 2027 submission (OpenReview Ik1wWn6iIr); permanently "
                "tombstoned and excluded from active counts to prevent B47..B126 ID drift."
            )

        if item_id.startswith("D"):
            corpora.append(entry)
        elif item_id.startswith("B"):
            benchmarks.append(entry)
        else:
            raise ValueError(f"Unexpected catalog ID prefix in TSV: {item_id!r}")

    corpora_active = sum(1 for c in corpora if c["active"])
    benchmarks_active = sum(1 for b in benchmarks if b["active"])

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "cutoff_date": _load_cutoff_date(root),
        "source_baseline": CATALOG_TSV_REL.as_posix(),
        "baseline_catalog_rows": len(rows),
        "target_active_v3": 269,
        "tombstones": sorted(set(tombstones)),
        "counts": {
            "corpora_total": len(corpora),
            "corpora_active": corpora_active,
            "benchmarks_total": len(benchmarks),
            "benchmarks_active": benchmarks_active,
            "tombstone_count": len(set(tombstones)),
            "active_total": corpora_active + benchmarks_active,
            "total_slots": len(corpora) + len(benchmarks),
        },
        "corpora": corpora,
        "benchmarks": benchmarks,
    }
    _write_json(root / DATASETS_SSOT_REL, payload)
    return payload


def _is_v4_active(manifest: dict[str, Any]) -> bool:
    v4 = manifest.get("v4_architecture")
    return isinstance(v4, dict) and v4.get("active") is True


def _active_volume_count(manifest: dict[str, Any]) -> int:
    for arch_key in ("v4_architecture", "v3_architecture", "v2_architecture"):
        arch = manifest.get(arch_key)
        if not isinstance(arch, dict):
            continue
        if arch_key in ("v4_architecture", "v3_architecture") and arch.get("active") is not True:
            continue
        vols = arch.get("pdf_volumes") or arch.get("volumes")
        if isinstance(vols, (dict, list)) and vols:
            return len(vols)
    return 0


def _active_exercise_books(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    for arch_key in ("v4_architecture", "v3_architecture"):
        arch = manifest.get(arch_key)
        if isinstance(arch, dict) and arch.get("active") is True:
            arch_books = arch.get("exercise_books")
            if isinstance(arch_books, list) and arch_books:
                return [b for b in arch_books if isinstance(b, dict) and b.get("authored", True)]
    v2 = manifest.get("v2_architecture")
    v2_books = v2.get("exercise_books") if isinstance(v2, dict) else None
    raw = v2_books if isinstance(v2_books, list) else manifest.get("exercise_books", [])
    return [b for b in (raw or []) if isinstance(b, dict) and b.get("authored", True)]


def _build_pkg_chapter_meta(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    manifest = _load_json(root / MANIFEST_REL)
    ex_file_by_chapter: dict[str, str] = {}
    for ex_doc in _active_exercise_books(manifest):
        cid = str(ex_doc.get("chapter_id") or "").strip()
        ef = str(ex_doc.get("file") or "").strip()
        if cid and ef:
            ex_file_by_chapter[cid] = ef

    pkg_to_chapters: dict[str, list[dict[str, Any]]] = {}
    for ch in manifest.get("chapters", []):
        if ch.get("id") == "quickstart":
            continue
        pkg = ch.get("code_pkg")
        if pkg:
            pkg_to_chapters.setdefault(str(pkg), []).append(ch)
    return pkg_to_chapters, ex_file_by_chapter


def _infer_chapter_for_spec(
    pkg: str,
    spec_id: str,
    textbook_ids: tuple[str, ...],
    pkg_to_chapters: dict[str, list[dict[str, Any]]],
    ex_file_by_chapter: dict[str, str],
) -> tuple[str, str]:
    candidates = pkg_to_chapters.get(pkg, [])
    primary_tb = textbook_ids[0] if textbook_ids else spec_id
    m = re.match(r"^E(\d{2})-", primary_tb, re.IGNORECASE)
    if m:
        topic_no = int(m.group(1))
        for ch in candidates:
            if ch.get("topic_no") == topic_no:
                cid = str(ch["id"])
                ex_file = ex_file_by_chapter.get(cid, str(ch.get("file") or ""))
                return cid, ex_file
    if candidates:
        cid = str(candidates[0]["id"])
        ex_file = ex_file_by_chapter.get(cid, str(candidates[0].get("file") or ""))
        return cid, ex_file
    return pkg, ""


def bootstrap_exercise_registry_v3(root: Path = ROOT) -> dict[str, Any]:
    """Generate the initial 338-spec baseline for schema/exercise_registry_v3.json."""
    legacy_paths, _ = _discover_suite_paths(root)
    pkg_to_chapters, ex_file_by_chapter = _build_pkg_chapter_meta(root)
    student_tasks = _discover_student_tasks(root)
    legacy_cases = _load_legacy_case_keys(root)

    active_exercises: list[dict[str, Any]] = []
    archived_cli_extensions: list[dict[str, Any]] = []
    packages_summary: list[dict[str, Any]] = []

    for path in legacy_paths:
        pkg = path.parent.name
        module_name, cli = _load_cli_from_path(root, path)
        packages_summary.append(
            {
                "physical_pkg": pkg,
                "runner_module": module_name,
                "spec_count": len(cli.specs),
                "textbook_id_count": sum(len(s.textbook_ids) for s in cli.specs),
            }
        )
        for spec in cli.specs:
            tb_ids = tuple(str(x).upper() for x in spec.textbook_ids)
            chapter_id, ex_file = _infer_chapter_for_spec(
                pkg, spec.id, tb_ids, pkg_to_chapters, ex_file_by_chapter
            )
            legacy_book_ids: list[str] = []
            for cand in (*tb_ids, spec.id, *spec.aliases):
                c_str = str(cand).strip()
                if c_str and c_str not in legacy_book_ids:
                    legacy_book_ids.append(c_str)

            student_task_id = spec.id if spec.id in student_tasks else None
            if tb_ids:
                primary_book_id = tb_ids[0]
                case_key = primary_book_id if primary_book_id in legacy_cases else spec.id
                active_exercises.append(
                    {
                        "book_id": primary_book_id,
                        "textbook_ids": list(tb_ids),
                        "ex_file": ex_file,
                        "chapter_id": chapter_id,
                        "physical_pkg": pkg,
                        "runner_module": module_name,
                        "legacy_cli_spec_id": spec.id,
                        "cli_spec_id": spec.id,
                        "check_registry": "legacy",
                        "case_key": case_key,
                        "legacy_book_ids": legacy_book_ids,
                        "student_task_id": student_task_id,
                        "tier": int(spec.tier),
                        "title_zh": str(spec.title_zh),
                        "title_en": str(spec.title_en),
                    }
                )
            else:
                archived_cli_extensions.append(
                    {
                        "book_id": None,
                        "textbook_ids": [],
                        "ex_file": None,
                        "chapter_id": chapter_id,
                        "physical_pkg": pkg,
                        "runner_module": module_name,
                        "legacy_cli_spec_id": spec.id,
                        "cli_spec_id": spec.id,
                        "check_registry": "legacy",
                        "case_key": spec.id,
                        "legacy_book_ids": legacy_book_ids,
                        "student_task_id": student_task_id,
                        "tier": int(spec.tier),
                        "title_zh": str(spec.title_zh),
                        "title_en": str(spec.title_en),
                        "status": "cli_only_extension",
                    }
                )

    active_tb_count = sum(len(e["textbook_ids"]) for e in active_exercises)
    total_specs = len(active_exercises) + len(archived_cli_extensions)
    student_mapped = sum(
        1
        for e in (*active_exercises, *archived_cli_extensions)
        if e.get("student_task_id")
    )

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "cutoff_date": _load_cutoff_date(root),
        "architecture": "three_layer_decoupled_dual_namespace",
        "target_active_v3": 420,
        "counts": {
            "legacy_physical_packages": len(packages_summary),
            "v3_extension_packages": 0,
            "active_cli_specs": len(active_exercises),
            "active_textbook_exercises": active_tb_count,
            "archived_cli_extensions": len(archived_cli_extensions),
            "total_registered_cli_specs": total_specs,
            "legacy_specs_covered": total_specs,
            "student_tasks_mapped": student_mapped,
        },
        "physical_packages": packages_summary,
        "active_exercises": active_exercises,
        "archived_cli_extensions": archived_cli_extensions,
    }
    _write_json(root / EXERCISE_REG_REL, payload)
    return payload


# ---------------------------------------------------------------------------
# Validator 1: Datasets & Benchmarks SSOT
# ---------------------------------------------------------------------------


def validate_datasets_benchmarks_ssot(root: Path = ROOT) -> tuple[list[str], dict[str, Any]]:
    """Validate schema/datasets_benchmarks_ssot.json against catalog_readings.tsv & redlines."""
    errors: list[str] = []
    ssot_path = root / DATASETS_SSOT_REL
    if not ssot_path.is_file():
        return [f"Missing required SSOT file: {DATASETS_SSOT_REL.as_posix()}"], {}

    try:
        data = _load_json(ssot_path)
    except Exception as exc:
        return [f"{DATASETS_SSOT_REL.as_posix()}: invalid JSON ({exc})"], {}

    if not isinstance(data, dict):
        return [f"{DATASETS_SSOT_REL.as_posix()}: top-level value must be a JSON object"], {}

    if not isinstance(data.get("schema_version"), str) or not data["schema_version"].strip():
        errors.append("datasets_benchmarks_ssot: missing or empty 'schema_version'")

    corpora = data.get("corpora")
    benchmarks = data.get("benchmarks")
    tombstones_raw = data.get("tombstones")

    if not isinstance(corpora, list):
        errors.append("datasets_benchmarks_ssot: 'corpora' must be a list")
        corpora = []
    if not isinstance(benchmarks, list):
        errors.append("datasets_benchmarks_ssot: 'benchmarks' must be a list")
        benchmarks = []
    if not isinstance(tombstones_raw, list) or not all(isinstance(x, str) and x.strip() for x in tombstones_raw):
        errors.append("datasets_benchmarks_ssot: 'tombstones' must be a list of non-empty strings")
        tombstones_set: set[str] = set()
    else:
        if len(tombstones_raw) != len(set(tombstones_raw)):
            errors.append("datasets_benchmarks_ssot: duplicate entries in 'tombstones'")
        tombstones_set = {x.strip() for x in tombstones_raw}

    denylisted_arxiv = _load_denylisted_arxiv_ids(root)
    seen_ids: set[str] = set()
    corpora_by_id: dict[str, dict[str, Any]] = {}
    benchmarks_by_id: dict[str, dict[str, Any]] = {}
    all_by_id: dict[str, dict[str, Any]] = {}

    for group_label, items, id_re, bucket in (
        ("corpora", corpora, _CORPUS_ID_RE, corpora_by_id),
        ("benchmarks", benchmarks, _BENCH_ID_RE, benchmarks_by_id),
    ):
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"datasets_benchmarks_ssot.{group_label}[{idx}]: entry must be an object")
                continue
            iid = str(item.get("id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not iid or not id_re.fullmatch(iid):
                errors.append(
                    f"datasets_benchmarks_ssot.{group_label}[{idx}]: malformed primary key {iid!r}"
                )
                continue
            if iid in seen_ids:
                errors.append(f"datasets_benchmarks_ssot: duplicate primary key {iid!r}")
                continue
            seen_ids.add(iid)
            bucket[iid] = item
            all_by_id[iid] = item

            if not name:
                errors.append(f"datasets_benchmarks_ssot[{iid}]: missing non-empty 'name'")

            status = str(item.get("status") or ("retracted_tombstone" if iid in tombstones_set else "active")).strip()
            active_val = item.get("active")
            if not isinstance(active_val, bool):
                errors.append(f"datasets_benchmarks_ssot[{iid}]: 'active' must be a boolean")
            elif status == "retracted_tombstone":
                if active_val is not False:
                    errors.append(f"datasets_benchmarks_ssot[{iid}]: retracted_tombstone must have active=false")
                if iid not in tombstones_set:
                    errors.append(f"datasets_benchmarks_ssot[{iid}]: retracted_tombstone missing from 'tombstones'")
            elif iid in tombstones_set:
                errors.append(
                    f"datasets_benchmarks_ssot[{iid}]: listed in 'tombstones' but status={status!r} (expected 'retracted_tombstone')"
                )

            # Check denylisted arXiv IDs
            for field in ("arxiv_id", "source_url", "source"):
                raw_val = item.get(field)
                if isinstance(raw_val, str) and raw_val.strip():
                    for found in _ARXIV_ID_RE.findall(raw_val):
                        if found in denylisted_arxiv:
                            errors.append(
                                f"datasets_benchmarks_ssot[{iid}]: denylisted arXiv ID {found!r} in {field!r}"
                            )

    # Mandatory anchor assertions: B46 tombstone, B57 = FLEURS-R, B59 = Seed-TTS-Eval
    if "B46" in all_by_id:
        b46 = all_by_id["B46"]
        if b46.get("status") != "retracted_tombstone" or b46.get("active") is not False:
            errors.append(
                "datasets_benchmarks_ssot[B46]: must be status='retracted_tombstone' and active=false"
            )
        if "B46" not in tombstones_set:
            errors.append("datasets_benchmarks_ssot: 'B46' must be declared in 'tombstones'")

    b57 = benchmarks_by_id.get("B57")
    if b57 is None:
        errors.append("datasets_benchmarks_ssot: missing required anchor benchmark 'B57' (FLEURS-R)")
    elif str(b57.get("name") or "").strip().lower() != "fleurs-r":
        errors.append(
            f"datasets_benchmarks_ssot[B57]: expected 'FLEURS-R', got {b57.get('name')!r}"
        )

    b59 = benchmarks_by_id.get("B59")
    if b59 is None:
        errors.append("datasets_benchmarks_ssot: missing required anchor benchmark 'B59' (Seed-TTS-Eval)")
    elif str(b59.get("name") or "").strip().lower() != "seed-tts-eval":
        errors.append(
            f"datasets_benchmarks_ssot[B59]: expected 'Seed-TTS-Eval'/'SEED-TTS-Eval', got {b59.get('name')!r}"
        )

    # Align with all 176 historical primary keys in reports/catalog_readings.tsv
    try:
        tsv_rows = _load_catalog_tsv(root)
    except Exception as exc:
        errors.append(f"datasets_benchmarks_ssot: failed to read {CATALOG_TSV_REL.as_posix()} ({exc})")
        tsv_rows = []

    if tsv_rows:
        tsv_ids = [r["id"].strip() for r in tsv_rows]
        if len(tsv_ids) != 176 or len(set(tsv_ids)) != 176:
            errors.append(
                f"reports/catalog_readings.tsv: expected 176 unique rows, got {len(tsv_ids)} ({len(set(tsv_ids))} unique)"
            )
        for row in tsv_rows:
            tid = row["id"].strip()
            tname = row["name"].strip()
            tsha = row.get("reading_sha256", "").strip()
            expected_bucket = corpora_by_id if tid.startswith("D") else benchmarks_by_id
            rec = expected_bucket.get(tid)
            if rec is None:
                errors.append(
                    f"datasets_benchmarks_ssot: missing legacy catalog_readings.tsv primary key {tid!r} ({tname})"
                )
                continue
            rname = str(rec.get("name") or "").strip()
            if rname.lower() != tname.lower():
                errors.append(
                    f"datasets_benchmarks_ssot[{tid}]: name drift vs catalog_readings.tsv "
                    f"({rname!r} != {tname!r})"
                )
            rsha = str(rec.get("reading_sha256") or "").strip()
            if rsha and tsha and rsha != tsha:
                errors.append(
                    f"datasets_benchmarks_ssot[{tid}]: reading_sha256 mismatch vs catalog_readings.tsv"
                )
            src = str(rec.get("source_url") or rec.get("source") or "").strip()
            if not src:
                errors.append(f"datasets_benchmarks_ssot[{tid}]: missing source_url")

    corpora_active = sum(1 for c in corpora_by_id.values() if c.get("active") is True)
    benchmarks_active = sum(1 for b in benchmarks_by_id.values() if b.get("active") is True)
    tombstone_in_items = sum(
        1 for it in all_by_id.values() if it.get("status") == "retracted_tombstone"
    )
    book_featured_corpora = sum(
        1 for c in corpora_by_id.values() if c.get("active") is True and c.get("book_featured") is True
    )
    book_featured_benchmarks = sum(
        1 for b in benchmarks_by_id.values() if b.get("active") is True and b.get("book_featured") is True
    )

    summary = {
        "corpora_total": len(corpora_by_id),
        "corpora_active": corpora_active,
        "benchmarks_total": len(benchmarks_by_id),
        "benchmarks_active": benchmarks_active,
        "tombstone_count": tombstone_in_items,
        "tombstones": sorted(tombstones_set),
        "active_total": corpora_active + benchmarks_active,
        "total_slots": len(corpora_by_id) + len(benchmarks_by_id),
        "baseline_catalog_rows": len(tsv_rows),
        "book_featured_corpora": book_featured_corpora,
        "book_featured_benchmarks": book_featured_benchmarks,
        "book_featured_total": book_featured_corpora + book_featured_benchmarks,
    }

    declared_counts = data.get("counts")
    if isinstance(declared_counts, dict):
        for k in (
            "corpora_total",
            "corpora_active",
            "benchmarks_total",
            "benchmarks_active",
            "tombstone_count",
            "active_total",
            "total_slots",
        ):
            if k in declared_counts and declared_counts[k] != summary[k]:
                errors.append(
                    f"datasets_benchmarks_ssot.counts.{k}: declared {declared_counts[k]} != computed {summary[k]}"
                )

    return errors, summary


# ---------------------------------------------------------------------------
# Validator 2: Exercise Registry v3
# ---------------------------------------------------------------------------


def validate_exercise_registry(root: Path = ROOT) -> tuple[list[str], dict[str, Any]]:
    """Validate schema/exercise_registry_v3.json against real ChapterCLI ExerciseSpecs."""
    errors: list[str] = []
    reg_path = root / EXERCISE_REG_REL
    if not reg_path.is_file():
        return [f"Missing required registry file: {EXERCISE_REG_REL.as_posix()}"], {}

    try:
        data = _load_json(reg_path)
    except Exception as exc:
        return [f"{EXERCISE_REG_REL.as_posix()}: invalid JSON ({exc})"], {}

    if not isinstance(data, dict):
        return [f"{EXERCISE_REG_REL.as_posix()}: top-level value must be a JSON object"], {}

    if not isinstance(data.get("schema_version"), str) or not data["schema_version"].strip():
        errors.append("exercise_registry_v3: missing or empty 'schema_version'")

    active_exercises = data.get("active_exercises")
    archived_extensions = data.get("archived_cli_extensions", [])
    if not isinstance(active_exercises, list):
        errors.append("exercise_registry_v3: 'active_exercises' must be a list")
        active_exercises = []
    if not isinstance(archived_extensions, list):
        errors.append("exercise_registry_v3: 'archived_cli_extensions' must be a list")
        archived_extensions = []

    # Load all real legacy physical suites + any v3 extension suites
    legacy_paths, v3_paths = _discover_suite_paths(root)
    legacy_specs_by_mod: dict[str, set[str]] = {}
    all_specs_by_mod: dict[str, set[str]] = {}
    legacy_global_specs: dict[str, str] = {}

    for path in legacy_paths:
        try:
            mod_name, cli = _load_cli_from_path(root, path)
        except Exception as exc:
            errors.append(f"exercise_registry_v3: failed to load legacy suite {path}: {exc}")
            continue
        spec_ids = {str(s.id) for s in cli.specs}
        legacy_specs_by_mod[mod_name] = spec_ids
        all_specs_by_mod[mod_name] = spec_ids
        for sid in spec_ids:
            if sid in legacy_global_specs:
                errors.append(
                    f"exercise_registry_v3: duplicate legacy ExerciseSpec {sid!r} in "
                    f"{legacy_global_specs[sid]} and {mod_name}"
                )
            legacy_global_specs[sid] = mod_name

    for path in v3_paths:
        try:
            mod_name, cli = _load_cli_from_path(root, path)
        except Exception as exc:
            errors.append(f"exercise_registry_v3: failed to load v3 suite {path}: {exc}")
            continue
        all_specs_by_mod[mod_name] = {str(s.id) for s in cli.specs}

    student_tasks = _discover_student_tasks(root)
    legacy_cases = _load_legacy_case_keys(root)

    seen_book_ids: set[str] = set()
    seen_textbook_ids: set[str] = set()
    seen_cli_spec_ids: set[str] = set()
    seen_legacy_spec_ids: set[str] = set()
    seen_student_task_ids: set[str] = set()

    def _check_entry(entry: Any, idx: int, section: str) -> None:
        if not isinstance(entry, dict):
            errors.append(f"exercise_registry_v3.{section}[{idx}]: entry must be an object")
            return

        runner_mod = str(entry.get("runner_module") or "").strip()
        cli_spec_id = str(entry.get("cli_spec_id") or "").strip()
        legacy_id_raw = entry.get("legacy_cli_spec_id")
        legacy_id = str(legacy_id_raw).strip() if isinstance(legacy_id_raw, str) and legacy_id_raw.strip() else None

        if not runner_mod:
            errors.append(f"exercise_registry_v3.{section}[{idx}]: missing 'runner_module'")
        if not cli_spec_id:
            errors.append(f"exercise_registry_v3.{section}[{idx}]: missing 'cli_spec_id'")
        else:
            if cli_spec_id in seen_cli_spec_ids:
                errors.append(f"exercise_registry_v3: duplicate cli_spec_id {cli_spec_id!r}")
            seen_cli_spec_ids.add(cli_spec_id)
            if runner_mod in all_specs_by_mod and cli_spec_id not in all_specs_by_mod[runner_mod]:
                errors.append(
                    f"exercise_registry_v3.{section}[{idx}]: cli_spec_id {cli_spec_id!r} "
                    f"not found in real suite {runner_mod}"
                )

        if legacy_id is not None:
            if legacy_id in seen_legacy_spec_ids:
                errors.append(f"exercise_registry_v3: duplicate legacy_cli_spec_id {legacy_id!r}")
            seen_legacy_spec_ids.add(legacy_id)
            if legacy_id not in legacy_global_specs:
                errors.append(
                    f"exercise_registry_v3.{section}[{idx}]: legacy_cli_spec_id {legacy_id!r} "
                    "does not exist in any of the 23 physical ExerciseSpec suites"
                )
            elif runner_mod and legacy_global_specs[legacy_id] != runner_mod:
                errors.append(
                    f"exercise_registry_v3.{section}[{idx}]: legacy_cli_spec_id {legacy_id!r} "
                    f"belongs to {legacy_global_specs[legacy_id]}, not {runner_mod}"
                )

        if section == "active_exercises":
            book_id = str(entry.get("book_id") or "").strip()
            if not book_id:
                errors.append(f"exercise_registry_v3.active_exercises[{idx}]: missing 'book_id'")
            else:
                if book_id in seen_book_ids:
                    errors.append(f"exercise_registry_v3: duplicate book_id {book_id!r}")
                seen_book_ids.add(book_id)

            raw_tb = entry.get("textbook_ids")
            tb_list = (
                [str(x).strip() for x in raw_tb if str(x).strip()]
                if isinstance(raw_tb, list) and raw_tb
                else ([book_id] if book_id else [])
            )
            for tb in tb_list:
                if tb in seen_textbook_ids:
                    errors.append(f"exercise_registry_v3: duplicate textbook_id {tb!r}")
                seen_textbook_ids.add(tb)

        st_id = entry.get("student_task_id")
        if isinstance(st_id, str) and st_id.strip():
            st_clean = st_id.strip()
            if st_clean in seen_student_task_ids:
                errors.append(f"exercise_registry_v3: duplicate student_task_id {st_clean!r}")
            seen_student_task_ids.add(st_clean)
            if student_tasks and st_clean not in student_tasks:
                errors.append(
                    f"exercise_registry_v3.{section}[{idx}]: unknown student_task_id {st_clean!r}"
                )

        check_reg = str(entry.get("check_registry") or "").strip()
        case_key = str(entry.get("case_key") or "").strip()
        if check_reg == "legacy" and legacy_cases and case_key and case_key not in legacy_cases:
            errors.append(
                f"exercise_registry_v3.{section}[{idx}]: legacy case_key {case_key!r} missing from exercise_numeric_checks.CASES"
            )

    for idx, entry in enumerate(active_exercises):
        _check_entry(entry, idx, "active_exercises")
    for idx, entry in enumerate(archived_extensions):
        _check_entry(entry, idx, "archived_cli_extensions")

    # Conservation check: every real legacy ExerciseSpec must be registered
    missing_legacy = sorted(set(legacy_global_specs.keys()) - seen_legacy_spec_ids)
    if missing_legacy:
        errors.append(
            f"exercise_registry_v3: {len(missing_legacy)} real legacy ExerciseSpec IDs missing from registry: "
            f"{missing_legacy[:10]}"
        )

    summary = {
        "legacy_physical_packages": len(legacy_specs_by_mod),
        "v3_extension_packages": len(v3_paths),
        "active_cli_specs": len(active_exercises),
        "active_textbook_exercises": len(seen_textbook_ids),
        "archived_cli_extensions": len(archived_extensions),
        "total_registered_cli_specs": len(active_exercises) + len(archived_extensions),
        "legacy_specs_covered": len(seen_legacy_spec_ids),
        "legacy_specs_on_disk": len(legacy_global_specs),
        "student_tasks_mapped": len(seen_student_task_ids),
    }

    declared_counts = data.get("counts")
    if isinstance(declared_counts, dict):
        for k in (
            "legacy_physical_packages",
            "v3_extension_packages",
            "active_cli_specs",
            "active_textbook_exercises",
            "archived_cli_extensions",
            "total_registered_cli_specs",
            "legacy_specs_covered",
            "student_tasks_mapped",
        ):
            if k in declared_counts and declared_counts[k] != summary[k]:
                errors.append(
                    f"exercise_registry_v3.counts.{k}: declared {declared_counts[k]} != computed {summary[k]}"
                )

    return errors, summary


# ---------------------------------------------------------------------------
# Disk Unique-Key Recomputations
# ---------------------------------------------------------------------------


def _count_paper_figures(root: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    papers_dir = root / "figures" / "papers"
    manifest_path = papers_dir / "MANIFEST.json"
    if manifest_path.is_file():
        try:
            raw = _load_json(manifest_path)
        except Exception as exc:
            return [f"figures/papers/MANIFEST.json: invalid JSON ({exc})"], {
                "tier1": 0,
                "tier2": 0,
                "total": 0,
            }
        items = raw.get("figures") or raw.get("items") or (raw if isinstance(raw, list) else [])
        seen_ids: set[str] = set()
        tier1 = 0
        tier2 = 0
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or item.get("pf_id") or f"idx-{idx}").strip()
            if pid in seen_ids:
                errors.append(f"figures/papers/MANIFEST.json: duplicate figure id {pid!r}")
                continue
            seen_ids.add(pid)
            tier_val = str(item.get("tier") or "").strip().lower()
            status_val = str(item.get("status") or "active").strip().lower()
            if status_val in {"rejected", "removed", "tier3", "tier-3", "external_only"}:
                continue
            rel_file = str(item.get("file") or item.get("path") or "").strip()
            if rel_file:
                fpath = (
                    (root / rel_file)
                    if rel_file.startswith("figures/papers/")
                    else (papers_dir / rel_file)
                )
                if not fpath.is_file():
                    errors.append(f"figures/papers/MANIFEST.json[{pid}]: missing file {rel_file!r}")
            if tier_val in {"1", "tier1", "tier-1", "tier_1"}:
                tier1 += 1
            elif tier_val in {"2", "tier2", "tier-2", "tier_2"}:
                tier2 += 1
        return errors, {"tier1": tier1, "tier2": tier2, "total": tier1 + tier2}

    if papers_dir.is_dir():
        disk_imgs = sorted(
            p.name
            for p in papers_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}
        )
        return errors, {"tier1": 0, "tier2": 0, "total": len(disk_imgs)}
    return errors, {"tier1": 0, "tier2": 0, "total": 0}


def _count_bundled_audio(root: Path) -> dict[str, Any]:
    chapter_wavs = {
        p.relative_to(root).as_posix()
        for p in (root / "codes" / "chapters").glob("*/audio/*.wav")
        if p.is_file()
    }
    rv_dir = root / "assets" / "audio" / "real_voice"
    librivox_wavs = (
        {p.relative_to(root).as_posix() for p in rv_dir.glob("*.wav") if p.is_file()}
        if rv_dir.is_dir()
        else set()
    )
    dl_dir = rv_dir / "downloaded"
    downloaded_wavs = (
        {p.relative_to(root).as_posix() for p in dl_dir.glob("*.wav") if p.is_file()}
        if dl_dir.is_dir()
        else set()
    )
    v2_dir = root / "assets" / "audio" / "v2"
    v2_wavs = (
        {p.relative_to(root).as_posix() for p in v2_dir.rglob("*.wav") if p.is_file()}
        if v2_dir.is_dir()
        else set()
    )
    all_wavs = chapter_wavs | librivox_wavs | downloaded_wavs | v2_wavs

    # Bundled Opus clips (.opus or .ogg under assets/audio/ and codes/chapters/*/audio/)
    opus_paths: set[str] = set()
    assets_audio = root / "assets" / "audio"
    if assets_audio.is_dir():
        for ext in ("*.opus", "*.ogg"):
            for p in assets_audio.rglob(ext):
                if p.is_file():
                    opus_paths.add(p.relative_to(root).as_posix())
    for ext in ("*.opus", "*.ogg"):
        for p in (root / "codes" / "chapters").glob(f"*/audio/{ext}"):
            if p.is_file():
                opus_paths.add(p.relative_to(root).as_posix())

    return {
        "bundled_wav_total": len(all_wavs),
        "chapter_comparison_wavs": len(chapter_wavs),
        "librivox_real_voice_wavs": len(librivox_wavs),
        "downloaded_master_wavs": len(downloaded_wavs),
        "audio_pack_v2_wavs": len(v2_wavs),
        "bundled_opus_total": len(opus_paths),
    }


def _is_redirect_shell_html(path: Path, text: str) -> bool:
    if _META_REFRESH_RE.search(text):
        return True
    if path.stat().st_size < 10_240 and _REDIRECT_SHELL_HINT_RE.search(text) and "<canvas" not in text.lower():
        return True
    return False


def _iter_js_array_objects(text: str, start_idx: int) -> list[str]:
    """Extract top-level `{...}` object literals from a JS array starting after `[`."""
    objects: list[str] = []
    i = start_idx
    n = len(text)
    in_str: str | None = None
    escaped = False
    obj_depth = 0
    arr_depth = 1
    obj_start = -1
    while i < n and arr_depth > 0:
        ch = text[i]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "/" and i + 1 < n and text[i + 1] == "/":
                nl = text.find("\n", i)
                i = n if nl < 0 else nl
            elif ch == "[" and obj_depth == 0:
                arr_depth += 1
            elif ch == "]" and obj_depth == 0:
                arr_depth -= 1
            elif ch == "{":
                if obj_depth == 0:
                    obj_start = i
                obj_depth += 1
            elif ch == "}":
                obj_depth -= 1
                if obj_depth == 0 and obj_start >= 0:
                    objects.append(text[obj_start : i + 1])
                    obj_start = -1
        i += 1
    return objects


def _parse_export_labs_flags(root: Path) -> dict[str, dict[str, Any]]:
    export_js = root / "assets" / "readme" / "lab" / "export-labs.mjs"
    flags: dict[str, dict[str, Any]] = {}
    if not export_js.is_file():
        return flags
    txt = export_js.read_text(encoding="utf-8", errors="replace")
    for arr_m in _EXPORT_ARRAY_RE.finditer(txt):
        for body in _iter_js_array_objects(txt, arr_m.end()):
            id_m = re.search(r'\bid:\s*"([^"]+)"', body)
            file_m = re.search(r'\bfile:\s*"([^"]+)"', body)
            if not id_m or not file_m:
                continue
            fname = file_m.group(1).strip()
            flags[fname] = {
                "id": id_m.group(1).strip(),
                "has_audio": bool(re.search(r"\bhasAudio:\s*true\b", body)),
                "has_v2_audio": bool(re.search(r"\bhasV2Audio:\s*true\b", body)),
            }
    return flags


def _retired_lab_redirect_names(root: Path) -> set[str]:
    manifest_path = root / MANIFEST_REL
    if not manifest_path.is_file():
        return set()
    try:
        manifest = _load_json(manifest_path)
    except Exception:
        return set()
    v4 = manifest.get("v4_architecture")
    v3 = manifest.get("v3_architecture")
    v4_on = isinstance(v4, dict) and v4.get("active") is True
    v3_on = isinstance(v3, dict) and v3.get("active") is True
    if not (v4_on or v3_on):
        return set()
    raw = v4.get("retired_lab_redirects") if v4_on else None
    if not isinstance(raw, dict) and isinstance(v3, dict):
        raw = v3.get("retired_lab_redirects")
    if not isinstance(raw, dict):
        raw = manifest.get("retired_lab_redirects")
    if not isinstance(raw, dict):
        return set()
    return {Path(str(k)).name for k in raw.keys() if str(k).strip()}


def _count_browser_tools(root: Path) -> dict[str, Any]:
    lab_dir = root / "assets" / "readme" / "lab"
    export_flags = _parse_export_labs_flags(root)
    retired_names = _retired_lab_redirect_names(root)

    active_labs: list[str] = []
    active_sims: list[str] = []
    redirect_shells: list[str] = []
    has_v2_audio_tools: list[str] = []
    has_audio_tools: list[str] = []
    html_v2_ref_tools: list[str] = []

    if lab_dir.is_dir():
        for p in sorted(lab_dir.glob("*.html")):
            if not _LAB_HTML_RE.fullmatch(p.name):
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            if p.name in retired_names or _is_redirect_shell_html(p, text):
                redirect_shells.append(p.name)
                continue
            if p.name.lower().startswith("lab"):
                active_labs.append(p.name)
            else:
                active_sims.append(p.name)

            meta = export_flags.get(p.name)
            if meta:
                if meta.get("has_v2_audio"):
                    has_v2_audio_tools.append(p.name)
                if meta.get("has_audio"):
                    has_audio_tools.append(p.name)
            if "audio/v2/" in text:
                html_v2_ref_tools.append(p.name)

    return {
        "active_browser_tools": len(active_labs) + len(active_sims),
        "active_labs": len(active_labs),
        "active_micro_simulators": len(active_sims),
        "has_v2_audio_tools": len(has_v2_audio_tools),
        "has_audio_tools": len(has_audio_tools),
        "html_v2_audio_ref_tools": len(html_v2_ref_tools),
        "redirect_shells": len(redirect_shells),
        "total_lab_html_files": len(active_labs) + len(active_sims) + len(redirect_shells),
    }


def _count_upstream_locked_repos(root: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    lock_path = root / SOURCES_LOCK_REL
    if not lock_path.is_file():
        return [f"Missing upstream lockfile: {SOURCES_LOCK_REL.as_posix()}"], 0
    data = _load_json(lock_path)
    repos = data.get("repositories")
    if not isinstance(repos, list):
        return [f"{SOURCES_LOCK_REL.as_posix()}: 'repositories' must be a list"], 0
    seen_ids: set[str] = set()
    for idx, repo in enumerate(repos):
        if not isinstance(repo, dict):
            errors.append(f"SOURCES.lock.json.repositories[{idx}]: entry must be an object")
            continue
        rid = str(repo.get("id") or repo.get("url") or "").strip()
        if not rid:
            errors.append(f"SOURCES.lock.json.repositories[{idx}]: missing id/url")
            continue
        if rid in seen_ids:
            errors.append(f"SOURCES.lock.json: duplicate repository key {rid!r}")
            continue
        seen_ids.add(rid)
    return errors, len(seen_ids)


def _count_reports_files(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    rep_dir = root / "reports"
    if not rep_dir.is_dir():
        return ["Missing reports/ directory"], []
    files = sorted(
        p.relative_to(root).as_posix()
        for p in rep_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    )
    if len(files) != REPORTS_EXPECTED_COUNT:
        errors.append(
            f"reports/ exact file count violation: expected == {REPORTS_EXPECTED_COUNT}, "
            f"found {len(files)} ({files})"
        )
    return errors, files


def compute_counts_ssot(root: Path = ROOT) -> tuple[list[str], dict[str, Any]]:
    """Run all guards and compute the full schema/counts_ssot.json payload from disk."""
    errors: list[str] = []

    ds_errors, ds_summary = validate_datasets_benchmarks_ssot(root)
    errors.extend(ds_errors)

    ex_errors, ex_summary = validate_exercise_registry(root)
    errors.extend(ex_errors)

    pf_errors, paper_figs = _count_paper_figures(root)
    errors.extend(pf_errors)

    lock_errors, locked_repos = _count_upstream_locked_repos(root)
    errors.extend(lock_errors)

    rep_errors, rep_files = _count_reports_files(root)
    errors.extend(rep_errors)

    # Documents (unique stems/filenames; tolerates chapters_zh != chapters_en in zh_rewrite mode)
    manifest_path = root / MANIFEST_REL
    manifest_data: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = _load_json(manifest_path)
            if isinstance(loaded, dict):
                manifest_data = loaded
        except Exception:
            manifest_data = {}
    v4_on = _is_v4_active(manifest_data)
    wf_stage = str(manifest_data.get("workflow_stage") or "bilingual_release")

    chapters_zh = (
        sorted(p.name for p in (root / "chapters").glob("*.md") if p.is_file() and p.name != "README.md")
        if (root / "chapters").is_dir()
        else []
    )
    chapters_en = (
        sorted(p.name for p in (root / "chapters_en").glob("*.md") if p.is_file() and p.name != "README.md")
        if (root / "chapters_en").is_dir()
        else []
    )
    ex_books_zh = (
        sorted(p.name for p in (root / "exercises").glob("*.md") if p.is_file() and _EX_MD_RE.fullmatch(p.name))
        if (root / "exercises").is_dir()
        else []
    )
    ex_books_en = (
        sorted(p.name for p in (root / "exercises_en").glob("*.md") if p.is_file() and _EX_MD_RE.fullmatch(p.name))
        if (root / "exercises_en").is_dir()
        else []
    )
    cap_books_zh = (
        sorted(p.name for p in (root / "exercises").glob("capstones*.md") if p.is_file())
        if (root / "exercises").is_dir()
        else []
    )
    cap_books_en = (
        sorted(p.name for p in (root / "exercises_en").glob("capstones*.md") if p.is_file())
        if (root / "exercises_en").is_dir()
        else []
    )
    hb_zh_dir = root / "codes" / "chapters" / "ch00" / "research"
    hb_en_dir = root / "codes" / "chapters" / "ch00" / "research_en"
    hb_zh = sorted(p.name for p in hb_zh_dir.glob("*.md") if p.is_file()) if hb_zh_dir.is_dir() else []
    hb_en = sorted(p.name for p in hb_en_dir.glob("*.md") if p.is_file()) if hb_en_dir.is_dir() else []

    # Figures (self-drawn PNGs & bilingual SVGs)
    png_zh = sorted(p.name for p in (root / "figures").glob("*.png") if p.is_file())
    png_en = sorted(p.name for p in (root / "figures_en").glob("*.png") if p.is_file())
    svg_zh = {p.name for p in (root / "figures" / "svg").glob("*.svg") if p.is_file()}
    svg_en = {p.name for p in (root / "figures_en" / "svg").glob("*.svg") if p.is_file()}
    svg_pairs = sorted(svg_zh & svg_en)
    svg_arch_pairs = sum(1 for name in svg_pairs if name.startswith("svg_arch_"))
    svg_teaching_pairs = len(svg_pairs) - svg_arch_pairs

    arch_ssot_path = root / "schema" / "architectures_ssot.json"
    architecture_exhibits = 0
    if arch_ssot_path.is_file():
        arch_data = _load_json(arch_ssot_path)
        raw_exhibits = arch_data.get("exhibits") or arch_data.get("items") or []
        if isinstance(raw_exhibits, list):
            exhibit_ids = {
                str(item.get("id") or idx)
                for idx, item in enumerate(raw_exhibits)
                if isinstance(item, dict)
            }
            architecture_exhibits = len(exhibit_ids)

    # Audio, Browser Tools, Micro-Toys & Workshops
    audio_counts = _count_bundled_audio(root)
    tool_counts = _count_browser_tools(root)

    toys_dir = root / "codes" / "toys"
    micro_toys = (
        sorted(p.name for p in toys_dir.glob("*.py") if p.is_file() and _TOY_PY_RE.fullmatch(p.name))
        if toys_dir.is_dir()
        else []
    )
    workshops_dir = root / "workshops"
    workshops = (
        sorted(
            p.name
            for p in workshops_dir.iterdir()
            if p.is_dir() and _WORKSHOP_DIR_RE.fullmatch(p.name)
        )
        if workshops_dir.is_dir()
        else []
    )

    documents_block: dict[str, Any] = {
        "chapters_zh": len(chapters_zh),
        "chapters_en": len(chapters_en),
        "exercise_books_zh": len(ex_books_zh),
        "exercise_books_en": len(ex_books_en),
        "capstone_books_zh": len(cap_books_zh),
        "capstone_books_en": len(cap_books_en),
        "research_handbooks_zh": len(hb_zh),
        "research_handbooks_en": len(hb_en),
    }
    # Preserve exact 3.0 schema keys when disk is still on the 44-chapter baseline so existing
    # schema/counts_ssot.json remains bit-identical; emit 4.0 + pdf_volumes once v4 chapters land.
    v4_disk_active = v4_on and len(chapters_zh) >= 60
    if v4_disk_active:
        vol_cnt = _active_volume_count(manifest_data)
        documents_block["pdf_volumes"] = vol_cnt if vol_cnt > 0 else 12

    payload: dict[str, Any] = {
        "schema_version": "4.0" if v4_disk_active else "3.0",
        "cutoff_date": _load_cutoff_date(root),
        "generated_by": "scripts/sync_counts_ssot.py",
        "documents": documents_block,
        "figures": {
            "self_drawn_png_zh": len(png_zh),
            "self_drawn_png_en": len(png_en),
            "paper_figures_tier1": paper_figs["tier1"],
            "paper_figures_tier2": paper_figs["tier2"],
            "paper_figures_total": paper_figs["total"],
            "svg_zh": len(svg_zh),
            "svg_en": len(svg_en),
            "bilingual_svg_pairs": len(svg_pairs),
            "bilingual_svg_arch_pairs": svg_arch_pairs,
            "bilingual_svg_teaching_pairs": svg_teaching_pairs,
            "architecture_exhibits": architecture_exhibits,
        },
        "audio": audio_counts,
        "interactive_tools": tool_counts,
        "code_and_workshops": {
            "micro_toys": len(micro_toys),
            "workshops": len(workshops),
        },
        "upstream_and_data": {
            "upstream_locked_repos": locked_repos,
            "datasets_active": ds_summary.get("corpora_active", 0),
            "benchmarks_active": ds_summary.get("benchmarks_active", 0),
            "datasets_benchmarks_tombstones": ds_summary.get("tombstone_count", 0),
            "datasets_benchmarks_active_total": ds_summary.get("active_total", 0),
            "datasets_benchmarks_total_slots": ds_summary.get("total_slots", 0),
        },
        "exercises": {
            "registered_textbook_exercises": ex_summary.get("active_textbook_exercises", 0),
            "active_cli_specs": ex_summary.get("active_cli_specs", 0),
            "archived_cli_extensions": ex_summary.get("archived_cli_extensions", 0),
            "registered_cli_specs_total": ex_summary.get("total_registered_cli_specs", 0),
            "legacy_specs_covered": ex_summary.get("legacy_specs_covered", 0),
            "legacy_physical_packages": ex_summary.get("legacy_physical_packages", 0),
            "v3_extension_packages": ex_summary.get("v3_extension_packages", 0),
            "student_tasks_mapped": ex_summary.get("student_tasks_mapped", 0),
        },
        "reports_guard": {
            "reports_file_count": len(rep_files),
            "expected_exact_count": REPORTS_EXPECTED_COUNT,
            "files": rep_files,
        },
    }
    if v4_disk_active:
        payload["workflow_stage"] = wf_stage
    payload["counts_sha256"] = _canonical_sha256(payload)
    return errors, payload


def check_counts_ssot(root: Path = ROOT) -> tuple[list[str], dict[str, Any]]:
    """Run all guards and verify schema/counts_ssot.json matches recomputed disk state."""
    errors, computed = compute_counts_ssot(root)
    counts_path = root / COUNTS_SSOT_REL
    if not counts_path.is_file():
        errors.append(
            f"Missing {COUNTS_SSOT_REL.as_posix()}; run `scripts/sync_counts_ssot.py --write`"
        )
        return errors, computed

    try:
        existing = _load_json(counts_path)
    except Exception as exc:
        errors.append(f"{COUNTS_SSOT_REL.as_posix()}: invalid JSON ({exc})")
        return errors, computed

    if existing != computed:
        for key in sorted(set(computed.keys()) | set(existing.keys())):
            if existing.get(key) != computed.get(key):
                errors.append(
                    f"counts_ssot.json drift on key {key!r}: "
                    f"disk_ssot={existing.get(key)!r} != recomputed={computed.get(key)!r}"
                )
    return errors, computed


def _format_summary_line(payload: dict[str, Any]) -> str:
    d = payload["documents"]
    f = payload["figures"]
    a = payload["audio"]
    t = payload["interactive_tools"]
    cw = payload["code_and_workshops"]
    ud = payload["upstream_and_data"]
    ex = payload["exercises"]
    rg = payload["reports_guard"]
    vol_seg = f"vols={d['pdf_volumes']} | " if "pdf_volumes" in d else ""
    return (
        "sync_counts_ssot: PASS | "
        f"{vol_seg}"
        f"chapters={d['chapters_zh']}/{d['chapters_en']} | "
        f"ex_books={d['exercise_books_zh']}/{d['exercise_books_en']} | "
        f"handbooks={d['research_handbooks_zh']}/{d['research_handbooks_en']} | "
        f"png={f['self_drawn_png_zh']}/{f['self_drawn_png_en']} | "
        f"paper_figs={f['paper_figures_tier1']}+{f['paper_figures_tier2']} | "
        f"svg_pairs={f['bilingual_svg_pairs']} | "
        f"wav={a['bundled_wav_total']} | opus={a['bundled_opus_total']} | "
        f"tools={t['active_browser_tools']}(v2_audio={t['has_v2_audio_tools']},shells={t['redirect_shells']}) | "
        f"toys={cw['micro_toys']} | workshops={cw['workshops']} | "
        f"repos={ud['upstream_locked_repos']} | "
        f"ds_bench={ud['datasets_benchmarks_active_total']}({ud['datasets_active']}D+{ud['benchmarks_active']}B,{ud['datasets_benchmarks_tombstones']}tomb) | "
        f"exercises={ex['registered_textbook_exercises']}(cli_specs={ex['registered_cli_specs_total']}) | "
        f"reports={rg['reports_file_count']}/{rg['expected_exact_count']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Global unique-key SSOT counter & registry validator (Guard N-02)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Recompute counts from disk unique keys and write schema/counts_ssot.json.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate registries, reports/==21 guard, and schema/counts_ssot.json parity.",
    )
    parser.add_argument(
        "--bootstrap-registries",
        action="store_true",
        help="Bootstrap initial baseline schema/datasets_benchmarks_ssot.json and schema/exercise_registry_v3.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON payload on success.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if not (args.write or args.check or args.bootstrap_registries):
        args.check = True

    if args.bootstrap_registries:
        bootstrap_datasets_benchmarks_ssot(root)
        bootstrap_exercise_registry_v3(root)

    if args.write:
        errors, payload = compute_counts_ssot(root)
        if errors:
            for err in errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            return 1
        _write_json(root / COUNTS_SSOT_REL, payload)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_format_summary_line(payload))
        return 0

    if args.check:
        errors, payload = check_counts_ssot(root)
        if errors:
            for err in errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_format_summary_line(payload))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
