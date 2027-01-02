#!/usr/bin/env python3
"""Unified semantic CLI router (`omni-lab`) for the Omni LM Tutorial.

Implements Option B from the master improvement plan: keeps the physical backward-compatible
``codes/chapters/chXX`` package directories untouched while exposing a single, manifest-driven
semantic interface driven by ``scripts/book_manifest.json`` (and optional
``schema/exercise_registry_v3.json``).

Usage:
    python3 scripts/omni_lab.py list [--lang zh|en] [--json]
    python3 scripts/omni_lab.py labs [--lang zh|en] [--json]
    python3 scripts/omni_lab.py run <chXX|appendix_a|appendix_b|appendix_c|E??-??|C??> [extra_args...]
    python3 scripts/omni_lab.py audio <chXX|all> [--lang zh|en] [--list-only] [--check] [--json]
    python3 scripts/omni_lab.py doctor [--audio] [--json]
    python3 scripts/omni_lab.py toy <list|all|01..NN> [--in WAV] [--out DIR] [--student] [--break [MODE]] [--verify] [--lang zh|en] [--json]
    python3 scripts/omni_lab.py check [<E??-??|chXX|all>] [--progress] [--lang zh|en] [--json]
    python3 scripts/omni_lab.py workshop [list|smoke|run <name>|journey [--run] [--station S01..S06] [--out DIR]] [--json]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import importlib.util
import json
from pathlib import Path
import platform
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import unicodedata
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.manifest_utils import (
    authored_exercise_docs,
    effective_quality_floors,
    is_v3_active,
    is_v3_or_v4_active,
    is_v4_active,
    retired_lab_redirects,
)


def _uses_v3_registry(manifest: dict[str, Any] | None = None) -> bool:
    """Return True when the v3+ dual-namespace exercise registry (v3 or v4) is active."""
    return is_v3_or_v4_active(manifest)

MANIFEST_PATH = REPO_ROOT / "scripts" / "book_manifest.json"
EXERCISE_REGISTRY_V3_PATH = REPO_ROOT / "schema" / "exercise_registry_v3.json"
REAL_BENCH_MANIFEST_PATH = REPO_ROOT / "assets" / "audio" / "real_bench" / "MANIFEST_REAL.json"

_EXERCISE_TOKEN_RE = re.compile(r"^E(\d{2}[a-z]?)-\d{2}$", re.IGNORECASE)
_TRIAGE_CARD_RE = re.compile(r"^C(\d{2})$", re.IGNORECASE)
_CHAPTER_FILE_PREFIX_RE = re.compile(r"^(\d{2}[a-z]?)_")
_GATE3_SEC_RE = re.compile(r"^(\d{2})\.([1-6])$")
_TOY_FILE_RE = re.compile(r"^toy(\d{2})_([a-z0-9_]+)\.py$", re.IGNORECASE)

_BROWSER_LAB_CHAPTERS: dict[str, str] = {
    "lab01": "Ch 00a / Ch 17",
    "lab02": "Ch 12",
    "lab03": "Ch 17 / Ch 35",
    "lab04": "Ch 00a / Ch 18 / Ch 19",
    "lab05": "Ch 25 / Ch 26",
    "lab06": "Ch 22 / Ch 37",
}

_BROWSER_LAB_CHAPTERS_V2: dict[str, str] = {
    "lab01": "Ch 00a / Ch 03",
    "lab02": "Ch 06",
    "lab03": "Ch 05",
    "lab04": "Ch 00a / Ch 09",
    "lab05": "Ch 13",
    "lab06": "Ch 14 / Ch 18",
}

_EXERCISE_REGISTRY_CACHE: dict[str, Any] | None = None
_EXERCISE_REGISTRY_LOADED = False


def _load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _load_exercise_registry() -> dict[str, Any] | None:
    """Optionally load schema/exercise_registry_v3.json when present."""
    global _EXERCISE_REGISTRY_CACHE, _EXERCISE_REGISTRY_LOADED
    if _EXERCISE_REGISTRY_LOADED:
        return _EXERCISE_REGISTRY_CACHE
    _EXERCISE_REGISTRY_LOADED = True
    if EXERCISE_REGISTRY_V3_PATH.is_file():
        try:
            data = json.loads(EXERCISE_REGISTRY_V3_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _EXERCISE_REGISTRY_CACHE = data
        except Exception:
            _EXERCISE_REGISTRY_CACHE = None
    return _EXERCISE_REGISTRY_CACHE


def _registry_pkg_runners(registry: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(registry, dict):
        return {}
    out: dict[str, str] = {}
    for item in registry.get("physical_packages", []):
        if isinstance(item, dict) and item.get("physical_pkg") and item.get("runner_module"):
            out[str(item["physical_pkg"])] = str(item["runner_module"])
    return out


def _chapter_file_num_prefix(entry: dict[str, Any]) -> str | None:
    fname = str(entry.get("file") or "")
    m = _CHAPTER_FILE_PREFIX_RE.match(fname)
    if m:
        return m.group(1).lower()
    topic_no = entry.get("topic_no")
    if isinstance(topic_no, int) and not isinstance(topic_no, bool) and topic_no >= 0:
        return f"{topic_no:02d}"
    return None


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _runner_module_for_chapter(
    entry: dict[str, Any],
    *,
    pkg_runners: dict[str, str] | None = None,
) -> str | None:
    cid = str(entry["id"])
    pkg = entry.get("code_pkg")
    if cid == "quickstart":
        return "codes.chapters.ch00.quickstart_demo"
    if not pkg:
        return None
    pkg_str = str(pkg)
    if pkg_runners and pkg_str in pkg_runners:
        return pkg_runners[pkg_str]
    if pkg_str == "ch00":
        return "codes.chapters.ch00.chapter00_exercises"
    if pkg_str == "appendix_a":
        return "codes.chapters.appendix_a.verify_appendix_a"
    if pkg_str == "appendix_b":
        return "codes.chapters.appendix_b.verify_appendix_b"
    if pkg_str == "appendix_c":
        return "codes.chapters.appendix_c.verify_gate3"
    if re.fullmatch(r"ch\d{2}", pkg_str):
        return f"codes.chapters.{pkg_str}.chapter{pkg_str[2:]}_experiments"
    return None


def _exercise_prefix_for_chapter(
    entry: dict[str, Any],
    *,
    ex_books_by_ch: dict[str, dict[str, Any]] | None = None,
) -> str:
    cid = str(entry["id"])
    if cid == "overview":
        return "-"
    if cid == "quickstart":
        return "Quickstart"

    num_prefix = _chapter_file_num_prefix(entry)
    ex_book = (ex_books_by_ch or {}).get(cid)
    ex_range = ex_book.get("exercise_range") if isinstance(ex_book, dict) else None
    range_txt = ""
    if isinstance(ex_range, list) and len(ex_range) == 2:
        lo, hi = str(ex_range[0]), str(ex_range[1])
        hi_tail = hi.split("-", 1)[1] if "-" in hi else hi
        range_txt = f"{lo}..{hi_tail}"

    if cid == "appendix_a":
        return range_txt or (f"E{num_prefix}-*" if num_prefix else "-")
    if cid == "appendix_b":
        base = range_txt or (f"E{num_prefix}-*" if num_prefix else "E22-*")
        return f"{base} / C01..C08"
    if cid == "appendix_c":
        sec = num_prefix or "23"
        base = range_txt or f"E{sec}-01..06"
        return f"{base} ({sec}.1..{sec}.6)"
    if num_prefix and (entry.get("code_pkg") or ex_book is not None):
        return f"E{num_prefix}-*"
    return "-"


def _audio_dir_for_pkg(code_pkg: str | None) -> Path | None:
    if not code_pkg:
        return None
    audio_dir = REPO_ROOT / "codes" / "chapters" / str(code_pkg) / "audio"
    manifest_file = audio_dir / "MANIFEST.json"
    return audio_dir if manifest_file.is_file() else None


def _audio_script_module_for_pkg(code_pkg: str | None) -> str | None:
    if not code_pkg or not re.fullmatch(r"ch\d{2}", str(code_pkg)):
        return None
    script_path = REPO_ROOT / "codes" / "chapters" / str(code_pkg) / "examples" / f"generate_{code_pkg}_audio.py"
    if script_path.is_file():
        return f"codes.chapters.{code_pkg}.examples.generate_{code_pkg}_audio"
    return None


def _load_audio_manifest_files(audio_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads((audio_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    raw_files = data.get("files") or data.get("clips") or data.get("assets") or []
    entries: list[dict[str, Any]] = []
    if isinstance(raw_files, dict):
        for name, meta in raw_files.items():
            item = dict(meta) if isinstance(meta, dict) else {"description": str(meta)}
            item.setdefault("filename", name)
            entries.append(item)
    elif isinstance(raw_files, list):
        for item in raw_files:
            if isinstance(item, dict):
                normalized = dict(item)
                normalized.setdefault(
                    "filename",
                    normalized.get("name") or normalized.get("file") or "",
                )
                entries.append(normalized)
    return data, entries


def build_chapter_catalog(
    manifest: dict[str, Any] | None = None,
    *,
    registry: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build normalized chapter catalog joining manifest rows, runners, prefixes, and audio bundles."""
    data = manifest if manifest is not None else _load_manifest()
    reg = registry if registry is not None else _load_exercise_registry()
    pkg_runners = _registry_pkg_runners(reg)
    ex_books_by_ch = {
        str(b["chapter_id"]): b
        for b in authored_exercise_docs(data)
        if isinstance(b, dict) and b.get("chapter_id")
    }
    rows: list[dict[str, Any]] = []
    for ch in data.get("chapters", []):
        pkg = ch.get("code_pkg")
        audio_dir = _audio_dir_for_pkg(pkg) if ch["id"] != "quickstart" else None
        audio_count = 0
        if audio_dir is not None:
            _, files = _load_audio_manifest_files(audio_dir)
            audio_count = len(files)
        rows.append(
            {
                "id": ch["id"],
                "topic_no": ch["topic_no"],
                "file": ch["file"],
                "file_prefix": _chapter_file_num_prefix(ch),
                "title_zh": ch["title_zh"],
                "title_en": ch["title_en"],
                "code_pkg": pkg,
                "exercise_prefix": _exercise_prefix_for_chapter(ch, ex_books_by_ch=ex_books_by_ch),
                "runner_module": _runner_module_for_chapter(ch, pkg_runners=pkg_runners),
                "audio_pkg": pkg if audio_dir is not None else None,
                "audio_wav_count": audio_count,
                "audio_guide_module": _audio_script_module_for_pkg(pkg) if audio_dir is not None else None,
            }
        )
    return rows


def build_labs_catalog(
    manifest: dict[str, Any] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8877,
) -> dict[str, Any]:
    """Build normalized catalog of active browser interactive tools plus retired_lab_redirects."""
    data = manifest if manifest is not None else _load_manifest()
    v3_on = _uses_v3_registry(data)
    fallback_lab_chapters = _BROWSER_LAB_CHAPTERS if v3_on else _BROWSER_LAB_CHAPTERS_V2
    base = f"http://{host}:{port}"
    tools: list[dict[str, Any]] = []

    for idx, lab in enumerate(data.get("browser_labs", []), start=1):
        if not lab.get("authored", True):
            continue
        lid = str(lab["id"])
        rel_file = str(lab["file"])
        tools.append(
            {
                "id": lid,
                "kind": "lab",
                "badge": f"Lab {idx}",
                "chapters": str(lab.get("chapters") or fallback_lab_chapters.get(lid, "-")),
                "file": rel_file,
                "title_zh": str(lab["title_zh"]),
                "title_en": str(lab["title_en"]),
                "url_zh": f"{base}/{rel_file}",
                "url_en": f"{base}/{rel_file}?lang=en",
            }
        )

    for sim in data.get("micro_simulators", []):
        if not sim.get("authored", True):
            continue
        sid = str(sim["id"])
        rel_file = str(sim["file"])
        tools.append(
            {
                "id": sid,
                "kind": "sim",
                "badge": str(sim.get("badge") or sid),
                "chapters": str(sim.get("chapters") or "-"),
                "file": rel_file,
                "title_zh": str(sim["title_zh"]),
                "title_en": str(sim["title_en"]),
                "url_zh": f"{base}/{rel_file}",
                "url_en": f"{base}/{rel_file}?lang=en",
            }
        )

    redirects_raw = retired_lab_redirects(data)
    retired_rows: list[dict[str, Any]] = []
    for filename, spec in sorted(redirects_raw.items()):
        if not isinstance(spec, dict):
            continue
        source = str(spec.get("source") or f"assets/readme/lab/{filename}")
        default_target = str(spec.get("default_target") or "")
        default_target_path = str(spec.get("default_target_path") or "")
        default_tab = str(spec.get("default_tab") or "")
        target_url_zh = f"{base}/assets/readme/lab/{default_target}" if default_target else ""
        if target_url_zh:
            sep = "&" if "?" in target_url_zh else "?"
            target_url_en = f"{target_url_zh}{sep}lang=en"
        else:
            target_url_en = ""
        retired_rows.append(
            {
                "id": str(spec.get("id") or Path(filename).stem),
                "file": filename,
                "source": source,
                "default_target": default_target,
                "default_target_path": default_target_path,
                "default_tab": default_tab,
                "tab_routes": dict(spec.get("tab_routes") or {}),
                "preserve_params": list(spec.get("preserve_params") or []),
                "url_zh": target_url_zh,
                "url_en": target_url_en,
                "note": str(spec.get("note") or ""),
            }
        )

    lab_count = sum(1 for t in tools if t["kind"] == "lab")
    sim_count = sum(1 for t in tools if t["kind"] == "sim")
    return {
        "count": len(tools),
        "lab_count": lab_count,
        "sim_count": sim_count,
        "retired_count": len(retired_rows),
        "retired_redirects": retired_rows,
        "v3_active": is_v3_active(data),
        "v4_active": is_v4_active(data),
        "serve_base_url": base,
        "overview_url_zh": f"{base}/site/index.html#course-labs",
        "overview_url_en": f"{base}/site_en/index.html#course-labs",
        "tools": tools,
    }


def _count_bundled_real_audio() -> tuple[int, int, int]:
    """Count LibriVox clips, downloaded real source WAVs, and Audio Pack v2 WAVs."""
    real_dir = REPO_ROOT / "assets" / "audio" / "real_voice"
    librivox_count = len(list(real_dir.glob("*.wav"))) if real_dir.is_dir() else 0
    downloaded_dir = real_dir / "downloaded"
    real_source_count = len(list(downloaded_dir.glob("*.wav"))) if downloaded_dir.is_dir() else 0
    v2_dir = REPO_ROOT / "assets" / "audio" / "v2"
    audio_pack_v2_count = 0
    if v2_dir.is_dir():
        for sub in ("hero", "scenes"):
            sub_dir = v2_dir / sub
            if sub_dir.is_dir():
                audio_pack_v2_count += len(list(sub_dir.glob("*.wav")))
    return librivox_count, real_source_count, audio_pack_v2_count


def _resolve_chapter_entry(target: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Resolve chapter/appendix targets dynamically from the manifest-derived catalog."""
    raw = target.strip().lower()
    if not raw:
        return None

    # 1. Exact chapter ID match (highest priority: e.g. ch00, ch00b, ch21, ch38, appendix_a, quickstart)
    by_id: dict[str, dict[str, Any]] = {str(row["id"]).lower(): row for row in catalog}
    if raw in by_id:
        return by_id[raw]

    # 2. Non-numeric semantic aliases (independent of edition chapter numbers)
    semantic_aliases = {
        "app_a": "appendix_a",
        "appa": "appendix_a",
        "a": "appendix_a",
        "app_b": "appendix_b",
        "appb": "appendix_b",
        "b": "appendix_b",
        "app_c": "appendix_c",
        "appc": "appendix_c",
        "c": "appendix_c",
        "qs": "quickstart",
    }
    if raw in semantic_aliases and semantic_aliases[raw] in by_id:
        return by_id[semantic_aliases[raw]]

    # 3. Dynamic file-prefix & topic_no lookup derived purely from manifest entries
    alias_map: dict[str, dict[str, Any]] = {}
    for row in catalog:
        cid = str(row["id"]).lower()
        if cid == "overview":
            continue
        prefix = str(row.get("file_prefix") or _chapter_file_num_prefix(row) or "").lower()
        if prefix:
            alias_map.setdefault(prefix, row)
            alias_map.setdefault(f"ch{prefix}", row)
            if prefix.isdigit():
                unpadded = str(int(prefix))
                alias_map.setdefault(unpadded, row)
                alias_map.setdefault(f"ch{unpadded}", row)
            else:
                # e.g. 00a -> 0a, 00b -> 0b, ch0b
                m_alpha = re.fullmatch(r"0*(\d+[a-z])", prefix)
                if m_alpha:
                    short_pref = m_alpha.group(1)
                    alias_map.setdefault(short_pref, row)
                    alias_map.setdefault(f"ch{short_pref}", row)
        topic_no = row.get("topic_no")
        if isinstance(topic_no, int) and not isinstance(topic_no, bool) and topic_no >= 0:
            t_pad = f"{topic_no:02d}"
            t_raw = str(topic_no)
            alias_map.setdefault(t_pad, row)
            alias_map.setdefault(t_raw, row)
            alias_map.setdefault(f"ch{t_pad}", row)
            alias_map.setdefault(f"ch{t_raw}", row)

    if raw in alias_map:
        return alias_map[raw]

    # Normalize single-digit `ch4` -> `ch04` or numeric `4` -> `04`
    if raw.isdigit():
        return alias_map.get(f"{int(raw):02d}")
    m_ch_short = re.fullmatch(r"ch(\d)([a-z]?)", raw)
    if m_ch_short:
        return alias_map.get(f"ch0{m_ch_short.group(1)}{m_ch_short.group(2)}")
    return None


def _lookup_registry_exercise(
    token: str,
    registry: dict[str, Any] | None,
    *,
    v3_active: bool = False,
) -> dict[str, Any] | None:
    """Look up an exercise token against schema/exercise_registry_v3.json if available.

    When ``v3_active`` is False (legacy v2.x routing mode), prefer exact ``cli_spec_id`` /
    ``legacy_cli_spec_id`` matches so legacy IDs like ``E00-01`` or ``E06-01`` never collide
    with renumbered v3 ``book_id`` entries, while still allowing direct ``V3-*`` invocations.
    When ``v3_active`` is True, prefer canonical v3 ``book_id`` matches first.
    """
    if not isinstance(registry, dict):
        return None
    upper = token.strip().upper()
    if not upper:
        return None
    collections = (
        registry.get("active_exercises", []),
        registry.get("archived_cli_extensions", []),
    )

    def _search(fields: tuple[str, ...]) -> dict[str, Any] | None:
        for items in collections:
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                for fld in fields:
                    val = rec.get(fld)
                    if isinstance(val, str) and val.upper() == upper:
                        return rec
                    if isinstance(val, list) and any(isinstance(c, str) and c.upper() == upper for c in val):
                        return rec
        return None

    if v3_active:
        return _search(("book_id",)) or _search(("cli_spec_id", "legacy_cli_spec_id", "textbook_ids"))
    return _search(("cli_spec_id", "legacy_cli_spec_id", "textbook_ids")) or _search(("book_id",))


def resolve_run_target(
    target: str,
    extra_args: list[str],
    catalog: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, list[str]]:
    """Resolve a chapter ID, exercise ID (`E??-??`), or triage card (`C01..C08`) to `(entry, module, args)`."""
    rows = catalog if catalog is not None else build_chapter_catalog()
    registry = _load_exercise_registry()
    v3_on = _uses_v3_registry(_load_manifest())
    token = target.strip()
    forwarded = list(extra_args)

    # 1. Direct chapter / appendix / quickstart lookup
    entry = _resolve_chapter_entry(token, rows)
    if entry is not None:
        mod = entry.get("runner_module")
        if not mod:
            raise ValueError(f"Chapter {entry['id']!r} has no executable zero-GPU runner (overview/navigation page).")
        return entry, mod, forwarded

    # 2. Comma-separated or single exercise / triage-card token(s)
    parts = [p.strip() for p in token.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty run target.")
    first = parts[0]

    # Triage cards C01..C08 -> appendix_b --triage-card
    if all(_TRIAGE_CARD_RE.fullmatch(p) for p in parts):
        app_b = next(r for r in rows if r["id"] == "appendix_b")
        if not any(a == "--triage-card" or a.startswith("--triage-card=") for a in forwarded):
            forwarded = ["--triage-card", ",".join(p.upper() for p in parts), *forwarded]
        return app_b, app_b["runner_module"], forwarded

    # Appendix C Gate 3 theorem keys: <appendix_c_prefix>.1..6 (plus legacy 21.1..6 / 23.1..6)
    m_gate3 = _GATE3_SEC_RE.fullmatch(first)
    if m_gate3:
        app_c = next((r for r in rows if r["id"] == "appendix_c"), None)
        if app_c is not None and app_c.get("runner_module"):
            app_c_prefix = str(app_c.get("file_prefix") or _chapter_file_num_prefix(app_c) or "23")
            valid_gate3_prefixes = {app_c_prefix, "23", "21"}
            if m_gate3.group(1) in valid_gate3_prefixes:
                if not any(a in ("--exercise", "-e") or a.startswith("--exercise=") for a in forwarded):
                    forwarded = ["--exercise", token, *forwarded]
                return app_c, app_c["runner_module"], forwarded

    # 3. Registry-assisted resolution (active when v3_architecture.active=True or explicit V3-* token)
    reg_hit = (
        _lookup_registry_exercise(first, registry, v3_active=v3_on)
        if (v3_on or first.upper().startswith("V3-"))
        else None
    )
    if reg_hit is not None:
        ch_id = str(reg_hit.get("chapter_id") or "")
        ch_entry = _resolve_chapter_entry(ch_id, rows) if ch_id else None
        mod = reg_hit.get("runner_module") or (ch_entry.get("runner_module") if ch_entry else None)
        if mod:
            mod_str = str(mod)
            mod_pkg = None
            if mod_str.startswith("codes.chapters."):
                mod_parts = mod_str.split(".")
                if len(mod_parts) >= 3:
                    mod_pkg = mod_parts[2]
            resolved_entry = {
                "id": ch_id or str(reg_hit.get("physical_pkg") or mod_pkg or "registry"),
                "code_pkg": reg_hit.get("physical_pkg") or mod_pkg or (ch_entry.get("code_pkg") if ch_entry else None),
                "runner_module": mod_str,
            }
            if not any(a in ("--exercise", "-e") or a.startswith("--exercise=") for a in forwarded):
                mapped_ids: list[str] = []
                for p in parts:
                    hit = _lookup_registry_exercise(p, registry, v3_active=v3_on)
                    if hit is not None and v3_on and hit.get("cli_spec_id"):
                        mapped_ids.append(str(hit["cli_spec_id"]))
                    else:
                        mapped_ids.append(p.upper())
                forwarded = ["--exercise", ",".join(mapped_ids), *forwarded]
            return resolved_entry, str(mod), forwarded

    # 4. Standard exercise ID E??-?? (including E00b-01, E21-*, E38-*, E39..41-*)
    m = _EXERCISE_TOKEN_RE.fullmatch(first)
    if m:
        chap_prefix = m.group(1)
        ch_entry = _resolve_chapter_entry(chap_prefix, rows)
        if ch_entry is None or not ch_entry.get("runner_module"):
            raise ValueError(f"No chapter runner mapped for exercise prefix E{chap_prefix}-*.")
        if not any(a in ("--exercise", "-e") or a.startswith("--exercise=") for a in forwarded):
            forwarded = ["--exercise", ",".join(p.upper() for p in parts), *forwarded]
        return ch_entry, ch_entry["runner_module"], forwarded

    raise ValueError(
        f"Unrecognized target {target!r}. Use a manifest chapter ID (e.g. ch00, ch04, appendix_a..c), "
        "an exercise ID (e.g. E04-01, E22-09), or an Appendix B triage card (C01..C08)."
    )


def _cmd_list(args: argparse.Namespace) -> int:
    catalog = build_chapter_catalog()
    if args.json:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0

    lang = args.lang
    if lang == "en":
        headers = ("Chapter", "Code Pkg", "Exercises", "Audio", "Title")
    else:
        headers = ("现行章节", "代码包", "练习前缀", "音频", "章节标题")

    table_rows: list[tuple[str, str, str, str, str]] = []
    for r in catalog:
        pkg = r["code_pkg"] or "-"
        audio_label = f"{r['audio_wav_count']} WAV" if r["audio_wav_count"] > 0 else "-"
        title = r["title_en"] if lang == "en" else r["title_zh"]
        table_rows.append((r["id"], pkg, r["exercise_prefix"], audio_label, title))

    widths = [
        max(_display_width(headers[i]), *( _display_width(row[i]) for row in table_rows ))
        for i in range(4)
    ]

    banner = (
        f"Omni LM Tutorial — Semantic Chapter <-> Code Package <-> Exercise Map ({len(catalog)} chapters)"
        if lang == "en"
        else f"全模态与语音语言模型教程 · 现行章节 ↔ 底层代码包 ↔ 练习前缀对照表（共 {len(catalog)} 篇）"
    )
    sep = "=" * max(88, _display_width(banner))
    print(sep)
    print(banner)
    print(sep)
    head_line = "  ".join(
        [_pad(headers[i], widths[i]) for i in range(4)] + [headers[4]]
    )
    print(head_line)
    print("-" * max(88, _display_width(head_line)))
    for row in table_rows:
        print("  ".join([_pad(row[i], widths[i]) for i in range(4)] + [row[4]]))
    print(sep)
    if lang == "en":
        print("Examples: python3 scripts/omni_lab.py run ch04 --list | labs --lang en | run E22-09 --trace | audio ch14")
    else:
        print("示例：python3 scripts/omni_lab.py run ch04 --list ｜ labs ｜ run E22-09 --trace ｜ audio ch14")
    return 0


def _cmd_labs(args: argparse.Namespace) -> int:
    payload = build_labs_catalog(host=args.host, port=args.port)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    lang = args.lang
    tools = payload["tools"]
    if lang == "en":
        headers = ("ID", "Chapters", "Title", "Local Preview URL (serve_site.py)")
        banner = (
            f"Omni LM Tutorial — Interactive Browser Labs & Micro-Simulators "
            f"({payload['count']} total: {payload['lab_count']} Labs + {payload['sim_count']} Micro-Simulators)"
        )
        overview_line = f"Labs Overview: {payload['overview_url_en']}"
        hint_line = f"Start server: python3 scripts/serve_site.py --host {args.host} --port {args.port}"
    else:
        headers = ("编号", "对应章节", "交互工具名称", "本地预览地址（serve_site.py）")
        banner = (
            f"全模态与语音语言模型教程 · 浏览器交互实验室与微模拟器清单"
            f"（共 {payload['count']} 套：{payload['lab_count']} 个核心实验室 + {payload['sim_count']} 个专题微模拟器）"
        )
        overview_line = f"实验室总览入口：{payload['overview_url_zh']}"
        hint_line = f"启动预览服务：python3 scripts/serve_site.py --host {args.host} --port {args.port}"

    table_rows = [
        (
            t["id"],
            t["chapters"],
            t["title_en"] if lang == "en" else t["title_zh"],
            t["url_en"] if lang == "en" else t["url_zh"],
        )
        for t in tools
    ]
    widths = [
        max(_display_width(headers[i]), *(_display_width(row[i]) for row in table_rows))
        for i in range(3)
    ]
    sep = "=" * max(96, _display_width(banner))
    print(sep)
    print(banner)
    print(overview_line)
    print(sep)
    head_line = "  ".join([_pad(headers[i], widths[i]) for i in range(3)] + [headers[3]])
    print(head_line)
    print("-" * max(96, _display_width(head_line)))
    for row in table_rows:
        print("  ".join([_pad(row[i], widths[i]) for i in range(3)] + [row[3]]))
    print(sep)
    retired = payload.get("retired_redirects") or []
    if retired:
        if lang == "en":
            print(f"Retired / Redirected Simulators ({len(retired)} entries in retired_lab_redirects):")
        else:
            print(f"已登记重定向微模拟器映射（retired_lab_redirects，共 {len(retired)} 项）：")
        for r in retired:
            target_url = r["url_en"] if lang == "en" else r["url_zh"]
            print(f"  {r['id']:<8} {r['file']:<38} -> {target_url}")
        print(sep)
    print(hint_line)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        entry, module, forwarded = resolve_run_target(args.target, args.extra_args)
    except ValueError as exc:
        print(f"[omni-lab] Error: {exc}", file=sys.stderr)
        return 2

    if not args.quiet_route and "--json" not in forwarded and "--quiet" not in forwarded:
        print(
            f"[omni-lab] {entry['id']} (code_pkg={entry['code_pkg']}) -> python -m {module} "
            + " ".join(forwarded),
            file=sys.stderr,
        )
    proc = subprocess.run(
        [sys.executable, "-m", module, *forwarded],
        cwd=REPO_ROOT,
        check=False,
    )
    return int(proc.returncode)


def _cmd_audio(args: argparse.Namespace) -> int:
    catalog = build_chapter_catalog()
    target = args.target.strip().lower()

    if target == "all":
        audio_rows = [r for r in catalog if r["audio_wav_count"] > 0]
        pkg_to_chapters: dict[str, list[str]] = {}
        for r in audio_rows:
            pkg_to_chapters.setdefault(str(r["code_pkg"]), []).append(str(r["id"]))
        shared_packages = {pkg: cids for pkg, cids in pkg_to_chapters.items() if len(cids) > 1}

        seen_pkgs: set[str] = set()
        dedup_contrast_wavs = 0
        enriched_rows: list[dict[str, Any]] = []
        for r in audio_rows:
            pkg = str(r["code_pkg"])
            peers = [c for c in pkg_to_chapters[pkg] if c != r["id"]]
            is_duplicate_pkg = pkg in seen_pkgs
            if not is_duplicate_pkg:
                seen_pkgs.add(pkg)
                dedup_contrast_wavs += int(r["audio_wav_count"])
            item = dict(r)
            item["shared_with"] = peers
            item["counts_toward_dedup_total"] = not is_duplicate_pkg
            enriched_rows.append(item)

        librivox_wavs, real_source_wavs, audio_pack_v2_wavs = _count_bundled_real_audio()
        total_bundled_wavs = (
            dedup_contrast_wavs + librivox_wavs + real_source_wavs + audio_pack_v2_wavs
        )
        summary = {
            "chapter_entries": len(enriched_rows),
            "dedup_contrast_suites": len(seen_pkgs),
            "dedup_contrast_wavs": dedup_contrast_wavs,
            "shared_packages": shared_packages,
            "librivox_real_voice_wavs": librivox_wavs,
            "real_source_wavs": real_source_wavs,
            "audio_pack_v2_wavs": audio_pack_v2_wavs,
            "total_bundled_wavs": total_bundled_wavs,
        }

        if args.json:
            print(
                json.dumps(
                    {"chapters": enriched_rows, "summary": summary},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.lang == "en":
            print("=== Omni LM Tutorial Audio Suites (by Current Chapter) ===")
        else:
            print("=== 全模态与语音语言模型教程 · 章节对照音频套件（按现行章节索引） ===")
        for r in enriched_rows:
            title = r["title_en"] if args.lang == "en" else r["title_zh"]
            shared_tag = ""
            if r["shared_with"]:
                peers_txt = ",".join(r["shared_with"])
                shared_tag = (
                    f" [shared with {peers_txt}, pkg={r['code_pkg']}]"
                    if args.lang == "en"
                    else f" [与 {peers_txt} 共享 {r['code_pkg']}]"
                )
            print(
                f"  {r['id']:<10} pkg={r['code_pkg']:<5} {r['audio_wav_count']:>2} WAV  {title}{shared_tag}"
            )
        print("-" * 88)
        if args.lang == "en":
            shared_desc = ", ".join(
                f"{'/'.join(cids)} share {pkg}" for pkg, cids in shared_packages.items()
            )
            print(
                f"Deduplicated total: {len(seen_pkgs)} contrast suites ({dedup_contrast_wavs} WAVs"
                + (f"; {shared_desc}" if shared_desc else "")
                + f") + {librivox_wavs} LibriVox real-voice WAVs + {real_source_wavs} real source WAVs"
                + f" + {audio_pack_v2_wavs} Audio Pack v2 WAVs = {total_bundled_wavs} bundled WAVs"
            )
        else:
            shared_desc = "、".join(
                f"{'/'.join(cids)} 共享 {pkg}" for pkg, cids in shared_packages.items()
            )
            print(
                f"去重总计：{len(seen_pkgs)} 套 {dedup_contrast_wavs} 段对照 WAV"
                + (f"（{shared_desc}，不重复计次）" if shared_desc else "")
                + f" + {librivox_wavs} 段 LibriVox 真实人声 + {real_source_wavs} 段真实母源"
                + f" + {audio_pack_v2_wavs} 段 Audio Pack v2 = {total_bundled_wavs} 段随仓 WAV"
            )
        return 0

    entry = _resolve_chapter_entry(target, catalog)
    if entry is None:
        print(
            f"[omni-lab] Unknown chapter {args.target!r}. Run `python3 scripts/omni_lab.py audio all` to list suites.",
            file=sys.stderr,
        )
        return 2

    audio_dir = _audio_dir_for_pkg(entry.get("code_pkg"))
    if audio_dir is None:
        msg = (
            f"[omni-lab] Chapter {entry['id']} (code_pkg={entry['code_pkg']}) has no deterministic contrast WAV suite."
            if args.lang == "en"
            else f"[omni-lab] {entry['id']}（底层包 {entry['code_pkg']}）暂无独立对照 WAV 音频套件；运行 `audio all` 查看全部音频章节。"
        )
        print(msg)
        return 0

    manifest_data, files = _load_audio_manifest_files(audio_dir)
    guide_mod = _audio_script_module_for_pkg(entry.get("code_pkg"))

    if args.check:
        if not guide_mod:
            print(f"[omni-lab] No generator module found for {entry['code_pkg']}.", file=sys.stderr)
            return 2
        proc = subprocess.run(
            [sys.executable, "-m", guide_mod, "--check"],
            cwd=REPO_ROOT,
            check=False,
        )
        return int(proc.returncode)

    if args.json:
        payload = {
            "chapter_id": entry["id"],
            "title_zh": entry["title_zh"],
            "title_en": entry["title_en"],
            "code_pkg": entry["code_pkg"],
            "audio_dir": str(audio_dir.relative_to(REPO_ROOT)),
            "guide_module": guide_mod,
            "wav_count": len(files),
            "files": files,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    title = entry["title_en"] if args.lang == "en" else entry["title_zh"]
    rel_dir = audio_dir.relative_to(REPO_ROOT)
    print(f"=== {title} ({entry['id']} -> {rel_dir}, {len(files)} WAVs) ===")
    for idx, item in enumerate(files, start=1):
        fname = item.get("filename", "")
        gain = item.get("export_gain", manifest_data.get("export_gain", ""))
        gain_txt = f" gain={gain}" if gain != "" else ""
        desc = item.get("description") or item.get("label") or item.get("role") or ""
        desc_txt = f" — {desc}" if desc else ""
        print(f"  {idx:>2}. {rel_dir / fname}{gain_txt}{desc_txt}")

    if not args.list_only and guide_mod:
        print("")
        proc = subprocess.run(
            [sys.executable, "-m", guide_mod, "--guide", "--lang", args.lang],
            cwd=REPO_ROOT,
            check=False,
        )
        return int(proc.returncode)
    return 0


def _detect_audio_player() -> dict[str, Any]:
    """Detect an available local command-line audio player across macOS/Linux/Windows."""
    system = platform.system().lower()
    candidates = (
        ("afplay", "ffplay", "play")
        if system == "darwin"
        else ("aplay", "paplay", "ffplay", "play")
        if system == "linux"
        else ("ffplay", "powershell")
    )
    for exe in candidates:
        found = shutil.which(exe)
        if found:
            return {"available": True, "command": exe, "path": found}
    if system == "windows" and importlib.util.find_spec("winsound") is not None:
        return {"available": True, "command": "winsound", "path": "stdlib:winsound"}
    return {"available": False, "command": None, "path": None}


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", ver_str)]
    return tuple(nums[:3]) if nums else (0,)


def _discover_toys() -> list[dict[str, Any]]:
    """Dynamically discover micro-toys from codes/toys/toy*.py merged with TOY_REGISTRY."""
    toys_dir = REPO_ROOT / "codes" / "toys"
    by_filename: dict[str, dict[str, Any]] = {}
    registry_order: list[str] = []

    try:
        from codes.toys import TOY_REGISTRY

        for spec in TOY_REGISTRY:
            rec = spec.to_dict()
            rec["registered"] = True
            by_filename[spec.filename] = rec
            registry_order.append(spec.filename)
    except Exception:
        pass

    disk_files = sorted(toys_dir.glob("toy*.py")) if toys_dir.is_dir() else []
    discovered: list[dict[str, Any]] = []
    seen: set[str] = set()

    for fname in registry_order:
        rec = dict(by_filename[fname])
        rec["exists"] = (toys_dir / fname).is_file()
        discovered.append(rec)
        seen.add(fname)

    for path in disk_files:
        if path.name in seen:
            continue
        m = _TOY_FILE_RE.match(path.name)
        tid = m.group(1) if m else path.stem
        slug = f"toy{tid}" if m else path.stem
        discovered.append(
            {
                "id": tid,
                "slug": slug,
                "filename": path.name,
                "module": f"codes.toys.{path.stem}",
                "chapter": "-",
                "exercise_id": "-",
                "stub_file": "",
                "todo_fn": "",
                "title_zh": path.stem,
                "title_en": path.stem,
                "collapse_zh": "",
                "collapse_en": "",
                "registered": False,
                "exists": True,
            }
        )
        seen.add(path.name)

    discovered.sort(key=lambda r: (0, int(r["id"])) if str(r["id"]).isdigit() else (1, str(r["id"])))
    return discovered


def _resolve_discovered_toy(token: str, toys: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = token.strip().lower()
    if raw.endswith(".py"):
        raw = raw[:-3]
    if raw.isdigit():
        raw = f"{int(raw):02d}"
    for rec in toys:
        rid = str(rec["id"]).lower()
        slug = str(rec["slug"]).lower()
        stem = Path(str(rec["filename"])).stem.lower()
        aliases = {rid, slug, stem}
        if rid.isdigit():
            aliases.add(f"toy{int(rid)}")
        if raw in aliases:
            return rec
    return None


def _check_real_bench_audio() -> dict[str, Any]:
    """Validate assets/audio/real_bench/MANIFEST_REAL.json (empty skeleton passes cleanly)."""
    rel_manifest = str(REAL_BENCH_MANIFEST_PATH.relative_to(REPO_ROOT).as_posix())
    if not REAL_BENCH_MANIFEST_PATH.is_file():
        return {
            "ok": False,
            "status": "missing_manifest",
            "manifest_exists": False,
            "manifest_path": rel_manifest,
            "clip_count": 0,
            "valid_count": 0,
            "missing": [rel_manifest],
            "corrupted": [],
        }

    try:
        data = json.loads(REAL_BENCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "status": "invalid_json",
            "manifest_exists": True,
            "manifest_path": rel_manifest,
            "clip_count": 0,
            "valid_count": 0,
            "missing": [],
            "corrupted": [f"{rel_manifest}:{exc}"],
        }

    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list):
        return {
            "ok": False,
            "status": "invalid_schema",
            "manifest_exists": True,
            "manifest_path": rel_manifest,
            "clip_count": 0,
            "valid_count": 0,
            "missing": [],
            "corrupted": ["clips_not_a_list"],
        }

    if len(raw_clips) == 0:
        declared_count = data.get("count", 0)
        skeleton_ok = declared_count in (0, None)
        return {
            "ok": skeleton_ok,
            "status": "skeleton" if skeleton_ok else "count_mismatch",
            "manifest_exists": True,
            "manifest_path": rel_manifest,
            "clip_count": 0,
            "valid_count": 0,
            "missing": [],
            "corrupted": [] if skeleton_ok else [f"count={declared_count} but clips=[]"],
        }

    missing: list[str] = []
    corrupted: list[str] = []
    valid_count = 0
    for item in raw_clips:
        if not isinstance(item, dict) or not item.get("path"):
            corrupted.append("clip_missing_path")
            continue
        rel_path = str(item["path"])
        clip_path = REPO_ROOT / rel_path
        if not clip_path.is_file():
            missing.append(rel_path)
            continue
        try:
            size = clip_path.stat().st_size
            if size <= 0:
                corrupted.append(rel_path)
                continue
            expected_bytes = item.get("bytes")
            if isinstance(expected_bytes, int) and expected_bytes > 0 and size != expected_bytes:
                corrupted.append(f"{rel_path}:size={size}!={expected_bytes}")
                continue
            suffix = clip_path.suffix.lower()
            if suffix == ".wav":
                with wave.open(str(clip_path), "rb") as wf:
                    if wf.getnframes() <= 0 or wf.getframerate() <= 0:
                        corrupted.append(rel_path)
                        continue
            elif suffix in (".ogg", ".opus"):
                with clip_path.open("rb") as fh:
                    if fh.read(4) != b"OggS":
                        corrupted.append(f"{rel_path}:bad_ogg_header")
                        continue
            valid_count += 1
        except Exception:
            corrupted.append(rel_path)

    ok = not missing and not corrupted and valid_count == len(raw_clips)
    return {
        "ok": ok,
        "status": "populated" if ok else "error",
        "manifest_exists": True,
        "manifest_path": rel_manifest,
        "clip_count": len(raw_clips),
        "valid_count": valid_count,
        "missing": missing,
        "corrupted": corrupted,
    }


def run_doctor(*, check_audio: bool = False) -> dict[str, Any]:
    """Run a fast (<10 s) environment, audio-player, manifest-audio, and micro-toys health check."""
    t0 = time.monotonic()
    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 10)

    np_ok = False
    np_ver: str | None = None
    try:
        import numpy as _np

        np_ver = str(getattr(_np, "__version__", "0.0"))
        np_ok = _parse_ver_tuple(np_ver) >= (1, 26)
    except Exception:
        np_ok = False

    optional_publish: dict[str, bool] = {}
    for mod_name in ("matplotlib", "markdown", "pypdf", "PIL", "fontTools"):
        optional_publish[mod_name] = importlib.util.find_spec(mod_name) is not None

    player = _detect_audio_player()

    manifest_ok = False
    chapter_count = 0
    min_micro_toys = 14
    manifest_data: dict[str, Any] | None = None
    try:
        manifest_data = _load_manifest()
        chapter_count = len(manifest_data.get("chapters", []))
        manifest_ok = chapter_count >= 26
        floors = effective_quality_floors(manifest_data)
        default_min_toys = 18 if is_v3_or_v4_active(manifest_data) else 14
        min_micro_toys = int(floors.get("min_micro_toys", default_min_toys))
    except Exception:
        manifest_ok = False

    dl_dir = REPO_ROOT / "assets" / "audio" / "real_voice" / "downloaded"
    dl_wavs = sorted(dl_dir.glob("*.wav")) if dl_dir.is_dir() else []
    bad_wavs: list[str] = []
    for w in dl_wavs:
        try:
            with wave.open(str(w), "rb") as wf:
                if wf.getnframes() <= 0 or wf.getframerate() <= 0:
                    bad_wavs.append(w.name)
        except Exception:
            bad_wavs.append(w.name)

    v2_dir = REPO_ROOT / "assets" / "audio" / "v2"
    v2_manifest_path = v2_dir / "MANIFEST_V2.json"
    v2_expected_rel: list[str] = []
    if v2_manifest_path.is_file():
        try:
            v2_meta = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
            v2_expected_rel = sorted(
                str(c["path"])
                for c in v2_meta.get("clips", [])
                if isinstance(c, dict) and str(c.get("path", "")).startswith("assets/audio/v2/")
            )
        except Exception:
            v2_expected_rel = []
    if not v2_expected_rel and v2_dir.is_dir():
        v2_expected_rel = sorted(
            str(p.relative_to(REPO_ROOT).as_posix())
            for sub in ("hero", "scenes")
            if (v2_dir / sub).is_dir()
            for p in (v2_dir / sub).glob("*.wav")
        )

    v2_missing: list[str] = []
    v2_corrupted: list[str] = []
    v2_valid_count = 0
    for rel_path in v2_expected_rel:
        w = REPO_ROOT / rel_path
        if not w.is_file():
            v2_missing.append(rel_path)
            continue
        try:
            with wave.open(str(w), "rb") as wf:
                if wf.getnframes() <= 0 or wf.getframerate() <= 0:
                    v2_corrupted.append(rel_path)
                else:
                    v2_valid_count += 1
        except Exception:
            v2_corrupted.append(rel_path)

    hero_wav = v2_dir / "hero" / "hero_zh_cafe_clean_3200ms.wav"
    v2_expected_count = max(23, len(v2_expected_rel))
    audio_v2_ok = (
        v2_manifest_path.is_file()
        and len(v2_expected_rel) >= 23
        and v2_valid_count == len(v2_expected_rel)
        and not v2_missing
        and not v2_corrupted
        and hero_wav.is_file()
    )
    audio_ok = len(dl_wavs) >= 18 and not bad_wavs and audio_v2_ok
    real_bench_audio = _check_real_bench_audio()

    toys_ok = False
    toy_count = 0
    toy_over_limit: list[str] = []
    discovered_files: list[str] = []
    try:
        toys_dir = REPO_ROOT / "codes" / "toys"
        discovered = _discover_toys()
        toy_count = sum(1 for item in discovered if item.get("exists"))
        for item in discovered:
            fname = str(item["filename"])
            tp = toys_dir / fname
            if not tp.is_file():
                toy_over_limit.append(f"{fname}:missing")
            else:
                discovered_files.append(fname)
                n_lines = len(tp.read_text(encoding="utf-8").splitlines())
                if n_lines > 120:
                    toy_over_limit.append(f"{fname}:{n_lines}L")
        toys_ok = toy_count >= min_micro_toys and not toy_over_limit
    except Exception as exc:
        toy_over_limit.append(str(exc))

    audio_gate_ok = bool(audio_ok and real_bench_audio["ok"])
    overall_ok = audio_gate_ok if check_audio else bool(py_ok and np_ok and manifest_ok and audio_gate_ok and toys_ok)
    return {
        "ok": overall_ok,
        "audio_only": check_audio,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "python": {"ok": py_ok, "version": py_ver, "executable": sys.executable, "min_required": "3.10"},
        "numpy": {"ok": np_ok, "version": np_ver, "min_required": "1.26"},
        "optional_publish": optional_publish,
        "audio_player": player,
        "manifest": {"ok": manifest_ok, "chapters": chapter_count, "path": str(MANIFEST_PATH.relative_to(REPO_ROOT))},
        "real_audio": {
            "ok": audio_ok,
            "downloaded_wavs": len(dl_wavs),
            "corrupted": bad_wavs,
            "hero_v2_ready": hero_wav.is_file(),
            "hero_v2_path": str(hero_wav.relative_to(REPO_ROOT)),
            "v2_manifest_path": str(v2_manifest_path.relative_to(REPO_ROOT).as_posix()),
            "audio_pack_v2_ok": audio_v2_ok,
            "audio_pack_v2_wavs": v2_valid_count,
            "audio_pack_v2_expected": v2_expected_count,
            "audio_pack_v2_missing": v2_missing,
            "audio_pack_v2_corrupted": v2_corrupted,
        },
        "real_bench_audio": real_bench_audio,
        "toys": {
            "ok": toys_ok,
            "count": toy_count,
            "min_required": min_micro_toys,
            "discovered_files": discovered_files,
            "issues": toy_over_limit,
        },
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    check_audio = bool(getattr(args, "audio", False))
    rep = run_doctor(check_audio=check_audio)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["ok"] else 1

    tag = lambda ok: "[PASS]" if ok else "[FAIL]"
    ra = rep["real_audio"]
    rb = rep["real_bench_audio"]
    v2_issues = ra["audio_pack_v2_missing"] + ra["audio_pack_v2_corrupted"]
    v2_lbl = (
        f"{ra['audio_pack_v2_wavs']}/{ra['audio_pack_v2_expected']} 段完好"
        if ra["audio_pack_v2_ok"]
        else f"{ra['audio_pack_v2_wavs']}/{ra['audio_pack_v2_expected']} 段（异常: {', '.join(v2_issues[:5])}）"
    )
    rb_issues = rb["missing"] + rb["corrupted"]
    if rb["status"] == "skeleton":
        rb_lbl = f"空骨架就绪 (0 clips, {rb['manifest_path']})"
    elif rb["ok"]:
        rb_lbl = f"{rb['valid_count']}/{rb['clip_count']} 段完好 ({rb['manifest_path']})"
    else:
        rb_lbl = f"{rb['valid_count']}/{rb['clip_count']} 段 ({rb['status']}: {', '.join(rb_issues[:5])})"

    if check_audio:
        print("=" * 84)
        print(f"Omni-Lab Doctor 音频专项体检 ({rep['elapsed_s']:.2f}s)")
        print("=" * 84)
        pl = rep["audio_player"]
        pl_tag = "[PASS]" if pl["available"] else "[WARN]"
        print(f"  {pl_tag} 音频播放器       : {pl['command'] or '未检测到命令行播放器（可用系统默认播放器打开音频）'}")
        print(f"  {tag(len(ra['corrupted']) == 0 and ra['downloaded_wavs'] >= 18)} 真实母源 WAV     : {ra['downloaded_wavs']} 段完好")
        print(f"  {tag(ra['audio_pack_v2_ok'])} Audio Pack v2    : {v2_lbl} ({ra['v2_manifest_path']})")
        print(f"  {tag(rb['ok'])} Real-Bench 音频  : {rb_lbl}")
        print("-" * 84)
        print("音频专项体检通过！" if rep["ok"] else "音频专项体检发现异常，请修复标记为 [FAIL] 的项目。")
        return 0 if rep["ok"] else 1

    print("=" * 84)
    print(f"Omni-Lab Doctor 体检报告 ({rep['elapsed_s']:.2f}s)")
    print("=" * 84)
    print(f"  {tag(rep['python']['ok'])} Python       : {rep['python']['version']} (>= {rep['python']['min_required']}) [{rep['python']['executable']}]")
    print(f"  {tag(rep['numpy']['ok'])} NumPy        : {rep['numpy']['version'] or 'missing'} (>= {rep['numpy']['min_required']})")
    pl = rep["audio_player"]
    pl_tag = "[PASS]" if pl["available"] else "[WARN]"
    print(f"  {pl_tag} 音频播放器   : {pl['command'] or '未检测到命令行播放器（可用系统默认播放器打开WAV）'}")
    print(f"  {tag(rep['manifest']['ok'])} 全书清单     : {rep['manifest']['chapters']} 章 ({rep['manifest']['path']})")
    print(f"  {tag(ra['ok'])} 真实母源WAV  : {ra['downloaded_wavs']} 段完好 | Audio Pack v2: {v2_lbl}")
    print(f"  {tag(rb['ok'])} Real-Bench   : {rb_lbl}")
    ty = rep["toys"]
    print(f"  {tag(ty['ok'])} 微玩具套件   : {ty['count']} 套 (下限 >= {ty['min_required']}，全部 <=120 行)" + (f" issues={ty['issues']}" if ty["issues"] else ""))
    opt_present = [k for k, v in rep["optional_publish"].items() if v]
    opt_missing = [k for k, v in rep["optional_publish"].items() if not v]
    print(f"  [INFO] 可选出版依赖 : 已装 {len(opt_present)}/5 ({', '.join(opt_present) or '-'})" + (f" | 未装: {', '.join(opt_missing)} (按需 pip install -e \".[publish]\")" if opt_missing else ""))
    print("-" * 84)
    if rep["ok"]:
        print("体检通过！下一步推荐：")
        print("  1) python3 scripts/omni_lab.py toy 02               # 10 秒听 RVQ 金属电音崩塌")
        print("  2) python3 scripts/omni_lab.py check --progress     # 查看全书学生实验进度")
    else:
        print("体检发现核心缺失项，请先修复标记为 [FAIL] 的项目。")
    return 0 if rep["ok"] else 1


def _toy_forwarded_flags(args: argparse.Namespace) -> list[str]:
    """Build optional passthrough flags (--break [MODE], --verify) for micro-toy scripts."""
    flags: list[str] = []
    break_mode = getattr(args, "break_mode", None)
    if break_mode is not None:
        flags.append("--break")
        if break_mode != "__FLAG_ONLY__":
            flags.append(str(break_mode))
    if getattr(args, "verify", False):
        flags.append("--verify")
    return flags


def _cmd_toy(args: argparse.Namespace) -> int:
    toys_dir = REPO_ROOT / "codes" / "toys"
    toys = [t for t in _discover_toys() if t.get("exists")]
    extra_toy_flags = _toy_forwarded_flags(args)

    target = args.target.strip().lower()
    if target == "list":
        rows = [
            {k: v for k, v in t.items() if k not in ("registered", "exists")}
            for t in toys
        ]
        if args.json:
            print(json.dumps({"count": len(rows), "toys": rows}, ensure_ascii=False, indent=2))
            return 0
        lang = args.lang
        headers = ("ID", "Ch", "Exercise", "Script", "Title") if lang == "en" else ("编号", "章节", "对接题号", "单文件脚本", "可听崩塌微玩具")
        trows = [
            (str(s["id"]), str(s["chapter"]), str(s["exercise_id"]), str(s["filename"]), str(s["title_en"] if lang == "en" else s["title_zh"]))
            for s in toys
        ]
        widths = [max(_display_width(headers[i]), *(_display_width(r[i]) for r in trows)) for i in range(4)]
        sep = "=" * 96
        print(sep)
        print(
            f"Omni LM Tutorial — {len(toys)} Audible-Collapse Micro-Toys (<=120 lines, pure NumPy)"
            if lang == "en"
            else f"全模态与语音语言模型教程 · {len(toys)} 套可听崩塌微玩具（单文件 <=120 行，纯 NumPy）"
        )
        print(sep)
        print("  ".join([_pad(headers[i], widths[i]) for i in range(4)] + [headers[4]]))
        print("-" * 96)
        for r in trows:
            print("  ".join([_pad(r[i], widths[i]) for i in range(4)] + [r[4]]))
        print(sep)
        print("用法：python3 scripts/omni_lab.py toy 02 [--in your.wav] [--out /tmp/toy02] [--student] [--break [MODE]] [--verify]")
        return 0

    if target == "all":
        base_out = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "omni_toys"
        results: list[dict[str, Any]] = []
        failed = 0
        for spec in toys:
            toy_out = base_out / str(spec["slug"])
            cmd = [sys.executable, str(toys_dir / str(spec["filename"])), "--out", str(toy_out)]
            if args.in_wav:
                cmd.extend(["--in", args.in_wav])
            if args.student:
                cmd.append("--student")
            cmd.extend(extra_toy_flags)
            t0 = time.monotonic()
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=bool(args.json), text=True, check=False)
            dt = round(time.monotonic() - t0, 3)
            wavs = sorted(p.name for p in toy_out.glob("*.wav")) if toy_out.is_dir() else []
            if proc.returncode != 0:
                failed += 1
            results.append(
                {
                    "id": spec["id"],
                    "slug": spec["slug"],
                    "returncode": int(proc.returncode),
                    "elapsed_s": dt,
                    "out_dir": str(toy_out),
                    "wav_count": len(wavs),
                    "wavs": wavs,
                }
            )
        if args.json:
            print(json.dumps({"total": len(results), "failed": failed, "results": results}, ensure_ascii=False, indent=2))
        else:
            print(f"\n[omni-lab toy all] 完成 {len(results) - failed}/{len(results)} 套微玩具，输出根目录：{base_out}")
        return 0 if failed == 0 else 1

    spec = _resolve_discovered_toy(target, toys)
    if spec is None:
        id_range = f"{toys[0]['id']}..{toys[-1]['id']}" if toys else "01..14"
        print(f"[omni-lab] 未知微玩具编号 {args.target!r}。运行 `python3 scripts/omni_lab.py toy list` 查看 {id_range}。", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(toys_dir / str(spec["filename"]))]
    if args.in_wav:
        cmd.extend(["--in", args.in_wav])
    if args.out:
        cmd.extend(["--out", args.out])
    if args.student:
        cmd.append("--student")
    cmd.extend(extra_toy_flags)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return int(proc.returncode)


def _v3_student_task_records(
    registry: dict[str, Any] | None,
    *,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    """Return authoritative student-task routing records from schema/exercise_registry_v3.json."""
    if not isinstance(registry, dict):
        return []
    out: list[dict[str, Any]] = []
    buckets: list[tuple[str, bool]] = [("active_exercises", False)]
    if include_archived:
        buckets.append(("archived_cli_extensions", True))
    for bucket_name, is_archived in buckets:
        for rec in registry.get(bucket_name, []):
            if not isinstance(rec, dict):
                continue
            st_id = rec.get("student_task_id")
            pkg = rec.get("physical_pkg")
            mod = rec.get("runner_module")
            if not st_id or not pkg or not mod:
                continue
            book_id = str(rec.get("book_id") or st_id).upper()
            out.append(
                {
                    "book_id": book_id,
                    "chapter_id": str(rec.get("chapter_id") or ""),
                    "physical_pkg": str(pkg),
                    "runner_module": str(mod),
                    "student_task_id": str(st_id).upper(),
                    "cli_spec_id": str(rec.get("cli_spec_id") or st_id).upper(),
                    "archived": is_archived,
                }
            )
    return out


def _student_tasks_for_chapter(entry: dict[str, Any]) -> list[str]:
    """Return current-edition student exercise IDs belonging to a manifest chapter entry."""
    cid = str(entry.get("id") or "")
    if cid in ("overview", "quickstart") or cid.startswith("appendix_"):
        return []
    if _uses_v3_registry(_load_manifest()):
        registry = _load_exercise_registry()
        if isinstance(registry, dict):
            tasks = [
                rec["book_id"]
                for rec in _v3_student_task_records(registry, include_archived=False)
                if rec["chapter_id"] == cid
            ]
            return sorted(tasks)
    pkg = entry.get("code_pkg")
    num_prefix = str(entry.get("file_prefix") or _chapter_file_num_prefix(entry) or "")
    if not pkg or not str(pkg).startswith("ch") or not num_prefix:
        return []
    try:
        mod = importlib.import_module(f"codes.chapters.{pkg}.student")
    except Exception:
        return []
    raw_tasks = getattr(mod, "STUDENT_TASKS", {})
    prefix = f"E{num_prefix.upper()}-"
    return sorted(k for k in raw_tasks.keys() if str(k).upper().startswith(prefix))


def _resolve_v3_student_task_token(
    token: str,
    registry: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve a single token to a v3 student-task record or a chapter_id if non-student.

    Returns ``(task_record, chapter_id_hint)``:
      - If ``token`` matches an active v3 exercise by ``book_id``:
        - returns ``(record, chapter_id)`` when it has a ``student_task_id``,
        - returns ``(None, chapter_id)`` when it is a valid non-student active exercise.
      - Otherwise falls back to matching active or archived ``student_task_id`` / ``cli_spec_id``
        (allowing legacy historical task IDs such as ``E00-08`` or ``E20-10``).
    """
    upper = token.strip().upper()
    if not upper:
        return None, None

    # 1. Exact active v3 book_id match takes strict precedence (prevents legacy ID collisions).
    for rec in registry.get("active_exercises", []):
        if not isinstance(rec, dict):
            continue
        bid = str(rec.get("book_id") or "").upper()
        if bid == upper:
            cid = str(rec.get("chapter_id") or "")
            st_id = rec.get("student_task_id")
            if st_id and rec.get("physical_pkg") and rec.get("runner_module"):
                return (
                    {
                        "book_id": bid,
                        "chapter_id": cid,
                        "physical_pkg": str(rec["physical_pkg"]),
                        "runner_module": str(rec["runner_module"]),
                        "student_task_id": str(st_id).upper(),
                        "cli_spec_id": str(rec.get("cli_spec_id") or st_id).upper(),
                        "archived": False,
                    },
                    cid,
                )
            return None, cid

    # 2. Match active/archived student_task_id or cli_spec_id / legacy_cli_spec_id.
    for bucket_name, is_archived in (("active_exercises", False), ("archived_cli_extensions", True)):
        for rec in registry.get(bucket_name, []):
            if not isinstance(rec, dict):
                continue
            cand_ids = {
                str(rec.get(k) or "").upper()
                for k in ("student_task_id", "cli_spec_id", "legacy_cli_spec_id")
                if rec.get(k)
            }
            if upper not in cand_ids:
                continue
            cid = str(rec.get("chapter_id") or "")
            st_id = rec.get("student_task_id")
            if st_id and rec.get("physical_pkg") and rec.get("runner_module"):
                return (
                    {
                        "book_id": str(rec.get("book_id") or st_id).upper(),
                        "chapter_id": cid,
                        "physical_pkg": str(rec["physical_pkg"]),
                        "runner_module": str(rec["runner_module"]),
                        "student_task_id": str(st_id).upper(),
                        "cli_spec_id": str(rec.get("cli_spec_id") or st_id).upper(),
                        "archived": is_archived,
                    },
                    cid,
                )
            return None, cid

    return None, None


def _run_v3_student_checks(
    task_specs: list[dict[str, Any]],
    *,
    lang: str,
    as_json: bool,
    header_label: str,
) -> int:
    """Execute one or more v3 student tasks across one or more physical packages."""
    grouped: list[tuple[str, str, list[dict[str, Any]]]] = []
    group_index: dict[tuple[str, str], int] = {}
    for spec in task_specs:
        key = (spec["physical_pkg"], spec["runner_module"])
        if key not in group_index:
            group_index[key] = len(grouped)
            grouped.append((spec["physical_pkg"], spec["runner_module"], []))
        grouped[group_index[key]][2].append(spec)

    if as_json:
        merged: dict[str, Any] = {}
        worst_rc = 0
        for pkg, mod, specs in grouped:
            st_ids = [s["student_task_id"] for s in specs]
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    mod,
                    "--exercise",
                    ",".join(st_ids),
                    "--check-student",
                    "--json",
                    "--lang",
                    lang,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            raw = proc.stdout.strip()
            parsed = json.loads(raw) if raw.startswith("{") else {}
            if proc.returncode != 0:
                worst_rc = max(worst_rc, 1 if parsed else int(proc.returncode))
            for spec in specs:
                st_id = spec["student_task_id"]
                info = dict(parsed.get(st_id, {}))
                if not info:
                    info = {"status": "INCOMPLETE"}
                display_id = spec["book_id"]
                info["exercise_id"] = display_id
                info["chapter_id"] = spec["chapter_id"]
                info["physical_pkg"] = pkg
                info["student_task_id"] = st_id
                if spec.get("archived"):
                    info["archived"] = True
                if str(info.get("status", "")).upper() != "PASS":
                    worst_rc = max(worst_rc, 1)
                merged[display_id] = info
        print(json.dumps(merged, ensure_ascii=False, indent=2))
        return worst_rc

    print(f"[omni-lab check] {header_label}", file=sys.stderr)
    worst_rc = 0
    for pkg, mod, specs in grouped:
        mapping_desc = ", ".join(
            f"{s['book_id']}({pkg}/{s['student_task_id']})" for s in specs
        )
        print(f"[omni-lab route] {mapping_desc}", file=sys.stderr)
        st_ids = [s["student_task_id"] for s in specs]
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                mod,
                "--exercise",
                ",".join(st_ids),
                "--check-student",
                "--lang",
                lang,
            ],
            cwd=REPO_ROOT,
            check=False,
        )
        if proc.returncode != 0:
            worst_rc = max(worst_rc, int(proc.returncode))
    return worst_rc


def collect_student_progress(lang: str = "zh") -> dict[str, Any]:
    """Run all unique chapter student checks in parallel and map results to current chapters."""
    manifest = _load_manifest()
    registry = _load_exercise_registry()
    catalog = build_chapter_catalog(manifest, registry=registry)
    v3_on = _uses_v3_registry(manifest) and isinstance(registry, dict)

    def _run_pkg(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        pkg, mod = item
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--check-student", "--json", "--lang", lang],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        raw = proc.stdout.strip()
        data = json.loads(raw) if raw.startswith("{") else {}
        return pkg, data

    if v3_on:
        active_records = _v3_student_task_records(registry, include_archived=False)
        archived_records = [
            r for r in _v3_student_task_records(registry, include_archived=True) if r["archived"]
        ]
        pkg_to_runner: dict[str, str] = {}
        for rec in [*active_records, *archived_records]:
            pkg_to_runner.setdefault(rec["physical_pkg"], rec["runner_module"])

        pkg_results: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for pkg, data in pool.map(_run_pkg, sorted(pkg_to_runner.items())):
                pkg_results[pkg] = data

        by_chapter: dict[str, list[dict[str, Any]]] = {}
        for rec in active_records:
            by_chapter.setdefault(rec["chapter_id"], []).append(rec)

        chapters_out: list[dict[str, Any]] = []
        all_tasks: list[dict[str, Any]] = []
        for row in catalog:
            cid = str(row["id"])
            specs = sorted(by_chapter.get(cid, []), key=lambda s: s["book_id"])
            if not specs:
                continue
            ch_tasks: list[dict[str, Any]] = []
            for spec in specs:
                pkg = spec["physical_pkg"]
                st_id = spec["student_task_id"]
                info = dict(pkg_results.get(pkg, {}).get(st_id, {}))
                status = str(info.get("status", "INCOMPLETE")).upper()
                task_row = {
                    "exercise_id": spec["book_id"],
                    "chapter_id": cid,
                    "physical_pkg": pkg,
                    "student_task_id": st_id,
                    "status": status,
                    "stub_file": str(info.get("stub_file", "")),
                    "todo_fn": str(info.get("todo_fn", "")),
                    "equations": info.get("equations", []),
                }
                ch_tasks.append(task_row)
                all_tasks.append(task_row)
            ch_pass = sum(1 for t in ch_tasks if t["status"] == "PASS")
            chapters_out.append(
                {
                    "chapter_id": cid,
                    "title_zh": row["title_zh"],
                    "title_en": row["title_en"],
                    "passed": ch_pass,
                    "total": len(ch_tasks),
                    "tasks": ch_tasks,
                }
            )

        archived_out: list[dict[str, Any]] = []
        for spec in sorted(archived_records, key=lambda s: s["student_task_id"]):
            pkg = spec["physical_pkg"]
            st_id = spec["student_task_id"]
            info = dict(pkg_results.get(pkg, {}).get(st_id, {}))
            status = str(info.get("status", "INCOMPLETE")).upper()
            archived_out.append(
                {
                    "exercise_id": spec["book_id"],
                    "chapter_id": spec["chapter_id"],
                    "physical_pkg": pkg,
                    "student_task_id": st_id,
                    "status": status,
                    "stub_file": str(info.get("stub_file", "")),
                    "todo_fn": str(info.get("todo_fn", "")),
                    "equations": info.get("equations", []),
                    "archived": True,
                }
            )

        total = len(all_tasks)
        passed = sum(1 for t in all_tasks if t["status"] == "PASS")
        incomplete = sum(1 for t in all_tasks if t["status"] == "INCOMPLETE")
        failed = total - passed - incomplete
        pct = round(100.0 * passed / total, 1) if total else 0.0
        return {
            "total": total,
            "passed": passed,
            "incomplete": incomplete,
            "failed": failed,
            "percent": pct,
            "chapters": chapters_out,
            "tasks": all_tasks,
            "archived_total": len(archived_out),
            "archived_tasks": archived_out,
        }

    pkg_to_runner = {}
    for row in catalog:
        pkg = row.get("code_pkg")
        mod = row.get("runner_module")
        if pkg and str(pkg).startswith("ch") and mod and row["id"] != "quickstart" and pkg not in pkg_to_runner:
            pkg_to_runner[str(pkg)] = str(mod)

    pkg_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for pkg, data in pool.map(_run_pkg, sorted(pkg_to_runner.items())):
            pkg_results[pkg] = data

    chapters_out = []
    all_tasks = []
    for row in catalog:
        cid = str(row["id"])
        pkg = row.get("code_pkg")
        num_prefix = str(row.get("file_prefix") or _chapter_file_num_prefix(row) or "")
        if (
            not pkg
            or str(pkg) not in pkg_results
            or cid in ("overview", "quickstart")
            or cid.startswith("appendix_")
            or not num_prefix
        ):
            continue
        prefix = f"E{num_prefix.upper()}-"
        matched = {k: v for k, v in pkg_results[str(pkg)].items() if str(k).upper().startswith(prefix)}
        if not matched:
            continue
        ch_tasks = []
        for ex_id in sorted(matched.keys()):
            info = dict(matched[ex_id])
            status = str(info.get("status", "INCOMPLETE")).upper()
            rec = {
                "exercise_id": ex_id,
                "chapter_id": cid,
                "status": status,
                "stub_file": str(info.get("stub_file", "")),
                "todo_fn": str(info.get("todo_fn", "")),
                "equations": info.get("equations", []),
            }
            ch_tasks.append(rec)
            all_tasks.append(rec)
        ch_pass = sum(1 for t in ch_tasks if t["status"] == "PASS")
        chapters_out.append(
            {
                "chapter_id": cid,
                "title_zh": row["title_zh"],
                "title_en": row["title_en"],
                "passed": ch_pass,
                "total": len(ch_tasks),
                "tasks": ch_tasks,
            }
        )

    total = len(all_tasks)
    passed = sum(1 for t in all_tasks if t["status"] == "PASS")
    incomplete = sum(1 for t in all_tasks if t["status"] == "INCOMPLETE")
    failed = total - passed - incomplete
    pct = round(100.0 * passed / total, 1) if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "incomplete": incomplete,
        "failed": failed,
        "percent": pct,
        "chapters": chapters_out,
        "tasks": all_tasks,
    }


def _emit_not_student_task_error(
    *,
    cid: str,
    requested: list[str],
    missing: list[str],
    available: list[str],
    lang: str,
    as_json: bool,
) -> int:
    sample_id = missing[0]
    if as_json:
        payload = {
            "ok": False,
            "chapter_id": cid,
            "requested": requested,
            "not_student_tasks": missing,
            "available_student_tasks": available,
            "run_hint": f"python3 scripts/omni_lab.py run {sample_id}",
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2
    if lang == "en":
        if available:
            avail_txt = ", ".join(available)
            print(
                f"[omni-lab check] {cid}: {', '.join(missing)} is not a student TODO stub. "
                f"Available student tasks in {cid}: {avail_txt}. "
                f"Run the reference exercise with: python3 scripts/omni_lab.py run {sample_id}",
                file=sys.stderr,
            )
        else:
            print(
                f"[omni-lab check] {cid} currently has no student TODO stubs. "
                f"Run the reference exercise with: python3 scripts/omni_lab.py run {sample_id}",
                file=sys.stderr,
            )
    else:
        if available:
            avail_txt = ", ".join(available)
            print(
                f"[omni-lab check] {cid} 中以下题号不是学生填空题：{', '.join(missing)}。"
                f"{cid} 可用学生填空题：{avail_txt}。"
                f"如需运行参考解，请执行：python3 scripts/omni_lab.py run {sample_id}",
                file=sys.stderr,
            )
        else:
            print(
                f"[omni-lab check] 现行章节 {cid} 暂无学生填空 TODO 任务。"
                f"如需运行参考解，请执行：python3 scripts/omni_lab.py run {sample_id}",
                file=sys.stderr,
            )
    return 2


def _cmd_check(args: argparse.Namespace) -> int:
    target = (args.target or "").strip()
    if args.progress or not target or target.lower() == "all":
        rep = collect_student_progress(lang=args.lang)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
            return 0
        filled = int(round((rep["percent"] / 100.0) * 28))
        bar = "█" * filled + "░" * (28 - filled)
        marks_list = [
            " ".join(
                f"{t['exercise_id']}:{'✓' if t['status']=='PASS' else '○' if t['status']=='INCOMPLETE' else '✗'}"
                for t in ch["tasks"]
            )
            for ch in rep["chapters"]
        ]
        marks_width = max((len(m) for m in marks_list), default=36)
        print("=" * 96)
        print(f"Omni-Lab 学生微实验进度看板  [{bar}]  {rep['passed']}/{rep['total']} ({rep['percent']:.1f}%)")
        print("=" * 96)
        for ch, marks in zip(rep["chapters"], marks_list):
            title = ch["title_en"] if args.lang == "en" else ch["title_zh"]
            print(f"  {ch['chapter_id']:<5} ({ch['passed']}/{ch['total']})  {marks:<{marks_width}}  {title}")
        print("-" * 96)
        archived_tasks = rep.get("archived_tasks") or []
        if archived_tasks:
            arc_ids = ", ".join(t["exercise_id"] for t in archived_tasks)
            if args.lang == "en":
                print(f"Archived legacy student stubs ({len(archived_tasks)}): {arc_ids} (check individually on demand)")
            else:
                print(f"另含 {len(archived_tasks)} 道归档历史扩展填空题：{arc_ids}（不计入主线 {rep['total']} 项，可按需单独验收）")
        print("单题验收示例：python3 scripts/omni_lab.py check E06-02   （已自动屏蔽底层历史包号错位）")
        return 0

    manifest = _load_manifest()
    registry = _load_exercise_registry()
    catalog = build_chapter_catalog(manifest, registry=registry)
    v3_on = _uses_v3_registry(manifest) and isinstance(registry, dict)

    ch_entry = _resolve_chapter_entry(target, catalog)
    if ch_entry is not None:
        if v3_on:
            cid = str(ch_entry["id"])
            specs = sorted(
                [
                    rec
                    for rec in _v3_student_task_records(registry, include_archived=False)
                    if rec["chapter_id"] == cid
                ],
                key=lambda s: s["book_id"],
            )
            if not specs:
                if args.json:
                    print(json.dumps({}, ensure_ascii=False, indent=2))
                else:
                    print(f"[omni-lab] 现行章节 {cid} 暂无学生填空 TODO 任务。")
                return 0
            label = f"{cid} ({', '.join(s['book_id'] for s in specs)})"
            return _run_v3_student_checks(specs, lang=args.lang, as_json=bool(args.json), header_label=label)

        ex_ids = _student_tasks_for_chapter(ch_entry)
        if not ex_ids:
            print(f"[omni-lab] 现行章节 {ch_entry['id']} 暂无学生填空 TODO 任务。")
            return 0
        cmd = [
            sys.executable,
            "-m",
            ch_entry["runner_module"],
            "--exercise",
            ",".join(ex_ids),
            "--check-student",
            "--lang",
            args.lang,
        ]
        if args.json:
            cmd.append("--json")
        else:
            print(f"[omni-lab check] {ch_entry['id']} ({', '.join(ex_ids)})", file=sys.stderr)
        return int(subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode)

    if v3_on:
        requested = [p.strip().upper() for p in target.split(",") if p.strip()]
        if not requested:
            print(f"[omni-lab] Error: Empty check target {target!r}.", file=sys.stderr)
            return 2
        resolved_specs: list[dict[str, Any]] = []
        missing: list[str] = []
        hint_cid: str | None = None
        for tok in requested:
            spec, cid = _resolve_v3_student_task_token(tok, registry)
            if cid and hint_cid is None:
                hint_cid = cid
            if spec is not None:
                resolved_specs.append(spec)
            else:
                missing.append(tok)
        if missing:
            if hint_cid is None:
                # Try chapter prefix resolution so completely unknown targets still return ValueError-style message
                try:
                    entry, _, _ = resolve_run_target(target, [], catalog)
                    hint_cid = str(entry["id"])
                except ValueError as exc:
                    print(f"[omni-lab] Error: {exc}", file=sys.stderr)
                    return 2
            ch_row = _resolve_chapter_entry(hint_cid, catalog)
            available = _student_tasks_for_chapter(ch_row) if ch_row is not None else []
            return _emit_not_student_task_error(
                cid=hint_cid,
                requested=requested,
                missing=missing,
                available=available,
                lang=args.lang,
                as_json=bool(args.json),
            )
        label = ", ".join(f"{s['book_id']} -> {s['chapter_id']}" for s in resolved_specs)
        return _run_v3_student_checks(resolved_specs, lang=args.lang, as_json=bool(args.json), header_label=label)

    try:
        entry, module, forwarded = resolve_run_target(target, [], catalog)
    except ValueError as exc:
        print(f"[omni-lab] Error: {exc}", file=sys.stderr)
        return 2

    requested = [p.strip().upper() for p in target.split(",") if p.strip()]
    available = _student_tasks_for_chapter(entry)
    missing = [ex for ex in requested if ex not in available]
    if missing:
        return _emit_not_student_task_error(
            cid=str(entry["id"]),
            requested=requested,
            missing=missing,
            available=available,
            lang=args.lang,
            as_json=bool(args.json),
        )

    cmd = [sys.executable, "-m", module, *forwarded, "--check-student", "--lang", args.lang]
    if args.json:
        cmd.append("--json")
    else:
        print(f"[omni-lab check] {target.upper()} -> {entry['id']}", file=sys.stderr)
    return int(subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode)


def discover_workshops() -> list[dict[str, Any]]:
    """Discover workshops under workshops/ (supporting src/run_*.py entries and tests/test_*_smoke.py)."""
    ws_dir = REPO_ROOT / "workshops"
    if not ws_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for item in sorted(ws_dir.iterdir()):
        if item.name.startswith((".", "_")) or item.name in ("conftest.py", "__init__.py"):
            continue
        if item.is_dir():
            src_dir = item / "src"
            search_dir = src_dir if src_dir.is_dir() else item
            all_py = sorted(p for p in search_dir.glob("*.py") if not p.name.startswith("_"))
            run_entries = [p for p in all_py if p.name.startswith("run_")]
            entry_path = run_entries[0] if run_entries else (all_py[0] if all_py else None)
            tests_dir = item / "tests"
            smoke_tests = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
            readme = item / "README.md"
            title = ""
            if readme.is_file():
                for ln in readme.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("#"):
                        title = ln.lstrip("# ").strip()
                        break
            m_id = re.match(r"^(\d+)_", item.name)
            ws_id = m_id.group(1) if m_id else item.name
            found.append(
                {
                    "id": ws_id,
                    "name": item.name,
                    "kind": "dir",
                    "path": str(item.relative_to(REPO_ROOT)),
                    "entry": str(entry_path.relative_to(REPO_ROOT)) if entry_path else None,
                    "scripts": [str(p.relative_to(REPO_ROOT)) for p in all_py],
                    "smoke_tests": [str(p.relative_to(REPO_ROOT)) for p in smoke_tests],
                    "title": title or item.name,
                }
            )
        elif item.is_file() and item.suffix == ".py":
            found.append(
                {
                    "id": item.stem,
                    "name": item.stem,
                    "kind": "script",
                    "path": str(item.relative_to(REPO_ROOT)),
                    "entry": str(item.relative_to(REPO_ROOT)),
                    "scripts": [str(item.relative_to(REPO_ROOT))],
                    "smoke_tests": [],
                    "title": item.stem,
                }
            )
    return found


def _match_workshop(token: str, items: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = token.strip().lower()
    if raw.startswith("ws") and raw[2:].isdigit():
        raw = f"{int(raw[2:]):02d}"
    elif raw.isdigit():
        raw = f"{int(raw):02d}"
    for it in items:
        if raw in (it["name"].lower(), str(it.get("id", "")).lower(), f"ws{it.get('id', '')}"):
            return it
    return None


def build_workshop_journey(items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Build and validate a multi-station workshop journey (omni_mini if present + workshops/*)."""
    workshops = items if items is not None else discover_workshops()
    omni_mini_dir = REPO_ROOT / "codes" / "omni_mini"
    omni_mini_scripts = (
        sorted(p for p in omni_mini_dir.glob("*.py") if not p.name.startswith("_"))
        if omni_mini_dir.is_dir()
        else []
    )
    omni_mini_ready = bool(omni_mini_scripts)

    stations: list[dict[str, Any]] = []
    all_ok = True

    if omni_mini_ready:
        for idx, script in enumerate(omni_mini_scripts, start=1):
            rel = str(script.relative_to(REPO_ROOT).as_posix())
            compile_ok, err = True, ""
            try:
                py_compile.compile(str(script), doraise=True)
            except Exception as exc:
                compile_ok, err = False, str(exc)
                all_ok = False
            m_sid = re.match(r"^(s\d{2})_", script.stem, re.IGNORECASE)
            sid = m_sid.group(1).upper() if m_sid else f"S{idx:02d}"
            stations.append(
                {
                    "station": idx,
                    "source": "omni_mini",
                    "id": sid,
                    "name": script.stem,
                    "title": script.stem,
                    "entry": rel,
                    "smoke_test_count": 0,
                    "ok": compile_ok,
                    "error": err,
                    "run_cmd": f".venv/bin/python scripts/omni_lab.py workshop journey --run --station {sid}",
                    "smoke_cmd": None,
                }
            )

    offset = len(stations)
    for idx, it in enumerate(workshops, start=1):
        entry_rel = it.get("entry")
        entry_ok = bool(entry_rel and (REPO_ROOT / str(entry_rel)).is_file())
        readme_ok = (REPO_ROOT / str(it["path"]) / "README.md").is_file()
        compile_ok, err = True, ""
        if entry_ok:
            try:
                py_compile.compile(str(REPO_ROOT / str(entry_rel)), doraise=True)
            except Exception as exc:
                compile_ok, err = False, str(exc)
        else:
            compile_ok, err = False, "missing_entry_script"
        station_ok = bool(entry_ok and compile_ok)
        if not station_ok:
            all_ok = False
        ws_id = str(it.get("id") or f"{idx:02d}")
        stations.append(
            {
                "station": offset + idx,
                "source": "workshops",
                "id": ws_id,
                "name": str(it["name"]),
                "title": str(it.get("title") or it["name"]),
                "entry": entry_rel,
                "readme_exists": readme_ok,
                "smoke_test_count": len(it.get("smoke_tests") or []),
                "ok": station_ok,
                "error": err,
                "run_cmd": f".venv/bin/python scripts/omni_lab.py workshop run {ws_id} --mode cpu-offline",
                "smoke_cmd": f".venv/bin/python scripts/omni_lab.py workshop smoke {ws_id}",
            }
        )

    if not stations:
        all_ok = False

    return {
        "ok": all_ok,
        "mode": "omni_mini+workshops" if omni_mini_ready else "workshops",
        "omni_mini_ready": omni_mini_ready,
        "omni_mini_dir": str(omni_mini_dir.relative_to(REPO_ROOT).as_posix()),
        "station_count": len(stations),
        "workshop_count": len(workshops),
        "stations": stations,
    }


def run_omni_mini_journey(
    *,
    station_spec: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the stateful 6-station ``codes/omni_mini`` relay pipeline."""
    from codes.omni_mini import run_journey

    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.gettempdir()) / "omni_mini_journey"
    )
    return run_journey(target_dir, station_spec=station_spec)


def _cmd_workshop(args: argparse.Namespace) -> int:
    ws_dir = REPO_ROOT / "workshops"
    items = discover_workshops()
    action = (args.action or "list").strip().lower()

    if action == "list":
        payload = {"exists": ws_dir.is_dir(), "count": len(items), "workshops": items}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        if not items:
            print("[omni-lab workshop] 当前仓库尚未放置 workshops/ 专题工作坊脚本。")
            return 0
        print("=== Omni LM Tutorial · Workshops ===")
        for idx, it in enumerate(items, start=1):
            smoke_lbl = f"{len(it['smoke_tests'])} smoke" if it.get("smoke_tests") else "no smoke"
            print(f"  {idx:>2}. {it['name']:<30} {it['entry'] or '(docs only)':<48} [{smoke_lbl}]")
        print("用法：python3 scripts/omni_lab.py workshop smoke [01..NN] ｜ workshop run <01..NN|name> ｜ workshop journey [--run] [--station S01..S06]")
        return 0

    if action == "journey":
        journey = build_workshop_journey(items)
        should_run = bool(getattr(args, "run_journey", False) or getattr(args, "station", None))
        if should_run:
            if not journey["omni_mini_ready"]:
                journey["ok"] = False
                journey["execution"] = {"ok": False, "passed": False, "error": "codes/omni_mini not found"}
            else:
                try:
                    exec_res = run_omni_mini_journey(
                        station_spec=getattr(args, "station", None),
                        out_dir=getattr(args, "out_dir", None),
                    )
                except ValueError as exc:
                    print(f"[omni-lab workshop journey] Error: {exc}", file=sys.stderr)
                    return 2
                journey["execution"] = exec_res
                journey["ok"] = bool(journey["ok"] and exec_res["ok"] and exec_res["passed"])
        if args.json:
            print(json.dumps(journey, ensure_ascii=False, indent=2))
            return 0 if journey["ok"] else 1
        print("=" * 92)
        print(
            f"Omni LM Tutorial · 多站式工程实战旅程 "
            f"(mode={journey['mode']}, {journey['station_count']} 站)"
        )
        print("=" * 92)
        for st in journey["stations"]:
            status = "[PASS]" if st["ok"] else "[FAIL]"
            smoke_info = f"{st['smoke_test_count']} smoke test file(s)" if st["smoke_test_count"] else "compile-checked"
            print(f"  Station {st['station']:>2} {status} [{st['source']}:{st['id']}] {st['title']}")
            print(f"             入口: {st['entry']} ({smoke_info})")
            print(f"             运行: {st['run_cmd']}")
            if st.get("error"):
                print(f"             错误: {st['error']}")
        if "execution" in journey:
            ex = journey["execution"]
            print("-" * 92)
            print(
                f"Omni-Mini 实跑接力: {'[PASS]' if ex.get('passed') else '[FAIL]'} "
                f"stations={ex.get('executed_stations')} out={ex.get('out_dir')}"
            )
        print("-" * 92)
        route = " -> ".join(f"S{st['station']}({st['name']})" for st in journey["stations"])
        print(f"学习路线：{route}")
        print("一键实跑 6 站接力：.venv/bin/python scripts/omni_lab.py workshop journey --run")
        print("一键全站冒烟验证：.venv/bin/python scripts/omni_lab.py workshop smoke")
        return 0 if journey["ok"] else 1

    if action == "smoke":
        targets = items
        if args.name:
            one = _match_workshop(args.name, items)
            if one is None:
                print(f"[omni-lab workshop] 未找到工作坊 {args.name!r}。", file=sys.stderr)
                return 2
            targets = [one]
        checked: list[dict[str, Any]] = []
        failed = 0
        for it in targets:
            smoke_tests = it.get("smoke_tests") or []
            if smoke_tests:
                test_dir = str((REPO_ROOT / it["path"] / "tests"))
                p = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-p", "test_*.py"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                ok = p.returncode == 0
                err = "" if ok else (p.stderr or p.stdout).strip()[:300]
                if not ok:
                    failed += 1
                checked.append({"workshop": it["name"], "target": f"{it['path']}/tests", "ok": ok, "error": err})
            else:
                for rel_py in it["scripts"]:
                    full = REPO_ROOT / rel_py
                    ok, err = True, ""
                    try:
                        py_compile.compile(str(full), doraise=True)
                    except Exception as exc:
                        ok, err = False, str(exc)
                    if not ok:
                        failed += 1
                    checked.append({"workshop": it["name"], "target": rel_py, "ok": ok, "error": err})
        if args.json:
            print(json.dumps({"exists": ws_dir.is_dir(), "checked": len(checked), "failed": failed, "results": checked}, ensure_ascii=False, indent=2))
        else:
            if not checked:
                print("[omni-lab workshop smoke] workshops/ 暂无可执行脚本，冒烟跳过 (0/0)。")
            else:
                for c in checked:
                    print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['workshop']:<30} ({c['target']})" + (f" -> {c['error']}" if c["error"] else ""))
                print(f"Workshop smoke summary: {len(checked) - failed}/{len(checked)} passed.")
        return 0 if failed == 0 else 1

    if action == "run":
        if not args.name:
            print("[omni-lab workshop] 请指定工作坊名称或编号：omni_lab.py workshop run <01..NN|name>", file=sys.stderr)
            return 2
        match = _match_workshop(args.name, items)
        if match is None or not match.get("entry"):
            print(f"[omni-lab workshop] 未找到可执行工作坊 {args.name!r}。", file=sys.stderr)
            return 2
        proc = subprocess.run([sys.executable, str(REPO_ROOT / match["entry"]), *args.extra_args], cwd=REPO_ROOT, check=False)
        return int(proc.returncode)

    print(f"[omni-lab workshop] 未知动作 {action!r}，支持 list / smoke / run / journey。", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omni_lab.py",
        description="Unified semantic CLI router for the Omni LM Tutorial (8 top-level subcommands).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="Display current chapter <-> code package <-> exercise prefix table.")
    p_list.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON catalog.")
    p_list.set_defaults(func=_cmd_list)

    p_labs = sub.add_parser("labs", help="List active browser interactive labs/micro-simulators and retired_lab_redirects.")
    p_labs.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_labs.add_argument("--host", default="127.0.0.1", help="Preview server host for URLs (default: 127.0.0.1).")
    p_labs.add_argument("--port", type=int, default=8877, help="Preview server port for URLs (default: 8877).")
    p_labs.add_argument("--json", action="store_true", help="Output machine-readable JSON catalog.")
    p_labs.set_defaults(func=_cmd_labs)

    p_run = sub.add_parser(
        "run",
        help="Route a manifest chapter ID, exercise ID (E??-??), or triage card (C01..C08).",
    )
    p_run.add_argument("target", help="Chapter ID (ch04, appendix_b), exercise ID (E22-09), or triage card (C01).")
    p_run.add_argument(
        "--quiet-route",
        action="store_true",
        help="Suppress the [omni-lab] routing line printed to stderr.",
    )
    p_run.add_argument("extra_args", nargs=argparse.REMAINDER, help="Arguments forwarded verbatim to the target runner.")
    p_run.set_defaults(func=_cmd_run)

    p_audio = sub.add_parser("audio", help="List WAV files and print blind-listening guide for a chapter (or 'all').")
    p_audio.add_argument("target", help="Chapter ID (e.g. ch04, ch14, ch20) or 'all'.")
    p_audio.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_audio.add_argument("--list-only", action="store_true", help="Print WAV manifest inventory without --guide text.")
    p_audio.add_argument("--check", action="store_true", help="Run integrity check (--check) on the chapter audio suite.")
    p_audio.add_argument("--json", action="store_true", help="Output machine-readable JSON inventory.")
    p_audio.set_defaults(func=_cmd_audio)

    p_doc = sub.add_parser("doctor", help="10-second check of Python, NumPy, audio manifests, real WAV masters, and micro-toys.")
    p_doc.add_argument(
        "--audio",
        action="store_true",
        help="Check audio availability in assets/audio/v2/MANIFEST_V2.json and assets/audio/real_bench/MANIFEST_REAL.json.",
    )
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON health report.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_toy = sub.add_parser("toy", help="List or run Karpathy-style audible-collapse micro-toys (codes/toys/toy*.py).")
    p_toy.add_argument("target", help="'list', 'all', or toy ID (e.g. 01..14 / toy01..toy18).")
    p_toy.add_argument("--in", dest="in_wav", default=None, help="Optional user WAV recording to test.")
    p_toy.add_argument("--out", default=None, help="Output directory for shared-gain A/B WAV files.")
    p_toy.add_argument("--student", action="store_true", help="Hook chapter student TODO stub verification.")
    p_toy.add_argument(
        "--break",
        dest="break_mode",
        nargs="?",
        const="__FLAG_ONLY__",
        default=None,
        help="Forward --break [MODE] to the target micro-toy script.",
    )
    p_toy.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Forward --verify to the target micro-toy script.",
    )
    p_toy.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_toy.add_argument("--json", action="store_true", help="Output machine-readable JSON (for 'list' or 'all').")
    p_toy.set_defaults(func=_cmd_toy)

    p_chk = sub.add_parser("check", help="Check student TODO stubs by current exercise/chapter ID or show overall progress.")
    p_chk.add_argument("target", nargs="?", default=None, help="Exercise ID (e.g. E06-02), chapter ID (ch06), or 'all'.")
    p_chk.add_argument("--progress", action="store_true", help="Display overall progress across all student tasks.")
    p_chk.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_chk.add_argument("--json", action="store_true", help="Output machine-readable JSON report.")
    p_chk.set_defaults(func=_cmd_check)

    p_ws = sub.add_parser("workshop", help="List, smoke-test, run, or view journey of zero-GPU workshops under workshops/.")
    p_ws.add_argument(
        "action",
        nargs="?",
        default="list",
        choices=("list", "smoke", "run", "journey"),
        help="Workshop action (default: list).",
    )
    p_ws.add_argument("name", nargs="?", default=None, help="Optional workshop name/ID (for 'smoke' or 'run').")
    p_ws.add_argument("--run", dest="run_journey", action="store_true", default=False, help="Run the 6-station codes/omni_mini journey end-to-end.")
    p_ws.add_argument("--station", default=None, help="Station filter for 'journey' (e.g. S01, S01..S06, S01,S03).")
    p_ws.add_argument("--out", dest="out_dir", default=None, help="Output directory for 'journey' stateful artifacts.")
    p_ws.add_argument("--json", action="store_true", help="Output machine-readable JSON report.")
    p_ws.set_defaults(func=_cmd_workshop, extra_args=[])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Allow extra_args starting with '-' after `run <target>` to pass through verbatim
    raw = list(sys.argv[1:] if argv is None else argv)
    if len(raw) >= 2 and raw[0] == "run" and raw[1] not in ("-h", "--help"):
        # Parse only up to target (plus optional --quiet-route before target), forward the rest untouched
        quiet_route = False
        idx = 1
        while idx < len(raw) and raw[idx] == "--quiet-route":
            quiet_route = True
            idx += 1
        if idx < len(raw) and raw[idx] not in ("-h", "--help"):
            ns = argparse.Namespace(
                command="run",
                target=raw[idx],
                quiet_route=quiet_route,
                extra_args=raw[idx + 1 :],
                func=_cmd_run,
            )
            return ns.func(ns)
    if len(raw) >= 3 and raw[0] == "workshop" and raw[1] == "run" and raw[2] not in ("-h", "--help"):
        ns = argparse.Namespace(
            command="workshop",
            action="run",
            name=raw[2],
            json=False,
            extra_args=raw[3:],
            func=_cmd_workshop,
        )
        return ns.func(ns)
    args = parser.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
