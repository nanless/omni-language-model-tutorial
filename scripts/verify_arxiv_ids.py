#!/usr/bin/env python3
"""Allowlist-first arXiv ID verification gateway (Guard N-01).

Enforces two-tier citation hygiene across tutorial Markdown sources:
  1. Denylist Hard Block:
     - All 21 permanently denylisted arXiv IDs from ``scripts/book_manifest.json``
       (``denylisted_arxiv_ids``).
     - 3 R8 historical misattributed arXiv IDs (``2602.16686``, ``2208.13171``,
       ``1510.01564``). Note: ``2408.15746`` is intentionally NOT denylisted so
       Align-ULCNet precursor exploration can go through standard allowlist review.
     - All 6 retired/phantom acronyms from ``scripts/book_manifest.json``
       (``retired_acronyms``).
  2. Allowlist-First Check:
     - Every arXiv ID cited in scanned Markdown files must be registered in
       ``schema/arxiv_verified_allowlist.json`` (and the allowlist itself must
       contain zero denylisted IDs).

Pure Python standard library (Python 3.10+).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fnmatch import fnmatch
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "scripts" / "book_manifest.json"
DEFAULT_ALLOWLIST = ROOT / "schema" / "arxiv_verified_allowlist.json"
DEFAULT_REFERENCE_TITLES = ROOT / "reports" / "reference_titles.json"

DEFAULT_SCAN_GLOBS: tuple[str, ...] = (
    "README.md",
    "README_EN.md",
    "chapters/*.md",
    "chapters_en/*.md",
    "codes/chapters/ch00/research/*.md",
    "codes/chapters/ch00/research_en/*.md",
    "codes/**/README*.md",
    "workshops/**/*.md",
    "assets/eval_recipes/README.md",
    "exercises/*.md",
    "exercises_en/*.md",
    "ecosystem/*.md",
    "docs/*.md",
    "docs/extensions/*.md",
)

# Maintainer governance ledger documenting denylisted IDs inside fenced JSON,
# plus historical errata logs documenting corrected legacy arXiv IDs.
EXCLUDED_FILES: frozenset[str] = frozenset({
    "docs/maintainers/denylist-and-governance.md",
})
EXCLUDED_GLOBS: tuple[str, ...] = (
    "docs/errata-*.md",
)

# HB-06 files where explicit historical errata sections/lines may cite corrected IDs.
ERRATA_EXEMPT_CAPABLE_FILES: frozenset[str] = frozenset({
    "codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md",
    "codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md",
})

# R8 audit historical misattributed arXiv IDs (permanent hard block).
# Note: 2408.15746 is intentionally excluded here (handled via normal allowlist
# review if used for Align-ULCNet precursor exploration).
R8_HISTORICAL_BAD_ARXIV_IDS: tuple[str, ...] = (
    "1510.01564",
    "2208.13171",
    "2602.16686",
)

# Verified R11-R14 2026 core arXiv IDs pre-registered for v3 integration.
PRE_REGISTERED_R11_R14_IDS: tuple[str, ...] = (
    "2204.03040",
    "2311.08355",
    "2311.18259",
    "2408.01337",
    "2409.08731",
    "2409.18584",
    "2410.13620",
    "2503.15633",
    "2503.16578",
    "2507.05727",
    "2508.16858",
    "2509.03959",
    "2509.09550",
    "2509.18004",
    "2509.23833",
    "2510.17633",
    "2511.05516",
    "2601.11027",
    "2602.05027",
    "2602.10934",
    "2602.12135",
    "2604.12527",
    "2604.25719",
    "2605.20755",
    "2609.05592",
    "2609.14005",
    "2609.20104",
    "2609.25611",
    "2609.29217",
    "2611.06982",
    "2612.10316",
)

# Explicit arXiv prefix forms:
#   - arXiv:2509.17765 / arXiv:2509.17765v2 / arXiv 2509.17765
#   - arxiv.org/abs/2509.17765 / arxiv.org/pdf/2509.17765.pdf / arxiv.org/html/2509.17765v1
#   - legacy archive format: arXiv:cs/0601001, arXiv:quant-ph/0501001
EXPLICIT_ARXIV_RE = re.compile(
    r"(?i)(?:arxiv\s*[:：]\s*|arxiv\.org/(?:abs|pdf|html)/)"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7}))(?:v\d+)?(?:\.pdf)?(?![0-9A-Za-z])"
)

# Bare modern arXiv IDs:
#   - 2007-04 .. 2014-12: YYMM.NNNN (4 digits)
#   - 2015-01 .. 2029-12: YYMM.NNNNN (5 digits)
BARE_MODERN_ARXIV_RE = re.compile(
    r"(?<![0-9A-Za-z.])"
    r"((?:07(?:0[4-9]|1[0-2])|(?:0[89]|1[0-4])(?:0[1-9]|1[0-2]))\.\d{4}"
    r"|(?:1[5-9]|2[0-9])(?:0[1-9]|1[0-2])\.\d{5})"
    r"(?:v\d+)?(?![0-9A-Za-z.])"
)

FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
PRE_BLOCK_RE = re.compile(r"<pre\b[^>]*>.*?</pre>", re.I | re.S)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

ERRATA_HEADING_RE = re.compile(
    r"(?:历史勘误|勘误表|勘误总账|禁用\s*arXiv|错号勘误|"
    r"historical\s+errata|errata\s+(?:ledger|log|table)|denylisted\s+arxiv)",
    re.I,
)
ERRATA_LINE_RE = re.compile(
    r"(?:历史勘误|勘误说明|错号|误引|切勿引用|勿引|禁止引用|已禁用|改为引用|"
    r"do\s+not\s+cite|never\s+cite|misattributed|wrong\s+arxiv|wrong\s+id|"
    r"denylisted|historical\s+errata|replaced\s+by|use\s+instead)",
    re.I,
)


@dataclass(frozen=True)
class Violation:
    kind: str  # "denylist_arxiv" | "retired_acronym" | "unverified_arxiv" | "allowlist_poison"
    path: str
    line: int
    token: str
    detail: str
    snippet: str


def normalize_arxiv_id(raw: str) -> str:
    """Strip version suffix and normalize legacy/modern arXiv identifiers."""
    cleaned = raw.strip()
    if cleaned.lower().endswith(".pdf"):
        cleaned = cleaned[:-4]
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.I)
    return cleaned


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_denylists(manifest: dict[str, Any]) -> tuple[set[str], set[str], list[str]]:
    """Return (manifest_denylist, combined_denylist, retired_acronyms)."""
    manifest_deny = {
        normalize_arxiv_id(str(x))
        for x in manifest.get("denylisted_arxiv_ids", [])
        if str(x).strip()
    }
    combined_deny = manifest_deny | set(R8_HISTORICAL_BAD_ARXIV_IDS)
    retired = [str(x).strip() for x in manifest.get("retired_acronyms", []) if str(x).strip()]
    return manifest_deny, combined_deny, retired


def mask_fenced_and_pre_blocks(text: str) -> str:
    """Replace non-newline chars inside fenced code blocks and <pre> blocks with spaces.

    Preserves exact line numbers and intentionally keeps inline backtick spans
    (e.g. `` `arXiv:2509.17765` `` or `` `2405.08317` ``) visible for scanning.
    """
    # Mask <pre>...</pre> blocks while keeping newlines intact.
    def _blank_keep_newlines(match: re.Match[str]) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in match.group(0))

    text = PRE_BLOCK_RE.sub(_blank_keep_newlines, text)

    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        m = FENCE_LINE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append("")
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
                fence_char = ""
                fence_len = 0
                out_lines.append("")
                continue
        if in_fence:
            out_lines.append("")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def compute_errata_exempt_lines(rel_path: str, masked_lines: list[str]) -> set[int]:
    """Return 1-indexed line numbers exempt as historical errata in HB-06."""
    if rel_path not in ERRATA_EXEMPT_CAPABLE_FILES:
        return set()
    exempt: set[int] = set()
    in_errata_section = False
    errata_level = 0
    for lineno, line in enumerate(masked_lines, 1):
        hm = HEADING_RE.match(line)
        if hm:
            level = len(hm.group(1))
            title = hm.group(2)
            if ERRATA_HEADING_RE.search(title):
                in_errata_section = True
                errata_level = level
                exempt.add(lineno)
                continue
            if in_errata_section and level <= errata_level:
                in_errata_section = False
                errata_level = 0
        if in_errata_section or ERRATA_LINE_RE.search(line):
            exempt.add(lineno)
    return exempt


def extract_arxiv_ids_from_line(line: str) -> list[str]:
    """Extract normalized arXiv IDs from a single masked Markdown line."""
    found: list[tuple[int, str]] = []
    seen_spans: list[tuple[int, int]] = []

    for m in EXPLICIT_ARXIV_RE.finditer(line):
        aid = normalize_arxiv_id(m.group(1))
        found.append((m.start(1), aid))
        seen_spans.append((m.start(1), m.end(1)))

    for m in BARE_MODERN_ARXIV_RE.finditer(line):
        s, e = m.start(1), m.end(1)
        if any(s >= ss and e <= se for ss, se in seen_spans):
            continue
        aid = normalize_arxiv_id(m.group(1))
        found.append((s, aid))

    found.sort(key=lambda item: item[0])
    return [aid for _, aid in found]


def resolve_target_files(root: Path, explicit_files: list[str] | None) -> tuple[list[Path], list[str]]:
    """Resolve target Markdown files and list excluded files."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    if explicit_files:
        for raw in explicit_files:
            p = Path(raw)
            if not p.is_absolute():
                p = (root / p).resolve()
            else:
                p = p.resolve()
            if p.is_dir():
                for child in sorted(p.rglob("*.md")):
                    if child not in seen:
                        seen.add(child)
                        candidates.append(child)
            elif p.is_file():
                if p not in seen:
                    seen.add(p)
                    candidates.append(p)
            else:
                raise FileNotFoundError(f"Specified file not found: {raw}")
    else:
        for pattern in DEFAULT_SCAN_GLOBS:
            for p in sorted(root.glob(pattern)):
                rp = p.resolve()
                if rp.is_file() and rp not in seen:
                    seen.add(rp)
                    candidates.append(rp)

    included: list[Path] = []
    excluded: list[str] = []
    root_resolved = root.resolve()
    for p in candidates:
        try:
            rel = p.relative_to(root_resolved).as_posix()
        except ValueError:
            rel = p.as_posix()
        if rel in EXCLUDED_FILES or any(fnmatch(rel, pat) for pat in EXCLUDED_GLOBS):
            excluded.append(rel)
            continue
        included.append(p)
    return included, excluded


def _rel_display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_allowlist(allowlist_path: Path) -> tuple[dict[str, Any], set[str]]:
    """Load allowlist JSON and return (raw_payload, set_of_normalized_ids)."""
    if not allowlist_path.is_file():
        raise FileNotFoundError(
            f"Allowlist not found: {allowlist_path}. "
            "Run `scripts/verify_arxiv_ids.py --bootstrap` to initialize it."
        )
    data = json.loads(allowlist_path.read_text(encoding="utf-8"))
    raw_entries = data.get("verified_ids")
    if isinstance(raw_entries, dict):
        ids = {normalize_arxiv_id(str(k)) for k in raw_entries.keys() if str(k).strip()}
    elif isinstance(raw_entries, list):
        ids = {normalize_arxiv_id(str(k)) for k in raw_entries if str(k).strip()}
    else:
        raise ValueError(f"Invalid allowlist schema in {allowlist_path}: missing 'verified_ids'")
    return data, ids


def scan_files(
    root: Path,
    files: list[Path],
    combined_denylist: set[str],
    retired_acronyms: list[str],
    allowlist_ids: set[str] | None,
) -> tuple[dict[str, set[str]], list[Violation], int]:
    """Scan Markdown files for denylisted IDs, retired acronyms, and unverified IDs.

    Returns (id_to_files_map, violations, exempt_lines_total).
    """
    deny_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(combined_denylist)) + r")\b")
        if combined_denylist
        else re.compile(r"(?!)")
    )
    retired_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(retired_acronyms)) + r")\b")
        if retired_acronyms
        else re.compile(r"(?!)")
    )

    id_to_files: dict[str, set[str]] = {}
    violations: list[Violation] = []
    exempt_total = 0

    for path in files:
        rel = _rel_display(path, root)
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        masked = mask_fenced_and_pre_blocks(raw_text)
        masked_lines = masked.splitlines()
        raw_lines = raw_text.splitlines()
        exempt_lines = compute_errata_exempt_lines(rel, masked_lines)
        exempt_total += len(exempt_lines)

        for lineno, line in enumerate(masked_lines, 1):
            if not line.strip() or lineno in exempt_lines:
                continue
            snippet = raw_lines[lineno - 1].strip()[:140] if lineno <= len(raw_lines) else line.strip()[:140]

            # Tier 1A: Denylisted arXiv IDs (direct substring boundary scan).
            denied_on_line: set[str] = set()
            for dm in deny_re.finditer(line):
                bad_id = normalize_arxiv_id(dm.group(0))
                denied_on_line.add(bad_id)
                origin = (
                    "R8 historical misattributed ID"
                    if bad_id in R8_HISTORICAL_BAD_ARXIV_IDS
                    else "book_manifest.json:denylisted_arxiv_ids"
                )
                violations.append(
                    Violation(
                        kind="denylist_arxiv",
                        path=rel,
                        line=lineno,
                        token=bad_id,
                        detail=f"Blocked by {origin}",
                        snippet=snippet,
                    )
                )

            # Tier 1B: Retired acronyms.
            for rm in retired_re.finditer(line):
                violations.append(
                    Violation(
                        kind="retired_acronym",
                        path=rel,
                        line=lineno,
                        token=rm.group(0),
                        detail="Blocked by book_manifest.json:retired_acronyms",
                        snippet=snippet,
                    )
                )

            # Tier 2: Extract all arXiv IDs and enforce allowlist-first.
            for aid in extract_arxiv_ids_from_line(line):
                if aid in combined_denylist:
                    if aid not in denied_on_line:
                        violations.append(
                            Violation(
                                kind="denylist_arxiv",
                                path=rel,
                                line=lineno,
                                token=aid,
                                detail="Blocked by combined arXiv denylist",
                                snippet=snippet,
                            )
                        )
                    continue
                id_to_files.setdefault(aid, set()).add(rel)
                if allowlist_ids is not None and aid not in allowlist_ids:
                    violations.append(
                        Violation(
                            kind="unverified_arxiv",
                            path=rel,
                            line=lineno,
                            token=aid,
                            detail="Not registered in schema/arxiv_verified_allowlist.json",
                            snippet=snippet,
                        )
                    )

    return id_to_files, violations, exempt_total


def run_bootstrap(
    root: Path,
    manifest_path: Path,
    allowlist_path: Path,
    explicit_files: list[str] | None,
    as_json: bool,
) -> int:
    manifest = load_manifest(manifest_path)
    manifest_deny, combined_deny, retired = get_denylists(manifest)
    files, excluded = resolve_target_files(root, explicit_files)

    # Scan repository compliant docs without allowlist check to harvest active IDs.
    id_to_files, violations, _ = scan_files(
        root, files, combined_deny, retired, allowlist_ids=None
    )

    # Read reference_titles.json (read-only) if present to include full v2.1.0 catalog & titles.
    ref_titles: dict[str, str] = {}
    ref_path = root / "reports" / "reference_titles.json"
    if ref_path.is_file():
        raw_rt = json.loads(ref_path.read_text(encoding="utf-8"))
        if isinstance(raw_rt, dict):
            for k, v in raw_rt.items():
                nid = normalize_arxiv_id(str(k))
                if nid and nid not in combined_deny:
                    ref_titles[nid] = str(v).strip()

    # Preserve previously allowlisted legitimate entries if re-bootstrapping.
    existing_entries: dict[str, Any] = {}
    if allowlist_path.is_file():
        try:
            old_data = json.loads(allowlist_path.read_text(encoding="utf-8"))
            if isinstance(old_data.get("verified_ids"), dict):
                for k, v in old_data["verified_ids"].items():
                    nid = normalize_arxiv_id(str(k))
                    if nid and nid not in combined_deny:
                        existing_entries[nid] = v
        except (OSError, json.JSONDecodeError):
            existing_entries = {}

    doc_ids = {aid for aid in id_to_files.keys() if aid not in combined_deny}
    ref_ids = set(ref_titles.keys()) - combined_deny
    r11_r14_ids = {
        normalize_arxiv_id(aid)
        for aid in PRE_REGISTERED_R11_R14_IDS
        if normalize_arxiv_id(aid) not in combined_deny
    }
    preserved_ids = set(existing_entries.keys()) - combined_deny

    all_ids = sorted(doc_ids | ref_ids | r11_r14_ids | preserved_ids)
    # Hard guarantee: zero denylisted IDs ever enter the allowlist.
    all_ids = [aid for aid in all_ids if aid not in combined_deny]

    verified_map: dict[str, dict[str, Any]] = {}
    for aid in all_ids:
        sources: list[str] = []
        if aid in doc_ids:
            sources.append("v2.1.0_docs")
        if aid in ref_ids:
            sources.append("v2.1.0_reference_titles")
        if aid in r11_r14_ids:
            sources.append("r11_r14_2026_verified")
        if not sources and aid in preserved_ids:
            old_meta = existing_entries.get(aid)
            if isinstance(old_meta, dict) and isinstance(old_meta.get("sources"), list):
                sources.extend(str(s) for s in old_meta["sources"])
            else:
                sources.append("preserved_allowlist")

        entry: dict[str, Any] = {
            "sources": sources,
            "cited_in_docs": aid in doc_ids,
        }
        if aid in ref_titles:
            entry["title"] = ref_titles[aid]
        elif isinstance(existing_entries.get(aid), dict) and existing_entries[aid].get("title"):
            entry["title"] = str(existing_entries[aid]["title"])
        verified_map[aid] = entry

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "ssot_id": "omni-lm-arxiv-verified-allowlist",
        "policy": "ALLOWLIST_FIRST_ZERO_DENYLIST",
        "generated_by": "scripts/verify_arxiv_ids.py --bootstrap",
        "cutoff_date": str(manifest.get("edition_cutoff_date", "2026-12-25")),
        "denylist_summary": {
            "manifest_denylisted_count": len(manifest_deny),
            "r8_historical_bad_count": len(R8_HISTORICAL_BAD_ARXIV_IDS),
            "total_blocked_ids": len(combined_deny),
            "r8_historical_bad_ids": list(R8_HISTORICAL_BAD_ARXIV_IDS),
            "retired_acronyms_count": len(retired),
        },
        "stats": {
            "total_verified_ids": len(verified_map),
            "cited_in_scanned_docs": len(doc_ids),
            "from_reference_titles_catalog": len(ref_ids),
            "pre_registered_r11_r14_2026": len(r11_r14_ids),
            "scanned_markdown_files": len(files),
            "excluded_files": excluded,
        },
        "verified_ids": verified_map,
    }

    allowlist_path.parent.mkdir(parents=True, exist_ok=True)
    allowlist_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    denylist_hits = [v for v in violations if v.kind == "denylist_arxiv"]
    summary = {
        "mode": "bootstrap",
        "allowlist_path": _rel_display(allowlist_path, root),
        "total_verified_ids": len(verified_map),
        "cited_in_scanned_docs": len(doc_ids),
        "from_reference_titles_catalog": len(ref_ids),
        "pre_registered_r11_r14_2026": len(r11_r14_ids),
        "denylisted_ids_filtered": len(combined_deny),
        "denylist_leaks_detected_during_scan": len(denylist_hits),
        "scanned_files": len(files),
        "excluded_files": excluded,
    }
    if as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("=== ARXIV ALLOWLIST BOOTSTRAP (Guard N-01) ===")
        print(f"Wrote allowlist : {summary['allowlist_path']}")
        print(f"Scanned files   : {summary['scanned_files']} (excluded: {len(excluded)})")
        print(
            f"Verified IDs    : {summary['total_verified_ids']} "
            f"(docs={summary['cited_in_scanned_docs']}, "
            f"reference_titles={summary['from_reference_titles_catalog']}, "
            f"R11-R14={summary['pre_registered_r11_r14_2026']})"
        )
        print(
            f"Denylist guard  : {len(combined_deny)} blocked IDs "
            f"(21 manifest + {len(R8_HISTORICAL_BAD_ARXIV_IDS)} R8), "
            f"0 included in allowlist"
        )
        if denylist_hits:
            print(f"[WARN] {len(denylist_hits)} denylist hit(s) found in scanned docs (excluded from allowlist):")
            for v in denylist_hits[:20]:
                print(f"  - {v.path}:{v.line} -> {v.token} ({v.detail})")
    return 0


def run_check(
    root: Path,
    manifest_path: Path,
    allowlist_path: Path,
    explicit_files: list[str] | None,
    as_json: bool,
    verbose: bool,
) -> int:
    manifest = load_manifest(manifest_path)
    manifest_deny, combined_deny, retired = get_denylists(manifest)
    _, allowlist_ids = load_allowlist(allowlist_path)
    files, excluded = resolve_target_files(root, explicit_files)

    violations: list[Violation] = []

    # Self-audit: allowlist must contain zero denylisted IDs.
    poisoned = sorted(allowlist_ids & combined_deny)
    for bad_id in poisoned:
        violations.append(
            Violation(
                kind="allowlist_poison",
                path=_rel_display(allowlist_path, root),
                line=0,
                token=bad_id,
                detail="Denylisted arXiv ID present inside allowlist",
                snippet="",
            )
        )

    id_to_files, scan_violations, exempt_total = scan_files(
        root, files, combined_deny, retired, allowlist_ids=allowlist_ids
    )
    violations.extend(scan_violations)

    passed = len(violations) == 0
    by_kind: dict[str, int] = {
        "allowlist_poison": 0,
        "denylist_arxiv": 0,
        "retired_acronym": 0,
        "unverified_arxiv": 0,
    }
    for v in violations:
        by_kind[v.kind] = by_kind.get(v.kind, 0) + 1

    report = {
        "mode": "check",
        "passed": passed,
        "scanned_files": len(files),
        "excluded_files": excluded,
        "errata_exempt_lines": exempt_total,
        "allowlist_size": len(allowlist_ids),
        "unique_cited_arxiv_ids": len(id_to_files),
        "denylist_size": len(combined_deny),
        "manifest_denylist_size": len(manifest_deny),
        "r8_denylist_size": len(R8_HISTORICAL_BAD_ARXIV_IDS),
        "retired_acronyms_size": len(retired),
        "violation_counts": by_kind,
        "violations": [
            {
                "kind": v.kind,
                "path": v.path,
                "line": v.line,
                "token": v.token,
                "detail": v.detail,
                "snippet": v.snippet,
            }
            for v in violations
        ],
    }

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if passed else f"FAIL ({len(violations)} violation(s))"
        print(f"=== ARXIV ID ALLOWLIST GATEWAY (Guard N-01): {status} ===")
        print(
            f"Scanned files   : {len(files)} | Unique cited arXiv IDs: {len(id_to_files)} | "
            f"Allowlist entries: {len(allowlist_ids)}"
        )
        print(
            f"Denylist guard  : {len(combined_deny)} arXiv IDs "
            f"({len(manifest_deny)} manifest + {len(R8_HISTORICAL_BAD_ARXIV_IDS)} R8) "
            f"+ {len(retired)} retired acronyms"
        )
        if verbose:
            print(f"Excluded files  : {excluded}")
            print(f"HB-06 errata exempt lines: {exempt_total}")
        print(
            f"Violations      : denylist_arxiv={by_kind['denylist_arxiv']}, "
            f"retired_acronym={by_kind['retired_acronym']}, "
            f"unverified_arxiv={by_kind['unverified_arxiv']}, "
            f"allowlist_poison={by_kind['allowlist_poison']}"
        )
        for v in violations[:50]:
            loc = f"{v.path}:{v.line}" if v.line > 0 else v.path
            print(f"  [{v.kind}] {loc} -> {v.token} | {v.detail}")
            if v.snippet:
                print(f"      {v.snippet}")
        if len(violations) > 50:
            print(f"  ... ({len(violations) - 50} more violation(s) omitted; use --json for full list)")

    return 0 if passed else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Guard N-01: Two-tier arXiv ID gateway "
            "(Denylist Hard Block + Allowlist-First Verification)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify scanned Markdown files against denylist and verified allowlist (default).",
    )
    mode.add_argument(
        "--bootstrap",
        action="store_true",
        help=(
            "Initialize/refresh schema/arxiv_verified_allowlist.json from compliant "
            "repository docs, reference_titles.json, and pre-registered R11-R14 IDs, "
            "automatically excluding all denylisted IDs."
        ),
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional explicit Markdown file(s) or directories to scan instead of default scope.",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=DEFAULT_ALLOWLIST,
        help=f"Path to verified allowlist JSON (default: {DEFAULT_ALLOWLIST.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to book_manifest.json (default: {DEFAULT_MANIFEST.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional diagnostic details.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.bootstrap:
            return run_bootstrap(
                root=ROOT,
                manifest_path=args.manifest,
                allowlist_path=args.allowlist,
                explicit_files=args.files,
                as_json=args.json,
            )
        return run_check(
            root=ROOT,
            manifest_path=args.manifest,
            allowlist_path=args.allowlist,
            explicit_files=args.files,
            as_json=args.json,
            verbose=args.verbose,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
