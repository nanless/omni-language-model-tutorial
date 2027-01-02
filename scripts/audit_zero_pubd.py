#!/usr/bin/env python3
"""Guard N-08: Cross-Volume Zero-PUBD (No Prior-Use-Before-Definition) DAG Gate.

Pure Python stdlib, deterministic, offline, zero external dependencies.
Validates:
  1. --check-dag: Structural integrity, Kahn topological sort acyclicity, and
     monotonic chapter ordering (defined_in_v4_chapter(prereq) <= defined_in_v4_chapter(term))
     across schema/glossary_dependency_dag.json (anchored to Audit-A Ch00..Ch63).
  2. --scan-chapters <dir>: Scans Markdown chapters (including blockquotes) for bare
     usage of terms before their canonical definition chapter, skipping only fenced
     code blocks, HTML comments, references sections, and same-sentence forward-navigation
     pointers (e.g. "详见第X章" within the same sentence delimited by 。！？\n).

Usage:
    .venv/bin/python scripts/audit_zero_pubd.py --check-dag
    .venv/bin/python scripts/audit_zero_pubd.py --check-dag --scan-chapters chapters/ --audit-only
    .venv/bin/python scripts/audit_zero_pubd.py --check-dag --scan-chapters chapters/ --strict
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
DEFAULT_DAG_PATH = REPO_ROOT_DEFAULT / "schema" / "glossary_dependency_dag.json"

CHAPTER_PREFIX_RE = re.compile(r"^(?:ch)?(\d{1,2})([a-c])?[_-]", re.IGNORECASE)

# Headings that begin trailing bibliography / reference sections (excluded from PUBD)
REFERENCES_HEADING_RE = re.compile(
    r"^#{1,3}\s+(?:参考文献|延伸阅读|推荐阅读|References|Further\s+Reading|Bibliography)\b",
    re.IGNORECASE,
)

# Explicit forward-navigation / preview cues that legally reference a later chapter
FORWARD_POINTER_RE = re.compile(
    r"(?:详见|参见|见|后文|将在|留待|预埋|预告|下卷|后续)\s*(?:第\s*\d+\s*章|Ch(?:apter)?\.?\s*\d+|§\s*\d+|后文)|"
    r"第\s*\d+\s*章\s*(?:将|再|详|展开|给出|推导|定义)|"
    r"(?:后文详述|后文展开|将在后文|留待后文|留待后续)|"
    r"(?:see|defined|introduced|detailed|covered|derived|revisited|later)\s+in\s+Ch(?:apter)?\.?\s*\d+",
    re.IGNORECASE,
)

INLINE_DEF_RE = re.compile(
    r"(?:定义为|是指|（即[^）]{4,}）|\(i\.e\.|is\s+defined\s+as|measures\s+)",
    re.IGNORECASE,
)

MD_LINK_URL_RE = re.compile(r"(!?\[[^\]]*\])\([^)]*\)")
HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
HTML_TAG_RE = re.compile(r"<[^>]+>")
INLINE_PATH_CODE_RE = re.compile(r"`[^`]*(?:/|\.py|\.md|\.json|\.wav|\.ogg|\.svg|\.png)[^`]*`")
BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?:\s*>\s*)+")
SENTENCE_SPLIT_RE = re.compile(
    r"[。！？!?]+|"
    r"(?<!Ch)(?<!Fig)(?<!Sec)(?<!Vol)(?<!Eq)(?<!Tab)(?<!No)(?<!vs)(?<!e\.g)(?<!i\.e)"
    r"\.(?=\s+[A-Z\u4e00-\u9fff]|$)"
)

# Generic bare CJK words excluded from standalone matching; short ASCII acronyms
# (KL, CF, SD, BC, OA, etc.) are matched strictly via case-sensitive word boundaries.
TOO_GENERIC_TERMS: frozenset[str] = frozenset({"混叠", "回馈词"})


@dataclass(frozen=True)
class DagError:
    rule: str
    term_id: str
    message: str


@dataclass(frozen=True)
class PubdViolation:
    file: str
    line: int
    current_chapter: int
    term_id: str
    zh: str
    en: str
    defined_in_v4_chapter: int
    matched_text: str
    snippet: str


# ---------------------------------------------------------------------------
# Stage 1: DAG Integrity & Kahn Acyclicity Validation
# ---------------------------------------------------------------------------

def validate_dag(dag_data: dict[str, Any]) -> dict[str, Any]:
    """Validate schema, acyclicity (Kahn's algorithm), and monotonic chapter order."""
    errors: list[DagError] = []
    terms = dag_data.get("terms")
    if not isinstance(terms, list) or not terms:
        errors.append(DagError("dag_empty", "<root>", "DAG 'terms' must be a non-empty list."))
        return {
            "valid": False,
            "term_count": 0,
            "edge_count": 0,
            "topological_order_len": 0,
            "errors": [asdict(e) for e in errors],
        }

    by_id: dict[str, dict[str, Any]] = {}
    required_fields = ("term_id", "zh", "en", "aliases", "defined_in_v4_chapter", "prerequisites")

    for idx, item in enumerate(terms):
        if not isinstance(item, dict):
            errors.append(DagError("invalid_term_entry", f"index:{idx}", "Term entry is not a JSON object."))
            continue
        tid = str(item.get("term_id", "")).strip()
        if not tid:
            errors.append(DagError("missing_term_id", f"index:{idx}", "Term entry missing non-empty 'term_id'."))
            continue
        if tid in by_id:
            errors.append(DagError("duplicate_term_id", tid, f"Duplicate term_id '{tid}'."))
            continue
        for fld in required_fields:
            if fld not in item:
                errors.append(DagError("missing_required_field", tid, f"Missing required field '{fld}'."))
        ch = item.get("defined_in_v4_chapter")
        if not isinstance(ch, int) or isinstance(ch, bool) or not (0 <= ch <= 63):
            errors.append(
                DagError(
                    "invalid_v4_chapter",
                    tid,
                    f"defined_in_v4_chapter must be integer in [0, 63], got {ch!r}.",
                )
            )
        if not isinstance(item.get("prerequisites"), list):
            errors.append(DagError("invalid_prerequisites", tid, "'prerequisites' must be a list."))
        if not isinstance(item.get("aliases"), list):
            errors.append(DagError("invalid_aliases", tid, "'aliases' must be a list."))
        by_id[tid] = item

    # Build adjacency graph: prereq -> term
    adj: dict[str, list[str]] = {tid: [] for tid in by_id}
    indeg: dict[str, int] = {tid: 0 for tid in by_id}
    edge_count = 0

    for tid, item in by_id.items():
        prereqs = item.get("prerequisites", [])
        if not isinstance(prereqs, list):
            continue
        cur_ch = item.get("defined_in_v4_chapter")
        seen_p: set[str] = set()
        for p in prereqs:
            pid = str(p)
            if pid == tid:
                errors.append(DagError("self_cycle", tid, f"Term '{tid}' lists itself as a prerequisite."))
                continue
            if pid not in by_id:
                errors.append(
                    DagError("unknown_prerequisite", tid, f"Prerequisite '{pid}' does not exist in DAG.")
                )
                continue
            if pid in seen_p:
                continue
            seen_p.add(pid)
            adj[pid].append(tid)
            indeg[tid] += 1
            edge_count += 1

            p_ch = by_id[pid].get("defined_in_v4_chapter")
            if isinstance(p_ch, int) and isinstance(cur_ch, int) and p_ch > cur_ch:
                errors.append(
                    DagError(
                        "inverted_chapter_dependency",
                        tid,
                        f"Prerequisite '{pid}' (Ch{p_ch:02d}) is defined AFTER '{tid}' (Ch{cur_ch:02d}).",
                    )
                )

    # Kahn's topological sort for strict acyclicity check
    queue = deque(sorted(tid for tid, deg in indeg.items() if deg == 0))
    topo_order: list[str] = []
    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo_order) != len(by_id):
        cycle_nodes = sorted(tid for tid, deg in indeg.items() if deg > 0)
        errors.append(
            DagError(
                "cycle_detected",
                ",".join(cycle_nodes[:10]),
                f"Cycle detected in glossary DAG involving {len(cycle_nodes)} term(s): {cycle_nodes[:10]}",
            )
        )

    return {
        "valid": len(errors) == 0,
        "term_count": len(by_id),
        "edge_count": edge_count,
        "topological_order_len": len(topo_order),
        "errors": [asdict(e) for e in errors],
    }


# ---------------------------------------------------------------------------
# Stage 2: Term Matcher Compilation & Chapter Scanner
# ---------------------------------------------------------------------------

def _is_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _compile_term_patterns(terms: list[dict[str, Any]]) -> list[tuple[dict[str, Any], re.Pattern[str]]]:
    compiled: list[tuple[dict[str, Any], re.Pattern[str]]] = []
    for term in terms:
        candidates: list[str] = []
        zh = str(term.get("zh", "")).strip()
        en = str(term.get("en", "")).strip()
        if zh and zh not in TOO_GENERIC_TERMS and len(zh) >= 2:
            candidates.append(zh)
        if en and en not in TOO_GENERIC_TERMS:
            # Strip trailing parenthetical abbreviation for clean matching
            en_clean = re.sub(r"\s*\([^)]*\)\s*$", "", en).strip()
            if en_clean and en_clean not in TOO_GENERIC_TERMS and len(en_clean) >= 2:
                candidates.append(en_clean)
        for alias in term.get("aliases", []):
            a = str(alias).strip()
            if not a or a in TOO_GENERIC_TERMS:
                continue
            if _is_cjk(a) and len(a) < 2:
                continue
            candidates.append(a)

        # Deduplicate longest-first
        unique_cands = sorted(set(candidates), key=len, reverse=True)
        if not unique_cands:
            continue

        parts: list[str] = []
        for cand in unique_cands:
            esc = re.escape(cand)
            if _is_cjk(cand):
                parts.append(esc)
            else:
                parts.append(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
        # Strictly case-sensitive compilation (no re.IGNORECASE)
        rx = re.compile("|".join(parts))
        compiled.append((term, rx))
    return compiled


def parse_chapter_number(filename: str) -> int | None:
    """Extract chapter number (0..63) from chapter filename; skip appendices > 63."""
    m = CHAPTER_PREFIX_RE.match(filename)
    if not m:
        return None
    num = int(m.group(1))
    if 0 <= num <= 63:
        return num
    return None


def _strip_multiline_html_comments(text: str) -> str:
    """Replace HTML comments (single- or multi-line) while preserving line numbers."""
    return HTML_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _strip_non_prose_inline(line: str) -> str:
    cleaned = BLOCKQUOTE_PREFIX_RE.sub("", line)
    cleaned = MD_LINK_URL_RE.sub(r"\1", cleaned)
    cleaned = INLINE_PATH_CODE_RE.sub(" ", cleaned)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    return cleaned


def _split_sentences(line: str) -> list[str]:
    """Split a prose line into sentences delimited by 。！？ (and English sentence ends)."""
    return [seg.strip() for seg in SENTENCE_SPLIT_RE.split(line) if seg.strip()]


def scan_chapter_text(
    text: str,
    *,
    chapter_num: int,
    rel_file: str,
    compiled_terms: list[tuple[dict[str, Any], re.Pattern[str]]],
) -> tuple[list[PubdViolation], int]:
    """Scan a single chapter's Markdown prose (including blockquotes) for PUBD violations."""
    violations: list[PubdViolation] = []
    seen_term_ids: set[str] = set()
    total_hits = 0

    in_code_fence = False
    fence_char = ""
    in_references = False

    # Pre-filter terms defined strictly AFTER this chapter
    later_terms = [
        (term, rx)
        for term, rx in compiled_terms
        if isinstance(term.get("defined_in_v4_chapter"), int)
        and chapter_num < term["defined_in_v4_chapter"]
        and chapter_num not in (term.get("intuition_preview_chapters") or [])
    ]
    if not later_terms:
        return violations, 0

    clean_text = _strip_multiline_html_comments(text)

    for lineno, raw_line in enumerate(clean_text.splitlines(), 1):
        stripped = raw_line.strip()

        # Skip fenced code blocks
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ch = stripped[0]
            if not in_code_fence:
                in_code_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_code_fence = False
                fence_char = ""
            continue
        if in_code_fence:
            continue

        # Stop scanning once References / Further Reading section begins
        if REFERENCES_HEADING_RE.match(stripped):
            in_references = True
            continue
        if in_references:
            continue

        # Skip empty lines or Markdown thematic breaks
        if not stripped or stripped in {"---", "***", "___"}:
            continue

        prose = _strip_non_prose_inline(raw_line)
        if not prose.strip():
            continue

        sentences = _split_sentences(prose)
        if not sentences:
            continue

        for term, rx in later_terms:
            for sent in sentences:
                m = rx.search(sent)
                if not m:
                    continue

                # Forward-navigation exemption is strictly confined to the SAME sentence
                if FORWARD_POINTER_RE.search(sent):
                    continue

                # Allow same-sentence inline operational definition for permitted metric terms
                if term.get("allow_inline_operational_def") and INLINE_DEF_RE.search(sent):
                    continue

                total_hits += 1
                tid = term["term_id"]
                if tid in seen_term_ids:
                    continue
                seen_term_ids.add(tid)
                snippet = sent[max(0, m.start() - 25) : min(len(sent), m.end() + 35)].strip()
                violations.append(
                    PubdViolation(
                        file=rel_file,
                        line=lineno,
                        current_chapter=chapter_num,
                        term_id=tid,
                        zh=str(term["zh"]),
                        en=str(term["en"]),
                        defined_in_v4_chapter=int(term["defined_in_v4_chapter"]),
                        matched_text=m.group(0),
                        snippet=snippet,
                    )
                )

    return violations, total_hits


def scan_chapters_directory(
    chapters_dir: Path,
    dag_data: dict[str, Any],
) -> dict[str, Any]:
    terms = dag_data.get("terms", [])
    compiled_terms = _compile_term_patterns(terms)
    all_violations: list[PubdViolation] = []
    files_scanned = 0
    total_hits = 0

    for md in sorted(chapters_dir.glob("*.md")):
        ch_num = parse_chapter_number(md.name)
        if ch_num is None:
            continue
        files_scanned += 1
        rel = f"{chapters_dir.name}/{md.name}"
        text = md.read_text(encoding="utf-8", errors="replace")
        v_list, hits = scan_chapter_text(
            text,
            chapter_num=ch_num,
            rel_file=rel,
            compiled_terms=compiled_terms,
        )
        all_violations.extend(v_list)
        total_hits += hits

    return {
        "chapters_dir": str(chapters_dir),
        "files_scanned": files_scanned,
        "unique_pubd_violations": len(all_violations),
        "total_pubd_hits": total_hits,
        "violations": [asdict(v) for v in all_violations],
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Guard N-08: Cross-volume Zero-PUBD glossary dependency DAG validator & chapter scanner."
    )
    parser.add_argument(
        "--dag",
        type=Path,
        default=DEFAULT_DAG_PATH,
        help="Path to glossary_dependency_dag.json.",
    )
    parser.add_argument(
        "--check-dag",
        action="store_true",
        help="Validate DAG acyclicity (Kahn topological sort) and monotonic chapter ordering.",
    )
    parser.add_argument(
        "--scan-chapters",
        type=Path,
        default=None,
        help="Directory containing numbered chapter Markdown files to scan for PUBD violations.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--audit-only",
        action="store_true",
        help="Report chapter PUBD violations without exiting non-zero (DAG structural errors still fail).",
    )
    mode_group.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on any DAG error or PUBD violation.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    if not args.check_dag and args.scan_chapters is None:
        args.check_dag = True

    if not args.dag.is_file():
        print(f"[N-08 ERROR] DAG file not found: {args.dag}", file=sys.stderr)
        return 2

    dag_data = json.loads(args.dag.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "guard": "N-08",
        "name": "audit_zero_pubd",
        "dag_path": str(args.dag),
        "mode": "audit-only" if args.audit_only else "strict",
    }

    dag_ok = True
    if args.check_dag:
        dag_res = validate_dag(dag_data)
        report["dag_check"] = dag_res
        dag_ok = bool(dag_res["valid"])

    scan_ok = True
    if args.scan_chapters is not None:
        if not args.scan_chapters.is_dir():
            print(f"[N-08 ERROR] Chapters directory not found: {args.scan_chapters}", file=sys.stderr)
            return 2
        scan_res = scan_chapters_directory(args.scan_chapters, dag_data)
        report["chapter_scan"] = scan_res
        scan_ok = scan_res["unique_pubd_violations"] == 0

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        if "dag_check" in report:
            dc = report["dag_check"]
            st = "PASS" if dc["valid"] else "FAIL"
            print(
                f"[N-08 DAG {st}] terms={dc['term_count']} edges={dc['edge_count']} "
                f"topo_len={dc['topological_order_len']} errors={len(dc['errors'])}"
            )
            for err in dc["errors"][:20]:
                print(f"  [DAG-FAIL][{err['rule']}] {err['term_id']}: {err['message']}")
        if "chapter_scan" in report:
            cs = report["chapter_scan"]
            st = "PASS" if cs["unique_pubd_violations"] == 0 else ("AUDIT-REPORT" if args.audit_only else "FAIL")
            print(
                f"[N-08 SCAN {st}] dir={cs['chapters_dir']} files={cs['files_scanned']} "
                f"unique_pubd={cs['unique_pubd_violations']} total_hits={cs['total_pubd_hits']}"
            )
            for v in cs["violations"][:30]:
                print(
                    f"  [PUBD-FAIL] {v['file']}:{v['line']} (Ch{v['current_chapter']:02d}) "
                    f"term '{v['matched_text']}' ({v['term_id']} {v['zh']}) defined in Ch{v['defined_in_v4_chapter']:02d}"
                )
            if len(cs["violations"]) > 30:
                print(f"  ... ({len(cs['violations']) - 30} more violations; run with --json for full list)")

    if not dag_ok:
        return 1
    if args.audit_only:
        return 0
    return 0 if scan_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
