#!/usr/bin/env python3
"""Native-English prose readability & hygiene linter for Omni LM tutorial chapters.

Checks English chapter Markdown files for:
  - CJK character leaks (exempting the standard top bilingual language switcher)
  - Chinese/CJK circled numerals (①–⑩)
  - Fullwidth CJK punctuation (，。；：！？（）【】《》「」『』、～)
  - Mechanical boilerplate / Chinglish literal translations blacklist
  - Floating-point machine-zero artifacts (e-13..e-19, 10^{-13..-19}) in prose/tables
    excluding fenced code blocks
  - Overly long sentences (>= 60 words by default)
  - Per-chapter Callout (blockquote) density and 4-column symbol table counts

Usage:
    python scripts/prose_lint_en.py --files chapters_en/*.md
    python scripts/prose_lint_en.py --files chapters_en/01_problem-definition.md --strict
    python scripts/prose_lint_en.py --files chapters_en/*.md --json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MAX_SENTENCE_WORDS = 60
DEFAULT_MAX_CALLOUTS = 25
DEFAULT_MAX_FOUR_COL_SYMBOL_TABLES = 6

# Standard top bilingual switcher line in chapters_en/*.md
LANGBAR_EXEMPT_RE = re.compile(
    r"^\s*🌐\s*\[简体中文\]\([^)]+\)\s*[｜|]\s*\*\*English\*\*\s*$"
)

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
CIRCLED_NUM_RE = re.compile(r"[\u2460-\u2469]")  # ①–⑩
FULLWIDTH_PUNCT_RE = re.compile(
    r"[\u3001\u3002\u3008-\u3011\u3014-\u301b\uff01\uff08\uff09\uff0c\uff1a\uff1b\uff1f\uff5e]"
)

MECHANICAL_BOILERPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "30-Second Calculation/Check",
        re.compile(
            r"\b30-Second\s+(?:Hand|Plug-In|Numerical|Worked)\s+(?:Calculation|Check)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Three Questions to Read Fig",
        re.compile(r"\bThree\s+Questions\s+to\s+Read\s+Fig(?:ure)?\b", re.IGNORECASE),
    ),
    (
        "sole primary home",
        re.compile(r"\bsole\s+primary\s+home\b", re.IGNORECASE),
    ),
    (
        "Six Gauntlet Gates",
        re.compile(r"\bSix\s+Gauntlet\s+Gates\b", re.IGNORECASE),
    ),
    (
        "curved marginal road",
        re.compile(r"\bcurved\s+marginal\s+road\b", re.IGNORECASE),
    ),
)

# Machine-zero artifacts in prose/tables (outside fenced code blocks)
MACHINE_ZERO_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\d+(?:\.\d+)?\s*(?:[×x*]|\s*\\times\s*)?)?"
    r"(?:[eE]-1[3-9]|10\^\{?-1[3-9]\}?)(?![0-9])"
)

FENCED_CODE_RE = re.compile(
    r"(?P<fence>^[ \t]*(?:`{3,}|~{3,}))[^\n]*\n(?P<code>.*?)(?<=\n)[ \t]*(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
HTML_PRE_RE = re.compile(r"<pre\b[^>]*>.*?</pre>", re.IGNORECASE | re.DOTALL)
DISPLAY_MATH_RE = re.compile(r"^\s*\$\$.*?^\s*\$\$\s*$", re.MULTILINE | re.DOTALL)
INLINE_MATH_OR_CODE_RE = re.compile(
    r"(?<!\\)\$\$?[^$\n]+?(?<!\\)\$\$?|(`+)(?!`)(.*?)(?<!`)\1(?!`)"
)
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
URL_RE = re.compile(r"https?://[^\s<>)\]]+")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
REF_HEADING_RE = re.compile(
    r"(?:Further Reading|Primary References|Bibliography|\bReferences\s*$)",
    re.IGNORECASE,
)
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
SYMBOL_COL_HEADER_RE = re.compile(
    r"^(?:symbols?|notations?|var(?:iable)?s?|param(?:eter)?s?|quantity)$",
    re.IGNORECASE,
)

ABBR_RE = re.compile(
    r"\b(?:e\.g\.|i\.e\.|et al\.|Fig\.|Figs\.|Eq\.|Eqs\.|Ref\.|Refs\.|"
    r"Sec\.|Secs\.|Ch\.|App\.|Tab\.|No\.|Dr\.|Mr\.|Ms\.|Prof\.|vs\.|cf\.|approx\.)",
    re.IGNORECASE,
)
DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


@dataclass
class Finding:
    path: str
    line: int
    rule: str
    severity: str  # "error" | "warning"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "rule": self.rule,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass
class FileLintReport:
    path: str
    word_count: int = 0
    callout_count: int = 0
    callout_per_10k_words: float = 0.0
    four_col_symbol_table_count: int = 0
    long_sentence_count: int = 0
    max_sentence_words: int = 0
    where_fragment_count: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def counts_by_rule(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for f in self.findings:
            counts[f.rule] = counts.get(f.rule, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "word_count": self.word_count,
            "callout_count": self.callout_count,
            "callout_per_10k_words": self.callout_per_10k_words,
            "four_col_symbol_table_count": self.four_col_symbol_table_count,
            "long_sentence_count": self.long_sentence_count,
            "max_sentence_words": self.max_sentence_words,
            "where_fragment_count": self.where_fragment_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "counts_by_rule": self.counts_by_rule(),
            "findings": [f.to_dict() for f in self.findings],
        }


def _compact(text: str, limit: int = 84) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _mask_preserving_newlines(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        text,
    )


def mask_code_blocks(text: str) -> str:
    """Replace fenced code blocks and <pre> blocks with spaces, preserving line numbers."""
    masked = _mask_preserving_newlines(text, FENCED_CODE_RE)
    masked = _mask_preserving_newlines(masked, HTML_PRE_RE)
    return masked


def mask_reference_sections(text: str) -> str:
    """Mask trailing reference/bibliography sections while preserving line numbers."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    ref_level: int | None = None
    for line in lines:
        stripped = line.rstrip("\r\n")
        m = HEADING_RE.match(stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            if ref_level is not None and level <= ref_level:
                ref_level = None
            if ref_level is None and REF_HEADING_RE.search(title):
                ref_level = level
        if ref_level is not None:
            ending = line[len(stripped) :]
            out.append(" " * len(stripped) + ending)
        else:
            out.append(line)
    return "".join(out)


def _split_table_cells(line: str) -> list[str]:
    s = line.strip()
    if not s.startswith("|") or not s.endswith("|"):
        return []
    parts = re.split(r"(?<!\\)\|", s[1:-1])
    return [p.replace("\\|", "|").strip() for p in parts]


def _clean_header_cell(cell: str) -> str:
    s = re.sub(r"[*_`]", "", cell).strip()
    return s


def _count_callouts_and_four_col_symbol_tables(
    masked_lines: list[str],
) -> tuple[int, list[int]]:
    """Return (callout_count, list_of_4col_symbol_table_start_lines)."""
    callout_count = 0
    in_callout = False
    four_col_lines: list[int] = []

    n = len(masked_lines)
    for idx, line in enumerate(masked_lines):
        stripped = line.strip()
        is_bq = stripped.startswith(">")
        if is_bq and not in_callout:
            callout_count += 1
            in_callout = True
        elif not is_bq:
            in_callout = False

        if (
            idx + 1 < n
            and stripped.startswith("|")
            and stripped.endswith("|")
            and TABLE_SEP_RE.match(masked_lines[idx + 1])
        ):
            cells = _split_table_cells(stripped)
            if len(cells) == 4 and SYMBOL_COL_HEADER_RE.match(_clean_header_cell(cells[0])):
                four_col_lines.append(idx + 1)

    return callout_count, four_col_lines


def _iter_prose_sentences(masked_no_refs: str) -> list[tuple[int, str, int]]:
    """Extract prose sentences with (line_no, sentence_text, word_count)."""
    no_disp = _mask_preserving_newlines(masked_no_refs, DISPLAY_MATH_RE)
    lines = no_disp.splitlines()
    results: list[tuple[int, str, int]] = []

    para_buf: list[str] = []
    para_start = 1

    def flush() -> None:
        if not para_buf:
            return
        raw = " ".join(para_buf)
        # Replace markdown links with label text, remove raw URLs and HTML tags
        cleaned = MD_LINK_RE.sub(r"\1", raw)
        cleaned = URL_RE.sub(" ", cleaned)
        cleaned = HTML_TAG_RE.sub(" ", cleaned)
        # Replace inline math/code spans with a single token so symbols don't inflate words
        norm = INLINE_MATH_OR_CODE_RE.sub(" TOKEN ", cleaned)
        # Protect abbreviations and decimals before splitting sentences
        protected = ABBR_RE.sub("ABBR", norm)
        protected = DECIMAL_RE.sub("_", protected)
        # Split on sentence-ending punctuation followed by whitespace or end
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(])|(?<=[.!?])\s*$", protected):
            s = sent.strip()
            if not s:
                continue
            words = WORD_RE.findall(s)
            if words:
                results.append((para_start, s, len(words)))
        para_buf.clear()

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        # Strip leading blockquote marker '>' so callout prose is also checked for long sentences
        if stripped.startswith(">"):
            stripped = stripped.lstrip(">").strip()
            if not stripped:
                flush()
                continue
        # Skip structural non-prose lines
        if re.match(
            r"^(?:#{1,6}\s|\||[-*+]\s|\d+[.)]\s|---+$|\*\*\*+$|___+$|<|!\[|🌐|\$\$)",
            stripped,
        ):
            flush()
            continue
        if not para_buf:
            para_start = idx
        para_buf.append(stripped)
    flush()
    return results


QUOTED_SPAN_RE = re.compile(r'"[^"\n]*"|“[^”\n]*”')
WHERE_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(])|(?<=[.!?])\s*$")
WHERE_START_RE = re.compile(r"^Where\s+\S")


def check_where_sentence_fragments(text: str) -> list[tuple[int, str]]:
    """Detect standalone prose sentence fragments starting with capitalized `Where ...`.

    Excludes fenced/<pre> code blocks, display math (`$$...$$`), reference sections,
    Markdown tables, headings, HTML/image/langbar lines, inline code, and verbatim
    quoted strings. Interrogative sentences ending in `?` (e.g., `Where is ...?`)
    are permitted.
    """
    masked = mask_reference_sections(mask_code_blocks(text))
    masked = _mask_preserving_newlines(masked, DISPLAY_MATH_RE)
    hits: list[tuple[int, str]] = []

    for line_no, raw_line in enumerate(masked.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or LANGBAR_EXEMPT_RE.match(stripped):
            continue
        # Strip leading blockquote markers; skip empty blockquote lines
        if stripped.startswith(">"):
            stripped = re.sub(r"^(?:>\s*)+", "", stripped).strip()
            if not stripped:
                continue
        # Skip structural non-prose lines (headings, tables, rules, HTML tags, images, math fences)
        if re.match(
            r"^(?:#{1,6}\s|\||---+$|\*\*\*+$|___+$|<|!\[|🌐|\$\$)",
            stripped,
        ) or TABLE_SEP_RE.match(stripped):
            continue
        # Strip bullet/numbered list prefix so list-item prose is still checked
        prose = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", stripped)
        # Skip whole-line verbatim quotes
        if re.fullmatch(r'["“].*["”]', prose):
            continue
        # Mask verbatim quoted spans and inline math/code so decimals/quotes don't confuse sentence splitting
        scan = QUOTED_SPAN_RE.sub(" QUOTE ", prose)
        scan = MD_LINK_RE.sub(r"\1", scan)
        scan = URL_RE.sub(" ", scan)
        scan = HTML_TAG_RE.sub(" ", scan)
        scan = INLINE_MATH_OR_CODE_RE.sub(" TOKEN ", scan)
        scan = ABBR_RE.sub("ABBR", scan)
        scan = DECIMAL_RE.sub("_", scan)

        for sent in WHERE_SENT_SPLIT_RE.split(scan):
            s = sent.strip()
            if not s or not WHERE_START_RE.match(s):
                continue
            # Allow genuine interrogative sentences ending with '?'
            if s.endswith("?"):
                continue
            hits.append((line_no, _compact(prose)))
            break

    return hits


def lint_english_text(
    text: str,
    display_path: str,
    *,
    max_sentence_words: int = DEFAULT_MAX_SENTENCE_WORDS,
    max_callouts: int = DEFAULT_MAX_CALLOUTS,
    max_four_col_symbol_tables: int = DEFAULT_MAX_FOUR_COL_SYMBOL_TABLES,
    strict_fragments: bool = True,
) -> FileLintReport:
    report = FileLintReport(path=display_path)
    raw_lines = text.splitlines()
    masked_code = mask_code_blocks(text)
    masked_lines = masked_code.splitlines()

    # Word count over prose/tables (excluding fenced code)
    report.word_count = len(WORD_RE.findall(masked_code))

    # Line-by-line scans
    for line_no, (raw_line, code_free_line) in enumerate(zip(raw_lines, masked_lines), 1):
        # 1. CJK leaks (exempt standard bilingual language bar)
        if not LANGBAR_EXEMPT_RE.match(raw_line):
            m_cjk = CJK_RE.search(raw_line)
            if m_cjk:
                report.findings.append(
                    Finding(
                        display_path,
                        line_no,
                        "cjk_leak",
                        "error",
                        f"CJK character {m_cjk.group(0)!r}: {_compact(raw_line)}",
                    )
                )

        # 2. Circled numbers ①–⑩
        m_circ = CIRCLED_NUM_RE.search(raw_line)
        if m_circ:
            report.findings.append(
                Finding(
                    display_path,
                    line_no,
                    "circled_num",
                    "error",
                    f"Circled numeral {m_circ.group(0)!r}: {_compact(raw_line)}",
                )
            )

        # 3. Fullwidth CJK punctuation (outside fenced code)
        if not LANGBAR_EXEMPT_RE.match(raw_line):
            m_fw = FULLWIDTH_PUNCT_RE.search(code_free_line)
            if m_fw:
                report.findings.append(
                    Finding(
                        display_path,
                        line_no,
                        "fullwidth_punct",
                        "error",
                        f"Fullwidth punctuation {m_fw.group(0)!r}: {_compact(raw_line)}",
                    )
                )

        # 4. Mechanical boilerplate blacklist (outside fenced code)
        for label, pat in MECHANICAL_BOILERPLATE_PATTERNS:
            for m_bp in pat.finditer(code_free_line):
                report.findings.append(
                    Finding(
                        display_path,
                        line_no,
                        "mechanical_boilerplate",
                        "error",
                        f"Blacklisted phrase ({label}): {m_bp.group(0)!r}",
                    )
                )

        # 5. Machine-zero artifacts in prose/tables (excluding fenced code blocks)
        for m_mz in MACHINE_ZERO_RE.finditer(code_free_line):
            report.findings.append(
                Finding(
                    display_path,
                    line_no,
                    "machine_zero",
                    "error",
                    f"Floating-point machine zero {m_mz.group(0)!r}: {_compact(raw_line)}",
                )
            )

    # 6. Sentences >= max_sentence_words
    masked_no_refs = mask_reference_sections(masked_code)
    for line_no, sent_text, wc in _iter_prose_sentences(masked_no_refs):
        if wc > report.max_sentence_words:
            report.max_sentence_words = wc
        if wc >= max_sentence_words:
            report.long_sentence_count += 1
            report.findings.append(
                Finding(
                    display_path,
                    line_no,
                    "long_sentence",
                    "error",
                    f"{wc} words (>= {max_sentence_words}): {_compact(sent_text)}",
                )
            )

    # 7 & 8. Callout density and 4-column symbol tables
    callout_count, four_col_lines = _count_callouts_and_four_col_symbol_tables(masked_lines)
    report.callout_count = callout_count
    report.callout_per_10k_words = (
        round(10000.0 * callout_count / report.word_count, 2) if report.word_count > 0 else 0.0
    )
    report.four_col_symbol_table_count = len(four_col_lines)

    if callout_count > max_callouts:
        report.findings.append(
            Finding(
                display_path,
                1,
                "callout_density",
                "warning",
                f"{callout_count} callout blocks ({report.callout_per_10k_words}/10k words) exceeds budget {max_callouts}",
            )
        )

    if len(four_col_lines) > max_four_col_symbol_tables:
        report.findings.append(
            Finding(
                display_path,
                four_col_lines[0],
                "four_col_symbol_table",
                "warning",
                f"{len(four_col_lines)} four-column symbol tables exceeds budget {max_four_col_symbol_tables}",
            )
        )

    # 9. Standalone `Where ...` sentence fragments (enforced as hard errors when --strict-fragments is set)
    where_frags = check_where_sentence_fragments(text)
    report.where_fragment_count = len(where_frags)
    if strict_fragments:
        for line_no, snippet in where_frags:
            report.findings.append(
                Finding(
                    display_path,
                    line_no,
                    "where_fragment",
                    "error",
                    f"Standalone 'Where ...' sentence fragment: {snippet}",
                )
            )

    return report


def lint_file(
    path: Path,
    *,
    max_sentence_words: int = DEFAULT_MAX_SENTENCE_WORDS,
    max_callouts: int = DEFAULT_MAX_CALLOUTS,
    max_four_col_symbol_tables: int = DEFAULT_MAX_FOUR_COL_SYMBOL_TABLES,
    strict_fragments: bool = True,
) -> FileLintReport:
    try:
        display = str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        display = str(path)
    return lint_english_text(
        path.read_text(encoding="utf-8"),
        display,
        max_sentence_words=max_sentence_words,
        max_callouts=max_callouts,
        max_four_col_symbol_tables=max_four_col_symbol_tables,
        strict_fragments=strict_fragments,
    )


def _is_english_suffixed_md(path: Path) -> bool:
    stem_u = path.stem.upper()
    return stem_u.endswith("_EN") or path.name.lower().endswith(".en.md")


def _expand_files(raw_paths: list[str] | None, *, all_en: bool = False) -> list[Path]:
    if not raw_paths:
        if all_en:
            raw_paths = [
                "chapters_en",
                "exercises_en",
                "codes/chapters/ch00/research_en",
                "ecosystem/*_EN.md",
                "docs/extensions/*_EN.md",
            ]
        else:
            en_dir = ROOT / "chapters_en"
            return [p for p in sorted(en_dir.glob("*.md")) if not p.name.startswith("._")] if en_dir.is_dir() else []

    files: list[Path] = []
    seen: set[Path] = set()

    def _add_file(candidate: Path) -> None:
        if candidate.name.startswith("._"):
            return
        rp = candidate.resolve()
        if rp not in seen:
            seen.add(rp)
            files.append(candidate)

    for item in raw_paths:
        if any(ch in item for ch in ("*", "?", "[")):
            matches = sorted(Path.cwd().glob(item))
            if not matches:
                matches = sorted(ROOT.glob(item))
            for m in matches:
                if m.is_file():
                    _add_file(m)
            continue

        p = Path(item)
        if not p.is_absolute():
            cand = Path.cwd() / p
            if cand.exists():
                p = cand
            elif (ROOT / p).exists():
                p = ROOT / p
            elif item.rstrip("/") == "research_en" and (ROOT / "codes/chapters/ch00/research_en").is_dir():
                p = ROOT / "codes/chapters/ch00/research_en"
            else:
                p = ROOT / p

        if p.is_dir():
            children = [c for c in sorted(p.glob("*.md")) if not c.name.startswith("._")]
            if not p.name.endswith("_en"):
                en_children = [c for c in children if _is_english_suffixed_md(c)]
                if en_children and len(en_children) < len(children):
                    children = en_children
            for child in children:
                _add_file(child)
        else:
            _add_file(p)
    return files


def summarize_reports(reports: list[FileLintReport]) -> dict[str, Any]:
    rule_totals: dict[str, int] = {}
    for rep in reports:
        for rule, cnt in rep.counts_by_rule().items():
            rule_totals[rule] = rule_totals.get(rule, 0) + cnt
    return {
        "files_checked": len(reports),
        "total_words": sum(r.word_count for r in reports),
        "total_errors": sum(r.error_count for r in reports),
        "total_warnings": sum(r.warning_count for r in reports),
        "total_callouts": sum(r.callout_count for r in reports),
        "total_four_col_symbol_tables": sum(r.four_col_symbol_table_count for r in reports),
        "total_long_sentences": sum(r.long_sentence_count for r in reports),
        "total_where_fragments": sum(r.where_fragment_count for r in reports),
        "counts_by_rule": dict(sorted(rule_totals.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Native-English prose readability & hygiene linter for Omni LM chapters."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        help=(
            "Markdown files, directories, or glob patterns to lint "
            "(supports chapters_en/, exercises_en/, research_en/, ecosystem/*_EN.md, docs/extensions/*_EN.md; "
            "default: chapters_en/*.md)."
        ),
    )
    parser.add_argument(
        "--all-en",
        action="store_true",
        help="Lint all English tutorial docs (chapters_en, exercises_en, research_en, ecosystem/*_EN.md, docs/extensions/*_EN.md).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any error-severity finding is detected.",
    )
    parser.add_argument(
        "--strict-budget",
        action="store_true",
        help="With --strict, also fail on callout density or 4-col symbol table budget warnings.",
    )
    parser.add_argument(
        "--strict-fragments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail with hard errors on standalone 'Where ...' sentence fragments in prose (default: enabled; pass --no-strict-fragments to audit only).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON report.",
    )
    parser.add_argument(
        "--max-sentence-words",
        type=int,
        default=DEFAULT_MAX_SENTENCE_WORDS,
        help=f"Flag prose sentences with >= N words (default: {DEFAULT_MAX_SENTENCE_WORDS}).",
    )
    parser.add_argument(
        "--max-callouts",
        type=int,
        default=DEFAULT_MAX_CALLOUTS,
        help=f"Per-chapter callout warning budget (default: {DEFAULT_MAX_CALLOUTS}).",
    )
    parser.add_argument(
        "--max-four-col-symbol-tables",
        type=int,
        default=DEFAULT_MAX_FOUR_COL_SYMBOL_TABLES,
        help=f"Per-chapter 4-col symbol table warning budget (default: {DEFAULT_MAX_FOUR_COL_SYMBOL_TABLES}).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every individual finding in text mode.",
    )
    args = parser.parse_args(argv)

    targets = _expand_files(args.files, all_en=args.all_en)
    if not targets:
        print("prose_lint_en: no target Markdown files found.", file=sys.stderr)
        return 2
    for t in targets:
        if not t.is_file():
            print(f"prose_lint_en: file not found: {t}", file=sys.stderr)
            return 2

    reports = [
        lint_file(
            t,
            max_sentence_words=args.max_sentence_words,
            max_callouts=args.max_callouts,
            max_four_col_symbol_tables=args.max_four_col_symbol_tables,
            strict_fragments=args.strict_fragments,
        )
        for t in targets
    ]
    summary = summarize_reports(reports)

    if args.as_json:
        payload = {"summary": summary, "files": [r.to_dict() for r in reports]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"prose_lint_en: checked {summary['files_checked']} file(s) | "
            f"errors={summary['total_errors']} | warnings={summary['total_warnings']} | "
            f"callouts={summary['total_callouts']} | 4col_sym_tables={summary['total_four_col_symbol_tables']} | "
            f"where_fragments={summary['total_where_fragments']}"
        )
        if summary["counts_by_rule"]:
            parts = [f"{k}={v}" for k, v in summary["counts_by_rule"].items()]
            print("  by rule: " + ", ".join(parts))
        for r in reports:
            if r.findings or args.verbose:
                c = r.counts_by_rule()
                rule_str = ", ".join(f"{k}:{v}" for k, v in sorted(c.items())) or "clean"
                print(
                    f"  - {r.path}: err={r.error_count} warn={r.warning_count} "
                    f"callouts={r.callout_count}({r.callout_per_10k_words}/10k) "
                    f"4col_sym={r.four_col_symbol_table_count} [{rule_str}]"
                )
                if args.verbose:
                    for f in r.findings:
                        print(f"      L{f.line} [{f.severity}:{f.rule}] {f.detail}")

    if args.strict_fragments and summary["total_where_fragments"] > 0:
        return 1
    if args.strict:
        if summary["total_errors"] > 0:
            return 1
        if args.strict_budget and summary["total_warnings"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
