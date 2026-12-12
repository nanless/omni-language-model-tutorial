#!/usr/bin/env python3
"""Read-only editorial, anti-hallucination & anti-bloat style linter for Omni LM tutorial chapters.

Usage (from repository root):
    .venv/bin/python scripts/style_lint.py
    .venv/bin/python scripts/style_lint.py --strict
    .venv/bin/python scripts/style_lint.py --verbose chapters/00_overview.md
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import code_block_ranges, math_punctuation_issues
from scripts.manifest_utils import load_manifest

URL_RE = re.compile(r"https?://[^\s)>\]\"'`]+")
RAW_GIT_SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")
AUTO_HASH_LINK_RE = re.compile(r"#sec-u-[0-9a-f]+")
RAW_PY_MATRIX_RE = re.compile(r"\[\[\s*-?\d")
LAYER3_HARNESS_RE = re.compile(r"\bPCG64\b|STATE\.npz|test_codes_|r[123]_0\d_")
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME)\b|待补|待核实|链接待补")
LEGACY_21DOC_APP_RE = re.compile(r"附录\s*C\s*[（(]?\s*§18\.|18_appendix-advanced-math\.md")

# Appendix A Global Notation Rules (N1, N5, N6, N7, N8)
MATH_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
MATH_OBSOLETE_RM_RE = re.compile(r"\\rm\b")
N1_LAYER_ELL_RE = re.compile(
    r"第\s*\$?\\ell[^$\n]{0,12}\$?\s*层"
    r"|\b[Ll]ayers?\s+\$?\\ell\b"
    r"|\^\{\(\\ell[^}]*\)\}"
    r"|\\mathbf\{[HbW]\}_\{?\\ell\b"
    r"|\b[kKsSdDRPCwB]_\{?\\ell\b"
    r"|\\(?:lambda|gamma|Delta|rho)_\{?\\ell\b"
    r"|p_\\ell\^"
)
N5_BARE_TEMP_CFG_RE = re.compile(
    r"(?:温度|[Tt]emperature)\s*[（(]?\s*\$T(?:\s*[=><≈\\]|\$)"
    r"|^\|\s*\$T\s*=\s*\d"
    r"|\\Delta\s*S\s*/\s*T(?![_a-zA-Z])"
    r"|\$w_1\s*=\s*w_2\s*=\s*w\$"
    r"|(?:CFG|引导权重|guidance\s+(?:weight|scale))\s*\$w(?:\s*[=><≥\\]|\$)"
)
N5_META_EXEMPT_RE = re.compile(r"不得裸写|[Nn]ever\s+write\s+bare|Form\s+A\s*\(\$w\$\)|形式\s*A（\$w\$）|`E20-07`")
N6_FOA_BARE_W_RE = re.compile(
    r"\[W,\s*[YZX],\s*[YZX],\s*[YZX]\]"
    r"|\[W/\\sqrt\{2\}"
    r"|对\s*\$W\$\s*额外"
    r"|factor\s+on\s+\$W\$"
)
N6_MATH_UPPER_F0_RE = re.compile(r"(?<![A-Za-z\\])F_0\b")
_MEM_CTX = r"(?:显存|内存|缓存|KV\s*(?:Cache|cache)|VRAM|\bRAM\b|HBM|\bmemory\b|footprint)"
_DEC_UNIT = r"(?:(?:\d+(?:\.\d+)?|[~<>≈]\s*\d+(?:\.\d+)?|十\s*|百\s*)\s*`?(?:KB|MB|GB|TB)\b(?!\s*/\s*s))"
N7_DECIMAL_BYTE_RE = re.compile(
    rf"{_MEM_CTX}[^。；\n|]{{0,28}}?{_DEC_UNIT}|{_DEC_UNIT}[^。；\n|]{{0,18}}?{_MEM_CTX}",
    re.IGNORECASE,
)
N7_EXEMPT_LINE_RE = re.compile(
    r"\b(?:KiB|MiB|GiB|TiB)\b"
    r"|GB\s*(?:/T\s*)?\d{4,5}"
    r"|十进制|\bdecimal\b"
    r"|10\^(?:6|8|9|\{12\})"
    r"|TB/s|B_\{\\mathrm\{HBM\}\}|201\.0|`3\.3\s*GB`"
)


def _iter_math_spans(body: str):
    """Yield (line_no, math_inner) across inline $...$ and single/multi-line $$...$$."""
    lines = body.splitlines()
    in_disp = False
    disp_start = 1
    disp_buf: list[str] = []
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped == "$$":
            if not in_disp:
                in_disp = True
                disp_start = idx
                disp_buf = []
            else:
                in_disp = False
                yield disp_start, "\n".join(disp_buf)
            continue
        if in_disp:
            disp_buf.append(line)
            continue
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "`":
                ticks = 1
                while i + ticks < n and line[i + ticks] == "`":
                    ticks += 1
                end = line.find("`" * ticks, i + ticks)
                if end == -1:
                    break
                i = end + ticks
                continue
            if ch == "$":
                if i + 1 < n and line[i + 1] == "$":
                    end = line.find("$$", i + 2)
                    if end == -1:
                        break
                    yield idx, line[i + 2 : end]
                    i = end + 2
                else:
                    j = i + 1
                    while j < n:
                        if line[j] == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if line[j] == "$":
                            break
                        j += 1
                    if j < n and line[j] == "$":
                        yield idx, line[i + 1 : j]
                        i = j + 1
                    else:
                        i += 1
            else:
                i += 1


def _check_global_notation_rules(body: str, display_path: str, report: "FileReport") -> None:
    """Enforce Appendix A global notation rules N1, N5, N6, N7, N8 on chapter body."""
    for line_no, math_inner in _iter_math_spans(body):
        m_han = MATH_HAN_RE.search(math_inner)
        if m_han:
            report.hard_fails.append(
                Finding(display_path, line_no, "n8_cjk_in_math", _compact_snippet(math_inner))
            )
        if MATH_OBSOLETE_RM_RE.search(math_inner):
            report.hard_fails.append(
                Finding(display_path, line_no, "n8_obsolete_tex_rm", _compact_snippet(math_inner))
            )

    for idx, line in enumerate(body.splitlines(), 1):
        if r"\ell" in line and r"\ell_{\mathrm{lyr}}" not in line:
            m_n1 = N1_LAYER_ELL_RE.search(line)
            if m_n1:
                report.hard_fails.append(
                    Finding(display_path, idx, "n1_layer_ell_collision", _compact_snippet(m_n1.group(0)))
                )

        if not N5_META_EXEMPT_RE.search(line):
            m_n5 = N5_BARE_TEMP_CFG_RE.search(line)
            if m_n5:
                report.hard_fails.append(
                    Finding(display_path, idx, "n5_bare_temp_or_cfg", _compact_snippet(m_n5.group(0)))
                )

        m_n6 = N6_FOA_BARE_W_RE.search(line)
        if m_n6:
            report.hard_fails.append(
                Finding(display_path, idx, "n6_bare_foa_w_or_upper_f0", _compact_snippet(m_n6.group(0)))
            )

        if N7_DECIMAL_BYTE_RE.search(line) and not N7_EXEMPT_LINE_RE.search(line):
            m_n7 = N7_DECIMAL_BYTE_RE.search(line)
            assert m_n7 is not None
            report.hard_fails.append(
                Finding(display_path, idx, "n7_decimal_memory_unit", _compact_snippet(line))
            )

NESTED_PAREN_RE = re.compile(r"（[^（）]*（[^（）]*）[^（）]*）")
SPEEDRUN_JUMP_RE = re.compile(r"(?:立得|即得|两行(?:证明|即)|一步(?:即|算出|化简|导出)|显然|易得|当场拆穿)")
ALARMIST_PROHIBITION_RE = re.compile(r"(?:绝不能|决不能|严禁|切勿|千万不要)")
COLLOQUIAL_SLANG_RE = re.compile(r"(?:喂给|兜底|踩坑|翻车|硬核速通|吊打|碾压)")
FOUR_DIGIT_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

PROSE_CHAR_LIMIT = 350
EN_PROSE_WORD_LIMIT = 100
EN_SINGLE_SENTENCE_WORD_LIMIT = 75
EN_INLINE_ATOM = re.compile(r"(?<!\\)\$(\$?)(?!\$).*?(?<!\\)\$\1(?!\$)|(`+).*?\2", re.S)
EN_WORD = re.compile(r"[A-Za-z0-9]+(?:[’'-][A-Za-z0-9]+)*")
PAREN_CHAR_LIMIT = 60
SURVEY_WALL_CHAR_LIMIT = 300
SURVEY_WALL_MIN_YEARS = 4

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
REF_HEADING_RE = re.compile(
    r"(?:延伸阅读|原始资料与延伸阅读|参考文献|核心文献|参考资料|"
    r"Further Reading|Primary References|Bibliography|\bReferences\s*$)",
    re.IGNORECASE,
)


@dataclass
class Finding:
    path: str
    line: int
    rule: str
    detail: str


@dataclass
class FileReport:
    path: str
    size_bytes: int = 0
    hard_fails: list[Finding] = field(default_factory=list)
    soft_warnings: list[Finding] = field(default_factory=list)
    soft_counts: dict[str, int] = field(
        default_factory=lambda: {
            "long_para": 0,
            "long_paren": 0,
            "nested_paren": 0,
            "speedrun": 0,
            "alarmist": 0,
            "slang": 0,
            "survey_wall": 0,
        }
    )


def _build_denylist_regexes(manifest: dict) -> tuple[re.Pattern, re.Pattern]:
    ids = "|".join(re.escape(item) for item in manifest.get("denylisted_arxiv_ids", []))
    acronyms = "|".join(re.escape(item) for item in manifest.get("retired_acronyms", []))
    return (
        re.compile(rf"\b(?:{ids})\b") if ids else re.compile(r"(?!)"),
        re.compile(rf"\b(?:{acronyms})\b") if acronyms else re.compile(r"(?!)"),
    )


def mask_fenced_code(text: str) -> str:
    ranges = code_block_ranges(text)
    if not ranges:
        return text
    chars = list(text)
    for start, end in ranges:
        for i in range(start, end):
            if chars[i] not in ("\n", "\r"):
                chars[i] = " "
    return "".join(chars)


def mask_reference_sections(text: str) -> str:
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
            ending = line[len(stripped):]
            out.append(" " * len(stripped) + ending)
        else:
            out.append(line)
    return "".join(out)


def _line_number_at(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _strip_link_targets(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = URL_RE.sub("", text)
    return text


def _is_prose_paragraph(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return False
    first = lines[0]
    if re.match(r"^(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~|\$\$|<|!\[|🌐|---+$|\*\*\*+$)", first):
        return False
    if all(ln.startswith("|") for ln in lines):
        return False
    if len(lines) >= 2 and re.match(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$", lines[1]):
        return False
    joined = " ".join(lines)
    if joined.startswith("$$") and joined.endswith("$$"):
        return False
    return True


def _iter_blocks(text: str):
    pos = 0
    for match in re.finditer(r"(?:\r?\n[ \t]*){2,}", text):
        block = text[pos : match.start()]
        if block.strip():
            yield pos, block
        pos = match.end()
    if pos < len(text) and text[pos:].strip():
        yield pos, text[pos:]


def _iter_fullwidth_parentheticals(block: str):
    stack: list[int] = []
    for idx, ch in enumerate(block):
        if ch == "（":
            stack.append(idx)
        elif ch == "）" and stack:
            start = stack.pop()
            yield start, block[start + 1 : idx]


def _compact_snippet(text: str, limit: int = 72) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def english_paragraph_length(visible: str) -> tuple[int, int]:
    prose = EN_INLINE_ATOM.sub(" item ", visible)
    words = len(EN_WORD.findall(prose))
    prose = re.sub(r"\b(?:e\.g\.|i\.e\.|et al\.|Fig\.|Eq\.|Dr\.|Mr\.|vs\.)", "abbr", prose, flags=re.IGNORECASE)
    sentences = sum(bool(part.strip()) for part in re.split(r"[.!?]+(?=\s|$)", prose))
    return words, sentences


def lint_text(text: str, display_path: str, *, english: bool = False, manifest: dict | None = None) -> FileReport:
    cfg = manifest or load_manifest()
    raw_bytes = len(text.encode("utf-8"))
    report = FileReport(path=display_path, size_bytes=raw_bytes)

    # Hard byte-size bloat gate (250 KB default)
    hard_cap_bytes = int(cfg.get("chapter_hard_kb", 250)) * 1024
    if raw_bytes > hard_cap_bytes:
        report.hard_fails.append(
            Finding(display_path, 1, "chapter_bloat_cap",
                    f"{raw_bytes / 1024:.1f} KB exceeds {hard_cap_bytes // 1024} KB hard cap")
        )

    # N8 TeX Chinese-punctuation check
    for issue in math_punctuation_issues(text):
        report.hard_fails.append(Finding(display_path, 1, "tex_cjk_punct", issue))

    no_fences = mask_fenced_code(text)
    deny_arxiv_re, retired_acronym_re = _build_denylist_regexes(cfg)

    # Denylisted arXiv IDs & retired acronyms are banned everywhere (even inside References!)
    for rule_name, pattern in (("denylisted_arxiv", deny_arxiv_re), ("retired_acronym", retired_acronym_re)):
        for m in pattern.finditer(no_fences):
            report.hard_fails.append(
                Finding(display_path, _line_number_at(no_fences, m.start()), rule_name, m.group(0))
            )

    body = mask_reference_sections(no_fences)
    body_no_urls = URL_RE.sub(lambda m: " " * len(m.group(0)), body)

    for m in RAW_GIT_SHA_RE.finditer(body_no_urls):
        report.hard_fails.append(Finding(display_path, _line_number_at(body, m.start()), "raw_git_sha", m.group(0)))

    for rule_name, pattern in (
        ("auto_hash_link", AUTO_HASH_LINK_RE),
        ("raw_py_matrix", RAW_PY_MATRIX_RE),
        ("layer3_harness_leak", LAYER3_HARNESS_RE),
        ("placeholder_text", PLACEHOLDER_RE),
        ("legacy_21doc_ref", LEGACY_21DOC_APP_RE),
    ):
        for m in pattern.finditer(body):
            report.hard_fails.append(
                Finding(display_path, _line_number_at(body, m.start()), rule_name, _compact_snippet(m.group(0)))
            )

    _check_global_notation_rules(body, display_path, report)

    # Soft warnings
    for block_start, block in _iter_blocks(body):
        block_line = _line_number_at(body, block_start)
        is_prose = _is_prose_paragraph(block)
        visible = re.sub(r"\s+", " ", _strip_link_targets(block)).strip()

        if is_prose:
            if english:
                words, sentences = english_paragraph_length(visible)
                long_para = words > EN_PROSE_WORD_LIMIT or (words > EN_SINGLE_SENTENCE_WORD_LIMIT and sentences == 1)
                detail = f"{words} words, {sentences} sentence(s)"
            else:
                long_para = len(visible) > PROSE_CHAR_LIMIT
                detail = f"{len(visible)} chars"
            if long_para:
                report.soft_counts["long_para"] += 1
                report.soft_warnings.append(Finding(display_path, block_line, "long_para", f"{detail}: {_compact_snippet(visible, 56)}"))
            years = FOUR_DIGIT_YEAR_RE.findall(visible)
            if len(visible) > SURVEY_WALL_CHAR_LIMIT and len(years) >= SURVEY_WALL_MIN_YEARS:
                report.soft_counts["survey_wall"] += 1
                report.soft_warnings.append(Finding(display_path, block_line, "survey_wall", f"{len(visible)} chars, {len(years)} years"))

        for rel_start, inner in _iter_fullwidth_parentheticals(block):
            visible_inner = re.sub(r"\s+", " ", _strip_link_targets(inner)).strip()
            if len(visible_inner) > PAREN_CHAR_LIMIT:
                report.soft_counts["long_paren"] += 1
                report.soft_warnings.append(
                    Finding(display_path, _line_number_at(body, block_start + rel_start), "long_paren",
                            f"{len(visible_inner)} chars: （{_compact_snippet(visible_inner, 48)}）")
                )

        for m in NESTED_PAREN_RE.finditer(block):
            report.soft_counts["nested_paren"] += 1
            report.soft_warnings.append(Finding(display_path, _line_number_at(body, block_start + m.start()), "nested_paren", _compact_snippet(m.group(0), 60)))

    for rule, key, pat in (
        ("speedrun", "speedrun", SPEEDRUN_JUMP_RE),
        ("alarmist", "alarmist", ALARMIST_PROHIBITION_RE),
        ("slang", "slang", COLLOQUIAL_SLANG_RE),
    ):
        for m in pat.finditer(body_no_urls):
            report.soft_counts[key] += 1
            report.soft_warnings.append(Finding(display_path, _line_number_at(body, m.start()), rule, m.group(0)))

    report.hard_fails.sort(key=lambda item: (item.line, item.rule))
    report.soft_warnings.sort(key=lambda item: (item.line, item.rule))
    return report


def resolve_input_files(raw_paths: list[str], use_en: bool = False) -> list[Path]:
    if not raw_paths:
        target_dir = ROOT / ("chapters_en" if use_en else "chapters")
        return sorted(target_dir.glob("*.md"))
    files: list[Path] = []
    for raw in raw_paths:
        p = Path(raw)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if p.is_dir():
            files.extend(sorted(p.glob("*.md")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    return files


def format_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def print_summary(reports: list[FileReport], *, verbose: bool = False) -> None:
    hard_total = sum(len(r.hard_fails) for r in reports)
    soft_total = sum(len(r.soft_warnings) for r in reports)
    if hard_total:
        print(f"=== HARD-FAIL VIOLATIONS ({hard_total}) ===")
        for rep in reports:
            for item in rep.hard_fails:
                print(f"  [FAIL] {item.path}:{item.line}: ({item.rule}) {item.detail}")
        print()
    if verbose and soft_total:
        print(f"=== SOFT-WARNING DETAILS ({soft_total}) ===")
        for rep in reports:
            for item in rep.soft_warnings:
                print(f"  [WARN] {item.path}:{item.line}: ({item.rule}) {item.detail}")
        print()
    header = (
        f"{'File':<42} | {'KB':>5} | {'HARD':>4} | {'LongP':>5} | {'>60()':>5} | "
        f"{'Nest':>4} | {'Jump':>4} | {'Alrm':>4} | {'Slng':>4} | {'Wall':>4}"
    )
    print("=== STYLE LINT SUMMARY ===")
    print(header)
    print("-" * len(header))
    for rep in reports:
        sc = rep.soft_counts
        name = rep.path if len(rep.path) <= 42 else "…" + rep.path[-41:]
        print(
            f"{name:<42} | {rep.size_bytes/1024:5.1f} | {len(rep.hard_fails):>4} | "
            f"{sc['long_para']:>5} | {sc['long_paren']:>5} | {sc['nested_paren']:>4} | "
            f"{sc['speedrun']:>4} | {sc['alarmist']:>4} | {sc['slang']:>4} | {sc['survey_wall']:>4}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--en", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    manifest = load_manifest()
    targets = resolve_input_files(args.files, use_en=args.en)
    if not targets:
        print("style_lint error: no Markdown files found.", file=sys.stderr)
        return 2
    reports = [
        lint_text(path.read_text(encoding="utf-8"), format_rel(path),
                  english=args.en or path.resolve().parent == ROOT / "chapters_en",
                  manifest=manifest)
        for path in targets
    ]
    print_summary(reports, verbose=args.verbose)
    hard_total = sum(len(r.hard_fails) for r in reports)
    soft_total = sum(len(r.soft_warnings) for r in reports)
    if hard_total > 0 or (args.strict and soft_total > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
