#!/usr/bin/env python3
"""Read-only editorial, anti-hallucination & anti-bloat style linter for Omni LM tutorial chapters.

Decouples hard CI failures (undefined/colliding Appendix A notation N1/N5/N6/N7/N8,
denylisted arXiv IDs, retired acronyms, CJK punctuation inside TeX, >250 KB bloat,
raw git SHAs, placeholders, harness leaks, and extreme text/citation-dump walls)
from calibrated beginner-friendly soft editorial telemetry (paragraph/parenthetical
length bands, nested parentheticals, jump/alarmist/slang cues, moderate survey walls).

Usage (from repository root):
    .venv/bin/python scripts/style_lint.py
    .venv/bin/python scripts/style_lint.py --strict
    .venv/bin/python scripts/style_lint.py --strict --fail-on-soft
    .venv/bin/python scripts/style_lint.py --max-soft-warnings 10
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

from scripts import manifest_utils as _manifest_utils
from scripts.manifest_utils import (
    authored_chapters,
    authored_exercise_docs,
    chapter_file_prefix,
    is_v3_active,
    load_manifest,
    v3_equation_prefix_regex,
)

_V4_EQ_PREFIX_PAT_FALLBACK = (
    r"(?:0[a-c]?|[1-9]|[1-5]\d|6[0-3]|[ABC]|CAP|S(?:0|[1-9]|[1-5]\d|6[0-3])|H[0-7])"
)
_V3_EQ_PREFIX_PAT_FALLBACK = (
    r"(?:0[a-c]?|[1-9]|[12]\d|3[0-7]|[ABC]|S(?:[1-9]|[12]\d|3[0-8])|H[0-7])"
)


def _is_v4_arch_active(manifest: dict | None = None) -> bool:
    fn = getattr(_manifest_utils, "is_v4_active", None)
    if callable(fn):
        try:
            return bool(fn(manifest))
        except Exception:
            pass
    data = manifest if manifest is not None else {}
    v4 = data.get("v4_architecture")
    return isinstance(v4, dict) and v4.get("active") is True


def _is_v3_or_v4_active(manifest: dict | None = None) -> bool:
    return _is_v4_arch_active(manifest) or is_v3_active(manifest)


def _active_eq_prefix_pat(manifest: dict | None = None) -> str:
    attr = getattr(_manifest_utils, "active_eq_prefix_pat", None)
    if callable(attr):
        raw = attr(manifest)
        pat = raw.pattern if isinstance(raw, re.Pattern) else str(raw)
    elif isinstance(attr, re.Pattern):
        pat = attr.pattern
    elif isinstance(attr, str) and attr:
        pat = attr
    elif _is_v4_arch_active(manifest):
        pat = _V4_EQ_PREFIX_PAT_FALLBACK
    else:
        pat = getattr(_manifest_utils, "V3_EQ_PREFIX_PAT", _V3_EQ_PREFIX_PAT_FALLBACK)
    if pat.startswith("^"):
        pat = pat[1:]
    if pat.endswith("$"):
        pat = pat[:-1]
    return pat

try:
    from scripts.build_markdown_helpers import code_block_ranges, math_punctuation_issues
except ModuleNotFoundError as _md_exc:
    if _md_exc.name != "markdown":
        raise

    _STDLIB_HTML_TAG_RE = re.compile(
        r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9:-]*(?=[\s>]|/>)"
        r'''(?:[^"'<>]|"[^"]*"|'[^']*')*>''',
        re.S,
    )
    _STDLIB_FENCED_BLOCK_RE = re.compile(
        r"(?P<fence>^(?:~{3,}|`{3,}))[ ]*(?:\{?\.?(?P<lang>[\w#.+-]*)[ ]*)?(?P<attrs>[^\n]*)\n"
        r"(?P<code>.*?)(?<=\n)(?P=fence)[ ]*$",
        re.MULTILINE | re.DOTALL,
    )

    def code_block_ranges(text: str) -> list[tuple[int, int]]:
        stack: list[tuple[str, int]] = []
        ranges: list[tuple[int, int]] = []
        for match in _STDLIB_HTML_TAG_RE.finditer(text):
            tag_m = re.match(r"</?([A-Za-z][A-Za-z0-9:-]*)", match[0])
            if not tag_m or tag_m[1].lower() not in {"pre", "code"}:
                continue
            tag = tag_m[1].lower()
            if match[0].startswith("</"):
                if stack and stack[-1][0] == tag:
                    _, start = stack.pop()
                    ranges.append((start, match.end()))
            elif not match[0].endswith("/>"):
                stack.append((tag, match.start()))
        ranges.extend((start, len(text)) for _, start in stack)
        normalized, offsets, idx = [], [0], 0
        while idx < len(text):
            if text[idx] == "\r":
                idx += 2 if text[idx : idx + 2] == "\r\n" else 1
                normalized.append("\n")
            else:
                normalized.append(text[idx])
                idx += 1
            offsets.append(idx)
        norm_str = "".join(normalized)
        ranges.extend(
            (offsets[m.start()], offsets[min(m.end(), len(norm_str))])
            for m in _STDLIB_FENCED_BLOCK_RE.finditer(norm_str + "\n")
        )
        return ranges

    def _stdlib_math_punct_re() -> re.Pattern:
        from unicodedata import category

        blocks = (
            (0x3000, 0x303F),
            (0xFE10, 0xFE1F),
            (0xFE30, 0xFE4F),
            (0xFE50, 0xFE6F),
            (0xFF01, 0xFF65),
        )
        marks = list("“”‘’～")
        for first, last in blocks:
            for pt in range(first, last + 1):
                ch = chr(pt)
                if category(ch).startswith("P"):
                    marks.append(ch)
        return re.compile("[" + re.escape("".join(marks)) + "]")

    _STDLIB_PUNCT_RE = _stdlib_math_punct_re()

    def math_punctuation_issues(text: str) -> list[str]:
        if not _STDLIB_PUNCT_RE.search(text):
            return []
        masked = mask_fenced_code(text)
        issues: list[str] = []
        for _ln, val in _iter_math_spans(masked):
            hit = _STDLIB_PUNCT_RE.search(val)
            if hit:
                excerpt = val[max(0, hit.start() - 24) : hit.end() + 24].replace("\n", " ")
                issues.append(f"N7: Chinese punctuation {hit[0]!r} in TeX: {excerpt}")
        return issues

URL_RE = re.compile(r"https?://(?:[^\s()<>\]\"'`]+|\([^\s()<>\]\"'`]*\))+")
INLINE_CODE_SPAN_RE = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)", re.S)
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
def _build_n5_meta_exempt_re() -> re.Pattern[str]:
    prefixes = {"20"}
    try:
        prefixes.add(chapter_file_prefix("appendix_a"))
    except Exception:
        pass
    alt = "|".join(sorted(re.escape(p) for p in prefixes))
    return re.compile(
        rf"不得裸写|[Nn]ever\s+write\s+bare|Form\s+A\s*\(\$w\$\)|形式\s*A（\$w\$）|`E(?:{alt})-07`"
    )


N5_META_EXEMPT_RE = _build_n5_meta_exempt_re()
N6_FOA_BARE_W_RE = re.compile(
    r"\[W,\s*[YZX],\s*[YZX],\s*[YZX]\]"
    r"|\[W/\\sqrt\{2\}"
    r"|对\s*\$W\$\s*额外"
    r"|factor\s+on\s+\$W\$"
    r"|(?:基频|fundamental(?:\s+frequency)?|pitch)[^。；\n|]{0,20}\$F_0\$"
    r"|\$F_0\$\s*(?:基频|轨迹|曲线|contour|track|Hz)"
)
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

NESTED_PAREN_RE = re.compile(r"（[^（）]*（[^（）]*）[^（）]*）")
SPEEDRUN_JUMP_RE = re.compile(r"(?:立得|即得|两行(?:证明|即)|一步(?:即|算出|化简|导出)|显然|易得|当场拆穿)")
ALARMIST_PROHIBITION_RE = re.compile(r"(?:绝不能|决不能|严禁|切勿|千万不要)")
COLLOQUIAL_SLANG_RE = re.compile(r"(?:喂给|兜底|踩坑|翻车|硬核速通|吊打|碾压)")
FOUR_DIGIT_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
ARXIV_ID_RE = re.compile(r"(?<![\d.])\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}(?!\d)")

# Calibrated Phase 0 editorial thresholds (empirically anchored to repository distributions)
# Soft pedagogical bands: ZH target 200-520 (warn > 580), EN target 60-155 (warn > 175, single-sent > 110)
PROSE_CHAR_LIMIT = 580
HARD_PROSE_CHAR_LIMIT = 1200
EN_PROSE_WORD_LIMIT = 175
EN_SINGLE_SENTENCE_WORD_LIMIT = 110
HARD_EN_PROSE_WORD_LIMIT = 360
PAREN_CHAR_LIMIT = 120
HARD_PAREN_CHAR_LIMIT = 360
SURVEY_WALL_CHAR_LIMIT = 300
SURVEY_WALL_MIN_YEARS = 4
SURVEY_WALL_MIN_ARXIV = 5
HARD_CITATION_WALL_ARXIV = 8
HARD_CITATION_WALL_YEARS = 7

EN_INLINE_ATOM = re.compile(r"(?<!\\)\$(\$?)(?!\$).*?(?<!\\)\$\1(?!\$)|(`+).*?\2", re.S)
EN_WORD = re.compile(r"[A-Za-z0-9]+(?:[’'-][A-Za-z0-9]+)*")
EN_ABBR_RE = re.compile(
    r"\b(?:e\.g\.|i\.e\.|et al\.|Fig\.|Figs\.|Eq\.|Eqs\.|Ref\.|Refs\.|Sec\.|Secs\.|"
    r"Ch\.|App\.|Tab\.|No\.|Dr\.|Mr\.|Prof\.|vs\.)",
    re.IGNORECASE,
)

BUILTIN_RETIRED_ACRONYMS: tuple[str, ...] = ("ASB",)

FORBIDDEN_ZH_ML_TERMS: tuple[str, ...] = (
    "词元",
    "分词器",
    "屋顶线",
    "预填充",
    "奖励黑客",
    "批大小",
    "反义采样",
    "曝光偏差",
)
FORBIDDEN_ZH_ML_TERMS_RE = re.compile("|".join(re.escape(t) for t in FORBIDDEN_ZH_ML_TERMS))
_QUOTED_FORBIDDEN_ZH_RE = re.compile(
    r"""(?:["'“‘「『])(?:"""
    + "|".join(re.escape(t) for t in FORBIDDEN_ZH_ML_TERMS)
    + r""")(?:["'”’」』])"""
)

PDF_EXACT_PAGE_ZH_RE = re.compile(
    r"(?:本册|本卷|全书|中文(?:三|九)?卷|英文(?:三|九)?卷|精装|PDF|纸质版|印刷版|单册|三卷|九卷)"
    r"[^。\n；;|]{0,20}?(?:共|合计|总计|约|达|为|含)?\s*\d[\d,]*\s*页"
    r"|\d[\d,]*\s*页[^。\n；;|]{0,12}?(?:PDF|印刷版|精装|全书|本册|本卷)"
)
PDF_EXACT_PAGE_EN_RE = re.compile(
    r"\b(?:PDF|this\s+volume|the\s+volume|full\s+book|printed\s+(?:edition|book|volume)|three-volume|nine-volume)\b"
    r"[^.\n;|]{0,24}?\b(?:total(?:ing|s)?\s+|of\s+|has\s+|contains?\s+|spans?\s+|is\s+)?\d[\d,]*\s+pages?\b"
    r"|\b\d[\d,]*-page\s+(?:PDF|printed\s+volume|full\s+book|edition)\b",
    re.IGNORECASE,
)

TABLE_SEP_LINE_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
INLINE_MATH_SPAN_RE = re.compile(
    r"(?<!\\)\$\$[^$\n]+?(?<!\\)\$\$|(?<!\\)\$(?!\$)(?:\\.|[^\\\n$])+\$"
)
TEX_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
HEADING_BACKTICK_TEX_RE = re.compile(r"`[^`]*\\[A-Za-z]+[^`]*`")
HEADING_BARE_AMP_RE = re.compile(r"(?<!\\)&(?![A-Za-z0-9#]+;)")
HEADING_HARD_YEAR_RE = re.compile(r"(?<!\d)(?:202[5-9]|203\d)(?!\d)")
ORDERED_LIST_ITEM_RE = re.compile(r"^\d+\.\s+")
BAD_NESTED_BULLET_RE = re.compile(r"^ {1,3}[-*+]\s+")
UNORDERED_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
BOLD_LABEL_BULLET_RE = re.compile(r"^\*\*[^*]{1,40}\*\*[：:]")
MD_LINK_PRESENCE_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
FRAGMENT_SHORT_PARA_ZH_MAX = 60
FRAGMENT_SHORT_PARA_EN_MAX = 15
FRAGMENT_SHORT_PARA_MIN_RUN = 4
FRAGMENT_BULLET_ZH_MAX = 28
FRAGMENT_BULLET_EN_MAX = 8
FRAGMENT_BULLET_MIN_RUN = 5
FRAGMENT_BOLD_BULLET_MIN_RUN = 8

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
REF_HEADING_RE = re.compile(
    r"(?:延伸阅读|原始资料与延伸阅读|参考文献|核心文献|参考资料|"
    r"Further Reading|Primary References|Bibliography|\bReferences\s*$)",
    re.IGNORECASE,
)

# Wave 0 pedagogy telemetry & strict-chapter gates (G1 / G2 / G5 / G7)
G1_DEFAULT_MIN_COVERAGE_PCT = 80.0
G2_DEFAULT_MAX_NO_FIGURE_HAN = 2500

G1_SYMBOL_CUE_RE = re.compile(
    r"(?:符号速译|公式阅读卡|符号角色|符号说明|其中|式中|这里|记号|"
    r"\bwhere\b|\bhere\b|\bdenotes?\b|\brepresents?\b|\bSymbol\b)",
    re.IGNORECASE,
)
G1_SYMBOL_TABLE_HEADER_RE = re.compile(
    r"^\|\s*(?:符号|记号|变量|参数|Symbol|Var|Param)\s*\|",
    re.IGNORECASE,
)
G2_VISUAL_BREAK_RE = re.compile(
    r"!\[[^\]]*\]\([^)]+\)|<(?:img|svg|figure|iframe)\b|微模拟器[：:]",
    re.IGNORECASE,
)
# Decorative emoji blocks, explicitly exempting bilingual language bar globe 🌐 (U+1F310)
# and difficulty rating stars ★/☆ (U+2605/U+2606).
G5_DECORATIVE_EMOJI_RE = re.compile(
    r"(?:[\U0001F300-\U0001F30F\U0001F311-\U0001F9FF\U0001FA70-\U0001FAFF"
    r"\u2600-\u2604\u2607-\u26FF\u2700-\u27BF]\uFE0F?)"
)
# G7: Discontinued / imminent-EOL APIs barred from active (non-<details>) comparison tables.
# Uses negative lookbehind/lookahead so e.g. `Qwen3-TTS-1.7B` never false-triggers `tts-1`.
G7_EOL_API_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9-])Sora\s+2(?:\s+Pro)?(?![A-Za-z0-9.])|"
    r"(?<![A-Za-z0-9-])Hume\s+(?:AI\s+)?EVI(?![A-Za-z0-9.])|"
    r"(?<![A-Za-z0-9-])Octave\s+TTS(?![A-Za-z0-9.])|"
    r"(?<![A-Za-z0-9-])tts-1(?:-hd)?(?![A-Za-z0-9.])|"
    r"(?<![A-Za-z0-9-])gpt-4o-mini-tts(?![A-Za-z0-9.])"
    r")",
    re.IGNORECASE,
)
G7_EOL_EXEMPT_ROW_RE = re.compile(
    r"(?:已停服|硬停服|停服警示|历史归档|已退役|停止服务|下线通知|"
    r"permanently\s+shut\s*down|discontinued|deprecated|shutdown|sunset|eol|historical\s+archive)",
    re.IGNORECASE,
)
DETAILS_OPEN_RE = re.compile(r"<details\b", re.IGNORECASE)
DETAILS_CLOSE_RE = re.compile(r"</details>", re.IGNORECASE)

# P3 retired legacy notation forbidden in non-Appendix-A math spans.
P3_RETIRED_SYMBOL_RE = re.compile(
    r"(?<!\\)(?<![A-Za-z0-9_])"
    r"(?:"
    r"H_\{\\mathrm\{kv\}\}|H_\\mathrm\{kv\}"
    r"|H_q(?![A-Za-z0-9])|H_\{q\}"
    r"|d_h(?![A-Za-z0-9])|d_\{h\}"
    r"|M_\{\\mathrm\{KV\}\}|M_\{\\mathrm\{kv\}\}|M_\\mathrm\{KV\}|M_\\mathrm\{kv\}"
    r"|B_\{\\mathrm\{rope\}\}|B_\\mathrm\{rope\}"
    r"|T_\{\\mathrm\{hop\}\}|T_\\mathrm\{hop\}"
    r"|T_\{\\mathrm\{win\}\}|T_\\mathrm\{win\}"
    r"|C_L(?![A-Za-z0-9])|C_\{L\}"
    r"|C_M(?![A-Za-z0-9])|C_\{M\}"
    r"|C_R(?![A-Za-z0-9])|C_\{R\}"
    r")"
)
P3_APPENDIX_A_FILENAMES = frozenset(
    {"64_appendix-symbols-math.md", "38_appendix-symbols-math.md", "20_appendix-symbols-math.md"}
)


def _coerce_positive_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"threshold {name} must be a positive integer, got {val!r}")
    if val <= 0:
        raise ValueError(f"threshold {name} must be > 0, got {val}")
    return val


@dataclass(frozen=True)
class LintThresholds:
    """Configurable three-tier thresholds (target -> soft warning -> hard anti-dump block)."""

    prose_char_limit: int = PROSE_CHAR_LIMIT
    hard_prose_char_limit: int = HARD_PROSE_CHAR_LIMIT
    en_prose_word_limit: int = EN_PROSE_WORD_LIMIT
    en_single_sentence_word_limit: int = EN_SINGLE_SENTENCE_WORD_LIMIT
    hard_en_prose_word_limit: int = HARD_EN_PROSE_WORD_LIMIT
    paren_char_limit: int = PAREN_CHAR_LIMIT
    hard_paren_char_limit: int = HARD_PAREN_CHAR_LIMIT
    survey_wall_char_limit: int = SURVEY_WALL_CHAR_LIMIT
    survey_wall_min_years: int = SURVEY_WALL_MIN_YEARS
    survey_wall_min_arxiv: int = SURVEY_WALL_MIN_ARXIV
    hard_citation_wall_arxiv: int = HARD_CITATION_WALL_ARXIV
    hard_citation_wall_years: int = HARD_CITATION_WALL_YEARS

    def __post_init__(self) -> None:
        for name in (
            "prose_char_limit",
            "hard_prose_char_limit",
            "en_prose_word_limit",
            "en_single_sentence_word_limit",
            "hard_en_prose_word_limit",
            "paren_char_limit",
            "hard_paren_char_limit",
            "survey_wall_char_limit",
            "survey_wall_min_years",
            "survey_wall_min_arxiv",
            "hard_citation_wall_arxiv",
            "hard_citation_wall_years",
        ):
            _coerce_positive_int(getattr(self, name), name)

        for soft_name, hard_name in (
            ("prose_char_limit", "hard_prose_char_limit"),
            ("en_prose_word_limit", "hard_en_prose_word_limit"),
            ("en_single_sentence_word_limit", "hard_en_prose_word_limit"),
            ("paren_char_limit", "hard_paren_char_limit"),
            ("survey_wall_min_arxiv", "hard_citation_wall_arxiv"),
            ("survey_wall_min_years", "hard_citation_wall_years"),
        ):
            s_val = getattr(self, soft_name)
            h_val = getattr(self, hard_name)
            if s_val > h_val:
                raise ValueError(
                    f"soft threshold {soft_name}={s_val} cannot exceed hard threshold {hard_name}={h_val}"
                )

    @classmethod
    def from_manifest(cls, manifest: dict | None = None) -> "LintThresholds":
        if not manifest:
            return cls()
        raw = manifest.get("style_lint")
        if not isinstance(raw, dict):
            return cls()
        defaults = cls()
        kwargs: dict[str, int] = {}
        for name in (
            "prose_char_limit",
            "hard_prose_char_limit",
            "en_prose_word_limit",
            "en_single_sentence_word_limit",
            "hard_en_prose_word_limit",
            "paren_char_limit",
            "hard_paren_char_limit",
            "survey_wall_char_limit",
            "survey_wall_min_years",
            "survey_wall_min_arxiv",
            "hard_citation_wall_arxiv",
            "hard_citation_wall_years",
        ):
            val = raw.get(name)
            kwargs[name] = _coerce_positive_int(val, name) if val is not None else getattr(defaults, name)
        return cls(**kwargs)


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
    pedagogy_telemetry: dict[str, float | int] = field(
        default_factory=lambda: {
            "g1_total_formulas": 0,
            "g1_explained_formulas": 0,
            "g1_coverage_pct": 100.0,
            "g2_max_no_figure_han": 0,
            "g2_wall_count": 0,
            "g5_decorative_emoji": 0,
            "g7_eol_api_active_table": 0,
        }
    )
    pedagogy_findings: list[Finding] = field(default_factory=list)
    strict_pedagogy: bool = False


def _mask_spaces_preserve_newlines(span: str) -> str:
    return "".join(ch if ch in ("\n", "\r") else " " for ch in span)


def _mask_inline_code_preserve_offsets(text: str) -> str:
    return INLINE_CODE_SPAN_RE.sub(lambda m: _mask_spaces_preserve_newlines(m.group(0)), text)


def _replace_markdown_links(text: str, *, preserve_offsets: bool) -> str:
    """Strip or space-mask [label](url) and ![alt](url) targets with balanced (...) URLs."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_bang = text[i] == "!" and i + 1 < n and text[i + 1] == "["
        if not is_bang and text[i] != "[":
            out.append(text[i])
            i += 1
            continue

        bracket_open = i + 1 if is_bang else i
        j = bracket_open + 1
        b_depth = 1
        while j < n and b_depth > 0:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "\n":
                break
            if text[j] == "[":
                b_depth += 1
            elif text[j] == "]":
                b_depth -= 1
            j += 1

        if b_depth != 0 or j >= n or text[j] != "(":
            out.append(text[i])
            i += 1
            continue

        label = text[bracket_open + 1 : j - 1]
        paren_open = j
        k = paren_open + 1
        p_depth = 1
        while k < n and p_depth > 0:
            if text[k] == "\\" and k + 1 < n:
                k += 2
                continue
            if text[k] in ("\n", "\r"):
                break
            if text[k] == "(":
                p_depth += 1
            elif text[k] == ")":
                p_depth -= 1
            k += 1

        if p_depth != 0:
            out.append(text[i])
            i += 1
            continue

        target = text[paren_open + 1 : k - 1]
        if preserve_offsets:
            prefix = "  " if is_bang else " "
            out.append(prefix + label + " " + _mask_spaces_preserve_newlines("(" + target + ")"))
        else:
            out.append(label)
        i = k
    return "".join(out)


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
                    # Currency guard: opening $ followed immediately by digit + non-$ sentence end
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


def _check_global_notation_rules(body: str, display_path: str, report: FileReport) -> None:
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

    body_no_code = _mask_inline_code_preserve_offsets(body)
    for idx, (raw_line, line) in enumerate(zip(body.splitlines(), body_no_code.splitlines()), 1):
        if r"\ell" in line and r"\ell_{\mathrm{lyr}}" not in raw_line:
            m_n1 = N1_LAYER_ELL_RE.search(line)
            if m_n1:
                report.hard_fails.append(
                    Finding(display_path, idx, "n1_layer_ell_collision", _compact_snippet(m_n1.group(0)))
                )

        if not N5_META_EXEMPT_RE.search(raw_line):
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

        if N7_DECIMAL_BYTE_RE.search(raw_line) and not N7_EXEMPT_LINE_RE.search(raw_line):
            # Ignore pure backticked prose explanations lacking unmasked memory context
            if N7_DECIMAL_BYTE_RE.search(line) or "`" in raw_line and re.search(_MEM_CTX, line, re.I):
                report.hard_fails.append(
                    Finding(display_path, idx, "n7_decimal_memory_unit", _compact_snippet(raw_line))
                )


def _build_denylist_regexes(manifest: dict) -> tuple[re.Pattern, re.Pattern]:
    raw_ids = manifest.get("denylisted_arxiv_ids") or manifest.get("denylisted_arxiv") or []
    ids = "|".join(re.escape(str(item).strip()) for item in raw_ids if str(item).strip())
    raw_acronyms = manifest.get("retired_acronyms")
    merged_acronyms: list[str] = []
    if isinstance(raw_acronyms, list):
        merged_acronyms.extend(str(item).strip() for item in raw_acronyms if str(item).strip())
    if raw_acronyms != []:
        merged_acronyms.extend(BUILTIN_RETIRED_ACRONYMS)
    unique_acronyms = sorted(set(merged_acronyms), key=lambda s: (-len(s), s))
    acronyms = "|".join(re.escape(item) for item in unique_acronyms)
    return (
        re.compile(rf"(?<![0-9.])(?:{ids})(?![0-9])") if ids else re.compile(r"(?!)"),
        re.compile(rf"(?<![A-Za-z0-9_])(?:{acronyms})(?![A-Za-z0-9_])") if acronyms else re.compile(r"(?!)"),
    )


def _is_pdf_compiled_doc(display_path: str) -> bool:
    p = Path(display_path)
    name_u = p.name.upper()
    if name_u.startswith(("README", "AGENTS", "CLAUDE", "CHANGELOG", "THIRD_PARTY", "COVERAGE")):
        return False
    parts = set(p.parts)
    if "ecosystem" in parts or "docs" in parts:
        return False
    return True


def _is_exercise_doc(display_path: str) -> bool:
    p = Path(display_path)
    parts = set(p.parts)
    if "exercises" in parts or "exercises_en" in parts:
        return True
    return bool(re.match(r"^ex\d+[a-z]?_", p.name))


def _is_layer1_chapter_doc(display_path: str) -> bool:
    p = Path(display_path)
    name_u = p.name.upper()
    if name_u.startswith(("README", "AGENTS", "CLAUDE", "CHANGELOG", "THIRD_PARTY", "COVERAGE")):
        return False
    parts = set(p.parts)
    if any(seg in parts for seg in ("research", "research_en", "ecosystem", "docs", "exercises", "exercises_en")):
        return False
    if re.match(r"^ex\d+[a-z]?_", p.name):
        return False
    return True


def _is_legacy_v2_baseline_file(display_path: str, manifest: dict) -> bool:
    """Return True if display_path refers to an existing v2.1.0 baseline document."""
    p = Path(display_path)
    norm = p.as_posix()
    name = p.name
    parts = set(p.parts)
    if name.upper().startswith(("README", "COVERAGE", "THIRD_PARTY", "AGENTS", "CLAUDE", "CHANGELOG")):
        return True
    if "research" in parts or "research_en" in parts:
        hb_names = {str(h.get("file", "")) for h in manifest.get("research_handbooks", []) if isinstance(h, dict)}
        if name in hb_names or name == "README.md":
            return True
    if "chapters" in parts or "chapters_en" in parts:
        ch_names = {str(c.get("file", "")) for c in manifest.get("chapters", []) if isinstance(c, dict)}
        if name in ch_names:
            return True
    if "exercises" in parts or "exercises_en" in parts:
        ex_names = {str(e.get("file", "")) for e in authored_exercise_docs(manifest)}
        if name in ex_names:
            return True
    return norm in {
        "README.md",
        "README_EN.md",
        "scripts/README.md",
        "scripts/README_EN.md",
        "codes/chapters/README.md",
        "codes/chapters/README_EN.md",
    }


def _check_forbidden_zh_terms(
    no_fences: str,
    display_path: str,
    report: FileReport,
    *,
    english: bool,
) -> None:
    if english:
        return
    scan = _mask_inline_code_preserve_offsets(no_fences)
    scan = _replace_markdown_links(scan, preserve_offsets=True)
    scan = _QUOTED_FORBIDDEN_ZH_RE.sub(lambda m: _mask_spaces_preserve_newlines(m.group(0)), scan)
    for m in FORBIDDEN_ZH_ML_TERMS_RE.finditer(scan):
        line_no = _line_number_at(no_fences, m.start())
        report.hard_fails.append(
            Finding(
                display_path,
                line_no,
                "forbidden_zh_term",
                f"Forbidden unidiomatic Chinese ML calque {m.group(0)!r}",
            )
        )


def _check_hardcoded_pdf_page_counts(body: str, display_path: str, report: FileReport) -> None:
    if not _is_pdf_compiled_doc(display_path):
        return
    scan = _mask_inline_code_preserve_offsets(body)
    for line_no, line in enumerate(scan.splitlines(), 1):
        for pat in (PDF_EXACT_PAGE_ZH_RE, PDF_EXACT_PAGE_EN_RE):
            m = pat.search(line)
            if m:
                report.hard_fails.append(
                    Finding(
                        display_path,
                        line_no,
                        "hardcoded_pdf_page_count",
                        f"Hardcoded PDF page count in compiled prose: {_compact_snippet(m.group(0))}",
                    )
                )
                break


def _mask_code_and_math_on_line(line: str) -> str:
    masked = INLINE_CODE_SPAN_RE.sub(lambda m: " " * len(m.group(0)), line)
    masked = INLINE_MATH_SPAN_RE.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _check_table_bare_pipes(no_fences: str, display_path: str, report: FileReport) -> None:
    lines = no_fences.splitlines()
    i = 0
    n = len(lines)
    while i + 1 < n:
        s0 = lines[i].strip()
        s1 = lines[i + 1].strip()
        if s0.startswith("|") and TABLE_SEP_LINE_RE.match(s1):
            exp_pipes = len(re.findall(r"(?<!\\)\|", s1))
            # Check header row
            hdr_pipes = len(re.findall(r"(?<!\\)\|", _mask_code_and_math_on_line(s0)))
            if hdr_pipes > exp_pipes:
                report.hard_fails.append(
                    Finding(
                        display_path,
                        i + 1,
                        "table_bare_pipe",
                        f"Unescaped bare '|' in table header (expected {exp_pipes} pipes, got {hdr_pipes}): "
                        f"{_compact_snippet(s0, 60)}",
                    )
                )
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                row = lines[j].strip()
                got_pipes = len(re.findall(r"(?<!\\)\|", _mask_code_and_math_on_line(row)))
                if got_pipes > exp_pipes:
                    report.hard_fails.append(
                        Finding(
                            display_path,
                            j + 1,
                            "table_bare_pipe",
                            f"Unescaped bare '|' in table cell (expected {exp_pipes} pipes, got {got_pipes}): "
                            f"{_compact_snippet(row, 60)}",
                        )
                    )
                j += 1
            i = j
        else:
            i += 1


def _check_fragment_outline_wall(
    body: str,
    display_path: str,
    report: FileReport,
    *,
    english: bool,
) -> None:
    # 1. Consecutive short standalone prose pseudo-paragraphs (>= 4 paragraphs < 60 ZH chars / < 15 EN words)
    short_para_run: list[tuple[int, str]] = []
    for block_start, block in _iter_blocks(body):
        if _is_prose_paragraph(block):
            visible = re.sub(r"\s+", " ", _strip_link_targets(block)).strip()
            is_short = (
                len(EN_WORD.findall(visible)) < FRAGMENT_SHORT_PARA_EN_MAX
                if english
                else len(visible) < FRAGMENT_SHORT_PARA_ZH_MAX
            )
            if is_short:
                short_para_run.append((_line_number_at(body, block_start), visible))
                continue
        if len(short_para_run) >= FRAGMENT_SHORT_PARA_MIN_RUN:
            report.hard_fails.append(
                Finding(
                    display_path,
                    short_para_run[0][0],
                    "fragment_outline_wall",
                    f"{len(short_para_run)} consecutive ultra-short pseudo-paragraphs: "
                    f"{_compact_snippet(short_para_run[0][1], 56)}",
                )
            )
        short_para_run = []
    if len(short_para_run) >= FRAGMENT_SHORT_PARA_MIN_RUN:
        report.hard_fails.append(
            Finding(
                display_path,
                short_para_run[0][0],
                "fragment_outline_wall",
                f"{len(short_para_run)} consecutive ultra-short pseudo-paragraphs: "
                f"{_compact_snippet(short_para_run[0][1], 56)}",
            )
        )

    # 2. Consecutive verbless/fragment short bullet walls or dense bold-label bullet walls
    frag_bullet_run: list[tuple[int, str]] = []
    bold_bullet_run: list[tuple[int, str]] = []

    def _flush_bullet_runs() -> None:
        nonlocal frag_bullet_run, bold_bullet_run
        if len(frag_bullet_run) >= FRAGMENT_BULLET_MIN_RUN:
            report.hard_fails.append(
                Finding(
                    display_path,
                    frag_bullet_run[0][0],
                    "fragment_outline_wall",
                    f"{len(frag_bullet_run)} consecutive fragmented short bullets: "
                    f"{_compact_snippet(frag_bullet_run[0][1], 56)}",
                )
            )
        elif len(bold_bullet_run) >= FRAGMENT_BOLD_BULLET_MIN_RUN:
            report.hard_fails.append(
                Finding(
                    display_path,
                    bold_bullet_run[0][0],
                    "fragment_outline_wall",
                    f"{len(bold_bullet_run)} consecutive short bold-label bullets: "
                    f"{_compact_snippet(bold_bullet_run[0][1], 56)}",
                )
            )
        frag_bullet_run = []
        bold_bullet_run = []

    for idx, line in enumerate(body.splitlines(), 1):
        m = UNORDERED_BULLET_RE.match(line)
        if m:
            raw_item = m.group(1).strip()
            # Exempt link-index navigation items
            if MD_LINK_PRESENCE_RE.search(raw_item):
                _flush_bullet_runs()
                continue
            item = re.sub(r"\s+", " ", _strip_link_targets(raw_item)).strip()
            if english:
                wc = len(EN_WORD.findall(item))
                is_frag = wc <= FRAGMENT_BULLET_EN_MAX and not re.search(r"[.!?]$", item)
                is_short_bold = bool(BOLD_LABEL_BULLET_RE.match(item)) and wc <= 15
            else:
                is_frag = len(item) <= FRAGMENT_BULLET_ZH_MAX and not re.search(r"[。！？；]$", item)
                is_short_bold = bool(BOLD_LABEL_BULLET_RE.match(item)) and len(item) <= 50
            if is_frag:
                frag_bullet_run.append((idx, item))
            else:
                if len(frag_bullet_run) >= FRAGMENT_BULLET_MIN_RUN:
                    _flush_bullet_runs()
                else:
                    frag_bullet_run = []
            if is_short_bold:
                bold_bullet_run.append((idx, item))
            else:
                if len(bold_bullet_run) >= FRAGMENT_BOLD_BULLET_MIN_RUN:
                    _flush_bullet_runs()
                else:
                    bold_bullet_run = []
        elif line.strip():
            _flush_bullet_runs()
    _flush_bullet_runs()


def _check_details_equation_tags(no_fences: str, display_path: str, report: FileReport) -> None:
    """Hard error: forbid numbered equations (\\tag{...}) inside <details>...</details> blocks."""
    lines = no_fences.splitlines()
    in_details = _mask_details_blocks_lines(lines)
    for idx, line in enumerate(lines):
        if not in_details[idx]:
            continue
        masked_line = _mask_inline_code_preserve_offsets(line)
        for m in TEX_TAG_RE.finditer(masked_line):
            report.hard_fails.append(
                Finding(
                    display_path,
                    idx + 1,
                    "details_numbered_equation_tag",
                    f"Numbered equation \\tag{{{m.group(1).strip()}}} forbidden inside <details> collapsible block",
                )
            )


def _check_p3_retired_symbols(body: str, display_path: str, report: FileReport) -> None:
    """Hard error: forbid P3 retired legacy symbols in non-Appendix-A math spans."""
    if not _is_pdf_compiled_doc(display_path):
        return
    if Path(display_path).name in P3_APPENDIX_A_FILENAMES:
        return
    for line_no, math_inner in _iter_math_spans(body):
        seen_on_span: set[str] = set()
        for m in P3_RETIRED_SYMBOL_RE.finditer(math_inner):
            sym = m.group(0)
            if sym in seen_on_span:
                continue
            seen_on_span.add(sym)
            report.hard_fails.append(
                Finding(
                    display_path,
                    line_no,
                    "p3_retired_symbol",
                    f"Retired P3 symbol {sym!r} in math (replace with Appendix A canonical notation): "
                    f"{_compact_snippet(math_inner, 60)}",
                )
            )


def _check_exercise_tag_namespace(
    no_fences: str,
    display_path: str,
    report: FileReport,
    *,
    v3_checks: bool,
    manifest: dict | None = None,
) -> None:
    if not v3_checks or not _is_exercise_doc(display_path):
        return
    eq_pat = _active_eq_prefix_pat(manifest)
    prefix_re = re.compile(rf"^(?:{eq_pat})$")
    tag_re = re.compile(rf"^(?:{eq_pat})-\d+[a-z]?$")
    is_capstone = Path(display_path).name == "capstones.md"
    for line_no, math_inner in _iter_math_spans(no_fences):
        for m in TEX_TAG_RE.finditer(math_inner):
            tag_val = m.group(1).strip()
            prefix = tag_val.split("-", 1)[0] if "-" in tag_val else ""
            prefix_ok = (prefix == "CAP") if is_capstone else prefix.startswith("S")
            valid = (
                prefix_ok
                and bool(prefix_re.fullmatch(prefix))
                and bool(tag_re.fullmatch(tag_val))
            )
            if not valid:
                expected_ns = "\\tag{CAP-<k>}" if is_capstone else "\\tag{S<c>-<k>}"
                report.hard_fails.append(
                    Finding(
                        display_path,
                        line_no,
                        "exercise_tag_namespace",
                        f"Standalone exercise book equation must use {expected_ns} namespace, got \\tag{{{tag_val}}}",
                    )
                )


def _check_antipattern_18(
    no_fences: str,
    display_path: str,
    report: FileReport,
    *,
    manifest: dict,
    v3_checks: bool,
    strict_pedagogy: bool,
) -> None:
    lines = no_fences.splitlines()
    enforce_v3_headings = v3_checks or strict_pedagogy or not _is_legacy_v2_baseline_file(display_path, manifest)
    is_layer1 = _is_layer1_chapter_doc(display_path)
    for idx, line in enumerate(lines, 1):
        hm = HEADING_RE.match(line)
        if hm:
            title = hm.group(2)
            # 18a: Backtick-wrapped TeX macros inside headings (always hard-fail)
            if HEADING_BACKTICK_TEX_RE.search(title):
                report.hard_fails.append(
                    Finding(
                        display_path,
                        idx,
                        "heading_backtick_tex",
                        f"Backtick-wrapped TeX command in heading: {_compact_snippet(title, 60)}",
                    )
                )
            if enforce_v3_headings:
                masked_title = _mask_code_and_math_on_line(title)
                # 18b: Bare '&' in headings (use 和/与/and instead)
                if HEADING_BARE_AMP_RE.search(masked_title):
                    report.hard_fails.append(
                        Finding(
                            display_path,
                            idx,
                            "heading_bare_ampersand",
                            f"Bare '&' in Markdown heading: {_compact_snippet(title, 60)}",
                        )
                    )
                # 18c: Hard calendar year (e.g. 2026) in Layer-1 chapter headings
                if is_layer1:
                    ym = HEADING_HARD_YEAR_RE.search(masked_title)
                    if ym:
                        report.hard_fails.append(
                            Finding(
                                display_path,
                                idx,
                                "heading_hard_year",
                                f"Hardcoded calendar year {ym.group(0)!r} in Layer-1 heading: {_compact_snippet(title, 60)}",
                            )
                        )
        # 18d: 1-3 space nested unordered bullet under ordered list (Python-Markdown requires 4 spaces)
        if enforce_v3_headings and idx >= 2 and ORDERED_LIST_ITEM_RE.match(lines[idx - 2]) and BAD_NESTED_BULLET_RE.match(line):
            report.hard_fails.append(
                Finding(
                    display_path,
                    idx,
                    "ordered_list_indent_2sp",
                    f"Nested bullet under ordered list must use 4-space indent: {_compact_snippet(line, 60)}",
                )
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
    stripped = _replace_markdown_links(text, preserve_offsets=False)
    return URL_RE.sub("", stripped)


def _mask_inline_atoms_and_links_preserve_offsets(text: str) -> str:
    """Mask inline math/code and markdown link targets with spaces preserving offsets."""
    masked = EN_INLINE_ATOM.sub(lambda m: _mask_spaces_preserve_newlines(m.group(0)), text)
    masked = _replace_markdown_links(masked, preserve_offsets=True)
    masked = URL_RE.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _is_prose_paragraph(block: str) -> bool:
    raw_nonempty = [ln for ln in block.splitlines() if ln.strip()]
    if not raw_nonempty:
        return False
    if all(ln.startswith(("    ", "\t")) for ln in raw_nonempty):
        return False
    lines = [ln.strip() for ln in raw_nonempty]
    first = lines[0]
    if re.match(
        r"^(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~|\$\$|<|!\[|🌐|---+$|\*\*\*+$|___+$)",
        first,
    ):
        return False
    if len(lines) == 2 and re.fullmatch(r"(?:={3,}|-{3,})", lines[1]):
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


def _iter_balanced_parentheticals(block: str, open_ch: str, close_ch: str):
    stack: list[int] = []
    for idx, ch in enumerate(block):
        if ch == open_ch:
            stack.append(idx)
        elif ch == close_ch and stack:
            start = stack.pop()
            yield start, block[start + 1 : idx]


def _iter_fullwidth_parentheticals(block: str):
    yield from _iter_balanced_parentheticals(block, "（", "）")


def _iter_ascii_parentheticals_top_level(block: str):
    """Yield (start, inner) for top-level balanced ASCII (...) spans on pre-masked prose."""
    depth = 0
    start = 0
    for idx, ch in enumerate(block):
        if ch == "(":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0:
                yield start, block[start + 1 : idx]


def _compact_snippet(text: str, limit: int = 72) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def english_paragraph_length(visible: str) -> tuple[int, int]:
    prose = EN_INLINE_ATOM.sub(" item ", visible)
    words = len(EN_WORD.findall(prose))
    prose = EN_ABBR_RE.sub("abbr", prose)
    sentences = sum(bool(part.strip()) for part in re.split(r"[.!?]+(?=\s|$)", prose))
    return words, sentences


def _mask_details_blocks_lines(lines: list[str]) -> list[bool]:
    """Return per-line boolean indicating whether the line is inside `<details>...</details>`."""
    in_details: list[bool] = []
    depth = 0
    for line in lines:
        opens = len(DETAILS_OPEN_RE.findall(line))
        closes = len(DETAILS_CLOSE_RE.findall(line))
        inside_now = depth > 0 or opens > 0
        in_details.append(inside_now)
        depth = max(0, depth + opens - closes)
    return in_details


def _evaluate_pedagogy_gates(
    body: str,
    display_path: str,
    report: FileReport,
    *,
    english: bool,
    strict_pedagogy: bool,
    g1_min_coverage_pct: float = G1_DEFAULT_MIN_COVERAGE_PCT,
    g2_max_no_figure_han: int = G2_DEFAULT_MAX_NO_FIGURE_HAN,
) -> None:
    """Compute G1 (formula symbol coverage), G2 (no-figure Han wall), G5 (emoji), G7 (EOL API table)."""
    report.strict_pedagogy = strict_pedagogy
    lines = body.splitlines()
    in_details = _mask_details_blocks_lines(lines)

    # --- G1: Display formula adjacent symbol explanation coverage (main body outside <details>) ---
    disp_blocks: list[tuple[int, int]] = []  # (start_idx_0, end_idx_0) inclusive
    in_disp = False
    disp_start = 0
    for idx, line in enumerate(lines):
        if in_details[idx]:
            if in_disp:
                in_disp = False
            continue
        stripped = line.strip()
        if stripped == "$$":
            if not in_disp:
                in_disp = True
                disp_start = idx
            else:
                in_disp = False
                disp_blocks.append((disp_start, idx))
            continue
        if in_disp:
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            disp_blocks.append((idx, idx))

    g1_total = len(disp_blocks)
    g1_explained = 0
    g1_unexplained_lines: list[int] = []
    for start_i, end_i in disp_blocks:
        explained = False
        inspected_nonempty = 0
        for look_i in range(end_i + 1, min(len(lines), end_i + 20)):
            if in_details[look_i]:
                continue
            cand = lines[look_i].strip()
            if not cand:
                continue
            if HEADING_RE.match(cand) or cand.startswith("$$"):
                break
            inspected_nonempty += 1
            if G1_SYMBOL_TABLE_HEADER_RE.match(cand):
                explained = True
                break
            if G1_SYMBOL_CUE_RE.search(cand) and ("$" in cand or "`" in cand or "：" in cand or ":" in cand):
                explained = True
                break
            if re.match(r"^(?:>\s*)?[-*+]\s+\$[^$]+\$", cand):
                explained = True
                break
            if inspected_nonempty >= 8:
                break
        if explained:
            g1_explained += 1
        else:
            g1_unexplained_lines.append(start_i + 1)

    g1_cov = 100.0 if g1_total == 0 else round(100.0 * g1_explained / g1_total, 1)
    report.pedagogy_telemetry["g1_total_formulas"] = g1_total
    report.pedagogy_telemetry["g1_explained_formulas"] = g1_explained
    report.pedagogy_telemetry["g1_coverage_pct"] = g1_cov
    if g1_total > 0 and g1_cov < g1_min_coverage_pct:
        f_g1 = Finding(
            display_path,
            g1_unexplained_lines[0],
            "g1_formula_symbol_coverage",
            f"adjacent symbol explanation coverage {g1_explained}/{g1_total} ({g1_cov:.1f}%) "
            f"< {g1_min_coverage_pct:.1f}%",
        )
        report.pedagogy_findings.append(f_g1)
        if strict_pedagogy:
            report.hard_fails.append(f_g1)

    # --- G2: Consecutive no-figure Han character wall (>2500 Han chars outside <details>) ---
    max_run = 0
    wall_count = 0
    if not english:
        run_han = 0
        run_start_line = 1
        run_flagged = False
        for idx, line in enumerate(lines):
            if in_details[idx]:
                continue
            if G2_VISUAL_BREAK_RE.search(line):
                if run_han > g2_max_no_figure_han:
                    wall_count += 1
                    f_g2 = Finding(
                        display_path,
                        run_start_line,
                        "g2_no_figure_wall",
                        f"{run_han} consecutive Han chars without figure/visual "
                        f"(lines {run_start_line}..{idx + 1}, limit {g2_max_no_figure_han})",
                    )
                    report.pedagogy_findings.append(f_g2)
                    if strict_pedagogy:
                        report.hard_fails.append(f_g2)
                run_han = 0
                run_start_line = idx + 2
                run_flagged = False
                continue
            han_cnt = len(MATH_HAN_RE.findall(line))
            if han_cnt > 0 and run_han == 0:
                run_start_line = idx + 1
            run_han += han_cnt
            if run_han > max_run:
                max_run = run_han
        if run_han > g2_max_no_figure_han and not run_flagged:
            wall_count += 1
            f_g2 = Finding(
                display_path,
                run_start_line,
                "g2_no_figure_wall",
                f"{run_han} consecutive Han chars without figure/visual "
                f"(lines {run_start_line}..{len(lines)}, limit {g2_max_no_figure_han})",
            )
            report.pedagogy_findings.append(f_g2)
            if strict_pedagogy:
                report.hard_fails.append(f_g2)

    report.pedagogy_telemetry["g2_max_no_figure_han"] = max_run
    report.pedagogy_telemetry["g2_wall_count"] = wall_count

    # --- G5: Decorative Emoji count (exempting 🌐 language bar and ★/☆ stars) ---
    emoji_hits = list(G5_DECORATIVE_EMOJI_RE.finditer(body))
    report.pedagogy_telemetry["g5_decorative_emoji"] = len(emoji_hits)
    if emoji_hits:
        first_line = _line_number_at(body, emoji_hits[0].start())
        sample = "".join(m.group(0) for m in emoji_hits[:8])
        f_g5 = Finding(
            display_path,
            first_line,
            "g5_decorative_emoji",
            f"{len(emoji_hits)} decorative emoji(s) found (sample: {sample})",
        )
        report.pedagogy_findings.append(f_g5)
        if strict_pedagogy:
            report.hard_fails.append(f_g5)

    # --- G7: EOL / discontinued APIs inside active (non-<details>) Markdown tables ---
    g7_hits = 0
    in_eol_heading = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        hm = HEADING_RE.match(stripped)
        if hm:
            in_eol_heading = bool(G7_EOL_EXEMPT_ROW_RE.search(hm.group(2)))
            continue
        if in_details[idx] or in_eol_heading:
            continue
        if not stripped.startswith("|"):
            continue
        if G7_EOL_EXEMPT_ROW_RE.search(stripped):
            continue
        for m in G7_EOL_API_RE.finditer(stripped):
            g7_hits += 1
            f_g7 = Finding(
                display_path,
                idx + 1,
                "g7_eol_api_active_table",
                f"Discontinued/EOL API {m.group(0)!r} in active (non-<details>) table: "
                f"{_compact_snippet(stripped, 64)}",
            )
            report.pedagogy_findings.append(f_g7)
            if strict_pedagogy:
                report.hard_fails.append(f_g7)
    report.pedagogy_telemetry["g7_eol_api_active_table"] = g7_hits


def lint_text(
    text: str,
    display_path: str,
    *,
    english: bool = False,
    manifest: dict | None = None,
    thresholds: LintThresholds | None = None,
    strict_pedagogy: bool = False,
    v3_checks: bool | None = None,
    g1_min_coverage_pct: float = G1_DEFAULT_MIN_COVERAGE_PCT,
    g2_max_no_figure_han: int = G2_DEFAULT_MAX_NO_FIGURE_HAN,
) -> FileReport:
    cfg = manifest if manifest is not None else load_manifest()
    th = thresholds if thresholds is not None else LintThresholds.from_manifest(cfg)
    v3_on = _is_v3_or_v4_active(cfg) if v3_checks is None else bool(v3_checks)
    raw_bytes = len(text.encode("utf-8"))
    report = FileReport(path=display_path, size_bytes=raw_bytes)

    # Hard byte-size bloat gate (None/0 disables cap; otherwise enforces configured KiB limit)
    raw_hard_kb = cfg.get("chapter_hard_kb", 250)
    if raw_hard_kb not in (None, 0):
        hard_cap_bytes = int(raw_hard_kb) * 1024
        if hard_cap_bytes > 0 and raw_bytes > hard_cap_bytes:
            report.hard_fails.append(
                Finding(
                    display_path,
                    1,
                    "chapter_bloat_cap",
                    f"{raw_bytes / 1024:.1f} KB exceeds {hard_cap_bytes // 1024} KB hard cap",
                )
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
    body_no_links = _replace_markdown_links(body, preserve_offsets=True)
    body_no_urls = URL_RE.sub(lambda m: " " * len(m.group(0)), body_no_links)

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
    _check_p3_retired_symbols(body, display_path, report)
    _check_details_equation_tags(no_fences, display_path, report)
    _check_forbidden_zh_terms(no_fences, display_path, report, english=english)
    _check_hardcoded_pdf_page_counts(body, display_path, report)
    _check_table_bare_pipes(no_fences, display_path, report)
    _check_fragment_outline_wall(body, display_path, report, english=english)
    _check_exercise_tag_namespace(no_fences, display_path, report, v3_checks=v3_on, manifest=cfg)
    _check_antipattern_18(
        no_fences,
        display_path,
        report,
        manifest=cfg,
        v3_checks=v3_on,
        strict_pedagogy=strict_pedagogy,
    )

    # Three-tier paragraph, citation-wall & parenthetical checks
    for block_start, block in _iter_blocks(body):
        block_line = _line_number_at(body, block_start)
        is_prose = _is_prose_paragraph(block)
        visible = re.sub(r"\s+", " ", _strip_link_targets(block)).strip()

        if is_prose:
            if english:
                words, sentences = english_paragraph_length(visible)
                if words > th.hard_en_prose_word_limit:
                    report.hard_fails.append(
                        Finding(
                            display_path,
                            block_line,
                            "extreme_para_bloat",
                            f"{words} words exceeds {th.hard_en_prose_word_limit}-word anti-dump hard cap: "
                            f"{_compact_snippet(visible, 56)}",
                        )
                    )
                else:
                    long_para = words > th.en_prose_word_limit or (
                        words > th.en_single_sentence_word_limit and sentences == 1
                    )
                    if long_para:
                        detail = f"{words} words, {sentences} sentence(s)"
                        report.soft_counts["long_para"] += 1
                        report.soft_warnings.append(
                            Finding(display_path, block_line, "long_para", f"{detail}: {_compact_snippet(visible, 56)}")
                        )
            else:
                if len(visible) > th.hard_prose_char_limit:
                    report.hard_fails.append(
                        Finding(
                            display_path,
                            block_line,
                            "extreme_para_bloat",
                            f"{len(visible)} chars exceeds {th.hard_prose_char_limit}-char anti-dump hard cap: "
                            f"{_compact_snippet(visible, 56)}",
                        )
                    )
                elif len(visible) > th.prose_char_limit:
                    detail = f"{len(visible)} chars"
                    report.soft_counts["long_para"] += 1
                    report.soft_warnings.append(
                        Finding(display_path, block_line, "long_para", f"{detail}: {_compact_snippet(visible, 56)}")
                    )

            years = FOUR_DIGIT_YEAR_RE.findall(visible)
            unique_arxiv = set(ARXIV_ID_RE.findall(block))
            if len(unique_arxiv) >= th.hard_citation_wall_arxiv or (
                len(visible) > th.survey_wall_char_limit and len(years) >= th.hard_citation_wall_years
            ):
                report.hard_fails.append(
                    Finding(
                        display_path,
                        block_line,
                        "citation_dump_wall",
                        f"{len(visible)} chars, {len(years)} years, {len(unique_arxiv)} unique arXiv IDs",
                    )
                )
            elif (
                len(visible) > th.survey_wall_char_limit and len(years) >= th.survey_wall_min_years
            ) or len(unique_arxiv) >= th.survey_wall_min_arxiv:
                report.soft_counts["survey_wall"] += 1
                report.soft_warnings.append(
                    Finding(
                        display_path,
                        block_line,
                        "survey_wall",
                        f"{len(visible)} chars, {len(years)} years, {len(unique_arxiv)} unique arXiv IDs",
                    )
                )

        block_no_code = _mask_inline_code_preserve_offsets(block)
        for rel_start, _masked_inner in _iter_fullwidth_parentheticals(block_no_code):
            # Re-slice from original block using exact preserved offsets
            end_idx = rel_start + 1 + len(_masked_inner)
            raw_inner = block[rel_start + 1 : end_idx]
            visible_inner = re.sub(r"\s+", " ", _strip_link_targets(raw_inner)).strip()
            line_no = _line_number_at(body, block_start + rel_start)
            if len(visible_inner) > th.hard_paren_char_limit:
                report.hard_fails.append(
                    Finding(
                        display_path,
                        line_no,
                        "extreme_paren_bloat",
                        f"{len(visible_inner)} chars exceeds {th.hard_paren_char_limit}-char hard cap: "
                        f"（{_compact_snippet(visible_inner, 48)}）",
                    )
                )
            elif len(visible_inner) > th.paren_char_limit:
                report.soft_counts["long_paren"] += 1
                report.soft_warnings.append(
                    Finding(
                        display_path,
                        line_no,
                        "long_paren",
                        f"{len(visible_inner)} chars: （{_compact_snippet(visible_inner, 48)}）",
                    )
                )

        if english and is_prose:
            masked_block = _mask_inline_atoms_and_links_preserve_offsets(block)
            for rel_start, inner in _iter_ascii_parentheticals_top_level(masked_block):
                visible_inner = re.sub(r"\s+", " ", inner).strip()
                line_no = _line_number_at(body, block_start + rel_start)
                if len(visible_inner) > th.hard_paren_char_limit:
                    report.hard_fails.append(
                        Finding(
                            display_path,
                            line_no,
                            "extreme_paren_bloat",
                            f"{len(visible_inner)} chars exceeds {th.hard_paren_char_limit}-char hard cap: "
                            f"({_compact_snippet(visible_inner, 48)})",
                        )
                    )
                elif len(visible_inner) > th.paren_char_limit:
                    report.soft_counts["long_paren"] += 1
                    report.soft_warnings.append(
                        Finding(
                            display_path,
                            line_no,
                            "long_paren",
                            f"{len(visible_inner)} chars: ({_compact_snippet(visible_inner, 48)})",
                        )
                    )

        for m in NESTED_PAREN_RE.finditer(block_no_code):
            report.soft_counts["nested_paren"] += 1
            report.soft_warnings.append(
                Finding(
                    display_path,
                    _line_number_at(body, block_start + m.start()),
                    "nested_paren",
                    _compact_snippet(block[m.start() : m.end()], 60),
                )
            )

    for rule, key, pat in (
        ("speedrun", "speedrun", SPEEDRUN_JUMP_RE),
        ("alarmist", "alarmist", ALARMIST_PROHIBITION_RE),
        ("slang", "slang", COLLOQUIAL_SLANG_RE),
    ):
        for m in pat.finditer(body_no_urls):
            report.soft_counts[key] += 1
            report.soft_warnings.append(Finding(display_path, _line_number_at(body, m.start()), rule, m.group(0)))

    _evaluate_pedagogy_gates(
        body,
        display_path,
        report,
        english=english,
        strict_pedagogy=strict_pedagogy,
        g1_min_coverage_pct=g1_min_coverage_pct,
        g2_max_no_figure_han=g2_max_no_figure_han,
    )

    report.hard_fails.sort(key=lambda item: (item.line, item.rule))
    report.soft_warnings.sort(key=lambda item: (item.line, item.rule))
    report.pedagogy_findings.sort(key=lambda item: (item.line, item.rule))
    return report


def resolve_input_files(raw_paths: list[str], use_en: bool = False) -> list[Path]:
    if not raw_paths:
        target_dir = ROOT / ("chapters_en" if use_en else "chapters")
        files = [p for p in sorted(target_dir.glob("*.md")) if not p.name.startswith("._")]
        for extra_rel in ("ecosystem", "docs/extensions"):
            extra_dir = ROOT / extra_rel
            if not extra_dir.is_dir():
                continue
            for p in sorted(extra_dir.glob("*.md")):
                if p.name.startswith("._"):
                    continue
                if _is_english_target(p, False) == use_en:
                    files.append(p)
        return files
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        p = Path(raw)
        if not p.is_absolute():
            cand = Path.cwd() / p
            p = cand.resolve() if cand.exists() else (ROOT / p).resolve()
        if p.is_dir():
            children = [c for c in sorted(p.glob("*.md")) if not c.name.startswith("._")]
            if use_en and not p.name.endswith("_en"):
                en_children = [c for c in children if _is_english_target(c, False)]
                if en_children:
                    children = en_children
            for c in children:
                rp = c.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(c)
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    return files


def format_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _is_english_target(path: Path, explicit_en: bool) -> bool:
    if explicit_en:
        return True
    parts = path.resolve().parts
    if "chapters_en" in parts or "research_en" in parts:
        return True
    stem_u = path.stem.upper()
    return stem_u.endswith("_EN") or path.name.lower().endswith(".en.md")


def _resolve_strict_chapter_set(raw_items: list[str] | None, manifest: dict) -> set[str]:
    if not raw_items:
        return set()
    by_id = {str(ch["id"]): str(ch["file"]) for ch in authored_chapters(manifest)}
    tokens: set[str] = set()
    for raw in raw_items:
        for part in raw.split(","):
            item = part.strip()
            if not item:
                continue
            if item in by_id:
                fname = by_id[item]
                tokens.add(fname)
                tokens.add(f"chapters/{fname}")
                tokens.add(Path(fname).stem)
            else:
                p = Path(item)
                tokens.add(p.as_posix())
                tokens.add(p.name)
                tokens.add(p.stem)
    return tokens


def _matches_strict_chapter(path: Path, display_path: str, strict_tokens: set[str]) -> bool:
    if not strict_tokens:
        return False
    return (
        display_path in strict_tokens
        or path.name in strict_tokens
        or path.stem in strict_tokens
        or path.resolve().as_posix() in strict_tokens
    )


def print_summary(
    reports: list[FileReport],
    *,
    verbose: bool = False,
    paren_limit: int = PAREN_CHAR_LIMIT,
    show_pedagogy_telemetry: bool = True,
) -> None:
    hard_total = sum(len(r.hard_fails) for r in reports)
    soft_total = sum(len(r.soft_warnings) for r in reports)
    ped_total = sum(len(r.pedagogy_findings) for r in reports)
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
    if verbose and show_pedagogy_telemetry and ped_total:
        print(f"=== PEDAGOGY TELEMETRY DETAILS (G1/G2/G5/G7: {ped_total}) ===")
        for rep in reports:
            mode = "STRICT" if rep.strict_pedagogy else "TELEM"
            for item in rep.pedagogy_findings:
                print(f"  [{mode}] {item.path}:{item.line}: ({item.rule}) {item.detail}")
        print()
    paren_col = f">{paren_limit}()"
    if len(paren_col) > 6:
        paren_col = ">Par()"
    header = (
        f"{'File':<42} | {'KB':>5} | {'HARD':>4} | {'LongP':>5} | {paren_col:>6} | "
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
            f"{sc['long_para']:>5} | {sc['long_paren']:>6} | {sc['nested_paren']:>4} | "
            f"{sc['speedrun']:>4} | {sc['alarmist']:>4} | {sc['slang']:>4} | {sc['survey_wall']:>4}"
        )
    if show_pedagogy_telemetry and any(
        r.pedagogy_findings
        or r.pedagogy_telemetry["g1_total_formulas"] > 0
        or r.pedagogy_telemetry["g5_decorative_emoji"] > 0
        or r.pedagogy_telemetry["g7_eol_api_active_table"] > 0
        or r.pedagogy_telemetry["g2_wall_count"] > 0
        for r in reports
    ):
        p_header = (
            f"{'File':<42} | {'Mode':<6} | {'G1 Expl%':>9} | {'G2 MaxHan':>9} | "
            f"{'G2W':>3} | {'G5 Emj':>6} | {'G7 EOL':>6}"
        )
        print("\n=== PEDAGOGY TELEMETRY (G1/G2/G5/G7) ===")
        print(p_header)
        print("-" * len(p_header))
        for rep in reports:
            pt = rep.pedagogy_telemetry
            name = rep.path if len(rep.path) <= 42 else "…" + rep.path[-41:]
            mode = "STRICT" if rep.strict_pedagogy else "telem"
            g1_str = f"{pt['g1_coverage_pct']:5.1f}%" if pt["g1_total_formulas"] else "   n/a"
            print(
                f"{name:<42} | {mode:<6} | {g1_str:>9} | {int(pt['g2_max_no_figure_han']):>9} | "
                f"{int(pt['g2_wall_count']):>3} | {int(pt['g5_decorative_emoji']):>6} | "
                f"{int(pt['g7_eol_api_active_table']):>6}"
            )
    if soft_total > 0 and not verbose:
        print(
            f"Note: {soft_total} soft editorial warning(s) recorded as telemetry "
            "(pass --verbose to inspect lines, or --fail-on-soft to gate on soft warnings)."
        )


def _build_thresholds_from_args(base: LintThresholds, args: argparse.Namespace) -> LintThresholds:
    def _pick(val: int | None, fallback: int, name: str) -> int:
        return _coerce_positive_int(val, name) if val is not None else fallback

    return LintThresholds(
        prose_char_limit=_pick(args.max_zh_chars, base.prose_char_limit, "prose_char_limit"),
        hard_prose_char_limit=_pick(args.hard_zh_chars, base.hard_prose_char_limit, "hard_prose_char_limit"),
        en_prose_word_limit=_pick(args.max_en_words, base.en_prose_word_limit, "en_prose_word_limit"),
        en_single_sentence_word_limit=_pick(
            args.max_en_single_sentence_words,
            base.en_single_sentence_word_limit,
            "en_single_sentence_word_limit",
        ),
        hard_en_prose_word_limit=_pick(args.hard_en_words, base.hard_en_prose_word_limit, "hard_en_prose_word_limit"),
        paren_char_limit=_pick(args.max_paren_chars, base.paren_char_limit, "paren_char_limit"),
        hard_paren_char_limit=_pick(args.hard_paren_chars, base.hard_paren_char_limit, "hard_paren_char_limit"),
        survey_wall_char_limit=base.survey_wall_char_limit,
        survey_wall_min_years=_pick(args.survey_wall_years, base.survey_wall_min_years, "survey_wall_min_years"),
        survey_wall_min_arxiv=_pick(args.survey_wall_arxiv, base.survey_wall_min_arxiv, "survey_wall_min_arxiv"),
        hard_citation_wall_arxiv=_pick(
            args.hard_citation_wall_arxiv, base.hard_citation_wall_arxiv, "hard_citation_wall_arxiv"
        ),
        hard_citation_wall_years=_pick(
            args.hard_citation_wall_years, base.hard_citation_wall_years, "hard_citation_wall_years"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--en", action="store_true", help="Force English linting rules")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce all hard-fail & anti-dump gates (soft editorial warnings remain non-blocking telemetry)",
    )
    parser.add_argument(
        "--fail-on-soft",
        action="store_true",
        help="Return exit code 1 if any soft editorial warning is emitted",
    )
    parser.add_argument(
        "--max-soft-warnings",
        type=int,
        default=None,
        help="Return exit code 1 if total soft warnings exceed this non-negative integer budget",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--max-zh-chars", type=int, default=None)
    parser.add_argument("--hard-zh-chars", type=int, default=None)
    parser.add_argument("--max-en-words", type=int, default=None)
    parser.add_argument("--max-en-single-sentence-words", type=int, default=None)
    parser.add_argument("--hard-en-words", type=int, default=None)
    parser.add_argument("--max-paren-chars", type=int, default=None)
    parser.add_argument("--hard-paren-chars", type=int, default=None)
    parser.add_argument("--survey-wall-years", type=int, default=None)
    parser.add_argument("--survey-wall-arxiv", type=int, default=None)
    parser.add_argument("--hard-citation-wall-arxiv", type=int, default=None)
    parser.add_argument("--hard-citation-wall-years", type=int, default=None)
    parser.add_argument(
        "--strict-chapters",
        action="append",
        default=None,
        help=(
            "Promote G1/G2/G5/G7 pedagogy telemetry findings to hard failures for refactored chapters "
            "(accepts chapter IDs or filenames; repeat flag or pass comma-separated list)."
        ),
    )
    parser.add_argument(
        "--no-pedagogy-telemetry",
        action="store_true",
        help="Suppress the G1/G2/G5/G7 pedagogy telemetry summary table.",
    )
    parser.add_argument(
        "--g1-min-coverage",
        type=float,
        default=G1_DEFAULT_MIN_COVERAGE_PCT,
        help="Minimum G1 adjacent formula symbol explanation coverage percentage (default: 80.0).",
    )
    parser.add_argument(
        "--v3-checks",
        action="store_true",
        help=(
            "Force-enable v3 strict rules (exercise \\tag{S<c>-<k>} namespace isolation and "
            "anti-pattern #18 heading/indent checks across all files) even before v3_architecture.active is true."
        ),
    )
    parser.add_argument(
        "--g2-max-no-figure-han",
        type=int,
        default=G2_DEFAULT_MAX_NO_FIGURE_HAN,
        help="Maximum consecutive Han characters without a figure/visual break (default: 2500).",
    )
    args = parser.parse_args(argv)

    if args.max_soft_warnings is not None and args.max_soft_warnings < 0:
        print("style_lint error: --max-soft-warnings must be >= 0.", file=sys.stderr)
        return 2

    try:
        manifest = load_manifest()
        thresholds = _build_thresholds_from_args(LintThresholds.from_manifest(manifest), args)
        targets = resolve_input_files(args.files, use_en=args.en)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"style_lint error: {exc}", file=sys.stderr)
        return 2

    if not targets:
        print("style_lint error: no Markdown files found.", file=sys.stderr)
        return 2
    strict_tokens = _resolve_strict_chapter_set(args.strict_chapters, manifest)
    reports = [
        lint_text(
            path.read_text(encoding="utf-8"),
            format_rel(path),
            english=_is_english_target(path, args.en),
            manifest=manifest,
            thresholds=thresholds,
            strict_pedagogy=_matches_strict_chapter(path, format_rel(path), strict_tokens),
            v3_checks=True if args.v3_checks else None,
            g1_min_coverage_pct=args.g1_min_coverage,
            g2_max_no_figure_han=args.g2_max_no_figure_han,
        )
        for path in targets
    ]
    print_summary(
        reports,
        verbose=args.verbose,
        paren_limit=thresholds.paren_char_limit,
        show_pedagogy_telemetry=not args.no_pedagogy_telemetry,
    )
    hard_total = sum(len(r.hard_fails) for r in reports)
    soft_total = sum(len(r.soft_warnings) for r in reports)
    if hard_total > 0:
        return 1
    if args.fail_on_soft and soft_total > 0:
        return 1
    if args.max_soft_warnings is not None and soft_total > args.max_soft_warnings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
