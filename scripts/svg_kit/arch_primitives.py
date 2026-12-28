"""Native bilingual system architecture SVG layout engine (svg_kit v2).

Designed for producing publication-grade dual-language (zh / en) system architecture
diagrams and multi-system topology comparisons at fixed canvas width W = 1140.0 px.

Core guarantees:
- Native bilingual literal T(zh, en) with automatic ASCII pass-through via pick_text().
- Language-aware typography:
    * zh strictly reuses layouts.FONT_SANS / FONT_SERIF / FONT_MONO so build_pdf.py's
      STHeiti font sanitization applies automatically (zero Kangxi radical corruption).
    * en uses FONT_SANS_EN = "'Inter', 'Helvetica Neue', 'Arial', sans-serif" and FONT_MONO.
- Hard typography & hygiene floors:
    * Body copy >= 10.5 px; labels / tensor pills / badges >= 9.5 px (never < 9.5 px).
    * Zero circled digits (U+2460..U+2473).
    * Automatic brace-math (_{...} / ^{...}) sub/sup <tspan> rendering without corrupting
      snake_case identifiers; explicit math_sub_sup=True also supported.
- Unified 5-role + 3-line visual grammar (ARCH_PALETTE + draw_bus_arrow):
    * Roles: input, encode, backbone, decode, output (+ accent_red, accent_green).
    * Lines: data (solid + tensor pill), control (green dashed), interrupt (red dashed).
    * Orthogonal L / Z / U-detour routing with obstacle-aware label/pill collision avoidance.
- Two high-level declarative layout engines (default width = 1140.0 px):
    * ArchBlockDiagram    — end-to-end single flagship system anatomy with SubsystemGroups,
                            Max-Width-of-Both column allocation, dynamic per-language wrapping,
                            auto multi-port distribution, legend bar, and takeaway footer.
    * ArchTopologyCompare — 2–4 system family comparison in horizontal multi-lane mode
                            ("lanes") or side-by-side column topology mode ("columns"),
                            plus optional bottom comparison dimension matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Literal, Sequence, Union
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

from .layouts import (
    FONT_MONO,
    FONT_SANS,
    FONT_SERIF,
    PALETTE,
    SAFETY_MARGIN,
    SvgCanvas,
    _fmt,
    _render_math_inline_tspans,
    estimate_text_width,
    validate_svg_xml,
    wrap_text,
)

# ---------------------------------------------------------------------------
# Typography, Hygiene Constants & Bilingual Primitives
# ---------------------------------------------------------------------------

DEFAULT_ARCH_WIDTH: float = 1140.0
MIN_BODY_FONT_SIZE: float = 10.5
MIN_LABEL_FONT_SIZE: float = 9.5

FONT_SANS_ZH: str = FONT_SANS
FONT_SANS_EN: str = "'Inter', 'Helvetica Neue', 'Arial', sans-serif"
FONT_SERIF_ZH: str = FONT_SERIF
FONT_SERIF_EN: str = "Georgia, 'Times New Roman', serif"

CIRCLED_DIGIT_RE = re.compile(r"[\u2460-\u2473]")
CJK_RE = re.compile(r"[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]")
_BRACE_MATH_RE = re.compile(r"(?:_\{([^{}]+)\}|\^\{([^{}]+)\})")

ARCH_BANNED_TERMS: tuple[str, ...] = (
    "踩坑",
    "喂给",
    "硬核",
    "兜底",
    "鲁棒",
    "词元",
    "批大小",
    "倒置缩放",
)


@dataclass(frozen=True)
class T:
    """Native bilingual text pair with language selection."""

    zh: str
    en: str

    def pick(self, lang: str = "zh") -> str:
        if lang == "zh":
            return self.zh
        if lang == "en":
            return self.en
        raise ValueError(f"Unsupported language {lang!r}; expected 'zh' or 'en'.")

    def __str__(self) -> str:
        return self.zh


BilingualText = Union[T, str]


# ASCII comparators are rendered as the single glyphs U+2265 / U+2264 (never split from the
# following number). ``<PAD>=0.5``-style angle-bracket tokens are protected from the rewrite.
_COMPARATOR_RE = re.compile(r"(<[A-Za-z_|]+>=)|>=|<=")


def normalize_comparators(text: str) -> str:
    """Rewrite ASCII ``>=`` / ``<=`` as ``\u2265`` / ``\u2264`` (U+2265 / U+2264)."""
    if ">=" not in text and "<=" not in text:
        return text
    return _COMPARATOR_RE.sub(lambda m: m.group(1) or ("\u2265" if m.group(0) == ">=" else "\u2264"), text)


def pick_text(val: BilingualText | None, lang: str = "zh") -> str:
    """Resolve a bilingual literal T(zh, en) or pass through a plain string."""
    if val is None:
        return ""
    if isinstance(val, T):
        return normalize_comparators(val.pick(lang))
    return normalize_comparators(str(val))


def pick_both(val: BilingualText | None) -> tuple[str, str]:
    """Return (zh, en) string pair for dual-language layout sizing."""
    if val is None:
        return ("", "")
    if isinstance(val, T):
        return (normalize_comparators(val.zh), normalize_comparators(val.en))
    s = normalize_comparators(str(val))
    return (s, s)


def font_family_for(lang: str = "zh", *, mono: bool = False, serif: bool = False) -> str:
    """Return language-aware font-family string compliant with PDF font sanitization."""
    if mono:
        return FONT_MONO
    if lang == "en":
        return FONT_SERIF_EN if serif else FONT_SANS_EN
    return FONT_SERIF_ZH if serif else FONT_SANS_ZH


def _strip_math_markup(text: str) -> str:
    """Strip _{...} / ^{...} braces so width estimation reflects visible glyphs."""
    return _BRACE_MATH_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)


def _render_brace_math_tspans(
    text: str,
    size: float,
    *,
    line_x: float | None = None,
    line_dy: float | None = None,
    prev_end_dy: float = 0.0,
) -> tuple[str, float]:
    """Render only explicit _{...} / ^{...} scripts so snake_case identifiers stay intact."""
    matches = list(_BRACE_MATH_RE.finditer(text))
    if not matches:
        safe = xml_escape(text) if text else "&#160;"
        if line_x is not None:
            dy_val = 0.0 if line_dy is None else (line_dy - prev_end_dy)
            return f'<tspan x="{_fmt(line_x)}" dy="{_fmt(dy_val)}">{safe}</tspan>', 0.0
        return safe, 0.0

    sub_y = round(size * 0.25, 2)
    sup_y = -round(size * 0.34, 2)
    parts: list[str] = []
    cur_y = 0.0
    pos = 0
    first_span = True

    def _emit(seg: str, target_y: float, is_script: bool) -> None:
        nonlocal cur_y, first_span
        attrs: list[str] = []
        if first_span and line_x is not None:
            attrs.append(f'x="{_fmt(line_x)}"')
            base_dy = 0.0 if line_dy is None else (line_dy - prev_end_dy)
            attrs.append(f'dy="{_fmt(base_dy + target_y)}"')
            cur_y = target_y
            first_span = False
        else:
            delta = target_y - cur_y
            if abs(delta) > 1e-4:
                attrs.append(f'dy="{_fmt(delta)}"')
            cur_y = target_y
            first_span = False
        if is_script:
            attrs.append('font-size="75%"')
        attr_s = (" " + " ".join(attrs)) if attrs else ""
        parts.append(f"<tspan{attr_s}>{xml_escape(seg)}</tspan>")

    for m in matches:
        if m.start() > pos:
            _emit(text[pos : m.start()], 0.0, False)
        sub_tok = m.group(1)
        sup_tok = m.group(2)
        if sub_tok is not None:
            _emit(sub_tok, sub_y, True)
        elif sup_tok is not None:
            _emit(sup_tok, sup_y, True)
        pos = m.end()

    if pos < len(text):
        _emit(text[pos:], 0.0, False)

    return "".join(parts), cur_y


def measure_text(
    text: BilingualText | None,
    lang: str = "zh",
    *,
    font_size: float = 11.0,
    mono: bool = False,
    bold: bool = False,
    safety: float | None = None,
) -> float:
    """Language-aware pixel width estimate with slightly tighter EN margin & math strip."""
    raw = pick_text(text, lang)
    if not raw:
        return 0.0
    clean = _strip_math_markup(raw)
    if safety is None:
        # Latin/Inter metrics are slightly narrower than worst-case CJK fallback
        safety = 1.18 if lang == "en" else SAFETY_MARGIN
    return estimate_text_width(clean, font_size, mono=mono, bold=bold, safety=safety)


def measure_max_width(
    text: BilingualText | None,
    *,
    font_size: float = 11.0,
    mono: bool = False,
    bold: bool = False,
) -> float:
    """Compute Max-Width-of-Both: max(measure_zh, measure_en) for bilingual layout stability."""
    if text is None:
        return 0.0
    zh_s, en_s = pick_both(text)
    w_zh = measure_text(zh_s, "zh", font_size=font_size, mono=mono, bold=bold)
    w_en = measure_text(en_s, "en", font_size=font_size, mono=mono, bold=bold)
    return max(w_zh, w_en)


_NO_BREAK_START_ARCH = set("，。、；：！？）】》」』%.,;:!?)")
_OPEN_BRACKETS_ARCH = set("（([【《「『")
_TRAILING_PUNCT_ARCH_RE = re.compile(r"[，。、；：！？）】》」』.,;:!?)\s]+$")
_HAN_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
# Protected (never line-broken) spans, tried in this order at each position:
#   1. short parenthetical / tuple groups, e.g. "（禁 ZeRO-3）", "(B,50-86, 512)", "(80ms)";
#   2. [Han word | identifier] + number + unit, with optional leading bracket / comparator / sign;
#   3. comparator or sign glued to its number (">= 12.5", "-286");
#   4. standalone two-character Chinese technical words.
_HAN_WORDS_PROTECTED: tuple[str, ...] = (
    "前瞻", "拼接", "补零", "环队", "无锁", "声学", "码本", "实时", "因果", "采样",
    "视频", "静音", "时间", "生成", "语音", "注意", "阶段", "全局", "严格", "模态",
    "原生", "显式", "兼顾", "缓冲", "热词",
)
_UNITS_RE = (
    r"kHz|Hz|ms|kbps|bps|GiB|MiB|fps|FPS|tok/s|min|b/fr|bit/帧|层|%|dB|"
    r"tokens?(?![A-Za-z0-9_])|tok(?![A-Za-z0-9_/])|(?:B|M)(?![A-Za-z0-9_])"
)
_CMP_RE = r"(?:(?<![\w])(?:>=|<=|[≤≥≈~±])|(?<![\w\-=])[<>])\s?"
_SIGN_RE = r"(?<![\w=:/,])[\-−]"
_OPEN_RE = r"[(\[（]"
_NUM_UNIT_CORE = (
    rf"(?:{_OPEN_RE})?(?:{_CMP_RE})?(?:{_SIGN_RE})?\d+(?:[.,\-–]\d+)?\s*(?:{_UNITS_RE})[)）]?"
)
_NUM_UNIT_TOKEN_RE = re.compile(
    r"[（(][^（）()\n]{1,14}[）)]"
    rf"|(?:(?:{'|'.join(_HAN_WORDS_PROTECTED)})[ ]?|[A-Za-z]+\d[ ])?{_NUM_UNIT_CORE}"
    rf"|(?:{_CMP_RE}(?:{_SIGN_RE})?|{_SIGN_RE})\d+(?:[.,]\d+)?"
    rf"|{'|'.join(_HAN_WORDS_PROTECTED)}"
)


def _is_wide_char_arch(ch: str) -> bool:
    code = ord(ch)
    return (
        0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
        or 0x3000 <= code <= 0x303F
    )


def _tokenize_plain_arch(seg: str) -> list[str]:
    """Split a non-protected text slice into wrappable tokens (CJK per-char, Latin per-word)."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in seg:
        if _is_wide_char_arch(ch):
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            tokens.append(ch)
        elif ch == " ":
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            tokens.append(" ")
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _tokenize_for_wrap_arch(line: str) -> list[str]:
    """Tokenize text while keeping number+unit spans atomic (no break between number and unit)."""
    tokens: list[str] = []
    pos = 0
    for m in _NUM_UNIT_TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.extend(_tokenize_plain_arch(line[pos : m.start()]))
        tokens.append(m.group(0))
        pos = m.end()
    if pos < len(line):
        tokens.extend(_tokenize_plain_arch(line[pos:]))
    return tokens


def _is_single_han_orphan(line: str) -> bool:
    """Return True if a wrapped final line contains only a single Han character (+ optional trailing punct)."""
    s = line.strip()
    if not s:
        return False
    core = _TRAILING_PUNCT_ARCH_RE.sub("", s)
    return len(core) == 1 and bool(_HAN_CHAR_RE.match(core))


def _fix_zh_orphan_last_line(
    para_lines: list[str],
    effective_max: float,
    *,
    font_size: float,
    mono: bool,
    bold: bool,
    safety: float,
) -> list[str]:
    """Eliminate single-character Chinese orphan on the final line of a wrapped paragraph."""
    if len(para_lines) < 2 or not _is_single_han_orphan(para_lines[-1]):
        return para_lines

    prev = para_lines[-2]
    last = para_lines[-1]

    # Strategy 1: borrow 1 logical token (plus attached open-bracket or trailing '/') from prev line
    prev_tokens = _tokenize_for_wrap_arch(prev)
    while prev_tokens and prev_tokens[-1] == " ":
        prev_tokens.pop()

    if len(prev_tokens) >= 2:
        borrow: list[str] = []
        tok = prev_tokens.pop()
        borrow.insert(0, tok)
        # If the borrowed token is punctuation like '/' or '-', also pull the token right before it
        if tok in {"/", "-", "–", "·"} and len(prev_tokens) >= 2:
            borrow.insert(0, prev_tokens.pop())
        # Never strand an opening bracket at the end of prev line
        while prev_tokens and prev_tokens[-1] in _OPEN_BRACKETS_ARCH and len(prev_tokens) >= 2:
            borrow.insert(0, prev_tokens.pop())

        cand_prev = "".join(prev_tokens).rstrip()
        # Preserve original joining (no extra space between Han chars; space if Latin-to-Latin)
        borrowed_str = "".join(borrow).lstrip()
        cand_last = borrowed_str + last.lstrip()

        if (
            cand_prev
            and not _is_single_han_orphan(cand_prev)
            and estimate_text_width(_strip_math_markup(cand_last), font_size, mono=mono, bold=bold, safety=safety)
            <= effective_max
        ):
            out = list(para_lines)
            out[-2] = cand_prev
            out[-1] = cand_last
            return out

    # Strategy 2: safely merge into prev line only if real rendered width still fits comfortably
    merged = prev.rstrip() + last.lstrip()
    if estimate_text_width(_strip_math_markup(merged), font_size, mono=mono, bold=bold, safety=1.08) <= effective_max:
        out = list(para_lines[:-1])
        out[-1] = merged
        return out

    return para_lines


def wrap_text_lang(
    text: BilingualText | None,
    max_width: float,
    lang: str = "zh",
    *,
    font_size: float = 10.5,
    mono: bool = False,
    bold: bool = False,
    safety: float | None = None,
) -> list[str]:
    """Wrap bilingual text safely with number+unit protection and Chinese orphan avoidance."""
    raw = pick_text(text, lang)
    if not raw:
        return []
    if safety is None:
        safety = 1.16 if lang == "en" else 1.22
    effective_max = max(max_width, font_size * 3.0)
    out: list[str] = []
    for raw_para in raw.split("\n"):
        if not raw_para:
            out.append("")
            continue
        if estimate_text_width(_strip_math_markup(raw_para), font_size, mono=mono, bold=bold, safety=safety) <= effective_max:
            out.append(raw_para)
            continue
        tokens = _tokenize_for_wrap_arch(raw_para)
        para_lines: list[str] = []
        cur = ""
        for tok in tokens:
            if not cur and tok == " ":
                continue
            cand = cur + tok
            if estimate_text_width(_strip_math_markup(cand), font_size, mono=mono, bold=bold, safety=safety) <= effective_max:
                cur = cand
            else:
                if cur and (tok in _NO_BREAK_START_ARCH or (tok and tok[0] in _NO_BREAK_START_ARCH)):
                    cur = cand
                    continue
                if cur:
                    # Avoid leaving a dangling opening bracket at line end
                    if len(cur) >= 2 and cur[-1] in _OPEN_BRACKETS_ARCH:
                        dangling = cur[-1]
                        para_lines.append(cur[:-1].rstrip())
                        cur = dangling + ("" if tok == " " else tok)
                    else:
                        para_lines.append(cur.rstrip())
                        cur = "" if tok == " " else tok
                else:
                    cur = "" if tok == " " else tok
                # Hard-split an extra-long unbroken token (e.g. long URL/tensor shape)
                while (
                    estimate_text_width(_strip_math_markup(cur), font_size, mono=mono, bold=bold, safety=safety)
                    > effective_max
                    and len(cur) > 4
                ):
                    est = estimate_text_width(_strip_math_markup(cur), font_size, mono=mono, bold=bold, safety=safety)
                    cut = max(3, min(len(cur) - 1, int(len(cur) * effective_max / est)))
                    # Prefer breaking cleanly right after a delimiter (comma/slash/hyphen) when available
                    delim_cut = -1
                    for sep in (",", "/", "-", "·"):
                        pos_sep = cur.rfind(sep, 3, cut + 1)
                        if pos_sep >= 3 and pos_sep + 1 < len(cur):
                            delim_cut = max(delim_cut, pos_sep + 1)
                    if delim_cut >= 3:
                        cut = delim_cut
                    # Never leave a closing bracket or forbidden line-start punctuation at the start of the next line
                    while cut > 3 and cut < len(cur) and cur[cut] in _NO_BREAK_START_ARCH:
                        cut -= 1
                    if cut < len(cur) and cur[cut] in _NO_BREAK_START_ARCH:
                        # Token cannot be split without stranding a closing bracket; keep intact
                        break
                    para_lines.append(cur[:cut])
                    cur = cur[cut:]
        if cur:
            para_lines.append(cur.rstrip())
        # Safety pass: never leave a line starting with a stray closing parenthesis/bracket
        if len(para_lines) >= 2:
            fixed_lines: list[str] = [para_lines[0]]
            for ln in para_lines[1:]:
                stripped_ln = ln.lstrip()
                if stripped_ln and stripped_ln[0] in {")", "）"}:
                    prev_ln = fixed_lines[-1]
                    # Prefer pulling the trailing comma/space-separated segment from prev_ln onto ln
                    split_idx = max(prev_ln.rfind(","), prev_ln.rfind(" "), prev_ln.rfind("/"))
                    if split_idx >= 2 and split_idx < len(prev_ln) - 1:
                        moved = prev_ln[split_idx + 1 :]
                        fixed_lines[-1] = prev_ln[: split_idx + 1].rstrip()
                        fixed_lines.append(moved + stripped_ln)
                    else:
                        fixed_lines[-1] = prev_ln.rstrip() + stripped_ln[0]
                        rest = stripped_ln[1:].lstrip()
                        if rest:
                            fixed_lines.append(rest)
                else:
                    fixed_lines.append(ln)
            para_lines = fixed_lines
        if lang == "zh" or _HAN_CHAR_RE.search(raw_para):
            para_lines = _fix_zh_orphan_last_line(
                para_lines,
                effective_max,
                font_size=font_size,
                mono=mono,
                bold=bold,
                safety=safety,
            )
        out.extend(para_lines)
    return out


# ---------------------------------------------------------------------------
# Unified Five-Color + Three-Line Architecture Visual Grammar
# ---------------------------------------------------------------------------

ACCENT_RED: str = "#B42318"
ACCENT_GREEN: str = "#1F6F4A"

ARCH_PALETTE: dict[str, dict[str, str]] = {
    "input": {
        "fill": "#FAF8F3",
        "stroke": "#A89F91",
        "text": "#5C5346",
        "header_bg": "#EFEBE2",
        "tint": "#FCFBF8",
        "border_soft": "#CFC8BA",
    },
    "encode": {
        "fill": "#E6F4F5",
        "stroke": "#2A7B88",
        "text": "#164E58",
        "header_bg": "#D4ECEE",
        "tint": "#F2FAFB",
        "border_soft": "#8BC5CB",
    },
    "backbone": {
        "fill": "#F0EEF9",
        "stroke": "#5B4B9E",
        "text": "#35286B",
        "header_bg": "#E2DDF4",
        "tint": "#F8F7FC",
        "border_soft": "#B9B0DE",
    },
    "decode": {
        "fill": "#FDF3E2",
        "stroke": "#B87314",
        "text": "#7A4A08",
        "header_bg": "#F8E5C5",
        "tint": "#FFF9F0",
        "border_soft": "#E5BE84",
    },
    "output": {
        "fill": "#E7F4EE",
        "stroke": "#1F6F4A",
        "text": "#134A31",
        "header_bg": "#D3EBDF",
        "tint": "#F3FAF6",
        "border_soft": "#92CCB1",
    },
    "accent_red": {
        "fill": "#FCECEB",
        "stroke": "#B42318",
        "text": "#821810",
        "header_bg": "#F8D7D5",
        "tint": "#FFF6F5",
        "border_soft": "#E9A9A4",
        "color": "#B42318",
    },
    "accent_green": {
        "fill": "#E7F4EE",
        "stroke": "#1F6F4A",
        "text": "#134A31",
        "header_bg": "#D3EBDF",
        "tint": "#F3FAF6",
        "border_soft": "#92CCB1",
        "color": "#1F6F4A",
    },
}

BUS_STYLES: dict[str, dict[str, str | float]] = {
    "data": {
        "stroke": "#2E3A47",
        "dash": "",
        "width": 1.8,
        "marker": "arch-data",
        "pill_fill": "#FFFFFF",
        "pill_stroke": "#9E9689",
        "pill_text": "#1C242C",
        "label_fill": "#222B35",
    },
    "control": {
        "stroke": ACCENT_GREEN,
        "dash": "6,3.5",
        "width": 1.65,
        "marker": "arch-control",
        "pill_fill": "#E7F4EE",
        "pill_stroke": ACCENT_GREEN,
        "pill_text": "#134A31",
        "label_fill": "#134A31",
    },
    "interrupt": {
        "stroke": ACCENT_RED,
        "dash": "5,3",
        "width": 1.75,
        "marker": "arch-interrupt",
        "pill_fill": "#FCECEB",
        "pill_stroke": ACCENT_RED,
        "pill_text": "#821810",
        "label_fill": "#821810",
    },
}

ROLE_LEGEND_LABELS: dict[str, T] = {
    "input": T("输入/传感", "Input / Sensor"),
    "encode": T("前端/编码", "Front-end / Encode"),
    "backbone": T("主干/推理", "Backbone / State"),
    "decode": T("解码/声码", "Decode / Vocode"),
    "output": T("输出/评测", "Output / Eval"),
}

LINE_LEGEND_LABELS: dict[str, T] = {
    "data": T("数据主干流", "Data Stream"),
    "control": T("控制/AEC/KV 钉住", "Control / AEC / KV Pin"),
    "interrupt": T("打断/冻结/急停", "Interrupt"),
}


def role_style(role: str) -> dict[str, str]:
    """Resolve one of the 5 semantic roles (+ accents), defaulting to 'input'."""
    return ARCH_PALETTE.get(role, ARCH_PALETTE["input"])


def bus_style(kind: str) -> dict[str, str | float]:
    """Resolve bus line styling for data / control / interrupt."""
    return BUS_STYLES.get(kind, BUS_STYLES["data"])


# ---------------------------------------------------------------------------
# Language-Aware Self-Validating Canvas (Subclass of SvgCanvas)
# ---------------------------------------------------------------------------

class ArchSvgCanvas(SvgCanvas):
    """Language-aware SvgCanvas enforcing architecture typography & hygiene floors."""

    def __init__(
        self,
        width: float,
        height: float,
        *,
        title: str,
        desc: str = "",
        lang: str = "zh",
        bg: str = PALETTE["bg"],
        border: str = PALETTE["line"],
        corner_r: float = 8.0,
    ) -> None:
        super().__init__(width, height, title=title, desc=desc, bg=bg, border=border, corner_r=corner_r)
        self.lang = lang
        self._font_sizes: list[float] = []

        # Register dedicated architecture bus & role arrow markers
        self._ensure_marker("arch-data", str(BUS_STYLES["data"]["stroke"]))
        self._ensure_marker("arch-control", str(BUS_STYLES["control"]["stroke"]))
        self._ensure_marker("arch-interrupt", str(BUS_STYLES["interrupt"]["stroke"]))
        for rname, rtok in ARCH_PALETTE.items():
            self._ensure_marker(f"arch-{rname}", rtok["stroke"])

    def _safe_font_size(self, size: float) -> float:
        clamped = max(float(size), MIN_LABEL_FONT_SIZE)
        self._font_sizes.append(clamped)
        return clamped

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = 11.5,
        fill: str = PALETTE["ink"],
        weight: str | int = 400,
        anchor: str = "start",
        mono: bool = False,
        serif: bool = False,
        baseline: str = "central",
        math_sub_sup: bool = False,
    ) -> float:
        text = normalize_comparators(text)
        eff_size = self._safe_font_size(size)
        family = font_family_for(self.lang, mono=mono, serif=serif)
        if math_sub_sup:
            inner = _render_math_inline_tspans(text, eff_size)[0]
        elif "_{" in text or "^{" in text:
            inner = _render_brace_math_tspans(text, eff_size)[0]
        else:
            inner = xml_escape(text)
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y)}"',
            f'font-size="{_fmt(eff_size)}"',
            f'fill="{fill}"',
            f'font-weight="{weight}"',
            f'text-anchor="{anchor}"',
            f'dominant-baseline="{baseline}"',
            f'font-family="{xml_escape(family)}"',
        ]
        self._elements.append(f'  <text {" ".join(attrs)}>{inner}</text>')
        est_w = estimate_text_width(
            _strip_math_markup(text),
            eff_size,
            mono=mono,
            bold=(str(weight) in {"600", "700", "bold"}),
            safety=1.06 if self.lang == "en" else 1.08,
        )
        if anchor == "middle":
            x1, x2 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x1, x2 = x - est_w, x
        else:
            x1, x2 = x, x + est_w
        self._track("text", x1, y - eff_size * 0.62, x2, y + eff_size * 0.62, label=text[:28])
        return est_w

    def multiline_text(
        self,
        x: float,
        y: float,
        lines: Sequence[str],
        *,
        size: float = 10.8,
        line_height: float = 1.38,
        fill: str = PALETTE["ink_2"],
        weight: str | int = 400,
        anchor: str = "start",
        mono: bool = False,
        serif: bool = False,
        v_align: str = "top",
        math_sub_sup: bool = False,
    ) -> float:
        if not lines:
            return 0.0
        lines = [normalize_comparators(ln) for ln in lines]
        eff_size = self._safe_font_size(size)
        step = eff_size * line_height
        total_h = eff_size + (len(lines) - 1) * step
        if v_align == "middle":
            y0 = y - total_h / 2.0 + eff_size * 0.5
        elif v_align == "bottom":
            y0 = y - total_h + eff_size * 0.5
        else:
            y0 = y + eff_size * 0.5

        family = font_family_for(self.lang, mono=mono, serif=serif)
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y0)}"',
            f'font-size="{_fmt(eff_size)}"',
            f'fill="{fill}"',
            f'font-weight="{weight}"',
            f'text-anchor="{anchor}"',
            'dominant-baseline="central"',
            f'font-family="{xml_escape(family)}"',
        ]
        tspans: list[str] = []
        max_w = 0.0
        is_bold = str(weight) in {"600", "700", "bold"}
        prev_end_dy = 0.0
        for idx, line in enumerate(lines):
            if math_sub_sup:
                seg_xml, prev_end_dy = _render_math_inline_tspans(
                    line,
                    eff_size,
                    line_x=x,
                    line_dy=0.0 if idx == 0 else step,
                    prev_end_dy=prev_end_dy,
                )
                tspans.append(seg_xml)
            elif "_{" in line or "^{" in line:
                seg_xml, prev_end_dy = _render_brace_math_tspans(
                    line,
                    eff_size,
                    line_x=x,
                    line_dy=0.0 if idx == 0 else step,
                    prev_end_dy=prev_end_dy,
                )
                tspans.append(seg_xml)
            else:
                dy_val = 0.0 if idx == 0 else (step - prev_end_dy)
                prev_end_dy = 0.0
                tspans.append(
                    f'<tspan x="{_fmt(x)}" dy="{_fmt(dy_val)}">{xml_escape(line) if line else "&#160;"}</tspan>'
                )
            w_i = estimate_text_width(
                _strip_math_markup(line),
                eff_size,
                mono=mono,
                bold=is_bold,
                safety=1.06 if self.lang == "en" else 1.08,
            )
            if w_i > max_w:
                max_w = w_i

        self._elements.append(f'  <text {" ".join(attrs)}>{"".join(tspans)}</text>')
        if anchor == "middle":
            x1, x2 = x - max_w / 2.0, x + max_w / 2.0
        elif anchor == "end":
            x1, x2 = x - max_w, x
        else:
            x1, x2 = x, x + max_w
        top_y = y0 - eff_size * 0.55
        bot_y = y0 + (len(lines) - 1) * step + eff_size * 0.55
        self._track("multiline", x1, top_y, x2, bot_y, label=(lines[0] if lines else "")[:28])
        return total_h

    def draw_arch_header(
        self,
        title: str,
        subtitle: str = "",
        *,
        pad_x: float = 20.0,
        top_y: float = 16.0,
    ) -> float:
        """Draw compact bilingual editorial header with automatic subtitle wrapping."""
        avail_w = self.width - 2 * pad_x - 16.0
        title_lines = wrap_text_lang(title, avail_w, self.lang, font_size=15.8, bold=True)
        sub_lines = wrap_text_lang(subtitle, avail_w, self.lang, font_size=11.0, bold=False) if subtitle else []

        title_h = len(title_lines) * 21.0
        sub_h = (len(sub_lines) * 15.5 + 3.0) if sub_lines else 0.0
        bar_h = max(24.0, title_h + sub_h)

        self.rect(pad_x, top_y, 5.0, bar_h, fill=ARCH_PALETTE["encode"]["stroke"], rx=2.5)
        self.multiline_text(
            pad_x + 14.0,
            top_y + 1.0,
            title_lines,
            size=15.8,
            line_height=1.32,
            fill=PALETTE["ink"],
            weight=700,
            serif=(self.lang == "zh"),
            anchor="start",
            v_align="top",
        )
        if sub_lines:
            self.multiline_text(
                pad_x + 14.0,
                top_y + title_h + 3.0,
                sub_lines,
                size=11.0,
                line_height=1.36,
                fill=PALETTE["ink_3"],
                weight=400,
                anchor="start",
                v_align="top",
            )
        y_rule = top_y + bar_h + 7.0
        self.line(pad_x, y_rule, self.width - pad_x, y_rule, stroke=PALETTE["line"], stroke_width=1.0)
        return y_rule + 12.0

    def draw_arch_footer(
        self,
        text: str,
        y: float,
        *,
        pad_x: float = 20.0,
        role: str = "encode",
    ) -> float:
        """Draw concise takeaway / failure-boundary footer bar."""
        if not text:
            return y
        st = role_style(role)
        box_w = self.width - 2 * pad_x
        lines = wrap_text_lang(text, box_w - 28.0, self.lang, font_size=10.8, bold=False)
        box_h = max(32.0, len(lines) * 15.6 + 14.0)
        self.rect(pad_x, y, box_w, box_h, fill=PALETTE["surface"], stroke=st["border_soft"], stroke_width=1.2, rx=6.0)
        self.rect(pad_x, y, 4.5, box_h, fill=st["stroke"], stroke="none", rx=2.0)
        self.multiline_text(
            pad_x + 14.0,
            y + box_h / 2.0,
            lines,
            size=10.8,
            line_height=1.38,
            fill=PALETTE["ink_2"],
            weight=600,
            v_align="middle",
        )
        return y + box_h


def _estimate_header_height(
    title: str,
    subtitle: str,
    width: float,
    pad_x: float,
    lang: str,
    top_y: float = 16.0,
) -> float:
    avail_w = width - 2 * pad_x - 16.0
    title_lines = wrap_text_lang(title, avail_w, lang, font_size=15.8, bold=True)
    sub_lines = wrap_text_lang(subtitle, avail_w, lang, font_size=11.0, bold=False) if subtitle else []
    title_h = len(title_lines) * 21.0
    sub_h = (len(sub_lines) * 15.5 + 3.0) if sub_lines else 0.0
    bar_h = max(24.0, title_h + sub_h)
    return top_y + bar_h + 19.0


def _estimate_footer_height(text: str, width: float, pad_x: float, lang: str) -> float:
    if not text:
        return 0.0
    box_w = width - 2 * pad_x
    lines = wrap_text_lang(text, box_w - 28.0, lang, font_size=10.8, bold=False)
    return max(32.0, len(lines) * 15.6 + 14.0)


# ---------------------------------------------------------------------------
# Low-Level Primitives: Badges, Tensor Pills, Orthogonal Bus Arrows & Legend
# ---------------------------------------------------------------------------

def draw_arch_badge(
    canvas: SvgCanvas,
    x: float,
    y: float,
    text: BilingualText,
    *,
    role: str = "encode",
    lang: str = "zh",
    font_size: float = 9.5,
    anchor: str = "middle",
    mono: bool = True,
) -> tuple[float, float, float, float]:
    """Draw a compact semantic badge (font_size clamped >= 9.5 px). Returns (bx, by, bw, bh)."""
    s = pick_text(text, lang)
    eff_size = max(float(font_size), MIN_LABEL_FONT_SIZE)
    st = role_style(role)
    tw = measure_text(s, lang, font_size=eff_size, mono=mono, bold=True)
    bw = tw + 12.0
    bh = eff_size + 7.5
    if anchor == "middle":
        bx = x - bw / 2.0
    elif anchor == "end":
        bx = x - bw
    else:
        bx = x
    by = y - bh / 2.0
    canvas.rect(bx, by, bw, bh, fill=st["fill"], stroke=st["stroke"], stroke_width=1.0, rx=4.0)
    canvas.text(bx + bw / 2.0, y, s, size=eff_size, fill=st["text"], weight=700, anchor="middle", mono=mono)
    return (bx, by, bw, bh)


def draw_tensor_pill(
    canvas: SvgCanvas,
    cx: float,
    cy: float,
    text: BilingualText,
    *,
    kind: str = "data",
    lang: str = "zh",
    font_size: float = 9.5,
    mono: bool = True,
    max_width: float | None = None,
) -> tuple[float, float, float, float]:
    """Draw a compact (shape, Hz, dtype) tensor pill centered at (cx, cy), wrapping if needed."""
    s = pick_text(text, lang)
    eff_size = max(float(font_size), MIN_LABEL_FONT_SIZE)
    bs = bus_style(kind)
    tw = measure_text(s, lang, font_size=eff_size, mono=mono, bold=True)
    if max_width is not None and tw + 12.0 > max_width and max_width >= 44.0:
        lines = wrap_text_lang(s, max_width - 10.0, lang, font_size=eff_size, mono=mono, bold=True)
    else:
        lines = [s]
    max_lw = max((measure_text(ln, lang, font_size=eff_size, mono=mono, bold=True) for ln in lines), default=tw)
    bw = max_lw + 12.0
    if len(lines) == 1:
        bh = eff_size + 7.0
        rx = bh / 2.0
    else:
        bh = len(lines) * (eff_size * 1.24) + 6.0
        rx = 5.5
    bx = cx - bw / 2.0
    by = cy - bh / 2.0
    canvas.rect(
        bx,
        by,
        bw,
        bh,
        fill=str(bs["pill_fill"]),
        stroke=str(bs["pill_stroke"]),
        stroke_width=1.0,
        rx=rx,
    )
    if len(lines) == 1:
        canvas.text(
            cx,
            cy,
            lines[0],
            size=eff_size,
            fill=str(bs["pill_text"]),
            weight=600,
            anchor="middle",
            mono=mono,
        )
    else:
        canvas.multiline_text(
            cx,
            cy,
            lines,
            size=eff_size,
            line_height=1.24,
            fill=str(bs["pill_text"]),
            weight=600,
            anchor="middle",
            mono=mono,
            v_align="middle",
        )
    return (bx, by, bw, bh)


def _rect_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 + pad <= bx1 or ax1 - pad >= bx2 or ay2 + pad <= by1 or ay1 - pad >= by2)


def _orthogonal_rounded_path(points: Sequence[tuple[float, float]], r: float = 6.0) -> str:
    """Convert an orthogonal polyline into an SVG path with crisp rounded corners."""
    # Deduplicate consecutive identical points
    pts: list[tuple[float, float]] = []
    for p in points:
        if not pts or abs(p[0] - pts[-1][0]) > 0.25 or abs(p[1] - pts[-1][1]) > 0.25:
            pts.append(p)
    if len(pts) < 2:
        return ""
    if len(pts) == 2:
        return f"M {_fmt(pts[0][0])} {_fmt(pts[0][1])} L {_fmt(pts[1][0])} {_fmt(pts[1][1])}"

    cmds = [f"M {_fmt(pts[0][0])} {_fmt(pts[0][1])}"]
    for i in range(1, len(pts) - 1):
        p0 = pts[i - 1]
        p1 = pts[i]
        p2 = pts[i + 1]
        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-3 or l2 < 1e-3:
            cmds.append(f"L {_fmt(p1[0])} {_fmt(p1[1])}")
            continue
        cr = min(r, l1 * 0.42, l2 * 0.42)
        if cr < 1.0:
            cmds.append(f"L {_fmt(p1[0])} {_fmt(p1[1])}")
            continue
        a_x = p1[0] - (v1x / l1) * cr
        a_y = p1[1] - (v1y / l1) * cr
        b_x = p1[0] + (v2x / l2) * cr
        b_y = p1[1] + (v2y / l2) * cr
        cmds.append(f"L {_fmt(a_x)} {_fmt(a_y)} Q {_fmt(p1[0])} {_fmt(p1[1])} {_fmt(b_x)} {_fmt(b_y)}")
    cmds.append(f"L {_fmt(pts[-1][0])} {_fmt(pts[-1][1])}")
    return " ".join(cmds)


def _point_along_polyline(points: Sequence[tuple[float, float]], frac: float) -> tuple[float, float, bool]:
    """Return (x, y, is_horizontal) at fraction frac in [0, 1] along polyline."""
    segs: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    total = 0.0
    for i in range(len(points) - 1):
        l = math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        if l > 1e-3:
            segs.append((points[i], points[i + 1], l))
            total += l
    if not segs or total <= 1e-3:
        p = points[0]
        return (p[0], p[1], True)
    target = max(0.0, min(1.0, frac)) * total
    acc = 0.0
    for p0, p1, l in segs:
        if acc + l >= target or p1 == segs[-1][1]:
            u = (target - acc) / l if l > 1e-6 else 0.5
            u = max(0.0, min(1.0, u))
            px = p0[0] + u * (p1[0] - p0[0])
            py = p0[1] + u * (p1[1] - p0[1])
            is_h = abs(p1[0] - p0[0]) >= abs(p1[1] - p0[1])
            return (px, py, is_h)
        acc += l
    p0, p1, _ = segs[-1]
    return ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0, abs(p1[0] - p0[0]) >= abs(p1[1] - p0[1]))


def _longest_segment_point(points: Sequence[tuple[float, float]], frac: float = 0.5) -> tuple[float, float, bool]:
    """Pick a clean point on the longest segment (ideal for U-detours & Z-routes)."""
    best_seg = (points[0], points[-1])
    best_len = -1.0
    for i in range(len(points) - 1):
        l = math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        if l > best_len:
            best_len = l
            best_seg = (points[i], points[i + 1])
    p0, p1 = best_seg
    u = max(0.15, min(0.85, frac))
    px = p0[0] + u * (p1[0] - p0[0])
    py = p0[1] + u * (p1[1] - p0[1])
    is_h = abs(p1[0] - p0[0]) >= abs(p1[1] - p0[1])
    return (px, py, is_h)


def _find_clear_center(
    base_cx: float,
    base_cy: float,
    bw: float,
    bh: float,
    is_h: bool,
    canvas_w: float,
    canvas_h: float,
    obstacles: Sequence[tuple[float, float, float, float]],
    *,
    prefer_dir: int = 0,
) -> tuple[float, float]:
    """Search clean candidate placements that avoid obstacle boxes and stay inside canvas."""
    margin = 6.0

    def _clamp(cx: float, cy: float) -> tuple[float, float]:
        cx = max(margin + bw / 2.0, min(canvas_w - margin - bw / 2.0, cx))
        cy = max(margin + bh / 2.0, min(canvas_h - margin - bh / 2.0, cy))
        return (cx, cy)

    def _conflicts(cx: float, cy: float) -> int:
        rect = (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)
        return sum(1 for ob in obstacles if _rect_intersects(rect, ob, pad=2.0))

    if is_h:
        dy_up = -(bh / 2.0 + 6.0)
        dy_dn = +(bh / 2.0 + 6.0)
        if prefer_dir < 0:
            offsets = [
                (0.0, dy_up), (0.0, 0.0), (0.0, dy_dn),
                (0.0, dy_up - 10.0), (0.0, dy_dn + 10.0),
                (-18.0, dy_up), (18.0, dy_up), (-18.0, dy_dn), (18.0, dy_dn),
            ]
        elif prefer_dir > 0:
            offsets = [
                (0.0, dy_dn), (0.0, 0.0), (0.0, dy_up),
                (0.0, dy_dn + 10.0), (0.0, dy_up - 10.0),
                (-18.0, dy_dn), (18.0, dy_dn), (-18.0, dy_up), (18.0, dy_up),
            ]
        else:
            offsets = [
                (0.0, 0.0), (0.0, dy_up), (0.0, dy_dn),
                (0.0, dy_up - 10.0), (0.0, dy_dn + 10.0),
                (-22.0, dy_up), (22.0, dy_up), (-22.0, dy_dn), (22.0, dy_dn),
            ]
    else:
        dx_r = +(bw / 2.0 + 8.0)
        dx_l = -(bw / 2.0 + 8.0)
        offsets = [
            (0.0, 0.0), (dx_r, 0.0), (dx_l, 0.0),
            (dx_r, -12.0), (dx_l, -12.0), (dx_r, 12.0), (dx_l, 12.0),
        ]

    best_pos = _clamp(base_cx, base_cy)
    best_hits = 10**9
    for ox, oy in offsets:
        cx, cy = _clamp(base_cx + ox, base_cy + oy)
        hits = _conflicts(cx, cy)
        if hits == 0:
            return (cx, cy)
        if hits < best_hits:
            best_hits = hits
            best_pos = (cx, cy)
    return best_pos


def draw_bus_arrow(
    canvas: SvgCanvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    kind: Literal["data", "control", "interrupt"] = "data",
    label: BilingualText | None = None,
    tensor_pill: BilingualText | None = None,
    lang: str = "zh",
    routing: str = "auto",
    via_x: float | None = None,
    via_y: float | None = None,
    u_offset: float = 26.0,
    label_pos: float = 0.5,
    label_offset: tuple[float, float] = (0.0, 0.0),
    label_dy: float = 0.0,
    pill_pos: float = 0.5,
    pill_offset: tuple[float, float] = (0.0, 0.0),
    bidirectional: bool = False,
    obstacles: Sequence[tuple[float, float, float, float]] = (),
    stroke_width: float | None = None,
    corner_r: float = 6.0,
    max_label_width: float | None = None,
) -> tuple[float, float, float, float]:
    """Draw a semantic architecture bus arrow (data / control / interrupt) with L/Z/U routing.

    Returns the bounding box (x_min, y_min, x_max, y_max) of the rendered path and badges.
    """
    bs = bus_style(kind)
    stroke = str(bs["stroke"])
    dash = str(bs["dash"])
    sw = float(stroke_width if stroke_width is not None else bs["width"])
    marker_key = str(bs["marker"])

    # Ensure marker exists even on a plain SvgCanvas
    if hasattr(canvas, "_ensure_marker"):
        canvas._ensure_marker(marker_key, stroke)

    # Resolve orthogonal waypoints
    if routing == "straight" or (routing == "auto" and (abs(y1 - y2) < 1.5 or abs(x1 - x2) < 1.5)):
        pts = [(x1, y1), (x2, y2)]
    elif routing == "l_hv":
        pts = [(x1, y1), (x2, y1), (x2, y2)]
    elif routing == "l_vh":
        pts = [(x1, y1), (x1, y2), (x2, y2)]
    elif routing == "u_top":
        ty = via_y if via_y is not None else (min(y1, y2) - u_offset)
        pts = [(x1, y1), (x1, ty), (x2, ty), (x2, y2)]
    elif routing == "u_bottom":
        by = via_y if via_y is not None else (max(y1, y2) + u_offset)
        pts = [(x1, y1), (x1, by), (x2, by), (x2, y2)]
    elif routing == "v_mid" or (routing == "auto" and abs(y2 - y1) > abs(x2 - x1)):
        my = via_y if via_y is not None else (y1 + y2) / 2.0
        pts = [(x1, y1), (x1, my), (x2, my), (x2, y2)]
    else:
        # "h_mid" or default horizontal Z-route
        mx = via_x if via_x is not None else (x1 + x2) / 2.0
        pts = [(x1, y1), (mx, y1), (mx, y2), (x2, y2)]

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    p_bounds = (min(xs), min(ys), max(xs), max(ys))

    if len(pts) == 2:
        canvas.line(
            pts[0][0],
            pts[0][1],
            pts[1][0],
            pts[1][1],
            stroke=stroke,
            stroke_width=sw,
            dash=dash,
            arrow_end=marker_key,
            arrow_start=marker_key if bidirectional else "",
        )
    else:
        d = _orthogonal_rounded_path(pts, r=corner_r)
        attrs = [
            f'd="{d}"',
            'fill="none"',
            f'stroke="{stroke}"',
            f'stroke-width="{_fmt(sw)}"',
            'stroke-linejoin="round"',
            'stroke-linecap="round"',
            f'marker-end="url(#arrow-{marker_key})"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if bidirectional:
            attrs.append(f'marker-start="url(#arrow-{marker_key})"')
        canvas.raw(f'  <path {" ".join(attrs)}/>')
        canvas._track("path", *p_bounds)

    # Render optional label and/or tensor_pill with obstacle avoidance
    lbl_str = pick_text(label, lang)
    pill_str = pick_text(tensor_pill, lang)
    local_obs = list(obstacles)
    all_x1, all_y1, all_x2, all_y2 = p_bounds

    use_longest = routing in {"u_top", "u_bottom", "h_mid", "v_mid", "l_hv", "l_vh"}

    if lbl_str:
        lx, ly, is_h = (
            _longest_segment_point(pts, label_pos)
            if use_longest
            else _point_along_polyline(pts, label_pos)
        )
        lx += label_offset[0]
        ly += label_offset[1]
        l_size = MIN_LABEL_FONT_SIZE
        raw_lw = measure_text(lbl_str, lang, font_size=l_size, mono=False, bold=True) + 10.0
        if max_label_width is not None and raw_lw > max_label_width and max_label_width >= 48.0:
            l_lines = wrap_text_lang(lbl_str, max_label_width - 10.0, lang, font_size=l_size, bold=True)
        else:
            l_lines = [lbl_str]
        lw = max((measure_text(ln, lang, font_size=l_size, mono=False, bold=True) for ln in l_lines), default=raw_lw) + 10.0
        lh = (l_size + 6.5) if len(l_lines) == 1 else (len(l_lines) * (l_size * 1.26) + 6.0)
        prefer = -1 if pill_str else (-1 if routing == "u_top" else (1 if routing == "u_bottom" else 0))
        if label_offset == (0.0, 0.0):
            cx, cy = _find_clear_center(lx, ly, lw, lh, is_h, canvas.width, canvas.height, local_obs, prefer_dir=prefer)
        else:
            cx, cy = (lx, ly)
        cy += label_dy
        bx, by = cx - lw / 2.0, cy - lh / 2.0
        # Crisp opaque pill background so line never cuts through label characters
        canvas.rect(
            bx,
            by,
            lw,
            lh,
            fill=PALETTE["surface"] if kind == "data" else str(bs["pill_fill"]),
            stroke=PALETTE["line"] if kind == "data" else str(bs["pill_stroke"]),
            stroke_width=0.9,
            rx=4.0,
        )
        if len(l_lines) == 1:
            canvas.text(cx, cy, l_lines[0], size=l_size, fill=str(bs["label_fill"]), weight=700, anchor="middle")
        else:
            canvas.multiline_text(cx, cy, l_lines, size=l_size, line_height=1.26, fill=str(bs["label_fill"]), weight=700, anchor="middle", v_align="middle")
        l_rect = (bx, by, bx + lw, by + lh)
        local_obs.append(l_rect)
        all_x1 = min(all_x1, bx)
        all_y1 = min(all_y1, by)
        all_x2 = max(all_x2, bx + lw)
        all_y2 = max(all_y2, by + lh)

    if pill_str:
        px, py, is_h = (
            _longest_segment_point(pts, pill_pos)
            if use_longest
            else _point_along_polyline(pts, pill_pos)
        )
        px += pill_offset[0]
        py += pill_offset[1]
        p_size = MIN_LABEL_FONT_SIZE
        raw_pw = measure_text(pill_str, lang, font_size=p_size, mono=True, bold=True) + 12.0
        if max_label_width is not None and raw_pw > max_label_width and max_label_width >= 44.0:
            p_lines = wrap_text_lang(pill_str, max_label_width - 10.0, lang, font_size=p_size, mono=True, bold=True)
            pw = max((measure_text(ln, lang, font_size=p_size, mono=True, bold=True) for ln in p_lines), default=raw_pw) + 12.0
            ph = (p_size + 7.0) if len(p_lines) == 1 else (len(p_lines) * (p_size * 1.24) + 6.0)
        else:
            pw = raw_pw
            ph = p_size + 7.0
        prefer = 1 if lbl_str else 0
        if pill_offset == (0.0, 0.0):
            cx, cy = _find_clear_center(px, py, pw, ph, is_h, canvas.width, canvas.height, local_obs, prefer_dir=prefer)
        else:
            cx, cy = (px, py)
        bx, by, bw, bh = draw_tensor_pill(
            canvas,
            cx,
            cy,
            pill_str,
            kind=kind,
            lang=lang,
            font_size=p_size,
            max_width=max_label_width,
        )
        all_x1 = min(all_x1, bx)
        all_y1 = min(all_y1, by)
        all_x2 = max(all_x2, bx + bw)
        all_y2 = max(all_y2, by + bh)

    return (all_x1, all_y1, all_x2, all_y2)


def draw_arch_legend_bar(
    canvas: SvgCanvas,
    y: float,
    *,
    lang: str = "zh",
    roles: Sequence[str] = ("input", "encode", "backbone", "decode", "output"),
    lines: Sequence[str] = ("data", "control", "interrupt"),
    pad_x: float = 20.0,
) -> float:
    """Draw the unified 5-color + 3-line legend bar with automatic line wrap if needed."""
    avail_w = canvas.width - 2 * pad_x
    font_size = 9.8
    entries: list[tuple[str, str, str]] = []  # (etype, key, label)
    for r in roles:
        if r in ROLE_LEGEND_LABELS:
            entries.append(("role", r, ROLE_LEGEND_LABELS[r].pick(lang)))
    for k in lines:
        if k in LINE_LEGEND_LABELS:
            entries.append(("line", k, LINE_LEGEND_LABELS[k].pick(lang)))

    if not entries:
        return y

    # Pre-layout into 1 or 2 rows inside a subtle pill bar
    item_gap = 10.0 if lang == "en" else 14.0
    rows: list[list[tuple[str, str, str, float]]] = [[]]
    cur_w = 14.0
    max_row_w = avail_w - 14.0
    for etype, key, lbl in entries:
        swatch_w = 14.0 if etype == "role" else 24.0
        item_w = swatch_w + 5.0 + measure_text(lbl, lang, font_size=font_size, bold=True) + item_gap
        if rows[-1] and cur_w + item_w > max_row_w:
            rows.append([])
            cur_w = 14.0
        rows[-1].append((etype, key, lbl, item_w))
        cur_w += item_w

    row_h = 20.0
    bar_h = len(rows) * row_h + 8.0
    canvas.rect(pad_x, y, avail_w, bar_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5.5)

    for r_idx, row_items in enumerate(rows):
        cy = y + 4.0 + r_idx * row_h + row_h / 2.0
        cx = pad_x + 12.0
        for etype, key, lbl, item_w in row_items:
            if etype == "role":
                st = role_style(key)
                canvas.rect(cx, cy - 5.5, 11.0, 11.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.3, rx=2.5)
                canvas.text(cx + 16.0, cy, lbl, size=font_size, fill=st["text"], weight=700, anchor="start")
            else:
                bs = bus_style(key)
                canvas.line(
                    cx,
                    cy,
                    cx + 21.0,
                    cy,
                    stroke=str(bs["stroke"]),
                    stroke_width=1.7,
                    dash=str(bs["dash"]),
                    arrow_end=str(bs["marker"]),
                )
                canvas.text(cx + 26.0, cy, lbl, size=font_size, fill=str(bs["label_fill"]), weight=700, anchor="start")
            cx += item_w

    return y + bar_h


def _estimate_legend_height(
    width: float,
    pad_x: float,
    lang: str,
    roles: Sequence[str],
    lines: Sequence[str],
) -> float:
    avail_w = width - 2 * pad_x
    font_size = 9.8
    entries: list[tuple[str, str]] = []
    for r in roles:
        if r in ROLE_LEGEND_LABELS:
            entries.append(("role", ROLE_LEGEND_LABELS[r].pick(lang)))
    for k in lines:
        if k in LINE_LEGEND_LABELS:
            entries.append(("line", LINE_LEGEND_LABELS[k].pick(lang)))
    if not entries:
        return 0.0
    nrows = 1
    item_gap = 10.0 if lang == "en" else 14.0
    cur_w = 14.0
    max_row_w = avail_w - 14.0
    for etype, lbl in entries:
        swatch_w = 14.0 if etype == "role" else 24.0
        item_w = swatch_w + 5.0 + measure_text(lbl, lang, font_size=font_size, bold=True) + item_gap
        if cur_w > 14.0 and cur_w + item_w > max_row_w:
            nrows += 1
            cur_w = 14.0
        cur_w += item_w
    return nrows * 20.0 + 8.0


# ---------------------------------------------------------------------------
# Engine 1: ArchBlockDiagram (Single Flagship System End-to-End Anatomy)
# ---------------------------------------------------------------------------

@dataclass
class ArchNode:
    """A module card inside ArchBlockDiagram."""

    id: str
    role: str  # "input" | "encode" | "backbone" | "decode" | "output" | "accent_red" | "accent_green"
    title: BilingualText
    lines: Sequence[BilingualText] = ()
    badge: BilingualText | None = None
    col: int = 0
    row: int = 0
    col_span: int = 1
    row_span: int = 1
    min_width: float = 0.0
    width_weight: float = 1.0
    mono_lines: bool = False
    dashed: bool = False
    math_sub_sup: bool = False


@dataclass
class SubsystemGroup:
    """Dashed/tinted container grouping related ArchNodes with a top corner title."""

    id: str
    title: BilingualText
    node_ids: Sequence[str]
    role: str = "backbone"
    badge: BilingualText | None = None
    dashed: bool = True
    pad_x: float = 10.0
    pad_top: float = 26.0
    pad_bottom: float = 10.0
    title_align: Literal["left", "center", "right"] = "left"


@dataclass
class ArchEdge:
    """Directed semantic bus connection between two ArchNodes."""

    src: str
    dst: str
    kind: Literal["data", "control", "interrupt"] = "data"
    label: BilingualText | None = None
    tensor_pill: BilingualText | None = None
    routing: str = "auto"  # auto | straight | h_mid | v_mid | l_hv | l_vh | u_top | u_bottom
    src_port: str = "auto"  # auto | left | right | top | bottom
    dst_port: str = "auto"  # auto | left | right | top | bottom
    u_offset: float = 26.0
    via_x: float | None = None
    via_x_frac: float | None = None
    via_y: float | None = None
    src_port_frac: float | None = None
    dst_port_frac: float | None = None
    label_pos: float = 0.5
    label_dy: float = 0.0  # vertical nudge (px, negative = up) of the edge label away from neighbouring pills
    pill_pos: float = 0.5
    bidirectional: bool = False


class ArchBlockDiagram:
    """Declarative bilingual end-to-end architecture block diagram engine (W = 1140.0)."""

    def __init__(
        self,
        title: BilingualText,
        nodes: Sequence[ArchNode],
        edges: Sequence[ArchEdge],
        *,
        groups: Sequence[SubsystemGroup] = (),
        subtitle: BilingualText | None = None,
        footer: BilingualText | None = None,
        footer_role: str = "encode",
        show_legend: bool = True,
        legend_roles: Sequence[str] | None = None,
        legend_lines: Sequence[str] | None = None,
        col_weights: Sequence[float] | None = None,
        width: float = DEFAULT_ARCH_WIDTH,
        pad_x: float = 20.0,
        col_gap: float | None = None,
        col_gaps_min: Sequence[float] | None = None,
        row_gap: float = 28.0,
        row_gaps: Sequence[float] | None = None,
    ) -> None:
        self.title = title
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.groups = list(groups)
        self.subtitle = subtitle
        self.footer = footer
        self.footer_role = footer_role
        self.show_legend = show_legend
        self.legend_roles = list(legend_roles) if legend_roles is not None else None
        self.legend_lines = list(legend_lines) if legend_lines is not None else None
        self.col_weights = list(col_weights) if col_weights is not None else None
        self.width = float(width)
        self.pad_x = float(pad_x)
        self.col_gap = col_gap
        self.col_gaps_min = list(col_gaps_min) if col_gaps_min is not None else None
        self.row_gap = float(row_gap)
        self.row_gaps = list(row_gaps) if row_gaps is not None else None

    def _compute_col_gaps(self, ncols: int, inner_avail_w: float, node_map: dict[str, ArchNode]) -> list[float]:
        """Compute per-gap horizontal clearance sized to edge labels/tensor pills (Max-Width-of-Both)."""
        if ncols <= 1:
            return []
        if self.col_gap is not None:
            return [float(self.col_gap)] * (ncols - 1)

        base_gap = 46.0 if ncols <= 3 else (38.0 if ncols == 4 else (32.0 if ncols == 5 else 26.0))
        gaps = [base_gap] * (ncols - 1)

        # Check group membership to add group-border clearance when an edge crosses a group wall
        node_groups: dict[str, set[str]] = {}
        for g in self.groups:
            for nid in g.node_ids:
                node_groups.setdefault(nid, set()).add(g.id)

        for edge in self.edges:
            if edge.routing in {"u_top", "u_bottom", "v_mid"}:
                continue
            src = node_map.get(edge.src)
            dst = node_map.get(edge.dst)
            if src is None or dst is None:
                continue
            src_right = src.col + src.col_span - 1
            dst_left = dst.col
            dst_right = dst.col + dst.col_span - 1
            src_left = src.col
            gap_idx: int | None = None
            if src_right + 1 == dst_left:
                gap_idx = src_right
            elif dst_right + 1 == src_left:
                gap_idx = dst_right
            if gap_idx is None or not (0 <= gap_idx < ncols - 1):
                continue

            need = base_gap
            if edge.tensor_pill:
                need = max(need, measure_max_width(edge.tensor_pill, font_size=MIN_LABEL_FONT_SIZE, mono=True, bold=True) + 28.0)
            if edge.label:
                need = max(need, measure_max_width(edge.label, font_size=MIN_LABEL_FONT_SIZE, bold=True) + 26.0)
            if node_groups.get(edge.src, set()) != node_groups.get(edge.dst, set()):
                need += 12.0
            gaps[gap_idx] = max(gaps[gap_idx], min(need, 118.0))

        if self.col_gaps_min:
            for i in range(min(len(gaps), len(self.col_gaps_min))):
                gaps[i] = max(gaps[i], float(self.col_gaps_min[i]))

        # Ensure columns retain at least 132 px average width
        max_total_gaps = max(base_gap * (ncols - 1), inner_avail_w - ncols * 132.0)
        cur_total_gaps = sum(gaps)
        if cur_total_gaps > max_total_gaps and cur_total_gaps > 1.0:
            scale = max_total_gaps / cur_total_gaps
            gaps = [max(24.0, g * scale) for g in gaps]
        return gaps

    def _compute_col_widths(self, ncols: int, inner_avail_w: float, col_gaps: Sequence[float]) -> list[float]:
        """Max-Width-of-Both joint column width solver."""
        total_w = inner_avail_w - sum(col_gaps)
        if self.col_weights and len(self.col_weights) == ncols:
            w_sum = sum(max(0.1, float(w)) for w in self.col_weights)
            return [total_w * max(0.1, float(w)) / w_sum for w in self.col_weights]

        demands = [132.0] * ncols
        for nd in self.nodes:
            if nd.col_span != 1:
                continue
            w_title = measure_max_width(nd.title, font_size=11.4, bold=True) + 24.0
            w_badge = (measure_max_width(nd.badge, font_size=9.5, mono=True, bold=True) + 26.0) if nd.badge else 0.0
            w_lines = 0.0
            for ln in nd.lines:
                w_lines = max(w_lines, min(250.0, measure_max_width(ln, font_size=10.5, mono=nd.mono_lines) + 24.0))
            need = max(nd.min_width, w_title, w_badge, w_lines, 130.0) * max(0.5, nd.width_weight)
            demands[nd.col] = max(demands[nd.col], min(need, 300.0))

        d_sum = sum(demands) or 1.0
        widths = [total_w * d / d_sum for d in demands]
        # Enforce safe minimum column width so English words don't get shredded
        min_col = min(122.0, total_w / max(ncols, 1))
        deficit = sum(max(0.0, min_col - w) for w in widths)
        if deficit > 0.1:
            surplus_cols = [i for i, w in enumerate(widths) if w > min_col + 8.0]
            surplus_total = sum(widths[i] - min_col for i in surplus_cols) or 1.0
            for i in range(ncols):
                if widths[i] < min_col:
                    widths[i] = min_col
                elif i in surplus_cols:
                    widths[i] -= deficit * (widths[i] - min_col) / surplus_total
        return widths

    def _resolve_legend_items(self) -> tuple[list[str], list[str]]:
        if self.legend_roles is not None:
            roles = list(self.legend_roles)
        else:
            used_roles = {nd.role for nd in self.nodes} | {g.role for g in self.groups}
            roles = [r for r in ("input", "encode", "backbone", "decode", "output") if r in used_roles]
            if not roles:
                roles = ["input", "encode", "backbone", "decode", "output"]
        if self.legend_lines is not None:
            lines = list(self.legend_lines)
        else:
            used_kinds = {e.kind for e in self.edges}
            lines = [k for k in ("data", "control", "interrupt") if k in used_kinds]
            if not lines:
                lines = ["data"]
        return roles, lines

    def render(self, lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
        title_s = pick_text(self.title, lang)
        sub_s = pick_text(self.subtitle, lang)
        foot_s = pick_text(self.footer, lang)

        ncols = max((nd.col + nd.col_span for nd in self.nodes), default=1)
        nrows = max((nd.row + nd.row_span for nd in self.nodes), default=1)
        node_map = {nd.id: nd for nd in self.nodes}

        # Account for SubsystemGroup outer horizontal padding
        outer_g_pad = max((g.pad_x for g in self.groups), default=0.0)
        eff_pad_x = self.pad_x + (outer_g_pad if self.groups else 0.0)
        inner_avail_w = self.width - 2.0 * eff_pad_x

        col_gaps = self._compute_col_gaps(ncols, inner_avail_w, node_map)
        col_w = self._compute_col_widths(ncols, inner_avail_w, col_gaps)
        col_x = [eff_pad_x]
        for c in range(1, ncols):
            col_x.append(col_x[-1] + col_w[c - 1] + col_gaps[c - 1])

        # Pre-wrap each node's title & body lines for the active language to get exact heights
        node_title_lines: dict[str, list[str]] = {}
        node_body_lines: dict[str, list[list[str]]] = {}
        node_w_map: dict[str, float] = {}
        node_h_map: dict[str, float] = {}

        for nd in self.nodes:
            nw = sum(col_w[nd.col : nd.col + nd.col_span]) + sum(col_gaps[nd.col : nd.col + nd.col_span - 1])
            node_w_map[nd.id] = nw
            inner_w = max(60.0, nw - 18.0)

            t_lines = wrap_text_lang(nd.title, inner_w, lang, font_size=11.4, bold=True)
            node_title_lines[nd.id] = t_lines or [pick_text(nd.title, lang)]
            header_h = max(24.0, len(node_title_lines[nd.id]) * 14.8 + 9.0)

            b_wrapped: list[list[str]] = []
            body_h = 0.0
            for ln in nd.lines:
                wls = wrap_text_lang(ln, inner_w, lang, font_size=10.5, mono=nd.mono_lines)
                if wls:
                    b_wrapped.append(wls)
                    body_h += len(wls) * 14.4 + 2.5
            if body_h > 0:
                body_h -= 2.5
            node_body_lines[nd.id] = b_wrapped

            badge_h = 22.0 if nd.badge else 0.0
            pad_mid = 8.0 if b_wrapped else 4.0
            pad_bot = 8.0 if (b_wrapped or nd.badge) else 6.0
            node_h_map[nd.id] = max(50.0, header_h + pad_mid + body_h + badge_h + pad_bot)

        # Compute row heights (single-row nodes first, then satisfy multi-row spans)
        row_h = [56.0] * nrows
        for nd in self.nodes:
            if nd.row_span == 1:
                row_h[nd.row] = max(row_h[nd.row], node_h_map[nd.id])
        for nd in self.nodes:
            if nd.row_span > 1:
                covered = sum(row_h[nd.row : nd.row + nd.row_span]) + (nd.row_span - 1) * self.row_gap
                if node_h_map[nd.id] > covered:
                    extra = (node_h_map[nd.id] - covered) / nd.row_span
                    for r in range(nd.row, nd.row + nd.row_span):
                        row_h[r] += extra

        # Identify which rows start or end SubsystemGroups to reserve group title & padding clearance
        group_starts_row: dict[int, float] = {}
        group_ends_row: dict[int, float] = {}
        for g in self.groups:
            valid_nds = [node_map[nid] for nid in g.node_ids if nid in node_map]
            if not valid_nds:
                continue
            r_min = min(nd.row for nd in valid_nds)
            r_max = max(nd.row + nd.row_span - 1 for nd in valid_nds)
            group_starts_row[r_min] = max(group_starts_row.get(r_min, 0.0), g.pad_top)
            group_ends_row[r_max] = max(group_ends_row.get(r_max, 0.0), g.pad_bottom)

        # Reserve top/bottom bus lanes for u_top / u_bottom detours so nothing clips out of bounds
        u_top_edges = [e for e in self.edges if e.routing == "u_top"]
        u_bot_edges = [e for e in self.edges if e.routing == "u_bottom"]
        top_bus_pad = (22.0 + len(u_top_edges) * 26.0) if u_top_edges else 0.0
        bot_bus_pad = (22.0 + len(u_bot_edges) * 26.0) if u_bot_edges else 0.0

        header_end_y = _estimate_header_height(title_s, sub_s, self.width, self.pad_x, lang)
        first_row_top = header_end_y + top_bus_pad + group_starts_row.get(0, 0.0) + 2.0

        row_y = [first_row_top]
        for r in range(1, nrows):
            base_rg = float(self.row_gaps[r - 1]) if (self.row_gaps and r - 1 < len(self.row_gaps)) else self.row_gap
            gap_r = max(
                base_rg,
                group_ends_row.get(r - 1, 0.0) + group_starts_row.get(r, 0.0) + 16.0,
            )
            row_y.append(row_y[-1] + row_h[r - 1] + gap_r)

        diagram_bottom = row_y[-1] + row_h[-1] + group_ends_row.get(nrows - 1, 0.0) + bot_bus_pad + 14.0

        l_roles, l_lines = self._resolve_legend_items()
        legend_h = _estimate_legend_height(self.width, self.pad_x, lang, l_roles, l_lines) if self.show_legend else 0.0
        footer_h = _estimate_footer_height(foot_s, self.width, self.pad_x, lang)

        total_h = diagram_bottom
        if legend_h > 0:
            total_h += legend_h + 10.0
        if footer_h > 0:
            total_h += footer_h + 10.0
        total_h += 14.0

        canvas = ArchSvgCanvas(self.width, total_h, title=title_s, desc=sub_s or title_s, lang=lang)
        canvas.draw_arch_header(title_s, sub_s, pad_x=self.pad_x)

        # Final node rectangles (id -> (x, y, w, h))
        pos: dict[str, tuple[float, float, float, float]] = {}
        for nd in self.nodes:
            nx = col_x[nd.col]
            nw = node_w_map[nd.id]
            ny = row_y[nd.row]
            if nd.row_span == 1:
                nh = row_h[nd.row]
            else:
                nh = (row_y[nd.row + nd.row_span - 1] + row_h[nd.row + nd.row_span - 1]) - ny
            pos[nd.id] = (nx, ny, nw, nh)

        # 1) Draw SubsystemGroup containers behind nodes & arrows
        group_rects: list[tuple[float, float, float, float]] = []
        group_pill_obstacles: list[tuple[float, float, float, float]] = []
        for g in self.groups:
            rects = [pos[nid] for nid in g.node_ids if nid in pos]
            if not rects:
                continue
            gx1 = min(r[0] for r in rects) - g.pad_x
            gy1 = min(r[1] for r in rects) - g.pad_top
            gx2 = max(r[0] + r[2] for r in rects) + g.pad_x
            gy2 = max(r[1] + r[3] for r in rects) + g.pad_bottom
            st = role_style(g.role)
            canvas.rect(
                gx1,
                gy1,
                gx2 - gx1,
                gy2 - gy1,
                fill=st["tint"],
                stroke=st["stroke"],
                stroke_width=1.25,
                rx=9.0,
                dash="6,3.5" if g.dashed else "",
            )
            # Corner / aligned title pill
            g_title = pick_text(g.title, lang)
            gt_w = min(measure_text(g_title, lang, font_size=10.2, bold=True) + 14.0, gx2 - gx1 - 16.0)
            if g.title_align == "right":
                right_limit = gx2 - 8.0
                if g.badge:
                    badge_w = measure_text(g.badge, lang, font_size=9.5, mono=True, bold=True) + 20.0
                    right_limit -= badge_w
                pill_x = max(gx1 + 8.0, right_limit - gt_w)
            elif g.title_align == "center":
                pill_x = max(gx1 + 8.0, min(gx2 - 8.0 - gt_w, (gx1 + gx2 - gt_w) / 2.0))
            else:
                pill_x = gx1 + 8.0
            pill_y = gy1 + 5.0
            pill_h = 17.5
            canvas.rect(pill_x, pill_y, gt_w, pill_h, fill=st["header_bg"], stroke="none", rx=4.0)
            canvas.text(pill_x + 7.0, pill_y + 8.8, g_title, size=10.2, fill=st["text"], weight=700, anchor="start")
            group_pill_obstacles.append((pill_x, pill_y, pill_x + gt_w, pill_y + pill_h))
            if g.badge:
                draw_arch_badge(canvas, gx2 - 8.0, gy1 + 13.8, g.badge, role=g.role, lang=lang, font_size=9.5, anchor="end")
            group_rects.append((gx1, gy1, gx2, gy2))

        # 2) Resolve edge ports & distribute multiple connections cleanly on shared sides
        def _auto_ports(edge: ArchEdge) -> tuple[str, str]:
            sx, sy, sw, sh = pos[edge.src]
            dx, dy, dw, dh = pos[edge.dst]
            scx, scy = sx + sw / 2.0, sy + sh / 2.0
            dcx, dcy = dx + dw / 2.0, dy + dh / 2.0
            sp = edge.src_port
            dp = edge.dst_port
            if edge.routing == "u_top":
                return (sp if sp != "auto" else "top", dp if dp != "auto" else "top")
            if edge.routing == "u_bottom":
                return (sp if sp != "auto" else "bottom", dp if dp != "auto" else "bottom")
            if sp == "auto" and dp == "auto":
                if abs(scx - dcx) >= abs(scy - dcy):
                    return ("right", "left") if dcx >= scx else ("left", "right")
                return ("bottom", "top") if dcy >= scy else ("top", "bottom")
            if sp == "auto":
                sp = "right" if dcx >= scx else "left"
            if dp == "auto":
                dp = "left" if dcx >= scx else "right"
            return (sp, dp)

        resolved_ports: list[tuple[int, ArchEdge, str, str]] = []
        port_usage: dict[tuple[str, str], list[tuple[float, int, str]]] = {}
        for idx, edge in enumerate(self.edges):
            if edge.src not in pos or edge.dst not in pos:
                continue
            sp, dp = _auto_ports(edge)
            resolved_ports.append((idx, edge, sp, dp))
            sx, sy, sw, sh = pos[edge.src]
            dx, dy, dw, dh = pos[edge.dst]
            # Sort key is the opposite node's orthogonal coordinate to prevent crossings
            s_key = (dy + dh / 2.0) if sp in {"left", "right"} else (dx + dw / 2.0)
            d_key = (sy + sh / 2.0) if dp in {"left", "right"} else (sx + sw / 2.0)
            port_usage.setdefault((edge.src, sp), []).append((s_key, idx, "src"))
            port_usage.setdefault((edge.dst, dp), []).append((d_key, idx, "dst"))

        port_coords: dict[tuple[int, str], tuple[float, float]] = {}
        edge_by_idx = {idx: edge for idx, edge, _, _ in resolved_ports}
        for (nid, side), entries in port_usage.items():
            entries.sort(key=lambda t: (t[0], t[1]))
            nx, ny, nw, nh = pos[nid]
            k = len(entries)
            for rank, (_, e_idx, end_tag) in enumerate(entries):
                edge_obj = edge_by_idx[e_idx]
                explicit_frac = edge_obj.src_port_frac if end_tag == "src" else edge_obj.dst_port_frac
                frac = float(explicit_frac) if explicit_frac is not None else ((rank + 1) / (k + 1))
                if side == "right":
                    pt = (nx + nw + 1.0, ny + frac * nh)
                elif side == "left":
                    pt = (nx - 2.0, ny + frac * nh)
                elif side == "top":
                    pt = (nx + frac * nw, ny - 1.5)
                else:  # bottom
                    pt = (nx + frac * nw, ny + nh + 1.5)
                port_coords[(e_idx, end_tag)] = pt

        # 3) Draw nodes first so obstacle list is crisp, then draw arrows cleanly between/above
        node_obstacles: list[tuple[float, float, float, float]] = []
        for nd in self.nodes:
            nx, ny, nw, nh = pos[nd.id]
            node_obstacles.append((nx, ny, nx + nw, ny + nh))
            st = role_style(nd.role)
            canvas.rect(
                nx,
                ny,
                nw,
                nh,
                fill=PALETTE["surface"],
                stroke=st["stroke"],
                stroke_width=1.45,
                rx=7.0,
                dash="5,3" if nd.dashed else "",
            )
            t_lines = node_title_lines[nd.id]
            header_h = max(24.0, len(t_lines) * 14.8 + 9.0)
            canvas.rect(nx + 1.0, ny + 1.0, nw - 2.0, header_h, fill=st["fill"], stroke="none", rx=6.0)
            if header_h > 10.0:
                canvas.rect(nx + 1.0, ny + header_h - 5.0, nw - 2.0, 6.0, fill=st["fill"], stroke="none", rx=0.0)
            canvas.line(nx + 1.0, ny + header_h + 1.0, nx + nw - 1.0, ny + header_h + 1.0, stroke=st["border_soft"], stroke_width=0.95)
            canvas.multiline_text(
                nx + nw / 2.0,
                ny + 1.0 + header_h / 2.0,
                t_lines,
                size=11.4,
                line_height=1.28,
                fill=st["text"],
                weight=700,
                anchor="middle",
                v_align="middle",
                math_sub_sup=nd.math_sub_sup,
            )

            cur_y = ny + header_h + 8.0
            for wls in node_body_lines[nd.id]:
                th = canvas.multiline_text(
                    nx + 9.0,
                    cur_y,
                    wls,
                    size=10.5,
                    line_height=1.36,
                    fill=PALETTE["ink_2"],
                    anchor="start",
                    mono=nd.mono_lines,
                    v_align="top",
                    math_sub_sup=nd.math_sub_sup,
                )
                cur_y += th + 3.0

            if nd.badge:
                draw_arch_badge(
                    canvas,
                    nx + nw / 2.0,
                    ny + nh - 13.0,
                    nd.badge,
                    role=nd.role,
                    lang=lang,
                    font_size=9.5,
                    anchor="middle",
                )

        # 4) Draw semantic bus arrows with stacked U-detours and obstacle avoidance
        u_top_rank = 0
        u_bot_rank = 0
        min_node_y = min(r[1] for r in pos.values()) if pos else header_end_y
        max_node_y = max(r[1] + r[3] for r in pos.values()) if pos else diagram_bottom
        top_group_y = min((r[1] for r in group_rects), default=min_node_y)
        bot_group_y = max((r[3] for r in group_rects), default=max_node_y)

        drawn_label_obs = list(node_obstacles) + list(group_pill_obstacles)
        for e_idx, edge, sp, dp in resolved_ports:
            x1, y1 = port_coords[(e_idx, "src")]
            x2, y2 = port_coords[(e_idx, "dst")]
            via_x = edge.via_x
            if via_x is None and edge.via_x_frac is not None:
                via_x = x1 + float(edge.via_x_frac) * (x2 - x1)
            via_y = edge.via_y
            u_off = edge.u_offset
            if edge.routing == "u_top" and via_y is None:
                u_top_rank += 1
                via_y = top_group_y - (16.0 + (u_top_rank - 1) * 26.0)
            elif edge.routing == "u_bottom" and via_y is None:
                u_bot_rank += 1
                via_y = bot_group_y + (16.0 + (u_bot_rank - 1) * 26.0)

            max_lbl_w: float | None = None
            if sp in {"left", "right"} and dp in {"left", "right"} and edge.routing not in {"u_top", "u_bottom"}:
                span_x = abs(x2 - x1)
                if span_x >= 46.0:
                    max_lbl_w = max(46.0, span_x - 10.0)

            eb = draw_bus_arrow(
                canvas,
                x1,
                y1,
                x2,
                y2,
                kind=edge.kind,
                label=edge.label,
                tensor_pill=edge.tensor_pill,
                lang=lang,
                routing=edge.routing,
                via_x=via_x,
                via_y=via_y,
                u_offset=u_off,
                label_pos=edge.label_pos,
                label_dy=edge.label_dy,
                pill_pos=edge.pill_pos,
                bidirectional=edge.bidirectional,
                obstacles=drawn_label_obs,
                max_label_width=max_lbl_w,
            )
            if edge.label or edge.tensor_pill:
                drawn_label_obs.append(eb)

        # 5) Bottom Legend Bar & Takeaway Footer
        y_cur = diagram_bottom
        if self.show_legend:
            y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=self.pad_x) + 10.0
        if foot_s:
            canvas.draw_arch_footer(foot_s, y_cur, pad_x=self.pad_x, role=self.footer_role)

        return canvas.to_svg(), canvas

    def render_bilingual(self) -> dict[str, tuple[str, ArchSvgCanvas]]:
        """Render both 'zh' and 'en' SVGs in one call."""
        return {"zh": self.render("zh"), "en": self.render("en")}


# ---------------------------------------------------------------------------
# Engine 2: ArchTopologyCompare (2–4 System Family Topology Comparison)
# ---------------------------------------------------------------------------

@dataclass
class CompareNode:
    """A topology module inside one system of ArchTopologyCompare."""

    id: str
    role: str
    title: BilingualText
    lines: Sequence[BilingualText] = ()
    badge: BilingualText | None = None
    dashed: bool = False
    mono_lines: bool = False
    width_weight: float = 1.0
    math_sub_sup: bool = False


@dataclass
class CompareLink:
    """Optional explicit link inside one system (auto-chained when omitted)."""

    src: str
    dst: str
    kind: Literal["data", "control", "interrupt"] = "data"
    label: BilingualText | None = None
    tensor_pill: BilingualText | None = None
    routing: str = "auto"  # auto | straight | u_top | u_bottom | h_mid | v_mid
    u_offset: float = 18.0


@dataclass
class TopologySystem:
    """One system lane or column in ArchTopologyCompare."""

    name: BilingualText
    nodes: Sequence[CompareNode]
    subtitle: BilingualText | None = None
    links: Sequence[CompareLink] = ()
    highlight_badge: BilingualText | None = None
    highlight_role: str = "backbone"
    summary: BilingualText | None = None
    accent_role: str = "encode"


@dataclass
class DimensionRow:
    """One comparison row in the optional bottom dimension matrix."""

    dimension: BilingualText
    values: Sequence[BilingualText]
    highlight_idx: int | None = None


class ArchTopologyCompare:
    """Compare 2–4 peer architectures via horizontal lanes or side-by-side columns (W = 1140.0)."""

    def __init__(
        self,
        title: BilingualText,
        systems: Sequence[TopologySystem],
        *,
        mode: Literal["lanes", "columns"] = "lanes",
        dimensions: Sequence[DimensionRow] = (),
        subtitle: BilingualText | None = None,
        footer: BilingualText | None = None,
        footer_role: str = "backbone",
        show_legend: bool = True,
        legend_roles: Sequence[str] | None = None,
        legend_lines: Sequence[str] | None = None,
        width: float = DEFAULT_ARCH_WIDTH,
        pad_x: float = 20.0,
        lane_gap: float = 14.0,
        col_gap: float = 16.0,
        link_gap_pad: float = 24.0,
        header_w: float | None = None,
    ) -> None:
        self.title = title
        self.systems = list(systems)
        self.mode = mode
        self.dimensions = list(dimensions)
        self.subtitle = subtitle
        self.footer = footer
        self.footer_role = footer_role
        self.show_legend = show_legend
        self.legend_roles = list(legend_roles) if legend_roles is not None else None
        self.legend_lines = list(legend_lines) if legend_lines is not None else None
        self.width = float(width)
        self.pad_x = float(pad_x)
        self.lane_gap = float(lane_gap)
        self.col_gap = float(col_gap)
        self.link_gap_pad = float(link_gap_pad)
        self.header_w = float(header_w) if header_w is not None else None

    def _effective_links(self, sys_obj: TopologySystem) -> list[CompareLink]:
        if sys_obj.links:
            return list(sys_obj.links)
        return [
            CompareLink(src=sys_obj.nodes[i].id, dst=sys_obj.nodes[i + 1].id, kind="data")
            for i in range(len(sys_obj.nodes) - 1)
        ]

    def _resolve_legend_items(self) -> tuple[list[str], list[str]]:
        if self.legend_roles is not None:
            roles = list(self.legend_roles)
        else:
            used_roles = {nd.role for s in self.systems for nd in s.nodes}
            roles = [r for r in ("input", "encode", "backbone", "decode", "output") if r in used_roles]
            if not roles:
                roles = ["input", "encode", "backbone", "decode", "output"]
        if self.legend_lines is not None:
            lines = list(self.legend_lines)
        else:
            used_kinds = {lk.kind for s in self.systems for lk in self._effective_links(s)}
            lines = [k for k in ("data", "control", "interrupt") if k in used_kinds]
            if not lines:
                lines = ["data"]
        return roles, lines

    def _measure_dimension_table(self, avail_w: float, lang: str) -> tuple[float, float, list[float], list[tuple[list[str], list[list[str]]]]]:
        if not self.dimensions:
            return (0.0, 0.0, [], [])
        nsys = len(self.systems)
        dim_col_w = min(195.0, max(132.0, max(measure_max_width(d.dimension, font_size=10.5, bold=True) for d in self.dimensions) + 22.0))
        val_col_w = (avail_w - dim_col_w) / max(nsys, 1)

        row_heights: list[float] = []
        wrapped_rows: list[tuple[list[str], list[list[str]]]] = []
        for drow in self.dimensions:
            dl = wrap_text_lang(drow.dimension, dim_col_w - 16.0, lang, font_size=10.5, bold=True)
            vls = [
                wrap_text_lang(drow.values[i] if i < len(drow.values) else "", val_col_w - 16.0, lang, font_size=10.5)
                for i in range(nsys)
            ]
            max_lines = max([len(dl)] + [len(v) for v in vls] + [1])
            rh = max(28.0, max_lines * 14.5 + 10.0)
            row_heights.append(rh)
            wrapped_rows.append((dl, vls))

        header_h = 26.0
        total_h = header_h + sum(row_heights)
        return (total_h, dim_col_w, row_heights, wrapped_rows)

    def _draw_dimension_table(
        self,
        canvas: ArchSvgCanvas,
        x: float,
        y: float,
        avail_w: float,
        dim_col_w: float,
        row_heights: Sequence[float],
        wrapped_rows: Sequence[tuple[list[str], list[list[str]]]],
        lang: str,
    ) -> float:
        nsys = len(self.systems)
        val_col_w = (avail_w - dim_col_w) / max(nsys, 1)
        header_h = 26.0
        total_h = header_h + sum(row_heights)

        canvas.rect(x, y, avail_w, total_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.15, rx=6.5)
        canvas.rect(x + 1.0, y + 1.0, avail_w - 2.0, header_h, fill=PALETTE["panel"], stroke="none", rx=5.5)
        canvas.line(x, y + header_h, x + avail_w, y + header_h, stroke=PALETTE["line_strong"], stroke_width=1.0)

        dim_hdr = T("对比维度", "Dimension").pick(lang)
        canvas.text(x + 10.0, y + header_h / 2.0, dim_hdr, size=10.5, fill=PALETTE["ink"], weight=700, anchor="start")
        for i, sys_obj in enumerate(self.systems):
            vx = x + dim_col_w + i * val_col_w
            canvas.line(vx, y, vx, y + total_h, stroke=PALETTE["line"], stroke_width=0.9)
            st = role_style(sys_obj.accent_role)
            canvas.text(vx + val_col_w / 2.0, y + header_h / 2.0, pick_text(sys_obj.name, lang), size=10.5, fill=st["text"], weight=700, anchor="middle")

        cur_y = y + header_h
        for r_idx, (drow, rh, (dl, vls)) in enumerate(zip(self.dimensions, row_heights, wrapped_rows)):
            if r_idx > 0:
                canvas.line(x, cur_y, x + avail_w, cur_y, stroke=PALETTE["line"], stroke_width=0.85)
            if r_idx % 2 == 1:
                canvas.rect(x + 1.0, cur_y + 0.5, avail_w - 2.0, rh - 1.0, fill="#FAF9F5", stroke="none")
            canvas.multiline_text(x + 10.0, cur_y + rh / 2.0, dl, size=10.5, line_height=1.34, fill=PALETTE["ink"], weight=700, anchor="start", v_align="middle")
            for i in range(nsys):
                vx = x + dim_col_w + i * val_col_w
                if drow.highlight_idx is not None and drow.highlight_idx == i:
                    st = role_style(self.systems[i].accent_role)
                    canvas.rect(vx + 2.0, cur_y + 2.0, val_col_w - 4.0, rh - 4.0, fill=st["tint"], stroke=st["border_soft"], stroke_width=0.8, rx=4.0)
                    fc = st["text"]
                    fw: int | str = 700
                else:
                    fc = PALETTE["ink_2"]
                    fw = 400
                canvas.multiline_text(vx + val_col_w / 2.0, cur_y + rh / 2.0, vls[i], size=10.5, line_height=1.34, fill=fc, weight=fw, anchor="middle", v_align="middle")
            cur_y += rh
        return y + total_h

    def _render_lanes(self, lang: str) -> tuple[str, ArchSvgCanvas]:
        title_s = pick_text(self.title, lang)
        sub_s = pick_text(self.subtitle, lang)
        foot_s = pick_text(self.footer, lang)
        avail_w = self.width - 2.0 * self.pad_x

        has_right_summary = any(s.summary is not None for s in self.systems)
        if self.header_w is not None:
            left_w = self.header_w
        else:
            max_badge_w = 0.0
            for sys_obj in self.systems:
                if sys_obj.highlight_badge:
                    bw_both = measure_max_width(sys_obj.highlight_badge, font_size=9.5, mono=True, bold=True) + 12.0
                    max_badge_w = max(max_badge_w, bw_both)
            # Badge starts at pad_x + 14.0; keep >= 10 px clearance from vertical divider at pad_x + left_w
            needed_left = (14.0 + max_badge_w + 10.0) if max_badge_w > 0.0 else 178.0
            left_w = max(178.0, min(244.0, needed_left))
        right_w = 166.0 if has_right_summary else 0.0
        chain_pad_x = 14.0
        chain_x0 = self.pad_x + left_w + chain_pad_x
        chain_w = avail_w - left_w - (right_w + chain_pad_x if has_right_summary else 0.0) - 2.0 * chain_pad_x

        # Measure each lane height dynamically
        lane_plans: list[dict[str, object]] = []
        for sys_obj in self.systems:
            links = self._effective_links(sys_obj)
            n = len(sys_obj.nodes)
            base_gap = 28.0 if n <= 4 else 22.0
            node_idx_map = {nd.id: idx for idx, nd in enumerate(sys_obj.nodes)}
            node_gaps = [base_gap] * max(0, n - 1)
            for lk in links:
                if lk.routing in {"u_top", "u_bottom"}:
                    continue
                si = node_idx_map.get(lk.src)
                di = node_idx_map.get(lk.dst)
                if si is not None and di is not None and abs(di - si) == 1:
                    gi = min(si, di)
                    need = base_gap
                    if lk.tensor_pill:
                        need = max(need, measure_max_width(lk.tensor_pill, font_size=MIN_LABEL_FONT_SIZE, mono=True, bold=True) + self.link_gap_pad)
                    if lk.label:
                        need = max(need, measure_max_width(lk.label, font_size=MIN_LABEL_FONT_SIZE, bold=True) + self.link_gap_pad)
                    node_gaps[gi] = max(node_gaps[gi], min(need, 118.0))

            min_node_avg = 96.0 if self.link_gap_pad > 30.0 else 108.0
            max_gap_budget = max(base_gap * max(0, n - 1), chain_w - n * min_node_avg)
            if sum(node_gaps) > max_gap_budget and sum(node_gaps) > 1.0:
                sc = max_gap_budget / sum(node_gaps)
                node_gaps = [max(20.0, g * sc) for g in node_gaps]

            # Max-Width-of-Both proportional node widths
            demands = []
            for nd in sys_obj.nodes:
                wt = measure_max_width(nd.title, font_size=11.0, bold=True) + 18.0
                wl = max((min(200.0, measure_max_width(ln, font_size=10.5, mono=nd.mono_lines) + 18.0) for ln in nd.lines), default=110.0)
                demands.append(max(106.0, wt, wl) * max(0.5, nd.width_weight))
            d_sum = sum(demands) or 1.0
            usable = chain_w - sum(node_gaps)
            n_widths = [usable * d / d_sum for d in demands]

            wrapped_nodes: list[tuple[list[str], list[list[str]], float]] = []
            max_nh = 56.0
            for nd, nw in zip(sys_obj.nodes, n_widths):
                iw = max(56.0, nw - 14.0)
                tl = wrap_text_lang(nd.title, iw, lang, font_size=11.0, bold=True) or [pick_text(nd.title, lang)]
                hh = max(23.0, len(tl) * 14.2 + 8.0)
                bl = [wrap_text_lang(ln, iw, lang, font_size=10.5, mono=nd.mono_lines) for ln in nd.lines]
                bl = [b for b in bl if b]
                bh = sum(len(b) * 14.0 + 2.0 for b in bl)
                badge_h = 20.0 if nd.badge else 0.0
                nh = max(52.0, hh + (7.0 if bl else 4.0) + bh + badge_h + 7.0)
                wrapped_nodes.append((tl, bl, hh))
                max_nh = max(max_nh, nh)

            # Left identity box height
            l_name = wrap_text_lang(sys_obj.name, left_w - 22.0, lang, font_size=12.0, bold=True)
            l_sub = wrap_text_lang(sys_obj.subtitle, left_w - 22.0, lang, font_size=10.5) if sys_obj.subtitle else []
            left_h = 14.0 + len(l_name) * 16.0 + (len(l_sub) * 14.5 + 4.0 if l_sub else 0.0) + (24.0 if sys_obj.highlight_badge else 4.0) + 10.0

            # Right summary box height
            r_sum = wrap_text_lang(sys_obj.summary, right_w - 18.0, lang, font_size=10.5) if (has_right_summary and sys_obj.summary) else []
            right_h = (len(r_sum) * 14.5 + 24.0) if r_sum else 0.0

            has_top_detour = any(lk.routing == "u_top" for lk in links)
            has_bot_detour = any(lk.routing == "u_bottom" for lk in links)
            pad_top = 34.0 if has_top_detour else 12.0
            pad_bot = 34.0 if has_bot_detour else 12.0
            lane_h = max(left_h, right_h, max_nh + pad_top + pad_bot)

            lane_plans.append(
                {
                    "sys": sys_obj,
                    "links": links,
                    "node_gaps": node_gaps,
                    "n_widths": n_widths,
                    "wrapped_nodes": wrapped_nodes,
                    "node_h": max_nh,
                    "l_name": l_name,
                    "l_sub": l_sub,
                    "r_sum": r_sum,
                    "pad_top": pad_top,
                    "pad_bot": pad_bot,
                    "lane_h": lane_h,
                }
            )

        header_end_y = _estimate_header_height(title_s, sub_s, self.width, self.pad_x, lang)
        lanes_total_h = sum(float(p["lane_h"]) for p in lane_plans) + max(0, len(lane_plans) - 1) * self.lane_gap
        dim_h, dim_col_w, dim_rh, dim_wrapped = self._measure_dimension_table(avail_w, lang)

        l_roles, l_lines = self._resolve_legend_items()
        legend_h = _estimate_legend_height(self.width, self.pad_x, lang, l_roles, l_lines) if self.show_legend else 0.0
        footer_h = _estimate_footer_height(foot_s, self.width, self.pad_x, lang)

        total_h = header_end_y + lanes_total_h + 12.0
        if dim_h > 0:
            total_h += dim_h + 12.0
        if legend_h > 0:
            total_h += legend_h + 10.0
        if footer_h > 0:
            total_h += footer_h + 10.0
        total_h += 14.0

        canvas = ArchSvgCanvas(self.width, total_h, title=title_s, desc=sub_s or title_s, lang=lang)
        y_cur = canvas.draw_arch_header(title_s, sub_s, pad_x=self.pad_x)

        for plan in lane_plans:
            sys_obj: TopologySystem = plan["sys"]  # type: ignore[assignment]
            links: list[CompareLink] = plan["links"]  # type: ignore[assignment]
            node_gaps: list[float] = plan["node_gaps"]  # type: ignore[assignment]
            n_widths: list[float] = plan["n_widths"]  # type: ignore[assignment]
            wrapped_nodes: list[tuple[list[str], list[list[str]], float]] = plan["wrapped_nodes"]  # type: ignore[assignment]
            node_h: float = plan["node_h"]  # type: ignore[assignment]
            l_name: list[str] = plan["l_name"]  # type: ignore[assignment]
            l_sub: list[str] = plan["l_sub"]  # type: ignore[assignment]
            r_sum: list[str] = plan["r_sum"]  # type: ignore[assignment]
            pad_top: float = plan["pad_top"]  # type: ignore[assignment]
            pad_bot: float = plan["pad_bot"]  # type: ignore[assignment]
            lane_h: float = plan["lane_h"]  # type: ignore[assignment]

            ast = role_style(sys_obj.accent_role)
            # Lane outer card
            canvas.rect(self.pad_x, y_cur, avail_w, lane_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.2, rx=7.5)
            # Left identity panel
            canvas.rect(self.pad_x + 1.0, y_cur + 1.0, left_w, lane_h - 2.0, fill=ast["tint"], stroke="none", rx=6.5)
            canvas.rect(self.pad_x, y_cur, 5.0, lane_h, fill=ast["stroke"], stroke="none", rx=2.5)
            canvas.line(self.pad_x + left_w, y_cur + 1.0, self.pad_x + left_w, y_cur + lane_h - 1.0, stroke=ast["border_soft"], stroke_width=1.0)

            ly = y_cur + 14.0
            nh_name = canvas.multiline_text(self.pad_x + 14.0, ly, l_name, size=12.0, line_height=1.32, fill=ast["text"], weight=700)
            ly += nh_name + 4.0
            if l_sub:
                canvas.multiline_text(self.pad_x + 14.0, ly, l_sub, size=10.5, line_height=1.35, fill=PALETTE["ink_3"])
            if sys_obj.highlight_badge:
                draw_arch_badge(
                    canvas,
                    self.pad_x + 14.0,
                    y_cur + lane_h - 15.0,
                    sys_obj.highlight_badge,
                    role=sys_obj.highlight_role,
                    lang=lang,
                    font_size=9.5,
                    anchor="start",
                )

            # Nodes in chain
            ny = y_cur + pad_top + max(0.0, (lane_h - pad_top - pad_bot - node_h) / 2.0)
            nx = chain_x0
            npos: dict[str, tuple[float, float, float, float]] = {}
            obs: list[tuple[float, float, float, float]] = []
            for nd_idx, (nd, nw, (tl, bl, hh)) in enumerate(zip(sys_obj.nodes, n_widths, wrapped_nodes)):
                npos[nd.id] = (nx, ny, nw, node_h)
                obs.append((nx, ny, nx + nw, ny + node_h))
                nst = role_style(nd.role)
                canvas.rect(
                    nx,
                    ny,
                    nw,
                    node_h,
                    fill=PALETTE["surface"],
                    stroke=nst["stroke"],
                    stroke_width=1.35,
                    rx=6.0,
                    dash="5,3" if nd.dashed else "",
                )
                canvas.rect(nx + 1.0, ny + 1.0, nw - 2.0, hh, fill=nst["fill"], stroke="none", rx=5.0)
                if hh > 10.0:
                    canvas.rect(nx + 1.0, ny + hh - 4.0, nw - 2.0, 5.0, fill=nst["fill"], stroke="none", rx=0.0)
                canvas.line(nx + 1.0, ny + hh + 1.0, nx + nw - 1.0, ny + hh + 1.0, stroke=nst["border_soft"], stroke_width=0.85)
                canvas.multiline_text(
                    nx + nw / 2.0,
                    ny + 1.0 + hh / 2.0,
                    tl,
                    size=11.0,
                    line_height=1.28,
                    fill=nst["text"],
                    weight=700,
                    anchor="middle",
                    v_align="middle",
                    math_sub_sup=nd.math_sub_sup,
                )
                cy = ny + hh + 6.5
                for b in bl:
                    th = canvas.multiline_text(
                        nx + 7.5,
                        cy,
                        b,
                        size=10.5,
                        line_height=1.34,
                        fill=PALETTE["ink_2"],
                        mono=nd.mono_lines,
                        math_sub_sup=nd.math_sub_sup,
                    )
                    cy += th + 2.0
                if nd.badge:
                    draw_arch_badge(canvas, nx + nw / 2.0, ny + node_h - 12.0, nd.badge, role=nd.role, lang=lang, font_size=9.5, anchor="middle")
                nx += nw + (node_gaps[nd_idx] if nd_idx < len(node_gaps) else 0.0)

            # Links inside lane
            for lk in links:
                if lk.src not in npos or lk.dst not in npos:
                    continue
                sx, sy, sw, sh = npos[lk.src]
                dx, dy, dw, dh = npos[lk.dst]
                if lk.routing == "u_top":
                    x1, y1 = sx + sw / 2.0, sy - 1.0
                    x2, y2 = dx + dw / 2.0, dy - 1.0
                    via_y = ny - max(16.0, min(lk.u_offset, pad_top - 10.0))
                    draw_bus_arrow(canvas, x1, y1, x2, y2, kind=lk.kind, label=lk.label, tensor_pill=lk.tensor_pill, lang=lang, routing="u_top", via_y=via_y, obstacles=obs)
                elif lk.routing == "u_bottom":
                    x1, y1 = sx + sw / 2.0, sy + sh + 1.0
                    x2, y2 = dx + dw / 2.0, dy + dh + 1.0
                    via_y = ny + node_h + max(16.0, min(lk.u_offset, pad_bot - 10.0))
                    draw_bus_arrow(canvas, x1, y1, x2, y2, kind=lk.kind, label=lk.label, tensor_pill=lk.tensor_pill, lang=lang, routing="u_bottom", via_y=via_y, obstacles=obs)
                else:
                    if dx >= sx:
                        x1, y1 = sx + sw + 1.0, sy + sh / 2.0
                        x2, y2 = dx - 2.0, dy + dh / 2.0
                    else:
                        x1, y1 = sx - 1.0, sy + sh / 2.0
                        x2, y2 = dx + dw + 2.0, dy + dh / 2.0
                    span_x = abs(x2 - x1)
                    max_lw = max(46.0, span_x - 8.0) if span_x >= 46.0 else None
                    draw_bus_arrow(canvas, x1, y1, x2, y2, kind=lk.kind, label=lk.label, tensor_pill=lk.tensor_pill, lang=lang, routing=lk.routing, obstacles=obs, max_label_width=max_lw)

            # Right summary column
            if has_right_summary:
                rx0 = self.pad_x + avail_w - right_w
                canvas.line(rx0, y_cur + 8.0, rx0, y_cur + lane_h - 8.0, stroke=PALETTE["line"], stroke_width=1.0)
                if r_sum:
                    canvas.multiline_text(rx0 + 10.0, y_cur + lane_h / 2.0, r_sum, size=10.5, line_height=1.38, fill=PALETTE["ink_2"], v_align="middle")

            y_cur += lane_h + self.lane_gap

        y_cur = y_cur - self.lane_gap + 12.0
        if dim_h > 0:
            y_cur = self._draw_dimension_table(canvas, self.pad_x, y_cur, avail_w, dim_col_w, dim_rh, dim_wrapped, lang) + 12.0
        if self.show_legend:
            y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=self.pad_x) + 10.0
        if foot_s:
            canvas.draw_arch_footer(foot_s, y_cur, pad_x=self.pad_x, role=self.footer_role)

        return canvas.to_svg(), canvas

    def _render_columns(self, lang: str) -> tuple[str, ArchSvgCanvas]:
        title_s = pick_text(self.title, lang)
        sub_s = pick_text(self.subtitle, lang)
        foot_s = pick_text(self.footer, lang)
        avail_w = self.width - 2.0 * self.pad_x
        nsys = max(1, len(self.systems))
        col_w = (avail_w - (nsys - 1) * self.col_gap) / nsys

        node_gap_y = 22.0
        col_plans: list[dict[str, object]] = []
        max_col_h = 180.0
        for sys_obj in self.systems:
            links = self._effective_links(sys_obj)
            has_detour = any(lk.routing in {"u_top", "u_bottom"} for lk in links)
            side_gutter = 24.0 if has_detour else 0.0
            node_w = col_w - 24.0 - side_gutter
            iw = max(80.0, node_w - 16.0)

            s_sub = wrap_text_lang(sys_obj.subtitle, col_w - 24.0, lang, font_size=10.5) if sys_obj.subtitle else []
            s_sum = wrap_text_lang(sys_obj.summary, col_w - 24.0, lang, font_size=10.5) if sys_obj.summary else []

            wrapped_nodes: list[tuple[list[str], list[list[str]], float, float]] = []
            nodes_h = 0.0
            for nd in sys_obj.nodes:
                tl = wrap_text_lang(nd.title, iw, lang, font_size=11.0, bold=True) or [pick_text(nd.title, lang)]
                hh = max(23.0, len(tl) * 14.2 + 8.0)
                bl = [wrap_text_lang(ln, iw, lang, font_size=10.5, mono=nd.mono_lines) for ln in nd.lines]
                bl = [b for b in bl if b]
                bh = sum(len(b) * 14.0 + 2.0 for b in bl)
                badge_h = 20.0 if nd.badge else 0.0
                nh = max(48.0, hh + (7.0 if bl else 4.0) + bh + badge_h + 7.0)
                wrapped_nodes.append((tl, bl, hh, nh))
                nodes_h += nh
            nodes_h += max(0, len(sys_obj.nodes) - 1) * node_gap_y

            head_h = 30.0
            sub_h = (len(s_sub) * 14.5 + 8.0) if s_sub else 0.0
            sum_h = (len(s_sum) * 14.5 + 10.0) if s_sum else 0.0
            badge_h = 26.0 if sys_obj.highlight_badge else 0.0
            col_h = head_h + 10.0 + sub_h + nodes_h + 12.0 + sum_h + badge_h + 10.0
            max_col_h = max(max_col_h, col_h)
            col_plans.append(
                {
                    "sys": sys_obj,
                    "links": links,
                    "node_w": node_w,
                    "s_sub": s_sub,
                    "s_sum": s_sum,
                    "wrapped_nodes": wrapped_nodes,
                    "head_h": head_h,
                    "sub_h": sub_h,
                }
            )

        header_end_y = _estimate_header_height(title_s, sub_s, self.width, self.pad_x, lang)
        dim_h, dim_col_w, dim_rh, dim_wrapped = self._measure_dimension_table(avail_w, lang)
        l_roles, l_lines = self._resolve_legend_items()
        legend_h = _estimate_legend_height(self.width, self.pad_x, lang, l_roles, l_lines) if self.show_legend else 0.0
        footer_h = _estimate_footer_height(foot_s, self.width, self.pad_x, lang)

        total_h = header_end_y + max_col_h + 12.0
        if dim_h > 0:
            total_h += dim_h + 12.0
        if legend_h > 0:
            total_h += legend_h + 10.0
        if footer_h > 0:
            total_h += footer_h + 10.0
        total_h += 14.0

        canvas = ArchSvgCanvas(self.width, total_h, title=title_s, desc=sub_s or title_s, lang=lang)
        y_top = canvas.draw_arch_header(title_s, sub_s, pad_x=self.pad_x)

        for c_idx, plan in enumerate(col_plans):
            sys_obj: TopologySystem = plan["sys"]  # type: ignore[assignment]
            links: list[CompareLink] = plan["links"]  # type: ignore[assignment]
            node_w: float = plan["node_w"]  # type: ignore[assignment]
            s_sub: list[str] = plan["s_sub"]  # type: ignore[assignment]
            s_sum: list[str] = plan["s_sum"]  # type: ignore[assignment]
            wrapped_nodes: list[tuple[list[str], list[list[str]], float, float]] = plan["wrapped_nodes"]  # type: ignore[assignment]
            head_h: float = plan["head_h"]  # type: ignore[assignment]

            cx = self.pad_x + c_idx * (col_w + self.col_gap)
            ast = role_style(sys_obj.accent_role)
            canvas.rect(cx, y_top, col_w, max_col_h, fill=PALETTE["surface"], stroke=ast["border_soft"], stroke_width=1.3, rx=7.5)
            canvas.rect(cx + 1.0, y_top + 1.0, col_w - 2.0, head_h, fill=ast["fill"], stroke="none", rx=6.5)
            canvas.rect(cx + 1.0, y_top + head_h - 5.0, col_w - 2.0, 6.0, fill=ast["fill"], stroke="none")
            canvas.line(cx + 1.0, y_top + head_h + 1.0, cx + col_w - 1.0, y_top + head_h + 1.0, stroke=ast["border_soft"], stroke_width=1.0)
            canvas.text(cx + col_w / 2.0, y_top + 1.0 + head_h / 2.0, pick_text(sys_obj.name, lang), size=12.0, fill=ast["text"], weight=700, anchor="middle")

            ny = y_top + head_h + 10.0
            if s_sub:
                sh = canvas.multiline_text(cx + col_w / 2.0, ny, s_sub, size=10.5, line_height=1.34, fill=PALETTE["ink_3"], anchor="middle")
                ny += sh + 8.0

            nx = cx + 12.0
            npos: dict[str, tuple[float, float, float, float]] = {}
            obs: list[tuple[float, float, float, float]] = []
            for nd, (tl, bl, hh, nh) in zip(sys_obj.nodes, wrapped_nodes):
                npos[nd.id] = (nx, ny, node_w, nh)
                obs.append((nx, ny, nx + node_w, ny + nh))
                nst = role_style(nd.role)
                canvas.rect(nx, ny, node_w, nh, fill=PALETTE["surface"], stroke=nst["stroke"], stroke_width=1.35, rx=6.0, dash="5,3" if nd.dashed else "")
                canvas.rect(nx + 1.0, ny + 1.0, node_w - 2.0, hh, fill=nst["fill"], stroke="none", rx=5.0)
                if hh > 10.0:
                    canvas.rect(nx + 1.0, ny + hh - 4.0, node_w - 2.0, 5.0, fill=nst["fill"], stroke="none")
                canvas.line(nx + 1.0, ny + hh + 1.0, nx + node_w - 1.0, ny + hh + 1.0, stroke=nst["border_soft"], stroke_width=0.85)
                canvas.multiline_text(
                    nx + node_w / 2.0,
                    ny + 1.0 + hh / 2.0,
                    tl,
                    size=11.0,
                    line_height=1.28,
                    fill=nst["text"],
                    weight=700,
                    anchor="middle",
                    v_align="middle",
                    math_sub_sup=nd.math_sub_sup,
                )
                cy = ny + hh + 6.5
                for b in bl:
                    th = canvas.multiline_text(nx + 8.0, cy, b, size=10.5, line_height=1.34, fill=PALETTE["ink_2"], mono=nd.mono_lines, math_sub_sup=nd.math_sub_sup)
                    cy += th + 2.0
                if nd.badge:
                    draw_arch_badge(canvas, nx + node_w / 2.0, ny + nh - 12.0, nd.badge, role=nd.role, lang=lang, font_size=9.5, anchor="middle")
                ny += nh + node_gap_y

            # Draw vertical/side-detour links
            for lk in links:
                if lk.src not in npos or lk.dst not in npos:
                    continue
                sx, sy, sw, sh = npos[lk.src]
                dx, dy, dw, dh = npos[lk.dst]
                if lk.routing in {"u_top", "u_bottom"}:
                    # Right-side orthogonal detour inside column gutter
                    gutter_x = nx + node_w + 14.0
                    draw_bus_arrow(
                        canvas,
                        sx + sw + 1.0,
                        sy + sh / 2.0,
                        dx + dw + 1.0,
                        dy + dh / 2.0,
                        kind=lk.kind,
                        label=lk.label,
                        tensor_pill=lk.tensor_pill,
                        lang=lang,
                        routing="h_mid",
                        via_x=gutter_x,
                        obstacles=obs,
                    )
                else:
                    if dy >= sy:
                        x1, y1 = sx + sw / 2.0, sy + sh + 1.0
                        x2, y2 = dx + dw / 2.0, dy - 2.0
                    else:
                        x1, y1 = sx + sw / 2.0, sy - 1.0
                        x2, y2 = dx + dw / 2.0, dy + dh + 2.0
                    draw_bus_arrow(canvas, x1, y1, x2, y2, kind=lk.kind, label=lk.label, tensor_pill=lk.tensor_pill, lang=lang, routing="straight", obstacles=obs)

            # Bottom summary + highlight badge aligned cleanly at column bottom
            bot_cursor = y_top + max_col_h - 14.0
            if sys_obj.highlight_badge:
                draw_arch_badge(canvas, cx + col_w / 2.0, bot_cursor - 2.0, sys_obj.highlight_badge, role=sys_obj.highlight_role, lang=lang, font_size=9.5, anchor="middle")
                bot_cursor -= 22.0
            if s_sum:
                canvas.multiline_text(cx + col_w / 2.0, bot_cursor, s_sum, size=10.5, line_height=1.34, fill=PALETTE["ink_2"], anchor="middle", v_align="bottom")

        y_cur = y_top + max_col_h + 12.0
        if dim_h > 0:
            y_cur = self._draw_dimension_table(canvas, self.pad_x, y_cur, avail_w, dim_col_w, dim_rh, dim_wrapped, lang) + 12.0
        if self.show_legend:
            y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=self.pad_x) + 10.0
        if foot_s:
            canvas.draw_arch_footer(foot_s, y_cur, pad_x=self.pad_x, role=self.footer_role)

        return canvas.to_svg(), canvas

    def render(self, lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
        if self.mode == "columns":
            return self._render_columns(lang)
        return self._render_lanes(lang)

    def render_bilingual(self) -> dict[str, tuple[str, ArchSvgCanvas]]:
        return {"zh": self.render("zh"), "en": self.render("en")}


# ---------------------------------------------------------------------------
# Comprehensive Architecture SVG Validator
# ---------------------------------------------------------------------------

def validate_arch_svg(
    svg_text: str,
    canvas: SvgCanvas,
    *,
    lang: str = "zh",
    expected_width: float = DEFAULT_ARCH_WIDTH,
    max_height: float | None = None,
    min_font_size: float = MIN_LABEL_FONT_SIZE,
    tol: float = 3.0,
) -> list[str]:
    """Validate XML well-formedness, bounds, bilingual purity, font floor, and hygiene."""
    errors: list[str] = []
    try:
        root = validate_svg_xml(svg_text)
    except ET.ParseError as exc:
        return [f"XML ParseError: {exc}"]

    # Width & viewBox checks
    w_attr = root.attrib.get("width", "")
    try:
        if abs(float(w_attr) - expected_width) > 1e-2:
            errors.append(f"width={w_attr!r} != expected {expected_width}")
    except ValueError:
        errors.append(f"Invalid width attribute: {w_attr!r}")

    if max_height is not None and canvas.height > max_height + 1e-2:
        errors.append(f"height={canvas.height:.1f} exceeds max_height={max_height:.1f}")

    if root.attrib.get("role") != "img" or root.find("{http://www.w3.org/2000/svg}title") is None:
        errors.append("Missing role='img' or <title>")

    # Raw LaTeX & circled digit & banned term checks
    if "_{" in svg_text or "^{" in svg_text:
        errors.append("Raw unrendered LaTeX sub/sup ('_{' or '^{') detected in SVG")
    if CIRCLED_DIGIT_RE.search(svg_text):
        errors.append("Forbidden circled digit (U+2460..U+2473) detected in SVG")
    for term in ARCH_BANNED_TERMS:
        if term in svg_text:
            errors.append(f"Banned colloquial term {term!r} detected")

    # Language-specific checks & font-size floor checks
    ns_text = "{http://www.w3.org/2000/svg}text"
    for elem in root.iter():
        if elem.tag == ns_text:
            fs_raw = elem.attrib.get("font-size", "")
            if fs_raw and not fs_raw.endswith("%"):
                try:
                    fs_val = float(fs_raw.replace("px", ""))
                    if fs_val < min_font_size - 1e-3:
                        errors.append(f"font-size={fs_val} < {min_font_size} px on text {''.join(elem.itertext())!r}")
                except ValueError:
                    errors.append(f"Unparseable font-size {fs_raw!r}")

    if lang == "en":
        visible_text = "".join(root.itertext())
        cjk_hits = CJK_RE.findall(visible_text)
        if cjk_hits:
            sample = "".join(cjk_hits[:12])
            errors.append(f"English SVG contains {len(cjk_hits)} CJK character(s): {sample!r}")

    # Bounds check
    for issue in canvas.validate_bounds(tol=tol):
        errors.append(issue)

    return errors


__all__ = [
    "ACCENT_GREEN",
    "ACCENT_RED",
    "ARCH_BANNED_TERMS",
    "ARCH_PALETTE",
    "ArchBlockDiagram",
    "ArchEdge",
    "ArchNode",
    "ArchSvgCanvas",
    "ArchTopologyCompare",
    "BUS_STYLES",
    "BilingualText",
    "CIRCLED_DIGIT_RE",
    "CJK_RE",
    "CompareLink",
    "CompareNode",
    "DEFAULT_ARCH_WIDTH",
    "DimensionRow",
    "FONT_SANS_EN",
    "FONT_SANS_ZH",
    "FONT_SERIF_EN",
    "FONT_SERIF_ZH",
    "LINE_LEGEND_LABELS",
    "MIN_BODY_FONT_SIZE",
    "MIN_LABEL_FONT_SIZE",
    "ROLE_LEGEND_LABELS",
    "SubsystemGroup",
    "T",
    "TopologySystem",
    "bus_style",
    "draw_arch_badge",
    "draw_arch_legend_bar",
    "draw_bus_arrow",
    "draw_tensor_pill",
    "font_family_for",
    "measure_max_width",
    "measure_text",
    "pick_both",
    "pick_text",
    "role_style",
    "validate_arch_svg",
    "wrap_text_lang",
]
