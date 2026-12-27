"""Declarative warm-paper SVG template engine (scripts/svg_kit/layouts.py).

Design philosophy:
- Warm-paper editorial aesthetic matching speech_to_text/demo:
  background #F6F4EE, card #FFFFFF, ink #14191F, and 5 low-saturation semantic
  hues (teal #0F6A73, amber #B45309, red #B42318, green #1F6F4A, indigo #5B4B9A).
- Zero hand-tuned raw XML coordinate collisions:
  every layout estimates CJK/Latin text widths with a 25% safety margin,
  wraps long prose into <tspan> lines automatically, computes card heights
  dynamically, adds accessibility attributes (role="img", aria-label, <title>),
  and tracks bounding boxes for automated out-of-bounds self-checking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Sequence
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

_MATH_SUBSUP_RE = re.compile(
    r"(?:_(?:\{([^{}]+)\}|([A-Za-z0-9]))|\^(?:\{([^{}]+)\}|([A-Za-z0-9])))"
)


def _render_math_inline_tspans(
    text: str,
    size: float,
    *,
    line_x: float | None = None,
    line_dy: float | None = None,
    prev_end_dy: float = 0.0,
) -> tuple[str, float]:
    """Render inline math subscripts/superscripts as flat <tspan dy=... font-size='75%'> nodes.

    Returns ``(xml_inner, end_cur_dy)`` where ``end_cur_dy`` is the cumulative baseline shift
    at the end of the line so a subsequent line can compensate its ``dy``.
    """
    matches = list(_MATH_SUBSUP_RE.finditer(text))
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
        sub_tok = m.group(1) or m.group(2)
        sup_tok = m.group(3) or m.group(4)
        if sub_tok is not None:
            _emit(sub_tok, sub_y, True)
        elif sup_tok is not None:
            _emit(sup_tok, sup_y, True)
        pos = m.end()

    if pos < len(text):
        _emit(text[pos:], 0.0, False)

    return "".join(parts), cur_y

# ---------------------------------------------------------------------------
# Warm-Paper Color System & Typography
# ---------------------------------------------------------------------------

PALETTE: dict[str, str] = {
    "bg": "#F6F4EE",
    "surface": "#FFFFFF",
    "panel": "#FAF8F3",
    "ink": "#14191F",
    "ink_2": "#333E4A",
    "ink_3": "#4E5A67",
    "muted": "#66707C",
    "line": "#DBD5C7",
    "line_strong": "#B8B09E",
    "grid": "#ECE8DE",
}

SEMANTIC: dict[str, dict[str, str]] = {
    "teal": {
        "fg": "#0F6A73",
        "dark": "#0A4C53",
        "soft": "#E6F4F5",
        "tint": "#F2F9FA",
        "border": "#8BC5CB",
    },
    "amber": {
        "fg": "#B45309",
        "dark": "#803905",
        "soft": "#FDF3E2",
        "tint": "#FFF9F0",
        "border": "#E8C38A",
    },
    "red": {
        "fg": "#B42318",
        "dark": "#821810",
        "soft": "#FCECEB",
        "tint": "#FFF6F5",
        "border": "#E9A9A4",
    },
    "green": {
        "fg": "#1F6F4A",
        "dark": "#144F34",
        "soft": "#E7F4EE",
        "tint": "#F3FAF6",
        "border": "#92CCB1",
    },
    "indigo": {
        "fg": "#5B4B9A",
        "dark": "#3E326E",
        "soft": "#F0EEF9",
        "tint": "#F8F7FC",
        "border": "#BEB5E0",
    },
    "slate": {
        "fg": "#475569",
        "dark": "#26313E",
        "soft": "#EFECE5",
        "tint": "#FAF9F5",
        "border": "#C5BEB0",
    },
}

FONT_SANS = "'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', 'Menlo', 'Consolas', monospace"
FONT_SERIF = "'Songti SC', 'STSong', 'Noto Serif CJK SC', Georgia, serif"

# Reserve 25% width headroom across CJK / English platforms & font fallbacks
SAFETY_MARGIN: float = 1.25

_NO_BREAK_START = set("，。、；：！？）】》」』%.,;:!?)")


def color_token(name: str) -> dict[str, str]:
    """Resolve semantic color dictionary by name, defaulting to slate."""
    return SEMANTIC.get(name, SEMANTIC["slate"])


# ---------------------------------------------------------------------------
# CJK + Latin Width Estimator & Smart Line Wrapper
# ---------------------------------------------------------------------------

def _is_wide_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
        or 0x3000 <= code <= 0x303F
    )


def estimate_text_width(
    text: str,
    font_size: float = 12.0,
    *,
    mono: bool = False,
    bold: bool = False,
    safety: float = SAFETY_MARGIN,
) -> float:
    """Estimate rendered pixel width with CJK/Latin differentiation and headroom."""
    if not text:
        return 0.0
    total = 0.0
    bold_scale = 1.04 if bold else 1.0
    for ch in text:
        if _is_wide_char(ch):
            total += 1.02 * font_size
        elif ch == " ":
            total += 0.34 * font_size
        elif mono:
            total += 0.62 * font_size
        elif ch in "ilI1.,:;|!'\"":
            total += 0.34 * font_size
        elif ch in "mwMW@%#":
            total += 0.80 * font_size
        elif ch.isupper():
            total += 0.66 * font_size
        else:
            total += 0.54 * font_size
    return total * bold_scale * safety


def _tokenize_for_wrap(line: str) -> list[str]:
    """Split a paragraph into wrappable tokens (CJK per-char, Latin per-word)."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in line:
        if _is_wide_char(ch):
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


def wrap_text(
    text: str,
    max_width: float,
    font_size: float = 12.0,
    *,
    mono: bool = False,
    bold: bool = False,
    safety: float = SAFETY_MARGIN,
) -> list[str]:
    """Wrap multi-line Chinese/English text safely within max_width pixels."""
    if not text:
        return []
    effective_max = max(max_width, font_size * 3.0)
    out: list[str] = []
    for raw_para in text.split("\n"):
        if not raw_para:
            out.append("")
            continue
        if estimate_text_width(raw_para, font_size, mono=mono, bold=bold, safety=safety) <= effective_max:
            out.append(raw_para)
            continue
        tokens = _tokenize_for_wrap(raw_para)
        cur = ""
        for tok in tokens:
            if not cur and tok == " ":
                continue
            cand = cur + tok
            if estimate_text_width(cand, font_size, mono=mono, bold=bold, safety=safety) <= effective_max:
                cur = cand
            else:
                if cur and tok in _NO_BREAK_START:
                    # Keep closing punctuation attached rather than stranding at line start
                    cur = cand
                    continue
                if cur:
                    out.append(cur.rstrip())
                cur = "" if tok == " " else tok
                # Hard-split an extra-long unbroken token (e.g. long URL/identifier)
                while estimate_text_width(cur, font_size, mono=mono, bold=bold, safety=safety) > effective_max and len(cur) > 4:
                    cut = max(3, int(len(cur) * effective_max / estimate_text_width(cur, font_size, mono=mono, bold=bold, safety=safety)))
                    out.append(cur[:cut])
                    cur = cur[cut:]
        if cur:
            out.append(cur.rstrip())
    return out


# ---------------------------------------------------------------------------
# Self-Validating SVG Canvas
# ---------------------------------------------------------------------------

def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-3:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


@dataclass
class BBoxRecord:
    kind: str
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""


class SvgCanvas:
    """Structured SVG builder with accessibility tags, markers, and bounds tracking."""

    def __init__(
        self,
        width: float,
        height: float,
        *,
        title: str,
        desc: str = "",
        bg: str = PALETTE["bg"],
        border: str = PALETTE["line"],
        corner_r: float = 8.0,
    ) -> None:
        self.width = float(width)
        self.height = float(height)
        self.title = title
        self.desc = desc or title
        self.bg = bg
        self.border = border
        self.corner_r = corner_r
        self._elements: list[str] = []
        self._defs: list[str] = []
        self._markers: set[str] = set()
        self._bboxes: list[BBoxRecord] = []

        # Register standard arrow markers for all semantic + ink colors
        self._ensure_marker("ink", PALETTE["ink_2"])
        self._ensure_marker("muted", PALETTE["muted"])
        for cname, tok in SEMANTIC.items():
            self._ensure_marker(cname, tok["fg"])

    def _ensure_marker(self, key: str, color: str) -> str:
        mid = f"arrow-{key}"
        if mid not in self._markers:
            self._markers.add(mid)
            self._defs.append(
                f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
                f'<path d="M 0 1.2 L 9.2 5 L 0 8.8 z" fill="{color}"/></marker>'
            )
        return mid

    def _track(self, kind: str, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        self._bboxes.append(BBoxRecord(kind, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), label))

    def raw(self, snippet: str) -> None:
        self._elements.append(snippet)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "#FFFFFF",
        stroke: str = "none",
        stroke_width: float = 1.2,
        rx: float = 0.0,
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y)}"',
            f'width="{_fmt(w)}"',
            f'height="{_fmt(h)}"',
            f'fill="{fill}"',
        ]
        if rx > 0:
            attrs.append(f'rx="{_fmt(rx)}"')
        if stroke and stroke != "none":
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{_fmt(stroke_width)}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'fill-opacity="{_fmt(opacity)}"')
        self._elements.append(f'  <rect {" ".join(attrs)}/>')
        self._track("rect", x, y, x + w, y + h)

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str = "#FFFFFF",
        stroke: str = "none",
        stroke_width: float = 1.2,
    ) -> None:
        attrs = [f'cx="{_fmt(cx)}"', f'cy="{_fmt(cy)}"', f'r="{_fmt(r)}"', f'fill="{fill}"']
        if stroke and stroke != "none":
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{_fmt(stroke_width)}"')
        self._elements.append(f'  <circle {" ".join(attrs)}/>')
        self._track("circle", cx - r, cy - r, cx + r, cy + r)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = PALETTE["ink_2"],
        stroke_width: float = 1.5,
        dash: str = "",
        arrow_end: str = "",
        arrow_start: str = "",
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'x1="{_fmt(x1)}"',
            f'y1="{_fmt(y1)}"',
            f'x2="{_fmt(x2)}"',
            f'y2="{_fmt(y2)}"',
            f'stroke="{stroke}"',
            f'stroke-width="{_fmt(stroke_width)}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if arrow_end:
            attrs.append(f'marker-end="url(#arrow-{arrow_end})"')
        if arrow_start:
            attrs.append(f'marker-start="url(#arrow-{arrow_start})"')
        if opacity < 1.0:
            attrs.append(f'stroke-opacity="{_fmt(opacity)}"')
        self._elements.append(f'  <line {" ".join(attrs)}/>')
        self._track("line", x1, y1, x2, y2)

    def path(
        self,
        d: str,
        *,
        fill: str = "none",
        stroke: str = PALETTE["ink_2"],
        stroke_width: float = 1.5,
        dash: str = "",
        arrow_end: str = "",
        opacity: float = 1.0,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> None:
        attrs = [f'd="{d}"', f'fill="{fill}"']
        if stroke and stroke != "none":
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{_fmt(stroke_width)}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if arrow_end:
            attrs.append(f'marker-end="url(#arrow-{arrow_end})"')
        if opacity < 1.0:
            attrs.append(f'opacity="{_fmt(opacity)}"')
        self._elements.append(f'  <path {" ".join(attrs)}/>')
        if bounds is not None:
            self._track("path", *bounds)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = 12.0,
        fill: str = PALETTE["ink"],
        weight: str | int = 400,
        anchor: str = "start",
        mono: bool = False,
        serif: bool = False,
        baseline: str = "central",
        math_sub_sup: bool = False,
    ) -> float:
        family = FONT_MONO if mono else (FONT_SERIF if serif else FONT_SANS)
        inner = _render_math_inline_tspans(text, size)[0] if math_sub_sup else xml_escape(text)
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y)}"',
            f'font-size="{_fmt(size)}"',
            f'fill="{fill}"',
            f'font-weight="{weight}"',
            f'text-anchor="{anchor}"',
            f'dominant-baseline="{baseline}"',
            f'font-family="{xml_escape(family)}"',
        ]
        self._elements.append(f'  <text {" ".join(attrs)}>{inner}</text>')
        est_w = estimate_text_width(text, size, mono=mono, bold=(str(weight) in {"600", "700", "bold"}), safety=1.08)
        if anchor == "middle":
            x1, x2 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x1, x2 = x - est_w, x
        else:
            x1, x2 = x, x + est_w
        self._track("text", x1, y - size * 0.65, x2, y + size * 0.65, label=text[:28])
        return est_w

    def multiline_text(
        self,
        x: float,
        y: float,
        lines: Sequence[str],
        *,
        size: float = 11.5,
        line_height: float = 1.42,
        fill: str = PALETTE["ink_2"],
        weight: str | int = 400,
        anchor: str = "start",
        mono: bool = False,
        serif: bool = False,
        v_align: str = "top",
        math_sub_sup: bool = False,
    ) -> float:
        """Render wrapped lines as <text><tspan>...</tspan></text>; returns total height."""
        if not lines:
            return 0.0
        step = size * line_height
        total_h = size + (len(lines) - 1) * step
        if v_align == "middle":
            y0 = y - total_h / 2.0 + size * 0.5
        elif v_align == "bottom":
            y0 = y - total_h + size * 0.5
        else:
            y0 = y + size * 0.5

        family = FONT_MONO if mono else (FONT_SERIF if serif else FONT_SANS)
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y0)}"',
            f'font-size="{_fmt(size)}"',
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
                    size,
                    line_x=x,
                    line_dy=0.0 if idx == 0 else step,
                    prev_end_dy=prev_end_dy,
                )
                tspans.append(seg_xml)
            else:
                dy = "0" if idx == 0 else _fmt(step)
                tspans.append(f'<tspan x="{_fmt(x)}" dy="{dy}">{xml_escape(line) if line else "&#160;"}</tspan>')
            w_i = estimate_text_width(line, size, mono=mono, bold=is_bold, safety=1.08)
            if w_i > max_w:
                max_w = w_i

        self._elements.append(f'  <text {" ".join(attrs)}>{"".join(tspans)}</text>')
        if anchor == "middle":
            x1, x2 = x - max_w / 2.0, x + max_w / 2.0
        elif anchor == "end":
            x1, x2 = x - max_w, x
        else:
            x1, x2 = x, x + max_w
        top_y = y0 - size * 0.55
        bot_y = y0 + (len(lines) - 1) * step + size * 0.55
        self._track("multiline", x1, top_y, x2, bot_y, label=(lines[0] if lines else "")[:28])
        return total_h

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        header: str = "",
        color: str = "teal",
        fill: str = "#FFFFFF",
        header_h: float = 30.0,
        header_size: float = 12.5,
        rx: float = 7.0,
        dash: str = "",
        header_style: str = "solid",
    ) -> tuple[float, float, float, float]:
        """Draw a warm-paper rounded card with optional top banner; returns inner (ix, iy, iw, ih)."""
        tok = color_token(color)
        self.rect(x, y, w, h, fill=fill, stroke=tok["border"], stroke_width=1.35, rx=rx, dash=dash)
        if header:
            if header_style == "solid":
                self.rect(x + 1, y + 1, w - 2, header_h, fill=tok["fg"], stroke="none", rx=max(rx - 1, 2))
                # Square off bottom corners of header strip for crisp card union
                if header_h > 10:
                    self.rect(x + 1, y + header_h - 6, w - 2, 7, fill=tok["fg"], stroke="none", rx=0)
                self.text(
                    x + w / 2.0,
                    y + 1 + header_h / 2.0,
                    header,
                    size=header_size,
                    fill="#FFFFFF",
                    weight=700,
                    anchor="middle",
                )
            else:
                self.rect(x + 1, y + 1, w - 2, header_h, fill=tok["soft"], stroke="none", rx=max(rx - 1, 2))
                self.line(x + 1, y + header_h + 1, x + w - 1, y + header_h + 1, stroke=tok["border"], stroke_width=1.0)
                self.text(
                    x + 12,
                    y + 1 + header_h / 2.0,
                    header,
                    size=header_size,
                    fill=tok["dark"],
                    weight=700,
                    anchor="start",
                )
            return (x + 12, y + header_h + 10, w - 24, h - header_h - 18)
        return (x + 12, y + 10, w - 24, h - 20)

    def draw_header(self, title: str, subtitle: str = "", *, pad_x: float = 22.0, top_y: float = 18.0) -> float:
        """Draw warm-paper editorial figure header bar; returns next available y."""
        # Subtle top semantic accent rule
        self.rect(pad_x, top_y, 5, 38 if subtitle else 24, fill=SEMANTIC["teal"]["fg"], rx=2)
        self.text(pad_x + 14, top_y + 12, title, size=16.5, fill=PALETTE["ink"], weight=700, serif=True, anchor="start")
        y_next = top_y + 28
        if subtitle:
            self.text(pad_x + 14, top_y + 32, subtitle, size=11.5, fill=PALETTE["ink_3"], weight=400, anchor="start")
            y_next = top_y + 48
        self.line(pad_x, y_next, self.width - pad_x, y_next, stroke=PALETTE["line"], stroke_width=1.0)
        return y_next + 14

    def draw_legend(
        self,
        items: Sequence[tuple[str, str]],
        y: float,
        *,
        pad_x: float = 22.0,
    ) -> float:
        """Draw compact horizontal legend bar; returns next available y."""
        if not items:
            return y
        cur_x = pad_x
        for label, cname in items:
            tok = color_token(cname)
            self.rect(cur_x, y - 5.5, 11, 11, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=2.5)
            w_lbl = self.text(cur_x + 16, y, label, size=11.0, fill=PALETTE["ink_2"], weight=600, anchor="start")
            cur_x += 16 + w_lbl + 16
        return y + 18

    def draw_footer(self, text: str, y: float, *, pad_x: float = 22.0, color: str = "slate") -> float:
        """Draw clean bottom callout/takeaway bar; returns bottom y."""
        if not text:
            return y
        tok = color_token(color)
        box_w = self.width - 2 * pad_x
        lines = wrap_text(text, box_w - 28, font_size=11.2, bold=False)
        box_h = max(34.0, len(lines) * 16.5 + 16.0)
        self.rect(pad_x, y, box_w, box_h, fill=PALETTE["surface"], stroke=tok["border"], stroke_width=1.2, rx=6)
        self.rect(pad_x, y, 4.5, box_h, fill=tok["fg"], stroke="none", rx=2)
        self.multiline_text(pad_x + 15, y + box_h / 2.0, lines, size=11.2, fill=PALETTE["ink_2"], weight=600, v_align="middle")
        return y + box_h

    def validate_bounds(self, tol: float = 3.0) -> list[str]:
        """Check that all recorded shapes and text estimates lie inside viewBox."""
        issues: list[str] = []
        for rec in self._bboxes:
            if rec.x1 < -tol or rec.y1 < -tol or rec.x2 > self.width + tol or rec.y2 > self.height + tol:
                issues.append(
                    f"{rec.kind} out-of-bounds [{rec.x1:.1f},{rec.y1:.1f},{rec.x2:.1f},{rec.y2:.1f}] "
                    f"vs ({self.width:.0f}x{self.height:.0f}) {rec.label!r}"
                )
        return issues

    def to_svg(self) -> str:
        """Serialize complete standalone SVG document."""
        bg_rect = (
            f'  <rect x="0.75" y="0.75" width="{_fmt(self.width - 1.5)}" height="{_fmt(self.height - 1.5)}" '
            f'rx="{_fmt(self.corner_r)}" fill="{self.bg}" stroke="{self.border}" stroke-width="1.2"/>'
        )
        defs_block = "  <defs>\n" + "\n".join(self._defs) + "\n  </defs>"
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_fmt(self.width)} {_fmt(self.height)}" '
                f'width="{_fmt(self.width)}" height="{_fmt(self.height)}" '
                f'role="img" aria-label="{xml_escape(self.title)}">'
            ),
            f"  <title>{xml_escape(self.title)}</title>",
            f"  <desc>{xml_escape(self.desc)}</desc>",
            defs_block,
            bg_rect,
            *self._elements,
            "</svg>",
            "",
        ]
        return "\n".join(parts)


def validate_svg_xml(svg_text: str) -> ET.Element:
    """Parse SVG string strictly via ElementTree to verify XML well-formedness."""
    return ET.fromstring(svg_text)


# ---------------------------------------------------------------------------
# Vector Mini-Glyph Primitives (Pure Math, Zero External Dependencies)
# ---------------------------------------------------------------------------

def svg_polyline(
    canvas: SvgCanvas,
    points: Sequence[tuple[float, float]],
    *,
    stroke: str = SEMANTIC["teal"]["fg"],
    stroke_width: float = 1.8,
    fill: str = "none",
    dash: str = "",
    opacity: float = 1.0,
) -> None:
    if len(points) < 2:
        return
    d = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    canvas.path(
        d,
        fill=fill,
        stroke=stroke,
        stroke_width=stroke_width,
        dash=dash,
        opacity=opacity,
        bounds=(min(xs), min(ys), max(xs), max(ys)),
    )


def svg_wave(
    canvas: SvgCanvas,
    x: float,
    y_mid: float,
    w: float,
    amp: float,
    *,
    cycles: float = 3.5,
    stroke: str = SEMANTIC["teal"]["fg"],
    stroke_width: float = 1.7,
    samples: int = 80,
) -> None:
    pts: list[tuple[float, float]] = []
    for i in range(samples + 1):
        u = i / samples
        env = math.sin(math.pi * u) ** 0.75
        yv = y_mid - amp * env * math.sin(2.0 * math.pi * cycles * u)
        pts.append((x + u * w, yv))
    canvas.line(x, y_mid, x + w, y_mid, stroke=PALETTE["line"], stroke_width=0.9)
    svg_polyline(canvas, pts, stroke=stroke, stroke_width=stroke_width)


def svg_bars(
    canvas: SvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    values: Sequence[float],
    *,
    labels: Sequence[str] = (),
    color: str = "teal",
    highlight_idx: int | None = None,
) -> None:
    if not values:
        return
    tok = color_token(color)
    hi = color_token("red")
    n = len(values)
    max_v = max(max(values), 1e-9)
    gap = 6.0
    bw = max(6.0, (w - gap * (n - 1)) / n)
    base_y = y + h - (14.0 if labels else 2.0)
    avail_h = max(10.0, base_y - y - 4.0)
    canvas.line(x, base_y, x + w, base_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    for idx, val in enumerate(values):
        bh = avail_h * (val / max_v)
        bx = x + idx * (bw + gap)
        is_hi = highlight_idx is not None and idx == highlight_idx
        canvas.rect(
            bx,
            base_y - bh,
            bw,
            bh,
            fill=hi["fg"] if is_hi else tok["fg"],
            stroke="none",
            rx=2.5,
            opacity=0.88,
        )
        if idx < len(labels):
            canvas.text(bx + bw / 2.0, base_y + 9.0, labels[idx], size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)


def svg_grid_cells(
    canvas: SvgCanvas,
    x: float,
    y: float,
    rows: int,
    cols: int,
    cell_w: float,
    cell_h: float,
    cell_fn: Callable[[int, int], tuple[str, str, str]],
    *,
    gap: float = 3.0,
    font_size: float = 9.5,
) -> None:
    """Draw a tidy rows x cols grid; cell_fn(r, c) -> (text, fill, stroke)."""
    for r in range(rows):
        for c in range(cols):
            cx = x + c * (cell_w + gap)
            cy = y + r * (cell_h + gap)
            txt, fc, ec = cell_fn(r, c)
            canvas.rect(cx, cy, cell_w, cell_h, fill=fc, stroke=ec, stroke_width=1.0, rx=3.5)
            if txt:
                dark_text = "#FFFFFF" if fc in {t["fg"] for t in SEMANTIC.values()} else PALETTE["ink"]
                canvas.text(cx + cell_w / 2.0, cy + cell_h / 2.0, txt, size=font_size, fill=dark_text, weight=600, anchor="middle", mono=True)


def svg_badge(
    canvas: SvgCanvas,
    x: float,
    y: float,
    text: str,
    *,
    color: str = "teal",
    font_size: float = 10.0,
    anchor: str = "start",
    mono: bool = True,
) -> float:
    tok = color_token(color)
    tw = estimate_text_width(text, font_size, mono=mono, bold=True, safety=1.18)
    bw = tw + 14.0
    bh = font_size + 8.0
    bx = x - bw / 2.0 if anchor == "middle" else (x - bw if anchor == "end" else x)
    canvas.rect(bx, y - bh / 2.0, bw, bh, fill=tok["soft"], stroke=tok["border"], stroke_width=1.0, rx=4.0)
    canvas.text(bx + bw / 2.0, y, text, size=font_size, fill=tok["dark"], weight=700, anchor="middle", mono=mono)
    return bw


# ---------------------------------------------------------------------------
# Layout 1: PipelineFlow (Multi-Stage Horizontal Pipeline with Optional Phases)
# ---------------------------------------------------------------------------

@dataclass
class PipelineStage:
    title: str
    body: str = ""
    badge: str = ""
    color: str = "teal"
    arrow_label: str = ""
    glyph_fn: Callable[[SvgCanvas, float, float, float, float], None] | None = None
    glyph_h: float = 0.0
    phase: str = ""


class PipelineFlow:
    """Declarative horizontal pipeline with automatic height, wrapping, and phase bands."""

    def __init__(
        self,
        title: str,
        stages: Sequence[PipelineStage],
        *,
        subtitle: str = "",
        footer: str = "",
        footer_color: str = "slate",
        legend: Sequence[tuple[str, str]] = (),
        width: float = 1120.0,
        pad_x: float = 22.0,
        gap: float = 34.0,
        bottom_band_fn: Callable[[SvgCanvas, float, float, float, float], None] | None = None,
        bottom_band_h: float = 0.0,
    ) -> None:
        self.title = title
        self.stages = list(stages)
        self.subtitle = subtitle
        self.footer = footer
        self.footer_color = footer_color
        self.legend = list(legend)
        self.width = width
        self.pad_x = pad_x
        self.gap = gap
        self.bottom_band_fn = bottom_band_fn
        self.bottom_band_h = bottom_band_h

    def render(self) -> tuple[str, SvgCanvas]:
        n = len(self.stages)
        avail_w = self.width - 2 * self.pad_x
        card_w = (avail_w - (n - 1) * self.gap) / n
        inner_w = card_w - 22.0
        has_phases = any(s.phase for s in self.stages)

        # Pre-wrap every stage body to compute exact unified card height
        wrapped_bodies = [wrap_text(s.body, inner_w, font_size=11.0) for s in self.stages]
        max_glyph_h = max((s.glyph_h for s in self.stages), default=0.0)
        max_body_h = max((len(lines) * 16.0 for lines in wrapped_bodies), default=0.0)
        has_badges = any(s.badge for s in self.stages)
        header_h = 30.0
        card_h = header_h + 12.0 + (max_glyph_h + 10.0 if max_glyph_h > 0 else 0.0) + max_body_h + (28.0 if has_badges else 10.0) + 10.0

        # Estimate total height
        y_top = 80.0 if self.subtitle else 62.0
        if self.legend:
            y_top += 20.0
        phase_pad_top = 28.0 if has_phases else 0.0
        phase_pad_bot = 12.0 if has_phases else 0.0
        y_after_cards = y_top + phase_pad_top + card_h + phase_pad_bot
        if self.bottom_band_fn and self.bottom_band_h > 0:
            y_after_cards += self.bottom_band_h + 14.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_after_cards + footer_h + 16.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)
        if self.legend:
            y_cur = canvas.draw_legend(self.legend, y_cur + 2, pad_x=self.pad_x)

        # Draw optional contiguous phase backdrop frames
        cards_y = y_cur + phase_pad_top
        if has_phases:
            idx = 0
            while idx < n:
                p_name = self.stages[idx].phase
                j = idx
                while j + 1 < n and self.stages[j + 1].phase == p_name:
                    j += 1
                if p_name:
                    px1 = self.pad_x + idx * (card_w + self.gap) - 7
                    px2 = self.pad_x + j * (card_w + self.gap) + card_w + 7
                    tok = color_token(self.stages[idx].color)
                    canvas.rect(
                        px1, y_cur, px2 - px1, card_h + phase_pad_top + phase_pad_bot,
                        fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=8, dash="5,3",
                    )
                    canvas.text(px1 + 10, y_cur + 14, p_name, size=11.0, fill=tok["dark"], weight=700, anchor="start")
                idx = j + 1

        # Draw stages and connecting arrows
        for i, stage in enumerate(self.stages):
            cx = self.pad_x + i * (card_w + self.gap)
            tok = color_token(stage.color)
            ix, iy, iw, _ = canvas.card(
                cx, cards_y, card_w, card_h,
                header=stage.title, color=stage.color, fill=PALETTE["surface"],
                header_h=header_h, header_size=12.0,
            )
            cur_y = iy
            if stage.glyph_fn and max_glyph_h > 0:
                canvas.rect(ix, cur_y, iw, max_glyph_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
                stage.glyph_fn(canvas, ix + 4, cur_y + 4, iw - 8, max_glyph_h - 8)
                cur_y += max_glyph_h + 10.0
            if wrapped_bodies[i]:
                canvas.multiline_text(
                    ix, cur_y, wrapped_bodies[i],
                    size=11.0, line_height=1.45, fill=PALETTE["ink_2"], anchor="start", v_align="top",
                )
            if stage.badge:
                svg_badge(canvas, cx + card_w / 2.0, cards_y + card_h - 17.0, stage.badge, color=stage.color, font_size=9.8, anchor="middle")

            if i < n - 1:
                ax1 = cx + card_w + 3
                ax2 = cx + card_w + self.gap - 4
                ay = cards_y + header_h + (card_h - header_h) * 0.45
                canvas.line(ax1, ay, ax2, ay, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="ink")
                if stage.arrow_label:
                    canvas.text((ax1 + ax2) / 2.0, ay - 12.0, stage.arrow_label, size=9.8, fill=tok["dark"], weight=700, anchor="middle")

        y_next = cards_y + card_h + phase_pad_bot + 12.0
        if self.bottom_band_fn and self.bottom_band_h > 0:
            self.bottom_band_fn(canvas, self.pad_x, y_next, avail_w, self.bottom_band_h)
            y_next += self.bottom_band_h + 12.0
        if self.footer:
            canvas.draw_footer(self.footer, y_next, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Layout 2: LayerStack (Stacked Architecture + Optional Right Mechanism Panel)
# ---------------------------------------------------------------------------

@dataclass
class StackLayer:
    title: str
    detail: str
    right_note: str = ""
    color: str = "teal"
    dashed: bool = False


class LayerStack:
    """Stacked architectural layers with optional right-side companion mechanism panel."""

    def __init__(
        self,
        title: str,
        layers: Sequence[StackLayer],
        *,
        subtitle: str = "",
        stack_heading: str = "",
        direction: str = "bottom_to_top",
        side_heading: str = "",
        side_color: str = "indigo",
        side_fn: Callable[[SvgCanvas, float, float, float, float], None] | None = None,
        left_ratio: float = 0.46,
        footer: str = "",
        footer_color: str = "slate",
        width: float = 1120.0,
        pad_x: float = 22.0,
        math_sub_sup: bool = False,
    ) -> None:
        self.title = title
        self.layers = list(layers)
        self.subtitle = subtitle
        self.stack_heading = stack_heading
        self.direction = direction
        self.side_heading = side_heading
        self.side_color = side_color
        self.side_fn = side_fn
        self.left_ratio = left_ratio
        self.footer = footer
        self.footer_color = footer_color
        self.width = width
        self.pad_x = pad_x
        self.math_sub_sup = math_sub_sup

    def render(self) -> tuple[str, SvgCanvas]:
        avail_w = self.width - 2 * self.pad_x
        has_side = self.side_fn is not None
        col_gap = 20.0
        left_w = (avail_w - col_gap) * self.left_ratio if has_side else avail_w
        right_w = avail_w - left_w - col_gap if has_side else 0.0

        # Compute each layer box height dynamically
        note_w = 132.0 if any(l.right_note for l in self.layers) else 0.0
        box_w = left_w - 28.0 - (note_w + 18.0 if note_w > 0 else 0.0)
        layer_wrapped: list[list[str]] = []
        layer_heights: list[float] = []
        for lyr in self.layers:
            lines = wrap_text(lyr.detail, box_w - 20.0, font_size=10.8)
            layer_wrapped.append(lines)
            layer_heights.append(max(52.0, 26.0 + len(lines) * 15.5 + 10.0))

        layer_gap = 18.0
        stack_inner_h = sum(layer_heights) + max(0, len(self.layers) - 1) * layer_gap
        panel_header_h = 30.0 if (self.stack_heading or self.side_heading) else 0.0
        panel_h = panel_header_h + stack_inner_h + 28.0

        y_top = 80.0 if self.subtitle else 62.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_top + panel_h + footer_h + 22.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)

        # Left stack container
        lx, ly, lw, lh = canvas.card(
            self.pad_x, y_cur, left_w, panel_h,
            header=self.stack_heading, color="teal", fill=PALETTE["surface"],
            header_h=panel_header_h if self.stack_heading else 0.0, header_size=12.2,
        )
        # Render layers (if bottom_to_top, layer[0] is at bottom and flows upward)
        order = list(reversed(range(len(self.layers)))) if self.direction == "bottom_to_top" else list(range(len(self.layers)))
        y_pos = ly + 4.0
        centers: list[tuple[float, float, float]] = []  # (cx, top, bottom)
        for pos_idx, orig_idx in enumerate(order):
            lyr = self.layers[orig_idx]
            h_i = layer_heights[orig_idx]
            tok = color_token(lyr.color)
            canvas.rect(
                lx + 2, y_pos, box_w, h_i,
                fill=tok["soft"], stroke=tok["fg"], stroke_width=1.35, rx=6.0,
                dash="5,3" if lyr.dashed else "",
            )
            canvas.text(lx + 12, y_pos + 16, lyr.title, size=11.8, fill=tok["dark"], weight=700, anchor="start")
            if layer_wrapped[orig_idx]:
                canvas.multiline_text(
                    lx + 12, y_pos + 29, layer_wrapped[orig_idx],
                    size=10.6, line_height=1.42, fill=PALETTE["ink_2"], anchor="start",
                    math_sub_sup=self.math_sub_sup,
                )
            if note_w > 0 and lyr.right_note:
                nx = lx + 2 + box_w + 18.0
                canvas.line(lx + 2 + box_w + 2, y_pos + h_i / 2.0, nx - 3, y_pos + h_i / 2.0, stroke=tok["fg"], stroke_width=1.4, arrow_end=lyr.color)
                nlines = wrap_text(lyr.right_note, note_w - 14, font_size=10.2, mono=False)
                nh = max(32.0, len(nlines) * 14.5 + 10.0)
                canvas.rect(nx, y_pos + (h_i - nh) / 2.0, note_w, nh, fill=PALETTE["surface"], stroke=tok["border"], stroke_width=1.1, rx=5)
                canvas.multiline_text(nx + note_w / 2.0, y_pos + h_i / 2.0, nlines, size=10.2, fill=tok["dark"], weight=600, anchor="middle", v_align="middle")
            centers.append((lx + 2 + box_w / 2.0, y_pos, y_pos + h_i))
            y_pos += h_i + layer_gap

        # Inter-layer directional arrows
        for i in range(len(centers) - 1):
            cx, _, bot_upper = centers[i]
            _, top_lower, _ = centers[i + 1]
            if self.direction == "bottom_to_top":
                canvas.line(cx, top_lower - 2, cx, bot_upper + 3, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="ink")
            else:
                canvas.line(cx, bot_upper + 2, cx, top_lower - 3, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="ink")

        # Right side companion panel
        if has_side and self.side_fn is not None:
            rx0 = self.pad_x + left_w + col_gap
            sx, sy, sw, sh = canvas.card(
                rx0, y_cur, right_w, panel_h,
                header=self.side_heading, color=self.side_color, fill=PALETTE["surface"],
                header_h=panel_header_h if self.side_heading else 0.0, header_size=12.2,
            )
            self.side_fn(canvas, sx, sy, sw, sh)

        if self.footer:
            canvas.draw_footer(self.footer, y_cur + panel_h + 12.0, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Layout 3: TimelineTracks (Linear Quantitative / Causal Multi-Track Timeline)
# ---------------------------------------------------------------------------

@dataclass
class TrackSegment:
    start: float
    end: float
    label: str
    color: str = "teal"
    sublabel: str = ""
    dashed: bool = False


@dataclass
class TimelineTrack:
    name: str
    subtitle: str
    segments: Sequence[TrackSegment]
    color: str = "slate"


@dataclass
class TimelineMarker:
    pos: float
    label: str
    color: str = "red"


class TimelineTracks:
    """Strictly linear multi-track timeline with markers, ticks, and legend."""

    def __init__(
        self,
        title: str,
        tracks: Sequence[TimelineTrack],
        *,
        t_min: float = 0.0,
        t_max: float = 1000.0,
        ticks: Sequence[tuple[float, str]] = (),
        markers: Sequence[TimelineMarker] = (),
        axis_label: str = "",
        subtitle: str = "",
        footer: str = "",
        footer_color: str = "slate",
        legend: Sequence[tuple[str, str]] = (),
        width: float = 1120.0,
        pad_x: float = 22.0,
        label_col_w: float = 215.0,
        row_h: float = 64.0,
    ) -> None:
        self.title = title
        self.tracks = list(tracks)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.ticks = list(ticks)
        self.markers = list(markers)
        self.axis_label = axis_label
        self.subtitle = subtitle
        self.footer = footer
        self.footer_color = footer_color
        self.legend = list(legend)
        self.width = width
        self.pad_x = pad_x
        self.label_col_w = label_col_w
        self.row_h = row_h

    def render(self) -> tuple[str, SvgCanvas]:
        avail_w = self.width - 2 * self.pad_x
        n = len(self.tracks)
        row_gap = 12.0
        marker_band_h = 30.0 if self.markers else 6.0
        axis_band_h = 34.0
        board_h = marker_band_h + n * self.row_h + max(0, n - 1) * row_gap + axis_band_h + 24.0

        y_top = 80.0 if self.subtitle else 62.0
        if self.legend:
            y_top += 20.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_top + board_h + footer_h + 22.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)
        if self.legend:
            y_cur = canvas.draw_legend(self.legend, y_cur + 2, pad_x=self.pad_x)

        # Main timeline board
        canvas.rect(self.pad_x, y_cur, avail_w, board_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.2, rx=7)
        plot_x0 = self.pad_x + self.label_col_w + 14.0
        plot_x1 = self.pad_x + avail_w - 22.0
        plot_w = plot_x1 - plot_x0
        span = max(self.t_max - self.t_min, 1e-9)

        def to_x(t_val: float) -> float:
            return plot_x0 + (t_val - self.t_min) / span * plot_w

        tracks_y0 = y_cur + marker_band_h + 10.0
        tracks_y1 = tracks_y0 + n * self.row_h + max(0, n - 1) * row_gap

        # Vertical tick gridlines + milestone dashed guide lines (drawn BEHIND track bars so lines never cross text)
        for t_val, t_lbl in self.ticks:
            tx = to_x(t_val)
            canvas.line(tx, tracks_y0 - 4, tx, tracks_y1 + 6, stroke=PALETTE["grid"], stroke_width=1.0)
            canvas.text(tx, tracks_y1 + 17, t_lbl, size=10.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

        # Draw track label cards and horizontal lane backdrops first
        for idx, track in enumerate(self.tracks):
            ty = tracks_y0 + idx * (self.row_h + row_gap)
            tok = color_token(track.color)
            canvas.rect(self.pad_x + 10, ty, self.label_col_w - 8, self.row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=5)
            canvas.text(self.pad_x + 20, ty + 21, track.name, size=11.6, fill=tok["dark"], weight=700, anchor="start")
            sub_lines = wrap_text(track.subtitle, self.label_col_w - 26, font_size=10.0)
            if sub_lines:
                canvas.multiline_text(self.pad_x + 20, ty + 34, sub_lines[:2], size=10.0, line_height=1.32, fill=PALETTE["ink_3"], anchor="start")
            canvas.rect(plot_x0, ty + 6, plot_w, self.row_h - 12, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)

        # Draw milestone vertical dashed lines behind segment bars & labels
        for mk in self.markers:
            mx = to_x(mk.pos)
            mtok = color_token(mk.color)
            canvas.line(mx, tracks_y0 - 6, mx, tracks_y1 + 4, stroke=mtok["fg"], stroke_width=1.6, dash="5,3", opacity=0.75)

        # Draw segment bars & labels cleanly on top of guide lines
        for idx, track in enumerate(self.tracks):
            ty = tracks_y0 + idx * (self.row_h + row_gap)
            for seg in track.segments:
                sx1 = to_x(seg.start)
                sx2 = to_x(seg.end)
                sw = max(sx2 - sx1, 4.0)
                stok = color_token(seg.color)
                canvas.rect(
                    sx1, ty + 10, sw, self.row_h - 20,
                    fill=stok["soft"], stroke=stok["fg"], stroke_width=1.35, rx=4.5,
                    dash="4,3" if seg.dashed else "",
                )
                mid_x = sx1 + sw / 2.0
                if estimate_text_width(seg.label, 10.4, bold=True, safety=1.10) <= sw - 8:
                    if seg.sublabel and estimate_text_width(seg.sublabel, 9.2, safety=1.10) <= sw - 8:
                        canvas.text(mid_x, ty + self.row_h * 0.40, seg.label, size=10.4, fill=stok["dark"], weight=700, anchor="middle")
                        canvas.text(mid_x, ty + self.row_h * 0.68, seg.sublabel, size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)
                    else:
                        canvas.text(mid_x, ty + self.row_h / 2.0, seg.label, size=10.4, fill=stok["dark"], weight=700, anchor="middle")
                else:
                    anchor_x = min(sx2 + 6, plot_x1 - 4)
                    canvas.text(anchor_x, ty + self.row_h / 2.0, seg.label, size=10.0, fill=stok["dark"], weight=700, anchor="start")

        # Milestone top label badges on top
        for mk in self.markers:
            mx = to_x(mk.pos)
            mtok = color_token(mk.color)
            bw = estimate_text_width(mk.label, 10.0, bold=True, mono=False, safety=1.18) + 14.0
            bx = max(plot_x0, min(mx - bw / 2.0, plot_x1 - bw))
            canvas.rect(bx, y_cur + 8, bw, 21, fill=mtok["soft"], stroke=mtok["fg"], stroke_width=1.1, rx=4)
            canvas.text(bx + bw / 2.0, y_cur + 18.5, mk.label, size=10.0, fill=mtok["dark"], weight=700, anchor="middle")

        # Bottom horizontal axis arrow + caption
        canvas.line(plot_x0, tracks_y1 + 4, plot_x1 + 6, tracks_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
        if self.axis_label:
            canvas.text((plot_x0 + plot_x1) / 2.0, tracks_y1 + 31, self.axis_label, size=10.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")

        if self.footer:
            canvas.draw_footer(self.footer, y_cur + board_h + 12.0, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Layout 4: MatrixGrid (Structured 2D Matrix / Delay-Pattern + Companion Panel)
# ---------------------------------------------------------------------------

@dataclass
class MatrixCell:
    text: str
    color: str = "slate"
    filled: bool = False
    subtext: str = ""
    dashed: bool = False


class MatrixGrid:
    """2D structured matrix with row/col labels and optional right comparison panel."""

    def __init__(
        self,
        title: str,
        row_labels: Sequence[str],
        col_labels: Sequence[str],
        cells: Sequence[Sequence[MatrixCell]],
        *,
        matrix_heading: str = "",
        matrix_note: str = "",
        side_heading: str = "",
        side_color: str = "indigo",
        side_fn: Callable[[SvgCanvas, float, float, float, float], None] | None = None,
        left_ratio: float = 0.50,
        subtitle: str = "",
        footer: str = "",
        footer_color: str = "slate",
        legend: Sequence[tuple[str, str]] = (),
        width: float = 1120.0,
        pad_x: float = 22.0,
        cell_h: float = 42.0,
    ) -> None:
        self.title = title
        self.row_labels = list(row_labels)
        self.col_labels = list(col_labels)
        self.cells = [list(r) for r in cells]
        self.matrix_heading = matrix_heading
        self.matrix_note = matrix_note
        self.side_heading = side_heading
        self.side_color = side_color
        self.side_fn = side_fn
        self.left_ratio = left_ratio
        self.subtitle = subtitle
        self.footer = footer
        self.footer_color = footer_color
        self.legend = list(legend)
        self.width = width
        self.pad_x = pad_x
        self.cell_h = cell_h

    def render(self) -> tuple[str, SvgCanvas]:
        avail_w = self.width - 2 * self.pad_x
        has_side = self.side_fn is not None
        col_gap = 20.0
        left_w = (avail_w - col_gap) * self.left_ratio if has_side else avail_w
        right_w = avail_w - left_w - col_gap if has_side else 0.0

        nrows = len(self.row_labels)
        ncols = len(self.col_labels)
        row_lbl_w = max(92.0, max((estimate_text_width(r, 10.8, bold=True, safety=1.18) for r in self.row_labels), default=80.0) + 14.0)
        grid_gap = 5.0
        grid_w = left_w - 28.0 - row_lbl_w
        cell_w = max(36.0, (grid_w - (ncols - 1) * grid_gap) / max(ncols, 1))
        grid_h = nrows * self.cell_h + max(0, nrows - 1) * grid_gap

        note_lines = wrap_text(self.matrix_note, left_w - 28.0, font_size=10.6) if self.matrix_note else []
        note_h = (len(note_lines) * 15.5 + 12.0) if note_lines else 0.0
        panel_h = 30.0 + 34.0 + grid_h + note_h + 26.0

        y_top = 80.0 if self.subtitle else 62.0
        if self.legend:
            y_top += 20.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_top + panel_h + footer_h + 22.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)
        if self.legend:
            y_cur = canvas.draw_legend(self.legend, y_cur + 2, pad_x=self.pad_x)

        lx, ly, lw, _ = canvas.card(
            self.pad_x, y_cur, left_w, panel_h,
            header=self.matrix_heading, color="teal", fill=PALETTE["surface"],
            header_h=30.0, header_size=12.2,
        )
        gx0 = lx + row_lbl_w
        gy0 = ly + 22.0

        # Column headers
        for c, clbl in enumerate(self.col_labels):
            cx = gx0 + c * (cell_w + grid_gap) + cell_w / 2.0
            canvas.text(cx, ly + 10.0, clbl, size=10.5, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

        # Row labels + matrix cells
        for r, rlbl in enumerate(self.row_labels):
            ry = gy0 + r * (self.cell_h + grid_gap)
            canvas.text(gx0 - 10.0, ry + self.cell_h / 2.0, rlbl, size=10.6, fill=PALETTE["ink"], weight=700, anchor="end")
            for c in range(ncols):
                cell = self.cells[r][c]
                cx = gx0 + c * (cell_w + grid_gap)
                tok = color_token(cell.color)
                fc = tok["fg"] if cell.filled else tok["soft"]
                ec = tok["fg"] if cell.filled else tok["border"]
                tc = "#FFFFFF" if cell.filled else tok["dark"]
                canvas.rect(cx, ry, cell_w, self.cell_h, fill=fc, stroke=ec, stroke_width=1.2, rx=4.5, dash="4,3" if cell.dashed else "")
                if cell.subtext:
                    canvas.text(cx + cell_w / 2.0, ry + self.cell_h * 0.36, cell.text, size=10.4, fill=tc, weight=700, anchor="middle", mono=True)
                    canvas.text(cx + cell_w / 2.0, ry + self.cell_h * 0.72, cell.subtext, size=9.0, fill="#F4F6F8" if cell.filled else PALETTE["ink_3"], anchor="middle")
                else:
                    canvas.text(cx + cell_w / 2.0, ry + self.cell_h / 2.0, cell.text, size=10.4, fill=tc, weight=700, anchor="middle", mono=True)

        if note_lines:
            canvas.multiline_text(lx + 4, gy0 + grid_h + 12.0, note_lines, size=10.6, line_height=1.42, fill=PALETTE["ink_2"])

        if has_side and self.side_fn is not None:
            rx0 = self.pad_x + left_w + col_gap
            sx, sy, sw, sh = canvas.card(
                rx0, y_cur, right_w, panel_h,
                header=self.side_heading, color=self.side_color, fill=PALETTE["surface"],
                header_h=30.0, header_size=12.2,
            )
            self.side_fn(canvas, sx, sy, sw, sh)

        if self.footer:
            canvas.draw_footer(self.footer, y_cur + panel_h + 12.0, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Layout 5: CompareSplit (2- to 4-Column Structural Comparison Cards)
# ---------------------------------------------------------------------------

@dataclass
class CompareColumn:
    title: str
    subtitle: str = ""
    bullets: Sequence[str] = ()
    badge: str = ""
    color: str = "teal"
    glyph_fn: Callable[[SvgCanvas, float, float, float, float], None] | None = None
    glyph_h: float = 0.0


class CompareSplit:
    """Side-by-side 2–4 column comparison with embedded vector glyphs and metrics."""

    def __init__(
        self,
        title: str,
        columns: Sequence[CompareColumn],
        *,
        subtitle: str = "",
        footer: str = "",
        footer_color: str = "slate",
        legend: Sequence[tuple[str, str]] = (),
        width: float = 1120.0,
        pad_x: float = 22.0,
        col_gap: float = 16.0,
    ) -> None:
        self.title = title
        self.columns = list(columns)
        self.subtitle = subtitle
        self.footer = footer
        self.footer_color = footer_color
        self.legend = list(legend)
        self.width = width
        self.pad_x = pad_x
        self.col_gap = col_gap

    def render(self) -> tuple[str, SvgCanvas]:
        n = len(self.columns)
        avail_w = self.width - 2 * self.pad_x
        col_w = (avail_w - (n - 1) * self.col_gap) / n
        inner_w = col_w - 24.0

        max_glyph_h = max((c.glyph_h for c in self.columns), default=0.0)
        wrapped_bullets: list[list[list[str]]] = []
        max_bullet_h = 0.0
        for col in self.columns:
            col_b: list[list[str]] = []
            h_sum = 0.0
            for b in col.bullets:
                lines = wrap_text(f"• {b}", inner_w, font_size=10.8)
                col_b.append(lines)
                h_sum += len(lines) * 15.8 + 5.0
            wrapped_bullets.append(col_b)
            max_bullet_h = max(max_bullet_h, h_sum)

        has_sub = any(c.subtitle for c in self.columns)
        has_badge = any(c.badge for c in self.columns)
        header_h = 32.0
        card_h = (
            header_h
            + 12.0
            + (20.0 if has_sub else 0.0)
            + (max_glyph_h + 12.0 if max_glyph_h > 0 else 0.0)
            + max_bullet_h
            + (32.0 if has_badge else 8.0)
            + 8.0
        )

        y_top = 80.0 if self.subtitle else 62.0
        if self.legend:
            y_top += 20.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_top + card_h + footer_h + 22.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)
        if self.legend:
            y_cur = canvas.draw_legend(self.legend, y_cur + 2, pad_x=self.pad_x)

        for i, col in enumerate(self.columns):
            cx = self.pad_x + i * (col_w + self.col_gap)
            tok = color_token(col.color)
            ix, iy, iw, _ = canvas.card(
                cx, y_cur, col_w, card_h,
                header=col.title, color=col.color, fill=PALETTE["surface"],
                header_h=header_h, header_size=12.2,
            )
            cur_y = iy
            if has_sub:
                if col.subtitle:
                    canvas.text(cx + col_w / 2.0, cur_y + 6, col.subtitle, size=10.4, fill=tok["dark"], weight=600, anchor="middle", mono=True)
                cur_y += 20.0
            if col.glyph_fn and max_glyph_h > 0:
                canvas.rect(ix, cur_y, iw, max_glyph_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
                col.glyph_fn(canvas, ix + 5, cur_y + 5, iw - 10, max_glyph_h - 10)
                cur_y += max_glyph_h + 12.0
            for lines in wrapped_bullets[i]:
                th = canvas.multiline_text(ix, cur_y, lines, size=10.8, line_height=1.44, fill=PALETTE["ink_2"])
                cur_y += th + 5.0
            if col.badge:
                svg_badge(canvas, cx + col_w / 2.0, y_cur + card_h - 18.0, col.badge, color=col.color, font_size=10.0, anchor="middle")

        if self.footer:
            canvas.draw_footer(self.footer, y_cur + card_h + 12.0, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Layout 6: NodeGraph (Layered Directed Knowledge / Dependency Graph)
# ---------------------------------------------------------------------------

@dataclass
class GraphNode:
    id: str
    title: str
    body: str = ""
    col: int = 0
    color: str = "teal"
    badge: str = ""


@dataclass
class GraphEdge:
    src: str
    dst: str
    label: str = ""
    color: str = "slate"
    dashed: bool = False


class NodeGraph:
    """Declarative column-layered directed graph with automatic orthogonal curves."""

    def __init__(
        self,
        title: str,
        nodes: Sequence[GraphNode],
        edges: Sequence[GraphEdge],
        *,
        col_headers: Sequence[str] = (),
        subtitle: str = "",
        footer: str = "",
        footer_color: str = "slate",
        legend: Sequence[tuple[str, str]] = (),
        width: float = 1120.0,
        pad_x: float = 22.0,
        col_gap: float = 46.0,
        row_gap: float = 16.0,
    ) -> None:
        self.title = title
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.col_headers = list(col_headers)
        self.subtitle = subtitle
        self.footer = footer
        self.footer_color = footer_color
        self.legend = list(legend)
        self.width = width
        self.pad_x = pad_x
        self.col_gap = col_gap
        self.row_gap = row_gap

    def render(self) -> tuple[str, SvgCanvas]:
        ncols = max((nd.col for nd in self.nodes), default=0) + 1
        avail_w = self.width - 2 * self.pad_x
        col_w = (avail_w - (ncols - 1) * self.col_gap) / ncols

        by_col: list[list[GraphNode]] = [[] for _ in range(ncols)]
        for nd in self.nodes:
            by_col[nd.col].append(nd)

        # Compute node wrapped text and heights
        node_lines: dict[str, list[str]] = {}
        node_h: dict[str, float] = {}
        for nd in self.nodes:
            lines = wrap_text(nd.body, col_w - 22.0, font_size=10.5) if nd.body else []
            node_lines[nd.id] = lines
            h = 28.0 + len(lines) * 15.0 + (22.0 if nd.badge else 8.0)
            node_h[nd.id] = max(56.0, h)

        col_heights = [
            sum(node_h[nd.id] for nd in col_nodes) + max(0, len(col_nodes) - 1) * self.row_gap
            for col_nodes in by_col
        ]
        graph_h = max(col_heights, default=160.0)
        col_head_h = 30.0 if self.col_headers else 0.0

        y_top = 80.0 if self.subtitle else 62.0
        if self.legend:
            y_top += 20.0
        footer_h = 0.0
        if self.footer:
            flines = wrap_text(self.footer, avail_w - 28, font_size=11.2)
            footer_h = max(34.0, len(flines) * 16.5 + 16.0) + 14.0
        total_h = y_top + col_head_h + graph_h + footer_h + 30.0

        canvas = SvgCanvas(self.width, total_h, title=self.title, desc=self.subtitle or self.title)
        y_cur = canvas.draw_header(self.title, self.subtitle, pad_x=self.pad_x)
        if self.legend:
            y_cur = canvas.draw_legend(self.legend, y_cur + 2, pad_x=self.pad_x)

        # Draw column headers
        if self.col_headers:
            for c, ch in enumerate(self.col_headers):
                cx = self.pad_x + c * (col_w + self.col_gap)
                canvas.rect(cx, y_cur, col_w, 24, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=4)
                canvas.text(cx + col_w / 2.0, y_cur + 12, ch, size=11.0, fill=PALETTE["ink_2"], weight=700, anchor="middle")
            y_cur += col_head_h

        # Compute centered vertical positions per column
        pos: dict[str, tuple[float, float, float, float]] = {}  # id -> (x, y, w, h)
        for c, col_nodes in enumerate(by_col):
            cx = self.pad_x + c * (col_w + self.col_gap)
            ch = col_heights[c]
            cy = y_cur + (graph_h - ch) / 2.0
            for nd in col_nodes:
                h = node_h[nd.id]
                pos[nd.id] = (cx, cy, col_w, h)
                cy += h + self.row_gap

        # Draw smooth cubic Bezier edges behind nodes
        for edge in self.edges:
            if edge.src not in pos or edge.dst not in pos:
                continue
            sx, sy, sw, sh = pos[edge.src]
            dx, dy, dw, dh = pos[edge.dst]
            etok = color_token(edge.color)
            if sx < dx:
                x1, y1 = sx + sw, sy + sh / 2.0
                x2, y2 = dx - 2.0, dy + dh / 2.0
                mid_x = (x1 + x2) / 2.0
                d = f"M {_fmt(x1)} {_fmt(y1)} C {_fmt(mid_x)} {_fmt(y1)}, {_fmt(mid_x)} {_fmt(y2)}, {_fmt(x2)} {_fmt(y2)}"
                canvas.path(
                    d,
                    stroke=etok["fg"],
                    stroke_width=1.6,
                    dash="5,3" if edge.dashed else "",
                    arrow_end=edge.color,
                    bounds=(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                )
                if edge.label:
                    lw = estimate_text_width(edge.label, 9.5, bold=True, safety=1.15) + 10
                    mx, my = mid_x, (y1 + y2) / 2.0
                    canvas.rect(mx - lw / 2.0, my - 9, lw, 18, fill=PALETTE["surface"], stroke=etok["border"], stroke_width=0.9, rx=4)
                    canvas.text(mx, my, edge.label, size=9.5, fill=etok["dark"], weight=600, anchor="middle")
            else:
                # Same-column vertical edge
                x1 = sx + sw / 2.0
                y1 = sy + sh if sy < dy else sy
                y2 = (dy - 2.0) if sy < dy else (dy + dh + 2.0)
                canvas.line(x1, y1, x1, y2, stroke=etok["fg"], stroke_width=1.6, dash="5,3" if edge.dashed else "", arrow_end=edge.color)

        # Draw nodes on top
        for nd in self.nodes:
            nx, ny, nw, nh = pos[nd.id]
            tok = color_token(nd.color)
            canvas.rect(nx, ny, nw, nh, fill=PALETTE["surface"], stroke=tok["fg"], stroke_width=1.4, rx=6.5)
            canvas.rect(nx + 1, ny + 1, nw - 2, 24, fill=tok["soft"], stroke="none", rx=5.5)
            canvas.line(nx + 1, ny + 25, nx + nw - 1, ny + 25, stroke=tok["border"], stroke_width=0.9)
            canvas.text(nx + 10, ny + 13, nd.title, size=11.4, fill=tok["dark"], weight=700, anchor="start")
            lines = node_lines[nd.id]
            if lines:
                canvas.multiline_text(nx + 10, ny + 31, lines, size=10.4, line_height=1.42, fill=PALETTE["ink_2"])
            if nd.badge:
                svg_badge(canvas, nx + nw - 8, ny + nh - 13, nd.badge, color=nd.color, font_size=9.2, anchor="end")

        if self.footer:
            canvas.draw_footer(self.footer, y_cur + graph_h + 14.0, pad_x=self.pad_x, color=self.footer_color)
        return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# svg_kit v2 Bridge: Native Bilingual System Architecture Layout Engine
# ---------------------------------------------------------------------------

from .arch_primitives import (  # noqa: E402,F401
    ACCENT_GREEN,
    ACCENT_RED,
    ARCH_BANNED_TERMS,
    ARCH_PALETTE,
    ArchBlockDiagram,
    ArchEdge,
    ArchNode,
    ArchSvgCanvas,
    ArchTopologyCompare,
    BUS_STYLES,
    BilingualText,
    CIRCLED_DIGIT_RE,
    CJK_RE,
    CompareLink,
    CompareNode,
    DEFAULT_ARCH_WIDTH,
    DimensionRow,
    FONT_SANS_EN,
    FONT_SANS_ZH,
    FONT_SERIF_EN,
    FONT_SERIF_ZH,
    LINE_LEGEND_LABELS,
    MIN_BODY_FONT_SIZE,
    MIN_LABEL_FONT_SIZE,
    ROLE_LEGEND_LABELS,
    SubsystemGroup,
    T,
    TopologySystem,
    bus_style,
    draw_arch_badge,
    draw_arch_legend_bar,
    draw_bus_arrow,
    draw_tensor_pill,
    font_family_for,
    measure_max_width,
    measure_text,
    pick_both,
    pick_text,
    role_style,
    validate_arch_svg,
    wrap_text_lang,
)
