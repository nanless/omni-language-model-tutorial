#!/usr/bin/env python3
"""Deterministically translate all Chinese SVGs in figures/svg/ into figures_en/svg/.

Features:
1. Translates root aria-label, <title>, <desc>, single-line <text>, and multi-line
   <text><tspan>...</tspan></text> blocks using scripts/svg_en_translations.json.
2. Replaces CJK font stacks with crisp English sans/serif stacks while keeping
   monospace stacks intact.
3. Re-wraps multi-line English prose on word boundaries to fit the original
   card/container width and vertical budget, and gently scales font-size when
   single-line English labels exceed their container width.
4. Enforces strict XML well-formedness, ZERO CJK/fullwidth/Chinese-quote/circled-digit
   glyphs (U+2460..U+2473), and 1:1 filename parity with figures/svg/*.svg.
5. Supports --check for byte-identical idempotency verification and --chrome-audit
   for real headless Google Chrome getBBox() bounds, overlap, overflow, minimum
   readable font-size, and circled-digit verification.

Usage (from repository root):
    .venv/bin/python scripts/make_svgs_en.py
    .venv/bin/python scripts/make_svgs_en.py --check
    .venv/bin/python scripts/make_svgs_en.py --chrome-audit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
SRC_SVG_DIR = ROOT / "figures" / "svg"
DST_SVG_DIR = ROOT / "figures_en" / "svg"
TRANSLATIONS_PATH = ROOT / "scripts" / "svg_en_translations.json"

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

FONT_SANS_EN = "'Inter', 'Helvetica Neue', -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif"
FONT_SERIF_EN = "'Georgia', 'Times New Roman', serif"

FORBIDDEN_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u201c\u201d\u2018\u2019\u2460-\u2473]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
MATH_SUBSUP_RE = re.compile(
    r"(?:_(?:\{([^{}]+)\}|([A-Za-z0-9]))|\^(?:\{([^{}]+)\}|([A-Za-z0-9])))"
)

NARROW_CHARS = set("ilItfj.,:;!'|()[]{}/-` ")
WIDE_CHARS = set("mwMW@%&")


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _is_wide_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
        or 0x3000 <= code <= 0x303F
    )


def _estimate_width(
    text: str,
    font_size: float,
    *,
    mono: bool = False,
    bold: bool = False,
) -> float:
    if not text:
        return 0.0
    total = 0.0
    for ch in text:
        if _is_wide_char(ch):
            total += 1.00
        elif mono:
            total += 0.62
        elif ch == " ":
            total += 0.28
        elif ch in NARROW_CHARS:
            total += 0.34
        elif ch in WIDE_CHARS:
            total += 0.86
        elif ch.isupper():
            total += 0.68
        elif ch.isdigit():
            total += 0.57
        elif ord(ch) >= 0x2460 and ord(ch) <= 0x2473:  # circled digits ①-⑳
            total += 0.88
        elif ord(ch) > 127:
            total += 0.72
        else:
            total += 0.54
    weight_mul = 1.06 if (bold and not mono) else 1.0
    return total * font_size * weight_mul


def _join_tspan_lines(lines: list[str]) -> str:
    joined = ""
    for i, ln in enumerate(lines):
        if i == 0:
            joined = ln
        elif (
            joined
            and ln
            and joined[-1].isascii()
            and joined[-1].isalnum()
            and ln[0].isascii()
            and ln[0].isalnum()
        ):
            joined += " " + ln
        else:
            joined += ln
    return joined


def _replace_font_family(ff: str) -> str:
    if not ff:
        return ff
    low = ff.lower()
    if "monospace" in low or "jetbrains mono" in low or "menlo" in low:
        return ff
    if "songti" in low or "stsong" in low or "serif" in low and "sans-serif" not in low:
        return FONT_SERIF_EN
    if "pingfang" in low or "hiragino" in low or "noto sans cjk" in low or "microsoft yahei" in low:
        return FONT_SANS_EN
    return ff


def _is_mono_font(ff: str) -> bool:
    low = (ff or "").lower()
    return "monospace" in low or "jetbrains mono" in low or "menlo" in low


def _is_bold_weight(fw: str) -> bool:
    if not fw:
        return False
    low = fw.strip().lower()
    if low in ("bold", "bolder", "600", "700", "800", "900"):
        return True
    try:
        return float(low) >= 600
    except ValueError:
        return False


def _parse_float(val: str | None, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val.strip().rstrip("px"))
    except ValueError:
        return default


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = root.attrib.get("viewBox", "")
    parts = vb.replace(",", " ").split()
    if len(parts) == 4:
        return tuple(float(p) for p in parts)  # type: ignore[return-value]
    return (0.0, 0.0, _parse_float(root.attrib.get("width"), 1140.0), _parse_float(root.attrib.get("height"), 600.0))


def _collect_rects(root: ET.Element, vb_w: float, vb_h: float) -> list[tuple[float, float, float, float, float]]:
    """Collect candidate enclosing rectangles (x, y, w, h, area), skipping outer canvas & hairlines."""
    rects: list[tuple[float, float, float, float, float]] = []
    for elem in root.iter():
        if _local_tag(elem.tag) != "rect":
            continue
        x = _parse_float(elem.attrib.get("x"), 0.0)
        y = _parse_float(elem.attrib.get("y"), 0.0)
        w = _parse_float(elem.attrib.get("width"), 0.0)
        h = _parse_float(elem.attrib.get("height"), 0.0)
        if w < 18.0 or h < 12.0:
            continue
        if w >= vb_w - 6.0 and h >= vb_h - 6.0:
            continue
        rects.append((x, y, w, h, w * h))
    rects.sort(key=lambda r: r[4])
    return rects


def _find_enclosing_rect(
    x: float,
    y: float,
    rects: list[tuple[float, float, float, float, float]],
) -> tuple[float, float, float, float, float] | None:
    for r in rects:
        rx, ry, rw, rh, _ = r
        if rx - 1.0 <= x <= rx + rw + 1.0 and ry - 1.0 <= y <= ry + rh + 1.0:
            return r
    return None


def _avail_width_in_box(
    x: float,
    anchor: str,
    bx: float,
    bw: float,
    pad: float,
) -> float:
    if anchor == "middle":
        left_room = (x - bx) - pad
        right_room = (bx + bw - x) - pad
        return max(16.0, 2.0 * min(left_room, right_room))
    if anchor == "end":
        return max(16.0, (x - bx) - pad)
    return max(16.0, (bx + bw - x) - pad)


def _wrap_english_lines(
    text: str,
    max_width: float,
    font_size: float,
    *,
    mono: bool = False,
    bold: bool = False,
) -> list[str]:
    if "\n" in text:
        out: list[str] = []
        for para in text.split("\n"):
            out.extend(_wrap_english_lines(para.strip(), max_width, font_size, mono=mono, bold=bold))
        return out

    words = text.split()
    if not words:
        return [""]

    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = cur + " " + w
        if _estimate_width(cand, font_size, mono=mono, bold=bold) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _format_num(v: float) -> str:
    if abs(v - round(v)) < 1e-4:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _text_x_span(x: float, width: float, anchor: str) -> tuple[float, float]:
    if anchor == "middle":
        return (x - 0.5 * width, x + 0.5 * width)
    if anchor == "end":
        return (x - width, x)
    return (x, x + width)


def _split_into_two_lines(
    text: str,
    font_size: float,
    *,
    mono: bool = False,
    bold: bool = False,
) -> list[str]:
    """Split English prose at a word boundary into two width-balanced lines."""
    words = text.split()
    if len(words) < 2:
        return [text]
    best_pair: tuple[str, str] = (words[0], " ".join(words[1:]))
    best_score: tuple[float, float] = (float("inf"), float("inf"))
    for idx in range(1, len(words)):
        l1 = " ".join(words[:idx])
        l2 = " ".join(words[idx:])
        w1 = _estimate_width(l1, font_size, mono=mono, bold=bold)
        w2 = _estimate_width(l2, font_size, mono=mono, bold=bold)
        score = (max(w1, w2), abs(w1 - w2))
        if score < best_score:
            best_score = score
            best_pair = (l1, l2)
    return [best_pair[0], best_pair[1]]


def _collect_text_slots(root: ET.Element) -> list[tuple[ET.Element, float, float, float, float]]:
    """Collect approximate bounding slots (elem, x0, x1, y_top, y_bot) of all <text> nodes."""
    slots: list[tuple[ET.Element, float, float, float, float]] = []
    for elem in root.iter():
        if _local_tag(elem.tag) != "text":
            continue
        fs = _parse_float(elem.attrib.get("font-size"), 11.0)
        ff = elem.attrib.get("font-family", "")
        fw = elem.attrib.get("font-weight", "")
        mono = _is_mono_font(ff)
        bold = _is_bold_weight(fw)
        anchor = elem.attrib.get("text-anchor", "start")
        tx = _parse_float(elem.attrib.get("x"), 0.0)
        ty = _parse_float(elem.attrib.get("y"), 0.0)
        children = list(elem)
        if not children:
            txt = elem.text or ""
            w = _estimate_width(txt, fs, mono=mono, bold=bold)
            x0, x1 = _text_x_span(tx, w, anchor)
            slots.append((elem, x0, x1, ty - 0.85 * fs, ty + 0.25 * fs))
        else:
            has_math = _has_inline_math_tspans(children)
            if has_math:
                lines, is_ml = _extract_math_tspan_lines(children)
            else:
                lines, is_ml = [(ch.text or "") for ch in children], True
            max_w = max((_estimate_width(ln, fs, mono=mono, bold=bold) for ln in lines), default=0.0)
            x_val = _parse_float(children[0].attrib.get("x"), tx) if is_ml else tx
            x0, x1 = _text_x_span(x_val, max_w, anchor)
            if is_ml and len(lines) >= 2:
                second_el = next(
                    (ch for idx, ch in enumerate(children) if idx > 0 and "x" in ch.attrib),
                    children[1],
                )
                dy = _parse_float(second_el.attrib.get("dy"), fs * 1.42)
                y_bot = ty + (len(lines) - 1) * dy + 0.25 * fs
            else:
                y_bot = ty + 0.25 * fs
            slots.append((elem, x0, x1, ty - 0.85 * fs, y_bot))
    return slots


def _can_fit_two_lines_in_card(
    elem: ET.Element,
    tx: float,
    ty: float,
    anchor: str,
    max_line_w: float,
    split_fs: float,
    enc: tuple[float, float, float, float, float],
    text_slots: list[tuple[ET.Element, float, float, float, float]],
) -> bool:
    """Return True if splitting a single-line <text> into 2 centered lines stays inside enc without colliding."""
    rx, ry, rw, rh, _ = enc
    lh = round(split_fs * 1.24, 2)
    new_top = ty - 0.5 * lh - 0.85 * split_fs
    new_bot = ty + 0.5 * lh + 0.25 * split_fs
    if new_top < ry + 1.0 or new_bot > ry + rh - 1.0:
        return False
    cand_x0, cand_x1 = _text_x_span(tx, max_line_w, anchor)
    margin = 1.5
    for other, ox0, ox1, oy_top, oy_bot in text_slots:
        if other is elem:
            continue
        if ox1 < cand_x0 - margin or ox0 > cand_x1 + margin:
            continue
        if oy_bot < new_top - margin or oy_top > new_bot + margin:
            continue
        return False
    return True


def _translate_lookup(
    zh: str,
    svg_name: str,
    exact: dict[str, str],
    svg_overrides: dict[str, dict[str, str]],
) -> str | None:
    ov = svg_overrides.get(svg_name)
    if ov and zh in ov:
        return ov[zh]
    if zh in exact:
        return exact[zh]
    stripped = zh.strip()
    if ov and stripped in ov:
        return ov[stripped]
    if stripped in exact:
        return exact[stripped]
    return None


def _apply_single_line_multiline_split(
    elem: ET.Element,
    lines: list[str],
    fs: float,
    *,
    math_sub_sup: bool = False,
) -> None:
    """Split a single-line <text> containing explicit \\n into vertically centered <tspan> lines."""
    x_attr = elem.attrib.get("x", "0")
    y_val = _parse_float(elem.attrib.get("y"), 0.0)
    lh = round(fs * 1.24, 2)
    n = len(lines)
    # Shift y upward so the multi-line block stays centered on original y
    new_y = y_val - 0.5 * (n - 1) * lh
    elem.attrib["y"] = _format_num(new_y)
    elem.text = None
    if math_sub_sup:
        _populate_math_multiline_tspans(elem, lines, x_attr, lh, fs)
        return
    for idx, ln in enumerate(lines):
        ts = ET.SubElement(elem, f"{{{SVG_NS}}}tspan")
        ts.attrib["x"] = x_attr
        ts.attrib["dy"] = "0" if idx == 0 else _format_num(lh)
        ts.text = ln


def _has_inline_math_tspans(children: list[ET.Element]) -> bool:
    return any(
        ch.attrib.get("font-size", "").endswith("%") or ("x" not in ch.attrib)
        for ch in children
    )


def _extract_math_tspan_lines(children: list[ET.Element]) -> tuple[list[str], bool]:
    """Reconstruct logical lines (restoring _x / _{...} / ^x) from flat inline-math <tspan> nodes.

    Returns ``(lines, is_multiline)`` where ``is_multiline`` is True iff line-breaking ``x``
    attributes are present on the leading ``<tspan>`` of each line.
    """
    is_multiline = bool(children) and ("x" in children[0].attrib)
    lines: list[str] = []
    cur_parts: list[str] = []
    cur_y = 0.0

    for idx, ch in enumerate(children):
        is_new_line = is_multiline and ("x" in ch.attrib) and idx > 0
        if is_new_line:
            lines.append("".join(cur_parts))
            cur_parts = []
            cur_y = 0.0

        dy_val = _parse_float(ch.attrib.get("dy"), 0.0)
        if not (is_multiline and ("x" in ch.attrib)):
            cur_y += dy_val

        txt = ch.text or ""
        if ch.attrib.get("font-size", "").endswith("%"):
            if cur_y > 0.1:
                cur_parts.append(f"_{{{txt}}}" if len(txt) > 1 else f"_{txt}")
            elif cur_y < -0.1:
                cur_parts.append(f"^{{{txt}}}" if len(txt) > 1 else f"^{txt}")
            else:
                cur_parts.append(txt)
        else:
            cur_parts.append(txt)

    if cur_parts or not lines:
        lines.append("".join(cur_parts))
    return lines, is_multiline


def _append_math_line_tspans(
    elem: ET.Element,
    text: str,
    fs: float,
    *,
    line_x: str | None = None,
    line_dy: float | None = None,
    prev_end_dy: float = 0.0,
) -> float:
    matches = list(MATH_SUBSUP_RE.finditer(text))
    if not matches:
        if line_x is None:
            elem.text = text
            return 0.0
        ts = ET.SubElement(elem, f"{{{SVG_NS}}}tspan")
        ts.attrib["x"] = line_x
        dy_val = 0.0 if line_dy is None else (line_dy - prev_end_dy)
        ts.attrib["dy"] = _format_num(dy_val)
        ts.text = text
        return 0.0

    sub_y = round(fs * 0.25, 2)
    sup_y = -round(fs * 0.34, 2)
    cur_y = 0.0
    pos = 0
    first_span = True

    def _emit(seg: str, target_y: float, is_script: bool) -> None:
        nonlocal cur_y, first_span
        ts = ET.SubElement(elem, f"{{{SVG_NS}}}tspan")
        if first_span and line_x is not None:
            ts.attrib["x"] = line_x
            base_dy = 0.0 if line_dy is None else (line_dy - prev_end_dy)
            ts.attrib["dy"] = _format_num(base_dy + target_y)
            cur_y = target_y
            first_span = False
        else:
            delta = target_y - cur_y
            if abs(delta) > 1e-4:
                ts.attrib["dy"] = _format_num(delta)
            cur_y = target_y
            first_span = False
        if is_script:
            ts.attrib["font-size"] = "75%"
        ts.text = seg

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

    return cur_y


def _populate_math_multiline_tspans(
    elem: ET.Element,
    lines: list[str],
    x_attr: str,
    dy_step: float,
    fs: float,
) -> None:
    prev_end_dy = 0.0
    for idx, ln in enumerate(lines):
        prev_end_dy = _append_math_line_tspans(
            elem,
            ln,
            fs,
            line_x=x_attr,
            line_dy=0.0 if idx == 0 else dy_step,
            prev_end_dy=prev_end_dy,
        )


def translate_svg_file(
    src_path: Path,
    exact: dict[str, str],
    svg_overrides: dict[str, dict[str, str]],
    style_overrides: dict[str, dict[str, dict[str, Any]]],
    missing: list[tuple[str, str]],
) -> str:
    svg_name = src_path.name
    raw_bytes = src_path.read_bytes()
    root = ET.fromstring(raw_bytes)
    vb_x, vb_y, vb_w, vb_h = _parse_viewbox(root)
    rects = _collect_rects(root, vb_w, vb_h)
    text_slots = _collect_text_slots(root)
    st_ov_map = style_overrides.get(svg_name, {})

    # 1. Root aria-label & lang
    al = root.attrib.get("aria-label", "")
    if al and FORBIDDEN_RE.search(al):
        en = _translate_lookup(al, svg_name, exact, svg_overrides)
        if en is None:
            missing.append((svg_name, al))
        else:
            root.attrib["aria-label"] = en

    # 2. Traverse all elements
    for elem in root.iter():
        tag = _local_tag(elem.tag)

        # Font-family upgrade on any element that declares it
        if "font-family" in elem.attrib:
            elem.attrib["font-family"] = _replace_font_family(elem.attrib["font-family"])

        if tag in ("title", "desc"):
            txt = "".join(elem.itertext())
            if txt and FORBIDDEN_RE.search(txt):
                en = _translate_lookup(txt, svg_name, exact, svg_overrides)
                if en is None:
                    missing.append((svg_name, txt))
                else:
                    elem.text = en
            continue

        if tag != "text":
            continue

        children = list(elem)
        fs = _parse_float(elem.attrib.get("font-size"), 11.0)
        ff = elem.attrib.get("font-family", "")
        fw = elem.attrib.get("font-weight", "")
        mono = _is_mono_font(ff)
        bold = _is_bold_weight(fw)
        anchor = elem.attrib.get("text-anchor", "start")
        tx = _parse_float(elem.attrib.get("x"), 0.0)
        ty = _parse_float(elem.attrib.get("y"), 0.0)

        has_math = bool(children) and _has_inline_math_tspans(children)
        if has_math:
            extracted_lines, is_multiline_math = _extract_math_tspan_lines(children)
        else:
            extracted_lines, is_multiline_math = [], bool(children)

        if (not children) or (has_math and not is_multiline_math):
            txt = extracted_lines[0] if has_math else (elem.text or "")
            ov_map = svg_overrides.get(svg_name, {})
            has_ascii_ov = bool(txt and txt in ov_map)
            if not txt or (not FORBIDDEN_RE.search(txt) and not has_ascii_ov):
                continue
            en = _translate_lookup(txt, svg_name, exact, svg_overrides)
            if en is None:
                missing.append((svg_name, txt))
                continue

            st_ov = st_ov_map.get(txt, {})
            if "dx" in st_ov:
                tx += float(st_ov["dx"])
                elem.attrib["x"] = _format_num(tx)
            if "dy" in st_ov:
                ty += float(st_ov["dy"])
                elem.attrib["y"] = _format_num(ty)
            if "anchor" in st_ov:
                anchor = str(st_ov["anchor"])
                elem.attrib["text-anchor"] = anchor

            if "\n" in en:
                new_fs = float(st_ov.get("font_size", fs))
                elem.attrib["font-size"] = _format_num(new_fs)
                for ch in list(elem):
                    elem.remove(ch)
                _apply_single_line_multiline_split(
                    elem, [p.strip() for p in en.split("\n")], new_fs, math_sub_sup=has_math
                )
                continue

            if "font_size" in st_ov:
                new_fs = float(st_ov["font_size"])
            else:
                zh_w = _estimate_width(txt, fs, mono=mono, bold=bold)
                en_w = _estimate_width(en, fs, mono=mono, bold=bold)
                vb_avail = _avail_width_in_box(tx, anchor, vb_x, vb_w, pad=10.0)
                enc = _find_enclosing_rect(tx, ty, rects)
                is_header = (ty <= 64.0 and tx <= 60.0 and anchor == "start")

                if "max_width" in st_ov:
                    target_w = float(st_ov["max_width"])
                elif is_header:
                    target_w = vb_avail - 12.0
                elif enc is not None:
                    rx, ry, rw, rh, _ = enc
                    pad = 5.0 if rw < 140.0 else 8.0
                    rect_avail = _avail_width_in_box(tx, anchor, rx, rw, pad=pad)
                    # Never exceed enclosing rect or viewBox
                    if rh <= 42.0:
                        # Tight pill, badge, or header bar: use full rect_avail
                        target_w = min(vb_avail, rect_avail)
                    else:
                        # Larger card/panel: allow comfortable expansion beyond zh_w up to rect_avail
                        target_w = min(vb_avail, rect_avail, max(zh_w * 1.45, min(rect_avail, zh_w + 64.0)))
                else:
                    target_w = min(vb_avail, max(zh_w * 1.32, zh_w + 30.0))

                is_long_prose = len(en) >= 24
                if is_header:
                    floor_fs = min(fs, 11.0)
                elif is_long_prose:
                    floor_fs = min(fs, 8.8)
                else:
                    floor_fs = min(fs, 8.2)

                new_fs = fs
                if en_w > target_w and en_w > 1.0:
                    # For over-wide single-line text in a taller card (>44px),
                    # prefer balanced 2-line word-boundary wrapping over crushing below 8.8px.
                    prose_floor = min(fs, 8.8)
                    if (
                        not is_header
                        and enc is not None
                        and enc[3] > 44.0
                        and " " in en.strip()
                        and _estimate_width(en, prose_floor, mono=mono, bold=bold) > target_w
                    ):
                        two_lines = _split_into_two_lines(en, fs, mono=mono, bold=bold)
                        two_max_w_orig = max(
                            _estimate_width(ln, fs, mono=mono, bold=bold) for ln in two_lines
                        )
                        if two_max_w_orig > target_w and two_max_w_orig > 1.0:
                            split_fs = max(
                                floor_fs,
                                round(fs * (target_w / two_max_w_orig) * 4.0) / 4.0,
                            )
                        else:
                            split_fs = fs
                        two_max_w = max(
                            _estimate_width(ln, split_fs, mono=mono, bold=bold) for ln in two_lines
                        )
                        if _can_fit_two_lines_in_card(
                            elem, tx, ty, anchor, two_max_w, split_fs, enc, text_slots
                        ):
                            elem.attrib["font-size"] = _format_num(split_fs)
                            for ch in list(elem):
                                elem.remove(ch)
                            _apply_single_line_multiline_split(
                                elem, two_lines, split_fs, math_sub_sup=has_math
                            )
                            continue
                    scale = target_w / en_w
                    new_fs = max(floor_fs, round(fs * scale * 4.0) / 4.0)

            elem.attrib["font-size"] = _format_num(new_fs)
            if has_math:
                for ch in list(elem):
                    elem.remove(ch)
                elem.text = None
                _append_math_line_tspans(elem, en, new_fs)
            else:
                elem.text = en
        else:
            lines_zh = extracted_lines if has_math else [(ch.text or "") for ch in children]
            full_zh = _join_tspan_lines(lines_zh)
            if not FORBIDDEN_RE.search(full_zh):
                continue
            en = _translate_lookup(full_zh, svg_name, exact, svg_overrides)
            if en is None:
                missing.append((svg_name, full_zh))
                continue

            st_ov = st_ov_map.get(full_zh, {})
            if "dx" in st_ov:
                tx += float(st_ov["dx"])
                elem.attrib["x"] = _format_num(tx)
            if "dy" in st_ov:
                ty += float(st_ov["dy"])
                elem.attrib["y"] = _format_num(ty)

            orig_n = len(lines_zh)
            x_attr = children[0].attrib.get("x", elem.attrib.get("x", "0"))
            x_val = _parse_float(x_attr, tx)
            if "dx" in st_ov:
                x_val += float(st_ov["dx"])
                x_attr = _format_num(x_val)

            if orig_n >= 2:
                second_line_el = next(
                    (ch for idx, ch in enumerate(children) if idx > 0 and "x" in ch.attrib),
                    children[1],
                )
                orig_dy = _parse_float(second_line_el.attrib.get("dy"), fs * 1.42)
            else:
                orig_dy = fs * 1.42
            orig_max_w = max(_estimate_width(ln, fs, mono=mono, bold=bold) for ln in lines_zh)
            vb_avail = _avail_width_in_box(x_val, anchor, vb_x, vb_w, pad=12.0)
            enc = _find_enclosing_rect(x_val, ty, rects)

            if "max_width" in st_ov:
                wrap_w = float(st_ov["max_width"])
            elif enc is not None:
                rx, ry, rw, rh, _ = enc
                pad = 6.0 if rw < 180.0 else 10.0
                rect_avail = _avail_width_in_box(x_val, anchor, rx, rw, pad=pad)
                if has_math and orig_n == 1 and rh > 60.0:
                    # Spacious card body with inline math: reserve generous cross-platform right margin
                    wrap_w = min(vb_avail, rect_avail - 28.0)
                else:
                    wrap_w = min(vb_avail, rect_avail, max(orig_max_w * 1.12, rect_avail * 0.96))
            else:
                wrap_w = min(vb_avail, orig_max_w * 1.12)

            cand_fs = float(st_ov.get("font_size", fs))
            multi_floor_fs = min(fs, 8.8 if len(en) >= 24 else 8.5)
            allow_natural_wrap = bool(has_math and orig_n == 1 and enc is not None and enc[3] > 60.0)
            if "\n" in en:
                en_lines = [p.strip() for p in en.split("\n")]
            else:
                en_lines = _wrap_english_lines(en, wrap_w, cand_fs, mono=mono, bold=bold)
                # Try modest font reduction to stay within original line budget
                if "font_size" not in st_ov and len(en_lines) > orig_n and not allow_natural_wrap:
                    min_try_fs = max(multi_floor_fs, fs * 0.85)
                    try_fs = fs - 0.25
                    best_fs, best_lines = cand_fs, en_lines
                    while try_fs >= min_try_fs - 1e-6:
                        cand_lines = _wrap_english_lines(en, wrap_w, try_fs, mono=mono, bold=bold)
                        if len(cand_lines) <= orig_n:
                            best_fs, best_lines = try_fs, cand_lines
                            break
                        if len(cand_lines) < len(best_lines):
                            best_fs, best_lines = try_fs, cand_lines
                        try_fs = round(try_fs - 0.25, 2)
                    cand_fs, en_lines = best_fs, best_lines

            # Ensure longest wrapped line still fits wrap_w
            longest_w = max(_estimate_width(ln, cand_fs, mono=mono, bold=bold) for ln in en_lines)
            if "font_size" not in st_ov and longest_w > wrap_w and longest_w > 1.0:
                cand_fs = max(multi_floor_fs, round(cand_fs * (wrap_w / longest_w) * 4.0) / 4.0)

            # Compute vertical line step so total block height does not exceed original
            orig_span_h = (orig_n - 1) * orig_dy
            if len(en_lines) <= orig_n:
                new_dy = round(min(orig_dy, cand_fs * (orig_dy / max(fs, 1.0))), 2)
            elif allow_natural_wrap:
                new_dy = round(cand_fs * 1.45, 2)
            else:
                # Fit extra line within original vertical budget (+2px slack)
                new_dy = round(max(cand_fs * 1.14, (orig_span_h + 2.0) / max(1, len(en_lines) - 1)), 2)

            if "line_height" in st_ov:
                new_dy = float(st_ov["line_height"])

            # Re-center vertically if a 1-line boxed <tspan> (e.g. footer) wrapped onto multiple lines
            if orig_n == 1 and len(en_lines) > 1 and enc is not None and "dy" not in st_ov and not allow_natural_wrap:
                _, ery, _, erh, _ = enc
                block_h = (len(en_lines) - 1) * new_dy
                if block_h + cand_fs <= erh - 2.0:
                    elem.attrib["y"] = _format_num(ery + erh / 2.0 - 0.5 * block_h)

            elem.attrib["font-size"] = _format_num(cand_fs)
            for ch in list(elem):
                elem.remove(ch)
            elem.text = None
            if has_math:
                _populate_math_multiline_tspans(elem, en_lines, x_attr, new_dy, cand_fs)
            else:
                for idx, ln in enumerate(en_lines):
                    ts = ET.SubElement(elem, f"{{{SVG_NS}}}tspan")
                    ts.attrib["x"] = x_attr
                    ts.attrib["dy"] = "0" if idx == 0 else _format_num(new_dy)
                    ts.text = ln

    # Serialize deterministically with XML declaration
    ET.indent(root, space="  ")
    # Remove indentation whitespace inside <text> so <tspan> nodes stay compact & exact
    for elem in root.iter():
        if _local_tag(elem.tag) == "text" and list(elem):
            elem.text = None
            for ch in elem:
                ch.tail = None
    body = ET.tostring(root, encoding="unicode", xml_declaration=False)
    out_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"
    return out_xml


def validate_svg_xml(svg_name: str, xml_str: str) -> list[str]:
    errors: list[str] = []
    try:
        ET.fromstring(xml_str.encode("utf-8"))
    except ET.ParseError as exc:
        errors.append(f"{svg_name}: XML ParseError: {exc}")
        return errors

    m = FORBIDDEN_RE.search(xml_str)
    if m:
        start = max(0, m.start() - 25)
        end = min(len(xml_str), m.end() + 25)
        snippet = xml_str[start:end].replace("\n", " ")
        errors.append(
            f"{svg_name}: forbidden CJK/fullwidth/quote/circled-digit char U+{ord(m.group(0)):04X} near {snippet!r}"
        )
    return errors


CHROME_AUDIT_JS = r"""
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const svgDir = resolve(process.argv[2]);
const jsonOut = process.argv[3] ? resolve(process.argv[3]) : null;
const minFontPx =
  process.argv[4] !== undefined && process.argv[4] !== "" ? Number(process.argv[4]) : 8.0;
const minProseFontPx =
  process.argv[5] !== undefined && process.argv[5] !== "" ? Number(process.argv[5]) : 8.5;
const chromeCandidates = [
  process.env.CHROME_BIN,
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
].filter(Boolean);

const chromePath = chromeCandidates.find(p => existsSync(p));
if (!chromePath) {
  console.error("[SVG-AUDIT] Chrome/Chromium not found.");
  process.exit(2);
}

const files = readdirSync(svgDir).filter(f => f.endsWith(".svg")).sort();
if (!files.length) {
  console.error("[SVG-AUDIT] No SVG files found in", svgDir);
  process.exit(2);
}

function getFreePort() {
  return new Promise((res, rej) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      srv.close(() => res(addr.port));
    });
    srv.on("error", rej);
  });
}

const tmpDir = mkdtempSync(join(tmpdir(), "svg-chrome-audit-"));
const htmlPath = join(tmpDir, "audit.html");
const blocks = files.map(f => {
  const raw = readFileSync(join(svgDir, f), "utf-8").replace(/^<\?xml[^>]*\?>\s*/i, "");
  return `<div class="svg-wrap" data-file="${f}">${raw}</div>`;
}).join("\n");

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  body { margin: 0; padding: 16px; background: #fff; }
  .svg-wrap { margin-bottom: 16px; width: 1140px; }
  .svg-wrap > svg { display: block; width: 1140px; height: auto; }
</style>
</head>
<body>
${blocks}
</body>
</html>`;
writeFileSync(htmlPath, html, "utf-8");

const port = await getFreePort();
const userDataDir = join(tmpDir, "profile");
mkdirSync(userDataDir, { recursive: true });

const proc = spawn(chromePath, [
  "--headless=new",
  "--disable-gpu",
  "--no-sandbox",
  "--disable-dev-shm-usage",
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${userDataDir}`,
  "--window-size=1280,1000",
  "about:blank",
], { stdio: ["ignore", "pipe", "pipe"], detached: process.platform !== "win32" });

async function waitForDevTools(p, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const resp = await fetch(`http://127.0.0.1:${p}/json/list`);
      if (resp.ok) {
        const list = await resp.json();
        const page = list.find(t => t.type === "page" && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {}
    await delay(120);
  }
  throw new Error("Chrome DevTools did not start in time");
}

class CDP {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((res, rej) => {
      this.ws.addEventListener("open", res);
      this.ws.addEventListener("error", rej);
    });
    this.ws.addEventListener("message", ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    });
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() {
    try { this.ws.close(); } catch {}
  }
}

async function main() {
  let cdp = null;
  try {
    const wsUrl = await waitForDevTools(port);
    cdp = new CDP(wsUrl);
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Page.navigate", { url: `file://${htmlPath}` });
    await delay(1200);

    const evalExpr = `(() => {
    const MIN_FONT_PX = ${JSON.stringify(minFontPx)};
    const MIN_PROSE_FONT_PX = ${JSON.stringify(minProseFontPx)};
    const CIRCLED_RE = /[\\u2460-\\u2473]/g;
    const results = [];
    for (const wrap of document.querySelectorAll(".svg-wrap")) {
      const file = wrap.getAttribute("data-file");
      const svg = wrap.querySelector("svg");
      const vb = {
        x: svg.viewBox.baseVal.x,
        y: svg.viewBox.baseVal.y,
        w: svg.viewBox.baseVal.width,
        h: svg.viewBox.baseVal.height,
      };
      const rootCtm = svg.getScreenCTM();
      const invRoot = rootCtm ? rootCtm.inverse() : null;
      const viewScaleY = rootCtm ? (Math.hypot(rootCtm.c, rootCtm.d) || 1.0) : 1.0;
      const toRoot = (el, bb) => {
        let x0 = bb.x, y0 = bb.y, x1 = bb.x + bb.width, y1 = bb.y + bb.height;
        const elCtm = el.getScreenCTM();
        if (invRoot && elCtm) {
          const m = invRoot.multiply(elCtm);
          const pts = [
            [bb.x, bb.y],
            [bb.x + bb.width, bb.y],
            [bb.x, bb.y + bb.height],
            [bb.x + bb.width, bb.y + bb.height],
          ].map(([cx, cy]) => [m.a * cx + m.c * cy + m.e, m.b * cx + m.d * cy + m.f]);
          x0 = Math.min(...pts.map(p => p[0]));
          x1 = Math.max(...pts.map(p => p[0]));
          y0 = Math.min(...pts.map(p => p[1]));
          y1 = Math.max(...pts.map(p => p[1]));
        }
        return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0, area: Math.max(0, x1 - x0) * Math.max(0, y1 - y0) };
      };

      const outOfBounds = [];
      const textOverlaps = [];
      const rectOverflows = [];
      const tinyTexts = [];
      const circledDigits = [];
      const textBoxes = [];
      let minFontSize = null;
      let minFontText = null;

      // Collect candidate tight rects (pills / bars / cards)
      const rects = [];
      for (const r of svg.querySelectorAll("rect")) {
        const bb = r.getBBox();
        if (bb.width < 18 || bb.height < 12) continue;
        if (bb.width >= vb.w - 6 && bb.height >= vb.h - 6) continue;
        const b = toRoot(r, bb);
        rects.push({ el: r, ...b });
      }
      rects.sort((a, b) => a.area - b.area);

      for (const t of svg.querySelectorAll("text")) {
        const txt = (t.textContent || "").replace(/\\s+/g, " ").trim();
        if (!txt) continue;

        // Check circled digits U+2460..U+2473 in rendered DOM text
        const circledMatches = txt.match(CIRCLED_RE);
        if (circledMatches) {
          circledDigits.push({
            text: txt.slice(0, 70),
            chars: [...new Set(circledMatches)],
          });
        }

        // Measure effective SVG font size and rendered viewport pixel size
        const rawFs = parseFloat(window.getComputedStyle(t).fontSize);
        let scaleY = 1.0;
        const elCtm = t.getScreenCTM();
        if (invRoot && elCtm) {
          const m = invRoot.multiply(elCtm);
          scaleY = Math.hypot(m.c, m.d) || 1.0;
        }
        const effFs = Number.isFinite(rawFs) ? rawFs * scaleY : NaN;
        const renderedFs = Number.isFinite(effFs) ? effFs * viewScaleY : NaN;
        if (Number.isFinite(effFs)) {
          if (minFontSize === null || effFs < minFontSize) {
            minFontSize = effFs;
            minFontText = txt.slice(0, 70);
          }
          const threshold = txt.length >= 24 ? Math.max(MIN_FONT_PX, MIN_PROSE_FONT_PX) : MIN_FONT_PX;
          if (effFs + 1e-3 < threshold) {
            tinyTexts.push({
              text: txt.slice(0, 70),
              effFs: +effFs.toFixed(2),
              renderedFs: Number.isFinite(renderedFs) ? +renderedFs.toFixed(2) : null,
              len: txt.length,
              threshold: +threshold.toFixed(2),
            });
          }
        }

        let bb;
        try { bb = t.getBBox(); } catch { continue; }
        if (!bb || bb.width <= 0 || bb.height <= 0) continue;
        const b = toRoot(t, bb);
        const tol = 2.0;
        if (b.x0 < vb.x - tol || b.y0 < vb.y - tol || b.x1 > vb.x + vb.w + tol || b.y1 > vb.y + vb.h + tol) {
          outOfBounds.push({
            text: txt.slice(0, 70),
            bbox: [+b.x0.toFixed(1), +b.y0.toFixed(1), +b.x1.toFixed(1), +b.y1.toFixed(1)],
            viewBox: [+vb.x.toFixed(1), +vb.y.toFixed(1), +vb.w.toFixed(1), +vb.h.toFixed(1)],
          });
        }
        textBoxes.push({ el: t, text: txt.slice(0, 70), ...b });

        // Check if text anchor center lies inside a tight pill/header/card rect and overflows horizontally
        const cx = 0.5 * (b.x0 + b.x1);
        const cy = 0.5 * (b.y0 + b.y1);
        const enc = rects.find(r => cx >= r.x0 && cx <= r.x1 && cy >= r.y0 && cy <= r.y1);
        if (enc) {
          const ovL = enc.x0 - b.x0;
          const ovR = b.x1 - enc.x1;
          const ovT = enc.y0 - b.y0;
          const ovB = b.y1 - enc.y1;
          const maxOv = Math.max(ovL, ovR, ovT, ovB);
          if (maxOv > 2.5) {
            rectOverflows.push({
              text: txt.slice(0, 70),
              maxOv: +maxOv.toFixed(1),
              ov: [+ovL.toFixed(1), +ovR.toFixed(1), +ovT.toFixed(1), +ovB.toFixed(1)],
              textBBox: [+b.x0.toFixed(1), +b.y0.toFixed(1), +b.x1.toFixed(1), +b.y1.toFixed(1)],
              rectBBox: [+enc.x0.toFixed(1), +enc.y0.toFixed(1), +enc.x1.toFixed(1), +enc.y1.toFixed(1)],
            });
          }
        }
      }

      for (let i = 0; i < textBoxes.length; i++) {
        for (let j = i + 1; j < textBoxes.length; j++) {
          const a = textBoxes[i], b = textBoxes[j];
          if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
          const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
          const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
          if (ox <= 2.0 || oy <= 2.0) continue;
          const minArea = Math.min(a.area, b.area);
          const ratio = minArea > 0 ? (ox * oy) / minArea : 0;
          if (ratio > 0.12) {
            textOverlaps.push({
              textA: a.text,
              textB: b.text,
              overlapPx: [+ox.toFixed(1), +oy.toFixed(1)],
              ratio: +ratio.toFixed(3),
            });
          }
        }
      }

      results.push({
        file,
        textCount: textBoxes.length,
        minFontSize: minFontSize !== null ? +minFontSize.toFixed(2) : null,
        minFontText,
        outOfBounds,
        textOverlaps,
        rectOverflows,
        tinyTexts,
        circledDigits,
      });
    }
    return results;
  })()`;

    const res = await cdp.send("Runtime.evaluate", {
      expression: evalExpr,
      returnByValue: true,
    });
    cdp.close();
    cdp = null;

    const report = res.result.value;
    if (jsonOut) {
      writeFileSync(jsonOut, JSON.stringify(report, null, 2), "utf-8");
    }

    let totalBounds = 0;
    let totalOverlaps = 0;
    let totalRectOv = 0;
    let totalTiny = 0;
    let totalCircled = 0;
    let globalMinFs = null;
    let globalMinFile = null;
    for (const r of report) {
      totalBounds += r.outOfBounds.length;
      totalOverlaps += r.textOverlaps.length;
      totalRectOv += r.rectOverflows.length;
      totalTiny += r.tinyTexts.length;
      totalCircled += r.circledDigits.length;
      if (r.minFontSize !== null && (globalMinFs === null || r.minFontSize < globalMinFs)) {
        globalMinFs = r.minFontSize;
        globalMinFile = r.file;
      }
      if (
        r.outOfBounds.length ||
        r.textOverlaps.length ||
        r.rectOverflows.length ||
        r.tinyTexts.length ||
        r.circledDigits.length
      ) {
        console.log(
          `[ISSUE] ${r.file}: bounds=${r.outOfBounds.length}, overlaps=${r.textOverlaps.length}, rectOverflows=${r.rectOverflows.length}, tinyTexts=${r.tinyTexts.length}, circledDigits=${r.circledDigits.length}, minFontSize=${r.minFontSize ?? "n/a"}`
        );
        for (const b of r.outOfBounds) console.log("   OOB:", JSON.stringify(b));
        for (const o of r.textOverlaps) console.log("   OVL:", JSON.stringify(o));
        for (const rv of r.rectOverflows) console.log("   RECT:", JSON.stringify(rv));
        for (const tt of r.tinyTexts) console.log("   TINY:", JSON.stringify(tt));
        for (const cd of r.circledDigits) console.log("   CIRCLED:", JSON.stringify(cd));
      }
    }
    const minSummary = globalMinFs !== null ? `${globalMinFs.toFixed(2)}px (${globalMinFile})` : "n/a";
    console.log(
      `[SVG-CHROME-AUDIT] Checked ${report.length} SVGs: bounds=${totalBounds}, overlaps=${totalOverlaps}, rectOverflows=${totalRectOv}, tinyTexts=${totalTiny}, circledDigits=${totalCircled}, globalMinFs=${minSummary}`
    );
    process.exitCode =
      totalBounds > 0 ||
      totalOverlaps > 0 ||
      totalRectOv > 0 ||
      totalTiny > 0 ||
      totalCircled > 0
        ? 1
        : 0;
    return;
  } finally {
    if (cdp) {
      try { cdp.close(); } catch {}
    }
    try { proc.stdout?.destroy(); } catch {}
    try { proc.stderr?.destroy(); } catch {}
    if (proc && proc.pid) {
      if (process.platform !== "win32") {
        try { process.kill(-proc.pid, "SIGTERM"); } catch {}
        await delay(150);
        try { process.kill(-proc.pid, "SIGKILL"); } catch {}
      } else {
        try { proc.kill("SIGTERM"); } catch {}
        await delay(150);
        try { proc.kill("SIGKILL"); } catch {}
      }
    }
    try {
      rmSync(tmpDir, { recursive: true, force: true, maxRetries: 4 });
    } catch {}
  }
}

await main();
"""


def run_chrome_audit(
    svg_dir: Path,
    json_out: Path | None = None,
    *,
    min_font_px: float = 8.0,
    min_prose_font_px: float = 8.5,
) -> int:
    with tempfile.TemporaryDirectory(prefix="svg_en_chrome_") as td:
        script_path = Path(td) / "audit.mjs"
        script_path.write_text(CHROME_AUDIT_JS, encoding="utf-8")
        cmd = [
            "node",
            str(script_path),
            str(svg_dir),
            str(json_out) if json_out is not None else "",
            str(min_font_px),
            str(min_prose_font_px),
        ]
        proc = subprocess.run(cmd, check=False)
        return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and audit English SVG diagrams.")
    parser.add_argument("--write", action="store_true", help="Write generated English SVGs to figures_en/svg/ (default when --check is not set).")
    parser.add_argument("--check", action="store_true", help="Verify byte-identical idempotency against figures_en/svg/.")
    parser.add_argument("--extract-missing", type=Path, default=None, help="Dump missing Chinese keys to JSON file.")
    parser.add_argument("--chrome-audit", action="store_true", help="Run real Chrome headless getBBox() bounds/overlap/font/circled-digit audit.")
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional JSON report output path for --chrome-audit.")
    parser.add_argument("--min-font-px", type=float, default=8.0, help="Minimum allowed SVG effective font size in px for --chrome-audit (default: 8.0).")
    parser.add_argument("--min-prose-font-px", type=float, default=8.5, help="Minimum allowed SVG effective font size in px for long text (>=24 chars) in --chrome-audit (default: 8.5).")
    parser.add_argument("--only", type=str, default="", help="Comma-separated SVG filename substrings to process.")
    args = parser.parse_args()

    if not TRANSLATIONS_PATH.exists():
        print(f"[EN-SVG] ERROR: missing translation table {TRANSLATIONS_PATH}", file=sys.stderr)
        return 2

    payload = json.loads(TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    exact: dict[str, str] = payload.get("exact", {})
    svg_overrides: dict[str, dict[str, str]] = payload.get("svg_overrides", {})
    style_overrides: dict[str, dict[str, dict[str, Any]]] = payload.get("style_overrides", {})

    src_files = sorted(SRC_SVG_DIR.glob("*.svg"))
    if args.only:
        tokens = [t.strip() for t in args.only.split(",") if t.strip()]
        src_files = [f for f in src_files if any(tok in f.name for tok in tokens)]

    missing: list[tuple[str, str]] = []
    rendered: dict[str, str] = {}
    val_errors: list[str] = []

    for src in src_files:
        xml_str = translate_svg_file(src, exact, svg_overrides, style_overrides, missing)
        rendered[src.name] = xml_str
        val_errors.extend(validate_svg_xml(src.name, xml_str))

    if args.extract_missing:
        uniq = sorted({zh for _, zh in missing})
        args.extract_missing.write_text(
            json.dumps({k: "" for k in uniq}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[EN-SVG] Extracted {len(uniq)} missing unique keys to {args.extract_missing}")
        return 0

    if missing:
        print(f"[EN-SVG] ERROR: {len(missing)} untranslated text nodes:", file=sys.stderr)
        for fn, zh in missing[:30]:
            print(f"  {fn}: {zh!r}", file=sys.stderr)
        return 1

    if val_errors:
        print(f"[EN-SVG] ERROR: {len(val_errors)} validation failures:", file=sys.stderr)
        for err in val_errors[:30]:
            print(f"  {err}", file=sys.stderr)
        return 1

    if args.check:
        mismatches = 0
        expected_names = {f.name for f in sorted(SRC_SVG_DIR.glob("*.svg"))}
        actual_names = {f.name for f in DST_SVG_DIR.glob("*.svg")} if DST_SVG_DIR.exists() else set()
        if not args.only and expected_names != actual_names:
            print(
                f"[EN-SVG] CHECK FAILED: filename mismatch. missing={sorted(expected_names - actual_names)}, extra={sorted(actual_names - expected_names)}",
                file=sys.stderr,
            )
            return 1
        for name, xml_str in rendered.items():
            dst = DST_SVG_DIR / name
            if not dst.exists():
                print(f"[EN-SVG] CHECK FAILED: missing {dst}", file=sys.stderr)
                mismatches += 1
                continue
            disk_bytes = dst.read_bytes()
            mem_bytes = xml_str.encode("utf-8")
            if disk_bytes != mem_bytes:
                print(
                    f"[EN-SVG] CHECK FAILED: {name} differs "
                    f"(disk={hashlib.sha256(disk_bytes).hexdigest()[:12]}, mem={hashlib.sha256(mem_bytes).hexdigest()[:12]})",
                    file=sys.stderr,
                )
                mismatches += 1
        if mismatches:
            return 1
        print(f"[EN-SVG] CHECK PASS: {len(rendered)}/{len(rendered)} English SVGs byte-identical, valid XML, 0 CJK/fullwidth/circled-digits.")
    else:
        DST_SVG_DIR.mkdir(parents=True, exist_ok=True)
        for name, xml_str in rendered.items():
            (DST_SVG_DIR / name).write_text(xml_str, encoding="utf-8")
        print(f"[EN-SVG] Generated {len(rendered)} English SVGs into {DST_SVG_DIR.relative_to(ROOT)}/ (valid XML, 0 CJK/fullwidth/circled-digits).")

    if args.chrome_audit:
        return run_chrome_audit(
            DST_SVG_DIR,
            args.audit_json,
            min_font_px=args.min_font_px,
            min_prose_font_px=args.min_prose_font_px,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
