"""Shared visual style, typography, and PNG provenance helpers for quantitative figures.

This module unifies the warm academic paper aesthetic across both Part 1
(``scripts/make_quant_part1.py``) and Part 2 (``scripts/make_quant_part2.py``)
and remains 100% compatible with ``scripts/make_figures_en.py`` (in-process
monkeypatching of ``Figure.savefig``, ``PIL.Image.open``, and
``PIL.Image.Image.save``) and ``scripts/portable_figure_report_checks.py``
(exact PNG ``tEXt`` provenance key set + preserved DPI metadata).

Core API:
    - Palette & surface constants: ``PAPER_BG``, ``PANEL_BG``, ``GRID_COLOR``,
      ``SPINE_COLOR``, ``INK_DARK``, ``INK_MUTED``, ``PALETTE``.
    - ``configure_quant_rcparams``: warm academic matplotlib ``rcParams`` setup.
    - ``finalize_figure``: spine cleanup (including ``twinx``), warm grid, and
      minimum font-size floor across all text artists (including tick params,
      legends, annotations, and inset axes).
    - ``add_takeaway_suptitle``: bilingual EN/ZH auto-wrapping takeaway headline.
    - ``add_better_corner``: directional quality badge (8 compass directions).
    - ``style_dual_axis``: color-coded left/right spines, ticks, and labels.
    - ``save_figure_png``: DPI-preserving PNG save with exact ``tEXt`` metadata.
    - ``audit_figure_typography``: read-only CI validator for typography,
      suptitle presence, and dual-axis color matching.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

import matplotlib.axes as maxes
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import matplotlib.legend as mlegend
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from PIL import Image, PngImagePlugin

__all__ = [
    "CJK_FONTS",
    "DEFAULT_DPI",
    "DEFAULT_MIN_FONT_PT",
    "GRID_COLOR",
    "INK_DARK",
    "INK_MUTED",
    "LEGEND_BG",
    "LEGEND_EDGE",
    "PALETTE",
    "PANEL_BG",
    "PAPER_BG",
    "RGB_EXEMPT_QUANT_PREFIXES",
    "SPINE_COLOR",
    "VALID_DIRECTIONS",
    "add_better_corner",
    "add_takeaway_suptitle",
    "apply_print_font_floor",
    "audit_figure_typography",
    "configure_quant_rcparams",
    "figure_has_continuous_raster",
    "finalize_figure",
    "prepare_print_layout",
    "register_system_cjk_fonts",
    "resolve_cjk_font",
    "save_figure_png",
    "style_dual_axis",
]

# ---------------------------------------------------------------------------
# Warm Academic Paper Palette Constants (harmonized with Part 1 & Part 2)
# ---------------------------------------------------------------------------

PAPER_BG: str = "#FFFFFF"
PANEL_BG: str = "#FAF8F3"
GRID_COLOR: str = "#DFDCD4"
SPINE_COLOR: str = "#4A5058"
INK_DARK: str = "#1E242B"
INK_MUTED: str = "#4E5968"
LEGEND_BG: str = "#FAF9F6"
LEGEND_EDGE: str = "#DDD8CE"

DEFAULT_DPI: int = 160
DEFAULT_MIN_FONT_PT: float = 8.0

# Warm grayscale-safe 6-color academic palette (identical to make_quant_part1/2)
PALETTE: dict[str, str] = {
    "blue": "#1F5A92",
    "rust": "#B84A2E",
    "teal": "#237263",
    "ochre": "#B88428",
    "slate": "#4E5968",
    "plum": "#7A4B7B",
}

# Direction specs: (arrow_glyph, default_zh_label, (x_axes, y_axes), ha, va)
_BETTER_CORNER_SPECS: dict[str, tuple[str, str, tuple[float, float], str, str]] = {
    "up-left": ("↖", "↖ 越左上越好", (0.025, 0.965), "left", "top"),
    "up-right": ("↗", "↗ 越右上越好", (0.975, 0.965), "right", "top"),
    "down-left": ("↙", "↙ 越左下越好", (0.025, 0.035), "left", "bottom"),
    "down-right": ("↘", "↘ 越右下越好", (0.975, 0.035), "right", "bottom"),
    "up": ("↑", "↑ 越高越好", (0.975, 0.965), "right", "top"),
    "down": ("↓", "↓ 越低越好", (0.975, 0.035), "right", "bottom"),
    "left": ("←", "← 越左越好", (0.025, 0.965), "left", "top"),
    "right": ("→", "→ 越右越好", (0.975, 0.965), "right", "top"),
}

VALID_DIRECTIONS: tuple[str, ...] = tuple(_BETTER_CORNER_SPECS.keys())
_ARROW_PREFIXES: frozenset[str] = frozenset({"↖", "↗", "↙", "↘", "↑", "↓", "←", "→"})

_MATH_SPAN_RE = re.compile(r"(?<!\\)\$(?:\\.|[^\\$])+\$")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_CLOSING_PUNCT = frozenset("，。；：、！？）》」】”’…·.,;:!?)]}%")
_OPENING_PUNCT = frozenset("（《「【“‘([{")
# Empirical proportional-font width ratio of a CJK fullwidth glyph vs Latin glyph.
_CJK_COL_WIDTH: float = 1.8

# Atomic multi-character Chinese technical compounds that must NEVER be split mid-word across lines.
_CJK_ATOMIC_COMPOUNDS: tuple[str, ...] = tuple(
    sorted(
        {
            "帕累托", "编解码器", "编解码", "声码器", "注意力", "思维链", "自回归", "流匹配",
            "全模态", "全双工", "多码本", "滤波器", "滤波", "助听器", "数字人", "假阳性",
            "共振峰", "信噪比", "准确率", "字错率", "错误率", "相似度", "可懂度", "利用率",
            "一致性", "容忍窗", "说话人", "重编码", "归一化", "分位数", "采样率", "传感器",
            "预训练", "微调", "区分", "精确", "缓冲", "音质", "离线", "流式", "在线",
            "内存", "显存", "滑窗", "量化", "混叠", "伪影", "梳状", "吞吐", "延迟",
            "水印", "越狱", "方差", "偏差", "梯度", "残差", "帧率", "码率", "码本",
            "声学", "语义", "韵律", "双轨", "单流", "双流", "前沿", "全景", "边界",
            "红线", "拐点", "甜点", "漂移", "坍塌", "失真", "模型", "推理", "生成",
        },
        key=lambda s: (-len(s), s),
    )
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _is_wide_char(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in ("W", "F")


def _char_display_width(ch: str) -> float:
    return _CJK_COL_WIDTH if _is_wide_char(ch) else 1.0


def _token_display_width(token: str) -> float:
    if _MATH_SPAN_RE.fullmatch(token):
        # Approximate rendered width of mathtext rather than counting raw TeX commands
        inner = token[1:-1]
        simplified = _LATEX_CMD_RE.sub("X", inner).translate(str.maketrans("", "", "{}_^"))
        return max(1.0, sum(_char_display_width(c) for c in simplified))
    return sum(_char_display_width(c) for c in token)


def _line_display_width(line: str) -> float:
    return sum(w for _, _, w in _tokenize_bilingual(line))


def _tokenize_bilingual(line: str) -> list[tuple[str, bool, float]]:
    """Split a single line into atomic (text, is_space, display_width) tokens.

    Keeps ASCII words, numbers, and ``$...$`` mathtext spans intact while
    allowing clean line breaks between CJK characters without stranding
    opening or closing punctuation.
    """
    raw_tokens: list[tuple[str, bool]] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            j = i + 1
            while j < n and line[j].isspace():
                j += 1
            raw_tokens.append((" ", True))
            i = j
            continue

        if ch == "$":
            m = _MATH_SPAN_RE.match(line, i)
            if m is not None:
                raw_tokens.append((m.group(0), False))
                i = m.end()
                continue

        if _is_wide_char(ch):
            matched_compound = None
            for comp in _CJK_ATOMIC_COMPOUNDS:
                if line.startswith(comp, i):
                    matched_compound = comp
                    break
            if matched_compound is not None:
                raw_tokens.append((matched_compound, False))
                i += len(matched_compound)
            else:
                raw_tokens.append((ch, False))
                i += 1
            continue

        # Gather contiguous non-space, non-wide, non-math-start ASCII/Latin run
        j = i + 1
        while j < n:
            nxt = line[j]
            if nxt.isspace() or _is_wide_char(nxt):
                break
            if nxt == "$" and _MATH_SPAN_RE.match(line, j) is not None:
                break
            j += 1
        raw_tokens.append((line[i:j], False))
        i = j

    # Merge closing punctuation onto preceding non-space token (CJK kinsoku)
    merged: list[tuple[str, bool]] = []
    for tok, is_sp in raw_tokens:
        if (
            not is_sp
            and merged
            and not merged[-1][1]
            and all(c in _CLOSING_PUNCT for c in tok)
        ):
            prev_tok, _ = merged[-1]
            merged[-1] = (prev_tok + tok, False)
        else:
            merged.append((tok, is_sp))

    # Merge opening brackets onto following non-space token
    final_tokens: list[tuple[str, bool, float]] = []
    idx = 0
    while idx < len(merged):
        tok, is_sp = merged[idx]
        if (
            not is_sp
            and all(c in _OPENING_PUNCT for c in tok)
            and idx + 1 < len(merged)
            and not merged[idx + 1][1]
        ):
            combined = tok + merged[idx + 1][0]
            final_tokens.append((combined, False, _token_display_width(combined)))
            idx += 2
        else:
            final_tokens.append((tok, is_sp, 1.0 if is_sp else _token_display_width(tok)))
            idx += 1

    return final_tokens


def _pack_tokens(tokens: list[tuple[str, bool, float]], limit: float) -> list[str]:
    lines: list[str] = []
    cur_parts: list[str] = []
    cur_w = 0.0

    for tok, is_sp, w in tokens:
        if is_sp:
            if not cur_parts:
                continue
            cur_parts.append(tok)
            cur_w += w
            continue

        if cur_parts and cur_w + w > limit + 1e-9:
            line_str = "".join(cur_parts).strip()
            if line_str:
                lines.append(line_str)
            cur_parts = [tok]
            cur_w = w
        else:
            cur_parts.append(tok)
            cur_w += w

    tail = "".join(cur_parts).strip()
    if tail:
        lines.append(tail)
    return lines


def _wrap_bilingual_text(text: str, max_chars_per_line: int) -> str:
    """Wrap EN/ZH/mixed headlines cleanly without breaking words or ``$...$`` spans."""
    if max_chars_per_line < 1:
        raise ValueError(f"max_chars_per_line must be >= 1, got {max_chars_per_line}")

    wrapped_lines: list[str] = []
    for raw_line in text.splitlines():
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        tokens = _tokenize_bilingual(cleaned)
        total_w = sum(w for _, _, w in tokens)
        if total_w <= max_chars_per_line + 1e-9:
            wrapped_lines.append(cleaned)
            continue

        # Prefer natural CJK clause split (，/：/；/｜/（) when it yields 2 balanced lines within limit
        best_clause_pair: tuple[float, str, str] | None = None
        for idx, ch in enumerate(cleaned):
            if ch in "，：；｜":
                left = cleaned[: idx + 1].strip()
                right = cleaned[idx + 1 :].strip()
            elif ch in "（(" and idx > 4:
                left = cleaned[:idx].strip()
                right = cleaned[idx:].strip()
            else:
                continue
            if not left or not right or "$" in left and left.count("$") % 2 == 1:
                continue
            lw = _line_display_width(left)
            rw = _line_display_width(right)
            if lw <= max_chars_per_line + 1e-9 and rw <= max_chars_per_line + 1e-9:
                diff = abs(lw - rw)
                if best_clause_pair is None or diff < best_clause_pair[0]:
                    best_clause_pair = (diff, left, right)
        if best_clause_pair is not None:
            wrapped_lines.extend([best_clause_pair[1], best_clause_pair[2]])
            continue

        greedy = _pack_tokens(tokens, float(max_chars_per_line))
        n_lines = len(greedy)
        if n_lines >= 2:
            # Attempt a balanced line target so two-line headlines avoid ragged widows
            balanced_limit = min(
                float(max_chars_per_line),
                max(total_w / n_lines + 3.5, max_chars_per_line * 0.55),
            )
            balanced = _pack_tokens(tokens, balanced_limit)
            if len(balanced) <= n_lines and all(
                _line_display_width(ln) <= max_chars_per_line + 1e-9
                for ln in balanced
                if len(_tokenize_bilingual(ln)) > 1
            ):
                wrapped_lines.extend(balanced)
                continue

        wrapped_lines.extend(greedy)

    return "\n".join(wrapped_lines)


def _iter_all_axes(fig: plt.Figure) -> list[maxes.Axes]:
    """Return every Axes on ``fig`` including ``twinx`` siblings and nested ``child_axes``."""
    ordered: list[maxes.Axes] = []
    seen: set[int] = set()

    def _visit(ax: maxes.Axes) -> None:
        if id(ax) in seen:
            return
        seen.add(id(ax))
        ordered.append(ax)
        for child in getattr(ax, "child_axes", ()):
            if isinstance(child, maxes.Axes):
                _visit(child)

    for ax in fig.axes:
        _visit(ax)
    return ordered


def _normalize_axes(fig: plt.Figure, axes: Any) -> list[maxes.Axes]:
    """Normalize ``axes`` (None, single Axes, or nested iterable/ndarray) into a flat list."""
    if axes is None:
        return _iter_all_axes(fig)

    out: list[maxes.Axes] = []
    seen: set[int] = set()

    def _collect(item: Any) -> None:
        if isinstance(item, maxes.Axes):
            if id(item) not in seen:
                seen.add(id(item))
                out.append(item)
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            for sub in item:
                _collect(sub)
        else:
            raise TypeError(f"Expected matplotlib Axes or iterable of Axes, got {type(item).__name__}")

    _collect(axes)
    return out


def _is_colorbar_axes(ax: maxes.Axes) -> bool:
    return ax.get_label() == "<colorbar>"


def _is_framed_image_axes(ax: maxes.Axes) -> bool:
    if _is_colorbar_axes(ax):
        return True
    if len(ax.images) > 0:
        return True
    return any(
        c.__class__.__name__ in ("QuadMesh", "QuadContourSet", "PolyCollection")
        and getattr(c, "cmap", None) is not None
        for c in ax.collections
    )


def _is_right_twin(ax: maxes.Axes) -> bool:
    if _is_colorbar_axes(ax) or ax.name == "polar":
        return False
    return (
        ax.yaxis.get_label_position() == "right"
        or ax.yaxis.get_ticks_position() == "right"
    )


def _is_top_twin(ax: maxes.Axes) -> bool:
    if _is_colorbar_axes(ax) or ax.name == "polar":
        return False
    return (
        ax.xaxis.get_label_position() == "top"
        or ax.xaxis.get_ticks_position() == "top"
    )


def _rgb_distance(c1: Any, c2: Any) -> float:
    r1, g1, b1, _ = mcolors.to_rgba(c1)
    r2, g2, b2, _ = mcolors.to_rgba(c2)
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def _is_neutral_gray(color: Any) -> bool:
    r, g, b, _ = mcolors.to_rgba(color)
    return (max(r, g, b) - min(r, g, b)) < 0.06


def _is_pure_white(color: Any) -> bool:
    r, g, b, a = mcolors.to_rgba(color)
    return a > 0.99 and r > 0.99 and g > 0.99 and b > 0.99


def _tint_with_white(color: str, strength: float = 0.10) -> tuple[float, float, float, float]:
    r, g, b, _ = mcolors.to_rgba(color)
    return (
        1.0 - strength * (1.0 - r),
        1.0 - strength * (1.0 - g),
        1.0 - strength * (1.0 - b),
        1.0,
    )


def _points_from_size(size: Any) -> float:
    if isinstance(size, (int, float)):
        return float(size)
    return float(FontProperties(size=size).get_size_in_points())


def _enforce_axis_tick_font_floor(ax: maxes.Axes, min_font_pt: float) -> None:
    """Ensure current and lazily materialized major/minor tick labels meet ``min_font_pt``."""
    for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        default_ls = plt.rcParams.get(f"{axis_name}tick.labelsize", 10.0)
        for which, kw_attr in (("major", "_major_tick_kw"), ("minor", "_minor_tick_kw")):
            kw = getattr(axis, kw_attr, {})
            cur_ls = kw.get("labelsize", default_ls)
            try:
                cur_pt = _points_from_size(cur_ls)
            except Exception:
                continue
            if cur_pt < min_font_pt - 1e-6:
                axis.set_tick_params(which=which, labelsize=min_font_pt)


def apply_print_font_floor(fig: plt.Figure, *, english: bool = False) -> float:
    """Preserve at least 5.2 pt after fitting the illustration to the A4 text area.

    A small margin absorbs rounding to device pixels. Set future tick defaults
    as well as existing text, including manually positioned diagram labels.
    Apply again after translation, since fitting English text may reduce sizes.
    """
    width, height = fig.get_size_inches()
    floor = 5.22 * max(width / (180 / 25.4), height / (220 / 25.4))
    for ax in fig.axes:
        _enforce_axis_tick_font_floor(ax, floor)
    for artist in fig.findobj(mtext.Text):
        if english:
            # Mathtext cannot use a fallback face for symbols outside the math span.
            mixed = "$" in artist.get_text() and re.search(r"[①-⑳]", artist.get_text())
            artist.set_fontfamily(["DejaVu Sans"] if mixed else _PRINT_SANS)
        if artist.get_fontsize() < floor:
            artist.set_fontsize(floor)
    return float(floor)


# Use an installed narrow face for long English labels. DejaVu Sans ships
# with Matplotlib and covers symbols missing from the primary family.
_INSTALLED_FACES = {face.name for face in fm.fontManager.ttflist}
_PRINT_SANS = [face for face in ("Arial Narrow", "Liberation Sans Narrow",
                                "Roboto Condensed", "Arial") if face in _INSTALLED_FACES] + ["DejaVu Sans"]


def prepare_print_layout(fig: plt.Figure, *, concept: bool) -> None:
    """Allocate room for labels before rasterization. Keep the data limits intact."""
    width, height = fig.get_size_inches()
    # Protect the aspect ratio of tall figures. Most diagrams are wide and
    # have one axis with no tick labels, leaving large unused side margins.
    fig.set_size_inches(width, max(height, min(height * (1.34 if concept else 1.21), width * 1.13)))
    if concept and len(fig.axes) == 1:
        ax = fig.axes[0]
        box = ax.get_position()
        if box.width < 0.90:
            ax.set_position([0.027, box.y0, 0.946, box.height])
    apply_print_font_floor(fig)


def _find_dual_axis_pairs(fig: plt.Figure) -> list[tuple[maxes.Axes, maxes.Axes]]:
    """Identify ``(ax_left, ax_right)`` dual-y (``twinx``) pairs on ``fig``."""
    all_axes = [
        ax
        for ax in _iter_all_axes(fig)
        if ax.get_visible() and ax.axison and not _is_colorbar_axes(ax) and ax.name != "polar"
    ]
    right_axes = [ax for ax in all_axes if _is_right_twin(ax)]
    left_axes = [ax for ax in all_axes if not _is_right_twin(ax)]

    pairs: list[tuple[maxes.Axes, maxes.Axes]] = []
    for ax_r in right_axes:
        rb = ax_r.get_position().bounds
        best_left: maxes.Axes | None = None
        for ax_l in left_axes:
            lb = ax_l.get_position().bounds
            same_box = all(abs(a - b) <= 1e-2 for a, b in zip(lb, rb))
            if same_box:
                best_left = ax_l
                if ax_l.get_shared_x_axes().joined(ax_l, ax_r):
                    break
        if best_left is not None:
            pairs.append((best_left, ax_r))
    return pairs


def _active_y_tick_colors(ax: maxes.Axes, *, side: str) -> tuple[Any | None, Any | None]:
    """Return ``(label_rgba, tickmark_rgba)`` for the active side ('left' or 'right') of ``ax``."""
    label_attr = "label1" if side == "left" else "label2"
    tick_attr = "tick1line" if side == "left" else "tick2line"

    label_rgba = None
    tick_rgba = None
    for tk in ax.yaxis.get_major_ticks():
        lbl = getattr(tk, label_attr, None)
        if lbl is not None and lbl.get_visible() and lbl.get_text().strip():
            label_rgba = mcolors.to_rgba(lbl.get_color())
            break
    for tk in ax.yaxis.get_major_ticks():
        line = getattr(tk, tick_attr, None)
        if line is not None and line.get_visible():
            tick_rgba = mcolors.to_rgba(line.get_color())
            break

    kw = getattr(ax.yaxis, "_major_tick_kw", {})
    if label_rgba is None:
        raw = kw.get("labelcolor", kw.get("color", plt.rcParams.get("ytick.color", "black")))
        label_rgba = mcolors.to_rgba(raw)
    if tick_rgba is None:
        raw = kw.get("color", plt.rcParams.get("ytick.color", "black"))
        tick_rgba = mcolors.to_rgba(raw)
    return label_rgba, tick_rgba


CJK_FONTS: tuple[str, ...] = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti TC",
    "STHeiti",
    "Songti SC",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "SimHei",
    "DejaVu Sans",
)

_SYSTEM_CJK_FONTS_REGISTERED: bool = False
_REGISTERED_SYSTEM_CJK_PATHS: list[str] = []
_PINGFANG_PREFERS_600: bool | None = None


def register_system_cjk_fonts() -> list[str]:
    """Idempotently register all faces of macOS MobileAsset PingFang.ttc with Matplotlib.

    macOS Sequoia stores ``PingFang.ttc`` (containing ``PingFang SC`` across 24 faces)
    under ``/System/Library/AssetsV2/com_apple_MobileAsset_Font*/**/PingFang.ttc``,
    outside Matplotlib's default font discovery directories. Safe no-op on Linux/Windows.
    """
    global _SYSTEM_CJK_FONTS_REGISTERED, _REGISTERED_SYSTEM_CJK_PATHS, _PINGFANG_PREFERS_600
    if _SYSTEM_CJK_FONTS_REGISTERED:
        return list(_REGISTERED_SYSTEM_CJK_PATHS)

    registered: list[str] = []
    assets_root = Path("/System/Library/AssetsV2")
    try:
        if assets_root.is_dir():
            from matplotlib.ft2font import FT2Font

            candidates = sorted(
                assets_root.glob("com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc")
            )
            if not candidates:
                candidates = sorted(
                    assets_root.glob("com_apple_MobileAsset_Font*/**/PingFang.ttc")
                )
            existing_keys = {
                (str(Path(f.fname)), f.name, f.style, f.weight)
                for f in fm.fontManager.ttflist
                if getattr(f, "fname", None)
            }
            seen_paths: set[str] = set()
            added_any = False
            for font_path in candidates:
                resolved = str(font_path)
                if resolved in seen_paths or not font_path.is_file():
                    continue
                seen_paths.add(resolved)
                try:
                    num_faces = FT2Font(resolved).num_faces
                    for face_idx in range(num_faces):
                        try:
                            face = FT2Font(resolved, face_index=face_idx)
                        except TypeError:
                            if face_idx == 0 and hasattr(fm.fontManager, "addfont"):
                                fm.fontManager.addfont(resolved)
                                added_any = True
                            break
                        prop = fm.ttfFontProperty(face)
                        key = (resolved, prop.name, prop.style, prop.weight)
                        if key not in existing_keys:
                            fm.fontManager.ttflist.append(prop)
                            existing_keys.add(key)
                            added_any = True
                    registered.append(resolved)
                except (OSError, RuntimeError, TypeError):
                    continue
            if added_any:
                _PINGFANG_PREFERS_600 = None
                cache_fn = getattr(fm.fontManager, "_findfont_cached", None)
                if callable(getattr(cache_fn, "cache_clear", None)):
                    cache_fn.cache_clear()
    except (OSError, RuntimeError, ImportError):
        pass

    _REGISTERED_SYSTEM_CJK_PATHS = registered
    _SYSTEM_CJK_FONTS_REGISTERED = True
    return list(_REGISTERED_SYSTEM_CJK_PATHS)


def resolve_cjk_font() -> str:
    """Resolve the highest-priority installed CJK sans-serif font family."""
    register_system_cjk_fonts()
    available = {f.name for f in fm.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            return name
    return "DejaVu Sans"


# Register eagerly on import so concept_part* and audit_figure_layout automatically see PingFang SC
register_system_cjk_fonts()


def _pingfang_prefers_600() -> bool:
    """Return True when PingFang SC is installed with weight 600 and without 700/bold."""
    global _PINGFANG_PREFERS_600
    register_system_cjk_fonts()
    if _PINGFANG_PREFERS_600 is None:
        weights = {
            f.weight
            for f in fm.fontManager.ttflist
            if f.name == "PingFang SC" and f.style == "normal"
        }
        has_bold = (700 in weights) or ("bold" in weights)
        has_600 = (600 in weights) or ("semibold" in weights)
        _PINGFANG_PREFERS_600 = bool(weights) and (not has_bold) and has_600
    return _PINGFANG_PREFERS_600


def _resolve_bold_weight() -> str | int:
    """Return 600 when PingFang SC is active primary font (lacking 700), else 'bold'."""
    sans = plt.rcParams.get("font.sans-serif", [])
    primary = sans if isinstance(sans, str) else (str(sans[0]) if sans else "")
    if primary == "PingFang SC" and _pingfang_prefers_600():
        return 600
    return "bold"


def _rgba_hex(rgba: Any) -> str:
    return mcolors.to_hex(mcolors.to_rgba(rgba), keep_alpha=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def configure_quant_rcparams(*, base_font_pt: float = 9.8) -> None:
    """Configure warm academic paper ``matplotlib.rcParams`` shared by Part 1 & Part 2.

    Uses ``plt.rcParams.update(...)`` so ``scripts/make_figures_en.py`` can
    intercept ``font.sans-serif`` cleanly for English figure builds.
    """
    register_system_cjk_fonts()
    if base_font_pt < DEFAULT_MIN_FONT_PT:
        raise ValueError(f"base_font_pt must be >= {DEFAULT_MIN_FONT_PT}, got {base_font_pt}")
    tick_pt = max(DEFAULT_MIN_FONT_PT, round(base_font_pt - 0.8, 2))
    plt.rcParams.update({
        "font.sans-serif": [
            "PingFang SC",
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "DejaVu Sans",
        ],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "text.color": INK_DARK,
        "axes.labelcolor": INK_DARK,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.9,
        "axes.axisbelow": True,
        "xtick.color": "#3A3F45",
        "ytick.color": "#3A3F45",
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.72,
        "legend.facecolor": LEGEND_BG,
        "legend.edgecolor": LEGEND_EDGE,
        "legend.framealpha": 0.94,
        "figure.facecolor": PAPER_BG,
        "axes.facecolor": PANEL_BG,
        "font.size": base_font_pt,
        "axes.titlesize": round(base_font_pt + 0.8, 2),
        "axes.labelsize": base_font_pt,
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
    })


def finalize_figure(
    fig: plt.Figure,
    axes: Any = None,
    *,
    min_font_pt: float = 8.0,
    remove_top_right_spines: bool = True,
    grid_alpha: float = 0.28,
) -> plt.Figure:
    """Apply unified academic framing, warm grid, and minimum font-size floor.

    Specifically:
    1. Removes harsh top/right black box spines on every Cartesian axis
       (including ``twinx`` right axes, where ``top``, ``left``, and ``bottom``
       are hidden while the ``right`` spine stays visible). Framed heatmaps,
       colorbars, and polar plots keep their outer boundary softened to
       ``SPINE_COLOR``.
    2. Softens neutral default spines (such as harsh ``#000000``) to
       ``SPINE_COLOR`` while preserving color-coded dual-axis spines set by
       :func:`style_dual_axis` (regardless of call order).
    3. Applies warm paper background (``PANEL_BG``) and dashed ``GRID_COLOR``
       gridlines behind data (``axisbelow=True``) with ``alpha=grid_alpha``
       (respecting single-axis bar-chart grids and avoiding competing grids on
       ``twinx`` or heatmap axes).
    4. Enforces ``fontsize >= min_font_pt`` across every tick parameter,
       tick label, axis label, subplot title, figure suptitle, legend entry,
       legend title, annotation, and inset-axes text artist.

    Returns ``fig`` for drop-in chaining compatibility.
    """
    if min_font_pt <= 0:
        raise ValueError(f"min_font_pt must be positive, got {min_font_pt}")
    if not (0.0 <= grid_alpha <= 1.0):
        raise ValueError(f"grid_alpha must be within [0.0, 1.0], got {grid_alpha}")

    if _is_pure_white(fig.get_facecolor()):
        fig.set_facecolor(PAPER_BG)

    target_axes = _normalize_axes(fig, axes)

    for ax in target_axes:
        if not ax.axison:
            continue

        is_polar = ax.name == "polar"
        is_framed = _is_framed_image_axes(ax)
        is_right = _is_right_twin(ax)
        is_top = _is_top_twin(ax)

        if not _is_colorbar_axes(ax):
            ax.set_axisbelow(True)

        # Warm paper panel surface on standard opaque Cartesian axes
        if not is_right and not is_top and not is_framed and ax.patch.get_visible():
            if _is_pure_white(ax.get_facecolor()):
                ax.set_facecolor(PANEL_BG)

        # Spine cleanup
        if remove_top_right_spines and not is_polar and not is_framed:
            if is_right:
                for side in ("top", "left", "bottom"):
                    if side in ax.spines:
                        ax.spines[side].set_visible(False)
                if "right" in ax.spines:
                    ax.spines["right"].set_visible(True)
            elif is_top:
                for side in ("bottom", "left", "right"):
                    if side in ax.spines:
                        ax.spines[side].set_visible(False)
                if "top" in ax.spines:
                    ax.spines["top"].set_visible(True)
            else:
                if "top" in ax.spines:
                    ax.spines["top"].set_visible(False)
                if "right" in ax.spines:
                    ax.spines["right"].set_visible(False)

        # Soften neutral harsh black spines while preserving color-coded spines
        for spine in ax.spines.values():
            if not spine.get_visible():
                continue
            if getattr(spine, "_quant_color_coded", False):
                continue
            if _is_neutral_gray(spine.get_edgecolor()):
                spine.set_edgecolor(SPINE_COLOR)
                if float(spine.get_linewidth()) <= 1.0:
                    spine.set_linewidth(0.9)

        # Warm academic grid (skip twinx, colorbars, heatmaps/images)
        if not is_right and not is_top and not is_framed:
            if grid_alpha <= 0.0:
                ax.grid(False)
            elif is_polar:
                ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.65, alpha=grid_alpha)
            else:
                x_on = bool(getattr(ax.xaxis, "_major_tick_kw", {}).get("gridOn", False))
                y_on = bool(getattr(ax.yaxis, "_major_tick_kw", {}).get("gridOn", False))
                if x_on and not y_on:
                    grid_axis = "x"
                elif y_on and not x_on:
                    grid_axis = "y"
                else:
                    grid_axis = "both"
                ax.grid(
                    True,
                    which="major",
                    axis=grid_axis,
                    color=GRID_COLOR,
                    linestyle="--",
                    linewidth=0.65,
                    alpha=grid_alpha,
                )

        # Soften default white legend frame if present
        leg = ax.get_legend()
        if leg is not None:
            frame = leg.get_frame()
            if frame is not None and _is_pure_white(frame.get_facecolor()):
                frame.set_facecolor(LEGEND_BG)
                frame.set_edgecolor(LEGEND_EDGE)

        # Enforce tick-parameter font floor (covers future lazy ticks on draw)
        _enforce_axis_tick_font_floor(ax, min_font_pt)

    # Enforce minimum font floor across all Text artists
    text_artists: list[mtext.Text] = []
    if axes is None:
        text_artists.extend(fig.findobj(mtext.Text))
    else:
        seen_ids: set[int] = set()
        for ax in target_axes:
            for txt in ax.findobj(mtext.Text):
                if id(txt) not in seen_ids:
                    seen_ids.add(id(txt))
                    text_artists.append(txt)
        sup = getattr(fig, "_suptitle", None)
        if sup is not None and id(sup) not in seen_ids:
            seen_ids.add(id(sup))
            text_artists.append(sup)

    bold_weight = _resolve_bold_weight()
    for txt in text_artists:
        if float(txt.get_fontsize()) < min_font_pt - 1e-6:
            txt.set_fontsize(min_font_pt)
        if bold_weight != "bold" and txt.get_fontweight() in ("bold", 700, "700"):
            txt.set_fontweight(bold_weight)

    return fig


def add_takeaway_suptitle(
    fig: plt.Figure,
    text: str,
    *,
    fontsize: float = 11.5,
    y: float = 0.985,
    max_chars_per_line: int = 58,
) -> mtext.Text:
    """Add a plain-language takeaway headline at the top of ``fig``.

    Automatically wraps long English, Chinese, or mixed EN/ZH headlines so
    they never clip off the left/right canvas edges, while keeping ASCII words
    and inline ``$...$`` mathtext expressions intact.

    Parameters
    ----------
    fig:
        Target matplotlib ``Figure``.
    text:
        Concise takeaway message stating what the reader should learn from
        the figure in one glance.
    fontsize:
        Headline font size in points (default ``11.5``).
    y:
        Vertical position in figure-fraction coordinates (default ``0.985``).
    max_chars_per_line:
        Maximum visual column budget per line (ASCII glyph = 1.0 col, CJK
        fullwidth glyph = 1.8 cols; default ``58``).

    Returns
    -------
    matplotlib.text.Text
        The created figure suptitle artist (``fig._suptitle``).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Takeaway suptitle text must be a non-empty string.")
    if fontsize <= 0:
        raise ValueError(f"fontsize must be positive, got {fontsize}")

    wrapped = _wrap_bilingual_text(text.strip(), max_chars_per_line=max_chars_per_line)
    effective_fs = max(float(fontsize), DEFAULT_MIN_FONT_PT)
    return fig.suptitle(
        wrapped,
        fontsize=effective_fs,
        fontweight=_resolve_bold_weight(),
        color=INK_DARK,
        y=y,
        va="top",
        ha="center",
        linespacing=1.22,
    )


def add_better_corner(
    ax: plt.Axes,
    direction: str,
    label: str | None = None,
    *,
    color: str = "#1F6F5C",
    fontsize: float = 8.5,
    xy: tuple[float, float] | None = None,
    alpha: float = 0.92,
) -> mtext.Text:
    """Draw a subtle, high-contrast directional badge showing which way is better.

    Supported ``direction`` values:
    ``"up-left"``, ``"up-right"``, ``"down-left"``, ``"down-right"``,
    ``"up"``, ``"down"``, ``"left"``, ``"right"``.

    When ``label`` is omitted, a concise Chinese default (e.g. ``"↖ 越左上越好"``,
    ``"↑ 越高越好"``, ``"↓ 越低越好"``) is used. When a custom ``label`` is
    provided without a leading directional arrow glyph, the matching Unicode
    arrow is automatically prepended.

    Note: avoid mixing inline ``$...$`` mathtext with Unicode arrows on the
    same line to stay compliant with ``scripts/make_figures_en.py`` text hygiene.
    """
    key = direction.strip().lower().replace("_", "-")
    if key not in _BETTER_CORNER_SPECS:
        valid = ", ".join(VALID_DIRECTIONS)
        raise ValueError(f"Invalid direction {direction!r}; expected one of: {valid}")

    # Validate color early
    mcolors.to_rgba(color)

    arrow, default_label, default_xy, ha, va = _BETTER_CORNER_SPECS[key]
    if label is None:
        badge_text = default_label
    else:
        cleaned = label.strip()
        if not cleaned:
            badge_text = default_label
        elif cleaned[0] in _ARROW_PREFIXES:
            badge_text = cleaned
        else:
            badge_text = f"{arrow} {cleaned}"

    pos_x, pos_y = default_xy if xy is None else xy
    tint_bg = _tint_with_white(color, strength=0.10)
    effective_fs = max(float(fontsize), DEFAULT_MIN_FONT_PT)

    return ax.text(
        pos_x,
        pos_y,
        badge_text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=effective_fs,
        fontweight=_resolve_bold_weight(),
        color=color,
        zorder=10,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": tint_bg,
            "edgecolor": color,
            "linewidth": 0.9,
            "alpha": alpha,
        },
    )


def style_dual_axis(
    ax_left: plt.Axes,
    ax_right: plt.Axes,
    color_left: str,
    color_right: str,
) -> tuple[plt.Axes, plt.Axes]:
    """Color-code left and right y-axis spines, tick marks, tick labels, and labels.

    Design guidance (PedRev-09):
        Prefer **stacked shared-x subplots** (e.g. ``plt.subplots(2, 1, sharex=True)``
        or a vertical ``GridSpec`` split) whenever bars and lines would visually
        collide, when a right-axis bar chart would float above a non-aligned zero
        baseline, or when more than two curves cross across opposing scales. Use
        dual y-axes only when two tightly coupled trajectories share an obvious
        inflection point on a clean canvas, and ALWAYS call ``style_dual_axis``
        so beginners can immediately bind each series to its y-axis.

    Parameters
    ----------
    ax_left:
        Primary left y-axis.
    ax_right:
        Secondary right y-axis (typically created via ``ax_left.twinx()``).
    color_left:
        Matplotlib color for ``ax_left`` spine, ticks, tick labels, and ylabel.
    color_right:
        Matplotlib color for ``ax_right`` spine, ticks, tick labels, and ylabel.

    Returns
    -------
    tuple[plt.Axes, plt.Axes]
        ``(ax_left, ax_right)`` for convenience.
    """
    # Validate colors eagerly
    mcolors.to_rgba(color_left)
    mcolors.to_rgba(color_right)

    # Ensure standard left / right y-axis placements
    ax_left.yaxis.set_label_position("left")
    ax_left.yaxis.tick_left()
    ax_right.yaxis.set_label_position("right")
    ax_right.yaxis.tick_right()

    # Left axis styling
    ax_left.yaxis.label.set_color(color_left)
    ax_left.yaxis.offsetText.set_color(color_left)
    ax_left.tick_params(axis="y", which="both", colors=color_left)
    for tk in (*ax_left.yaxis.get_major_ticks(), *ax_left.yaxis.get_minor_ticks()):
        tk.label1.set_color(color_left)
        tk.label2.set_color(color_left)
        tk.tick1line.set_color(color_left)
        tk.tick2line.set_color(color_left)

    if "left" in ax_left.spines:
        ax_left.spines["left"].set_visible(True)
        ax_left.spines["left"].set_edgecolor(color_left)
        ax_left.spines["left"].set_linewidth(1.15)
        setattr(ax_left.spines["left"], "_quant_color_coded", True)
    if "right" in ax_left.spines:
        ax_left.spines["right"].set_visible(False)
    if "top" in ax_left.spines:
        ax_left.spines["top"].set_visible(False)

    # Right axis styling
    ax_right.yaxis.label.set_color(color_right)
    ax_right.yaxis.offsetText.set_color(color_right)
    ax_right.tick_params(axis="y", which="both", colors=color_right)
    for tk in (*ax_right.yaxis.get_major_ticks(), *ax_right.yaxis.get_minor_ticks()):
        tk.label1.set_color(color_right)
        tk.label2.set_color(color_right)
        tk.tick1line.set_color(color_right)
        tk.tick2line.set_color(color_right)

    if "right" in ax_right.spines:
        ax_right.spines["right"].set_visible(True)
        ax_right.spines["right"].set_edgecolor(color_right)
        ax_right.spines["right"].set_linewidth(1.15)
        setattr(ax_right.spines["right"], "_quant_color_coded", True)
    for hidden in ("left", "top", "bottom"):
        if hidden in ax_right.spines:
            ax_right.spines[hidden].set_visible(False)

    ax_right.grid(False)
    ax_right.patch.set_visible(False)

    return ax_left, ax_right


# Explicit 24-bit RGB exemptions for continuous spectrogram / heatmap figures
# (unioned with automatic artist inspection in figure_has_continuous_raster).
RGB_EXEMPT_QUANT_PREFIXES: frozenset[str] = frozenset({
    "fig02_",
    "fig16_",
    "fig32_",
    "fig51_",
    "fig71_",
})

_CONTINUOUS_RASTER_ARTIST_TYPES: frozenset[str] = frozenset({
    "AxesImage",
    "BboxImage",
    "FigureImage",
    "NonUniformImage",
    "PcolorImage",
    "QuadMesh",
    "PolyQuadMesh",
    "TriMesh",
    "QuadContourSet",
    "TriContourSet",
})


def figure_has_continuous_raster(
    fig: plt.Figure,
    filename: str | Path | None = None,
) -> bool:
    """Return ``True`` if ``fig`` should stay 24-bit ``RGB`` rather than 256-color ``P``.

    Exempts any figure matching ``RGB_EXEMPT_QUANT_PREFIXES`` (``fig02``, ``fig16``,
    ``fig32``, ``fig51``, ``fig71``) as well as any figure containing ``imshow``,
    ``pcolormesh``, ``contourf``, ``tripcolor``, or ``colorbar`` artists so smooth
    spectrograms and continuous heatmaps never exhibit palette banding.
    """
    if filename is not None:
        base = Path(filename).name
        if any(base.startswith(prefix) for prefix in RGB_EXEMPT_QUANT_PREFIXES):
            return True

    for ax in _iter_all_axes(fig):
        if _is_colorbar_axes(ax) or len(ax.images) > 0:
            return True
        if any(c.__class__.__name__ in _CONTINUOUS_RASTER_ARTIST_TYPES for c in ax.collections):
            return True
        if any(ch.__class__.__name__ in _CONTINUOUS_RASTER_ARTIST_TYPES for ch in ax.get_children()):
            return True
    return False


def save_figure_png(
    fig: plt.Figure,
    path: str | Path,
    *,
    dpi: int = 160,
    metadata: Mapping[str, str] | None = None,
    tight: bool = True,
    facecolor: str | None = None,
    close: bool = False,
    palette_quantize: bool | str = False,
) -> Path:
    """Save a matplotlib figure as compact RGB/P PNG with guaranteed DPI and exact ``tEXt`` metadata.

    Guarantees properties required by ``scripts/portable_figure_report_checks.py``,
    ``scripts/make_figures_en.py``, and the PDF size budget:
    1. PNG ``pHYs`` resolution is ALWAYS preserved at ``dpi=(dpi, dpi)`` — even
       after Pillow post-processing (fixing the Part-1 bug where ``img.save``
       dropped DPI metadata).
    2. When ``metadata`` is provided, the saved PNG carries ONLY the exact
       ``tEXt`` keys supplied in ``metadata`` (stripping matplotlib's unsolicited
       ``Software`` chunk so strict provenance key-set checks pass), while calling
       ``fig.savefig``, ``PIL.Image.open``, and ``PIL.Image.Image.save`` through
       standard entrypoints so ``scripts/make_figures_en.py`` hooks intercept them.
    3. ``RGBA`` renders are converted to compact ``RGB`` (compositing onto the
       opaque paper background if any pixel has ``alpha < 255``, otherwise direct
       ``.convert("RGB")``), optionally quantized to an adaptive 256-color palette
       (``dither=Image.Dither.NONE``) for line/bar/scatter plots when
       ``palette_quantize="auto"`` or ``True`` (exempting continuous spectrogram
       and heatmap figures in ``"auto"`` mode), and written with
       ``optimize=True, compress_level=9``.

    Parameters
    ----------
    fig:
        Matplotlib ``Figure`` to render.
    path:
        Output ``.png`` path. Parent directories are created automatically.
    dpi:
        Target raster resolution in dots per inch (default ``160``).
    metadata:
        Optional mapping of PNG ``tEXt`` key/value strings (e.g.
        ``FigureFilename``, ``SourceScript``, ``SourceScriptSHA256``,
        ``NumericalReportDigest``, etc.).
    tight:
        If ``True`` (default), passes ``bbox_inches="tight"`` to ``fig.savefig``.
    facecolor:
        Figure background fill color (defaults to ``PAPER_BG``).
    close:
        If ``True``, closes ``fig`` after ``fig.savefig`` finishes.
    palette_quantize:
        ``False`` (default) keeps 24-bit ``RGB``; ``True`` forces 256-color
        adaptive palette quantization (``dither=NONE``); ``"auto"`` enables
        256-color quantization on line/bar/scatter plots while keeping
        ``imshow`` / ``pcolormesh`` / ``contourf`` and ``RGB_EXEMPT_QUANT_PREFIXES``
        figures in 24-bit ``RGB``.

    Returns
    -------
    pathlib.Path
        Resolved destination path written.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")

    dest = Path(path)
    if isinstance(palette_quantize, bool):
        should_quantize = palette_quantize
    elif palette_quantize == "auto":
        should_quantize = not figure_has_continuous_raster(fig, dest.name)
    else:
        raise ValueError(
            f"palette_quantize must be bool or 'auto', got {palette_quantize!r}"
        )

    pnginfo: PngImagePlugin.PngInfo | None = None
    if metadata is not None:
        pnginfo = PngImagePlugin.PngInfo()
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError(
                    "PNG tEXt metadata keys and values must both be str; "
                    f"got ({type(key).__name__}, {type(value).__name__}) for key {key!r}"
                )
            pnginfo.add_text(key, value)

    dest.parent.mkdir(parents=True, exist_ok=True)

    effective_fc = PAPER_BG if facecolor is None else facecolor
    save_kwargs: dict[str, Any] = {
        "dpi": dpi,
        "facecolor": effective_fc,
    }
    if tight:
        save_kwargs["bbox_inches"] = "tight"

    fig.savefig(dest, **save_kwargs)
    if close:
        plt.close(fig)

    r_f, g_f, b_f, a_f = mcolors.to_rgba(effective_fc)
    if a_f < 1.0:
        r_f, g_f, b_f, _ = mcolors.to_rgba(PAPER_BG)
    bg_rgba = (int(round(r_f * 255)), int(round(g_f * 255)), int(round(b_f * 255)), 255)

    with Image.open(dest) as img:
        img.load()
        out_img: Image.Image = img
        if img.mode == "RGBA":
            alpha_min, _ = img.getchannel("A").getextrema()
            if alpha_min == 255:
                out_img = img.convert("RGB")
            else:
                backdrop = Image.new("RGBA", img.size, bg_rgba)
                out_img = Image.alpha_composite(backdrop, img).convert("RGB")
        elif img.mode == "LA":
            rgba = img.convert("RGBA")
            alpha_min, _ = rgba.getchannel("A").getextrema()
            if alpha_min == 255:
                out_img = rgba.convert("RGB")
            else:
                backdrop = Image.new("RGBA", rgba.size, bg_rgba)
                out_img = Image.alpha_composite(backdrop, rgba).convert("RGB")

        if should_quantize:
            rgb_img = out_img if out_img.mode == "RGB" else out_img.convert("RGB")
            quantize_method = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT")
            dither_none = getattr(getattr(Image, "Dither", Image), "NONE")
            out_img = rgb_img.quantize(
                colors=256,
                method=quantize_method,
                dither=dither_none,
            )

        pil_save_kwargs: dict[str, Any] = {
            "dpi": (dpi, dpi),
            "optimize": True,
            "compress_level": 9,
        }
        if pnginfo is not None:
            pil_save_kwargs["pnginfo"] = pnginfo
        out_img.save(dest, **pil_save_kwargs)

    return dest


def audit_figure_typography(
    fig: plt.Figure,
    *,
    min_font_pt: float = 7.8,
) -> list[str]:
    """Programmatically validate typography, takeaway suptitle, and dual-axis colors.

    Designed for direct use inside ``scripts/quality_check.py`` and CI tests.
    Returns a list of human-readable issue strings (empty list == PASS).

    Checks performed:
    1. **Takeaway suptitle**: ``fig._suptitle`` exists, is visible, and has
       non-empty stripped text.
    2. **Minimum font-size floor**: every visible, non-empty ``Text`` artist
       (including tick labels, axis labels, titles, suptitle, annotations,
       legends, and inset axes) satisfies ``fontsize >= min_font_pt``.
    3. **Dual-axis color matching**: for every ``twinx`` pair on ``fig``,
       left and right y-axis tick labels use visually distinct colors, each
       side's tick labels match its own y-axis label and spine color, and
       tick marks match tick labels.
    """
    if min_font_pt <= 0:
        raise ValueError(f"min_font_pt must be positive, got {min_font_pt}")

    issues: list[str] = []

    # Materialize lazy tick labels & layouts if a canvas is attached
    if fig.canvas is not None:
        fig.canvas.draw()

    # 1. Check fig._suptitle presence and non-emptiness
    suptitle = getattr(fig, "_suptitle", None)
    if (
        suptitle is None
        or not suptitle.get_visible()
        or not suptitle.get_text().strip()
    ):
        issues.append(
            "missing-suptitle: figure has no visible non-empty takeaway suptitle (fig._suptitle)"
        )

    # 2. Check minimum font size across all truly visible non-empty Text artists
    hidden_text_ids: set[int] = set()
    for ax in _iter_all_axes(fig):
        if not ax.get_visible():
            for t in ax.findobj(mtext.Text):
                hidden_text_ids.add(id(t))
            continue
        if not ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                for t in axis.findobj(mtext.Text):
                    hidden_text_ids.add(id(t))
        else:
            for axis in (ax.xaxis, ax.yaxis):
                if not axis.get_visible():
                    for t in axis.findobj(mtext.Text):
                        hidden_text_ids.add(id(t))
    for leg in fig.findobj(mlegend.Legend):
        if not leg.get_visible():
            for t in leg.findobj(mtext.Text):
                hidden_text_ids.add(id(t))

    seen_text_ids: set[int] = set()
    for txt in fig.findobj(mtext.Text):
        if id(txt) in seen_text_ids or id(txt) in hidden_text_ids:
            continue
        seen_text_ids.add(id(txt))
        if not txt.get_visible():
            continue
        alpha = txt.get_alpha()
        if alpha is not None and float(alpha) <= 0.0:
            continue
        raw = txt.get_text()
        if not raw or not raw.strip():
            continue
        fs = float(txt.get_fontsize())
        if fs < min_font_pt - 1e-6:
            snippet = raw.replace("\n", " / ").strip()
            if len(snippet) > 40:
                snippet = snippet[:37] + "..."
            issues.append(
                f"small-font: {snippet!r} has fontsize={fs:.2f}pt < {min_font_pt:.2f}pt"
            )

    # 3. Check dual-axis (twinx) tick/label/spine color matching
    for idx, (ax_l, ax_r) in enumerate(_find_dual_axis_pairs(fig)):
        pair_tag = f"dual-axis[{idx}]"
        l_tick_rgba, l_mark_rgba = _active_y_tick_colors(ax_l, side="left")
        r_tick_rgba, r_mark_rgba = _active_y_tick_colors(ax_r, side="right")

        if _rgb_distance(l_tick_rgba, r_tick_rgba) < 0.05:
            issues.append(
                f"{pair_tag}: left and right y-axis tick labels share the same color "
                f"({_rgba_hex(l_tick_rgba)} vs {_rgba_hex(r_tick_rgba)}); "
                "call style_dual_axis() to color-code both axes"
            )

        if _rgb_distance(l_tick_rgba, l_mark_rgba) > 0.05:
            issues.append(
                f"{pair_tag}: left tick mark color ({_rgba_hex(l_mark_rgba)}) "
                f"does not match left tick label color ({_rgba_hex(l_tick_rgba)})"
            )
        if _rgb_distance(r_tick_rgba, r_mark_rgba) > 0.05:
            issues.append(
                f"{pair_tag}: right tick mark color ({_rgba_hex(r_mark_rgba)}) "
                f"does not match right tick label color ({_rgba_hex(r_tick_rgba)})"
            )

        if ax_l.get_ylabel().strip():
            l_lbl_rgba = mcolors.to_rgba(ax_l.yaxis.label.get_color())
            if _rgb_distance(l_tick_rgba, l_lbl_rgba) > 0.05:
                issues.append(
                    f"{pair_tag}: left tick label color ({_rgba_hex(l_tick_rgba)}) "
                    f"does not match left ylabel color ({_rgba_hex(l_lbl_rgba)})"
                )
        if ax_r.get_ylabel().strip():
            r_lbl_rgba = mcolors.to_rgba(ax_r.yaxis.label.get_color())
            if _rgb_distance(r_tick_rgba, r_lbl_rgba) > 0.05:
                issues.append(
                    f"{pair_tag}: right tick label color ({_rgba_hex(r_tick_rgba)}) "
                    f"does not match right ylabel color ({_rgba_hex(r_lbl_rgba)})"
                )

        if "left" in ax_l.spines and ax_l.spines["left"].get_visible():
            l_sp_rgba = mcolors.to_rgba(ax_l.spines["left"].get_edgecolor())
            if _rgb_distance(l_tick_rgba, l_sp_rgba) > 0.05:
                issues.append(
                    f"{pair_tag}: left spine color ({_rgba_hex(l_sp_rgba)}) "
                    f"does not match left tick label color ({_rgba_hex(l_tick_rgba)})"
                )
        if "right" in ax_r.spines and ax_r.spines["right"].get_visible():
            r_sp_rgba = mcolors.to_rgba(ax_r.spines["right"].get_edgecolor())
            if _rgb_distance(r_tick_rgba, r_sp_rgba) > 0.05:
                issues.append(
                    f"{pair_tag}: right spine color ({_rgba_hex(r_sp_rgba)}) "
                    f"does not match right tick label color ({_rgba_hex(r_tick_rgba)})"
                )

    return issues
