#!/usr/bin/env python3
"""Generate all 169 English figures into figures_en/ non-destructively.

Runs all 7 deterministic Chinese figure scripts in-process while:
1. Redirecting all figure output paths from figures/ -> figures_en/ and all
   report writes to an isolated temporary directory (zero edits to figures/ or reports/).
2. Translating every matplotlib Text artist, legend label, and tick label via
   scripts/figure_en_translations.json with clean English sans-serif typography
   (Helvetica Neue / Arial / DejaVu Sans fallback for math/arrow Unicode symbols).
3. Applying conservative font-size scaling when an English string is significantly
   longer than its Chinese source inside flowchart boxes or tight labels.
4. Enforcing ZERO remaining CJK or fullwidth characters before saving, preserving
   256-color quantization for concept diagrams, and embedding provenance metadata.

Usage (from repository root):
    .venv/bin/python scripts/make_figures_en.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import runpy
import sys
import tempfile
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.category as mcat
import matplotlib.container as mcontainer
import matplotlib.font_manager as fm
from matplotlib.ft2font import FT2Font
import matplotlib.legend as mlegend
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.ticker as mticker
from PIL import Image, PngImagePlugin
import warnings

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENGLISH_SANS_FONTS = ["Helvetica Neue", "Arial", "DejaVu Sans"]
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
MATH_SPAN_RE = re.compile(r"(?<!\\)\$(?:\\.|[^\\$])*\$")
TEXT_IN_MATH_RE = re.compile(r"\\text\{([^}]*)\}")
UNICODE_ARROW_RE = re.compile(r"[↓↑→←↔]")
ASCII_ARROW_RE = re.compile(r"(?:(?:^|[\s(\[])->(?:$|[\s)\]])|(?:^|[\s(\[])<-(?:$|[\s)\]])|<->)")

LATEX_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathcal|mathit|mathsf|mathtt|mathbb|boldsymbol|"
    r"textbf|textit|textrm|textsf|text|operatorname|widehat|widetilde|"
    r"hat|bar|tilde|vec|overline|underline|frac|left|right|big|Big|bigg|Bigg)\b"
)
LATEX_ESCAPED_RE = re.compile(r"\\[%_&#{}]")
LATEX_SPACE_RE = re.compile(r"\\[,;:! ]")
LATEX_SYMBOL_RE = re.compile(r"\\[A-Za-z]+")

SNAP_BOLD_WEIGHT_STRS = frozenset({"semibold", "demibold", "demi", "medium", "500", "600"})
SNAP_BOLD_WEIGHT_INTS = frozenset({500, 600})
WEIGHT_RC_KEYS = (
    "font.weight",
    "axes.titleweight",
    "axes.labelweight",
    "figure.titleweight",
    "figure.labelweight",
)

FIGURE_SCRIPTS = (
    "scripts/make_quant_part1.py",
    "scripts/make_quant_part2.py",
    "scripts/concept_part1.py",
    "scripts/concept_part2.py",
    "scripts/concept_part3.py",
    "scripts/concept_part4.py",
    "scripts/concept_part5.py",
)

TRANSLATIONS_PATH = ROOT / "scripts" / "figure_en_translations.json"
FIGURES_ZH_DIR = (ROOT / "figures").resolve()
FIGURES_EN_DIR = (ROOT / "figures_en").resolve()


def _load_primary_charmap() -> set[int] | None:
    try:
        font_path = fm.findfont(
            fm.FontProperties(family=ENGLISH_SANS_FONTS[0]),
            fallback_to_default=False,
        )
        return set(FT2Font(font_path).get_charmap().keys())
    except Exception:
        return None


PRIMARY_CHARMAP = _load_primary_charmap()


def _needs_unicode_fallback(text: str) -> bool:
    if PRIMARY_CHARMAP is None or not text:
        return False
    outside = MATH_SPAN_RE.sub("", text)
    parts = [outside]
    for m in MATH_SPAN_RE.finditer(text):
        for tm in TEXT_IN_MATH_RE.finditer(m.group(0)):
            parts.append(tm.group(1))
    for part in parts:
        for ch in part:
            if ch in ("\n", "\r", "\t"):
                continue
            if ord(ch) > 127 and ord(ch) not in PRIMARY_CHARMAP:
                return True
    return False


def _is_snappable_weight(weight: object) -> bool:
    if isinstance(weight, int):
        return weight in SNAP_BOLD_WEIGHT_INTS
    if isinstance(weight, str):
        return weight.strip().lower() in SNAP_BOLD_WEIGHT_STRS
    return False


def _apply_text_typography(artist: mtext.Text, text: str) -> None:
    """Snap unsupported intermediate font weights to bold and pick glyph-safe fontfamily."""
    if _is_snappable_weight(artist.get_fontweight()):
        artist.set_fontweight("bold")
    if _needs_unicode_fallback(text):
        artist.set_fontfamily("DejaVu Sans")
    else:
        artist.set_fontfamily(ENGLISH_SANS_FONTS)


def _sanitize_fullwidth_punct(text: str) -> str:
    trans = str.maketrans({
        "（": "(",
        "）": ")",
        "：": ": ",
        "，": ", ",
        "、": ", ",
        "；": "; ",
        "～": "~",
        "。": ".",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "！": "!",
        "？": "?",
        "　": " ",
    })
    return text.translate(trans)


def _unwrap_soft_cjk(s: str) -> str:
    """Normalize soft line breaks and CJK-adjacent spacing so re-wrapped titles still match."""
    t = re.sub(r"\s+", " ", s.strip())
    return re.sub(
        r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+"
        r"|\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])",
        "",
        t,
    )


class Translator:
    def __init__(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.exact: dict[str, str] = dict(payload.get("exact", {}))
        self.unwrapped_exact: dict[str, str] = {}
        self.unwrapped_key_map: dict[str, str] = {}
        for k, v in self.exact.items():
            uk = _unwrap_soft_cjk(k)
            if uk not in self.unwrapped_exact:
                self.unwrapped_exact[uk] = v
                self.unwrapped_key_map[uk] = k
        self.overrides: dict[str, dict[str, str]] = payload.get("figure_overrides", {})
        self.used_exact: set[str] = set()
        self.used_overrides: set[tuple[str, str]] = set()
        self.table_sha256_full = hashlib.sha256(path.read_bytes()).hexdigest()
        self.table_sha256 = self.table_sha256_full[:16]
        self.script_sha256_full = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.script_sha256 = self.script_sha256_full[:16]

    def translate(self, text: str, fig_name: str) -> str:
        if not text:
            return text
        ov = self.overrides.get(fig_name)
        if ov and text in ov:
            self.used_overrides.add((fig_name, text))
            return ov[text]
        if text in self.exact:
            self.used_exact.add(text)
            return self.exact[text]
        stripped = text.strip()
        if stripped in self.exact:
            self.used_exact.add(stripped)
            return text.replace(stripped, self.exact[stripped], 1)
        if CJK_RE.search(text):
            # Try line-by-line fallback if multi-line string
            if "\n" in text:
                line_hits: list[str] = []
                parts: list[str] = []
                for line in text.split("\n"):
                    if line in self.exact:
                        line_hits.append(line)
                        parts.append(self.exact[line])
                    elif line.strip() in self.exact:
                        line_hits.append(line.strip())
                        parts.append(self.exact[line.strip()])
                    else:
                        parts.append(line)
                joined = "\n".join(parts)
                if not CJK_RE.search(joined):
                    self.used_exact.update(line_hits)
                    return joined
            uk = _unwrap_soft_cjk(stripped)
            if uk in self.unwrapped_exact:
                self.used_exact.add(self.unwrapped_key_map[uk])
                return self.unwrapped_exact[uk]
            no_nl = stripped.replace("\n", "")
            if no_nl in self.exact:
                self.used_exact.add(no_nl)
                return self.exact[no_nl]
            cleaned = _sanitize_fullwidth_punct(text)
            if not CJK_RE.search(cleaned):
                return cleaned
        return text

    def unused_entries(self) -> tuple[list[str], list[tuple[str, str]]]:
        unused_exact = sorted(k for k in self.exact if k not in self.used_exact)
        unused_overrides = sorted(
            (fig_name, key)
            for fig_name, mapping in self.overrides.items()
            for key in mapping
            if (fig_name, key) not in self.used_overrides
        )
        return unused_exact, unused_overrides


def _strip_latex_for_width(s: str) -> str:
    """Strip LaTeX command markup so visual width reflects rendered glyphs, not TeX syntax."""
    out = LATEX_WRAPPER_RE.sub("", s)
    out = LATEX_ESCAPED_RE.sub("x", out)
    out = LATEX_SPACE_RE.sub(" ", out)
    out = LATEX_SYMBOL_RE.sub("X", out)
    return out.translate(str.maketrans("", "", "${}^_"))


def _visual_max_line(s: str) -> float:
    cleaned = _strip_latex_for_width(s)
    best = 1.0
    for line in cleaned.split("\n"):
        w = sum(1.55 if unicodedata.east_asian_width(c) in ("W", "F") else 1.0 for c in line)
        if w > best:
            best = w
    return best


def _compute_fitted_fontsize(
    base_sz: float,
    old_text: str,
    new_text: str,
    is_concept: bool,
    min_size: float = 6.2,
) -> float:
    if not old_text or not new_text or old_text == new_text:
        return base_sz
    old_w = _visual_max_line(old_text)
    new_w = _visual_max_line(new_text)
    ratio = new_w / max(old_w, 1.0)
    if ratio > 1.10:
        floor_scale = 0.72 if is_concept else 0.78
        scale = max(floor_scale, 1.08 / ratio)
        return max(min(base_sz, min_size), base_sz * scale)
    return base_sz


def _check_text_hygiene(
    fig_name: str,
    text: str,
    untranslated: list[tuple[str, str]],
    math_violations: list[tuple[str, str, str]],
    ascii_arrow_violations: list[tuple[str, str]],
) -> None:
    if not text:
        return
    if CJK_RE.search(text):
        untranslated.append((fig_name, text))

    # Check inside $...$ spans for bare Unicode arrows, CJK, or bare en-dash
    for m in MATH_SPAN_RE.finditer(text):
        span = m.group(0)
        if UNICODE_ARROW_RE.search(span):
            math_violations.append((fig_name, "unicode-arrow-in-math", text))
            break
        if CJK_RE.search(span):
            math_violations.append((fig_name, "cjk-in-math", text))
            break
        if "–" in span:
            unwrapped = span.replace(r"\text{–}", "").replace(r"\mathrm{–}", "")
            if "–" in unwrapped:
                math_violations.append((fig_name, "bare-endash-in-math", text))
                break

    # Check mixing bare Unicode arrows with $...$ on the same rendered line
    for line in text.splitlines():
        if MATH_SPAN_RE.search(line):
            outside_line = MATH_SPAN_RE.sub("", line)
            if UNICODE_ARROW_RE.search(outside_line):
                math_violations.append((fig_name, "bare-arrow-mixed-with-math", text))
                break

    # Reject raw ASCII arrows outside $...$
    outside = MATH_SPAN_RE.sub("", text)
    if ASCII_ARROW_RE.search(outside):
        ascii_arrow_violations.append((fig_name, text))


def _main_subplot_title_artists(fig: plt.Figure, orig_text_state: dict[int, tuple[str, float]]) -> list[mtext.Text]:
    candidates: list[tuple[mtext.Text, float]] = []
    for ax in fig.get_axes():
        if ax.get_label() == "<colorbar>" or not ax.get_visible():
            continue
        pos = ax.get_position()
        if pos.width < 0.16 or pos.height < 0.16:
            continue
        title = ax.title
        if not title.get_visible() or not title.get_text().strip():
            continue
        orig_sz = orig_text_state.get(id(title), (title.get_text(), float(title.get_fontsize())))[1]
        candidates.append((title, orig_sz))
    if len(candidates) >= 2:
        max_orig = max(sz for _, sz in candidates)
        return [t for t, sz in candidates if abs(sz - max_orig) <= 1.0]
    return [t for t, _ in candidates]


def _sync_semantic_groups(
    fig: plt.Figure,
    is_concept: bool,
    orig_text_state: dict[int, tuple[str, float]],
    axis_trans_map: dict[int, dict[str, str]],
    fmt_orig_pattern: dict[int, tuple[str, str]],
) -> bool:
    """Synchronize font sizes across legends, axis ticks, and sibling subplot titles."""
    changed = False

    # 1. Legends: uniform min() fitted size per Legend, floor 7.0 pt
    for leg in fig.findobj(mlegend.Legend):
        leg_texts = [t for t in leg.get_texts() if t.get_text().strip()]
        if not leg_texts:
            continue
        orig_sizes: list[float] = []
        fitted_sizes: list[float] = []
        any_shrunk = False
        for t in leg_texts:
            cur_txt = t.get_text()
            orig_old, orig_sz = orig_text_state.get(id(t), (cur_txt, float(t.get_fontsize())))
            orig_sizes.append(orig_sz)
            cand = _compute_fitted_fontsize(orig_sz, orig_old, cur_txt, is_concept, min_size=7.0)
            fitted_sizes.append(cand)
            if cand < orig_sz - 1e-6:
                any_shrunk = True
        if any_shrunk:
            target = max(min(min(orig_sizes), 7.0), min(fitted_sizes))
            for t in leg.get_texts():
                if abs(float(t.get_fontsize()) - target) > 1e-4:
                    t.set_fontsize(target)
                    changed = True

    # 2. Axis tick labels: if any translated tick on an axis shrank, sync all sibling ticks (floor 6.6 pt)
    for ax in fig.get_axes():
        for axis, ticks in (
            (ax.xaxis, list(ax.get_xticklabels())),
            (ax.yaxis, list(ax.get_yticklabels())),
        ):
            non_empty = [t for t in ticks if t.get_text().strip()]
            if not non_empty:
                continue
            tmap = axis_trans_map.get(id(axis), {})
            fmt_pat = fmt_orig_pattern.get(id(axis))
            orig_sizes = []
            fitted_sizes = []
            any_shrunk = False
            for t in non_empty:
                cur_txt = t.get_text()
                rec = orig_text_state.get(id(t))
                orig_sz = rec[1] if rec is not None else float(t.get_fontsize())
                orig_old = tmap.get(cur_txt)
                if orig_old is None and rec is not None and rec[0] and rec[0] != cur_txt:
                    orig_old = rec[0]
                if orig_old is not None and orig_old != cur_txt:
                    cand = _compute_fitted_fontsize(orig_sz, orig_old, cur_txt, is_concept, min_size=6.6)
                elif fmt_pat is not None:
                    cand = _compute_fitted_fontsize(orig_sz, fmt_pat[0], fmt_pat[1], is_concept, min_size=6.6)
                else:
                    cand = orig_sz
                orig_sizes.append(orig_sz)
                fitted_sizes.append(cand)
                if cand < orig_sz - 1e-6:
                    any_shrunk = True
            if any_shrunk:
                target = max(min(min(orig_sizes), 6.6), min(fitted_sizes))
                for t in ticks:
                    if abs(float(t.get_fontsize()) - target) > 1e-4:
                        t.set_fontsize(target)
                        changed = True
                axis.set_tick_params(labelsize=target)

    # 3. Main subplot titles on quantitative figures: uniform min() fitted size, floor 8.5 pt
    if not is_concept:
        main_titles = _main_subplot_title_artists(fig, orig_text_state)
        if main_titles:
            orig_sizes = []
            fitted_sizes = []
            any_shrunk = False
            for t in main_titles:
                cur_txt = t.get_text()
                orig_old, orig_sz = orig_text_state.get(id(t), (cur_txt, float(t.get_fontsize())))
                orig_sizes.append(orig_sz)
                cand = _compute_fitted_fontsize(orig_sz, orig_old, cur_txt, is_concept=False, min_size=8.5)
                fitted_sizes.append(cand)
                if cand < orig_sz - 1e-6:
                    any_shrunk = True
            if any_shrunk:
                target = max(min(min(orig_sizes), 8.5), min(fitted_sizes))
                for t in main_titles:
                    if abs(float(t.get_fontsize()) - target) > 1e-4:
                        t.set_fontsize(target)
                        changed = True

        # 4. Sibling standalone ax.text / ax.annotate labels per axes on quantitative figures:
        #    harmonize font size across sibling series (floor 7.2 pt) so adjacent bar/point/curve
        #    annotations never exhibit jarring 6.5 pt vs 8.5 pt sibling font jumps.
        for ax in fig.get_axes():
            if ax.get_label() == "<colorbar>" or not ax.get_visible():
                continue
            clusters: dict[tuple[bool, bool, str, int], list[mtext.Text]] = {}
            for t in ax.texts:
                if not t.get_visible() or not t.get_text().strip():
                    continue
                rot = abs(float(t.get_rotation()) % 180.0)
                if 15.0 < rot < 165.0:
                    continue
                cur_txt = t.get_text()
                _, orig_sz = orig_text_state.get(id(t), (cur_txt, float(t.get_fontsize())))
                key = (
                    t.get_bbox_patch() is not None,
                    isinstance(t, mtext.Annotation),
                    str(t.get_va()),
                    int(round(orig_sz)),
                )
                clusters.setdefault(key, []).append(t)
            for group in clusters.values():
                if len(group) < 2:
                    continue
                orig_sizes = []
                fitted_sizes = []
                any_shrunk = False
                for t in group:
                    cur_txt = t.get_text()
                    orig_old, orig_sz = orig_text_state.get(id(t), (cur_txt, float(t.get_fontsize())))
                    orig_sizes.append(orig_sz)
                    cand = _compute_fitted_fontsize(orig_sz, orig_old, cur_txt, is_concept=False, min_size=7.2)
                    fitted_sizes.append(cand)
                    if cand < orig_sz - 1e-6:
                        any_shrunk = True
                if any_shrunk:
                    target = max(min(min(orig_sizes), 7.2), min(fitted_sizes))
                    for t in group:
                        if abs(float(t.get_fontsize()) - target) > 1e-4:
                            t.set_fontsize(target)
                            changed = True

    return changed


def _collect_container_patches(fig: plt.Figure, renderer, is_concept: bool) -> list[tuple[object, object]]:
    excluded_ids: set[int] = {id(fig.patch)}
    for ax in fig.get_axes():
        excluded_ids.add(id(ax.patch))
        if not is_concept:
            for cont in ax.containers:
                if isinstance(cont, mcontainer.BarContainer):
                    for bar in cont.patches:
                        excluded_ids.add(id(bar))
    for leg in fig.findobj(mlegend.Legend):
        frame = leg.get_frame()
        if frame is not None:
            excluded_ids.add(id(frame))
    for txt in fig.findobj(mtext.Text):
        bp = txt.get_bbox_patch()
        if bp is not None:
            excluded_ids.add(id(bp))

    containers: list[tuple[object, object]] = []
    for patch in fig.findobj(lambda a: isinstance(a, (FancyBboxPatch, Rectangle, Ellipse))):
        if id(patch) in excluded_ids or not patch.get_visible():
            continue
        ax = patch.axes
        if not is_concept and not isinstance(patch, FancyBboxPatch):
            # On quantitative charts, Rectangles/Ellipses are bars, shading zones, or markers, not text boxes
            continue
        if is_concept and isinstance(patch, Circle):
            # Circles in concept diagrams are geometric spheres, polar lobes, or icon/operator nodes,
            # never text containers (prevents spurious shrinking of sphere axis/vector labels like Ru, +X).
            continue
        if is_concept and isinstance(patch, Ellipse):
            # Only treat filled, bordered ellipses (like manifold ovals) as containers, not hollow polar rings
            fc = patch.get_facecolor()
            if isinstance(fc, tuple) and len(fc) == 4 and fc[3] < 0.08:
                continue
        # Ignore unbordered translucent background highlights
        ec = patch.get_edgecolor()
        if isinstance(ec, tuple) and len(ec) == 4 and ec[3] == 0.0:
            continue
        try:
            p_bbox = patch.get_window_extent(renderer)
        except Exception:
            continue
        if p_bbox.width <= 1.0 or p_bbox.height <= 1.0:
            continue
        containers.append((patch, p_bbox))
    return containers


def _collect_layout_excluded_text_ids(fig: plt.Figure) -> set[int]:
    excluded: set[int] = set()
    for attr in ("_suptitle", "_supxlabel", "_supylabel"):
        art = getattr(fig, attr, None)
        if art is not None:
            excluded.add(id(art))
    for ax in fig.get_axes():
        for attr in ("title", "_left_title", "_right_title"):
            art = getattr(ax, attr, None)
            if art is not None:
                excluded.add(id(art))
        excluded.add(id(ax.xaxis.label))
        excluded.add(id(ax.yaxis.label))
        excluded.add(id(ax.xaxis.offsetText))
        excluded.add(id(ax.yaxis.offsetText))
        for t in ax.get_xticklabels():
            excluded.add(id(t))
        for t in ax.get_yticklabels():
            excluded.add(id(t))
    for leg in fig.findobj(mlegend.Legend):
        for t in leg.get_texts():
            excluded.add(id(t))
        if leg.get_title() is not None:
            excluded.add(id(leg.get_title()))
    return excluded


def _find_enclosing_patch(
    obj: mtext.Text,
    t_bbox,
    containers: list[tuple[object, object]],
    fig_width_px: float,
):
    cx = 0.5 * (t_bbox.x0 + t_bbox.x1)
    cy = 0.5 * (t_bbox.y0 + t_bbox.y1)
    obj_ax = obj.axes
    obj_z = obj.get_zorder()

    inner: list[tuple[float, object, object]] = []
    outer: list[tuple[float, object, object]] = []
    for patch, p_bbox in containers:
        if obj_ax is not None and patch.axes is not None and patch.axes is not obj_ax:
            continue
        if patch.get_zorder() > obj_z:
            continue
        if not (p_bbox.x0 <= cx <= p_bbox.x1 and p_bbox.y0 <= cy <= p_bbox.y1):
            continue
        # Ignore thin decorative strips shorter than the text block itself
        if p_bbox.height < t_bbox.height * 0.65:
            continue
        area = float(p_bbox.width * p_bbox.height)
        if p_bbox.width < 0.92 * fig_width_px:
            inner.append((area, patch, p_bbox))
        else:
            outer.append((area, patch, p_bbox))

    pool = inner if inner else outer
    if not pool:
        return None
    pool.sort(key=lambda item: item[0])
    return pool[0][2]


def _box_overflow_metrics(obj: mtext.Text, t_bbox, p_bbox) -> tuple[bool, float, float, float]:
    """Return (is_overflow, shrink_ratio, left_over_px, right_over_px)."""
    ha = obj.get_ha()
    left_over = (p_bbox.x0 + 2.0) - t_bbox.x0
    right_over = t_bbox.x1 - (p_bbox.x1 - 2.0)
    over_w = t_bbox.width > p_bbox.width * 0.95
    over_l = left_over > 0.0 and (ha != "left" or t_bbox.x0 < p_bbox.x0 - 1.0)
    over_r = right_over > 0.0 and (ha != "right" or t_bbox.x1 > p_bbox.x1 + 1.0)
    if not (over_w or over_l or over_r):
        return False, 1.0, max(0.0, left_over), max(0.0, right_over)

    pad = max(2.5, 0.04 * p_bbox.width)
    avail = 0.92 * p_bbox.width
    cx = 0.5 * (t_bbox.x0 + t_bbox.x1)
    if ha == "left":
        anchor_avail = (p_bbox.x1 - pad) - t_bbox.x0
        if anchor_avail > 1.0:
            avail = min(avail, anchor_avail)
    elif ha == "right":
        anchor_avail = t_bbox.x1 - (p_bbox.x0 + pad)
        if anchor_avail > 1.0:
            avail = min(avail, anchor_avail)
    else:
        half_avail = min(cx - (p_bbox.x0 + pad), (p_bbox.x1 - pad) - cx)
        if half_avail > 1.0:
            avail = min(avail, 2.0 * half_avail)
    ratio = avail / max(t_bbox.width, 1.0)
    return True, ratio, max(0.0, left_over), max(0.0, right_over)


def _check_xtick_overlaps(fig: plt.Figure, renderer) -> list[tuple[plt.Axes, mtext.Text, mtext.Text, float, float]]:
    """Return list of (ax, tick1, tick2, overlap_px, needed_scale) for overlapping xticks."""
    overlaps: list[tuple[plt.Axes, mtext.Text, mtext.Text, float, float]] = []
    for ax in fig.get_axes():
        if not ax.axison or not ax.get_visible() or not ax.xaxis.get_visible():
            continue
        xlo, xhi = sorted(ax.get_xlim())
        eps = 1e-6 * max(abs(xhi - xlo), 1.0)
        visible_ticks: list[tuple[mtext.Text, object]] = []
        for tick in ax.get_xticklabels():
            if not tick.get_visible() or not tick.get_text().strip():
                continue
            pos_x = float(tick.get_position()[0])
            if pos_x < xlo - eps or pos_x > xhi + eps:
                continue
            try:
                tb = tick.get_window_extent(renderer)
            except Exception:
                continue
            if tb.width > 0.0 and tb.height > 0.0:
                visible_ticks.append((tick, tb))
        if len(visible_ticks) < 2:
            continue
        visible_ticks.sort(key=lambda item: float(item[1].x0))
        for (t1, b1), (t2, b2) in zip(visible_ticks, visible_ticks[1:]):
            # Vertical overlap required for horizontal collision
            if min(b1.y1, b2.y1) <= max(b1.y0, b2.y0):
                continue
            rot1 = abs(float(t1.get_rotation()) % 180.0)
            rot2 = abs(float(t2.get_rotation()) % 180.0)
            unrotated = (rot1 < 10.0 or rot1 > 170.0) and (rot2 < 10.0 or rot2 > 170.0)
            if unrotated:
                ov_px = float(b1.x1 - b2.x0)
                if ov_px > 1.0:
                    c1 = 0.5 * (b1.x0 + b1.x1)
                    c2 = 0.5 * (b2.x0 + b2.x1)
                    needed = max(0.5, (c2 - c1 - 2.0) / max(0.5 * (b1.width + b2.width), 1.0))
                    overlaps.append((ax, t1, t2, ov_px, needed))
            else:
                # Rotated tick collision check using perpendicular spacing between baselines
                if b1.x1 <= b2.x0 + 1.0:
                    continue
                ang_deg = 0.5 * (rot1 + rot2)
                sin_a = abs(math.sin(math.radians(ang_deg)))
                c1 = 0.5 * (b1.x0 + b1.x1)
                c2 = 0.5 * (b2.x0 + b2.x1)
                n_lines = max(len(t1.get_text().splitlines()), len(t2.get_text().splitlines()), 1)
                fs = max(float(t1.get_fontsize()), float(t2.get_fontsize()))
                line_h_px = fs * (fig.dpi / 72.0) * n_lines * 1.1
                perp_dist = abs(c2 - c1) * sin_a
                if perp_dist < line_h_px * 0.85:
                    overlaps.append((ax, t1, t2, line_h_px - perp_dist, 1.0))
    return overlaps


def _is_short_math_axis_label(text: str) -> bool:
    """Return True for short pure-math/axis labels (e.g., '$+X$', '$\\mathbf{R}\\mathbf{u}$', 'Q', 'T') exempt from box shrink."""
    s = text.strip()
    if not s or "\n" in s:
        return False
    if len(s) == 1 and s.isascii() and s.isalpha():
        return True
    if s.startswith("$") and s.endswith("$") and s.count("$") == 2:
        vis = _strip_latex_for_width(s).strip()
        if 0 < len(vis) <= 6 and " " not in vis:
            return True
    return False


def _check_and_fix_layout(
    fig: plt.Figure,
    fig_name: str,
    is_concept: bool,
    layout_violations: list[tuple[str, str, str]],
) -> None:
    """Renderer-based enclosing-patch containment auto-shrink + post-shrink overflow & tick-overlap audit."""
    from scripts.quant_style import apply_print_font_floor

    min_pt = apply_print_font_floor(fig, english=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_width_px = float(fig.bbox.width)
    excluded_text_ids = _collect_layout_excluded_text_ids(fig)

    def _scan_box_overflows(cur_renderer, do_shrink: bool) -> bool:
        shrunk = False
        containers = _collect_container_patches(fig, cur_renderer, is_concept)
        if not containers:
            return False
        for obj in fig.findobj(mtext.Text):
            if id(obj) in excluded_text_ids or not obj.get_visible():
                continue
            txt = obj.get_text()
            if not txt or not txt.strip():
                continue
            if is_concept and _is_short_math_axis_label(txt):
                continue
            rot = abs(float(obj.get_rotation()) % 180.0)
            if 15.0 < rot < 165.0:
                continue
            try:
                t_bbox = obj.get_window_extent(cur_renderer)
            except Exception:
                continue
            if t_bbox.width <= 1.0 or t_bbox.height <= 1.0:
                continue
            if obj.get_bbox_patch() is not None:
                continue
            p_bbox = _find_enclosing_patch(obj, t_bbox, containers, fig_width_px)
            if p_bbox is None:
                continue
            is_over, ratio, left_over, right_over = _box_overflow_metrics(obj, t_bbox, p_bbox)
            if not is_over:
                continue
            cur_sz = float(obj.get_fontsize())
            if do_shrink:
                if 0.0 < ratio < 0.99:
                    new_sz = max(min_pt, cur_sz * ratio)
                    if new_sz < cur_sz - 0.05:
                        obj.set_fontsize(new_sz)
                        shrunk = True
            else:
                snippet = txt.replace("\n", " / ")
                if len(snippet) > 64:
                    snippet = snippet[:61] + "..."
                detail = (
                    f"{snippet!r} (text_w={t_bbox.width:.1f}px, box_w={p_bbox.width:.1f}px, "
                    f"ov_l={left_over:.1f}px, ov_r={right_over:.1f}px, fs={cur_sz:.2f}pt)"
                )
                layout_violations.append((fig_name, "BOX-OVERFLOW", detail))
        return shrunk

    # Pass 1: Auto-shrink overflowing box text and overlapping unrotated xticks
    shrunk_any = _scan_box_overflows(renderer, do_shrink=True)

    tick_ov = _check_xtick_overlaps(fig, renderer)
    if tick_ov:
        by_ax: dict[int, tuple[plt.Axes, float]] = {}
        for ax, _t1, _t2, _ov_px, needed in tick_ov:
            if needed < 0.99:
                prev = by_ax.get(id(ax))
                if prev is None or needed < prev[1]:
                    by_ax[id(ax)] = (ax, needed)
        for ax, needed in by_ax.values():
            ticks = list(ax.get_xticklabels())
            if not ticks:
                continue
            cur_sz = min(float(t.get_fontsize()) for t in ticks)
            new_sz = max(min_pt, cur_sz * needed)
            if new_sz < cur_sz - 0.05:
                for t in ticks:
                    t.set_fontsize(new_sz)
                ax.xaxis.set_tick_params(labelsize=new_sz)
                shrunk_any = True

    # Re-draw once after shrinking and re-check remaining violations
    if shrunk_any:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

    _scan_box_overflows(renderer, do_shrink=False)
    for _ax, t1, t2, ov_px, _needed in _check_xtick_overlaps(fig, renderer):
        s1 = t1.get_text().replace("\n", " / ")
        s2 = t2.get_text().replace("\n", " / ")
        detail = f"{s1!r} <-> {s2!r} (overlap={ov_px:.1f}px, fs={float(t1.get_fontsize()):.2f}pt)"
        layout_violations.append((fig_name, "TICK-OVERLAP", detail))


class _MatplotlibLogCapture(logging.Handler):
    def __init__(self, current_fig_ref: list[str], records: list[tuple[str, str, str]]) -> None:
        super().__init__(level=logging.WARNING)
        self._current_fig_ref = current_fig_ref
        self._records = records
        self.paused = False

    def emit(self, record: logging.LogRecord) -> None:
        if self.paused:
            return
        msg = record.getMessage()
        fig_name = self._current_fig_ref[0] or "<init>"
        self._records.append((fig_name, record.name, msg))


def generate_all(
    only_scripts: list[str] | None = None,
    extract_missing: Path | None = None,
    check_layout: bool = True,
    strict_layout: bool = False,
    check_unused_translations: bool = False,
) -> int:
    if check_unused_translations and only_scripts:
        raise SystemExit("--check-unused-translations requires a full run across all figure scripts.")
    if not TRANSLATIONS_PATH.is_file():
        raise SystemExit(f"Missing translation table: {TRANSLATIONS_PATH}")
    FIGURES_EN_DIR.mkdir(parents=True, exist_ok=True)
    translator = Translator(TRANSLATIONS_PATH)

    from codes.chapters.ch00 import io_contracts
    from scripts import quant_style

    orig_savefig = plt.Figure.savefig
    orig_rc_update = plt.rcParams.update
    orig_open = Image.open
    orig_pil_save = Image.Image.save
    orig_write_text = Path.write_text
    orig_write_json_report = io_contracts.write_json_report
    orig_audit_typography = quant_style.audit_figure_typography

    current_script = ""
    current_fig_ref = [""]
    generated: list[str] = []
    untranslated: list[tuple[str, str]] = []
    math_violations: list[tuple[str, str, str]] = []
    ascii_arrow_violations: list[tuple[str, str]] = []
    font_log_warnings: list[tuple[str, str, str]] = []
    layout_violations: list[tuple[str, str, str]] = []

    log_handler = _MatplotlibLogCapture(current_fig_ref, font_log_warnings)
    mt_logger = logging.getLogger("matplotlib.mathtext")
    fm_logger = logging.getLogger("matplotlib.font_manager")
    mt_logger.addHandler(log_handler)
    fm_logger.addHandler(log_handler)

    def remap_fig_path(fp) -> Path:
        p = Path(str(fp))
        if p.resolve().parent == FIGURES_ZH_DIR or (len(p.parts) >= 2 and p.parts[-2] == "figures"):
            return FIGURES_EN_DIR / p.name
        return p

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)

        def hook_rc_update(mapping, *args, **kwargs):
            if isinstance(mapping, dict):
                mapping = dict(mapping)
                if "font.sans-serif" in mapping:
                    mapping["font.sans-serif"] = list(ENGLISH_SANS_FONTS)
                for wk in WEIGHT_RC_KEYS:
                    if wk in mapping and _is_snappable_weight(mapping[wk]):
                        mapping[wk] = "bold"
            return orig_rc_update(mapping, *args, **kwargs)

        class _TranslatingFormatter(mticker.Formatter):
            _omni_en_wrapped = True

            def __init__(self, orig: mticker.Formatter, fig_name: str, trans_map: dict[str, str]) -> None:
                self._orig = orig
                self._fig_name = fig_name
                self._trans_map = trans_map

            def set_axis(self, axis) -> None:
                super().set_axis(axis)
                self._orig.set_axis(axis)

            def set_locs(self, locs=None) -> None:
                super().set_locs(locs)
                self._orig.set_locs(locs)

            def _tr(self, raw: object) -> str:
                s = str(raw)
                if not s:
                    return s
                out = translator.translate(s, self._fig_name)
                if out != s:
                    self._trans_map[out] = s
                return out

            def __call__(self, x, pos=None) -> str:
                raw = self._orig(x, pos)
                return self._tr(raw) if raw else raw

            def format_ticks(self, values):
                raws = self._orig.format_ticks(values)
                return [self._tr(r) if r else r for r in raws]

        def _wrap_axis_formatter(
            axis,
            fig_name: str,
            axis_trans_map: dict[int, dict[str, str]],
            fmt_orig_pattern: dict[int, tuple[str, str]],
        ) -> None:
            tmap = axis_trans_map.setdefault(id(axis), {})
            for getter, setter in (
                (axis.get_major_formatter, axis.set_major_formatter),
                (axis.get_minor_formatter, axis.set_minor_formatter),
            ):
                fmt = getter()
                if fmt is None or getattr(fmt, "_omni_en_wrapped", False):
                    continue
                if isinstance(fmt, mticker.FixedFormatter):
                    new_seq: list[str] = []
                    for s in fmt.seq:
                        old_s = str(s)
                        new_s = translator.translate(old_s, fig_name)
                        if new_s != old_s:
                            tmap[new_s] = old_s
                        new_seq.append(new_s)
                    fmt.seq = new_seq
                    fmt._omni_en_wrapped = True
                elif isinstance(fmt, (mticker.StrMethodFormatter, mticker.FormatStrFormatter)):
                    if CJK_RE.search(fmt.fmt):
                        old_fmt = fmt.fmt
                        new_fmt = translator.translate(old_fmt, fig_name)
                        fmt.fmt = new_fmt
                        if new_fmt != old_fmt:
                            fmt_orig_pattern[id(axis)] = (old_fmt, new_fmt)
                    fmt._omni_en_wrapped = True
                elif isinstance(fmt, (mticker.FuncFormatter, mcat.StrCategoryFormatter)):
                    setter(_TranslatingFormatter(fmt, fig_name, tmap))
                # Leave numeric formatters (ScalarFormatter, LogFormatter*, PercentFormatter,
                # EngFormatter, NullFormatter) completely untouched so tick precision,
                # scientific offsets, and minor log ticks remain pixel-identical to ZH.

        def hook_savefig(self: plt.Figure, fname, *args, **kwargs):
            out_path = remap_fig_path(fname)
            fig_name = out_path.name
            current_fig_ref[0] = fig_name
            is_concept = "concept_" in fig_name

            # Snapshot original text & fontsize before any mutation so scaling never compounds
            orig_text_state: dict[int, tuple[str, float]] = {}
            for obj in self.findobj(mtext.Text):
                orig_text_state[id(obj)] = (obj.get_text(), float(obj.get_fontsize()))

            axis_trans_map: dict[int, dict[str, str]] = {}
            fmt_orig_pattern: dict[int, tuple[str, str]] = {}

            # 1. Wrap all axis formatters BEFORE drawing so StrCategory/Fixed/FuncFormatter
            #    produce English ticks natively instead of regenerating Chinese on redraw.
            for ax in self.get_axes():
                _wrap_axis_formatter(ax.xaxis, fig_name, axis_trans_map, fmt_orig_pattern)
                _wrap_axis_formatter(ax.yaxis, fig_name, axis_trans_map, fmt_orig_pattern)

            # Identify grouped Text artists (legends, ticks, sibling main subplot titles)
            legend_text_ids = {
                id(t) for leg in self.findobj(mlegend.Legend) for t in leg.get_texts()
            }
            tick_text_ids = {
                id(t)
                for ax in self.get_axes()
                for t in (*ax.get_xticklabels(), *ax.get_yticklabels())
            }
            title_group_ids = (
                set()
                if is_concept
                else {id(t) for t in _main_subplot_title_artists(self, orig_text_state)}
            )
            grouped_ids = legend_text_ids | tick_text_ids | title_group_ids

            # 2. Translate all existing Text artists AND apply fontfamily + weight hygiene
            #    BEFORE the first canvas.draw() so pre-draw never emits missing-glyph or
            #    font-weight warnings.
            for obj in self.findobj(mtext.Text):
                old = obj.get_text()
                new = translator.translate(old, fig_name) if old else old
                if new != old:
                    obj.set_text(new)
                    if id(obj) not in grouped_ids:
                        orig_old, orig_sz = orig_text_state.get(id(obj), (old, float(obj.get_fontsize())))
                        fitted = _compute_fitted_fontsize(orig_sz, orig_old, new, is_concept, min_size=6.2)
                        if fitted < orig_sz - 1e-6:
                            obj.set_fontsize(fitted)
                _apply_text_typography(obj, new)

            _sync_semantic_groups(self, is_concept, orig_text_state, axis_trans_map, fmt_orig_pattern)

            plt.rcParams["font.sans-serif"] = list(ENGLISH_SANS_FONTS)
            for wk in WEIGHT_RC_KEYS:
                if _is_snappable_weight(plt.rcParams.get(wk)):
                    plt.rcParams[wk] = "bold"

            if extract_missing is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self.canvas.draw()
            else:
                self.canvas.draw()

            # 3. Post-draw pass catches freshly materialized tick/legend/offset Text artists,
            #    re-applies typography + group-synchronized scaling, and validates hygiene.
            #    Refresh grouped_ids to include newly created tick labels.
            tick_text_ids = {
                id(t)
                for ax in self.get_axes()
                for t in (*ax.get_xticklabels(), *ax.get_yticklabels())
            }
            grouped_ids = legend_text_ids | tick_text_ids | title_group_ids

            needs_redraw = False
            for obj in self.findobj(mtext.Text):
                old = obj.get_text()
                if id(obj) not in orig_text_state:
                    orig_text_state[id(obj)] = (old, float(obj.get_fontsize()))
                new = translator.translate(old, fig_name) if old else old
                if new != old:
                    obj.set_text(new)
                    needs_redraw = True
                    if id(obj) not in grouped_ids:
                        orig_old, orig_sz = orig_text_state.get(id(obj), (old, float(obj.get_fontsize())))
                        if not orig_old:
                            orig_old = old
                        fitted = _compute_fitted_fontsize(orig_sz, orig_old, new, is_concept, min_size=6.2)
                        if fitted < float(obj.get_fontsize()) - 1e-6:
                            obj.set_fontsize(fitted)
                prev_fam = obj.get_fontfamily()
                prev_wt = obj.get_fontweight()
                _apply_text_typography(obj, new)
                if obj.get_fontfamily() != prev_fam or obj.get_fontweight() != prev_wt:
                    needs_redraw = True
                if new:
                    _check_text_hygiene(
                        fig_name,
                        new,
                        untranslated,
                        math_violations,
                        ascii_arrow_violations,
                    )

            if _sync_semantic_groups(self, is_concept, orig_text_state, axis_trans_map, fmt_orig_pattern):
                needs_redraw = True

            # 4. Renderer-based enclosing-patch containment auto-shrink + overflow/tick-overlap audit
            if needs_redraw:
                if extract_missing is not None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        self.canvas.draw()
                else:
                    self.canvas.draw()

            if check_layout or strict_layout:
                _check_and_fix_layout(self, fig_name, is_concept, layout_violations)
            else:
                quant_style.apply_print_font_floor(self, english=True)

            # 5. Final savefig with STRICT zero-missing-glyph verification
            if extract_missing is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    res = orig_savefig(self, out_path, *args, **kwargs)
            else:
                res = orig_savefig(self, out_path, *args, **kwargs)
            generated.append(fig_name)
            return res

        def hook_open(fp, *args, **kwargs):
            return orig_open(remap_fig_path(fp), *args, **kwargs)

        def hook_pil_save(self: Image.Image, fp, *args, **kwargs):
            target = remap_fig_path(fp)
            if target.parent == FIGURES_EN_DIR:
                clean_meta: dict[str, str] = {}
                # Copy full canonical provenance from ZH figure (no duplicate tEXt chunks)
                zh_peer = FIGURES_ZH_DIR / target.name
                if zh_peer.is_file():
                    with orig_open(zh_peer) as zh_img:
                        for k in (
                            "FigureFilename",
                            "SourceScript",
                            "SourceScriptDigest",
                            "SourceScriptSHA256",
                            "GeneratorInputs",
                            "NumericalReport",
                            "NumericalReportDigest",
                            "AudioManifestDigest",
                        ):
                            val = zh_img.info.get(k)
                            if isinstance(val, str) and val:
                                clean_meta[k] = val
                clean_meta.setdefault("FigureFilename", target.name)
                if current_script:
                    src_full = hashlib.sha256((ROOT / current_script).read_bytes()).hexdigest()
                    clean_meta.setdefault("SourceScript", current_script)
                    clean_meta.setdefault("SourceScriptDigest", src_full[:16])
                    clean_meta.setdefault("SourceScriptSHA256", src_full)
                clean_meta["TranslationScript"] = "scripts/make_figures_en.py"
                clean_meta["TranslationScriptDigest"] = translator.script_sha256
                clean_meta["TranslationScriptSHA256"] = translator.script_sha256_full
                clean_meta["TranslationTableDigest"] = translator.table_sha256
                clean_meta["TranslationTableSHA256"] = translator.table_sha256_full
                pnginfo = PngImagePlugin.PngInfo()
                for k, v in clean_meta.items():
                    pnginfo.add_text(k, v)
                kwargs["pnginfo"] = pnginfo
            return orig_pil_save(self, target, *args, **kwargs)

        def hook_write_text(self: Path, *args, **kwargs):
            if "reports" in self.parts:
                return (tmp_path / self.name).write_text(*args, **kwargs)
            return orig_write_text(self, *args, **kwargs)

        def hook_write_json_report(path, payload):
            p = Path(path)
            if "reports" in p.parts:
                dst = tmp_path / p.name
                dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                return dst
            return orig_write_json_report(path, payload)

        def hook_audit_typography(*args, **kwargs):
            # audit_figure_typography draws the figure BEFORE hook_savefig translates CJK -> EN;
            # silence pre-translation missing-CJK-glyph warnings/logs from English fonts while
            # keeping post-translation strict glyph checking in hook_savefig fully active.
            log_handler.paused = True
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    return orig_audit_typography(*args, **kwargs)
            finally:
                log_handler.paused = False

        plt.rcParams.update = hook_rc_update
        plt.Figure.savefig = hook_savefig
        Image.open = hook_open
        Image.Image.save = hook_pil_save
        Path.write_text = hook_write_text
        io_contracts.write_json_report = hook_write_json_report
        quant_style.audit_figure_typography = hook_audit_typography

        try:
            targets = only_scripts or list(FIGURE_SCRIPTS)
            for sc in targets:
                current_script = sc
                print(f"[EN-FIG] Running {sc}...", flush=True)
                try:
                    # Quantitative generators change tick and spine defaults.
                    # Give each concept generator the same inputs in full and partial runs.
                    with plt.rc_context():
                        runpy.run_path(str(ROOT / sc), run_name="__main__")
                except SystemExit as exc:
                    if exc.code not in (0, None):
                        raise
        finally:
            mt_logger.removeHandler(log_handler)
            fm_logger.removeHandler(log_handler)
            plt.rcParams.update = orig_rc_update
            plt.Figure.savefig = orig_savefig
            Image.open = orig_open
            Image.Image.save = orig_pil_save
            Path.write_text = orig_write_text
            io_contracts.write_json_report = orig_write_json_report
            quant_style.audit_figure_typography = orig_audit_typography

    unique_gen = sorted(set(generated))
    if extract_missing is not None:
        missing_strings = sorted({txt for _, txt in untranslated})
        extract_missing.write_text(
            json.dumps(missing_strings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Extracted {len(missing_strings)} missing CJK strings to {extract_missing}")
        return 0

    if check_layout or strict_layout:
        uniq_layout = sorted(set(layout_violations))
        if uniq_layout:
            print(f"[LAYOUT] {len(uniq_layout)} remaining box-overflow / tick-overlap violation(s):")
            for fn, kind, detail in uniq_layout[:50]:
                print(f"  {kind} {fn}: {detail}")
            if len(uniq_layout) > 50:
                print(f"  ... and {len(uniq_layout) - 50} more.")
        else:
            print("[LAYOUT] 0 remaining box-overflow / tick-overlap violations.")

    exit_code = 0
    if untranslated:
        uniq_un = sorted(set(untranslated))
        print(f"ERROR: {len(uniq_un)} untranslated CJK/fullwidth figure labels remain:", file=sys.stderr)
        for fn, txt in uniq_un[:30]:
            print(f"  {fn}: {txt!r}", file=sys.stderr)
        exit_code = 1

    if math_violations:
        uniq_math = sorted(set(math_violations))
        print(
            f"ERROR: {len(uniq_math)} mathtext / Unicode-arrow mixing violation(s) detected:",
            file=sys.stderr,
        )
        for fn, kind, txt in uniq_math[:30]:
            print(f"  [{kind}] {fn}: {txt!r}", file=sys.stderr)
        exit_code = 1

    if ascii_arrow_violations:
        uniq_ascii = sorted(set(ascii_arrow_violations))
        print(
            f"ERROR: {len(uniq_ascii)} raw ASCII arrow violation(s) ('->', '<-', '<->') detected:",
            file=sys.stderr,
        )
        for fn, txt in uniq_ascii[:30]:
            print(f"  {fn}: {txt!r}", file=sys.stderr)
        exit_code = 1

    if font_log_warnings:
        uniq_logs = sorted(set(font_log_warnings))
        print(
            f"ERROR: {len(uniq_logs)} matplotlib font/mathtext warning(s) emitted:",
            file=sys.stderr,
        )
        for fn, lg, msg in uniq_logs[:30]:
            print(f"  [{lg}] {fn}: {msg}", file=sys.stderr)
        exit_code = 1

    if strict_layout and layout_violations:
        print(
            f"ERROR: --strict-layout failed due to {len(set(layout_violations))} remaining layout violation(s).",
            file=sys.stderr,
        )
        exit_code = 1

    if check_unused_translations:
        unused_exact, unused_overrides = translator.unused_entries()
        total_unused = len(unused_exact) + len(unused_overrides)
        if total_unused:
            print(
                f"ERROR: {total_unused} unused translation entry(ies) detected "
                f"(exact={len(unused_exact)}, figure_overrides={len(unused_overrides)}):",
                file=sys.stderr,
            )
            for k in unused_exact[:20]:
                print(f"  [exact] {k!r}", file=sys.stderr)
            for fn, k in unused_overrides[:20]:
                print(f"  [override:{fn}] {k!r}", file=sys.stderr)
            exit_code = 1
        else:
            print(
                f"[EN-FIG] Translation table check PASS: 0 unused entries "
                f"(exact={len(translator.exact)}, figure_overrides={sum(len(v) for v in translator.overrides.values())})."
            )

    if exit_code != 0:
        return exit_code

    print(f"Generated {len(unique_gen)} English figures into figures_en/ with ZERO CJK/fullwidth characters.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="*", help="optional subset of figure scripts")
    parser.add_argument("--extract-missing", type=Path, default=None, help="write untranslated CJK strings to JSON")
    parser.add_argument(
        "--check-layout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run renderer-based box-overflow and tick-overlap detection (default: enabled)",
    )
    parser.add_argument(
        "--strict-layout",
        action="store_true",
        default=False,
        help="fail with exit code 1 if any box-overflow or tick-overlap violations remain",
    )
    parser.add_argument(
        "--check-unused-translations",
        action="store_true",
        default=False,
        help="fail with exit code 1 if scripts/figure_en_translations.json contains any zero-hit entries",
    )
    args = parser.parse_args(argv)
    return generate_all(
        args.scripts or None,
        extract_missing=args.extract_missing,
        check_layout=args.check_layout,
        strict_layout=args.strict_layout,
        check_unused_translations=args.check_unused_translations,
    )


if __name__ == "__main__":
    raise SystemExit(main())
