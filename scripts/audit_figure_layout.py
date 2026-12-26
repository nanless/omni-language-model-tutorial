#!/usr/bin/env python3
"""Bilingual (ZH + EN) visual layout and typography auditor for all 169 tutorial figures.

Runs the 7 deterministic figure generator scripts in-process while redirecting ALL
file outputs (PNGs, JSON reports, byte/text writes, atomic renames, chmod calls)
into an isolated temporary directory so `figures/`, `figures_en/`, and `reports/`
are NEVER modified.

For every rendered Matplotlib ``Figure`` (after ``fig.canvas.draw()`` using the live
Agg renderer), runs 6 geometric and typography checks:
  (a) 2D Box & Chord Containment Check: horizontal and vertical overflow (> 2px) for
      Text artists inside enclosing FancyBboxPatch / Rectangle / Ellipse / Circle
      node containers (including horizontal, vertical, and rotated-Ellipse curved
      chord overflow, while excluding hollow/dashed geometric rings and large
      translucent backdrop spheres) PLUS centered horizontal or 90-degree vertical
      in-bar labels inside quantitative BarContainer rectangles.
  (b) Deduplicated Text-vs-Text & Adjacent Tick Overlap/Crowding Check: collects
      display bboxes for all visible non-empty Text artists with explicit Axes
      ownership, flags same-axis adjacent tick overlaps (> 0.5px -> TICK-OVERLAP
      ERROR) and tight tick crowding (< 2.5px gap -> TICK-CROWDING WARN, or ERROR
      with --strict-crowding), same-baseline horizontal text overlaps (> 1.5px ->
      TEXT-OVERLAP ERROR) and inline crowding (< 2.0px gap -> TEXT-CROWDING WARN),
      general 2D text overlaps, and title overlaps.
  (c) Legend / Badge vs. Text Overlap Check: flags any visible Legend bbox
      overlapping any non-legend Text artist (including boxed badges/callouts,
      titles, ticks, or another Legend) by > 2px in both axes, plus badge-frame
      vs. text collisions.
  (d) Axes Clipping, Scatter Bounds & Canvas Overflow Check: flags clip_on=True
      in-axes Text artists sliced at their Axes border (> 2px -> TEXT-CLIPPED ERROR),
      plotted data-coordinate scatter points falling outside xlim/ylim
      (SCATTER-CLIPPED ERROR for small/named collections or >=10% clipped, WARN for
      isolated large-cloud outliers), data-coordinate Annotation anchors outside
      xlim/ylim (ANNOT-CLIPPED ERROR), and text annotations escaping the figure
      canvas (CANVAS-OVERFLOW ERROR for Annotations or horizontal/top overflow, WARN
      for bottom-margin Text notes).
  (e) Effective A4 PDF Print Font Size Floor: computes
      ``eff_pt = fontsize * min(7.087 / fig_w_in, 8.661 / fig_h_in)``
      and flags ``eff_pt < 4.5 pt`` (WARN by default, or ERROR with
      ``--strict-font-floor``) and ``< 5.2 pt`` (WARN).
  (f) Font-Manager & Mathtext Warning Capture: captures all warnings emitted by
      ``matplotlib.font_manager``, ``matplotlib.mathtext``, and missing-glyph
      UserWarnings during rendering on BOTH ZH and EN.

Usage (from repository root):
    .venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
    .venv/bin/python scripts/audit_figure_layout.py --lang zh --only fig143
    .venv/bin/python scripts/audit_figure_layout.py --lang en --only fig59,fig36 --fail-on-error
    .venv/bin/python scripts/audit_figure_layout.py --lang both --only fig00 --strict-font-floor
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.category as mcat
from matplotlib.collections import PathCollection
import matplotlib.container as mcontainer
import matplotlib.legend as mlegend
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.ticker as mticker
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image

try:
    import matplotlib.contour as _mcontour

    _orig_add_label_near = _mcontour.ContourLabeler.add_label_near

    def _safe_add_label_near(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return _orig_add_label_near(self, *args, **kwargs)
        except IndexError:
            return None

    _mcontour.ContourLabeler.add_label_near = _safe_add_label_near  # type: ignore[method-assign]
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import make_figures_en as mfe
from scripts.quant_style import register_system_cjk_fonts

register_system_cjk_fonts()

FIGURE_SCRIPTS: tuple[str, ...] = mfe.FIGURE_SCRIPTS
FIGURES_ZH_DIR: Path = (ROOT / "figures").resolve()
FIGURES_EN_DIR: Path = (ROOT / "figures_en").resolve()
REPORTS_DIR: Path = (ROOT / "reports").resolve()

# Effective A4 PDF printable box (in inches): 180 mm x 220 mm
A4_MAX_W_IN: float = 7.087
A4_MAX_H_IN: float = 8.661
EFF_PT_ERROR_FLOOR: float = 4.5
EFF_PT_WARN_FLOOR: float = 5.2

# Geometric overlap / overflow thresholds (display pixels)
BOX_OVERFLOW_PX: float = 2.0
TEXT_OVERLAP_MIN_PX: float = 4.0
TEXT_OVERLAP_MIN_RATIO: float = 0.15
PRIORITY_OVERLAP_MIN_PX: float = 2.0
TICK_OVERLAP_MIN_PX: float = 0.5
TICK_CROWDING_GAP_PX: float = 2.5
INLINE_OVERLAP_MIN_PX: float = 1.5
INLINE_CROWDING_GAP_PX: float = 2.0
ELLIPSE_BACKDROP_MIN_DIM_PX: float = 120.0
ELLIPSE_BACKDROP_NORM_R: float = 0.45
BAR_CONTAINER_MIN_W_PX: float = 20.0
BAR_CONTAINER_MIN_H_PX: float = 12.0

_FIG_ID_TOKEN_RE = re.compile(r"^fig\d+[a-z]?$", re.IGNORECASE)
_FIG_PNG_RE = re.compile(r"fig\d+[a-z]?_[A-Za-z0-9_]+\.png")
_FONT_WARN_MSG_RE = re.compile(
    r"(?:Glyph\s+\d+.*missing|missing from font|findfont:|mathtext|"
    r"Font family|Substituting with a symbol|Font\s+['\"].*does not have a glyph)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LayoutFinding:
    figure: str
    lang: str
    category: str
    severity: str  # "ERROR" | "WARN"
    detail: str


@dataclass
class _TextItem:
    artist: mtext.Text
    artist_id: int
    role: str
    text: str
    snippet: str
    bbox: Bbox
    visual_bbox: Bbox
    fontsize: float
    rotation: float
    legend_id: int | None
    has_badge: bool
    owner_ax: Any = None


def _snippet(text: str, limit: int = 44) -> str:
    clean = " / ".join(part.strip() for part in text.splitlines() if part.strip())
    if len(clean) > limit:
        return clean[: limit - 3] + "..."
    return clean


def _is_near_horizontal(rot: float) -> bool:
    r = float(rot) % 180.0
    return r <= 10.0 or r >= 170.0


def _is_solid_linestyle(patch: Any) -> bool:
    ls = patch.get_linestyle()
    if ls in ("solid", "-", "", None):
        return True
    if isinstance(ls, tuple) and len(ls) == 2 and ls[1] is None:
        return True
    return False


def _is_rotated_ellipse(patch: Any) -> bool:
    if not isinstance(patch, Ellipse) or isinstance(patch, Circle):
        return False
    ang = float(patch.get_angle()) % 180.0
    return 1.0 < ang < 179.0


def _union_bbox(b1: Bbox, b2: Bbox) -> Bbox:
    return Bbox.from_extents(
        min(float(b1.x0), float(b2.x0)),
        min(float(b1.y0), float(b2.y0)),
        max(float(b1.x1), float(b2.x1)),
        max(float(b1.y1), float(b2.y1)),
    )


def _overlap_xy(b1: Bbox, b2: Bbox) -> tuple[float, float]:
    ox = min(float(b1.x1), float(b2.x1)) - max(float(b1.x0), float(b2.x0))
    oy = min(float(b1.y1), float(b2.y1)) - max(float(b1.y0), float(b2.y0))
    return ox, oy


def _bbox_area(b: Bbox) -> float:
    return max(0.0, float(b.width)) * max(0.0, float(b.height))


def _bbox_nearly_equal(b1: Bbox, b2: Bbox, tol: float = 1.5) -> bool:
    return (
        abs(float(b1.x0) - float(b2.x0)) <= tol
        and abs(float(b1.y0) - float(b2.y0)) <= tol
        and abs(float(b1.x1) - float(b2.x1)) <= tol
        and abs(float(b1.y1) - float(b2.y1)) <= tol
    )


def _iter_all_axes(fig: plt.Figure) -> list[plt.Axes]:
    out: list[plt.Axes] = []
    seen: set[int] = set()
    stack = list(fig.get_axes())
    while stack:
        ax = stack.pop(0)
        if id(ax) in seen:
            continue
        seen.add(id(ax))
        out.append(ax)
        for child in getattr(ax, "child_axes", ()):
            if id(child) not in seen:
                stack.append(child)
    return out


def _text_only_window_extent(obj: mtext.Text, renderer: Any) -> Bbox:
    """Return text-only display bbox, excluding Annotation arrow shafts."""
    if isinstance(obj, mtext.Annotation):
        if not obj._check_xy(renderer):
            return Bbox.unit()
        obj.update_positions(renderer)
        return mtext.Text.get_window_extent(obj, renderer)
    return obj.get_window_extent(renderer)


def _collect_visible_texts(fig: plt.Figure, renderer: Any) -> list[_TextItem]:
    """Collect all visible, non-empty, on-canvas Text artists with roles, owner Axes, and deduplicated ticks."""
    hidden_ids: set[int] = set()
    out_of_bounds_tick_ids: set[int] = set()
    role_map: dict[int, str] = {}
    owner_ax_map: dict[int, Any] = {}
    legend_owner_map: dict[int, int] = {}

    for attr in ("_suptitle", "_supxlabel", "_supylabel"):
        art = getattr(fig, attr, None)
        if art is not None:
            role_map[id(art)] = "suptitle" if attr == "_suptitle" else attr.lstrip("_")

    all_axes = _iter_all_axes(fig)
    for ax in all_axes:
        if not ax.get_visible():
            for t in ax.findobj(mtext.Text):
                hidden_ids.add(id(t))
            continue

        for attr in ("title", "_left_title", "_right_title"):
            art = getattr(ax, attr, None)
            if art is not None:
                role_map[id(art)] = "title"
                owner_ax_map[id(art)] = ax

        for role_name, art in (
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
            ("offset", ax.xaxis.offsetText),
            ("offset", ax.yaxis.offsetText),
        ):
            role_map[id(art)] = role_name
            owner_ax_map[id(art)] = ax

        if not ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                for t in axis.findobj(mtext.Text):
                    hidden_ids.add(id(t))
            continue

        for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            if not axis.get_visible():
                for t in axis.findobj(mtext.Text):
                    hidden_ids.add(id(t))
                continue

            lo, hi = sorted(ax.get_xlim() if axis_name == "x" else ax.get_ylim())
            eps = 1e-6 * max(abs(hi - lo), 1.0)
            tick_role = "xtick" if axis_name == "x" else "ytick"
            ticks = list(axis.get_major_ticks()) + list(axis.get_minor_ticks())
            for tk in ticks:
                loc = float(tk.get_loc())
                in_bounds = (lo - eps) <= loc <= (hi + eps)
                for lbl in (tk.label1, tk.label2):
                    role_map[id(lbl)] = tick_role
                    # Explicit owner Axes registration (in Matplotlib 3.x, tick Text.axes is None!)
                    owner_ax_map[id(lbl)] = ax
                    if not in_bounds:
                        out_of_bounds_tick_ids.add(id(lbl))

    for leg in fig.findobj(mlegend.Legend):
        leg_id = id(leg)
        if not leg.get_visible():
            for t in leg.findobj(mtext.Text):
                hidden_ids.add(id(t))
            continue
        for t in leg.get_texts():
            role_map[id(t)] = "legend"
            legend_owner_map[id(t)] = leg_id
        lt = leg.get_title()
        if lt is not None:
            role_map[id(lt)] = "legend_title"
            legend_owner_map[id(lt)] = leg_id

    raw_items: list[_TextItem] = []
    seen_ids: set[int] = set()
    for obj in fig.findobj(mtext.Text):
        oid = id(obj)
        if oid in seen_ids or oid in hidden_ids or oid in out_of_bounds_tick_ids:
            continue
        seen_ids.add(oid)
        if not obj.get_visible():
            continue
        alpha = obj.get_alpha()
        if alpha is not None and float(alpha) <= 0.0:
            continue
        raw = obj.get_text()
        if not raw or not raw.strip():
            continue

        try:
            tb = _text_only_window_extent(obj, renderer)
        except Exception:
            continue
        if float(tb.width) <= 0.5 or float(tb.height) <= 0.5:
            continue

        role = role_map.get(oid, "text")
        owner_ax = owner_ax_map.get(oid, obj.axes)
        bp = obj.get_bbox_patch()
        has_badge = False
        visual_bb = tb
        if bp is not None and bp.get_visible():
            try:
                pb = bp.get_window_extent(renderer)
                if float(pb.width) > 0.5 and float(pb.height) > 0.5:
                    visual_bb = _union_bbox(tb, pb)
                    has_badge = True
            except Exception:
                pass
        if has_badge and role == "text":
            role = "badge"

        # Skip axes-clipped in-axes texts/badges whose full visual bbox falls outside their axes frame
        if role in ("text", "badge") and owner_ax is not None and obj.get_clip_on():
            try:
                ax_bb = owner_ax.get_window_extent(renderer)
                ox, oy = _overlap_xy(visual_bb, ax_bb)
                if ox <= 0.0 or oy <= 0.0:
                    continue
            except Exception:
                pass

        raw_items.append(
            _TextItem(
                artist=obj,
                artist_id=oid,
                role=role,
                text=raw.strip(),
                snippet=_snippet(raw),
                bbox=tb,
                visual_bbox=visual_bb,
                fontsize=float(obj.get_fontsize()),
                rotation=float(obj.get_rotation()) % 180.0,
                legend_id=legend_owner_map.get(oid),
                has_badge=has_badge,
                owner_ax=owner_ax,
            )
        )

    # Deduplicate shared twinx / twiny ticks across DISTINCT sibling Axes occupying identical coordinates
    deduped: list[_TextItem] = []
    kept_ticks: list[_TextItem] = []
    for item in raw_items:
        if item.role in ("xtick", "ytick"):
            is_dup = False
            for prev in kept_ticks:
                if (
                    prev.role == item.role
                    and prev.owner_ax is not item.owner_ax
                    and prev.text == item.text
                    and _bbox_nearly_equal(prev.bbox, item.bbox, tol=1.5)
                ):
                    is_dup = True
                    break
            if is_dup:
                continue
            kept_ticks.append(item)
        deduped.append(item)
    return deduped


def _collect_bar_containers(fig: plt.Figure, renderer: Any) -> list[tuple[Rectangle, Bbox]]:
    """Collect visible filled BarContainer Rectangles large enough to enclose centered in-bar text."""
    bars: list[tuple[Rectangle, Bbox]] = []
    for ax in _iter_all_axes(fig):
        if not ax.get_visible():
            continue
        for cont in getattr(ax, "containers", ()):
            if not isinstance(cont, mcontainer.BarContainer):
                continue
            for bar in cont.patches:
                if not isinstance(bar, Rectangle) or not bar.get_visible() or not bar.get_fill():
                    continue
                fc = bar.get_facecolor()
                if isinstance(fc, tuple) and len(fc) == 4 and float(fc[3]) < 0.08:
                    continue
                try:
                    bb = bar.get_window_extent(renderer)
                except Exception:
                    continue
                if float(bb.width) >= BAR_CONTAINER_MIN_W_PX and float(bb.height) >= BAR_CONTAINER_MIN_H_PX:
                    bars.append((bar, bb))
    return bars


def _collect_container_patches(
    fig: plt.Figure,
    renderer: Any,
    is_concept: bool = True,
) -> list[tuple[Any, Bbox]]:
    """Collect candidate enclosing patches (FancyBboxPatch / Rectangle / Ellipse / Circle)."""
    excluded_ids: set[int] = {id(fig.patch)}
    for ax in _iter_all_axes(fig):
        excluded_ids.add(id(ax.patch))
        for cont in getattr(ax, "containers", ()):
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

    containers: list[tuple[Any, Bbox]] = []
    for patch in fig.findobj(lambda a: isinstance(a, (FancyBboxPatch, Rectangle, Ellipse, Circle))):
        if id(patch) in excluded_ids or not patch.get_visible():
            continue
        if not patch.get_fill():
            continue
        fc = patch.get_facecolor()
        if isinstance(fc, tuple) and len(fc) == 4 and float(fc[3]) < 0.08:
            continue
        if not is_concept and not isinstance(patch, (FancyBboxPatch, Circle)):
            # Quantitative charts use Rectangles/Ellipses for spans and markers; BarContainers
            # are checked separately for centered in-bar labels via _collect_bar_containers.
            continue
        if isinstance(patch, Ellipse) and not _is_solid_linestyle(patch):
            # Exclude dashed/dotted reference orbits and geometric boundary rings
            continue
        ec = patch.get_edgecolor()
        if type(patch) is Rectangle and isinstance(ec, tuple) and len(ec) == 4 and float(ec[3]) == 0.0:
            # Exclude borderless shaded background spans while keeping borderless filled FancyBboxPatch/Circle nodes
            continue
        try:
            p_bbox = patch.get_window_extent(renderer)
        except Exception:
            continue
        if float(p_bbox.width) <= 1.0 or float(p_bbox.height) <= 1.0:
            continue
        containers.append((patch, p_bbox))
    return containers


def _find_enclosing_container_2d(
    obj: mtext.Text,
    t_bbox: Bbox,
    containers: list[tuple[Any, Bbox]],
    fig_width_px: float,
) -> tuple[Any, Bbox] | None:
    cx = 0.5 * (float(t_bbox.x0) + float(t_bbox.x1))
    cy = 0.5 * (float(t_bbox.y0) + float(t_bbox.y1))
    obj_ax = obj.axes
    obj_z = obj.get_zorder()

    inner: list[tuple[float, Any, Bbox]] = []
    outer: list[tuple[float, Any, Bbox]] = []
    for patch, p_bbox in containers:
        if obj_ax is not None and patch.axes is not None and patch.axes is not obj_ax:
            continue
        if patch.get_zorder() > obj_z:
            continue
        if not (float(p_bbox.x0) <= cx <= float(p_bbox.x1) and float(p_bbox.y0) <= cy <= float(p_bbox.y1)):
            continue
        # Skip thin decorative divider/accent bars shorter than half the text height
        if float(p_bbox.height) < max(10.0, float(t_bbox.height) * 0.55):
            continue

        if isinstance(patch, Ellipse):
            if _is_rotated_ellipse(patch):
                try:
                    u, v = patch.get_transform().inverted().transform((cx, cy))
                    norm_r = math.hypot(float(u), float(v))
                except Exception:
                    pcx = 0.5 * (float(p_bbox.x0) + float(p_bbox.x1))
                    pcy = 0.5 * (float(p_bbox.y0) + float(p_bbox.y1))
                    rx = max(0.5 * float(p_bbox.width), 1e-6)
                    ry = max(0.5 * float(p_bbox.height), 1e-6)
                    norm_r = math.hypot((cx - pcx) / rx, (cy - pcy) / ry)
            else:
                pcx = 0.5 * (float(p_bbox.x0) + float(p_bbox.x1))
                pcy = 0.5 * (float(p_bbox.y0) + float(p_bbox.y1))
                rx = max(0.5 * float(p_bbox.width), 1e-6)
                ry = max(0.5 * float(p_bbox.height), 1e-6)
                norm_r = math.hypot((cx - pcx) / rx, (cy - pcy) / ry)
            if norm_r > 1.0:
                continue
            # Exclude huge translucent geometric coordinate spheres / Venn backdrop regions
            # when text sits off-center (opaque alpha >= 0.75 nodes remain true containers).
            fc = patch.get_facecolor()
            is_translucent_backdrop = (
                isinstance(fc, tuple) and len(fc) == 4 and float(fc[3]) < 0.75
            )
            if (
                is_translucent_backdrop
                and min(float(p_bbox.width), float(p_bbox.height)) > ELLIPSE_BACKDROP_MIN_DIM_PX
                and norm_r > ELLIPSE_BACKDROP_NORM_R
            ):
                continue

        area = _bbox_area(p_bbox)
        if float(p_bbox.width) < 0.92 * fig_width_px:
            inner.append((area, patch, p_bbox))
        else:
            outer.append((area, patch, p_bbox))

    pool = inner if inner else outer
    if not pool:
        return None
    pool.sort(key=lambda item: item[0])
    return pool[0][1], pool[0][2]


def _find_enclosing_patch_2d(
    obj: mtext.Text,
    t_bbox: Bbox,
    containers: list[tuple[Any, Bbox]],
    fig_width_px: float,
) -> Bbox | None:
    match = _find_enclosing_container_2d(obj, t_bbox, containers, fig_width_px)
    return match[1] if match is not None else None


def _compute_container_overflow(
    patch: Any,
    p_bbox: Bbox,
    t_bbox: Bbox,
) -> tuple[float, float, float, float]:
    """Compute (ov_l, ov_r, ov_b, ov_t) in pixels, including horizontal, vertical, and rotated chord overflow."""
    ov_l = max(0.0, float(p_bbox.x0) - float(t_bbox.x0))
    ov_r = max(0.0, float(t_bbox.x1) - float(p_bbox.x1))
    ov_b = max(0.0, float(p_bbox.y0) - float(t_bbox.y0))
    ov_t = max(0.0, float(t_bbox.y1) - float(p_bbox.y1))

    if isinstance(patch, Ellipse):
        if _is_rotated_ellipse(patch):
            try:
                tr = patch.get_transform()
                inv = tr.inverted()
                cx_e, cy_e = tr.transform((0.0, 0.0))
                x0, y0, x1, y1 = float(t_bbox.x0), float(t_bbox.y0), float(t_bbox.x1), float(t_bbox.y1)
                xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                sample_pts = (
                    (x0, y0),
                    (x0, y1),
                    (x1, y0),
                    (x1, y1),
                    (xm, y0),
                    (xm, y1),
                    (x0, ym),
                    (x1, ym),
                )
                for px, py in sample_pts:
                    u, v = inv.transform((px, py))
                    r = math.hypot(float(u), float(v))
                    if r > 1.0:
                        frac = 1.0 - (1.0 / r)
                        dx_ov = (px - float(cx_e)) * frac
                        dy_ov = (py - float(cy_e)) * frac
                        radial_ov = math.hypot(dx_ov, dy_ov)
                        if abs(dx_ov) >= abs(dy_ov):
                            if dx_ov < 0.0:
                                ov_l = max(ov_l, radial_ov)
                            else:
                                ov_r = max(ov_r, radial_ov)
                        else:
                            if dy_ov < 0.0:
                                ov_b = max(ov_b, radial_ov)
                            else:
                                ov_t = max(ov_t, radial_ov)
                return ov_l, ov_r, ov_b, ov_t
            except Exception:
                pass

        pcx = 0.5 * (float(p_bbox.x0) + float(p_bbox.x1))
        pcy = 0.5 * (float(p_bbox.y0) + float(p_bbox.y1))
        rx = max(0.5 * float(p_bbox.width), 1e-6)
        ry = max(0.5 * float(p_bbox.height), 1e-6)
        dy = min(ry * 0.98, max(abs(float(t_bbox.y0) - pcy), abs(float(t_bbox.y1) - pcy)))
        chord_rx = rx * math.sqrt(max(0.0, 1.0 - (dy / ry) ** 2))
        ov_l = max(ov_l, (pcx - chord_rx) - float(t_bbox.x0))
        ov_r = max(ov_r, float(t_bbox.x1) - (pcx + chord_rx))

        dx = min(rx * 0.98, max(abs(float(t_bbox.x0) - pcx), abs(float(t_bbox.x1) - pcx)))
        chord_ry = ry * math.sqrt(max(0.0, 1.0 - (dx / rx) ** 2))
        ov_b = max(ov_b, (pcy - chord_ry) - float(t_bbox.y0))
        ov_t = max(ov_t, float(t_bbox.y1) - (pcy + chord_ry))

    return ov_l, ov_r, ov_b, ov_t


def _check_2d_box_containment(
    fig: plt.Figure,
    renderer: Any,
    fig_name: str,
    lang: str,
    is_concept: bool,
    items: list[_TextItem],
) -> list[LayoutFinding]:
    """Check (a): 2D Box & Chord Containment + centered quantitative in-bar labels."""
    findings: list[LayoutFinding] = []
    containers = _collect_container_patches(fig, renderer, is_concept)
    bar_containers = [] if is_concept else _collect_bar_containers(fig, renderer)
    if not containers and not bar_containers:
        return findings

    excluded_roles = {
        "suptitle",
        "supxlabel",
        "supylabel",
        "title",
        "xlabel",
        "ylabel",
        "offset",
        "xtick",
        "ytick",
        "legend",
        "legend_title",
    }
    fig_width_px = float(fig.bbox.width)

    for item in items:
        if item.role in excluded_roles or item.has_badge:
            continue
        if is_concept and mfe._is_short_math_axis_label(item.text):
            continue
        is_horiz_text = item.rotation <= 15.0 or item.rotation >= 165.0
        is_vert_bar_text = (
            not is_concept
            and 80.0 <= item.rotation <= 100.0
            and str(item.artist.get_va()).lower() == "center"
        )
        if not (is_horiz_text or is_vert_bar_text):
            continue

        enclosing = (
            _find_enclosing_container_2d(item.artist, item.bbox, containers, fig_width_px)
            if is_horiz_text
            else None
        )
        if enclosing is None and bar_containers and (
            (is_horiz_text and str(item.artist.get_ha()).lower() == "center") or is_vert_bar_text
        ):
            cx = 0.5 * (float(item.bbox.x0) + float(item.bbox.x1))
            cy = 0.5 * (float(item.bbox.y0) + float(item.bbox.y1))
            min_bar_h = 10.0 if is_vert_bar_text else max(10.0, float(item.bbox.height) * 0.65)
            min_bar_w = max(10.0, float(item.bbox.width) * 0.65) if is_vert_bar_text else 10.0
            item_z = float(item.artist.get_zorder())
            best_bar: tuple[float, Any, Bbox] | None = None
            for bar_patch, bar_bb in bar_containers:
                if item.owner_ax is not None and bar_patch.axes is not None and bar_patch.axes is not item.owner_ax:
                    continue
                if float(bar_patch.get_zorder()) > item_z:
                    continue
                if float(bar_bb.height) < min_bar_h or float(bar_bb.width) < min_bar_w:
                    continue
                if float(bar_bb.x0) <= cx <= float(bar_bb.x1) and float(bar_bb.y0) <= cy <= float(bar_bb.y1):
                    area = _bbox_area(bar_bb)
                    if best_bar is None or area < best_bar[0]:
                        best_bar = (area, bar_patch, bar_bb)
            if best_bar is not None:
                enclosing = (best_bar[1], best_bar[2])

        if enclosing is None:
            continue

        patch, p_bbox = enclosing
        ov_l, ov_r, ov_b, ov_t = _compute_container_overflow(patch, p_bbox, item.bbox)

        horiz = max(ov_l, ov_r) > BOX_OVERFLOW_PX
        vert = max(ov_b, ov_t) > BOX_OVERFLOW_PX
        if not (horiz or vert):
            continue

        axis_tag = "H+V" if (horiz and vert) else ("H" if horiz else "V")
        kind = type(patch).__name__
        detail = (
            f"[{axis_tag}:{kind}] {item.snippet!r} "
            f"(ov_l={ov_l:.1f}px, ov_r={ov_r:.1f}px, ov_t={ov_t:.1f}px, ov_b={ov_b:.1f}px; "
            f"text={float(item.bbox.width):.0f}x{float(item.bbox.height):.0f}px "
            f"vs box={float(p_bbox.width):.0f}x{float(p_bbox.height):.0f}px, fs={item.fontsize:.1f}pt)"
        )
        findings.append(LayoutFinding(fig_name, lang, "BOX-OVERFLOW", "ERROR", detail))
    return findings


def _oblique_pair_really_collides(fig: plt.Figure, a: _TextItem, b: _TextItem) -> bool:
    """Distinguish true collisions from corner-bbox overlap on similarly rotated labels (+45 or -45 deg)."""
    ang_rad = math.radians(0.5 * (a.rotation + b.rotation))
    sin_a = math.sin(ang_rad)
    cos_a = math.cos(ang_rad)
    c1x = 0.5 * (float(a.bbox.x0) + float(a.bbox.x1))
    c1y = 0.5 * (float(a.bbox.y0) + float(a.bbox.y1))
    c2x = 0.5 * (float(b.bbox.x0) + float(b.bbox.x1))
    c2y = 0.5 * (float(b.bbox.y0) + float(b.bbox.y1))
    # Signed normal vector to baseline direction (cos_a, sin_a) is (-sin_a, cos_a)
    perp_dist = abs(-(c2x - c1x) * sin_a + (c2y - c1y) * cos_a)
    n_lines = max(len(a.text.splitlines()), len(b.text.splitlines()), 1)
    fs = max(a.fontsize, b.fontsize)
    line_h_px = fs * (float(fig.dpi) / 72.0) * n_lines * 1.1
    return perp_dist < line_h_px * 0.85


def _check_text_overlaps(
    fig: plt.Figure,
    fig_name: str,
    lang: str,
    items: list[_TextItem],
    *,
    strict_crowding: bool = False,
) -> tuple[list[LayoutFinding], set[tuple[int, int]]]:
    """Check (b): Deduplicated Text-vs-Text, same-axis tick overlap/crowding & suptitle/title overlap check."""
    findings: list[LayoutFinding] = []
    reported_pairs: set[tuple[int, int]] = set()
    crowding_sev = "ERROR" if strict_crowding else "WARN"
    n = len(items)

    for i in range(n):
        a = items[i]
        for j in range(i + 1, n):
            b = items[j]

            # Legend-vs-non-legend collisions are handled comprehensively by Check (c)
            # using the full Legend frame bbox so each legend collision reports cleanly once.
            if (a.legend_id is None) != (b.legend_id is None):
                continue

            ox, oy = _overlap_xy(a.bbox, b.bbox)

            # Filter clean oblique rotated label pairs (e.g., 35-45 deg or -45 deg x-ticks)
            a_oblique = 10.0 < a.rotation < 80.0 or 100.0 < a.rotation < 170.0
            b_oblique = 10.0 < b.rotation < 80.0 or 100.0 < b.rotation < 170.0
            if a_oblique and b_oblique and abs(a.rotation - b.rotation) < 15.0:
                if ox > 0.0 and oy > 0.0 and not _oblique_pair_really_collides(fig, a, b):
                    continue

            pair_key = (min(a.artist_id, b.artist_id), max(a.artist_id, b.artist_id))
            both_horiz = _is_near_horizontal(a.rotation) and _is_near_horizontal(b.rotation)
            min_h = min(float(a.bbox.height), float(b.bbox.height))
            min_w = min(float(a.bbox.width), float(b.bbox.width))

            # 1. Same-axis adjacent tick collision & crowding check
            if (
                a.role == b.role
                and a.role in ("xtick", "ytick")
                and a.owner_ax is not None
                and a.owner_ax is b.owner_ax
            ):
                if a.role == "xtick":
                    if oy > 2.0 and ox > TICK_OVERLAP_MIN_PX:
                        min_area = min(_bbox_area(a.bbox), _bbox_area(b.bbox))
                        ratio = (ox * oy) / max(min_area, 1e-6)
                        reported_pairs.add(pair_key)
                        detail = (
                            f"xtick:{a.snippet!r} <-> xtick:{b.snippet!r} "
                            f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TICK-OVERLAP", "ERROR", detail))
                        continue
                    if both_horiz and oy >= 0.5 * min_h and -TICK_CROWDING_GAP_PX <= ox <= TICK_OVERLAP_MIN_PX:
                        reported_pairs.add(pair_key)
                        gap = max(0.0, -ox)
                        detail = (
                            f"xtick:{a.snippet!r} <-> xtick:{b.snippet!r} "
                            f"(gap={gap:.1f}px, ox={ox:.1f}px, oy={oy:.1f}px)"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TICK-CROWDING", crowding_sev, detail))
                        continue
                else:
                    if ox > 2.0 and oy > TICK_OVERLAP_MIN_PX:
                        min_area = min(_bbox_area(a.bbox), _bbox_area(b.bbox))
                        ratio = (ox * oy) / max(min_area, 1e-6)
                        reported_pairs.add(pair_key)
                        detail = (
                            f"ytick:{a.snippet!r} <-> ytick:{b.snippet!r} "
                            f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TICK-OVERLAP", "ERROR", detail))
                        continue
                    if both_horiz and ox >= 0.5 * min_w and -TICK_CROWDING_GAP_PX <= oy <= TICK_OVERLAP_MIN_PX:
                        reported_pairs.add(pair_key)
                        gap = max(0.0, -oy)
                        detail = (
                            f"ytick:{a.snippet!r} <-> ytick:{b.snippet!r} "
                            f"(gap={gap:.1f}px, ox={ox:.1f}px, oy={oy:.1f}px)"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TICK-CROWDING", crowding_sev, detail))
                        continue

            # 2. Same-baseline horizontal text collision & crowding (catches wide strings where ratio < 0.15)
            if both_horiz and oy >= 0.55 * min_h and a.legend_id is None and b.legend_id is None:
                is_title_pair = a.role in ("suptitle", "title") or b.role in ("suptitle", "title")
                if not is_title_pair:
                    if ox > INLINE_OVERLAP_MIN_PX:
                        min_area = min(_bbox_area(a.bbox), _bbox_area(b.bbox))
                        ratio = (ox * oy) / max(min_area, 1e-6)
                        reported_pairs.add(pair_key)
                        detail = (
                            f"{a.role}:{a.snippet!r} <-> {b.role}:{b.snippet!r} "
                            f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TEXT-OVERLAP", "ERROR", detail))
                        continue
                    if (
                        a.role == "text"
                        and b.role == "text"
                        and a.owner_ax is not None
                        and a.owner_ax is b.owner_ax
                        and oy >= 0.60 * min_h
                        and -INLINE_CROWDING_GAP_PX <= ox <= INLINE_OVERLAP_MIN_PX
                    ):
                        reported_pairs.add(pair_key)
                        gap = max(0.0, -ox)
                        detail = (
                            f"text:{a.snippet!r} <-> text:{b.snippet!r} "
                            f"(gap={gap:.1f}px, ox={ox:.1f}px, oy={oy:.1f}px)"
                        )
                        findings.append(LayoutFinding(fig_name, lang, "TEXT-CROWDING", crowding_sev, detail))
                        continue

            if ox <= 0.0 or oy <= 0.0:
                continue

            min_area = min(_bbox_area(a.bbox), _bbox_area(b.bbox))
            ratio = (ox * oy) / max(min_area, 1e-6)

            is_title_pair = a.role in ("suptitle", "title") or b.role in ("suptitle", "title")
            if is_title_pair:
                if ox > PRIORITY_OVERLAP_MIN_PX and oy > PRIORITY_OVERLAP_MIN_PX:
                    reported_pairs.add(pair_key)
                    detail = (
                        f"{a.role}:{a.snippet!r} <-> {b.role}:{b.snippet!r} "
                        f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                    )
                    findings.append(LayoutFinding(fig_name, lang, "TITLE-OVERLAP", "ERROR", detail))
            else:
                if ox > TEXT_OVERLAP_MIN_PX and oy > TEXT_OVERLAP_MIN_PX and ratio > TEXT_OVERLAP_MIN_RATIO:
                    reported_pairs.add(pair_key)
                    detail = (
                        f"{a.role}:{a.snippet!r} <-> {b.role}:{b.snippet!r} "
                        f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                    )
                    findings.append(LayoutFinding(fig_name, lang, "TEXT-OVERLAP", "ERROR", detail))

    return findings, reported_pairs


def _check_text_clipping(
    fig: plt.Figure,
    renderer: Any,
    fig_name: str,
    lang: str,
    items: list[_TextItem],
) -> list[LayoutFinding]:
    """Check (d): Mid-glyph axes-border clipping on clip_on=True in-axes Text artists."""
    findings: list[LayoutFinding] = []
    for item in items:
        if item.role not in ("text", "badge") or item.owner_ax is None or not item.artist.get_clip_on():
            continue
        try:
            ax_bb = item.owner_ax.get_window_extent(renderer)
        except Exception:
            continue
        ov_l = max(0.0, float(ax_bb.x0) - float(item.visual_bbox.x0))
        ov_r = max(0.0, float(item.visual_bbox.x1) - float(ax_bb.x1))
        ov_b = max(0.0, float(ax_bb.y0) - float(item.visual_bbox.y0))
        ov_t = max(0.0, float(item.visual_bbox.y1) - float(ax_bb.y1))
        if max(ov_l, ov_r, ov_b, ov_t) > BOX_OVERFLOW_PX:
            detail = (
                f"{item.role}:{item.snippet!r} clipped by axes frame "
                f"(ov_l={ov_l:.1f}px, ov_r={ov_r:.1f}px, ov_t={ov_t:.1f}px, ov_b={ov_b:.1f}px)"
            )
            findings.append(LayoutFinding(fig_name, lang, "TEXT-CLIPPED", "ERROR", detail))
    return findings


def _check_scatter_and_canvas_bounds(
    fig: plt.Figure,
    renderer: Any,
    fig_name: str,
    lang: str,
    items: list[_TextItem],
) -> list[LayoutFinding]:
    """Check (d+): Scatter points clipped by xlim/ylim, out-of-axes Annotation anchors, and canvas overflow."""
    findings: list[LayoutFinding] = []
    fig_bb = fig.bbox

    # 1. Data-coordinate scatter points falling outside xlim/ylim
    for ax in _iter_all_axes(fig):
        if not ax.get_visible() or not ax.axison:
            continue
        is_polar = getattr(ax, "name", "") == "polar"
        x0, x1 = sorted(float(v) for v in ax.get_xlim())
        y0, y1 = sorted(float(v) for v in ax.get_ylim())
        dx = max(abs(x1 - x0), 1e-9)
        dy = max(abs(y1 - y0), 1e-9)
        ax_title = _snippet(ax.get_title() or "<axes>", 32)

        for coll in getattr(ax, "collections", ()):
            if not isinstance(coll, PathCollection) or not coll.get_visible():
                continue
            alpha = coll.get_alpha()
            if alpha is not None and float(alpha) <= 0.0:
                continue
            if coll.get_offset_transform() != ax.transData:
                continue
            offs = coll.get_offsets()
            if offs is None or len(offs) == 0:
                continue
            arr = np.asarray(offs, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            finite = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
            arr = arr[finite]
            if len(arr) == 0:
                continue
            if is_polar:
                oob_mask = (arr[:, 1] < y0 - 1e-6 * dy) | (arr[:, 1] > y1 + 1e-6 * dy)
            else:
                oob_mask = (
                    (arr[:, 0] < x0 - 1e-6 * dx)
                    | (arr[:, 0] > x1 + 1e-6 * dx)
                    | (arr[:, 1] < y0 - 1e-6 * dy)
                    | (arr[:, 1] > y1 + 1e-6 * dy)
                )
            n_oob = int(np.sum(oob_mask))
            if n_oob <= 0:
                continue
            n_tot = len(arr)
            sev = "ERROR" if (n_tot <= 15 or (n_oob / n_tot) >= 0.10) else "WARN"
            sample_pt = arr[oob_mask][0]
            detail = (
                f"axes={ax_title!r} has {n_oob}/{n_tot} scatter point(s) outside "
                f"xlim=[{x0:.3g},{x1:.3g}], ylim=[{y0:.3g},{y1:.3g}] "
                f"(sample=({sample_pt[0]:.3g}, {sample_pt[1]:.3g}))"
            )
            findings.append(LayoutFinding(fig_name, lang, "SCATTER-CLIPPED", sev, detail))

    # 2. Annotation data anchors outside xlim/ylim + rendered Annotations escaping figure canvas
    #    (inspect ALL visible Annotations directly, because Matplotlib's _check_xy() silently
    #    suppresses rendering when xy is outside axes, and clip_on=True annotations whose text
    #    floats outside axes bounds are filtered out of _collect_visible_texts!)
    checked_annot_ids: set[int] = set()
    for ann in fig.findobj(mtext.Annotation):
        checked_annot_ids.add(id(ann))
        if not ann.get_visible():
            continue
        alpha = ann.get_alpha()
        if alpha is not None and float(alpha) <= 0.0:
            continue
        raw_txt = (ann.get_text() or "").strip()
        if not raw_txt:
            continue
        ax = ann.axes
        if ax is not None and ax.get_visible() and ax.axison and ann.xycoords == "data":
            is_polar = getattr(ax, "name", "") == "polar"
            x0, x1 = sorted(float(v) for v in ax.get_xlim())
            y0, y1 = sorted(float(v) for v in ax.get_ylim())
            dx = max(abs(x1 - x0), 1e-9)
            dy = max(abs(y1 - y0), 1e-9)
            try:
                ax_x = float(ann.xy[0])
                ax_y = float(ann.xy[1])
            except Exception:
                ax_x = ax_y = float("nan")
            if math.isfinite(ax_x) and math.isfinite(ax_y):
                out_xy = (
                    (ax_y < y0 - 1e-6 * dy or ax_y > y1 + 1e-6 * dy)
                    if is_polar
                    else (
                        ax_x < x0 - 1e-6 * dx
                        or ax_x > x1 + 1e-6 * dx
                        or ax_y < y0 - 1e-6 * dy
                        or ax_y > y1 + 1e-6 * dy
                    )
                )
                if out_xy:
                    detail = (
                        f"annotation:{_snippet(raw_txt)!r} anchor xy=({ax_x:.3g}, {ax_y:.3g}) "
                        f"outside xlim=[{x0:.3g},{x1:.3g}], ylim=[{y0:.3g},{y1:.3g}]"
                    )
                    findings.append(LayoutFinding(fig_name, lang, "ANNOT-CLIPPED", "ERROR", detail))
                    continue

        if ann._check_xy(renderer):
            try:
                ann.update_positions(renderer)
                bb = mtext.Text.get_window_extent(ann, renderer)
                bp = ann.get_bbox_patch()
                if bp is not None and bp.get_visible():
                    pb = bp.get_window_extent(renderer)
                    if float(pb.width) > 0.5 and float(pb.height) > 0.5:
                        bb = _union_bbox(bb, pb)
            except Exception:
                continue
            if float(bb.width) > 0.5 and float(bb.height) > 0.5:
                ov_l = max(0.0, float(fig_bb.x0) - float(bb.x0))
                ov_r = max(0.0, float(bb.x1) - float(fig_bb.x1))
                ov_b = max(0.0, float(fig_bb.y0) - float(bb.y0))
                ov_t = max(0.0, float(bb.y1) - float(fig_bb.y1))
                if max(ov_l, ov_r, ov_b, ov_t) > BOX_OVERFLOW_PX:
                    detail = (
                        f"annotation:{_snippet(raw_txt)!r} escapes figure canvas "
                        f"(ov_l={ov_l:.1f}px, ov_r={ov_r:.1f}px, ov_t={ov_t:.1f}px, ov_b={ov_b:.1f}px)"
                    )
                    findings.append(LayoutFinding(fig_name, lang, "CANVAS-OVERFLOW", "ERROR", detail))

    # 3. Non-Annotation in-axes Text artists escaping figure canvas bounds (exclude 3D off-screen ticks)
    for item in items:
        if item.role not in ("text", "badge") or item.artist_id in checked_annot_ids:
            continue
        if item.owner_ax is None or getattr(item.owner_ax, "name", "") == "3d":
            continue
        bb = item.visual_bbox
        ov_l = max(0.0, float(fig_bb.x0) - float(bb.x0))
        ov_r = max(0.0, float(bb.x1) - float(fig_bb.x1))
        ov_b = max(0.0, float(fig_bb.y0) - float(bb.y0))
        ov_t = max(0.0, float(bb.y1) - float(fig_bb.y1))
        if max(ov_l, ov_r, ov_b, ov_t) > BOX_OVERFLOW_PX:
            sev = "ERROR" if max(ov_l, ov_r, ov_t) > BOX_OVERFLOW_PX else "WARN"
            detail = (
                f"{item.role}:{item.snippet!r} escapes figure canvas "
                f"(ov_l={ov_l:.1f}px, ov_r={ov_r:.1f}px, ov_t={ov_t:.1f}px, ov_b={ov_b:.1f}px)"
            )
            findings.append(LayoutFinding(fig_name, lang, "CANVAS-OVERFLOW", sev, detail))

    return findings


def _legend_label(leg: mlegend.Legend) -> str:
    title = leg.get_title()
    if title is not None and title.get_text().strip():
        return _snippet(title.get_text(), 28)
    labels = [t.get_text().strip() for t in leg.get_texts() if t.get_text().strip()]
    if not labels:
        return "<legend>"
    joined = ", ".join(labels[:2])
    if len(labels) > 2:
        joined += f", +{len(labels) - 2}"
    return _snippet(joined, 34)


def _check_legend_and_badge_overlaps(
    fig: plt.Figure,
    renderer: Any,
    fig_name: str,
    lang: str,
    items: list[_TextItem],
    reported_text_pairs: set[tuple[int, int]],
) -> list[LayoutFinding]:
    """Check (c): Legend bbox vs. any non-legend Text (and Legend vs. Legend + Badge vs. Text)."""
    findings: list[LayoutFinding] = []
    visible_legends: list[tuple[mlegend.Legend, Bbox, str]] = []

    for leg in fig.findobj(mlegend.Legend):
        if not leg.get_visible():
            continue
        try:
            lb = leg.get_window_extent(renderer)
        except Exception:
            continue
        if float(lb.width) <= 1.0 or float(lb.height) <= 1.0:
            continue
        visible_legends.append((leg, lb, _legend_label(leg)))

    # 1. Legend bbox vs. every visible Text artist NOT belonging to that Legend
    for leg, lb, llabel in visible_legends:
        leg_id = id(leg)
        for item in items:
            if item.legend_id == leg_id:
                continue
            ox, oy = _overlap_xy(lb, item.visual_bbox)
            if ox > PRIORITY_OVERLAP_MIN_PX and oy > PRIORITY_OVERLAP_MIN_PX:
                detail = (
                    f"legend[{llabel}] <-> {item.role}:{item.snippet!r} "
                    f"(ox={ox:.1f}px, oy={oy:.1f}px)"
                )
                findings.append(LayoutFinding(fig_name, lang, "LEGEND-OVERLAP", "ERROR", detail))

    # 2. Legend bbox vs. another Legend bbox
    for i in range(len(visible_legends)):
        _, lb1, lbl1 = visible_legends[i]
        for j in range(i + 1, len(visible_legends)):
            _, lb2, lbl2 = visible_legends[j]
            ox, oy = _overlap_xy(lb1, lb2)
            if ox > PRIORITY_OVERLAP_MIN_PX and oy > PRIORITY_OVERLAP_MIN_PX:
                detail = f"legend[{lbl1}] <-> legend[{lbl2}] (ox={ox:.1f}px, oy={oy:.1f}px)"
                findings.append(LayoutFinding(fig_name, lang, "LEGEND-OVERLAP", "ERROR", detail))

    # 3. Badge frame (Text with bbox_patch) vs. other non-legend Text (not already flagged in Check b)
    seen_badge_pairs: set[tuple[int, int]] = set()
    for b in items:
        if not b.has_badge or b.legend_id is not None:
            continue
        for other in items:
            if other.artist_id == b.artist_id or other.legend_id is not None:
                continue
            pair_key = (min(b.artist_id, other.artist_id), max(b.artist_id, other.artist_id))
            if pair_key in reported_text_pairs or pair_key in seen_badge_pairs:
                continue
            ox, oy = _overlap_xy(b.visual_bbox, other.visual_bbox)
            if ox <= PRIORITY_OVERLAP_MIN_PX or oy <= PRIORITY_OVERLAP_MIN_PX:
                continue
            min_area = min(_bbox_area(b.visual_bbox), _bbox_area(other.visual_bbox))
            ratio = (ox * oy) / max(min_area, 1e-6)
            is_title = other.role in ("suptitle", "title")
            if is_title or (ox > TEXT_OVERLAP_MIN_PX and oy > TEXT_OVERLAP_MIN_PX and ratio > TEXT_OVERLAP_MIN_RATIO):
                seen_badge_pairs.add(pair_key)
                detail = (
                    f"badge:{b.snippet!r} <-> {other.role}:{other.snippet!r} "
                    f"(ox={ox:.1f}px, oy={oy:.1f}px, ratio={ratio:.2f})"
                )
                findings.append(LayoutFinding(fig_name, lang, "BADGE-OVERLAP", "ERROR", detail))

    return findings


def _check_effective_font_floor(
    fig: plt.Figure,
    fig_name: str,
    lang: str,
    items: list[_TextItem],
    verbose: bool = False,
    strict_font_floor: bool = False,
) -> list[LayoutFinding]:
    """Check (e): Effective A4 PDF Print Font Size Floor (< 4.5pt WARN or ERROR if strict, < 5.2pt WARN)."""
    findings: list[LayoutFinding] = []
    fig_w_in, fig_h_in = fig.get_size_inches()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = 2 * max(0.10, float(plt.rcParams["savefig.pad_inches"]))
    scale = min(
        A4_MAX_W_IN / max(float(fig_w_in), tight.width + pad),
        A4_MAX_H_IN / max(float(fig_h_in), tight.height + pad),
    )

    err_items: list[tuple[float, _TextItem]] = []
    warn_items: list[tuple[float, _TextItem]] = []
    for item in items:
        eff_pt = item.fontsize * scale
        if eff_pt < EFF_PT_ERROR_FLOOR - 1e-6:
            err_items.append((eff_pt, item))
        elif eff_pt < EFF_PT_WARN_FLOOR - 1e-6:
            warn_items.append((eff_pt, item))

    def _emit_group(sev: str, group: list[tuple[float, _TextItem]]) -> None:
        if not group:
            return
        group.sort(key=lambda pair: (pair[0], pair[1].snippet))
        if verbose:
            for eff_pt, it in group:
                detail = (
                    f"{it.role}:{it.snippet!r} "
                    f"(eff={eff_pt:.2f}pt, raw={it.fontsize:.1f}pt, "
                    f"fig={fig_w_in:.2f}x{fig_h_in:.2f}in, scale={scale:.3f})"
                )
                findings.append(LayoutFinding(fig_name, lang, "FONT-FLOOR", sev, detail))
            return
        worst_eff, worst_it = group[0]
        samples = ", ".join(f"{it.snippet!r}({eff:.2f}pt)" for eff, it in group[:3])
        extra = f" (+{len(group) - 3} more)" if len(group) > 3 else ""
        detail = (
            f"min_eff={worst_eff:.2f}pt (raw={worst_it.fontsize:.1f}pt, "
            f"fig={fig_w_in:.2f}x{fig_h_in:.2f}in, count={len(group)}): {samples}{extra}"
        )
        findings.append(LayoutFinding(fig_name, lang, "FONT-FLOOR", sev, detail))

    _emit_group("ERROR" if strict_font_floor else "WARN", err_items)
    _emit_group("WARN", warn_items)
    return findings


class _WarningRecorder(logging.Handler):
    """Capture matplotlib.font_manager, matplotlib.mathtext, and missing-glyph UserWarnings."""

    def __init__(self, lang: str) -> None:
        super().__init__(level=logging.WARNING)
        self.lang = lang
        self.current_fig = "<init>"
        self.paused = False
        self.records: list[tuple[str, str, str]] = []  # (fig_name, source, msg)

    def emit(self, record: logging.LogRecord) -> None:
        if self.paused:
            return
        self.records.append((self.current_fig, record.name, record.getMessage()))

    def record_warning(
        self,
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
    ) -> None:
        if self.paused:
            return
        msg_str = str(message)
        fname_l = (filename or "").lower()
        if (
            "font_manager" in fname_l
            or "mathtext" in fname_l
            or _FONT_WARN_MSG_RE.search(msg_str)
        ):
            src = f"warnings.{category.__name__}"
            self.records.append((self.current_fig, src, msg_str))


class _TranslatingFormatter(mticker.Formatter):
    _omni_en_wrapped = True

    def __init__(
        self,
        orig: mticker.Formatter,
        translator: mfe.Translator,
        fig_name: str,
        trans_map: dict[str, str],
    ) -> None:
        self._orig = orig
        self._translator = translator
        self._fig_name = fig_name
        self._trans_map = trans_map

    def set_axis(self, axis: Any) -> None:
        super().set_axis(axis)
        self._orig.set_axis(axis)

    def set_locs(self, locs: Any = None) -> None:
        super().set_locs(locs)
        self._orig.set_locs(locs)

    def _tr(self, raw: object) -> str:
        s = str(raw)
        if not s:
            return s
        out = self._translator.translate(s, self._fig_name)
        if out != s:
            self._trans_map[out] = s
        return out

    def __call__(self, x: Any, pos: Any = None) -> str:
        raw = self._orig(x, pos)
        return self._tr(raw) if raw else raw

    def format_ticks(self, values: Any) -> list[str]:
        raws = self._orig.format_ticks(values)
        return [self._tr(r) if r else r for r in raws]


def _wrap_axis_formatter(
    axis: Any,
    translator: mfe.Translator,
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
            if mfe.CJK_RE.search(fmt.fmt):
                old_fmt = fmt.fmt
                new_fmt = translator.translate(old_fmt, fig_name)
                fmt.fmt = new_fmt
                if new_fmt != old_fmt:
                    fmt_orig_pattern[id(axis)] = (old_fmt, new_fmt)
            fmt._omni_en_wrapped = True
        elif isinstance(fmt, (mticker.FuncFormatter, mcat.StrCategoryFormatter)):
            setter(_TranslatingFormatter(fmt, translator, fig_name, tmap))


def _translate_and_layout_en(
    fig: plt.Figure,
    fig_name: str,
    translator: mfe.Translator,
    recorder: _WarningRecorder,
) -> None:
    """Apply the exact EN translation, typography, group sync, and auto-shrink pipeline of make_figures_en.py."""
    is_concept = "concept_" in fig_name

    orig_text_state: dict[int, tuple[str, float]] = {}
    for obj in fig.findobj(mtext.Text):
        orig_text_state[id(obj)] = (obj.get_text(), float(obj.get_fontsize()))

    axis_trans_map: dict[int, dict[str, str]] = {}
    fmt_orig_pattern: dict[int, tuple[str, str]] = {}
    for ax in fig.get_axes():
        _wrap_axis_formatter(ax.xaxis, translator, fig_name, axis_trans_map, fmt_orig_pattern)
        _wrap_axis_formatter(ax.yaxis, translator, fig_name, axis_trans_map, fmt_orig_pattern)

    legend_text_ids = {
        id(t) for leg in fig.findobj(mlegend.Legend) for t in leg.get_texts()
    }
    tick_text_ids = {
        id(t)
        for ax in fig.get_axes()
        for t in (*ax.get_xticklabels(), *ax.get_yticklabels())
    }
    title_group_ids = (
        set()
        if is_concept
        else {id(t) for t in mfe._main_subplot_title_artists(fig, orig_text_state)}
    )
    grouped_ids = legend_text_ids | tick_text_ids | title_group_ids

    for obj in fig.findobj(mtext.Text):
        old = obj.get_text()
        new = translator.translate(old, fig_name) if old else old
        if new != old:
            obj.set_text(new)
            if id(obj) not in grouped_ids:
                orig_old, orig_sz = orig_text_state.get(id(obj), (old, float(obj.get_fontsize())))
                fitted = mfe._compute_fitted_fontsize(orig_sz, orig_old, new, is_concept, min_size=6.2)
                if fitted < orig_sz - 1e-6:
                    obj.set_fontsize(fitted)
        mfe._apply_text_typography(obj, new)

    mfe._sync_semantic_groups(fig, is_concept, orig_text_state, axis_trans_map, fmt_orig_pattern)

    plt.rcParams["font.sans-serif"] = list(mfe.ENGLISH_SANS_FONTS)
    for wk in mfe.WEIGHT_RC_KEYS:
        if mfe._is_snappable_weight(plt.rcParams.get(wk)):
            plt.rcParams[wk] = "bold"

    # Enable strict EN font/mathtext warning capture now that translation is applied
    recorder.paused = False
    fig.canvas.draw()

    tick_text_ids = {
        id(t)
        for ax in fig.get_axes()
        for t in (*ax.get_xticklabels(), *ax.get_yticklabels())
    }
    grouped_ids = legend_text_ids | tick_text_ids | title_group_ids

    needs_redraw = False
    for obj in fig.findobj(mtext.Text):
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
                fitted = mfe._compute_fitted_fontsize(orig_sz, orig_old, new, is_concept, min_size=6.2)
                if fitted < float(obj.get_fontsize()) - 1e-6:
                    obj.set_fontsize(fitted)
        prev_fam = obj.get_fontfamily()
        prev_wt = obj.get_fontweight()
        mfe._apply_text_typography(obj, new)
        if obj.get_fontfamily() != prev_fam or obj.get_fontweight() != prev_wt:
            needs_redraw = True

    if mfe._sync_semantic_groups(fig, is_concept, orig_text_state, axis_trans_map, fmt_orig_pattern):
        needs_redraw = True

    if needs_redraw:
        fig.canvas.draw()

    # Run make_figures_en's auto-shrink pass so we audit the exact final EN rendered figure
    discard_en_violations: list[tuple[str, str, str]] = []
    mfe._check_and_fix_layout(fig, fig_name, is_concept, discard_en_violations)


def _audit_rendered_figure(
    fig: plt.Figure,
    fig_name: str,
    lang: str,
    *,
    verbose: bool = False,
    strict_font_floor: bool = False,
    strict_crowding: bool = False,
) -> list[LayoutFinding]:
    """Run Checks (a), (b), (c), (d), (e) on a drawn Matplotlib Figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    is_concept = "concept_" in fig_name
    items = _collect_visible_texts(fig, renderer)

    findings: list[LayoutFinding] = []
    findings.extend(_check_2d_box_containment(fig, renderer, fig_name, lang, is_concept, items))
    overlap_findings, reported_pairs = _check_text_overlaps(
        fig,
        fig_name,
        lang,
        items,
        strict_crowding=strict_crowding,
    )
    findings.extend(overlap_findings)
    findings.extend(
        _check_legend_and_badge_overlaps(fig, renderer, fig_name, lang, items, reported_pairs)
    )
    findings.extend(_check_text_clipping(fig, renderer, fig_name, lang, items))
    findings.extend(_check_scatter_and_canvas_bounds(fig, renderer, fig_name, lang, items))
    findings.extend(
        _check_effective_font_floor(
            fig,
            fig_name,
            lang,
            items,
            verbose=verbose,
            strict_font_floor=strict_font_floor,
        )
    )
    return findings


def _parse_only_tokens(raw_filters: list[str] | None) -> list[str]:
    if not raw_filters:
        return []
    tokens: list[str] = []
    for entry in raw_filters:
        for tok in entry.split(","):
            t = tok.strip()
            if t:
                tokens.append(t)
    return tokens


def _matches_token(candidate: str, token: str) -> bool:
    cand_l = candidate.lower()
    tok_l = token.lower()
    if _FIG_ID_TOKEN_RE.match(tok_l):
        return (
            cand_l == tok_l
            or cand_l == f"{tok_l}.png"
            or cand_l.startswith(f"{tok_l}_")
            or f"_{tok_l}_" in cand_l
        )
    return tok_l in cand_l


def _generator_matches_tokens(gen_name: str, script_rel: str, tokens: list[str]) -> bool:
    if not tokens:
        return True
    stem = gen_name[5:] if gen_name.startswith("make_") else gen_name
    for tok in tokens:
        if _matches_token(stem, tok) or _matches_token(script_rel, tok):
            return True
        if stem.startswith("fig00_") and _matches_token("fig00_omni_overview.png", tok):
            return True
    return False


def _script_might_match_tokens(script_rel: str, tokens: list[str]) -> bool:
    if not tokens:
        return True
    src = (ROOT / script_rel).read_text(encoding="utf-8")
    pngs = set(_FIG_PNG_RE.findall(src))
    for tok in tokens:
        if tok.lower() in script_rel.lower():
            return True
        if any(_matches_token(p, tok) for p in pngs):
            return True
    return False


def _audit_language(
    lang: str,
    only_tokens: list[str],
    *,
    verbose: bool = False,
    strict_font_floor: bool = False,
    strict_crowding: bool = False,
) -> tuple[list[str], list[LayoutFinding]]:
    """Run figure scripts in-process for `lang` ('zh' or 'en') with all writes redirected to a temp dir."""
    from codes.chapters.ch00 import io_contracts
    from scripts import quant_style

    translator: mfe.Translator | None = None
    if lang == "en":
        if not mfe.TRANSLATIONS_PATH.is_file():
            raise SystemExit(f"Missing translation table: {mfe.TRANSLATIONS_PATH}")
        translator = mfe.Translator(mfe.TRANSLATIONS_PATH)

    rc_snapshot = plt.rcParams.copy()
    orig_savefig = plt.Figure.savefig
    orig_rc_update = plt.rcParams.update
    orig_open = Image.open
    orig_pil_save = Image.Image.save
    orig_write_text = Path.write_text
    orig_write_bytes = Path.write_bytes
    orig_read_bytes = Path.read_bytes
    orig_write_json_report = io_contracts.write_json_report
    orig_audit_typography = quant_style.audit_figure_typography
    orig_chmod = os.chmod
    orig_replace = os.replace
    orig_showwarning = warnings.showwarning

    audited_figures: list[str] = []
    findings: list[LayoutFinding] = []
    recorder = _WarningRecorder(lang)
    mt_logger = logging.getLogger("matplotlib.mathtext")
    fm_logger = logging.getLogger("matplotlib.font_manager")
    mt_logger.addHandler(recorder)
    fm_logger.addHandler(recorder)

    def _custom_showwarning(message, category, filename, lineno, file=None, line=None):
        recorder.record_warning(message, category, filename, lineno)

    with tempfile.TemporaryDirectory(prefix=f"omni_fig_audit_{lang}_") as tmpd:
        tmp_path = Path(tmpd)
        tmp_figs = tmp_path / "figures"
        tmp_reports = tmp_path / "reports"
        tmp_figs.mkdir(parents=True, exist_ok=True)
        tmp_reports.mkdir(parents=True, exist_ok=True)

        def _is_figure_path(p: Path) -> bool:
            try:
                rp = p.resolve()
                if rp.parent in (FIGURES_ZH_DIR, FIGURES_EN_DIR):
                    return True
            except Exception:
                pass
            return len(p.parts) >= 2 and p.parts[-2] in ("figures", "figures_en")

        def _is_report_path(p: Path) -> bool:
            try:
                rp = p.resolve()
                if rp == REPORTS_DIR or REPORTS_DIR in rp.parents:
                    return True
            except Exception:
                pass
            return "reports" in p.parts

        def _remap_write_path(fp: Any) -> Path:
            p = Path(str(fp))
            if _is_figure_path(p):
                return tmp_figs / p.name
            if _is_report_path(p):
                return tmp_reports / p.name
            return p

        def hook_rc_update(mapping: Any, *args: Any, **kwargs: Any) -> Any:
            if lang == "en" and isinstance(mapping, dict):
                mapping = dict(mapping)
                if "font.sans-serif" in mapping:
                    mapping["font.sans-serif"] = list(mfe.ENGLISH_SANS_FONTS)
                for wk in mfe.WEIGHT_RC_KEYS:
                    if wk in mapping and mfe._is_snappable_weight(mapping[wk]):
                        mapping[wk] = "bold"
            return orig_rc_update(mapping, *args, **kwargs)

        def hook_savefig(self: plt.Figure, fname: Any, *args: Any, **kwargs: Any) -> Any:
            out_path = _remap_write_path(fname)
            fig_name = Path(str(fname)).name
            recorder.current_fig = fig_name

            if lang == "en":
                assert translator is not None
                _translate_and_layout_en(self, fig_name, translator, recorder)
            else:
                recorder.paused = False

            fig_findings = _audit_rendered_figure(
                self,
                fig_name,
                lang,
                verbose=verbose,
                strict_font_floor=strict_font_floor,
                strict_crowding=strict_crowding,
            )
            findings.extend(fig_findings)
            audited_figures.append(fig_name)

            res = orig_savefig(self, out_path, *args, **kwargs)
            if lang == "en":
                recorder.paused = True
            return res

        def hook_open(fp: Any, *args: Any, **kwargs: Any) -> Any:
            p = Path(str(fp))
            if _is_figure_path(p):
                cand = tmp_figs / p.name
                if cand.exists():
                    return orig_open(cand, *args, **kwargs)
            return orig_open(fp, *args, **kwargs)

        def hook_pil_save(self: Image.Image, fp: Any, *args: Any, **kwargs: Any) -> Any:
            return orig_pil_save(self, _remap_write_path(fp), *args, **kwargs)

        def hook_write_text(self: Path, *args: Any, **kwargs: Any) -> Any:
            if _is_report_path(self) or _is_figure_path(self):
                return orig_write_text(_remap_write_path(self), *args, **kwargs)
            return orig_write_text(self, *args, **kwargs)

        def hook_write_bytes(self: Path, data: Any, *args: Any, **kwargs: Any) -> Any:
            if _is_report_path(self) or _is_figure_path(self):
                return orig_write_bytes(_remap_write_path(self), data, *args, **kwargs)
            return orig_write_bytes(self, data, *args, **kwargs)

        def hook_read_bytes(self: Path) -> bytes:
            if _is_report_path(self):
                cand = tmp_reports / self.name
                if cand.exists():
                    return orig_read_bytes(cand)
            return orig_read_bytes(self)

        def hook_write_json_report(path: Any, payload: Any) -> Path:
            p = Path(str(path))
            if _is_report_path(p):
                dst = tmp_reports / p.name
                orig_write_text(
                    dst,
                    json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return dst
            return orig_write_json_report(path, payload)

        def hook_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
            p = Path(str(path))
            if _is_figure_path(p) or _is_report_path(p):
                target = _remap_write_path(p)
                if target.exists():
                    orig_chmod(target, mode, *args, **kwargs)
                return
            orig_chmod(path, mode, *args, **kwargs)

        def hook_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            dst_p = Path(str(dst))
            if _is_figure_path(dst_p) or _is_report_path(dst_p):
                orig_replace(src, _remap_write_path(dst_p), *args, **kwargs)
                return
            orig_replace(src, dst, *args, **kwargs)

        def hook_audit_typography(*args: Any, **kwargs: Any) -> Any:
            if lang == "en":
                prev_paused = recorder.paused
                recorder.paused = True
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        return orig_audit_typography(*args, **kwargs)
                finally:
                    recorder.paused = prev_paused
            return orig_audit_typography(*args, **kwargs)

        plt.rcParams.update = hook_rc_update
        plt.Figure.savefig = hook_savefig
        Image.open = hook_open
        Image.Image.save = hook_pil_save
        Path.write_text = hook_write_text
        Path.write_bytes = hook_write_bytes
        Path.read_bytes = hook_read_bytes
        io_contracts.write_json_report = hook_write_json_report
        quant_style.audit_figure_typography = hook_audit_typography
        os.chmod = hook_chmod
        os.replace = hook_replace
        warnings.showwarning = _custom_showwarning

        try:
            for sc in FIGURE_SCRIPTS:
                if not _script_might_match_tokens(sc, only_tokens):
                    continue
                plt.rcParams.clear()
                plt.rcParams.update(rc_snapshot)
                recorder.paused = (lang == "en")
                recorder.current_fig = f"<{Path(sc).name}>"

                ns = runpy.run_path(str(ROOT / sc), run_name="_omni_layout_audit_mod")
                configure_fonts = ns.get("configure_fonts")
                if callable(configure_fonts):
                    configure_fonts()

                generators = ns.get("GENERATORS")
                if not isinstance(generators, (list, tuple)):
                    raise RuntimeError(f"{sc} does not expose a GENERATORS sequence")

                selected = [
                    fn for fn in generators if _generator_matches_tokens(fn.__name__, sc, only_tokens)
                ]
                if not selected:
                    continue

                for fn in selected:
                    recorder.current_fig = fn.__name__.removeprefix("make_") + ".png"
                    recorder.paused = (lang == "en")
                    fn()
                    plt.close("all")
        finally:
            mt_logger.removeHandler(recorder)
            fm_logger.removeHandler(recorder)
            warnings.showwarning = orig_showwarning
            plt.rcParams.update = orig_rc_update
            plt.Figure.savefig = orig_savefig
            Image.open = orig_open
            Image.Image.save = orig_pil_save
            Path.write_text = orig_write_text
            Path.write_bytes = orig_write_bytes
            Path.read_bytes = orig_read_bytes
            io_contracts.write_json_report = orig_write_json_report
            quant_style.audit_figure_typography = orig_audit_typography
            os.chmod = orig_chmod
            os.replace = orig_replace
            plt.rcParams.clear()
            plt.rcParams.update(rc_snapshot)
            plt.close("all")

    seen_warn: set[tuple[str, str, str]] = set()
    for fig_name, src, msg in recorder.records:
        key = (fig_name, src, msg)
        if key in seen_warn:
            continue
        seen_warn.add(key)
        findings.append(LayoutFinding(fig_name, lang, "FONT-WARN", "ERROR", f"[{src}] {msg}"))

    return sorted(set(audited_figures)), findings


def _print_report(
    audited_counts: dict[str, int],
    findings: list[LayoutFinding],
    *,
    errors_only: bool = False,
) -> None:
    shown = [f for f in findings if (f.severity == "ERROR" or not errors_only)]
    shown.sort(key=lambda f: (0 if f.severity == "ERROR" else 1, f.figure, f.lang, f.category, f.detail))

    header = "FIGURE\tLANG\tCATEGORY\tSEVERITY\tDETAIL"
    print(header)
    for f in shown:
        detail_one_line = f.detail.replace("\t", " ").replace("\n", " ")
        print(f"{f.figure}\t{f.lang}\t{f.category}\t{f.severity}\t{detail_one_line}")

    err_count = sum(1 for f in findings if f.severity == "ERROR")
    warn_count = sum(1 for f in findings if f.severity == "WARN")
    by_cat: dict[str, int] = {}
    for f in findings:
        key = f"{f.category}:{f.severity}"
        by_cat[key] = by_cat.get(key, 0) + 1

    counts_str = ", ".join(f"{lg}={cnt}" for lg, cnt in audited_counts.items())
    cat_str = ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())) or "none"
    print(
        f"\nSUMMARY: audited=[{counts_str}] errors={err_count} warnings={warn_count} "
        f"breakdown=[{cat_str}]"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lang",
        choices=("zh", "en", "both"),
        default="both",
        help="Language variant(s) to audit (default: both)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="Optional figure filter (e.g. fig143 or fig59,fig36; repeatable)",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        default=False,
        help="Return non-zero exit code (1) if any ERROR-severity findings exist",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        default=False,
        help="Only print ERROR rows in the summary table (still counts WARN in summary)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="List individual offending Text artists for FONT-FLOOR instead of per-figure summary",
    )
    parser.add_argument(
        "--strict-font-floor",
        action="store_true",
        default=False,
        help="Promote effective A4 font size < 4.5 pt findings from WARN to ERROR",
    )
    parser.add_argument(
        "--strict-crowding",
        action="store_true",
        default=False,
        help="Promote TICK-CROWDING and TEXT-CROWDING findings from WARN to ERROR",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to write full machine-readable JSON findings",
    )
    args = parser.parse_args(argv)

    only_tokens = _parse_only_tokens(args.only)
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]

    audited_counts: dict[str, int] = {}
    all_findings: list[LayoutFinding] = []
    for lg in langs:
        figs, lg_findings = _audit_language(
            lg,
            only_tokens,
            verbose=args.verbose,
            strict_font_floor=args.strict_font_floor,
            strict_crowding=args.strict_crowding,
        )
        audited_counts[lg] = len(figs)
        all_findings.extend(lg_findings)

    if only_tokens and sum(audited_counts.values()) == 0:
        print(f"ERROR: --only filter {only_tokens!r} matched 0 figures.", file=sys.stderr)
        return 2

    _print_report(audited_counts, all_findings, errors_only=args.errors_only)

    if args.json_out is not None:
        payload = {
            "audited": audited_counts,
            "errors": sum(1 for f in all_findings if f.severity == "ERROR"),
            "warnings": sum(1 for f in all_findings if f.severity == "WARN"),
            "findings": [asdict(f) for f in all_findings],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    err_count = sum(1 for f in all_findings if f.severity == "ERROR")
    if args.fail_on_error and err_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
