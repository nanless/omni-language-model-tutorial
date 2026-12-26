#!/usr/bin/env python3
"""Deterministic beginner-friendly concept diagrams generator (Part 5: fig143 .. fig154, fig165 .. fig167).

Generates all 15 Phase-5 & Wave-2 visual-intuition diagrams covering Quickstart/Overview
through Chapters 0, 2, 4, 6, 9, 10, 11, 12, 14, 15, 16, and 17 with 256-color adaptive
palette quantization and embedded SHA-256 provenance chunks.
Self-contained: imports only standard libraries, numpy, matplotlib, and Pillow.

Usage (from repository root):
    .venv/bin/python scripts/concept_part5.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "figures"
SCRIPT_REL = "scripts/concept_part5.py"

PALETTE = {
    "blue": "#1F5A92",
    "rust": "#B84A2E",
    "teal": "#237263",
    "ochre": "#B88428",
    "slate": "#4E5968",
    "plum": "#7A4B7B",
    "bg": "#FAF8F3",
    "ink": "#1C1E21",
    "muted": "#5A554D",
    "line": "#CFC9BE",
}

TINTS = {
    "blue": "#EBF2F8",
    "rust": "#FAEEEA",
    "teal": "#EAF4F1",
    "ochre": "#FAF3E4",
    "slate": "#F0F2F5",
    "plum": "#F4EDF5",
    "white": "#FFFFFF",
}


def configure_fonts() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "text.color": PALETTE["ink"],
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "font.size": 9.0,
    })


def save_concept_png(fig: plt.Figure, out_path: Path, script_rel: str = SCRIPT_REL) -> Path:
    """Save figure with 256-color adaptive palette quantization + full provenance metadata."""
    from scripts.quant_style import prepare_print_layout

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prepare_print_layout(fig, concept=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    script_bytes = (ROOT / script_rel).read_bytes()
    script_sha256 = hashlib.sha256(script_bytes).hexdigest()
    digest16 = script_sha256[:16]
    style = "scripts/quant_style.py"
    gen_inputs = {script_rel: script_sha256, style: hashlib.sha256((ROOT / style).read_bytes()).hexdigest()}
    with Image.open(out_path) as img:
        quantized = img.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("FigureFilename", out_path.name)
        meta.add_text("SourceScript", script_rel)
        meta.add_text("SourceScriptDigest", digest16)
        meta.add_text("SourceScriptSHA256", script_sha256)
        meta.add_text("GeneratorInputs", json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")))
        quantized.save(out_path, format="PNG", optimize=True, pnginfo=meta, dpi=(160, 160))
    return out_path


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#1F5A92",
    lw: float = 1.2,
    fontsize: float = 8.4,
    text_color: str = "#1C1E21",
    rounding: float = 0.08,
    ha: str = "center",
    va: str = "center",
    linestyle: str = "-",
    ls: str | None = None,
    zorder: int = 3,
    pad_x: float = 0.14,
    pad_y: float = 0.12,
    linespacing: float = 1.32,
    fontweight: str | int = "normal",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls if ls is not None else linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        if ha == "center":
            tx = x + w / 2.0
        elif ha == "left":
            tx = x + pad_x
        else:
            tx = x + w - pad_x
        if va == "center":
            ty = y + h / 2.0
        elif va == "top":
            ty = y + h - pad_y
        else:
            ty = y + pad_y
        ax.text(
            tx,
            ty,
            text,
            ha=ha,
            va=va,
            fontsize=fontsize,
            color=text_color,
            zorder=zorder + 1,
            linespacing=linespacing,
            fontweight=fontweight,
        )
    return patch


def draw_header_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    ec: str,
    fc: str = "#FAF8F3",
    header_h: float = 0.44,
    title_fs: float = 8.8,
    rounding: float = 0.10,
    lw: float = 1.25,
    zorder: int = 2,
) -> None:
    draw_box(ax, x, y, w, h, "", fc=fc, ec=ec, lw=lw, rounding=rounding, zorder=zorder)
    draw_box(
        ax,
        x + 0.08,
        y + h - header_h - 0.07,
        w - 0.16,
        header_h,
        title,
        fc=ec,
        ec=ec,
        lw=0.8,
        fontsize=title_fs,
        text_color="#FFFFFF",
        fontweight=600,
        rounding=0.06,
        zorder=zorder + 1,
    )


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#4E5968",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 5,
    style: str = "-|>,head_length=5.5,head_width=3.4",
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_check_badge(ax: plt.Axes, cx: float, cy: float, r: float = 0.14, color: str = "#237263", zorder: int = 8) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="#FFFFFF", lw=1.0, zorder=zorder))
    ax.plot(
        [cx - 0.48 * r, cx - 0.10 * r, cx + 0.52 * r],
        [cy - 0.02 * r, cy - 0.40 * r, cy + 0.42 * r],
        color="#FFFFFF",
        lw=1.7,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 1,
    )


def draw_cross_badge(ax: plt.Axes, cx: float, cy: float, r: float = 0.14, color: str = "#B84A2E", zorder: int = 8) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="#FFFFFF", lw=1.0, zorder=zorder))
    d = 0.42 * r
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color="#FFFFFF", lw=1.7, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color="#FFFFFF", lw=1.7, solid_capstyle="round", zorder=zorder + 1)


def setup_canvas(
    figsize: tuple[float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
    title_fs: float = 11.8,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=title_fs, fontweight=600, color=PALETTE["ink"], pad=11)
    return fig, ax


# ---------------------------------------------------------------------------
# fig143: Quickstart / Overview — Four Reading Tracks & Four Math Gates Map
# ---------------------------------------------------------------------------

def make_fig143_concept_quickstart_tracks_map() -> Path:
    fig, ax = setup_canvas(
        (14.4, 6.05), (0, 14.4), (0, 6.05),
        "全书四条阅读轨道 (Track A–D) 与四关卡线性数学阶梯地铁图",
    )

    # Background vertical Math-Gate zones + independent HB-07 capstone exit (x from 2.38 to 14.20)
    gates = [
        (2.38, 2.32, "关卡 1A (Ch0 §0.1)", "采样 · 分贝 · 熵", TINTS["slate"], PALETTE["slate"]),
        (4.80, 1.90, "关卡 1B (§0.2)", "STFT · Conv1D · 注意力", TINTS["blue"], PALETTE["blue"]),
        (6.80, 3.16, "关卡 2a / 2b (Ch3–6 · §0.3 索引)", "RVQ · CTC · 多流 · OT-CFM", TINTS["teal"], PALETTE["teal"]),
        (10.06, 2.54, "关卡 3 (附录 C)", "高阶数学与前沿专题", TINTS["plum"], PALETTE["plum"]),
        (12.70, 1.50, "工程实战出口", "无需关卡 3", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for gx, gw, gtitle, gsub, gfc, gec in gates:
        draw_box(ax, gx, 0.90, gw, 4.90, "", fc=gfc, ec=gec, lw=1.0, ls="--", rounding=0.08, zorder=1)
        draw_box(ax, gx + 0.08, 5.36, gw - 0.16, 0.36, gtitle,
                 fc=gec, ec=gec, lw=0.7, fontsize=7.9, text_color="#FFFFFF", fontweight=600, rounding=0.05, zorder=2)
        ax.text(gx + gw / 2.0, 5.15, gsub, ha="center", va="center", fontsize=7.4, color=gec, fontweight=600, zorder=2)

    # 8 Station columns aligned cleanly across the 4 Math Gates + standalone HB-07 exit
    stations = [
        (2.98, "00a 入门前哨\n4 实验 15 分钟"),
        (4.12, "Ch1 问题定义\n六大范式"),
        (5.75, "Ch2 声学前端\nMel 与 SSL"),
        (7.58, "Ch3–6 编解码\n与多流主干"),
        (9.14, "Ch7–16 理解\n双工/RL/部署"),
        (10.74, "Ch17–20 扩散\n空间/具身/临床"),
        (11.98, "附录 C\n高阶数学证明"),
        (13.45, "HB-07\n端到端实战"),
    ]
    for sx, sname in stations:
        ax.plot([sx, sx], [1.46, 4.52], color=PALETTE["line"], lw=0.95, ls=":", zorder=2)
        ax.text(sx, 1.36, sname, ha="center", va="top", fontsize=7.7, color=PALETTE["ink"], linespacing=1.22, zorder=4)

    # 4 Colored Metro Lines (Track A..D), 100% aligned with 00_overview.md track table
    tracks = [
        ("Track A · 工程选型", "6～8 小时", 4.26, PALETTE["rust"], [0, 1, 4], [2, 3]),
        ("Track B · 核心主线", "约 6 周", 3.40, PALETTE["teal"], [0, 1, 2, 3, 4, 7], [5, 6]),
        ("Track C · DSP/LLM", "2～4 周", 2.54, PALETTE["blue"], [0, 3, 4, 7], [1, 2, 5, 6]),
        ("Track D · 前沿深研", "10～14 周", 1.68, PALETTE["plum"], [0, 1, 2, 3, 4, 5, 6, 7], []),
    ]

    for tlabel, tdur, ty, tcol, stops, skips in tracks:
        # Left track badge card
        draw_box(ax, 0.20, ty - 0.30, 2.02, 0.60, f"{tlabel}\n{tdur}",
                 fc="#FFFFFF", ec=tcol, lw=1.45, fontsize=8.1, text_color=tcol, fontweight=600, rounding=0.07, zorder=4)
        # Connector from badge to first stop
        first_x = stations[stops[0]][0]
        ax.plot([2.24, first_x], [ty, ty], color=tcol, lw=2.8, zorder=3)

        # Draw segments between consecutive stops (solid if adjacent, dashed bypass arc if skipping stations)
        for i in range(len(stops) - 1):
            s0, s1 = stops[i], stops[i + 1]
            x0, x1 = stations[s0][0], stations[s1][0]
            if s1 - s0 == 1:
                ax.plot([x0, x1], [ty, ty], color=tcol, lw=3.2, zorder=3)
            else:
                # Subtle arched dashed express skip over bypassed stations
                xs_arc = np.linspace(x0, x1, 40)
                u = (xs_arc - x0) / (x1 - x0)
                ys_arc = ty + 0.21 * np.sin(np.pi * u)
                ax.plot(xs_arc, ys_arc, color=tcol, lw=2.1, ls="--", zorder=3)
                lbl_x = (x0 + x1) / 2.0
                if tcol == PALETTE["rust"] and s0 == 1 and s1 == 4:
                    lbl_x = 5.75
                ax.text(
                    lbl_x, ty + 0.25, "跳读", ha="center", va="bottom",
                    fontsize=7.6, color=tcol, fontweight=600, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=1.0),
                )

        # Draw crisp metro station dots
        for s_idx in stops:
            sx = stations[s_idx][0]
            ax.add_patch(Circle((sx, ty), 0.13, facecolor=tcol, edgecolor="#FFFFFF", lw=1.5, zorder=6))
            ax.add_patch(Circle((sx, ty), 0.055, facecolor="#FFFFFF", edgecolor="none", zorder=7))

        # Small hollow markers on skipped / optional stations
        for s_idx in skips:
            sx = stations[s_idx][0]
            ax.add_patch(Circle((sx, ty), 0.085, facecolor="#FFFFFF", edgecolor=tcol, lw=1.15, ls="--", zorder=5))

    # Track A exact coverage callout aligned with 00_overview.md (Ch9–10, 11.2, 14.2–14.3, 15)
    draw_box(ax, 7.04, 4.55, 2.80, 0.37, "Ch9–10、11.2、14.2～14.3 与 15",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.5, text_color=PALETTE["rust"], fontweight=600, rounding=0.05, zorder=6)

    # Track C exact scope & cross-domain callouts (aligned with 00_overview.md)
    draw_box(ax, 4.24, 2.04, 1.40, 0.33, "LLM 补 Ch1–2",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.90, ls="--", fontsize=7.3, text_color=PALETTE["blue"], fontweight=600, rounding=0.05, zorder=6)
    draw_box(ax, 7.22, 2.75, 2.28, 0.34, "直通 Ch3、5–6 与 9–14",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.90, fontsize=7.5, text_color=PALETTE["blue"], fontweight=600, rounding=0.05, zorder=6)
    draw_box(ax, 10.14, 2.04, 1.24, 0.33, "DSP 补 Ch18",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.90, ls="--", fontsize=7.3, text_color=PALETTE["blue"], fontweight=600, rounding=0.05, zorder=6)

    # Bottom concise legend bar
    draw_box(ax, 0.20, 0.16, 14.00, 0.50,
             "读图规则：实心彩圈 = 必停精读   |   虚线拱桥 / 空心圈 = 首遍跳过或按需选读   |   仅 Track D 实心停靠关卡 3（附录 C）；HB-07 实战独立于关卡 3 之外",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.05, fontsize=8.3, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig143_concept_quickstart_tracks_map.png")


# ---------------------------------------------------------------------------
# fig144: Ch 0 / Ch 5 — 5-Frame CTC Trellis & Collapse Order Bug ("book")
# ---------------------------------------------------------------------------

def make_fig144_concept_ctc_trellis_collapse() -> Path:
    fig, ax = setup_canvas(
        (13.2, 5.65), (0, 13.2), (0, 5.65),
        'CTC 空白符 "_" 折叠法则与 5 帧格点路径追踪（具体词例："book"）',
    )

    # ---- Left Panel (a): 5-Frame CTC Trellis ----
    draw_header_card(
        ax, 0.20, 0.78, 6.75, 4.72,
        '(a) 5 帧 CTC 发射格点：合法路径 ["b","o","_","o","k"] 经 "_" 分隔双写',
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.7,
    )

    symbols = ['"b"', '"o"', '"_" (空白)', '"k"']
    # y positions top-to-bottom: b, o, _, k
    row_ys = [4.28, 3.44, 2.60, 1.76]
    col_xs = [1.85, 2.95, 4.05, 5.15, 6.25]

    # Grid guide lines & labels
    for r, (sym, ry) in enumerate(zip(symbols, row_ys)):
        ax.plot([1.50, 6.60], [ry, ry], color=PALETTE["line"], lw=0.85, zorder=2)
        c_lbl = PALETTE["ochre"] if r == 2 else PALETTE["ink"]
        ax.text(1.42, ry, sym, ha="right", va="center", fontsize=8.7, fontweight=600, color=c_lbl, zorder=5)

    for c, cx in enumerate(col_xs):
        ax.plot([cx, cx], [1.45, 4.62], color=PALETTE["line"], lw=0.8, ls=":", zorder=2)
        ax.text(cx, 4.72, f"$t={c+1}$", ha="center", va="bottom", fontsize=8.6, fontweight=600, color=PALETTE["slate"], zorder=5)

    # Highlight the blank row subtly
    ax.add_patch(Rectangle((1.50, 2.26), 5.12, 0.68, facecolor=TINTS["ochre"], edgecolor="none", alpha=0.55, zorder=1))

    # Draw all background lattice nodes
    for r, ry in enumerate(row_ys):
        for c, cx in enumerate(col_xs):
            ax.add_patch(Circle((cx, ry), 0.17, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=1.0, zorder=3))

    # Secondary comparison path (strictly 5 frames, NEVER touches blank "_": b -> o -> o -> o -> k -> "bok")
    bad_path = [(0, 0), (1, 1), (2, 1), (3, 1), (4, 3)]
    # Mark intermediate t=3 "o" node distinctly with rust dashed ring so all 5 nodes are crystal clear
    ax.add_patch(Circle((col_xs[2], row_ys[1]), 0.18, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.35, ls="--", zorder=5))
    ax.text(col_xs[2], row_ys[1], "o", ha="center", va="center", fontsize=8.5, fontweight=600, color=PALETTE["rust"], zorder=6)

    for i in range(len(bad_path) - 1):
        c0, r0 = bad_path[i]
        c1, r1 = bad_path[i + 1]
        dx = col_xs[c1] - col_xs[c0]
        dy = row_ys[r1] - row_ys[r0]
        dist = math.hypot(dx, dy)
        pad = 0.21
        if r0 == r1:
            # Gentle upward arch above the "o" row, anchored strictly on circle circumferences
            p0 = (col_xs[c0] + pad * 0.85, row_ys[r0] + pad * 0.52)
            p1 = (col_xs[c1] - pad * 0.85, row_ys[r1] + pad * 0.52)
            rad_val = -0.26
        else:
            # Parallel-shifted cleanly above/right of the teal path, anchored strictly on circle circumferences
            nx, ny = -dy / dist, dx / dist  # upward-right unit normal
            shift = 0.08
            p0 = (col_xs[c0] + dx / dist * pad + nx * shift, row_ys[r0] + dy / dist * pad + ny * shift)
            p1 = (col_xs[c1] - dx / dist * pad + nx * shift, row_ys[r1] - dy / dist * pad + ny * shift)
            rad_val = 0.0
        draw_arrow(
            ax, p0, p1,
            color=PALETTE["rust"], lw=1.45, ls="--", rad=rad_val, zorder=5,
            style="-|>,head_length=4.8,head_width=3.0",
        )
    ax.text(4.05, 3.88, '缺 "_" 路径 (b-o-o-o-k) → "bok"', ha="center", va="bottom", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=6)

    # Primary valid path for "book": t1:b(0), t2:o(1), t3:_(2), t4:o(1), t5:k(3)
    good_path = [(0, 0), (1, 1), (2, 2), (3, 1), (4, 3)]
    node_lbls = ["b", "o", "_", "o", "k"]
    for i in range(len(good_path) - 1):
        c0, r0 = good_path[i]
        c1, r1 = good_path[i + 1]
        dx = col_xs[c1] - col_xs[c0]
        dy = row_ys[r1] - row_ys[r0]
        dist = math.hypot(dx, dy)
        pad = 0.21
        p0 = (col_xs[c0] + dx / dist * pad, row_ys[r0] + dy / dist * pad)
        p1 = (col_xs[c1] - dx / dist * pad, row_ys[r1] - dy / dist * pad)
        draw_arrow(ax, p0, p1, color=PALETTE["teal"], lw=2.3, zorder=6, style="-|>,head_length=6.0,head_width=3.8")

    for (c, r), nlbl in zip(good_path, node_lbls):
        col = PALETTE["ochre"] if r == 2 else PALETTE["teal"]
        ax.add_patch(Circle((col_xs[c], row_ys[r]), 0.20, facecolor=col, edgecolor="#FFFFFF", lw=1.4, zorder=7))
        ax.text(col_xs[c], row_ys[r], nlbl, ha="center", va="center", fontsize=9.0, fontweight=600, color="#FFFFFF", zorder=8)

    # Callout pointing to t=3 blank divider
    draw_box(ax, 2.55, 0.94, 3.05, 0.46, '关键：$t=3$ 的 "_" 隔开两个相邻 "o"',
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=8.1, text_color=PALETTE["ink"], fontweight=600, rounding=0.06, zorder=6)
    draw_arrow(ax, (4.05, 1.43), (4.05, 2.36), color=PALETTE["ochre"], lw=1.45, zorder=6)

    # ---- Right Panel (b): Correct Order vs Fatal Bug ----
    draw_header_card(
        ax, 7.20, 0.78, 5.80, 4.72,
        '(b) 同一路径 ["b","o","_","o","k"] 两种折叠顺序对比',
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.7,
    )

    def draw_token_strip(x0: float, y0: float, toks: list[str], w_cell: float = 0.42, h_cell: float = 0.36, hl_blank: bool = True) -> float:
        x = x0
        for tk in toks:
            if tk == "_":
                fc, ec, tc = (TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"]) if hl_blank else (TINTS["slate"], PALETTE["slate"], PALETTE["slate"])
            else:
                fc, ec, tc = "#FFFFFF", PALETTE["blue"], PALETTE["ink"]
            draw_box(ax, x, y0, w_cell, h_cell, tk, fc=fc, ec=ec, lw=1.05, fontsize=8.6, text_color=tc, fontweight=600, rounding=0.05, zorder=5)
            x += w_cell + 0.06
        return x - 0.06

    # Top Sub-card: Correct Order (Teal)
    draw_box(ax, 7.42, 2.94, 5.36, 1.92, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.35, rounding=0.08, zorder=3)
    draw_check_badge(ax, 7.72, 4.58, r=0.14, color=PALETTE["teal"], zorder=6)
    ax.text(7.96, 4.58, '正确顺序：先合并相邻重复 → 再删空白 "_"', ha="left", va="center",
            fontsize=8.6, fontweight=600, color=PALETTE["teal"], zorder=6)

    # Step 1 & Step 2 flow inside Correct card
    draw_token_strip(7.58, 3.86, ["b", "o", "_", "o", "k"], w_cell=0.38, h_cell=0.36)
    draw_arrow(ax, (9.80, 4.04), (10.30, 4.04), color=PALETTE["teal"], lw=1.5)
    ax.text(10.05, 4.26, "①去重", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight=600)
    draw_token_strip(10.36, 3.86, ["b", "o", "_", "o", "k"], w_cell=0.38, h_cell=0.36)

    draw_arrow(ax, (11.43, 3.82), (11.43, 3.47), color=PALETTE["teal"], lw=1.5)
    ax.text(11.54, 3.645, '②删除 "_"', ha="left", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600)
    ax.text(7.60, 3.23, '无相邻重复，"_" 守住两 "o" →', ha="left", va="center", fontsize=8.0, color=PALETTE["muted"], zorder=5)
    draw_box(ax, 10.47, 3.02, 1.92, 0.42, '结果："book"', fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3,
             fontsize=9.0, text_color=PALETTE["teal"], fontweight=600, rounding=0.06, zorder=6)

    # Bottom Sub-card: Fatal Bug (Rust)
    draw_box(ax, 7.42, 0.94, 5.36, 1.86, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.35, rounding=0.08, zorder=3)
    draw_cross_badge(ax, 7.72, 2.54, r=0.14, color=PALETTE["rust"], zorder=6)
    ax.text(7.96, 2.54, '致命错误：先删空白 "_" → 再合并重复', ha="left", va="center",
            fontsize=8.6, fontweight=600, color=PALETTE["rust"], zorder=6)

    draw_token_strip(7.58, 1.84, ["b", "o", "_", "o", "k"], w_cell=0.38, h_cell=0.36)
    draw_arrow(ax, (9.80, 2.02), (10.48, 2.02), color=PALETTE["rust"], lw=1.5)
    ax.text(10.14, 2.24, '①误删 "_"', ha="center", va="bottom", fontsize=7.8, color=PALETTE["rust"], fontweight=600)
    draw_token_strip(10.54, 1.84, ["b", "o", "o", "k"], w_cell=0.40, h_cell=0.36)

    draw_arrow(ax, (11.43, 1.80), (11.43, 1.46), color=PALETTE["rust"], lw=1.5)
    ax.text(11.54, 1.63, "②合并重复", ha="left", va="center", fontsize=7.9, color=PALETTE["rust"], fontweight=600)
    ax.text(7.60, 1.22, '两个 "o" 相撞并被吞并 →', ha="left", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=5)
    draw_box(ax, 10.47, 1.01, 1.92, 0.42, '结果："bok" !', fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3,
             fontsize=9.0, text_color=PALETTE["rust"], fontweight=600, rounding=0.06, zorder=6)

    # Bottom summary banner
    draw_box(ax, 0.20, 0.14, 12.80, 0.48,
             'CTC 坍缩映射 B(π) 核心铁律：空白符 "_" 并非普通静音，而是区分长音拖尾 ("b-o-o-o-k"→"bok") 与真实双写 ("b-o-_-o-k"→"book") 的唯一边界！',
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=8.35, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig144_concept_ctc_trellis_collapse.png")


# ---------------------------------------------------------------------------
# fig145: Ch 0 / Ch 2 — 3-Layer Dilated 1D Conv: Symmetric Same vs Causal Pad
# ---------------------------------------------------------------------------

def make_fig145_concept_conv1d_causal_padding() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.80), (0, 13.4), (0, 5.80),
        "3 层空洞 1D 卷积感受野 (k=3, d=1, 2, 4)：对称 Same 填充 vs 严格因果左填充",
    )

    ys = [1.80, 2.66, 3.52, 4.38]  # L0(input), L1(d=1), L2(d=2), L3(d=4 output)
    layer_lbls = ["L0 ($x[t]$)", "L1 ($d=1$)", "L2 ($d=2$)", "L3 ($d=4$)"]

    # ---- Panel (a): Symmetric Same Padding (Rust — Future Leak!) ----
    draw_header_card(
        ax, 0.18, 0.78, 6.42, 4.86,
        "(a) 对称 Same 填充：偷看未来（前瞻 Lookahead = +7 帧）",
        ec=PALETTE["rust"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.7,
    )
    cx_a = 3.75
    dx_a = 0.345
    # Shaded future zone t > t_0
    ax.add_patch(Rectangle((cx_a + 0.16, 1.36), 2.52, 3.46, facecolor=TINTS["rust"], edgecolor="none", alpha=0.72, zorder=2))
    ax.plot([cx_a + 0.16, cx_a + 0.16], [1.34, 4.86], color=PALETTE["rust"], lw=1.5, ls="--", zorder=6)
    ax.text(cx_a + 1.42, 4.46, "未来区 ($t > t_0$)\n实时流式尚未到达!", ha="center", va="center",
            fontsize=8.0, color=PALETTE["rust"], fontweight=600, zorder=7)

    # Layer labels on left
    for ly, llbl in zip(ys, layer_lbls):
        ax.text(0.32, ly, llbl, ha="left", va="center", fontsize=7.8, color=PALETTE["slate"], fontweight=600, zorder=5)

    # Exact symmetric receptive-field node offsets at each layer (k=3, d=1,2,4)
    # L3={0}, L2={-4,0,+4}, L1={-6,-4,-2,0,+2,+4,+6}, L0={-7..+7}
    sym_nodes = [
        list(range(-7, 8)),
        [-6, -4, -2, 0, 2, 4, 6],
        [-4, 0, 4],
        [0],
    ]
    dilations = [1, 2, 4]
    # Draw edges L3->L2->L1->L0
    for lvl in range(3):
        d = dilations[lvl]
        for p in sym_nodes[lvl + 1]:
            for off in (-d, 0, d):
                child = p + off
                is_leak = (p > 0) or (child > 0)
                col = PALETTE["rust"] if is_leak else PALETTE["blue"]
                ax.plot(
                    [cx_a + child * dx_a, cx_a + p * dx_a],
                    [ys[lvl], ys[lvl + 1]],
                    color=col,
                    lw=1.35 if is_leak else 1.15,
                    alpha=0.85 if is_leak else 0.72,
                    zorder=4,
                )
    # Draw nodes
    for lvl, offs in enumerate(sym_nodes):
        for off in offs:
            nx = cx_a + off * dx_a
            if lvl == 3:
                fc, ec, r = PALETTE["rust"], "#FFFFFF", 0.145
            elif off > 0:
                fc, ec, r = PALETTE["rust"], "#FFFFFF", 0.11
            elif off == 0:
                fc, ec, r = PALETTE["blue"], "#FFFFFF", 0.115
            else:
                fc, ec, r = TINTS["blue"], PALETTE["blue"], 0.105
            ax.add_patch(Circle((nx, ys[lvl]), r, facecolor=fc, edgecolor=ec, lw=1.1, zorder=6))

    ax.text(cx_a, ys[3] + 0.23, "$y[t_0]$", ha="center", va="bottom", fontsize=8.0, color=PALETTE["rust"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.07", fc="#FFFFFF", ec="none", alpha=0.95), zorder=7)
    # Time axis labels under L0 (a)
    for off, lbl in [(-7, "$t_0-7$"), (-4, "$-4$"), (0, "$t_0$"), (4, "$+4$"), (7, "$t_0+7$")]:
        col = PALETTE["rust"] if off > 0 else PALETTE["ink"]
        ax.text(cx_a + off * dx_a, 1.54, lbl, ha="center", va="top", fontsize=7.9, color=col, fontweight=600 if off in (0, 7) else "normal", zorder=6)

    # Bottom status pill in (a)
    draw_box(ax, 0.38, 0.90, 6.02, 0.38, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, rounding=0.05, zorder=5)
    draw_cross_badge(ax, 0.62, 1.09, r=0.11, color=PALETTE["rust"], zorder=7)
    ax.text(0.84, 1.09, "向右泄漏 +7 帧未来采样 → 必须攒够未来帧，破坏低延迟流式", ha="left", va="center",
            fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=6)

    # ---- Panel (b): Strictly Causal Left Padding (Teal — Zero Leak!) ----
    draw_header_card(
        ax, 6.80, 0.78, 6.42, 4.86,
        "(b) 严格因果左填充：零未来泄漏（前瞻 = 0，流式即刻可用）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.7,
    )
    x_t0_b = 12.05
    dx_b = 0.305
    # Safe past cone tint vs forbidden future wall
    ax.add_patch(Polygon(
        [(x_t0_b - 14 * dx_b - 0.18, ys[0] - 0.15), (x_t0_b + 0.15, ys[0] - 0.15),
         (x_t0_b + 0.15, ys[3] + 0.22), (x_t0_b - 0.25, ys[3] + 0.22)],
        closed=True, facecolor=TINTS["teal"], edgecolor="none", alpha=0.68, zorder=2,
    ))
    ax.plot([x_t0_b + 0.17, x_t0_b + 0.17], [1.34, 4.86], color=PALETTE["teal"], lw=1.7, ls="--", zorder=6)
    ax.text(x_t0_b + 0.62, 3.48, "未来区\n$t > t_0$\n零连线!", ha="center", va="center",
            fontsize=8.0, color=PALETTE["teal"], fontweight=600, zorder=7)

    # Draw 2 grayed-out future input samples to visually prove zero leak
    for fut in (1, 2):
        ax.add_patch(Circle((x_t0_b + fut * dx_b + 0.10, ys[0]), 0.10, facecolor=TINTS["slate"], edgecolor=PALETTE["line"], lw=1.0, ls=":", zorder=5))
    ax.text(x_t0_b + 1.5 * dx_b + 0.10, 1.54, "$+1,+2$", ha="center", va="top", fontsize=7.7, color=PALETTE["muted"], zorder=6)

    # Exact causal dilated receptive field (k=3, d=1,2,4): left-only offsets {0, -d, -2d}
    causal_nodes = [
        list(range(-14, 1)),
        [0, -2, -4, -6, -8, -10, -12],
        [0, -4, -8],
        [0],
    ]
    for lvl in range(3):
        d = dilations[lvl]
        for p in causal_nodes[lvl + 1]:
            for off in (-2 * d, -d, 0):
                child = p + off
                ax.plot(
                    [x_t0_b + child * dx_b, x_t0_b + p * dx_b],
                    [ys[lvl], ys[lvl + 1]],
                    color=PALETTE["teal"], lw=1.2, alpha=0.80, zorder=4,
                )
    for lvl, offs in enumerate(causal_nodes):
        for off in offs:
            nx = x_t0_b + off * dx_b
            if lvl == 3 or off == 0:
                fc, ec, r = PALETTE["teal"], "#FFFFFF", 0.135 if lvl == 3 else 0.11
            else:
                fc, ec, r = TINTS["teal"], PALETTE["teal"], 0.10
            ax.add_patch(Circle((nx, ys[lvl]), r, facecolor=fc, edgecolor=ec, lw=1.1, zorder=6))

    # Layer labels on left of (b)
    for ly, llbl in zip(ys, layer_lbls):
        ax.text(6.94, ly, llbl, ha="left", va="center", fontsize=7.7, color=PALETTE["slate"], fontweight=600, zorder=5)
    ax.text(x_t0_b, ys[3] + 0.23, "$y[t_0]$", ha="center", va="bottom", fontsize=8.0, color=PALETTE["teal"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.07", fc="#FFFFFF", ec="none", alpha=0.95), zorder=7)

    for off, lbl in [(-14, "$t_0-14$"), (-8, "$-8$"), (-4, "$-4$"), (0, "$t_0$")]:
        ax.text(x_t0_b + off * dx_b, 1.54, lbl, ha="center", va="top", fontsize=7.9, color=PALETTE["ink"], fontweight=600 if off in (0, -14) else "normal", zorder=6)

    draw_box(ax, 7.00, 0.90, 6.02, 0.38, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, rounding=0.05, zorder=5)
    draw_check_badge(ax, 7.24, 1.09, r=0.11, color=PALETTE["teal"], zorder=7)
    ax.text(7.46, 1.09, "所有依赖严格满足 $t \\leq t_0$，感受野同为 15 帧且前瞻 = 0", ha="left", va="center",
            fontsize=7.9, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Bottom padding rule banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.48,
             "因果空洞卷积补零法则：每层仅在左侧补零 $p_{\\mathrm{left}}=(k-1)\\cdot d$、右侧补零 $p_{\\mathrm{right}}=0$ → 总感受野 $R = 1 + \\sum (k-1)d = 15$ 帧，零未来泄漏！",
             fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.05, fontsize=8.35, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig145_concept_conv1d_causal_padding.png")


# ---------------------------------------------------------------------------
# fig146: Ch 4 — Single-Stream Audio AR vs 13:26 Text-Audio Interleaved AR
# ---------------------------------------------------------------------------

def make_fig146_concept_interleaved_ar_strip() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.70), (0, 13.4), (0, 5.70),
        "单流纯语音自回归 vs 文本-语音 13:26 固定交错编排（GLM-4-Voice）与动态交错演进",
    )

    # ---- Panel (a) Top: Single-Stream Flat Audio Tokens ----
    draw_header_card(
        ax, 0.20, 3.66, 13.00, 1.88,
        "(a) 单流纯语音 token 序列：无文本推理锚点，长回复易语义漂移",
        ec=PALETTE["slate"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.7,
    )
    draw_box(ax, 0.42, 4.10, 1.65, 0.56, "用户输入\n音频 Prompt", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.1, fontsize=8.2, fontweight=600)
    draw_arrow(ax, (2.10, 4.38), (2.42, 4.38), color=PALETTE["slate"], lw=1.4)

    flat_toks = ["A1", "A2", "A3", "A4", "A5", "A6", "...", "A25", "A26", "...", "A52"]
    fx = 2.48
    for tk in flat_toks:
        w = 0.46 if tk == "..." else 0.58
        fc = "#FFFFFF" if tk == "..." else TINTS["ochre"]
        ec = PALETTE["line"] if tk == "..." else PALETTE["ochre"]
        draw_box(ax, fx, 4.14, w, 0.48, tk, fc=fc, ec=ec, lw=1.0, fontsize=8.1, text_color=PALETTE["ink"], fontweight=600 if tk != "..." else "normal", rounding=0.05)
        fx += w + 0.06

    draw_box(ax, 9.52, 3.92, 3.44, 0.90,
             "痛点：直接预测纯声学码\n• 缺乏显式文字思维链锚定\n• 逻辑与事实知识能力弱化",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=8.0, text_color=PALETTE["rust"], ha="left", pad_x=0.14, rounding=0.06)

    # ---- Panel (b) Bottom: 13:26 Interleaved Text-Audio AR Strip ----
    draw_header_card(
        ax, 0.20, 0.78, 13.00, 2.70,
        "(b) GLM-4-Voice 文本-语音 13:26 固定交错自回归：同一因果注意力链 + 共享 KV Cache + 极速首音起播",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.7,
    )

    y_strip = 1.94
    h_strip = 0.50
    # Prompt block
    draw_box(ax, 0.42, y_strip, 1.35, h_strip, "Prompt\n上下文", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.1, fontsize=8.1, fontweight=600)

    # Interleaved blocks along ONE continuous strip:
    blocks = [
        (1.92, 2.02, "T1  T2  ...  T13", "13 文本 token", TINTS["blue"], PALETTE["blue"]),
        (4.10, 2.86, "A1  A2  ...  A26", "26 语音 token (2.08 s)", TINTS["teal"], PALETTE["teal"]),
        (7.12, 2.02, "T14 ... T26", "13 文本 token", TINTS["blue"], PALETTE["blue"]),
        (9.30, 2.86, "A27 ... A52", "26 语音 token (2.08 s)", TINTS["teal"], PALETTE["teal"]),
    ]
    for bx, bw, btok, bsub, bfc, bec in blocks:
        draw_box(ax, bx, y_strip, bw, h_strip, btok, fc=bfc, ec=bec, lw=1.3, fontsize=8.5, text_color=bec, fontweight=600, rounding=0.06, zorder=5)
        ax.text(bx + bw / 2.0, y_strip - 0.08, bsub, ha="center", va="top", fontsize=7.8, color=bec, fontweight=600, zorder=5)

    # Continuation dots
    ax.text(12.56, y_strip + h_strip / 2.0, "... 循环", ha="center", va="center", fontsize=8.4, color=PALETTE["slate"], fontweight=600)

    # Causal arrows linking consecutive chunks
    for x_from, x_to in [(1.79, 1.90), (3.96, 4.08), (6.98, 7.10), (9.16, 9.28)]:
        draw_arrow(ax, (x_from, y_strip + h_strip / 2.0), (x_to, y_strip + h_strip / 2.0), color=PALETTE["ink"], lw=1.35, style="-|>,head_length=4.5,head_width=2.8")

    # Curved causal attention arcs ABOVE the strip (ZERO crossing arrows!)
    draw_arrow(ax, (5.50, y_strip + h_strip + 0.04), (3.10, y_strip + h_strip + 0.04), color=PALETTE["blue"], lw=1.4, rad=0.20, style="-|>,head_length=4.8,head_width=2.8")
    ax.text(4.30, 2.88, "声学锚定前 13 个文本 token", ha="center", va="center", fontsize=7.9, color=PALETTE["blue"], fontweight=600)

    draw_arrow(ax, (8.25, y_strip + h_strip + 0.04), (5.80, y_strip + h_strip + 0.04), color=PALETTE["teal"], lw=1.4, rad=0.20, style="-|>,head_length=4.8,head_width=2.8")
    ax.text(7.05, 2.88, "后续文本回看历史语音", ha="center", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600)

    # Explicit TTFA vertical marker + red pill BELOW the token strip with straight upward pointer (ZERO crossing!)
    x_ttfa = 4.03
    ax.plot([x_ttfa, x_ttfa], [1.86, 2.50], color=PALETTE["rust"], lw=1.8, ls="--", zorder=7)
    draw_box(ax, x_ttfa - 1.00, 1.24, 2.00, 0.34, "TTFA 首音起播点!", fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8,
             fontsize=8.0, text_color="#FFFFFF", fontweight=600, rounding=0.05, zorder=8)
    draw_arrow(ax, (x_ttfa, 1.60), (x_ttfa, 1.92), color=PALETTE["rust"], lw=1.45, style="-|>,head_length=4.5,head_width=2.8", zorder=8)

    # Explicit KV-Cache pointer bar along bottom of Panel (b)
    draw_arrow(ax, (0.45, 0.94), (12.22, 0.94), color=PALETTE["plum"], lw=2.0, style="-|>,head_length=6.0,head_width=3.8", zorder=6)
    ax.text(8.45, 1.04, "统一 KV Cache 顺序追加指针（文本与语音共享全部注意力层与位置编码）", ha="center", va="bottom",
            fontsize=8.0, color=PALETTE["plum"], fontweight=600, zorder=6)

    # Bottom takeaway bar
    draw_box(ax, 0.20, 0.14, 13.00, 0.48,
             "排程归属区分：GLM-4-Voice 固定 13 文 : 26 音块锁住推理；Step-Audio-2 / Qwen3.5 ARIA 则按语义边界自适应动态交错",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=8.2, text_color=PALETTE["teal"], fontweight=600, rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig146_concept_interleaved_ar_strip.png")


# ---------------------------------------------------------------------------
# fig147: Ch 6 — Masked OT-CFM, Sway Sampling Grid & CFG Vector Steering
# ---------------------------------------------------------------------------

def make_fig147_concept_masked_otcfm_sway_cfg() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.65), (0, 13.4), (0, 5.65),
        "现代流匹配 TTS 推理三步曲：掩码上下文条件、Sway 非均匀采样与 CFG 速度引导",
    )

    # ---- Stage 1: Masked In-Context Conditioning ----
    draw_header_card(
        ax, 0.18, 0.78, 4.10, 4.72,
        "① 掩码上下文条件 (In-Context)",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.8,
    )
    # Visual Mel-Spectrogram box: left = prompt clean mel, right = masked target noise
    mx0, my0, mw, mh = 0.42, 2.54, 3.62, 2.02
    draw_box(ax, mx0, my0, mw, mh, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.1, rounding=0.06, zorder=3)
    split_x = mx0 + 1.48
    # Prompt region (clean blue formant bands)
    ax.add_patch(Rectangle((mx0 + 0.04, my0 + 0.04), 1.42, mh - 0.08, facecolor=TINTS["blue"], edgecolor="none", zorder=3))
    fx_m = np.linspace(mx0 + 0.12, split_x - 0.08, 60)
    u_m = (fx_m - (mx0 + 0.12)) / (split_x - mx0 - 0.20)
    for base_y, amp_y, freq_y in [(my0 + 0.45, 0.14, 1.4), (my0 + 1.02, 0.18, 1.9), (my0 + 1.54, 0.11, 2.3)]:
        ax.plot(fx_m, base_y + amp_y * np.sin(2 * np.pi * freq_y * u_m), color=PALETTE["blue"], lw=2.0, alpha=0.85, zorder=5)
    # Masked target region (speckled noise x_0 ~ N(0,I))
    ax.add_patch(Rectangle((split_x + 0.02, my0 + 0.04), mw - 1.54, mh - 0.08, facecolor=TINTS["ochre"], edgecolor="none", zorder=3))
    rng = np.random.default_rng(42)
    nx_dots = rng.uniform(split_x + 0.12, mx0 + mw - 0.12, 95)
    ny_dots = rng.uniform(my0 + 0.14, my0 + mh - 0.14, 95)
    ax.scatter(nx_dots, ny_dots, s=9, color=PALETTE["ochre"], alpha=0.72, zorder=5)
    ax.plot([split_x, split_x], [my0 + 0.02, my0 + mh - 0.02], color=PALETTE["ink"], lw=1.4, ls="--", zorder=6)

    ax.text(mx0 + 0.74, my0 + mh + 0.12, "3s 参考梅尔 ($m=0$)", ha="center", va="bottom", fontsize=8.0, color=PALETTE["blue"], fontweight=600)
    ax.text(split_x + 1.06, my0 + mh + 0.12, "掩码目标区 ($m=1$)", ha="center", va="bottom", fontsize=8.0, color=PALETTE["ochre"], fontweight=600)

    # Aligned text conditioning strip below mel
    draw_box(ax, mx0, 1.76, 1.46, 0.50, "参考文本", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=8.2, text_color=PALETTE["blue"], fontweight=600)
    draw_box(ax, split_x + 0.02, 1.76, 2.12, 0.50, "目标合成文本", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=8.2, text_color=PALETTE["teal"], fontweight=600)
    draw_arrow(ax, (mx0 + 0.74, 2.28), (mx0 + 0.74, 2.52), color=PALETTE["blue"], lw=1.2, style="-|>,head_length=4.5,head_width=2.6")
    draw_arrow(ax, (split_x + 1.08, 2.28), (split_x + 1.08, 2.52), color=PALETTE["teal"], lw=1.2, style="-|>,head_length=4.5,head_width=2.6")

    draw_box(ax, 0.42, 0.96, 3.62, 0.62, "拼接送入 DiT 主干：\n保留参考音色，仅去噪生成右半区",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=8.1, text_color=PALETTE["ink"], rounding=0.06)

    # Flow arrow 1 -> 2
    draw_arrow(ax, (4.30, 3.15), (4.60, 3.15), color=PALETTE["ink"], lw=1.8)

    # ---- Stage 2: Sway Sampling Time Grid ----
    draw_header_card(
        ax, 4.64, 0.78, 4.10, 4.72,
        "② Sway Sampling 非均匀时间网格",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.8,
    )
    # Mini plot box for tau = 1 - cos(pi/2 * u)
    px0, py0, pw, ph = 5.18, 2.88, 3.24, 1.90
    draw_box(ax, px0, py0, pw, ph, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, rounding=0.05, zorder=3)
    u_g = np.linspace(0, 1, 80)
    tau_sway = 1.0 - np.cos(0.5 * np.pi * u_g)
    # Plot axes inside box
    ax.plot(px0 + 0.18 + (pw - 0.36) * u_g, py0 + 0.16 + (ph - 0.32) * u_g, color=PALETTE["slate"], lw=1.2, ls="--", zorder=4)
    ax.plot(px0 + 0.18 + (pw - 0.36) * u_g, py0 + 0.16 + (ph - 0.32) * tau_sway, color=PALETTE["teal"], lw=2.3, zorder=5)
    # Mark N=8 discrete points on Sway curve
    u_pts = np.linspace(0, 1, 9)
    t_pts = 1.0 - np.cos(0.5 * np.pi * u_pts)
    ax.scatter(px0 + 0.18 + (pw - 0.36) * u_pts, py0 + 0.16 + (ph - 0.32) * t_pts, s=24, color=PALETTE["teal"], zorder=6)
    ax.text(px0 + 0.30, py0 + ph - 0.28, "均匀网格 $\\tau=u$", ha="left", va="center", fontsize=7.8, color=PALETTE["slate"], zorder=6)
    ax.text(px0 + pw - 0.24, py0 + 0.42, "Sway ($s=-1$)\n$1-\\cos(\\frac{\\pi}{2}u)$", ha="right", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(px0 - 0.10, py0 + ph / 2.0, "流时间\n$\\tau$", ha="right", va="center", fontsize=8.0, color=PALETTE["ink"], fontweight=600)
    ax.text(px0 + pw / 2.0, py0 - 0.08, "均匀步序 $u \\in [0, 1]$", ha="center", va="top", fontsize=7.9, color=PALETTE["muted"])

    # Direct visual comparison of 1D time ticks (Uniform vs Sway) with clean vertical clearance!
    bx0, bw = 5.42, 3.00
    # Uniform bar
    ax.plot([bx0, bx0 + bw], [2.36, 2.36], color=PALETTE["slate"], lw=1.4, zorder=4)
    ax.scatter(bx0 + bw * u_pts, [2.36] * len(u_pts), s=22, color=PALETTE["slate"], zorder=5)
    ax.text(bx0 - 0.10, 2.36, "均匀步", ha="right", va="center", fontsize=7.9, color=PALETTE["slate"], fontweight=600)
    # Sway bar
    ax.plot([bx0, bx0 + bw], [1.96, 1.96], color=PALETTE["teal"], lw=1.8, zorder=4)
    ax.scatter(bx0 + bw * t_pts, [1.96] * len(t_pts), s=26, color=PALETTE["teal"], zorder=5)
    ax.text(bx0 - 0.10, 1.96, "Sway", ha="right", va="center", fontsize=8.0, color=PALETTE["teal"], fontweight=600)
    # Highlight dense early cluster near tau=0
    ax.add_patch(Rectangle((bx0 - 0.04, 1.80), 0.96, 0.32, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, ls="--", zorder=3))
    ax.text(bx0 + 1.12, 1.62, "早期 $\\tau\\approx 0$ 步长加密!", ha="left", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600)

    draw_box(ax, 4.88, 0.96, 3.62, 0.46, "早期分叉最剧烈：密步锁音素骨架",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, rounding=0.06)

    # Flow arrow 2 -> 3
    draw_arrow(ax, (8.76, 3.15), (9.06, 3.15), color=PALETTE["ink"], lw=1.8)

    # ---- Stage 3: CFG Vector Steering ----
    draw_header_card(
        ax, 9.10, 0.78, 4.12, 4.72,
        "③ CFG 速度矢量引导与过冲警示",
        ec=PALETTE["rust"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.8,
    )
    # Vector field diagram box
    vx0, vy0, vw, vh = 9.32, 2.24, 3.68, 2.60
    draw_box(ax, vx0, vy0, vw, vh, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, rounding=0.06, zorder=3)

    # Red clipping danger zone at top-right corner of vector box
    ax.add_patch(Polygon(
        [(vx0 + 2.22, vy0 + vh - 0.04), (vx0 + vw - 0.04, vy0 + vh - 0.04),
         (vx0 + vw - 0.04, vy0 + 1.18), (vx0 + 2.66, vy0 + 1.66)],
        closed=True, facecolor=TINTS["rust"], edgecolor="none", alpha=0.88, zorder=3,
    ))
    ax.text(vx0 + vw - 0.12, vy0 + 1.48, "过冲失真区\n(金属爆音!)", ha="right", va="center",
            fontsize=7.8, color=PALETTE["rust"], fontweight=600, zorder=6)

    # Origin x_tau
    ox, oy = vx0 + 0.36, vy0 + 0.46
    ax.add_patch(Circle((ox, oy), 0.075, facecolor=PALETTE["ink"], edgecolor="none", zorder=7))
    ax.text(ox, oy - 0.14, "$x_\\tau$", ha="center", va="top", fontsize=8.6, fontweight=600, color=PALETTE["ink"], zorder=7)

    # v_uncond (Slate)
    p_u = (ox + 1.14, oy + 0.10)
    # v_cond (Blue)
    p_c = (ox + 1.56, oy + 0.66)
    # v_guided w=2 (Teal): p_u + 2*(p_c - p_u)
    p_g2 = (p_u[0] + 2.0 * (p_c[0] - p_u[0]), p_u[1] + 2.0 * (p_c[1] - p_u[1]))
    # v_guided w=3.1 (Rust clipping!)
    p_g3 = (p_u[0] + 3.05 * (p_c[0] - p_u[0]), p_u[1] + 3.05 * (p_c[1] - p_u[1]))

    draw_arrow(ax, (ox, oy), p_u, color=PALETTE["slate"], lw=1.9, zorder=6)
    ax.text(p_u[0] + 0.08, p_u[1] - 0.14, "$v_{\\mathrm{uncond}}$", ha="center", va="top", fontsize=8.1, color=PALETTE["slate"], fontweight=600, zorder=7)

    draw_arrow(ax, (ox, oy), p_c, color=PALETTE["blue"], lw=1.9, zorder=6)
    ax.text(ox + 0.86, oy + 0.56, "$v_{\\mathrm{cond}}$", ha="right", va="bottom", fontsize=8.1, color=PALETTE["blue"], fontweight=600, zorder=7)

    # Difference vector line p_u -> p_c -> p_g2 -> p_g3
    draw_arrow(ax, p_u, p_c, color=PALETTE["ochre"], lw=1.3, ls="--", zorder=5, style="-|>,head_length=4.5,head_width=2.6")
    draw_arrow(ax, p_c, p_g2, color=PALETTE["teal"], lw=1.6, ls="--", zorder=5, style="-|>,head_length=4.8,head_width=2.8")
    draw_arrow(ax, (ox, oy), p_g2, color=PALETTE["teal"], lw=2.3, zorder=7)
    ax.text(p_g2[0] - 0.14, p_g2[1] + 0.06, "$w_{\\mathrm{cfg}}=2$\n(清晰)", ha="right", va="bottom", fontsize=7.9, color=PALETTE["teal"], fontweight=600, zorder=7)

    draw_arrow(ax, p_g2, p_g3, color=PALETTE["rust"], lw=1.8, ls=":", zorder=6, style="-|>,head_length=5.0,head_width=3.0")
    ax.text(p_g3[0] - 0.16, p_g3[1] + 0.02, "$w_{\\mathrm{cfg}} \\gg 3$", ha="right", va="center", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=7)

    # Formula card & takeaway below vector plot (unified N5 w_cfg!)
    draw_box(ax, 9.32, 1.56, 3.68, 0.52, "$v_{\\mathrm{guided}} = v_{\\mathrm{uncond}} + w_{\\mathrm{cfg}}(v_{\\mathrm{cond}} - v_{\\mathrm{uncond}})$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.8, text_color=PALETTE["ink"], fontweight=600, rounding=0.06)
    draw_box(ax, 9.32, 0.96, 3.68, 0.48, "适度 $w_{\\mathrm{cfg}}\\approx 2$ 锐化发音；过高导致过冲",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.9, text_color=PALETTE["rust"], fontweight=600, rounding=0.06)

    # Bottom unified banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.48,
             "连续流沿速度场积分；MaskGCT 则通过迭代填充离散 token 生成语音。",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.05, fontsize=8.4, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig147_concept_masked_otcfm_sway_cfg.png")


# ---------------------------------------------------------------------------
# fig148: Ch 9 / Ch 10 — Sequence Packing + cu_seqlens Block-Diagonal Mask
# ---------------------------------------------------------------------------

def make_fig148_concept_packing_block_diag_mask() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.90), (0, 13.4), (0, 5.90),
        "无填充序列打包 (Packing) 与 cu_seqlens 块对角因果注意力掩码防串音",
    )

    # ---- Left Column: Top = Naive Padding vs Bottom = Tight Packing ----
    draw_header_card(
        ax, 0.18, 3.24, 5.42, 2.46,
        "(a) 传统 Padding：补齐最长句浪费算力",
        ec=PALETTE["slate"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.5,
    )
    pad_rows = [
        ("语段 A (4)", ["A0", "A1", "A2", "A3"], PALETTE["blue"], TINTS["blue"]),
        ("语段 B (3)", ["B0", "B1", "B2", "PAD"], PALETTE["teal"], TINTS["teal"]),
        ("语段 C (3)", ["C0", "C1", "C2", "PAD"], PALETTE["ochre"], TINTS["ochre"]),
    ]
    for r_idx, (rlbl, toks, ec, fc) in enumerate(pad_rows):
        ry = 4.72 - r_idx * 0.56
        ax.text(1.36, ry + 0.19, rlbl, ha="right", va="center", fontsize=8.1, color=ec, fontweight=600)
        for c_idx, tk in enumerate(toks):
            is_pad = tk == "PAD"
            draw_box(
                ax, 1.48 + c_idx * 0.96, ry, 0.86, 0.38, tk,
                fc="#E6E4DE" if is_pad else fc,
                ec=PALETTE["line"] if is_pad else ec,
                lw=1.0, ls="--" if is_pad else "-",
                fontsize=8.1, text_color=PALETTE["muted"] if is_pad else ec,
                fontweight="normal" if is_pad else 600, rounding=0.05,
            )
    ax.text(2.90, 3.40, "变长音频补零常浪费 30%–50% 算力", ha="center", va="center",
            fontsize=8.0, color=PALETTE["rust"], fontweight=600)

    # Bottom-Left: Sequence Packing (0 Padding Waste)
    draw_header_card(
        ax, 0.18, 0.78, 5.42, 2.26,
        "(b) 无填充打包 (Packing · 0 浪费)",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.5,
    )
    packed = [
        ("A0", PALETTE["blue"], TINTS["blue"]), ("A1", PALETTE["blue"], TINTS["blue"]),
        ("A2", PALETTE["blue"], TINTS["blue"]), ("A3", PALETTE["blue"], TINTS["blue"]),
        ("B0", PALETTE["teal"], TINTS["teal"]), ("B1", PALETTE["teal"], TINTS["teal"]),
        ("B2", PALETTE["teal"], TINTS["teal"]),
        ("C0", PALETTE["ochre"], TINTS["ochre"]), ("C1", PALETTE["ochre"], TINTS["ochre"]),
        ("C2", PALETTE["ochre"], TINTS["ochre"]),
    ]
    px_start = 0.36
    pw_tok = 0.48
    for idx, (tk, ec, fc) in enumerate(packed):
        tx = px_start + idx * (pw_tok + 0.03)
        draw_box(ax, tx, 1.94, pw_tok, 0.42, tk, fc=fc, ec=ec, lw=1.05, fontsize=7.9, text_color=ec, fontweight=600, rounding=0.04)
        ax.text(tx + pw_tok / 2.0, 1.84, str(idx), ha="center", va="top", fontsize=7.6, color=PALETTE["muted"])

    # Boundary ticks for cu_seqlens = [0, 4, 7, 10]
    for b_idx in (0, 4, 7, 10):
        bx = px_start + b_idx * (pw_tok + 0.03) - 0.015
        ax.plot([bx, bx], [1.62, 2.42], color=PALETTE["rust"], lw=1.4, ls="--", zorder=6)

    draw_box(ax, 0.42, 0.96, 4.94, 0.54, "cu_seqlens = [0, 4, 7, 10]\n10 个 token 紧致拼接，100% 有效算力!",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=8.2, text_color=PALETTE["teal"], fontweight=600, rounding=0.06)

    # Connecting arrow from Packing -> 10x10 Mask
    draw_arrow(ax, (5.64, 2.15), (6.02, 2.75), color=PALETTE["teal"], lw=2.0)

    # ---- Right Panel (c): 10x10 Block-Diagonal Causal Attention Matrix ----
    draw_header_card(
        ax, 6.06, 0.78, 7.16, 4.92,
        "(c) 10×10 块对角因果掩码（防跨语段串音）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.5,
    )

    cell = 0.375
    mx0 = 6.72
    my0 = 1.10
    tok_lbls = [p[0] for p in packed]
    tok_cols = [p[1] for p in packed]

    def utt_id(i: int) -> int:
        if i < 4:
            return 0
        if i < 7:
            return 1
        return 2

    for r in range(10):
        ry = my0 + (9 - r) * cell
        ax.text(mx0 - 0.10, ry + cell / 2.0, tok_lbls[r], ha="right", va="center", fontsize=7.6, color=tok_cols[r], fontweight=600)
        ax.text(mx0 + r * cell + cell / 2.0, my0 + 10 * cell + 0.08, tok_lbls[r], ha="center", va="bottom", fontsize=7.6, color=tok_cols[r], fontweight=600)
        for c in range(10):
            cx = mx0 + c * cell
            same_utt = utt_id(r) == utt_id(c)
            if same_utt and c <= r:
                fc, ec = "#BCE3D9" if c == r else TINTS["teal"], PALETTE["teal"]
                sym, tc = "0", PALETTE["teal"]
            elif (not same_utt) and c < r:
                # Cross-utterance leakage zone — strictly blocked!
                fc, ec = "#F5D0C5", PALETTE["rust"]
                sym, tc = "−∞", PALETTE["rust"]
            else:
                # Future masked cells
                fc, ec = "#EDEAE3", "#CFC9BE"
                sym, tc = "", PALETTE["muted"]
            ax.add_patch(Rectangle((cx, ry), cell * 0.92, cell * 0.92, facecolor=fc, edgecolor=ec, lw=0.75, zorder=4))
            if sym:
                ax.text(cx + cell * 0.46, ry + cell * 0.46, sym, ha="center", va="center",
                        fontsize=7.6, color=tc, fontweight=600 if sym == "0" else "normal", zorder=5)

    # Draw bold block borders around the 3 diagonal utterance blocks
    for start, length, col in [(0, 4, PALETTE["blue"]), (4, 3, PALETTE["teal"]), (7, 3, PALETTE["ochre"])]:
        bx = mx0 + start * cell - 0.02
        by = my0 + (10 - start - length) * cell - 0.02
        bw = length * cell
        ax.add_patch(Rectangle((bx, by), bw, bw, facecolor="none", edgecolor=col, lw=1.8, zorder=6))

    ax.text(mx0 - 0.48, my0 + 5 * cell, "Query $i$", ha="center", va="center", rotation=90, fontsize=8.3, color=PALETTE["ink"], fontweight=600)
    ax.text(mx0 + 5 * cell, my0 - 0.16, "Key $j$（FlashAttention varlen 隔离）", ha="center", va="top", fontsize=7.9, color=PALETTE["slate"])

    # Right-side Legend & Leakage Warning inside Panel (c)
    lx = 10.68
    legend_items = [
        (4.42, TINTS["teal"], PALETTE["teal"], "块内因果可见 (0)"),
        (3.52, "#F5D0C5", PALETTE["rust"], "跨语段屏蔽 (-∞)\n阻断 B/C 偷看 A"),
        (2.62, "#EDEAE3", "#B9B2A6", "上三角未来屏蔽"),
    ]
    for ly, lfc, lec, ltxt in legend_items:
        ax.add_patch(Rectangle((lx, ly), 0.34, 0.34, facecolor=lfc, edgecolor=lec, lw=1.1, zorder=5))
        ax.text(lx + 0.44, ly + 0.17, ltxt, ha="left", va="center", fontsize=8.0, color=PALETTE["ink"], linespacing=1.25, zorder=5)

    draw_box(ax, lx, 1.18, 2.34, 1.12,
             "高危事故警示：\n漏传 cu_seqlens →\n红区变绿，跨语段串音!",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=8.0, text_color=PALETTE["rust"], fontweight=600, ha="left", pad_x=0.12, rounding=0.06)

    # Bottom takeaway bar
    draw_box(ax, 0.18, 0.14, 13.04, 0.46,
             "Lhotse 打包 + FlashAttention varlen (cu_seqlens)：同时实现 100% 有效吞吐与零跨语段串音！",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=8.4, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig148_concept_packing_block_diag_mask.png")


# ---------------------------------------------------------------------------
# fig149: Ch 12 — WebRTC UDP + Opus PLC vs WebSocket TCP Head-of-Line Freeze
# ---------------------------------------------------------------------------

def make_fig149_concept_webrtc_udp_vs_tcp_hol() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.98), (0, 13.4), (0, 5.98),
        "单包丢失 (#3 丢包, 120 ms RTT) 语音流对比：TCP 队头阻塞 vs WebRTC UDP + Opus PLC",
    )

    # Shared time axis mapping: t in [0, 340 ms] -> x in [1.80, 12.65]
    def tx(ms: float) -> float:
        return 1.80 + (ms / 340.0) * 10.85

    # ---- Top Panel (a): WebSocket / TCP HoL Blocking ----
    draw_header_card(
        ax, 0.18, 3.35, 13.04, 2.46,
        "(a) WebSocket / TCP：可靠重传导致队头阻塞 (Head-of-Line Freeze → 300+ ms 听感卡顿)",
        ec=PALETTE["rust"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.6,
    )
    ax.text(1.66, 4.79, "网络到达", ha="right", va="center", fontsize=8.2, color=PALETTE["slate"], fontweight=600)
    ax.text(1.66, 3.77, "扬声器播放", ha="right", va="center", fontsize=8.2, color=PALETTE["rust"], fontweight=600)

    # Network arrival packets (#1..#6 every 20ms starting at 10ms)
    w_pkt = tx(20) - tx(0) - 0.06
    for i, t0 in enumerate([10, 32, 54, 76, 98, 120], start=1):
        px = tx(t0)
        if i == 3:
            draw_box(ax, px, 4.55, w_pkt, 0.42, "#3", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, ls="--",
                     fontsize=8.2, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)
            draw_cross_badge(ax, px + w_pkt / 2.0, 5.03, r=0.10, color=PALETTE["rust"], zorder=8)
            ax.text(px + w_pkt / 2.0, 5.16, "丢包!", ha="center", va="bottom", fontsize=7.7, color=PALETTE["rust"], fontweight=600)
        elif i < 3:
            draw_box(ax, px, 4.55, w_pkt, 0.42, f"#{i}", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1,
                     fontsize=8.2, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)
        else:
            draw_box(ax, px, 4.55, w_pkt, 0.42, f"#{i}", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1,
                     fontsize=8.2, text_color=PALETTE["ochre"], fontweight=600, rounding=0.05)

    # Bracket over #4..#6 neatly below rust header (y=5.34)
    ax.text(tx(108), 5.09, "#4–#6 已到达但被内核扣押", ha="center", va="bottom", fontsize=7.8, color=PALETTE["ochre"], fontweight=600)

    # Retransmitted #3 arrives after 120ms RTT + detection (~220 ms)
    t_retx = 220
    draw_box(ax, tx(t_retx), 4.55, w_pkt * 1.25, 0.42, "#3 重传", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3,
             fontsize=7.9, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)
    draw_arrow(ax, (tx(64), 4.53), (tx(t_retx) + 0.12, 4.53), color=PALETTE["rust"], lw=1.3, ls=":", rad=0.14, style="-|>,head_length=4.5,head_width=2.6")
    ax.text(tx(148), 4.39, "等待重传 (120 ms RTT + 检测)", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], fontweight=600)

    # Speaker playback row (TCP): #1, #2 ok -> HUGE RED FREEZE -> burst #3..#6
    for i, t0 in enumerate([16, 38], start=1):
        draw_box(ax, tx(t0), 3.55, w_pkt, 0.44, f"#{i}", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1,
                 fontsize=8.2, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)
    draw_box(ax, tx(60), 3.53, tx(222) - tx(60), 0.48, "队头阻塞静音卡顿 (160–300+ ms 僵直!)",
             fc="#F5D0C5", ec=PALETTE["rust"], lw=1.35, fontsize=8.4, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)
    for idx_b, b_lbl in enumerate(["#3", "#4", "#5", "#6"]):
        draw_box(ax, tx(228 + idx_b * 21), 3.55, w_pkt, 0.44, b_lbl, fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05,
                 fontsize=8.0, text_color=PALETTE["ink"], fontweight=600, rounding=0.05)
    ax.text(tx(315), 3.77, "堆积突放\n卡顿爆音", ha="left", va="center", fontsize=7.8, color=PALETTE["rust"], fontweight=600)

    # ---- Bottom Panel (b): WebRTC / UDP + Jitter Buffer + Opus PLC/DRED ----
    draw_header_card(
        ax, 0.18, 0.72, 13.04, 2.46,
        "(b) WebRTC / UDP + Jitter Buffer + Opus PLC / DRED：单帧隐藏补齐，后续零阻塞",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.6,
    )
    ax.text(1.66, 2.30, "网络到达", ha="right", va="center", fontsize=8.2, color=PALETTE["slate"], fontweight=600)
    ax.text(1.66, 1.44, "扬声器播放", ha="right", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight=600)

    for i, t0 in enumerate([10, 32, 54, 76, 98, 120, 142, 164], start=1):
        px = tx(t0)
        if i == 3:
            draw_box(ax, px, 2.10, w_pkt, 0.40, "#3", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, ls="--",
                     fontsize=8.1, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)
            draw_cross_badge(ax, px + w_pkt / 2.0, 2.55, r=0.095, color=PALETTE["rust"], zorder=8)
        else:
            draw_box(ax, px, 2.10, w_pkt, 0.40, f"#{i}", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05,
                     fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)

    # Playback row (UDP): #1, #2, [PLC 20ms], #4..#8 smoothly flowing!
    for i, t0 in enumerate([16, 38, 60, 82, 104, 126, 148, 170], start=1):
        px = tx(t0)
        if i == 3:
            draw_box(ax, px, 1.24, w_pkt, 0.40, "PLC", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35,
                     fontsize=8.1, text_color=PALETTE["ochre"], fontweight=600, rounding=0.05)
        else:
            draw_box(ax, px, 1.24, w_pkt, 0.40, f"#{i}", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1,
                     fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)
            if i >= 4 and i <= 6:
                draw_arrow(ax, (tx(t0 - 6) + w_pkt / 2.0, 2.08), (px + w_pkt / 2.0, 1.66),
                           color=PALETTE["teal"], lw=1.1, style="-|>,head_length=4.0,head_width=2.4")

    draw_check_badge(ax, tx(206), 1.46, r=0.13, color=PALETTE["teal"], zorder=8)
    draw_box(ax, tx(214), 1.18, 3.85, 1.24,
             "Opus PLC / DRED 仅用 20 ms 平滑补帧：\n• #4–#8 立即按时播放，零队头冻结\n• 端到端延迟稳锁 ~80 ms 无雪崩!",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, ha="left", pad_x=0.12, rounding=0.06)

    # Shared time axis ticks cleanly INSIDE Panel (b)'s green border with generous bottom padding
    ax.plot([tx(0), tx(335)], [1.04, 1.04], color=PALETTE["slate"], lw=1.0, zorder=4)
    for ms in [0, 60, 120, 180, 240, 300]:
        ax.plot([tx(ms), tx(ms)], [1.00, 1.08], color=PALETTE["slate"], lw=1.0, zorder=4)
        ax.text(tx(ms), 0.94, f"{ms} ms", ha="center", va="top", fontsize=7.8, color=PALETTE["muted"], zorder=5)

    # Bottom takeaway bar
    draw_box(ax, 0.18, 0.12, 13.04, 0.46,
             "实时语音铁律：迟到 200 ms 的完美音频毫无价值；WebRTC 经 UDP + 抖动缓冲 + Opus PLC 宁可局部插值，绝不阻塞整条对话流！",
             fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.0, fontsize=8.35, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig149_concept_webrtc_udp_vs_tcp_hol.png")


# ---------------------------------------------------------------------------
# fig150: Ch 11 — AEC Feedback Loop & VAP Future 2.0 s Heatmap
# ---------------------------------------------------------------------------

def make_fig150_concept_aec_loop_vap_heatmap() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.75), (0, 13.4), (0, 5.75),
        "全双工物理防线与未来预测：(a) 声学回声消除 AEC 闭环 · (b) VAP 未来 2.0 s 概率热图",
    )

    # ---- Left Panel (a): Acoustic Echo Cancellation (AEC) Loop ----
    draw_header_card(
        ax, 0.18, 0.78, 6.26, 4.82,
        "(a) 声学回声消除 (AEC)：扣掉自身回声",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )

    # Far-end reference x(t)
    draw_box(ax, 0.40, 3.68, 1.56, 0.84, "智能体播放\n参考 $x(t)$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=8.3, text_color=PALETTE["blue"], fontweight=600)

    # Speaker -> Room h(t) -> Mic
    draw_box(ax, 2.34, 3.74, 1.50, 0.72, "扬声器→房间\n响应 $h(t)$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=8.0, text_color=PALETTE["rust"], fontweight=600)
    draw_arrow(ax, (1.98, 4.10), (2.32, 4.10), color=PALETTE["blue"], lw=1.5)

    # Acoustic echo wavy path into Mic
    draw_box(ax, 4.30, 3.66, 1.92, 0.86, "麦克风 $y(t)$\n$= s(t) + h*x(t)$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.2, fontsize=8.0, text_color=PALETTE["ink"])
    draw_arrow(ax, (3.86, 4.10), (4.28, 4.10), color=PALETTE["rust"], lw=1.6, ls="--")
    ax.text(4.07, 4.24, "回声", ha="center", va="bottom", fontsize=7.8, color=PALETTE["rust"], fontweight=600)

    # User speech s(t) arrow entering mic cleanly BELOW blue header bar (y=5.09)
    ax.text(5.26, 4.86, "用户人声 $s(t)$", ha="center", va="center", fontsize=8.1, color=PALETTE["teal"], fontweight=600)
    draw_arrow(ax, (5.26, 4.74), (5.26, 4.54), color=PALETTE["teal"], lw=1.5, style="-|>,head_length=4.5,head_width=2.6")

    # Adaptive filter h_hat(t) branch below
    draw_box(ax, 1.96, 2.26, 2.10, 0.80, "自适应滤波 $\\hat{h}(t)$\n估计 $\\hat{y}(t)=\\hat{h}*x$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, fontsize=8.2, text_color=PALETTE["teal"], fontweight=600)
    ax.plot([1.18, 1.18], [3.66, 2.66], color=PALETTE["blue"], lw=1.5, zorder=5)
    draw_arrow(ax, (1.18, 2.66), (1.94, 2.66), color=PALETTE["blue"], lw=1.5)

    # Subtractor circle (Sigma)
    sx, sy = 5.26, 2.66
    ax.add_patch(Circle((sx, sy), 0.24, facecolor="#FFFFFF", edgecolor=PALETTE["ink"], lw=1.5, zorder=6))
    ax.text(sx, sy, "$\\Sigma$", ha="center", va="center", fontsize=11.0, fontweight=600, color=PALETTE["ink"], zorder=7)
    draw_arrow(ax, (5.26, 3.64), (5.26, 2.93), color=PALETTE["rust"], lw=1.5)
    ax.text(5.44, 3.16, "+", ha="center", va="center", fontsize=10.5, fontweight=600, color=PALETTE["rust"])
    draw_arrow(ax, (4.08, 2.66), (4.99, 2.66), color=PALETTE["teal"], lw=1.5)
    ax.text(4.78, 2.84, "−", ha="center", va="center", fontsize=11.0, fontweight=600, color=PALETTE["teal"])

    # Clean output e(t) -> VAD / Duplex LM
    draw_box(ax, 3.84, 1.00, 2.38, 0.78, "残差 $e(t) \\approx s(t)$\n送入 VAD，防自我打断!",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, fontsize=8.1, text_color=PALETTE["teal"], fontweight=600)
    draw_arrow(ax, (5.26, 2.39), (5.26, 1.80), color=PALETTE["teal"], lw=1.7)

    # Feedback arrow from e(t) back to adaptive filter h_hat(t) with label on OPEN RIGHT SIDE
    ax.plot([3.82, 2.74], [1.39, 1.39], color=PALETTE["ochre"], lw=1.4, ls="--", zorder=5)
    draw_arrow(ax, (2.74, 1.39), (2.74, 2.24), color=PALETTE["ochre"], lw=1.45, ls="--")
    ax.text(2.86, 1.84, "误差更新\n$\\hat{h}(t)$", ha="left", va="center", fontsize=7.9, color=PALETTE["ochre"], fontweight=600)

    # Compact ERLE metric pill well clear of feedback line
    draw_box(ax, 0.40, 1.00, 1.82, 0.78, "指标 ERLE\n回声抑制比\n> 25 dB",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=8.0, text_color=PALETTE["ink"], rounding=0.06)

    # ---- Right Panel (b): VAP Future 2.0 s Heatmap ----
    draw_header_card(
        ax, 6.68, 0.78, 6.54, 4.82,
        "(b) VAP 预测：未来 2.0 s 四窗口热图（保持 vs 轮转）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )

    bin_durs = [0.2, 0.4, 0.6, 0.8]
    bin_lbls = ["0.2s", "0.4s", "0.6s", "0.8s"]
    bx0_v = 7.72
    total_w = 3.80
    bin_ws = [total_w * (d / 2.0) for d in bin_durs]
    bin_xs = [bx0_v]
    for w in bin_ws[:-1]:
        bin_xs.append(bin_xs[-1] + w)

    def prob_to_color(p: float, kind: str) -> str:
        if kind == "ochre":
            palette = ["#FAF5EA", "#F3DDA8", "#D9A84E", "#B88428"]
        else:
            palette = ["#EDF6F4", "#B7DFD5", "#5EA898", "#237263"]
        idx = min(3, int(p * 3.99))
        return palette[idx]

    scenarios = [
        (
            "场景 1 · 用户句中犹豫 / 停顿 '嗯…'",
            3.36,
            [0.32, 0.76, 0.88, 0.91],
            [0.08, 0.06, 0.05, 0.04],
            "预测保持\n$P_{\\mathrm{hold}}=0.91$",
            PALETTE["ochre"], TINTS["ochre"],
        ),
        (
            "场景 2 · 语义落尾停顿 (TRP)",
            1.44,
            [0.10, 0.05, 0.04, 0.03],
            [0.44, 0.82, 0.91, 0.93],
            "预测交接\n$P_{\\mathrm{shift}}=0.91$",
            PALETTE["teal"], TINTS["teal"],
        ),
    ]

    for s_idx, (stitle, sy0, u_probs, s_probs, badge_txt, b_ec, b_fc) in enumerate(scenarios):
        ax.text(bx0_v + 0.10, sy0 + 1.24, stitle, ha="left", va="bottom", fontsize=8.4, fontweight=600, color=b_ec)
        ax.plot([bx0_v, bx0_v], [sy0 + 0.04, sy0 + 1.18], color=PALETTE["rust"], lw=1.7, zorder=6)
        # Put t=0 cleanly to the LEFT of the red vertical line so it never touches 0.2s!
        ax.text(bx0_v - 0.08, sy0 + 1.24, "$t=0$", ha="right", va="bottom", fontsize=7.8, color=PALETTE["rust"], fontweight=600)

        row_h = 0.48
        ax.text(bx0_v - 0.14, sy0 + 0.84, "用户", ha="right", va="center", fontsize=8.2, color=PALETTE["ochre"], fontweight=600)
        ax.text(bx0_v - 0.14, sy0 + 0.30, "系统", ha="right", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight=600)

        for k in range(4):
            uc = prob_to_color(u_probs[k], "ochre")
            ax.add_patch(Rectangle((bin_xs[k] + 0.02, sy0 + 0.60), bin_ws[k] - 0.04, row_h, facecolor=uc, edgecolor="#FFFFFF", lw=1.2, zorder=4))
            ax.text(bin_xs[k] + bin_ws[k] / 2.0, sy0 + 0.84, f"{u_probs[k]:.2f}", ha="center", va="center",
                    fontsize=7.7, color="#FFFFFF" if u_probs[k] > 0.65 else PALETTE["ink"], fontweight=600, zorder=5)
            sc = prob_to_color(s_probs[k], "teal")
            ax.add_patch(Rectangle((bin_xs[k] + 0.02, sy0 + 0.06), bin_ws[k] - 0.04, row_h, facecolor=sc, edgecolor="#FFFFFF", lw=1.2, zorder=4))
            ax.text(bin_xs[k] + bin_ws[k] / 2.0, sy0 + 0.30, f"{s_probs[k]:.2f}", ha="center", va="center",
                    fontsize=7.7, color="#FFFFFF" if s_probs[k] > 0.65 else PALETTE["ink"], fontweight=600, zorder=5)
        if s_idx == 1:
            edge_xs = [bx0_v, bin_xs[1], bin_xs[2], bin_xs[3], bx0_v + total_w]
            edge_lbls = ["0", "0.2", "0.6", "1.2", "2.0s"]
            for ex, elbl in zip(edge_xs, edge_lbls):
                ax.plot([ex, ex], [sy0 - 0.04, sy0 + 0.05], color=PALETTE["slate"], lw=1.0, zorder=5)
                ax.text(ex, sy0 - 0.07, elbl, ha="center", va="top", fontsize=7.7, color=PALETTE["muted"], fontweight=600)

        draw_box(ax, bx0_v + total_w + 0.18, sy0 + 0.14, 1.32, 0.88, badge_txt,
                 fc=b_fc, ec=b_ec, lw=1.25, fontsize=8.1, text_color=b_ec, fontweight=600, rounding=0.07)

    ax.text(9.95, 0.96, "4 窗 × 双声道 = $2^8 = 256$ 联合态（自监督学习）",
            ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600)

    # Bottom banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.46,
             "协同机制：AEC 消除回声防自我打断；VAP 预测未来 2.0 s 概率区分句中犹豫等待（Hold）与轮次交接（Shift）！",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.4, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig150_concept_aec_loop_vap_heatmap.png")


# ---------------------------------------------------------------------------
# fig151: Ch 10 — GRPO (Token-Level Ratio Spikes) vs GSPO (Sequence Geometric Mean)
# ---------------------------------------------------------------------------

def make_fig151_concept_grpo_vs_gspo_moe_routing() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.75), (0, 13.4), (0, 5.75),
        "MoE 音频强化学习稳定性对比：(a) Token 级 GRPO 比率尖峰 vs (b) 序列级 GSPO 几何均值平滑",
    )

    toks = ["y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8"]
    old_e = ["E2", "E1", "E2", "E5", "E1", "E4", "E2", "E5"]
    new_e = ["E2", "E1", "E7", "E5", "E1", "E7", "E2", "E5"]
    ratios = [0.81, 0.80, 3.28, 0.80, 0.82, 3.22, 0.80, 0.81]
    flips = {2, 5}
    geom_mean = float(np.exp(np.mean(np.log(ratios))))
    y_max = 4.0

    # Helper to draw shared y-axis chart frame
    def draw_ratio_axes(x0: float, y0: float, w: float, h: float) -> tuple[float, float, float, float]:
        draw_box(ax, x0, y0, w, h, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.95, rounding=0.05, zorder=3)
        # Safe clip band [0.8, 1.2] around 1.0 (y_max = 4.0)
        y_base = y0 + 0.34
        y_span = h - 0.48
        y_1 = y_base + (1.0 / y_max) * y_span
        y_lo = y_base + (0.8 / y_max) * y_span
        y_hi = y_base + (1.2 / y_max) * y_span
        ax.add_patch(Rectangle((x0 + 0.56, y_lo), w - 0.72, y_hi - y_lo, facecolor=TINTS["teal"], edgecolor="none", alpha=0.85, zorder=3))
        ax.plot([x0 + 0.56, x0 + w - 0.16], [y_1, y_1], color=PALETTE["teal"], lw=1.1, ls="--", zorder=4)
        # Y ticks
        for tv in [0.0, 1.0, 2.0, 3.0]:
            yt = y_base + (tv / y_max) * y_span
            ax.plot([x0 + 0.50, x0 + 0.56], [yt, yt], color=PALETTE["slate"], lw=0.9, zorder=4)
            ax.text(x0 + 0.46, yt, f"{tv:.1f}", ha="right", va="center", fontsize=7.7, color=PALETTE["muted"], zorder=5)
        ax.plot([x0 + 0.56, x0 + 0.56], [y_base, y_base + y_span], color=PALETTE["slate"], lw=1.0, zorder=4)
        ax.plot([x0 + 0.56, x0 + w - 0.16], [y_base, y_base], color=PALETTE["slate"], lw=1.0, zorder=4)
        return x0 + 0.56, y_base, w - 0.72, y_span

    # ---- Panel (a): Token-Level GRPO ----
    draw_header_card(
        ax, 0.18, 0.78, 6.38, 4.82,
        "(a) Token 级 GRPO：MoE 路由跳变引发比率尖峰",
        ec=PALETTE["rust"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )
    ax.text(0.36, 4.82, "旧策略 $\\pi_{\\mathrm{old}}$", ha="left", va="center", fontsize=7.9, color=PALETTE["slate"], fontweight=600)
    ax.text(0.36, 4.34, "新策略 $\\pi_{\\theta}$", ha="left", va="center", fontsize=7.9, color=PALETTE["blue"], fontweight=600)

    sx0 = 1.50
    step_x = 0.61
    for i in range(8):
        cx = sx0 + i * step_x
        is_f = i in flips
        draw_box(ax, cx, 4.66, 0.50, 0.32, old_e[i], fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.8, text_color=PALETTE["slate"], rounding=0.04)
        draw_box(ax, cx, 4.18, 0.50, 0.32, new_e[i],
                 fc=TINTS["rust"] if is_f else TINTS["blue"],
                 ec=PALETTE["rust"] if is_f else PALETTE["blue"],
                 lw=1.25 if is_f else 0.9, fontsize=7.8,
                 text_color=PALETTE["rust"] if is_f else PALETTE["blue"], fontweight=600 if is_f else "normal", rounding=0.04)
        if is_f:
            draw_arrow(ax, (cx + 0.25, 4.65), (cx + 0.25, 4.52), color=PALETTE["rust"], lw=1.3, style="-|>,head_length=3.6,head_width=2.4")

    # Bar chart of r_t
    ax0, yb, aw, ys = draw_ratio_axes(0.38, 1.54, 5.98, 2.46)
    bar_w = 0.40
    for i, rv in enumerate(ratios):
        bx = ax0 + 0.16 + i * ((aw - 0.32) / 8.0)
        bh = (rv / y_max) * ys
        is_f = i in flips
        ax.add_patch(Rectangle((bx, yb), bar_w, bh, facecolor=PALETTE["rust"] if is_f else PALETTE["blue"], edgecolor="none", alpha=0.88, zorder=5))
        ax.text(bx + bar_w / 2.0, yb - 0.08, toks[i], ha="center", va="top", fontsize=7.7, color=PALETTE["rust"] if is_f else PALETTE["ink"], fontweight=600 if is_f else "normal")
        if is_f:
            ax.text(bx + bar_w / 2.0, yb + bh + 0.05, f"{rv:.2f}!", ha="center", va="bottom", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=6)

    ax.text(ax0 + aw - 0.04, yb + (1.28 / y_max) * ys, "裁剪带 $[1-\\varepsilon, 1+\\varepsilon]$", ha="right", va="bottom", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)
    draw_box(ax, 0.38, 0.92, 5.98, 0.48, "专家切换 ($E2/E4 \\to E7$) → 比率 $\\rho_t > 3.2$，方差爆炸!",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=8.0, text_color=PALETTE["rust"], fontweight=600, rounding=0.06)

    # ---- Panel (b): Sequence-Level GSPO ----
    draw_header_card(
        ax, 6.84, 0.78, 6.38, 4.82,
        "(b) 序列级 GSPO：整句几何均值平抑路由抖动",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )
    # Clean two-part formula card with generous vertical clearance (unified N5 rho_t!)
    draw_box(ax, 7.04, 4.14, 5.98, 0.88, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, rounding=0.07, zorder=3)
    ax.text(10.03, 4.84, "序列长度归一化重要性比率（整句几何均值）：",
            ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.text(10.03, 4.42, "$s(y) = \\left(\\prod_{t=1}^{|y|} \\rho_t\\right)^{1/|y|},\\quad \\rho_t = \\pi_\\theta(y_t)/\\pi_{\\mathrm{old}}(y_t)$",
            ha="center", va="center", fontsize=8.8, color=PALETTE["ink"], zorder=5)

    bx0, yb2, bw2, ys2 = draw_ratio_axes(7.04, 1.54, 5.98, 2.46)
    for i, rv in enumerate(ratios):
        bx = bx0 + 0.16 + i * ((bw2 - 0.32) / 8.0)
        bh = (rv / y_max) * ys2
        is_f = i in flips
        ax.add_patch(Rectangle((bx, yb2), bar_w, bh, facecolor=PALETTE["rust"] if is_f else PALETTE["slate"], edgecolor="none", alpha=0.16, zorder=4))
        ax.text(bx + bar_w / 2.0, yb2 - 0.08, toks[i], ha="center", va="top", fontsize=7.7, color=PALETTE["muted"])

    y_gspo = yb2 + (geom_mean / y_max) * ys2
    ax.add_patch(Rectangle((bx0 + 0.14, yb2), bw2 - 0.28, y_gspo - yb2, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.6, alpha=0.85, zorder=5))
    ax.plot([bx0 + 0.10, bx0 + bw2 - 0.10], [y_gspo, y_gspo], color=PALETTE["teal"], lw=2.5, zorder=6)
    ax.text(bx0 + bw2 * 0.50, y_gspo + 0.12, f"GSPO 整句几何平均 $s(y) = {geom_mean:.2f}$（概念示意带 [0.8, 1.2]）",
            ha="center", va="bottom", fontsize=8.0, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(bx0 + bw2 * 0.50, yb2 + (3.66 / y_max) * ys2, "浅红背景 = 原 token 尖峰被拉平",
            ha="center", va="center", fontsize=7.9, color=PALETTE["muted"], zorder=6)

    draw_box(ax, 7.04, 0.92, 5.98, 0.48, "局部路由抖动在整句几何均值中抵消 → MoE 稳定收敛!",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, rounding=0.06)

    # Bottom banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.46,
             "结论：MoE 音频强化学习应选用序列级 GSPO，避免个别 token 路由跳变引发比率尖峰与梯度爆炸！",
             fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.0, fontsize=8.4, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig151_concept_grpo_vs_gspo_moe_routing.png")


# ---------------------------------------------------------------------------
# fig152: Ch 4 / Ch 13 — 3:1 Hybrid Gated DeltaNet + Full Attention KV Budget
# ---------------------------------------------------------------------------

def make_fig152_concept_hybrid_deltanet_kv_budget() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.70), (0, 13.4), (0, 5.70),
        "3:1 混合注意力骨干 (Gated DeltaNet + 全注意力) 与定长状态覆写递推机理",
    )

    # ---- Left Panel (a): 3:1 Repeating Hybrid Architecture ----
    draw_header_card(
        ax, 0.18, 0.78, 6.46, 4.76,
        "(a) 3:1 混合骨干重复块（每 4 层 × N 组）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.7,
    )

    ly_pos = [1.14, 2.02, 2.90, 3.84]
    for idx, ly in enumerate(ly_pos):
        if idx < 3:
            draw_box(ax, 0.42, ly, 3.40, 0.68, f"第 {idx+1} 层 · Gated DeltaNet\n门控遗忘 + 原地覆写",
                     fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=8.1, text_color=PALETTE["teal"], fontweight=600, rounding=0.07)
            draw_arrow(ax, (3.84, ly + 0.34), (4.26, ly + 0.34), color=PALETTE["teal"], lw=1.4, style="-|>,head_length=4.5,head_width=2.6")
            draw_box(ax, 4.30, ly + 0.06, 1.18, 0.56, r"$\mathbf{S}_t \in \mathbb{R}^{d_v\times d_k}$",
                     fc="#FFFFFF", ec=PALETTE["teal"], lw=1.35, fontsize=7.9, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)
            ax.text(5.58, ly + 0.34, "$O(1)$ 恒定", ha="left", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600)
        else:
            draw_box(ax, 0.42, ly, 3.40, 0.74, "第 4 层 · 全注意力 GQA\n全局精确跨段检索",
                     fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, fontsize=8.1, text_color=PALETTE["blue"], fontweight=600, rounding=0.07)
            draw_arrow(ax, (3.84, ly + 0.37), (4.26, ly + 0.37), color=PALETTE["blue"], lw=1.4, style="-|>,head_length=4.5,head_width=2.6")
            # Clean growing KV cache ribbon with unobstructed label ABOVE
            for k_seg in range(4):
                ax.add_patch(Rectangle((4.30 + k_seg * 0.34, ly + 0.06), 0.30, 0.34,
                                       facecolor=TINTS["rust"] if k_seg == 3 else TINTS["blue"],
                                       edgecolor=PALETTE["rust"] if k_seg == 3 else PALETTE["blue"], lw=1.0, zorder=5))
            ax.text(4.96, ly + 0.54, "KV 随 $T$ 线性增长", ha="center", va="center", fontsize=7.7, color=PALETTE["rust"], fontweight=600, zorder=6)
            ax.text(5.74, ly + 0.23, "$O(T)$", ha="left", va="center", fontsize=8.1, color=PALETTE["rust"], fontweight=600)

        if idx < 3:
            draw_arrow(ax, (2.12, ly + 0.70), (2.12, ly_pos[idx + 1] - 0.02), color=PALETTE["ink"], lw=1.35, style="-|>,head_length=4.5,head_width=2.6")

    ax.text(3.41, 4.80, "75% 层数锁死 $O(1)$ 固定状态 · 25% 层保留全注意力",
            ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], fontweight=600)

    # ---- Right Panel (b): Gated DeltaNet Constant-Memory State-Update Recurrence Schematic ----
    draw_header_card(
        ax, 6.88, 0.78, 6.34, 4.76,
        "(b) Gated DeltaNet 定长状态递推：原地覆写 vs. O(T) KV 膨胀",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.5,
    )

    # Recurrence equation banner at top of Panel (b)
    draw_box(ax, 7.08, 4.38, 5.94, 0.54,
             r"$\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \beta_t (\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1} \mathbf{k}_t)\mathbf{k}_t^\top$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, fontsize=9.0, text_color=PALETTE["teal"], fontweight=600, rounding=0.06)

    # Sub-card 1 (Teal): Fixed d_v x d_k Matrix Overwrite / Forget Recurrence
    draw_box(ax, 7.08, 2.34, 5.94, 1.88, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, rounding=0.07, zorder=3)
    ax.text(10.05, 4.02, r"定长矩阵原地覆写（$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，每步显存严格恒定）",
            ha="center", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600, zorder=5)

    def draw_state_grid(gx: float, gy: float, side: float, shades: list[str], ec: str, lbl: str) -> None:
        cell_s = side / 4.0
        for r in range(4):
            for c in range(4):
                sh = shades[(r * 4 + c) % len(shades)]
                ax.add_patch(Rectangle((gx + c * cell_s, gy + (3 - r) * cell_s), cell_s, cell_s,
                                       facecolor=sh, edgecolor="#FFFFFF", lw=0.6, zorder=5))
        ax.add_patch(Rectangle((gx, gy), side, side, facecolor="none", edgecolor=ec, lw=1.35, zorder=6))
        ax.text(gx + side / 2.0, gy - 0.14, lbl, ha="center", va="top", fontsize=7.8, color=ec, fontweight=600, zorder=6)

    # Old state matrix S_{t-1}
    old_shades = ["#D9EDE8", "#B4DDD3", "#E8F5F1", "#8AC8BA", "#CBE7DF", "#EBF4F1", "#9FD3C7", "#D9EDE8"]
    draw_state_grid(7.28, 2.74, 0.96, old_shades, PALETTE["slate"], r"$\mathbf{S}_{t-1}$ ($d_v\!\times\!d_k$)")

    # Gate alpha_t (decay/forget)
    draw_arrow(ax, (8.28, 3.22), (8.62, 3.22), color=PALETTE["slate"], lw=1.45, style="-|>,head_length=4.2,head_width=2.6")
    draw_box(ax, 8.66, 3.34, 1.18, 0.44, r"$\times\,\alpha_t$ 遗忘",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.7, text_color=PALETTE["ochre"], fontweight=600, rounding=0.05)

    # Delta rule residual overwrite branch
    draw_box(ax, 8.66, 2.66, 2.76, 0.52,
             r"$+\,\beta_t(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1} \mathbf{k}_t)\mathbf{k}_t^\top$" + "\n只纠偏旧记忆未覆盖残差",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.4, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)

    # Combine into new state S_t (same fixed size!)
    draw_arrow(ax, (9.88, 3.56), (11.74, 3.36), color=PALETTE["ochre"], lw=1.35, style="-|>,head_length=4.2,head_width=2.6")
    draw_arrow(ax, (11.45, 2.92), (11.74, 3.06), color=PALETTE["teal"], lw=1.45, style="-|>,head_length=4.2,head_width=2.6")

    new_shades = ["#73BBA9", "#237263", "#B4DDD3", "#509F8D", "#9FD3C7", "#3D8C7A", "#CBE7DF", "#73BBA9"]
    draw_state_grid(11.78, 2.74, 0.96, new_shades, PALETTE["teal"], r"$\mathbf{S}_t$ (同尺寸 $O(1)$)")

    # Sub-card 2 (Rust): Contrast with Ever-Growing O(T) KV Cache
    draw_box(ax, 7.08, 0.96, 5.94, 1.24, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.07, zorder=3)
    ax.text(10.05, 2.02, r"对照：全注意力 KV Cache 持续追加列（$O(T)$ 线性膨胀）",
            ha="center", va="center", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=5)

    kv_x = 7.26
    for ti, (klbl, kw) in enumerate([
        (r"$k_1,v_1$", 0.72),
        (r"$k_2,v_2$", 0.72),
        (r"$k_3,v_3$", 0.72),
        ("...", 0.40),
        (r"$k_{t-1},v_{t-1}$", 0.94),
        (r"$k_t,v_t$", 0.74),
    ]):
        is_new = ti == 5
        draw_box(ax, kv_x, 1.38, kw, 0.42, klbl,
                 fc=PALETTE["rust"] if is_new else "#FFFFFF",
                 ec=PALETTE["rust"] if is_new else PALETTE["blue"],
                 lw=1.1 if is_new else 0.9, fontsize=7.3,
                 text_color="#FFFFFF" if is_new else PALETTE["blue"],
                 fontweight=600 if is_new else "normal", rounding=0.04, zorder=5)
        kv_x += kw + 0.07
    draw_arrow(ax, (kv_x + 0.02, 1.59), (12.84, 1.59), color=PALETTE["rust"], lw=1.7, style="-|>,head_length=5.0,head_width=3.0")
    ax.text(10.05, 1.14, "每步必须追加新列，60 分钟长音频显存线性暴涨",
            ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=5)

    # Bottom summary banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.46,
             "核心分工：75% DeltaNet 层借门控遗忘 + 误差覆写锁死 O(1) 定长状态，25% GQA 层保留全注意力支撑精确长程检索",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.3, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig152_concept_hybrid_deltanet_kv_budget.png")


# ---------------------------------------------------------------------------
# fig153: Ch 15 — Binaural ITD/ILD, Front-Back Cone of Confusion & FOA (W,Y,Z,X)
# ---------------------------------------------------------------------------

def make_fig153_concept_binaural_itd_ild_cone() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.75), (0, 13.4), (0, 5.75),
        "双耳定位物理直觉：(a) ITD 路径差与 ILD 头影 · (b) 前后混淆锥与 4 通道 FOA 破局",
    )

    def draw_head(cx: float, cy: float, r: float = 0.62) -> tuple[tuple[float, float], tuple[float, float]]:
        # Nose pointing UP (front 0 deg)
        nose = Polygon([(cx - 0.13, cy + r - 0.04), (cx + 0.13, cy + r - 0.04), (cx, cy + r + 0.22)],
                       closed=True, facecolor=TINTS["ochre"], edgecolor=PALETTE["slate"], lw=1.2, zorder=5)
        ax.add_patch(nose)
        # Head circle
        ax.add_patch(Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=1.5, zorder=6))
        ax.text(cx, cy, "人头\n俯视", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=7)
        # Left & Right Ears
        le = (cx - r - 0.06, cy)
        re = (cx + r + 0.06, cy)
        ax.add_patch(Ellipse(le, 0.16, 0.34, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.2, zorder=7))
        ax.add_patch(Ellipse(re, 0.16, 0.34, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.2, zorder=7))
        return le, re

    # ---- Left Panel (a): Binaural ITD & ILD ----
    draw_header_card(
        ax, 0.18, 0.78, 6.18, 4.82,
        "(a) 双耳 ITD（路径差 $\\Delta d$）与 ILD（高频头影衰减）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )
    hcx, hcy = 2.75, 2.66
    # Head shadow behind far (left) ear
    shadow = Polygon(
        [(hcx - 0.50, hcy + 0.42), (hcx - 2.10, hcy - 0.45), (hcx - 1.75, hcy - 1.25), (hcx - 0.12, hcy - 0.60)],
        closed=True, facecolor=TINTS["rust"], edgecolor="none", alpha=0.80, zorder=2,
    )
    ax.add_patch(shadow)
    ax.text(1.30, 1.84, "高频头影区\nILD 衰减\n10–20 dB", ha="center", va="center",
            fontsize=8.0, color=PALETTE["rust"], fontweight=600, zorder=5)

    le_a, re_a = draw_head(hcx, hcy, r=0.62)
    ax.text(le_a[0] - 0.12, le_a[1] + 0.28, "左耳", ha="right", va="center", fontsize=8.0, color=PALETTE["blue"], fontweight=600)
    ax.text(re_a[0] + 0.12, re_a[1] - 0.24, "右耳", ha="left", va="center", fontsize=8.0, color=PALETTE["teal"], fontweight=600)

    # Sound source S at front-right
    sx_a, sy_a = 5.38, 4.38
    ax.add_patch(Circle((sx_a, sy_a), 0.16, facecolor=PALETTE["rust"], edgecolor="#FFFFFF", lw=1.4, zorder=8))
    ax.text(sx_a, sy_a + 0.22, "声源 $S$", ha="center", va="bottom", fontsize=8.6, color=PALETTE["rust"], fontweight=600, zorder=8)
    for rr in [0.42, 0.78]:
        ax.add_patch(Arc((sx_a, sy_a), 2 * rr, 2 * rr, angle=0, theta1=185, theta2=255, color=PALETTE["rust"], lw=1.0, ls=":", zorder=4))

    # Ray d_R (short, teal) straight to right ear
    ax.plot([sx_a, re_a[0]], [sy_a, re_a[1]], color=PALETTE["teal"], lw=2.0, zorder=5)
    ax.text(4.56, 3.24, "近路 $d_R$", ha="left", va="center", fontsize=8.3, color=PALETTE["teal"], fontweight=600)

    # Woodworth diffraction path d_L curving cleanly OVER the top of the head to left ear!
    # Straight segment S -> tangent point above head, then ochre extra diffraction arc around top-left to left ear
    p_tan = (hcx + 0.18, hcy + 0.90)
    ax.plot([sx_a, p_tan[0]], [sy_a, p_tan[1]], color=PALETTE["blue"], lw=1.8, ls="--", zorder=5)
    ax.text(4.12, 4.02, "远路 $d_L$", ha="right", va="bottom", fontsize=8.3, color=PALETTE["blue"], fontweight=600)

    # Extra path Delta d curved cleanly OUTSIDE the head circle (top-left arc from p_tan -> left ear)
    t_arc = np.linspace(0, 1, 40)
    # Smooth quadratic Bezier from p_tan -> control(hcx-0.78, hcy+0.88) -> le_a
    ctrl = (hcx - 0.78, hcy + 0.88)
    bx_arc = (1 - t_arc) ** 2 * p_tan[0] + 2 * (1 - t_arc) * t_arc * ctrl[0] + t_arc ** 2 * le_a[0]
    by_arc = (1 - t_arc) ** 2 * p_tan[1] + 2 * (1 - t_arc) * t_arc * ctrl[1] + t_arc ** 2 * le_a[1]
    ax.plot(bx_arc, by_arc, color=PALETTE["ochre"], lw=3.6, solid_capstyle="round", zorder=6)
    ax.text(1.76, 3.84, "多走绕射路 $\\Delta d = d_L - d_R$\n$\\mathrm{ITD} = \\Delta d / c$", ha="center", va="bottom",
            fontsize=8.0, color=PALETTE["ochre"], fontweight=600, zorder=7)

    draw_box(ax, 0.42, 0.94, 5.70, 0.52, "低频 (<1.5 kHz) 主靠 ITD 时差 · 高频 (>2 kHz) 主靠 ILD 声强差",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=8.1, text_color=PALETTE["ink"], rounding=0.06)

    # ---- Right Panel (b): Cone of Confusion & 4-Channel FOA Solution ----
    draw_header_card(
        ax, 6.60, 0.78, 6.62, 4.82,
        "(b) 前后混淆锥 (Cone of Confusion) 与 4 通道 FOA 破局",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.6,
    )

    hcx_b, hcy_b = 9.04, 3.16
    le_b, re_b = draw_head(hcx_b, hcy_b, r=0.50)

    ax.plot([6.78, 9.72], [hcy_b, hcy_b], color=PALETTE["slate"], lw=1.0, ls=":", zorder=3)
    ax.text(6.84, hcy_b + 0.08, "双耳轴", ha="left", va="bottom", fontsize=7.7, color=PALETTE["muted"])

    sf = (7.78, hcy_b + 1.15)
    sb = (7.78, hcy_b - 1.15)
    cy_c = np.linspace(-1.32, 1.32, 60)
    cx_c = 8.32 - 0.41 * (cy_c ** 2)
    ax.plot(cx_c, hcy_b + cy_c, color=PALETTE["rust"], lw=1.6, ls="--", zorder=4)
    ax.text(8.04, hcy_b + 1.48, "混淆锥面", ha="center", va="bottom", fontsize=7.9, color=PALETTE["rust"], fontweight=600)

    # Zero CJK inside math mode! Mirror cone & +45/+135 deg sources to left-ear (+Y) side in AmbiX right-handed frame.
    ax.add_patch(Circle(sf, 0.14, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=1.3, zorder=8))
    ax.text(sf[0] - 0.34, sf[1] + 0.02, "$S_1$ 前\n($+45^\\circ$)", ha="right", va="center", fontsize=8.0, color=PALETTE["blue"], fontweight=600)
    ax.add_patch(Circle(sb, 0.14, facecolor=PALETTE["rust"], edgecolor="#FFFFFF", lw=1.3, zorder=8))
    ax.text(sb[0] - 0.34, sb[1] - 0.02, "$S_2$ 后\n($+135^\\circ$)", ha="right", va="center", fontsize=8.0, color=PALETTE["rust"], fontweight=600)

    ax.plot([sf[0], le_b[0]], [sf[1], le_b[1]], color=PALETTE["blue"], lw=1.35, alpha=0.8, zorder=4)
    ax.plot([sb[0], le_b[0]], [sb[1], le_b[1]], color=PALETTE["rust"], lw=1.35, alpha=0.8, zorder=4)

    draw_box(ax, 6.82, 0.94, 2.98, 0.72, "几何盲区：$\\Delta d_1 = \\Delta d_2$\n纯双耳无法区分前后!",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=8.0, text_color=PALETTE["rust"], fontweight=600, rounding=0.06)

    draw_arrow(ax, (9.82, 3.16), (10.30, 3.16), color=PALETTE["teal"], lw=2.0)
    ax.text(10.06, 3.34, "破局", ha="center", va="bottom", fontsize=8.0, color=PALETTE["teal"], fontweight=600)

    draw_box(ax, 10.36, 0.94, 2.66, 4.02, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, rounding=0.07, zorder=3)
    ax.text(11.69, 4.74, "4 通道 FOA (AmbiX)", ha="center", va="center", fontsize=8.5, color=PALETTE["teal"], fontweight=600, zorder=5)

    wx, wy = 11.04, 3.92
    ax.add_patch(Circle((wx, wy), 0.34, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.4, zorder=5))
    ax.text(wx, wy, "$+$", ha="center", va="center", fontsize=9.5, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(wx, wy - 0.46, "$W$ (全向声压)", ha="center", va="top", fontsize=7.7, color=PALETTE["blue"], fontweight=600)

    xx, xy = 12.34, 3.92
    ax.add_patch(Circle((xx, xy + 0.21), 0.21, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.4, zorder=5))
    ax.add_patch(Circle((xx, xy - 0.21), 0.21, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.4, ls="--", zorder=5))
    ax.text(xx, xy + 0.21, "+", ha="center", va="center", fontsize=9.0, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(xx, xy - 0.21, "−", ha="center", va="center", fontsize=9.5, color=PALETTE["rust"], fontweight=600, zorder=6)
    ax.text(xx, xy - 0.46, "$X$ (前+/后−)", ha="center", va="top", fontsize=7.7, color=PALETTE["teal"], fontweight=600)

    yx, yy = 11.04, 2.46
    ax.add_patch(Circle((yx - 0.21, yy), 0.21, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.4, zorder=5))
    ax.add_patch(Circle((yx + 0.21, yy), 0.21, facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=1.3, ls="--", zorder=5))
    ax.text(yx - 0.21, yy, "+", ha="center", va="center", fontsize=9.0, color=PALETTE["ochre"], fontweight=600, zorder=6)
    ax.text(yx + 0.21, yy, "−", ha="center", va="center", fontsize=9.5, color=PALETTE["ochre"], fontweight=600, zorder=6)
    ax.text(yx, yy - 0.34, "$Y$ (左+/右−)", ha="center", va="top", fontsize=7.7, color=PALETTE["ochre"], fontweight=600)

    # 4. Z (Bottom-Right, Plum 3D elevation dipole)
    zx, zy = 12.34, 2.46
    ax.add_patch(Ellipse((zx, zy + 0.18), 0.32, 0.24, facecolor=TINTS["plum"], edgecolor=PALETTE["plum"], lw=1.3, zorder=5))
    ax.add_patch(Ellipse((zx, zy - 0.18), 0.32, 0.24, facecolor="#FFFFFF", edgecolor=PALETTE["plum"], lw=1.2, ls="--", zorder=5))
    ax.text(zx, zy + 0.18, "上", ha="center", va="center", fontsize=7.6, color=PALETTE["plum"], fontweight=600, zorder=6)
    ax.text(zx, zy - 0.18, "下", ha="center", va="center", fontsize=7.6, color=PALETTE["plum"], fontweight=600, zorder=6)
    ax.text(zx, zy - 0.36, "$Z$ (仰角)", ha="center", va="top", fontsize=7.7, color=PALETTE["plum"], fontweight=600)

    draw_box(ax, 10.50, 1.08, 2.38, 0.72, "正负符号破前后，\n四路幅值定 3D 方向!",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.8, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)

    # Bottom banner
    draw_box(ax, 0.18, 0.14, 13.04, 0.46,
             "空间音频桥梁：双耳仅 2 通道必存在前后混淆锥；一阶全景声 FOA 用 4 路球谐正交偶极 ($W, Y, Z, X$) 彻底打破前后与上下歧义！",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.35, text_color=PALETTE["ink"], rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig153_concept_binaural_itd_ild_cone.png")


# ---------------------------------------------------------------------------
# fig154: Ch 17 — Psychoacoustic Masking Spectrum & Spoof EER vs min-tDCF
# ---------------------------------------------------------------------------

def make_fig154_concept_psychoacoustic_masking_tdcf() -> Path:
    fig = plt.figure(figsize=(11.0, 5.10))
    fig.suptitle(
        "音频安全双直觉：(a) 心理声学掩蔽隐身对抗扰动 · (b) 伪造检测 EER 与 min-tDCF 阈值偏移",
        fontsize=11.0, fontweight=600, color=PALETTE["ink"], y=0.965,
    )
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 0.58], hspace=0.25, wspace=0.19, top=0.85, bottom=0.04, left=0.07, right=0.97)

    # ---- Panel (a): Psychoacoustic Masking Spectrum ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PALETTE["bg"])
    f = np.linspace(0.1, 8.0, 400)
    # Realistic speech formant envelope (3 formants F1, F2, F3)
    speech_db = (
        -52.0
        + 44.0 * np.exp(-0.5 * ((f - 0.75) / 0.38) ** 2)
        + 36.0 * np.exp(-0.5 * ((f - 2.05) / 0.50) ** 2)
        + 26.0 * np.exp(-0.5 * ((f - 3.45) / 0.62) ** 2)
        + 12.0 * np.exp(-0.5 * ((f - 5.20) / 0.90) ** 2)
    )
    # Human auditory masking threshold curve wrapping below formants (higher right below peaks, rises gently at extremes)
    quiet_thr = -55.0 + 3.5 * ((f - 3.0) / 4.5) ** 2
    mask_spread = (
        -55.0
        + 35.0 * np.exp(-0.5 * ((f - 0.85) / 0.68) ** 2)
        + 28.0 * np.exp(-0.5 * ((f - 2.15) / 0.82) ** 2)
        + 19.0 * np.exp(-0.5 * ((f - 3.55) / 0.95) ** 2)
    )
    # Smooth log-sum-exp blend (k=2.5) replacing sharp V-kink at ~5.7 kHz
    k_lse = 2.5
    m_max = np.maximum(quiet_thr, mask_spread)
    mask_thr = m_max + np.log(np.exp(k_lse * (quiet_thr - m_max)) + np.exp(k_lse * (mask_spread - m_max))) / k_lse

    # Adversarial perturbation delta(f) strictly BELOW mask_thr
    rng = np.random.default_rng(7)
    ripple = 0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * f) ** 2 * rng.uniform(0.55, 1.0, len(f))
    delta_db = mask_thr - 4.0 - 9.0 * (1.0 - ripple)

    ax1.fill_between(f, -65, speech_db, color=TINTS["blue"], alpha=0.85, zorder=2)
    ax1.plot(f, speech_db, color=PALETTE["blue"], lw=2.0, label="正常语音共振峰频谱", zorder=4)
    ax1.plot(f, mask_thr, color=PALETTE["teal"], lw=2.2, label="人耳掩蔽阈值 $\\theta_{\\mathrm{mask}}(f)$", zorder=5)
    ax1.fill_between(f, -65, delta_db, color="#F5CEC3", alpha=0.85, zorder=3)
    ax1.plot(f, delta_db, color=PALETTE["rust"], lw=1.4, label="对抗扰动 $\\delta(f) < \\theta_{\\mathrm{mask}}$", zorder=6)

    ax1.annotate("强共振峰抬高\n人耳掩蔽阈值", xy=(0.82, -9.0), xytext=(2.25, -6.5),
                 fontsize=8.1, fontweight=600, color=PALETTE["blue"],
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.25), zorder=8)
    # Land red arrow tip EXACTLY on a prominent peak of the jagged adversarial perturbation curve delta_db!
    search_mask = (f >= 2.20) & (f <= 2.60)
    idx_peak = np.where(search_mask)[0][int(np.argmax(delta_db[search_mask]))]
    ax1.annotate("扰动藏于绿线之下：\n低于掩蔽阈值人耳不可闻，ASR 误识别!",
                 xy=(float(f[idx_peak]), float(delta_db[idx_peak])), xytext=(4.05, -24.5),
                 fontsize=7.6, fontweight=600, color=PALETTE["rust"],
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["rust"], lw=1.45), zorder=8)

    ax1.set_xlim(0, 8.0)
    ax1.set_ylim(-64, 4)
    ax1.set_xlabel("频率 $f$ (kHz)", fontsize=8.4, fontweight=600)
    ax1.set_ylabel("功率谱密度 (dB)", fontsize=8.4, fontweight=600)
    ax1.set_title("(a) 心理声学掩蔽频谱：对抗扰动隐身机理", fontsize=9.2, fontweight=600, color=PALETTE["blue"], pad=7)
    ax1.tick_params(labelsize=7.9)
    ax1.grid(True, linestyle=":", alpha=0.55, color=PALETTE["line"])
    ax1.legend(loc="upper right", fontsize=7.7, frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE["line"])
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # ---- Panel (b): Spoof Detection Bimodal Scores (EER vs min-tDCF) ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PALETTE["bg"])
    s = np.linspace(-4.5, 4.8, 400)
    p_spoof = (1.0 / (0.95 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((s + 1.15) / 0.95) ** 2)
    p_bona = (1.0 / (0.95 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((s - 1.45) / 0.95) ** 2)

    t_eer = 0.15
    t_tdcf = 1.05

    ax2.fill_between(s, 0, p_spoof, color=TINTS["rust"], alpha=0.80, zorder=2)
    ax2.plot(s, p_spoof, color=PALETTE["rust"], lw=2.0, label="伪造攻击分布 (Spoof)", zorder=4)
    ax2.fill_between(s, 0, p_bona, color=TINTS["blue"], alpha=0.72, zorder=2)
    ax2.plot(s, p_bona, color=PALETTE["blue"], lw=2.0, label="真人语音分布 (Bona fide)", zorder=4)

    mask_fa = s >= t_tdcf
    ax2.fill_between(s[mask_fa], 0, p_spoof[mask_fa], color=PALETTE["rust"], alpha=0.65, zorder=5)

    # EER threshold vertical dashed line (labels cleanly ABOVE bell peaks in open sky!)
    ax2.axvline(t_eer, color=PALETTE["slate"], lw=1.6, ls="--", zorder=6)
    ax2.text(t_eer - 0.10, 0.535, "EER 阈值\n(FA = FR)", ha="right", va="top",
             fontsize=7.8, color=PALETTE["slate"], fontweight=600, zorder=7)

    # min-tDCF shifted threshold vertical bold teal line
    ax2.axvline(t_tdcf, color=PALETTE["teal"], lw=2.2, zorder=6)
    ax2.text(t_tdcf + 0.12, 0.535, "min-tDCF 阈值\n(严防误放伪造!)", ha="left", va="top",
             fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=7)

    # Horizontal shift arrow cleanly in open sky ABOVE peaks
    ax2.annotate("", xy=(t_tdcf - 0.04, 0.455), xytext=(t_eer + 0.04, 0.455),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.50,head_width=0.32", color=PALETTE["teal"], lw=1.8), zorder=7)
    ax2.text((t_eer + t_tdcf) / 2.0, 0.468, "右移", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=7)

    ax2.annotate("高误放代价\n$C_{\\mathrm{fa}} \\gg C_{\\mathrm{miss}}$\n大幅压缩红尾", xy=(1.32, 0.015), xytext=(2.82, 0.25),
                 fontsize=7.7, fontweight=600, color=PALETTE["rust"],
                 bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["rust"], lw=1.3), zorder=8)

    ax2.set_xlim(-4.75, 4.75)
    ax2.set_ylim(0, 0.56)
    ax2.set_xlabel("反欺骗检测得分 $s$（越高越像真人）", fontsize=8.4, fontweight=600)
    ax2.set_ylabel("概率密度", fontsize=8.4, fontweight=600)
    ax2.set_title("(b) 反欺骗分数双峰分布：EER vs min-tDCF", fontsize=9.2, fontweight=600, color=PALETTE["teal"], pad=7)
    ax2.tick_params(labelsize=7.9)
    ax2.grid(True, linestyle=":", alpha=0.55, color=PALETTE["line"])
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE["line"],
               handlelength=1.6, borderpad=0.35)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # Bottom unified banner
    ax_bot = fig.add_subplot(gs[1, :])
    ax_bot.set_xlim(0, 13.4)
    ax_bot.set_ylim(0, 1.0)
    ax_bot.axis("off")
    draw_box(ax_bot, 0.02, 0.08, 13.36, 0.84,
             "安全工程启示：听觉不可察觉并不等于模型安全；声纹门禁上线评估不能只看对称 EER，必须按业务风险权重以 min-tDCF 设定保守阈值！",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.0, text_color=PALETTE["ink"], rounding=0.06)

    return save_concept_png(fig, FIG_DIR / "fig154_concept_psychoacoustic_masking_tdcf.png")


# ---------------------------------------------------------------------------
# fig165: 00a Quickstart — 15-Min Lab Signal & Latency Pipeline
# ---------------------------------------------------------------------------

def make_fig165_concept_quickstart_lab_pipeline() -> Path:
    fig, ax = setup_canvas(
        (11.2, 5.15), (0, 11.2), (0, 5.15),
        "15 分钟入门实验信号流：元音波形 → Log-Mel → 降采样 → RVQ 压缩 → 全双工延迟对比",
        title_fs=11.0,
    )

    # 5 crisp horizontal cards (width 1.94, gap 0.28 -> total 10.82, x0=0.19)
    cw, gap = 1.94, 0.28
    xs = [0.19 + i * (cw + gap) for i in range(5)]
    card_y, card_h = 1.06, 3.84

    specs = [
        ("① 16 kHz 元音波形", PALETTE["blue"], TINTS["blue"], "40,960 点 · 2.56 s\n/a/ → /i/ → /u/ → /e/"),
        ("② 100 Hz Log-Mel", PALETTE["teal"], TINTS["teal"], "40×254 帧 (ref)\n25 ms 窗 / 10 ms 移"),
        ("③ 50 Hz 降采样", PALETTE["ochre"], TINTS["ochre"], "2× 时域池化\n127 帧 × 40 维"),
        ("④ Q=1..8 RVQ", PALETTE["plum"], TINTS["plum"], "K=8 (3 bit/级)\n0.15～1.20 kbps"),
        ("⑤ 首响 TTFA 对比", PALETTE["rust"], TINTS["rust"], "全双工 320 ms vs\n级联 1150 ms (3.59×)"),
    ]

    for i, (head, ec, fc, footer) in enumerate(specs):
        cx = xs[i]
        draw_header_card(ax, cx, card_y, cw, card_h, head, ec=ec, fc=fc, header_h=0.40, title_fs=8.2)
        # Inner crisp white visual glyph frame
        draw_box(ax, cx + 0.10, 2.02, cw - 0.20, 2.26, "", fc="#FFFFFF", ec=ec, lw=0.95, rounding=0.06, zorder=3)
        # Footer spec box inside card
        draw_box(ax, cx + 0.10, 1.18, cw - 0.20, 0.72, footer, fc="#FFFFFF", ec=PALETTE["line"], lw=0.85,
                 fontsize=8.0, text_color=PALETTE["ink"], fontweight=600, rounding=0.05, zorder=4)
        if i < 4:
            draw_arrow(ax, (cx + cw + 0.03, 3.10), (xs[i + 1] - 0.03, 3.10),
                       color=PALETTE["ink"], lw=1.6, style="-|>,head_length=5.0,head_width=3.0", zorder=6)

    # ---- Glyph 1: 16 kHz Vowel Sequence Waveform /a/ -> /i/ -> /u/ -> /e/ ----
    x0 = xs[0] + 0.18
    gw = cw - 0.36
    t_w = np.linspace(0, 1, 180)
    env = (
        0.95 * np.exp(-((t_w - 0.14) / 0.09) ** 2)
        + 0.78 * np.exp(-((t_w - 0.38) / 0.08) ** 2)
        + 0.88 * np.exp(-((t_w - 0.63) / 0.09) ** 2)
        + 0.82 * np.exp(-((t_w - 0.86) / 0.09) ** 2)
    )
    wave = 3.22 + 0.56 * env * np.sin(2 * np.pi * (18 * t_w + 4 * np.sin(np.pi * t_w)))
    ax.plot([x0, x0 + gw], [3.22, 3.22], color=PALETTE["line"], lw=0.8, zorder=4)
    ax.plot(x0 + gw * t_w, wave, color=PALETTE["blue"], lw=1.25, zorder=5)
    for vi, vlbl in enumerate(["/a/", "/i/", "/u/", "/e/"]):
        vx = x0 + gw * (0.14 + vi * 0.24)
        ax.text(vx, 2.34, vlbl, ha="center", va="center", fontsize=8.0, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(xs[0] + cw / 2.0, 4.08, r"$f_0$ 起伏合成声波", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=6)

    # ---- Glyph 2: 100 Hz Log-Mel Spectrogram Bands ----
    x1 = xs[1] + 0.20
    mw, mh = cw - 0.40, 1.48
    my0 = 2.40
    ax.add_patch(Rectangle((x1, my0), mw, mh, facecolor="#EDF5F3", edgecolor=PALETTE["teal"], lw=0.9, zorder=4))
    # Draw 4 columns x 6 mel bands simulating F1/F2/F3 formant tracks across 4 vowels
    f_patterns = [
        [0.2, 0.85, 0.65, 0.30, 0.55, 0.20],  # /a/
        [0.75, 0.20, 0.18, 0.55, 0.90, 0.40], # /i/
        [0.85, 0.55, 0.22, 0.15, 0.25, 0.12], # /u/
        [0.35, 0.72, 0.30, 0.82, 0.50, 0.22], # /e/
    ]
    shades_m = ["#EAF4F1", "#BFE0D7", "#7BBAA9", "#237263"]
    for c in range(4):
        for r in range(6):
            val = f_patterns[c][r]
            col_m = shades_m[min(3, int(val * 3.99))]
            ax.add_patch(Rectangle((x1 + c * (mw / 4.0) + 0.02, my0 + r * (mh / 6.0) + 0.02),
                                   mw / 4.0 - 0.04, mh / 6.0 - 0.04, facecolor=col_m, edgecolor="none", zorder=5))
    ax.text(xs[1] + cw / 2.0, 4.08, "40 带梅尔共振峰", ha="center", va="center", fontsize=8.0, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(xs[1] + cw / 2.0, 2.20, "100 Hz 保真参考", ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], fontweight=600, zorder=6)

    # ---- Glyph 3: 50 Hz 2x Conv/Avg Downsampling ----
    x2 = xs[2] + 0.20
    pw2 = cw - 0.40
    ax.text(xs[2] + cw / 2.0, 4.08, "2× 卷积 / 池化", ha="center", va="center", fontsize=8.0, color=PALETTE["ochre"], fontweight=600, zorder=6)
    # Top row: 6 fine 10 ms frames
    for k in range(6):
        fx = x2 + k * (pw2 / 6.0)
        ax.add_patch(Rectangle((fx + 0.02, 3.44), pw2 / 6.0 - 0.04, 0.38, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.85, zorder=5))
    # Merge arrows 2 -> 1
    for g in range(3):
        gx_mid = x2 + (2 * g + 1) * (pw2 / 6.0)
        draw_arrow(ax, (gx_mid, 3.40), (gx_mid, 2.98), color=PALETTE["ochre"], lw=1.25, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
        ax.add_patch(Rectangle((x2 + g * (pw2 / 3.0) + 0.04, 2.48), pw2 / 3.0 - 0.08, 0.46,
                               facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.1, zorder=5))
    ax.text(xs[2] + cw / 2.0, 2.24, "20 ms / token 帧", ha="center", va="center", fontsize=8.0, color=PALETTE["ochre"], fontweight=600, zorder=6)

    # ---- Glyph 4: Q=1..8 RVQ Residual Compression Bars (with explicit kbps units on bar tops!) ----
    x3 = xs[3] + 0.16
    bw3 = cw - 0.32
    ax.text(xs[3] + cw / 2.0, 4.08, "多级残差码率 (kbps)", ha="center", va="center", fontsize=8.0, color=PALETTE["plum"], fontweight=600, zorder=6)
    q_specs = [("Q=1", 0.30, "0.15\nkbps"), ("Q=2", 0.50, "0.30\nkbps"), ("Q=4", 0.72, "0.60\nkbps"), ("Q=8", 0.94, "1.20\nkbps")]
    for qi, (qlbl, qh, qbps) in enumerate(q_specs):
        qx = x3 + qi * (bw3 / 4.0) + 0.03
        qw = bw3 / 4.0 - 0.06
        bh = 1.12 * qh
        ax.add_patch(Rectangle((qx, 2.46), qw, bh, facecolor=PALETTE["plum"], edgecolor="#FFFFFF", lw=0.7, alpha=0.45 + 0.16 * qi, zorder=5))
        ax.text(qx + qw / 2.0, 2.46 + bh + 0.04, qbps, ha="center", va="bottom", fontsize=6.7, color=PALETTE["plum"], fontweight=600, linespacing=0.95, zorder=6)
        ax.text(qx + qw / 2.0, 2.24, qlbl, ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], fontweight=600, zorder=6)

    # ---- Glyph 5: Duplex 320 ms vs Cascade 1150 ms Bar Timeline ----
    x4 = xs[4] + 0.18
    bw4 = cw - 0.36
    ax.text(xs[4] + cw / 2.0, 4.08, "端到端首响预算", ha="center", va="center", fontsize=8.0, color=PALETTE["rust"], fontweight=600, zorder=6)
    # Cascade stacked segments (300+200+350+220+80 = 1150 ms)
    ax.text(x4, 3.74, "半双工级联 1150 ms", ha="left", va="center", fontsize=7.8, color=PALETTE["rust"], fontweight=600, zorder=6)
    segs_c = [(300, "#D97C63"), (200, "#C76348"), (350, "#B84A2E"), (220, "#993B22"), (80, "#6E2A18")]
    cur_x = x4
    for dur, scol in segs_c:
        sw_s = bw4 * (dur / 1150.0)
        ax.add_patch(Rectangle((cur_x, 3.30), sw_s, 0.30, facecolor=scol, edgecolor="#FFFFFF", lw=0.6, zorder=5))
        cur_x += sw_s
    # Duplex bar (320 ms)
    ax.text(x4, 3.04, "原生全双工 320 ms", ha="left", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=6)
    sw_d = bw4 * (320.0 / 1150.0)
    ax.add_patch(Rectangle((x4, 2.60), sw_d, 0.30, facecolor=PALETTE["teal"], edgecolor="#FFFFFF", lw=0.6, zorder=5))
    draw_box(ax, x4 + sw_d + 0.12, 2.58, bw4 - sw_d - 0.12, 0.34, "快 3.59×!",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=8.0, text_color=PALETTE["teal"], fontweight=600, rounding=0.05, zorder=6)
    ax.text(xs[4] + cw / 2.0, 2.24, "压缩 >200× · 实时交互", ha="center", va="center", fontsize=7.8, color=PALETTE["slate"], fontweight=600, zorder=6)

    # Dashed reference bypass from Stage 2 (100 Hz ref) under Stage 3 to Stage 4 (SNR check) — clean broken rail, ZERO line-through-text!
    x_ref_l = xs[1] + cw / 2.0
    x_ref_r = xs[3] + cw / 2.0
    x_ref_mid = (x_ref_l + x_ref_r) / 2.0
    y_ref = 0.80
    pill_w = 3.74
    ax.plot([x_ref_l, x_ref_l, x_ref_mid - pill_w / 2.0 - 0.04], [1.04, y_ref, y_ref],
            color=PALETTE["teal"], lw=1.35, ls="--", zorder=4)
    ax.plot([x_ref_mid + pill_w / 2.0 + 0.04, x_ref_r], [y_ref, y_ref],
            color=PALETTE["teal"], lw=1.35, ls="--", zorder=4)
    draw_arrow(ax, (x_ref_r, y_ref), (x_ref_r, 1.04), color=PALETTE["teal"], lw=1.35, ls="--", zorder=5)
    draw_box(ax, x_ref_mid - pill_w / 2.0, y_ref - 0.14, pill_w, 0.28,
             "100 Hz 固定参考 ref → 核算 RVQ 重建 SNR (dB)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.8, text_color=PALETTE["teal"],
             fontweight=600, rounding=0.06, zorder=7)

    # Bottom summary banner
    draw_box(ax, 0.19, 0.12, 10.82, 0.44,
             "零 GPU 纯 NumPy 首实验：一条脚本走通全书核心脉络 — 声学前端 → 离散码率 → 全双工首响预算",
             fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.2, text_color=PALETTE["ink"], fontweight=600, rounding=0.06, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig165_concept_quickstart_lab_pipeline.png")


# ---------------------------------------------------------------------------
# fig166: Ch 12 §12.2.2 & §12.1.2 — Multi-Stream SFT Mask Matrix & 5 Anti-Forgetting Defenses
# ---------------------------------------------------------------------------

def make_fig166_concept_multistream_sft_mask_antiforget() -> Path:
    fig, ax = setup_canvas(
        (11.2, 6.00), (0, 11.2), (0, 6.00),
        "多流 SFT 损失权重矩阵与抑制“语音税”五大反遗忘机制",
        title_fs=11.0,
    )

    # ---- Top Panel (a): Multi-Stream SFT Loss-Weight Matrix (explicit per-layer totals summing to 10+3+4=17!) ----
    draw_header_card(
        ax, 0.18, 2.12, 10.84, 3.68,
        "(a) 多流 SFT 损失掩码与码本加权矩阵（时间步 t=1..6 × 5 通道 · 阶段 1/2 音频开关）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.40, title_fs=8.5,
    )

    col_x0, col_w, col_gap = 2.14, 0.82, 0.05
    row_h, row_gap = 0.44, 0.07
    row_ys = [4.60, 4.09, 3.58, 3.07, 2.56]

    for c in range(6):
        cx = col_x0 + c * (col_w + col_gap)
        ax.text(cx + col_w / 2.0, 5.16, f"$t={c+1}$", ha="center", va="center",
                fontsize=8.2, color=PALETTE["slate"], fontweight=600, zorder=5)

    stream_rows = [
        (r"用户话筒 $U_t$", PALETTE["slate"], [("0.0 掩蔽", "#F0F2F5", PALETTE["line"], PALETTE["muted"], "--")] * 6),
        (r"助手文本 $W_t$", PALETTE["blue"], [
            ("1.0 你好", TINTS["blue"], PALETTE["blue"], PALETTE["blue"], "-"),
            ("0.5 PAD", TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"], "-"),
            ("1.0 请问", TINTS["blue"], PALETTE["blue"], PALETTE["blue"], "-"),
            ("0.5 PAD", TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"], "-"),
            ("1.0 需要", TINTS["blue"], PALETTE["blue"], PALETTE["blue"], "-"),
            ("0.5 PAD", TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"], "-"),
        ]),
        ("CB0 (1层×10=10)", PALETTE["teal"], [("10.0 重点", PALETTE["teal"], PALETTE["teal"], "#FFFFFF", "-")] * 6),
        ("CB1–3 (3层×1=3)", PALETTE["blue"], [("1.0 残差", TINTS["teal"], PALETTE["teal"], PALETTE["teal"], "-")] * 6),
        ("CB4–7 (4层×1=4)", PALETTE["plum"], [("1.0 细节", TINTS["plum"], PALETTE["plum"], PALETTE["plum"], "-")] * 6),
    ]

    for r_idx, (rname, rcol, cells) in enumerate(stream_rows):
        ry = row_ys[r_idx]
        draw_box(ax, 0.30, ry, 1.74, row_h, rname, fc="#FFFFFF", ec=rcol, lw=0.95,
                 fontsize=7.75, text_color=rcol, fontweight=600, rounding=0.05, zorder=4)
        for c_idx, (ctxt, cfc, cec, ctc, cls) in enumerate(cells):
            cx = col_x0 + c_idx * (col_w + col_gap)
            draw_box(ax, cx, ry, col_w, row_h, ctxt, fc=cfc, ec=cec, lw=0.95, ls=cls,
                     fontsize=7.5, text_color=ctc, fontweight=600, rounding=0.04, zorder=4)

    ax.text(4.74, 2.32, "音频总权 10 + 3 + 4 = 17（CB0 占 10/17 = 58.8%）· 用户麦置 0 · <PAD> 折半 0.5",
            ha="center", va="center", fontsize=7.95, color=PALETTE["ink"], fontweight=600, zorder=5)

    # Right Side Panel inside (a): Stage-1 vs Stage-2 Audio Switch
    draw_box(ax, 7.60, 2.56, 3.24, 2.50, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, rounding=0.07, zorder=3)
    ax.text(9.22, 4.88, r"两阶段音频损失开关 $\mathbb{I}_{\mathrm{aud}}$",
            ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight=600, zorder=5)

    draw_box(ax, 7.74, 3.88, 2.96, 0.80,
             "阶段 1 · 理解预热\n" + r"$\mathbb{I}_{\mathrm{aud}} = 0$：仅训文本流 $W_t$" + "\n音频损失置零，稳固跨模态理解",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8, text_color=PALETTE["ink"], fontweight=600, rounding=0.05, zorder=5)
    draw_arrow(ax, (9.22, 3.84), (9.22, 3.58), color=PALETTE["teal"], lw=1.6, style="-|>,head_length=4.5,head_width=2.8", zorder=6)
    draw_box(ax, 7.74, 2.68, 2.96, 0.86,
             "阶段 2 · 联合发声\n" + r"$\mathbb{I}_{\mathrm{aud}} = 1$：全开 CB0–7" + "\nCB0 独享 10/(10+3+4) = 58.8%",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.75, text_color=PALETTE["teal"], fontweight=600, rounding=0.05, zorder=5)

    # ---- Bottom Panel (b): 5 Visual Anti-Forgetting Mechanism Glyphs (replaces dense text poster!) ----
    draw_header_card(
        ax, 0.18, 0.16, 10.84, 1.80,
        "(b) 抑制“语音税”与灾难性遗忘的五大工程机制",
        ec=PALETTE["plum"], fc=PALETTE["bg"], header_h=0.38, title_fs=8.5,
    )

    dw, dgap = 1.98, 0.16
    dx0 = 0.33
    card_meta = [
        ("① MoLoRA 隔离", "纯文本零漂移", PALETTE["blue"]),
        ("② 50% 文本回放", "稳住数学/代码", PALETTE["teal"]),
        ("③ Thinker-Talker", "阻断声学梯度", PALETTE["ochre"]),
        ("④ DeSTA 自蒸馏", "基座自生成对齐", PALETTE["plum"]),
        ("⑤ 激活微调缩放", "抑短句过拟合", PALETTE["rust"]),
    ]
    for i, (dhead, dsub, dec) in enumerate(card_meta):
        dx = dx0 + i * (dw + dgap)
        draw_box(ax, dx, 0.28, dw, 1.18, "", fc="#FFFFFF", ec=dec, lw=1.0, rounding=0.06, zorder=4)
        ax.text(dx + dw / 2.0, 1.30, dhead, ha="center", va="center", fontsize=7.9, fontweight=600, color=dec, zorder=5)
        ax.text(dx + dw / 2.0, 0.44, dsub, ha="center", va="center", fontsize=7.55, fontweight=600, color=PALETTE["muted"], zorder=5)

        # Mini visual glyph per defense (y = 0.62 .. 1.12)
        if i == 0:
            # MoLoRA: frozen grey backbone + separate Audio LoRA branch
            ax.add_patch(Rectangle((dx + 0.16, 0.72), 0.76, 0.34, facecolor=TINTS["slate"], edgecolor=PALETTE["slate"], lw=0.9, zorder=5))
            ax.text(dx + 0.54, 0.89, "主干冻结", ha="center", va="center", fontsize=6.9, color=PALETTE["slate"], fontweight=600, zorder=6)
            ax.add_patch(Rectangle((dx + 1.10, 0.72), 0.72, 0.34, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.0, zorder=5))
            ax.text(dx + 1.46, 0.89, "+ 音LoRA", ha="center", va="center", fontsize=6.9, color=PALETTE["blue"], fontweight=600, zorder=6)
        elif i == 1:
            # 50/50 split horizontal replay bar
            ax.add_patch(Rectangle((dx + 0.16, 0.74), 0.83, 0.30, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.7, zorder=5))
            ax.add_patch(Rectangle((dx + 0.99, 0.74), 0.83, 0.30, facecolor=PALETTE["teal"], edgecolor="#FFFFFF", lw=0.7, zorder=5))
            ax.text(dx + 0.575, 0.89, "50% 文", ha="center", va="center", fontsize=7.0, color="#FFFFFF", fontweight=600, zorder=6)
            ax.text(dx + 1.405, 0.89, "50% 音", ha="center", va="center", fontsize=7.0, color="#FFFFFF", fontweight=600, zorder=6)
        elif i == 2:
            # Thinker | stop-grad wall | Talker
            ax.add_patch(Rectangle((dx + 0.14, 0.74), 0.68, 0.30, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=0.9, zorder=5))
            ax.text(dx + 0.48, 0.89, "Thinker", ha="center", va="center", fontsize=6.8, color=PALETTE["blue"], fontweight=600, zorder=6)
            ax.plot([dx + 0.99, dx + 0.99], [0.68, 1.10], color=PALETTE["rust"], lw=1.8, ls="--", zorder=6)
            ax.add_patch(Rectangle((dx + 1.16, 0.74), 0.68, 0.30, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=0.9, zorder=5))
            ax.text(dx + 1.50, 0.89, "Talker", ha="center", va="center", fontsize=6.8, color=PALETTE["ochre"], fontweight=600, zorder=6)
        elif i == 3:
            # DeSTA self-distillation loop: Base -> Self-gen -> Align
            ax.add_patch(Rectangle((dx + 0.18, 0.74), 0.64, 0.30, facecolor=TINTS["plum"], edgecolor=PALETTE["plum"], lw=0.9, zorder=5))
            ax.text(dx + 0.50, 0.89, "基座", ha="center", va="center", fontsize=7.0, color=PALETTE["plum"], fontweight=600, zorder=6)
            draw_arrow(ax, (dx + 0.84, 0.89), (dx + 1.14, 0.89), color=PALETTE["plum"], lw=1.35, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
            ax.add_patch(Rectangle((dx + 1.16, 0.74), 0.66, 0.30, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.9, zorder=5))
            ax.text(dx + 1.49, 0.89, "自蒸馏", ha="center", va="center", fontsize=7.0, color=PALETTE["teal"], fontweight=600, zorder=6)
        else:
            # Activation scaling: tall full bar vs scaled-down bar
            ax.add_patch(Rectangle((dx + 0.36, 0.66), 0.36, 0.44, facecolor=PALETTE["rust"], alpha=0.40, edgecolor=PALETTE["rust"], lw=0.8, zorder=5))
            ax.text(dx + 0.54, 0.88, "1.0", ha="center", va="center", fontsize=6.9, color=PALETTE["rust"], fontweight=600, zorder=6)
            draw_arrow(ax, (dx + 0.78, 0.88), (dx + 1.12, 0.80), color=PALETTE["rust"], lw=1.35, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
            ax.add_patch(Rectangle((dx + 1.18, 0.66), 0.42, 0.24, facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"], lw=0.9, zorder=5))
            ax.text(dx + 1.39, 0.78, "↓α/r", ha="center", va="center", fontsize=6.9, color="#FFFFFF", fontweight=600, zorder=6)

    return save_concept_png(fig, FIG_DIR / "fig166_concept_multistream_sft_mask_antiforget.png")


# ---------------------------------------------------------------------------
# fig167: Ch 17 §17.3.2 (Eq. 17-16) — AR vs Full Diffusion vs Block-Diffusion Masks
# ---------------------------------------------------------------------------

def make_fig167_concept_block_diffusion_kv_masks() -> Path:
    fig, ax = setup_canvas(
        (11.2, 5.75), (0, 11.2), (0, 5.75),
        "自回归 AR、全序列离散扩散与块扩散：8×8 注意力掩码与流式延迟对比",
        title_fs=11.0,
    )

    pw, pgap = 3.48, 0.20
    pxs = [0.18, 0.18 + pw + pgap, 0.18 + 2 * (pw + pgap)]

    panels = [
        ("(a) 自回归 AR", PALETTE["blue"], "ar"),
        ("(b) 全序列离散扩散 (DIFFA-2)", PALETTE["rust"], "full"),
        ("(c) 块扩散 Block-Diffusion", PALETTE["teal"], "block"),
    ]

    for p_idx, (ptitle, pec, mode) in enumerate(panels):
        px = pxs[p_idx]
        draw_header_card(ax, px, 0.80, pw, 4.74, ptitle, ec=pec, fc=PALETTE["bg"], header_h=0.40, title_fs=8.5)

        # Draw crisp 8x8 attention mask grid centered in upper half of card
        cell = 0.255
        grid_s = 8 * cell  # 2.04 in
        gx0 = px + (pw - grid_s) / 2.0 + 0.10
        gy0 = 2.74

        ax.text(gx0 - 0.14, gy0 + grid_s / 2.0, "Query $i$", ha="right", va="center",
                rotation=90, fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=5)
        ax.text(gx0 + grid_s / 2.0, gy0 + grid_s + 0.08, "Key $j$ (8×8 示意；算力按 $L=128$)", ha="center", va="bottom",
                fontsize=7.7, color=PALETTE["slate"], fontweight=600, zorder=5)

        for r in range(8):
            ry = gy0 + (7 - r) * cell
            for c in range(8):
                cx = gx0 + c * cell
                if mode == "ar":
                    if c < r:
                        cfc, cec = TINTS["blue"], PALETTE["blue"]
                    elif c == r:
                        cfc, cec = "#4A80B3", PALETTE["blue"]
                    else:
                        cfc, cec = "#EDEAE3", "#D6D1C7"
                elif mode == "full":
                    cfc, cec = "#F2CEC4" if c != r else "#D4755C", PALETTE["rust"]
                else:
                    br, bc = r // 2, c // 2
                    if br == bc:
                        # Intra-block bidirectional parallel unmasking!
                        cfc, cec = "#F5DDA8" if c != r else "#D9A441", PALETTE["ochre"]
                    elif bc < br:
                        # Causal KV cache to frozen history blocks!
                        cfc, cec = "#BFE0D7", PALETTE["teal"]
                    else:
                        # Future blocks masked (-inf)
                        cfc, cec = "#EDEAE3", "#D6D1C7"
                ax.add_patch(Rectangle((cx, ry), cell * 0.92, cell * 0.92,
                                       facecolor=cfc, edgecolor=cec, lw=0.65, zorder=4))

        # Bold 2x2 diagonal block borders for Block-Diffusion
        if mode == "block":
            for b in range(4):
                bx = gx0 + b * 2 * cell - 0.015
                by = gy0 + (6 - 2 * b) * cell - 0.015
                ax.add_patch(Rectangle((bx, by), 2 * cell, 2 * cell,
                                       facecolor="none", edgecolor=PALETTE["ochre"], lw=1.7, zorder=6))

        # KV cache & Streaming Latency sub-card below grid
        bx_in = px + 0.14
        bw_in = pw - 0.28
        draw_box(ax, bx_in, 0.94, bw_in, 1.62, "", fc="#FFFFFF", ec=pec, lw=0.95, rounding=0.06, zorder=3)

        if mode == "ar":
            draw_box(ax, bx_in + 0.10, 2.12, bw_in - 0.20, 0.34, "KV 复用：100% 缓存历史",
                     fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=8.0, text_color=PALETTE["blue"], fontweight=600, rounding=0.04, zorder=5)
            ax.text(px + pw / 2.0, 1.88, "1 tok/步（串行 L 步 · 12.5 Hz）", ha="center", va="center",
                    fontsize=7.85, color=PALETTE["ink"], fontweight=600, zorder=5)
            bar_x, bar_w = bx_in + 0.14, bw_in - 0.28
            ax.add_patch(Rectangle((bar_x, 1.38), bar_w, 0.26, facecolor=TINTS["slate"], edgecolor=PALETTE["line"], lw=0.75, zorder=4))
            ax.add_patch(Rectangle((bar_x, 1.38), 0.14, 0.26, facecolor=PALETTE["blue"], edgecolor="none", zorder=5))
            ax.text(bar_x + 0.22, 1.51, "最小可播粒度：80 ms（逐帧）", ha="left", va="center", fontsize=7.6, color=PALETTE["blue"], fontweight=600, zorder=6)
            ax.text(px + pw / 2.0, 1.12, "GPU 首播耗时 TTFA：单步极低 · 串行受限", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], fontweight=600, zorder=5)
        elif mode == "full":
            draw_box(ax, bx_in + 0.10, 2.12, bw_in - 0.20, 0.34, "KV 复用：0%（每步全重算）",
                     fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=8.0, text_color=PALETTE["rust"], fontweight=600, rounding=0.04, zorder=5)
            ax.text(px + pw / 2.0, 1.88, "$L=128$ 算力：819,200 对 ($S=32$)", ha="center", va="center",
                    fontsize=7.85, color=PALETTE["rust"], fontweight=600, zorder=5)
            bar_x, bar_w = bx_in + 0.14, bw_in - 0.28
            ax.add_patch(Rectangle((bar_x, 1.38), bar_w, 0.26, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.88, zorder=5))
            ax.text(bar_x + bar_w / 2.0, 1.51, "最小可播粒度：全句 10.24 s 音频", ha="center", va="center", fontsize=7.65, color="#FFFFFF", fontweight=600, zorder=6)
            ax.text(px + pw / 2.0, 1.12, "GPU 首播耗时 TTFA ≈ 455.7 ms（无流式）", ha="center", va="center", fontsize=7.55, color=PALETTE["rust"], fontweight=600, zorder=5)
        else:
            draw_box(ax, bx_in + 0.10, 2.12, bw_in - 0.20, 0.34, "KV 复用：冻结历史块缓存",
                     fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=8.0, text_color=PALETTE["teal"], fontweight=600, rounding=0.04, zorder=5)
            ax.text(px + pw / 2.0, 1.88, "$L=128$ 算力：53,248 对 (降 15.38×!)", ha="center", va="center",
                    fontsize=7.85, color=PALETTE["teal"], fontweight=600, zorder=5)
            bar_x, bar_w = bx_in + 0.14, bw_in - 0.28
            ax.add_patch(Rectangle((bar_x, 1.38), bar_w, 0.26, facecolor=TINTS["slate"], edgecolor=PALETTE["line"], lw=0.75, zorder=4))
            ax.add_patch(Rectangle((bar_x, 1.38), bar_w * 0.16, 0.26, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))
            ax.text(bar_x + bar_w * 0.16 + 0.10, 1.51, "最小可播粒度：首块 1.28 s", ha="left", va="center", fontsize=7.65, color=PALETTE["teal"], fontweight=600, zorder=6)
            ax.text(px + pw / 2.0, 1.12, "GPU 首播耗时 TTFA = 17.2 ms（快 26.5×）", ha="center", va="center", fontsize=7.55, color=PALETTE["teal"], fontweight=600, zorder=5)

    # Bottom unified legend & Eq. 16-16 degenerate-limit bar
    draw_box(ax, 0.18, 0.14, 10.84, 0.48, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, rounding=0.06, zorder=4)
    swatches = [
        (0.36, "#BFE0D7", PALETTE["teal"], "因果历史 KV 缓存"),
        (2.38, "#F5DDA8", PALETTE["ochre"], "块内双向并行 ($B_{\\mathrm{blk}}=16$)"),
        (4.92, "#F2CEC4", PALETTE["rust"], "全句双向 (无 KV)"),
        (6.88, "#EDEAE3", "#B9B2A6", "未来屏蔽 ($-\\infty$)"),
    ]
    for sx, sfc, sec, slbl in swatches:
        ax.add_patch(Rectangle((sx, 0.29), 0.20, 0.18, facecolor=sfc, edgecolor=sec, lw=0.9, zorder=5))
        ax.text(sx + 0.26, 0.38, slbl, ha="left", va="center", fontsize=7.8, color=PALETTE["ink"], fontweight=600, zorder=5)
    ax.text(10.86, 0.38, "退化极限：B=1→AR · B=L→全扩散", ha="right", va="center",
            fontsize=7.9, color=PALETTE["blue"], fontweight=600, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig167_concept_block_diffusion_kv_masks.png")


GENERATORS = [
    make_fig143_concept_quickstart_tracks_map,
    make_fig144_concept_ctc_trellis_collapse,
    make_fig145_concept_conv1d_causal_padding,
    make_fig146_concept_interleaved_ar_strip,
    make_fig147_concept_masked_otcfm_sway_cfg,
    make_fig148_concept_packing_block_diag_mask,
    make_fig149_concept_webrtc_udp_vs_tcp_hol,
    make_fig150_concept_aec_loop_vap_heatmap,
    make_fig151_concept_grpo_vs_gspo_moe_routing,
    make_fig152_concept_hybrid_deltanet_kv_budget,
    make_fig153_concept_binaural_itd_ild_cone,
    make_fig154_concept_psychoacoustic_masking_tdcf,
    make_fig165_concept_quickstart_lab_pipeline,
    make_fig166_concept_multistream_sft_mask_antiforget,
    make_fig167_concept_block_diffusion_kv_masks,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total concept Part-5 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
