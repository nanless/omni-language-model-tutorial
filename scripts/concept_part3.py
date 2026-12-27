#!/usr/bin/env python3
"""Deterministic concept & visual-proof diagrams generator (Part 3: fig116 .. fig129).

Generates all 14 Phase-3 concept/visual-proof diagrams for Chapters 9–13 with
256-color adaptive palette quantization and embedded SHA-256 provenance chunks.
Self-contained: imports only standard libraries, numpy, matplotlib, and Pillow.

Usage (from repository root):
    .venv/bin/python scripts/concept_part3.py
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
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "figures"
SCRIPT_REL = "scripts/concept_part3.py"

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
    fontsize: float = 8.2,
    text_color: str = "#1C1E21",
    rounding: float = 0.08,
    ha: str = "center",
    va: str = "center",
    linestyle: str = "-",
    ls: str | None = None,
    zorder: int = 3,
    pad_x: float = 0.14,
    pad_y: float = 0.12,
    linespacing: float = 1.30,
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
        tx = x + w / 2.0 if ha == "center" else x + pad_x
        ty = y + h / 2.0 if va == "center" else y + h - pad_y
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


def draw_diamond(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#FAF3E4",
    ec: str = "#B88428",
    lw: float = 1.3,
    fontsize: float = 8.0,
    text_color: str = "#1C1E21",
    zorder: int = 4,
    fontweight: str | int = 600,
) -> Polygon:
    pts = [
        (cx, cy + h / 2.0),
        (cx + w / 2.0, cy),
        (cx, cy - h / 2.0),
        (cx - w / 2.0, cy),
    ]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    if text:
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color,
            zorder=zorder + 1,
            linespacing=1.24,
            fontweight=fontweight,
        )
    return poly


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#4E5968",
    lw: float = 1.35,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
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


def draw_check_icon(
    ax: plt.Axes,
    cx: float,
    cy: float,
    *,
    r: float = 0.10,
    circle_fc: str = "#237263",
    circle_ec: str | None = None,
    mark_color: str = "#FFFFFF",
    lw: float = 1.45,
    zorder: int = 7,
) -> None:
    ax.add_patch(
        Circle((cx, cy), r, facecolor=circle_fc, edgecolor=circle_ec or circle_fc, lw=0.8, zorder=zorder)
    )
    ax.plot(
        [cx - 0.50 * r, cx - 0.12 * r, cx + 0.52 * r],
        [cy + 0.02 * r, cy - 0.38 * r, cy + 0.42 * r],
        color=mark_color,
        lw=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 1,
    )


def setup_canvas(
    figsize: tuple[float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=11.4, fontweight=600, color=PALETTE["ink"], pad=10)
    return fig, ax


# ---------------------------------------------------------------------------
# Chapter 11 Concept Diagrams: fig116 .. fig118
# ---------------------------------------------------------------------------

def make_fig116_concept_l0_l3_duplex_levels() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.8), (0, 12.8), (0, 6.8),
        "全双工 L0～L3 控制面下沉光谱与五态交互状态机（含 WAIT → LISTEN 回切）",
    )

    # Top panel (a): L0 -> L3 Control-Plane Descent
    draw_box(ax, 0.18, 3.68, 12.44, 2.94, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 6.40, "(a) 全双工 L0～L3 架构演化：控制面持续下沉入神经网络",
            ha="center", va="center", fontsize=9.2, fontweight=600, color=PALETTE["ink"])

    levels = [
        (0.36, "L0 外置级联", "VAD+规则在网外\n550–1200 ms · 丢韵律", TINTS["slate"], PALETTE["slate"]),
        (3.44, "L1 隐态边车", "读冻结 LLM 隐态 " + r"$h_t$" + "\n300–500 ms · Freeze-Omni", TINTS["blue"], PALETTE["blue"]),
        (6.52, "L2 双流同步", "U/S 锁步或 1 Hz TDM\nMoshi / MiniCPM / SALMONN-omni", TINTS["teal"], PALETTE["teal"]),
        (9.60, "L3 连续潜态", "共享双人连续潜空间\n截至 2026 尚无已发表系统", TINTS["plum"], PALETTE["plum"]),
    ]

    for idx, (lx, tag, desc, fc, ec) in enumerate(levels):
        draw_box(ax, lx, 4.24, 2.74, 1.94, "", fc=fc, ec=ec, lw=1.25, rounding=0.10)
        draw_box(ax, lx + 0.08, 5.76, 2.58, 0.34, tag, fc=ec, ec=ec, lw=0.8, fontsize=8.4,
                 text_color="#FFFFFF", rounding=0.06, fontweight=600)

        # Mini architectural schematic strip (y=5.06..5.62)
        draw_box(ax, lx + 0.10, 5.06, 2.54, 0.56, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, rounding=0.05, zorder=4)
        if idx == 0:
            for j, lbl in enumerate(["VAD", "ASR", "LLM", "TTS"]):
                bx = lx + 0.15 + j * 0.66
                draw_box(ax, bx, 5.18, 0.45, 0.32, lbl,
                         fc=TINTS["rust"] if j == 0 else TINTS["slate"],
                         ec=PALETTE["rust"] if j == 0 else PALETTE["slate"],
                         lw=0.75, fontsize=7.3, rounding=0.03, zorder=5)
                if j < 3:
                    draw_arrow(ax, (bx + 0.47, 5.34), (bx + 0.645, 5.34), color=PALETTE["slate"], lw=1.05,
                               style="-|>,head_length=2.8,head_width=2.0", zorder=6)
        elif idx == 1:
            draw_box(ax, lx + 0.18, 5.18, 1.08, 0.32, "冻 LLM", fc=TINTS["slate"], ec=PALETTE["slate"],
                     lw=0.8, fontsize=7.6, rounding=0.03, zorder=5)
            draw_box(ax, lx + 1.56, 5.18, 0.98, 0.32, "Sidecar", fc=TINTS["blue"], ec=PALETTE["blue"],
                     lw=0.9, fontsize=7.6, text_color=PALETTE["blue"], rounding=0.03, zorder=5)
            draw_arrow(ax, (lx + 1.28, 5.34), (lx + 1.54, 5.34), color=PALETTE["blue"], lw=1.1,
                       style="-|>,head_length=3.4,head_width=2.2", zorder=6)
            ax.text(lx + 1.41, 5.51, r"$h_t$", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=6)
        elif idx == 2:
            ax.text(lx + 0.18, 5.45, "U", ha="left", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"], zorder=6)
            ax.text(lx + 0.18, 5.22, "S", ha="left", va="center", fontsize=7.5, fontweight=600, color=PALETTE["teal"], zorder=6)
            for j in range(5):
                tx = lx + 0.44 + j * 0.42
                ax.add_patch(Rectangle((tx, 5.38), 0.34, 0.15, fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.75, zorder=5))
                ax.add_patch(Rectangle((tx, 5.15), 0.34, 0.15, fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.75, zorder=5))
        else:
            xs_w = np.linspace(lx + 0.20, lx + 2.54, 64)
            y_u = 5.34 + 0.13 * np.sin(5.2 * (xs_w - lx))
            y_s = 5.34 + 0.13 * np.cos(5.2 * (xs_w - lx) - 0.5)
            ax.fill_between(xs_w, np.minimum(y_u, y_s), np.maximum(y_u, y_s), color=TINTS["plum"], alpha=0.85, zorder=4)
            ax.plot(xs_w, y_u, color=PALETTE["blue"], lw=1.3, zorder=5)
            ax.plot(xs_w, y_s, color=PALETTE["plum"], lw=1.3, zorder=5)

        ax.text(lx + 1.37, 4.64, desc, ha="center", va="center", fontsize=7.8, color=PALETTE["ink"], linespacing=1.34)
        if idx < 3:
            draw_arrow(ax, (lx + 2.78, 5.20), (levels[idx + 1][0] - 0.04, 5.20), color=PALETTE["slate"], lw=1.55)

    draw_arrow(ax, (0.56, 3.94), (12.24, 3.94), color=PALETTE["rust"], lw=1.6, style="<|-|>,head_length=6,head_width=3.6")
    ax.text(2.40, 3.80, "← 工程透明 · 护栏易接", ha="center", va="center", fontsize=7.8, color=PALETTE["slate"])
    ax.text(6.40, 4.08, "控制面下沉方向", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"])
    ax.text(10.35, 3.80, "低延迟 · 原生韵律交叠 →", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"])

    # Bottom panel (b): 5-State Interaction FSM with explicit WAIT -> LISTEN & numbered walkthrough
    draw_box(ax, 0.18, 0.18, 12.44, 3.28, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 3.24, "(b) 五态交互状态机（按 ①→②→③→④ 追踪犹豫停顿与双讲仲裁）",
            ha="center", va="center", fontsize=9.2, fontweight=600, color=PALETTE["ink"])

    # State nodes
    draw_box(ax, 0.34, 1.38, 1.50, 0.86, "IDLE\n静默待机", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.35, fontsize=8.3, fontweight=600)
    draw_box(ax, 3.04, 1.38, 1.72, 0.86, "LISTEN\n专注倾听", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, fontsize=8.3, fontweight=600)
    draw_box(ax, 5.96, 1.62, 1.80, 0.80, "WAIT\n犹豫缓冲", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35, fontsize=8.3, fontweight=600)
    draw_box(ax, 8.92, 1.38, 1.78, 0.86, "SPEAK\n系统发声", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, fontsize=8.3, fontweight=600)
    draw_box(ax, 5.96, 0.34, 1.80, 0.80, "DUAL\n双讲仲裁", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.40, fontsize=8.3, fontweight=600)

    # Compact 2-card right rule column (<= 2 lines per box!)
    draw_box(ax, 10.90, 0.36, 1.56, 2.38, "", fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, rounding=0.08)
    draw_box(ax, 10.98, 2.34, 1.40, 0.32, "关键门控", fc=PALETTE["slate"], ec=PALETTE["slate"],
             lw=0.7, fontsize=7.8, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    draw_box(ax, 10.98, 1.40, 1.40, 0.80, "句中犹豫\n停在 WAIT", fc=TINTS["ochre"], ec=PALETTE["ochre"],
             lw=0.95, fontsize=7.6, fontweight=600, rounding=0.05)
    draw_box(ax, 10.98, 0.46, 1.40, 0.80, "强插 ≥2 帧\n真打断回滚", fc=TINTS["rust"], ec=PALETTE["rust"],
             lw=0.95, fontsize=7.6, fontweight=600, rounding=0.05)

    # IDLE <-> LISTEN
    draw_arrow(ax, (1.88, 1.94), (3.00, 1.94), color=PALETTE["blue"], lw=1.45)
    ax.text(2.38, 2.13, "① VAD 起音", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], fontweight=600)
    draw_arrow(ax, (3.00, 1.62), (1.88, 1.62), color=PALETTE["slate"], lw=1.2, ls="--")
    ax.text(2.44, 1.32, "静音超时\n(扩展预留)", ha="center", va="center", fontsize=7.3, color=PALETTE["slate"], linespacing=1.18)

    # LISTEN -> WAIT (upper arrow) and WAIT -> LISTEN (lower return arrow, explicitly fixed!)
    draw_arrow(ax, (4.80, 2.02), (5.92, 2.16), color=PALETTE["ochre"], lw=1.45)
    ax.text(5.36, 2.30, "② 短停顿", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], fontweight=600)
    draw_arrow(ax, (5.92, 1.82), (4.80, 1.68), color=PALETTE["blue"], lw=1.45, ls="--")
    ax.text(5.36, 1.48, "WAIT→LISTEN\n用户续说", ha="center", va="center", fontsize=7.4, color=PALETTE["blue"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.10", fc=PALETTE["bg"], ec="none"), zorder=6)

    # WAIT -> SPEAK
    draw_arrow(ax, (7.80, 2.04), (8.88, 1.92), color=PALETTE["teal"], lw=1.45)
    ax.text(8.34, 2.19, "③ EOT 闭合", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600)

    # SPEAK -> IDLE top bypass rail
    ax.plot([9.81, 9.81, 1.09], [2.26, 2.86, 2.86], color=PALETTE["slate"], lw=1.25, ls="--", zorder=4)
    draw_arrow(ax, (1.09, 2.86), (1.09, 2.26), color=PALETTE["slate"], lw=1.25, ls="--", zorder=4)
    ax.text(5.50, 2.86, "播报完毕 → 自然收声 IDLE", ha="center", va="center", fontsize=7.7, color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.16", fc=PALETTE["bg"], ec="none"), zorder=6)

    # SPEAK -> DUAL
    draw_arrow(ax, (8.88, 1.50), (7.80, 0.94), color=PALETTE["rust"], lw=1.45)
    ax.text(8.14, 1.42, "④ 用户插话", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600)

    # DUAL -> SPEAK (backchannel hold)
    draw_arrow(ax, (7.80, 0.56), (9.50, 1.34), color=PALETTE["teal"], lw=1.35, rad=-0.22)
    ax.text(9.45, 0.56, "回馈「嗯」→ 续说", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600)

    # DUAL -> LISTEN (true barge-in)
    draw_arrow(ax, (5.92, 0.70), (4.10, 1.34), color=PALETTE["rust"], lw=1.5)
    ax.text(4.36, 0.58, "真打断：清缓冲回滚", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600)

    return save_concept_png(fig, FIG_DIR / "fig116_concept_l0_l3_duplex_levels.png")


def make_fig117_concept_moshi_minicpm_tdm() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.0), (0, 12.8), (0, 6.0),
        "Moshi 12.5 Hz 同步双流 RQ-Transformer vs. MiniCPM-o 4.5 1 Hz 主动时分复用 (TDM)",
    )

    # Left panel (a): Moshi 12.5 Hz
    draw_box(ax, 0.18, 0.20, 6.10, 5.54, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.24, 5.78, 0.38, "(a) Moshi / PersonaPlex：12.5 Hz (80 ms) 高频锁步",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.6, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    ax.text(0.42, 4.98, r"同步时钟 $t$（$\Delta t = 80\ \mathrm{ms}$ / 帧）",
            ha="left", va="center", fontsize=7.9, color=PALETTE["ink"])

    t_xs = [1.62, 2.52, 3.42, 4.32, 5.22]
    for i, tx in enumerate(t_xs):
        ax.add_patch(Rectangle((tx - 0.04, 2.48), 0.82, 2.34, facecolor="#FFFFFF", edgecolor=PALETTE["line"],
                               lw=0.6, ls=":", alpha=0.8, zorder=2))
        ax.text(tx + 0.37, 4.70, rf"$t={i+1}$", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
        draw_box(ax, tx, 4.14, 0.74, 0.42, rf"$U_{i+1}$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=8.0, rounding=0.05)
        txt_lbl = ["<PAD>", "好", "的", "<PAD>", "我"][i]
        draw_box(ax, tx, 3.46, 0.74, 0.42, txt_lbl, fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95,
                 fontsize=7.4 if txt_lbl == "<PAD>" else 7.8, rounding=0.05)
        draw_box(ax, tx, 2.54, 0.74, 0.42, rf"$S_{i+1}$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=8.0, rounding=0.05)

    # Clean diagonal 1-step offset arrow in wide vertical corridor (y=2.98..3.44), label placed cleanly to the RIGHT!
    draw_arrow(ax, (2.94, 3.43), (3.70, 3.00), color=PALETTE["rust"], lw=1.5,
               style="-|>,head_length=4.5,head_width=2.8", zorder=6)
    ax.text(4.56, 3.21, "← 延迟 1 步对齐", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.75), zorder=8)

    ax.text(0.36, 4.35, "用户音频\n8-RVQ", ha="left", va="center", fontsize=7.8, color=PALETTE["blue"], fontweight=600)
    ax.text(0.36, 3.67, "内心独白\n文本流", ha="left", va="center", fontsize=7.8, color=PALETTE["ochre"], fontweight=600)
    ax.text(0.36, 2.75, "系统音频\n8-RVQ", ha="left", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600)

    draw_box(ax, 0.40, 1.38, 2.50, 0.86, "7B Temporal 主干\n跨步聚合双流上下文\n" + r"输出步隐态 $h_t$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.15, fontsize=7.8)
    draw_box(ax, 3.56, 1.38, 2.52, 0.86, "6L Depth 解码器\n同帧展开 1+8 码本\n理论延迟仅 160 ms",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.8)
    draw_arrow(ax, (2.94, 1.81), (3.52, 1.81), color=PALETTE["ink"], lw=1.5)
    ax.text(3.23, 1.98, r"$h_t$", ha="center", va="center", fontsize=8.2, color=PALETTE["blue"], fontweight=600)

    draw_box(ax, 0.40, 0.36, 5.68, 0.84,
             "强项：80–160 ms 极速打断；PersonaPlex 钉住音色 KV\n"
             "代价：纯音频向，接入高频视觉帧上下文膨胀快",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.6, ha="left", pad_x=0.14)

    # Right panel (b): MiniCPM-o 4.5 1 Hz TDM
    draw_box(ax, 6.52, 0.20, 6.10, 5.54, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 6.68, 5.24, 5.78, 0.38, "(b) MiniCPM-o 4.5 (9B 端侧)：1 Hz 主动 TDM",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.6, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    ax.text(6.74, 4.98, "单主干按 1.0 s 宏周期轮转「看+听 → 决策 → 说/静音」",
            ha="left", va="center", fontsize=7.9, color=PALETTE["ink"])

    # Two 1-second macro cycles with clean internal spacing and arrows
    draw_box(ax, 6.72, 3.44, 2.66, 1.32, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.08)
    ax.text(8.05, 4.58, r"周期 $k$（0.0–1.0 s）", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["blue"])
    draw_box(ax, 6.80, 3.58, 0.68, 0.80, "视觉\n1 fps\nSigLIP2", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.3)
    draw_box(ax, 7.71, 3.58, 0.68, 0.80, "音频\n1 s 块\nWhisper", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.3)
    draw_box(ax, 8.62, 3.58, 0.68, 0.80, "决策\n<listen>\n或开口", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.2)
    draw_arrow(ax, (7.50, 3.98), (7.69, 3.98), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=3.0,head_width=2.0", zorder=6)
    draw_arrow(ax, (8.41, 3.98), (8.60, 3.98), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=3.0,head_width=2.0", zorder=6)

    draw_box(ax, 9.80, 3.44, 2.66, 1.32, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.08)
    ax.text(11.13, 4.58, r"周期 $k+1$（1.0–2.0 s）", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 9.88, 3.58, 0.68, 0.80, "视觉\n状态变化", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.3)
    draw_box(ax, 10.79, 3.58, 0.68, 0.80, "音频\n监听打断", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.3)
    draw_box(ax, 11.70, 3.58, 0.68, 0.80, "输出\n1 s 语音", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.3)
    draw_arrow(ax, (10.58, 3.98), (10.77, 3.98), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=3.0,head_width=2.0", zorder=6)
    draw_arrow(ax, (11.49, 3.98), (11.68, 3.98), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=3.0,head_width=2.0", zorder=6)

    draw_arrow(ax, (9.42, 4.10), (9.76, 4.10), color=PALETTE["ink"], lw=1.55)

    draw_box(ax, 6.72, 1.98, 2.66, 1.00, "9B 全模态统一主干\n单一 KV 融合视/听/文\n支持主动开口提醒",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.8)
    draw_box(ax, 9.80, 1.98, 2.66, 1.00, "解耦轻量流式 TTS 头\n消费主干切片异步发声\n端侧显存 < 12 GiB",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=7.8)
    draw_arrow(ax, (9.42, 2.48), (9.76, 2.48), color=PALETTE["rust"], lw=1.5)
    draw_arrow(ax, (8.05, 3.40), (8.05, 3.02), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (11.13, 3.40), (11.13, 3.02), color=PALETTE["rust"], lw=1.4)

    draw_box(ax, 6.72, 0.36, 5.74, 1.32,
             "L2 权衡：\n"
             "• 12.5 Hz (Moshi)：80 ms 极速打断，适合电话\n"
             "• 1 Hz TDM (MiniCPM-o)：9B <12 GiB 端侧视听",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.7, ha="left", pad_x=0.14)

    return save_concept_png(fig, FIG_DIR / "fig117_concept_moshi_minicpm_tdm.png")


def make_fig118_concept_backchannel_vs_bargein() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.8), (0, 12.8), (0, 5.8),
        "声学+语义联合判别：DUAL 回馈词保流 (Backchannel) vs. 真实抢话退让 (Barge-In)",
    )

    # Left column: Incoming mic during SPEAK (widened for crisp EN padding)
    draw_box(ax, 0.18, 0.24, 2.74, 5.30, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.30, 5.04, 2.50, 0.38, "SPEAK 状态上行麦", fc=PALETTE["blue"], ec=PALETTE["blue"],
             lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    xs = np.linspace(0.38, 2.72, 90)
    ys_bc = 4.18 + 0.20 * np.sin(26 * xs) * np.exp(-14.0 * (xs - 1.34) ** 2)
    ax.plot([0.38, 2.72], [4.18, 4.18], color=PALETTE["line"], lw=0.75, zorder=3)
    ax.plot(xs, ys_bc, color=PALETTE["teal"], lw=1.4, zorder=5)
    ax.text(1.55, 4.60, "短促附和：「嗯」(<350 ms)", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600)

    ys_bi = 2.92 + 0.26 * np.sin(22 * xs) * (1.0 / (1.0 + np.exp(-14.0 * (xs - 0.80)))) * (1.0 / (1.0 + np.exp(10.0 * (xs - 2.42))))
    ax.plot([0.38, 2.72], [2.92, 2.92], color=PALETTE["line"], lw=0.75, zorder=3)
    ax.plot(xs, ys_bi, color=PALETTE["rust"], lw=1.4, zorder=5)
    ax.text(1.55, 3.38, "持续抢话：「等等换一班」", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600)

    draw_box(ax, 0.34, 0.44, 2.42, 1.82,
             "纯能量 VAD 失明陷阱\n仅凭人声能量无法区分\n礼貌附和与真实打断！\n须融合时长、基频与语义",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.6, linespacing=1.42)

    # Center column: Old VAD (trimmed compact height) vs Modern Semantic EOT classifier
    draw_box(ax, 3.24, 4.38, 3.66, 1.16,
             "传统纯声学 VAD（Silero / TEN）\n• 听见「嗯」误判抢话 → 尴尬消音\n• 句中思考停顿 → 提前抢答截断",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.8, ha="left", pad_x=0.14)
    draw_arrow(ax, (2.96, 4.36), (3.20, 4.86), color=PALETTE["rust"], lw=1.4, ls="--")

    draw_box(ax, 3.24, 0.24, 3.66, 3.88, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 3.38, 3.64, 3.38, 0.36, "现代联合判别（Smart-Turn / L1–L2）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 3.38, 2.34, 1.62, 1.08, "声学韵律线索\n• 时长 (<350 ms)\n" + r"• 基频 $f_0$ 与能量",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.6)
    draw_box(ax, 5.14, 2.34, 1.62, 1.08, "语义语用线索\n• 附和 vs 新意图\n• 句尾 TRP 完整度",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6)
    draw_arrow(ax, (4.19, 2.30), (4.19, 1.82), color=PALETTE["blue"], lw=1.35)
    draw_arrow(ax, (5.95, 2.30), (5.95, 1.82), color=PALETTE["teal"], lw=1.35)
    draw_box(ax, 3.38, 0.56, 3.38, 1.20,
             r"实时输出打断置信度 $P_{\mathrm{barge}}$" + "\n进入 DUAL 双讲缓冲窗口仲裁",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=8.1, fontweight=600)
    draw_arrow(ax, (2.96, 2.30), (3.20, 2.30), color=PALETTE["blue"], lw=1.55)

    # Right column: Visual DUAL-state parallel timeline comparison (replaces prose wall!)
    # Branch A: Backchannel Hold (Top)
    draw_box(ax, 7.36, 3.04, 5.26, 2.50, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 7.50, 5.06, 4.98, 0.36, r"分支 A：回馈词 Backchannel（$P_{\mathrm{barge}} < \tau$ → DUAL 保持续说）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Mini timeline box A
    draw_box(ax, 7.52, 3.74, 4.94, 1.22, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, rounding=0.06)
    # Shaded DUAL band
    ax.add_patch(Rectangle((9.18, 3.84), 1.02, 1.02, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=0.85, ls="--", alpha=0.8, zorder=4))
    ax.text(9.69, 4.78, "DUAL 保流", ha="center", va="center", fontsize=7.4, fontweight=600, color=PALETTE["ochre"], zorder=6)

    tx_a = np.linspace(8.26, 12.28, 140)
    ax.text(7.60, 4.48, "用户", ha="left", va="center", fontsize=7.6, color=PALETTE["blue"], fontweight=600)
    ax.plot([8.26, 12.28], [4.48, 4.48], color=PALETTE["line"], lw=0.7, zorder=4)
    yu_a = 4.48 + 0.14 * np.sin(38 * tx_a) * np.exp(-26.0 * (tx_a - 9.66) ** 2)
    ax.plot(tx_a, yu_a, color=PALETTE["blue"], lw=1.3, zorder=6)
    ax.text(9.66, 4.26, "「嗯」", ha="center", va="center", fontsize=7.4, color=PALETTE["blue"], zorder=6)

    ax.text(7.60, 3.98, "系统", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600)
    ys_a = 3.98 + 0.13 * np.sin(28 * tx_a) * (0.55 + 0.45 * np.sin(3.0 * tx_a) ** 2)
    ax.plot(tx_a, ys_a, color=PALETTE["teal"], lw=1.45, zorder=6)
    ax.text(11.18, 4.24, "连续播报不断流", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6)
    draw_check_icon(ax, 12.06, 4.24, r=0.10, circle_fc=PALETTE["teal"], lw=1.35, zorder=7)

    ax.text(9.99, 3.38, "动作：不清空 TTS 缓冲，记入「已听懂」顺滑说完（恢复率 93%）",
            ha="center", va="center", fontsize=7.7, color=PALETTE["ink"])

    # Branch B: True Barge-In Yield (Bottom)
    draw_box(ax, 7.36, 0.24, 5.26, 2.52, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, rounding=0.10)
    draw_box(ax, 7.50, 2.28, 4.98, 0.36, r"分支 B：真实抢话 Barge-In（$P_{\mathrm{barge}} \geq \tau$ → 退让回滚）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 7.52, 0.96, 4.94, 1.22, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, rounding=0.06)
    cut_x = 9.88
    ax.plot([cut_x, cut_x], [1.04, 2.10], color=PALETTE["rust"], lw=1.8, ls="--", zorder=7)
    ax.text(cut_x, 2.02, "CLEAR <100 ms", ha="center", va="center", fontsize=7.4, fontweight=600, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.7), zorder=8)

    ax.text(7.60, 1.70, "用户", ha="left", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600)
    ax.plot([8.26, 12.28], [1.70, 1.70], color=PALETTE["line"], lw=0.7, zorder=4)
    yu_b = 1.70 + 0.14 * np.sin(30 * tx_a) * (1.0 / (1.0 + np.exp(-16.0 * (tx_a - 9.45))))
    ax.plot(tx_a, yu_b, color=PALETTE["rust"], lw=1.35, zorder=6)
    ax.text(11.18, 1.94, "「等等，换一班」", ha="center", va="center", fontsize=7.4, color=PALETTE["rust"], fontweight=600, zorder=6)

    ax.text(7.60, 1.20, "系统", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600)
    tx_b1 = tx_a[tx_a <= cut_x]
    tx_b2 = tx_a[tx_a > cut_x]
    ax.plot(tx_b1, 1.20 + 0.13 * np.sin(28 * tx_b1), color=PALETTE["teal"], lw=1.45, zorder=6)
    ax.plot(tx_b2, np.full_like(tx_b2, 1.20), color=PALETTE["line"], lw=1.1, ls="--", zorder=5)
    ax.text(11.14, 1.26, "立即消音 → LISTEN", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92), zorder=7)

    ax.text(9.99, 0.58, "动作：掐断播音队列 + 按已播毫秒回滚 + 任务升代",
            ha="center", va="center", fontsize=7.7, color=PALETTE["ink"])

    draw_arrow(ax, (6.90, 2.40), (7.32, 4.18), color=PALETTE["teal"], lw=1.6)
    draw_arrow(ax, (6.90, 1.48), (7.32, 1.48), color=PALETTE["rust"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig118_concept_backchannel_vs_bargein.png")


# ---------------------------------------------------------------------------
# Chapter 12 Concept Diagrams: fig119 .. fig121
# ---------------------------------------------------------------------------

def make_fig119_concept_gander_dual_brain() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "Gander 小脑–大脑双系统异步架构与 TaskLedger 代际围栏（arXiv:2609.08977）",
    )

    # Left: Fast Cerebellum (compact, <=3 lines per card)
    draw_box(ax, 0.18, 1.18, 2.94, 4.74, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.30, 5.44, 2.70, 0.38, "小脑 Cerebellum（快环 1 s）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 0.32, 4.02, 2.66, 1.20, "实时视听全双工\n听看流 + 回馈词\n抢话 200 ms 退让",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.9)
    draw_box(ax, 0.32, 2.60, 2.66, 1.20, "口语即时承接\n“好的，马上帮您查”\n绝不阻塞前台主循环",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.9)
    draw_box(ax, 0.32, 1.36, 2.66, 1.02, "长任务异步外派\n改口即升代 " + r"$g_j \leftarrow g_j+1$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.9, fontweight=600)

    # Center STAR PANEL: TaskLedger + Enlarged Flight-Change Timeline
    draw_box(ax, 3.80, 1.18, 5.20, 4.74, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 3.94, 5.44, 4.92, 0.38, "TaskLedger 账本原语与代际围栏",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # 3 exact Gander primitives (task_resolve fixed to match Ch10 L119!)
    draw_box(ax, 3.96, 4.46, 1.54, 0.82, "task_start\n创建任务 j\n绑定代际 r",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.7)
    draw_box(ax, 5.63, 4.46, 1.54, 0.82, "task_send\n改口升代 " + r"$g_j+1$" + "\n或 fork 旁路",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.7)
    draw_box(ax, 7.30, 4.46, 1.54, 0.82, "task_resolve\n取消 / 权限审批\n或澄清回复",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=7.7)

    # Compact formula pill (matches Ch 10 Eq. 10-2!)
    draw_box(ax, 3.96, 3.74, 4.88, 0.56,
             r"围栏准入条件：$\sigma_j \neq \mathrm{cancelled}\ \wedge\ (b_{\mathrm{fork}}=1\ \vee\ r = g_j)$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, fontsize=7.9, fontweight=600)

    # Enlarged concrete timeline (Ch10 E10-11: Tuesday -> Wednesday flight change)
    draw_box(ax, 3.96, 1.36, 4.88, 2.22, "", fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, rounding=0.07)
    ax.text(6.40, 3.38, "端到端时序案例：用户中途改口航班（围栏拦截迟到旧回调）",
            ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["ink"])

    # Vertical generation fence
    fx = 6.18
    ax.plot([fx, fx], [1.74, 2.98], color=PALETTE["rust"], lw=1.6, ls="--", zorder=5)
    ax.text(fx, 3.08, r"② 改口周三：升代 $g_j: 1\to 2$", ha="center", va="center", fontsize=7.6, fontweight=600,
            color=PALETTE["rust"], bbox=dict(boxstyle="round,pad=0.12", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.8), zorder=7)

    # Track 1: task#1 (r=1) blocked
    draw_box(ax, 4.10, 2.42, 1.94, 0.42, r"① 查周二 ($r=1$)", fc=TINTS["blue"], ec=PALETTE["blue"],
             lw=0.95, fontsize=7.6, rounding=0.04, zorder=4)
    draw_arrow(ax, (6.06, 2.63), (7.38, 2.63), color=PALETTE["rust"], lw=1.35, ls="--",
               style="-|>,head_length=4.4,head_width=2.8", zorder=5)
    draw_box(ax, 7.42, 2.42, 1.28, 0.42, r"× $r<g_j$ 拦截", fc=TINTS["rust"], ec=PALETTE["rust"],
             lw=1.0, fontsize=7.6, text_color=PALETTE["rust"], fontweight=600, rounding=0.04, zorder=5)

    # Track 2: task#2 (r=2) accepted (Box 4 widened to w=1.10 for crisp EN fit)
    draw_box(ax, 6.26, 1.88, 1.28, 0.42, r"③ 查周三 ($r=2$)", fc=TINTS["teal"], ec=PALETTE["teal"],
             lw=0.95, fontsize=7.5, rounding=0.04, zorder=4)
    draw_box(ax, 7.62, 1.88, 1.10, 0.42, "④ 放行播报", fc=PALETTE["teal"], ec=PALETTE["teal"],
             lw=0.9, fontsize=7.5, text_color="#FFFFFF", fontweight=600, rounding=0.04, zorder=5)

    # Time axis
    draw_arrow(ax, (4.10, 1.68), (8.72, 1.68), color=PALETTE["slate"], lw=1.0,
               style="-|>,head_length=4.0,head_width=2.4", zorder=4)
    ax.text(4.16, 1.51, r"$t=0$ s", ha="left", va="center", fontsize=7.5, color=PALETTE["muted"])
    ax.text(fx, 1.51, r"$t=1.2$ s", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600)
    ax.text(8.17, 1.51, r"$t=2.0$ s", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"])

    # Right: Slow Cerebrum
    draw_box(ax, 9.68, 1.18, 2.94, 4.74, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.35, rounding=0.10)
    draw_box(ax, 9.80, 5.44, 2.70, 0.38, "大脑 Cerebrum（慢环异步）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 9.82, 3.96, 2.66, 1.26, "强推理与多步规划\n代码 / 深度检索\n耗时 2–15 s 不卡前台",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.9)
    draw_box(ax, 9.82, 2.54, 2.66, 1.20, "外部工具与企业 API\n航班库 / Cancel Token\nshare 主动回报进度",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.9)
    draw_box(ax, 9.82, 1.36, 2.66, 0.98, "记忆旁路 (<100 ms)\n呼叫预热 + 投机预取",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.8)

    # Connecting arrows in wide 0.68 gutters
    draw_arrow(ax, (3.16, 4.86), (3.76, 4.86), color=PALETTE["blue"], lw=1.55)
    ax.text(3.46, 5.06, "派发", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight=600)
    draw_arrow(ax, (9.04, 4.86), (9.64, 4.86), color=PALETTE["plum"], lw=1.55)
    ax.text(9.34, 5.06, "外派", ha="center", va="center", fontsize=7.5, color=PALETTE["plum"], fontweight=600)
    draw_arrow(ax, (9.64, 3.14), (9.04, 3.14), color=PALETTE["rust"], lw=1.55)
    ax.text(9.34, 3.36, r"回调 $r$", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600)
    draw_arrow(ax, (3.76, 3.14), (3.16, 3.14), color=PALETTE["teal"], lw=1.55)
    ax.text(3.46, 3.36, "放行", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600)

    # Bottom safety caveat banner
    draw_box(ax, 0.18, 0.18, 12.44, 0.80,
             "失效边界：代际围栏只能拦截过时播报，无法撤回已落库扣款/发信；不可逆写操作必加「权限确认 + 幂等键 + 补偿事务」",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=8.0, fontweight=600, text_color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig119_concept_gander_dual_brain.png")


def make_fig120_concept_bargein_rollback_state() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "打断后按已播时间戳 T_play 截断回滚（清除幻影 token）与 Chromium AEC 修复",
    )

    # Top panel (a): Barge-In T_play Rollback (FALSE 1-RTF FORMULA DELETED!)
    draw_box(ax, 0.18, 2.86, 12.44, 3.12, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.48, 12.12, 0.38,
             "(a) 快于实时预合成引发「幻影上下文」：按客户端已播时间戳 T_play 精确截断",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.5, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    ax.text(0.40, 4.98, "TTS 预合成\n共 T_gen = 4.0 s\n(RTF < 1 提前算完)",
            ha="left", va="center", fontsize=7.7, color=PALETTE["ink"])

    # Played segment (0..1600 ms)
    draw_box(ax, 2.38, 4.64, 3.18, 0.68, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.07)
    ax.text(3.97, 5.08, "已播入耳真实历史\n0–1600 ms（保留）", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["teal"], zorder=5)
    xs_play = np.linspace(2.50, 5.44, 90)
    ax.plot(xs_play, 4.75 + 0.055 * np.sin(24 * xs_play) * (0.45 + 0.55 * np.sin(2.4 * xs_play) ** 2),
            color=PALETTE["teal"], lw=1.05, zorder=4)

    # Unplayed phantom segment (1600..4000 ms) — exact (T_gen - T_play)/T_gen!
    draw_box(ax, 5.62, 4.64, 4.72, 0.68, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, ls="--", rounding=0.07)
    ax.text(7.98, 5.08,
            "缓冲未播「幻影 token」（1600–4000 ms）\n"
            + r"未播占比 $= (T_{\mathrm{gen}} - T_{\mathrm{play}}) / T_{\mathrm{gen}} = 60\%$",
            ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"], zorder=5)
    xs_ph = np.linspace(5.74, 10.22, 110)
    ax.plot(xs_ph, 4.75 + 0.05 * np.sin(22 * xs_ph) * (0.4 + 0.6 * np.cos(1.9 * xs_ph) ** 2),
            color=PALETTE["rust"], lw=0.9, ls=":", alpha=0.7, zorder=4)

    draw_box(ax, 10.50, 4.64, 1.94, 0.68, "若不截断回滚：\n模型误以为已说完",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, fontsize=7.8, text_color=PALETTE["rust"], fontweight=600)

    # Barge-in cut line + badge
    ax.plot([5.59, 5.59], [4.38, 5.36], color=PALETTE["rust"], lw=2.0, ls=":", zorder=6)
    ax.text(5.59, 4.24, r"打断截断点 $T_{\mathrm{play}} = 1600\ \mathrm{ms}$", ha="center", va="center",
            fontsize=7.9, fontweight=600, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0), zorder=8)

    steps = [
        (0.40, "① 检测真打断\n读取播放时钟 T_play", TINTS["rust"], PALETTE["rust"]),
        (3.48, "② 清空播音缓冲\nWebRTC 停轨 / Twilio clear", TINTS["ochre"], PALETTE["ochre"]),
        (6.56, "③ 按 T_play 截断\nitem.truncate(1600 ms)", TINTS["blue"], PALETTE["blue"]),
        (9.64, "④ 重置 KV 续听\n仅保留已播 1.6 s 历史", TINTS["teal"], PALETTE["teal"]),
    ]
    for i, (sx, txt, fc, ec) in enumerate(steps):
        draw_box(ax, sx, 3.02, 2.68, 0.96, txt, fc=fc, ec=ec, lw=1.15, fontsize=7.8)
        if i < 3:
            draw_arrow(ax, (sx + 2.72, 3.50), (steps[i + 1][0] - 0.04, 3.50), color=PALETTE["slate"], lw=1.5)

    # Bottom panel (b): Chromium Bug 687574 AEC routing fix
    draw_box(ax, 0.18, 0.18, 12.44, 2.48, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 2.18, 12.12, 0.36, "(b) 客户端陷阱：Chromium Bug 687574（WebAudio 绕过 AEC 致无限自我打断）",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Broken row
    ax.text(0.38, 1.66, "错误接法", ha="left", va="center", fontsize=8.2, fontweight=600, color=PALETTE["rust"])
    draw_box(ax, 1.32, 1.34, 2.08, 0.64, "AudioWorklet\n环形缓冲解码", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.7)
    draw_box(ax, 3.92, 1.34, 2.38, 0.64, "audioContext.destination\n直通系统扬声器", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.6)
    draw_box(ax, 6.82, 1.34, 2.52, 0.64, "WebRTC AEC 失明\n" + r"丢参考信号 ($\mathrm{ERLE}\approx 0$ dB)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, ls="--", fontsize=7.6, text_color=PALETTE["rust"])
    draw_box(ax, 9.86, 1.34, 2.56, 0.64, "声漏入麦 → 无限自我打断！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.7, text_color=PALETTE["rust"], fontweight=600)
    draw_arrow(ax, (3.44, 1.66), (3.88, 1.66), color=PALETTE["rust"], lw=1.45)
    draw_arrow(ax, (6.34, 1.66), (6.78, 1.66), color=PALETTE["rust"], lw=1.45, ls="--")
    draw_arrow(ax, (9.38, 1.66), (9.82, 1.66), color=PALETTE["rust"], lw=1.45)

    # Fixed row
    ax.text(0.38, 0.72, "修复方案", ha="left", va="center", fontsize=8.2, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 1.32, 0.38, 2.08, 0.68, "AudioWorklet\n环形缓冲解码", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.7)
    draw_box(ax, 3.92, 0.38, 2.38, 0.68, "MediaStreamAudio\nDestinationNode", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.7)
    draw_box(ax, 6.82, 0.38, 2.52, 0.68, "HTML <audio> 元素\n接入混音参考总线", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.7)
    draw_box(ax, 9.86, 0.38, 2.56, 0.68, r"AEC 生效 ($\mathrm{ERLE}\geq 25$ dB)" + "\n杜绝自激（蓝牙 HFP 须告警）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, fontsize=7.6, text_color=PALETTE["teal"], fontweight=600)
    draw_arrow(ax, (3.44, 0.72), (3.88, 0.72), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (6.34, 0.72), (6.78, 0.72), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (9.38, 0.72), (9.82, 0.72), color=PALETTE["teal"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig120_concept_bargein_rollback_state.png")


def make_fig121_concept_voice_agent_4tier_qa() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.0), (0, 12.8), (0, 6.0),
        "Voice Agent 四层自动化语音 QA 金字塔与边缘双声道独立裁判闭环",
    )

    # Left half: 4-tier QA Pyramid with cost/speed gradient
    draw_box(ax, 0.18, 0.20, 6.18, 5.54, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(3.27, 5.48, "(a) 四层语音测试金字塔（耗时与成本自底向上递增）",
            ha="center", va="center", fontsize=8.8, fontweight=600, color=PALETTE["ink"])

    tiers = [
        (4.06, 3.04, 1.04, "Tier 4 · 生产边缘取证", "双声道录音 + OTel 追踪", "24/7 · $$$", TINTS["rust"], PALETTE["rust"]),
        (2.84, 3.92, 1.04, "Tier 3 · 对抗仿真器", "噪声/口音/高频抢话压测", "min · $$", TINTS["ochre"], PALETTE["ochre"]),
        (1.62, 4.80, 1.04, "Tier 2 · 本地合成 CI", "Kokoro TTS + Moonshine ASR", "s · $0", TINTS["teal"], PALETTE["teal"]),
        (0.40, 5.68, 1.04, "Tier 1 · PR 单元测试", "pytest 轮次/工具/回滚断言", "ms · $0", TINTS["blue"], PALETTE["blue"]),
    ]
    cx = 3.27
    for ty, tw, th, head, body, cost, fc, ec in tiers:
        draw_box(ax, cx - tw / 2, ty, tw, th, "", fc=fc, ec=ec, lw=1.25, rounding=0.08)
        draw_box(ax, cx - tw / 2 + 0.10, ty + th - 0.36, tw - 0.20, 0.30, head,
                 fc=ec, ec=ec, lw=0.7, fontsize=7.9, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        ax.text(cx, ty + 0.34, f"{body}\n[{cost}]", ha="center", va="center",
                fontsize=7.7, color=PALETTE["ink"], linespacing=1.28, parse_math=False)

    # Right half: Dual-Channel Stereo Forensics & OTel
    draw_box(ax, 6.68, 0.20, 5.94, 5.54, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 6.84, 5.24, 5.62, 0.38, "(b) 边缘双声道单时钟独立裁判与 OTel 归因",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 6.88, 4.44, 5.54, 0.64,
             "单采样时钟立体声录制（零跨机漂移）：Ch0 = User 麦  |  Ch1 = Agent 扬声器",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8)

    # Energy referee physical dual-channel waveform diagram
    draw_box(ax, 6.88, 2.54, 5.54, 1.66, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, rounding=0.08)
    ax.text(9.65, 4.02, "独立物理能量裁判（不信任服务端自报日志）",
            ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"])

    ax.text(6.98, 3.48, "Ch0 用户", ha="left", va="center", fontsize=7.6, color=PALETTE["blue"], fontweight=600)
    ax.plot([7.82, 11.46], [3.48, 3.48], color=PALETTE["line"], lw=0.75, zorder=3)
    ax.text(6.98, 2.94, "Ch1 系统", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600)
    ax.plot([7.82, 11.46], [2.94, 2.94], color=PALETTE["line"], lw=0.75, zorder=3)

    ax.add_patch(Rectangle((10.74, 2.78), 0.48, 0.86, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"],
                           lw=0.8, ls=":", alpha=0.82, zorder=3.5))

    xu1 = np.linspace(7.86, 8.94, 70)
    ax.plot(xu1, 3.48 + 0.16 * np.sin(34 * xu1) * np.maximum(0.0, np.sin(np.pi * (xu1 - 7.86) / 1.08)) ** 0.7,
            color=PALETTE["blue"], lw=1.25, zorder=5)
    ax.text(8.40, 3.76, "提问", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=6)

    xu2 = np.linspace(10.74, 11.34, 45)
    ax.plot(xu2, 3.48 + 0.14 * np.sin(38 * xu2) * np.maximum(0.0, np.sin(np.pi * (xu2 - 10.74) / 0.60)) ** 0.7,
            color=PALETTE["rust"], lw=1.25, zorder=5)
    ax.text(11.04, 3.76, "打断", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)

    xs1 = np.linspace(9.94, 11.22, 80)
    ax.plot(xs1, 2.96 + 0.14 * np.sin(32 * xs1) * np.maximum(0.0, np.sin(np.pi * (xs1 - 9.94) / 1.28)) ** 0.65,
            color=PALETTE["teal"], lw=1.25, zorder=5)
    ax.text(10.58, 2.68, "系统首音", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)

    ax.plot([8.94, 8.94], [2.78, 3.68], color=PALETTE["blue"], lw=1.0, ls="--", zorder=4)
    ax.plot([9.94, 9.94], [2.78, 3.68], color=PALETTE["teal"], lw=1.0, ls="--", zorder=4)
    ax.text(8.94, 2.66, r"$t_1$", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"])
    ax.text(9.94, 2.66, r"$t_2$", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"])

    draw_arrow(ax, (8.97, 3.22), (9.91, 3.22), color=PALETTE["rust"], lw=1.45, style="<|-|>,head_length=4.5,head_width=2.8")
    ax.text(9.44, 3.40, r"真实 $L_{\mathrm{V2V}}$", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["rust"])
    ax.text(11.92, 3.22, "检出交叠\n与回声", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"], fontweight=600)

    draw_box(ax, 6.88, 1.40, 5.54, 0.88,
             "OTel 全链路 Span 归因：[VAD] → [STT] → [LLM] → [TTS] → [WebRTC]\n"
             + r"按方差占比 $s_m^{\mathrm{var}} = \mathrm{Var}(L_m) / \mathrm{Var}(L_{\mathrm{V2V}})$ 锁定 p95 瓶颈",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.7)

    draw_box(ax, 6.88, 0.36, 5.54, 0.78,
             "故障回流闭环：线上异常片段脱敏切片 → 写入 Tier 1 / Tier 2 回归集永久拦截",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.8, fontweight=600)

    draw_arrow(ax, (9.65, 4.40), (9.65, 4.22), color=PALETTE["slate"], lw=1.4)
    draw_arrow(ax, (9.65, 2.50), (9.65, 2.32), color=PALETTE["slate"], lw=1.4)
    draw_arrow(ax, (9.65, 1.36), (9.65, 1.18), color=PALETTE["slate"], lw=1.4)
    draw_arrow(ax, (6.84, 0.75), (6.16, 0.75), color=PALETTE["teal"], lw=1.7)

    return save_concept_png(fig, FIG_DIR / "fig121_concept_voice_agent_4tier_qa.png")


def make_fig122_concept_five_stage_training() -> Path:
    """Clean 5-Stage Training Roadmap: Emilia-Pipe -> Independent Legend -> Unfreeze Matrix + Complete Data-Mix Bars."""
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "五阶段全模态训练路线：数据清洗入口、逐级解冻矩阵与数据配比",
    )

    # ---- Top Airy Input Ribbon (a): Emilia-Pipe S1..S6 ----
    ax.add_patch(
        FancyBboxPatch(
            (0.18, 5.26), 12.44, 0.70,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=1,
        )
    )
    ax.text(
        0.36, 5.61, "(a) 数据清洗入口",
        ha="left", va="center", fontsize=8.6, fontweight=600, color=PALETTE["teal"], zorder=3,
    )
    ax.text(
        5.84, 5.61,
        "S1 响度  →  S2 源分离  →  S3 说话人分离  →  S4 VAD 切分  →  S5 DNSMOS≥3  →  S6 多ASR",
        ha="center", va="center", fontsize=8.1, fontweight=600, color=PALETTE["ink"], zorder=3,
    )
    draw_arrow(
        ax, (9.80, 5.61), (10.12, 5.61),
        color=PALETTE["teal"], lw=1.45, style="-|>,head_length=4.4,head_width=2.6", zorder=4,
    )
    draw_box(
        ax, 10.18, 5.38, 2.30, 0.46, "留存 36% 洁净语料\n流式打包零跨句泄漏",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.9, text_color=PALETTE["teal"],
        fontweight=600, rounding=0.07, linespacing=1.18, zorder=4,
    )

    draw_arrow(ax, (6.40, 5.22), (6.40, 4.94), color=PALETTE["teal"], lw=1.55, zorder=4)

    # ---- Central Body (b): Independent Top Horizontal Swatch Legend + 5-Stage Unfreeze Matrix ----
    ax.add_patch(
        FancyBboxPatch(
            (0.18, 0.22), 12.44, 4.68,
            boxstyle="round,pad=0.02,rounding_size=0.11",
            facecolor=PALETTE["bg"], edgecolor=PALETTE["blue"], lw=1.15, zorder=1,
        )
    )

    # Top bar inside (b): Title on left + Independent Horizontal Color-Block Legend on right
    ax.text(
        0.38, 4.66, "(b) 模块解冻训练矩阵与各阶段数据配比",
        ha="left", va="center", fontsize=8.8, fontweight=600, color=PALETTE["blue"], zorder=3,
    )
    legend_items = [
        (5.40, TINTS["teal"], PALETTE["teal"], "解冻全训"),
        (7.16, TINTS["ochre"], PALETTE["ochre"], "解冻微调"),
        (8.92, TINTS["rust"], PALETTE["rust"], "在线 RL"),
        (10.56, "#F3F1EB", PALETTE["line"], "冻结 / 未启用"),
    ]
    for lx, lfc, lec, llbl in legend_items:
        ax.add_patch(Rectangle((lx, 4.56), 0.28, 0.20, facecolor=lfc, edgecolor=lec, lw=1.05, zorder=4))
        ax.text(lx + 0.36, 4.66, llbl, ha="left", va="center", fontsize=8.0, fontweight=600, color=PALETTE["ink"], zorder=4)
    ax.plot([0.32, 12.46], [4.46, 4.46], color=PALETTE["line"], lw=0.75, zorder=2)

    # Column geometry (5 stages)
    col_x0 = 2.18
    col_w = 1.94
    col_gap = 0.14
    col_xs = [col_x0 + i * (col_w + col_gap) for i in range(5)]

    # Phase grouping band (topic names only, zero volatile chapter numbers!)
    pre_w = col_xs[2] + col_w - col_xs[0]
    ax.add_patch(Rectangle((col_xs[0], 4.18), pre_w, 0.20, facecolor=TINTS["blue"], edgecolor="none", zorder=2))
    ax.text(col_xs[0] + pre_w / 2, 4.28, "三阶段渐进预训练", ha="center", va="center", fontsize=8.2, fontweight=600, color=PALETTE["blue"], zorder=3)
    ax.add_patch(Rectangle((col_xs[3], 4.18), col_w, 0.20, facecolor=TINTS["ochre"], edgecolor="none", zorder=2))
    ax.text(col_xs[3] + col_w / 2, 4.28, "多模态指令微调", ha="center", va="center", fontsize=8.2, fontweight=600, color=PALETTE["ochre"], zorder=3)
    ax.add_patch(Rectangle((col_xs[4], 4.18), col_w, 0.20, facecolor=TINTS["rust"], edgecolor="none", zorder=2))
    ax.text(col_xs[4] + col_w / 2, 4.28, "在线偏好强化学习", ha="center", va="center", fontsize=8.2, fontweight=600, color=PALETTE["rust"], zorder=3)

    # 5 stage column headers
    stage_headers = [
        ("S1 · 编码对齐", PALETTE["slate"]),
        ("S2 · 交错续训", PALETTE["blue"]),
        ("S3 · 发声预训", PALETTE["teal"]),
        ("S4 · 多模态 SFT", PALETTE["ochre"]),
        ("S5 · 偏好与 RL", PALETTE["rust"]),
    ]
    for i, (stitle, scol) in enumerate(stage_headers):
        draw_box(
            ax, col_xs[i], 3.66, col_w, 0.44, stitle,
            fc=scol, ec=scol, lw=0.7, fontsize=8.5, text_color="#FFFFFF",
            fontweight=600, rounding=0.07, zorder=4,
        )
        if i < 4:
            draw_arrow(
                ax, (col_xs[i] + col_w + 0.02, 3.88), (col_xs[i + 1] - 0.02, 3.88),
                color=PALETTE["slate"], lw=1.1, style="-|>,head_length=3.4,head_width=2.2", zorder=5,
            )

    # 4 Module rows
    row_specs = [
        ("音频编码器", "Whisper / AuT", 2.98),
        ("跨模态投影", "Adapter / Pool", 2.34),
        ("语言主干", "Thinker LLM", 1.70),
        ("语音发声头", "Talker / Flow", 1.06),
    ]
    U = (TINTS["teal"], PALETTE["teal"], PALETTE["teal"])
    L = (TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"])
    R = (TINTS["rust"], PALETTE["rust"], PALETTE["rust"])

    matrix_cells = [
        [("冻结", None), ("解冻微调", L), ("冻结", None), ("冻结", None), ("冻结", None)],
        [("解冻全训", U), ("解冻全训", U), ("冻结", None), ("解冻微调", L), ("冻结", None)],
        [("冻结", None), ("全解冻 (50%文)", U), ("冻结", None), ("MoLoRA / 续训", L), ("GRPO / MGRD", R)],
        [("未启用", None), ("旁路预热", None), ("解冻全训", U), ("解冻 (双工)", U), ("DPO / DiffRO", R)],
    ]

    row_h = 0.56
    for r_idx, (rname, rsub, ry) in enumerate(row_specs):
        band_fc = "#FFFFFF" if r_idx % 2 == 0 else "#F5F2EA"
        ax.add_patch(Rectangle((0.32, ry), 12.14, row_h, facecolor=band_fc, edgecolor="none", zorder=2))
        ax.plot([0.32, 12.46], [ry, ry], color=PALETTE["line"], lw=0.65, zorder=2)
        ax.text(1.18, ry + row_h * 0.64, rname, ha="center", va="center", fontsize=8.5, fontweight=600, color=PALETTE["ink"], zorder=3)
        ax.text(1.18, ry + row_h * 0.25, rsub, ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], zorder=3)
        for c_idx in range(5):
            ctxt, style = matrix_cells[r_idx][c_idx]
            cx = col_xs[c_idx]
            if style is None:
                ax.text(cx + col_w / 2, ry + row_h / 2, ctxt, ha="center", va="center", fontsize=8.2, color=PALETTE["muted"], zorder=4)
            else:
                cfc, cec, ctc = style
                draw_box(
                    ax, cx + 0.08, ry + 0.08, col_w - 0.16, row_h - 0.16, ctxt,
                    fc=cfc, ec=cec, lw=1.05, fontsize=8.25, text_color=ctc,
                    fontweight=600, rounding=0.08, zorder=4,
                )

    # Row 5: Stacked Text/Audio Data-Mix Bars (ALL non-zero blue segments explicitly labeled!)
    ax.text(1.18, 0.78, "数据配比", ha="center", va="center", fontsize=8.5, fontweight=600, color=PALETTE["blue"], zorder=3)
    ax.text(1.18, 0.46, "蓝=文本 · 青/红=音", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=3)

    mix_specs = [
        (0.00, 1.00, "", "100% 音文", "ASR / 音频字幕"),
        (0.50, 0.50, "50%文", "50%音", "半数文本防遗忘"),
        (0.15, 0.85, "15%", "85% 语音", "12.5 Hz 声学码本"),
        (0.35, 0.65, "35%文", "65%对话", "指令 + 双工对话"),
        (0.20, 0.80, "20%", "80% RL", "可验证声学奖励"),
    ]
    for c_idx, (tf, af, tlbl, albl, subcap) in enumerate(mix_specs):
        bx = col_xs[c_idx] + 0.05
        bw = col_w - 0.10
        bar_y, bar_h = 0.62, 0.30
        if tf > 0:
            tw = bw * tf
            ax.add_patch(
                Rectangle((bx, bar_y), tw, bar_h, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.7, alpha=0.90, zorder=4)
            )
            if tlbl:
                t_fs = 6.3 if tf <= 0.16 else (7.0 if tf <= 0.22 else 7.7)
                ax.text(bx + tw / 2, bar_y + bar_h / 2, tlbl, ha="center", va="center",
                        fontsize=t_fs, color="#FFFFFF", fontweight=600, zorder=5)
        if af > 0:
            aw = bw * af
            ax.add_patch(
                Rectangle(
                    (bx + bw * tf, bar_y), aw, bar_h,
                    facecolor=PALETTE["rust"] if c_idx == 4 else PALETTE["teal"],
                    edgecolor="#FFFFFF", lw=0.7, alpha=0.90, zorder=4,
                )
            )
            ax.text(bx + bw * tf + aw / 2, bar_y + bar_h / 2, albl, ha="center", va="center",
                    fontsize=7.7, color="#FFFFFF", fontweight=600, zorder=5)
        ax.text(bx + bw / 2, 0.42, subcap, ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig122_concept_five_stage_training.png")


def make_fig123_concept_audio_rl_taxonomy() -> Path:
    """Audio RL & Preference 2D Mechanism Map (Gradient/Feedback Path x Credit Granularity)."""
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "音频强化学习与偏好优化二维机制图谱（梯度/反馈路径 × 信用与优化粒度）",
    )

    # 2D Quadrant canvas area: x in [1.06, 12.48], y in [0.88, 5.96]
    x0, x1, xm = 1.06, 12.48, 5.66
    y0, y1, ym = 0.88, 5.96, 3.36

    # Soft quadrant fills
    ax.add_patch(Rectangle((x0, y0), xm - x0, ym - y0, facecolor=TINTS["blue"], alpha=0.52, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((xm, y0), x1 - xm, ym - y0, facecolor=TINTS["teal"], alpha=0.52, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((x0, ym), xm - x0, y1 - ym, facecolor=TINTS["rust"], alpha=0.42, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((xm, ym), x1 - xm, y1 - ym, facecolor=TINTS["ochre"], alpha=0.45, edgecolor="none", zorder=1))

    # Quadrant dashed dividers + outer axes arrows
    ax.plot([xm, xm], [y0, y1], color=PALETTE["line"], lw=1.3, ls="--", zorder=2)
    ax.plot([x0, x1], [ym, ym], color=PALETTE["line"], lw=1.3, ls="--", zorder=2)
    draw_arrow(ax, (x0, y0), (x1 + 0.16, y0), color=PALETTE["ink"], lw=1.7, style="-|>,head_length=6.5,head_width=4.0", zorder=3)
    draw_arrow(ax, (x0, y0), (x0, y1 + 0.16), color=PALETTE["ink"], lw=1.7, style="-|>,head_length=6.5,head_width=4.0", zorder=3)

    # Axis labels (strictly consistent with DiffRO differentiable straight-through vs online black-box exploration)
    ax.text(3.36, 0.54, "免黑盒探索（离线偏好 / 可微直通梯度）", ha="center", va="center", fontsize=8.6, fontweight=600, color=PALETTE["blue"])
    ax.text(9.08, 0.54, "在线黑盒策略采样与组探索", ha="center", va="center", fontsize=8.6, fontweight=600, color=PALETTE["teal"])
    ax.text(6.77, 0.18, "梯度与反馈路径轴：离线静对 / 冻结奖励可微直通 → 在线黑盒组采样与流匹配探索 →", ha="center", va="center", fontsize=8.2, color=PALETTE["muted"])

    ax.text(0.50, 2.12, "序列 / Token 级\n偏好与优势信用", ha="center", va="center", fontsize=8.6, fontweight=600,
            color=PALETTE["slate"], rotation=90)
    ax.text(0.50, 4.66, "声学 / 连续流\n可微或细粒度门控", ha="center", va="center", fontsize=8.6, fontweight=600,
            color=PALETTE["rust"], rotation=90)

    # ---- Quadrant 3 (Bottom-Left): Offline Preference (DPO / SimPO / KTO) ----
    draw_box(ax, 1.32, 1.14, 4.06, 1.98, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.3, rounding=0.10, zorder=4)
    draw_box(
        ax, 1.46, 2.70, 3.78, 0.34, "DPO / SimPO / KTO（离线静态偏好）",
        fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.7, fontsize=8.5, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=5,
    )
    draw_box(ax, 1.54, 1.90, 1.24, 0.60, r"正例 $y_w$" + "\n" + r"$\pi_\theta \uparrow$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=8.2, zorder=5)
    draw_box(ax, 3.92, 1.90, 1.24, 0.60, r"负例 $y_l$" + "\n" + r"$\pi_\theta \downarrow$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=8.2, zorder=5)
    draw_arrow(ax, (2.84, 2.20), (3.86, 2.20), color=PALETTE["blue"], lw=1.5, style="<|-|>,head_length=4.5,head_width=2.8", zorder=6)
    ax.text(3.35, 2.46, "拉大边际", ha="center", va="center", fontsize=8.0, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(3.35, 1.44, "闭式消去 Z(x) · 免在线采样 · 受静态数据约束", ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)

    # ---- Quadrant 2 (Top-Left): DiffRO (Differentiable Straight-Through) ----
    draw_box(ax, 1.32, 3.60, 4.06, 2.16, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.35, rounding=0.10, zorder=4)
    draw_box(
        ax, 1.46, 5.32, 3.78, 0.34, "DiffRO（Gumbel-ST 可微直通 · CosyVoice 3）",
        fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.7, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=5,
    )
    draw_box(ax, 1.48, 4.50, 1.06, 0.58, "Logits\n25 Hz", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=8.0, zorder=5)
    draw_box(ax, 2.82, 4.50, 1.08, 0.58, "Gumbel\nST", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=8.0, fontweight=600, zorder=5)
    draw_box(ax, 4.18, 4.50, 1.06, 0.58, "冻奖励器\nASR/SER", fc=TINTS["plum"], ec=PALETTE["plum"], lw=0.9, fontsize=8.0, zorder=5)
    draw_arrow(ax, (2.56, 4.79), (2.80, 4.79), color=PALETTE["ink"], lw=1.25, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
    draw_arrow(ax, (3.92, 4.79), (4.16, 4.79), color=PALETTE["ink"], lw=1.25, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
    draw_arrow(ax, (4.70, 4.46), (2.02, 4.46), color=PALETTE["rust"], lw=1.6, ls="--", rad=-0.25, zorder=6)
    ax.text(3.35, 3.92, "反向梯度直穿跳过声码器 · 显著降方差", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"], zorder=6)

    # ---- Quadrant 4 (Bottom-Right): GRPO & GSPO ----
    draw_box(ax, 5.94, 1.14, 3.04, 1.98, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.3, rounding=0.10, zorder=4)
    draw_box(
        ax, 6.06, 2.70, 2.80, 0.34, "GRPO（组相对优势）",
        fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.7, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=5,
    )
    draw_box(ax, 6.10, 1.94, 0.66, 0.48, "提示\nx", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=8.0, zorder=5)
    for gy, gcol in [(2.42, PALETTE["teal"]), (2.20, PALETTE["slate"]), (1.98, PALETTE["teal"]), (1.76, PALETTE["rust"])]:
        draw_arrow(ax, (6.78, 2.18), (7.20, gy), color=gcol, lw=1.1, style="-|>,head_length=3.2,head_width=2.0", zorder=6)
        ax.add_patch(Rectangle((7.22, gy - 0.06), 0.46, 0.12, fc=gcol, ec="none", alpha=0.85, zorder=5))
    draw_box(ax, 7.82, 1.84, 1.02, 0.66, "组归一化\n" + r"$\hat{A}_j - \beta k_3$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=8.0, zorder=5)
    ax.text(7.46, 1.42, "省 Critic · 须防零方差坍塌", ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)

    draw_box(ax, 9.18, 1.14, 3.12, 1.98, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.3, rounding=0.10, zorder=4)
    draw_box(
        ax, 9.30, 2.70, 2.88, 0.34, "GSPO（序列几何均值）",
        fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.7, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=5,
    )
    for k, bh in enumerate([0.16, 0.56, 0.14, 0.48, 0.18]):
        ax.add_patch(Rectangle((9.42 + k * 0.23, 1.84), 0.16, bh, fc=PALETTE["rust"] if bh > 0.3 else PALETTE["slate"], ec="none", zorder=5))
    draw_arrow(ax, (10.64, 2.12), (10.98, 2.12), color=PALETTE["teal"], lw=1.4, style="-|>,head_length=4.0,head_width=2.4", zorder=6)
    ax.add_patch(Rectangle((11.04, 1.84), 1.06, 0.28, fc=PALETTE["teal"], ec=PALETTE["teal"], alpha=0.85, zorder=5))
    ax.text(11.57, 2.34, r"$s_j = (\prod \rho_t)^{1/L}$", ha="center", va="center", fontsize=8.1, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(10.74, 1.42, "拉平 MoE 路由尖峰防训崩", ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)

    # ---- Quadrant 1 (Top-Right): Audio-Native Flow/Diffusion RL + Fine-Grained Gating ----
    draw_box(ax, 5.94, 3.60, 6.36, 2.16, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.35, rounding=0.10, zorder=4)
    draw_box(
        ax, 6.08, 5.32, 6.08, 0.34, "音频原生流匹配 / 扩散 RL 与细粒度声学门控",
        fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.7, fontsize=8.5, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=5,
    )

    draw_box(
        ax, 6.08, 4.44, 2.96, 0.78,
        "FlowTTS-GRPO (Interspeech 2026)\nODE 噪声轨迹 · WER / SIM-o 组优势",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=8.0, text_color=PALETTE["blue"],
        fontweight=600, linespacing=1.25, rounding=0.07, zorder=5,
    )
    draw_box(
        ax, 9.20, 4.44, 2.96, 0.78,
        "DiffusionNFT (ICLR 2026 Oral)\n前向加噪速度场直微调 · 免反向 ODE",
        fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=8.0, text_color=PALETTE["plum"],
        fontweight=600, linespacing=1.25, rounding=0.07, zorder=5,
    )

    draw_box(
        ax, 6.08, 3.70, 2.96, 0.64,
        "DuplexPO（全双工掩码对齐）\n打断关键窗掩码 m=1 · 护语义",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=8.0, text_color=PALETTE["rust"],
        fontweight=600, linespacing=1.22, rounding=0.06, zorder=5,
    )
    draw_box(
        ax, 9.20, 3.70, 2.96, 0.64,
        "MGRD / AudioRubrics（声学锚定裁判）\n防文本捷径门控 · MMAR 74.0%",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=8.0, text_color=PALETTE["teal"],
        fontweight=600, linespacing=1.22, rounding=0.06, zorder=5,
    )

    # Evolution arrows linking Q3 -> Q4 -> Q1
    draw_arrow(ax, (5.42, 2.13), (5.90, 2.13), color=PALETTE["slate"], lw=1.55, zorder=7)
    draw_arrow(ax, (9.12, 3.16), (9.12, 3.56), color=PALETTE["ochre"], lw=1.55, zorder=7)

    return save_concept_png(fig, FIG_DIR / "fig123_concept_audio_rl_taxonomy.png")


def make_fig124_concept_duplexpo_mgrd_windows() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.8), (0, 12.8), (0, 5.8),
        r"双轴梯度门控：帧级时间窗掩码 ($m_t \in \{0,1\}$) vs. 轨迹级声学裁判门控 ($w_i \in \{0,1\}$) 与 RLVR 闭环",
    )

    # Left panel (a): DuplexPO FCDR frame-level masking m_t
    draw_box(ax, 0.18, 0.20, 6.12, 5.34, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10, zorder=1)
    draw_box(ax, 0.34, 5.04, 5.80, 0.38, r"(a) 帧级梯度掩码 $m_t \in \{0,1\}$：DuplexPO 关键窗解耦",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=3)

    ax.text(3.24, 4.78, "全局打断奖励可能改变语义回答", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], fontweight=600)

    ax.add_patch(Rectangle((2.58, 2.18), 1.72, 2.26, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"],
                           lw=1.4, ls="--", alpha=0.85, zorder=2))
    ax.text(3.44, 4.46, "关键打断窗", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.8), zorder=6)

    ax.text(0.38, 3.92, "用户通道", ha="left", va="center", fontsize=7.8, fontweight=600, color=PALETTE["blue"])
    draw_box(ax, 1.34, 3.70, 1.18, 0.44, "静音", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.85, fontsize=7.6, rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 3.70, 1.60, 0.44, "抢话打断！", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.7, fontweight=600, rounding=0.04, zorder=4)
    draw_box(ax, 4.36, 3.70, 1.72, 0.44, "静音等待", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.85, fontsize=7.6, rounding=0.04, zorder=4)

    ax.text(0.38, 3.22, "系统通道", ha="left", va="center", fontsize=7.8, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 1.34, 3.00, 1.18, 0.44, "语义回答", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.6, rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 3.00, 1.60, 0.44, "退让 <sil>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.7, fontweight=600, rounding=0.04, zorder=4)
    draw_box(ax, 4.36, 3.00, 1.72, 0.44, "新语义回答", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.6, rounding=0.04, zorder=4)

    ax.text(0.38, 2.52, "FCDR 掩码", ha="left", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"])
    draw_box(ax, 1.34, 2.30, 1.18, 0.44, r"$m_t = 0$", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.7, text_color=PALETTE["muted"], rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 2.30, 1.60, 0.44, r"$m_t = 1$ (更新)", fc=PALETTE["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.7, text_color="#FFFFFF", fontweight=600, rounding=0.04, zorder=4)
    draw_box(ax, 4.36, 2.30, 1.72, 0.44, r"$m_t = 0$ (窗外)", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.6, text_color=PALETTE["muted"], rounding=0.04, zorder=4)

    draw_arrow(ax, (1.34, 1.96), (6.06, 1.96), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=4.2,head_width=2.4")
    ax.text(1.93, 1.76, "不计入", ha="center", va="center", fontsize=7.4, color=PALETTE["muted"])
    ax.text(3.44, 1.76, "计入打断损失", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["rust"])
    ax.text(5.22, 1.76, "不计入打断损失", ha="center", va="center", fontsize=7.4, color=PALETTE["muted"])

    draw_box(ax, 0.38, 0.38, 5.72, 1.14,
             "关键窗掩码的边界\n• 只有窗内项直接计入打断损失\n• 共享参数仍会变化，须另测语义回答质量",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.7, ha="left", pad_x=0.14)

    # Right panel (b): Trajectory-Level Acoustic-Judge Rejection Gate w_i + RLVR Verifier Loop
    draw_box(ax, 6.52, 0.20, 6.10, 5.34, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10, zorder=1)
    draw_box(ax, 6.68, 5.04, 5.78, 0.38, r"(b) 轨迹级声学裁判门控 $w_i \in \{0,1\}$ 与 RLVR 闭环",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=3)

    ax.text(9.57, 4.78, "机制：客观 RLVR 验对错 × 声学裁判审证据，双闸门控策略更新",
            ha="center", va="center", fontsize=7.7, color=PALETTE["teal"], fontweight=600)

    # Column 1: Policy rollout G trajectories
    draw_box(ax, 6.70, 2.38, 1.38, 2.12, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.07, zorder=3)
    ax.text(7.39, 4.30, r"策略 $\pi_\theta$ 组采样", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"], zorder=5)
    for k, (yl, col) in enumerate([(r"$y_1$", PALETTE["rust"]), (r"$y_2$", PALETTE["teal"]), (r"$y_3$", PALETTE["blue"]), (r"$y_4$", PALETTE["slate"])]):
        ry = 3.84 - k * 0.42
        draw_box(ax, 6.84, ry, 1.10, 0.32, yl, fc="#FFFFFF", ec=col, lw=0.95, fontsize=7.6, text_color=col, fontweight=600, rounding=0.04, zorder=5)

    # Column 2: Dual Verifier & Acoustic Rejection Gate
    draw_box(ax, 8.38, 3.56, 1.98, 0.94,
             "RLVR 客观验证器\nASR-WER / SER / 答案\n" + r"输出奖赏 $r_i \in \{0,1\}$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=7.4, rounding=0.06, zorder=4)
    draw_box(ax, 8.38, 2.38, 1.98, 0.98,
             "声学锚定裁判 (MGRD)\n反事实剥离音频核验\n" + r"输出门控 $w_i \in \{0,1\}$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.4, fontweight=600, rounding=0.06, zorder=4)

    draw_arrow(ax, (8.10, 3.92), (8.36, 4.02), color=PALETTE["blue"], lw=1.35, style="-|>,head_length=4.0,head_width=2.4")
    draw_arrow(ax, (8.10, 2.94), (8.36, 2.86), color=PALETTE["ochre"], lw=1.35, style="-|>,head_length=4.0,head_width=2.4")

    # Column 3: Trajectory gate decisions (4 crisp rows)
    gate_rows = [
        (4.10, r"$y_1$: 捷径 $w_1=0$", "剔除 ×", TINTS["rust"], PALETTE["rust"]),
        (3.56, r"$y_2$: 证据 $w_2=1$", r"$\hat{A}_2>0$", TINTS["teal"], PALETTE["teal"]),
        (3.02, r"$y_3$: 证据 $w_3=1$", r"$\hat{A}_3<0$", TINTS["blue"], PALETTE["blue"]),
        (2.48, r"$y_4$: 零方差组", "跳过", TINTS["slate"], PALETTE["slate"]),
    ]
    for gy, glbl, gact, gfc, gec in gate_rows:
        draw_box(ax, 10.64, gy, 1.80, 0.42, f"{glbl} · {gact}", fc=gfc, ec=gec, lw=0.95,
                 fontsize=7.3, text_color=gec, fontweight=600, rounding=0.04, zorder=4)

    draw_arrow(ax, (10.38, 4.00), (10.62, 4.24), color=PALETTE["rust"], lw=1.25, ls="--", style="-|>,head_length=3.8,head_width=2.2")
    draw_arrow(ax, (10.38, 3.66), (10.62, 3.74), color=PALETTE["teal"], lw=1.35, style="-|>,head_length=3.8,head_width=2.2")
    draw_arrow(ax, (10.38, 3.04), (10.62, 3.20), color=PALETTE["blue"], lw=1.25, style="-|>,head_length=3.8,head_width=2.2")
    draw_arrow(ax, (10.38, 2.66), (10.62, 2.68), color=PALETTE["slate"], lw=1.15, ls=":", style="-|>,head_length=3.8,head_width=2.2")

    # Unified Double-Gated Gradient Update Formula + Loopback Arrow to pi_theta
    draw_box(ax, 6.70, 1.66, 5.74, 0.54,
             r"联合门控策略更新：$\nabla_\theta J \propto \frac{1}{G}\sum_i w_i\,\hat{A}_i \sum_t m_t\,\nabla_\theta \ln \pi_\theta(y_{i,t})$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.7, text_color=PALETTE["teal"], fontweight=600, rounding=0.06, zorder=5)
    # Feedback loop arrow from formula back to policy pi_theta
    draw_arrow(ax, (7.39, 2.22), (7.39, 2.36), color=PALETTE["teal"], lw=1.5, style="-|>,head_length=4.2,head_width=2.6", zorder=6)
    ax.plot([12.44, 12.53], [3.77, 3.77], color=PALETTE["teal"], lw=1.4, zorder=5)
    ax.plot([12.44, 12.53], [3.23, 3.23], color=PALETTE["teal"], lw=1.4, zorder=5)
    ax.plot([12.53, 12.53, 12.05], [3.77, 2.33, 2.33], color=PALETTE["teal"], lw=1.4, zorder=5)
    draw_arrow(ax, (12.05, 2.33), (12.05, 2.21), color=PALETTE["teal"], lw=1.4, style="-|>,head_length=3.8,head_width=2.3", zorder=6)

    draw_box(ax, 6.70, 0.38, 5.74, 1.14,
             "双重门控与 RLVR 闭环收益：\n"
             "• 轨迹门 $w_i$ 拦截纯文本猜字捷径与全对/全错零方差空转\n"
             "• 帧掩码 $m_t$ × 轨迹门 $w_i$ 联手把梯度精准钉在声学因果上",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.65, ha="left", pad_x=0.14)

    return save_concept_png(fig, FIG_DIR / "fig124_concept_duplexpo_mgrd_windows.png")


# ---------------------------------------------------------------------------
# Chapter 13 Concept Diagrams: fig125 .. fig127
# ---------------------------------------------------------------------------

def make_fig125_concept_disaggregated_serving() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.8), (0, 12.8), (0, 6.8),
        "全模态解耦 Serving（消除队头阻塞）与 VoxServe 单卡 H100 132 SM 空间切分",
    )

    # Top panel (a): Colocated HoL stall contrast + Disaggregated 3-Stage Serving
    draw_box(ax, 0.18, 3.58, 12.44, 3.00, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 6.10, 12.12, 0.36, "(a) 合并部署队头阻塞 vs. 三阶段解耦 Serving（vLLM-Omni / SGLang-Omni）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Compact HoL stall contrast timeline strip (y=5.44..5.98)
    draw_box(ax, 0.38, 5.44, 12.04, 0.54, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.06)
    ax.text(0.52, 5.71, "合并部署痛点：", ha="left", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"])
    draw_box(ax, 2.02, 5.54, 3.20, 0.34, "长 Prefill 独占 GPU (400 ms)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.6, fontweight=600, rounding=0.04)
    draw_box(ax, 5.36, 5.54, 2.50, 0.34, "80 ms 音频帧被迫排队卡顿！", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, ls="--", fontsize=7.6, text_color=PALETTE["rust"], rounding=0.04)
    draw_arrow(ax, (7.96, 5.71), (8.36, 5.71), color=PALETTE["teal"], lw=1.5)
    draw_box(ax, 8.42, 5.54, 3.86, 0.34, "三池解耦后：Prefill 与 80 ms 声码帧零抢占！", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.7, text_color=PALETTE["teal"], fontweight=600, rounding=0.04)

    # Disaggregated 3-Stage boxes
    draw_box(ax, 0.38, 4.18, 2.18, 1.08, "前置编码 & 前缀缓存\nAuT / ViT 流式编码\nRadix 复用提示 KV",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.0, fontsize=7.6)
    draw_box(ax, 2.98, 4.18, 2.50, 1.08, "Stage 1 · Thinker 池\nMoE 30B (算力密集)\n" + r"吐出文本 + 隐态 $h_t$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.6)
    draw_box(ax, 5.84, 4.86, 0.96, 0.40, "SHM/NCCL", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.4, fontweight=600)
    draw_box(ax, 7.12, 4.18, 2.48, 1.08, "Stage 2 · Talker 池\n轻量 3B (带宽密集)\n12.5 Hz 多码本流",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.6)
    draw_box(ax, 9.98, 4.18, 2.44, 1.08, "Stage 3 · Code2Wav\n因果卷积 + CUDA-Graph\n" + r"$\mathrm{RTF}=0.0513$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.6)

    draw_arrow(ax, (2.60, 4.72), (2.94, 4.72), color=PALETTE["ink"], lw=1.45)
    draw_arrow(ax, (5.52, 4.62), (7.08, 4.62), color=PALETTE["ochre"], lw=1.7)
    draw_arrow(ax, (9.64, 4.72), (9.94, 4.72), color=PALETTE["rust"], lw=1.45)

    ax.text(6.40, 3.84, "实测边际成本：35–50 路 FP8 仅 $0.004–$0.006/min，音帧零抖动",
            ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"], parse_math=False)

    # Bottom panel (b): VoxServe 132-SM spatial silicon tile grid
    draw_box(ax, 0.18, 0.18, 12.44, 3.22, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 2.92, 12.12, 0.36, "(b) VoxServe：单卡 H100 (132 SM) 硬件空间切分 + 满卡紧急车道",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.38, 0.34, 7.78, 2.44, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.1, rounding=0.08)
    ax.text(4.27, 2.60, "1× H100 硅片：4 × 33 = 132 SM 硬件隔离（CUDA Green Contexts）",
            ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["ink"])

    ax.plot([0.56, 0.56, 7.98, 7.98], [2.22, 2.34, 2.34, 2.22], color=PALETTE["plum"], lw=1.1, ls="--", zorder=4)
    ax.text(4.27, 2.34, "满卡紧急车道（132 SMs 尾延迟兜底）", ha="center", va="center", fontsize=7.4, fontweight=600, color=PALETTE["plum"],
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none"), zorder=5)

    draw_box(ax, 0.56, 0.98, 5.28, 1.16, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.06, zorder=3)
    for row in range(4):
        for col in range(25):
            ax.add_patch(Rectangle((0.64 + col * 0.206, 1.06 + row * 0.256), 0.164, 0.204,
                                   facecolor="#3A75AB", edgecolor="#1F5A92", lw=0.45, zorder=4))

    ax.plot([6.00, 6.00], [0.92, 2.18], color=PALETTE["ochre"], lw=1.9, ls="--", zorder=5)

    draw_box(ax, 6.16, 0.98, 1.82, 1.16, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.06, zorder=3)
    for row in range(4):
        for col in range(8):
            ax.add_patch(Rectangle((6.265 + col * 0.206, 1.06 + row * 0.256), 0.164, 0.204,
                                   facecolor="#CE6245", edgecolor="#B84A2E", lw=0.45, zorder=4))

    draw_box(ax, 0.56, 0.44, 5.28, 0.44, "100 SMs (75.8%) · Prefill / Thinker 批处理",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.6, fontweight=600, rounding=0.05)
    draw_box(ax, 6.16, 0.44, 1.82, 0.44, "32 SMs · 实时声码",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.5, fontweight=600, rounding=0.05)

    # Right summary card with SLO throughput bars
    draw_box(ax, 8.34, 0.34, 4.08, 2.44, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, rounding=0.08)
    ax.text(10.38, 2.58, "200 ms TTFA 严苛 SLO 实测吞吐", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["plum"])

    bar_specs = [
        (2.10, "VoxServe 90%", 48.0, PALETTE["teal"], "48 req/s"),
        (1.72, "VoxServe 99%", 44.0, PALETTE["blue"], "44 req/s"),
        (1.34, "常规无隔离", 12.0, PALETTE["rust"], "12 req/s"),
    ]
    for by, blbl, bval, bcol, btxt in bar_specs:
        ax.text(8.46, by + 0.11, blbl, ha="left", va="center", fontsize=7.4, color=PALETTE["ink"])
        bw = 1.80 * (bval / 50.0)
        ax.add_patch(Rectangle((9.74, by), 1.80, 0.22, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.6, zorder=4))
        ax.add_patch(Rectangle((9.74, by), bw, 0.22, facecolor=bcol, edgecolor=bcol, lw=0.5, zorder=5))
        ax.text(11.60, by + 0.11, btxt, ha="left", va="center", fontsize=7.4, fontweight=600, color=bcol)

    draw_box(ax, 8.48, 0.46, 3.80, 0.72,
             "• 99% 长尾吞吐提升 3.67×（44 vs 12）\n• 失衡 116/16 SM 致声码饥饿跌至 34 req/s",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.4, ha="left", pad_x=0.10)

    return save_concept_png(fig, FIG_DIR / "fig125_concept_disaggregated_serving.png")


def make_fig126_concept_hetero_quant_3subsystems() -> Path:
    """Strictly shared precision x-axis (FP32 -> W4A4) for 3 subsystems + right-hand degradation mini bar charts."""
    fig, ax = setup_canvas(
        (13.2, 6.1), (0, 13.2), (0, 6.1),
        "全模态三子系统异构量化安全区间（共享精度横轴）与实测退化对照",
    )

    # ---- Left Panel (a): Strictly Shared 5-Precision X-Axis (x = 0.18 .. 9.32) ----
    draw_box(ax, 0.18, 0.68, 9.14, 5.14, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.15, rounding=0.10, zorder=1)
    ax.text(0.36, 5.60, "(a) 三子系统严格共享精度横轴：从高保真到极低位宽的异构悬崖",
            ha="left", va="center", fontsize=8.4, fontweight=600, color=PALETTE["ink"], zorder=3)

    # 5 evenly spaced precision columns: x_start=2.24, col_w=1.24, gap=0.16 -> end=9.08
    p_x0, p_w, p_gap = 2.24, 1.24, 0.16
    p_xs = [p_x0 + i * (p_w + p_gap) for i in range(5)]
    precs = [
        ("FP32", TINTS["teal"], PALETTE["teal"]),
        ("BF16", TINTS["teal"], PALETTE["teal"]),
        ("INT8 / FP8", TINTS["blue"], PALETTE["blue"]),
        ("W4A8", TINTS["ochre"], PALETTE["ochre"]),
        ("W4A4", TINTS["rust"], PALETTE["rust"]),
    ]
    for idx, (plbl, pfc, pec) in enumerate(precs):
        px = p_xs[idx]
        draw_box(ax, px, 5.04, p_w, 0.36, plbl, fc=pfc, ec=pec, lw=1.0, fontsize=7.9,
                 text_color=pec, fontweight=600, rounding=0.05, zorder=4)
        if idx < 4:
            draw_arrow(ax, (px + p_w + 0.02, 5.22), (p_xs[idx + 1] - 0.02, 5.22),
                       color=PALETTE["slate"], lw=1.15, style="-|>,head_length=3.6,head_width=2.2", zorder=5)
            gx = px + p_w + p_gap / 2.0
            ax.plot([gx, gx], [0.82, 4.98], color=PALETTE["line"], lw=0.85, ls=":", zorder=2)

    # Track helper: safe_end_idx (inclusive column index 0..4)
    # Track 1 (LLM): safe 0..2 (FP32..INT8/FP8), cliff between col 2 & 3 -> danger 3..4 (W4A8..W4A4)
    # Track 2 (Audio Encoder): safe 0..3 (FP32..W4A8), cliff between col 3 & 4 -> danger 4 (W4A4)
    # Track 3 (Codec / Vocoder): safe 0..1 (FP32..BF16 + mixed FP32 head), cliff between col 1 & 2 -> danger 2..4 (INT8..W4A4)
    lanes = [
        (
            3.62, "子系统 1\nLLM 骨干\n(Thinker)", PALETTE["blue"], 2,
            "安全区：FP8 / INT8 / W4A16\n文本推理与 ASR 词错率基本无损",
            "6-bit 词义盲点：\n情感跌 -3.71 pp",
            "情感↓",
        ),
        (
            2.22, "子系统 2\n音频编码器\n(Whisper / AuT)", PALETTE["teal"], 3,
            "安全区：BF16 / W4A8 / Dynamic INT8\n" + r"保住高离群峰度 $\kappa$ 动态范围",
            "峰值截断\nWER 飙升",
            "WER↑",
        ),
        (
            0.82, "子系统 3\nCodec / 声码\n(Mimi / Code2Wav)", PALETTE["rust"], 1,
            "安全区：FP32 / 混合精度\n末两层与输出头保 FP32",
            "全 INT8 / 4-bit 音质断崖：\n金属蜂鸣 · 4–8 kHz 擦音糊化",
            "PESQ↓",
        ),
    ]

    for ly, lname, lec, safe_col, stxt, rtxt, cliff_lbl in lanes:
        lh = 1.24
        ax.add_patch(FancyBboxPatch((0.30, ly), 8.90, lh, boxstyle="round,pad=0.02,rounding_size=0.07",
                                    facecolor="#FFFFFF", edgecolor=lec, lw=1.05, zorder=2.5))
        draw_box(ax, 0.38, ly + 0.10, 1.74, lh - 0.20, lname, fc=lec, ec=lec, lw=0.7, fontsize=7.8,
                 text_color="#FFFFFF", fontweight=600, rounding=0.05, zorder=4)
        cliff_x = p_xs[safe_col] + p_w + p_gap / 2.0
        safe_x0 = p_xs[0]
        safe_w = cliff_x - safe_x0 - 0.05
        risk_x0 = cliff_x + 0.05
        risk_w = (p_xs[4] + p_w) - risk_x0
        draw_box(ax, safe_x0, ly + 0.12, safe_w, lh - 0.24, stxt, fc=TINTS["teal"], ec=PALETTE["teal"],
                 lw=1.0, fontsize=7.55, text_color=PALETTE["ink"], rounding=0.05, zorder=4)
        draw_box(ax, risk_x0, ly + 0.12, risk_w, lh - 0.24, rtxt, fc=TINTS["rust"], ec=PALETTE["rust"],
                 lw=1.1, fontsize=7.4, text_color=PALETTE["rust"], fontweight=600, rounding=0.05, zorder=4)
        ax.plot([cliff_x, cliff_x], [ly + 0.06, ly + lh - 0.06], color=PALETTE["rust"], lw=2.0, ls="--", zorder=5)
        ax.text(cliff_x, ly + lh - 0.22, cliff_lbl, ha="center", va="center", fontsize=7.1, fontweight=600,
                color="#FFFFFF", bbox=dict(boxstyle="round,pad=0.10", fc=PALETTE["rust"], ec="#FFFFFF", lw=0.7), zorder=7)

    # ---- Right Panel (b): Embedded Quantitative Degradation Mini Bar Charts (x = 9.50 .. 13.02) ----
    draw_box(ax, 9.50, 0.68, 3.52, 5.14, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.2, rounding=0.10, zorder=1)
    ax.text(11.26, 5.60, "(b) 量化退化实测对照", ha="center", va="center", fontsize=8.4, fontweight=600, color=PALETTE["rust"], zorder=3)

    # Mini Bar Chart 1 (Top): T-Mimi PESQ (3.21 / 3.16 / 2.74 / 2.32)
    draw_box(ax, 9.64, 3.06, 3.24, 2.34, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.07, zorder=2.5)
    ax.text(11.26, 5.22, "Codec / 声码 PESQ（T-Mimi）", ha="center", va="center", fontsize=7.85, fontweight=600, color=PALETTE["ink"], zorder=4)
    pesq_data = [
        ("FP32 基准", 3.21, PALETTE["teal"]),
        ("混合精度*", 3.16, PALETTE["blue"]),
        ("全 INT8", 2.74, PALETTE["ochre"]),
        ("全 4-bit", 2.32, PALETTE["rust"]),
    ]
    bx_p, bw_max = 10.66, 1.72
    for i, (plbl, pval, pcol) in enumerate(pesq_data):
        by = 4.72 - i * 0.40
        bar_w = bw_max * ((pval - 1.5) / 2.0)  # scale 1.5..3.5 for clear perceptual contrast
        ax.text(bx_p - 0.08, by + 0.11, plbl, ha="right", va="center", fontsize=7.35, color=PALETTE["ink"], fontweight=600, zorder=5)
        ax.add_patch(Rectangle((bx_p, by), bar_w, 0.22, facecolor=pcol, edgecolor="none", alpha=0.88, zorder=4))
        ax.text(bx_p + bar_w + 0.06, by + 0.11, f"{pval:.2f}", ha="left", va="center", fontsize=7.55, fontweight=600, color=pcol, zorder=5)
    ax.text(11.26, 3.22, "*混合精度：末两层与输出头保 FP32", ha="center", va="center", fontsize=7.1, color=PALETTE["muted"], zorder=5)

    # Mini Bar Chart 2 (Bottom): LLM 6-bit Semantics vs Paralinguistic Emotion Collapse
    draw_box(ax, 9.64, 0.82, 3.24, 2.08, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.07, zorder=2.5)
    ax.text(11.26, 2.72, "LLM 6-bit 词义盲点对比", ha="center", va="center", fontsize=7.85, fontweight=600, color=PALETTE["blue"], zorder=4)
    # Zero reference line on right, bars extend left (negative drop)
    zx = 12.16
    ax.plot([zx, zx], [1.34, 2.46], color=PALETTE["slate"], lw=1.1, zorder=4)
    ax.text(zx, 2.51, "0", ha="center", va="bottom", fontsize=7.1, color=PALETTE["muted"], zorder=5)

    # Bar 1: Translation -0.13 (tiny, CI includes 0)
    w_tr = 1.85 * (0.13 / 4.2)
    ax.add_patch(Rectangle((zx - w_tr, 2.04), w_tr, 0.26, facecolor=PALETTE["blue"], edgecolor="none", alpha=0.85, zorder=5))
    ax.text(zx - w_tr - 0.08, 2.17, "翻译差 -0.13 (CI含0)", ha="right", va="center", fontsize=7.3, color=PALETTE["blue"], fontweight=600, zorder=5)

    # Bar 2: RAVDESS Emotion -3.71 pp (p=0.015)
    w_em = 1.85 * (3.71 / 4.2)
    ax.add_patch(Rectangle((zx - w_em, 1.52), w_em, 0.28, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.90, zorder=5))
    ax.text(zx - w_em / 2.0, 1.66, "-3.71 pp", ha="center", va="center", fontsize=7.5, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(zx + 0.08, 1.66, "p=0.015", ha="left", va="center", fontsize=7.1, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(11.26, 1.10, "RAVDESS 情感显著塌陷（文本指标难察觉）", ha="center", va="center", fontsize=7.2, color=PALETTE["rust"], fontweight=600, zorder=5)

    # Bottom verification banner (zero volatile rule numbers!)
    draw_box(ax, 0.18, 0.14, 12.84, 0.40,
             r"量化放行铁律：验收必测副语言情感 + 声调 $f_0$ + 4–8 kHz 擦音三探针，严禁只看文本 WER！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=8.0, fontweight=600, text_color=PALETTE["rust"], rounding=0.06)

    return save_concept_png(fig, FIG_DIR / "fig126_concept_hetero_quant_3subsystems.png")


def make_fig127_concept_llamacpp_omni_sliding_kv() -> Path:
    """De-Frankensteined 2-panel focus: 3-thread pipeline + 4000/3500 sliding KV (ALL fonts >= 8.0 pt!)."""
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "llama.cpp-omni 三线程异步流水线与 4000 / 3500 滑动 KV + RoPE 坐标平移",
    )

    # Left panel (a): 3-Thread Async Lock-Free Pipeline + Enlarged Gantt
    draw_box(ax, 0.18, 0.22, 6.08, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.44, 5.76, 0.38, "(a) 三线程异步互斥队列与重叠执行甘特图",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.8, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # 3 crisp horizontal stage boxes + lock-free ring queues
    draw_box(ax, 0.38, 4.30, 1.62, 0.92, "Thread 1\nLLM 主干\n240 ms", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=8.2, fontweight=600)
    draw_box(ax, 2.38, 4.30, 1.62, 0.92, "Thread 2\nTTS Talker\n140 ms", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=8.2, fontweight=600)
    draw_box(ax, 4.38, 4.30, 1.66, 0.92, "Thread 3\nToken2Wav\n110 ms", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=8.2, fontweight=600)
    draw_arrow(ax, (2.04, 4.76), (2.34, 4.76), color=PALETTE["ochre"], lw=1.6)
    draw_arrow(ax, (4.04, 4.76), (4.34, 4.76), color=PALETTE["ochre"], lw=1.6)
    ax.text(2.19, 4.08, "Q1 文本", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["ochre"])
    ax.text(4.19, 4.08, "Q2 码本", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["ochre"])

    # Enlarged 3-thread overlapping Gantt chart (y=1.34..3.82)
    draw_box(ax, 0.38, 1.34, 5.66, 2.48, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.08)
    ax.text(3.21, 3.60, "流水重叠甘特图（串行 490 ms → 稳态单块 max = 240 ms）",
            ha="center", va="center", fontsize=8.2, fontweight=600, color=PALETTE["teal"])

    ax.text(0.54, 3.10, "T1", ha="left", va="center", fontsize=8.4, fontweight=600, color=PALETTE["blue"])
    ax.text(0.54, 2.52, "T2", ha="left", va="center", fontsize=8.4, fontweight=600, color=PALETTE["teal"])
    ax.text(0.54, 1.94, "T3", ha="left", va="center", fontsize=8.4, fontweight=600, color=PALETTE["rust"])

    gantt = [
        (1.06, 2.94, 1.32, "C1 (240ms)", PALETTE["blue"]),
        (2.44, 2.94, 1.32, "C2 (240ms)", PALETTE["blue"]),
        (3.82, 2.94, 1.32, "C3 (240ms)", PALETTE["blue"]),
        (2.44, 2.36, 0.84, "C1", PALETTE["teal"]),
        (3.82, 2.36, 0.84, "C2", PALETTE["teal"]),
        (5.14, 2.36, 0.76, "C3", PALETTE["teal"]),
        (3.32, 1.78, 0.68, "C1", PALETTE["rust"]),
        (4.70, 1.78, 0.68, "C2", PALETTE["rust"]),
    ]
    for gx, gy, gw, glbl, gcol in gantt:
        ax.add_patch(Rectangle((gx, gy), gw, 0.34, facecolor=gcol, edgecolor="#FFFFFF", lw=0.8, alpha=0.88, zorder=4))
        ax.text(gx + gw / 2.0, gy + 0.17, glbl, ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight=600, zorder=5)

    draw_arrow(ax, (1.06, 1.54), (5.88, 1.54), color=PALETTE["slate"], lw=1.1, style="-|>,head_length=4.5,head_width=2.6")
    ax.text(5.76, 1.40, "时间 t", ha="right", va="center", fontsize=8.0, color=PALETTE["muted"])

    draw_box(ax, 0.38, 0.38, 5.66, 0.78,
             "端侧实测：M4 Max 首包 < 650 ms · RTX 4090 < 550 ms\n"
             "（异构量化示意：LLM Q4_K_M / Talker Q8 / 声码 F16）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=8.0, ha="left", pad_x=0.14)

    # Right panel (b): 4000 / 3500 Sliding KV Cache + RoPE Shift
    draw_box(ax, 6.54, 0.22, 6.08, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10, zorder=1)
    draw_box(ax, 6.70, 5.44, 5.76, 0.38, "(b) 4000 / 3500 双水位滑动 KV + RoPE 左移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.8, text_color="#FFFFFF", rounding=0.06, fontweight=600, zorder=3)

    # Step 1: High Watermark 4000
    ax.text(6.76, 5.10, "① 触达高水位（4000 token）：触发块驱逐", ha="left", va="center", fontsize=8.3, fontweight=600, color=PALETTE["ink"])
    draw_box(ax, 6.76, 4.24, 1.18, 0.68, "Sink 锚点\n[0..63]", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=8.0, fontweight=600, rounding=0.05, zorder=4)
    draw_box(ax, 8.00, 4.24, 1.38, 0.68, "最旧窗口驱逐\n[64..563]", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, ls="--", fontsize=8.0, text_color=PALETTE["rust"], fontweight=600, rounding=0.05, zorder=4)
    draw_box(ax, 9.44, 4.24, 2.98, 0.68, "保留近期后缀历史\n[564..3999]", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=8.1, fontweight=600, rounding=0.05, zorder=4)

    # Visual RoPE Shift Trapezoid Corridor (y=2.92..4.20)
    ax.add_patch(Polygon([(9.44, 4.20), (12.42, 4.20), (10.98, 2.94), (8.00, 2.94)],
                         facecolor=TINTS["teal"], edgecolor="none", alpha=0.82, zorder=2))
    ax.plot([7.35, 7.35], [4.20, 2.96], color=PALETTE["blue"], lw=1.3, ls=":", zorder=4)
    draw_arrow(ax, (9.44, 4.20), (8.04, 2.96), color=PALETTE["rust"], lw=1.6, ls="--", zorder=5)
    draw_arrow(ax, (12.42, 4.20), (11.02, 2.96), color=PALETTE["rust"], lw=1.6, ls="--", zorder=5)
    ax.text(10.22, 3.58, "llama_memory_seq_add(..., -500)", ha="center", va="center", fontsize=8.0, fontweight=600,
            color=PALETTE["rust"], bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9), zorder=7)

    # Step 2: Low Watermark 3500
    draw_box(ax, 6.76, 2.24, 1.18, 0.68, "Sink 锚点\n[0..63]", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=8.0, fontweight=600, rounding=0.05, zorder=4)
    draw_box(ax, 8.00, 2.24, 2.98, 0.68, "RoPE 平移后无缝衔接\n新坐标 [64..3499]", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=8.1, fontweight=600, rounding=0.05, zorder=4)
    draw_box(ax, 11.04, 2.24, 1.38, 0.68, "腾出空闲\n+500 槽", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, ls=":", fontsize=8.0, fontweight=600, rounding=0.05, zorder=4)
    ax.text(6.76, 1.98, "② 回落低水位（3500 token）：位置坐标严格连续", ha="left", va="center", fontsize=8.3, fontweight=600, color=PALETTE["teal"])

    # Concise 2-line takeaway box (replaces 8-row 5.8 pt text wall!)
    draw_box(ax, 6.76, 0.38, 5.66, 1.38,
             "• 永久钉住系统提示与音色锚点 [0..63]，长聊不遗忘人设\n"
             "• 滞回双水位（4000 → 3500）平摊拷贝开销，避免每步搬移\n"
             "• RoPE 后缀左移恢复相对位置连续性，支撑无限时长通话",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=8.1, ha="left", pad_x=0.14, linespacing=1.38)

    return save_concept_png(fig, FIG_DIR / "fig127_concept_llamacpp_omni_sliding_kv.png")


# ---------------------------------------------------------------------------
# Chapter 14 Concept Diagrams: fig128 .. fig129
# ---------------------------------------------------------------------------

def make_fig128_concept_four_eval_redlines() -> Path:
    """FULL VISUAL REDRAW: 4 crisp visual mini-schematics matching Ch15 redlines 1-4 (NO prose table!)."""
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "音频评测四条不可妥协红线（视觉机理证明）与八要素同口径底座",
    )

    # 2x2 Grid of visual proof cards aligned to Ch15 redlines 1..4
    cw, ch = 6.08, 2.48
    cards = [
        (0.18, 3.60, "红线 1 · 禁跨面板比 MOS（强制同组盲听 CMOS）", PALETTE["rust"], TINTS["rust"]),
        (6.54, 3.60, "红线 2 · 代理天花板反转 & SIM-o 原始口径", PALETTE["ochre"], TINTS["ochre"]),
        (0.18, 0.96, r"红线 3 · 流式 RTF 必除帧移 $D_{\mathrm{hop}}$（禁除窗长 $D_{\mathrm{win}}$）", PALETTE["blue"], TINTS["blue"]),
        (6.54, 0.96, "红线 4 · 伪影三探针强制放行（防 WER 稳而听感崩）", PALETTE["teal"], TINTS["teal"]),
    ]
    for cx, cy, ctitle, cec, cfc in cards:
        draw_box(ax, cx, cy, cw, ch, "", fc=PALETTE["bg"], ec=cec, lw=1.3, rounding=0.10, zorder=1)
        draw_box(ax, cx + 0.12, cy + ch - 0.44, cw - 0.24, 0.34, ctitle,
                 fc=cec, ec=cec, lw=0.7, fontsize=8.2, text_color="#FFFFFF", rounding=0.05, fontweight=600, zorder=3)

    # ---- Schematic 1 (Top-Left, Redline 1): Cross-panel +0.83 MOS bias (E14-05) vs Blind CMOS ----
    draw_box(ax, 0.34, 3.76, 2.94, 1.72, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.06, zorder=3)
    ax.text(1.81, 5.30, "× 跨面板绝对 MOS 偏置", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"], zorder=5)
    # Visible ruler tracks above white box (zorder=4!)
    for ry, rlbl in [(4.74, "低质组"), (4.26, "高质组")]:
        ax.plot([1.00, 3.08], [ry, ry], color=PALETTE["line"], lw=1.3, zorder=4)
        for tx_tick in np.linspace(1.00, 3.08, 5):
            ax.plot([tx_tick, tx_tick], [ry - 0.05, ry + 0.05], color=PALETTE["line"], lw=0.9, zorder=4)
        ax.text(0.94, ry, rlbl, ha="right", va="center", fontsize=7.4, color=PALETTE["slate"], zorder=5)
    ax.scatter([2.52], [4.74], s=58, color=PALETTE["rust"], zorder=6)
    ax.scatter([1.68], [4.26], s=58, color=PALETTE["blue"], zorder=6)
    ax.text(2.52, 4.95, "3.82", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["rust"], zorder=6)
    ax.text(1.68, 4.47, "2.99", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["blue"], zorder=6)
    draw_arrow(ax, (1.72, 4.02), (2.48, 4.02), color=PALETTE["rust"], lw=1.4, style="<|-|>,head_length=4.0,head_width=2.4", zorder=6)
    ax.text(2.05, 3.86, "同模型虚差 +0.83 分！", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["rust"], zorder=6)

    draw_box(ax, 3.44, 3.76, 2.66, 1.72, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.06, zorder=3)
    draw_check_icon(ax, 3.92, 5.30, r=0.095, circle_fc=PALETTE["teal"], lw=1.3, zorder=7)
    ax.text(4.90, 5.30, "同组并排盲听 CMOS", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 3.62, 4.54, 0.92, 0.48, "样本 A", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.7, fontweight=600, zorder=5)
    draw_box(ax, 5.00, 4.54, 0.92, 0.48, "样本 B", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.7, fontweight=600, zorder=5)
    ax.text(4.77, 4.78, "vs", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["slate"], zorder=5)
    ax.text(4.77, 4.14, "同批听众盲评 [-3..+3]\n+ 95% 置信区间", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)

    # ---- Schematic 2 (Top-Right, Redline 2): UTMOS Ceiling Saturation + SIM-o vs SIM-r + Judge Swap ----
    draw_box(ax, 6.70, 3.76, 5.76, 1.72, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.06, zorder=3)
    px0, py0, pw, ph = 7.04, 4.06, 2.38, 1.22
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE["slate"], lw=1.05, zorder=4)
    ax.add_patch(Rectangle((px0 + 0.65 * pw, py0), 0.35 * pw, ph, facecolor=TINTS["rust"], edgecolor="none", alpha=0.75, zorder=3.5))
    tx_u = np.linspace(0, 1, 100)
    ax.plot(px0 + pw * tx_u, py0 + ph * (0.12 + 0.82 * tx_u), color=PALETTE["line"], lw=1.0, ls="--", zorder=4)
    uy = 0.14 + 0.72 * (1 - np.exp(-3.4 * tx_u)) - 0.14 * np.maximum(0.0, tx_u - 0.68) ** 1.4 * 3.0
    ax.plot(px0 + pw * tx_u, py0 + ph * uy, color=PALETTE["ochre"], lw=1.9, zorder=5)
    ax.text(px0 + 0.82 * pw, py0 + 0.22 * ph, "反转区", ha="center", va="center", fontsize=7.3, fontweight=600, color=PALETTE["rust"], zorder=6)
    ax.text(px0 + 0.34 * pw, py0 + 0.82 * ph, "UTMOS", ha="center", va="center", fontsize=7.4, fontweight=600, color=PALETTE["ochre"], zorder=6)
    ax.text(px0 + pw / 2.0, 3.88, "真人盲听 MOS →", ha="center", va="center", fontsize=7.4, color=PALETTE["muted"], zorder=5)
    ax.text(px0 - 0.07, py0 + ph / 2.0, "代理分", ha="right", va="center", fontsize=7.3, color=PALETTE["muted"], rotation=90, zorder=5)

    # Right half of Redline 2: SIM-o vs SIM-r Timbre Arrow + Judge Swap Calibration
    draw_box(ax, 9.60, 4.92, 1.06, 0.42, "原始参考", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.4, fontweight=600, zorder=5)
    draw_box(ax, 9.60, 4.30, 1.06, 0.42, "Codec 重构", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, ls="--", fontsize=7.3, zorder=5)
    draw_box(ax, 11.42, 4.58, 0.94, 0.50, "合成声纹", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.4, fontweight=600, zorder=5)
    draw_arrow(ax, (10.68, 5.13), (11.39, 4.92), color=PALETTE["teal"], lw=1.55, style="-|>,head_length=3.6,head_width=2.2", zorder=6)
    ax.text(11.04, 5.28, "SIM-o", ha="center", va="center", fontsize=7.4, fontweight=600, color=PALETTE["teal"], zorder=6)
    draw_check_icon(ax, 11.34, 5.28, r=0.075, circle_fc=PALETTE["teal"], lw=1.15, zorder=7)
    draw_arrow(ax, (10.68, 4.51), (11.39, 4.72), color=PALETTE["rust"], lw=1.35, ls="--", style="-|>,head_length=3.6,head_width=2.2", zorder=6)
    ax.text(11.04, 4.38, "SIM-r ×", ha="center", va="center", fontsize=7.3, fontweight=600, color=PALETTE["rust"], zorder=6)
    draw_box(ax, 9.60, 3.84, 2.76, 0.34, "裁判换序翻转 52% · 须双序+真人校准",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=7.35, fontweight=600, zorder=5)

    # ---- Schematic 3 (Bottom-Left, Redline 3): D_win vs D_hop Framing Schematic (E14-09 exact!) ----
    draw_box(ax, 0.34, 1.12, 5.76, 1.72, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.06, zorder=3)
    wx0 = 0.56
    ax.add_patch(Rectangle((wx0, 2.34), 2.36, 0.26, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.1, zorder=5))
    ax.text(wx0 + 1.18, 2.47, r"窗 1：$D_{\mathrm{win}} = 320\ \mathrm{ms}$", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"], zorder=6)
    ax.add_patch(Rectangle((wx0 + 0.59, 1.98), 2.36, 0.26, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=5))
    ax.text(wx0 + 1.77, 2.11, "窗 2（75% 重叠）", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)

    ax.plot([wx0, wx0], [1.74, 2.34], color=PALETTE["rust"], lw=1.1, ls=":", zorder=5)
    ax.plot([wx0 + 0.59, wx0 + 0.59], [1.74, 1.98], color=PALETTE["rust"], lw=1.1, ls=":", zorder=5)
    draw_arrow(ax, (wx0, 1.78), (wx0 + 0.59, 1.78), color=PALETTE["rust"], lw=1.3, style="<|-|>,head_length=3.4,head_width=2.2", zorder=6)
    ax.text(wx0 + 0.44, 1.56, r"$D_{\mathrm{hop}} = 80\ \mathrm{ms}$", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["rust"], zorder=6)

    draw_box(ax, 3.68, 2.02, 2.26, 0.64, r"× 误除窗长 $D_{\mathrm{win}}$" + "\nRTF 伪装 0.28 (虚压 4×)",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.4, text_color=PALETTE["rust"], fontweight=600, zorder=5)
    draw_box(ax, 3.68, 1.24, 2.26, 0.64, r"  必除帧移 $D_{\mathrm{hop}}$" + "\n实测 RTF = 1.14 (超实时!)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.4, text_color=PALETTE["teal"], fontweight=600, zorder=5)
    draw_check_icon(ax, 4.16, 1.66, r=0.085, circle_fc=PALETTE["teal"], lw=1.25, zorder=7)
    ax.text(2.06, 1.28, r"设单步耗时 $T_{\mathrm{compute}} = 91\ \mathrm{ms}$", ha="center", va="center", fontsize=7.5, color=PALETTE["slate"], fontweight=600, zorder=5)

    # ---- Schematic 4 (Bottom-Right, Redline 4): 3 Mandatory Artifact Release Probes ----
    draw_box(ax, 6.70, 1.12, 5.76, 1.72, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.06, zorder=3)
    probes = [
        (6.82, "① 副语言情感", "6-bit 翻译仅 -0.13\nRAVDESS 跌 -3.71 pp!", TINTS["rust"], PALETTE["rust"]),
        (8.72, r"② 声调基频 $f_0$", "防声调包络压平\n核验基频轨迹连续", TINTS["blue"], PALETTE["blue"]),
        (10.62, "③ 4–8 kHz 擦音", "防高频齿音糊化\n与 INT4 金属蜂鸣", TINTS["teal"], PALETTE["teal"]),
    ]
    for px_p, phead, pbody, pfc, pec in probes:
        draw_box(ax, px_p, 1.54, 1.72, 1.18, "", fc=pfc, ec=pec, lw=0.95, rounding=0.05, zorder=4)
        draw_box(ax, px_p + 0.06, 2.40, 1.60, 0.26, phead, fc=pec, ec=pec, lw=0.6,
                 fontsize=7.35, text_color="#FFFFFF", fontweight=600, rounding=0.04, zorder=5)
        ax.text(px_p + 0.86, 1.96, pbody, ha="center", va="center", fontsize=7.3,
                color=PALETTE["ink"], fontweight=600, linespacing=1.28, zorder=5)

    draw_box(ax, 6.82, 1.18, 5.52, 0.28,
             "放行铁律：量化 / 低码率上线须三探针齐过，严禁仅凭 WER 签字",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.45, text_color=PALETTE["teal"], fontweight=600, rounding=0.04, zorder=5)

    # Bottom sleek 1-line 8-element reporting protocol bar
    draw_box(ax, 0.18, 0.18, 12.44, 0.58,
             "八要素同口径底座：版本码率 · 归一化规则 · SIM-o 指标 · 前瞻配置 · 同基线 · 95% CI · SKU 并发 · 日期出处",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=8.2, fontweight=600, text_color=PALETTE["blue"], rounding=0.07)

    return save_concept_png(fig, FIG_DIR / "fig128_concept_four_eval_redlines.png")


def make_fig129_concept_selection_decision_tree() -> Path:
    """REAL Yes/No Branching Flowchart with Diamond Decision Gates (clean orthogonal routing)."""
    fig, ax = setup_canvas(
        (13.2, 6.8), (0, 13.2), (0, 6.8),
        "语音与全模态开源系统选型决策树（硬约束过滤 → Yes / No 分支拍板）",
    )

    # Root entry banner
    draw_box(ax, 2.70, 6.10, 7.80, 0.46,
             "起点：先过硬约束一票否决（四层许可 × 时延红线 × 显存上限 × 预算）",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=8.3, text_color="#FFFFFF", fontweight=600, rounding=0.07)
    draw_arrow(ax, (6.60, 6.06), (6.60, 5.74), color=PALETTE["ink"], lw=1.6)

    # Diamond 1 (Root Decision): Full-Duplex <350 ms?
    draw_diamond(ax, 6.60, 5.14, 3.10, 1.14, "需实时全双工\nTTFA < 350 ms？",
                 fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.45, fontsize=8.3)

    # ---- Left Subtree (D1 -> Yes: Full-Duplex) ----
    ax.plot([5.05, 3.12, 3.12], [5.14, 5.14, 4.44], color=PALETTE["teal"], lw=1.6, zorder=3)
    draw_arrow(ax, (3.12, 4.54), (3.12, 4.34), color=PALETTE["teal"], lw=1.6)
    ax.text(4.08, 5.30, "Yes（实时交互）", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"])

    draw_diamond(ax, 3.12, 3.74, 2.72, 1.12, "端侧离线部署\n内存 ≤ 16 GiB？",
                 fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.4, fontsize=8.1)

    # D2 -> Yes -> Leaf 1 (Edge Realtime — honors Ch 14 four-layer license audit!)
    ax.plot([1.76, 1.36, 1.36], [3.74, 3.74, 1.64], color=PALETTE["teal"], lw=1.5, zorder=3)
    draw_arrow(ax, (1.36, 1.74), (1.36, 1.54), color=PALETTE["teal"], lw=1.5)
    ax.text(1.54, 3.92, "Yes", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 0.12, 0.18, 2.50, 1.36,
             "端侧实时方案 (Gemma 4 / Mimi)\nMiniCPM-o 4.5：\n6.5 GiB 4-bit 权重 / 10–12 GiB\n运行态 (16 GiB 端侧)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, fontsize=7.4)

    # D2 -> No -> D3 (Monthly > 300k min self-host?)
    ax.plot([4.48, 4.74, 4.74], [3.74, 3.74, 2.94], color=PALETTE["rust"], lw=1.5, zorder=3)
    draw_arrow(ax, (4.74, 3.04), (4.74, 2.86), color=PALETTE["rust"], lw=1.5)
    ax.text(4.84, 3.92, "No", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["rust"])

    draw_diamond(ax, 4.74, 2.30, 2.16, 1.06, "月量 > 30 万分\n自建开源？",
                 fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.35, fontsize=8.0)

    # D3 -> Yes -> Leaf 2 (outward orthogonal exit from left tip 3.66 -> Leaf 2 center 3.70!)
    ax.plot([3.66, 3.70, 3.70], [2.30, 2.30, 1.64], color=PALETTE["teal"], lw=1.45, zorder=3)
    draw_arrow(ax, (3.70, 1.74), (3.70, 1.54), color=PALETTE["teal"], lw=1.45)
    ax.text(3.34, 2.46, "Yes", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 2.70, 0.18, 2.04, 1.36,
             "云端自建全双工\nQwen2.5-Omni-7B / 3-Omni\n或 Moshi + Mimi\n(vLLM-Omni 解耦)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=7.4)

    # D3 -> No -> Leaf 3 (outward orthogonal exit from right tip 5.82 -> Leaf 3 center 5.88!)
    ax.plot([5.82, 5.88, 5.88], [2.30, 2.30, 1.64], color=PALETTE["rust"], lw=1.45, zorder=3)
    draw_arrow(ax, (5.88, 1.74), (5.88, 1.54), color=PALETTE["rust"], lw=1.45)
    ax.text(6.14, 2.46, "No", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"])
    draw_box(ax, 4.82, 0.18, 2.12, 1.36,
             "托管实时 API\n低量免运维起步\n严查前缀缓存命中\n" + r"防 $\mathcal{O}(K^2)$ 账单",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.25, fontsize=7.6)

    # ---- Right Subtree (D1 -> No: Dedicated Task) ----
    ax.plot([8.15, 9.96, 9.96], [5.14, 5.14, 4.44], color=PALETTE["rust"], lw=1.6, zorder=3)
    draw_arrow(ax, (9.96, 4.54), (9.96, 4.34), color=PALETTE["rust"], lw=1.6)
    ax.text(9.06, 5.30, "No（专用任务）", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["rust"])

    draw_diamond(ax, 9.96, 3.74, 2.60, 1.12, "核心任务为\n流式 TTS 合成？",
                 fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.4, fontsize=8.1)

    # D4 -> Yes -> D5 (outward exit from left tip 8.66 -> left to 8.24 -> down to D5 top!)
    ax.plot([8.66, 8.24, 8.24], [3.74, 3.74, 2.94], color=PALETTE["teal"], lw=1.5, zorder=3)
    draw_arrow(ax, (8.24, 3.04), (8.24, 2.86), color=PALETTE["teal"], lw=1.5)
    ax.text(8.38, 3.92, "Yes", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["teal"])

    draw_diamond(ax, 8.24, 2.30, 2.16, 1.06, "严格商用许可\nApache / MIT？",
                 fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, fontsize=8.0)

    # D5 -> Yes -> Leaf 4 (straight down from bottom vertex 8.24, 1.77!)
    draw_arrow(ax, (8.24, 1.77), (8.24, 1.54), color=PALETTE["teal"], lw=1.5)
    ax.text(7.92, 1.68, "Yes", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["teal"])
    draw_box(ax, 7.02, 0.18, 2.54, 1.36,
             "商用洁净流式 TTS\nCosyVoice 3-0.5B / Qwen3-TTS\n配潜空间水印 + C2PA (Ch16)\n(零 Emilia-NC 污染)",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, fontsize=7.45)

    # D5 -> No -> NC Warning dead-end box (clean horizontal dashed arrow from right vertex 9.32!)
    draw_arrow(ax, (9.32, 2.30), (9.68, 2.30), color=PALETTE["rust"], lw=1.4, ls="--")
    ax.text(9.50, 2.48, "No", ha="center", va="center", fontsize=7.7, fontweight=600, color=PALETTE["rust"])
    draw_box(ax, 9.72, 1.94, 1.72, 0.72, "NC / 学术模型\n严禁直接商用",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, ls="--", fontsize=7.6, text_color=PALETTE["rust"], fontweight=600)

    # D4 -> No -> Leaf 5 (straight unobstructed drop outside NC box at x=12.16!)
    ax.plot([11.26, 12.16, 12.16], [3.74, 3.74, 1.64], color=PALETTE["plum"], lw=1.55, zorder=3)
    draw_arrow(ax, (12.16, 1.74), (12.16, 1.54), color=PALETTE["plum"], lw=1.55)
    ax.text(11.98, 3.92, "No（转写/说话人分离）", ha="center", va="center", fontsize=7.65, fontweight=600, color=PALETTE["plum"])
    draw_box(ax, 10.22, 0.18, 2.82, 1.36,
             "私有化企业 ASR / 说话人分离\nQwen3-ASR (精度王)\nParakeet-TDT (吞吐王)\nWhisper + pyannote",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, fontsize=7.55)

    return save_concept_png(fig, FIG_DIR / "fig129_concept_selection_decision_tree.png")


GENERATORS = [
    make_fig116_concept_l0_l3_duplex_levels,
    make_fig117_concept_moshi_minicpm_tdm,
    make_fig118_concept_backchannel_vs_bargein,
    make_fig119_concept_gander_dual_brain,
    make_fig120_concept_bargein_rollback_state,
    make_fig121_concept_voice_agent_4tier_qa,
    make_fig122_concept_five_stage_training,
    make_fig123_concept_audio_rl_taxonomy,
    make_fig124_concept_duplexpo_mgrd_windows,
    make_fig125_concept_disaggregated_serving,
    make_fig126_concept_hetero_quant_3subsystems,
    make_fig127_concept_llamacpp_omni_sliding_kv,
    make_fig128_concept_four_eval_redlines,
    make_fig129_concept_selection_decision_tree,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total concept Part-3 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
