#!/usr/bin/env python3
"""Deterministic concept & visual-proof diagrams generator (Part 1: fig88 .. fig103).

Generates all 16 Phase-1 concept/visual-proof diagrams for Chapters 0–4 with
256-color adaptive palette quantization and embedded SHA-256 provenance chunks.
Self-contained: imports only standard libraries, numpy, matplotlib, and Pillow.

Usage (from repository root):
    .venv/bin/python scripts/concept_part1.py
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
SCRIPT_REL = "scripts/concept_part1.py"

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
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "font.size": 9.0,
    })


def save_concept_png(fig: plt.Figure, out_path: Path, script_rel: str = SCRIPT_REL) -> Path:
    """Save figure with 256-color adaptive palette quantization + full provenance metadata."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    script_bytes = (ROOT / script_rel).read_bytes()
    script_sha256 = hashlib.sha256(script_bytes).hexdigest()
    digest16 = script_sha256[:16]
    gen_inputs = {script_rel: script_sha256}
    with Image.open(out_path) as img:
        quantized = img.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("FigureFilename", out_path.name)
        meta.add_text("SourceScript", script_rel)
        meta.add_text("SourceScriptDigest", digest16)
        meta.add_text("SourceScriptSHA256", script_sha256)
        meta.add_text(
            "GeneratorInputs",
            json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")),
        )
        quantized.save(out_path, format="PNG", optimize=True, pnginfo=meta)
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
    pad_x: float = 0.14,
    pad_y: float = 0.12,
    linespacing: float = 1.32,
    fontweight: str = "normal",
    alpha: float = 1.0,
    zorder: int = 3,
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
        alpha=alpha,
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
            fontweight=fontweight,
            zorder=zorder + 1,
            linespacing=linespacing,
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
    fc: str,
    header_h: float = 0.44,
    title_fs: float = 8.0,
    rounding: float = 0.10,
    lw: float = 1.3,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    draw_box(ax, x, y, w, h, "", fc=fc, ec=ec, lw=lw, ls=ls, rounding=rounding, zorder=zorder)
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
        rounding=0.06,
        zorder=zorder + 1,
    )


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#4E5968",
    lw: float = 1.35,
    ls: str = "-",
    rad: float = 0.0,
    head_length: float = 5.6,
    head_width: float = 3.4,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_wave_segment(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_mid: float,
    amp: float,
    color: str,
    *,
    cycles: float = 4.5,
    phase: float = 0.0,
    lw: float = 1.15,
    zorder: int = 5,
) -> None:
    xs = np.linspace(x0, x1, 100)
    u = (xs - x0) / max(x1 - x0, 1e-6)
    env = np.sin(np.pi * u) ** 0.7 * (0.65 + 0.35 * np.sin(2.0 * np.pi * 1.7 * u + phase))
    ys = y_mid + amp * env * np.sin(2.0 * np.pi * cycles * u + phase)
    ax.plot(xs, ys, color=color, lw=lw, zorder=zorder)


def draw_frame_strip(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    n_cells: int,
    fc: str,
    ec: str,
    *,
    gap: float = 0.02,
    alt_fc: str | None = None,
    highlight_idxs: set[int] | None = None,
    zorder: int = 5,
) -> None:
    cell_w = (w - gap * (n_cells - 1)) / n_cells
    for i in range(n_cells):
        cx = x + i * (cell_w + gap)
        fill = alt_fc if (highlight_idxs and i in highlight_idxs and alt_fc) else fc
        ax.add_patch(
            Rectangle((cx, y), cell_w, h, facecolor=fill, edgecolor=ec, linewidth=0.75, zorder=zorder)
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
    ax.set_title(title, fontsize=10.8, color=PALETTE["ink"], pad=10)
    return fig, ax


# ---------------------------------------------------------------------------
# Chapter 0 Concept Diagrams: fig88 .. fig92
# ---------------------------------------------------------------------------

def make_fig88_concept_gate_roadmap() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.35),
        (0, 13.6),
        (0, 5.35),
        "全书四级数学与深度学习关卡阶梯（零先用后定义路线图）",
    )

    gates = [
        (
            0.24,
            "Step 1 · 采样与概率",
            "关卡 1A（第 0 章上）",
            "信号与概率基础",
            "• 奈奎斯特采样与混叠\n• 均匀 PCM / SQNR / dB\n• Softmax、温度与交叉熵\n• $\\mathrm{KL}$ 散度与困惑度 $\\mathrm{PPL}$",
            "支撑：第 1、10、13 章",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            2.92,
            "Step 2 · 时频与注意力",
            "关卡 1B（第 0 章中）",
            "频谱与 Transformer",
            "• STFT、周期 Hann 与 COLA\n• HTK / Slaney 梅尔滤频\n• $1\\mathrm{D}$ 卷积步长与感受野\n• 因果 GQA、KV 显存与 RoPE",
            "支撑：第 2、3、12 章",
            TINTS["teal"],
            PALETTE["teal"],
        ),
        (
            5.60,
            "Step 3 · 离散量化原语",
            "关卡 2a（第 0 章下）",
            "离散量化原语",
            "• VQ-VAE 与直通估计 STE\n• EMA 更新与死码重启\n• 多级残差量化 RVQ\n• 隐式格点量化 FSQ / BSQ",
            "支撑：第 3 章（编解码核心）",
            TINTS["ochre"],
            PALETTE["ochre"],
        ),
        (
            8.28,
            "Step 4 · 对齐与流生成",
            "关卡 2b（第 0 章下）",
            "对齐与流匹配生成",
            "• 多码本延迟调度矩阵\n• $3\\mathrm{D}$ TMRoPE 时钟坐标\n• CTC 前向动态规划 DP\n• OT-CFM 直线 ODE 与 CFG",
            "支撑：第 4～10、17～18 章",
            TINTS["rust"],
            PALETTE["rust"],
        ),
        (
            10.96,
            "Step 5 · 前沿工具箱",
            "关卡 3（附录 C 按需）",
            "前沿进阶专题工具箱",
            "• 音频 RL：GRPO / GSPO\n  与 DiffRO 偏好优化\n• 离散掩码扩散 ELBO\n• FOA 空间球谐与阵列\n• Hessian 量化与 Roofline",
            "支撑：第 11、12、14～16 章",
            TINTS["plum"],
            PALETTE["plum"],
        ),
    ]

    card_w = 2.40
    for idx, (gx, pill, tag, head, body, foot, fc, ec) in enumerate(gates):
        is_optional_card = idx == len(gates) - 1
        # Top step progression pill
        draw_box(
            ax, gx + 0.12, 4.78, card_w - 0.24, 0.36, pill,
            fc=fc, ec=ec, lw=0.95, ls="--" if is_optional_card else "-",
            fontsize=7.3, text_color=ec, rounding=0.07, zorder=3,
        )
        if idx < len(gates) - 1:
            is_opt_conn = idx == len(gates) - 2
            draw_arrow(
                ax, (gx + card_w - 0.08, 4.96), (gates[idx + 1][0] + 0.08, 4.96),
                color=PALETTE["plum"] if is_opt_conn else PALETTE["slate"],
                lw=1.15, ls="--" if is_opt_conn else "-",
                head_length=4.5, head_width=2.8, zorder=4,
            )

        # Main gate card
        draw_header_card(
            ax, gx, 0.24, card_w, 4.38, tag,
            ec=ec, fc=fc, header_h=0.46, title_fs=8.0, rounding=0.11, lw=1.35,
            ls="--" if is_optional_card else "-", zorder=2,
        )
        ax.text(gx + card_w / 2.0, 3.84, head, ha="center", va="center", fontsize=9.0, color=ec, fontweight="semibold", zorder=4)

        # Mini conceptual icon box inside each gate
        ix, iy, iw, ih = gx + 0.14, 2.94, card_w - 0.28, 0.66
        draw_box(ax, ix, iy, iw, ih, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.06, zorder=3)
        if idx == 0:
            # Sampled waveform + probability bars
            draw_wave_segment(ax, ix + 0.08, ix + 1.10, iy + 0.33, 0.20, ec, cycles=2.5, lw=1.1, zorder=5)
            xs_s = np.linspace(ix + 0.18, ix + 1.02, 7)
            u_s = (xs_s - (ix + 0.08)) / 1.02
            ys_s = iy + 0.33 + 0.20 * (np.sin(np.pi * u_s) ** 0.7) * np.sin(2.0 * np.pi * 2.5 * u_s)
            ax.scatter(xs_s, ys_s, color=PALETTE["rust"], s=12, zorder=6)
            for bi, bh in enumerate([0.14, 0.42, 0.24, 0.10]):
                ax.add_patch(Rectangle((ix + 1.24 + bi * 0.20, iy + 0.10), 0.14, bh, facecolor=TINTS["blue"], edgecolor=ec, lw=0.7, zorder=5))
        elif idx == 1:
            # Mini STFT tiles + causal lower triangle
            for r in range(3):
                for c in range(4):
                    ax.add_patch(Rectangle((ix + 0.10 + c * 0.22, iy + 0.10 + r * 0.15), 0.19, 0.12,
                                           facecolor=TINTS["teal"] if (r + c) % 2 == 0 else "#C4E4DC",
                                           edgecolor=ec, lw=0.55, zorder=5))
            for r in range(4):
                for c in range(4):
                    ok = c <= r
                    ax.add_patch(Rectangle((ix + 1.18 + c * 0.20, iy + 0.44 - r * 0.115), 0.17, 0.095,
                                           facecolor=ec if ok else "#E8E4DC", edgecolor=ec if ok else "#C4BEB2",
                                           lw=0.45, alpha=0.85 if ok else 0.7, zorder=5))
        elif idx == 2:
            # Mini residual arrows + FSQ 3x3 lattice
            draw_arrow(ax, (ix + 0.12, iy + 0.14), (ix + 0.62, iy + 0.44), color=PALETTE["blue"], lw=1.3, head_length=4.0, head_width=2.6, zorder=5)
            draw_arrow(ax, (ix + 0.62, iy + 0.44), (ix + 0.94, iy + 0.54), color=PALETTE["teal"], lw=1.3, head_length=4.0, head_width=2.6, zorder=5)
            ax.scatter([ix + 0.96], [iy + 0.55], color=PALETTE["rust"], s=18, zorder=6)
            for gx_i in range(3):
                for gy_i in range(3):
                    ax.scatter([ix + 1.28 + gx_i * 0.30], [iy + 0.14 + gy_i * 0.19], color=ec, s=16, edgecolor="#222222", lw=0.5, zorder=5)
        elif idx == 3:
            # Mini delay staircase + OT-CFM straight vs curved path
            for k in range(3):
                ax.add_patch(Rectangle((ix + 0.10 + k * 0.24, iy + 0.42 - k * 0.15), 0.20, 0.13,
                                       facecolor=ec, edgecolor="#222222", lw=0.5, alpha=0.85, zorder=5))
            tx = np.linspace(0, 1, 25)
            ax.plot(ix + 1.08 + 0.88 * tx, iy + 0.16 + 0.36 * tx + 0.14 * np.sin(2 * np.pi * tx),
                    color=PALETTE["slate"], lw=1.0, ls="--", zorder=5)
            draw_arrow(ax, (ix + 1.08, iy + 0.16), (ix + 1.98, iy + 0.52),
                       color=PALETTE["teal"], lw=1.5, head_length=4.2, head_width=2.6, zorder=6)
        else:
            # Mini RL group bars + roofline curve
            for bi, bh in enumerate([0.16, 0.30, 0.46, 0.24]):
                ax.add_patch(Rectangle((ix + 0.12 + bi * 0.19, iy + 0.10), 0.14, bh,
                                       facecolor=ec if bi == 2 else TINTS["plum"], edgecolor=ec, lw=0.65, zorder=5))
            ax.plot([ix + 1.06, ix + 1.48, ix + 2.00], [iy + 0.14, iy + 0.50, iy + 0.50],
                    color=PALETTE["blue"], lw=1.4, zorder=5)
            ax.scatter([ix + 1.48], [iy + 0.50], color=PALETTE["rust"], s=18, zorder=6)

        # Bullet body card with generous horizontal padding
        draw_box(
            ax, gx + 0.14, 0.98, card_w - 0.28, 1.84, body,
            fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.25,
            text_color=PALETTE["ink"], ha="left", va="center", pad_x=0.10, linespacing=1.40, rounding=0.06, zorder=3,
        )

        # Support chapter footer pill
        draw_box(
            ax, gx + 0.14, 0.38, card_w - 0.28, 0.46, foot,
            fc="#FFFFFF", ec=ec, lw=0.9, fontsize=7.5, text_color=ec, rounding=0.06, zorder=3,
        )

        if idx < len(gates) - 1:
            is_opt_conn = idx == len(gates) - 2
            if is_opt_conn:
                # Dashed on-demand connector into Gate 3 (crisp short dashes + arrowhead)
                x_s = gx + card_w + 0.01
                x_e = gates[idx + 1][0] - 0.01
                ax.plot([x_s, x_e - 0.08], [2.38, 2.38], color=PALETTE["plum"], lw=1.55, ls=(0, (2.2, 1.6)), zorder=5)
                draw_arrow(
                    ax, (x_e - 0.10, 2.38), (x_e, 2.38),
                    color=PALETTE["plum"], lw=1.55, head_length=4.6, head_width=3.0, zorder=5,
                )
            else:
                draw_arrow(
                    ax, (gx + card_w + 0.03, 2.38), (gates[idx + 1][0] - 0.03, 2.38),
                    color=PALETTE["slate"], lw=1.55, zorder=5,
                )

    return save_concept_png(fig, FIG_DIR / "fig88_concept_gate_roadmap.png")


def make_fig89_concept_stft_uncertainty() -> Path:
    fig = plt.figure(figsize=(12.8, 5.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[4.2, 0.62], hspace=0.10, wspace=0.20, top=0.80, bottom=0.04, left=0.03, right=0.97)
    fig.suptitle(
        "Gabor 时频不确定性原理（$\\Delta t \\cdot \\Delta f \\geq \\frac{1}{4\\pi}$）与多分辨率 STFT 动机",
        fontsize=11.0,
        y=0.955,
        color=PALETTE["ink"],
    )

    configs = [
        (
            "(a) 短窗 $N=128\\;(8\\,\\mathrm{ms})$\n时间敏锐 · 频率模糊",
            8,
            3,
            PALETTE["rust"],
            TINTS["rust"],
            0.18,
            "擅长捕捉爆破音 /p/, /t/ 瞬态起音\n但基频谐波混叠，音高难以分辨",
        ),
        (
            "(b) 语音标准窗 $N=400\\;(25\\,\\mathrm{ms})$\n时频折中 · 共振峰平衡",
            4,
            6,
            PALETTE["teal"],
            TINTS["teal"],
            0.42,
            "Whisper / HuBERT / Mel 黄金标准\n兼顾音素转移与第一/二共振峰结构",
        ),
        (
            "(c) 长窗 $N=2048\\;(128\\,\\mathrm{ms})$\n频率极细 · 时间拖尾",
            2,
            12,
            PALETTE["blue"],
            TINTS["blue"],
            0.84,
            "精确分辨窄带谐波与乐器音高\n但瞬态起音在时间轴严重涂抹",
        ),
    ]

    for col_idx, (title, nx, ny, ec, fc, win_frac, note) in enumerate(configs):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.set_xlim(0, 10.2)
        ax.set_ylim(-2.1, 10.4)
        ax.axis("off")

        dx = 8.8 / nx
        dy = 7.4 / ny
        hx, hy = nx // 2, ny // 2
        for ix in range(nx):
            for iy in range(ny):
                highlight = (ix == hx and iy == hy)
                rect = Rectangle(
                    (0.75 + ix * dx, 1.45 + iy * dy),
                    dx * 0.93,
                    dy * 0.90,
                    facecolor=ec if highlight else fc,
                    edgecolor=ec,
                    linewidth=1.15 if highlight else 0.7,
                    alpha=0.90 if highlight else 0.72,
                    zorder=3,
                )
                ax.add_patch(rect)

        # Dimension callouts on highlighted Gabor cell
        cell_x0 = 0.75 + hx * dx
        cell_y0 = 1.45 + hy * dy
        cell_w = dx * 0.93
        cell_h = dy * 0.90
        ax.text(
            cell_x0 + cell_w / 2.0,
            cell_y0 + cell_h / 2.0,
            "$\\Delta t \\times \\Delta f$",
            ha="center",
            va="center",
            fontsize=6.9 if ny == 12 else 7.4,
            color="#FFFFFF",
            fontweight="semibold",
            zorder=5,
        )

        # Mini Hann window shape inset at top right of grid
        wx0, wy0, ww, wh = 6.95, 9.12, 2.65, 0.95
        draw_box(ax, wx0, wy0, ww, wh, "", fc="#FFFFFF", ec=ec, lw=0.8, rounding=0.14, zorder=4)
        u = np.linspace(0, 1, 60)
        w_half = 0.44 * win_frac * ww
        cx_w = wx0 + ww * 0.50
        xs_w = cx_w - w_half + 2.0 * w_half * u
        ys_w = wy0 + 0.14 + 0.38 * (0.5 - 0.5 * np.cos(2.0 * np.pi * u))
        ax.plot([wx0 + 0.14, wx0 + ww - 0.14], [wy0 + 0.14, wy0 + 0.14], color=PALETTE["line"], lw=0.7, zorder=4)
        ax.fill_between(xs_w, wy0 + 0.14, ys_w, color=fc, alpha=0.85, zorder=5)
        ax.plot(xs_w, ys_w, color=ec, lw=1.2, zorder=6)
        ax.text(wx0 + ww / 2.0, wy0 + 0.78, "Hann 窗宽", ha="center", va="center", fontsize=6.6, color=ec, zorder=6)

        # Axes arrows
        draw_arrow(ax, (0.65, 1.30), (9.85, 1.30), color=PALETTE["ink"], lw=1.15, zorder=5)
        draw_arrow(ax, (0.65, 1.30), (0.65, 9.35), color=PALETTE["ink"], lw=1.15, zorder=5)
        ax.text(9.80, 0.78, "时间 $t$", ha="right", va="center", fontsize=8.2, color=PALETTE["ink"])
        ax.text(0.65, 9.75, "频率 $f$", ha="left", va="center", fontsize=8.2, color=PALETTE["ink"])

        # Uncertainty area badge
        ax.text(
            5.15,
            0.35,
            "单格面积 $\\Delta t \\cdot \\Delta f \\geq \\frac{1}{4\\pi}$（恒定下界）",
            ha="center",
            va="center",
            fontsize=7.6,
            color=ec,
        )
        draw_box(
            ax, 0.55, -1.95, 9.25, 1.65, note,
            fc=PALETTE["bg"], ec=ec, lw=0.95, fontsize=7.8, rounding=0.14, zorder=3,
        )
        ax.set_title(title, fontsize=9.4, pad=7, color=PALETTE["ink"])

    ax_bot = fig.add_subplot(gs[1, :])
    ax_bot.set_xlim(0, 12.8)
    ax_bot.set_ylim(0, 1.0)
    ax_bot.axis("off")
    draw_box(
        ax_bot,
        0.06,
        0.12,
        12.68,
        0.78,
        "多分辨率 STFT（MR-STFT）工程启示：神经声码器（EnCodec / DAC / BigVGAN / Mimi）同时叠加多组窗长 $N \\in \\{128, 256, 512, 1024, 2048\\}$，兼顾瞬态清晰度与窄带谐波精度",
        fc=PALETTE["bg"],
        ec=PALETTE["teal"],
        lw=1.05,
        fontsize=8.1,
        text_color=PALETTE["teal"],
        rounding=0.08,
    )

    return save_concept_png(fig, FIG_DIR / "fig89_concept_stft_uncertainty.png")


def make_fig90_concept_causal_gqa() -> Path:
    fig, ax = setup_canvas(
        (13.2, 5.15),
        (0, 13.2),
        (0, 5.15),
        "因果自注意力掩码、分组查询注意力（GQA）与增量 KV Cache 机制",
    )

    # Panel (a): 5x5 Causal Mask
    draw_header_card(
        ax, 0.20, 0.25, 3.85, 4.62,
        "(a) 因果掩码 $M_{\\mathrm{causal}}$（禁偷看未来）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.0, zorder=2,
    )
    cell = 0.54
    x0, y0 = 0.88, 1.15
    for r in range(5):
        ax.text(x0 - 0.16, y0 + (4 - r) * cell + cell / 2, f"$q_{r+1}$", ha="right", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)
        ax.text(x0 + r * cell + cell / 2, y0 + 5 * cell + 0.12, f"$k_{r+1}$", ha="center", va="bottom", fontsize=8.0, color=PALETTE["ink"], zorder=5)
        for c in range(5):
            allowed = c <= r
            is_diag = c == r
            fc = "#BCE2D9" if is_diag else (TINTS["teal"] if allowed else "#EAE6DD")
            ec = PALETTE["teal"] if allowed else "#C2BCAE"
            rect = Rectangle(
                (x0 + c * cell, y0 + (4 - r) * cell),
                cell * 0.90,
                cell * 0.90,
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.15 if is_diag else 0.8,
                zorder=4,
            )
            ax.add_patch(rect)
            ax.text(
                x0 + c * cell + cell * 0.45,
                y0 + (4 - r) * cell + cell * 0.45,
                "$0$" if allowed else "$-\\infty$",
                ha="center",
                va="center",
                fontsize=7.8,
                color=PALETTE["teal"] if allowed else PALETTE["muted"],
                fontweight="semibold" if is_diag else "normal",
                zorder=5,
            )
    draw_box(
        ax, 0.40, 0.42, 3.45, 0.52,
        "时间步 $t$ 仅聚合历史 $1\\dots t$，屏蔽 $j > t$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6, text_color=PALETTE["teal"], rounding=0.06, zorder=4,
    )

    # Panel (b): GQA grouping (H_q = 8 sharing H_kv = 2)
    draw_header_card(
        ax, 4.28, 0.25, 4.44, 4.62,
        "(b) GQA 分组共享（$H_q=8$ 共享 $H_{\\mathrm{kv}}=2$）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.0, zorder=2,
    )
    ax.text(6.50, 4.10, "8 个独立查询头（Query Heads）", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
    for i in range(8):
        col = PALETTE["blue"] if i < 4 else PALETTE["rust"]
        tfc = TINTS["blue"] if i < 4 else TINTS["rust"]
        qx = 4.48 + i * 0.505
        draw_box(ax, qx, 3.30, 0.43, 0.56, f"$Q_{i+1}$", fc=tfc, ec=col, lw=0.95, fontsize=7.6, rounding=0.05, zorder=4)
        # Spread target landing points slightly along top edge of each shared KV card
        local_idx = i if i < 4 else i - 4
        base_x = 4.92 if i < 4 else 6.96
        target_x = base_x + local_idx * 0.36
        draw_arrow(
            ax, (qx + 0.215, 3.26), (target_x, 2.38),
            color=col, lw=1.0, head_length=4.5, head_width=2.8, zorder=5,
        )
    draw_box(
        ax, 4.60, 1.62, 1.72, 0.72,
        "共享 KV 组 1\n$(K_1, V_1)$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=8.0, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 6.66, 1.62, 1.72, 0.72,
        "共享 KV 组 2\n$(K_2, V_2)$",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, fontsize=8.0, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 4.50, 0.42, 4.00, 0.92,
        "KV 显存压缩倍率 $= H_q / H_{\\mathrm{kv}} = 4\\times$\n总字节 $= 2 \\cdot L \\cdot B \\cdot H_{\\mathrm{kv}} \\cdot S \\cdot d_h \\cdot b$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.75, text_color=PALETTE["teal"], rounding=0.07, zorder=4,
    )

    # Panel (c): Incremental KV Cache step (clean non-overlapping routing)
    draw_header_card(
        ax, 8.95, 0.25, 4.05, 4.62,
        "(c) 自回归增量 KV Cache 复用",
        ec=PALETTE["ochre"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.0, zorder=2,
    )
    draw_box(
        ax, 9.18, 3.55, 3.60, 0.62,
        "新输入单步 token $x_t \\to (q_t, k_t, v_t)$",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=7.9, rounding=0.07, zorder=4,
    )

    # Dedicated left rail for q_t (completely outside cached KV box!)
    draw_arrow(ax, (9.42, 3.51), (9.42, 1.50), color=PALETTE["blue"], lw=1.55, zorder=5)
    draw_box(
        ax, 9.14, 2.38, 0.56, 0.38, "$q_t$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.9, text_color=PALETTE["blue"], rounding=0.05, zorder=6,
    )

    # Historical cached KV slots + newly appended slot
    draw_box(
        ax, 9.86, 2.02, 1.92, 1.00, "",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, rounding=0.07, zorder=4,
    )
    ax.text(10.82, 2.82, "已缓存历史 $K_{1:t-1}, V_{1:t-1}$", ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], zorder=5)
    draw_frame_strip(ax, 10.00, 2.18, 1.64, 0.40, 5, "#FFFFFF", PALETTE["slate"], gap=0.04, zorder=5)

    draw_box(
        ax, 11.88, 2.02, 0.90, 1.00,
        "追加\n$k_t, v_t$",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.6, text_color=PALETTE["rust"], rounding=0.07, zorder=4,
    )

    # Arrow from x_t to appended (k_t, v_t)
    draw_arrow(ax, (12.33, 3.51), (12.33, 3.06), color=PALETTE["rust"], lw=1.35, zorder=5)
    ax.text(12.20, 3.28, "$k_t, v_t$", ha="right", va="center", fontsize=7.3, color=PALETTE["rust"], zorder=6)

    # Bracket / arrow from full cache [K_{1:t}, V_{1:t}] down to attention output
    ax.plot([9.94, 12.70], [1.88, 1.88], color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.plot([9.94, 9.94], [1.88, 1.96], color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.plot([12.70, 12.70], [1.88, 1.96], color=PALETTE["teal"], lw=1.15, zorder=5)
    draw_arrow(ax, (11.32, 1.88), (11.32, 1.50), color=PALETTE["teal"], lw=1.45, zorder=5)
    ax.text(11.46, 1.68, "$K_{1:t}, V_{1:t}$", ha="left", va="center", fontsize=7.3, color=PALETTE["teal"], zorder=6)

    draw_box(
        ax, 9.18, 0.42, 3.60, 1.02,
        "增量注意力：$q_t K_{1:t}^{\\top} \\to h_t$\n单步复杂度 $O(t)$ 替代全量重算 $O(t^2)$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.8, rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig90_concept_causal_gqa.png")


def make_fig91_concept_rvq_fsq_geometry() -> Path:
    fig = plt.figure(figsize=(12.6, 5.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 0.72], hspace=0.34, wspace=0.22, top=0.83, bottom=0.04, left=0.06, right=0.97)
    fig.suptitle(
        "离散音频量化的两种几何哲学：显式残差逼近 (RVQ) vs. 隐式整数格点 (FSQ)",
        fontsize=11.0,
        y=0.96,
        color=PALETTE["ink"],
    )

    # (a) 2D RVQ residual shrinking vector diagram with soft Voronoi cells
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.3, 4.4)
    ax.set_ylim(-0.3, 3.85)
    ax.set_facecolor(PALETTE["bg"])

    c1 = np.array([[0.7, 0.6], [2.4, 1.4], [0.9, 2.9], [3.5, 2.9]])
    # Soft Voronoi partition shading + dashed Voronoi boundaries
    vx = np.linspace(-0.3, 4.4, 240)
    vy = np.linspace(-0.3, 3.85, 220)
    XX, YY = np.meshgrid(vx, vy)
    dists = np.stack([(XX - cx) ** 2 + (YY - cy) ** 2 for cx, cy in c1], axis=0)
    vor = np.argmin(dists, axis=0)
    vor_colors = matplotlib.colors.ListedColormap(["#F3EFE6", "#EBF3F7", "#F2EEF5", "#F7F1E5"])
    ax.imshow(vor, extent=(-0.3, 4.4, -0.3, 3.85), origin="lower", cmap=vor_colors, alpha=0.85, aspect="auto", zorder=0)
    ax.contour(XX, YY, vor, levels=[0.5, 1.5, 2.5], colors="#B5AEA0", linestyles="--", linewidths=0.9, zorder=1)

    ax.grid(True, color="#DDD7C8", linestyle=":", linewidth=0.55, zorder=1)
    ax.set_xlabel("潜空间维度 $z_1$", fontsize=8.8)
    ax.set_ylabel("潜空间维度 $z_2$", fontsize=8.8)
    ax.set_title("(a) 多级残差向量量化 (RVQ)：逐级缩小误差半径", fontsize=9.6, pad=7)

    ax.scatter(c1[:, 0], c1[:, 1], color=PALETTE["slate"], marker="x", s=60, lw=1.6, zorder=4, label="第 1 级码本向量 $e_{1,k}$")
    z = np.array([3.35, 2.45])
    e1 = np.array([2.4, 1.4])
    e2_end = np.array([3.15, 2.25])
    e3_end = np.array([3.32, 2.42])

    ax.scatter([z[0]], [z[1]], color=PALETTE["rust"], s=88, zorder=7, edgecolor="#111111", lw=0.9, label="真实连续潜向量 $z_e$")
    draw_arrow(ax, (0.02, 0.02), tuple(e1), color=PALETTE["blue"], lw=2.1, zorder=5)
    draw_arrow(ax, tuple(e1), tuple(e2_end), color=PALETTE["teal"], lw=2.1, zorder=5)
    draw_arrow(ax, tuple(e2_end), tuple(e3_end), color=PALETTE["ochre"], lw=2.0, head_length=4.5, head_width=2.8, zorder=6)

    ax.add_patch(Circle(tuple(e1), float(np.linalg.norm(z - e1)), fill=False, edgecolor=PALETTE["blue"], linestyle=":", lw=1.1, zorder=3))
    ax.add_patch(Circle(tuple(e2_end), float(np.linalg.norm(z - e2_end)), fill=False, edgecolor=PALETTE["teal"], linestyle=":", lw=1.1, zorder=3))

    ax.text(
        1.14, 0.42, "$q_1 = e_1$（粗语义/基频）", color=PALETTE["blue"], fontsize=8.0, zorder=6,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
    )
    ax.text(
        2.82, 1.50, "$q_2 = e_2$（残差细节）", color=PALETTE["teal"], fontsize=8.0, zorder=6,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
    )
    ax.text(3.48, 2.12, "$q_3$", color=PALETTE["ochre"], fontsize=8.2, fontweight="semibold", zorder=6)
    ax.annotate(
        "$z_e \\approx q_1 + q_2 + q_3$",
        xy=tuple(z),
        xytext=(1.35, 3.30),
        fontsize=8.4,
        color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFFFF", "edgecolor": PALETTE["rust"], "lw": 0.85},
        zorder=8,
    )
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # (b) 2D FSQ implicit integer lattice L = [5, 5] => 25 codes (completely unobstructed!)
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(-2.65, 2.65)
    ax.set_ylim(-2.65, 2.75)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlabel("有界坐标 $\\mathrm{round}(2\\tanh(z_1)) \\in \\{-2,-1,0,1,2\\}$", fontsize=8.5)
    ax.set_ylabel("有界坐标 $\\mathrm{round}(2\\tanh(z_2))$", fontsize=8.5)
    ax.set_title("(b) 有限标量量化 (FSQ)：隐式笛卡尔格点零死码", fontsize=9.6, pad=7)

    # Highlight Voronoi cells of the 3 snapped sample points
    samples = [(-1.35, 1.28, -1, 1), (0.72, -1.70, 1, -2), (1.82, 0.35, 2, 0)]
    for _, _, tx, ty in samples:
        ax.add_patch(Rectangle((tx - 0.5, ty - 0.5), 1.0, 1.0, facecolor=TINTS["rust"], edgecolor="none", alpha=0.65, zorder=1))

    for v in [-1.5, -0.5, 0.5, 1.5]:
        ax.axvline(v, color="#CEC7B8", linestyle="-", linewidth=0.9, zorder=2)
        ax.axhline(v, color="#CEC7B8", linestyle="-", linewidth=0.9, zorder=2)

    gx, gy = np.meshgrid([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2])
    ax.scatter(
        gx.ravel(), gy.ravel(), color=PALETTE["teal"], s=58, edgecolor="#111111", lw=0.8,
        zorder=4, label="隐式格点（$L_1 \\times L_2 = 25$ 码字）",
    )
    for idx_s, (sx, sy, tx, ty) in enumerate(samples):
        ax.scatter(
            [sx], [sy], color=PALETTE["rust"], marker="o", s=52, edgecolor="#FFFFFF", lw=0.7,
            zorder=5, label="连续点四舍五入吸附" if idx_s == 0 else None,
        )
        draw_arrow(ax, (sx, sy), (tx, ty), color=PALETTE["rust"], lw=1.35, head_length=4.8, head_width=3.0, zorder=6)

    ax.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # Dedicated unobstructed takeaway cards below both panels
    ax_f0 = fig.add_subplot(gs[1, 0])
    ax_f0.set_xlim(0, 10)
    ax_f0.set_ylim(0, 1)
    ax_f0.axis("off")
    draw_box(
        ax_f0, 0.05, 0.08, 9.90, 0.84,
        "RVQ 机制：显式查表 + 逐级残差叠加；依赖 EMA / 死码重启维持码本利用率，支持变码率截断",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.6, text_color=PALETTE["blue"], rounding=0.10,
    )

    ax_f1 = fig.add_subplot(gs[1, 1])
    ax_f1.set_xlim(0, 10)
    ax_f1.set_ylim(0, 1)
    ax_f1.axis("off")
    draw_box(
        ax_f1, 0.05, 0.08, 9.90, 0.84,
        "FSQ 机制：零显式码本参数 · 零 EMA 超参 · 词表 $|V| = \\prod_d \\, L_d$（如 $3^8=6{,}561,\\; 4^8=65{,}536$）",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.6, text_color=PALETTE["teal"], rounding=0.10,
    )

    return save_concept_png(fig, FIG_DIR / "fig91_concept_rvq_fsq_geometry.png")


def make_fig92_concept_otcfm_vs_diffusion() -> Path:
    fig, ax = setup_canvas(
        (13.2, 5.10),
        (0, 13.2),
        (0, 5.10),
        "最优传输条件流匹配 (OT-CFM) 直线路径 vs. 弯曲扩散路径与 CFG 引导",
    )

    # Left main panel card
    draw_header_card(
        ax, 0.20, 0.22, 9.05, 4.62,
        "(a) 概率流轨迹对比：OT-CFM 恒速直线流 vs. VP-SDE 弯曲随机扩散",
        ec=PALETTE["teal"], fc="#FFFFFF", header_h=0.44, title_fs=8.1, zorder=2,
    )

    # Source Gaussian cloud (left)
    ax.add_patch(Ellipse((1.58, 2.15), 1.85, 2.48, facecolor=TINTS["slate"], edgecolor=PALETTE["slate"], lw=1.25, ls="--", zorder=3))
    rng = np.random.default_rng(7)
    gx = 1.52 + rng.normal(0, 0.34, 16)
    gy = 2.15 + rng.normal(0, 0.48, 16)
    ax.scatter(gx, gy, color=PALETTE["slate"], s=14, alpha=0.42, zorder=4)
    ax.text(1.58, 3.84, "先验高斯噪声\n$p_0 = \\mathcal{N}(0, I)\\;(\\tau=0)$",
            ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], zorder=5)

    # Target conditional acoustic distribution (top right)
    ax.add_patch(Ellipse((7.78, 3.16), 2.28, 1.32, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.3, zorder=3))
    ax.text(8.02, 3.22, "条件目标声学分布\n$p_1(x \\mid c)$\n（文本 + 音色）",
            ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], linespacing=1.28, zorder=5)

    # Unconditional mean mode (bottom right)
    ax.add_patch(Ellipse((7.78, 1.15), 2.22, 1.05, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.15, ls="--", zorder=3))
    ax.text(7.78, 1.15, "无条件平均模态\n$p_1(x \\mid \\emptyset)$",
            ha="center", va="center", fontsize=7.8, color=PALETTE["ochre"], linespacing=1.30, zorder=5)

    # Shared endpoints: x0 inside Gaussian cloud, x1 on left boundary of target cloud (zero text overlap!)
    x0_pt = (2.02, 2.02)
    x1_pt = (6.80, 3.04)
    ax.scatter([x0_pt[0]], [x0_pt[1]], color=PALETTE["ink"], s=48, edgecolor="#FFFFFF", lw=0.8, zorder=7)
    ax.text(1.86, 1.72, "$x_0$", ha="center", va="center", fontsize=8.2, color=PALETTE["ink"], fontweight="semibold", zorder=7)
    ax.scatter([x1_pt[0]], [x1_pt[1]], color=PALETTE["teal"], s=58, edgecolor="#111111", lw=0.9, zorder=7)
    ax.text(6.46, 3.36, "$x_1$", ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight="semibold", zorder=7)

    # Curved VP-SDE stochastic trajectory arcing strictly ABOVE straight line
    t = np.linspace(0, 1, 90)
    cx = x0_pt[0] + (x1_pt[0] - x0_pt[0]) * t
    cy = (
        x0_pt[1]
        + (x1_pt[1] - x0_pt[1]) * t
        + 0.88 * np.sin(np.pi * t)
        + 0.22 * np.sin(3.0 * np.pi * t) * np.sin(np.pi * t)
    )
    ax.plot(cx, cy, color=PALETTE["rust"], linestyle="--", linewidth=2.0, zorder=5)
    ax.scatter(cx[10::12], cy[10::12], color=PALETTE["rust"], s=24, edgecolor="#FFFFFF", lw=0.5, zorder=6)
    draw_box(
        ax, 2.86, 3.74, 3.92, 0.48,
        "VP-SDE 弯曲扩散路径（需 $20$–$50$ 步求解）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.7, text_color=PALETTE["rust"], rounding=0.06, zorder=6,
    )

    # Straight OT-CFM trajectory (unobstructed!)
    draw_arrow(ax, x0_pt, (x1_pt[0] - 0.08, x1_pt[1] - 0.02), color=PALETTE["teal"], lw=2.5, head_length=6.2, head_width=3.8, zorder=6)
    for frac in [0.25, 0.50, 0.75]:
        px = x0_pt[0] + frac * (x1_pt[0] - x0_pt[0])
        py = x0_pt[1] + frac * (x1_pt[1] - x0_pt[1])
        ax.scatter([px], [py], color=PALETTE["teal"], edgecolor="#FFFFFF", lw=0.9, s=48, zorder=7)

    # Clean callout box BELOW straight line + short dotted leader (zero collision!)
    draw_box(
        ax, 2.52, 0.44, 3.92, 0.94,
        "OT-CFM 直线流：$x_\\tau = (1-\\tau)x_0 + \\tau x_1$\n恒定目标速度场：$u_\\tau = x_1 - x_0$（$2$–$10$ 步收敛）",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.65, text_color=PALETTE["teal"], rounding=0.07, zorder=6,
    )
    ax.plot([4.42, 4.42], [1.40, 2.44], color=PALETTE["teal"], lw=1.1, ls=":", zorder=5)

    # Right sub-panel: CFG vector geometry
    draw_header_card(
        ax, 9.48, 0.22, 3.52, 4.62,
        "(b) CFG 无分类器引导几何",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.1, zorder=2,
    )
    origin = (9.96, 1.48)
    v_u = (11.72, 1.88)
    v_c = (11.34, 2.86)
    v_cfg = (10.94, 3.88)

    draw_arrow(ax, origin, v_u, color=PALETTE["ochre"], lw=1.9, zorder=5)
    draw_arrow(ax, origin, v_c, color=PALETTE["teal"], lw=1.9, zorder=5)
    # Offset dotted difference vector slightly to avoid overlapping arrowheads
    ax.plot([v_u[0], v_c[0]], [v_u[1], v_c[1]], color=PALETTE["slate"], lw=1.2, ls=":", zorder=4)
    ax.plot([v_c[0], v_cfg[0]], [v_c[1], v_cfg[1]], color=PALETTE["rust"], lw=1.2, ls=":", zorder=4)
    draw_arrow(ax, origin, v_cfg, color=PALETTE["rust"], lw=2.3, zorder=6)

    ax.scatter([origin[0]], [origin[1]], color=PALETTE["ink"], s=28, zorder=7)
    ax.text(11.82, 1.80, "$v_{\\mathrm{uncond}}$", ha="left", va="center", fontsize=8.0, color=PALETTE["ochre"], zorder=6)
    ax.text(11.50, 2.86, "$v_{\\mathrm{cond}}$", ha="left", va="center", fontsize=8.0, color=PALETTE["teal"], zorder=6)
    ax.text(11.12, 3.88, "$v_{\\mathrm{cfg}}$\n$(w > 1)$", ha="left", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=6)
    ax.text(11.78, 2.38, "$v_c - v_u$", ha="left", va="center", fontsize=7.3, color=PALETTE["slate"], zorder=6)

    draw_box(
        ax, 9.68, 0.42, 3.12, 0.84,
        "$v_{\\mathrm{cfg}} = v_u + w(v_c - v_u)$\n过大 $w$ 引发声学过饱和失真",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.6, text_color=PALETTE["ink"], rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig92_concept_otcfm_vs_diffusion.png")


# ---------------------------------------------------------------------------
# Chapter 1 Concept Diagrams: fig93 .. fig94
# ---------------------------------------------------------------------------

def make_fig93_concept_five_model_boundaries() -> Path:
    fig, ax = setup_canvas(
        (13.2, 5.55),
        (0, 13.2),
        (0, 5.55),
        "五大核心概念的严格模态与系统边界（ALM · SLM · SDM · OLM · Voice Agent）",
    )

    # Outer system boundary: Voice Agent
    draw_box(ax, 0.20, 0.20, 12.80, 5.15, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.65, ls="--", rounding=0.16, zorder=1)
    draw_box(
        ax, 0.40, 4.74, 12.40, 0.46,
        "5. Voice Agent（系统级架构）= 模型内核 + WebRTC / AEC 传输 + 轮次/打断控制 + 外部工具 $U_{\\mathrm{tool}}$ + 记忆与安全护栏",
        fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.07, zorder=3,
    )

    # Left side: OLM superset containing ALM, SLM, SDM
    draw_box(ax, 0.42, 0.42, 8.10, 4.14, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.45, rounding=0.13, zorder=2)
    ax.text(
        4.47, 4.30,
        "4. OLM 全模态语言模型（输入 $T \\cup A \\cup I \\cup V \\to$ 多模态输出）",
        ha="center", va="center", fontsize=8.8, color=PALETTE["blue"], fontweight="semibold", zorder=4,
    )
    ax.text(
        4.47, 3.98,
        "代表：GPT-4o · Gemini 2.5/3.x · Qwen2.5/3/3.5-Omni · MiniCPM-o 4.5 · Ming-Omni",
        ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=4,
    )

    # ALM box inside OLM
    draw_box(ax, 0.68, 0.64, 7.58, 3.12, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.11, zorder=3)
    ax.text(
        4.47, 3.50,
        "1. ALM / LALM 通用音频语言模型（声学 $A = S \\cup M \\cup E$：语音 · 音乐 · 环境音）",
        ha="center", va="center", fontsize=8.4, color=PALETTE["teal"], fontweight="semibold", zorder=4,
    )
    ax.text(
        4.47, 3.19,
        "代表：SALMONN · Qwen2-Audio · Audio Flamingo 3 · Kimi-Audio · DIFFA-2",
        ha="center", va="center", fontsize=7.45, color=PALETTE["muted"], zorder=4,
    )

    # SLM box inside ALM
    draw_header_card(
        ax, 0.94, 0.86, 3.30, 2.08,
        "2. SLM 语音语言模型",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.40, title_fs=8.1, rounding=0.09, zorder=4,
    )
    ax.text(
        2.59, 1.62,
        "聚焦人类口语 $S\\,(+T)$\n• 纯语音：GSLM / TWIST\n• 语音-文本联合：\n  Spirit-LM / GLM-4-Voice",
        ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )

    # SDM box bridging SLM & real-time full-duplex
    draw_header_card(
        ax, 4.70, 0.86, 3.30, 2.08,
        "3. SDM 口语对话模型",
        ec=PALETTE["plum"], fc=TINTS["plum"], header_h=0.40, title_fs=8.1, rounding=0.09, zorder=4,
    )
    ax.text(
        6.35, 1.62,
        "双流交互 $S^{(\\mathrm{usr})} \\leftrightarrow S^{(\\mathrm{sys})}$\n显式建模停顿 / 回馈词 / 打断\n• 半双工：LLaMA-Omni\n• 全双工：Moshi / PersonaPlex",
        ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )
    draw_arrow(ax, (4.27, 1.88), (4.66, 1.88), color=PALETTE["plum"], lw=1.4, zorder=6)

    # Right side: L0-L3 Full-Duplex Control Hierarchy (clean header + zero overlap!)
    draw_header_card(
        ax, 8.78, 0.42, 4.02, 4.14,
        "全双工控制层级（$L_0 \\to L_3$）",
        ec=PALETTE["slate"], fc="#FFFFFF", header_h=0.44, title_fs=8.3, rounding=0.11, zorder=2,
    )
    levels = [
        (3.30, "$L_0$ 外置控制器", "外部 VAD / 端点脚本截断播放\n（级联 LiveKit / Pipecat）", TINTS["slate"], PALETTE["slate"]),
        (2.38, "$L_1$ 隐状态侧车分类头", "读取 LLM 隐态判别继续 / 让麦\n（Freeze-Omni, MinMo）", TINTS["ochre"], PALETTE["ochre"]),
        (1.46, "$L_2$ token 级时钟同步", "双流并行或时间片交错原生交互\n（Moshi, MiniCPM-o 4.5 TDM）", TINTS["teal"], PALETTE["teal"]),
        (0.54, "$L_3$ 共享连续潜态（前沿）", "无离散切分的连续双流共演化\n（探索中，尚无量产系统）", TINTS["plum"], PALETTE["plum"]),
    ]
    for idx_l, (ly, ltitle, ldesc, lfc, lec) in enumerate(levels):
        draw_box(
            ax, 8.98, ly, 3.62, 0.66,
            f"{ltitle}\n{ldesc}",
            fc=lfc, ec=lec, lw=1.0, fontsize=7.3, rounding=0.07, linespacing=1.24, zorder=4,
        )
        if idx_l < len(levels) - 1:
            draw_arrow(
                ax, (10.79, ly - 0.04), (10.79, levels[idx_l + 1][0] + 0.70),
                color=PALETTE["slate"], lw=1.1, head_length=3.6, head_width=2.4, zorder=5,
            )

    return save_concept_png(fig, FIG_DIR / "fig93_concept_five_model_boundaries.png")


def make_fig94_concept_six_paradigms_io() -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.85))
    fig.subplots_adjust(wspace=0.11, hspace=0.20, top=0.90, bottom=0.03, left=0.02, right=0.98)
    fig.suptitle("语音、音频与全模态语言模型六大架构范式（A～F）输入输出流对比", fontsize=11.4, y=0.962, color=PALETTE["ink"])

    cards = [
        (
            "范式 A：级联管线（ASR → LLM → TTS）",
            PALETTE["slate"],
            TINTS["slate"],
            [
                ("波形 $x$", TINTS["white"], "-"),
                ("ASR\n文本瓶颈", TINTS["slate"], "--"),
                ("文本 LLM\n(零语音税)", TINTS["blue"], "-"),
                ("TTS\n声码器", TINTS["ochre"], "-"),
            ],
            "I/O：$S \\to w_{\\mathrm{in}} \\to w_{\\mathrm{out}} \\to S$\n优势：文本推理无损、模块可热替换\n短板：丢弃副语言，TTFA $700$–$1500\\,\\mathrm{ms}$",
        ),
        (
            "范式 B：连续编码器 + 适配器 → LLM",
            PALETTE["blue"],
            TINTS["blue"],
            [
                ("Mel / 波形", TINTS["white"], "-"),
                ("连续编码器\nWhisper / AuT", TINTS["blue"], "-"),
                ("投影降采样\n$12.5\\,\\mathrm{Hz}$", TINTS["teal"], "-"),
                ("文本 LLM\n仅输出文本", TINTS["slate"], "-"),
            ],
            "I/O：$A \\times T \\to T$（理解专用）\n代表：SALMONN, Qwen2-Audio, AF3\n短板：仅文本输出，无法原生发声",
        ),
        (
            "范式 C：单流 / 交错离散 token AR",
            PALETTE["ochre"],
            TINTS["ochre"],
            [
                ("单码本\nTokenizer", TINTS["ochre"], "-"),
                ("共享词表\n$V_{\\mathrm{txt}} \\cup V_{\\mathrm{aud}}$", TINTS["ochre"], "-"),
                ("单一解码器\n因果 AR", TINTS["blue"], "-"),
                ("流匹配\n声码器", TINTS["teal"], "-"),
            ],
            "I/O：$S \\cup T \\to S \\cup T$\n代表：Spirit-LM, GLM-4-Voice, Kimi\n权衡：架构极简，但单码本丢细声学",
        ),
        (
            "范式 D：多流延迟 / RQ-Transformer",
            PALETTE["plum"],
            TINTS["plum"],
            [
                ("Mimi 8-RVQ\n$12.5\\,\\mathrm{Hz}$", TINTS["plum"], "-"),
                ("时间主干\n$7\\mathrm{B}\\;(80\\,\\mathrm{ms})$", TINTS["blue"], "-"),
                ("深度子网\n$6\\mathrm{L}$ ($Q$ 微步)", TINTS["plum"], "-"),
                ("因果直解\n实时波形", TINTS["teal"], "-"),
            ],
            "I/O：双流 $S^{(\\mathrm{usr})} \\leftrightarrow (T, S^{(\\mathrm{sys})})$\n代表：MusicGen, Moshi, MiMo-Audio\n优势：原生 $L_2$ 全双工，$\\sim 200\\,\\mathrm{ms}$ 延迟",
        ),
        (
            "范式 E：解耦 Thinker–Talker（2026 主流）",
            PALETTE["teal"],
            TINTS["teal"],
            [
                ("AuT + SigLIP\n3D TMRoPE", TINTS["teal"], "-"),
                ("Thinker\nMoE 推理", TINTS["blue"], "-"),
                ("隐态桥接\nTalker + MTP", TINTS["teal"], "-"),
                ("Code2Wav\n$234\\,\\mathrm{ms}$", TINTS["ochre"], "-"),
            ],
            "I/O：$T \\cup A \\cup I \\cup V \\to$ 流式 $T + S$\n代表：Qwen2.5/3/3.5-Omni, MiniCPM-o\n优势：解耦防语音税，兼顾推理与低延迟",
        ),
        (
            "范式 F：连续潜空间 / 离散扩散混合",
            PALETTE["rust"],
            TINTS["rust"],
            [
                ("连续 VAE /\n离散掩码", TINTS["rust"], "-"),
                ("AR + DiT 或\n双向 dLLM", TINTS["rust"], "-"),
                ("流匹配 ODE\n并行去噪", TINTS["ochre"], "-"),
                ("无量化\n高保真波形", TINTS["teal"], "-"),
            ],
            "I/O：$A \\times T \\to A \\times T$（支持编辑补全）\n代表：VibeVoice, VoxCPM2, DIFFA-2\n权衡：零 VQ 失真，流式定长具挑战",
        ),
    ]

    for ax, (title, ec, _fc, nodes, foot) in zip(axes.flat, cards):
        ax.set_xlim(0, 10.8)
        ax.set_ylim(0, 5.45)
        ax.axis("off")

        # Card shell + crisp solid header bar
        draw_header_card(
            ax, 0.08, 0.08, 10.64, 5.28, title,
            ec=ec, fc="#FFFFFF", header_h=0.62, title_fs=8.2, rounding=0.14, lw=1.35, zorder=2,
        )

        # 4 spacious inner pipeline boxes with generous horizontal padding
        node_w = 2.16
        node_gap = 0.50
        start_x = 0.33
        for i, (ntxt, nfc, nls) in enumerate(nodes):
            nx = start_x + i * (node_w + node_gap)
            draw_box(
                ax, nx, 2.52, node_w, 1.68, ntxt,
                fc=nfc, ec=ec, lw=1.05, ls=nls, fontsize=7.2, rounding=0.09, linespacing=1.35, zorder=4,
            )
            if i < len(nodes) - 1:
                next_x = start_x + (i + 1) * (node_w + node_gap)
                draw_arrow(
                    ax, (nx + node_w + 0.06, 3.36), (next_x - 0.06, 3.36),
                    color=ec, lw=1.25, head_length=3.6, head_width=2.4, zorder=5,
                )

        # Spacious bottom I/O & trade-off card
        draw_box(
            ax, 0.28, 0.28, 10.24, 1.98, foot,
            fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85,
            fontsize=7.6, ha="left", va="center", pad_x=0.26, linespacing=1.42, rounding=0.09, zorder=3,
        )

    return save_concept_png(fig, FIG_DIR / "fig94_concept_six_paradigms_io.png")


# ---------------------------------------------------------------------------
# Chapter 2 Concept Diagrams: fig95 .. fig97
# ---------------------------------------------------------------------------

def make_fig95_concept_waveform_to_llm_chain() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.20),
        (0, 13.6),
        (0, 5.20),
        "从原始波形到 LLM token 流的张量形状与速率压缩链（以 $10\\,\\mathrm{s}$ · $16\\,\\mathrm{kHz}$ 语音为例）",
    )

    stages = [
        (
            0.22,
            "采样 $16\\,\\mathrm{kHz}$",
            "1. 原始波形 PCM",
            "$[B, 160{,}000]$",
            "$16{,}000$ 样本/s\nint16 (16-bit)\n$256\\,\\mathrm{kbps}$",
            TINTS["slate"],
            PALETTE["slate"],
        ),
        (
            2.44,
            "$100\\,\\mathrm{Hz}$ (160×)",
            "2. 短时傅里叶 STFT",
            "$[B, 201, 1{,}000]$",
            "$100\\,\\mathrm{Hz}$ ($10\\,\\mathrm{ms}$ 帧移)\n$25\\,\\mathrm{ms}$ Hann 窗\n复数幅度 + 相位",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            4.66,
            "$100\\,\\mathrm{Hz}$ (丢相位)",
            "3. Log-Mel 滤频",
            "$[B, 80/128, 1{,}000]$",
            "$100\\,\\mathrm{Hz}$ 对数能量谱\n相位信息已丢弃！\nHTK / Slaney 滤频",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            6.88,
            "$50\\,\\mathrm{Hz}$ (320×)",
            "4. 音频编码器主干",
            "$[B, 500, d_a]$",
            "$50\\,\\mathrm{Hz}$ ($20\\,\\mathrm{ms}$)\nWhisper / WavLM\n局部卷积 + 注意力",
            TINTS["teal"],
            PALETTE["teal"],
        ),
        (
            9.10,
            "$12.5\\,\\mathrm{Hz}$ (1,280×)",
            "5. 跨模态投影器",
            "$[B, 125, d_{\\mathrm{llm}}]$",
            "$12.5\\,\\mathrm{Hz}$ ($80\\,\\mathrm{ms}$)\n4× 拼接 / 池化 / Conv\n对齐 LLM 嵌入维",
            TINTS["ochre"],
            PALETTE["ochre"],
        ),
        (
            11.32,
            "多模态交错流",
            "6. LLM 上下文流",
            "$[B, L_{\\mathrm{txt}}+125, d]$",
            "与 BPE 文本 token 交错\n相对原波形时间步\n总压缩 1,280×",
            TINTS["rust"],
            PALETTE["rust"],
        ),
    ]

    card_w = 1.98
    for idx, (sx, pill, title, shape, desc, fc, ec) in enumerate(stages):
        # Top temporal-rate pill
        draw_box(
            ax, sx + 0.08, 4.60, card_w - 0.16, 0.36, pill,
            fc=fc, ec=ec, lw=0.95, fontsize=7.2, text_color=ec, rounding=0.07, zorder=3,
        )
        # Main stage card
        draw_header_card(
            ax, sx, 0.90, card_w, 3.55, title,
            ec=ec, fc=fc, header_h=0.46, title_fs=7.8, rounding=0.10, lw=1.3, zorder=2,
        )
        # Tensor shape pill
        draw_box(
            ax, sx + 0.10, 3.28, card_w - 0.20, 0.54, shape,
            fc="#FFFFFF", ec=ec, lw=0.9, fontsize=7.45, text_color=ec, rounding=0.06, zorder=4,
        )

        # Mini visual representation box inside every stage
        vx, vy, vw, vh = sx + 0.10, 2.24, card_w - 0.20, 0.90
        draw_box(ax, vx, vy, vw, vh, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, rounding=0.06, zorder=3)
        if idx == 0:
            draw_wave_segment(ax, vx + 0.08, vx + vw - 0.08, vy + 0.45, 0.30, ec, cycles=7.0, lw=1.1, zorder=5)
        elif idx == 1:
            # 4x8 complex STFT time-frequency spectrogram tiles
            cols_g = ["#D7E7F5", "#9EC1E2", "#4B83B8", "#1F5A92"]
            for r in range(4):
                for c in range(8):
                    val = (r + c * 2) % 4
                    ax.add_patch(Rectangle(
                        (vx + 0.10 + c * 0.195, vy + 0.12 + r * 0.165), 0.175, 0.14,
                        facecolor=cols_g[val], edgecolor="#FFFFFF", lw=0.4, zorder=5,
                    ))
        elif idx == 2:
            # Compressed Mel bands (non-linear spacing) + phase-dropped badge
            mel_h = [0.10, 0.13, 0.17, 0.22]
            cur_y = vy + 0.11
            for r, mh in enumerate(mel_h):
                for c in range(8):
                    shade = "#8AB4DB" if (r + c) % 3 == 0 else ("#3F78AD" if (r + c) % 3 == 1 else "#D4E5F4")
                    ax.add_patch(Rectangle((vx + 0.10 + c * 0.195, cur_y), 0.175, mh - 0.02, facecolor=shade, edgecolor="#FFFFFF", lw=0.35, zorder=5))
                cur_y += mh
        elif idx == 3:
            # 8 dense 50 Hz frames
            ax.text(vx + vw / 2.0, vy + 0.72, "50 Hz 潜帧", ha="center", va="center", fontsize=6.8, color=ec, zorder=5)
            draw_frame_strip(ax, vx + 0.10, vy + 0.18, vw - 0.20, 0.36, 8, "#BCE2D9", ec, gap=0.025, zorder=5)
        elif idx == 4:
            # 4 wider 12.5 Hz frames showing 4x merge
            ax.text(vx + vw / 2.0, vy + 0.72, "4× 下采样合并", ha="center", va="center", fontsize=6.8, color=ec, zorder=5)
            draw_frame_strip(ax, vx + 0.10, vy + 0.18, vw - 0.20, 0.36, 4, "#F5DCAA", ec, gap=0.055, zorder=5)
        else:
            # Interleaved TXT + AUD tokens
            toks = [("T", TINTS["slate"], PALETTE["slate"]), ("A", TINTS["rust"], PALETTE["rust"]),
                    ("A", TINTS["rust"], PALETTE["rust"]), ("T", TINTS["slate"], PALETTE["slate"]),
                    ("T", TINTS["slate"], PALETTE["slate"])]
            tw = (vw - 0.20 - 4 * 0.04) / 5.0
            for ti, (tlbl, tfc, tec) in enumerate(toks):
                tx = vx + 0.10 + ti * (tw + 0.04)
                ax.add_patch(Rectangle((tx, vy + 0.20), tw, 0.42, facecolor=tfc, edgecolor=tec, lw=0.8, zorder=5))
                ax.text(tx + tw / 2.0, vy + 0.41, tlbl, ha="center", va="center", fontsize=7.1, color=tec, fontweight="semibold", zorder=6)
            ax.text(vx + vw / 2.0, vy + 0.74, "文本 + 音频 token 交错", ha="center", va="center", fontsize=6.6, color=ec, zorder=5)

        ax.text(sx + card_w / 2.0, 1.54, desc, ha="center", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.38, zorder=4)

        if idx < len(stages) - 1:
            draw_arrow(ax, (sx + card_w + 0.03, 2.68), (stages[idx + 1][0] - 0.03, 2.68), color=PALETTE["slate"], lw=1.45, zorder=5)

    # Bottom compression summary ribbon
    draw_box(
        ax, 0.22, 0.14, 13.08, 0.56,
        "关键视角：时间步从 $160{,}000 \\to 1{,}000$ (160×) $\\to 500$ (320×) $\\to 125$ (1,280×)，将 $10\\,\\mathrm{s}$ 语音的自注意力计算量降低超百万倍（$1{,}280^2 \\approx 1.64 \\times 10^6$×）",
        fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.05, fontsize=8.1, text_color=PALETTE["teal"], rounding=0.08, zorder=3,
    )

    return save_concept_png(fig, FIG_DIR / "fig95_concept_waveform_to_llm_chain.png")


def make_fig96_concept_ssl_masking_hubert_beats() -> Path:
    fig, ax = setup_canvas(
        (13.2, 5.25),
        (0, 13.2),
        (0, 5.25),
        "三类音频自监督预训练 (SSL) 范式机理对比：HuBERT / WavLM · BEST-RQ · Audio-MAE / BEATs",
    )

    # Panel 1: HuBERT / WavLM
    draw_header_card(
        ax, 0.20, 0.24, 4.08, 4.72,
        "(a) HuBERT / WavLM：潜空间掩码预测",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.46, title_fs=8.2, rounding=0.11, zorder=2,
    )
    draw_box(ax, 0.42, 3.60, 3.64, 0.72, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.07, zorder=3)
    draw_wave_segment(ax, 0.54, 1.44, 3.96, 0.20, PALETTE["blue"], cycles=4.5, lw=1.1, zorder=5)
    ax.text(2.74, 3.96, "$16\\,\\mathrm{kHz}$ 波形 (+ WavLM 混叠去噪)\n$\\to$ 7-CNN ($50\\,\\mathrm{Hz}$ 潜帧)",
            ha="center", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.35, zorder=5)

    # Masked latent sequence strip (visible zorder=5!)
    for k in range(6):
        is_m = k in (2, 3)
        draw_box(
            ax, 0.46 + k * 0.60, 2.70, 0.52, 0.50,
            "$\\mathrm{[M]}$" if is_m else f"$z_{k+1}$",
            fc=PALETTE["rust"] if is_m else TINTS["teal"],
            ec=PALETTE["rust"] if is_m else PALETTE["teal"],
            lw=0.95,
            fontsize=7.5,
            text_color="#FFFFFF" if is_m else PALETTE["ink"],
            rounding=0.05,
            zorder=5,
        )
    draw_arrow(ax, (2.24, 3.57), (2.24, 3.24), color=PALETTE["blue"], lw=1.3, zorder=6)
    draw_arrow(ax, (2.24, 2.67), (2.24, 2.34), color=PALETTE["blue"], lw=1.3, zorder=6)

    draw_box(
        ax, 0.42, 1.42, 3.64, 0.88,
        "双向 Transformer → 仅在掩码位预测\n离线 $k$-means 离散簇标签（交叉熵 $\\mathcal{L}_{\\mathrm{CE}}$）",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.5, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 0.42, 0.42, 3.64, 0.80,
        "特点：中深层音素纯度极高\nMimi / SpeechTokenizer / FocalCodec 教师",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.45, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    # Panel 2: BEST-RQ
    draw_header_card(
        ax, 4.56, 0.24, 4.08, 4.72,
        "(b) BEST-RQ：冻结随机投影量化",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.46, title_fs=8.2, rounding=0.11, zorder=2,
    )
    draw_box(ax, 4.78, 3.60, 3.64, 0.72, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07, zorder=3)
    draw_frame_strip(ax, 4.92, 3.74, 1.04, 0.44, 6, "#BCE2D9", PALETTE["teal"], gap=0.02, zorder=5)
    ax.text(7.14, 3.96, "Log-Mel 帧分叉两路：\n左路掩码送主干 · 右路取目标",
            ha="center", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.35, zorder=5)

    draw_box(
        ax, 4.78, 2.38, 1.66, 0.90,
        "掩码帧序列\nConformer\n预测索引 $\\hat{c}_t$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.45, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 6.76, 2.38, 1.66, 0.90,
        "冻结随机矩阵 $R$\n+ 冻结码本 $C$\n最近邻目标 $c_t^*$",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.35, rounding=0.07, zorder=4,
    )
    draw_arrow(ax, (5.61, 3.57), (5.61, 3.32), color=PALETTE["teal"], lw=1.25, zorder=5)
    draw_arrow(ax, (7.59, 3.57), (7.59, 3.32), color=PALETTE["ochre"], lw=1.25, zorder=5)
    draw_arrow(ax, (6.72, 2.83), (6.48, 2.83), color=PALETTE["rust"], lw=1.35, head_length=4.6, head_width=3.0, zorder=6)
    ax.text(6.60, 3.06, "$\\mathcal{L}_{\\mathrm{CE}}$", ha="center", va="center", fontsize=7.4, color=PALETTE["rust"], zorder=6)

    draw_box(
        ax, 4.78, 1.42, 3.64, 0.78,
        "零码本坍塌 · 无需离线迭代 $k$-means\n轻松扩展至千万小时多语预训练 (USM / NEST)",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.45, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 4.78, 0.42, 3.64, 0.80,
        "特点：工程极简，无学习态目标漂移\n适合超大规模多语种语音编码器预训练",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.45, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    # Panel 3: Audio-MAE / BEATs (2D Spectrogram Patch SSL — VISIBLE zorder=5 grid!)
    draw_header_card(
        ax, 8.92, 0.24, 4.08, 4.72,
        "(c) Audio-MAE / BEATs：2D 频谱图块",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.46, title_fs=8.2, rounding=0.11, zorder=2,
    )
    # Dedicated white canvas for 2D Mel patch grid
    draw_box(ax, 9.14, 2.64, 3.64, 1.68, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.07, zorder=3)
    # Legend mini-dots inside top of grid box
    ax.add_patch(Rectangle((9.42, 4.06), 0.18, 0.14, facecolor=PALETTE["ochre"], edgecolor="#8F651A", lw=0.6, zorder=5))
    ax.text(9.66, 4.13, "可见块 ($20$–$25\\%$)", ha="left", va="center", fontsize=6.8, color=PALETTE["ink"], zorder=5)
    ax.add_patch(Rectangle((11.12, 4.06), 0.18, 0.14, facecolor="#E2DDD2", edgecolor=PALETTE["slate"], lw=0.6, zorder=5))
    ax.text(11.36, 4.13, "掩码块 ($75$–$80\\%$)", ha="left", va="center", fontsize=6.8, color=PALETTE["muted"], zorder=5)

    gx0, gy0 = 9.48, 2.86
    pw, ph = 0.51, 0.27
    # 18 out of 24 patches masked (75% masking ratio)
    visible_set = {(0, 0), (0, 4), (1, 1), (2, 0), (2, 4), (3, 1)}
    for r in range(4):
        for c in range(6):
            vis = (r, c) in visible_set
            rect = Rectangle(
                (gx0 + c * pw, gy0 + r * ph),
                pw * 0.88,
                ph * 0.84,
                facecolor=PALETTE["ochre"] if vis else "#E2DDD2",
                edgecolor="#8F651A" if vis else "#B4ADA0",
                linewidth=0.75 if vis else 0.55,
                zorder=5,
            )
            ax.add_patch(rect)
    ax.text(9.30, 3.40, "$f$", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=5)
    ax.text(10.96, 2.74, "时间 $t$（$16 \\times 16$ Mel 切块）", ha="center", va="center", fontsize=6.9, color=PALETTE["muted"], zorder=5)

    draw_arrow(ax, (10.96, 2.61), (10.96, 2.36), color=PALETTE["ochre"], lw=1.3, zorder=6)
    draw_box(
        ax, 9.14, 1.42, 3.64, 0.90,
        "• Audio-MAE：编码器仅看可见块，解码器重建掩码块 (MSE)\n• BEATs：含 [MASK] 全序编码，预测迭代 Tokenizer 标签",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=6.75, ha="left", pad_x=0.09, linespacing=1.58, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.14, 0.42, 3.64, 0.80,
        "特点：保留音乐与环境声 (AudioSet)\n与 Whisper 双塔互补 (SALMONN / Dasheng)",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.45, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig96_concept_ssl_masking_hubert_beats.png")


def make_fig97_concept_five_adapters() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.65),
        (0, 13.6),
        (0, 5.65),
        "五类连续音频编码器到 LLM 的跨模态适配器拓扑对比",
    )

    cols = [
        (
            0.20,
            "1. 帧拼接 MLP",
            "Frame-Stack MLP",
            "$[B, T', d_a]$\n$\\downarrow$ 相邻 $r$ 帧拼通道\n$[B, T'/r, r \\cdot d_a]$\n$\\downarrow$ Linear + GELU + Linear\n$[B, T'/r, d_{\\mathrm{llm}}]$",
            "$10$–$12.5\\,\\mathrm{Hz}$（定速率）\nSLAM-ASR / Ultravox\nAudio Flamingo 3",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            2.90,
            "2. 步长卷积 / 池化",
            "Strided Conv / Pool",
            "$[B, T', d_a]$\n$\\downarrow$ Conv1D / AvgPool\n步长 $s = 2$–$8$\n$\\downarrow$ 线性投影 $W_p$\n$[B, T'/s, d_{\\mathrm{llm}}]$",
            "$12.5$–$25\\,\\mathrm{Hz}$（定速率）\nQwen2.5/3-Omni AuT\nVoxtral Realtime",
            TINTS["teal"],
            PALETTE["teal"],
        ),
        (
            5.60,
            "3. 窗口 Q-Former",
            "Window Q-Former",
            "$[B, M_w, W, d_a]$\n$\\downarrow$ $N_q$ 可学习查询 $Q$\n窗口内交叉注意力\n$\\downarrow$ 线性投影 $W_p$\n$[B, M_w N_q, d_{\\mathrm{llm}}]$",
            "$\\sim 3\\,\\mathrm{Hz}$（极低 token 数）\nSALMONN (Whisper+BEATs)\n长音频省显存，弱帧对齐",
            TINTS["ochre"],
            PALETTE["ochre"],
        ),
        (
            8.30,
            "4. C-Former (CIF)",
            "自适应变长压缩",
            "$[B, T', d_a]$\n$\\downarrow$ 逐帧权重 $\\alpha_t \\in (0,1)$\n积分 $\\sum \\alpha_t \\geq 1.0$ 触发\n$\\downarrow$ 软池化 + Transformer\n$[B, L_{\\mathrm{var}}, d_{\\mathrm{llm}}]$",
            "$\\sim 2.5$–$4\\,\\mathrm{Hz}$（随语速变）\nX-LLM\n自动跳过静音，贴近字数",
            TINTS["plum"],
            PALETTE["plum"],
        ),
        (
            11.00,
            "5. 门控交叉注意力",
            "XATTN-Dense",
            "音频不进入自注意力！\n在 LLM 间隔层 $\\ell$ 注入：\n$h \\leftarrow h + \\tanh(\\gamma_\\ell) \\cdot$\n$\\mathrm{XAttn}(h, Z_a, Z_a)$\n自注意长度仅 $L_{\\mathrm{txt}}$",
            "复杂度 $O(L_{\\mathrm{txt}} \\cdot T_a)$\nAudio Flamingo 1 / 2\n免除长音频二次膨胀",
            TINTS["rust"],
            PALETTE["rust"],
        ),
    ]

    col_w = 2.42
    for idx, (x, t_zh, t_en, body, foot, fc, ec) in enumerate(cols):
        draw_header_card(
            ax, x, 0.24, col_w, 5.10,
            f"{t_zh}\n({t_en})",
            ec=ec, fc=fc, header_h=0.58, title_fs=7.75, rounding=0.11, lw=1.35, zorder=2,
        )

        # Visual topology micro-diagram box inside each column
        vx, vy, vw, vh = x + 0.12, 3.44, col_w - 0.24, 1.12
        draw_box(ax, vx, vy, vw, vh, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.07, zorder=3)
        if idx == 0:
            # 8 input frames grouped 4->1 into 2 stacked tall bars
            draw_frame_strip(ax, vx + 0.14, vy + 0.72, vw - 0.28, 0.24, 8, TINTS["blue"], ec, gap=0.025, zorder=5)
            # Two grouping brackets
            for bi, bx0 in enumerate([vx + 0.14, vx + 1.12]):
                ax.plot([bx0, bx0 + 0.90], [vy + 0.64, vy + 0.64], color=ec, lw=1.1, zorder=5)
                draw_arrow(ax, (bx0 + 0.45, vy + 0.64), (bx0 + 0.45, vy + 0.42), color=ec, lw=1.1, head_length=4.0, head_width=2.5, zorder=5)
                draw_box(ax, bx0 + 0.14, vy + 0.12, 0.62, 0.28, "$r \\cdot d_a$", fc="#C7DCF0", ec=ec, lw=0.85, fontsize=6.9, rounding=0.04, zorder=5)
        elif idx == 1:
            # Strided sliding convolution windows
            draw_frame_strip(ax, vx + 0.14, vy + 0.78, vw - 0.28, 0.20, 8, TINTS["teal"], ec, gap=0.025, zorder=5)
            for ki, kx in enumerate([vx + 0.40, vx + 1.09, vx + 1.78]):
                tri = Polygon([(kx - 0.22, vy + 0.76), (kx + 0.22, vy + 0.76), (kx, vy + 0.50)],
                              facecolor="#BCE2D9", edgecolor=ec, lw=0.85, alpha=0.85, zorder=5)
                ax.add_patch(tri)
                ax.add_patch(Rectangle((kx - 0.16, vy + 0.25), 0.32, 0.22, facecolor=ec, edgecolor="#111111", lw=0.5, alpha=0.85, zorder=5))
            ax.text(vx + vw / 2.0, vy + 0.06, "步长 $s$ 卷积核", ha="center", va="bottom", fontsize=6.5, color=ec, zorder=6)
        elif idx == 2:
            # Window Q-Former: audio window bar + learnable queries Q
            draw_box(ax, vx + 0.14, vy + 0.74, vw - 0.28, 0.24, "窗口声学帧 $W$", fc=TINTS["ochre"], ec=ec, lw=0.85, fontsize=6.7, rounding=0.04, zorder=5)
            for qi in range(3):
                qx = vx + 0.30 + qi * 0.64
                draw_box(ax, qx, vy + 0.14, 0.46, 0.26, f"$Q_{qi+1}$", fc=ec, ec=ec, lw=0.7, fontsize=6.8, text_color="#FFFFFF", rounding=0.04, zorder=5)
                for ax_t in [vx + 0.44, vx + 1.09, vx + 1.74]:
                    ax.plot([qx + 0.23, ax_t], [vy + 0.42, vy + 0.72], color=ec, lw=0.65, alpha=0.65, zorder=4)
        elif idx == 3:
            # CIF variable-height weights with threshold line
            heights = [0.08, 0.34, 0.42, 0.07, 0.06, 0.38, 0.44, 0.10]
            bw = 0.18
            for bi, bh in enumerate(heights):
                bx = vx + 0.16 + bi * 0.235
                active = bh > 0.2
                ax.add_patch(Rectangle((bx, vy + 0.18), bw, bh, facecolor=ec if active else "#DDD8CE",
                                       edgecolor=ec if active else "#ACA69A", lw=0.6, alpha=0.85, zorder=5))
            ax.plot([vx + 0.12, vx + vw - 0.12], [vy + 0.66, vy + 0.66], color=PALETTE["rust"], lw=1.0, ls="--", zorder=6)
            ax.text(vx + vw - 0.14, vy + 0.74, "$\\sum \\alpha_t \\geq 1$", ha="right", va="bottom", fontsize=6.7, color=PALETTE["rust"], zorder=6)
            ax.text(vx + 0.16, vy + 0.80, "跳静音", ha="left", va="bottom", fontsize=6.5, color=PALETTE["muted"], zorder=6)
        else:
            # Gated XATTN-Dense: frozen Z_a side-injecting into LLM text stack
            draw_box(ax, vx + 0.12, vy + 0.22, 0.54, 0.68, "音频\n$Z_a$", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=5)
            for li in range(3):
                ly = vy + 0.16 + li * 0.30
                draw_box(ax, vx + 1.30, ly, 0.74, 0.23, f"LLM-{li+1}", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.75, fontsize=6.2, rounding=0.04, zorder=5)
            draw_arrow(ax, (vx + 0.70, vy + 0.56), (vx + 1.26, vy + 0.56), color=ec, lw=1.35, head_length=4.2, head_width=2.6, zorder=6)
            draw_box(ax, vx + 0.74, vy + 0.74, 0.46, 0.24, "$\\tanh\\gamma$", fc=TINTS["rust"], ec=ec, lw=0.7, fontsize=6.1, text_color=ec, rounding=0.04, zorder=6)

        # Tensor shape / mechanism block
        draw_box(
            ax, x + 0.12, 1.38, col_w - 0.24, 1.94, body,
            fc="#FFFFFF", ec=ec, lw=0.9, fontsize=7.35, linespacing=1.42, rounding=0.07, zorder=4,
        )
        # Rate & model summary footer
        draw_box(
            ax, x + 0.12, 0.36, col_w - 0.24, 0.90, foot,
            fc=PALETTE["bg"], ec=ec, lw=0.85, fontsize=7.25, text_color=PALETTE["ink"], linespacing=1.36, rounding=0.06, zorder=4,
        )

    return save_concept_png(fig, FIG_DIR / "fig97_concept_five_adapters.png")


# ---------------------------------------------------------------------------
# Chapter 3 Concept Diagrams: fig98 .. fig100
# ---------------------------------------------------------------------------

def make_fig98_concept_vq_ste_gradient() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.75),
        (0, 13.4),
        (0, 5.75),
        "VQ-VAE 前向离散不可微断点与反向直通估计 (STE) / 旋转技巧梯度流",
    )

    # TOP LANE (y=4.96..5.50): STE equation callout banner — WELL ABOVE curved arrow apex!
    draw_box(
        ax, 0.52, 4.96, 8.65, 0.52,
        "STE 直通复制：$z_q^{\\mathrm{STE}} = z_e + \\mathrm{sg}[z_q - z_e] \\Rightarrow \\frac{\\partial \\mathcal{L}}{\\partial z_e} = \\frac{\\partial \\mathcal{L}}{\\partial z_q}$（绕过 $\\mathrm{argmin}$ 断点）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=8.1, text_color=PALETTE["rust"], rounding=0.08, zorder=6,
    )

    # MIDDLE FORWARD PIPELINE LANE (y=2.84..3.94)
    draw_box(
        ax, 0.28, 2.84, 1.84, 1.08,
        "编码器\nEncoder\n$x \\to z_e$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, fontsize=8.2, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 2.82, 2.84, 2.70, 1.08,
        "最近邻查表 $\\mathrm{argmin}$\n$k^* = \\mathrm{argmin}_k \\|z_e - e_k\\|_2^2$\n（导数几乎处处为 $0$！）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, ls="--", fontsize=7.75, text_color=PALETTE["rust"], rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 6.22, 2.84, 1.96, 1.08,
        "量化向量\n$z_q = e_{k^*}$",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35, fontsize=8.3, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 8.88, 2.84, 1.88, 1.08,
        "解码器\nDecoder\n$z_q \\to \\hat{x}$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, fontsize=8.2, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 11.42, 2.84, 1.70, 1.08,
        "重建损失\n$\\mathcal{L}_{\\mathrm{rec}}(x, \\hat{x})$",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.35, fontsize=8.1, rounding=0.09, zorder=4,
    )

    # Forward arrows + crisp math labels
    for x0, x1, lbl in [
        (2.15, 2.79, "$z_e$"),
        (5.55, 6.19, "$k^*$"),
        (8.21, 8.85, "$z_q$"),
        (10.79, 11.39, "$\\hat{x}$"),
    ]:
        draw_arrow(ax, (x0, 3.38), (x1, 3.38), color=PALETTE["ink"], lw=1.55, zorder=5)
        ax.text((x0 + x1) / 2.0, 3.62, lbl, ha="center", va="center", fontsize=8.2, color=PALETTE["ink"], zorder=6)

    # DEDICATED CORRIDOR (y=3.98..4.82): Red dashed curved STE bypass arrow — ZERO text overlap!
    draw_arrow(
        ax, (7.20, 3.96), (1.20, 3.96),
        color=PALETTE["rust"], lw=2.1, ls="--", rad=0.14, head_length=6.4, head_width=3.8, zorder=5,
    )
    # Short vertical dotted guide connecting banner to curve apex
    ax.plot([4.20, 4.20], [4.46, 4.93], color=PALETTE["rust"], lw=1.0, ls=":", zorder=4)
    # Gradient blocked badge just below curve above argmin
    draw_box(
        ax, 3.68, 4.02, 1.04, 0.30, "$\\nabla = 0$ 阻断",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.75, fontsize=6.7, text_color=PALETTE["rust"], rounding=0.05, zorder=6,
    )

    # DEDICATED LOWER BACKWARD GRADIENT LANE (y=2.36..2.80): clean L-routed path under Decoder
    ax.plot([12.27, 12.27, 7.62], [2.80, 2.46, 2.46], color=PALETTE["rust"], lw=1.75, ls="--", zorder=5)
    draw_arrow(ax, (7.62, 2.46), (7.62, 2.81), color=PALETTE["rust"], lw=1.75, ls="--", zorder=5)
    ax.text(9.95, 2.24, "反向梯度 $\\partial \\mathcal{L} / \\partial z_q$", ha="center", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=6)

    # BOTTOM LANE (y=0.22..1.98): Three structured mechanism cards
    draw_header_card(
        ax, 0.28, 0.22, 4.10, 1.76,
        "1. 码本与承诺损失（或 EMA 替代）",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.40, title_fs=7.9, rounding=0.09, zorder=2,
    )
    ax.text(
        0.44, 0.86,
        "• 码本损失：$\\|\\mathrm{sg}[z_e] - e_{k^*}\\|_2^2$（拉码本向编码器）\n"
        "• 承诺损失：$\\beta\\|\\,z_e - \\mathrm{sg}[e_{k^*}]\\|_2^2$（防 $z_e$ 漂移发散）\n"
        "• 死码重启：平滑频次 $N_k < \\tau \\to$ 重置为批样本",
        ha="left", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    draw_header_card(
        ax, 4.65, 0.22, 4.10, 1.76,
        "2. 旋转技巧（Rotation Trick, ICLR 2025）",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.40, title_fs=7.9, rounding=0.09, zorder=2,
    )
    ax.text(
        4.81, 0.86,
        "• 标准 STE 丢弃 $z_e$ 与 $z_q$ 的夹角与模长比\n"
        "• 构造正交旋转 $R$ 与缩放 $\\lambda = \\|z_q\\| / \\|z_e\\|$\n"
        "• $z_q^{\\mathrm{rot}} = \\mathrm{sg}[\\lambda R]\\,z_e \\Rightarrow \\frac{\\partial \\mathcal{L}}{\\partial z_e} = \\lambda R^{\\top} \\frac{\\partial \\mathcal{L}}{\\partial z_q}$",
        ha="left", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    draw_header_card(
        ax, 9.02, 0.22, 4.10, 1.76,
        "3. SimVQ 与隐式无查表（2024–2025）",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.40, title_fs=7.9, rounding=0.09, zorder=2,
    )
    ax.text(
        9.18, 0.86,
        "• SimVQ：$C_{\\mathrm{eff}} = C W$，一步梯度旋转全体码字\n"
        "• FSQ / BSQ：对有界标量直接四舍五入 + STE\n"
        "• 彻底取消显式查表，结构性杜绝码本坍塌",
        ha="left", va="center", fontsize=7.35, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    # Clean dotted linkages from pipeline down to auxiliary cards
    draw_arrow(ax, (3.85, 2.81), (2.40, 2.02), color=PALETTE["ochre"], lw=1.2, ls=":", head_length=4.6, head_width=2.8, zorder=5)
    draw_arrow(ax, (6.80, 2.81), (6.70, 2.02), color=PALETTE["blue"], lw=1.2, ls=":", head_length=4.6, head_width=2.8, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig98_concept_vq_ste_gradient.png")


def make_fig99_concept_split_rvq_mimi() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.55),
        (0, 13.4),
        (0, 5.55),
        "标准串联 RVQ (SpeechTokenizer) vs. Mimi 并行 Split-RVQ 架构证明 (arXiv:2410.00037)",
    )

    # Top strip: Standard sequential RVQ (conflict!)
    draw_box(ax, 0.20, 3.82, 13.00, 1.48, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.2, ls="--", rounding=0.11, zorder=2)
    ax.text(
        0.42, 5.06,
        "(a) 传统串联 RVQ 冲突（SpeechTokenizer 范式）：RVQ-1 兼任语义蒸馏与首级残差，迫使后级 RVQ-2..8 补偿巨大失真",
        ha="left", va="center", fontsize=8.2, color=PALETTE["rust"], fontweight="semibold", zorder=4,
    )
    draw_box(ax, 0.42, 3.98, 1.46, 0.78, "编码隐态\n$z_s$", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.8, zorder=4)
    draw_box(ax, 2.34, 3.98, 2.22, 0.78, "RVQ-1（语义蒸馏）\nHuBERT 特征对齐", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=7.65, zorder=4)
    draw_box(ax, 5.02, 3.98, 2.48, 0.78, "大残差 $r_2 = z_s - q_1$\n$\\to$ 串联 RVQ-2..8", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, fontsize=7.65, zorder=4)
    draw_box(ax, 7.96, 3.98, 2.02, 0.78, "求和 $\\hat{z} = \\sum_i \\, q_i$\n$\\to$ 声学解码器", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.55, linespacing=1.60, zorder=4)
    draw_box(ax, 10.44, 3.98, 2.52, 0.78, "代价：PESQ 音质受损\n语义与声学梯度打架", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.6, text_color=PALETTE["rust"], zorder=4)
    for x0, x1 in [(1.91, 2.31), (4.59, 4.99), (7.53, 7.93), (10.01, 10.41)]:
        draw_arrow(ax, (x0, 4.37), (x1, 4.37), color=PALETTE["rust"], lw=1.35, zorder=5)

    # Bottom main block: Mimi Causal Split-RVQ (24 kHz -> 12.5 Hz, 1920x, 1.1 kbps)
    draw_box(ax, 0.20, 0.22, 13.00, 3.42, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    ax.text(
        0.42, 3.38,
        "(b) Mimi 因果 Split-RVQ（$24\\,\\mathrm{kHz} \\to 12.5\\,\\mathrm{Hz}$，压缩 1,920×，$80\\,\\mathrm{ms}$ 算法延迟，$Q=8,\\; V=2048 \\to 1.1\\,\\mathrm{kbps}$）",
        ha="left", va="center", fontsize=8.45, color=PALETTE["teal"], fontweight="semibold", zorder=4,
    )

    # Left input waveform card
    draw_box(ax, 0.38, 1.24, 1.44, 1.80, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.05, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 0.50, 1.70, 2.62, 0.24, PALETTE["slate"], cycles=5.0, lw=1.1, zorder=5)
    ax.text(1.10, 1.76, "$24\\,\\mathrm{kHz}$ PCM\n单声道输入\n$1{,}920$ 样本/帧",
            ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    # Causal SEANet + Transformer encoder
    draw_box(
        ax, 2.12, 1.24, 2.02, 1.80,
        "因果 SEANet\n步长 $(4,5,6,8)$\n$\\to 8\\mathrm{L}$ 因果 Trans.\n+ 步长 $2$\n$\\to z_s \\in \\mathbb{R}^{512}$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.45, linespacing=1.34, rounding=0.08, zorder=4,
    )
    draw_arrow(ax, (1.85, 2.14), (2.09, 2.14), color=PALETTE["blue"], lw=1.4, zorder=5)

    # Parallel Split Branches (Acoustic TOP, Semantic MIDDLE, WavLM BELOW -> zero arrow crossing!)
    draw_box(ax, 4.62, 2.24, 3.24, 0.88, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.08, zorder=4)
    # Mini 7-layer RVQ bar icon on left of acoustic card
    for bi in range(7):
        ax.add_patch(Rectangle((4.74, 2.34 + bi * 0.095), 0.22, 0.068, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.82, zorder=5))
    ax.text(
        6.40, 2.68,
        "并行声学分支（7 级 RVQ, $V=2048$）\n直接作用原 $z_s$（非语义残差！）$\\to \\hat{z}^{\\mathrm{ac}}$",
        ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], linespacing=1.36, zorder=5,
    )

    draw_box(ax, 4.62, 1.18, 3.24, 0.88, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, rounding=0.08, zorder=4)
    ax.add_patch(Rectangle((4.74, 1.38), 0.22, 0.48, facecolor=PALETTE["ochre"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(
        6.40, 1.62,
        "并行语义分支（1 级 VQ, $V=2048$）\n$W_{\\mathrm{in}}^{\\mathrm{sem}} z_s \\to c_1 \\to W_{\\mathrm{out}}^{\\mathrm{sem}} \\to \\hat{z}^{\\mathrm{sem}}$",
        ha="center", va="center", fontsize=7.15, color=PALETTE["ink"], linespacing=1.36, zorder=5,
    )

    draw_box(
        ax, 4.62, 0.30, 3.24, 0.58,
        "冻结 WavLM-Large 第 6 层（4× 池化 $12.5\\,\\mathrm{Hz}$）\n余弦距离蒸馏损失 $\\mathcal{L}_{\\mathrm{distill}}$（仅训练期）",
        fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, ls="--", fontsize=7.1, text_color=PALETTE["plum"], rounding=0.07, zorder=4,
    )

    draw_arrow(ax, (4.17, 2.38), (4.59, 2.66), color=PALETTE["teal"], lw=1.4, zorder=5)
    draw_arrow(ax, (4.17, 1.90), (4.59, 1.62), color=PALETTE["ochre"], lw=1.4, zorder=5)
    draw_arrow(ax, (6.24, 0.91), (6.24, 1.13), color=PALETTE["plum"], lw=1.35, ls="--", head_length=4.0, head_width=2.6, zorder=5)

    # Additive recombination circle
    ax.add_patch(Circle((8.52, 2.14), 0.30, facecolor="#FFFFFF", edgecolor=PALETTE["ink"], lw=1.45, zorder=5))
    ax.text(8.52, 2.14, "$+$", ha="center", va="center", fontsize=14.5, color=PALETTE["ink"], fontweight="semibold", zorder=6)
    draw_box(
        ax, 7.98, 1.24, 1.08, 0.42,
        "$\\hat{z} = \\hat{z}^{\\mathrm{sem}} + \\hat{z}^{\\mathrm{ac}}$",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, fontsize=6.8, text_color=PALETTE["ink"], rounding=0.05, zorder=5,
    )
    draw_arrow(ax, (7.89, 2.64), (8.26, 2.32), color=PALETTE["teal"], lw=1.4, zorder=5)
    draw_arrow(ax, (7.89, 1.64), (8.26, 1.96), color=PALETTE["ochre"], lw=1.4, zorder=5)

    # Mirror causal decoder
    draw_box(
        ax, 9.20, 1.24, 2.24, 1.80,
        "镜像因果解码器\n步长 $2$ 转置卷积 $\\to$\n$8\\mathrm{L}$ 因果 Trans. $\\to$\nSEANet 上采样\n$(8, 6, 5, 4)$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.45, linespacing=1.34, rounding=0.08, zorder=4,
    )

    # Reconstructed waveform card
    draw_box(ax, 11.72, 1.24, 1.32, 1.80, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 11.84, 12.92, 2.62, 0.24, PALETTE["teal"], cycles=5.0, lw=1.15, zorder=5)
    ax.text(12.38, 1.76, "$24\\,\\mathrm{kHz}$\n重建波形 $\\hat{x}$\n(流式无咔哒)",
            ha="center", va="center", fontsize=7.45, color=PALETTE["teal"], linespacing=1.36, zorder=5)

    draw_arrow(ax, (8.84, 2.14), (9.17, 2.14), color=PALETTE["ink"], lw=1.4, zorder=5)
    draw_arrow(ax, (11.47, 2.14), (11.69, 2.14), color=PALETTE["teal"], lw=1.4, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig99_concept_split_rvq_mimi.png")


def make_fig100_concept_code2wav_vs_dit() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.75),
        (0, 13.4),
        (0, 5.75),
        "声码解码两大路线演进：两阶段滑窗 DiT / 流匹配 (Qwen2.5-Omni) vs. 零前瞻因果直解 Code2Wav (Qwen3-Omni)",
    )

    # Top lane: Two-Stage Sliding-Window DiT + BigVGAN (Qwen2.5-Omni / CosyVoice style)
    draw_box(ax, 0.20, 3.16, 13.00, 2.30, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35, rounding=0.12, zorder=2)
    draw_box(
        ax, 0.38, 4.90, 7.45, 0.44,
        "(a) 两阶段生成式 Detokenization：单流语义 token → 滑窗 DiT (OT-CFM) → BigVGAN",
        fc=PALETTE["ochre"], ec=PALETTE["ochre"], fontsize=8.05, text_color="#FFFFFF", rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.62, 4.90, 3.40, 0.44,
        "瓶颈：前瞻块等待 + $10$ 步 ODE 迭代",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.55, text_color=PALETTE["rust"], rounding=0.07, zorder=4,
    )

    draw_box(
        ax, 0.40, 3.36, 1.88, 1.34,
        "Talker 输出\n单流语义 token\n（丢弃音色细节）",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.65, rounding=0.08, zorder=4,
    )
    # Chunk buffering card with mini sliding-window visual strip
    draw_box(ax, 2.66, 3.36, 2.52, 1.34, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.08, zorder=4)
    ax.text(3.92, 4.44, "分块等待缓冲 ($\\mathrm{blk}=24$)", ha="center", va="center", fontsize=7.4, color=PALETTE["rust"], fontweight="semibold", zorder=5)
    win_lbls = ["$b-2$", "$b-1$", "$b$", "$b+1$"]
    for wi, wlbl in enumerate(win_lbls):
        is_la = wi == 3
        draw_box(
            ax, 2.80 + wi * 0.565, 3.84, 0.52, 0.36, wlbl,
            fc=PALETTE["rust"] if is_la else "#FFFFFF",
            ec=PALETTE["rust"],
            lw=0.85,
            fontsize=6.6,
            text_color="#FFFFFF" if is_la else PALETTE["ink"],
            rounding=0.04,
            zorder=5,
        )
    ax.text(3.92, 3.58, "受限窗 $[b-2, b+1]$（需前瞻 1 块）", ha="center", va="center", fontsize=7.0, color=PALETTE["ink"], zorder=5)

    draw_box(
        ax, 5.56, 3.36, 2.74, 1.34,
        "22 层滑窗 DiT (OT-CFM)\n$10$ 步 Euler ODE 采样\n+ 音色参考提示 $\\to$ Mel 谱",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.6, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 8.68, 3.36, 1.88, 1.34,
        "有限感受野\nBigVGAN /\nHiFTNet 声码",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.6, rounding=0.08, zorder=4,
    )
    # Output waveform card (top)
    draw_box(ax, 10.94, 3.36, 2.08, 1.34, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 11.12, 12.84, 4.38, 0.18, PALETTE["rust"], cycles=5.5, lw=1.1, zorder=5)
    ax.text(11.98, 3.74, "$24\\,\\mathrm{kHz}$ 波形\n高保真克隆，但受制延迟",
            ha="center", va="center", fontsize=7.35, color=PALETTE["rust"], linespacing=1.34, zorder=5)

    for x0, x1 in [(2.31, 2.63), (5.21, 5.53), (8.33, 8.65), (10.59, 10.91)]:
        draw_arrow(ax, (x0, 4.03), (x1, 4.03), color=PALETTE["ochre"], lw=1.45, zorder=5)

    # Bottom lane: Direct Single-Pass Causal ConvNet Code2Wav (Qwen3-Omni / Qwen3-TTS-12Hz)
    draw_box(ax, 0.20, 0.78, 13.00, 2.24, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    draw_box(
        ax, 0.38, 2.46, 7.90, 0.44,
        "(b) 单步因果直解（Qwen3-Omni / Qwen3-TTS-12Hz）：16 码本 MTP → Code2Wav",
        fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=8.05, text_color="#FFFFFF", rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.62, 2.46, 3.40, 0.44,
        "突破：零前瞻等待 · 零扩散 ODE",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.55, text_color=PALETTE["teal"], rounding=0.07, zorder=4,
    )

    draw_box(
        ax, 0.40, 0.98, 1.98, 1.32,
        "MoE Talker\n$12.5\\,\\mathrm{Hz}\\;(80\\,\\mathrm{ms})$\n生成主码本 $c_{t,0}$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.65, rounding=0.08, zorder=4,
    )
    draw_box(ax, 2.76, 0.98, 2.46, 1.32, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.08, zorder=4)
    ax.text(3.99, 1.88, "5 层轻量 MTP\n单帧内 $15$ 微步补全 $c_{t,1..15}$",
            ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], linespacing=1.32, zorder=5)
    draw_frame_strip(ax, 2.94, 1.14, 2.10, 0.26, 16, "#C7DCF0", PALETTE["blue"], gap=0.015, alt_fc=PALETTE["teal"], highlight_idxs={0}, zorder=5)

    draw_box(
        ax, 5.60, 0.98, 2.86, 1.32,
        "Code2Wav (~200M 因果卷积)\n单次确定性前向（零 ODE）\n上采样 $[8,5,4,3]\\times[2,2]=1{,}920$×",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.5, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 8.84, 0.98, 1.72, 1.32,
        "第 1 帧即播！\n零前瞻块等待\n环形状态缓存",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.55, text_color=PALETTE["teal"], rounding=0.08, zorder=4,
    )
    # Solid teal output card with crisp white waveform
    draw_box(ax, 10.94, 0.98, 2.08, 1.32, "", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 11.12, 12.84, 2.00, 0.17, "#FFFFFF", cycles=5.5, lw=1.15, zorder=5)
    ax.text(11.98, 1.36, "$24\\,\\mathrm{kHz}$ 波形\nTTS 首包 $\\sim 97\\,\\mathrm{ms}$\n全模态冷启 $234\\,\\mathrm{ms}$",
            ha="center", va="center", fontsize=7.25, color="#FFFFFF", linespacing=1.30, zorder=5)

    for x0, x1 in [(2.41, 2.73), (5.25, 5.57), (8.49, 8.81), (10.59, 10.91)]:
        draw_arrow(ax, (x0, 1.64), (x1, 1.64), color=PALETTE["teal"], lw=1.45, zorder=5)

    # Bottom architectural takeaway bar
    draw_box(
        ax, 0.20, 0.14, 13.00, 0.48,
        "核心演进：将音色与细声学前移至 16 码本离散表示，使声码器退化为确定性单步因果卷积，彻底消除前瞻块等待与多步 ODE 采样开销",
        fc=PALETTE["bg"], ec=PALETTE["slate"], lw=0.95, fontsize=7.95, text_color=PALETTE["ink"], rounding=0.07, zorder=3,
    )

    return save_concept_png(fig, FIG_DIR / "fig100_concept_code2wav_vs_dit.png")


# ---------------------------------------------------------------------------
# Chapter 4 Concept Diagrams: fig101 .. fig103
# ---------------------------------------------------------------------------

def make_fig101_concept_four_ar_patterns() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 6.9))
    fig.subplots_adjust(wspace=0.14, hspace=0.26, top=0.88, bottom=0.03, left=0.03, right=0.97)
    fig.suptitle(
        "多码本自回归（$Q = 4$ 码本 $\\times\\ T = 4$ 帧）四种核心调度编排对比",
        fontsize=11.2,
        y=0.96,
        color=PALETTE["ink"],
    )

    q_cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"]]

    # (a) Flattening (Q*T = 16 steps)
    ax = axes[0, 0]
    ax.set_xlim(-1.4, 16.5)
    ax.set_ylim(-0.85, 4.75)
    ax.axis("off")
    draw_box(ax, -1.32, -0.78, 17.70, 5.42, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("(a) Flatten 展平：$S = Q \\cdot T = 16$ 步（严格依赖，序列膨胀 $Q$×）", fontsize=9.2, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.55, 3 - q + 0.40, f"$q_{q+1}$", ha="center", va="center", fontsize=8.0, color=q_cols[q], fontweight="semibold", zorder=4)
    for t in range(4):
        for q in range(4):
            s = t * 4 + q
            rect = Rectangle((s, 3 - q), 0.88, 0.80, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.90, zorder=4)
            ax.add_patch(rect)
            ax.text(s + 0.44, 3 - q + 0.40, f"{t},{q+1}", ha="center", va="center", fontsize=6.7, color="#FFFFFF", zorder=5)
    for s in range(0, 16, 4):
        ax.text(s + 1.9, -0.42, f"帧 $t={s//4}$", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
    ax.text(7.8, 4.25, "每步仅发射 1 个 token → 注意力 FLOPs 放大 $Q^2 = 16$×", ha="center", va="center", fontsize=7.9, color=PALETTE["rust"], zorder=4)

    # (b) Parallel (T = 4 steps)
    ax = axes[0, 1]
    ax.set_xlim(-1.0, 7.1)
    ax.set_ylim(-0.85, 4.75)
    ax.axis("off")
    draw_box(ax, -0.92, -0.78, 7.94, 5.42, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("(b) Parallel 并行：$S = T = 4$ 步（零延迟，帧内条件独立破缺）", fontsize=9.2, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.32, 3 - q + 0.39, f"$q_{q+1}$", ha="center", va="center", fontsize=8.0, color=q_cols[q], fontweight="semibold", zorder=4)
    for t in range(4):
        for q in range(4):
            rect = Rectangle((t * 1.62 + 0.32, 3 - q), 1.24, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.90, zorder=4)
            ax.add_patch(rect)
            ax.text(t * 1.62 + 0.94, 3 - q + 0.39, f"$c_{{{t},{q+1}}}$", ha="center", va="center", fontsize=7.9, color="#FFFFFF", zorder=5)
        ax.text(t * 1.62 + 0.94, -0.42, f"步 $s={t}$", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
    ax.text(3.35, 4.25, "同帧 $q=2..4$ 看不到 $c_{t,1}$ → 声学谐波冲突", ha="center", va="center", fontsize=7.9, color=PALETTE["rust"], zorder=4)

    # (c) MusicGen Delay Pattern (T + Q - 1 = 7 steps)
    ax = axes[1, 0]
    ax.set_xlim(-1.0, 8.2)
    ax.set_ylim(-0.85, 4.75)
    ax.axis("off")
    draw_box(ax, -0.92, -0.78, 9.04, 5.42, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("(c) MusicGen Delay 阶梯：$S = T + Q - 1 = 7$ 步（兼顾长度与依赖）", fontsize=9.2, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.38, 3 - q + 0.39, f"$q_{q+1}$", ha="center", va="center", fontsize=8.0, color=q_cols[q], fontweight="semibold", zorder=4)
    for s in range(7):
        ax.text(s * 1.12 + 0.50, -0.42, f"$s={s}$", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
        for q in range(4):
            t = s - q
            if 0 <= t < 4:
                rect = Rectangle((s * 1.12 + 0.06, 3 - q), 0.90, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.92, zorder=4)
                ax.add_patch(rect)
                ax.text(s * 1.12 + 0.51, 3 - q + 0.39, f"{t},{q+1}", ha="center", va="center", fontsize=7.5, color="#FFFFFF", zorder=5)
            else:
                rect = Rectangle((s * 1.12 + 0.06, 3 - q), 0.90, 0.78, facecolor="#EFECE4", edgecolor="#C5BEB0", lw=0.65, ls=":", zorder=3)
                ax.add_patch(rect)
                ax.text(s * 1.12 + 0.51, 3 - q + 0.39, "PAD", ha="center", va="center", fontsize=6.7, color="#8C857B", zorder=4)
    # Causal arrow showing c(0,2) sees c(0,1)
    draw_arrow(ax, (0.98, 3.35), (1.20, 2.45), color=PALETTE["rust"], lw=1.65, zorder=6)
    # Vertical marker showing first complete frame ready at s=3
    ax.plot([3 * 1.12 + 1.01, 3 * 1.12 + 1.01], [-0.12, 3.88], color=PALETTE["teal"], lw=1.35, ls="--", zorder=5)
    ax.text(3.65, 4.25, "$c_{t,q}$ 严格可见 $c_{t,<q}$；首帧 $t=0$ 在 $s=Q-1=3$ 齐备", ha="center", va="center", fontsize=7.85, color=PALETTE["teal"], zorder=4)

    # (d) Moshi RQ-Transformer (Temporal T steps + Depth Q micro-steps — crisp serial arrows!)
    ax = axes[1, 1]
    ax.set_xlim(-0.4, 8.6)
    ax.set_ylim(-0.85, 4.75)
    ax.axis("off")
    draw_box(ax, -0.32, -0.78, 8.84, 5.42, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("(d) Moshi RQ-Transformer：主干 $T=4$ 步 $\\times$ 深度子网 $Q$ 微步", fontsize=9.2, pad=6, color=PALETTE["ink"])
    for t in range(4):
        bx = t * 2.08 + 0.16
        # Subtle dashed group container for each frame's Depth Transformer
        draw_box(ax, bx, 1.24, 1.72, 2.66, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, ls="--", rounding=0.08, zorder=2)
        draw_box(
            ax, bx, -0.45, 1.72, 1.26,
            f"Temporal $h_{t}$\n(7B, $80\\,\\mathrm{{ms}}$)",
            fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.4, rounding=0.08, zorder=4,
        )
        prev_pt = None
        for q in range(4):
            qx = bx + 0.10 + q * 0.38
            qy = 1.40 + q * 0.60
            rect = Rectangle((qx, qy), 0.36, 0.48, facecolor=q_cols[q], edgecolor="#222222", lw=0.65, zorder=5)
            ax.add_patch(rect)
            ax.text(qx + 0.18, qy + 0.24, f"$q_{q+1}$", ha="center", va="center", fontsize=6.9, color="#FFFFFF", zorder=6)
            if q == 0:
                # Arrow directly from Temporal h_t straight up into q_1!
                draw_arrow(
                    ax, (qx + 0.18, 0.84), (qx + 0.18, qy - 0.03),
                    color=PALETTE["blue"], lw=1.35, head_length=4.5, head_width=2.8, zorder=6,
                )
            else:
                # Serial micro-step arrow from q_{k-1} to q_k!
                draw_arrow(
                    ax, prev_pt, (qx + 0.02, qy + 0.14),
                    color=PALETTE["slate"], lw=1.1, head_length=3.8, head_width=2.3, zorder=6,
                )
            prev_pt = (qx + 0.36, qy + 0.34)
        if t < 3:
            draw_arrow(ax, (bx + 1.75, 0.18), (bx + 2.05, 0.18), color=PALETTE["ink"], lw=1.35, zorder=5)
    ax.text(4.18, 4.25, "帧内 Depth 子网串行预测 $q_1 \\to q_4$：零序列膨胀 + 完整帧内依赖", ha="center", va="center", fontsize=7.85, color=PALETTE["blue"], zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig101_concept_four_ar_patterns.png")


def make_fig102_concept_thinker_talker_qwen3() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.75),
        (0, 13.6),
        (0, 5.75),
        "Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流 (arXiv:2509.17765)",
    )

    # Left: Multimodal Encoders with mini modality icons
    draw_box(ax, 0.22, 3.92, 2.30, 1.32, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.09, zorder=3)
    draw_wave_segment(ax, 0.42, 2.32, 4.96, 0.14, PALETTE["teal"], cycles=5.5, lw=1.05, zorder=5)
    ax.text(1.37, 4.38, "音频输入 ($16\\,\\mathrm{kHz}$)\n$\\to$ AuT (~0.65B)\n8× Conv2D $\\to 12.5\\,\\mathrm{Hz}$",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.34, zorder=5)

    draw_box(ax, 0.22, 2.34, 2.30, 1.32, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.09, zorder=3)
    for pr in range(2):
        for pc in range(4):
            ax.add_patch(Rectangle((0.68 + pc * 0.34, 3.22 + pr * 0.17), 0.28, 0.13,
                                   facecolor="#9EC1E2" if (pr + pc) % 2 == 0 else "#4B83B8",
                                   edgecolor="#FFFFFF", lw=0.4, zorder=5))
    ax.text(1.37, 2.78, "视觉输入 (图像 / 视频)\n$\\to$ SigLIP2 (~543M)\n空间图块 + $2\\,\\mathrm{fps}$ 帧",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.34, zorder=5)

    draw_box(ax, 0.22, 0.76, 2.30, 1.32, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.25, rounding=0.09, zorder=3)
    draw_frame_strip(ax, 0.50, 1.72, 1.74, 0.22, 5, "#FFFFFF", PALETTE["slate"], gap=0.04, zorder=5)
    ax.text(1.37, 1.22, "文本提示 / 对话历史\n$\\to$ BPE Embedding\n$(n, n, n)$ 对角坐标",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.34, zorder=5)

    # Dedicated vertical 3D TMRoPE fusion rail (eliminates arrow bunching!)
    draw_box(ax, 2.90, 0.96, 0.56, 4.08, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.08, zorder=3)
    ax.text(
        3.18, 3.00, "3D TMRoPE $40\\,\\mathrm{ms}$ 时钟对齐融合",
        ha="center", va="center", rotation=90, fontsize=7.75, color=PALETTE["plum"], fontweight="semibold", zorder=5,
    )
    for y_in in (4.58, 3.00, 1.42):
        draw_arrow(ax, (2.55, y_in), (2.87, y_in), color=PALETTE["slate"], lw=1.35, zorder=5)
        draw_arrow(ax, (3.49, y_in), (3.82, y_in), color=PALETTE["plum"], lw=1.35, zorder=5)

    # Thinker MoE Card
    draw_header_card(
        ax, 3.82, 1.14, 2.74, 3.90,
        "Thinker（大脑 · 推理核心）",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.48, title_fs=8.2, rounding=0.11, lw=1.5, zorder=2,
    )
    # Mini MoE Top-8 / 128 visual expert routing indicator
    draw_box(ax, 3.98, 3.88, 2.42, 0.54, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(5.19, 4.26, "稀疏 MoE 路由：128 专家 Top-8 激活", ha="center", va="center", fontsize=6.6, color=PALETTE["blue"], zorder=5)
    for ei in range(12):
        act = ei in (1, 4, 7, 10)
        ax.add_patch(Circle((4.16 + ei * 0.188, 4.04), 0.062,
                            facecolor=PALETTE["blue"] if act else "#D7DFE8",
                            edgecolor=PALETTE["blue"] if act else "#99A6B5", lw=0.6, zorder=5))

    ax.text(
        5.19, 2.52,
        "30B-A3B 稀疏 MoE\n（48 层 · 激活仅 3B）\n3D TMRoPE 原生全模态理解\n\n同时输出两路信号：\n① 离散文本 token $w_i$\n② 顶层连续隐态 $h_i^{\\mathrm{think}}$",
        ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    draw_box(
        ax, 3.94, 0.24, 2.50, 0.58,
        "文本流直接输出 (Zero Voice Tax)",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=7.55, text_color=PALETTE["blue"], rounding=0.07, zorder=4,
    )
    draw_arrow(ax, (5.19, 1.11), (5.19, 0.85), color=PALETTE["blue"], lw=1.4, zorder=5)

    # Continuous Bridge Arrow -> Talker MoE (generous corridor, zero overlap!)
    draw_arrow(ax, (6.59, 3.00), (7.64, 3.00), color=PALETTE["teal"], lw=2.0, zorder=5)
    draw_box(
        ax, 6.70, 3.24, 0.84, 0.64,
        "$h_i^{\\mathrm{think}}$\n$+ E(w_i)$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.1, text_color=PALETTE["teal"], rounding=0.06, zorder=6,
    )

    # Talker MoE Card
    draw_header_card(
        ax, 7.68, 1.38, 2.30, 3.28,
        "Talker（声道 · 语音解码）",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.46, title_fs=8.0, rounding=0.11, lw=1.4, zorder=2,
    )
    ax.text(
        8.83, 2.74,
        "3B-A0.3B 稀疏 MoE\n融合连续 $h_i^{\\mathrm{think}}$ 与\n文本嵌入 $E(w_i)$\n（保留语调与副语言）\n\n$12.5\\,\\mathrm{Hz}$ ($80\\,\\mathrm{ms}$)\n自回归预测主码本 $c_{t,0}$",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.40, zorder=4,
    )

    # Right stage: 5-Layer MTP + Code2Wav
    draw_header_card(
        ax, 10.42, 3.06, 2.96, 1.98,
        "5 层轻量 MTP (CodePredictor, ~80M)",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.42, title_fs=7.55, rounding=0.10, lw=1.3, zorder=2,
    )
    ax.text(
        11.90, 3.98,
        "条件输入：$[h_t^{\\mathrm{talk}},\\; c_{t,0}]$\n$15$ 微步补全残差码本 $c_{t,1..15}$\n（$16$ 码本 $\\times\\ 2048 = 2.2\\,\\mathrm{kbps}$）",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.40, zorder=4,
    )
    draw_frame_strip(ax, 10.64, 3.22, 2.52, 0.24, 16, "#F5DCAA", PALETTE["ochre"], gap=0.015, alt_fc=PALETTE["teal"], highlight_idxs={0}, zorder=5)

    draw_header_card(
        ax, 10.42, 0.56, 2.96, 2.02,
        "Code2Wav (~200M 因果卷积网)",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.42, title_fs=7.7, rounding=0.10, lw=1.35, zorder=2,
    )
    ax.text(
        11.90, 1.54,
        "零前瞻 · 零扩散 ODE 迭代\n上采样 $[8,5,4,3]\\times[2,2] = 1{,}920$×\n$\\to 24\\,\\mathrm{kHz}$ 流式波形（冷启 $234\\,\\mathrm{ms}$）",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.40, zorder=4,
    )
    draw_wave_segment(ax, 10.72, 13.08, 0.84, 0.16, PALETTE["rust"], cycles=6.5, lw=1.15, zorder=5)

    draw_arrow(ax, (10.01, 3.74), (10.39, 3.92), color=PALETTE["ochre"], lw=1.55, zorder=5)
    ax.text(10.16, 4.10, "$c_{t,0}$", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], zorder=6)
    draw_arrow(ax, (11.90, 3.03), (11.90, 2.61), color=PALETTE["rust"], lw=1.65, zorder=5)
    ax.text(12.56, 2.82, "$c_{t,0..15}$", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=6)

    return save_concept_png(fig, FIG_DIR / "fig102_concept_thinker_talker_qwen3.png")


def make_fig103_concept_tmrope_3d_cube() -> Path:
    fig = plt.figure(figsize=(12.8, 5.35))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.10, top=0.86, bottom=0.04, left=0.02, right=0.98)
    fig.suptitle(
        "3D 时间对齐多模态旋转位置编码 (TMRoPE) 坐标几何与 2 秒交错协议",
        fontsize=11.0,
        y=0.96,
        color=PALETTE["ink"],
    )

    # (a) 3D TMRoPE Coordinate Cube (p_t, p_h, p_w)
    ax3d.set_facecolor(PALETTE["bg"])
    n_txt = np.arange(0, 6)
    ax3d.plot(
        n_txt, n_txt, n_txt, color=PALETTE["plum"], linewidth=2.2, linestyle="--", marker="^", markersize=6,
        label="文本对角线 $(n,n,n) \\to 1\\mathrm{D}$ RoPE",
    )
    t_aud = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ax3d.scatter(
        t_aud, t_aud, t_aud, color=PALETTE["teal"], s=66, edgecolor="#111111", lw=0.8, zorder=6,
        label="音频 token $(p_t,p_t,p_t)$ @ $40\\,\\mathrm{ms}$",
    )

    for pt_v, col, lbl in [
        (1.0, PALETTE["blue"], "视频帧 #1 $(p_t=1, r, c)$"),
        (4.0, PALETTE["rust"], "视频帧 #2 $(p_t=4, r, c)$"),
    ]:
        rr, cc = np.meshgrid(np.linspace(0.5, 4.5, 4), np.linspace(0.5, 4.5, 4))
        tt = np.full_like(rr, pt_v)
        ax3d.plot_surface(tt, rr, cc, color=col, alpha=0.20, edgecolor=col, linewidth=0.5)
        ax3d.scatter(tt.ravel(), rr.ravel(), cc.ravel(), color=col, s=22, label=lbl)

    ax3d.set_xlabel("时间坐标 $p_t$ ($40\\,\\mathrm{ms}$ tick)", fontsize=8.4, labelpad=6)
    ax3d.set_ylabel("空间高 $p_h$ (行 $r$)", fontsize=8.4, labelpad=6)
    ax3d.set_zlabel("空间宽 $p_w$ (列 $c$)", fontsize=8.4, labelpad=5)
    ax3d.set_xlim(0, 5.5)
    ax3d.set_ylim(0, 5.5)
    ax3d.set_zlim(0, 5.5)
    ax3d.view_init(elev=22, azim=-52)
    ax3d.set_title("(a) 3D TMRoPE 三轴位置坐标立方体", fontsize=9.8, pad=6, color=PALETTE["ink"])
    ax3d.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # (b) Visual Head-Dimension Partition + 2-second Interleaving Blueprint
    ax2.set_xlim(0, 10.4)
    ax2.set_ylim(0, 5.65)
    ax2.axis("off")
    ax2.set_title("(b) 注意力头分块旋转矩阵与 2 秒音视频交错协议", fontsize=9.8, pad=6, color=PALETTE["ink"])

    # Card 1: Visual 128-dim Head Partition Bar + Exact Block-Diagonal Decomposition
    draw_box(ax2, 0.20, 3.70, 10.00, 1.82, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10, zorder=2)
    ax2.text(
        5.20, 5.30,
        "单注意力头旋转分解（$d_h = 128 \\to 64$ 复数对，分段 $[16, 24, 24]$）",
        ha="center", va="center", fontsize=8.1, color=PALETTE["blue"], fontweight="semibold", zorder=4,
    )
    # Proportional head-dimension bar (total width 9.40: 32/128=2.35, 48/128=3.525, 48/128=3.525)
    draw_box(ax2, 0.50, 4.66, 2.30, 0.44, "$R_T(p_t)$ · 32 维（16 对）", fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=6.9, text_color="#FFFFFF", rounding=0.05, zorder=4)
    draw_box(ax2, 2.88, 4.66, 3.46, 0.44, "$R_H(p_h)$ · 48 维（24 对）", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.4, text_color="#FFFFFF", rounding=0.05, zorder=4)
    draw_box(ax2, 6.42, 4.66, 3.48, 0.44, "$R_W(p_w)$ · 48 维（24 对）", fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=7.4, text_color="#FFFFFF", rounding=0.05, zorder=4)
    ax2.text(
        5.20, 4.14,
        "$R_\\Theta(p) = \\mathrm{diag}(R_T(p_t),\\; R_H(p_h),\\; R_W(p_w))$\n"
        "• 文本退化自检：令 $p=(n,n,n)$，三块共用位置 $n$，严格等价标准 $1\\mathrm{D}$ RoPE！",
        ha="center", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    # Card 2: 2-second Audio-Video Interleaving Sequence
    draw_box(ax2, 0.20, 1.92, 10.00, 1.58, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10, zorder=2)
    ax2.text(
        5.20, 3.26,
        "流式 $2\\,\\mathrm{s}$ 音视频时间片交错序列（同窗音画共享 $p_t$）",
        ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight="semibold", zorder=4,
    )
    blocks = [
        (0.44, 2.08, "视觉块 $0$–$2\\,\\mathrm{s}$\n$p_t \\in [0, 50)$", TINTS["blue"], PALETTE["blue"]),
        (2.90, 2.08, "音频块 $0$–$2\\,\\mathrm{s}$\n$p_t \\in [0, 50)$", TINTS["teal"], PALETTE["teal"]),
        (5.42, 2.08, "视觉块 $2$–$4\\,\\mathrm{s}$\n$p_t \\in [50, 100)$", TINTS["rust"], PALETTE["rust"]),
        (7.88, 2.08, "音频块 $2$–$4\\,\\mathrm{s}$\n$p_t \\in [50, 100)$", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for bx, bw, btxt, bfc, bec in blocks:
        draw_box(ax2, bx, 2.16, bw, 0.84, btxt, fc=bfc, ec=bec, lw=1.05, fontsize=7.45, rounding=0.07, zorder=4)
    for ax0, ax1 in [(2.55, 2.87), (5.01, 5.39), (7.53, 7.85)]:
        draw_arrow(ax2, (ax0, 2.58), (ax1, 2.58), color=PALETTE["ink"], lw=1.15, head_length=4.5, head_width=2.8, zorder=5)
    # Sync brackets showing shared clock window
    ax2.plot([0.52, 4.90], [2.03, 2.03], color=PALETTE["teal"], lw=1.0, zorder=4)
    ax2.plot([5.50, 9.88], [2.03, 2.03], color=PALETTE["rust"], lw=1.0, zorder=4)

    # Card 3: Physical Clock Motivation
    draw_box(
        ax2, 0.20, 0.14, 10.00, 1.60,
        "为何必须用物理时钟 $p_t = \\lfloor \\tau / 40\\,\\mathrm{ms} \\rfloor$ 而非简单序列下标？\n"
        "• 若用序列下标，1 帧视频（数百图块）会把相邻音频强行推远，破坏唇音与音画事件同步；\n"
        "• 绑定统一 $40\\,\\mathrm{ms}$ 时钟后，同毫秒画面与声波满足 $\\Delta p_t = 0$，跨模态注意力精准锁定。",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=7.45, ha="left", pad_x=0.22, linespacing=1.44, rounding=0.10, zorder=3,
    )

    return save_concept_png(fig, FIG_DIR / "fig103_concept_tmrope_3d_cube.png")


GENERATORS = [
    make_fig88_concept_gate_roadmap,
    make_fig89_concept_stft_uncertainty,
    make_fig90_concept_causal_gqa,
    make_fig91_concept_rvq_fsq_geometry,
    make_fig92_concept_otcfm_vs_diffusion,
    make_fig93_concept_five_model_boundaries,
    make_fig94_concept_six_paradigms_io,
    make_fig95_concept_waveform_to_llm_chain,
    make_fig96_concept_ssl_masking_hubert_beats,
    make_fig97_concept_five_adapters,
    make_fig98_concept_vq_ste_gradient,
    make_fig99_concept_split_rvq_mimi,
    make_fig100_concept_code2wav_vs_dit,
    make_fig101_concept_four_ar_patterns,
    make_fig102_concept_thinker_talker_qwen3,
    make_fig103_concept_tmrope_3d_cube,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total concept Part-1 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
