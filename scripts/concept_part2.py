#!/usr/bin/env python3
"""Deterministic concept & visual-proof diagrams generator (Part 2: fig104 .. fig115).

Generates all 12 Phase-2 concept/visual-proof diagrams for Chapters 5–8 with
256-color adaptive palette quantization and embedded SHA-256 provenance chunks.
Self-contained: imports only standard libraries, numpy, matplotlib, and Pillow.

Usage (from repository root):
    .venv/bin/python scripts/concept_part2.py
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
SCRIPT_REL = "scripts/concept_part2.py"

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
    header_h: float = 0.42,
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
    cycles: float = 4.0,
    phase: float = 0.0,
    lw: float = 1.15,
    zorder: int = 5,
) -> None:
    xs = np.linspace(x0, x1, 90)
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
# Chapter 5 Concept Diagrams: fig104 .. fig106
# ---------------------------------------------------------------------------

def make_fig104_concept_llm_asr_pipeline() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.6),
        (0, 13.4),
        (0, 5.6),
        "Encoder–Adaptor–LLM 语音识别全链路架构（帧率逐级压缩 · 三类适配器 · 热词与 ITN 桥接）",
    )

    # Top temporal-compression rate ribbon
    rate_pills = [
        (0.20, 2.18, "波形 $16\\,\\mathrm{kHz} \\to 100\\,\\mathrm{Hz}$", PALETTE["slate"], TINTS["slate"]),
        (2.74, 2.34, "编码器帧率 $50 / 25\\,\\mathrm{Hz}$", PALETTE["blue"], TINTS["blue"]),
        (5.44, 2.74, "降采样 $\\times k \\to 12.5\\,\\mathrm{Hz}$", PALETTE["teal"], TINTS["teal"]),
        (8.54, 2.40, "多模态拼接序列 ($\\mathrm{Prompt+Audio}$)", PALETTE["ochre"], TINTS["ochre"]),
        (11.30, 1.90, "书面 / 口语双形态输出", PALETTE["rust"], TINTS["rust"]),
    ]
    for rx, rw, rtxt, rec, rfc in rate_pills:
        draw_box(ax, rx, 5.06, rw, 0.36, rtxt, fc=rfc, ec=rec, lw=0.95, fontsize=7.2, text_color=rec, rounding=0.07)

    # Stage 1: VAD & Acoustic Frontend
    draw_header_card(ax, 0.20, 1.72, 2.18, 3.18, "1. 前端与流式门控", ec=PALETTE["slate"], fc=TINTS["slate"], title_fs=7.9)
    # Mini VAD waveform visualization
    draw_box(ax, 0.32, 3.38, 1.94, 0.92, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.06, zorder=4)
    ax.add_patch(Rectangle((0.36, 3.44), 0.42, 0.56, facecolor="#E8E5DE", edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((0.80, 3.44), 1.00, 0.56, facecolor=TINTS["teal"], edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((1.82, 3.44), 0.40, 0.56, facecolor="#E8E5DE", edgecolor="none", zorder=4))
    ax.plot([0.38, 0.76], [3.72, 3.72], color=PALETTE["muted"], lw=0.9, ls=":", zorder=5)
    draw_wave_segment(ax, 0.82, 1.78, 3.72, 0.20, PALETTE["teal"], cycles=5.0, lw=1.15, zorder=5)
    ax.plot([1.84, 2.20], [3.72, 3.72], color=PALETTE["muted"], lw=0.9, ls=":", zorder=5)
    ax.text(1.29, 4.14, "FireRedVAD 静音门控", ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=6)
    # Dense 100 Hz Mel strip
    ax.text(1.29, 3.14, "80 / 128-Mel ($100\\,\\mathrm{Hz}$)", ha="center", va="center", fontsize=7.2, color=PALETTE["ink"], zorder=5)
    draw_frame_strip(ax, 0.36, 2.66, 1.86, 0.30, 16, TINTS["blue"], PALETTE["slate"], gap=0.015, zorder=5)
    ax.text(1.29, 2.18, "窗长 $25\\,\\mathrm{ms}$ · 步移 $10\\,\\mathrm{ms}$\n过滤静音，源头抑幻觉",
            ha="center", va="center", fontsize=7.2, color=PALETTE["muted"], linespacing=1.35, zorder=5)

    # Stage 2: Audio Encoder
    draw_header_card(ax, 2.74, 1.72, 2.34, 3.18, "2. 连续语音编码器", ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=7.9)
    draw_box(ax, 2.88, 3.42, 2.06, 0.88,
             "• Whisper / SenseVoice\n• FastConformer (Canary)\n• Qwen3 AuT (~0.65B)",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.10, zorder=4)
    ax.text(3.91, 3.14, "下采样声学帧 ($50 / 25\\,\\mathrm{Hz}$)", ha="center", va="center", fontsize=7.1, color=PALETTE["blue"], zorder=5)
    draw_frame_strip(ax, 2.94, 2.66, 1.94, 0.30, 8, "#C7DCF0", PALETTE["blue"], gap=0.03, zorder=5)
    draw_box(ax, 2.88, 1.88, 2.06, 0.58,
             "输出张量 $[B, T_e, d_a]$\n冻结或低 $\\mathrm{lr}$ 微调",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.2, zorder=4)

    # Stage 3: 3 Registered Adaptors
    draw_header_card(ax, 5.44, 1.72, 2.74, 3.18, "3. 跨模态降采样适配器", ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=7.9)
    draw_box(ax, 5.58, 3.68, 2.46, 0.62,
             "A. Linear 帧拼接 (步长 $k$)\n$[B, T_e/k, k \\cdot d_a] \\to$ 2 层 MLP",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15, zorder=4)
    draw_box(ax, 5.58, 2.96, 2.46, 0.60,
             "B. Window Q-Former\n64 可学习查询 $\\times\\ 0.33\\,\\mathrm{s}$ 窗",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15, zorder=4)
    draw_box(ax, 5.58, 2.24, 2.46, 0.60,
             "C. Transformer 适配器\n步长拼接 + 2 层自注意力",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15, zorder=4)
    ax.text(5.60, 1.96, "$12.5\\,\\mathrm{Hz}$:", ha="left", va="center", fontsize=7.1, color=PALETTE["teal"], zorder=5)
    draw_frame_strip(ax, 6.42, 1.84, 1.60, 0.24, 4, "#BCE2D9", PALETTE["teal"], gap=0.06, zorder=5)

    # Stage 4: Pretrained LLM Decoder
    draw_header_card(ax, 8.54, 1.72, 2.40, 3.18, "4. 预训练 LLM 解码器", ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=7.9)
    draw_box(ax, 8.68, 3.74, 2.12, 0.56,
             "Qwen3 / Llama / Granite\n冻结或 LoRA ($r = 8$–$32$)",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.15, zorder=4)
    # Visual token stream concatenation
    ax.text(9.74, 3.50, "输入嵌入拼接流：", ha="center", va="center", fontsize=7.1, color=PALETTE["ink"], zorder=5)
    draw_box(ax, 8.68, 2.96, 0.64, 0.38, "指令", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.85, fontsize=7.0, rounding=0.05, zorder=5)
    draw_box(ax, 9.38, 2.96, 0.68, 0.38, "热词表", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.0, rounding=0.05, zorder=5)
    draw_box(ax, 10.12, 2.96, 0.68, 0.38, "音频帧", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.0, rounding=0.05, zorder=5)
    draw_box(ax, 8.68, 1.88, 2.12, 0.90,
             "自回归解码 $p(y_i \\mid y_{<i}, \\mathbf{H}_a)$\n世界知识消歧同音词与\n中英代码切换 (CS)",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.1, zorder=4)

    # Stage 5: Dual-Form Post-ASR Layer
    draw_header_card(ax, 11.30, 1.72, 1.90, 3.18, "5. 后处理与校准", ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=7.8)
    draw_box(ax, 11.42, 3.72, 1.66, 0.58,
             "REQUIRE-ITN 规范\nFORBID-ITN 禁改",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, fontsize=7.1, zorder=4)
    draw_box(ax, 11.42, 1.88, 1.66, 1.66,
             "• 标点与大小写恢复\n• 噪声置信度校准\n• 幻觉子空间投影\n  抑制静音复读",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.10, zorder=4)

    # Main pipeline horizontal arrows (cleanly centered in 0.36 gaps)
    draw_arrow(ax, (2.41, 3.25), (2.71, 3.25), color=PALETTE["slate"], lw=1.6)
    draw_arrow(ax, (5.11, 3.25), (5.41, 3.25), color=PALETTE["blue"], lw=1.6)
    draw_arrow(ax, (8.21, 3.25), (8.51, 3.25), color=PALETTE["teal"], lw=1.6)
    draw_arrow(ax, (10.97, 3.25), (11.27, 3.25), color=PALETTE["ochre"], lw=1.6)

    # Bottom-Left Auxiliary CTC Branch (generous 0.44 vertical gap for arrow)
    draw_box(ax, 0.20, 0.22, 6.20, 1.06, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, rounding=0.10)
    draw_box(ax, 0.34, 0.84, 2.38, 0.34, "可选辅助 CTC 支路", fc=PALETTE["plum"], ec=PALETTE["plum"],
             fontsize=7.4, text_color="#FFFFFF", rounding=0.06, zorder=4)
    draw_box(ax, 2.86, 0.84, 3.40, 0.34,
             "$\\mathcal{L} = (1-\\lambda)\\mathcal{L}_{\\mathrm{CE}} + \\lambda\\mathcal{L}_{\\mathrm{CTC}}$",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.4, rounding=0.06, zorder=4)
    ax.text(0.36, 0.50,
            "直挂编码器输出：加速对齐收敛并提供帧级强制时间戳（FunASR LLMASR / Qwen3-ForcedAligner）",
            ha="left", va="center", fontsize=6.95, color=PALETTE["ink"], zorder=5)
    draw_arrow(ax, (3.91, 1.69), (3.91, 1.31), color=PALETTE["plum"], lw=1.5, ls="--")

    # Bottom-Right Contextual Biasing & 3-Mode Streaming Tradeoff
    draw_box(ax, 6.76, 0.22, 6.44, 1.06, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.15, rounding=0.10)
    ax.text(6.94, 1.04, "上下文热词偏置（Contextual Biasing）与三模式流式折中：",
            ha="left", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 6.92, 0.36, 1.88, 0.48, "native 流式\n延迟 $\\approx 100\\,\\mathrm{ms}$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)
    draw_box(ax, 8.98, 0.36, 1.94, 0.48, "windowed 固定窗\n有界算力 / 局部重译",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)
    draw_box(ax, 11.10, 0.36, 1.96, 0.48, "accumulated 全量\n最高精度 + LCP 确认",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)
    draw_arrow(ax, (9.74, 1.31), (9.74, 1.69), color=PALETTE["blue"], lw=1.5, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig104_concept_llm_asr_pipeline.png")


def make_fig105_concept_rnnt_lattice_stabilizer() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.4),
        (0, 13.4),
        (0, 5.4),
        "RNN-T / TDT 二维对齐网格与流式端点/部分结果稳定器（sherpa-asr-mic 参考架构）",
    )

    # Left panel: 2D (t, u) RNN-T / TDT lattice
    draw_header_card(
        ax, 0.20, 0.24, 6.20, 4.86,
        "(a) RNN-T 逐帧网格 vs. TDT 联合时长跳帧 $(t, u)$",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.42, title_fs=8.2,
    )

    gx0, gy0 = 1.38, 1.48
    dx, dy = 0.88, 0.84
    rnnt_nodes = {(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3)}
    tdt_nodes = {(0, 0), (1, 1), (3, 2), (5, 3)}

    # Grid lines and nodes
    for ti in range(6):
        ax.text(gx0 + ti * dx, gy0 - 0.34, f"$t={ti}$", ha="center", va="center", fontsize=7.7, color=PALETTE["muted"])
        for ui in range(4):
            cx, cy = gx0 + ti * dx, gy0 + ui * dy
            if ti < 5:
                ax.plot([cx + 0.11, cx + dx - 0.11], [cy, cy], color="#D6CFC2", lw=0.85, ls=":", zorder=2)
            if ui < 3:
                ax.plot([cx, cx], [cy + 0.11, cy + dy - 0.11], color="#D6CFC2", lw=0.85, ls=":", zorder=2)
            if (ti, ui) in tdt_nodes:
                nfc, nec, nlw = TINTS["teal"], PALETTE["teal"], 1.4
            elif (ti, ui) in rnnt_nodes:
                nfc, nec, nlw = TINTS["rust"], PALETTE["rust"], 1.15
            else:
                nfc, nec, nlw = "#FFFFFF", PALETTE["slate"], 0.85
            ax.add_patch(Circle((cx, cy), 0.11, facecolor=nfc, edgecolor=nec, lw=nlw, zorder=4))

    u_lbls = ["BOS ($u=0$)", "$u=1$ (你)", "$u=2$ (好)", "$u=3$ (啊)"]
    for ui, ul in enumerate(u_lbls):
        ax.text(gx0 - 0.20, gy0 + ui * dy, ul, ha="right", va="center", fontsize=7.5, color=PALETTE["ink"])

    # Standard RNN-T path (horizontal blank epsilon + vertical emit)
    rnnt_pts = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3)]
    for (t0, u0), (t1, u1) in zip(rnnt_pts[:-1], rnnt_pts[1:]):
        x0, y0 = gx0 + t0 * dx, gy0 + u0 * dy
        x1, y1 = gx0 + t1 * dx, gy0 + u1 * dy
        if u0 == u1:
            draw_arrow(ax, (x0 + 0.12, y0), (x1 - 0.12, y1), color=PALETTE["rust"], lw=1.65, head_length=5.0, head_width=3.0, zorder=5)
            ax.text((x0 + x1) / 2.0, y0 - 0.16, "$\\varepsilon$", ha="center", va="center", fontsize=7.3, color=PALETTE["rust"], zorder=6)
        else:
            draw_arrow(ax, (x0, y0 + 0.12), (x1, y1 - 0.12), color=PALETTE["rust"], lw=1.65, head_length=5.0, head_width=3.0, zorder=5)

    # TDT jump arcs with clean duration pills placed clear of nodes & arcs
    tdt_jumps = [
        ((0, 0), (1, 1), -0.26, (0.24, 0.80), "(你, $d=1$)"),
        ((1, 1), (3, 2), -0.26, (1.58, 1.76), "(好, $d=2$)"),
        ((3, 2), (5, 3), -0.24, (3.56, 2.76), "(啊, $d=2$)"),
    ]
    for (t0, u0), (t1, u1), rad, (lt, lu), lbl in tdt_jumps:
        draw_arrow(
            ax,
            (gx0 + t0 * dx + 0.08, gy0 + u0 * dy + 0.09),
            (gx0 + t1 * dx - 0.11, gy0 + u1 * dy - 0.04),
            color=PALETTE["teal"], lw=2.2, rad=rad, head_length=6.0, head_width=3.6, zorder=6,
        )
        ax.text(
            gx0 + lt * dx,
            gy0 + lu * dy,
            lbl,
            ha="center",
            va="center",
            fontsize=6.9,
            color=PALETTE["teal"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=0.75),
            zorder=7,
        )

    # Bottom legend card inside Panel (a)
    draw_box(
        ax, 0.40, 0.38, 5.80, 0.66,
        "砖红折线：标准 RNN-T（水平走空白 $\\varepsilon$，垂直发 token，须遍历 $T+U$ 步）\n"
        "青绿弧线：TDT 联合预测 $(y, d)$ 跳过连续冗余空白帧，解码提速 $2$–$5{\\times}$",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, fontsize=7.2, ha="left", pad_x=0.14, zorder=4,
    )

    # Right panel: sherpa-asr-mic 3-stage streaming stabilizer & endpointing
    draw_header_card(
        ax, 6.66, 0.24, 6.54, 4.86,
        "(b) 端侧流式防闪烁稳定器与三规则端点检测管线",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.42, title_fs=8.2,
    )

    # Stage 1 (Top Row): Audio Chunk + 4-Frame Majority/LCP Ring Buffer
    draw_box(
        ax, 6.86, 3.60, 2.28, 0.88,
        "$100\\,\\mathrm{ms}$ 麦克风块流\nZipformer Beam Search\n(paths $= 8$)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.2, zorder=4,
    )
    draw_box(ax, 9.54, 3.60, 3.46, 0.88, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, zorder=4)
    ax.text(11.27, 4.30, "4 帧历史队列 (deque $= 4$)：多数票 / LCP",
            ha="center", va="center", fontsize=7.2, color=PALETTE["teal"], zorder=5)
    # 4 slot pills inside ring buffer (generous gaps)
    slot_texts = ["今天天", "今天", "今天", "今天"]
    for si, st in enumerate(slot_texts):
        sfc = "#FFFFFF" if si == 0 else "#C8EAE2"
        sec = PALETTE["rust"] if si == 0 else PALETTE["teal"]
        draw_box(ax, 9.66 + si * 0.83, 3.74, 0.71, 0.38, st, fc=sfc, ec=sec, lw=0.85, fontsize=7.1, rounding=0.05, zorder=5)
    draw_arrow(ax, (9.17, 4.04), (9.51, 4.04), color=PALETTE["blue"], lw=1.5)

    # Stage 2 (Middle Row): Visual Stutter Sanitizer
    draw_box(ax, 6.86, 2.08, 6.14, 1.18, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, zorder=4)
    ax.text(7.04, 3.04, "中文流式口吃清洗器 (sanitize_transcript)",
            ha="left", va="center", fontsize=7.6, color=PALETTE["ochre"], zorder=5)
    # Visual pair 1: stutter collapse
    draw_box(ax, 7.04, 2.24, 1.10, 0.56, "今今天天\n(异常口吃)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.9, rounding=0.06, zorder=5)
    draw_arrow(ax, (8.18, 2.52), (8.52, 2.52), color=PALETTE["rust"], lw=1.35)
    draw_box(ax, 8.56, 2.24, 0.92, 0.56, "今天\n(折叠)", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=5)
    # Visual pair 2: reduplication whitelist
    draw_box(ax, 9.74, 2.24, 3.08, 0.56,
             "白名单保护自然叠词 (SAFE_REDUPLICATION)\n妈 / 爸 / 慢 / 刚 / 看 / 点 / 哈 $\\to$ 原样保留",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.95, rounding=0.06, zorder=5)
    draw_arrow(ax, (11.27, 3.57), (11.27, 3.29), color=PALETTE["teal"], lw=1.5)

    # Stage 3 (Bottom Row): 3-Rule Endpointing Timeline
    draw_box(ax, 6.86, 0.42, 6.14, 1.32, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, zorder=4)
    ax.text(7.04, 1.52, "三规则端点触发器（任一命中即提交 [final] 并重置流状态）：",
            ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=5)
    rules = [
        (7.02, 1.84, "Rule 1 (无词静音)\n尾部 $\\geq 1.8\\,\\mathrm{s}$\n防长空等卡死", TINTS["slate"], PALETTE["slate"]),
        (9.02, 1.88, "Rule 2 (已出词静音)\n尾部 $\\geq 0.45\\,\\mathrm{s}$\n快速切句低延迟", TINTS["teal"], PALETTE["teal"]),
        (11.06, 1.80, "Rule 3 (时长上限)\n单句 $\\geq 12.0\\,\\mathrm{s}$\n防独白撑爆缓冲", "#FFFFFF", PALETTE["rust"]),
    ]
    for rx, rw, rtxt, rfc, rec in rules:
        draw_box(ax, rx, 0.56, rw, 0.78, rtxt, fc=rfc, ec=rec, lw=0.9, fontsize=7.0, rounding=0.06, zorder=5)
    draw_arrow(ax, (9.93, 2.05), (9.93, 1.77), color=PALETTE["ochre"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig105_concept_rnnt_lattice_stabilizer.png")


def make_fig106_concept_sot_pit_diarization() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.5),
        (0, 13.4),
        (0, 5.5),
        "多人重叠语音识别与说话人日志三大范式：PIT 排列不变 · SOT 串行输出 · Sortformer 到达排序",
    )

    # Top: Two-Track Shared-Time Overlap Diagram (ZERO overlapping text!)
    draw_box(ax, 0.20, 3.82, 13.00, 1.44, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.2, rounding=0.10, zorder=2)
    ax.text(0.40, 5.06, "混叠多人会议双轨时间轴（存在 $10\\%$–$20\\%$ 语音重叠区）：",
            ha="left", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)

    # Shaded overlap zone [t=1.2s .. 2.5s] mapped to x in [4.35 .. 7.55]
    ax.add_patch(Rectangle((4.35, 3.94), 3.20, 0.96, facecolor="#F5DDD5", edgecolor=PALETTE["rust"], lw=0.9, ls="--", zorder=3))
    ax.text(5.95, 5.06, "重叠区 $[1.2, 2.5]\\,\\mathrm{s}$", ha="center", va="center", fontsize=7.4, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=PALETTE["rust"], lw=0.75), zorder=6)

    # Track A (upper) & Track B (lower)
    ax.text(0.42, 4.66, "轨 A", ha="left", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 1.00, 4.48, 6.55, 0.36, "说话人 A ($t=0.0\\,\\mathrm{s}$ 起)：“明天上午十点开会讨论……”",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.3, rounding=0.06, zorder=4)
    draw_box(ax, 9.25, 4.48, 3.70, 0.36, "说话人 A ($t=3.0\\,\\mathrm{s}$ 续讲)：“好的，没问题”",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.3, rounding=0.06, zorder=4)

    ax.text(0.42, 4.16, "轨 B", ha="left", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=5)
    draw_box(ax, 4.35, 3.98, 4.60, 0.36, "说话人 B ($t=1.2\\,\\mathrm{s}$ 插入)：“对，把预算表带上”",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.3, rounding=0.06, zorder=4)

    # Panel 1: PIT (Permutation Invariant Training)
    draw_header_card(ax, 0.20, 0.22, 4.06, 3.22, "1. 经典 PIT（并行多头 + 排列最小化）",
                     ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=7.9)
    # Visual crossed permutation assignment mechanism
    draw_box(ax, 0.40, 2.40, 1.32, 0.42, "输出头 #1 ($\\hat{y}_1$)", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.1, zorder=4)
    draw_box(ax, 0.40, 1.82, 1.32, 0.42, "输出头 #2 ($\\hat{y}_2$)", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.1, zorder=4)
    draw_box(ax, 2.78, 2.40, 1.28, 0.42, "真值轨 $y_A$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.1, zorder=4)
    draw_box(ax, 2.78, 1.82, 1.28, 0.42, "真值轨 $y_B$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.1, zorder=4)
    draw_arrow(ax, (1.78, 2.61), (2.72, 2.61), color=PALETTE["blue"], lw=1.2, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (1.78, 2.03), (2.72, 2.03), color=PALETTE["rust"], lw=1.2, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (1.78, 2.55), (2.72, 2.09), color=PALETTE["muted"], lw=1.0, ls="--", head_length=4.2, head_width=2.6)
    draw_arrow(ax, (1.78, 2.09), (2.72, 2.55), color=PALETTE["muted"], lw=1.0, ls="--", head_length=4.2, head_width=2.6)
    ax.text(2.25, 2.32, "$\\pi$", ha="center", va="center", fontsize=7.8, color=PALETTE["ink"],
            bbox=dict(boxstyle="circle,pad=0.10", facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.7), zorder=6)

    draw_box(ax, 0.40, 1.20, 3.66, 0.50,
             "$\\mathcal{L}_{\\mathrm{PIT}} = \\min_{\\pi \\in \\mathcal{S}_S} \\sum_{s=1}^{S} \\mathcal{L}(\\hat{y}_s, y_{\\pi(s)})$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, fontsize=7.4, zorder=4)
    draw_box(ax, 0.40, 0.36, 3.66, 0.74,
             "• 须预固定人数 $S$，枚举复杂度 $\\mathcal{O}(S!)$\n• 各头孤立解码，滑窗拼接易发生标签互换",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.12, zorder=4)

    # Panel 2: SOT (Serialized Output Training)
    draw_header_card(ax, 4.67, 0.22, 4.06, 3.22, "2. SOT（按起音时刻串行化单流 AR）",
                     ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=7.9)
    # Visual serialized token strip (cleanly spaced pills)
    ax.text(6.70, 2.74, "单一自回归序列（依 $t_{\\mathrm{start}}$ 排序，无需固定 $S$）：",
            ha="center", va="center", fontsize=7.2, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 4.82, 2.12, 0.94, 0.46, "A: 明天…", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=6.9, rounding=0.05, zorder=4)
    draw_box(ax, 5.84, 2.12, 0.48, 0.46, "<sc>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.8, rounding=0.05, zorder=4)
    draw_box(ax, 6.40, 2.12, 0.94, 0.46, "B: 预算…", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=6.9, rounding=0.05, zorder=4)
    draw_box(ax, 7.42, 2.12, 0.48, 0.46, "<sc>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.8, rounding=0.05, zorder=4)
    draw_box(ax, 7.98, 2.12, 0.60, 0.46, "A: 好的", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=6.8, rounding=0.05, zorder=4)

    draw_box(ax, 4.87, 1.48, 3.66, 0.46,
             "换人符 <sc> 解耦重叠话语，单头 LLM 共享对话语境",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.15, zorder=4)
    draw_box(ax, 4.87, 0.36, 3.66, 1.00,
             "• 天然兼容多说话人 LLM-ASR 统一自回归解码\n• 可泛化至未知人数 $S$ 的会议场景\n• 评测采用 cpWER / tcpWER (含时间容忍窗)",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.12, zorder=4)

    # Panel 3: Arrival-Time Sortformer & Powerset DiariZen
    draw_header_card(ax, 9.14, 0.22, 4.06, 3.22, "3. Sortformer / Powerset 日志融合",
                     ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=7.9)
    # Visual arrival-order track + crisp segmented powerset timeline bar
    ax.text(11.17, 2.74, "确定性到达排序 (Sort Loss) & 幂集重叠状态：",
            ha="center", va="center", fontsize=7.2, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 9.32, 2.30, 1.74, 0.32, "轨 1 = 首达 (A)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.0, rounding=0.05, zorder=4)
    draw_box(ax, 11.24, 2.30, 1.76, 0.32, "轨 2 = 次达 (B)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.0, rounding=0.05, zorder=4)
    ps_segs = [
        (9.32, 0.88, "$\\{A\\}$", TINTS["blue"], PALETTE["blue"]),
        (10.20, 1.08, "$\\{A,B\\}$", "#F5DDD5", PALETTE["rust"]),
        (11.28, 0.80, "$\\{B\\}$", TINTS["rust"], PALETTE["rust"]),
        (12.08, 0.92, "$\\{A\\}$", TINTS["blue"], PALETTE["blue"]),
    ]
    for px, pw, ptxt, pfc, pec in ps_segs:
        ax.add_patch(Rectangle((px, 1.78), pw, 0.36, facecolor=pfc, edgecolor=pec, lw=0.9, zorder=4))
        ax.text(px + pw / 2.0, 1.96, ptxt, ha="center", va="center", fontsize=7.1, color=PALETTE["ink"], zorder=5)

    draw_box(ax, 9.32, 0.36, 3.68, 1.28,
             "2025–2026 工业主流方案：\n• Sortformer：以到达先后彻底消解排列歧义，\n  流式 $>200{\\times}$ RTFx 并直连 Parakeet ASR\n• DiariZen：剪枝 WavLM + 幂集重叠分类 +\n  全局 VBx 聚类消除长会议身份漂移",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.05, ha="left", pad_x=0.12, zorder=4)

    # Downward arrows from top timeline to the 3 paradigm cards
    draw_arrow(ax, (2.23, 3.79), (2.23, 3.47), color=PALETTE["rust"], lw=1.6)
    draw_arrow(ax, (6.70, 3.79), (6.70, 3.47), color=PALETTE["blue"], lw=1.6)
    draw_arrow(ax, (11.17, 3.79), (11.17, 3.47), color=PALETTE["teal"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig106_concept_sot_pit_diarization.png")


# ---------------------------------------------------------------------------
# Chapter 6 Concept Diagrams: fig107 .. fig109
# ---------------------------------------------------------------------------

def make_fig107_concept_ar_vs_cfm_maskgct() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.6),
        (0, 13.4),
        (0, 5.6),
        "现代零样本语音合成三大架构范式对比：AR 编解码 LM · 非自回归 OT-CFM · 掩码生成 MaskGCT",
    )

    # Column A: AR Semantic LM + Causal CFM
    draw_header_card(
        ax, 0.20, 0.22, 4.10, 5.06,
        "范式 A：AR 语义 LM + 因果流匹配\n代表：CosyVoice 2/3 · Qwen3-TTS",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.54, title_fs=7.7, rounding=0.12,
    )
    draw_box(ax, 0.38, 4.02, 3.74, 0.48, "输入：文本 token + $3\\,\\mathrm{s}$ 音色提示",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.3, zorder=4)
    draw_arrow(ax, (2.25, 3.99), (2.25, 3.75), color=PALETTE["blue"], lw=1.4)

    # Visual mechanism A: Causal mask matrix + AR token chain
    draw_box(ax, 0.38, 2.38, 3.74, 1.34, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(2.25, 3.55, "自回归语义码生成 ($25\\,\\mathrm{Hz}$ FSQ / $12.5\\,\\mathrm{Hz}$ RVQ)",
            ha="center", va="center", fontsize=7.1, color=PALETTE["blue"], zorder=5)
    # 4x4 lower-triangular causal attention mask icon on left
    mx0, my0, msz = 0.56, 2.66, 0.16
    for r in range(4):
        for c in range(4):
            filled = c <= r
            mfc = "#5D92C5" if filled else "#ECEAE4"
            ax.add_patch(Rectangle((mx0 + c * msz, my0 + (3 - r) * msz), msz - 0.015, msz - 0.015,
                                   facecolor=mfc, edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(mx0 + 2 * msz, my0 - 0.14, "因果掩码", ha="center", va="center", fontsize=6.6, color=PALETTE["muted"], zorder=5)
    # Sequential AR tokens on right
    ar_toks = ["$s_1$", "$s_2$", "$s_3$", "$s_4$"]
    for idx, tok in enumerate(ar_toks):
        tx = 1.48 + idx * 0.64
        draw_box(ax, tx, 2.84, 0.46, 0.38, tok, fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.3, rounding=0.05, zorder=5)
        if idx < 3:
            draw_arrow(ax, (tx + 0.48, 3.03), (tx + 0.62, 3.03), color=PALETTE["blue"], lw=1.1, head_length=3.8, head_width=2.4)
    ax.text(2.74, 2.54, "$p(s_t \\mid s_{<t}, \\mathrm{text})$ 逐帧流式输出",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (2.25, 2.35), (2.25, 2.11), color=PALETTE["blue"], lw=1.4)
    draw_box(ax, 0.38, 1.42, 3.74, 0.66,
             "块感知因果 OT-CFM 或因果卷积 Code2Wav\n极低流式首包 TTFA $\\approx 97$–$150\\,\\mathrm{ms}$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.2, zorder=4)
    draw_box(ax, 0.38, 0.36, 3.74, 0.90,
             "优势：韵律自然、支持极低延迟流式首包\n风险：曝光偏差偶发复读/漏字，需 RAS / RL 约束",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.14, zorder=4)

    # Column B: Non-AR OT-CFM DiT
    draw_header_card(
        ax, 4.65, 0.22, 4.10, 5.06,
        "范式 B：非自回归 OT-CFM DiT\n代表：F5-TTS · E2-TTS · ZipVoice",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.54, title_fs=7.7, rounding=0.12,
    )
    draw_box(ax, 4.83, 4.02, 3.74, 0.48, "输入：[参考梅尔谱 $\\Vert$ 掩码区] + 填充字符",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.2, zorder=4)
    draw_arrow(ax, (6.70, 3.99), (6.70, 3.75), color=PALETTE["teal"], lw=1.4)

    # Visual mechanism B: Straight OT velocity field z_0 -> z_1
    draw_box(ax, 4.83, 2.38, 3.74, 1.34, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(6.70, 3.55, "双向 DiT / Zipformer 直线速度场 ODE ($10$–$32$ 步)",
            ha="center", va="center", fontsize=7.1, color=PALETTE["teal"], zorder=5)
    # z_0 noise bar and z_1 target mel bar connected by straight OT arrows
    draw_box(ax, 5.04, 2.66, 0.62, 0.66, "$\\mathbf{z}_0$\n高斯噪", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.85, fontsize=6.9, rounding=0.05, zorder=5)
    draw_box(ax, 7.74, 2.66, 0.62, 0.66, "$\\mathbf{z}_1$\n目标谱", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=6.9, rounding=0.05, zorder=5)
    for ay in (2.78, 2.99, 3.20):
        draw_arrow(ax, (5.72, ay), (7.68, ay), color=PALETTE["teal"], lw=1.35, head_length=4.5, head_width=2.8)
    ax.text(6.70, 3.34, "$\\mathbf{v}_\\theta(\\mathbf{z}_\\tau, \\tau) \\approx \\mathbf{z}_1 - \\mathbf{z}_0$",
            ha="center", va="center", fontsize=6.9, color=PALETTE["teal"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none"), zorder=6)
    ax.text(6.70, 2.52, "最优传输直线流 $\\tau \\in [0, 1]$，大幅减少积分步数",
            ha="center", va="center", fontsize=6.8, color=PALETTE["muted"], zorder=5)

    draw_arrow(ax, (6.70, 2.35), (6.70, 2.11), color=PALETTE["teal"], lw=1.4)
    draw_box(ax, 4.83, 1.42, 3.74, 0.66,
             "Sway Sampling + CFG ($w \\approx 2$) $\\to$ Vocos / BigVGAN\nZipVoice 去 CFG 蒸馏并行提速 $30{\\times}$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.15, zorder=4)
    draw_box(ax, 4.83, 0.36, 3.74, 0.90,
             "优势：零自回归复读循环、整句并行极快\n风险：须先定总时长；跨块流式衔接较难",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.14, zorder=4)

    # Column C: Non-AR Masked Generation (MaskGCT)
    draw_header_card(
        ax, 9.10, 0.22, 4.10, 5.06,
        "范式 C：非自回归掩码生成 (MaskGCT)\n代表：MaskGCT · SoundStorm 演进",
        ec=PALETTE["plum"], fc=TINTS["plum"], header_h=0.54, title_fs=7.7, rounding=0.12,
    )
    draw_box(ax, 9.28, 4.02, 3.74, 0.48, "两阶段：T2S (全句语义码) $\\to$ S2A (多级声学码)",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.2, zorder=4)
    draw_arrow(ax, (11.15, 3.99), (11.15, 3.75), color=PALETTE["plum"], lw=1.4)

    # Visual mechanism C: Iterative Parallel Unmasking Grid
    draw_box(ax, 9.28, 2.38, 3.74, 1.34, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(11.15, 3.55, "余弦置信度迭代去掩码 ($10$–$25$ 步并行解码)",
            ha="center", va="center", fontsize=7.1, color=PALETTE["plum"], zorder=5)
    grid_rows = [
        (3.22, "步 0", set()),
        (2.94, "步 $k$", {1, 3, 4, 6}),
        (2.66, "步 $N$", {0, 1, 2, 3, 4, 5, 6, 7}),
    ]
    for ry, rlbl, unmasked in grid_rows:
        ax.text(9.64, ry + 0.10, rlbl, ha="right", va="center", fontsize=6.8, color=PALETTE["muted"], zorder=5)
        for ci in range(8):
            cx = 9.76 + ci * 0.38
            is_open = ci in unmasked
            cfc = "#D6BDD8" if (is_open and ry > 2.80) else ("#BCE2D9" if is_open else "#EAE7E0")
            cec = PALETTE["plum"] if (is_open and ry > 2.80) else (PALETTE["teal"] if is_open else PALETTE["line"])
            ct = "$c$" if is_open else "M"
            ax.add_patch(Rectangle((cx, ry), 0.33, 0.21, facecolor=cfc, edgecolor=cec, lw=0.75, zorder=5))
            ax.text(cx + 0.165, ry + 0.105, ct, ha="center", va="center", fontsize=6.4, color=PALETTE["ink"], zorder=6)
    ax.text(11.15, 2.50, "掩码率 $\\gamma(t) = \\cos(\\pi t / 2)$，逐轮锁定高置信 token",
            ha="center", va="center", fontsize=6.8, color=PALETTE["muted"], zorder=5)

    draw_arrow(ax, (11.15, 2.35), (11.15, 2.11), color=PALETTE["plum"], lw=1.4)
    draw_box(ax, 9.28, 1.42, 3.74, 0.66,
             "双向全局上下文补全多级声学码本\n无需显式音素时长对齐器 $\\to$ 神经 Codec 解码",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.15, zorder=4)
    draw_box(ax, 9.28, 0.36, 3.74, 0.90,
             "优势：全局上下文建模韵律与音色极稳\n风险：默认整句生成，流式首包延迟偏高",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.1, ha="left", pad_x=0.14, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig107_concept_ar_vs_cfm_maskgct.png")


def make_fig108_concept_pre_tts_text_hygiene() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.2),
        (0, 13.4),
        (0, 5.2),
        "面向实时发声的 Pre-TTS 文本卫生管线（抑制 Markdown 朗读失真与多音字误读）",
    )

    # Stage 0: Raw LLM Output (Counterexample with highlighted dirty pills)
    draw_header_card(ax, 0.20, 1.54, 2.32, 3.30, "原始 LLM 书面输出", ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=7.8)
    ax.text(1.36, 4.16, "直接送 TTS 的典型灾难：", ha="center", va="center", fontsize=7.1, color=PALETTE["rust"], zorder=5)
    dirty_items = [
        (3.64, "**重点**", "读出星号"),
        (3.16, "\\$1.5k", "逐字母拼"),
        (2.68, "银行行长", "误读 xíng"),
        (2.20, "|---|---|", "卡顿静音"),
        (1.72, "https://…", "冗长拼读"),
    ]
    for dy, dtok, derr in dirty_items:
        draw_box(ax, 0.32, dy, 1.00, 0.34, dtok, fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=6.9, text_color=PALETTE["rust"], rounding=0.05, zorder=4)
        ax.text(1.40, dy + 0.17, f"$\\to$ {derr}", ha="left", va="center", fontsize=6.9, color=PALETTE["ink"], zorder=5)

    # Stage 1: Decoding-Time Logits Masking (with mini logit bar chart!)
    draw_header_card(ax, 2.86, 1.54, 2.36, 3.30, "1. 解码期禁词掩码", ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=7.8)
    draw_box(ax, 3.00, 2.74, 2.08, 1.48, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(4.04, 4.06, "采样前 Logit 约束分布", ha="center", va="center", fontsize=6.9, color=PALETTE["blue"], zorder=5)
    # Mini bar plot inside box (baseline at y=3.36)
    ax.plot([3.12, 4.96], [3.36, 3.36], color=PALETTE["slate"], lw=0.8, zorder=5)
    bars = [
        (3.22, 0.44, "今", PALETTE["blue"]),
        (3.54, 0.36, "天", PALETTE["blue"]),
        (3.86, 0.50, "重", PALETTE["blue"]),
        (4.20, -0.36, "*", PALETTE["rust"]),
        (4.50, -0.36, "#", PALETTE["rust"]),
        (4.78, -0.36, "|", PALETTE["rust"]),
    ]
    for bx, bh, blbl, bcol in bars:
        by = 3.36 if bh > 0 else 3.36 + bh
        ax.add_patch(Rectangle((bx - 0.09, by), 0.18, abs(bh), facecolor=bcol, edgecolor="none", alpha=0.85, zorder=5))
        ly = 3.22 if bh > 0 else 3.50
        ax.text(bx, ly, blbl, ha="center", va="center", fontsize=6.7, color=bcol, zorder=6)
    ax.text(4.49, 2.88, "$\\mathrm{logit} = -\\infty$", ha="center", va="center", fontsize=6.9, color=PALETTE["rust"], zorder=6)
    draw_box(ax, 3.00, 1.70, 2.08, 0.90,
             "forbidden_tokens 屏蔽\n(MiniCPM-o 4.5 / vLLM)\n或口语偏好对齐 (FaST)",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.0, zorder=4)

    # Stage 2: Text Normalization (NSW verbalization)
    draw_header_card(ax, 5.56, 1.54, 2.40, 3.30, "2. 非标准词规范化 TN", ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=7.8)
    ax.text(6.76, 4.14, "WFST / WeText / PolyNorm：", ha="center", va="center", fontsize=7.0, color=PALETTE["teal"], zorder=5)
    tn_pairs = [
        (3.52, "\\$1.5k", "一千五百美元"),
        (2.94, "2026/12", "二零二六年十二月"),
        (2.36, "3.14%", "百分之三点一四"),
    ]
    for ty, tsrc, tdst in tn_pairs:
        draw_box(ax, 5.68, ty, 0.72, 0.40, tsrc, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.8, fontsize=6.7, rounding=0.05, zorder=4)
        draw_arrow(ax, (6.43, ty + 0.20), (6.65, ty + 0.20), color=PALETTE["teal"], lw=1.15, head_length=3.6, head_width=2.3)
        draw_box(ax, 6.68, ty, 1.16, 0.40, tdst, fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.6, rounding=0.05, zorder=4)
    draw_box(ax, 5.68, 1.70, 2.16, 0.50, "网址与代码块自动摘要化口播",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.0, zorder=4)

    # Stage 3: G2P & Chinese Polyphone Disambiguation
    draw_header_card(ax, 8.30, 1.54, 2.38, 3.30, "3. G2P 与多音字消歧", ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=7.8)
    ax.text(9.49, 4.14, "上下文消歧 (g2pW / LLM)：", ha="center", va="center", fontsize=7.0, color=PALETTE["ochre"], zorder=5)
    draw_box(ax, 8.44, 3.48, 2.10, 0.46, "银行 $\\to$ yín háng", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.1, rounding=0.06, zorder=4)
    draw_box(ax, 8.44, 2.90, 2.10, 0.46, "步行 $\\to$ bù xíng", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=7.1, rounding=0.06, zorder=4)
    draw_box(ax, 8.44, 1.70, 2.10, 1.06,
             "行内拼音显式覆写：\n行长 $\\to$ [háng][zhǎng]\n(CosyVoice 3 / IndexTTS)",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.9, fontsize=7.0, zorder=4)

    # Stage 4: Streaming Phrase Buffer
    draw_header_card(ax, 11.02, 1.54, 2.18, 3.30, "4. 流式韵律分句", ec=PALETTE["plum"], fc=TINTS["plum"], title_fs=7.8)
    ax.text(12.11, 4.14, "增量短句流式推入声码器：", ha="center", va="center", fontsize=6.9, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 11.16, 3.48, 1.90, 0.46, "首块 $8$–$15$ 字 (极低 TTFA)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=6.9, rounding=0.06, zorder=4)
    draw_arrow(ax, (12.11, 3.45), (12.11, 3.24), color=PALETTE["plum"], lw=1.2, head_length=4.0, head_width=2.5)
    draw_box(ax, 11.16, 2.74, 1.90, 0.46, "后续按逗号 / 句号切块",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=6.9, rounding=0.06, zorder=4)
    draw_arrow(ax, (12.11, 2.71), (12.11, 2.50), color=PALETTE["plum"], lw=1.2, head_length=4.0, head_width=2.5)
    draw_box(ax, 11.16, 1.70, 1.90, 0.76, "语义完整块送入\nTalker / TTS 声码器",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.0, zorder=4)

    # Connecting arrows between the 5 stages
    for x0, x1, col in [
        (2.55, 2.83, PALETTE["rust"]),
        (5.25, 5.53, PALETTE["blue"]),
        (7.99, 8.27, PALETTE["teal"]),
        (10.71, 10.99, PALETTE["ochre"]),
    ]:
        draw_arrow(ax, (x0, 3.15), (x1, 3.15), color=col, lw=1.6)

    # Bottom Bidirectional Symmetry Strip
    draw_box(ax, 0.20, 0.22, 13.00, 1.04, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.1, rounding=0.10, zorder=2)
    draw_box(ax, 0.38, 0.78, 5.75, 0.36,
             "ASR 侧：声波 $\\to$ Post-ASR ITN $\\to$ 规范书面符号（供 LLM 精准推理）",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.2, rounding=0.06, zorder=4)
    ax.text(6.70, 0.96, "$\\Longleftrightarrow$", ha="center", va="center", fontsize=11.0, color=PALETTE["slate"], zorder=5)
    draw_box(ax, 7.26, 0.78, 5.75, 0.36,
             "TTS 侧：LLM 输出 $\\to$ Pre-TTS 文本卫生 $\\to$ 纯净口语流（防符号污染音频）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.2, rounding=0.06, zorder=4)
    ax.text(6.70, 0.46,
            "双向对称边界警示：语音 Agent 的多数“听感笨拙”不在声学模型，而在文本边界——须成对设计逆向规范化管线。",
            ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig108_concept_pre_tts_text_hygiene.png")


def make_fig109_concept_podcast_dialogue_prosody() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.6),
        (0, 13.4),
        (0, 5.6),
        "多说话人长时播客与对话式合成架构（上下文韵律继承 · 非语言 token · 零漂移长程建模）",
    )

    # Top: Multi-turn dialogue script with speaker badges & paralinguistic tags
    draw_box(ax, 0.20, 4.14, 13.00, 1.12, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10, zorder=2)
    ax.text(0.40, 5.02, "输入结构化对话剧本（说话人身份 + 情绪副语言 + 重叠提示）：",
            ha="left", va="center", fontsize=7.9, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 0.40, 4.30, 3.92, 0.50, "[S1 冷静] 你听说那个 $6.25\\,\\mathrm{Hz}$ 编解码器了吗？",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.2, rounding=0.06, zorder=4)
    draw_box(ax, 4.54, 4.30, 4.34, 0.50, "[S2 惊喜] (laughs) 听说了！延迟才 $160\\,\\mathrm{ms}$，真离谱！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.2, rounding=0.06, zorder=4)
    draw_box(ax, 9.10, 4.30, 3.90, 0.50, "[S1 接话] (sighs) 但声调细节还得靠流匹配补齐。",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.2, rounding=0.06, zorder=4)

    # Middle Card 1: Cross-turn Joint Acoustic-Text KV History
    draw_header_card(ax, 0.20, 1.82, 4.02, 1.98, "1. 跨轮次声学-文本联合历史", ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=7.8)
    # Visual interleaved KV token strip
    kv_toks = [
        (0.38, "$T_1$", TINTS["blue"], PALETTE["blue"]),
        (1.06, "$A_1$", "#C8EAE2", PALETTE["teal"]),
        (1.74, "$T_2$", TINTS["rust"], PALETTE["rust"]),
        (2.42, "$A_2$", "#F5DDD5", PALETTE["rust"]),
        (3.38, "$A_3$", TINTS["blue"], PALETTE["blue"]),
    ]
    for kx, ktxt, kfc, kec in kv_toks:
        draw_box(ax, kx, 2.86, 0.56, 0.36, ktxt, fc=kfc, ec=kec, lw=0.85, fontsize=7.2, rounding=0.05, zorder=4)
    draw_arrow(ax, (3.02, 3.04), (3.34, 3.04), color=PALETTE["teal"], lw=1.4, head_length=4.5, head_width=2.8)
    draw_box(ax, 0.36, 1.96, 3.70, 0.78,
             "缓存前序 (文本 token + 真实/已生声学码)\n使下一轮语速、停顿、情绪与笑声回响自然衔接",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.05, ha="left", pad_x=0.12, zorder=4)

    # Middle Card 2: Ultra-Low-Frame-Rate Backbone + Local Head
    draw_header_card(ax, 4.62, 1.82, 4.24, 1.98, "2. 超低帧率长程主干 + 局部解码", ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=7.8)
    draw_box(ax, 4.78, 2.90, 1.80, 0.34, "长程主干 ($7.5/12.5\\,\\mathrm{Hz}$)", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.9, rounding=0.05, zorder=4)
    draw_arrow(ax, (6.62, 3.07), (6.92, 3.07), color=PALETTE["ochre"], lw=1.3, head_length=4.2, head_width=2.6)
    draw_box(ax, 6.96, 2.90, 1.74, 0.34, "Depth / Diffusion 头", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.9, rounding=0.05, zorder=4)
    draw_box(ax, 4.78, 1.96, 3.92, 0.84,
             "• VibeVoice-1.5B：$7.5\\,\\mathrm{Hz}$ + Next-Token Diffusion (90 min)\n"
             "• Sesame CSM-1B：Llama + Depth 子网 (Mimi $12.5\\,\\mathrm{Hz}$)\n"
             "• Dia-1.6B：编解码器直生 [S1]/[S2] + 非语言事件",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=6.9, ha="left", pad_x=0.10, zorder=4)

    # Middle Card 3: Speaker Decoupling & Seamless Turn Splicing
    draw_header_card(ax, 9.26, 1.82, 3.94, 1.98, "3. 说话人解耦与轮次无缝拼接", ec=PALETTE["plum"], fc=TINTS["plum"], title_fs=7.8)
    draw_box(ax, 9.42, 2.90, 1.08, 0.34, "音色锚点 S1", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    draw_box(ax, 10.64, 2.90, 1.08, 0.34, "音色锚点 S2", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    draw_box(ax, 11.86, 2.90, 1.18, 0.34, "$30\\,\\mathrm{ms}$ 交叉淡化", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=6.6, rounding=0.05, zorder=4)
    draw_box(ax, 9.42, 1.96, 3.62, 0.84,
             "• 固定每人音色锚点嵌入，防止长播客身份漂移\n"
             "• 显式建模 $150$–$350\\,\\mathrm{ms}$ 间隙、吸气声与轻度重叠\n"
             "• 块边界平滑淡化消除拼接咔哒伪影",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=6.95, ha="left", pad_x=0.10, zorder=4)

    # Arrows connecting top -> middle & across middle
    draw_arrow(ax, (2.21, 4.11), (2.21, 3.83), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (6.74, 4.11), (6.74, 3.83), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (11.23, 4.11), (11.23, 3.83), color=PALETTE["plum"], lw=1.5)
    draw_arrow(ax, (4.25, 2.80), (4.59, 2.80), color=PALETTE["ink"], lw=1.5)
    draw_arrow(ax, (8.89, 2.80), (9.23, 2.80), color=PALETTE["ink"], lw=1.5)

    # Bottom: Plotted Multi-Speaker Prosody & F_0 Pitch Contour Timeline
    draw_box(ax, 0.20, 0.20, 13.00, 1.38, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.1, rounding=0.10, zorder=2)
    ax.text(0.40, 1.38, "输出多轮自然对话声学时间轴与基频 $F_0$ 韵律轮廓：",
            ha="left", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    # Left y-axis micro label for F_0
    ax.text(0.75, 0.78, "基频\n$F_0$", ha="center", va="center", fontsize=7.2, color=PALETTE["muted"], zorder=5)
    ax.plot([1.15, 1.15], [0.36, 1.18], color=PALETTE["line"], lw=1.0, zorder=3)
    ax.plot([1.15, 12.96], [0.36, 0.36], color=PALETTE["line"], lw=1.0, zorder=3)

    # Timeline colored regions
    segs = [
        (1.22, 3.55, TINTS["blue"], PALETTE["blue"], "S1 发声 ($F_0$ 平稳)"),
        (4.82, 1.12, TINTS["ochre"], PALETTE["ochre"], "笑声重叠"),
        (5.98, 3.50, TINTS["rust"], PALETTE["rust"], "S2 发声 ($F_0$ 上扬兴奋)"),
        (9.52, 0.96, TINTS["plum"], PALETTE["plum"], "叹气间隙"),
        (10.52, 2.40, TINTS["blue"], PALETTE["blue"], "S1 接续回应"),
    ]
    for sx, sw, sfc, sec, slbl in segs:
        ax.add_patch(Rectangle((sx, 0.40), sw, 0.78, facecolor=sfc, edgecolor=sec, lw=0.85, alpha=0.85, zorder=3))
        ax.text(sx + sw / 2.0, 0.52, slbl, ha="center", va="center", fontsize=6.9, color=sec, zorder=6)

    # Plot actual F_0 curves across the segments!
    x_s1 = np.linspace(1.34, 4.65, 60)
    y_s1 = 0.80 + 0.05 * np.sin(2.5 * (x_s1 - 1.34)) - 0.02 * (x_s1 - 1.34)
    ax.plot(x_s1, y_s1, color=PALETTE["blue"], lw=1.9, zorder=5)

    x_lg = np.linspace(4.90, 5.86, 45)
    y_lg = 0.88 + 0.12 * np.abs(np.sin(9.0 * (x_lg - 4.90)))
    ax.plot(x_lg, y_lg, color=PALETTE["ochre"], lw=1.7, ls="--", zorder=5)

    x_s2 = np.linspace(6.10, 9.36, 65)
    u2 = (x_s2 - 6.10) / 3.26
    y_s2 = 0.78 + 0.28 * np.sin(np.pi * u2) ** 0.75 + 0.06 * np.sin(10.0 * u2)
    ax.plot(x_s2, y_s2, color=PALETTE["rust"], lw=2.0, zorder=5)

    x_sg = np.linspace(9.62, 10.38, 30)
    y_sg = 0.86 - 0.16 * (x_sg - 9.62) / 0.76
    ax.plot(x_sg, y_sg, color=PALETTE["plum"], lw=1.6, ls=":", zorder=5)

    x_s3 = np.linspace(10.64, 12.80, 50)
    y_s3 = 0.82 + 0.06 * np.sin(3.0 * (x_s3 - 10.64))
    ax.plot(x_s3, y_s3, color=PALETTE["blue"], lw=1.9, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig109_concept_podcast_dialogue_prosody.png")


# ---------------------------------------------------------------------------
# Chapter 7 Concept Diagrams: fig110 .. fig112
# ---------------------------------------------------------------------------

def make_fig110_concept_lalm_caption_aqa() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.4),
        (0, 13.4),
        (0, 5.4),
        "通用音频理解大模型 (LALM) 统一架构：语音 + 音乐 + 环境音联合编码与多任务指令空间",
    )

    # Left: 3 Heterogeneous Acoustic Inputs with mini acoustic visuals
    # 1. Human Speech S
    draw_box(ax, 0.20, 3.54, 2.34, 1.32, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.37, 4.66, "人类语音 $S$", ha="center", va="center", fontsize=7.8, color=PALETTE["blue"], zorder=5)
    draw_wave_segment(ax, 0.42, 2.32, 4.24, 0.20, PALETTE["blue"], cycles=5.5, lw=1.2, zorder=5)
    ax.text(1.37, 3.78, "内容 · 语调 · 情绪 · 声纹\n($16\\,\\mathrm{kHz}$ / 长达 $10\\,\\mathrm{min}$)",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # 2. Environmental Acoustic Events E
    draw_box(ax, 0.20, 1.94, 2.34, 1.32, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.37, 3.06, "环境声学事件 $E$", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], zorder=5)
    # Impulsive bursts visual for acoustic events
    xs_e = np.linspace(0.42, 2.32, 80)
    ys_e = 2.64 + 0.18 * (
        np.exp(-((xs_e - 0.80) / 0.08) ** 2) * np.sin(36 * xs_e)
        + np.exp(-((xs_e - 1.55) / 0.14) ** 2) * np.sin(24 * xs_e)
        + 0.4 * np.exp(-((xs_e - 2.05) / 0.06) ** 2) * np.sin(45 * xs_e)
    )
    ax.plot(xs_e, ys_e, color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.text(1.37, 2.18, "警笛 · 雨声 · 撞击 · 方位\n(AudioSet / AudioCaps)",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # 3. Music & Singing M
    draw_box(ax, 0.20, 0.34, 2.34, 1.32, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.37, 1.46, "音乐与歌声 $M$", ha="center", va="center", fontsize=7.8, color=PALETTE["ochre"], zorder=5)
    # Harmonic spectral bars motif
    bar_hs = [0.16, 0.30, 0.22, 0.34, 0.18, 0.28, 0.32, 0.14, 0.26, 0.20]
    for bi, bh in enumerate(bar_hs):
        ax.add_patch(Rectangle((0.48 + bi * 0.18, 0.90), 0.12, bh, facecolor=PALETTE["ochre"], alpha=0.72, edgecolor="none", zorder=5))
    ax.text(1.37, 0.58, "和弦 · 节拍 · 乐器 · 曲式\n(RUL-MuchoMusic / MMAR)",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # Middle-Left: Dual vs Unified Audio Encoder (2 Generations)
    draw_header_card(ax, 2.94, 0.34, 3.12, 4.52, "声学编码器（两代演进）", ec=PALETTE["blue"], fc=PALETTE["bg"], title_fs=8.0)

    # Gen 1 Dual-Tower schematic
    draw_box(ax, 3.10, 2.48, 2.80, 1.76, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(4.50, 4.06, "初代：双塔互补 (SALMONN 范式)", ha="center", va="center", fontsize=7.3, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 3.22, 3.36, 1.10, 0.48, "Whisper\n(强语音内容)", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=5)
    draw_box(ax, 4.68, 3.36, 1.10, 0.48, "BEATs / CLAP\n(强音效音乐)", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=5)
    ax.text(4.50, 3.60, "$\\oplus$", ha="center", va="center", fontsize=9.5, color=PALETTE["blue"], zorder=6)
    ax.text(4.50, 2.88, "帧级特征拼接，消除“只听人声、\n漏听警笛”的语音偏置",
            ha="center", va="center", fontsize=6.95, color=PALETTE["ink"], linespacing=1.32, zorder=5)

    # Gen 2 Unified Tower schematic
    draw_box(ax, 3.10, 0.52, 2.80, 1.76, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(4.50, 2.10, "当代：统一全声学编码器 (2025–2026)", ha="center", va="center", fontsize=7.3, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 3.22, 1.36, 2.56, 0.52, "AF-Whisper (Audio Flamingo 3)\nAuT (Qwen3-Omni, $12.5\\,\\mathrm{Hz}$)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=5)
    ax.text(4.50, 0.90, "单塔联合预训练覆盖 $S \\cup E \\cup M$\n支持滑动长窗口 ($>10\\,\\mathrm{min}$ 音频)",
            ha="center", va="center", fontsize=6.95, color=PALETTE["ink"], linespacing=1.32, zorder=5)

    # Middle: Order-Preserving Projector with visual downsampling cells
    draw_header_card(ax, 6.46, 1.16, 1.72, 2.86, "保序投影器", ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.38, title_fs=7.8)
    ax.text(7.32, 3.36, "$50\\,\\mathrm{Hz}$ 帧流", ha="center", va="center", fontsize=6.9, color=PALETTE["muted"], zorder=5)
    draw_frame_strip(ax, 6.62, 2.98, 1.40, 0.24, 6, "#FFFFFF", PALETTE["ochre"], gap=0.025, zorder=5)
    draw_arrow(ax, (7.32, 2.94), (7.32, 2.66), color=PALETTE["ochre"], lw=1.3, head_length=4.2, head_width=2.6)
    draw_frame_strip(ax, 6.72, 2.38, 1.20, 0.24, 3, "#F1DFB6", PALETTE["ochre"], gap=0.04, zorder=5)
    ax.text(7.32, 2.20, "$12.5$–$25\\,\\mathrm{Hz}$", ha="center", va="center", fontsize=6.9, color=PALETTE["ochre"], zorder=5)
    ax.text(7.32, 1.62, "帧拼接 MLP 或\n步长卷积，保留\n精确时序供定位",
            ha="center", va="center", fontsize=7.0, color=PALETTE["ink"], linespacing=1.32, zorder=5)

    # Middle-Right: Unified Instruction LLM Backbone
    draw_header_card(ax, 8.56, 0.56, 2.22, 4.08, "通用指令 LLM 主干", ec=PALETTE["plum"], fc=TINTS["plum"], title_fs=7.9)
    draw_box(ax, 8.70, 3.44, 1.94, 0.56, "Qwen2.5 / Qwen3 /\nLlama-3 ($7$–$32\\,\\mathrm{B}$)",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.0, rounding=0.06, zorder=4)
    ax.text(9.67, 3.16, "统一多任务对话模板：", ha="center", va="center", fontsize=7.0, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 8.70, 2.62, 0.80, 0.36, "<audio>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    ax.text(9.67, 2.80, "$+$", ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], zorder=5)
    draw_box(ax, 9.84, 2.62, 0.80, 0.36, "用户问题", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    draw_arrow(ax, (9.67, 2.58), (9.67, 2.24), color=PALETTE["plum"], lw=1.3, head_length=4.5, head_width=2.8)
    draw_box(ax, 8.70, 0.78, 1.94, 1.42,
             "• 直接回答 / 叙事\n• <think> 声学思维链\n• 时间戳边界定位\n• 多轮音频追问对话",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.0, ha="left", pad_x=0.10, zorder=4)

    # Right: Four downstream capabilities via clean vertical bus (ZERO awkward bunching)
    outs = [
        (3.86, "音频描述 (AAC)\n细粒度声学事件叙事", TINTS["teal"], PALETTE["teal"]),
        (2.74, "音频问答 (AQA)\nMMAU / MMAR 多跳推理", TINTS["blue"], PALETTE["blue"]),
        (1.62, "情感与副语言 (SER)\n反语 · 情绪 · 说话人状态", TINTS["rust"], PALETTE["rust"]),
        (0.50, "时间定位与语音对话\n起止时间戳 · 多轮追问", TINTS["ochre"], PALETTE["ochre"]),
    ]
    bus_x = 11.02
    ax.plot([10.80, bus_x], [2.60, 2.60], color=PALETTE["plum"], lw=1.5, zorder=4)
    ax.plot([bus_x, bus_x], [0.92, 4.28], color=PALETTE["plum"], lw=1.5, zorder=4)
    for oy, otxt, ofc, oec in outs:
        draw_box(ax, 11.30, oy, 1.90, 0.84, otxt, fc=ofc, ec=oec, lw=1.05, fontsize=7.1, rounding=0.07, zorder=4)
        draw_arrow(ax, (bus_x, oy + 0.42), (11.27, oy + 0.42), color=oec, lw=1.35, head_length=4.8, head_width=3.0)

    # Left-to-middle arrows
    for y_in, col in [(4.20, PALETTE["blue"]), (2.60, PALETTE["teal"]), (1.00, PALETTE["ochre"])]:
        draw_arrow(ax, (2.57, y_in), (2.91, y_in), color=col, lw=1.45)
    draw_arrow(ax, (6.09, 2.60), (6.43, 2.60), color=PALETTE["blue"], lw=1.6)
    draw_arrow(ax, (8.21, 2.60), (8.53, 2.60), color=PALETTE["ochre"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig110_concept_lalm_caption_aqa.png")


def make_fig111_concept_inverted_scaling_mgrd() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.8),
        (0, 13.6),
        (0, 5.8),
        "音频思维链倒置缩放病灶诊断 vs. Step-Audio-R1 MGRD 模态锚定蒸馏（arXiv:2511.15848）",
    )

    # Top-Left Failure Branch: Inverted Scaling (STT)
    draw_box(ax, 0.20, 3.16, 9.26, 2.26, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.35, ls="--", rounding=0.12, zorder=2)
    draw_box(ax, 0.36, 4.90, 5.30, 0.40,
             "病灶分支：纯文本替代思考 STT（思考越长，音频注意力越坍塌）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], fontsize=7.6, text_color="#FFFFFF", rounding=0.06, zorder=4)

    draw_box(ax, 0.36, 3.36, 2.38, 1.32,
             "原始音频 $\\mathbf{X}_{\\mathrm{audio}}$\n含细微物理声学线索\n(降调反语 / 小调和弦)",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.1, zorder=4)
    draw_box(ax, 3.14, 3.36, 2.74, 1.32,
             "步骤 1：草率文字化\n在 <think> 开头凭文本先验\n虚构粗糙转写或声学标签",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, fontsize=7.1, zorder=4)
    draw_box(ax, 6.28, 3.36, 3.00, 1.32,
             "步骤 2：注意力脱离音频\n长链自回归不断自我强化假定，\n音频前缀注意力衰减至 $<10\\%$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.1, zorder=4)

    draw_arrow(ax, (2.77, 4.02), (3.11, 4.02), color=PALETTE["rust"], lw=1.5)
    draw_arrow(ax, (5.91, 4.02), (6.25, 4.02), color=PALETTE["rust"], lw=1.5)

    # Bottom-Left Solution Branch: MGRD -> ATT
    draw_box(ax, 0.20, 0.22, 9.26, 2.70, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    draw_box(ax, 0.36, 2.40, 5.55, 0.40,
             "解方闭环：MGRD 模态锚定推理蒸馏 $\\to$ 声学驱动思考 ATT",
             fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=7.6, text_color="#FFFFFF", rounding=0.06, zorder=4)

    draw_box(ax, 0.36, 0.42, 2.30, 1.56,
             "Stage 0 冷启动 SFT\nQwen2-Audio ($12.5\\,\\mathrm{Hz}$)\n+ Qwen2.5-32B 主干\n学会输出结构化\n<think> 声学证据链",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.0, zorder=4)
    draw_box(ax, 3.02, 0.42, 2.94, 1.56,
             "Stage 1 自蒸馏候选筛选\n采样 $G$ 条轨迹，双门控过滤：\n① 答案正确 $y_{\\mathrm{ans}} = y^*$\n② 思维链显式引用物理声学\n   (音高 / 频谱纹理 / 节奏)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=6.95, ha="left", pad_x=0.12, zorder=4)
    draw_box(ax, 6.32, 0.42, 2.96, 1.56,
             "Stage 2 迭代 SFT + GRPO\n复合奖励：\n$R = r_{\\mathrm{acc}} + \\lambda r_{\\mathrm{acoust}} + r_{\\mathrm{fmt}}$\n• $r_{\\mathrm{acoust}}$ 奖真实声学引用\n• $r_{\\mathrm{fmt}}$ 严防 RL 长度坍塌",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.95, ha="left", pad_x=0.12, zorder=4)

    draw_arrow(ax, (2.69, 1.20), (2.99, 1.20), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (5.99, 1.20), (6.29, 1.20), color=PALETTE["teal"], lw=1.5)

    # Clean M-round iteration feedback loop well clear of header & boxes
    draw_arrow(ax, (7.78, 2.02), (4.50, 2.02), color=PALETTE["ochre"], lw=1.5, ls="--", rad=0.14)
    ax.text(7.72, 2.58, "外层迭代 $M$ 轮自蒸馏 (ATT 强化)", ha="center", va="center",
            fontsize=7.2, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.75), zorder=6)

    # Right Visual-Proof Panel: Inverted vs Positive Scaling Mini-Plot
    draw_header_card(
        ax, 9.78, 0.22, 3.62, 5.20,
        "测试期思考预算缩放对比",
        ec=PALETTE["slate"], fc=PALETTE["bg"], header_h=0.40, title_fs=7.9, rounding=0.12,
    )

    # Mini plot coordinate frame inside [10.62..13.20] x [2.22..4.62]
    px0, px1, py0, py1 = 10.62, 13.20, 2.22, 4.62
    ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.9, zorder=3))
    # Subtle gridlines at 55%, 75%, 95%
    for acc_v, albl in [(55, "55%"), (75, "75%"), (95, "95%")]:
        gy = py0 + (acc_v - 50.0) / 55.0 * (py1 - py0)
        ax.plot([px0, px1], [gy, gy], color="#E8E4DC", lw=0.7, ls=":", zorder=4)
        ax.text(px0 - 0.06, gy, albl, ha="right", va="center", fontsize=6.5, color=PALETTE["muted"], zorder=5)
    ax.text(10.02, (py0 + py1) / 2.0, "Big-Bench Audio", ha="center", va="center",
            fontsize=6.9, color=PALETTE["ink"], rotation=90, zorder=5)
    ax.text((px0 + px1) / 2.0, py0 - 0.22, "思维链预算 (<think> tokens) $\\to$",
            ha="center", va="center", fontsize=6.8, color=PALETTE["ink"], zorder=5)

    # Plot curves (t in [0, 1])
    ts = np.linspace(0.05, 0.94, 40)
    xs_p = px0 + ts * (px1 - px0)
    # ATT / MGRD positive scaling: climbs from 78% to 98.7%
    att_acc = 77.0 + 21.7 * (1.0 - np.exp(-3.0 * ts)) / (1.0 - np.exp(-3.0))
    ys_att = py0 + (att_acc - 50.0) / 55.0 * (py1 - py0)
    ax.plot(xs_p, ys_att, color=PALETTE["teal"], lw=2.2, zorder=6)
    ax.scatter([xs_p[-1]], [ys_att[-1]], color=PALETTE["teal"], s=28, zorder=7)
    ax.text(xs_p[-1] - 0.04, ys_att[-1] - 0.22, "ATT / MGRD\n$98.7\\%$ (正缩放)",
            ha="right", va="top", fontsize=6.7, color=PALETTE["teal"], zorder=7)

    # STT inverted scaling: drops from 72% to 59.1%
    stt_acc = 72.0 - 12.9 * (ts ** 1.15)
    ys_stt = py0 + (stt_acc - 50.0) / 55.0 * (py1 - py0)
    ax.plot(xs_p, ys_stt, color=PALETTE["rust"], lw=2.0, ls="--", zorder=6)
    ax.scatter([xs_p[-1]], [ys_stt[-1]], color=PALETTE["rust"], s=26, zorder=7)
    ax.text(xs_p[-1] - 0.04, 3.30, "STT 倒置缩放\n$59.1\\%$ (越想越错)",
            ha="right", va="center", fontsize=6.7, color=PALETTE["rust"], zorder=7)

    # Bottom metrics summary box inside right panel
    draw_box(
        ax, 9.96, 0.40, 3.26, 1.46,
        "Step-Audio-R1 实证突破：\n"
        "• 五项基准均值 $68.3\\% \\to 83.6\\%$\n"
        "• Big-Bench Audio 达 $98.7\\%$\n"
        "• 恢复测试期正缩放，逼近闭源 SOTA",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.05, ha="left", pad_x=0.12, zorder=4,
    )

    # Connectors from left branches to right proof panel
    draw_arrow(ax, (9.49, 4.26), (9.75, 4.26), color=PALETTE["rust"], lw=1.6, ls="--")
    draw_arrow(ax, (9.49, 1.48), (9.75, 1.48), color=PALETTE["teal"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig111_concept_inverted_scaling_mgrd.png")


def make_fig112_concept_audio_sae_patching() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.5),
        (0, 13.4),
        (0, 5.5),
        "音频与语音大模型的机理可解释性三大原语：逐层探测 · 激活因果修补 · 音频 SAE 特征干预",
    )

    # Panel (a): Layer-wise Probing & Logit Lens + paired layer-depth curves
    draw_header_card(ax, 0.20, 0.22, 4.10, 4.92, "(a) 逐层表征探测与 Logit Lens",
                     ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=7.9, rounding=0.12)

    # Left: 3 stacked layer blocks with generous gaps
    layers_info = [
        (3.68, "深层 $\\ell=9$–$12$\n语义 / 情感 / 意图", TINTS["plum"], PALETTE["plum"]),
        (2.74, "中层 $\\ell=5$–$8$\n音素 / 词界 / 韵律", TINTS["teal"], PALETTE["teal"]),
        (1.80, "浅层 $\\ell=1$–$4$\n频谱 / 基频 / 音色", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for ly, ltxt, lfc, lec in layers_info:
        draw_box(ax, 0.36, ly, 2.02, 0.64, ltxt, fc=lfc, ec=lec, lw=0.95, fontsize=7.0, rounding=0.06, zorder=4)
    draw_arrow(ax, (1.37, 2.47), (1.37, 2.71), color=PALETTE["ink"], lw=1.25, head_length=4.2, head_width=2.6)
    draw_arrow(ax, (1.37, 3.41), (1.37, 3.65), color=PALETTE["ink"], lw=1.25, head_length=4.2, head_width=2.6)

    # Right: Mini Layer-Depth Probe Accuracy Curves (vertical y = layer depth!)
    draw_box(ax, 2.54, 1.80, 1.60, 2.52, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(3.34, 4.18, "探测准确率曲线", ha="center", va="center", fontsize=6.7, color=PALETTE["blue"], zorder=5)
    ys_l = np.linspace(2.08, 4.00, 50)
    u_l = (ys_l - 2.08) / 1.92  # 0 = shallow, 1 = deep
    # Acoustic peak at shallow (u ~ 0.16)
    x_ac = 2.66 + 1.28 * np.exp(-((u_l - 0.16) / 0.26) ** 2)
    # Phoneme peak at mid (u ~ 0.52)
    x_ph = 2.66 + 1.28 * np.exp(-((u_l - 0.52) / 0.26) ** 2)
    # Semantic peak at deep (u ~ 0.88)
    x_sm = 2.66 + 1.28 * np.exp(-((u_l - 0.88) / 0.28) ** 2)
    ax.plot(x_ac, ys_l, color=PALETTE["ochre"], lw=1.6, zorder=5)
    ax.plot(x_ph, ys_l, color=PALETTE["teal"], lw=1.6, zorder=5)
    ax.plot(x_sm, ys_l, color=PALETTE["plum"], lw=1.6, zorder=5)
    ax.plot([2.66, 4.02], [2.08, 2.08], color=PALETTE["line"], lw=0.8, zorder=4)
    ax.plot([2.66, 2.66], [2.08, 4.00], color=PALETTE["line"], lw=0.8, zorder=4)
    ax.text(3.34, 1.94, "探针分数 $\\to$", ha="center", va="center", fontsize=6.4, color=PALETTE["muted"], zorder=5)

    draw_box(
        ax, 0.36, 0.38, 3.78, 1.22,
        "作用：定位各层级特征形成深度；\n"
        "LoRA 微调 Whisper 做情感识别 (SER) 时\n"
        "呈现“浅层不变、高层特化”规律\n"
        "(arXiv:2509.08454)",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.05, ha="left", pad_x=0.12, zorder=4,
    )

    # Panel (b): Activation Patching / Causal Mediation Circuit
    draw_header_card(ax, 4.65, 0.22, 4.10, 4.92, "(b) 激活因果修补 (Activation Patching)",
                     ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=7.9, rounding=0.12)

    # Clean vs Corrupt dual-track patching diagram
    draw_box(ax, 4.82, 2.74, 3.76, 1.66, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.07, zorder=4)
    # Clean track (top)
    draw_box(ax, 4.94, 3.78, 1.00, 0.44, "洁净音频\nClean", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=5)
    draw_box(ax, 6.24, 3.78, 0.96, 0.44, "$\\mathbf{h}_{\\mathrm{clean}}^{(\\ell)}$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.3, rounding=0.05, zorder=5)
    draw_box(ax, 7.50, 3.78, 0.96, 0.44, "正确输出", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=5)
    draw_arrow(ax, (5.96, 4.00), (6.21, 4.00), color=PALETTE["teal"], lw=1.2, head_length=3.8, head_width=2.4)
    draw_arrow(ax, (7.22, 4.00), (7.47, 4.00), color=PALETTE["teal"], lw=1.2, head_length=3.8, head_width=2.4)

    # Corrupt track (bottom)
    draw_box(ax, 4.94, 2.90, 1.00, 0.44, "扰动/静音\nCorrupt", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=5)
    draw_box(ax, 6.24, 2.90, 0.96, 0.44, "$\\mathbf{h}_{\\mathrm{corrupt}}^{(\\ell)}$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.0, rounding=0.05, zorder=5)
    draw_box(ax, 7.50, 2.90, 0.96, 0.44, "修补输出", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.8, rounding=0.05, zorder=5)
    draw_arrow(ax, (5.96, 3.12), (6.21, 3.12), color=PALETTE["rust"], lw=1.2, head_length=3.8, head_width=2.4)
    draw_arrow(ax, (7.22, 3.12), (7.47, 3.12), color=PALETTE["ochre"], lw=1.25, head_length=3.8, head_width=2.4)

    # Vertical patch splice arrow
    draw_arrow(ax, (6.72, 3.75), (6.72, 3.37), color=PALETTE["rust"], lw=1.7, head_length=4.8, head_width=3.0, zorder=6)
    ax.text(7.24, 3.56, "覆写层 $\\ell$", ha="left", va="center", fontsize=6.8, color=PALETTE["rust"], zorder=6)

    draw_box(
        ax, 4.82, 1.84, 3.76, 0.72,
        "$\\Delta\\mathrm{Logit} = \\mathrm{Logit}(\\mathrm{patched}) - \\mathrm{Logit}(\\mathrm{corrupt})$\n"
        "锁定幻觉复读或注意力失焦的关键层/头 (2508.15882)",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.9, fontsize=6.95, zorder=4,
    )
    draw_box(
        ax, 4.82, 0.38, 3.76, 1.28,
        "关键发现：\n"
        "• 声音事件幻觉并非总因注意力漏看音频：\n"
        "  即使交叉注意力对准音频帧，语义投影仍\n"
        "  可能被文本先验劫持\n"
        "• 可对比指令构造免训练注意力导向向量",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.0, ha="left", pad_x=0.12, zorder=4,
    )

    # Panel (c): Sparse Autoencoder (AudioSAE) Bottleneck-Expansion & Steering
    draw_header_card(ax, 9.10, 0.22, 4.10, 4.92, "(c) 音频稀疏自编码器 (AudioSAE) 干预",
                     ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=7.9, rounding=0.12)

    # Visual Sparse Expansion Diagram inside top sub-box
    draw_box(ax, 9.26, 2.74, 3.78, 1.66, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07, zorder=4)
    ax.text(11.15, 4.24, "$\\mathbf{f} = \\mathrm{TopK}(\\mathbf{W}_e \\mathbf{h}),\\quad d_{\\mathrm{SAE}} \\gg d$",
            ha="center", va="center", fontsize=7.1, color=PALETTE["plum"], zorder=5)
    # Dense h bar (left)
    draw_box(ax, 9.40, 3.10, 0.64, 0.80, "多义\n$\\mathbf{h}$\n$\\mathbb{R}^d$",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=5)
    # Tall sparse feature bar in center (8 cells, 3 lit)
    sae_x = 10.42
    cell_h = 0.13
    sae_y0 = 2.94
    lit_map = {
        6: (PALETTE["blue"], "$f_{104}$ 笑声"),
        4: (PALETTE["ochre"], "$f_{892}$ 耳语"),
        1: (PALETTE["rust"], "$f_{2140}$ 幻觉 $\\times$"),
    }
    for ci in range(8):
        cy = sae_y0 + ci * (cell_h + 0.015)
        if ci in lit_map:
            col, flbl = lit_map[ci]
            ax.add_patch(Rectangle((sae_x, cy), 0.28, cell_h, facecolor=col, edgecolor=col, lw=0.6, zorder=5))
            ax.text(sae_x + 0.34, cy + cell_h / 2.0, flbl, ha="left", va="center", fontsize=6.5, color=col, zorder=6)
        else:
            ax.add_patch(Rectangle((sae_x, cy), 0.28, cell_h, facecolor="#EFECE6", edgecolor=PALETTE["line"], lw=0.5, zorder=5))
    # Reconstructed h_hat bar (right)
    draw_box(ax, 12.22, 3.04, 0.70, 0.92, "重建\n$\\hat{\\mathbf{h}}$\n$\\mathbf{W}_d \\mathbf{f}$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.8, linespacing=1.42, rounding=0.05, zorder=5)
    draw_arrow(ax, (10.08, 3.50), (10.38, 3.50), color=PALETTE["plum"], lw=1.25, head_length=4.0, head_width=2.5)
    draw_arrow(ax, (11.88, 3.50), (12.18, 3.50), color=PALETTE["teal"], lw=1.25, head_length=4.0, head_width=2.5)

    draw_box(
        ax, 9.26, 1.84, 3.78, 0.72,
        "推理期负向特征干预（零重训定向消融）：\n"
        "$\\mathbf{h}' = \\mathbf{h} - \\alpha \\, f_{\\mathrm{halluc}} \\, \\mathbf{w}_{\\mathrm{dec}}$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15, zorder=4,
    )
    draw_box(
        ax, 9.26, 0.38, 3.78, 1.28,
        "实证突破 (AudioSAE 2602.05027 / SARSteer)：\n"
        "• 零重训压低 Whisper 非语音幻觉 $\\approx 70\\%$\n"
        "• HuBERT SAE 潜变量与人脑听觉 EEG 显著相关\n"
        "• 跨模态安全拒绝引导须配合安全子空间消融",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.0, ha="left", pad_x=0.12, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig112_concept_audio_sae_patching.png")


# ---------------------------------------------------------------------------
# Chapter 8 Concept Diagrams: fig113 .. fig115
# ---------------------------------------------------------------------------

def make_fig113_concept_adaln_zero_dit() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.7),
        (0, 13.6),
        (0, 5.7),
        "音频流匹配 Diffusion Transformer (AdaLN-Zero DiT) + REPA 对齐与 Dual-CFG 架构",
    )

    # Left Column: 3 Conditioning Encoders (planar non-crossing layout!)
    draw_box(
        ax, 0.20, 3.74, 2.54, 1.38,
        "流时间 $\\tau \\in [0, 1]$\n+ 时长条件 $(t_{\\mathrm{start}}, t_{\\mathrm{total}})$\n$\\to$ 正弦嵌入 + MLP\n输出 6 组调制 $(\\gamma, \\beta, \\alpha)$",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.15, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 2.08, 2.54, 1.38,
        "多模态语义条件 $\\mathbf{c}$\n• 文本 / 歌词：T5 / CLAP\n• 视频 / 节拍：SigLIP2 /\n  Synchformer / 和弦轨\n$\\to$ Cross-Attn + Dual-CFG",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.1, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 0.42, 2.54, 1.38,
        "连续音频潜态 $\\mathbf{z}_\\tau$\n$(1-\\tau)\\mathbf{z}_0 + \\tau \\mathbf{z}_1$\n$44.1/48\\,\\mathrm{kHz}$ DAC-VAE /\nDCAE ($12.5$–$25\\,\\mathrm{Hz}$)\n彻底绕开离散 VQ 失真",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.1, rounding=0.09, zorder=4,
    )

    # Center: AdaLN-Zero DiT Core Block (with explicit residual skip rail + ZERO crossings!)
    draw_header_card(
        ax, 3.24, 0.28, 5.66, 4.94,
        "AdaLN-Zero DiT 核心计算块（重复 $L$ 层，零初始化门控 $\\alpha = 0$）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.42, title_fs=7.9, rounding=0.14,
    )

    # Bottom input strip
    draw_box(
        ax, 3.46, 0.46, 4.90, 0.50,
        "输入潜帧序列 $\\mathbf{h}^{(\\ell-1)} +$ 1D RoPE 位置编码",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.4, rounding=0.07, zorder=4,
    )
    # Block 1: Self-Attention + AdaLN
    draw_box(
        ax, 3.46, 1.24, 4.90, 0.72,
        "① $\\mathrm{AdaLN}(\\gamma_1, \\beta_1) \\to$ 多头自注意力 (Self-Attn) $\\to$ 门控 $\\times\\,\\alpha_1$\n"
        "捕捉长达数分钟的曲式与全局声学相干性（共享时间调制嵌入）",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.1, rounding=0.07, zorder=4,
    )
    # Block 2: Cross-Attention + Dual-CFG
    draw_box(
        ax, 3.46, 2.24, 4.90, 0.76,
        "② Cross-Attention（$Q =$ 音频潜帧，$K/V =$ 多模态条件 $\\mathbf{c}$）\n"
        "Dual-CFG：$\\mathbf{v}_{\\mathrm{cfg}} = \\mathbf{v}_{00} + w_v \\Delta\\mathbf{v}_{\\mathrm{vis}} + w_t \\Delta\\mathbf{v}_{\\mathrm{txt}}$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=7.1, rounding=0.07, zorder=4,
    )
    # Block 3: FFN + AdaLN
    draw_box(
        ax, 3.46, 3.28, 4.90, 0.72,
        "③ $\\mathrm{AdaLN}(\\gamma_2, \\beta_2) \\to$ SwiGLU 前馈网 (FFN) $\\to$ 门控 $\\times\\,\\alpha_2$\n"
        "初始 $\\alpha_1 = \\alpha_2 = 0$ 保证深层 DiT 恒等启动稳定训练",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, fontsize=7.1, rounding=0.07, zorder=4,
    )
    # Top output pill inside DiT card
    draw_box(
        ax, 4.30, 4.24, 3.22, 0.36,
        "输出隐态 $\\mathbf{h}^{(\\ell)}$（堆叠 $L$ 层后线性投影）",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.1, rounding=0.06, zorder=4,
    )

    # Vertical main data flow arrows inside DiT
    draw_arrow(ax, (5.91, 0.99), (5.91, 1.21), color=PALETTE["ink"], lw=1.3, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (5.91, 1.99), (5.91, 2.21), color=PALETTE["ink"], lw=1.3, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (5.91, 3.03), (5.91, 3.25), color=PALETTE["ink"], lw=1.3, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (5.91, 4.03), (5.91, 4.21), color=PALETTE["ink"], lw=1.3, head_length=4.5, head_width=2.8)

    # Clean Residual Skip Connections on right rail inside DiT (x=8.62)
    for y_bot, y_top in [(1.10, 2.08), (3.12, 4.10)]:
        ax.plot([5.91, 8.64, 8.64], [y_bot, y_bot, y_top], color=PALETTE["slate"], lw=1.0, ls=":", zorder=3)
        draw_arrow(ax, (8.64, y_top), (6.08, y_top), color=PALETTE["slate"], lw=1.0, ls=":", head_length=4.0, head_width=2.4, zorder=4)
        ax.text(8.64, (y_bot + y_top) / 2.0, "$+$", ha="center", va="center", fontsize=7.5, color=PALETTE["slate"],
                bbox=dict(boxstyle="circle,pad=0.06", facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=0.7), zorder=6)

    # Clean planar arrows from Left Column into DiT (ZERO crossings!)
    draw_arrow(ax, (2.77, 4.08), (3.43, 3.66), color=PALETTE["ochre"], lw=1.55)
    draw_arrow(ax, (2.77, 2.66), (3.43, 2.62), color=PALETTE["blue"], lw=1.55)
    draw_arrow(ax, (2.77, 0.88), (3.43, 0.72), color=PALETTE["teal"], lw=1.55)

    # Right Top: OT-CFM Velocity Output & Straight Flow Visual
    draw_header_card(
        ax, 9.38, 2.74, 4.02, 2.48,
        "OT-CFM 速度场输出 $\\mathbf{v}_\\theta(\\mathbf{z}_\\tau, \\tau, \\mathbf{c})$",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.40, title_fs=7.6, rounding=0.11,
    )
    # Mini OT trajectory strip inside
    draw_box(ax, 9.56, 4.16, 0.66, 0.42, "$\\mathbf{z}_0$", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, fontsize=7.3, rounding=0.05, zorder=4)
    draw_arrow(ax, (10.26, 4.37), (11.16, 4.37), color=PALETTE["teal"], lw=1.6, head_length=5.0, head_width=3.0)
    ax.text(10.71, 4.54, "$10$–$25$ 步 ODE", ha="center", va="center", fontsize=6.6, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 11.20, 4.16, 0.66, 0.42, "$\\mathbf{z}_1$", fc="#C8EAE2", ec=PALETTE["teal"], lw=0.9, fontsize=7.3, rounding=0.05, zorder=4)
    draw_arrow(ax, (11.90, 4.37), (12.22, 4.37), color=PALETTE["blue"], lw=1.4, head_length=4.5, head_width=2.8)
    draw_box(ax, 12.25, 4.16, 0.98, 0.42, "VAE 解码\n$48\\,\\mathrm{kHz}$", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.7, rounding=0.05, zorder=4)

    draw_box(
        ax, 9.56, 3.46, 3.66, 0.54,
        "$\\mathcal{L}_{\\mathrm{CFM}} = \\mathbb{E}\\|\\mathbf{v}_\\theta(\\mathbf{z}_\\tau, \\tau, \\mathbf{c}) - (\\mathbf{z}_1 - \\mathbf{z}_0)\\|_2^2$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.2, rounding=0.06, zorder=4,
    )
    ax.text(11.39, 3.08, "Euler / Midpoint 直线流积分 $\\to$ 立体声高保真波形",
            ha="center", va="center", fontsize=7.0, color=PALETTE["ink"], zorder=5)

    # Right Bottom: REPA Auxiliary Semantic Alignment Branch
    draw_header_card(
        ax, 9.38, 0.28, 4.02, 2.22,
        "REPA 中间层语义对齐（仅训练期）",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.38, title_fs=7.6, rounding=0.11, ls="--",
    )
    draw_box(
        ax, 9.56, 1.48, 3.66, 0.46,
        "$\\max\\;\\cos\\!(\\mathrm{MLP}(\\mathbf{h}^{(\\ell^*)}),\\; \\mathbf{h}_{\\mathrm{teacher}})$",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, fontsize=7.2, rounding=0.06, zorder=4,
    )
    draw_box(
        ax, 9.56, 0.42, 3.66, 0.96,
        "代表：HunyuanVideo-Foley / ACE-Step\n"
        "• 音乐歌声教师：MERT / m-HuBERT\n"
        "• 环境音效教师：ATST-Frame (收敛提速 $5$–$10{\\times}$)",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=6.9, ha="left", pad_x=0.12, zorder=4,
    )

    # Clean output arrows from DiT to Right Column
    draw_arrow(ax, (8.93, 4.38), (9.35, 4.38), color=PALETTE["teal"], lw=1.7)
    draw_arrow(ax, (8.93, 1.60), (9.35, 1.60), color=PALETTE["rust"], lw=1.55, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig113_concept_adaln_zero_dit.png")


def make_fig114_concept_joint_av_ltx2() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.7),
        (0, 13.6),
        (0, 5.7),
        "原生联合音视频生成 (JAVG) 双流同步架构：LTX-2 / Ovi 双向耦合与 OmniForcing 流式蒸馏",
    )

    # Left Column: Prompt + Video & Audio Latent Encoders
    draw_box(
        ax, 0.20, 3.84, 2.38, 1.24,
        "文本剧本与声画提示\n台词 · 动作 · 环境音\n$\\to$ LLM / T5 编码器",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.2, fontsize=7.2, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 2.16, 2.38, 1.28,
        "视频时空噪声潜态\n$\\mathbf{z}_V(\\tau) \\in \\mathbb{R}^{T_v \\times H \\times W \\times C}$\n(3D 因果 Video VAE)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.1, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 0.46, 2.38, 1.28,
        "音频时间噪声潜态\n$\\mathbf{z}_A(\\tau) \\in \\mathbb{R}^{T_a \\times D_a}$\n(1D Stereo Audio VAE)",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.1, rounding=0.09, zorder=4,
    )

    # Center: Twin-Stream Bidirectional Joint AV DiT (Ovi / LTX-2)
    draw_header_card(
        ax, 2.98, 0.30, 5.82, 4.92,
        "同步联合音视频 DiT 主干（单次去噪同时演化画面像素与声波）",
        ec=PALETTE["plum"], fc=PALETTE["bg"], header_h=0.42, title_fs=7.8, rounding=0.14,
    )

    # Video Stream Tower (Top)
    draw_box(ax, 3.18, 3.36, 5.42, 1.22, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, rounding=0.09, zorder=3)
    ax.text(5.89, 4.38, "视频 DiT 支路（时空自注意力 + 3D 缩放 RoPE）", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 3.36, 3.52, 2.38, 0.64, "视频块 $V_1 \\dots V_K$\n$24\\,\\mathrm{fps}$ 唇动与物理碰撞",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)
    draw_box(ax, 6.02, 3.52, 2.40, 0.64, "$V \\leftarrow A$ 跨模态注意力\n用声学瞬态约束唇形 / 手部",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)

    # Bidirectional Sync Bridge in the middle (with perceptual sync window bar!)
    draw_box(ax, 3.32, 2.02, 5.14, 0.96, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, rounding=0.09, zorder=4)
    ax.text(5.89, 2.78, "双向块级交叉注意力 + 物理时间轴 Scaled-RoPE 对齐",
            ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], zorder=5)
    # Mini AV sync tolerance bar [-125, +45 ms] (ZERO line crossing text!)
    ax.plot([3.64, 4.46], [2.38, 2.38], color=PALETTE["slate"], lw=1.1, zorder=4)
    ax.plot([7.32, 8.14], [2.38, 2.38], color=PALETTE["slate"], lw=1.1, zorder=4)
    draw_box(
        ax, 4.48, 2.24, 2.82, 0.28,
        "人耳同步窗 $\\Delta t \\in [-125, +45]\\,\\mathrm{ms}$",
        fc="#C8EAE2", ec=PALETTE["teal"], lw=0.9, fontsize=6.6, text_color=PALETTE["teal"], rounding=0.05, zorder=5,
    )
    ax.text(5.89, 2.10, "唇音咬合与刚体撞击声画毫秒级对齐", ha="center", va="center", fontsize=6.7, color=PALETTE["muted"], zorder=5)

    # Clean bidirectional vertical arrows between Video/Audio towers and Bridge
    draw_arrow(ax, (4.55, 3.34), (4.55, 3.01), color=PALETTE["ochre"], lw=1.55, head_length=4.8, head_width=3.0)
    draw_arrow(ax, (7.23, 3.01), (7.23, 3.34), color=PALETTE["ochre"], lw=1.55, head_length=4.8, head_width=3.0)
    draw_arrow(ax, (4.55, 1.71), (4.55, 1.99), color=PALETTE["ochre"], lw=1.55, head_length=4.8, head_width=3.0)
    draw_arrow(ax, (7.23, 1.99), (7.23, 1.71), color=PALETTE["ochre"], lw=1.55, head_length=4.8, head_width=3.0)

    # Audio Stream Tower (Bottom)
    draw_box(ax, 3.18, 0.46, 5.42, 1.22, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, rounding=0.09, zorder=3)
    ax.text(5.89, 1.48, "音频 DiT 支路（时间自注意力 + 物理时钟对齐）", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 3.36, 0.62, 2.38, 0.64, "音频块 $A_1 \\dots A_K$\n$25\\,\\mathrm{Hz}$ 对白 / 拟音 / 环境声",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)
    draw_box(ax, 6.02, 0.62, 2.40, 0.64, "$A \\leftarrow V$ 跨模态注意力\n用画面视觉物体驱动发声",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.06, zorder=4)

    # Planar left-to-center arrows
    draw_arrow(ax, (2.61, 4.46), (2.95, 4.30), color=PALETTE["slate"], lw=1.45)
    draw_arrow(ax, (2.61, 2.80), (3.15, 3.84), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (2.61, 1.10), (3.15, 1.04), color=PALETTE["teal"], lw=1.5)

    # Right Top: Offline High-Res Output + 4x4 Bidirectional Grid Icon
    draw_header_card(
        ax, 9.22, 2.84, 4.18, 2.38,
        "离线高质量双路解码 (LTX-2 / Ovi)",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.38, title_fs=7.6, rounding=0.11,
    )
    ax.text(
        9.36, 3.82,
        "• 两阶段超分 + FP8/NVFP4 量化\n"
        "• 导出 $24\\,\\mathrm{fps}$ 视频 + $48\\,\\mathrm{kHz}$ 音轨\n"
        "• 免除后配 V2A 唇音错位\n"
        "• 局限：双向全注意力须整段完成",
        ha="left", va="center", fontsize=6.9, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )
    # Mini 4x4 full bidirectional attention mask icon
    gx, gy, gs = 12.44, 3.42, 0.19
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((gx + c * gs, gy + (3 - r) * gs), gs - 0.015, gs - 0.015,
                                   facecolor="#5D92C5", edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(gx + 2 * gs, gy - 0.18, "全双向掩码", ha="center", va="center", fontsize=6.4, color=PALETTE["blue"], zorder=5)

    # Right Bottom: Streaming OmniForcing + 4x4 Block-Causal + Sink Grid Icon
    draw_header_card(
        ax, 9.22, 0.30, 4.18, 2.34,
        "流式蒸馏 (OmniForcing, 2603.11647)",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.38, title_fs=7.6, rounding=0.11, ls="--",
    )
    ax.text(
        9.36, 1.24,
        "• 离线 LTX-2 蒸馏为块因果流式\n"
        "• 非对称块因果 + Audio Sink\n"
        "  (Identity RoPE 锚定长时音色)\n"
        "• 单卡实时 $\\approx 25\\,\\mathrm{FPS}$，首块 $\\approx 0.7\\,\\mathrm{s}$",
        ha="left", va="center", fontsize=6.9, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )
    # Mini 4x4 block-causal + Sink attention mask icon
    gx2, gy2 = 12.44, 0.86
    for r in range(4):
        for c in range(4):
            if c == 0:
                mcol = PALETTE["ochre"]  # Audio Sink column!
            elif c <= r:
                mcol = PALETTE["rust"]   # Block-causal lower triangle
            else:
                mcol = "#ECEAE4"
            ax.add_patch(Rectangle((gx2 + c * gs, gy2 + (3 - r) * gs), gs - 0.015, gs - 0.015,
                                   facecolor=mcol, edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(gx2 + 2 * gs, gy2 - 0.18, "块因果 + Sink", ha="center", va="center", fontsize=6.4, color=PALETTE["rust"], zorder=5)

    draw_arrow(ax, (8.83, 3.85), (9.19, 3.85), color=PALETTE["blue"], lw=1.65)
    draw_arrow(ax, (8.83, 1.48), (9.19, 1.48), color=PALETTE["rust"], lw=1.6, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig114_concept_joint_av_ltx2.png")


def make_fig115_concept_sam_audio_dual_stem() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.7),
        (0, 13.6),
        (0, 5.7),
        "Meta SAM Audio 三模态指令统一音频分离与双轨流匹配架构（arXiv:2512.18099）",
    )

    # Left Column (REORDERED FOR ZERO CROSSING ARROWS!):
    # Top 3 = 25 Hz channel-concatenated inputs -> merge cleanly into Top Concat Strip
    draw_box(
        ax, 0.20, 4.18, 2.52, 1.02,
        "混合音轨 ($48\\,\\mathrm{kHz}$) $\\to$ 冻结 DAC-VAE\n$\\mathbf{z}_{\\mathrm{mix}} \\in \\mathbb{R}^{T \\times 128}$ ($25\\,\\mathrm{Hz}$)",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.2, fontsize=7.0, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 0.20, 3.00, 2.52, 0.98,
        "提示 ② 视觉掩码 (Visual)\nSAM 2 目标 Masklet $\\to$ PE-AV\n帧级特征 $\\mathbf{c}_{\\mathrm{vis}}$ ($25\\,\\mathrm{Hz}$ 拼接)",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=6.95, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 0.20, 1.82, 2.52, 0.98,
        "提示 ③ 时间跨度 (Span)\n起止时间锚点 [+ / <sil>]\n帧级嵌入 $\\mathbf{c}_{\\mathrm{span}}$ ($25\\,\\mathrm{Hz}$ 拼接)",
        fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=6.95, rounding=0.08, zorder=4,
    )
    # Bottom Left = Text Prompt -> feeds cleanly straight into Middle DiT Cross-Attention (ZERO crossings!)
    draw_box(
        ax, 0.20, 0.34, 2.52, 1.18,
        "提示 ① 文本描述 (Text)\n“把背景里敲键盘的声音扣出来”\n$\\to$ 冻结 T5-base (Cross-Attn)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.0, rounding=0.08, zorder=4,
    )

    # Clean non-crossing collector bus for the 3 top 25 Hz channel-concat inputs
    bus_l = 2.94
    ax.plot([2.74, bus_l], [4.69, 4.69], color=PALETTE["slate"], lw=1.4, zorder=4)
    ax.plot([2.74, bus_l], [3.49, 3.49], color=PALETTE["ochre"], lw=1.4, zorder=4)
    ax.plot([2.74, bus_l], [2.42, 2.42], color=PALETTE["plum"], lw=1.4, zorder=4)
    ax.plot([bus_l, bus_l], [2.42, 4.69], color=PALETTE["teal"], lw=1.5, zorder=4)
    draw_arrow(ax, (bus_l, 3.92), (3.44, 3.92), color=PALETTE["teal"], lw=1.6)

    # Clean planar L-route from Bottom-Left Text Prompt -> Middle DiT Cross-Attention
    ax.plot([2.74, 3.08, 3.08], [0.93, 0.93, 2.14], color=PALETTE["blue"], lw=1.5, zorder=4)
    draw_arrow(ax, (3.08, 2.14), (3.44, 2.14), color=PALETTE["blue"], lw=1.6)

    # Center: SAM Audio Dual-Stem Flow-Matching DiT
    draw_header_card(
        ax, 3.28, 0.30, 5.26, 4.92,
        "SAM Audio 双轨流匹配 DiT（Small 500M / Base 1B / Large 3B）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.42, title_fs=7.6, rounding=0.14,
    )

    # Visual 25 Hz Channel Concatenation Strip Box
    draw_box(ax, 3.46, 3.22, 4.90, 1.38, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(5.91, 4.42, "通道维拼接输入（$25\\,\\mathrm{Hz}$ 严格帧对齐）：", ha="center", va="center", fontsize=7.2, color=PALETTE["teal"], zorder=5)
    # 4 color-coded concatenated tensor channel blocks
    ch_blocks = [
        (3.60, 1.62, "$\\mathbf{x}_\\tau$ (256d 双轨噪)", TINTS["teal"], PALETTE["teal"]),
        (5.26, 1.24, "$\\mathbf{z}_{\\mathrm{mix}}$ (128d)", TINTS["slate"], PALETTE["slate"]),
        (6.54, 0.80, "$\\mathbf{c}_{\\mathrm{vis}}$", TINTS["ochre"], PALETTE["ochre"]),
        (7.38, 0.84, "$\\mathbf{c}_{\\mathrm{span}}$", TINTS["plum"], PALETTE["plum"]),
    ]
    for bx, bw, btxt, bfc, bec in ch_blocks:
        ax.add_patch(Rectangle((bx, 3.74), bw, 0.46, facecolor=bfc, edgecolor=bec, lw=0.9, zorder=5))
        ax.text(bx + bw / 2.0, 3.97, btxt, ha="center", va="center", fontsize=6.6, color=PALETTE["ink"], zorder=6)
    ax.text(5.91, 3.44,
            "目标双轨潜态：$\\mathbf{x}_1 = [\\,\\mathbf{z}_{\\mathrm{tgt}}\\,(128\\mathrm{d}) \\;\\Vert\\; \\mathbf{z}_{\\mathrm{res}}\\,(128\\mathrm{d})\\,]$",
            ha="center", va="center", fontsize=7.0, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (5.91, 3.19), (5.91, 2.94), color=PALETTE["teal"], lw=1.5, head_length=4.8, head_width=3.0)

    # Middle DiT Evolution Box
    draw_box(
        ax, 3.46, 1.64, 4.90, 1.26,
        "12 / 16 / 22 层 DiT 演化（16 步二阶 Midpoint ODE + CFG）\n"
        "• 冻结 T5 文本经每层专属 Cross-Attention 注入\n"
        "• 时间步 MLP + 层级深度偏置调制 AdaLN\n"
        "• 训练期早中层挂接 AED 教师辅助对齐损失 $\\mathcal{L}_{\\mathrm{aux}}$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.05, ha="left", pad_x=0.14, rounding=0.08, zorder=4,
    )

    # Bottom Conservation Law Box
    draw_box(
        ax, 3.46, 0.46, 4.90, 0.98,
        "为何必须联合预测 [目标轨 $\\Vert$ 残余轨] (256d)？\n"
        "强制满足波形守恒 $\\mathrm{Dec}(\\mathbf{z}_{\\mathrm{tgt}}) + \\mathrm{Dec}(\\mathbf{z}_{\\mathrm{res}}) \\approx \\mathbf{x}_{\\mathrm{mix}}$，\n"
        "从结构上抑制单轨生成式分离常见的“幻觉脑补”与背景漏入！",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.0, ha="left", pad_x=0.14, rounding=0.08, zorder=4,
    )

    # Right Top: Dual 48 kHz DAC-VAE Decoders (with 1-to-2 Stem Split Visual!)
    draw_header_card(
        ax, 8.96, 3.12, 4.44, 2.10,
        "通道切分 $\\to$ 双路 $48\\,\\mathrm{kHz}$ DAC-VAE 解码",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.38, title_fs=7.5, rounding=0.11,
    )
    draw_box(ax, 9.14, 3.98, 0.78, 0.56, "$\\hat{\\mathbf{x}}_1$\n256d", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.05, zorder=4)
    draw_arrow(ax, (9.95, 4.38), (10.42, 4.50), color=PALETTE["blue"], lw=1.35, head_length=4.2, head_width=2.6)
    draw_arrow(ax, (9.95, 4.14), (10.42, 3.96), color=PALETTE["teal"], lw=1.35, head_length=4.2, head_width=2.6)
    draw_box(ax, 10.45, 4.30, 2.78, 0.40, "前 128d $\\mathbf{z}_{\\mathrm{tgt}} \\to$ 独立目标声源 ($48\\,\\mathrm{kHz}$)",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    draw_box(ax, 10.45, 3.74, 2.78, 0.40, "后 128d $\\mathbf{z}_{\\mathrm{res}} \\to$ 干净背景残余 ($48\\,\\mathrm{kHz}$)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.8, rounding=0.05, zorder=4)
    ax.text(11.18, 3.38, "一键支持去噪、人声提取或精准移除指定音效",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], zorder=5)

    # Right Bottom: Best-of-k SAJ Reranking Tournament Visual
    draw_header_card(
        ax, 8.96, 0.30, 4.44, 2.52,
        "测试期 Best-of-$k$ 重排（默认 $k = 8$ 候选）",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.38, title_fs=7.5, rounding=0.11,
    )
    # Visual parallel candidate tournament
    cands = [
        (1.88, "$\\mathbf{x}_0^{(1)} \\to$ 候选 #1", "#FFFFFF", PALETTE["slate"]),
        (1.42, "$\\mathbf{x}_0^{(2)} \\to$ 候选 #2", "#FCE6DF", PALETTE["rust"]),
        (0.96, "$\\mathbf{x}_0^{(k)} \\to$ 候选 #$k$", "#FFFFFF", PALETTE["slate"]),
    ]
    for cy, ctxt, cfc, cec in cands:
        draw_box(ax, 9.14, cy, 1.38, 0.34, ctxt, fc=cfc, ec=cec, lw=0.85, fontsize=6.7, rounding=0.05, zorder=4)
        draw_arrow(ax, (10.55, cy + 0.17), (10.92, 1.59), color=cec, lw=1.1, head_length=3.8, head_width=2.4)
    draw_box(
        ax, 10.95, 1.06, 1.24, 1.06,
        "无参考裁判\nSAJ 质量分\n+ CLAP /\nImageBind",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=6.7, rounding=0.06, zorder=4,
    )
    draw_arrow(ax, (12.22, 1.59), (12.46, 1.59), color=PALETTE["rust"], lw=1.4, head_length=4.2, head_width=2.6)
    draw_box(
        ax, 12.48, 1.18, 0.76, 0.82,
        "Top-1\n最优\n双轨",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.8, text_color=PALETTE["teal"], rounding=0.06, zorder=4,
    )
    ax.text(11.18, 0.58, "以测试期并行算力换取困难混叠场景的稳定分离上限",
            ha="center", va="center", fontsize=6.9, color=PALETTE["ink"], zorder=5)

    # Center -> Right arrows
    draw_arrow(ax, (8.57, 3.85), (8.93, 4.18), color=PALETTE["blue"], lw=1.6)
    draw_arrow(ax, (11.18, 3.09), (11.18, 2.85), color=PALETTE["rust"], lw=1.55)

    return save_concept_png(fig, FIG_DIR / "fig115_concept_sam_audio_dual_stem.png")


GENERATORS = [
    make_fig104_concept_llm_asr_pipeline,
    make_fig105_concept_rnnt_lattice_stabilizer,
    make_fig106_concept_sot_pit_diarization,
    make_fig107_concept_ar_vs_cfm_maskgct,
    make_fig108_concept_pre_tts_text_hygiene,
    make_fig109_concept_podcast_dialogue_prosody,
    make_fig110_concept_lalm_caption_aqa,
    make_fig111_concept_inverted_scaling_mgrd,
    make_fig112_concept_audio_sae_patching,
    make_fig113_concept_adaln_zero_dit,
    make_fig114_concept_joint_av_ltx2,
    make_fig115_concept_sam_audio_dual_stem,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total concept Part-2 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
