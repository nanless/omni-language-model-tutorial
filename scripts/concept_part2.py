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
    from scripts.quant_style import prepare_print_layout

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prepare_print_layout(fig, concept=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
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
        meta.add_text(
            "GeneratorInputs",
            json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")),
        )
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
    pad_x: float = 0.14,
    pad_y: float = 0.12,
    linespacing: float = 1.32,
    fontweight: str | int = "normal",
    alpha: float = 1.0,
    parse_math: bool = True,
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
            parse_math=parse_math,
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
    ax.set_title(title, fontsize=11.2, color=PALETTE["ink"], pad=10)
    return fig, ax


# ---------------------------------------------------------------------------
# Chapter 5 Concept Diagrams: fig104 .. fig106
# ---------------------------------------------------------------------------

def make_fig104_concept_llm_asr_pipeline() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.6),
        (0, 13.6),
        (0, 5.6),
        "Encoder–Adaptor–LLM 语音识别全链路（5 s 语音张量逐级降采样 · 三类适配器 · 热词与 ITN）",
    )

    # Top reading-order & concrete 5-second tensor compression ribbon
    rate_pills = [
        (0.20, 2.26, "① 16 kHz → 100 Hz", PALETTE["slate"], TINTS["slate"]),
        (2.82, 2.30, "② 编码 → 50 Hz", PALETTE["blue"], TINTS["blue"]),
        (5.48, 2.50, "③ 降采样 ×4 → 12.5 Hz", PALETTE["teal"], TINTS["teal"]),
        (8.34, 2.46, "④ 多模态 LLM 解码", PALETTE["ochre"], TINTS["ochre"]),
        (11.16, 2.24, "⑤ ITN 规范输出", PALETTE["rust"], TINTS["rust"]),
    ]
    for rx, rw, rtxt, rec, rfc in rate_pills:
        draw_box(ax, rx, 5.06, rw, 0.38, rtxt, fc=rfc, ec=rec, lw=1.0, fontsize=7.8, text_color=rec, rounding=0.07)

    # Stage ①: VAD & Acoustic Frontend
    draw_header_card(ax, 0.20, 1.66, 2.26, 3.24, "① VAD 与声学前端", ec=PALETTE["slate"], fc=TINTS["slate"], title_fs=8.3)
    draw_box(ax, 0.34, 3.36, 1.98, 0.94, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.06, zorder=4)
    ax.add_patch(Rectangle((0.38, 3.44), 0.38, 0.54, facecolor="#E8E5DE", edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((0.78, 3.44), 1.10, 0.54, facecolor=TINTS["teal"], edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((1.90, 3.44), 0.38, 0.54, facecolor="#E8E5DE", edgecolor="none", zorder=4))
    ax.plot([0.40, 0.74], [3.71, 3.71], color=PALETTE["muted"], lw=0.95, ls=":", zorder=5)
    draw_wave_segment(ax, 0.80, 1.86, 3.71, 0.20, PALETTE["teal"], cycles=5.0, lw=1.2, zorder=5)
    ax.plot([1.92, 2.26], [3.71, 3.71], color=PALETTE["muted"], lw=0.95, ls=":", zorder=5)
    ax.text(1.33, 4.13, "FireRedVAD 静音门控", ha="center", va="center", fontsize=7.6, color=PALETTE["slate"], zorder=6)
    ax.text(1.33, 3.12, "80-Mel (5 s → 500 帧)", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    draw_frame_strip(ax, 0.36, 2.64, 1.94, 0.28, 16, TINTS["blue"], PALETTE["slate"], gap=0.015, zorder=5)
    draw_box(ax, 0.34, 1.82, 1.98, 0.64, "[B, 80000]\n→ [B, 500, 80]",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.7, zorder=4)

    # Stage ②: Audio Encoder
    draw_header_card(ax, 2.82, 1.66, 2.30, 3.24, "② 连续语音编码器", ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=8.3)
    draw_box(ax, 2.92, 3.38, 2.10, 0.92,
             "• Whisper / SenseVoice\n• FastConformer\n• AuT (12.5 Hz)",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.0, ha="left", pad_x=0.07, zorder=4)
    ax.text(3.97, 3.12, "示例 50 Hz · AuT 12.5 Hz", ha="center", va="center", fontsize=6.85, color=PALETTE["blue"], zorder=5)
    draw_frame_strip(ax, 3.00, 2.64, 1.94, 0.28, 8, "#C7DCF0", PALETTE["blue"], gap=0.03, zorder=5)
    draw_box(ax, 2.96, 1.82, 2.02, 0.64, "[B, 250, 1280] (50 Hz)\n冻结或低 lr 微调",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.5, zorder=4)

    # Stage ③: Cross-Modal Projector / Adaptor
    draw_header_card(ax, 5.48, 1.66, 2.50, 3.24, "③ 降采样适配器", ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=8.3)
    draw_box(ax, 5.62, 3.74, 2.22, 0.56, "A. Linear 帧拼接 + MLP",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 5.62, 3.08, 2.22, 0.56, "B. Window Q-Former (0.33s×1Q)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.5, zorder=4)
    draw_box(ax, 5.62, 2.42, 2.22, 0.56, "C. 2层 Transformer 适配器",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.7, zorder=4)
    draw_frame_strip(ax, 5.64, 1.90, 1.02, 0.28, 4, "#BCE2D9", PALETTE["teal"], gap=0.04, zorder=5)
    ax.text(6.74, 2.04, "[B, 63, d]", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)

    # Stage ④: Pretrained LLM Decoder
    draw_header_card(ax, 8.34, 1.66, 2.46, 3.24, "④ LLM 联合解码", ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=8.3)
    draw_box(ax, 8.48, 3.76, 2.18, 0.54, "Qwen3 / Llama\n冻结或 LoRA (r=16)",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.6, zorder=4)
    ax.text(9.57, 3.52, "嵌入拼接输入：", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    draw_box(ax, 8.48, 2.96, 0.64, 0.40, "指令", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 9.20, 2.96, 0.72, 0.40, "热词", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 10.00, 2.96, 0.66, 0.40, "音频", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 8.48, 1.82, 2.18, 0.96,
             "p(y_i | y_<i, H_a)\n样例：“二零二六\n发布 Qwen3”",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, zorder=4)

    # Stage ⑤: Dual-Form Post-ASR ITN & Calibration
    draw_header_card(ax, 11.16, 1.66, 2.24, 3.24, "⑤ ITN 与校准", ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=8.3)
    draw_box(ax, 11.30, 3.44, 1.96, 0.86,
             "REQUIRE-ITN 规范\n二零二六 → 2026",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.6, zorder=4)
    draw_box(ax, 11.30, 2.48, 1.96, 0.82,
             "FORBID-ITN 禁改\n一二三木头人 保留",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.6, zorder=4)
    draw_box(ax, 11.30, 1.82, 1.96, 0.54,
             "标点恢复 + 幻觉抑制",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, zorder=4)

    # Main horizontal pipeline arrows
    draw_arrow(ax, (2.49, 3.25), (2.79, 3.25), color=PALETTE["slate"], lw=1.7)
    draw_arrow(ax, (5.15, 3.25), (5.45, 3.25), color=PALETTE["blue"], lw=1.7)
    draw_arrow(ax, (8.01, 3.25), (8.31, 3.25), color=PALETTE["teal"], lw=1.7)
    draw_arrow(ax, (10.83, 3.25), (11.13, 3.25), color=PALETTE["ochre"], lw=1.7)

    # Bottom-Left Auxiliary CTC Branch
    draw_box(ax, 0.20, 0.20, 6.26, 1.06, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, rounding=0.10)
    draw_box(ax, 0.36, 0.78, 2.18, 0.36, "辅助 CTC 支路", fc=PALETTE["plum"], ec=PALETTE["plum"],
             fontsize=7.8, text_color="#FFFFFF", rounding=0.06, zorder=4)
    draw_box(ax, 2.68, 0.78, 3.62, 0.36,
             "$\\mathcal{L} = (1-\\lambda)\\mathcal{L}_{\\mathrm{CE}} + \\lambda\\mathcal{L}_{\\mathrm{CTC}}$",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=8.0, rounding=0.06, zorder=4)
    ax.text(0.38, 0.44, "直挂编码器：加速对齐收敛 + 帧级时间戳 (ForcedAligner)",
            ha="left", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    draw_arrow(ax, (3.97, 1.63), (3.97, 1.29), color=PALETTE["plum"], lw=1.55, ls="--")

    # Bottom-Right Streaming Modes
    draw_box(ax, 6.78, 0.20, 6.62, 1.06, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.15, rounding=0.10)
    ax.text(6.96, 1.02, "三模式流式折中 + 热词偏置：", ha="left", va="center", fontsize=7.9, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 6.96, 0.34, 1.94, 0.50, "native 流式\n延迟 ≈ 100 ms",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_box(ax, 9.10, 0.34, 2.00, 0.50, "windowed 固定窗\n有界算力 / 重译",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_box(ax, 11.30, 0.34, 1.94, 0.50, "accumulated 全量\n高精度 + LCP",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_arrow(ax, (9.57, 1.29), (9.57, 1.63), color=PALETTE["blue"], lw=1.55, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig104_concept_llm_asr_pipeline.png")


def make_fig105_concept_rnnt_lattice_stabilizer() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.5),
        (0, 13.6),
        (0, 5.5),
        "RNN-T / TDT 二维对齐网格与流式端点 / 部分结果稳定器（sherpa-asr-mic 参考架构）",
    )

    # Left panel: 2D (t, u) RNN-T / TDT lattice
    draw_header_card(
        ax, 0.20, 0.24, 6.26, 4.96,
        "(a) RNN-T 逐帧网格 vs. TDT 联合跳帧 (t, u)",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.5,
    )

    gx0, gy0 = 1.44, 1.76
    dx, dy = 0.88, 0.84
    rnnt_nodes = {(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3)}
    tdt_nodes = {(0, 0), (1, 1), (3, 2), (5, 3)}

    for ti in range(6):
        ax.text(gx0 + ti * dx, gy0 - 0.32, f"t={ti}", ha="center", va="center", fontsize=8.0, color=PALETTE["muted"])
        for ui in range(4):
            cx, cy = gx0 + ti * dx, gy0 + ui * dy
            if ti < 5:
                ax.plot([cx + 0.11, cx + dx - 0.11], [cy, cy], color="#D6CFC2", lw=0.85, ls=":", zorder=2)
            if ui < 3:
                ax.plot([cx, cx], [cy + 0.11, cy + dy - 0.11], color="#D6CFC2", lw=0.85, ls=":", zorder=2)
            if (ti, ui) in tdt_nodes:
                nfc, nec, nlw = TINTS["teal"], PALETTE["teal"], 1.45
            elif (ti, ui) in rnnt_nodes:
                nfc, nec, nlw = TINTS["rust"], PALETTE["rust"], 1.15
            else:
                nfc, nec, nlw = "#FFFFFF", PALETTE["slate"], 0.85
            ax.add_patch(Circle((cx, cy), 0.11, facecolor=nfc, edgecolor=nec, lw=nlw, zorder=4))

    ax.text(gx0 + 2.5 * dx, gy0 - 0.56, "声学帧 [B, T=6, d] →", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"])
    u_lbls = ["BOS (u=0)", "u=1 你", "u=2 好", "u=3 啊"]
    for ui, ul in enumerate(u_lbls):
        ax.text(gx0 - 0.22, gy0 + ui * dy, ul, ha="right", va="center", fontsize=8.0, color=PALETTE["ink"])

    rnnt_pts = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3)]
    for (t0, u0), (t1, u1) in zip(rnnt_pts[:-1], rnnt_pts[1:]):
        x0, y0 = gx0 + t0 * dx, gy0 + u0 * dy
        x1, y1 = gx0 + t1 * dx, gy0 + u1 * dy
        if u0 == u1:
            draw_arrow(ax, (x0 + 0.12, y0), (x1 - 0.12, y1), color=PALETTE["rust"], lw=1.7, head_length=5.0, head_width=3.0, zorder=5)
            ax.text((x0 + x1) / 2.0, y0 - 0.18, "$\\varepsilon$", ha="center", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=6)
        else:
            draw_arrow(ax, (x0, y0 + 0.12), (x1, y1 - 0.12), color=PALETTE["rust"], lw=1.7, head_length=5.0, head_width=3.0, zorder=5)

    tdt_jumps = [
        ((0, 0), (1, 1), -0.26, (0.20, 0.82), "(你, d=1)"),
        ((1, 1), (3, 2), -0.26, (1.56, 1.78), "(好, d=2)"),
        ((3, 2), (5, 3), -0.24, (3.56, 2.78), "(啊, d=2)"),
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
            fontsize=7.6,
            color=PALETTE["teal"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=0.8),
            zorder=7,
        )

    draw_box(
        ax, 0.38, 0.36, 5.90, 0.60,
        "砖红折线：RNN-T 逐帧走空白 ε，需 T+U 步\n青绿弧线：TDT 联合预测 (y, d) 跳帧提速 2–5×",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, fontsize=7.8, ha="left", pad_x=0.16, zorder=4,
    )

    # Right panel: 3-stage streaming stabilizer with ① → ② → ③ badges
    draw_header_card(
        ax, 6.72, 0.24, 6.68, 4.96,
        "(b) 流式防闪烁稳定器与三规则端点管线（① → ② → ③）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.5,
    )

    # ① Audio Chunk + 4-Frame Majority/LCP Ring Buffer
    draw_box(
        ax, 6.92, 3.64, 2.24, 0.92,
        "① 100 ms 麦克风块\nZipformer Beam\n(paths = 8)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.8, zorder=4,
    )
    draw_box(ax, 9.54, 3.64, 3.66, 0.92, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, zorder=4)
    ax.text(11.37, 4.38, "4 帧队列 (deque=4)：多数票 / LCP",
            ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], zorder=5)
    slot_texts = ["今天天", "今天", "今天", "今天"]
    for si, st in enumerate(slot_texts):
        sfc = "#FFFFFF" if si == 0 else "#C8EAE2"
        sec = PALETTE["rust"] if si == 0 else PALETTE["teal"]
        draw_box(ax, 9.68 + si * 0.87, 3.78, 0.75, 0.40, st, fc=sfc, ec=sec, lw=0.85, fontsize=7.6, rounding=0.05, zorder=5)
    draw_arrow(ax, (9.19, 4.10), (9.51, 4.10), color=PALETTE["blue"], lw=1.6)

    # ② Visual Stutter Sanitizer
    draw_box(ax, 6.92, 2.08, 6.28, 1.22, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, zorder=4)
    ax.text(7.10, 3.08, "② 中文口吃清洗器 (sanitize_transcript)",
            ha="left", va="center", fontsize=8.1, color=PALETTE["ochre"], zorder=5)
    draw_box(ax, 7.10, 2.24, 1.16, 0.62, "今今天天\n异常口吃", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.6, rounding=0.06, zorder=5)
    draw_arrow(ax, (8.30, 2.55), (8.64, 2.55), color=PALETTE["rust"], lw=1.45)
    draw_box(ax, 8.68, 2.24, 1.00, 0.62, "今天\n折叠", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6, rounding=0.06, zorder=5)
    draw_box(ax, 9.94, 2.24, 3.08, 0.62,
             "叠词白名单 (SAFE_REDUPLICATION)\n妈 / 爸 / 慢 / 刚 / 看 → 保留",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.5, rounding=0.06, zorder=5)
    draw_arrow(ax, (11.37, 3.61), (11.37, 3.33), color=PALETTE["teal"], lw=1.6)

    # ③ 3-Rule Endpointing Trigger
    draw_box(ax, 6.92, 0.40, 6.28, 1.36, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, zorder=4)
    ax.text(7.10, 1.54, "③ 三规则端点触发器（命中即提交 [final] 并重置）：",
            ha="left", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=5)
    rules = [
        (7.08, 1.90, "Rule 1 无词静音\n尾部 ≥ 1.8 s\n防空等卡死", TINTS["slate"], PALETTE["slate"]),
        (9.12, 1.92, "Rule 2 出词静音\n尾部 ≥ 0.45 s\n低延迟切句", TINTS["teal"], PALETTE["teal"]),
        (11.18, 1.86, "Rule 3 时长上限\n单句 ≥ 12.0 s\n防独白溢出", "#FFFFFF", PALETTE["rust"]),
    ]
    for rx, rw, rtxt, rfc, rec in rules:
        draw_box(ax, rx, 0.54, rw, 0.80, rtxt, fc=rfc, ec=rec, lw=0.9, fontsize=7.5, rounding=0.06, zorder=5)
    draw_arrow(ax, (10.06, 2.05), (10.06, 1.79), color=PALETTE["ochre"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig105_concept_rnnt_lattice_stabilizer.png")


def make_fig106_concept_sot_pit_diarization() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.5),
        (0, 13.6),
        (0, 5.5),
        "多人重叠语音识别与日志三大范式：① PIT 排列不变 · ② SOT 串行输出 · ③ Sortformer 到达排序",
    )

    # Top: Shared-time two-speaker overlap timeline with concrete tensor shape
    draw_box(ax, 0.20, 3.80, 13.20, 1.48, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.2, rounding=0.10, zorder=2)
    ax.text(0.42, 5.08, "混叠双轨输入 [B, T, d]（会议常见 10%–20% 语音重叠）：",
            ha="left", va="center", fontsize=8.3, color=PALETTE["ink"], zorder=5)

    ax.add_patch(Rectangle((4.42, 3.92), 3.24, 0.96, facecolor="#F5DDD5", edgecolor=PALETTE["rust"], lw=0.95, ls="--", zorder=3))
    ax.text(6.04, 5.08, "重叠区 [1.2, 2.5] s", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=PALETTE["rust"], lw=0.8), zorder=6)

    ax.text(0.42, 4.66, "轨 A", ha="left", va="center", fontsize=8.0, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 1.04, 4.48, 6.62, 0.36, "说话人 A (0.0 s)：“明天上午十点开会讨论……”",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8, rounding=0.06, zorder=4)
    draw_box(ax, 9.38, 4.48, 3.80, 0.36, "说话人 A (3.0 s)：“好的，没问题”",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8, rounding=0.06, zorder=4)

    ax.text(0.42, 4.16, "轨 B", ha="left", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=5)
    draw_box(ax, 4.42, 3.98, 4.68, 0.36, "说话人 B (1.2 s 插入)：“对，把预算表带上”",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.8, rounding=0.06, zorder=4)

    # Panel ①: PIT
    draw_header_card(ax, 0.20, 0.22, 4.14, 3.22, "① PIT：多头并行 + 排列最小化",
                     ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=8.2)
    draw_box(ax, 0.40, 2.38, 1.36, 0.44, "头 #1 ($\\hat{y}_1$)", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 0.40, 1.80, 1.36, 0.44, "头 #2 ($\\hat{y}_2$)", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 2.86, 2.38, 1.28, 0.44, "真值 $y_A$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 2.86, 1.80, 1.28, 0.44, "真值 $y_B$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.7, zorder=4)
    draw_arrow(ax, (1.80, 2.60), (2.80, 2.60), color=PALETTE["blue"], lw=1.25, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (1.80, 2.02), (2.80, 2.02), color=PALETTE["rust"], lw=1.25, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (1.80, 2.54), (2.80, 2.08), color=PALETTE["muted"], lw=1.0, ls="--", head_length=4.2, head_width=2.6)
    draw_arrow(ax, (1.80, 2.08), (2.80, 2.54), color=PALETTE["muted"], lw=1.0, ls="--", head_length=4.2, head_width=2.6)
    ax.text(2.30, 2.31, "$\\pi$", ha="center", va="center", fontsize=8.4, color=PALETTE["ink"],
            bbox=dict(boxstyle="circle,pad=0.10", facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.75), zorder=6)

    draw_box(ax, 0.40, 1.16, 3.74, 0.50,
             "$\\mathcal{L}_{\\mathrm{PIT}} = \\min_{\\pi} \\sum_{s=1}^{S} \\mathcal{L}(\\hat{y}_s, y_{\\pi(s)})$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, fontsize=8.0, zorder=4)
    draw_box(ax, 0.40, 0.36, 3.74, 0.70,
             "• 须固定人数 S，枚举复杂度 O(S!)\n• 滑窗拼接易发生跨段身份互换",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, ha="left", pad_x=0.14, zorder=4)

    # Panel ②: SOT (extra inner padding on dialogue chips for clean ZH & EN fit)
    draw_header_card(ax, 4.73, 0.22, 4.14, 3.22, "② SOT：按起音串行单流 AR",
                     ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=8.2)
    ax.text(6.80, 2.74, "依起音时刻排序（无需固定 S）：",
            ha="center", va="center", fontsize=7.7, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 4.84, 2.10, 0.99, 0.48, "A: 明天…", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.3, rounding=0.05, zorder=4)
    draw_box(ax, 5.88, 2.10, 0.46, 0.48, "<sc>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.2, rounding=0.05, zorder=4)
    draw_box(ax, 6.39, 2.10, 0.99, 0.48, "B: 预算…", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.3, rounding=0.05, zorder=4)
    draw_box(ax, 7.43, 2.10, 0.46, 0.48, "<sc>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.2, rounding=0.05, zorder=4)
    draw_box(ax, 7.94, 2.10, 0.82, 0.48, "A: 好的", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.3, rounding=0.05, zorder=4)

    draw_box(ax, 4.88, 1.46, 3.84, 0.48,
             "换人符 <sc> 解耦重叠，单头共享语境",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.6, zorder=4)
    draw_box(ax, 4.88, 0.36, 3.84, 0.98,
             "• 天然适配多说话人 LLM-ASR\n• 可泛化至未知人数 S 会议\n• 评测：cpWER / tcpWER",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.55, ha="left", pad_x=0.16, zorder=4)

    # Panel ③: Sortformer & Powerset DiariZen
    draw_header_card(ax, 9.26, 0.22, 4.14, 3.22, "③ Sortformer / Powerset 日志",
                     ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=8.2)
    ax.text(11.33, 2.74, "到达顺序 (Sort Loss) & 幂集状态：",
            ha="center", va="center", fontsize=7.7, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 9.46, 2.28, 1.78, 0.34, "轨 1 = 首达 (A)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.6, rounding=0.05, zorder=4)
    draw_box(ax, 11.42, 2.28, 1.78, 0.34, "轨 2 = 次达 (B)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.6, rounding=0.05, zorder=4)
    ps_segs = [
        (9.46, 0.88, "{A}", TINTS["blue"], PALETTE["blue"]),
        (10.34, 1.12, "{A,B}", "#F5DDD5", PALETTE["rust"]),
        (11.46, 0.82, "{B}", TINTS["rust"], PALETTE["rust"]),
        (12.28, 0.92, "{A}", TINTS["blue"], PALETTE["blue"]),
    ]
    for px, pw, ptxt, pfc, pec in ps_segs:
        ax.add_patch(Rectangle((px, 1.76), pw, 0.38, facecolor=pfc, edgecolor=pec, lw=0.9, zorder=4))
        ax.text(px + pw / 2.0, 1.95, ptxt, ha="center", va="center", fontsize=7.7, color=PALETTE["ink"], zorder=5)

    draw_box(ax, 9.46, 0.36, 3.74, 1.24,
             "• Sortformer：按到达顺序分配说话人\n• DiariZen 论文：局部幂集分类\n  跨窗用带约束的 AHC",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, ha="left", pad_x=0.14, zorder=4)

    draw_arrow(ax, (2.27, 3.77), (2.27, 3.47), color=PALETTE["rust"], lw=1.6)
    draw_arrow(ax, (6.80, 3.77), (6.80, 3.47), color=PALETTE["blue"], lw=1.6)
    draw_arrow(ax, (11.33, 3.77), (11.33, 3.47), color=PALETTE["teal"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig106_concept_sot_pit_diarization.png")


# ---------------------------------------------------------------------------
# Chapter 6 Concept Diagrams: fig107 .. fig109
# ---------------------------------------------------------------------------

def make_fig107_concept_ar_vs_cfm_maskgct() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.7),
        (0, 13.6),
        (0, 5.7),
        "零样本语音合成三大架构对比：① 串行 AR 暴露偏差 · ② 并行 OT-CFM 直线流 · ③ 并行掩码 MaskGCT",
    )

    # Shared concrete prompt ribbon across top
    draw_box(
        ax, 0.20, 5.08, 13.20, 0.40,
        "共享输入：3 s 音色 + 文本“今天天气真不错” → [B, T, d] 声学表征 → 24/48 kHz 波形",
        fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.0, fontsize=8.0, text_color=PALETTE["ink"], rounding=0.07,
    )

    # Column ①: AR Semantic LM + Causal CFM (Sequential Drift Contrast)
    draw_header_card(
        ax, 0.20, 0.22, 4.18, 4.70,
        "① 串行自回归预测\nCosyVoice 2/3 · Qwen3-TTS",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.56, title_fs=8.1, rounding=0.12,
    )
    draw_box(ax, 0.38, 3.74, 3.82, 0.44, "逐帧预测离散码",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.7, zorder=4)
    draw_arrow(ax, (2.29, 3.71), (2.29, 3.48), color=PALETTE["blue"], lw=1.45)

    # Mechanism ①: Causal mask + AR chain WITH visual error-drift propagation
    draw_box(ax, 0.38, 2.02, 3.82, 1.44, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.08, zorder=4)
    mx0, my0, msz = 0.52, 2.52, 0.17
    for r in range(4):
        for c in range(4):
            mfc = "#5D92C5" if c <= r else "#ECEAE4"
            ax.add_patch(Rectangle((mx0 + c * msz, my0 + (3 - r) * msz), msz - 0.015, msz - 0.015,
                                   facecolor=mfc, edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(mx0 + 2 * msz, 2.30, "因果掩码", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    # Sequential tokens showing drift on s_3 -> s_4
    ar_specs = [
        (1.42, "$s_1$", TINTS["blue"], PALETTE["blue"]),
        (2.10, "$s_2$", TINTS["blue"], PALETTE["blue"]),
        (2.78, "$s_3'$", TINTS["rust"], PALETTE["rust"]),
        (3.46, "$s_4'$", "#F4D1C7", PALETTE["rust"]),
    ]
    for idx, (tx, tok, tfc, tec) in enumerate(ar_specs):
        draw_box(ax, tx, 2.74, 0.48, 0.40, tok, fc=tfc, ec=tec, lw=0.95, fontsize=7.8, rounding=0.05, zorder=5)
        if idx < 3:
            acol = PALETTE["rust"] if idx >= 1 else PALETTE["blue"]
            draw_arrow(ax, (tx + 0.50, 2.94), (tx + 0.66, 2.94), color=acol, lw=1.25, head_length=4.0, head_width=2.5)
    # Self-loop / drift warning arc over s_3' -> s_4'
    draw_arrow(ax, (3.02, 3.16), (3.70, 3.16), color=PALETTE["rust"], lw=1.35, ls="--", rad=-0.28, head_length=4.0, head_width=2.5)
    ax.text(3.36, 3.36, "误差累积", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none"), zorder=6)
    ax.text(2.72, 2.26, "串行依赖 p(s_t | s_<t) · 流式友好",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (2.29, 1.99), (2.29, 1.76), color=PALETTE["blue"], lw=1.45)
    draw_box(ax, 0.38, 1.14, 3.82, 0.58,
             "Qwen3-TTS-25Hz：分块流匹配\n12Hz 版：12.5 Hz 因果卷积",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 0.38, 0.34, 3.82, 0.70,
             "优势：韵律自然、极低延迟流式\n风险：暴露偏差致复读/漏字，需 RAS/RL",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.5, ha="left", pad_x=0.14, zorder=4)

    # Column ②: Non-AR OT-CFM DiT (Parallel Continuous Flow)
    draw_header_card(
        ax, 4.71, 0.22, 4.18, 4.70,
        "② 并行 OT-CFM 直线流 DiT\nF5-TTS · E2-TTS · ZipVoice",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.56, title_fs=8.1, rounding=0.12,
    )
    draw_box(ax, 4.89, 3.74, 3.82, 0.44, "输入：[参考谱 ‖ 掩码区] + 填充字符",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.7, zorder=4)
    draw_arrow(ax, (6.80, 3.71), (6.80, 3.48), color=PALETTE["teal"], lw=1.45)

    # Mechanism ②: Parallel straight OT velocity field across all frames simultaneously
    draw_box(ax, 4.89, 2.02, 3.82, 1.44, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(6.80, 3.32, "全帧并行直线 ODE (10–32 步)", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 5.06, 2.40, 0.72, 0.72, "$z_0$\n高斯噪", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 7.82, 2.40, 0.72, 0.72, "$z_1$\n目标谱", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.5, rounding=0.05, zorder=5)
    for ay in (2.52, 2.76, 3.00):
        draw_arrow(ax, (5.84, ay), (7.76, ay), color=PALETTE["teal"], lw=1.45, head_length=4.5, head_width=2.8)
    ax.text(6.80, 2.76, "$v_\\theta \\approx z_1 - z_0$", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"],
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=0.7), zorder=6)
    ax.text(6.80, 2.18, "无串行依赖 · 并行演化 τ ∈ [0, 1]", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (6.80, 1.99), (6.80, 1.76), color=PALETTE["teal"], lw=1.45)
    draw_box(ax, 4.89, 1.14, 3.82, 0.58,
             "ZipVoice-Distill 4 NFE，F5-TTS 32 NFE\nH20 上前者快 23.7 倍",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 4.89, 0.34, 3.82, 0.70,
             "优势：零自回归漂移、整句并行极快\n风险：须预估总时长；流式切块难",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.5, ha="left", pad_x=0.14, zorder=4)

    # Column ③: Non-AR Masked Generation (MaskGCT Parallel Unmasking)
    draw_header_card(
        ax, 9.22, 0.22, 4.18, 4.70,
        "③ 并行迭代去掩码 (MaskGCT)\nMaskGCT · SoundStorm 演进",
        ec=PALETTE["plum"], fc=TINTS["plum"], header_h=0.56, title_fs=8.1, rounding=0.12,
    )
    draw_box(ax, 9.40, 3.74, 3.82, 0.44, "两阶段：T2S 语义码 → S2A 声学码",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.9, fontsize=7.7, zorder=4)
    draw_arrow(ax, (11.31, 3.71), (11.31, 3.48), color=PALETTE["plum"], lw=1.45)

    # Mechanism ③: Iterative Parallel Unmasking Grid (6 spacious cells >= 7.5pt!)
    draw_box(ax, 9.40, 2.02, 3.82, 1.44, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(11.31, 3.32, "余弦置信度并行去掩码 (10–25 步)", ha="center", va="center", fontsize=7.6, color=PALETTE["plum"], zorder=5)
    grid_rows = [
        (2.94, "步 0", set()),
        (2.63, "步 k", {1, 2, 4}),
        (2.32, "步 N", {0, 1, 2, 3, 4, 5}),
    ]
    for ry, rlbl, unmasked in grid_rows:
        ax.text(10.02, ry + 0.12, rlbl, ha="right", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)
        for ci in range(6):
            cx = 10.14 + ci * 0.48
            is_open = ci in unmasked
            cfc = "#D6BDD8" if (is_open and ry > 2.50) else ("#BCE2D9" if is_open else "#EAE7E0")
            cec = PALETTE["plum"] if (is_open and ry > 2.50) else (PALETTE["teal"] if is_open else PALETTE["line"])
            ct = "c" if is_open else "M"
            ax.add_patch(Rectangle((cx, ry), 0.42, 0.24, facecolor=cfc, edgecolor=cec, lw=0.8, zorder=5))
            ax.text(cx + 0.21, ry + 0.12, ct, ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=6)
    ax.text(11.31, 2.15, "掩码率 γ(t) = cos(πt/2) 逐轮锁定", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    draw_arrow(ax, (11.31, 1.99), (11.31, 1.76), color=PALETTE["plum"], lw=1.45)
    draw_box(ax, 9.40, 1.14, 3.82, 0.58,
             "双向全局上下文补全多级码本\n免显式时长对齐 → Codec 解码",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.7, zorder=4)
    draw_box(ax, 9.40, 0.34, 3.82, 0.70,
             "优势：全局双向上下文、音色韵律极稳\n风险：整句生成为主，首包延迟偏高",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.5, ha="left", pad_x=0.14, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig107_concept_ar_vs_cfm_maskgct.png")


def make_fig108_concept_pre_tts_text_hygiene() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.4),
        (0, 13.6),
        (0, 5.4),
        "实时发声 Pre-TTS 文本卫生四级管线（① 禁词掩码 → ② NSW 规范化 → ③ 多音字消歧 → ④ 流式分句）",
    )

    # Stage 0: Raw LLM Output (parse_math=False on literal '$1.5k'!)
    draw_header_card(ax, 0.20, 1.56, 2.38, 3.44, "原始 LLM 书面输出", ec=PALETTE["rust"], fc=TINTS["rust"], title_fs=8.2)
    ax.text(1.39, 4.30, "直连 TTS 的典型灾难：", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=5)
    dirty_items = [
        (3.74, "**重点**", "读星号"),
        (3.22, "$1.5k", "逐字拼"),
        (2.70, "银行行长", "误读 xíng"),
        (2.18, "|---|---|", "卡顿静音"),
        (1.68, "https://…", "冗长拼读"),
    ]
    for dy, dtok, derr in dirty_items:
        draw_box(ax, 0.32, dy, 1.04, 0.38, dtok, fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85,
                 fontsize=7.5, text_color=PALETTE["rust"], rounding=0.05, parse_math=False, zorder=4)
        ax.text(1.42, dy + 0.19, f"→ {derr}", ha="left", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    # Stage ①: Decoding-Time Logits Masking
    draw_header_card(ax, 2.92, 1.56, 2.40, 3.44, "① 解码期禁词掩码", ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=8.2)
    draw_box(ax, 3.06, 2.82, 2.12, 1.56, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(4.12, 4.20, "采样前 Logit 约束", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=5)
    ax.plot([3.18, 5.06], [3.46, 3.46], color=PALETTE["slate"], lw=0.85, zorder=5)
    bars = [
        (3.28, 0.44, "今", PALETTE["blue"]),
        (3.60, 0.36, "天", PALETTE["blue"]),
        (3.92, 0.50, "重", PALETTE["blue"]),
        (4.26, -0.34, "*", PALETTE["rust"]),
        (4.58, -0.34, "#", PALETTE["rust"]),
        (4.90, -0.34, "|", PALETTE["rust"]),
    ]
    for bx, bh, blbl, bcol in bars:
        by = 3.46 if bh > 0 else 3.46 + bh
        ax.add_patch(Rectangle((bx - 0.09, by), 0.18, abs(bh), facecolor=bcol, edgecolor="none", alpha=0.85, zorder=5))
        ly = 3.30 if bh > 0 else 3.62
        ax.text(bx, ly, blbl, ha="center", va="center", fontsize=7.5, color=bcol, zorder=6)
    ax.text(4.56, 2.96, "logit = -∞", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=6)
    draw_box(ax, 3.06, 1.72, 2.12, 0.94,
             "forbidden_tokens 屏蔽\n(MiniCPM-o / vLLM)\n或口语偏好对齐 FaST",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.5, zorder=4)

    # Stage ②: Text Normalization (NSW verbalization)
    draw_header_card(ax, 5.66, 1.56, 2.46, 3.44, "② NSW 口语规范化", ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=8.2)
    ax.text(6.89, 4.28, "WFST / WeText / PolyNorm", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)
    tn_pairs = [
        (3.64, "$1.5k", "一千五百美元"),
        (3.04, "2026/12", "二零二六年十二月"),
        (2.44, "3.14%", "百分之三点一四"),
    ]
    for ty, tsrc, tdst in tn_pairs:
        draw_box(ax, 5.76, ty, 0.78, 0.42, tsrc, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.8,
                 fontsize=7.5, rounding=0.05, parse_math=False, zorder=4)
        draw_arrow(ax, (6.57, ty + 0.21), (6.77, ty + 0.21), color=PALETTE["teal"], lw=1.2, head_length=3.6, head_width=2.3)
        draw_box(ax, 6.80, ty, 1.22, 0.42, tdst, fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85,
                 fontsize=7.5, rounding=0.05, zorder=4)
    draw_box(ax, 5.76, 1.72, 2.26, 0.54, "URL / 代码块自动口播摘要",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.5, zorder=4)

    # Stage ③: G2P & Chinese Polyphone Disambiguation
    draw_header_card(ax, 8.46, 1.56, 2.40, 3.44, "③ G2P 多音字消歧", ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=8.2)
    ax.text(9.66, 4.28, "上下文消歧 (g2pW / LLM)", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], zorder=5)
    draw_box(ax, 8.60, 3.60, 2.12, 0.48, "银行 → yín háng", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.7, rounding=0.06, zorder=4)
    draw_box(ax, 8.60, 2.98, 2.12, 0.48, "步行 → bù xíng", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=7.7, rounding=0.06, zorder=4)
    draw_box(ax, 8.60, 1.72, 2.12, 1.10,
             "行内拼音覆写：\n行长 → [háng][zhǎng]\n(CosyVoice 3)",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.9, fontsize=7.6, zorder=4)

    # Stage ④: Streaming Phrase Buffer
    draw_header_card(ax, 11.20, 1.56, 2.20, 3.44, "④ 流式韵律分句", ec=PALETTE["plum"], fc=TINTS["plum"], title_fs=8.2)
    ax.text(12.30, 4.28, "增量短句推入声码器：", ha="center", va="center", fontsize=7.5, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 11.34, 3.58, 1.92, 0.50, "首块 8–15 字\n(极低 TTFA)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_arrow(ax, (12.30, 3.55), (12.30, 3.30), color=PALETTE["plum"], lw=1.3, head_length=4.0, head_width=2.5)
    draw_box(ax, 11.34, 2.76, 1.92, 0.50, "后续按逗号 / 句号切块",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.5, rounding=0.06, zorder=4)
    draw_arrow(ax, (12.30, 2.73), (12.30, 2.48), color=PALETTE["plum"], lw=1.3, head_length=4.0, head_width=2.5)
    draw_box(ax, 11.34, 1.72, 1.92, 0.72, "语义完整块送入\nTalker / 声码器",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.6, zorder=4)

    # Stage arrows
    for x0, x1, col in [
        (2.61, 2.89, PALETTE["rust"]),
        (5.35, 5.63, PALETTE["blue"]),
        (8.15, 8.43, PALETTE["teal"]),
        (10.89, 11.17, PALETTE["ochre"]),
    ]:
        draw_arrow(ax, (x0, 3.25), (x1, 3.25), color=col, lw=1.65)

    # Bottom Bidirectional Symmetry Strip
    draw_box(ax, 0.20, 0.20, 13.20, 1.06, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.1, rounding=0.10, zorder=2)
    draw_box(ax, 0.38, 0.76, 5.80, 0.38,
             "ASR 侧：声波 → Post-ASR ITN → 规范书面符号",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.7, rounding=0.06, zorder=4)
    ax.text(6.80, 0.95, "$\\Longleftrightarrow$", ha="center", va="center", fontsize=11.0, color=PALETTE["slate"], zorder=5)
    draw_box(ax, 7.42, 0.76, 5.80, 0.38,
             "TTS 侧：LLM 输出 → Pre-TTS 卫生 → 纯净口语流",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.7, rounding=0.06, zorder=4)
    ax.text(6.80, 0.44,
            "双向对称设计：语音 Agent 多数“听感笨拙”源自文本边界，须成对设计逆向规整管线。",
            ha="center", va="center", fontsize=7.8, color=PALETTE["ink"], zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig108_concept_pre_tts_text_hygiene.png")


def make_fig109_concept_podcast_dialogue_prosody() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.8),
        (0, 13.6),
        (0, 5.8),
        "多说话人播客对话合成：A / B 双平行声轨负 FTO 重叠调度与跨轮基频协同",
    )

    # Top Compact 3-Step Architecture Ribbon (① → ② → ③)
    draw_box(ax, 0.20, 4.44, 4.10, 1.02, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.09, zorder=3)
    ax.text(2.25, 5.24, "① 双人对话剧本 + 副语言标记", ha="center", va="center", fontsize=8.0, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 0.34, 4.58, 3.82, 0.50,
             "[A] 6.25 Hz 编解码器延迟仅 160 ms\n[B] “嗯！” · (笑声) “真离谱，展开讲讲！”",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, fontsize=7.5, ha="left", pad_x=0.10, rounding=0.06, zorder=4)

    draw_box(ax, 4.68, 4.44, 4.24, 1.02, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, rounding=0.09, zorder=3)
    ax.text(6.80, 5.24, "② 跨轮联合 KV 历史 + 超低帧率主干", ha="center", va="center", fontsize=8.0, color=PALETTE["teal"], zorder=5)
    kv_toks = [
        (4.84, "T1", TINTS["blue"], PALETTE["blue"]),
        (5.46, "A1", "#C8EAE2", PALETTE["teal"]),
        (6.08, "T2", TINTS["rust"], PALETTE["rust"]),
        (6.70, "A2", "#F5DDD5", PALETTE["rust"]),
    ]
    for kx, ktxt, kfc, kec in kv_toks:
        draw_box(ax, kx, 4.62, 0.50, 0.42, ktxt, fc=kfc, ec=kec, lw=0.85, fontsize=7.6, rounding=0.05, zorder=4)
    draw_arrow(ax, (7.24, 4.83), (7.50, 4.83), color=PALETTE["teal"], lw=1.3, head_length=4.0, head_width=2.5)
    draw_box(ax, 7.54, 4.58, 1.24, 0.50, "VibeVoice\nCSM / Dia", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)

    draw_box(ax, 9.30, 4.44, 4.10, 1.02, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, rounding=0.09, zorder=3)
    ax.text(11.35, 5.24, "③ 音色锚点与基频协同公式 (6-20)", ha="center", va="center", fontsize=8.0, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 9.44, 4.58, 3.82, 0.50,
             "$f_0^{\\mathrm{eff}}=(1-\\alpha)f_0^{\\mathrm{base}}+\\alpha f_0^{\\mathrm{prev}}$\n锚定 A (135 Hz) / B (215 Hz) 零漂移",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, fontsize=7.5, rounding=0.06, zorder=4)

    draw_arrow(ax, (4.33, 4.95), (4.65, 4.95), color=PALETTE["ink"], lw=1.55)
    draw_arrow(ax, (8.95, 4.95), (9.27, 4.95), color=PALETTE["ink"], lw=1.55)

    # Panel (a): Baseline — Single-Sentence Splicing (ZERO overlap, stiff step F_0)
    draw_box(ax, 0.20, 2.86, 13.20, 1.32, "", fc="#FAF9F6", ec=PALETTE["slate"], lw=1.1, ls="--", rounding=0.10, zorder=2)
    ax.text(0.42, 3.98, "(a) 传统单句拼接基线：双轨零重叠（FTO 恒 > 0，死板静音间隙）+ 基频僵硬阶跃",
            ha="left", va="center", fontsize=8.1, color=PALETTE["slate"], zorder=5)
    ax.text(0.42, 3.58, "轨 A", ha="left", va="center", fontsize=7.8, color=PALETTE["blue"], zorder=5)
    ax.text(0.42, 3.12, "轨 B", ha="left", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=5)
    # Track lines
    ax.plot([1.08, 13.14], [3.58, 3.58], color=PALETTE["line"], lw=0.8, ls=":", zorder=3)
    ax.plot([1.08, 13.14], [3.12, 3.12], color=PALETTE["line"], lw=0.8, ls=":", zorder=3)
    # Non-overlapping stiff blocks + flat step F0 lines
    draw_box(ax, 1.14, 3.42, 3.56, 0.32, "A1 独立合成 (平直 135 Hz)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.05, zorder=4)
    ax.plot([4.76, 5.48], [3.35, 3.35], color=PALETTE["muted"], lw=1.0, ls="--", zorder=4)
    ax.text(5.12, 3.35, "静音", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none"), zorder=5)
    draw_box(ax, 5.56, 2.96, 3.46, 0.32, "B1 独立合成 (阶跃 215 Hz)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.5, rounding=0.05, zorder=4)
    ax.plot([9.08, 9.78], [3.35, 3.35], color=PALETTE["muted"], lw=1.0, ls="--", zorder=4)
    ax.text(9.43, 3.35, "静音", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none"), zorder=5)
    draw_box(ax, 9.86, 3.42, 3.22, 0.32, "A2 独立合成 (重置 135 Hz)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.05, zorder=4)

    # Panel (b): Unified Multi-Speaker Dialogue Model (2 PARALLEL Speaker Timelines + Overlap Bands + Entrained F0)
    draw_box(ax, 0.20, 0.16, 13.20, 2.54, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.35, rounding=0.10, zorder=2)
    ax.text(0.42, 2.53, "(b) 统一对话模型：Speaker A / B 两条平行声轨（阴影带 = 负 FTO 附和 / 笑声 / 抢话交叠）",
            ha="left", va="center", fontsize=8.2, color=PALETTE["teal"], zorder=5)

    # Shaded Overlap Bands spanning BOTH parallel speaker lanes with clean badge clearance!
    # Overlap Band 1: Backchannel "嗯" (FTO = -700 ms)
    ax.add_patch(Rectangle((3.04, 0.54), 1.50, 1.80, facecolor="#F8E7C2", edgecolor=PALETTE["ochre"], lw=1.0, ls="--", alpha=0.80, zorder=3))
    ax.text(3.79, 2.14, "附和重叠 (-700 ms)", ha="center", va="center", fontsize=7.3, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.09", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.75), zorder=7)
    # Overlap Band 2: Laughter + Interruption Turn-taking (FTO = -260 ms)
    ax.add_patch(Rectangle((5.50, 0.54), 1.48, 1.80, facecolor="#F5DDD5", edgecolor=PALETTE["rust"], lw=1.0, ls="--", alpha=0.80, zorder=3))
    ax.text(6.24, 2.14, "笑声抢话 (-260 ms)", ha="center", va="center", fontsize=7.3, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.09", facecolor="#FFFFFF", edgecolor=PALETTE["rust"], lw=0.75), zorder=7)
    # Overlap Band 3: Smooth Turn-taking Latch
    ax.add_patch(Rectangle((9.44, 0.54), 1.16, 1.80, facecolor="#E6D9EA", edgecolor=PALETTE["plum"], lw=1.0, ls="--", alpha=0.80, zorder=3))
    ax.text(10.02, 2.14, "吸气接话重叠", ha="center", va="center", fontsize=7.3, color=PALETTE["plum"],
            bbox=dict(boxstyle="round,pad=0.09", facecolor="#FFFFFF", edgecolor=PALETTE["plum"], lw=0.75), zorder=7)

    # Parallel Lane A (upper lane y = 1.48..1.90)
    ax.text(0.42, 1.70, "Speaker A\n(135→150)", ha="left", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=5)
    ax.plot([1.54, 13.14], [1.70, 1.70], color="#D6CFC2", lw=0.8, zorder=3)
    draw_box(ax, 1.56, 1.49, 4.90, 0.42, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.06, alpha=0.92, zorder=4)
    draw_wave_segment(ax, 1.66, 6.36, 1.62, 0.08, PALETTE["blue"], cycles=10.0, lw=0.95, zorder=5)
    ax.text(3.60, 1.80, "A1：“听说那个 6.25 Hz 编解码器了吗？”", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=6)

    draw_box(ax, 9.52, 1.49, 3.58, 0.42, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.06, alpha=0.92, zorder=4)
    draw_wave_segment(ax, 9.62, 13.00, 1.62, 0.08, PALETTE["blue"], cycles=7.0, lw=0.95, zorder=5)
    ax.text(11.31, 1.80, "A2：(吸气)“声调细节靠流匹配补齐”", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=6)

    # Parallel Lane B (lower lane y = 0.92..1.34)
    ax.text(0.42, 1.13, "Speaker B\n(215→195)", ha="left", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=5)
    ax.plot([1.54, 13.14], [1.13, 1.13], color="#D6CFC2", lw=0.8, zorder=3)
    # B Backchannel "嗯" strictly aligned inside Overlap Band 1!
    draw_box(ax, 3.16, 0.92, 1.26, 0.42, "B 附和：“嗯”", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.6, text_color=PALETTE["ink"], rounding=0.06, zorder=5)
    # B Main Reply + Laughter overlapping A1 tail & A2 start
    draw_box(ax, 5.58, 0.92, 4.92, 0.42, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, rounding=0.06, alpha=0.92, zorder=4)
    draw_wave_segment(ax, 5.68, 10.40, 1.05, 0.08, PALETTE["rust"], cycles=11.0, phase=0.8, lw=0.95, zorder=5)
    ax.text(8.04, 1.23, "B1：(laughs)“听说了！延迟才 160 ms！”", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=6)

    # Bottom smooth entrained F0 pitch contour ribbon (y = 0.50..0.80) with clean margin above bottom label!
    ax.text(0.42, 0.64, "协同 F0 曲线", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)
    ax.plot([1.56, 13.10], [0.49, 0.49], color=PALETTE["line"], lw=0.85, zorder=3)
    # Smooth A1 F0 -> rises gently
    xa1 = np.linspace(1.62, 6.40, 50)
    ya1 = 0.58 + 0.04 * np.sin(2.5 * (xa1 - 1.62)) + 0.03 * (xa1 - 1.62) / 4.8
    ax.plot(xa1, ya1, color=PALETTE["blue"], lw=1.9, zorder=6)
    # Smooth B backchannel F0 blip
    xbb = np.linspace(3.20, 4.36, 24)
    ybb = 0.72 + 0.05 * np.sin(np.pi * (xbb - 3.20) / 1.16)
    ax.plot(xbb, ybb, color=PALETTE["ochre"], lw=1.8, ls="--", zorder=6)
    # Smooth B1 F0 (entrains down slightly toward A: 215 -> 195 Hz)
    xb1 = np.linspace(5.64, 10.44, 55)
    ub1 = (xb1 - 5.64) / 4.80
    yb1 = 0.76 - 0.08 * ub1 + 0.06 * np.sin(np.pi * ub1)
    ax.plot(xb1, yb1, color=PALETTE["rust"], lw=1.9, zorder=6)
    # Smooth A2 F0 (entrains up slightly toward B: 135 -> 150 Hz)
    xa2 = np.linspace(9.58, 13.02, 40)
    ya2 = 0.64 + 0.04 * np.sin(3.2 * (xa2 - 9.58))
    ax.plot(xa2, ya2, color=PALETTE["blue"], lw=1.9, zorder=6)
    ax.text(13.08, 0.31, "时间 t → (重叠占比 11.6%)", ha="right", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=6)

    return save_concept_png(fig, FIG_DIR / "fig109_concept_podcast_dialogue_prosody.png")


# ---------------------------------------------------------------------------
# Chapter 7 Concept Diagrams: fig110 .. fig112
# ---------------------------------------------------------------------------

def make_fig110_concept_lalm_caption_aqa() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.4),
        (0, 13.6),
        (0, 5.4),
        "通用音频理解大模型 (LALM) 统一架构：① 多源声波 → ② 声学编码 → ③ 保序投影 → ④ 多任务推理",
    )

    # ① Left: 3 Heterogeneous Acoustic Inputs (10 s · 16 kHz)
    draw_box(ax, 0.20, 3.56, 2.38, 1.34, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.39, 4.70, "① 人类语音 S", ha="center", va="center", fontsize=8.0, color=PALETTE["blue"], zorder=5)
    draw_wave_segment(ax, 0.42, 2.34, 4.28, 0.19, PALETTE["blue"], cycles=5.5, lw=1.2, zorder=5)
    ax.text(1.39, 3.82, "内容 · 语调 · 情绪 · 声纹\n10 s · 16 kHz",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.28, zorder=5)

    draw_box(ax, 0.20, 1.96, 2.38, 1.34, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.39, 3.10, "环境声事件 E", ha="center", va="center", fontsize=8.0, color=PALETTE["teal"], zorder=5)
    xs_e = np.linspace(0.42, 2.34, 80)
    ys_e = 2.68 + 0.18 * (
        np.exp(-((xs_e - 0.80) / 0.08) ** 2) * np.sin(36 * xs_e)
        + np.exp(-((xs_e - 1.56) / 0.14) ** 2) * np.sin(24 * xs_e)
        + 0.4 * np.exp(-((xs_e - 2.08) / 0.06) ** 2) * np.sin(45 * xs_e)
    )
    ax.plot(xs_e, ys_e, color=PALETTE["teal"], lw=1.2, zorder=5)
    ax.text(1.39, 2.22, "警笛 · 雨声 · 撞击方位\nAudioSet / AudioCaps",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.28, zorder=5)

    draw_box(ax, 0.20, 0.36, 2.38, 1.34, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, rounding=0.09, zorder=3)
    ax.text(1.39, 1.50, "音乐与歌声 M", ha="center", va="center", fontsize=8.0, color=PALETTE["ochre"], zorder=5)
    bar_hs = [0.16, 0.30, 0.22, 0.34, 0.18, 0.28, 0.32, 0.14, 0.26, 0.20]
    for bi, bh in enumerate(bar_hs):
        ax.add_patch(Rectangle((0.48 + bi * 0.18, 0.94), 0.12, bh, facecolor=PALETTE["ochre"], alpha=0.75, edgecolor="none", zorder=5))
    ax.text(1.39, 0.62, "和弦 · 节拍 · 乐器曲式\nMuchoMusic / MMAR",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.28, zorder=5)

    # ② Middle-Left: 2-Generation Audio Encoder
    draw_header_card(ax, 2.94, 0.36, 3.08, 4.54, "② 全声学编码器（两代）", ec=PALETTE["blue"], fc=PALETTE["bg"], title_fs=8.2)

    draw_box(ax, 3.10, 2.50, 2.76, 1.76, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(4.48, 4.08, "初代双塔：SALMONN", ha="center", va="center", fontsize=7.7, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 3.22, 3.32, 1.06, 0.56, "Whisper\n强语音", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 4.68, 3.32, 1.06, 0.56, "BEATs\n强音效", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    ax.text(4.48, 3.60, "⊕", ha="center", va="center", fontsize=10.5, color=PALETTE["blue"], zorder=6)
    ax.text(4.48, 2.86, "帧级拼接，消除“只听人声、\n漏听警笛”的语音偏置",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.28, zorder=5)

    draw_box(ax, 3.10, 0.54, 2.76, 1.76, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(4.48, 2.12, "当代统一单塔 (2025–26)", ha="center", va="center", fontsize=7.7, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 3.22, 1.36, 2.52, 0.56, "AF-Whisper / AuT 单塔\n统一覆盖 $S \\cup E \\cup M$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.45, rounding=0.05, zorder=5)
    ax.text(4.48, 0.90, "AF-Whisper: $[B, 500, d_a]$ (50 Hz)\nAuT 原生 12.5 Hz · 长窗 >10 min",
            ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # ③ Middle: Order-Preserving Projector (500 frames -> 125 tokens)
    draw_header_card(ax, 6.36, 1.12, 1.76, 2.98, "③ 保序投影", ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.40, title_fs=8.1)
    ax.text(7.24, 3.44, "500 帧 (50 Hz)", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)
    draw_frame_strip(ax, 6.52, 3.04, 1.44, 0.24, 6, "#FFFFFF", PALETTE["ochre"], gap=0.025, zorder=5)
    draw_arrow(ax, (7.24, 3.00), (7.24, 2.70), color=PALETTE["ochre"], lw=1.4, head_length=4.2, head_width=2.6)
    draw_frame_strip(ax, 6.62, 2.40, 1.24, 0.24, 3, "#F1DFB6", PALETTE["ochre"], gap=0.04, zorder=5)
    ax.text(7.24, 2.18, "125 帧 (12.5 Hz)", ha="center", va="center", fontsize=7.5, color=PALETTE["ochre"], zorder=5)
    ax.text(7.24, 1.62, "帧拼接 MLP / 卷积\n严格保序供定位",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # ④ Middle-Right: Unified Instruction LLM Backbone with Concrete AQA Example
    draw_header_card(ax, 8.46, 0.36, 2.44, 4.54, "④ 指令 LLM 主干", ec=PALETTE["plum"], fc=TINTS["plum"], title_fs=8.2)
    draw_box(ax, 8.60, 3.66, 2.16, 0.56, "Qwen2.5 / Qwen3\nLlama-3 (7–32B)",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.6, rounding=0.06, zorder=4)
    draw_box(ax, 8.60, 3.04, 0.90, 0.42, "<audio>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
    ax.text(9.68, 3.25, "+", ha="center", va="center", fontsize=9.0, color=PALETTE["ink"], zorder=5)
    draw_box(ax, 9.86, 3.04, 0.90, 0.42, "提问", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
    draw_arrow(ax, (9.68, 3.00), (9.68, 2.68), color=PALETTE["plum"], lw=1.4, head_length=4.4, head_width=2.8)
    draw_box(ax, 8.60, 1.56, 2.16, 1.08,
             "多跳问答样例：\n“警笛响起前\n说话人情绪如何？”",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_box(ax, 8.60, 0.56, 2.16, 0.84,
             "• <think> 声学思维链\n• 时间戳定位 / 追问",
             fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.5, ha="left", pad_x=0.10, zorder=4)

    # Right: Four downstream capabilities via vertical bus
    outs = [
        (3.96, "音频描述 (AAC)\n细粒度声景叙事", TINTS["teal"], PALETTE["teal"]),
        (2.80, "音频问答 (AQA)\nMMAU / MMAR 推理", TINTS["blue"], PALETTE["blue"]),
        (1.64, "情感副语言 (SER)\n反语 · 情绪状态", TINTS["rust"], PALETTE["rust"]),
        (0.48, "时间定位与对话\n起止锚点 · 多轮", TINTS["ochre"], PALETTE["ochre"]),
    ]
    bus_x = 11.14
    ax.plot([10.92, bus_x], [2.62, 2.62], color=PALETTE["plum"], lw=1.55, zorder=4)
    ax.plot([bus_x, bus_x], [0.92, 4.40], color=PALETTE["plum"], lw=1.55, zorder=4)
    for oy, otxt, ofc, oec in outs:
        draw_box(ax, 11.42, oy, 1.98, 0.88, otxt, fc=ofc, ec=oec, lw=1.05, fontsize=7.6, rounding=0.07, zorder=4)
        draw_arrow(ax, (bus_x, oy + 0.44), (11.39, oy + 0.44), color=oec, lw=1.4, head_length=4.8, head_width=3.0)

    for y_in, col in [(4.22, PALETTE["blue"]), (2.62, PALETTE["teal"]), (1.02, PALETTE["ochre"])]:
        draw_arrow(ax, (2.61, y_in), (2.91, y_in), color=col, lw=1.5)
    draw_arrow(ax, (6.05, 2.62), (6.33, 2.62), color=PALETTE["blue"], lw=1.65)
    draw_arrow(ax, (8.15, 2.62), (8.43, 2.62), color=PALETTE["ochre"], lw=1.65)

    return save_concept_png(fig, FIG_DIR / "fig110_concept_lalm_caption_aqa.png")


def make_fig111_concept_inverted_scaling_mgrd() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.8),
        (0, 13.6),
        (0, 5.8),
        "音频思维链倒置缩放病灶 vs. Step-Audio-R1 MGRD 模态锚定蒸馏（反讽声学实例对比）",
    )

    # Top-Left Failure Branch: Bloated STT Self-Gaslighting on Concrete Sarcasm Example
    draw_box(ax, 0.20, 3.16, 9.22, 2.30, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.35, ls="--", rounding=0.12, zorder=2)
    draw_box(ax, 0.36, 4.96, 6.20, 0.40,
             "病灶 STT（文本替代思考）：冗长自我说服 → 音频注意力坍塌",
             fc=PALETTE["rust"], ec=PALETTE["rust"], fontsize=8.0, text_color="#FFFFFF", rounding=0.06, zorder=4)

    # Concrete sarcasm audio input box with mini falling cynical tone contour
    draw_box(ax, 0.36, 3.34, 2.32, 1.48, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(1.52, 4.62, "输入音频（反讽句）", ha="center", va="center", fontsize=7.6, color=PALETTE["slate"], zorder=5)
    ax.text(1.52, 4.30, "“太棒了，又加班”", ha="center", va="center", fontsize=8.1, color=PALETTE["ink"], zorder=5)
    xs_s = np.linspace(0.56, 2.48, 45)
    ys_s = 3.96 - 0.16 * (xs_s - 0.56) / 1.92 + 0.04 * np.sin(14 * (xs_s - 0.56))
    ax.plot(xs_s, ys_s, color=PALETTE["rust"], lw=1.6, zorder=5)
    ax.text(1.52, 3.54, "语调低沉拖长 · 叹气\n(声学 ≠ 字面)", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], linespacing=1.25, zorder=5)

    # Bloated self-gaslighting <think> box
    draw_box(ax, 3.00, 3.34, 3.74, 1.48,
             "冗长 <think>（脱离音频自我洗脑）：\n"
             "“字面‘太棒了’属积极词 → 加班或有奖金\n"
             " → 语义偏正面 → 应选【开心】”(错)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, fontsize=7.5, ha="left", pad_x=0.12, rounding=0.08, zorder=4)

    # Mini Audio-Attention Collapse Bar Chart (42% -> 18% -> 7%)
    draw_box(ax, 7.06, 3.34, 2.20, 1.48, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.08, zorder=4)
    ax.text(8.16, 4.64, "音频注意力坍塌", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=5)
    ax.plot([7.24, 9.10], [3.62, 3.62], color=PALETTE["line"], lw=0.9, zorder=4)
    stt_bars = [
        (7.50, 0.72, "42%", "L=20", PALETTE["ochre"]),
        (8.16, 0.34, "18%", "L=150", PALETTE["rust"]),
        (8.82, 0.14, "7%", "L=400", PALETTE["rust"]),
    ]
    for bx, bh, bpct, blbl, bcol in stt_bars:
        ax.add_patch(Rectangle((bx - 0.18, 3.62), 0.36, bh, facecolor=bcol, alpha=0.85, edgecolor="none", zorder=5))
        ax.text(bx, 3.62 + bh + 0.10, bpct, ha="center", va="center", fontsize=7.5, color=bcol, zorder=6)
        ax.text(bx, 3.46, blbl, ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=6)

    draw_arrow(ax, (2.71, 4.08), (2.97, 4.08), color=PALETTE["rust"], lw=1.55)
    draw_arrow(ax, (6.77, 4.08), (7.03, 4.08), color=PALETTE["rust"], lw=1.55)

    # Bottom-Left Solution Branch: Short Grounded ATT + Compact ① → ② → ③ MGRD Closed Loop
    draw_box(ax, 0.20, 0.20, 9.22, 2.78, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    draw_box(ax, 0.36, 2.52, 5.76, 0.38,
             "解方 ATT / MGRD：短链声学锚定思考 + 三步迭代蒸馏闭环",
             fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=7.95, text_color="#FFFFFF", rounding=0.06, zorder=4)

    # Top row inside Bottom Panel: Short grounded <think> vs sustained attention bars (with L=20/150/400 labels!)
    draw_box(ax, 0.36, 1.62, 6.38, 0.82,
             "简短锚定 <think>（直连声学证据，零自我洗脑）：\n"
             "“‘太棒了’尾音下沉 + 重叹气 → 韵律与字面冲突 → 判【反讽不满】”(对)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.5, ha="left", pad_x=0.14, rounding=0.07, zorder=4)
    # Sustained attention mini-bars with explicit % values AND L=20 / L=150 / L=400 x-labels
    draw_box(ax, 7.06, 1.62, 2.20, 0.82, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07, zorder=4)
    ax.text(8.16, 2.32, "音频注意力保底 ≥44%", ha="center", va="center", fontsize=7.4, color=PALETTE["teal"], zorder=5)
    ax.plot([7.20, 9.12], [1.84, 1.84], color=PALETTE["line"], lw=0.85, zorder=4)
    for bx, bh, bpct, blbl in [
        (7.48, 0.34, "48%", "L=20"),
        (8.16, 0.33, "46%", "L=150"),
        (8.84, 0.32, "44%", "L=400"),
    ]:
        ax.add_patch(Rectangle((bx - 0.22, 1.84), 0.44, bh, facecolor=PALETTE["teal"], alpha=0.86, edgecolor="none", zorder=5))
        ax.text(bx, 1.84 + bh / 2.0, bpct, ha="center", va="center", fontsize=7.3, color="#FFFFFF", zorder=6)
        ax.text(bx, 1.72, blbl, ha="center", va="center", fontsize=7.2, color=PALETTE["muted"], zorder=6)

    # Bottom row inside Bottom Panel: Compact ① → ② → ③ MGRD Closed Loop (widened ③->② corridor: y=1.22..1.62!)
    draw_box(ax, 0.36, 0.32, 2.52, 0.90,
             "① 冷启动 SFT\nQwen2-Audio + 32B\n学会引用声学证据",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.45, rounding=0.07, zorder=4)
    draw_box(ax, 3.24, 0.32, 2.90, 0.90,
             "② 声学锚定筛选\n双门控：答案对 + 含声学\n剔除纯文本捷径样本",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.45, rounding=0.07, zorder=4)
    draw_box(ax, 6.50, 0.32, 2.76, 0.90,
             "③ 迭代 SFT + GRPO\n$R=r_{\\mathrm{acc}}+\\lambda r_{\\mathrm{acoust}}+r_{\\mathrm{fmt}}$\n防长链坍塌",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.45, rounding=0.07, zorder=4)

    draw_arrow(ax, (2.91, 0.77), (3.21, 0.77), color=PALETTE["teal"], lw=1.55)
    draw_arrow(ax, (6.17, 0.77), (6.47, 0.77), color=PALETTE["teal"], lw=1.55)
    # Clean feedback rail in the widened y=1.22..1.62 corridor from ③ -> ② (clear visible shaft + arrowhead!)
    ax.plot([7.88, 7.88, 4.69], [1.24, 1.48, 1.48], color=PALETTE["ochre"], lw=1.45, ls="--", zorder=5)
    draw_arrow(ax, (4.69, 1.48), (4.69, 1.25), color=PALETTE["ochre"], lw=1.45, ls="--", head_length=4.4, head_width=2.8, zorder=6)
    draw_box(ax, 6.42, 2.52, 2.84, 0.38, "外层迭代 M 轮自蒸馏 (ATT 强化)",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.45, text_color=PALETTE["ochre"], rounding=0.06, zorder=5)

    # Right Visual-Proof Panel: Inverted vs Positive Scaling Mini-Plot
    draw_header_card(
        ax, 9.72, 0.22, 3.68, 5.24,
        "测试期思考预算缩放对比",
        ec=PALETTE["slate"], fc=PALETTE["bg"], header_h=0.42, title_fs=8.2, rounding=0.12,
    )

    px0, px1, py0, py1 = 10.56, 13.20, 2.22, 4.66
    ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.9, zorder=3))
    for acc_v, albl in [(55, "55%"), (75, "75%"), (95, "95%")]:
        gy = py0 + (acc_v - 50.0) / 55.0 * (py1 - py0)
        ax.plot([px0, px1], [gy, gy], color="#E8E4DC", lw=0.75, ls=":", zorder=4)
        ax.text(px0 - 0.06, gy, albl, ha="right", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)
    ax.text(9.96, (py0 + py1) / 2.0, "Big-Bench Audio", ha="center", va="center",
            fontsize=7.6, color=PALETTE["ink"], rotation=90, zorder=5)
    ax.text((px0 + px1) / 2.0, py0 - 0.24, "思考预算 (<think>) →",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)

    ts = np.linspace(0.05, 0.94, 40)
    xs_p = px0 + ts * (px1 - px0)
    att_acc = 77.0 + 21.7 * (1.0 - np.exp(-3.0 * ts)) / (1.0 - np.exp(-3.0))
    ys_att = py0 + (att_acc - 50.0) / 55.0 * (py1 - py0)
    ax.plot(xs_p, ys_att, color=PALETTE["teal"], lw=2.3, zorder=6)
    ax.scatter([xs_p[-1]], [ys_att[-1]], color=PALETTE["teal"], s=30, zorder=7)
    ax.text(xs_p[-1] - 0.05, ys_att[-1] - 0.24, "ATT / MGRD\n98.7% (正缩放)",
            ha="right", va="top", fontsize=7.5, color=PALETTE["teal"], zorder=7)

    stt_acc = 72.0 - 12.9 * (ts ** 1.15)
    ys_stt = py0 + (stt_acc - 50.0) / 55.0 * (py1 - py0)
    ax.plot(xs_p, ys_stt, color=PALETTE["rust"], lw=2.1, ls="--", zorder=6)
    ax.scatter([xs_p[-1]], [ys_stt[-1]], color=PALETTE["rust"], s=28, zorder=7)
    ax.text(xs_p[-1] - 0.05, 3.24, "STT 倒置缩放\n59.1% (越想越错)",
            ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=7)

    draw_box(
        ax, 9.90, 0.38, 3.32, 1.42,
        "Step-Audio-R1 实证：\n"
        "• 五项均分 68.3% → 83.6%\n"
        "• Big-Bench Audio 98.7%",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.6, ha="left", pad_x=0.14, zorder=4,
    )

    draw_arrow(ax, (9.45, 4.26), (9.69, 4.26), color=PALETTE["rust"], lw=1.6, ls="--")
    draw_arrow(ax, (9.45, 1.48), (9.69, 1.48), color=PALETTE["teal"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig111_concept_inverted_scaling_mgrd.png")


def make_fig112_concept_audio_sae_patching() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.5),
        (0, 13.6),
        (0, 5.5),
        "音频大模型机理可解释性闭环：① 逐层探测 → ② 激活因果修补 → ③ AudioSAE 单义干预（式 7-17/7-18）",
    )

    # Panel ①: Layer-wise Probing & Depth Curves
    draw_header_card(ax, 0.20, 0.22, 4.14, 4.94, "① 逐层探测与 Logit Lens",
                     ec=PALETTE["blue"], fc=TINTS["blue"], title_fs=8.2, rounding=0.12)

    layers_info = [
        (3.66, "深层 ℓ=9–12\n语义 / 情感", TINTS["plum"], PALETTE["plum"]),
        (2.70, "中层 ℓ=5–8\n音素 / 韵律", TINTS["teal"], PALETTE["teal"]),
        (1.74, "浅层 ℓ=1–4\n频谱 / 基频", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for ly, ltxt, lfc, lec in layers_info:
        draw_box(ax, 0.36, ly, 1.92, 0.68, ltxt, fc=lfc, ec=lec, lw=0.95, fontsize=7.6, rounding=0.06, zorder=4)
    draw_arrow(ax, (1.32, 2.45), (1.32, 2.67), color=PALETTE["ink"], lw=1.3, head_length=4.2, head_width=2.6)
    draw_arrow(ax, (1.32, 3.41), (1.32, 3.63), color=PALETTE["ink"], lw=1.3, head_length=4.2, head_width=2.6)

    draw_box(ax, 2.44, 1.74, 1.74, 2.60, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(3.31, 4.18, "探针准确率", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=5)
    ys_l = np.linspace(2.08, 3.98, 50)
    u_l = (ys_l - 2.08) / 1.90
    ax.plot(2.58 + 1.38 * np.exp(-((u_l - 0.16) / 0.26) ** 2), ys_l, color=PALETTE["ochre"], lw=1.7, zorder=5)
    ax.plot(2.58 + 1.38 * np.exp(-((u_l - 0.52) / 0.26) ** 2), ys_l, color=PALETTE["teal"], lw=1.7, zorder=5)
    ax.plot(2.58 + 1.38 * np.exp(-((u_l - 0.88) / 0.28) ** 2), ys_l, color=PALETTE["plum"], lw=1.7, zorder=5)
    ax.plot([2.58, 4.04], [2.08, 2.08], color=PALETTE["line"], lw=0.85, zorder=4)
    ax.plot([2.58, 2.58], [2.08, 3.98], color=PALETTE["line"], lw=0.85, zorder=4)
    ax.text(3.31, 1.90, "探针分数 →", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    draw_box(
        ax, 0.36, 0.38, 3.82, 1.18,
        "• 定位各声学属性富集深度\n• Whisper LoRA 情感微调呈现\n  “浅层不变、深层特化”规律",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, ha="left", pad_x=0.14, zorder=4,
    )

    # Panel ②: Activation Patching / Causal Mediation
    draw_header_card(ax, 4.73, 0.22, 4.14, 4.94, "② 激活因果修补 (Patching)",
                     ec=PALETTE["ochre"], fc=TINTS["ochre"], title_fs=8.2, rounding=0.12)

    draw_box(ax, 4.90, 2.74, 3.80, 1.66, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.07, zorder=4)
    draw_box(ax, 5.02, 3.76, 1.00, 0.48, "洁净\nClean", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 6.32, 3.76, 0.96, 0.48, "$x_{\\mathrm{clean}}^{(\\ell)}$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.8, rounding=0.05, zorder=5)
    draw_box(ax, 7.58, 3.76, 1.00, 0.48, "正确\n输出", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_arrow(ax, (6.04, 4.00), (6.29, 4.00), color=PALETTE["teal"], lw=1.25, head_length=4.0, head_width=2.5)
    draw_arrow(ax, (7.30, 4.00), (7.55, 4.00), color=PALETTE["teal"], lw=1.25, head_length=4.0, head_width=2.5)

    draw_box(ax, 5.02, 2.88, 1.00, 0.48, "扰动\nCorrupt", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
    draw_box(ax, 6.32, 2.88, 0.96, 0.48, "$x_{\\mathrm{corr}}^{(\\ell)}$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.8, rounding=0.05, zorder=5)
    draw_box(ax, 7.58, 2.88, 1.00, 0.48, "修补\n输出", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.5, rounding=0.05, zorder=5)
    draw_arrow(ax, (6.04, 3.12), (6.29, 3.12), color=PALETTE["rust"], lw=1.25, head_length=4.0, head_width=2.5)
    draw_arrow(ax, (7.30, 3.12), (7.55, 3.12), color=PALETTE["ochre"], lw=1.3, head_length=4.0, head_width=2.5)

    draw_arrow(ax, (6.80, 3.73), (6.80, 3.39), color=PALETTE["rust"], lw=1.8, head_length=4.8, head_width=3.0, zorder=6)
    ax.text(7.24, 3.56, "覆写层 ℓ", ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=6)

    draw_box(
        ax, 4.90, 1.78, 3.80, 0.78,
        "ΔLogit = Logit(patch) − Logit(corr)\n验证真正决策层（区分相关 vs 因果）",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.9, fontsize=7.5, zorder=4,
    )
    draw_box(
        ax, 4.90, 0.38, 3.80, 1.22,
        "• 区分“探针高相关”与“真实因果路由”\n• 幻觉常源自文本先验劫持语义投影\n• 支持免训练注意力导向向量",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, ha="left", pad_x=0.14, zorder=4,
    )

    # Panel ③: AudioSAE Reconstruction (Eq. 7-17) & Steering (Eq. 7-18, γ = 1 - α)
    draw_header_card(ax, 9.26, 0.22, 4.14, 4.94, "③ AudioSAE 拆解与单义干预",
                     ec=PALETTE["teal"], fc=TINTS["teal"], title_fs=8.2, rounding=0.12)

    draw_box(ax, 9.42, 2.74, 3.82, 1.66, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07, zorder=4)
    ax.text(11.33, 4.24, "z = ReLU(W_enc(x − b_d) + b_e)",
            ha="center", va="center", fontsize=7.5, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 9.52, 3.04, 0.68, 0.90, "多义\n$x$\n$R^d$",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)

    sae_x, cell_h, sae_y0 = 10.46, 0.14, 2.88
    lit_map = {
        6: (PALETTE["blue"], "$z_{104}$ 笑声"),
        4: (PALETTE["ochre"], "$z_{892}$ 耳语"),
        1: (PALETTE["rust"], "$z_{j^*}$ 幻觉×"),
    }
    for ci in range(7):
        cy = sae_y0 + ci * (cell_h + 0.02)
        if ci in lit_map:
            col, flbl = lit_map[ci]
            ax.add_patch(Rectangle((sae_x, cy), 0.28, cell_h, facecolor=col, edgecolor=col, lw=0.6, zorder=5))
            ax.text(sae_x + 0.34, cy + cell_h / 2.0, flbl, ha="left", va="center", fontsize=7.5, color=col, zorder=6)
        else:
            ax.add_patch(Rectangle((sae_x, cy), 0.28, cell_h, facecolor="#EFECE6", edgecolor=PALETTE["line"], lw=0.5, zorder=5))

    draw_box(ax, 12.34, 3.00, 0.78, 0.96, "重建\n$\\hat{x}$\n$W_d z$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.5, linespacing=1.35, rounding=0.05, zorder=5)
    draw_arrow(ax, (10.22, 3.49), (10.44, 3.49), color=PALETTE["plum"], lw=1.25, head_length=3.8, head_width=2.4)
    draw_arrow(ax, (12.06, 3.49), (12.31, 3.49), color=PALETTE["teal"], lw=1.25, head_length=3.8, head_width=2.4)

    draw_box(
        ax, 9.42, 1.74, 3.82, 0.84,
        "式 (7-18) 残差保留干预 (γ = 1 − α)：\n"
        "$\\tilde{x} = x - \\gamma\\, z_{j^*} W_{\\mathrm{dec},:,j^*}$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.6, zorder=4,
    )
    draw_box(
        ax, 9.42, 0.38, 3.82, 1.22,
        "• α=-0.15 (γ=1.15) 抵消 L1 收缩残余\n• Whisper 非人声幻觉降 ~70%–95%\n• SARSteer 正交消融保安全子空间",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.6, ha="left", pad_x=0.14, zorder=4,
    )

    # Inter-panel progression arrows ① → ② → ③
    draw_arrow(ax, (4.38, 2.70), (4.69, 2.70), color=PALETTE["ink"], lw=1.65)
    draw_arrow(ax, (8.91, 2.70), (9.22, 2.70), color=PALETTE["ink"], lw=1.65)

    return save_concept_png(fig, FIG_DIR / "fig112_concept_audio_sae_patching.png")


# ---------------------------------------------------------------------------
# Chapter 8 Concept Diagrams: fig113 .. fig115
# ---------------------------------------------------------------------------

def make_fig113_concept_adaln_zero_dit() -> Path:
    fig, ax = setup_canvas(
        (14.0, 5.8),
        (0, 14.0),
        (0, 5.8),
        "音频流匹配 DiT 严格左→右数据流：AdaLN-Zero 显式调制连线 + 块外 Dual-CFG 与 REPA",
    )

    # Left Column: ① Inputs (strictly aligned left-to-right into DiT)
    draw_box(
        ax, 0.16, 3.92, 1.82, 1.38,
        "① 流时间 $\\tau \\in [0,1]$\n+ 时长嵌入\nSiLU + 零初始 MLP\n→ $(\\gamma, \\beta, \\alpha)\\times 2$",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.35, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.16, 2.18, 1.82, 1.36,
        "音频潜态 $X = z_\\tau$\n$[B, T, D]$ (25 Hz)\nDAC-VAE + RoPE",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.35, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.16, 0.42, 1.82, 1.38,
        "多模态条件 $c$\n文本 T5 / CLAP\n视频 SigLIP2",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.4, rounding=0.09, zorder=4,
    )

    # Center Card: ② AdaLN-Zero DiT Core Block (STRICTLY LEFT-TO-RIGHT + Residual Skip on Cross-Attn!)
    draw_header_card(
        ax, 2.24, 0.30, 8.12, 5.10,
        "② AdaLN-Zero DiT 块（重复 L 层 · 严格左→右流 · 初始 $\\alpha_1=\\alpha_2=0$ 恒等直通）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.0, rounding=0.14,
    )

    # Top Ochre Modulation Bus carrying (γ, β, α) explicitly into Attn & FFN!
    bus_y = 4.46
    ax.plot([2.00, 9.53], [bus_y, bus_y], color=PALETTE["ochre"], lw=1.8, zorder=4)
    ax.text(5.86, 4.66, "AdaLN-Zero 六参数调制总线：尺度 $\\gamma$ · 平移 $\\beta$ · 残差门控 $\\alpha$",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], zorder=5)

    # Explicit downward modulation wires into Block 1 (Attn) and Block 3 (FFN)
    # Wire -> Mod1 (γ₁, β₁)
    draw_arrow(ax, (3.01, bus_y), (3.01, 3.36), color=PALETTE["ochre"], lw=1.45, head_length=4.5, head_width=2.8, zorder=5)
    ax.text(3.01, 3.94, "$\\gamma_1, \\beta_1$", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.7), zorder=6)
    # Wire -> Gate1 (α₁)
    draw_arrow(ax, (4.83, bus_y), (4.83, 3.24), color=PALETTE["ochre"], lw=1.45, head_length=4.5, head_width=2.8, zorder=5)
    ax.text(4.83, 3.94, "$\\alpha_1$", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.7), zorder=6)
    # Wire -> Mod2 (γ₂, β₂)
    draw_arrow(ax, (7.79, bus_y), (7.79, 3.36), color=PALETTE["ochre"], lw=1.45, head_length=4.5, head_width=2.8, zorder=5)
    ax.text(7.79, 3.94, "$\\gamma_2, \\beta_2$", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.7), zorder=6)
    # Wire -> Gate2 (α₂)
    draw_arrow(ax, (9.53, bus_y), (9.53, 3.24), color=PALETTE["ochre"], lw=1.45, head_length=4.5, head_width=2.8, zorder=5)
    ax.text(9.53, 3.94, "$\\alpha_2$", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.7), zorder=6)

    # Main Left-to-Right Highway (y_mid = 2.86) with clear visible shafts on EVERY arrow!
    ym = 2.86
    # Sub-block 1: LN -> (1+γ₁)⊙·+β₁ -> Self-Attn -> ×α₁ -> ⊕
    draw_box(ax, 2.44, 2.40, 1.14, 0.92, "LN(X)\n×(1+γ₁)+β₁",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, fontsize=7.2, rounding=0.07, zorder=4)
    draw_box(ax, 3.78, 2.46, 0.66, 0.80, "Self-\nAttn",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.3, rounding=0.07, zorder=4)
    draw_box(ax, 4.64, 2.52, 0.38, 0.68, "×α₁",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.3, rounding=0.06, zorder=4)
    ax.add_patch(Circle((5.36, ym), 0.14, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=1.2, zorder=5))
    ax.text(5.36, ym, "+", ha="center", va="center", fontsize=9.8, color=PALETTE["slate"], zorder=6)

    # Sub-block 2: Zero-init Cross-Attn(c) + explicit residual skip + ⊕ (ensures exact identity ∂Z/∂X = I!)
    draw_box(ax, 5.74, 2.42, 0.76, 0.88, "Cross\nAttn\n(零初值)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.0, linespacing=1.18, rounding=0.07, zorder=4)
    ax.add_patch(Circle((6.84, ym), 0.14, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=1.2, zorder=5))
    ax.text(6.84, ym, "+", ha="center", va="center", fontsize=9.8, color=PALETTE["slate"], zorder=6)

    # Sub-block 3: LN -> (1+γ₂)⊙·+β₂ -> FFN -> ×α₂ -> ⊕
    draw_box(ax, 7.22, 2.40, 1.14, 0.92, "LN(Y)\n×(1+γ₂)+β₂",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, fontsize=7.2, rounding=0.07, zorder=4)
    draw_box(ax, 8.56, 2.46, 0.58, 0.80, "FFN",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.4, rounding=0.07, zorder=4)
    draw_box(ax, 9.34, 2.52, 0.38, 0.68, "×α₂",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.3, rounding=0.06, zorder=4)
    ax.add_patch(Circle((10.06, ym), 0.14, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=1.2, zorder=5))
    ax.text(10.06, ym, "+", ha="center", va="center", fontsize=9.8, color=PALETTE["slate"], zorder=6)

    # Highway arrows left -> right (every gap >= 0.18 with crisp visible shaft!)
    draw_arrow(ax, (2.00, ym), (2.41, ym), color=PALETTE["teal"], lw=1.65)
    draw_arrow(ax, (3.60, ym), (3.76, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (4.46, ym), (4.62, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (5.04, ym), (5.20, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (5.52, ym), (5.72, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (6.52, ym), (6.68, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (7.00, ym), (7.20, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (8.38, ym), (8.54, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (9.16, ym), (9.32, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)
    draw_arrow(ax, (9.74, ym), (9.90, ym), color=PALETTE["ink"], lw=1.2, head_length=3.6, head_width=2.2)

    # Residual bypass rail #1 (Self-Attn) cleanly below highway (y=1.96)
    ax.plot([2.34, 2.34, 5.36], [ym, 1.96, 1.96], color=PALETTE["slate"], lw=1.15, ls=":", zorder=3)
    draw_arrow(ax, (5.36, 1.96), (5.36, 2.70), color=PALETTE["slate"], lw=1.15, ls=":", head_length=4.0, head_width=2.5, zorder=4)
    ax.text(3.85, 1.80, "残差直通 X", ha="center", va="center", fontsize=7.4, color=PALETTE["slate"], zorder=5)

    # Residual bypass rail #2 (Cross-Attn) cleanly ABOVE highway (y=3.58) — zero crossing with K/V=c wire below!
    ax.plot([5.60, 5.60, 6.84], [ym, 3.58, 3.58], color=PALETTE["slate"], lw=1.15, ls=":", zorder=3)
    draw_arrow(ax, (6.84, 3.58), (6.84, 3.02), color=PALETTE["slate"], lw=1.15, ls=":", head_length=4.0, head_width=2.5, zorder=4)
    ax.text(6.22, 3.74, "残差直通", ha="center", va="center", fontsize=7.2, color=PALETTE["slate"], zorder=5)

    # Residual bypass rail #3 (FFN) cleanly below highway (y=1.96)
    ax.plot([7.09, 7.09, 10.06], [ym, 1.96, 1.96], color=PALETTE["slate"], lw=1.15, ls=":", zorder=3)
    draw_arrow(ax, (10.06, 1.96), (10.06, 2.70), color=PALETTE["slate"], lw=1.15, ls=":", head_length=4.0, head_width=2.5, zorder=4)
    ax.text(8.58, 1.80, "残差直通 Y", ha="center", va="center", fontsize=7.4, color=PALETTE["slate"], zorder=5)

    # Condition c wire -> Cross-Attn from bottom (zero crossings!)
    ax.plot([2.00, 6.12], [1.12, 1.12], color=PALETTE["blue"], lw=1.45, zorder=4)
    draw_arrow(ax, (6.12, 1.12), (6.12, 2.39), color=PALETTE["blue"], lw=1.45, head_length=4.5, head_width=2.8, zorder=5)
    ax.text(6.12, 1.54, "K/V = c", ha="center", va="center", fontsize=7.4, color=PALETTE["blue"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor=PALETTE["blue"], lw=0.7), zorder=6)

    # Zero-Init Identity Valve Callout at bottom of DiT card
    draw_box(
        ax, 2.44, 0.46, 7.72, 0.50,
        "零初始化门控 ($\\alpha_1=\\alpha_2=0$，Cross-Attn 零初值)：初始精确恒等直通 ($\\partial Z/\\partial X = I$)，保障深层稳定启动",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.35, text_color=PALETTE["ink"], rounding=0.07, zorder=4,
    )

    # Right Column (OUTSIDE DiT Block!): ③ Inference Dual-CFG + OT-CFM & Training REPA
    draw_header_card(
        ax, 10.78, 2.66, 3.06, 2.74,
        "③ 块外推理：Dual-CFG + ODE",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.42, title_fs=7.9, rounding=0.11,
    )
    draw_box(
        ax, 10.92, 4.10, 2.78, 0.72,
        "块外速度场组合（非 DiT 内部层）：\n"
        "$v_{\\mathrm{cfg}}=v_{00}+w_v\\Delta v_v+w_t\\Delta v_t$",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.35, rounding=0.06, zorder=4,
    )
    draw_box(ax, 10.92, 3.38, 0.54, 0.50, "$z_0$", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, fontsize=7.7, rounding=0.05, zorder=4)
    draw_arrow(ax, (11.49, 3.63), (12.22, 3.63), color=PALETTE["teal"], lw=1.6, head_length=4.5, head_width=2.8)
    ax.text(11.86, 3.84, "ODE 16步", ha="center", va="center", fontsize=7.3, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 12.25, 3.38, 0.54, 0.50, "$z_1$", fc="#C8EAE2", ec=PALETTE["teal"], lw=0.9, fontsize=7.7, rounding=0.05, zorder=4)
    draw_arrow(ax, (12.82, 3.63), (13.06, 3.63), color=PALETTE["blue"], lw=1.35, head_length=4.0, head_width=2.5)
    draw_box(ax, 13.09, 3.38, 0.60, 0.50, "VAE\n波形", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.4, rounding=0.05, zorder=4)
    ax.text(12.31, 2.96, "$\\mathcal{L}_{\\mathrm{CFM}} = \\mathbb{E}\\|v_\\theta - (z_1 - z_0)\\|^2$", ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], zorder=5)

    # Right Bottom: Training-only REPA outside block
    draw_header_card(
        ax, 10.78, 0.30, 3.06, 2.12,
        "块外训练：REPA 语义对齐",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.40, title_fs=7.9, rounding=0.11, ls="--",
    )
    draw_box(
        ax, 10.92, 1.38, 2.78, 0.52,
        "$\\max\\cos(\\mathrm{MLP}(h^{(\\ell^*)}), h_{\\mathrm{teacher}})$",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9, fontsize=7.4, rounding=0.06, zorder=4,
    )
    draw_box(
        ax, 10.92, 0.44, 2.78, 0.80,
        "• 音乐教师：MERT / m-HuBERT\n• 音效教师：ATST (提速 5–10×)",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.35, ha="left", pad_x=0.10, zorder=4,
    )

    # Smooth orthogonal output routing from DiT to right outside-block panels
    ax.plot([10.22, 10.52, 10.52], [ym, ym, 3.84], color=PALETTE["teal"], lw=1.7, zorder=5)
    draw_arrow(ax, (10.52, 3.84), (10.76, 3.84), color=PALETTE["teal"], lw=1.7, head_length=4.5, head_width=2.8, zorder=6)
    draw_arrow(ax, (10.38, 1.48), (10.76, 1.48), color=PALETTE["rust"], lw=1.55, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig113_concept_adaln_zero_dit.png")


def make_fig114_concept_joint_av_ltx2() -> Path:
    fig, ax = setup_canvas(
        (13.8, 5.7),
        (0, 13.8),
        (0, 5.7),
        "原生联合音视频生成 (JAVG)：① 异构潜态 → ② 双塔锁相 DiT (ITU-R BT.1359) → ③ 离线 / 流式解码",
    )

    # Left Column: ① Prompt + Concrete 2-second Video & Audio Latent Tensors
    draw_box(
        ax, 0.20, 3.88, 2.46, 1.24,
        "① 文本剧本与提示\n台词 · 动作 · 环境音\n→ LLM / T5 编码",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.2, fontsize=7.6, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 2.16, 2.46, 1.34,
        "视频潜态 (2 s · 24 fps)\n[6×16×28] ≈ 2.7k 潜态块\n(8× 时域压缩, 48 帧→6 步)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.35, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.20, 0.44, 2.46, 1.34,
        "音频潜态 (2 s · 25 Hz)\n[50, 128] = 50 帧\n(1D Stereo Audio VAE)",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.6, rounding=0.09, zorder=4,
    )

    # Center: ② Twin-Stream Bidirectional Joint AV DiT
    draw_header_card(
        ax, 3.04, 0.30, 5.96, 4.96,
        "② 同步联合 DiT 主干（模态隔离 QKV / AdaLN 防视觉淹没音频）",
        ec=PALETTE["plum"], fc=PALETTE["bg"], header_h=0.44, title_fs=8.0, rounding=0.14,
    )

    # Video Stream Tower (Top)
    draw_box(ax, 3.22, 3.44, 5.60, 1.20, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, rounding=0.09, zorder=3)
    ax.text(6.02, 4.44, "视频 DiT 支路（3D 缩放 RoPE · 独立 QKV）", ha="center", va="center", fontsize=7.8, color=PALETTE["blue"], zorder=5)
    draw_box(ax, 3.38, 3.58, 2.48, 0.64, "视频块 V₁…V_K\n24 fps 唇动与碰撞",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_box(ax, 6.14, 3.58, 2.50, 0.64, "V ← A 跨模态注意\n声学瞬态约束口型",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)

    # Middle Sync Bridge with UNIFIED ITU-R BT.1359 Signed Scale [-125 ms lag, +45 ms lead]!
    draw_box(ax, 3.22, 1.92, 5.60, 1.24, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, rounding=0.09, zorder=4)
    ax.text(6.02, 2.96, "双向交叉注意力 + 物理时钟 Scaled-RoPE（ITU-R BT.1359 统一符号）",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    # Signed axis bar: [-180 .. +100] mapped to [3.50 .. 8.54] -> zero at x=6.74
    ax.plot([3.50, 8.54], [2.46, 2.46], color=PALETTE["slate"], lw=1.2, zorder=4)
    # Asymmetric green tolerance bar [-125 ms .. +45 ms]: width left=2.25, right=0.81
    ax.add_patch(Rectangle((4.49, 2.30), 3.06, 0.32, facecolor="#C8EAE2", edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.plot([6.74, 6.74], [2.24, 2.68], color=PALETTE["teal"], lw=1.4, zorder=6)
    ax.text(6.74, 2.46, "0", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"],
            bbox=dict(boxstyle="circle,pad=0.06", facecolor="#FFFFFF", edgecolor="none"), zorder=7)
    ax.text(4.56, 2.08, "负值 = 声滞后 [-125 ms]", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)
    ax.text(8.56, 2.08, "正值 = 声超前 [+45 ms]", ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=6)

    # Bidirectional vertical arrows
    draw_arrow(ax, (4.62, 3.41), (4.62, 3.19), color=PALETTE["ochre"], lw=1.55, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (7.42, 3.19), (7.42, 3.41), color=PALETTE["ochre"], lw=1.55, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (4.62, 1.69), (4.62, 1.89), color=PALETTE["ochre"], lw=1.55, head_length=4.5, head_width=2.8)
    draw_arrow(ax, (7.42, 1.89), (7.42, 1.69), color=PALETTE["ochre"], lw=1.55, head_length=4.5, head_width=2.8)

    # Audio Stream Tower (Bottom)
    draw_box(ax, 3.22, 0.44, 5.60, 1.22, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, rounding=0.09, zorder=3)
    ax.text(6.02, 1.46, "音频 DiT 支路（1D 物理时钟 RoPE · 独立 QKV）", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 3.38, 0.58, 2.48, 0.64, "音频块 A₁…A_K\n25 Hz 对白与拟音",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)
    draw_box(ax, 6.14, 0.58, 2.50, 0.64, "A ← V 跨模态注意\n画面碰撞驱动发声",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.5, rounding=0.06, zorder=4)

    # Left -> Center arrows
    draw_arrow(ax, (2.69, 4.46), (3.01, 4.30), color=PALETTE["slate"], lw=1.5)
    draw_arrow(ax, (2.69, 2.83), (3.19, 3.92), color=PALETTE["blue"], lw=1.55)
    draw_arrow(ax, (2.69, 1.11), (3.19, 1.05), color=PALETTE["teal"], lw=1.55)

    # Right Top: ③a Offline High-Res Decoding + 4x4 Full Bidirectional Grid
    draw_header_card(
        ax, 9.38, 2.84, 4.22, 2.42,
        "③ 离线高质量解码 (LTX-2 / Ovi)",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.40, title_fs=7.9, rounding=0.11,
    )
    ax.text(
        9.52, 3.84,
        "• 两阶段超分 + FP8 量化\n"
        "• 24 fps 视频 + 48 kHz 音轨\n"
        "• 局限：全双向须整段完成",
        ha="left", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.45, zorder=5,
    )
    gx, gy, gs = 12.56, 3.52, 0.20
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((gx + c * gs, gy + (3 - r) * gs), gs - 0.015, gs - 0.015,
                                   facecolor="#5D92C5", edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(gx + 2 * gs, gy - 0.22, "全双向", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=5)

    # Right Bottom: ③b Streaming OmniForcing + 4x4 Block-Causal + Sink Grid
    draw_header_card(
        ax, 9.38, 0.30, 4.22, 2.34,
        "流式蒸馏 (OmniForcing)",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.40, title_fs=7.9, rounding=0.11, ls="--",
    )
    ax.text(
        9.52, 1.26,
        "• 块因果 + Audio Sink Token\n"
        "• 恒等 RoPE 不引入位置偏差\n"
        "• 单卡 25 FPS，首块 ≈ 0.7 s",
        ha="left", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.45, zorder=5,
    )
    gx2, gy2 = 12.56, 0.94
    for r in range(4):
        for c in range(4):
            mcol = PALETTE["ochre"] if c == 0 else (PALETTE["rust"] if c <= r else "#ECEAE4")
            ax.add_patch(Rectangle((gx2 + c * gs, gy2 + (3 - r) * gs), gs - 0.015, gs - 0.015,
                                   facecolor=mcol, edgecolor="#FFFFFF", lw=0.5, zorder=5))
    ax.text(gx2 + 2 * gs, gy2 - 0.22, "块因果+Sink", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=5)

    draw_arrow(ax, (9.03, 3.88), (9.35, 3.88), color=PALETTE["blue"], lw=1.65)
    draw_arrow(ax, (9.03, 1.48), (9.35, 1.48), color=PALETTE["rust"], lw=1.6, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig114_concept_joint_av_ltx2.png")


def make_fig115_concept_sam_audio_dual_stem() -> Path:
    fig, ax = setup_canvas(
        (13.8, 5.7),
        (0, 13.8),
        (0, 5.7),
        "Meta SAM Audio 三模态统一分离架构：① 多模态输入编码 → ② 双轨流匹配 DiT → ③ 双轨解码与重排",
    )

    # Stage ① Left Column: Inputs cleanly organized (ZERO jumped numbering!)
    draw_header_card(
        ax, 0.20, 0.28, 2.74, 5.02,
        "① 混音与三模态提示",
        ec=PALETTE["slate"], fc=PALETTE["bg"], header_h=0.42, title_fs=8.2, rounding=0.12,
    )
    draw_box(
        ax, 0.34, 3.84, 2.46, 0.88,
        "混音输入 (48 kHz)\nDAC-VAE → $z_{\\mathrm{mix}}$ $[T, 128]$",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, fontsize=7.45, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 0.34, 2.80, 2.46, 0.88,
        "视觉掩码 (Visual)\nSAM 2 → PE → $c_{\\mathrm{vis}}$ (25 Hz)",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.3, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 0.34, 1.76, 2.46, 0.88,
        "时间跨度 (Span)\n[+ / <sil>] → $c_{\\mathrm{span}}$",
        fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=7.45, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 0.34, 0.46, 2.46, 1.06,
        "文本描述 (Text)\n“扣出敲键盘声”\n→ T5 (Cross-Attn)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.5, rounding=0.07, zorder=4,
    )

    # Clean non-crossing collector bus for top 3 (25 Hz channel-concat) + planar L-route for bottom Text
    bus_l = 3.12
    ax.plot([2.82, bus_l], [4.28, 4.28], color=PALETTE["slate"], lw=1.45, zorder=4)
    ax.plot([2.82, bus_l], [3.24, 3.24], color=PALETTE["ochre"], lw=1.45, zorder=4)
    ax.plot([2.82, bus_l], [2.20, 2.20], color=PALETTE["plum"], lw=1.45, zorder=4)
    ax.plot([bus_l, bus_l], [2.20, 4.28], color=PALETTE["teal"], lw=1.55, zorder=4)
    draw_arrow(ax, (bus_l, 3.92), (3.58, 3.92), color=PALETTE["teal"], lw=1.65)

    ax.plot([2.82, 3.24, 3.24], [0.99, 0.99, 2.22], color=PALETTE["blue"], lw=1.5, zorder=4)
    draw_arrow(ax, (3.24, 2.22), (3.58, 2.22), color=PALETTE["blue"], lw=1.65)

    # Stage ② Center Column: SAM Audio Dual-Stem Flow-Matching DiT
    draw_header_card(
        ax, 3.44, 0.28, 5.26, 5.02,
        "② 双轨流匹配 DiT（500M / 1B / 3B）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.42, title_fs=8.2, rounding=0.14,
    )

    # 25 Hz Channel Concatenation Strip
    draw_box(ax, 3.60, 3.24, 4.94, 1.44, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.08, zorder=4)
    ax.text(6.07, 4.48, "通道维拼接（25 Hz 严格帧对齐）：", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=5)
    ch_blocks = [
        (3.74, 1.54, "$x_\\tau$ (256d)", TINTS["teal"], PALETTE["teal"]),
        (5.32, 1.24, "$z_{\\mathrm{mix}}$ (128d)", TINTS["slate"], PALETTE["slate"]),
        (6.60, 0.86, "$c_{\\mathrm{vis}}$", TINTS["ochre"], PALETTE["ochre"]),
        (7.50, 0.88, "$c_{\\mathrm{span}}$", TINTS["plum"], PALETTE["plum"]),
    ]
    for bx, bw, btxt, bfc, bec in ch_blocks:
        ax.add_patch(Rectangle((bx, 3.78), bw, 0.48, facecolor=bfc, edgecolor=bec, lw=0.9, zorder=5))
        ax.text(bx + bw / 2.0, 4.02, btxt, ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=6)
    ax.text(6.07, 3.48, "联合目标：$x_1 = [z_{\\mathrm{tgt}}(128) \\;\\Vert\\; z_{\\mathrm{res}}(128)]$",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (6.07, 3.21), (6.07, 2.94), color=PALETTE["teal"], lw=1.55, head_length=4.8, head_width=3.0)

    # DiT Evolution Box (3 concise lines!)
    draw_box(
        ax, 3.60, 1.66, 4.94, 1.24,
        "12 / 16 / 22 层 DiT（16 步 Midpoint ODE，无 CFG，32 NFE）\n"
        "• T5 文本经每层 Cross-Attention 注入\n"
        "• 训练期早中层挂接 AED 辅助对齐损失",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.6, ha="left", pad_x=0.14, rounding=0.08, zorder=4,
    )

    # Conservation Law Box (2 crisp lines!)
    draw_box(
        ax, 3.60, 0.46, 4.94, 1.00,
        "双轨联合能量守恒：$\\mathrm{Dec}(z_{\\mathrm{tgt}}) + \\mathrm{Dec}(z_{\\mathrm{res}}) \\approx x_{\\mathrm{mix}}$\n"
        "同时对“留下什么”与“剥离什么”负责，抑制串音与幻觉",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.55, ha="left", pad_x=0.14, rounding=0.08, zorder=4,
    )

    # Stage ③ Right Column: Dual 48 kHz Waveform Split + Best-of-k Reranking (widened vertical arrow gap!)
    draw_header_card(
        ax, 9.10, 3.10, 4.50, 2.20,
        "③ 通道切分 → 双路 48 kHz 波形解码",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.40, title_fs=8.0, rounding=0.11,
    )
    draw_box(ax, 9.26, 3.96, 0.80, 0.62, "$\\hat{x}_1$\n256d", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6, rounding=0.05, zorder=4)
    draw_arrow(ax, (10.09, 4.38), (10.50, 4.50), color=PALETTE["blue"], lw=1.4, head_length=4.2, head_width=2.6)
    draw_arrow(ax, (10.09, 4.14), (10.50, 3.94), color=PALETTE["teal"], lw=1.4, head_length=4.2, head_width=2.6)

    # Target Stem Box with crisp waveform motif
    draw_box(ax, 10.54, 4.28, 2.90, 0.46, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, rounding=0.05, zorder=4)
    draw_wave_segment(ax, 10.64, 11.46, 4.51, 0.13, PALETTE["blue"], cycles=7.0, lw=1.1, zorder=5)
    ax.text(11.56, 4.51, "目标轨：键盘声", ha="left", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=6)

    # Residual Stem Box with crisp waveform motif
    draw_box(ax, 10.54, 3.69, 2.90, 0.46, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, rounding=0.05, zorder=4)
    draw_wave_segment(ax, 10.64, 11.46, 3.92, 0.13, PALETTE["teal"], cycles=4.0, phase=1.0, lw=1.1, zorder=5)
    ax.text(11.56, 3.92, "残余轨：干净人声", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)

    ax.text(11.35, 3.36, "一键支持去噪、声源提取或定向移除", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    # Right Bottom: Best-of-k SAJ Reranking
    draw_header_card(
        ax, 9.10, 0.28, 4.50, 2.38,
        "测试期 Best-of-k 重排（默认 k=8）",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.40, title_fs=8.0, rounding=0.11,
    )
    cands = [
        (1.78, 1.68, "候选 #1", "#FFFFFF", PALETTE["slate"]),
        (1.34, 1.52, "候选 #2 ★", "#FCE6DF", PALETTE["rust"]),
        (0.90, 1.36, "候选 #k", "#FFFFFF", PALETTE["slate"]),
    ]
    for cy, ty, ctxt, cfc, cec in cands:
        draw_box(ax, 9.26, cy, 1.18, 0.35, ctxt, fc=cfc, ec=cec, lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
        draw_arrow(ax, (10.47, cy + 0.175), (10.84, ty), color=cec, lw=1.15, head_length=3.8, head_width=2.4)
    draw_box(
        ax, 10.88, 0.98, 1.38, 1.08,
        "无参考裁判\nSAJ 质量分\n+ CLAP",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.5, rounding=0.06, zorder=4,
    )
    draw_arrow(ax, (12.29, 1.52), (12.56, 1.52), color=PALETTE["rust"], lw=1.45, head_length=4.2, head_width=2.6)
    draw_box(
        ax, 12.60, 1.04, 0.84, 0.96,
        "Top-1\n最优\n双轨",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.5, text_color=PALETTE["teal"], rounding=0.06, zorder=4,
    )
    ax.text(11.35, 0.54, "测试期并行采样提升困难混叠分离上限", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    draw_arrow(ax, (8.73, 3.85), (9.07, 4.18), color=PALETTE["blue"], lw=1.65)
    draw_arrow(ax, (11.35, 3.07), (11.35, 2.69), color=PALETTE["rust"], lw=1.6, head_length=4.8, head_width=3.0)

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
