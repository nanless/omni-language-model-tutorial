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
        meta.add_text("GeneratorInputs", json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")))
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
    fontsize: float = 8.0,
    text_color: str = "#1C1E21",
    rounding: float = 0.08,
    ha: str = "center",
    va: str = "center",
    linestyle: str = "-",
    ls: str | None = None,
    zorder: int = 3,
    pad_x: float = 0.12,
    pad_y: float = 0.12,
    linespacing: float = 1.30,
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
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=fontsize, color=text_color, zorder=zorder + 1, linespacing=linespacing)
    return patch


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#4E5968",
    lw: float = 1.3,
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


def setup_canvas(figsize: tuple[float, float], xlim: tuple[float, float], ylim: tuple[float, float], title: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=11.0, color=PALETTE["ink"], pad=10)
    return fig, ax


# ---------------------------------------------------------------------------
# Chapter 9 Concept Diagrams: fig116 .. fig118
# ---------------------------------------------------------------------------

def make_fig116_concept_l0_l3_duplex_levels() -> Path:
    fig, ax = setup_canvas(
        (12.8, 7.0), (0, 12.8), (0, 7.0),
        "全双工 L0～L3 架构层级演进（控制面下沉）与五态交互状态机",
    )

    # Top half: L0 -> L3 Taxonomy with mini mechanism schematics
    draw_box(ax, 0.18, 3.36, 12.44, 3.46, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 6.60, "(a) 全双工 L0～L3 控制面归属与演进光谱（Lu et al., arXiv:2606.19453）",
            ha="center", va="center", fontsize=9.2, color=PALETTE["ink"])

    levels = [
        (0.36, "L0 外置级联控制器", "外部 VAD + 规则状态机",
         "• 串行：VAD→ASR→LLM→TTS\n• 控制面完全在神经网络外部\n• 调试透明、护栏强、易接工具\n• 瓶颈：550–1200 ms，丢韵律",
         "代表：传统级联 Voice Agent", TINTS["slate"], PALETTE["slate"]),
        (3.44, "L1 隐状态边车预测", "复用冻结 LLM 隐层判别",
         "• 边车头读入音频与隐藏态 $h_t$\n• 实时判别「听 / 开口 / 退让」\n• 纯文本骨干推理零退化\n• 延迟：300–500 ms 级",
         "代表：Freeze-Omni / 边车双工", TINTS["blue"], PALETTE["blue"]),
        (6.52, "L2 token 级双流同步", "共享主干统一建模双通道",
         "• 用户流 + 系统流锁步或 TDM\n• 轮次切换与回馈词内生于 token\n• 极速打断（80 ms 锁步 / 1 s TDM）\n• 护栏与外部工具需异步旁路",
         "代表：Moshi / SyncLLM / MiniCPM-o", TINTS["teal"], PALETTE["teal"]),
        (9.60, "L3 连续共享对话潜态", "无显式开关的连续协同场",
         "• 听、思、说共享连续动力学状态\n• 非 token 同步的亚帧级韵律耦合\n• 逼近人类 ~200 ms 预判交叠\n• 现状：开放探索前沿（未商用）",
         "代表：连续潜空间全双工前沿", TINTS["plum"], PALETTE["plum"]),
    ]

    for idx, (lx, tag, sub, body, rep, fc, ec) in enumerate(levels):
        draw_box(ax, lx, 3.92, 2.72, 2.48, "", fc=fc, ec=ec, lw=1.25, rounding=0.10)
        draw_box(ax, lx + 0.08, 5.96, 2.56, 0.36, tag, fc=ec, ec=ec, lw=0.8, fontsize=7.9, text_color="#FFFFFF", rounding=0.06)
        ax.text(lx + 1.36, 5.81, sub, ha="center", va="center", fontsize=7.2, color=ec)

        # Mini architectural schematic strip (y=5.32..5.68)
        draw_box(ax, lx + 0.10, 5.31, 2.52, 0.38, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.75, rounding=0.05, zorder=4)
        if idx == 0:
            # L0: 4 tiny serial blocks VAD -> ASR -> LLM -> TTS
            for j, lbl in enumerate(["VAD", "ASR", "LLM", "TTS"]):
                bx = lx + 0.16 + j * 0.62
                draw_box(ax, bx, 5.38, 0.50, 0.24, lbl, fc=TINTS["slate"] if j != 0 else TINTS["rust"],
                         ec=PALETTE["slate"] if j != 0 else PALETTE["rust"], lw=0.7, fontsize=6.1, rounding=0.03, zorder=5)
                if j < 3:
                    draw_arrow(ax, (bx + 0.51, 5.50), (bx + 0.61, 5.50), color=PALETTE["slate"], lw=0.9,
                               style="-|>,head_length=3.0,head_width=2.0", zorder=6)
        elif idx == 1:
            # L1: Frozen LLM + Sidecar head reading h_t
            draw_box(ax, lx + 0.18, 5.38, 1.10, 0.24, "Frozen LLM", fc=TINTS["slate"], ec=PALETTE["slate"],
                     lw=0.75, fontsize=6.2, rounding=0.03, zorder=5)
            draw_box(ax, lx + 1.56, 5.38, 0.98, 0.24, "Sidecar 头", fc=TINTS["blue"], ec=PALETTE["blue"],
                     lw=0.85, fontsize=6.2, text_color=PALETTE["blue"], rounding=0.03, zorder=5)
            draw_arrow(ax, (lx + 1.30, 5.50), (lx + 1.54, 5.50), color=PALETTE["blue"], lw=1.0,
                       style="-|>,head_length=3.5,head_width=2.2", zorder=6)
            ax.text(lx + 1.42, 5.61, r"$h_t$", ha="center", va="center", fontsize=6.2, color=PALETTE["blue"], zorder=6)
        elif idx == 2:
            # L2: Synced dual-stream discrete token tiles
            ax.text(lx + 0.16, 5.58, "U", ha="left", va="center", fontsize=6.2, color=PALETTE["blue"], zorder=6)
            ax.text(lx + 0.16, 5.41, "S", ha="left", va="center", fontsize=6.2, color=PALETTE["teal"], zorder=6)
            for j in range(6):
                tx = lx + 0.36 + j * 0.36
                ax.add_patch(Rectangle((tx, 5.52), 0.30, 0.12, fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.7, zorder=5))
                ax.add_patch(Rectangle((tx, 5.35), 0.30, 0.12, fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.7, zorder=5))
        else:
            # L3: Smooth coupled continuous latent waves
            xs_w = np.linspace(lx + 0.18, lx + 2.54, 60)
            y_u = 5.50 + 0.10 * np.sin(5.2 * (xs_w - lx))
            y_s = 5.50 + 0.10 * np.cos(5.2 * (xs_w - lx) - 0.5)
            ax.fill_between(xs_w, np.minimum(y_u, y_s), np.maximum(y_u, y_s), color=TINTS["plum"], alpha=0.8, zorder=4)
            ax.plot(xs_w, y_u, color=PALETTE["blue"], lw=1.15, zorder=5)
            ax.plot(xs_w, y_s, color=PALETTE["plum"], lw=1.15, zorder=5)

        ax.text(lx + 0.12, 5.20, body, ha="left", va="top", fontsize=7.05, color=PALETTE["ink"], linespacing=1.34)
        draw_box(ax, lx + 0.08, 3.99, 2.56, 0.30, rep, fc="#FFFFFF", ec=ec, lw=0.75, fontsize=6.95, text_color=ec, rounding=0.05)
        if idx < 3:
            draw_arrow(ax, (lx + 2.76, 5.16), (levels[idx + 1][0] - 0.04, 5.16), color=PALETTE["slate"], lw=1.5)

    # Bottom trade-off arrow inside top panel
    draw_arrow(ax, (0.56, 3.63), (12.24, 3.63), color=PALETTE["rust"], lw=1.6, style="<|-|>,head_length=6,head_width=3.6")
    ax.text(2.48, 3.47, "← 工程透明、确定性护栏强、工具易接入", ha="center", va="center", fontsize=7.4, color=PALETTE["slate"])
    ax.text(6.40, 3.76, "控制面由外围管线向神经网络内部持续下沉", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"])
    ax.text(10.28, 3.47, "低延迟、原生韵律与无缝交叠能力增强 →", ha="center", va="center", fontsize=7.4, color=PALETTE["teal"])

    # Bottom half: 5-State Interaction FSM (with generous headroom above WAIT)
    draw_box(ax, 0.18, 0.18, 12.44, 3.00, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 2.98, "(b) 全双工五态交互状态机（IDLE / LISTEN / WAIT / SPEAK / DUAL）",
            ha="center", va="center", fontsize=9.2, color=PALETTE["ink"])

    # State nodes
    draw_box(ax, 0.38, 1.18, 1.64, 0.84, "IDLE\n静默待机\n双方无语音", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.3, fontsize=7.7)
    draw_box(ax, 2.94, 1.18, 1.86, 0.84, "LISTEN\n专注倾听\n接收用户流", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, fontsize=7.7)
    draw_box(ax, 5.62, 1.40, 1.88, 0.78, "WAIT\n轮次预判/构思\nEOT 与工具等待", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, fontsize=7.5)
    draw_box(ax, 8.38, 1.18, 1.88, 0.84, "SPEAK\n系统发声\n流式输出语音", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, fontsize=7.7)
    draw_box(ax, 5.62, 0.32, 1.88, 0.78, "DUAL\n双工交叠\n回馈词 / 抢话仲裁", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, fontsize=7.5)

    # Right side legend box for transitions
    draw_box(ax, 10.56, 0.32, 1.90, 2.42,
             "关键仲裁规则\n\n• 静默超时 → IDLE\n• 语义 EOT → WAIT\n• 听众「嗯/对」\n  留 DUAL 后回 SPEAK\n• 真实 Barge-In\n  清缓冲直转 LISTEN",
             fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, fontsize=7.05, ha="left", pad_x=0.10, linespacing=1.34)

    # IDLE <-> LISTEN arrows
    draw_arrow(ax, (2.06, 1.72), (2.90, 1.72), color=PALETTE["blue"], lw=1.4)
    ax.text(2.48, 1.88, "VAD 起音", ha="center", va="center", fontsize=7.0, color=PALETTE["blue"])
    draw_arrow(ax, (2.90, 1.44), (2.06, 1.44), color=PALETTE["slate"], lw=1.15, ls="--")
    ax.text(2.48, 1.25, "静音超时", ha="center", va="center", fontsize=6.85, color=PALETTE["slate"])

    # LISTEN -> WAIT -> SPEAK
    draw_arrow(ax, (4.84, 1.72), (5.58, 1.82), color=PALETTE["ochre"], lw=1.4)
    ax.text(5.18, 1.99, "TRP / EOT", ha="center", va="center", fontsize=6.95, color=PALETTE["ochre"])

    draw_arrow(ax, (7.54, 1.82), (8.34, 1.72), color=PALETTE["teal"], lw=1.4)
    ax.text(7.96, 1.99, "首包就绪", ha="center", va="center", fontsize=6.95, color=PALETTE["teal"])

    # SPEAK -> IDLE clean orthogonal top bypass WELL ABOVE WAIT (WAIT top=2.18, rail y=2.56)
    ax.plot([9.32, 9.32, 1.20], [2.04, 2.56, 2.56], color=PALETTE["slate"], lw=1.2, ls="--", zorder=4)
    draw_arrow(ax, (1.20, 2.56), (1.20, 2.04), color=PALETTE["slate"], lw=1.2, ls="--", zorder=4)
    ax.text(5.26, 2.56, "系统播报完毕（自然收声 → IDLE）", ha="center", va="center", fontsize=7.0, color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["bg"], ec="none"), zorder=6)

    # SPEAK -> DUAL (user speaks during agent speak) — label placed cleanly above arrow
    draw_arrow(ax, (8.34, 1.36), (7.54, 0.90), color=PALETTE["rust"], lw=1.4)
    ax.text(7.86, 1.33, "用户插话", ha="center", va="center", fontsize=7.0, color=PALETTE["rust"])

    # DUAL -> SPEAK (backchannel ignored) — label cleanly below curve
    draw_arrow(ax, (7.54, 0.56), (8.88, 1.14), color=PALETTE["teal"], lw=1.25, rad=-0.22)
    ax.text(8.98, 0.46, "回馈词：继续说", ha="center", va="center", fontsize=6.95, color=PALETTE["teal"])

    # DUAL -> LISTEN (true barge-in) — label cleanly below arrow
    draw_arrow(ax, (5.58, 0.68), (4.24, 1.14), color=PALETTE["rust"], lw=1.45)
    ax.text(4.42, 0.52, "真打断：退让+回滚", ha="center", va="center", fontsize=7.0, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig116_concept_l0_l3_duplex_levels.png")


def make_fig117_concept_moshi_minicpm_tdm() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "Moshi 同步双流 RQ-Transformer (12.5 Hz) vs. MiniCPM-o 4.5 1 Hz 主动时分复用 (TDM)",
    )

    # Left panel: Moshi Dual-Stream
    draw_box(ax, 0.18, 0.22, 6.10, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.42, 5.78, 0.40, "(a) Moshi / PersonaPlex：12.5 Hz (80 ms) 高频同步双流锁步",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.35, text_color="#FFFFFF", rounding=0.06)

    # Dual timeline grid inside Moshi
    ax.text(0.42, 5.14, r"时间步时钟 $t$（每帧 $\Delta t = 80$ ms，帧内自回归同步展开）",
            ha="left", va="center", fontsize=7.55, color=PALETTE["ink"])
    t_xs = [1.56, 2.48, 3.40, 4.32, 5.24]
    for i, tx in enumerate(t_xs):
        # Subtle vertical sync column behind each time step
        ax.add_patch(Rectangle((tx - 0.04, 2.80), 0.82, 2.16, facecolor="#FFFFFF", edgecolor=PALETTE["line"],
                               lw=0.6, ls=":", alpha=0.75, zorder=2))
        ax.text(tx + 0.37, 4.86, rf"$t={i+1}$", ha="center", va="center", fontsize=7.3, color=PALETTE["muted"], zorder=4)
        # User stream (8 RVQ)
        draw_box(ax, tx, 4.24, 0.74, 0.44, rf"$U_{i+1}$" + "\n8-RVQ",
                 fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.0, rounding=0.05)
        # Inner monologue text
        txt_lbl = ["<pad>", "好", "的", "<pad>", "我"][i]
        draw_box(ax, tx, 3.56, 0.74, 0.44, txt_lbl,
                 fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.2, rounding=0.05)
        # System stream (8 RVQ)
        draw_box(ax, tx, 2.86, 0.74, 0.44, rf"$S_{i+1}$" + "\n8-RVQ",
                 fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.0, rounding=0.05)

    # Causal 1-step alignment offset arrow from Inner Monologue ("好", t=2) to System Audio (S_3, t=3)
    draw_arrow(ax, (2.86, 3.55), (3.76, 3.31), color=PALETTE["rust"], lw=1.2,
               style="-|>,head_length=4.2,head_width=2.6", zorder=6)
    ax.text(3.30, 3.43, "延迟1步", ha="center", va="center", fontsize=6.0, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.14", fc=PALETTE["bg"], ec="none", alpha=0.95), zorder=8)

    ax.text(0.38, 4.46, "用户音频\nMimi 8 码本", ha="left", va="center", fontsize=7.25, color=PALETTE["blue"])
    ax.text(0.38, 3.78, "内心独白\n文本前缀", ha="left", va="center", fontsize=7.25, color=PALETTE["ochre"])
    ax.text(0.38, 3.08, "系统音频\n延迟 1–2 步", ha="left", va="center", fontsize=7.25, color=PALETTE["teal"])

    # RQ-Transformer hierarchy boxes with generous arrow shaft
    draw_box(ax, 0.40, 1.74, 2.48, 0.80, "7B Temporal Transformer\n跨时间步聚合双流上下文\n" + r"输出步隐状态 $h_t$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.15, fontsize=7.3)
    draw_box(ax, 3.56, 1.74, 2.52, 0.80, "6L Depth Transformer\n" + r"同帧自回归展开 $1+8$ 码本" + "\n理论延迟仅 160 ms（2 帧）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.3)
    draw_arrow(ax, (2.92, 2.14), (3.52, 2.14), color=PALETTE["ink"], lw=1.45)
    ax.text(3.22, 2.30, r"$h_t$", ha="center", va="center", fontsize=7.8, color=PALETTE["blue"])

    draw_box(ax, 0.40, 0.38, 5.68, 1.14,
             "架构特征与 PersonaPlex (arXiv:2602.06053) 增强：\n"
             "• 听觉全双工极速响应：每 80 ms 即可感知打断、笑声与回馈词\n"
             "• PersonaPlex 将音色提示钉住于 KV 锚点 + Prefill 440 Hz 正弦波防抢话（平滑轮次 70 ms）\n"
             "• 代价：纯音频强项，若直接接入高帧率视觉帧则上下文膨胀极快",
             fc=TINTS["white"], ec=PALETTE["slate"], lw=0.95, fontsize=7.15, ha="left", pad_x=0.12)

    # Right panel: MiniCPM-o 4.5 1 Hz TDM
    draw_box(ax, 6.52, 0.22, 6.10, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.68, 5.42, 5.78, 0.40, "(b) MiniCPM-o 4.5 (9B 端侧)：1 Hz 主动时分复用 (TDM)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.35, text_color="#FFFFFF", rounding=0.06)

    ax.text(6.74, 5.14, "统一单主干按 1.0 s 宏周期切分「看 + 听 → 决策 → 说 / 静音」",
            ha="left", va="center", fontsize=7.55, color=PALETTE["ink"])

    # Two 1-second macro cycles with clean arrow shaft between them
    draw_box(ax, 6.72, 3.66, 2.66, 1.24, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.08)
    ax.text(8.05, 4.72, r"周期 $k$（0.0–1.0 s）", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"])
    draw_box(ax, 6.81, 3.78, 0.78, 0.74, "视觉帧\n1 fps\nSigLIP", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.85)
    draw_box(ax, 7.66, 3.78, 0.78, 0.74, "用户音频\n1 s 块\nWhisper", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.85)
    draw_box(ax, 8.51, 3.78, 0.78, 0.74, "主动判断\n<listen>\n或开口", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.85)

    draw_box(ax, 9.80, 3.66, 2.66, 1.24, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.08)
    ax.text(11.13, 4.72, r"周期 $k+1$（1.0–2.0 s）", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"])
    draw_box(ax, 9.89, 3.78, 0.78, 0.74, "视觉帧\n状态变化\n检测", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.85)
    draw_box(ax, 10.74, 3.78, 0.78, 0.74, "用户音频\n继续监听\n打断检测", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.85)
    draw_box(ax, 11.59, 3.78, 0.78, 0.74, "系统输出\n文本+语音\n1 s 切片", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.85)

    draw_arrow(ax, (9.42, 4.28), (9.76, 4.28), color=PALETTE["ink"], lw=1.5)

    # Decoupled small speech head flow with clear vertical & horizontal arrow shafts
    draw_box(ax, 6.72, 2.26, 2.66, 0.94, "9B 全模态统一 LLM 主干\n复用单一 KV Cache 融合视/听/文\n原生主动提醒（Proactive Speak）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.25)
    draw_box(ax, 9.80, 2.26, 2.66, 0.94, "解耦轻量流式 TTS 语音头\n异步消费主干文本/隐状态切片\n端侧内存 < 12 GB 流畅运行",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=7.25)
    draw_arrow(ax, (9.42, 2.73), (9.76, 2.73), color=PALETTE["rust"], lw=1.45)
    draw_arrow(ax, (8.05, 3.62), (8.05, 3.24), color=PALETTE["teal"], lw=1.35)
    draw_arrow(ax, (11.13, 3.62), (11.13, 3.24), color=PALETTE["rust"], lw=1.35)

    draw_box(ax, 6.72, 0.38, 5.74, 1.62,
             "两种 L2 路线核心权衡总结：\n"
             "• Moshi（12.5 Hz 锁步）：音频打断响应达亚秒级（80–160 ms），天然贴合电话与\n"
             "  快节奏纯语音交谈，但多模态视频融合开销大；\n"
             "• MiniCPM-o 4.5（1 Hz TDM）：单 9B 端侧模型即可「边看摄像头边聊天并主动提醒」，\n"
             "  视觉-音频-文本共享时序；代价是 1 s 宏周期下超短抢话反应略逊于 80 ms 锁步。",
             fc=TINTS["white"], ec=PALETTE["slate"], lw=0.95, fontsize=7.2, ha="left", pad_x=0.12)

    return save_concept_png(fig, FIG_DIR / "fig117_concept_moshi_minicpm_tdm.png")


def make_fig118_concept_backchannel_vs_bargein() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "语义端点检测 (EOT) vs. 声学 VAD：非打断回馈词 (Backchannel) 与真实打断 (Barge-In) 判别流",
    )

    # Left input stream during SPEAK state with contrastive micro-waveforms
    draw_box(ax, 0.20, 1.42, 2.28, 4.16, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.32, 5.08, 2.04, 0.38, "系统处于 SPEAK 状态", fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.8, text_color="#FFFFFF", rounding=0.06)
    ax.text(1.34, 4.80, "上行用户麦克风流", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"])

    # Contrastive waveforms: short backchannel vs sustained barge-in
    xs = np.linspace(0.40, 2.28, 90)
    ys_bc = 4.24 + 0.17 * np.sin(28 * xs) * np.exp(-16.0 * (xs - 1.10) ** 2)
    ax.axhline(4.24, xmin=0.032, xmax=0.178, color=PALETTE["line"], lw=0.65, zorder=3)
    ax.plot(xs, ys_bc, color=PALETTE["teal"], lw=1.25, zorder=5)
    ax.text(1.34, 4.52, "短促附和：「嗯 / 对」(<350 ms)", ha="center", va="center", fontsize=6.6, color=PALETTE["teal"])

    ys_bi = 3.44 + 0.24 * np.sin(24 * xs) * (1.0 / (1.0 + np.exp(-14.0 * (xs - 0.72)))) * (1.0 / (1.0 + np.exp(10.0 * (xs - 2.08))))
    ax.axhline(3.44, xmin=0.032, xmax=0.178, color=PALETTE["line"], lw=0.65, zorder=3)
    ax.plot(xs, ys_bi, color=PALETTE["rust"], lw=1.25, zorder=5)
    ax.text(1.34, 3.78, "持续抢话：「等等，换一班…」", ha="center", va="center", fontsize=6.6, color=PALETTE["rust"])

    draw_box(ax, 0.34, 1.58, 2.00, 1.38,
             "检测到用户发声事件\n能量过门限 + 语音活动\n（单凭声学能量无法区分\n礼貌附和与真实打断，\n需提取时长、$f_0$ 与语义）",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.0, linespacing=1.32)

    # Top path: Pure Acoustic VAD trap
    draw_box(ax, 2.94, 4.28, 4.44, 1.30, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, rounding=0.08)
    ax.text(5.16, 5.36, "传统路径：纯声学 VAD（Silero VAD / TEN VAD）", ha="center", va="center", fontsize=7.9, color=PALETTE["rust"])
    ax.text(3.08, 5.14,
            "• 仅判别「有没有人声」与固定静音阈值 (600 ms)，对语义完全失明\n"
            "• 后果 1：用户礼貌附和「嗯/哦/对」误判为抢话 → 系统尴尬消音\n"
            "• 后果 2：用户句中思考停顿（“我想查一下……”）被提前截断抢答",
            ha="left", va="top", fontsize=6.95, color=PALETTE["ink"], linespacing=1.35)

    draw_arrow(ax, (2.52, 4.56), (2.90, 4.86), color=PALETTE["rust"], lw=1.35, ls="--")

    # Main path: Acoustic + Semantic EOT / Duplex Classifier
    draw_box(ax, 2.94, 1.42, 4.44, 2.62, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 3.08, 3.56, 4.16, 0.36, "现代路径：声学+语义联合判别（Smart-Turn / Flux / L1–L2）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.35, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 3.12, 2.58, 1.96, 0.84,
             "声学韵律线索\n• 时长 (<400 ms vs 持续)\n" + r"• 能量斜率与基频 $f_0$ 升降",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.0)
    draw_box(ax, 5.24, 2.58, 1.98, 0.84,
             "语用与句法线索\n• 词性：附和词 vs 否定/新主题\n• 对话 TRP 句尾完整性",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.0)

    # Crisp downward fusion arrows into arbitration bar
    draw_arrow(ax, (4.10, 2.54), (4.10, 2.22), color=PALETTE["blue"], lw=1.25)
    draw_arrow(ax, (6.23, 2.54), (6.23, 2.22), color=PALETTE["teal"], lw=1.25)

    draw_box(ax, 3.12, 1.56, 4.10, 0.60,
             r"联合打断置信度 $P_{\mathrm{barge}}$ 与轮次结束概率 $P_{\mathrm{EOT}}$ 实时仲裁",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.45, text_color=PALETTE["ink"])

    draw_arrow(ax, (2.52, 2.86), (2.90, 2.74), color=PALETTE["blue"], lw=1.5)

    # Two decision branches on the right (clean gap x=7.42..7.90, arrows strictly outside borders)
    draw_box(ax, 7.92, 3.56, 4.68, 2.02, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 8.06, 5.10, 4.40, 0.36, r"分支 A：非打断回馈词 Backchannel（$P_{\mathrm{barge}} < \tau$）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.06)
    ax.text(8.08, 4.94,
            "• 典型表现：短促「嗯、好的、明白、uh-huh」（多 <350 ms，平稳降调）\n"
            "• 执行动作：\n"
            "  1) 保持 SPEAK / 短暂 DUAL，绝不清空 TTS 音频缓冲\n"
            "  2) 将附和信号写入上下文（表示用户已听懂），自然顺滑说完本轮\n"
            "• 实测标杆：NemotronLabs VoiceChat (11B) 回馈词恢复率达 93%",
            ha="left", va="top", fontsize=7.1, color=PALETTE["ink"], linespacing=1.35)

    draw_box(ax, 7.92, 1.42, 4.68, 1.92, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 8.06, 2.86, 4.40, 0.36, r"分支 B：真实抢话打断 Barge-In（$P_{\mathrm{barge}} \geq \tau$）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.06)
    ax.text(8.08, 2.68,
            "• 典型表现：「等等、不是这个、换一下航班」（高能量、持续、新意图）\n"
            "• 执行动作：\n"
            "  1) <100 ms 内发送 CLEAR 掐断扬声器队列，立刻转入 LISTEN\n"
            "  2) 触发按已播毫秒截断上下文回滚（图 120）与 TaskLedger 升代（图 119）",
            ha="left", va="top", fontsize=7.1, color=PALETTE["ink"], linespacing=1.36)

    draw_arrow(ax, (7.42, 3.06), (7.88, 4.42), color=PALETTE["teal"], lw=1.55)
    draw_arrow(ax, (7.42, 2.26), (7.88, 2.26), color=PALETTE["rust"], lw=1.55)

    # Bottom Engineering Spec Strip
    draw_box(ax, 0.20, 0.18, 12.40, 1.00,
             "生产级 EOT / VAD 选型与许可速览（2026-12）：\n"
             "• 开源宽松语义 EOT：Daily / Pipecat Smart-Turn v3（仅 8 MB 端侧，BSD-2 许可）｜ 云端低延迟 EOT：Deepgram Flux（约 260 ms）\n"
             "• 许可避坑：Silero VAD（MIT 安全）；LiveKit Turn Detector 仅限 LiveKit 生态内使用；部分商业实时框架 VAD 含竞业条款",
             fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.3, ha="left", pad_x=0.15)

    return save_concept_png(fig, FIG_DIR / "fig118_concept_backchannel_vs_bargein.png")


# ---------------------------------------------------------------------------
# Chapter 10 Concept Diagrams: fig119 .. fig121
# ---------------------------------------------------------------------------

def make_fig119_concept_gander_dual_brain() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "Gander 小脑–大脑双系统 1 s 因果闭环与 TaskLedger 代际围栏架构（arXiv:2609.08977）",
    )

    # Left: Fast Cerebellum (1s causal omni loop)
    draw_box(ax, 0.20, 1.34, 3.44, 4.60, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 5.44, 3.16, 0.38, "小脑 Cerebellum（快环 · 1 s 因果）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 0.36, 4.28, 3.12, 0.96, "实时视听全双工感知\n• 摄像头画面 + 麦克风语音流\n• 回馈词识别 / 抢话即时退让",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.25)
    draw_box(ax, 0.36, 3.08, 3.12, 0.96, "即时口语安抚与交互维持\n• 200–350 ms 自然承接话术\n• “好的，我马上帮您核实订单……”",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.25)
    draw_box(ax, 0.36, 1.54, 3.12, 1.30,
             "严格禁止阻塞主循环！\n• 任何 >500 ms 深度推理或外调\n  一律异步派发至 TaskLedger\n"
             + r"• 用户改口时立刻升代 $g_j \leftarrow g_j + 1$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.15)

    # Center: TaskLedger & Generation Fence
    draw_box(ax, 4.30, 1.34, 4.20, 4.60, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 4.44, 5.44, 3.92, 0.38, "TaskLedger 异步状态账本与代际围栏",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    # 3 async primitives
    draw_box(ax, 4.46, 4.46, 1.22, 0.78, "task_start\n" + r"创建任务 $j$" + "\n" + r"绑定代际 $r$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.05)
    draw_box(ax, 5.79, 4.46, 1.22, 0.78, "task_send\n中途追问改口\n" + r"$g_j \leftarrow g_j + 1$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.05)
    draw_box(ax, 7.12, 4.46, 1.22, 0.78, "task_resolve\n校验代际后\n回注小脑播报",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.05)

    # Generation fence rule card
    draw_box(ax, 4.46, 3.14, 3.88, 1.12,
             "代际围栏准入判据（式 10-2）：\n"
             + r"$\mathrm{Accept}(e)\ \Leftrightarrow\ (\sigma_j \neq \mathrm{cancelled})\ \wedge\ (b_{\mathrm{fork}} = 1\ \vee\ r = g_j)$" + "\n"
             + r"• 过时/取消（$r < g_j$ 或已取消）：静默丢弃，杜绝“张冠李戴”" + "\n"
             + r"• 只读旁路（$b_{\mathrm{fork}} = 1$ 且未取消）：允许安全回流补充背景",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=6.8)

    # Visual timeline example inside ledger (replaces text wall)
    draw_box(ax, 4.46, 1.52, 3.88, 1.44, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.95, rounding=0.07)
    ax.text(6.40, 2.82, "时序示例：用户改口航班（代际围栏拦截过时回调）",
            ha="center", va="center", fontsize=7.05, color=PALETTE["ink"])

    # Vertical generation-bump fence at x=6.24
    ax.plot([6.24, 6.24], [1.74, 2.52], color=PALETTE["rust"], lw=1.4, ls="--", zorder=5)
    ax.text(6.24, 2.61, r"改口升代 $g_j: 1\to 2$", ha="center", va="center", fontsize=6.45, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.10", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.7), zorder=6)

    # Track 1: task#1 (r=1) blocked at t=2.0s
    draw_box(ax, 4.62, 2.22, 1.48, 0.28, r"task#1 周五 ($r=1$)", fc=TINTS["blue"], ec=PALETTE["blue"],
             lw=0.8, fontsize=6.35, rounding=0.04, zorder=4)
    draw_arrow(ax, (6.12, 2.36), (7.28, 2.36), color=PALETTE["rust"], lw=1.15, ls="--",
               style="-|>,head_length=4.0,head_width=2.4", zorder=5)
    draw_box(ax, 7.32, 2.22, 0.92, 0.28, r"$\times$ $r<g_j$ 拦截", fc=TINTS["rust"], ec=PALETTE["rust"],
             lw=0.9, fontsize=6.3, text_color=PALETTE["rust"], rounding=0.04, zorder=5)

    # Track 2: task#2 (r=2) accepted
    draw_box(ax, 6.32, 1.86, 1.24, 0.28, r"task#2 周六 ($r=2$)", fc=TINTS["teal"], ec=PALETTE["teal"],
             lw=0.85, fontsize=6.35, rounding=0.04, zorder=4)
    draw_box(ax, 7.64, 1.86, 0.60, 0.28, "准入播报", fc=PALETTE["teal"], ec=PALETTE["teal"],
             lw=0.8, fontsize=6.15, text_color="#FFFFFF", rounding=0.04, zorder=5)

    # Mini time axis
    draw_arrow(ax, (4.58, 1.71), (8.24, 1.71), color=PALETTE["slate"], lw=0.9,
               style="-|>,head_length=3.8,head_width=2.2", zorder=4)
    ax.text(4.66, 1.60, r"$t=0$ s", ha="left", va="center", fontsize=6.2, color=PALETTE["muted"])
    ax.text(6.24, 1.60, r"$t=1.2$ s", ha="center", va="center", fontsize=6.2, color=PALETTE["rust"])
    ax.text(7.52, 1.60, r"$t=2.0$ s", ha="center", va="center", fontsize=6.2, color=PALETTE["muted"])

    # Right: Slow Cerebrum (Backend strong reasoning + tools)
    draw_box(ax, 9.16, 1.34, 3.44, 4.60, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.35, rounding=0.10)
    draw_box(ax, 9.30, 5.44, 3.16, 0.38, "大脑 Cerebrum（慢环 · 异步强推理）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 9.32, 4.22, 3.12, 1.02, "强推理后端大模型\n• 长程规划、多步 CoT、代码/检索\n• 耗时 2–15 s 不卡顿前台对话",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.25)
    draw_box(ax, 9.32, 2.94, 3.12, 1.04, "外部工具与企业 API 执行层\n• 航班/订单数据库、Web 检索\n• 支持取消令牌 (Cancel Token)",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.25)
    draw_box(ax, 9.32, 1.54, 3.12, 1.16, "持久化记忆旁路 (<100 ms)\n• 呼叫建立预热 + 部分 STT 投机预取\n• 话后异步抽提结构化画像",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.15)

    # Labeled connecting arrows in wide 0.66 gutters
    draw_arrow(ax, (3.68, 4.82), (4.26, 4.82), color=PALETTE["blue"], lw=1.55)
    ax.text(3.97, 5.00, "派发/升代", ha="center", va="center", fontsize=6.6, color=PALETTE["blue"])

    draw_arrow(ax, (8.54, 4.82), (9.12, 4.82), color=PALETTE["plum"], lw=1.55)
    ax.text(8.83, 5.00, "异步外派", ha="center", va="center", fontsize=6.6, color=PALETTE["plum"])

    draw_arrow(ax, (9.12, 3.44), (8.54, 3.44), color=PALETTE["rust"], lw=1.55)
    ax.text(8.83, 3.63, r"回调 $r$", ha="center", va="center", fontsize=6.7, color=PALETTE["rust"])

    draw_arrow(ax, (4.26, 3.44), (3.68, 3.44), color=PALETTE["teal"], lw=1.55)
    ax.text(3.97, 3.63, "校验回注", ha="center", va="center", fontsize=6.6, color=PALETTE["teal"])

    # Bottom safety caveat banner (from Ch10 L129)
    draw_box(ax, 0.20, 0.18, 12.40, 0.96,
             "关键工程失效边界（不可逆外部写操作护栏）：\n"
             "TaskLedger 代际围栏只能阻止过时结果被小脑播报给用户，但无法撤回已经落库的外部副作用（如支付扣款、删库、发邮件）。\n"
             "所有写操作必须叠加「显式权限确认闸门 + 业务幂等键 (Idempotency Key) + 补偿事务」三重防线！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.4, ha="left", pad_x=0.15)

    return save_concept_png(fig, FIG_DIR / "fig119_concept_gander_dual_brain.png")


def make_fig120_concept_bargein_rollback_state() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "打断后按已播毫秒回滚上下文（清除幻影 token）与 Chromium Bug 687574 AEC 修复",
    )

    # Top panel (a): Barge-In Played-ms Rollback & Phantom Tokens
    draw_box(ax, 0.20, 2.94, 12.40, 3.24, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.68, 12.12, 0.36,
             r"(a) 快于实时合成（$\mathrm{RTF}_{\mathrm{tts}} < 1$）引发的「幻影上下文」与按已播毫秒精确截断流程",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)

    # Timeline bars with subtle acoustic pulse visual cues
    ax.text(0.42, 5.18, "TTS 预生成音频\n" + r"($\mathrm{RTF}=0.40$, 共 $4.0$ s)",
            ha="left", va="center", fontsize=7.35, color=PALETTE["ink"])

    draw_box(ax, 2.30, 4.86, 3.20, 0.64, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.07)
    ax.text(3.90, 5.26, "实际已播入用户耳朵\n0–1600 ms（40% 真实历史）",
            ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], linespacing=1.25, zorder=5)
    xs_play = np.linspace(2.44, 5.36, 90)
    ys_play = 4.96 + 0.055 * np.sin(24 * xs_play) * (0.45 + 0.55 * np.sin(2.4 * xs_play) ** 2)
    ax.plot(xs_play, ys_play, color=PALETTE["teal"], lw=0.95, alpha=0.8, zorder=4)

    draw_box(ax, 5.56, 4.86, 4.78, 0.64, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, ls="--", rounding=0.07)
    ax.text(7.95, 5.26, "仅在缓冲区未播出的「幻影 token」\n" + r"1600–4000 ms（占比 $\rho_{\mathrm{phantom}} = 1 - \mathrm{RTF} = 60\%$！）",
            ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], linespacing=1.25, zorder=5)
    xs_ph = np.linspace(5.70, 10.20, 110)
    ys_ph = 4.96 + 0.05 * np.sin(22 * xs_ph) * (0.4 + 0.6 * np.cos(1.9 * xs_ph) ** 2)
    ax.plot(xs_ph, ys_ph, color=PALETTE["rust"], lw=0.85, ls=":", alpha=0.65, zorder=4)

    draw_box(ax, 10.50, 4.86, 1.92, 0.64, "若不回滚：\n模型误以为已说完！",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, fontsize=7.15, text_color=PALETTE["rust"])

    # Barge-in cut line stopping cleanly at the top edge of the badge
    ax.plot([5.53, 5.53], [4.62, 5.54], color=PALETTE["rust"], lw=1.8, ls=":", zorder=6)
    ax.text(5.53, 4.46, r"$t_{\mathrm{barge}} = 1600$ ms 用户抢话打断！", ha="center", va="center",
            fontsize=7.35, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95), zorder=8)

    # 4-step rollback state flow with generous arrow shafts
    steps = [
        (0.40, "1. 触发打断检测\nEOT / VAD 确认真打断\n记录客户端播放时钟", TINTS["rust"], PALETTE["rust"]),
        (3.48, "2. 清空播音缓冲\nWebRTC 停轨 / Twilio\n发 clear + 核对 mark", TINTS["ochre"], PALETTE["ochre"]),
        (6.56, "3. 精确截断历史\nconversation.item.truncate\n(audio_end_ms = 1600)", TINTS["blue"], PALETTE["blue"]),
        (9.64, "4. 重置 KV 与续听\n仅保留前 1.6 s token\n无缝拼接用户新话轮", TINTS["teal"], PALETTE["teal"]),
    ]
    for i, (sx, txt, fc, ec) in enumerate(steps):
        draw_box(ax, sx, 3.12, 2.66, 1.08, txt, fc=fc, ec=ec, lw=1.1, fontsize=7.25)
        if i < 3:
            draw_arrow(ax, (sx + 2.70, 3.66), (steps[i + 1][0] - 0.04, 3.66), color=PALETTE["slate"], lw=1.45)

    # Bottom panel (b): Chromium Bug 687574 WebAudio AEC routing fix
    draw_box(ax, 0.20, 0.18, 12.40, 2.56, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 2.26, 12.12, 0.36, "(b) 客户端致命陷阱：Chromium Bug 687574（WebAudio 绕过浏览器 AEC 引发无限自我打断）",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)

    # Broken path row
    ax.text(0.40, 1.76, "错误接法", ha="left", va="center", fontsize=8.0, color=PALETTE["rust"])
    draw_box(ax, 1.25, 1.46, 2.12, 0.60, "AudioWorklet\n无锁环形缓冲解码", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.2)
    draw_box(ax, 3.88, 1.46, 2.38, 0.60, "audioContext.destination\n(直通系统扬声器)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.2)
    draw_box(ax, 6.78, 1.46, 2.52, 0.60, "浏览器 WebRTC AEC\n" + r"丢失参考信号 ($\mathrm{ERLE} \approx 0$ dB)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, ls="--", fontsize=7.1, text_color=PALETTE["rust"])
    draw_box(ax, 9.80, 1.46, 2.62, 0.60, "扬声器声漏入麦克风\n无限触发自我打断死循环！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.1, text_color=PALETTE["rust"])
    draw_arrow(ax, (3.41, 1.76), (3.84, 1.76), color=PALETTE["rust"], lw=1.4)
    draw_arrow(ax, (6.30, 1.76), (6.74, 1.76), color=PALETTE["rust"], lw=1.4, ls="--")
    draw_arrow(ax, (9.34, 1.76), (9.76, 1.76), color=PALETTE["rust"], lw=1.4)

    # Fixed path row
    ax.text(0.40, 0.74, "修复方案", ha="left", va="center", fontsize=8.0, color=PALETTE["teal"])
    draw_box(ax, 1.25, 0.40, 2.12, 0.68, "AudioWorklet\n无锁环形缓冲解码", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.2)
    draw_box(ax, 3.88, 0.40, 2.38, 0.68, "MediaStreamAudio\nDestinationNode", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.25)
    draw_box(ax, 6.78, 0.40, 2.52, 0.68, "HTML <audio> 元素\n接入浏览器混音参考总线", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.2)
    draw_box(ax, 9.80, 0.40, 2.62, 0.68, "硬件/WebRTC AEC 生效\n" + r"$\mathrm{ERLE} \geq 25$ dB · 杜绝自激" + "\n(蓝牙 HFP 8 kHz 须另告警)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, fontsize=6.95, text_color=PALETTE["teal"])
    draw_arrow(ax, (3.41, 0.74), (3.84, 0.74), color=PALETTE["teal"], lw=1.45)
    draw_arrow(ax, (6.30, 0.74), (6.74, 0.74), color=PALETTE["teal"], lw=1.45)
    draw_arrow(ax, (9.34, 0.74), (9.76, 0.74), color=PALETTE["teal"], lw=1.45)

    return save_concept_png(fig, FIG_DIR / "fig120_concept_bargein_rollback_state.png")


def make_fig121_concept_voice_agent_4tier_qa() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "Voice Agent 四层自动化语音 QA 金字塔与边缘双声道立体声独立裁判闭环",
    )

    # Left half: 4-tier QA Pyramid
    draw_box(ax, 0.18, 0.22, 6.18, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(3.27, 5.70, "(a) 四层自动化语音测试金字塔（成本由下至上递增）", ha="center", va="center", fontsize=8.85, color=PALETTE["ink"])

    tiers = [
        (4.24, 2.94, 1.04, "Tier 4 · 生产边缘在线取证",
         "双声道录音 + OTel 追踪\n真实用户全量 / 抽样 SLA", TINTS["rust"], PALETTE["rust"]),
        (2.98, 3.88, 1.04, "Tier 3 · 发布前对抗仿真器",
         "Hamming / Cekura / Roark / Coval\n背景噪声、口音、高频抢话与工具异常", TINTS["ochre"], PALETTE["ochre"]),
        (1.70, 4.82, 1.04, "Tier 2 · 本地零 API 合成音频 CI",
         "Pipecat + Kokoro-82M TTS + Moonshine ASR\n无云账单回归验证 VAD / EOT / 声学链路", TINTS["teal"], PALETTE["teal"]),
        (0.42, 5.74, 1.04, "Tier 1 · PR 提交级确定性单元测试",
         "LiveKit AgentSession pytest（毫秒–秒级）\n文本轮次、JSON 工具契约、状态机与回滚断言", TINTS["blue"], PALETTE["blue"]),
    ]
    cx = 3.27
    for ty, tw, th, head, body, fc, ec in tiers:
        draw_box(ax, cx - tw / 2, ty, tw, th, "", fc=fc, ec=ec, lw=1.25, rounding=0.08)
        draw_box(ax, cx - tw / 2 + 0.10, ty + th - 0.35, tw - 0.20, 0.29, head,
                 fc=ec, ec=ec, lw=0.7, fontsize=7.6, text_color="#FFFFFF", rounding=0.05)
        ax.text(cx, ty + 0.34, body, ha="center", va="center", fontsize=7.2, color=PALETTE["ink"], linespacing=1.34)

    # Right half: Dual-Channel Stereo Forensics & OTel Clock
    draw_box(ax, 6.72, 0.22, 5.90, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.15, rounding=0.10)
    draw_box(ax, 6.88, 5.42, 5.58, 0.38, "(b) 边缘双声道立体声独立裁判时钟与 OTel 闭环",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)

    # Stereo channels synced on single sample clock
    draw_box(ax, 6.92, 4.56, 5.50, 0.72,
             "边缘网关单采样时钟立体声录制（杜绝跨机时钟漂移）：\n"
             "• 左声道 Ch0 = User 上行麦克风   |   右声道 Ch1 = Agent 下行扬声器",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.35)

    # Energy referee physical dual-channel waveform diagram
    draw_box(ax, 6.92, 2.84, 5.50, 1.42, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, rounding=0.08)
    ax.text(9.67, 4.10, "独立能量裁判时钟（物理波形实测，不信任服务端自报日志）",
            ha="center", va="center", fontsize=7.35, color=PALETTE["teal"])

    # Baselines for Ch0 and Ch1
    ax.text(7.02, 3.62, "Ch0 用户", ha="left", va="center", fontsize=7.0, color=PALETTE["blue"])
    ax.plot([7.76, 11.52], [3.62, 3.62], color=PALETTE["line"], lw=0.7, zorder=3)
    ax.text(7.02, 3.16, "Ch1 系统", ha="left", va="center", fontsize=7.0, color=PALETTE["teal"])
    ax.plot([7.76, 11.52], [3.16, 3.16], color=PALETTE["line"], lw=0.7, zorder=3)

    # Overlap highlight band (x=10.80..11.24) cleanly above white box, below waveform & text
    ax.add_patch(Rectangle((10.80, 3.04), 0.44, 0.72, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"],
                           lw=0.75, ls=":", alpha=0.80, zorder=3.5))

    # Ch0 User query waveform burst (x=7.80..8.92)
    xu1 = np.linspace(7.80, 8.92, 70)
    yu1 = 3.62 + 0.14 * np.sin(34 * xu1) * np.maximum(0.0, np.sin(np.pi * (xu1 - 7.80) / 1.12)) ** 0.7
    ax.plot(xu1, yu1, color=PALETTE["blue"], lw=1.15, zorder=5)
    ax.text(8.36, 3.86, "用户提问", ha="center", va="center", fontsize=6.7, color=PALETTE["blue"], zorder=6)

    # Ch0 User barge-in burst (x=10.80..11.38)
    xu2 = np.linspace(10.80, 11.38, 45)
    yu2 = 3.62 + 0.13 * np.sin(38 * xu2) * np.maximum(0.0, np.sin(np.pi * (xu2 - 10.80) / 0.58)) ** 0.7
    ax.plot(xu2, yu2, color=PALETTE["rust"], lw=1.15, zorder=5)
    ax.text(11.09, 3.86, "打断", ha="center", va="center", fontsize=6.7, color=PALETTE["rust"], zorder=6)

    # Ch1 Agent response waveform burst (x=9.92..11.24)
    xs1 = np.linspace(9.92, 11.24, 80)
    ys1 = 3.20 + 0.13 * np.sin(32 * xs1) * np.maximum(0.0, np.sin(np.pi * (xs1 - 9.92) / 1.32)) ** 0.65
    ax.plot(xs1, ys1, color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.text(10.58, 2.97, "系统首音播报", ha="center", va="center", fontsize=6.7, color=PALETTE["teal"], zorder=6)

    # Vertical dashed measurement markers t_1 and t_2 with clean 1.00-wide gap
    ax.plot([8.92, 8.92], [3.04, 3.78], color=PALETTE["blue"], lw=0.95, ls="--", zorder=4)
    ax.plot([9.92, 9.92], [3.04, 3.78], color=PALETTE["teal"], lw=0.95, ls="--", zorder=4)
    ax.text(8.92, 2.95, r"$t_1$", ha="center", va="center", fontsize=6.6, color=PALETTE["blue"])
    ax.text(9.92, 2.95, r"$t_2$", ha="center", va="center", fontsize=6.6, color=PALETTE["teal"])

    draw_arrow(ax, (8.95, 3.39), (9.89, 3.39), color=PALETTE["rust"], lw=1.4, style="<|-|>,head_length=4.5,head_width=2.8")
    ax.text(9.42, 3.57, r"真实 $L_{\mathrm{V2V}}$", ha="center", va="center", fontsize=7.0, color=PALETTE["rust"])
    ax.text(11.96, 3.38, "检出交叠与\n回声泄漏", ha="center", va="center", fontsize=6.75, color=PALETTE["ochre"])

    # OTel Trace correlation
    draw_box(ax, 6.92, 1.54, 5.50, 0.98,
             "OpenTelemetry (OTel) 全链路 Span 关联归因\n"
             "[VAD 截断] → [STT 尾字] → [LLM TTFT] → [TTS 首包] → [WebRTC 抖动缓冲]\n"
             + r"自动计算各阶段方差贡献 $s_m^{\mathrm{var}} = \mathrm{Var}(L_m) / \mathrm{Var}(L_{\mathrm{V2V}})$，精准定位 p95 瓶颈",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.15)

    # Regression feedback loop
    draw_box(ax, 6.92, 0.36, 5.50, 0.88,
             "故障回流闭环：线上异常双声道片段脱敏切片 → 自动写入 Tier 1 / Tier 2 回归集\n"
             "保障每一次打断误判、回声自激与账单抖动在下次上线前被 CI 永久拦截",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.25)

    # Clean vertical arrows with visible shafts
    draw_arrow(ax, (9.67, 4.52), (9.67, 4.30), color=PALETTE["slate"], lw=1.35)
    draw_arrow(ax, (9.67, 2.80), (9.67, 2.56), color=PALETTE["slate"], lw=1.35)
    draw_arrow(ax, (9.67, 1.50), (9.67, 1.28), color=PALETTE["slate"], lw=1.35)
    draw_arrow(ax, (6.88, 0.80), (6.20, 0.80), color=PALETTE["teal"], lw=1.65)

    return save_concept_png(fig, FIG_DIR / "fig121_concept_voice_agent_4tier_qa.png")


def make_fig122_concept_five_stage_training() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.5), (0, 12.8), (0, 6.5),
        "五阶段全模态预训练课程、反遗忘防线与 Lhotse 流式序列打包架构",
    )

    # Top: 5-Stage Training Curriculum
    draw_box(ax, 0.18, 3.16, 12.44, 3.12, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 6.06, "(a) 五阶段全模态预训练与对齐课程（参数冻结切换与目标演化）",
            ha="center", va="center", fontsize=9.1, color=PALETTE["ink"])

    stages = [
        (0.34, "阶段 1 · 编码器对齐", "冻 LLM · 训 Adapter",
         "• 数据：ASR / 音频字幕\n• 目标：拉齐声学表征到\n  文本嵌入空间\n• 损失：标准交叉熵 CE",
         TINTS["slate"], PALETTE["slate"]),
        (2.83, "阶段 2 · 交错续训", "全量解冻 + 50% 文本回放",
         "• 数据：千万～亿小时视听文\n  (Moshi 7M / MiMo >100M)\n• 核心：50% 文本回放\n  强力抑制“语音税”",
         TINTS["blue"], PALETTE["blue"]),
        (5.32, "阶段 3 · 发声头预训", "冻 Thinker · 训 Talker",
         "• 桥接 Thinker 隐状态\n• 训练多码本 AR / MTP\n  与流匹配/因果声码器\n• 保障 12.5 Hz 低延迟",
         TINTS["teal"], PALETTE["teal"]),
        (7.81, "阶段 4 · 多模态 SFT", "指令微调 + 双工节拍",
         "• 对话打断、回馈词、\n  多说话人与工具调用\n• 全双工双轨数据\n  （DuplexChat 415K h）",
         TINTS["ochre"], PALETTE["ochre"]),
        (10.30, "阶段 5 · 偏好与 RLVR", "DPO / GRPO / GSPO",
         "• 声学可验证奖励突破\n  离线静态分布上限\n• DiffRO / MGRD /\n  DuplexPO 精细对齐",
         TINTS["rust"], PALETTE["rust"]),
    ]
    for i, (sx, tag, status, body, fc, ec) in enumerate(stages):
        draw_box(ax, sx, 3.34, 2.16, 2.50, "", fc=fc, ec=ec, lw=1.2, rounding=0.08)
        draw_box(ax, sx + 0.08, 5.42, 2.00, 0.34, tag, fc=ec, ec=ec, lw=0.7, fontsize=7.5, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, sx + 0.08, 5.00, 2.00, 0.33, status, fc="#FFFFFF", ec=ec, lw=0.8, fontsize=6.85, text_color=ec, rounding=0.05)
        ax.text(sx + 0.12, 4.86, body, ha="left", va="top", fontsize=7.05, color=PALETTE["ink"], linespacing=1.36)
        if i < 4:
            draw_arrow(ax, (sx + 2.20, 4.58), (stages[i + 1][0] - 0.04, 4.58), color=PALETTE["slate"], lw=1.4)

    # Bottom Left: 5 Anti-Forgetting Defenses (generous padding, zero overflow!)
    draw_box(ax, 0.18, 0.20, 6.12, 2.74, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.15, rounding=0.10)
    draw_box(ax, 0.34, 2.48, 5.80, 0.34, "(b) 抑制“语音税”与灾难性遗忘的五大工程防线",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    defenses = [
        (0.36, 1.46, 1.84, 0.88, "1. MoLoRA 路由冻结\n冻结文本基座，仅训模态\n专属 LoRA (Phi-4-MM)", TINTS["blue"], PALETTE["blue"]),
        (2.32, 1.46, 1.84, 0.88, "2. 50% 文本回放\n续训与 SFT 强制混入\n高质量纯文本数学/代码", TINTS["teal"], PALETTE["teal"]),
        (4.28, 1.46, 1.84, 0.88, "3. Thinker–Talker\n彻底隔离发声梯度，零损\n伤推理骨干 (Qwen3-Omni)", TINTS["ochre"], PALETTE["ochre"]),
        (0.36, 0.38, 2.80, 0.92, "4. 自生成分布蒸馏 (DeSTA2.5 / DiVA)\n用基座自身对音频转写的回答作目标，\n彻底消除风格与分布偏移", TINTS["plum"], PALETTE["plum"]),
        (3.32, 0.38, 2.80, 0.92, "5. 激活调优 (SALMONN Activation)\n注入长短多任务指令提示，\n打破对短句 ASR 的任务过拟合", TINTS["rust"], PALETTE["rust"]),
    ]
    for dx, dy, dw, dh, dtxt, dfc, dec in defenses:
        draw_box(ax, dx, dy, dw, dh, dtxt, fc=dfc, ec=dec, lw=0.95, fontsize=6.9, linespacing=1.32)

    # Bottom Right: Emilia-Pipe + Lhotse DynamicCutSampler + varlen packing
    draw_box(ax, 6.50, 0.20, 6.12, 2.74, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.15, rounding=0.10)
    draw_box(ax, 6.66, 2.48, 5.80, 0.34, "(c) 百万小时数据清洗与 Lhotse + FlashAttention varlen 零填充打包",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 6.68, 1.54, 1.70, 0.80, "Emilia-Pipe / YODAS\nVAD→日志→分离\n" + r"$\mathrm{DNSMOS} \geq 3.0$→ASR",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=6.9)
    draw_box(ax, 8.70, 1.54, 1.70, 0.80, "Lhotse DynamicCut\n+ WebDataset\n按秒长动态分桶",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.9)
    draw_box(ax, 10.72, 1.54, 1.72, 0.80, "FlashAttn varlen\n拼紧一维序列 +\ncu_seqlens 防串音",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.9)
    draw_arrow(ax, (8.42, 1.94), (8.66, 1.94), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (10.44, 1.94), (10.68, 1.94), color=PALETTE["ink"], lw=1.35)

    # Visual packed sequence bar with cu_seqlens offset markers
    draw_box(ax, 6.68, 0.38, 5.76, 1.00, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, rounding=0.06)
    ax.text(6.80, 1.20, r"打包后紧凑张量 $(T_{\mathrm{total}}, D)$：零无效 <pad> 浪费，cu_seqlens 严格隔离样本块注意力",
            ha="left", va="center", fontsize=6.85, color=PALETTE["muted"])
    segs = [
        (6.82, 1.34, "样本 1 (3.2 s)", TINTS["blue"], PALETTE["blue"]),
        (8.20, 1.84, "样本 2 (4.8 s)", TINTS["teal"], PALETTE["teal"]),
        (10.08, 1.14, "样本 3 (2.4 s)", TINTS["ochre"], PALETTE["ochre"]),
        (11.26, 1.04, "样本 4", TINTS["plum"], PALETTE["plum"]),
    ]
    for sx, sw, slbl, sfc, sec in segs:
        draw_box(ax, sx, 0.66, sw, 0.36, slbl, fc=sfc, ec=sec, lw=0.85, fontsize=6.75, rounding=0.04)

    # cu_seqlens boundary ticks cleanly below packed bar
    ticks = [
        (6.82, r"$0$", "left"),
        (8.18, r"$L_1$", "center"),
        (10.06, r"$L_{1:2}$", "center"),
        (11.24, r"$L_{1:3}$", "center"),
        (12.30, r"$T_{\mathrm{total}}$", "right"),
    ]
    for tx, tlbl, tha in ticks:
        ax.plot([tx, tx], [0.58, 0.64], color=PALETTE["slate"], lw=0.9, zorder=5)
        ax.text(tx, 0.49, tlbl, ha=tha, va="center", fontsize=6.4, color=PALETTE["slate"])

    return save_concept_png(fig, FIG_DIR / "fig122_concept_five_stage_training.png")


def make_fig123_concept_audio_rl_taxonomy() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.1), (0, 12.8), (0, 6.1),
        "音频强化学习与偏好优化算法全景谱系（离线偏好 vs. 在线 RLVR vs. 可微 token DiffRO）",
    )

    # Left column: Offline Preference Family
    draw_box(ax, 0.20, 0.24, 3.88, 5.58, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.32, 3.60, 0.38, "主干一：离线静态偏好优化族",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)
    ax.text(2.14, 5.10, "无需在线采样 · 实现简洁 · 受制离线分布", ha="center", va="center", fontsize=7.25, color=PALETTE["blue"])

    draw_box(ax, 0.38, 3.98, 3.52, 0.94,
             "DPO（直接偏好优化）\n"
             + r"利用 Gibbs 闭式解精确消去配分函数 $Z(x)$" + "\n"
             "代表：Tango 2 (Diffusion-DPO)、Emo-DPO",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.15)
    draw_box(ax, 0.38, 2.86, 3.52, 0.94,
             "SimPO（长度归一化无参考边际）\n"
             "省去冻结参考模型显存，按长度归一化对数概率\n"
             "抑制“越说越长”的长度偏置",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.15)
    draw_box(ax, 0.38, 1.74, 3.52, 0.94,
             "KTO / CRPO（非成对好坏信号）\n"
             "单条音频点赞/点踩即可优化，适合大规模\n"
             "语音合成与音效 CLAP 自动打分构对",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.15)
    draw_box(ax, 0.38, 0.42, 3.52, 1.14,
             "核心局限：\n• 偏好对固定于离线数据集，难以持续探索\n• 缺少实时声学可验证裁判，易受标注噪声\n  与长度捷径制约",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.1, ha="left", pad_x=0.10)

    # Middle column: Online Verifiable RL (RLVR)
    draw_box(ax, 4.38, 0.24, 4.18, 5.58, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 4.52, 5.32, 3.90, 0.38, "主干二：在线可验证强化学习族 (RLVR)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)
    ax.text(6.47, 5.10, "在线组采样 + 客观验证器 · 突破离线天花板", ha="center", va="center", fontsize=7.25, color=PALETTE["teal"])

    draw_box(ax, 4.56, 3.98, 3.82, 0.94,
             "GRPO（群体相对策略优化）\n"
             + r"组内标准化优势 $A_j$ + Schulman 非负 $k_3$ KL" + "\n"
             "省去 Critic 网络（R1-AQA / Hibiki-Zero）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15)
    draw_box(ax, 4.56, 2.86, 3.82, 0.94,
             "GSPO（群体序列策略优化，arXiv:2507.18071）\n"
             + r"用长度归一化序列几何均值比率 $s_j(\theta)$" + "\n"
             "根治 MoE 路由切换导致的 token 级 RL 震荡",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15)
    draw_box(ax, 4.56, 1.74, 3.82, 0.94,
             "音频专项增强：DuplexPO & MGRD\n"
             "• DuplexPO：动态关键窗掩码解耦何时说/说什么\n"
             "• MGRD：声学锚定过滤，治愈音频 CoT 倒置扩展",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.15)
    draw_box(ax, 4.56, 0.42, 3.82, 1.14,
             "关键隐患与工程对策：\n"
             + r"• 零方差坍塌 $P = p^G + (1-p)^G$ → 动态难度采样" + "\n"
             "• 多卡训推内存：ms-swift / verl-omni 异步编排\n"
             "  （注意 ZeRO-3 需设 ENABLE_AUDIO_OUTPUT=0）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.05, ha="left", pad_x=0.10)

    # Right column: Differentiable Token RL (DiffRO) with dedicated left backprop channel (zero overlap!)
    draw_box(ax, 8.86, 0.24, 3.74, 5.58, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 9.00, 5.32, 3.46, 0.38, "主干三：可微 token 优化 (DiffRO)",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)
    ax.text(10.73, 5.10, "直通 Gumbel-Softmax · 梯度直穿离散 token", ha="center", va="center", fontsize=7.25, color=PALETTE["rust"])

    # Shifted forward flow boxes (x=9.76..12.44) leaving dedicated left gutter x=8.96..9.72
    draw_box(ax, 9.76, 4.18, 2.68, 0.72, "TTS / Audio LM 输出 logits\n25 Hz 离散语音 token 分布",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.1)
    draw_box(ax, 9.76, 3.04, 2.68, 0.80, "直通 Gumbel-Softmax (STE)\n前向：硬离散 One-Hot token\n反向：平滑可微软概率梯度",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=7.05)
    draw_box(ax, 9.76, 1.84, 2.68, 0.86, "冻结多任务 token 级奖励器\n直接在 25 Hz token 域评估\nASR 清晰度 / SER / SQA",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=0.95, fontsize=7.05)

    draw_arrow(ax, (11.10, 4.14), (11.10, 3.88), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (11.10, 3.00), (11.10, 2.74), color=PALETTE["ink"], lw=1.35)

    # Clean orthogonal gradient bypass in the dedicated left gutter (never crosses any box border!)
    ax.plot([9.72, 9.26, 9.26], [2.27, 2.27, 4.54], color=PALETTE["rust"], lw=1.65, ls="--", zorder=5)
    draw_arrow(ax, (9.26, 4.54), (9.72, 4.54), color=PALETTE["rust"], lw=1.65, ls="--", zorder=5)
    ax.text(9.26, 3.44, "梯度\n直传\n(跳过\n声码器)", ha="center", va="center", fontsize=6.5, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.14", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=0.65), zorder=6)

    draw_box(ax, 9.02, 0.42, 3.42, 1.20,
             "核心突破（CosyVoice 3, arXiv:2507.05911）：\n"
             "• 完全跳过耗时的声码器波形解码！\n"
             "• 相比黑盒 REINFORCE 采样，梯度方差\n  骤降，低成本直接优化语音可懂度与韵律",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.0, ha="left", pad_x=0.10)

    return save_concept_png(fig, FIG_DIR / "fig123_concept_audio_rl_taxonomy.png")


def make_fig124_concept_duplexpo_mgrd_windows() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.1), (0, 12.8), (0, 6.1),
        "DuplexPO 动态关键窗口掩码解耦（时间轴）与 MGRD 声学锚定拒绝筛选（轨迹轴）",
    )

    # Left panel (a): DuplexPO FCDR temporal gating
    draw_box(ax, 0.18, 0.22, 6.12, 5.64, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10, zorder=1)
    draw_box(ax, 0.34, 5.36, 5.80, 0.38, "(a) DuplexPO（arXiv:2607.07148）：时间轴手术掩码解耦",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, zorder=3)

    ax.text(0.42, 5.08, "痛点：若用全局打断奖励更新所有时间步，会严重损伤语义推理与知识回答！",
            ha="left", va="center", fontsize=7.25, color=PALETTE["rust"])

    # Shaded critical window highlight strictly aligned with middle segment (x=2.58..4.26, visibly above panel bg!)
    rect_win = Rectangle((2.58, 2.76), 1.68, 1.94, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"],
                         lw=1.35, ls="--", alpha=0.85, zorder=2)
    ax.add_patch(rect_win)
    ax.text(3.42, 4.76, "关键打断窗口（梯度手术区）", ha="center", va="center", fontsize=6.7, color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.8), zorder=6)

    # Timeline tracks
    ax.text(0.40, 4.28, "用户通道", ha="left", va="center", fontsize=7.25, color=PALETTE["blue"])
    draw_box(ax, 1.32, 4.10, 1.20, 0.36, "静音", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.8, fontsize=7.0, rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 4.10, 1.56, 0.36, "用户抢话打断！", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.1, rounding=0.04, zorder=4)
    draw_box(ax, 4.32, 4.10, 1.76, 0.36, "静音等待系统回答", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.8, fontsize=7.0, rounding=0.04, zorder=4)

    ax.text(0.40, 3.66, "系统通道", ha="left", va="center", fontsize=7.25, color=PALETTE["teal"])
    draw_box(ax, 1.32, 3.48, 1.20, 0.36, "语义主体回答", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 3.48, 1.56, 0.36, "退让收声 <sil>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.1, rounding=0.04, zorder=4)
    draw_box(ax, 4.32, 3.48, 1.76, 0.36, "新回答语义主体", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.04, zorder=4)

    ax.text(0.40, 3.04, "FCDR 掩码", ha="left", va="center", fontsize=7.25, color=PALETTE["rust"])
    draw_box(ax, 1.32, 2.86, 1.20, 0.36, r"$m_t = 0$（屏蔽）", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=6.85, text_color=PALETTE["muted"], rounding=0.04, zorder=4)
    draw_box(ax, 2.64, 2.86, 1.56, 0.36, r"$m_t = 1$（仅此优化）", fc=PALETTE["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=6.95, text_color="#FFFFFF", rounding=0.04, zorder=4)
    draw_box(ax, 4.32, 2.86, 1.76, 0.36, r"$m_t = 0$（屏蔽保护）", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=6.85, text_color=PALETTE["muted"], rounding=0.04, zorder=4)

    # Explicit time axis underneath tracks
    draw_arrow(ax, (1.32, 2.62), (6.08, 2.62), color=PALETTE["slate"], lw=1.0, style="-|>,head_length=4.2,head_width=2.4")
    ax.text(1.94, 2.52, "零梯度污染", ha="center", va="center", fontsize=6.35, color=PALETTE["muted"])
    ax.text(3.42, 2.52, "时机策略梯度更新", ha="center", va="center", fontsize=6.45, color=PALETTE["rust"])
    ax.text(5.18, 2.52, "保住推理能力", ha="center", va="center", fontsize=6.35, color=PALETTE["muted"])
    ax.text(6.14, 2.62, r"$t$", ha="left", va="center", fontsize=7.2, color=PALETTE["slate"])

    draw_box(ax, 0.40, 1.36, 5.68, 1.00,
             "关键窗口掩码解耦机制（FCDR）：\n"
             + r"• 将「何时说/何时停（时机控制）」严格限定于轮次转换与打断关键窗 ($m_t = 1$)" + "\n"
             + r"• 语义主体区间 ($m_t = 0$) 屏蔽时序奖励梯度，完全保住知识推理能力" + "\n"
             "• 实测成果：抢话退让率跃升至 98.7%–100%，且语义评测零退化",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.15, ha="left", pad_x=0.11)

    draw_box(ax, 0.40, 0.38, 5.68, 0.84,
             "核心启发（时间轴信用分配）：\n"
             "把 10 毫秒级交互节拍与长程语言推理拆开做梯度手术，杜绝全局标量奖励污染主体权重。",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.2, ha="left", pad_x=0.11)

    # Right panel (b): MGRD Modality-Grounded Reasoning Distillation
    draw_box(ax, 6.52, 0.22, 6.10, 5.64, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.68, 5.36, 5.78, 0.38, "(b) MGRD（Step-Audio-R1, arXiv:2511.15848）：轨迹轴声学锚定",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    ax.text(6.74, 5.08, "痛点：普通音频 CoT 越长越错（倒置扩展）——模型退化成「先转写后猜字」的文本代理！",
            ha="left", va="center", fontsize=7.15, color=PALETTE["rust"])

    # Candidate trajectories branching from Audio Input (with mini waveform icon)
    draw_box(ax, 6.74, 2.94, 1.46, 1.56, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.07)
    ax.text(7.47, 3.92, "输入音频\n含反讽语调\n+ 背景警笛\n+ 说话人重音",
            ha="center", va="center", fontsize=7.05, color=PALETTE["ink"], linespacing=1.32, zorder=5)
    xs_in = np.linspace(6.90, 8.04, 60)
    ys_in = 3.16 + 0.11 * np.sin(28 * xs_in) * np.exp(-3.2 * (xs_in - 7.47) ** 2)
    ax.plot(xs_in, ys_in, color=PALETTE["blue"], lw=1.05, zorder=5)

    # Top trajectory: STT shortcut (rejected)
    draw_box(ax, 8.62, 3.94, 2.34, 0.78, "候选轨迹 A（文本代理 STT）\n“文字说‘真棒’，所以是正面情绪”\n丢弃物理声学 → 倒置扩展",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, ls="--", fontsize=6.9)
    # Bottom trajectory: ATT acoustic-grounded (accepted)
    draw_box(ax, 8.62, 2.74, 2.34, 0.86, "候选轨迹 B（声学锚定 ATT）\n“基频尾音拉长拖沓且伴冷笑，\n语义与韵律冲突 → 实为反讽”",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=6.9)

    draw_arrow(ax, (8.24, 3.96), (8.58, 4.30), color=PALETTE["rust"], lw=1.3, ls="--")
    draw_arrow(ax, (8.24, 3.44), (8.58, 3.16), color=PALETTE["teal"], lw=1.45)

    # Gate boxes on right with crisp vector X and checkmark badges (zero raw [X]/[OK]!)
    draw_box(ax, 11.34, 3.98, 1.12, 0.70, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, rounding=0.06)
    ax.add_patch(Circle((11.90, 4.49), 0.12, fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, zorder=5))
    ax.plot([11.84, 11.96], [4.43, 4.55], color=PALETTE["rust"], lw=1.35, zorder=6)
    ax.plot([11.84, 11.96], [4.55, 4.43], color=PALETTE["rust"], lw=1.35, zorder=6)
    ax.text(11.90, 4.18, "MGRD 门控\n剔除丢弃", ha="center", va="center", fontsize=6.8, color=PALETTE["rust"], linespacing=1.22, zorder=5)

    draw_box(ax, 11.34, 2.82, 1.12, 0.72, "", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.06)
    ax.add_patch(Circle((11.90, 3.35), 0.12, fc="#FFFFFF", ec="#FFFFFF", lw=0.8, zorder=5))
    ax.plot([11.83, 11.89, 11.97], [3.35, 3.29, 3.41], color=PALETTE["teal"], lw=1.45, zorder=6)
    ax.text(11.90, 3.03, "MGRD 放行\n入库 RL", ha="center", va="center", fontsize=6.8, color="#FFFFFF", linespacing=1.22, zorder=5)

    draw_arrow(ax, (11.00, 4.33), (11.30, 4.33), color=PALETTE["rust"], lw=1.3)
    draw_arrow(ax, (11.00, 3.18), (11.30, 3.18), color=PALETTE["teal"], lw=1.45)

    draw_box(ax, 6.74, 1.36, 5.70, 1.00,
             "模态锚定拒绝筛选与迭代强化学习：\n"
             "• 过滤门槛：剔除仅靠纯文本转写即可答对或未引用真实声学证据的伪思维链\n"
             "• 迭代进化：仅用通过声学锚定核验的 ATT 轨迹做 SFT 蒸馏 + 在线 RLVR\n"
             "• 实测成果：彻底扭转倒置扩展，Big-Bench Audio S2T 准确率达 98.7%",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.15, ha="left", pad_x=0.11)

    draw_box(ax, 6.74, 0.38, 5.70, 0.84,
             "核心启发（轨迹样本轴信用分配）：\n"
             "信用分配必须锚定物理声学因果；粗放结果奖励必诱发跨模态捷径或能力互损。",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.2, ha="left", pad_x=0.11)

    return save_concept_png(fig, FIG_DIR / "fig124_concept_duplexpo_mgrd_windows.png")


# ---------------------------------------------------------------------------
# Chapter 12 Concept Diagrams: fig125 .. fig127
# ---------------------------------------------------------------------------

def make_fig125_concept_disaggregated_serving() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.8), (0, 12.8), (0, 6.8),
        "全模态多阶段解耦 Serving（Thinker–Talker–Code2Wav）与 VoxServe GPU SM 空间切分架构",
    )

    # Top panel (a): Disaggregated 3-Stage Serving (vLLM-Omni / SGLang-Omni)
    draw_box(ax, 0.18, 3.60, 12.44, 2.98, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 6.10, 12.12, 0.36, "(a) 多阶段解耦 Serving 拓扑（vLLM-Omni / SGLang-Omni 异步张量面与前缀缓存）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)

    # Prefix Cache + Audio/Vision Enc
    draw_box(ax, 0.38, 4.34, 2.24, 1.56,
             "控制面与前置编码\n• AuT / ViT 流式编码\n• Radix / 前缀 KV 缓存\n  复用系统提示与音色锚点",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, fontsize=7.15)

    # Stage 1 Thinker
    draw_box(ax, 3.06, 4.34, 2.50, 1.56,
             "Stage 1 · Thinker 实例池\n• MoE 大骨干 (30B-A3B)\n• 算力密集 (Prefill / 大 Batch)\n"
             + r"• 异步吐出文本 + 隐状态 $h_t$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.2)

    # Async Tensor Bus badge cleanly above arrow
    draw_box(ax, 5.79, 5.34, 0.94, 0.44, "零拷贝\nSHM/NCCL", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.6)

    # Stage 2 Talker
    draw_box(ax, 6.96, 4.34, 2.50, 1.56,
             "Stage 2 · Talker 实例池\n• 轻量 MTP AR (3B-A0.3B)\n• 显存带宽密集 (12.5 Hz)\n• 持续吐出多码本离散流",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.2)

    # Stage 3 Code2Wav
    draw_box(ax, 9.90, 4.34, 2.52, 1.56,
             "Stage 3 · Code2Wav 声码\n• 因果卷积 / CUDA-Graph\n• 严实时流式 PCM 播音\n"
             + r"• SGLang-Omni $\mathrm{RTF} = 0.0513$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.2)

    draw_arrow(ax, (2.66, 5.12), (3.02, 5.12), color=PALETTE["ink"], lw=1.45)
    draw_arrow(ax, (5.60, 5.04), (6.92, 5.04), color=PALETTE["ochre"], lw=1.7)
    draw_arrow(ax, (9.50, 5.12), (9.86, 5.12), color=PALETTE["rust"], lw=1.45)

    # Bottom metric banner inside top panel
    draw_box(ax, 0.38, 3.74, 12.04, 0.44,
             r"实测解耦收益：vLLM-Omni 将 Qwen3-Omni 单 A100 TTFA 从 426 s 压至 1.16 s（Qwen3-TTS H100 达 64 ms）；35–50 路 FP8 并发边际算力仅 \$0.004–\$0.006/min",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.15, text_color=PALETTE["teal"])

    # Bottom panel (b): VoxServe SM Spatial Partitioning on 1x H100 — TRUE 132-SM VISUAL TILE GRID!
    draw_box(ax, 0.18, 0.18, 12.44, 3.22, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 2.92, 12.12, 0.36, "(b) VoxServe（arXiv:2602.00269）：单卡 H100 (132 SM) 空间切分 + 满卡紧急车道隔离尾延迟",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    # Left H100 GPU die container
    draw_box(ax, 0.38, 0.34, 7.78, 2.42, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.1, rounding=0.08)
    ax.text(4.27, 2.59, "1× NVIDIA H100 GPU 硬件硅片 · 132 Streaming Multiprocessors（4 × 33 SM 阵列空间隔离）",
            ha="center", va="center", fontsize=7.35, color=PALETTE["ink"])

    # Full-GPU Urgent Lane top spanning bracket across all 132 SMs
    ax.plot([0.56, 0.56, 7.98, 7.98], [2.23, 2.34, 2.34, 2.23], color=PALETTE["plum"], lw=1.0, ls="--", zorder=4)
    ax.text(4.27, 2.34, "满卡紧急车道（Full-GPU Urgent Lane · 132 SMs 尾延迟抢占兜底）",
            ha="center", va="center", fontsize=6.6, color=PALETTE["plum"],
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none"), zorder=5)

    # 100 blue SMs frame + actual 4x25 = 100 individual SM tiles
    draw_box(ax, 0.56, 1.00, 5.28, 1.16, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.06, zorder=3)
    for row in range(4):
        for col in range(25):
            tx = 0.64 + col * 0.206
            ty = 1.08 + row * 0.256
            ax.add_patch(Rectangle((tx, ty), 0.164, 0.204, facecolor="#3A75AB", edgecolor="#1F5A92", lw=0.45, zorder=4))

    # Crisp hardware partition boundary wall between 100 SMs and 32 SMs
    ax.plot([6.00, 6.00], [0.94, 2.20], color=PALETTE["ochre"], lw=1.8, ls="--", zorder=5)

    # 32 terracotta SMs frame + actual 4x8 = 32 individual SM tiles (identical tile aspect ratio!)
    draw_box(ax, 6.16, 1.00, 1.82, 1.16, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.06, zorder=3)
    for row in range(4):
        for col in range(8):
            tx = 6.265 + col * 0.206
            ty = 1.08 + row * 0.256
            ax.add_patch(Rectangle((tx, ty), 0.164, 0.204, facecolor="#CE6245", edgecolor="#B84A2E", lw=0.45, zorder=4))

    # Concise partition labels neatly beneath each SM tile block
    draw_box(ax, 0.56, 0.44, 5.28, 0.46,
             "100 SMs（75.8%）· Prefill / Thinker (LM) 批处理车道\n大批量并行榨干 Tensor Core，彻底消除对音频帧的排头阻塞",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=6.9, rounding=0.05)
    draw_box(ax, 6.16, 0.44, 1.82, 0.46,
             "32 SMs（24.2%）专享\n实时 Talker / 声码 (80 ms)",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.75, rounding=0.05)

    # Right summary card with proportional mini SLO throughput bars
    draw_box(ax, 8.34, 0.34, 4.08, 2.42, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, rounding=0.08)
    ax.text(10.38, 2.57, "200 ms TTFA 严苛 SLO 实测吞吐（单 H100）",
            ha="center", va="center", fontsize=7.45, color=PALETTE["plum"])

    # Mini proportional horizontal bar chart inside right card (max = 50 req/s -> bar width 2.20)
    bar_specs = [
        (2.14, "VoxServe 90%", 48.0, PALETTE["teal"], "48 req/s"),
        (1.78, "VoxServe 99%", 44.0, PALETTE["blue"], "44 req/s"),
        (1.42, "常规 99% (对照)", 12.0, PALETTE["rust"], "12 req/s"),
    ]
    for by, blbl, bval, bcol, btxt in bar_specs:
        ax.text(8.46, by + 0.10, blbl, ha="left", va="center", fontsize=6.7, color=PALETTE["ink"])
        bw = 2.02 * (bval / 50.0)
        ax.add_patch(Rectangle((9.66, by), 2.02, 0.21, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.6, zorder=4))
        ax.add_patch(Rectangle((9.66, by), bw, 0.21, facecolor=bcol, edgecolor=bcol, lw=0.5, zorder=5))
        ax.text(11.74, by + 0.10, btxt, ha="left", va="center", fontsize=6.7, color=bcol)

    draw_box(ax, 8.48, 0.46, 3.80, 0.82,
             "• 99% 长尾吞吐较无 SM 隔离提升 3.67×（90% 提升 1.5×）\n"
             "• 失衡 116/16 SM 致声码器饥饿跌至 34 req/s\n"
             "• CUDA Green Contexts 硬隔离消除 Prefill 抢占抖动",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.8, fontsize=6.7, ha="left", pad_x=0.09, linespacing=1.34)

    return save_concept_png(fig, FIG_DIR / "fig125_concept_disaggregated_serving.png")


def make_fig126_concept_hetero_quant_3subsystems() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "全模态模型三子系统异构量化灵敏度谱与安全精度边界（词义盲点与 T-Mimi 铁律）",
    )

    # Top scale bar showing 5 precision columns
    draw_box(ax, 0.20, 5.26, 12.40, 0.64, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.08)
    ax.text(0.40, 5.58, "量化精度梯度：", ha="left", va="center", fontsize=8.2, color=PALETTE["ink"])
    precs = [
        (2.36, "FP32 基准", TINTS["teal"], PALETTE["teal"]),
        (4.42, "BF16 / FP16", TINTS["teal"], PALETTE["teal"]),
        (6.48, "FP8 / INT8", TINTS["blue"], PALETTE["blue"]),
        (8.54, "W4A8 / 6-bit", TINTS["ochre"], PALETTE["ochre"]),
        (10.60, "全 W4A4 / INT4", TINTS["rust"], PALETTE["rust"]),
    ]
    for idx, (px, plbl, pfc, pec) in enumerate(precs):
        draw_box(ax, px, 5.38, 1.74, 0.40, plbl, fc=pfc, ec=pec, lw=1.0, fontsize=7.45, rounding=0.06)
        if idx < 4:
            draw_arrow(ax, (px + 1.78, 5.58), (precs[idx + 1][0] - 0.04, 5.58), color=PALETTE["slate"], lw=1.25)

    # Subtle vertical column alignment guides connecting precision header down through all 3 lanes
    for gx in [4.26, 6.32, 8.38, 10.44]:
        ax.plot([gx, gx], [0.54, 5.22], color=PALETTE["line"], lw=0.75, ls=":", zorder=1)

    # 3 Subsystem Horizontal Lanes snapped strictly to column boundaries (x=8.38 or x=6.32 cliff)
    lanes = [
        (
            3.66, "子系统 1：LLM 骨干\n(Thinker / 对话主干)",
            PALETTE["blue"], 8.38,
            2.36, 5.90, "安全区：FP8 / INT8 / W4A16\n文本推理与 ASR 词错率基本无损",
            8.50, 3.92,
            "高危警示：词义盲点 (arXiv:2609.26823)\n"
            "Qwen2-Audio 6-bit 翻译反升 +2.36 chrF，\n"
            "但 RAVDESS 情感暴跌 -3.91 pp (4-bit -10 pp)！",
        ),
        (
            2.10, "子系统 2：音频编码器\n(Whisper / Conformer / AuT)",
            PALETTE["teal"], 10.44,
            2.36, 7.96, "安全区：BF16 / W4A8 / Dynamic INT8\n" + r"保留声学激活离群值动态范围（高峰度 $\kappa$）",
            10.56, 1.86,
            "警戒红区：全 W4A4 / NF4\n"
            "激活峰值被硬截断，洁净集\n"
            "看似尚可，但嘈杂环境与\n"
            "口音集 WER 急剧飙升！",
        ),
        (
            0.54, "子系统 3：Codec 与声码器\n(Mimi / Code2Wav / DiT)",
            PALETTE["rust"], 6.32,
            2.36, 3.84, "强制安全区：内层 INT8 +\n末两层与线性波形头锁死 FP32",
            6.44, 5.98,
            "绝对禁区：严禁粗暴全 4-bit QAT！（Meta T-Mimi, arXiv:2601.20094）\n"
            "全 INT4 令 PESQ 从 3.21 惨崩至 2.32（金属底噪与爆音）；\n"
            "混合精度保住 PESQ 3.16，且 Galaxy S22 80 ms 块仅 4.4 ms (快 9.6×)！",
        ),
    ]

    for ly, lname, lec, cliff_x, sx, sw, stxt, rx, rw, rtxt in lanes:
        draw_box(ax, 0.20, ly, 12.40, 1.38, "", fc=PALETTE["bg"], ec=lec, lw=1.15, rounding=0.08, zorder=2)
        draw_box(ax, 0.34, ly + 0.14, 1.88, 1.10, lname, fc=lec, ec=lec, lw=0.8, fontsize=7.5, text_color="#FFFFFF", rounding=0.06, zorder=4)
        draw_box(ax, sx, ly + 0.14, sw, 1.10, stxt, fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.25, zorder=4)
        draw_box(ax, rx, ly + 0.14, rw, 1.10, rtxt, fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.05, ha="left", pad_x=0.11, zorder=4)
        # Bold vertical precision-cliff marker on each lane boundary
        ax.plot([cliff_x, cliff_x], [ly + 0.08, ly + 1.30], color=PALETTE["rust"], lw=2.0, ls="--", zorder=5)

    ax.text(6.40, 0.22,
            r"工程验收铁律（评测红线 #4）：量化放行必须强制加跑副语言情感 + 声调 $f_0$ + 4–8 kHz 擦音三类伪影探针，严禁只看文本 WER / BLEU！",
            ha="center", va="center", fontsize=7.55, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig126_concept_hetero_quant_3subsystems.png")


def make_fig127_concept_llamacpp_omni_sliding_kv() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "llama.cpp-omni 五 GGUF 拆分、三线程异步队列与 4000/3500 滑动 KV + RoPE 后缀平移",
    )

    # Panel (a): 5-GGUF Heterogeneous Split
    draw_box(ax, 0.18, 0.22, 3.62, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.32, 5.44, 3.34, 0.36, "(a) 五 GGUF 异构量化拆分",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    ggufs = [
        (4.52, "1. vision_vit.gguf", "CoreML ANE 卸载 · F16", TINTS["plum"], PALETTE["plum"]),
        (3.58, "2. audio_enc.gguf", "声学前端防失真 · F16 / Q8_0", TINTS["teal"], PALETTE["teal"]),
        (2.64, "3. llm_backbone.gguf", "显存压缩主力 · Q4_K_M", TINTS["blue"], PALETTE["blue"]),
        (1.70, "4. tts_talker.gguf", "韵律敏感保护 · Q8_0", TINTS["ochre"], PALETTE["ochre"]),
        (0.76, "5. token2wav.gguf", "波形末层禁低比特 · F16 / F32", TINTS["rust"], PALETTE["rust"]),
    ]
    for gy, gname, gspec, gfc, gec in ggufs:
        draw_box(ax, 0.36, gy, 3.26, 0.76, f"{gname}\n{gspec}", fc=gfc, ec=gec, lw=1.0, fontsize=7.25)
    ax.text(1.99, 0.44, "逐模块精准选比特，杜绝一刀切崩音", ha="center", va="center", fontsize=7.1, color=PALETTE["muted"])

    # Panel (b): 3-Thread Async Pipeline Queue + Mini Pipelined Overlap Strip
    draw_box(ax, 4.02, 0.22, 4.08, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 4.16, 5.44, 3.80, 0.36, "(b) 三线程异步无锁流水线队列",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 4.24, 4.54, 3.64, 0.74,
             "Thread 1 · 多模态 Prefill & LLM 主干\n消费视听特征，产出流式文本切片\n" + r"单轮耗时 $\approx 240$ ms",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.15)
    draw_box(ax, 4.86, 3.88, 2.40, 0.34, "无锁环形队列 Q1（文本切片）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=6.9, rounding=0.05)
    draw_box(ax, 4.24, 2.82, 3.64, 0.74,
             "Thread 2 · 流式 TTS Talker\n将文本切片转为离散语音码本\n" + r"单轮耗时 $\approx 140$ ms",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.15)
    draw_box(ax, 4.86, 2.16, 2.40, 0.34, "无锁环形队列 Q2（音频 token）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=6.9, rounding=0.05)
    draw_box(ax, 4.24, 1.10, 3.64, 0.74,
             "Thread 3 · Token2Wav 声码播放\n因果波形还原并送入声卡\n" + r"单轮耗时 $\approx 110$ ms",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.15)

    draw_arrow(ax, (6.06, 4.50), (6.06, 4.25), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.06, 3.84), (6.06, 3.59), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.06, 2.78), (6.06, 2.53), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.06, 2.12), (6.06, 1.87), color=PALETTE["ink"], lw=1.3)

    # Mini 3-thread pipelined Gantt proof box at bottom of Panel (b)
    draw_box(ax, 4.24, 0.34, 3.64, 0.66, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, rounding=0.05)
    ax.text(4.32, 0.86, "T1", ha="left", va="center", fontsize=5.8, color=PALETTE["blue"], zorder=5)
    ax.text(4.32, 0.71, "T2", ha="left", va="center", fontsize=5.8, color=PALETTE["teal"], zorder=5)
    ax.text(4.32, 0.56, "T3", ha="left", va="center", fontsize=5.8, color=PALETTE["rust"], zorder=5)
    gantt_bars = [
        (4.56, 0.80, 0.78, PALETTE["blue"]), (5.38, 0.80, 0.78, PALETTE["blue"]), (6.20, 0.80, 0.78, PALETTE["blue"]),
        (5.38, 0.65, 0.46, PALETTE["teal"]), (6.20, 0.65, 0.46, PALETTE["teal"]), (7.02, 0.65, 0.46, PALETTE["teal"]),
        (5.88, 0.50, 0.36, PALETTE["rust"]), (6.70, 0.50, 0.36, PALETTE["rust"]), (7.46, 0.50, 0.34, PALETTE["rust"]),
    ]
    for gx, gy, gw, gcol in gantt_bars:
        ax.add_patch(Rectangle((gx, gy), gw, 0.11, facecolor=gcol, edgecolor=gcol, alpha=0.85, zorder=4))
    ax.text(6.06, 0.41, "串行 490 ms → 流水重叠稳态 max = 240 ms（M4 Max <650 ms）",
            ha="center", va="center", fontsize=6.4, color=PALETTE["teal"], zorder=5)

    # Panel (c): 4000 / 3500 Sliding KV Cache + RoPE Suffix Shift
    draw_box(ax, 8.32, 0.22, 4.30, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.2, rounding=0.10, zorder=1)
    draw_box(ax, 8.46, 5.44, 4.02, 0.36, "(c) 4000 / 3500 双水位滑动 KV + RoPE 平移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, zorder=3)

    # Before eviction bar
    ax.text(8.52, 5.14, "1. 触达高水位（4000 token）：触发驱逐", ha="left", va="center", fontsize=7.3, color=PALETTE["ink"])
    draw_box(ax, 8.52, 4.46, 0.82, 0.52, "锚点 Sink\n" + r"$[0, S)$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.8, rounding=0.04, zorder=4)
    draw_box(ax, 9.38, 4.46, 0.96, 0.52, "最旧窗口\n驱逐 500 token", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, ls="--", fontsize=6.65, text_color=PALETTE["rust"], rounding=0.04, zorder=4)
    draw_box(ax, 10.38, 4.46, 2.04, 0.52, "保留近期后缀历史\n" + r"$[S+500,\, 4000)$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.85, rounding=0.04, zorder=4)

    # Visual RoPE shift trapezoid + correspondence guides (clean empty corridor y=3.50..4.44, ZERO text collision!)
    shift_poly = Polygon([(10.38, 4.44), (12.42, 4.44), (11.42, 3.48), (9.38, 3.48)],
                         facecolor=TINTS["teal"], edgecolor="none", alpha=0.80, zorder=2)
    ax.add_patch(shift_poly)
    ax.plot([8.93, 8.93], [4.42, 3.50], color=PALETTE["blue"], lw=1.1, ls=":", zorder=4)
    draw_arrow(ax, (10.38, 4.42), (9.42, 3.50), color=PALETTE["rust"], lw=1.35, ls="--",
               style="-|>,head_length=4.5,head_width=2.6", zorder=5)
    draw_arrow(ax, (12.42, 4.42), (11.46, 3.50), color=PALETTE["rust"], lw=1.35, ls="--",
               style="-|>,head_length=4.5,head_width=2.6", zorder=5)
    ax.text(10.92, 3.96, r"清除旧块 + RoPE 左移 $-500$", ha="center", va="center", fontsize=6.9, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.75), zorder=6)

    # After eviction + RoPE shift bar (caption cleanly below bar at y=2.76!)
    draw_box(ax, 8.52, 2.94, 0.82, 0.52, "锚点 Sink\n" + r"$[0, S)$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.8, rounding=0.04, zorder=4)
    draw_box(ax, 9.38, 2.94, 2.04, 0.52, "平移后无缝衔接\n" + r"新坐标 $[S,\, 3500)$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=6.85, rounding=0.04, zorder=4)
    draw_box(ax, 11.46, 2.94, 0.96, 0.52, "腾出空间\n+500 槽", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, ls=":", fontsize=6.8, rounding=0.04, zorder=4)
    ax.text(8.52, 2.74, "2. 回落至低水位（3500 token）：位置坐标连续无缝", ha="left", va="center", fontsize=7.25, color=PALETTE["teal"])

    # Implementation details card
    draw_box(ax, 8.52, 0.38, 3.90, 2.20,
             "llama.cpp-omni 关键实现要点：\n"
             + r"• 永久钉住系统提示与音色锚点 $[0, S)$，" + "\n"
             "  避免长对话遗忘人设与说话人音色\n"
             + r"• 滞回双水位（$4000 \to 3500$）避免每步" + "\n"
             "  都触发全量 KV 拷贝，平摊开销极低\n"
             "• 调用 kv_cache_seq_add(pos -= 500)\n"
             "  恢复旋转位置连续性，支持无限时长通话\n"
             "• 实测：M4 Max <650 ms / RTX 4090 <550 ms",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.95, ha="left", pad_x=0.10, linespacing=1.33)

    return save_concept_png(fig, FIG_DIR / "fig127_concept_llamacpp_omni_sliding_kv.png")


# ---------------------------------------------------------------------------
# Chapter 13 Concept Diagrams: fig128 .. fig129
# ---------------------------------------------------------------------------

def make_fig128_concept_four_eval_redlines() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "四条不可妥协的音频评测红线（上线串联闸门）与八要素同口径报告协议",
    )

    # Top: Eight-Element Same-Protocol Reporting Header
    draw_box(ax, 0.18, 4.34, 12.44, 1.84, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.70, 12.12, 0.36, "底座协议：八要素同口径评测报告规范（缺失任意一项即视为不可复现口径）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.25, text_color="#FFFFFF", rounding=0.06)

    elems = [
        (0.36, 5.06, "1. 精确模型版本与码率\n(如 Mimi 6/8/16 码本)", TINTS["blue"], PALETTE["blue"]),
        (3.42, 5.06, "2. 数据划分与文本归一化\n(锁定 Whisper Norm 规则)", TINTS["blue"], PALETTE["blue"]),
        (6.48, 5.06, "3. 严格指标定义\n(区分 SIM-o vs SIM-r)", TINTS["teal"], PALETTE["teal"]),
        (9.54, 5.06, "4. 解码与前瞻配置\n(温度、VAD 与 Lookahead)", TINTS["teal"], PALETTE["teal"]),
        (0.36, 4.44, "5. 同条件基线对照\n(人类真值 / 同脚本重跑)", TINTS["ochre"], PALETTE["ochre"]),
        (3.42, 4.44, "6. 统计聚合与 95% CI\n" + r"(微/宏平均与样本量 $N$)", TINTS["ochre"], PALETTE["ochre"]),
        (6.48, 4.44, "7. 硬件 SKU 与延迟语境\n" + r"(并发 $C$、TTFA、$\mathrm{RTF}_{\mathrm{hop}}$)", TINTS["plum"], PALETTE["plum"]),
        (9.54, 4.44, "8. 一手出处与日期戳\n(arXiv 编号、表号与快照)", TINTS["plum"], PALETTE["plum"]),
    ]
    for ex, ey, etxt, efc, eec in elems:
        draw_box(ax, ex, ey, 2.90, 0.54, etxt, fc=efc, ec=eec, lw=0.85, fontsize=7.0, rounding=0.05)

    # Bottom: 4 Serial Release Gates (Red Lines 1 -> 4)
    draw_box(ax, 0.18, 0.20, 12.44, 3.92, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    ax.text(6.40, 3.88, "上线前四道串联红线闸门（任意一道失守即否决放行！）", ha="center", va="center", fontsize=9.0, color=PALETTE["rust"])

    gates = [
        (0.36, "红线 1 · 禁跨面板比 MOS",
         "陷阱：\nACR 绝对分受范围均衡化偏置，\n同系统跨面板可凭空差 +0.83 分！",
         "强制规范：\n同组盲听并排 CMOS / MUSHRA\n或 Bradley-Terry 置信区间",
         TINTS["rust"], PALETTE["rust"]),
        (3.48, "红线 2 · 代理指标≠盲听",
         "陷阱：\nUTMOS 逼近真人秩相关反转；\nVGGish 高频盲；DEAF 裁判文本\n劫持 84%、换序翻转 52%！",
         "强制规范：\n" + r"CLAP-$\mathrm{FAD}_\infty$ + SIM-o + 双序互换" + "\n+ 100–200 条真人锚点校准",
         TINTS["ochre"], PALETTE["ochre"]),
        (6.60, "红线 3 · 流式≠因果≠实时",
         "陷阱：\n" + r"隐瞒前瞻帧或用窗长 $W$ 替代帧移" + "\n" + r"$H$ 算分母，虚假压缩 RTF $W/H$ 倍" + "\n(实测 1.14 伪装成 0.28)！",
         "强制规范：\n" + r"明示前瞻帧数、SKU 与并发 $C$，" + "\n" + r"一律按帧移算 $\mathrm{RTF}_{\mathrm{hop}} = T / H$",
         TINTS["blue"], PALETTE["blue"]),
        (9.72, "红线 4 · 强制伪影探针",
         "陷阱：\n降噪、量化与低码率编解码常现\n「WER 稳/降而情感/声调崩」\n(6-bit 情感跌 -3.91 pp)！",
         "强制规范：\n放行前必测三探针：\n" + r"副语言情感 + 声调 $f_0$ + 4–8 kHz 擦音",
         TINTS["teal"], PALETTE["teal"]),
    ]
    for i, (gx, gtag, trap, fix, fc, ec) in enumerate(gates):
        draw_box(ax, gx, 0.42, 2.70, 3.22, "", fc=fc, ec=ec, lw=1.25, rounding=0.09)
        draw_box(ax, gx + 0.08, 3.18, 2.54, 0.36, gtag, fc=ec, ec=ec, lw=0.7, fontsize=7.5, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, gx + 0.09, 1.72, 2.52, 1.34, trap, fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=6.9, ha="left", pad_x=0.09)
        draw_box(ax, gx + 0.09, 0.52, 2.52, 1.08, fix, fc=TINTS["teal"] if ec != PALETTE["teal"] else "#FFFFFF",
                 ec=PALETTE["teal"], lw=0.95, fontsize=6.9, ha="left", pad_x=0.09)
        if i < 3:
            ax_mid = (gx + 2.70 + gates[i + 1][0]) / 2.0
            draw_arrow(ax, (gx + 2.74, 2.04), (gates[i + 1][0] - 0.04, 2.04), color=PALETTE["rust"], lw=1.65)
            ax.text(ax_mid, 2.24, "PASS", ha="center", va="center", fontsize=6.1, color=PALETTE["teal"])

    return save_concept_png(fig, FIG_DIR / "fig128_concept_four_eval_redlines.png")


def make_fig129_concept_selection_decision_tree() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.6), (0, 12.8), (0, 6.6),
        "硬约束可行集过滤与多目标帕累托系统选型决策树（2026-12 生产口径）",
    )

    # Stage 1: Hard-Constraint Feasibility Gate (top banner)
    draw_box(ax, 0.20, 4.86, 12.40, 1.50, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.36, 5.88, 12.08, 0.36,
             r"第一步：硬约束可行集过滤  $\mathcal{F} = \{ x \in \mathcal{C} \mid \forall r,\, g_r(x) \leq 0 \}$（先一票否决不可行候选，不打主观加权分）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06)

    gates = [
        (0.38, "闸门 1 · 四层许可审计\n代码×权重×数据遗传×依赖\n剔除 NC / 竞业 / 停服 API", TINTS["rust"], PALETTE["rust"]),
        (3.44, "闸门 2 · 时延与实时红线\n" + r"TTFA / 端侧块耗时 / $\mathrm{RTF}_{\mathrm{hop}}$" + "\n剔除超限串行级联", TINTS["ochre"], PALETTE["ochre"]),
        (6.50, "闸门 3 · 显存/内存/驻留\n" + r"离线 $\leq 3$ GiB 或私密零上云" + "\n剔除超载模型与公有云", TINTS["blue"], PALETTE["blue"]),
        (9.56, "闸门 4 · 成本与盈亏线\n单分钟预算 + 缓存失效审计\n" + r"剔除 $\mathcal{O}(K^2)$ 失控方案", TINTS["plum"], PALETTE["plum"]),
    ]
    for gx, gtxt, gfc, gec in gates:
        draw_box(ax, gx, 4.98, 2.86, 0.80, gtxt, fc=gfc, ec=gec, lw=0.95, fontsize=7.0)
        # Subtle funnel line down from each gate to collector rail
        ax.plot([gx + 1.43, gx + 1.43], [4.84, 4.62], color=PALETTE["slate"], lw=1.05, zorder=3)

    # Collector bus & trunk arrow into Stage 2
    ax.plot([1.81, 10.99], [4.62, 4.62], color=PALETTE["slate"], lw=1.2, zorder=3)
    draw_arrow(ax, (6.40, 4.62), (6.40, 4.30), color=PALETTE["ink"], lw=1.7)

    draw_box(ax, 2.45, 3.88, 7.90, 0.38,
             r"第二步：在可行集 $\mathcal{F}$ 上提取多目标帕累托非支配前沿 $\mathcal{P}^*$，按业务场景择优拍板",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06)

    # Clean orthogonal decision-tree distribution bus into 4 scenario cards
    sc_centers = [1.69, 4.81, 7.93, 11.05]
    ax.plot([6.40, 6.40], [3.86, 3.68], color=PALETTE["teal"], lw=1.4, zorder=3)
    ax.plot([sc_centers[0], sc_centers[-1]], [3.68, 3.68], color=PALETTE["slate"], lw=1.3, zorder=3)
    for scx in sc_centers:
        draw_arrow(ax, (scx, 3.68), (scx, 3.44), color=PALETTE["slate"], lw=1.3)

    scenarios = [
        (0.20, "场景 S1 · 实时商用客服 Agent",
         r"硬约束：商用许可 · TTFA $\leq 400$ ms" + "\n" + r"成本 $\leq$ \$0.08/min · 任务 $\geq 70\%$",
         r"帕累托前沿 $\mathcal{P}^*$ 胜出：" + "\n"
         + r"• gemini-4-live (\$0.023, 390 ms)" + "\n"
         + r"• gpt-live-1.1 (\$0.050, 320 ms)" + "\n"
         + "• 自建 FP8 vLLM-Omni\n"
         + r"  (\$0.006 算力, >30 万分/月划算)",
         "淘汰：无缓存 realtime / Hume(停服)",
         TINTS["blue"], PALETTE["blue"]),
        (3.32, "场景 S2 · 纯离线手机端侧助手",
         r"硬约束：零联网 · 内存 $\leq 3.0$ GiB" + "\n" + r"单块耗时 $\leq 100$ ms · 商用许可",
         r"帕累托前沿 $\mathcal{P}^*$ 胜出：" + "\n"
         "• Sherpa-ONNX 组合\n"
         "  (0.9 GiB, 28 ms, 极致续航)\n"
         "• Gemma 3n E2B (2.0 GiB, 49 ms)\n"
         "• Gemma 4 Edge INT4\n"
         "  (2.6 GiB, Apache-2.0 能力最高)",
         "淘汰：MiniCPM-o 6.5 GiB / Qwen2.5-3B NC",
         TINTS["teal"], PALETTE["teal"]),
        (6.44, "场景 S3 · 演播室多语商用 TTS",
         r"硬约束：零 Emilia NC 遗传" + "\n" + r"EN WER $\leq 2.2\%$ · ZH CER $\leq 1.3\%$",
         r"帕累托前沿 $\mathcal{P}^*$ 胜出：" + "\n"
         "• Qwen3-TTS-12Hz (97 ms, Apache)\n"
         "• CosyVoice 3 (ZH 0.71%, Apache)\n"
         "• VoxCPM2 (原生 48 kHz 广电级)\n"
         "合规必配：AudioSeal (MIT) 水印",
         "淘汰：F5-TTS(Emilia NC) / Voxtral-TTS",
         TINTS["ochre"], PALETTE["ochre"]),
        (9.56, "场景 S4 · 私有化企业会议转写",
         r"硬约束：本地零上云 · 商用洁净" + "\n" + r"Open ASR 均 WER $\leq 7.5\%$",
         r"帕累托前沿 $\mathcal{P}^*$ 胜出：" + "\n"
         "• Qwen3-ASR-1.7B (5.59% 精度王)\n"
         "• Canary-Qwen-2.5B (5.63%)\n"
         "• Parakeet-TDT-0.6B v2\n"
         "  (3,386× RTFx 离线吞吐王)\n"
         "日志配 pyannote + cpWER / MER",
         "淘汰：Whisper-v3(被支配) / 云 API",
         TINTS["plum"], PALETTE["plum"]),
    ]

    for sx, shead, shard, spareto, selim, sfc, sec in scenarios:
        draw_box(ax, sx, 0.22, 2.98, 3.18, "", fc=sfc, ec=sec, lw=1.25, rounding=0.09)
        draw_box(ax, sx + 0.08, 2.98, 2.82, 0.34, shead, fc=sec, ec=sec, lw=0.7, fontsize=7.45, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, sx + 0.09, 2.34, 2.80, 0.56, shard, fc="#FFFFFF", ec=sec, lw=0.8, fontsize=6.85, text_color=sec)
        draw_box(ax, sx + 0.09, 0.74, 2.80, 1.52, spareto, fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=6.9, ha="left", pad_x=0.09, linespacing=1.28)
        draw_box(ax, sx + 0.09, 0.30, 2.80, 0.36, selim, fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=6.6, text_color=PALETTE["rust"], rounding=0.04)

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
