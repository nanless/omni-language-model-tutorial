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
        "axes.unicode_minus": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "font.size": 9.0,
    })


def save_concept_png(fig: plt.Figure, out_path: Path, script_rel: str = SCRIPT_REL) -> Path:
    """Save figure with 256-color adaptive palette quantization + SourceScript metadata."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    script_bytes = (ROOT / script_rel).read_bytes()
    digest = hashlib.sha256(script_bytes).hexdigest()[:16]
    with Image.open(out_path) as img:
        quantized = img.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("SourceScript", script_rel)
        meta.add_text("SourceScriptDigest", digest)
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
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "全双工 L0～L3 架构层级演进（控制面下沉）与五态交互状态机",
    )

    # Top half: L0 -> L3 Taxonomy
    draw_box(ax, 0.18, 2.95, 12.44, 3.25, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 5.96, "(a) 全双工 L0～L3 控制面归属与演进光谱（Lu et al., arXiv:2606.19453）",
            ha="center", va="center", fontsize=9.2, color=PALETTE["ink"])

    levels = [
        (0.38, "L0 外置级联控制器", "外部 VAD + 规则状态机",
         "• 管线：VAD→ASR→LLM→TTS\n• 控制面完全在神经网络外部\n• 调试透明、护栏强、易插工具\n• 短板：串行 550~1200 ms，丢韵律",
         "代表：传统级联 Voice Agent", TINTS["slate"], PALETTE["slate"]),
        (3.44, "L1 隐状态边车预测", "复用冻结 LLM 隐层判别",
         "• 轻量边车头读入音频与隐状态\n• 实时预测「继续听 / 开口 / 退让」\n• 保留纯文本主干推理不退化\n• 延迟：300~500 ms 级",
         "代表：Freeze-Omni / 边车双工", TINTS["blue"], PALETTE["blue"]),
        (6.50, "L2 词元级双流同步", "共享主干统一建模双通道",
         "• 用户流 + 系统流锁步或 TDM\n• 轮次切换与回馈词内生于词元\n• 极速打断（80 ms / 1 Hz 节拍）\n• 挑战：护栏与外部工具需旁路",
         "代表：Moshi / SyncLLM / MiniCPM-o", TINTS["teal"], PALETTE["teal"]),
        (9.56, "L3 连续共享对话潜态", "无显式开关的连续协同场",
         "• 听、思、说共享连续动力学状态\n• 非词元同步的亚帧级韵律耦合\n• 逼近人类 ~200 ms 预判交叠\n• 现状：开放探索前沿（未商用化）",
         "代表：连续潜空间全双工前沿", TINTS["plum"], PALETTE["plum"]),
    ]

    for idx, (lx, tag, sub, body, rep, fc, ec) in enumerate(levels):
        draw_box(ax, lx, 3.55, 2.84, 2.18, "", fc=fc, ec=ec, lw=1.25, rounding=0.10)
        draw_box(ax, lx + 0.09, 5.26, 2.66, 0.39, tag, fc=ec, ec=ec, lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)
        ax.text(lx + 1.42, 5.05, sub, ha="center", va="center", fontsize=7.6, color=ec)
        ax.text(lx + 0.13, 4.86, body, ha="left", va="top", fontsize=7.25, color=PALETTE["ink"], linespacing=1.34)
        draw_box(ax, lx + 0.09, 3.63, 2.66, 0.32, rep, fc="#FFFFFF", ec=ec, lw=0.75, fontsize=7.1, text_color=ec, rounding=0.05)
        if idx < 3:
            draw_arrow(ax, (lx + 2.88, 4.64), (levels[idx + 1][0] - 0.04, 4.64), color=PALETTE["slate"], lw=1.4)

    # Bottom trade-off arrow inside top panel
    draw_arrow(ax, (0.60, 3.22), (12.20, 3.22), color=PALETTE["rust"], lw=1.6, style="<|-|>,head_length=6,head_width=3.6")
    ax.text(2.40, 3.06, "← 工程透明、确定性护栏强、工具易接入", ha="center", va="center", fontsize=7.5, color=PALETTE["slate"])
    ax.text(6.40, 3.35, "控制面由外围管线向神经网络内部持续下沉", ha="center", va="center", fontsize=7.7, color=PALETTE["rust"])
    ax.text(10.35, 3.06, "低延迟、原生韵律与无缝交叠能力增强 →", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"])

    # Bottom half: 5-State Interaction FSM
    draw_box(ax, 0.18, 0.18, 12.44, 2.58, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 2.55, "(b) 全双工五态交互状态机（IDLE / LISTEN / WAIT / SPEAK / DUAL）",
            ha="center", va="center", fontsize=9.2, color=PALETTE["ink"])

    # State nodes
    draw_box(ax, 0.45, 1.12, 1.70, 0.86, "IDLE\n静默待机\n双方无语音", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.3, fontsize=7.8)
    draw_box(ax, 2.95, 1.12, 1.95, 0.86, "LISTEN\n专注倾听\n接收用户流", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, fontsize=7.8)
    draw_box(ax, 5.72, 1.48, 1.95, 0.82, "WAIT\n轮次预判/构思\nEOT 与工具等待", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, fontsize=7.6)
    draw_box(ax, 8.55, 1.12, 1.95, 0.86, "SPEAK\n系统发声\n流式输出语音", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, fontsize=7.8)
    draw_box(ax, 5.72, 0.34, 1.95, 0.82, "DUAL\n双工交叠\n回馈词 / 抢话仲裁", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, fontsize=7.6)

    # Right side legend box for transitions
    draw_box(ax, 10.82, 0.36, 1.62, 1.96,
             "关键仲裁规则\n\n• 静默超时→IDLE\n• 语义 EOT→WAIT\n• 听众「嗯/对」\n  留 DUAL 后回 SPEAK\n• 真实 Barge-In\n  清缓冲直转 LISTEN",
             fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, fontsize=7.1, ha="left", pad_x=0.09, linespacing=1.32)

    # Arrows between states
    draw_arrow(ax, (2.19, 1.62), (2.91, 1.62), color=PALETTE["blue"], lw=1.3)
    ax.text(2.55, 1.76, "VAD 起音", ha="center", fontsize=7.0, color=PALETTE["blue"])
    draw_arrow(ax, (2.91, 1.42), (2.19, 1.42), color=PALETTE["slate"], lw=1.1, ls="--")
    ax.text(2.55, 1.26, "静音超时", ha="center", fontsize=6.8, color=PALETTE["slate"])

    draw_arrow(ax, (4.94, 1.72), (5.68, 1.90), color=PALETTE["ochre"], lw=1.3)
    ax.text(5.22, 1.98, "TRP/EOT", ha="center", fontsize=7.0, color=PALETTE["ochre"])

    draw_arrow(ax, (7.71, 1.90), (8.51, 1.72), color=PALETTE["teal"], lw=1.3)
    ax.text(8.16, 1.98, "首包就绪", ha="center", fontsize=7.0, color=PALETTE["teal"])

    # SPEAK -> IDLE (finish) via top arc
    draw_arrow(ax, (9.52, 2.02), (1.30, 2.02), color=PALETTE["slate"], lw=1.1, ls="--", rad=0.09)
    ax.text(5.40, 2.30, "系统播报完毕（自然收声 → IDLE）", ha="center", va="center", fontsize=7.0, color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.14", fc=PALETTE["bg"], ec="none"), zorder=5)

    # SPEAK -> DUAL (user speaks during agent speak)
    draw_arrow(ax, (8.51, 1.38), (7.71, 0.94), color=PALETTE["rust"], lw=1.35)
    ax.text(8.08, 1.24, "用户插话", ha="center", fontsize=7.0, color=PALETTE["rust"])

    # DUAL -> SPEAK (backchannel ignored)
    draw_arrow(ax, (7.71, 0.58), (8.90, 1.08), color=PALETTE["teal"], lw=1.2, rad=-0.20)
    ax.text(8.72, 0.56, "回馈词：继续说", ha="center", fontsize=6.9, color=PALETTE["teal"])

    # DUAL -> LISTEN (true barge-in)
    draw_arrow(ax, (5.68, 0.76), (4.42, 1.08), color=PALETTE["rust"], lw=1.4)
    ax.text(4.65, 0.62, "真打断：退让+回滚", ha="center", fontsize=7.0, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig116_concept_l0_l3_duplex_levels.png")


def make_fig117_concept_moshi_minicpm_tdm() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.8), (0, 12.8), (0, 5.8),
        "Moshi 同步双流 RQ-Transformer (12.5 Hz) vs. MiniCPM-o 4.5 1 Hz 主动时分复用 (TDM)",
    )

    # Left panel: Moshi Dual-Stream
    draw_box(ax, 0.18, 0.25, 6.10, 5.30, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.02, 5.78, 0.40, "(a) Moshi / PersonaPlex：12.5 Hz (80 ms) 高频同步双流锁步",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06)

    # Dual timeline grid inside Moshi
    ax.text(0.42, 4.72, "时间步时钟 t（每帧 Δt = 80 ms）", ha="left", fontsize=7.6, color=PALETTE["ink"])
    t_xs = [1.58, 2.48, 3.38, 4.28, 5.18]
    for i, tx in enumerate(t_xs):
        ax.text(tx + 0.38, 4.50, f"t={i+1}", ha="center", fontsize=7.3, color=PALETTE["muted"])
        # User stream (8 RVQ)
        draw_box(ax, tx, 3.96, 0.76, 0.42, f"U_{i+1}\n8-RVQ", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.0, rounding=0.05)
        # Inner monologue text
        txt_lbl = ["<pad>", "好", "的", "<pad>", "我"][i]
        draw_box(ax, tx, 3.36, 0.76, 0.42, txt_lbl, fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.2, rounding=0.05)
        # System stream (8 RVQ)
        draw_box(ax, tx, 2.76, 0.76, 0.42, f"S_{i+1}\n8-RVQ", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.05)

    ax.text(0.38, 4.17, "用户音频\nMimi 8码本", ha="left", va="center", fontsize=7.3, color=PALETTE["blue"])
    ax.text(0.38, 3.57, "内心独白\n文本前缀", ha="left", va="center", fontsize=7.3, color=PALETTE["ochre"])
    ax.text(0.38, 2.97, "系统音频\n延迟1~2步", ha="left", va="center", fontsize=7.3, color=PALETTE["teal"])

    # RQ-Transformer hierarchy boxes
    draw_box(ax, 0.42, 1.72, 2.65, 0.78, "7B Temporal Transformer\n跨时间步聚合双流上下文\n生成步隐状态 h_t",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.15, fontsize=7.4)
    draw_box(ax, 3.38, 1.72, 2.68, 0.78, "6L Depth Transformer\n同帧内自回归展开 1+8 码本\n理论延迟仅 160 ms (2 帧)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.15, fontsize=7.4)
    draw_arrow(ax, (3.11, 2.11), (3.34, 2.11), color=PALETTE["ink"], lw=1.3)

    draw_box(ax, 0.42, 0.42, 5.64, 1.08,
             "架构特征与 PersonaPlex (arXiv:2602.06053) 增强：\n"
             "• 听觉全双工极速响应：每 80 ms 即可感知打断、笑声与回馈词\n"
             "• PersonaPlex 将音色提示钉住于 KV 锚点 + 预填充 440 Hz 正弦波防抢话（平滑轮次 70 ms）\n"
             "• 代价：纯音频强项，若直接接入高帧率视觉帧则上下文膨胀极快",
             fc=TINTS["white"], ec=PALETTE["slate"], lw=0.95, fontsize=7.2, ha="left", pad_x=0.12)

    # Right panel: MiniCPM-o 4.5 1 Hz TDM
    draw_box(ax, 6.52, 0.25, 6.10, 5.30, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.68, 5.02, 5.78, 0.40, "(b) MiniCPM-o 4.5 (9B 端侧)：1 Hz 主动时分复用 (TDM)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.4, text_color="#FFFFFF", rounding=0.06)

    ax.text(6.74, 4.72, "统一单主干按 1.0 秒宏周期切分「看+听 → 决策 → 说/静音」", ha="left", fontsize=7.6, color=PALETTE["ink"])

    # Two 1-second macro cycles
    draw_box(ax, 6.74, 3.40, 2.72, 1.15, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, rounding=0.08)
    ax.text(8.10, 4.38, "周期 k（0.0 ~ 1.0 s）", ha="center", fontsize=7.5, color=PALETTE["blue"])
    draw_box(ax, 6.84, 3.52, 0.80, 0.72, "视觉帧\n1 fps\nSigLIP", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.9)
    draw_box(ax, 7.70, 3.52, 0.80, 0.72, "用户音频\n1s 块\nWhisper", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.9)
    draw_box(ax, 8.56, 3.52, 0.80, 0.72, "主动判断\n<listen>\n或开口", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.9)

    draw_box(ax, 9.72, 3.40, 2.72, 1.15, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.08)
    ax.text(11.08, 4.38, "周期 k+1（1.0 ~ 2.0 s）", ha="center", fontsize=7.5, color=PALETTE["teal"])
    draw_box(ax, 9.82, 3.52, 0.80, 0.72, "视觉帧\n状态变化\n检测", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.9)
    draw_box(ax, 10.68, 3.52, 0.80, 0.72, "用户音频\n继续监听\n打断检测", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=6.9)
    draw_box(ax, 11.54, 3.52, 0.80, 0.72, "系统输出\n文本+语音\n1s 切片", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.9)

    draw_arrow(ax, (9.49, 3.97), (9.69, 3.97), color=PALETTE["ink"], lw=1.4)

    # Decoupled small speech head flow
    draw_box(ax, 6.74, 2.22, 2.60, 0.90, "9B 全模态统一 LLM 主干\n复用单一 KV Cache 融合视/听/文\n原生主动提醒（Proactive Speak）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.3)
    draw_box(ax, 9.80, 2.22, 2.64, 0.90, "解耦轻量流式 TTS 语音头\n异步消费主干文本/隐状态切片\n端侧内存 < 12 GB 流畅运行",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, fontsize=7.3)
    draw_arrow(ax, (9.38, 2.67), (9.76, 2.67), color=PALETTE["rust"], lw=1.35)
    draw_arrow(ax, (8.10, 3.36), (8.10, 3.16), color=PALETTE["teal"], lw=1.2)
    draw_arrow(ax, (11.12, 3.36), (11.12, 3.16), color=PALETTE["rust"], lw=1.2)

    draw_box(ax, 6.74, 0.42, 5.70, 1.56,
             "两种 L2 路线核心权衡总结：\n"
             "• Moshi (12.5 Hz 锁步)：音频打断响应达亚秒级 (80~160 ms)，天然贴合电话与\n"
             "  快节奏纯语音交谈，但多模态视频融合开销大；\n"
             "• MiniCPM-o 4.5 (1 Hz TDM)：单 9B 端侧模型即可「边看摄像头边聊天并主动提醒」，\n"
             "  视觉-音频-文本共享时序；代价是 1 秒宏周期下超短抢话反应略逊于 80 ms 锁步。",
             fc=TINTS["white"], ec=PALETTE["slate"], lw=0.95, fontsize=7.25, ha="left", pad_x=0.12)

    return save_concept_png(fig, FIG_DIR / "fig117_concept_moshi_minicpm_tdm.png")


def make_fig118_concept_backchannel_vs_bargein() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.7), (0, 12.8), (0, 5.7),
        "语义端点检测 (EOT) vs. 声学 VAD：非打断回馈词 (Backchannel) 与真实打断 (Barge-In) 判别流",
    )

    # Left input stream during SPEAK state
    draw_box(ax, 0.22, 2.15, 2.25, 2.95, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 4.60, 2.01, 0.38, "系统处于 SPEAK 状态", fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.8, text_color="#FFFFFF", rounding=0.06)
    ax.text(1.34, 4.26, "上行用户麦克风流", ha="center", fontsize=7.7, color=PALETTE["blue"])
    # Mini stylized waveform inside left box
    xs = np.linspace(0.42, 2.26, 80)
    ys = 3.66 + 0.26 * np.sin(24 * xs) * np.exp(-3.5 * (xs - 1.34) ** 2)
    ax.plot(xs, ys, color=PALETTE["rust"], lw=1.2, zorder=5)
    ax.axhline(3.66, xmin=0.035, xmax=0.175, color=PALETTE["line"], lw=0.7)
    draw_box(ax, 0.36, 2.30, 1.97, 0.96,
             "检测到用户发声事件\n能量过门限 + 语音活动\n（持续时长、基频轮廓、\n前文语义均未知）",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.1)

    # Top path: Pure Acoustic VAD trap
    draw_box(ax, 2.86, 4.10, 4.48, 1.28, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, rounding=0.08)
    ax.text(5.10, 5.16, "传统路径：纯声学 VAD（Silero VAD / TEN VAD）", ha="center", fontsize=7.9, color=PALETTE["rust"])
    ax.text(3.00, 4.94,
            "• 仅判别「有没有人声」与固定静音阈值 (600 ms)，对语义完全失明\n"
            "• 后果 1：用户礼貌附和「嗯/哦/对」误判为抢话 → 系统尴尬消音\n"
            "• 后果 2：用户句中思考停顿（“我想查一下……”）被提前截断抢答",
            ha="left", va="top", fontsize=6.95, color=PALETTE["ink"], linespacing=1.35)

    draw_arrow(ax, (2.51, 4.35), (2.82, 4.65), color=PALETTE["rust"], lw=1.3, ls="--")

    # Main path: Acoustic + Semantic EOT / Duplex Classifier
    draw_box(ax, 2.86, 1.72, 4.48, 2.15, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 3.00, 3.40, 4.20, 0.36, "现代路径：声学+语义联合判别（Smart-Turn / Flux / L1-L2）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.4, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 3.08, 2.50, 1.92, 0.78,
             "声学韵律线索\n• 时长 (<400 ms vs 持续)\n• 能量斜率与基频 $f_0$ 升降",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.0)
    draw_box(ax, 5.15, 2.50, 1.98, 0.78,
             "语用与句法线索\n• 词性：附和词 vs 否定/新主题\n• 对话 TRP 句尾完整性",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.0)
    draw_box(ax, 3.08, 1.84, 4.05, 0.54,
             "联合打断置信度 $P_{\\mathrm{barge}}$ 与轮次结束概率 $P_{\\mathrm{EOT}}$ 实时仲裁",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.5, text_color=PALETTE["ink"])

    draw_arrow(ax, (2.51, 3.10), (2.88, 2.80), color=PALETTE["blue"], lw=1.5)

    # Two decision branches on the right
    # Branch 1: Backchannel
    draw_box(ax, 7.82, 3.40, 4.76, 1.98, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.96, 4.92, 4.48, 0.36, "分支 A：非打断回馈词 Backchannel（$P_{\\mathrm{barge}} < \\tau$）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.8, text_color="#FFFFFF", rounding=0.06)
    ax.text(7.98, 4.76,
            "• 典型表现：短促「嗯、好的、明白、uh-huh」（多 <350 ms，平稳降调）\n"
            "• 执行动作：\n"
            "  1) 保持 SPEAK / 短暂 DUAL，绝不清空 TTS 音频缓冲\n"
            "  2) 将附和信号写入上下文（表示用户已听懂），自然顺滑说完本轮\n"
            "• 实测标杆：NemotronLabs VoiceChat (11B) 回馈词恢复率达 93%",
            ha="left", va="top", fontsize=7.2, color=PALETTE["ink"], linespacing=1.35)

    # Branch 2: True Barge-In
    draw_box(ax, 7.82, 1.38, 4.76, 1.84, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.96, 2.76, 4.48, 0.36, "分支 B：真实抢话打断 Barge-In（$P_{\\mathrm{barge}} \\geq \\tau$）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=7.8, text_color="#FFFFFF", rounding=0.06)
    ax.text(7.98, 2.60,
            "• 典型表现：「等等、不是这个、换一下航班」（高能量、持续、新意图）\n"
            "• 执行动作：\n"
            "  1) <100 ms 内发送 CLEAR 掐断扬声器队列，立刻转入 LISTEN\n"
            "  2) 触发按已播毫秒截断上下文回滚（图 120）与 TaskLedger 升代（图 119）",
            ha="left", va="top", fontsize=7.2, color=PALETTE["ink"], linespacing=1.35)

    draw_arrow(ax, (7.31, 3.10), (7.78, 4.25), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (7.31, 2.45), (7.78, 2.30), color=PALETTE["rust"], lw=1.5)

    # Bottom Engineering Spec Strip
    draw_box(ax, 0.22, 0.20, 12.36, 0.96,
             "生产级 EOT / VAD 选型与许可速览（2026-12）：\n"
             "• 开源宽松语义 EOT：Daily / Pipecat Smart-Turn v3（仅 8 MB 端侧，BSD-2 许可）｜ 云端低延迟 EOT：Deepgram Flux（约 260 ms）\n"
             "• 许可避坑：Silero VAD（MIT 安全）；LiveKit Turn Detector 仅限 LiveKit 生态内使用；部分商业实时框架 VAD 含竞业条款",
             fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.35, ha="left", pad_x=0.15)

    return save_concept_png(fig, FIG_DIR / "fig118_concept_backchannel_vs_bargein.png")


# ---------------------------------------------------------------------------
# Chapter 10 Concept Diagrams: fig119 .. fig121
# ---------------------------------------------------------------------------

def make_fig119_concept_gander_dual_brain() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.7), (0, 12.8), (0, 5.7),
        "Gander 小脑–大脑双系统 1 s 因果闭环与 TaskLedger 代际围栏架构（arXiv:2609.08977）",
    )

    # Left: Fast Cerebellum (1s causal omni loop)
    draw_box(ax, 0.20, 1.35, 3.70, 4.10, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 4.96, 3.42, 0.38, "小脑 Cerebellum（快环 · 1 s 因果）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 0.38, 3.92, 3.34, 0.86, "实时视听全双工感知\n• 摄像头画面 + 麦克风语音流\n• 回馈词识别 / 抢话即时退让",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.3)
    draw_box(ax, 0.38, 2.86, 3.34, 0.86, "即时口语安抚与交互维持\n• 200~350 ms 自然承接话术\n• “好的，我马上帮您核实订单……”",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.3)
    draw_box(ax, 0.38, 1.54, 3.34, 1.12, "严格禁止阻塞主循环！\n• 任何 >500 ms 深度推理或外调\n  一律异步派发至 TaskLedger\n• 用户改口时立刻升代 g_j ← g_j + 1",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.2)

    # Center: TaskLedger & Generation Fence
    draw_box(ax, 4.35, 1.35, 4.10, 4.10, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 4.49, 4.96, 3.82, 0.38, "TaskLedger 异步状态账本与代际围栏",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    # 3 async primitives
    draw_box(ax, 4.52, 4.02, 1.18, 0.72, "task_start\n创建任务 j\n绑定代际 r", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.1)
    draw_box(ax, 5.81, 4.02, 1.18, 0.72, "task_send\n中途追问改口\ng_j ← g_j+1", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.1)
    draw_box(ax, 7.10, 4.02, 1.18, 0.72, "task_resolve\n校验代际后\n回注小脑播报", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.1)

    # Generation fence truth table / rule
    draw_box(ax, 4.52, 2.74, 3.76, 1.08,
             "代际围栏准入判据（式 20-5）：\n"
             "Accept(e)  当且仅当  (b_fork = 1) 或 (r == g_j)\n"
             "• 过时回调（r < g_j）：静默丢弃，杜绝“张冠李戴”\n"
             "• 只读旁路（b_fork = 1）：允许安全回流补充背景",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=7.25)

    # Timeline example inside ledger
    draw_box(ax, 4.52, 1.54, 3.76, 1.02,
             "示例：用户改口取消订票\n"
             "• t=0s 查周五航班 → task#1 (r=1, g=1)\n"
             "• t=1.2s 打断改周六 → task_send (g 升至 2)\n"
             "• t=2.0s task#1 返回 (r=1 < g=2) → 围栏拦截！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.1, ha="left", pad_x=0.10)

    # Right: Slow Cerebrum (Backend strong reasoning + tools)
    draw_box(ax, 8.90, 1.35, 3.70, 4.10, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.35, rounding=0.10)
    draw_box(ax, 9.04, 4.96, 3.42, 0.38, "大脑 Cerebrum（慢环 · 异步强推理）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 9.08, 3.84, 3.34, 0.94, "强推理后端大模型\n• 长程规划、多步 CoT、代码/检索\n• 耗时 2~15 s 不卡顿前台对话",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.9, fontsize=7.3)
    draw_box(ax, 9.08, 2.68, 3.34, 0.96, "外部工具与企业 API 执行层\n• 航班/订单数据库、Web 检索\n• 支持取消令牌 (Cancel Token)",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.3)
    draw_box(ax, 9.08, 1.54, 3.34, 0.96, "持久化记忆旁路 (<100 ms)\n• 呼叫建立预热 + 部分 STT 投机预取\n• 话后异步抽提结构化画像",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.2)

    # Connecting arrows between columns
    draw_arrow(ax, (3.94, 4.38), (4.31, 4.38), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (8.49, 4.38), (8.86, 4.38), color=PALETTE["plum"], lw=1.5)
    draw_arrow(ax, (8.86, 3.25), (8.49, 3.25), color=PALETTE["rust"], lw=1.5)
    draw_arrow(ax, (4.31, 3.25), (3.94, 3.25), color=PALETTE["teal"], lw=1.5)

    # Bottom safety caveat banner (from Ch10 L129)
    draw_box(ax, 0.20, 0.20, 12.40, 0.92,
             "关键工程失效边界（不可逆外部写操作护栏）：\n"
             "TaskLedger 代际围栏只能阻止过时结果被小脑播报给用户，但无法撤回已经落库的外部副作用（如支付扣款、删库、发邮件）。\n"
             "所有写操作必须叠加「显式权限确认闸门 + 业务幂等键 (Idempotency Key) + 补偿事务」三重防线！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.45, ha="left", pad_x=0.15)

    return save_concept_png(fig, FIG_DIR / "fig119_concept_gander_dual_brain.png")


def make_fig120_concept_bargein_rollback_state() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "打断后按已播毫秒回滚上下文（清除幻影词元）与 Chromium Bug 687574 AEC 修复",
    )

    # Top panel (a): Barge-In Played-ms Rollback & Phantom Tokens
    draw_box(ax, 0.20, 2.85, 12.40, 3.15, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.52, 12.12, 0.36, "(a) 快于实时合成（RTF_tts < 1）引发的「幻影上下文」与按已播毫秒精确截断流程",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    # Timeline bars
    ax.text(0.42, 5.12, "TTS 预生成音频\n(RTF=0.40, 共 4.0 s)", ha="left", va="center", fontsize=7.4, color=PALETTE["ink"])
    draw_box(ax, 2.30, 4.86, 3.20, 0.52, "实际已播入用户耳朵\n0 ~ 1,600 ms（40% 真实历史）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.4)
    draw_box(ax, 5.54, 4.86, 4.80, 0.52, "仅在缓冲区未播出的「幻影词元」\n1,600 ~ 4,000 ms（占比 ρ_phantom = 1 - RTF = 60%！）",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, ls="--", fontsize=7.4)
    draw_box(ax, 10.50, 4.86, 1.92, 0.52, "若不回滚：\n模型误以为已说完！",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, fontsize=7.1, text_color=PALETTE["rust"])

    # Barge-in vertical line (stops cleanly above step boxes, behind badge)
    ax.plot([5.52, 5.52], [4.42, 5.42], color=PALETTE["rust"], lw=1.8, ls=":", zorder=5)
    ax.text(5.52, 4.56, "t_barge = 1,600 ms 用户抢话打断！", ha="center", va="center", fontsize=7.4, color=PALETTE["rust"],
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.9), zorder=8)

    # 4-step rollback state flow
    steps = [
        (0.42, "1. 触发打断检测\nEOT/VAD 确认真打断\n记录客户端播放时钟", TINTS["rust"], PALETTE["rust"]),
        (3.46, "2. 清空播音缓冲\nWebRTC 停轨 / Twilio\n发 clear + 核对 mark", TINTS["ochre"], PALETTE["ochre"]),
        (6.50, "3. 精确截断历史\nconversation.item.truncate\n(audio_end_ms = 1600)", TINTS["blue"], PALETTE["blue"]),
        (9.54, "4. 重置 KV 与续听\n仅保留前 1.6 s 词元\n无缝拼接用户新话轮", TINTS["teal"], PALETTE["teal"]),
    ]
    for i, (sx, txt, fc, ec) in enumerate(steps):
        draw_box(ax, sx, 3.04, 2.74, 1.24, txt, fc=fc, ec=ec, lw=1.1, fontsize=7.3)
        if i < 3:
            draw_arrow(ax, (sx + 2.78, 3.66), (steps[i + 1][0] - 0.04, 3.66), color=PALETTE["slate"], lw=1.35)

    # Bottom panel (b): Chromium Bug 687574 WebAudio AEC routing fix
    draw_box(ax, 0.20, 0.18, 12.40, 2.48, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 2.20, 12.12, 0.36, "(b) 客户端致命陷阱：Chromium Bug 687574（WebAudio 绕过浏览器 AEC 引发无限自我打断）",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    # Broken path row
    ax.text(0.40, 1.72, "错误接法", ha="left", va="center", fontsize=8.0, color=PALETTE["rust"])
    draw_box(ax, 1.25, 1.44, 2.15, 0.56, "AudioWorklet\n无锁环形缓冲解码", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.2)
    draw_box(ax, 3.92, 1.44, 2.35, 0.56, "audioContext.destination\n(直通系统扬声器)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.2)
    draw_box(ax, 6.82, 1.44, 2.50, 0.56, "浏览器 WebRTC AEC\n丢失参考信号 (ERLE≈0 dB)", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, ls="--", fontsize=7.1, text_color=PALETTE["rust"])
    draw_box(ax, 9.82, 1.44, 2.60, 0.56, "扬声器声漏入麦克风\n无限触发自我打断死循环！", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.1, text_color=PALETTE["rust"])
    draw_arrow(ax, (3.44, 1.72), (3.88, 1.72), color=PALETTE["rust"], lw=1.3)
    draw_arrow(ax, (6.31, 1.72), (6.78, 1.72), color=PALETTE["rust"], lw=1.3, ls="--")
    draw_arrow(ax, (9.36, 1.72), (9.78, 1.72), color=PALETTE["rust"], lw=1.3)

    # Fixed path row
    ax.text(0.40, 0.72, "修复方案", ha="left", va="center", fontsize=8.0, color=PALETTE["teal"])
    draw_box(ax, 1.25, 0.40, 2.15, 0.64, "AudioWorklet\n无锁环形缓冲解码", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.2)
    draw_box(ax, 3.85, 0.40, 2.70, 0.64, "MediaStreamAudio\nDestinationNode", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.3)
    draw_box(ax, 7.00, 0.40, 2.35, 0.64, "HTML <audio> 元素\n接入浏览器混音参考总线", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.2)
    draw_box(ax, 9.82, 0.40, 2.60, 0.64, "硬件/WebRTC AEC 生效\nERLE ≥ 25 dB · 杜绝自激\n(蓝牙 HFP 8kHz 须另告警)", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.2, fontsize=7.0, text_color=PALETTE["teal"])
    draw_arrow(ax, (3.44, 0.72), (3.81, 0.72), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (6.59, 0.72), (6.96, 0.72), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (9.39, 0.72), (9.78, 0.72), color=PALETTE["teal"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig120_concept_bargein_rollback_state.png")


def make_fig121_concept_voice_agent_4tier_qa() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.8), (0, 12.8), (0, 5.8),
        "Voice Agent 四层自动化语音 QA 金字塔与边缘双声道立体声独立裁判闭环",
    )

    # Left half: 4-tier QA Pyramid
    draw_box(ax, 0.18, 0.22, 6.25, 5.34, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(3.30, 5.32, "(a) 四层自动化语音测试金字塔（成本由下至上递增）", ha="center", fontsize=8.8, color=PALETTE["ink"])

    # Draw 4 stepped trapezoid/box tiers centered at x=3.30
    tiers = [
        (3.88, 2.90, 0.96, "Tier 4 · 生产边缘在线取证",
         "双声道录音 + OTel 追踪\n真实用户全量 / 抽样 SLA", TINTS["rust"], PALETTE["rust"]),
        (2.74, 3.85, 0.98, "Tier 3 · 发布前对抗仿真器",
         "Hamming / Cekura / Roark / Coval\n背景噪声、口音、高频抢话与工具异常", TINTS["ochre"], PALETTE["ochre"]),
        (1.58, 4.80, 0.98, "Tier 2 · 本地零 API 合成音频 CI",
         "Pipecat + Kokoro-82M TTS + Moonshine ASR\n无云账单回归验证 VAD / EOT / 声学链路", TINTS["teal"], PALETTE["teal"]),
        (0.42, 5.75, 0.98, "Tier 1 · PR 提交级确定性单元测试",
         "LiveKit AgentSession pytest（毫秒~秒级）\n文本轮次、JSON 工具契约、状态机与回滚断言", TINTS["blue"], PALETTE["blue"]),
    ]
    cx = 3.30
    for ty, tw, th, head, body, fc, ec in tiers:
        draw_box(ax, cx - tw / 2, ty, tw, th, "", fc=fc, ec=ec, lw=1.25, rounding=0.08)
        draw_box(ax, cx - tw / 2 + 0.10, ty + th - 0.34, tw - 0.20, 0.28, head,
                 fc=ec, ec=ec, lw=0.7, fontsize=7.6, text_color="#FFFFFF", rounding=0.05)
        ax.text(cx, ty + 0.32, body, ha="center", va="center", fontsize=7.25, color=PALETTE["ink"], linespacing=1.32)

    # Right half: Dual-Channel Stereo Forensics & OTel Clock
    draw_box(ax, 6.65, 0.22, 5.97, 5.34, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.15, rounding=0.10)
    draw_box(ax, 6.81, 5.04, 5.65, 0.38, "(b) 边缘双声道立体声独立裁判时钟与 OTel 闭环",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    # Stereo channels synced on single sample clock
    draw_box(ax, 6.86, 4.10, 5.55, 0.78,
             "边缘网关单采样时钟立体声录制（杜绝跨机时钟漂移）：\n"
             "• 左声道 Ch0 = User 上行麦克风   |   右声道 Ch1 = Agent 下行扬声器",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.4)

    # Energy referee waveform diagram box
    draw_box(ax, 6.86, 2.78, 5.55, 1.12, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, rounding=0.08)
    ax.text(9.63, 3.74, "独立能量裁判时钟（物理波形实测，不信任服务端自报日志）", ha="center", fontsize=7.4, color=PALETTE["teal"])
    # Draw Ch0 user burst and Ch1 agent burst
    ax.text(7.00, 3.42, "Ch0 用户", ha="left", va="center", fontsize=7.0, color=PALETTE["blue"])
    draw_box(ax, 7.75, 3.30, 1.35, 0.24, "用户提问", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=6.8, rounding=0.04)
    draw_box(ax, 10.65, 3.30, 0.75, 0.24, "打断", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=6.8, rounding=0.04)

    ax.text(7.00, 3.00, "Ch1 系统", ha="left", va="center", fontsize=7.0, color=PALETTE["teal"])
    draw_box(ax, 9.75, 2.88, 1.20, 0.24, "系统首音播报", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=6.8, rounding=0.04)
    # Gap arrow showing true V2V latency
    draw_arrow(ax, (9.12, 3.16), (9.73, 3.16), color=PALETTE["rust"], lw=1.3, style="<|-|>,head_length=4.5,head_width=2.8")
    ax.text(9.43, 3.34, "真实 L_V2V", ha="center", fontsize=6.9, color=PALETTE["rust"])
    ax.text(11.68, 3.04, "检出交叠与\n回声泄漏", ha="center", fontsize=6.8, color=PALETTE["muted"])

    # OTel Trace correlation
    draw_box(ax, 6.86, 1.56, 5.55, 0.98,
             "OpenTelemetry (OTel) 全链路 Span 关联归因\n"
             "[VAD 截断] → [STT 尾字] → [LLM TTFT] → [TTS 首包] → [WebRTC 抖动缓冲]\n"
             "自动计算各阶段方差贡献 s_m^var = Var(L_m) / Var(L_V2V)，精准定位 p95 瓶颈",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.25)

    # Regression feedback loop
    draw_box(ax, 6.86, 0.42, 5.55, 0.92,
             "故障回流闭环：线上异常双声道片段脱敏切片 → 自动写入 Tier 1 / Tier 2 回归集\n"
             "保障每一次打断误判、回声自激与账单抖动在下次上线前被 CI 永久拦截",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.3)

    draw_arrow(ax, (9.63, 4.06), (9.63, 3.94), color=PALETTE["slate"], lw=1.3)
    draw_arrow(ax, (9.63, 2.74), (9.63, 2.58), color=PALETTE["slate"], lw=1.3)
    draw_arrow(ax, (9.63, 1.52), (9.63, 1.38), color=PALETTE["slate"], lw=1.3)
    draw_arrow(ax, (6.82, 0.88), (6.24, 0.90), color=PALETTE["teal"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig121_concept_voice_agent_4tier_qa.png")


# ---------------------------------------------------------------------------
# Chapter 11 Concept Diagrams: fig122 .. fig124
# ---------------------------------------------------------------------------

def make_fig122_concept_five_stage_training() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.1), (0, 12.8), (0, 6.1),
        "五阶段全模态预训练课程、反遗忘防线与 Lhotse 流式序列打包架构",
    )

    # Top: 5-Stage Training Curriculum
    draw_box(ax, 0.18, 2.86, 12.44, 3.02, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.10)
    ax.text(6.40, 5.66, "(a) 五阶段全模态预训练与对齐课程（参数冻结切换与目标演化）", ha="center", fontsize=9.1, color=PALETTE["ink"])

    stages = [
        (0.34, "阶段 1 · 编码器对齐", "冻 LLM · 训 Adapter",
         "• 数据：ASR / 音频字幕\n• 目标：拉齐声学表征到\n  文本嵌入空间\n• 损失：标准交叉熵 CE",
         TINTS["slate"], PALETTE["slate"]),
        (2.78, "阶段 2 · 交错续训", "全量解冻 + 50%文本回放",
         "• 数据：>1 亿小时视听文\n  （Moshi / MiMo 级）\n• 核心：50% 文本回放\n  强力抑制“语音税”",
         TINTS["blue"], PALETTE["blue"]),
        (5.22, "阶段 3 · 发声头预训", "冻 Thinker · 训 Talker",
         "• 桥接 Thinker 隐状态\n• 训练多码本 AR / MTP\n  与流匹配/因果声码器\n• 保障 12.5 Hz 低延迟",
         TINTS["teal"], PALETTE["teal"]),
        (7.66, "阶段 4 · 多模态 SFT", "指令微调 + 双工节拍",
         "• 对话打断、回馈词、\n  多说话人与工具调用\n• 全双工双轨数据\n  （DuplexChat 415K h）",
         TINTS["ochre"], PALETTE["ochre"]),
        (10.10, "阶段 5 · 偏好与 RLVR", "DPO / GRPO / GSPO",
         "• 声学可验证奖励突破\n  离线静态分布上限\n• DiffRO / MGRD /\n  DuplexPO 精细对齐",
         TINTS["rust"], PALETTE["rust"]),
    ]
    for i, (sx, tag, status, body, fc, ec) in enumerate(stages):
        draw_box(ax, sx, 3.04, 2.26, 2.40, "", fc=fc, ec=ec, lw=1.2, rounding=0.08)
        draw_box(ax, sx + 0.08, 5.02, 2.10, 0.34, tag, fc=ec, ec=ec, lw=0.7, fontsize=7.6, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, sx + 0.08, 4.62, 2.10, 0.32, status, fc="#FFFFFF", ec=ec, lw=0.8, fontsize=7.0, text_color=ec, rounding=0.05)
        ax.text(sx + 0.12, 4.48, body, ha="left", va="top", fontsize=7.15, color=PALETTE["ink"], linespacing=1.35)
        if i < 4:
            draw_arrow(ax, (sx + 2.29, 4.24), (stages[i + 1][0] - 0.03, 4.24), color=PALETTE["slate"], lw=1.3)

    # Bottom Left: 5 Anti-Forgetting Defenses
    draw_box(ax, 0.18, 0.20, 6.10, 2.46, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.15, rounding=0.10)
    draw_box(ax, 0.34, 2.20, 5.78, 0.34, "(b) 抑制“语音税”与灾难性遗忘的五大工程防线",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    defenses = [
        (0.36, 1.32, 1.82, 0.76, "1. MoLoRA 路由冻结\n冻结文本基座，仅训模态\n专属 LoRA (Phi-4-MM)", TINTS["blue"], PALETTE["blue"]),
        (2.32, 1.32, 1.82, 0.76, "2. 50% 文本回放\n续训与 SFT 强制混入\n高质量纯文本数学/代码", TINTS["teal"], PALETTE["teal"]),
        (4.28, 1.32, 1.82, 0.76, "3. Thinker–Talker\n彻底隔离发声梯度，零损\n伤推理骨干 (Qwen3-Omni)", TINTS["ochre"], PALETTE["ochre"]),
        (0.36, 0.38, 2.78, 0.78, "4. 自生成分布蒸馏 (DeSTA2.5 / DiVA)\n用基座自身对音频转写的回答作目标，消除分布偏移", TINTS["plum"], PALETTE["plum"]),
        (3.30, 0.38, 2.80, 0.78, "5. 激活调优 (SALMONN Activation)\n注入长短多任务提示，打破对短句 ASR 的任务过拟合", TINTS["rust"], PALETTE["rust"]),
    ]
    for dx, dy, dw, dh, dtxt, dfc, dec in defenses:
        draw_box(ax, dx, dy, dw, dh, dtxt, fc=dfc, ec=dec, lw=0.95, fontsize=6.95)

    # Bottom Right: Emilia-Pipe + Lhotse DynamicCutSampler + varlen packing
    draw_box(ax, 6.50, 0.20, 6.12, 2.46, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.15, rounding=0.10)
    draw_box(ax, 6.66, 2.20, 5.80, 0.34, "(c) 百万小时数据清洗与 Lhotse + FlashAttention varlen 零填充打包",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 6.68, 1.32, 1.74, 0.76, "Emilia-Pipe / YODAS\nVAD→日志→分离\nDNSMOS≥3.0→ASR", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=6.95)
    draw_box(ax, 8.68, 1.32, 1.74, 0.76, "Lhotse DynamicCut\n+ WebDataset\n按秒长动态分桶", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.95)
    draw_box(ax, 10.68, 1.32, 1.76, 0.76, "FlashAttn varlen\n拼紧一维序列 +\ncu_seqlens 防串音", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.95)
    draw_arrow(ax, (8.45, 1.70), (8.64, 1.70), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (10.45, 1.70), (10.64, 1.70), color=PALETTE["ink"], lw=1.2)

    # Visual packed sequence bar
    draw_box(ax, 6.68, 0.38, 5.76, 0.78, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, rounding=0.06)
    ax.text(6.80, 0.96, "打包后紧凑张量 (T_total, D)：零无效 <pad> 浪费，cu_seqlens 严格隔离样本块注意力",
            ha="left", va="center", fontsize=6.95, color=PALETTE["muted"])
    segs = [(6.82, 1.35, "样本 1 (3.2s)", TINTS["blue"], PALETTE["blue"]),
            (8.23, 1.85, "样本 2 (4.8s)", TINTS["teal"], PALETTE["teal"]),
            (10.14, 1.10, "样本 3 (2.4s)", TINTS["ochre"], PALETTE["ochre"]),
            (11.30, 1.00, "样本 4", TINTS["plum"], PALETTE["plum"])]
    for sx, sw, slbl, sfc, sec in segs:
        draw_box(ax, sx, 0.46, sw, 0.34, slbl, fc=sfc, ec=sec, lw=0.85, fontsize=6.8, rounding=0.04)

    return save_concept_png(fig, FIG_DIR / "fig122_concept_five_stage_training.png")


def make_fig123_concept_audio_rl_taxonomy() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "音频强化学习与偏好优化算法全景谱系（离线偏好 vs. 在线 RLVR vs. 可微词元 DiffRO）",
    )

    # 3 main columns strictly matching Ch11 L375 prose!
    # Left column: Offline Preference Family
    draw_box(ax, 0.20, 0.25, 3.88, 5.38, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.14, 3.60, 0.38, "主干一：离线静态偏好优化族",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)
    ax.text(2.14, 4.92, "无需在线采样 · 实现简洁 · 受制离线分布", ha="center", fontsize=7.3, color=PALETTE["blue"])

    draw_box(ax, 0.38, 3.84, 3.52, 0.92,
             "DPO（直接偏好优化）\n利用 Gibbs 闭式解精确消去配分函数 Z(x)\n代表：Tango 2 (Diffusion-DPO)、Emo-DPO",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.2)
    draw_box(ax, 0.38, 2.74, 3.52, 0.92,
             "SimPO（长度归一化无参考边际）\n省去冻结参考模型显存，按长度归一化对数概率\n抑制“越说越长”的长度偏置",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.2)
    draw_box(ax, 0.38, 1.64, 3.52, 0.92,
             "KTO / CRPO（非成对好坏信号）\n单条音频点赞/点踩即可优化，适合大规模\n语音合成与音效 CLAP 自动打分构对",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.2)
    draw_box(ax, 0.38, 0.42, 3.52, 1.04,
             "核心局限：\n• 偏好对固定于离线数据集，难以持续探索\n• 缺少实时声学可验证裁判，易受标注噪声\n  与长度捷径制约",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.1, ha="left", pad_x=0.10)

    # Middle column: Online Verifiable RL (RLVR)
    draw_box(ax, 4.38, 0.25, 4.18, 5.38, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 4.52, 5.14, 3.90, 0.38, "主干二：在线可验证强化学习族 (RLVR)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)
    ax.text(6.47, 4.92, "在线组采样 + 客观验证器 · 突破离线天花板", ha="center", fontsize=7.3, color=PALETTE["teal"])

    draw_box(ax, 4.56, 3.84, 3.82, 0.92,
             "GRPO（群体相对策略优化）\n组内标准化优势 A_j + Schulman 非负 k3 KL\n省去 Critic 网络（R1-AQA / Hibiki-Zero）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.2)
    draw_box(ax, 4.56, 2.74, 3.82, 0.92,
             "GSPO（群体序列策略优化，arXiv:2507.18071）\n用长度归一化序列几何均值比率 s_j(θ)\n根治 MoE 路由切换导致的词元级 RL 震荡",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.2)
    draw_box(ax, 4.56, 1.64, 3.82, 0.92,
             "音频专项增强：DuplexPO & MGRD\n• DuplexPO：动态关键窗掩码解耦何时说/说什么\n• MGRD：声学锚定过滤，治愈音频 CoT 倒置扩展",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.2)
    draw_box(ax, 4.56, 0.42, 3.82, 1.04,
             "关键隐患与工程对策：\n• 零方差坍塌 P = p^G + (1-p)^G → 动态难度采样\n• 多卡训推内存：ms-swift / verl-omni 异步编排\n  （注意 ZeRO-3 需设 ENABLE_AUDIO_OUTPUT=0）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.1, ha="left", pad_x=0.10)

    # Right column: Differentiable Token RL (DiffRO)
    draw_box(ax, 8.86, 0.25, 3.74, 5.38, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 9.00, 5.14, 3.46, 0.38, "主干三：可微词元优化 (DiffRO)",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)
    ax.text(10.73, 4.92, "直通 Gumbel-Softmax · 梯度直穿离散词元", ha="center", fontsize=7.3, color=PALETTE["rust"])

    # Mini flow diagram inside DiffRO column
    draw_box(ax, 9.06, 4.02, 3.34, 0.72, "TTS / Audio LM 输出 logits\n25 Hz 离散语音词元分布",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.2)
    draw_box(ax, 9.06, 2.94, 3.34, 0.78, "直通 Gumbel-Softmax (STE)\n前向：硬离散 One-Hot 词元\n反向：平滑可微软概率梯度",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.15, fontsize=7.2)
    draw_box(ax, 9.06, 1.82, 3.34, 0.82, "冻结多任务词元级奖励器\n直接在 25 Hz 词元域评估\nASR 清晰度 / SER 情感 / SQA 质量",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=0.95, fontsize=7.15)
    draw_arrow(ax, (10.73, 3.98), (10.73, 3.76), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (10.73, 2.90), (10.73, 2.68), color=PALETTE["ink"], lw=1.3)
    # Curved red backprop arrow skipping vocoder!
    draw_arrow(ax, (9.14, 2.23), (9.14, 4.38), color=PALETTE["rust"], lw=1.6, ls="--", rad=-0.28)
    ax.text(9.35, 3.40, "梯度\n直传", ha="left", va="center", fontsize=6.9, color=PALETTE["rust"])

    draw_box(ax, 9.06, 0.42, 3.34, 1.18,
             "核心突破（CosyVoice 3, arXiv:2507.05911）：\n"
             "• 完全跳过耗时的声码器波形解码！\n"
             "• 相比黑盒 REINFORCE 采样，梯度方差\n  骤降，低成本直接优化语音可懂度与韵律",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.05, ha="left", pad_x=0.10)

    return save_concept_png(fig, FIG_DIR / "fig123_concept_audio_rl_taxonomy.png")


def make_fig124_concept_duplexpo_mgrd_windows() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.8), (0, 12.8), (0, 5.8),
        "DuplexPO 动态关键窗口掩码解耦（时间轴）与 MGRD 声学锚定拒绝筛选（轨迹轴）",
    )

    # Left panel (a): DuplexPO FCDR temporal gating
    draw_box(ax, 0.18, 0.24, 6.12, 5.30, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.04, 5.80, 0.38, "(a) DuplexPO（arXiv:2607.07148）：时间轴手术掩码解耦",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    ax.text(0.42, 4.74, "痛点：若用全局打断奖励更新所有时间步，会严重损伤语义推理与知识回答！",
            ha="left", fontsize=7.3, color=PALETTE["rust"])

    # Timeline drawing (User track, System track, Mask track)
    ax.text(0.40, 4.24, "用户通道", ha="left", va="center", fontsize=7.3, color=PALETTE["blue"])
    draw_box(ax, 1.32, 4.06, 1.25, 0.36, "静音", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.8, fontsize=7.0, rounding=0.04)
    draw_box(ax, 2.63, 4.06, 1.55, 0.36, "用户抢话打断！", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.1, rounding=0.04)
    draw_box(ax, 4.24, 4.06, 1.84, 0.36, "静音等待系统回答", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.8, fontsize=7.0, rounding=0.04)

    ax.text(0.40, 3.58, "系统通道", ha="left", va="center", fontsize=7.3, color=PALETTE["teal"])
    draw_box(ax, 1.32, 3.40, 1.25, 0.36, "语义主体回答", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.04)
    draw_box(ax, 2.63, 3.40, 1.55, 0.36, "退让收声 <sil>", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.1, rounding=0.04)
    draw_box(ax, 4.24, 3.40, 1.84, 0.36, "新回答语义主体", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.0, rounding=0.04)

    # Shaded critical window highlight
    rect_win = Rectangle((2.58, 2.66), 1.65, 1.82, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.2, ls="--", alpha=0.45, zorder=2)
    ax.add_patch(rect_win)

    ax.text(0.40, 2.92, "FCDR 掩码", ha="left", va="center", fontsize=7.3, color=PALETTE["rust"])
    draw_box(ax, 1.32, 2.74, 1.25, 0.36, "m_t = 0 (屏蔽)", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=6.9, text_color=PALETTE["muted"], rounding=0.04)
    draw_box(ax, 2.63, 2.74, 1.55, 0.36, "m_t = 1 (仅此优化)", fc=PALETTE["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.0, text_color="#FFFFFF", rounding=0.04)
    draw_box(ax, 4.24, 2.74, 1.84, 0.36, "m_t = 0 (屏蔽保护)", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=6.9, text_color=PALETTE["muted"], rounding=0.04)

    draw_box(ax, 0.40, 1.48, 5.68, 1.00,
             "关键窗口掩码解耦机制（FCDR）：\n"
             "• 将「何时说/何时停（时机控制）」严格限定于轮次转换与打断关键窗 (m_t=1)\n"
             "• 语义主体区间 (m_t=0) 屏蔽时序奖励梯度，完全保住知识推理能力\n"
             "• 实测成果：抢话退让率跃升至 98.7%~100%，且语义评测零退化",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.2, ha="left", pad_x=0.11)

    draw_box(ax, 0.40, 0.42, 5.68, 0.88,
             "核心启发（时间轴信用分配）：\n"
             "把 10 毫秒级交互节拍与长程语言推理拆开做梯度手术，杜绝全局标量奖励污染主体权重。",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=7.25, ha="left", pad_x=0.11)

    # Right panel (b): MGRD Modality-Grounded Reasoning Distillation
    draw_box(ax, 6.52, 0.24, 6.10, 5.30, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.68, 5.04, 5.78, 0.38, "(b) MGRD（Step-Audio-R1, arXiv:2511.15848）：轨迹轴声学锚定",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    ax.text(6.74, 4.74, "痛点：普通音频 CoT 越长越错（倒置扩展）——模型退化成「先转写后猜字」的文本代理！",
            ha="left", fontsize=7.2, color=PALETTE["rust"])

    # Candidate trajectories branching from Audio Input
    draw_box(ax, 6.76, 3.12, 1.48, 1.18, "输入音频\n含反讽语调\n+ 背景警笛\n+ 说话人重音",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.1)

    # Top trajectory: STT shortcut (rejected)
    draw_box(ax, 8.66, 3.84, 2.38, 0.72, "候选轨迹 A（文本代理 STT）\n“文字说‘真棒’，所以是正面情绪”\n丢弃物理声学 → 倒置扩展",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, ls="--", fontsize=6.95)
    # Bottom trajectory: ATT acoustic-grounded (accepted)
    draw_box(ax, 8.66, 2.74, 2.38, 0.82, "候选轨迹 B（声学锚定 ATT）\n“基频尾音拉长拖沓且伴冷笑，\n语义与韵律冲突 → 实为反讽”",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=6.95)

    draw_arrow(ax, (8.28, 3.92), (8.62, 4.18), color=PALETTE["rust"], lw=1.2, ls="--")
    draw_arrow(ax, (8.28, 3.48), (8.62, 3.15), color=PALETTE["teal"], lw=1.4)

    # Gate boxes on right
    draw_box(ax, 11.34, 3.92, 1.10, 0.56, "MGRD 门控\n剔除丢弃 [X]", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, fontsize=7.0, text_color=PALETTE["rust"])
    draw_box(ax, 11.34, 2.86, 1.10, 0.62, "MGRD 放行\n入库 RL [OK]", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.0, text_color="#FFFFFF")
    draw_arrow(ax, (11.08, 4.20), (11.30, 4.20), color=PALETTE["rust"], lw=1.2)
    draw_arrow(ax, (11.08, 3.16), (11.30, 3.16), color=PALETTE["teal"], lw=1.4)

    draw_box(ax, 6.76, 1.48, 5.68, 1.00,
             "模态锚定拒绝筛选与迭代强化学习：\n"
             "• 过滤门槛：剔除仅靠纯文本转写即可答对或未引用真实声学证据的伪思维链\n"
             "• 迭代进化：仅用通过声学锚定核验的 ATT 轨迹做 SFT 蒸馏 + 在线 RLVR\n"
             "• 实测成果：彻底扭转倒置扩展，Big-Bench Audio S2T 准确率达 98.7%",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.2, ha="left", pad_x=0.11)

    draw_box(ax, 6.76, 0.42, 5.68, 0.88,
             "核心启发（轨迹样本轴信用分配）：\n"
             "信用分配必须锚定物理声学因果；粗放结果奖励必诱发跨模态捷径或能力互损。",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.25, ha="left", pad_x=0.11)

    return save_concept_png(fig, FIG_DIR / "fig124_concept_duplexpo_mgrd_windows.png")


# ---------------------------------------------------------------------------
# Chapter 12 Concept Diagrams: fig125 .. fig127
# ---------------------------------------------------------------------------

def make_fig125_concept_disaggregated_serving() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "全模态多阶段解耦 Serving（Thinker–Talker–Code2Wav）与 VoxServe GPU SM 空间三分架构",
    )

    # Top panel (a): Disaggregated 3-Stage Serving (vLLM-Omni / SGLang-Omni)
    draw_box(ax, 0.18, 2.95, 12.44, 3.05, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.52, 12.12, 0.36, "(a) 多阶段解耦 Serving 拓扑（vLLM-Omni / SGLang-Omni 异步张量面与前缀缓存）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    # Prefix Cache + Audio/Vision Enc
    draw_box(ax, 0.38, 3.68, 2.25, 1.62,
             "控制面与前置编码\n• AuT / ViT 流式编码\n• Radix / 前缀 KV 缓存\n  复用系统提示与音色锚点",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, fontsize=7.2)

    # Stage 1 Thinker
    draw_box(ax, 3.06, 3.68, 2.58, 1.62,
             "Stage 1 · Thinker 实例池\n• MoE 大骨干 (30B-A3B)\n• 算力密集 (Prefill/大 Batch)\n• 异步吐出文本 + 隐状态 h_t",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.25)

    # Async Tensor Bus badge
    draw_box(ax, 5.82, 4.78, 0.90, 0.44, "零拷贝\nSHM/NCCL", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=6.6)

    # Stage 2 Talker
    draw_box(ax, 6.90, 3.68, 2.58, 1.62,
             "Stage 2 · Talker 实例池\n• 轻量 MTP AR (3B-A0.3B)\n• 显存带宽密集 (12.5 Hz)\n• 持续吐出多码本离散流",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.25)

    # Stage 3 Code2Wav
    draw_box(ax, 9.90, 3.68, 2.52, 1.62,
             "Stage 3 · Code2Wav 声码\n• 因果卷积 / CUDA-Graph\n• 严实时流式 PCM 播音\n• SGLang-Omni RTF 0.0513",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.25)

    draw_arrow(ax, (2.67, 4.49), (3.02, 4.49), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (5.68, 4.49), (6.86, 4.49), color=PALETTE["ochre"], lw=1.6)
    draw_arrow(ax, (9.52, 4.49), (9.86, 4.49), color=PALETTE["rust"], lw=1.4)

    # Bottom metric banner inside top panel
    draw_box(ax, 0.38, 3.08, 12.04, 0.44,
             r"实测解耦收益：vLLM-Omni 将 Qwen3-Omni 单 A100 TTFA 从 426 s 压至 1.16 s（Qwen3-TTS H100 达 64 ms）；35~50 路 FP8 并发边际算力仅 \$0.004～\$0.006/min",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.2, text_color=PALETTE["teal"])

    # Bottom panel (b): VoxServe SM Spatial Partitioning on 1x H100
    draw_box(ax, 0.18, 0.20, 12.44, 2.56, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 2.28, 12.12, 0.36, "(b) VoxServe（arXiv:2602.00269）：单卡 H100 (132 SM) 空间切分隔离尾延迟",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    # Visual H100 GPU die partition
    draw_box(ax, 0.38, 0.42, 7.62, 1.68, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.1, rounding=0.08)
    ax.text(4.19, 1.92, "1× NVIDIA H100 GPU（132 Streaming Multiprocessors 空间隔离，避免时间片抢占抖动）",
            ha="center", fontsize=7.5, color=PALETTE["ink"])

    # 100 SMs block
    draw_box(ax, 0.56, 0.58, 5.15, 1.14,
             "100 SMs（~76% 算力分区）：高吞吐 Prefill + Thinker 批处理\n"
             "允许长序列大批量并行计算，充分榨干 Tensor Core 算力峰值\n"
             "不再阻塞对时间极其敏感的音频流式解码帧",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.25)

    # 32 SMs block
    draw_box(ax, 5.90, 0.58, 1.94, 1.14,
             "32 SMs（~24% 专享）\n实时 Talker + 声码\n硬锁 80 ms 帧节拍",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=7.15)

    draw_arrow(ax, (5.73, 1.15), (5.88, 1.15), color=PALETTE["ochre"], lw=1.3)

    # Right summary card for VoxServe SLO numbers
    draw_box(ax, 8.24, 0.42, 4.18, 1.68,
             "200 ms TTFA 严苛 SLO 实测战绩：\n"
             "• 90% 达标吞吐：48 req/s (单 H100)\n"
             "• 99% 达标吞吐：44 req/s (长尾极稳)\n"
             "• 较无 SM 隔离的常规 Serving 提升 1.5×~3.6×\n"
             "• 原理：消除大 Prefill 核对声码帧的排头阻塞",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, fontsize=7.25, ha="left", pad_x=0.12)

    return save_concept_png(fig, FIG_DIR / "fig125_concept_disaggregated_serving.png")


def make_fig126_concept_hetero_quant_3subsystems() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.0), (0, 12.8), (0, 6.0),
        "全模态模型三子系统异构量化灵敏度谱与安全精度边界（词义盲点与 T-Mimi 铁律）",
    )

    # Top scale bar showing precision levels
    draw_box(ax, 0.22, 5.10, 12.36, 0.62, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.08)
    ax.text(0.42, 5.41, "量化精度梯度：", ha="left", va="center", fontsize=8.2, color=PALETTE["ink"])
    precs = [
        (2.35, "FP32 基准", TINTS["teal"], PALETTE["teal"]),
        (4.30, "BF16 / FP16", TINTS["teal"], PALETTE["teal"]),
        (6.25, "FP8 / INT8", TINTS["blue"], PALETTE["blue"]),
        (8.20, "W4A8 / 6-bit", TINTS["ochre"], PALETTE["ochre"]),
        (10.15, "全 W4A4 / INT4", TINTS["rust"], PALETTE["rust"]),
    ]
    for idx, (px, plbl, pfc, pec) in enumerate(precs):
        draw_box(ax, px, 5.21, 1.66, 0.40, plbl, fc=pfc, ec=pec, lw=1.0, fontsize=7.5, rounding=0.06)
        if idx < 4:
            draw_arrow(ax, (px + 1.69, 5.41), (precs[idx + 1][0] - 0.03, 5.41), color=PALETTE["slate"], lw=1.1)

    # 3 Subsystem Horizontal Lanes
    lanes = [
        (
            3.52, "子系统 1：LLM 骨干\n(Thinker / 对话主干)",
            PALETTE["blue"], TINTS["blue"],
            2.35, 5.75, "安全区：FP8 / INT8 / W4A16\n文本推理与 ASR 词错率基本无损",
            8.20, 4.22,
            "高危警示：词义盲点 (arXiv:2609.26823)\n"
            "Qwen2-Audio 6-bit 翻译反升 +2.36 chrF，\n"
            "但 RAVDESS 情感识别暴跌 -3.91 pp (4-bit -10 pp)！",
        ),
        (
            1.96, "子系统 2：音频编码器\n(Whisper / Conformer / AuT)",
            PALETTE["teal"], TINTS["teal"],
            2.35, 5.75, "安全区：BF16 / W4A8 / Dynamic INT8\n保留声学激活离群值动态范围（高峰度 κ）",
            8.20, 4.22,
            "警戒红区：W4A4 或粗粒度 NF4\n"
            "激活异常峰值被硬截断，洁净集看似尚可，\n"
            "嘈杂环境与口音测试集 WER 急剧飙升！",
        ),
        (
            0.40, "子系统 3：Codec 与声码器\n(Mimi / Code2Wav / DiT)",
            PALETTE["rust"], TINTS["rust"],
            2.35, 3.70, "强制安全区：内层 INT8 +\n末两层与线性波形头锁死 FP32",
            6.25, 6.17,
            "绝对禁区：严禁粗暴全 4-bit QAT！（Meta T-Mimi, arXiv:2601.20094）\n"
            "全 INT4 令 PESQ 从 3.21 惨崩至 2.32（金属底噪与爆音）；\n"
            "混合精度保住 PESQ 3.16，且 Galaxy S22 80 ms 块仅 4.4 ms (快 9.6×)！",
        ),
    ]

    for ly, lname, lec, lfc, sx, sw, stxt, rx, rw, rtxt in lanes:
        draw_box(ax, 0.22, ly, 12.36, 1.38, "", fc=PALETTE["bg"], ec=lec, lw=1.15, rounding=0.08)
        draw_box(ax, 0.34, ly + 0.14, 1.88, 1.10, lname, fc=lec, ec=lec, lw=0.8, fontsize=7.6, text_color="#FFFFFF", rounding=0.06)
        draw_box(ax, sx, ly + 0.14, sw, 1.10, stxt, fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.3)
        draw_box(ax, rx, ly + 0.14, rw, 1.10, rtxt, fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.15, ha="left", pad_x=0.11)

    ax.text(6.40, 0.14, "工程验收铁律（评测红线 #4）：量化放行必须强制加跑副语言情感 + 声调 f0 + 高频擦音三类伪影探针，严禁只看文本 WER / BLEU！",
            ha="center", va="center", fontsize=7.6, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig126_concept_hetero_quant_3subsystems.png")


def make_fig127_concept_llamacpp_omni_sliding_kv() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "llama.cpp-omni 五 GGUF 拆分、三线程异步队列与 4000/3500 滑动 KV + RoPE 后缀平移",
    )

    # Panel (a): 5-GGUF Heterogeneous Split
    draw_box(ax, 0.18, 0.24, 3.62, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.32, 5.12, 3.34, 0.36, "(a) 五 GGUF 异构量化拆分",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    ggufs = [
        (4.24, "1. vision_vit.gguf", "CoreML ANE 卸载 · F16", TINTS["plum"], PALETTE["plum"]),
        (3.36, "2. audio_enc.gguf", "声学前端防失真 · F16 / Q8_0", TINTS["teal"], PALETTE["teal"]),
        (2.48, "3. llm_backbone.gguf", "显存压缩主力 · Q4_K_M", TINTS["blue"], PALETTE["blue"]),
        (1.60, "4. tts_talker.gguf", "韵律敏感保护 · Q8_0", TINTS["ochre"], PALETTE["ochre"]),
        (0.72, "5. token2wav.gguf", "波形末层禁低比特 · F16/F32", TINTS["rust"], PALETTE["rust"]),
    ]
    for gy, gname, gspec, gfc, gec in ggufs:
        draw_box(ax, 0.36, gy, 3.26, 0.72, f"{gname}\n{gspec}", fc=gfc, ec=gec, lw=1.0, fontsize=7.3)
    ax.text(1.99, 0.44, "逐模块精准选比特，杜绝一刀切崩音", ha="center", fontsize=7.1, color=PALETTE["muted"])

    # Panel (b): 3-Thread Async Pipeline Queue
    draw_box(ax, 4.02, 0.24, 4.08, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 4.16, 5.12, 3.80, 0.36, "(b) 三线程异步无锁流水线队列",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 4.24, 4.06, 3.64, 0.86,
             "Thread 1 · 多模态 Prefill & LLM 主干\n消费视听特征，产出流式文本切片\n单轮耗时 ≈ 240 ms",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.25)
    draw_box(ax, 4.92, 3.44, 2.28, 0.38, "无锁环形队列 Q1（文本切片）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.0, rounding=0.05)
    draw_box(ax, 4.24, 2.34, 3.64, 0.86,
             "Thread 2 · 流式 TTS Talker\n将文本切片转为离散语音码本\n单轮耗时 ≈ 140 ms",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.25)
    draw_box(ax, 4.92, 1.72, 2.28, 0.38, "无锁环形队列 Q2（音频词元）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.0, rounding=0.05)
    draw_box(ax, 4.24, 0.62, 3.64, 0.86,
             "Thread 3 · Token2Wav 声码播放\n因果波形还原并送入声卡\n单轮耗时 ≈ 110 ms",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.25)

    draw_arrow(ax, (6.06, 4.02), (6.06, 3.85), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (6.06, 3.40), (6.06, 3.23), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (6.06, 2.30), (6.06, 2.13), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (6.06, 1.68), (6.06, 1.51), color=PALETTE["ink"], lw=1.2)

    ax.text(6.06, 0.40, "串行 490 ms → 流水重叠稳态 max = 240 ms (M4 Max <650 ms)",
            ha="center", fontsize=6.95, color=PALETTE["teal"])

    # Panel (c): 4000 / 3500 Sliding KV Cache + RoPE Suffix Shift
    draw_box(ax, 8.32, 0.24, 4.30, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.2, rounding=0.10)
    draw_box(ax, 8.46, 5.12, 4.02, 0.36, "(c) 4000 / 3500 双水位滑动 KV + RoPE 平移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    # Before eviction bar
    ax.text(8.52, 4.80, "1. 触达高水位（4000 词元）：触发驱逐", ha="left", fontsize=7.4, color=PALETTE["ink"])
    draw_box(ax, 8.52, 4.14, 0.82, 0.50, "锚点 Sink\n[0..S]", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.8, rounding=0.04)
    draw_box(ax, 9.38, 4.14, 0.96, 0.50, "最旧窗口\n驱逐 500×", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, ls="--", fontsize=6.8, text_color=PALETTE["rust"], rounding=0.04)
    draw_box(ax, 10.38, 4.14, 2.04, 0.50, "保留近期后缀历史\n[S+500 .. 4000]", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.9, rounding=0.04)

    # Shift arrow
    draw_arrow(ax, (10.47, 4.06), (10.47, 3.58), color=PALETTE["rust"], lw=1.5)
    ax.text(10.60, 3.82, "清除旧块 + RoPE 左移 -500", ha="left", va="center", fontsize=7.1, color=PALETTE["rust"])

    # After eviction + RoPE shift bar
    ax.text(8.52, 3.36, "2. 回落至低水位（3500 词元）：位置坐标连续", ha="left", fontsize=7.4, color=PALETTE["ink"])
    draw_box(ax, 8.52, 2.70, 0.82, 0.50, "锚点 Sink\n[0..S]", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.8, rounding=0.04)
    draw_box(ax, 9.38, 2.70, 2.04, 0.50, "平移后无缝衔接\n新坐标 [S .. 3500]", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=6.9, rounding=0.04)
    draw_box(ax, 11.46, 2.70, 0.96, 0.50, "腾出空间\n+500 槽", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, ls=":", fontsize=6.8, rounding=0.04)

    # Implementation details card
    draw_box(ax, 8.52, 0.46, 3.90, 2.00,
             "llama.cpp-omni 关键实现要点：\n"
             "• 永久钉住系统提示与音色锚点 [0..S]，\n"
             "  避免长对话遗忘人设与说话人音色\n"
             "• 滞回双水位 (4000→3500) 避免每步\n"
             "  都触发全量 KV 拷贝，平摊开销极低\n"
             "• 调用 kv_cache_seq_add(pos -= 500)\n"
             "  恢复旋转位置连续性，支持无限时长通话\n"
             "• 实测：M4 Max <650 ms / RTX 4090 <550 ms",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05, ha="left", pad_x=0.10)

    return save_concept_png(fig, FIG_DIR / "fig127_concept_llamacpp_omni_sliding_kv.png")


# ---------------------------------------------------------------------------
# Chapter 13 Concept Diagrams: fig128 .. fig129
# ---------------------------------------------------------------------------

def make_fig128_concept_four_eval_redlines() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "四条不可妥协的音频评测红线（上线串联闸门）与八要素同口径报告协议",
    )

    # Top: Eight-Element Same-Protocol Reporting Header
    draw_box(ax, 0.18, 4.18, 12.44, 1.80, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.52, 12.12, 0.36, "底座协议：八要素同口径评测报告规范（缺失任意一项即视为不可复现口径）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    elems = [
        (0.36, 4.90, "1. 精确模型版本与码率\n(如 Mimi 6/8/16 码本)", TINTS["blue"], PALETTE["blue"]),
        (3.42, 4.90, "2. 数据划分与文本归一化\n(锁定 Whisper Norm 规则)", TINTS["blue"], PALETTE["blue"]),
        (6.48, 4.90, "3. 严格指标定义\n(区分 SIM-o vs SIM-r)", TINTS["teal"], PALETTE["teal"]),
        (9.54, 4.90, "4. 解码与前瞻配置\n(温度、VAD 与 Lookahead)", TINTS["teal"], PALETTE["teal"]),
        (0.36, 4.28, "5. 同条件基线对照\n(人类真值 / 同脚本重跑)", TINTS["ochre"], PALETTE["ochre"]),
        (3.42, 4.28, "6. 统计聚合与 95% CI\n(微/宏平均与样本量 N)", TINTS["ochre"], PALETTE["ochre"]),
        (6.48, 4.28, "7. 硬件 SKU 与延迟语境\n(并发 C、TTFA、RTF_hop)", TINTS["plum"], PALETTE["plum"]),
        (9.54, 4.28, "8. 一手出处与日期戳\n(arXiv 编号、表号与快照)", TINTS["plum"], PALETTE["plum"]),
    ]
    for ex, ey, etxt, efc, eec in elems:
        draw_box(ax, ex, ey, 2.90, 0.52, etxt, fc=efc, ec=eec, lw=0.85, fontsize=7.05, rounding=0.05)

    # Bottom: 4 Serial Release Gates (Red Lines 1 -> 4)
    draw_box(ax, 0.18, 0.20, 12.44, 3.76, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    ax.text(6.40, 3.72, "上线前四道串联红线闸门（任意一道失守即否决放行！）", ha="center", fontsize=9.0, color=PALETTE["rust"])

    gates = [
        (0.36, "红线 1 · 禁跨面板比 MOS",
         "陷阱：\nACR 绝对分受范围均衡化偏置，\n同系统跨面板可凭空差 +0.83 分！",
         "强制规范：\n同组盲听并排 CMOS / MUSHRA\n或 Bradley-Terry 置信区间",
         TINTS["rust"], PALETTE["rust"]),
        (3.46, "红线 2 · 代理指标≠盲听",
         "陷阱：\nUTMOS 逼近真人秩相关反转；\nVGGish 高频盲；DEAF 裁判文本\n劫持 84%、换序翻转 52%！",
         "强制规范：\nCLAP-FAD∞ + SIM-o + 双序互换\n+ 100~200 条真人锚点校准",
         TINTS["ochre"], PALETTE["ochre"]),
        (6.56, "红线 3 · 流式≠因果≠实时",
         "陷阱：\n隐瞒前瞻帧或用窗长 W 替代帧移\nH 算分母，虚假压缩 RTF W/H 倍\n(实测 1.14 伪装成 0.28)！",
         "强制规范：\n明示前瞻帧数、SKU 与并发 C，\n一律按帧移算 RTF_hop = T / H",
         TINTS["blue"], PALETTE["blue"]),
        (9.66, "红线 4 · 强制伪影探针",
         "陷阱：\n降噪、量化与低码率编解码常现\n「WER 升而情感/声调崩」\n(6-bit 情感跌 -3.91 pp)！",
         "强制规范：\n放行前必测三探针：\n副语言情感 + 声调 f0 + 4~8k 擦音",
         TINTS["teal"], PALETTE["teal"]),
    ]
    for i, (gx, gtag, trap, fix, fc, ec) in enumerate(gates):
        draw_box(ax, gx, 0.42, 2.78, 3.06, "", fc=fc, ec=ec, lw=1.25, rounding=0.09)
        draw_box(ax, gx + 0.08, 3.04, 2.62, 0.36, gtag, fc=ec, ec=ec, lw=0.7, fontsize=7.6, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, gx + 0.09, 1.66, 2.60, 1.28, trap, fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=7.0, ha="left", pad_x=0.09)
        draw_box(ax, gx + 0.09, 0.52, 2.60, 1.02, fix, fc=TINTS["teal"] if ec != PALETTE["teal"] else "#FFFFFF",
                 ec=PALETTE["teal"], lw=0.95, fontsize=7.0, ha="left", pad_x=0.09)
        if i < 3:
            draw_arrow(ax, (gx + 2.81, 1.95), (gates[i + 1][0] - 0.03, 1.95), color=PALETTE["rust"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig128_concept_four_eval_redlines.png")


def make_fig129_concept_selection_decision_tree() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "硬约束可行集过滤与多目标帕累托系统选型决策树（2026-12 生产口径）",
    )

    # Stage 1: Hard-Constraint Feasibility Gate (top banner)
    draw_box(ax, 0.20, 4.70, 12.40, 1.48, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.36, 5.72, 12.08, 0.36,
             r"第一步：硬约束可行集过滤  $\mathcal{F} = \{ x \in \mathcal{C} \mid \forall r,\, g_r(x) \leq 0 \}$（先一票否决不可行候选，不打主观加权分）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    gates = [
        (0.38, "闸门 1 · 四层许可审计\n代码×权重×数据遗传×依赖\n剔除 NC / 竞业 / 停服 API", TINTS["rust"], PALETTE["rust"]),
        (3.44, "闸门 2 · 时延与实时红线\nTTFA / 端侧块耗时 / RTF_hop\n剔除超限串行级联", TINTS["ochre"], PALETTE["ochre"]),
        (6.50, "闸门 3 · 显存/内存/驻留\n离线 ≤3 GiB 或私密零上云\n剔除超载模型与公有云", TINTS["blue"], PALETTE["blue"]),
        (9.56, "闸门 4 · 成本与盈亏线\n单分钟预算 + 缓存失效审计\n剔除 O(K²) 失控方案", TINTS["plum"], PALETTE["plum"]),
    ]
    for gx, gtxt, gfc, gec in gates:
        draw_box(ax, gx, 4.82, 2.86, 0.80, gtxt, fc=gfc, ec=gec, lw=0.95, fontsize=7.05)

    # Arrows down to Stage 2
    draw_arrow(ax, (6.40, 4.66), (6.40, 4.26), color=PALETTE["ink"], lw=1.7)
    draw_box(ax, 2.75, 3.84, 7.30, 0.38, "第二步：在可行集 F 上提取多目标帕累托非支配前沿 P*，按业务场景择优拍板",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    # Fan-out arrows to 4 scenarios
    sc_xs = [1.72, 4.84, 7.96, 11.08]
    for sx in sc_xs:
        draw_arrow(ax, (6.40, 3.82), (sx, 3.52), color=PALETTE["slate"], lw=1.2)

    scenarios = [
        (0.20, "场景 S1 · 实时商用客服 Agent",
         "硬约束：商用许可 · TTFA≤400ms\n成本≤$0.08/min · 任务≥70%",
         "帕累托前沿 P* 胜出：\n"
         "• gemini-4-live ($0.023, 390ms)\n"
         "• gpt-live-1.1 ($0.050, 320ms)\n"
         "• 自建 FP8 vLLM-Omni\n"
         "  ($0.006 算力, >30万分/月划算)",
         "淘汰：无缓存 realtime / Hume(停服)",
         TINTS["blue"], PALETTE["blue"]),
        (3.32, "场景 S2 · 纯离线手机端侧助手",
         "硬约束：零联网 · 内存≤3.0 GiB\n单块耗时≤100 ms · 商用许可",
         "帕累托前沿 P* 胜出：\n"
         "• Sherpa-ONNX 组合\n"
         "  (0.9 GiB, 28ms, 极致续航)\n"
         "• Gemma 3n E2B (2.0 GiB, 49ms)\n"
         "• Gemma 4 Edge INT4\n"
         "  (2.6 GiB, Apache-2.0 能力最高)",
         "淘汰：MiniCPM-o 6.5G / Qwen2.5-3B NC",
         TINTS["teal"], PALETTE["teal"]),
        (6.44, "场景 S3 · 演播室多语商用 TTS",
         "硬约束：零 Emilia NC 遗传\nEN WER≤2.2% · ZH CER≤1.3%",
         "帕累托前沿 P* 胜出：\n"
         "• Qwen3-TTS-12Hz (97ms, Apache)\n"
         "• CosyVoice 3 (ZH 0.71%, Apache)\n"
         "• VoxCPM2 (原生 48 kHz 广电级)\n"
         "合规必配：AudioSeal (MIT) 水印",
         "淘汰：F5-TTS(Emilia NC) / Voxtral-TTS",
         TINTS["ochre"], PALETTE["ochre"]),
        (9.56, "场景 S4 · 私有化企业会议转写",
         "硬约束：本地零上云 · 商用洁净\nOpen ASR 均 WER ≤ 7.5%",
         "帕累托前沿 P* 胜出：\n"
         "• Qwen3-ASR-1.7B (5.59% 精度王)\n"
         "• Canary-Qwen-2.5B (5.63%)\n"
         "• Parakeet-TDT-0.6B v2\n"
         "  (3,386× RTFx 离线吞吐王)\n"
         "日志配 pyannote + cpWER/MER",
         "淘汰：Whisper-v3(被支配) / 云 API",
         TINTS["plum"], PALETTE["plum"]),
    ]

    for sx, shead, shard, spareto, selim, sfc, sec in scenarios:
        draw_box(ax, sx, 0.22, 2.98, 3.26, "", fc=sfc, ec=sec, lw=1.25, rounding=0.09)
        draw_box(ax, sx + 0.08, 3.06, 2.82, 0.34, shead, fc=sec, ec=sec, lw=0.7, fontsize=7.5, text_color="#FFFFFF", rounding=0.05)
        draw_box(ax, sx + 0.09, 2.40, 2.80, 0.58, shard, fc="#FFFFFF", ec=sec, lw=0.8, fontsize=6.9, text_color=sec)
        draw_box(ax, sx + 0.09, 0.76, 2.80, 1.56, spareto, fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=6.95, ha="left", pad_x=0.09, linespacing=1.28)
        draw_box(ax, sx + 0.09, 0.30, 2.80, 0.38, selim, fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=6.65, text_color=PALETTE["rust"], rounding=0.04)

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
