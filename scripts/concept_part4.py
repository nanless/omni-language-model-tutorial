#!/usr/bin/env python3
"""Deterministic concept & visual-proof diagrams generator (Part 4: fig130 .. fig142).

Generates all 13 Phase-4 concept/visual-proof diagrams for Chapters 14–21 with
256-color adaptive palette quantization and embedded SHA-256 provenance chunks.
Self-contained: imports only standard libraries, numpy, matplotlib, and Pillow.

Usage (from repository root):
    .venv/bin/python scripts/concept_part4.py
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
SCRIPT_REL = "scripts/concept_part4.py"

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
    """Save figure with 256-color adaptive palette quantization + full sister-repo provenance metadata."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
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
    fontweight: str = "normal",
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
    ax.set_title(title, fontsize=11.3, fontweight=600, color=PALETTE["ink"], pad=11)
    return fig, ax


# ---------------------------------------------------------------------------
# Chapter 14 Concept Diagrams: fig130 .. fig131
# ---------------------------------------------------------------------------

def make_fig130_concept_array_to_omni_bridge() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.5), (0, 13.2), (0, 6.5),
        "姊妹书系统衔接：麦克风阵列物理前端 (AEC / WPE / MVDR) → 伪影控制/生成式增强 → 全模态大模型",
    )

    # ---- Zone 1 (Left): Physical Array Linear Frontend (Sister Book Domain) ----
    draw_box(ax, 0.18, 1.50, 4.16, 4.74, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.32, 5.76, 3.88, 0.38, "物理域：麦克风阵列线性前端（姊妹书主场）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    ax.text(2.26, 5.56, "严格硬件同步 · 相位相干多通道 PCM / 复数 STFT", ha="center", va="center", fontsize=7.0, color=PALETTE["blue"])

    # Visual mechanism 1: M-mic ULA geometry + MVDR Polar Beampattern
    draw_box(ax, 0.34, 4.30, 3.84, 1.12, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.07)
    # Left sub-inset: M-mic linear array + target / interferer plane waves
    ax.plot([0.52, 2.02], [4.54, 4.54], color=PALETTE["slate"], lw=1.6, zorder=4)
    for mx in np.linspace(0.64, 1.90, 4):
        ax.add_patch(Circle((mx, 4.54), 0.055, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.text(1.27, 4.39, r"$M$ 通道同源时钟 ULA 阵列", ha="center", va="center", fontsize=6.5, color=PALETTE["slate"], zorder=5)
    # Target wave (blue) from upper-left
    draw_arrow(ax, (0.62, 5.20), (1.02, 4.68), color=PALETTE["blue"], lw=1.35)
    ax.text(0.56, 5.25, r"目标 $\theta_0$", ha="left", va="bottom", fontsize=6.6, color=PALETTE["blue"])
    # Interferer wave (rust) from upper-right
    draw_arrow(ax, (1.96, 5.18), (1.56, 4.68), color=PALETTE["rust"], lw=1.25, ls="--")
    ax.text(1.98, 5.24, r"干扰 $\theta_i$", ha="right", va="bottom", fontsize=6.6, color=PALETTE["rust"])

    # Right sub-inset: MVDR polar beampattern (main lobe on target, spatial null on interferer)
    bcx, bcy = 3.24, 4.56
    ang = np.linspace(0, np.pi, 140)
    # Cardioid-like synthesized ULA response: main lobe at 115 deg, deep null near 48 deg
    u_diff = np.cos(ang) - np.cos(np.deg2rad(115))
    resp = np.abs(np.sinc(1.85 * u_diff))
    resp = 0.12 + 0.48 * resp
    bx = bcx + resp * np.cos(ang)
    by = bcy + resp * np.sin(ang)
    ax.add_patch(Arc((bcx, bcy), 1.24, 1.24, angle=0, theta1=0, theta2=180, color=PALETTE["line"], lw=0.7, ls=":", zorder=4))
    ax.plot([bcx - 0.66, bcx + 0.66], [bcy, bcy], color=PALETTE["line"], lw=0.7, zorder=4)
    ax.fill(bx, by, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.15, alpha=0.85, zorder=5)
    # Highlight main lobe & null
    ax.plot([bcx, bcx + 0.64 * np.cos(np.deg2rad(115))], [bcy, bcy + 0.64 * np.sin(np.deg2rad(115))],
            color=PALETTE["blue"], lw=1.0, ls="-", zorder=6)
    ax.plot([bcx, bcx + 0.62 * np.cos(np.deg2rad(42))], [bcy, bcy + 0.62 * np.sin(np.deg2rad(42))],
            color=PALETTE["rust"], lw=1.0, ls="--", zorder=6)
    ax.text(bcx - 0.36, bcy + 0.68, "主瓣=1", ha="center", va="center", fontsize=6.2, color=PALETTE["blue"], zorder=6)
    ax.text(bcx + 0.58, bcy + 0.52, "空间零点", ha="center", va="center", fontsize=6.1, color=PALETTE["rust"], zorder=6)
    ax.text(bcx, 4.39, "MVDR 空间滤波方向图", ha="center", va="center", fontsize=6.4, color=PALETTE["teal"], zorder=6)

    draw_box(ax, 0.34, 3.32, 3.84, 0.70,
             "1. 线性回声消除 AEC + 2. WPE 线性去混响\n保留目标语音相位结构，消除扬声器回声与长混响拖尾",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.05)
    draw_box(ax, 0.34, 2.38, 3.84, 0.70,
             "3. MVDR / LCMV 无失真波束成形\n约束 " + r"$\mathbf{w}^H \mathbf{d}(\theta_0) = 1$" + "：零非线性失真抑制干扰",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.05)
    draw_box(ax, 0.34, 1.64, 3.84, 0.50,
             "输出：低伪影线性谱 " + r"$y_{\mathrm{lin}}$" + " 与原始观测 " + r"$y_{\mathrm{obs}}$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.15)

    draw_arrow(ax, (2.26, 4.26), (2.26, 4.06), color=PALETTE["blue"], lw=1.25)
    draw_arrow(ax, (2.26, 3.28), (2.26, 3.12), color=PALETTE["blue"], lw=1.25)
    draw_arrow(ax, (2.26, 2.34), (2.26, 2.18), color=PALETTE["teal"], lw=1.25)

    # ---- Zone 2 (Middle): Artifact-Control & Generative SE Bridge ----
    draw_box(ax, 4.68, 1.50, 4.36, 4.74, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.35, rounding=0.10)
    draw_box(ax, 4.82, 5.76, 4.08, 0.38, "衔接层：非线性伪影抑制与生成式增强桥",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Visual mechanism 2: Iwamoto OPD Nonlinear Enhancement Paradox (stacked bar comparison)
    draw_box(ax, 4.84, 4.46, 4.04, 1.14, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, rounding=0.07)
    ax.text(4.92, 5.43, "Iwamoto OPD 实证警示（非线性增强悖论）", ha="left", va="center", fontsize=7.3, fontweight=600, color=PALETTE["rust"], zorder=5)
    ax.text(4.92, 5.24, "激进神经掩码引入的「处理伪影」\n比平稳残余噪声更致命地拉高\n后端 ASR 词错率（WER）！",
            ha="left", va="top", fontsize=6.45, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    # Mini stacked bars on right side of OPD card (shifted right for generous >= 12 px clearance)
    bx0 = 7.64
    ax.text(bx0 + 0.56, 5.29, "ASR 错误归因对比", ha="center", va="center", fontsize=6.3, color=PALETTE["muted"], zorder=5)
    # Bar 1: Aggressive mask
    ax.add_patch(Rectangle((bx0, 4.92), 0.20, 0.20, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.75, zorder=5))
    ax.add_patch(Rectangle((bx0 + 0.20, 4.92), 0.92, 0.20, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(bx0 - 0.06, 5.02, "激进掩码", ha="right", va="center", fontsize=6.05, color=PALETTE["rust"], zorder=5)
    ax.text(bx0 + 0.66, 5.02, "高伪影", ha="center", va="center", fontsize=5.8, color="#FFFFFF", zorder=6)
    # Bar 2: OA / Gen SE
    ax.add_patch(Rectangle((bx0, 4.62), 0.28, 0.20, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.75, zorder=5))
    ax.add_patch(Rectangle((bx0 + 0.28, 4.62), 0.19, 0.20, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.90, zorder=5))
    ax.text(bx0 - 0.06, 4.72, "OA / Gen", ha="right", va="center", fontsize=6.05, color=PALETTE["teal"], zorder=5)
    ax.text(bx0 + 0.54, 4.72, "WER 降", ha="left", va="center", fontsize=6.0, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Path A: Observation Adding with explicit visual Mixer diagram
    draw_box(ax, 4.84, 3.06, 4.04, 1.24, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.07)
    ax.text(6.86, 4.13, "桥接路径 A：观测回混 Observation Adding (OA)", ha="center", va="center", fontsize=7.35, fontweight=600, color=PALETTE["teal"], zorder=5)
    # Mixer schematic
    draw_box(ax, 4.98, 3.68, 1.16, 0.30, r"$(1-\alpha)\,y_{\mathrm{enh}}$", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=6.8, rounding=0.04, zorder=5)
    draw_box(ax, 4.98, 3.30, 1.16, 0.30, r"$\alpha\,y_{\mathrm{obs}}$", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=6.8, rounding=0.04, zorder=5)
    ax.add_patch(Circle((6.56, 3.64), 0.16, facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=1.15, zorder=5))
    ax.text(6.56, 3.64, r"$+$", ha="center", va="center", fontsize=9.5, color=PALETTE["teal"], zorder=6)
    draw_arrow(ax, (6.16, 3.82), (6.39, 3.70), color=PALETTE["teal"], lw=1.1)
    draw_arrow(ax, (6.16, 3.45), (6.39, 3.58), color=PALETTE["blue"], lw=1.1)
    draw_arrow(ax, (6.74, 3.64), (7.00, 3.64), color=PALETTE["teal"], lw=1.2)
    draw_box(ax, 7.03, 3.42, 1.72, 0.44, r"$y_{\mathrm{oa}} = (1-\alpha)y_{\mathrm{enh}} + \alpha y_{\mathrm{obs}}$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=6.55, rounding=0.05, zorder=5)
    ax.text(6.86, 3.17, "以少量平稳原声换取非线性谐波失真大幅回落，兼顾听感与识别鲁棒性",
            ha="center", va="center", fontsize=6.55, color=PALETTE["ink"], zorder=5)

    # Path B: Generative SE with visual resynthesis pipeline
    draw_box(ax, 4.84, 1.64, 4.04, 1.26, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, rounding=0.07)
    ax.text(6.86, 2.74, "桥接路径 B：生成式语音增强 (Generative SE)", ha="center", va="center", fontsize=7.35, fontweight=600, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 4.98, 2.24, 0.96, 0.34, "带噪观测", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, fontsize=6.6, rounding=0.04, zorder=5)
    draw_box(ax, 6.18, 2.24, 1.38, 0.34, "语义/潜空间去噪", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=6.6, rounding=0.04, zorder=5)
    draw_box(ax, 7.80, 2.24, 0.96, 0.34, "洁净重合成", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=6.6, rounding=0.04, zorder=5)
    draw_arrow(ax, (5.96, 2.41), (6.15, 2.41), color=PALETTE["plum"], lw=1.1)
    draw_arrow(ax, (7.58, 2.41), (7.77, 2.41), color=PALETTE["teal"], lw=1.1)
    ax.text(4.98, 2.10,
            "• SELM (2312.09747) / LLaSE-G1 (2503.00493)\n"
            "• UniSE (2510.20441, WavLM+BiCodec+RL) · Miipher-2 (2505.04457)",
            ha="left", va="top", fontsize=6.5, color=PALETTE["ink"], linespacing=1.34, zorder=5)

    # ---- Zone 3 (Right): Neural Codec & Omni LM Domain ----
    draw_box(ax, 9.38, 1.50, 3.64, 4.74, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 9.52, 5.76, 3.36, 0.38, "全模态大模型域（本书第 3~13 章）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 9.56, 4.38, 3.28, 1.18,
             "神经听觉编码 / 离散分词\n• 连续编码：Whisper / AuT\n• 离散编解码：Mimi / Qwen-12Hz\n  帧率压缩至 " + r"$6.25\text{–}12.5\ \mathrm{Hz}$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.1)
    draw_box(ax, 9.56, 3.00, 3.28, 1.12,
             "全模态语言模型主干\n• ASR / 说话人日志 / 情感推理\n• Thinker–Talker 全双工交互\n• 联合视听与空间语义理解",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.1)
    draw_box(ax, 9.56, 1.64, 3.28, 1.08,
             "后端反哺前端闭环\n• 说话人线索引导目标提取\n• 语义先验修复强混响丢字",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.1)

    draw_arrow(ax, (11.20, 4.34), (11.20, 4.16), color=PALETTE["teal"], lw=1.25)
    draw_arrow(ax, (11.20, 2.96), (11.20, 2.76), color=PALETTE["blue"], lw=1.25)

    # Forward bridges between zones
    draw_arrow(ax, (4.37, 3.68), (4.65, 3.68), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (4.37, 2.26), (4.65, 2.26), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (9.07, 3.68), (9.35, 3.68), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (9.07, 2.26), (9.35, 2.26), color=PALETTE["ink"], lw=1.6)

    # Dedicated clean feedback highway in the gutter (y=1.28) from Zone 3 back to Zone 1
    ax.plot([11.20, 11.20, 2.26], [1.60, 1.29, 1.29], color=PALETTE["blue"], lw=1.25, ls="--", zorder=4)
    draw_arrow(ax, (2.26, 1.29), (2.26, 1.60), color=PALETTE["blue"], lw=1.25, ls="--")
    draw_box(ax, 5.20, 1.18, 3.30, 0.22, "语义 / 说话人先验反馈引导前端目标提取",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.75, fontsize=6.45, text_color=PALETTE["blue"], rounding=0.05, zorder=5)

    # ---- Bottom Banner: Hearing Aid < 5 ms Comb-Filter Wall with real mini frequency plot ----
    draw_box(ax, 0.18, 0.12, 12.84, 0.96, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.15, rounding=0.09)
    # Left inset: Comb-filter transfer function |1 + g e^{-j 2 pi f tau}|
    ax.add_patch(Rectangle((0.36, 0.24), 2.96, 0.72, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.85, zorder=4))
    f_hz = np.linspace(0, 1000, 220)
    f_x = 0.44 + 2.80 * (f_hz / 1000.0)
    # tau = 10 ms -> notches every 100 Hz (deep rust comb)
    mag_10 = np.abs(1.0 + 0.85 * np.exp(-1j * 2 * np.pi * f_hz * 0.010)) / 1.85
    # tau = 2 ms -> gentle smooth passband (teal)
    mag_2 = np.abs(1.0 + 0.35 * np.exp(-1j * 2 * np.pi * f_hz * 0.002)) / 1.35
    ax.plot(f_x, 0.40 + 0.36 * mag_10, color=PALETTE["rust"], lw=1.05, zorder=5)
    ax.plot(f_x, 0.40 + 0.36 * mag_2, color=PALETTE["teal"], lw=1.15, ls="--", zorder=5)
    ax.text(1.84, 0.87, r"梳状滤波幅度 ($\Delta\tau=10\ \mathrm{ms}$ 红 vs $2\ \mathrm{ms}$ 绿)",
            ha="center", va="center", fontsize=6.05, color=PALETTE["ink"], zorder=6)
    ax.text(1.84, 0.275, r"频率 $f$ ($0\text{–}1\ \mathrm{kHz}$ 周期深陷)", ha="center", va="bottom", fontsize=5.8, color=PALETTE["muted"], zorder=6)

    ax.text(
        3.50, 0.92,
        r"极端物理延迟硬约束——助听器 $< 5\ \mathrm{ms}$ 梳状滤波墙与 Semantic Hearing：",
        ha="left", va="center", fontsize=7.65, fontweight=600, color=PALETTE["rust"], zorder=5,
    )
    ax.text(
        3.50, 0.73,
        "• 开放式耳道直达声与放大声若相差 " + r"$> 5\text{–}10\ \mathrm{ms}$" + " 会叠加出剧烈周期性梳状滤波金属失真，彻底排除 " + r"$80\ \mathrm{ms}$" + " 级自回归 Codec；\n"
        "• 唯有亚 " + r"$5\ \mathrm{ms}$" + " 因果轻量波束/分离前端（如 Semantic Hearing 目标类别门控）可驻留耳内 DSP，高阶语义对话异步旁路至手机/云端。",
        ha="left", va="top", fontsize=7.05, color=PALETTE["ink"], linespacing=1.36, zorder=5,
    )

    return save_concept_png(fig, FIG_DIR / "fig130_concept_array_to_omni_bridge.png")


def make_fig131_concept_foa_so3_sing_sensing() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.4), (0, 13.2), (0, 6.4),
        r"FOA 一阶全景声 $\mathrm{SO}(3)$ 球谐旋转等变 vs. SING 单麦物理微结构频谱凹口空间传感",
    )

    # ---- Left Panel (a): FOA AmbiX + Real 3D Sphere SO(3) Rotation + Wigner-D Block Matrix ----
    draw_box(ax, 0.18, 0.20, 6.48, 5.88, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.60, 6.16, 0.38,
             r"(a) FOA 一阶全景声 (AmbiX ACN/SN3D) 与 $\mathrm{SO}(3)$ 线性无损旋转",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Sub-panel (a-1) Top-Left: True orthographic 3D Unit Sphere S^2 + SO(3) rotation vectors
    draw_box(ax, 0.34, 3.52, 2.74, 1.94, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.08)
    ax.text(1.71, 5.33, r"单位球面 $S^2$ 与 $\mathrm{SO}(3)$ 旋转", ha="center", va="center", fontsize=7.15, fontweight=600, color=PALETTE["blue"], zorder=5)

    scx, scy, sr = 1.68, 4.30, 0.64
    az, el = np.deg2rad(35.0), np.deg2rad(22.0)

    def proj3d(px: np.ndarray | float, py: np.ndarray | float, pz: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        u = -px * np.sin(az) + py * np.cos(az)
        v = -px * np.sin(el) * np.cos(az) - py * np.sin(el) * np.sin(az) + pz * np.cos(el)
        return scx + sr * u, scy + sr * v

    # Outer sphere circle
    ax.add_patch(Circle((scx, scy), sr, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.05, alpha=0.55, zorder=4))
    # Equator (z=0): front vs back half
    phi_eq = np.linspace(0, 2 * np.pi, 180)
    xe, ye, ze = np.cos(phi_eq), np.sin(phi_eq), np.zeros_like(phi_eq)
    depth_e = xe * np.cos(el) * np.cos(az) + ye * np.cos(el) * np.sin(az)
    ue, ve = proj3d(xe, ye, ze)
    ax.plot(np.where(depth_e >= 0, ue, np.nan), np.where(depth_e >= 0, ve, np.nan), color=PALETTE["slate"], lw=0.85, alpha=0.75, zorder=5)
    ax.plot(np.where(depth_e < 0, ue, np.nan), np.where(depth_e < 0, ve, np.nan), color=PALETTE["slate"], lw=0.7, ls="--", alpha=0.45, zorder=4)
    # Prime meridian (y=0)
    th_m = np.linspace(0, 2 * np.pi, 180)
    xm, ym, zm = np.cos(th_m), np.zeros_like(th_m), np.sin(th_m)
    depth_m = xm * np.cos(el) * np.cos(az) + zm * np.sin(el)
    um, vm = proj3d(xm, ym, zm)
    ax.plot(np.where(depth_m >= 0, um, np.nan), np.where(depth_m >= 0, vm, np.nan), color=PALETTE["line"], lw=0.8, zorder=4)
    ax.plot(np.where(depth_m < 0, um, np.nan), np.where(depth_m < 0, vm, np.nan), color=PALETTE["line"], lw=0.65, ls=":", zorder=4)

    # 3D right-handed coordinate axes (+X, +Y, +Z)
    for vec, lbl, off in [
        ((1.24, 0.0, 0.0), r"$+X$", (-0.08, -0.09)),
        ((0.0, 1.24, 0.0), r"$+Y$", (0.10, -0.05)),
        ((0.0, 0.0, 1.22), r"$+Z$", (0.14, -0.02)),
    ]:
        px1, py1 = proj3d(*vec)
        draw_arrow(ax, (scx, scy), (px1, py1), color=PALETTE["slate"], lw=0.9, style="-|>,head_length=4.0,head_width=2.4", zorder=5)
        ax.text(px1 + off[0], py1 + off[1], lbl, ha="center", va="center", fontsize=6.6, color=PALETTE["slate"], zorder=6)

    # Source unit vector u (blue) and rotated vector u' = R u (rust) + geodesic arc on S^2
    u0 = np.array([0.74, 0.22, 0.635])
    u0 /= np.linalg.norm(u0)
    # Rotate around Z by +48 deg and tilt slightly
    ang_r = np.deg2rad(52.0)
    Rz = np.array([[np.cos(ang_r), -np.sin(ang_r), 0.0], [np.sin(ang_r), np.cos(ang_r), 0.0], [0.0, 0.0, 1.0]])
    u1 = Rz @ u0
    u1 = u1 / np.linalg.norm(u1)

    p_u0 = proj3d(*u0)
    p_u1 = proj3d(*u1)
    draw_arrow(ax, (scx, scy), p_u0, color=PALETTE["blue"], lw=1.65, style="-|>,head_length=5.0,head_width=3.0", zorder=7)
    draw_arrow(ax, (scx, scy), p_u1, color=PALETTE["rust"], lw=1.65, style="-|>,head_length=5.0,head_width=3.0", zorder=7)
    ax.scatter([p_u0[0]], [p_u0[1]], s=18, color=PALETTE["blue"], zorder=8)
    ax.scatter([p_u1[0]], [p_u1[1]], s=18, color=PALETTE["rust"], zorder=8)
    ax.text(p_u0[0] - 0.16, p_u0[1] + 0.08, r"$\mathbf{u}$", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], zorder=8)
    ax.text(p_u1[0] + 0.24, p_u1[1] + 0.05, r"$\mathbf{R}\mathbf{u}$", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=8)

    # Geodesic rotation arc on sphere from u0 to u1
    ts = np.linspace(0.06, 0.92, 40)
    arc_pts = np.array([(1 - t) * u0 + t * u1 for t in ts])
    arc_pts /= np.linalg.norm(arc_pts, axis=1, keepdims=True)
    au, av = proj3d(arc_pts[:, 0], arc_pts[:, 1], arc_pts[:, 2])
    ax.plot(au, av, color=PALETTE["ochre"], lw=1.5, zorder=7)
    draw_arrow(ax, (au[-3], av[-3]), (au[-1], av[-1]), color=PALETTE["ochre"], lw=1.4, style="-|>,head_length=4.2,head_width=2.6", zorder=8)
    ax.text(au[len(au) // 2] + 0.02, av[len(av) // 2] + 0.13, r"$\mathbf{R}$", ha="center", va="center", fontsize=7.4, color=PALETTE["ochre"], fontweight=600, zorder=8)

    # Sub-panel (a-2) Top-Right: 4 Spherical Harmonic Polar Lobes + 4x4 Wigner-D Block Matrix
    draw_box(ax, 3.22, 4.48, 3.28, 0.98, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, rounding=0.07)
    ax.text(4.86, 5.34, "AmbiX 4 阶球谐极性通道（ACN 0–3）", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["slate"], zorder=5)
    ly = 4.94
    # W
    ax.add_patch(Circle((3.64, ly), 0.19, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.05, zorder=5))
    ax.text(3.64, ly, "+", ha="center", va="center", fontsize=7.2, color=PALETTE["blue"], zorder=6)
    ax.text(3.64, 4.62, r"$W$ (0)", ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])
    # Y
    ax.add_patch(Ellipse((4.32, ly), 0.26, 0.17, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=5))
    ax.add_patch(Ellipse((4.58, ly), 0.26, 0.17, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=0.95, zorder=5))
    ax.text(4.32, ly, "+", ha="center", va="center", fontsize=6.4, color=PALETTE["teal"], zorder=6)
    ax.text(4.58, ly, "-", ha="center", va="center", fontsize=6.4, color=PALETTE["rust"], zorder=6)
    ax.text(4.45, 4.62, r"$Y$ (1)", ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])
    # Z
    ax.add_patch(Ellipse((5.26, ly + 0.11), 0.17, 0.23, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=5))
    ax.add_patch(Ellipse((5.26, ly - 0.11), 0.17, 0.23, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=0.95, zorder=5))
    ax.text(5.26, ly + 0.11, "+", ha="center", va="center", fontsize=6.2, color=PALETTE["teal"], zorder=6)
    ax.text(5.26, ly - 0.11, "-", ha="center", va="center", fontsize=6.2, color=PALETTE["rust"], zorder=6)
    ax.text(5.26, 4.62, r"$Z$ (2)", ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])
    # X
    ax.add_patch(Ellipse((5.96, ly - 0.06), 0.23, 0.15, angle=35, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=5))
    ax.add_patch(Ellipse((6.18, ly + 0.06), 0.23, 0.15, angle=35, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=0.95, zorder=5))
    ax.text(5.96, ly - 0.06, "+", ha="center", va="center", fontsize=6.2, color=PALETTE["teal"], zorder=6)
    ax.text(6.18, ly + 0.06, "-", ha="center", va="center", fontsize=6.2, color=PALETTE["rust"], zorder=6)
    ax.text(6.07, 4.62, r"$X$ (3)", ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])

    # Wigner-D 4x4 block-diagonal structure visual
    draw_box(ax, 3.22, 3.52, 3.28, 0.86, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, rounding=0.07)
    ax.text(3.34, 4.02, r"$\mathbf{b}' = \mathbf{D}^{(1)}(\mathbf{R})\,\mathbf{b}$" + "\n" + r"正交块对角阵",
            ha="left", va="center", fontsize=7.0, color=PALETTE["teal"], linespacing=1.30, zorder=5)
    # 4x4 visual block matrix on right
    mx0, my0, mc = 5.18, 3.60, 0.165
    # Top-left 1x1 block (W invariant)
    ax.add_patch(Rectangle((mx0, my0 + 3 * mc), mc, mc, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.text(mx0 + mc / 2, my0 + 3.5 * mc, "1", ha="center", va="center", fontsize=6.3, color="#FFFFFF", fontweight=600, zorder=6)
    # Off-diagonal zero blocks
    ax.add_patch(Rectangle((mx0 + mc, my0 + 3 * mc), 3 * mc, mc, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.7, zorder=5))
    ax.text(mx0 + 2.5 * mc, my0 + 3.5 * mc, r"$\mathbf{0}^T$", ha="center", va="center", fontsize=6.0, color=PALETTE["muted"], zorder=6)
    ax.add_patch(Rectangle((mx0, my0), mc, 3 * mc, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.7, zorder=5))
    ax.text(mx0 + 0.5 * mc, my0 + 1.5 * mc, r"$\mathbf{0}$", ha="center", va="center", fontsize=6.0, color=PALETTE["muted"], zorder=6)
    # Bottom-right 3x3 SO(3) rotation block
    ax.add_patch(Rectangle((mx0 + mc, my0), 3 * mc, 3 * mc, facecolor=PALETTE["teal"], edgecolor="#FFFFFF", lw=0.9, alpha=0.88, zorder=5))
    ax.text(mx0 + 2.5 * mc, my0 + 1.5 * mc, r"$\mathbf{R}_{3\times 3}$", ha="center", va="center", fontsize=6.8, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(mx0 + 4.0 * mc + 0.06, my0 + 3.5 * mc, r"$W$", ha="left", va="center", fontsize=5.8, color=PALETTE["blue"], zorder=6)
    ax.text(mx0 + 4.0 * mc + 0.06, my0 + 1.5 * mc, r"$Y,Z,X$", ha="left", va="center", fontsize=5.8, color=PALETTE["teal"], zorder=6)

    # Middle physics & equivariance boxes
    draw_box(ax, 0.34, 2.24, 2.94, 1.08,
             "物理特征：有功声强与扩散度\n"
             r"$\vec{I}_a(f,t) = \mathrm{Re}\{W^*(f,t)\,\vec{v}(f,t)\}$" + "\n"
             r"直达方向 $\mathrm{DOA}\ (\theta,\phi)$ 与扩散度 $\psi \in [0,1]$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.0)
    draw_box(ax, 3.56, 2.24, 2.94, 1.08,
             r"头部转动 $\mathbf{R}\in\mathrm{SO}(3)$ 严格等变" + "\n"
             r"无需重录，直接作 $4\times 4$ 正交变换" + "\n"
             "零失真校准 3D 声场与数据增强",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.0)
    draw_arrow(ax, (3.31, 2.78), (3.53, 2.78), color=PALETTE["ink"], lw=1.35)

    draw_box(ax, 0.34, 0.38, 6.16, 1.66,
             "空间音频语言模型接入（Spatial-AST / BAT / Spatial-Omni）：\n"
             "• 4 通道 AmbiX " + r"$[W, Y, Z, X]$" + " 完整编码方位角 " + r"$\theta$" + "、俯仰角 " + r"$\phi$" + " 与声场混响扩散度 " + r"$\psi$" + "\n"
             "• 利用正交 Wigner-" + r"$D^{(1)}(\mathbf{R})$" + " 可执行 3D 物理级旋转增强，彻底解耦声源方向与语料内容\n"
             "• 跨仓红线：严防与旧标准 FuMa " + r"$[W/\sqrt{2}, X, Y, Z]$" + " 混用（否则方位偏转 " + r"$90^\circ$" + " 且俯仰反转）",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05, ha="left", pad_x=0.12)

    # ---- Right Panel (b): SING Single Monaural Mic + Physical Microstructure ----
    draw_box(ax, 6.84, 0.20, 6.18, 5.88, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.00, 5.60, 5.86, 0.38, "(b) SING（arXiv:2504.08907）：单支单声道麦克风物理微结构传感",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top-left sub-diagram: Asymmetric micro-cavity shell + incoming wavefronts
    draw_box(ax, 7.00, 3.52, 2.58, 1.94, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, rounding=0.08)
    ax.text(8.29, 5.33, "单麦 + 亚厘米物理微腔外壳", ha="center", va="center", fontsize=7.15, fontweight=600, color=PALETTE["rust"])
    shell = Polygon([(7.66, 4.02), (8.86, 3.96), (9.04, 4.54), (8.56, 4.94), (7.80, 4.78)],
                    closed=True, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.25, zorder=4)
    ax.add_patch(shell)
    # Internal asymmetric acoustic baffles (create direction-dependent diffraction notches)
    ax.plot([7.92, 8.20], [4.54, 4.66], color=PALETTE["ochre"], lw=1.1, zorder=5)
    ax.plot([8.52, 8.76], [4.38, 4.18], color=PALETTE["ochre"], lw=1.1, zorder=5)
    ax.add_patch(Circle((8.30, 4.42), 0.165, facecolor=PALETTE["rust"], edgecolor="#FFFFFF", lw=1.0, zorder=6))
    ax.text(8.30, 4.42, "Mic", ha="center", va="center", fontsize=6.1, color="#FFFFFF", fontweight=600, zorder=7)
    # Wave arcs + arrows for theta_1 and theta_2
    draw_arrow(ax, (7.12, 4.86), (7.68, 4.60), color=PALETTE["blue"], lw=1.3)
    ax.text(7.16, 4.98, r"$\theta_1$", fontsize=7.4, color=PALETTE["blue"], fontweight=600)
    draw_arrow(ax, (9.42, 4.78), (8.94, 4.54), color=PALETTE["teal"], lw=1.3)
    ax.text(9.26, 4.90, r"$\theta_2$", fontsize=7.4, color=PALETTE["teal"], fontweight=600)
    ax.text(8.29, 3.69, "仅 1 路 ADC · 零多麦同步开销", ha="center", va="center", fontsize=6.85, color=PALETTE["rust"])

    # Top-right sub-diagram: Axes-framed spectral notch transfer function |H(theta, f)|
    draw_box(ax, 9.78, 3.52, 3.08, 1.94, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, rounding=0.08)
    ax.text(11.32, 5.33, r"方向相关频谱凹口指纹 $|H(\theta, f)|$", ha="center", va="center", fontsize=7.1, fontweight=600, color=PALETTE["plum"])
    # Framed mini plot area
    px0, py0, pw, ph = 10.12, 3.84, 2.58, 1.24
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE["slate"], lw=0.85, zorder=4)
    for gy in [0.33, 0.67]:
        ax.plot([px0, px0 + pw], [py0 + gy * ph, py0 + gy * ph], color=PALETTE["line"], lw=0.55, ls=":", zorder=4)
    t_norm = np.linspace(0, 1, 140)
    fx = px0 + pw * t_norm
    y_th1 = py0 + ph * (0.90 - 0.56 * np.exp(-((t_norm - 0.30) / 0.065) ** 2) - 0.32 * np.exp(-((t_norm - 0.78) / 0.07) ** 2))
    y_th2 = py0 + ph * (0.70 - 0.44 * np.exp(-((t_norm - 0.58) / 0.065) ** 2) - 0.24 * np.exp(-((t_norm - 0.18) / 0.06) ** 2))
    ax.plot(fx, y_th1, color=PALETTE["blue"], lw=1.4, zorder=5)
    ax.plot(fx, y_th2, color=PALETTE["teal"], lw=1.4, ls="--", zorder=5)
    # Vertical notch markers
    ax.plot([px0 + 0.30 * pw, px0 + 0.30 * pw], [py0, py0 + 0.34 * ph], color=PALETTE["blue"], lw=0.8, ls=":", zorder=5)
    ax.plot([px0 + 0.58 * pw, px0 + 0.58 * pw], [py0, py0 + 0.26 * ph], color=PALETTE["teal"], lw=0.8, ls=":", zorder=5)
    notch_bbox = {"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 1.0}
    ax.text(px0 + 0.30 * pw, py0 + 0.05, r"$\theta_1$ 凹口", ha="center", va="bottom", fontsize=6.3, color=PALETTE["blue"], zorder=6, bbox=notch_bbox)
    ax.text(px0 + 0.58 * pw, py0 + 0.05, r"$\theta_2$ 凹口", ha="center", va="bottom", fontsize=6.3, color=PALETTE["teal"], zorder=6, bbox=notch_bbox)
    ax.text(px0 - 0.06, py0 + 0.55 * ph, "dB", ha="right", va="center", fontsize=6.2, color=PALETTE["muted"], rotation=90)
    ax.text(px0 + pw / 2, 3.66, r"频率 $f$ ($2\text{–}16\ \mathrm{kHz}$，方向编码入频谱)", ha="center", va="center", fontsize=6.3, color=PALETTE["muted"])

    draw_arrow(ax, (9.60, 4.49), (9.76, 4.49), color=PALETTE["ink"], lw=1.25)

    # Downstream Omni LM joint decoding box
    draw_box(ax, 7.00, 2.24, 5.86, 1.08,
             "单通道高频谱输入 → 全模态大模型联合解码器\n"
             "同时输出：[语音语义转写 / 声学事件] + [3D 声源方位角与俯仰角 " + r"$(\theta,\phi)$" + "]\n"
             "物理直觉：模仿人类外耳廓 (HRTF) 用高频谐振凹口将 3D 方向折叠进单通道频谱",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=7.05)
    draw_arrow(ax, (11.32, 3.48), (11.32, 3.35), color=PALETTE["plum"], lw=1.35)

    # Structured FOA vs SING Comparison Table (bottom of right panel)
    draw_box(ax, 7.00, 0.38, 5.86, 1.66, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(9.93, 1.88, "FOA 球谐阵列 vs. SING 单麦微腔工程边界对照", ha="center", va="center", fontsize=7.2, fontweight=600, color=PALETTE["slate"])
    # Header row
    draw_box(ax, 7.12, 1.48, 1.24, 0.28, "对比维度", fc=TINTS["slate"], ec=PALETTE["line"], lw=0.7, fontsize=6.6, rounding=0.03)
    draw_box(ax, 8.40, 1.48, 2.18, 0.28, "FOA (4 麦 AmbiX)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.7, fontsize=6.6, text_color=PALETTE["blue"], rounding=0.03)
    draw_box(ax, 10.62, 1.48, 2.12, 0.28, "SING (单麦微腔)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.7, fontsize=6.6, text_color=PALETTE["rust"], rounding=0.03)
    comp_rows = [
        ("物理与等变", r"$\mathrm{SO}(3)$ 严格旋转等变 · 强抗混响", "依赖高频凹口 · 须校准壳体传递函数"),
        ("功耗与形态", "4 路同步 ADC · 会议室/VR/机器人", "仅 1 路 ADC · 耳机/智能眼镜/胸针"),
    ]
    for ridx, (dim, c1, c2) in enumerate(comp_rows):
        ry = 1.00 - ridx * 0.48
        draw_box(ax, 7.12, ry, 1.24, 0.42, dim, fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.65, fontsize=6.5, rounding=0.03)
        draw_box(ax, 8.40, ry, 2.18, 0.42, c1, fc="#FFFFFF", ec=PALETTE["line"], lw=0.65, fontsize=6.45, rounding=0.03)
        draw_box(ax, 10.62, ry, 2.12, 0.42, c2, fc="#FFFFFF", ec=PALETTE["line"], lw=0.65, fontsize=6.45, rounding=0.03)

    return save_concept_png(fig, FIG_DIR / "fig131_concept_foa_so3_sing_sensing.png")


# ---------------------------------------------------------------------------
# Chapter 15 Concept Diagrams: fig132 .. fig133
# ---------------------------------------------------------------------------

def make_fig132_concept_continuous_lm_calm_vibevoice() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.6), (0, 13.2), (0, 6.6),
        "范式 F 无 Tokenizer 连续潜空间两大旗舰架构对照：Kyutai CALM / Pocket-TTS vs. Microsoft VibeVoice",
    )

    # ---- Left Panel (a): Kyutai CALM / Pocket-TTS ----
    draw_box(ax, 0.18, 1.56, 6.30, 4.74, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.82, 5.98, 0.38,
             r"(a) Kyutai CALM / Pocket-TTS：连续 Mimi-VAE + LSD 单步流头 ($N_{\mathrm{FE}}=1$)",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top architecture flow
    draw_box(ax, 0.36, 4.76, 1.72, 0.90,
             r"$24\ \mathrm{kHz}$ 连续波形" + "\n→ 连续 Mimi-VAE\n" + r"$12.5\ \mathrm{Hz}$ 连续潜态" + "\n（彻底移除 RVQ）",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.85)
    draw_box(ax, 2.38, 4.76, 1.80, 0.90,
             "自回归连续 LM\n接收连续潜态 " + r"$\mathbf{z}_t$" + "\n与文本条件，输出\n隐藏状态 " + r"$\mathbf{h}_t$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=6.85)
    draw_box(ax, 4.48, 4.76, 1.82, 0.90,
             "LSD 单步流映射头\nLagrangian Self-\nDistillation " + r"($N_{\mathrm{FE}}=1$)" + "\n采样 " + r"$\hat{\mathbf{z}}_{t+1}$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=6.85)
    draw_arrow(ax, (2.11, 5.21), (2.34, 5.21), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (4.21, 5.21), (4.44, 5.21), color=PALETTE["rust"], lw=1.35)

    # Middle visual mechanisms: (1) Bimodal Density vs MSE Blur, (2) Multi-step ODE vs LSD 1-step
    draw_box(ax, 0.36, 2.86, 2.90, 1.68, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(1.81, 4.40, "为何拒绝 MSE 改用连续流分布头？", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["blue"], zorder=5)
    # Bimodal distribution curve
    gx0, gy0, gw, gh = 0.54, 3.30, 2.54, 0.86
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color=PALETTE["slate"], lw=0.8, zorder=4)
    xs = np.linspace(-2.5, 2.5, 160)
    pdf = 0.88 * np.exp(-((xs + 1.05) / 0.52) ** 2) + 0.78 * np.exp(-((xs - 1.10) / 0.55) ** 2)
    px = gx0 + gw * (xs + 2.5) / 5.0
    py = gy0 + gh * pdf
    ax.fill_between(px, gy0, py, color=TINTS["blue"], alpha=0.85, zorder=4)
    ax.plot(px, py, color=PALETTE["blue"], lw=1.35, zorder=5)
    # MSE mean sits in the valley!
    mse_x = gx0 + gw * 0.50
    ax.plot([mse_x, mse_x], [gy0, gy0 + 0.58 * gh], color=PALETTE["rust"], lw=1.1, ls="--", zorder=6)
    ax.scatter([mse_x], [gy0 + 0.08 * gh], s=26, color=PALETTE["rust"], marker="x", lw=1.6, zorder=7)
    ax.text(mse_x, gy0 + 0.64 * gh, "MSE 均值\n(谷底嗡嗡声)", ha="center", va="bottom", fontsize=5.8, color=PALETTE["rust"], zorder=7)
    # Flow samples sit on modes!
    m1_x = gx0 + gw * (-1.05 + 2.5) / 5.0
    m2_x = gx0 + gw * (1.10 + 2.5) / 5.0
    ax.scatter([m1_x, m2_x], [gy0 + 0.88 * gh, gy0 + 0.78 * gh], s=24, color=PALETTE["teal"], zorder=7)
    ax.text(m1_x - 0.08, gy0 + 0.90 * gh, "流采样", ha="right", va="center", fontsize=5.8, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(1.81, 3.04, r"多峰 $p(\mathbf{z}_{t+1}\mid\mathbf{h}_t)$ 须分布采样", ha="center", va="center", fontsize=6.45, color=PALETTE["ink"], zorder=5)

    draw_box(ax, 3.42, 2.86, 2.88, 1.68, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.07)
    ax.text(4.86, 4.40, r"LSD 蒸馏：$N_{\mathrm{FE}}=16 \to 1$ 步", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["rust"], zorder=5)
    # Curved multi-step ODE vs single straight LSD jump
    p_eps = (3.86, 3.38)
    p_z = (5.92, 3.96)
    t_ode = np.linspace(0, 1, 50)
    ox = p_eps[0] + (p_z[0] - p_eps[0]) * t_ode
    oy = p_eps[1] + (p_z[1] - p_eps[1]) * t_ode + 0.26 * np.sin(np.pi * t_ode)
    ax.plot(ox, oy, color=PALETTE["slate"], lw=1.2, ls="--", zorder=5)
    ax.scatter(ox[4::8], oy[4::8], s=14, color=PALETTE["slate"], zorder=6)
    ax.text(4.78, 4.06, r"传统多步 ODE ($N_{\mathrm{FE}}=16$)", ha="center", va="bottom", fontsize=5.9, color=PALETTE["muted"], zorder=6)
    draw_arrow(ax, p_eps, p_z, color=PALETTE["rust"], lw=2.0, style="-|>,head_length=6.0,head_width=3.6", zorder=7)
    ax.scatter([p_eps[0], p_z[0]], [p_eps[1], p_z[1]], s=28, color=[PALETTE["slate"], PALETTE["teal"]], zorder=8)
    ax.text(p_eps[0], p_eps[1] - 0.14, r"$\boldsymbol{\epsilon}\sim\mathcal{N}(0,\mathbf{I})$", ha="center", va="top", fontsize=6.2, color=PALETTE["slate"], zorder=7)
    ax.text(p_z[0], p_z[1] - 0.15, r"$\hat{\mathbf{z}}_{t+1}$", ha="center", va="top", fontsize=6.8, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(4.92, 3.44, r"LSD 单步直达 ($N_{\mathrm{FE}}=1$)", ha="center", va="center", fontsize=6.35, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(4.86, 3.04, "arXiv:2505.18825 · 消除步进延迟墙", ha="center", va="center", fontsize=6.25, color=PALETTE["muted"], zorder=5)

    # Bottom causal decoder bar
    draw_box(ax, 0.36, 1.72, 5.94, 0.96,
             r"因果流式连续 Mimi 解码器 → $24\ \mathrm{kHz}$ 实时高保真波形输出" + "\n"
             "• 彻底消除离散 RVQ 量化上限，同时避免多步扩散 " + r"($N_{\mathrm{FE}}=10\text{–}32$)" + " 的端侧算力瓶颈\n"
             "• 适合极低首包延迟交互与手机/端侧实时流式发声（Pocket-TTS）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.95, ha="left", pad_x=0.12)
    draw_arrow(ax, (5.39, 4.72), (5.39, 4.58), color=PALETTE["rust"], lw=1.2)
    draw_arrow(ax, (3.33, 2.82), (3.33, 2.71), color=PALETTE["teal"], lw=1.25)

    # ---- Right Panel (b): Microsoft VibeVoice ----
    draw_box(ax, 6.72, 1.56, 6.30, 4.74, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 6.88, 5.82, 5.98, 0.38,
             r"(b) Microsoft VibeVoice：$7.5\ \mathrm{Hz}$ 双路连续编码 + 4 层 Next-Token Diffusion",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.95, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top dual-encoder flow
    draw_box(ax, 6.90, 5.20, 1.82, 0.48, "连续语义编码器\n" + r"$7.5\ \mathrm{Hz}$ 超低帧率", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=6.75)
    draw_box(ax, 6.90, 4.62, 1.82, 0.48, r"连续声学 $\sigma\text{-VAE}$" + "\n" + r"$7.5\ \mathrm{Hz}$ 稳方差防塌缩", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=6.75)
    draw_box(ax, 9.02, 4.66, 1.76, 0.98, "Qwen2.5 主干\n融合双路潜态 +\n多角色脚本，支撑\n" + r"$90\ \mathrm{min}$ 长程", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=6.85)
    draw_box(ax, 11.06, 4.66, 1.78, 0.98, "4 层轻量\nNext-Token\nDiffusion 头\n预测多峰 " + r"$\mathbf{z}_t$", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=6.85)
    draw_arrow(ax, (8.75, 5.44), (8.98, 5.28), color=PALETTE["blue"], lw=1.2)
    draw_arrow(ax, (8.75, 4.86), (8.98, 5.02), color=PALETTE["ochre"], lw=1.2)
    draw_arrow(ax, (10.81, 5.15), (11.02, 5.15), color=PALETTE["plum"], lw=1.35)

    # Middle visual mechanisms: (1) 90-min Frame Budget Bars, (2) sigma-VAE Variance Stabilization
    draw_box(ax, 6.90, 2.86, 3.06, 1.62, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07)
    ax.text(8.43, 4.34, r"$90\ \mathrm{min}$ 播客音频帧长压缩对比", ha="center", va="center", fontsize=6.85, fontweight=600, color=PALETTE["teal"], zorder=5)
    bar_x0 = 7.64
    bar_max_w = 2.02
    # 64K context limit vertical dashed line (64k / 270k)
    x_64k = bar_x0 + bar_max_w * (64.0 / 270.0)
    ax.plot([x_64k, x_64k], [3.08, 4.18], color=PALETTE["rust"], lw=0.95, ls="--", zorder=5)
    ax.text(x_64k + 0.04, 3.06, "64K 上下文上限", ha="left", va="center", fontsize=5.6, color=PALETTE["rust"], zorder=6)
    bars = [
        (3.92, "50 Hz", 270.0, "270k 帧", PALETTE["slate"]),
        (3.58, "12.5 Hz", 67.5, "67.5k 帧", PALETTE["blue"]),
        (3.24, "7.5 Hz", 40.5, "40.5k (入窗)", PALETTE["teal"]),
    ]
    for by, blbl, val, vtxt, bcol in bars:
        bw = bar_max_w * (val / 270.0)
        ax.add_patch(Rectangle((bar_x0, by), bw, 0.21, facecolor=bcol, edgecolor="none", alpha=0.86, zorder=5))
        ax.text(bar_x0 - 0.07, by + 0.105, blbl, ha="right", va="center", fontsize=6.1, color=PALETTE["ink"], zorder=6)
        if val > 150:
            ax.text(bar_x0 + bw - 0.08, by + 0.105, vtxt, ha="right", va="center", fontsize=5.9, color="#FFFFFF", fontweight=600, zorder=6)
        elif val < 64.0:
            ax.text(x_64k + 0.08, by + 0.105, vtxt, ha="left", va="center", fontsize=6.0, color=bcol, fontweight=600, zorder=6)
        else:
            ax.text(bar_x0 + bw + 0.06, by + 0.105, vtxt, ha="left", va="center", fontsize=6.0, color=bcol, fontweight=600, zorder=6)

    draw_box(ax, 10.12, 2.86, 2.72, 1.62, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.07)
    ax.text(11.48, 4.34, r"$\sigma\text{-VAE}$ 固定方差防长程塌缩", ha="center", va="center", fontsize=6.8, fontweight=600, color=PALETTE["ochre"], zorder=5)
    sx0, sy0, sw, sh = 10.34, 3.24, 2.30, 0.88
    ax.plot([sx0, sx0, sx0 + sw], [sy0 + sh, sy0, sy0], color=PALETTE["slate"], lw=0.8, zorder=4)
    ts_v = np.linspace(0, 1, 80)
    # Vanilla VAE variance collapse/drift (rust dashed)
    y_van = sy0 + sh * (0.78 * np.exp(-2.6 * ts_v) + 0.08)
    # sigma-VAE constant variance floor (teal solid)
    y_sig = sy0 + sh * (0.64 + 0.03 * np.sin(10 * ts_v))
    ax.plot(sx0 + sw * ts_v, y_van, color=PALETTE["rust"], lw=1.25, ls="--", zorder=5)
    ax.plot(sx0 + sw * ts_v, y_sig, color=PALETTE["teal"], lw=1.4, zorder=5)
    ax.text(sx0 + sw - 0.04, sy0 + 0.72 * sh, r"$\sigma\text{-VAE}$ 稳态", ha="right", va="bottom", fontsize=5.9, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(sx0 + sw - 0.04, sy0 + 0.28 * sh, "普通 VAE 塌缩", ha="right", va="bottom", fontsize=5.8, color=PALETTE["rust"], zorder=6)
    ax.text(11.48, 3.04, r"固定先验 $\sigma$ 抑制自回归漂移", ha="center", va="center", fontsize=6.25, color=PALETTE["muted"], zorder=5)

    # Bottom takeaway for VibeVoice
    draw_box(ax, 6.90, 1.72, 5.94, 0.96,
             "超低帧率长程优势与轻扩散头协同：\n"
             "• 单上下文窗口即可连贯生成 4 人自然轮次插话、笑声与长程音色一致的 90 分钟播客；\n"
             "• 逐 token 扩散头仅 4 层 MLP/DiT，计算开销远低于主干自注意力，兼顾质量与长程吞吐。",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.95, ha="left", pad_x=0.12)

    # ---- Bottom Strip: Unified Paradigm F Taxonomy ----
    draw_box(ax, 0.18, 0.18, 12.84, 1.18, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.2, rounding=0.09)
    ax.text(6.60, 1.19, "范式 F 无 Tokenizer 连续潜空间语言模型完整谱系速览", ha="center", va="center", fontsize=8.3, fontweight=600, color=PALETTE["plum"])
    fam = [
        (0.34, "MELLE（变分梅尔连续 LM）\n连续梅尔谱 + 高斯采样 + 谱流损失\n验证无离散词表同样可流畅自回归", TINTS["slate"], PALETTE["slate"]),
        (3.52, r"CALM / Pocket-TTS（Kyutai）" + "\n" + r"$12.5\ \mathrm{Hz}$ 连续 Mimi-VAE + LSD 单步" + "\n主打极低流式首包与端侧实时", TINTS["blue"], PALETTE["blue"]),
        (6.70, r"VibeVoice（Microsoft）" + "\n" + r"$7.5\ \mathrm{Hz}$ 双路 $\sigma\text{-VAE}$ + 4 层逐 token 扩散" + "\n主打 90 分钟超长多角色播客生成", TINTS["teal"], PALETTE["teal"]),
        (9.88, r"VoxCPM2（$48\ \mathrm{kHz}$ 广电级）" + "\n" + r"$16\to 48\ \mathrm{kHz}$ 非对称 AudioVAE" + "\n+ LocDiT 局域扩散，中文 " + r"$\mathrm{SIM\text{-}o}=0.795$", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for fx, ftxt, ffc, fec in fam:
        draw_box(ax, fx, 0.28, 2.98, 0.76, ftxt, fc=ffc, ec=fec, lw=0.95, fontsize=6.75)

    return save_concept_png(fig, FIG_DIR / "fig132_concept_continuous_lm_calm_vibevoice.png")


def make_fig133_concept_discrete_diffusion_diffa() -> Path:
    fig, ax = setup_canvas(
        (13.2, 7.1), (0, 13.2), (0, 7.1),
        "吸收掩码离散扩散音频与全模态架构：DIFFA-2 并行解蔽网格 + VRPO、LLaDA-TTS 原位填空与块扩散 KV 缓存",
    )

    # ---- Top Band: DIFFA-2 Dual Adapter + Visual [MASK]-to-Token Parallel Unmasking Lattice + VRPO ----
    draw_box(ax, 0.18, 4.56, 12.84, 2.26, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 6.38, 12.52, 0.34,
             "上层：DIFFA-2 (arXiv:2601.23161) 双语义-声学适配器 + 吸收态并行解蔽网格与 VRPO 偏好闭环",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Left: Dual Audio Adapter
    draw_box(ax, 0.36, 4.92, 2.16, 1.34,
             "双路音频感知适配器\n• 语义分支 (Whisper/SSL)\n• 声学分支 (通用编码)\n拼接注入提示 " + r"$\mathbf{p}_0$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.85)

    # Center-Left (STAR VISUAL): 4-step x 6-pos [MASK]-to-Token Parallel Unmasking Lattice!
    draw_box(ax, 2.78, 4.92, 4.18, 1.34, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, rounding=0.07)
    ax.text(4.87, 6.13, r"吸收态 CTMC ($\mathbf{Q}_{\mathrm{abs}}$) 置信度并行解蔽网格",
            ha="center", va="center", fontsize=6.95, fontweight=600, color=PALETTE["teal"], zorder=5)
    lattice_rows = [
        (r"$t=1.0$", [("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0)]),
        (r"$t=0.6$", [("[M]", 0), (r"$y_2$", 1), ("[M]", 0), ("[M]", 0), (r"$y_5$", 1), ("[M]", 0)]),
        (r"$t=0.2$", [(r"$y_1$", 1), (r"$y_2$", 2), (r"$y_3$", 1), ("[M]", 0), (r"$y_5$", 2), (r"$y_6$", 1)]),
        (r"$t=0.0$", [(r"$y_1$", 2), (r"$y_2$", 2), (r"$y_3$", 2), (r"$y_4$", 1), (r"$y_5$", 2), (r"$y_6$", 2)]),
    ]
    lx0, ly_top = 3.58, 5.83
    cw, ch, cx_gap, cy_gap = 0.46, 0.19, 0.08, 0.055
    for r_idx, (t_lbl, cells) in enumerate(lattice_rows):
        ry = ly_top - r_idx * (ch + cy_gap)
        ax.text(lx0 - 0.10, ry + ch / 2, t_lbl, ha="right", va="center", fontsize=6.15, color=PALETTE["slate"], zorder=5)
        for c_idx, (sym, state) in enumerate(cells):
            cx = lx0 + c_idx * (cw + cx_gap)
            if state == 0:
                fc, ec, tc, ls_c = TINTS["slate"], "#B8B2A6", PALETTE["muted"], "--"
            elif state == 1:
                fc, ec, tc, ls_c = TINTS["ochre"], PALETTE["ochre"], PALETTE["ochre"], "-"
            else:
                fc, ec, tc, ls_c = TINTS["teal"], PALETTE["teal"], PALETTE["teal"], "-"
            ax.add_patch(FancyBboxPatch(
                (cx, ry), cw, ch,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                facecolor=fc, edgecolor=ec, lw=0.85, linestyle=ls_c, zorder=5,
            ))
            ax.text(cx + cw / 2, ry + ch / 2, sym, ha="center", va="center",
                    fontsize=6.1, color=tc, fontweight=600 if state > 0 else "normal", zorder=6)
    # Time direction arrow on far left of lattice
    draw_arrow(ax, (2.92, 5.95), (2.92, 5.10), color=PALETTE["teal"], lw=1.1, style="-|>,head_length=4.5,head_width=2.6", zorder=5)
    ax.text(4.87, 4.98, r"任意顺序并行解蔽（橙=本步新解蔽，绿=已锁定）；紧界 $\mathcal{L}_{\mathrm{ELBO}}$ 为加权掩码交叉熵",
            ha="center", va="center", fontsize=5.85, color=PALETTE["muted"], zorder=5)

    # Center-Right: Bidirectional LLaDA Backbone
    draw_box(ax, 7.22, 4.92, 2.52, 1.34,
             "双向 LLaDA 理解/生成主干\n全注意力同时观察提示 " + r"$\mathbf{p}_0$" + "\n与全部已解蔽 token\n支持语音理解、推理与全模态生成",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.85)

    # Right: VRPO Preference Optimization
    draw_box(ax, 10.00, 4.92, 2.84, 1.34,
             "VRPO 方差缩减偏好优化\n离散扩散无精确 AR 似然 →\n用对偶蒙特卡洛估计 " + r"$\Delta\widehat{\mathrm{ELBO}}$" + "\n显著压低梯度方差，稳步提升听感",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=6.8)

    draw_arrow(ax, (2.55, 5.59), (2.75, 5.59), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.99, 5.59), (7.19, 5.59), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (9.77, 5.59), (9.97, 5.59), color=PALETTE["rust"], lw=1.3)
    # Clean VRPO -> LLaDA feedback channel in dedicated gutter below boxes (y=4.67)
    ax.plot([11.42, 11.42, 8.48], [4.89, 4.67, 4.67], color=PALETTE["rust"], lw=1.2, ls="--", zorder=4)
    draw_arrow(ax, (8.48, 4.67), (8.48, 4.89), color=PALETTE["rust"], lw=1.2, ls="--")
    draw_box(ax, 8.95, 4.58, 2.02, 0.20, r"偏好梯度回传 $\nabla_\theta\Delta\widehat{\mathrm{ELBO}}$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.65, fontsize=5.95, text_color=PALETTE["rust"], rounding=0.04, zorder=5)

    # ---- Middle Band: LLaDA-TTS / Omni-Diffusion Frozen-Context Infilling ----
    draw_box(ax, 0.18, 2.48, 12.84, 1.88, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 3.92, 12.52, 0.34,
             "中层：LLaDA-TTS / Omni-Diffusion 冻结左右上下文原位填空编辑（Bidirectional Infilling）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Visual Token Tile Strip across Prefix -> Masked Infill -> Suffix
    # Prefix group (x=0.38..3.16)
    draw_box(ax, 0.38, 2.66, 2.86, 1.12, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(1.81, 3.63, "冻结左侧上下文（Prefix · 锁定）", ha="center", va="center", fontsize=6.75, fontweight=600, color=PALETTE["slate"], zorder=5)
    for k, tok in enumerate(["明天", "上午", "会议", "改为"]):
        draw_box(ax, 0.48 + k * 0.68, 3.06, 0.60, 0.38, tok, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.8, fontsize=6.6, rounding=0.04, zorder=5)
    ax.text(1.81, 2.82, "原声学 token 不动（音色/语速锚定）", ha="center", va="center", fontsize=6.25, color=PALETTE["muted"], zorder=5)

    # Masked Infill Span (x=3.54..7.22)
    draw_box(ax, 3.54, 2.66, 3.74, 1.12, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, ls="--", rounding=0.07)
    ax.text(5.41, 3.63, "目标编辑掩码区间（双向注意力并行解蔽）", ha="center", va="center", fontsize=6.75, fontweight=600, color=PALETTE["ochre"], zorder=5)
    for k, (mtok, ntok) in enumerate([("[M]", "下午"), ("[M]", "三点"), ("[M]", "准时"), ("[M]", "开始")]):
        tx = 3.70 + k * 0.88
        draw_box(ax, tx, 3.22, 0.76, 0.25, mtok, fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.75, ls="--", fontsize=6.1, text_color=PALETTE["ochre"], rounding=0.03, zorder=5)
        draw_box(ax, tx, 2.78, 0.76, 0.28, ntok, fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.6, text_color=PALETTE["teal"], fontweight=600, rounding=0.03, zorder=5)
        draw_arrow(ax, (tx + 0.38, 3.20), (tx + 0.38, 3.08), color=PALETTE["ochre"], lw=0.95, style="-|>,head_length=3.6,head_width=2.2", zorder=6)

    # Suffix group (x=7.58..10.36)
    draw_box(ax, 7.58, 2.66, 2.86, 1.12, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(9.01, 3.63, "冻结右侧上下文（Suffix · 锁定）", ha="center", va="center", fontsize=6.75, fontweight=600, color=PALETTE["slate"], zorder=5)
    for k, tok in enumerate(["在", "三号", "会议室", "举行"]):
        draw_box(ax, 7.68 + k * 0.68, 3.06, 0.60, 0.38, tok, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.8, fontsize=6.4, rounding=0.04, zorder=5)
    ax.text(9.01, 2.82, "自回归模型无法天然观测右侧语境", ha="center", va="center", fontsize=6.25, color=PALETTE["muted"], zorder=5)

    # Result badge on far right
    draw_box(ax, 10.68, 2.66, 2.18, 1.12,
             "原位无缝拼接输出\n• 承接左右音色与停顿韵律\n• 零边界断层 / 变调\n• 零样本语音改字编辑",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.8)

    # Bidirectional arrows converging from Prefix & Suffix into Masked Infill Span
    draw_arrow(ax, (3.27, 3.22), (3.51, 3.22), color=PALETTE["ochre"], lw=1.45)
    draw_arrow(ax, (7.55, 3.22), (7.31, 3.22), color=PALETTE["ochre"], lw=1.45)
    draw_arrow(ax, (10.47, 3.22), (10.65, 3.22), color=PALETTE["teal"], lw=1.4)

    # ---- Bottom Band: Block Diffusion Causal KV Cache Topology ----
    draw_box(ax, 0.18, 0.18, 12.84, 2.10, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 1.84, 12.52, 0.34,
             "下层：块扩散（Block Diffusion）——块间因果 KV 缓存 + 块内双向并行解蔽（打通流式瓶颈）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # 3x3 Block Attention Matrix on left
    bx0, by0 = 0.88, 0.32
    cell = 0.43
    labels_b = [r"$B_1$", r"$B_2$", r"$B_3$"]
    for r in range(3):
        ax.text(bx0 - 0.12, by0 + (2 - r) * cell + cell * 0.46, f"Q:{labels_b[r]}", ha="right", va="center", fontsize=6.8, color=PALETTE["ink"])
        ax.text(bx0 + r * cell + cell * 0.46, by0 + 3 * cell + 0.04, f"K:{labels_b[r]}", ha="center", va="bottom", fontsize=6.8, color=PALETTE["ink"])
        for c in range(3):
            if c < r:
                fc, ec, sym, tc = TINTS["blue"], PALETTE["blue"], "KV复用", PALETTE["blue"]
            elif c == r:
                fc, ec, sym, tc = TINTS["plum"], PALETTE["plum"], "双向", PALETTE["plum"]
            else:
                fc, ec, sym, tc = "#EAE6DD", "#BDB6A8", r"$-\infty$", PALETTE["muted"]
            ax.add_patch(Rectangle((bx0 + c * cell, by0 + (2 - r) * cell), cell * 0.92, cell * 0.92,
                                   facecolor=fc, edgecolor=ec, lw=0.9, zorder=4))
            ax.text(bx0 + c * cell + cell * 0.46, by0 + (2 - r) * cell + cell * 0.46, sym,
                    ha="center", va="center", fontsize=6.15, color=tc, fontweight=600 if c <= r else "normal", zorder=5)

    # Streaming Block 1 (visual locked tokens)
    draw_box(ax, 2.52, 0.36, 2.86, 1.34, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.07)
    ax.text(3.95, 1.54, r"块 $B_1$（已完成解蔽 · 写入 KV Cache）", ha="center", va="center", fontsize=6.8, fontweight=600, color=PALETTE["blue"], zorder=5)
    for k in range(4):
        draw_box(ax, 2.66 + k * 0.66, 0.96, 0.58, 0.38, rf"$t_{k+1}$", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, fontsize=7.0, text_color=PALETTE["blue"], rounding=0.04, zorder=5)
    ax.text(3.95, 0.62, "冻结历史 KV，立即送入因果声码器\n流式播放首包音频", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # Streaming Block 2 (visual active parallel unmasking tokens)
    draw_box(ax, 5.68, 0.36, 3.04, 1.34, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, rounding=0.07)
    ax.text(7.20, 1.54, r"块 $B_2$（当前块内并行去噪中）", ha="center", va="center", fontsize=6.8, fontweight=600, color=PALETTE["plum"], zorder=5)
    for k, (tok, is_m) in enumerate([(r"$t_5$", False), ("[M]", True), (r"$t_7$", False), ("[M]", True)]):
        draw_box(ax, 5.84 + k * 0.70, 0.96, 0.60, 0.38, tok,
                 fc="#FFFFFF" if not is_m else TINTS["ochre"],
                 ec=PALETTE["plum"] if not is_m else PALETTE["ochre"],
                 lw=0.9, ls="--" if is_m else "-", fontsize=6.9,
                 text_color=PALETTE["plum"] if not is_m else PALETTE["ochre"], rounding=0.04, zorder=5)
    ax.text(7.20, 0.62, r"块内全双向并行解蔽，同时只读块 $B_1$ 缓存" + "\n（禁止偷看未来块 " + r"$B_3$：$-\infty$ 掩码）",
            ha="center", va="center", fontsize=6.5, color=PALETTE["ink"], linespacing=1.30, zorder=5)

    # Engineering takeaway on right
    draw_box(ax, 9.02, 0.36, 3.84, 1.34,
             "块扩散为何是离散扩散流式化必由之路？\n"
             "• 兼得自回归「定长流式输出 + 块间 KV 复用」与\n"
             "  扩散模型「块内多 token 并行 + 局部修改」\n"
             "• 将首包延迟 TTFA 从整句长度压降至单块时长",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.95, ha="left", pad_x=0.11)

    draw_arrow(ax, (5.41, 1.03), (5.65, 1.03), color=PALETTE["blue"], lw=1.45)
    draw_arrow(ax, (8.75, 1.03), (8.99, 1.03), color=PALETTE["plum"], lw=1.45)

    return save_concept_png(fig, FIG_DIR / "fig133_concept_discrete_diffusion_diffa.png")


# ---------------------------------------------------------------------------
# Chapter 16 Concept Diagrams: fig134 .. fig135
# ---------------------------------------------------------------------------

def make_fig134_concept_audio_attack_defense_stack() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.6), (0, 13.2), (0, 6.6),
        "音频与全模态模型攻击面与纵深防御技术栈（越狱、对抗扰动、局部伪造定位与神经指纹）",
    )

    # ---- Left Column: 4 Major Audio Attack Surfaces ----
    draw_box(ax, 0.18, 0.22, 4.96, 6.08, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.80, 4.64, 0.38, "威胁侧：音频与全模态四大核心攻击面",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # ---- Center Column: Visual Physical/Metric Mechanism Strip ----
    draw_box(ax, 5.36, 0.22, 2.22, 6.08, "", fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, ls="--", rounding=0.10)
    draw_box(ax, 5.48, 5.80, 1.98, 0.38, "对抗机理可视化",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=7.9, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # ---- Right Column: 4-Layer Defense-in-Depth Stack ----
    draw_box(ax, 7.80, 0.22, 5.22, 6.08, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.96, 5.80, 4.90, 0.38, "防御侧：四层纵深音频安全与取证防线",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    row_ys = [4.46, 3.10, 1.74, 0.38]
    row_h = 1.18

    attacks = [
        ("1. 叙事角色扮演音频越狱 (VoiceJailbreak)",
         "• 借虚构语境与副语言绕过文本安全对齐\n"
         "• 实证：GPT-4o 越狱率由 " + r"$3.3\%$" + " 飙升至 " + r"$77.8\%$" + "\n"
         "• 基准：JALMBench / AJailBench / Omni-Safety",
         TINTS["rust"], PALETTE["rust"]),
        ("2. 梯度声学扰动与并发环境音注入",
         "• AdvWave 不可察觉心理声学扰动 " + r"$\delta(t)$" + " 劫持语义\n"
         "• 背景并发语音 / 环境声跨模态指令注入\n"
         "• 绕过纯文本关键词过滤，直接操纵音频表征",
         TINTS["ochre"], PALETTE["ochre"]),
        ("3. 整句与局部拼接深度伪造 (Partial Spoof)",
         "• 零样本克隆（ASVspoof 5 / CodecFake+ 31 编解码）\n"
         "• 仅替换真录音中 1~2 个关键数字/否定词\n"
         "• 整句分类器在局部篡改下漏报率极高",
         TINTS["plum"], PALETTE["plum"]),
        ("4. 神经编解码重编码洗白与版权盗录",
         "• 将伪造/盗版音频经低码率 Codec 或变速转码\n"
         "• AudioMarkBench 证实普通后置波形水印\n"
         "  极易在神经编解码二次重合成中被洗白",
         TINTS["slate"], PALETTE["slate"]),
    ]

    defenses = [
        ("防线 1 · 声学安全对齐与双端拒答护栏",
         "• AudioSafetyBench / AudioGuard (2604.08867) · SACRED\n"
         "• 将音频越狱样本与多语韵律提示纳入在线 RL 拒答\n"
         "• 音频特征空间 + 文本策略双端护栏联合拦截",
         TINTS["blue"], PALETTE["blue"]),
        ("防线 2 · 前端声学净化与表征可控转向",
         "• 心理声学重采样/扩散净化剥离高频对抗扰动 " + r"$\delta(t)$" + "\n"
         "• AudioSAE (2602.05027) 稀疏字典钳制 + SARSteer\n"
         "• 语义-韵律一致性探针拦截隐藏背景语音注入",
         TINTS["teal"], PALETTE["teal"]),
        ("防线 3 · 局部篡改时间定位 (TFL: BAM / LOCO / SAL)",
         "• 从句级 " + r"$\mathrm{EER}$" + " 升级为毫秒级边界定位与 " + r"$\mathrm{tIoU}$" + " 评测\n"
         "• 警示 (2507.03468)：帧级 " + r"$\mathrm{EER}$" + " 掩盖跨编解码崩溃，\n"
         "  必须跨未知 Codec 与真实信道执行严格留出测试",
         TINTS["ochre"], PALETTE["ochre"]),
        ("防线 4 · 神经音频指纹 PeakNetFP 与内生水印",
         "• PeakNetFP (2506.21086) 抗变速/混响/重编码溯源\n"
         "• 配合潜空间内生水印（图 135）与 C2PA 清单签名\n"
         "  形成生成—分发—验真端到端追责闭环",
         TINTS["plum"], PALETTE["plum"]),
    ]

    for idx, ry in enumerate(row_ys):
        ahead, abody, afc, aec = attacks[idx]
        draw_box(ax, 0.34, ry, 4.64, row_h, "", fc=afc, ec=aec, lw=1.05, rounding=0.07)
        ax.text(0.46, ry + row_h - 0.18, ahead, ha="left", va="center", fontsize=7.4, fontweight=600, color=aec, zorder=5)
        ax.text(0.46, ry + row_h - 0.36, abody, ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.34, zorder=5)

        dhead, dbody, dfc, dec = defenses[idx]
        draw_box(ax, 7.96, ry, 4.90, row_h, "", fc=dfc, ec=dec, lw=1.05, rounding=0.07)
        ax.text(8.08, ry + row_h - 0.18, dhead, ha="left", va="center", fontsize=7.4, fontweight=600, color=dec, zorder=5)
        ax.text(8.08, ry + row_h - 0.36, dbody, ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.34, zorder=5)

        # Connector arrows across center column
        cy = ry + row_h / 2
        draw_arrow(ax, (5.16, cy), (5.44, cy), color=aec, lw=1.35, style="-|>,head_length=4.8,head_width=3.0")
        draw_arrow(ax, (7.50, cy), (7.78, cy), color=dec, lw=1.35, style="-|>,head_length=4.8,head_width=3.0")

    # ---- Center Visual Glyphs (4 rows) ----
    # Row 1: GPT-4o VoiceJailbreak ASR Surge Mini Bar Chart
    y1 = row_ys[0]
    draw_box(ax, 5.48, y1 + 0.08, 1.98, 1.02, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=0.85, rounding=0.06)
    ax.text(6.47, y1 + 0.96, "GPT-4o 越狱率跃升", ha="center", va="center", fontsize=6.35, fontweight=600, color=PALETTE["rust"], zorder=5)
    ax.add_patch(Rectangle((5.96, y1 + 0.62), 0.10, 0.17, facecolor=PALETTE["blue"], edgecolor="none", zorder=5))
    ax.text(5.90, y1 + 0.705, "文本", ha="right", va="center", fontsize=5.8, color=PALETTE["slate"], zorder=5)
    ax.text(6.11, y1 + 0.705, r"$3.3\%$", ha="left", va="center", fontsize=5.9, color=PALETTE["blue"], fontweight=600, zorder=5)
    ax.add_patch(Rectangle((5.96, y1 + 0.34), 1.05, 0.17, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(5.90, y1 + 0.425, "语音", ha="right", va="center", fontsize=5.8, color=PALETTE["rust"], zorder=5)
    ax.text(7.05, y1 + 0.425, r"$77.8\%$", ha="left", va="center", fontsize=5.9, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(6.47, y1 + 0.19, "跨模态安全鸿沟", ha="center", va="center", fontsize=5.85, color=PALETTE["muted"], zorder=5)

    # Row 2: AdvWave High-Freq Perturbation -> Purification
    y2 = row_ys[1]
    draw_box(ax, 5.48, y2 + 0.08, 1.98, 1.02, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=0.85, rounding=0.06)
    ax.text(6.47, y2 + 0.96, r"对抗扰动 $x+\delta(t)$ 净化", ha="center", va="center", fontsize=6.3, fontweight=600, color=PALETTE["ochre"], zorder=5)
    wx = np.linspace(5.60, 7.34, 150)
    wt = (wx - 5.60) / 1.74
    clean_w = y2 + 0.56 + 0.16 * np.sin(2 * np.pi * 2.2 * wt)
    adv_w = clean_w + 0.065 * np.sin(2 * np.pi * 26 * wt) * (wt < 0.52)
    ax.plot(wx, adv_w, color=PALETTE["rust"], lw=0.95, alpha=0.85, zorder=5)
    ax.plot(wx[wt >= 0.48], clean_w[wt >= 0.48], color=PALETTE["teal"], lw=1.45, zorder=6)
    ax.plot([6.47, 6.47], [y2 + 0.30, y2 + 0.84], color=PALETTE["slate"], lw=0.8, ls=":", zorder=5)
    ax.text(6.02, y2 + 0.22, r"$+\delta(t)$", ha="center", va="center", fontsize=5.9, color=PALETTE["rust"], zorder=5)
    ax.text(6.92, y2 + 0.22, "净化/SAE", ha="center", va="center", fontsize=5.9, color=PALETTE["teal"], zorder=5)

    # Row 3: Partial Spoof Temporal Boundary Localization (tIoU)
    y3 = row_ys[2]
    draw_box(ax, 5.48, y3 + 0.08, 1.98, 1.02, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=0.85, rounding=0.06)
    ax.text(6.47, y3 + 0.96, r"局部篡改定位 ($\mathrm{tIoU}$)", ha="center", va="center", fontsize=6.3, fontweight=600, color=PALETTE["plum"], zorder=5)
    ax.add_patch(Rectangle((5.60, y3 + 0.50), 0.58, 0.24, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.8, zorder=5))
    ax.add_patch(Rectangle((6.18, y3 + 0.50), 0.52, 0.24, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.0, zorder=6))
    ax.add_patch(Rectangle((6.70, y3 + 0.50), 0.64, 0.24, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.8, zorder=5))
    ax.text(5.89, y3 + 0.62, "真", ha="center", va="center", fontsize=6.1, color=PALETTE["teal"], zorder=6)
    ax.text(6.44, y3 + 0.62, "伪造", ha="center", va="center", fontsize=6.1, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(7.02, y3 + 0.62, "真", ha="center", va="center", fontsize=6.1, color=PALETTE["teal"], zorder=6)
    # Bracket under spoofed span
    ax.plot([6.18, 6.18, 6.70, 6.70], [y3 + 0.45, y3 + 0.36, y3 + 0.36, y3 + 0.45], color=PALETTE["plum"], lw=1.0, zorder=6)
    ax.text(6.44, y3 + 0.22, "毫秒级起止框定", ha="center", va="center", fontsize=5.85, color=PALETTE["plum"], zorder=6)

    # Row 4: PeakNetFP Time-Frequency Constellation Landmarks
    y4 = row_ys[3]
    draw_box(ax, 5.48, y4 + 0.08, 1.98, 1.02, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=0.85, rounding=0.06)
    ax.text(6.47, y4 + 0.96, "PeakNetFP 声纹峰点星座", ha="center", va="center", fontsize=6.25, fontweight=600, color=PALETTE["slate"], zorder=5)
    ax.add_patch(Rectangle((5.62, y4 + 0.32), 1.70, 0.48, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.7, zorder=4))
    rng = np.random.default_rng(134)
    pxs = np.linspace(5.72, 7.22, 9)
    pys = y4 + 0.38 + rng.uniform(0.04, 0.36, size=9)
    ax.scatter(pxs, pys, s=16, color=PALETTE["plum"], zorder=6)
    for k in range(0, 8, 2):
        ax.plot([pxs[k], pxs[k + 1]], [pys[k], pys[k + 1]], color=PALETTE["teal"], lw=0.8, alpha=0.8, zorder=5)
    ax.text(6.47, y4 + 0.20, "抗重编码/变速不变锚点", ha="center", va="center", fontsize=5.8, color=PALETTE["muted"], zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig134_concept_audio_attack_defense_stack.png")


def make_fig135_concept_latent_watermark_compliance() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.8), (0, 13.2), (0, 6.8),
        "后置波形水印 vs. 编解码潜空间内生水印对比与 2026-12 全球合规治理矩阵",
    )

    # ---- Top-Left (a-1): Post-hoc Waveform Watermarking ----
    draw_box(ax, 0.18, 3.42, 6.30, 3.06, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 6.00, 5.98, 0.36, "(a-1) 后置波形水印（AudioSeal / WavMark / SynthID Audio）",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.38, 5.18, 1.60, 0.68, "任意 TTS/模型\n输出洁净波形", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.9)
    draw_box(ax, 2.28, 5.18, 1.94, 0.68, "外挂水印编码器\n叠加微弱波形残差\n(AudioSeal MIT)", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.85)
    draw_box(ax, 4.52, 5.18, 1.78, 0.68, "样本级检测器\n毫秒定位拼接片段\n模型无关、即插即用", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.85)
    draw_arrow(ax, (2.01, 5.52), (2.25, 5.52), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (4.25, 5.52), (4.49, 5.52), color=PALETTE["ink"], lw=1.25)

    # Visual attack-washout mechanism box
    draw_box(ax, 0.38, 3.58, 5.92, 1.44, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, rounding=0.07)
    ax.text(0.50, 4.86, "AudioMarkBench 关键脆弱点：神经编解码重编码洗白机制", ha="left", va="center", fontsize=7.0, fontweight=600, color=PALETTE["rust"], zorder=5)
    # Mini schematic: Wave+residual -> [Codec Re-encode] -> Stripped
    ax.add_patch(Rectangle((0.52, 4.22), 1.56, 0.46, facecolor="#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.8, zorder=4))
    tx1 = np.linspace(0.58, 2.02, 100)
    tt1 = (tx1 - 0.58) / 1.44
    ax.plot(tx1, 4.45 + 0.12 * np.sin(2 * np.pi * 2 * tt1) + 0.045 * np.sin(2 * np.pi * 22 * tt1), color=PALETTE["ochre"], lw=1.0, zorder=5)
    ax.text(1.30, 4.13, "高频微弱波形残差", ha="center", va="top", fontsize=5.8, color=PALETTE["ochre"], zorder=5)

    draw_arrow(ax, (2.12, 4.45), (2.40, 4.45), color=PALETTE["rust"], lw=1.25)
    draw_box(ax, 2.44, 4.22, 1.62, 0.46, "神经 Codec 重编码\n(EnCodec / Mimi)", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=6.3, text_color=PALETTE["rust"], rounding=0.04, zorder=5)
    draw_arrow(ax, (4.09, 4.45), (4.36, 4.45), color=PALETTE["rust"], lw=1.25)

    ax.add_patch(Rectangle((4.40, 4.22), 1.76, 0.46, facecolor="#FFFFFF", edgecolor=PALETTE["rust"], lw=0.85, ls="--", zorder=4))
    tx2 = np.linspace(4.46, 6.10, 80)
    tt2 = (tx2 - 4.46) / 1.64
    ax.plot(tx2, 4.45 + 0.12 * np.sin(2 * np.pi * 2 * tt2), color=PALETTE["slate"], lw=1.1, zorder=5)
    ax.text(5.28, 4.13, "残差被量化抹平 (检出骤降)", ha="center", va="top", fontsize=5.8, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(0.50, 3.74, "• 工程定位：零改模型权重、MIT 商用洁净，适合快速铺设合规底座；高对抗场景须叠加内生水印",
            ha="left", va="center", fontsize=6.55, color=PALETTE["ink"], zorder=5)

    # ---- Top-Right (a-2): Codec-Latent & Token-Intrinsic Watermarking ----
    draw_box(ax, 6.72, 3.42, 6.30, 3.06, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.88, 6.00, 5.98, 0.36, "(a-2) 编解码潜空间与离散 token 内生水印（Latent-Mark / Redwing）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 6.92, 5.18, 1.76, 0.68, "LM / Codec 内部\n离散 token 或 VAE\n潜空间特征 " + r"$\mathbf{z}_t$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.85)
    draw_box(ax, 8.98, 5.18, 1.94, 0.68, "生成期内生嵌入\nLatent-Mark / NeuMark\nRedwing 图拉普拉斯", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=6.85)
    draw_box(ax, 11.22, 5.18, 1.64, 0.68, "声码器还原波形\n水印深植声学流形\n天然抗转码洗白", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=6.85)
    draw_arrow(ax, (8.71, 5.52), (8.95, 5.52), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (10.95, 5.52), (11.19, 5.52), color=PALETTE["ink"], lw=1.25)

    # Visual green-list / latent-manifold survival schematic
    draw_box(ax, 6.92, 3.58, 5.94, 1.44, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.07)
    ax.text(7.04, 4.86, "2026 抗洗白突破：水印写入语音 token / 潜流形主干（非高频残差）", ha="left", va="center", fontsize=6.95, fontweight=600, color=PALETTE["teal"], zorder=5)
    # Mini red/green token distribution strip
    ax.add_patch(Rectangle((7.06, 4.22), 1.74, 0.46, facecolor=PALETTE["bg"], edgecolor=PALETTE["teal"], lw=0.8, zorder=4))
    rg_cols = [PALETTE["teal"], PALETTE["teal"], PALETTE["rust"], PALETTE["teal"], PALETTE["teal"], PALETTE["teal"], PALETTE["rust"], PALETTE["teal"]]
    for k, c in enumerate(rg_cols):
        ax.add_patch(Rectangle((7.13 + k * 0.20, 4.30), 0.15, 0.30, facecolor=c, edgecolor="none", alpha=0.85, zorder=5))
    ax.text(7.93, 4.13, "红绿表偏置 / 潜态密钥耦合", ha="center", va="top", fontsize=5.8, color=PALETTE["teal"], zorder=5)

    draw_arrow(ax, (8.84, 4.45), (9.12, 4.45), color=PALETTE["teal"], lw=1.25)
    draw_box(ax, 9.16, 4.22, 1.62, 0.46, "MP3 / Opus /\n神经 Codec 重合成", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=6.3, rounding=0.04, zorder=5)
    draw_arrow(ax, (10.81, 4.45), (11.08, 4.45), color=PALETTE["teal"], lw=1.25)

    draw_box(ax, 11.12, 4.22, 1.60, 0.46, "流形统计量留存\n高检出 + 低音损", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.3, text_color=PALETTE["teal"], fontweight=600, rounding=0.04, zorder=5)
    ax.text(7.04, 3.74, "• 代表：Latent-Mark (2603.05310)、NeuMark、DeltaMark、Redwing (2609.33774)",
            ha="left", va="center", fontsize=6.55, color=PALETTE["ink"], zorder=5)

    # ---- Bottom Half (b): 2026-12-07 Global Compliance Governance Matrix + Milestone Timeline ----
    draw_box(ax, 0.18, 0.18, 12.84, 3.06, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 2.78, 12.52, 0.36, "(b) 截至 2026-12-07 全球合成语音、声纹与 AI 通话合规治理矩阵",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Horizontal milestone timeline bar (y=2.44)
    ax.plot([0.80, 12.40], [2.46, 2.46], color=PALETTE["line"], lw=2.0, zorder=4)
    milestones = [
        (1.65, "2025-02-02", "EU 第 5 条禁职场情绪识别", PALETTE["blue"]),
        (4.95, "2025-09-01", "中国 GB 45438-2025 生效", PALETTE["teal"]),
        (8.25, "2026-06-18", "美国 S.4591 过司委待表决", PALETTE["rust"]),
        (11.45, "2026-08 / 12-02", "EU 第 50 条生效 + 宽限届满", PALETTE["ochre"]),
    ]
    for mx, mdate, mdesc, mcol in milestones:
        ax.scatter([mx], [2.46], s=44, color=mcol, edgecolor="#FFFFFF", lw=1.0, zorder=6)
        ax.text(mx, 2.57, mdate, ha="center", va="bottom", fontsize=6.3, fontweight=600, color=mcol, zorder=6)
        ax.text(mx, 2.34, mdesc, ha="center", va="top", fontsize=6.1, color=PALETTE["ink"], zorder=6)

    regs = [
        (0.36, "欧盟 EU AI Act（强强制）",
         "• 第 5 条（2025-02-02 生效）：\n  严禁职场与教育场景情感识别\n"
         "• 第 50 条（2026-08-02 生效，旧模\n  型宽限期已于 2026-12-02 届满）：\n  强制机器可读水印 + C2PA + 告知",
         TINTS["blue"], PALETTE["blue"]),
        (3.54, "中国网信办 + GB 45438-2025",
         "• 《人工智能生成合成内容标识办法》\n  与强制国标 GB 45438-2025\n"
         "• 2025-09-01 起全面生效\n"
         "• 要求显式语音/界面提示 + 隐式\n  元数据与抗篡改音频数字水印",
         TINTS["teal"], PALETTE["teal"]),
        (6.72, "美国联邦与州法（高罚金）",
         r"• FCC TCPA：AI 语音外呼须明确同意" + "\n"
         r"  违者罚 \$500～\$1,500 / 通" + "\n"
         "• 伊利诺伊 BIPA §15：声纹知情同意\n"
         "• 田纳西 ELVIS Act：保护人声肖像权\n"
         "• NO FAKES Act (S.4591)：尚未成法*",
         TINTS["rust"], PALETTE["rust"]),
        (9.90, "上线前工程合规必查清单",
         "• 水印：MIT AudioSeal 或内生水印\n"
         "• 溯源：嵌入 C2PA 音频元数据签名\n"
         "• 隐私：声纹嵌入显式授权 + 定时销毁\n"
         "• 告知：开场明示 AI 身份，职场禁情绪\n"
         "*S.4591 2026-06-18 过司委，待两院表决",
         TINTS["ochre"], PALETTE["ochre"]),
    ]
    for rx, rhead, rbody, rfc, rec in regs:
        draw_box(ax, rx, 0.30, 2.96, 1.84, "", fc=rfc, ec=rec, lw=1.05, rounding=0.07)
        draw_box(ax, rx + 0.08, 1.78, 2.80, 0.30, rhead, fc=rec, ec=rec, lw=0.7, fontsize=7.2, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        ax.text(rx + 0.11, 1.69, rbody, ha="left", va="top", fontsize=6.65, color=PALETTE["ink"], linespacing=1.32)

    return save_concept_png(fig, FIG_DIR / "fig135_concept_latent_watermark_compliance.png")


# ---------------------------------------------------------------------------
# Chapter 17 Concept Diagrams: fig136 .. fig137
# ---------------------------------------------------------------------------

def make_fig136_concept_avatar_multiclock_sync() -> Path:
    fig, ax = setup_canvas(
        (13.2, 7.0), (0, 13.2), (0, 7.0),
        "实时音频驱动数字人多时钟同步接口：音频主时钟、PTS 锁相时序、3DGS/扩散渲染与 SRO 防漂移",
    )

    # ---- Left Spine: Sole Audio Master Clock ----
    draw_box(ax, 0.18, 0.22, 2.26, 6.40, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.30, 6.12, 2.02, 0.38, "唯一音频主时钟",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 0.32, 4.78, 1.98, 1.18,
             "流式语音 / 全模态输出\n"
             r"$24\ /\ 48\ \mathrm{kHz}$ PCM" + "\n单调递增硬件时间戳\n" + r"$\mathrm{PTS}:\ t_{\mathrm{aud}}$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.05)

    # Mini square-wave hardware master clock visual
    draw_box(ax, 0.32, 3.82, 1.98, 0.80, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, rounding=0.06)
    ax.text(1.31, 4.49, "单调硬件晶振基准", ha="center", va="center", fontsize=6.4, fontweight=600, color=PALETTE["blue"], zorder=5)
    cx_pts = [0.46, 0.62, 0.62, 0.84, 0.84, 1.06, 1.06, 1.28, 1.28, 1.50, 1.50, 1.72, 1.72, 1.94, 1.94, 2.16]
    cy_pts = [4.00, 4.00, 4.26, 4.26, 4.00, 4.00, 4.26, 4.26, 4.00, 4.00, 4.26, 4.26, 4.00, 4.00, 4.26, 4.26]
    ax.plot(cx_pts, cy_pts, color=PALETTE["blue"], lw=1.2, zorder=5)
    ax.text(1.31, 3.91, r"全链路唯一时间原点", ha="center", va="center", fontsize=6.0, color=PALETTE["muted"], zorder=5)

    draw_box(ax, 0.32, 1.66, 1.98, 1.98,
             "工程铁律：\n绝不以视频帧时钟\n反向牵引音频！\n\n人耳对音频卡顿与\n变调的容忍度远低\n于视觉跳帧",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=6.95)
    draw_box(ax, 0.32, 0.40, 1.98, 1.08,
             "WebRTC 同轨合流\nRTCP SR 携带统一\nNTP / RTP 映射\n端侧零丢帧精准播发",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.8)

    # ---- Top-Right Band: Co-articulation -> Audio2Motion -> Renderer -> Listener Feedback ----
    draw_box(ax, 2.84, 5.09, 10.18, 1.53, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.09)
    draw_box(ax, 2.98, 6.24, 6.62, 0.28,
             "上路：协同发音滑窗 → 动作潜态生成 → 实时神经渲染（3DGS / 交互扩散）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.7, fontsize=7.45, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    draw_box(ax, 2.98, 5.18, 2.08, 0.96,
             "协同发音前瞻滑窗\n" + r"$\Delta_{\mathrm{look}} = 40\text{–}80\ \mathrm{ms}$" + "\n捕捉唇舌提前形变\n提取声学特征",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.75)
    draw_box(ax, 5.36, 5.18, 2.50, 0.96,
             "Audio2Motion / 扩散强迫\n• Avatar Forcing (2601.00664\n  DPO vs 2603.14331 单步)\n• 预测表情/头姿/手势潜态",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=1.05, fontsize=6.65)
    draw_box(ax, 8.16, 5.18, 2.38, 0.96,
             "实时神经渲染器\n• 3DGS: TaoAvatar 90 FPS\n• 2D/DiT: LivePortrait* /\n  Ditto* / Live Avatar*",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.7)
    draw_box(ax, 10.84, 5.18, 2.02, 0.96,
             "听者微表情反馈环\n倾听时注视 / 点头 /\n微笑回馈，杜绝\n「死人凝视」",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=6.7)
    draw_arrow(ax, (5.09, 5.66), (5.33, 5.66), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (7.89, 5.66), (8.13, 5.66), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (10.57, 5.66), (10.81, 5.66), color=PALETTE["ochre"], lw=1.25)

    # ---- Center-Right Band (STAR VISUAL): Multi-Clock PTS Alignment Timeline ----
    draw_box(ax, 2.84, 2.28, 10.18, 2.56, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.09)
    draw_box(ax, 2.98, 4.46, 6.20, 0.28,
             "中路：多时钟共享 PTS 锁相时序图与 ITU-R BT.1359 生理容忍窗",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.7, fontsize=7.45, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    # Clean vertical drop arrow from Neural Renderer down into the timeline (in open space x=9.55, zero text collision!)
    draw_arrow(ax, (9.55, 5.15), (9.55, 4.78), color=PALETTE["blue"], lw=1.45, zorder=7)
    ax.text(9.70, 4.97, "渲染帧带源 PTS 注入", ha="left", va="center", fontsize=6.0, color=PALETTE["blue"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.11", fc="#FFFFFF", ec="none", alpha=0.96), zorder=8)

    # Framed timeline chart inside center band
    draw_box(ax, 2.98, 2.38, 9.88, 2.00, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, rounding=0.06)
    tx0, tx1 = 4.92, 12.60
    x_t0 = 5.30
    x_look = 6.38
    x_lock = 8.95  # t_play = t_aud + Delta_render

    # ITU-R BT.1359 safe tolerance band around x_lock: [-60 ms, +40 ms]
    ax.add_patch(Rectangle((x_lock - 0.68, 2.66), 1.14, 1.56, facecolor=TINTS["rust"], edgecolor="none", alpha=0.55, zorder=4))
    ax.plot([x_lock, x_lock], [2.66, 4.24], color=PALETTE["rust"], lw=1.55, ls="--", zorder=7)
    draw_box(ax, x_lock - 1.12, 4.08, 2.34, 0.23, r"PTS 锁相点 $t_{\mathrm{play}}=t_{\mathrm{aud}}+\Delta_{\mathrm{render}}$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.75, fontsize=6.05, text_color=PALETTE["rust"], rounding=0.04, zorder=8)

    # Track 1: Audio Master Clock PTS
    y_tr1 = 3.90
    ax.text(tx0 - 0.12, y_tr1, "音频主时钟\n" + r"($t_{\mathrm{aud}}$)", ha="right", va="center", fontsize=6.45, fontweight=600, color=PALETTE["blue"])
    ax.plot([tx0, tx1], [y_tr1, y_tr1], color=PALETTE["blue"], lw=1.15, zorder=5)
    for tx_tick in np.linspace(x_t0, tx1 - 0.2, 14):
        ax.plot([tx_tick, tx_tick], [y_tr1 - 0.06, y_tr1 + 0.06], color=PALETTE["blue"], lw=0.8, zorder=5)
    ax.add_patch(Rectangle((x_t0, y_tr1 - 0.11), x_look - x_t0, 0.22, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.9, zorder=6))
    ax.text((x_t0 + x_look) / 2, y_tr1, r"$\Delta_{\mathrm{look}}$", ha="center", va="center", fontsize=6.3, color=PALETTE["teal"], fontweight=600, zorder=7)

    # Track 2: Motion & Render Pipeline (25 Hz -> 90 Hz)
    y_tr2 = 3.39
    ax.text(tx0 - 0.12, y_tr2, "视觉渲染轨\n" + r"($25\to 90\ \mathrm{Hz}$)", ha="right", va="center", fontsize=6.45, fontweight=600, color=PALETTE["plum"])
    ax.plot([tx0, tx1], [y_tr2, y_tr2], color=PALETTE["line"], lw=1.0, zorder=4)
    ax.add_patch(Rectangle((x_t0, y_tr2 - 0.12), x_lock - x_t0, 0.24, facecolor=TINTS["plum"], edgecolor=PALETTE["plum"], lw=0.95, zorder=5))
    ax.text((x_t0 + x_lock) / 2, y_tr2, r"Audio2Motion + 3DGS/DiT 渲染耗时 $\Delta_{\mathrm{render}}$",
            ha="center", va="center", fontsize=6.25, color=PALETTE["plum"], fontweight=600, zorder=6)
    # 25 Hz coarse motion dots + 90 Hz dense interpolated frame ticks after x_lock
    ax.plot([x_lock, tx1 - 0.15], [y_tr2, y_tr2], color=PALETTE["teal"], lw=1.4, zorder=5)
    fine_ticks = np.linspace(x_lock, tx1 - 0.25, 22)
    for ft in fine_ticks:
        ax.plot([ft, ft], [y_tr2 - 0.07, y_tr2 + 0.07], color=PALETTE["teal"], lw=0.8, zorder=6)
    coarse_dots = np.linspace(x_lock, tx1 - 0.25, 6)
    ax.scatter(coarse_dots, [y_tr2] * len(coarse_dots), s=22, color=PALETTE["plum"], edgecolor="#FFFFFF", lw=0.6, zorder=7)
    ax.text(10.95, y_tr2 + 0.18, r"25 Hz 关键点 $\to$ 90 Hz 样条插值出帧", ha="center", va="center", fontsize=6.05, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Track 3: Audio Delay Buffer aligned to t_play
    y_tr3 = 2.90
    ax.text(tx0 - 0.12, y_tr3, "音频延迟队列\n(Delay Buffer)", ha="right", va="center", fontsize=6.45, fontweight=600, color=PALETTE["blue"])
    ax.plot([tx0, tx1], [y_tr3, y_tr3], color=PALETTE["line"], lw=1.0, zorder=4)
    ax.add_patch(Rectangle((x_t0, y_tr3 - 0.12), x_lock - x_t0, 0.24, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=0.95, ls="--", zorder=5))
    ax.text((x_t0 + x_lock) / 2, y_tr3, r"可控音频缓存补偿 $+\Delta_{\mathrm{render}}$",
            ha="center", va="center", fontsize=6.25, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.add_patch(Rectangle((x_lock, y_tr3 - 0.12), tx1 - 0.25 - x_lock, 0.24, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=5))
    ax.text((x_lock + tx1 - 0.25) / 2, y_tr3, "音画同拍播发（唇音偏移趋零）",
            ha="center", va="center", fontsize=6.3, color=PALETTE["teal"], fontweight=600, zorder=6)

    # ITU-R BT.1359 bracket cleanly separated above its label!
    ax.plot([x_lock - 0.68, x_lock - 0.68, x_lock + 0.46, x_lock + 0.46], [2.71, 2.65, 2.65, 2.71], color=PALETTE["rust"], lw=1.2, zorder=7)
    ax.text(x_lock - 0.11, 2.50, r"ITU-R BT.1359 容忍窗 $[-60,\,+40]\ \mathrm{ms}$",
            ha="center", va="center", fontsize=6.05, color=PALETTE["rust"], fontweight=600, zorder=8)
    ax.text(x_t0, 2.50, r"$t_{\mathrm{aud}}$ 采集原点", ha="center", va="center", fontsize=6.0, color=PALETTE["slate"], zorder=7)

    # ---- Bottom-Right Band: SRO Cross-Crystal Drift Mini-Plot + 25->90 Hz Resampling ----
    draw_box(ax, 2.84, 0.22, 10.18, 1.88, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.09)
    draw_box(ax, 2.98, 1.74, 7.10, 0.28,
             r"下路：跨晶振采样率偏移 (SRO) 长程防漂移与 $25\ \mathrm{Hz}\to 90\ \mathrm{Hz}$ 平滑跨帧率重采样",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.7, fontsize=7.4, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    # Left mini-plot: SRO 20-100 ppm drift vs PLL adaptive resampling over 30 min
    draw_box(ax, 2.98, 0.34, 4.78, 1.30, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.06)
    ax.text(5.37, 1.52, r"跨晶振 SRO 漂移 ($20\text{–}100\ \mathrm{ppm}$) vs. PLL 锁相环补偿",
            ha="center", va="center", fontsize=6.55, fontweight=600, color=PALETTE["plum"], zorder=5)
    px0, py0, pw, ph = 3.50, 0.56, 3.96, 0.80
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE["slate"], lw=0.8, zorder=4)
    # Safe band [0..+40 ms] out of 120 ms full scale
    y_40 = py0 + ph * (40.0 / 120.0)
    ax.add_patch(Rectangle((px0, py0), pw, y_40 - py0, facecolor=TINTS["teal"], edgecolor="none", alpha=0.55, zorder=4))
    ax.plot([px0, px0 + pw], [y_40, y_40], color=PALETTE["rust"], lw=0.95, ls="--", zorder=5)
    ax.text(px0 - 0.06, y_40, "+40ms", ha="right", va="center", fontsize=5.7, color=PALETTE["rust"], zorder=6)
    ax.text(px0 - 0.06, py0 + ph, "120ms", ha="right", va="center", fontsize=5.7, color=PALETTE["muted"], zorder=6)
    # Uncompensated drift line (reaches ~108 ms at 30 min -> 60 ppm * 1800 s = 108 ms)
    t_min = np.linspace(0, 30, 80)
    sx_p = px0 + pw * (t_min / 30.0)
    y_drift = py0 + ph * ((t_min * 3.6) / 120.0)
    y_pll = py0 + ph * ((6.0 + 3.0 * np.sin(t_min * 0.6)) / 120.0)
    ax.plot(sx_p, y_drift, color=PALETTE["rust"], lw=1.45, zorder=6)
    ax.plot(sx_p, y_pll, color=PALETTE["teal"], lw=1.5, zorder=6)
    ax.text(px0 + 0.44 * pw, py0 + 0.86 * ph, r"未补偿：30 min 漂移 $> 100\ \mathrm{ms}$", ha="center", va="center", fontsize=5.85, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(px0 + 0.68 * pw, py0 + 0.16 * ph, "PLL 亚采样微调稳守安全带", ha="center", va="center", fontsize=5.85, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(px0 + pw / 2, 0.43, r"连续通话时长 ($0\text{–}30\ \mathrm{min}$)", ha="center", va="center", fontsize=5.95, color=PALETTE["muted"], zorder=5)

    # Right box: 25 Hz -> 90 Hz spline/SLERP + commercial license alert
    draw_box(ax, 7.98, 0.34, 4.88, 1.30,
             r"$25\ \mathrm{Hz}$ 动作潜态 $\to$ $90\ \mathrm{Hz}$ VR/高刷显示平滑重采样：" + "\n"
             "• 避免最近邻复制导致的 3-2 视觉顿挫锯齿\n"
             "• 在低维动作潜空间执行三次样条 / 球面插值 (SLERP) 后送 3DGS\n"
             "*许可警示：LivePortrait / Ditto 默认内嵌非商用 InsightFace，商用须替换！",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=6.75, ha="left", pad_x=0.11)

    # Fan-out arrows from Audio Master Clock to 3 right bands (clean straight horizontal entries!)
    draw_arrow(ax, (2.46, 5.66), (2.81, 5.66), color=PALETTE["teal"], lw=1.55)
    draw_arrow(ax, (2.46, 3.55), (2.81, 3.55), color=PALETTE["rust"], lw=1.55)
    draw_arrow(ax, (2.46, 1.15), (2.81, 1.15), color=PALETTE["plum"], lw=1.55)

    return save_concept_png(fig, FIG_DIR / "fig136_concept_avatar_multiclock_sync.png")


def make_fig137_concept_voice_gui_audiovla() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.8), (0, 13.2), (0, 6.8),
        "实时看屏 Voice-to-GUI 双通道解耦（数字护栏）与具身 Audio-VLA 多环安全控制（物理急停）",
    )

    # ---- Top Half (a): Voice-to-GUI & Smart Glasses 8% Duty-Cycle Gating ----
    draw_box(ax, 0.18, 3.46, 12.84, 3.04, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 6.02, 12.52, 0.36,
             r"(a) 实时看屏 Voice-to-GUI 双通道解耦与智能眼镜 $8\%$ 占空比端云门控（守住数字世界写操作）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.36, 4.80, 2.58, 1.08,
             "端侧快环：智能眼镜 / 手机\n• 常驻低功耗唤醒 + VAD + 帧差\n• 本地波导显示 " + r"$< 20\ \mathrm{ms}$" + " 动到光\n• 仅 " + r"$8\%$" + " 占空比唤醒云端",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.8)
    draw_box(ax, 3.26, 4.80, 2.94, 1.08,
             "慢环全模态 GUI 规划大脑\n• 融合屏幕 DOM / 截图 + 语音意图\n• 生成结构化操作序列：\n  click(x,y) / type() / scroll()",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.8)

    # Split Confirmation Gate (Read-only green pass vs High-risk Write rust lock)
    draw_box(ax, 6.52, 4.80, 3.08, 1.08, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.2, rounding=0.07)
    ax.text(8.06, 5.74, "数字世界硬约束确认闸门", ha="center", va="center", fontsize=6.95, fontweight=600, color=PALETTE["rust"], zorder=5)
    draw_box(ax, 6.64, 5.26, 2.84, 0.34, "只读浏览 / 翻页 → 静默放行",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=6.45, text_color=PALETTE["teal"], rounding=0.04, zorder=5)
    draw_box(ax, 6.64, 4.88, 2.84, 0.34, "支付 / 删档 / 发送 → 挂起 + 口语确认",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=6.45, text_color=PALETTE["rust"], fontweight=600, rounding=0.04, zorder=5)

    draw_box(ax, 9.92, 4.80, 2.92, 1.08,
             "执行引擎与口语回执\n• OS Accessibility / 浏览器执行\n• 小脑实时播报执行结果\n  并随时支持语音撤销",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=6.85)

    draw_arrow(ax, (2.97, 5.34), (3.23, 5.34), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.23, 5.34), (6.49, 5.34), color=PALETTE["rust"], lw=1.35)
    draw_arrow(ax, (9.63, 5.34), (9.89, 5.34), color=PALETTE["teal"], lw=1.3)

    # Visual Smart Glasses Power/Thermal Comparison Bar Chart (E17-12, 770 mWh)
    draw_box(ax, 0.36, 3.60, 12.48, 1.06, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, rounding=0.07)
    ax.text(0.50, 4.49, r"智能眼镜 $770\ \mathrm{mWh}$ 功耗与热预算实测（E17-12）",
            ha="left", va="center", fontsize=7.05, fontweight=600, color=PALETTE["ochre"], zorder=5)
    # Bar chart on left half (x=2.05..7.55)
    bx0, bmax_w = 2.10, 4.70
    x_red = bx0 + bmax_w * (800.0 / 1800.0)
    ax.plot([x_red, x_red], [3.68, 4.38], color=PALETTE["rust"], lw=1.1, ls="--", zorder=6)
    ax.text(x_red + 0.06, 4.33, "800 mW 温控红线", ha="left", va="center", fontsize=5.95, color=PALETTE["rust"], fontweight=600, zorder=7)
    # Bar 1: Always-on cloud 1,655 mW
    w_cloud = bmax_w * (1655.0 / 1800.0)
    ax.add_patch(Rectangle((bx0, 4.04), w_cloud, 0.22, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.86, zorder=5))
    ax.text(bx0 - 0.08, 4.15, "全时云推流", ha="right", va="center", fontsize=6.35, color=PALETTE["rust"], zorder=6)
    ax.text(bx0 + w_cloud - 0.10, 4.15, "1,655 mW (过热 · 续航 27.9 min)", ha="right", va="center", fontsize=6.15, color="#FFFFFF", fontweight=600, zorder=7)
    # Bar 2: Edge-gated 8% -> 321 mW
    w_edge = bmax_w * (321.0 / 1800.0)
    ax.add_patch(Rectangle((bx0, 3.74), w_edge, 0.22, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.90, zorder=5))
    ax.text(bx0 - 0.08, 3.85, "端侧门控 8%", ha="right", va="center", fontsize=6.35, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(x_red + 0.08, 3.85, "321 mW（稳居安全温带 · 续航 143.9 min，跃升 5.16×）",
            ha="left", va="center", fontsize=6.25, color=PALETTE["teal"], fontweight=600, zorder=7)

    # Right summary pill inside power box
    draw_box(ax, 8.92, 3.72, 3.78, 0.80,
             "端云解耦核心收益：\n本地轻量门控过滤 92% 无效视频帧，\n同步守住鼻梁热舒适线与全天佩戴续航",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=6.6, ha="left", pad_x=0.10, rounding=0.05)

    # ---- Bottom Half (b): Embodied Audio-VLA Multi-Loop Control + VoiceGuard Hardware E-Stop ----
    draw_box(ax, 0.18, 0.18, 12.84, 3.08, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 2.78, 12.52, 0.36,
             "(b) 具身机器人 Audio-VLA 多环安全控制与 VoiceGuard 本地硬件急停旁路（守住物理世界碰撞）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.05, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.36, 1.48, 2.58, 1.16,
             "多模态感官融合输入\n• 视觉 RGB-D + 口语指令\n• 接触声学 (Contact Acoustics)：\n  抓取滑动、微碰撞、倒水满溢声",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.75)
    draw_box(ax, 3.26, 1.48, 2.94, 1.16,
             r"慢环语义 VLA 规划 ($5\text{–}10\ \mathrm{Hz}$)" + "\n• VITA-E / Audio-VLA / HEAR\n• SocialVLA / ListenVLA\n• 语音交互与长程动作块规划",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=6.75)
    draw_box(ax, 6.52, 1.48, 3.08, 1.16,
             r"快环运动伺服控制 ($50\text{–}200\ \mathrm{Hz}$)" + "\n• 动作块流式平滑插值 (Action Chunk)\n• 结合高频接触声学微调夹爪力度\n  防止易碎品捏碎或打滑",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.75)
    draw_box(ax, 9.92, 1.48, 2.92, 1.16,
             "机械臂 / 移动底盘执行器\n物理力矩与关节位置输出\n（存在不可逆物理碰撞风险）",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, fontsize=6.85)

    draw_arrow(ax, (2.97, 2.06), (3.23, 2.06), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.23, 2.06), (6.49, 2.06), color=PALETTE["teal"], lw=1.35)
    draw_arrow(ax, (9.63, 2.06), (9.89, 2.06), color=PALETTE["plum"], lw=1.35)

    # VoiceGuard Hardware E-Stop Bypass Circuit: drops directly from Sensor (left) -> VoiceGuard -> Actuators (right)!
    ax.plot([1.65, 1.65], [1.45, 0.78], color=PALETTE["rust"], lw=1.9, zorder=5)
    draw_arrow(ax, (1.65, 0.78), (2.28, 0.78), color=PALETTE["rust"], lw=1.9)
    draw_box(ax, 2.32, 0.34, 7.60, 0.88,
             r"VoiceGuard（arXiv:2611.19984）端侧硬件急停旁路（$< 50\ \mathrm{ms}$ 反射弧，完全绕过云端与慢环大模型！）" + "\n"
             "独立轻量 DSP 监听「停下 / 别动 / 尖叫 / 玻璃碎裂撞击声」→ 直接触发底层力矩切断与安全抱闸",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, fontsize=6.95, ha="left", pad_x=0.12)
    ax.plot([9.95, 11.38], [0.78, 0.78], color=PALETTE["rust"], lw=1.9, zorder=5)
    draw_arrow(ax, (11.38, 0.78), (11.38, 1.45), color=PALETTE["rust"], lw=1.9)
    ax.text(11.38, 0.56, r"硬连线急停断矩 ($<50\ \mathrm{ms}$)", ha="center", va="center", fontsize=6.7, fontweight=600, color=PALETTE["rust"])
    ax.text(1.53, 1.12, "本地直采\n不经云端", ha="right", va="center", fontsize=6.05, fontweight=600, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig137_concept_voice_gui_audiovla.png")


# ---------------------------------------------------------------------------
# Chapter 18 Concept Diagrams: fig138 .. fig139
# ---------------------------------------------------------------------------

def make_fig138_concept_four_domain_shift_axes() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.8), (0, 13.2), (0, 6.8),
        "打破洁净成人语音 Tokenizer“温室归纳偏置”的四条正交域偏移轴全景",
    )

    # ---- Center Core: Greenhouse Assumptions ----
    draw_box(ax, 4.52, 2.66, 4.16, 1.48,
             "主流语音 Tokenizer 隐含的五条「温室假设」\n"
             "• 语种：英语或标准单语（重音计时）\n"
             "• 说话人：声带/构音正常的流利成年人\n"
             "• 载体：空气传播声波（非皮层/肌电）\n"
             "• 带宽：人声频带 " + r"$80\ \mathrm{Hz}\text{–}8\ \mathrm{kHz}$" + "\n"
             "• 录制：分布一致的消费级麦克风",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.45, fontsize=6.85, linespacing=1.28, rounding=0.12, zorder=6)

    # Side unified diagnostic cards in the middle left & right bands
    draw_box(ax, 0.24, 2.94, 3.82, 0.92,
             "统一物理诊断视角：\n先查采样率 " + r"$f_s$" + "、时频滤波核、\n量化瓶颈与时间窗是否匹配物理载体！",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.0)
    draw_box(ax, 9.14, 2.94, 3.82, 0.92,
             "通用音频基础模型真实边界：\n走出 " + r"$16\ \mathrm{kHz}$" + " 洁净英语温室，\n方见表征归纳偏置的硬约束！",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.0)

    # ---- Axis 1 (Top-Left, Blue): Language & Suprasegmental Shift + Mandarin f0 Contour Inset ----
    draw_box(ax, 0.20, 4.44, 5.44, 2.14, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 6.14, 5.16, 0.32, "域偏移轴一：语言与超音段偏移（声调与语码转换）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(0.42, 6.02,
            "• 失效：低码率 K-means/VQ 耗尽码字于共振峰，抹平词汇声调 " + r"$f_0$" + " (2604.07467)\n"
            "• 语码转换：单语 LID 先验劫持中英混说（如 sync → 星克）\n"
            "• 破局：说话人归一化半音 + ToneUnit FSQ + Omnilingual ASR",
            ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini Mandarin 4-tone f0 contour inset at bottom of Axis 1
    draw_box(ax, 0.38, 4.56, 5.08, 0.62, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.8, rounding=0.05)
    ax.text(0.50, 4.87, r"声调 $f_0$ 对比：", ha="left", va="center", fontsize=6.25, fontweight=600, color=PALETTE["blue"], zorder=5)
    tone_t = np.linspace(0, 1, 40)
    tones = [
        (1.55, 0.78 + 0.0 * tone_t, "阴平55"),
        (2.38, 0.36 + 0.46 * tone_t, "阳平35"),
        (3.21, 0.56 - 0.36 * np.sin(np.pi * tone_t) + 0.14 * tone_t, "上声214"),
        (4.04, 0.84 - 0.60 * tone_t, "去声51"),
    ]
    for tx0_t, ty_norm, tlbl in tones:
        ax.plot(tx0_t + 0.56 * tone_t, 4.68 + 0.38 * ty_norm, color=PALETTE["blue"], lw=1.35, zorder=6)
        ax.plot([tx0_t, tx0_t + 0.56], [4.88, 4.88], color=PALETTE["rust"], lw=0.85, ls="--", alpha=0.8, zorder=5)
        ax.text(tx0_t + 0.28, 4.61, tlbl, ha="center", va="bottom", fontsize=5.55, color=PALETTE["muted"], zorder=6)
    ax.text(5.38, 4.87, "虚线=VQ\n抹平", ha="right", va="center", fontsize=5.65, color=PALETTE["rust"], zorder=6)

    # ---- Axis 2 (Top-Right, Rust): Physiological Fluency & Clinical Shift + 600ms VAD Cutoff Inset ----
    draw_box(ax, 7.56, 4.44, 5.44, 2.14, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.70, 6.14, 5.16, 0.32, "域偏移轴二：生理流畅度与临床声学偏移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(7.78, 6.02,
            "• 失效：口吃静默阻塞、构音障碍与失语长停顿频繁触发默认\n"
            "  " + r"$600\ \mathrm{ms}$" + " VAD 抢答截断，导致无障碍交互彻底失效\n"
            "• 临床陷阱：呼吸/咳嗽模型 (HeAR/OPERA) 易学到设备混杂捷径 (Coppock 2024)",
            ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini stuttering silent block + premature VAD cutoff inset
    draw_box(ax, 7.74, 4.56, 5.08, 0.62, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.8, rounding=0.05)
    ax.plot([7.92, 12.64], [4.84, 4.84], color=PALETTE["line"], lw=0.75, zorder=4)
    # Speech burst 1
    sb1 = np.linspace(7.96, 9.04, 60)
    ax.plot(sb1, 4.84 + 0.16 * np.sin(2 * np.pi * 8 * (sb1 - 7.96)) * np.sin(np.pi * (sb1 - 7.96) / 1.08), color=PALETTE["blue"], lw=1.0, zorder=5)
    # Stuttering silent block 850 ms (x=9.04..11.24)
    ax.add_patch(Rectangle((9.04, 4.74), 2.20, 0.24, facecolor=TINTS["ochre"], edgecolor="none", alpha=0.65, zorder=4))
    ax.text(9.96, 4.60, r"口吃静默阻塞 ($>600\ \mathrm{ms}$)", ha="center", va="bottom", fontsize=5.75, color=PALETTE["ochre"], fontweight=600, zorder=6)
    # Default 600 ms VAD cutoff red dashed line (stops cleanly above bottom label)
    ax.plot([10.48, 10.48], [4.74, 5.13], color=PALETTE["rust"], lw=1.3, ls="--", zorder=6)
    ax.text(10.55, 5.04, "默认 VAD 抢答误切", ha="left", va="center", fontsize=5.8, color=PALETTE["rust"], fontweight=600, zorder=7)
    # Resumed speech burst 2
    sb2 = np.linspace(11.24, 12.56, 60)
    ax.plot(sb2, 4.84 + 0.15 * np.sin(2 * np.pi * 8 * (sb2 - 11.24)) * np.sin(np.pi * (sb2 - 11.24) / 1.32), color=PALETTE["slate"], lw=1.0, alpha=0.65, zorder=5)

    # ---- Axis 3 (Bottom-Left, Plum): Bio-Electric & Articulatory Shift + ECoG Traces Inset ----
    draw_box(ax, 0.20, 0.22, 5.44, 2.14, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 1.92, 5.16, 0.32, "域偏移轴三：生物电与构音物理载体偏移",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(0.42, 1.80,
            "• 失效：信号不再是空气声压，切换为皮层脑电 (ECoG)、\n"
            "  表面肌电 (sEMG) 或唇舌颌轨迹，声学梅尔前端完全失效\n"
            "• 破局：SPARC / Sylber 2.0 构音编码 + " + r"$80\ \mathrm{ms}$" + " 因果流式 ECoG",
            ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini 3-channel ECoG / sEMG neural trace inset
    draw_box(ax, 0.38, 0.34, 5.08, 0.62, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.8, rounding=0.05)
    ex = np.linspace(1.52, 4.18, 120)
    et = (ex - 1.52) / 2.66
    for ch_i, (cy_e, c_e, freq_e) in enumerate([(0.79, PALETTE["plum"], 7.5), (0.61, PALETTE["blue"], 11.0), (0.44, PALETTE["teal"], 5.2)]):
        ax.plot(ex, cy_e + 0.055 * np.sin(2 * np.pi * freq_e * et + ch_i) * np.cos(2 * np.pi * 1.4 * et), color=c_e, lw=1.0, zorder=5)
    ax.text(0.48, 0.65, "多导 ECoG /\nsEMG 神经流", ha="left", va="center", fontsize=6.05, fontweight=600, color=PALETTE["plum"], zorder=5)
    draw_arrow(ax, (4.24, 0.65), (4.48, 0.65), color=PALETTE["plum"], lw=1.15)
    draw_box(ax, 4.52, 0.44, 0.86, 0.42, "构音空间\n" + r"$80\ \mathrm{ms}$", fc=TINTS["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=5.85, text_color=PALETTE["plum"], rounding=0.04, zorder=5)

    # ---- Axis 4 (Bottom-Right, Teal): Non-Human Acoustic & Industrial Shift + Bandwidth Inset ----
    draw_box(ax, 7.56, 0.22, 5.44, 2.14, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.70, 1.92, 5.16, 0.32, "域偏移轴四：非人声波物理与工业工况偏移",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(7.78, 1.80,
            "• 失效：鸟鸣、蝙蝠超声与轴承冲击远超 " + r"$8\ \mathrm{kHz}$" + " 人声梅尔上限，\n"
            "  强行 " + r"$16\ \mathrm{kHz}$" + " 采样触发奈奎斯特混叠折叠；工业转速/负载域漂移\n"
            "• 破局：" + r"$32\text{–}96\ \mathrm{kHz}$" + " 宽带 + Perch 2.0 / NatureLM / DCASE",
            ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini frequency-band coverage comparison bar (0..48 kHz)
    draw_box(ax, 7.74, 0.34, 5.08, 0.62, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.8, rounding=0.05)
    bx_f0, bw_f = 7.90, 4.76
    ax.add_patch(Rectangle((bx_f0, 0.56), bw_f * (8.0 / 48.0), 0.26, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.82, zorder=5))
    ax.add_patch(Rectangle((bx_f0 + bw_f * (8.0 / 48.0), 0.56), bw_f * (40.0 / 48.0), 0.26, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.82, zorder=5))
    ax.plot([bx_f0 + bw_f * (8.0 / 48.0)] * 2, [0.53, 0.89], color=PALETTE["rust"], lw=1.2, ls="--", zorder=6)
    ax.text(bx_f0 + bw_f * (4.0 / 48.0), 0.69, "人声", ha="center", va="center", fontsize=5.9, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(bx_f0 + bw_f * (28.0 / 48.0), 0.69, "鸟鸣 / 工业轴承高频谐波 / 超声 (8–48+ kHz)", ha="center", va="center", fontsize=5.95, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(bx_f0 + bw_f * (8.0 / 48.0), 0.43, r"Nyquist 截断 ($8\ \mathrm{kHz}$)", ha="center", va="center", fontsize=5.65, color=PALETTE["rust"], fontweight=600, zorder=7)

    # Diagonal outward arrows from center greenhouse core to the 4 axes
    draw_arrow(ax, (5.38, 4.18), (4.86, 4.42), color=PALETTE["blue"], lw=1.85)
    draw_arrow(ax, (7.82, 4.18), (8.34, 4.42), color=PALETTE["rust"], lw=1.85)
    draw_arrow(ax, (5.38, 2.62), (4.86, 2.38), color=PALETTE["plum"], lw=1.85)
    draw_arrow(ax, (7.82, 2.62), (8.34, 2.38), color=PALETTE["teal"], lw=1.85)

    return save_concept_png(fig, FIG_DIR / "fig138_concept_four_domain_shift_axes.png")


def make_fig139_concept_neuro_sparc_bioacoustics() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.4), (0, 13.2), (0, 6.4),
        r"神经无声语音解码 (SPARC / Sylber 2.0 / $80\ \mathrm{ms}$ ECoG) 与生物/工业声学架构全景",
    )

    # ---- Left Panel (a): Articulatory Coding & 80 ms Streaming ECoG BCI ----
    draw_box(ax, 0.18, 0.22, 6.46, 5.86, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.60, 6.14, 0.38,
             r"(a) 构音运动学编码 (SPARC / Sylber 2.0) 与 $80\ \mathrm{ms}$ 流式 ECoG 脑机语音",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=7.95, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Upper sub-flow: SPARC / Sylber 2.0 with visual articulatory kinematic curves + disentangled speaker timbre arrow
    draw_box(ax, 0.36, 3.68, 6.10, 1.76, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, rounding=0.08)
    ax.text(3.41, 5.29, "SPARC / Sylber 2.0：解耦物理构音瓶颈（极低维、可解释、跨说话人不变）",
            ha="center", va="center", fontsize=7.15, fontweight=600, color=PALETTE["blue"])
    draw_box(ax, 0.48, 4.18, 1.38, 0.92, "语音波形\n(声道 + 声源\n耦合信号)", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=6.75)

    # Visual 12-14D kinematic curves box
    draw_box(ax, 2.14, 4.18, 2.40, 0.92, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.06)
    ax.text(3.34, 4.96, r"12–14 维构音轨迹 ($50\ \mathrm{Hz}$ / 音节)", ha="center", va="center", fontsize=6.35, fontweight=600, color=PALETTE["blue"], zorder=5)
    kx = np.linspace(2.26, 4.42, 80)
    kt = (kx - 2.26) / 2.16
    ax.plot(kx, 4.74 + 0.085 * np.sin(2 * np.pi * 1.6 * kt), color=PALETTE["blue"], lw=1.2, zorder=5)
    ax.plot(kx, 4.58 + 0.07 * np.cos(2 * np.pi * 2.1 * kt + 0.6), color=PALETTE["teal"], lw=1.2, zorder=5)
    ax.plot(kx, 4.44 + 0.045 * np.sin(2 * np.pi * 1.1 * kt + 1.2), color=PALETTE["ochre"], lw=1.1, ls="--", zorder=5)
    ax.text(3.34, 4.26, r"唇/舌/颌运动学 + 音高 $f_0$ + 响度", ha="center", va="center", fontsize=5.85, color=PALETTE["ink"], zorder=6)

    draw_box(ax, 4.82, 4.18, 1.50, 0.92, "可控声码合成器\n结合音色嵌入\n高保真发声", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.75)
    draw_arrow(ax, (1.89, 4.64), (2.11, 4.64), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (4.57, 4.64), (4.79, 4.64), color=PALETTE["teal"], lw=1.2)

    # Disentangled speaker timbre badge feeding UP into synthesizer
    draw_box(ax, 4.62, 3.76, 1.72, 0.28, "解耦说话人音色嵌入", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=6.25, text_color=PALETTE["ochre"], rounding=0.04)
    draw_arrow(ax, (5.57, 4.06), (5.57, 4.17), color=PALETTE["ochre"], lw=1.15, style="-|>,head_length=4.0,head_width=2.5")
    ax.text(2.48, 3.90, "内容运动学与说话人身份彻底解耦", ha="center", va="center", fontsize=6.35, color=PALETTE["muted"])

    # Lower sub-flow: Littlejohn 2025 80 ms Streaming ECoG BCI + latency bar comparison
    draw_box(ax, 0.36, 1.56, 6.10, 1.94, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, rounding=0.08)
    ax.text(3.41, 3.35, r"Littlejohn et al. (2025) 因果流式脑机语音假体：突破“句末等待”至 $80\ \mathrm{ms}$",
            ha="center", va="center", fontsize=7.1, fontweight=600, color=PALETTE["plum"])
    draw_box(ax, 0.48, 2.24, 1.56, 0.94, "皮层 ECoG /\n表面 sEMG 电极\n捕获运动皮层\n发声意图电信号", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=6.65)
    draw_box(ax, 2.34, 2.24, 2.12, 0.94, "因果流式神经解码器\n" + r"$80\ \mathrm{ms}$ 滑窗即时输出" + "\n构音 / 离散语音单元\n（无需等整句想完）", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.65)
    draw_box(ax, 4.76, 2.24, 1.56, 0.94, "个性化声码器\n还原失语患者\n病前本人音色\n实现自然对话", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.65)
    draw_arrow(ax, (2.07, 2.71), (2.31, 2.71), color=PALETTE["plum"], lw=1.2)
    draw_arrow(ax, (4.49, 2.71), (4.73, 2.71), color=PALETTE["teal"], lw=1.2)

    # Mini latency comparison strip inside ECoG panel
    draw_box(ax, 0.48, 1.66, 5.84, 0.44, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, rounding=0.05)
    ax.text(0.58, 1.88, "延迟压缩：", ha="left", va="center", fontsize=6.15, fontweight=600, color=PALETTE["plum"], zorder=5)
    ax.add_patch(Rectangle((1.42, 1.90), 2.55, 0.14, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.72, zorder=5))
    ax.text(4.04, 1.97, r"传统句末缓冲 ($2\text{–}5\ \mathrm{s}$)", ha="left", va="center", fontsize=5.85, color=PALETTE["slate"], zorder=5)
    ax.add_patch(Rectangle((1.42, 1.71), 0.22, 0.14, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))
    ax.text(1.72, 1.78, r"2025 因果滑窗 ($80\ \mathrm{ms}$，逼近人耳听觉反馈闭环)", ha="left", va="center", fontsize=5.85, color=PALETTE["teal"], fontweight=600, zorder=5)

    draw_box(ax, 0.36, 0.38, 6.10, 1.02,
             "关键突破意义：将高噪声神经电信号先映射到低维生理构音空间 (SPARC) 而非直接回归高维波形，\n"
             "大幅降低神经-声学病态逆映射难度，首次让失语患者以亚百毫秒延迟流畅开口对话。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.9, ha="left", pad_x=0.11)

    # ---- Right Panel (b): Bioacoustics & Industrial Acoustics ----
    draw_box(ax, 6.84, 0.22, 6.18, 5.86, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.00, 5.60, 5.86, 0.38, "(b) 生物声学 (Perch 2.0 / NatureLM) 与工业异常监测 (DCASE)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Wideband frontend with mini spectrum band strip
    draw_box(ax, 7.00, 4.18, 5.86, 1.26, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, rounding=0.07)
    ax.text(7.12, 5.29, r"第一步：重构宽带物理前端（摆脱 $16\ \mathrm{kHz}$ / 80-Mel 人声偏置）",
            ha="left", va="center", fontsize=7.0, fontweight=600, color=PALETTE["blue"], zorder=5)
    ax.text(7.12, 5.10,
            "• 鸟鸣 / 鲸豚 / 超声：" + r"$32\text{–}96\ \mathrm{kHz}$" + " 采样 + PCEN 自适应增益抗野外风噪\n"
            "• 工业旋转机械：高分辨率线性 STFT / 包络谱，保留高频轴承微冲击谐波",
            ha="left", va="top", fontsize=6.7, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini spectrum bar at bottom of frontend card
    ax.add_patch(Rectangle((7.14, 4.28), 1.42, 0.24, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.78, zorder=5))
    ax.add_patch(Rectangle((8.56, 4.28), 4.14, 0.24, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.85, zorder=5))
    ax.text(7.85, 4.40, r"人声 $0\text{–}8\ \mathrm{kHz}$", ha="center", va="center", fontsize=5.8, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(10.63, 4.40, "生态宽带与工业高频冲击带 (8–48+ kHz)", ha="center", va="center", fontsize=5.9, color="#FFFFFF", fontweight=600, zorder=6)

    # Two parallel tracks below
    draw_box(ax, 7.00, 1.62, 2.82, 2.30, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.07)
    draw_box(ax, 7.10, 3.52, 2.62, 0.30, "生物声学“麻鳽教训”", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.7, fontsize=7.0, text_color="#FFFFFF", rounding=0.04, fontweight=600)
    ax.text(7.12, 3.40,
            "(Perch 2.0: The Bittern Lesson)\n"
            "• 实证：大规模物种分类有监督\n  预训练表征在稀缺物种迁移上\n  显著击败纯音频 SSL\n"
            "• NatureLM-audio：对接 LLM\n  支持跨物种计数与生态问答",
            ha="left", va="top", fontsize=6.65, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini bar inside Perch card showing Supervised > Pure SSL
    ax.add_patch(Rectangle((7.84, 1.94), 1.72, 0.14, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))
    ax.text(7.80, 2.01, "物种监督", ha="right", va="center", fontsize=5.6, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.add_patch(Rectangle((7.84, 1.74), 1.10, 0.14, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.7, zorder=5))
    ax.text(7.80, 1.81, "纯 SSL", ha="right", va="center", fontsize=5.6, color=PALETTE["slate"], zorder=5)

    draw_box(ax, 10.04, 1.62, 2.82, 2.30, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, rounding=0.07)
    draw_box(ax, 10.14, 3.52, 2.62, 0.30, "工业声学异常检测", fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.7, fontsize=7.0, text_color="#FFFFFF", rounding=0.04, fontweight=600)
    ax.text(10.16, 3.40,
            "(DCASE 2024–2026 Task 2)\n"
            "• 仅用正常工况音频训练，\n  检测未知早期故障异响\n"
            "• 痛点：机器转速、负载与产线\n  底噪的剧烈域偏移\n"
            "• 方案：多尺度频谱+属性解耦",
            ha="left", va="top", fontsize=6.65, color=PALETTE["ink"], linespacing=1.30, zorder=5)
    # Mini normal cluster vs shifted fault outlier glyph
    ax.add_patch(Ellipse((10.92, 1.88), 0.92, 0.32, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.85, zorder=5))
    ax.text(10.92, 1.88, "正常工况流形", ha="center", va="center", fontsize=5.6, color=PALETTE["teal"], zorder=6)
    ax.scatter([12.22], [1.92], s=30, color=PALETTE["rust"], marker="x", lw=1.5, zorder=6)
    ax.text(12.22, 1.75, "故障异常", ha="center", va="center", fontsize=5.6, color=PALETTE["rust"], fontweight=600, zorder=6)
    draw_arrow(ax, (11.42, 1.88), (12.06, 1.91), color=PALETTE["rust"], lw=0.95, ls="--", style="-|>,head_length=3.8,head_width=2.2")

    draw_arrow(ax, (8.41, 4.14), (8.41, 3.96), color=PALETTE["teal"], lw=1.3)
    draw_arrow(ax, (11.45, 4.14), (11.45, 3.96), color=PALETTE["ochre"], lw=1.3)

    draw_box(ax, 7.00, 0.38, 5.86, 1.04,
             "跨领域共性启示：\n"
             "面对高度非平稳的生态与工业声景，强行照搬人类语音 SSL / Codec 词表往往事倍功半；\n"
             "尊重采样定理、匹配目标频带物理规律并与领域监督先验结合，才是通用听觉的根基。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.9, ha="left", pad_x=0.11)

    return save_concept_png(fig, FIG_DIR / "fig139_concept_neuro_sparc_bioacoustics.png")


# ---------------------------------------------------------------------------
# Appendix A, B, C Concept Diagrams: fig140 .. fig142
# ---------------------------------------------------------------------------

def make_fig140_concept_tensor_axis_bridge() -> Path:
    fig, ax = setup_canvas(
        (13.2, 6.9), (0, 13.2), (0, 6.9),
        "跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑（全局契约 N9）",
    )

    def draw_3d_cuboid(
        x0: float, y0: float, w: float, h: float, dx: float, dy: float,
        *, fc_front: str, fc_top: str, fc_side: str, ec: str, n_rows: int = 3, n_cols: int = 4, zorder: int = 5,
    ) -> None:
        # Front face
        front = Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
                        closed=True, facecolor=fc_front, edgecolor=ec, lw=0.95, zorder=zorder)
        # Top face
        top = Polygon([(x0, y0 + h), (x0 + dx, y0 + h + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
                      closed=True, facecolor=fc_top, edgecolor=ec, lw=0.85, zorder=zorder)
        # Right side face
        side = Polygon([(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
                       closed=True, facecolor=fc_side, edgecolor=ec, lw=0.85, zorder=zorder)
        ax.add_patch(top)
        ax.add_patch(side)
        ax.add_patch(front)
        # Internal slice grid on front face
        for r in range(1, n_rows):
            ry = y0 + h * (r / n_rows)
            ax.plot([x0, x0 + w], [ry, ry], color=ec, lw=0.55, alpha=0.55, zorder=zorder + 1)
            ax.plot([x0 + w, x0 + w + dx], [ry, ry + dy], color=ec, lw=0.5, alpha=0.45, zorder=zorder + 1)
        for c in range(1, n_cols):
            cx = x0 + w * (c / n_cols)
            ax.plot([cx, cx], [y0, y0 + h], color=ec, lw=0.55, alpha=0.55, zorder=zorder + 1)
            ax.plot([cx, cx + dx], [y0 + h, y0 + h + dy], color=ec, lw=0.5, alpha=0.45, zorder=zorder + 1)

    xs = [0.20, 3.44, 6.68, 9.92]
    jw = 3.08
    j_meta = [
        (xs[0], "交界 1 · 波形与梅尔谱接口", PALETTE["blue"], TINTS["blue"]),
        (xs[1], "交界 2 · Codec 与多流 LM", PALETTE["rust"], TINTS["rust"]),
        (xs[2], "交界 3 · 流时间与 CFG 参数", PALETTE["teal"], TINTS["teal"]),
        (xs[3], "交界 4 · 空间声道与因果缓冲", PALETTE["plum"], TINTS["plum"]),
    ]

    for i, (jx, jtitle, jec, jfc) in enumerate(j_meta):
        draw_box(ax, jx, 0.94, jw, 5.62, "", fc=jfc, ec=jec, lw=1.3, rounding=0.09)
        draw_box(ax, jx + 0.08, 6.10, jw - 0.16, 0.36, jtitle,
                 fc=jec, ec=jec, lw=0.7, fontsize=7.55, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        if i < 3:
            draw_arrow(ax, (jx + jw + 0.02, 3.82), (xs[i + 1] - 0.02, 3.82), color=PALETTE["ink"], lw=1.45)

    # ---- Junction 1 Visual Mechanism: 2D Mel Transpose + Causal STFT Window ----
    j0 = xs[0]
    draw_box(ax, j0 + 0.10, 4.18, jw - 0.20, 1.82, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.06)
    ax.text(j0 + jw / 2, 5.86, "2D 梅尔轴转置与因果 STFT", ha="center", va="center", fontsize=6.85, fontweight=600, color=PALETTE["blue"], zorder=5)
    # Left rectangle (B_mel x L)
    ax.add_patch(Rectangle((j0 + 0.24, 5.06), 0.96, 0.50, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=0.95, zorder=5))
    ax.text(j0 + 0.72, 5.31, r"$(B_{\mathrm{mel}}, L)$", ha="center", va="center", fontsize=6.3, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(j0 + 0.72, 4.96, "Whisper/Qwen", ha="center", va="top", fontsize=5.6, color=PALETTE["muted"], zorder=6)
    draw_arrow(ax, (j0 + 1.24, 5.31), (j0 + 1.72, 5.31), color=PALETTE["blue"], lw=1.15, style="<|-|>,head_length=4.0,head_width=2.4")
    ax.text(j0 + 1.48, 5.44, "swap\n(1,2)", ha="center", va="bottom", fontsize=5.2, color=PALETTE["blue"], zorder=6)
    # Right rectangle (L x B_mel)
    ax.add_patch(Rectangle((j0 + 1.78, 4.90), 0.56, 0.80, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=5))
    ax.text(j0 + 2.06, 5.30, r"$(L, B_{\mathrm{mel}})$", ha="center", va="center", fontsize=5.8, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(j0 + 2.66, 5.30, "ESPnet\nKaldi", ha="center", va="center", fontsize=5.5, color=PALETTE["muted"], zorder=6)
    # Mini causal STFT window diagram at bottom of J1 visual
    ax.plot([j0 + 0.26, j0 + 2.82], [4.38, 4.38], color=PALETTE["slate"], lw=0.8, zorder=5)
    ax.plot([j0 + 1.92, j0 + 1.92], [4.26, 4.74], color=PALETTE["rust"], lw=1.0, ls="--", zorder=6)
    wt_c = np.linspace(0, 1, 50)
    ax.fill_between(j0 + 0.72 + 1.20 * wt_c, 4.38, 4.38 + 0.28 * np.sin(np.pi * wt_c) ** 2, color=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.9, zorder=5)
    ax.plot(j0 + 1.32 + 1.20 * wt_c, 4.38 + 0.26 * np.sin(np.pi * wt_c) ** 2, color=PALETTE["rust"], lw=0.9, ls=":", zorder=6)
    ax.text(j0 + 1.28, 4.28, "center=False (因果)", ha="center", va="center", fontsize=5.55, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(j0 + 2.48, 4.67, "未来泄漏", ha="center", va="center", fontsize=5.4, color=PALETTE["rust"], zorder=6)

    draw_box(ax, j0 + 0.10, 1.82, jw - 0.20, 2.22, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, rounding=0.06)
    ax.text(j0 + jw / 2, 3.89, "接口布局与安全桥接规则", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["blue"])
    ax.text(j0 + 0.18, 3.72,
            "• soundfile / scipy: " + r"$(N_{\mathrm{sig}}, C)$" + "\n"
            "• torchaudio / Mimi: " + r"$(B, C, N_{\mathrm{sig}})$" + "\n"
            "• 用 wav.T 扩维，严禁隐式广播\n"
            "• 锁定 HTK vs Slaney 梅尔标度\n"
            "• 流式 STFT 严禁 center=True",
            ha="left", va="top", fontsize=6.45, color=PALETTE["ink"], linespacing=1.36)
    draw_box(ax, j0 + 0.10, 1.06, jw - 0.20, 0.64,
             "静默事故：半窗未来声学泄漏 /\n低频共振峰错位 2–3 梅尔带",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=6.45, text_color=PALETTE["rust"], rounding=0.05)

    # ---- Junction 2 Visual Mechanism (STAR): 3D Tensor Cuboid Axis Transpose (B,Q,T) -> (B,T,Q) ----
    j1 = xs[1]
    draw_box(ax, j1 + 0.10, 4.18, jw - 0.20, 1.82, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, rounding=0.06)
    ax.text(j1 + jw / 2, 5.86, r"3D 张量轴转置：$(B,Q,T)\to(B,T,Q)$", ha="center", va="center", fontsize=6.85, fontweight=600, color=PALETTE["rust"], zorder=5)
    # Left 3D Cuboid: (B, Q, T) — wide T, shorter Q, depth B
    draw_3d_cuboid(j1 + 0.26, 4.86, 0.92, 0.56, 0.22, 0.18,
                   fc_front=TINTS["blue"], fc_top="#D6E6F4", fc_side="#C4DCEF", ec=PALETTE["blue"], n_rows=3, n_cols=5)
    ax.text(j1 + 0.72, 4.74, r"$T$", ha="center", va="top", fontsize=6.3, color=PALETTE["blue"], fontweight=600)
    ax.text(j1 + 0.20, 5.14, r"$Q$", ha="right", va="center", fontsize=6.3, color=PALETTE["blue"], fontweight=600)
    ax.text(j1 + 0.30, 5.56, r"$B$", ha="center", va="bottom", fontsize=5.8, color=PALETTE["slate"])
    ax.text(j1 + 0.74, 4.54, r"$(B,Q,T)$", ha="center", va="top", fontsize=6.1, color=PALETTE["blue"], fontweight=600)

    # Transpose arrow between cuboids
    draw_arrow(ax, (j1 + 1.44, 5.18), (j1 + 1.88, 5.18), color=PALETTE["teal"], lw=1.45, style="-|>,head_length=4.6,head_width=2.8")
    ax.text(j1 + 1.66, 5.31, "swap\n(1,2)", ha="center", va="bottom", fontsize=5.5, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 1.66, 4.98, "禁reshape", ha="center", va="top", fontsize=5.35, color=PALETTE["rust"], fontweight=600)

    # Right 3D Cuboid: (B, T, Q) — tall T, narrow Q, depth B
    draw_3d_cuboid(j1 + 1.98, 4.72, 0.56, 0.84, 0.22, 0.16,
                   fc_front=TINTS["teal"], fc_top="#D3EAE3", fc_side="#BEE0D6", ec=PALETTE["teal"], n_rows=5, n_cols=3)
    ax.text(j1 + 2.26, 4.66, r"$Q$", ha="center", va="top", fontsize=6.3, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 2.86, 5.16, r"$T$", ha="left", va="center", fontsize=6.3, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 2.34, 4.46, r"$(B,T,Q)$", ha="center", va="top", fontsize=6.1, color=PALETTE["teal"], fontweight=600)

    # Mini GQA repeat vs tile strip at bottom of J2 visual
    ax.text(j1 + 0.20, 4.29, "GQA 扩头: repeat [K1,K1,K2,K2]", ha="left", va="center", fontsize=5.65, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 2.90, 4.29, "禁 tile", ha="right", va="center", fontsize=5.65, color=PALETTE["rust"], fontweight=600)

    draw_box(ax, j1 + 0.10, 1.82, jw - 0.20, 2.22, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, rounding=0.06)
    ax.text(j1 + jw / 2, 3.89, "接口布局与安全桥接规则", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["rust"])
    ax.text(j1 + 0.18, 3.72,
            "• EnCodec / DAC / Mimi：\n  码本优先 " + r"$(B, Q, T)$" + "\n"
            "• Moshi / Qwen-TTS 多流 LM：\n  时间优先 " + r"$(B, T, Q)$" + "\n"
            "• 必用 np.swapaxes(codes, 1, 2)\n"
            "• GQA 必用 np.repeat 防错配 KV",
            ha="left", va="top", fontsize=6.45, color=PALETTE["ink"], linespacing=1.34)
    draw_box(ax, j1 + 0.10, 1.06, jw - 0.20, 0.64,
             r"静默事故：$T=Q$ 时 reshape 不报错，" + "\n" + r"重建 $\mathrm{SNR}$ 跌破 $0\ \mathrm{dB}$！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=6.45, text_color=PALETTE["rust"], rounding=0.05)

    # ---- Junction 3 Visual Mechanism: Dual Opposite ODE Time Axes & CFG Conversion ----
    j2 = xs[2]
    draw_box(ax, j2 + 0.10, 4.18, jw - 0.20, 1.82, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.06)
    ax.text(j2 + jw / 2, 5.86, "流时间反号与 CFG 精确换算", ha="center", va="center", fontsize=6.85, fontweight=600, color=PALETTE["teal"], zorder=5)
    # Forward OT-CFM axis tau: 0 -> 1
    draw_arrow(ax, (j2 + 0.44, 5.44), (j2 + 2.64, 5.44), color=PALETTE["teal"], lw=1.6)
    ax.scatter([j2 + 0.44, j2 + 2.64], [5.44, 5.44], s=22, color=[PALETTE["slate"], PALETTE["teal"]], zorder=6)
    ax.text(j2 + 0.44, 5.56, r"$\mathbf{x}_0$ (噪)", ha="center", va="bottom", fontsize=5.8, color=PALETTE["slate"])
    ax.text(j2 + 2.64, 5.56, r"$\mathbf{x}_1$ (数据)", ha="center", va="bottom", fontsize=5.8, color=PALETTE["teal"])
    ax.text(j2 + 1.54, 5.54, r"OT-CFM: $\tau: 0\to 1,\ \mathbf{v}_{\mathrm{OT}}$", ha="center", va="bottom", fontsize=5.95, color=PALETTE["teal"], fontweight=600)
    # Reverse DDPM/EDM axis s = 1 - tau: 1 -> 0
    draw_arrow(ax, (j2 + 2.64, 4.96), (j2 + 0.44, 4.96), color=PALETTE["rust"], lw=1.6)
    ax.scatter([j2 + 0.44, j2 + 2.64], [4.96, 4.96], s=22, color=[PALETTE["rust"], PALETTE["slate"]], zorder=6)
    ax.text(j2 + 1.54, 5.06, r"EDM/DDPM: $s=1-\tau,\ \mathbf{v}_{\mathrm{rev}}=-\mathbf{v}_{\mathrm{OT}}$", ha="center", va="bottom", fontsize=5.75, color=PALETTE["rust"], fontweight=600)
    # CFG conversion pill
    draw_box(ax, j2 + 0.34, 4.28, 2.40, 0.42, r"CFG 换算：$\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=6.4, text_color=PALETTE["ochre"], fontweight=600, rounding=0.05)

    draw_box(ax, j2 + 0.10, 1.82, jw - 0.20, 2.22, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.06)
    ax.text(j2 + jw / 2, 3.89, "接口布局与安全桥接规则", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["teal"])
    ax.text(j2 + 0.18, 3.72,
            "• OT-CFM 正向积分 " + r"$\tau: 0\to 1$" + "\n  " + r"$\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$" + "\n"
            "• 逆向 " + r"$s=1-\tau$" + " 速度严格反号：\n  " + r"$\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = -\mathbf{v}_{\mathrm{OT}}$" + "\n"
            "• 偶数级 FSQ 必用预平移 / Mentzer",
            ha="left", va="top", fontsize=6.4, color=PALETTE["ink"], linespacing=1.34)
    draw_box(ax, j2 + 0.10, 1.06, jw - 0.20, 0.64,
             "静默事故：速度反号发散成纯噪 /\n偶数级 FSQ 丢弃边界码点",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=6.45, text_color=PALETTE["rust"], rounding=0.05)

    # ---- Junction 4 Visual Mechanism: 4-Lane FuMa -> AmbiX Permutation Wiring + Causal OLA ----
    j3 = xs[3]
    draw_box(ax, j3 + 0.10, 4.18, jw - 0.20, 1.82, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.06)
    ax.text(j3 + jw / 2, 5.86, "FuMa → AmbiX 重排与互补 OLA", ha="center", va="center", fontsize=6.85, fontweight=600, color=PALETTE["plum"], zorder=5)
    # 4-wire permutation schematic
    fuma_l = [r"$W/\sqrt{2}$", r"$X$", r"$Y$", r"$Z$"]
    ambix_l = [r"$W$", r"$Y$", r"$Z$", r"$X$"]
    # Mapping: FuMa idx -> AmbiX idx: 0->0 (*sqrt2), 1->3, 2->1, 3->2
    perm_map = [(0, 0, PALETTE["blue"]), (1, 3, PALETTE["rust"]), (2, 1, PALETTE["teal"]), (3, 2, PALETTE["plum"])]
    wy_top, wy_step = 5.56, 0.24
    ax.text(j3 + 0.44, 5.71, "FuMa", ha="center", va="center", fontsize=5.7, color=PALETTE["slate"], fontweight=600)
    ax.text(j3 + 2.64, 5.71, "AmbiX", ha="center", va="center", fontsize=5.7, color=PALETTE["plum"], fontweight=600)
    for k in range(4):
        yk = wy_top - k * wy_step
        ax.text(j3 + 0.56, yk, fuma_l[k], ha="right", va="center", fontsize=6.0, color=PALETTE["ink"])
        ax.text(j3 + 2.52, yk, ambix_l[k], ha="left", va="center", fontsize=6.0, color=PALETTE["plum"], fontweight=600)
    for s_i, d_i, col in perm_map:
        ys = wy_top - s_i * wy_step
        yd = wy_top - d_i * wy_step
        draw_arrow(ax, (j3 + 0.64, ys), (j3 + 2.44, yd), color=col, lw=1.05, style="-|>,head_length=3.6,head_width=2.1")
    ax.text(j3 + 1.54, 5.61, r"$\times\sqrt{2}$", ha="center", va="bottom", fontsize=5.7, color=PALETTE["blue"], fontweight=600)
    # Mini overlapping Hann OLA windows at bottom of J4 visual
    ola_t = np.linspace(0, 1, 40)
    for ox_s, oc in [(j3 + 0.34, PALETTE["plum"]), (j3 + 0.94, PALETTE["teal"]), (j3 + 1.54, PALETTE["blue"])]:
        ax.plot(ox_s + 1.20 * ola_t, 4.38 + 0.24 * np.sin(np.pi * ola_t) ** 2, color=oc, lw=1.0, zorder=5)
    ax.text(j3 + jw / 2, 4.26, "互补重叠相加 OLA（消块边界爆音）", ha="center", va="center", fontsize=5.5, color=PALETTE["muted"], zorder=6)

    draw_box(ax, j3 + 0.10, 1.82, jw - 0.20, 2.22, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.06)
    ax.text(j3 + jw / 2, 3.89, "接口布局与安全桥接规则", ha="center", va="center", fontsize=6.9, fontweight=600, color=PALETTE["plum"])
    ax.text(j3 + 0.18, 3.72,
            "• AmbiX (现代 LLM)：\n  ACN/SN3D " + r"$[W, Y, Z, X]$" + "\n"
            "• FuMa (传统声学库)：\n  " + r"$[W/\sqrt{2}, X, Y, Z]$" + "\n"
            "• 重排 [0, 2, 3, 1] 且 " + r"$W\times\sqrt{2}$" + "\n"
            "• 因果声码器环形历史缓冲 + OLA",
            ha="left", va="top", fontsize=6.4, color=PALETTE["ink"], linespacing=1.34)
    draw_box(ax, j3 + 0.10, 1.06, jw - 0.20, 0.64,
             r"静默事故：声源方位偏转 $90^\circ$ /" + "\n流式块边界咔嗒爆音",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=6.45, text_color=PALETTE["rust"], rounding=0.05)

    # Bottom assertion discipline banner
    draw_box(ax, 0.20, 0.18, 12.80, 0.58,
             "跨仓防静默错位工程纪律：在四处模块交界强制插入形状与值域断言（锁死 "
             + r"$F = \lfloor N_{\mathrm{fft}}/2 \rfloor + 1$"
             + "、禁止跨样本漏传 cu_seqlens、单测覆盖 " + r"$T = Q$" + " 边界！）",
             fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.4, text_color=PALETTE["ink"])

    return save_concept_png(fig, FIG_DIR / "fig140_concept_tensor_axis_bridge.png")


def make_fig141_concept_six_layer_triage_map() -> Path:
    fig, ax = setup_canvas(
        (13.2, 7.2), (0, 13.2), (0, 7.2),
        "六级全链路语音与全模态智能体排障归因拓扑树（Symptom → Root Cause → Probe → Fix）",
    )

    # Top discipline bar
    draw_box(ax, 0.20, 6.56, 12.80, 0.42,
             "排障铁律：自顶向下按物理边界逐层隔离（上游物理破损必然伪装成下游模型故障），先查 Layer 1 双声道录音，切忌盲目调大模型提示词！",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=7.65, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Column headers with subtle directional flow arrows
    cols = [
        (0.20, 2.02, "层级隔离轴"),
        (2.38, 2.34, "典型线上症状 (Symptom)"),
        (4.88, 2.74, "底层物理/数学根因 (Root Cause)"),
        (7.78, 2.54, "定量诊断探针 (Probe)"),
        (10.48, 2.52, "靶向工程修复 (Fix)"),
    ]
    for ci, (cx, cw, ctitle) in enumerate(cols):
        draw_box(ax, cx, 6.08, cw, 0.36, ctitle, fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95,
                 fontsize=7.45, text_color=PALETTE["ink"], rounding=0.05, fontweight=600)
        if ci >= 1 and ci < len(cols) - 1:
            draw_arrow(ax, (cx + cw + 0.01, 6.26), (cols[ci + 1][0] - 0.01, 6.26),
                       color=PALETTE["slate"], lw=1.15, style="-|>,head_length=4.0,head_width=2.4")

    rows = [
        ("L1", "声学与客户端\n硬件层", PALETTE["rust"], TINTS["rust"],
         "无限自我打断、齿音发闷、\n蓝牙音质骤崩、情感掉分",
         "Chromium Bug 687574 绕过 AEC；\n蓝牙 HFP " + r"$8\ \mathrm{kHz}$" + " / PSTN " + r"$3.4\ \mathrm{kHz}$" + "\n高频擦音物理截断",
         "双声道 Ch0/Ch1 查 ERLE 与\n回声功率 " + r"$P_{\mathrm{echo}} \geq \theta_{\mathrm{vad}}$" + "；\n" + r"$4\text{–}7.5\ \mathrm{kHz}$" + " 擦音能量比 " + r"$\eta_{\mathrm{fric}}$",
         "经 MediaStreamDestination 接\n<audio> 恢复 AEC；启用 WebRTC\nOpus 宽带并对 HFP 告警"),
        ("L2", "编解码与\n流式声码层", PALETTE["ochre"], TINTS["ochre"],
         "中文声调变平、块边界\n咔嗒爆音、量化金属底噪",
         "低码率 VQ 剥离 " + r"$f_0$" + "；非因果帧\n拼接断层；粗暴全 INT4 量化\n击穿波形还原层",
         "基频音分误差 " + r"$\mathrm{RMSE}_{\mathrm{cents}}$" + "；\n边界跳变 " + r"$\mathrm{Click}_{\mathrm{dB}}$" + "；\nPESQ + 声调/擦音三探针",
         "因果环形缓冲 + 互补 OLA；\nToneUnit 保声调；T-Mimi 末两层\n与线性头锁死 FP32"),
        ("L3", "主干时钟与\nKV 显存状态", PALETTE["blue"], TINTS["blue"],
         "长通话唇音渐行渐远、\n显存 OOM 或多路串音",
         "TMRoPE 2 fps 整数截断累积偏移\n" + r"$\Delta t_{\mathrm{skew}} = 20k\ \mathrm{ms}$" + "；无限流 KV\n溢出或漏传 cu_seqlens",
         "音画偏移核对 ITU-R " + r"$[-60,+40]\ \mathrm{ms}$" + "；\n监控 KV 水位与单步吞吐衰减",
         "改用精确 " + r"$40\ \mathrm{ms}$" + " 物理 PTS 网格；\n启用 4000/3500 滑动 KV +\nRoPE 后缀左移平移"),
        ("L4", "对齐与强化\n学习病理层", PALETTE["plum"], TINTS["plum"],
         "音频 CoT 越长越错、RL\n梯度归零或 MoE 训崩",
         "文本代理捷径 (STT) 稀释声学；\nGRPO 零方差 " + r"$p^G + (1-p)^G$" + "；\nMoE 路由切换 token 比率震荡",
         "声学注意力占比 " + r"$\alpha_{\mathrm{aud}}$" + "；\n组内零方差坍塌率监测；\nKL 散度 " + r"$k_3$" + " 漂移曲线",
         "MGRD 声学锚定过滤；\nGSPO 序列几何均值比率；\nDuplexPO FCDR 关键窗掩码"),
        ("L5", "全双工状态\n与异步回滚", PALETTE["teal"], TINTS["teal"],
         "打断后模型自说自话、\n过时工具张冠李戴、p95 抖",
         "快于实时 TTS 留下幻影 token\n" + r"$\rho_{\mathrm{phantom}} = 1 - \mathrm{RTF}_{\mathrm{tts}}$" + "；\n异步回调无代际围栏拦截",
         "核对 played_ms 与发送历史差；\nOTel 串联方差贡献 " + r"$s_m^{\mathrm{var}}$" + "；\n审计回调代际 " + r"$r$" + " vs " + r"$g_j$",
         "item.truncate 按已播毫秒回滚；\nTaskLedger 围栏 " + r"$(r = g_j)$" + "；\nSmart-Turn 语义 EOT 防误切"),
        ("L6", "Serving 并发\n量化与成本", PALETTE["slate"], TINTS["slate"],
         "高并发卡顿、情感掉分\n但 WER 没变、账单飙 5×",
         "HBM 带宽封顶；6-bit 词义盲点；\n改系统前缀致缓存失效触发\n" + r"$\mathcal{O}(K^2)$" + " 二次方计费暴涨",
         "帧移实时率 " + r"$\mathrm{RTF}_{\mathrm{hop}}$" + "；\nRAVDESS 情感探针；\n前缀缓存命中率与 " + r"$M^*$" + " 盈亏线",
         "vLLM-Omni 解耦 / VoxServe SM\n切分；锁定系统前缀保缓存；\n月量过 28~107 万分再自建"),
    ]

    row_h = 0.87
    gap = 0.10
    y_top = 5.08
    for idx, (ltag, lname, lec, lfc, sym, root, probe, fix) in enumerate(rows):
        ry = y_top - idx * (row_h + gap)
        # Left Layer badge with numbered circle pill
        draw_box(ax, 0.20, ry, 2.02, row_h, "", fc=lec, ec=lec, lw=0.85, rounding=0.06)
        ax.add_patch(Circle((0.52, ry + row_h / 2), 0.20, facecolor="#FFFFFF", edgecolor="none", zorder=4))
        ax.text(0.52, ry + row_h / 2, ltag, ha="center", va="center", fontsize=7.3, fontweight=600, color=lec, zorder=5)
        ax.text(1.42, ry + row_h / 2, lname, ha="center", va="center", fontsize=7.0, fontweight=600, color="#FFFFFF", linespacing=1.28, zorder=5)

        draw_box(ax, 2.38, ry, 2.34, row_h, sym, fc=lfc, ec=lec, lw=0.95, fontsize=6.65, ha="left", pad_x=0.10, rounding=0.05)
        draw_box(ax, 4.88, ry, 2.74, row_h, root, fc="#FFFFFF", ec=lec, lw=0.95, fontsize=6.6, ha="left", pad_x=0.10, rounding=0.05)
        draw_box(ax, 7.78, ry, 2.54, row_h, probe, fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.9, fontsize=6.6, ha="left", pad_x=0.10, rounding=0.05)
        draw_box(ax, 10.48, ry, 2.52, row_h, fix, fc=TINTS["teal"] if lec != PALETTE["teal"] else "#FFFFFF",
                 ec=PALETTE["teal"], lw=0.95, fontsize=6.6, ha="left", pad_x=0.10, rounding=0.05)

        # Downward cascade isolation arrow between Layer badges
        if idx < len(rows) - 1:
            draw_arrow(ax, (1.21, ry - 0.01), (1.21, ry - gap + 0.01),
                       color=PALETTE["slate"], lw=1.3, style="-|>,head_length=4.0,head_width=2.6")

    return save_concept_png(fig, FIG_DIR / "fig141_concept_six_layer_triage_map.png")


def make_fig142_concept_gate3_math_unification() -> Path:
    fig, ax = setup_canvas(
        (13.4, 7.6), (0, 13.4), (0, 7.6),
        "关卡 3（附录 C §21.1–§21.6）高阶数学工具箱与第 11～18 章工程主干双向桥接图",
    )

    # Column headers
    draw_box(ax, 0.20, 6.88, 4.52, 0.42, "附录 C 关卡 3 高阶数学推导（§21.1–§21.6）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 5.04, 6.88, 3.68, 0.42, "核心闭式定理与不变量桥",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 9.04, 6.88, 4.16, 0.42, "支撑全书工程章节与前沿专题（第 11～18 章）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    bridges = [
        ("§21.1 音频 RL、偏好与可微 token",
         "策略梯度最优基线 · DPO Gibbs 消配分\nSimPO · Schulman " + r"$k_3$" + " KL · GRPO / GSPO\n直通 Gumbel-Softmax DiffRO 偏差-方差",
         r"$k_3 = r - 1 - \ln r,\ \ \bar{r}_{\mathrm{GSPO}} = \left(\prod_t\, r_t\right)^{1/|y|}$",
         r"序列比率稳定 MoE · 梯度直穿 $25\ \mathrm{Hz}$ token",
         "第 11 章（预训练、数据与音频 RL 主场）\n+ 第 5 章热词/同传 GRPO · 第 8 章偏好对齐",
         PALETTE["rust"], TINTS["rust"]),
        ("§21.2 吸收态离散扩散 CTMC",
         "幂等转移生成元 " + r"$\mathbf{Q}_{\mathrm{abs}}$" + " 矩阵指数\n连续时间加权掩码交叉熵紧致 ELBO\nVRPO 对偶蒙特卡洛方差缩减定理",
         r"$e^{\Lambda(\tau)\mathbf{Q}_{\mathrm{abs}}},\ \ \mathcal{L}_{\mathrm{ELBO}} = \int w_\tau\,\mathcal{L}_{\mathrm{mask}}\,\mathrm{d}\tau$",
         "连续时间变分紧界 · VRPO 对偶降方差",
         "第 15 章（无 Tokenizer 连续与离散扩散 LM）\n支撑 DIFFA-2、LLaDA-TTS 与块扩散 KV",
         PALETTE["plum"], TINTS["plum"]),
        ("§21.3 InfoNCE 互信息与无偏 " + r"$\mathrm{FAD}_\infty$",
         "相关高斯下 InfoNCE 互信息解析下界\n秩亏 PSD 安全 Bures-Wasserstein 距离\n" + r"$1/n$" + " 样本外推无偏渐近估计 " + r"$\mathrm{FAD}_\infty$",
         r"$I(A;T) \geq \ln K - \mathcal{L}_{\mathrm{InfoNCE}},\ \ \mathrm{FAD}_\infty$",
         r"互信息下界 · $1/n$ 外推消除小样本正偏",
         "第 13 章（评测红线与客观指标内核）\n+ 第 7 章 CLAP 对比 · 第 8 章音效分布评测",
         PALETTE["blue"], TINTS["blue"]),
        (r"§21.4 FOA 球谐函数与 $\mathrm{SO}(3)$ 群",
         "AmbiX ACN/SN3D 四通道声压-质点振速\n有功声强矢量 " + r"$\vec{I}_a$" + " 与声场扩散度 " + r"$\psi$" + "\n块对角 Wigner-" + r"$D$" + "（" + r"$1\oplus 3$" + "）旋转等变",
         r"$\vec{I}_a = \mathrm{Re}\{W^*\vec{v}\},\ \ \mathbf{b}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}$",
         r"$\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \mathrm{diag}(1,\mathbf{D}^{(1)}(\mathbf{R}))$ · $4\times 4$ 正交等变",
         "第 14 章（空间音频与阵列前端衔接）\n直连姊妹书《麦克风阵列信号处理》",
         PALETTE["teal"], TINTS["teal"]),
        ("§21.5 排队论尾延迟与轮次 CTMC",
         "G/G/1 Kingman 近似与 Lindley 递归\nKolmogorov 前向守恒与半群律\n竞争风险（回馈词 vs 打断）风险率",
         r"$W_q \approx \frac{\rho}{1-\rho}\frac{c_a^2+c_s^2}{2}\mathbb{E}[S],\ \ \dot{\mathbf{p}}=\mathbf{p}\mathbf{Q}$",
         "方差-利用率长尾律 · 连续时间轮次风险率",
         "第 12 章（Serving 并发 SLO 延迟界）\n+ 第 9–10 章全双工轮次竞争与排障归因",
         PALETTE["ochre"], TINTS["ochre"]),
        ("§21.6 二阶海森量化与 KKT 分配",
         "二阶泰勒海森迹量化损失上界\n激活峰度 " + r"$\kappa$" + " 放大离群值截断误差\n闭式 KKT 异构最优比特分配公式",
         r"$\Delta\mathcal{L} \approx \frac{1}{2}\mathrm{tr}(\mathbf{H})\,\sigma_q^2,\ \ \kappa \mapsto b_i^*$",
         "高敏感层高比特保护 · 灵敏度解析定量",
         "第 12 章（三子系统异构量化与 T-Mimi）\n+ 第 16 / 18 章对抗与声调鲁棒性误差上界",
         PALETTE["slate"], TINTS["slate"]),
    ]

    rh = 0.88
    rgap = 0.11
    y0 = 5.84
    for idx, (shead, sbody, eq_str, mid_desc, tgt, ec, fc) in enumerate(bridges):
        ry = y0 - idx * (rh + rgap)
        # Left card
        draw_box(ax, 0.20, ry, 4.52, rh, "", fc=fc, ec=ec, lw=1.1, rounding=0.07)
        ax.text(0.34, ry + rh - 0.16, shead, ha="left", va="center", fontsize=7.55, fontweight=600, color=ec, zorder=5)
        ax.text(0.34, ry + rh - 0.34, sbody, ha="left", va="top", fontsize=6.6, color=PALETTE["ink"], linespacing=1.30, zorder=5)

        # Middle closed-form theorem pill with crisp equation + caption
        draw_box(ax, 5.04, ry + 0.04, 3.68, rh - 0.08, "", fc="#FFFFFF", ec=ec, lw=1.15, rounding=0.07)
        ax.text(6.88, ry + rh * 0.62, eq_str, ha="center", va="center", fontsize=7.35, color=ec, zorder=5)
        ax.text(6.88, ry + rh * 0.22, mid_desc, ha="center", va="center", fontsize=6.35, color=PALETTE["muted"], zorder=5)

        # Right target chapters card
        draw_box(ax, 9.04, ry, 4.16, rh, tgt, fc=PALETTE["bg"], ec=ec, lw=1.05, fontsize=6.95, ha="left", pad_x=0.14, rounding=0.07)

        # Bidirectional/forward bridge arrows
        draw_arrow(ax, (4.76, ry + rh / 2), (5.01, ry + rh / 2), color=ec, lw=1.4)
        draw_arrow(ax, (8.75, ry + rh / 2), (9.01, ry + rh / 2), color=ec, lw=1.4)

    # Bottom 3-Gate Closure & NumPy Verification Banner
    draw_box(ax, 0.20, 0.16, 13.00, 0.58,
             "零跳步可验证闭环：关卡 1A/1B（第 0 章上中） →  关卡 2a/2b（第 0 章下） →  关卡 3（附录 C §21.1–§21.6），"
             "全部六节推导均由零 GPU 纯 NumPy 脚本 verify_gate3.py 独立数值实证！",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.35, text_color=PALETTE["teal"], fontweight=600, rounding=0.07)

    return save_concept_png(fig, FIG_DIR / "fig142_concept_gate3_math_unification.png")


GENERATORS = [
    make_fig130_concept_array_to_omni_bridge,
    make_fig131_concept_foa_so3_sing_sensing,
    make_fig132_concept_continuous_lm_calm_vibevoice,
    make_fig133_concept_discrete_diffusion_diffa,
    make_fig134_concept_audio_attack_defense_stack,
    make_fig135_concept_latent_watermark_compliance,
    make_fig136_concept_avatar_multiclock_sync,
    make_fig137_concept_voice_gui_audiovla,
    make_fig138_concept_four_domain_shift_axes,
    make_fig139_concept_neuro_sparc_bioacoustics,
    make_fig140_concept_tensor_axis_bridge,
    make_fig141_concept_six_layer_triage_map,
    make_fig142_concept_gate3_math_unification,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total concept Part-4 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
