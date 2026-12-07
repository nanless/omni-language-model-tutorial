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
# Chapter 14 Concept Diagrams: fig130 .. fig131
# ---------------------------------------------------------------------------

def make_fig130_concept_array_to_omni_bridge() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "姊妹书系统衔接：麦克风阵列物理前端 (AEC/WPE/MVDR) → 伪影控制/生成式增强 → 全模态大模型",
    )

    # Zone 1 (Left): Physical Array Signal Processing (Sister Book Domain)
    draw_box(ax, 0.18, 1.38, 4.10, 4.26, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.32, 5.14, 3.82, 0.38, "物理域：麦克风阵列线性前端（姊妹书主场）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)
    ax.text(2.23, 4.92, "严格采样同步 · 相位相干多通道 PCM / 复数 STFT", ha="center", fontsize=7.1, color=PALETTE["blue"])

    draw_box(ax, 0.38, 4.14, 3.70, 0.62, "M 通道麦克风阵列采集 + 硬件同源时钟\n远场直达声 + 早期反射 + 晚混响 + 扬声器回声",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.1)
    draw_box(ax, 0.38, 3.24, 3.70, 0.62, "1. 线性回声消除 AEC + 2. WPE 线性去混响\n保留目标语音相位结构，消除回声与长拖尾",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.1)
    draw_box(ax, 0.38, 2.34, 3.70, 0.62, "3. MVDR / LCMV 无失真波束成形\n约束 w^H d = 1：空间零点抑制干扰，零非线性失真",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.1)
    draw_box(ax, 0.38, 1.52, 3.70, 0.50, "输出：低伪影线性增强谱 y_lin + 原始观测 y_obs",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.05)

    draw_arrow(ax, (2.23, 4.10), (2.23, 3.90), color=PALETTE["blue"], lw=1.2)
    draw_arrow(ax, (2.23, 3.20), (2.23, 3.00), color=PALETTE["blue"], lw=1.2)
    draw_arrow(ax, (2.23, 2.30), (2.23, 2.06), color=PALETTE["teal"], lw=1.2)

    # Zone 2 (Middle): Artifact-Control & Generative SE Bridge
    draw_box(ax, 4.62, 1.38, 4.24, 4.26, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.3, rounding=0.10)
    draw_box(ax, 4.76, 5.14, 3.96, 0.38, "衔接层：非线性伪影抑制与生成式增强桥",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 4.80, 4.18, 3.88, 0.78,
             "Iwamoto OPD 实证警示（非线性增强悖论）：\n"
             "传统激进单通道神经掩码引入的「处理伪影」\n"
             "往往比未滤除的平稳残余噪声更致命地拉高 ASR WER！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=7.05)

    # Path A: Observation Adding
    draw_box(ax, 4.80, 2.92, 3.88, 1.04,
             "桥接路径 A：观测回混 Observation Adding (OA)\n"
             "y_oa = (1 - α) · y_enh + α · y_obs\n"
             "以少量原声换取非线性谐波失真大幅回落，\n"
             "兼顾人类听感自然度与后端识别鲁棒性",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.05)

    # Path B: Generative SE
    draw_box(ax, 4.80, 1.54, 3.88, 1.18,
             "桥接路径 B：生成式语音增强 (Generative SE)\n"
             "• SELM (2312.09747) / LLaSE-G1 (2503.00493)\n"
             "• UniSE (2510.20441, WavLM+BiCodec+RL)\n"
             "• Miipher-2 (2505.04457, 百万小时鲁棒修复)\n"
             "在离散语义/连续潜空间直接重合成洁净语音",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=6.95)

    # Zone 3 (Right): Neural Codec & Omni LM Domain
    draw_box(ax, 9.20, 1.38, 3.42, 4.26, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 9.34, 5.14, 3.14, 0.38, "全模态大模型域（本书第 3~13 章）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 9.38, 4.00, 3.06, 0.92, "神经听觉编码 / 离散分词\n• 连续编码：Whisper / AuT\n• 离散编解码：Mimi / Qwen-12Hz\n  (帧率压缩至 6.25~12.5 Hz)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.15)
    draw_box(ax, 9.38, 2.76, 3.06, 0.96, "全模态语言模型主干\n• ASR / 说话人日志 / 情感推理\n• Thinker–Talker 全双工交互\n• 联合视听与空间语义理解",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.15)
    draw_box(ax, 9.38, 1.54, 3.06, 0.94, "后端反哺前端闭环\n• 说话人线索引导目标提取\n• 语义先验修复强混响丢字",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.1)

    draw_arrow(ax, (10.91, 3.96), (10.91, 3.76), color=PALETTE["teal"], lw=1.2)
    draw_arrow(ax, (10.91, 2.72), (10.91, 2.52), color=PALETTE["blue"], lw=1.2)

    # Bridges between zones
    draw_arrow(ax, (4.32, 3.44), (4.58, 3.44), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (4.32, 2.12), (4.58, 2.12), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (8.90, 3.44), (9.16, 3.44), color=PALETTE["ink"], lw=1.6)
    draw_arrow(ax, (8.90, 2.12), (9.16, 2.12), color=PALETTE["ink"], lw=1.6)

    # Bottom Engineering Special Case Banner: Hearing Aid <5 ms comb-filter wall
    draw_box(ax, 0.18, 0.20, 12.44, 0.96,
             "极端物理延迟硬约束——助听器 < 5 ms 梳状滤波墙与 Semantic Hearing：\n"
             "• 开放式耳道直达声与放大声若相差 > 5~10 ms 会叠加出剧烈梳状滤波金属失真，彻底排除 80 ms 级自回归 Codec 编解码器；\n"
             "• 唯有亚 5 ms 因果轻量波束/分离前端（如 Semantic Hearing 目标声学类别门控）可驻留耳内 DSP，高阶语义对话则异步旁路至手机/云端。",
             fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.05, fontsize=7.25, ha="left", pad_x=0.14)

    return save_concept_png(fig, FIG_DIR / "fig130_concept_array_to_omni_bridge.png")


def make_fig131_concept_foa_so3_sing_sensing() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "FOA 一阶全景声 SO(3) 球谐旋转等变 vs. SING 单麦物理微结构频谱凹口空间传感",
    )

    # Left Panel (a): FOA 4-channel Spherical Harmonics & SO(3) Equivariance
    draw_box(ax, 0.18, 0.24, 6.26, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.10, 5.94, 0.38, "(a) FOA 一阶全景声 (AmbiX ACN/SN3D) 与 SO(3) 线性无损旋转",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    # Draw 4 spherical harmonic polar patterns cleanly in top strip of left panel
    # W (omni circle), Y (left-right dipole), Z (up-down dipole), X (front-back dipole)
    lobe_y = 4.24
    # W
    ax.add_patch(Circle((1.10, lobe_y), 0.34, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.2, zorder=4))
    ax.text(1.10, lobe_y, "+", ha="center", va="center", fontsize=8.5, color=PALETTE["blue"], zorder=5)
    ax.text(1.10, 3.72, "W (全向声压)\nACN 0", ha="center", va="top", fontsize=7.0, color=PALETTE["ink"])

    # Y (horizontal figure-8)
    ax.add_patch(Ellipse((2.32, lobe_y), 0.44, 0.28, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=4))
    ax.add_patch(Ellipse((2.76, lobe_y), 0.44, 0.28, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.1, zorder=4))
    ax.text(2.32, lobe_y, "+", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], zorder=5)
    ax.text(2.76, lobe_y, "-", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=5)
    ax.text(2.54, 3.72, "Y (左右偶极)\nACN 1", ha="center", va="top", fontsize=7.0, color=PALETTE["ink"])

    # Z (vertical figure-8)
    ax.add_patch(Ellipse((3.98, lobe_y + 0.19), 0.26, 0.38, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=4))
    ax.add_patch(Ellipse((3.98, lobe_y - 0.19), 0.26, 0.38, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.1, zorder=4))
    ax.text(3.98, lobe_y + 0.19, "+", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=5)
    ax.text(3.98, lobe_y - 0.19, "-", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=5)
    ax.text(3.98, 3.72, "Z (上下偶极)\nACN 2", ha="center", va="top", fontsize=7.0, color=PALETTE["ink"])

    # X (angled front-back dipole)
    ax.add_patch(Ellipse((5.28, lobe_y - 0.12), 0.38, 0.24, angle=35, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=4))
    ax.add_patch(Ellipse((5.64, lobe_y + 0.12), 0.38, 0.24, angle=35, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.1, zorder=4))
    ax.text(5.28, lobe_y - 0.12, "+", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=5)
    ax.text(5.64, lobe_y + 0.12, "-", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=5)
    ax.text(5.46, 3.72, "X (前后偶极)\nACN 3", ha="center", va="top", fontsize=7.0, color=PALETTE["ink"])

    # Physics equations & SO(3) Wigner-D rotation pipeline
    draw_box(ax, 0.38, 2.26, 2.78, 1.04,
             "物理特征：有功声强与扩散度\n"
             r"$\vec{I}_a(f,t) = \mathrm{Re}\{W^* \vec{v}\}$" + "\n"
             r"直达方向 DOA 与扩散度 $\psi \in [0,1]$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.15)
    draw_box(ax, 3.44, 2.26, 2.82, 1.04,
             r"头部转动 $\mathbf{R}\in\mathrm{SO}(3)$ 旋转等变" + "\n"
             r"$\mathbf{b}' = \mathbf{D}^{(1)}(\mathbf{R})\,\mathbf{b}$" + "（4×4 正交阵）\n零重录/零失真校准 3D 声场",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.15)
    draw_arrow(ax, (3.20, 2.78), (3.40, 2.78), color=PALETTE["ink"], lw=1.3)

    draw_box(ax, 0.38, 0.44, 5.88, 1.56,
             "空间音频语言模型接入（Spatial-AST / BAT / Spatial-Omni）：\n"
             "• 4 通道 AmbiX [W, Y, Z, X] 完整编码方位角 θ、俯仰角 φ 与声场混响扩散度\n"
             "• 通过正交 Wigner-D 旋转矩阵可做 3D 物理级数据增强，彻底解耦声源方向与语料内容\n"
             "• 跨仓提醒：严防与旧标准 FuMa [W/√2, X, Y, Z] 混用（否则方位偏转 90° 且俯仰反转）",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.15, ha="left", pad_x=0.11)

    # Right Panel (b): SING Single Monaural Mic + Physical Microstructure
    draw_box(ax, 6.66, 0.24, 5.96, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.82, 5.10, 5.64, 0.38, "(b) SING（arXiv:2504.08907）：单支单声道麦克风物理微结构传感",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    # Left sub-diagram: Single Mic with asymmetric micro-cavity shell
    draw_box(ax, 6.84, 3.16, 2.50, 1.76, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, rounding=0.08)
    ax.text(8.09, 4.74, "单麦 + 亚厘米物理微腔外壳", ha="center", fontsize=7.3, color=PALETTE["rust"])
    # Draw stylized outer asymmetric shell and single mic capsule inside
    shell = Polygon([(7.45, 3.60), (8.65, 3.55), (8.82, 4.10), (8.35, 4.46), (7.60, 4.32)],
                    closed=True, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.2, zorder=4)
    ax.add_patch(shell)
    ax.add_patch(Circle((8.06, 3.96), 0.16, facecolor=PALETTE["rust"], edgecolor="#FFFFFF", lw=1.0, zorder=5))
    ax.text(8.06, 3.96, "Mic", ha="center", va="center", fontsize=6.2, color="#FFFFFF", zorder=6)
    # Incoming directional wave arrows
    draw_arrow(ax, (6.96, 4.38), (7.48, 4.14), color=PALETTE["blue"], lw=1.2)
    ax.text(7.02, 4.48, "θ1", fontsize=6.9, color=PALETTE["blue"])
    draw_arrow(ax, (9.16, 4.30), (8.72, 4.08), color=PALETTE["teal"], lw=1.2)
    ax.text(9.02, 4.42, "θ2", fontsize=6.9, color=PALETTE["teal"])
    ax.text(8.09, 3.32, "仅 1 路 ADC · 非多麦阵列！", ha="center", fontsize=7.0, color=PALETTE["rust"])

    # Right sub-diagram: Direction-dependent spectral notch curve H(theta, f)
    draw_box(ax, 9.52, 3.16, 2.94, 1.76, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, rounding=0.08)
    ax.text(10.99, 4.74, "方向相关频谱凹口指纹 H(θ, f)", ha="center", fontsize=7.3, color=PALETTE["plum"])
    fx = np.linspace(9.72, 12.28, 120)
    t_norm = (fx - 9.72) / (12.28 - 9.72)
    y_th1 = 4.28 - 0.58 * np.exp(-((t_norm - 0.32) / 0.065) ** 2) - 0.35 * np.exp(-((t_norm - 0.78) / 0.07) ** 2)
    y_th2 = 4.02 - 0.52 * np.exp(-((t_norm - 0.56) / 0.065) ** 2) - 0.25 * np.exp(-((t_norm - 0.20) / 0.06) ** 2)
    ax.plot(fx, y_th1, color=PALETTE["blue"], lw=1.35, zorder=5)
    ax.plot(fx, y_th2, color=PALETTE["teal"], lw=1.35, ls="--", zorder=5)
    ax.text(10.22, 3.58, "θ1 凹口", fontsize=6.6, color=PALETTE["blue"])
    ax.text(11.30, 3.48, "θ2 凹口", fontsize=6.6, color=PALETTE["teal"])
    ax.text(10.99, 3.24, "频率 f (方向折叠进频谱)", ha="center", fontsize=6.7, color=PALETTE["muted"])

    draw_arrow(ax, (9.36, 4.04), (9.50, 4.04), color=PALETTE["ink"], lw=1.2)

    # Downstream Omni LM joint decoding box
    draw_box(ax, 6.84, 1.96, 5.62, 0.96,
             "单通道高频谱输入 → 全模态大模型联合解码器\n"
             "同时输出：[语音语义转写 / 声学事件] + [3D 声源方位角与俯仰角 (θ, φ)]\n"
             "物理直觉：模仿人类外耳廓 (HRTF) 用高频谐振凹口编码三维方位",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=7.15)
    draw_arrow(ax, (10.99, 3.12), (10.99, 2.96), color=PALETTE["plum"], lw=1.3)

    draw_box(ax, 6.84, 0.44, 5.62, 1.32,
             "FOA 与 SING 适用边界对比：\n"
             "• FOA (4 麦球谐阵列)：物理严密、抗强混响且具 SO(3) 严格旋转等变性，适合\n"
             "  会议室拾音、VR/AR 头显与机器人多麦听觉；\n"
             "• SING (单麦物理微腔)：极致低功耗/小体积（耳机、智能眼镜、可穿戴胸针），\n"
             "  零额外麦克风与 ADC 功耗，但依赖高频能量且需校准个体外壳传递函数。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05, ha="left", pad_x=0.11)

    return save_concept_png(fig, FIG_DIR / "fig131_concept_foa_so3_sing_sensing.png")


# ---------------------------------------------------------------------------
# Chapter 15 Concept Diagrams: fig132 .. fig133
# ---------------------------------------------------------------------------

def make_fig132_concept_continuous_lm_calm_vibevoice() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.1), (0, 12.8), (0, 6.1),
        "范式 F 无分词器连续潜空间两大旗舰架构对照：Kyutai CALM / Pocket-TTS vs. VibeVoice",
    )

    # Left Panel (a): Kyutai CALM / Pocket-TTS (matches Ch15 L140 left-right wording!)
    draw_box(ax, 0.18, 1.54, 6.12, 4.30, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.34, 5.80, 0.38, "(a) Kyutai CALM / Pocket-TTS：连续 Mimi-VAE + LSD 单步流头",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    # Pipeline chain inside CALM
    draw_box(ax, 0.40, 4.22, 1.68, 0.90, "24 kHz 连续波形\n→ 连续 Mimi-VAE\n12.5 Hz 连续潜向量\n(彻底移除 RVQ！)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.95)
    draw_box(ax, 2.38, 4.22, 1.72, 0.90, "自回归连续 LM\n接收连续潜态 z_t\n与文本条件，输出\n隐藏表征 h_t",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=6.95)
    draw_box(ax, 4.40, 4.22, 1.70, 0.90, "LSD 单步流映射头\nLagrangian Self-\nDistillation (NFE=1)\n预测连续 z_{t+1}",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=6.95)
    draw_arrow(ax, (2.11, 4.67), (2.34, 4.67), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (4.13, 4.67), (4.36, 4.67), color=PALETTE["rust"], lw=1.3)

    # Streaming Mimi Decoder & AR loop
    draw_box(ax, 0.40, 3.04, 5.70, 0.84,
             "因果流式连续 Mimi 解码器 → 24 kHz 实时高保真波形输出\n"
             "• 消除离散量化误差上限 + 消除传统多步扩散 (NFE=10~32) 的步进延迟墙\n"
             "• 一致性自蒸馏 (LSD, arXiv:2505.18825) 实现单步生成与极速端侧流式发声",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.15)
    draw_arrow(ax, (5.25, 4.18), (5.25, 3.92), color=PALETTE["teal"], lw=1.3)

    draw_box(ax, 0.40, 1.72, 5.70, 1.12,
             "为什么放弃交叉熵改用连续分布头？\n"
             "• 连续语音潜向量服从多峰分布，直接回归 MSE 均方误差会产出模糊均值嗡嗡声；\n"
             "• CALM 在每个自回归步上接入轻量流匹配生成头，再用 LSD 蒸馏压成 NFE = 1 步！",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.1, ha="left", pad_x=0.11)

    # Right Panel (b): Microsoft VibeVoice (matches Ch15 L140 right side!)
    draw_box(ax, 6.50, 1.54, 6.12, 4.30, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.66, 5.34, 5.80, 0.38, "(b) Microsoft VibeVoice：7.5 Hz 双路连续编码 + 4 层 Next-Token Diffusion",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    # Dual 7.5 Hz continuous encoders
    draw_box(ax, 6.72, 4.54, 1.80, 0.62, "连续语义编码器\n7.5 Hz 超低帧率", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.0)
    draw_box(ax, 6.72, 3.80, 1.80, 0.62, "连续声学 σ-VAE\n7.5 Hz 控方差防塌缩", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.0)
    draw_box(ax, 8.82, 3.88, 1.66, 1.20, "Qwen2.5 骨干\n融合双路潜态 +\n多说话人脚本\n支持 90 分钟长程！", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.0)
    draw_box(ax, 10.76, 3.88, 1.68, 1.20, "4 层轻量\nNext-Token\nDiffusion 头\n建模多峰声学 z_t", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=7.0)

    draw_arrow(ax, (8.55, 4.85), (8.78, 4.64), color=PALETTE["blue"], lw=1.2)
    draw_arrow(ax, (8.55, 4.11), (8.78, 4.32), color=PALETTE["ochre"], lw=1.2)
    draw_arrow(ax, (10.51, 4.48), (10.72, 4.48), color=PALETTE["plum"], lw=1.35)

    draw_box(ax, 6.72, 2.86, 5.72, 0.78,
             "超低帧率长程优势：7.5 Hz 令 90 分钟播客仅约 40,500 语音帧！\n"
             "单主干即可在上下文窗口内连贯生成 4 人自然轮次插话、笑声与长程音色一致播客",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.15)

    draw_box(ax, 6.72, 1.72, 5.72, 0.96,
             "σ-VAE 关键防塌缩设计：\n"
             "固定潜空间噪声标准差先验 σ，避免自回归扩散头因 VAE 方差漂移导致长程累积失真；\n"
             "每步扩散头仅 4 层 MLP/DiT，计算量远低于主干注意力。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.1, ha="left", pad_x=0.11)

    # Bottom Strip: Unified Paradigm F Continuous Latent LM Taxonomy (MELLE / CALM / VibeVoice / VoxCPM2)
    draw_box(ax, 0.18, 0.20, 12.44, 1.16, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.15, rounding=0.09)
    ax.text(6.40, 1.18, "范式 F 无分词器连续潜空间语言模型完整谱系速览", ha="center", fontsize=8.3, color=PALETTE["plum"])
    fam = [
        (0.36, "MELLE (变分梅尔连续 LM)\n连续梅尔谱 + 高斯采样 + 谱流损失\n验证无离散词表同样可流畅自回归", TINTS["slate"], PALETTE["slate"]),
        (3.44, "CALM / Pocket-TTS (Kyutai)\n12.5 Hz 连续 Mimi-VAE + LSD 单步\n主打极低流式首包与端侧实时", TINTS["blue"], PALETTE["blue"]),
        (6.52, "VibeVoice (Microsoft)\n7.5 Hz 双路 σ-VAE + 4层逐词元扩散\n主打 90 分钟超长多角色播客生成", TINTS["teal"], PALETTE["teal"]),
        (9.60, "VoxCPM2 (48 kHz 广电级)\n16 kHz→48 kHz 非对称 AudioVAE\n+ LocDiT 局域扩散，中文 SIM-o 0.795", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for fx, ftxt, ffc, fec in fam:
        draw_box(ax, fx, 0.30, 2.86, 0.74, ftxt, fc=ffc, ec=fec, lw=0.95, fontsize=6.85)

    return save_concept_png(fig, FIG_DIR / "fig132_concept_continuous_lm_calm_vibevoice.png")


def make_fig133_concept_discrete_diffusion_diffa() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.4), (0, 12.8), (0, 6.4),
        "吸收掩码离散扩散音频与全模态架构：DIFFA-2 + VRPO、LLaDA-TTS 原位填空与块扩散 KV 缓存",
    )

    # Top Band (matches Ch15 L301 "上层为 DIFFA-2"): DIFFA-2 + Absorbing Mask CTMC + VRPO
    draw_box(ax, 0.18, 4.30, 12.44, 1.88, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.32, 5.74, 12.16, 0.34, "上层：DIFFA-2 (arXiv:2601.23161) 双语义-声学适配器 + 双向 dLLM 并行解蔽与 VRPO 偏好闭环",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 0.36, 4.50, 2.38, 1.08,
             "双路音频感知适配器\n• 语义分支 (Whisper/SSL)\n• 声学分支 (通用声学编码)\n拼接注入多模态提示 p_0",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=6.95)
    draw_box(ax, 3.06, 4.50, 3.10, 1.08,
             "吸收态离散扩散 (CTMC Q_abs)\n全掩码 [M][M][M][M] → 置信度并行解蔽\n条件连续时间负 ELBO = 加权掩码交叉熵\n(任意顺序并行生成，突破自回归从左到右)",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=6.95)
    draw_box(ax, 6.48, 4.50, 2.74, 1.08,
             "双向 LLaDA 理解/生成主干\n全注意力同时观察提示与已解蔽词元\n支持语音理解、推理与全模态回答",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.95)
    draw_box(ax, 9.54, 4.50, 2.90, 1.08,
             "VRPO 方差缩减偏好优化\n离散扩散无精确 AR 似然 → 用对偶\n蒙特卡洛估计 ELBO 差值做偏好对齐\n显著压低梯度方差，稳步提升听感",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=6.9)

    draw_arrow(ax, (2.77, 5.04), (3.02, 5.04), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (6.19, 5.04), (6.44, 5.04), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (9.25, 5.04), (9.50, 5.04), color=PALETTE["rust"], lw=1.25)
    draw_arrow(ax, (10.99, 4.46), (7.85, 4.46), color=PALETTE["rust"], lw=1.1, ls="--", rad=-0.08)

    # Middle Band (matches Ch15 L301 "中层为 LLaDA-TTS"): Infilling
    draw_box(ax, 0.18, 2.42, 12.44, 1.68, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.32, 3.66, 12.16, 0.34, "中层：LLaDA-TTS / Omni-Diffusion 冻结上下文原位填空编辑（Infilling）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 0.42, 2.66, 2.85, 0.78, "冻结左侧上下文 (Prefix)\n“明天上午的会议改为……”\n(保持原声学词元不动)",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.0, fontsize=7.0)
    draw_box(ax, 3.55, 2.66, 3.30, 0.78, "目标编辑掩码区间 [M][M][M][M]\n改为“下午三点” → 双向注意力同时\n承接左右音色、语速与停顿韵律！",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, ls="--", fontsize=7.0)
    draw_box(ax, 7.13, 2.66, 2.85, 0.78, "冻结右侧上下文 (Suffix)\n“……在三号会议室举行。”\n(自回归模型无法天然看见右侧)",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.0, fontsize=7.0)
    draw_box(ax, 10.22, 2.66, 2.22, 0.78, "原位无缝拼接输出\n零边界断层/变调\n支持零样本语音改字",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.0)

    draw_arrow(ax, (3.30, 3.05), (3.52, 3.05), color=PALETTE["ochre"], lw=1.3)
    draw_arrow(ax, (7.10, 3.05), (6.88, 3.05), color=PALETTE["ochre"], lw=1.3)
    draw_arrow(ax, (10.01, 3.05), (10.19, 3.05), color=PALETTE["teal"], lw=1.3)

    # Bottom Band (matches Ch15 L301 "下层则展示块扩散"): Block Diffusion Causal KV Cache Topology
    draw_box(ax, 0.18, 0.20, 12.44, 2.04, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.32, 1.80, 12.16, 0.34, "下层：块扩散（Block Diffusion）——块间因果 KV 缓存 + 块内双向并行解蔽（打通流式瓶颈）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    # Mini 3x3 Block Attention Matrix on left of bottom band
    bx0, by0 = 0.72, 0.34
    cell = 0.41
    labels_b = ["B1", "B2", "B3"]
    for r in range(3):
        ax.text(bx0 - 0.14, by0 + (2 - r) * cell + cell / 2, f"Q:{labels_b[r]}", ha="right", va="center", fontsize=6.9)
        ax.text(bx0 + r * cell + cell / 2, by0 + 3 * cell + 0.06, f"K:{labels_b[r]}", ha="center", va="bottom", fontsize=6.9)
        for c in range(3):
            if c < r:
                fc, ec, sym, tc = TINTS["blue"], PALETTE["blue"], "KV复用", PALETTE["blue"]
            elif c == r:
                fc, ec, sym, tc = TINTS["plum"], PALETTE["plum"], "双向", PALETTE["plum"]
            else:
                fc, ec, sym, tc = "#EAE6DD", "#BDB6A8", "-∞", PALETTE["muted"]
            ax.add_patch(Rectangle((bx0 + c * cell, by0 + (2 - r) * cell), cell * 0.92, cell * 0.92,
                                   facecolor=fc, edgecolor=ec, lw=0.85, zorder=4))
            ax.text(bx0 + c * cell + cell * 0.46, by0 + (2 - r) * cell + cell * 0.46, sym,
                    ha="center", va="center", fontsize=6.1, color=tc, zorder=5)

    # Streaming block sequence on right of bottom band
    draw_box(ax, 2.40, 0.44, 2.58, 1.18,
             "块 1（已完成解蔽）\n[t1 t2 t3 t4]\n锁定写入因果 KV Cache\n立刻送声码器流式播放",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.95)
    draw_box(ax, 5.34, 0.44, 2.86, 1.18,
             "块 2（当前并行去噪中）\n[t5 [M] t7 [M]]\n块内全双向注意力并行解蔽\n同时读取块 1 KV 缓存",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=6.95)
    draw_box(ax, 8.56, 0.44, 3.86, 1.18,
             "块扩散为何成为离散扩散流式化必由之路？\n"
             "• 兼得自回归「定长流式输出 + KV 复用」与\n"
             "  扩散模型「块内多词元并行 + 局部修改」\n"
             "• 将首包延迟从全句长度压降至单块时长",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=6.95, ha="left", pad_x=0.10)

    draw_arrow(ax, (5.01, 1.03), (5.30, 1.03), color=PALETTE["blue"], lw=1.4)
    draw_arrow(ax, (8.24, 1.03), (8.52, 1.03), color=PALETTE["plum"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig133_concept_discrete_diffusion_diffa.png")


# ---------------------------------------------------------------------------
# Chapter 16 Concept Diagrams: fig134 .. fig135
# ---------------------------------------------------------------------------

def make_fig134_concept_audio_attack_defense_stack() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "音频与全模态模型攻击面与纵深防御技术栈（越狱、对抗扰动、局部伪造定位与神经指纹）",
    )

    # Left Column: 4 Major Audio Attack Surfaces
    draw_box(ax, 0.18, 0.24, 5.45, 5.66, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.40, 5.13, 0.38, "威胁侧：音频与全模态四大核心攻击面",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    attacks = [
        (4.14, "1. 叙事角色扮演音频越狱 (VoiceJailbreak)",
         "• 借虚构语境与副语言绕过文本安全对齐\n"
         "• 实证：GPT-4o 越狱成功率由 3.3% 飙升至 77.8%\n"
         "• 权威基准：JALMBench / AJailBench / Omni-SafetyBench",
         TINTS["rust"], PALETTE["rust"]),
        (2.88, "2. 梯度声学扰动与并发环境音注入",
         "• AdvWave 不可察觉心理声学对抗噪声劫持语义\n"
         "• 背景并发语音/环境声跨模态指令注入\n"
         "• 绕过纯文本关键词过滤，直接操纵音频编码特征",
         TINTS["ochre"], PALETTE["ochre"]),
        (1.62, "3. 整句与局部拼接深度伪造 (Partial Spoof)",
         "• 零样本克隆整段语音（ASVspoof 5 / CodecFake+ 31 编解码）\n"
         "• 仅替换真录音中 1~2 个关键数字/否定词（如“同意→不同意”）\n"
         "• 整句真伪分类器在局部篡改下漏报率极高",
         TINTS["plum"], PALETTE["plum"]),
        (0.38, "4. 神经编解码重编码洗白与版权盗录",
         "• 将伪造/盗版音频过一遍低码率 Codec 或变速转码\n"
         "• AudioMarkBench 证实普通后置波形水印可被神经重编码洗掉",
         TINTS["slate"], PALETTE["slate"]),
    ]
    for ay, ahead, abody, afc, aec in attacks:
        draw_box(ax, 0.36, ay, 5.09, 1.12, "", fc=afc, ec=aec, lw=1.05, rounding=0.07)
        ax.text(0.48, ay + 0.95, ahead, ha="left", va="center", fontsize=7.6, color=aec)
        ax.text(0.48, ay + 0.77, abody, ha="left", va="top", fontsize=6.95, color=PALETTE["ink"], linespacing=1.32)

    # Right Column: 4-Layer Defense-in-Depth Stack
    draw_box(ax, 6.25, 0.24, 6.37, 5.66, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.41, 5.40, 6.05, 0.38, "防御侧：四层纵深音频安全与取证防线",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    defenses = [
        (4.14, "防线 1 · 声学安全对齐与拒绝护栏",
         "• AudioSafetyBench / AudioGuard (arXiv:2604.08867) 与 SACRED-Bench\n"
         "• 将音频越狱样本与多语韵律提示纳入在线 RL 拒答训练\n"
         "• 输入输出双端策略审查（音频特征空间 + 文本护栏联合拦截）",
         TINTS["blue"], PALETTE["blue"]),
        (2.88, "防线 2 · 前端声学净化与表征可控转向",
         "• 心理声学重采样/扩散净化剥离高频梯度对抗扰动\n"
         "• AudioSAE (2602.05027) 稀疏字典钳制危险概念激活 + SARSteer\n"
         "• 语义-韵律一致性探针拦截背景隐藏语音注入",
         TINTS["teal"], PALETTE["teal"]),
        (1.62, "防线 3 · 局部篡改时间定位 (TFL: BAM / LOCO / SAL / TDLMC)",
         "• 从句级 EER 升级为毫秒级边界定位与时间交并比 tIoU 评测\n"
         "• 重要警示 (arXiv:2507.03468)：帧级 EER 极易掩盖跨编解码域崩溃，\n"
         "  必须跨未知编解码器与真实信道噪声执行严格留出测试",
         TINTS["ochre"], PALETTE["ochre"]),
        (0.38, "防线 4 · 神经音频指纹 PeakNetFP 与内生水印联动",
         "• PeakNetFP (arXiv:2506.21086) 抗变速/混响/重编码神经指纹溯源\n"
         "• 配合编解码潜空间内生水印（图 135）与 C2PA 签名实现端到端追责",
         TINTS["plum"], PALETTE["plum"]),
    ]
    for dy, dhead, dbody, dfc, dec in defenses:
        draw_box(ax, 6.43, dy, 6.01, 1.12, "", fc=dfc, ec=dec, lw=1.05, rounding=0.07)
        ax.text(6.55, dy + 0.95, dhead, ha="left", va="center", fontsize=7.6, color=dec)
        ax.text(6.55, dy + 0.77, dbody, ha="left", va="top", fontsize=6.95, color=PALETTE["ink"], linespacing=1.32)

    # Cross arrows linking each attack layer to its primary defense layer
    for cy in [4.70, 3.44, 2.18, 0.94]:
        draw_arrow(ax, (5.66, cy), (6.21, cy), color=PALETTE["slate"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig134_concept_audio_attack_defense_stack.png")


def make_fig135_concept_latent_watermark_compliance() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "后置波形水印 vs. 编解码潜空间内生水印对比与 2026-12 全球合规治理矩阵",
    )

    # Top Half (a): Waveform vs Codec-Latent / Token Watermarking
    draw_box(ax, 0.18, 3.04, 6.08, 2.94, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.2, rounding=0.10)
    draw_box(ax, 0.34, 5.52, 5.76, 0.36, "(a-1) 后置波形水印（AudioSeal / WavMark / SynthID Audio）",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 0.40, 4.62, 1.56, 0.72, "任意 TTS/模型\n输出洁净波形", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.0)
    draw_box(ax, 2.26, 4.62, 1.82, 0.72, "外挂水印编码器\n叠加微弱波形扰动\n(AudioSeal MIT)", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.95)
    draw_box(ax, 4.38, 4.62, 1.66, 0.72, "样本级检测器\n毫秒定位拼接片段\n模型无关、即插即用", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.95)
    draw_arrow(ax, (1.99, 4.98), (2.22, 4.98), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (4.11, 4.98), (4.34, 4.98), color=PALETTE["ink"], lw=1.2)

    draw_box(ax, 0.40, 3.22, 5.64, 1.18,
             "关键脆弱点（AudioMarkBench 实证）：\n"
             "• 扰动寄生于高频/微弱波形残差，一旦遭遇神经编解码器重编码\n"
             "  （如 EnCodec / Mimi 过一遍再解码），后置波形水印会被大面积洗白！\n"
             "• 优势：零改模型权重、MIT 商用洁净、适合快速满足现行合规底座",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.0, ha="left", pad_x=0.11)

    draw_box(ax, 6.54, 3.04, 6.08, 2.94, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10)
    draw_box(ax, 6.70, 5.52, 5.76, 0.36, "(a-2) 编解码潜空间与离散词元内生水印（Latent-Mark / Redwing）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 6.76, 4.62, 1.72, 0.72, "LM / Codec 内部\n离散词元或 VAE\n潜空间特征 z_t", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.95)
    draw_box(ax, 8.78, 4.62, 1.82, 0.72, "生成期内生嵌入\nLatent-Mark / NeuMark\nRedwing 图拉普拉斯", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=6.95)
    draw_box(ax, 10.90, 4.62, 1.54, 0.72, "声码器还原波形\n水印深植声学流形\n天然抗转码洗白", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=6.95)
    draw_arrow(ax, (8.51, 4.98), (8.74, 4.98), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (10.63, 4.98), (10.86, 4.98), color=PALETTE["ink"], lw=1.2)

    draw_box(ax, 6.76, 3.22, 5.68, 1.18,
             "2026 前沿抗洗白突破：\n"
             "• Latent-Mark (2603.05310)、NeuMark、DeltaMark 将密钥耦合进编码潜态；\n"
             "• Redwing (2609.33774) 在离散语音词元采样期注入图拉普拉斯红绿表偏置；\n"
             "• 经 MP3/Opus 压缩与神经 Codec 二次重合成后仍保持高检出率与极低音质损失",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.0, ha="left", pad_x=0.11)

    # Bottom Half (b): 2026-12 Global Regulatory Compliance Matrix
    draw_box(ax, 0.18, 0.20, 12.44, 2.64, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 2.38, 12.12, 0.36, "(b) 截至 2026-12-07 全球合成语音、声纹与 AI 通话合规治理矩阵",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)

    regs = [
        (0.36, "欧盟 EU AI Act（强强制）",
         "• 第 5 条（2025-02-02 生效）：\n  严禁职场与教育场景情感识别！\n"
         "• 第 50 条（2026-08-02 生效，旧模\n  型宽限期已于 2026-12-02 届满）：\n  强制机器可读合成水印+C2PA+告知",
         TINTS["blue"], PALETTE["blue"]),
        (3.44, "中国网信办 + GB 45438-2025",
         "• 《人工智能生成合成内容标识办法》\n  与强制国标 GB 45438-2025\n"
         "• 2025-09-01 起全面生效\n"
         "• 要求显式语音/界面提示 + 隐式\n  元数据与抗篡改音频数字水印",
         TINTS["teal"], PALETTE["teal"]),
        (6.52, "美国联邦与州法（高罚金）",
         r"• FCC TCPA：AI 语音外呼须明确同意" + "\n"
         r"  违者罚 \$500～\$1,500 / 通" + "\n"
         "• 伊利诺伊 BIPA §15：声纹知情同意\n"
         "• 田纳西 ELVIS Act：保护人声肖像权\n"
         "• NO FAKES Act (S.4591)：尚未成法*",
         TINTS["rust"], PALETTE["rust"]),
        (9.60, "上线前工程合规必查清单",
         "• 水印：全 MIT AudioSeal 或内生水印\n"
         "• 溯源：嵌入 C2PA 音频元数据签名\n"
         "• 隐私：声纹嵌入显式授权 + 定时销毁\n"
         "• 告知：开场明示 AI 身份，职场禁情绪\n"
         "*S.4591 2026-06-18 过司委，待两院表决",
         TINTS["ochre"], PALETTE["ochre"]),
    ]
    for rx, rhead, rbody, rfc, rec in regs:
        draw_box(ax, rx, 0.34, 2.88, 1.92, "", fc=rfc, ec=rec, lw=1.05, rounding=0.07)
        draw_box(ax, rx + 0.08, 1.88, 2.72, 0.32, rhead, fc=rec, ec=rec, lw=0.7, fontsize=7.2, text_color="#FFFFFF", rounding=0.05)
        ax.text(rx + 0.11, 1.78, rbody, ha="left", va="top", fontsize=6.8, color=PALETTE["ink"], linespacing=1.34)

    return save_concept_png(fig, FIG_DIR / "fig135_concept_latent_watermark_compliance.png")


# ---------------------------------------------------------------------------
# Chapter 17 Concept Diagrams: fig136 .. fig137
# ---------------------------------------------------------------------------

def make_fig136_concept_avatar_multiclock_sync() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.0), (0, 12.8), (0, 6.0),
        "实时音频驱动数字人多时钟同步接口：音频主时钟、PTS 锁相、3DGS/扩散渲染与听者反馈环",
    )

    # Left origin: Continuous Audio Master Clock (matches Ch17 L88 reading order!)
    draw_box(ax, 0.18, 1.48, 2.18, 3.92, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.30, 4.92, 1.94, 0.38, "唯一音频主时钟", fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 0.32, 3.60, 1.90, 1.12, "流式语音/全模态输出\n24 kHz / 48 kHz PCM\n单调递增硬件时间戳\nPTS: t_aud", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.1)
    draw_box(ax, 0.32, 1.66, 1.90, 1.72, "工程铁律：\n绝不以视频帧时钟\n反向牵引音频！\n人耳对音频卡顿与\n变调的容忍度远低\n于视觉跳帧", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.0)

    # Branch 1 (Top): Co-articulation window -> Motion Latent -> Neural Renderer (3DGS / Diffusion)
    draw_box(ax, 2.76, 3.94, 9.86, 1.72, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.09)
    ax.text(2.94, 5.44, "上路：协同发音滑窗 → 动作潜态生成 → 实时神经渲染（3DGS / 交互扩散）", ha="left", fontsize=7.7, color=PALETTE["teal"])

    draw_box(ax, 2.92, 4.14, 2.02, 1.12, "协同发音前瞻滑窗\n(Lookahead 40~80ms)\n捕捉唇舌提前形变\n提取音频声学特征", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.95)
    draw_box(ax, 5.26, 4.14, 2.42, 1.12, "Audio2Motion / 扩散强迫\n• Avatar Forcing (2601.00664\n  KAIST DPO vs 2603.14331 单步)\n• 预测表情/头姿/手势潜态", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.05, fontsize=6.85)
    draw_box(ax, 8.00, 4.14, 2.26, 1.12, "实时神经渲染器\n• 3DGS: TaoAvatar 90 FPS\n• 2D/DiT: LivePortrait /\n  Ditto / Live Avatar*", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.9)
    draw_box(ax, 10.56, 4.14, 1.90, 1.12, "听者微表情反馈环\n倾听时注视/点头/\n微笑回馈，杜绝\n「死人凝视」", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=6.85)
    draw_arrow(ax, (4.97, 4.70), (5.22, 4.70), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (7.71, 4.70), (7.96, 4.70), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (10.29, 4.70), (10.52, 4.70), color=PALETTE["ochre"], lw=1.25)

    # Branch 2 (Middle): Shared PTS Delay Queue & ITU-R BT.1359 Phase-Lock
    draw_box(ax, 2.76, 2.24, 9.86, 1.48, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.2, rounding=0.09)
    ax.text(2.94, 3.50, "中路：共享 PTS 延迟补偿队列与唇音锁相仲裁（ITU-R BT.1359 生理容忍窗）", ha="left", fontsize=7.7, color=PALETTE["rust"])

    draw_box(ax, 2.92, 2.42, 3.12, 0.90, "音频可控延迟队列 (Delay Buffer)\n使播音时刻 t_play = t_aud + Δ_render\n对齐神经渲染流水线的固有耗时", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.0)
    draw_box(ax, 6.40, 2.42, 3.16, 0.90, "音画相位锁相比较器 (Sync Comparator)\n硬守 ITU-R BT.1359 唇音容忍窗：\n视频相对音频偏移 ∈ [-60 ms, +40 ms]", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.0)
    draw_box(ax, 9.92, 2.42, 2.54, 0.90, "WebRTC 同轨封装播发\nRTCP SR 携带统一 NTP/RTP\n端侧零丢帧精准合流", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.0)
    draw_arrow(ax, (6.08, 2.87), (6.36, 2.87), color=PALETTE["ink"], lw=1.25)
    draw_arrow(ax, (9.60, 2.87), (9.88, 2.87), color=PALETTE["teal"], lw=1.25)
    # Lock arrow from top renderer down to Sync Comparator
    draw_arrow(ax, (9.13, 4.10), (8.40, 3.36), color=PALETTE["rust"], lw=1.35)

    # Branch 3 (Bottom): Cross-Crystal SRO Compensation & 25 Hz -> 90 Hz Motion Resampling
    draw_box(ax, 2.76, 0.24, 9.86, 1.78, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.2, rounding=0.09)
    ax.text(2.94, 1.80, "下路：跨晶振采样率偏移 (SRO) 长程防漂移与 25 Hz → 90 Hz 平滑跨帧率重采样", ha="left", fontsize=7.7, color=PALETTE["plum"])

    draw_box(ax, 2.92, 0.42, 4.46, 1.20,
             "跨晶振 SRO 锁相环 (PLL) 漂移补偿：\n"
             "• 采集声卡与渲染 GPU 晶振存在 20~100 ppm 频偏\n"
             "• 30 分钟长通话即可累积 >100 ms 漂移，击穿唇音容忍窗\n"
             "• 动态微调重采样比（亚采样插值）静默吸收累积偏移",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, fontsize=6.95, ha="left", pad_x=0.10)
    draw_box(ax, 7.66, 0.42, 4.80, 1.20,
             "25 Hz 动作潜态 → 90 Hz VR/高刷显示平滑重采样：\n"
             "• 避免最近邻复制导致的 3-2 视觉顿挫锯齿\n"
             "• 在低维动作潜空间执行三次样条/球面插值后送 3DGS 渲染\n"
             "*许可提醒：LivePortrait/Ditto 默认内嵌非商用 InsightFace，商用须替换！",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=6.9, ha="left", pad_x=0.10)

    # Origin arrows fanning into 3 branches
    draw_arrow(ax, (2.40, 4.65), (2.72, 4.70), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (2.40, 3.00), (2.72, 2.87), color=PALETTE["rust"], lw=1.5)
    draw_arrow(ax, (2.40, 1.85), (2.72, 1.15), color=PALETTE["plum"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig136_concept_avatar_multiclock_sync.png")


def make_fig137_concept_voice_gui_audiovla() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "实时看屏 Voice-to-GUI 双通道解耦（数字护栏）与具身 Audio-VLA 多环安全控制（物理急停）",
    )

    # Top Half (a): Voice-to-GUI & Smart Glasses Edge-Cloud Gating (matches Ch17 L368!)
    draw_box(ax, 0.18, 3.16, 12.44, 2.82, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.52, 12.12, 0.36, "(a) 实时看屏 Voice-to-GUI 双通道解耦与智能眼镜 8% 占空比端云门控（守住数字世界写操作）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 0.38, 4.30, 2.50, 1.06,
             "端侧快环：智能眼镜/手机\n• 常驻低功耗唤醒+VAD+帧差\n• 本地波导显示 <20 ms 动到光\n• 仅 8% 占空比唤醒云端！",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.95)
    draw_box(ax, 3.24, 4.30, 2.94, 1.06,
             "慢环全模态 GUI 规划大脑\n• 融合屏幕 DOM / 截图 + 语音意图\n• 生成结构化操作序列：\n  click(x,y) / type() / scroll()",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.95)
    draw_box(ax, 6.54, 4.30, 2.90, 1.06,
             "数字世界硬约束确认闸门\n• 只读浏览/翻页：自动静默放行\n• 支付/删档/发送：强制挂起，\n  须用户口语二次确认方可执行！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=6.95)
    draw_box(ax, 9.80, 4.30, 2.62, 1.06,
             "执行引擎与口语回执\n• OS Accessibility / 浏览器执行\n• 小脑实时播报执行结果\n  并随时支持语音撤销",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=6.95)

    draw_arrow(ax, (2.92, 4.83), (3.20, 4.83), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.22, 4.83), (6.50, 4.83), color=PALETTE["rust"], lw=1.35)
    draw_arrow(ax, (9.48, 4.83), (9.76, 4.83), color=PALETTE["teal"], lw=1.3)

    # Smart glasses power/thermal badge inside top half
    draw_box(ax, 0.38, 3.32, 12.04, 0.78,
             "智能眼镜 770 mWh 端云功耗实测核算（E17-12）：全时云推流功耗达 1,655 mW（击穿 800 mW 温控红线，续航仅 27.9 min）；\n"
             "改用端侧门控 8% 占空比后平均功耗骤降至 321 mW（稳居安全温带），连续佩戴续航跃升 5.16× 至 143.9 分钟！",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.15, ha="left", pad_x=0.14)

    # Bottom Half (b): Embodied Audio-VLA Multi-Loop Safety Control
    draw_box(ax, 0.18, 0.20, 12.44, 2.78, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 2.52, 12.12, 0.36, "(b) 具身机器人 Audio-VLA 多环安全控制与 VoiceGuard 本地硬件急停旁路（守住物理世界碰撞）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06)

    draw_box(ax, 0.38, 1.24, 2.52, 1.14,
             "多模态感官融合输入\n• 视觉 RGB-D + 口语指令\n• 接触声学 (Contact Acoustics)：\n  抓取滑动、微碰撞、倒水满溢声",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.9)
    draw_box(ax, 3.24, 1.24, 2.94, 1.14,
             "慢环语义 VLA 任务规划 (5~10 Hz)\n• VITA-E / Audio-VLA / HEAR\n• SocialVLA / ListenVLA\n• 融合语音交互与长程动作块规划",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=6.9)
    draw_box(ax, 6.54, 1.24, 2.90, 1.14,
             "快环运动伺服控制器 (50~200 Hz)\n• 动作块流式平滑插值 (Action Chunk)\n• 结合高频接触声学微调夹爪力度\n  防止易碎品捏碎或打滑",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.9)
    draw_box(ax, 9.80, 1.24, 2.62, 1.14,
             "机械臂 / 移动底盘执行器\n物理力矩与关节位置输出\n(存在不可逆物理碰撞风险)",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=6.95)

    draw_arrow(ax, (2.94, 1.81), (3.20, 1.81), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (6.22, 1.81), (6.50, 1.81), color=PALETTE["teal"], lw=1.3)
    draw_arrow(ax, (9.48, 1.81), (9.76, 1.81), color=PALETTE["plum"], lw=1.3)

    # VoiceGuard Local Hardware E-Stop Bypass bar spanning underneath directly to Actuators!
    draw_box(ax, 0.38, 0.34, 9.06, 0.72,
             "VoiceGuard（arXiv:2611.19984）端侧硬件急停旁路（< 50 ms 反射弧，完全绕过云端与慢环大模型！）：\n"
             "独立轻量 DSP 监听「停下 / 别动 / 尖叫 / 玻璃碎裂撞击声」→ 直接触发底层力矩切断与安全抱闸",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, fontsize=7.05, ha="left", pad_x=0.12)
    draw_arrow(ax, (9.48, 0.70), (11.10, 1.20), color=PALETTE["rust"], lw=1.8)
    ax.text(10.85, 0.56, "硬连线急停断矩", ha="center", fontsize=7.1, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig137_concept_voice_gui_audiovla.png")


# ---------------------------------------------------------------------------
# Chapter 18 Concept Diagrams: fig138 .. fig139
# ---------------------------------------------------------------------------

def make_fig138_concept_four_domain_shift_axes() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "打破洁净成人语音分词器“温室归纳偏置”的四条正交域偏移轴全景",
    )

    # Center core: Greenhouse assumptions box
    draw_box(ax, 4.45, 2.46, 3.90, 1.32,
             "主流语音分词器隐含的五条「温室假设」\n"
             "• 语种：英语或标准单语（重音计时）\n"
             "• 说话人：声带/构音正常的流利成年人\n"
             "• 载体：空气传播声波 · 带宽 80 Hz~8 kHz\n"
             "• 录制：分布一致的消费级麦克风",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.4, fontsize=7.15, rounding=0.12, zorder=6)

    # Four orthogonal quadrants radiating outward
    # Axis 1: Top-Left (Language & Suprasegmental Shift)
    draw_box(ax, 0.20, 4.16, 5.10, 1.84, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.58, 4.82, 0.32, "域偏移轴一：语言与超音段偏移（声调与语码转换）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05)
    ax.text(0.42, 5.44,
            "• 失效机理：低码率 K-means/VQ 把码字预算耗在共振峰上，\n"
            "  系统性抹平普通话/粤语/约鲁巴语词汇声调 f0 (2604.07467)\n"
            "• 语码转换：单语 LID 先验劫持中英混说（如 sync→星克）\n"
            "• 破局路线：说话人归一化半音 + ToneUnit FSQ + Omnilingual ASR",
            ha="left", va="top", fontsize=6.9, color=PALETTE["ink"], linespacing=1.32)

    # Axis 2: Top-Right (Physiological Fluency & Clinical Acoustics)
    draw_box(ax, 7.50, 4.16, 5.10, 1.84, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.64, 5.58, 4.82, 0.32, "域偏移轴二：生理流畅度与临床声学偏移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05)
    ax.text(7.72, 5.44,
            "• 失效机理：口吃静默阻塞、构音障碍与失语长停顿频繁触发\n"
            "  默认 600 ms VAD 抢答截断，导致无障碍交互彻底失效\n"
            "• 临床陷阱：呼吸/咳嗽生物标志物 (HeAR / OPERA) 极易学到\n"
            "  医院录音设备与环境底噪混杂捷径 (Coppock 2024 审计)",
            ha="left", va="top", fontsize=6.9, color=PALETTE["ink"], linespacing=1.32)

    # Axis 3: Bottom-Left (Bio-Electric & Articulatory Carrier Shift)
    draw_box(ax, 0.20, 0.22, 5.10, 1.84, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 1.64, 4.82, 0.32, "域偏移轴三：生物电与构音物理载体偏移",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05)
    ax.text(0.42, 1.50,
            "• 失效机理：信号不再是空气声压，切换为皮层脑电 (ECoG)、\n"
            "  表面肌电 (sEMG) 或唇舌颌运动轨迹，声学梅尔前端完全失效\n"
            "• 核心挑战：因果流式延迟约束与声道病态逆映射 (一对多)\n"
            "• 破局路线：SPARC / Sylber 2.0 构音编码 + 80 ms 流式 ECoG",
            ha="left", va="top", fontsize=6.9, color=PALETTE["ink"], linespacing=1.32)

    # Axis 4: Bottom-Right (Non-Human Acoustic Physics & Industrial Shift)
    draw_box(ax, 7.50, 0.22, 5.10, 1.84, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.64, 1.64, 4.82, 0.32, "域偏移轴四：非人声波物理与工业工况偏移",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.7, text_color="#FFFFFF", rounding=0.05)
    ax.text(7.72, 1.50,
            "• 失效机理：热带鸟鸣、蝙蝠超声与旋转轴承冲击远超 8 kHz\n"
            "  人耳语音梅尔上限，强行 16 kHz 采样触发奈奎斯特混叠折叠\n"
            "• 域漂移：工厂负载/转速切换令无监督异常检测阈值失效\n"
            "• 破局路线：32~96 kHz 宽带 + Perch 2.0 / NatureLM / DCASE",
            ha="left", va="top", fontsize=6.9, color=PALETTE["ink"], linespacing=1.32)

    # Clear diagonal breaking arrows from center greenhouse core out to the 4 axes
    draw_arrow(ax, (5.20, 3.82), (4.65, 4.14), color=PALETTE["blue"], lw=1.8)
    draw_arrow(ax, (7.60, 3.82), (8.15, 4.14), color=PALETTE["rust"], lw=1.8)
    draw_arrow(ax, (5.20, 2.42), (4.65, 2.10), color=PALETTE["plum"], lw=1.8)
    draw_arrow(ax, (7.60, 2.42), (8.15, 2.10), color=PALETTE["teal"], lw=1.8)

    # Side vertical diagnosis labels in the empty middle left & right margins
    draw_box(ax, 0.48, 2.66, 3.45, 0.88,
             "统一物理诊断视角：\n先查采样率 f_s、时频滤波核、\n量化瓶颈与时间窗是否匹配物理载体！",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05)
    draw_box(ax, 8.88, 2.66, 3.45, 0.88,
             "通用音频基础模型真实边界：\n走出 16 kHz 洁净英语温室，\n方见表征归纳偏置的硬约束！",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05)

    return save_concept_png(fig, FIG_DIR / "fig138_concept_four_domain_shift_axes.png")


def make_fig139_concept_neuro_sparc_bioacoustics() -> Path:
    fig, ax = setup_canvas(
        (12.8, 5.9), (0, 12.8), (0, 5.9),
        "神经无声语音解码 (SPARC / Sylber 2.0 / 80 ms ECoG) 与生物/工业声学架构全景",
    )

    # Left Panel (a): Articulatory Coding & 80 ms Streaming ECoG BCI
    draw_box(ax, 0.18, 0.24, 6.26, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.10, 5.94, 0.38, "(a) 构音运动学编码 (SPARC / Sylber 2.0) 与 80 ms 流式 ECoG 脑机语音",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    # Upper sub-flow: SPARC / Sylber 2.0
    draw_box(ax, 0.38, 3.50, 5.86, 1.44, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, rounding=0.08)
    ax.text(3.31, 4.78, "SPARC / Sylber 2.0：解耦物理构音瓶颈（极低维、可解释、跨说话人不变）",
            ha="center", fontsize=7.3, color=PALETTE["blue"])
    draw_box(ax, 0.50, 3.66, 1.50, 0.92, "语音波形\n(声道+声源\n耦合信号)", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=6.9)
    draw_box(ax, 2.28, 3.66, 2.12, 0.92, "12~14 维构音运动学\n唇/舌/颌轨迹 + 音高/响度\n(50 Hz 连续或音节切分)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=6.85)
    draw_box(ax, 4.68, 3.66, 1.44, 0.92, "解耦音色嵌入\n+ 声码合成器\n高保真可控发声", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=6.85)
    draw_arrow(ax, (2.03, 4.12), (2.24, 4.12), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (4.43, 4.12), (4.64, 4.12), color=PALETTE["teal"], lw=1.2)

    # Lower sub-flow: Littlejohn 2025 80 ms Streaming ECoG BCI
    draw_box(ax, 0.38, 1.62, 5.86, 1.68, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, rounding=0.08)
    ax.text(3.31, 3.12, "Littlejohn et al. (2025) 因果流式脑机语音假体：突破“句末等待”至 80 ms！",
            ha="center", fontsize=7.3, color=PALETTE["plum"])
    draw_box(ax, 0.50, 1.80, 1.52, 1.08, "皮层 ECoG /\n表面 sEMG 电极\n捕获运动皮层\n发声意图电信号", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=6.8)
    draw_box(ax, 2.30, 1.80, 1.98, 1.08, "因果流式神经解码器\n80 ms 滑窗即时输出\n构音/离散语音单元\n(无需等整句想完！)", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.8)
    draw_box(ax, 4.56, 1.80, 1.56, 1.08, "个性化声码器\n还原失语患者\n病前本人音色\n实现自然对话", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=6.8)
    draw_arrow(ax, (2.05, 2.34), (2.26, 2.34), color=PALETTE["plum"], lw=1.2)
    draw_arrow(ax, (4.31, 2.34), (4.52, 2.34), color=PALETTE["teal"], lw=1.2)

    draw_box(ax, 0.38, 0.42, 5.86, 1.02,
             "关键突破意义：将神经电信号映射到低维生理构音空间 (SPARC) 而非高维波形，\n"
             "把脑机语音合成延迟从数秒级整句缓冲压至 80 ms 因果流式，逼近人类听觉反馈闭环。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05, ha="left", pad_x=0.11)

    # Right Panel (b): Bioacoustics & Industrial Acoustics (Perch 2.0 / NatureLM-audio / DCASE)
    draw_box(ax, 6.66, 0.24, 5.96, 5.36, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 6.82, 5.10, 5.64, 0.38, "(b) 生物声学 (Perch 2.0 / NatureLM) 与工业异常监测 (DCASE)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.0, text_color="#FFFFFF", rounding=0.06)

    # Wideband frontend
    draw_box(ax, 6.86, 4.02, 5.56, 0.90,
             "第一步：重构宽带物理前端（摆脱 16 kHz / 80-Mel 语音偏置）\n"
             "• 鸟鸣/海洋哺乳动物/超声：32~96 kHz 高采样率 + PCEN 自适应增益抗野外风噪\n"
             "• 工业旋转机械：高分辨率线性 STFT / 包络谱，保留高频轴承微冲击谐波",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=6.95, ha="left", pad_x=0.11)

    # Two parallel tracks below
    draw_box(ax, 6.86, 1.72, 2.68, 2.04,
             "生物声学“麻鳽教训”\n(Perch 2.0: The Bittern Lesson)\n\n"
             "• 实证发现：大规模物种分类\n  有监督预训练表征在稀缺\n  物种迁移上显著击败纯 SSL\n"
             "• NatureLM-audio：将生物\n  声学嵌入对接 LLM，支持\n  跨物种计数与生态行为问答",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=6.85, ha="left", pad_x=0.09)

    draw_box(ax, 9.74, 1.72, 2.68, 2.04,
             "工业声学异常检测\n(DCASE 2024~2026 Task 2)\n\n"
             "• 仅用正常工况音频训练，\n  检测未知早期故障异响\n"
             "• 最大挑战：机器转速、负载\n  与产线底噪的剧烈域偏移\n"
             "• 方案：多尺度频谱+轻量\n  属性解耦度量空间检测",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=6.85, ha="left", pad_x=0.09)

    draw_arrow(ax, (8.20, 3.98), (8.20, 3.80), color=PALETTE["teal"], lw=1.3)
    draw_arrow(ax, (11.08, 3.98), (11.08, 3.80), color=PALETTE["ochre"], lw=1.3)

    draw_box(ax, 6.86, 0.42, 5.56, 1.10,
             "跨领域共性启示：\n"
             "面对高度非平稳的生态与工业声景，强行照搬人类语音 SSL/Codec 词表往往事倍功半；\n"
             "尊重采样定理、匹配目标频带物理规律并与领域监督先验结合，才是通用听觉的根基。",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.05, ha="left", pad_x=0.11)

    return save_concept_png(fig, FIG_DIR / "fig139_concept_neuro_sparc_bioacoustics.png")


# ---------------------------------------------------------------------------
# Appendix A, B, C Concept Diagrams: fig140 .. fig142
# ---------------------------------------------------------------------------

def make_fig140_concept_tensor_axis_bridge() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.2), (0, 12.8), (0, 6.2),
        "跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑（全局契约 N9）",
    )

    # 4 Junction cards flowing left -> right along the physical signal lifecycle (matches Ch19 L154-159!)
    junctions = [
        (0.20, "交界 1 · 波形与梅尔谱接口", PALETTE["blue"], TINTS["blue"],
         "上游库常见布局",
         "• soundfile / scipy: (N_sig, C)\n"
         "• torchaudio / Mimi: (B, C, N)\n"
         "• Whisper/Qwen: (B, B_mel, L)\n"
         "• ESPnet/Kaldi: (B, L, B_mel)",
         "安全桥接规则",
         "• wav.T 扩维为 (B, C, N_sig)\n"
         "• swapaxes(1, 2) + 锁定 HTK vs\n  Slaney 梅尔标度\n"
         "• 流式 STFT 严禁 center=True",
         "静默事故：半窗未来泄漏 /\n低频共振峰错位 2~3 带"),
        (3.34, "交界 2 · Codec 与多流 LM", PALETTE["rust"], TINTS["rust"],
         "上游库常见布局",
         "• EnCodec / DAC / Mimi 输出：\n  码本优先 (B, Q, T)\n"
         "• Moshi / Qwen-TTS 多流 LM：\n  时间优先 (B, T, Q)",
         "安全桥接规则",
         "• 必须 np.swapaxes(codes, 1, 2)\n"
         "• 永久禁用 reshape 转置！\n"
         "• GQA 扩头必须 np.repeat，\n  严禁 np.tile 配错 KV 头",
         "静默事故：T=Q 时 reshape 不报错，\n重建 SNR 跌破 0 dB！"),
        (6.48, "交界 3 · 流时间与 CFG 参数", PALETTE["teal"], TINTS["teal"],
         "上游库常见布局",
         "• OT-CFM 正向积分 τ: 0 → 1\n  v_OT = x_1 - x_0\n"
         "• DDPM / EDM 逆向 s: 1 → 0\n"
         "• CFG 两套参数：w_cfg vs α_cfg",
         "安全桥接规则",
         "• 令 s = 1 - τ，速度严格反号：\n  v_rev(x_{1-s}, s) = -v_OT\n"
         "• 精确换算：α_cfg = w_cfg - 1\n"
         "• 偶数级 FSQ 必用预平移/Mentzer",
         "静默事故：速度反向发散成纯噪 /\n偶级 FSQ 丢弃边界码点"),
        (9.62, "交界 4 · 空间声道与因果缓冲", PALETTE["plum"], TINTS["plum"],
         "上游库常见布局",
         "• AmbiX (现代 LLM)：\n  ACN/SN3D [W, Y, Z, X]\n"
         "• FuMa (传统声学库)：\n  [W/√2, X, Y, Z]",
         "安全桥接规则",
         "• 通道重排 [0, 2, 3, 1]\n  并对 FuMa W 乘以 √2\n"
         "• 因果卷积声码器维护环形历史\n  缓冲 + 互补重叠相加 (OLA)",
         "静默事故：声源方位偏转 90° /\n流式块边界咔嗒爆音"),
    ]

    for i, (jx, jtitle, jec, jfc, h1, b1, h2, b2, warn) in enumerate(junctions):
        draw_box(ax, jx, 0.92, 2.96, 4.96, "", fc=jfc, ec=jec, lw=1.25, rounding=0.09)
        draw_box(ax, jx + 0.08, 5.44, 2.80, 0.36, jtitle, fc=jec, ec=jec, lw=0.7, fontsize=7.45, text_color="#FFFFFF", rounding=0.05)

        draw_box(ax, jx + 0.09, 3.68, 2.78, 1.66, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, rounding=0.06)
        ax.text(jx + 1.48, 5.18, h1, ha="center", fontsize=7.2, color=PALETTE["slate"])
        ax.text(jx + 0.17, 5.02, b1, ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.34)

        draw_arrow(ax, (jx + 1.48, 3.64), (jx + 1.48, 3.40), color=jec, lw=1.3)

        draw_box(ax, jx + 0.09, 1.72, 2.78, 1.64, "", fc="#FFFFFF", ec=jec, lw=1.0, rounding=0.06)
        ax.text(jx + 1.48, 3.20, h2, ha="center", fontsize=7.2, color=jec)
        ax.text(jx + 0.17, 3.04, b2, ha="left", va="top", fontsize=6.75, color=PALETTE["ink"], linespacing=1.34)

        draw_box(ax, jx + 0.09, 1.02, 2.78, 0.60, warn, fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=6.55, text_color=PALETTE["rust"], rounding=0.05)

        if i < 3:
            draw_arrow(ax, (jx + 2.99, 3.40), (junctions[i + 1][0] - 0.03, 3.40), color=PALETTE["ink"], lw=1.45)

    # Bottom banner: FlashAttention varlen & assertion discipline
    draw_box(ax, 0.20, 0.18, 12.40, 0.58,
             "跨仓防静默错位工程纪律：在四处模块交界强制插入形状与值域断言（锁死 F = N_fft//2+1、禁止跨样本漏传 cu_seqlens、单测覆盖 T=Q 边界！）",
             fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.45, text_color=PALETTE["ink"])

    return save_concept_png(fig, FIG_DIR / "fig140_concept_tensor_axis_bridge.png")


def make_fig141_concept_six_layer_triage_map() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.8), (0, 12.8), (0, 6.8),
        "六级全链路语音与全模态智能体排障归因拓扑树（Symptom → Root Cause → Probe → Fix）",
    )

    # Top discipline bar + column headers
    draw_box(ax, 0.20, 6.18, 12.40, 0.42,
             "排障铁律：自顶向下按物理边界逐层隔离（上游物理破损必然伪装成下游模型故障），先查 Layer 1 双声道录音，切忌盲目调大模型提示词！",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=7.65, text_color="#FFFFFF", rounding=0.06)

    cols = [
        (0.20, 1.88, "层级边界"),
        (2.16, 2.34, "典型线上症状 (Symptom)"),
        (4.58, 2.66, "底层物理/数学根因 (Root Cause)"),
        (7.32, 2.52, "定量诊断探针 (Probe)"),
        (9.92, 2.68, "靶向工程修复 (Fix)"),
    ]
    for cx, cw, ctitle in cols:
        draw_box(ax, cx, 5.74, cw, 0.34, ctitle, fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=7.55, text_color=PALETTE["ink"], rounding=0.05)

    rows = [
        ("Layer 1\n声学与客户端\n硬件层", PALETTE["rust"], TINTS["rust"],
         "无限自我打断、齿音发闷、\n蓝牙音质骤崩、情感掉分",
         "Chromium Bug 687574 绕过 AEC；\n蓝牙 HFP 8 kHz / PSTN 3.4 kHz\n高频擦音物理截断",
         "双声道 Ch0/Ch1 查 ERLE 与\n回声功率 P_echo ≥ θ_vad；\n4~7.5 kHz 擦音能量比 η_fric",
         "经 MediaStreamDestination 接\n<audio> 恢复 AEC；启用 WebRTC\nOpus 宽带并对 HFP 告警"),
        ("Layer 2\n编解码与\n流式声码层", PALETTE["ochre"], TINTS["ochre"],
         "中文声调变平、块边界\n咔嗒爆音、量化金属底噪",
         "低码率 VQ 剥离 f0；非因果帧\n拼接断层；粗暴全 INT4 量化\n击穿波形还原层",
         "基频音分误差 RMSE_cents；\n边界跳变 Click_dB；\nPESQ + 声调/擦音三探针",
         "因果环形缓冲 + 互补 OLA；\nToneUnit 保声调；T-Mimi 末两层\n与线性头锁死 FP32"),
        ("Layer 3\n主干时钟与\nKV 显存状态", PALETTE["blue"], TINTS["blue"],
         "长通话唇音渐行渐远、\n显存 OOM 或多路串音",
         "TMRoPE 2 fps 整数截断累积偏移\nΔt_skew = 20k ms；无限流 KV\n溢出或漏传 cu_seqlens",
         "音画偏移核对 ITU-R [-60,+40]ms；\n监控 KV 水位与单步吞吐衰减",
         "改用精确 40 ms 物理 PTS 网格；\n启用 4000/3500 滑动 KV +\nRoPE 后缀左移平移"),
        ("Layer 4\n对齐与强化\n学习病理层", PALETTE["plum"], TINTS["plum"],
         "音频 CoT 越长越错、RL\n梯度归零或 MoE 训崩",
         "文本代理捷径 (STT) 稀释声学；\nGRPO 零方差 p^G+(1-p)^G；\nMoE 路由切换词元比率震荡",
         "声学注意力占比 α_aud；\n组内零方差坍塌率监测；\nKL 散度 k3 漂移曲线",
         "MGRD 声学锚定过滤；\nGSPO 序列几何均值比率；\nDuplexPO FCDR 关键窗掩码"),
        ("Layer 5\n全双工状态\n与异步回滚", PALETTE["teal"], TINTS["teal"],
         "打断后模型自说自话、\n过时工具张冠李戴、p95 抖",
         "快于实时 TTS 留下幻影词元\nρ_phantom = 1 - RTF_tts；\n异步回调无代际围栏拦截",
         "核对 played_ms 与发送历史差；\nOTel 串联方差贡献 s_m^var；\n审计回调代际 r vs g_j",
         "item.truncate 按已播毫秒回滚；\nTaskLedger 围栏 (r==g_j)；\nSmart-Turn 语义 EOT 防误切"),
        ("Layer 6\nServing 并发\n量化与成本", PALETTE["slate"], TINTS["slate"],
         "高并发卡顿、情感掉分\n但 WER 没变、账单飙 5×",
         "HBM 带宽封顶；6-bit 词义盲点；\n改系统前缀致缓存失效触发\nO(K²) 二次方计费暴涨",
         "帧移实时率 RTF_hop；\nRAVDESS 情感探针；\n前缀缓存命中率与 M* 盈亏线",
         "vLLM-Omni 解耦 / VoxServe SM\n切分；锁定系统前缀保缓存；\n月量过 28~107 万分再自建"),
    ]

    row_h = 0.84
    gap = 0.08
    y_top = 4.82
    for idx, (lname, lec, lfc, sym, root, probe, fix) in enumerate(rows):
        ry = y_top - idx * (row_h + gap)
        draw_box(ax, 0.20, ry, 1.88, row_h, lname, fc=lec, ec=lec, lw=0.8, fontsize=7.2, text_color="#FFFFFF", rounding=0.06)
        draw_box(ax, 2.16, ry, 2.34, row_h, sym, fc=lfc, ec=lec, lw=0.95, fontsize=6.75, ha="left", pad_x=0.09, rounding=0.05)
        draw_box(ax, 4.58, ry, 2.66, row_h, root, fc="#FFFFFF", ec=lec, lw=0.95, fontsize=6.7, ha="left", pad_x=0.09, rounding=0.05)
        draw_box(ax, 7.32, ry, 2.52, row_h, probe, fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.9, fontsize=6.7, ha="left", pad_x=0.09, rounding=0.05)
        draw_box(ax, 9.92, ry, 2.68, row_h, fix, fc=TINTS["teal"] if lec != PALETTE["teal"] else "#FFFFFF",
                 ec=PALETTE["teal"], lw=0.95, fontsize=6.7, ha="left", pad_x=0.09, rounding=0.05)
        # Downward cascade isolation arrow between Layer badges
        if idx < len(rows) - 1:
            draw_arrow(ax, (1.14, ry - 0.01), (1.14, ry - gap + 0.01), color=PALETTE["slate"], lw=1.2)

    return save_concept_png(fig, FIG_DIR / "fig141_concept_six_layer_triage_map.png")


def make_fig142_concept_gate3_math_unification() -> Path:
    fig, ax = setup_canvas(
        (12.8, 6.95), (0, 12.8), (0, 6.95),
        "关卡 3（附录 C §21.1–§21.6）高阶数学工具箱与第 11～18 章工程主干双向桥接图",
    )

    # Column headers
    draw_box(ax, 0.20, 6.26, 4.56, 0.42, "附录 C 关卡 3 高阶数学推导（§21.1–§21.6）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 5.04, 6.26, 3.10, 0.42, "核心不变量 / 闭式定理桥",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06)
    draw_box(ax, 8.42, 6.26, 4.18, 0.42, "支撑全书工程章节与前沿专题（第 11～18 章）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06)

    bridges = [
        ("§21.1 音频 RL、偏好与可微词元",
         "策略梯度最优基线 · DPO Gibbs 消配分\nSimPO · Schulman k3 KL · GRPO/GSPO\n直通 Gumbel-Softmax DiffRO 偏差-方差",
         "序列比率稳定 MoE\n梯度直穿 25 Hz 词元",
         "第 11 章（预训练、数据与音频 RL 主场）\n+ 第 5 章热词/同传 GRPO、第 8 章偏好对齐",
         PALETTE["rust"], TINTS["rust"]),
        ("§21.2 吸收态离散扩散 CTMC",
         "幂等转移生成元 Q_abs 矩阵指数\n连续时间加权掩码交叉熵紧致 ELBO\nVRPO 对偶蒙特卡洛方差缩减定理",
         "连续时间变分紧界\n对偶采样压低方差",
         "第 15 章（无分词器连续与离散扩散 LM）\n支撑 DIFFA-2、LLaDA-TTS 与块扩散 KV",
         PALETTE["plum"], TINTS["plum"]),
        ("§21.3 InfoNCE 互信息与无偏 FAD",
         "解析相关高斯下 InfoNCE 互信息下界\n秩亏 PSD 安全 Bures-Wasserstein\n1/n 样本外推无偏渐近估计 FAD∞",
         "I(A;T) 互信息下界\n消除小样本 FAD 正偏",
         "第 13 章（评测红线与客观指标内核）\n+ 第 7 章 CLAP 对比、第 8 章音效分布评测",
         PALETTE["blue"], TINTS["blue"]),
        ("§21.4 FOA 球谐函数与 SO(3) 群",
         "AmbiX ACN/SN3D 四通道声压-质点振速\n有功声强矢量 Ia、声场扩散度 ψ\n一阶 Wigner-D 阵 D^(1)(R) 旋转等变",
         "4×4 正交群等变性\n物理前端零失真衔接",
         "第 14 章（空间音频与阵列前端衔接）\n直连姊妹书《麦克风阵列信号处理》",
         PALETTE["teal"], TINTS["teal"]),
        ("§21.5 排队论尾延迟与轮次 CTMC",
         "G/G/1 Kingman 近似与 Lindley 递归\nKolmogorov 前向守恒与半群律\n竞争风险（回馈词 vs 打断）风险率",
         "方差-利用率长尾律\n连续时间轮次风险率",
         "第 12 章（Serving 并发 SLO 延迟界）\n+ 第 9~10 章全双工轮次竞争与排障归因",
         PALETTE["ochre"], TINTS["ochre"]),
        ("§21.6 二阶海森量化与 KKT 分配",
         "二阶泰勒海森迹量化损失上界\n激活峰度 κ 放大离群值截断误差\n闭式 KKT 异构最优比特分配公式",
         "高敏感层高比特保护\n量化灵敏度解析定量",
         "第 12 章（三子系统异构量化与 T-Mimi）\n+ 第 16/18 章对抗/声调鲁棒性误差上界",
         PALETTE["slate"], TINTS["slate"]),
    ]

    rh = 0.81
    rgap = 0.08
    y0 = 5.33
    for idx, (shead, sbody, mid, tgt, ec, fc) in enumerate(bridges):
        ry = y0 - idx * (rh + rgap)
        # Left card
        draw_box(ax, 0.20, ry, 4.56, rh, "", fc=fc, ec=ec, lw=1.1, rounding=0.06)
        ax.text(0.32, ry + rh - 0.14, shead, ha="left", va="center", fontsize=7.45, color=ec)
        ax.text(0.32, ry + rh - 0.30, sbody, ha="left", va="top", fontsize=6.6, color=PALETTE["ink"], linespacing=1.28)
        # Middle bridge pill
        draw_box(ax, 5.04, ry + 0.07, 3.10, rh - 0.14, mid, fc="#FFFFFF", ec=ec, lw=1.05, fontsize=6.95, text_color=ec, rounding=0.06)
        # Right target chapters card
        draw_box(ax, 8.42, ry, 4.18, rh, tgt, fc=PALETTE["bg"], ec=ec, lw=1.05, fontsize=6.9, ha="left", pad_x=0.11, rounding=0.06)

        draw_arrow(ax, (4.79, ry + rh / 2), (5.01, ry + rh / 2), color=ec, lw=1.35)
        draw_arrow(ax, (8.17, ry + rh / 2), (8.39, ry + rh / 2), color=ec, lw=1.35)

    # Bottom verification & 3-gate closure banner
    draw_box(ax, 0.20, 0.18, 12.40, 0.56,
             "零跳步可验证闭环：关卡 1A/1B (第 0 章上中) → 关卡 2a/2b (第 0 章下) → 关卡 3 (附录 C §21.1–§21.6)，全部六节推导均由零 GPU 纯 NumPy 脚本 verify_gate3.py 独立数值实证！",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.25, text_color=PALETTE["teal"])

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
