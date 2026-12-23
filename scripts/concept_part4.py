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
# Chapter 15 Concept Diagrams: fig130 .. fig131
# ---------------------------------------------------------------------------

def make_fig130_concept_array_to_omni_bridge() -> Path:
    fig, ax = setup_canvas(
        (13.4, 6.4), (0, 13.4), (0, 6.4),
        "姊妹书系统衔接：麦克风阵列物理前端 → 伪影抑制 / 生成式增强桥 → 全模态大模型",
    )

    # Top concrete tensor-flow ribbon across all 3 zones (10 s consistent duration!)
    draw_box(ax, 0.20, 5.90, 13.00, 0.36,
             "端到端张量流 (10 s)：M=4 同步麦 (4, 160000)  →  MVDR 线性波束 (1, 160000)  →  OA 回混 / GenSE  →  神经编码 12.5 Hz (125 帧 / 10 s)",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.9, fontsize=7.9, text_color=PALETTE["ink"], rounding=0.06, fontweight=600)

    # ---- Zone 1 (Left): Physical Array Linear Frontend ----
    draw_box(ax, 0.20, 1.38, 4.18, 4.38, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 5.30, 3.90, 0.36, "① 物理域：阵列线性前端（姊妹书主场）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Visual mechanism 1: M-mic ULA + MVDR Polar Beampattern
    draw_box(ax, 0.36, 3.86, 3.86, 1.32, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.07)
    ax.plot([0.54, 2.04], [4.20, 4.20], color=PALETTE["slate"], lw=1.7, zorder=4)
    for mx in np.linspace(0.66, 1.92, 4):
        ax.add_patch(Circle((mx, 4.20), 0.06, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.text(1.29, 3.98, "4 麦同源时钟 ULA", ha="center", va="center", fontsize=7.5, color=PALETTE["slate"], zorder=5)
    draw_arrow(ax, (0.64, 4.92), (1.02, 4.34), color=PALETTE["blue"], lw=1.45)
    ax.text(0.56, 4.96, r"目标 $\theta_0$", ha="left", va="bottom", fontsize=7.6, color=PALETTE["blue"], fontweight=600)
    draw_arrow(ax, (1.96, 4.90), (1.58, 4.34), color=PALETTE["rust"], lw=1.35, ls="--")
    ax.text(2.02, 4.95, r"干扰 $\theta_i$", ha="right", va="bottom", fontsize=7.6, color=PALETTE["rust"], fontweight=600)

    bcx, bcy = 3.24, 4.22
    ang = np.linspace(0, np.pi, 140)
    u_diff = np.cos(ang) - np.cos(np.deg2rad(115))
    resp = 0.12 + 0.54 * np.abs(np.sinc(1.85 * u_diff))
    bx = bcx + resp * np.cos(ang)
    by = bcy + resp * np.sin(ang)
    ax.add_patch(Arc((bcx, bcy), 1.32, 1.32, angle=0, theta1=0, theta2=180, color=PALETTE["line"], lw=0.75, ls=":", zorder=4))
    ax.plot([bcx - 0.70, bcx + 0.70], [bcy, bcy], color=PALETTE["line"], lw=0.75, zorder=4)
    ax.fill(bx, by, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.2, alpha=0.85, zorder=5)
    ax.plot([bcx, bcx + 0.68 * np.cos(np.deg2rad(115))], [bcy, bcy + 0.68 * np.sin(np.deg2rad(115))], color=PALETTE["blue"], lw=1.1, zorder=6)
    ax.plot([bcx, bcx + 0.64 * np.cos(np.deg2rad(42))], [bcy, bcy + 0.64 * np.sin(np.deg2rad(42))], color=PALETTE["rust"], lw=1.1, ls="--", zorder=6)
    ax.text(bcx - 0.36, bcy + 0.76, "主瓣=1", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(bcx + 0.58, bcy + 0.54, "零陷", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)
    ax.text(bcx, 3.98, "MVDR 方向图", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)

    draw_box(ax, 0.36, 2.94, 3.86, 0.68,
             "AEC 去回声 + WPE 线性去混响\n保目标相位结构，消除长混响拖尾",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.8)
    draw_box(ax, 0.36, 2.08, 3.86, 0.68,
             "MVDR 无失真波束成形\n" + r"$\mathbf{w}^H\mathbf{d}(\theta_0)=1$" + " · 零非线性失真",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.8)
    draw_box(ax, 0.36, 1.50, 3.86, 0.44,
             "输出：线性增强 " + r"$\hat{\mathbf{s}}$" + " 与原观测 " + r"$\mathbf{y}$",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.8, fontweight=600)

    draw_arrow(ax, (2.29, 3.84), (2.29, 3.64), color=PALETTE["blue"], lw=1.3)
    draw_arrow(ax, (2.29, 2.92), (2.29, 2.78), color=PALETTE["blue"], lw=1.3)
    draw_arrow(ax, (2.29, 2.06), (2.29, 1.96), color=PALETTE["teal"], lw=1.3)

    # ---- Zone 2 (Middle): Artifact-Control & Generative SE Bridge ----
    draw_box(ax, 4.72, 1.38, 4.50, 4.38, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.35, rounding=0.10)
    draw_box(ax, 4.86, 5.30, 4.22, 0.36, "② 衔接层：伪影抑制与生成式增强桥",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Iwamoto OPD stacked bar comparison
    draw_box(ax, 4.88, 4.14, 4.18, 1.04, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, rounding=0.07)
    ax.text(5.00, 5.01, "Iwamoto OPD 悖论（非线性伪影拉高 WER）", ha="left", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"], zorder=5)
    bx0 = 6.30
    ax.add_patch(Rectangle((bx0, 4.62), 0.32, 0.22, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.8, zorder=5))
    ax.add_patch(Rectangle((bx0 + 0.32, 4.62), 2.22, 0.22, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(bx0 - 0.10, 4.73, "激进掩码", ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(bx0 + 0.32 + 1.11, 4.73, "高处理伪影 → WER 飙升", ha="center", va="center", fontsize=7.5, color="#FFFFFF", fontweight=600, zorder=6)

    ax.add_patch(Rectangle((bx0, 4.28), 0.44, 0.22, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.8, zorder=5))
    ax.add_patch(Rectangle((bx0 + 0.44, 4.28), 0.36, 0.22, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.90, zorder=5))
    ax.text(bx0 - 0.10, 4.39, "OA / GenSE", ha="right", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.text(bx0 + 0.90, 4.39, "低伪影 · WER 下降", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Path A: Observation Adding with FIXED Ch15 Eq.(15-7) alpha direction!
    draw_box(ax, 4.88, 2.74, 4.18, 1.28, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, rounding=0.07)
    ax.text(6.97, 3.86, "路径 A：观测回混 OA（式 15-7，回混率 " + r"$\omega=1-\alpha$" + "）",
            ha="center", va="center", fontsize=7.7, fontweight=600, color=PALETTE["teal"], zorder=5)
    draw_box(ax, 5.02, 3.40, 1.14, 0.32, r"$\alpha\,\hat{\mathbf{s}}$ 增强", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.5, rounding=0.04, zorder=5)
    draw_box(ax, 5.02, 3.00, 1.14, 0.32, r"$(1-\alpha)\,\mathbf{y}$", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.5, rounding=0.04, zorder=5)
    ax.add_patch(Circle((6.54, 3.36), 0.16, facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=1.2, zorder=5))
    ax.text(6.54, 3.36, "+", ha="center", va="center", fontsize=10.0, fontweight=600, color=PALETTE["teal"], zorder=6)
    draw_arrow(ax, (6.18, 3.55), (6.37, 3.43), color=PALETTE["teal"], lw=1.15)
    draw_arrow(ax, (6.18, 3.16), (6.37, 3.29), color=PALETTE["blue"], lw=1.15)
    draw_arrow(ax, (6.72, 3.36), (6.96, 3.36), color=PALETTE["teal"], lw=1.25)
    draw_box(ax, 6.99, 3.12, 1.94, 0.48, r"$\hat{\mathbf{y}}=\alpha\hat{\mathbf{s}}+(1-\alpha)\mathbf{y}$",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.55, rounding=0.05, zorder=5)
    ax.text(6.97, 2.86, r"$\alpha\in[0,1]$：$\alpha\downarrow$ 抑伪影，$\alpha\uparrow$ 抑残余噪",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    # Path B: Generative SE
    draw_box(ax, 4.88, 1.50, 4.18, 1.12, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, rounding=0.07)
    ax.text(6.97, 2.46, "路径 B：生成式语音增强 (SELM / UniSE / Miipher-2)",
            ha="center", va="center", fontsize=7.7, fontweight=600, color=PALETTE["plum"], zorder=5)
    draw_box(ax, 5.02, 1.88, 1.00, 0.40, "带噪观测", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, fontsize=7.5, rounding=0.04, zorder=5)
    draw_box(ax, 6.28, 1.88, 1.38, 0.40, "潜空间去噪", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, fontsize=7.5, rounding=0.04, zorder=5)
    draw_box(ax, 7.92, 1.88, 1.00, 0.40, "洁净重合成", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.5, rounding=0.04, zorder=5)
    draw_arrow(ax, (6.04, 2.08), (6.25, 2.08), color=PALETTE["plum"], lw=1.2)
    draw_arrow(ax, (7.68, 2.08), (7.89, 2.08), color=PALETTE["teal"], lw=1.2)
    ax.text(6.97, 1.64, "借语料先验重构受损共振峰，零非线性削波",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    # ---- Zone 3 (Right): Neural Codec & Omni LM Domain ----
    draw_box(ax, 9.54, 1.38, 3.66, 4.38, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 9.68, 5.30, 3.38, 0.36, "③ 全模态大模型域（第 3～14 章）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 9.72, 4.02, 3.30, 1.12,
             "神经听觉编码 / 编解码\nWhisper / AuT · Mimi / Qwen\n帧率压缩至 6.25–12.5 Hz",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.8)
    draw_box(ax, 9.72, 2.74, 3.30, 1.06,
             "全模态语言模型主干\nASR / 说话人 / 情感推理\nThinker–Talker 全双工交互",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.8)
    draw_box(ax, 9.72, 1.50, 3.30, 1.02,
             "后端先验反哺前端\n说话人声纹引导目标提取\n语义先验修复强混响丢字",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8)

    draw_arrow(ax, (11.37, 3.99), (11.37, 3.82), color=PALETTE["teal"], lw=1.3)
    draw_arrow(ax, (11.37, 2.71), (11.37, 2.54), color=PALETTE["blue"], lw=1.3)

    # Forward zone arrows
    draw_arrow(ax, (4.41, 3.36), (4.69, 3.36), color=PALETTE["ink"], lw=1.65)
    draw_arrow(ax, (4.41, 2.08), (4.69, 2.08), color=PALETTE["ink"], lw=1.65)
    draw_arrow(ax, (9.25, 3.36), (9.51, 3.36), color=PALETTE["ink"], lw=1.65)
    draw_arrow(ax, (9.25, 2.08), (9.51, 2.08), color=PALETTE["ink"], lw=1.65)

    # Feedback highway in gutter y=1.18
    ax.plot([11.37, 11.37, 2.29], [1.47, 1.18, 1.18], color=PALETTE["blue"], lw=1.35, ls="--", zorder=4)
    draw_arrow(ax, (2.29, 1.18), (2.29, 1.47), color=PALETTE["blue"], lw=1.35, ls="--")
    draw_box(ax, 5.15, 1.05, 3.55, 0.25, "声纹 / 语义先验反馈引导目标提取",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=0.8, fontsize=7.5, text_color=PALETTE["blue"], rounding=0.05, zorder=5)

    # ---- Compact Bottom Warning Strip: < 5 ms Comb-Filter Wall ----
    draw_box(ax, 0.20, 0.14, 13.00, 0.80, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.15, rounding=0.08)
    ax.add_patch(Rectangle((0.36, 0.24), 2.86, 0.60, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.85, zorder=4))
    f_hz = np.linspace(0, 1000, 200)
    f_x = 0.44 + 2.70 * (f_hz / 1000.0)
    mag_10 = np.abs(1.0 + 0.85 * np.exp(-1j * 2 * np.pi * f_hz * 0.010)) / 1.85
    mag_2 = np.abs(1.0 + 0.35 * np.exp(-1j * 2 * np.pi * f_hz * 0.002)) / 1.35
    ax.plot(f_x, 0.29 + 0.28 * mag_10, color=PALETTE["rust"], lw=1.15, zorder=5)
    ax.plot(f_x, 0.29 + 0.28 * mag_2, color=PALETTE["teal"], lw=1.25, ls="--", zorder=5)
    ax.text(1.79, 0.76, "梳状滤波: 10 ms(红) vs 2 ms(绿)", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=6)

    ax.text(3.42, 0.72, "助听器示例预算 5 ms（见 §15.4）",
            ha="left", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"], zorder=5)
    ax.text(3.42, 0.37,
            "两路延迟差越大，凹口越密。将 80 ms 编解码器放在旁路，直通前端留出余量。",
            ha="left", va="center", fontsize=7.75, color=PALETTE["ink"], zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig130_concept_array_to_omni_bridge.png")


def make_fig131_concept_foa_so3_sing_sensing() -> Path:
    fig, ax = setup_canvas(
        (13.4, 6.2), (0, 13.4), (0, 6.2),
        r"FOA 一阶全景声 $\mathrm{SO}(3)$ 旋转等变 vs. SING 单麦微结构频谱凹口传感",
    )

    # ---- Left Panel (a): FOA 4-Channel 1st-Order AmbiX + 3D Sphere (phi, theta) + Wigner-D ----
    draw_box(ax, 0.18, 0.18, 6.56, 5.76, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.44, 6.24, 0.38,
             "(a) FOA 一阶全景声 · 4 通道一阶 (W, Y, Z, X) 与 SO(3) 无损旋转",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # (a-1) Enlarged 3D Unit Sphere S^2 with explicit (phi, theta) azimuth/elevation + SO(3) rotation!
    draw_box(ax, 0.34, 2.42, 2.94, 2.88, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, rounding=0.08)
    ax.text(1.81, 5.12, r"球面 $S^2$ 方向 $(\phi,\theta)$ 与 $\mathrm{SO}(3)$", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["blue"], zorder=5)

    scx, scy, sr = 1.78, 3.84, 0.80
    az, el = np.deg2rad(35.0), np.deg2rad(22.0)

    def proj3d(px: np.ndarray | float, py: np.ndarray | float, pz: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        u = -px * np.sin(az) + py * np.cos(az)
        v = -px * np.sin(el) * np.cos(az) - py * np.sin(el) * np.sin(az) + pz * np.cos(el)
        return scx + sr * u, scy + sr * v

    ax.add_patch(Circle((scx, scy), sr, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.1, alpha=0.50, zorder=4))
    phi_eq = np.linspace(0, 2 * np.pi, 180)
    xe, ye, ze = np.cos(phi_eq), np.sin(phi_eq), np.zeros_like(phi_eq)
    depth_e = xe * np.cos(el) * np.cos(az) + ye * np.cos(el) * np.sin(az)
    ue, ve = proj3d(xe, ye, ze)
    ax.plot(np.where(depth_e >= 0, ue, np.nan), np.where(depth_e >= 0, ve, np.nan), color=PALETTE["slate"], lw=0.95, alpha=0.8, zorder=5)
    ax.plot(np.where(depth_e < 0, ue, np.nan), np.where(depth_e < 0, ve, np.nan), color=PALETTE["slate"], lw=0.75, ls="--", alpha=0.4, zorder=4)

    for vec, lbl, off in [
        ((1.24, 0.0, 0.0), "+X", (-0.18, -0.20)),
        ((0.0, 1.24, 0.0), "+Y", (0.14, -0.04)),
        ((0.0, 0.0, 1.22), "+Z", (0.16, 0.00)),
    ]:
        px1, py1 = proj3d(*vec)
        draw_arrow(ax, (scx, scy), (px1, py1), color=PALETTE["slate"], lw=1.0, style="-|>,head_length=4.4,head_width=2.6", zorder=5)
        ax.text(px1 + off[0], py1 + off[1], lbl, ha="center", va="center", fontsize=7.6, color=PALETTE["slate"], zorder=6)

    # Source unit vector u with explicit azimuth phi (on XY plane) & elevation theta (from XY plane up to u)
    phi0, theta0 = np.deg2rad(22.0), np.deg2rad(42.0)
    u0 = np.array([np.cos(theta0) * np.cos(phi0), np.cos(theta0) * np.sin(phi0), np.sin(theta0)])
    u0_xy = np.array([np.cos(phi0), np.sin(phi0), 0.0])
    ang_r = np.deg2rad(54.0)
    Rz = np.array([[np.cos(ang_r), -np.sin(ang_r), 0.0], [np.sin(ang_r), np.cos(ang_r), 0.0], [0.0, 0.0, 1.0]])
    u1 = Rz @ u0

    p_u0 = proj3d(*u0)
    p_u0xy = proj3d(*u0_xy)
    p_u1 = proj3d(*u1)

    # Projection drop line & azimuth/elevation angle arcs
    ax.plot([scx, p_u0xy[0]], [scy, p_u0xy[1]], color=PALETTE["blue"], lw=0.95, ls=":", zorder=6)
    ax.plot([p_u0xy[0], p_u0[0]], [p_u0xy[1], p_u0[1]], color=PALETTE["blue"], lw=0.95, ls=":", zorder=6)
    # Azimuth arc phi from +X to u0_xy
    t_az = np.linspace(0, phi0, 24)
    ax_u, ax_v = proj3d(0.48 * np.cos(t_az), 0.48 * np.sin(t_az), np.zeros_like(t_az))
    ax.plot(ax_u, ax_v, color=PALETTE["plum"], lw=1.45, zorder=7)
    ax.text(ax_u[len(ax_u) // 2] + 0.10, ax_v[len(ax_v) // 2] - 0.22, r"$\phi$", ha="center", va="center", fontsize=8.0, color=PALETTE["plum"], fontweight=600, zorder=8)
    # Elevation arc theta from u0_xy to u0
    t_el = np.linspace(0, theta0, 24)
    el_u, el_v = proj3d(0.55 * np.cos(t_el) * np.cos(phi0), 0.55 * np.cos(t_el) * np.sin(phi0), 0.55 * np.sin(t_el))
    ax.plot(el_u, el_v, color=PALETTE["teal"], lw=1.45, zorder=7)
    ax.text(el_u[len(el_u) // 2] - 0.15, el_v[len(el_v) // 2] + 0.06, r"$\theta$", ha="center", va="center", fontsize=8.0, color=PALETTE["teal"], fontweight=600, zorder=8)

    draw_arrow(ax, (scx, scy), p_u0, color=PALETTE["blue"], lw=1.8, style="-|>,head_length=5.4,head_width=3.2", zorder=7)
    draw_arrow(ax, (scx, scy), p_u1, color=PALETTE["rust"], lw=1.8, style="-|>,head_length=5.4,head_width=3.2", zorder=7)
    ax.scatter([p_u0[0], p_u1[0]], [p_u0[1], p_u1[1]], s=24, color=[PALETTE["blue"], PALETTE["rust"]], zorder=8)
    ax.text(p_u0[0] - 0.18, p_u0[1] + 0.10, r"$\mathbf{u}$", ha="center", va="center", fontsize=8.4, color=PALETTE["blue"], fontweight=600, zorder=8)
    ax.text(p_u1[0] + 0.26, p_u1[1] + 0.08, r"$\mathbf{R}\mathbf{u}$", ha="center", va="center", fontsize=8.4, color=PALETTE["rust"], fontweight=600, zorder=8)

    ts = np.linspace(0.06, 0.92, 36)
    arc_pts = np.array([(1 - t) * u0 + t * u1 for t in ts])
    arc_pts /= np.linalg.norm(arc_pts, axis=1, keepdims=True)
    au, av = proj3d(arc_pts[:, 0], arc_pts[:, 1], arc_pts[:, 2])
    ax.plot(au, av, color=PALETTE["ochre"], lw=1.7, zorder=7)
    draw_arrow(ax, (au[-3], av[-3]), (au[-1], av[-1]), color=PALETTE["ochre"], lw=1.5, style="-|>,head_length=4.6,head_width=2.8", zorder=8)
    ax.text(au[len(au) // 2] + 0.02, av[len(av) // 2] + 0.15, r"$\mathbf{R}$", ha="center", va="center", fontsize=8.2, color=PALETTE["ochre"], fontweight=600, zorder=8)
    ax.text(1.81, 2.81, r"方位 $\phi$ · 俯仰 $\theta$", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=6)
    ax.text(1.81, 2.55, r"$\mathbf{u}=[\cos\theta\cos\phi,\ \cos\theta\sin\phi,\ \sin\theta]^\top$", ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=6)

    # (a-2) Top-Right: 4-Channel 1st-Order Spherical Harmonics (W, Y, Z, X)
    draw_box(ax, 3.44, 3.92, 3.14, 1.38, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(5.01, 5.10, "4 通道一阶 (W, Y, Z, X) · AmbiX", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["slate"], zorder=5)
    ly = 4.56
    ax.add_patch(Circle((3.84, ly), 0.22, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.1, zorder=5))
    ax.text(3.84, ly, "+", ha="center", va="center", fontsize=8.2, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(3.84, 4.10, "W (0)", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"])

    ax.add_patch(Ellipse((4.50, ly), 0.28, 0.19, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.add_patch(Ellipse((4.78, ly), 0.28, 0.19, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.0, zorder=5))
    ax.text(4.50, ly, "+", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=6)
    ax.text(4.78, ly, "-", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=6)
    ax.text(4.64, 4.10, "Y (1)", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"])

    ax.add_patch(Ellipse((5.42, ly + 0.12), 0.19, 0.25, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.add_patch(Ellipse((5.42, ly - 0.12), 0.19, 0.25, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.0, zorder=5))
    ax.text(5.42, ly + 0.12, "+", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)
    ax.text(5.42, ly - 0.12, "-", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=6)
    ax.text(5.42, 4.10, "Z (2)", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"])

    ax.add_patch(Ellipse((6.06, ly - 0.06), 0.25, 0.17, angle=35, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.add_patch(Ellipse((6.28, ly + 0.06), 0.25, 0.17, angle=35, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.0, zorder=5))
    ax.text(6.06, ly - 0.06, "+", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], zorder=6)
    ax.text(6.28, ly + 0.06, "-", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], zorder=6)
    ax.text(6.17, 4.10, "X (3)", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"])

    # (a-3) Enlarged Wigner-D 4x4 block-diagonal matrix (strictly distinguishing 4x4 D_AmbiX vs 3x3 D^(1))
    draw_box(ax, 3.44, 2.42, 3.14, 1.34, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.07)
    ax.text(5.01, 3.57, r"$\mathbf{b}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{b} = \mathrm{diag}(1, \mathbf{D}^{(1)}(\mathbf{R}))\mathbf{b}$",
            ha="center", va="center", fontsize=7.3, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.text(3.56, 2.94, "4×4 正交块对角阵\n转头无损校准",
            ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], linespacing=1.42, zorder=5)
    mx0, my0, mc = 5.06, 2.50, 0.215
    ax.add_patch(Rectangle((mx0, my0 + 3 * mc), mc, mc, facecolor=PALETTE["blue"], edgecolor="#FFFFFF", lw=0.9, zorder=5))
    ax.text(mx0 + mc / 2, my0 + 3.5 * mc, "1", ha="center", va="center", fontsize=7.4, color="#FFFFFF", fontweight=600, zorder=6)
    ax.add_patch(Rectangle((mx0 + mc, my0 + 3 * mc), 3 * mc, mc, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.8, zorder=5))
    ax.text(mx0 + 2.5 * mc, my0 + 3.5 * mc, "0", ha="center", va="center", fontsize=7.4, color=PALETTE["muted"], zorder=6)
    ax.add_patch(Rectangle((mx0, my0), mc, 3 * mc, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.8, zorder=5))
    ax.text(mx0 + 0.5 * mc, my0 + 1.5 * mc, "0", ha="center", va="center", fontsize=7.4, color=PALETTE["muted"], zorder=6)
    ax.add_patch(Rectangle((mx0 + mc, my0), 3 * mc, 3 * mc, facecolor=PALETTE["teal"], edgecolor="#FFFFFF", lw=1.0, alpha=0.88, zorder=5))
    ax.text(mx0 + 2.5 * mc, my0 + 1.5 * mc, r"$\mathbf{D}^{(1)}(\mathbf{R})$", ha="center", va="center", fontsize=7.3, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(mx0 + 4.0 * mc + 0.08, my0 + 3.5 * mc, "W", ha="left", va="center", fontsize=7.4, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(mx0 + 4.0 * mc + 0.08, my0 + 1.5 * mc, "YZX", ha="left", va="center", fontsize=7.4, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Bottom concise physics & deployment strip for FOA
    draw_box(ax, 0.34, 1.24, 6.24, 0.98,
             r"有功声强 $\vec{I}_a = \mathrm{Re}\{W_{\mathrm{FOA}}^*\vec{v}\}$  →  直达 $(\phi,\theta)$ 与扩散度 $\psi\in[0,1]$" + "\n"
             "Sci-Phi / Spatial-Omni：4 路 FOA 同步 ADC · 严防与旧 FuMa 混用",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.85)
    draw_box(ax, 0.34, 0.34, 6.24, 0.72,
             "工程边界：4 路同步 ADC · 强抗混响 · 适用会议室 / VR / 机器人",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.9, text_color=PALETTE["blue"], fontweight=600)

    # ---- Right Panel (b): SING Single Monaural Mic + Physical Microstructure ----
    draw_box(ax, 6.94, 0.18, 6.28, 5.76, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 7.10, 5.44, 5.96, 0.38,
             "(b) SING (2504.08907)：单麦物理微结构频谱凹口传感",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # (b-1) Asymmetric micro-cavity shell
    draw_box(ax, 7.10, 2.42, 2.66, 2.88, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, rounding=0.08)
    ax.text(8.43, 5.10, "单麦 + 非对称微腔壳", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["rust"])
    shell = Polygon([(7.66, 3.24), (9.08, 3.16), (9.32, 3.92), (8.72, 4.48), (7.80, 4.26)],
                    closed=True, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.35, zorder=4)
    ax.add_patch(shell)
    ax.plot([7.96, 8.32], [3.98, 4.14], color=PALETTE["ochre"], lw=1.3, zorder=5)
    ax.plot([8.68, 8.98], [3.74, 3.48], color=PALETTE["ochre"], lw=1.3, zorder=5)
    ax.add_patch(Circle((8.44, 3.80), 0.22, facecolor=PALETTE["rust"], edgecolor="#FFFFFF", lw=1.1, zorder=6))
    ax.text(8.44, 3.80, "Mic", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight=600, zorder=7)
    draw_arrow(ax, (7.18, 4.42), (7.72, 4.10), color=PALETTE["blue"], lw=1.5)
    ax.text(7.24, 4.54, r"$(\phi_1,\theta_1)$", fontsize=7.8, color=PALETTE["blue"], fontweight=600)
    draw_arrow(ax, (9.66, 4.32), (9.20, 4.02), color=PALETTE["teal"], lw=1.5)
    ax.text(9.64, 4.44, r"$(\phi_2,\theta_2)$", ha="right", fontsize=7.8, color=PALETTE["teal"], fontweight=600)
    ax.text(8.43, 2.68, "仅 1 路 ADC · 零多麦同步", ha="center", va="center", fontsize=7.7, color=PALETTE["rust"], fontweight=600)

    # (b-2) Enlarged Spectral Notch Transfer Function |H(phi, theta, f)| over 2–7.5 kHz!
    draw_box(ax, 9.96, 2.42, 3.10, 2.88, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, rounding=0.08)
    ax.text(11.51, 5.10, r"频谱凹口 $|H(\phi,\theta,f)|$", ha="center", va="center", fontsize=7.9, fontweight=600, color=PALETTE["plum"])
    px0, py0, pw, ph = 10.34, 2.98, 2.52, 1.82
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE["slate"], lw=0.95, zorder=4)
    for gy in [0.33, 0.67]:
        ax.plot([px0, px0 + pw], [py0 + gy * ph, py0 + gy * ph], color=PALETTE["line"], lw=0.6, ls=":", zorder=4)
    t_norm = np.linspace(0, 1, 140)
    fx = px0 + pw * t_norm
    y_th1 = py0 + ph * (0.90 - 0.56 * np.exp(-((t_norm - 0.28) / 0.065) ** 2) - 0.30 * np.exp(-((t_norm - 0.78) / 0.07) ** 2))
    y_th2 = py0 + ph * (0.68 - 0.44 * np.exp(-((t_norm - 0.60) / 0.065) ** 2) - 0.24 * np.exp(-((t_norm - 0.16) / 0.06) ** 2))
    ax.plot(fx, y_th1, color=PALETTE["blue"], lw=1.6, zorder=5)
    ax.plot(fx, y_th2, color=PALETTE["teal"], lw=1.6, ls="--", zorder=5)
    ax.plot([px0 + 0.28 * pw] * 2, [py0 + 0.28, py0 + 0.34 * ph], color=PALETTE["blue"], lw=0.9, ls=":", zorder=5)
    ax.plot([px0 + 0.60 * pw] * 2, [py0 + 0.28, py0 + 0.24 * ph], color=PALETTE["teal"], lw=0.9, ls=":", zorder=5)
    notch_bbox = {"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.96}
    ax.text(px0 + 0.28 * pw, py0 + 0.05, r"$f(\phi_1)$", ha="center", va="bottom", fontsize=7.5, color=PALETTE["blue"], fontweight=600, zorder=6, bbox=notch_bbox)
    ax.text(px0 + 0.60 * pw, py0 + 0.05, r"$f(\phi_2)$", ha="center", va="bottom", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6, bbox=notch_bbox)
    ax.text(px0 - 0.09, py0 + 0.52 * ph, "dB", ha="right", va="center", fontsize=7.5, color=PALETTE["muted"], rotation=90)
    ax.text(px0 + pw / 2, 2.66, "频率 f : 2–7.5 kHz 宽带凹口", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], fontweight=600)

    draw_arrow(ax, (9.78, 3.86), (9.94, 3.86), color=PALETTE["ink"], lw=1.35)

    # Bottom concise decoding & deployment strip for SING
    draw_box(ax, 7.10, 1.24, 5.96, 0.98,
             "单通道梅尔谱 → Whisper + LLM 联合解码 [语义转写] + " + r"$(\phi,\theta)$" + "\n"
             "仿人耳廓 HRTF：高频微腔谐振将 3D 方向折叠进单通道频谱",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=7.85)
    draw_arrow(ax, (11.51, 2.39), (11.51, 2.24), color=PALETTE["plum"], lw=1.4)

    draw_box(ax, 7.10, 0.34, 5.96, 0.72,
             "工程边界：须保留 2–7.5 kHz 高频（忌 HFP 窄带）· 适用耳机 / 眼镜",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.9, text_color=PALETTE["rust"], fontweight=600)

    return save_concept_png(fig, FIG_DIR / "fig131_concept_foa_so3_sing_sensing.png")


# ---------------------------------------------------------------------------
# Chapter 16 Concept Diagrams: fig132 .. fig133
# ---------------------------------------------------------------------------

def make_fig132_concept_continuous_lm_calm_vibevoice() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.2), (0, 13.6), (0, 6.2),
        "范式 F 无 Tokenizer 连续潜空间双架构对照：Kyutai CALM vs. Microsoft VibeVoice",
    )

    # ---- Left Panel (a): Kyutai CALM / Pocket-TTS ----
    draw_box(ax, 0.18, 0.22, 6.50, 5.66, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 5.38, 6.18, 0.38,
             "(a) Kyutai CALM / Pocket-TTS：12.5 Hz 连续 Mimi-VAE + LSD 单步",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top architecture flow (compact <= 3 lines, >= 7.8 pt)
    draw_box(ax, 0.36, 4.30, 1.76, 0.92,
             "24 kHz 波形\n→ 连续 Mimi-VAE\n12.5 Hz（去 RVQ）",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8)
    draw_box(ax, 2.46, 4.30, 1.82, 0.92,
             "连续自回归 LM\n输入 " + r"$\mathbf{z}_t$" + " + 文本\n输出隐态 " + r"$\mathbf{h}_t$",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=7.8)
    draw_box(ax, 4.62, 4.30, 1.88, 0.92,
             "LSD 单步流映射头\n" + r"$N_{\mathrm{FE}} = 1$" + " 直达\n采样 " + r"$\hat{\mathbf{z}}_{t+1}$",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.8)
    draw_arrow(ax, (2.15, 4.76), (2.43, 4.76), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (4.31, 4.76), (4.59, 4.76), color=PALETTE["rust"], lw=1.45)

    # Enlarged Visual Proof 1: Bimodal Density vs MSE Blur (generous EN clearance!)
    draw_box(ax, 0.36, 1.24, 2.98, 2.84, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, rounding=0.08)
    ax.text(1.85, 3.88, "为何拒绝 MSE 改用流采样？", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["blue"], zorder=5)
    gx0, gy0, gw, gh = 0.54, 1.74, 2.62, 1.28
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color=PALETTE["slate"], lw=0.95, zorder=4)
    xs = np.linspace(-2.5, 2.5, 160)
    pdf = 0.86 * np.exp(-((xs + 1.12) / 0.48) ** 2) + 0.78 * np.exp(-((xs - 1.12) / 0.50) ** 2)
    px = gx0 + gw * (xs + 2.5) / 5.0
    py = gy0 + gh * pdf
    ax.fill_between(px, gy0, py, color=TINTS["blue"], alpha=0.82, zorder=4)
    ax.plot(px, py, color=PALETTE["blue"], lw=1.6, zorder=5)
    mse_x = gx0 + gw * 0.50
    ax.plot([mse_x, mse_x], [gy0, gy0 + 1.18 * gh], color=PALETTE["rust"], lw=1.25, ls="--", zorder=6)
    ax.scatter([mse_x], [gy0 + 0.08 * gh], s=36, color=PALETTE["rust"], marker="x", lw=2.0, zorder=7)
    ax.text(mse_x, gy0 + 1.24 * gh, "MSE 均值 (谷底嗡鸣)", ha="center", va="bottom", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=7)
    m1_x = gx0 + gw * (-1.12 + 2.5) / 5.0
    m2_x = gx0 + gw * (1.12 + 2.5) / 5.0
    ax.scatter([m1_x, m2_x], [gy0 + 0.86 * gh, gy0 + 0.78 * gh], s=34, color=PALETTE["teal"], zorder=7)
    ax.text(m1_x, gy0 + 0.96 * gh, "峰态 1", ha="center", va="bottom", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(m2_x, gy0 + 0.88 * gh, "峰态 2", ha="center", va="bottom", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(1.85, 1.44, r"多峰 $p(\mathbf{z}_{t+1}\mid\mathbf{h}_t)$ 须分布采样", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)

    # Enlarged Visual Proof 2: Multi-step ODE vs LSD 1-step (huge vertical gap, ZERO arrow overlap!)
    draw_box(ax, 3.52, 1.24, 2.98, 2.84, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, rounding=0.08)
    ax.text(5.01, 3.88, r"LSD 蒸馏：$N_{\mathrm{FE}} = 16 \to 1$ 步", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"], zorder=5)
    p_eps = (3.96, 2.38)
    p_z = (6.10, 2.96)
    t_ode = np.linspace(0, 1, 50)
    ox = p_eps[0] + (p_z[0] - p_eps[0]) * t_ode
    oy = p_eps[1] + (p_z[1] - p_eps[1]) * t_ode + 0.48 * np.sin(np.pi * t_ode)
    ax.plot(ox, oy, color=PALETTE["slate"], lw=1.4, ls="--", zorder=5)
    ax.scatter(ox[4::8], oy[4::8], s=20, color=PALETTE["slate"], zorder=6)
    ax.text(4.94, 3.30, r"多步 ODE ($N_{\mathrm{FE}}=16$)", ha="center", va="bottom", fontsize=7.6, color=PALETTE["slate"], zorder=6)
    draw_arrow(ax, p_eps, p_z, color=PALETTE["rust"], lw=2.3, style="-|>,head_length=6.6,head_width=4.0", zorder=7)
    ax.scatter([p_eps[0], p_z[0]], [p_eps[1], p_z[1]], s=36, color=[PALETTE["slate"], PALETTE["teal"]], zorder=8)
    ax.text(p_eps[0], p_eps[1] - 0.16, r"$\boldsymbol{\epsilon}\sim\mathcal{N}(0,\mathbf{I})$", ha="center", va="top", fontsize=7.6, color=PALETTE["slate"], zorder=7)
    ax.text(p_z[0], p_z[1] + 0.16, r"$\hat{\mathbf{z}}_{t+1}$", ha="center", va="bottom", fontsize=8.2, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(5.26, 1.82, r"LSD 单步直达 ($N_{\mathrm{FE}}=1$)", ha="center", va="center", fontsize=7.7, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(5.01, 1.44, "消除步进延迟墙 · 适合端侧实时", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=5)

    draw_box(ax, 0.36, 0.38, 6.14, 0.68,
             "因果流式连续解码 → 24 kHz 实时发声 · 消除离散 RVQ 量化上限",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.95, text_color=PALETTE["teal"], fontweight=600)

    # ---- Right Panel (b): Microsoft VibeVoice ----
    draw_box(ax, 6.92, 0.22, 6.50, 5.66, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 7.08, 5.38, 6.18, 0.38,
             "(b) Microsoft VibeVoice：7.5 Hz 双路 σ-VAE + 4 层流式扩散头",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top dual-encoder flow
    draw_box(ax, 7.10, 4.80, 1.84, 0.44, "语义编码 7.5 Hz", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.75, fontweight=600)
    draw_box(ax, 7.10, 4.28, 1.84, 0.44, r"声学 $\sigma$-VAE 7.5 Hz", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.95, fontsize=7.75, fontweight=600)
    draw_box(ax, 9.26, 4.30, 1.82, 0.92,
             "Qwen2.5 主干\n双路潜态 + 脚本\n90 min 超长上下文",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.8)
    draw_box(ax, 11.40, 4.30, 1.84, 0.92,
             "4 层轻量扩散头\nNext-Token Diff\n预测多峰 " + r"$\mathbf{z}_t$",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=7.8)
    draw_arrow(ax, (8.97, 5.02), (9.23, 4.90), color=PALETTE["blue"], lw=1.3)
    draw_arrow(ax, (8.97, 4.50), (9.23, 4.62), color=PALETTE["ochre"], lw=1.3)
    draw_arrow(ax, (11.11, 4.76), (11.37, 4.76), color=PALETTE["plum"], lw=1.45)

    # Enlarged Visual Proof 3: 90-min Frame Budget Bars (ample space for EN!)
    draw_box(ax, 7.10, 1.24, 3.16, 2.84, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.08)
    ax.text(8.68, 3.88, "90 min 播客帧长压缩对比", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["teal"], zorder=5)
    bar_x0 = 7.98
    bar_max_w = 2.08
    x_64k = bar_x0 + bar_max_w * (64.0 / 270.0)
    ax.plot([x_64k, x_64k], [1.74, 3.58], color=PALETTE["rust"], lw=1.25, ls="--", zorder=5)
    ax.text(x_64k + 0.06, 1.50, "64K 窗口上限", ha="left", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=6)
    bars = [
        (3.14, "50 Hz", 270.0, "270k", PALETTE["slate"]),
        (2.54, "12.5 Hz", 67.5, "67.5k", PALETTE["blue"]),
        (1.94, "7.5 Hz", 40.5, "40.5k (入窗)", PALETTE["teal"]),
    ]
    for by, blbl, val, vtxt, bcol in bars:
        bw = bar_max_w * (val / 270.0)
        ax.add_patch(Rectangle((bar_x0, by), bw, 0.34, facecolor=bcol, edgecolor="none", alpha=0.88, zorder=5))
        ax.text(bar_x0 - 0.08, by + 0.17, blbl, ha="right", va="center", fontsize=7.6, color=PALETTE["ink"], fontweight=600, zorder=6)
        if val > 150:
            ax.text(bar_x0 + bw - 0.10, by + 0.17, vtxt, ha="right", va="center", fontsize=7.6, color="#FFFFFF", fontweight=600, zorder=6)
        else:
            tx_bar = max(bar_x0 + bw + 0.08, x_64k + 0.08)
            ax.text(tx_bar, by + 0.17, vtxt, ha="left", va="center", fontsize=7.6, color=bcol, fontweight=600, zorder=6)

    # Enlarged Visual Proof 4: sigma-VAE Variance Stability vs Vanilla VAE Collapse
    draw_box(ax, 10.42, 1.24, 2.82, 2.84, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, rounding=0.08)
    ax.text(11.83, 3.88, r"$\sigma$-VAE 稳方差防塌缩", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["ochre"], zorder=5)
    sx0, sy0, sw, sh = 10.84, 2.02, 2.18, 1.42
    ax.plot([sx0, sx0, sx0 + sw], [sy0 + sh, sy0, sy0], color=PALETTE["slate"], lw=0.95, zorder=4)
    ts_v = np.linspace(0, 1, 80)
    y_van = sy0 + sh * (0.76 * np.exp(-2.8 * ts_v) + 0.08)
    y_sig = sy0 + sh * (0.72 + 0.03 * np.sin(9 * ts_v))
    ax.plot(sx0 + sw * ts_v, y_van, color=PALETTE["rust"], lw=1.55, ls="--", zorder=5)
    ax.plot(sx0 + sw * ts_v, y_sig, color=PALETTE["teal"], lw=1.75, zorder=5)
    ax.text(sx0 + sw - 0.04, sy0 + 0.84 * sh, r"$\sigma$-VAE 稳态", ha="right", va="bottom", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(sx0 + sw - 0.04, sy0 + 0.36 * sh, "普通 VAE 塌缩", ha="right", va="bottom", fontsize=7.6, color=PALETTE["rust"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.92), zorder=7)
    ax.text(sx0 + sw / 2.0, 1.80, "训练步数", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=6)
    ax.text(10.60, sy0 + sh / 2.0, r"标准差 $\sigma_\phi$", ha="center", va="center", rotation=90, fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=6)
    ax.text(11.83, 1.44, r"固定先验 $\sigma$ 抑自回归漂移", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=5)

    draw_box(ax, 7.10, 0.38, 6.14, 0.68,
             "单窗生成 90 min 4 人播客 · 轻扩散头低开销（对比自回归 MELLE）",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.95, text_color=PALETTE["teal"], fontweight=600)

    return save_concept_png(fig, FIG_DIR / "fig132_concept_continuous_lm_calm_vibevoice.png")


def make_fig133_concept_discrete_diffusion_diffa() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.8), (0, 13.6), (0, 6.8),
        "吸收态离散扩散三阶演进：① DIFFA-2 并行解蔽  →  ② LLaDA-TTS 原位填空  →  ③ 块扩散流式 KV",
    )

    # ---- Band 1 (Top): DIFFA-2 Absorbing [MASK] Parallel Unmasking Lattice (tau = 1 -> 0) + VRPO ----
    draw_box(ax, 0.18, 4.44, 13.24, 2.16, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 6.14, 12.92, 0.34,
             r"① 全句双向并行解蔽：DIFFA-2 吸收态 [MASK] 网格（掩码时间 $\tau_{\mathrm{mask}}: 1\to 0$，序列位 $y_1\dots y_6$）+ VRPO",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.36, 4.78, 2.02, 1.22,
             "双路音频适配器\n语义 + 声学分支\n拼接提示 " + r"$\mathbf{p}_0$",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.7)

    # STAR VISUAL: 4-step x 6-pos [MASK]-to-Token Absorbing Unmasking Lattice (using tau, NEVER t!)
    draw_box(ax, 2.66, 4.78, 4.96, 1.22, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, rounding=0.07)
    ax.text(5.14, 5.86, r"吸收态 $\mathbf{Q}_{\mathrm{abs}}$：高置信并行解蔽（[M] 一旦解蔽即锁定）",
            ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["teal"], zorder=5)
    lattice_rows = [
        (r"$\tau_{\mathrm{mask}}=1.0$", [("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0), ("[M]", 0)]),
        (r"$\tau_{\mathrm{mask}}=0.6$", [("[M]", 0), (r"$y_2$", 1), ("[M]", 0), ("[M]", 0), (r"$y_5$", 1), ("[M]", 0)]),
        (r"$\tau_{\mathrm{mask}}=0.2$", [(r"$y_1$", 1), (r"$y_2$", 2), (r"$y_3$", 1), ("[M]", 0), (r"$y_5$", 2), (r"$y_6$", 1)]),
        (r"$\tau_{\mathrm{mask}}=0.0$", [(r"$y_1$", 2), (r"$y_2$", 2), (r"$y_3$", 2), (r"$y_4$", 1), (r"$y_5$", 2), (r"$y_6$", 2)]),
    ]
    lx0, ly_top = 3.96, 5.54
    cw, ch, cx_gap, cy_gap = 0.51, 0.18, 0.075, 0.045
    for r_idx, (t_lbl, cells) in enumerate(lattice_rows):
        ry = ly_top - r_idx * (ch + cy_gap)
        ax.text(lx0 - 0.10, ry + ch / 2, t_lbl, ha="right", va="center", fontsize=7.5, color=PALETTE["slate"], fontweight=600, zorder=5)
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
                    fontsize=7.5, color=tc, fontweight=600 if state > 0 else "normal", zorder=6)
    draw_arrow(ax, (2.82, 5.66), (2.82, 4.92), color=PALETTE["teal"], lw=1.25, style="-|>,head_length=4.5,head_width=2.6", zorder=5)

    draw_box(ax, 7.90, 4.78, 2.38, 1.22,
             "双向 LLaDA 主干\n全注意力读 " + r"$\mathbf{p}_0$" + "\n与全部已解蔽位",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.7)
    draw_box(ax, 10.56, 4.78, 2.68, 1.22,
             "VRPO 偏好对齐\n对偶采样估 " + r"$\Delta\widehat{\mathrm{ELBO}}$" + "\n大幅压低梯度方差",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.7)

    draw_arrow(ax, (2.41, 5.39), (2.63, 5.39), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (7.65, 5.39), (7.87, 5.39), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (10.31, 5.39), (10.53, 5.39), color=PALETTE["rust"], lw=1.35)
    # Feedback line in clean gutter y=4.56
    ax.plot([11.90, 11.90, 9.09], [4.75, 4.56, 4.56], color=PALETTE["rust"], lw=1.25, ls="--", zorder=4)
    draw_arrow(ax, (9.09, 4.56), (9.09, 4.75), color=PALETTE["rust"], lw=1.25, ls="--")
    draw_box(ax, 9.52, 4.46, 2.04, 0.22, r"回传 $\nabla_\theta\Delta\widehat{\mathrm{ELBO}}$",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.7, fontsize=7.5, text_color=PALETTE["rust"], rounding=0.04, zorder=5)

    # ---- Band 2 (Middle): LLaDA-TTS Bidirectional Infilling ----
    draw_box(ax, 0.18, 2.36, 13.24, 1.90, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 3.80, 12.92, 0.34,
             "② 冻结左右语境原位填空：LLaDA-TTS / Omni-Diffusion（自回归模型无法天然观测右侧）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Prefix
    draw_box(ax, 0.36, 2.52, 3.16, 1.14, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(1.94, 3.48, "冻结左文 Prefix（音色锁定）", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["slate"], zorder=5)
    for k, tok in enumerate(["明天", "上午", "会议", "改为"]):
        draw_box(ax, 0.48 + k * 0.74, 2.74, 0.66, 0.46, tok, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, fontsize=7.6, rounding=0.04, zorder=5)

    # Masked Infill Span
    draw_box(ax, 3.84, 2.52, 3.92, 1.14, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, ls="--", rounding=0.07)
    ax.text(5.80, 3.48, "编辑区 [M] 双向并行解蔽", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["ochre"], zorder=5)
    for k, (mtok, ntok) in enumerate([("[M]", "下午"), ("[M]", "三点"), ("[M]", "准时"), ("[M]", "开始")]):
        tx = 3.98 + k * 0.92
        draw_box(ax, tx, 3.04, 0.80, 0.27, mtok, fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.8, ls="--", fontsize=7.5, text_color=PALETTE["ochre"], rounding=0.03, zorder=5)
        draw_box(ax, tx, 2.60, 0.80, 0.29, ntok, fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.6, text_color=PALETTE["teal"], fontweight=600, rounding=0.03, zorder=5)
        draw_arrow(ax, (tx + 0.40, 3.02), (tx + 0.40, 2.91), color=PALETTE["ochre"], lw=1.0, style="-|>,head_length=3.6,head_width=2.2", zorder=6)

    # Suffix
    draw_box(ax, 8.08, 2.52, 3.16, 1.14, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95, rounding=0.07)
    ax.text(9.66, 3.48, "冻结右文 Suffix（韵律衔接）", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["slate"], zorder=5)
    for k, tok in enumerate(["在", "三号", "会议室", "举行"]):
        draw_box(ax, 8.20 + k * 0.74, 2.74, 0.66, 0.46, tok, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, fontsize=7.5, rounding=0.04, zorder=5)

    draw_box(ax, 11.54, 2.52, 1.72, 1.14,
             "无缝原位编辑\n承接左右音色\n零边界变调",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.65, fontweight=600)

    draw_arrow(ax, (3.55, 3.09), (3.81, 3.09), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (8.05, 3.09), (7.79, 3.09), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (11.27, 3.09), (11.51, 3.09), color=PALETTE["teal"], lw=1.45)

    # ---- Band 3 (Bottom): Block Diffusion Causal KV Cache (token indices a_1..a_8, NO t collision!) ----
    draw_box(ax, 0.18, 0.18, 13.24, 2.00, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 1.72, 12.92, 0.34,
             "③ 块扩散流式化（Block Diffusion）：块间因果 KV 缓存 + 块内双向并行解蔽",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # 3x3 Block Attention Matrix
    bx0, by0 = 0.96, 0.30
    cell = 0.40
    labels_b = [r"$B_1$", r"$B_2$", r"$B_3$"]
    for r in range(3):
        ax.text(bx0 - 0.12, by0 + (2 - r) * cell + cell * 0.46, f"Q:{labels_b[r]}", ha="right", va="center", fontsize=7.6, color=PALETTE["ink"])
        ax.text(bx0 + r * cell + cell * 0.46, by0 + 3 * cell + 0.04, f"K:{labels_b[r]}", ha="center", va="bottom", fontsize=7.6, color=PALETTE["ink"])
        for c in range(3):
            if c < r:
                fc, ec, sym, tc = TINTS["blue"], PALETTE["blue"], "KV", PALETTE["blue"]
            elif c == r:
                fc, ec, sym, tc = TINTS["plum"], PALETTE["plum"], "双向", PALETTE["plum"]
            else:
                fc, ec, sym, tc = "#EAE6DD", "#BDB6A8", r"$-\infty$", PALETTE["muted"]
            ax.add_patch(Rectangle((bx0 + c * cell, by0 + (2 - r) * cell), cell * 0.92, cell * 0.92,
                                   facecolor=fc, edgecolor=ec, lw=0.95, zorder=4))
            ax.text(bx0 + c * cell + cell * 0.46, by0 + (2 - r) * cell + cell * 0.46, sym,
                    ha="center", va="center", fontsize=7.5, color=tc, fontweight=600 if c <= r else "normal", zorder=5)

    # Block B1 locked tokens a_1..a_4
    draw_box(ax, 2.58, 0.32, 3.22, 1.28, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.07)
    ax.text(4.19, 1.42, r"块 $B_1$（已解蔽 · 写入 KV 缓存）", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["blue"], zorder=5)
    for k in range(4):
        draw_box(ax, 2.74 + k * 0.74, 0.84, 0.64, 0.38, rf"$a_{k+1}$", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.8, text_color=PALETTE["blue"], fontweight=600, rounding=0.04, zorder=5)
    ax.text(4.19, 0.54, "立即送声码器流式播发首包", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    # Block B2 active unmasking tokens a_5, [M], a_7, [M]
    draw_box(ax, 6.14, 0.32, 3.38, 1.28, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, rounding=0.07)
    ax.text(7.83, 1.42, r"块 $B_2$（块内并行去噪 · 读 $B_1$ KV）", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["plum"], zorder=5)
    for k, (tok, is_m) in enumerate([(r"$a_5$", False), ("[M]", True), (r"$a_7$", False), ("[M]", True)]):
        draw_box(ax, 6.32 + k * 0.78, 0.84, 0.66, 0.38, tok,
                 fc="#FFFFFF" if not is_m else TINTS["ochre"],
                 ec=PALETTE["plum"] if not is_m else PALETTE["ochre"],
                 lw=0.95, ls="--" if is_m else "-", fontsize=7.8,
                 text_color=PALETTE["plum"] if not is_m else PALETTE["ochre"], fontweight=600, rounding=0.04, zorder=5)
    ax.text(7.83, 0.54, r"禁止偷看未来块 $B_3$（$-\infty$ 掩码）", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    draw_box(ax, 9.86, 0.32, 3.38, 1.28,
             "流式化核心收益\n块间复用 KV + 块内多步并行\n首包延迟 TTFA 压至单块时长",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.75, fontweight=600)

    draw_arrow(ax, (5.83, 0.96), (6.11, 0.96), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (9.55, 0.96), (9.83, 0.96), color=PALETTE["plum"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig133_concept_discrete_diffusion_diffa.png")


def make_fig134_concept_audio_attack_defense_stack() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.6), (0, 13.6), (0, 6.6),
        "自底向上音频信号流四层攻击面与纵深多模态防御栈（匹配 §17.1 信号层级）",
    )

    # Far-left upward signal-flow spine (strictly bottom-to-top matching Ch 17 L33!)
    draw_box(ax, 0.16, 0.24, 0.56, 5.96, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, rounding=0.08)
    draw_arrow(ax, (0.44, 0.62), (0.44, 5.82), color=PALETTE["blue"], lw=2.2, style="-|>,head_length=7.0,head_width=4.2", zorder=6)
    ax.text(0.44, 3.22, "自底向上信号流", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["blue"],
            rotation=90, bbox=dict(boxstyle="round,pad=0.14", fc=TINTS["slate"], ec="none"), zorder=7)

    # Three main columns: Threat | Visual Mechanism | Defense
    draw_box(ax, 0.90, 0.24, 4.70, 5.96, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.3, rounding=0.10)
    draw_box(ax, 1.04, 5.72, 4.42, 0.36, "威胁侧：四层音频攻击向量",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 5.82, 0.24, 2.74, 5.96, "", fc="#FFFFFF", ec=PALETTE["line"], lw=1.0, ls="--", rounding=0.10)
    draw_box(ax, 5.94, 5.72, 2.50, 0.36, "物理 / 指标机制可视化",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 8.78, 0.24, 4.64, 5.96, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 8.92, 5.72, 4.36, 0.36, "防御侧：四层纵深安全防线",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Strictly ordered TOP (Layer 4: Semantic Dialogue) down to BOTTOM (Layer 1: Waveform Physical)!
    row_ys = [4.42, 3.08, 1.74, 0.40]
    row_h = 1.16

    layers = [
        ("L4 语义对话层 · 叙事越狱 (VoiceJailbreak)",
         "虚构角色 + 副语言韵律绕过文本对齐\nGPT-4o 越狱率由 3.3% 飙升至 77.8%",
         "防线 4 · 声学安全 RL + 双端护栏",
         "AudioGuard / ContentGuard 跨模态拒答\n音频特征与文本策略协同拦截",
         TINTS["rust"], PALETTE["rust"], TINTS["blue"], PALETTE["blue"]),
        ("L3 帧级真伪层 · 局部拼接伪造 (Partial Spoof)",
         "仅篡改真录音中 1–2 个数字 / 否定词\n整句分类器在局部篡改下严重漏报",
         "防线 3 · 毫秒级时间定位 (TFL)",
         "BAM / LOCO / SAL 框定伪造边界 (tIoU)\n强制跨未知 Codec 留出评测",
         TINTS["plum"], PALETTE["plum"], TINTS["ochre"], PALETTE["ochre"]),
        ("L2 编解码潜空间 · 转码洗白与盗录",
         "经低码率 Codec / 变速重编码音频\n普通后置波形水印易被量化抹平",
         "防线 2 · 神经指纹与内生水印",
         "PeakNetFP 星座锚点抗变速与重编码\n叠加潜空间内生水印 + C2PA 签名",
         TINTS["slate"], PALETTE["slate"], TINTS["plum"], PALETTE["plum"]),
        ("L1 波形物理层 · 梯度扰动 + 环境音注入",
         r"AdvWave 叠加微扰 $\delta(t)$ 劫持编码器" + "\n背景并发人声 / 环境音跨模态注入",
         "防线 1 · 前端净化与隐态安全转向",
         "谱域平滑 / 扩散净化 + SoundGuard\nAudioSAE 字典钳制 + SARSteer 转向",
         TINTS["ochre"], PALETTE["ochre"], TINTS["teal"], PALETTE["teal"]),
    ]

    for idx, ry in enumerate(row_ys):
        ahead, abody, dhead, dbody, afc, aec, dfc, dec = layers[idx]
        draw_box(ax, 1.04, ry, 4.42, row_h, "", fc=afc, ec=aec, lw=1.05, rounding=0.07)
        ax.text(1.18, ry + row_h - 0.22, ahead, ha="left", va="center", fontsize=7.8, fontweight=600, color=aec, zorder=5)
        ax.text(1.18, ry + row_h - 0.44, abody, ha="left", va="top", fontsize=7.55, color=PALETTE["ink"], linespacing=1.38, zorder=5)

        draw_box(ax, 8.92, ry, 4.36, row_h, "", fc=dfc, ec=dec, lw=1.05, rounding=0.07)
        ax.text(9.06, ry + row_h - 0.22, dhead, ha="left", va="center", fontsize=7.8, fontweight=600, color=dec, zorder=5)
        ax.text(9.06, ry + row_h - 0.44, dbody, ha="left", va="top", fontsize=7.55, color=PALETTE["ink"], linespacing=1.38, zorder=5)

        cy = ry + row_h / 2
        draw_arrow(ax, (5.58, cy), (5.88, cy), color=aec, lw=1.45, style="-|>,head_length=5.0,head_width=3.0")
        draw_arrow(ax, (8.50, cy), (8.80, cy), color=dec, lw=1.45, style="-|>,head_length=5.0,head_width=3.0")

    # ---- Center Visual Glyphs (strictly aligned to L4, L3, L2, L1 top-to-bottom) ----
    # L4 (Top): VoiceJailbreak 3.3% -> 77.8% bar chart
    y4 = row_ys[0]
    draw_box(ax, 5.94, y4 + 0.06, 2.50, 1.04, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=0.9, rounding=0.06)
    ax.text(7.19, y4 + 0.94, "GPT-4o 越狱率跃升", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["rust"], zorder=5)
    ax.add_patch(Rectangle((6.56, y4 + 0.56), 0.14, 0.20, facecolor=PALETTE["blue"], edgecolor="none", zorder=5))
    ax.text(6.48, y4 + 0.66, "文本", ha="right", va="center", fontsize=7.5, color=PALETTE["slate"], zorder=5)
    ax.text(6.78, y4 + 0.66, "3.3%", ha="left", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight=600, zorder=5)
    ax.add_patch(Rectangle((6.56, y4 + 0.22), 1.12, 0.20, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(6.48, y4 + 0.32, "语音", ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(7.74, y4 + 0.32, "77.8%", ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=5)

    # L3: Partial Spoof Temporal Boundary (tIoU)
    y3 = row_ys[1]
    draw_box(ax, 5.94, y3 + 0.06, 2.50, 1.04, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=0.9, rounding=0.06)
    ax.text(7.19, y3 + 0.94, "局部伪造框定 (tIoU)", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["plum"], zorder=5)
    ax.add_patch(Rectangle((6.08, y3 + 0.48), 0.68, 0.28, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.85, zorder=5))
    ax.add_patch(Rectangle((6.76, y3 + 0.48), 0.78, 0.28, facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.05, zorder=6))
    ax.add_patch(Rectangle((7.54, y3 + 0.48), 0.76, 0.28, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.85, zorder=5))
    ax.text(6.42, y3 + 0.62, "真", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(7.15, y3 + 0.62, "伪造", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(7.92, y3 + 0.62, "真", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.plot([6.76, 6.76, 7.54, 7.54], [y3 + 0.43, y3 + 0.34, y3 + 0.34, y3 + 0.43], color=PALETTE["plum"], lw=1.1, zorder=6)
    ax.text(7.15, y3 + 0.19, "毫秒起止边界", ha="center", va="center", fontsize=7.5, color=PALETTE["plum"], zorder=6)

    # L2: PeakNetFP Constellation Landmarks
    y2 = row_ys[2]
    draw_box(ax, 5.94, y2 + 0.06, 2.50, 1.04, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=0.9, rounding=0.06)
    ax.text(7.19, y2 + 0.94, "PeakNetFP 峰点星座", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["slate"], zorder=5)
    ax.add_patch(Rectangle((6.10, y2 + 0.34), 2.18, 0.44, facecolor="#FFFFFF", edgecolor=PALETTE["line"], lw=0.8, zorder=4))
    rng = np.random.default_rng(134)
    pxs = np.linspace(6.24, 8.14, 9)
    pys = y2 + 0.40 + rng.uniform(0.04, 0.32, size=9)
    ax.scatter(pxs, pys, s=22, color=PALETTE["plum"], zorder=6)
    for k in range(0, 8, 2):
        ax.plot([pxs[k], pxs[k + 1]], [pys[k], pys[k + 1]], color=PALETTE["teal"], lw=1.0, alpha=0.85, zorder=5)
    ax.text(7.19, y2 + 0.19, "抗转码不变锚点", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    # L1 (Bottom): AdvWave High-Freq Perturbation -> Purification
    y1 = row_ys[3]
    draw_box(ax, 5.94, y1 + 0.06, 2.50, 1.04, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=0.9, rounding=0.06)
    ax.text(7.19, y1 + 0.94, r"扰动 $x+\delta(t)$ 净化", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["ochre"], zorder=5)
    wx = np.linspace(6.08, 8.30, 150)
    wt = (wx - 6.08) / 2.22
    clean_w = y1 + 0.56 + 0.16 * np.sin(2 * np.pi * 2.2 * wt)
    adv_w = clean_w + 0.07 * np.sin(2 * np.pi * 26 * wt) * (wt < 0.52)
    ax.plot(wx, adv_w, color=PALETTE["rust"], lw=1.05, alpha=0.88, zorder=5)
    ax.plot(wx[wt >= 0.48], clean_w[wt >= 0.48], color=PALETTE["teal"], lw=1.6, zorder=6)
    ax.plot([7.19, 7.19], [y1 + 0.32, y1 + 0.80], color=PALETTE["slate"], lw=0.9, ls=":", zorder=5)
    ax.text(6.62, y1 + 0.20, r"$+\delta(t)$", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=5)
    ax.text(7.76, y1 + 0.20, "净化/SAE", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig134_concept_audio_attack_defense_stack.png")


def make_fig135_concept_latent_watermark_compliance() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.0), (0, 13.6), (0, 6.0),
        "后置波形水印（被神经 Codec 洗白）vs. 潜空间 / Token 内生水印（抗重编码存活）",
    )

    # ---- Left Panel (a): Post-hoc Waveform Watermark (Washed Out by Neural Codec) ----
    draw_box(ax, 0.18, 0.88, 6.50, 4.86, "", fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 5.24, 6.18, 0.38,
             "(a) 后置波形水印（AudioSeal / WavMark / SynthID Audio）",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top 3-box pipeline
    draw_box(ax, 0.36, 4.30, 1.72, 0.78, "任意 TTS 波形\n模型无关输入", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.8)
    draw_box(ax, 2.40, 4.30, 1.98, 0.78, "外挂水印编码器\n叠加高频微弱残差", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.8, fontweight=600)
    draw_box(ax, 4.70, 4.30, 1.80, 0.78, "样本级检测器\n毫秒定位拼接片段", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.8)
    draw_arrow(ax, (2.11, 4.69), (2.37, 4.69), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (4.41, 4.69), (4.67, 4.69), color=PALETTE["ink"], lw=1.4)

    # Enlarged Visual Proof: Codec Washout Mechanism (Waveform + Spectrum Residual Erasure)
    draw_box(ax, 0.36, 1.72, 6.14, 2.38, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.08)
    ax.text(3.43, 3.90, "AudioMarkBench 关键脆弱点：神经 Codec 重编码洗白",
            ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"], zorder=5)

    # Stage 1: Watermarked waveform + high-freq residual
    draw_box(ax, 0.50, 2.38, 1.74, 1.28, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.05)
    tx1 = np.linspace(0.60, 2.14, 110)
    tt1 = (tx1 - 0.60) / 1.54
    ax.plot(tx1, 3.12 + 0.26 * np.sin(2 * np.pi * 2 * tt1) + 0.09 * np.sin(2 * np.pi * 24 * tt1), color=PALETTE["ochre"], lw=1.2, zorder=5)
    ax.text(1.37, 2.58, "波形 + 高频残差", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], fontweight=600, zorder=6)

    draw_arrow(ax, (2.28, 3.02), (2.54, 3.02), color=PALETTE["rust"], lw=1.5)
    draw_box(ax, 2.58, 2.54, 1.66, 0.96, "神经 Codec\n重编码 / 量化\n(如 EnCodec)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=1.1, fontsize=7.6, text_color=PALETTE["rust"], fontweight=600, rounding=0.05, zorder=5)
    draw_arrow(ax, (4.28, 3.02), (4.54, 3.02), color=PALETTE["rust"], lw=1.5)

    # Stage 3: Stripped smooth waveform
    draw_box(ax, 4.58, 2.38, 1.78, 1.28, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.0, ls="--", rounding=0.05)
    tx2 = np.linspace(4.68, 6.26, 80)
    tt2 = (tx2 - 4.68) / 1.58
    ax.plot(tx2, 3.12 + 0.26 * np.sin(2 * np.pi * 2 * tt2), color=PALETTE["slate"], lw=1.4, zorder=5)
    ax.text(5.47, 2.58, "残差被量化抹平", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=6)

    # Clean qualitative pointer (quantitative rates owned by fig77!)
    draw_box(ax, 0.50, 1.84, 5.86, 0.40,
             "高频微扰经低码率神经量化后能量耗散 → 真实 BER / 检出率曲线见图 77",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=7.55, text_color=PALETTE["rust"], fontweight=600, rounding=0.05, zorder=5)

    draw_box(ax, 0.36, 1.02, 6.14, 0.56,
             "取舍：零改模型权重、即插即用（MIT 洁净），但高对抗转码下易失效",
             fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.8, text_color=PALETTE["ink"], fontweight=600)

    # ---- Right Panel (b): Native Latent / Token Watermark (Survives Codec Re-encoding) ----
    draw_box(ax, 6.92, 0.88, 6.50, 4.86, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 7.08, 5.24, 6.18, 0.38,
             "(b) 潜空间 / Token 内生水印（Latent-Mark / NeuMark / Redwing）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Top 3-box pipeline
    draw_box(ax, 7.10, 4.30, 1.80, 0.78, "LM / VAE 内部\n离散码或潜态 " + r"$\mathbf{z}_t$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, fontsize=7.8)
    draw_box(ax, 9.22, 4.30, 2.02, 0.78, "生成期内生耦合\n红绿表 / 图拉普拉斯", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.8, fontweight=600)
    draw_box(ax, 11.56, 4.30, 1.68, 0.78, "声码器还原波形\n深植声学主干", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=7.8)
    draw_arrow(ax, (8.93, 4.69), (9.19, 4.69), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (11.27, 4.69), (11.53, 4.69), color=PALETTE["ink"], lw=1.4)

    # Enlarged Visual Proof: Red/Green Token Bias & Latent Manifold Survival
    draw_box(ax, 7.10, 1.72, 6.14, 2.38, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, rounding=0.08)
    ax.text(10.17, 3.90, "抗洗白机理：水印写入语音 Token / 潜流形主干（非高频残差）",
            ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["teal"], zorder=5)

    # Stage 1: Red/Green Token Distribution
    draw_box(ax, 7.24, 2.38, 1.82, 1.28, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=0.95, rounding=0.05)
    rg_cols = [PALETTE["teal"], PALETTE["teal"], PALETTE["rust"], PALETTE["teal"], PALETTE["teal"], PALETTE["teal"], PALETTE["rust"], PALETTE["teal"]]
    for k, c in enumerate(rg_cols):
        ax.add_patch(Rectangle((7.34 + k * 0.205, 2.90), 0.155, 0.54, facecolor=c, edgecolor="none", alpha=0.88, zorder=5))
    ax.text(8.15, 2.58, "红绿表密钥偏置", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)

    draw_arrow(ax, (9.10, 3.02), (9.36, 3.02), color=PALETTE["teal"], lw=1.5)
    draw_box(ax, 9.40, 2.54, 1.64, 0.96, "MP3 / Opus /\n神经 Codec\n二次重合成",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.0, fontsize=7.6, fontweight=600, rounding=0.05, zorder=5)
    draw_arrow(ax, (11.08, 3.02), (11.34, 3.02), color=PALETTE["teal"], lw=1.5)

    # Stage 3: Statistical survival
    draw_box(ax, 11.38, 2.38, 1.72, 1.28, "流形统计留存\nZ 检验仍过阈\n高检出 + 低音损",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.6, text_color=PALETTE["teal"], fontweight=600, rounding=0.05, zorder=5)

    # Clean qualitative pointer (quantitative rates owned by fig77!)
    draw_box(ax, 7.24, 1.84, 5.86, 0.40,
             "统计偏置深植离散码 / 潜流形主干，经重编码稳健留存 → 量化对比见图 77",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.55, text_color=PALETTE["teal"], fontweight=600, rounding=0.05, zorder=5)

    draw_box(ax, 7.10, 1.02, 6.14, 0.56,
             "取舍：抗重编码与语音克隆洗白，须接入生成主干或编解码器内部",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.8, text_color=PALETTE["ink"], fontweight=600)

    # ---- Crisp 1-Line Global Compliance Badge at Bottom (§17.5.3 owns the prose table!) ----
    draw_box(ax, 0.18, 0.16, 13.24, 0.54,
             "合规落点（§17.5.3）：EU AI Act（透明度准则推荐双层） / CA SB 942 (2026-08-02, AB 853) / GB 45438 → C2PA + 鲁棒水印",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=8.0, text_color=PALETTE["blue"], fontweight=600, rounding=0.07)

    return save_concept_png(fig, FIG_DIR / "fig135_concept_latent_watermark_compliance.png")


# ---------------------------------------------------------------------------
# Chapter 18 Concept Diagrams: fig136 .. fig137
# ---------------------------------------------------------------------------

def make_fig136_concept_avatar_multiclock_sync() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.8), (0, 13.6), (0, 6.8),
        "实时数字人多时钟锁相接口：24 kHz 音频主时钟 / 12.5 Hz 语音流 / 25–30 fps 渲染与 SRO 防漂移",
    )

    # ---- Left Spine: Sole Audio Master Clock ----
    draw_box(ax, 0.18, 0.22, 2.34, 6.26, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.30, 5.98, 2.10, 0.38, "唯一音频主时钟",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)
    draw_box(ax, 0.32, 4.78, 2.06, 1.04,
             "24 kHz 硬件 PCM\n单调时间戳 " + r"$t_{\mathrm{aud}}$" + "\n12.5 Hz (80 ms) 流",
             fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.65, fontweight=600)

    # Mini square-wave hardware master clock
    draw_box(ax, 0.32, 3.68, 2.06, 0.94, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9, rounding=0.06)
    ax.text(1.35, 4.44, "硬件晶振单调原点", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"], zorder=5)
    cx_pts = [0.46, 0.64, 0.64, 0.88, 0.88, 1.12, 1.12, 1.36, 1.36, 1.60, 1.60, 1.84, 1.84, 2.08, 2.08, 2.24]
    cy_pts = [3.94, 3.94, 4.22, 4.22, 3.94, 3.94, 4.22, 4.22, 3.94, 3.94, 4.22, 4.22, 3.94, 3.94, 4.22, 4.22]
    ax.plot(cx_pts, cy_pts, color=PALETTE["blue"], lw=1.35, zorder=5)
    ax.text(1.35, 3.80, "全链路唯一 PTS 基准", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    draw_box(ax, 0.32, 1.92, 2.06, 1.56,
             "工程铁律：\n绝不以视频时钟\n反向牵引音频！",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.8, fontweight=600)
    draw_box(ax, 0.32, 0.38, 2.06, 1.34,
             "WebRTC 同轨合流\nRTCP SR 统一映射\n端侧精准零跳音",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.65)

    # ---- Top-Right Band (FULL-WIDTH Header Bar!): Co-articulation -> Motion -> Renderer ----
    draw_box(ax, 2.86, 5.10, 10.54, 1.42, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25, rounding=0.09)
    draw_box(ax, 3.00, 6.14, 10.26, 0.31,
             "上路：协同发音前瞻 (12.5 Hz) → Audio2Motion (25–30 fps) → 实时神经渲染 → 听者反馈",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.7, fontsize=8.0, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    draw_box(ax, 3.00, 5.18, 2.22, 0.86,
             "协同发音滑窗\n前瞻 40–80 ms\n捕捉唇舌提前形变",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.6)
    draw_box(ax, 5.54, 5.18, 2.52, 0.86,
             "Audio2Motion 动作头\nAvatar Forcing (KAIST)\nAvatarForcing (浙大/可灵)",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=1.05, fontsize=7.6)
    draw_box(ax, 8.38, 5.18, 2.40, 0.86,
             "实时神经渲染器\n3DGS (90 FPS) /\n2D DiT 实时出帧",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=7.6)
    draw_box(ax, 11.10, 5.18, 2.16, 0.86,
             "听者微表情反馈\n倾听注视 / 点头\n消除「死人凝视」",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.6)
    draw_arrow(ax, (5.25, 5.61), (5.51, 5.61), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (8.09, 5.61), (8.35, 5.61), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (10.81, 5.61), (11.07, 5.61), color=PALETTE["ochre"], lw=1.35)

    # ---- Center-Right Band (FULL-WIDTH Header Bar!): Multi-Clock PTS Lock Timeline with ms ticks ----
    draw_box(ax, 2.86, 2.18, 10.54, 2.40, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.25, rounding=0.09)
    draw_box(ax, 3.00, 4.22, 10.26, 0.29,
             "中路：共享 PTS 锁相时序（$\\Delta_{\\mathrm{AV}}=t_v-t_a$）与 EBU R37 播出窗 [-60, +40] ms（ITU-R BT.1359 [-125, +45] ms）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.7, fontsize=7.65, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    draw_arrow(ax, (9.58, 5.09), (9.58, 4.59), color=PALETTE["blue"], lw=1.55, zorder=7)
    ax.text(9.76, 4.84, "带源 PTS 注入", ha="left", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.96), zorder=8)

    draw_box(ax, 3.00, 2.24, 10.26, 1.94, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, rounding=0.06)
    tx0, tx1 = 5.08, 13.02
    x_t0 = 5.42
    x_step = 1.62  # 40 ms per grid unit -> 0, 40, 80, 120, 160 ms
    x_look = x_t0 + x_step       # 40 ms
    x_lock = x_t0 + 2 * x_step   # 80 ms lock-in

    # Concrete ms grid ticks: 0, 40, 80, 120, 160 ms
    for k, ms_lbl in enumerate(["0 ms", "40 ms", "80 ms", "120 ms", "160 ms"]):
        xk = x_t0 + k * x_step
        ax.plot([xk, xk], [2.56, 3.84], color=PALETTE["line"], lw=0.7, ls=":", zorder=4)
        ax.text(xk, 2.39, ms_lbl, ha="center", va="center", fontsize=7.5, color=PALETTE["slate"], fontweight=600 if k == 2 else "normal", zorder=6)

    # EBU R37 [-60, +40] ms tight safe tolerance band around x_lock
    ax.add_patch(Rectangle((x_lock - 0.72, 2.60), 1.24, 1.24, facecolor=TINTS["rust"], edgecolor="none", alpha=0.52, zorder=4))
    ax.plot([x_lock, x_lock], [2.56, 3.86], color=PALETTE["rust"], lw=1.65, ls="--", zorder=7)
    draw_box(ax, x_lock - 1.38, 3.86, 2.88, 0.22, "PTS 锁相点 (EBU R37 [-60, +40] ms)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.8, fontsize=7.45, text_color=PALETTE["rust"], fontweight=600, rounding=0.04, zorder=8)

    # Track 1: Audio Master Clock 24 kHz + 12.5 Hz (80 ms)
    y_tr1 = 3.64
    ax.text(tx0 - 0.12, y_tr1, "音频主时钟\n24 kHz / 12.5 Hz", ha="right", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"])
    ax.plot([tx0, tx1], [y_tr1, y_tr1], color=PALETTE["blue"], lw=1.25, zorder=5)
    ax.add_patch(Rectangle((x_t0, y_tr1 - 0.12), x_look - x_t0, 0.24, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.95, zorder=6))
    ax.text((x_t0 + x_look) / 2, y_tr1, r"前瞻 $\Delta$", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=7)

    # Track 2: Motion & Render (25-30 fps -> 90 Hz)
    y_tr2 = 3.18
    ax.text(tx0 - 0.12, y_tr2, "视觉渲染轨\n25–30 fps→90 Hz", ha="right", va="center", fontsize=7.5, fontweight=600, color=PALETTE["plum"])
    ax.plot([tx0, tx1], [y_tr2, y_tr2], color=PALETTE["line"], lw=1.0, zorder=4)
    ax.add_patch(Rectangle((x_t0, y_tr2 - 0.13), x_lock - x_t0, 0.26, facecolor=TINTS["plum"], edgecolor=PALETTE["plum"], lw=1.0, zorder=5))
    ax.text((x_t0 + x_lock) / 2, y_tr2, r"渲染耗时 $\Delta_{\mathrm{render}}$", ha="center", va="center", fontsize=7.5, color=PALETTE["plum"], fontweight=600, zorder=6)
    ax.plot([x_lock, tx1 - 0.15], [y_tr2, y_tr2], color=PALETTE["teal"], lw=1.5, zorder=5)
    coarse_dots = [x_lock + m * x_step for m in range(3)]
    ax.scatter(coarse_dots, [y_tr2] * len(coarse_dots), s=28, color=PALETTE["plum"], edgecolor="#FFFFFF", lw=0.7, zorder=7)
    ax.text(10.85, y_tr2 + 0.21, "关键帧 → 90 Hz SLERP 插值", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6)

    # Track 3: Audio Delay Buffer
    y_tr3 = 2.74
    ax.text(tx0 - 0.12, y_tr3, "音频延迟队列\nDelay Buffer", ha="right", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"])
    ax.plot([tx0, tx1], [y_tr3, y_tr3], color=PALETTE["line"], lw=1.0, zorder=4)
    ax.add_patch(Rectangle((x_t0, y_tr3 - 0.13), x_lock - x_t0, 0.26, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.0, ls="--", zorder=5))
    ax.text((x_t0 + x_lock) / 2, y_tr3, r"缓存补偿 $+\Delta_{\mathrm{render}}$", ha="center", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.add_patch(Rectangle((x_lock, y_tr3 - 0.13), tx1 - 0.20 - x_lock, 0.26, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.text((x_lock + tx1 - 0.20) / 2, y_tr3, "音画同拍播发（唇音偏移趋零）", ha="center", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)

    # ---- Bottom-Right Band (FULL-WIDTH Header Bar!): SRO Drift Plot + SLERP ----
    draw_box(ax, 2.86, 0.22, 10.54, 1.80, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.25, rounding=0.09)
    draw_box(ax, 3.00, 1.62, 10.26, 0.32,
             "下路：跨晶振采样率偏移 (SRO) 长程防漂移与 25–30 fps → 90 Hz 平滑重采样",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.7, fontsize=8.0, text_color="#FFFFFF", rounding=0.05, fontweight=600)

    draw_box(ax, 3.00, 0.34, 5.14, 1.18, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, rounding=0.06)
    px0, py0, pw, ph = 3.74, 0.66, 4.18, 0.72
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE["slate"], lw=0.9, zorder=4)
    y_40 = py0 + ph * (40.0 / 120.0)
    ax.add_patch(Rectangle((px0, py0), pw, y_40 - py0, facecolor=TINTS["teal"], edgecolor="none", alpha=0.55, zorder=4))
    ax.plot([px0, px0 + pw], [y_40, y_40], color=PALETTE["rust"], lw=1.0, ls="--", zorder=5)
    ax.text(px0 - 0.08, y_40, "+40ms", ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)
    ax.text(px0 - 0.08, py0 + ph, "120ms", ha="right", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=6)
    t_min = np.linspace(0, 30, 80)
    sx_p = px0 + pw * (t_min / 30.0)
    ax.plot(sx_p, py0 + ph * ((t_min * 3.6) / 120.0), color=PALETTE["rust"], lw=1.6, zorder=6)
    ax.plot(sx_p, py0 + ph * ((6.0 + 3.0 * np.sin(t_min * 0.6)) / 120.0), color=PALETTE["teal"], lw=1.65, zorder=6)
    ax.text(px0 + 0.42 * pw, py0 + 0.84 * ph, "60 ppm，30 分钟漂移 108 ms", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=7)
    ax.text(px0 + 0.68 * pw, py0 + 0.16 * ph, "PLL 补偿示意", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=7)
    ax.text(px0 + pw / 2, 0.50, "连续通话 0～30 分钟（相对频偏 +60 ppm）", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    draw_box(ax, 8.38, 0.34, 4.88, 1.18,
             "跨帧率动作插值要点：\n"
             "• 动作潜空间三次样条 / SLERP 升频至 90 Hz\n"
             "• 消除 3-2 视觉锯齿，商用须核查模型许可",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.0, fontsize=7.65, ha="left", pad_x=0.14)

    draw_arrow(ax, (2.54, 5.50), (2.83, 5.50), color=PALETTE["teal"], lw=1.6)
    draw_arrow(ax, (2.54, 3.30), (2.83, 3.30), color=PALETTE["rust"], lw=1.6)
    draw_arrow(ax, (2.54, 1.02), (2.83, 1.02), color=PALETTE["plum"], lw=1.6)

    return save_concept_png(fig, FIG_DIR / "fig136_concept_avatar_multiclock_sync.png")


def make_fig137_concept_voice_gui_audiovla() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.6), (0, 13.6), (0, 6.6),
        "看屏 Voice-to-GUI（操作确认）与具身 Audio-VLA（本地检测预算示例）",
    )

    # ---- Top Half (a): Voice-to-GUI & Smart Glasses 8% Duty-Cycle Gating ----
    draw_box(ax, 0.18, 3.42, 13.24, 2.90, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 5.84, 12.92, 0.36,
             "(a) 数字世界：看屏 Voice-to-GUI 端云门控（8% 占空比）与高危写操作确认闸门",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.36, 4.64, 2.66, 1.04,
             "端侧快环（眼镜 / 手机）\n指令：“帮我付 200 元”\nVAD + 帧差 · 8% 唤醒云端",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.65)
    draw_box(ax, 3.36, 4.64, 2.74, 1.04,
             "慢环全模态 GUI 大脑\n读屏幕 DOM + 语音意图\n规划 click(支付)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=7.65)

    draw_box(ax, 6.44, 4.64, 3.50, 1.04, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.25, rounding=0.07)
    ax.text(8.19, 5.52, "数字世界确认闸门", ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["rust"], zorder=5)
    draw_box(ax, 6.56, 5.06, 3.26, 0.34, "只读翻页 → 静默放行",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.55, text_color=PALETTE["teal"], fontweight=600, rounding=0.04, zorder=5)
    draw_box(ax, 6.56, 4.70, 3.26, 0.34, "支付/删档 → 挂起 + 口语确认",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.55, text_color=PALETTE["rust"], fontweight=600, rounding=0.04, zorder=5)

    draw_box(ax, 10.28, 4.64, 2.96, 1.04,
             "OS 执行与口语回执\n浏览器 / 无障碍接口执行\n实时播报并支持语音撤销",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.65)

    draw_arrow(ax, (3.05, 5.16), (3.33, 5.16), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (6.13, 5.16), (6.41, 5.16), color=PALETTE["rust"], lw=1.45)
    draw_arrow(ax, (9.97, 5.16), (10.25, 5.16), color=PALETTE["teal"], lw=1.4)

    # Smart Glasses Power/Thermal Comparison Bar Chart
    draw_box(ax, 0.36, 3.56, 12.88, 0.96, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.0, rounding=0.07)
    bx0, bmax_w = 2.26, 5.10
    x_red = bx0 + bmax_w * (800.0 / 1800.0)
    ax.plot([x_red, x_red], [3.64, 4.44], color=PALETTE["rust"], lw=1.25, ls="--", zorder=6)
    ax.text(x_red + 0.08, 4.38, "800 mW 热红线", ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=7)

    w_cloud = bmax_w * (1655.0 / 1800.0)
    ax.add_patch(Rectangle((bx0, 4.04), w_cloud, 0.24, facecolor=PALETTE["rust"], edgecolor="none", alpha=0.86, zorder=5))
    ax.text(bx0 - 0.10, 4.16, "全时云推流", ha="right", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight=600, zorder=6)
    ax.text(bx0 + w_cloud - 0.12, 4.16, "1,655 mW (27.9 min 过热)", ha="right", va="center", fontsize=7.5, color="#FFFFFF", fontweight=600, zorder=7)

    w_edge = bmax_w * (321.0 / 1800.0)
    ax.add_patch(Rectangle((bx0, 3.70), w_edge, 0.24, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.90, zorder=5))
    ax.text(bx0 - 0.10, 3.82, "端侧门控 8%", ha="right", va="center", fontsize=7.6, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(bx0 + w_edge + 0.12, 3.82, "321 mW（安全温带 · 143.9 min，5.16×）",
            ha="left", va="center", fontsize=7.55, color=PALETTE["teal"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=1.0), zorder=8)

    draw_box(ax, 9.72, 3.66, 3.38, 0.76,
             "端云解耦（770 mWh 电池）：\n过滤 92% 冗余帧，守住热舒适线",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.6, rounding=0.05)

    # ---- Bottom Half (b): Embodied Audio-VLA + VoiceGuard <50ms Hardware E-Stop ----
    draw_box(ax, 0.18, 0.18, 13.24, 3.04, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.3, rounding=0.10)
    draw_box(ax, 0.34, 2.74, 12.92, 0.36,
             "(b) 具身 Audio-VLA 多环控制与本地检测旁路（假设检测耗时 < 50 ms）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    draw_box(ax, 0.36, 1.48, 2.66, 1.10,
             "多模态感官输入\nRGB-D + 口语指令\n接触声（滑动 / 碰撞）",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, fontsize=7.65)
    draw_box(ax, 3.36, 1.48, 2.74, 1.10,
             "慢环语义 VLA (5–10 Hz)\nVITA-E / Audio-VLA\n长程任务与动作块规划",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.65)
    draw_box(ax, 6.44, 1.48, 3.50, 1.10,
             "快环运动伺服 (50–200 Hz)\nAction Chunk 平滑插值\n接触声学微调夹爪力度防打滑",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, fontsize=7.65)
    draw_box(ax, 10.28, 1.48, 2.96, 1.10,
             "机械臂 / 底盘执行器\n输出关节位置与力矩\n（不可逆物理碰撞风险）",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, fontsize=7.65)

    draw_arrow(ax, (3.05, 2.03), (3.33, 2.03), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (6.13, 2.03), (6.41, 2.03), color=PALETTE["teal"], lw=1.45)
    draw_arrow(ax, (9.97, 2.03), (10.25, 2.03), color=PALETTE["plum"], lw=1.45)

    # VoiceGuard Hardware E-Stop Bypass Circuit
    ax.plot([1.69, 1.69], [1.45, 0.78], color=PALETTE["rust"], lw=2.1, zorder=5)
    draw_arrow(ax, (1.69, 0.78), (2.40, 0.78), color=PALETTE["rust"], lw=2.1)
    draw_box(ax, 2.44, 0.34, 7.72, 0.88,
             "教学示例：本地检测与云端 VLA 分开计时\n"
             "检测预算 < 50 ms，制动距离还取决于执行延迟和减速度",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, fontsize=7.75, fontweight=600)
    ax.plot([10.19, 11.76], [0.78, 0.78], color=PALETTE["rust"], lw=2.1, zorder=5)
    draw_arrow(ax, (11.76, 0.78), (11.76, 1.45), color=PALETTE["rust"], lw=2.1)
    ax.text(11.76, 0.52, "执行延迟另计", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["rust"])
    ax.text(1.56, 1.12, "本地直采", ha="right", va="center", fontsize=7.5, fontweight=600, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig137_concept_voice_gui_audiovla.png")


def make_fig138_concept_four_domain_shift_axes() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.6), (0, 13.6), (0, 6.6),
        "打破洁净成人语音 Tokenizer“温室归纳偏置”的四条正交域偏移轴",
    )

    # ---- Compact Center Hub: 5 Greenhouse Assumptions (NO bloated side manifesto boxes!) ----
    draw_box(ax, 3.66, 2.74, 6.28, 1.04,
             "主流语音 Tokenizer 五条「温室预设」\n"
             "英语单语  ·  健常成人  ·  空气声波  ·  80 Hz–8 kHz  ·  消费级麦克风\n"
             "诊断铁律：先核采样率 $f_s$、滤波核、量化瓶颈与时间窗是否匹配物理载体",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.45, fontsize=7.8, fontweight=600, rounding=0.12, zorder=6)

    # ---- Axis 1 (Top-Left, Blue): Language & Tone f0 Shift ----
    draw_box(ax, 0.20, 4.18, 6.20, 2.18, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 5.92, 5.92, 0.34, "轴一：语言与声调偏移（超音段与语码转换）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(0.44, 5.76,
            "• 失效：低码率 VQ 抹平词汇声调 $f_0$，单语 LID 劫持中英混说\n"
            "• 破局：说话人归一化半音 + ToneUnit FSQ + 多语 ASR",
            ha="left", va="top", fontsize=7.65, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    draw_box(ax, 0.38, 4.30, 5.84, 0.84, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, rounding=0.05)
    ax.text(0.50, 4.72, "四声 $f_0$:", ha="left", va="center", fontsize=7.6, fontweight=600, color=PALETTE["blue"], zorder=5)
    tone_t = np.linspace(0, 1, 40)
    tones = [
        (1.42, 0.78 + 0.0 * tone_t, "阴平55"),
        (2.40, 0.34 + 0.48 * tone_t, "阳平35"),
        (3.38, 0.56 - 0.38 * np.sin(np.pi * tone_t) + 0.14 * tone_t, "上声214"),
        (4.36, 0.84 - 0.62 * tone_t, "去声51"),
    ]
    for tx0_t, ty_norm, tlbl in tones:
        ax.plot(tx0_t + 0.68 * tone_t, 4.52 + 0.50 * ty_norm, color=PALETTE["blue"], lw=1.6, zorder=6)
        ax.plot([tx0_t, tx0_t + 0.68], [4.76, 4.76], color=PALETTE["rust"], lw=1.0, ls="--", alpha=0.82, zorder=5)
        ax.text(tx0_t + 0.34, 4.35, tlbl, ha="center", va="bottom", fontsize=7.5, color=PALETTE["muted"], zorder=6)
    ax.text(6.10, 4.72, "虚线=VQ\n抹平", ha="right", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)

    # ---- Axis 2 (Top-Right, Rust): Clinical & Fluency Shift ----
    draw_box(ax, 7.20, 4.18, 6.20, 2.18, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.34, 5.92, 5.92, 0.34, "轴二：生理流畅度与临床声学偏移",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(7.44, 5.76,
            "• 失效：口吃静默阻塞 / 构音障碍触发默认 600 ms VAD 抢答误切\n"
            "• 陷阱：呼吸/咳嗽筛查模型易学到录音设备混杂捷径",
            ha="left", va="top", fontsize=7.65, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    draw_box(ax, 7.38, 4.30, 5.84, 0.84, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, rounding=0.05)
    ax.plot([7.56, 13.06], [4.74, 4.74], color=PALETTE["line"], lw=0.85, zorder=4)
    sb1 = np.linspace(7.60, 8.86, 60)
    ax.plot(sb1, 4.74 + 0.22 * np.sin(2 * np.pi * 8 * (sb1 - 7.60)) * np.sin(np.pi * (sb1 - 7.60) / 1.26), color=PALETTE["blue"], lw=1.2, zorder=5)
    ax.add_patch(Rectangle((8.86, 4.58), 2.52, 0.34, facecolor=TINTS["ochre"], edgecolor="none", alpha=0.65, zorder=4))
    ax.text(10.02, 4.36, "口吃静默阻塞 (>600 ms)", ha="center", va="bottom", fontsize=7.5, color=PALETTE["ochre"], fontweight=600, zorder=6)
    ax.plot([10.48, 10.48], [4.58, 5.08], color=PALETTE["rust"], lw=1.55, ls="--", zorder=6)
    ax.text(10.58, 4.96, "默认 VAD 误切", ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=7)
    sb2 = np.linspace(11.38, 12.98, 60)
    ax.plot(sb2, 4.74 + 0.20 * np.sin(2 * np.pi * 8 * (sb2 - 11.38)) * np.sin(np.pi * (sb2 - 11.38) / 1.60), color=PALETTE["slate"], lw=1.2, alpha=0.7, zorder=5)

    # ---- Axis 3 (Bottom-Left, Plum): Bio-Electric & Articulatory Shift ----
    draw_box(ax, 0.20, 0.18, 6.20, 2.18, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    draw_box(ax, 0.34, 1.92, 5.92, 0.34, "轴三：生物电与构音物理载体偏移",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(0.44, 1.76,
            "• 失效：皮层脑电 (ECoG) / 表面肌电 (sEMG) 非空气声波，梅尔前端失效\n"
            "• 破局：SPARC / Sylber 2.0 构音编码 + 80 ms 因果流式 ECoG",
            ha="left", va="top", fontsize=7.65, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    draw_box(ax, 0.38, 0.30, 5.84, 0.84, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, rounding=0.05)
    ex = np.linspace(1.88, 4.62, 120)
    et = (ex - 1.88) / 2.74
    for ch_i, (cy_e, c_e, freq_e) in enumerate([(0.92, PALETTE["plum"], 7.5), (0.72, PALETTE["blue"], 11.0), (0.50, PALETTE["teal"], 5.2)]):
        ax.plot(ex, cy_e + 0.075 * np.sin(2 * np.pi * freq_e * et + ch_i) * np.cos(2 * np.pi * 1.4 * et), color=c_e, lw=1.2, zorder=5)
    ax.text(0.50, 0.72, "多导 ECoG /\nsEMG 神经流", ha="left", va="center", fontsize=7.55, fontweight=600, color=PALETTE["plum"], zorder=5)
    draw_arrow(ax, (4.70, 0.72), (4.98, 0.72), color=PALETTE["plum"], lw=1.3)
    draw_box(ax, 5.02, 0.42, 1.08, 0.60, "构音空间\n80 ms 步", fc=TINTS["plum"], ec=PALETTE["plum"], lw=0.9, fontsize=7.5, text_color=PALETTE["plum"], fontweight=600, rounding=0.04, zorder=5)

    # ---- Axis 4 (Bottom-Right, Teal): Non-Human Acoustic & Industrial Shift ----
    draw_box(ax, 7.20, 0.18, 6.20, 2.18, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.10)
    draw_box(ax, 7.34, 1.92, 5.92, 0.34, "轴四：非人声波物理与工业工况偏移",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.05, fontweight=600)
    ax.text(7.44, 1.76,
            "• 失效：鸟鸣 / 超声 / 轴承冲击远超 8 kHz 梅尔上限，16 kHz 采样混叠\n"
            "• 破局：32–96 kHz 宽带 + Perch 2.0 / NatureLM / DCASE",
            ha="left", va="top", fontsize=7.65, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    draw_box(ax, 7.38, 0.30, 5.84, 0.84, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, rounding=0.05)
    bx_f0, bw_f = 7.56, 5.48
    ax.add_patch(Rectangle((bx_f0, 0.64), bw_f * (8.0 / 48.0), 0.34, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.84, zorder=5))
    ax.add_patch(Rectangle((bx_f0 + bw_f * (8.0 / 48.0), 0.64), bw_f * (40.0 / 48.0), 0.34, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.84, zorder=5))
    ax.plot([bx_f0 + bw_f * (8.0 / 48.0)] * 2, [0.58, 1.04], color=PALETTE["rust"], lw=1.45, ls="--", zorder=6)
    ax.text(bx_f0 + bw_f * (4.0 / 48.0), 0.81, "人声", ha="center", va="center", fontsize=7.5, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(bx_f0 + bw_f * (28.0 / 48.0), 0.81, "鸟鸣 / 工业轴承冲击 / 超声 (8–48+ kHz)", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(bx_f0 + bw_f * (8.0 / 48.0) + 0.55, 0.44, "Nyquist 截断 (8 kHz)", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=7)

    # Clean outward arrows from center hub to all 4 axes
    draw_arrow(ax, (5.20, 3.80), (4.60, 4.16), color=PALETTE["blue"], lw=1.9)
    draw_arrow(ax, (8.40, 3.80), (9.00, 4.16), color=PALETTE["rust"], lw=1.9)
    draw_arrow(ax, (5.20, 2.72), (4.60, 2.38), color=PALETTE["plum"], lw=1.9)
    draw_arrow(ax, (8.40, 2.72), (9.00, 2.38), color=PALETTE["teal"], lw=1.9)

    return save_concept_png(fig, FIG_DIR / "fig138_concept_four_domain_shift_axes.png")


def make_fig139_concept_neuro_sparc_bioacoustics() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.2), (0, 13.6), (0, 6.2),
        "神经无声语音解码 (SPARC / 80 ms ECoG) 与生物 / 工业宽带声学架构",
    )

    # ---- Left Panel (a): Articulatory Coding & 80 ms Streaming ECoG BCI ----
    draw_box(ax, 0.18, 0.20, 6.62, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.35, rounding=0.10)
    draw_box(ax, 0.34, 5.42, 6.30, 0.38,
             "(a) 构音编码 (SPARC / Sylber 2.0) 与 80 ms 步进流式 ECoG 脑机",
             fc=PALETTE["plum"], ec=PALETTE["plum"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Upper sub-flow: SPARC / Sylber 2.0
    draw_box(ax, 0.36, 3.32, 6.26, 1.94, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, rounding=0.08)
    ax.text(3.49, 5.08, "SPARC / Sylber 2.0：解耦物理构音瓶颈（5–15 Hz 平滑低维）",
            ha="center", va="center", fontsize=7.85, fontweight=600, color=PALETTE["blue"])
    draw_box(ax, 0.48, 3.92, 1.38, 0.96, "语音波形\n声道+声源\n耦合信号", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.95, fontsize=7.55)

    draw_box(ax, 2.16, 3.92, 2.58, 0.96, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.05, rounding=0.06)
    ax.text(3.45, 4.74, "14 维构音轨迹 (50 Hz / Sylber 4.5 Hz)", ha="center", va="center", fontsize=7.5, fontweight=600, color=PALETTE["blue"], zorder=5)
    kx = np.linspace(2.28, 4.62, 80)
    kt = (kx - 2.28) / 2.34
    ax.plot(kx, 4.48 + 0.09 * np.sin(2 * np.pi * 1.6 * kt), color=PALETTE["blue"], lw=1.35, zorder=5)
    ax.plot(kx, 4.32 + 0.08 * np.cos(2 * np.pi * 2.1 * kt + 0.6), color=PALETTE["teal"], lw=1.35, zorder=5)
    ax.plot(kx, 4.18 + 0.05 * np.sin(2 * np.pi * 1.1 * kt + 1.2), color=PALETTE["ochre"], lw=1.2, ls="--", zorder=5)
    ax.text(3.45, 4.02, "唇/舌/颌轨迹 + f0 + 响度", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=6)

    draw_box(ax, 5.04, 3.92, 1.46, 0.96, "可控声码器\n融合音色\n零样本合成", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.55)
    draw_arrow(ax, (1.89, 4.40), (2.13, 4.40), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (4.77, 4.40), (5.01, 4.40), color=PALETTE["teal"], lw=1.3)

    draw_box(ax, 4.58, 3.44, 1.92, 0.32, "解耦说话人音色嵌入", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.9, fontsize=7.5, text_color=PALETTE["ochre"], fontweight=600, rounding=0.04)
    draw_arrow(ax, (5.77, 3.78), (5.77, 3.90), color=PALETTE["ochre"], lw=1.2, style="-|>,head_length=4.0,head_width=2.5")
    ax.text(2.44, 3.60, "Sylber 2.0 音节级压缩 11×", ha="center", va="center", fontsize=7.6, color=PALETTE["blue"], fontweight=600)

    # Lower sub-flow: Littlejohn 2025 80 ms chunk step -> ~210 ms E2E vs < 5 ms Acoustic Boundary!
    draw_box(ax, 0.36, 0.34, 6.26, 2.82, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.1, rounding=0.08)
    ax.text(3.49, 2.98, "Littlejohn et al. (2025) 因果流式 ECoG 脑机（80 ms 步进 → ~210 ms 首包）",
            ha="center", va="center", fontsize=7.8, fontweight=600, color=PALETTE["plum"])
    draw_box(ax, 0.48, 1.90, 1.66, 0.90, "皮层 ECoG /\n表面 sEMG\n采集运动意图", fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.55)
    draw_box(ax, 2.46, 1.90, 2.12, 0.90, "因果流式解码器\n80 ms 增量步进\n输出构音 / 语音单元", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, fontsize=7.55, fontweight=600)
    draw_box(ax, 4.90, 1.90, 1.60, 0.90, "个性化声码器\n还原病前音色\n自然对话发声", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.0, fontsize=7.55)
    draw_arrow(ax, (2.17, 2.35), (2.43, 2.35), color=PALETTE["plum"], lw=1.3)
    draw_arrow(ax, (4.61, 2.35), (4.87, 2.35), color=PALETTE["teal"], lw=1.3)

    # Explicit Latency Comparison resolving 80 ms chunk / 210 ms E2E vs < 5 ms hearing-aid wall!
    draw_box(ax, 0.48, 0.46, 6.02, 1.28, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.9, rounding=0.06)
    ax.text(0.62, 1.54, "延迟量级辨析（严分两类生理闭环）：", ha="left", va="center", fontsize=7.6, fontweight=600, color=PALETTE["plum"], zorder=5)
    ax.add_patch(Rectangle((0.62, 1.18), 3.10, 0.20, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.78, zorder=5))
    ax.text(3.82, 1.28, "传统整句缓冲 (2–5 s)", ha="left", va="center", fontsize=7.5, color=PALETTE["slate"], zorder=5)
    ax.add_patch(Rectangle((0.62, 0.90), 0.46, 0.20, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))
    ax.text(1.18, 1.00, "ECoG 80 ms 步进 → ~210 ms 首包 (<1 s 对话窗，17×)", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.add_patch(Rectangle((0.62, 0.58), 0.08, 0.20, facecolor=PALETTE["rust"], edgecolor="none", zorder=5))
    ax.text(0.80, 0.68, "助听器示例预算 5 ms（不同控制回路）", ha="left", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=5)

    # ---- Right Panel (b): Bioacoustics & Industrial Acoustics ----
    draw_box(ax, 7.00, 0.20, 6.42, 5.72, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.35, rounding=0.10)
    draw_box(ax, 7.16, 5.42, 6.10, 0.38,
             "(b) 生物声学 (Perch 2.0 / NatureLM) 与工业异常监测 (DCASE)",
             fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    # Wideband frontend
    draw_box(ax, 7.16, 3.68, 6.10, 1.58, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.0, rounding=0.07)
    ax.text(7.30, 5.06, "① 重构宽带物理前端（摆脱 16 kHz / 80-Mel 人声偏置）",
            ha="left", va="center", fontsize=7.85, fontweight=600, color=PALETTE["blue"], zorder=5)
    ax.text(7.30, 4.82,
            "• 生态鸟鸣/鲸豚：32–96 kHz + PCEN 抗野外风噪\n"
            "• 工业旋转机械：高分辨线性 STFT / 包络谱留轴承冲击",
            ha="left", va="top", fontsize=7.55, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    ax.add_patch(Rectangle((7.32, 3.82), 1.48, 0.34, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.82, zorder=5))
    ax.add_patch(Rectangle((8.80, 3.82), 4.30, 0.34, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.86, zorder=5))
    ax.text(8.06, 3.99, "人声 0–8 kHz", ha="center", va="center", fontsize=7.5, color="#FFFFFF", fontweight=600, zorder=6)
    ax.text(10.95, 3.99, "生态宽带与工业高频冲击带 (8–48+ kHz)", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight=600, zorder=6)

    # Two enlarged tracks below (NO redundant bottom prose box!)
    draw_box(ax, 7.16, 0.34, 2.96, 3.06, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.05, rounding=0.07)
    draw_box(ax, 7.28, 2.94, 2.72, 0.34, "生物声学“麻鳽教训”", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.7, fontsize=7.8, text_color="#FFFFFF", rounding=0.04, fontweight=600)
    ax.text(7.30, 2.76,
            "Perch 2.0 (Bittern Lesson)：\n"
            "• 大规模物种监督表征在稀缺\n  物种迁移上胜过纯音频 SSL\n"
            "• NatureLM 对接生态问答",
            ha="left", va="top", fontsize=7.55, color=PALETTE["ink"], linespacing=1.36, zorder=5)
    # Bar showing Supervised > Pure SSL
    ax.add_patch(Rectangle((8.26, 0.96), 1.66, 0.24, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))
    ax.text(8.18, 1.08, "物种监督", ha="right", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=5)
    ax.add_patch(Rectangle((8.26, 0.58), 1.04, 0.24, facecolor=PALETTE["slate"], edgecolor="none", alpha=0.75, zorder=5))
    ax.text(8.18, 0.70, "纯 SSL", ha="right", va="center", fontsize=7.5, color=PALETTE["slate"], zorder=5)

    draw_box(ax, 10.30, 0.34, 2.96, 3.06, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, rounding=0.07)
    draw_box(ax, 10.42, 2.94, 2.72, 0.34, "工业声学异常检测", fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.7, fontsize=7.8, text_color="#FFFFFF", rounding=0.04, fontweight=600)
    ax.text(10.44, 2.76,
            "DCASE Task 2 域偏移挑战：\n"
            "• 仅用正常工况发现未知故障\n"
            "• 转速/负载漂移 → 属性解耦",
            ha="left", va="top", fontsize=7.55, color=PALETTE["ink"], linespacing=1.36, zorder=5)
    ax.add_patch(Ellipse((11.24, 0.94), 1.24, 0.54, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.0, zorder=5))
    ax.text(11.24, 0.94, "正常流形", ha="center", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.scatter([12.66], [0.98], s=44, color=PALETTE["rust"], marker="x", lw=2.0, zorder=6)
    ax.text(12.66, 0.64, "故障异常", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)
    draw_arrow(ax, (11.90, 0.94), (12.48, 0.97), color=PALETTE["rust"], lw=1.2, ls="--", style="-|>,head_length=4.4,head_width=2.6")

    draw_arrow(ax, (8.64, 3.65), (8.64, 3.43), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (11.78, 3.65), (11.78, 3.43), color=PALETTE["ochre"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig139_concept_neuro_sparc_bioacoustics.png")


# ---------------------------------------------------------------------------
# Appendix A, B, C Concept Diagrams: fig140 .. fig142
# ---------------------------------------------------------------------------

def make_fig140_concept_tensor_axis_bridge() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.6), (0, 13.6), (0, 6.6),
        "跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑（全局契约 N9）",
    )

    def draw_3d_cuboid(
        x0: float, y0: float, w: float, h: float, dx: float, dy: float,
        *, fc_front: str, fc_top: str, fc_side: str, ec: str, n_rows: int = 3, n_cols: int = 4, zorder: int = 5,
    ) -> None:
        front = Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
                        closed=True, facecolor=fc_front, edgecolor=ec, lw=1.05, zorder=zorder)
        top = Polygon([(x0, y0 + h), (x0 + dx, y0 + h + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
                      closed=True, facecolor=fc_top, edgecolor=ec, lw=0.95, zorder=zorder)
        side = Polygon([(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
                       closed=True, facecolor=fc_side, edgecolor=ec, lw=0.95, zorder=zorder)
        ax.add_patch(top)
        ax.add_patch(side)
        ax.add_patch(front)
        for r in range(1, n_rows):
            ry = y0 + h * (r / n_rows)
            ax.plot([x0, x0 + w], [ry, ry], color=ec, lw=0.6, alpha=0.55, zorder=zorder + 1)
            ax.plot([x0 + w, x0 + w + dx], [ry, ry + dy], color=ec, lw=0.55, alpha=0.45, zorder=zorder + 1)
        for c in range(1, n_cols):
            cx = x0 + w * (c / n_cols)
            ax.plot([cx, cx], [y0, y0 + h], color=ec, lw=0.6, alpha=0.55, zorder=zorder + 1)
            ax.plot([cx, cx + dx], [y0 + h, y0 + h + dy], color=ec, lw=0.55, alpha=0.45, zorder=zorder + 1)

    xs = [0.18, 3.54, 6.90, 10.26]
    jw = 3.16
    j_meta = [
        (xs[0], "交界 1 · 波形与梅尔谱", PALETTE["blue"], TINTS["blue"]),
        (xs[1], "交界 2 · Codec 与多流 LM", PALETTE["rust"], TINTS["rust"]),
        (xs[2], "交界 3 · 流时间与 CFG", PALETTE["teal"], TINTS["teal"]),
        (xs[3], "交界 4 · 空间声道与 OLA", PALETTE["plum"], TINTS["plum"]),
    ]

    for i, (jx, jtitle, jec, jfc) in enumerate(j_meta):
        draw_box(ax, jx, 0.86, jw, 5.44, "", fc=jfc, ec=jec, lw=1.35, rounding=0.09)
        draw_box(ax, jx + 0.08, 5.84, jw - 0.16, 0.36, jtitle,
                 fc=jec, ec=jec, lw=0.7, fontsize=8.2, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        if i < 3:
            draw_arrow(ax, (jx + jw + 0.02, 4.24), (xs[i + 1] - 0.02, 4.24), color=PALETTE["ink"], lw=1.55)

    # ---- Junction 1 (ENLARGED 56% height visual, ALL fonts >= 7.8 pt!) ----
    j0 = xs[0]
    draw_box(ax, j0 + 0.10, 2.74, jw - 0.20, 2.98, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, rounding=0.07)
    ax.text(j0 + jw / 2, 5.52, "2D 梅尔转置 + 因果 STFT", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["blue"], zorder=5)
    # Left (B_mel, L)
    ax.add_patch(Rectangle((j0 + 0.20, 4.42), 1.04, 0.64, facecolor=TINTS["blue"], edgecolor=PALETTE["blue"], lw=1.1, zorder=5))
    ax.text(j0 + 0.72, 4.74, r"$(B_{\mathrm{mel}},L)$", ha="center", va="center", fontsize=7.9, color=PALETTE["blue"], fontweight=600, zorder=6)
    ax.text(j0 + 0.72, 4.28, "Whisper/Qwen", ha="center", va="top", fontsize=7.8, color=PALETTE["muted"], zorder=6)
    draw_arrow(ax, (j0 + 1.28, 4.74), (j0 + 1.90, 4.74), color=PALETTE["blue"], lw=1.35, style="<|-|>,head_length=4.5,head_width=2.8")
    ax.text(j0 + 1.59, 4.92, "swap", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue"], fontweight=600, zorder=6)
    # Right (L, B_mel)
    ax.add_patch(Rectangle((j0 + 1.96, 4.22), 0.96, 1.00, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=5))
    ax.text(j0 + 2.44, 4.82, r"$(L,B_{\mathrm{mel}})$", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(j0 + 2.44, 4.44, "ESPnet", ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], zorder=6)
    # Causal STFT Hann window below
    ax.plot([j0 + 0.22, j0 + 2.94], [3.16, 3.16], color=PALETTE["slate"], lw=0.95, zorder=5)
    ax.plot([j0 + 1.94, j0 + 1.94], [3.04, 3.84], color=PALETTE["rust"], lw=1.25, ls="--", zorder=6)
    wt_c = np.linspace(0, 1, 50)
    ax.fill_between(j0 + 0.56 + 1.38 * wt_c, 3.16, 3.16 + 0.54 * np.sin(np.pi * wt_c) ** 2, color=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.1, zorder=5)
    ax.plot(j0 + 1.26 + 1.38 * wt_c, 3.16 + 0.50 * np.sin(np.pi * wt_c) ** 2, color=PALETTE["rust"], lw=1.15, ls=":", zorder=6)
    ax.text(j0 + 1.26, 2.92, "center=False (因果)", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(j0 + 2.48, 3.74, "未来泄漏", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], fontweight=600, zorder=6)

    draw_box(ax, j0 + 0.10, 1.62, jw - 0.20, 1.00,
             "• wav.T 扩维，禁隐式广播\n"
             "• 锁定 HTK vs Slaney 标度\n"
             "• assert center is False",
             fc="#FFFFFF", ec=PALETTE["slate"], lw=0.95, fontsize=7.8, ha="left", pad_x=0.12, rounding=0.06)
    draw_box(ax, j0 + 0.10, 0.94, jw - 0.20, 0.60,
             "事故：半窗未来泄漏 /\n错位 2–3 梅尔带",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.5, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)

    # ---- Junction 2 (ENLARGED 3D Cuboids + GQA repeat, ZERO box overflow!) ----
    j1 = xs[1]
    draw_box(ax, j1 + 0.10, 2.74, jw - 0.20, 2.98, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, rounding=0.07)
    ax.text(j1 + jw / 2, 5.52, r"3D 轴转置 $(B,Q,T)\to(B,T,Q)$", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["rust"], zorder=5)
    # Left 3D Cuboid: (B, Q, T)
    draw_3d_cuboid(j1 + 0.34, 4.12, 0.88, 0.64, 0.20, 0.18,
                   fc_front=TINTS["blue"], fc_top="#D6E6F4", fc_side="#C4DCEF", ec=PALETTE["blue"], n_rows=3, n_cols=5)
    ax.text(j1 + 0.78, 3.98, "T", ha="center", va="top", fontsize=8.0, color=PALETTE["blue"], fontweight=600)
    ax.text(j1 + 0.25, 4.44, "Q", ha="right", va="center", fontsize=8.0, color=PALETTE["blue"], fontweight=600)
    ax.text(j1 + 0.78, 3.52, "(B, Q, T)", ha="center", va="center", fontsize=7.9, color=PALETTE["blue"], fontweight=600)

    draw_arrow(ax, (j1 + 1.48, 4.50), (j1 + 1.98, 4.50), color=PALETTE["teal"], lw=1.7, style="-|>,head_length=5.2,head_width=3.2")
    ax.text(j1 + 1.73, 4.68, "swap", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 1.66, 4.24, "禁reshape", ha="center", va="top", fontsize=7.0, color=PALETTE["rust"], fontweight=600,
            bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.92), zorder=7)

    # Right 3D Cuboid: (B, T, Q)
    draw_3d_cuboid(j1 + 2.06, 3.98, 0.56, 0.92, 0.18, 0.16,
                   fc_front=TINTS["teal"], fc_top="#D3EAE3", fc_side="#BEE0D6", ec=PALETTE["teal"], n_rows=5, n_cols=3)
    ax.text(j1 + 2.34, 3.86, "Q", ha="center", va="top", fontsize=8.0, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 2.86, 4.46, "T", ha="left", va="center", fontsize=8.0, color=PALETTE["teal"], fontweight=600)
    ax.text(j1 + 2.38, 3.52, "(B, T, Q)", ha="center", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600)

    # Prominent GQA repeat vs tile pill
    draw_box(ax, j1 + 0.18, 2.86, 2.80, 0.46, "GQA: repeat [K1,K1,K2,K2] (禁 tile)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.4, text_color=PALETTE["teal"], fontweight=600, rounding=0.05)

    draw_box(ax, j1 + 0.10, 1.62, jw - 0.20, 1.00,
             "• Codec (Mimi/DAC): (B, Q, T)\n"
             "• 多流 LM (Moshi): (B, T, Q)\n"
             "• assert np.swapaxes(c, 1, 2)",
             fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.7, ha="left", pad_x=0.12, rounding=0.06)
    draw_box(ax, j1 + 0.10, 0.94, jw - 0.20, 0.60,
             "事故：T=Q 时 reshape 不报错\n静默崩坏至 SNR < 0 dB",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.5, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)

    # ---- Junction 3 (ENLARGED Dual Flow-Time Axes + CFG, ALL fonts >= 7.5 pt!) ----
    j2 = xs[2]
    draw_box(ax, j2 + 0.10, 2.74, jw - 0.20, 2.98, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, rounding=0.07)
    ax.text(j2 + jw / 2, 5.52, "流时间反号 + CFG 换算", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["teal"], zorder=5)
    # Forward OT-CFM axis
    draw_arrow(ax, (j2 + 0.50, 4.86), (j2 + 2.66, 4.86), color=PALETTE["teal"], lw=2.0)
    ax.scatter([j2 + 0.50, j2 + 2.66], [4.86, 4.86], s=32, color=[PALETTE["slate"], PALETTE["teal"]], zorder=6)
    ax.text(j2 + 0.50, 4.62, r"$\mathbf{x}_0$ 噪", ha="center", va="top", fontsize=7.7, color=PALETTE["slate"], fontweight=600)
    ax.text(j2 + 2.66, 4.62, r"$\mathbf{x}_1$ 数据", ha="center", va="top", fontsize=7.7, color=PALETTE["teal"], fontweight=600)
    ax.text(j2 + 1.58, 5.02, r"OT-CFM: $\tau: 0\to 1,\ \mathbf{v}_{\mathrm{OT}}$", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight=600)

    # Reverse EDM/DDPM axis
    draw_arrow(ax, (j2 + 2.66, 3.92), (j2 + 0.50, 3.92), color=PALETTE["rust"], lw=2.0)
    ax.scatter([j2 + 0.50, j2 + 2.66], [3.92, 3.92], s=32, color=[PALETTE["rust"], PALETTE["slate"]], zorder=6)
    ax.text(j2 + 1.58, 4.08, r"EDM: $s=1-\tau,\ \mathbf{v}_{\mathrm{rev}}=-\mathbf{v}_{\mathrm{OT}}$", ha="center", va="bottom", fontsize=7.6, color=PALETTE["rust"], fontweight=600)

    # CFG conversion pill
    draw_box(ax, j2 + 0.26, 2.90, 2.64, 0.62,
             "CFG 精确换算：\n" + r"$\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.0, fontsize=7.9, text_color=PALETTE["ochre"], fontweight=600, rounding=0.05)

    draw_box(ax, j2 + 0.10, 1.62, jw - 0.20, 1.00,
             "• OT-CFM: " + r"$\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$" + "\n"
             "• 逆向速度严格反号 " + r"$\mathbf{v}_{\mathrm{rev}}=-\mathbf{v}_{\mathrm{OT}}$" + "\n"
             "• 偶数级 FSQ 必用预平移",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.7, ha="left", pad_x=0.12, rounding=0.06)
    draw_box(ax, j2 + 0.10, 0.94, jw - 0.20, 0.60,
             "事故：速度反号成纯噪 /\n丢边界码点",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.5, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)

    # ---- Junction 4 (ENLARGED FuMa -> AmbiX Wiring + OLA, ALL fonts >= 7.8 pt!) ----
    j3 = xs[3]
    draw_box(ax, j3 + 0.10, 2.74, jw - 0.20, 2.98, "", fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, rounding=0.07)
    ax.text(j3 + jw / 2, 5.52, "FuMa → AmbiX 重排 + OLA", ha="center", va="center", fontsize=8.0, fontweight=600, color=PALETTE["plum"], zorder=5)
    fuma_l = [r"$W/\sqrt{2}$", "X", "Y", "Z"]
    ambix_l = ["W", "Y", "Z", "X"]
    perm_map = [(0, 0, PALETTE["blue"]), (1, 3, PALETTE["rust"]), (2, 1, PALETTE["teal"]), (3, 2, PALETTE["plum"])]
    wy_top, wy_step = 5.00, 0.34
    ax.text(j3 + 0.54, 5.26, "FuMa", ha="center", va="center", fontsize=7.8, color=PALETTE["slate"], fontweight=600)
    ax.text(j3 + 2.62, 5.26, "AmbiX", ha="center", va="center", fontsize=7.8, color=PALETTE["plum"], fontweight=600)
    for k in range(4):
        yk = wy_top - k * wy_step
        ax.text(j3 + 0.72, yk, fuma_l[k], ha="right", va="center", fontsize=7.8, color=PALETTE["ink"], fontweight=600)
        ax.text(j3 + 2.46, yk, ambix_l[k], ha="left", va="center", fontsize=7.8, color=PALETTE["plum"], fontweight=600)
    for s_i, d_i, col in perm_map:
        ys = wy_top - s_i * wy_step
        yd = wy_top - d_i * wy_step
        draw_arrow(ax, (j3 + 0.80, ys), (j3 + 2.38, yd), color=col, lw=1.35, style="-|>,head_length=4.4,head_width=2.6")
    ax.text(j3 + 1.58, 5.08, r"$\times\sqrt{2}$", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue"], fontweight=600)

    # Overlapping Hann OLA waves
    ola_t = np.linspace(0, 1, 40)
    for ox_s, oc in [(j3 + 0.30, PALETTE["plum"]), (j3 + 0.94, PALETTE["teal"]), (j3 + 1.58, PALETTE["blue"])]:
        ax.plot(ox_s + 1.28 * ola_t, 3.16 + 0.44 * np.sin(np.pi * ola_t) ** 2, color=oc, lw=1.35, zorder=5)
    ax.text(j3 + jw / 2, 2.92, "互补重叠相加 OLA（消爆音）", ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], fontweight=600, zorder=6)

    draw_box(ax, j3 + 0.10, 1.62, jw - 0.20, 1.00,
             "• AmbiX: [W, Y, Z, X]\n"
             "• 重排 x[[0, 2, 3, 1]] 且 W×√2\n"
             "• 因果环形历史缓冲 + OLA",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=0.95, fontsize=7.8, ha="left", pad_x=0.12, rounding=0.06)
    draw_box(ax, j3 + 0.10, 0.94, jw - 0.20, 0.60,
             "事故：声源偏转 90° /\n块边界爆音",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.95, fontsize=7.5, text_color=PALETTE["rust"], fontweight=600, rounding=0.05)

    # Bottom assertion discipline strip
    draw_box(ax, 0.18, 0.16, 13.24, 0.54,
             "全局防静默错位断言：锁定 F = N_fft/2 + 1  ·  禁止漏传 cu_seqlens  ·  单测覆盖 T = Q 边界",
             fc=PALETTE["bg"], ec=PALETTE["ochre"], lw=1.15, fontsize=8.15, text_color=PALETTE["ink"], fontweight=600, rounding=0.07)

    return save_concept_png(fig, FIG_DIR / "fig140_concept_tensor_axis_bridge.png")


def make_fig141_concept_six_layer_triage_map() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.8), (0, 13.6), (0, 6.8),
        "六级语音与全模态智能体分支排障流程图（症状入口 → 探针判定 → Pass 推进 / Fail 靶向修复）",
    )

    # Top discipline bar
    draw_box(ax, 0.18, 6.26, 13.24, 0.36,
             "排障铁律：按物理信号链自左向右逐级探针隔离，通过（绿）才进下一级，异常（红）立即落底靶向修复！",
             fc=PALETTE["slate"], ec=PALETTE["slate"], lw=0.8, fontsize=8.1, text_color="#FFFFFF", rounding=0.06, fontweight=600)

    def draw_decision_stage(
        sx: float, y_base: float, tag: str, title: str, probe: str, fix: str,
        ec: str, fc: str, *, is_last_in_row: bool = False,
    ) -> tuple[float, float, float, float]:
        """Draw 1 branching diagnostic stage: Probe Card -> Diamond Gate -> Fail Fix Box."""
        sw = 3.26
        cx = sx + sw / 2.0
        # 1. Probe card on top
        p_y, p_h = y_base + 1.66, 0.94
        draw_box(ax, sx, p_y, sw, p_h, "", fc=fc, ec=ec, lw=1.15, rounding=0.07)
        draw_box(ax, sx + 0.08, p_y + p_h - 0.34, sw - 0.16, 0.28, f"{tag} · {title}",
                 fc=ec, ec=ec, lw=0.7, fontsize=7.9, text_color="#FFFFFF", rounding=0.04, fontweight=600)
        ax.text(cx, p_y + 0.30, probe, ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], linespacing=1.28, zorder=5)

        # 2. Diamond Pass/Fail Gate in middle
        dy = y_base + 1.12
        dhw, dhh = 0.86, 0.34
        diamond = Polygon([(cx, dy + dhh), (cx + dhw, dy), (cx, dy - dhh), (cx - dhw, dy)],
                          closed=True, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=1.2, zorder=5)
        ax.add_patch(diamond)
        ax.text(cx, dy, "探针正常?", ha="center", va="center", fontsize=7.6, fontweight=600, color=PALETTE["ink"], zorder=6)
        draw_arrow(ax, (cx, p_y - 0.02), (cx, dy + dhh + 0.02), color=PALETTE["slate"], lw=1.25, style="-|>,head_length=4.4,head_width=2.6")

        # 3. Fail (Red downward) -> Targeted Fix box
        f_y, f_h = y_base, 0.56
        draw_arrow(ax, (cx, dy - dhh - 0.02), (cx, f_y + f_h + 0.02), color=PALETTE["rust"], lw=1.55, style="-|>,head_length=4.8,head_width=2.8")
        ax.text(cx + 0.12, (dy - dhh + f_y + f_h) / 2.0, "异常", ha="left", va="center", fontsize=7.55, fontweight=600, color=PALETTE["rust"], zorder=6)
        draw_box(ax, sx + 0.06, f_y, sw - 0.12, f_h, fix,
                 fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.0, fontsize=7.6, text_color=PALETTE["rust"], fontweight=600, rounding=0.06)

        return (cx + dhw, dy, sx, p_y + p_h / 2.0)

    # ---- Entry Symptom Pill (Top-Left) ----
    draw_box(ax, 0.18, 4.78, 1.48, 1.24,
             "线上症状入口\n自打断 / 音画漂\n幻觉 / 并发卡顿\n安全越狱异常",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, fontsize=7.7, text_color=PALETTE["rust"], fontweight=600, rounding=0.09)
    draw_arrow(ax, (1.69, 5.54), (2.02, 5.54), color=PALETTE["ink"], lw=1.7)

    # ---- Top Row: L1 -> L2 -> L3 (y_base = 3.44, 1-to-1 aligned with §21.3.2 & fig84!) ----
    top_stages = [
        (2.04, "L1", "声学采集与回声", r"探针：双声道 $\mathrm{ERLE}$" + "\n4–7.5 kHz · AudioWorklet", "恢复 AEC 参考 · 切宽带麦\n独立线程环形缓冲", PALETTE["rust"], TINTS["rust"]),
        (5.84, "L2", "前端与编解码", r"探针：HTK/Slaney · 声调 $f_0$" + "\n流式块边界 OLA 爆音", "锁死梅尔标度 · Split-RVQ\n因果卷积缓存 + 互补 OLA", PALETTE["blue"], TINTS["blue"]),
        (9.64, "L3", "主干与 TMRoPE", "探针：EBU R37 [-60,+40] ms\n80 ms 网格 · 滑窗 KV", "四舍五入物理时钟 · 12.5 Hz FP8\n淘汰后执行 RoPE 平移", PALETTE["plum"], TINTS["plum"]),
    ]
    top_pts = []
    for idx, (sx, tag, title, probe, fix, ec, fc) in enumerate(top_stages):
        pts = draw_decision_stage(sx, 3.44, tag, title, probe, fix, ec, fc, is_last_in_row=(idx == 2))
        top_pts.append(pts)

    # Green Pass connectors L1 -> L2 and L2 -> L3
    for i in range(2):
        rx, dy, _, _ = top_pts[i]
        _, _, next_sx, next_py = top_pts[i + 1]
        mid_x = next_sx - 0.26
        ax.plot([rx + 0.02, mid_x, mid_x], [dy, dy, next_py], color=PALETTE["teal"], lw=1.65, zorder=5)
        draw_arrow(ax, (mid_x, next_py), (next_sx - 0.02, next_py), color=PALETTE["teal"], lw=1.65)
        ax.text(rx + 0.34, dy + 0.14, "通过", ha="center", va="bottom", fontsize=7.6, fontweight=600, color=PALETTE["teal"], zorder=6)

    # ---- Bottom Row: L4 -> L5 -> L6 -> Healthy Release (y_base = 0.24) ----
    bot_stages = [
        (0.76, "L4", "遗忘与 RL 对齐", r"探针：声学权重 $\alpha_{\mathrm{aud}}$" + "\nGRPO 零方差坍塌率", "50% 文本回放 · MGRD 锚定\n难度过滤 + GSPO 序列比", PALETTE["teal"], TINTS["teal"]),
        (4.56, "L5", "全双工与状态机", r"探针：已播差值 · 代际 $r=g_j$" + "\n停顿抢话率 · 尾延迟方差", "五态 FSM + Smart-Turn\n按已播毫秒回滚 · 代际围栏", PALETTE["ochre"], TINTS["ochre"]),
        (8.36, "L6", "流式服务与量化", r"探针：帧移 $\mathrm{RTF}_{\mathrm{hop}}$" + "\nRAVDESS 情感 · 前缀缓存", "Thinker–Talker 解耦 · FP8\n声码末层 FP32 · 冻结前缀", PALETTE["slate"], TINTS["slate"]),
    ]
    bot_pts = []
    for idx, (sx, tag, title, probe, fix, ec, fc) in enumerate(bot_stages):
        pts = draw_decision_stage(sx, 0.24, tag, title, probe, fix, ec, fc, is_last_in_row=(idx == 2))
        bot_pts.append(pts)

    # Clean Z-flow Pass highway from L3 Pass -> Central Gutter (y=3.14) -> L4 Entry!
    l3_rx, l3_dy, _, _ = top_pts[2]
    _, _, l4_sx, l4_py = bot_pts[0]
    ax.plot([l3_rx + 0.02, 13.26, 13.26, 0.36, 0.36], [l3_dy, l3_dy, 3.14, 3.14, l4_py],
            color=PALETTE["teal"], lw=1.7, zorder=5)
    draw_arrow(ax, (0.36, l4_py), (l4_sx - 0.02, l4_py), color=PALETTE["teal"], lw=1.7)
    ax.text(l3_rx + 0.42, l3_dy + 0.14, "通过", ha="center", va="bottom", fontsize=7.6, fontweight=600, color=PALETTE["teal"], zorder=6)
    draw_box(ax, 3.80, 3.00, 6.00, 0.28, "L1–L3 采集 / 编解码 / 主干正常 → 进入 L4–L6 对齐与运行时排查",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.85, fontsize=7.55, text_color=PALETTE["teal"], fontweight=600, rounding=0.05, zorder=6)

    # Green Pass connectors L4 -> L5 and L5 -> L6
    for i in range(2):
        rx, dy, _, _ = bot_pts[i]
        _, _, next_sx, next_py = bot_pts[i + 1]
        mid_x = next_sx - 0.26
        ax.plot([rx + 0.02, mid_x, mid_x], [dy, dy, next_py], color=PALETTE["teal"], lw=1.65, zorder=5)
        draw_arrow(ax, (mid_x, next_py), (next_sx - 0.02, next_py), color=PALETTE["teal"], lw=1.65)
        ax.text(rx + 0.34, dy + 0.14, "通过", ha="center", va="bottom", fontsize=7.6, fontweight=600, color=PALETTE["teal"], zorder=6)

    # L6 Pass -> SLO Healthy Release Pill
    l6_rx, l6_dy, _, _ = bot_pts[2]
    draw_arrow(ax, (l6_rx + 0.02, l6_dy), (12.06, l6_dy), color=PALETTE["teal"], lw=1.8)
    ax.text(l6_rx + 0.56, l6_dy + 0.14, "全部通过", ha="center", va="bottom", fontsize=7.6, fontweight=600, color=PALETTE["teal"], zorder=6)
    draw_box(ax, 12.10, 0.86, 1.32, 1.00,
             "SLO 达标\n健康放行\n持续遥测",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, fontsize=8.0, text_color=PALETTE["teal"], fontweight=600, rounding=0.10)

    return save_concept_png(fig, FIG_DIR / "fig141_concept_six_layer_triage_map.png")


def make_fig142_concept_gate3_math_unification() -> Path:
    fig, ax = setup_canvas(
        (13.6, 6.8), (0, 13.6), (0, 6.8),
        "三层数学依赖网络：底层 4 基础关卡 → 关卡 3 工具箱 (§22.1–§22.6) → 全书工程主干章节",
    )

    # ---- Tier Labels on Left Edge? No, clean horizontal tier header tags to keep full width ----
    # ---- TOP TIER (y = 5.26 .. 6.26): Host Engineering Chapters (Ch 10, 15, 13, 14, 12, 16/18) ----
    chapters = [
        (0.18, 2.04, "Ch 10 · 后训练与 RL", "音频 RL / 偏好对齐\n(+Ch 5 热词 · Ch 8)", PALETTE["rust"], TINTS["rust"]),
        (2.40, 2.04, "Ch 16 · 扩散音频 LM", "DIFFA-2 / LLaDA-TTS\n块扩散流式 KV", PALETTE["plum"], TINTS["plum"]),
        (4.62, 1.98, "Ch 14 · 评测红线", "对比表征与分布距离\n(+Ch 7 CLAP · Ch 8)", PALETTE["blue"], TINTS["blue"]),
        (6.84, 2.04, "Ch 15 · 空间与阵列", "FOA / SO(3) 空间音频\n直连姊妹书前端", PALETTE["teal"], TINTS["teal"]),
        (9.08, 2.08, "Ch 11 & 12 · 双工智能体", "四态轮次 CTMC / 停顿风险\n并发排队尾延迟 SLO", PALETTE["ochre"], TINTS["ochre"]),
        (11.34, 2.08, "Ch 13 · Serving 量化", "三子系统 KKT 异构位宽\n(+Ch 17 对抗曲率界)", PALETTE["slate"], TINTS["slate"]),
    ]
    ch_centers = []
    for cx0, cw, chead, cbody, cec, cfc in chapters:
        draw_box(ax, cx0, 5.24, cw, 1.04, "", fc=cfc, ec=cec, lw=1.2, rounding=0.08)
        draw_box(ax, cx0 + 0.06, 5.90, cw - 0.12, 0.30, chead, fc=cec, ec=cec, lw=0.7, fontsize=7.8, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        ax.text(cx0 + cw / 2, 5.56, cbody, ha="center", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.28, zorder=5)
        ch_centers.append(cx0 + cw / 2)

    # ---- MIDDLE TIER (y = 2.52 .. 4.46): Appendix C Gate 3 Six Math Toolboxes (§22.1 .. §22.6) ----
    # Prerequisite pills docked cleanly at bottom of each card (ZERO spaghetti crossing arrows!)
    gate_colors = {
        "1A": (PALETTE["teal"], TINTS["teal"]),
        "1B": (PALETTE["rust"], TINTS["rust"]),
        "2a": (PALETTE["blue"], TINTS["blue"]),
        "2b": (PALETTE["plum"], TINTS["plum"]),
    }
    toolboxes = [
        (0.18, 2.10, "§22.1 音频 RL/DiffRO",
         [r"$k_3(\rho_{\mathrm{ref}})=\rho_{\mathrm{ref}}-1-\ln\rho_{\mathrm{ref}}$",
          r"GSPO: $s_j=(\prod_t\rho_t)^{1/L}$",
          r"($\rho_{\mathrm{ref}}\neq\rho_t\neq$奖励 $r$)"],
         ["1A", "1B"], PALETTE["rust"], TINTS["rust"]),
        (2.42, 2.10, "§22.2 吸收态扩散",
         [r"反幂等 $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$",
          r"(非幂等；$-\mathbf{Q}_{\mathrm{abs}}$ 幂等)",
          r"$e^{\Lambda\mathbf{Q}_{\mathrm{abs}}}$ · VRPO 对偶"],
         ["2b"], PALETTE["plum"], TINTS["plum"]),
        (4.66, 2.10, "§22.3 InfoNCE / FAD",
         [r"$I\geq\ln K-\mathcal{L}_{\mathrm{InfoNCE}}$",
          "PSD 安全 Bures 距离",
          r"$1/n$ 外推无偏 $\mathrm{FAD}_\infty$"],
         ["1A", "2a"], PALETTE["blue"], TINTS["blue"]),
        (6.90, 2.10, r"§22.4 FOA 与 $\mathrm{SO}(3)$",
         [r"$\vec{I}_a=\mathrm{Re}\{W_{\mathrm{FOA}}^*\vec{v}\}$",
          r"$\mathrm{diag}(1,\mathbf{D}^{(1)}(\mathbf{R}))$",
          "4×4 正交旋转等变"],
         ["1A", "1B"], PALETTE["teal"], TINTS["teal"]),
        (9.14, 2.06, "§22.5 排队与轮次",
         [r"Kingman 尾延迟 $W_q$",
          r"竞争风险 $\dot{\mathbf{p}}=\mathbf{p}\mathbf{Q}$",
          "回馈 vs 打断风险率"],
         ["1B", "2b"], PALETTE["ochre"], TINTS["ochre"]),
        (11.34, 2.08, "§22.6 海森量化 KKT",
         [r"$\Delta\mathcal{L}\approx\frac{1}{2}\mathrm{tr}(\mathbf{H})\sigma_q^2$",
          r"峰度 $\kappa\mapsto B_\ell^*$ 最优位宽",
          "高敏感层高比特保护"],
         ["1A", "2a"], PALETTE["slate"], TINTS["slate"]),
    ]
    tb_centers = []
    for tx0, tw, thead, tlines, prereqs, tec, tfc in toolboxes:
        draw_box(ax, tx0, 2.52, tw, 1.92, "", fc="#FFFFFF", ec=tec, lw=1.25, rounding=0.08)
        draw_box(ax, tx0 + 0.06, 4.04, tw - 0.12, 0.32, thead, fc=tec, ec=tec, lw=0.7, fontsize=7.8, text_color="#FFFFFF", rounding=0.05, fontweight=600)
        for li, ltxt in enumerate(tlines):
            ax.text(tx0 + tw / 2, 3.78 - li * 0.36, ltxt, ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)
        # Docked color-coded prerequisite pills along bottom edge of card
        pw_p = 0.50
        pgap_p = 0.10
        tot_w = len(prereqs) * pw_p + (len(prereqs) - 1) * pgap_p
        px_start = tx0 + tw / 2.0 - tot_w / 2.0 + 0.18
        ax.text(px_start - 0.08, 2.70, "前置:", ha="right", va="center", fontsize=7.1, color=PALETTE["muted"], fontweight=600, zorder=6)
        for pi, gkey in enumerate(prereqs):
            gec, gfc = gate_colors[gkey]
            draw_box(ax, px_start + pi * (pw_p + pgap_p), 2.58, pw_p, 0.24, gkey,
                     fc=gec, ec=gec, lw=0.6, fontsize=7.2, text_color="#FFFFFF", fontweight=600, rounding=0.04, zorder=6)
        tb_centers.append(tx0 + tw / 2)

    # 1-to-1 vertical dependency edges matching Ch 21 summary table (§22.5 -> Ch 11 & 10; §22.6 -> Ch 13)!
    mid_to_top_primary = [
        (0, 0, 0.0, 0.0, PALETTE["rust"]),    # §22.1 -> Ch 10
        (1, 1, 0.0, 0.0, PALETTE["plum"]),    # §22.2 -> Ch 16
        (2, 2, 0.0, 0.0, PALETTE["blue"]),    # §22.3 -> Ch 14 (+Ch 7/8)
        (3, 3, 0.0, 0.0, PALETTE["teal"]),    # §22.4 -> Ch 15
        (4, 4, 0.0, 0.0, PALETTE["ochre"]),   # §22.5 -> Ch 11 & 12
        (5, 5, 0.0, 0.0, PALETTE["slate"]),   # §22.6 -> Ch 13
    ]
    for si, di, sx_off, dx_off, col in mid_to_top_primary:
        p0 = (tb_centers[si] + sx_off, 4.46)
        p1 = (ch_centers[di] + dx_off, 5.21)
        draw_arrow(ax, p0, p1, color=col, lw=1.6, rad=0.0)

    # Secondary cross-link (§22.5 Kingman serving tail latency -> Ch 13 Serving) cleanly routed across the open gap
    draw_arrow(ax, (tb_centers[4] + 0.32, 4.46), (ch_centers[5] - 0.32, 5.21), color=PALETTE["ochre"], lw=1.2, ls="--", rad=-0.06)

    # Clean tier-progression strip (ZERO spaghetti crossing arrows!)
    draw_box(ax, 0.28, 2.00, 13.00, 0.34,
             "▲  色标前置映射（零交叉线）：各 §22.x 底部彩色标签 [1A] [1B] [2a] [2b] 对应下方四座基础数学关卡  ▲",
             fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.95, fontsize=7.65, text_color=PALETTE["slate"], fontweight=600, rounding=0.06, zorder=4)

    # ---- BOTTOM FOUNDATION TIER (y = 0.88 .. 1.82): 4 Gate 1/2 Engines (STFT moved cleanly into Gate 1B!) ----
    foundations = [
        (0.28, 3.04, "1A", "关卡 1A（Ch0 §0.1）", "采样定理 · 分贝 · 交叉熵/KL", PALETTE["teal"], TINTS["teal"]),
        (3.60, 3.04, "1B", "关卡 1B（Ch0 §0.2）", "STFT · Transformer · RoPE", PALETTE["rust"], TINTS["rust"]),
        (6.92, 3.04, "2a", "关卡 2a（Ch3–5）", "VQ 信息瓶颈 · CTC · 互信息", PALETTE["blue"], TINTS["blue"]),
        (10.24, 3.04, "2b", "关卡 2b（Ch4–6）", "OT-CFM 流匹配 · 马尔可夫传输", PALETTE["plum"], TINTS["plum"]),
    ]
    for fx0, fw, fbadge, fhead, fbody, fec, ffc in foundations:
        draw_box(ax, fx0, 0.86, fw, 0.94, "", fc=ffc, ec=fec, lw=1.25, rounding=0.08)
        draw_box(ax, fx0 + 0.12, 1.44, 0.44, 0.26, fbadge, fc=fec, ec=fec, lw=0.6, fontsize=7.5,
                 text_color="#FFFFFF", fontweight=600, rounding=0.04, zorder=6)
        ax.text(fx0 + 0.66, 1.57, fhead, ha="left", va="center", fontsize=8.0, fontweight=600, color=fec, zorder=5)
        ax.text(fx0 + fw / 2, 1.12, fbody, ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], zorder=5)

    # Bottom NumPy verification closure ribbon (Layer-3 filename removed!)
    draw_box(ax, 0.18, 0.16, 13.24, 0.50,
             "零跳步可验证闭环：底层四座基础关卡（发动机）→ 关卡 3 六大工具箱（仪表盘），全部由纯 NumPy 独立数值实证",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=8.05, text_color=PALETTE["teal"], fontweight=600, rounding=0.07)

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
