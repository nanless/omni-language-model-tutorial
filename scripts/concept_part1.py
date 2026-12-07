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
    fontsize: float = 8.4,
    text_color: str = "#1C1E21",
    rounding: float = 0.08,
    ha: str = "center",
    va: str = "center",
    linestyle: str = "-",
    ls: str | None = None,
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
        zorder=zorder,
    )
    ax.add_patch(patch)
    tx = x + w / 2.0 if ha == "center" else x + 0.08
    ty = y + h / 2.0 if va == "center" else y + h - 0.12
    ax.text(tx, ty, text, ha=ha, va=va, fontsize=fontsize, color=text_color, zorder=zorder + 1, linespacing=1.28)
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
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6,head_width=3.6",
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
# Chapter 0 Concept Diagrams: fig88 .. fig92
# ---------------------------------------------------------------------------

def make_fig88_concept_gate_roadmap() -> Path:
    fig, ax = setup_canvas((12.4, 4.7), (0, 12.4), (0, 4.7), "全书四级数学与深度学习关卡阶梯（零先用后定义路线图）")

    gates = [
        (0.25, "关卡 1A（第 0 章上）", "信号与概率基础",
         "• 奈奎斯特采样与混叠\n• 均匀 PCM / SQNR / dB\n• Softmax、温度与交叉熵\n• KL 散度与困惑度 PPL",
         "支撑：第 1、10、13 章", TINTS["blue"], PALETTE["blue"]),
        (2.70, "关卡 1B（第 0 章中）", "频谱与 Transformer",
         "• STFT、周期 Hann 与 COLA\n• HTK/Slaney 梅尔滤波器组\n• 1D 卷积步长与感受野\n• 因果 GQA、KV 显存与 RoPE",
         "支撑：第 2、4、12 章", TINTS["teal"], PALETTE["teal"]),
        (5.15, "关卡 2a（第 0 章下）", "离散量化原语",
         "• VQ-VAE 与直通估计 STE\n• EMA 更新与死码重启\n• 多级残差量化 RVQ\n• 隐式格点量化 FSQ / BSQ",
         "支撑：第 3 章（编解码核心）", TINTS["ochre"], PALETTE["ochre"]),
        (7.60, "关卡 2b（第 0 章下）", "对齐与流匹配生成",
         "• 多码本延迟调度矩阵\n• 3D TMRoPE 时钟坐标\n• CTC 前向动态规划 DP\n• OT-CFM 直线 ODE 与 CFG",
         "支撑：第 4～9、17～18 章", TINTS["rust"], PALETTE["rust"]),
        (10.05, "关卡 3（附录 C 按需）", "前沿进阶专题工具箱",
         "• 音频 RL：GRPO / GSPO / DiffRO\n• 离散掩码扩散 ELBO\n• FOA 空间球谐与阵列衔接\n• Hessian 异构量化与 Roofline",
         "支撑：第 11、12、14～16 章", TINTS["plum"], PALETTE["plum"]),
    ]

    for idx, (gx, tag, head, body, foot, fc, ec) in enumerate(gates):
        draw_box(ax, gx, 0.35, 2.12, 3.95, "", fc=fc, ec=ec, lw=1.35, rounding=0.12)
        draw_box(ax, gx + 0.08, 3.68, 1.96, 0.50, tag, fc=ec, ec=ec, lw=0.8, fontsize=8.2, text_color="#FFFFFF", rounding=0.08)
        ax.text(gx + 1.06, 3.36, head, ha="center", va="center", fontsize=9.1, color=ec)
        ax.text(gx + 0.14, 2.98, body, ha="left", va="top", fontsize=7.8, color=PALETTE["ink"], linespacing=1.42)
        draw_box(ax, gx + 0.10, 0.48, 1.92, 0.46, foot, fc="#FFFFFF", ec=ec, lw=0.8, fontsize=7.6, text_color=ec, rounding=0.06)
        if idx < len(gates) - 1:
            draw_arrow(ax, (gx + 2.15, 2.32), (gates[idx + 1][0] - 0.03, 2.32), color=PALETTE["slate"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig88_concept_gate_roadmap.png")


def make_fig89_concept_stft_uncertainty() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    fig.subplots_adjust(wspace=0.25)
    fig.suptitle("Gabor 时频不确定性原理（Δt · Δf ≥ 1/4π）与多分辨率 STFT 动机", fontsize=10.8, y=1.01)

    configs = [
        ("(a) 短窗 N=128 (8 ms)\n时间敏锐 · 频率模糊", 8, 3, PALETTE["rust"], TINTS["rust"],
         "擅长捕捉爆破音 /p/, /t/ 瞬态\n但基频谐波混叠难以分辨"),
        ("(b) 语音标准窗 N=400 (25 ms)\n时频折中 · 共振峰平衡", 4, 6, PALETTE["teal"], TINTS["teal"],
         "Whisper / HuBERT / Mel 标准\n兼顾音素转移与第一/二共振峰"),
        ("(c) 长窗 N=2048 (128 ms)\n频率极细 · 时间拖尾", 2, 12, PALETTE["blue"], TINTS["blue"],
         "精确分辨窄带谐波与乐器音高\n但瞬态起音在时间轴严重涂抹"),
    ]
    for ax, (title, nx, ny, ec, fc, note) in zip(axes, configs):
        ax.set_xlim(0, 10)
        ax.set_ylim(-1.8, 10)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        dx = 9.0 / nx
        dy = 7.6 / ny
        for ix in range(nx):
            for iy in range(ny):
                highlight = (ix == nx // 2 and iy == ny // 2)
                rect = Rectangle((0.6 + ix * dx, 1.4 + iy * dy), dx * 0.94, dy * 0.92,
                                 facecolor=ec if highlight else fc,
                                 edgecolor=ec, linewidth=1.0 if highlight else 0.7, alpha=0.88 if highlight else 0.72)
                ax.add_patch(rect)
        # Axes arrows
        draw_arrow(ax, (0.55, 1.25), (9.85, 1.25), color=PALETTE["ink"], lw=1.1)
        draw_arrow(ax, (0.55, 1.25), (0.55, 9.35), color=PALETTE["ink"], lw=1.1)
        ax.text(9.75, 0.75, "时间 t", ha="right", fontsize=8.3, color=PALETTE["ink"])
        ax.text(0.55, 9.6, "频率 f", ha="left", fontsize=8.3, color=PALETTE["ink"])
        # Uncertainty area badge
        ax.text(5.1, 0.35, "单格面积 Δt·Δf = 恒定下界", ha="center", va="center", fontsize=7.9, color=ec)
        draw_box(ax, 0.55, -1.65, 9.1, 1.45, note, fc="#FAF8F3", ec=ec, lw=0.9, fontsize=7.9)
        ax.set_title(title, fontsize=9.5, pad=6, color=PALETTE["ink"])

    return save_concept_png(fig, FIG_DIR / "fig89_concept_stft_uncertainty.png")


def make_fig90_concept_causal_gqa() -> Path:
    fig, ax = setup_canvas((12.2, 4.5), (0, 12.2), (0, 4.5), "因果自注意力掩码、分组查询注意力（GQA）与增量 KV Cache 机制")

    # Left panel: 5x5 Causal mask
    draw_box(ax, 0.2, 0.3, 3.55, 3.9, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0)
    ax.text(1.97, 3.96, "(a) 因果掩码 M_causal（禁止偷看未来）", ha="center", va="center", fontsize=8.8, color=PALETTE["ink"])
    cell = 0.54
    x0, y0 = 0.72, 0.78
    for r in range(5):
        ax.text(x0 - 0.16, y0 + (4 - r) * cell + cell / 2, f"q{r+1}", ha="right", va="center", fontsize=7.8)
        ax.text(x0 + r * cell + cell / 2, y0 + 5 * cell + 0.12, f"k{r+1}", ha="center", va="bottom", fontsize=7.8)
        for c in range(5):
            allowed = c <= r
            fc = TINTS["teal"] if allowed else "#EAE6DD"
            ec = PALETTE["teal"] if allowed else "#BDB6A8"
            rect = Rectangle((x0 + c * cell, y0 + (4 - r) * cell), cell * 0.92, cell * 0.92,
                             facecolor=fc, edgecolor=ec, linewidth=0.8)
            ax.add_patch(rect)
            ax.text(x0 + c * cell + cell * 0.46, y0 + (4 - r) * cell + cell * 0.46,
                    "1" if allowed else "-∞", ha="center", va="center",
                    fontsize=7.8, color=PALETTE["teal"] if allowed else PALETTE["muted"])
    ax.text(1.97, 0.48, "每个时间步 t 仅聚合历史 1..t", ha="center", fontsize=7.7, color=PALETTE["muted"])

    # Middle panel: GQA grouping (H_q = 8 sharing H_kv = 2)
    draw_box(ax, 4.0, 0.3, 4.15, 3.9, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0)
    ax.text(6.07, 3.96, "(b) GQA 分组共享（H_q=8 共享 H_kv=2）", ha="center", va="center", fontsize=8.8, color=PALETTE["ink"])
    # Query heads row
    for i in range(8):
        col = PALETTE["blue"] if i < 4 else PALETTE["rust"]
        tfc = TINTS["blue"] if i < 4 else TINTS["rust"]
        qx = 4.22 + i * 0.465
        draw_box(ax, qx, 2.88, 0.40, 0.54, f"Q{i+1}", fc=tfc, ec=col, lw=0.9, fontsize=7.4, rounding=0.05)
        target_x = 5.12 if i < 4 else 7.00
        draw_arrow(ax, (qx + 0.20, 2.86), (target_x, 2.02), color=col, lw=0.95)
    # Shared KV heads
    draw_box(ax, 4.35, 1.38, 1.54, 0.60, "共享 KV 组 1\n(K1, V1)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=8.0)
    draw_box(ax, 6.23, 1.38, 1.54, 0.60, "共享 KV 组 2\n(K2, V2)", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.2, fontsize=8.0)
    draw_box(ax, 4.25, 0.48, 3.65, 0.64, "KV 显存压缩倍率 = H_q / H_kv = 4×\n总字节 = 2 · L · B · H_kv · S · d_h · b",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.8, text_color=PALETTE["teal"])

    # Right panel: Incremental KV Cache step
    draw_box(ax, 8.4, 0.3, 3.6, 3.9, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0)
    ax.text(10.2, 3.96, "(c) 自回归增量 KV Cache 复用", ha="center", va="center", fontsize=8.8, color=PALETTE["ink"])
    draw_box(ax, 8.65, 2.95, 3.10, 0.56, "新输入单步词元 x_t → (q_t, k_t, v_t)", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.9)
    draw_box(ax, 8.65, 1.85, 2.15, 0.66, "已缓存历史\nK_{1:t-1}, V_{1:t-1}", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.0, fontsize=7.8)
    draw_box(ax, 10.90, 1.85, 0.85, 0.66, "追加\nk_t, v_t", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.6)
    draw_arrow(ax, (10.20, 2.92), (11.32, 2.54), color=PALETTE["rust"], lw=1.2)
    draw_arrow(ax, (9.45, 2.92), (9.45, 1.25), color=PALETTE["blue"], lw=1.2, rad=0.22)
    draw_arrow(ax, (10.20, 1.82), (10.20, 1.25), color=PALETTE["teal"], lw=1.2)
    draw_box(ax, 8.65, 0.50, 3.10, 0.70, "q_t · K_{1:t}^T → 输出 h_t\n单步复杂度 O(t) 替代全量重算 O(t²)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.8)

    return save_concept_png(fig, FIG_DIR / "fig90_concept_causal_gqa.png")


def make_fig91_concept_rvq_fsq_geometry() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    fig.subplots_adjust(wspace=0.22)
    fig.suptitle("离散音频量化的两种几何哲学：显式残差逼近 (RVQ) vs. 隐式整数格点 (FSQ)", fontsize=10.8, y=1.01)

    # (a) 2D RVQ residual shrinking vector diagram
    ax = axes[0]
    ax.set_xlim(-0.3, 4.4)
    ax.set_ylim(-0.3, 3.8)
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(True, color="#E2DDD2", linestyle="--", linewidth=0.6)
    ax.set_xlabel("潜空间维度 z₁", fontsize=8.8)
    ax.set_ylabel("潜空间维度 z₂", fontsize=8.8)
    ax.set_title("(a) 多级残差向量量化 (RVQ)：逐级缩小误差半径", fontsize=9.6, pad=7)

    # Codebook-1 centroids
    c1 = np.array([[0.7, 0.6], [2.4, 1.4], [0.9, 2.9], [3.5, 2.9]])
    ax.scatter(c1[:, 0], c1[:, 1], color=PALETTE["slate"], marker="x", s=55, label="第 1 级码本向量 e₁,k")
    z = np.array([3.35, 2.45])
    e1 = np.array([2.4, 1.4])
    e2_end = np.array([3.15, 2.25])
    e3_end = np.array([3.32, 2.42])

    ax.scatter([z[0]], [z[1]], color=PALETTE["rust"], s=85, zorder=6, edgecolor="#111111", label="真实连续潜向量 z_e")
    draw_arrow(ax, (0, 0), tuple(e1), color=PALETTE["blue"], lw=2.0)
    draw_arrow(ax, tuple(e1), tuple(e2_end), color=PALETTE["teal"], lw=2.0)
    draw_arrow(ax, tuple(e2_end), tuple(e3_end), color=PALETTE["ochre"], lw=2.0)
    # Concentric residual circles
    ax.add_patch(Circle(tuple(e1), np.linalg.norm(z - e1), fill=False, edgecolor=PALETTE["blue"], linestyle=":", lw=1.0))
    ax.add_patch(Circle(tuple(e2_end), np.linalg.norm(z - e2_end), fill=False, edgecolor=PALETTE["teal"], linestyle=":", lw=1.0))

    ax.text(1.15, 0.55, "q₁ = e₁ (粗语义/基频)", color=PALETTE["blue"], fontsize=8.2)
    ax.text(2.85, 1.55, "q₂ = e₂ (残差细节)", color=PALETTE["teal"], fontsize=8.2)
    ax.text(3.35, 2.02, "q₃", color=PALETTE["ochre"], fontsize=8.2)
    ax.annotate("z_e ≈ q₁ + q₂ + q₃", xy=tuple(z), xytext=(1.55, 3.25), fontsize=8.4, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # (b) 2D FSQ implicit integer lattice L = [5, 5] => 25 codes
    ax = axes[1]
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlabel("有界坐标 tanh(z₁)·2 → round ∈ {-2,-1,0,1,2}", fontsize=8.6)
    ax.set_ylabel("有界坐标 tanh(z₂)·2 → round", fontsize=8.6)
    ax.set_title("(b) 有限标量量化 (FSQ)：隐式笛卡尔格点零死码", fontsize=9.6, pad=7)

    # Voronoi grid lines
    for v in [-1.5, -0.5, 0.5, 1.5]:
        ax.axvline(v, color="#D5CFC2", linestyle="-", linewidth=0.9)
        ax.axhline(v, color="#D5CFC2", linestyle="-", linewidth=0.9)
    gx, gy = np.meshgrid([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2])
    ax.scatter(gx.ravel(), gy.ravel(), color=PALETTE["teal"], s=58, edgecolor="#111111", zorder=4, label="隐式格点 (L₁×L₂ = 25 码字)")
    # Snap sample points
    samples = [(-1.35, 1.28, -1, 1), (0.72, -1.70, 1, -2), (1.82, 0.35, 2, 0)]
    for sx, sy, tx, ty in samples:
        ax.scatter([sx], [sy], color=PALETTE["rust"], marker="o", s=50, zorder=5)
        draw_arrow(ax, (sx, sy), (tx, ty), color=PALETTE["rust"], lw=1.3)
    draw_box(ax, -2.42, -2.48, 4.84, 0.64,
             "零显式码本参数 · 零 EMA 超参 · 词表 |V| = ∏ L_d（如 3⁸=6,561, 4⁸=65,536）",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6, text_color=PALETTE["teal"])
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_concept_png(fig, FIG_DIR / "fig91_concept_rvq_fsq_geometry.png")


def make_fig92_concept_otcfm_vs_diffusion() -> Path:
    fig, ax = setup_canvas((12.0, 4.5), (0, 12.0), (0, 4.5), "最优传输条件流匹配 (OT-CFM) 直线路径 vs. 弯曲扩散路径与 CFG 引导")

    # Source Gaussian cloud (left)
    ax.add_patch(Ellipse((1.65, 2.25), 1.9, 2.8, facecolor=TINTS["slate"], edgecolor=PALETTE["slate"], lw=1.2, ls="--"))
    ax.text(1.65, 3.85, "先验高斯噪声 p₀ = N(0, I)\n(τ = 0)", ha="center", va="center", fontsize=8.4, color=PALETTE["slate"])

    # Target acoustic distribution (right)
    ax.add_patch(Ellipse((8.0, 3.10), 1.6, 1.15, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.2))
    ax.text(8.0, 3.10, "条件目标声学分布\np₁(x | 文本, 音色)", ha="center", va="center", fontsize=8.0, color=PALETTE["teal"])
    ax.add_patch(Ellipse((8.0, 1.20), 1.5, 0.95, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.1, ls="--"))
    ax.text(8.0, 1.20, "无条件平均模态\np₁(x | 无条件)", ha="center", va="center", fontsize=7.9, color=PALETTE["ochre"])

    # Curved VP-SDE stochastic trajectory
    t = np.linspace(0, 1, 80)
    cx = 2.0 + 5.6 * t
    cy = 2.4 + 0.65 * t + 0.72 * np.sin(2.0 * np.pi * t) * (1 - 0.3 * t)
    ax.plot(cx, cy, color=PALETTE["rust"], linestyle="--", linewidth=2.0)
    ax.scatter(cx[::10], cy[::10], color=PALETTE["rust"], s=20, zorder=5)
    ax.text(4.8, 3.68, "传统 VP-SDE 扩散：弯曲随机路径（需 20～50 步 ODE/SDE）",
            ha="center", fontsize=8.2, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})

    # Straight OT-CFM trajectory
    draw_arrow(ax, (2.05, 1.95), (7.28, 3.05), color=PALETTE["teal"], lw=2.5)
    for frac in [0.25, 0.50, 0.75]:
        px = 2.05 + frac * (7.28 - 2.05)
        py = 1.95 + frac * (3.05 - 1.95)
        ax.scatter([px], [py], color=PALETTE["teal"], edgecolor="#111111", s=44, zorder=6)
    ax.text(4.85, 2.02, "OT-CFM 直线流：x_τ = (1-τ)x₀ + τx₁\n恒定目标速度场 u_τ = x₁ - x₀（2～10 步即收敛）",
            ha="center", fontsize=8.1, color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.8})

    # Right sub-panel: CFG vector geometry
    draw_box(ax, 9.25, 0.35, 2.55, 3.8, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.1)
    ax.text(10.52, 3.92, "CFG 无分类器引导", ha="center", fontsize=8.8, color=PALETTE["blue"])
    origin = (9.62, 1.35)
    v_u = (10.75, 1.75)
    v_c = (10.55, 2.75)
    v_cfg = (10.35, 3.45)
    draw_arrow(ax, origin, v_u, color=PALETTE["ochre"], lw=1.8)
    draw_arrow(ax, origin, v_c, color=PALETTE["teal"], lw=1.8)
    draw_arrow(ax, v_u, v_c, color=PALETTE["slate"], lw=1.2, ls=":")
    draw_arrow(ax, origin, v_cfg, color=PALETTE["rust"], lw=2.2)
    ax.text(10.85, 1.65, "v_uncond", fontsize=7.6, color=PALETTE["ochre"])
    ax.text(10.68, 2.68, "v_cond", fontsize=7.6, color=PALETTE["teal"])
    ax.text(10.48, 3.45, "v_cfg\n(w>1)", fontsize=7.7, color=PALETTE["rust"])
    ax.text(10.52, 0.72, "v_cfg = v_u + w(v_c - v_u)\n过大 w 引发声学过饱和失真", ha="center", fontsize=7.4, color=PALETTE["ink"])

    return save_concept_png(fig, FIG_DIR / "fig92_concept_otcfm_vs_diffusion.png")


# ---------------------------------------------------------------------------
# Chapter 1 Concept Diagrams: fig93 .. fig94
# ---------------------------------------------------------------------------

def make_fig93_concept_five_model_boundaries() -> Path:
    fig, ax = setup_canvas((12.4, 5.2), (0, 12.4), (0, 5.2), "五大核心概念的严格模态与系统边界（ALM · SLM · SDM · OLM · Voice Agent）")

    # Outer system boundary: Voice Agent
    draw_box(ax, 0.2, 0.2, 12.0, 4.75, "", fc="#FAF8F3", ec=PALETTE["rust"], lw=1.6, ls="--", rounding=0.16)
    draw_box(ax, 0.4, 4.38, 11.6, 0.44,
             "5. Voice Agent（系统级架构）= 模型内核 + WebRTC/AEC 传输 + 轮次/打断控制 + 外部工具调用 U_tool + 状态记忆与安全护栏",
             fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.07)

    # Left side: OLM superset containing ALM and SLM
    draw_box(ax, 0.45, 0.42, 7.65, 3.76, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.4, rounding=0.14)
    ax.text(4.27, 3.96, "4. OLM 全模态语言模型（输入 T ∪ A ∪ I ∪ V → 输出多模态）",
            ha="center", va="center", fontsize=8.9, color=PALETTE["blue"])
    ax.text(4.27, 3.66, "代表：GPT-4o · Gemini 2.5/3.x · Qwen2.5/3/3.5-Omni · MiniCPM-o 4.5 · Ming-Omni",
            ha="center", va="center", fontsize=7.6, color=PALETTE["muted"])

    # ALM box inside OLM
    draw_box(ax, 0.72, 0.64, 7.12, 2.82, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.12)
    ax.text(4.28, 3.24, "1. ALM / LALM 通用音频语言模型（通用声学 A = 语音 S ∪ 音乐 M ∪ 环境音 E）",
            ha="center", va="center", fontsize=8.5, color=PALETTE["teal"])
    ax.text(4.28, 2.95, "代表：SALMONN · Qwen2-Audio · Audio Flamingo 3 · Kimi-Audio · DIFFA-2",
            ha="center", va="center", fontsize=7.5, color=PALETTE["muted"])

    # SLM box inside ALM
    draw_box(ax, 1.00, 0.86, 3.25, 1.88, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, rounding=0.10)
    ax.text(2.62, 2.48, "2. SLM 语音语言模型", ha="center", va="center", fontsize=8.5, color=PALETTE["ochre"])
    ax.text(2.62, 1.65, "聚焦人类口语 S (+ 文本 T)\n纯语音 (GSLM/TWIST)\n或语音-文本联合\n(Spirit-LM/GLM-4-Voice)",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.35)

    # SDM box bridging SLM & real-time full-duplex
    draw_box(ax, 4.45, 0.86, 3.16, 1.88, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.10)
    ax.text(6.03, 2.48, "3. SDM 口语对话模型", ha="center", va="center", fontsize=8.5, color=PALETTE["plum"])
    ax.text(6.03, 1.65, "双流交互 S^(usr) <-> S^(sys)\n显式建模停顿/回馈词/打断\n半双工：LLaMA-Omni\n全双工：Moshi / PersonaPlex",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.35)
    draw_arrow(ax, (4.26, 1.80), (4.44, 1.80), color=PALETTE["plum"], lw=1.2)

    # Right side: L0-L3 Full-Duplex Control Hierarchy & Production Choice
    draw_box(ax, 8.32, 0.42, 3.65, 3.76, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.25, rounding=0.12)
    ax.text(10.15, 3.96, "全双工控制层级 (L0 → L3)", ha="center", va="center", fontsize=8.8, color=PALETTE["ink"])
    levels = [
        (3.15, "L0 外置控制器", "外部 VAD/端点脚本截断播放\n(级联 LiveKit/Pipecat)", TINTS["slate"], PALETTE["slate"]),
        (2.30, "L1 隐状态侧车分类头", "读取 LLM 隐态判别继续/让麦\n(Freeze-Omni, MinMo)", TINTS["ochre"], PALETTE["ochre"]),
        (1.45, "L2 词元级时钟同步", "双流并行或时间片交错原生交互\n(Moshi, MiniCPM-o 4.5 TDM)", TINTS["teal"], PALETTE["teal"]),
        (0.60, "L3 共享连续潜态（前沿）", "无离散切分的连续双流共演化\n(探索中，尚无量产系统)", TINTS["plum"], PALETTE["plum"]),
    ]
    for ly, ltitle, ldesc, lfc, lec in levels:
        draw_box(ax, 8.52, ly, 3.25, 0.72, f"{ltitle}\n{ldesc}", fc=lfc, ec=lec, lw=0.95, fontsize=7.4, rounding=0.07)

    return save_concept_png(fig, FIG_DIR / "fig93_concept_five_model_boundaries.png")


def make_fig94_concept_six_paradigms_io() -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.2))
    fig.subplots_adjust(wspace=0.14, hspace=0.26)
    fig.suptitle("语音、音频与全模态语言模型六大架构范式（A～F）输入输出流对比", fontsize=11.2, y=0.99)

    cards = [
        ("范式 A：级联管线 (ASR→LLM→TTS)", PALETTE["slate"], TINTS["slate"],
         [("波形 x", 0.3, TINTS["white"]), ("ASR\n文本瓶颈", 2.4, TINTS["slate"]),
          ("文本 LLM\n(零语音税)", 4.8, TINTS["blue"]), ("TTS\n声码器", 7.3, TINTS["ochre"])],
         "I/O：S → w_in → w_out → S\n优势：文本推理无损、可热替换\n短板：丢弃副语言，TTFA 700～1500 ms"),
        ("范式 B：连续编码器 + 适配器 → LLM", PALETTE["blue"], TINTS["blue"],
         [("Mel/波形", 0.3, TINTS["white"]), ("连续编码器\nWhisper/AuT", 2.3, TINTS["blue"]),
          ("投影降采样\n12.5 Hz", 5.0, TINTS["teal"]), ("文本 LLM\n输出文本", 7.4, TINTS["slate"])],
         "I/O：A × T → T（理解专用）\n代表：SALMONN, Qwen2-Audio, AF3\n短板：仅文本输出，无法原生发声"),
        ("范式 C：单流/交错离散词元 AR", PALETTE["ochre"], TINTS["ochre"],
         [("单码本\nTokenizer", 0.3, TINTS["ochre"]), ("共享词表\nV_txt ∪ V_aud", 2.8, TINTS["ochre"]),
          ("单一解码器\n因果 AR", 5.4, TINTS["blue"]), ("流匹配\n声码器", 7.7, TINTS["teal"])],
         "I/O：S ∪ T → S ∪ T\n代表：Spirit-LM, GLM-4-Voice, Kimi\n权衡：架构极简，但单码本丢细声学"),
        ("范式 D：多流延迟 / RQ-Transformer", PALETTE["plum"], TINTS["plum"],
         [("Mimi 8-RVQ\n12.5 Hz", 0.3, TINTS["plum"]), ("时间主干\n7B (80ms)", 2.7, TINTS["blue"]),
          ("深度子网\n6L (Q微步)", 5.2, TINTS["plum"]), ("因果直解\n波形", 7.7, TINTS["teal"])],
         "I/O：双流 S^(usr) <-> (T, S^(sys))\n代表：MusicGen, Moshi, MiMo-Audio\n优势：原生 L2 全双工，~200 ms 延迟"),
        ("范式 E：解耦 Thinker–Talker（2026 主流）", PALETTE["teal"], TINTS["teal"],
         [("AuT+SigLIP\nTMRoPE", 0.3, TINTS["teal"]), ("Thinker\nMoE 推理", 2.6, TINTS["blue"]),
          ("隐态桥接\nTalker+MTP", 5.1, TINTS["teal"]), ("Code2Wav\n234 ms", 7.7, TINTS["ochre"])],
         "I/O：T∪A∪I∪V → 流式 T + S\n代表：Qwen2.5/3/3.5-Omni, MiniCPM-o\n优势：解耦防语音税，兼顾推理与低延迟"),
        ("范式 F：连续潜空间 / 离散扩散混合", PALETTE["rust"], TINTS["rust"],
         [("连续 VAE /\n离散掩码", 0.3, TINTS["rust"]), ("AR+DiT 或\n双向 dLLM", 2.7, TINTS["rust"]),
          ("流匹配 ODE\n并行去噪", 5.4, TINTS["ochre"]), ("无量化\n高保真波形", 7.8, TINTS["teal"])],
         "I/O：A × T → A × T（支持编辑补全）\n代表：VibeVoice, VoxCPM2, DIFFA-2\n权衡：零 VQ 失真，流式定长具挑战"),
    ]

    for ax, (title, ec, fc, nodes, foot) in zip(axes.flat, cards):
        ax.set_xlim(0, 10.0)
        ax.set_ylim(0, 5.2)
        ax.axis("off")
        draw_box(ax, 0.08, 0.08, 9.84, 5.04, "", fc="#FFFFFF", ec=ec, lw=1.3, rounding=0.14)
        draw_box(ax, 0.22, 4.34, 9.56, 0.62, title, fc=fc, ec=ec, lw=0.9, fontsize=8.4, text_color=ec, rounding=0.08)
        for i, (ntxt, _, nfc) in enumerate(nodes):
            nx = 0.26 + i * 2.40
            nw = 2.08
            draw_box(ax, nx, 2.38, nw, 1.48, ntxt, fc=nfc, ec=ec, lw=0.95, fontsize=7.0, rounding=0.08)
            if i < len(nodes) - 1:
                next_x = 0.26 + (i + 1) * 2.40
                draw_arrow(ax, (nx + nw + 0.02, 3.12), (next_x - 0.02, 3.12), color=ec, lw=1.2)
        draw_box(ax, 0.24, 0.24, 9.52, 1.82, foot, fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.8,
                 fontsize=7.6, ha="left", va="center", rounding=0.08)

    return save_concept_png(fig, FIG_DIR / "fig94_concept_six_paradigms_io.png")


# ---------------------------------------------------------------------------
# Chapter 2 Concept Diagrams: fig95 .. fig97
# ---------------------------------------------------------------------------

def make_fig95_concept_waveform_to_llm_chain() -> Path:
    fig, ax = setup_canvas((12.8, 4.3), (0, 12.8), (0, 4.3), "从原始波形到 LLM 词元流的张量形状与速率压缩链（以 10 秒 16 kHz 语音为例）")

    stages = [
        (0.20, "1. 原始波形 PCM", "[B, 160,000]", "16,000 样本/s\nfloat32 ∈ [-1,1]\n256 kbps", TINTS["slate"], PALETTE["slate"]),
        (2.32, "2. 短时傅里叶 STFT", "[B, 201, 1,000]", "100 Hz (10 ms 帧移)\n25 ms Hann 窗\n复数幅度+相位", TINTS["blue"], PALETTE["blue"]),
        (4.44, "3. Log-Mel 滤频", "[B, 80/128, 1,000]", "100 Hz 能量谱\n相位已丢弃！\nHTK / Slaney", TINTS["blue"], PALETTE["blue"]),
        (6.56, "4. 音频编码器主干", "[B, 500, d_a]", "50 Hz (20 ms)\nWhisper / WavLM\n局部卷积+注意力", TINTS["teal"], PALETTE["teal"]),
        (8.68, "5. 跨模态投影器", "[B, 125, d_llm]", "12.5 Hz (80 ms)\n4× 拼接/池化/Conv\n对齐 LLM 维度", TINTS["ochre"], PALETTE["ochre"]),
        (10.80, "6. LLM 上下文流", "[B, L_txt+125, d]", "与 BPE 文本交错\n相对原波形压缩\n1,280× 时间步", TINTS["rust"], PALETTE["rust"]),
    ]

    for idx, (sx, title, shape, desc, fc, ec) in enumerate(stages):
        draw_box(ax, sx, 0.85, 1.82, 3.05, "", fc=fc, ec=ec, lw=1.25, rounding=0.10)
        draw_box(ax, sx + 0.06, 3.30, 1.70, 0.52, title, fc=ec, ec=ec, lw=0.6, fontsize=7.9, text_color="#FFFFFF", rounding=0.06)
        draw_box(ax, sx + 0.08, 2.52, 1.66, 0.60, shape, fc="#FFFFFF", ec=ec, lw=0.85, fontsize=7.8, text_color=ec, rounding=0.05)
        ax.text(sx + 0.91, 1.66, desc, ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.38)
        if idx < len(stages) - 1:
            draw_arrow(ax, (sx + 1.85, 2.38), (stages[idx + 1][0] - 0.03, 2.38), color=PALETTE["slate"], lw=1.4)

    # Bottom compression summary ribbon
    draw_box(ax, 0.20, 0.14, 12.42, 0.50,
             "关键视角：时间步从 160,000 → 1,000 (160×) → 500 (320×) → 125 (1,280×)，将 10 秒语音的自注意力计算量降低超百万倍",
             fc="#FAF8F3", ec=PALETTE["teal"], lw=1.0, fontsize=8.3, text_color=PALETTE["teal"])

    return save_concept_png(fig, FIG_DIR / "fig95_concept_waveform_to_llm_chain.png")


def make_fig96_concept_ssl_masking_hubert_beats() -> Path:
    fig, ax = setup_canvas((12.6, 4.7), (0, 12.6), (0, 4.7), "三类音频自监督预训练 (SSL) 范式机理对比：HuBERT/WavLM · BEST-RQ · Audio-MAE/BEATs")

    # Panel 1: HuBERT / WavLM
    draw_box(ax, 0.20, 0.25, 3.92, 4.15, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, rounding=0.12)
    draw_box(ax, 0.34, 3.78, 3.64, 0.50, "(a) HuBERT / WavLM：潜空间掩码预测", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=8.3, text_color="#FFFFFF", rounding=0.07)
    draw_box(ax, 0.45, 2.95, 3.42, 0.60, "16 kHz 波形 (+ WavLM 混叠去噪)\n→ 7-CNN (50 Hz 潜帧)", fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.7)
    # Masked sequence strip
    for k in range(6):
        is_m = k in (2, 3)
        draw_box(ax, 0.48 + k * 0.56, 2.15, 0.48, 0.46, "[M]" if is_m else f"z{k+1}",
                 fc=PALETTE["rust"] if is_m else TINTS["teal"], ec=PALETTE["rust"] if is_m else PALETTE["teal"],
                 fontsize=7.3, text_color="#FFFFFF" if is_m else PALETTE["ink"], rounding=0.04)
    draw_arrow(ax, (2.16, 2.92), (2.16, 2.65), color=PALETTE["blue"], lw=1.2)
    draw_box(ax, 0.45, 1.24, 3.42, 0.62, "双向 Transformer → 仅在掩码位预测\n离线 k-means 离散簇标签 (CE 损失)",
             fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.6)
    draw_arrow(ax, (2.16, 2.12), (2.16, 1.89), color=PALETTE["blue"], lw=1.2)
    ax.text(2.16, 0.68, "特点：中深层音素纯度极高\nMimi / SpeechTokenizer / FocalCodec 教师", ha="center", fontsize=7.5, color=PALETTE["muted"])

    # Panel 2: BEST-RQ
    draw_box(ax, 4.34, 0.25, 3.92, 4.15, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.12)
    draw_box(ax, 4.48, 3.78, 3.64, 0.50, "(b) BEST-RQ：冻结随机投影量化", fc=PALETTE["teal"], ec=PALETTE["teal"],
             fontsize=8.3, text_color="#FFFFFF", rounding=0.07)
    draw_box(ax, 4.59, 2.95, 3.42, 0.60, "Log-Mel 帧 → 分叉两路：\n左路掩码送 Conformer · 右路取目标", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.7)
    draw_box(ax, 4.59, 1.98, 1.60, 0.72, "掩码帧序列\nConformer\n预测索引", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.5)
    draw_box(ax, 6.41, 1.98, 1.60, 0.72, "冻结随机矩阵\n+ 冻结码本\n最近邻索引", fc=TINTS["ochre"], ec=PALETTE["ochre"], fontsize=7.4)
    draw_arrow(ax, (5.39, 2.92), (5.39, 2.74), color=PALETTE["teal"], lw=1.1)
    draw_arrow(ax, (7.21, 2.92), (7.21, 2.74), color=PALETTE["ochre"], lw=1.1)
    draw_arrow(ax, (6.38, 2.34), (6.22, 2.34), color=PALETTE["rust"], lw=1.2)
    draw_box(ax, 4.59, 1.12, 3.42, 0.58, "零码本坍塌 · 无需离线迭代 k-means\n轻松扩展至千万小时多语预训练 (USM/NEST)",
             fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.5)
    ax.text(6.30, 0.62, "特点：工程极简，无学习态目标漂移", ha="center", fontsize=7.5, color=PALETTE["muted"])

    # Panel 3: Audio-MAE / BEATs (2D Spectrogram Patch SSL)
    draw_box(ax, 8.48, 0.25, 3.92, 4.15, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, rounding=0.12)
    draw_box(ax, 8.62, 3.78, 3.64, 0.50, "(c) Audio-MAE / BEATs：2D 频谱图块", fc=PALETTE["ochre"], ec=PALETTE["ochre"],
             fontsize=8.3, text_color="#FFFFFF", rounding=0.07)
    # Mini 2D spectrogram patch grid (4x6)
    gx0, gy0 = 8.92, 2.36
    pw, ph = 0.50, 0.30
    rng_mask = {(0, 1), (0, 3), (1, 0), (1, 2), (1, 4), (2, 1), (2, 5), (3, 2), (3, 3), (3, 4), (0, 5), (2, 3)}
    for r in range(4):
        for c in range(6):
            masked = (r, c) in rng_mask
            rect = Rectangle((gx0 + c * pw, gy0 + r * ph), pw * 0.90, ph * 0.86,
                             facecolor="#E2DDD2" if masked else PALETTE["ochre"],
                             edgecolor=PALETTE["slate"] if masked else "#8F651A", linewidth=0.6)
            ax.add_patch(rect)
    ax.text(10.44, 2.15, "2D Mel 切块 (16×16)，高比例随机掩码 (75%～80%)", ha="center", fontsize=7.3, color=PALETTE["ink"])
    draw_box(ax, 8.73, 1.18, 3.42, 0.72, "ViT 编码器仅处理可见块：\n• Audio-MAE：解码器重建被掩谱块\n• BEATs：迭代声学 Tokenizer 预测离散标签",
             fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.4)
    ax.text(10.44, 0.62, "特点：保留音乐与环境声 (AudioSet)\n与 Whisper 双塔互补 (SALMONN / Dasheng)", ha="center", fontsize=7.5, color=PALETTE["muted"])

    return save_concept_png(fig, FIG_DIR / "fig96_concept_ssl_masking_hubert_beats.png")


def make_fig97_concept_five_adapters() -> Path:
    fig, ax = setup_canvas((12.6, 4.9), (0, 12.6), (0, 4.9), "五类连续音频编码器到 LLM 的跨模态适配器拓扑对比")

    cols = [
        (0.20, "1. 帧拼接 MLP", "Frame-Stack MLP", "[B, T', d_a]\n↓ 相邻 r 帧拼通道\n[B, T'/r, r·d_a]\n↓ Linear+GELU+Linear\n[B, T'/r, d_llm]",
         "10～12.5 Hz (定速率)\nSLAM-ASR / Ultravox\nAudio Flamingo 3", TINTS["blue"], PALETTE["blue"]),
        (2.68, "2. 步长卷积/池化", "Strided Conv/Pool", "[B, T', d_a]\n↓ Conv1D / AvgPool\n   步长 s = 2～8\n↓ 线性投影 W_p\n[B, T'/s, d_llm]",
         "12.5～25 Hz (定速率)\nQwen2.5/3-Omni AuT\nVoxtral Realtime", TINTS["teal"], PALETTE["teal"]),
        (5.16, "3. 窗口 Q-Former", "Window Q-Former", "[B, M_w, W, d_a]\n↓ N_q 可学习查询 Q\n   窗口内交叉注意力\n↓ 线性投影 W_p\n[B, M_w·N_q, d_llm]",
         "~3 Hz (极低词元数)\nSALMONN (Whisper+BEATs)\n长音频省显存, 弱帧对齐", TINTS["ochre"], PALETTE["ochre"]),
        (7.64, "4. C-Former (CIF)", "自适应变长压缩", "[B, T', d_a]\n↓ 逐帧权重 α_t ∈ (0,1)\n   积分 Σ α_t ≥ 1.0 触发\n↓ 软池化 + Transformer\n[B, L_var, d_llm]",
         "~2.5～4 Hz (随语速变)\nX-LLM\n自动跳过静音，贴近字数", TINTS["plum"], PALETTE["plum"]),
        (10.12, "5. 门控交叉注意力", "XATTN-Dense", "音频不进入自注意力！\n在 LLM 间隔层 ℓ 注入：\nh ← h + tanh(γ_ℓ)·\nCrossAttn(h, Z_a, Z_a)\n自注意长度仅 L_txt",
         "复杂度 O(L_txt · T_a)\nAudio Flamingo 1 / 2\n免除长音频二次膨胀", TINTS["rust"], PALETTE["rust"]),
    ]

    for x, t_zh, t_en, body, foot, fc, ec in cols:
        draw_box(ax, x, 0.28, 2.28, 4.30, "", fc=fc, ec=ec, lw=1.3, rounding=0.12)
        draw_box(ax, x + 0.08, 3.88, 2.12, 0.60, f"{t_zh}\n({t_en})", fc=ec, ec=ec, lw=0.6, fontsize=7.9, text_color="#FFFFFF", rounding=0.07)
        draw_box(ax, x + 0.10, 1.56, 2.08, 2.14, body, fc="#FFFFFF", ec=ec, lw=0.85, fontsize=7.4, rounding=0.07)
        draw_box(ax, x + 0.10, 0.42, 2.08, 0.96, foot, fc=PALETTE["bg"], ec=ec, lw=0.8, fontsize=7.3, text_color=PALETTE["ink"], rounding=0.06)

    return save_concept_png(fig, FIG_DIR / "fig97_concept_five_adapters.png")


# ---------------------------------------------------------------------------
# Chapter 3 Concept Diagrams: fig98 .. fig100
# ---------------------------------------------------------------------------

def make_fig98_concept_vq_ste_gradient() -> Path:
    fig, ax = setup_canvas((12.4, 4.7), (0, 12.4), (0, 4.7), "VQ-VAE 前向离散不可微断点与反向直通估计 (STE) / 旋转技巧梯度流")

    # Main forward chain (top)
    draw_box(ax, 0.30, 2.55, 1.65, 1.05, "编码器\nEncoder\nx → z_e", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, fontsize=8.4)
    draw_box(ax, 2.85, 2.55, 2.25, 1.05, "最近邻查表 argmin\nk* = argmin ||z_e - e_k||²\n（导数几乎处处为 0！）",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, fontsize=7.8, text_color=PALETTE["rust"])
    draw_box(ax, 6.00, 2.55, 1.65, 1.05, "量化向量\nz_q = e_{k*}", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, fontsize=8.4)
    draw_box(ax, 8.50, 2.55, 1.65, 1.05, "解码器\nDecoder\nz_q → x̂", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, fontsize=8.4)
    draw_box(ax, 10.75, 2.55, 1.35, 1.05, "重建损失\nL_rec(x, x̂)", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.3, fontsize=8.3)

    # Forward arrows
    draw_arrow(ax, (1.98, 3.18), (2.82, 3.18), color=PALETTE["ink"], lw=1.5)
    ax.text(2.40, 3.34, "z_e", ha="center", fontsize=8.2)
    draw_arrow(ax, (5.13, 3.18), (5.97, 3.18), color=PALETTE["ink"], lw=1.5)
    ax.text(5.55, 3.34, "k*", ha="center", fontsize=8.2)
    draw_arrow(ax, (7.68, 3.18), (8.47, 3.18), color=PALETTE["ink"], lw=1.5)
    draw_arrow(ax, (10.18, 3.18), (10.72, 3.18), color=PALETTE["ink"], lw=1.5)

    # Backward gradient bypass (STE)
    draw_arrow(ax, (10.72, 2.75), (7.68, 2.75), color=PALETTE["rust"], lw=1.6, ls="--")
    ax.text(9.32, 2.28, "反向梯度 ∂L/∂z_q", ha="center", fontsize=8.0, color=PALETTE["rust"])
    # Curved bypass over argmin block
    draw_arrow(ax, (6.50, 3.63), (1.35, 3.63), color=PALETTE["rust"], lw=2.0, ls="--", rad=0.22)
    ax.text(3.98, 4.26, "STE 直通复制：z_q^STE = z_e + sg[z_q - z_e]  →  ∂L/∂z_e = ∂L/∂z_q（绕过 argmin）",
            ha="center", va="center", fontsize=8.3, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.8})

    # Bottom auxiliary losses & 2025 Rotation Trick / SimVQ boxes
    draw_box(ax, 0.30, 0.35, 3.70, 1.55,
             "1. 码本与承诺损失（或 EMA 替代）\n• 码本损失：||sg[z_e] - e_{k*}||²（拉码本向编码器）\n• 承诺损失：β ||z_e - sg[e_{k*}]||²（防 z_e 漂移发散）\n• 死码重启：平滑频次 N_k < 阈值 → 重置为当前批样本",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.5, ha="left")
    draw_box(ax, 4.30, 0.35, 3.80, 1.55,
             "2. 旋转技巧 (Rotation Trick, ICLR 2025)\n• 标准 STE 丢弃 z_e 与 z_q 的夹角与模长比\n• 构造正交旋转 R 与缩放 λ = ||z_q|| / ||z_e||\n• z_q^rot = sg[λR] z_e → ∂L/∂z_e = λ R^T (∂L/∂z_q)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.5, ha="left")
    draw_box(ax, 8.40, 0.35, 3.70, 1.55,
             "3. SimVQ 与隐式无查表 (2024–2025)\n• SimVQ：C_eff = C W，一步梯度旋转全体码字\n• FSQ / BSQ：直接对有界标量四舍五入 + STE\n  彻底取消查表参数，结构性杜绝码本坍塌",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.1, fontsize=7.5, ha="left")

    draw_arrow(ax, (3.98, 2.52), (2.20, 1.93), color=PALETTE["ochre"], lw=1.1, ls=":")
    draw_arrow(ax, (6.40, 2.52), (6.20, 1.93), color=PALETTE["blue"], lw=1.1, ls=":")

    return save_concept_png(fig, FIG_DIR / "fig98_concept_vq_ste_gradient.png")


def make_fig99_concept_split_rvq_mimi() -> Path:
    fig, ax = setup_canvas((12.8, 5.1), (0, 12.8), (0, 5.1), "标准串联 RVQ (SpeechTokenizer) vs. Mimi 并行 Split-RVQ 架构证明 (arXiv:2410.00037)")

    # Top strip: Standard sequential RVQ (conflict!)
    draw_box(ax, 0.20, 3.55, 12.40, 1.28, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.15, ls="--", rounding=0.10)
    ax.text(0.42, 4.62, "(a) 传统串联 RVQ 冲突（SpeechTokenizer 范式）：RVQ-1 既做语义蒸馏又当首级残差，迫使后级 RVQ-2..8 补偿巨大失真",
            ha="left", va="center", fontsize=8.3, color=PALETTE["rust"])
    draw_box(ax, 0.42, 3.72, 1.45, 0.62, "编码隐态 z_s", fc="#FFFFFF", ec=PALETTE["slate"], fontsize=7.8)
    draw_box(ax, 2.40, 3.72, 2.15, 0.62, "RVQ-1 (语义蒸馏)\nHuBERT 特征对齐", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.7)
    draw_box(ax, 5.20, 3.72, 2.25, 0.62, "大残差 r₂ = z_s - q₁\n→ 串联 RVQ-2..8", fc="#FFFFFF", ec=PALETTE["rust"], fontsize=7.7)
    draw_box(ax, 8.10, 3.72, 1.80, 0.62, "求和 ẑ = Σ q_i\n→ 解码器", fc="#FFFFFF", ec=PALETTE["slate"], fontsize=7.7)
    draw_box(ax, 10.22, 3.72, 2.18, 0.62, "代价：音质 PESQ 受损\n语义与声学梯度打架", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.6, text_color=PALETTE["rust"])
    draw_arrow(ax, (1.90, 4.03), (2.37, 4.03), color=PALETTE["rust"], lw=1.3)
    draw_arrow(ax, (4.58, 4.03), (5.17, 4.03), color=PALETTE["rust"], lw=1.3)
    draw_arrow(ax, (7.48, 4.03), (8.07, 4.03), color=PALETTE["rust"], lw=1.3)

    # Bottom main block: Mimi Causal Split-RVQ (24 kHz -> 12.5 Hz, 1920x, 1.1 kbps)
    draw_box(ax, 0.20, 0.22, 12.40, 3.12, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.35, rounding=0.12)
    ax.text(0.42, 3.12, "(b) Mimi 因果 Split-RVQ（24 kHz → 12.5 Hz，压缩 1,920×，80 ms 算法延迟，Q=8, V=2048 → 1.1 kbps）",
            ha="left", va="center", fontsize=8.6, color=PALETTE["teal"])

    # Left encoder stack
    draw_box(ax, 0.38, 1.32, 1.35, 1.25, "24 kHz\n单声道 PCM\n1920 样本/帧", fc="#FFFFFF", ec=PALETTE["slate"], fontsize=7.7)
    draw_box(ax, 2.02, 1.32, 1.85, 1.25, "因果 SEANet\n步长 (4,5,6,8)\n→ 8L 因果 Trans.\n+ 步长 2 → z_s∈R⁵¹²", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.5)
    draw_arrow(ax, (1.75, 1.94), (1.99, 1.94), color=PALETTE["blue"], lw=1.3)

    # Parallel Split Branches (Acoustic TOP, Semantic MIDDLE -> WavLM BELOW: zero arrow crossing!)
    draw_box(ax, 4.35, 2.08, 2.95, 0.80, "并行声学分支（7 级 RVQ, V=2048）\n直接作用原 z_s（非语义残差！）→ ẑ^ac",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.2)
    draw_box(ax, 4.35, 1.12, 2.95, 0.80, "并行语义分支（1 级 VQ, V=2048）\nW_in^sem z_s → c_1 → W_out^sem → ẑ^sem",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.0)
    draw_box(ax, 4.35, 0.34, 2.95, 0.56, "冻结 WavLM-Large 第 6 层 (4×池化 12.5 Hz)\n余弦距离蒸馏损失 L_distill（仅训练期）",
             fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, ls="--", fontsize=7.1, text_color=PALETTE["plum"])

    draw_arrow(ax, (3.90, 2.18), (4.32, 2.48), color=PALETTE["teal"], lw=1.35)
    draw_arrow(ax, (3.90, 1.72), (4.32, 1.52), color=PALETTE["ochre"], lw=1.35)
    draw_arrow(ax, (5.82, 0.92), (5.82, 1.09), color=PALETTE["plum"], lw=1.35, ls="--")

    # Additive recombination circle
    ax.add_patch(Circle((7.92, 1.98), 0.30, facecolor="#FFFFFF", edgecolor=PALETTE["ink"], lw=1.4, zorder=5))
    ax.text(7.92, 1.98, "+", ha="center", va="center", fontsize=14, color=PALETTE["ink"], zorder=6)
    ax.text(7.92, 1.48, "ẑ = ẑ^sem + ẑ^ac", ha="center", fontsize=7.4, color=PALETTE["ink"])
    draw_arrow(ax, (7.33, 2.48), (7.66, 2.14), color=PALETTE["teal"], lw=1.35)
    draw_arrow(ax, (7.33, 1.52), (7.66, 1.82), color=PALETTE["ochre"], lw=1.35)

    # Mirror causal decoder
    draw_box(ax, 8.58, 1.32, 2.08, 1.25, "镜像因果解码器\n步长 2 转置卷积 →\n8L 因果 Trans. →\nSEANet 上采样 (8,6,5,4)", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.4)
    draw_box(ax, 10.96, 1.32, 1.42, 1.25, "24 kHz\n重建波形 x̂\n(流式无咔哒)", fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.7)
    draw_arrow(ax, (8.20, 1.94), (8.55, 1.94), color=PALETTE["ink"], lw=1.35)
    draw_arrow(ax, (10.69, 1.94), (10.93, 1.94), color=PALETTE["teal"], lw=1.35)

    return save_concept_png(fig, FIG_DIR / "fig99_concept_split_rvq_mimi.png")


def make_fig100_concept_code2wav_vs_dit() -> Path:
    fig, ax = setup_canvas((12.6, 5.0), (0, 12.6), (0, 5.0), "声码解码两大路线演进：两阶段滑窗 DiT/流匹配 (Qwen2.5-Omni) vs. 零前瞻因果直解 Code2Wav (Qwen3-Omni)")

    # Top lane: Two-Stage Sliding-Window DiT + BigVGAN (Qwen2.5-Omni / CosyVoice style)
    draw_box(ax, 0.20, 2.62, 12.20, 2.05, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, rounding=0.12)
    draw_box(ax, 0.36, 4.10, 6.20, 0.44, "(a) 两阶段生成式去词元：单流语义词元 → 滑窗 DiT (OT-CFM) → BigVGAN",
             fc=PALETTE["ochre"], ec=PALETTE["ochre"], fontsize=8.2, text_color="#FFFFFF", rounding=0.07)

    draw_box(ax, 0.40, 2.84, 1.80, 1.05, "Talker 输出\n单流语义词元\n(丢弃音色细节)", fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.7)
    draw_box(ax, 2.60, 2.84, 2.35, 1.05, "分块等待缓冲\nblk=24 + 前瞻 1 块\n受限窗 [b-2, b+1]", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.6)
    draw_box(ax, 5.35, 2.84, 2.55, 1.05, "22 层滑窗 DiT\n10 步 Euler ODE 采样\n+ 音色参考提示 → Mel", fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.6)
    draw_box(ax, 8.30, 2.84, 1.75, 1.05, "有限感受野\nBigVGAN /\nHiFTNet 声码", fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.6)
    draw_box(ax, 10.38, 2.84, 1.82, 1.05, "24 kHz 波形\n高保真克隆，但\n受制于块前瞻+ODE", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.5, text_color=PALETTE["rust"])

    for x0, x1 in [(2.22, 2.57), (4.97, 5.32), (7.92, 8.27), (10.07, 10.35)]:
        draw_arrow(ax, (x0, 3.36), (x1, 3.36), color=PALETTE["ochre"], lw=1.4)

    # Bottom lane: Direct Single-Pass Causal ConvNet Code2Wav (Qwen3-Omni / Qwen3-TTS-12Hz)
    draw_box(ax, 0.20, 0.25, 12.20, 2.10, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.12)
    draw_box(ax, 0.36, 1.78, 6.60, 0.44, "(b) 单步因果直解（Qwen3-Omni / Qwen3-TTS-12Hz）：16 码本 MTP → Code2Wav",
             fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=8.2, text_color="#FFFFFF", rounding=0.07)

    draw_box(ax, 0.40, 0.46, 1.95, 1.10, "MoE Talker\n12.5 Hz (80 ms)\n生成主码本 c_{t,0}", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.7)
    draw_box(ax, 2.75, 0.46, 2.35, 1.10, "5 层轻量 MTP\n单帧内 15 微步补全\n残差码本 c_{t,1..15}", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.6)
    draw_box(ax, 5.50, 0.46, 2.70, 1.10, "Code2Wav (~200M)\n严格因果卷积网络（零 ODE）\n上采样 [8,5,4,3]×[2,2]=1920×", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.6)
    draw_box(ax, 8.60, 0.46, 1.50, 1.10, "第 1 帧即播！\n零前瞻块等待\n环形状态缓存", fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.6)
    draw_box(ax, 10.38, 0.46, 1.82, 1.10, "24 kHz 波形\nTTS 首包 ~97 ms\n全模态冷启 234 ms", fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=7.6, text_color="#FFFFFF")

    for x0, x1 in [(2.37, 2.72), (5.12, 5.47), (8.22, 8.57), (10.12, 10.35)]:
        draw_arrow(ax, (x0, 1.01), (x1, 1.01), color=PALETTE["teal"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig100_concept_code2wav_vs_dit.png")


# ---------------------------------------------------------------------------
# Chapter 4 Concept Diagrams: fig101 .. fig103
# ---------------------------------------------------------------------------

def make_fig101_concept_four_ar_patterns() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.2))
    fig.subplots_adjust(wspace=0.18, hspace=0.30)
    fig.suptitle("多码本自回归（Q = 4 码本 × T = 4 帧）四种核心调度编排对比", fontsize=11.0, y=0.99)

    q_cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"]]

    # (a) Flattening (Q*T = 16 steps)
    ax = axes[0, 0]
    ax.set_xlim(-0.5, 16.5)
    ax.set_ylim(-0.7, 4.6)
    ax.axis("off")
    ax.set_title("(a) Flatten 展平：S = Q·T = 16 步（严格依赖，序列膨胀 Q×）", fontsize=9.2, pad=5)
    for t in range(4):
        for q in range(4):
            s = t * 4 + q
            rect = Rectangle((s, 3 - q), 0.88, 0.80, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.88)
            ax.add_patch(rect)
            ax.text(s + 0.44, 3 - q + 0.40, f"{t},{q+1}", ha="center", va="center", fontsize=6.6, color="#FFFFFF")
    for s in range(0, 16, 4):
        ax.text(s + 1.9, -0.35, f"帧 t={s//4}", ha="center", fontsize=7.6, color=PALETTE["muted"])
    ax.text(8.0, 4.18, "每步仅发射 1 个词元 → 注意力 FLOPs 放大 Q² = 16×", ha="center", fontsize=7.8, color=PALETTE["rust"])

    # (b) Parallel (T = 4 steps)
    ax = axes[0, 1]
    ax.set_xlim(-0.8, 7.2)
    ax.set_ylim(-0.7, 4.6)
    ax.axis("off")
    ax.set_title("(b) Parallel 并行：S = T = 4 步（零延迟，帧内条件独立破缺）", fontsize=9.2, pad=5)
    for t in range(4):
        for q in range(4):
            rect = Rectangle((t * 1.55 + 0.4, 3 - q), 1.15, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.88)
            ax.add_patch(rect)
            ax.text(t * 1.55 + 0.97, 3 - q + 0.39, f"c({t},{q+1})", ha="center", va="center", fontsize=7.6, color="#FFFFFF")
        ax.text(t * 1.55 + 0.97, -0.35, f"步 s={t}", ha="center", fontsize=7.6, color=PALETTE["muted"])
    ax.text(3.4, 4.18, "同帧 q=2..4 看不到 c(t,1) → 声学谐波冲突", ha="center", fontsize=7.8, color=PALETTE["rust"])

    # (c) MusicGen Delay Pattern (T + Q - 1 = 7 steps)
    ax = axes[1, 0]
    ax.set_xlim(-0.6, 8.2)
    ax.set_ylim(-0.7, 4.6)
    ax.axis("off")
    ax.set_title("(c) MusicGen Delay 阶梯：S = T + Q - 1 = 7 步（兼顾长度与依赖）", fontsize=9.2, pad=5)
    for s in range(7):
        ax.text(s * 1.08 + 0.48, -0.35, f"s={s}", ha="center", fontsize=7.6, color=PALETTE["muted"])
        for q in range(4):
            t = s - q
            if 0 <= t < 4:
                rect = Rectangle((s * 1.08 + 0.05, 3 - q), 0.88, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.90)
                ax.add_patch(rect)
                ax.text(s * 1.08 + 0.49, 3 - q + 0.39, f"{t},{q+1}", ha="center", va="center", fontsize=7.4, color="#FFFFFF")
            else:
                rect = Rectangle((s * 1.08 + 0.05, 3 - q), 0.88, 0.78, facecolor="#EFECE4", edgecolor="#C5BEB0", lw=0.6, ls=":")
                ax.add_patch(rect)
                ax.text(s * 1.08 + 0.49, 3 - q + 0.39, "PAD", ha="center", va="center", fontsize=6.8, color="#8C857B")
    # Causal arrow showing c(0,2) sees c(0,1)
    draw_arrow(ax, (0.95, 3.35), (1.15, 2.45), color=PALETTE["rust"], lw=1.6)
    ax.text(4.0, 4.18, "c(t,q) 严格可见 c(t,<q)；首帧齐备需等待 Q-1 = 3 帧", ha="center", fontsize=7.8, color=PALETTE["teal"])

    # (d) Moshi RQ-Transformer (Temporal T steps + Depth Q micro-steps)
    ax = axes[1, 1]
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(-0.7, 4.6)
    ax.axis("off")
    ax.set_title("(d) Moshi RQ-Transformer：主干 T=4 步 × 深度子网 Q 微步", fontsize=9.2, pad=5)
    for t in range(4):
        bx = t * 2.0 + 0.2
        draw_box(ax, bx, 0.15, 1.55, 0.90, f"Temporal h_{t}\n(7B, 80ms)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, fontsize=7.4)
        for q in range(4):
            qx = bx + q * 0.38
            rect = Rectangle((qx, 1.55 + q * 0.56), 0.36, 0.46, facecolor=q_cols[q], edgecolor="#222222", lw=0.65)
            ax.add_patch(rect)
            ax.text(qx + 0.18, 1.55 + q * 0.56 + 0.23, f"q{q+1}", ha="center", va="center", fontsize=6.6, color="#FFFFFF")
        draw_arrow(ax, (bx + 0.78, 1.08), (bx + 0.78, 1.50), color=PALETTE["blue"], lw=1.2)
        if t < 3:
            draw_arrow(ax, (bx + 1.58, 0.60), (bx + 1.97, 0.60), color=PALETTE["ink"], lw=1.2)
    ax.text(4.1, 4.18, "帧内 Depth 子网串行预测 q1→q4：零序列膨胀 + 完整帧内依赖", ha="center", fontsize=7.8, color=PALETTE["blue"])

    return save_concept_png(fig, FIG_DIR / "fig101_concept_four_ar_patterns.png")


def make_fig102_concept_thinker_talker_qwen3() -> Path:
    fig, ax = setup_canvas((12.8, 5.2), (0, 12.8), (0, 5.2), "Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流（arXiv:2509.17765）")

    # Left: Multimodal Encoders
    draw_box(ax, 0.25, 3.62, 2.15, 1.02, "音频输入 (16 kHz)\n→ AuT (~0.65B)\n8×Conv2D → 12.5 Hz", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.7)
    draw_box(ax, 0.25, 2.22, 2.15, 1.02, "视觉输入 (图像/视频)\n→ SigLIP2 (~543M)\n空间图块 + 2 fps 帧", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.7)
    draw_box(ax, 0.25, 0.82, 2.15, 1.02, "文本提示 / 对话历史\n→ BPE Embedding\n(n, n, n) 对角坐标", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.2, fontsize=7.7)

    # TMRoPE Fusion + Thinker MoE
    draw_box(ax, 2.95, 1.15, 2.85, 3.30, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.5, rounding=0.12)
    draw_box(ax, 3.08, 3.84, 2.59, 0.48, "Thinker（大脑 · 推理核心）", fc=PALETTE["blue"], ec=PALETTE["blue"], fontsize=8.4, text_color="#FFFFFF")
    ax.text(4.37, 2.66,
            "30B-A3B 稀疏 MoE\n(48 层 · 128 专家 Top-8)\n3D TMRoPE 40 ms 对齐\n\n同时输出：\n① 文本词元 w_i\n② 连续顶层隐态 h_i^think",
            ha="center", va="center", fontsize=7.8, color=PALETTE["ink"], linespacing=1.42)
    draw_box(ax, 3.18, 0.30, 2.40, 0.56, "文本流直接输出 (Zero Voice Tax)", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.0, fontsize=7.7, text_color=PALETTE["blue"])
    draw_arrow(ax, (4.37, 1.12), (4.37, 0.89), color=PALETTE["blue"], lw=1.3)

    for y_in in (4.12, 2.73, 1.33):
        draw_arrow(ax, (2.43, y_in), (2.92, 2.78), color=PALETTE["slate"], lw=1.3)

    # Continuous Bridge -> Talker MoE
    draw_box(ax, 6.45, 1.40, 2.35, 2.80, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12)
    draw_box(ax, 6.58, 3.60, 2.09, 0.48, "Talker（声道 · 语音解码）", fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=8.2, text_color="#FFFFFF")
    ax.text(7.62, 2.48,
            "3B-A0.3B 稀疏 MoE\n融合连续 h_i^think +\n文本嵌入 E(w_i)\n(保留语调与副语言)\n\n12.5 Hz 预测主码本 c_{t,0}",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.38)
    draw_arrow(ax, (5.83, 2.80), (6.42, 2.80), color=PALETTE["teal"], lw=1.8)
    ax.text(6.12, 3.12, "h^think\n+ w_i", ha="center", fontsize=7.4, color=PALETTE["teal"])

    # 5-Layer MTP + Code2Wav
    draw_box(ax, 9.35, 2.72, 3.15, 1.48,
             "5 层轻量 MTP (CodePredictor, ~80M)\n条件：[h_t^talk, c_{t,0}]\n15 微步补全残差码本 c_{t,1..15}\n(16 码本 × 2048 = 2.2 kbps)",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, fontsize=7.6)
    draw_box(ax, 9.35, 0.72, 3.15, 1.48,
             "Code2Wav (~200M 因果卷积网)\n零前瞻 · 零扩散 ODE 迭代\n上采样 [8,5,4,3]×[2,2] = 1,920×\n→ 24 kHz 实时流式波形 (冷启 234 ms)",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, fontsize=7.6)

    draw_arrow(ax, (8.83, 3.30), (9.32, 3.45), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (10.92, 2.69), (10.92, 2.23), color=PALETTE["rust"], lw=1.6)
    ax.text(11.68, 2.46, "c_{t,0..15}", fontsize=7.7, color=PALETTE["rust"])

    return save_concept_png(fig, FIG_DIR / "fig102_concept_thinker_talker_qwen3.png")


def make_fig103_concept_tmrope_3d_cube() -> Path:
    fig = plt.figure(figsize=(11.8, 4.7))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.14)

    # (a) 3D TMRoPE Coordinate Cube (p_t, p_h, p_w)
    ax3d.set_facecolor("#FAF8F3")
    # Text diagonal (n, n, n)
    n_txt = np.arange(0, 6)
    ax3d.plot(n_txt, n_txt, n_txt, color=PALETTE["plum"], linewidth=2.2, linestyle="--", marker="^", markersize=6,
              label="文本对角线 (n, n, n) → 退化为 1D RoPE")
    # Audio points on 40 ms clock along temporal diagonal (p_t, p_t, p_t)
    t_aud = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ax3d.scatter(t_aud, t_aud, t_aud, color=PALETTE["teal"], s=62, edgecolor="#111111", zorder=6,
                 label="音频词元 (p_t, p_t, p_t) @ 40 ms 时钟")

    # Two video frames as 2D spatial patch slices at p_t = 1 and p_t = 4
    for pt_v, col, lbl in [(1.0, PALETTE["blue"], "视频帧 #1 (p_t=1, r, c)"), (4.0, PALETTE["rust"], "视频帧 #2 (p_t=4, r, c)")]:
        rr, cc = np.meshgrid(np.linspace(0.5, 4.5, 4), np.linspace(0.5, 4.5, 4))
        tt = np.full_like(rr, pt_v)
        ax3d.plot_surface(tt, rr, cc, color=col, alpha=0.22, edgecolor=col, linewidth=0.5)
        ax3d.scatter(tt.ravel(), rr.ravel(), cc.ravel(), color=col, s=22, label=lbl)

    ax3d.set_xlabel("时间坐标 p_t (40 ms tick)", fontsize=8.4, labelpad=6)
    ax3d.set_ylabel("空间高 p_h (行 r)", fontsize=8.4, labelpad=6)
    ax3d.set_zlabel("空间宽 p_w (列 c)", fontsize=8.4, labelpad=5)
    ax3d.set_xlim(0, 5.5)
    ax3d.set_ylim(0, 5.5)
    ax3d.set_zlim(0, 5.5)
    ax3d.view_init(elev=22, azim=-52)
    ax3d.set_title("(a) 3D TMRoPE 三轴位置坐标立方体", fontsize=10.0, pad=6)
    ax3d.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="#FFFFFF")

    # (b) Exact Rotary Diagonal Decomposition & 2-second Interleaving Blueprint
    ax2.set_xlim(0, 10.0)
    ax2.set_ylim(0, 5.4)
    ax2.axis("off")
    ax2.set_title("(b) 注意力头分块旋转矩阵与 2 秒音视频交错协议", fontsize=10.0, pad=6)

    draw_box(ax2, 0.25, 3.68, 9.50, 1.38,
             "单注意力头旋转分解（d_h = 128 → 64 对，mrope_section = [16, 24, 24]）\n"
             "R_Θ(p) = diag( R_T(p_t) [32 维],  R_H(p_h) [48 维],  R_W(p_w) [48 维] )\n"
             "• 文本退化自检：令 p=(n,n,n)，三块共用位置 n，严格等价标准 1D RoPE！",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=8.0)

    draw_box(ax2, 0.25, 1.95, 9.50, 1.45, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.15)
    ax2.text(5.0, 3.16, "流式 2 秒音视频时间片交错序列（同一 τ 共享相同 p_t）", ha="center", fontsize=8.4, color=PALETTE["teal"])
    blocks = [
        (0.46, 2.02, "视觉块 0～2s\np_t ∈ [0,50)", TINTS["blue"], PALETTE["blue"]),
        (2.80, 2.02, "音频块 0～2s\np_t ∈ [0,50)", TINTS["teal"], PALETTE["teal"]),
        (5.16, 2.02, "视觉块 2～4s\np_t ∈ [50,100)", TINTS["rust"], PALETTE["rust"]),
        (7.50, 2.02, "音频块 2～4s\np_t ∈ [50,100)", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for bx, bw, btxt, bfc, bec in blocks:
        draw_box(ax2, bx, 2.12, bw, 0.82, btxt, fc=bfc, ec=bec, lw=1.0, fontsize=7.5)
    draw_arrow(ax2, (2.51, 2.53), (2.77, 2.53), color=PALETTE["ink"], lw=1.1)
    draw_arrow(ax2, (4.85, 2.53), (5.13, 2.53), color=PALETTE["ink"], lw=1.1)
    draw_arrow(ax2, (7.21, 2.53), (7.47, 2.53), color=PALETTE["ink"], lw=1.1)

    draw_box(ax2, 0.25, 0.22, 9.50, 1.48,
             "为何必须用物理时钟 p_t = floor(τ / 40 ms) 而非简单序列下标？\n"
             "• 若用序列下标，1 帧视频（数百图块）会把相邻音频强行推远，\n"
             "  破坏唇音与音画事件同步；\n"
             "• 绑定统一 40 ms 时钟后，同毫秒画面与声波的 Δp_t = 0，注意力精准锁定。",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.1, fontsize=7.4, ha="left")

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
