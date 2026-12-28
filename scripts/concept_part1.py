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
        (14.2, 6.75),
        (0, 14.2),
        (0, 6.75),
        "v3.0 全书 1 + 8 九册精装学习地图与 Thinker-First 主干路径",
    )

    # ---- Top Band (y = 5.42 .. 6.52): Three Reader Shortcut Tracks ----
    card_w = 2.18
    card_gap = 0.15
    xs = [0.20 + i * (card_w + card_gap) for i in range(6)]
    cxs = [x + card_w / 2.0 for x in xs]

    reader_tracks = [
        (
            6.32,
            "读者 A · 零基础（Vol.0 起）",
            PALETTE["blue"],
            TINTS["blue"],
            [1, 2, 3, 5],
            [4],
            [(11.74, "跳 Vol.4 / 6")],
        ),
        (
            5.94,
            "读者 B · 算法 / Thinker",
            PALETTE["rust"],
            TINTS["rust"],
            [1, 2, 4, 5],
            [3],
            [(4.78, "核心深研"), (9.42, "跳 Vol.3")],
        ),
        (
            5.56,
            "读者 C · 实时 Agent / 工程",
            PALETTE["ochre"],
            TINTS["ochre"],
            [3],
            [1, 2],
            [(4.78, "直跳 Vol.3"), (11.74, "下接 Vol.8 实战")],
        ),
    ]

    for ry, rlabel, rcol, rfc, stops, skips, notes in reader_tracks:
        draw_box(
            ax, 0.20, ry - 0.14, 2.66, 0.28, rlabel,
            fc=rfc, ec=rcol, lw=1.0, fontsize=7.6, text_color=rcol, fontweight=600,
            rounding=0.06, zorder=4,
        )
        # Draw horizontal guide and segments across Vol.1..Vol.5 columns
        first_stop = stops[0]
        if first_stop == 1:
            ax.plot([2.88, cxs[1]], [ry, ry], color=rcol, lw=2.0, zorder=3)
        else:
            ax.plot([2.88, cxs[first_stop]], [ry, ry], color=rcol, lw=1.7, ls="--", zorder=3)
            draw_arrow(
                ax, (cxs[first_stop] - 0.34, ry), (cxs[first_stop] - 0.12, ry),
                color=rcol, lw=1.7, head_length=4.5, head_width=2.8, zorder=5,
            )

        for idx in range(len(stops) - 1):
            s0, s1 = stops[idx], stops[idx + 1]
            x0, x1 = cxs[s0], cxs[s1]
            is_jump = (s1 - s0) > 1
            ax.plot([x0, x1], [ry, ry], color=rcol, lw=2.0 if not is_jump else 1.7,
                    ls="--" if is_jump else "-", zorder=3)
            draw_arrow(
                ax, (x1 - 0.36, ry), (x1 - 0.12, ry),
                color=rcol, lw=1.8, head_length=4.5, head_width=2.8, zorder=5,
            )

        # For Reader C, add rightward dashed tail pointing directly into Vol.8 note
        if rcol == PALETTE["ochre"]:
            ax.plot([cxs[3], 10.96], [ry, ry], color=rcol, lw=1.7, ls="--", zorder=3)
            draw_arrow(
                ax, (10.72, ry), (10.99, ry),
                color=rcol, lw=1.7, head_length=4.5, head_width=2.8, zorder=5,
            )

        for s_idx in stops:
            ax.add_patch(Circle((cxs[s_idx], ry), 0.105, facecolor=rcol, edgecolor="#FFFFFF", lw=1.2, zorder=6))
            ax.add_patch(Circle((cxs[s_idx], ry), 0.042, facecolor="#FFFFFF", edgecolor="none", zorder=7))

        for s_idx in skips:
            ax.add_patch(Circle((cxs[s_idx], ry), 0.085, facecolor="#FFFFFF", edgecolor=rcol, lw=1.1, ls="--", zorder=6))

        for nx, ntxt in notes:
            ax.text(
                nx, ry, ntxt, ha="center", va="center", fontsize=7.5, color=rcol, fontweight=600,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=rcol, lw=0.75),
                zorder=8,
            )

    # Vertical subtle column alignment ticks down to main spine cards
    for i in range(1, 6):
        ax.plot([cxs[i], cxs[i]], [5.04, 5.44], color=PALETTE["line"], lw=0.85, ls=":", zorder=2)

    # ---- Middle Main Spine (y = 2.48 .. 5.02): Vol.0 .. Vol.5 ----
    main_vols = [
        (
            "Vol.0 · 导引卷",
            "4 轻章 · 00 / 00a–c",
            "• 声波与语谱图排障\n• 零 GPU 首个原型\n• 显存账与 20 问索引",
            "必读起点 · 3.5–4h",
            TINTS["blue"],
            PALETTE["blue"],
            False,
        ),
        (
            "Vol.1 · 感知与识别",
            "Ch01–09",
            "• 降噪 / AEC / VAD\n• 连续编码器与 SSL\n• 流式 ASR / 分离唇读",
            "听得清 · 感知底座",
            TINTS["teal"],
            PALETTE["teal"],
            False,
        ),
        (
            "Vol.2 · Thinker 主干",
            "Ch10–16",
            "• 通用理解与副语言\n• TMRoPE / DeltaNet\n• 声学推理与 AudioSAE",
            "听得懂 · Thinker 核心",
            TINTS["rust"],
            PALETTE["rust"],
            True,
        ),
        (
            "Vol.3 · 输出与实时",
            "Ch17–22",
            "• 编解码与可插拔发声\n• 全双工 16 步与打断\n• Agent 与 Serving 量化",
            "说得顺 · 实时闭环",
            TINTS["ochre"],
            PALETTE["ochre"],
            False,
        ),
        (
            "Vol.4 · 训练/RL/安全",
            "Ch23–28",
            "• 语料治理与预训练\n• 多模态 SFT 与在线 RL\n• 安全护栏与水印合规",
            "训得稳 · 对齐防线",
            TINTS["plum"],
            PALETTE["plum"],
            False,
        ),
        (
            "Vol.5 · 语料与基准",
            "Ch29–34",
            "• ASR / 理解语料体系\n• 四条评测红线反捷径\n• 7 大赛道难例签收",
            "评得准 · 科学度量",
            TINTS["slate"],
            PALETTE["slate"],
            False,
        ),
    ]

    for i, (vhead, vsub, vbody, vfoot, vfc, vec, is_hub) in enumerate(main_vols):
        gx = xs[i]
        draw_header_card(
            ax, gx, 2.48, card_w, 2.54, vhead,
            ec=vec, fc=vfc, header_h=0.40, title_fs=8.1, rounding=0.09,
            lw=2.1 if is_hub else 1.3, zorder=3,
        )
        if is_hub:
            draw_box(
                ax, gx + 0.10, 5.06, card_w - 0.20, 0.28,
                "★ Thinker-First 主干核心",
                fc=vec, ec=vec, lw=0.8, fontsize=7.5, text_color="#FFFFFF", fontweight=600,
                rounding=0.06, zorder=6,
            )
        ax.text(gx + card_w / 2.0, 4.38, vsub, ha="center", va="center",
                fontsize=8.0, color=vec, fontweight=600, zorder=5)
        draw_box(
            ax, gx + 0.08, 3.06, card_w - 0.16, 1.16, vbody,
            fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.55,
            text_color=PALETTE["ink"], ha="left", va="center", pad_x=0.07,
            linespacing=1.38, rounding=0.06, zorder=4,
        )
        draw_box(
            ax, gx + 0.08, 2.58, card_w - 0.16, 0.38, vfoot,
            fc="#FFFFFF", ec=vec, lw=0.95, fontsize=7.55, text_color=vec, fontweight=600,
            rounding=0.06, zorder=4,
        )
        if i < 5:
            is_primary_spine = i < 2
            draw_arrow(
                ax, (gx + card_w + 0.01, 3.74), (xs[i + 1] - 0.01, 3.74),
                color=PALETTE["rust"] if is_primary_spine else PALETTE["slate"],
                lw=2.0 if is_primary_spine else 1.55,
                head_length=4.8, head_width=3.0, zorder=5,
            )

    # ---- Bottom Support Band (y = 0.14 .. 1.94): Vol.6 / Vol.7 / Vol.8 / Layer-4 ----
    sub_w = 3.28
    sub_gap = 0.20
    sub_xs = [0.24 + i * (sub_w + sub_gap) for i in range(4)]
    sub_cards = [
        (
            "Vol.6 · 选修扩展卷（Ch35–37）",
            "• Ch35 连续与扩散声学生成\n• Ch36 音乐 / 音效与指令分离\n• Ch37 空间阵列与具身音视频",
            "选修专题 · 首遍可跳过",
            TINTS["plum"],
            PALETTE["plum"],
            "--",
        ),
        (
            "Vol.7 · 习题册与附录卷",
            "• 分章独立习题与 16 道 CAP 大题\n• AppA 全局符号 / AppB 排障树\n• AppC 高阶数学证明与核验",
            "配套工具书 · 随查随练",
            TINTS["blue"],
            PALETTE["blue"],
            "-",
        ),
        (
            "Vol.8 · 源码手册与实战营",
            "• HB-00–HB-07 上游源码精读\n• 5 营零 GPU 实战与 18 微玩具\n• 端到端语音助手可复现工程",
            "配套实战 · 代码落地",
            TINTS["teal"],
            PALETTE["teal"],
            "-",
        ),
        (
            "Layer-4 · 活体生态（不入纸）",
            "• ecosystem/ 季度定价与 TCO\n• API 退市日历与季度选型榜\n• docs/extensions/ 延伸专题",
            "高频在线维护 · 独立隔离",
            TINTS["slate"],
            PALETTE["slate"],
            "-.",
        ),
    ]

    for j, (shead, sbody, sfoot, sfc, sec, sls) in enumerate(sub_cards):
        sx = sub_xs[j]
        draw_header_card(
            ax, sx, 0.14, sub_w, 1.80, shead,
            ec=sec, fc=sfc, header_h=0.36, title_fs=8.0, rounding=0.09,
            lw=1.3, ls=sls, zorder=3,
        )
        draw_box(
            ax, sx + 0.12, 0.64, sub_w - 0.24, 0.88, sbody,
            fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.65,
            text_color=PALETTE["ink"], ha="left", va="center", pad_x=0.10,
            linespacing=1.36, rounding=0.06, zorder=4,
        )
        draw_box(
            ax, sx + 0.12, 0.23, sub_w - 0.24, 0.32, sfoot,
            fc="#FFFFFF", ec=sec, lw=0.90, ls=sls, fontsize=7.6, text_color=sec, fontweight=600,
            rounding=0.05, zorder=4,
        )

    # Horizontal bracket bus collecting the entire Main Spine (Vol.0..Vol.5) before fanning out to Bottom Band
    y_bus = 2.35
    ax.plot([cxs[0], cxs[-1]], [y_bus, y_bus], color=PALETTE["slate"], lw=1.35, zorder=4)
    for cx_spine in cxs:
        ax.plot([cx_spine, cx_spine], [y_bus, 2.48], color=PALETTE["slate"], lw=1.1, zorder=4)
        ax.add_patch(Circle((cx_spine, y_bus), 0.036, facecolor=PALETTE["slate"], edgecolor="#FFFFFF", lw=0.6, zorder=5))

    connectors = [
        (sub_xs[0] + sub_w / 2.0, PALETTE["plum"], "--", "选修延伸"),
        (sub_xs[1] + sub_w / 2.0, PALETTE["blue"], "-", "习题与附录"),
        (sub_xs[2] + sub_w / 2.0, PALETTE["ochre"], "-", "Agent / 实战落地"),
        (sub_xs[3] + sub_w / 2.0, PALETTE["slate"], "-.", "季度快照隔离"),
    ]
    for cx_conn, ccol, cls, clbl in connectors:
        ax.add_patch(Circle((cx_conn, y_bus), 0.044, facecolor=ccol, edgecolor="#FFFFFF", lw=0.7, zorder=6))
        draw_arrow(
            ax, (cx_conn, y_bus - 0.02), (cx_conn, 1.96),
            color=ccol, lw=1.55, ls=cls, head_length=4.6, head_width=2.9, zorder=5,
        )
        ax.text(
            cx_conn + 0.11, 2.15, clbl, ha="left", va="center",
            fontsize=7.55, color=ccol, fontweight=600,
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.95),
            zorder=6,
        )

    return save_concept_png(fig, FIG_DIR / "fig88_concept_gate_roadmap.png")


def make_fig89_concept_stft_uncertainty() -> Path:
    fig = plt.figure(figsize=(11.4, 4.95))
    gs = fig.add_gridspec(2, 3, height_ratios=[4.3, 0.64], hspace=0.12, wspace=0.16, top=0.80, bottom=0.04, left=0.02, right=0.98)
    fig.suptitle(
        "Gabor 时频不确定性原理（$\\Delta t \\cdot \\Delta f \\geq \\frac{1}{4\\pi}$）与多分辨率 STFT 动机",
        fontsize=10.8,
        y=0.955,
        color=PALETTE["ink"],
    )

    configs = [
        (
            "① (a) 短窗 $N_{\\mathrm{win}}=80$ (5 ms)\n时间敏锐 · 频率模糊",
            8,
            3,
            PALETTE["rust"],
            TINTS["rust"],
            0.18,
            "锁定爆破音 /p/ 瞬态起音（竖虚线）\n基频谐波混叠，音高难分辨",
        ),
        (
            "② (b) 标准窗 $N_{\\mathrm{win}}=400$ (25 ms)\n时频折中 · 共振峰平衡",
            4,
            6,
            PALETTE["teal"],
            TINTS["teal"],
            0.42,
            "Whisper / HuBERT / Mel 黄金窗长\n兼顾音素转移与共振峰结构",
        ),
        (
            "③ (c) 长窗 $N_{\\mathrm{win}}=1024$ (64 ms)\n频率极细 · 时间拖尾",
            2,
            12,
            PALETTE["blue"],
            TINTS["blue"],
            0.84,
            "清晰分离低频基频谐波（横虚线）\n瞬态起音在时间轴严重涂抹",
        ),
    ]

    for col_idx, (title, nx, ny, ec, fc, win_frac, note) in enumerate(configs):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.set_xlim(0, 10.4)
        ax.set_ylim(-2.1, 10.6)
        ax.axis("off")

        dx = 8.8 / nx
        dy = 7.6 / ny
        hx, hy = nx // 2, ny // 2
        for ix in range(nx):
            for iy in range(ny):
                highlight = (ix == hx and iy == hy)
                rect = Rectangle(
                    (0.75 + ix * dx, 1.40 + iy * dy),
                    dx * 0.93,
                    dy * 0.90,
                    facecolor=ec if highlight else fc,
                    edgecolor=ec,
                    linewidth=1.15 if highlight else 0.7,
                    alpha=0.90 if highlight else 0.72,
                    zorder=3,
                )
                ax.add_patch(rect)

        # Pedagogical concrete cue: /p/ transient in (a), harmonic pair in (c)
        if col_idx == 0:
            tx_p = 0.75 + 1.46 * dx
            ax.plot([tx_p, tx_p], [1.45, 8.95], color=PALETTE["ink"], lw=1.35, ls="--", zorder=6)
            ax.text(tx_p + 0.14, 8.55, "/p/", ha="left", va="center", fontsize=7.5, color=PALETTE["ink"], fontweight=600,
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["rust"], "lw": 0.7}, zorder=7)
        elif col_idx == 2:
            for fy_h in [1.40 + 2.45 * dy, 1.40 + 4.45 * dy]:
                ax.plot([0.82, 9.45], [fy_h, fy_h], color=PALETTE["ink"], lw=1.2, ls="--", zorder=6)
            ax.text(1.05, 1.40 + 3.45 * dy, "谐波", ha="left", va="center", fontsize=7.4, color=PALETTE["ink"], fontweight=600,
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7}, zorder=7)

        # Dimension callout on highlighted Gabor cell (stacked in narrow col 0 to prevent overflow!)
        cell_x0 = 0.75 + hx * dx
        cell_y0 = 1.40 + hy * dy
        cell_w = dx * 0.93
        cell_h = dy * 0.90
        cell_lbl = "$\\Delta t$\n$\\times\\Delta f$" if col_idx == 0 else "$\\Delta t \\times \\Delta f$"
        ax.text(
            cell_x0 + cell_w / 2.0,
            cell_y0 + cell_h / 2.0,
            cell_lbl,
            ha="center",
            va="center",
            fontsize=7.1 if col_idx == 0 else 7.4,
            color="#FFFFFF",
            fontweight=600,
            linespacing=1.15,
            zorder=5,
        )

        # Mini Hann window shape inset at top right of grid
        wx0, wy0, ww, wh = 6.55, 9.16, 3.25, 1.24
        draw_box(ax, wx0, wy0, ww, wh, "", fc="#FFFFFF", ec=ec, lw=0.85, rounding=0.14, zorder=4)
        u = np.linspace(0, 1, 60)
        w_half = 0.43 * win_frac * ww
        cx_w = wx0 + ww * 0.50
        xs_w = cx_w - w_half + 2.0 * w_half * u
        ys_w = wy0 + 0.14 + 0.42 * (0.5 - 0.5 * np.cos(2.0 * np.pi * u))
        ax.plot([wx0 + 0.16, wx0 + ww - 0.16], [wy0 + 0.14, wy0 + 0.14], color=PALETTE["line"], lw=0.7, zorder=4)
        ax.fill_between(xs_w, wy0 + 0.14, ys_w, color=fc, alpha=0.85, zorder=5)
        ax.plot(xs_w, ys_w, color=ec, lw=1.2, zorder=6)
        ax.text(wx0 + ww / 2.0, wy0 + 0.94, "Hann 窗宽", ha="center", va="center", fontsize=7.4, color=ec, zorder=6)

        # Axes arrows
        draw_arrow(ax, (0.65, 1.25), (9.95, 1.25), color=PALETTE["ink"], lw=1.15, zorder=5)
        draw_arrow(ax, (0.65, 1.25), (0.65, 9.45), color=PALETTE["ink"], lw=1.15, zorder=5)
        ax.text(9.90, 0.72, "时间 $t$", ha="right", va="center", fontsize=8.1, color=PALETTE["ink"])
        ax.text(0.65, 9.88, "频率 $f$", ha="left", va="center", fontsize=8.1, color=PALETTE["ink"])

        # Uncertainty area badge
        ax.text(
            5.20,
            0.28,
            "单格面积 $\\Delta t \\cdot \\Delta f \\geq \\frac{1}{4\\pi}$（恒定下界）",
            ha="center",
            va="center",
            fontsize=7.6,
            color=ec,
        )
        draw_box(
            ax, 0.25, -1.98, 9.90, 1.66, note,
            fc=PALETTE["bg"], ec=ec, lw=0.95, fontsize=7.7, rounding=0.14, zorder=3,
        )
        ax.set_title(title, fontsize=9.2, pad=7, color=PALETTE["ink"])

    ax_bot = fig.add_subplot(gs[1, :])
    ax_bot.set_xlim(0, 11.4)
    ax_bot.set_ylim(0, 1.0)
    ax_bot.axis("off")
    draw_box(
        ax_bot,
        0.06,
        0.10,
        11.28,
        0.80,
        "多分辨率 STFT（MR-STFT）：(1, 16000) → (201, 100) [N_fft=400, H=160]，声码器叠加 N ∈ {128..2048} 兼顾瞬态与谐波",
        fc=PALETTE["bg"],
        ec=PALETTE["teal"],
        lw=1.05,
        fontsize=8.0,
        text_color=PALETTE["teal"],
        rounding=0.08,
    )

    return save_concept_png(fig, FIG_DIR / "fig89_concept_stft_uncertainty.png")


def make_fig90_concept_causal_gqa() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.20),
        (0, 13.4),
        (0, 5.20),
        "因果自注意力掩码、分组查询注意力（GQA）与增量 KV Cache 机制",
    )

    # Panel (a): 5x5 Causal Mask
    draw_header_card(
        ax, 0.20, 0.24, 3.88, 4.66,
        "① (a) 因果掩码 M_causal（禁看未来）",
        ec=PALETTE["teal"], fc=PALETTE["bg"], header_h=0.45, title_fs=8.2, zorder=2,
    )
    cell = 0.54
    x0, y0 = 0.88, 1.16
    for r in range(5):
        ax.text(x0 - 0.16, y0 + (4 - r) * cell + cell / 2, f"$q_{r+1}$", ha="right", va="center", fontsize=8.2, color=PALETTE["ink"], zorder=5)
        ax.text(x0 + r * cell + cell / 2, y0 + 5 * cell + 0.12, f"$k_{r+1}$", ha="center", va="bottom", fontsize=8.2, color=PALETTE["ink"], zorder=5)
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
                "0" if allowed else "$-\\infty$",
                ha="center",
                va="center",
                fontsize=8.0,
                color=PALETTE["teal"] if allowed else PALETTE["muted"],
                fontweight="semibold" if is_diag else "normal",
                zorder=5,
            )
    draw_box(
        ax, 0.40, 0.42, 3.48, 0.54,
        "时间步 t 仅看历史 1..t，屏蔽 j > t",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.9, text_color=PALETTE["teal"], rounding=0.06, zorder=4,
    )

    # Panel (b): GQA grouping (H_q = 8 sharing H_kv = 2)
    draw_header_card(
        ax, 4.30, 0.24, 4.50, 4.66,
        "② (b) GQA 分组共享（H_q=8, H_kv=2）",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.45, title_fs=8.2, zorder=2,
    )
    ax.text(6.55, 4.12, "8 个独立查询头（Query Heads）", ha="center", va="center", fontsize=7.9, color=PALETTE["muted"], zorder=4)
    for i in range(8):
        col = PALETTE["blue"] if i < 4 else PALETTE["rust"]
        tfc = TINTS["blue"] if i < 4 else TINTS["rust"]
        qx = 4.52 + i * 0.51
        draw_box(ax, qx, 3.30, 0.44, 0.56, f"$Q_{i+1}$", fc=tfc, ec=col, lw=0.95, fontsize=7.8, rounding=0.05, zorder=4)
        local_idx = i if i < 4 else i - 4
        base_x = 4.96 if i < 4 else 7.02
        target_x = base_x + local_idx * 0.36
        draw_arrow(
            ax, (qx + 0.22, 3.26), (target_x, 2.38),
            color=col, lw=1.0, head_length=4.5, head_width=2.8, zorder=5,
        )
    draw_box(
        ax, 4.62, 1.62, 1.74, 0.72,
        "共享 KV 组 1\n$(K_1, V_1)$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=8.2, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 6.72, 1.62, 1.74, 0.72,
        "共享 KV 组 2\n$(K_2, V_2)$",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, fontsize=8.2, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 4.52, 0.42, 4.06, 0.92,
        "KV 显存压缩倍率 = H_q / H_kv = 4×\n总字节 = 2·L·B·H_kv·S·d_h·b",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=8.0, text_color=PALETTE["teal"], rounding=0.07, zorder=4,
    )

    # Panel (c): Incremental KV Cache step with concrete tensor shapes
    draw_header_card(
        ax, 9.02, 0.24, 4.18, 4.66,
        "③ (c) 增量 KV Cache 复用",
        ec=PALETTE["ochre"], fc=PALETTE["bg"], header_h=0.45, title_fs=8.2, zorder=2,
    )
    draw_box(
        ax, 9.24, 3.58, 3.74, 0.62,
        "新 token $x_t \\to (q_t, k_t, v_t)$ · (1, 128)",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=8.0, rounding=0.07, zorder=4,
    )

    draw_arrow(ax, (9.48, 3.54), (9.48, 1.54), color=PALETTE["blue"], lw=1.55, zorder=5)
    draw_box(
        ax, 9.18, 2.38, 0.62, 0.42, "$q_t$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.9, fontsize=8.2, text_color=PALETTE["blue"], rounding=0.05, zorder=6,
    )

    draw_box(
        ax, 9.96, 2.02, 1.98, 1.02, "",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.05, rounding=0.07, zorder=4,
    )
    ax.text(10.95, 2.84, "历史 $K,V$: $(t-1, 128)$", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=5)
    draw_frame_strip(ax, 10.10, 2.18, 1.70, 0.40, 5, "#FFFFFF", PALETTE["slate"], gap=0.04, zorder=5)

    draw_box(
        ax, 12.04, 2.02, 0.94, 1.02,
        "追加\n$k_t, v_t$",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=7.8, text_color=PALETTE["rust"], rounding=0.07, zorder=4,
    )

    draw_arrow(ax, (12.51, 3.54), (12.51, 3.08), color=PALETTE["rust"], lw=1.35, zorder=5)
    ax.text(12.36, 3.30, "$k_t, v_t$", ha="right", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=6)

    ax.plot([10.04, 12.90], [1.88, 1.88], color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.plot([10.04, 10.04], [1.88, 1.96], color=PALETTE["teal"], lw=1.15, zorder=5)
    ax.plot([12.90, 12.90], [1.88, 1.96], color=PALETTE["teal"], lw=1.15, zorder=5)
    draw_arrow(ax, (11.47, 1.88), (11.47, 1.54), color=PALETTE["teal"], lw=1.45, zorder=5)
    ax.text(11.62, 1.69, "$K_{1:t}$: (t, 128)", ha="left", va="center", fontsize=7.6, color=PALETTE["teal"], zorder=6)

    draw_box(
        ax, 9.24, 0.42, 3.74, 1.04,
        "$q_t (1,128) \\times K_{1:t}^{\\top} (128,t) \\to h_t$\n单步 $O(t)$ 替代全量重算 $O(t^2)$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=7.9, rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig90_concept_causal_gqa.png")


def make_fig91_concept_rvq_fsq_geometry() -> Path:
    fig = plt.figure(figsize=(12.8, 5.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 0.72], hspace=0.34, wspace=0.22, top=0.83, bottom=0.04, left=0.06, right=0.97)
    fig.suptitle(
        "离散音频量化的两种几何哲学：显式残差逼近 (RVQ) vs. 隐式整数格点 (FSQ)",
        fontsize=11.2,
        y=0.96,
        color=PALETTE["ink"],
    )

    # (a) 2D RVQ residual shrinking vector diagram with soft Voronoi cells
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.3, 4.45)
    ax.set_ylim(-0.3, 3.85)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(PALETTE["bg"])
    ax.tick_params(labelsize=8.2)

    c1 = np.array([[0.65, 0.65], [2.40, 1.40], [0.95, 3.05], [3.95, 3.45]])
    vx = np.linspace(-0.3, 4.45, 240)
    vy = np.linspace(-0.3, 3.85, 220)
    XX, YY = np.meshgrid(vx, vy)
    dists = np.stack([(XX - cx) ** 2 + (YY - cy) ** 2 for cx, cy in c1], axis=0)
    vor = np.argmin(dists, axis=0)
    vor_colors = matplotlib.colors.ListedColormap(["#F3EFE6", "#EBF3F7", "#F2EEF5", "#F7F1E5"])
    ax.imshow(vor, extent=(-0.3, 4.45, -0.3, 3.85), origin="lower", cmap=vor_colors, alpha=0.85, aspect="equal", zorder=0)
    ax.contour(XX, YY, vor, levels=[0.5, 1.5, 2.5], colors="#B5AEA0", linestyles="--", linewidths=0.9, zorder=1)

    ax.grid(True, color="#DDD7C8", linestyle=":", linewidth=0.55, zorder=1)
    ax.set_xlabel("潜空间维度 $z_1$", fontsize=8.8)
    ax.set_ylabel("潜空间维度 $z_2$", fontsize=8.8)
    ax.set_title("① (a) 多级残差向量量化 (RVQ)：逐级缩小误差半径", fontsize=9.6, pad=7)

    ax.scatter(c1[:, 0], c1[:, 1], color=PALETTE["slate"], marker="x", s=60, lw=1.6, zorder=4, label="第 1 级码本 $e_{1,k}$")
    z = np.array([3.06, 2.14])
    e1 = np.array([2.40, 1.40])
    e2_end = np.array([2.84, 2.02])
    e3_end = np.array([3.04, 2.13])

    ax.scatter([z[0]], [z[1]], color=PALETTE["rust"], s=88, zorder=7, edgecolor="#111111", lw=0.9, label="连续潜向量 $z_e$")
    draw_arrow(ax, (0.02, 0.02), tuple(e1), color=PALETTE["blue"], lw=2.1, zorder=5)
    draw_arrow(ax, tuple(e1), tuple(e2_end), color=PALETTE["teal"], lw=2.1, zorder=5)
    draw_arrow(ax, tuple(e2_end), tuple(e3_end), color=PALETTE["ochre"], lw=2.0, head_length=4.5, head_width=2.8, zorder=6)

    ax.add_patch(Circle(tuple(e1), float(np.linalg.norm(z - e1)), fill=False, edgecolor=PALETTE["blue"], linestyle=":", lw=1.1, zorder=3))
    ax.add_patch(Circle(tuple(e2_end), float(np.linalg.norm(z - e2_end)), fill=False, edgecolor=PALETTE["teal"], linestyle=":", lw=1.1, zorder=3))

    ax.text(
        1.10, 0.42, "$q_1 = e_1$（粗语义）", color=PALETTE["blue"], fontsize=8.1, zorder=6,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88},
    )
    ax.text(
        2.78, 1.38, "$q_2 = e_2$（残差）", color=PALETTE["teal"], fontsize=8.1, zorder=6,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88},
    )
    ax.text(
        3.32, 1.98, "$q_3$", color=PALETTE["ochre"], fontsize=8.3, fontweight=600, zorder=7,
        bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90},
    )
    ax.annotate(
        "$z_e \\approx q_1 + q_2 + q_3$",
        xy=tuple(z),
        xytext=(1.35, 3.30),
        fontsize=8.5,
        color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFFFF", "edgecolor": PALETTE["rust"], "lw": 0.85},
        zorder=8,
    )
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # (b) 2D FSQ implicit integer lattice L = [5, 5] => 25 codes
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(-2.65, 2.65)
    ax.set_ylim(-2.65, 2.75)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.tick_params(labelsize=8.2)
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlabel("有界坐标 round(2 tanh(z₁)) ∈ {-2..2}", fontsize=8.6)
    ax.set_ylabel("有界坐标 round(2 tanh(z₂))", fontsize=8.6)
    ax.set_title("② (b) 有限标量量化 (FSQ)：隐式格点零死码", fontsize=9.6, pad=7)

    samples = [(-1.35, 1.28, -1, 1), (0.72, -1.70, 1, -2), (1.82, 0.35, 2, 0)]
    for _, _, tx, ty in samples:
        ax.add_patch(Rectangle((tx - 0.5, ty - 0.5), 1.0, 1.0, facecolor=TINTS["rust"], edgecolor="none", alpha=0.65, zorder=1))

    for v in [-1.5, -0.5, 0.5, 1.5]:
        ax.axvline(v, color="#CEC7B8", linestyle="-", linewidth=0.9, zorder=2)
        ax.axhline(v, color="#CEC7B8", linestyle="-", linewidth=0.9, zorder=2)

    gx, gy = np.meshgrid([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2])
    ax.scatter(
        gx.ravel(), gy.ravel(), color=PALETTE["teal"], s=58, edgecolor="#111111", lw=0.8,
        zorder=4, label="隐式格点 (5×5=25 码字)",
    )
    for idx_s, (sx, sy, tx, ty) in enumerate(samples):
        ax.scatter(
            [sx], [sy], color=PALETTE["rust"], marker="o", s=52, edgecolor="#FFFFFF", lw=0.7,
            zorder=5, label="四舍五入吸附" if idx_s == 0 else None,
        )
        draw_arrow(ax, (sx, sy), (tx, ty), color=PALETTE["rust"], lw=1.35, head_length=4.8, head_width=3.0, zorder=6)

    ax.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    ax_f0 = fig.add_subplot(gs[1, 0])
    ax_f0.set_xlim(0, 10)
    ax_f0.set_ylim(0, 1)
    ax_f0.axis("off")
    draw_box(
        ax_f0, 0.05, 0.08, 9.90, 0.84,
        "RVQ：显式查表 + 逐级残差叠加；依赖 EMA / 死码重启，支持变码率截断",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.95, fontsize=7.9, text_color=PALETTE["blue"], rounding=0.10,
    )

    ax_f1 = fig.add_subplot(gs[1, 1])
    ax_f1.set_xlim(0, 10)
    ax_f1.set_ylim(0, 1)
    ax_f1.axis("off")
    draw_box(
        ax_f1, 0.05, 0.08, 9.90, 0.84,
        "FSQ：零显式码本 · 零 EMA 超参 · 词表 $|V| = \\prod L_d$ (如 $3^8=6{,}561, 4^8=65{,}536$)",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.9, text_color=PALETTE["teal"], rounding=0.10,
    )

    return save_concept_png(fig, FIG_DIR / "fig91_concept_rvq_fsq_geometry.png")


def make_fig92_concept_otcfm_vs_diffusion() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.15),
        (0, 13.4),
        (0, 5.15),
        "最优传输条件流匹配 (OT-CFM) 直线路径 vs. 弯曲扩散路径与 CFG 引导",
    )

    draw_header_card(
        ax, 0.20, 0.22, 9.15, 4.66,
        "① (a) 概率流轨迹：OT-CFM 恒速直线流 vs. VP-SDE 弯曲扩散",
        ec=PALETTE["teal"], fc="#FFFFFF", header_h=0.45, title_fs=8.3, zorder=2,
    )

    ax.add_patch(Ellipse((1.62, 2.15), 1.92, 2.48, facecolor=TINTS["slate"], edgecolor=PALETTE["slate"], lw=1.25, ls="--", zorder=3))
    rng = np.random.default_rng(7)
    gx = 1.56 + rng.normal(0, 0.34, 16)
    gy = 2.15 + rng.normal(0, 0.48, 16)
    ax.scatter(gx, gy, color=PALETTE["slate"], s=14, alpha=0.42, zorder=4)
    ax.text(1.62, 3.84, "先验高斯噪声\n$p_0 = \\mathcal{N}(0, I)$ (τ=0)",
            ha="center", va="center", fontsize=8.1, color=PALETTE["slate"], zorder=5)

    ax.add_patch(Ellipse((7.88, 3.16), 2.34, 1.34, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.3, zorder=3))
    ax.text(8.12, 3.20, "条件目标声学分布\n$p_1(x \\mid c)$\n（文本 + 音色）",
            ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], linespacing=1.28, zorder=5)

    ax.add_patch(Ellipse((7.88, 1.15), 2.26, 1.05, facecolor=TINTS["ochre"], edgecolor=PALETTE["ochre"], lw=1.15, ls="--", zorder=3))
    ax.text(7.88, 1.15, "无条件平均模态\n$p_1(x \\mid \\emptyset)$",
            ha="center", va="center", fontsize=8.0, color=PALETTE["ochre"], linespacing=1.30, zorder=5)

    x0_pt = (2.06, 2.02)
    x1_pt = (6.86, 3.04)
    ax.scatter([x0_pt[0]], [x0_pt[1]], color=PALETTE["ink"], s=48, edgecolor="#FFFFFF", lw=0.8, zorder=7)
    ax.text(1.76, 1.62, "$x_0=(-2,1)$", ha="center", va="center", fontsize=7.8, color=PALETTE["ink"], fontweight="semibold", zorder=7)
    ax.scatter([x1_pt[0]], [x1_pt[1]], color=PALETTE["teal"], s=58, edgecolor="#111111", lw=0.9, zorder=7)
    ax.text(6.32, 2.58, "$x_1=(3,4)$", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight="semibold", zorder=7)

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
        ax, 2.90, 3.76, 3.92, 0.48,
        "VP-SDE 弯曲扩散路径（需 20–50 步求解）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.9, text_color=PALETTE["rust"], rounding=0.06, zorder=6,
    )

    draw_arrow(ax, x0_pt, (x1_pt[0] - 0.08, x1_pt[1] - 0.02), color=PALETTE["teal"], lw=2.5, head_length=6.2, head_width=3.8, zorder=6)
    for frac in [0.25, 0.50, 0.75]:
        px = x0_pt[0] + frac * (x1_pt[0] - x0_pt[0])
        py = x0_pt[1] + frac * (x1_pt[1] - x0_pt[1])
        ax.scatter([px], [py], color=PALETTE["teal"], edgecolor="#FFFFFF", lw=0.9, s=48, zorder=7)

    draw_box(
        ax, 2.52, 0.44, 4.02, 0.96,
        "OT-CFM 直线流：$x_\\tau = (1-\\tau)x_0 + \\tau x_1$\n恒定速度 $u_\\tau = x_1 - x_0 = (5, 3)$（2–10 步收敛）",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.95, fontsize=7.8, text_color=PALETTE["teal"], rounding=0.07, zorder=6,
    )
    ax.plot([4.46, 4.46], [1.42, 2.44], color=PALETTE["teal"], lw=1.1, ls=":", zorder=5)

    # Right sub-panel: CFG vector geometry
    draw_header_card(
        ax, 9.58, 0.22, 3.62, 4.66,
        "② (b) CFG 无分类器引导几何",
        ec=PALETTE["blue"], fc=PALETTE["bg"], header_h=0.45, title_fs=8.3, zorder=2,
    )
    origin = (10.06, 1.48)
    v_u = (11.82, 1.88)
    v_c = (11.44, 2.86)
    v_cfg = (11.04, 3.88)

    draw_arrow(ax, origin, v_u, color=PALETTE["ochre"], lw=1.9, zorder=5)
    draw_arrow(ax, origin, v_c, color=PALETTE["teal"], lw=1.9, zorder=5)
    ax.plot([v_u[0], v_c[0]], [v_u[1], v_c[1]], color=PALETTE["slate"], lw=1.2, ls=":", zorder=4)
    ax.plot([v_c[0], v_cfg[0]], [v_c[1], v_cfg[1]], color=PALETTE["rust"], lw=1.2, ls=":", zorder=4)
    draw_arrow(ax, origin, v_cfg, color=PALETTE["rust"], lw=2.3, zorder=6)

    ax.scatter([origin[0]], [origin[1]], color=PALETTE["ink"], s=28, zorder=7)
    ax.text(11.92, 1.80, "$v_{\\mathrm{uncond}}$", ha="left", va="center", fontsize=8.2, color=PALETTE["ochre"], zorder=6)
    ax.text(11.60, 2.86, "$v_{\\mathrm{cond}}$", ha="left", va="center", fontsize=8.2, color=PALETTE["teal"], zorder=6)
    ax.text(11.22, 3.88, "$v_{\\mathrm{cfg}}$\n$(w > 1)$", ha="left", va="center", fontsize=8.2, color=PALETTE["rust"], zorder=6)
    ax.text(11.88, 2.38, "$v_c - v_u$", ha="left", va="center", fontsize=7.8, color=PALETTE["slate"], zorder=6)

    draw_box(
        ax, 9.78, 0.42, 3.22, 0.86,
        "$v_{\\mathrm{cfg}} = v_u + w(v_c - v_u)$\n过大 w 引发声学过饱和失真",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.8, text_color=PALETTE["ink"], rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig92_concept_otcfm_vs_diffusion.png")


# ---------------------------------------------------------------------------
# Chapter 1 Concept Diagrams: fig93 .. fig94
# ---------------------------------------------------------------------------

def make_fig93_concept_five_model_boundaries() -> Path:
    fig, ax = setup_canvas(
        (13.4, 5.45),
        (0, 13.4),
        (0, 5.45),
        "五大核心概念的 I/O 模态边界与全双工控制层级（ALM · SLM · SDM · OLM · Voice Agent）",
    )

    # Outer system boundary: ⑤ Voice Agent
    draw_box(ax, 0.20, 0.18, 13.00, 5.06, "", fc=PALETTE["bg"], ec=PALETTE["rust"], lw=1.65, ls="--", rounding=0.15, zorder=1)
    draw_box(
        ax, 0.38, 4.64, 12.64, 0.46,
        r"⑤ Voice Agent（系统级）= 模型内核 + WebRTC/AEC + 轮次打断 + 外部工具 $U_{\mathrm{tool}}$ + 安全护栏",
        fc=PALETTE["rust"], ec=PALETTE["rust"], lw=0.8, fontsize=8.3, text_color="#FFFFFF", rounding=0.07, zorder=3,
    )

    # Left model cards (non-nested!): ④ OLM on top; below it ① ALM and ② SLM -> ③ SDM
    draw_box(ax, 0.40, 3.54, 8.36, 0.94, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.45, rounding=0.11, zorder=2)
    ax.text(0.62, 4.22, "④ OLM 全模态语言模型", ha="left", va="center", fontsize=8.9, color=PALETTE["blue"], fontweight="semibold", zorder=4)
    draw_box(
        ax, 4.56, 4.02, 4.00, 0.36,
        "I/O：T+A+I/V → 流式 T+S",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.9, fontsize=7.6, text_color=PALETTE["blue"], rounding=0.06, zorder=4,
    )
    ax.text(0.62, 3.76, "代表：GPT-4o · Gemini · Qwen3-Omni · MiniCPM-o 4.5", ha="left", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)

    # ① ALM independent card below OLM (audio understanding -> text only; does NOT enclose SLM/SDM)
    draw_box(ax, 0.40, 2.42, 8.36, 0.94, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, rounding=0.10, zorder=3)
    ax.text(0.62, 3.10, "① ALM 通用音频模型", ha="left", va="center", fontsize=8.6, color=PALETTE["teal"], fontweight="semibold", zorder=4)
    draw_box(
        ax, 4.56, 2.90, 4.00, 0.36,
        r"I/O：$A = (S \cup M \cup E) + T \to T$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, fontsize=7.6, text_color=PALETTE["teal"], rounding=0.06, zorder=4,
    )
    ax.text(0.62, 2.64, "代表：SALMONN · Qwen2-Audio · Audio Flamingo 3", ha="left", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)

    # ② SLM -> ③ SDM parallel progressive cards below ALM (speech-output models, strictly outside ALM)
    draw_header_card(
        ax, 0.40, 0.38, 3.92, 1.86,
        "② SLM 语音语言模型",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.40, title_fs=8.2, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 0.58, 1.34, 3.56, 0.38,
        "I/O：人类口语 S(+T) → S(+T)",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.85, fontsize=7.6, text_color=PALETTE["ochre"], rounding=0.05, zorder=5,
    )
    ax.text(
        2.36, 0.84,
        "纯语音：GSLM / TWIST\n语-文联合：Spirit-LM / GLM-4-Voice",
        ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )

    # ③ SDM bridging SLM & real-time full-duplex
    draw_header_card(
        ax, 4.84, 0.38, 3.92, 1.86,
        "③ SDM 口语对话模型",
        ec=PALETTE["plum"], fc=TINTS["plum"], header_h=0.40, title_fs=8.2, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 5.02, 1.34, 3.56, 0.38,
        "双流并发：$S_{\\mathrm{usr}} \\leftrightarrow S_{\\mathrm{sys}}$",
        fc="#FFFFFF", ec=PALETTE["plum"], lw=0.85, fontsize=7.6, text_color=PALETTE["plum"], rounding=0.05, zorder=5,
    )
    ax.text(
        6.80, 0.84,
        "显式建模停顿 / 回馈词 / 打断\nMoshi · PersonaPlex · LLaMA-Omni",
        ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.42, zorder=5,
    )
    draw_arrow(ax, (4.35, 1.31), (4.80, 1.31), color=PALETTE["plum"], lw=1.55, zorder=6)

    # Right side: Compact L0 -> L3 Full-Duplex Control Hierarchy (2 crisp lines/box!)
    draw_header_card(
        ax, 9.00, 0.38, 4.02, 4.10,
        "全双工控制层级（L0 → L3）",
        ec=PALETTE["slate"], fc="#FFFFFF", header_h=0.44, title_fs=8.3, rounding=0.11, zorder=2,
    )
    levels = [
        (3.24, "L0 外置控制器（LiveKit / Pipecat）", "外部 VAD 与脚本截断播放", TINTS["slate"], PALETTE["slate"]),
        (2.34, "L1 隐态侧车头（Freeze-Omni）", "分类头读取隐态判别让麦", TINTS["ochre"], PALETTE["ochre"]),
        (1.44, "L2 token 同步双流（Moshi / TDM）", "固定时钟原生建模打断与附和", TINTS["teal"], PALETTE["teal"]),
        (0.54, "L3 共享连续潜态（前沿探索）", "无离散切片的连续双流共演化", TINTS["plum"], PALETTE["plum"]),
    ]
    for idx_l, (ly, ltitle, ldesc, lfc, lec) in enumerate(levels):
        draw_box(
            ax, 9.20, ly, 3.62, 0.66,
            f"{ltitle}\n{ldesc}",
            fc=lfc, ec=lec, lw=1.0, fontsize=7.6, rounding=0.07, linespacing=1.30, zorder=4,
        )
        if idx_l < len(levels) - 1:
            draw_arrow(
                ax, (11.01, ly - 0.04), (11.01, levels[idx_l + 1][0] + 0.70),
                color=PALETTE["slate"], lw=1.1, head_length=3.6, head_width=2.4, zorder=5,
            )

    return save_concept_png(fig, FIG_DIR / "fig93_concept_five_model_boundaries.png")


def make_fig94_concept_six_paradigms_io() -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.55))
    fig.subplots_adjust(wspace=0.075, hspace=0.15, top=0.90, bottom=0.025, left=0.015, right=0.985)
    fig.suptitle("全模态与音频语言模型六大架构范式（A～F）演化与真实拓扑对比", fontsize=11.0, y=0.962, color=PALETTE["ink"])

    specs = [
        ("① 范式 A：级联管线（串行瓶颈）", PALETTE["slate"],
         "I/O：S → 文本 → S · 零语音税\n短板：纯文本窄门断韵律，TTFA 0.7～1.5 s"),
        ("② 范式 B：编码器 + 适配器 → LLM", PALETTE["blue"],
         "I/O：(A, T) → T · Whisper / AuT (12.5 Hz)\n短板：保留声学特征，但仅理解输出文本"),
        ("③ 范式 C：单流交错离散 AR", PALETTE["ochre"],
         "I/O：S ∪ T → S ∪ T · GLM-4-Voice\n短板：架构极简，单码本丢细声学细节"),
        ("④ 范式 D：多流 RQ / 深度子网", PALETTE["plum"],
         "I/O：$S_{\\mathrm{usr}} \\leftrightarrow S_{\\mathrm{sys}}$ · Moshi\n优势/短板：原生 L2 全双工 ~200 ms，锁步受语音税"),
        ("⑤ 范式 E：Thinker–Talker 双脑解耦", PALETTE["teal"],
         "I/O：全模态 → T + S · Qwen3-Omni\n优势：双脑解耦近零语音税，首包 ~234 ms"),
        ("⑥ 范式 F：连续潜空间 / 扩散流", PALETTE["rust"],
         "I/O：A × T → A × T · VibeVoice\n优势/短板：零量化可局部编辑，流式定长难"),
    ]

    for idx, (ax, (title, ec, foot)) in enumerate(zip(axes.flat, specs)):
        ax.set_xlim(0, 10.8)
        ax.set_ylim(0, 5.55)
        ax.axis("off")

        draw_header_card(
            ax, 0.08, 0.08, 10.64, 5.38, title,
            ec=ec, fc="#FFFFFF", header_h=0.62, title_fs=8.1, rounding=0.14, lw=1.35, zorder=2,
        )
        # Soft flush footer strip (eliminates 6 redundant nested border boxes)
        ax.add_patch(Rectangle(
            (0.16, 0.16), 10.48, 1.32,
            facecolor=PALETTE["bg"], edgecolor="none", zorder=2.4,
        ))
        ax.plot([0.24, 10.56], [1.48, 1.48], color=PALETTE["line"], lw=0.85, zorder=2.6)
        ax.text(
            0.40, 0.82, foot,
            ha="left", va="center", fontsize=7.65, color=PALETTE["ink"],
            linespacing=1.42, zorder=3,
        )

        # ---- 6 CLEAN, DISTINCT VISUAL TOPOLOGIES (y = 1.66 .. 4.66; <=17 inner boxes total) ----
        if idx == 0:
            # A: Cascade serial pipeline with pinched RED HOURGLASS text bottleneck (3 boxes)
            draw_wave_segment(ax, 0.36, 1.30, 3.20, 0.32, PALETTE["slate"], cycles=3.5, lw=1.3, zorder=5)
            ax.text(0.83, 2.48, "S", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=5)
            draw_arrow(ax, (1.36, 3.20), (1.76, 3.20), color=PALETTE["slate"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 1.80, 2.46, 1.48, 1.48, "ASR", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.15, fontsize=8.3, zorder=4)
            neck = Polygon(
                [(3.32, 3.88), (4.24, 3.44), (5.16, 3.88), (5.16, 2.52), (4.24, 2.96), (3.32, 2.52)],
                facecolor=TINTS["rust"], edgecolor=PALETTE["rust"], lw=1.15, ls="--", zorder=4,
            )
            ax.add_patch(neck)
            ax.text(4.24, 3.20, "文本", ha="center", va="center", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=6)
            ax.text(4.24, 2.12, "断韵律", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=6)
            draw_box(ax, 5.20, 2.42, 1.88, 1.56, "LLM", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=8.3, zorder=4)
            draw_arrow(ax, (7.12, 3.20), (7.62, 3.20), color=PALETTE["slate"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 7.66, 2.46, 1.48, 1.48, "TTS", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=8.3, zorder=4)
            draw_arrow(ax, (9.18, 3.20), (9.52, 3.20), color=PALETTE["slate"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_wave_segment(ax, 9.56, 10.46, 3.20, 0.32, PALETTE["ochre"], cycles=3.5, lw=1.3, zorder=5)
            ax.text(10.01, 2.48, "S", ha="center", va="center", fontsize=8.0, color=PALETTE["ochre"], fontweight=600, zorder=5)
            ax.text(5.40, 4.34, "串行延迟逐段累加", ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], zorder=5)

        elif idx == 1:
            # B: Continuous Audio Encoder + Trapezoidal Adapter -> LLM -> Text only (3 boxes + 1 funnel)
            for r in range(3):
                for c in range(3):
                    ax.add_patch(Rectangle(
                        (0.32 + c * 0.26, 3.26 + r * 0.28), 0.21, 0.23,
                        facecolor="#8AB4DB" if (r + c) % 2 == 0 else "#3F78AD", edgecolor="#FFFFFF", lw=0.4, zorder=5,
                    ))
            ax.text(0.70, 2.90, "Mel", ha="center", va="center", fontsize=7.8, color=PALETTE["blue"], fontweight=600, zorder=5)
            draw_arrow(ax, (1.16, 3.68), (1.46, 3.68), color=PALETTE["blue"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 1.50, 3.06, 2.46, 1.22, "Whisper /\nAuT (12.5 Hz)", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.65, linespacing=1.28, zorder=4)
            funnel = Polygon(
                [(4.32, 4.18), (5.54, 3.84), (5.54, 3.22), (4.32, 3.16)],
                facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.15, zorder=4,
            )
            ax.add_patch(funnel)
            ax.text(4.93, 3.62, "适配器", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight=600, zorder=5)
            draw_arrow(ax, (4.00, 3.68), (4.28, 3.68), color=PALETTE["teal"], lw=1.3, head_length=3.8, head_width=2.4, zorder=5)
            draw_arrow(ax, (5.58, 3.52), (6.02, 3.44), color=PALETTE["teal"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            # Clean labeled text input arrow (avoids extra box clutter)
            ax.text(3.26, 2.24, "文本指令 T", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], fontweight=600, zorder=5)
            draw_arrow(ax, (4.30, 2.24), (6.02, 2.52), color=PALETTE["slate"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 6.06, 1.94, 2.32, 2.34, "LLM 主干", fc=TINTS["slate"], ec=PALETTE["blue"], lw=1.3, ls="--", fontsize=8.3, zorder=4)
            draw_arrow(ax, (8.42, 3.12), (8.88, 3.12), color=PALETTE["blue"], lw=1.45, head_length=4.2, head_width=2.6, zorder=5)
            draw_box(ax, 8.92, 2.56, 1.54, 1.12, "仅文本 T", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.15, fontsize=8.0, text_color=PALETTE["blue"], zorder=4)

        elif idx == 2:
            # C: Unified Interleaved Single-Stream Strip -> Causal AR -> Vocoder (3 boxes + 1 unified strip)
            draw_box(ax, 0.30, 2.44, 2.08, 1.54, "音频 VQ\n文本 BPE", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=7.9, linespacing=1.35, zorder=4)
            draw_arrow(ax, (2.42, 3.21), (2.78, 3.21), color=PALETTE["ochre"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            ax.text(4.38, 4.18, "单流交错（1:2）", ha="center", va="center", fontsize=7.9, color=PALETTE["ochre"], fontweight=600, zorder=5)
            # Single unified strip container divided into 6 colored segments (not 6 separate boxes!)
            strip_x0, strip_y0, seg_w, strip_h = 2.82, 2.76, 0.51, 0.90
            toks = [("T", TINTS["slate"], PALETTE["slate"]), ("A", TINTS["ochre"], PALETTE["ochre"]),
                    ("A", TINTS["ochre"], PALETTE["ochre"]), ("T", TINTS["slate"], PALETTE["slate"]),
                    ("A", TINTS["ochre"], PALETTE["ochre"]), ("A", TINTS["ochre"], PALETTE["ochre"])]
            for ti, (tl, tfc, tec) in enumerate(toks):
                sx = strip_x0 + ti * seg_w
                ax.add_patch(Rectangle((sx, strip_y0), seg_w, strip_h, facecolor=tfc, edgecolor=PALETTE["ochre"], lw=0.75, zorder=4))
                ax.text(sx + seg_w / 2.0, strip_y0 + strip_h / 2.0, tl, ha="center", va="center",
                        fontsize=8.0, color=tec, fontweight=600, zorder=5)
            ax.add_patch(Rectangle((strip_x0, strip_y0), seg_w * 6, strip_h, facecolor="none", edgecolor=PALETTE["ochre"], lw=1.2, zorder=6))
            draw_arrow(ax, (5.92, 3.21), (6.34, 3.21), color=PALETTE["ochre"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 6.38, 2.16, 2.04, 2.10, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, rounding=0.09, zorder=4)
            ax.text(7.40, 3.92, "因果 AR", ha="center", va="center", fontsize=8.2, color=PALETTE["blue"], fontweight=600, zorder=5)
            for rr in range(4):
                for cc in range(4):
                    ok = cc <= rr
                    ax.add_patch(Rectangle(
                        (6.82 + cc * 0.29, 3.26 - rr * 0.25), 0.24, 0.20,
                        facecolor=PALETTE["blue"] if ok else "#E4E1D9", edgecolor="#FFFFFF", lw=0.4, zorder=5,
                    ))
            draw_arrow(ax, (8.46, 3.21), (8.86, 3.21), color=PALETTE["teal"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 8.90, 2.48, 1.56, 1.46, "声码器", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=8.1, zorder=4)

        elif idx == 3:
            # D: Multi-Stream RQ / Depth Tree (2 outer boxes + 1 horizontal temporal spine bar + vertical Depth towers)
            draw_box(ax, 0.34, 2.38, 1.72, 1.66, "Mimi\n8-RVQ", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.15, fontsize=8.1, zorder=4)
            draw_arrow(ax, (2.10, 3.22), (2.54, 3.22), color=PALETTE["plum"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            q_cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"]]
            ax.text(5.40, 4.38, "Depth 步内逐层解码", ha="center", va="center", fontsize=8.0, color=PALETTE["plum"], fontweight=600, zorder=5)
            # Single clean horizontal Temporal Spine strip (replaces 3 separate h_i boxes)
            draw_box(ax, 2.60, 1.80, 5.62, 0.68, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.08, zorder=4)
            for step_i in range(3):
                cx = 3.46 + step_i * 1.94
                ax.text(cx, 2.14, f"$h_{step_i+1}$", ha="center", va="center", fontsize=8.3, color=PALETTE["blue"], fontweight=600, zorder=5)
                if step_i < 2:
                    draw_arrow(ax, (cx + 0.42, 2.14), (cx + 1.50, 2.14), color=PALETTE["blue"], lw=1.2, head_length=3.6, head_width=2.2, zorder=5)
                bx = 2.74 + step_i * 1.94
                for qi in range(4):
                    qx = bx + qi * 0.34
                    qy = 2.86 + qi * 0.28
                    ax.add_patch(Rectangle((qx, qy), 0.30, 0.24, facecolor=q_cols[qi], edgecolor="#222222", lw=0.55, zorder=5))
                draw_arrow(ax, (bx + 0.15, 2.50), (bx + 0.15, 2.84), color=PALETTE["plum"], lw=1.25, head_length=3.6, head_width=2.3, zorder=6)
            draw_arrow(ax, (8.26, 3.16), (8.68, 3.16), color=PALETTE["teal"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 8.72, 2.38, 1.74, 1.66, "因果直解", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.15, fontsize=8.1, zorder=4)

        elif idx == 4:
            # E: Decoupled Thinker-Talker Dual Brain (4 boxes + 1 dashed text out; ZERO topology conflict!)
            # Unified multimodal frontend sends features to Thinker AND direct bypass Z_mm to Talker (Eq. 6-14)
            draw_box(ax, 0.28, 2.66, 2.14, 1.56, "多模态前端\nAuT·ViT·T", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.1, fontsize=7.65, linespacing=1.32, zorder=4)
            draw_arrow(ax, (2.46, 3.44), (2.82, 3.44), color=PALETTE["blue"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 2.86, 2.66, 1.72, 1.56, "Thinker\n推理主干", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=8.0, linespacing=1.28, zorder=4)
            # Upper branch: zero-voice-tax text output w_i
            draw_arrow(ax, (4.62, 3.92), (5.86, 4.02), color=PALETTE["blue"], lw=1.4, ls="--", head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 5.90, 3.66, 4.54, 0.72, "文本输出 $w_i$（零语音税）", fc="#FFFFFF", ec=PALETTE["blue"], lw=1.1, ls="--", fontsize=7.9, text_color=PALETTE["blue"], zorder=4)
            # Bridge from Thinker to Talker: semantic text/hidden state (w_i / h_i)
            draw_arrow(ax, (4.62, 2.98), (5.78, 2.60), color=PALETTE["teal"], lw=1.55, head_length=4.2, head_width=2.6, zorder=5)
            ax.text(5.26, 3.12, "$w_i / h_i$", ha="center", va="center", fontsize=7.9, color=PALETTE["teal"], fontweight=600, zorder=6)
            # Direct frontend multimodal acoustic bypass Z_mm -> Talker (clean bottom rail, zero crossings!)
            ax.plot([1.35, 1.35, 5.44], [2.62, 1.94, 1.94], color=PALETTE["ochre"], lw=1.35, ls="--", zorder=4)
            draw_arrow(ax, (5.44, 1.94), (5.78, 2.08), color=PALETTE["ochre"], lw=1.35, ls="--", head_length=4.0, head_width=2.5, zorder=5)
            ax.text(3.48, 2.16, "前端直连特征 $Z_{\\mathrm{mm}}$", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], fontweight=600, zorder=6)
            draw_box(ax, 5.82, 1.82, 2.00, 1.22, "Talker", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=8.2, zorder=4)
            draw_arrow(ax, (7.86, 2.43), (8.32, 2.43), color=PALETTE["rust"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 8.36, 1.82, 2.08, 1.22, "Code2Wav", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=8.0, zorder=4)

        else:
            # F: Continuous / Diffusion Latent Flow Field (2 boxes + 2 ellipses)
            draw_box(ax, 0.34, 2.40, 1.88, 1.62, "连续 VAE", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, fontsize=8.1, zorder=4)
            draw_arrow(ax, (2.26, 3.21), (2.70, 3.21), color=PALETTE["rust"], lw=1.35, head_length=4.0, head_width=2.5, zorder=5)
            ax.add_patch(Ellipse((3.52, 3.21), 1.48, 1.84, facecolor=TINTS["slate"], edgecolor=PALETTE["slate"], lw=1.1, ls="--", zorder=3))
            rng_f = np.random.default_rng(42)
            ax.scatter(3.52 + rng_f.normal(0, 0.24, 12), 3.21 + rng_f.normal(0, 0.34, 12), color=PALETTE["slate"], s=14, alpha=0.55, zorder=4)
            ax.text(3.52, 1.98, "$z_0$", ha="center", va="center", fontsize=8.0, color=PALETTE["slate"], zorder=5)
            for fy in (3.78, 3.21, 2.64):
                draw_arrow(ax, (4.34, fy), (6.36, fy), color=PALETTE["rust"], lw=1.6, head_length=4.4, head_width=2.7, zorder=5)
            ax.text(5.35, 4.30, "并行去噪 / 流匹配", ha="center", va="center", fontsize=7.9, color=PALETTE["rust"], fontweight=600, zorder=5)
            ax.add_patch(Ellipse((7.20, 3.21), 1.48, 1.84, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=1.2, zorder=3))
            ax.text(7.20, 3.21, "$z_1$", ha="center", va="center", fontsize=8.4, color=PALETTE["teal"], fontweight=600, zorder=5)
            ax.text(7.20, 1.98, "无量化", ha="center", va="center", fontsize=7.9, color=PALETTE["teal"], zorder=5)
            draw_arrow(ax, (8.00, 3.21), (8.48, 3.21), color=PALETTE["teal"], lw=1.4, head_length=4.0, head_width=2.5, zorder=5)
            draw_box(ax, 8.52, 2.40, 1.94, 1.62, "解码波形", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=8.1, zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig94_concept_six_paradigms_io.png")


# ---------------------------------------------------------------------------
# Chapter 2 Concept Diagrams: fig95 .. fig97
# ---------------------------------------------------------------------------

def make_fig95_concept_waveform_to_llm_chain() -> Path:
    fig, ax = setup_canvas(
        (13.8, 5.25),
        (0, 13.8),
        (0, 5.25),
        "从原始波形到 LLM token 流的张量形状与速率压缩链（10 s · 16 kHz 语音）",
    )

    stages = [
        (
            0.22,
            "16 kHz 采样",
            "① 原始波形 PCM",
            "(B, 160000)",
            "16,000 样本/s\nint16 (16-bit)\n256 kbps",
            TINTS["slate"],
            PALETTE["slate"],
        ),
        (
            2.51,
            "100 Hz (160×)",
            "② 短时傅里叶 STFT",
            "(B, 201, 1000)",
            "10 ms 帧移 · 25 ms 窗\n保留复数幅度与相位",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            4.80,
            "100 Hz (丢相位)",
            "③ Log-Mel 滤频",
            "(B, 80, 1000)",
            "对数能量梅尔谱\n相位信息已丢弃",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            7.09,
            "50 Hz (320×)",
            "④ 音频编码器",
            "$(B, 500, d_a)$",
            "20 ms 步长潜帧\nWhisper / w2v-BERT",
            TINTS["teal"],
            PALETTE["teal"],
        ),
        (
            9.38,
            "12.5 Hz (1,280×)",
            "⑤ 跨模态投影",
            "$(B, 125, d_{\\mathrm{llm}})$",
            "80 ms 帧 · 4× 降采\n对齐 LLM 嵌入维",
            TINTS["ochre"],
            PALETTE["ochre"],
        ),
        (
            11.67,
            "多模态交错流",
            "⑥ LLM 序列流",
            "$(B, L+125, d)$",
            "与 BPE 文本交错\n总压缩 1,280×",
            TINTS["rust"],
            PALETTE["rust"],
        ),
    ]

    card_w = 1.90
    for idx, (sx, pill, title, shape, desc, fc, ec) in enumerate(stages):
        draw_box(
            ax, sx + 0.05, 4.62, card_w - 0.10, 0.36, pill,
            fc=fc, ec=ec, lw=0.95, fontsize=7.5, text_color=ec, rounding=0.07, zorder=3,
        )
        draw_header_card(
            ax, sx, 0.90, card_w, 3.56, title,
            ec=ec, fc=fc, header_h=0.46, title_fs=7.8, rounding=0.10, lw=1.3, zorder=2,
        )
        draw_box(
            ax, sx + 0.08, 3.30, card_w - 0.16, 0.52, shape,
            fc="#FFFFFF", ec=ec, lw=0.95, fontsize=7.6, text_color=ec, fontweight=600, rounding=0.06, zorder=4,
        )

        vx, vy, vw, vh = sx + 0.08, 2.20, card_w - 0.16, 0.96
        draw_box(ax, vx, vy, vw, vh, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.8, rounding=0.06, zorder=3)
        if idx == 0:
            draw_wave_segment(ax, vx + 0.08, vx + vw - 0.08, vy + 0.48, 0.30, ec, cycles=7.0, lw=1.1, zorder=5)
        elif idx == 1:
            cols_g = ["#D7E7F5", "#9EC1E2", "#4B83B8", "#1F5A92"]
            c_step = (vw - 0.18) / 8.0
            c_w = c_step * 0.86
            for r in range(4):
                for c in range(8):
                    val = (r + c * 2) % 4
                    ax.add_patch(Rectangle(
                        (vx + 0.09 + c * c_step, vy + 0.14 + r * 0.175), c_w, 0.145,
                        facecolor=cols_g[val], edgecolor="#FFFFFF", lw=0.4, zorder=5,
                    ))
        elif idx == 2:
            mel_h = [0.11, 0.14, 0.18, 0.23]
            c_step = (vw - 0.18) / 8.0
            c_w = c_step * 0.86
            cur_y = vy + 0.13
            for r, mh in enumerate(mel_h):
                for c in range(8):
                    shade = "#8AB4DB" if (r + c) % 3 == 0 else ("#3F78AD" if (r + c) % 3 == 1 else "#D4E5F4")
                    ax.add_patch(Rectangle((vx + 0.09 + c * c_step, cur_y), c_w, mh - 0.02, facecolor=shade, edgecolor="#FFFFFF", lw=0.35, zorder=5))
                cur_y += mh
        elif idx == 3:
            ax.text(vx + vw / 2.0, vy + 0.76, "50 Hz 潜帧", ha="center", va="center", fontsize=7.5, color=ec, zorder=5)
            draw_frame_strip(ax, vx + 0.09, vy + 0.16, vw - 0.18, 0.38, 8, "#BCE2D9", ec, gap=0.02, zorder=5)
        elif idx == 4:
            ax.text(vx + vw / 2.0, vy + 0.76, "4× 合并帧", ha="center", va="center", fontsize=7.5, color=ec, zorder=5)
            draw_frame_strip(ax, vx + 0.09, vy + 0.16, vw - 0.18, 0.38, 4, "#F5DCAA", ec, gap=0.05, zorder=5)
        else:
            toks = [("T", TINTS["slate"], PALETTE["slate"]), ("A", TINTS["rust"], PALETTE["rust"]),
                    ("A", TINTS["rust"], PALETTE["rust"]), ("T", TINTS["slate"], PALETTE["slate"]),
                    ("T", TINTS["slate"], PALETTE["slate"])]
            tw = (vw - 0.18 - 4 * 0.035) / 5.0
            for ti, (tlbl, tfc, tec) in enumerate(toks):
                tx = vx + 0.09 + ti * (tw + 0.035)
                ax.add_patch(Rectangle((tx, vy + 0.16), tw, 0.42, facecolor=tfc, edgecolor=tec, lw=0.8, zorder=5))
                ax.text(tx + tw / 2.0, vy + 0.37, tlbl, ha="center", va="center", fontsize=7.6, color=tec, fontweight=600, zorder=6)
            ax.text(vx + vw / 2.0, vy + 0.76, "文本-音频交错", ha="center", va="center", fontsize=7.5, color=ec, zorder=5)

        ax.text(sx + card_w / 2.0, 1.54, desc, ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.42, zorder=4)

        if idx < len(stages) - 1:
            draw_arrow(
                ax, (sx + card_w + 0.04, 2.68), (stages[idx + 1][0] - 0.04, 2.68),
                color=PALETTE["slate"], lw=1.55, head_length=4.8, head_width=3.0, zorder=5,
            )

    draw_box(
        ax, 0.22, 0.14, 13.34, 0.56,
        "核心收益：10 s 语音从 160,000 → 1,000 → 500 → 125 步（总压缩 1,280×），自注意力开销降 1.64 × 10⁶ 倍",
        fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.05, fontsize=8.3, text_color=PALETTE["teal"], rounding=0.08, zorder=3,
    )

    return save_concept_png(fig, FIG_DIR / "fig95_concept_waveform_to_llm_chain.png")


def make_fig96_concept_ssl_masking_hubert_beats() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.30),
        (0, 13.6),
        (0, 5.30),
        "三类音频自监督预训练 (SSL) 范式机理对比：HuBERT / WavLM · BEST-RQ · Audio-MAE / BEATs",
    )

    # Panel 1: HuBERT / WavLM
    draw_header_card(
        ax, 0.20, 0.22, 4.20, 4.82,
        "① (a) HuBERT / WavLM：潜空间掩码",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.46, title_fs=8.3, rounding=0.11, zorder=2,
    )
    draw_box(ax, 0.40, 3.66, 3.80, 0.72, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, rounding=0.07, zorder=3)
    draw_wave_segment(ax, 0.52, 1.38, 4.02, 0.20, PALETTE["blue"], cycles=4.5, lw=1.1, zorder=5)
    ax.text(2.80, 4.02, "16 kHz 波形 (+WavLM 混叠)\n7-CNN → (B, 500, D) @ 50 Hz",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    for k in range(6):
        is_m = k in (2, 3)
        draw_box(
            ax, 0.44 + k * 0.625, 2.74, 0.54, 0.52,
            "[M]" if is_m else f"$z_{k+1}$",
            fc=PALETTE["rust"] if is_m else TINTS["teal"],
            ec=PALETTE["rust"] if is_m else PALETTE["teal"],
            lw=0.95,
            fontsize=7.7,
            text_color="#FFFFFF" if is_m else PALETTE["ink"],
            rounding=0.05,
            zorder=5,
        )
    draw_arrow(ax, (2.30, 3.63), (2.30, 3.30), color=PALETTE["blue"], lw=1.3, zorder=6)
    draw_arrow(ax, (2.30, 2.70), (2.30, 2.36), color=PALETTE["blue"], lw=1.3, zorder=6)

    draw_box(
        ax, 0.40, 1.44, 3.80, 0.88,
        "双向 Transformer → 掩码位预测\n离线 k-means 簇标签 (交叉熵 $\\mathcal{L}_{\\mathrm{CE}}$)",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.95, fontsize=7.7, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 0.40, 0.40, 3.80, 0.84,
        "优势：中深层音素纯度极高\nMimi / SpeechTokenizer 蒸馏教师",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.6, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    # Panel 2: BEST-RQ (with visual frozen R * x -> nearest dot in frozen C icon!)
    draw_header_card(
        ax, 4.70, 0.22, 4.20, 4.82,
        "② (b) BEST-RQ：冻结随机投影量化",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.46, title_fs=8.3, rounding=0.11, zorder=2,
    )
    draw_box(ax, 4.90, 3.66, 3.80, 0.72, "", fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, rounding=0.07, zorder=3)
    draw_frame_strip(ax, 5.04, 3.80, 0.96, 0.44, 6, "#BCE2D9", PALETTE["teal"], gap=0.02, zorder=5)
    ax.text(7.34, 4.02, "Log-Mel (B, 1000, 80)\n左路掩码 · 右路冻结取目标",
            ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    draw_box(
        ax, 4.90, 2.26, 1.66, 1.08,
        "掩码 Conformer\n(B, 250, D)\n预测索引 $\\hat{c}_t$",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.0, fontsize=7.6, rounding=0.07, zorder=4,
    )
    # Visual frozen random projection matrix R + nearest codebook dot C
    draw_box(ax, 6.96, 2.26, 1.74, 1.08, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.05, rounding=0.07, zorder=4)
    ax.text(7.83, 3.14, "冻结 R×x → 码本 C", ha="center", va="center", fontsize=7.5, color=PALETTE["ochre"], fontweight="semibold", zorder=5)
    # Mini 3x3 matrix grid for R on left + nearest-neighbor scatter for C on right
    for mr in range(3):
        for mc in range(3):
            ax.add_patch(Rectangle((7.10 + mc * 0.16, 2.40 + mr * 0.16), 0.13, 0.13,
                                   facecolor="#E9C788" if (mr + mc) % 2 == 0 else "#FFFFFF", edgecolor=PALETTE["ochre"], lw=0.45, zorder=5))
    draw_arrow(ax, (7.64, 2.62), (7.94, 2.62), color=PALETTE["ochre"], lw=1.0, head_length=3.2, head_width=2.0, zorder=5)
    pts_c = [(8.06, 2.46), (8.42, 2.48), (8.16, 2.82), (8.50, 2.80)]
    for pi, (px, py) in enumerate(pts_c):
        ax.scatter([px], [py], color=PALETTE["rust"] if pi == 2 else PALETTE["slate"], s=24 if pi == 2 else 14, zorder=6)
    ax.add_patch(Circle((8.16, 2.82), 0.11, fill=False, edgecolor=PALETTE["rust"], lw=0.9, zorder=6))

    draw_arrow(ax, (5.73, 3.63), (5.73, 3.38), color=PALETTE["teal"], lw=1.25, zorder=5)
    draw_arrow(ax, (7.83, 3.63), (7.83, 3.38), color=PALETTE["ochre"], lw=1.25, zorder=5)
    draw_arrow(ax, (6.92, 2.80), (6.60, 2.80), color=PALETTE["rust"], lw=1.4, head_length=4.4, head_width=2.8, zorder=6)
    ax.text(6.76, 3.06, "$\\mathcal{L}_{\\mathrm{CE}}$", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=6)

    draw_box(
        ax, 4.90, 1.38, 3.80, 0.72,
        "零码本坍塌 · 无需离线迭代 k-means\n轻松扩至千万小时多语 (USM / NEST)",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.6, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 4.90, 0.40, 3.80, 0.82,
        "优势：工程极简，无目标漂移\n适合超大规模多语编码器预训练",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.6, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    # Panel 3: Audio-MAE / BEATs (2D Spectrogram Patch SSL)
    draw_header_card(
        ax, 9.20, 0.22, 4.20, 4.82,
        "③ (c) Audio-MAE / BEATs：2D 谱块",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.46, title_fs=8.3, rounding=0.11, zorder=2,
    )
    draw_box(ax, 9.40, 2.66, 3.80, 1.72, "", fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, rounding=0.07, zorder=3)
    ax.add_patch(Rectangle((9.58, 4.10), 0.20, 0.16, facecolor=PALETTE["ochre"], edgecolor="#8F651A", lw=0.6, zorder=5))
    ax.text(9.84, 4.18, "可见 25%", ha="left", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)
    ax.add_patch(Rectangle((11.18, 4.10), 0.20, 0.16, facecolor="#E2DDD2", edgecolor=PALETTE["slate"], lw=0.6, zorder=5))
    ax.text(11.44, 4.18, "掩码 75%", ha="left", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    gx0, gy0 = 9.76, 2.94
    pw, ph = 0.52, 0.26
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
    ax.text(9.58, 3.44, "$f$", ha="center", va="center", fontsize=7.8, color=PALETTE["muted"], zorder=5)
    ax.text(11.30, 2.78, "16×16 Mel 块 $\\to (B, N_p, D)$", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], zorder=5)

    draw_arrow(ax, (11.30, 2.63), (11.30, 2.38), color=PALETTE["ochre"], lw=1.3, zorder=6)
    draw_box(
        ax, 9.40, 1.40, 3.80, 0.94,
        "• Audio-MAE：仅编码可见块，解码重建\n• BEATs：含 [MASK] 全序预测离散标签",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=0.95, fontsize=7.5, ha="left", pad_x=0.10, linespacing=1.48, rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.40, 0.40, 3.80, 0.84,
        "优势：保音乐与环境声 (AudioSet)\n与 Whisper 双塔互补 (SALMONN)",
        fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85, fontsize=7.6, text_color=PALETTE["muted"], rounding=0.07, zorder=4,
    )

    return save_concept_png(fig, FIG_DIR / "fig96_concept_ssl_masking_hubert_beats.png")


def make_fig97_concept_five_adapters() -> Path:
    fig, ax = setup_canvas(
        (13.8, 5.85),
        (0, 13.8),
        (0, 5.85),
        "五类连续音频编码器到 LLM 的跨模态适配器拓扑对比（同锚点压缩追踪）",
    )

    # Shared concrete anchor ribbon at top (PedRev-10 recommendation!)
    draw_box(
        ax, 0.20, 5.26, 13.40, 0.44,
        "锚点输入：10 s 语音（25 字）→ 编码器输出 $(B, 500, d_a)$ @ 50 Hz",
        fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.05, fontsize=8.3, text_color=PALETTE["ink"], fontweight=600, rounding=0.07, zorder=3,
    )

    cols = [
        (
            0.20,
            "① 帧拼接 MLP",
            "Frame-Stack",
            "相邻 $r=4$ 帧拼接\n$(B,500,d_a) \\to (B,125,d)$\n125 token (12.5 Hz)",
            "图示为四帧拼接\nSLAM-ASR 采用五帧",
            TINTS["blue"],
            PALETTE["blue"],
        ),
        (
            2.94,
            "② 步长卷积/池化",
            "Strided Conv",
            "Conv1D / Pool ($s=4$)\n$(B,500,d_a) \\to (B,125,d)$\n125 token (12.5 Hz)",
            "Qwen2-Audio (Pool) /\n因果 Conv1D · 定速率 · 平移平滑\n(注：Qwen3-Omni AuT\n入口原生 12.5 Hz)",
            TINTS["teal"],
            PALETTE["teal"],
        ),
        (
            5.68,
            "③ 窗口 Q-Former",
            "Window Q-Former",
            "$N_q=1$ 单窗查询注意\n$(B,500,d_a) \\to (B,30,d)$\n~30 token (~3 Hz)",
            "SALMONN\n极低 token · 弱对齐",
            TINTS["ochre"],
            PALETTE["ochre"],
        ),
        (
            8.42,
            "④ C-Former (CIF)",
            "自适应变长",
            "积分 $\\sum\\alpha_t \\geq 1$ 触发\n$(B,500,d_a) \\to (B,\\sim 25,d)$\n~25 token (贴近字数)",
            "X-LLM\n跳静音 · 随语速变",
            TINTS["plum"],
            PALETTE["plum"],
        ),
        (
            11.16,
            "⑤ 门控交叉注意",
            "XATTN-Dense",
            "$h \\leftarrow h + \\tanh(\\gamma)\\,\\mathrm{XAttn}$\n自注意新增：0 token\n$O(L_{\\mathrm{txt}} \\cdot 500)$",
            "Audio Flamingo 1 / 2\n免长音频二次膨胀",
            TINTS["rust"],
            PALETTE["rust"],
        ),
    ]

    col_w = 2.46
    for idx, (x, t_zh, t_en, body, foot, fc, ec) in enumerate(cols):
        draw_header_card(
            ax, x, 0.20, col_w, 4.92,
            f"{t_zh}\n({t_en})",
            ec=ec, fc=fc, header_h=0.60, title_fs=8.0, rounding=0.11, lw=1.35, zorder=2,
        )

        # Visual topology micro-diagram box (ALL micro-labels >= 7.5 pt!)
        vx, vy, vw, vh = x + 0.12, 3.16, col_w - 0.24, 1.24
        draw_box(ax, vx, vy, vw, vh, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, rounding=0.07, zorder=3)
        if idx == 0:
            draw_frame_strip(ax, vx + 0.12, vy + 0.84, vw - 0.24, 0.24, 8, TINTS["blue"], ec, gap=0.025, zorder=5)
            for bx0 in (vx + 0.12, vx + 1.14):
                ax.plot([bx0, bx0 + 0.94], [vy + 0.74, vy + 0.74], color=ec, lw=1.1, zorder=5)
                draw_arrow(ax, (bx0 + 0.47, vy + 0.74), (bx0 + 0.47, vy + 0.48), color=ec, lw=1.1, head_length=4.0, head_width=2.5, zorder=5)
                draw_box(ax, bx0 + 0.11, vy + 0.12, 0.72, 0.32, "$r \\cdot d_a$", fc="#C7DCF0", ec=ec, lw=0.85, fontsize=7.6, rounding=0.04, zorder=5)
        elif idx == 1:
            draw_frame_strip(ax, vx + 0.12, vy + 0.88, vw - 0.24, 0.22, 8, TINTS["teal"], ec, gap=0.025, zorder=5)
            for kx in (vx + 0.42, vx + 1.11, vx + 1.80):
                tri = Polygon([(kx - 0.22, vy + 0.85), (kx + 0.22, vy + 0.85), (kx, vy + 0.58)],
                              facecolor="#BCE2D9", edgecolor=ec, lw=0.85, alpha=0.85, zorder=5)
                ax.add_patch(tri)
                ax.add_patch(Rectangle((kx - 0.17, vy + 0.34), 0.34, 0.22, facecolor=ec, edgecolor="#111111", lw=0.5, alpha=0.85, zorder=5))
            ax.text(vx + vw / 2.0, vy + 0.08, "步长 s 卷积核", ha="center", va="bottom", fontsize=7.5, color=ec, zorder=6)
        elif idx == 2:
            draw_box(ax, vx + 0.12, vy + 0.84, vw - 0.24, 0.28, "窗口帧 $W=17$", fc=TINTS["ochre"], ec=ec, lw=0.85, fontsize=7.5, rounding=0.04, zorder=5)
            qx = vx + 0.50
            draw_box(ax, qx, vy + 0.14, 1.22, 0.30, "$Q_1$ ($N_q=1$)", fc=ec, ec=ec, lw=0.7, fontsize=7.6, text_color="#FFFFFF", rounding=0.04, zorder=5)
            for ax_t in (vx + 0.34, vx + 0.85, vx + 1.37, vx + 1.88):
                ax.plot([qx + 0.61, ax_t], [vy + 0.46, vy + 0.82], color=ec, lw=0.85, alpha=0.75, zorder=4)
        elif idx == 3:
            heights = [0.09, 0.36, 0.44, 0.08, 0.07, 0.40, 0.46, 0.11]
            bw = 0.19
            for bi, bh in enumerate(heights):
                bx = vx + 0.14 + bi * 0.245
                active = bh > 0.2
                ax.add_patch(Rectangle((bx, vy + 0.14), bw, bh, facecolor=ec if active else "#DDD8CE",
                                       edgecolor=ec if active else "#ACA69A", lw=0.6, alpha=0.85, zorder=5))
            ax.plot([vx + 0.10, vx + vw - 0.10], [vy + 0.68, vy + 0.68], color=PALETTE["rust"], lw=1.0, ls="--", zorder=6)
            ax.text(vx + vw - 0.12, vy + 0.78, "$\\sum\\alpha_t \\geq 1$", ha="right", va="bottom", fontsize=7.5, color=PALETTE["rust"], zorder=6)
            ax.text(vx + 0.12, vy + 0.78, "跳静音", ha="left", va="bottom", fontsize=7.5, color=PALETTE["muted"], zorder=6)
        else:
            draw_box(ax, vx + 0.08, vy + 0.18, 0.50, 0.86, "音频\n$Z_a$", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=5)
            for li in range(3):
                ly = vy + 0.14 + li * 0.33
                draw_box(ax, vx + 1.32, ly, 0.80, 0.26, f"LLM-{li+1}", fc=TINTS["slate"], ec=PALETTE["slate"], lw=0.75, fontsize=7.5, rounding=0.04, zorder=5)
            draw_arrow(ax, (vx + 0.62, vy + 0.56), (vx + 1.28, vy + 0.56), color=ec, lw=1.35, head_length=4.2, head_width=2.6, zorder=6)
            draw_box(ax, vx + 0.66, vy + 0.76, 0.56, 0.30, "$\\tanh\\gamma$", fc=TINTS["rust"], ec=ec, lw=0.75, fontsize=7.5, text_color=ec, rounding=0.04, zorder=6)

        # Concrete 3-line tensor transform card
        draw_box(
            ax, x + 0.12, 1.48, col_w - 0.24, 1.54, body,
            fc="#FFFFFF", ec=ec, lw=0.9, fontsize=7.6, linespacing=1.46, rounding=0.07, zorder=4,
        )
        # Concise model footer (extra width & height for 4-line note in Col ②)
        draw_box(
            ax, x + 0.08, 0.28, col_w - 0.16, 1.08, foot,
            fc=PALETTE["bg"], ec=ec, lw=0.85, fontsize=7.45, text_color=PALETTE["ink"], linespacing=1.34, rounding=0.06, zorder=4,
        )

    return save_concept_png(fig, FIG_DIR / "fig97_concept_five_adapters.png")


# ---------------------------------------------------------------------------
# Chapter 3 Concept Diagrams: fig98 .. fig100
# ---------------------------------------------------------------------------

def make_fig98_concept_vq_ste_gradient() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.80),
        (0, 13.6),
        (0, 5.80),
        "VQ-VAE 前向不可微断点、反向直通估计 (STE) 与旋转技巧梯度流",
    )

    # TOP LANE: Concrete STE formula + 2D numeric trace
    draw_box(
        ax, 0.36, 4.96, 12.88, 0.58,
        "⑤ STE 直通复制：$z_q^{\\mathrm{STE}} = z_e + \\mathrm{sg}[z_q - z_e]$  |  算例：$z_e=[2.3, 1.8] \\to z_q=[2.0, 2.0]$（前向取值 $z_q$，反向梯度 $\\times 1$ 直传 $z_e$）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=7.9, text_color=PALETTE["rust"], rounding=0.08, zorder=6,
    )

    # MIDDLE FORWARD PIPELINE LANE with concrete (B, T, D) shapes
    draw_box(
        ax, 0.24, 2.86, 1.92, 1.08,
        "① 编码器\nEncoder\n$x \\to z_e$",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.35, fontsize=8.1, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 2.94, 2.86, 2.74, 1.08,
        "② 最近邻 argmin\n$k^* = \\mathrm{argmin}_k \\|z_e - e_k\\|_2^2$\n（导数处处为 0！）",
        fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.35, ls="--", fontsize=7.8, text_color=PALETTE["rust"], rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 6.46, 2.86, 1.96, 1.08,
        "③ 量化向量\n$z_q = e_{k^*}$\n(B, T, D)",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35, fontsize=8.0, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 9.20, 2.86, 1.84, 1.08,
        "④ 解码器\nDecoder\n$z_q \\to \\hat{x}$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35, fontsize=8.1, rounding=0.09, zorder=4,
    )
    draw_box(
        ax, 11.74, 2.86, 1.62, 1.08,
        "重建损失\n$\\mathcal{L}_{\\mathrm{rec}}(x, \\hat{x})$",
        fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.35, fontsize=8.1, rounding=0.09, zorder=4,
    )

    for x0, x1, lbl in [
        (2.19, 2.91, "(B,T,D)"),
        (5.71, 6.43, "$k^*$"),
        (8.45, 9.17, "$z_q$"),
        (11.07, 11.71, "$\\hat{x}$"),
    ]:
        draw_arrow(ax, (x0, 3.40), (x1, 3.40), color=PALETTE["ink"], lw=1.55, zorder=5)
        ax.text((x0 + x1) / 2.0, 3.64, lbl, ha="center", va="center", fontsize=7.7, color=PALETTE["ink"], zorder=6)

    # Red dashed curved STE bypass arrow (from ③ top-left over ② to ①)
    draw_arrow(
        ax, (7.14, 3.98), (1.20, 3.98),
        color=PALETTE["rust"], lw=2.1, ls="--", rad=0.14, head_length=6.4, head_width=3.8, zorder=5,
    )
    ax.plot([4.32, 4.32], [4.46, 4.93], color=PALETTE["rust"], lw=1.0, ls=":", zorder=4)
    draw_box(
        ax, 3.66, 4.02, 1.32, 0.34, "$\\nabla = 0$ 阻断",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.85, fontsize=7.6, text_color=PALETTE["rust"], rounding=0.05, zorder=6,
    )

    # Upper-right backward gradient lane (Loss -> ③ top-right: 100% planar, ZERO crossing with Card pointers!)
    ax.plot([12.55, 12.55, 7.78], [3.97, 4.44, 4.44], color=PALETTE["rust"], lw=1.8, ls="--", zorder=5)
    draw_arrow(ax, (7.78, 4.44), (7.78, 3.98), color=PALETTE["rust"], lw=1.8, ls="--", head_length=5.4, head_width=3.3, zorder=5)
    ax.text(10.22, 4.66, "反向梯度 $\\partial \\mathcal{L} / \\partial z_q$", ha="center", va="center", fontsize=8.0, color=PALETTE["rust"], zorder=6)

    # BOTTOM LANE: Three crisp mechanism cards (<= 3 lines/card, >= 7.6 pt, mini rotation diagram in Card 2!)
    draw_header_card(
        ax, 0.24, 0.20, 4.18, 1.78,
        "1. 码本与承诺损失（或 EMA 重启）",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.42, title_fs=8.0, rounding=0.09, zorder=2,
    )
    ax.text(
        0.40, 0.86,
        "• 码本损失：$\\|\\mathrm{sg}[z_e] - e_k\\|_2^2$（拉码本）\n"
        "• 承诺损失：$\\beta\\|z_e - \\mathrm{sg}[e_k]\\|_2^2$（防漂移）\n"
        "• 死码重启：低频码字重置为活跃样本",
        ha="left", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.45, zorder=4,
    )

    draw_header_card(
        ax, 4.71, 0.20, 4.18, 1.78,
        "2. 旋转技巧（Rotation Trick, ICLR 25）",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.42, title_fs=8.0, rounding=0.09, zorder=2,
    )
    # Mini 2D rotation vector inset on left of Card 2!
    draw_box(ax, 4.84, 0.34, 1.12, 1.06, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.8, rounding=0.06, zorder=3)
    draw_arrow(ax, (5.00, 0.46), (5.84, 0.72), color=PALETTE["slate"], lw=1.3, head_length=3.6, head_width=2.2, zorder=5)
    draw_arrow(ax, (5.00, 0.46), (5.58, 1.24), color=PALETTE["blue"], lw=1.4, head_length=3.8, head_width=2.4, zorder=5)
    draw_arrow(ax, (5.64, 0.72), (5.48, 1.04), color=PALETTE["rust"], lw=1.1, rad=0.28, head_length=3.0, head_width=2.0, zorder=6)
    ax.text(5.76, 1.16, "$R,\\lambda$", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight=600, zorder=6)
    ax.text(
        6.08, 0.86,
        "保留 $z_e$ 与 $z_q$ 夹角及模长\n"
        "正交旋转 $R$ + 缩放 $\\lambda=\\|z_q\\|/\\|z_e\\|$\n"
        "$\\partial \\mathcal{L}/\\partial z_e = \\lambda R^{\\top} (\\partial \\mathcal{L}/\\partial z_q)$",
        ha="left", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.45, zorder=4,
    )

    draw_header_card(
        ax, 9.18, 0.20, 4.18, 1.78,
        "3. SimVQ 与隐式无查表 (FSQ / BSQ)",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.42, title_fs=8.0, rounding=0.09, zorder=2,
    )
    ax.text(
        9.34, 0.86,
        "• SimVQ：$C_{\\mathrm{eff}} = C\\cdot W$ 一步耦合全码本\n"
        "• FSQ / BSQ：有界标量直接取整 + STE\n"
        "• 取消显式查表，结构性杜绝死码",
        ha="left", va="center", fontsize=7.6, color=PALETTE["ink"], linespacing=1.45, zorder=4,
    )

    # All 3 clean dotted linkages down to the 3 mechanism cards (ZERO crossings!)
    draw_arrow(ax, (3.85, 2.82), (2.33, 2.02), color=PALETTE["ochre"], lw=1.25, ls=":", head_length=4.6, head_width=2.8, zorder=5)
    draw_arrow(ax, (7.12, 2.82), (6.80, 2.02), color=PALETTE["blue"], lw=1.25, ls=":", head_length=4.6, head_width=2.8, zorder=5)
    draw_arrow(ax, (7.86, 2.82), (10.65, 2.02), color=PALETTE["teal"], lw=1.25, ls=":", head_length=4.6, head_width=2.8, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig98_concept_vq_ste_gradient.png")


def make_fig99_concept_split_rvq_mimi() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.60),
        (0, 13.6),
        (0, 5.60),
        "串联 RVQ 梯度冲突 vs. Mimi 并行 Split-RVQ 语义-声学解耦架构",
    )

    # Top strip: Standard sequential RVQ (conflict!) with fixed r_1 = z_s - q_0 + energy bar
    draw_box(ax, 0.20, 3.84, 13.20, 1.50, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.2, ls="--", rounding=0.11, zorder=2)
    ax.text(
        0.42, 5.10,
        r"(a) 串联 RVQ 冲突（SpeechTokenizer）：CB0 兼任语义蒸馏，迫使首级残差 $r_1 = z_s - q_0$ 暴涨",
        ha="left", va="center", fontsize=8.3, color=PALETTE["rust"], fontweight=600, zorder=4,
    )
    draw_box(ax, 0.40, 4.00, 1.54, 0.80, "编码隐态\n$z_s$", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.9, zorder=4)
    draw_box(ax, 2.38, 4.00, 2.24, 0.80, "CB0（语义蒸馏）\nHuBERT 特征对齐 $\\to q_0$", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.05, fontsize=7.65, zorder=4)
    # Big residual box with mini visual red energy bar showing r_1 explosion!
    draw_box(ax, 5.06, 4.00, 2.74, 0.80, "", fc="#FFFFFF", ec=PALETTE["rust"], lw=1.05, rounding=0.07, zorder=4)
    ax.add_patch(Rectangle((5.20, 4.10), 0.16, 0.22, facecolor=TINTS["teal"], edgecolor=PALETTE["teal"], lw=0.6, zorder=5))
    ax.add_patch(Rectangle((5.42, 4.10), 0.16, 0.60, facecolor=PALETTE["rust"], edgecolor=PALETTE["rust"], lw=0.6, zorder=5))
    ax.text(6.68, 4.40, "大残差 $r_1 = z_s - q_0$\n→ 串联 CB1..7 苦追", ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], linespacing=1.36, zorder=5)
    draw_box(ax, 8.24, 4.00, 2.16, 0.80, "求和 $\\hat{z} = \\sum q_i$\n→ 声学解码器", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0, fontsize=7.7, linespacing=1.45, zorder=4)
    draw_box(ax, 10.84, 4.00, 2.34, 0.80, "代价：PESQ 受损\n语义与声学梯度打架", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, fontsize=7.7, text_color=PALETTE["rust"], zorder=4)
    for x0, x1 in [(1.97, 2.35), (4.65, 5.03), (7.83, 8.21), (10.43, 10.81)]:
        draw_arrow(ax, (x0, 4.40), (x1, 4.40), color=PALETTE["rust"], lw=1.35, zorder=5)

    # Bottom main block: Mimi Causal Split-RVQ (CB0 semantic distillation vs CB1..7 acoustic residual)
    draw_box(ax, 0.20, 0.20, 13.20, 3.46, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    ax.text(
        0.42, 3.42,
        "(b) Mimi 并行 Split-RVQ：24 kHz → 12.5 Hz (1,920×, 80 ms) · 12.5 Hz × (1+7) × 11 bit = 1.1 kbps",
        ha="left", va="center", fontsize=8.4, color=PALETTE["teal"], fontweight=600, zorder=4,
    )

    # ① Input waveform card
    draw_box(ax, 0.36, 1.24, 1.50, 1.84, "", fc="#FFFFFF", ec=PALETTE["slate"], lw=1.05, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 0.48, 1.74, 2.66, 0.22, PALETTE["slate"], cycles=5.0, lw=1.1, zorder=5)
    ax.text(1.11, 1.80, "① 24 kHz PCM\n(B, 1, 24000T)\n1,920 样本/帧",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.38, zorder=5)

    # ② Causal SEANet + Transformer + final ÷2 causal conv (4×5×6×8×2 = 1,920 -> 12.5 Hz!)
    draw_box(
        ax, 2.16, 1.24, 2.18, 1.84,
        "② 因果 SEANet\n步长 (4,5,6,8) + 8L Trans + ÷2\n$\\to z_s$: (B, 512, 12.5T)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.35, linespacing=1.44, rounding=0.08, zorder=4,
    )
    draw_arrow(ax, (1.89, 2.16), (2.13, 2.16), color=PALETTE["blue"], lw=1.4, zorder=5)

    # ③ Parallel Split Branches: CB1..7 Acoustic (TOP) vs CB0 Semantic Distillation (MIDDLE)
    draw_box(ax, 4.66, 2.26, 3.16, 0.88, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.08, zorder=4)
    for bi in range(7):
        ax.add_patch(Rectangle((4.78, 2.36 + bi * 0.095), 0.20, 0.068, facecolor=PALETTE["teal"], edgecolor="none", alpha=0.84, zorder=5))
    ax.text(
        6.40, 2.70,
        "③a 声学分支 CB1..7（7 级 RVQ）\n码本 ID: (B, 7, 12.5T) $\\to \\hat{z}_{\\mathrm{ac}}$",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.38, zorder=5,
    )

    draw_box(ax, 4.66, 1.20, 3.16, 0.88, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, rounding=0.08, zorder=4)
    ax.add_patch(Rectangle((4.78, 1.40), 0.20, 0.48, facecolor=PALETTE["ochre"], edgecolor="none", alpha=0.88, zorder=5))
    ax.text(
        6.40, 1.64,
        "③b 语义分支 CB0（1 级 VQ, V=2048）\n码本 ID: (B, 1, 12.5T) $\\to \\hat{z}_{\\mathrm{sem}}$",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.38, zorder=5,
    )

    draw_box(
        ax, 4.66, 0.32, 3.16, 0.58,
        "冻结 WavLM-L6 (12.5 Hz) 余弦蒸馏 $\\mathcal{L}_{\\mathrm{distill}}$\n（仅训练期 · 仅监督 CB0 语义分支）",
        fc="#FFFFFF", ec=PALETTE["plum"], lw=1.0, ls="--", fontsize=7.35, text_color=PALETTE["plum"], rounding=0.07, zorder=4,
    )

    draw_arrow(ax, (4.37, 2.40), (4.63, 2.68), color=PALETTE["teal"], lw=1.4, zorder=5)
    draw_arrow(ax, (4.37, 1.92), (4.63, 1.64), color=PALETTE["ochre"], lw=1.4, zorder=5)
    draw_arrow(ax, (6.24, 0.93), (6.24, 1.15), color=PALETTE["plum"], lw=1.35, ls="--", head_length=4.0, head_width=2.6, zorder=5)

    # Widened center '+' junction gutter (7.82 .. 9.60): ZERO arrow-box slicing!
    draw_box(
        ax, 8.20, 2.74, 1.32, 0.52,
        "离散码流 ID\n(B, 8, 12.5T)",
        fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=0.85, fontsize=7.4, text_color=PALETTE["ink"], linespacing=1.24, rounding=0.05, zorder=5,
    )
    draw_arrow(
        ax, (7.85, 2.98), (8.17, 2.98),
        color=PALETTE["ochre"], lw=1.2, ls="--", head_length=4.0, head_width=2.5, zorder=5,
    )
    ax.add_patch(Circle((8.76, 2.16), 0.25, facecolor="#FFFFFF", edgecolor=PALETTE["ink"], lw=1.45, zorder=5))
    ax.text(8.76, 2.16, "+", ha="center", va="center", fontsize=13.5, color=PALETTE["ink"], fontweight=600, zorder=6)
    draw_box(
        ax, 8.10, 0.84, 1.46, 0.62,
        "$\\hat{z} = \\hat{z}_{\\mathrm{sem}} + \\hat{z}_{\\mathrm{ac}}$\n(B, 512, 12.5T)",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.4, text_color=PALETTE["ink"], linespacing=1.28, rounding=0.05, zorder=5,
    )
    draw_arrow(ax, (7.85, 2.62), (8.51, 2.30), color=PALETTE["teal"], lw=1.4, zorder=5)
    draw_arrow(ax, (7.85, 1.70), (8.51, 2.02), color=PALETTE["ochre"], lw=1.4, zorder=5)
    ax.plot([9.26, 9.26], [2.16, 1.48], color=PALETTE["slate"], lw=1.0, ls=":", zorder=4)

    # ④ Mirror causal decoder (×2 + 8L Trans + (8,6,5,4) = 1,920× upsampling!)
    draw_box(
        ax, 9.64, 1.24, 2.06, 1.84,
        "④ 镜像因果解码\n×2 + 8L 因果 Trans\n+ SEANet (8,6,5,4)",
        fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.5, linespacing=1.44, rounding=0.08, zorder=4,
    )

    # Reconstructed waveform card
    draw_box(ax, 11.96, 1.24, 1.26, 1.84, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 12.06, 13.12, 2.66, 0.22, PALETTE["teal"], cycles=5.0, lw=1.15, zorder=5)
    ax.text(12.59, 1.80, "24 kHz\n重建波形 $\\hat{x}$\n(流式无咔哒)",
            ha="center", va="center", fontsize=7.45, color=PALETTE["teal"], linespacing=1.38, zorder=5)

    draw_arrow(ax, (9.04, 2.16), (9.61, 2.16), color=PALETTE["ink"], lw=1.45, zorder=5)
    draw_arrow(ax, (11.73, 2.16), (11.93, 2.16), color=PALETTE["teal"], lw=1.4, zorder=5)

    return save_concept_png(fig, FIG_DIR / "fig99_concept_split_rvq_mimi.png")


def make_fig100_concept_code2wav_vs_dit() -> Path:
    fig, ax = setup_canvas(
        (13.6, 5.80),
        (0, 13.6),
        (0, 5.80),
        "声码解码路线演进：两阶段滑窗 DiT (Qwen2.5-Omni) vs. 零前瞻因果直解 Code2Wav (Qwen3-Omni)",
    )

    # Top lane: Two-Stage Sliding-Window DiT + BigVGAN
    draw_box(ax, 0.20, 3.18, 13.20, 2.32, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35, rounding=0.12, zorder=2)
    draw_box(
        ax, 0.38, 4.94, 7.60, 0.44,
        "(a) 两阶段生成式：单流语义 token → 滑窗 DiT (OT-CFM) → BigVGAN",
        fc=PALETTE["ochre"], ec=PALETTE["ochre"], fontsize=8.2, text_color="#FFFFFF", rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.60, 4.94, 3.60, 0.44,
        "瓶颈：前瞻块等待 + 10 步 ODE (~500 ms)",
        fc="#FFFFFF", ec=PALETTE["rust"], lw=0.95, fontsize=7.65, text_color=PALETTE["rust"], rounding=0.07, zorder=4,
    )

    draw_box(
        ax, 0.40, 3.38, 1.90, 1.36,
        "① Talker 输出\n单流语义 (B,1,T)\n(丢音色细节)",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.6, rounding=0.08, zorder=4,
    )
    draw_box(ax, 2.66, 3.38, 2.74, 1.36, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.1, rounding=0.08, zorder=4)
    ax.text(4.03, 4.48, "② 分块等待缓冲 (blk=24)", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], fontweight="semibold", zorder=5)
    win_lbls = ["b-2", "b-1", "b", "b+1"]
    for wi, wlbl in enumerate(win_lbls):
        is_la = wi == 3
        draw_box(
            ax, 2.78 + wi * 0.635, 3.84, 0.59, 0.38, wlbl,
            fc=PALETTE["rust"] if is_la else "#FFFFFF",
            ec=PALETTE["rust"],
            lw=0.85,
            fontsize=7.5,
            text_color="#FFFFFF" if is_la else PALETTE["ink"],
            rounding=0.04,
            zorder=5,
        )
    ax.text(4.03, 3.58, "窗 [b-2, b+1]（须前瞻 1 块）", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], zorder=5)

    draw_box(
        ax, 5.76, 3.38, 2.68, 1.36,
        "③ 22L 滑窗 DiT\n10 步 Euler ODE\n+ 音色参考 → Mel",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.65, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 8.80, 3.38, 1.88, 1.36,
        "④ 声码器\nBigVGAN /\nHiFTNet",
        fc="#FFFFFF", ec=PALETTE["ochre"], lw=1.05, fontsize=7.7, rounding=0.08, zorder=4,
    )
    draw_box(ax, 11.04, 3.38, 2.16, 1.36, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.15, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 11.22, 13.02, 4.42, 0.18, PALETTE["rust"], cycles=5.5, lw=1.1, zorder=5)
    ax.text(12.12, 3.76, "24 kHz 波形\n高保真，但高延迟",
            ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], linespacing=1.36, zorder=5)

    for x0, x1 in [(2.33, 2.63), (5.43, 5.73), (8.47, 8.77), (10.71, 11.01)]:
        draw_arrow(ax, (x0, 4.06), (x1, 4.06), color=PALETTE["ochre"], lw=1.45, zorder=5)

    # Bottom lane: Direct Single-Pass Causal ConvNet Code2Wav
    draw_box(ax, 0.20, 0.78, 13.20, 2.26, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12, zorder=2)
    draw_box(
        ax, 0.38, 2.48, 7.60, 0.44,
        "(b) 单步因果直解（Qwen3-Omni）：16 码本 MTP → Code2Wav",
        fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=8.2, text_color="#FFFFFF", rounding=0.07, zorder=4,
    )
    draw_box(
        ax, 9.60, 2.48, 3.60, 0.44,
        "突破：零前瞻 · 零 ODE（首包 97 / 234 ms）",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=0.95, fontsize=7.65, text_color=PALETTE["teal"], rounding=0.07, zorder=4,
    )

    draw_box(
        ax, 0.40, 0.98, 1.94, 1.34,
        "① MoE Talker\n12.5 Hz (80 ms)\n生成主码本 CB0",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.65, rounding=0.08, zorder=4,
    )
    draw_box(ax, 2.70, 0.98, 2.70, 1.34, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.1, rounding=0.08, zorder=4)
    ax.text(4.05, 1.96, "② 5L 轻量 MTP（同帧 15 步）\n补全 CB1..15 → (B, 16, T)",
            ha="center", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.34, zorder=5)
    draw_frame_strip(ax, 2.90, 1.26, 2.30, 0.26, 16, "#C7DCF0", PALETTE["blue"], gap=0.015, alt_fc=PALETTE["teal"], highlight_idxs={0}, zorder=5)
    ax.text(3.04, 1.09, "CB0", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight="semibold", zorder=6)
    ax.text(5.16, 1.09, "CB1..15", ha="right", va="center", fontsize=7.5, color=PALETTE["blue"], zorder=6)

    draw_box(
        ax, 5.76, 0.98, 2.74, 1.34,
        "③ Code2Wav (~200M 因果)\n单步前向 · 上采样 1,920×\n→ (B, 1, 1920T)",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.05, fontsize=7.6, rounding=0.08, zorder=4,
    )
    draw_box(
        ax, 8.86, 0.98, 1.82, 1.34,
        "④ 第 1 帧即播\n零前瞻等待\n环形状态缓存",
        fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, fontsize=7.65, text_color=PALETTE["teal"], rounding=0.08, zorder=4,
    )
    draw_box(ax, 11.04, 0.98, 2.16, 1.34, "", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=1.2, rounding=0.08, zorder=4)
    draw_wave_segment(ax, 11.22, 13.02, 2.02, 0.17, "#FFFFFF", cycles=5.5, lw=1.15, zorder=5)
    ax.text(12.12, 1.36, "24 kHz 波形\nTTS 97 ms · 冷启 234 ms",
            ha="center", va="center", fontsize=7.55, color="#FFFFFF", linespacing=1.34, zorder=5)

    for x0, x1 in [(2.37, 2.67), (5.43, 5.73), (8.53, 8.83), (10.71, 11.01)]:
        draw_arrow(ax, (x0, 1.65), (x1, 1.65), color=PALETTE["teal"], lw=1.45, zorder=5)

    draw_box(
        ax, 0.20, 0.14, 13.20, 0.48,
        "核心演进：将音色前移至 16 码本离散表示，使声码器退化为单步因果卷积，彻底消灭前瞻等待与 ODE 开销",
        fc=PALETTE["bg"], ec=PALETTE["slate"], lw=0.95, fontsize=8.1, text_color=PALETTE["ink"], rounding=0.07, zorder=3,
    )

    return save_concept_png(fig, FIG_DIR / "fig100_concept_code2wav_vs_dit.png")


# ---------------------------------------------------------------------------
# Chapter 4 Concept Diagrams: fig101 .. fig103
# ---------------------------------------------------------------------------

def make_fig101_concept_four_ar_patterns() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.25))
    fig.subplots_adjust(wspace=0.10, hspace=0.25, top=0.88, bottom=0.03, left=0.02, right=0.98)
    fig.suptitle(
        "多码本自回归（CB1..CB4 × 4 帧）四种调度编排对比",
        fontsize=11.0,
        y=0.96,
        color=PALETTE["ink"],
    )

    q_cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"]]

    # (a) Flattening (Q*T = 16 steps) — consistent CB1..CB4 & t=1..4!
    ax = axes[0, 0]
    ax.set_xlim(-1.9, 16.5)
    ax.set_ylim(-0.85, 4.78)
    ax.axis("off")
    draw_box(ax, -1.80, -0.78, 18.20, 5.46, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("① (a) Flatten 展平：16 步 (膨胀 4×)", fontsize=9.1, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.92, 3 - q + 0.40, f"CB{q+1}", ha="center", va="center", fontsize=7.8, color=q_cols[q], fontweight=600, zorder=4)
    for t in range(4):
        for q in range(4):
            s = t * 4 + q
            rect = Rectangle((s, 3 - q), 0.90, 0.80, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.90, zorder=4)
            ax.add_patch(rect)
            ax.text(s + 0.45, 3 - q + 0.40, f"{t+1},{q+1}", ha="center", va="center", fontsize=7.2, color="#FFFFFF", zorder=5)
    for s in range(0, 16, 4):
        ax.text(s + 1.9, -0.42, f"t={s//4+1}", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
    ax.text(7.5, 4.26, "每步 1 码 → 注意力 FLOPs ×16", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=4)

    # (b) Parallel (T = 4 steps) — consistent CB1..CB4 & t=1..4!
    ax = axes[0, 1]
    ax.set_xlim(-1.2, 7.1)
    ax.set_ylim(-0.85, 4.78)
    ax.axis("off")
    draw_box(ax, -1.12, -0.78, 8.14, 5.46, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("② (b) Parallel 并行：4 步 (独立破缺)", fontsize=9.1, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.48, 3 - q + 0.39, f"CB{q+1}", ha="center", va="center", fontsize=7.8, color=q_cols[q], fontweight=600, zorder=4)
    for t in range(4):
        for q in range(4):
            rect = Rectangle((t * 1.62 + 0.32, 3 - q), 1.24, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.90, zorder=4)
            ax.add_patch(rect)
            ax.text(t * 1.62 + 0.94, 3 - q + 0.39, f"{t+1},{q+1}", ha="center", va="center", fontsize=7.6, color="#FFFFFF", zorder=5)
        ax.text(t * 1.62 + 0.94, -0.42, f"s={t+1}", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
    ax.text(3.25, 4.26, "CB2..4 不可见 CB1 → 谐波冲突", ha="center", va="center", fontsize=7.8, color=PALETTE["rust"], zorder=4)

    # (c) MusicGen Delay Pattern (T + Q - 1 = 7 steps) — consistent CB1..CB4 & s=1..7!
    ax = axes[1, 0]
    ax.set_xlim(-1.25, 8.2)
    ax.set_ylim(-0.85, 4.78)
    ax.axis("off")
    draw_box(ax, -1.16, -0.78, 9.28, 5.46, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("③ (c) Delay 阶梯：S = T+Q−1 = 7 步", fontsize=9.1, pad=6, color=PALETTE["ink"])
    for q in range(4):
        ax.text(-0.56, 3 - q + 0.39, f"CB{q+1}", ha="center", va="center", fontsize=7.8, color=q_cols[q], fontweight=600, zorder=4)
    for s in range(7):
        ax.text(s * 1.12 + 0.50, -0.42, f"s={s+1}", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)
        for q in range(4):
            t = s - q
            if 0 <= t < 4:
                rect = Rectangle((s * 1.12 + 0.06, 3 - q), 0.90, 0.78, facecolor=q_cols[q], edgecolor="#222222", lw=0.7, alpha=0.92, zorder=4)
                ax.add_patch(rect)
                ax.text(s * 1.12 + 0.51, 3 - q + 0.39, f"{t+1},{q+1}", ha="center", va="center", fontsize=7.5, color="#FFFFFF", zorder=5)
            else:
                rect = Rectangle((s * 1.12 + 0.06, 3 - q), 0.90, 0.78, facecolor="#EFECE4", edgecolor="#C5BEB0", lw=0.65, ls=":", zorder=3)
                ax.add_patch(rect)
                ax.text(s * 1.12 + 0.51, 3 - q + 0.39, "—", ha="center", va="center", fontsize=8.0, color="#8C857B", zorder=4)
    draw_arrow(ax, (0.98, 3.35), (1.20, 2.45), color=PALETTE["rust"], lw=1.65, zorder=6)
    ax.plot([3 * 1.12 + 1.01, 3 * 1.12 + 1.01], [-0.12, 3.88], color=PALETTE["teal"], lw=1.35, ls="--", zorder=5)
    ax.text(3.60, 4.26, "CB2 见 CB1；首帧 t=1 在 s=4 齐备", ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], zorder=4)

    # (d) Moshi RQ-Transformer — consistent CB1..CB4 & t=1..4!
    ax = axes[1, 1]
    ax.set_xlim(-0.4, 8.8)
    ax.set_ylim(-0.85, 4.78)
    ax.axis("off")
    draw_box(ax, -0.32, -0.78, 9.04, 5.46, "", fc=PALETTE["bg"], ec=PALETTE["line"], lw=1.0, rounding=0.16, zorder=0)
    ax.set_title("④ (d) RQ-Transformer：主干 4 步 × 深度 4 微步", fontsize=9.1, pad=6, color=PALETTE["ink"])
    for t in range(4):
        bx = t * 2.14 + 0.14
        draw_box(ax, bx, 1.24, 1.84, 2.68, "", fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, ls="--", rounding=0.08, zorder=2)
        draw_box(
            ax, bx, -0.45, 1.84, 1.26,
            f"主干 $h_{t+1}$",
            fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.15, fontsize=7.8, rounding=0.08, zorder=4,
        )
        prev_pt = None
        for q in range(4):
            qx = bx + 0.08 + q * 0.42
            qy = 1.40 + q * 0.60
            rect = Rectangle((qx, qy), 0.42, 0.48, facecolor=q_cols[q], edgecolor="#222222", lw=0.65, zorder=5)
            ax.add_patch(rect)
            ax.text(qx + 0.21, qy + 0.24, f"CB{q+1}", ha="center", va="center", fontsize=7.0, color="#FFFFFF", zorder=6)
            if q == 0:
                draw_arrow(
                    ax, (qx + 0.21, 0.84), (qx + 0.21, qy - 0.03),
                    color=PALETTE["blue"], lw=1.35, head_length=4.5, head_width=2.8, zorder=6,
                )
            else:
                draw_arrow(
                    ax, prev_pt, (qx + 0.02, qy + 0.14),
                    color=PALETTE["slate"], lw=1.1, head_length=3.8, head_width=2.3, zorder=6,
                )
            prev_pt = (qx + 0.42, qy + 0.34)
        if t < 3:
            draw_arrow(ax, (bx + 1.87, 0.18), (bx + 2.11, 0.18), color=PALETTE["ink"], lw=1.35, zorder=5)
    ax.text(4.26, 4.26, "Depth 串行 CB1→CB4 (主干 7B · 80 ms)", ha="center", va="center", fontsize=7.8, color=PALETTE["blue"], zorder=4)

    return save_concept_png(fig, FIG_DIR / "fig101_concept_four_ar_patterns.png")


def make_fig102_concept_thinker_talker_qwen3() -> Path:
    fig, ax = setup_canvas(
        (13.8, 5.85),
        (0, 13.8),
        (0, 5.85),
        "Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流（离散文本 + 底层多模态直连）",
    )

    # ① Multimodal Encoders (AuT + SigLIP2-So400m + Text) matching arXiv:2509.17765v1 §2.1-2.3
    draw_box(ax, 0.18, 3.98, 2.36, 1.38, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, rounding=0.09, zorder=3)
    draw_wave_segment(ax, 0.36, 2.36, 5.08, 0.13, PALETTE["teal"], cycles=5.5, lw=1.05, zorder=5)
    ax.text(1.36, 4.46, "①a 音频 16 kHz → AuT (~0.6B)\n8× Conv2D → 12.5 Hz\n(B, 12.5T, D)",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    draw_box(ax, 0.18, 2.38, 2.36, 1.38, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.09, zorder=3)
    for pr in range(2):
        for pc in range(4):
            ax.add_patch(Rectangle((0.68 + pc * 0.34, 3.30 + pr * 0.17), 0.28, 0.13,
                                   facecolor="#9EC1E2" if (pr + pc) % 2 == 0 else "#4B83B8",
                                   edgecolor="#FFFFFF", lw=0.4, zorder=5))
    ax.text(1.36, 2.82, "①b 视觉 → Qwen3-VL ViT\n(SigLIP2-So400m · ~543M)\n动态分辨率 (B, N_v, D)",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    draw_box(ax, 0.18, 0.78, 2.36, 1.38, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.25, rounding=0.09, zorder=3)
    draw_frame_strip(ax, 0.50, 1.76, 1.72, 0.22, 5, "#FFFFFF", PALETTE["slate"], gap=0.04, zorder=5)
    ax.text(1.36, 1.24, "①c 文本对话 → BPE\n对角坐标 (n, n, n)\n(B, L_txt, D)",
            ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.36, zorder=5)

    # ② Dedicated vertical Interleaved TM-RoPE [24,20,20] · 80 ms fusion rail
    draw_box(ax, 2.84, 0.94, 0.54, 4.24, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, rounding=0.08, zorder=3)
    ax.text(
        3.11, 3.06, "② 交错 TM-RoPE [24,20,20] · 80 ms",
        ha="center", va="center", rotation=90, fontsize=7.75, color=PALETTE["plum"], fontweight=600, zorder=5,
    )
    for y_in in (4.66, 3.06, 1.46):
        draw_arrow(ax, (2.57, y_in), (2.81, y_in), color=PALETTE["slate"], lw=1.35, zorder=5)
        draw_arrow(ax, (3.41, y_in), (3.67, y_in), color=PALETTE["plum"], lw=1.35, zorder=5)

    # ③ Thinker MoE Card (reclaimed inner whitespace to widen Thinker->Talker gutter >= 1.80!)
    draw_header_card(
        ax, 3.70, 1.20, 2.32, 3.98,
        "③ Thinker（大脑 · 推理核心）",
        ec=PALETTE["blue"], fc=TINTS["blue"], header_h=0.48, title_fs=7.9, rounding=0.11, lw=1.5, zorder=2,
    )
    # Mini MoE Top-8 / 128 visual expert routing strip
    draw_box(ax, 3.82, 3.88, 2.08, 0.64, "", fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, rounding=0.06, zorder=4)
    ax.text(4.86, 4.34, "MoE 路由：128 专家 Top-8", ha="center", va="center", fontsize=7.4, color=PALETTE["blue"], zorder=5)
    for ei in range(12):
        act = ei in (1, 4, 7, 10)
        ax.add_patch(Circle((3.97 + ei * 0.162, 4.06), 0.056,
                            facecolor=PALETTE["blue"] if act else "#D7DFE8",
                            edgecolor=PALETTE["blue"] if act else "#99A6B5", lw=0.6, zorder=5))

    draw_box(
        ax, 3.82, 1.56, 2.08, 2.08,
        "30.5B-A3.3B 稀疏 MoE\n48 层 · 原生理解全模态\n仅向 Talker 传离散词 $w_i$",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.45,
        text_color=PALETTE["ink"], linespacing=1.65, rounding=0.07, zorder=4,
    )

    draw_box(
        ax, 3.74, 0.24, 2.24, 0.60,
        "纯文本流直接输出 (零语音税)",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=1.05, fontsize=7.45, text_color=PALETTE["blue"], rounding=0.07, zorder=4,
    )
    draw_arrow(ax, (4.86, 1.17), (4.86, 0.87), color=PALETTE["blue"], lw=1.4, zorder=5)

    # Qwen3-Omni Authentic Bridge (wide gutter 6.02 .. 7.98 = 1.96; pill w=1.54 >= 1.50; bypass wire cleanly left at x=6.18!)
    draw_arrow(ax, (6.05, 3.60), (7.94, 3.60), color=PALETTE["blue"], lw=1.75, ls="--", head_length=5.0, head_width=3.2, zorder=5)
    draw_box(
        ax, 6.32, 3.78, 1.54, 0.48,
        "离散文本 token $w_i$",
        fc="#FFFFFF", ec=PALETTE["blue"], lw=0.85, ls="--", fontsize=7.35, text_color=PALETTE["blue"], rounding=0.05, zorder=6,
    )
    ax.plot([3.11, 3.11, 6.18], [5.18, 5.44, 5.44], color=PALETTE["teal"], lw=1.45, zorder=4)
    ax.plot([6.18, 6.18], [5.44, 2.48], color=PALETTE["teal"], lw=1.45, ls=":", zorder=4)
    draw_arrow(ax, (6.18, 2.48), (7.94, 2.48), color=PALETTE["teal"], lw=2.0, head_length=5.4, head_width=3.4, zorder=5)
    draw_box(
        ax, 6.32, 2.66, 1.54, 0.48,
        "底层音视特征 $Z_{\\mathrm{mm}}$",
        fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.35, text_color=PALETTE["teal"], rounding=0.05, zorder=6,
    )
    ax.text(7.09, 2.02, "切断顶层文本隐态\n直连底层多模态", ha="center", va="center", fontsize=7.45, color=PALETTE["muted"], linespacing=1.28, zorder=6)

    # ④ Talker MoE Card (reclaimed inner whitespace to widen gutters!)
    draw_header_card(
        ax, 7.98, 1.48, 2.04, 3.22,
        "④ Talker（声道解码）",
        ec=PALETTE["teal"], fc=TINTS["teal"], header_h=0.46, title_fs=7.9, rounding=0.11, lw=1.4, zorder=2,
    )
    draw_box(
        ax, 8.10, 1.78, 1.80, 2.22,
        "3B-A0.3B 稀疏 MoE\n消费离散 $w_i$ + $Z_{\\mathrm{mm}}$\n12.5 Hz (80 ms/帧)\n预测主码 CB0 (B,1,T)",
        fc="#FFFFFF", ec=PALETTE["line"], lw=0.85, fontsize=7.4,
        text_color=PALETTE["ink"], linespacing=1.55, rounding=0.07, zorder=4,
    )

    # ⑤ 5-Layer MTP + ⑥ Code2Wav (wider Talker->MTP gutter 10.02 .. 10.68 = 0.66!)
    draw_header_card(
        ax, 10.68, 3.12, 2.92, 2.06,
        "⑤ 5L 轻量 MTP (~80M)",
        ec=PALETTE["ochre"], fc=TINTS["ochre"], header_h=0.44, title_fs=7.9, rounding=0.10, lw=1.3, zorder=2,
    )
    ax.text(
        12.14, 4.16,
        "同帧 15 微步补全 CB1..15\n输出 (B, 16, T) · 2.2 kbps",
        ha="center", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.45, zorder=4,
    )
    draw_frame_strip(ax, 10.88, 3.44, 2.52, 0.26, 16, "#F5DCAA", PALETTE["ochre"], gap=0.015, alt_fc=PALETTE["teal"], highlight_idxs={0}, zorder=5)
    ax.text(10.92, 3.25, "CB0", ha="left", va="center", fontsize=7.5, color=PALETTE["teal"], fontweight=600, zorder=6)
    ax.text(13.36, 3.25, "CB1..15", ha="right", va="center", fontsize=7.5, color=PALETTE["ochre"], zorder=6)

    draw_header_card(
        ax, 10.68, 0.56, 2.92, 2.08,
        "⑥ Code2Wav (~200M 因果卷积)",
        ec=PALETTE["rust"], fc=TINTS["rust"], header_h=0.44, title_fs=7.9, rounding=0.10, lw=1.35, zorder=2,
    )
    ax.text(
        12.14, 1.62,
        "零前瞻 · 上采样 1,920×\n→ 24 kHz 波形 · 首包 234 ms",
        ha="center", va="center", fontsize=7.55, color=PALETTE["ink"], linespacing=1.45, zorder=4,
    )
    draw_wave_segment(ax, 10.94, 13.32, 0.88, 0.16, PALETTE["rust"], cycles=6.5, lw=1.15, zorder=5)

    draw_arrow(ax, (10.05, 3.74), (10.64, 3.96), color=PALETTE["ochre"], lw=1.55, zorder=5)
    ax.text(10.35, 4.18, "CB0", ha="center", va="center", fontsize=7.6, color=PALETTE["ochre"], fontweight=600, zorder=6)
    draw_arrow(ax, (12.14, 3.09), (12.14, 2.67), color=PALETTE["rust"], lw=1.65, zorder=5)
    ax.text(12.84, 2.88, "(B, 16, T)", ha="center", va="center", fontsize=7.6, color=PALETTE["rust"], zorder=6)

    return save_concept_png(fig, FIG_DIR / "fig102_concept_thinker_talker_qwen3.png")


def make_fig103_concept_tmrope_3d_cube() -> Path:
    fig = plt.figure(figsize=(13.2, 5.45))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.10, top=0.86, bottom=0.04, left=0.02, right=0.98)
    fig.suptitle(
        "Qwen2.5-Omni 3D 时间对齐旋转位置编码 (TMRoPE) 坐标几何与 2 s 交错协议",
        fontsize=11.2,
        y=0.96,
        color=PALETTE["ink"],
    )

    # (a) 3D TMRoPE Coordinate Cube (p_t, p_h, p_w)
    ax3d.set_facecolor(PALETTE["bg"])
    ax3d.tick_params(labelsize=8.0)
    n_txt = np.arange(0, 6)
    ax3d.plot(
        n_txt, n_txt, n_txt, color=PALETTE["plum"], linewidth=2.2, linestyle="--", marker="^", markersize=6,
        label="文本对角 (n,n,n) → 1D RoPE",
    )
    t_aud = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ax3d.scatter(
        t_aud, t_aud, t_aud, color=PALETTE["teal"], s=66, edgecolor="#111111", lw=0.8, zorder=6,
        label=r"音频 $(p_t,p_t,p_t)$ @ 40 ms",
    )

    for pt_v, col, lbl in [
        (1.0, PALETTE["blue"], r"视频帧 #1 ($p_t=1, r, c$)"),
        (4.0, PALETTE["rust"], r"视频帧 #2 ($p_t=4, r, c$)"),
    ]:
        rr, cc = np.meshgrid(np.linspace(0.5, 4.5, 4), np.linspace(0.5, 4.5, 4))
        tt = np.full_like(rr, pt_v)
        ax3d.plot_surface(tt, rr, cc, color=col, alpha=0.20, edgecolor=col, linewidth=0.5)
        ax3d.scatter(tt.ravel(), rr.ravel(), cc.ravel(), color=col, s=22, label=lbl)

    ax3d.set_xlabel(r"时间 $p_t$ (40 ms tick)", fontsize=8.4, labelpad=6)
    ax3d.set_ylabel(r"空间高 $p_h$ (行 $r$)", fontsize=8.4, labelpad=6)
    ax3d.set_zlabel(r"空间宽 $p_w$ (列 $c$)", fontsize=8.4, labelpad=5)
    ax3d.set_xlim(0, 5.5)
    ax3d.set_ylim(0, 5.5)
    ax3d.set_zlim(0, 5.5)
    ax3d.view_init(elev=22, azim=-52)
    ax3d.set_title("① (a) 3D TMRoPE 三轴位置坐标立方体", fontsize=9.8, pad=6, color=PALETTE["ink"])
    ax3d.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # (b) Head-Dimension Partition + 2-second Interleaving + Visual 1D vs 40ms Clock Comparison
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 5.75)
    ax2.axis("off")
    ax2.set_title("② (b) 注意力头分块旋转、2 s 交错与物理时钟对齐", fontsize=9.8, pad=6, color=PALETTE["ink"])

    # Card 1: 128-dim Head Partition Bar (ALL >= 7.5 pt, consistent pair counts!)
    draw_box(ax2, 0.20, 3.80, 10.20, 1.82, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, rounding=0.10, zorder=2)
    ax2.text(
        5.30, 5.38,
        "Qwen2.5-Omni 单头旋转分解（$d_h = 128 \\to 64$ 对，分段 [16, 24, 24]）",
        ha="center", va="center", fontsize=8.2, color=PALETTE["blue"], fontweight="semibold", zorder=4,
    )
    draw_box(ax2, 0.44, 4.72, 2.74, 0.46, "$R_T(p_t)$ · 32维 (16对)", fc=PALETTE["blue"], ec=PALETTE["blue"], lw=0.8, fontsize=7.5, text_color="#FFFFFF", rounding=0.05, zorder=4)
    draw_box(ax2, 3.26, 4.72, 3.42, 0.46, "$R_H(p_h)$ · 48维 (24对)", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.8, fontsize=7.6, text_color="#FFFFFF", rounding=0.05, zorder=4)
    draw_box(ax2, 6.76, 4.72, 3.42, 0.46, "$R_W(p_w)$ · 48维 (24对)", fc=PALETTE["ochre"], ec=PALETTE["ochre"], lw=0.8, fontsize=7.6, text_color="#FFFFFF", rounding=0.05, zorder=4)
    ax2.text(
        5.30, 4.22,
        "$R_\\Theta(p) = \\mathrm{diag}(R_T(p_t), R_H(p_h), R_W(p_w))$\n"
        "文本退化：$p=(n,n,n)$ 严格等价标准 1D RoPE",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"], linespacing=1.42, zorder=4,
    )

    # Card 2: 2-second Audio-Video Interleaving Sequence
    draw_box(ax2, 0.20, 2.02, 10.20, 1.58, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.2, rounding=0.10, zorder=2)
    ax2.text(
        5.30, 3.36,
        "流式 2 s 音视频时间片交错（同窗音画共享 $p_t$）",
        ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight="semibold", zorder=4,
    )
    blocks = [
        (0.44, 2.12, "视觉 0–2 s\n$p_t \\in [0, 50)$", TINTS["blue"], PALETTE["blue"]),
        (2.96, 2.12, "音频 0–2 s\n$p_t \\in [0, 50)$", TINTS["teal"], PALETTE["teal"]),
        (5.52, 2.12, "视觉 2–4 s\n$p_t \\in [50, 100)$", TINTS["rust"], PALETTE["rust"]),
        (8.04, 2.12, "音频 2–4 s\n$p_t \\in [50, 100)$", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for bx, bw, btxt, bfc, bec in blocks:
        draw_box(ax2, bx, 2.24, bw, 0.84, btxt, fc=bfc, ec=bec, lw=1.05, fontsize=7.6, rounding=0.07, zorder=4)
    for ax0, ax1 in [(2.59, 2.93), (5.11, 5.49), (7.67, 8.01)]:
        draw_arrow(ax2, (ax0, 2.66), (ax1, 2.66), color=PALETTE["ink"], lw=1.15, head_length=4.5, head_width=2.8, zorder=5)
    ax2.plot([0.52, 5.00], [2.11, 2.11], color=PALETTE["teal"], lw=1.1, zorder=4)
    ax2.plot([5.60, 10.08], [2.11, 2.11], color=PALETTE["rust"], lw=1.1, zorder=4)

    # Card 3: Visual 1D-index vs 40ms Physical Clock bar comparison (replaces 135-char prose wall!)
    draw_box(ax2, 0.20, 0.14, 10.20, 1.68, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, rounding=0.10, zorder=2)
    ax2.text(
        5.30, 1.56,
        "物理时钟 $p_t = \\lfloor \\tau / 40\\,\\mathrm{ms} \\rfloor$ vs. 普通 1D 序列下标（以 t = 1.0 s 音画为例）",
        ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], fontweight="semibold", zorder=4,
    )
    # Row 1: 1D index mismatch visual strip
    draw_box(ax2, 0.42, 0.94, 1.84, 0.42, "1D 序号", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.9, fontsize=7.6, text_color=PALETTE["rust"], rounding=0.05, zorder=4)
    draw_box(ax2, 2.42, 0.94, 2.18, 0.42, "视 #512", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
    draw_arrow(ax2, (4.64, 1.15), (6.52, 1.15), color=PALETTE["rust"], lw=1.3, ls="--", head_length=4.0, head_width=2.5, zorder=5)
    ax2.text(5.58, 1.29, "错位 537 格", ha="center", va="center", fontsize=7.5, color=PALETTE["rust"], fontweight="semibold", zorder=6)
    draw_box(ax2, 6.56, 0.94, 3.60, 0.42, "音 #1049（唇音被拉远）", fc=TINTS["rust"], ec=PALETTE["rust"], lw=0.85, fontsize=7.5, text_color=PALETTE["rust"], rounding=0.05, zorder=4)
    # Row 2: 40 ms physical clock aligned visual strip
    draw_box(ax2, 0.42, 0.34, 1.84, 0.42, "40 ms 时钟", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.9, fontsize=7.6, text_color=PALETTE["teal"], rounding=0.05, zorder=4)
    draw_box(ax2, 2.42, 0.34, 2.18, 0.42, "视 $p_t = 25$", fc=TINTS["blue"], ec=PALETTE["blue"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
    draw_box(ax2, 4.74, 0.34, 2.18, 0.42, "音 $p_t = 25$", fc=TINTS["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.5, rounding=0.05, zorder=4)
    draw_box(ax2, 7.06, 0.34, 3.10, 0.42, "$\\Delta p_t = 0$（精准锁定）", fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.85, fontsize=7.6, text_color="#FFFFFF", fontweight="semibold", rounding=0.05, zorder=4)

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
