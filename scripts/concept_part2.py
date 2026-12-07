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
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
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
    fontsize: float = 8.2,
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
    tx = x + w / 2.0 if ha == "center" else x + 0.10
    ty = y + h / 2.0 if va == "center" else y + h - 0.12
    ax.text(tx, ty, text, ha=ha, va=va, fontsize=fontsize, color=text_color, zorder=zorder + 1, linespacing=1.30)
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
    fig, ax = setup_canvas((12.8, 5.0), (0, 12.8), (0, 5.0),
                           "Encoder–Adaptor–LLM 语音识别全链路架构（含三类适配投影与热词/ITN 桥接）")

    # Stage 1: VAD & Acoustic Frontend
    draw_box(ax, 0.22, 2.35, 1.95, 2.20, "", fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.25)
    draw_box(ax, 0.30, 4.02, 1.79, 0.44, "1. 前端与流式门控", fc=PALETTE["slate"], ec=PALETTE["slate"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(1.20, 3.16, "16 kHz PCM 波形\n↓ FireRedVAD 门控\n  (静音过滤防幻觉)\n↓ 80/128-Mel (100 Hz)\n  25 ms 窗 / 10 ms 移",
            ha="center", va="center", fontsize=7.5, color=PALETTE["ink"], linespacing=1.35)

    # Stage 2: Audio Encoder
    draw_box(ax, 2.55, 2.35, 2.25, 2.20, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3)
    draw_box(ax, 2.63, 4.02, 2.09, 0.44, "2. 连续语音编码器", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(3.68, 3.16, "冻结或低 lr 微调：\n• Whisper / SenseVoice\n• FastConformer (Canary)\n• Qwen3 AuT (0.65B)\n输出：[B, T_e, d_a] (50/25 Hz)",
            ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], linespacing=1.35)

    # Stage 3: 3 Registered Adaptors (FunASR llm_asr/adaptor.py)
    draw_box(ax, 5.18, 1.55, 2.58, 3.00, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.35)
    draw_box(ax, 5.26, 4.02, 2.42, 0.44, "3. 跨模态降采样适配器", fc=PALETTE["teal"], ec=PALETTE["teal"],
             fontsize=7.9, text_color="#FFFFFF")
    draw_box(ax, 5.32, 3.22, 2.30, 0.66, "A. Linear 帧拼接 (步长 k)\n[B, T/k, k·d_a] → 2层MLP", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)
    draw_box(ax, 5.32, 2.44, 2.30, 0.66, "B. Window Q-Former\n64 可学习查询 × 0.33s 窗", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)
    draw_box(ax, 5.32, 1.66, 2.30, 0.66, "C. Transformer 适配器\n步长拼接 + 2层自注意力", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)

    # Stage 4: Context Prompt + LLM Decoder
    draw_box(ax, 8.16, 1.55, 2.28, 3.00, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.35)
    draw_box(ax, 8.24, 4.02, 2.12, 0.44, "4. 预训练 LLM 解码器", fc=PALETTE["ochre"], ec=PALETTE["ochre"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(9.30, 2.75, "Qwen3 / Llama / Granite\n(冻结或 LoRA r=8～32)\n\n输入拼接：\n[系统指令 + 领域热词表]\n  + [12.5 Hz 音频嵌入]\n\n利用世界知识消歧同音词\n与中英代码切换 (CS)",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.34)

    # Stage 5: Dual-Form Post-ASR Layer
    draw_box(ax, 10.80, 1.55, 1.80, 3.00, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3)
    draw_box(ax, 10.88, 4.02, 1.64, 0.44, "5. 后处理与置信度", fc=PALETTE["rust"], ec=PALETTE["rust"],
             fontsize=7.7, text_color="#FFFFFF")
    ax.text(11.70, 2.75, "• 双形态 ITN：\n  REQUIRE-ITN 规范\n  FORBID-ITN 禁改\n• 标点与大小写恢复\n• 噪声置信度校准\n• 幻觉子空间投影",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.36)

    # Arrows across main chain
    draw_arrow(ax, (2.20, 3.40), (2.52, 3.40), color=PALETTE["slate"], lw=1.5)
    draw_arrow(ax, (4.83, 3.40), (5.15, 3.40), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (7.79, 3.05), (8.13, 3.05), color=PALETTE["teal"], lw=1.5)
    draw_arrow(ax, (10.47, 3.05), (10.77, 3.05), color=PALETTE["ochre"], lw=1.5)

    # Bottom Auxiliary CTC Head & Contextual Prompt injection
    draw_box(ax, 2.55, 0.24, 4.85, 1.02,
             "可选辅助 CTC 支路（强制对齐 / 时间戳 / 联合打分）\n直接挂接在连续编码器输出端：加速收敛并提供帧级时间戳\n（代表：FunASR LLMASR 辅助头 / Qwen3-ForcedAligner）",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.05, fontsize=7.3, ha="left")
    draw_arrow(ax, (3.68, 2.32), (3.68, 1.29), color=PALETTE["plum"], lw=1.3, ls="--")

    draw_box(ax, 7.80, 0.24, 4.80, 1.02,
             "上下文热词偏置（Contextual Biasing）与三模式流式折中\n生产端按延迟与精度切换：native (~100 ms) / windowed\n(固定窗) / accumulated (全量重译 + LCP 前缀确认)",
             fc="#FAF8F3", ec=PALETTE["blue"], lw=1.05, fontsize=7.3, ha="left")
    draw_arrow(ax, (9.30, 1.29), (9.30, 1.52), color=PALETTE["blue"], lw=1.3, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig104_concept_llm_asr_pipeline.png")


def make_fig105_concept_rnnt_lattice_stabilizer() -> Path:
    fig, ax = setup_canvas((12.8, 4.8), (0, 12.8), (0, 4.8),
                           "RNN-T / TDT 二维对齐网格与流式端点/部分结果稳定器（sherpa-asr-mic 参考架构）")

    # Left panel: 2D (t, u) RNN-T / TDT lattice
    draw_box(ax, 0.22, 0.30, 5.95, 4.20, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.25)
    ax.text(3.20, 4.26, "(a) RNN-T 逐帧网格 vs. TDT 联合时长跳帧 (t, u)", ha="center", fontsize=8.8, color=PALETTE["blue"])

    gx0, gy0 = 1.05, 1.10
    dx, dy = 0.78, 0.72
    # Draw 6 x 4 lattice nodes
    for ti in range(6):
        ax.text(gx0 + ti * dx, gy0 - 0.32, f"t={ti}", ha="center", fontsize=7.6, color=PALETTE["muted"])
        for ui in range(4):
            cx, cy = gx0 + ti * dx, gy0 + ui * dy
            ax.add_patch(Circle((cx, cy), 0.10, facecolor="#FFFFFF", edgecolor=PALETTE["slate"], lw=0.9, zorder=4))
            if ti < 5:
                ax.plot([cx + 0.10, cx + dx - 0.10], [cy, cy], color="#D8D2C5", lw=0.8, zorder=2)
            if ui < 3:
                ax.plot([cx, cx], [cy + 0.10, cy + dy - 0.10], color="#D8D2C5", lw=0.8, zorder=2)
    u_lbls = ["BOS (u=0)", "u=1 (你)", "u=2 (好)", "u=3 (啊)"]
    for ui, ul in enumerate(u_lbls):
        ax.text(gx0 - 0.18, gy0 + ui * dy, ul, ha="right", va="center", fontsize=7.4, color=PALETTE["ink"])

    # Standard RNN-T path (stepwise horizontal blank + vertical emit)
    rnnt_pts = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3)]
    for (t0, u0), (t1, u1) in zip(rnnt_pts[:-1], rnnt_pts[1:]):
        draw_arrow(ax, (gx0 + t0 * dx, gy0 + u0 * dy), (gx0 + t1 * dx, gy0 + u1 * dy),
                   color=PALETTE["rust"], lw=1.7, zorder=5)

    # TDT jump arrows (skipping redundant silent/steady frames directly!)
    draw_arrow(ax, (gx0 + 0 * dx, gy0 + 0 * dy), (gx0 + 1 * dx, gy0 + 1 * dy),
               color=PALETTE["teal"], lw=2.2, rad=-0.18, zorder=6)
    draw_arrow(ax, (gx0 + 1 * dx, gy0 + 1 * dy), (gx0 + 3 * dx, gy0 + 2 * dy),
               color=PALETTE["teal"], lw=2.2, rad=-0.20, zorder=6)
    draw_arrow(ax, (gx0 + 3 * dx, gy0 + 2 * dy), (gx0 + 5 * dx, gy0 + 3 * dy),
               color=PALETTE["teal"], lw=2.2, rad=-0.20, zorder=6)

    ax.text(3.35, 0.50,
            "砖红折线：标准 RNN-T（水平走空白 ε，垂直发词元，需走遍全部 T 帧）\n青绿弧线：TDT 联合输出 (词元 y, 时长跨度 d) → 一步跳过多帧冗余空白！",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.35)

    # Right panel: sherpa-asr-mic 3-stage streaming stabilizer & endpointing
    draw_box(ax, 6.45, 0.30, 6.12, 4.20, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.25)
    ax.text(9.51, 4.26, "(b) 端侧流式端点检测与部分结果防闪烁管线", ha="center", fontsize=8.8, color=PALETTE["teal"])

    draw_box(ax, 6.72, 3.24, 2.50, 0.72,
             "100 ms 麦克风块流\n→ Zipformer Beam Search\n(modified_beam, paths=8)",
             fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.3)
    draw_box(ax, 9.75, 3.24, 2.55, 0.72,
             "4 帧历史队列 (deque=4)\n频次 ≥ 2 多数投票；否则退回\n最近两帧最长公共前缀 LCP",
             fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.3)
    draw_arrow(ax, (9.25, 3.60), (9.72, 3.60), color=PALETTE["blue"], lw=1.4)

    draw_box(ax, 6.72, 1.94, 5.58, 0.90,
             "中文流式口吃清洗器 (sanitize_transcript)\n• 折叠相邻异常重复汉字（如 “今今天天” → “今天”）\n• 白名单保护自然叠词（SAFE_REDUPLICATION_CHARS：妈/爸/慢/刚/看/点/哈…）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], fontsize=7.4, ha="left")
    draw_arrow(ax, (11.02, 3.21), (11.02, 2.88), color=PALETTE["teal"], lw=1.4)

    draw_box(ax, 6.72, 0.56, 5.58, 1.06,
             "三规则端点触发器（Endpointing → 提交 [final] 并重置流状态）\n• Rule 1：未出词时尾部静音 ≥ 1.8 s（防长空等）\n• Rule 2：已出词后尾部静音 ≥ 0.45 s（快速切句低延迟提交）\n• Rule 3：单句总时长 ≥ 12.0 s（防冗长独白撑爆缓冲区）",
             fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.4, ha="left")
    draw_arrow(ax, (9.51, 1.91), (9.51, 1.65), color=PALETTE["ochre"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig105_concept_rnnt_lattice_stabilizer.png")


def make_fig106_concept_sot_pit_diarization() -> Path:
    fig, ax = setup_canvas((12.8, 4.9), (0, 12.8), (0, 4.9),
                           "多人重叠语音识别与说话人日志三大范式：PIT 排列不变 · SOT 串行输出 · Sortformer 到达排序")

    # Top input waveform strip (2 overlapping speakers)
    draw_box(ax, 0.25, 3.72, 12.30, 0.88, "", fc=PALETTE["bg"], ec=PALETTE["slate"], lw=1.15)
    ax.text(0.45, 4.35, "混叠多人会议输入音频（存在 10%～20% 语音重叠区）：", ha="left", fontsize=8.0, color=PALETTE["ink"])
    draw_box(ax, 0.45, 3.84, 5.20, 0.36, "说话人 A（t=0.0 s 起）：“明天上午十点开会讨论……”", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.4)
    draw_box(ax, 4.10, 3.84, 4.65, 0.36, "说话人 B（t=1.2 s 插入）：“对，把预算表带上”", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.4, ls="--")
    draw_box(ax, 9.05, 3.84, 3.30, 0.36, "说话人 A 续讲（t=3.0 s）：“好的，没问题”", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.4)

    # Panel 1: PIT (Permutation Invariant Training)
    draw_box(ax, 0.25, 0.28, 3.85, 3.12, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25)
    draw_box(ax, 0.37, 2.86, 3.61, 0.44, "1. 经典 PIT（并行多头 + 排列最小化）", fc=PALETTE["rust"], ec=PALETTE["rust"],
             fontsize=7.9, text_color="#FFFFFF")
    draw_box(ax, 0.45, 2.02, 1.65, 0.64, "输出头 #1\n预测轨 ŷ₁", fc="#FFFFFF", ec=PALETTE["rust"], fontsize=7.4)
    draw_box(ax, 2.25, 2.02, 1.65, 0.64, "输出头 #2\n预测轨 ŷ₂", fc="#FFFFFF", ec=PALETTE["rust"], fontsize=7.4)
    draw_box(ax, 0.45, 0.44, 3.45, 1.38,
             "目标：min_{π∈S!} Σ L(ŷ_s, y_{π(s)})\n\n工程瓶颈：\n• 须预固定最大人数 S，复杂度 O(S!)\n• 各输出头孤立解码，丧失跨人上下文\n• 长会议滑窗拼接易发生标签互换漂移",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.3, ha="left")
    draw_arrow(ax, (2.17, 3.70), (2.17, 3.43), color=PALETTE["rust"], lw=1.4)

    # Panel 2: SOT (Serialized Output Training)
    draw_box(ax, 4.46, 0.28, 3.88, 3.12, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3)
    draw_box(ax, 4.58, 2.86, 3.64, 0.44, "2. SOT（按起音时刻串行化单流 AR）", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=7.9, text_color="#FFFFFF")
    draw_box(ax, 4.66, 1.98, 3.48, 0.72,
             "单一自回归序列（无需固定 S）：\n[A: 明天上午…] <sc> [B: 对，把预算…] <sc> [A: 好的]",
             fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.2)
    draw_box(ax, 4.66, 0.44, 3.48, 1.38,
             "核心机制（Kanda 2020 / 多人 LLM-ASR）：\n• 依话段起始时刻 t_start 排序\n• 用特殊换人符 <sc> 分隔重叠话语\n• 天然适配单头 LLM 解码，共享对话语境\n• 评测须用 cpWER / tcpWER (含时间窗)",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.3, ha="left")
    draw_arrow(ax, (6.40, 3.70), (6.40, 3.43), color=PALETTE["blue"], lw=1.4)

    # Panel 3: Arrival-Time Sortformer & Powerset DiariZen
    draw_box(ax, 8.70, 0.28, 3.85, 3.12, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3)
    draw_box(ax, 8.82, 2.86, 3.61, 0.44, "3. Sortformer / Powerset 日志融合", fc=PALETTE["teal"], ec=PALETTE["teal"],
             fontsize=7.9, text_color="#FFFFFF")
    draw_box(ax, 8.90, 1.98, 3.45, 0.72,
             "确定性到达排序（Sort Loss）或幂集分割\n轨道 1 = 首次发言者 · 轨道 2 = 次位发言者",
             fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)
    draw_box(ax, 8.90, 0.44, 3.45, 1.38,
             "2025–2026 工业主流方案：\n• Sortformer：以到达先后彻底消解排列歧义，\n  流式 >200× RTF 并直连 Parakeet ASR\n• DiariZen：剪枝 WavLM + 幂集重叠分类\n  + 全局 VBx 聚类消除长会议身份漂移",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.3, ha="left")
    draw_arrow(ax, (10.62, 3.70), (10.62, 3.43), color=PALETTE["teal"], lw=1.4)

    return save_concept_png(fig, FIG_DIR / "fig106_concept_sot_pit_diarization.png")


# ---------------------------------------------------------------------------
# Chapter 6 Concept Diagrams: fig107 .. fig109
# ---------------------------------------------------------------------------

def make_fig107_concept_ar_vs_cfm_maskgct() -> Path:
    fig, ax = setup_canvas((12.8, 5.1), (0, 12.8), (0, 5.1),
                           "现代零样本语音合成三大架构范式对比：AR 编解码 LM · 非自回归 OT-CFM · 掩码生成 MaskGCT")

    cols = [
        (0.22, "范式 A：AR 语义 LM + 因果流匹配", "CosyVoice 2/3 · Qwen3-TTS", PALETTE["blue"], TINTS["blue"],
         [("文本 + 3s 音色提示", TINTS["white"]),
          ("自回归 LLM 生成语义码\n(25 Hz FSQ / 12.5 Hz 多码本)", TINTS["blue"]),
          ("块感知因果 OT-CFM 或\n因果卷积 Code2Wav 解码", TINTS["teal"])],
         "优势：韵律自然、支持极低延迟流式首包\n  (Qwen3-TTS ~97 ms / CosyVoice ~150 ms)\n风险：曝光偏差偶发复读/漏字，需 RAS/RL"),
        (4.46, "范式 B：非自回归 OT-CFM DiT", "F5-TTS · E2-TTS · ZipVoice", PALETTE["teal"], TINTS["teal"],
         [("参考梅尔谱 + 掩码空白区\n拼接填充字符序列 (ConvNeXt)", TINTS["white"]),
          ("双向 DiT / Zipformer\n直线速度场 ODE (10～32 步)", TINTS["teal"]),
          ("Sway Sampling + CFG (w≈2)\n→ Vocos / BigVGAN 声码器", TINTS["ochre"])],
         "优势：零自回归复读循环、并行推理极快\n  (ZipVoice 去 CFG 蒸馏加速 30×)\n风险：须先定总时长；跨块流式衔接较难"),
        (8.70, "范式 C：非自回归掩码生成 (MaskGCT)", "MaskGCT · SoundStorm 演进", PALETTE["plum"], TINTS["plum"],
         [("阶段 1 (T2S)：文本 + 提示语义\n→ 迭代去掩码预测全句语义码", TINTS["white"]),
          ("阶段 2 (S2A)：语义码 + 提示声学\n→ 逐层迭代去掩码补全多级声学码", TINTS["plum"]),
          ("余弦置信度调度 (10～25 步)\n→ 神经 Codec 解码为波形", TINTS["ochre"])],
         "优势：无需显式音素时长对齐器，\n  双向全局上下文建模韵律与音色极稳\n风险：默认整句生成，流式首包延迟偏高"),
    ]

    for cx, title, rep, ec, fc, steps, foot in cols:
        draw_box(ax, cx, 0.25, 3.88, 4.55, "", fc=fc, ec=ec, lw=1.35, rounding=0.12)
        draw_box(ax, cx + 0.10, 4.18, 3.68, 0.52, f"{title}\n代表：{rep}", fc=ec, ec=ec,
                 fontsize=7.7, text_color="#FFFFFF", rounding=0.07)
        ys = [3.34, 2.40, 1.46]
        for idx, (stxt, sfc) in enumerate(steps):
            draw_box(ax, cx + 0.16, ys[idx], 3.56, 0.66, stxt, fc=sfc, ec=ec, lw=0.95, fontsize=7.4)
            if idx < len(steps) - 1:
                draw_arrow(ax, (cx + 1.94, ys[idx] - 0.02), (cx + 1.94, ys[idx + 1] + 0.68), color=ec, lw=1.3)
        draw_box(ax, cx + 0.14, 0.38, 3.60, 0.90, foot, fc=PALETTE["bg"], ec=PALETTE["line"], lw=0.85,
                 fontsize=7.2, ha="left")

    return save_concept_png(fig, FIG_DIR / "fig107_concept_ar_vs_cfm_maskgct.png")


def make_fig108_concept_pre_tts_text_hygiene() -> Path:
    fig, ax = setup_canvas((12.8, 4.6), (0, 12.8), (0, 4.6),
                           "面向实时发声的 Pre-TTS 文本卫生管线（抑制 Markdown 朗读失真与多音字误读）")

    # Input raw LLM text box (counterexample)
    draw_box(ax, 0.20, 1.55, 2.35, 2.65, "", fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3)
    draw_box(ax, 0.28, 3.68, 2.19, 0.44, "原始 LLM 书面输出", fc=PALETTE["rust"], ec=PALETTE["rust"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(1.37, 2.58,
            "直接送 TTS 会触发灾难：\n• `**重点**` 读出星号\n• `$1.5k` 读成字母\n• `https://...` 逐字拼\n• `银行行长` 误读 xíng\n• 表格 `|---|` 卡顿静音",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.38)

    # Gate 1: Decoding-time logits masking
    draw_box(ax, 2.95, 1.55, 2.25, 2.65, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3)
    draw_box(ax, 3.03, 3.68, 2.09, 0.44, "1. 解码期禁词掩码", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(4.07, 2.58,
            "forbidden_tokens 约束\n(MiniCPM-o 4.5 / vLLM)\n\n采样前令视觉符号\n`* # ` | [ ]` 的 logit = -∞\n\n或采用口语偏好对齐\n(Ready-to-Speak FaST)",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.36)

    # Gate 2: Text Normalization (NSW verbalization)
    draw_box(ax, 5.60, 1.55, 2.25, 2.65, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3)
    draw_box(ax, 5.68, 3.68, 2.09, 0.44, "2. 非标准词规范化 TN", fc=PALETTE["teal"], ec=PALETTE["teal"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(6.72, 2.58,
            "WFST / WeTextProcessing\n或少样本 PolyNorm：\n\n• `$1.5k` → 一千五百美元\n• `2026/12` → 二零二六年\n• `3.14%` → 百分之三点一四\n• 网址/代码摘要化口播",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.36)

    # Gate 3: G2P & Chinese Polyphone Disambiguation
    draw_box(ax, 8.25, 1.55, 2.20, 2.65, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3)
    draw_box(ax, 8.33, 3.68, 2.04, 0.44, "3. G2P 与多音字消歧", fc=PALETTE["ochre"], ec=PALETTE["ochre"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(9.35, 2.58,
            "语境消歧 (g2pW / LLM)：\n• 银行 → yín háng\n• 步行 → bù xíng\n• 行长 → háng zhǎng\n\n支持行内拼音覆写：\n`[háng][zhǎng]`\n(CosyVoice 3 / IndexTTS)",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.36)

    # Gate 4: Streaming Phrase Buffer
    draw_box(ax, 10.82, 1.55, 1.78, 2.65, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.3)
    draw_box(ax, 10.90, 3.68, 1.62, 0.44, "4. 流式韵律分句", fc=PALETTE["plum"], ec=PALETTE["plum"],
             fontsize=7.7, text_color="#FFFFFF")
    ax.text(11.71, 2.58,
            "首句短切保低 TTFA\n(8～15 字触发生音)\n\n后续按逗号/句号\n语义完整块流式送入\nTalker / TTS 声码器",
            ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.38)

    for x0, x1, col in [
        (2.58, 2.92, PALETTE["rust"]),
        (5.23, 5.57, PALETTE["blue"]),
        (7.88, 8.22, PALETTE["teal"]),
        (10.48, 10.79, PALETTE["ochre"]),
    ]:
        draw_arrow(ax, (x0, 2.85), (x1, 2.85), color=col, lw=1.5)

    draw_box(ax, 0.20, 0.25, 12.40, 0.96,
             "双向对称边界警示：语音 Agent 的大部分“听感笨拙”不在声学模型，而在文本边界——ASR 侧需 Post-ASR ITN 还原书面符号供 LLM 推理，\n"
             "TTS 侧则必须逆向执行 Pre-TTS 文本卫生（禁词掩码 → TN 展平 → 多音字消歧 → 流式短句切分），防止书面符号污染音频缓冲。",
             fc="#FAF8F3", ec=PALETTE["slate"], lw=1.0, fontsize=7.7, ha="left")

    return save_concept_png(fig, FIG_DIR / "fig108_concept_pre_tts_text_hygiene.png")


def make_fig109_concept_podcast_dialogue_prosody() -> Path:
    fig, ax = setup_canvas((12.8, 4.9), (0, 12.8), (0, 4.9),
                           "多说话人长时播客与对话式合成架构（上下文韵律继承 · 非语言词元 · 零漂移长程建模）")

    # Top: Multi-turn dialogue script with tags
    draw_box(ax, 0.25, 3.56, 12.30, 1.02, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.2)
    ax.text(0.45, 4.35, "输入结构化对话剧本（含说话人身份、情绪副语言与重叠提示）：", fontsize=8.0, color=PALETTE["blue"])
    draw_box(ax, 0.45, 3.70, 3.75, 0.48, "[S1 冷静] 你听说那个 6.25 Hz 编解码器了吗？", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.4)
    draw_box(ax, 4.40, 3.70, 4.10, 0.48, "[S2 惊喜] (laughs) 听说了！延迟才 160 毫秒，真离谱！", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.4)
    draw_box(ax, 8.70, 3.70, 3.65, 0.48, "[S1 接话] (sighs) 但声调细节还是得靠流匹配补齐。", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.4)

    # Middle: Context-Aware Dual-Speaker Engine
    draw_box(ax, 0.25, 1.38, 3.65, 1.85,
             "1. 跨轮次声学-文本联合历史\n(Sesame CSM / Dia / VibeVoice)\n\n同时缓存前序轮次的\n(文本词元 + 真实/已生成声学码)\n使下一轮语速、停顿、情绪与\n笑声回响自然承接上一轮语境",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.25, fontsize=7.4, ha="left")

    draw_box(ax, 4.28, 1.38, 4.15, 1.85,
             "2. 超低帧率长程主干 + 局部解码器\n• VibeVoice-1.5B：7.5 Hz 连续语义/声学\n  分词器 + Next-Token Diffusion（支持 90 分钟）\n• Sesame CSM-1B：Llama 主干 + Depth 子网\n  (Mimi 12.5 Hz RVQ)\n• Dia-1.6B：编解码器直生 [S1]/[S2] + 非语言事件",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, fontsize=7.3, ha="left")

    draw_box(ax, 8.80, 1.38, 3.75, 1.85,
             "3. 说话人解耦与轮次无缝拼接\n• 固定每人音色锚点嵌入（防长播客\n  中 [S1] 与 [S2] 音色相互串扰）\n• 显式建模 150～350 ms 轮次间隙、\n  吸气换气声与轻度插话重叠\n• 30 ms 交叉淡化消除块边界咔哒声",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.25, fontsize=7.3, ha="left")

    draw_arrow(ax, (2.08, 3.53), (2.08, 3.26), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (6.35, 3.53), (6.35, 3.26), color=PALETTE["ochre"], lw=1.4)
    draw_arrow(ax, (10.68, 3.53), (10.68, 3.26), color=PALETTE["plum"], lw=1.4)
    draw_arrow(ax, (3.93, 2.30), (4.25, 2.30), color=PALETTE["ink"], lw=1.4)
    draw_arrow(ax, (8.46, 2.30), (8.77, 2.30), color=PALETTE["ink"], lw=1.4)

    # Bottom waveform dialogue timeline ribbon
    draw_box(ax, 0.25, 0.25, 12.30, 0.85, "", fc="#FAF8F3", ec=PALETTE["slate"], lw=1.0)
    ax.text(0.45, 0.85, "输出多轮自然对话波形时间轴：", fontsize=7.8, color=PALETTE["ink"])
    draw_box(ax, 2.95, 0.38, 2.90, 0.44, "S1 发声 (F0 平稳)", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.3)
    draw_box(ax, 5.92, 0.38, 0.90, 0.44, "笑声重叠", fc=TINTS["ochre"], ec=PALETTE["ochre"], fontsize=7.0)
    draw_box(ax, 6.88, 0.38, 2.85, 0.44, "S2 发声 (F0 上扬兴奋)", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.3)
    draw_box(ax, 9.80, 0.38, 0.65, 0.44, "叹气", fc=TINTS["plum"], ec=PALETTE["plum"], fontsize=7.0)
    draw_box(ax, 10.50, 0.38, 1.88, 0.44, "S1 接续回应", fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.3)

    return save_concept_png(fig, FIG_DIR / "fig109_concept_podcast_dialogue_prosody.png")


# ---------------------------------------------------------------------------
# Chapter 7 Concept Diagrams: fig110 .. fig112
# ---------------------------------------------------------------------------

def make_fig110_concept_lalm_caption_aqa() -> Path:
    fig, ax = setup_canvas((12.8, 4.9), (0, 12.8), (0, 4.9),
                           "通用音频理解大模型 (LALM) 统一架构：语音 + 音乐 + 环境音联合编码与多任务指令空间")

    # Left: Heterogeneous Acoustic Inputs
    draw_box(ax, 0.22, 3.22, 2.25, 1.15, "人类语音 S\n内容 · 语调 · 情绪 · 声纹\n(16 kHz / 长达 10 分钟)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.4)
    draw_box(ax, 0.22, 1.86, 2.25, 1.15, "环境声学事件 E\n警笛 · 雨声 · 撞击 · 空间方位\n(AudioSet / AudioCaps)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.4)
    draw_box(ax, 0.22, 0.50, 2.25, 1.15, "音乐与歌声 M\n和弦 · 节拍 · 乐器 · 曲式\n(RUL-MuchoMusic / MMAR)",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.4)

    # Middle-Left: Dual vs Unified Audio Encoder
    draw_box(ax, 2.95, 0.50, 2.75, 3.87, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.3)
    draw_box(ax, 3.05, 3.82, 2.55, 0.45, "声学编码器（两代演进）", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=8.0, text_color="#FFFFFF")
    draw_box(ax, 3.12, 2.28, 2.41, 1.36,
             "双塔互补 (SALMONN 范式)\n• Whisper（强语音内容）\n• BEATs / CLAP（强音效音乐）\n帧级特征拼接，消除“只听人声\n听不见警笛”的语音偏置",
             fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.2, ha="left")
    draw_box(ax, 3.12, 0.68, 2.41, 1.42,
             "统一全声学编码器 (2025–2026)\n• AF-Whisper (Audio Flamingo 3)\n• AuT (Qwen3-Omni, 12.5 Hz)\n单塔联合预训练覆盖 S ∪ E ∪ M，\n支持滑动长窗口 (>10 min 音频)",
             fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.2, ha="left")

    # Middle: Projector & LLM Backbone
    draw_box(ax, 6.18, 1.42, 1.68, 2.15,
             "保序投影器\n\n帧拼接 MLP 或\n步长卷积\n(12.5～25 Hz)\n\n保留精确时序\n供多步定位",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.25, fontsize=7.4)

    draw_box(ax, 8.32, 0.72, 2.08, 3.55, "", fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.35)
    draw_box(ax, 8.40, 3.74, 1.92, 0.44, "通用指令 LLM 主干", fc=PALETTE["plum"], ec=PALETTE["plum"],
             fontsize=7.9, text_color="#FFFFFF")
    ax.text(9.36, 2.20, "Qwen2.5 / Qwen3 /\nLlama-3 (7B～32B)\n\n统一多任务对话模板：\n<audio> 音频嵌入\n+ 用户自然语言问题\n→ 直接回答或\n  <think> 声学推理",
            ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], linespacing=1.38)

    # Right: Four downstream capabilities
    outs = [
        (3.55, "音频描述 (AAC)\n细粒度声学事件叙事", TINTS["teal"], PALETTE["teal"]),
        (2.58, "音频问答 (AQA)\nMMAU / MMAR 多跳推理", TINTS["blue"], PALETTE["blue"]),
        (1.61, "情感与副语言 (SER)\n反语 · 情绪 · 说话人状态", TINTS["rust"], PALETTE["rust"]),
        (0.64, "时间定位与语音对话\n起止时间戳 · 多轮追问", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for oy, otxt, ofc, oec in outs:
        draw_box(ax, 10.82, oy, 1.78, 0.78, otxt, fc=ofc, ec=oec, lw=1.05, fontsize=7.2)
        draw_arrow(ax, (10.43, 2.48), (10.79, oy + 0.39), color=oec, lw=1.2)

    for y_in in (3.80, 2.44, 1.08):
        draw_arrow(ax, (2.50, y_in), (2.92, y_in), color=PALETTE["slate"], lw=1.3)
    draw_arrow(ax, (5.73, 2.48), (6.15, 2.48), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (7.89, 2.48), (8.29, 2.48), color=PALETTE["ochre"], lw=1.5)

    return save_concept_png(fig, FIG_DIR / "fig110_concept_lalm_caption_aqa.png")


def make_fig111_concept_inverted_scaling_mgrd() -> Path:
    fig, ax = setup_canvas((12.8, 5.2), (0, 12.8), (0, 5.2),
                           "音频思维链倒置缩放病灶诊断 vs. Step-Audio-R1 MGRD 模态锚定蒸馏（arXiv:2511.15848）")

    # Top Failure Branch: Inverted Scaling (STT - Semantic-based Text Think)
    draw_box(ax, 0.22, 2.86, 12.36, 2.00, "", fc="#FDF5F3", ec=PALETTE["rust"], lw=1.35, ls="--", rounding=0.12)
    draw_box(ax, 0.36, 4.34, 4.65, 0.42, "病灶分支：纯文本替代思考 STT（触发倒置缩放：思考越长错得越多）",
             fc=PALETTE["rust"], ec=PALETTE["rust"], fontsize=7.9, text_color="#FFFFFF")

    draw_box(ax, 0.40, 3.06, 1.85, 1.08, "原始音频 X_audio\n含细微声学线索\n(降调反语/小调和弦)", fc="#FFFFFF", ec=PALETTE["slate"], fontsize=7.2)
    draw_box(ax, 2.75, 3.06, 2.35, 1.08, "步骤 1：草率文字化\n在 <think> 开头凭文本先验\n虚构一段粗糙转写/标签", fc="#FFFFFF", ec=PALETTE["rust"], fontsize=7.2)
    draw_box(ax, 5.60, 3.06, 2.95, 1.08, "步骤 2：注意力脱离音频\n长链自回归不断强化前文假定，\n音频前缀注意力衰减至 <10%", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.2)
    draw_box(ax, 9.05, 3.06, 3.30, 1.08, "后果：自信输出错误结论\nBig-Bench Audio 仅 59.1%\n且增加 <think> 预算反而持续掉分！",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, fontsize=7.3, text_color=PALETTE["rust"])

    draw_arrow(ax, (2.28, 3.60), (2.72, 3.60), color=PALETTE["rust"], lw=1.4)
    draw_arrow(ax, (5.13, 3.60), (5.57, 3.60), color=PALETTE["rust"], lw=1.4)
    draw_arrow(ax, (8.58, 3.60), (9.02, 3.60), color=PALETTE["rust"], lw=1.4)

    # Bottom Solution Branch: MGRD (Modality-Grounded Reasoning Distillation -> ATT)
    draw_box(ax, 0.22, 0.28, 12.36, 2.32, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.4, rounding=0.12)
    draw_box(ax, 0.36, 2.08, 5.45, 0.42, "解方闭环：MGRD 模态锚定推理蒸馏 → 声学驱动思考 ATT（正缩放恢复）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=7.9, text_color="#FFFFFF")

    draw_box(ax, 0.40, 0.50, 2.20, 1.36,
             "Stage 0 冷启动 SFT\nQwen2-Audio (12.5 Hz)\n+ Qwen2.5-32B 主干\n学会输出结构化\n<think> 声学证据链",
             fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.2)
    draw_box(ax, 3.02, 0.50, 2.65, 1.36,
             "Stage 1 自蒸馏候选筛选\n多路采样 G 条推理轨迹，仅保留：\n① 最终答案正确 y_ans = y*\n② 思维链显式引用物理声学特征\n   (音高/频谱纹理/节奏/声景变化)",
             fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.1, ha="left")
    draw_box(ax, 6.08, 0.50, 3.30, 1.36,
             "Stage 2 迭代 SFT + GRPO 强化\n复合奖励 R = r_correct\n  + λ·r_acoustic_grounding + r_format\n• r_acoustic 奖励真声学引用\n• r_format 严防多轮 RL 长度坍塌",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], fontsize=7.1, ha="left")
    draw_box(ax, 9.78, 0.50, 2.58, 1.36,
             "成果：Step-Audio-R1\n• 五项均值 68.3% → 83.6%\n• Big-Bench Audio 98.7%\n• 越长思考越准（正缩放）\n  开源模型逼近 Gemini 3 Pro",
             fc="#FFFFFF", ec=PALETTE["teal"], lw=1.35, fontsize=7.3, text_color=PALETTE["teal"])

    draw_arrow(ax, (2.63, 1.18), (2.99, 1.18), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (5.70, 1.18), (6.05, 1.18), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (9.41, 1.18), (9.75, 1.18), color=PALETTE["teal"], lw=1.5)
    # Iteration feedback loop from Stage 2 back to Stage 1
    draw_arrow(ax, (7.73, 1.88), (4.60, 1.88), color=PALETTE["ochre"], lw=1.4, ls="--", rad=0.12)
    ax.text(7.55, 2.26, "外层迭代 M 轮自蒸馏（ATT 强化）", ha="center", fontsize=7.3, color=PALETTE["ochre"])

    return save_concept_png(fig, FIG_DIR / "fig111_concept_inverted_scaling_mgrd.png")


def make_fig112_concept_audio_sae_patching() -> Path:
    fig, ax = setup_canvas((12.8, 4.9), (0, 12.8), (0, 4.9),
                           "音频与语音大模型的机理可解释性三大原语：逐层探测 · 激活因果修补 · 音频 SAE 特征干预")

    # Panel 1: Layer-wise probing & Logit Lens
    draw_box(ax, 0.22, 0.30, 3.85, 4.25, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.3, rounding=0.12)
    draw_box(ax, 0.34, 4.00, 3.61, 0.45, "(a) 逐层表征探测与 Logit Lens", fc=PALETTE["blue"], ec=PALETTE["blue"],
             fontsize=8.0, text_color="#FFFFFF")
    layers_info = [
        (3.18, "深层 ℓ=9..12：语义/情感/意图", TINTS["plum"], PALETTE["plum"]),
        (2.38, "中层 ℓ=5..8：音素/词界/韵律", TINTS["teal"], PALETTE["teal"]),
        (1.58, "浅层 ℓ=1..4：频谱/基频/音色", TINTS["ochre"], PALETTE["ochre"]),
    ]
    for ly, ltxt, lfc, lec in layers_info:
        draw_box(ax, 0.48, ly, 3.32, 0.58, ltxt, fc=lfc, ec=lec, lw=0.95, fontsize=7.5)
    draw_arrow(ax, (2.14, 2.18), (2.14, 2.36), color=PALETTE["ink"], lw=1.2)
    draw_arrow(ax, (2.14, 2.98), (2.14, 3.16), color=PALETTE["ink"], lw=1.2)
    draw_box(ax, 0.48, 0.48, 3.32, 0.90,
             "作用：定位特征形成深度；\nLoRA 微调 Whisper 做 SER 时\n呈现“浅层不变、高层特化”现象\n(arXiv:2509.08454)",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.2, ha="left")

    # Panel 2: Activation Patching / Causal Mediation
    draw_box(ax, 4.46, 0.30, 3.88, 4.25, "", fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.3, rounding=0.12)
    draw_box(ax, 4.58, 4.00, 3.64, 0.45, "(b) 激活因果修补 (Activation Patching)", fc=PALETTE["ochre"], ec=PALETTE["ochre"],
             fontsize=8.0, text_color="#FFFFFF")
    draw_box(ax, 4.66, 3.06, 1.56, 0.72, "洁净运行\nClean Audio\n激活 h_clean^(ℓ)", fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.2)
    draw_box(ax, 6.56, 3.06, 1.56, 0.72, "扰动/静音运行\nCorrupt Audio\n激活 h_corrupt^(ℓ)", fc=TINTS["rust"], ec=PALETTE["rust"], fontsize=7.2)
    draw_arrow(ax, (6.25, 3.42), (6.53, 3.42), color=PALETTE["rust"], lw=1.6)
    ax.text(6.39, 3.62, "覆写", ha="center", fontsize=7.0, color=PALETTE["rust"])
    draw_box(ax, 4.66, 1.98, 3.46, 0.80,
             "精确因果度量：ΔLogit = Logit(patched) - Logit(corrupt)\n锁定驱动幻觉复读或听觉注意力失焦的关键层/头\n(LatentLens / Beyond Transcription 2508.15882)",
             fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.1)
    draw_arrow(ax, (6.40, 3.04), (6.40, 2.81), color=PALETTE["ochre"], lw=1.3)
    draw_box(ax, 4.66, 0.48, 3.46, 1.24,
             "关键发现：\n• 声音事件幻觉并非总因注意力漏看音频，\n  即使交叉注意力对准音频帧，语义投影\n  仍可能被文本先验劫持\n• 可对比指令构造免训练注意力导向向量",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.2, ha="left")

    # Panel 3: Sparse Autoencoder (AudioSAE) & Steering
    draw_box(ax, 8.70, 0.30, 3.88, 4.25, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, rounding=0.12)
    draw_box(ax, 8.82, 4.00, 3.64, 0.45, "(c) 音频稀疏自编码器 (AudioSAE) 干预", fc=PALETTE["teal"], ec=PALETTE["teal"],
             fontsize=8.0, text_color="#FFFFFF")
    draw_box(ax, 8.92, 3.16, 1.02, 0.60, "多义隐态\nh ∈ R^d", fc="#FFFFFF", ec=PALETTE["slate"], fontsize=7.2)
    draw_box(ax, 10.18, 3.04, 1.18, 0.84, "超完备稀疏潜码\nf = TopK(W_e h)\nd_sae >> d", fc=TINTS["plum"], ec=PALETTE["plum"], fontsize=7.0)
    draw_box(ax, 11.60, 3.16, 0.86, 0.60, "重建\nĥ = W_d f", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.1)
    draw_arrow(ax, (9.96, 3.46), (10.16, 3.46), color=PALETTE["plum"], lw=1.2)
    draw_arrow(ax, (11.38, 3.46), (11.58, 3.46), color=PALETTE["teal"], lw=1.2)

    draw_box(ax, 8.92, 1.94, 3.46, 0.90,
             "解缠单义概念特征（部分示例）：\n[f_104: 笑声]  [f_892: 耳语声]  [f_2140: 静音幻觉]\n推理期负向干预：h' = h - α · f_halluc · w_dec",
             fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.1)
    draw_arrow(ax, (10.77, 3.01), (10.77, 2.86), color=PALETTE["plum"], lw=1.2)
    draw_box(ax, 8.92, 0.48, 3.46, 1.24,
             "实证突破 (AudioSAE 2602.05027 / SARSteer)：\n• 零重训压低 Whisper 非语音幻觉 ~70%\n• HuBERT SAE 潜变量与人脑听觉 EEG 显著相关\n• 跨模态安全拒绝引导须配合安全子空间消融",
             fc="#FFFFFF", ec=PALETTE["line"], fontsize=7.2, ha="left")

    return save_concept_png(fig, FIG_DIR / "fig112_concept_audio_sae_patching.png")


# ---------------------------------------------------------------------------
# Chapter 8 Concept Diagrams: fig113 .. fig115
# ---------------------------------------------------------------------------

def make_fig113_concept_adaln_zero_dit() -> Path:
    fig, ax = setup_canvas((12.8, 5.1), (0, 12.8), (0, 5.1),
                           "音频流匹配 Diffusion Transformer (AdaLN-Zero DiT) + REPA 对齐与 Dual-CFG 架构")

    # Left: Conditioning Encoders
    draw_box(ax, 0.22, 3.45, 2.38, 1.22,
             "流时间 τ ∈ [0, 1]\n+ 时长条件 (t_start, t_total)\n→ 正弦嵌入 + MLP\n输出 6 组调制参数 (γ, β, α)",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.3)
    draw_box(ax, 0.22, 1.92, 2.38, 1.25,
             "多模态语义条件 c\n• 文本 / 歌词：T5 / CLAP\n• 视频 / 节拍：SigLIP2 /\n  Synchformer / 和弦轨\n→ 供 Cross-Attn + Dual-CFG",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.3)
    draw_box(ax, 0.22, 0.40, 2.38, 1.22,
             "连续音频潜态 z_τ\n(1-τ)z_0 + τ z_1\n来自 44.1/48 kHz DAC-VAE\n或 DCAE (12.5～25 Hz)\n彻底绕开离散 VQ 失真",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.3)

    # Center: AdaLN-Zero DiT Block internals
    draw_box(ax, 3.18, 0.35, 5.55, 4.35, "", fc=PALETTE["bg"], ec=PALETTE["blue"], lw=1.45, rounding=0.14)
    draw_box(ax, 3.35, 4.18, 5.20, 0.42, "AdaLN-Zero DiT 核心计算块（重复 L 层，零初始化门控 α=0）",
             fc=PALETTE["blue"], ec=PALETTE["blue"], fontsize=8.0, text_color="#FFFFFF")

    draw_box(ax, 3.55, 0.56, 4.80, 0.54, "输入潜帧序列 h^(ℓ-1) + 1D RoPE 位置编码", fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.6)
    draw_box(ax, 3.55, 1.32, 4.80, 0.62,
             "① AdaLN(γ₁, β₁) → 多头自注意力 (Self-Attn) → 残差门控 × α₁\n捕捉长达数分钟的曲式与全局声学相干性",
             fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.3)
    draw_box(ax, 3.55, 2.16, 4.80, 0.62,
             "② Cross-Attention（查询=音频潜帧，键/值=文本/视频条件 c）\n推理期分解为 Dual-CFG：v_00 + w_v Δv_vis + w_t Δv_txt",
             fc=TINTS["blue"], ec=PALETTE["blue"], fontsize=7.3)
    draw_box(ax, 3.55, 3.00, 4.80, 0.62,
             "③ AdaLN(γ₂, β₂) → SwiGLU 前馈网 (FFN) → 残差门控 × α₂\n初始 α₁=α₂=0 保证深层 DiT 恒等启动稳定训练",
             fc="#FFFFFF", ec=PALETTE["ochre"], fontsize=7.3)

    draw_arrow(ax, (5.95, 1.12), (5.95, 1.30), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (5.95, 1.96), (5.95, 2.14), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (5.95, 2.80), (5.95, 2.98), color=PALETTE["ink"], lw=1.3)
    draw_arrow(ax, (5.95, 3.64), (5.95, 3.96), color=PALETTE["ink"], lw=1.3)

    # Arrows from left into DiT
    draw_arrow(ax, (2.63, 4.06), (3.52, 3.30), color=PALETTE["ochre"], lw=1.35)
    draw_arrow(ax, (2.63, 3.85), (3.52, 1.62), color=PALETTE["ochre"], lw=1.2, ls="--")
    draw_arrow(ax, (2.63, 2.54), (3.52, 2.47), color=PALETTE["blue"], lw=1.4)
    draw_arrow(ax, (2.63, 1.00), (3.52, 0.83), color=PALETTE["teal"], lw=1.4)

    # Right: Velocity Output & REPA Auxiliary Alignment Branch
    draw_box(ax, 9.25, 2.75, 3.30, 1.92,
             "OT-CFM 速度场输出 v_θ(z_τ, τ, c)\n\n损失：|| v_θ - (z₁ - z₀) ||²\n\n推理：10～25 步 Euler/Midpoint\nODE 积分还原 z₁ → VAE 解码\n44.1/48 kHz 立体声高保真波形",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.3, fontsize=7.4, ha="left")
    draw_arrow(ax, (8.76, 3.65), (9.22, 3.65), color=PALETTE["teal"], lw=1.6)

    draw_box(ax, 9.25, 0.40, 3.30, 2.02,
             "REPA 中间层语义对齐支路（仅训练期）\n(HunyuanVideo-Foley / ACE-Step)\n\n从第 ℓ* 层取出隐态 h^(ℓ*) → 轻量 MLP\n最大化逐帧余弦相似度，对齐冻结教师：\n• MERT / m-HuBERT（音乐与歌声）\n• ATST-Frame（环境音效 Foley）\n收敛提速 5×～10×，防多模态竞争",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, ls="--", fontsize=7.2, ha="left")
    draw_arrow(ax, (8.38, 1.63), (9.22, 1.42), color=PALETTE["rust"], lw=1.4, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig113_concept_adaln_zero_dit.png")


def make_fig114_concept_joint_av_ltx2() -> Path:
    fig, ax = setup_canvas((12.8, 5.1), (0, 12.8), (0, 5.1),
                           "原生联合音视频生成 (JAVG) 双流同步架构：LTX-2 / Ovi 双向耦合与 OmniForcing 流式蒸馏")

    # Left: Prompt & Latent Encoders
    draw_box(ax, 0.22, 3.35, 2.15, 1.20, "文本剧本与声画提示\n台词 · 动作 · 环境音\n→ LLM / T5 编码器",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.2, fontsize=7.4)
    draw_box(ax, 0.22, 1.90, 2.15, 1.18, "视频时空噪声潜态\nz_V(τ) ∈ R^{T_v×H×W×C}\n(3D 因果 Video VAE)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.3)
    draw_box(ax, 0.22, 0.45, 2.15, 1.18, "音频时间噪声潜态\nz_A(τ) ∈ R^{T_a×D_a}\n(1D Stereo Audio VAE)",
             fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2, fontsize=7.3)

    # Center: Twin-Stream Bidirectional Joint AV DiT (Ovi / LTX-2)
    draw_box(ax, 2.82, 0.38, 5.65, 4.25, "", fc=PALETTE["bg"], ec=PALETTE["plum"], lw=1.4, rounding=0.14)
    draw_box(ax, 2.98, 4.10, 5.33, 0.42, "同步联合音视频 DiT 主干（单次去噪同时演化画面像素与声波）",
             fc=PALETTE["plum"], ec=PALETTE["plum"], fontsize=8.0, text_color="#FFFFFF")

    # Video Stream Tower (Top)
    draw_box(ax, 3.05, 2.75, 5.18, 1.12, "", fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2)
    ax.text(5.64, 3.64, "视频 DiT 支路（时空自注意力 + 3D 缩放 RoPE）", ha="center", fontsize=7.9, color=PALETTE["blue"])
    draw_box(ax, 3.22, 2.88, 2.25, 0.56, "视频块 V_1 .. V_K\n24 fps 唇动与物理碰撞", fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.2)
    draw_box(ax, 5.75, 2.88, 2.30, 0.56, "V ← A 跨模态注意力\n用声学瞬态约束唇形/手部", fc="#FFFFFF", ec=PALETTE["blue"], fontsize=7.2)

    # Bidirectional Sync Bridge in the middle
    draw_box(ax, 3.45, 1.88, 4.38, 0.62,
             "双向块级交叉注意力 + 物理时间轴 Scaled-RoPE 对齐\n确保 Δt 落入人耳不可察觉窗 [-125, +45 ms]（唇音/撞击精准咬合）",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.15, fontsize=7.2)
    draw_arrow(ax, (4.45, 2.73), (4.45, 2.52), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (6.85, 2.52), (6.85, 2.73), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (4.45, 1.66), (4.45, 1.86), color=PALETTE["ochre"], lw=1.5)
    draw_arrow(ax, (6.85, 1.86), (6.85, 1.66), color=PALETTE["ochre"], lw=1.5)

    # Audio Stream Tower (Bottom)
    draw_box(ax, 3.05, 0.55, 5.18, 1.12, "", fc=TINTS["teal"], ec=PALETTE["teal"], lw=1.2)
    ax.text(5.64, 1.44, "音频 DiT 支路（时间自注意力 + 物理时钟对齐）", ha="center", fontsize=7.9, color=PALETTE["teal"])
    draw_box(ax, 3.22, 0.68, 2.25, 0.56, "音频块 A_1 .. A_K\n25 Hz 对白/拟音/环境声", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)
    draw_box(ax, 5.75, 0.68, 2.30, 0.56, "A ← V 跨模态注意力\n用画面视觉物体驱动声音", fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)

    draw_arrow(ax, (2.40, 3.95), (2.80, 3.45), color=PALETTE["slate"], lw=1.3)
    draw_arrow(ax, (2.40, 2.49), (3.02, 3.16), color=PALETTE["blue"], lw=1.4)
    draw_arrow(ax, (2.40, 1.04), (3.02, 0.96), color=PALETTE["teal"], lw=1.4)

    # Right: Offline High-Res Output vs Streaming OmniForcing Distillation
    draw_box(ax, 8.95, 2.66, 3.60, 1.96,
             "离线高质量双路解码 (LTX-2 / Ovi)\n• 联合两阶段超分 + FP8/NVFP4 量化\n• 同步导出 24 fps 视频 + 48 kHz 音轨\n• 优势：免除后配 V2A 唇音错位\n• 局限：双向全注意力须等整段完成",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=7.3, ha="left")
    draw_box(ax, 8.95, 0.38, 3.60, 2.00,
             "流式自回归蒸馏 (OmniForcing, 2603.11647)\n• 将离线 LTX-2 蒸馏为块因果流式生成器\n• 非对称块因果对齐 + Audio Sink Token\n  (Identity RoPE 锚定长时音色稳定)\n• 单卡实时 ~25 FPS，首块延迟 ~0.7 s",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.25, ls="--", fontsize=7.2, ha="left")

    draw_arrow(ax, (8.50, 3.45), (8.92, 3.60), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (8.50, 1.45), (8.92, 1.40), color=PALETTE["rust"], lw=1.5, ls="--")

    return save_concept_png(fig, FIG_DIR / "fig114_concept_joint_av_ltx2.png")


def make_fig115_concept_sam_audio_dual_stem() -> Path:
    fig, ax = setup_canvas((12.8, 5.2), (0, 12.8), (0, 5.2),
                           "Meta SAM Audio 三模态指令统一音频分离与双轨流匹配架构（arXiv:2512.18099）")

    # Left Column: Mixture + 3 Multimodal Prompts
    draw_box(ax, 0.20, 3.68, 2.45, 1.05,
             "输入混合音轨 (48 kHz)\n→ 冻结 DAC-VAE 编码\nz_mix ∈ R^{T × 128} (25 Hz)",
             fc=TINTS["slate"], ec=PALETTE["slate"], lw=1.25, fontsize=7.3)
    draw_box(ax, 0.20, 2.50, 2.45, 0.96,
             "提示 ① 文本描述 (Text)\n“把背景里敲键盘的声音扣出来”\n→ 冻结 T5-base (Cross-Attn)",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.2, fontsize=7.2)
    draw_box(ax, 0.20, 1.38, 2.45, 0.96,
             "提示 ② 视觉掩码 (Visual)\nSAM 2 追踪目标物体 Masklet\n→ PE-AV 编码 (25 Hz 拼接)",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], lw=1.2, fontsize=7.2)
    draw_box(ax, 0.20, 0.26, 2.45, 0.96,
             "提示 ③ 时间跨度 (Span)\n标注起止时间锚点 [+ / <sil>]\n→ 帧级锚点嵌入 (25 Hz 拼接)",
             fc=TINTS["plum"], ec=PALETTE["plum"], lw=1.2, fontsize=7.2)

    # Center: Dual-Stem Channel Concatenation & Flow-Matching DiT
    draw_box(ax, 3.22, 0.42, 4.90, 4.30, "", fc=PALETTE["bg"], ec=PALETTE["teal"], lw=1.45, rounding=0.14)
    draw_box(ax, 3.36, 4.20, 4.62, 0.42, "SAM Audio 双轨流匹配 DiT（Small 500M / Base 1B / Large 3B）",
             fc=PALETTE["teal"], ec=PALETTE["teal"], fontsize=7.8, text_color="#FFFFFF")

    draw_box(ax, 3.45, 3.06, 4.44, 0.94,
             "通道维拼接输入（25 Hz 严格帧对齐）：\n[ 噪声双轨 x_τ (256d)  ||  z_mix (128d)  ||  c_vis  ||  c_span ]\n其中目标潜态定义为 x₁ = [ z_target (128d)  ||  z_residual (128d) ]",
             fc="#FFFFFF", ec=PALETTE["teal"], fontsize=7.2)

    draw_box(ax, 3.45, 1.72, 4.44, 1.10,
             "12 / 16 / 22 层 DiT 演化（16 步二阶 Midpoint ODE + CFG）\n• T5 文本经每层专属 Cross-Attention 注入\n• 时间步 MLP + 层级深度偏置调制 AdaLN\n• 训练期早中层挂接 AED 教师辅助对齐损失 L_aux",
             fc=TINTS["teal"], ec=PALETTE["teal"], fontsize=7.2, ha="left")

    draw_box(ax, 3.45, 0.62, 4.44, 0.88,
             "为何必须联合预测 [目标轨 || 残余轨]（256 维）？\n强迫模型满足能量守恒 z_tgt + z_res ≈ z_mix，从结构上抑制\n单轨生成式分离常见的“幻觉脑补”与背景声漏入！",
             fc=TINTS["ochre"], ec=PALETTE["ochre"], fontsize=7.2, ha="left")

    draw_arrow(ax, (5.67, 3.04), (5.67, 2.85), color=PALETTE["teal"], lw=1.4)
    draw_arrow(ax, (2.68, 4.20), (3.42, 3.68), color=PALETTE["slate"], lw=1.35)
    draw_arrow(ax, (2.68, 2.98), (3.42, 2.35), color=PALETTE["blue"], lw=1.35)
    draw_arrow(ax, (2.68, 1.86), (3.42, 3.42), color=PALETTE["ochre"], lw=1.3)
    draw_arrow(ax, (2.68, 0.74), (3.42, 3.22), color=PALETTE["plum"], lw=1.3)

    # Right Column: Dual 48 kHz DAC-VAE Decoders + Best-of-k SAJ Reranking
    draw_box(ax, 8.68, 3.20, 3.88, 1.48,
             "通道切分 → 双路 48 kHz DAC-VAE 解码\n• 前 128 维 z_tgt → 独立目标声源 (48 kHz)\n• 后 128 维 z_res → 干净背景残余 (48 kHz)\n（支持一键去噪、人声提取或移除指定音效）",
             fc=TINTS["blue"], ec=PALETTE["blue"], lw=1.25, fontsize=7.3, ha="left")

    draw_box(ax, 8.68, 0.42, 3.88, 2.38,
             "测试期 Best-of-k 重排（默认 k = 8 候选）\n\n并行采样 k 组随机初值 x_0 → 16 步 ODE\n↓ 送入无参考感知裁判打分：\n  • SAM-Audio-Judge (SAJ) 综合质量分\n  • CLAP / ImageBind 跨模态一致性分\n↓ 选出最高分 (目标轨, 残余轨) 对输出\n\n以并行算力换取困难混叠场景的稳定上限",
             fc=TINTS["rust"], ec=PALETTE["rust"], lw=1.3, fontsize=7.3, ha="left")

    draw_arrow(ax, (8.15, 2.75), (8.65, 3.80), color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, (10.62, 3.17), (10.62, 2.84), color=PALETTE["rust"], lw=1.5)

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
