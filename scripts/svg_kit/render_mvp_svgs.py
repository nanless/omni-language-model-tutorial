#!/usr/bin/env python3
"""Render the 8 golden MVP vector SVG diagrams into figures/svg/.

Uses the declarative warm-paper layout engine in scripts/svg_kit/layouts.py
(zero raw hand-tuned XML coordinate collisions) and runs strict XML
well-formedness + bounding-box self-checks on every output file.

Usage (from repository root):
    python3 scripts/svg_kit/render_mvp_svgs.py
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.svg_kit.layouts import (
    PALETTE,
    SEMANTIC,
    CompareColumn,
    CompareSplit,
    GraphEdge,
    GraphNode,
    NodeGraph,
    PipelineFlow,
    PipelineStage,
    SvgCanvas,
    _fmt,
    color_token,
    estimate_text_width,
    svg_badge,
    svg_bars,
    svg_grid_cells,
    svg_polyline,
    svg_wave,
    validate_svg_xml,
)

OUT_DIR = ROOT / "figures" / "svg"


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_overview_roadmap.svg — Global Knowledge Relay Map
# ---------------------------------------------------------------------------

def build_overview_roadmap() -> tuple[str, SvgCanvas]:
    nodes = [
        # Column 0: Foundations
        GraphNode(
            "ch00",
            "第 0 章 · 信号与数学基石",
            "采样量化 · 短时频谱与梅尔谱 · 因果卷积 · 注意力与位置编码",
            col=0,
            color="teal",
            badge="关卡 1A / 1B",
        ),
        GraphNode(
            "ch01",
            "第 1 章 · 问题与六大范式",
            "声波与文字速率鸿沟 · 级联延迟失真 · 六类端到端全模态架构",
            col=0,
            color="teal",
            badge="入口导航",
        ),
        GraphNode(
            "ch02",
            "第 2 章 · 声学前端与自监督",
            "自监督编码器（Whisper/HuBERT）与跨模态保序投影",
            col=0,
            color="teal",
            badge="50 → 12.5 Hz",
        ),
        # Column 1: Core Representations & Listen/Speak/Omni
        GraphNode(
            "ch03",
            "第 3 章 · 神经编解码器",
            "单码本/残差/网格离散压缩（VQ/RVQ/FSQ）与流式波形还原",
            col=1,
            color="amber",
            badge="关卡 2a",
        ),
        GraphNode(
            "ch04_05",
            "第 4～5 章 · 听清与说好",
            "语音识别与同声传译 · 流匹配语音合成与零样本音色克隆",
            col=1,
            color="amber",
            badge="关卡 2b",
        ),
        GraphNode(
            "ch06",
            "第 6 章 · 多流全模态主干",
            "多码本错位并行 · 思考/发声双脑解耦 · 线性与全注意力混合主干",
            col=1,
            color="amber",
            badge="核心骨架",
        ),
        # Column 2: Understanding, Full-Duplex & Post-Training
        GraphNode(
            "ch07_08",
            "第 7～8 章 · 理解与音画生成",
            "情绪反讽推理与幻觉定位 · 扩散音乐生成与原生音视频同步",
            col=2,
            color="indigo",
            badge="理解 + 生成",
        ),
        GraphNode(
            "ch09_10",
            "第 9～10 章 · 全双工与语音智能体",
            "边听边说五态打断状态机 · 实时通话/回声消除与单分钟成本核算",
            col=2,
            color="green",
            badge="实时工程",
        ),
        GraphNode(
            "ch11_13",
            "第 11～13 章 · 数据与强化学习对齐",
            "野生音频清洗与防遗忘微调 · 离线偏好与在线语音强化学习",
            col=2,
            color="red",
            badge="对齐优化",
        ),
        # Column 3: Serving, Sign-Off & Frontier
        GraphNode(
            "ch14",
            "第 14 章 · 流式部署与端侧",
            "首响与解码阶段解耦 · 声码器保护量化 · 手机端侧低延迟部署",
            col=3,
            color="green",
            badge="低延迟上线",
        ),
        GraphNode(
            "ch15_16",
            "第 15～16 章 · 评测与安全合规",
            "四条防失真评测红线 · 伪造定位与抗压缩不可察觉音频水印",
            col=3,
            color="red",
            badge="上线门禁",
        ),
        GraphNode(
            "ch17_20",
            "第 17～20 章 · 四大前沿专题",
            "连续与块扩散模型 · 空间声场阵列 · 数字人具身与临床声学",
            col=3,
            color="indigo",
            badge="关卡 3 扩展",
        ),
    ]
    edges = [
        GraphEdge("ch00", "ch03", color="teal"),
        GraphEdge("ch01", "ch03", color="teal"),
        GraphEdge("ch02", "ch04_05", color="teal"),
        GraphEdge("ch03", "ch06", color="amber"),
        GraphEdge("ch04_05", "ch06", color="amber"),
        GraphEdge("ch03", "ch07_08", color="amber", dashed=True),
        GraphEdge("ch06", "ch07_08", color="indigo"),
        GraphEdge("ch06", "ch09_10", color="green"),
        GraphEdge("ch06", "ch11_13", color="red"),
        GraphEdge("ch07_08", "ch15_16", color="indigo", dashed=True),
        GraphEdge("ch09_10", "ch14", color="green"),
        GraphEdge("ch11_13", "ch14", color="red"),
        GraphEdge("ch11_13", "ch15_16", color="red"),
        GraphEdge("ch07_08", "ch17_20", color="indigo"),
        GraphEdge("ch09_10", "ch17_20", color="green", dashed=True),
    ]
    layout = NodeGraph(
        "全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent",
        nodes,
        edges,
        col_headers=[
            "① 信号与表征底座 (Ch00–02)",
            "② 离散化与全模态主干 (Ch03–06)",
            "③ 理解、双工与对齐 (Ch07–13)",
            "④ 部署、门禁与前沿 (Ch14–20)",
        ],
        subtitle="四列知识流按零先用后定义推进，配合入门实验与附录按需查表",
        legend=[
            ("信号与表征", "teal"),
            ("编解码与主干", "amber"),
            ("理解与前沿", "indigo"),
            ("实时与部署", "green"),
            ("对齐与安全门禁", "red"),
        ],
        footer=(
            "Track A 速览选型（6～8h）：入门实验 → 第 0–1、9–10、14–15 章  |  "
            "Track B 零基础主线（约 6 周）：第 0–16 章 → 端到端实战\n"
            "Track C DSP/LLM 直通（2～4 周）：第 3、5–6、9–14 章按背景补缺  |  "
            "Track D 全栈深研（10～14 周）：Track B ＋ 进阶与第 17–20 章"
        ),
        footer_color="teal",
        width=1140.0,
        col_gap=44.0,
        row_gap=16.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_00a_wave_to_token.svg — Quickstart Wave-to-Token Pipeline
# ---------------------------------------------------------------------------

def _glyph_wave_sample(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    mid = y + h * 0.48
    svg_wave(c, x + 4, mid, w - 8, h * 0.34, cycles=3.2, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.7)
    for k in range(9):
        u = 0.08 + k * 0.105
        sx = x + 4 + u * (w - 8)
        env = math.sin(math.pi * u) ** 0.75
        sy = mid - (h * 0.34) * env * math.sin(2.0 * math.pi * 3.2 * u)
        c.line(sx, mid, sx, sy, stroke=SEMANTIC["red"]["border"], stroke_width=1.0)
        c.circle(sx, sy, 2.6, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=0.7)
    c.text(x + w / 2.0, y + h - 6, "16 kHz · 16-bit PCM", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)


def _glyph_mel_frames(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    shades = ["#E6F4F5", "#B6DCE0", "#5DAAB2", "#0F6A73"]
    pattern = [
        [0, 2, 3, 1, 2, 0],
        [1, 3, 2, 1, 3, 1],
        [3, 2, 1, 2, 1, 2],
        [2, 1, 0, 3, 2, 1],
    ]
    rows, cols = 4, 6
    cw = (w - 10 - (cols - 1) * 3) / cols
    ch = (h - 20 - (rows - 1) * 3) / rows
    svg_grid_cells(
        c, x + 5, y + 2, rows, cols, cw, ch,
        lambda r, col: ("", shades[pattern[r][col]], "#FFFFFF"),
        gap=3.0,
    )
    c.text(x + w / 2.0, y + h - 6, "25 ms 窗 / 10 ms 帧移", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)


def _glyph_rvq_tokens(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    svg_bars(c, x + 8, y + 2, w - 16, h - 18, [0.35, 0.58, 0.80, 1.0], labels=["Q1", "Q2", "Q4", "Q8"], color="indigo")
    c.text(x + w / 2.0, y + h - 4, "12.5 Hz · ~1.1 kbps", size=9.0, fill=SEMANTIC["indigo"]["dark"], anchor="middle", mono=True)


def _glyph_lm_stream(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    toks = [("文", "teal"), ("音1", "indigo"), ("音2", "indigo"), ("文", "teal"), ("音3", "indigo")]
    tw = (w - 12 - 16) / 5.0
    by = y + h * 0.24
    for i, (lbl, col) in enumerate(toks):
        tok = SEMANTIC[col]
        bx = x + 6 + i * (tw + 4)
        c.rect(bx, by, tw, 24, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.1, rx=4)
        c.text(bx + tw / 2.0, by + 12, lbl, size=9.4, fill=tok["dark"], weight=700, anchor="middle")
    c.line(x + 12, by + 35, x + w - 14, by + 35, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.5, arrow_end="amber")
    c.text(x + w / 2.0, y + h - 6, "因果自回归联合预测", size=9.2, fill=SEMANTIC["amber"]["dark"], anchor="middle")


def _glyph_vocoder_out(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    svg_wave(c, x + 4, y + h * 0.36, w - 8, h * 0.26, cycles=4.0, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6)
    bar_y = y + h * 0.68
    c.rect(x + 8, bar_y, (w - 16) * 0.28, 10, fill=SEMANTIC["green"]["fg"], rx=2.5)
    c.text(x + 8 + (w - 16) * 0.31, bar_y + 5, "320 ms 全双工", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700)
    c.rect(x + 8, bar_y + 14, w - 16, 8, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=2)
    c.text(x + w / 2.0, bar_y + 18, "级联 1150 ms", size=8.6, fill=SEMANTIC["red"]["dark"], anchor="middle")


def build_00a_wave_to_token() -> tuple[str, SvgCanvas]:
    stages = [
        PipelineStage(
            "① 连续声波采样",
            "麦克风声压按 16 kHz 离散化为 16-bit 整数流；原始码率 256 kbps，直塞 LLM 序列过长。",
            badge="256 kbps 裸流",
            color="teal",
            arrow_label="分帧",
            glyph_fn=_glyph_wave_sample,
            glyph_h=82.0,
            phase="声学前端域",
        ),
        PipelineStage(
            "② 帧特征与降采样",
            "25 ms 加窗短时傅里叶变换提取 40 维 Log-Mel，再经 2×/8× 因果卷积压低帧率。",
            badge="100 → 12.5 Hz",
            color="teal",
            arrow_label="量化",
            glyph_fn=_glyph_mel_frames,
            glyph_h=82.0,
            phase="声学前端域",
        ),
        PipelineStage(
            "③ 神经离散 Token",
            "经 VQ / RVQ / FSQ 将每帧映射为有限码本索引；压缩 >200× 且保留语调、停顿与音色。",
            badge="压缩 >200×",
            color="indigo",
            arrow_label="建模",
            glyph_fn=_glyph_rvq_tokens,
            glyph_h=82.0,
            phase="编解码与主干域",
        ),
        PipelineStage(
            "④ 全模态 LM 推理",
            "文本 token 与音频 token 在同一 Transformer 中联合预测，跳过传统 ASR→LLM→TTS 信息瓶颈。",
            badge="图文声统一",
            color="amber",
            arrow_label="还原",
            glyph_fn=_glyph_lm_stream,
            glyph_h=82.0,
            phase="编解码与主干域",
        ),
        PipelineStage(
            "⑤ 流式语音输出",
            "因果声码器边吐码边合成\n波形；原生全双工\n首响 320 ms，较传统\n级联 1150 ms 提速 3.59×。",
            badge="TTFA 320 ms",
            color="green",
            glyph_fn=_glyph_vocoder_out,
            glyph_h=82.0,
            phase="实时交互域",
        ),
    ]
    layout = PipelineFlow(
        "声音怎样变成大模型的 Token 并说出口：快速上手全景流水线",
        stages,
        subtitle="对照 first_omni_lab.py 15 分钟零 GPU 首实验，一图串联波形采样、离散压缩到低延迟发声的主干路径",
        footer="实验洞察：将残差级数从 Q=8 降至 Q=1（1.20 → 0.15 kbps），Log-Mel 重建 SNR 由 15.19 跌至 6.86 dB——语义尚存但音色明显发闷。",
        footer_color="green",
        width=1140.0,
        gap=28.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch00_quant_clipping.svg — Ch00 fig168 Quantization & Clipping
# ---------------------------------------------------------------------------

def _glyph_quant_stairs(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    mid_y = y + h * 0.50
    amp = h * 0.36
    # Quantization horizontal levels (8 levels for 3-bit)
    n_lvl = 8
    step_y = (2 * amp) / n_lvl
    for k in range(n_lvl + 1):
        ly = (mid_y - amp) + k * step_y
        c.line(x + 8, ly, x + w - 6, ly, stroke=PALETTE["grid"], stroke_width=0.8)
    c.line(x + 8, mid_y, x + w - 6, mid_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # Continuous sine wave
    pts_cont = []
    pts_step = []
    n_pts = 96
    for i in range(n_pts + 1):
        u = i / n_pts
        val = 0.88 * math.sin(2.0 * math.pi * 1.25 * u)
        px = x + 8 + u * (w - 16)
        pts_cont.append((px, mid_y - val * amp))
        # Mid-riser 3-bit quantizer over [-1, 1]
        q_idx = max(-4, min(3, math.floor((val + 1.0) * 4.0) - 4))
        q_val = (q_idx + 0.5) / 4.0
        qy = mid_y - q_val * amp
        if pts_step:
            pts_step.append((px, pts_step[-1][1]))
        pts_step.append((px, qy))
    svg_polyline(c, pts_cont, stroke=PALETTE["muted"], stroke_width=1.4, dash="4,3")
    svg_polyline(c, pts_step, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0)
    # Delta bracket
    bx = x + w - 28
    c.line(bx, mid_y - step_y, bx, mid_y, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.6)
    c.text(bx - 6, mid_y - step_y / 2.0, "Δ", size=10.5, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end", mono=True)
    c.text(x + 10, y + 10, "虚线=原声波 · 青线=3-bit 阶梯", size=9.4, fill=PALETTE["ink_3"])


def _glyph_quant_sawtooth(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    mid_y = y + h * 0.52
    bound = h * 0.28
    c.line(x + 12, mid_y, x + w - 8, mid_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.line(x + 12, mid_y - bound, x + w - 8, mid_y - bound, stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, dash="4,3")
    c.line(x + 12, mid_y + bound, x + w - 8, mid_y + bound, stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, dash="4,3")
    c.text(x + w - 10, mid_y - bound - 9, "+Δ/2", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)
    c.text(x + w - 10, mid_y + bound + 10, "-Δ/2", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)
    pts_err = []
    n_pts = 140
    for i in range(n_pts + 1):
        u = i / n_pts
        val = 0.88 * math.sin(2.0 * math.pi * 1.25 * u)
        q_idx = max(-4, min(3, math.floor((val + 1.0) * 4.0) - 4))
        q_val = (q_idx + 0.5) / 4.0
        err = (q_val - val) / 0.125  # normalized to [-1, 1]
        err = max(-1.0, min(1.0, err))
        pts_err.append((x + 12 + u * (w - 22), mid_y - err * bound))
    svg_polyline(c, pts_err, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.75)
    c.text(x + 12, y + 10, "e[n] = x̂[n] - x[n] 有界锯齿误差", size=9.4, fill=PALETTE["ink_3"], mono=True)


def _glyph_clipping(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    mid_y = y + h * 0.52
    rail = h * 0.27
    # Safe headroom band
    c.rect(x + 10, mid_y - rail, w - 20, 2 * rail, fill=SEMANTIC["green"]["tint"], stroke="none")
    c.line(x + 10, mid_y, x + w - 10, mid_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.line(x + 10, mid_y - rail, x + w - 10, mid_y - rail, stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, dash="4,3")
    c.line(x + 10, mid_y + rail, x + w - 10, mid_y + rail, stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, dash="4,3")
    c.text(x + w - 12, mid_y - rail - 9, "+Amax 满量程上限", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    pts_raw = []
    pts_clip = []
    n_pts = 110
    for i in range(n_pts + 1):
        u = i / n_pts
        raw_v = 1.48 * math.sin(2.0 * math.pi * 1.25 * u)
        clip_v = max(-1.0, min(1.0, raw_v))
        px = x + 10 + u * (w - 20)
        pts_raw.append((px, mid_y - raw_v * rail))
        pts_clip.append((px, mid_y - clip_v * rail))
    svg_polyline(c, pts_raw, stroke=PALETTE["muted"], stroke_width=1.2, dash="3,3")
    svg_polyline(c, pts_clip, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1)
    c.text(x + 12, y + 10, "超幅峰值被削平 → 产生高频刺耳谐波", size=9.3, fill=SEMANTIC["red"]["dark"], weight=600)


def build_ch00_quant_clipping() -> tuple[str, SvgCanvas]:
    cols = [
        CompareColumn(
            "① 均匀 PCM 量化台阶",
            subtitle="Δ = 2·Amax / 2^B（图中 B = 3 bit）",
            glyph_fn=_glyph_quant_stairs,
            glyph_h=142.0,
            bullets=[
                "把连续声压切分为 2^B 级等距台阶，每个采样点就近四舍五入。",
                "位深 B 每多 1 bit，台阶宽度 Δ 减半，量化噪声功率骤降 4×。",
                "16-bit PCM 共有 65,536 级台阶，理论满幅 SQNR 达 98.09 dB。",
            ],
            badge="+6.02 dB / bit",
            color="teal",
        ),
        CompareColumn(
            "② ±Δ/2 锯齿量化误差",
            subtitle="e[n] ∈ [-Δ/2, +Δ/2]，方差 σ_e² = Δ²/12",
            glyph_fn=_glyph_quant_sawtooth,
            glyph_h=142.0,
            bullets=[
                "正常非过载区间内，量化误差被严格夹在 [-Δ/2, +Δ/2] 之间。",
                "高比特且信号充分变化时，误差近似均匀白噪声，推导得 SQNR ≈ 6.02B + 1.76 dB。",
                "极低音量或低位深（如 B≤4）时锯齿与基音高度相关，会出现明显颗粒感。",
            ],
            badge="均方误差 Δ² / 12",
            color="amber",
        ),
        CompareColumn(
            "③ 过载削波与波峰因数权衡",
            subtitle="真实人声波峰因数 CF ≈ 12–15 dB",
            glyph_fn=_glyph_clipping,
            glyph_h=142.0,
            bullets=[
                "一旦瞬时峰值突破 ±Amax，顶部被硬砍平（Hard Clipping），误差瞬间失控。",
                "削波引入大量高次奇次谐波，远比普通本底量化噪声刺耳且不可逆。",
                "录音与导出须预留 6–12 dB 净空（Headroom），严禁逐句拉满到 0 dBFS。",
            ],
            badge="净空防削波 > 满幅",
            color="red",
        ),
    ]
    layout = CompareSplit(
        "声波均匀量化台阶、±Δ/2 锯齿误差与过载削波对比",
        cols,
        subtitle="为什么 16-bit 录音既要足够位深压低本底台阶噪声，又不能把音量推满到 0 dBFS？三栏几何一眼看透",
        footer="核心公式：满幅正弦波 SQNR = 6.02·B + 1.76 dB；真实人声波峰因数约 12–15 dB，录音须预留净空防削波。",
        footer_color="teal",
        width=1140.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch00_softmax_kl.svg — Ch00 fig169 Cosine -> Softmax -> KL
# ---------------------------------------------------------------------------

def _glyph_cosine(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    ox, oy = x + 36, y + h - 22
    c.line(ox - 10, oy, x + w - 16, oy, stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.line(ox, oy + 8, ox, y + 12, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # Unit circle arc
    arc_r = min(w * 0.44, h * 0.62)
    pts_arc = [
        (ox + arc_r * math.cos(math.radians(a)), oy - arc_r * math.sin(math.radians(a)))
        for a in range(0, 91, 5)
    ]
    svg_polyline(c, pts_arc, stroke=PALETTE["line_strong"], stroke_width=1.1, dash="4,3")
    # Vector a (long, unnormalized) and normalized unit vectors
    v1x, v1y = ox + arc_r * math.cos(math.radians(24)), oy - arc_r * math.sin(math.radians(24))
    v2x, v2y = ox + arc_r * math.cos(math.radians(66)), oy - arc_r * math.sin(math.radians(66))
    c.line(ox, oy, v1x, v1y, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2, arrow_end="teal")
    c.line(ox, oy, v2x, v2y, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.2, arrow_end="indigo")
    c.text(v1x + 8, v1y, "u / ||u||", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)
    c.text(v2x + 6, v2y - 4, "v / ||v||", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, mono=True)
    # Angle θ label
    c.text(ox + arc_r * 0.44, oy - arc_r * 0.38, "θ", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)
    c.text(x + w - 12, y + 16, "cos θ ∈ [-1, 1]", size=9.5, fill=PALETTE["ink_2"], weight=700, anchor="end", mono=True)


def _glyph_softmax_temp(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    # Split left (T=0.5 sharp) vs right (T=2.0 smooth)
    half = (w - 18) / 2.0
    logits = [2.4, 1.0, 0.3, -0.4]
    def sm(vals: list[float], temp: float) -> list[float]:
        m = max(vals)
        ex = [math.exp((v - m) / temp) for v in vals]
        s = sum(ex)
        return [e / s for e in ex]
    p_cold = sm(logits, 0.5)
    p_warm = sm(logits, 2.0)
    c.text(x + half / 2.0, y + 10, "低温 T=0.5（尖锐）", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    svg_bars(c, x + 4, y + 20, half - 8, h - 24, p_cold, labels=["A", "B", "C", "D"], color="red", highlight_idx=0)
    rx = x + half + 18
    c.text(rx + half / 2.0, y + 10, "高温 T=2.0（平缓）", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    svg_bars(c, rx + 4, y + 20, half - 8, h - 24, p_warm, labels=["A", "B", "C", "D"], color="teal")


def _glyph_kl_bimodal(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    base_y = y + h - 18
    amp = h - 38
    c.line(x + 8, base_y, x + w - 8, base_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    pts_p, pts_fwd, pts_rev = [], [], []
    n = 96
    for i in range(n + 1):
        u = i / n
        z = -4.0 + 8.0 * u
        # True bimodal target P(z)
        p = 0.5 * math.exp(-0.5 * ((z + 1.65) / 0.62) ** 2) + 0.5 * math.exp(-0.5 * ((z - 1.65) / 0.62) ** 2)
        # Forward KL Q (mean-seeking wide cover)
        q_fwd = 0.58 * math.exp(-0.5 * (z / 1.85) ** 2)
        # Reverse KL Q (mode-seeking locked to right peak)
        q_rev = 0.92 * math.exp(-0.5 * ((z - 1.65) / 0.58) ** 2)
        px = x + 10 + u * (w - 20)
        pts_p.append((px, base_y - p * amp * 0.92))
        pts_fwd.append((px, base_y - q_fwd * amp * 0.92))
        pts_rev.append((px, base_y - q_rev * amp * 0.92))
    svg_polyline(c, pts_p, stroke=PALETTE["ink"], stroke_width=2.0)
    svg_polyline(c, pts_fwd, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="5,3")
    svg_polyline(c, pts_rev, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.0)
    c.text(x + 12, y + 10, "黑=真实双峰P", size=9.0, fill=PALETTE["ink"], weight=700)
    c.text(x + w * 0.50, y + 10, "橙虚=前向KL(摊平)", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(x + w - 10, y + 10, "紫=反向KL(锁峰)", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")
    c.text(x + w * 0.50, base_y + 10, "低谷处前向KL被迫给高概率 → 产生模糊均值声音", size=8.8, fill=PALETTE["ink_3"], anchor="middle")


def build_ch00_softmax_kl() -> tuple[str, SvgCanvas]:
    stages = [
        PipelineStage(
            "① 余弦相似度与打分 Logits",
            "先除模长把声纹/音素向量投影到单位球面，只比较方向夹角 θ；再乘缩放系数 1/√d 防止点积方差爆炸，送入下一级打分。",
            badge="cos(u,v) ∈ [-1, 1]",
            color="teal",
            arrow_label="减max",
            glyph_fn=_glyph_cosine,
            glyph_h=126.0,
        ),
        PipelineStage(
            "② 数值稳定 Softmax 与温度 T",
            "计算 exp((z_i - z_max)/T) 彻底消除 float16 上溢；低温 T<1 聚焦最高分（易复读），高温 T>1 抬升尾部多样性（易胡言）。",
            badge="z_i - z_max 零上溢",
            color="amber",
            arrow_label="算散度",
            glyph_fn=_glyph_softmax_temp,
            glyph_h=126.0,
        ),
        PipelineStage(
            "③ 前向 KL vs 反向 KL 双峰对比",
            "前向 KL(P||Q)（最大似然/SFT）要求覆盖全部真峰，单模近似被迫跨谷摊平；反向 KL(Q||P)（RL 策略正则）惩罚落在低谷的概率，锁定清晰单峰。",
            badge="KL(P||Q) ≠ KL(Q||P)",
            color="indigo",
            glyph_fn=_glyph_kl_bimodal,
            glyph_h=126.0,
        ),
    ]
    layout = PipelineFlow(
        "从余弦打分到稳定 Softmax 与非对称 KL 散度一图通",
        stages,
        subtitle="三步打通大模型最核心的概率链条：向量相似度 → 温度控制概率分布 → 为什么 SFT 容易音色发闷而 RL 能锐化清晰度",
        footer="核心直觉：多韵律语音分布呈双峰，前向 KL 易跨谷摊平导致音色发闷，反向 KL 与流匹配可锁定清晰单峰。",
        footer_color="indigo",
        width=1140.0,
        gap=32.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch03_vq_rvq_fsq.svg — VQ vs RVQ vs FSQ vs Hybrid VQ+FSQ
# ---------------------------------------------------------------------------

def _draw_vq_panel(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    """Column 1: Single-codebook VQ with Voronoi polygon cells and nearest-neighbor snap."""
    # Coordinate backdrop
    c.rect(x, y, w, h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    # 6 Voronoi vertices & polygon partitions covering [x+6, x+w-6] x [y+24, y+h-10]
    x0, x1 = x + 6.0, x + w - 6.0
    y0, y1 = y + 24.0, y + h - 10.0
    pw, ph = x1 - x0, y1 - y0

    # Key internal Voronoi junctions
    j1 = (x0 + pw * 0.44, y0 + ph * 0.36)
    j2 = (x0 + pw * 0.62, y0 + ph * 0.56)
    j3 = (x0 + pw * 0.36, y0 + ph * 0.68)

    # Highlighted hit Voronoi polygon (top-right cell)
    hit_poly = [
        (x0 + pw * 0.48, y0),
        (x1, y0),
        (x1, y0 + ph * 0.54),
        j2,
        j1,
    ]
    d_hit = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in hit_poly) + " Z"
    c.path(d_hit, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, opacity=0.75, bounds=(x0, y0, x1, y1))

    # Voronoi partition edges
    edges_v = [
        ((x0 + pw * 0.48, y0), j1),
        ((x0, y0 + ph * 0.42), j1),
        (j1, j2),
        (j2, (x1, y0 + ph * 0.54)),
        (j1, j3),
        (j3, (x0, y0 + ph * 0.74)),
        (j3, (x0 + pw * 0.42, y1)),
        (j2, (x0 + pw * 0.68, y1)),
    ]
    d_edges = " ".join(
        f"M {_fmt(a[0])} {_fmt(a[1])} L {_fmt(b[0])} {_fmt(b[1])}" for a, b in edges_v
    )
    c.path(d_edges, stroke=PALETTE["line_strong"], stroke_width=1.1, dash="4,3", bounds=(x0, y0, x1, y1))

    # Centroids (5 active amber + 1 dead grey)
    centroids = [
        (x0 + pw * 0.22, y0 + ph * 0.20, False),
        (x0 + pw * 0.76, y0 + ph * 0.27, False),  # target hit centroid
        (x0 + pw * 0.18, y0 + ph * 0.56, False),
        (x0 + pw * 0.52, y0 + ph * 0.80, False),
        (x0 + pw * 0.18, y0 + ph * 0.86, False),
        (x0 + pw * 0.83, y0 + ph * 0.78, True),   # dead code
    ]
    for idx, (px, py, is_dead) in enumerate(centroids):
        if is_dead:
            c.circle(px, py, 5.5, fill=PALETTE["surface"], stroke=PALETTE["muted"], stroke_width=1.3)
            c.text(px, py + 14.0, "死码", size=9.0, fill=PALETTE["muted"], anchor="middle")
        else:
            is_hit = idx == 1
            c.circle(
                px, py, 6.2 if is_hit else 4.6,
                fill=SEMANTIC["amber"]["fg"] if is_hit else SEMANTIC["amber"]["soft"],
                stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4,
            )

    # Input vector z_e snapping along curved vector arrow to nearest centroid e_k
    zx, zy = x0 + pw * 0.56, y0 + ph * 0.42
    tx, ty = centroids[1][0], centroids[1][1]
    c.circle(zx, zy, 4.4, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
    ctrl_x, ctrl_y = (zx + tx) / 2.0 - 6.0, (zy + ty) / 2.0 - 14.0
    c.path(
        f"M {_fmt(zx + 3)} {_fmt(zy - 3)} Q {_fmt(ctrl_x)} {_fmt(ctrl_y)}, {_fmt(tx - 6)} {_fmt(ty + 4)}",
        stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, arrow_end="red",
        bounds=(min(zx, tx), min(zy, ty) - 14, max(zx, tx), max(zy, ty)),
    )
    c.text(zx - 10, zy + 11, "z_e", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)
    c.text(tx + 14, ty + 1, "e_k", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start", mono=True, math_sub_sup=True)
    c.text(x + w / 2.0, y + 12, "argmin ||z_e - e_k||", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)


def _draw_rvq_panel(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    """Column 2: Residual VQ with cascading residual vectors, shrinking error rings, and semantic/acoustic strip."""
    c.rect(x, y, w, h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.text(x + w / 2.0, y + 12, "z ≈ q_1 + q_2 + … + q_Q", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)

    # Vector cascade space
    p0 = (x + 22.0, y + h - 52.0)
    p1 = (x + w * 0.54, y + h * 0.44)
    p2 = (x + w * 0.74, y + h * 0.28)
    p3 = (x + w * 0.84, y + h * 0.22)
    target = (x + w * 0.87, y + h * 0.19)

    # Faint dashed direct vector 0 -> z
    c.line(p0[0], p0[1], target[0], target[1], stroke=PALETTE["line_strong"], stroke_width=1.1, dash="4,3")

    # Shrinking residual error circles centered at target (drawn via smooth Bezier/arc paths)
    for rad, col_key in [(math.hypot(target[0] - p1[0], target[1] - p1[1]), "teal"),
                         (math.hypot(target[0] - p2[0], target[1] - p2[1]), "amber")]:
        pts_ring = []
        for k in range(37):
            ang = 2.0 * math.pi * k / 36.0
            rx = target[0] + rad * math.cos(ang)
            ry = target[1] + rad * math.sin(ang)
            if x + 6 <= rx <= x + w - 6 and y + 22 <= ry <= y + h - 38:
                pts_ring.append((rx, ry))
            elif pts_ring:
                svg_polyline(c, pts_ring, stroke=SEMANTIC[col_key]["border"], stroke_width=1.0, dash="3,3")
                pts_ring = []
        if len(pts_ring) >= 2:
            svg_polyline(c, pts_ring, stroke=SEMANTIC[col_key]["border"], stroke_width=1.0, dash="3,3")

    # Cascading residual vectors
    c.circle(p0[0], p0[1], 3.2, fill=PALETTE["ink_3"])
    c.line(p0[0], p0[1], p1[0] - 2, p1[1] + 2, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.4, arrow_end="teal")
    c.line(p1[0], p1[1], p2[0] - 2, p2[1] + 2, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")
    c.line(p2[0], p2[1], p3[0] - 1, p3[1] + 1, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, arrow_end="indigo")
    c.circle(target[0], target[1], 4.5, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.0)

    c.text(p0[0] + 10, p0[1] + 10, "0", size=9.0, fill=PALETTE["ink_3"], mono=True)
    c.text(target[0] + 2, target[1] - 11, "z", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text((p0[0] + p1[0]) / 2.0 - 16, (p0[1] + p1[1]) / 2.0 - 10, "q_1 语义", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", math_sub_sup=True)
    c.text((p1[0] + p2[0]) / 2.0 - 18, (p1[1] + p2[1]) / 2.0 - 12, "r_1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)
    c.text(p2[0] + 16, p2[1] + 12, "r_2", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start", mono=True, math_sub_sup=True)

    # Bottom semantic / acoustic layering strip
    sy = y + h - 28.0
    sw = w - 16.0
    c.rect(x + 8, sy, sw * 0.34, 20.0, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, rx=3.5)
    c.text(x + 8 + sw * 0.17, sy + 10.0, "Q1 语义", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.rect(x + 8 + sw * 0.36, sy, sw * 0.64, 20.0, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.1, rx=3.5)
    c.text(x + 8 + sw * 0.68, sy + 10.0, "Q2…Q 细声学残差", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")


def _draw_fsq_panel(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    """Column 3: Implicit Grid FSQ with tanh compression curve + 5x3 integer lattice."""
    c.rect(x, y, w, h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.text(x + w / 2.0, y + 12, "round(tanh(z)) 隐式格点", size=9.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Top sub-plot: smooth tanh(z) S-curve bounding (-inf, +inf) -> [-1, 1]
    tx0, tx1 = x + 16.0, x + w - 16.0
    ty0, ty1 = y + 24.0, y + 76.0
    tmid = (ty0 + ty1) / 2.0
    tamp = (ty1 - ty0) * 0.40
    c.line(tx0, tmid, tx1, tmid, stroke=PALETTE["line_strong"], stroke_width=0.9)
    c.line((tx0 + tx1) / 2.0, ty0, (tx0 + tx1) / 2.0, ty1, stroke=PALETTE["line"], stroke_width=0.9)
    c.line(tx0, tmid - tamp, tx1, tmid - tamp, stroke=SEMANTIC["red"]["border"], stroke_width=0.9, dash="3,3")
    c.line(tx0, tmid + tamp, tx1, tmid + tamp, stroke=SEMANTIC["red"]["border"], stroke_width=0.9, dash="3,3")
    pts_tanh = []
    for i in range(49):
        u = i / 48.0
        zv = -3.4 + 6.8 * u
        pts_tanh.append((tx0 + u * (tx1 - tx0), tmid - tamp * math.tanh(zv)))
    svg_polyline(c, pts_tanh, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0)
    c.text(tx1 - 2, tmid - tamp - 6, "+1", size=8.6, fill=SEMANTIC["red"]["dark"], anchor="end", mono=True)
    c.text(tx0 + 2, tmid + tamp + 7, "-1", size=8.6, fill=SEMANTIC["red"]["dark"], anchor="start", mono=True)
    c.text(tx0 + 4, ty0 + 7, "tanh 压缩", size=8.8, fill=SEMANTIC["green"]["dark"], weight=600)

    # Down arrow connecting tanh -> integer lattice
    c.line(x + w / 2.0, ty1 + 2, x + w / 2.0, ty1 + 18, stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, arrow_end="green")

    # Bottom main lattice: 5x3 regular integer grid
    gx0, gy0 = x + 26.0, ty1 + 26.0
    gw, gh = w - 52.0, h - (ty1 - y) - 50.0
    dx = gw / 4.0
    dy = gh / 2.0
    for r in range(3):
        c.line(gx0, gy0 + r * dy, gx0 + 4 * dx, gy0 + r * dy, stroke=PALETTE["line"], stroke_width=0.9)
    for col in range(5):
        c.line(gx0 + col * dx, gy0, gx0 + col * dx, gy0 + 2 * dy, stroke=PALETTE["line"], stroke_width=0.9)
        c.text(gx0 + col * dx, gy0 + 2 * dy + 13, str(col - 2), size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    for r in range(3):
        for col in range(5):
            is_hit = (r == 1 and col == 3)
            c.circle(
                gx0 + col * dx, gy0 + r * dy,
                5.4 if is_hit else 3.4,
                fill=SEMANTIC["green"]["fg"] if is_hit else SEMANTIC["green"]["soft"],
                stroke=SEMANTIC["green"]["fg"], stroke_width=1.25,
            )
    # Continuous point snapping to nearest integer grid point
    zx, zy = gx0 + 2.58 * dx, gy0 + 1.38 * dy
    hx, hy = gx0 + 3 * dx, gy0 + 1 * dy
    c.circle(zx, zy, 4.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=0.9)
    c.path(
        f"M {_fmt(zx + 3)} {_fmt(zy - 3)} Q {_fmt(zx + 14)} {_fmt(zy - 14)}, {_fmt(hx - 5)} {_fmt(hy + 5)}",
        stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, arrow_end="red",
        bounds=(min(zx, hx), min(zy, hy), max(zx, hx), max(zy, hy)),
    )


def _draw_hybrid_panel(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    """Column 4: Hybrid VQ+FSQ dual-branch split and 12.5 Hz merge signal flow."""
    c.rect(x, y, w, h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.text(x + w / 2.0, y + 12, "12.5 Hz 语义/声学双支路", size=9.5, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # Left input block + mini waveform
    in_x, in_w = x + 8.0, 44.0
    in_y, in_h = y + h * 0.36, 56.0
    c.rect(in_x, in_y, in_w, in_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=4.5)
    svg_wave(c, in_x + 4, in_y + 22, in_w - 8, 12.0, cycles=2.2, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, samples=36)
    c.text(in_x + in_w / 2.0, in_y + 44, "帧特征", size=8.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Middle dual branches
    mid_x, mid_w = in_x + in_w + 22.0, 96.0
    top_y, top_h = y + 32.0, 68.0
    bot_y, bot_h = y + 122.0, 68.0

    # Top branch: Semantic 1-level VQ with mini centroid cluster
    c.rect(mid_x, top_y, mid_w, top_h, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, rx=5)
    c.text(mid_x + mid_w / 2.0, top_y + 14, "语义 1 级 VQ", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    for cx_o, cy_o, hi in [(-24, 14, False), (0, 8, True), (24, 16, False), (-8, 28, False)]:
        c.circle(mid_x + mid_w / 2.0 + cx_o, top_y + 24 + cy_o, 4.0 if hi else 3.0,
                 fill=SEMANTIC["teal"]["fg"] if hi else "#FFFFFF", stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1)

    # Bottom branch: Acoustic 36D FSQ with mini 3x3 lattice
    c.rect(mid_x, bot_y, mid_w, bot_h, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.3, rx=5)
    c.text(mid_x + mid_w / 2.0, bot_y + 14, "声学 36D FSQ", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    gx = mid_x + mid_w / 2.0 - 18.0
    gy = bot_y + 29.0
    for r in range(3):
        for col in range(3):
            c.circle(gx + col * 18.0, gy + r * 13.0, 3.0 if (r == 1 and col == 2) else 2.2,
                     fill=SEMANTIC["indigo"]["fg"] if (r == 1 and col == 2) else "#FFFFFF",
                     stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.0)

    # Right merge node: 12.5 Hz joint output
    out_x = mid_x + mid_w + 20.0
    out_w = max(38.0, x + w - out_x - 8.0)
    out_y, out_h = y + h * 0.33, 72.0
    c.rect(out_x, out_y, out_w, out_h, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=5)
    c.text(out_x + out_w / 2.0, out_y + 20, "联合", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(out_x + out_w / 2.0, out_y + 34, "Token", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)
    # Mini stacked token bar inside output
    c.rect(out_x + 6, out_y + 46, out_w - 12, 8, fill=SEMANTIC["teal"]["fg"], rx=2)
    c.rect(out_x + 6, out_y + 57, out_w - 12, 8, fill=SEMANTIC["indigo"]["fg"], rx=2)

    # Smooth cubic Bezier split curves (input -> branches)
    sx = in_x + in_w
    sy_m = in_y + in_h / 2.0
    c.path(
        f"M {_fmt(sx)} {_fmt(sy_m - 6)} C {_fmt(sx + 11)} {_fmt(sy_m - 6)}, {_fmt(mid_x - 11)} {_fmt(top_y + top_h / 2.0)}, {_fmt(mid_x - 2)} {_fmt(top_y + top_h / 2.0)}",
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.7, arrow_end="teal",
        bounds=(sx, top_y, mid_x, sy_m),
    )
    c.path(
        f"M {_fmt(sx)} {_fmt(sy_m + 6)} C {_fmt(sx + 11)} {_fmt(sy_m + 6)}, {_fmt(mid_x - 11)} {_fmt(bot_y + bot_h / 2.0)}, {_fmt(mid_x - 2)} {_fmt(bot_y + bot_h / 2.0)}",
        stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.7, arrow_end="indigo",
        bounds=(sx, sy_m, mid_x, bot_y + bot_h),
    )
    # Smooth cubic Bezier merge curves (branches -> output)
    mx = mid_x + mid_w
    oy_m = out_y + out_h / 2.0
    c.path(
        f"M {_fmt(mx)} {_fmt(top_y + top_h / 2.0)} C {_fmt(mx + 10)} {_fmt(top_y + top_h / 2.0)}, {_fmt(out_x - 10)} {_fmt(oy_m - 8)}, {_fmt(out_x - 2)} {_fmt(oy_m - 8)}",
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.7, arrow_end="teal",
        bounds=(mx, top_y, out_x, oy_m),
    )
    c.path(
        f"M {_fmt(mx)} {_fmt(bot_y + bot_h / 2.0)} C {_fmt(mx + 10)} {_fmt(bot_y + bot_h / 2.0)}, {_fmt(out_x - 10)} {_fmt(oy_m + 8)}, {_fmt(out_x - 2)} {_fmt(oy_m + 8)}",
        stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.7, arrow_end="indigo",
        bounds=(mx, oy_m, out_x, bot_y + bot_h),
    )
    c.text(x + w / 2.0, y + h - 10, "12.5 Hz 汇合输出", size=9.0, fill=PALETTE["ink_3"], anchor="middle")


def build_ch03_vq_rvq_fsq() -> tuple[str, SvgCanvas]:
    width, height = 1140.0, 502.0
    pad_x, col_gap = 22.0, 14.0
    title = "音频离散化四代范式：VQ · RVQ · FSQ · 混合"
    subtitle = "码本查找、逐级残差、无表格点与双支路混合对比"
    canvas = SvgCanvas(width, height, title=title, desc=subtitle)
    y_cur = canvas.draw_header(title, subtitle, pad_x=pad_x)

    specs = [
        ("① 单码本 VQ", "amber", _draw_vq_panel, "1 流极简自回归", "需 EMA / 死码重启"),
        ("② 残差量化 RVQ", "teal", _draw_rvq_panel, "Q 级弹性码率", "需 Delay / 深度解码"),
        ("③ 隐式网格 FSQ", "green", _draw_fsq_panel, "无码本 · 0% 死码", "容量 = ∏ L_i"),
        ("④ 混合 VQ + FSQ", "indigo", _draw_hybrid_panel, "语义 VQ + 36D FSQ", "Voxtral 12.5 Hz"),
    ]
    avail_w = width - 2 * pad_x
    col_w = (avail_w - 3 * col_gap) / 4.0
    card_h = 346.0
    glyph_h = 236.0  # >68% of card height dedicated to visual vector geometry

    for idx, (hdr, col_key, draw_fn, pill1, pill2) in enumerate(specs):
        cx = pad_x + idx * (col_w + col_gap)
        ix, iy, iw, _ = canvas.card(
            cx, y_cur, col_w, card_h,
            header=hdr, color=col_key, fill=PALETTE["surface"],
            header_h=30.0, header_size=12.0,
        )
        draw_fn(canvas, ix, iy, iw, glyph_h)
        tok = color_token(col_key)
        p1_y = iy + glyph_h + 10.0
        canvas.rect(ix, p1_y, iw, 22.0, fill=tok["soft"], stroke=tok["border"], stroke_width=1.0, rx=4.5)
        canvas.text(ix + iw / 2.0, p1_y + 11.0, pill1, size=9.6, fill=tok["dark"], weight=700, anchor="middle")
        p2_y = p1_y + 27.0
        canvas.rect(ix, p2_y, iw, 22.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=4.5)
        canvas.text(ix + iw / 2.0, p2_y + 11.0, pill2, size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle", math_sub_sup=True)

    canvas.draw_footer(
        "选型：单流选 VQ/FSQ；全双工选 Split-RVQ（Mimi）；高保真多语选混合 VQ+FSQ。",
        y_cur + card_h + 12.0,
        pad_x=pad_x,
        color="indigo",
    )
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch03_low_fps_cliff.svg — Hyperbolic Accumulation Curve + Timeline
# ---------------------------------------------------------------------------

def build_ch03_low_fps_cliff() -> tuple[str, SvgCanvas]:
    width, height = 1140.0, 532.0
    pad_x, col_gap = 22.0, 18.0
    title = "低帧率物理瓶颈：因果攒帧双曲线与节拍"
    subtitle = "离线可达 1.56–3.125 Hz；流式止步 6.25–12.5 Hz 因攒帧延迟"
    canvas = SvgCanvas(width, height, title=title, desc=subtitle)
    y_cur = canvas.draw_header(title, subtitle, pad_x=pad_x)

    avail_w = width - 2 * pad_x
    left_w = 566.0
    right_w = avail_w - left_w - col_gap
    panel_h = 374.0

    # --- Left panel: Real hyperbolic curve Δt = 1000 / f_r ---
    lx, ly, lw, lh = canvas.card(
        pad_x, y_cur, left_w, panel_h,
        header="(a) 攒帧延迟 Δt = 1000 / f",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    px0, px1 = lx + 48.0, lx + lw - 16.0
    py0, py1 = ly + 18.0, ly + lh - 34.0
    f_min, f_max = 1.32, 58.0
    t_max = 680.0

    def to_x(f_hz: float) -> float:
        return px0 + (math.log2(f_hz) - math.log2(f_min)) / (math.log2(f_max) - math.log2(f_min)) * (px1 - px0)

    def to_y(ms: float) -> float:
        return py1 - (ms / t_max) * (py1 - py0)

    # Shaded regions: Red >320 ms timeout band & Green 6.25–12.5 Hz streaming safe zone
    y_320 = to_y(320.0)
    canvas.rect(px0, py0, px1 - px0, y_320 - py0, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.75)
    x_safe1, x_safe2 = to_x(6.25), to_x(12.5)
    canvas.rect(x_safe1, py0, x_safe2 - x_safe1, py1 - py0, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, opacity=0.65)
    canvas.text((x_safe1 + x_safe2) / 2.0, py0 + 13, "流式安全区", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Grid lines & ticks
    for ms in (0, 80, 160, 320, 480, 640):
        gy = to_y(ms)
        canvas.line(px0, gy, px1, gy, stroke=PALETTE["grid"], stroke_width=0.9)
        canvas.text(px0 - 6, gy, f"{ms}", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for f_tick, f_lbl in [(1.5625, "1.56"), (3.125, "3.125"), (6.25, "6.25"), (12.5, "12.5"), (25.0, "25"), (50.0, "50")]:
        gx = to_x(f_tick)
        canvas.line(gx, py0, gx, py1, stroke=PALETTE["grid"], stroke_width=0.9)
        canvas.text(gx, py1 + 12, f_lbl, size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Axes
    canvas.line(px0, py1, px1 + 4, py1, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    canvas.line(px0, py1, px0, py0 - 6, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    canvas.text((px0 + px1) / 2.0, py1 + 27, "帧率 f_r (Hz)", size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="middle", math_sub_sup=True)
    canvas.text(px0 - 4, py0 - 11, "Δt(ms)", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # 320 ms full-duplex red dashed threshold
    canvas.line(px0, y_320, px1, y_320, stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, dash="6,3")
    canvas.text(px1 - 4, y_320 - 10, "320ms 红线", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")

    # Real hyperbolic curve Δt = 1000 / f_r (area fill + crisp curve)
    curve_pts: list[tuple[float, float]] = []
    n_samples = 96
    for i in range(n_samples + 1):
        u = i / n_samples
        f_val = 1.5625 * ((50.0 / 1.5625) ** u)
        ms_val = 1000.0 / f_val
        curve_pts.append((to_x(f_val), to_y(ms_val)))
    area_d = (
        f"M {_fmt(curve_pts[0][0])} {_fmt(py1)} L "
        + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in curve_pts)
        + f" L {_fmt(curve_pts[-1][0])} {_fmt(py1)} Z"
    )
    canvas.path(area_d, fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.45, bounds=(px0, py0, px1, py1))
    svg_polyline(canvas, curve_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.5)

    # Smooth curved callout leader emphasizing steep cliff in [1.56, 6.25] Hz
    c_a, c_b = (to_x(2.2), to_y(540)), (to_x(4.2), to_y(370))
    canvas.path(
        f"M {_fmt(c_b[0] + 44)} {_fmt(c_b[1] - 42)} Q {_fmt(c_a[0] + 55)} {_fmt(c_a[1] + 10)}, {_fmt(c_a[0] + 6)} {_fmt(c_a[1] + 24)}",
        stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, dash="3,2", arrow_end="red",
        bounds=(c_a[0], c_b[1] - 45, c_b[0] + 46, c_a[1] + 26),
    )

    # 5 exact anchor points on curve
    anchors = [
        (1.5625, 640.0, "1.56/640ms", "red", 10.0, 2.0, "start"),
        (3.125, 320.0, "3.125/320ms", "indigo", 10.0, -12.0, "start"),
        (6.25, 160.0, "6.25/160ms", "amber", 10.0, -12.0, "start"),
        (12.5, 80.0, "12.5/80ms", "green", 10.0, -12.0, "start"),
        (50.0, 20.0, "50/20ms", "slate", -6.0, -14.0, "end"),
    ]
    for f_pt, ms_pt, lbl, ckey, dx_o, dy_o, anc in anchors:
        ax, ay = to_x(f_pt), to_y(ms_pt)
        tok = color_token(ckey)
        canvas.line(ax, ay, ax, py1, stroke=tok["border"], stroke_width=1.0, dash="3,2")
        canvas.circle(ax, ay, 5.2, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.4)
        canvas.text(ax + dx_o, ay + dy_o, lbl, size=9.2, fill=tok["dark"], weight=700, anchor=anc, mono=True)

    # --- Right panel: Real-time timeline frame accumulation comparison (0 -> 640 ms) ---
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = canvas.card(
        rx0, y_cur, right_w, panel_h,
        header="(b) 0→640 ms 攒帧节拍",
        color="amber", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    tx0, tx1 = rx + 76.0, rx + rw - 10.0
    tw = tx1 - tx0

    def ms_to_x(ms: float) -> float:
        return tx0 + (ms / 640.0) * tw

    # Shared continuous speech waveform strip at top
    wave_y = ry + 6.0
    wave_h = 44.0
    canvas.rect(tx0, wave_y, tw, wave_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
    canvas.text(rx + 4, wave_y + wave_h / 2.0, "原声波", size=9.6, fill=PALETTE["ink"], weight=700, anchor="start")
    w_pts = []
    w_mid = wave_y + wave_h / 2.0
    for i in range(121):
        u = i / 120.0
        env = (0.35 + 0.65 * abs(math.sin(math.pi * 2.4 * u))) * (math.sin(math.pi * u) ** 0.35)
        yv = w_mid - 15.5 * env * (0.65 * math.sin(2 * math.pi * 11.0 * u) + 0.35 * math.cos(2 * math.pi * 23.0 * u))
        w_pts.append((tx0 + 4 + u * (tw - 8), yv))
    svg_polyline(canvas, w_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.5)

    # Tracks layout
    track_y0 = wave_y + wave_h + 12.0
    row_h, row_gap = 36.0, 8.0
    track_y1 = track_y0 + 5 * row_h + 4 * row_gap

    # Vertical threshold guide lines behind bars
    canvas.line(ms_to_x(160.0), track_y0 - 6, ms_to_x(160.0), track_y1 + 6, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, dash="4,3")
    canvas.line(ms_to_x(320.0), track_y0 - 6, ms_to_x(320.0), track_y1 + 6, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="5,3")

    rows_spec = [
        ("50Hz", "20ms", "slate", 20.0, "序列过长"),
        ("12.5Hz", "80ms", "green", 80.0, "实时吐字"),
        ("6.25Hz", "160ms", "amber", 160.0, "流式下界"),
        ("3.125Hz", "320ms", "indigo", 320.0, "触及红线"),
        ("1.56Hz", "640ms", "red", 640.0, "离线长窗 · 重建可用"),
    ]
    for r_idx, (hz_lbl, ms_lbl, ckey, step_ms, note) in enumerate(rows_spec):
        ty = track_y0 + r_idx * (row_h + row_gap)
        tok = color_token(ckey)
        canvas.rect(rx, ty + 2, 68.0, row_h - 4, fill=tok["tint"], stroke=tok["border"], stroke_width=1.0, rx=4)
        canvas.text(rx + 34.0, ty + 12.5, hz_lbl, size=9.6, fill=tok["dark"], weight=700, anchor="middle", mono=True)
        canvas.text(rx + 34.0, ty + 25.5, ms_lbl, size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
        canvas.rect(tx0, ty + 4, tw, row_h - 8, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=3.5)

        if step_ms == 20.0:
            for k in range(12):
                bx = ms_to_x(k * 20.0) + 1.0
                bw = (ms_to_x(20.0) - ms_to_x(0.0)) - 2.0
                canvas.rect(bx, ty + 7, bw, row_h - 14, fill=tok["soft"], stroke=tok["fg"], stroke_width=0.9, rx=2)
            canvas.text(ms_to_x(256.0), ty + row_h / 2.0, "…32帧(500/10s)", size=9.0, fill=tok["dark"], weight=600)
        elif step_ms == 80.0:
            for k in range(4):
                bx = ms_to_x(k * step_ms) + 1.5
                bw = (ms_to_x((k + 1) * step_ms) - ms_to_x(k * step_ms)) - 3.0
                is_first = (k == 0)
                canvas.rect(
                    bx, ty + 6, bw, row_h - 12,
                    fill=tok["fg"] if is_first else tok["soft"],
                    stroke=tok["fg"], stroke_width=1.3, rx=4,
                )
                if is_first:
                    canvas.text(bx + bw / 2.0, ty + row_h / 2.0, "80ms", size=9.0, fill="#FFFFFF", weight=700, anchor="middle", mono=True)
                if k < 3:
                    x_e1 = bx + bw
                    x_e2 = ms_to_x((k + 2) * step_ms) - 1.5
                    canvas.path(
                        f"M {_fmt(x_e1)} {_fmt(ty + 6)} Q {_fmt((x_e1 + x_e2) / 2.0)} {_fmt(ty - 1)}, {_fmt(x_e2)} {_fmt(ty + 6)}",
                        stroke=tok["border"], stroke_width=1.0, opacity=0.8,
                        bounds=(x_e1, ty - 1, x_e2, ty + 7),
                    )
                    canvas.circle(x_e1, ty + row_h - 6, 2.2, fill=tok["fg"])
            px_b = ms_to_x(480.0)
            canvas.rect(px_b - 54, ty + 8, 108, 20, fill="#FFFFFF", stroke=tok["fg"], stroke_width=1.0, rx=10)
            canvas.text(px_b, ty + 18, "实时吐字 · 连贯", size=9.0, fill=tok["dark"], weight=700, anchor="middle")
        else:
            n_blk = int(round(640.0 / step_ms))
            for k in range(n_blk):
                bx = ms_to_x(k * step_ms) + 1.5
                bw = (ms_to_x((k + 1) * step_ms) - ms_to_x(k * step_ms)) - 3.0
                is_first = (k == 0)
                canvas.rect(
                    bx, ty + 6, bw, row_h - 12,
                    fill=tok["soft"],
                    stroke=tok["fg"], stroke_width=1.3, rx=4,
                    dash="4,3" if step_ms >= 320.0 else "",
                )
                if is_first:
                    canvas.text(bx + bw / 2.0, ty + row_h / 2.0, note, size=9.4, fill=tok["dark"], weight=700, anchor="middle")
                if step_ms <= 160.0 and k < n_blk - 1:
                    x_e1 = bx + bw
                    x_e2 = ms_to_x((k + 2) * step_ms) - 1.5
                    canvas.path(
                        f"M {_fmt(x_e1)} {_fmt(ty + 6)} Q {_fmt((x_e1 + x_e2) / 2.0)} {_fmt(ty - 1)}, {_fmt(x_e2)} {_fmt(ty + 6)}",
                        stroke=tok["border"], stroke_width=1.0, opacity=0.8,
                        bounds=(x_e1, ty - 1, x_e2, ty + 7),
                    )
                    canvas.circle(x_e1, ty + row_h - 6, 2.2, fill=tok["fg"])

    # Linear time axis at bottom
    axis_y = track_y1 + 8.0
    canvas.line(tx0, axis_y, tx1 + 4, axis_y, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    for t_ms in (0, 160, 320, 480, 640):
        tx = ms_to_x(t_ms)
        canvas.line(tx, axis_y - 3, tx, axis_y + 3, stroke=PALETTE["ink_2"], stroke_width=1.0)
        canvas.text(tx, axis_y + 13, f"{t_ms}", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    canvas.text((tx0 + tx1) / 2.0, axis_y + 25, "时间 (ms)", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    canvas.draw_footer(
        "结论：arXiv:2606.16969 表明离线可压至 1.56–3.125 Hz；实时瓶颈在因果攒帧延迟而非音素碰撞。",
        y_cur + panel_h + 12.0,
        pad_x=pad_x,
        color="amber",
    )
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 7. figures/svg/svg_ch06_gated_deltanet.svg — 3:1 Stack + Memory Curve + Blackboard
# ---------------------------------------------------------------------------

def build_ch06_gated_deltanet() -> tuple[str, SvgCanvas]:
    width, height = 1140.0, 536.0
    pad_x, col_gap = 22.0, 18.0
    title = "Gated DeltaNet：3:1 混合与黑板覆写"
    subtitle = "75% 线性层锁死 O(1) 显存，25% 全注意力补全局检索"
    canvas = SvgCanvas(width, height, title=title, desc=subtitle)
    y_cur = canvas.draw_header(title, subtitle, pad_x=pad_x)

    avail_w = width - 2 * pad_x
    left_w = 472.0
    right_w = avail_w - left_w - col_gap
    panel_h = 378.0

    # --- Left Panel: 3:1 Hybrid Layer Stack + Real O(1) vs O(T) Memory Chart ---
    lx, ly, lw, lh = canvas.card(
        pad_x, y_cur, left_w, panel_h,
        header="(a) 3:1 层叠与显存曲线",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )

    # Top half: 4 stacked architectural blocks (L4 top -> L1 bottom, upward arrows)
    blk_x, blk_w, blk_h, blk_gap = lx + 12.0, 286.0, 32.0, 11.0
    stack_specs = [
        ("L4 · Full Attn (GQA)", "indigo", True, "25% O(T)"),
        ("L3 · DeltaNet", "teal", False, ""),
        ("L2 · DeltaNet", "teal", False, ""),
        ("L1 · DeltaNet", "teal", False, ""),
    ]
    blk_ys: list[float] = []
    for idx, (lbl, ckey, is_dashed, rnote) in enumerate(stack_specs):
        by = ly + 4.0 + idx * (blk_h + blk_gap)
        blk_ys.append(by)
        tok = color_token(ckey)
        canvas.rect(
            blk_x, by, blk_w, blk_h,
            fill=tok["soft"], stroke=tok["fg"], stroke_width=1.35, rx=5.5,
            dash="5,3" if is_dashed else "",
        )
        ix0, iy0 = blk_x + 10.0, by + 7.0
        if is_dashed:
            for r in range(3):
                for col in range(3):
                    fill_sq = tok["fg"] if col <= r else "#FFFFFF"
                    canvas.rect(ix0 + col * 6.5, iy0 + r * 6.0, 5.2, 4.8, fill=fill_sq, stroke=tok["border"], stroke_width=0.5, rx=0.8)
        else:
            for r in range(2):
                for col in range(2):
                    canvas.rect(ix0 + col * 9.5, iy0 + r * 9.0, 8.0, 7.5, fill=tok["fg"] if col == 0 else "#FFFFFF", stroke=tok["fg"], stroke_width=0.7, rx=1.2)
        canvas.text(blk_x + 38.0, by + blk_h / 2.0, lbl, size=10.4, fill=tok["dark"], weight=700, anchor="start")
        if rnote:
            svg_badge(canvas, blk_x + blk_w + 18.0, by + blk_h / 2.0, rnote, color=ckey, font_size=9.2, anchor="start")
        if idx > 0:
            cx_arr = blk_x + blk_w / 2.0
            canvas.line(cx_arr, by - 1.5, cx_arr, by - blk_gap + 2.5, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")

    # Right curly brace grouping L1..L3 (75% O(1))
    br_x = blk_x + blk_w + 8.0
    br_y1, br_y2 = blk_ys[1] + 4.0, blk_ys[3] + blk_h - 4.0
    br_ym = (br_y1 + br_y2) / 2.0
    canvas.path(
        f"M {_fmt(br_x)} {_fmt(br_y1)} C {_fmt(br_x + 10)} {_fmt(br_y1)}, {_fmt(br_x + 4)} {_fmt(br_ym)}, {_fmt(br_x + 14)} {_fmt(br_ym)} "
        f"C {_fmt(br_x + 4)} {_fmt(br_ym)}, {_fmt(br_x + 10)} {_fmt(br_y2)}, {_fmt(br_x)} {_fmt(br_y2)}",
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6,
        bounds=(br_x, br_y1, br_x + 14, br_y2),
    )
    svg_badge(canvas, br_x + 18.0, br_ym, "75% O(1)", color="teal", font_size=9.4, anchor="start")

    # Bottom half: Memory vs Sequence Length T coordinate chart
    cy0 = blk_ys[3] + blk_h + 24.0
    cy1 = ly + lh - 26.0
    cx0, cx1 = lx + 44.0, lx + lw - 16.0
    canvas.rect(cx0, cy0, cx1 - cx0, cy1 - cy0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)

    for frac in (0.25, 0.5, 0.75):
        gy = cy1 - frac * (cy1 - cy0)
        canvas.line(cx0, gy, cx1, gy, stroke=PALETTE["grid"], stroke_width=0.8)

    p_full_end = (cx1 - 8.0, cy0 + 12.0)
    p_orig = (cx0, cy1 - 12.0)
    p_hyb_end = (cx1 - 8.0, cy1 - 12.0 - 0.28 * (cy1 - cy0 - 24.0))
    p_dn_end = (cx1 - 8.0, cy1 - 16.0)

    canvas.path(
        f"M {_fmt(p_orig[0])} {_fmt(p_orig[1])} L {_fmt(p_full_end[0])} {_fmt(p_full_end[1])} "
        f"L {_fmt(p_hyb_end[0])} {_fmt(p_hyb_end[1])} Z",
        fill=SEMANTIC["red"]["soft"], stroke="none", opacity=0.45,
        bounds=(cx0, cy0, cx1, cy1),
    )
    canvas.path(
        f"M {_fmt(cx0)} {_fmt(cy1)} L {_fmt(cx0)} {_fmt(cy1 - 16.0)} L {_fmt(p_dn_end[0])} {_fmt(p_dn_end[1])} L {_fmt(p_dn_end[0])} {_fmt(cy1)} Z",
        fill=SEMANTIC["green"]["soft"], stroke="none", opacity=0.75,
        bounds=(cx0, cy1 - 16.0, cx1, cy1),
    )
    canvas.path(
        f"M {_fmt(p_orig[0])} {_fmt(p_orig[1])} L {_fmt(p_full_end[0])} {_fmt(p_full_end[1])}",
        stroke=SEMANTIC["red"]["fg"], stroke_width=2.2, bounds=(cx0, cy0, cx1, cy1),
    )
    canvas.path(
        f"M {_fmt(p_orig[0])} {_fmt(p_orig[1])} L {_fmt(p_hyb_end[0])} {_fmt(p_hyb_end[1])}",
        stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, dash="5,3", bounds=(cx0, cy0, cx1, cy1),
    )
    canvas.path(
        f"M {_fmt(cx0)} {_fmt(cy1 - 16.0)} L {_fmt(p_dn_end[0])} {_fmt(p_dn_end[1])}",
        stroke=SEMANTIC["green"]["fg"], stroke_width=2.3, bounds=(cx0, cy1 - 18.0, cx1, cy1),
    )
    sav_x = cx0 + (cx1 - cx0) * 0.72
    sav_y_top = p_orig[1] + 0.72 * (p_full_end[1] - p_orig[1])
    sav_y_bot = p_orig[1] + 0.72 * (p_hyb_end[1] - p_orig[1])
    canvas.line(sav_x, sav_y_top + 4, sav_x, sav_y_bot - 4, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6, arrow_start="teal", arrow_end="teal")
    canvas.text(sav_x + 6, (sav_y_top + sav_y_bot) / 2.0, "省75%", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700)

    canvas.text(cx0 + (cx1 - cx0) * 0.42, cy0 + 28, "Full O(T)", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    canvas.text(cx1 - 12, p_hyb_end[1] - 9, "3:1", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end", mono=True)
    canvas.text(cx1 - 12, cy1 - 24, "Delta O(1)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end", mono=True)
    canvas.line(cx0, cy1, cx1 + 4, cy1, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    canvas.line(cx0, cy1, cx0, cy0 - 6, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    canvas.text(cx0 - 6, cy0 + 6, "显存", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="end")
    for frac, tlbl in [(0.0, "0"), (0.33, "16k"), (0.66, "64k"), (0.96, "128k")]:
        canvas.text(cx0 + frac * (cx1 - cx0), cy1 + 11, tlbl, size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    canvas.text((cx0 + cx1) / 2.0, cy1 + 22, "长度 T", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # --- Right Panel: 2x2 Magnetic Blackboard In-Place Overwrite ---
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = canvas.card(
        rx0, y_cur, right_w, panel_h,
        header="(b) 2×2 黑板覆写 (α=β=1)",
        color="amber", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )

    # Top concise update formula strip
    canvas.rect(rx, ry, rw, 30.0, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    canvas.text(
        rx + rw / 2.0, ry + 15.0,
        "S_t = α_t·S_{t-1} + β_t·(v_t - α_t·S_{t-1}k_t)k_t^T",
        size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True,
    )

    # Middle 3-step visual flow: Old Heatmap Matrix -> Residual Vector Op -> New Heatmap Matrix
    flow_y = ry + 42.0
    flow_h = 186.0
    gap_f = 22.0
    m_w = 162.0
    mid_w = rw - 2 * m_w - 2 * gap_f

    # Step 1: Old S_{t-1} = [[2, -1], [4, 3]]
    x1 = rx
    canvas.rect(x1, flow_y, m_w, flow_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    canvas.text(x1 + m_w / 2.0, flow_y + 16, "① S_{t-1}", size=10.6, fill=PALETTE["ink"], weight=700, anchor="middle", math_sub_sup=True)
    gx1 = x1 + (m_w - 130.0) / 2.0
    old_fills = [
        [("#F5D09B", SEMANTIC["amber"]["fg"]), ("#D6ECEE", SEMANTIC["teal"]["border"])],
        [("#E5A24C", SEMANTIC["amber"]["fg"]), ("#A6D5DA", SEMANTIC["teal"]["fg"])],
    ]
    old_vals = [["2", "-1"], ["4", "3"]]
    svg_grid_cells(
        canvas, gx1, flow_y + 38, 2, 2, 62.0, 44.0,
        lambda r, col: (old_vals[r][col], old_fills[r][col][0], old_fills[r][col][1]),
        gap=6.0, font_size=13.0,
    )
    canvas.text(gx1 + 31.0, flow_y + 148, "槽1:北京", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    canvas.text(gx1 + 99.0, flow_y + 148, "槽2:明天", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # Step 2: Visual Vector Residual (Old vs New -> Delta)
    x2 = x1 + m_w + gap_f
    canvas.rect(x2, flow_y, mid_w, flow_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.15, rx=6)
    canvas.text(x2 + mid_w / 2.0, flow_y + 16, "② 算差", size=10.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    canvas.text(x2 + mid_w / 2.0, flow_y + 34, "k_t=[1,0]^T", size=9.4, fill=PALETTE["ink_2"], anchor="middle", mono=True, math_sub_sup=True)

    col_w_v = 44.0
    vx1 = x2 + 12.0
    vx2 = vx1 + col_w_v + 24.0
    vx3 = vx2 + col_w_v + 24.0
    vy0 = flow_y + 58.0
    canvas.text(vx1 + col_w_v / 2.0, vy0 - 9, "v_t", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)
    svg_grid_cells(canvas, vx1, vy0, 2, 1, col_w_v, 30.0,
                   lambda r, _: (["5", "-2"][r], SEMANTIC["green"]["soft"], SEMANTIC["green"]["fg"]), gap=4.0, font_size=11.0)
    canvas.circle(vx1 + col_w_v + 12.0, vy0 + 32.0, 8.5, fill="#FFFFFF", stroke=PALETTE["ink_2"], stroke_width=1.1)
    canvas.text(vx1 + col_w_v + 12.0, vy0 + 32.0, "−", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle")
    canvas.text(vx2 + col_w_v / 2.0, vy0 - 9, "旧", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    svg_grid_cells(canvas, vx2, vy0, 2, 1, col_w_v, 30.0,
                   lambda r, _: (["2", "4"][r], "#F5D09B", SEMANTIC["amber"]["fg"]), gap=4.0, font_size=11.0)
    canvas.circle(vx2 + col_w_v + 12.0, vy0 + 32.0, 8.5, fill="#FFFFFF", stroke=PALETTE["ink_2"], stroke_width=1.1)
    canvas.text(vx2 + col_w_v + 12.0, vy0 + 32.0, "=", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle")
    canvas.text(vx3 + col_w_v / 2.0, vy0 - 9, "Δ", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    svg_grid_cells(canvas, vx3, vy0, 2, 1, col_w_v, 30.0,
                   lambda r, _: (["3", "-6"][r], SEMANTIC["red"]["soft"], SEMANTIC["red"]["fg"]), gap=4.0, font_size=11.0)
    canvas.path(
        f"M {_fmt(vx3 + col_w_v / 2.0)} {_fmt(vy0 + 68)} Q {_fmt(x2 + mid_w / 2.0)} {_fmt(flow_y + 158)}, {_fmt(vx1 + col_w_v / 2.0)} {_fmt(vy0 + 68)}",
        stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, dash="3,2",
        bounds=(vx1, vy0 + 68, vx3 + col_w_v, flow_y + 160),
    )
    canvas.text(x2 + mid_w / 2.0, flow_y + 166, "+ Δk_t^T", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)

    # Step 3: New S_t = [[5, -1], [-2, 3]]
    x3 = x2 + mid_w + gap_f
    canvas.rect(x3, flow_y, m_w, flow_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
    canvas.text(x3 + m_w / 2.0, flow_y + 16, "③ S_t", size=10.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", math_sub_sup=True)
    gx3 = x3 + (m_w - 130.0) / 2.0
    new_fills = [
        [(SEMANTIC["green"]["fg"], SEMANTIC["green"]["fg"]), ("#D6ECEE", SEMANTIC["teal"]["border"])],
        [(SEMANTIC["green"]["fg"], SEMANTIC["green"]["fg"]), ("#A6D5DA", SEMANTIC["teal"]["fg"])],
    ]
    new_vals = [["5", "-1"], ["-2", "3"]]
    svg_grid_cells(
        canvas, gx3, flow_y + 38, 2, 2, 62.0, 44.0,
        lambda r, col: (new_vals[r][col], new_fills[r][col][0], new_fills[r][col][1]),
        gap=6.0, font_size=13.0,
    )
    canvas.text(gx3 + 31.0, flow_y + 148, "槽1:上海✓", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    canvas.text(gx3 + 99.0, flow_y + 148, "槽2:不变✓", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    ay_mid = flow_y + flow_h * 0.46
    canvas.path(
        f"M {_fmt(x1 + m_w + 1)} {_fmt(ay_mid)} C {_fmt(x1 + m_w + 8)} {_fmt(ay_mid - 10)}, {_fmt(x2 - 8)} {_fmt(ay_mid - 10)}, {_fmt(x2 - 2)} {_fmt(ay_mid)}",
        stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="ink",
        bounds=(x1 + m_w, ay_mid - 12, x2, ay_mid + 2),
    )
    canvas.path(
        f"M {_fmt(x2 + mid_w + 1)} {_fmt(ay_mid)} C {_fmt(x2 + mid_w + 8)} {_fmt(ay_mid - 10)}, {_fmt(x3 - 8)} {_fmt(ay_mid - 10)}, {_fmt(x3 - 2)} {_fmt(ay_mid)}",
        stroke=SEMANTIC["green"]["fg"], stroke_width=1.7, arrow_end="green",
        bounds=(x2 + mid_w, ay_mid - 12, x3, ay_mid + 2),
    )

    # Bottom dual visual contrast: Additive Crosstalk vs Orthogonal Capacity
    bot_y = flow_y + flow_h + 14.0
    bot_h = max(84.0, ry + rh - bot_y - 2.0)
    half_w = (rw - 12.0) / 2.0

    canvas.rect(rx, bot_y, half_w, bot_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    svg_grid_cells(
        canvas, rx + 12.0, bot_y + 16.0, 2, 2, 34.0, 24.0,
        lambda r, col: (["7", "-1", "2", "3"][r * 2 + col], SEMANTIC["red"]["soft"] if col == 0 else PALETTE["surface"], SEMANTIC["red"]["fg"] if col == 0 else PALETTE["line"]),
        gap=3.0, font_size=10.0,
    )
    canvas.text(rx + 94.0, bot_y + 30, "加性旧法反例", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700)
    canvas.text(rx + 94.0, bot_y + 52, "糊成 [7,2] 串音", size=9.2, fill=SEMANTIC["red"]["dark"], weight=600)

    bx2 = rx + half_w + 12.0
    canvas.rect(bx2, bot_y, half_w, bot_h, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.1, rx=6)
    ox, oy = bx2 + 24.0, bot_y + bot_h - 16.0
    canvas.line(ox, oy, ox + 52.0, oy, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8, arrow_end="teal")
    canvas.line(ox, oy, ox, oy - 50.0, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8, arrow_end="teal")
    canvas.line(ox, oy, ox + 42.0, oy - 36.0, stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, dash="3,2", arrow_end="red")
    canvas.path(
        f"M {_fmt(ox + 22)} {_fmt(oy)} A 22 22 0 0 0 {_fmt(ox + 16)} {_fmt(oy - 15)}",
        stroke=SEMANTIC["red"]["border"], stroke_width=1.2,
        bounds=(ox, oy - 22, ox + 24, oy),
    )
    canvas.text(ox + 45.0, oy - 41.0, "k_3", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, mono=True, math_sub_sup=True)
    canvas.text(bx2 + 94.0, bot_y + 30, "d_k 正交槽上限", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, math_sub_sup=True)
    canvas.text(bx2 + 94.0, bot_y + 52, "超容→配 GQA", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=600)

    canvas.draw_footer(
        "核心：原地擦旧写新锁死 O(1) 显存；每 4 层配 1 层 GQA 突破正交槽容量上限。",
        y_cur + panel_h + 12.0,
        pad_x=pad_x,
        color="teal",
    )
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch06_multistream_delay.svg — Delay Pattern 4x4 vs Thinker-Talker
# ---------------------------------------------------------------------------

def build_ch06_multistream_delay() -> tuple[str, SvgCanvas]:
    width, height = 1140.0, 532.0
    pad_x, col_gap = 22.0, 18.0
    title = "多码本编排：Delay 4×4 阶梯 vs Thinker–Talker"
    subtitle = "单主干错位并行（左）与思考/发声解耦（右）双路径对照"
    canvas = SvgCanvas(width, height, title=title, desc=subtitle)
    y_cur = canvas.draw_header(title, subtitle, pad_x=pad_x)

    avail_w = width - 2 * pad_x
    left_w = 566.0
    right_w = avail_w - left_w - col_gap
    panel_h = 374.0

    # --- Left Panel: 4x4 Delay Pattern Staircase + Bezier Causal Arcs + Waveform Slices ---
    lx, ly, lw, lh = canvas.card(
        pad_x, y_cur, left_w, panel_h,
        header="(a) Delay 4×4 阶梯 (Δ=q-1)",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    row_labels = ["CB1", "CB2", "CB3", "CB4"]
    row_colors = ["teal", "amber", "indigo", "green"]
    col_labels = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]

    gx0 = lx + 54.0
    gy0 = ly + 22.0
    cell_w, cell_h, gap_x, gap_y = 62.0, 38.0, 6.0, 11.0

    s4_x = gx0 + 3 * (cell_w + gap_x)
    canvas.rect(
        s4_x - 4.0, gy0 - 18.0, cell_w + 8.0, 4 * cell_h + 3 * gap_y + 24.0,
        fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=6, dash="4,3",
    )

    for c_idx, clbl in enumerate(col_labels):
        cx = gx0 + c_idx * (cell_w + gap_x) + cell_w / 2.0
        canvas.text(
            cx, gy0 - 9.0, clbl, size=9.8,
            fill=SEMANTIC["amber"]["dark"] if c_idx == 3 else PALETTE["ink_2"],
            weight=700, anchor="middle", mono=True,
        )

    centers: dict[tuple[int, int], tuple[float, float]] = {}
    for q in range(4):
        ry = gy0 + q * (cell_h + gap_y)
        canvas.text(gx0 - 10.0, ry + cell_h / 2.0, row_labels[q], size=9.6, fill=color_token(row_colors[q])["dark"], weight=700, anchor="end", mono=True)
        for s_idx in range(7):
            cx = gx0 + s_idx * (cell_w + gap_x)
            src_frame = s_idx + 1 - q
            if src_frame < 1 or src_frame > 4:
                canvas.rect(cx, ry, cell_w, cell_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4, dash="3,3")
                if q == 3 and s_idx == 0:
                    canvas.text(cx + cell_w / 2.0, ry + cell_h / 2.0, "PAD", size=8.8, fill=PALETTE["muted"], anchor="middle", mono=True)
            else:
                tok = color_token(row_colors[q])
                is_sync = (s_idx == 3)
                canvas.rect(
                    cx, ry, cell_w, cell_h,
                    fill=tok["fg"] if is_sync else tok["soft"],
                    stroke=tok["fg"], stroke_width=1.35, rx=4.5,
                )
                canvas.text(
                    cx + cell_w / 2.0, ry + cell_h / 2.0,
                    f"a({src_frame},{q+1})", size=9.8,
                    fill="#FFFFFF" if is_sync else tok["dark"],
                    weight=700, anchor="middle", mono=True,
                )
                centers[(src_frame, q + 1)] = (cx + cell_w / 2.0, ry + cell_h / 2.0)

    # Smooth cubic Bezier causal dependency arcs: t=1 (solid red) & t=2 (dashed)
    for q_from in (1, 2, 3):
        p1 = centers[(1, q_from)]
        p2 = centers[(1, q_from + 1)]
        x1_a, y1_a = p1[0] + 10.0, p1[1] + cell_h / 2.0 - 1.0
        x2_a, y2_a = p2[0] - 10.0, p2[1] - cell_h / 2.0 + 1.0
        canvas.path(
            f"M {_fmt(x1_a)} {_fmt(y1_a)} C {_fmt(x1_a + 18)} {_fmt(y1_a + 10)}, {_fmt(x2_a - 18)} {_fmt(y2_a - 10)}, {_fmt(x2_a)} {_fmt(y2_a)}",
            stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, arrow_end="red",
            bounds=(x1_a, y1_a, x2_a, y2_a),
        )
    for q_from in (1, 2, 3):
        p1 = centers[(2, q_from)]
        p2 = centers[(2, q_from + 1)]
        x1_a, y1_a = p1[0] + 10.0, p1[1] + cell_h / 2.0 - 1.0
        x2_a, y2_a = p2[0] - 10.0, p2[1] - cell_h / 2.0 + 1.0
        canvas.path(
            f"M {_fmt(x1_a)} {_fmt(y1_a)} C {_fmt(x1_a + 18)} {_fmt(y1_a + 10)}, {_fmt(x2_a - 18)} {_fmt(y2_a - 10)}, {_fmt(x2_a)} {_fmt(y2_a)}",
            stroke=PALETTE["ink_3"], stroke_width=1.1, dash="3,2", arrow_end="muted", opacity=0.7,
            bounds=(x1_a, y1_a, x2_a, y2_a),
        )

    # Bottom acoustic waveform slices aligned to frames t1..t4
    ws_y = gy0 + 4 * cell_h + 3 * gap_y + 18.0
    ws_w = 4 * cell_w + 3 * gap_x
    ws_h = 56.0
    canvas.rect(gx0, ws_y, ws_w, ws_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.5)
    canvas.text(gx0 - 10.0, ws_y + ws_h / 2.0, "声波", size=9.4, fill=PALETTE["ink_2"], weight=700, anchor="end")
    w_pts = []
    w_mid = ws_y + 24.0
    for i in range(97):
        u = i / 96.0
        env = 0.45 + 0.55 * abs(math.sin(math.pi * 4.0 * u))
        yv = w_mid - 15.0 * env * (0.65 * math.sin(2 * math.pi * 8.0 * u) + 0.35 * math.sin(2 * math.pi * 19.0 * u))
        w_pts.append((gx0 + 4 + u * (ws_w - 8), yv))
    svg_polyline(canvas, w_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.5)
    for k in range(4):
        tx = gx0 + k * (cell_w + gap_x)
        if k > 0:
            canvas.line(tx - gap_x / 2.0, ws_y + 3, tx - gap_x / 2.0, ws_y + ws_h - 3, stroke=PALETTE["line_strong"], stroke_width=1.0, dash="3,2")
        canvas.text(tx + cell_w / 2.0, ws_y + ws_h - 10, f"t{k+1}", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    bx_m = gx0 + ws_w + 12.0
    bw_m = lx + lw - bx_m - 4.0
    canvas.rect(bx_m, ws_y + 2, bw_m, 24.0, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, rx=4)
    canvas.text(bx_m + bw_m / 2.0, ws_y + 14.0, "4T→T+3 步", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    canvas.rect(bx_m, ws_y + 30, bw_m, 24.0, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    canvas.text(bx_m + bw_m / 2.0, ws_y + 42.0, "启动 +3 帧", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    canvas.text(lx + lw / 2.0, ws_y + ws_h + 18.0, "红弧：因果依赖 · 实心 s4 同步并行", size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # --- Right Panel: True Information-Flow Architecture for Thinker–Talker ---
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = canvas.card(
        rx0, y_cur, right_w, panel_h,
        header="(b) Thinker–Talker 信息流",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )

    # 1. Top Thinker Brain Layer
    th_y = ry + 14.0
    in_x, in_w, in_h = rx + 4.0, 74.0, 82.0
    canvas.rect(in_x, th_y + 6, in_w, in_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5)
    svg_wave(canvas, in_x + 6, th_y + 32, in_w - 12, 12.0, cycles=2.5, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, samples=36)
    canvas.rect(in_x + 10, th_y + 56, in_w - 20, 18, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["border"], stroke_width=0.8, rx=3)
    canvas.text(in_x + in_w / 2.0, th_y + 65, "音/文/视", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=600, anchor="middle")

    bk_x, bk_w, bk_h = in_x + in_w + 26.0, 178.0, 84.0
    canvas.rect(bk_x + 8, th_y, bk_w, bk_h, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=6)
    canvas.rect(bk_x + 4, th_y + 4, bk_w, bk_h, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.1, rx=6)
    canvas.rect(bk_x, th_y + 8, bk_w, bk_h, fill="#FFFFFF", stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.6, rx=6)
    canvas.text(bk_x + bk_w / 2.0, th_y + 25, "Thinker 大脑", size=11.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    canvas.text(bk_x + bk_w / 2.0, th_y + 41, "LLM 主干", size=9.2, fill=PALETTE["ink_3"], anchor="middle")
    att_y = th_y + 76.0
    att_xs = [bk_x + 28.0 + k * 40.0 for k in range(4)]
    for ax in att_xs:
        canvas.circle(ax, att_y, 3.6, fill=SEMANTIC["indigo"]["fg"])
    for i_a, j_a, lift in [(0, 1, 14), (1, 2, 14), (0, 2, 22), (1, 3, 22), (2, 3, 14)]:
        xa, xb = att_xs[i_a], att_xs[j_a]
        canvas.path(
            f"M {_fmt(xa)} {_fmt(att_y - 3)} Q {_fmt((xa + xb) / 2.0)} {_fmt(att_y - lift)}, {_fmt(xb)} {_fmt(att_y - 3)}",
            stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2,
            bounds=(xa, att_y - lift, xb, att_y),
        )

    canvas.path(
        f"M {_fmt(in_x + in_w)} {_fmt(th_y + 48)} C {_fmt(in_x + in_w + 10)} {_fmt(th_y + 48)}, {_fmt(bk_x - 10)} {_fmt(th_y + 48)}, {_fmt(bk_x - 2)} {_fmt(th_y + 48)}",
        stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, arrow_end="indigo",
        bounds=(in_x + in_w, th_y + 44, bk_x, th_y + 52),
    )

    tx_s = bk_x + bk_w + 26.0
    tw_s = rx + rw - tx_s - 4.0
    canvas.path(
        f"M {_fmt(bk_x + bk_w + 8)} {_fmt(th_y + 46)} C {_fmt(bk_x + bk_w + 16)} {_fmt(th_y + 46)}, {_fmt(tx_s - 10)} {_fmt(th_y + 46)}, {_fmt(tx_s - 2)} {_fmt(th_y + 46)}",
        stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.7, arrow_end="indigo",
        bounds=(bk_x + bk_w + 8, th_y + 42, tx_s, th_y + 50),
    )
    canvas.text(tx_s + tw_s / 2.0, th_y + 20, "文本流", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    tk_bw = (tw_s - 9.0) / 4.0
    for k in range(4):
        bx_t = tx_s + k * (tk_bw + 3.0)
        canvas.rect(bx_t, th_y + 34, tk_bw, 26.0, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.1, rx=4)
        canvas.text(bx_t + tk_bw / 2.0, th_y + 47, f"T_{k+1}", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)
    svg_badge(canvas, tx_s + tw_s / 2.0, th_y + 78, "语义推理", color="indigo", font_size=9.2, anchor="middle", mono=False)

    # 2. Middle Bridge: Smooth Bezier h_t projection curves + Stop-Gradient Barrier
    br_top = th_y + 94.0
    br_bot = br_top + 86.0
    br_mid = (br_top + br_bot) / 2.0

    canvas.line(rx + 18.0, br_mid, rx + rw - 18.0, br_mid, stroke=SEMANTIC["red"]["border"], stroke_width=1.3, dash="6,4")
    svg_badge(canvas, rx + rw - 16.0, br_mid, "梯度隔离", color="red", font_size=9.2, anchor="end", mono=False)

    tk_x, tk_w, tk_h = rx + 12.0, 152.0, 92.0
    tk_y = br_bot + 6.0
    src_xs = [bk_x + 36.0, bk_x + 90.0, bk_x + 144.0]
    dst_xs = [tk_x + 34.0, tk_x + 76.0, tk_x + 118.0]
    for sx_b, dx_b in zip(src_xs, dst_xs):
        canvas.path(
            f"M {_fmt(sx_b)} {_fmt(br_top)} C {_fmt(sx_b)} {_fmt(br_mid + 4)}, {_fmt(dx_b)} {_fmt(br_mid - 4)}, {_fmt(dx_b)} {_fmt(tk_y - 3)}",
            stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8, arrow_end="teal",
            bounds=(min(sx_b, dx_b), br_top, max(sx_b, dx_b), tk_y),
        )
    canvas.rect(rx + 150.0, br_mid - 13.0, 114.0, 26.0, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.2, rx=13)
    canvas.text(rx + 207.0, br_mid, "隐态 h_t", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", math_sub_sup=True)

    # 3. Bottom Talker Lightweight Acoustic Head + Causal Vocoder + Real-Time Speech Waveform
    canvas.rect(tk_x + 4, tk_y - 4, tk_w, tk_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=6)
    canvas.rect(tk_x, tk_y, tk_w, tk_h, fill="#FFFFFF", stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, rx=6)
    canvas.text(tk_x + tk_w / 2.0, tk_y + 20, "Talker 声学", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    for k in range(5):
        canvas.rect(tk_x + 18.0 + k * 24.0, tk_y + 42, 18.0, 14.0, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.0, rx=2.5)
    svg_badge(canvas, tk_x + tk_w / 2.0, tk_y + 74, "轻量拆分部署", color="green", font_size=9.0, anchor="middle", mono=False)

    vc_x, vc_w, vc_h = tk_x + tk_w + 24.0, 82.0, 74.0
    vc_y = tk_y + 9.0
    canvas.path(
        f"M {_fmt(tk_x + tk_w)} {_fmt(tk_y + 46)} C {_fmt(tk_x + tk_w + 8)} {_fmt(tk_y + 46)}, {_fmt(vc_x - 8)} {_fmt(vc_y + vc_h / 2.0)}, {_fmt(vc_x - 2)} {_fmt(vc_y + vc_h / 2.0)}",
        stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_end="green",
        bounds=(tk_x + tk_w, vc_y, vc_x, tk_y + tk_h),
    )
    canvas.rect(vc_x, vc_y, vc_w, vc_h, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, rx=6)
    canvas.text(vc_x + vc_w / 2.0, vc_y + 17, "声码器", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    svg_bars(canvas, vc_x + 10, vc_y + 30, vc_w - 20, 36.0, [0.45, 0.85, 0.65, 1.0, 0.55], color="teal")

    ow_x = vc_x + vc_w + 22.0
    ow_w = rx + rw - ow_x - 4.0
    ow_y, ow_h = tk_y + 2.0, 88.0
    canvas.path(
        f"M {_fmt(vc_x + vc_w)} {_fmt(vc_y + vc_h / 2.0)} L {_fmt(ow_x - 2)} {_fmt(vc_y + vc_h / 2.0)}",
        stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_end="green",
        bounds=(vc_x + vc_w, vc_y + 30, ow_x, vc_y + 40),
    )
    canvas.rect(ow_x, ow_y, ow_w, ow_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    out_pts = []
    out_mid = ow_y + 40.0
    for i in range(96):
        u = i / 95.0
        env = (math.sin(math.pi * u) ** 0.45) * (0.45 + 0.55 * math.sin(math.pi * 3.0 * u) ** 2)
        yv = out_mid - 24.0 * env * (0.60 * math.sin(2 * math.pi * 6.5 * u) + 0.40 * math.sin(2 * math.pi * 15.0 * u))
        out_pts.append((ow_x + 6 + u * (ow_w - 12), yv))
    canvas.line(ow_x + 6, out_mid, ow_x + ow_w - 6, out_mid, stroke=PALETTE["line"], stroke_width=0.9)
    svg_polyline(canvas, out_pts, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0)
    canvas.text(ow_x + ow_w / 2.0, ow_y + ow_h - 13, "实时声波", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    canvas.draw_footer(
        "权衡：Delay 单主干压平多码本步数；Thinker–Talker 解耦推理与发声，兼顾防遗忘与部署。",
        y_cur + panel_h + 12.0,
        pad_x=pad_x,
        color="indigo",
    )
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Entrypoint & Automated XML + Bounds Verification
# ---------------------------------------------------------------------------

MVP_SPECS: list[tuple[str, callable]] = [
    ("svg_overview_roadmap.svg", build_overview_roadmap),
    ("svg_00a_wave_to_token.svg", build_00a_wave_to_token),
    ("svg_ch00_quant_clipping.svg", build_ch00_quant_clipping),
    ("svg_ch00_softmax_kl.svg", build_ch00_softmax_kl),
    ("svg_ch03_vq_rvq_fsq.svg", build_ch03_vq_rvq_fsq),
    ("svg_ch03_low_fps_cliff.svg", build_ch03_low_fps_cliff),
    ("svg_ch06_gated_deltanet.svg", build_ch06_gated_deltanet),
    ("svg_ch06_multistream_delay.svg", build_ch06_multistream_delay),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in MVP_SPECS:
        svg_text, canvas = builder()
        out_path = OUT_DIR / filename

        # 1. Strict XML parse check (catches raw '<' / '&' / broken tags)
        try:
            root = validate_svg_xml(svg_text)
        except ET.ParseError as exc:
            failures.append(f"{filename}: XML ParseError: {exc}")
            continue

        # 2. Accessibility check
        role = root.attrib.get("role")
        has_title = root.find("{http://www.w3.org/2000/svg}title") is not None
        if role != "img" or not has_title:
            failures.append(f"{filename}: missing role='img' or <title>")

        # 3. Bounding-box out-of-bounds self-check
        bounds_issues = canvas.validate_bounds(tol=4.0)
        if bounds_issues:
            for issue in bounds_issues:
                failures.append(f"{filename}: {issue}")

        out_path.write_text(svg_text, encoding="utf-8")
        print(
            f"[OK] {out_path.relative_to(ROOT)}  "
            f"({canvas.width:.0f}x{canvas.height:.0f}, {len(svg_text.encode('utf-8'))/1024:.1f} KiB, "
            f"bounds_issues={len(bounds_issues)})"
        )

    if failures:
        print("\n[FAIL] Validation errors detected:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"\nAll {len(MVP_SPECS)} MVP SVG figures generated and passed XML + bounds self-checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
