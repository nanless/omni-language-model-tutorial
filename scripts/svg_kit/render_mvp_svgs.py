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
    LayerStack,
    MatrixCell,
    MatrixGrid,
    NodeGraph,
    PipelineFlow,
    PipelineStage,
    StackLayer,
    SvgCanvas,
    TimelineMarker,
    TimelineTrack,
    TimelineTracks,
    TrackSegment,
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
        subtitle="四列知识流严格按零先用后定义推进；配合 00a 15 分钟入门实验与附录 A–C 随时按需查表",
        legend=[
            ("信号与表征", "teal"),
            ("编解码与主干", "amber"),
            ("理解与前沿", "indigo"),
            ("实时与部署", "green"),
            ("对齐与安全门禁", "red"),
        ],
        footer=(
            "Track A · 周末速览与工程选型（6～8 小时）：00a → 第 0 章 1A → 第 1、9～10、11.2、14.2～14.3、15 章\n"
            "Track B · 零基础核心主线（约 6 周）：00a → 第 0～16 章（首遍跳过进阶与证明）→ HB-07 端到端实战\n"
            "Track C · DSP / LLM 精准直通（2～4 周）：直攻第 3、5～6、9～14 章（DSP 补 Ch18 · LLM 补 Ch1–2）→ HB-07\n"
            "Track D · 前沿深研与全栈复现（10～14 周）：Track B ＋ 进阶节 ＋ 附录 C ＋ 第 17～20 章 ＋ HB-00～07"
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
    c.text(x + w / 2.0, bar_y + 18, "级联 1150 ms", size=8.2, fill=SEMANTIC["red"]["dark"], anchor="middle")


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
            phase="声学前端域 (Ch00 / Ch02)",
        ),
        PipelineStage(
            "② 帧特征与降采样",
            "25 ms 加窗短时傅里叶变换提取 40 维 Log-Mel，再经 2×/8× 因果卷积压低帧率。",
            badge="100 → 12.5 Hz",
            color="teal",
            arrow_label="量化",
            glyph_fn=_glyph_mel_frames,
            glyph_h=82.0,
            phase="声学前端域 (Ch00 / Ch02)",
        ),
        PipelineStage(
            "③ 神经离散 Token",
            "经 VQ / RVQ / FSQ 将每帧映射为有限码本索引；压缩 >200× 且保留语调、停顿与音色。",
            badge="压缩 >200×",
            color="indigo",
            arrow_label="建模",
            glyph_fn=_glyph_rvq_tokens,
            glyph_h=82.0,
            phase="编解码与主干域 (Ch03 / Ch06)",
        ),
        PipelineStage(
            "④ 全模态 LM 推理",
            "文本 token 与音频 token 在同一 Transformer 中联合预测，跳过传统 ASR→LLM→TTS 信息瓶颈。",
            badge="图文声统一",
            color="amber",
            arrow_label="还原",
            glyph_fn=_glyph_lm_stream,
            glyph_h=82.0,
            phase="编解码与主干域 (Ch03 / Ch06)",
        ),
        PipelineStage(
            "⑤ 流式语音输出",
            "因果声码器边吐码边合成波形；原生全双工首响 320 ms，较传统级联 1150 ms 提速 3.59×。",
            badge="TTFA 320 ms",
            color="green",
            glyph_fn=_glyph_vocoder_out,
            glyph_h=82.0,
            phase="实时交互域 (Ch09)",
        ),
    ]
    layout = PipelineFlow(
        "声音怎样变成大模型的 Token 并说出口：00a 快速上手全景流水线",
        stages,
        subtitle="对照 first_omni_lab.py 15 分钟零 GPU 首实验，一图串联全书从波形采样、离散压缩到低延迟发声的主干路径",
        footer="动手观察锚点：先运行 00a 纯 NumPy 脚本（--q-max 1）对比 Q=8 → Q=1（1.20 → 0.15 kbps）的 Log-Mel 重建 SNR 暴跌（15.19 → 6.86 dB），再打开浏览器 Lab 1 亲耳听清“语义尚存但音色变闷”。",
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
        "图 168 · 声波均匀量化台阶、±Δ/2 锯齿误差与过载削波对比（Ch00 §0.1.2）",
        cols,
        subtitle="为什么 16-bit 录音既要足够位深压低本底台阶噪声，又不能把音量推满到 0 dBFS？三栏几何一眼看透",
        footer="公式速记：满幅正弦波 SQNR = 6.02·B + 1.76 dB；若考虑人声波峰因数 CF ≈ 12 dB（较正弦 3 dB 高 9 dB），有效动态范围须预留对应净空。",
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
        "图 169 · 从余弦打分到稳定 Softmax 与非对称 KL 散度一图通（Ch00 §0.1.3–0.1.4）",
        stages,
        subtitle="三步打通大模型最核心的概率链条：向量相似度 → 温度控制概率分布 → 为什么 SFT 容易音色发闷而 RL 能锐化清晰度",
        footer="直觉锚点：语音同一句话有多种合法韵律（双峰 P）；仅用前向 KL / MSE 拟合易在两峰之间吐出“模糊平均音”，而反向 KL / 扩散流匹配能精准落入单峰。",
        footer_color="indigo",
        width=1140.0,
        gap=32.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch03_vq_rvq_fsq.svg — VQ vs RVQ vs FSQ vs Voxtral Hybrid
# ---------------------------------------------------------------------------

def _glyph_vq(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    cx, cy = x + w * 0.50, y + h * 0.52
    # Voronoi-like region lines
    c.line(x + 12, cy + 4, x + w - 12, cy - 10, stroke=PALETTE["line"], stroke_width=1.0, dash="3,3")
    c.line(cx - 4, y + 10, cx + 10, y + h - 10, stroke=PALETTE["line"], stroke_width=1.0, dash="3,3")
    # Centroids
    pts = [(x + w * 0.25, y + h * 0.30), (x + w * 0.72, y + h * 0.28), (x + w * 0.28, y + h * 0.74), (x + w * 0.75, y + h * 0.72)]
    for i, (px, py) in enumerate(pts):
        is_dead = i == 3
        c.circle(px, py, 5.0, fill=PALETTE["line"] if is_dead else SEMANTIC["amber"]["soft"],
                 stroke=PALETTE["muted"] if is_dead else SEMANTIC["amber"]["fg"], stroke_width=1.4)
    # Input vector z_e snapping to nearest centroid
    zx, zy = x + w * 0.56, y + h * 0.36
    c.circle(zx, zy, 3.8, fill=SEMANTIC["red"]["fg"])
    c.line(zx, zy, pts[1][0] - 5, pts[1][1] + 2, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, arrow_end="red")
    c.text(zx - 6, zy + 11, "z_e", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(pts[3][0], pts[3][1] + 13, "死码", size=8.6, fill=PALETTE["muted"], anchor="middle")


def _glyph_rvq(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    p0 = (x + 18, y + h - 18)
    p1 = (x + w * 0.54, y + h * 0.44)
    p2 = (x + w * 0.76, y + h * 0.26)
    p3 = (x + w * 0.84, y + h * 0.20)
    c.line(p0[0], p0[1], p1[0], p1[1], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2, arrow_end="teal")
    c.line(p1[0], p1[1], p2[0], p2[1], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.9, arrow_end="amber")
    c.line(p2[0], p2[1], p3[0], p3[1], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.7, arrow_end="indigo")
    c.circle(p3[0] + 4, p3[1] - 2, 3.8, fill=SEMANTIC["red"]["fg"])
    c.text(x + w * 0.42, y + h * 0.78, "q=1 粗语义", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(x + w * 0.44, y + h * 0.24, "q=2 残差", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(x + w * 0.88, y + h * 0.50, "q=3..Q 细声学", size=8.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")


def _glyph_fsq(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    # 5x3 regular lattice (implicit Cartesian grid, zero codebook table)
    gx0, gy0 = x + 22, y + 18
    dx = (w - 44) / 4.0
    dy = (h - 38) / 2.0
    for r in range(3):
        c.line(gx0, gy0 + r * dy, gx0 + 4 * dx, gy0 + r * dy, stroke=PALETTE["line"], stroke_width=0.9)
    for col in range(5):
        c.line(gx0 + col * dx, gy0, gx0 + col * dx, gy0 + 2 * dy, stroke=PALETTE["line"], stroke_width=0.9)
    for r in range(3):
        for col in range(5):
            is_hit = (r == 1 and col == 3)
            c.circle(
                gx0 + col * dx, gy0 + r * dy,
                4.8 if is_hit else 3.2,
                fill=SEMANTIC["green"]["fg"] if is_hit else SEMANTIC["green"]["soft"],
                stroke=SEMANTIC["green"]["fg"], stroke_width=1.2,
            )
    zx, zy = gx0 + 2.65 * dx, gy0 + 1.32 * dy
    c.circle(zx, zy, 3.5, fill=SEMANTIC["red"]["fg"])
    c.line(zx, zy, gx0 + 3 * dx - 4, gy0 + 1 * dy + 4, stroke=SEMANTIC["red"]["fg"], stroke_width=1.4, arrow_end="red")
    c.text(x + w / 2.0, y + h - 5, "round(tanh(z)) 逐维格点", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)


def _glyph_voxtral_hybrid(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    # Split input -> Top Semantic VQ + Bottom Acoustic 36D FSQ -> 12.5 Hz joint frame
    in_w = 42.0
    mid_x = x + in_w + 18
    br_w = w - in_w - 26
    c.rect(x + 4, y + h * 0.34, in_w, h * 0.32, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=4)
    c.text(x + 4 + in_w / 2.0, y + h * 0.50, "12.5Hz", size=8.6, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    # Top branch: Semantic VQ
    c.rect(mid_x, y + 8, br_w, h * 0.36, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.2, rx=4.5)
    c.text(mid_x + br_w / 2.0, y + 8 + h * 0.18, "语义支路：1 级 VQ", size=9.3, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    # Bottom branch: Acoustic 36D FSQ
    c.rect(mid_x, y + h * 0.54, br_w, h * 0.36, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=4.5)
    c.text(mid_x + br_w / 2.0, y + h * 0.72, "声学支路：36D FSQ", size=9.3, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    # Branch arrows
    c.line(x + 4 + in_w, y + h * 0.44, mid_x - 3, y + 8 + h * 0.18, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, arrow_end="teal")
    c.line(x + 4 + in_w, y + h * 0.56, mid_x - 3, y + h * 0.72, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.3, arrow_end="indigo")


def build_ch03_vq_rvq_fsq() -> tuple[str, SvgCanvas]:
    cols = [
        CompareColumn(
            "① 单码本 VQ",
            subtitle="单次最近邻 · 1 流极简",
            glyph_fn=_glyph_vq,
            glyph_h=112.0,
            bullets=[
                "每帧只查 1 次码本，LM 直接单流自回归预测（如 WavTokenizer / CosyVoice）。",
                "须靠 EMA 更新与死码重启防码本坍塌；单码本难以兼顾超高音质与词表可控。",
            ],
            badge="零多流编排",
            color="amber",
        ),
        CompareColumn(
            "② 残差量化 RVQ",
            subtitle="Q 级级联残差 · 弹性码率",
            glyph_fn=_glyph_rvq,
            glyph_h=112.0,
            bullets=[
                "第 1 级抓语义轮廓，后续各级逐层拟合剩余误差（EnCodec / Mimi Split-RVQ）。",
                "支持码率裁剪与高保真重建，但后端 LM 须引入 Delay Pattern 或深度解码器。",
            ],
            badge="码率弹性高",
            color="teal",
        ),
        CompareColumn(
            "③ 隐式网格 FSQ",
            subtitle="无需码本表 · 0% 死码",
            glyph_fn=_glyph_fsq,
            glyph_h=112.0,
            bullets=[
                "每维先有界压缩再四舍五入到固定整数格点，码本大小 = ∏ L_i（如 NVIDIA NanoCodec）。",
                "无需辅助 commitment loss 与死码重启，利用率近 100%，但大码本组合数受维度约束。",
            ],
            badge="100% 码本利用",
            color="green",
        ),
        CompareColumn(
            "④ Voxtral 混合 VQ+FSQ",
            subtitle="2603.25551 · 12.5 Hz 双支路",
            glyph_fn=_glyph_voxtral_hybrid,
            glyph_h=112.0,
            bullets=[
                "语义支路用 1 级 VQ 对齐语言内容，声学支路用 36 维 FSQ 无死码刻画音色与副语言。",
                "规避深层 RVQ 逐级误差漂移，兼得语言模型易预测性与多语高保真声学细节。",
            ],
            badge="2026 混合新范式",
            color="indigo",
        ),
    ]
    layout = CompareSplit(
        "神经音频离散化四代范式对照：单码本 VQ vs 残差 RVQ vs 隐式网格 FSQ vs Voxtral 混合（Ch03）",
        cols,
        subtitle="从有表最近邻查找、逐级残差逼近、无表规则格点到语义/声学异构混合，看清每种方案的几何机理与工程取舍",
        footer="选型口诀：极简单流 TTS 选单码本/FSQ；全双工低码率弹性流选 Split-RVQ（如 Mimi 12.5 Hz）；高音质多语全模态重点关注混合 VQ+FSQ（Voxtral Codec）。",
        footer_color="indigo",
        width=1140.0,
        col_gap=14.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch03_low_fps_cliff.svg — Streaming 6.25 Hz Floor vs Offline 1.6-3.1 Hz
# ---------------------------------------------------------------------------

def build_ch03_low_fps_cliff() -> tuple[str, SvgCanvas]:
    tracks = [
        TimelineTrack(
            "50 Hz 传统高帧率",
            "EnCodec / Whisper 前端\n20 ms/帧",
            [
                TrackSegment(0, 20, "20", color="slate"),
                TrackSegment(22, 42, "", color="slate"),
                TrackSegment(44, 64, "", color="slate"),
                TrackSegment(66, 86, "20 ms/帧（序列过长：500 tok / 10 s）", color="slate"),
            ],
            color="slate",
        ),
        TimelineTrack(
            "12.5 Hz 流式甜点",
            "Mimi / Qwen3-TTS / Voxtral\n80 ms/帧",
            [
                TrackSegment(0, 80, "第 1 帧 80 ms", color="green"),
                TrackSegment(82, 162, "第 2 帧 80 ms", color="green"),
                TrackSegment(164, 244, "第 3 帧", color="green"),
                TrackSegment(246, 326, "第 4 帧（兼顾低延迟与短序列）", color="green"),
            ],
            color="green",
        ),
        TimelineTrack(
            "6.25–7.5 Hz 流式下界",
            "VibeVoice 7.5 Hz / AuT 6.25 Hz",
            [
                TrackSegment(0, 133, "7.5 Hz = 133 ms", color="teal"),
                TrackSegment(135, 295, "6.25 Hz = 160 ms", sublabel="逼近互动红线", color="amber"),
            ],
            color="amber",
        ),
        TimelineTrack(
            "3.125 Hz 离线压缩",
            "arXiv:2606.16969 · 仍可高质量重建",
            [
                TrackSegment(0, 320, "仅攒齐第 1 帧已耗 320 ms（已超全双工 TTFA 目标！）", sublabel="声学信息未塌陷，但实时流式不可接受", color="indigo"),
                TrackSegment(324, 644, "第 2 帧 320 ms", color="indigo", dashed=True),
            ],
            color="indigo",
        ),
        TimelineTrack(
            "1.56 Hz 极限离线",
            "arXiv:2606.16969 · 640 ms/帧突破",
            [
                TrackSegment(0, 640, "单帧跨度 640 ms（长音频离线理解/检索可用，打破“6.25 Hz 音素碰撞悬崖”旧说）", sublabel="信息论可压至 1.6–3.1 Hz；制约全双工的是因果攒帧物理延迟", color="red", dashed=True),
            ],
            color="red",
        ),
    ]
    layout = TimelineTracks(
        "流式 6.25 Hz 攒帧物理下界 vs arXiv:2606.16969 离线 1.6–3.1 Hz 突破（Ch03）",
        tracks,
        t_min=0.0,
        t_max=660.0,
        ticks=[(0, "0 ms"), (80, "80 ms"), (160, "160 ms"), (320, "320 ms"), (480, "480 ms"), (640, "640 ms")],
        markers=[
            TimelineMarker(160.0, "6.25 Hz 单帧攒帧线 (160 ms)", color="amber"),
            TimelineMarker(320.0, "全双工首响红线 (~320 ms)", color="red"),
        ],
        axis_label="严格线性单帧因果攒帧时长 Δt = 1000 / f_r (ms) — 未计入网络与模型推理耗时",
        subtitle="关键理论纠偏：arXiv:2606.16969 证伪了“低于 6.25 Hz 必发音素碰撞悬崖”的旧假设；实时流式止步 6.25–12.5 Hz 的真正瓶颈是物理攒帧延迟",
        legend=[
            ("流式安全甜点 (80 ms)", "green"),
            ("流式物理边界 (133–160 ms)", "amber"),
            ("离线可行 / 流式超时 (320–640 ms)", "indigo"),
            ("全双工延迟红线", "red"),
        ],
        footer="工程边界结论：实时全双工对话选 12.5 Hz（80 ms/帧）或 7.5/6.25 Hz（133–160 ms/帧）；离线长录音理解与摘要可借助 1.6–3.1 Hz 超低帧率大幅压缩上下文长度。",
        footer_color="amber",
        width=1140.0,
        label_col_w=236.0,
        row_h=64.0,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 7. figures/svg/svg_ch06_gated_deltanet.svg — Gated DeltaNet Blackboard + 3:1 Stack
# ---------------------------------------------------------------------------

def _side_deltanet_blackboard(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    # Formula banner at top of right panel
    c.rect(x, y, w, 38, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    c.text(x + w / 2.0, y + 12, "S_t = α_t·S_{t-1} + β_t·(v_t - α_t·S_{t-1}k_t)·k_t^T", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True, math_sub_sup=True)
    c.text(x + w / 2.0, y + 28, "直觉三步：按标签 k_t 查旧字 → 算(新字 - 旧字)差额 → 原地擦旧写新，显存恒定 O(1)", size=9.8, fill=PALETTE["ink_2"], anchor="middle", math_sub_sup=True)

    # 3-Step numeric walkthrough on 2x2 magnetic blackboard (Slot 1: Beijing -> Shanghai; Slot 2: Tomorrow untouched!)
    step_y = y + 48
    step_h = 136.0
    gap = 14.0
    bw = (w - 2 * gap) / 3.0

    # Step 1: Old blackboard S_{t-1}
    x1 = x
    c.rect(x1, step_y, bw, step_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(x1 + bw / 2.0, step_y + 15, "① 旧黑板 S_{t-1}", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle", math_sub_sup=True)
    # 2x2 grid
    gx1 = x1 + (bw - 144) / 2.0
    svg_grid_cells(
        c, gx1, step_y + 30, 2, 2, 70, 28,
        lambda r, col: (
            ["2", "-1", "4", "3"][r * 2 + col],
            SEMANTIC["amber"]["soft"] if col == 0 else SEMANTIC["teal"]["soft"],
            SEMANTIC["amber"]["fg"] if col == 0 else SEMANTIC["teal"]["border"],
        ),
        gap=4.0, font_size=10.5,
    )
    c.text(gx1 + 35, step_y + 100, "槽1:北京", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(gx1 + 109, step_y + 100, "槽2:明天", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(x1 + bw / 2.0, step_y + 120, "固定 d_v × d_k 矩阵", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True, math_sub_sup=True)

    # Arrow 1 -> 2
    c.line(x1 + bw + 2, step_y + step_h * 0.45, x1 + bw + gap - 2, step_y + step_h * 0.45, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="ink")

    # Step 2: Query old & compute delta for slot 1 (k_t = [1, 0]^T, v_t = [5, -2]^T)
    x2 = x1 + bw + gap
    c.rect(x2, step_y, bw, step_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.15, rx=6)
    c.text(x2 + bw / 2.0, step_y + 15, "② 查旧算差 (α=1, β=1)", size=10.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(x2 + 10, step_y + 39, "标签键 k_t = [1, 0]^T", size=9.6, fill=PALETTE["ink_2"], mono=True, math_sub_sup=True)
    c.text(x2 + 10, step_y + 58, "读旧 S_{t-1}k_t = [2, 4]^T", size=9.6, fill=PALETTE["ink_2"], mono=True, math_sub_sup=True)
    c.text(x2 + 10, step_y + 77, "新值 v_t = [5, -2]^T (上海)", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True, math_sub_sup=True)
    c.rect(x2 + 8, step_y + 92, bw - 16, 34, fill="#FFFFFF", stroke=SEMANTIC["amber"]["fg"], stroke_width=1.0, rx=4)
    c.text(x2 + bw / 2.0, step_y + 103, "差额 Δ = v_t - 旧值", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", math_sub_sup=True)
    c.text(x2 + bw / 2.0, step_y + 118, "= [5-2, -2-4] = [3, -6]^T", size=9.4, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True, math_sub_sup=True)

    # Arrow 2 -> 3
    c.line(x2 + bw + 2, step_y + step_h * 0.45, x2 + bw + gap - 2, step_y + step_h * 0.45, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.5, arrow_end="teal")

    # Step 3: Overwritten blackboard S_t
    x3 = x2 + bw + gap
    c.rect(x3, step_y, bw, step_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
    c.text(x3 + bw / 2.0, step_y + 15, "③ 原地覆写 S_t", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", math_sub_sup=True)
    gx3 = x3 + (bw - 144) / 2.0
    svg_grid_cells(
        c, gx3, step_y + 30, 2, 2, 70, 28,
        lambda r, col: (
            ["5", "-1", "-2", "3"][r * 2 + col],
            SEMANTIC["green"]["fg"] if col == 0 else SEMANTIC["teal"]["soft"],
            SEMANTIC["green"]["fg"] if col == 0 else SEMANTIC["teal"]["border"],
        ),
        gap=4.0, font_size=10.5,
    )
    c.text(gx3 + 35, step_y + 100, "槽1:上海✓", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(gx3 + 109, step_y + 100, "槽2:原样✓", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(x3 + bw / 2.0, step_y + 120, "旧值清零 · 槽 2 零串音", size=9.2, fill=SEMANTIC["green"]["dark"], weight=600, anchor="middle")

    # Bottom contrast card: Additive Linear Attn vs DeltaNet + Capacity Boundary
    bot_y = step_y + step_h + 14
    bot_h = max(62.0, y + h - bot_y - 2)
    c.rect(x, bot_y, w, bot_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    c.text(x + 12, bot_y + 17, "对比反例与几何失效边界：", size=10.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(x + 12, bot_y + 36, "• 老式加性线性注意力不擦旧字，直接把上海加到北京上，槽 1 糊成 [2+5, 4-2] = [7, 2] 串音。", size=10.0, fill=PALETTE["ink_2"])
    c.multiline_text(
        x + 12,
        bot_y + 49,
        ["• 几何容量上限：d_k 维空间最多容纳 d_k 个正交槽，超长话题必斜向刮花 → 故须每 4 层留 1 层全 GQA！"],
        size=10.0,
        line_height=1.45,
        fill=PALETTE["ink_2"],
        math_sub_sup=True,
    )


def build_ch06_gated_deltanet() -> tuple[str, SvgCanvas]:
    layers = [
        StackLayer(
            "第 1 层 · Gated DeltaNet",
            "门控遗忘 α_t + 误差原地覆写；状态矩阵尺寸恒定，不随对话时长增长。",
            right_note="O(1) 恒定状态",
            color="teal",
        ),
        StackLayer(
            "第 2 层 · Gated DeltaNet",
            "继续沿 12.5 Hz 音频流增量刷新局部声学与话轮记忆，零 KV 膨胀。",
            right_note="O(1) 恒定状态",
            color="teal",
        ),
        StackLayer(
            "第 3 层 · Gated DeltaNet",
            "75% 骨干层数锁死固定显存，撑起 1 小时+ 长音频高并发推理。",
            right_note="O(1) 恒定状态",
            color="teal",
        ),
        StackLayer(
            "第 4 层 · 全注意力 GQA（每 4 层 1 层）",
            "保留 25% 精确跨段全局检索，承接超 d_k 正交槽容量后的精确回查。",
            right_note="O(T) 精确 KV",
            color="indigo",
            dashed=True,
        ),
    ]
    layout = LayerStack(
        "Gated DeltaNet 定长磁力黑板原地覆写与 3:1 混合骨干层叠图（Ch06 式 6-28）",
        layers,
        subtitle="Qwen3.5/3.8-Omni 与 ZONOS3 核心长上下文机制：左看 3:1 层叠显存分工，右看 2×2 黑板 30 秒手算验算",
        stack_heading="(a) 3:1 混合骨干重复模块（× N 组）",
        direction="bottom_to_top",
        side_heading="(b) 2×2 磁力黑板“查旧→算差→原地覆写”步进图解",
        side_color="amber",
        side_fn=_side_deltanet_blackboard,
        left_ratio=0.45,
        footer="工程收益：3:1 混合骨干让 75% 层显存从 O(T) 降至 O(1)，同时由 25% 全注意力层承接“大海捞针”精确召回（对应 Ch06 式 6-28 与练习 E06-16）。",
        footer_color="teal",
        width=1140.0,
        math_sub_sup=True,
    )
    return layout.render()


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch06_multistream_delay.svg — Delay Pattern 4x4 vs Thinker-Talker
# ---------------------------------------------------------------------------

def _side_thinker_talker(c: SvgCanvas, x: float, y: float, w: float, h: float) -> None:
    # Top brain: Thinker (LLM)
    th_h = 84.0
    c.rect(x, y + 4, w, th_h, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.4, rx=6.5)
    c.text(x + 12, y + 20, "大脑 · Thinker（大参数多模态 LLM，如 7B–30B）", size=11.4, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(x + 12, y + 40, "• 统一理解音频 / 文本 / 视频输入，负责深层推理、工具调用与文本 token 生成。", size=10.1, fill=PALETTE["ink_2"])
    c.text(x + 12, y + 58, "• 关键防线：隔离高频声学重建梯度，保护数学/代码推理免受“语音税”侵蚀。", size=10.1, fill=PALETTE["ink_2"])
    svg_badge(c, x + w - 10, y + 20, "专注理解与推理", color="indigo", font_size=9.8, anchor="end")

    # Stream interface arrow between Thinker and Talker
    mid_y1 = y + 4 + th_h
    mid_y2 = mid_y1 + 34
    cx = x + w * 0.50
    c.line(cx, mid_y1 + 2, cx, mid_y2 - 3, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")
    svg_badge(c, cx + 10, (mid_y1 + mid_y2) / 2.0, "隐状态 h_t + 实时文本流（单向隔离梯度）", color="teal", font_size=9.8, anchor="start", mono=False)

    # Bottom mouth: Talker (Lightweight Speech Head + Vocoder)
    tk_h = 84.0
    c.rect(x, mid_y2, w, tk_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, rx=6.5)
    c.text(x + 12, mid_y2 + 18, "小脑 / 发声口 · Talker（轻量语音头 + 因果声码器）", size=11.4, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(x + 12, mid_y2 + 38, "• 边接收 Thinker 隐态边因果预测低帧率声学码本，支持首词即出声（低 TTFA）。", size=10.1, fill=PALETTE["ink_2"])
    c.text(x + 12, mid_y2 + 56, "• 可独立量化与部署拆分（Thinker Prefill 算力密集 vs Talker 带宽密集）。", size=10.1, fill=PALETTE["ink_2"])
    svg_badge(c, x + w - 10, mid_y2 + 18, "低延迟流式发声", color="green", font_size=9.8, anchor="end")

    # Compact tradeoff strip at bottom
    cmp_y = mid_y2 + tk_h + 12
    cmp_h = max(46.0, y + h - cmp_y - 2)
    c.rect(x, cmp_y, w, cmp_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5)
    c.text(x + 10, cmp_y + 15, "架构选型对照（Delay Pattern vs Thinker–Talker）：", size=10.2, fill=PALETTE["ink"], weight=700)
    c.text(x + 10, cmp_y + 33, "Delay 仅 1 个统一主干（极简、适合 Moshi/音乐）；Thinker–Talker 解耦最稳（Qwen-Omni 标配）。", size=9.8, fill=PALETTE["ink_2"])


def build_ch06_multistream_delay() -> tuple[str, SvgCanvas]:
    # 4 codebooks (q=1..4) x 7 autoregressive steps (s=1..7) showing classic 1-step Delay Pattern staircase
    row_labels = ["CB1 语义 (Δ=0)", "CB2 残差 (Δ=1)", "CB3 残差 (Δ=2)", "CB4 细节 (Δ=3)"]
    col_labels = ["s=1", "s=2", "s=3", "s=4", "s=5", "s=6", "s=7"]
    row_colors = ["teal", "amber", "indigo", "green"]

    cells: list[list[MatrixCell]] = []
    for q in range(4):
        row: list[MatrixCell] = []
        for s_idx in range(7):
            src_frame = s_idx + 1 - q
            if src_frame < 1 or src_frame > 4:
                row.append(MatrixCell("PAD", color="slate", filled=False, dashed=True))
            else:
                # Highlight the full active parallel column s=4 (index 3)
                is_diag_step = (s_idx == 3)
                row.append(
                    MatrixCell(
                        f"a({src_frame},{q+1})",
                        color=row_colors[q],
                        filled=is_diag_step,
                        subtext="同步步" if is_diag_step else "",
                    )
                )
        cells.append(row)

    layout = MatrixGrid(
        "多码本并行编排对照：Delay Pattern 4×4 阶梯对齐 vs Thinker–Talker 双脑解耦（Ch06）",
        row_labels,
        col_labels,
        cells,
        matrix_heading="(a) Delay Pattern 4×4 阶梯对齐（实心列 s=4 同步并行预测）",
        matrix_note="每层码本依次右移 1 步（Δ = q - 1）：s=4 一步内并行吐出 [a(4,1), a(3,2), a(2,3), a(1,4)]，把串行 4×T 步压回 T+3 步；代价是额外 Q-1=3 帧启动延迟。",
        side_heading="(b) Thinker–Talker 双脑解耦（Qwen2.5 / 3 / 3.5-Omni 范式）",
        side_color="indigo",
        side_fn=_side_thinker_talker,
        left_ratio=0.51,
        subtitle="解决 RVQ 多码本序列爆炸的两条主流架构路线：单主干错位并行（左）与理解/发声双系统解耦（右）",
        legend=[
            ("CB1 粗语义流", "teal"),
            ("CB2–CB4 细声学残差流", "amber"),
            ("启动/收尾空洞 PAD", "slate"),
            ("双脑理解/推理主干", "indigo"),
            ("低延迟发声头", "green"),
        ],
        footer="核心对比：Delay Pattern 用 1 套主干靠错位阶梯兼顾条件依赖与并行效率；Thinker–Talker 把语言推理与声学发声彻底解耦，兼顾防遗忘与拆分部署。",
        footer_color="indigo",
        width=1140.0,
        cell_h=44.0,
    )
    return layout.render()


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
