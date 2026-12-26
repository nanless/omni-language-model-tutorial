#!/usr/bin/env python3
"""Render the 8 Wave 2 core vector SVG diagrams into figures/svg/.

Uses the warm-paper editorial SVG engine in scripts/svg_kit/layouts.py
(background #F6F4EE, card #FFFFFF, ink #14191F, 5 low-saturation semantic
hues, zero external assets, role="img" + <title>, strict linear scales < 1%
error) and runs automated XML + bounding-box self-checks.

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/render_wave2_svgs.py
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Callable
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.svg_kit.layouts import (
    PALETTE,
    SEMANTIC,
    SvgCanvas,
    color_token,
    estimate_text_width,
    svg_badge,
    svg_polyline,
    svg_wave,
    validate_svg_xml,
    wrap_text,
)

OUT_DIR = ROOT / "figures" / "svg"


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-3:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_ch01_v2v_waterfall.svg
#    Legacy Cascade (1,150 ms) vs Streaming Cascade (~550 ms) vs Native S2S (320 ms)
# ---------------------------------------------------------------------------

def build_ch01_v2v_waterfall() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    # Tracks: strictly linear 0 .. 1200 ms
    t_min, t_max = 0.0, 1200.0
    tracks = [
        {
            "name": "人类自然对话参考",
            "sub": "Stivers et al. (2009) · 含预起跑",
            "total": 200,
            "badge": "200 ms 基准",
            "color": "green",
            "segs": [
                (0, 200, "停顿 200 ms", "", "green"),
            ],
            "note": "听尾音前 400 ms 已提前起跑",
        },
        {
            "name": "① 传统未优化级联",
            "sub": "VAD + ASR + LLM + TTS + 网络",
            "total": 1150,
            "badge": "1,150 ms (+950)",
            "color": "red",
            "segs": [
                (0, 300, "VAD/EOT", "300", "amber"),
                (300, 500, "ASR", "200", "teal"),
                (500, 850, "LLM 首词", "350", "indigo"),
                (850, 1070, "TTS 首包", "220", "red"),
                (1070, 1150, "网络", "80", "slate"),
            ],
            "note": "",
        },
        {
            "name": "② 流式优化级联",
            "sub": "语义 EOT + 流式 ASR/LLM/TTS",
            "total": 550,
            "badge": "550 ms (2.09×)",
            "color": "amber",
            "segs": [
                (0, 150, "语义EOT", "150", "amber"),
                (150, 250, "流ASR", "100", "teal"),
                (250, 390, "首词LLM", "140", "indigo"),
                (390, 490, "流TTS", "100", "red"),
                (490, 550, "网", "60", "slate"),
            ],
            "note": "叠加投机预生成可进一步压至 370–410 ms",
        },
        {
            "name": "③ 原生全双工 S2S",
            "sub": "端到端因果音频流（免文本转写）",
            "total": 320,
            "badge": "320 ms (3.59×)",
            "color": "teal",
            "segs": [
                (0, 80, "编码", "80", "teal"),
                (80, 180, "双流主干", "100", "indigo"),
                (180, 240, "解码", "60", "green"),
                (240, 320, "网络", "80", "slate"),
            ],
            "note": "纯因果内核 240 ms · 逼近人类 200 ms 节拍",
        },
    ]

    # Verify strict additive consistency
    for tr in tracks:
        assert tr["segs"][-1][1] == tr["total"], f"Sum mismatch in {tr['name']}"

    row_h = 66.0
    row_gap = 14.0
    board_top_pad = 38.0
    axis_h = 40.0
    board_h = board_top_pad + len(tracks) * row_h + (len(tracks) - 1) * row_gap + axis_h + 14.0

    title = "端到端语音延迟瀑布对比：传统级联（1,150 ms）vs 流式级联（550 ms）vs 原生全双工（320 ms）"
    subtitle = "严格线性时间轴（0–1,200 ms）：拆解串行等待如何把响应拖慢至人类 200 ms 自然停顿的 5.75 倍，以及全双工如何削掉中间瓶颈"
    footer = (
        "定量结论（对齐 Ch01 §1.4.2 与 E01-10）：传统级联 300+200+350+220+80 = 1,150 ms（噪声下 VAD 拖长可达 1,500 ms）；"
        "流式优化级联靠边听边译压至 ~550 ms（深度投机 370–410 ms）；原生 S2S 内核仅 240 ms、含 80 ms 网络缓冲总计 320 ms，较传统级联提速 3.59×。"
    )
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + 22.0 + board_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)
    y_cur = c.draw_legend(
        [
            ("VAD / 语义端点", "amber"),
            ("声学编码 / 流式 ASR", "teal"),
            ("语言模型推理 / 双流主干", "indigo"),
            ("TTS 首包合成", "red"),
            ("流式声码器解码 / 人类基准", "green"),
            ("网络传输缓冲", "slate"),
        ],
        y_cur + 2,
        pad_x=pad_x,
    )

    # Main board
    board_y = y_cur + 2
    c.rect(pad_x, board_y, avail_w, board_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.2, rx=7)

    label_w = 212.0
    right_badge_w = 132.0
    plot_x0 = pad_x + label_w + 14.0
    plot_x1 = pad_x + avail_w - right_badge_w - 16.0
    plot_w = plot_x1 - plot_x0

    def to_x(ms: float) -> float:
        return plot_x0 + (ms - t_min) / (t_max - t_min) * plot_w

    tracks_y0 = board_y + board_top_pad
    tracks_y1 = tracks_y0 + len(tracks) * row_h + (len(tracks) - 1) * row_gap

    # Vertical grid ticks
    for tick in [0, 200, 400, 600, 800, 1000, 1200]:
        tx = to_x(tick)
        c.line(tx, tracks_y0 - 4, tx, tracks_y1 + 6, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(tx, tracks_y1 + 19, f"{tick} ms", size=10.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Row backdrops + left labels + right summary badges
    for idx, tr in enumerate(tracks):
        ry = tracks_y0 + idx * (row_h + row_gap)
        tok = color_token(tr["color"])
        # Left card
        c.rect(pad_x + 10, ry, label_w - 6, row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=5)
        c.text(pad_x + 20, ry + 22, tr["name"], size=11.6, fill=tok["dark"], weight=700)
        c.text(pad_x + 20, ry + 45, tr["sub"], size=9.6, fill=PALETTE["ink_3"])
        # Lane track
        c.rect(plot_x0, ry + 6, plot_w, row_h - 12, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
        # Right badge
        bx = plot_x1 + 10
        c.rect(bx, ry + 14, right_badge_w - 8, row_h - 28, fill=tok["soft"], stroke=tok["border"], stroke_width=1.1, rx=5)
        c.text(bx + (right_badge_w - 8) / 2.0, ry + row_h / 2.0, tr["badge"], size=10.2, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    # Reference dashed line at 200 ms (human pause) & 550 ms (streaming cascade)
    ref200_x = to_x(200)
    c.line(ref200_x, tracks_y0 - 8, ref200_x, tracks_y1 + 4, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, dash="5,3")
    ref_bw = estimate_text_width("人类自然停顿参考线 200 ms", 10.0, bold=True, safety=1.15) + 14
    c.rect(ref200_x - ref_bw / 2.0 + 34, board_y + 8, ref_bw, 21, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.1, rx=4)
    c.text(ref200_x + 34, board_y + 18.5, "人类自然停顿参考线 200 ms", size=10.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    ref320_x = to_x(320)
    c.line(ref320_x, tracks_y0 + 3 * (row_h + row_gap) - 4, ref320_x, tracks_y1 + 4, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, dash="3,3")

    # Segments on top of gridlines
    for idx, tr in enumerate(tracks):
        ry = tracks_y0 + idx * (row_h + row_gap)
        bar_y = ry + 11
        bar_h = row_h - 22
        for s0, s1, lbl, ms_str, col in tr["segs"]:
            sx1 = to_x(s0)
            sx2 = to_x(s1)
            sw = max(sx2 - sx1, 4.0)
            stok = color_token(col)
            c.rect(sx1, bar_y, sw, bar_h, fill=stok["soft"], stroke=stok["fg"], stroke_width=1.3, rx=4)
            cx = sx1 + sw / 2.0
            if ms_str:
                if sw >= 42:
                    c.text(cx, bar_y + bar_h * 0.34, lbl, size=9.8, fill=stok["dark"], weight=700, anchor="middle")
                    c.text(cx, bar_y + bar_h * 0.72, f"{ms_str}ms", size=9.0, fill=PALETTE["ink_2"], anchor="middle", mono=True)
                else:
                    c.text(cx, bar_y + bar_h * 0.34, lbl, size=8.8, fill=stok["dark"], weight=700, anchor="middle")
                    c.text(cx, bar_y + bar_h * 0.72, ms_str, size=8.6, fill=PALETTE["ink_2"], anchor="middle", mono=True)
            else:
                c.text(cx, bar_y + bar_h / 2.0, lbl, size=10.0, fill=stok["dark"], weight=700, anchor="middle")

        if tr["note"]:
            end_x = to_x(tr["total"]) + 10
            c.text(end_x, ry + row_h / 2.0, tr["note"], size=9.8, fill=PALETTE["ink_3"], anchor="start")

    # Axis arrow + caption
    c.line(plot_x0, tracks_y1 + 4, plot_x1 + 6, tracks_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    c.text((plot_x0 + plot_x1) / 2.0, tracks_y1 + 36, "严格线性端到端语音响应延迟 V2V（单位：ms，比例误差 0%）", size=10.6, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    c.draw_footer(footer, board_y + board_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch02_cif_waterlevel.svg
#    10s Waveform -> 100Hz Log-Mel -> 50Hz SSL -> 12.5Hz Adapter + CIF Water-Level
# ---------------------------------------------------------------------------

def build_ch02_cif_waterlevel() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "声学前端维度压缩链（16 kHz → 12.5 Hz）与 CIF 软积分蓄水/泄洪双联图（Ch02 §2.4）"
    subtitle = "上栏展示 10 秒语音如何逐级压低序列长度并省下二次注意力算力；下栏用 6 帧精确手算还原 CIF 蓄水、劈分泄洪与权重守恒"
    footer = (
        "工程取舍：12.5 Hz 固定步幅适配器（125 帧/10s）流式确定性最好，4× 压缩直接带来 16× 二次注意力省算力；"
        "CIF 内容自适应可跳过静音再压至 ~25 token，但推理期缺乏真字数监督，强噪声长静音下微小正偏置会累积触发“幽灵 token”。"
    )

    top_h = 206.0
    bot_h = 278.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Compression Chain (50 Hz forks into 12.5 Hz Adapter // CIF) ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 10 秒音频序列维度压缩链：50 Hz 声学编码器后分叉为 12.5 Hz 固定适配器与 CIF 软积分两条并行路径",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )
    serial_stages = [
        ("① 原始 10s 波形", "16 kHz PCM", "160,000 点", "基线 1×", "slate", "STFT", 1.00),
        ("② Log-Mel 频谱", "100 Hz · 80 维", "1,000 帧", "压缩 160×", "teal", "2×卷积", 0.72),
        ("③ 声学编码器", "50 Hz · Whisper", "500 帧", "20 ms / 帧", "indigo", "", 0.50),
    ]
    gap = 38.0
    box_w = 188.0
    box_y = ty + 10.0
    box_h = th - 20.0  # 138px centered vertically

    for i, (st_title, rate, shape, ratio, col, arr_lbl, bar_r) in enumerate(serial_stages):
        bx = tx + i * (box_w + gap)
        tok = color_token(col)
        c.rect(bx, box_y, box_w, box_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.2, rx=6)
        c.rect(bx + 1, box_y + 1, box_w - 2, 24, fill=tok["soft"], stroke="none", rx=5)
        c.text(bx + box_w / 2.0, box_y + 13, st_title, size=10.8, fill=tok["dark"], weight=700, anchor="middle")
        c.text(bx + box_w / 2.0, box_y + 46, rate, size=10.0, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
        c.text(bx + box_w / 2.0, box_y + 70, shape, size=12.2, fill=tok["dark"], weight=700, anchor="middle", mono=True)
        bar_max_w = box_w - 24
        bar_w_i = max(12.0, bar_max_w * bar_r)
        c.rect(bx + 12, box_y + 88, bar_max_w, 8, fill=PALETTE["grid"], rx=3)
        c.rect(bx + 12, box_y + 88, bar_w_i, 8, fill=tok["fg"], rx=3)
        svg_badge(c, bx + box_w / 2.0, box_y + 116, ratio, color=col, font_size=9.2, anchor="middle", mono=False)

        if i < len(serial_stages) - 1:
            ax1 = bx + box_w + 3
            ax2 = bx + box_w + gap - 4
            ay = box_y + box_h * 0.50
            c.line(ax1, ay, ax2, ay, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")
            if arr_lbl:
                c.text((ax1 + ax2) / 2.0, ay - 14, arr_lbl, size=8.6, fill=PALETTE["ink_3"], weight=700, anchor="middle")

    # Fork from Stage ③ (50 Hz) into two parallel branches: ④a 12.5 Hz Fixed-Stride Adapter & ④b CIF Soft-Integration
    x_c3_r = tx + 2 * (box_w + gap) + box_w  # tx + 640
    fork_gap = 78.0
    x_fork = x_c3_r + 18.0
    x_br = x_c3_r + fork_gap
    br_w = tw - (x_br - tx)  # ~354px
    br_h = 70.0
    br_gap = 12.0
    y_br1 = ty + 3.0
    y_br2 = y_br1 + br_h + br_gap
    y_mid = box_y + box_h * 0.50

    # Fork connector lines
    c.line(x_c3_r + 2, y_mid, x_fork, y_mid, stroke=PALETTE["ink_2"], stroke_width=1.6)
    y_b1_mid = y_br1 + br_h / 2.0
    y_b2_mid = y_br2 + br_h / 2.0
    c.line(x_fork, y_b1_mid, x_fork, y_b2_mid, stroke=PALETTE["ink_2"], stroke_width=1.6)
    c.line(x_fork, y_b1_mid, x_br - 4, y_b1_mid, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7, arrow_end="amber")
    c.text((x_fork + x_br - 4) / 2.0, y_b1_mid - 12, "4×降采", size=8.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.line(x_fork, y_b2_mid, x_br - 4, y_b2_mid, stroke=SEMANTIC["green"]["fg"], stroke_width=1.7, arrow_end="green")
    c.text((x_fork + x_br - 4) / 2.0, y_b2_mid - 12, "CIF积分", size=8.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    branches = [
        (y_br1, "④a 固定步幅适配器（12.5 Hz · Frame-Stack / Conv1D）", "125 帧", "80 ms · 16×省算", "amber", 0.25),
        (y_br2, "④b CIF 软积分自适应（~2.5 Hz · 跳静音变长）", "~25 token", "贴近真实字数", "green", 0.12),
    ]
    for by_i, b_title, b_shape, b_badge, b_col, b_bar_r in branches:
        tok = color_token(b_col)
        c.rect(x_br, by_i, br_w, br_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.2, rx=6)
        c.rect(x_br + 1, by_i + 1, br_w - 2, 23, fill=tok["soft"], stroke="none", rx=5)
        c.text(x_br + br_w / 2.0, by_i + 12.5, b_title, size=10.2, fill=tok["dark"], weight=700, anchor="middle")
        c.text(x_br + 16, by_i + 47, b_shape, size=12.0, fill=tok["dark"], weight=700, anchor="start", mono=True)
        # Proportional bar in middle
        bar_x = x_br + 114
        bar_w_m = 104.0
        c.rect(bar_x, by_i + 43, bar_w_m, 8, fill=PALETTE["grid"], rx=3)
        c.rect(bar_x, by_i + 43, max(12.0, bar_w_m * b_bar_r), 8, fill=tok["fg"], rx=3)
        svg_badge(c, x_br + br_w - 12, by_i + 47, b_badge, color=b_col, font_size=9.0, anchor="end", mono=False)

    # ---------------- Bottom Panel (b): CIF Water-Level Diagram ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) CIF 连续积分发放（Continuous Integrate-and-Fire）6 帧蓄水、触发泄洪与跨界劈分示意（β_cif = 1.0）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )

    # Left chart area (72% width) + Right explanation card (26% width)
    chart_w = bw0 * 0.70
    side_x = bx0 + chart_w + 18.0
    side_w = bw0 - chart_w - 18.0

    # Chart coordinates (linear Y from 0.0 to 1.45)
    gx0 = bx0 + 70.0
    gx1 = bx0 + chart_w - 14.0
    gy_top = by0 + 26.0
    gy_bot = by0 + bh0 - 52.0
    y_max_val = 1.45

    def y_val(v: float) -> float:
        return gy_bot - (v / y_max_val) * (gy_bot - gy_top)

    # Y-axis gridlines
    for yv in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]:
        yy = y_val(yv)
        is_thresh = abs(yv - 1.0) < 1e-6
        c.line(
            gx0, yy, gx1, yy,
            stroke=SEMANTIC["red"]["fg"] if is_thresh else PALETTE["grid"],
            stroke_width=1.7 if is_thresh else 1.0,
            dash="6,3" if is_thresh else "",
        )
        c.text(
            gx0 - 8, yy, f"{yv:.2f}",
            size=9.5, fill=SEMANTIC["red"]["dark"] if is_thresh else PALETTE["ink_3"],
            weight=700 if is_thresh else 400, anchor="end", mono=True,
        )

    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.text(gx0 - 52, (gy_top + gy_bot) / 2.0 - 20, "累积", size=9.6, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 52, (gy_top + gy_bot) / 2.0 - 3, "水位", size=9.6, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 52, (gy_top + gy_bot) / 2.0 + 14, "a+α_t", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Threshold badge cleanly placed in open top-left sky above t=0..1
    c.rect(gx0 + 10, y_val(1.0) - 26, 186, 20, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.0, rx=4)
    c.text(gx0 + 103, y_val(1.0) - 16, "泄洪发放阈值 β_cif = 1.00", size=9.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # 6 frames from Ch02 §2.4.4 exact hand calculation
    frames = [
        {"t": "t=0", "tag": "静音", "alpha": 0.10, "prev": 0.00, "total": 0.10, "fire": False, "carry": 0.10, "out": ""},
        {"t": "t=1", "tag": "音节1起", "alpha": 0.45, "prev": 0.10, "total": 0.55, "fire": False, "carry": 0.55, "out": ""},
        {"t": "t=2", "tag": "音节1峰", "alpha": 0.65, "prev": 0.55, "total": 1.20, "fire": True,  "carry": 0.20, "out": "发放 z_1 (结转0.20)"},
        {"t": "t=3", "tag": "句中停顿", "alpha": 0.10, "prev": 0.20, "total": 0.30, "fire": False, "carry": 0.30, "out": ""},
        {"t": "t=4", "tag": "音节2起", "alpha": 0.55, "prev": 0.30, "total": 0.85, "fire": False, "carry": 0.85, "out": ""},
        {"t": "t=5", "tag": "音节2尾", "alpha": 0.50, "prev": 0.85, "total": 1.35, "fire": True,  "carry": 0.35, "out": "发放 z_2 (残余0.35)"},
    ]

    slot_w = (gx1 - gx0) / len(frames)
    bar_w = slot_w * 0.52

    for i, fr in enumerate(frames):
        cx = gx0 + (i + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        # Previous carried water (teal)
        if fr["prev"] > 0:
            y_p_top = y_val(fr["prev"])
            c.rect(bx, y_p_top, bar_w, gy_bot - y_p_top, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, rx=2)
        # Newly added alpha_t
        if not fr["fire"]:
            y_n_top = y_val(fr["total"])
            y_n_bot = y_val(fr["prev"])
            col_new = "slate" if fr["alpha"] <= 0.12 else "indigo"
            ntok = color_token(col_new)
            c.rect(bx, y_n_top, bar_w, max(2.0, y_n_bot - y_n_top), fill=ntok["soft"], stroke=ntok["fg"], stroke_width=1.2, rx=2)
            c.text(cx, y_n_top - 10, f"{fr['total']:.2f}", size=9.6, fill=ntok["dark"], weight=700, anchor="middle", mono=True)
        else:
            # Part 1: fills up to 1.00 (green)
            y_1 = y_val(1.00)
            y_p = y_val(fr["prev"])
            c.rect(bx, y_1, bar_w, max(2.0, y_p - y_1), fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=2)
            # Part 2: overflow above 1.00 carried to next bucket (amber)
            y_tot = y_val(fr["total"])
            c.rect(bx, y_tot, bar_w, max(2.0, y_1 - y_tot), fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, dash="3,2", rx=2)
            c.text(cx, y_tot - 10, f"{fr['total']:.2f} 触发!", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
            # Fire badge below x-axis? Put cleanly at top-above bar or inside pill
            c.rect(cx - 58, gy_top - 22, 116, 18, fill=SEMANTIC["green"]["fg"], stroke="none", rx=4)
            c.text(cx, gy_top - 13, fr["out"], size=8.8, fill="#FFFFFF", weight=700, anchor="middle")

        # X-axis labels
        c.text(cx, gy_bot + 14, f"{fr['t']} · {fr['tag']}", size=9.8, fill=PALETTE["ink"], weight=700, anchor="middle")
        c.text(cx, gy_bot + 30, f"α={fr['alpha']:.2f}", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Legend strip at bottom of chart
    c.text(gx0 + 4, gy_bot + 46, "青色=前帧结转水位  |  紫/灰=本帧增量 α_t  |  绿色=凑满 1.00 触发发放  |  橙虚=劈分结转下桶 α_t,2", size=9.2, fill=PALETTE["ink_3"])

    # Right companion formula & conservation box
    c.rect(side_x, by0 + 4, side_w, bh0 - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(side_x + 12, by0 + 22, "跨界劈分与权重守恒核验", size=11.4, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.line(side_x + 12, by0 + 34, side_x + side_w - 12, by0 + 34, stroke=PALETTE["line"], stroke_width=1.0)

    bullets = [
        "触发条件：a + α_t ≥ β_cif (=1.0)",
        "跨界劈分：α_t,1=1-a 凑满发放，余量 α_t,2=α_t-α_t,1 结转下桶",
        "6 帧总权重：0.10+0.45+0.65+0.10+0.55+0.50 = 2.35",
        "守恒定律：2 × 1.00 + 0.35 = 2.35（误差严格为 0.0）",
        "静音跳过：t=0 与 t=3 权重仅 0.10，不浪费 LLM token 位",
    ]
    cy = by0 + 44
    for b in bullets:
        lines = wrap_text(f"• {b}", side_w - 24, font_size=9.9)
        th_b = c.multiline_text(side_x + 12, cy, lines, size=9.9, line_height=1.38, fill=PALETTE["ink_2"])
        cy += th_b + 6

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch04_ctc_rnnt_grid.svg
#    1D CTC Collapse vs 2D RNN-T (Right=Time / Up=Text) vs 2D TDT (Diagonal Skip)
# ---------------------------------------------------------------------------

def build_ch04_ctc_rnnt_grid() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "语音识别对齐几何演进：1D CTC 空白折叠 vs 2D RNN-T 棋盘 vs TDT 斜向跨帧跳步（Ch04 §4.1）"
    subtitle = "直观对比三种流式对齐范式在时间轴 t 与文本轴 u 上的拓扑结构、合法转移方向与解码步数开销"
    footer = (
        "选型要点：CTC 仅需单次前向但帧间条件独立且强约束 U ≤ T；RNN-T 引入自回归预测网络彻底解除 U ≤ T 限制；"
        "TDT（Token-and-Duration Transducer）在联合网络增设时长头 d，以斜向大步跳过静音与长音帧，兼得精度与 2–5× 流式加速。"
    )

    col_gap = 16.0
    col_w = (avail_w - 2 * col_gap) / 3.0
    card_h = 386.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Col 1: 1D CTC ----------------
    c1x = pad_x
    ix, iy, iw, _ = c.card(
        c1x, y_cur, col_w, card_h,
        header="(a) 1D CTC：空白分隔与折叠映射 B",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=12.0,
    )
    c.text(c1x + col_w / 2.0, iy + 8, "每帧必须输出 1 符号（实词或空白 ∅），U ≤ T", size=9.8, fill=SEMANTIC["amber"]["dark"], weight=600, anchor="middle")

    # Draw 5-frame diagram for "book" vs "bok"
    panel1_y = iy + 22
    panel1_h = 196.0
    c.rect(ix, panel1_y, iw, panel1_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    # Time headers t1..t5
    n_t = 5
    cell_gap = 6.0
    cw = (iw - 20 - (n_t - 1) * cell_gap) / n_t
    tx0 = ix + 10
    for t in range(n_t):
        cx = tx0 + t * (cw + cell_gap) + cw / 2.0
        c.text(cx, panel1_y + 14, f"t={t+1}", size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    # Path 1 (Valid green): b -> o -> ∅ -> o -> k => "book"
    c.text(ix + 10, panel1_y + 32, "✓ 合法路径（有 ∅ 隔开双写字母）：", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)
    row1_y = panel1_y + 44
    syms_ok = ["b", "o", "∅", "o", "k"]
    for t, sym in enumerate(syms_ok):
        bx = tx0 + t * (cw + cell_gap)
        is_b = sym == "∅"
        fc = SEMANTIC["amber"]["soft"] if is_b else SEMANTIC["green"]["soft"]
        ec = SEMANTIC["amber"]["fg"] if is_b else SEMANTIC["green"]["fg"]
        tc = SEMANTIC["amber"]["dark"] if is_b else SEMANTIC["green"]["dark"]
        c.rect(bx, row1_y, cw, 28, fill=fc, stroke=ec, stroke_width=1.2, rx=4, dash="3,2" if is_b else "")
        c.text(bx + cw / 2.0, row1_y + 14, sym, size=11.0, fill=tc, weight=700, anchor="middle", mono=True)
        if t < n_t - 1:
            c.line(bx + cw + 1, row1_y + 14, bx + cw + cell_gap - 1, row1_y + 14, stroke=SEMANTIC["green"]["fg"], stroke_width=1.3)
    c.text(ix + iw / 2.0, row1_y + 42, "先合重复 → 再删 ∅  ⇒  \"book\" ✓", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Divider
    c.line(ix + 10, panel1_y + 102, ix + iw - 10, panel1_y + 102, stroke=PALETTE["line"], stroke_width=0.9, dash="4,3")

    # Path 2 (Invalid red): b -> o -> o -> k -> ∅ => "bok"
    c.text(ix + 10, panel1_y + 118, "✗ 无 ∅ 隔开（相邻重复被塌缩）：", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700)
    row2_y = panel1_y + 130
    syms_bad = ["b", "o", "o", "k", "∅"]
    for t, sym in enumerate(syms_bad):
        bx = tx0 + t * (cw + cell_gap)
        is_dup = t in (1, 2)
        fc = SEMANTIC["red"]["soft"] if is_dup else PALETTE["surface"]
        ec = SEMANTIC["red"]["fg"] if is_dup else PALETTE["line_strong"]
        tc = SEMANTIC["red"]["dark"] if is_dup else PALETTE["ink_2"]
        c.rect(bx, row2_y, cw, 28, fill=fc, stroke=ec, stroke_width=1.2, rx=4)
        c.text(bx + cw / 2.0, row2_y + 14, sym, size=11.0, fill=tc, weight=700, anchor="middle", mono=True)
    c.text(ix + iw / 2.0, row2_y + 44, "两 \"o\" 直接合并  ⇒  错词 \"bok\" ✗", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    # Bullets
    b1 = [
        "1D 时间推进：每帧仅 1 次前向，极快可并行。",
        "条件独立假设：缺少内部语言模型（靠外部 LM 补）。",
        "硬长度限制：每帧最多吐 1 字，快语速若 U > T 必失败。",
    ]
    cy = panel1_y + panel1_h + 12
    for b in b1:
        lines = wrap_text(f"• {b}", iw, font_size=10.0)
        cy += c.multiline_text(ix, cy, lines, size=10.0, line_height=1.38, fill=PALETTE["ink_2"]) + 8
    svg_badge(c, c1x + col_w / 2.0, y_cur + card_h - 16, "1D 序列 · 步数 = T", color="amber", font_size=9.5, anchor="middle")

    # Helper to draw 2D lattice (t=1..5, u=0..3) for RNN-T and TDT
    def draw_lattice_base(px: float, py: float, pw: float, ph: float, accent: str) -> tuple[Callable[[int, int], tuple[float, float]], float, float]:
        c.rect(px, py, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
        gx0 = px + 44.0
        gx1 = px + pw - 54.0
        gy_bot = py + ph - 32.0
        gy_top = py + 24.0
        dx = (gx1 - gx0) / 4.0  # t=1..5 -> idx 0..4
        dy = (gy_bot - gy_top) / 3.0  # u=0..3

        # Axes
        c.line(gx0 - 8, gy_bot, gx1 + 12, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
        c.line(gx0, gy_bot + 6, gx0, gy_top - 12, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
        c.text(gx1 + 15, gy_bot, "帧t", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="start")
        c.text(gx0 - 6, gy_top - 14, "字 u", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="end")

        def pt(t_idx: int, u_idx: int) -> tuple[float, float]:
            return (gx0 + t_idx * dx, gy_bot - u_idx * dy)

        # Background grid lines & nodes
        for t in range(5):
            x_t, _ = pt(t, 0)
            c.line(x_t, gy_top, x_t, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
            c.text(x_t, gy_bot + 14, f"t{t+1}", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)
        u_labels = ["∅", "y1", "y2", "y3"]
        for u in range(4):
            _, y_u = pt(0, u)
            c.line(gx0, y_u, gx1, y_u, stroke=PALETTE["grid"], stroke_width=0.9)
            c.text(gx0 - 12, y_u, u_labels[u], size=9.2, fill=PALETTE["ink_3"], anchor="end", mono=True)

        for t in range(5):
            for u in range(4):
                nx, ny = pt(t, u)
                c.circle(nx, ny, 3.2, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0)
        return pt, dx, dy

    # ---------------- Col 2: 2D RNN-T ----------------
    c2x = pad_x + col_w + col_gap
    ix2, iy2, iw2, _ = c.card(
        c2x, y_cur, col_w, card_h,
        header="(b) 2D RNN-T：正交右移时间 / 上移文本",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=12.0,
    )
    c.text(c2x + col_w / 2.0, iy2 + 8, "仅允许两种单格步：→ 空白换帧 / ↑ 吐字增 u", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle")

    pt2, _, _ = draw_lattice_base(ix2, iy2 + 22, iw2, 196.0, "teal")
    # RNN-T path: (0,0)->(0,1)->(1,1)->(2,1)->(2,2)->(3,2)->(3,3)->(4,3)
    rnnt_path = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3)]
    for k in range(len(rnnt_path) - 1):
        a, b = rnnt_path[k], rnnt_path[k + 1]
        x1, y1 = pt2(*a)
        x2, y2 = pt2(*b)
        is_up = b[1] > a[1]
        col = "indigo" if is_up else "teal"
        # Shorten endpoint slightly so arrowhead hits node cleanly
        dx_v, dy_v = x2 - x1, y2 - y1
        dist = math.hypot(dx_v, dy_v)
        sx, sy = x1 + dx_v / dist * 5, y1 + dy_v / dist * 5
        ex, ey = x2 - dx_v / dist * 6, y2 - dy_v / dist * 6
        c.line(sx, sy, ex, ey, stroke=SEMANTIC[col]["fg"], stroke_width=2.2, arrow_end=col)
    for node in rnnt_path:
        nx, ny = pt2(*node)
        c.circle(nx, ny, 4.5, fill=SEMANTIC["teal"]["fg"] if node == (4, 3) else SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["dark"], stroke_width=1.3)

    # Clear compact legend inside lattice top-left/bottom-right
    c.text(ix2 + iw2 - 14, iy2 + 34, "→ 发射 ∅ (t+1)   ↑ 发射 y (u+1)", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")

    b2 = [
        "打破 U ≤ T 锁死：同一帧可连续向上连吐多个字符。",
        "内置预测网络：每步吐字可看见全部已写上文 y1..yu。",
        "效率瓶颈：每步固定只走 1 格，总步数必达 T + U。",
    ]
    cy = iy2 + 22 + 196.0 + 12
    for b in b2:
        lines = wrap_text(f"• {b}", iw2, font_size=10.0)
        cy += c.multiline_text(ix2, cy, lines, size=10.0, line_height=1.38, fill=PALETTE["ink_2"]) + 8
    svg_badge(c, c2x + col_w / 2.0, y_cur + card_h - 16, "2D 正交格点 · 步数 = T + U", color="teal", font_size=9.5, anchor="middle")

    # ---------------- Col 3: 2D TDT ----------------
    c3x = pad_x + 2 * (col_w + col_gap)
    ix3, iy3, iw3, _ = c.card(
        c3x, y_cur, col_w, card_h,
        header="(c) 2D TDT：联合预测时长 d 斜向跨帧跳步",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=12.0,
    )
    c.text(c3x + col_w / 2.0, iy3 + 8, "同时输出 (token, 时长 d)，一步斜跨多帧静音", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=600, anchor="middle")

    pt3, _, _ = draw_lattice_base(ix3, iy3 + 22, iw3, 196.0, "indigo")
    # TDT diagonal jumps: (0,0) --(y1, d=2)--> (2,1) --(y2, d=1)--> (3,2) --(y3, d=1)--> (4,3)
    # Plus dashed skip example (0,0) --(∅, d=2)--> (2,0)
    tdt_jumps = [
        ((0, 0), (2, 1), "y1, d=2", "green", False, (-10, -14)),
        ((2, 1), (3, 2), "y2, d=1", "green", False, (-18, -12)),
        ((3, 2), (4, 3), "y3, d=1", "green", False, (-18, -12)),
        ((0, 0), (2, 0), "∅, d=2", "amber", True, (0, -10)),
    ]
    for a, b, lbl, col, is_dash, (ox, oy) in tdt_jumps:
        x1, y1 = pt3(*a)
        x2, y2 = pt3(*b)
        dx_v, dy_v = x2 - x1, y2 - y1
        dist = math.hypot(dx_v, dy_v)
        sx, sy = x1 + dx_v / dist * 5, y1 + dy_v / dist * 5
        ex, ey = x2 - dx_v / dist * 7, y2 - dy_v / dist * 7
        c.line(sx, sy, ex, ey, stroke=SEMANTIC[col]["fg"], stroke_width=2.3 if not is_dash else 1.7, dash="4,3" if is_dash else "", arrow_end=col)
        mx, my = (x1 + x2) / 2.0 + ox, (y1 + y2) / 2.0 + oy
        c.text(mx, my, lbl, size=8.8, fill=SEMANTIC[col]["dark"], weight=700, anchor="middle", mono=True)
    for node in [(0, 0), (2, 1), (3, 2), (4, 3)]:
        nx, ny = pt3(*node)
        c.circle(nx, ny, 4.8, fill=SEMANTIC["green"]["fg"] if node == (4, 3) else SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["dark"], stroke_width=1.4)

    c.text(ix3 + iw3 - 14, iy3 + 34, "↗ 仅 3 步直达终点（省去 4 步）", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")

    b3 = [
        "双头解耦输出：联合网络并行预测 token 概率与跳步时长 d。",
        "斜向大步跳跃：吐字同时跳过 d 帧长元音/静音（如 d=2）。",
        "实测推理提速：Parakeet-TDT 解码步数大减，提速 2–5×。",
    ]
    cy = iy3 + 22 + 196.0 + 12
    for b in b3:
        lines = wrap_text(f"• {b}", iw3, font_size=10.0)
        cy += c.multiline_text(ix3, cy, lines, size=10.0, line_height=1.38, fill=PALETTE["ink_2"]) + 8
    svg_badge(c, c3x + col_w / 2.0, y_cur + card_h - 16, "2D 斜向跳步 · 步数 ≪ T + U", color="indigo", font_size=9.5, anchor="middle")

    c.draw_footer(footer, y_cur + card_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch05_ttfa_waterfall.svg
#    Streaming TTS TTFA Waterfall: CosyVoice 2 (150 ms) vs Qwen3-TTS-12Hz (97 ms = 93+4)
# ---------------------------------------------------------------------------

def build_ch05_ttfa_waterfall() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "流式 TTS 首包延迟（TTFA）瀑布拆解与稳态续播流水线：97 ms（93+4）vs CosyVoice 2（150 ms）"
    subtitle = "上栏严格区分“首包等待 TTFA”与“首包音频播放时长”（并发算第 2/3 块）；下栏按统一线性刻度对比主流流式与离线首包耗时"
    footer = (
        "双口径拆解（对齐 Ch05 §5.1.3）：Qwen3-TTS-12Hz 单并发首包 97 ms = 93 ms（双轨 LM 计算）+ 4 ms（因果声码器），首包 4 帧可播放 320 ms；"
        "CosyVoice 2（25 Hz + 块感知因果流匹配）官方 2-token 前瞻实测首包 150 ms（教学拆解 110+40=150 ms），较离线全句 NAR（1,060 ms）提速 7.1×–10.9×。"
    )

    top_h = 272.0
    bot_h = 216.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + 22.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)
    y_cur = c.draw_legend(
        [
            ("文本切分 / LM 首块计算", "indigo"),
            ("流匹配 CFM / 因果声码器", "amber"),
            ("首包音频播放窗（用户已听到声音）", "green"),
            ("后台并发续播计算（RTF < 1 零卡顿）", "teal"),
            ("离线整句等待瓶颈", "red"),
        ],
        y_cur + 2,
        pad_x=pad_x,
    )

    # ---------------- Top Panel (a): Streaming Pipeline (0 .. 600 ms linear) ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur + 2, avail_w, top_h,
        header="(a) 严格线性流式续播流水线（0–600 ms）：首包计算耗时（TTFA）vs 首包音频播放时长与后台续播",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    lbl_w = 194.0
    px0 = tx + lbl_w + 10.0
    px1 = tx + tw - 16.0
    pw = px1 - px0
    t_max_a = 600.0

    def xa(ms: float) -> float:
        return px0 + (ms / t_max_a) * pw

    # Grid lines 0..600 step 100
    grid_y0 = ty + 8.0
    grid_y1 = ty + th - 36.0
    for tk in [0, 100, 150, 200, 300, 400, 500, 600]:
        xx = xa(tk)
        is_special = tk in (150,)
        c.line(xx, grid_y0, xx, grid_y1, stroke=PALETTE["line"] if is_special else PALETTE["grid"], stroke_width=1.0, dash="3,3" if is_special else "")
        c.text(xx, grid_y1 + 14, f"{tk}ms", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Row group 1: Qwen3-TTS-12Hz (97 ms = 93 + 4, chunk play 320 ms)
    r1_y = ty + 14.0
    r1_h = 82.0
    c.rect(tx, r1_y, lbl_w, r1_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, r1_y + 20, "① 极速双轨口径", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(tx + 10, r1_y + 39, "Qwen3-TTS-12Hz (0.6B)", size=9.6, fill=PALETTE["ink_2"], weight=600, mono=True)
    c.text(tx + 10, r1_y + 58, "TTFA = 93 + 4 = 97 ms", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(tx + 10, r1_y + 73, "首包 4 帧 = 320 ms 音频", size=9.0, fill=PALETTE["ink_3"])

    # Sub-lane 1A (Compute): 0..93 LM, 93..97 Vocoder, then chunk2 compute 97..185, chunk3 185..273
    c1_y = r1_y + 8
    c.rect(px0, c1_y, xa(93) - px0, 28, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=4)
    c.text((px0 + xa(93)) / 2.0, c1_y + 14, "LM 93ms", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    # 4ms vocoder (thin visible sliver + callout)
    c.rect(xa(93), c1_y, max(xa(97) - xa(93), 5.0), 28, fill=SEMANTIC["amber"]["fg"], stroke="none", rx=1.5)
    c.text(xa(95), c1_y - 8, "+4ms 声码器", size=8.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    # Chunk 2 & 3 background compute
    c.rect(xa(105), c1_y + 2, xa(195) - xa(105), 24, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(105) + xa(195)) / 2.0, c1_y + 14, "后台算块2", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle")
    c.rect(xa(205), c1_y + 2, xa(295) - xa(205), 24, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(205) + xa(295)) / 2.0, c1_y + 14, "后台算块3", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle")

    # Sub-lane 1B (Playback): starts at 97ms, plays 320ms -> 417ms, then chunk2 417..600
    p1_y = r1_y + 44
    c.line(xa(97), r1_y + 36, xa(97), p1_y + 28, stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, dash="3,2")
    c.rect(xa(97), p1_y, xa(417) - xa(97), 28, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=4)
    c.text((xa(97) + xa(417)) / 2.0, p1_y + 14, "首包播放窗 320 ms（97 → 417 ms，后台已提前算完块2/3）", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(xa(417), p1_y, xa(600) - xa(417), 28, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=4)
    c.text((xa(417) + xa(600)) / 2.0, p1_y + 14, "块2 平滑续播 →", size=9.4, fill=SEMANTIC["green"]["dark"], weight=600, anchor="middle")

    # Row group 2: CosyVoice 2 (150 ms = 110 [50 wait + 60 LM] + 40 [30 decode + 10 OLA], 2-token lookahead official)
    r2_y = r1_y + r1_h + 18.0
    r2_h = 82.0
    c.rect(tx, r2_y, lbl_w, r2_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, r2_y + 20, "② CosyVoice 2 流式口径", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(tx + 10, r2_y + 39, "25 Hz 语义 + 因果流匹配", size=9.6, fill=PALETTE["ink_2"], weight=600)
    c.text(tx + 10, r2_y + 58, "TTFA = 110 + 40 = 150 ms", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)
    c.text(tx + 10, r2_y + 73, "官方 2-token 前瞻 (200ms包)", size=9.0, fill=PALETTE["ink_3"])

    c2_y = r2_y + 8
    # 0..110: Text wait 50 + LM 60 = 110 ms
    c.rect(px0, c2_y, xa(110) - px0, 28, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=4)
    c.text((px0 + xa(110)) / 2.0, c2_y + 14, "等待50+LM 60 (110ms)", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    # 110..150: Decode 30 + OLA 10 = 40 ms
    c.rect(xa(110), c2_y, xa(150) - xa(110), 28, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=4)
    c.text((xa(110) + xa(150)) / 2.0, c2_y + 14, "40ms", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text((xa(110) + xa(150)) / 2.0, c2_y - 8, "解码30+OLA10", size=8.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    # Background compute chunk 2 & 3 (158..275, 283..400)
    c.rect(xa(158), c2_y + 2, xa(275) - xa(158), 24, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(158) + xa(275)) / 2.0, c2_y + 14, "后台流式块2 (~115ms)", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle")
    c.rect(xa(283), c2_y + 2, xa(400) - xa(283), 24, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(283) + xa(400)) / 2.0, c2_y + 14, "后台流式块3 (~115ms)", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle")

    # Playback starts at 150ms, plays 200ms -> 350ms, then chunk2 350..550ms
    p2_y = r2_y + 44
    c.line(xa(150), r2_y + 36, xa(150), p2_y + 28, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.5, dash="3,2")
    c.rect(xa(150), p2_y, xa(350) - xa(150), 28, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=4)
    c.text((xa(150) + xa(350)) / 2.0, p2_y + 14, "首包播放 200 ms（150→350）", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(xa(350), p2_y, xa(550) - xa(350), 28, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=4)
    c.text((xa(350) + xa(550)) / 2.0, p2_y + 14, "块2 平滑续播 200 ms", size=9.2, fill=SEMANTIC["green"]["dark"], weight=600, anchor="middle")

    c.line(px0, grid_y1, px1 + 4, grid_y1, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((px0 + px1) / 2.0, grid_y1 + 31, "流式推理与音频播放并行时间轴（单位：ms · 单块计算时长 < 播放时长即 RTF < 1 零断音）", size=10.0, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # ---------------- Bottom Panel (b): Strict Linear TTFA Benchmark Bars (0..1100 ms) ----------------
    bot_y = y_cur + 2 + top_h + 16.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 主流流式 TTS 与离线全句 NAR 模型首包延迟（TTFA）严格线性比例对比（0–1,100 ms）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    b_lbl_w = 212.0
    bx0 = bx + b_lbl_w + 10.0
    bx1 = bx + bw - 146.0
    b_plot_w = bx1 - bx0
    t_max_b = 1100.0

    def xb(ms: float) -> float:
        return bx0 + (ms / t_max_b) * b_plot_w

    bars = [
        ("Qwen3-TTS-12Hz (0.6B)", [(0, 93, "indigo"), (93, 97, "amber")], 97, "97 ms (93+4) · 快 10.9×", "green"),
        ("FireRedTTS-2 (12.5 Hz)", [(0, 140, "teal")], 140, "140 ms · 交错流", "teal"),
        ("CosyVoice 2 (25 Hz CFM)", [(0, 110, "indigo"), (110, 150, "amber")], 150, "150 ms (110+40) · 2-token 前瞻", "amber"),
        ("离线全句 NAR (等整句+DiT)", [(0, 800, "red"), (800, 1060, "slate")], 1060, "1,060 ms (800+260)", "red"),
    ]
    by_grid0 = by + 4
    by_grid1 = by + 144
    for tk in [0, 200, 400, 600, 800, 1000]:
        xx = xb(tk)
        c.line(xx, by_grid0, xx, by_grid1, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(xx, by_grid1 + 14, f"{tk} ms", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.line(bx0, by_grid1, bx1 + 4, by_grid1, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")

    b_row_h = 26.0
    b_gap = 8.0
    for i, (name, segs, tot, r_lbl, col) in enumerate(bars):
        ry = by + 8 + i * (b_row_h + b_gap)
        tok = color_token(col)
        c.text(bx0 - 10, ry + b_row_h / 2.0, name, size=10.2, fill=PALETTE["ink"], weight=700, anchor="end")
        c.rect(bx0, ry + 3, b_plot_w, b_row_h - 6, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=3)
        for s0, s1, scol in segs:
            st = color_token(scol)
            sw = max(xb(s1) - xb(s0), 3.0)
            c.rect(xb(s0), ry + 3, sw, b_row_h - 6, fill=st["fg"], stroke="none", rx=2.5, opacity=0.86)
        lbl_w_est = estimate_text_width(r_lbl, 9.8, mono=True, bold=True, safety=1.08)
        lbl_x = (bx1 + 8.0) if (xb(tot) + 8.0 + lbl_w_est > bx1 - 2.0) else (xb(tot) + 8.0)
        c.text(lbl_x, ry + b_row_h / 2.0, r_lbl, size=9.8, fill=tok["dark"], weight=700, anchor="start", mono=True)

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="amber")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch07_attn_dilution.svg
#    <think> Audio Attention Dilution Curve + Mean Pooling Temporal Blindness
# ---------------------------------------------------------------------------

def build_ch07_attn_dilution() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "音频推理两大失真根因：<think> 长链声学注意力稀释 vs 平均池化时序盲区（Ch07）"
    subtitle = "左栏按式 (7-7) 量化长思维链如何把音频注意力从 97.6% 稀释至 1.08% 并对照 ATT 保底；右栏揭示平均池化为何把“前笑后骂”抹成中性"
    footer = (
        "防失真工程启示：面对反讽或情绪转折音频，① 严禁盲目堆砌数百步纯文本 <think> 推理链（最佳甜点 L* ≈ 44 步并引入 ATT 声学重锚定保底）；"
        "② 禁止对整段情绪/事件特征做无序时间平均池化，须保留帧级时序与相对位置编码。"
    )

    col_gap = 18.0
    left_w = (avail_w - col_gap) * 0.52
    right_w = avail_w - col_gap - left_w
    panel_h = 432.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + panel_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel (a): <think> Attention Dilution ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, panel_h,
        header="(a) <think> 推理步数 s 稀释音频注意力与 ATT 保底（式 7-7）",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(lx + lw / 2.0, ly + 8, "统一标定参数：T_a=200, Δ_mod=1.6, λ_echo=0.004", size=9.6, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    # Curve box
    cx0 = lx + 46.0
    cx1 = lx + lw - 14.0
    cy_top = ly + 26.0
    cy_bot = ly + 216.0

    def xs(s: float) -> float:
        return cx0 + (s / 500.0) * (cx1 - cx0)

    def yp(pct: float) -> float:
        return cy_bot - (pct / 100.0) * (cy_bot - cy_top)

    # Sweet-spot shaded band s in [0, 60]
    c.rect(xs(0), cy_top, xs(60) - xs(0), cy_bot - cy_top, fill=SEMANTIC["green"]["tint"], stroke="none")
    c.multiline_text((xs(0) + xs(60)) / 2.0, cy_bot - 26, ["短链锚定", "L*≈44"], size=8.4, line_height=1.28, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Grid lines
    for pv in [0, 25, 50, 75, 100]:
        yy = yp(pv)
        c.line(cx0, yy, cx1, yy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(cx0 - 6, yy, f"{pv}%", size=9.2, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for sv in [0, 100, 200, 300, 400, 500]:
        xx = xs(sv)
        c.line(xx, cy_top, xx, cy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, cy_bot + 13, f"s={sv}", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    c.line(cx0, cy_top - 4, cx0, cy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(cx0, cy_bot, cx1 + 4, cy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.text(cx0 - 34, (cy_top + cy_bot) / 2.0 - 10, "音频", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(cx0 - 34, (cy_top + cy_bot) / 2.0 + 6, "占比", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")

    # Exact Eq (7-7): T_a=200, delta_mod=1.6, lambda_echo=0.004 vs 0.0, plus ATT floor 0.45 + 0.55 * A_aud_TSR
    def a_aud(s: float, lam: float) -> float:
        if s <= 0:
            return 100.0
        return 100.0 * 200.0 / (200.0 + s * math.exp(1.6 + lam * s))

    def a_aud_att(s: float) -> float:
        return 45.0 + 0.55 * a_aud(s, 0.004)

    pts_echo = [(xs(s), yp(a_aud(s, 0.004))) for s in range(0, 501, 5)]
    pts_noecho = [(xs(s), yp(a_aud(s, 0.0))) for s in range(0, 501, 5)]
    pts_att = [(xs(s), yp(a_aud_att(s))) for s in range(0, 501, 5)]
    # 45% subtle floor reference dashed line
    c.line(cx0, yp(45.0), cx1, yp(45.0), stroke=SEMANTIC["green"]["border"], stroke_width=1.0, dash="3,3")
    svg_polyline(c, pts_noecho, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="5,3")
    svg_polyline(c, pts_echo, stroke=SEMANTIC["red"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_att, stroke=SEMANTIC["green"]["fg"], stroke_width=2.3)

    # Key annotated dots on red curve
    px1, py1 = xs(1), yp(a_aud(1, 0.004))
    c.line(px1, py1, xs(60) + 2.8, py1 + 4.0, stroke=SEMANTIC["red"]["fg"], stroke_width=0.9)
    c.circle(px1, py1, 4.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
    c.text(xs(60) + 5.8, py1 + 4.0, "s=1: 97.6%", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start", mono=True)
    for sv, lbl, dx_l, dy_l, anc in [
        (60, "s=60: 34.6%", 12, -12, "start"),
        (500, "s=500: 1.08%", -6, -26, "end"),
    ]:
        px, py_v = xs(sv), yp(a_aud(sv, 0.004))
        c.circle(px, py_v, 4.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
        c.text(px + dx_l, py_v + dy_l, lbl, size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor=anc, mono=True)

    # ATT floor annotation dot at s=500
    att_x, att_y = xs(500), yp(a_aud_att(500))
    c.circle(att_x, att_y, 4.0, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
    c.text(att_x - 6, att_y - 14, "ATT 重锚定保底 ≥45% (45.6%)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end", mono=True)

    # Curve legend top-right (3 curves, sits cleanly above green ATT line at s > 240)
    c.rect(cx1 - 242, cy_top + 4, 236, 56, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
    c.line(cx1 - 234, cy_top + 15, cx1 - 212, cy_top + 15, stroke=SEMANTIC["green"]["fg"], stroke_width=2.2)
    c.text(cx1 - 206, cy_top + 15, "ATT 重锚定保底 ≥45% (0.45+0.55A)", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700)
    c.line(cx1 - 234, cy_top + 32, cx1 - 212, cy_top + 32, stroke=SEMANTIC["red"]["fg"], stroke_width=2.2)
    c.text(cx1 - 206, cy_top + 32, "TSR 自回声 λ_echo=0.004 (指数坍缩)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.line(cx1 - 234, cy_top + 49, cx1 - 212, cy_top + 49, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="4,2")
    c.text(cx1 - 206, cy_top + 49, "无自回声 λ_echo=0 (O(1/s) 留 7.5%)", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=600)

    # Strict 100% stacked proportional bars below curve
    bar_sec_y = cy_bot + 30.0
    c.text(lx + 4, bar_sec_y, "单步注意力总质量线性占比（音频证据 vs 自生成 <think> 文本）：", size=10.2, fill=PALETTE["ink"], weight=700)
    bar_rows = [
        ("s = 1（刚开口）", 97.6, "97.6% 音频", "2.4%"),
        ("s = 60（中段）", 34.6, "34.6% 音频", "65.4% 文本回声"),
        ("s = 500（长链）", 1.08, "", "98.9% 文本主导（被字面词“太棒了”带偏）"),
    ]
    bx_s = lx + 112.0
    bw_s = lw - 120.0
    for idx, (rlbl, apct, a_txt, t_txt) in enumerate(bar_rows):
        ry = bar_sec_y + 18 + idx * 34
        c.text(bx_s - 8, ry + 11, rlbl, size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="end")
        aw = bw_s * (apct / 100.0)
        tw_b = bw_s - aw
        c.rect(bx_s, ry, max(aw, 3.0), 22, fill=SEMANTIC["teal"]["fg"], stroke="none", rx=3)
        c.rect(bx_s + max(aw, 3.0), ry, max(tw_b, 3.0), 22, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=3)
        if a_txt and aw >= 70:
            c.text(bx_s + aw / 2.0, ry + 11, a_txt, size=9.2, fill="#FFFFFF", weight=700, anchor="middle")
        if tw_b >= 110:
            c.text(bx_s + aw + tw_b / 2.0, ry + 11, t_txt, size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
        elif apct < 5:
            c.text(bx_s + 8, ry + 11, "1.1%", size=8.6, fill=SEMANTIC["teal"]["dark"], weight=700)

    c.text(lx + 4, bar_sec_y + 126, "反讽原声“太棒了，又加班”（低沉叹气）：s=500 时看声仅 1.08%，误判为开心！", size=9.5, fill=SEMANTIC["red"]["dark"], weight=600)

    # ---------------- Right Panel (b): Mean Pooling Temporal Blindness ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, panel_h,
        header="(b) 平均池化时序盲区：交换律把“前笑后骂”抹成中性",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )
    c.text(rx + rw / 2.0, ry + 10, "x̄ = (1/T) Σ x[ℓ] 满足加法交换律：时间先后与情绪正负互相抵消（式 7-4）", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

    # Two opposing audio timelines side-by-side vertically
    t_box_y1 = ry + 26
    t_box_h = 84.0
    half_w = (rw - 24) / 2.0

    # Audio 1: Laugh (+0.85) -> Scold (-0.85)
    c.rect(rx, t_box_y1, rw, t_box_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 10, t_box_y1 + 15, "样本 A：先笑后骂（真实语义 = 突然翻脸 / 高危负面）", size=10.2, fill=PALETTE["ink"], weight=700)
    c.rect(rx + 10, t_box_y1 + 28, half_w, 34, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=4)
    c.text(rx + 10 + half_w / 2.0, t_box_y1 + 45, "0–3 s 爽朗笑声 (+0.85)", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(rx + 14 + half_w, t_box_y1 + 28, half_w, 34, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=4)
    c.text(rx + 14 + half_w * 1.5, t_box_y1 + 45, "3–6 s 厉声辱骂 (-0.85)", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(rx + rw / 2.0, t_box_y1 + 73, "情绪轨迹：+0.85  ───▶  -0.85（急剧恶化）", size=9.2, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")

    # Audio 2: Scold (-0.85) -> Laugh (+0.85)
    t_box_y2 = t_box_y1 + t_box_h + 14.0
    c.rect(rx, t_box_y2, rw, t_box_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 10, t_box_y2 + 15, "样本 B：先骂后笑（真实语义 = 冲突缓和 / 破冰玩笑）", size=10.2, fill=PALETTE["ink"], weight=700)
    c.rect(rx + 10, t_box_y2 + 28, half_w, 34, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=4)
    c.text(rx + 10 + half_w / 2.0, t_box_y2 + 45, "0–3 s 厉声辱骂 (-0.85)", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.rect(rx + 14 + half_w, t_box_y2 + 28, half_w, 34, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=4)
    c.text(rx + 14 + half_w * 1.5, t_box_y2 + 45, "3–6 s 爽朗笑声 (+0.85)", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(rx + rw / 2.0, t_box_y2 + 73, "情绪轨迹：-0.85  ───▶  +0.85（由怒转喜）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=600, anchor="middle")

    # Converging arrows to Mean Pooling Collapse Box
    pool_y = t_box_y2 + t_box_h + 26.0
    mid_rx = rx + rw / 2.0
    c.line(mid_rx, t_box_y2 + t_box_h + 2, mid_rx, pool_y - 3, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, arrow_end="red")
    c.text(mid_rx + 10, t_box_y2 + t_box_h + 14, "时间平均池化（声学词袋）", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700)

    c.rect(rx, pool_y, rw, 84.0, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, rx=6)
    c.text(mid_rx, pool_y + 20, "塌缩结果：x̄_A ≡ x̄_B = 0.5×(+0.85) + 0.5×(-0.85) = 0.00", size=10.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(mid_rx, pool_y + 44, "两段含义截然相反的录音被抹成同一个“中性平淡”向量！", size=10.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(mid_rx, pool_y + 66, "同理：CLAP 词袋相似度无法分辨“警报→风铃”与“风铃→警报”", size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Bottom fix callout inside right panel
    fix_y = pool_y + 94.0
    c.rect(rx, fix_y, rw, 44.0, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    c.text(rx + 12, fix_y + 15, "✓ 正确做法：保留帧级序列 + 时间位置编码（如 12.5 Hz 因果投影）", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(rx + 12, fix_y + 33, "   搭配逐段时间戳归因，完整捕捉情绪转折点与事件先后顺序。", size=9.4, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + panel_h + 14.0, pad_x=pad_x, color="red")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch08_scaled_rope_av.svg
#    24 fps Video & 12.5 Hz Audio Scaled-RoPE Phase Lock + ITU-R BT.1359 Scale
# ---------------------------------------------------------------------------

def build_ch08_scaled_rope_av() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "音画异频锁相（Scaled-RoPE）与 ITU-R BT.1359 非对称同步安全窗（Ch08 §8.3）"
    subtitle = "上栏展示 24 fps 视频与 12.5 Hz 音频如何按真实秒级时间戳对齐相位；下栏给出严格线性 ITU-R BT.1359 音画同步安全尺"
    footer = (
        "全书统一符号约定（对齐 Ch08 式 8-7）：定义 Δ_AV = t_video - t_audio，负值表示音频滞后于画面（光速快于声速，大脑宽容至 -125 ms），"
        "正值表示音频超前于画面（违背因果律，超过 +45 ms 立刻穿帮）；等价滞后量 τ_lag = t_audio - t_video = -Δ_AV ∈ [-45, +125] ms。"
    )

    top_h = 228.0
    bot_h = 224.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Scaled-RoPE 24 fps vs 12.5 Hz over 0..1.0 s ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) Scaled-RoPE 物理时钟锁相：24 fps 视频（41.7 ms/帧）与 12.5 Hz 音频（80.0 ms/帧）统一到秒级时间戳",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    lbl_w = 186.0
    px0 = tx + lbl_w + 10.0
    px1 = tx + tw - 18.0
    pw = px1 - px0

    def xt(sec: float) -> float:
        return px0 + sec * pw

    # Left labels
    v_y = ty + 20.0
    a_y = ty + 112.0
    c.rect(tx, v_y, lbl_w, 46, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, v_y + 17, "视频流 · 24 fps", size=11.0, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(tx + 10, v_y + 35, "步长 41.67 ms · t = n/24", size=9.2, fill=PALETTE["ink_3"], mono=True)

    c.rect(tx, a_y, lbl_w, 46, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, a_y + 17, "音频流 · 12.5 Hz", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(tx + 10, a_y + 35, "步长 80.0 ms · t = m/12.5", size=9.2, fill=PALETTE["ink_3"], mono=True)

    # Sync anchor vertical guides (t = 0.0, 0.24, 0.48, 0.80, 1.00 s)
    for sec in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = xt(sec)
        c.line(xx, v_y - 6, xx, a_y + 52, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(xx, a_y + 64, f"t={sec:.1f}s", size=9.4, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # Video 24 frames over [0, 1.0 s]
    v_fw = pw / 24.0
    for n in range(24):
        fx = px0 + n * v_fw
        is_anchor = n in (0, 6, 12, 19)
        c.rect(
            fx + 1, v_y + 6, v_fw - 2, 34,
            fill=SEMANTIC["indigo"]["fg"] if is_anchor else SEMANTIC["indigo"]["soft"],
            stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.0, rx=3,
        )
        if n in (0, 6, 12, 19, 23):
            c.text(
                fx + v_fw / 2.0, v_y + 23, f"v{n}",
                size=8.8, fill="#FFFFFF" if is_anchor else SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True,
            )

    # Audio 12.5 frames over [0, 1.0 s] -> 12 full frames + 0.5 frame
    a_fw = pw / 12.5
    for m in range(12):
        fx = px0 + m * a_fw
        is_anchor = m in (0, 3, 6, 10)
        c.rect(
            fx + 1.5, a_y + 6, a_fw - 3, 34,
            fill=SEMANTIC["teal"]["fg"] if is_anchor else SEMANTIC["teal"]["soft"],
            stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, rx=3.5,
        )
        c.text(
            fx + a_fw / 2.0, a_y + 23, f"a{m}",
            size=9.2, fill="#FFFFFF" if is_anchor else SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True,
        )
    # 0.5 trailing frame
    fx12 = px0 + 12 * a_fw
    c.rect(fx12 + 1.5, a_y + 6, max(px1 - fx12 - 2, 10.0), 34, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.0, dash="3,2", rx=3)

    # Phase-lock connectors between matched timestamps: (v6 @ 0.25s <-> a3 @ 0.24s), (v12 @ 0.50s <-> a6 @ 0.48s), (v19 @ 0.79s <-> a10 @ 0.80s)
    locks = [
        (6 / 24.0 + 0.5 / 24.0, 3 / 12.5 + 0.5 / 12.5, "≈0.25s 锁相"),
        (12 / 24.0 + 0.5 / 24.0, 6 / 12.5 + 0.5 / 12.5, "≈0.50s 锁相"),
        (19 / 24.0 + 0.5 / 24.0, 10 / 12.5 + 0.5 / 12.5, "≈0.80s 锁相"),
    ]
    mid_band_y = (v_y + 46 + a_y) / 2.0
    for vt, at, llbl in locks:
        vx, ax = xt(vt), xt(at)
        c.line(vx, v_y + 42, ax, a_y + 4, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, dash="4,2")
        bw_l = estimate_text_width(llbl, 8.8, bold=True, safety=1.12) + 10
        mx = (vx + ax) / 2.0
        c.rect(mx - bw_l / 2.0, mid_band_y - 9, bw_l, 18, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=0.9, rx=4)
        c.text(mx, mid_band_y, llbl, size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Formula pill at top right
    c.rect(px0, ty + 1, pw, 16, fill="none", stroke="none")
    c.text(px0 + 4, ty + 9, "普通 RoPE 按序号 n 编码（1 s 处 v24 vs a12.5 错位失锁）  →  Scaled-RoPE 改按物理秒数 Φ(t)=t·θ_j（等价 θ_a = θ_v × 24/12.5 = 1.92 θ_v）", size=9.4, fill=PALETTE["ink_2"], weight=600)

    # ---------------- Bottom Panel (b): ITU-R BT.1359 Asymmetric Sync Scale (-200..+150 ms) ----------------
    bot_y = y_cur + top_h + 16.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) ITU-R BT.1359-1 非对称音画同步安全窗（严格线性比例尺：-200 ms 至 +150 ms）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=12.0,
    )
    sx0 = bx + 36.0
    sx1 = bx + bw - 36.0
    s_min, s_max = -200.0, 150.0

    def xs_ms(ms: float) -> float:
        return sx0 + (ms - s_min) / (s_max - s_min) * (sx1 - sx0)

    bar_y = by + 56.0
    bar_h = 62.0

    # Background zones strictly to scale
    zones = [
        (-200, -185, "red", ""),
        (-185, -125, "amber", "可接受滞后"),
        (-125, 45, "green", ""),
        (45, 90, "amber", "早响预警"),
        (90, 150, "red", "严重早响穿帮"),
    ]
    for z0, z1, col, zlbl in zones:
        x1_z, x2_z = xs_ms(z0), xs_ms(z1)
        tok = color_token(col)
        c.rect(x1_z, bar_y, x2_z - x1_z, bar_h, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.2, rx=2)
        if zlbl and x2_z - x1_z >= 90:
            c.text((x1_z + x2_z) / 2.0, bar_y + bar_h / 2.0, zlbl, size=10.2, fill=tok["dark"], weight=700, anchor="middle")

    # Zero center line drawn behind inner text boxes so it never crosses text
    z0_x = xs_ms(0)
    c.line(z0_x, bar_y - 18, z0_x, bar_y + bar_h + 12, stroke=PALETTE["ink"], stroke_width=1.6, dash="4,2")

    # Upper lane inside green safe window: ITU-R BT.1359 label (with soft green backing so 0 ms dashed line never cuts through text)
    g_mid_x = (xs_ms(-125) + xs_ms(45)) / 2.0
    g_lbl = "ITU-R BT.1359-1 不可察觉安全窗 [-125, +45] ms（宽 170 ms）"
    g_lbl_w = estimate_text_width(g_lbl, 10.2, bold=True, safety=1.06) + 8
    c.rect(g_mid_x - g_lbl_w / 2.0, bar_y + 6, g_lbl_w, 18, fill=SEMANTIC["green"]["soft"], stroke="none", rx=2)
    c.text(g_mid_x, bar_y + 15, g_lbl, size=10.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Lower lane inside green safe window: EBU R37 strict lip-sync band [-60, +40] ms
    ebu_x1, ebu_x2 = xs_ms(-60), xs_ms(40)
    c.rect(ebu_x1, bar_y + 30, ebu_x2 - ebu_x1, 25, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, dash="4,2", rx=3)
    c.text((ebu_x1 + ebu_x2) / 2.0, bar_y + 42.5, "EBU R37 严格口型 [-60, +40]", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # Zero top pill
    c.rect(z0_x - 42, bar_y - 36, 84, 19, fill=PALETTE["ink"], stroke="none", rx=4)
    c.text(z0_x, bar_y - 26.5, "0 ms 同步点", size=9.2, fill="#FFFFFF", weight=700, anchor="middle")

    # Highlight boundary markers -125 ms and +45 ms
    m125_x = xs_ms(-125)
    c.line(m125_x, bar_y - 16, m125_x, bar_y + bar_h + 10, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0)
    c.rect(m125_x - 102, bar_y - 36, 204, 19, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.1, rx=4)
    c.text(m125_x, bar_y - 26.5, "-125 ms（音频滞后宽容下限）", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    m45_x = xs_ms(45)
    c.line(m45_x, bar_y - 16, m45_x, bar_y + bar_h + 10, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0)
    c.rect(m45_x - 10, bar_y - 36, 214, 19, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, rx=4)
    c.text(m45_x + 97, bar_y - 26.5, "+45 ms（音频超前严控上限）", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Axis line & ticks
    axis_y = bar_y + bar_h + 16
    c.line(sx0, axis_y, sx1, axis_y, stroke=PALETTE["ink_2"], stroke_width=1.2)
    for tk in [-200, -185, -125, -60, 0, 45, 90, 150]:
        xx = xs_ms(tk)
        c.line(xx, axis_y - 4, xx, axis_y + 4, stroke=PALETTE["ink_2"], stroke_width=1.1)
        sign = "+" if tk > 0 else ""
        c.text(xx, axis_y + 16, f"{sign}{tk}", size=9.4, fill=PALETTE["ink_2"], weight=700 if tk in (-125, 0, 45) else 400, anchor="middle", mono=True)

    # Bottom asymmetric directional captions
    c.text(sx0, axis_y + 36, "◀ 负侧 Δ_AV < 0：声音晚于画面（音频滞后 · 物理自然，容忍达 -125 ms）", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(sx1, axis_y + 36, "正侧 Δ_AV > 0：声音早于画面（音频超前 · 违背因果，超 +45 ms 穿帮）▶", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 7. figures/svg/svg_ch09_duplex_paradigms.svg
#    Five Open-Source Full-Duplex Paradigms Horizontal Timeline Comparison
# ---------------------------------------------------------------------------

def build_ch09_duplex_paradigms() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "五大开源全双工时序范式横向对比时间轴（Ch09 §9.3 · 对齐表 9-1）"
    subtitle = "统一 0–1,000 ms 线性时间轴（设 t = 400 ms 用户开口插话）：对照表 9-1 五大代表的时钟粒度、门控机制与打断响应机理"
    footer = (
        "选型对照（对齐 Ch09 表 9-1）：零文本权重改写复用现成 LLM 选 Freeze-Omni；电话级双流极速打断选 Moshi / PersonaPlex-7B（发布版 170 ms / 实验版 70 ms）；"
        "广域网高抖动首选 SyncLLM 固定时间槽吸收 RTT；端侧边看边说选 MiniCPM-o 4.5 块级交错；免码本连续思考与平滑轮转选 SALMONN-omni / VoiceChat。"
    )

    row_h = 74.0
    row_gap = 12.0
    board_top_pad = 38.0
    axis_h = 38.0
    n_rows = 5
    board_h = board_top_pad + n_rows * row_h + (n_rows - 1) * row_gap + axis_h + 12.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + 22.0 + board_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)
    y_cur = c.draw_legend(
        [
            ("用户上行语音 / 打断信号 (U)", "amber"),
            ("系统下行语音输出 (S)", "teal"),
            ("内心独白 / 先行文本流 (T)", "indigo"),
            ("隐态门控 / 墙钟同步槽", "green"),
            ("打断响应 / 停顿切换", "red"),
        ],
        y_cur + 2,
        pad_x=pad_x,
    )

    board_y = y_cur + 2
    c.rect(pad_x, board_y, avail_w, board_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.2, rx=7)

    lbl_w = 228.0
    px0 = pad_x + lbl_w + 14.0
    px1 = pad_x + avail_w - 20.0
    pw = px1 - px0

    def xt(ms: float) -> float:
        return px0 + (ms / 1000.0) * pw

    tracks_y0 = board_y + board_top_pad
    tracks_y1 = tracks_y0 + n_rows * row_h + (n_rows - 1) * row_gap

    # Vertical grid 0..1000 ms step 100
    for tk in range(0, 1001, 100):
        xx = xt(tk)
        c.line(xx, tracks_y0 - 4, xx, tracks_y1 + 6, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(xx - 4 if tk == 1000 else xx, tracks_y1 + 18, f"{tk} ms", size=9.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Row specs (strictly aligned with Ch09 Table 9-1)
    rows = [
        ("① Freeze-Omni (L1 隐态边车)", "零文本权重改写 + 双缓冲", "370–953 ms · ∇θ_LLM = 0", "green"),
        ("② Moshi / PersonaPlex (L2)", "12.5 Hz 双流并行 + 内心独白", "发布版 170 ms / 实验版 70 ms", "teal"),
        ("③ SyncLLM (L2 固定时间槽)", "墙钟 200 ms 等宽槽前瞻双方", "前瞻缓冲吸收广域网 RTT", "slate"),
        ("④ MiniCPM-o 4.5 (L2 交错)", "块级多模态交错 + 实时打断", "<12 GiB 端侧 · 视听门控", "indigo"),
        ("⑤ SALMONN-omni / VoiceChat", "全双工思考与平滑轮转", "免码本连续流 · 并发工具轨", "amber"),
    ]

    # Left cards & lane frames
    for i, (rname, rsub, rlat, col) in enumerate(rows):
        ry = tracks_y0 + i * (row_h + row_gap)
        tok = color_token(col)
        c.rect(pad_x + 10, ry, lbl_w - 6, row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=5)
        c.text(pad_x + 18, ry + 18, rname, size=11.0, fill=tok["dark"], weight=700)
        c.text(pad_x + 18, ry + 38, rsub, size=9.3, fill=PALETTE["ink_2"])
        c.text(pad_x + 18, ry + 57, rlat, size=9.1, fill=tok["dark"], weight=600, mono=True)
        c.rect(px0, ry + 3, pw, row_h - 6, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)

    # Barge-in vertical line at t = 400 ms (behind segments)
    bi_x = xt(400)
    c.line(bi_x, tracks_y0 - 8, bi_x, tracks_y1 + 4, stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, dash="5,3")
    c.rect(bi_x - 86, board_y + 8, 172, 21, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, rx=4)
    c.text(bi_x, board_y + 18.5, "t = 400 ms 用户开口插话", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Helper to draw a block in row i, sub-lane top (0) or bottom (1)
    def seg(row_i: int, lane: int, s0: float, s1: float, label: str, col: str, *, dash: bool = False, font_s: float = 8.9) -> None:
        ry = tracks_y0 + row_i * (row_h + row_gap)
        sy = ry + (8 if lane == 0 else 40)
        sh = 26.0
        x1, x2 = xt(s0), xt(s1)
        tok = color_token(col)
        c.rect(x1, sy, max(x2 - x1, 4.0), sh, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.2, rx=3.5, dash="3,2" if dash else "")
        if label:
            c.text((x1 + x2) / 2.0, sy + sh / 2.0, label, size=font_s, fill=tok["dark"], weight=700, anchor="middle")

    # Row 0: ① Freeze-Omni (Frozen LLM + Dual Buffer + 3-state head)
    seg(0, 0, 0, 440, "发声缓冲：流式解码输出 S（读缓冲）", "teal", font_s=8.8)
    seg(0, 0, 440, 620, "三态头判停退让", "red", dash=True, font_s=8.6)
    seg(0, 0, 620, 1000, "冻结主干新生成 → 写缓冲 S'", "green", font_s=8.8)
    seg(0, 1, 0, 400, "监听缓冲：分块编码器攒块（继续说）", "slate", dash=True, font_s=8.6)
    seg(0, 1, 400, 620, "双缓冲入块 → 隐态头触发打断 U", "amber", font_s=8.6)
    seg(0, 1, 620, 1000, "用户收口 · 继续监听 U", "slate", dash=True, font_s=8.6)

    # Row 1: ② Moshi / PersonaPlex (12.5 Hz / 80 ms locked dual-stream parallel)
    for k in range(5):
        seg(1, 0, k * 80, (k + 1) * 80 - 2, "S" if k > 0 else "T→S", "teal", font_s=8.4)
    seg(1, 0, 400, 560, "退让 (70/170ms)", "red", dash=True, font_s=8.5)
    seg(1, 0, 560, 660, "静默倾听", "slate", dash=True, font_s=8.5)
    seg(1, 0, 660, 1000, "内心独白先行 + 新答复 S'", "indigo", font_s=8.8)
    seg(1, 1, 0, 400, "用户背景流 U（每 80 ms 同步入模）", "slate", dash=True, font_s=8.6)
    seg(1, 1, 400, 660, "用户插话 U（同步并排流，免外置 VAD）", "amber", font_s=8.8)
    seg(1, 1, 660, 1000, "用户收口 U", "slate", dash=True, font_s=8.6)

    # Row 2: ③ SyncLLM (Fixed 200 ms Wall-Clock Slots)
    for k in range(5):
        s0, s1 = k * 200, (k + 1) * 200 - 3
        if k < 2:
            seg(2, 0, s0, s1, f"槽{k+1}: S前瞻200ms", "green", font_s=8.5)
            seg(2, 1, s0, s1, f"槽{k+1}: U同步入槽", "slate", dash=True, font_s=8.5)
        elif k == 2:
            seg(2, 0, s0, s1, "槽3: 槽尾切换", "red", dash=True, font_s=8.5)
            seg(2, 1, s0, s1, "槽3: U插话入槽", "amber", font_s=8.5)
        else:
            seg(2, 0, s0, s1, f"槽{k+1}: 新答复S'", "teal", font_s=8.5)
            seg(2, 1, s0, s1, f"槽{k+1}: U同步槽", "slate", dash=True, font_s=8.5)

    # Row 3: ④ MiniCPM-o 4.5 (Chunk-level multimodal interleaving + real-time barge-in)
    seg(3, 0, 0, 440, "视听块交错输出 <SPEAK> S（异步 TTS）", "teal", font_s=8.7)
    seg(3, 0, 440, 640, "实时打断切 <LISTEN>", "red", dash=True, font_s=8.6)
    seg(3, 0, 640, 1000, "新宏片交错答复 <SPEAK> S'", "indigo", font_s=8.8)
    seg(3, 1, 0, 400, "1 Hz 视听宏片同步感知流（音+画）", "slate", dash=True, font_s=8.6)
    seg(3, 1, 400, 640, "用户插话 U（门控快路径截断）", "amber", font_s=8.7)
    seg(3, 1, 640, 1000, "视听宏片续监听 U", "slate", dash=True, font_s=8.6)

    # Row 4: ⑤ SALMONN-omni / VoiceChat (Full-duplex thinking + smooth turn-taking)
    seg(4, 0, 0, 440, "连续语音流输出 S / 过渡垫话", "teal", font_s=8.8)
    seg(4, 0, 440, 640, "thinking 思考态 / 并行查库", "green", dash=True, font_s=8.6)
    seg(4, 0, 640, 1000, "平滑轮转输出新答复 S'", "amber", font_s=8.8)
    seg(4, 1, 0, 400, "连续音频隐向量直入主干（免码本）", "slate", dash=True, font_s=8.6)
    seg(4, 1, 400, 640, "用户插话 U（思考态实时吸收语义）", "amber", font_s=8.6)
    seg(4, 1, 640, 1000, "用户收口 U", "slate", dash=True, font_s=8.6)

    c.line(px0, tracks_y1 + 4, px1 + 6, tracks_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((px0 + px1) / 2.0, tracks_y1 + 33, "统一线性墙钟时间轴（ms）· 每行上轨为系统发声/文本机制，下轨为用户音频输入轨", size=10.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    c.draw_footer(footer, board_y + board_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch10_browser_aec_pitfalls.svg
#    Top: Browser AudioWorklet -> Chromium AEC -> Bluetooth HFP 8kHz Pitfalls
#    Bottom: Multi-Turn O(K^2) Staircase Cost Area vs Sliding-Window Capping
# ---------------------------------------------------------------------------

def build_ch10_browser_aec_pitfalls() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "语音智能体生产双坑：浏览器 AEC / 蓝牙 HFP 降采样链路 与 多轮 O(K²) 成本滑窗削顶（Ch10）"
    subtitle = "上栏拆解 Chromium Bug 687574 回声自打断与蓝牙 8 kHz 窄带毁损擦音；下栏按 E10-14 精确重算 40 轮上下文复利面积与滑窗削顶"
    footer = (
        "上线必查清单（Ch10 §10.3–10.4）：① 客户端严禁 AudioWorklet 直通 destination，必须经 WebRTC 原生音轨送入 AEC3 参考（误打断 53.2% → 0.0%）；\n"
        "② 蓝牙 HFP 3.4 kHz 截断抹除 /s/ 与 /f/ 须做宽带协商或复核；\n"
        "③ 无缓存多轮 S2S 必开 contextWindowCompression，40 轮于 k=24 触发削顶（纯历史重算省 35.6% / 含系统提示全口径账单省 31.98%）。"
    )

    top_h = 224.0
    bot_h = 262.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Browser AudioWorklet -> AEC -> Bluetooth HFP ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 客户端实时音频排坑链路：Chromium Bug 687574（AEC 失明自打断）与蓝牙 HFP 8 kHz 窄带陷阱",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    # Two horizontal rows inside top panel: Top = Pitfall (Red), Bottom = Production Fix (Green)
    # Plus rightmost box for Bluetooth HFP 8 kHz narrowband
    chain_w = tw * 0.72
    hfp_x = tx + chain_w + 16.0
    hfp_w = tw - chain_w - 16.0

    # Row 1: Pitfall path (y = ty + 6 .. ty + 84)
    p_y = ty + 6.0
    p_h = 78.0
    c.rect(tx, p_y, chain_w, p_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    c.text(tx + 10, p_y + 14, "✗ 失效路径（Chromium Bug 687574：WebAudio 绕过浏览器 AEC3 参考）", size=10.0, fill=SEMANTIC["red"]["dark"], weight=700)

    p_boxes = [
        ("TTS 音频流", "WebSocket PCM", "slate"),
        ("AudioWorklet", "直通 destination", "red"),
        ("免提扬声器外放", "回声漏入麦克风", "amber"),
        ("WebRTC AEC3 失明", "ERLE ≈ 0 dB → 自打断", "red"),
    ]
    pb_gap = 22.0
    pb_w = (chain_w - 20 - 3 * pb_gap) / 4.0
    for i, (bt, bs, col) in enumerate(p_boxes):
        bx = tx + 10 + i * (pb_w + pb_gap)
        tok = color_token(col)
        c.rect(bx, p_y + 26, pb_w, 44, fill=PALETTE["surface"], stroke=tok["fg"], stroke_width=1.2, rx=4.5)
        c.text(bx + pb_w / 2.0, p_y + 40, bt, size=9.8, fill=tok["dark"], weight=700, anchor="middle")
        c.text(bx + pb_w / 2.0, p_y + 57, bs, size=8.8, fill=PALETTE["ink_3"], anchor="middle")
        if i < 3:
            c.line(bx + pb_w + 2, p_y + 48, bx + pb_w + pb_gap - 3, p_y + 48, stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, arrow_end="red")

    # Row 2: Fix path (y = p_y + p_h + 12 ..)
    f_y = p_y + p_h + 12.0
    f_h = 78.0
    c.rect(tx, f_y, chain_w, f_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=6)
    c.text(tx + 10, f_y + 14, "✓ 生产正解（WebRTC 原生音轨提供远端回声参考，ERLE ≈ 22 dB，误打断降至 0.0%）", size=10.0, fill=SEMANTIC["green"]["dark"], weight=700)

    f_boxes = [
        ("TTS 媒体流", "AudioWorklet / Opus", "teal"),
        ("MediaStream 路由", "经 RTCPeerConnection", "green"),
        ("原生 <audio> 播放", "同步送入 AEC3 参考", "green"),
        ("干净近端人声", "仅真实插话触发打断", "teal"),
    ]
    for i, (bt, bs, col) in enumerate(f_boxes):
        bx = tx + 10 + i * (pb_w + pb_gap)
        tok = color_token(col)
        c.rect(bx, f_y + 26, pb_w, 44, fill=PALETTE["surface"], stroke=tok["fg"], stroke_width=1.2, rx=4.5)
        c.text(bx + pb_w / 2.0, f_y + 40, bt, size=9.8, fill=tok["dark"], weight=700, anchor="middle")
        c.text(bx + pb_w / 2.0, f_y + 57, bs, size=8.8, fill=PALETTE["ink_3"], anchor="middle")
        if i < 3:
            c.line(bx + pb_w + 2, f_y + 48, bx + pb_w + pb_gap - 3, f_y + 48, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, arrow_end="green")

    # Right card: Bluetooth HFP 8 kHz Narrowband Trap
    c.rect(hfp_x, p_y, hfp_w, p_h + f_h + 12.0, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=6)
    c.text(hfp_x + hfp_w / 2.0, p_y + 18, "蓝牙 HFP 8 kHz 窄带陷阱", size=10.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.line(hfp_x + 10, p_y + 30, hfp_x + hfp_w - 10, p_y + 30, stroke=SEMANTIC["amber"]["border"], stroke_width=1.0)
    # Mini linear frequency spectrum bar 0..8 kHz showing 3.4 kHz brickwall
    sp_x = hfp_x + 14
    sp_w = hfp_w - 28
    sp_y = p_y + 44
    pass_w = sp_w * (3.4 / 8.0)
    c.rect(sp_x, sp_y, pass_w, 22, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, rx=2)
    c.text(sp_x + pass_w / 2.0, sp_y + 11, "0.3–3.4k 保留", size=8.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.rect(sp_x + pass_w, sp_y, sp_w - pass_w, 22, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, dash="3,2", rx=2)
    c.text(sp_x + pass_w + (sp_w - pass_w) / 2.0, sp_y + 11, "4–8k 擦音全灭", size=8.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(sp_x, sp_y + 32, "0 kHz", size=8.2, fill=PALETTE["ink_3"], mono=True)
    c.text(sp_x + pass_w, sp_y + 32, "3.4k", size=8.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(sp_x + sp_w, sp_y + 32, "8 kHz", size=8.2, fill=PALETTE["ink_3"], anchor="end", mono=True)

    hfp_notes = [
        "一开蓝牙麦即强退 8 kHz 窄带",
        "高频 /s/ /f/ 能量集中 4–8 kHz",
        "导致 fifteen / sixteen 反复混淆",
        "对策：切机载麦或宽带 G.722",
    ]
    cy_h = sp_y + 49
    for hn in hfp_notes:
        c.text(hfp_x + 12, cy_h, f"• {hn}", size=9.2, fill=PALETTE["ink_2"])
        cy_h += 16.5

    # ---------------- Bottom Panel (b): Multi-Turn O(K^2) Staircase vs Sliding Window ----------------
    bot_y = y_cur + top_h + 16.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 无缓存多轮对话 O(K²) 历史重算阶梯面积 vs 滑窗上下文压缩削顶（对齐 E10-14，40 轮精确数值）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    chart_w = bw * 0.68
    stat_x = bx + chart_w + 18.0
    stat_w = bw - chart_w - 18.0

    gx0 = bx + 58.0
    gx1 = bx + chart_w - 12.0
    gy_top = by + 18.0
    gy_bot = by + bh - 38.0
    k_max = 40
    tok_max = 45000.0

    def xk(k: float) -> float:
        return gx0 + (k / k_max) * (gx1 - gx0)

    def ytok(val: float) -> float:
        return gy_bot - (val / tok_max) * (gy_bot - gy_top)

    # Gridlines
    for tv in [0, 10000, 20000, 25000, 30000, 40000]:
        yy = ytok(tv)
        is_trig = tv == 25000
        c.line(
            gx0, yy, gx1, yy,
            stroke=SEMANTIC["amber"]["fg"] if is_trig else PALETTE["grid"],
            stroke_width=1.4 if is_trig else 0.9,
            dash="5,3" if is_trig else "",
        )
        c.text(gx0 - 7, yy, f"{tv // 1000}k", size=9.2, fill=SEMANTIC["amber"]["dark"] if is_trig else PALETTE["ink_3"], weight=700 if is_trig else 400, anchor="end", mono=True)
    for kv in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
        xx = xk(kv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, gy_bot + 13, f"k={kv}", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Exact E10-14 series: P_0=1000, delta=1050/turn, trigger when P_0+hist > 25000 (k=24: 1000+24150=25150>25000) -> drop to keep_hist=7000
    p0_prompt = 1000.0
    delta_hist = 1050.0
    w_trig = 25000.0
    w_win = 8000.0
    keep_hist = w_win - p0_prompt  # 7000.0

    uncomp_vals: list[float] = []
    comp_vals: list[float] = []
    cur_comp = 0.0
    for k in range(1, k_max + 1):
        uncomp_vals.append((k - 1) * delta_hist)
        if p0_prompt + cur_comp > w_trig:
            cur_comp = keep_hist
        comp_vals.append(cur_comp)
        cur_comp += delta_hist

    # Build staircase polygons for filled area comparison
    def stair_pts(vals: list[float]) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(xk(0), gy_bot)]
        for i, v in enumerate(vals):
            pts.append((xk(i), ytok(v)))
            pts.append((xk(i + 1), ytok(v)))
        pts.append((xk(len(vals)), gy_bot))
        return pts

    uncomp_poly = stair_pts(uncomp_vals)
    comp_poly = stair_pts(comp_vals)

    # Shaded red area (uncompressed O(K^2))
    d_un = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in uncomp_poly) + " Z"
    c.path(d_un, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, opacity=0.85,
           bounds=(gx0, gy_top, gx1, gy_bot))

    # Shaded teal area (sliding-window capped O(K))
    d_co = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in comp_poly) + " Z"
    c.path(d_co, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, opacity=0.92,
           bounds=(gx0, gy_top, gx1, gy_bot))

    # Re-draw trigger line cleanly on top
    c.line(gx0, ytok(w_trig), gx1, ytok(w_trig), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, dash="5,3")
    c.text(gx0 + 8, ytok(w_trig) - 9, "触发滑窗阈值 W_trig = 25,000（k=24 时 P_0+hist=25,150 削顶）", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700)

    # Annotate shaved triangular area inside a clean callout box centered in the red triangle
    shave_cx = xk(34.0)
    shave_cy = ytok(30800)
    c.rect(shave_cx - 64, shave_cy - 18, 128, 36, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4, opacity=0.94)
    c.text(shave_cx, shave_cy - 6, "滑窗削顶省下的面积", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(shave_cx, shave_cy + 9, "(-35.6% 纯历史重算)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(xk(32), ytok(8500), "滑窗锯齿封顶 O(K)", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # Axes
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 - 10, "每轮", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 + 6, "历史", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 29, "对话轮次 k（每轮新增 Δ_hist = 1,050 音频 token · 面积即 40 轮累计计费历史）", size=9.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right summary card with exact numbers
    sum_uncomp = int(round(sum(uncomp_vals)))
    sum_comp = int(round(sum(comp_vals)))
    assert sum_uncomp == 819000, f"Unexpected sum_uncomp={sum_uncomp}"
    assert sum_comp == 527450, f"Unexpected sum_comp={sum_comp}"
    c.rect(stat_x, by + 6, stat_w, bh - 16, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(stat_x + 12, by + 24, "40 轮上下文账单核算（E10-14）", size=11.0, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.line(stat_x + 12, by + 36, stat_x + stat_w - 12, by + 36, stroke=PALETTE["line"], stroke_width=1.0)

    stat_items = [
        ("无压缩纯历史 O(K²)：", f"{sum_uncomp:,} tok", "red"),
        ("滑窗削顶纯历史 O(K)：", f"{sum_comp:,} tok (纯历史省 35.6%)", "teal"),
        ("含系统提示全口径账单：", "$0.0930 / min (全口径省 31.98%)", "green"),
        ("缓存失效最坏暴涨：", "复利膨胀 3.52×", "amber"),
    ]
    sy = by + 48
    for k_lbl, v_lbl, col in stat_items:
        tok = color_token(col)
        c.rect(stat_x + 10, sy, stat_w - 20, 32, fill=tok["tint"], stroke=tok["border"], stroke_width=1.0, rx=4)
        c.text(stat_x + 18, sy + 10, k_lbl, size=9.2, fill=PALETTE["ink_2"], weight=600)
        c.text(stat_x + 18, sy + 24, v_lbl, size=9.8, fill=tok["dark"], weight=700, mono=True)
        sy += 38

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# Entrypoint & Automated XML + Bounds Verification
# ---------------------------------------------------------------------------

WAVE2_SPECS: list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]] = [
    ("svg_ch01_v2v_waterfall.svg", build_ch01_v2v_waterfall),
    ("svg_ch02_cif_waterlevel.svg", build_ch02_cif_waterlevel),
    ("svg_ch04_ctc_rnnt_grid.svg", build_ch04_ctc_rnnt_grid),
    ("svg_ch05_ttfa_waterfall.svg", build_ch05_ttfa_waterfall),
    ("svg_ch07_attn_dilution.svg", build_ch07_attn_dilution),
    ("svg_ch08_scaled_rope_av.svg", build_ch08_scaled_rope_av),
    ("svg_ch09_duplex_paradigms.svg", build_ch09_duplex_paradigms),
    ("svg_ch10_browser_aec_pitfalls.svg", build_ch10_browser_aec_pitfalls),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in WAVE2_SPECS:
        svg_text, canvas = builder()
        out_path = OUT_DIR / filename

        # 1. Strict XML well-formedness check
        try:
            root = validate_svg_xml(svg_text)
        except ET.ParseError as exc:
            failures.append(f"{filename}: XML ParseError: {exc}")
            continue

        # 2. Accessibility & zero-external-link check
        role = root.attrib.get("role")
        has_title = root.find("{http://www.w3.org/2000/svg}title") is not None
        if role != "img" or not has_title:
            failures.append(f"{filename}: missing role='img' or <title>")
        if "http://" in svg_text.replace("http://www.w3.org/2000/svg", "") or "https://" in svg_text:
            failures.append(f"{filename}: unexpected external URL detected")

        # 3. Bounding-box out-of-bounds self-check
        bounds_issues = canvas.validate_bounds(tol=3.0)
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

    print(f"\nAll {len(WAVE2_SPECS)} Wave 2 SVG figures generated and passed XML + bounds self-checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
