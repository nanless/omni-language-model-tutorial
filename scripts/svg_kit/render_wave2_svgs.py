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


def _draw_speech_wave(
    c: SvgCanvas,
    x: float,
    y_mid: float,
    w: float,
    amp: float,
    *,
    stroke: str,
    stroke_width: float = 1.45,
    cycles: float = 9.0,
    samples: int = 120,
    bursts: tuple[tuple[float, float, float], ...] = ((0.20, 0.14, 1.0), (0.55, 0.16, 0.85), (0.83, 0.11, 0.70)),
    baseline: bool = True,
) -> None:
    """Draw a natural multi-syllable modulated speech waveform."""
    if baseline:
        c.line(x, y_mid, x + w, y_mid, stroke=PALETTE["line"], stroke_width=0.8)
    pts: list[tuple[float, float]] = []
    for i in range(samples + 1):
        u = i / samples
        env = 0.06
        for center, sigma, gain in bursts:
            env += gain * math.exp(-0.5 * ((u - center) / sigma) ** 2)
        env = min(env, 1.0)
        carrier = (
            0.62 * math.sin(2.0 * math.pi * cycles * u)
            + 0.28 * math.sin(2.0 * math.pi * (cycles * 2.13) * u + 0.7)
            + 0.14 * math.sin(2.0 * math.pi * (cycles * 3.47) * u + 1.4)
        )
        pts.append((x + u * w, y_mid - amp * env * carrier))
    svg_polyline(c, pts, stroke=stroke, stroke_width=stroke_width)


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
                (490, 550, "网络", "60", "slate"),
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
        "端到端结论：传统级联 1,150 ms（300+200+350+220+80），流式级联压至 550 ms（深度投机 370–410 ms），"
        "原生全双工 S2S 仅 320 ms（内核 240 ms + 网络 80 ms），较传统级联提速 3.59×。"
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
                    c.text(cx, bar_y + bar_h * 0.72, f"{ms_str}ms", size=8.8, fill=PALETTE["ink_2"], anchor="middle", mono=True)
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

    title = "声学四级降维与 CIF 蓄水泄洪"
    subtitle = "10 s 四级视觉降维与 6 帧 CIF 锯齿蓄水手算"
    footer = (
        "12.5 Hz 固定适配器省 16× 算力；CIF 跳静音压至 ~25 tok，但长静音正偏置可触发幽灵发放。"
    )

    top_h = 212.0
    bot_h = 278.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(34.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): 4-Stage Visual Dimensionality Reduction ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 10 s 四级降维流图",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    box_y = ty + 4.0
    box_h = th - 10.0  # 154px
    w1, w2, w3 = 188.0, 188.0, 180.0
    gap12, gap23 = 36.0, 36.0
    x1 = tx
    x2 = x1 + w1 + gap12
    x3 = x2 + w2 + gap23

    # Stage 1: 16 kHz high-density continuous waveform
    tok1 = color_token("slate")
    c.rect(x1, box_y, w1, box_h, fill=tok1["tint"], stroke=tok1["border"], stroke_width=1.2, rx=6)
    c.rect(x1 + 1, box_y + 1, w1 - 2, 24, fill=tok1["soft"], stroke="none", rx=5)
    c.text(x1 + w1 / 2.0, box_y + 13, "① 16 kHz 声波", size=10.6, fill=tok1["dark"], weight=700, anchor="middle")
    c.rect(x1 + 10, box_y + 32, w1 - 20, 76, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
    _draw_speech_wave(
        c, x1 + 14, box_y + 70, w1 - 28, 28.0,
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.35, cycles=15.0, samples=140,
        bursts=((0.18, 0.10, 0.95), (0.50, 0.12, 1.00), (0.82, 0.09, 0.80)),
    )
    c.text(x1 + w1 / 2.0, box_y + 130, "160,000 点", size=10.6, fill=tok1["dark"], weight=700, anchor="middle", mono=True)

    # Arrow 1 -> 2
    ay_mid = box_y + box_h * 0.50
    c.line(x1 + w1 + 3, ay_mid, x2 - 4, ay_mid, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")
    c.text((x1 + w1 + x2) / 2.0, ay_mid - 13, "STFT", size=8.8, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    # Stage 2: 2D Log-Mel spectrogram heatmap
    tok2 = color_token("teal")
    c.rect(x2, box_y, w2, box_h, fill=tok2["tint"], stroke=tok2["border"], stroke_width=1.2, rx=6)
    c.rect(x2 + 1, box_y + 1, w2 - 2, 24, fill=tok2["soft"], stroke="none", rx=5)
    c.text(x2 + w2 / 2.0, box_y + 13, "② Log-Mel", size=10.6, fill=tok2["dark"], weight=700, anchor="middle")
    hm_x, hm_y, hm_w, hm_h = x2 + 10, box_y + 32, w2 - 20, 76
    c.rect(hm_x, hm_y, hm_w, hm_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
    n_rows, n_cols = 6, 14
    cell_w = (hm_w - 8) / n_cols
    cell_h = (hm_h - 8) / n_rows
    mel_fills = [PALETTE["grid"], "#CFE7E9", "#8BC5CB", "#3C969E", "#0F6A73", "#B45309"]
    for r in range(n_rows):
        freq_u = 1.0 - r / (n_rows - 1)
        for col_i in range(n_cols):
            u = (col_i + 0.5) / n_cols
            e_t = (
                0.95 * math.exp(-0.5 * ((u - 0.18) / 0.11) ** 2)
                + 1.00 * math.exp(-0.5 * ((u - 0.50) / 0.13) ** 2)
                + 0.85 * math.exp(-0.5 * ((u - 0.82) / 0.10) ** 2)
            )
            formant = 0.55 * math.exp(-((freq_u - 0.28) / 0.28) ** 2) + 0.45 * math.exp(-((freq_u - 0.65) / 0.25) ** 2)
            lvl = min(5, int((e_t * formant) * 6.2))
            c.rect(
                hm_x + 4 + col_i * cell_w + 0.8,
                hm_y + 4 + r * cell_h + 0.8,
                cell_w - 1.6,
                cell_h - 1.6,
                fill=mel_fills[lvl], stroke="none", rx=1.2,
            )
    c.text(x2 + w2 / 2.0, box_y + 130, "1,000 帧 (100Hz)", size=10.2, fill=tok2["dark"], weight=700, anchor="middle", mono=True)

    # Arrow 2 -> 3
    c.line(x2 + w2 + 3, ay_mid, x3 - 4, ay_mid, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")
    c.text((x2 + w2 + x3) / 2.0, ay_mid - 13, "2×", size=8.8, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    # Stage 3: 50 Hz SSL/Whisper encoder bar sequence
    tok3 = color_token("indigo")
    c.rect(x3, box_y, w3, box_h, fill=tok3["tint"], stroke=tok3["border"], stroke_width=1.2, rx=6)
    c.rect(x3 + 1, box_y + 1, w3 - 2, 24, fill=tok3["soft"], stroke="none", rx=5)
    c.text(x3 + w3 / 2.0, box_y + 13, "③ 编码帧", size=10.6, fill=tok3["dark"], weight=700, anchor="middle")
    bar_bx, bar_by, bar_bw, bar_bh = x3 + 10, box_y + 32, w3 - 20, 76
    c.rect(bar_bx, bar_by, bar_bw, bar_bh, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
    n_enc = 16
    eb_gap = 2.5
    eb_w = (bar_bw - 12 - (n_enc - 1) * eb_gap) / n_enc
    for k in range(n_enc):
        u = (k + 0.5) / n_enc
        e_v = (
            0.18
            + 0.78 * math.exp(-0.5 * ((u - 0.18) / 0.11) ** 2)
            + 0.84 * math.exp(-0.5 * ((u - 0.50) / 0.12) ** 2)
            + 0.70 * math.exp(-0.5 * ((u - 0.82) / 0.10) ** 2)
        )
        eh = max(7.0, min(bar_bh - 14, e_v * (bar_bh - 16)))
        ex = bar_bx + 6 + k * (eb_w + eb_gap)
        c.rect(ex, bar_by + bar_bh - 6 - eh, eb_w, eh, fill=tok3["fg"], stroke="none", rx=1.5, opacity=0.82 if e_v > 0.35 else 0.35)
    c.line(bar_bx + 5, bar_by + bar_bh - 6, bar_bx + bar_bw - 5, bar_by + bar_bh - 6, stroke=PALETTE["line_strong"], stroke_width=0.9)
    c.text(x3 + w3 / 2.0, box_y + 130, "500 帧 (50Hz)", size=10.2, fill=tok3["dark"], weight=700, anchor="middle", mono=True)

    # Fork from Stage 3 into two parallel Token representations
    x_c3_r = x3 + w3
    x_fork = x_c3_r + 16.0
    x_br = x_c3_r + 74.0
    br_w = tx + tw - x_br
    br_h = 72.0
    br_gap = 10.0
    y_br1 = box_y
    y_br2 = box_y + br_h + br_gap
    y_b1_mid = y_br1 + br_h / 2.0
    y_b2_mid = y_br2 + br_h / 2.0

    c.line(x_c3_r + 2, ay_mid, x_fork, ay_mid, stroke=PALETTE["ink_2"], stroke_width=1.6)
    c.line(x_fork, y_b1_mid, x_fork, y_b2_mid, stroke=PALETTE["ink_2"], stroke_width=1.6)
    c.line(x_fork, y_b1_mid, x_br - 4, y_b1_mid, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7, arrow_end="amber")
    c.text((x_fork + x_br - 4) / 2.0, y_b1_mid - 12, "4×", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.line(x_fork, y_b2_mid, x_br - 4, y_b2_mid, stroke=SEMANTIC["green"]["fg"], stroke_width=1.7, arrow_end="green")
    c.text((x_fork + x_br - 4) / 2.0, y_b2_mid - 12, "CIF", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Branch 4a: 12.5 Hz sparse uniform discrete token dot matrix
    tok4a = color_token("amber")
    c.rect(x_br, y_br1, br_w, br_h, fill=tok4a["tint"], stroke=tok4a["border"], stroke_width=1.2, rx=6)
    c.rect(x_br + 1, y_br1 + 1, br_w - 2, 22, fill=tok4a["soft"], stroke="none", rx=5)
    c.text(x_br + 10, y_br1 + 12, "④a 12.5 Hz", size=10.0, fill=tok4a["dark"], weight=700)
    svg_badge(c, x_br + br_w - 8, y_br1 + 12, "125 帧 · 16×省", color="amber", font_size=8.8, anchor="end", mono=False)
    dot_x0, dot_x1, dot_y = x_br + 18, x_br + br_w - 72, y_br1 + 47
    c.line(dot_x0, dot_y, dot_x1, dot_y, stroke=tok4a["border"], stroke_width=1.2)
    for j in range(10):
        dx = dot_x0 + j * (dot_x1 - dot_x0) / 9.0
        c.circle(dx, dot_y, 5.2, fill=tok4a["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.text(x_br + br_w - 10, dot_y, "80ms", size=9.0, fill=tok4a["dark"], weight=700, anchor="end", mono=True)

    # Branch 4b: CIF adaptive short token sequence (skips silence)
    tok4b = color_token("green")
    c.rect(x_br, y_br2, br_w, br_h, fill=tok4b["tint"], stroke=tok4b["border"], stroke_width=1.2, rx=6)
    c.rect(x_br + 1, y_br2 + 1, br_w - 2, 22, fill=tok4b["soft"], stroke="none", rx=5)
    c.text(x_br + 10, y_br2 + 12, "④b CIF", size=10.0, fill=tok4b["dark"], weight=700)
    svg_badge(c, x_br + br_w - 8, y_br2 + 12, "~25 tok", color="green", font_size=8.8, anchor="end", mono=True)
    dot_y2 = y_br2 + 47
    c.line(dot_x0, dot_y2, dot_x1, dot_y2, stroke=tok4b["border"], stroke_width=1.2, dash="3,2")
    for u_tok in (0.17, 0.46, 0.54, 0.83):
        dx = dot_x0 + u_tok * (dot_x1 - dot_x0)
        c.circle(dx, dot_y2, 6.2, fill=tok4b["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(dot_x0 + 0.31 * (dot_x1 - dot_x0), dot_y2 - 12, "跳静音", size=8.8, fill=PALETTE["ink_3"], anchor="middle")
    c.text(x_br + br_w - 10, dot_y2, "自适应", size=9.0, fill=tok4b["dark"], weight=700, anchor="end")

    # ---------------- Bottom Panel (b): Continuous Sawtooth CIF Accumulate-and-Fire Curve ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) CIF 锯齿蓄水与泄洪劈分",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    chart_w = bw0 * 0.74
    side_x = bx0 + chart_w + 16.0
    side_w = bw0 - chart_w - 16.0

    gx0 = bx0 + 48.0
    gx1 = bx0 + chart_w - 12.0
    gy_top = by0 + 26.0
    gy_bot = by0 + bh0 - 38.0
    y_max_val = 1.48

    def y_val(v: float) -> float:
        return gy_bot - (v / y_max_val) * (gy_bot - gy_top)

    for yv in [0.0, 0.50, 1.00, 1.40]:
        yy = y_val(yv)
        is_th = abs(yv - 1.0) < 1e-6
        c.line(
            gx0, yy, gx1, yy,
            stroke=SEMANTIC["red"]["fg"] if is_th else PALETTE["grid"],
            stroke_width=1.7 if is_th else 0.9,
            dash="6,3" if is_th else "",
        )
        c.text(
            gx0 - 7, yy, f"{yv:.1f}",
            size=9.0, fill=SEMANTIC["red"]["dark"] if is_th else PALETTE["ink_3"],
            weight=700 if is_th else 400, anchor="end", mono=True,
        )

    c.rect(gx0 + 10, y_val(1.0) - 23, 94, 18, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.0, rx=4)
    c.text(gx0 + 57, y_val(1.0) - 14, "β_{cif} = 1.0", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", math_sub_sup=True)

    frames = [
        {"t": "t0", "alpha": 0.10, "prev": 0.00, "peak": 0.10, "carry": 0.10, "fire": False, "z": ""},
        {"t": "t1", "alpha": 0.40, "prev": 0.10, "peak": 0.50, "carry": 0.50, "fire": False, "z": ""},
        {"t": "t2", "alpha": 0.70, "prev": 0.50, "peak": 1.20, "carry": 0.20, "fire": True,  "z": "z_1"},
        {"t": "t3", "alpha": 0.10, "prev": 0.20, "peak": 0.30, "carry": 0.30, "fire": False, "z": ""},
        {"t": "t4", "alpha": 0.50, "prev": 0.30, "peak": 0.80, "carry": 0.80, "fire": False, "z": ""},
        {"t": "t5", "alpha": 0.50, "prev": 0.80, "peak": 1.30, "carry": 0.30, "fire": True,  "z": "z_2"},
    ]
    n_f = len(frames)
    slot_w = (gx1 - gx0) / n_f

    for i, fr in enumerate(frames):
        xs_i = gx0 + i * slot_w
        xe_i = xs_i + slot_w
        xm_i = (xs_i + xe_i) / 2.0
        if i > 0:
            c.line(xs_i, gy_top, xs_i, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xm_i, gy_bot + 16, f"{fr['t']} ({fr['alpha']:.2f})", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    for i, fr in enumerate(frames):
        xs_i = gx0 + i * slot_w
        xe_i = xs_i + slot_w
        y_p = y_val(fr["prev"])
        y_pk = y_val(fr["peak"])

        if not fr["fire"]:
            poly = f"M {_fmt(xs_i)} {_fmt(gy_bot)} L {_fmt(xs_i)} {_fmt(y_p)} L {_fmt(xe_i)} {_fmt(y_pk)} L {_fmt(xe_i)} {_fmt(gy_bot)} Z"
            c.path(poly, fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.72, bounds=(xs_i, y_pk, xe_i, gy_bot))
            c.line(xs_i, y_p, xe_i, y_pk, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.4)
            c.circle(xe_i, y_pk, 3.8, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(xe_i - 4, y_pk - 11, f"{fr['peak']:.2f}", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end", mono=True)
        else:
            frac_hit = (1.00 - fr["prev"]) / fr["alpha"]
            x_hit = xs_i + frac_hit * slot_w
            y_1 = y_val(1.00)
            y_car = y_val(fr["carry"])

            poly_fill = f"M {_fmt(xs_i)} {_fmt(gy_bot)} L {_fmt(xs_i)} {_fmt(y_p)} L {_fmt(x_hit)} {_fmt(y_1)} L {_fmt(x_hit)} {_fmt(gy_bot)} Z"
            c.path(poly_fill, fill=SEMANTIC["green"]["soft"], stroke="none", opacity=0.75, bounds=(xs_i, y_1, x_hit, gy_bot))
            c.line(xs_i, y_p, x_hit, y_1, stroke=SEMANTIC["green"]["fg"], stroke_width=2.5)

            poly_ov = f"M {_fmt(x_hit)} {_fmt(y_1)} L {_fmt(xe_i)} {_fmt(y_pk)} L {_fmt(xe_i)} {_fmt(y_1)} Z"
            c.path(poly_ov, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, dash="3,2", opacity=0.85, bounds=(x_hit, y_pk, xe_i, y_1))
            c.circle(xe_i, y_pk, 3.8, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(xe_i - 3, y_pk - 11, f"{fr['peak']:.2f}", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

            c.line(x_hit, y_1, x_hit, gy_bot, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="3,2")
            poly_car = f"M {_fmt(x_hit)} {_fmt(gy_bot)} L {_fmt(xe_i)} {_fmt(y_car)} L {_fmt(xe_i)} {_fmt(gy_bot)} Z"
            c.path(poly_car, fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.78, bounds=(x_hit, y_car, xe_i, gy_bot))
            c.line(x_hit, gy_bot, xe_i, y_car, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2)
            c.circle(xe_i, y_car, 3.8, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(xe_i - 4, y_car - 10, f"剩{fr['carry']:.2f}", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end", mono=True)

            c.circle(x_hit, y_1, 4.4, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
            c.line(x_hit, y_1 - 5, x_hit, gy_top - 4, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_end="green")
            c.rect(x_hit - 24, gy_top - 23, 48, 17, fill=SEMANTIC["green"]["fg"], stroke="none", rx=4)
            c.text(x_hit, gy_top - 14.5, f"{fr['z']}", size=9.2, fill="#FFFFFF", weight=700, anchor="middle", math_sub_sup=True)

    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")

    # Right compact conservation formula card
    c.rect(side_x, by0 + 6, side_w, bh0 - 16, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(side_x + side_w / 2.0, by0 + 22, "守恒公式", size=10.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.line(side_x + 12, by0 + 34, side_x + side_w - 12, by0 + 34, stroke=PALETTE["line"], stroke_width=1.0)

    kpis = [
        ("劈分", "α_{t,1}=1−a, α_{t,2}结转", "indigo"),
        ("总权", "Σα_t = 2.30", "amber"),
        ("守恒 (误差0)", "2×1.0+0.30 = 2.30", "green"),
    ]
    ky = by0 + 44
    for k_t, k_v, k_col in kpis:
        kt = color_token(k_col)
        c.rect(side_x + 10, ky, side_w - 20, 48, fill=kt["tint"], stroke=kt["border"], stroke_width=1.1, rx=5)
        c.text(side_x + 16, ky + 15, k_t, size=9.2, fill=PALETTE["ink_2"], weight=600)
        c.text(side_x + 16, ky + 34, k_v, size=9.8, fill=kt["dark"], weight=700, mono=True, math_sub_sup=True)
        ky += 56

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

    title = "语音识别对齐几何演进：1D CTC 空白折叠 vs 2D RNN-T 棋盘 vs TDT 斜向跨帧跳步"
    subtitle = "直观对比三种流式对齐范式在时间轴 t 与文本轴 u 上的拓扑结构、合法转移方向与解码步数开销"
    footer = (
        "选型对比：CTC 并行极快但受限 U ≤ T；RNN-T 引入预测网络解除长度限制但步数达 T + U；"
        "TDT 增设时长头 d 斜向跨帧跳步，兼得精度与 2–5× 流式加速。"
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

    title = "流式 TTS 首包延迟与续播流水线"
    subtitle = "声波播放与后台续播重叠及首包耗时对比"
    footer = (
        "单块计算短于播放窗即零断音：Qwen3-TTS 97 ms (93+4) 播 320 ms，CosyVoice 2 为 150 ms (110+40)，较离线 NAR 快 7.1–10.9×。"
    )

    top_h = 258.0
    bot_h = 196.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(34.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + 22.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)
    y_cur = c.draw_legend(
        [
            ("LM", "indigo"),
            ("解码", "amber"),
            ("声波播放", "green"),
            ("后台续播", "teal"),
            ("离线等待", "red"),
        ],
        y_cur + 2,
        pad_x=pad_x,
    )

    # ---------------- Top Panel (a): Streaming Pipeline with Real Output Waveforms (0..600 ms) ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur + 2, avail_w, top_h,
        header="(a) 续播流水线 (0–600 ms)",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )
    lbl_w = 170.0
    px0 = tx + lbl_w + 10.0
    px1 = tx + tw - 16.0
    pw = px1 - px0
    t_max_a = 600.0

    def xa(ms: float) -> float:
        return px0 + (ms / t_max_a) * pw

    grid_y0 = ty + 14.0
    grid_y1 = ty + th - 26.0
    for tk in [0, 100, 200, 300, 400, 500, 600]:
        xx = xa(tk)
        c.line(xx, grid_y0, xx, grid_y1, stroke=PALETTE["grid"], stroke_width=1.0)
        if tk % 200 == 0:
            c.text(xx, grid_y1 + 14, f"{tk}" if tk < 600 else "600 ms", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Dual vertical TTFA reference lines (97 ms & 150 ms)
    for ref_ms, ref_col, ref_dx in [(97.0, "green", -16.0), (150.0, "amber", 18.0)]:
        rx_v = xa(ref_ms)
        rtok = color_token(ref_col)
        c.line(rx_v, grid_y0 - 6, rx_v, grid_y1, stroke=rtok["fg"], stroke_width=1.4, dash="4,2")
        c.rect(rx_v + ref_dx - 20, grid_y0 - 16, 40, 16, fill=rtok["soft"], stroke=rtok["fg"], stroke_width=0.9, rx=3)
        c.text(rx_v + ref_dx, grid_y0 - 8, f"{int(ref_ms)}", size=8.8, fill=rtok["dark"], weight=700, anchor="middle", mono=True)

    # Row 1: Qwen3-TTS-12Hz (97 ms = 93 + 4, 320 ms chunk playback)
    r1_y = ty + 20.0
    r1_h = 76.0
    c.rect(tx, r1_y, lbl_w, r1_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, r1_y + 24, "Qwen3-TTS-12Hz", size=10.6, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(tx + 10, r1_y + 50, "93 + 4 = 97 ms", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)

    c1_y = r1_y + 6
    c.rect(px0, c1_y, xa(93) - px0, 25, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=4)
    c.text((px0 + xa(93)) / 2.0, c1_y + 12.5, "93", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(xa(93), c1_y, max(xa(97) - xa(93), 5.0), 25, fill=SEMANTIC["amber"]["fg"], stroke="none", rx=1.5)
    c.text(xa(97) + 4, c1_y + 8, "+4", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start", mono=True)

    c.rect(xa(134), c1_y + 1, xa(224) - xa(134), 23, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(134) + xa(224)) / 2.0, c1_y + 12.5, "块2", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.rect(xa(234), c1_y + 1, xa(324) - xa(234), 23, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(234) + xa(324)) / 2.0, c1_y + 12.5, "块3", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    p1_y = r1_y + 39
    p1_h = 31.0
    c.rect(xa(97), p1_y, xa(417) - xa(97), p1_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=4)
    _draw_speech_wave(
        c, xa(101), p1_y + p1_h / 2.0, xa(413) - xa(101), 11.5,
        stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, cycles=18.0, samples=140,
        bursts=((0.14, 0.09, 0.95), (0.38, 0.11, 1.00), (0.66, 0.10, 0.90), (0.88, 0.08, 0.85)),
    )
    c.rect((xa(97) + xa(417)) / 2.0 - 40, p1_y + 6.5, 80, 18, fill="#FFFFFF", stroke=SEMANTIC["green"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text((xa(97) + xa(417)) / 2.0, p1_y + 15.5, "首包 320ms", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.rect(xa(417), p1_y, xa(600) - xa(417), p1_h, fill=PALETTE["panel"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=4)
    _draw_speech_wave(
        c, xa(420), p1_y + p1_h / 2.0, xa(596) - xa(420), 9.5,
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.25, cycles=11.0, samples=90,
        bursts=((0.24, 0.14, 0.90), (0.70, 0.16, 0.85)),
    )
    c.rect((xa(417) + xa(600)) / 2.0 - 26, p1_y + 6.5, 52, 18, fill="#FFFFFF", stroke=SEMANTIC["teal"]["border"], stroke_width=0.8, rx=3, opacity=0.90)
    c.text((xa(417) + xa(600)) / 2.0, p1_y + 15.5, "续播→", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    c.path(
        f"M {_fmt(xa(224))} {_fmt(c1_y + 24)} Q {_fmt(xa(320))} {_fmt(c1_y + 37)} {_fmt(xa(417))} {_fmt(p1_y - 1)}",
        fill="none", stroke=SEMANTIC["teal"]["fg"], stroke_width=1.2, dash="3,2", arrow_end="teal",
        bounds=(xa(224), c1_y + 24, xa(417), p1_y),
    )

    # Row 2: CosyVoice 2 (150 ms = 110 + 40, 200 ms chunk playback)
    r2_y = r1_y + r1_h + 14.0
    r2_h = 76.0
    c.rect(tx, r2_y, lbl_w, r2_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, rx=5)
    c.text(tx + 10, r2_y + 24, "CosyVoice 2", size=10.6, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(tx + 10, r2_y + 50, "110 + 40 = 150 ms", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)

    c2_y = r2_y + 6
    c.rect(px0, c2_y, xa(110) - px0, 25, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=4)
    c.text((px0 + xa(110)) / 2.0, c2_y + 12.5, "110", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(xa(110), c2_y, xa(150) - xa(110), 25, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=4)
    c.text((xa(110) + xa(150)) / 2.0, c2_y + 12.5, "40", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    c.rect(xa(160), c2_y + 1, xa(275) - xa(160), 23, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(160) + xa(275)) / 2.0, c2_y + 12.5, "块2", size=8.9, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.rect(xa(285), c2_y + 1, xa(400) - xa(285), 23, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2", rx=4)
    c.text((xa(285) + xa(400)) / 2.0, c2_y + 12.5, "块3", size=8.9, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    p2_y = r2_y + 39
    c.rect(xa(150), p2_y, xa(350) - xa(150), p1_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=4)
    _draw_speech_wave(
        c, xa(154), p2_y + p1_h / 2.0, xa(346) - xa(154), 11.2,
        stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, cycles=12.0, samples=110,
        bursts=((0.22, 0.14, 0.95), (0.68, 0.15, 1.00)),
    )
    c.rect((xa(150) + xa(350)) / 2.0 - 40, p2_y + 6.5, 80, 18, fill="#FFFFFF", stroke=SEMANTIC["green"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text((xa(150) + xa(350)) / 2.0, p2_y + 15.5, "首包 200ms", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.rect(xa(350), p2_y, xa(550) - xa(350), p1_h, fill=PALETTE["panel"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=4)
    _draw_speech_wave(
        c, xa(354), p2_y + p1_h / 2.0, xa(546) - xa(354), 9.5,
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.25, cycles=11.0, samples=90,
        bursts=((0.28, 0.15, 0.90), (0.74, 0.14, 0.85)),
    )
    c.rect((xa(350) + xa(550)) / 2.0 - 26, p2_y + 6.5, 52, 18, fill="#FFFFFF", stroke=SEMANTIC["teal"]["border"], stroke_width=0.8, rx=3, opacity=0.90)
    c.text((xa(350) + xa(550)) / 2.0, p2_y + 15.5, "续播→", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    c.path(
        f"M {_fmt(xa(275))} {_fmt(c2_y + 24)} Q {_fmt(xa(312))} {_fmt(c2_y + 37)} {_fmt(xa(350))} {_fmt(p2_y - 1)}",
        fill="none", stroke=SEMANTIC["teal"]["fg"], stroke_width=1.2, dash="3,2", arrow_end="teal",
        bounds=(xa(275), c2_y + 24, xa(350), p2_y),
    )

    c.line(px0, grid_y1, px1 + 4, grid_y1, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")

    # ---------------- Bottom Panel (b): Clean Linear TTFA Bars + Speedup Badges ----------------
    bot_y = y_cur + 2 + top_h + 16.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 首包耗时对比 (0–1,100 ms)",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )
    b_lbl_w = 170.0
    bx0 = bx + b_lbl_w + 10.0
    bx1 = bx + bw - 110.0
    b_plot_w = bx1 - bx0
    t_max_b = 1100.0

    def xb(ms: float) -> float:
        return bx0 + (ms / t_max_b) * b_plot_w

    bars = [
        ("Qwen3-TTS-12Hz", [(0, 93, "indigo"), (93, 97, "amber")], 97, "97 ms", "10.9×", "green"),
        ("FireRedTTS-2", [(0, 140, "teal")], 140, "140 ms", "7.6×", "teal"),
        ("CosyVoice 2", [(0, 110, "indigo"), (110, 150, "amber")], 150, "150 ms", "7.1×", "amber"),
        ("离线全句 NAR", [(0, 800, "red"), (800, 1060, "slate")], 1060, "1,060 ms", "1.0×", "red"),
    ]
    by_grid0 = by + 2
    by_grid1 = by + 130
    for tk in [0, 200, 400, 600, 800, 1000]:
        xx = xb(tk)
        c.line(xx, by_grid0, xx, by_grid1, stroke=PALETTE["grid"], stroke_width=1.0)
        if tk in (0, 200, 600, 1000):
            c.text(xx, by_grid1 + 14, f"{tk}" if tk < 1000 else "1000 ms", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.line(bx0, by_grid1, bx1 + 4, by_grid1, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")

    b_row_h = 24.0
    b_gap = 7.5
    for i, (name, segs, tot, v_lbl, badge_txt, col) in enumerate(bars):
        ry = by + 6 + i * (b_row_h + b_gap)
        tok = color_token(col)
        c.text(bx0 - 10, ry + b_row_h / 2.0, name, size=10.0, fill=PALETTE["ink"], weight=700, anchor="end")
        c.rect(bx0, ry + 3, b_plot_w, b_row_h - 6, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=3)
        for s0, s1, scol in segs:
            st = color_token(scol)
            sw = max(xb(s1) - xb(s0), 3.5)
            c.rect(xb(s0), ry + 3, sw, b_row_h - 6, fill=st["fg"], stroke="none", rx=2.5, opacity=0.88)
        if tot < 900:
            c.text(xb(tot) + 8, ry + b_row_h / 2.0, v_lbl, size=9.4, fill=tok["dark"], weight=700, anchor="start", mono=True)
        else:
            c.text(xb(400), ry + b_row_h / 2.0, v_lbl, size=9.4, fill="#FFFFFF", weight=700, anchor="middle", mono=True)
        svg_badge(c, bx + bw - 8, ry + b_row_h / 2.0, badge_txt, color=col, font_size=9.2, anchor="end", mono=True)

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

    title = "音频推理两大失真根因：<think> 长链声学注意力稀释 vs 平均池化时序盲区"
    subtitle = "左栏量化长思维链如何把音频注意力从 97.6% 稀释至 1.08% 并对照 ATT 保底；右栏揭示平均池化为何把“前笑后骂”抹成中性"
    footer = (
        "防失真原则：将推理链控制在短链甜点 L* ≈ 44 步并配 ATT 重锚定（保底 ≥45%），"
        "同时保留帧级时序与位置编码以避免平均池化抹平情绪转折。"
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
        header="(a) <think> 推理步数 s 稀释音频注意力与 ATT 保底",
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
    c.multiline_text((xs(0) + xs(60)) / 2.0, cy_bot - 26, ["短链锚定", "L*≈44"], size=8.8, line_height=1.28, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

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
        ("s = 500（长链）", 1.08, "", "98.9% 文本主导（被字面词“行啊，那你可真棒！”带偏）"),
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
            c.text(bx_s + 8, ry + 11, "1.1%", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700)

    c.text(lx + 4, bar_sec_y + 126, "反讽原声“行啊，那你可真棒！”（低沉叹气）：s=500 时看声仅 1.08%，误判为开心！", size=9.5, fill=SEMANTIC["red"]["dark"], weight=600)

    # ---------------- Right Panel (b): Mean Pooling Temporal Blindness ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, panel_h,
        header="(b) 平均池化时序盲区：交换律把“前笑后骂”抹成中性",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )
    c.text(rx + rw / 2.0, ry + 10, "x̄ = (1/T) Σ x[ℓ] 满足加法交换律：时间先后与情绪正负互相抵消", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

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

    title = "音画异频锁相（Scaled-RoPE）与 ITU-R BT.1359 非对称同步安全窗"
    subtitle = "上栏展示 24 fps 视频与 12.5 Hz 音频如何按真实秒级时间戳对齐相位；下栏给出严格线性 ITU-R BT.1359 音画同步安全尺"
    footer = (
        "符号约定：Δ_AV = t_video − t_audio，负值音频滞后宽容至 −125 ms，正值音频超前超 +45 ms 立刻穿帮"
        "（等价滞后量 τ_lag = −Δ_AV ∈ [−45, +125] ms）。"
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

    title = "五大开源全双工时序范式对比"
    subtitle = "0–1,000 ms 墙钟 · 双通道声波与 t=400 ms 插话退让"
    footer = (
        "冻结主干选 Freeze-Omni；极速双流选 Moshi/PersonaPlex；高抖动选 SyncLLM；端侧视听选 MiniCPM-o；连续流选 SALMONN-omni。"
    )

    wave_h = 64.0
    row_h = 56.0
    row_gap = 10.0
    board_top_pad = 34.0
    axis_h = 26.0
    n_rows = 5
    board_h = board_top_pad + wave_h + 12.0 + n_rows * row_h + (n_rows - 1) * row_gap + axis_h + 8.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(34.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + 22.0 + board_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)
    y_cur = c.draw_legend(
        [
            ("系统 S", "teal"),
            ("用户 U", "amber"),
            ("独白 T", "indigo"),
            ("同步槽", "green"),
            ("退让", "red"),
        ],
        y_cur + 2,
        pad_x=pad_x,
    )

    board_y = y_cur + 2
    c.rect(pad_x, board_y, avail_w, board_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.2, rx=7)

    lbl_w = 190.0
    px0 = pad_x + lbl_w + 14.0
    px1 = pad_x + avail_w - 18.0
    pw = px1 - px0

    def xt(ms: float) -> float:
        return px0 + (ms / 1000.0) * pw

    wave_y0 = board_y + board_top_pad
    tracks_y0 = wave_y0 + wave_h + 12.0
    tracks_y1 = tracks_y0 + n_rows * row_h + (n_rows - 1) * row_gap

    # Vertical grid every 100ms, label every 200ms for uncluttered readability
    for tk in range(0, 1001, 100):
        xx = xt(tk)
        c.line(xx, wave_y0 - 2, xx, tracks_y1 + 6, stroke=PALETTE["grid"], stroke_width=0.95)
        if tk % 200 == 0:
            lbl_tk = "1000 ms" if tk == 1000 else f"{tk}"
            c.text(xx - 6 if tk == 1000 else xx, tracks_y1 + 17, lbl_tk, size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # -------- Top Dual-Channel Physical Audio Reference Track (0..1000 ms) --------
    c.rect(pad_x + 10, wave_y0, lbl_w - 6, wave_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=5)
    c.text(pad_x + 18, wave_y0 + 20, "双通道声波", size=10.6, fill=PALETTE["ink"], weight=700)
    c.text(pad_x + 18, wave_y0 + 44, "上: S  下: U", size=9.0, fill=PALETTE["ink_3"], mono=True)

    c.rect(px0, wave_y0, pw, wave_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=4)
    sys_mid = wave_y0 + 17.5
    usr_mid = wave_y0 + 46.5
    c.line(px0, wave_y0 + wave_h / 2.0, px1, wave_y0 + wave_h / 2.0, stroke=PALETTE["line"], stroke_width=0.8, dash="3,2")

    sys_pts: list[tuple[float, float]] = []
    n_smp = 220
    for i in range(n_smp + 1):
        ms = 1000.0 * i / n_smp
        if ms <= 400.0:
            env = 0.72 + 0.22 * math.sin(2.0 * math.pi * ms / 140.0)
        elif ms <= 520.0:
            env = 0.72 * math.exp(-((ms - 400.0) / 38.0))
        elif ms <= 650.0:
            env = 0.03
        else:
            u2 = (ms - 650.0) / 350.0
            env = min(0.85, 0.9 * (1.0 - math.exp(-u2 * 5.0))) * (0.76 + 0.22 * math.sin(2.0 * math.pi * ms / 120.0))
        val = env * (0.68 * math.sin(2.0 * math.pi * 0.036 * ms) + 0.32 * math.sin(2.0 * math.pi * 0.079 * ms + 0.6))
        sys_pts.append((xt(ms), sys_mid - 11.5 * val))
    c.line(px0, sys_mid, px1, sys_mid, stroke=PALETTE["grid"], stroke_width=0.8)
    svg_polyline(c, sys_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.55)

    usr_pts: list[tuple[float, float]] = []
    for i in range(n_smp + 1):
        ms = 1000.0 * i / n_smp
        if ms < 395.0:
            env = 0.04
        elif ms <= 650.0:
            u_b = (ms - 395.0) / 255.0
            env = math.sin(math.pi * u_b) ** 0.55 * (0.85 + 0.15 * math.sin(2.0 * math.pi * u_b * 3.0))
        else:
            env = 0.04
        val = env * (0.58 * math.sin(2.0 * math.pi * 0.068 * ms) + 0.42 * math.sin(2.0 * math.pi * 0.125 * ms + 1.1))
        usr_pts.append((xt(ms), usr_mid - 12.5 * val))
    c.line(px0, usr_mid, px1, usr_mid, stroke=PALETTE["grid"], stroke_width=0.8)
    svg_polyline(c, usr_pts, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.55)

    c.text(px0 + 6, sys_mid - 8, "S 稳态", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(xt(525), usr_mid - 9, "U 插话", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # -------- Five Paradigm Lanes --------
    rows = [
        ("① Freeze-Omni", "双缓冲 · 370–953ms", "green"),
        ("② Moshi/PersonaPlex", "12.5Hz · 70/170ms", "teal"),
        ("③ SyncLLM", "200ms 固定槽", "slate"),
        ("④ MiniCPM-o 4.5", "1Hz 宏片 · <12GiB", "indigo"),
        ("⑤ SALMONN-omni", "免码本连续流", "amber"),
    ]
    for i, (rname, rsub, col) in enumerate(rows):
        ry = tracks_y0 + i * (row_h + row_gap)
        tok = color_token(col)
        c.rect(pad_x + 10, ry, lbl_w - 6, row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=5)
        c.text(pad_x + 18, ry + 19, rname, size=10.4, fill=tok["dark"], weight=700)
        c.text(pad_x + 18, ry + 39, rsub, size=9.0, fill=PALETTE["ink_2"], mono=True)
        c.rect(px0, ry + 2, pw, row_h - 4, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)

    bi_x = xt(400)
    c.line(bi_x, wave_y0 - 6, bi_x, tracks_y1 + 4, stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, dash="5,3")
    c.rect(bi_x - 62, board_y + 6, 124, 19, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, rx=4)
    c.text(bi_x, board_y + 15.5, "t=400ms 插话", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    def seg(row_i: int, lane: int, s0: float, s1: float, label: str, col: str, *, dash: bool = False, font_s: float = 8.8) -> None:
        ry = tracks_y0 + row_i * (row_h + row_gap)
        sy = ry + (5.5 if lane == 0 else 30.5)
        sh = 20.0
        x1, x2 = xt(s0), xt(s1)
        tok = color_token(col)
        c.rect(x1, sy, max(x2 - x1, 4.0), sh, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.15, rx=3.0, dash="3,2" if dash else "")
        if label:
            c.text((x1 + x2) / 2.0, sy + sh / 2.0, label, size=font_s, fill=tok["dark"], weight=700, anchor="middle")

    # Row 0: ① Freeze-Omni
    seg(0, 0, 0, 440, "读缓冲 S", "teal")
    seg(0, 0, 440, 620, "三态停", "red", dash=True)
    seg(0, 0, 620, 1000, "新写 S'", "green")
    seg(0, 1, 0, 400, "攒块", "slate", dash=True)
    seg(0, 1, 400, 620, "触发 U", "amber")
    seg(0, 1, 620, 1000, "", "slate", dash=True)
    r0_ly = tracks_y0 + 30.5
    for tk_m in range(100, 1000, 100):
        c.line(xt(tk_m), r0_ly + 1, xt(tk_m), r0_ly + 19, stroke=PALETTE["line_strong"], stroke_width=0.9)
    c.circle(xt(440), tracks_y0 + 15.5, 4.5, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.1)

    # Row 1: ② Moshi / PersonaPlex
    for k in range(5):
        seg(1, 0, k * 80, (k + 1) * 80 - 2, "T→S" if k == 0 else "", "teal", font_s=8.8)
    seg(1, 0, 400, 560, "退让", "red", dash=True)
    seg(1, 0, 560, 660, "听", "slate", dash=True)
    seg(1, 0, 660, 1000, "独白 + S'", "indigo")
    for k in range(12):
        s0_m = k * 80
        s1_m = min(1000.0, (k + 1) * 80 - 2)
        in_bi = 400 <= s0_m < 640
        seg(1, 1, s0_m, s1_m, "U" if s0_m == 480 else "", "amber" if in_bi else "slate", dash=not in_bi)

    # Row 2: ③ SyncLLM
    r2_y = tracks_y0 + 2 * (row_h + row_gap)
    for k in range(5):
        s0, s1 = k * 200, (k + 1) * 200 - 3
        if k < 2:
            seg(2, 0, s0, s1, f"槽{k+1} S", "green")
            seg(2, 1, s0, s1, "", "slate", dash=True)
        elif k == 2:
            seg(2, 0, s0, s1, "槽尾切", "red", dash=True)
            seg(2, 1, s0, s1, "入槽 U", "amber")
        else:
            seg(2, 0, s0, s1, f"槽{k+1} S'", "teal")
            seg(2, 1, s0, s1, "", "slate", dash=True)
        if k > 0:
            c.line(xt(s0), r2_y + 2, xt(s0), r2_y + row_h - 2, stroke=SEMANTIC["slate"]["fg"], stroke_width=1.4)

    # Row 3: ④ MiniCPM-o 4.5
    r3_y = tracks_y0 + 3 * (row_h + row_gap)
    seg(3, 0, 0, 440, "<SPEAK> S", "teal")
    seg(3, 0, 440, 640, "<LISTEN>", "red", dash=True)
    seg(3, 0, 640, 1000, "<SPEAK> S'", "indigo")
    seg(3, 1, 0, 400, "音画宏片", "slate", dash=True)
    seg(3, 1, 400, 640, "快路径 U", "amber")
    seg(3, 1, 640, 1000, "", "slate", dash=True)
    for vm in (60, 125, 290, 740, 860):
        c.rect(xt(vm) - 5, r3_y + 36, 10, 9, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=0.9, rx=1.5)
    c.circle(xt(440), r3_y + 15.5, 4.5, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(xt(640), r3_y + 15.5, 4.5, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.1)

    # Row 4: ⑤ SALMONN-omni
    r4_y = tracks_y0 + 4 * (row_h + row_gap)
    seg(4, 0, 0, 440, "连续 S", "teal")
    seg(4, 0, 440, 640, "", "green", dash=True)
    th_pts = [
        (xt(448 + 184 * i / 36.0), r4_y + 15.5 - 5.5 * math.sin(2.0 * math.pi * 3.5 * i / 36.0))
        for i in range(37)
    ]
    svg_polyline(c, th_pts, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6)
    c.rect(xt(540) - 30, r4_y + 8, 60, 15, fill="#FFFFFF", stroke="none", rx=2, opacity=0.86)
    c.text(xt(540), r4_y + 15.5, "thinking", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)
    seg(4, 0, 640, 1000, "平滑 S'", "amber")
    seg(4, 1, 0, 400, "连续隐向量", "slate", dash=True)
    seg(4, 1, 400, 640, "吸收 U", "amber")
    seg(4, 1, 640, 1000, "", "slate", dash=True)

    c.line(px0, tracks_y1 + 4, px1 + 6, tracks_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")

    c.draw_footer(footer, board_y + board_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch10_browser_aec_pitfalls.svg
#    Top: Browser AEC Echo Loop Curves + Bluetooth HFP 3.4kHz Brickwall Spectrum
#    Bottom: Multi-Turn O(K^2) Area vs Sliding-Window Capping + 3 Compact KPI Badges
# ---------------------------------------------------------------------------

def build_ch10_browser_aec_pitfalls() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "浏览器 AEC 回路、蓝牙窄带截断与滑窗削顶"
    subtitle = "回声自打断、3.4 kHz 截断与 40 轮滑窗削顶"
    footer = (
        "WebRTC 注入 AEC3 参考：E10-08 探针误打断 53.2%→0.0%（实录轨达 88.1%）；规避 HFP 3.4 kHz 截断，滑窗削顶省 35.6% 历史算力。"
    )

    top_h = 246.0
    bot_h = 252.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(34.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Real Acoustic AEC Loop (Left) + 0-8 kHz Spectrum (Right) ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) AEC 声波回路与 HFP 截断谱",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    left_w = 672.0
    hfp_x = tx + left_w + 16.0
    hfp_w = tw - left_w - 16.0

    # --- Top-Left Track 1 (Red): AudioWorklet direct -> Echo leaks back -> ERLE = 0 dB ---
    r_y = ty + 2.0
    r_h = 91.0
    c.rect(tx, r_y, left_w, r_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    c.text(tx + 10, r_y + 14, "✗ AudioWorklet · ERLE = 0 dB", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700)

    w_in_x, w_in_w, w_box_y, w_box_h = tx + 10, 128.0, r_y + 25, 56.0
    c.rect(w_in_x, w_box_y, w_in_w, w_box_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=4)
    _draw_speech_wave(
        c, w_in_x + 6, w_box_y + 24, w_in_w - 12, 16.0,
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.35, cycles=8.0, samples=80,
        bursts=((0.28, 0.18, 0.95), (0.72, 0.16, 0.85)),
    )
    c.text(w_in_x + w_in_w / 2.0, w_box_y + 46, "TTS", size=8.8, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)

    aw_x, aw_w = w_in_x + w_in_w + 22, 118.0
    c.line(w_in_x + w_in_w + 2, w_box_y + 22, aw_x - 3, w_box_y + 22, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, arrow_end="red")
    c.rect(aw_x, w_box_y, aw_w, 30, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=4)
    c.text(aw_x + aw_w / 2.0, w_box_y + 15, "直通外放", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    aec_x, aec_w = aw_x + 12, 94.0
    c.rect(aec_x, w_box_y + 36, aec_w, 20, fill=PALETTE["panel"], stroke=PALETTE["muted"], stroke_width=1.0, dash="3,2", rx=3)
    c.text(aec_x + aec_w / 2.0, w_box_y + 46, "AEC 无参考", size=8.8, fill=PALETTE["muted"], weight=600, anchor="middle")

    out_x, out_w = tx + left_w - 236.0, 226.0
    c.path(
        f"M {_fmt(aw_x + aw_w)} {_fmt(w_box_y + 15)} C {_fmt(aw_x + aw_w + 48)} {_fmt(w_box_y + 4)} "
        f"{_fmt(out_x - 42)} {_fmt(w_box_y + 4)} {_fmt(out_x - 4)} {_fmt(w_box_y + 22)}",
        fill="none", stroke=SEMANTIC["red"]["fg"], stroke_width=1.9, dash="4,2", arrow_end="red",
        bounds=(aw_x + aw_w, w_box_y + 4, out_x, w_box_y + 24),
    )
    c.text((aw_x + aw_w + out_x) / 2.0, w_box_y + 34, "回声漏入", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    c.rect(out_x, w_box_y, out_w, w_box_h, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=4)
    _draw_speech_wave(
        c, out_x + 8, w_box_y + 23, out_w - 16, 17.5,
        stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, cycles=13.0, samples=110,
        bursts=((0.20, 0.12, 1.0), (0.52, 0.14, 0.95), (0.82, 0.11, 0.90)),
    )
    c.text(out_x + out_w / 2.0, w_box_y + 46, "E10-08 自打断 53.2% (实录 88.1%)", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # --- Top-Left Track 2 (Green): WebRTC native track -> AEC3 subtraction -> ERLE = 22 dB ---
    g_y = r_y + r_h + 10.0
    g_h = 91.0
    c.rect(tx, g_y, left_w, g_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=6)
    c.text(tx + 10, g_y + 14, "✓ WebRTC 音轨 · ERLE = 22 dB", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700)

    g_box_y = g_y + 25
    c.rect(w_in_x, g_box_y, w_in_w, w_box_h, fill=PALETTE["surface"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.0, rx=4)
    _draw_speech_wave(
        c, w_in_x + 6, g_box_y + 24, w_in_w - 12, 16.0,
        stroke=SEMANTIC["teal"]["fg"], stroke_width=1.35, cycles=8.0, samples=80,
        bursts=((0.28, 0.18, 0.95), (0.72, 0.16, 0.85)),
    )
    c.text(w_in_x + w_in_w / 2.0, g_box_y + 46, "WebRTC", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=600, anchor="middle", mono=True)

    c.line(w_in_x + w_in_w + 2, g_box_y + 22, aw_x - 3, g_box_y + 22, stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, arrow_end="green")
    c.rect(aw_x, g_box_y, aw_w, 28, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=4)
    c.text(aw_x + aw_w / 2.0, g_box_y + 14, "<audio>", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    sub_cx = (aw_x + aw_w + out_x) / 2.0 + 4.0
    sub_cy = g_box_y + 26.0
    c.circle(sub_cx, sub_cy, 12.5, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.5)
    c.text(sub_cx, sub_cy, "−", size=14.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.path(
        f"M {_fmt(aw_x + aw_w)} {_fmt(g_box_y + 12)} Q {_fmt(sub_cx - 8)} {_fmt(g_box_y + 4)} {_fmt(sub_cx - 6)} {_fmt(sub_cy - 12)}",
        fill="none", stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, arrow_end="amber",
        bounds=(aw_x + aw_w, g_box_y + 4, sub_cx, sub_cy),
    )
    c.path(
        f"M {_fmt(aw_x + aw_w * 0.55)} {_fmt(g_box_y + 28)} Q {_fmt(aw_x + aw_w * 0.55)} {_fmt(g_box_y + 52)} {_fmt(sub_cx - 10)} {_fmt(sub_cy + 10)}",
        fill="none", stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, dash="3,2", arrow_end="green",
        bounds=(aw_x + aw_w * 0.5, g_box_y + 28, sub_cx, g_box_y + 52),
    )
    c.text(aw_x + aw_w * 0.42, g_box_y + 48, "参考", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.line(sub_cx + 13, sub_cy, out_x - 3, sub_cy, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, arrow_end="green")

    c.rect(out_x, g_box_y, out_w, w_box_h, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=4)
    flat_pts = [
        (out_x + 8 + (out_w - 16) * i / 80.0, g_box_y + 23 - 1.8 * math.sin(2.0 * math.pi * 11.0 * i / 80.0))
        for i in range(81)
    ]
    c.line(out_x + 8, g_box_y + 23, out_x + out_w - 8, g_box_y + 23, stroke=PALETTE["grid"], stroke_width=0.9)
    svg_polyline(c, flat_pts, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6)
    c.text(out_x + out_w / 2.0, g_box_y + 46, "零残差 · 0.0%", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # --- Top-Right: Real 0–8 kHz Speech Fricative Spectrum Envelope + 3.4 kHz HFP Brickwall ---
    c.rect(hfp_x, r_y, hfp_w, r_h + g_h + 10.0, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=6)
    c.text(hfp_x + hfp_w / 2.0, r_y + 16, "HFP 8 kHz 截断", size=10.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    sx0 = hfp_x + 34.0
    sx1 = hfp_x + hfp_w - 14.0
    sy_top = r_y + 34.0
    sy_bot = r_y + 148.0

    def xf(khz: float) -> float:
        return sx0 + (khz / 8.0) * (sx1 - sx0)

    def ye(val: float) -> float:
        return sy_bot - val * (sy_bot - sy_top)

    c.rect(sx0, sy_top, sx1 - sx0, sy_bot - sy_top, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=3)
    for fk in [0, 3.4, 8]:
        xx = xf(fk)
        is_cut = abs(fk - 3.4) < 1e-6
        c.line(xx, sy_top, xx, sy_bot, stroke=SEMANTIC["red"]["border"] if is_cut else PALETTE["grid"], stroke_width=1.0)
        lbl_f = "3.4k" if is_cut else ("8kHz" if fk == 8 else "0")
        c.text(xx, sy_bot + 12, lbl_f, size=8.8, fill=SEMANTIC["red"]["dark"] if is_cut else PALETTE["ink_3"], weight=700 if is_cut else 400, anchor="middle", mono=True)
    c.text(sx0 - 6, sy_top + 6, "dB", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)

    def spec_env(f: float) -> float:
        v1 = 0.86 * math.exp(-0.5 * ((f - 0.85) / 0.52) ** 2)
        v2 = 0.56 * math.exp(-0.5 * ((f - 2.15) / 0.65) ** 2)
        fric = 0.68 * math.exp(-0.5 * ((f - 5.60) / 1.05) ** 2)
        floor = 0.10 * math.exp(-0.18 * f)
        return min(0.95, max(0.04, v1 + v2 + fric + floor))

    pass_pts = [(xf(0.0), sy_bot)] + [(xf(3.4 * i / 40.0), ye(spec_env(3.4 * i / 40.0))) for i in range(41)] + [(xf(3.4), sy_bot)]
    d_pass = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in pass_pts) + " Z"
    c.path(d_pass, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6, opacity=0.88, bounds=(sx0, sy_top, xf(3.4), sy_bot))

    cut_pts = [(xf(3.4), sy_bot)] + [(xf(3.4 + 4.6 * i / 50.0), ye(spec_env(3.4 + 4.6 * i / 50.0))) for i in range(51)] + [(xf(8.0), sy_bot)]
    d_cut = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in cut_pts) + " Z"
    c.path(d_cut, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, dash="3,2", opacity=0.90, bounds=(xf(3.4), sy_top, sx1, sy_bot))

    wall_pts = [(xf(0.0), ye(0.92)), (xf(3.25), ye(0.92)), (xf(3.40), ye(0.70)), (xf(3.55), ye(0.03)), (xf(8.0), ye(0.03))]
    svg_polyline(c, wall_pts, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1, dash="5,3")

    c.text(xf(1.45), sy_bot - 14, "保留", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(xf(5.75), sy_top + 16, "/s/ /f/ 擦音", size=8.9, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(xf(5.75), sy_bot - 14, "截断", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(hfp_x + hfp_w / 2.0, sy_bot + 30, "fifteen/sixteen 混淆", size=8.8, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)

    # ---------------- Bottom Panel (b): O(K^2) Area vs Sliding-Window Capping + 3 KPI Badges ----------------
    bot_y = y_cur + top_h + 16.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 40 轮 O(K²) vs 滑窗 O(K)",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    chart_w = bw * 0.72
    stat_x = bx + chart_w + 16.0
    stat_w = bw - chart_w - 16.0

    gx0 = bx + 52.0
    gx1 = bx + chart_w - 10.0
    gy_top = by + 16.0
    gy_bot = by + bh - 26.0
    k_max = 40
    tok_max = 45000.0

    def xk(k: float) -> float:
        return gx0 + (k / k_max) * (gx1 - gx0)

    def ytok(val: float) -> float:
        return gy_bot - (val / tok_max) * (gy_bot - gy_top)

    for tv in [0, 25000, 40000]:
        yy = ytok(tv)
        is_trig = tv == 25000
        c.line(
            gx0, yy, gx1, yy,
            stroke=SEMANTIC["amber"]["fg"] if is_trig else PALETTE["grid"],
            stroke_width=1.4 if is_trig else 0.9,
            dash="5,3" if is_trig else "",
        )
        c.text(gx0 - 6, yy, f"{tv // 1000}k", size=8.8, fill=SEMANTIC["amber"]["dark"] if is_trig else PALETTE["ink_3"], weight=700 if is_trig else 400, anchor="end", mono=True)
    for kv in [0, 10, 24, 40]:
        xx = xk(kv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        lbl_k = "40轮" if kv == 40 else f"{kv}"
        c.text(xx, gy_bot + 13, lbl_k, size=8.8, fill=SEMANTIC["amber"]["dark"] if kv == 24 else PALETTE["ink_3"], weight=700 if kv == 24 else 400, anchor="middle", mono=True)

    p0_prompt = 1000.0
    delta_hist = 1050.0
    w_trig = 25000.0
    keep_hist = 7000.0

    uncomp_vals: list[float] = []
    comp_vals: list[float] = []
    cur_comp = 0.0
    for k in range(1, k_max + 1):
        uncomp_vals.append((k - 1) * delta_hist)
        if p0_prompt + cur_comp > w_trig:
            cur_comp = keep_hist
        comp_vals.append(cur_comp)
        cur_comp += delta_hist

    sum_uncomp = int(round(sum(uncomp_vals)))
    sum_comp = int(round(sum(comp_vals)))
    assert sum_uncomp == 819000, f"Unexpected sum_uncomp={sum_uncomp}"
    assert sum_comp == 527450, f"Unexpected sum_comp={sum_comp}"

    def stair_pts(vals: list[float]) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(xk(0), gy_bot)]
        for i, v in enumerate(vals):
            pts.append((xk(i), ytok(v)))
            pts.append((xk(i + 1), ytok(v)))
        pts.append((xk(len(vals)), gy_bot))
        return pts

    d_un = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in stair_pts(uncomp_vals)) + " Z"
    c.path(d_un, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, opacity=0.86, bounds=(gx0, gy_top, gx1, gy_bot))

    d_co = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in stair_pts(comp_vals)) + " Z"
    c.path(d_co, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, opacity=0.92, bounds=(gx0, gy_top, gx1, gy_bot))

    quad_pts = [(xk(k), ytok(42000.0 * (k / k_max) ** 2)) for k in range(0, k_max + 1)]
    svg_polyline(c, quad_pts, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.6, dash="4,2", opacity=0.78)
    c.text(xk(38.5), ytok(41500), "O(K²)", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end", mono=True)

    c.line(gx0, ytok(w_trig), gx1, ytok(w_trig), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, dash="5,3")
    c.text(gx0 + 8, ytok(w_trig) - 9, "W_{trig}=25k (k=24)", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, math_sub_sup=True)

    shave_cx, shave_cy = xk(33.5), ytok(28500)
    c.rect(shave_cx - 42, shave_cy - 12, 84, 24, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4, opacity=0.94)
    c.text(shave_cx, shave_cy, "省 35.6%", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(xk(32.0), ytok(8200), "滑窗 O(K)", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")

    # Right side: 3 compact KPI badge cards
    kpis = [
        ("无压缩 O(K²)", f"{sum_uncomp:,} tok", "3.52×", "red"),
        ("滑窗 O(K)", f"{sum_comp:,} tok", "−35.6%", "teal"),
        ("全口径账单", "$0.0930/min", "−31.98%", "green"),
    ]
    ky = by + 10.0
    card_kpi_h = 54.0
    for k_lbl, k_val, k_sub, col in kpis:
        tok = color_token(col)
        c.rect(stat_x, ky, stat_w, card_kpi_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.2, rx=6)
        c.rect(stat_x, ky, 4.5, card_kpi_h, fill=tok["fg"], stroke="none", rx=2)
        c.text(stat_x + 14, ky + 14, k_lbl, size=9.2, fill=PALETTE["ink_2"], weight=600)
        c.text(stat_x + 14, ky + 34, k_val, size=12.4, fill=tok["dark"], weight=700, mono=True)
        svg_badge(c, stat_x + stat_w - 8, ky + 34, k_sub, color=col, font_size=9.0, anchor="end", mono=True)
        ky += card_kpi_h + 10.0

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
