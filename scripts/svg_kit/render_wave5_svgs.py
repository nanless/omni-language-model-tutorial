#!/usr/bin/env python3
"""Render the 6 Wave 5 high-intuition instructional SVGs into figures/svg/.

All 6 SVGs enforce:
- Warm-paper editorial palette (PALETTE & SEMANTIC from layouts.py)
- Global minimum font size >= 10.5 px (high legibility on A4 PDF & mobile)
- Concise copy (<= 650 visible characters per SVG)
- Zero border overflow, zero text overlap, zero banned colloquialisms, zero raw '_{'

Wave 5 figures:
  1. svg_ch01_dpi_prosody_funnel.svg       (Ch01 §1.4.3 Data Processing Inequality funnel)
  2. svg_ch03_checkerboard_istft.svg       (Ch03 §3.5.1 Transposed-conv checkerboard vs Vocos iSTFT)
  3. svg_ch04_aam_softmax_hypersphere.svg  (Ch04 §4.4.1 Softmax vs AAM-Softmax angular margin & scale s)
  4. svg_ch12_replay_ode_knee.svg          (Ch12 §12.1  Text replay ODE Pareto knee + 5 anti-forgetting defenses)
  5. svg_ch19_asd_viseme_fusion.svg        (Ch19 §19.3  3-speaker ASD Bayesian fusion + /p,b,m/ viseme collapse)
  6. svg_ch23_smoothquant_migration.svg    (AppC §23.6.2 SmoothQuant outlier migration via S^-1 / S)

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/render_wave5_svgs.py
"""
from __future__ import annotations

import math
from pathlib import Path
import re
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
    svg_badge,
    svg_polyline,
    validate_svg_xml,
    wrap_text,
)

OUT_DIR = ROOT / "figures" / "svg"

BANNED_TERMS: tuple[str, ...] = (
    "踩坑",
    "喂给",
    "硬核",
    "兜底",
    "鲁棒",
    "词元",
    "批大小",
    "倒置缩放",
)


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-3:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _arc_path(cx: float, cy: float, r: float, deg_start: float, deg_end: float, *, sweep: int = 0) -> str:
    """SVG circular arc path in standard math angle (deg CCW from +x, y upward)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    x0 = cx + r * math.cos(a0)
    y0 = cy - r * math.sin(a0)
    x1 = cx + r * math.cos(a1)
    y1 = cy - r * math.sin(a1)
    large_arc = 1 if abs(deg_end - deg_start) > 180.0 else 0
    return f"M {_fmt(x0)} {_fmt(y0)} A {_fmt(r)} {_fmt(r)} 0 {large_arc} {sweep} {_fmt(x1)} {_fmt(y1)}"


def _sector_path(cx: float, cy: float, r: float, deg_start: float, deg_end: float) -> str:
    """Closed pie wedge from deg_start to deg_end (CCW, standard math angle)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    x0 = cx + r * math.cos(a0)
    y0 = cy - r * math.sin(a0)
    x1 = cx + r * math.cos(a1)
    y1 = cy - r * math.sin(a1)
    large_arc = 1 if abs(deg_end - deg_start) > 180.0 else 0
    return (
        f"M {_fmt(cx)} {_fmt(cy)} L {_fmt(x0)} {_fmt(y0)} "
        f"A {_fmt(r)} {_fmt(r)} 0 {large_arc} 0 {_fmt(x1)} {_fmt(y1)} Z"
    )


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_ch01_dpi_prosody_funnel.svg
#    Ch01 §1.4.3 Data Processing Inequality: Y -> X -> W_hat funnel
# ---------------------------------------------------------------------------

def build_ch01_dpi_prosody_funnel() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "数据处理不等式三阶段漏斗：为何 0% 词错率仍会蒸发 81% 意图信息"
    subtitle = "马尔可夫链 Y → X → Ŵ 中，ASR 纯文本窄缝截断语调、重音与叹息，导致互信息单调下降 I(Y; Ŵ) ≤ I(Y; X)"
    footer = "经过纯文本窄缝丢失的语调与情绪无法被下游模型凭空恢复，端到端直读声学表征 X 才能保住完整意图。"

    top_h = 310.0
    bot_h = 148.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): 3-Stage Information Funnel ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 传话链 Y → X → Ŵ 信息漏斗（反讽率 p = 0.25，即使 ASR 词错率 = 0%）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=12.0,
    )

    # Stage 1 Box: True Intent Y
    s1_x, s1_y, s1_w, s1_h = tx + 10.0, ty + 18.0, 232.0, 186.0
    c.rect(s1_x, s1_y, s1_w, s1_h, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.6, rx=8)
    c.rect(s1_x + 1, s1_y + 1, s1_w - 2, 30, fill=SEMANTIC["indigo"]["soft"], stroke="none", rx=7)
    c.text(s1_x + s1_w / 2.0, s1_y + 16, "① 真实意图 Y", size=11.5, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(s1_x + s1_w / 2.0, s1_y + 52, "H(Y) = 1.00 bit", size=12.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(s1_x + 16, s1_y + 72, s1_w - 32, 42, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=5)
    c.text(s1_x + s1_w / 2.0, s1_y + 93, "Y = 1：真心夸奖", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(s1_x + 16, s1_y + 124, s1_w - 32, 42, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=5)
    c.text(s1_x + s1_w / 2.0, s1_y + 145, "Y = 0：反讽吐槽", size=11.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Arrow 1 -> 2
    c.line(s1_x + s1_w + 4, s1_y + s1_h / 2.0, s1_x + s1_w + 46, s1_y + s1_h / 2.0, stroke=PALETTE["ink_2"], stroke_width=2.2, arrow_end="ink")
    c.text(s1_x + s1_w + 25, s1_y + s1_h / 2.0 - 16, "发声", size=10.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")

    # Stage 2 Box: Full Acoustic Waveform X (wide dual-channel)
    s2_x, s2_y, s2_w, s2_h = s1_x + s1_w + 52.0, ty + 18.0, 290.0, 186.0
    c.rect(s2_x, s2_y, s2_w, s2_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.7, rx=8)
    c.rect(s2_x + 1, s2_y + 1, s2_w - 2, 30, fill=SEMANTIC["teal"]["soft"], stroke="none", rx=7)
    c.text(s2_x + s2_w / 2.0, s2_y + 16, "② 完整声波 X = (W, S)", size=11.5, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # Upper track inside X: Semantic words W
    c.rect(s2_x + 14, s2_y + 44, s2_w - 28, 52, fill=PALETTE["surface"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    c.text(s2_x + 24, s2_y + 62, "词义流 W：“你可真棒”", size=11.0, fill=PALETTE["ink"], weight=700)
    c.text(s2_x + 24, s2_y + 82, "字面语义完整编码", size=10.5, fill=PALETTE["ink_3"])

    # Lower track inside X: Prosody S (pitch/sigh/irony)
    c.rect(s2_x + 14, s2_y + 106, s2_w - 28, 66, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, rx=5)
    c.text(s2_x + 24, s2_y + 124, "韵律流 S：拖腔 / 叹气 / 降调", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    # Mini prosody pitch contour
    wx = [s2_x + 26 + i * 16.0 for i in range(15)]
    wy = [s2_y + 150 - 9.0 * math.sin(i * 0.65) + 0.5 * i for i in range(15)]
    svg_polyline(c, list(zip(wx, wy)), stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0)

    # Funnel trapezoid between Stage 2 (wide) and Stage 3 (narrow text slit)
    f_x0 = s2_x + s2_w + 4.0
    f_x1 = f_x0 + 132.0
    f_top_y = s2_y + 38.0
    f_bot_y = s2_y + 174.0
    slit_top = s2_y + 48.0
    slit_bot = s2_y + 98.0
    funnel_d = (
        f"M {_fmt(f_x0)} {_fmt(f_top_y)} L {_fmt(f_x1)} {_fmt(slit_top)} "
        f"L {_fmt(f_x1)} {_fmt(slit_bot)} L {_fmt(f_x0)} {_fmt(f_bot_y)} Z"
    )
    c.path(funnel_d, fill=SEMANTIC["slate"]["soft"], stroke=PALETTE["line_strong"], stroke_width=1.4, bounds=(f_x0, f_top_y, f_x1, f_bot_y))
    c.text((f_x0 + f_x1) / 2.0, slit_top + 25.0, "ASR 窄缝", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle")

    # Spillover red dashed arrow from lower prosody channel out of funnel!
    sp_x0 = f_x0 + 44.0
    sp_y0 = s2_y + 148.0
    sp_y1 = s2_y + 226.0
    c.path(
        f"M {_fmt(sp_x0)} {_fmt(sp_y0)} Q {_fmt(sp_x0 + 20)} {_fmt(sp_y0 + 52)} {_fmt(sp_x0 + 96)} {_fmt(sp_y1)}",
        fill="none", stroke=SEMANTIC["red"]["fg"], stroke_width=2.4, dash="6,3", arrow_end="red",
        bounds=(sp_x0, sp_y0, sp_x0 + 96, sp_y1),
    )
    c.rect(f_x0 + 144, sp_y1 - 24, 344, 46, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, rx=6)
    c.text(f_x0 + 316, sp_y1 - 8, "韵律 / 反讽 / 情绪永久溢出丢弃", size=11.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(f_x0 + 316, sp_y1 + 11, "损失 0.811 bit（占总意图信息 81.1%）", size=10.5, fill=SEMANTIC["red"]["dark"], anchor="middle", mono=True)

    # Stage 3 Box: Narrow Text Transcript W_hat
    s3_x, s3_y, s3_w, s3_h = f_x1 + 10.0, ty + 24.0, 326.0, 146.0
    c.rect(s3_x, s3_y, s3_w, s3_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, rx=8)
    c.rect(s3_x + 1, s3_y + 1, s3_w - 2, 30, fill=SEMANTIC["red"]["soft"], stroke="none", rx=7)
    c.text(s3_x + s3_w / 2.0, s3_y + 16, "③ 纯文本转写 Ŵ（0% WER）", size=11.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.rect(s3_x + 18, s3_y + 44, s3_w - 36, 36, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5)
    c.text(s3_x + s3_w / 2.0, s3_y + 62, "仅剩文字：“你可真棒”", size=11.2, fill=PALETTE["ink"], weight=700, anchor="middle")
    c.text(s3_x + s3_w / 2.0, s3_y + 102, "I(Y; Ŵ) = 0.189 bit ≤ I(Y; X) = 1.00 bit", size=10.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(s3_x + s3_w / 2.0, s3_y + 126, "意图识别准确率物理封顶 75%", size=10.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Summary equation badge under Stage 1–2
    c.rect(s1_x, ty + 216, 560, 44, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.2, rx=6)
    c.text(s1_x + 280, ty + 238, "端到端直读 X：完整保留词义 + 韵律 → I(Y; X) = 1.00 bit（100% 判准）", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # ---------------- Bottom Panel (b): Strict Linear Mutual Information Bar ----------------
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 严格线性互信息对照（总意图熵 H(Y) = 1.00 bit，反讽率 p = 0.25）",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    bar_l = bx + 260.0
    bar_r = bx + bw - 36.0
    bar_w = bar_r - bar_l
    rows = [
        ("完整声波 X（端到端全模态）", 1.000, "1.000 bit · 保留 100% · 准确率上限 100%", "teal"),
        ("0% WER 纯文本 Ŵ（级联窄缝）", 0.1887, "0.189 bit · 仅留 18.9% · 准确率封顶 75%", "red"),
    ]
    for idx, (lbl, val, note_txt, col) in enumerate(rows):
        ry = by + 12.0 + idx * 46.0
        tok = color_token(col)
        c.text(bar_l - 12, ry + 15, lbl, size=11.0, fill=tok["dark"], weight=700, anchor="end")
        c.rect(bar_l, ry, bar_w, 30, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
        fw = max(10.0, val * bar_w)
        c.rect(bar_l, ry, fw, 30, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.5, rx=5)
        if val > 0.55:
            c.text(bar_l + fw - 12, ry + 15, note_txt, size=10.6, fill=tok["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(bar_l + fw + 12, ry + 15, note_txt, size=10.6, fill=tok["dark"], weight=700, anchor="start", mono=True)

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch03_checkerboard_istft.svg
#    Ch03 §3.5.1 Transposed-conv stamp overlap checkerboard vs Vocos iSTFT
# ---------------------------------------------------------------------------

def build_ch03_checkerboard_istft() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 576.0
    right_w = avail_w - left_w - col_gap

    title = "声码器棋盘伪影“印章叠盖”机理 vs Vocos 频域 iSTFT 绕行"
    subtitle = "左：转置卷积 K=5, S=2 锯齿叠盖 vs K=4, S=2 齐平；右：Vocos 跳过时域上采样直出复谱"
    footer = "转置卷积需满足 S 整除 K 以抹平叠盖周期，Vocos 与 HiFTNet 则直接预测复谱再做 iSTFT，从源头绕开棋盘伪影。"

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel (a): Transposed Conv Stamp Overlap ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 转置卷积印章叠盖（步幅 S = 2 · 追踪内部输出点 n = 4..8）",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    def draw_stamp_block(
        y_top: float,
        k_size: int,
        heading: str,
        badge_txt: str,
        col: str,
    ) -> None:
        tok = color_token(col)
        blk_h = 196.0
        c.rect(lx, y_top, lw, blk_h, fill=PALETTE["panel"], stroke=tok["border"], stroke_width=1.2, rx=6)
        c.text(lx + 12, y_top + 18, heading, size=11.0, fill=tok["dark"], weight=700)
        svg_badge(c, lx + lw - 10, y_top + 18, badge_txt, color=col, font_size=10.5, anchor="end")

        # Grid for n = 0..11 (12 output sample slots)
        n_slots = 12
        gx0 = lx + 64.0
        slot_w = (lw - 82.0) / n_slots
        # Highlight interior n = 4..8
        c.rect(gx0 + 4 * slot_w, y_top + 32, 5 * slot_w, 152, fill=tok["tint"], stroke=tok["border"], stroke_width=1.0, dash="4,3", rx=4)

        # Draw 5 input frames t = 0..4 stamps
        counts = [0] * n_slots
        for t in range(5):
            sy = y_top + 38.0 + t * 18.0
            c.text(gx0 - 8, sy + 7, f"t={t}", size=10.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
            s_start = t * 2
            s_end = min(n_slots, s_start + k_size)
            for n_i in range(s_start, s_end):
                counts[n_i] += 1
            c.rect(gx0 + s_start * slot_w + 1, sy, (s_end - s_start) * slot_w - 2, 13, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.1, rx=3)

        # Bottom count bars m[n]
        base_y = y_top + 174.0
        c.text(gx0 - 8, base_y - 16, "重数 m", size=10.5, fill=tok["dark"], weight=700, anchor="end")
        for n_i in range(n_slots):
            cx_i = gx0 + (n_i + 0.5) * slot_w
            cnt = counts[n_i]
            bh_i = cnt * 11.5
            is_inner = 4 <= n_i <= 8
            bar_col = tok["fg"] if is_inner else PALETTE["line_strong"]
            c.rect(gx0 + n_i * slot_w + 5, base_y - bh_i, slot_w - 10, bh_i, fill=bar_col, stroke="none", rx=2, opacity=0.88 if is_inner else 0.45)
            c.text(cx_i, base_y + 11, str(cnt), size=10.5, fill=tok["dark"] if is_inner else PALETTE["ink_3"], weight=700 if is_inner else 400, anchor="middle", mono=True)

    draw_stamp_block(ly + 6, 5, "① K=5, S=2（不整除）→ 3,2,3,2,3", "锯齿 · 棋盘嗡声", "red")
    draw_stamp_block(ly + 218, 4, "② K=4, S=2（S|K）→ 2,2,2,2,2", "齐平 · 零棋盘", "green")

    # ---------------- Right Panel (b): Vocos / HiFTNet Frequency-Domain iSTFT ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) Vocos / HiFTNet 绕道：低帧率预测复谱 + iSTFT",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    # Top flow card: Low-rate Backbone (zero transposed conv)
    b1_y = ry + 10.0
    c.rect(rx, b1_y, rw, 72.0, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.5, rx=7)
    c.text(rx + rw / 2.0, b1_y + 24, "① ConvNeXt / Transformer 骨干（全程低帧率）", size=11.5, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(rx + rw / 2.0, b1_y + 50, "零时域转置卷积上采样 → 从根源绕开印章重叠不均", size=10.8, fill=PALETTE["ink_2"], anchor="middle")

    # Split arrows to dual spectral heads
    mid_x = rx + rw / 2.0
    c.line(mid_x - 80, b1_y + 72, mid_x - 110, b1_y + 104, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")
    c.line(mid_x + 80, b1_y + 72, mid_x + 110, b1_y + 104, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")

    # Dual head cards: Log-Magnitude + Unit-Circle Phase (cos, sin)
    h_y = b1_y + 108.0
    h_w = (rw - 16.0) / 2.0
    h_h = 136.0
    c.rect(rx, h_y, h_w, h_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, rx=7)
    c.text(rx + h_w / 2.0, h_y + 24, "②-A 对数幅度头 â", size=11.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(rx + h_w / 2.0, h_y + 52, "exp(â[k, l])", size=11.2, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    # Mini smooth spectrum curve
    sx = [rx + 24 + i * 16.0 for i in range(12)]
    sy = [h_y + 114 - 36.0 * math.exp(-((i - 3) / 2.2) ** 2) - 22.0 * math.exp(-((i - 8) / 2.0) ** 2) for i in range(12)]
    svg_polyline(c, list(zip(sx, sy)), stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2)

    rx2 = rx + h_w + 16.0
    c.rect(rx2, h_y, h_w, h_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, rx=7)
    c.text(rx2 + h_w / 2.0, h_y + 24, "②-B 单位圆相位 (cos, sin)", size=11.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    # Mini unit circle avoiding +-pi wrap jump
    ucx, ucy, ur = rx2 + h_w / 2.0, h_y + 84.0, 34.0
    c.circle(ucx, ucy, ur, fill=PALETTE["surface"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.6)
    c.line(ucx - ur - 8, ucy, ucx + ur + 8, ucy, stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.line(ucx, ucy - ur - 6, ucx, ucy + ur + 6, stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.line(ucx, ucy, ucx + ur * 0.72, ucy - ur * 0.69, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")
    c.text(rx2 + h_w / 2.0, h_y + 126, "消除 ±π 角度断崖", size=10.5, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # Merge arrows into iSTFT + OLA tail cache
    c.line(rx + h_w / 2.0, h_y + h_h, mid_x - 44, h_y + h_h + 32, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")
    c.line(rx2 + h_w / 2.0, h_y + h_h, mid_x + 44, h_y + h_h + 32, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")

    b3_y = h_y + h_h + 36.0
    c.rect(rx, b3_y, rw, 128.0, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, rx=7)
    c.text(rx + rw / 2.0, b3_y + 24, "③ 频域一步 iSTFT + 持久化 OLA 尾缓存", size=11.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(rx + rw / 2.0, b3_y + 52, "X̂ = exp(â)·(cos φ + j·sin φ) → 干净时域波形", size=10.8, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    c.rect(rx + 18, b3_y + 72, rw - 36, 42, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(rx + rw / 2.0, b3_y + 93, "流式跨块尾长 L_tail = N_fft − H = 768 点 (48 ms @ 16 kHz)", size=10.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch04_aam_softmax_hypersphere.svg
#    Ch04 §4.4.1 2D Unit Circle: Softmax (m=0) vs AAM-Softmax (+m margin & scale s)
# ---------------------------------------------------------------------------

def build_ch04_aam_softmax_hypersphere() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    col_w = (avail_w - col_gap) / 2.0

    title = "AAM-Softmax 超球面几何直觉：0 余量 Softmax vs 角度安全带 +m 与半径放大 s"
    subtitle = "将声纹嵌入归一化到单位圆去除音量差异，再施加角度惩罚 m ≈ 11.5° 拉开类间禁区，并乘半径 s 放大梯度"
    footer = "普通 Softmax 分开已知类别即止步，AAM-Softmax 用角度安全带 +m 搭配半径放大 s 逼出紧致类簇，守住开集泛化边界。"

    top_h = 374.0
    bot_h = 116.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    def draw_hypersphere_panel(
        x0: float,
        heading: str,
        col: str,
        with_margin: bool,
    ) -> None:
        ix, iy, iw, ih = c.card(
            x0, y_cur, col_w, top_h,
            header=heading,
            color=col, fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
        )
        cx = ix + iw * 0.44
        cy = iy + ih * 0.56
        r = 122.0

        # Unit circle & axes
        c.circle(cx, cy, r, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.4)
        c.line(cx - r - 14, cy, cx + r + 14, cy, stroke=PALETTE["grid"], stroke_width=1.0)
        c.line(cx, cy - r - 14, cx, cy + r + 14, stroke=PALETTE["grid"], stroke_width=1.0)

        # Prototype 1 at 135 deg, Prototype 2 at 45 deg -> bisector at 90 deg
        if with_margin:
            # Shaded angular dead-zone [72, 108] deg (+-18 deg visual representation of margin m)
            c.path(_sector_path(cx, cy, r, 72.0, 108.0), fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, opacity=0.92, bounds=(cx - r, cy - r, cx + r, cy + r))
            # Tight class clusters well away from bisector
            c.path(_sector_path(cx, cy, r, 118.0, 152.0), fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.75, bounds=(cx - r, cy - r, cx + r, cy + r))
            c.path(_sector_path(cx, cy, r, 28.0, 62.0), fill=SEMANTIC["indigo"]["soft"], stroke="none", opacity=0.75, bounds=(cx - r, cy - r, cx + r, cy + r))
            pts1_deg = [124, 130, 134, 138, 143, 148]
            pts2_deg = [34, 40, 44, 49, 54, 58]
            # Margin boundary rays at 108 deg and 72 deg + angular arc for 2m
            for bd in (72.0, 108.0):
                ar = math.radians(bd)
                c.line(cx, cy, cx + r * math.cos(ar), cy - r * math.sin(ar), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.6, dash="5,3")
            c.path(_arc_path(cx, cy, 46.0, 72.0, 108.0), fill="none", stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, bounds=(cx - 16.0, cy - 48.0, cx + 16.0, cy - 42.0))
            c.text(cx, cy - r - 14, "角度安全带 (+m 禁区)", size=10.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
            c.text(cx, cy - 62, "2m", size=11.5, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
        else:
            # Loose overlapping clusters touching 90 deg bisector
            c.path(_sector_path(cx, cy, r, 91.0, 162.0), fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.65, bounds=(cx - r, cy - r, cx + r, cy + r))
            c.path(_sector_path(cx, cy, r, 18.0, 89.0), fill=SEMANTIC["indigo"]["soft"], stroke="none", opacity=0.65, bounds=(cx - r, cy - r, cx + r, cy + r))
            pts1_deg = [94, 103, 118, 134, 146, 156]
            pts2_deg = [24, 36, 50, 66, 78, 86]
            c.text(cx, cy - r - 14, "0 余量边界（易跨界误认）", size=10.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

        # Decision bisector at 90 deg
        c.line(cx, cy, cx, cy - r, stroke=SEMANTIC["red"]["fg"] if not with_margin else PALETTE["ink_3"], stroke_width=1.6, dash="4,3")

        # Prototype vectors w1 (135 deg) and w2 (45 deg)
        for deg_w, w_lbl, w_col, dx_l in [(135.0, "原型 w1", "teal", -34), (45.0, "原型 w2", "indigo", 34)]:
            rad = math.radians(deg_w)
            wx_e = cx + r * 0.94 * math.cos(rad)
            wy_e = cy - r * 0.94 * math.sin(rad)
            wtok = color_token(w_col)
            c.line(cx, cy, wx_e, wy_e, stroke=wtok["fg"], stroke_width=2.4, arrow_end=w_col)
            c.text(wx_e + dx_l, wy_e - 8, w_lbl, size=10.8, fill=wtok["dark"], weight=700, anchor="middle")

        # Sample points on the unit circle arc
        for d1 in pts1_deg:
            rad = math.radians(d1)
            c.circle(cx + r * math.cos(rad), cy - r * math.sin(rad), 4.5, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
        for d2 in pts2_deg:
            rad = math.radians(d2)
            c.circle(cx + r * math.cos(rad), cy - r * math.sin(rad), 4.5, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

        # Right side mini callout card inside panel
        sx = ix + iw * 0.72
        sw = iw * 0.27
        c.rect(sx, iy + 54, sw, 198, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
        if with_margin:
            c.text(sx + sw / 2.0, iy + 78, "加性角度惩罚", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
            c.text(sx + sw / 2.0, iy + 104, "s·cos(θ + m)", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
            lines_s = wrap_text("虚增本尊夹角 m = 0.2 rad，强迫同类向原型再拉近 11.5°，类内紧致。", sw - 16, font_size=10.5)
            c.multiline_text(sx + 8, iy + 128, lines_s, size=10.5, line_height=1.40, fill=PALETTE["ink_2"])
        else:
            c.text(sx + sw / 2.0, iy + 78, "零余量切分", size=11.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
            c.text(sx + sw / 2.0, iy + 104, "s·cos(θ)", size=11.0, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
            lines_s = wrap_text("仅要求 θ1 < θ2，样本紧贴界线分布；遇陌生说话人极易串类。", sw - 16, font_size=10.5)
            c.multiline_text(sx + 8, iy + 128, lines_s, size=10.5, line_height=1.40, fill=PALETTE["ink_2"])

        c.text(cx, cy + 32, "‖ê‖ = ‖ŵ‖ = 1（消除音量模长）", size=10.5, fill=PALETTE["ink_3"], anchor="middle")

    draw_hypersphere_panel(pad_x, "(a) 普通余弦 Softmax（m = 0 · 类内松散）", "red", False)
    draw_hypersphere_panel(pad_x + col_w + col_gap, "(b) AAM-Softmax / ArcFace（m = 0.2 rad · 角度安全带）", "green", True)

    # ---------------- Bottom Panel (c): Why Radius Scale s in [16, 32] Matters ----------------
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(c) 为何必须乘球面半径 s ∈ [16, 32]？（单位圆 cos θ ∈ [−1, +1] 过扁导致梯度推不动）",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )

    c1_x = bx + 10.0
    c1_w = 456.0
    c.rect(c1_x, by + 10, c1_w, 58, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    c.text(c1_x + 14, by + 29, "s = 1（不放大）：logit 差仅 0.50", size=11.0, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(c1_x + 14, by + 51, "Softmax 概率极平坦，难以压低损失", size=10.5, fill=PALETTE["ink_2"])

    c.line(c1_x + c1_w + 14, by + 39, c1_x + c1_w + 96, by + 39, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.4, arrow_end="indigo")
    c.text(c1_x + c1_w + 55, by + 22, "× 半径 s", size=11.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    c2_x = c1_x + c1_w + 108.0
    c2_w = bw - (c2_x - bx) - 10.0
    c.rect(c2_x, by + 10, c2_w, 58, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=6)
    c.text(c2_x + 14, by + 29, "s = 30（标准超球面）：logit 差拉开至 15.0", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(c2_x + 14, by + 51, "尖锐分布提供强梯度，驱动嵌入向原型紧致收敛", size=10.5, fill=PALETTE["ink_2"])

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch12_replay_ode_knee.svg
#    Ch12 §12.1 Text replay ODE Pareto knee + 5 anti-forgetting defenses map
# ---------------------------------------------------------------------------

def build_ch12_replay_ode_knee() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 576.0
    right_w = avail_w - left_w - col_gap

    title = "文本回放防遗忘 ODE 帕累托膝点与五大反遗忘防线架构落点"
    subtitle = "左栏按文本回放动力学绘制双模态准确率与调和均值曲线（最优膝点 ρ* = 0.55）；右栏标出五道防线在训练流中的落点"
    footer = "纯音频续训易跌入语言遗忘悬崖，全参训练需在 ρ ≈ 0.50–0.55 回放膝点配双脑解耦，或以 MoLoRA 与 KL 蒸馏锁定文本能力。"

    # Exact Ch12 §12.1.3 Eq. (12-5) parameters (E12-02)
    acc_base = 0.78
    acc_floor = 0.30
    r_min = acc_floor / acc_base
    acc_ceil = 0.86
    g_f, g_r, g_a, steps = 0.0024, 0.0060, 0.0048, 1000.0

    def eval_ode(rho: float) -> tuple[float, float, float]:
        lam = g_f * (1.0 - rho) + g_r * rho
        r_inf = (g_r * rho + g_f * (1.0 - rho) * r_min) / lam
        r_s = r_inf + (1.0 - r_inf) * math.exp(-lam * steps)
        a_txt = acc_base * r_s
        a_aud = acc_ceil * (1.0 - math.exp(-g_a * (1.0 - rho) * steps))
        h_mean = (2.0 * a_txt * a_aud / (a_txt + a_aud)) if (a_txt + a_aud) > 1e-9 else 0.0
        return a_txt, a_aud, h_mean

    # Verify exact textbook numbers at rho=0.55
    t_55, a_55, h_55 = eval_ode(0.55)
    assert abs(t_55 - 0.6631) < 5e-4 and abs(a_55 - 0.7608) < 5e-4 and abs(h_55 - 0.7086) < 5e-4

    body_h = 472.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel (a): Exact Replay ODE Pareto Knee ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 文本回放动力学 ODE 曲线与最优膝点 ρ* = 0.55（S = 1000 步）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )

    gx0 = lx + 56.0
    gx1 = lx + lw - 18.0
    gy_top = ly + 32.0
    gy_bot = ly + lh - 74.0

    def mx(rho: float) -> float:
        return gx0 + rho * (gx1 - gx0)

    def my(acc: float) -> float:
        return gy_bot - acc * (gy_bot - gy_top)

    # Sweet-spot knee corridor [0.45, 0.60]
    c.rect(mx(0.45), gy_top, mx(0.60) - mx(0.45), gy_bot - gy_top, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.95)
    c.line(mx(0.55), gy_top, mx(0.55), gy_bot, stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, dash="5,3")
    c.rect(mx(0.41), gy_top - 22, mx(0.69) - mx(0.41), 20, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=4)
    c.text(mx(0.55), gy_top - 12, "工程甜点带 0.45–0.60", size=10.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Grid & ticks
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = my(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{yv:.1f}", size=10.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = mx(xv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 16, f"{xv:.1f}", size=10.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    rhos = [i / 80.0 for i in range(81)]
    pts_txt = [(mx(r), my(eval_ode(r)[0])) for r in rhos]
    pts_aud = [(mx(r), my(eval_ode(r)[1])) for r in rhos]
    pts_hm = [(mx(r), my(eval_ode(r)[2])) for r in rhos]

    svg_polyline(c, pts_txt, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.5)
    svg_polyline(c, pts_aud, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.5, dash="7,3")
    svg_polyline(c, pts_hm, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.8)

    # Highlight ρ=0 collapse and ρ*=0.55 knee
    t_0, _, _ = eval_ode(0.0)
    c.circle(mx(0.0), my(t_0), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.5)
    c.circle(mx(0.55), my(h_55), 5.5, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.6)

    # Clear callout boxes in open regions
    c.rect(mx(0.04), my(0.28), 188, 44, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, rx=5)
    c.text(mx(0.04) + 10, my(0.28) + 15, "ρ = 0 纯音频遗忘悬崖", size=10.5, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(mx(0.04) + 10, my(0.28) + 33, "文本跌至 0.344 (-43.6 pp)", size=10.5, fill=PALETTE["ink_2"], mono=True)

    c.rect(mx(0.58), my(0.50), 196, 46, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=5)
    c.text(mx(0.58) + 10, my(0.50) + 15, "最优膝点 ρ* = 0.55", size=10.6, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(mx(0.58) + 10, my(0.50) + 34, "调和 0.709 (Moshi 50%)", size=10.5, fill=PALETTE["ink_2"], mono=True)
    c.line(mx(0.55) + 4, my(h_55) + 4, mx(0.58) + 8, my(0.50), stroke=SEMANTIC["green"]["fg"], stroke_width=1.3)

    # Axes & concise legend row
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.3)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    c.text((gx0 + gx1) / 2.0, gy_bot + 36, "每批纯文本回放比例 ρ（0 = 纯音频，1 = 纯文本）", size=10.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")
    c.text(lx + 16, (gy_top + gy_bot) / 2.0, "准确率", size=10.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")

    leg_y = gy_bot + 56.0
    for ix_l, (l_txt, l_col) in enumerate([("— 文本保留", "indigo"), ("-- 音频习得", "amber"), ("— 双模态调和均值", "teal")]):
        ltok = color_token(l_col)
        c.text(gx0 + ix_l * 164.0, leg_y, l_txt, size=10.5, fill=ltok["dark"], weight=700)

    # ---------------- Right Panel (b): 5 Anti-Forgetting Defenses Stack ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 五道反遗忘防线在全模态训练流中的精准落点",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )

    defenses = [
        ("① 数据配比层", "50%–55% 纯文本回放", "全参续训拔河防遗忘（Moshi / MiMo）", "teal"),
        ("② 目标分布层", "自生成前向 KL 蒸馏", "冻结文本教师拉齐分布（文本 1.000）", "green"),
        ("③ 缩放正则层", "SALMONN 激活微调", "调降 α/r + 12 步长答解除短转写抑制", "amber"),
        ("④ 参数隔离层", "MoLoRA 冻结文本骨干", "音频独占低秩通路，纯文本 KL 漂移 = 0", "indigo"),
        ("⑤ 模块拓扑层", "Thinker–Talker 双脑解耦", "阻断高频声学码本梯度反向冲刷 LLM", "teal"),
    ]
    row_h = 74.0
    gap_y = 10.0
    for idx, (layer, name, desc, col) in enumerate(defenses):
        dy = ry + 6.0 + idx * (row_h + gap_y)
        tok = color_token(col)
        c.rect(rx, dy, rw, row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.2, rx=7)
        c.rect(rx + 10, dy + 14, 126, 46, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.2, rx=5)
        c.text(rx + 73, dy + 37, layer, size=10.8, fill=tok["dark"], weight=700, anchor="middle")
        c.text(rx + 150, dy + 26, name, size=11.5, fill=tok["dark"], weight=700)
        c.text(rx + 150, dy + 51, desc, size=10.5, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch19_asd_viseme_fusion.svg
#    Ch19 §19.3 3-speaker ASD Bayesian fusion + /p,b,m/ viseme collapse
# ---------------------------------------------------------------------------

def build_ch19_asd_viseme_fusion() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 574.0
    right_w = avail_w - left_w - col_gap

    title = "三人同框主动说话人检测（ASD）聚焦与双唇音 /p,b,m/ 同视素坍缩"
    subtitle = "左：唇动相关将均匀先验聚拢至 2 号（+1.27 bit）；右：纯唇读为何撞上 ~36% 同口型天花板"
    footer = "音唇同步可大幅压缩多人归属不确定度，而镜头看不见口腔内声带与软腭，极低信噪比下仍需声学与阵列方向角协同消歧。"

    # Exact Ch19 E19-06 verification
    p_vad = 0.92
    cs_raw = [0.08, 0.78, 0.14]
    temp = 0.18
    exps = [math.exp(v / temp) for v in cs_raw]
    ws = [e / sum(exps) for e in exps]
    post = [p_vad * w for w in ws]
    h_prior = math.log2(3.0)
    h_post = -sum(w * math.log2(w) for w in ws)
    delta_h = h_prior - h_post
    assert abs(post[1] - 0.8770) < 5e-4 and abs(delta_h - 1.2668) < 5e-4

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel (a): 3-Person ASD Bayesian Focus ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 三人同框主动说话人检测（p_vad = 0.92 · 温度 T = 0.18）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )

    # Top row: 3 speaker face cards (Person 2 speaking with highlighted lip box)
    f_gap = 12.0
    fw = (lw - 2 * f_gap) / 3.0
    fy = ly + 8.0
    fh = 124.0
    faces = [
        ("1 号 · 静听", "相关 c1 = 0.08", "slate", False),
        ("2 号 · 唇动发声", "相关 c2 = 0.78", "green", True),
        ("3 号 · 旁观", "相关 c3 = 0.14", "slate", False),
    ]
    for idx, (f_lbl, f_c, f_col, active) in enumerate(faces):
        fx = lx + idx * (fw + f_gap)
        tok = color_token(f_col)
        c.rect(fx, fy, fw, fh, fill=tok["tint"], stroke=tok["fg"], stroke_width=2.0 if active else 1.1, rx=7)
        # Head icon
        hcx, hcy = fx + fw / 2.0, fy + 44.0
        c.circle(hcx, hcy, 22.0, fill=PALETTE["surface"], stroke=tok["fg"], stroke_width=1.5)
        if active:
            # Open speaking mouth + acoustic wave arcs
            c.circle(hcx, hcy + 8.0, 5.5, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.4)
            c.path(_arc_path(hcx + 22, hcy + 6, 12, -40, 40), fill="none", stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, bounds=(hcx + 22, hcy - 8, hcx + 36, hcy + 20))
            c.path(_arc_path(hcx + 22, hcy + 6, 19, -40, 40), fill="none", stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, bounds=(hcx + 22, hcy - 14, hcx + 42, hcy + 26))
        else:
            # Closed mouth line
            c.line(hcx - 7, hcy + 9, hcx + 7, hcy + 9, stroke=PALETTE["ink_3"], stroke_width=1.5)
        c.text(fx + fw / 2.0, fy + 84, f_lbl, size=11.0, fill=tok["dark"], weight=700, anchor="middle")
        c.text(fx + fw / 2.0, fy + 106, f_c, size=10.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Middle: Strictly linear probability bars comparing Audio-Only vs AV-Fused Posterior
    by_bars = fy + fh + 18.0
    c.rect(lx, by_bars, lw, 196.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, by_bars + 20, "归属后验对比（严格线性 0%–100%）", size=11.0, fill=PALETTE["ink"], weight=700)

    bl_x = lx + 122.0
    br_x = lx + lw - 18.0
    b_max = br_x - bl_x

    # Row 1: Audio-only uniform prior
    r1_y = by_bars + 46.0
    c.text(bl_x - 10, r1_y + 18, "纯音频先验", size=10.8, fill=PALETTE["ink_2"], weight=700, anchor="end")
    c.text(bl_x - 10, r1_y + 36, "熵 1.59 bit", size=10.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    seg_w = (0.3067) * b_max
    for idx_s, s_lbl in enumerate(["1号 30.7%", "2号 30.7%", "3号 30.7%"]):
        sx_i = bl_x + idx_s * seg_w
        c.rect(sx_i, r1_y + 4, seg_w - 2, 34, fill=SEMANTIC["slate"]["soft"], stroke=SEMANTIC["slate"]["fg"], stroke_width=1.1, rx=3)
        c.text(sx_i + seg_w / 2.0, r1_y + 21, s_lbl, size=10.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)

    # Row 2: Fused posterior (0.018 / 0.877 / 0.025)
    r2_y = by_bars + 114.0
    c.text(bl_x - 10, r2_y + 18, "音唇融合后验", size=10.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.text(bl_x - 10, r2_y + 36, "熵 0.32 bit", size=10.5, fill=SEMANTIC["green"]["dark"], anchor="end", mono=True)
    w0 = post[0] * b_max
    w1 = post[1] * b_max
    w2 = post[2] * b_max
    c.rect(bl_x, r2_y + 4, max(6.0, w0), 34, fill=SEMANTIC["slate"]["soft"], stroke=SEMANTIC["slate"]["fg"], stroke_width=1.0, rx=2)
    c.rect(bl_x + max(6.0, w0) + 2, r2_y + 4, w1, 34, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.7, rx=4)
    c.rect(bl_x + max(6.0, w0) + w1 + 4, r2_y + 4, max(8.0, w2), 34, fill=SEMANTIC["slate"]["soft"], stroke=SEMANTIC["slate"]["fg"], stroke_width=1.0, rx=2)
    c.text(bl_x + max(6.0, w0) + w1 / 2.0, r2_y + 21, "锁定 2 号发言人：87.7%", size=11.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(bl_x + b_max / 2.0, r2_y + 56, "1 号降至 1.8%  ·  3 号降至 2.5%  ·  静音 8.0%", size=10.5, fill=PALETTE["ink_3"], anchor="middle")

    # Bottom Information Gain Banner
    ig_y = by_bars + 210.0
    c.rect(lx, ig_y, lw, 56.0, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, rx=6)
    c.text(lx + lw / 2.0, ig_y + 20, "视觉信息增益 ΔH_ASD = 1.585 − 0.318 = +1.267 bit", size=11.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(lx + lw / 2.0, ig_y + 42, "消除了 80% 说话人归属不确定度", size=10.6, fill=PALETTE["ink_2"], anchor="middle")

    # ---------------- Right Panel (b): /p, b, m/ Bilabial Viseme Collapse ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 双唇音 /p, b, m/ 同视素坍缩与纯唇读天花板",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )

    # Top 3 distinct phonemes (3 columns)
    p_gap = 10.0
    pw = (rw - 2 * p_gap) / 3.0
    py = ry + 10.0
    ph = 112.0
    phonemes = [
        ("/p/ 拍", "清塞音", "声带不振 · 强送气", "indigo"),
        ("/b/ 白", "浊塞音", "声带振动 · 无鼻音", "teal"),
        ("/m/ 买", "双唇鼻音", "软腭下垂 · 鼻腔共鸣", "amber"),
    ]
    for idx, (ph_t, ph_k, ph_d, ph_c) in enumerate(phonemes):
        px = rx + idx * (pw + p_gap)
        tok = color_token(ph_c)
        c.rect(px, py, pw, ph, fill=tok["tint"], stroke=tok["fg"], stroke_width=1.4, rx=7)
        c.text(px + pw / 2.0, py + 24, ph_t, size=12.2, fill=tok["dark"], weight=700, anchor="middle")
        c.text(px + pw / 2.0, py + 50, ph_k, size=10.8, fill=tok["dark"], weight=700, anchor="middle")
        lines_p = wrap_text(ph_d, pw - 14, font_size=10.5)
        c.multiline_text(px + pw / 2.0, py + 72, lines_p, size=10.5, line_height=1.32, fill=PALETTE["ink_2"], anchor="middle")

        # Converging arrow down to single viseme box
        c.line(px + pw / 2.0, py + ph + 2, rx + rw / 2.0 + (idx - 1) * 44, py + ph + 46, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, arrow_end="red")

    # Many-to-one Viseme Collapse Box
    vy = py + ph + 52.0
    vh = 118.0
    c.rect(rx + 28, vy, rw - 56, vh, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, rx=8)
    c.text(rx + rw / 2.0, vy + 24, "同视素坍缩：视觉镜头仅见“双唇紧闭”", size=11.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    # Stylized closed lips graphic
    lcx, lcy = rx + rw / 2.0, vy + 64.0
    c.path(f"M {_fmt(lcx - 54)} {_fmt(lcy)} Q {_fmt(lcx)} {_fmt(lcy - 18)} {_fmt(lcx + 54)} {_fmt(lcy)} Q {_fmt(lcx)} {_fmt(lcy + 18)} {_fmt(lcx - 54)} {_fmt(lcy)} Z", fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, bounds=(lcx - 54, lcy - 18, lcx + 54, lcy + 18))
    c.line(lcx - 52, lcy, lcx + 52, lcy, stroke=SEMANTIC["red"]["dark"], stroke_width=2.0)
    c.text(rx + rw / 2.0, vy + 100, "声带振动与软腭位置全在口腔内部 → 相机不可见", size=10.6, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Bottom Physical Ceiling Card
    cy_b = vy + vh + 16.0
    c.rect(rx, cy_b, rw, 108.0, fill=PALETTE["panel"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.3, rx=6)
    c.text(rx + 14, cy_b + 24, "AV-ASR 物理边界", size=11.2, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(rx + 14, cy_b + 54, "• −15 dB 下纯唇读撞上 ~36% 错率天花板", size=10.6, fill=PALETTE["ink_2"])
    c.text(rx + 14, cy_b + 82, "• 联用阵列 DOA 校验；高 SNR 关唇读省算力", size=10.6, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch23_smoothquant_migration.svg
#    AppC §23.6.2 SmoothQuant outlier migration via diagonal S^-1 / S
# ---------------------------------------------------------------------------

def build_ch23_smoothquant_migration() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    c1_w = 352.0
    c2_w = 356.0
    c3_w = avail_w - c1_w - c2_w - 2 * col_gap

    title = "SmoothQuant 离群尖峰等价平滑迁移三栏图解"
    subtitle = "借恒等式 Y = (X·S⁻¹)(S·W) 将激活通道离群峰值（64）向平缓权重（1）迁移，双侧均衡至 8 / 8 实现无损 W8A8 量化"
    footer = "乘除同一对角因子 S 在输出完全不变的前提下把激活尖峰搬到平缓权重上，取 s* = √(M_X/M_W) 即可在双侧同时取得最小动态范围。"

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 17.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    def draw_channel_bars(
        bx: float,
        by: float,
        bw: float,
        bh: float,
        heading: str,
        vals: list[float],
        y_max: float,
        col: str,
        peak_idx: int,
        peak_txt: str,
    ) -> None:
        tok = color_token(col)
        c.rect(bx, by, bw, bh, fill=PALETTE["panel"], stroke=tok["border"], stroke_width=1.2, rx=6)
        c.text(bx + 12, by + 20, heading, size=11.0, fill=tok["dark"], weight=700)
        gx0 = bx + 20.0
        gx1 = bx + bw - 20.0
        base_y = by + bh - 28.0
        max_h = bh - 76.0
        c.line(gx0, base_y, gx1, base_y, stroke=PALETTE["ink_2"], stroke_width=1.1)
        n = len(vals)
        step = (gx1 - gx0) / n
        for idx, v in enumerate(vals):
            h_bar = max(4.0, (v / y_max) * max_h)
            is_pk = idx == peak_idx
            fill_c = tok["fg"] if is_pk else tok["soft"]
            stroke_c = tok["dark"] if is_pk else tok["fg"]
            x_bar = gx0 + idx * step + 7.0
            w_bar = step - 14.0
            c.rect(x_bar, base_y - h_bar, w_bar, h_bar, fill=fill_c, stroke=stroke_c, stroke_width=1.2, rx=3)
            c.text(x_bar + w_bar / 2.0, base_y + 14, f"c{idx+1}", size=10.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)
            if is_pk:
                c.text(x_bar + w_bar / 2.0, base_y - h_bar - 10, peak_txt, size=10.8, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    # ---------------- Col 1: Original Imbalance (M_X = 64 vs M_W = 1) ----------------
    ix1, iy1, iw1, ih1 = c.card(
        pad_x, y_cur, c1_w, body_h,
        header="(a) 迁移前：激活离群尖峰撑爆量程",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    draw_channel_bars(ix1, iy1 + 6, iw1, 192, "激活 X（通道 c4 极度离群）", [2.5, 3.0, 2.2, 64.0, 2.8, 3.2], 74.0, "red", 3, "M_X = 64")
    draw_channel_bars(ix1, iy1 + 210, iw1, 170, "权重 W（全通道平缓均匀）", [0.8, 0.9, 0.7, 1.0, 0.85, 0.9], 10.0, "indigo", 3, "M_W = 1")
    c.text(ix1 + iw1 / 2.0, iy1 + 402, "痛点：激活尖峰把其余通道压成 0", size=10.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # ---------------- Col 2: Equivalent Diagonal Scaling Operator S^-1 / S ----------------
    c2_x = pad_x + c1_w + col_gap
    ix2, iy2, iw2, ih2 = c.card(
        c2_x, y_cur, c2_w, body_h,
        header="(b) 等价对角迁移算子与平衡曲线",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    # Identity formula banner
    c.rect(ix2, iy2 + 4, iw2, 46, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, rx=7)
    c.text(ix2 + iw2 / 2.0, iy2 + 19, "Y = X · W = (X · S⁻¹)(S · W)", size=11.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(ix2 + iw2 / 2.0, iy2 + 38, "输出逐元素恒等 · 推理零额外开销", size=10.5, fill=PALETTE["ink_2"], anchor="middle")

    # Smooth scaling tradeoff curve plot: M_X(s) = 64/s vs M_W(s) = s on linear s in [1, 16]
    plt_y = iy2 + 58.0
    plt_h = 212.0
    c.rect(ix2, plt_y, iw2, plt_h, fill=PALETTE["panel"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.2, rx=6)
    c.text(ix2 + 10, plt_y + 15, "峰值平衡曲线（s ∈ [1, 16] 线性刻度）", size=10.6, fill=SEMANTIC["amber"]["dark"], weight=700)

    px0 = ix2 + 38.0
    px1 = ix2 + iw2 - 14.0
    py_top = plt_y + 30.0
    py_bot = plt_y + 176.0

    def smx(s_val: float) -> float:
        return px0 + ((s_val - 1.0) / 15.0) * (px1 - px0)

    def smy(m_val: float) -> float:
        return py_bot - (m_val / 64.0) * (py_bot - py_top)

    # Grid & ticks
    for mv in (0, 16, 32, 48, 64):
        yy = smy(float(mv))
        c.line(px0, yy, px1, yy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(px0 - 6, yy, str(mv), size=10.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for sv in (1, 4, 8, 12, 16):
        xx = smx(float(sv))
        c.line(xx, py_top, xx, py_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, py_bot + 13, str(sv), size=10.5, fill=SEMANTIC["green"]["dark"] if sv == 8 else PALETTE["ink_3"], weight=700 if sv == 8 else 400, anchor="middle", mono=True)

    # Optimal vertical reference line at s* = 8
    c.line(smx(8.0), py_top, smx(8.0), py_bot, stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, dash="4,3")

    # Axes
    c.line(px0, py_top - 2, px0, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(px0, py_bot, px1 + 2, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((px0 + px1) / 2.0, py_bot + 28, "缩放因子 s", size=10.5, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Smooth curves: activation M_X / s = 64 / s (red) and weight M_W * s = s (indigo)
    s_samples = [1.0 + 15.0 * i / 60.0 for i in range(61)]
    pts_mx = [(smx(s_v), smy(64.0 / s_v)) for s_v in s_samples]
    pts_mw = [(smx(s_v), smy(s_v)) for s_v in s_samples]
    svg_polyline(c, pts_mx, stroke=SEMANTIC["red"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_mw, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.2)

    # Key points: start (1, 64), (1, 1) and optimal intersection (8, 8)
    c.circle(smx(1.0), smy(64.0), 4.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(smx(1.0), smy(1.0), 4.0, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(smx(8.0), smy(8.0), 5.2, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.5)

    # Callout box in clean upper-right whitespace (s in [5.4, 15.6], M in [28, 61])
    box_x = smx(5.6)
    box_y = smy(61.0)
    box_w = smx(15.7) - box_x
    box_h = 74.0
    c.rect(box_x, box_y, box_w, box_h, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(box_x + 8, box_y + 15, "— 激活峰值 64 / s", size=10.5, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(box_x + 8, box_y + 35, "— 权重峰值 1 · s", size=10.5, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(box_x + 8, box_y + 56, "谷底 s* = √64 = 8", size=10.5, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    # Leader line from optimal box to intersection (8, 8)
    c.line(smx(8.0) + 18, box_y + box_h, smx(8.0) + 3, smy(8.0) - 5, stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, dash="3,2")

    # Energy-conserving arc migration card
    mig_y = iy2 + 278.0
    mig_h = 108.0
    c.rect(ix2, mig_y, iw2, mig_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.2, rx=7)
    c.text(ix2 + iw2 / 2.0, mig_y + 14, "能量守恒迁移弧线（M̂_X · M̂_W = 64）", size=10.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    cap_w = 72.0
    cap_h = 24.0
    lx_cap = ix2 + 10.0
    rx_cap = ix2 + iw2 - 10.0 - cap_w
    y_top_cap = mig_y + 28.0
    y_bot_cap = mig_y + 74.0
    cx_m = ix2 + iw2 / 2.0

    # Left capsules (before): X: 64, W: 1
    c.rect(lx_cap, y_top_cap, cap_w, cap_h, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=5)
    c.text(lx_cap + cap_w / 2.0, y_top_cap + cap_h / 2.0, "X: 64", size=10.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(lx_cap, y_bot_cap, cap_w, cap_h, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, rx=5)
    c.text(lx_cap + cap_w / 2.0, y_bot_cap + cap_h / 2.0, "W: 1", size=10.5, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

    # Right capsules (after): X_hat: 8, W_hat: 8
    c.rect(rx_cap, y_top_cap, cap_w, cap_h, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=5)
    c.text(rx_cap + cap_w / 2.0, y_top_cap + cap_h / 2.0, "X̂: 8", size=10.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(rx_cap, y_bot_cap, cap_w, cap_h, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.2, rx=5)
    c.text(rx_cap + cap_w / 2.0, y_bot_cap + cap_h / 2.0, "Ŵ: 8", size=10.5, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    # Curved migration arrows: top flattens downward (÷8), bottom lifts upward (×8)
    ax0 = lx_cap + cap_w + 4.0
    ax1 = rx_cap - 4.0
    y_top_arc = y_top_cap + 10.0
    y_bot_arc = y_bot_cap + 14.0
    c.path(
        f"M {_fmt(ax0)} {_fmt(y_top_arc)} Q {_fmt(cx_m)} {_fmt(y_top_arc + 14.0)} {_fmt(ax1)} {_fmt(y_top_arc)}",
        fill="none", stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, arrow_end="red",
        bounds=(ax0, y_top_arc, ax1, y_top_arc + 14.0),
    )
    c.text(cx_m, y_top_arc - 6.0, "÷ 8 压平", size=10.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    c.path(
        f"M {_fmt(ax0)} {_fmt(y_bot_arc)} Q {_fmt(cx_m)} {_fmt(y_bot_arc - 14.0)} {_fmt(ax1)} {_fmt(y_bot_arc)}",
        fill="none", stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.0, arrow_end="indigo",
        bounds=(ax0, y_bot_arc - 14.0, ax1, y_bot_arc),
    )
    c.text(cx_m, y_bot_arc + 6.0, "× 8 抬升", size=10.5, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # Vertical energy transfer bridge linking flattened peak -> lifted weight
    mid_y = (y_top_arc + y_bot_arc) / 2.0
    c.line(cx_m, y_top_arc + 8.0, cx_m, y_bot_arc - 8.0, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.6, dash="3,2", arrow_end="amber")
    c.rect(cx_m - 30.0, mid_y - 9.0, 60.0, 18.0, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.1, rx=4)
    c.text(cx_m, mid_y, "s* = 8", size=10.5, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    c.text(ix2 + iw2 / 2.0, iy2 + 402, "AM-GM 最优：双侧最坏量程同降至 8", size=10.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # ---------------- Col 3: Post-Smoothing Balanced Channels (8 / 8) ----------------
    c3_x = c2_x + c2_w + col_gap
    ix3, iy3, iw3, ih3 = c.card(
        c3_x, y_cur, c3_w, body_h,
        header="(c) 迁移后：双侧均衡皆易量化",
        color="green", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    draw_channel_bars(ix3, iy3 + 6, iw3, 192, "平滑激活 X̂（峰值骤降 8×）", [2.5, 3.0, 2.2, 8.0, 2.8, 3.2], 12.0, "green", 3, "M̂_X = 8")
    draw_channel_bars(ix3, iy3 + 210, iw3, 170, "平滑权重 Ŵ（仍在舒适区）", [0.8, 0.9, 0.7, 8.0, 0.85, 0.9], 12.0, "teal", 3, "M̂_W = 8")
    c.text(ix3 + iw3 / 2.0, iy3 + 402, "收益：W8A8 / W4A8 稳定免掉点", size=10.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Inter-column flow arrows bridging (a) -> (b) -> (c)
    c.line(pad_x + c1_w + 2.0, iy1 + 102.0, c2_x - 2.0, iy1 + 102.0, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, arrow_end="red")
    c.line(pad_x + c1_w + 2.0, iy1 + 295.0, c2_x - 2.0, iy1 + 295.0, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.0, arrow_end="indigo")
    c.line(c2_x + c2_w + 2.0, iy1 + 102.0, c3_x - 2.0, iy1 + 102.0, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")
    c.line(c2_x + c2_w + 2.0, iy1 + 295.0, c3_x - 2.0, iy1 + 295.0, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# Entrypoint & Automated Self-Verification
# ---------------------------------------------------------------------------

WAVE5_SPECS: list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]] = [
    ("svg_ch01_dpi_prosody_funnel.svg", build_ch01_dpi_prosody_funnel),
    ("svg_ch03_checkerboard_istft.svg", build_ch03_checkerboard_istft),
    ("svg_ch04_aam_softmax_hypersphere.svg", build_ch04_aam_softmax_hypersphere),
    ("svg_ch12_replay_ode_knee.svg", build_ch12_replay_ode_knee),
    ("svg_ch19_asd_viseme_fusion.svg", build_ch19_asd_viseme_fusion),
    ("svg_ch23_smoothquant_migration.svg", build_ch23_smoothquant_migration),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in WAVE5_SPECS:
        svg_text, canvas = builder()
        out_path = OUT_DIR / filename

        try:
            root = validate_svg_xml(svg_text)
        except ET.ParseError as exc:
            failures.append(f"{filename}: XML ParseError: {exc}")
            continue

        role = root.attrib.get("role")
        has_title = root.find("{http://www.w3.org/2000/svg}title") is not None
        if role != "img" or not has_title:
            failures.append(f"{filename}: missing role='img' or <title>")
        if "_{" in svg_text:
            failures.append(f"{filename}: raw LaTeX subscript '_{{' detected")
        for term in BANNED_TERMS:
            if re.search(re.escape(term), svg_text):
                failures.append(f"{filename}: banned colloquial term {term!r} detected")
        for issue in canvas.validate_bounds(tol=3.0):
            failures.append(f"{filename}: {issue}")

        # Verify Wave 5 strict gates: min font >= 10.5 px and total visible text <= 650 chars
        for elem in root.iter():
            fs_raw = elem.attrib.get("font-size")
            if fs_raw and not fs_raw.endswith("%"):
                fs_val = float(fs_raw.rstrip("px"))
                if fs_val < 10.5 - 1e-6:
                    failures.append(f"{filename}: font-size {fs_val} < 10.5 px")
        vis_chars = sum(
            len("".join(el.itertext()).strip())
            for el in root.iter()
            if el.tag.endswith("}text")
        )
        if vis_chars > 650:
            failures.append(f"{filename}: visible char count {vis_chars} > 650")

        out_path.write_text(svg_text, encoding="utf-8")
        print(f"Generated {out_path.relative_to(ROOT)} ({len(svg_text.encode('utf-8')) / 1024:.1f} KiB, {vis_chars} chars)")

    if failures:
        for msg in failures:
            print(f"[WAVE5-FAIL] {msg}", file=sys.stderr)
        return 1
    print(f"[WAVE5-OK] Generated {len(WAVE5_SPECS)} Wave 5 SVGs with 0 validation errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
