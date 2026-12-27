#!/usr/bin/env python3
"""Render the 6 Wave 3 core vector SVG diagrams into figures/svg/.

Uses the warm-paper editorial SVG engine in scripts/svg_kit/layouts.py
(background #F6F4EE, card #FFFFFF, ink #14191F, 5 low-saturation semantic
hues, zero external assets, role="img" + <title>, strict linear scales < 1%
error) and runs automated XML, banned-phrase, LaTeX-brace, and bounding-box
self-checks.

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/render_wave3_svgs.py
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
    estimate_text_width,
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
    """SVG arc path in standard math angle (deg CCW from +x axis, y upward)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    x0 = cx + r * math.cos(a0)
    y0 = cy - r * math.sin(a0)
    x1 = cx + r * math.cos(a1)
    y1 = cy - r * math.sin(a1)
    large_arc = 1 if abs(deg_end - deg_start) > 180.0 else 0
    return f"M {_fmt(x0)} {_fmt(y0)} A {_fmt(r)} {_fmt(r)} 0 {large_arc} {sweep} {_fmt(x1)} {_fmt(y1)}"


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_ch11_data_funnel.svg
#    Six-stage million-hour audio cleaning funnel + DNSMOS false-rejection knee
# ---------------------------------------------------------------------------

def build_ch11_data_funnel() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "野生音频六阶段清洗漏斗（S1–S6 + S7 去重）与 DNSMOS 误杀拐点"
    subtitle = "上栏按 S1→S6 乘性级联留存 36.1% 并单列 S7 去重；下栏揭示过严 DNSMOS 阈值对副语言语音的误杀拐点"
    footer = (
        "分轨原则：S2 先剥离配乐挽救口语；S5 朗读取 τ_dns = 3.0，情感与副语言轨放宽至 2.6，避开 >3.5 误杀区。"
    )

    # Strict alignment with Ch11 §11.3.1 S1..S6 (ratios 0.95, 0.97, 0.76, 0.75, 0.78, 0.88 -> 36.0535%) + standalone S7 dedup (x0.80 -> 28.8428%)
    stages = [
        ("S1 格式与响度标准", "统一解码 / -23 LUFS / 削波 <0.10%", 950_000, "S1 ×95%", "slate"),
        ("S2 BGM 源分离", "BS-RoFormer 剥离配乐挽救口语", 921_500, "S2 ×97%", "indigo"),
        ("S3 日志去串音", "Sortformer/pyannote 剔除 >20% 重叠", 700_340, "S3 ×76%", "teal"),
        ("S4 VAD 细粒度切片", "剥离长静音与 <3s 碎片，切 3–30s", 525_255, "S4 ×75%", "teal"),
        ("S5 DNSMOS 声学质检", "OVRL ≥ 3.0 & SNR ≥ 10 dB（分轨）", 409_699, "S5 ×78%", "amber"),
        ("S6 双 ASR 交叉核验", "WhisperX 对齐 + 双引擎拦截幻觉", 360_535, "S6 ×88%", "green"),
        ("S7 MinHash/LSH 去重", "独立后置：跨源去重与评测集隔离", 288_428, "后置 ×80%", "indigo"),
    ]
    assert round(1_000_000 * 0.95 * 0.97 * 0.76 * 0.75 * 0.78 * 0.88) == 360_535
    assert round(360_535 * 0.80) == 288_428

    top_h = 354.0
    bot_h = 304.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): S1..S6 + S7 Linear Funnel ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 百万小时野生音频 S1–S6 级联漏斗（六级留存 36.1%）+ S7 独立后置去重（终留存 28.8%）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    label_w = 264.0
    badge_w = 114.0
    bar_x0 = tx + label_w + 14.0
    bar_x1 = tx + tw - badge_w - 18.0
    bar_max_w = bar_x1 - bar_x0

    row_h = 32.0
    row_gap = 6.0
    s7_extra_gap = 12.0
    rows_y0 = ty + 8.0
    rows_y1 = rows_y0 + len(stages) * row_h + (len(stages) - 1) * row_gap + s7_extra_gap

    for pct in [0, 20, 40, 60, 80, 100]:
        gx = bar_x0 + (pct / 100.0) * bar_max_w
        c.line(gx, rows_y0 - 4, gx, rows_y1 + 4, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(gx, rows_y1 + 17, f"{pct}%", size=9.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    for idx, (name, desc, hrs, step_tag, col) in enumerate(stages):
        extra_y = s7_extra_gap if idx == 6 else 0.0
        ry = rows_y0 + idx * (row_h + row_gap) + extra_y
        if idx == 6:
            # Visual dashed divider separating core 6-stage Emilia funnel from standalone S7 dedup
            sep_y = ry - s7_extra_gap / 2.0 - 2.0
            c.line(tx + 2, sep_y, tx + tw - 2, sep_y, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2, dash="5,3")

        tok = color_token(col)
        frac = hrs / 1_000_000.0
        bw = max(8.0, frac * bar_max_w)

        c.text(tx + 4, ry + 9.0, name, size=10.8, fill=tok["dark"], weight=700)
        c.text(tx + 4, ry + 26.0, desc, size=9.6, fill=PALETTE["ink_3"])

        c.rect(bar_x0, ry + 3, bar_max_w, row_h - 6, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=4)
        c.rect(bar_x0, ry + 3, bw, row_h - 6, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.35, rx=4)

        val_txt = f"{hrs:,} h ({math.floor(frac * 1000 + 0.5) / 10:.1f}%)"
        tw_val = estimate_text_width(val_txt, 9.8, mono=True, bold=True, safety=1.12)
        if bw >= tw_val + 16.0:
            c.text(bar_x0 + bw - 8, ry + row_h / 2.0, val_txt, size=9.8, fill=tok["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(bar_x0 + bw + 8, ry + row_h / 2.0, val_txt, size=9.8, fill=tok["dark"], weight=700, anchor="start", mono=True)

        bx = bar_x1 + 12.0
        c.rect(bx, ry + 4, badge_w - 6, row_h - 8, fill=tok["tint"], stroke=tok["border"], stroke_width=1.0, rx=4)
        c.text(bx + (badge_w - 6) / 2.0, ry + row_h / 2.0, step_tag, size=9.6, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    c.line(bar_x0, rows_y1 + 4, bar_x1 + 6, rows_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text(tx + 4, rows_y1 + 17, "线性标尺（基线 1,000,000 h = 100%）", size=9.6, fill=PALETTE["ink_3"])

    # ---------------- Bottom Panel (b): DNSMOS Threshold Knee Curve ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) S5 DNSMOS 阈值误杀拐点：τ_dns > 3.5 边际降噪微弱，却重创情感与副语言留存",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    chart_w = bw0 * 0.66
    side_x = bx0 + chart_w + 18.0
    side_w = bw0 - chart_w - 18.0

    gx0 = bx0 + 62.0
    gx1 = bx0 + chart_w - 14.0
    gy_top = by0 + 26.0
    gy_bot = by0 + bh0 - 46.0
    x_min, x_max = 2.0, 4.2

    def mx(v: float) -> float:
        return gx0 + (v - x_min) / (x_max - x_min) * (gx1 - gx0)

    def my(pct: float) -> float:
        return gy_bot - (pct / 100.0) * (gy_bot - gy_top)

    c.rect(mx(2.8), gy_top, mx(3.2) - mx(2.8), gy_bot - gy_top, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.95)
    c.rect(mx(3.5), gy_top, mx(4.2) - mx(3.5), gy_bot - gy_top, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.85)

    for yv in [0, 25, 50, 75, 100]:
        yy = my(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{yv}%", size=9.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [2.0, 2.5, 3.0, 3.5, 4.0]:
        xx = mx(xv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 15, f"{xv:.1f}", size=9.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    c.rect(mx(2.74), gy_top - 22, mx(3.26) - mx(2.74), 19, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=0.9, rx=3)
    c.text(mx(3.0), gy_top - 12.5, "甜点带 2.8–3.2", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(mx(3.52), gy_top - 22, mx(4.18) - mx(3.52), 19, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=3)
    c.text(mx(3.85), gy_top - 12.5, "过严误杀区 (>3.5)", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    c.line(mx(3.0), gy_top, mx(3.0), gy_bot, stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, dash="4,3")
    c.line(mx(3.5), gy_top, mx(3.5), gy_bot, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="5,3")

    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    xs = [x_min + i * (x_max - x_min) / 88.0 for i in range(89)]
    pts_studio = [(mx(x), my(100.0 * sigmoid(-6.2 * (x - 3.92)))) for x in xs]
    pts_expr = [(mx(x), my(100.0 * sigmoid(-4.8 * (x - 3.33)))) for x in xs]
    pts_noise = [(mx(x), my(100.0 * sigmoid(-3.8 * (x - 2.30)))) for x in xs]

    svg_polyline(c, pts_studio, stroke=SEMANTIC["green"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_expr, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.5)
    svg_polyline(c, pts_noise, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, dash="6,3")

    expr_30 = 100.0 * sigmoid(-4.8 * (3.0 - 3.33))
    expr_35 = 100.0 * sigmoid(-4.8 * (3.5 - 3.33))
    noise_30 = 100.0 * sigmoid(-3.8 * (3.0 - 2.30))

    c.circle(mx(3.0), my(expr_30), 4.5, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx(3.5), my(expr_35), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx(3.0), my(noise_30), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    c.text(mx(2.42), my(94.0), "棚录朗读（均值 3.85）", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(mx(2.46), my(66.0), "情感/笑声/咳嗽副语言", size=9.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(mx(2.26), my(24.0), "噪声残余率", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    kx, ky = mx(3.52), my(expr_35) + 12
    c.rect(kx, ky, 178, 44, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=4)
    c.text(kx + 8, ky + 15, "误杀拐点 τ_dns = 3.5", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(kx + 8, ky + 32, f"情感留存跌至 {expr_35:.0f}% (-52 pp)", size=9.6, fill=PALETTE["ink_2"], mono=True)
    c.line(mx(3.5) + 4, my(expr_35) + 4, kx + 2, ky + 8, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1)

    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 44, (gy_top + gy_bot) / 2.0 - 8, "留存 /", size=9.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 44, (gy_top + gy_bot) / 2.0 + 9, "残余率", size=9.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 34, "DNSMOS OVRL 过滤阈值 τ_dns（线性标尺 2.0–4.2）", size=10.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    c.rect(side_x, by0 + 4, side_w, bh0 - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(side_x + 12, by0 + 22, "为何 DNSMOS 过严会误杀好语音？", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(side_x + 12, by0 + 35, side_x + side_w - 12, by0 + 35, stroke=PALETTE["line"], stroke_width=1.0)

    notes = [
        ("评分器偏置：", "以清晰朗读为锚点，常把气声、大笑与轻咳误判为噪声。"),
        ("边际失衡：", "τ_dns 从 3.0 提到 3.5，降噪仅 5.4 pp，却误杀超半数情感段。"),
        ("分轨处方：", "主线取 3.0，副语言专轨放宽至 2.6 并用双 ASR 守门。"),
    ]
    cy = by0 + 48
    for k_lbl, body in notes:
        c.text(side_x + 12, cy, k_lbl, size=10.2, fill=SEMANTIC["amber"]["dark"], weight=700)
        lines = wrap_text(body, side_w - 24, font_size=9.8)
        h_used = c.multiline_text(side_x + 12, cy + 14, lines, size=9.8, line_height=1.38, fill=PALETTE["ink_2"])
        cy += h_used + 28

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch12_dpo_vs_simpo.svg
#    Standard DPO length-sum bias flip (diverging cumulative log-likelihood rays)
#    vs SimPO 1/|y| mean normalization (parallel horizontal length-invariant bands)
# ---------------------------------------------------------------------------

def _draw_balance_scale(
    c: SvgCanvas,
    cx: float,
    cy: float,
    *,
    tilt_deg: float,
    left_label: str,
    right_label: str,
    left_color: str,
    right_color: str,
    verdict_text: str,
    verdict_color: str,
) -> None:
    """Draw a clean vector balance scale tilted toward the higher-reward side."""
    # Base & pillar
    base_y = cy + 32.0
    c.line(cx - 26, base_y, cx + 26, base_y, stroke=PALETTE["ink_2"], stroke_width=2.2)
    tri_d = f"M {_fmt(cx - 10)} {_fmt(base_y)} L {_fmt(cx)} {_fmt(cy - 10)} L {_fmt(cx + 10)} {_fmt(base_y)} Z"
    c.path(tri_d, fill=PALETTE["line"], stroke=PALETTE["ink_2"], stroke_width=1.2, bounds=(cx - 12, cy - 12, cx + 12, base_y))
    c.circle(cx, cy - 10, 3.6, fill=PALETTE["ink_2"], stroke="#FFFFFF", stroke_width=1.0)

    # Tilted beam (+tilt_deg sinks right side; -tilt_deg sinks left side)
    rad = math.radians(tilt_deg)
    arm = 44.0
    lx = cx - arm * math.cos(rad)
    ly = (cy - 10.0) - arm * math.sin(rad)
    rx = cx + arm * math.cos(rad)
    ry = (cy - 10.0) + arm * math.sin(rad)
    c.line(lx, ly, rx, ry, stroke=PALETTE["ink_2"], stroke_width=2.4)

    for px, py, lbl, col in ((lx, ly, left_label, left_color), (rx, ry, right_label, right_color)):
        tok = color_token(col)
        pan_y = py + 15.0
        c.line(px, py, px - 12, pan_y, stroke=PALETTE["ink_3"], stroke_width=1.0)
        c.line(px, py, px + 12, pan_y, stroke=PALETTE["ink_3"], stroke_width=1.0)
        pan_d = f"M {_fmt(px - 17)} {_fmt(pan_y)} Q {_fmt(px)} {_fmt(pan_y + 8)} {_fmt(px + 17)} {_fmt(pan_y)} Z"
        c.path(pan_d, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, bounds=(px - 18, pan_y, px + 18, pan_y + 8))
        c.text(px, py - 9.0, lbl, size=8.8, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    v_tok = color_token(verdict_color)
    c.text(cx, cy - 30.0, verdict_text, size=9.2, fill=v_tok["dark"], weight=700, anchor="middle")


def build_ch12_dpo_vs_simpo() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "DPO 长度翻号 vs SimPO 长度归一化"
    subtitle = "累计求和翻号 vs 均值归一恒定正边际"
    footer = (
        "SimPO 按 1/|y| 归一扣 γ=0.30，免 π_ref 且严格长度不变。"
    )

    len_w, len_l = 750, 375
    avg_w, avg_l = -1.10, -1.35
    ref_w, ref_l = -1.02, -1.42
    sum_w, sum_l = avg_w * len_w, avg_l * len_l
    shift_w, shift_l = (avg_w - ref_w) * len_w, (avg_l - ref_l) * len_l
    beta_dpo = 0.1
    r_dpo_w, r_dpo_l = beta_dpo * shift_w, beta_dpo * shift_l
    dpo_margin = r_dpo_w - r_dpo_l

    beta_sim = 2.0
    sim_gamma = 0.30
    r_sim_w, r_sim_l = beta_sim * (sum_w / len_w), beta_sim * (sum_l / len_l)
    sim_margin = r_sim_w - r_sim_l - sim_gamma
    sim_loss = math.log1p(math.exp(-sim_margin))

    assert abs(sum_w - (-825.00)) < 1e-9 and abs(sum_l - (-506.25)) < 1e-9
    assert abs((sum_w - sum_l) - (-318.75)) < 1e-9
    assert abs(shift_w - (-60.00)) < 1e-9 and abs(shift_l - 26.25) < 1e-9
    assert abs(dpo_margin - (-8.625)) < 1e-9
    assert abs(r_sim_w - (-2.20)) < 1e-9 and abs(r_sim_l - (-2.70)) < 1e-9
    assert abs(sim_margin - 0.2000) < 1e-9
    assert abs(sim_loss - 0.598139) < 1e-5

    col_gap = 18.0
    col_w = (avail_w - col_gap) / 2.0
    card_h = 446.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Card: Standard DPO Diverging Cumulative Rays ----------------
    lx = pad_x
    ix, iy, iw, _ = c.card(
        lx, y_cur, col_w, card_h,
        header="(a) DPO：Σ ln π_θ 长度翻号",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    plot_y = iy + 4.0
    plot_h = 284.0
    c.rect(ix, plot_y, iw, plot_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    gx0 = ix + 56.0
    gx1 = ix + iw - 18.0
    gy_top = plot_y + 20.0
    gy_bot = plot_y + plot_h - 38.0
    x_max = 800.0
    y_min_l, y_max_l = -900.0, 0.0

    def xl(tok_len: float) -> float:
        return gx0 + (tok_len / x_max) * (gx1 - gx0)

    def yl_sum(val: float) -> float:
        return gy_bot - (val - y_min_l) / (y_max_l - y_min_l) * (gy_bot - gy_top)

    # Grid & axes
    for yv in [0, -300, -600, -900]:
        yy = yl_sum(float(yv))
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["ink_2"] if yv == 0 else PALETTE["grid"], stroke_width=1.1 if yv == 0 else 0.9)
        c.text(gx0 - 7, yy, str(yv), size=8.6, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [0, 375, 750]:
        xx = xl(float(xv))
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, gy_bot + 13, str(xv), size=8.6, fill=PALETTE["ink_2"] if xv in (375, 750) else PALETTE["ink_3"], weight=700 if xv in (375, 750) else 400, anchor="middle", mono=True)

    # Crossing point where y_w cumulative falls below y_l endpoint (-506.25)
    x_cross = sum_l / avg_w  # 460.227 tok

    # Shaded red inversion wedge (x_cross .. 750)
    wedge_d = (
        f"M {_fmt(xl(x_cross))} {_fmt(yl_sum(sum_l))} "
        f"L {_fmt(xl(len_w))} {_fmt(yl_sum(sum_l))} "
        f"L {_fmt(xl(len_w))} {_fmt(yl_sum(sum_w))} Z"
    )
    c.path(wedge_d, fill=SEMANTIC["red"]["soft"], stroke="none", opacity=0.78, bounds=(xl(x_cross), yl_sum(sum_l), xl(len_w), yl_sum(sum_w)))

    # Horizontal threshold line from y_l endpoint across to x=750
    c.line(xl(len_l), yl_sum(sum_l), xl(len_w), yl_sum(sum_l), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, dash="4,3")

    # Ray y_l: (0,0) -> (375, -506.25)
    svg_polyline(c, [(xl(0), yl_sum(0)), (xl(len_l), yl_sum(sum_l))], stroke=SEMANTIC["amber"]["fg"], stroke_width=2.6)
    # Ray y_w: green before crossing (0 -> 460.2), red after crossing (460.2 -> 750)
    svg_polyline(c, [(xl(0), yl_sum(0)), (xl(x_cross), yl_sum(sum_l))], stroke=SEMANTIC["green"]["fg"], stroke_width=2.6)
    svg_polyline(c, [(xl(x_cross), yl_sum(sum_l)), (xl(len_w), yl_sum(sum_w))], stroke=SEMANTIC["red"]["fg"], stroke_width=2.8)

    # Vertical inversion drop arrow at x=750
    c.line(xl(len_w), yl_sum(sum_l) + 4, xl(len_w), yl_sum(sum_w) - 6, stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, arrow_end="red")
    c.text(xl(len_w) - 8, (yl_sum(sum_l) + yl_sum(sum_w)) / 2.0, "−318.8", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

    # Key points
    c.circle(xl(len_l), yl_sum(sum_l), 4.8, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(xl(x_cross), yl_sum(sum_l), 4.6, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["fg"], stroke_width=2.0)
    c.circle(xl(len_w), yl_sum(sum_w), 5.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    # Direct clean curve & point labels
    c.text(xl(250), yl_sum(-180), "y_w (−1.10)", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")
    c.text(xl(135), yl_sum(-350), "y_l (−1.35)", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start")
    c.text(xl(len_l) - 8, yl_sum(sum_l) + 16, "−506.3", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end", mono=True)
    c.text(xl(x_cross) + 6, yl_sum(sum_l) - 12, "翻号 460", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(xl(len_w) - 10, yl_sum(sum_w) + 2, "−825.0", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

    # Axis lines & titles
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((gx0 + gx1) / 2.0, gy_bot + 29, "|y| (tok)", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
    c.text(gx0 - 30, (gy_top + gy_bot) / 2.0, "Σlnπ", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # Bottom row: Tilted balance scale + compact verdict box
    bot_y = plot_y + plot_h + 10.0
    bot_h = 96.0
    scale_w = 172.0
    c.rect(ix, bot_y, scale_w, bot_h, fill=PALETTE["panel"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=6)
    _draw_balance_scale(
        c, ix + scale_w / 2.0, bot_y + 52.0,
        tilt_deg=15.0,
        left_label="−6.0", right_label="+2.6",
        left_color="red", right_color="amber",
        verdict_text="✗ 判反", verdict_color="red",
    )

    vx = ix + scale_w + 10.0
    vw = iw - scale_w - 10.0
    c.rect(vx, bot_y, vw, bot_h, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, rx=6)
    c.text(vx + 14, bot_y + 30, "✗ Δ_DPO = −8.625", size=11.0, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(vx + 14, bot_y + 58, "反罚长优 · 需 π_ref", size=9.5, fill=PALETTE["ink_2"], weight=600)

    # ---------------- Right Card: SimPO Horizontal Parallel Invariance ----------------
    rx = pad_x + col_w + col_gap
    ix2, iy2, iw2, _ = c.card(
        rx, y_cur, col_w, card_h,
        header="(b) SimPO：均值归一不变",
        color="green", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    c.rect(ix2, plot_y, iw2, plot_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    rx0 = ix2 + 56.0
    rx1 = ix2 + iw2 - 18.0
    y_min_r, y_max_r = -3.15, -1.75

    def xr(tok_len: float) -> float:
        return rx0 + (tok_len / x_max) * (rx1 - rx0)

    def yr_sim(val: float) -> float:
        return gy_bot - (val - y_min_r) / (y_max_r - y_min_r) * (gy_bot - gy_top)

    # Grid & axes
    for yv in [-3.0, -2.7, -2.2, -1.8]:
        yy = yr_sim(yv)
        c.line(rx0, yy, rx1, yy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(rx0 - 7, yy, f"{yv:.1f}", size=8.6, fill=PALETTE["ink_2"] if yv in (-2.7, -2.2) else PALETTE["ink_3"], weight=700 if yv in (-2.7, -2.2) else 400, anchor="end", mono=True)
    for xv in [0, 160, 375, 750]:
        xx = xr(float(xv))
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, gy_bot + 13, str(xv), size=8.6, fill=PALETTE["ink_2"] if xv in (160, 375, 750) else PALETTE["ink_3"], weight=700 if xv in (160, 375, 750) else 400, anchor="middle", mono=True)

    # Shaded margin bands between y_l (-2.70) and y_w (-2.20)
    band_x0, band_x1 = xr(60), xr(760)
    # Target margin gamma = 0.30 band: -2.70 .. -2.40
    c.rect(band_x0, yr_sim(-2.40), band_x1 - band_x0, yr_sim(-2.70) - yr_sim(-2.40), fill=SEMANTIC["indigo"]["tint"], stroke="none", opacity=0.92)
    c.line(band_x0, yr_sim(-2.40), band_x1, yr_sim(-2.40), stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")
    # Green net safety band Delta = +0.20: -2.40 .. -2.20
    c.rect(band_x0, yr_sim(-2.20), band_x1 - band_x0, yr_sim(-2.40) - yr_sim(-2.20), fill=SEMANTIC["green"]["soft"], stroke="none", opacity=0.88)

    # Parallel horizontal lines
    c.line(xr(60), yr_sim(r_sim_w), xr(len_w), yr_sim(r_sim_w), stroke=SEMANTIC["green"]["fg"], stroke_width=2.8)
    c.line(xr(60), yr_sim(r_sim_l), xr(len_l), yr_sim(r_sim_l), stroke=SEMANTIC["amber"]["fg"], stroke_width=2.8)
    c.line(xr(len_l), yr_sim(r_sim_l), xr(len_w), yr_sim(r_sim_l), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="5,3")

    # Nodes for 160/80 and 750/375 pairs
    c.circle(xr(160), yr_sim(r_sim_w), 4.2, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["fg"], stroke_width=2.0)
    c.circle(xr(len_w), yr_sim(r_sim_w), 5.2, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(xr(80), yr_sim(r_sim_l), 4.2, fill=PALETTE["surface"], stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0)
    c.circle(xr(len_l), yr_sim(r_sim_l), 5.2, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    # Equal-height invariant arrows at two lengths (160/80 vs 750/375)
    for ax_tok, lbl_d in ((210, ""), (590, "Δ=+0.20")):
        axx = xr(float(ax_tok))
        c.line(axx, yr_sim(-2.40) - 2, axx, yr_sim(-2.20) + 3, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_start="green", arrow_end="green")
        if lbl_d:
            c.text(axx + 7, yr_sim(-2.30), lbl_d, size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start", mono=True)

    # Total gap +0.50 & gamma=0.30
    c.line(xr(460), yr_sim(-2.70) - 2, xr(460), yr_sim(-2.20) + 3, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, dash="2,2")
    c.text(xr(310), yr_sim(-2.55), "γ=0.30", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(xr(468), yr_sim(-2.55), "+0.50", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="start", mono=True)

    # Direct line labels
    c.text(xr(405), yr_sim(r_sim_w) - 15, "y_w −2.20 (均−1.10)", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(xr(405), yr_sim(r_sim_l) + 16, "y_l −2.70 (均−1.35)", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # Axis lines & titles
    c.line(rx0, gy_top - 4, rx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(rx0, gy_bot, rx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((rx0 + rx1) / 2.0, gy_bot + 29, "|y| (tok)", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
    c.text(rx0 - 30, (gy_top + gy_bot) / 2.0, "r", size=9.4, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # Bottom row: Corrected balance scale + compact verdict box
    c.rect(ix2, bot_y, scale_w, bot_h, fill=PALETTE["panel"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=6)
    _draw_balance_scale(
        c, ix2 + scale_w / 2.0, bot_y + 52.0,
        tilt_deg=-13.0,
        left_label="−2.2", right_label="−2.7",
        left_color="green", right_color="amber",
        verdict_text="✓ 判对", verdict_color="green",
    )

    vx2 = ix2 + scale_w + 10.0
    c.rect(vx2, bot_y, vw, bot_h, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=6)
    c.text(vx2 + 14, bot_y + 30, "✓ Δ_SimPO = +0.20", size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(vx2 + 14, bot_y + 58, "各长恒等 · 免 π_ref", size=9.5, fill=PALETTE["ink_2"], weight=600)

    c.draw_footer(footer, y_cur + card_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch13_grpo_diffro.svg
#    3-panel RL loop: (a) GRPO G=4 group relative advantage, (b) 1±ε clip window,
#    (c) DiffRO Gumbel-ST straight-through gradient bypass + FlowTTS-GRPO/DiffusionNFT
# ---------------------------------------------------------------------------

def build_ch13_grpo_diffro() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "音频在线强化学习三核心机制：GRPO 组相对优势、概率比裁剪窗与 DiffRO 直通梯度"
    subtitle = "三面板打通零 Critic 组相对优势（G=4）、1 ± ε 裁剪安全窗，以及 Gumbel-ST 梯度旁路与连续流路线"
    footer = (
        "路线分工：黑盒指标用 GRPO 与 1±ε 裁剪；可微奖励器用 DiffRO 直通梯度；连续流模型选 FlowTTS-GRPO 或 DiffusionNFT。"
    )

    col_gap = 16.0
    col_w = (avail_w - 2 * col_gap) / 3.0
    card_h = 486.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Panel (a): GRPO G=4 Group Relative Advantage ----------------
    c1x = pad_x
    ix1, iy1, iw1, _ = c.card(
        c1x, y_cur, col_w, card_h,
        header="(a) GRPO 组采样（G=4 · 零 Critic）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c1x + col_w / 2.0, iy1 + 9, "A_j = (r_j − μ_R) / σ_R  (ddof=0)", size=10.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    c.rect(ix1, iy1 + 24, iw1, 25, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.0, rx=4)
    c.text(ix1 + iw1 / 2.0, iy1 + 36.5, "μ_R = 0.60 · σ_R = 0.374 · 省 45% 显存", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    p1_y = iy1 + 58
    p1_h = 212.0
    c.rect(ix1, p1_y, iw1, p1_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    ax_l = ix1 + 88.0
    ax_r = ix1 + iw1 - 14.0
    a_min, a_max = -2.0, 1.8

    def xa(v: float) -> float:
        return ax_l + (v - a_min) / (a_max - a_min) * (ax_r - ax_l)

    y_g0 = p1_y + 18.0
    y_g1 = p1_y + p1_h - 36.0
    for tk in [-1.6, -0.8, 0.0, 0.8, 1.6]:
        xx = xa(tk)
        is_zero = abs(tk) < 1e-6
        c.line(xx, y_g0, xx, y_g1, stroke=PALETTE["ink_2"] if is_zero else PALETTE["grid"], stroke_width=1.3 if is_zero else 0.9)
        c.text(xx, y_g1 + 13, f"{tk:+.1f}" if tk != 0 else "0", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    mu_r = 0.60
    sd_r = math.sqrt(0.14)
    grpo_rows = [
        ("y1 (r=1.0)", (1.0 - mu_r) / sd_r, "green"),
        ("y2 (r=0.8)", (0.8 - mu_r) / sd_r, "teal"),
        ("y3 (r=0.6)", (0.6 - mu_r) / sd_r, "slate"),
        ("y4 (r=0.0)", (0.0 - mu_r) / sd_r, "red"),
    ]
    assert abs(sum(v for _, v, _ in grpo_rows)) < 1e-9

    x0 = xa(0.0)
    r_step = (y_g1 - y_g0) / 4.0
    for idx, (lbl, adv, col) in enumerate(grpo_rows):
        cy_r = y_g0 + (idx + 0.5) * r_step
        tok = color_token(col)
        c.text(ax_l - 8, cy_r, lbl, size=9.6, fill=tok["dark"], weight=700, anchor="end", mono=True)
        if abs(adv) < 1e-3:
            c.circle(x0, cy_r, 4.2, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(x0 + 8, cy_r, "0.00 (中性)", size=9.5, fill=tok["dark"], weight=700, mono=True)
        elif adv > 0:
            bw = xa(adv) - x0
            c.rect(x0, cy_r - 10, bw, 20, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=3)
            c.text(x0 + bw + 5, cy_r, f"{adv:+.2f}", size=9.5, fill=tok["dark"], weight=700, mono=True)
        else:
            bw = x0 - xa(adv)
            c.rect(xa(adv), cy_r - 10, bw, 20, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=3)
            c.text(xa(adv) + bw / 2.0, cy_r, f"{adv:+.2f}", size=9.5, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    c.text((ax_l + ax_r) / 2.0, y_g1 + 27, "标准化组优势 A_j（零和 Σ A_j = 0）", size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    b_a = [
        "零 Critic：同提示均值作基线，省 40–50% 显存。",
        "防零方差坍塌：组内全对/全错则梯度归零，须动态过滤。",
    ]
    cy = p1_y + p1_h + 14
    for item in b_a:
        lines = wrap_text(f"• {item}", iw1, font_size=9.8)
        cy += c.multiline_text(ix1, cy, lines, size=9.8, line_height=1.40, fill=PALETTE["ink_2"]) + 10
    svg_badge(c, c1x + col_w / 2.0, y_cur + card_h - 18, "黑盒可验证奖励 · 免价值网络", color="teal", font_size=9.8, anchor="middle", mono=False)

    # ---------------- Panel (b): 1±ε Probability Ratio Clip Window ----------------
    c2x = pad_x + col_w + col_gap
    ix2, iy2, iw2, _ = c.card(
        c2x, y_cur, col_w, card_h,
        header="(b) 1 ± ε 概率比裁剪安全窗（ε = 0.20）",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c2x + col_w / 2.0, iy2 + 9, "min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)", size=10.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(ix2, iy2 + 24, iw2, 25, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=4)
    c.text(ix2 + iw2 / 2.0, iy2 + 36.5, "信任域 ρ ∈ [0.80, 1.20] · 防单步拉崩", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    p2_y = iy2 + 58
    p2_h = 212.0
    c.rect(ix2, p2_y, iw2, p2_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    gx0 = ix2 + 48.0
    gx1 = ix2 + iw2 - 14.0
    gy_top = p2_y + 18.0
    gy_bot = p2_y + p2_h - 36.0
    rho_min, rho_max = 0.4, 1.6
    lv_min, lv_max = -1.6, 1.6

    def xr(rho: float) -> float:
        return gx0 + (rho - rho_min) / (rho_max - rho_min) * (gx1 - gx0)

    def yl(val: float) -> float:
        return gy_bot - (val - lv_min) / (lv_max - lv_min) * (gy_bot - gy_top)

    c.rect(xr(0.8), gy_top, xr(1.2) - xr(0.8), gy_bot - gy_top, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.95)
    c.line(xr(0.8), gy_top, xr(0.8), gy_bot, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")
    c.line(xr(1.2), gy_top, xr(1.2), gy_bot, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")

    for yv in [-1.2, 0.0, 1.2]:
        yy = yl(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["ink_3"] if abs(yv) < 1e-6 else PALETTE["grid"], stroke_width=1.0 if abs(yv) < 1e-6 else 0.85)
        c.text(gx0 - 6, yy, f"{yv:+.1f}" if yv != 0 else "0", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [0.4, 0.8, 1.0, 1.2, 1.6]:
        xx = xr(xv)
        c.text(xx, gy_bot + 13, f"{xv:.1f}", size=9.5, fill=SEMANTIC["indigo"]["dark"] if xv in (0.8, 1.2) else PALETTE["ink_3"], weight=700 if xv in (0.8, 1.2) else 400, anchor="middle", mono=True)

    rhos = [rho_min + i * (rho_max - rho_min) / 60.0 for i in range(61)]
    pts_pos = [(xr(r), yl(min(r, max(0.8, min(1.2, r))))) for r in rhos]
    pts_neg = [(xr(r), yl(min(-r, -max(0.8, min(1.2, r))))) for r in rhos]
    svg_polyline(c, pts_pos, stroke=SEMANTIC["green"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_neg, stroke=SEMANTIC["red"]["fg"], stroke_width=2.2, dash="6,3")

    c.circle(xr(1.105), yl(1.105), 3.8, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(xr(1.284), yl(1.20), 4.2, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(xr(0.741), yl(-0.80), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    c.text(xr(1.38), yl(1.42), "A>0 上裁剪", size=9.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(xr(1.38), yl(0.92), "导数=0", size=9.5, fill=SEMANTIC["amber"]["dark"], weight=600, anchor="middle")
    c.text(xr(0.62), yl(-0.54), "A<0 下裁剪", size=9.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(xr(0.62), yl(-1.08), "导数=0", size=9.5, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")
    c.text(xr(1.00), yl(0.28), "安全窗", size=9.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.line(gx0, gy_top - 2, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.1)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text((gx0 + gx1) / 2.0, gy_bot + 27, "比率 ρ = π_θ / π_old（0.8–1.2）", size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    b_b = [
        "硬截断：ρ 超出 [0.8, 1.2] 后锁平导数，防离策略发散。",
        "升级：DAPO 放宽上界至 1.28，SAPO 软门控消死区。",
    ]
    cy = p2_y + p2_h + 14
    for item in b_b:
        lines = wrap_text(f"• {item}", iw2, font_size=9.8)
        cy += c.multiline_text(ix2, cy, lines, size=9.8, line_height=1.40, fill=PALETTE["ink_2"]) + 10
    svg_badge(c, c2x + col_w / 2.0, y_cur + card_h - 18, "离策略安全护栏 · DAPO/SAPO", color="indigo", font_size=9.8, anchor="middle", mono=False)

    # ---------------- Panel (c): DiffRO Gumbel-ST Bypass & Audio-Native Continuous Routes ----------------
    c3x = pad_x + 2 * (col_w + col_gap)
    ix3, iy3, iw3, _ = c.card(
        c3x, y_cur, col_w, card_h,
        header="(c) DiffRO 直通梯度 & 连续流路线",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c3x + col_w / 2.0, iy3 + 9, "y_ST = y_hard + y_soft − sg(y_soft)", size=10.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    d3_y = iy3 + 24
    d3_h = 196.0
    c.rect(ix3, d3_y, iw3, d3_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    bx_m = ix3 + 10.0
    bw_m = iw3 * 0.56
    b1 = (d3_y + 12, 40, "① 策略 π_θ 输出 logits", "teal")
    b2 = (d3_y + 76, 42, "② 硬采样 y_hard（不可微）", "red")
    b3 = (d3_y + 142, 40, "③ 冻结 MTR (ASR/情感)", "indigo")

    for by_i, bh_i, txt_i, col_i in (b1, b2, b3):
        tok = color_token(col_i)
        c.rect(bx_m, by_i, bw_m, bh_i, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.25, rx=5)
        lines_b = wrap_text(txt_i, bw_m - 12, font_size=9.6, bold=True)
        c.multiline_text(bx_m + bw_m / 2.0, by_i + bh_i / 2.0, lines_b, size=9.6, line_height=1.28, fill=tok["dark"], weight=700, anchor="middle", v_align="middle")

    xm = bx_m + bw_m / 2.0
    c.line(xm, d3_y + 52, xm, d3_y + 74, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")
    c.line(xm, d3_y + 118, xm, d3_y + 140, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")
    c.text(xm + 6, d3_y + 63, "硬采样", size=9.5, fill=PALETTE["ink_3"], anchor="start")
    c.text(xm + 6, d3_y + 129, "免声码器", size=9.5, fill=PALETTE["ink_3"], anchor="start")

    rx_lane = ix3 + iw3 - 22.0
    y_bot_mid = d3_y + 162.0
    y_top_mid = d3_y + 32.0
    bypass_d = f"M {_fmt(bx_m + bw_m)} {_fmt(y_bot_mid)} L {_fmt(rx_lane)} {_fmt(y_bot_mid)} L {_fmt(rx_lane)} {_fmt(y_top_mid)} L {_fmt(bx_m + bw_m + 3)} {_fmt(y_top_mid)}"
    c.path(bypass_d, fill="none", stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2, dash="5,3", arrow_end="amber", bounds=(bx_m + bw_m, y_top_mid, rx_lane, y_bot_mid))

    pill_x = bx_m + bw_m + 8.0
    pill_w = iw3 - bw_m - 18.0
    c.rect(pill_x, d3_y + 68, pill_w, 58, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.1, rx=4)
    c.text(pill_x + pill_w / 2.0, d3_y + 82, "Gumbel-ST", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(pill_x + pill_w / 2.0, d3_y + 98, "直通旁路", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(pill_x + pill_w / 2.0, d3_y + 114, "T_g=0.5–1", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    anc_y = d3_y + d3_h + 12.0
    anc_h = 166.0
    c.rect(ix3, anc_y, iw3, anc_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
    c.rect(ix3 + 1, anc_y + 1, iw3 - 2, 25, fill=SEMANTIC["green"]["soft"], stroke="none", rx=5)
    c.text(ix3 + iw3 / 2.0, anc_y + 13.5, "连续流 / 扩散音频 RL 路线", size=10.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.text(ix3 + 10, anc_y + 40, "• FlowTTS-GRPO（ODE → SDE）：", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700)
    l_flow = wrap_text("改写为反向 SDE 注入微噪，换取步级对数似然与组探索。", iw3 - 20, font_size=9.6)
    h_f = c.multiline_text(ix3 + 10, anc_y + 53, l_flow, size=9.6, line_height=1.36, fill=PALETTE["ink_2"])

    y_nft = anc_y + 70 + h_f
    c.text(ix3 + 10, y_nft, "• DiffusionNFT（前向加噪微调）：", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=700)
    l_nft = wrap_text("免反向轨迹似然，直接在速度场做正负样本偏好优化。", iw3 - 20, font_size=9.6)
    c.multiline_text(ix3 + 10, y_nft + 13, l_nft, size=9.6, line_height=1.36, fill=PALETTE["ink_2"])

    svg_badge(c, c3x + col_w / 2.0, y_cur + card_h - 18, "可微旁路 + 连续流原生扩展", color="amber", font_size=9.8, anchor="middle", mono=False)

    c.draw_footer(footer, y_cur + card_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch14_chunk_snake_cliff.svg
#    Top: Chunk streaming latency snowball (RTF=1.05 vs RTF=0.70, linear time)
#    Bottom: BigVGAN Snake activation x + (1/a)sin^2(ax) high-freq quant cliff
# ---------------------------------------------------------------------------

def build_ch14_chunk_snake_cliff() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "流式分块延迟雪球（RTF = 1.05 vs 0.70）与 BigVGAN Snake 量化悬崖"
    subtitle = "上栏展示 RTF 仅超 1.00 五个百分点如何滚出断音雪球；下栏揭示 Snake 周期激活高频放大机制，阐明声码器必须守住 FP16 红线"
    footer = (
        "生产红线：流式推理须留足 RTF ≤ 0.70 缓冲裕度；异构量化须让声码器守住 FP16，仅对 LLM 主干深度压位宽。"
    )

    top_h = 264.0
    bot_h = 294.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Streaming Chunk Latency Snowball ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 流式分块排队滞后雪球（帧移 D_hop = 80 ms · 严格线性时间轴 0–2.0 s / 25 块）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    # Left: cumulative backlog line chart (k = 0..25); Right: 4-chunk Gantt comparison
    left_w = tw * 0.56
    right_x = tx + left_w + 18.0
    right_w = tw - left_w - 18.0

    gx0 = tx + 54.0
    gx1 = tx + left_w - 14.0
    gy_top = ty + 20.0
    gy_bot = ty + th - 42.0
    k_max = 25.0
    lag_max = 110.0  # ms

    def xk(k: float) -> float:
        return gx0 + (k / k_max) * (gx1 - gx0)

    def ylag(ms: float) -> float:
        return gy_bot - (ms / lag_max) * (gy_bot - gy_top)

    # Grid lines
    for yv in [0, 20, 40, 60, 80, 100]:
        yy = ylag(yv)
        is_stall = (yv == 80)
        c.line(gx0, yy, gx1, yy, stroke=SEMANTIC["red"]["fg"] if is_stall else PALETTE["grid"], stroke_width=1.4 if is_stall else 0.9, dash="5,3" if is_stall else "")
        c.text(gx0 - 8, yy, f"{yv}", size=8.8, fill=SEMANTIC["red"]["dark"] if is_stall else PALETTE["ink_3"], weight=700 if is_stall else 400, anchor="end", mono=True)
    for kv in [0, 5, 10, 15, 20, 25]:
        xx = xk(kv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, gy_bot + 13, f"k={kv} ({kv*0.08:.1f}s)", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Stall threshold label cleanly at top-left
    c.rect(gx0 + 8, ylag(80) - 22, 190, 18, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=3)
    c.text(gx0 + 103, ylag(80) - 13, "欠载红线 = 1 块帧移 (80 ms)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Curve 1: RTF = 1.05 -> each 80ms chunk takes 84ms -> +4ms debt per chunk (exact linear)
    pts_105 = [(xk(k), ylag(4.0 * k)) for k in range(26)]
    # Curve 2: RTF = 0.70 -> each 80ms chunk takes 56ms < 80ms -> 0ms debt (exact flat zero)
    pts_070 = [(xk(k), ylag(0.0)) for k in range(26)]

    # Shaded red debt triangle
    tri_d = (
        f"M {_fmt(xk(0))} {_fmt(ylag(0))} "
        + " ".join(f"L {_fmt(px)} {_fmt(py)}" for px, py in pts_105)
        + f" L {_fmt(xk(25))} {_fmt(ylag(0))} Z"
    )
    c.path(tri_d, fill=SEMANTIC["red"]["soft"], stroke="none", opacity=0.65, bounds=(gx0, gy_top, gx1, gy_bot))
    svg_polyline(c, pts_105, stroke=SEMANTIC["red"]["fg"], stroke_width=2.5)
    svg_polyline(c, pts_070, stroke=SEMANTIC["green"]["fg"], stroke_width=2.6)

    # Highlight k=20 crossing 80ms and k=25 reaching 100ms
    c.circle(xk(20), ylag(80), 4.8, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(xk(25), ylag(100), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(xk(19.6), ylag(96), "k=20 (1.6s): 积压 +80 ms 触发断音", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    c.text(xk(16.8), ylag(36), "RTF = 1.05（每块欠 +4 ms / +5%）", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(xk(13.0), ylag(11), "RTF = 0.70（每块富余 24 ms · 稳态零积压）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 - 8, "累积", size=8.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 + 7, "滞后ms", size=8.8, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 30, "流式音频块号 k 与对应播放时长（线性时间轴）", size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right mini Gantt: first 4 chunks (0..360 ms linear)
    c.rect(right_x, ty + 4, right_w, th - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(right_x + 12, ty + 20, "前 4 块真实排程显微对比（0–360 ms 线性刻度）", size=10.2, fill=SEMANTIC["teal"]["dark"], weight=700)

    gx_a0 = right_x + 14.0
    gx_a1 = right_x + right_w - 14.0
    t_gmax = 360.0

    def xg(ms: float) -> float:
        return gx_a0 + (ms / t_gmax) * (gx_a1 - gx_a0)

    # Deadline ticks every 80ms
    g_y0, g_y1 = ty + 36.0, ty + th - 48.0
    for dt in [0, 80, 160, 240, 320]:
        xx = xg(dt)
        c.line(xx, g_y0, xx, g_y1, stroke=PALETTE["line_strong"], stroke_width=1.0, dash="3,3")
        c.text(xx, g_y1 + 12, f"{dt}ms", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Track 1: RTF = 0.70 (56ms per 80ms slot -> 24ms idle gap!)
    r1_y = ty + 50.0
    c.text(gx_a0, r1_y - 10, "✓ RTF = 0.70（每块 56 ms，余 24 ms 弹性留白）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700)
    for k in range(4):
        s_t = k * 80.0
        c.rect(xg(s_t), r1_y, xg(s_t + 56.0) - xg(s_t), 24, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=3)
        c.text((xg(s_t) + xg(s_t + 56.0)) / 2.0, r1_y + 12, f"块{k+1}", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
        c.rect(xg(s_t + 56.0), r1_y + 3, xg(s_t + 80.0) - xg(s_t + 56.0), 18, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.7, dash="2,2", rx=2)

    # Track 2: RTF = 1.05 (84ms continuous back-to-back -> pushes past 80, 160, 240, 320 by +4, +8, +12, +16)
    r2_y = ty + 114.0
    c.text(gx_a0, r2_y - 10, "✗ RTF = 1.05（每块 84 ms，背靠背挤占下一死线）", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700)
    for k in range(4):
        s_t = k * 84.0
        e_t = (k + 1) * 84.0
        c.rect(xg(s_t), r2_y, xg(e_t) - xg(s_t), 24, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=3)
        c.text((xg(s_t) + xg(e_t)) / 2.0, r2_y + 12, f"块{k+1} (+{(k+1)*4})", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    c.text(right_x + right_w / 2.0, ty + th - 16, "虚线 = 扬声器硬播放死线（80 / 160 / 240 / 320 ms）", size=8.8, fill=PALETTE["ink_3"], anchor="middle")

    # ---------------- Bottom Panel (b): BigVGAN Snake Activation High-Freq Quant Cliff ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) BigVGAN Snake 激活 f(x) = x + (1/α)·sin²(αx) 量化噪声高频放大悬崖与异构位宽红线",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    # Left sub-chart (b1): Snake curve & amplified error pulse (a = 5, dx = 0.05)
    b1_w = bw0 * 0.56
    b2_x = bx0 + b1_w + 18.0
    b2_w = bw0 - b1_w - 18.0

    sx0 = bx0 + 54.0
    sx1 = bx0 + b1_w - 16.0
    sy_top = by0 + 20.0
    sy_bot = by0 + bh0 - 44.0
    xv_min, xv_max = -0.8, 0.8
    yv_min, yv_max = -1.0, 2.3  # holds Snake(x) [-0.8..1.0] & derivative / amplified error

    def xs_map(v: float) -> float:
        return sx0 + (v - xv_min) / (xv_max - xv_min) * (sx1 - sx0)

    def ys_map(v: float) -> float:
        return sy_bot - (v - yv_min) / (yv_max - yv_min) * (sy_bot - sy_top)

    # Grid lines
    for yv in [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
        yy = ys_map(yv)
        c.line(sx0, yy, sx1, yy, stroke=PALETTE["ink_3"] if abs(yv) < 1e-6 else PALETTE["grid"], stroke_width=1.0 if abs(yv) < 1e-6 else 0.85)
        c.text(sx0 - 7, yy, f"{yv:.1f}", size=8.6, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        xx = xs_map(xv)
        c.line(xx, sy_top, xx, sy_bot, stroke=PALETTE["grid"], stroke_width=0.85)
        c.text(xx, sy_bot + 13, f"{xv:+.1f}" if xv != 0 else "0.0", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    a_param = 5.0
    xs_arr = [xv_min + i * (xv_max - xv_min) / 140.0 for i in range(141)]
    # Snake_5(x) = x + (1/5)*sin^2(5x)
    pts_snake = [(xs_map(x), ys_map(x + (1.0 / a_param) * (math.sin(a_param * x) ** 2))) for x in xs_arr]
    # Derivative f'(x) = 1 + sin(10x) in [0, 2] (exact slope amplification)
    pts_deriv = [(xs_map(x), ys_map(1.0 + math.sin(2.0 * a_param * x))) for x in xs_arr]
    # Quantized INT4 harmonic distortion error magnified 10x for clear visibility:
    # delta_f = Snake(x + 0.05) - Snake(x) - 0.05 (nonlinear high-freq distortion), scaled 10x + baseline 0
    dx_int4 = 0.05
    pts_err = [
        (
            xs_map(x),
            ys_map(
                10.0 * (
                    ((x + dx_int4) + (1.0 / a_param) * math.sin(a_param * (x + dx_int4)) ** 2)
                    - (x + (1.0 / a_param) * math.sin(a_param * x) ** 2)
                    - dx_int4
                )
            ),
        )
        for x in xs_arr
    ]

    svg_polyline(c, pts_deriv, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7, dash="5,3")
    svg_polyline(c, pts_snake, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_err, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1)

    # Legend pills inside upper-left and lower-right clean zones
    c.rect(sx0 + 8, sy_top + 2, 248, 42, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4, opacity=0.94)
    c.line(sx0 + 16, sy_top + 14, sx0 + 34, sy_top + 14, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.3)
    c.text(sx0 + 40, sy_top + 14, "Snake(x), α=5", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)
    c.line(sx0 + 134, sy_top + 14, sx0 + 152, sy_top + 14, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="4,2")
    c.text(sx0 + 158, sy_top + 14, "导数 1+sin(10x)", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(sx0 + 16, sy_top + 32, sx0 + 34, sy_top + 32, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1)
    c.text(sx0 + 40, sy_top + 32, "INT4 二倍频杂散 (10×放大, δx=0.05)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)

    # Callout box for phase shift math in lower-right
    c.rect(sx1 - 204, sy_bot - 44, 198, 38, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(sx1 - 196, sy_bot - 31, "2α·δx = 0.50 rad (≈28.6° 相偏)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(sx1 - 196, sy_bot - 15, "二阶导 2α·cos(2αx) 随 α 线性暴涨", size=8.8, fill=PALETTE["ink_2"])

    c.line(sx0, sy_top - 4, sx0, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(sx0, sy_bot, sx1 + 4, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((sx0 + sx1) / 2.0, sy_bot + 30, "激活输入 x（INT4 仅 15 级台阶，微小舍入被高频周期调制为金属杂散）", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right sub-panel (b2): Heterogeneous Subsystem Precision Redline Comparison
    c.rect(b2_x, by0 + 4, b2_w, bh0 - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(b2_x + 12, by0 + 22, "全模态三子系统异构量化红线", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700)
    c.line(b2_x + 12, by0 + 34, b2_x + b2_w - 12, by0 + 34, stroke=PALETTE["line"], stroke_width=0.9)

    subsystems = [
        (
            "① Thinker LLM 主干（权重占比 ~88%）",
            "可用 INT4 / 1.6-bit 三值",
            "参数高冗余且输出离散词表；需加测副语言探针防词义盲点。",
            "green",
        ),
        (
            "② 音频编码器 / Talker（权重占比 ~8%）",
            "守住 INT8 / W4A8",
            "连续梅尔谱动态范围大，压至 W4A4 擦音误差飙升 +16.8 dB。",
            "amber",
        ),
        (
            "③ 声码器 / Codec 解码端（仅占 1%–6%）",
            "必须守住 FP16 红线!",
            "Snake 高频放大 + 转置卷积棋盘混叠；全 INT4 令 SI-SDR 34.7→7.4 dB、PESQ −0.67。",
            "red",
        ),
    ]
    sy_c = by0 + 44.0
    for s_name, s_badge, s_desc, s_col in subsystems:
        tok = color_token(s_col)
        c.rect(b2_x + 10, sy_c, b2_w - 20, 62, fill=tok["tint"], stroke=tok["border"], stroke_width=1.2, rx=5)
        c.text(b2_x + 18, sy_c + 15, s_name, size=9.6, fill=tok["dark"], weight=700)
        svg_badge(c, b2_x + b2_w - 18, sy_c + 15, s_badge, color=s_col, font_size=8.8, anchor="end", mono=False)
        d_lines = wrap_text(s_desc, b2_w - 36, font_size=9.0)
        c.multiline_text(b2_x + 18, sy_c + 28, d_lines, size=9.0, line_height=1.35, fill=PALETTE["ink_2"])
        sy_c += 68.0

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="red")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch15_sim_sphere_bias.svg
#    Unit hypersphere geometry: e_orig, e_rec, e_gen angle & SIM-r coloration bias
# ---------------------------------------------------------------------------

def build_ch15_sim_sphere_bias() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "单位超球面说话人向量几何：Codec 染色偏置为何导致 SIM-r 虚高反超 SIM-o"
    subtitle = "左栏为球面截面示意（正交维 v1 指向纸外），展示 e_ref、e_resyn 与 e_gen 的染色偏转；右栏对照高保真编解码器 A 与强染色编解码器 B 的严格线性排名反转"
    footer = (
        "评测红线：同源 Codec 染色为 SIM-r 凭空注入 +β_col² 红利，跨模型音色排名必须唯一采用对齐原始真值的 SIM-o。"
    )

    # Ch15 §15.3.3 exact 3D orthogonal subspace example:
    # Codec A (high fidelity): alpha=0.96, gamma=0.80, eta=0.55, beta=0.08
    #   SIM-o(A) = 0.8213, SIM-r(A) = 0.8252
    # Codec B (strong coloration): alpha=0.70, gamma=0.65, eta=0.50, beta=0.72
    #   SIM-o(B) = 0.5956, SIM-r(B) = 0.8883 (flips rank by +0.063!)
    def sim_metrics(alpha: float, gamma: float, eta: float, beta: float) -> tuple[float, float]:
        n_rec = math.hypot(alpha, beta)
        n_gen = math.sqrt(gamma**2 + eta**2 + beta**2)
        return gamma / n_gen, (alpha * gamma + beta**2) / (n_rec * n_gen)

    sim_o_a, sim_r_a = sim_metrics(0.96, 0.80, 0.55, 0.08)
    sim_o_b, sim_r_b = sim_metrics(0.70, 0.65, 0.50, 0.72)
    assert abs(sim_o_a - 0.8213) < 1e-3 and abs(sim_r_a - 0.8252) < 1e-3
    assert abs(sim_o_b - 0.5956) < 1e-3 and abs(sim_r_b - 0.8883) < 1e-3

    # Exact angles for Codec B in 3D:
    # theta_o = arccos(0.5956) = 53.44 deg
    # theta_r = arccos(0.8883) = 27.34 deg
    # angle(e_orig, e_rec) = arccos(0.70 / sqrt(0.70^2 + 0.72^2)) = 45.81 deg
    # Plot e_orig at 90 deg (+u_s), e_rec at 90 - 45.8 = 44.2 deg, and e_gen at 90 - 53.4 = 36.6 deg
    # (showing the 2D principal slice + out-of-plane content axis v_1 noted clearly, so visual angle
    #  between e_orig & e_gen is large while e_rec & e_gen are tightly clustered toward +c!)
    card_h = 446.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    gap = 18.0
    left_w = avail_w * 0.51
    right_w = avail_w - left_w - gap

    # ---------------- Left Card: Unit Hypersphere Geometry ----------------
    ix1, iy1, iw1, ih1 = c.card(
        pad_x, y_cur, left_w, card_h,
        header="(a) 球面截面示意（正交维 v1 指向纸外 · u_s = 真音色 / c = Codec 染色）",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.0,
    )

    # Sphere center positioned cleanly in lower-left so quadrant I has wide breathing room
    cx = ix1 + 66.0
    cy = iy1 + ih1 - 80.0
    R = 210.0

    # Faint full-circle reference arc (quadrant I + slight margin)
    c.path(
        _arc_path(cx, cy, R, -10, 102, sweep=0),
        fill="none", stroke=PALETTE["line_strong"], stroke_width=1.4, dash="5,4",
        bounds=(cx - 46, cy - R - 10, cx + R + 10, cy + 46),
    )
    # Soft filled quarter disk tint
    q_d = f"M {_fmt(cx)} {_fmt(cy)} L {_fmt(cx + R)} {_fmt(cy)} A {_fmt(R)} {_fmt(R)} 0 0 0 {_fmt(cx)} {_fmt(cy - R)} Z"
    c.path(q_d, fill=PALETTE["panel"], stroke="none", opacity=0.75, bounds=(cx, cy - R, cx + R, cy))

    # Orthogonal Axes: +u_s (North = True Speaker), +c (East = Codec Coloration)
    c.line(cx - 20, cy, cx + R + 52, cy, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    c.line(cx, cy + 20, cx, cy - R - 24, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="ink")
    c.text(cx + 10, cy - R - 26, "u_s（真实说话人音色轴）", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")
    c.text(cx + R + 52, cy + 16, "c（Codec 染色失真轴）", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    c.text(cx - 8, cy + 15, "O", size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="end", mono=True)

    # Helper to convert angle (deg from +c axis) to (x, y) on radius r
    def polar(deg: float, rad: float) -> tuple[float, float]:
        a = math.radians(deg)
        return (cx + rad * math.cos(a), cy - rad * math.sin(a))

    # Vector angles:
    # e_orig at 90 deg (pure true speaker u_s)
    # e_rec  at 44.2 deg (pulled east by beta_col=0.72)
    # e_gen  at 24.5 deg (true speaker weaker + same beta_col=0.72 + content spread)
    ang_orig = 90.0
    ang_rec = 44.2
    ang_gen = 24.5

    # Angle sector arcs at cleanly separated radii
    c.path(_arc_path(cx, cy, 72.0, ang_gen, ang_orig, sweep=0), fill="none", stroke=SEMANTIC["green"]["fg"], stroke_width=2.2, bounds=(cx, cy - 76, cx + 76, cy))
    c.path(_arc_path(cx, cy, 132.0, ang_gen, ang_rec, sweep=0), fill="none", stroke=SEMANTIC["red"]["fg"], stroke_width=2.6, bounds=(cx, cy - 136, cx + 136, cy))

    # Draw the 3 unit vectors
    vecs = [
        (ang_orig, "e_ref", "原始参考说话人", "green"),
        (ang_rec, "e_resyn", "Codec 重建参考", "amber"),
        (ang_gen, "e_gen", "同 Codec 生成语音", "red"),
    ]
    for ang, sym, _, col in vecs:
        vx, vy = polar(ang, R)
        tok = color_token(col)
        c.line(cx, cy, vx, vy, stroke=tok["fg"], stroke_width=2.8, arrow_end=col)
        c.circle(vx, vy, 5.2, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.5)

    # Curved dashed pull arrow from e_ref to e_resyn showing Codec Coloration Pull
    c.path(
        _arc_path(cx, cy, R + 10.0, ang_rec + 3.5, ang_orig - 4.0, sweep=0),
        fill="none", stroke=SEMANTIC["amber"]["fg"], stroke_width=1.5, dash="4,3",
        bounds=(cx, cy - R - 14, cx + R + 14, cy),
    )
    px_pull, py_pull = polar(67.0, R + 20.0)
    c.text(px_pull + 16, py_pull - 8, "Codec 染色将 e_resyn 向东掰弯", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start")

    # Vector tip cards cleanly aligned in open right margin (zero collision!)
    ox, oy = polar(ang_orig, R)
    c.rect(ox + 14, oy + 4, 128, 34, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=4)
    c.text(ox + 22, oy + 15, "e_ref = u_s", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(ox + 22, oy + 29, "原始真实参考", size=8.8, fill=PALETTE["ink_2"])

    rx_t, ry_t = polar(ang_rec, R)
    c.rect(rx_t + 14, ry_t - 24, 206, 36, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, rx=4)
    c.text(rx_t + 22, ry_t - 12, "e_resyn (α=0.70, β_col = 0.72)", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)
    c.text(rx_t + 22, ry_t + 3, "重编码参考已染电子味", size=8.8, fill=PALETTE["ink_2"])

    gx_t, gy_t = polar(ang_gen, R)
    c.rect(gx_t + 14, gy_t - 22, 198, 36, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(gx_t + 22, gy_t - 10, "e_gen (γ=0.65, β_col = 0.72)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(gx_t + 22, gy_t + 5, "生成语音携同源染色", size=8.8, fill=PALETTE["ink_2"])

    # Clean non-overlapping angle callout pills with short leader lines
    # 1) Green θ_o pill placed neatly inside open sector between e_orig (90) and e_rec (44.2)
    p1x, p1y = cx + 10.0, cy - 144.0
    c.rect(p1x, p1y, 126, 34, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=4, opacity=0.96)
    c.text(p1x + 8, p1y + 11, "θ_o = 53.4° (偏大)", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(p1x + 8, p1y + 25, "SIM-o = 0.596", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    a1x, a1y = polar(70.0, 72.0)
    c.line(p1x + 36, p1y + 34, a1x, a1y, stroke=SEMANTIC["green"]["fg"], stroke_width=1.0, dash="3,2")

    # 2) Red θ_r pill placed cleanly in lower open quadrant right above +c axis
    p2x, p2y = cx + 188.0, cy - 42.0
    c.rect(p2x, p2y, 152, 34, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, rx=4, opacity=0.96)
    c.text(p2x + 8, p2y + 11, "θ_r = 27.3° (夹角骤缩!)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(p2x + 8, p2y + 25, "SIM-r = 0.888 (虚高!)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    a2x, a2y = polar(33.5, 132.0)
    c.line(a2x + 3, a2y + 4, p2x + 10, p2y, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, dash="3,2")

    # Bottom caption bar inside left card
    c.rect(ix1, iy1 + ih1 - 44, iw1, 40, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.text(ix1 + 12, iy1 + ih1 - 30, "余弦点积拆解：SIM-r 分子 = α·γ + β_col²  vs  SIM-o 分子 = γ", size=9.3, fill=SEMANTIC["indigo"]["dark"], weight=700, mono=True)
    c.text(ix1 + 12, iy1 + ih1 - 14, "同源染色项 +β_col² = +0.518 令 e_resyn 与 e_gen 夹角剧缩，造成 +0.293 虚假高分", size=8.9, fill=PALETTE["ink_2"])

    # ---------------- Right Card: Strict Linear Bar Flip + Anti-Cheat Redline ----------------
    rx0 = pad_x + left_w + gap
    ix2, iy2, iw2, ih2 = c.card(
        rx0, y_cur, right_w, card_h,
        header="(b) 高保真 Codec A vs 强染色 Codec B 排名反转与防作弊红线",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.4,
    )

    # Upper bar chart (strict linear 0.00 .. 1.00)
    chart_y = iy2 + 6.0
    chart_h = 206.0
    c.rect(ix2, chart_y, iw2, chart_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.text(ix2 + 12, chart_y + 16, "严格线性余弦相似度对比（0.00 – 1.00 闭式算例）", size=9.6, fill=PALETTE["ink_2"], weight=700)

    bx0 = ix2 + 126.0
    bx1 = ix2 + iw2 - 22.0
    bw_s = bx1 - bx0

    def x_sim(v: float) -> float:
        return bx0 + v * bw_s

    gy0, gy1 = chart_y + 32.0, chart_y + chart_h - 32.0
    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = x_sim(tk)
        c.line(xx, gy0, xx, gy1, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, gy1 + 13, f"{tk:.1f}", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.line(bx0, gy0 - 2, bx0, gy1, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(bx0, gy1, bx1 + 4, gy1, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")

    bars_data = [
        ("高保真 A · SIM-o", sim_o_a, "green", "0.821 ✓ 真冠军"),
        ("强染色 B · SIM-o", sim_o_b, "teal", "0.596 (落后 −0.226)"),
        ("高保真 A · SIM-r", sim_r_a, "slate", "0.825 (+0.004)"),
        ("强染色 B · SIM-r", sim_r_b, "red", "0.888 ✗ 反超 +0.063!"),
    ]
    step_y = (gy1 - gy0) / 4.0
    for idx, (lbl, val, col, v_lbl) in enumerate(bars_data):
        ry = gy0 + idx * step_y + 5.0
        bh_i = step_y - 10.0
        tok = color_token(col)
        c.text(bx0 - 8, ry + bh_i / 2.0, lbl, size=9.1, fill=tok["dark"], weight=700, anchor="end")
        w_bar = x_sim(val) - bx0
        c.rect(bx0, ry, w_bar, bh_i, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.4, rx=3)
        tw_v = estimate_text_width(v_lbl, 8.8, mono=True, bold=True, safety=1.12)
        if w_bar >= tw_v + 14.0:
            c.text(bx0 + w_bar - 7, ry + bh_i / 2.0, v_lbl, size=8.8, fill=tok["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(bx0 + w_bar + 6, ry + bh_i / 2.0, v_lbl, size=8.8, fill=tok["dark"], weight=700, anchor="start", mono=True)

    # Divider line between SIM-o group and SIM-r group
    mid_gy = gy0 + 2.0 * step_y
    c.line(ix2 + 8, mid_gy, bx1, mid_gy, stroke=PALETTE["line_strong"], stroke_width=1.0, dash="4,3")

    # Lower Anti-Cheat Redline Box
    red_y = chart_y + chart_h + 14.0
    red_h = ih2 - (red_y - iy2) - 4.0
    c.rect(ix2, red_y, iw2, red_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.35, rx=6)
    c.rect(ix2, red_y, 5.0, red_h, fill=SEMANTIC["red"]["fg"], stroke="none", rx=2)
    c.text(ix2 + 16, red_y + 20, "说话人相似度评测防偏置红线", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700)
    c.line(ix2 + 16, red_y + 32, ix2 + iw2 - 14, red_y + 32, stroke=SEMANTIC["red"]["border"], stroke_width=0.9)

    rules = [
        "① 跨模型榜单只认 SIM-o：生成语音必须直接与未经过\n编解码器的原始参考 e_ref 算余弦。",
        "② 严禁混用口径：把自家 SIM-r（含染色红利）\n与竞品 SIM-o 并排对比属于典型病态榜单。",
        "③ 极端退化警示：即使目标音色彻底丢失（SIM-o = 0.00），共同染色仍可把 SIM-r 刷至 0.78。",
        "④ 唯一合规用途：SIM-r 仅限固定同一 Codec 内部的消融诊断，且必须同步披露 SIM-o。",
    ]
    ry_c = red_y + 42.0
    for r_txt in rules:
        r_lines = wrap_text(r_txt, iw2 - 30, font_size=9.3)
        ry_c += c.multiline_text(ix2 + 16, ry_c, r_lines, size=9.3, line_height=1.34, fill=PALETTE["ink_2"]) + 6.0

    c.draw_footer(footer, y_cur + card_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch16_watermark_generations.svg
#    Top: Three generations of watermarks traversing a low-bitrate Neural Codec
#         bottleneck (spectral/feature survival waveforms, zero text walls)
#    Bottom: Left z-plane unit-circle pole warping (φ' = φ^α) +
#            Right 0-4 kHz all-pole vocal-tract spectral envelope deformation
# ---------------------------------------------------------------------------

def _all_pole_db(freq_hz: float, fs: float, poles: list[tuple[float, float]]) -> float:
    """Exact log-magnitude response (dB) of an all-pole vocal-tract filter."""
    w = 2.0 * math.pi * freq_hz / fs
    ejw_inv = complex(math.cos(w), -math.sin(w))
    denom = 1.0 + 0.0j
    for f_p, r_p in poles:
        phi = 2.0 * math.pi * f_p / fs
        p_pos = complex(r_p * math.cos(phi), r_p * math.sin(phi))
        p_neg = p_pos.conjugate()
        denom *= (1.0 - p_pos * ejw_inv) * (1.0 - p_neg * ejw_inv)
    mag = 1.0 / max(abs(denom), 1e-6)
    return 20.0 * math.log10(mag)


def build_ch16_watermark_generations() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "音频水印演进与 McAdams 极点匿名化"
    subtitle = "上：穿越低码率 Codec 存活流；下：z 平面极点与包络变形"
    footer = (
        "溯源选潜空间/跨 Codec 水印配 C2PA；匿名每会话随机 α∈[0.76,0.90]。"
    )

    top_h = 274.0
    bot_h = 312.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Spectral/Feature Flow Across Neural Codec ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 三代水印穿越 Neural Codec 对比",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    # Column layout (sum = 1072 = tw)
    col_lbl_x, col_lbl_w = tx, 170.0
    col_in_x, col_in_w = tx + 178.0, 306.0
    col_mid_x, col_mid_w = tx + 498.0, 114.0
    col_out_x, col_out_w = tx + 626.0, 308.0
    col_res_x, col_res_w = tx + 946.0, tw - 946.0

    # Minimal column headers
    hdr_y = ty + 8.0
    c.text(col_in_x + col_in_w / 2.0, hdr_y, "嵌入态", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(col_out_x + col_out_w / 2.0, hdr_y, "穿越后", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")

    row_y0 = ty + 22.0
    row_h = 61.0
    row_gap = 8.0
    total_rows_h = 3 * row_h + 2 * row_gap

    # Central Neural Codec bottleneck hourglass spanning all 3 rows
    mx_c = col_mid_x + col_mid_w / 2.0
    m_top = row_y0
    m_bot = row_y0 + total_rows_h
    m_mid = (m_top + m_bot) / 2.0
    neck_d = (
        f"M {_fmt(col_mid_x + 8)} {_fmt(m_top)} "
        f"L {_fmt(col_mid_x + col_mid_w - 8)} {_fmt(m_top)} "
        f"C {_fmt(col_mid_x + col_mid_w - 8)} {_fmt(m_mid - 26)} {_fmt(mx_c + 34)} {_fmt(m_mid - 22)} {_fmt(mx_c + 34)} {_fmt(m_mid)} "
        f"C {_fmt(mx_c + 34)} {_fmt(m_mid + 22)} {_fmt(col_mid_x + col_mid_w - 8)} {_fmt(m_mid + 26)} {_fmt(col_mid_x + col_mid_w - 8)} {_fmt(m_bot)} "
        f"L {_fmt(col_mid_x + 8)} {_fmt(m_bot)} "
        f"C {_fmt(col_mid_x + 8)} {_fmt(m_mid + 26)} {_fmt(mx_c - 34)} {_fmt(m_mid + 22)} {_fmt(mx_c - 34)} {_fmt(m_mid)} "
        f"C {_fmt(mx_c - 34)} {_fmt(m_mid - 22)} {_fmt(col_mid_x + 8)} {_fmt(m_mid - 26)} {_fmt(col_mid_x + 8)} {_fmt(m_top)} Z"
    )
    c.path(neck_d, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.4, bounds=(col_mid_x, m_top, col_mid_x + col_mid_w, m_bot))
    c.text(mx_c, m_mid - 15, "Neural", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(mx_c, m_mid, "Codec", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(mx_c, m_mid + 17, "低通·量化", size=8.8, fill=PALETTE["ink_3"], weight=600, anchor="middle")

    def speech_base(u: float) -> float:
        f1 = 0.88 * math.exp(-((u - 0.13) / 0.065) ** 2)
        f2 = 0.68 * math.exp(-((u - 0.27) / 0.085) ** 2)
        f3 = 0.44 * math.exp(-((u - 0.42) / 0.080) ** 2)
        tail = 0.12 * math.exp(-((u - 0.62) / 0.18) ** 2)
        return min(1.0, 0.06 + f1 + f2 + f3 + tail)

    us = [i / 96.0 for i in range(97)]

    row_specs = [
        ("一代·波形/扩频", "AudioSeal/WavMark", "BER 45–50%", "洗白失效 ✗", "red"),
        ("二代·潜空间", "Latent-Mark/脏纸", "16/16 全存", "BER≈0–3%", "amber"),
        ("三代·Token/跨Codec", "Redwing", ">95% 存活", "抗洗白 ✓", "green"),
    ]

    for idx, (r_name, r_sub, res_top, res_bot, col) in enumerate(row_specs):
        ry = row_y0 + idx * (row_h + row_gap)
        ry_mid = ry + row_h / 2.0
        tok = color_token(col)

        # Left label pill
        c.rect(col_lbl_x, ry, col_lbl_w, row_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.15, rx=5)
        c.rect(col_lbl_x, ry, 4.0, row_h, fill=tok["fg"], stroke="none", rx=2)
        if r_sub:
            c.text(col_lbl_x + 12, ry + 22, r_name, size=9.8, fill=tok["dark"], weight=700)
            c.text(col_lbl_x + 12, ry + 42, r_sub, size=8.8, fill=PALETTE["ink_3"])
        else:
            c.text(col_lbl_x + 12, ry_mid, r_name, size=9.8, fill=tok["dark"], weight=700)

        # Input & Output mini-chart frames
        for px, pw in ((col_in_x, col_in_w), (col_out_x, col_out_w)):
            c.rect(px, ry, pw, row_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5)
            base_line = ry + row_h - 9.0
            c.line(px + 8, base_line, px + pw - 8, base_line, stroke=PALETTE["line_strong"], stroke_width=0.8)

        # Arrows into and out of bottleneck
        c.line(col_in_x + col_in_w + 2, ry_mid, col_mid_x + 12, ry_mid, stroke=tok["fg"], stroke_width=1.6, arrow_end=col)
        c.line(col_mid_x + col_mid_w - 12, ry_mid, col_out_x - 3, ry_mid, stroke=tok["fg"], stroke_width=1.6, arrow_end=col)

        def map_pt(px: float, pw: float, u: float, val: float) -> tuple[float, float]:
            return (px + 10.0 + u * (pw - 20.0), ry + row_h - 10.0 - val * (row_h - 19.0))

        # Plot grey speech formant backdrop
        pts_sp_in = [map_pt(col_in_x, col_in_w, u, speech_base(u) * 0.85) for u in us]
        pts_sp_out = [map_pt(col_out_x, col_out_w, u, speech_base(u) * (0.85 if u < 0.52 else 0.18)) for u in us]
        svg_polyline(c, pts_sp_in, stroke=PALETTE["line_strong"], stroke_width=1.35)
        svg_polyline(c, pts_sp_out, stroke=PALETTE["line_strong"], stroke_width=1.35)

        if idx == 0:
            def hf_spikes(u: float) -> float:
                if u < 0.50:
                    return 0.04
                return 0.08 + 0.72 * (abs(math.sin(24.0 * math.pi * (u - 0.50))) ** 2.2) * math.exp(-((u - 0.74) / 0.24) ** 2)

            pts_in = [map_pt(col_in_x, col_in_w, u, hf_spikes(u)) for u in us]
            svg_polyline(c, pts_in, stroke=SEMANTIC["red"]["fg"], stroke_width=1.85)
            c.text(col_in_x + col_in_w - 10, ry + 13, "高频尖峰", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")

            cut_x = map_pt(col_out_x, col_out_w, 0.50, 0.0)[0]
            c.line(cut_x, ry + 6, cut_x, ry + row_h - 8, stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, dash="3,2")
            pts_out = [map_pt(col_out_x, col_out_w, u, 0.05 + 0.04 * abs(math.sin(19.0 * math.pi * u)) if u >= 0.50 else 0.03) for u in us]
            svg_polyline(c, pts_out, stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, dash="4,2")
            c.text(cut_x + 8, ry + 16, "截断抹平", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)

        elif idx == 1:
            def lat_env(u: float) -> float:
                return 0.06 + 0.42 * math.exp(-((u - 0.26) / 0.17) ** 2) * (0.68 + 0.32 * math.sin(10.0 * math.pi * u))

            pts_in = [map_pt(col_in_x, col_in_w, u, lat_env(u)) for u in us]
            fill_in = f"M {_fmt(pts_in[0][0])} {_fmt(ry + row_h - 10)} " + " ".join(f"L {_fmt(x)} {_fmt(y)}" for x, y in pts_in) + f" L {_fmt(pts_in[-1][0])} {_fmt(ry + row_h - 10)} Z"
            c.path(fill_in, fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.78, bounds=(col_in_x, ry, col_in_x + col_in_w, ry + row_h))
            svg_polyline(c, pts_in, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.1)
            c.text(col_in_x + col_in_w - 10, ry + 13, "潜空间包络", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")

            def lat_surv(u: float) -> float:
                return 0.06 + 0.39 * math.exp(-((u - 0.27) / 0.17) ** 2) * (0.65 + 0.35 * math.sin(10.0 * math.pi * u))

            pts_out = [map_pt(col_out_x, col_out_w, u, lat_surv(u)) for u in us]
            fill_out = f"M {_fmt(pts_out[0][0])} {_fmt(ry + row_h - 10)} " + " ".join(f"L {_fmt(x)} {_fmt(y)}" for x, y in pts_out) + f" L {_fmt(pts_out[-1][0])} {_fmt(ry + row_h - 10)} Z"
            c.path(fill_out, fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.75, bounds=(col_out_x, ry, col_out_x + col_out_w, ry + row_h))
            svg_polyline(c, pts_out, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.1)
            for fu in (0.14, 0.22, 0.30, 0.38):
                fx_p, fy_p = map_pt(col_out_x, col_out_w, fu, lat_surv(fu))
                c.circle(fx_p, fy_p, 2.8, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=0.9)
            c.text(col_out_x + col_out_w - 10, ry + 13, "帧级存活", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")

        else:
            def anchor_curve(u: float) -> float:
                return 0.24 + 0.42 * math.sin(math.pi * u) * (0.72 + 0.28 * math.cos(5.0 * math.pi * u))

            anchor_us = [0.12, 0.26, 0.42, 0.58, 0.74, 0.88]
            pts_in = [map_pt(col_in_x, col_in_w, u, anchor_curve(u)) for u in us]
            pts_out = [map_pt(col_out_x, col_out_w, u, anchor_curve(u) * 0.94) for u in us]
            fill_out = f"M {_fmt(pts_out[0][0])} {_fmt(ry + row_h - 10)} " + " ".join(f"L {_fmt(x)} {_fmt(y)}" for x, y in pts_out) + f" L {_fmt(pts_out[-1][0])} {_fmt(ry + row_h - 10)} Z"
            c.path(fill_out, fill=SEMANTIC["green"]["soft"], stroke="none", opacity=0.72, bounds=(col_out_x, ry, col_out_x + col_out_w, ry + row_h))
            svg_polyline(c, pts_in, stroke=SEMANTIC["green"]["fg"], stroke_width=2.2)
            svg_polyline(c, pts_out, stroke=SEMANTIC["green"]["fg"], stroke_width=2.2)
            for au in anchor_us:
                ax_i, ay_i = map_pt(col_in_x, col_in_w, au, anchor_curve(au))
                ax_o, ay_o = map_pt(col_out_x, col_out_w, au, anchor_curve(au) * 0.94)
                c.circle(ax_i, ay_i, 3.4, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
                c.circle(ax_o, ay_o, 3.4, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(col_in_x + col_in_w - 10, ry + 13, "码本锚点", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
            c.text(col_out_x + col_out_w - 10, ry + 13, "高信噪存活", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")

        # Right result badge
        c.rect(col_res_x, ry, col_res_w, row_h, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.25, rx=5)
        c.text(col_res_x + col_res_w / 2.0, ry + 22, res_top, size=10.2, fill=tok["dark"], weight=700, anchor="middle", mono=True)
        c.text(col_res_x + col_res_w / 2.0, ry + 42, res_bot, size=9.0, fill=tok["dark"], weight=700, anchor="middle")

    # ---------------- Bottom Panel (b): z-Plane Pole Warping + Vocal-Tract Envelope ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) McAdams：极点弯曲 φ'=φ^α 与声道包络",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    left_w_b = bw0 * 0.43
    right_x_b = bx0 + left_w_b + 16.0
    right_w_b = bw0 - left_w_b - 16.0

    # --- Left sub-panel: Enlarged refined z-plane unit circle ---
    c.rect(bx0, by0 + 2, left_w_b, bh0 - 10, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=6)
    zcx = bx0 + left_w_b * 0.48
    zcy = by0 + bh0 * 0.50 - 2.0
    zr = 102.0

    c.circle(zcx, zcy, zr, fill=PALETTE["surface"], stroke=PALETTE["ink_2"], stroke_width=1.5)
    c.circle(zcx, zcy, zr * 0.90, fill="none", stroke=PALETTE["line"], stroke_width=0.9)
    c.line(zcx - zr - 26, zcy, zcx + zr + 30, zcy, stroke=PALETTE["ink_2"], stroke_width=1.15, arrow_end="ink")
    c.line(zcx, zcy + zr + 16, zcx, zcy - zr - 18, stroke=PALETTE["ink_2"], stroke_width=1.15, arrow_end="ink")
    c.text(zcx + zr + 24, zcy - 13, "Re", size=8.8, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text(zcx - 8, zcy - zr - 14, "Im", size=8.8, fill=PALETTE["ink_2"], weight=700, anchor="end", mono=True)
    c.text(zcx - zr - 6, zcy + 14, "−1", size=8.6, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(zcx + zr + 6, zcy + 14, "+1", size=8.6, fill=PALETTE["ink_3"], anchor="start", mono=True)
    c.text(bx0 + 12, by0 + 18, "|z|=1", size=9.0, fill=PALETTE["ink_2"], weight=700, mono=True)

    def zpt(r: float, rad: float) -> tuple[float, float]:
        return (zcx + zr * r * math.cos(rad), zcy - zr * r * math.sin(rad))

    # Pivot ray phi = 1.0 rad (57.3 deg, 2.55 kHz)
    fx, fy = zpt(1.13, 1.0)
    c.line(zcx, zcy, fx, fy, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.3, dash="4,3")
    c.text(fx + 5, fy - 4, "φ=1", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, mono=True)

    fs = 16000.0
    alpha_mc = 0.80
    pole_specs = [
        ("F1", 800.0, 0.90, "teal"),
        ("F2", 1800.0, 0.89, "indigo"),
        ("F3", 3200.0, 0.88, "amber"),
    ]
    orig_poles: list[tuple[float, float]] = []
    warp_poles: list[tuple[float, float]] = []

    for p_lbl, f_hz, r_p, col in pole_specs:
        phi = 2.0 * math.pi * f_hz / fs
        phi_w = phi ** alpha_mc
        f_w = phi_w * fs / (2.0 * math.pi)
        orig_poles.append((f_hz, r_p))
        warp_poles.append((f_w, r_p))

        tok = color_token(col)
        for sign in (+1.0, -1.0):
            ox, oy = zpt(r_p, sign * phi)
            nx, ny = zpt(r_p, sign * phi_w)
            s = 4.0
            c.line(ox - s, oy - s, ox + s, oy + s, stroke=PALETTE["ink_3"], stroke_width=1.6)
            c.line(ox - s, oy + s, ox + s, oy - s, stroke=PALETTE["ink_3"], stroke_width=1.6)
            c.circle(nx, ny, 4.6, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.2)

        d0 = math.degrees(phi)
        d1 = math.degrees(phi_w)
        arc_r = zr * 1.07
        arc_d = _arc_path(zcx, zcy, arc_r, d0, d1, sweep=0 if d1 > d0 else 1)
        c.path(arc_d, fill="none", stroke=tok["fg"], stroke_width=2.0, arrow_end=col, bounds=(zcx - arc_r, zcy - arc_r, zcx + arc_r, zcy + arc_r))

        lx_p, ly_p = zpt(1.21, (phi + phi_w) / 2.0)
        if p_lbl == "F3":
            lx_p += 4.0
            ly_p -= 2.0
        c.text(lx_p, ly_p, f"{p_lbl}'", size=8.8, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    # Real-axis invariant pole at (-0.82, 0)
    rx_p, ry_p = zpt(0.82, math.pi)
    c.circle(rx_p, ry_p, 4.5, fill=SEMANTIC["slate"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(rx_p + 8, ry_p - 15, "实极点", size=8.8, fill=SEMANTIC["slate"]["dark"], weight=700, anchor="start")

    # Compact z-plane legend
    c.text(bx0 + 12, by0 + bh0 - 18, "×原 ●弯", size=8.8, fill=PALETTE["ink_2"], weight=600)

    # --- Right sub-panel: Corresponding 0-4 kHz vocal-tract spectral envelope deformation ---
    c.rect(right_x_b, by0 + 2, right_w_b, bh0 - 10, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=6)

    sx0 = right_x_b + 44.0
    sx1 = right_x_b + right_w_b - 18.0
    sy_top = by0 + 20.0
    sy_bot = by0 + bh0 - 44.0
    f_min, f_max = 0.0, 4000.0

    freqs = [f_min + i * (f_max - f_min) / 160.0 for i in range(161)]
    db_orig = [_all_pole_db(f, fs, orig_poles) for f in freqs]
    db_warp = [_all_pole_db(f, fs, warp_poles) for f in freqs]
    db_lo = min(min(db_orig), min(db_warp)) - 3.0
    db_hi = max(max(db_orig), max(db_warp)) + 8.0

    def xf(hz: float) -> float:
        return sx0 + (hz - f_min) / (f_max - f_min) * (sx1 - sx0)

    def ydb(db_v: float) -> float:
        return sy_bot - (db_v - db_lo) / (db_hi - db_lo) * (sy_bot - sy_top)

    for fv in [0, 1000, 2000, 3000, 4000]:
        xx = xf(float(fv))
        c.line(xx, sy_top, xx, sy_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, sy_bot + 13, f"{fv // 1000}" if fv < 4000 else "4 kHz", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    for frac_y in (0.2, 0.5, 0.8):
        yy = sy_bot - frac_y * (sy_bot - sy_top)
        c.line(sx0, yy, sx1, yy, stroke=PALETTE["grid"], stroke_width=0.9)

    # Fixed pivot line f = 2546 Hz (phi = 1 rad)
    f_pivot = fs / (2.0 * math.pi)
    c.line(xf(f_pivot), sy_top, xf(f_pivot), sy_bot, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")
    c.text(xf(f_pivot), sy_top + 10, "2.55k", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

    pts_orig = [(xf(f), ydb(v)) for f, v in zip(freqs, db_orig)]
    pts_warp = [(xf(f), ydb(v)) for f, v in zip(freqs, db_warp)]
    env_fill_d = (
        f"M {_fmt(pts_warp[0][0])} {_fmt(sy_bot)} "
        + " ".join(f"L {_fmt(px)} {_fmt(py)}" for px, py in pts_warp)
        + f" L {_fmt(pts_warp[-1][0])} {_fmt(sy_bot)} Z"
    )
    c.path(env_fill_d, fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.55, bounds=(sx0, sy_top, sx1, sy_bot))
    svg_polyline(c, pts_orig, stroke=SEMANTIC["slate"]["fg"], stroke_width=2.0, dash="5,3")
    svg_polyline(c, pts_warp, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.5)

    # Formant peak shift arrows
    peak_notes = [
        ("F1", 800.0, 1008.0, "+208", "teal"),
        ("F2", 1800.0, 1930.0, "+130", "indigo"),
        ("F3", 3200.0, 3057.0, "−143", "amber"),
    ]
    for p_lbl, f0, f1, delta_hz, col in peak_notes:
        tok = color_token(col)
        y_pk0 = ydb(_all_pole_db(f0, fs, orig_poles))
        y_pk1 = ydb(_all_pole_db(f1, fs, warp_poles))
        y_arr = min(y_pk0, y_pk1) - 10.0
        c.circle(xf(f1), y_pk1, 3.8, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.1)
        c.line(xf(f0), y_arr, xf(f1), y_arr, stroke=tok["fg"], stroke_width=1.8, arrow_end=col)
        c.text((xf(f0) + xf(f1)) / 2.0, y_arr - 11.0, f"{p_lbl}' {delta_hz}", size=8.8, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    # Compact legend in upper right
    leg_x = sx1 - 92.0
    leg_y = sy_top + 2.0
    c.rect(leg_x, leg_y, 88, 36, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4, opacity=0.94)
    c.line(leg_x + 8, leg_y + 11, leg_x + 26, leg_y + 11, stroke=SEMANTIC["slate"]["fg"], stroke_width=2.0, dash="4,2")
    c.text(leg_x + 32, leg_y + 11, "原始", size=8.8, fill=PALETTE["ink_2"], weight=600)
    c.line(leg_x + 8, leg_y + 26, leg_x + 26, leg_y + 26, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.4)
    c.text(leg_x + 32, leg_y + 26, "α=0.8", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)

    # Axes & bottom insight
    c.line(sx0, sy_top - 4, sx0, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(sx0, sy_bot, sx1 + 4, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(sx0 - 22, (sy_top + sy_bot) / 2.0, "dB", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text((sx0 + sx1) / 2.0, sy_bot + 29, "f (kHz) · 重排改声纹，序型保可懂度", size=9.0, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# Entrypoint & Automated XML + Bounds + Content Quality Verification
# ---------------------------------------------------------------------------

WAVE3_SPECS: list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]] = [
    ("svg_ch11_data_funnel.svg", build_ch11_data_funnel),
    ("svg_ch12_dpo_vs_simpo.svg", build_ch12_dpo_vs_simpo),
    ("svg_ch13_grpo_diffro.svg", build_ch13_grpo_diffro),
    ("svg_ch14_chunk_snake_cliff.svg", build_ch14_chunk_snake_cliff),
    ("svg_ch15_sim_sphere_bias.svg", build_ch15_sim_sphere_bias),
    ("svg_ch16_watermark_generations.svg", build_ch16_watermark_generations),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in WAVE3_SPECS:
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

        # 3. Zero bare LaTeX brace subscripts & zero banned colloquialisms
        if "_{" in svg_text:
            failures.append(f"{filename}: raw LaTeX subscript '_{{ ' detected")
        for term in BANNED_TERMS:
            if re.search(re.escape(term), svg_text):
                failures.append(f"{filename}: banned colloquial term {term!r} detected")

        # 4. Bounding-box out-of-bounds self-check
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

    print(f"\nAll {len(WAVE3_SPECS)} Wave 3 SVG figures generated and passed XML + bounds + hygiene checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
