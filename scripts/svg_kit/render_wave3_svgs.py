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

    title = "百万小时野生音频六阶段清洗漏斗与 DNSMOS 阈值误杀拐点（Ch11 §11.3）"
    subtitle = "上栏以严格线性比例追踪六阶段级联留存率（乘性衰减至 22.8%）；下栏揭示过严 DNSMOS 门槛如何误杀情感、笑声与咳嗽等珍贵副语言语音"
    footer = (
        "工程策略：先用源分离挽救含背景音乐的高价值口语，再对 DNSMOS 实行场景分轨卡线——通用朗读轨取 τ_dns = 3.0，"
        "情感/播客/全双工副语言轨保留低阈白名单，严防 τ_dns > 3.5 一刀切误杀笑声、叹息与自然咳嗽。"
    )

    # Top funnel data: strict multiplicative chain from 1,000,000 h
    stages = [
        ("① 原始抓取", "统一解码 / -23 LUFS / 去削波", 1_000_000, "基线 100%", "slate"),
        ("② VAD 切分", "剥离长静音与 <3s 碎片，切 3–30s", 760_000, "单级 ×76%", "teal"),
        ("③ 声纹聚类", "单人日志切分，淘汰 >20% 抢话", 570_000, "单级 ×75%", "indigo"),
        ("④ DNSMOS 滤噪", "OVRL≥3.0 & SNR≥10 dB（先 BGM 分离）", 370_500, "单级 ×65%", "amber"),
        ("⑤ ASR 双检对齐", "双引擎分歧拦截复读幻觉与乱码", 285_285, "单级 ×77%", "teal"),
        ("⑥ MinHash / LSH 去重", "跨平台搬运查重与评测集隔离", 228_228, "单级 ×80%", "green"),
    ]
    # Verify exact multiplicative ratios
    assert round(1_000_000 * 0.76 * 0.75 * 0.65 * 0.77 * 0.80) == 228_228

    top_h = 294.0
    bot_h = 288.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): 6-Stage Linear Funnel ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 六阶段百万小时野生音频清洗漏斗（严格线性比例条 · 误差 0% · 连乘留存 100% → 22.8%）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    label_w = 246.0
    badge_w = 110.0
    bar_x0 = tx + label_w + 14.0
    bar_x1 = tx + tw - badge_w - 18.0
    bar_max_w = bar_x1 - bar_x0

    row_h = 30.0
    row_gap = 7.0
    rows_y0 = ty + 8.0
    rows_y1 = rows_y0 + len(stages) * row_h + (len(stages) - 1) * row_gap

    # Linear scale ticks 0%..100%
    for pct in [0, 20, 40, 60, 80, 100]:
        gx = bar_x0 + (pct / 100.0) * bar_max_w
        c.line(gx, rows_y0 - 4, gx, rows_y1 + 4, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(gx, rows_y1 + 17, f"{pct}%", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    for idx, (name, desc, hrs, step_tag, col) in enumerate(stages):
        ry = rows_y0 + idx * (row_h + row_gap)
        tok = color_token(col)
        frac = hrs / 1_000_000.0
        bw = max(8.0, frac * bar_max_w)

        # Left title & description
        c.text(tx + 4, ry + 8.0, name, size=10.8, fill=tok["dark"], weight=700)
        c.text(tx + 4, ry + 25.0, desc, size=9.0, fill=PALETTE["ink_3"])

        # Track backdrop + strict linear bar
        c.rect(bar_x0, ry + 3, bar_max_w, row_h - 6, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=4)
        c.rect(bar_x0, ry + 3, bw, row_h - 6, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.35, rx=4)

        val_txt = f"{hrs:,} h ({math.floor(frac * 1000 + 0.5) / 10:.1f}%)"
        tw_val = estimate_text_width(val_txt, 9.6, mono=True, bold=True, safety=1.12)
        if bw >= tw_val + 16.0:
            c.text(bar_x0 + bw - 8, ry + row_h / 2.0, val_txt, size=9.6, fill=tok["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(bar_x0 + bw + 8, ry + row_h / 2.0, val_txt, size=9.6, fill=tok["dark"], weight=700, anchor="start", mono=True)

        # Right stage conditional pass badge
        bx = bar_x1 + 12.0
        c.rect(bx, ry + 4, badge_w - 6, row_h - 8, fill=tok["tint"], stroke=tok["border"], stroke_width=1.0, rx=4)
        c.text(bx + (badge_w - 6) / 2.0, ry + row_h / 2.0, step_tag, size=9.2, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    c.line(bar_x0, rows_y1 + 4, bar_x1 + 6, rows_y1 + 4, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text(tx + 4, rows_y1 + 17, "严格线性比例标尺（总时长占原始抓取百分比）", size=9.2, fill=PALETTE["ink_3"])

    # ---------------- Bottom Panel (b): DNSMOS Threshold Knee Curve ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) DNSMOS OVRL 阈值误杀拐点：过严卡线（τ_dns > 3.5）边际降噪微弱，却重创情感、笑声与咳嗽副语言留存",
        color="amber", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    chart_w = bw0 * 0.67
    side_x = bx0 + chart_w + 18.0
    side_w = bw0 - chart_w - 18.0

    gx0 = bx0 + 58.0
    gx1 = bx0 + chart_w - 14.0
    gy_top = by0 + 22.0
    gy_bot = by0 + bh0 - 44.0
    x_min, x_max = 2.0, 4.2

    def mx(v: float) -> float:
        return gx0 + (v - x_min) / (x_max - x_min) * (gx1 - gx0)

    def my(pct: float) -> float:
        return gy_bot - (pct / 100.0) * (gy_bot - gy_top)

    # Shaded operating zones (safe sweet spot 2.8..3.2, false-rejection cliff > 3.5)
    c.rect(mx(2.8), gy_top, mx(3.2) - mx(2.8), gy_bot - gy_top, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.95)
    c.rect(mx(3.5), gy_top, mx(4.2) - mx(3.5), gy_bot - gy_top, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.85)

    # Grid lines
    for yv in [0, 25, 50, 75, 100]:
        yy = my(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{yv}%", size=9.2, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [2.0, 2.5, 3.0, 3.5, 4.0]:
        xx = mx(xv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 14, f"{xv:.1f}", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Zone labels cleanly at top sky
    c.rect(mx(2.8) + 2, gy_top - 18, mx(3.2) - mx(2.8) - 4, 16, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=0.9, rx=3)
    c.text(mx(3.0), gy_top - 10, "推荐甜点带 2.8–3.2", size=8.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.rect(mx(3.54), gy_top - 18, mx(4.16) - mx(3.54), 16, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=3)
    c.text(mx(3.85), gy_top - 10, "过严误杀区 (τ_dns > 3.5)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Vertical guide lines at 3.0 and 3.5
    c.line(mx(3.0), gy_top, mx(3.0), gy_bot, stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, dash="4,3")
    c.line(mx(3.5), gy_top, mx(3.5), gy_bot, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="5,3")

    # Smooth logistic curves (deterministic, realistic Ch11 profiles)
    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    xs = [x_min + i * (x_max - x_min) / 88.0 for i in range(89)]
    # Studio read speech stays >90% until ~3.6, drops smoothly around 3.92
    pts_studio = [(mx(x), my(100.0 * sigmoid(-6.2 * (x - 3.92)))) for x in xs]
    # Expressive / laugh / cough / sigh speech starts dropping sharply past 3.0 (at 3.0 ~82%, at 3.5 ~31%, at 3.8 ~8%)
    pts_expr = [(mx(x), my(100.0 * sigmoid(-4.8 * (x - 3.33)))) for x in xs]
    # Residual noisy contamination drops sharply by 3.0 (at 2.0 ~76%, at 3.0 ~6.2%, at 3.5 ~1.1%)
    pts_noise = [(mx(x), my(100.0 * sigmoid(-3.8 * (x - 2.30)))) for x in xs]

    svg_polyline(c, pts_studio, stroke=SEMANTIC["green"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_expr, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.5)
    svg_polyline(c, pts_noise, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, dash="6,3")

    # Key knee dots + clear non-overlapping callouts
    expr_30 = 100.0 * sigmoid(-4.8 * (3.0 - 3.33))  # ~83.0%
    expr_35 = 100.0 * sigmoid(-4.8 * (3.5 - 3.33))  # ~30.7%
    noise_30 = 100.0 * sigmoid(-3.8 * (3.0 - 2.30))  # ~6.5%

    c.circle(mx(3.0), my(expr_30), 4.5, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx(3.5), my(expr_35), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx(3.0), my(noise_30), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    # Callout 1: Expressive speech at 3.0
    c.text(mx(2.42), my(94.0), "棚录朗读（C10: 3.85）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(mx(2.46), my(66.0), "情感/笑声/咳嗽副语言", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(mx(2.26), my(24.0), "噪声残余率", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Knee callout box in open lower-right area
    kx, ky = mx(3.55), my(expr_35) + 14
    c.rect(kx, ky, 152, 42, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=4)
    c.text(kx + 8, ky + 14, f"误杀拐点 τ_dns = 3.5", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(kx + 8, ky + 30, f"情感留存暴跌至 {expr_35:.0f}% (-52 pp)", size=8.8, fill=PALETTE["ink_2"], mono=True)
    c.line(mx(3.5) + 4, my(expr_35) + 4, kx + 2, ky + 8, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1)

    # Axes
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 40, (gy_top + gy_bot) / 2.0 - 8, "留存 /", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 40, (gy_top + gy_bot) / 2.0 + 8, "残余率", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 31, "DNSMOS OVRL 过滤阈值 τ_dns（线性标尺 2.0–4.2）", size=9.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right summary card
    c.rect(side_x, by0 + 4, side_w, bh0 - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(side_x + 12, by0 + 22, "为何 DNSMOS 过严会误杀好语音？", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(side_x + 12, by0 + 34, side_x + side_w - 12, by0 + 34, stroke=PALETTE["line"], stroke_width=1.0)

    notes = [
        ("评分器偏置：", "DNSMOS 以清晰通话为训练锚点，常把气声、大笑、哽咽与轻咳误判为噪声失真。"),
        ("边际失衡：", "τ_dns 由 3.0 提至 3.5，噪声残余仅再降 5.4 pp，却误杀超半数富表现力片段（如 C09=3.20）。"),
        ("分轨处方：", "主线预训练取 τ_dns = 3.0，副语言/情感专轨放宽至 2.6 并配 ASR 置信度与人工抽检守门。"),
    ]
    cy = by0 + 46
    for k_lbl, body in notes:
        c.text(side_x + 12, cy, k_lbl, size=9.8, fill=SEMANTIC["amber"]["dark"], weight=700)
        lines = wrap_text(body, side_w - 24, font_size=9.5)
        h_used = c.multiline_text(side_x + 12, cy + 12, lines, size=9.5, line_height=1.38, fill=PALETTE["ink_2"])
        cy += h_used + 22

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch12_dpo_vs_simpo.svg
#    Standard DPO length-sum bias flip (30 s / 750 tok good vs 15 s / 375 tok bad)
#    vs SimPO 1/|y| mean normalization (100% aligned with Ch12 §12.3.1–§12.3.2)
# ---------------------------------------------------------------------------

def build_ch12_dpo_vs_simpo() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "离线偏好对齐长度偏置对照：标准 DPO 求和翻号 vs SimPO 按长度 1/|y| 均值归一化（Ch12 §12.3）"
    subtitle = "30 s 优质长语音 y_w（750 tok，均似然 −1.10）vs 15 s 急促短语音 y_l（375 tok，均似然 −1.35）：DPO 未归一化求和双重翻号，SimPO 均值归一化一步扶正"
    footer = (
        "工程选型（对齐 Ch12 §12.3.1–§12.3.2 主算例）：语音对时长跨度大时，标准 DPO 未归一化求和既令总对数似然倒挂（−825.00 vs −506.25，差 −318.75 nats），"
        "又将参考偏移按长度放大（−60.00 vs +26.25 → Δ_DPO = −8.625）；SimPO 改用 (β_SimPO/|y|)·Σ ln π_θ 并扣目标边距 γ = 0.30，省去参考模型 π_ref 显存且严格满足长度缩放不变性（Δ_SimPO = +0.2000，损失 0.5981）。"
    )

    # Exact Ch12 §12.3.1–§12.3.2 arithmetic (25 Hz semantic stream):
    # Long good y_w (30 s): |y_w| = 750, avg_logp = -1.10, sum_logp = -825.00, avg_ref = -1.02
    #   ref_shift_w = (-1.10 - (-1.02)) * 750 = -60.00; r_DPO(y_w) = 0.1 * (-60.00) = -6.00
    # Short bad y_l (15 s): |y_l| = 375, avg_logp = -1.35, sum_logp = -506.25, avg_ref = -1.42
    #   ref_shift_l = (-1.35 - (-1.42)) * 375 = +26.25; r_DPO(y_l) = 0.1 * (+26.25) = +2.625
    # DPO: sum_diff = -825.00 - (-506.25) = -318.75 nats
    #      delta_DPO = 0.1 * (-60.00 - 26.25) = -8.625 < 0 (FLIPPED!), loss = ln(1 + exp(8.625)) = 8.6252
    # SimPO (beta_SimPO = 2.0, gamma = 0.30):
    #   r_SimPO(y_w) = (2.0 / 750) * (-825.00) = -2.20
    #   r_SimPO(y_l) = (2.0 / 375) * (-506.25) = -2.70
    #   delta_SimPO = -2.20 - (-2.70) - 0.30 = +0.2000 > 0, loss = ln(1 + exp(-0.20)) = 0.598139
    len_w, len_l = 750, 375
    avg_w, avg_l = -1.10, -1.35
    ref_w, ref_l = -1.02, -1.42
    sum_w, sum_l = avg_w * len_w, avg_l * len_l
    shift_w, shift_l = (avg_w - ref_w) * len_w, (avg_l - ref_l) * len_l
    beta_dpo = 0.1
    r_dpo_w, r_dpo_l = beta_dpo * shift_w, beta_dpo * shift_l
    dpo_margin = r_dpo_w - r_dpo_l
    dpo_loss = math.log1p(math.exp(-dpo_margin))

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
    card_h = 548.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Card: Standard DPO (30 s vs 15 s Length-Sum Bias Flip) ----------------
    lx = pad_x
    ix, iy, iw, _ = c.card(
        lx, y_cur, col_w, card_h,
        header="(a) 标准 DPO：未归一化求和 → 30 s 长优语音双重翻号",
        color="red", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    # Formula banner
    c.rect(ix, iy + 2, iw, 32, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=5)
    c.text(ix + iw / 2.0, iy + 18, "r_DPO(y) = β · Σ [ ln π_θ(y_t) − ln π_ref(y_t) ]   (β = 0.1，未除 |y|)", size=10.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    # Compact 5-column comparison table (aligned with Ch12 L330–L335)
    tbl_y = iy + 42
    c.rect(ix, tbl_y, iw, 78, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.line(ix, tbl_y + 25, ix + iw, tbl_y + 25, stroke=PALETTE["line"], stroke_width=0.9)
    c.line(ix, tbl_y + 52, ix + iw, tbl_y + 52, stroke=PALETTE["line"], stroke_width=0.8)

    cols_l = [ix + 8, ix + 114, ix + 182, ix + 314, ix + 406]
    hdr_l = ["候选语音 (25 Hz)", "长度 |y|", "均似然 (现 / 参)", "总似然 Σln", "参考总偏移"]
    for cx_i, h_txt in zip(cols_l, hdr_l):
        c.text(cx_i, tbl_y + 13, h_txt, size=9.0, fill=PALETTE["ink_3"], weight=700)

    row_w_l = ["长优 y_w (30 s)", "750 tok", "-1.10 / -1.02", "-825.00", "-60.00 (翻负)"]
    row_l_l = ["短劣 y_l (15 s)", "375 tok", "-1.35 / -1.42", "-506.25", "+26.25 (偏正)"]
    for cx_i, v_txt in zip(cols_l, row_w_l):
        is_hi = ("y_w" in v_txt or "-825" in v_txt or "-60" in v_txt)
        c.text(
            cx_i, tbl_y + 39, v_txt, size=9.1,
            fill=SEMANTIC["red"]["dark"] if ("-825" in v_txt or "-60" in v_txt) else (SEMANTIC["green"]["dark"] if "y_w" in v_txt else PALETTE["ink_2"]),
            weight=700 if is_hi else 600,
            mono=("-" in v_txt or "+" in v_txt or "tok" in v_txt),
        )
    for cx_i, v_txt in zip(cols_l, row_l_l):
        is_hi = ("y_l" in v_txt or "+26" in v_txt)
        c.text(
            cx_i, tbl_y + 65, v_txt, size=9.1,
            fill=SEMANTIC["amber"]["dark"] if ("y_l" in v_txt or "+26" in v_txt) else PALETTE["ink_2"],
            weight=700 if is_hi else 600,
            mono=("-" in v_txt or "+" in v_txt or "tok" in v_txt),
        )

    # Sub-chart 1 (Left): Path 1 — Unnormalized Total Log-Likelihood (-900 .. 0 nats, strict linear)
    c1_y = tbl_y + 88
    c1_h = 128.0
    c.rect(ix, c1_y, iw, c1_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(ix + 10, c1_y + 14, "路径一：未归一化总似然倒挂（严格线性刻度 −900 → 0 nats）", size=9.4, fill=PALETTE["ink_2"], weight=700)

    bx_l = ix + 104.0
    bx_r = ix + iw - 18.0
    bw_l = bx_r - bx_l
    sum_min, sum_max = -900.0, 0.0

    def x_sum(v: float) -> float:
        return bx_l + (v - sum_min) / (sum_max - sum_min) * bw_l

    g1_y0, g1_y1 = c1_y + 28.0, c1_y + 100.0
    for tk in [-900, -750, -600, -450, -300, -150, 0]:
        xx = x_sum(float(tk))
        c.line(xx, g1_y0, xx, g1_y1, stroke=PALETTE["ink_2"] if tk == 0 else PALETTE["grid"], stroke_width=1.2 if tk == 0 else 0.9)
        c.text(xx, g1_y1 + 13, str(tk), size=8.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.line(bx_l, g1_y1, bx_r + 3, g1_y1, stroke=PALETTE["ink_2"], stroke_width=1.0)

    # Bar 1: y_w = -825.00 (drawn strictly from 0 leftward to -825.00)
    b11_y = g1_y0 + 7.0
    c.text(bx_l - 8, b11_y + 11, "长优 y_w (750)", size=9.1, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.rect(x_sum(sum_w), b11_y, x_sum(0.0) - x_sum(sum_w), 22, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.4, rx=3)
    c.text(x_sum(sum_w) + 8, b11_y + 11, "−825.00 nats (长句总似然反更低)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start", mono=True)

    # Bar 2: y_l = -506.25 (drawn strictly from 0 leftward to -506.25)
    b12_y = g1_y0 + 42.0
    c.text(bx_l - 8, b12_y + 11, "短劣 y_l (375)", size=9.1, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")
    c.rect(x_sum(sum_l), b12_y, x_sum(0.0) - x_sum(sum_l), 22, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, rx=3)
    c.text(x_sum(sum_l) + 8, b12_y + 11, "−506.25 nats", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start", mono=True)

    # Highlight exact -318.75 nats gap between -825.00 and -506.25 in clean left space of Bar 2
    c.line(x_sum(sum_w), b11_y + 23, x_sum(sum_w), b12_y + 18, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1, dash="3,2")
    c.line(x_sum(sum_l) - 3, b12_y + 13, x_sum(sum_w) + 4, b12_y + 13, stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, arrow_end="red")
    c.text((x_sum(sum_w) + x_sum(sum_l)) / 2.0, b12_y + 1, "差 −318.75 nats", size=8.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    # Sub-chart 2 (Left): Path 2 — Reference Shift & Implicit Reward r_DPO (strict linear -72 .. +68)
    c2_y = c1_y + c1_h + 10.0
    c2_h = 128.0
    c.rect(ix, c2_y, iw, c2_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(ix + 10, c2_y + 14, "路径二：参考总偏移按长度放大 → 乘 β = 0.1 得 Δ_DPO = −8.625", size=9.4, fill=PALETTE["ink_2"], weight=700)

    off_min, off_max = -72.0, 68.0

    def x_off(v: float) -> float:
        return bx_l + (v - off_min) / (off_max - off_min) * bw_l

    g2_y0, g2_y1 = c2_y + 28.0, c2_y + 100.0
    for tk in [-60, -30, 0, 30, 60]:
        xx = x_off(float(tk))
        is_z = (tk == 0)
        c.line(xx, g2_y0, xx, g2_y1, stroke=PALETTE["ink_2"] if is_z else PALETTE["grid"], stroke_width=1.4 if is_z else 0.9)
        lbl_tk = "0" if is_z else f"{tk:+d} ({tk*0.1:+.1f})"
        c.text(xx, g2_y1 + 13, lbl_tk, size=8.1, fill=PALETTE["ink_2"] if is_z else PALETTE["ink_3"], weight=700 if is_z else 400, anchor="middle", mono=True)
    c.line(bx_l, g2_y1, bx_r + 3, g2_y1, stroke=PALETTE["ink_2"], stroke_width=1.0)

    x0_off = x_off(0.0)
    b21_y = g2_y0 + 7.0
    c.text(bx_l - 8, b21_y + 11, "长优 y_w (750)", size=9.1, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.rect(x_off(shift_w), b21_y, x0_off - x_off(shift_w), 22, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, rx=3)
    c.text((x_off(shift_w) + x0_off) / 2.0, b21_y + 11, "−60.00 (r=−6.00)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    b22_y = g2_y0 + 42.0
    c.text(bx_l - 8, b22_y + 11, "短劣 y_l (375)", size=9.1, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")
    c.rect(x0_off, b22_y, x_off(shift_l) - x0_off, 22, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, rx=3)
    c.text(x_off(shift_l) + 6, b22_y + 11, "+26.25 (r=+2.625)", size=8.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start", mono=True)
    # Note flip margin in clean left area of row 2
    c.text(x0_off - 8, b22_y + 11, "Δ_DPO = −8.625 (翻号!)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

    # Verdict callout inside left card
    vy = c2_y + c2_h + 10.0
    vh = 82.0
    c.rect(ix, vy, iw, vh, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, rx=6)
    c.text(ix + 12, vy + 18, f"✗ DPO 长度偏置翻号：Δ_DPO = 0.1 × (−60.00 − 26.25) = −8.625 < 0", size=9.5, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    v_lines_l = wrap_text(
        f"长优解 y_w 每步均似然高出 +0.25，但未归一化求和把总似然拉低 318.75 nats、把微小负偏放大成 −60.00，损失暴涨至 {dpo_loss:.4f}，反而惩罚更优质的长语音；且须常驻参考模型 π_ref。",
        iw - 24, font_size=9.2,
    )
    c.multiline_text(ix + 12, vy + 31, v_lines_l, size=9.2, line_height=1.36, fill=PALETTE["ink_2"])

    # ---------------- Right Card: SimPO (1/|y| Length-Normalized, Same 30 s / 15 s Pair) ----------------
    rx = pad_x + col_w + col_gap
    ix2, iy2, iw2, _ = c.card(
        rx, y_cur, col_w, card_h,
        header="(b) SimPO：按长度 1/|y| 均值归一化 + 边距 γ → 扶正并缩放不变",
        color="green", fill=PALETTE["surface"], header_h=32.0, header_size=11.8,
    )

    # Formula banner
    c.rect(ix2, iy2 + 2, iw2, 32, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=5)
    c.text(ix2 + iw2 / 2.0, iy2 + 18, "r_SimPO(y) = (β_SimPO / |y|) · Σ ln π_θ(y_t)   (β_SimPO = 2.0, γ = 0.30)", size=9.9, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Compact 5-column comparison table (same 30 s / 15 s pair)
    c.rect(ix2, tbl_y, iw2, 78, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.line(ix2, tbl_y + 25, ix2 + iw2, tbl_y + 25, stroke=PALETTE["line"], stroke_width=0.9)
    c.line(ix2, tbl_y + 52, ix2 + iw2, tbl_y + 52, stroke=PALETTE["line"], stroke_width=0.8)

    cols_r = [ix2 + 8, ix2 + 114, ix2 + 182, ix2 + 286, ix2 + 394]
    hdr_r = ["同一语音对", "长度 |y|", "总似然 Σln", "归一化均值 /|y|", "SimPO 奖励"]
    for cx_i, h_txt in zip(cols_r, hdr_r):
        c.text(cx_i, tbl_y + 13, h_txt, size=9.0, fill=PALETTE["ink_3"], weight=700)

    row_w_r = ["长优 y_w (30 s)", "750 tok", "-825.00", "-1.10 / tok", "-2.20 (胜出 ✓)"]
    row_l_r = ["短劣 y_l (15 s)", "375 tok", "-506.25", "-1.35 / tok", "-2.70 (落后)"]
    for cx_i, v_txt in zip(cols_r, row_w_r):
        is_hi = ("y_w" in v_txt or "-1.10" in v_txt or "-2.20" in v_txt)
        c.text(
            cx_i, tbl_y + 39, v_txt, size=9.1,
            fill=SEMANTIC["green"]["dark"] if is_hi else PALETTE["ink_2"],
            weight=700 if is_hi else 600,
            mono=("-" in v_txt or "tok" in v_txt),
        )
    for cx_i, v_txt in zip(cols_r, row_l_r):
        is_hi = ("y_l" in v_txt or "-2.70" in v_txt)
        c.text(
            cx_i, tbl_y + 65, v_txt, size=9.1,
            fill=SEMANTIC["amber"]["dark"] if is_hi else PALETTE["ink_2"],
            weight=700 if is_hi else 600,
            mono=("-" in v_txt or "tok" in v_txt),
        )

    # Sub-chart 1 (Right): Strict Linear Length-Normalized Reward (-3.0 .. 0.0) + Margin Decomposition
    c.rect(ix2, c1_y, iw2, c1_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(ix2 + 10, c1_y + 14, "长度归一化奖励与边距分解（线性刻度 −3.0 → 0.0，越靠右越高）", size=9.4, fill=PALETTE["ink_2"], weight=700)

    rx_l = ix2 + 104.0
    rx_r = ix2 + iw2 - 18.0
    rw_l = rx_r - rx_l
    sim_min, sim_max = -3.0, 0.0

    def x_sim(v: float) -> float:
        return rx_l + (v - sim_min) / (sim_max - sim_min) * rw_l

    for tk in [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]:
        xx = x_sim(tk)
        c.line(xx, g1_y0, xx, g1_y1, stroke=PALETTE["ink_2"] if abs(tk) < 1e-6 else PALETTE["grid"], stroke_width=1.2 if abs(tk) < 1e-6 else 0.9)
        c.text(xx, g1_y1 + 13, f"{tk:.1f}", size=8.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.line(rx_l, g1_y0 - 2, rx_l, g1_y1, stroke=PALETTE["ink_2"], stroke_width=1.0)
    c.line(rx_l, g1_y1, rx_r + 3, g1_y1, stroke=PALETTE["ink_2"], stroke_width=1.0, arrow_end="ink")

    # Bar 1: y_w = -2.20 (0.80 above -3.0 floor)
    c.text(rx_l - 8, b11_y + 11, "长优 y_w (750)", size=9.1, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.rect(rx_l, b11_y, x_sim(r_sim_w) - rx_l, 22, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, rx=3)
    c.text(x_sim(r_sim_w) + 8, b11_y + 11, "−2.20（奖励更高 +0.50）", size=8.9, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start", mono=True)

    # Bar 2: y_l = -2.70 (0.30 above -3.0 floor) + exact linear γ=0.30 & Δ=+0.2000 segments!
    c.text(rx_l - 8, b12_y + 11, "短劣 y_l (375)", size=9.1, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")
    c.rect(rx_l, b12_y, x_sim(r_sim_l) - rx_l, 22, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, rx=3)
    # Dashed margin segment γ = 0.30 from -2.70 to -2.40
    c.rect(x_sim(r_sim_l), b12_y + 3, x_sim(r_sim_l + sim_gamma) - x_sim(r_sim_l), 16, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.0, dash="3,2", rx=2)
    # Net positive margin Δ_SimPO = +0.2000 from -2.40 to -2.20
    c.rect(x_sim(r_sim_l + sim_gamma), b12_y + 3, x_sim(r_sim_w) - x_sim(r_sim_l + sim_gamma), 16, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=2)
    c.text(x_sim(r_sim_w) + 8, b12_y + 11, "−2.70 | 扣 γ=0.30 余 Δ=+0.2000", size=8.7, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start", mono=True)

    # Sub-chart 2 (Right): Length-Scale Invariance Verification (0.00 .. 0.30, strict linear)
    c.rect(ix2, c2_y, iw2, c2_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(ix2 + 10, c2_y + 14, "长度缩放不变性验算：不同音频长度下净边距 Δ_SimPO 严格恒等", size=9.4, fill=PALETTE["ink_2"], weight=700)

    inv_max = 0.30

    def x_inv(v: float) -> float:
        return rx_l + (v / inv_max) * rw_l

    for tk in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        xx = x_inv(tk)
        is_target = abs(tk - 0.20) < 1e-6
        c.line(xx, g2_y0, xx, g2_y1, stroke=SEMANTIC["green"]["fg"] if is_target else PALETTE["grid"], stroke_width=1.4 if is_target else 0.9, dash="4,3" if is_target else "")
        c.text(xx, g2_y1 + 13, f"+{tk:.2f}" if tk > 0 else "0.00", size=8.4, fill=SEMANTIC["green"]["dark"] if is_target else PALETTE["ink_3"], weight=700 if is_target else 400, anchor="middle", mono=True)
    c.line(rx_l, g2_y0 - 2, rx_l, g2_y1, stroke=PALETTE["ink_2"], stroke_width=1.1)
    c.line(rx_l, g2_y1, rx_r + 3, g2_y1, stroke=PALETTE["ink_2"], stroke_width=1.0, arrow_end="ink")

    inv_rows = [
        ("30s/15s (750/375)", "+0.2000 · 损失 0.5981", "green"),
        ("短例 (160/80 tok)", "+0.2000 · 缩放误差 0.0", "teal"),
        ("倍增 (320/160 tok)", "+0.2000 · 缩放误差 0.0", "teal"),
    ]
    inv_step = (g2_y1 - g2_y0) / 3.0
    for idx, (r_lbl, r_val, r_col) in enumerate(inv_rows):
        ry_i = g2_y0 + idx * inv_step + 3.0
        bh_i = inv_step - 6.0
        tok = color_token(r_col)
        c.text(rx_l - 8, ry_i + bh_i / 2.0, r_lbl, size=8.5, fill=tok["dark"], weight=700, anchor="end")
        w_inv = x_inv(sim_margin) - rx_l
        c.rect(rx_l, ry_i, w_inv, bh_i, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=3)
        c.text(rx_l + w_inv - 7, ry_i + bh_i / 2.0, r_val, size=8.4, fill=tok["dark"], weight=700, anchor="end", mono=True)

    # Verdict callout inside right card
    c.rect(ix2, vy, iw2, vh, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.3, rx=6)
    c.text(ix2 + 12, vy + 18, f"✓ SimPO 均值归一扶正：Δ_SimPO = (−2.20) − (−2.70) − 0.30 = +0.2000 > 0", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    v_lines_r = wrap_text(
        f"按 1/|y| 均值归一化彻底剥离 2× 时长干扰，直接按每 token 真实似然排序（−1.10 > −1.35）；扣边距 γ = 0.30 得损失 {sim_loss:.4f}，免常驻参考模型 π_ref 且长度缩放完全不变。",
        iw2 - 24, font_size=9.2,
    )
    c.multiline_text(ix2 + 12, vy + 31, v_lines_r, size=9.2, line_height=1.36, fill=PALETTE["ink_2"])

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

    title = "音频在线强化学习三核心机制：GRPO 组相对优势、概率比裁剪窗与 DiffRO 直通梯度（Ch13 §13.1–§13.2）"
    subtitle = "三面板打通零 Critic 组内相对优势（G=4）、1 ± ε 信任域裁剪安全窗，以及绕开离散采样不可微障碍的 Gumbel-ST 旁路与连续流路线"
    footer = (
        "路线分工：黑盒不可微指标（WER/tIoU/规则校验）走 GRPO 组采样 + 1±ε 裁剪（配合 DAPO 放宽上界或 SAPO 软门控防死区）；"
        "拥有冻结可微 token 奖励器（MTR）时走 DiffRO Gumbel-ST 直传梯度（免声码器解码，甜蜜温度 T_g = 0.5–1.0）；连续流匹配 TTS 走 FlowTTS-GRPO（ODE→SDE）或 DiffusionNFT。"
    )

    col_gap = 16.0
    col_w = (avail_w - 2 * col_gap) / 3.0
    card_h = 452.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + card_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Panel (a): GRPO G=4 Group Relative Advantage ----------------
    c1x = pad_x
    ix1, iy1, iw1, _ = c.card(
        c1x, y_cur, col_w, card_h,
        header="(a) GRPO 组采样（G=4 · 零 Critic 省显存）",
        color="teal", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c1x + col_w / 2.0, iy1 + 8, "A_j = (r_j − μ_R) / σ_R   (总体标准差 ddof=0)", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    # Stats bar: μ_R = 0.60, σ_R = 0.374
    c.rect(ix1, iy1 + 22, iw1, 24, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.0, rx=4)
    c.text(ix1 + iw1 / 2.0, iy1 + 34, "同提示采样 4 轨：μ_R = 0.60 · σ_R = 0.374 · 省 Critic 45%显存", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # Bidirectional linear bar chart (-2.0 .. +2.0)
    p1_y = iy1 + 56
    p1_h = 204.0
    c.rect(ix1, p1_y, iw1, p1_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    ax_l = ix1 + 78.0
    ax_r = ix1 + iw1 - 14.0
    a_min, a_max = -2.0, 1.8

    def xa(v: float) -> float:
        return ax_l + (v - a_min) / (a_max - a_min) * (ax_r - ax_l)

    y_g0 = p1_y + 18.0
    y_g1 = p1_y + p1_h - 32.0
    for tk in [-1.6, -0.8, 0.0, 0.8, 1.6]:
        xx = xa(tk)
        is_zero = abs(tk) < 1e-6
        c.line(xx, y_g0, xx, y_g1, stroke=PALETTE["ink_2"] if is_zero else PALETTE["grid"], stroke_width=1.3 if is_zero else 0.9)
        c.text(xx, y_g1 + 11, f"{tk:+.1f}" if tk != 0 else "0", size=8.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Ch13 §13.1.3 exact values: r=[1.0, 0.8, 0.6, 0.0], mean=0.60, std=sqrt(0.14)=0.374166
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
        c.text(ax_l - 8, cy_r, lbl, size=9.2, fill=tok["dark"], weight=700, anchor="end", mono=True)
        if abs(adv) < 1e-3:
            c.circle(x0, cy_r, 4.0, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.0)
            c.text(x0 + 8, cy_r, "0.00 (中性)", size=8.8, fill=tok["dark"], weight=700, mono=True)
        elif adv > 0:
            bw = xa(adv) - x0
            c.rect(x0, cy_r - 10, bw, 20, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=3)
            c.text(x0 + bw + 5, cy_r, f"{adv:+.2f}", size=8.8, fill=tok["dark"], weight=700, mono=True)
        else:
            bw = x0 - xa(adv)
            c.rect(xa(adv), cy_r - 10, bw, 20, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.3, rx=3)
            c.text(xa(adv) + bw / 2.0, cy_r, f"{adv:+.2f}", size=8.8, fill=tok["dark"], weight=700, anchor="middle", mono=True)

    c.text((ax_l + ax_r) / 2.0, y_g1 + 23, "组内标准化相对优势 A_j（严格零和 Σ A_j = 0）", size=8.6, fill=PALETTE["ink_3"], anchor="middle")

    # Takeaways for Panel (a)
    b_a = [
        "零 Critic 架构：直接拿同提示 G 条回复均值作基线，省下约 40–50% 显存。",
        "零方差坍塌警示：若组内全对或全错（σ_R=0），所有优势归零、梯度停转，需动态课程过滤。",
    ]
    cy = p1_y + p1_h + 12
    for item in b_a:
        lines = wrap_text(f"• {item}", iw1, font_size=9.5)
        cy += c.multiline_text(ix1, cy, lines, size=9.5, line_height=1.38, fill=PALETTE["ink_2"]) + 8
    svg_badge(c, c1x + col_w / 2.0, y_cur + card_h - 16, "黑盒可验证奖励 · 免价值网络", color="teal", font_size=9.2, anchor="middle", mono=False)

    # ---------------- Panel (b): PPO / GRPO 1±ε Probability Ratio Clip Window ----------------
    c2x = pad_x + col_w + col_gap
    ix2, iy2, iw2, _ = c.card(
        c2x, y_cur, col_w, card_h,
        header="(b) 1 ± ε 概率比裁剪安全窗（ε = 0.20）",
        color="indigo", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c2x + col_w / 2.0, iy2 + 8, "L_clip = min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.rect(ix2, iy2 + 22, iw2, 24, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=4)
    c.text(ix2 + iw2 / 2.0, iy2 + 34, "安全信任域 ρ ∈ [0.80, 1.20] · 防止单步离策略拉崩", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    p2_y = iy2 + 56
    p2_h = 204.0
    c.rect(ix2, p2_y, iw2, p2_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    gx0 = ix2 + 44.0
    gx1 = ix2 + iw2 - 14.0
    gy_top = p2_y + 18.0
    gy_bot = p2_y + p2_h - 32.0
    rho_min, rho_max = 0.4, 1.6
    lv_min, lv_max = -1.6, 1.6

    def xr(rho: float) -> float:
        return gx0 + (rho - rho_min) / (rho_max - rho_min) * (gx1 - gx0)

    def yl(val: float) -> float:
        return gy_bot - (val - lv_min) / (lv_max - lv_min) * (gy_bot - gy_top)

    # Shaded safe trust window [0.8, 1.2]
    c.rect(xr(0.8), gy_top, xr(1.2) - xr(0.8), gy_bot - gy_top, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.95)
    c.line(xr(0.8), gy_top, xr(0.8), gy_bot, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")
    c.line(xr(1.2), gy_top, xr(1.2), gy_bot, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.2, dash="4,3")

    # Grid lines
    for yv in [-1.2, -0.8, 0.0, 0.8, 1.2]:
        yy = yl(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["ink_3"] if abs(yv) < 1e-6 else PALETTE["grid"], stroke_width=1.0 if abs(yv) < 1e-6 else 0.85)
        c.text(gx0 - 6, yy, f"{yv:+.1f}" if yv != 0 else "0", size=8.2, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [0.4, 0.8, 1.0, 1.2, 1.6]:
        xx = xr(xv)
        c.text(xx, gy_bot + 11, f"{xv:.1f}", size=8.4, fill=SEMANTIC["indigo"]["dark"] if xv in (0.8, 1.2) else PALETTE["ink_3"], weight=700 if xv in (0.8, 1.2) else 400, anchor="middle", mono=True)

    # Curve 1: A = +1 -> min(rho, clip(rho, 0.8, 1.2))
    rhos = [rho_min + i * (rho_max - rho_min) / 60.0 for i in range(61)]
    pts_pos = [(xr(r), yl(min(r, max(0.8, min(1.2, r))))) for r in rhos]
    # Curve 2: A = -1 -> min(-rho, -clip(rho, 0.8, 1.2))
    pts_neg = [(xr(r), yl(min(-r, -max(0.8, min(1.2, r))))) for r in rhos]
    svg_polyline(c, pts_pos, stroke=SEMANTIC["green"]["fg"], stroke_width=2.3)
    svg_polyline(c, pts_neg, stroke=SEMANTIC["red"]["fg"], stroke_width=2.2, dash="6,3")

    # Anchor dots from Ch13 §13.2.1 (rho=1.105 active, rho=1.284 clipped, rho=0.741 clipped)
    c.circle(xr(1.105), yl(1.105), 3.8, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(xr(1.284), yl(1.20), 4.2, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(xr(0.741), yl(-0.80), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    # Clear labels inside open quadrants
    c.text(xr(1.40), yl(1.40), "A > 0 上裁剪平台", size=8.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(xr(1.40), yl(0.95), "导数 = 0 (防过推)", size=8.2, fill=SEMANTIC["amber"]["dark"], weight=600, anchor="middle")
    c.text(xr(0.60), yl(-0.56), "A < 0 下裁剪平台", size=8.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(xr(0.60), yl(-1.04), "导数 = 0 (防过压)", size=8.2, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")
    c.text(xr(1.00), yl(0.28), "安全窗", size=8.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.line(gx0, gy_top - 2, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.1)
    c.line(gx0, gy_bot, gx1 + 4, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text((gx0 + gx1) / 2.0, gy_bot + 23, "重要性比率 ρ = π_θ / π_old（1−ε = 0.8, 1+ε = 1.2）", size=8.6, fill=PALETTE["ink_3"], anchor="middle")

    b_b = [
        "硬截断保护：正优势在 ρ > 1.20 处锁平、负优势在 ρ < 0.80 处锁平，截断极端离策略梯度。",
        "2025–2026 升级：DAPO 放宽上界至 1.28 鼓励探索，SAPO 用连续软门控消除 MoE 硬截断死区。",
    ]
    cy = p2_y + p2_h + 12
    for item in b_b:
        lines = wrap_text(f"• {item}", iw2, font_size=9.5)
        cy += c.multiline_text(ix2, cy, lines, size=9.5, line_height=1.38, fill=PALETTE["ink_2"]) + 8
    svg_badge(c, c2x + col_w / 2.0, y_cur + card_h - 16, "离策略安全护栏 · DAPO/SAPO", color="indigo", font_size=9.2, anchor="middle", mono=False)

    # ---------------- Panel (c): DiffRO Gumbel-ST Bypass & Audio-Native Continuous Routes ----------------
    c3x = pad_x + 2 * (col_w + col_gap)
    ix3, iy3, iw3, _ = c.card(
        c3x, y_cur, col_w, card_h,
        header="(c) DiffRO 直通梯度旁路 & 连续音频路线",
        color="amber", fill=PALETTE["surface"], header_h=32.0, header_size=11.6,
    )
    c.text(c3x + col_w / 2.0, iy3 + 8, "y_ST = y_hard + y_soft − sg(y_soft)", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    # Top diagram box: DiffRO forward (solid) + backward Gumbel-ST bypass (dashed red/amber)
    d3_y = iy3 + 22
    d3_h = 186.0
    c.rect(ix3, d3_y, iw3, d3_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    # 3 vertically stacked flow blocks inside left 62% + right Gumbel-ST backward bypass lane
    bx_m = ix3 + 10.0
    bw_m = iw3 * 0.57
    b1 = (d3_y + 12, 38, "① 声学策略 π_θ 输出 logits z_t", "teal")
    b2 = (d3_y + 72, 42, "② 离散采样 y_hard（不可微断崖）", "red")
    b3 = (d3_y + 136, 38, "③ 冻结 MTR（ASR / 情感 / 音质）", "indigo")

    for by_i, bh_i, txt_i, col_i in (b1, b2, b3):
        tok = color_token(col_i)
        c.rect(bx_m, by_i, bw_m, bh_i, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.25, rx=5)
        lines_b = wrap_text(txt_i, bw_m - 12, font_size=9.1, bold=True)
        c.multiline_text(bx_m + bw_m / 2.0, by_i + bh_i / 2.0, lines_b, size=9.1, line_height=1.28, fill=tok["dark"], weight=700, anchor="middle", v_align="middle")

    # Forward arrows on main chain
    xm = bx_m + bw_m / 2.0
    c.line(xm, d3_y + 50, xm, d3_y + 70, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")
    c.line(xm, d3_y + 114, xm, d3_y + 134, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")
    c.text(xm + 6, d3_y + 60, "前向硬采样", size=8.2, fill=PALETTE["ink_3"], anchor="start")
    c.text(xm + 6, d3_y + 124, "免声码器直查表", size=8.2, fill=PALETTE["ink_3"], anchor="start")

    # Right backward Gumbel-ST bypass path from ③ back to ①
    rx_lane = ix3 + iw3 - 26.0
    y_bot_mid = d3_y + 155.0
    y_top_mid = d3_y + 31.0
    bypass_d = f"M {_fmt(bx_m + bw_m)} {_fmt(y_bot_mid)} L {_fmt(rx_lane)} {_fmt(y_bot_mid)} L {_fmt(rx_lane)} {_fmt(y_top_mid)} L {_fmt(bx_m + bw_m + 3)} {_fmt(y_top_mid)}"
    c.path(bypass_d, fill="none", stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2, dash="5,3", arrow_end="amber", bounds=(bx_m + bw_m, y_top_mid, rx_lane, y_bot_mid))

    # Label pill on bypass lane
    pill_x = bx_m + bw_m + 10.0
    pill_w = iw3 - bw_m - 22.0
    c.rect(pill_x, d3_y + 66, pill_w, 54, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.1, rx=4)
    c.text(pill_x + pill_w / 2.0, d3_y + 80, "Gumbel-ST", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(pill_x + pill_w / 2.0, d3_y + 94, "直通梯度旁路", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(pill_x + pill_w / 2.0, d3_y + 109, "T_g = 0.5–1.0", size=8.4, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Bottom anchor card: Audio-native continuous routes (FlowTTS-GRPO & DiffusionNFT)
    anc_y = d3_y + d3_h + 12.0
    anc_h = 152.0
    c.rect(ix3, anc_y, iw3, anc_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
    c.rect(ix3 + 1, anc_y + 1, iw3 - 2, 24, fill=SEMANTIC["green"]["soft"], stroke="none", rx=5)
    c.text(ix3 + iw3 / 2.0, anc_y + 13, "音频原生连续流 / 扩散 RL 路线锚点", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.text(ix3 + 10, anc_y + 40, "• FlowTTS-GRPO（ODE → SDE）：", size=9.5, fill=SEMANTIC["green"]["dark"], weight=700)
    l_flow = wrap_text("把确定性流匹配改写为等价反向 SDE，注入微量高斯噪声换取步级可算对数似然与组采样探索。", iw3 - 20, font_size=9.1)
    h_f = c.multiline_text(ix3 + 10, anc_y + 52, l_flow, size=9.1, line_height=1.34, fill=PALETTE["ink_2"])

    y_nft = anc_y + 68 + h_f
    c.text(ix3 + 10, y_nft, "• DiffusionNFT（免似然前向加噪微调）：", size=9.5, fill=SEMANTIC["teal"]["dark"], weight=700)
    l_nft = wrap_text("跳过反向轨迹似然近似，直接在去噪速度场做正负样本隐式偏好优化，适配少步音频扩散。", iw3 - 20, font_size=9.1)
    c.multiline_text(ix3 + 10, y_nft + 12, l_nft, size=9.1, line_height=1.34, fill=PALETTE["ink_2"])

    svg_badge(c, c3x + col_w / 2.0, y_cur + card_h - 16, "可微旁路 + 连续流匹配原生扩展", color="amber", font_size=9.2, anchor="middle", mono=False)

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

    title = "流式分块延迟雪球（RTF = 1.05 vs 0.70）与 BigVGAN Snake 量化悬崖（Ch14 §14.1 & §14.3）"
    subtitle = "上栏展示 RTF 仅超 1.00 五个百分点如何滚出断音雪球；下栏揭示 Snake 周期激活高频放大机制，阐明声码器必须守住 FP16 红线"
    footer = (
        "生产红线（对齐 Ch14 §14.1.4 & §14.3.4）：实时流式按帧移核算必须留足 RTF ≤ 0.70 裕度抵御抖动；"
        "异构量化按子系统分治——LLM 主干（占权重 ~88%）可压至 INT4 / 1.6-bit 三值，编码器守 INT8 / W4A8，声码器仅占权重 1%–6% 却紧贴波形与 Snake 高频导数，必须守住 FP16 红线。"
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
    c.rect(gx0 + 8, ylag(80) - 22, 184, 18, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=3)
    c.text(gx0 + 100, ylag(80) - 13, "欠载红线 = 1 块帧移 (80 ms)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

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
        c.text(xx, g_y1 + 12, f"{dt}ms", size=8.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Track 1: RTF = 0.70 (56ms per 80ms slot -> 24ms idle gap!)
    r1_y = ty + 50.0
    c.text(gx_a0, r1_y - 10, "✓ RTF = 0.70（每块 56 ms，余 24 ms 弹性留白）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700)
    for k in range(4):
        s_t = k * 80.0
        c.rect(xg(s_t), r1_y, xg(s_t + 56.0) - xg(s_t), 24, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=3)
        c.text((xg(s_t) + xg(s_t + 56.0)) / 2.0, r1_y + 12, f"块{k+1}", size=8.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
        c.rect(xg(s_t + 56.0), r1_y + 3, xg(s_t + 80.0) - xg(s_t + 56.0), 18, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.7, dash="2,2", rx=2)

    # Track 2: RTF = 1.05 (84ms continuous back-to-back -> pushes past 80, 160, 240, 320 by +4, +8, +12, +16)
    r2_y = ty + 114.0
    c.text(gx_a0, r2_y - 10, "✗ RTF = 1.05（每块 84 ms，背靠背挤占下一死线）", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700)
    for k in range(4):
        s_t = k * 84.0
        e_t = (k + 1) * 84.0
        c.rect(xg(s_t), r2_y, xg(e_t) - xg(s_t), 24, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=3)
        c.text((xg(s_t) + xg(e_t)) / 2.0, r2_y + 12, f"块{k+1} (+{(k+1)*4})", size=8.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    c.text(right_x + right_w / 2.0, ty + th - 16, "虚线 = 扬声器硬播放死线（80 / 160 / 240 / 320 ms）", size=8.6, fill=PALETTE["ink_3"], anchor="middle")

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
    c.rect(sx0 + 8, sy_top + 2, 232, 42, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=4, opacity=0.94)
    c.line(sx0 + 16, sy_top + 14, sx0 + 36, sy_top + 14, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.3)
    c.text(sx0 + 42, sy_top + 14, "Snake(x), α=5", size=8.6, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)
    c.line(sx0 + 132, sy_top + 14, sx0 + 152, sy_top + 14, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="4,2")
    c.text(sx0 + 158, sy_top + 14, "导数 1+sin(10x)", size=8.4, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(sx0 + 16, sy_top + 32, sx0 + 36, sy_top + 32, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1)
    c.text(sx0 + 42, sy_top + 32, "INT4 二倍频杂散 (10×放大, δx=0.05)", size=8.4, fill=SEMANTIC["red"]["dark"], weight=700)

    # Callout box for phase shift math in lower-right
    c.rect(sx1 - 194, sy_bot - 44, 188, 38, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(sx1 - 186, sy_bot - 31, "2α·δx = 0.50 rad (≈28.6° 相偏)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(sx1 - 186, sy_bot - 15, "二阶导 2α·cos(2αx) 随 α 线性暴涨", size=8.4, fill=PALETTE["ink_2"])

    c.line(sx0, sy_top - 4, sx0, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(sx0, sy_bot, sx1 + 4, sy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((sx0 + sx1) / 2.0, sy_bot + 30, "激活输入 x（INT4 仅 15 级台阶，微小舍入被高频周期调制为金属杂散）", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right sub-panel (b2): Heterogeneous Subsystem Precision Redline Comparison
    c.rect(b2_x, by0 + 4, b2_w, bh0 - 12, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(b2_x + 12, by0 + 22, "全模态三子系统异构量化红线（Ch14 §14.3.4）", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700)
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
        svg_badge(c, b2_x + b2_w - 18, sy_c + 15, s_badge, color=s_col, font_size=8.4, anchor="end", mono=False)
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

    title = "单位超球面说话人向量几何：Codec 染色偏置为何导致 SIM-r 虚高反超 SIM-o（Ch15 §15.3.3）"
    subtitle = "左栏为球面截面示意（正交维 v1 指向纸外），展示 e_ref、e_resyn 与 e_gen 的染色偏转；右栏对照高保真编解码器 A 与强染色编解码器 B 的严格线性排名反转"
    footer = (
        "严格评测防作弊红线（对齐 Ch15 §15.2.2 & §15.3.3）：同一 Codec 把参考重建 e_resyn 与生成语音 e_gen 同步向染色轴 c 拉偏，"
        "余弦点积凭空多出 +β_col² 交叉染色红利；跨模型排名必须唯一采用 SIM-o（对齐原始真值 e_ref），严禁用 SIM-r 冒充音色保真度。"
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
    c.rect(ox + 14, oy + 4, 124, 34, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=4)
    c.text(ox + 22, oy + 15, "e_ref = u_s", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(ox + 22, oy + 29, "原始真实参考", size=8.5, fill=PALETTE["ink_2"])

    rx_t, ry_t = polar(ang_rec, R)
    c.rect(rx_t + 14, ry_t - 24, 198, 36, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, rx=4)
    c.text(rx_t + 22, ry_t - 12, "e_resyn (α=0.70, β_col = 0.72)", size=8.6, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)
    c.text(rx_t + 22, ry_t + 3, "重编码参考已染电子味", size=8.4, fill=PALETTE["ink_2"])

    gx_t, gy_t = polar(ang_gen, R)
    c.rect(gx_t + 14, gy_t - 22, 192, 36, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(gx_t + 22, gy_t - 10, "e_gen (γ=0.65, β_col = 0.72)", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(gx_t + 22, gy_t + 5, "生成语音携同源染色", size=8.4, fill=PALETTE["ink_2"])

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
    c.text(ix2 + 12, chart_y + 16, "严格线性余弦相似度对比（0.00 – 1.00 · Ch15 §15.3.3 闭式算例）", size=9.6, fill=PALETTE["ink_2"], weight=700)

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
        tw_v = estimate_text_width(v_lbl, 8.6, mono=True, bold=True, safety=1.12)
        if w_bar >= tw_v + 14.0:
            c.text(bx0 + w_bar - 7, ry + bh_i / 2.0, v_lbl, size=8.6, fill=tok["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(bx0 + w_bar + 6, ry + bh_i / 2.0, v_lbl, size=8.6, fill=tok["dark"], weight=700, anchor="start", mono=True)

    # Divider line between SIM-o group and SIM-r group
    mid_gy = gy0 + 2.0 * step_y
    c.line(ix2 + 8, mid_gy, bx1, mid_gy, stroke=PALETTE["line_strong"], stroke_width=1.0, dash="4,3")

    # Lower Anti-Cheat Redline Box
    red_y = chart_y + chart_h + 14.0
    red_h = ih2 - (red_y - iy2) - 4.0
    c.rect(ix2, red_y, iw2, red_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.35, rx=6)
    c.rect(ix2, red_y, 5.0, red_h, fill=SEMANTIC["red"]["fg"], stroke="none", rx=2)
    c.text(ix2 + 16, red_y + 20, "严格评测防作弊红线（四条音频评测红线 #2）", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700)
    c.line(ix2 + 16, red_y + 32, ix2 + iw2 - 14, red_y + 32, stroke=SEMANTIC["red"]["border"], stroke_width=0.9)

    rules = [
        "① 跨模型榜单只认 SIM-o：生成语音必须直接与未经过编解码器的原始参考 e_ref 算余弦。",
        "② 严禁混用口径：把自家 SIM-r（含染色红利）与竞品 SIM-o 并排对比属于典型病态榜单。",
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
#    Top: Three generations of audio watermarks vs neural codec laundering
#    Bottom: McAdams speaker anonymization in complex z-plane (pole angle φ^α)
# ---------------------------------------------------------------------------

def build_ch16_watermark_generations() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "三代音频水印抗神经 Codec 洗白演进与 McAdams 极点复平面声纹匿名化（Ch16 §16.3 & §16.5）"
    subtitle = "上栏对比三代水印穿越低码率神经编解码后的存活机理；下栏在 z 平面单位圆上精确展示极角幂弯曲 φ' = φ^α 如何改写共振峰比并保留可懂度"
    footer = (
        "安全与隐私双边界（对齐 Ch16 §16.3–§16.5）：溯源上线须采用“抗重编码内生/潜空间水印 + C2PA 文件头签名”双层绑定（但跨说话人语义重述仍会洗白信号级水印）；"
        "隐私脱敏若使用 McAdams 极点弯曲，必须每会话随机采样 α ∈ [0.76, 0.90]（固定 α 遇自适应重训攻击者 EER 会从 60.0% 跌至 6.8%）。"
    )

    top_h = 252.0
    bot_h = 310.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(36.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 16.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): Three Generations of Audio Watermarking ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 三代音频水印抗神经 Codec 重编码洗白演进（底部比例条为神经 RVQ 洗白后有效比特存活率）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    c_gap = 28.0
    box_w = (tw - 2 * c_gap) / 3.0
    box_y = ty + 6.0
    box_h = th - 14.0

    gens = [
        (
            "第一代 · 高频波形扩频贴片",
            "传统扩频 / 早期后置波形水印",
            [
                "机制：在高频掩蔽带叠加伪随机载波，无转码时 SNR 32.4 dB、BER 0%。",
                "弱点：低码率神经 RVQ 重合成抹平高频相位，BER 飙至 50.0%（等同随机猜）。",
            ],
            0.50,  # 1 - 0.500 bit survival (random chance)
            "50.0% (等同洗白 ✗)",
            "red",
        ),
        (
            "第二代 · 潜空间脏纸与感知掩蔽嵌入",
            "Latent-Mark 脏纸 · 含 AudioSeal 掩蔽衔接",
            [
                "机制：在 Codec 低频潜流形做 Costa 脏纸嵌入抵消宿主干扰，并衔接 AudioSeal 感知掩蔽实现精细定位。",
                "实测：经未见 4 层 RVQ 重编码后 16/16 比特全存（BER 0.0%），但极低码率仍衰减。",
            ],
            1.00,  # 16/16 = 100% in real speech ch17 audio manifest
            "100% (16/16 全存)",
            "amber",
        ),
        (
            "第三代 · 图拉普拉斯与 Cross-Codec 联合",
            "Redwing 离散 token 图谱 · Cross-Codec 训练",
            [
                "机制：按重编码替换亲和图构造 Fiedler 低频谱基植入 token 流（Redwing），并结合 Cross-Codec 信道联合训练。",
                "优势：天然抗重分词随机游走衰减，配合 C2PA 2.5 软绑定构成生产级双层防篡改溯源。",
            ],
            0.96,
            ">95% (抗重编码最优 ✓)",
            "green",
        ),
    ]

    for idx, (g_title, g_sub, bullets, surv, surv_lbl, col) in enumerate(gens):
        bx = tx + idx * (box_w + c_gap)
        tok = color_token(col)
        c.rect(bx, box_y, box_w, box_h, fill=tok["tint"], stroke=tok["border"], stroke_width=1.25, rx=6)
        c.rect(bx + 1, box_y + 1, box_w - 2, 26, fill=tok["soft"], stroke="none", rx=5)
        c.text(bx + box_w / 2.0, box_y + 14, g_title, size=10.4, fill=tok["dark"], weight=700, anchor="middle")
        c.text(bx + box_w / 2.0, box_y + 39, g_sub, size=9.0, fill=PALETTE["ink_3"], weight=600, anchor="middle")
        c.line(bx + 10, box_y + 50, bx + box_w - 10, box_y + 50, stroke=PALETTE["line"], stroke_width=0.8)

        cy_b = box_y + 58.0
        for b in bullets:
            lines = wrap_text(f"• {b}", box_w - 22, font_size=9.1)
            cy_b += c.multiline_text(bx + 11, cy_b, lines, size=9.1, line_height=1.34, fill=PALETTE["ink_2"]) + 6.0

        # Strict linear survival bar at bottom of card
        bar_y = box_y + box_h - 34.0
        c.text(bx + 11, bar_y - 8, "RVQ 重编码后比特正确率：", size=8.6, fill=PALETTE["ink_3"], weight=600)
        c.text(bx + box_w - 11, bar_y - 8, surv_lbl, size=8.8, fill=tok["dark"], weight=700, anchor="end", mono=True)
        bw_full = box_w - 22.0
        c.rect(bx + 11, bar_y + 4, bw_full, 12, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.9, rx=3)
        c.rect(bx + 11, bar_y + 4, bw_full * surv, 12, fill=tok["fg"], stroke="none", rx=3, opacity=0.88)

        # Evolution arrow between cards
        if idx < 2:
            ax1 = bx + box_w + 3
            ax2 = bx + box_w + c_gap - 4
            ay = box_y + box_h * 0.48
            c.line(ax1, ay, ax2, ay, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="ink")

    # ---------------- Bottom Panel (b): McAdams Anonymization in Complex z-Plane ----------------
    bot_y = y_cur + top_h + 16.0
    bx0, by0, bw0, bh0 = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) McAdams 声纹匿名化极点复平面示意（z 平面单位圆 |z|=1 · f_s = 16 kHz · α = 0.80 幂弯曲 φ' = φ^α）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.8,
    )

    # Left half: Complex z-plane unit circle (exact trig!)
    left_w_b = bw0 * 0.56
    right_x_b = bx0 + left_w_b + 18.0
    right_w_b = bw0 - left_w_b - 18.0

    # Unit circle center shifted slightly right of left border so full circle fits comfortably
    zcx = bx0 + 178.0
    zcy = by0 + bh0 / 2.0 - 2.0
    zr = 104.0

    # Background panel behind z-plane
    c.rect(bx0, by0 + 2, left_w_b, bh0 - 10, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)

    # Unit circle |z| = 1 (BIBO stability boundary)
    c.circle(zcx, zcy, zr, fill=PALETTE["surface"], stroke=PALETTE["ink_2"], stroke_width=1.4)
    # Inner faint circle r = 0.92 (pole radius track)
    c.circle(zcx, zcy, zr * 0.92, fill="none", stroke=PALETTE["line"], stroke_width=0.9)

    # Real & Imaginary axes
    c.line(zcx - zr - 26, zcy, zcx + zr + 32, zcy, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.line(zcx, zcy + zr + 18, zcx, zcy - zr - 20, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text(zcx + zr + 26, zcy - 15, "Re(z)", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text(zcx + 8, zcy - zr - 16, "Im(z)", size=9.2, fill=PALETTE["ink_2"], weight=700, mono=True)
    c.text(zcx - zr - 8, zcy + 14, "−1", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(zcx + zr + 6, zcy + 14, "+1", size=8.8, fill=PALETTE["ink_3"], anchor="start", mono=True)
    c.text(zcx - zr + 6, zcy - zr + 6, "|z| = 1 稳定圆", size=8.6, fill=PALETTE["ink_3"], weight=600)

    def zpt(r: float, rad: float) -> tuple[float, float]:
        return (zcx + zr * r * math.cos(rad), zcy - zr * r * math.sin(rad))

    # Fixed pivot ray at phi = 1.0 rad (57.3 deg, 2,546 Hz)
    fx, fy = zpt(1.12, 1.0)
    c.line(zcx, zcy, fx, fy, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.3, dash="4,3")
    fx_neg, fy_neg = zpt(1.06, -1.0)
    c.line(zcx, zcy, fx_neg, fy_neg, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.0, dash="3,3", opacity=0.65)
    c.text(fx + 6, fy - 4, "不动点 φ = 1 rad (2,546 Hz)", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700)

    # Exact pole angles from Ch16 §16.5.2 (fs=16 kHz, alpha=0.80):
    # F1: 800 Hz -> phi1 = 0.31416 rad (18.0 deg) -> phi1' = 0.31416^0.80 = 0.3960 rad (22.7 deg, 1,008 Hz, +208 Hz)
    # F3: 3200 Hz -> phi3 = 1.25664 rad (72.0 deg) -> phi3' = 1.25664^0.80 = 1.2005 rad (68.8 deg, 3,057 Hz, -143 Hz)
    alpha_mc = 0.80
    phi1 = 2.0 * math.pi * 800.0 / 16000.0
    phi1_p = phi1 ** alpha_mc
    phi3 = 2.0 * math.pi * 3200.0 / 16000.0
    phi3_p = phi3 ** alpha_mc

    def draw_pole_pair(r_p: float, ang_old: float, ang_new: float, col: str) -> None:
        tok = color_token(col)
        for sign in (+1.0, -1.0):
            ox, oy = zpt(r_p, sign * ang_old)
            nx, ny = zpt(r_p, sign * ang_new)
            # Old pole as crisp 'x'
            s = 4.2
            c.line(ox - s, oy - s, ox + s, oy + s, stroke=PALETTE["ink_3"], stroke_width=1.7)
            c.line(ox - s, oy + s, ox + s, oy - s, stroke=PALETTE["ink_3"], stroke_width=1.7)
            # Curved shift arrow from old to new
            c.line(ox, oy, nx, ny, stroke=tok["fg"], stroke_width=1.7)
            # New warped pole as solid colored circle
            c.circle(nx, ny, 4.8, fill=tok["fg"], stroke="#FFFFFF", stroke_width=1.3)

    draw_pole_pair(0.92, phi1, phi1_p, "teal")
    draw_pole_pair(0.90, phi3, phi3_p, "amber")

    # Real-axis frozen pole marker at (-0.82, 0)
    rx_p, ry_p = zpt(0.82, math.pi)
    c.circle(rx_p, ry_p, 4.2, fill=SEMANTIC["slate"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(rx_p + 10, ry_p + 16, "实极点冻结", size=8.2, fill=SEMANTIC["slate"]["dark"], weight=700, anchor="start")

    # Clear right-side callout annotations inside the z-plane box (zero overlap with circle!)
    an_x = zcx + zr + 42.0
    an_w = (bx0 + left_w_b) - an_x - 10.0

    # F1 annotation box
    f1_y = by0 + 132.0
    c.rect(an_x, f1_y, an_w, 56, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=5)
    c.text(an_x + 8, f1_y + 14, "低频 F1 (φ < 1 rad) 向外扩张", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(an_x + 8, f1_y + 30, "800 Hz → 1,008 Hz (+208 Hz)", size=8.8, fill=PALETTE["ink_2"], weight=600, mono=True)
    c.text(an_x + 8, f1_y + 45, "φ: 0.314 → 0.396 rad (r=0.92)", size=8.3, fill=PALETTE["ink_3"], mono=True)
    n1x, n1y = zpt(0.92, phi1_p)
    c.line(n1x + 5, n1y, an_x - 2, f1_y + 20, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1, dash="3,2")

    # F3 annotation box
    f3_y = by0 + 54.0
    c.rect(an_x, f3_y, an_w, 56, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, rx=5)
    c.text(an_x + 8, f3_y + 14, "高频 F3 (φ > 1 rad) 向内收缩", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(an_x + 8, f3_y + 30, "3,200 Hz → 3,057 Hz (−143 Hz)", size=8.8, fill=PALETTE["ink_2"], weight=600, mono=True)
    c.text(an_x + 8, f3_y + 45, "φ: 1.257 → 1.201 rad (r=0.90)", size=8.3, fill=PALETTE["ink_3"], mono=True)
    n3x, n3y = zpt(0.90, phi3_p)
    c.line(n3x + 5, n3y, an_x - 2, f3_y + 22, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.1, dash="3,2")

    # Legend at bottom-right of z-plane box
    c.text(an_x + 4, by0 + bh0 - 31, "× = 原始 LPC 复极点   ● = 弯曲后极点", size=8.6, fill=PALETTE["ink_2"], weight=600)
    c.text(an_x + 4, by0 + bh0 - 17, "保持 r < 1 且共轭对称 → 滤波器严格稳定", size=8.4, fill=PALETTE["ink_3"])

    # Right summary card: Why McAdams alters timbre while preserving intelligibility
    c.rect(right_x_b, by0 + 2, right_w_b, bh0 - 10, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(right_x_b + 12, by0 + 20, "为何“换了声纹、听得清字”？（源-滤波器解耦）", size=10.6, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.line(right_x_b + 12, by0 + 32, right_x_b + right_w_b - 12, by0 + 32, stroke=PALETTE["line"], stroke_width=0.9)

    mc_items = [
        ("① 改写声道共振峰比（隐匿声纹）", "以 φ = 1 rad 为枢纽，低于 2.55 kHz 上移、高于 2.55 kHz 下收；非均匀弯曲破坏声纹特征，较线性变调更难抵消。", "indigo"),
        ("② 保留声带激励残差（保住可懂度）", "分析滤波器抽出原始残差 E(z) 再经弯曲声道 1/Ã(z) 合成，音节节奏与语调完好；α=0.82 时可懂度保 93.7%、无知 ASV EER 达 60.0%。", "green"),
        ("③ 知情攻击者红线（必须随机化 α）", "若全站写死固定 α，攻击者用相同 α 重训声纹模型即可把 EER 击穿回 6.8%；上线须每会话随机采样 α ∈ [0.76, 0.90]。", "red"),
    ]
    my_c = by0 + 40.0
    for m_title, m_body, m_col in mc_items:
        tok = color_token(m_col)
        c.rect(right_x_b + 10, my_c, right_w_b - 20, 64, fill=tok["tint"], stroke=tok["border"], stroke_width=1.1, rx=5)
        c.text(right_x_b + 18, my_c + 13, m_title, size=9.6, fill=tok["dark"], weight=700)
        m_lines = wrap_text(m_body, right_w_b - 36, font_size=9.0)
        c.multiline_text(right_x_b + 18, my_c + 25, m_lines, size=9.0, line_height=1.32, fill=PALETTE["ink_2"])
        my_c += 70.0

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
