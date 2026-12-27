#!/usr/bin/env python3
"""Render the 9 Wave 4 interdisciplinary & proof-geometry vector SVG diagrams into figures/svg/.

Uses the warm-paper editorial SVG engine in scripts/svg_kit/layouts.py
(background #F6F4EE, card #FFFFFF, ink #14191F, 5 low-saturation semantic
hues, zero external assets, role="img" + <title>, strict XML well-formedness)
and runs automated XML, banned-phrase, bare-LaTeX-brace, and bounding-box
self-checks.

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/render_wave4_svgs.py
"""
from __future__ import annotations

import cmath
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
    "闭环",
    "分词器",
    "痛点",
)


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-3:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _polygon_path(pts: list[tuple[float, float]]) -> str:
    if not pts:
        return ""
    body = " L ".join(f"{_fmt(x)} {_fmt(y)}" for x, y in pts)
    return f"M {body} Z"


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


def _solve_linear_4x4(A: list[list[complex]], b: list[complex]) -> list[complex]:
    """Pure-Python complex 4x4 Gaussian elimination with partial pivoting (zero NumPy dependency)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= pv
        for r in range(n):
            if r == col:
                continue
            fac = M[r][col]
            for j in range(col, n + 1):
                M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_ch17_masked_diff_balance.svg
#    Physical balance scale + 1/tau conservation curve + reversed time tracks
# ---------------------------------------------------------------------------

def build_ch17_masked_diff_balance() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 16.0
    left_w = 620.0
    right_w = avail_w - left_w - col_gap

    title = "掩码扩散天平与流匹配时间轴"
    subtitle = "1/τ_{rev} 权重与掩码数抵消守恒，对照相反生成方向"
    desc_plain = "1/τ_rev 权重与掩码数抵消守恒，对照相反生成方向"
    footer = "掩码数∝τ_{rev}与权重1/τ_{rev}严格抵消守恒；掩码扩散 τ_{rev}: 1→0 生成，流匹配 τ: 0→1 生成。"

    top_h = 338.0
    bot_h = 214.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=desc_plain)
    # Render editorial header with math_sub_sup=True on subtitle for τ_{rev}
    top_y_hdr = 18.0
    c.rect(pad_x, top_y_hdr, 5, 38, fill=SEMANTIC["teal"]["fg"], rx=2)
    c.text(pad_x + 14, top_y_hdr + 12, title, size=16.5, fill=PALETTE["ink"], weight=700, serif=True, anchor="start")
    c.text(pad_x + 14, top_y_hdr + 32, subtitle, size=11.5, fill=PALETTE["ink_3"], weight=400, anchor="start", math_sub_sup=True)
    c.line(pad_x, top_y_hdr + 48, width - pad_x, top_y_hdr + 48, stroke=PALETTE["line"], stroke_width=1.0)
    y_cur = top_y_hdr + 48 + 14

    # ---------------- Top-Left Panel (a): Physical Fulcrum Balance Scale ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, top_h,
        header="(a) 4字填空天平（H=ln2）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.5,
    )

    mid_cx = lx + lw / 2.0
    left_cx = lx + 146.0
    right_cx = lx + lw - 146.0
    beam_y = ly + 152.0
    base_y = ly + lh - 14.0

    # Level balance badge at top center
    c.rect(mid_cx - 46.0, ly + 4.0, 92.0, 26.0, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, rx=13)
    c.text(mid_cx, ly + 17.0, "0° 平衡", size=10.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Central stand: base trapezoid + vertical pillar + fulcrum triangle
    base_d = _polygon_path([
        (mid_cx - 56.0, base_y),
        (mid_cx + 56.0, base_y),
        (mid_cx + 42.0, base_y - 16.0),
        (mid_cx - 42.0, base_y - 16.0),
    ])
    c.path(base_d, fill=SEMANTIC["slate"]["soft"], stroke=PALETTE["ink_2"], stroke_width=1.4,
           bounds=(mid_cx - 56.0, base_y - 16.0, mid_cx + 56.0, base_y))
    c.rect(mid_cx - 5.5, beam_y + 18.0, 11.0, base_y - 16.0 - (beam_y + 18.0), fill=SEMANTIC["slate"]["soft"], stroke=PALETTE["ink_2"], stroke_width=1.3, rx=2)

    # Fulcrum triangle & pointer needle up to 0°
    ful_d = _polygon_path([
        (mid_cx, beam_y - 2.0),
        (mid_cx - 22.0, beam_y + 28.0),
        (mid_cx + 22.0, beam_y + 28.0),
    ])
    c.path(ful_d, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.6,
           bounds=(mid_cx - 22.0, beam_y - 2.0, mid_cx + 22.0, beam_y + 28.0))
    c.line(mid_cx, beam_y - 6.0, mid_cx, ly + 36.0, stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, dash="3,2")
    c.circle(mid_cx, ly + 36.0, 3.0, fill=SEMANTIC["green"]["fg"], stroke="none")

    # Horizontal balance beam
    c.line(left_cx - 10.0, beam_y, right_cx + 10.0, beam_y, stroke=PALETTE["ink"], stroke_width=4.0)
    c.circle(mid_cx, beam_y, 6.2, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.6)
    c.circle(left_cx, beam_y, 4.6, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    c.circle(right_cx, beam_y, 4.6, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.3)

    def draw_scale_pan(
        cx_p: float,
        *,
        pan_title: str,
        col: str,
        tokens: list[tuple[str, bool]],
        calc_line: str,
        res_line: str,
    ) -> None:
        tok = color_token(col)
        c.text(cx_p, ly + 17.0, pan_title, size=10.4, fill=tok["dark"], weight=700, anchor="middle", math_sub_sup=True)

        # 4 character tiles sitting on the pan
        tw_t, th_t, gap_t = 48.0, 44.0, 8.0
        row_w = 4 * tw_t + 3 * gap_t
        sx0 = cx_p - row_w / 2.0
        sy0 = ly + 42.0
        for idx, (ch, is_m) in enumerate(tokens):
            bx_t = sx0 + idx * (tw_t + gap_t)
            if is_m:
                mtok = color_token("red")
                c.rect(bx_t, sy0, tw_t, th_t, fill=mtok["soft"], stroke=mtok["fg"], stroke_width=1.5, rx=5, dash="4,2")
                c.text(bx_t + tw_t / 2.0, sy0 + 22.0, "[M]", size=13.0, fill=mtok["dark"], weight=700, anchor="middle", mono=True)
            else:
                gtok = color_token("green")
                c.rect(bx_t, sy0, tw_t, th_t, fill=gtok["soft"], stroke=gtok["fg"], stroke_width=1.3, rx=5)
                c.text(bx_t + tw_t / 2.0, sy0 + 22.0, ch, size=14.8, fill=gtok["dark"], weight=700, anchor="middle")

        # Curved physical pan dish + support strut to beam
        pan_top = sy0 + th_t + 4.0
        pan_d = (
            f"M {_fmt(cx_p - 118.0)} {_fmt(pan_top)} "
            f"L {_fmt(cx_p + 118.0)} {_fmt(pan_top)} "
            f"Q {_fmt(cx_p + 102.0)} {_fmt(pan_top + 16.0)}, {_fmt(cx_p)} {_fmt(pan_top + 16.0)} "
            f"Q {_fmt(cx_p - 102.0)} {_fmt(pan_top + 16.0)}, {_fmt(cx_p - 118.0)} {_fmt(pan_top)} Z"
        )
        c.path(pan_d, fill=tok["soft"], stroke=tok["fg"], stroke_width=1.8,
               bounds=(cx_p - 118.0, pan_top, cx_p + 118.0, pan_top + 16.0))
        c.line(cx_p, pan_top + 16.0, cx_p, beam_y - 4.0, stroke=PALETTE["ink_2"], stroke_width=2.2)

        # Hanging weight plaque underneath beam
        c.line(cx_p, beam_y + 4.0, cx_p, beam_y + 24.0, stroke=tok["fg"], stroke_width=1.5, dash="3,2")
        pw_q, ph_q = 216.0, 56.0
        py_q = beam_y + 24.0
        c.rect(cx_p - pw_q / 2.0, py_q, pw_q, ph_q, fill=tok["tint"], stroke=tok["border"], stroke_width=1.3, rx=6)
        c.text(cx_p, py_q + 18.0, calc_line, size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
        c.text(cx_p, py_q + 40.0, res_line, size=11.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    draw_scale_pan(
        left_cx,
        pan_title="左盘 τ_{rev}=0.25",
        col="teal",
        tokens=[("今", False), ("天", False), ("下", True), ("雨", False)],
        calc_line="1掩×4.0",
        res_line="=2.773 nats",
    )
    draw_scale_pan(
        right_cx,
        pan_title="右盘 τ_{rev}=0.75",
        col="amber",
        tokens=[("今", False), ("天", True), ("下", True), ("雨", True)],
        calc_line="3掩×1.333",
        res_line="=2.773 nats",
    )

    c.text(mid_cx, base_y - 6.0, "支点", size=9.2, fill=PALETTE["ink"], weight=700, anchor="middle")

    # ---------------- Top-Right Panel (b): Inverse Conservation Curve ----------------
    rx0 = pad_x + left_w + col_gap
    tok_b = color_token("indigo")
    c.rect(rx0, y_cur, right_w, top_h, fill=PALETTE["surface"], stroke=tok_b["border"], stroke_width=1.35, rx=7.0)
    c.rect(rx0 + 1, y_cur + 1, right_w - 2, 30.0, fill=tok_b["fg"], stroke="none", rx=6.0)
    c.rect(rx0 + 1, y_cur + 24.0, right_w - 2, 7.0, fill=tok_b["fg"], stroke="none", rx=0)
    c.text(
        rx0 + right_w / 2.0,
        y_cur + 16.0,
        "(b) 反比守恒：τ_{rev}·(1/τ_{rev})≡1",
        size=11.5,
        fill="#FFFFFF",
        weight=700,
        anchor="middle",
        math_sub_sup=True,
    )
    rx, ry, rw, rh = rx0 + 12.0, y_cur + 40.0, right_w - 24.0, top_h - 48.0

    gx0 = rx + 42.0
    gx1 = rx + rw - 14.0
    gy_top = ry + 18.0
    gy_bot = ry + rh - 40.0
    tau_max = 1.06
    y_max = 4.6

    def mx_tau(t: float) -> float:
        return gx0 + (t / tau_max) * (gx1 - gx0)

    def my_v(v: float) -> float:
        return gy_bot - (v / y_max) * (gy_bot - gy_top)

    # Grid lines & ticks
    for yv in [1, 2, 3, 4]:
        yy = my_v(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8.0, yy, f"{yv}", size=9.0, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(gx0 - 8.0, gy_bot, "0", size=9.0, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for tv in [0.25, 0.50, 0.75, 1.0]:
        xx = mx_tau(tv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 14.0, f"{tv:g}", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Equal-area shaded rectangles under w(τ) = 1/τ:
    c.rect(
        mx_tau(0.0), my_v(4.0), mx_tau(0.25) - mx_tau(0.0), gy_bot - my_v(4.0),
        fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, dash="4,2", opacity=0.58,
    )
    c.rect(
        mx_tau(0.0), my_v(4.0 / 3.0), mx_tau(0.75) - mx_tau(0.0), gy_bot - my_v(4.0 / 3.0),
        fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.3, dash="4,2", opacity=0.58,
    )

    # Linear curve N_mask(τ) = 4τ (ascending)
    lin_pts = [(mx_tau(0.0), my_v(0.0)), (mx_tau(1.0), my_v(4.0))]
    svg_polyline(c, lin_pts, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.2, dash="6,3")

    # Hyperbola w(τ) = 1/τ (descending, τ in [0.22, 1.0])
    hyp_pts: list[tuple[float, float]] = []
    for k in range(85):
        tk = 0.22 + (1.0 - 0.22) * k / 84.0
        hyp_pts.append((mx_tau(tk), my_v(1.0 / tk)))
    svg_polyline(c, hyp_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.6)

    # Key points
    c.circle(mx_tau(0.25), my_v(4.0), 5.2, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx_tau(0.75), my_v(4.0 / 3.0), 5.2, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx_tau(0.25), my_v(1.0), 3.8, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(mx_tau(0.75), my_v(3.0), 3.8, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.1)

    # Area labels inside rectangles
    c.text(mx_tau(0.125), my_v(2.45), "0.25×4=1", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(mx_tau(0.50), my_v(0.62), "0.75×1.33=1", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    # Compact legend
    leg_x = mx_tau(0.45)
    leg_y = gy_top + 4.0
    c.rect(leg_x, leg_y, gx1 - leg_x - 2.0, 56.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5)
    c.line(leg_x + 10.0, leg_y + 15.0, leg_x + 32.0, leg_y + 15.0, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.4)
    c.text(leg_x + 38.0, leg_y + 15.0, "w(τ_{rev})=1/τ_{rev}", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True, math_sub_sup=True)
    c.line(leg_x + 10.0, leg_y + 33.0, leg_x + 32.0, leg_y + 33.0, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.1, dash="5,3")
    c.text(leg_x + 38.0, leg_y + 33.0, "N_{mask}=4τ_{rev}", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, mono=True, math_sub_sup=True)
    c.text(leg_x + 10.0, leg_y + 49.0, "阴影面积≡1", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700)

    # Axes
    c.line(gx0, gy_top - 4.0, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 4.0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text((gx0 + gx1) / 2.0, gy_bot + 29.0, "掩码率 τ_{rev}∈(0,1]", size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle", math_sub_sup=True)

    # ---------------- Bottom Panel (c): Reversed Time-Evolution Visual Tracks ----------------
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(c) 反向时间演化：掩码扩散 vs 流匹配",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.5,
    )

    lbl_w = 152.0
    trk_x0 = bx + lbl_w + 18.0
    trk_x1 = bx + bw - 10.0

    # --- Upper Track: Absorbing Masked Diffusion (Clean -> Masked) ---
    r1_y = by + 39.0
    c.rect(bx + 2.0, r1_y - 23.0, lbl_w, 46.0, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.2, rx=6)
    c.text(bx + 2.0 + lbl_w / 2.0, r1_y - 6.0, "掩码扩散", size=10.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(bx + 2.0 + lbl_w / 2.0, r1_y + 11.0, "推理 1→0", size=9.2, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    snap_specs = [
        ("τ_{rev}=0 干净", [("今", False), ("天", False), ("下", False), ("雨", False)]),
        ("0.25", [("今", False), ("天", False), ("下", True), ("雨", False)]),
        ("0.50", [("今", False), ("天", True), ("下", True), ("雨", False)]),
        ("0.75", [("今", False), ("天", True), ("下", True), ("雨", True)]),
        ("τ_{rev}=1 全掩", [("今", True), ("天", True), ("下", True), ("雨", True)]),
    ]
    n_snaps = len(snap_specs)
    mw_t, mh_t, mgap = 24.0, 26.0, 3.0
    group_w = 4 * mw_t + 3 * mgap
    span_w = trk_x1 - trk_x0 - group_w
    for s_idx, (slbl, toks) in enumerate(snap_specs):
        gx_s = trk_x0 + (s_idx / (n_snaps - 1)) * span_w
        gy_s = r1_y - mh_t / 2.0 - 4.0
        for ti, (ch, is_m) in enumerate(toks):
            tx_i = gx_s + ti * (mw_t + mgap)
            if is_m:
                c.rect(tx_i, gy_s, mw_t, mh_t, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=3, dash="3,2")
                c.text(tx_i + mw_t / 2.0, gy_s + mh_t / 2.0, "M", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
            else:
                c.rect(tx_i, gy_s, mw_t, mh_t, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.1, rx=3)
                c.text(tx_i + mw_t / 2.0, gy_s + mh_t / 2.0, ch, size=10.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
        c.text(gx_s + group_w / 2.0, gy_s + mh_t + 12.0, slbl, size=9.0, fill=PALETTE["ink_3"], weight=600, anchor="middle", math_sub_sup=True)
        if s_idx < n_snaps - 1:
            ax_a = gx_s + group_w + 8.0
            ax_b = trk_x0 + ((s_idx + 1) / (n_snaps - 1)) * span_w - 8.0
            c.line(ax_a, r1_y - 10.0, ax_b, r1_y - 10.0, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, arrow_end="red")
            c.line(ax_b, r1_y + 2.0, ax_a, r1_y + 2.0, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.5, arrow_end="teal")

    # Subtle track separator
    c.line(bx + 4.0, by + 83.0, bx + bw - 4.0, by + 83.0, stroke=PALETTE["line"], stroke_width=1.0, dash="4,3")

    # --- Lower Track: OT-CFM Flow Matching (Gaussian Cloud -> Straight Vector Flow -> Clean Speech Waveform) ---
    r2_y = by + 128.0
    c.rect(bx + 2.0, r2_y - 23.0, lbl_w, 46.0, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2, rx=6)
    c.text(bx + 2.0 + lbl_w / 2.0, r2_y - 6.0, "流匹配 OT-CFM", size=10.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(bx + 2.0 + lbl_w / 2.0, r2_y + 11.0, "推理 0→1", size=9.2, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Left: Gaussian noise scatter cloud (τ = 0)
    cloud_w = 158.0
    cloud_h = 54.0
    cloud_x = trk_x0
    cloud_y = r2_y - cloud_h / 2.0 - 4.0
    c.rect(cloud_x, cloud_y, cloud_w, cloud_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.3, rx=6, dash="4,2")
    ccx, ccy = cloud_x + cloud_w / 2.0, cloud_y + cloud_h / 2.0
    for idx_pt in range(28):
        ang = idx_pt * 2.39996
        rad_n = 0.20 + 0.78 * math.sqrt((idx_pt + 0.5) / 28.0)
        px_n = ccx + rad_n * 54.0 * math.cos(ang)
        py_n = ccy + rad_n * 19.0 * math.sin(ang)
        r_dot = 2.1 if idx_pt % 3 else 2.8
        c.circle(px_n, py_n, r_dot, fill=SEMANTIC["amber"]["fg"], stroke="none")
    c.text(ccx, cloud_y + cloud_h + 12.0, "τ=0 噪声云", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # Right: Clean speech waveform path (τ = 1)
    wave_w = 220.0
    wave_h = 54.0
    wave_x = trk_x1 - wave_w
    wave_y = cloud_y
    c.rect(wave_x, wave_y, wave_w, wave_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, rx=6)
    w_mid = wave_y + wave_h / 2.0
    c.line(wave_x + 8.0, w_mid, wave_x + wave_w - 8.0, w_mid, stroke=PALETTE["line"], stroke_width=0.9)
    wf_pts: list[tuple[float, float]] = []
    n_wf = 120
    for i in range(n_wf + 1):
        u = i / n_wf
        env = (
            0.95 * math.exp(-((u - 0.24) / 0.12) ** 2)
            + 0.78 * math.exp(-((u - 0.54) / 0.14) ** 2)
            + 0.88 * math.exp(-((u - 0.80) / 0.10) ** 2)
        )
        sig_v = (
            0.62 * math.sin(2.0 * math.pi * 11.0 * u)
            + 0.28 * math.sin(2.0 * math.pi * 23.0 * u + 0.7)
            + 0.14 * math.sin(2.0 * math.pi * 37.0 * u + 1.3)
        )
        wf_pts.append((wave_x + 10.0 + u * (wave_w - 20.0), w_mid - 20.0 * env * sig_v))
    svg_polyline(c, wf_pts, stroke=SEMANTIC["green"]["fg"], stroke_width=1.65)
    c.text(wave_x + wave_w / 2.0, wave_y + wave_h + 12.0, "τ=1 语音波形", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Center: Straight OT-CFM vector flow arrows converging into speech waveform
    fl_x0 = cloud_x + cloud_w + 12.0
    fl_x1 = wave_x - 12.0
    fl_mid = (fl_x0 + fl_x1) / 2.0
    for frac in [-0.72, -0.36, 0.0, 0.36, 0.72]:
        y_start = ccy + frac * 22.0
        y_end = w_mid + frac * 11.0
        c.line(fl_x0, y_start, fl_x1, y_end, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.5 if abs(frac) < 0.1 else 1.2, arrow_end="indigo", opacity=0.88)
    c.rect(fl_mid - 98.0, r2_y - 15.0, 196.0, 22.0, fill=PALETTE["surface"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=11)
    c.text(fl_mid, r2_y - 4.0, "ODE 直线流 0→1（反向）", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # Footer with math_sub_sup=True so τ_{rev} renders proper subscript
    fy_bar = bot_y + bot_h + 14.0
    tok_f = color_token("teal")
    f_lines = wrap_text(footer, avail_w - 28, font_size=11.2, bold=False)
    f_box_h = max(34.0, len(f_lines) * 16.5 + 16.0)
    c.rect(pad_x, fy_bar, avail_w, f_box_h, fill=PALETTE["surface"], stroke=tok_f["border"], stroke_width=1.2, rx=6)
    c.rect(pad_x, fy_bar, 4.5, f_box_h, fill=tok_f["fg"], stroke="none", rx=2)
    c.multiline_text(pad_x + 15, fy_bar + f_box_h / 2.0, f_lines, size=11.2, fill=PALETTE["ink_2"], weight=600, v_align="middle", math_sub_sup=True)
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch18_foa_beamforming.svg
#    Left: Unified 3D spatial coordinates & 4-ch AmbiX FOA polarities
#    Right: MVDR polar beampattern (0 dB at 0 deg, -30 dB deep null at +45 deg)
# ---------------------------------------------------------------------------

def build_ch18_foa_beamforming() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 576.0
    right_w = avail_w - left_w - col_gap

    title = "空间坐标系、AmbiX 一阶全景声（FOA）球谐极性与 MVDR 零陷波束图"
    subtitle = "左栏统一右手坐标系（φ 左正右负、θ_el 上正下负）及 AmbiX（W_FOA/Y/Z/X）；右栏绘制 4 麦 MVDR 波束图：0° 保真 0 dB，+45° 零陷 −57.3 dB vs DSB −7.1 dB"
    footer = "物理桥接：AmbiX 单点记录声压与三维振速梯度，多麦 MVDR 在相干 PCM 域实现 0° 无失真保真与 +45° 深零陷，须严守先相干滤波、后神经编解码次序。"

    body_h = 548.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Spatial Coord + 4-ch FOA ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 统一三维右手坐标系与 AmbiX（ACN / SN3D）四通道球谐极性",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Upper sub-box: 3D right-handed coordinate system
    coord_h = 202.0
    c.rect(lx, ly, lw, coord_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, ly + 15, "右手空间坐标系约定：+x 正前(φ=0°)、+y 正左(φ=+90°)、+z 正上(θ_el=+90°)", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700)

    # 3D isometric origin
    ox, oy = lx + lw * 0.44, ly + 124.0
    # Horizontal plane ellipse
    c.raw(
        f'  <ellipse cx="{_fmt(ox)}" cy="{_fmt(oy)}" rx="108" ry="34" '
        f'fill="{SEMANTIC["teal"]["tint"]}" stroke="{SEMANTIC["teal"]["border"]}" stroke-width="1.1" stroke-dasharray="4,3"/>'
    )
    # Axes: +z up, -z down, +x lower-right, +y upper-left (wait: right-hand rule!)
    # Check right-hand rule visually:
    # Let +x point toward front-right (+90, +24), +y (left of +x when looking along +x) point back-right/left!
    # Standard intuitive view from behind-right-above looking toward front-left:
    # +x (front) -> (+92, +22), +y (left of observer looking along +x) -> (-82, +16)? Let's verify cross product:
    # If +x = (+0.85, +0.25) [front-right], +z = (0, -1) [up on screen].
    # Looking from origin toward +x (front-right), LEFT is upper-right-back (away into screen-left? No: facing right, left is UP-INTO-SCREEN, i.e., (-0.45, -0.22)! Wait: facing front-right (east-southeast), left is north-northeast (+0.55, -0.22)!).
    # Even simpler and 100% unambiguous: listener faces UP-RIGHT (+x = front = (+76, -24)), so LEFT (+y) is UP-LEFT (-78, -18), RIGHT (-y) is DOWN-RIGHT (+78, +18), and +z is STRAIGHT UP (0, -76)!
    # Let's check cross product (+x × +y) in viewer 3D:
    # +x = (right, into-page), +y = (left, into-page) -> wait: if +x points front-left (-74, +24) [toward viewer-left], then facing front-left, LEFT is front-right (+78, +18)! Let's check:
    # Imagine standing at origin facing +x (toward bottom-left of page, i.e. 7 o'clock). Your LEFT hand points toward bottom-right (4 o'clock)! Your RIGHT hand points toward top-left (10 o'clock)! Your HEAD points UP (+z, 12 o'clock)!
    # Verify: x = (-0.7, +0.25, +0.67 toward viewer), y = (+0.7, +0.25, +0.67? no orthogonal: x = (-cos30, 0, sin30)?). Standard textbook 3D isometric:
    # +x (front) = down-left (-72, +26)
    # +y (left)  = down-right (+82, +20)
    # +z (up)    = straight up (0, -78)
    # Check: stand at origin, face +x (down-left, toward reader-left), head +z (up). Your LEFT hand points toward +y (down-right, toward reader-right)! Right-hand rule x × y = z holds strictly!
    # Better yet: draw +x pointing RIGHT-FRONT (+86, +18), +y (LEFT) pointing BACK-TOP-RIGHT? No, textbook standard where +x=down-left, +y=down-right, +z=up is super clean, OR top-down + elevation side-by-side!
    # Let's check: in standard 3D iso (+x down-left, +y down-right, +z up):
    # +x is front (φ=0°), +y is left (φ=+90°), -y is right (φ=-90°).
    # Let's draw a clean 3D iso with clear directional labels!
    c.line(ox, oy + 52, ox, oy - 78, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, arrow_end="indigo")
    c.line(ox + 58, oy - 21, ox - 84, oy + 30, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_end="green")
    c.line(ox - 68, oy - 16, ox + 90, oy + 22, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8, arrow_end="teal")

    # Ray u(φ, θ_el) in first octant (front-left-up)
    ux, uy = ox + 16, oy - 54
    px_proj, py_proj = ox + 16, oy + 20
    c.line(ox, oy, px_proj, py_proj, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, dash="3,2")
    c.line(px_proj, py_proj, ux, uy, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.2, dash="3,2")
    c.line(ox, oy, ux, uy, stroke=SEMANTIC["red"]["fg"], stroke_width=2.1, arrow_end="red")
    c.circle(ux, uy, 4.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    # Azimuth φ and elevation θ_el angle arcs
    c.path(f"M {_fmt(ox - 24)} {_fmt(oy + 9)} Q {_fmt(ox - 4)} {_fmt(oy + 22)}, {_fmt(ox + 10)} {_fmt(oy + 13)}",
           stroke=SEMANTIC["teal"]["fg"], stroke_width=1.5, arrow_end="teal")
    c.path(f"M {_fmt(ox + 10)} {_fmt(oy + 11)} Q {_fmt(ox + 28)} {_fmt(oy - 10)}, {_fmt(ox + 11)} {_fmt(oy - 32)}",
           stroke=SEMANTIC["amber"]["fg"], stroke_width=1.5, arrow_end="amber")

    # Axis and angle labels (carefully spaced for zero touch)
    c.text(ox + 8, oy - 82, "+z 正上 (θ_el=+90°)", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start")
    c.text(ox + 8, oy + 54, "−z 正下 (θ_el=−90°)", size=8.8, fill=PALETTE["ink_3"], anchor="start")
    c.text(ox - 92, oy + 36, "+x 正前 (φ=0°)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.text(ox + 96, oy + 26, "+y 正左 (φ=+90°)", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="start")
    c.text(ox - 74, oy - 22, "−y 正右 (φ=−90°)", size=8.8, fill=PALETTE["ink_3"], anchor="end")
    c.text(ux + 12, uy - 2, "声源 u(φ, θ_el)", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(ox - 20, oy + 33, "φ 左正右负", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(ox + 56, oy - 26, "θ_el 上正下负", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start")

    # Right side compact formula note inside coord box
    fn_x = lx + lw - 174.0
    c.rect(fn_x, ly + 32, 166, 68, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5)
    c.text(fn_x + 8, ly + 46, "单位方向矢量 u：", size=8.8, fill=PALETTE["ink"], weight=700)
    c.text(fn_x + 8, ly + 62, "ux = cos θ_el cos φ", size=8.8, fill=SEMANTIC["green"]["dark"], mono=True)
    c.text(fn_x + 8, ly + 77, "uy = cos θ_el sin φ", size=8.8, fill=SEMANTIC["teal"]["dark"], mono=True)
    c.text(fn_x + 8, ly + 92, "uz = sin θ_el", size=8.8, fill=SEMANTIC["indigo"]["dark"], mono=True)

    # Lower 2x2 grid: 4-channel AmbiX FOA polarities (W, Y, Z, X)
    grid_y0 = ly + coord_h + 12.0
    grid_h = lh - coord_h - 14.0
    cell_gap = 10.0
    cw = (lw - cell_gap) / 2.0
    ch = (grid_h - cell_gap) / 2.0

    def draw_foa_lobe(gx: float, gy: float, gw: float, gh: float, idx_ch: str) -> None:
        c.rect(gx, gy, gw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
        cx = gx + gw * 0.34
        cy = gy + gh * 0.56
        r_max = min(gw * 0.24, gh * 0.33)
        # Subtle crosshairs
        c.line(cx - r_max - 8, cy, cx + r_max + 8, cy, stroke=PALETTE["line"], stroke_width=0.9)
        c.line(cx, cy - r_max - 8, cx, cy + r_max + 8, stroke=PALETTE["line"], stroke_width=0.9)

        tx_info = gx + gw * 0.62
        if idx_ch == "W":
            c.text(gx + 10, gy + 15, "ACN 0 · W_FOA（零阶全向声压）", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700)
            c.circle(cx, cy, r_max * 0.85, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8)
            c.text(cx, cy, "+1", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(tx_info, gy + 44, "增益恒为 1", size=9.2, fill=PALETTE["ink_2"], weight=600)
            c.text(tx_info, gy + 64, "全三维无方向性", size=8.8, fill=PALETTE["ink_3"])
            c.text(tx_info, gy + 84, "旋转严格不变", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=600)
            c.text(tx_info, gy + 104, "W_FOA = S(k,l)", size=8.8, fill=PALETTE["ink_2"], mono=True)
        elif idx_ch == "Y":
            c.text(gx + 10, gy + 15, "ACN 1 · Y（左右 8 字偶极）", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700)
            r_lobe = r_max * 0.52
            c.circle(cx - r_lobe, cy, r_lobe, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.7)
            c.circle(cx + r_lobe, cy, r_lobe, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7)
            c.text(cx - r_lobe, cy, "+1", size=9.5, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(cx + r_lobe, cy, "−1", size=9.5, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(tx_info, gy + 44, "左(+y): +1", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=600)
            c.text(tx_info, gy + 64, "右(−y): −1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=600)
            c.text(tx_info, gy + 84, "正前/正后: 0", size=8.8, fill=PALETTE["ink_3"])
            c.text(tx_info, gy + 104, "Y = uy·S", size=8.8, fill=PALETTE["ink_2"], mono=True)
        elif idx_ch == "Z":
            c.text(gx + 10, gy + 15, "ACN 2 · Z（上下 8 字偶极）", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700)
            r_lobe = r_max * 0.48
            c.circle(cx, cy - r_lobe, r_lobe, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.7)
            c.circle(cx, cy + r_lobe, r_lobe, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7)
            c.text(cx, cy - r_lobe, "+1", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(cx, cy + r_lobe, "−1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(tx_info, gy + 44, "上(+z): +1", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=600)
            c.text(tx_info, gy + 64, "下(−z): −1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=600)
            c.text(tx_info, gy + 84, "水平面: 0", size=8.8, fill=PALETTE["ink_3"])
            c.text(tx_info, gy + 104, "Z = uz·S", size=8.8, fill=PALETTE["ink_2"], mono=True)
        else:
            c.text(gx + 10, gy + 15, "ACN 3 · X（前后 8 字偶极）", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)
            r_lobe = r_max * 0.48
            # Front is top (+x) in top-down plan view
            c.circle(cx, cy - r_lobe, r_lobe, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.7)
            c.circle(cx, cy + r_lobe, r_lobe, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.7)
            c.text(cx, cy - r_lobe, "+1", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(cx, cy + r_lobe, "−1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
            c.text(tx_info, gy + 44, "前(+x): +1", size=9.2, fill=SEMANTIC["green"]["dark"], weight=600)
            c.text(tx_info, gy + 64, "后(−x): −1", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=600)
            c.text(tx_info, gy + 84, "正左/正右: 0", size=8.8, fill=PALETTE["ink_3"])
            c.text(tx_info, gy + 104, "X = ux·S", size=8.8, fill=PALETTE["ink_2"], mono=True)

    draw_foa_lobe(lx, grid_y0, cw, ch, "W")
    draw_foa_lobe(lx + cw + cell_gap, grid_y0, cw, ch, "Y")
    draw_foa_lobe(lx, grid_y0 + ch + cell_gap, cw, ch, "Z")
    draw_foa_lobe(lx + cw + cell_gap, grid_y0 + ch + cell_gap, cw, ch, "X")

    # ---------------- Right Panel: MVDR Polar Beampattern ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 4 麦 ULA 波束图（d = 0.04 m, 2 kHz, MVDR vs DSB）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Exact E18-01 4-mic ULA physical parameters:
    # M=4, d=0.04 m, f=2000 Hz, c=343.0 m/s, sigma_i^2=1.0, sigma_n^2=0.01, diag load=1e-6
    # Target φ_s = 0 deg (exact 0.000 dB), Interferer φ_i = +45 deg (MVDR -57.254 dB, DSB -7.080 dB)
    M_mic = 4
    d_mic = 0.04
    f_hz = 2000.0
    c_mps = 343.0
    sigma_i2 = 1.0
    sigma_n2 = 0.01
    diag_load = 1e-6

    def steer_vec(phi_deg: float) -> list[complex]:
        s = math.sin(math.radians(phi_deg))
        return [cmath.exp(-1j * 2.0 * math.pi * f_hz * m * d_mic * s / c_mps) for m in range(M_mic)]

    a_s = steer_vec(0.0)
    a_i = steer_vec(45.0)
    Rn = [
        [
            sigma_i2 * a_i[r] * a_i[c_idx].conjugate()
            + ((sigma_n2 + diag_load) if r == c_idx else 0.0)
            for c_idx in range(M_mic)
        ]
        for r in range(M_mic)
    ]
    Rn_inv_as = _solve_linear_4x4(Rn, a_s)
    denom = sum(a_s[m].conjugate() * Rn_inv_as[m] for m in range(M_mic))
    w_mvdr = [v / denom for v in Rn_inv_as]
    w_dsb = [v / M_mic for v in a_s]
    db_mvdr_45 = 20.0 * math.log10(max(abs(sum(w_mvdr[m].conjugate() * a_i[m] for m in range(M_mic))), 1e-12))
    db_dsb_45 = 20.0 * math.log10(max(abs(sum(w_dsb[m].conjugate() * a_i[m] for m in range(M_mic))), 1e-12))
    assert abs(db_mvdr_45 - (-57.253534)) < 0.02, f"Unexpected MVDR +45 deg null: {db_mvdr_45:.3f} dB"
    assert abs(db_dsb_45 - (-7.079912)) < 0.02, f"Unexpected DSB +45 deg gain: {db_dsb_45:.3f} dB"

    # Polar plot center and radius (top = 0 deg, left = +90 deg, right = -90 deg)
    pcx = rx + rw / 2.0
    pcy = ry + 196.0
    R_outer = 148.0  # corresponds to 0 dB; center corresponds to -35 dB
    db_floor = -35.0

    def db_to_r(db: float) -> float:
        clamped = max(db_floor, min(0.0, db))
        return R_outer * (clamped - db_floor) / (0.0 - db_floor)

    def polar_xy(phi_deg: float, db: float) -> tuple[float, float]:
        # φ=0° is straight UP (top), φ=+90° is LEFT, φ=-90° is RIGHT
        rad = math.radians(phi_deg)
        rr = db_to_r(db)
        return (pcx - rr * math.sin(rad), pcy - rr * math.cos(rad))

    # Concentric dB rings (-30, -20, -10, 0 dB)
    for db_ring in [-30, -20, -10, 0]:
        rr = db_to_r(db_ring)
        c.circle(pcx, pcy, rr, fill="none", stroke=PALETTE["line"] if db_ring < 0 else PALETTE["line_strong"], stroke_width=1.0 if db_ring < 0 else 1.2)
    # Radial spokes every 45 deg
    for deg in [-135, -90, -45, 0, 45, 90, 135, 180]:
        x_end, y_end = polar_xy(deg, 0.0)
        c.line(pcx, pcy, x_end, y_end, stroke=PALETTE["grid"], stroke_width=0.95)

    # Ring labels along right-down spoke with crisp white halo pills
    for db_ring in [-30, -20, -10, 0]:
        lx_r, ly_r = polar_xy(-135, db_ring)
        c.rect(lx_r + 3, ly_r - 5, 42, 14, fill=PALETTE["surface"], stroke="none", rx=2, opacity=0.88)
        c.text(lx_r + 6, ly_r + 2, f"{db_ring} dB", size=8.6, fill=PALETTE["ink_3"], anchor="start", mono=True)

    # Angle labels around perimeter (well outside R_outer)
    angle_lbls = [
        (0, "0° (正前目标)", "middle", 0, -18),
        (45, "+45° (左前干扰)", "end", -8, -10),
        (-45, "−45°", "start", 10, -8),
        (90, "+90° (正左)", "end", -10, 0),
        (-90, "−90° (正右)", "start", 10, 0),
        (180, "±180° (正后)", "middle", 0, 16),
    ]
    for deg, lbl, anc, dx, dy in angle_lbls:
        ax, ay = polar_xy(deg, 0.0)
        col_t = SEMANTIC["green"]["dark"] if deg == 0 else (SEMANTIC["red"]["dark"] if deg == 45 else PALETTE["ink_2"])
        c.text(ax + dx, ay + dy, lbl, size=8.8, fill=col_t, weight=700 if deg in {0, 45} else 500, anchor=anc)

    # Highlight target ray (0 deg) and interferer null ray (+45 deg)
    tx_0, ty_0 = polar_xy(0, 0.0)
    c.line(pcx, pcy, tx_0, ty_0, stroke=SEMANTIC["green"]["fg"], stroke_width=1.4, dash="4,3")
    tx_45, ty_45 = polar_xy(45, 0.0)
    c.line(pcx, pcy, tx_45, ty_45, stroke=SEMANTIC["red"]["fg"], stroke_width=1.4, dash="4,3")

    # Plot DSB (dashed amber) and MVDR (solid teal with subtle fill)
    pts_dsb: list[tuple[float, float]] = []
    pts_mvdr: list[tuple[float, float]] = []
    for k in range(361):
        deg = -180.0 + k
        av = steer_vec(deg)
        g_dsb = abs(sum(w_dsb[m].conjugate() * av[m] for m in range(4)))
        g_mvdr = abs(sum(w_mvdr[m].conjugate() * av[m] for m in range(4)))
        pts_dsb.append(polar_xy(deg, 20.0 * math.log10(max(g_dsb, 1e-6))))
        pts_mvdr.append(polar_xy(deg, 20.0 * math.log10(max(g_mvdr, 1e-6))))

    c.path(_polygon_path(pts_mvdr), fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.1, opacity=0.72,
           bounds=(pcx - R_outer, pcy - R_outer, pcx + R_outer, pcy + R_outer))
    svg_polyline(c, pts_mvdr, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2)
    svg_polyline(c, pts_dsb, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.5, dash="5,3")

    # Key point markers: 0 dB at 0 deg, -57.3 dB (clamped to -35 dB plot floor) at +45 deg
    mx0, my0 = polar_xy(0, 0.0)
    c.circle(mx0, my0, 5.2, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    mx45, my45 = polar_xy(45, db_mvdr_45)
    c.circle(mx45, my45, 5.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    # Callout boxes cleanly below polar plot (zero collision with rings)
    info_y = ry + 372.0
    c.rect(rx, info_y, rw, 124, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    # Legend row inside bottom info card
    c.line(rx + 14, info_y + 15, rx + 40, info_y + 15, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.4)
    c.text(rx + 46, info_y + 15, "MVDR 无失真波束", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.line(rx + 166, info_y + 15, rx + 192, info_y + 15, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, dash="5,3")
    c.text(rx + 198, info_y + 15, "传统延迟求和（DSB）", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(rx + rw - 14, info_y + 15, "绘底截断 −35 dB", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)

    c.line(rx + 12, info_y + 27, rx + rw - 12, info_y + 27, stroke=PALETTE["line"], stroke_width=0.9)

    # Two full-width stacked metric strips (ample horizontal room, zero overflow)
    strip_w = rw - 24.0
    c.rect(rx + 12, info_y + 33, strip_w, 34, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(rx + 22, info_y + 50, "目标 φ=0° 无失真：w^H a(0°) = 1.000 (0.0 dB)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(rx + rw - 22, info_y + 50, "包络与相位保真", size=8.8, fill=PALETTE["ink_3"], anchor="end")

    c.rect(rx + 12, info_y + 73, strip_w, 44, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=5)
    c.text(rx + 22, info_y + 87, "干扰 φ=+45° 深零陷（σ_i²=1, σ_n²=0.01, 对角加载 10⁻⁶）", size=8.8, fill=PALETTE["ink_2"], weight=600)
    c.text(rx + 22, info_y + 105, "MVDR: −57.3 dB（绘底 −35 dB） vs DSB: −7.1 dB", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch19_av_sync_estop.svg
#    Top: 25 Hz -> 90 Hz non-integer resampling & ZOH phase jitter
#    Bottom: Embodied robot voice E-stop damping & clearance trajectory
# ---------------------------------------------------------------------------

def build_ch19_av_sync_estop() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x

    title = "跨速率非整数倍重采样相位抖动与具身机械臂语音急停安全净空轨迹"
    subtitle = "上栏展示 25 Hz 视听流向 90 Hz 控制环重采样（3.6× 非整数倍）引入的零阶保持阶梯滞后与抖动；下栏对比端侧直通与云端队列的急停制动距离与安全净空裕度"
    footer = "安全红线：15 cm 净空下纯机械制动仅需 2.45 cm，端侧直通（65 ms）4.73 cm 稳停并留足 10.27 cm 裕度，云端动作块队列（885 ms）将滑行 33.43 cm 撞穿红线。"

    top_h = 276.0
    bot_h = 304.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Top Panel (a): 25 Hz -> 90 Hz ZOH Jitter ----------------
    tx, ty, tw, th = c.card(
        pad_x, y_cur, avail_w, top_h,
        header="(a) 25 Hz 视频/声学流（T = 40.0 ms）→ 90 Hz 机械臂控制（T = 11.11 ms）非整数倍（3.6×）零阶保持相位抖动",
        color="amber", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    chart_w = tw * 0.67
    side_x = tx + chart_w + 18.0
    side_w = tw - chart_w - 18.0

    gx0 = tx + 66.0
    gx1 = tx + chart_w - 14.0
    gy_top = ty + 20.0
    gy_bot = ty + th - 48.0
    t_end = 120.0  # ms (3 frames of 25 Hz = 120 ms, 11 ticks of 90 Hz)

    def mx_t(t_ms: float) -> float:
        return gx0 + (t_ms / t_end) * (gx1 - gx0)

    def my_val(v: float) -> float:
        # v in [0, 1.15]
        return gy_bot - (v / 1.15) * (gy_bot - gy_top)

    # Subtle vertical grid at 25 Hz frames (0, 40, 80, 120 ms)
    for t_frame in [0, 40, 80, 120]:
        xx = mx_t(t_frame)
        c.line(xx, gy_top, xx, gy_bot, stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, dash="4,3")
        c.text(xx, gy_bot + 16, f"{t_frame} ms", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    for yv, ylbl in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        yy = my_val(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(gx0 - 8, yy, ylbl, size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)

    # True smooth signal y(t) = 0.12 + 0.85 * (t/120) + 0.10 * sin(2 pi t / 120)
    def sig(t_ms: float) -> float:
        u = t_ms / 120.0
        return 0.10 + 0.86 * u + 0.08 * math.sin(2.0 * math.pi * u)

    pts_true = [(mx_t(i * 1.5), my_val(sig(i * 1.5))) for i in range(81)]

    # ZOH staircase evaluated at 90 Hz control ticks (k * 1000/90 ms)
    zoh_pts: list[tuple[float, float]] = []
    ctrl_ticks = [k * (1000.0 / 90.0) for k in range(11)]  # 0..111.11 ms
    # Draw ZOH error shaded triangles between continuous curve and ZOH hold
    for f_idx in range(3):
        t0 = f_idx * 40.0
        t1 = (f_idx + 1) * 40.0
        v0 = sig(t0)
        poly = [(mx_t(t0), my_val(v0))]
        for s_i in range(1, 21):
            ts = t0 + (t1 - t0) * s_i / 20.0
            poly.append((mx_t(ts), my_val(sig(ts))))
        poly.append((mx_t(t1), my_val(v0)))
        c.path(_polygon_path(poly), fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.65)
        zoh_pts.append((mx_t(t0), my_val(v0)))
        zoh_pts.append((mx_t(t1), my_val(v0)))

    svg_polyline(c, pts_true, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2)
    svg_polyline(c, zoh_pts, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2)

    # 25 Hz source sample markers
    for t_f in [0.0, 40.0, 80.0, 120.0]:
        c.circle(mx_t(t_f), my_val(sig(t_f)), 4.6, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    # 90 Hz control tick dots along ZOH staircase + bottom tick marks
    for k, tk in enumerate(ctrl_ticks):
        if tk > t_end:
            continue
        f_hold = math.floor(tk / 40.0) * 40.0
        vk = sig(f_hold)
        c.circle(mx_t(tk), my_val(vk), 3.1, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=0.9)
        c.line(mx_t(tk), gy_bot, mx_t(tk), gy_bot + 5, stroke=SEMANTIC["red"]["fg"], stroke_width=1.2)

    # Annotate 4-4-3-4-3 beat pattern inside frame bands at top (exact 90/25 = 3.6)
    c.text(mx_t(20), gy_top + 6, "帧 0：含 4 个 90 Hz 拍", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(mx_t(60), gy_top + 6, "帧 1：含 4 个 90 Hz 拍", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(mx_t(100), gy_top + 6, "帧 2：含 3 个 90 Hz 拍", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # Legend in upper-left open area below frame 0 header
    c.line(gx0 + 10, gy_top + 28, gx0 + 32, gy_top + 28, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.2)
    c.text(gx0 + 38, gy_top + 28, "真实连续指令轨迹", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=600)
    c.line(gx0 + 10, gy_top + 44, gx0 + 32, gy_top + 44, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2)
    c.text(gx0 + 38, gy_top + 44, "90 Hz 零阶保持（ZOH）阶梯", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=600)
    c.circle(gx0 + 21, gy_top + 60, 3.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=0.8)
    c.text(gx0 + 38, gy_top + 60, "90 Hz 控制拍（陈旧度锯齿跳变）", size=8.8, fill=SEMANTIC["red"]["dark"], weight=600)

    # Axes
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 6, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 46, (gy_top + gy_bot) / 2.0, "目标量", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 34, "时间 t（ms）· 25 Hz 源帧（虚线）vs 90 Hz 机械臂控制拍（红点）", size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right summary box for top panel
    c.rect(side_x, ty + 2, side_w, th - 10, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(side_x + 12, ty + 20, "ZOH 跨速率相位抖动账本", size=10.2, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(side_x + 12, ty + 32, side_x + side_w - 12, ty + 32, stroke=PALETTE["line"], stroke_width=0.9)

    zoh_stats = [
        ("拍频非整数倍：", "90 / 25 = 3.6，每 5 帧循环呈 4-4-3-4-3 拍交替，引发周期性力矩抖振。"),
        ("群延迟与最坏滞后：", "平均滞后 T/2 = 20.0 ms，最坏陈旧度高达 40.0 ms。"),
        ("相位抖动统计：", "去均值标准差 T/√12 = 11.55 ms；真实 RMS 陈旧度 T/√3 = 23.09 ms。"),
        ("工程缓释：", "改用零前瞻一阶外推（FOH）或低延迟\n卡尔曼滤波平滑速度指令。"),
    ]
    sy_c = ty + 42.0
    for st_h, st_b in zoh_stats:
        c.text(side_x + 12, sy_c + 6, st_h, size=9.2, fill=PALETTE["ink"], weight=700)
        lines = wrap_text(st_b, side_w - 24, font_size=8.8)
        used = c.multiline_text(side_x + 12, sy_c + 16, lines, size=8.8, line_height=1.32, fill=PALETTE["ink_2"])
        sy_c += used + 22.0

    # ---------------- Bottom Panel (b): Voice E-Stop Clearance Trajectory ----------------
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(b) 具身机器人语音急停阻尼净空轨迹（唤醒检测 → 声学确认 → 机械减速停稳，v0 = 0.35 m/s, a_brake = 2.5 m/s²）",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    bx_gx0 = bx + 58.0
    bx_gx1 = bx + chart_w - 14.0
    by_top = by + 18.0
    by_bot = by + bh - 46.0
    t_max_b = 1100.0  # ms
    d_max_b = 38.0    # cm

    def mx_b(t_ms: float) -> float:
        return bx_gx0 + (t_ms / t_max_b) * (bx_gx1 - bx_gx0)

    def my_b(d_cm: float) -> float:
        return by_bot - (d_cm / d_max_b) * (by_bot - by_top)

    # Shaded danger zone above 15 cm clearance limit
    c.rect(bx_gx0, by_top, bx_gx1 - bx_gx0, my_b(15.0) - by_top, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.72)
    c.rect(bx_gx0, my_b(15.0), bx_gx1 - bx_gx0, by_bot - my_b(15.0), fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.55)

    # Grid
    for dv in [0, 5, 10, 15, 20, 25, 30, 35]:
        yy = my_b(dv)
        c.line(bx_gx0, yy, bx_gx1, yy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(bx_gx0 - 8, yy, f"{dv}", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for tv in [0, 200, 400, 600, 800, 1000]:
        xx = mx_b(tv)
        c.line(xx, by_top, xx, by_bot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, by_bot + 15, f"{tv} ms", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Safety clearance horizontal red line at d_clear = 15.0 cm
    c.line(bx_gx0, my_b(15.0), bx_gx1, my_b(15.0), stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, dash="6,3")
    c.rect(bx_gx0 + 8, my_b(15.0) - 22, 174, 18, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=4)
    c.text(bx_gx0 + 95, my_b(15.0) - 13, "安全净空红线 d_clear = 15.0 cm", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Exact kinematic braking curve d(t) in cm:
    # v0 = 35 cm/s = 0.035 cm/ms; a = 250 cm/s^2 = 0.00025 cm/ms^2; t_brake = 140 ms
    v0_cm_ms = 0.035
    a_cm_ms2 = 0.00025
    t_brake_ms = 140.0

    def brake_dist(t_ms: float, t_react: float) -> float:
        if t_ms <= t_react:
            return v0_cm_ms * t_ms
        dt = min(t_ms - t_react, t_brake_ms)
        return v0_cm_ms * t_react + v0_cm_ms * dt - 0.5 * a_cm_ms2 * dt * dt

    def sample_curve(t_react: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for k in range(111):
            tm = k * 10.0
            pts.append((mx_b(tm), my_b(brake_dist(tm, t_react))))
        return pts

    # 3 curves: 65 ms (Edge hardware E-stop), 240 ms (Local buffered), 885 ms (Cloud + Action Chunk)
    svg_polyline(c, sample_curve(885.0), stroke=SEMANTIC["red"]["fg"], stroke_width=2.3)
    svg_polyline(c, sample_curve(240.0), stroke=SEMANTIC["amber"]["fg"], stroke_width=2.1, dash="5,3")
    svg_polyline(c, sample_curve(65.0), stroke=SEMANTIC["green"]["fg"], stroke_width=2.5)

    # Stop dots + phase markers on edge path (25 ms wake, 65 ms confirm, 205 ms stop)
    c.circle(mx_b(25), my_b(brake_dist(25, 65)), 3.8, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(mx_b(65), my_b(brake_dist(65, 65)), 4.2, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.circle(mx_b(205), my_b(4.725), 5.0, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    c.circle(mx_b(380), my_b(10.85), 4.6, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(mx_b(1025), my_b(33.425), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    # Collision crossing dot on cloud curve (15 / 0.035 = 428.6 ms)
    c.circle(mx_b(428.6), my_b(15.0), 4.8, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.3)

    # Double-headed green clearance margin arrow at t = 650 ms (wide open space!)
    arr_x = mx_b(650)
    c.line(arr_x, my_b(4.725) - 2, arr_x, my_b(15.0) + 3, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, arrow_start="green", arrow_end="green")
    c.rect(arr_x + 8, my_b(11.6), 152, 36, fill=PALETTE["surface"], stroke=SEMANTIC["green"]["border"], stroke_width=1.0, rx=4)
    c.text(arr_x + 16, my_b(11.6) + 12, "端侧安全净空裕度", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(arr_x + 16, my_b(11.6) + 27, "+10.27 cm（停稳 4.73 cm）", size=8.8, fill=PALETTE["ink_2"], mono=True)

    # Curve annotations placed cleanly in open regions (zero curve crossings)
    c.text(mx_b(910), my_b(35.4), "云端 + 动作块 (885 ms): 33.43 cm 越界", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    c.rect(mx_b(254), my_b(22.4), 134, 20, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=0.9, rx=4)
    c.text(mx_b(254) + 67.0, my_b(22.4) + 10, "t=429 ms 撞穿红线", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.line(mx_b(254) + 134, my_b(22.4) + 16, mx_b(424), my_b(15.4), stroke=SEMANTIC["red"]["fg"], stroke_width=1.0)
    c.text(mx_b(405), my_b(12.8), "本地缓冲 (240 ms): 10.85 cm", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start")
    c.text(mx_b(220), my_b(2.2), "端侧直通 (65 ms): 唤醒25→确认65→停稳205 ms", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")

    # Axes
    c.line(bx_gx0, by_top - 4, bx_gx0, by_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(bx_gx0, by_bot, bx_gx1 + 6, by_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(bx_gx0 - 38, (by_top + by_bot) / 2.0 - 8, "滑行", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(bx_gx0 - 38, (by_top + by_bot) / 2.0 + 8, "cm", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text((bx_gx0 + bx_gx1) / 2.0, by_bot + 32, "距用户急停起音流逝时间 t（ms）", size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Right summary panel: 3-phase E-stop breakdown
    c.rect(side_x, by + 2, side_w, bh - 10, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(side_x + 12, by + 20, "语音急停三阶段与制动公式", size=10.2, fill=SEMANTIC["red"]["dark"], weight=700)
    c.line(side_x + 12, by + 32, side_x + side_w - 12, by + 32, stroke=PALETTE["line"], stroke_width=0.9)

    c.rect(side_x + 12, by + 40, side_w - 24, 28, fill=PALETTE["surface"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=4)
    c.text(side_x + side_w / 2.0, by + 54, "d_stop = v0·t_react + v0² / (2·a_brake)", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

    phases = [
        ("① 唤醒检测 (0–25 ms)", "端侧 DSP 常驻关键词/急停起音捕捉，零云端往返。", "teal"),
        ("② 声学确认 (25–65 ms)", "本地声学置信度确认，总线直发硬急停信号。", "indigo"),
        ("③ 机械减速 (65–205 ms)", "恒定减速度 2.5 m/s² 停稳，纯制动仅滑行 2.45 cm。", "green"),
    ]
    py_c = by + 78.0
    for p_t, p_d, p_col in phases:
        ptok = color_token(p_col)
        c.rect(side_x + 12, py_c, side_w - 24, 52, fill=ptok["tint"], stroke=ptok["border"], stroke_width=1.0, rx=5)
        c.text(side_x + 20, py_c + 14, p_t, size=9.2, fill=ptok["dark"], weight=700)
        pl = wrap_text(p_d, side_w - 40, font_size=8.8)
        c.multiline_text(side_x + 20, py_c + 26, pl, size=8.8, line_height=1.32, fill=PALETTE["ink_2"])
        py_c += 58.0

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="red")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch20_vocal_tract_vsa.svg
#    Left: Sagittal vocal tract anatomy & F1/F2 resonance mechanism
#    Right: F1-F2 vowel triangle collapse (Healthy vs Dysarthria VSA/FCR)
# ---------------------------------------------------------------------------

def build_ch20_vocal_tract_vsa() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 516.0
    right_w = avail_w - left_w - col_gap

    title = "口腔矢状剖面共振机理与构音障碍元音空间面积（VSA）向心塌缩"
    subtitle = "左栏解析声门声源与口腔/咽腔滤波器如何决定第一、第二共振峰（F1 / F2）；右栏对比健康成人与构音障碍 /i, a, u/ 元音三角形面积骤缩 85.0%"
    footer = "生理声学规律：构音肌群无力令 /i, a, u/ 元音空间面积从 308,600 Hz² 塌缩至 46,200 Hz²（−85.0%，FCR 升至 1.397），引发常规 ASR 系统性混淆。"

    body_h = 540.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Sagittal Vocal Tract Anatomy ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 口腔矢状剖面解剖与 F1 / F2 共振峰决定机理",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    anat_h = 336.0
    c.rect(lx, ly, lw, anat_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    # Draw clean sagittal vocal tract profile centered in left-middle of anat box (facing left)
    # Coordinates relative to (vx, vy)
    vx = lx + 128.0
    vy = ly + 36.0

    # Outer head/face profile silhouette (facing left)
    head_d = (
        f"M {_fmt(vx + 22)} {_fmt(vy + 8)} "
        f"C {_fmt(vx + 118)} {_fmt(vy + 2)}, {_fmt(vx + 195)} {_fmt(vy + 42)}, {_fmt(vx + 195)} {_fmt(vy + 140)} "
        f"L {_fmt(vx + 195)} {_fmt(vy + 276)} "
        f"L {_fmt(vx + 72)} {_fmt(vy + 276)} "
        f"L {_fmt(vx + 72)} {_fmt(vy + 222)} "
        f"C {_fmt(vx + 40)} {_fmt(vy + 220)}, {_fmt(vx + 22)} {_fmt(vy + 198)}, {_fmt(vx + 24)} {_fmt(vy + 174)} "
        f"L {_fmt(vx + 14)} {_fmt(vy + 162)} "
        f"L {_fmt(vx + 24)} {_fmt(vy + 148)} "
        f"L {_fmt(vx + 14)} {_fmt(vy + 132)} "
        f"L {_fmt(vx + 24)} {_fmt(vy + 114)} "
        f"L {_fmt(vx + 4)} {_fmt(vy + 96)} "
        f"C {_fmt(vx + 14)} {_fmt(vy + 68)}, {_fmt(vx + 20)} {_fmt(vy + 38)}, {_fmt(vx + 22)} {_fmt(vy + 8)} Z"
    )
    c.path(head_d, fill="#F1ECE1", stroke=PALETTE["line_strong"], stroke_width=1.4,
           bounds=(vx + 4, vy + 2, vx + 195, vy + 276))

    # Nasal cavity (upper airway, muted slate tint)
    nasal_d = (
        f"M {_fmt(vx + 24)} {_fmt(vy + 96)} "
        f"C {_fmt(vx + 56)} {_fmt(vy + 72)}, {_fmt(vx + 118)} {_fmt(vy + 72)}, {_fmt(vx + 146)} {_fmt(vy + 98)} "
        f"C {_fmt(vx + 132)} {_fmt(vy + 114)}, {_fmt(vx + 72)} {_fmt(vy + 112)}, {_fmt(vx + 24)} {_fmt(vy + 106)} Z"
    )
    c.path(nasal_d, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, dash="3,2")

    # Main vocal tract airway (oral cavity + pharyngeal cavity + glottis)
    tract_d = (
        f"M {_fmt(vx + 20)} {_fmt(vy + 132)} "
        f"C {_fmt(vx + 58)} {_fmt(vy + 114)}, {_fmt(vx + 124)} {_fmt(vy + 114)}, {_fmt(vx + 152)} {_fmt(vy + 140)} "
        f"C {_fmt(vx + 166)} {_fmt(vy + 160)}, {_fmt(vx + 164)} {_fmt(vy + 226)}, {_fmt(vx + 158)} {_fmt(vy + 266)} "
        f"L {_fmt(vx + 126)} {_fmt(vy + 266)} "
        f"C {_fmt(vx + 132)} {_fmt(vy + 224)}, {_fmt(vx + 134)} {_fmt(vy + 186)}, {_fmt(vx + 122)} {_fmt(vy + 168)} "
        f"C {_fmt(vx + 102)} {_fmt(vy + 148)}, {_fmt(vx + 58)} {_fmt(vy + 150)}, {_fmt(vx + 20)} {_fmt(vy + 156)} Z"
    )
    c.path(tract_d, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6,
           bounds=(vx + 20, vy + 114, vx + 166, vy + 266))

    # Hard palate bold arc (roof of oral cavity)
    palate_d = f"M {_fmt(vx + 36)} {_fmt(vy + 124)} C {_fmt(vx + 68)} {_fmt(vy + 112)}, {_fmt(vx + 108)} {_fmt(vy + 114)}, {_fmt(vx + 132)} {_fmt(vy + 126)}"
    c.path(palate_d, fill="none", stroke=SEMANTIC["indigo"]["fg"], stroke_width=3.2)

    # Tongue body (warm amber shaded dome inside lower mouth)
    tongue_d = (
        f"M {_fmt(vx + 34)} {_fmt(vy + 166)} "
        f"C {_fmt(vx + 56)} {_fmt(vy + 144)}, {_fmt(vx + 104)} {_fmt(vy + 144)}, {_fmt(vx + 124)} {_fmt(vy + 172)} "
        f"C {_fmt(vx + 132)} {_fmt(vy + 190)}, {_fmt(vx + 126)} {_fmt(vy + 218)}, {_fmt(vx + 108)} {_fmt(vy + 222)} "
        f"C {_fmt(vx + 76)} {_fmt(vy + 222)}, {_fmt(vx + 42)} {_fmt(vy + 196)}, {_fmt(vx + 34)} {_fmt(vy + 166)} Z"
    )
    c.path(tongue_d, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8,
           bounds=(vx + 34, vy + 144, vx + 132, vy + 222))

    # Tongue movement arrows (high-low for F1, front-back for F2)
    c.line(vx + 82, vy + 162, vx + 82, vy + 198, stroke=SEMANTIC["amber"]["dark"], stroke_width=1.5, arrow_start="amber", arrow_end="amber")
    c.line(vx + 54, vy + 180, vx + 110, vy + 180, stroke=SEMANTIC["teal"]["dark"], stroke_width=1.5, arrow_start="teal", arrow_end="teal")

    # Glottis (vocal folds vibration waves at bottom of pharynx)
    gl_y = vy + 246.0
    c.line(vx + 126, gl_y, vx + 160, gl_y, stroke=SEMANTIC["red"]["fg"], stroke_width=2.6)
    c.circle(vx + 143, gl_y, 5.0, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.6)

    # Lips highlights
    c.circle(vx + 18, vy + 132, 4.2, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.4)
    c.circle(vx + 18, vy + 158, 4.2, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.4)

    # Sound radiation arcs leaving lips to the left
    for r_wav in [14, 24, 34]:
        c.path(_arc_path(vx + 14, vy + 145, r_wav, 145, 215, sweep=0), stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, opacity=0.8)

    # Clean non-overlapping callout labels (left margin & right margin)
    # Left margin labels: 双唇, 舌体运动
    c.line(vx + 12, vy + 132, lx + 92, vy + 94, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1)
    c.text(lx + 10, vy + 92, "双唇（圆展控 F2）", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700)

    c.line(vx + 46, vy + 180, lx + 96, vy + 216, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.1)
    c.text(lx + 10, vy + 214, "舌体（高低/前后）", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(lx + 10, vy + 230, "上下→F1 · 前后→F2", size=8.8, fill=PALETTE["ink_3"])

    # Right margin labels: 硬腭, 咽腔, 声门
    rm_x = vx + 214.0
    c.line(vx + 96, vy + 116, rm_x - 4, vy + 66, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.1)
    c.text(rm_x, vy + 64, "硬腭（口腔上壁）", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(rm_x, vy + 80, "界定前腔窄缝体积", size=8.8, fill=PALETTE["ink_3"])

    c.line(vx + 158, vy + 178, rm_x - 4, vy + 156, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.1)
    c.text(rm_x, vy + 154, "咽腔（后腔共鸣管）", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(rm_x, vy + 170, "与口腔耦合形成双峰", size=8.8, fill=PALETTE["ink_3"])

    c.line(vx + 162, gl_y, rm_x - 4, vy + 244, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1)
    c.text(rm_x, vy + 242, "声门（声带振源）", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(rm_x, vy + 258, "产生基频 f_0 脉冲序列", size=8.8, fill=PALETTE["ink_3"])

    # Lower explanation cards inside Left Panel (F1 & F2 physics)
    fbox_y = ly + anat_h + 12.0
    fbox_h = lh - anat_h - 14.0
    fb_w = (lw - 12.0) / 2.0

    c.rect(lx, fbox_y, fb_w, fbox_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, rx=6)
    c.text(lx + 10, fbox_y + 18, "F1 共振峰（250–800 Hz）", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700)
    f1_lines = wrap_text("由口腔开合度与舌位高低决定：舌位越低、口张越大，F1 越高（/a/ 达 730 Hz）；舌位高则 F1 低（/i/ 仅 270 Hz）。", fb_w - 20, font_size=8.8)
    c.multiline_text(lx + 10, fbox_y + 32, f1_lines, size=8.8, line_height=1.38, fill=PALETTE["ink_2"])

    fx2 = lx + fb_w + 12.0
    c.rect(fx2, fbox_y, fb_w, fbox_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=6)
    c.text(fx2 + 10, fbox_y + 18, "F2 共振峰（800–2,400 Hz）", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700)
    f2_lines = wrap_text("由舌体前后位置与双唇圆展决定：舌前伸展唇时 F2 极高（/i/ 达 2,290 Hz）；舌后缩圆唇时 F2 极低（/u/ 仅 870 Hz）。", fb_w - 20, font_size=8.8)
    c.multiline_text(fx2 + 10, fbox_y + 32, f2_lines, size=8.8, line_height=1.38, fill=PALETTE["ink_2"])

    # ---------------- Right Panel: F1-F2 Vowel Triangle Collapse ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) F1–F2 元音平面：健康成人大三角 vs 构音障碍向心塌缩（重度构音塌缩示例）",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Classic phonetic chart axes:
    # Horizontal: F2 decreasing left -> right (2500 Hz -> 600 Hz) [Front -> Back]
    # Vertical:   F1 increasing top -> bottom (180 Hz -> 840 Hz) [High -> Low]
    gx0 = rx + 58.0
    gx1 = rx + rw - 20.0
    gy_top = ry + 34.0
    gy_bot = ry + rh - 122.0

    def map_f2(f2: float) -> float:
        return gx0 + (2500.0 - f2) / (2500.0 - 600.0) * (gx1 - gx0)

    def map_f1(f1: float) -> float:
        return gy_top + (f1 - 180.0) / (840.0 - 180.0) * (gy_bot - gy_top)

    # Grid lines
    for f2_tick in [2400, 2000, 1600, 1200, 800]:
        xx = map_f2(f2_tick)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_top - 12, f"{f2_tick}", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    for f1_tick in [200, 350, 500, 650, 800]:
        yy = map_f1(f1_tick)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{f1_tick}", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)

    # Frame axes (top & left, standard phonetic chart)
    c.line(gx0, gy_top, gx1, gy_top, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_top, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.rect(gx0, gy_top, gx1 - gx0, gy_bot - gy_top, fill="none", stroke=PALETTE["line_strong"], stroke_width=1.0)
    c.text((gx0 + gx1) / 2.0, gy_top - 26, "第二共振峰 F2（Hz，左高右低：舌位前 → 后）", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 40, (gy_top + gy_bot) / 2.0 - 10, "F1", size=9.4, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text(gx0 - 40, (gy_top + gy_bot) / 2.0 + 8, "(Hz)", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Vowel triangle coordinates
    h_i = (map_f2(2290), map_f1(270))
    h_a = (map_f2(1090), map_f1(730))
    h_u = (map_f2(870), map_f1(300))

    d_i = (map_f2(1760), map_f1(390))
    d_a = (map_f2(1280), map_f1(560))
    d_u = (map_f2(1160), map_f1(410))

    # Draw healthy triangle
    c.path(_polygon_path([h_i, h_a, h_u]), fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.3, opacity=0.72,
           bounds=(gx0, gy_top, gx1, gy_bot))
    # Draw dysarthric collapsed triangle
    c.path(_polygon_path([d_i, d_a, d_u]), fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=2.3, dash="6,3", opacity=0.88,
           bounds=(gx0, gy_top, gx1, gy_bot))

    # Centripetal collapse arrows from healthy -> dysarthric vertices
    for (hx, hy), (dx, dy) in [(h_i, d_i), (h_a, d_a), (h_u, d_u)]:
        vx_d, vy_d = dx - hx, dy - hy
        L = math.hypot(vx_d, vy_d)
        ux_d, uy_d = vx_d / L, vy_d / L
        c.line(hx + ux_d * 8, hy + uy_d * 8, dx - ux_d * 9, dy - uy_d * 9, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, arrow_end="amber")

    # Central schwa marker
    schwa_x, schwa_y = map_f2(1400), map_f1(455)
    c.circle(schwa_x, schwa_y, 3.8, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
    c.rect(schwa_x - 40, schwa_y - 23, 80, 17, fill=PALETTE["surface"], stroke=SEMANTIC["indigo"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text(schwa_x, schwa_y - 14.5, "中性央元音 ə", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # Vertex dots & crisp non-overlapping labels (white pills prevent edge-line strikes)
    for pt in [h_i, h_a, h_u]:
        c.circle(pt[0], pt[1], 5.5, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.5)
    for pt in [d_i, d_a, d_u]:
        c.circle(pt[0], pt[1], 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    c.text(h_i[0] + 8, h_i[1] - 12, "健康 /i/ (270, 2290)", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="start")
    c.text(h_u[0] - 8, h_u[1] - 12, "健康 /u/ (300, 870)", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end")
    c.text(h_a[0], h_a[1] + 18, "健康 /a/ (730, 1090)", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    c.rect(d_i[0] - 126, d_i[1] + 8, 122, 18, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text(d_i[0] - 65, d_i[1] + 17.0, "障碍 /i/ (390, 1760)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.rect(d_u[0] + 6, d_u[1] + 6, 120, 18, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text(d_u[0] + 66, d_u[1] + 15.0, "障碍 /u/ (410, 1160)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.rect(d_a[0] - 130, d_a[1] + 8, 122, 18, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=0.8, rx=3, opacity=0.92)
    c.text(d_a[0] - 69, d_a[1] + 17.0, "障碍 /a/ (560, 1280)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Bottom metrics comparison strip
    m_y = gy_bot + 16.0
    m_h = rh - (m_y - ry) - 4.0
    mw = (rw - 12.0) / 2.0

    c.rect(rx, m_y, mw, m_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.1, rx=6)
    c.text(rx + 12, m_y + 18, "健康成人锚点（宽阔清晰三角）", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(rx + 12, m_y + 40, "VSA = 308,600 Hz²", size=10.6, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)
    c.text(rx + 12, m_y + 62, "FCR = 0.838（低中心化，强区分度）", size=8.8, fill=PALETTE["ink_2"])

    mx2 = rx + mw + 12.0
    c.rect(mx2, m_y, mw, m_h, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=6)
    c.text(mx2 + 12, m_y + 18, "构音障碍塌缩（向中性中心收拢）", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(mx2 + 12, m_y + 40, "VSA = 46,200 Hz² (−85.03%)", size=10.4, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(mx2 + 12, m_y + 62, "FCR = 1.397（塌缩极限 VSA→0, FCR→2.0）", size=8.8, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch20_bci_cortex_sensors.svg
#    Left: Lateral cortex (6v, 4, 55b) + 5-tier sensor resolution/invasiveness
#    Right: 2025 breakthroughs: Wairagkar 2025 Nature vs Kunz 2025 Cell
# ---------------------------------------------------------------------------

def build_ch20_bci_cortex_sensors() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 576.0
    right_w = avail_w - left_w - col_gap

    title = "人脑言语运动皮层分区、五类神经传感器阶梯与 2025 脑机语音双突破"
    subtitle = "左栏标注左半球言语核心皮层（6v / 4 / 55b）及五类传感器的空间分辨率与侵入性阶梯；右栏对照 2025 瞬时语音语调合成与无声内心言语隐私门控突破"
    footer = "临床与伦理边界：皮层内微电极以单神经元分辨率实现了 10 ms 帧级语调合成与无声内心言语解码，神经密码词门控为可控交互划定了关键隐私边界。"

    body_h = 560.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Lateral Cortex + 5 Sensor Tiers ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 左大脑半球言语运动皮层分区（6v / 4 / 55b）与五类传感器阶梯",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Upper cortex diagram box
    brain_h = 228.0
    c.rect(lx, ly, lw, brain_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, ly + 15, "人脑左半球外侧观（前额叶在左、枕叶在右）：三大言语运动皮层靶区", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700)

    # Vector lateral brain silhouette centered around (bx_c, by_c)
    bx_c = lx + 178.0
    by_c = ly + 126.0
    brain_d = (
        f"M {_fmt(bx_c - 122)} {_fmt(by_c + 14)} "
        f"C {_fmt(bx_c - 126)} {_fmt(by_c - 42)}, {_fmt(bx_c - 72)} {_fmt(by_c - 86)}, {_fmt(bx_c + 8)} {_fmt(by_c - 86)} "
        f"C {_fmt(bx_c + 84)} {_fmt(by_c - 86)}, {_fmt(bx_c + 132)} {_fmt(by_c - 44)}, {_fmt(bx_c + 128)} {_fmt(by_c + 10)} "
        f"C {_fmt(bx_c + 124)} {_fmt(by_c + 44)}, {_fmt(bx_c + 92)} {_fmt(by_c + 64)}, {_fmt(bx_c + 52)} {_fmt(by_c + 60)} "
        f"C {_fmt(bx_c + 36)} {_fmt(by_c + 72)}, {_fmt(bx_c - 16)} {_fmt(by_c + 76)}, {_fmt(bx_c - 48)} {_fmt(by_c + 58)} "
        f"C {_fmt(bx_c - 74)} {_fmt(by_c + 56)}, {_fmt(bx_c - 118)} {_fmt(by_c + 44)}, {_fmt(bx_c - 122)} {_fmt(by_c + 14)} Z"
    )
    c.path(brain_d, fill="#F3EFE6", stroke=PALETTE["line_strong"], stroke_width=1.6,
           bounds=(bx_c - 126, by_c - 86, bx_c + 132, by_c + 76))

    # Central sulcus & Sylvian fissure anatomical landmarks
    cs_d = f"M {_fmt(bx_c + 16)} {_fmt(by_c - 84)} C {_fmt(bx_c + 8)} {_fmt(by_c - 42)}, {_fmt(bx_c - 4)} {_fmt(by_c - 10)}, {_fmt(bx_c - 14)} {_fmt(by_c + 16)}"
    c.path(cs_d, fill="none", stroke=PALETTE["ink_3"], stroke_width=1.6, dash="4,2")
    sf_d = f"M {_fmt(bx_c - 64)} {_fmt(by_c + 24)} C {_fmt(bx_c - 22)} {_fmt(by_c + 22)}, {_fmt(bx_c + 24)} {_fmt(by_c + 12)}, {_fmt(bx_c + 62)} {_fmt(by_c - 4)}"
    c.path(sf_d, fill="none", stroke=PALETTE["ink_3"], stroke_width=1.5)

    # Highlighted speech motor areas:
    # Area 4 (Primary Motor Cortex strip along anterior bank of central sulcus)
    c.raw(
        f'  <ellipse cx="{_fmt(bx_c - 6)}" cy="{_fmt(by_c - 24)}" rx="12" ry="34" '
        f'transform="rotate(14 {_fmt(bx_c - 6)} {_fmt(by_c - 24)})" '
        f'fill="{SEMANTIC["teal"]["soft"]}" stroke="{SEMANTIC["teal"]["fg"]}" stroke-width="1.8"/>'
    )
    c.text(bx_c - 6, by_c - 24, "4", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    # Area 6v (Ventral Premotor Cortex, anterior-inferior to Area 4)
    c.circle(bx_c - 38, by_c - 6, 17, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.8)
    c.text(bx_c - 38, by_c - 6, "6v", size=10.5, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)

    # Area 55b (Middle-dorsal laryngeal/prosody speech control area)
    c.circle(bx_c - 32, by_c - 48, 15, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8)
    c.text(bx_c - 32, by_c - 48, "55b", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

    # Subtle lobe cues inside brain
    c.text(bx_c - 86, by_c - 12, "额叶", size=8.8, fill=PALETTE["ink_3"], anchor="middle")
    c.text(bx_c + 72, by_c - 36, "顶叶", size=8.8, fill=PALETTE["ink_3"], anchor="middle")
    c.text(bx_c + 24, by_c + 44, "颞叶", size=8.8, fill=PALETTE["ink_3"], anchor="middle")
    c.text(bx_c + 96, by_c + 18, "枕叶", size=8.8, fill=PALETTE["ink_3"], anchor="middle")

    # Right-side clean cortical legend cards inside brain_h box
    cl_x = lx + 332.0
    cl_w = lw - 344.0
    cort_items = [
        ("6v 腹侧运动前区", "音素与构音口型核心编码", "red", (bx_c - 21, by_c - 6)),
        ("4 初级运动皮层", "中央前回唇舌下颌直接驱动", "teal", (bx_c + 6, by_c - 22)),
        ("55b 喉部控制区", "声带发声、基频与语调调制", "amber", (bx_c - 17, by_c - 48)),
    ]
    cy_l = ly + 36.0
    for c_name, c_desc, c_col, (ptx, pty) in cort_items:
        ctok = color_token(c_col)
        c.rect(cl_x, cy_l, cl_w, 52, fill=ctok["tint"], stroke=ctok["border"], stroke_width=1.1, rx=5)
        c.text(cl_x + 10, cy_l + 16, c_name, size=9.4, fill=ctok["dark"], weight=700)
        c.text(cl_x + 10, cy_l + 36, c_desc, size=8.8, fill=PALETTE["ink_2"])
        # Leader line only if short/clean; draw subtle horizontal connector from brain right side
        cy_l += 60.0

    # Lower section: 5-tier Sensor Resolution vs Invasiveness Ladder
    lad_y = ly + brain_h + 12.0
    lad_h = lh - brain_h - 14.0
    c.rect(lx, lad_y, lw, lad_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, lad_y + 16, "五类脑电/神经传感器：空间分辨率与手术侵入性阶梯（由上至下侵入性与信噪比逐级跃升）", size=9.4, fill=PALETTE["ink"], weight=700)

    # Column headers
    c.text(lx + 16, lad_y + 36, "传感器类型", size=8.8, fill=PALETTE["ink_3"], weight=700)
    c.text(lx + 150, lad_y + 36, "侵入层级", size=8.8, fill=PALETTE["ink_3"], weight=700)
    c.text(lx + 248, lad_y + 36, "空间分辨率相对精度条", size=8.8, fill=PALETTE["ink_3"], weight=700)
    c.text(lx + 450, lad_y + 36, "物理尺度", size=8.8, fill=PALETTE["ink_3"], weight=700)

    sensors = [
        ("EEG 头皮脑电", "无创·头皮", 0.14, "~10–30 mm", "slate"),
        ("MEG 脑磁图", "无创·磁屏蔽", 0.30, "~5–10 mm", "teal"),
        ("fMRI 功能磁共振", "无创·血氧滞后", 0.50, "~1–3 mm", "indigo"),
        ("ECoG 硬膜下网格", "半侵入·皮层表", 0.72, "~1–3 mm", "amber"),
        ("犹他微电极阵列", "侵入·皮层内", 0.96, "~0.05–0.4 mm", "red"),
    ]
    bar_x0 = lx + 248.0
    bar_w_max = 190.0
    sy_row = lad_y + 48.0
    row_step = 42.0
    for s_name, s_inv, s_frac, s_res, s_col in sensors:
        stok = color_token(s_col)
        c.rect(lx + 10, sy_row, lw - 20, 34, fill=PALETTE["surface"], stroke=stok["border"], stroke_width=1.0, rx=5)
        c.text(lx + 18, sy_row + 17, s_name, size=9.2, fill=stok["dark"], weight=700)
        c.rect(lx + 144, sy_row + 7, 94, 20, fill=stok["soft"], stroke="none", rx=4)
        c.text(lx + 191, sy_row + 17, s_inv, size=8.8, fill=stok["dark"], weight=600, anchor="middle")
        # Resolution bar
        c.rect(bar_x0, sy_row + 9, bar_w_max, 16, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=3)
        c.rect(bar_x0, sy_row + 9, bar_w_max * s_frac, 16, fill=stok["fg"], stroke="none", rx=3, opacity=0.84)
        c.text(lx + 450, sy_row + 17, s_res, size=8.8, fill=PALETTE["ink_2"], weight=700, mono=True)
        sy_row += row_step

    # ---------------- Right Panel: 2025 Dual Breakthroughs ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 2025 侵入式脑机语音两大里程碑对照",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Card 1: Wairagkar 2025 Nature
    c1_h = 216.0
    c.rect(rx, ry, rw, c1_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.3, rx=7)
    c.rect(rx + 1, ry + 1, rw - 2, 28, fill=SEMANTIC["teal"]["soft"], stroke="none", rx=6)
    c.line(rx + 1, ry + 29, rx + rw - 1, ry + 29, stroke=SEMANTIC["teal"]["border"], stroke_width=1.0)
    c.text(rx + 12, ry + 15, "① Wairagkar 等（2025, Nature）：10 ms 帧移微电极瞬时语音 + 语调合成", size=10.0, fill=SEMANTIC["teal"]["dark"], weight=700)

    # Mini 3-stage pipeline inside Card 1
    st1_y = ry + 42.0
    bw_p = 132.0
    gap_p = (rw - 24.0 - 3 * bw_p) / 2.0
    w_stages = [
        ("256 通道微电极", "6v / 4 / 55b 皮层", "indigo"),
        ("10 ms 因果解码", "直出声学特征帧", "teal"),
        ("瞬时发声合成", "保留语调与哼唱", "green"),
    ]
    for i, (wt, wd, wcol) in enumerate(w_stages):
        wx = rx + 12.0 + i * (bw_p + gap_p)
        wtok = color_token(wcol)
        c.rect(wx, st1_y, bw_p, 48, fill=PALETTE["surface"], stroke=wtok["fg"], stroke_width=1.2, rx=5)
        c.text(wx + bw_p / 2.0, st1_y + 16, wt, size=9.2, fill=wtok["dark"], weight=700, anchor="middle")
        c.text(wx + bw_p / 2.0, st1_y + 34, wd, size=8.8, fill=PALETTE["ink_3"], anchor="middle")
        if i < 2:
            c.line(wx + bw_p + 2, st1_y + 24, wx + bw_p + gap_p - 3, st1_y + 24, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")

    w_bullets = [
        "• 摒弃“先译词再整句 TTS”的数秒滞后，每 10 ms 增量直驱神经声码器。",
        "• 同步实时解码基频起伏、重音强调、疑问升调以及非词哼唱与叹息。",
        "• 让重度失语患者首次接近自然对话节奏，实现边想边说的实时听觉反馈。",
    ]
    wy_b = st1_y + 62.0
    for wb in w_bullets:
        wl = wrap_text(wb, rw - 24, font_size=9.2)
        h_u = c.multiline_text(rx + 12, wy_b, wl, size=9.2, line_height=1.38, fill=PALETTE["ink_2"])
        wy_b += h_u + 8.0

    # Card 2: Kunz 2025 Cell
    c2_y = ry + c1_h + 14.0
    c2_h = 216.0
    c.rect(rx, c2_y, rw, c2_h, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.3, rx=7)
    c.rect(rx + 1, c2_y + 1, rw - 2, 28, fill=SEMANTIC["indigo"]["soft"], stroke="none", rx=6)
    c.line(rx + 1, c2_y + 29, rx + rw - 1, c2_y + 29, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0)
    c.text(rx + 12, c2_y + 15, "② Kunz 等（2025, Cell）：无声内心言语解码 + 密码词隐私门控", size=10.0, fill=SEMANTIC["indigo"]["dark"], weight=700)

    # Mini 3-stage pipeline inside Card 2 (with privacy lock gate)
    st2_y = c2_y + 42.0
    k_stages = [
        ("无声内心默想", "运动皮层低维表征", "indigo"),
        ("密码词隐私门控", "默念口令才解锁", "amber"),
        ("受控开放词解码", "阻断私密想法泄露", "green"),
    ]
    for i, (kt, kd, kcol) in enumerate(k_stages):
        kx = rx + 12.0 + i * (bw_p + gap_p)
        ktok = color_token(kcol)
        c.rect(kx, st2_y, bw_p, 48, fill=PALETTE["surface"], stroke=ktok["fg"], stroke_width=1.2, rx=5, dash="4,2" if i == 1 else "")
        c.text(kx + bw_p / 2.0, st2_y + 16, kt, size=9.2, fill=ktok["dark"], weight=700, anchor="middle")
        c.text(kx + bw_p / 2.0, st2_y + 34, kd, size=8.8, fill=PALETTE["ink_3"], anchor="middle")
        if i < 2:
            c.line(kx + bw_p + 2, st2_y + 24, kx + bw_p + gap_p - 3, st2_y + 24, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="ink")

    k_bullets = [
        "• 证明纯无声内心言语（Inner Speech）与尝试发声共享可分神经子空间。",
        "• 创新引入“神经密码词开关”：未默念特定解锁短语时，解码输出保持静默。",
        "• 解决脑机接口核心伦理关切——确保只有用户主动授权的意图才会被译出。",
    ]
    ky_b = st2_y + 62.0
    for kb in k_bullets:
        kl = wrap_text(kb, rw - 24, font_size=9.2)
        h_u = c.multiline_text(rx + 12, ky_b, kl, size=9.2, line_height=1.38, fill=PALETTE["ink_2"])
        ky_b += h_u + 8.0

    # Bottom synthesis strip in right panel
    syn_y = c2_y + c2_h + 12.0
    syn_h = rh - (syn_y - ry) - 2.0
    c.rect(rx, syn_y, rw, syn_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 12, syn_y + 18, "双轴互补演进：表达实时性 × 神经隐私可控性", size=9.6, fill=PALETTE["ink"], weight=700)
    c.text(rx + 12, syn_y + 38, "Wairagkar 解决“说得像真人且零句级延迟”；Kunz 解决“不用发声且守住内心隐私红线”。", size=8.8, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch20_bearing_bpfo_envelope.svg
#    Left: SKF 6205 bearing outer-race defect (BPFO) physical cross-section
#    Right: Signal chain (HF resonance -> Hilbert envelope -> 107.8 vs 107.3 Hz + kurtosis)
# ---------------------------------------------------------------------------

def build_ch20_bearing_bpfo_envelope() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 452.0
    right_w = avail_w - left_w - col_gap

    title = "滚动轴承外圈故障（BPFO）周期冲击机理与希尔伯特包络谱诊断链"
    subtitle = "左栏解析 SKF 6205 滚珠碾过外圈点蚀产生周期高频激振；右栏经带通与希尔伯特解调在包络谱 107.8 Hz 命中理论 BPFO = 107.3 Hz，并对照 CWRU 97.mat 与 135.mat 峰度"
    footer = "非语音域偏移启示：轴承早期故障频率调制在 2–6.5 kHz 金属高频共振载波上，带通滤波配希尔伯特包络谱可清晰解调 107.8 Hz 主峰及其谐波。"

    body_h = 548.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Bearing BPFO Physical Cross-Section ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 滚动轴承外圈故障（BPFO）物理结构剖面",
        color="amber", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    diag_h = 326.0
    c.rect(lx, ly, lw, diag_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    bcx = lx + lw / 2.0
    bcy = ly + 158.0
    r_out_ext = 114.0
    r_out_int = 94.0
    r_pitch = 74.0
    r_in_ext = 54.0
    r_in_int = 34.0
    r_ball = 17.5

    # Outer ring (stationary)
    c.circle(bcx, bcy, r_out_ext, fill="#E7E2D6", stroke=PALETTE["ink_2"], stroke_width=1.6)
    c.circle(bcx, bcy, r_out_int, fill=PALETTE["surface"], stroke=PALETTE["ink_2"], stroke_width=1.3)
    # Pitch circle (cage orbit, dashed)
    c.raw(
        f'  <circle cx="{_fmt(bcx)}" cy="{_fmt(bcy)}" r="{_fmt(r_pitch)}" '
        f'fill="none" stroke="{SEMANTIC["teal"]["border"]}" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    # Inner ring & rotating shaft
    c.circle(bcx, bcy, r_in_ext, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6)
    c.circle(bcx, bcy, r_in_int, fill=PALETTE["panel"], stroke=PALETTE["ink_2"], stroke_width=1.3)

    # Shaft rotation arrow inside inner bore
    c.path(_arc_path(bcx, bcy, 20.0, 210, 330, sweep=1), stroke=SEMANTIC["teal"]["fg"], stroke_width=1.8, arrow_end="teal")
    c.text(bcx, bcy - 4, "内圈", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(bcx, bcy + 10, "旋转", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # 9 rolling balls (Nb = 9 for SKF 6205), with one ball right at bottom (270 deg) striking the outer race spall
    nb = 9
    for i in range(nb):
        ang = math.radians(270.0 + i * (360.0 / nb))
        bx_i = bcx + r_pitch * math.cos(ang)
        by_i = bcy - r_pitch * math.sin(ang)
        is_hit = (i == 0)
        c.circle(
            bx_i, by_i, r_ball,
            fill=SEMANTIC["red"]["soft"] if is_hit else PALETTE["surface"],
            stroke=SEMANTIC["red"]["fg"] if is_hit else PALETTE["ink_2"],
            stroke_width=1.9 if is_hit else 1.3,
        )
        c.circle(bx_i - 4, by_i - 4, 3.0, fill="#FFFFFF", stroke="none")

    # Outer race spall / pitting notch at 6 o'clock (bcx, bcy + r_out_int)
    sp_y = bcy + r_out_int
    spall_d = _polygon_path([
        (bcx - 12, sp_y - 1),
        (bcx - 6, sp_y + 10),
        (bcx, sp_y + 4),
        (bcx + 6, sp_y + 11),
        (bcx + 12, sp_y - 1),
    ])
    c.path(spall_d, fill=SEMANTIC["red"]["fg"], stroke=SEMANTIC["red"]["dark"], stroke_width=1.1,
           bounds=(bcx - 12, sp_y - 1, bcx + 12, sp_y + 11))

    # Impact shock waves radiating from spall
    for r_sh in [18, 28]:
        c.path(_arc_path(bcx, sp_y + 4, r_sh, 235, 305, sweep=1), stroke=SEMANTIC["red"]["fg"], stroke_width=1.4, opacity=0.85)

    # Clean perimeter labels (zero overlap with rings)
    c.text(bcx, ly + 22, "外圈（固定静止）· SKF 6205 驱动端轴承 (Nb = 9 颗滚珠)", size=9.2, fill=PALETTE["ink"], weight=700, anchor="middle")
    c.text(bcx, ly + diag_h - 18, "外圈点蚀剥落坑：滚珠每碾过一次产生 2–6.5 kHz 瞬态高频冲击", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Lower parameter & CWRU kurtosis comparison card inside Left Panel
    info_y = ly + diag_h + 12.0
    info_h = lh - diag_h - 14.0
    c.rect(lx, info_y, lw, info_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(lx + 12, info_y + 18, "SKF 6205 理论特征频率与 CWRU 实测峰度对照", size=9.8, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.line(lx + 12, info_y + 30, lx + lw - 12, info_y + 30, stroke=PALETTE["line"], stroke_width=0.9)

    c.text(lx + 12, info_y + 48, "理论外圈故障频率：BPFO = 3.5848 × f_shaft = 107.3 Hz", size=9.0, fill=PALETTE["ink_2"], weight=600, mono=True)
    c.text(lx + 12, info_y + 66, "（主轴转速 1,796 rpm → f_shaft = 29.93 Hz）", size=8.8, fill=PALETTE["ink_3"])

    # Two side-by-side CWRU kurtosis boxes
    kw_b = (lw - 34.0) / 2.0
    ky_b = info_y + 82.0
    c.rect(lx + 12, ky_b, kw_b, 68, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.1, rx=5)
    c.text(lx + 20, ky_b + 16, "CWRU 正常基线 97.mat", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(lx + 20, ky_b + 36, "峰度 Kurt = 2.79", size=10.6, fill=SEMANTIC["green"]["dark"], weight=700, mono=True)
    c.text(lx + 20, ky_b + 54, "近似平稳高斯背景振动", size=8.8, fill=PALETTE["ink_3"])

    kx2 = lx + 22 + kw_b
    c.rect(kx2, ky_b, kw_b, 68, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.1, rx=5)
    c.text(kx2 + 8, ky_b + 16, "CWRU 外圈故障 135.mat", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(kx2 + 8, ky_b + 36, "峰度 Kurt = 6.73", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(kx2 + 8, ky_b + 54, "强冲击尖峰（峰度跃升 2.41×）", size=8.8, fill=PALETTE["ink_3"])

    # ---------------- Right Panel: 3-Stage Signal Processing Chain ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 三阶包络解调链：高频共振调制波形 → 希尔伯特包络 → 包络谱 107.8 Hz 精准命中",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    stage_gap = 18.0
    s1_h = 128.0
    s2_h = 126.0
    s3_h = rh - s1_h - s2_h - 2 * stage_gap - 6.0

    # Stage 1: High-frequency resonance modulated impulse train (0..40 ms, period 9.276 ms)
    y1 = ry + 2.0
    c.rect(rx, y1, rw, s1_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(rx + 12, y1 + 15, "① 高频共振调制波形（2–6.5 kHz 带通滤出 3.4 kHz 壳体“钟声”冲击串）", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700)

    p1_x0, p1_x1 = rx + 46.0, rx + rw - 16.0
    p1_ym = y1 + 74.0
    p1_amp = 40.0
    c.line(p1_x0, p1_ym, p1_x1, p1_ym, stroke=PALETTE["line_strong"], stroke_width=0.9)

    T_imp = 1000.0 / 107.8  # 9.276 ms
    t_win = 42.0            # ms
    N_pts = 260
    wf_pts: list[tuple[float, float]] = []
    env_pts: list[tuple[float, float]] = []
    for k in range(N_pts + 1):
        tm = t_win * k / N_pts
        # Sum of exponentially damped impulses every T_imp starting at 3.5 ms
        env = 0.08
        for m in range(5):
            dt = tm - (3.5 + m * T_imp)
            if dt >= 0.0:
                env += 0.92 * math.exp(-dt / 1.95) * (1.0 - math.exp(-dt / 0.22))
        env = min(env, 1.05)
        carrier = math.sin(2.0 * math.pi * 1.65 * tm)
        xx = p1_x0 + (tm / t_win) * (p1_x1 - p1_x0)
        wf_pts.append((xx, p1_ym - p1_amp * env * carrier))
        env_pts.append((xx, env))

    svg_polyline(c, wf_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=1.35)
    # Mark impulse spacing T_BPFO between impulse 1 and impulse 2
    ix1 = p1_x0 + (3.5 / t_win) * (p1_x1 - p1_x0)
    ix2 = p1_x0 + ((3.5 + T_imp) / t_win) * (p1_x1 - p1_x0)
    c.line(ix1, y1 + 31, ix2, y1 + 31, stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, arrow_start="red", arrow_end="red")
    c.text((ix1 + ix2) / 2.0, y1 + 42, "T ≈ 9.28 ms (107.8 Hz)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(p1_x0 - 8, p1_ym, "幅值", size=8.8, fill=PALETTE["ink_3"], anchor="end")

    # Downward arrow 1 -> 2
    c.line(rx + rw / 2.0, y1 + s1_h + 1, rx + rw / 2.0, y1 + s1_h + stage_gap - 2, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")

    # Stage 2: Hilbert analytic envelope demodulation
    y2 = y1 + s1_h + stage_gap
    c.rect(rx, y2, rw, s2_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(rx + 12, y2 + 15, "② 希尔伯特变换包络解调：|z(t)| = |x_bp(t) + j·H{x_bp(t)}| 剥离高频载波", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700)

    p2_ybot = y2 + s2_h - 22.0
    p2_ytop = y2 + 34.0
    c.line(p1_x0, p2_ybot, p1_x1, p2_ybot, stroke=PALETTE["line_strong"], stroke_width=0.9)
    # Faint rectified raw waves underneath + bold amber Hilbert envelope
    env_poly = [(p1_x0, p2_ybot)]
    env_line: list[tuple[float, float]] = []
    for xx, ev in env_pts:
        yy = p2_ybot - ev * (p2_ybot - p2_ytop) * 0.92
        env_poly.append((xx, yy))
        env_line.append((xx, yy))
    env_poly.append((p1_x1, p2_ybot))
    c.path(_polygon_path(env_poly), fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.75)
    svg_polyline(c, env_line, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.2)
    c.text(p1_x0 - 8, (p2_ytop + p2_ybot) / 2.0, "|z(t)|", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end", mono=True)
    c.text(p1_x1 - 4, y2 + 36, "纯周期故障冲击包络（去除高频振荡）", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")

    # Downward arrow 2 -> 3
    c.line(rx + rw / 2.0, y2 + s2_h + 1, rx + rw / 2.0, y2 + s2_h + stage_gap - 2, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")

    # Stage 3: Envelope Spectrum FFT (0..360 Hz)
    y3 = y2 + s2_h + stage_gap
    c.rect(rx, y3, rw, s3_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(rx + 12, y3 + 15, "③ 包络谱 FFT（0–360 Hz）：135.mat 主峰 107.8 Hz 精准命中理论 BPFO = 107.3 Hz", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700)

    s3_x0, s3_x1 = rx + 46.0, rx + rw - 16.0
    s3_ytop = y3 + 32.0
    s3_ybot = y3 + s3_h - 34.0
    f_max = 360.0

    def mf(freq: float) -> float:
        return s3_x0 + (freq / f_max) * (s3_x1 - s3_x0)

    def ma(amp: float) -> float:
        return s3_ybot - amp * (s3_ybot - s3_ytop)

    for ft in [0, 50, 100, 150, 200, 250, 300, 350]:
        xx = mf(ft)
        c.line(xx, s3_ytop, xx, s3_ybot, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(xx, s3_ybot + 13, f"{ft}", size=8.6, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Theoretical BPFO vertical red dashed reference at 107.3 Hz
    c.line(mf(107.3), s3_ytop - 2, mf(107.3), s3_ybot, stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="4,3")

    # Synthetic realistic envelope spectra: normal 97.mat (flat low floor) vs fault 135.mat (peaks at 107.8, 215.6, 323.4 Hz)
    pts_norm: list[tuple[float, float]] = []
    pts_fault: list[tuple[float, float]] = []
    for k in range(361):
        f = float(k)
        # Smooth low noise floor for 97.mat
        a_n = 0.05 + 0.015 * math.sin(0.27 * f) ** 2 + 0.01 * math.cos(0.61 * f) ** 2
        # Fault 135.mat: sharp peaks at 107.8, 215.6, 323.4 Hz + subtle shaft sideband at 29.93 Hz
        a_f = (
            0.06
            + 0.88 * math.exp(-0.5 * ((f - 107.8) / 1.9) ** 2)
            + 0.44 * math.exp(-0.5 * ((f - 215.6) / 2.2) ** 2)
            + 0.22 * math.exp(-0.5 * ((f - 323.4) / 2.4) ** 2)
            + 0.11 * math.exp(-0.5 * ((f - 29.93) / 2.5) ** 2)
            + 0.02 * math.sin(0.37 * f) ** 2
        )
        pts_norm.append((mf(f), ma(a_n)))
        pts_fault.append((mf(f), ma(min(a_f, 0.96))))

    svg_polyline(c, pts_fault, stroke=SEMANTIC["red"]["fg"], stroke_width=1.8)
    svg_polyline(c, pts_norm, stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, dash="4,2")

    # Peak markers & clean annotations
    c.circle(mf(107.8), ma(0.94), 4.2, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.rect(mf(116), s3_ytop + 2, 184, 38, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(mf(123), s3_ytop + 14, "实测主峰 107.8 Hz (135.mat)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(mf(123), s3_ytop + 30, "理论 BPFO = 107.3 Hz (差 0.5 Hz)", size=8.8, fill=PALETTE["ink_2"], mono=True)

    c.text(mf(215.6), ma(0.50) - 8, "2× (215.6 Hz)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle", mono=True)
    c.text(mf(323.4), ma(0.28) - 8, "3× (323.4 Hz)", size=8.8, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle", mono=True)
    c.text(mf(286), ma(0.06) - 10, "正常 97.mat 底噪", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.line(s3_x0, s3_ytop - 2, s3_x0, s3_ybot, stroke=PALETTE["ink_2"], stroke_width=1.1)
    c.line(s3_x0, s3_ybot, s3_x1 + 4, s3_ybot, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="ink")
    c.text((s3_x0 + s3_x1) / 2.0, s3_ybot + 26, "包络频率 f（Hz）", size=8.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")
    c.text(s3_x0 - 8, (s3_ytop + s3_ybot) / 2.0, "幅值", size=8.8, fill=PALETTE["ink_3"], anchor="end")

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="amber")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 7. figures/svg/svg_ch23_ctmc_vrpo.svg
#    Left: Absorbing CTMC transition diagram + generator diagonal balance
#    Right: VRPO antithetic variance reduction paired cancellation geometry
# ---------------------------------------------------------------------------

def build_ch23_ctmc_vrpo() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 532.0
    right_w = avail_w - left_w - col_gap

    title = "吸收态离散扩散 CTMC 转移结构与 VRPO 对偶方差缩减几何"
    subtitle = "左栏刻画所有词表态单向落入吸收黑洞 [M] 及速率生成元 Q_abs 的反幂等行和守恒；右栏展示 VRPO 共享时刻与对偶对 (u, 1−u) 对消随机误差的几何机理"
    footer = "定理要点：Q_abs 的反幂等性令前向矩阵指数闭式坍缩为 α_bar·I + (1−α_bar)·1·e_M^T，而 VRPO 共享时刻配对偶采样可精确抵消线性误差并压低方差。"

    body_h = 554.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Absorbing CTMC Graph + Rate Matrix ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) 吸收态离散扩散 CTMC 单向转移图与速率矩阵主对角平衡",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Top half: CTMC directed state graph
    g_h = 266.0
    c.rect(lx, ly, lw, g_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, ly + 15, "所有洁净词表态以瞬时速率 +σ(τ) 单向落入吸收黑洞 [M]，无反向出边", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700)

    # Three clean vocabulary state nodes on left arc, absorbing black hole [M] on right
    m_cx, m_cy = lx + lw * 0.72, ly + 146.0
    r_clean = 26.0
    r_mask = 36.0
    clean_nodes = [
        ("a", lx + 116.0, ly + 72.0, "teal"),
        ("b", lx + 92.0, ly + 146.0, "indigo"),
        ("c", lx + 116.0, ly + 220.0, "green"),
    ]

    # Draw absorbing [M] double ring
    c.circle(m_cx, m_cy, r_mask + 6, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.3)
    c.circle(m_cx, m_cy, r_mask, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=2.2)
    c.text(m_cx, m_cy - 5, "[M]", size=14.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(m_cx, m_cy + 14, "吸收黑洞", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Self-loop on [M] (100% absorbing, rate 0 exit)
    loop_d = f"M {_fmt(m_cx + 28)} {_fmt(m_cy - 28)} C {_fmt(m_cx + 84)} {_fmt(m_cy - 64)}, {_fmt(m_cx + 84)} {_fmt(m_cy + 64)}, {_fmt(m_cx + 30)} {_fmt(m_cy + 28)}"
    c.path(loop_d, fill="none", stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, arrow_end="red",
           bounds=(m_cx + 28, m_cy - 64, m_cx + 84, m_cy + 64))
    c.text(m_cx + 76, m_cy - 8, "留存 100%", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(m_cx + 76, m_cy + 8, "出速率 = 0", size=8.8, fill=PALETTE["ink_3"], anchor="start", mono=True)

    # Clean nodes + arrows into [M] + self retention loops
    for lbl, nx, ny, ncol in clean_nodes:
        ntok = color_token(ncol)
        # Arrow to [M]
        vx_a, vy_a = m_cx - nx, m_cy - ny
        dist = math.hypot(vx_a, vy_a)
        ux_a, uy_a = vx_a / dist, vy_a / dist
        ax1, ay1 = nx + ux_a * (r_clean + 2), ny + uy_a * (r_clean + 2)
        ax2, ay2 = m_cx - ux_a * (r_mask + 9), m_cy - uy_a * (r_mask + 9)
        c.line(ax1, ay1, ax2, ay2, stroke=ntok["fg"], stroke_width=1.9, arrow_end=ncol)

        # Clean node circle
        c.circle(nx, ny, r_clean, fill=ntok["soft"], stroke=ntok["fg"], stroke_width=1.8)
        c.text(nx, ny, lbl, size=13.0, fill=ntok["dark"], weight=700, anchor="middle", mono=True)

        # Left-side retention loop
        sl_d = f"M {_fmt(nx - 18)} {_fmt(ny - 18)} C {_fmt(nx - 56)} {_fmt(ny - 34)}, {_fmt(nx - 56)} {_fmt(ny + 34)}, {_fmt(nx - 19)} {_fmt(ny + 18)}"
        c.path(sl_d, fill="none", stroke=ntok["border"], stroke_width=1.3, arrow_end=ncol,
               bounds=(nx - 56, ny - 34, nx - 18, ny + 34))

    # Clear annotations for rates & forbidden reverse transitions
    c.text(lx + 46, ly + 40, "留存率 e^(−Λ)", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.text(lx + 244, ly + 84, "+σ(τ) 掩码跳变", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(lx + 236, ly + 134, "+σ(τ)", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(lx + 244, ly + 204, "+σ(τ)（词间无串跳）", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(lx + lw - 12, ly + g_h - 14, "（示意 V=3；下表取 V=2）", size=8.8, fill=PALETTE["ink_3"], anchor="end")

    # Bottom half: Rate generator matrix Q_abs & closed-form P(Λ)
    mat_y = ly + g_h + 12.0
    mat_h = lh - g_h - 14.0
    c.rect(lx, mat_y, lw, mat_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(lx + 12, mat_y + 18, "速率矩阵 Q_abs 主对角平衡（V = 2 算例：[a, b, M]）与反幂等闭式指数", size=9.6, fill=PALETTE["ink"], weight=700)
    c.line(lx + 12, mat_y + 30, lx + lw - 12, mat_y + 30, stroke=PALETTE["line"], stroke_width=0.9)

    # Draw 3x3 matrix Q_abs on left, 3x3 P(Λ=ln2) on right
    def draw_3x3(mx0: float, my0: float, heading: str, rows_data: list[list[tuple[str, str]]], row_hdrs: list[str]) -> None:
        c.text(mx0 + 98, my0 + 10, heading, size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
        cw_m, ch_m = 48.0, 28.0
        gap_m = 4.0
        gx_m = mx0 + 30.0
        gy_m = my0 + 38.0
        for ci, ch_lbl in enumerate(row_hdrs):
            c.text(gx_m + ci * (cw_m + gap_m) + cw_m / 2.0, my0 + 27, ch_lbl, size=8.8, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)
        for ri, rh_lbl in enumerate(row_hdrs):
            ry_m = gy_m + ri * (ch_m + gap_m)
            c.text(gx_m - 10, ry_m + ch_m / 2.0, rh_lbl, size=8.8, fill=PALETTE["ink_3"], weight=700, anchor="end", mono=True)
            for ci, (val, col_c) in enumerate(rows_data[ri]):
                cx_m = gx_m + ci * (cw_m + gap_m)
                ctok = color_token(col_c)
                c.rect(cx_m, ry_m, cw_m, ch_m, fill=ctok["soft"], stroke=ctok["border"], stroke_width=1.0, rx=4)
                c.text(cx_m + cw_m / 2.0, ry_m + ch_m / 2.0, val, size=9.4, fill=ctok["dark"], weight=700, anchor="middle", mono=True)

    q_rows = [
        [("−1", "amber"), ("0", "slate"), ("+1", "red")],
        [("0", "slate"), ("−1", "amber"), ("+1", "red")],
        [("0", "slate"), ("0", "slate"), ("0", "green")],
    ]
    p_rows = [
        [("0.5", "teal"), ("0", "slate"), ("0.5", "red")],
        [("0", "slate"), ("0.5", "teal"), ("0.5", "red")],
        [("0", "slate"), ("0", "slate"), ("1.0", "red")],
    ]
    draw_3x3(lx + 18, mat_y + 38, "Q_abs = 1·e_M^T − I", q_rows, ["a", "b", "[M]"])
    c.line(lx + 216, mat_y + 114, lx + 266, mat_y + 114, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, arrow_end="indigo")
    c.text(lx + 241, mat_y + 98, "exp(Λ Q)", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    draw_3x3(lx + 276, mat_y + 38, "P(Λ=ln 2), α_bar=0.5", p_rows, ["a", "b", "[M]"])

    # Formula bar at bottom of matrix card
    c.rect(lx + 12, mat_y + mat_h - 46, lw - 24, 36, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, rx=5)
    c.text(lx + lw / 2.0, mat_y + mat_h - 34, "行和守恒：(−1) + (+1) = 0  |  反幂等性：Q_abs² = −Q_abs（特征值 0, −1）", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(lx + lw / 2.0, mat_y + mat_h - 18, "闭式解：P(τ_mask) = α_bar·I + (1 − α_bar)·1·e_M^T（验证误差 2.22e−16）", size=8.8, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # ---------------- Right Panel: VRPO Antithetic Cancellation Geometry ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) VRPO 共享时刻 + 对偶对 (u, 1−u) 正负误差抵消几何",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    gx0 = rx + 72.0
    gx1 = rx + rw - 18.0
    gy_top = ry + 26.0
    gy_bot = ry + 300.0

    # Ch23 §23.2.3 function: g_w(τ) = -(0.30 + 1.0 τ), g_l(τ) = -(0.65 + 1.1 τ) -> h(τ) = 0.35 + 0.10 τ
    # To make the slope and antithetic cancellation visually crystal-clear while keeping exact mean +0.40,
    # plot h(τ) = 0.35 + 0.10 τ on y ∈ [0.28, 0.50] (strictly linear scale!).
    y_min_h, y_max_h = 0.28, 0.50

    def mx_u(u: float) -> float:
        return gx0 + u * (gx1 - gx0)

    def my_h(val: float) -> float:
        return gy_bot - (val - y_min_h) / (y_max_h - y_min_h) * (gy_bot - gy_top)

    def h_fn(u: float) -> float:
        return 0.35 + 0.10 * u  # exact mean over [0,1] is 0.4000

    # Grid
    for yv in [0.30, 0.35, 0.40, 0.45, 0.50]:
        yy = my_h(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{yv:.2f}", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for xv in [0.0, 0.2, 0.5, 0.8, 1.0]:
        xx = mx_u(xv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 15, f"{xv:.1f}", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # True mean horizontal dashed line at 0.40
    c.line(gx0, my_h(0.40), gx1, my_h(0.40), stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, dash="6,3")
    c.text(gx0 + 10, my_h(0.40) - 11, "真偏好边际 Δ = +0.4000", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")

    # Plot h(u) linear trend + subtle curved reference showing slight quadratic convexity
    pts_lin = [(mx_u(i / 50.0), my_h(h_fn(i / 50.0))) for i in range(51)]
    svg_polyline(c, pts_lin, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.4)

    # Antithetic pair: u = 0.20 (h = 0.37, -0.03) and 1-u = 0.80 (h = 0.43, +0.03)
    u1, u2 = 0.20, 0.80
    h1, h2 = h_fn(u1), h_fn(u2)
    # Shaded symmetric error triangles (negative left, positive right)
    c.path(_polygon_path([(mx_u(u1), my_h(0.40)), (mx_u(0.5), my_h(0.40)), (mx_u(u1), my_h(h1))]),
           fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.75)
    c.path(_polygon_path([(mx_u(u2), my_h(0.40)), (mx_u(0.5), my_h(0.40)), (mx_u(u2), my_h(h2))]),
           fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.75)

    # Vertical error arrows -δ and +δ
    c.line(mx_u(u1), my_h(0.40), mx_u(u1), my_h(h1) - 4, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")
    c.line(mx_u(u2), my_h(0.40), mx_u(u2), my_h(h2) + 4, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")

    # Antithetic chord connecting (u, h(u)) and (1-u, h(1-u)) passing right through (0.5, 0.40)
    c.circle(mx_u(u1), my_h(h1), 5.5, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx_u(u2), my_h(h2), 5.5, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx_u(0.5), my_h(0.40), 6.2, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.6)

    # Independent sampling noisy estimate dot for contrast (+0.2925)
    c.circle(mx_u(0.50), my_h(0.2925), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    c.text(mx_u(0.50) + 10, my_h(0.2925), "独立采样估算 +0.2925（偏差 −0.1075）", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")

    # Crisp non-overlapping callouts
    c.text(mx_u(u1), my_h(h1) + 18, "左对偶 u=0.20", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    c.text(mx_u(u1), my_h(h1) + 33, "偏差 −0.030", size=8.8, fill=SEMANTIC["amber"]["dark"], anchor="middle", mono=True)
    c.text(mx_u(u2) + 6, my_h(h2) - 33, "右对偶 1−u=0.80", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(mx_u(u2) + 6, my_h(h2) - 18, "偏差 +0.030", size=8.8, fill=SEMANTIC["teal"]["dark"], anchor="middle", mono=True)

    c.rect(mx_u(0.44) - 96, my_h(0.478), 192, 36, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=5)
    c.text(mx_u(0.44), my_h(0.478) + 11, "对偶均值 [h(u)+h(1−u)] / 2", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(mx_u(0.44), my_h(0.478) + 26, "(−0.03 + 0.03)/2 = 0 精确抵消！", size=8.8, fill=SEMANTIC["green"]["dark"], anchor="middle")
    c.line(mx_u(0.44) + 22, my_h(0.478) + 36, mx_u(0.50), my_h(0.40) - 7, stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, dash="3,2")

    # Axes
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 6, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 50, (gy_top + gy_bot) / 2.0 - 9, "h(τ)", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text(gx0 - 50, (gy_top + gy_bot) / 2.0 + 9, "边际差", size=8.8, fill=PALETTE["ink_3"], anchor="middle")
    c.text((gx0 + gx1) / 2.0, gy_bot + 32, "共享随机掩码时刻 τ_mask ∈ [0, 1]（对偶配对关于 0.5 严格对称）", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Bottom variance-reduction comparison table inside Right Panel
    tb_y = gy_bot + 48.0
    tb_h = rh - (tb_y - ry) - 4.0
    c.rect(rx, tb_y, rw, tb_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 12, tb_y + 18, "K = 2 预算下三类采样策略实测对照", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.line(rx + 12, tb_y + 30, rx + rw - 12, tb_y + 30, stroke=PALETTE["line"], stroke_width=0.9)

    vrpo_rows = [
        ("① 独立随机采样", "τ_w ≠ τ_l 无相关性", "估算 +0.2925 (误差 −0.1075)", "red"),
        ("② 共享时刻采样", "τ_w = τ_l 抵消公共噪声", "估算 +0.4025 (误差 +0.0025)", "amber"),
        ("③ VRPO 共享 + 对偶", "(0.20, 0.80) 正负对偶抵消", "估算 +0.4000 (误差 0.0000)", "green"),
    ]
    ry_v = tb_y + 38.0
    for vn, vd, vr, vcol in vrpo_rows:
        vtok = color_token(vcol)
        c.rect(rx + 10, ry_v, rw - 20, 32, fill=vtok["tint"], stroke=vtok["border"], stroke_width=1.0, rx=5)
        c.text(rx + 18, ry_v + 16, vn, size=9.0, fill=vtok["dark"], weight=700)
        c.text(rx + 164, ry_v + 16, vd, size=8.8, fill=PALETTE["ink_2"])
        c.text(rx + rw - 18, ry_v + 16, vr, size=8.8, fill=vtok["dark"], weight=700, anchor="end", mono=True)
        ry_v += 38.0

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch23_infonce_psd.svg
#    Left: InfoNCE MI lower-bound ceiling ln K saturation curve
#    Right: PSD covariance eigenvalue spectrum & max(λ_i, 0) projection geometry
# ---------------------------------------------------------------------------

def build_ch23_infonce_psd() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 540.0
    right_w = avail_w - left_w - col_gap

    title = "InfoNCE 互信息对数天花板与半正定（PSD）协方差非负截断投影几何"
    subtitle = "左栏揭示 InfoNCE 互信息下界被 ln K 硬性封顶的饱和规律；右栏展示秩亏协方差浮点负特征值触发复根风险及向半正定锥 max(λ_k, 0) 投影的稳定解法"
    footer = "理论与数值双门禁：InfoNCE 互信息下界受 ln K 硬性封顶须扩大负样本池；小样本 FAD 须对称化并对特征值做 max(λ_k, 0) 截断投影，杜绝复数 NaN。"

    body_h = 544.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.0 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: InfoNCE ln K Saturation Curve ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) InfoNCE 互信息下界天花板 ln K 随候选数 K 的对数饱和曲线",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    gx0 = lx + 56.0
    gx1 = lx + lw - 18.0
    gy_top = ly + 26.0
    gy_bot = ly + 332.0
    k_max = 512.0
    mi_max = 6.8  # nats

    def mx_k(k: float) -> float:
        return gx0 + (k / k_max) * (gx1 - gx0)

    def my_mi(mi: float) -> float:
        return gy_bot - (mi / mi_max) * (gy_bot - gy_top)

    # Grid
    for yv in [0, 1, 2, 3, 4, 5, 6]:
        yy = my_mi(yv)
        c.line(gx0, yy, gx1, yy, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(gx0 - 8, yy, f"{yv}", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for kv in [0, 64, 128, 256, 384, 512]:
        xx = mx_k(kv)
        c.line(xx, gy_top, xx, gy_bot, stroke=PALETTE["grid"], stroke_width=0.95)
        c.text(xx, gy_bot + 15, f"{kv}", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Shaded blind-spot zone where ln K < True MI (5.0 nats), i.e., K < e^5 ≈ 148.4
    k_crit = math.exp(5.0)
    blind_poly = [(mx_k(1.0), my_mi(5.0)), (mx_k(k_crit), my_mi(5.0))]
    for s in range(40, -1, -1):
        kk = 1.0 + (k_crit - 1.0) * s / 40.0
        blind_poly.append((mx_k(kk), my_mi(math.log(kk))))
    c.path(_polygon_path(blind_poly), fill=SEMANTIC["red"]["soft"], stroke="none", opacity=0.68)

    # True MI horizontal line at 5.0 nats
    c.line(gx0, my_mi(5.0), gx1, my_mi(5.0), stroke=SEMANTIC["red"]["fg"], stroke_width=1.7, dash="6,3")
    c.text(gx1 - 4, my_mi(5.0) - 10, "真实互信息 I(A; T) = 5.0 nats", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")

    # Theoretical ceiling curve ln K (indigo) and practical achievable bound ln K - L_InfoNCE (teal)
    pts_ceil: list[tuple[float, float]] = []
    pts_lb: list[tuple[float, float]] = []
    for i in range(1, 257):
        kk = i * 2.0
        ceil_v = math.log(kk)
        # Achievable InfoNCE lower bound smoothly approaches min(ceil_v, 5.0) with small softmax loss
        lb_v = min(ceil_v, 5.0) - 0.32 * math.exp(-kk / 180.0) - 0.14
        pts_ceil.append((mx_k(kk), my_mi(ceil_v)))
        pts_lb.append((mx_k(kk), my_mi(max(0.0, lb_v))))

    svg_polyline(c, pts_ceil, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.5)
    svg_polyline(c, pts_lb, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.1, dash="5,3")

    # Key anchor markers: K=32 (3.47), K=149 (5.00), K=512 (6.24)
    c.circle(mx_k(32), my_mi(math.log(32)), 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.line(mx_k(32), my_mi(math.log(32)), mx_k(32), my_mi(5.0), stroke=SEMANTIC["red"]["fg"], stroke_width=1.5, dash="3,2")
    c.circle(mx_k(k_crit), my_mi(5.0), 5.0, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(mx_k(512), my_mi(math.log(512)), 4.6, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.3)

    # Non-overlapping callouts
    c.rect(mx_k(64), my_mi(3.32), 192, 40, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=4)
    c.text(mx_k(72), my_mi(3.32) + 13, "K = 32 被 ln 32 = 3.47 封顶", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(mx_k(72), my_mi(3.32) + 29, "盲区缺口高达 1.53 nats！", size=8.8, fill=PALETTE["ink_2"], mono=True)
    c.line(mx_k(36), my_mi(math.log(32)) + 2, mx_k(64), my_mi(3.32) + 14, stroke=SEMANTIC["red"]["fg"], stroke_width=1.1)

    c.text(mx_k(326), my_mi(6.36), "理论天花板 ln K（对数饱和）", size=8.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(mx_k(356), my_mi(4.24), "实际下界 ln K − L_InfoNCE", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(mx_k(k_crit) - 10, my_mi(5.48), "门槛 K ≥ e^5 ≈ 149", size=8.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")

    # Axes
    c.line(gx0, gy_top - 4, gx0, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2)
    c.line(gx0, gy_bot, gx1 + 6, gy_bot, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="ink")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 - 8, "互信息", size=9.0, fill=PALETTE["ink_2"], weight=700, anchor="middle")
    c.text(gx0 - 38, (gy_top + gy_bot) / 2.0 + 8, "(nats)", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.text((gx0 + gx1) / 2.0, gy_bot + 32, "批内候选样本总数 K（1 正样本 + K−1 负样本，线性刻度）", size=9.2, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Bottom concise formula box inside Left Panel
    fb_y = gy_bot + 48.0
    fb_h = lh - (fb_y - ly) - 4.0
    c.rect(lx, fb_y, lw, fb_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(lx + 12, fb_y + 18, "对数天花板不等式与工程含义", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(lx + 12, fb_y + 40, "I(A; T) ≥ ln K − L_InfoNCE ≤ ln K   （因交叉熵 L_InfoNCE ≥ 0）", size=9.2, fill=PALETTE["ink"], weight=700, mono=True)
    ln_notes = wrap_text("每把候选数 K 翻倍，上限仅多涨 ln 2 ≈ 0.693 nats；因此 CLAP 等跨模态对比训练必须借助大队列或跨卡 AllGather 扩充负样本，才能分辨细粒度声学细节。", lw - 24, font_size=8.8)
    c.multiline_text(lx + 12, fb_y + 56, ln_notes, size=8.8, line_height=1.38, fill=PALETTE["ink_2"])

    # ---------------- Right Panel: PSD Eigenvalue Spectrum & Projection ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) 半正定（PSD）协方差特征值谱与非负截断投影 max(λ_k, 0) 几何",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Top sub-panel: Eigenvalue spectrum bar chart (λ_1 .. λ_8, last 3 slightly negative -> clamped to 0)
    sp_h = 232.0
    c.rect(rx, ry, rw, sp_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(rx + 12, ry + 16, "① 秩亏样本（n < d）下对称中间矩阵 M 的特征值谱与非负截断", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700)

    sx0, sx1 = rx + 50.0, rx + rw - 16.0
    sy_top = ry + 36.0
    sy_zero = ry + 164.0
    sy_bot = ry + 206.0

    # Zero axis (PSD boundary)
    c.line(sx0, sy_zero, sx1, sy_zero, stroke=PALETTE["ink"], stroke_width=1.4)
    c.text(sx0 - 8, sy_zero, "0", size=9.0, fill=PALETTE["ink"], weight=700, anchor="end", mono=True)
    c.text(sx0 - 8, sy_top + 6, "+λ", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end", mono=True)
    c.text(sx0 - 8, sy_bot - 4, "−ε", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

    # Shaded negative danger band below zero
    c.rect(sx0, sy_zero, sx1 - sx0, sy_bot - sy_zero, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.72)

    eig_vals = [1.00, 0.72, 0.48, 0.28, 0.12, -0.18, -0.24, -0.30]  # Last 3 exaggerated visually for -1e-16 float noise
    n_e = len(eig_vals)
    egap = 12.0
    ebw = (sx1 - sx0 - 20.0 - (n_e - 1) * egap) / n_e
    for i, ev in enumerate(eig_vals):
        bx_e = sx0 + 10.0 + i * (ebw + egap)
        if ev >= 0:
            bh_e = ev * (sy_zero - sy_top - 10.0)
            c.rect(bx_e, sy_zero - bh_e, ebw, bh_e, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.3, rx=3)
            c.text(bx_e + ebw / 2.0, sy_zero + 15, f"λ{i+1}", size=8.8, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
        else:
            bh_e = abs(ev) * (sy_bot - sy_zero - 6.0) * 2.2
            c.rect(bx_e, sy_zero, ebw, bh_e, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.3, rx=3, dash="3,2")
            # Projection arrow snapping up to 0
            c.line(bx_e + ebw / 2.0, sy_zero + bh_e - 2, bx_e + ebw / 2.0, sy_zero + 3, stroke=SEMANTIC["green"]["fg"], stroke_width=1.8, arrow_end="green")
            c.circle(bx_e + ebw / 2.0, sy_zero, 4.0, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.1)
            c.text(bx_e + ebw / 2.0, sy_zero - 13, f"λ{i+1}→0", size=8.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Callout for negative float noise eigenvalues
    c.rect(rx + rw - 234, ry + 40, 218, 46, fill=PALETTE["surface"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=5)
    c.text(rx + rw - 226, ry + 55, "浮点微负根（≈ −4.3e−16，放大示意）", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(rx + rw - 226, ry + 72, "直接开 √λ 报复数 NaN → 截断为 0", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(sx0 + 10, sy_bot + 13, "正特征值保持不变；微负特征值经 λ_k^+ = max(λ_k, 0) 向上截断归零", size=8.8, fill=PALETTE["ink_2"])

    # Bottom sub-panel: Positive Semidefinite (PSD) Cone Frobenius Projection Geometry
    cn_y = ry + sp_h + 14.0
    cn_h = rh - sp_h - 16.0
    c.rect(rx, cn_y, rw, cn_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 12, cn_y + 18, "② 半正定锥 S_+^d 上的 Frobenius 最近正交投影几何", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700)

    # Draw PSD convex cone on left half of cn box
    apex_x, apex_y = rx + 62.0, cn_y + cn_h - 32.0
    # Cone rays: upper ray to (rx+178, cn_y+42), lower ray to (rx+262, cn_y+cn_h-38)
    u_rx, u_ry = rx + 168.0, cn_y + 42.0
    l_rx, l_ry = rx + 266.0, cn_y + cn_h - 52.0
    cone_d = _polygon_path([(apex_x, apex_y), (u_rx, u_ry), (rx + 258.0, cn_y + 62.0), (l_rx, l_ry)])
    c.path(cone_d, fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.78)
    c.line(apex_x, apex_y, u_rx, u_ry, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0)
    c.line(apex_x, apex_y, l_rx, l_ry, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0)
    c.circle(apex_x, apex_y, 3.8, fill=PALETTE["ink"], stroke="none")
    c.text(apex_x - 8, apex_y + 14, "0 矩阵", size=8.8, fill=PALETTE["ink_3"], anchor="start")
    c.text(rx + 174, cn_y + 112, "半正定锥 S_+^d", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(rx + 174, cn_y + 129, "(所有 λ_k ≥ 0)", size=8.8, fill=SEMANTIC["teal"]["dark"], anchor="middle", mono=True)

    # Point M outside cone (below lower boundary) and orthogonal projection M_+ on boundary
    # Lower boundary vector: (l_rx - apex_x, l_ry - apex_y) = (204, -20)
    bx_vec, by_vec = l_rx - apex_x, l_ry - apex_y
    b_len = math.hypot(bx_vec, by_vec)
    # Normal pointing outward (down-right)
    nx_v, ny_v = -by_vec / b_len, bx_vec / b_len  # (0.098, 0.995)
    proj_x = apex_x + 0.62 * bx_vec
    proj_y = apex_y + 0.62 * by_vec
    out_x = proj_x + 34.0 * nx_v
    out_y = proj_y + 34.0 * ny_v

    # Orthogonal projection arrow
    c.line(out_x, out_y - 4, proj_x, proj_y + 5, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")
    # Small right-angle marker at boundary
    c.rect(proj_x + 2, proj_y + 2, 7, 7, fill="none", stroke=PALETTE["ink_3"], stroke_width=0.9)
    c.circle(out_x, out_y, 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    c.circle(proj_x, proj_y, 5.2, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    c.text(out_x + 12, out_y + 2, "M（含微负特征值）", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(proj_x + 12, proj_y - 16, "M_+ 锥边界投影", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")

    # Right text card inside cone box
    cx_t = rx + 294.0
    cw_t = rw - 306.0
    c.rect(cx_t, cn_y + 38, cw_t, cn_h - 52, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(cx_t + 10, cn_y + 56, "PSD 安全 FAD 三步法", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700)
    psd_steps = [
        "1. 显式对称化：M = ½(M̃ + M̃^T)",
        "2. 对称谱分解：eigvalsh(M)",
        "3. 锥投影截断：λ_k^+ = max(λ_k, 0)",
    ]
    py_s = cn_y + 72.0
    for ps in psd_steps:
        pl = wrap_text(ps, cw_t - 20, font_size=8.8)
        hu = c.multiline_text(cx_t + 10, py_s, pl, size=8.8, line_height=1.35, fill=PALETTE["ink_2"])
        py_s += hu + 8.0
    # Unnumbered bottom verification note below the 3 steps
    c.line(cx_t + 10, py_s + 2, cx_t + cw_t - 10, py_s + 2, stroke=PALETTE["line"], stroke_width=0.9)
    ver_lines = wrap_text("实测验证：n=5 < d=12 秩亏下稳定输出 FAD = 17.7858，零复根。", cw_t - 20, font_size=8.8)
    c.multiline_text(cx_t + 10, py_s + 12, ver_lines, size=8.8, line_height=1.35, fill=SEMANTIC["green"]["dark"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 9. figures/svg/svg_ch23_foa_so3.svg
#    Left: FOA 0th-order monopole W & 1st-order polar figure-8 dipoles Y/Z/X
#    Right: SO(3) equivariant commutative diagram + 4x4 block-diagonal D^(1)(R)
# ---------------------------------------------------------------------------

def _polar_circle_pts(cx: float, cy: float, r: float, n_pts: int = 72) -> list[tuple[float, float]]:
    return [
        (cx + r * math.cos(2.0 * math.pi * i / n_pts), cy - r * math.sin(2.0 * math.pi * i / n_pts))
        for i in range(n_pts)
    ]


def _dipole_lobe_pts(
    cx: float,
    cy: float,
    r_max: float,
    axis_rad: float,
    n_pts: int = 48,
) -> list[tuple[float, float]]:
    """Sample true polar dipole lobe r(delta) = r_max * cos(delta), delta in [-pi/2, pi/2]."""
    pts: list[tuple[float, float]] = []
    for i in range(n_pts + 1):
        delta = -0.5 * math.pi + math.pi * i / n_pts
        rr = r_max * math.cos(delta)
        theta = axis_rad + delta
        pts.append((cx + rr * math.cos(theta), cy - rr * math.sin(theta)))
    return pts


def build_ch23_foa_so3() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    left_w = 484.0
    right_w = avail_w - left_w - col_gap

    title = "FOA球谐极坐标响应与SO(3)旋转等变"
    subtitle = "左：AmbiX单极与双瓣偶极曲线；右：旋转交换图与块对角Wigner-D"
    footer = "三维旋转在FOA域化为4×4正交块对角变换：W不变，Y/Z/X阶内旋转（误差≤4.5e−16）。"

    body_h = 540.0
    footer_lines = wrap_text(footer, avail_w - 28, font_size=11.0)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = c.draw_header(title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: FOA Polar Monopole W + Three Polar Dipoles Y/Z/X ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, body_h,
        header="(a) AmbiX 四通道极坐标响应",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.5,
    )

    # Top card: 0th-order monopole W with sampled polar contour path
    w_h = 124.0
    c.rect(lx, ly, lw, w_h, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.2, rx=6)
    c.text(lx + 12, ly + 17, "W（l=0 全向单极）", size=10.2, fill=SEMANTIC["teal"]["dark"], weight=700)
    wcx, wcy, wr = lx + 92.0, ly + 72.0, 36.0
    c.line(wcx - wr - 8, wcy, wcx + wr + 8, wcy, stroke=PALETTE["line"], stroke_width=0.9)
    c.line(wcx, wcy - wr - 8, wcx, wcy + wr + 8, stroke=PALETTE["line"], stroke_width=0.9)
    c.path(_polygon_path(_polar_circle_pts(wcx, wcy, wr * 0.5, 48)), fill="none", stroke=SEMANTIC["teal"]["border"], stroke_width=0.9, dash="3,2",
           bounds=(wcx - wr, wcy - wr, wcx + wr, wcy + wr))
    c.path(_polygon_path(_polar_circle_pts(wcx, wcy, wr, 72)), fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.1,
           bounds=(wcx - wr, wcy - wr, wcx + wr, wcy + wr))
    c.text(wcx, wcy, "+1", size=12.5, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    c.text(lx + 162, ly + 52, "r(θ)≡1（球对称）", size=9.8, fill=PALETTE["ink_2"], weight=600)
    c.text(lx + 162, ly + 78, "旋转不变：W'=W", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(lx + 162, ly + 100, "左上 1×1 块 [1]", size=9.4, fill=PALETTE["ink_3"])

    # Middle row: 3 true polar figure-8 dipole cards (Y, Z, X)
    dip_y = ly + w_h + 12.0
    dip_h = 266.0
    d_gap = 10.0
    dw = (lw - 2 * d_gap) / 3.0

    dipoles = [
        ("Y (m=−1)", "左+/右−", "|sinφ|", math.pi, "teal"),
        ("Z (m=0)", "上+/下−", "|sinθ|", 0.5 * math.pi, "indigo"),
        ("X (m=+1)", "前+/后−", "|cosφ|", 0.5 * math.pi, "green"),
    ]
    for idx, (d_hdr, pn_l, d_eq, axis_rad, d_col) in enumerate(dipoles):
        dx = lx + idx * (dw + d_gap)
        dtok = color_token(d_col)
        c.rect(dx, dip_y, dw, dip_h, fill=PALETTE["panel"], stroke=dtok["border"], stroke_width=1.1, rx=6)
        c.text(dx + dw / 2.0, dip_y + 20, d_hdr, size=10.4, fill=dtok["dark"], weight=700, anchor="middle", mono=True)

        dcx = dx + dw / 2.0
        dcy = dip_y + 124.0
        r_max = 56.0
        c.path(_polygon_path(_polar_circle_pts(dcx, dcy, r_max, 64)), fill="none", stroke=PALETTE["line"], stroke_width=0.9, dash="3,2",
               bounds=(dcx - r_max, dcy - r_max, dcx + r_max, dcy + r_max))
        c.path(_polygon_path(_polar_circle_pts(dcx, dcy, r_max * 0.5, 48)), fill="none", stroke=PALETTE["grid"], stroke_width=0.9,
               bounds=(dcx - r_max, dcy - r_max, dcx + r_max, dcy + r_max))
        c.line(dcx - r_max - 4, dcy, dcx + r_max + 4, dcy, stroke=PALETTE["line_strong"], stroke_width=0.85, dash="2,2")
        c.line(dcx, dcy - r_max - 4, dcx, dcy + r_max + 4, stroke=PALETTE["line_strong"], stroke_width=0.85, dash="2,2")

        pos_pts = _dipole_lobe_pts(dcx, dcy, r_max, axis_rad, n_pts=56)
        neg_pts = _dipole_lobe_pts(dcx, dcy, r_max, axis_rad + math.pi, n_pts=56)
        c.path(_polygon_path(pos_pts), fill=dtok["soft"], stroke=dtok["fg"], stroke_width=2.1, opacity=0.88,
               bounds=(dcx - r_max, dcy - r_max, dcx + r_max, dcy + r_max))
        c.path(_polygon_path(neg_pts), fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=2.1, opacity=0.88,
               bounds=(dcx - r_max, dcy - r_max, dcx + r_max, dcy + r_max))
        c.path(_polygon_path(_dipole_lobe_pts(dcx, dcy, r_max * 0.55, axis_rad, n_pts=36)), fill="none", stroke=dtok["border"], stroke_width=1.0, dash="2,2")
        c.path(_polygon_path(_dipole_lobe_pts(dcx, dcy, r_max * 0.55, axis_rad + math.pi, n_pts=36)), fill="none", stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, dash="2,2")
        c.circle(dcx, dcy, 3.0, fill=PALETTE["ink"], stroke="#FFFFFF", stroke_width=1.0)

        px_p = dcx + 0.54 * r_max * math.cos(axis_rad)
        py_p = dcy - 0.54 * r_max * math.sin(axis_rad)
        px_n = dcx - 0.54 * r_max * math.cos(axis_rad)
        py_n = dcy + 0.54 * r_max * math.sin(axis_rad)
        c.text(px_p, py_p, "+", size=12.0, fill=dtok["dark"], weight=700, anchor="middle", mono=True)
        c.text(px_n, py_n, "−", size=12.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)

        c.text(dx + dw / 2.0, dip_y + 212, pn_l, size=9.8, fill=PALETTE["ink_2"], weight=600, anchor="middle")
        c.text(dx + dw / 2.0, dip_y + 236, d_eq, size=9.8, fill=dtok["dark"], weight=700, anchor="middle", mono=True)

    # Bottom concise formula card
    inv_y = dip_y + dip_h + 12.0
    inv_h = lh - (inv_y - ly) - 2.0
    c.rect(lx, inv_y, lw, inv_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(lx + 12, inv_y + 24, "b=[W,Y,Z,X]^T=[1,uy,uz,ux]^T·S", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=700, mono=True)
    c.text(lx + 12, inv_y + 52, "I_a'=R·I_a | ||I_a'||守恒", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=600, mono=True)

    # ---------------- Right Panel: SO(3) Equivariant Commutative Diagram ----------------
    rx0 = pad_x + left_w + col_gap
    rx, ry, rw, rh = c.card(
        rx0, y_cur, right_w, body_h,
        header="(b) SO(3) 旋转交换图与块对角 Wigner-D",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.5,
    )

    cd_h = 270.0
    c.rect(rx, ry, rw, cd_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    node_w = 212.0
    node_h = 82.0
    x_left = rx + 14.0
    x_right = rx + rw - node_w - 14.0
    y_top_n = ry + 18.0
    y_bot_n = ry + cd_h - node_h - 14.0

    def draw_cd_node(
        nx: float,
        ny: float,
        col: str,
        title_n: str,
        line1: str,
        line2: str,
        arrow_deg: float | None = None,
    ) -> None:
        ntok = color_token(col)
        c.rect(nx, ny, node_w, node_h, fill=PALETTE["surface"], stroke=ntok["fg"], stroke_width=1.5, rx=6)
        c.rect(nx + 1, ny + 1, node_w - 2, 24, fill=ntok["soft"], stroke="none", rx=5)
        c.text(nx + node_w / 2.0, ny + 13.0, title_n, size=9.6, fill=ntok["dark"], weight=700, anchor="middle")
        if arrow_deg is not None:
            mcx, mcy, mr = nx + 26.0, ny + 53.0, 15.0
            c.circle(mcx, mcy, mr, fill=ntok["tint"], stroke=ntok["border"], stroke_width=1.0)
            rad = math.radians(arrow_deg)
            c.line(mcx, mcy, mcx - mr * 0.8 * math.sin(rad), mcy - mr * 0.8 * math.cos(rad), stroke=ntok["fg"], stroke_width=2.0, arrow_end=col)
            if arrow_deg > 0:
                c.path(_arc_path(mcx, mcy, 9.0, 90.0, 175.0, sweep=0), stroke=ntok["fg"], stroke_width=1.2)
            c.text(nx + 48, ny + 43, line1, size=9.4, fill=PALETTE["ink"], weight=700, mono=True)
            c.text(nx + 48, ny + 63, line2, size=9.2, fill=PALETTE["ink_3"])
        else:
            c.text(nx + node_w / 2.0, ny + 44, line1, size=9.4, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
            if line2:
                c.text(nx + node_w / 2.0, ny + 64, line2, size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    draw_cd_node(x_left, y_top_n, "teal", "原声场 u", "[1,0,0]^T", "正前 φ=0°", arrow_deg=0.0)
    draw_cd_node(x_right, y_top_n, "amber", "旋转 R·u", "[0,1,0]^T", "绕Z +90°", arrow_deg=90.0)
    draw_cd_node(x_left, y_bot_n, "indigo", "编码 b(u)", "[1,0,0,1]^T·S", "")
    draw_cd_node(x_right, y_bot_n, "green", "编码 b(R·u)", "[1,1,0,0]^T·S", "=D(R)·b(u)")

    mid_cd_x = rx + rw / 2.0
    c.line(x_left + node_w + 4, y_top_n + node_h / 2.0, x_right - 5, y_top_n + node_h / 2.0, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")
    c.text(mid_cd_x, y_top_n + node_h / 2.0 - 14, "旋转 R", size=9.4, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    c.line(x_left + node_w + 4, y_bot_n + node_h / 2.0, x_right - 5, y_bot_n + node_h / 2.0, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")
    c.text(mid_cd_x, y_bot_n + node_h / 2.0 - 14, "左乘 D(R)", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    c.line(x_left + node_w / 2.0, y_top_n + node_h + 3, x_left + node_w / 2.0, y_bot_n - 4, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.9, arrow_end="indigo")
    c.text(x_left + node_w / 2.0 + 10, (y_top_n + node_h + y_bot_n) / 2.0, "编码", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start")

    c.line(x_right + node_w / 2.0, y_top_n + node_h + 3, x_right + node_w / 2.0, y_bot_n - 4, stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.9, arrow_end="indigo")
    c.text(x_right + node_w / 2.0 - 10, (y_top_n + node_h + y_bot_n) / 2.0, "编码", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")

    mid_cd_y = (y_top_n + node_h + y_bot_n) / 2.0
    c.rect(mid_cd_x - 80, mid_cd_y - 21, 160, 42, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.5, rx=6)
    c.text(mid_cd_x, mid_cd_y - 6, "严格可交换", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(mid_cd_x, mid_cd_y + 10, "≤4.5e−16", size=9.4, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Bottom: 4x4 Block-Diagonal Wigner-D Matrix
    bm_y = ry + cd_h + 12.0
    bm_h = rh - cd_h - 14.0
    c.rect(rx, bm_y, rw, bm_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=6)
    c.text(rx + 12, bm_y + 18, "4×4 块对角矩阵 D(R)∈SO(4)", size=10.0, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.line(rx + 12, bm_y + 30, rx + rw - 12, bm_y + 30, stroke=PALETTE["line"], stroke_width=0.9)

    m_x0 = rx + 36.0
    m_y0 = bm_y + 52.0
    cs = 32.0
    cg = 4.0
    ch_names = ["W", "Y", "Z", "X"]
    for idx_c, cn in enumerate(ch_names):
        c.text(m_x0 + idx_c * (cs + cg) + cs / 2.0, m_y0 - 11, cn, size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)
        c.text(m_x0 - 11, m_y0 + idx_c * (cs + cg) + cs / 2.0, cn, size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="end", mono=True)

    c.rect(m_x0, m_y0, cs, cs, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6, rx=4)
    c.text(m_x0 + cs / 2.0, m_y0 + cs / 2.0, "1", size=11.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)

    c.rect(m_x0 + cs + cg, m_y0, 3 * cs + 2 * cg, cs, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=4, dash="3,2")
    c.text(m_x0 + cs + cg + (3 * cs + 2 * cg) / 2.0, m_y0 + cs / 2.0, "0^T", size=9.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    c.rect(m_x0, m_y0 + cs + cg, cs, 3 * cs + 2 * cg, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=1.0, rx=4, dash="3,2")
    c.text(m_x0 + cs / 2.0, m_y0 + cs + cg + (3 * cs + 2 * cg) / 2.0, "0", size=10.4, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    bx3 = m_x0 + cs + cg
    by3 = m_y0 + cs + cg
    bw3 = 3 * cs + 2 * cg
    c.rect(bx3, by3, bw3, bw3, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.8, rx=5)
    c.text(bx3 + bw3 / 2.0, by3 + bw3 * 0.34, "D^(1)(R)", size=12.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(bx3 + bw3 / 2.0, by3 + bw3 * 0.58, "P R P^T", size=9.4, fill=SEMANTIC["indigo"]["dark"], anchor="middle", mono=True)
    c.text(bx3 + bw3 / 2.0, by3 + bw3 * 0.80, "3×3 正交", size=9.4, fill=PALETTE["ink_2"], anchor="middle")

    ex_x = m_x0 + 4 * cs + 3 * cg + 20.0
    ex_w = (rx + rw) - ex_x - 10.0
    props = [
        ("① 阶内封闭", "W 与偶极解耦，不跨阶", "teal"),
        ("② 正交保范", "det=+1，声强守恒", "indigo"),
        ("③ 相位红线", "±90° 相移声强归零", "red"),
    ]
    ey_p = bm_y + 46.0
    for pt_h, pt_b, pt_c in props:
        ptok = color_token(pt_c)
        c.text(ex_x, ey_p + 8, pt_h, size=9.6, fill=ptok["dark"], weight=700)
        pl = wrap_text(pt_b, ex_w - 4, font_size=9.2)
        hu = c.multiline_text(ex_x, ey_p + 21, pl, size=9.2, line_height=1.34, fill=PALETTE["ink_2"])
        ey_p += hu + 24.0

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# Entrypoint & Automated XML + Bounds + Hygiene Self-Verification
# ---------------------------------------------------------------------------

WAVE4_SPECS: list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]] = [
    ("svg_ch17_masked_diff_balance.svg", build_ch17_masked_diff_balance),
    ("svg_ch18_foa_beamforming.svg", build_ch18_foa_beamforming),
    ("svg_ch19_av_sync_estop.svg", build_ch19_av_sync_estop),
    ("svg_ch20_vocal_tract_vsa.svg", build_ch20_vocal_tract_vsa),
    ("svg_ch20_bci_cortex_sensors.svg", build_ch20_bci_cortex_sensors),
    ("svg_ch20_bearing_bpfo_envelope.svg", build_ch20_bearing_bpfo_envelope),
    ("svg_ch23_ctmc_vrpo.svg", build_ch23_ctmc_vrpo),
    ("svg_ch23_infonce_psd.svg", build_ch23_infonce_psd),
    ("svg_ch23_foa_so3.svg", build_ch23_foa_so3),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in WAVE4_SPECS:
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
            failures.append(f"{filename}: raw LaTeX subscript '_{{' detected")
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

    print(f"\nAll {len(WAVE4_SPECS)} Wave 4 SVG figures generated and passed XML + bounds + hygiene checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
