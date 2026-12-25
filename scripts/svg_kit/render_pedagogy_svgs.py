#!/usr/bin/env python3
"""Render 8 pedagogy-focused visual-intuition vector SVG diagrams into figures/svg/.

Follows the unified warm-paper editorial specification in scripts/svg_kit/layouts.py
(width 1140 px, background #F6F4EE, white cards #FFFFFF, 5 low-saturation semantic
hues, zero external assets, role="img" + <title> + <desc>, strict XML well-formedness,
zero banned terms, zero raw LaTeX braces).

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/render_pedagogy_svgs.py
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


def _arc_path(cx: float, cy: float, r: float, deg_start: float, deg_end: float) -> str:
    """SVG circular arc from deg_start to deg_end (CCW math degrees, y upward)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    x0 = cx + r * math.cos(a0)
    y0 = cy - r * math.sin(a0)
    x1 = cx + r * math.cos(a1)
    y1 = cy - r * math.sin(a1)
    delta = deg_end - deg_start
    large_arc = 1 if abs(delta) > 180.0 else 0
    sweep = 0 if delta >= 0 else 1
    return f"M {_fmt(x0)} {_fmt(y0)} A {_fmt(r)} {_fmt(r)} 0 {large_arc} {sweep} {_fmt(x1)} {_fmt(y1)}"


def _sector_path(cx: float, cy: float, r: float, deg_start: float, deg_end: float) -> str:
    """Filled wedge sector between deg_start and deg_end (CCW math degrees)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    x0 = cx + r * math.cos(a0)
    y0 = cy - r * math.sin(a0)
    x1 = cx + r * math.cos(a1)
    y1 = cy - r * math.sin(a1)
    delta = deg_end - deg_start
    large_arc = 1 if abs(delta) > 180.0 else 0
    sweep = 0 if delta >= 0 else 1
    return f"M {_fmt(cx)} {_fmt(cy)} L {_fmt(x0)} {_fmt(y0)} A {_fmt(r)} {_fmt(r)} 0 {large_arc} {sweep} {_fmt(x1)} {_fmt(y1)} Z"


def _draw_spacious_header(c: SvgCanvas, title: str, subtitle: str, *, pad_x: float = 22.0, top_y: float = 16.0) -> float:
    """Header with >= 4 px vertical gap between title and subtitle across CJK & Latin fonts."""
    c.rect(pad_x, top_y, 5, 42, fill=SEMANTIC["teal"]["fg"], rx=2)
    c.text(pad_x + 14, top_y + 11, title, size=16.2, fill=PALETTE["ink"], weight=700, serif=True, anchor="start")
    c.text(pad_x + 14, top_y + 34, subtitle, size=11.2, fill=PALETTE["ink_3"], weight=400, anchor="start")
    y_next = top_y + 50.0
    c.line(pad_x, y_next, c.width - pad_x, y_next, stroke=PALETTE["line"], stroke_width=1.0)
    return y_next + 14.0


# ---------------------------------------------------------------------------
# 1. figures/svg/svg_ch00_rope_clock.svg
#    1D RoPE 2D clock hand rotation & relative-angle invariance (Ch00 §0.2.5)
# ---------------------------------------------------------------------------

def build_ch00_rope_clock() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "1D RoPE 二维钟表指针旋转与相对夹角不变直觉（Ch00 §0.2.5）"
    subtitle = "将偶数维 d_h 拆为 d_h/2 个二维时钟平面：整体平移 100 帧仅同步拨转整张表盘，相对夹角 φ = φ_0 + (n−m)θ_i 与点积严格不变"
    footer = (
        "相对旋转恒等式：(R_m q)^T (R_n k) = q^T R_(n−m) k（式 0-12）。"
        "锚点 0-2（θ_0=π/2, φ_0=90°, q=[2,0]^T, k=[0,3]^T）：旋转后反向 180°，(2,3) 与 (102,103) 点积恒为 −6（交换为 (3,2) 翻号为 +6）。"
    )

    top_h = 342.0
    bot_h = 152.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    def draw_clock_card(
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        header: str,
        color: str,
        q_deg: float,
        k_deg: float,
        m_val: int,
        n_val: int,
        shift_note: str,
        dot_note: str,
    ) -> None:
        ix, iy, iw, ih = c.card(
            x, y, w, h,
            header=header, color=color, fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
        )
        cx = ix + 140.0
        cy = iy + 126.0
        R = 88.0

        # Outer dial circle & subtle quadrant axes
        c.circle(cx, cy, R, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.4)
        c.circle(cx, cy, R * 0.62, fill="none", stroke=PALETTE["grid"], stroke_width=0.9)
        c.line(cx - R - 10, cy, cx + R + 10, cy, stroke=PALETTE["line"], stroke_width=1.0, dash="3,3")
        c.line(cx, cy - R - 10, cx, cy + R + 10, stroke=PALETTE["line"], stroke_width=1.0, dash="3,3")

        # 12 clock ticks
        for k in range(12):
            ang = math.radians(k * 30.0)
            r0 = R - (8.0 if k % 3 == 0 else 5.0)
            c.line(
                cx + r0 * math.cos(ang),
                cy - r0 * math.sin(ang),
                cx + R * math.cos(ang),
                cy - R * math.sin(ang),
                stroke=PALETTE["muted"],
                stroke_width=1.3 if k % 3 == 0 else 0.9,
            )

        # Highlight relative angle wedge Δφ = (n - m) θ_i = 45°
        wedge_r = 56.0
        c.path(
            _sector_path(cx, cy, wedge_r, q_deg, k_deg),
            fill=SEMANTIC["amber"]["soft"],
            stroke=SEMANTIC["amber"]["fg"],
            stroke_width=1.3,
            opacity=0.88,
            bounds=(cx - wedge_r, cy - wedge_r, cx + wedge_r, cy + wedge_r),
        )
        c.path(
            _arc_path(cx, cy, wedge_r + 6.0, q_deg, k_deg),
            stroke=SEMANTIC["amber"]["fg"],
            stroke_width=1.8,
            arrow_end="amber",
            bounds=(cx - wedge_r - 8, cy - wedge_r - 8, cx + wedge_r + 8, cy + wedge_r + 8),
        )

        # Query hand R_m q (teal) and Key hand R_n k (indigo)
        qa = math.radians(q_deg)
        ka = math.radians(k_deg)
        qx, qy = cx + (R - 14.0) * math.cos(qa), cy - (R - 14.0) * math.sin(qa)
        kx, ky = cx + (R - 8.0) * math.cos(ka), cy - (R - 8.0) * math.sin(ka)
        c.line(cx, cy, qx, qy, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.8, arrow_end="teal")
        c.line(cx, cy, kx, ky, stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.8, arrow_end="indigo")
        c.circle(cx, cy, 4.5, fill=PALETTE["ink"], stroke="#FFFFFF", stroke_width=1.4)

        # Tip labels placed safely outside dial
        q_lx = cx + (R + 22.0) * math.cos(qa)
        q_ly = cy - (R + 20.0) * math.sin(qa)
        k_lx = cx + (R + 24.0) * math.cos(ka)
        k_ly = cy - (R + 22.0) * math.sin(ka)
        c.text(q_lx, q_ly, f"R_{m_val} q", size=10.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
        c.text(k_lx, k_ly, f"R_{n_val} k", size=10.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

        # Mid-angle Δφ label inside/near wedge
        mid_a = math.radians(0.5 * (q_deg + k_deg))
        c.text(
            cx + (wedge_r * 0.62) * math.cos(mid_a),
            cy - (wedge_r * 0.62) * math.sin(mid_a),
            "Δφ",
            size=10.0,
            fill=SEMANTIC["amber"]["dark"],
            weight=700,
            anchor="middle",
            mono=True,
        )

        # Right-side structured readouts inside card
        rx = ix + 272.0
        rw = iw - 276.0
        c.rect(rx, iy + 12, rw, 72, fill=SEMANTIC[color]["tint"], stroke=SEMANTIC[color]["border"], stroke_width=1.1, rx=6)
        c.text(rx + 12, iy + 29, f"绝对帧号：m = {m_val}, n = {n_val}", size=10.2, fill=SEMANTIC[color]["dark"], weight=700)
        c.text(rx + 12, iy + 48, f"相对距离：n − m = +{n_val - m_val}", size=10.0, fill=PALETTE["ink_2"], weight=600, mono=True)
        c.text(rx + 12, iy + 68, shift_note, size=9.4, fill=PALETTE["ink_3"])

        c.rect(rx, iy + 96, rw, 74, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, rx=6)
        c.text(rx + 12, iy + 113, "夹角严格守恒（与 m 无关）", size=10.0, fill=SEMANTIC["amber"]["dark"], weight=700)
        c.text(rx + 12, iy + 134, "φ = φ_0 + (n − m)θ_i", size=10.0, fill=PALETTE["ink_2"], weight=700, mono=True)
        c.text(rx + 12, iy + 155, "同向 φ_0=0 时夹角即 1·θ_i", size=9.4, fill=PALETTE["ink_3"])

        c.rect(rx, iy + 182, rw, 76, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
        c.text(rx + 12, iy + 199, "正交保内积结论", size=10.0, fill=SEMANTIC["green"]["dark"], weight=700)
        c.multiline_text(
            rx + 12,
            iy + 214,
            ["点积 = (R_m q)^T(R_n k) ", "= q^T R_(+1) k（前后恒等）"],
            size=9.2,
            line_height=1.52,
            fill=SEMANTIC["green"]["dark"],
            weight=700,
            mono=True,
        )

        # Bottom summary strip inside card
        c.text(ix + iw / 2.0, iy + ih - 14, "表盘整体刚性旋转，两针夹角扇形面积与余弦投影完全一致", size=9.8, fill=PALETTE["ink_3"], anchor="middle")

    # Left dial: (m=2, n=3) with q at 35 deg, k at 80 deg (Δφ = +45 deg, general θ_i=45°, φ_0=0)
    draw_clock_card(
        pad_x, y_cur, half_w, top_h,
        header="(a) 句首局部窗：(m = 2, n = 3) — 指针位于第一象限",
        color="teal",
        q_deg=35.0,
        k_deg=80.0,
        m_val=2,
        n_val=3,
        shift_note="同向参考 φ_0=0，取 θ_i=45°",
        dot_note="",
    )

    # Right dial: (m=102, n=103) shifted by 100 steps -> 100*45 deg = 4500 deg == 180 deg (mod 360) -> q at 215 deg, k at 260 deg
    draw_clock_card(
        pad_x + half_w + col_gap, y_cur, half_w, top_h,
        header="(b) 平移 100 帧后：(m = 102, n = 103) — 整盘转 180° 进第三象限",
        color="indigo",
        q_deg=215.0,
        k_deg=260.0,
        m_val=102,
        n_val=103,
        shift_note="100×45°≡180° 整盘转入第三象限",
        dot_note="",
    )

    # Center bridge badge between left and right clock cards
    mid_x = pad_x + half_w + col_gap / 2.0
    # Draw subtle bridge label in bottom panel instead of squeezing the 18px gap

    # Bottom panel: 3-tier multi-frequency clocks (fast / mid / slow) + invariant equation
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(c) 多频段钟表组 θ_i = B_rope^(−2i/d_h)：快/中/慢三档指针分工覆盖毫秒音素到分钟对话（50 Hz 语音帧率示例）",
        color="green", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    tier_gap = 14.0
    tier_w = (bw - 2 * tier_gap) / 3.0
    tiers = [
        ("快针（高频 i = 0）", "red", "θ_0 = 1.0 rad/token", "周期 6.28 帧 ≈ 0.13 s", "分辨相邻辅音与 200 ms 语序", 32.0, 88.0),
        ("中针（中频 i = d_h/4）", "amber", "θ_mid = 0.01 rad/token", "周期 628 帧 ≈ 12.6 s", "对齐整句韵律与语调起伏", 50.0, 74.0),
        ("慢针（低频 i = d_h/2−1）", "teal", "θ_min ≈ 10^−4 rad/token", "周期 62,832 帧 ≈ 21 min", "跨多轮对话追踪长程段落", 72.0, 80.0),
    ]
    for idx, (t_head, t_col, t_rate, t_per, t_role, d1, d2) in enumerate(tiers):
        tx = bx + idx * (tier_w + tier_gap)
        tok = color_token(t_col)
        c.rect(tx, by + 2, tier_w, bh - 8, fill=tok["tint"], stroke=tok["border"], stroke_width=1.15, rx=6)
        # Mini clock on left of tier card
        mcx, mcy, mr = tx + 44.0, by + 54.0, 31.0
        c.circle(mcx, mcy, mr, fill=PALETTE["surface"], stroke=tok["border"], stroke_width=1.2)
        c.path(_sector_path(mcx, mcy, mr - 6, d1, d2), fill=tok["soft"], stroke="none")
        for deg, lw_h in [(d1, 2.0), (d2, 2.0)]:
            ra = math.radians(deg)
            c.line(mcx, mcy, mcx + (mr - 5) * math.cos(ra), mcy - (mr - 5) * math.sin(ra), stroke=tok["fg"], stroke_width=lw_h)
        c.circle(mcx, mcy, 3.0, fill=tok["dark"])

        # Text on right of mini clock
        rx_t = tx + 88.0
        c.text(rx_t, by + 22, t_head, size=10.6, fill=tok["dark"], weight=700)
        c.text(rx_t, by + 44, t_rate, size=9.6, fill=PALETTE["ink_2"], weight=600, mono=True)
        c.text(rx_t, by + 65, t_per, size=9.6, fill=PALETTE["ink_2"], weight=600)
        c.text(rx_t, by + 87, t_role, size=9.5, fill=PALETTE["ink_3"])

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 2. figures/svg/svg_ch04_ctc_trellis_rules.svg
#    CTC S=2U+1 legal vs forbidden skip rules + 2-frame "a" exact 4-path sum
# ---------------------------------------------------------------------------

def build_ch04_ctc_trellis_rules() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 16.0
    left_w = 736.0
    right_w = avail_w - left_w - col_gap

    title = "CTC 扩展序列 S = 2U + 1 跳格合法与禁止规则全景（Ch04 §4.1.1）"
    subtitle = "以目标 \"book\" 扩展轨 s = 1..9 为纵轴、时间帧 t = 1..6 为横轴：绿箭展示三类合法转移，红叉标明两类严禁跳格"
    footer = (
        "折叠法则与跳格条件严格一致：不同字母之间（b→o, o→k）可跨空白跳两步；"
        "相同字母之间（o→o）严禁跨空白，必须踩中 s=5 的 ∅ 才不会被合并成 \"bok\"；空白之间（∅→∅）严禁跨字跳两步，否则会吞字。"
    )

    top_h = 496.0
    bot_h = 152.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + top_h + 14.0 + bot_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: 9 x 6 CTC Trellis Grid ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, left_w, top_h,
        header="(a) 目标 \"book\" 扩展格点网（S = 2×4 + 1 = 9 状态 × T = 6 帧）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    states = [
        (1, "∅", True),
        (2, "b", False),
        (3, "∅", True),
        (4, "o", False),
        (5, "∅", True),
        (6, "o", False),
        (7, "∅", True),
        (8, "k", False),
        (9, "∅", True),
    ]
    n_t = 6
    grid_x0 = lx + 132.0
    grid_x1 = lx + lw - 96.0
    grid_y0 = ly + 36.0
    grid_y1 = ly + lh - 102.0
    dx = (grid_x1 - grid_x0) / (n_t - 1)
    dy = (grid_y1 - grid_y0) / (len(states) - 1)

    def node_xy(t_idx: int, s_idx: int) -> tuple[float, float]:
        return (grid_x0 + (t_idx - 1) * dx, grid_y0 + (s_idx - 1) * dy)

    # Background row shading for blank vs character rows
    for s_idx, sym, is_blank in states:
        ny = grid_y0 + (s_idx - 1) * dy
        if not is_blank:
            c.rect(grid_x0 - 24, ny - dy * 0.44, (grid_x1 - grid_x0) + 48, dy * 0.88, fill=SEMANTIC["teal"]["tint"], stroke="none", rx=4)
        # Left y-axis label
        c.text(
            lx + 72, ny,
            f"s={s_idx}: {sym}",
            size=10.2,
            fill=PALETTE["muted"] if is_blank else SEMANTIC["teal"]["dark"],
            weight=600 if is_blank else 700,
            anchor="end",
            mono=True,
        )

    # Top x-axis time frame labels
    for t_idx in range(1, n_t + 1):
        nx = grid_x0 + (t_idx - 1) * dx
        c.line(nx, grid_y0 - 12, nx, grid_y1 + 12, stroke=PALETTE["grid"], stroke_width=1.0)
        c.text(nx, ly + 13, f"t = {t_idx}", size=10.4, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # Highlight ① Start boundary box (t=1, s=1..2)
    sx1, sy1 = node_xy(1, 1)
    _, sy2 = node_xy(1, 2)
    c.rect(sx1 - 20, sy1 - 16, 40, (sy2 - sy1) + 32, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.6, rx=8, dash="4,2", opacity=0.85)
    c.text(sx1 - 26, (sy1 + sy2) / 2.0 - 9, "① 起步", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end")
    c.text(sx1 - 26, (sy1 + sy2) / 2.0 + 9, "s=1,2", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end", mono=True)

    # Highlight ② Terminal convergence box (t=6, s=8..9)
    ex8, ey8 = node_xy(6, 8)
    _, ey9 = node_xy(6, 9)
    c.rect(ex8 - 20, ey8 - 16, 40, (ey9 - ey8) + 32, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.6, rx=8, dash="4,2", opacity=0.85)
    c.text(ex8 + 26, (ey8 + ey9) / 2.0 - 9, "② 终局", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start")
    c.text(ex8 + 26, (ey8 + ey9) / 2.0 + 9, "s=S−1,S", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start", mono=True)

    # Helper to draw shortened directed edge between two grid nodes
    def draw_edge(
        t1: int, s1: int, t2: int, s2: int,
        *,
        color: str,
        width_px: float = 2.4,
        dash: str = "",
        r_pad: float = 14.0,
    ) -> tuple[float, float]:
        x1, y1 = node_xy(t1, s1)
        x2, y2 = node_xy(t2, s2)
        vx, vy = x2 - x1, y2 - y1
        dist = math.hypot(vx, vy)
        ux, uy = vx / dist, vy / dist
        c.line(
            x1 + ux * r_pad, y1 + uy * r_pad,
            x2 - ux * (r_pad + 2.0), y2 - uy * (r_pad + 2.0),
            stroke=SEMANTIC[color]["fg"],
            stroke_width=width_px,
            dash=dash,
            arrow_end=color,
        )
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    # Draw a complete valid green path for "book":
    # (1,2:b) --skip2--> (2,4:o) --step1--> (3,5:∅) --step1--> (4,6:o) --stay--> (5,6:o) --skip2--> (6,8:k)
    m_bo = draw_edge(1, 2, 2, 4, color="green", width_px=2.6)   # different letters b -> o (skip 2)
    m_oe = draw_edge(2, 4, 3, 5, color="green", width_px=2.6)   # step 1 to mandatory blank
    m_eo = draw_edge(3, 5, 4, 6, color="green", width_px=2.6)   # step 1 from blank to second o
    m_st = draw_edge(4, 6, 5, 6, color="green", width_px=2.6)   # stay in place s -> s
    m_ok = draw_edge(5, 6, 6, 8, color="green", width_px=2.6)   # different letters o -> k (skip 2)
    # Also show optional stay on t=1->2 at s=1 (blank) and end step (5,8)->(6,9) lightly? Keep path super clean!

    # Draw two FORBIDDEN red dashed skip-2 edges with bold red X badges:
    # Forbidden A: (2,4:o) -X-> (3,6:o) same letter across blank
    mf_oo = draw_edge(2, 4, 3, 6, color="red", width_px=2.4, dash="5,3")
    # Forbidden B: (4,1:∅) -X-> (5,3:∅) blank across letter to blank
    mf_bb = draw_edge(4, 1, 5, 3, color="red", width_px=2.4, dash="5,3")

    # Draw red X markers at midpoints of forbidden edges
    for mx, my in [mf_oo, mf_bb]:
        c.circle(mx, my, 10.5, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.6)
        c.line(mx - 4.8, my - 4.8, mx + 4.8, my + 4.8, stroke=SEMANTIC["red"]["fg"], stroke_width=2.2)
        c.line(mx - 4.8, my + 4.8, mx + 4.8, my - 4.8, stroke=SEMANTIC["red"]["fg"], stroke_width=2.2)

    # Numbered compact badges directly beside edges (zero overlap with grid nodes!)
    def tag_badge(bx: float, by: float, code: str, col: str) -> None:
        tk = color_token(col)
        c.circle(bx, by, 9.5, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.35)
        c.text(bx, by, code, size=8.8, fill=tk["dark"], weight=700, anchor="middle", mono=True)

    # Mark green allowed edges with compact A/B/C/D badges in open diagonal cells
    tag_badge(m_bo[0] - 18, m_bo[1] + 10, "G1", "green")
    tag_badge(m_oe[0] + 16, m_oe[1] - 10, "G2", "green")
    tag_badge(m_st[0], m_st[1] - 22, "G3", "green")
    tag_badge(m_ok[0] - 18, m_ok[1] + 10, "G4", "green")

    # Mark red forbidden edges with X1/X2 badges right beside their red X circles
    tag_badge(mf_oo[0] - 20, mf_oo[1] + 12, "X1", "red")
    tag_badge(mf_bb[0] + 20, mf_bb[1] - 10, "X2", "red")

    # Draw all 9x6 trellis nodes on top of edges
    active_nodes = {(1, 2), (2, 4), (3, 5), (4, 6), (5, 6), (6, 8)}
    for t_idx in range(1, n_t + 1):
        for s_idx, sym, is_blank in states:
            nx, ny = node_xy(t_idx, s_idx)
            is_act = (t_idx, s_idx) in active_nodes
            if is_act:
                fill = SEMANTIC["green"]["soft"]
                stroke = SEMANTIC["green"]["fg"]
                sw = 2.0
                tc = SEMANTIC["green"]["dark"]
            elif is_blank:
                fill = PALETTE["panel"]
                stroke = PALETTE["line_strong"]
                sw = 1.1
                tc = PALETTE["muted"]
            else:
                fill = PALETTE["surface"]
                stroke = SEMANTIC["teal"]["border"]
                sw = 1.2
                tc = SEMANTIC["teal"]["dark"]
            c.circle(nx, ny, 11.2, fill=fill, stroke=stroke, stroke_width=sw)
            c.text(nx, ny, sym, size=9.8, fill=tc, weight=700 if (is_act or not is_blank) else 600, anchor="middle", mono=True)

    # Clean dedicated legend strip underneath the grid (zero node collision!)
    lg_y = grid_y1 + 22.0
    c.rect(lx, lg_y, lw, 48, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, lg_y + 15, "绿箭允许：G1/G4 不同字母跨空白跳两步 (b→o, o→k)  |  G2 走一步 (s−1→s)  |  G3 留原地 (s→s)", size=9.1, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(lx + 12, lg_y + 34, "红叉严禁：X1 相同字母跨空白跳两步 (o⇏o，必踩 s=5:∅)  |  X2 空白跨字跳空白 (∅⇏∅，会漏字)", size=9.1, fill=SEMANTIC["red"]["dark"], weight=700)

    c.text(
        lx + lw / 2.0, ly + lh - 10,
        "示例合法路径：[b, o, ∅, o, o, k] → 合并相邻重复 [b, o, ∅, o, k] → 删除 ∅ → \"book\"",
        size=9.5, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle",
    )

    # ---------------- Right Panel: 4 Rule Cards ----------------
    rx, ry, rw, rh = c.card(
        pad_x + left_w + col_gap, y_cur, right_w, top_h,
        header="(b) CTC 前向–后向递推四大硬规则（式 4-1）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    rules = [
        (
            "① 起步边界（仅限前两态）",
            "teal",
            ["t = 1 只允许落在 s=1(∅) 或 s=2(y_1)，", "其余 s ≥ 3 的初始前向概率恒为 −∞。"],
            "α_1(1)=ℓ_(1,∅), α_1(2)=ℓ_(1,y_1)",
        ),
        (
            "② 终局汇合（末两态求和）",
            "indigo",
            ["t = T 只需收束在末字符 s=S−1 或尾空白 s=S，", "两条终点支路以 logsumexp 合并。"],
            "ln P_CTC = logsumexp(α_T(S−1), α_T(S))",
        ),
        (
            "③ 三类合法绿箭转移",
            "green",
            ["• 留原地 s → s（单字拖长音或多帧静音）", "• 走一步 s−1 → s（正常推进下一状态）", "• 跳两步 s−2 → s（须 y'_s ≠ ∅ 且 y'_s ≠ y'_(s−2)）"],
            "例：b→o、o→k 均允许跨空白跳两步",
        ),
        (
            "④ 两类禁止红叉跳格",
            "red",
            ["• 禁相同字母跨空白（o ⇏ o）：否则折叠成 \"bok\"", "• 禁空白跨字跳空白（∅ ⇏ ∅）：会直接漏字"],
            "双写字母中间必踩 s=5 的 ∅ 分隔！",
        ),
    ]
    cy_r = ry + 4.0
    card_heights = [98.0, 98.0, 120.0, 102.0]
    for (r_head, r_col, r_lines, r_eq), ch_r in zip(rules, card_heights):
        tk = color_token(r_col)
        c.rect(rx, cy_r, rw, ch_r, fill=tk["tint"], stroke=tk["border"], stroke_width=1.2, rx=6)
        c.rect(rx, cy_r, 4.5, ch_r, fill=tk["fg"], stroke="none", rx=2)
        c.text(rx + 14, cy_r + 17, r_head, size=10.4, fill=tk["dark"], weight=700)
        ly_i = cy_r + 36.0
        for ln in r_lines:
            c.text(rx + 14, ly_i, ln, size=9.4, fill=PALETTE["ink_2"])
            ly_i += 17.0
        c.text(rx + 14, cy_r + ch_r - 14, r_eq, size=9.2, fill=tk["dark"], weight=700, mono=True)
        cy_r += ch_r + 10.0

    # ---------------- Bottom Panel: 2-frame "a" 4-Path Summary ----------------
    bot_y = y_cur + top_h + 14.0
    bx, by, bw, bh = c.card(
        pad_x, bot_y, avail_w, bot_h,
        header="(c) 2 帧目标 \"a\" 四路径精确求和验证（每帧 P(∅) = 0.55, P(a) = 0.45，扩展轨 [∅, a, ∅]）",
        color="green", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    p_gap = 12.0
    sum_w = 272.0
    p_w = (bw - sum_w - 4 * p_gap) / 4.0
    paths = [
        ("路径 1：(∅, ∅)", "折叠 → \"\"（非法）", "0.55 × 0.55 = 0.3025", "不计入 \"a\"", "slate"),
        ("路径 2：(∅, a)", "折叠 → \"a\"（合法）", "0.55 × 0.45 = 0.2475", "汇入 exp(α_2(2))", "green"),
        ("路径 3：(a, a)", "折叠 → \"a\"（合法）", "0.45 × 0.45 = 0.2025", "汇入 exp(α_2(2))", "green"),
        ("路径 4：(a, ∅)", "折叠 → \"a\"（合法）", "0.45 × 0.55 = 0.2475", "汇入 exp(α_2(3))", "green"),
    ]
    for idx, (ph1, ph2, ph3, ph4, pc) in enumerate(paths):
        px = bx + idx * (p_w + p_gap)
        tk = color_token(pc)
        c.rect(px, by + 4, p_w, bh - 10, fill=tk["tint"], stroke=tk["border"], stroke_width=1.2, rx=6)
        c.text(px + p_w / 2.0, by + 21, ph1, size=10.2, fill=tk["dark"], weight=700, anchor="middle", mono=True)
        c.text(px + p_w / 2.0, by + 43, ph2, size=9.6, fill=tk["dark"], weight=600, anchor="middle")
        c.text(px + p_w / 2.0, by + 65, ph3, size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)
        c.text(px + p_w / 2.0, by + 85, ph4, size=9.0, fill=PALETTE["ink_3"], anchor="middle")

    # Right summary total box
    sx = bx + 4 * (p_w + p_gap)
    c.rect(sx, by + 4, sum_w, bh - 10, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.6, rx=6)
    c.text(sx + sum_w / 2.0, by + 24, "3 条合法路径总概率（线性域）", size=10.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(sx + sum_w / 2.0, by + 53, "P_CTC(\"a\") = 0.6975", size=13.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(sx + sum_w / 2.0, by + 81, "exp(α_2(2))=0.4500 + exp(α_2(3))=0.2475", size=8.6, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)

    c.draw_footer(footer, bot_y + bot_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 3. figures/svg/svg_ch05_flow_crossroads.svg
#    Left: 1D OT-CFM crossroads tug-of-war + Sway sampling
#    Right: MegaTTS 3 Dual-CFG 3-point piecewise vector stretch
# ---------------------------------------------------------------------------

def build_ch05_flow_crossroads() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "OT-CFM 一维十字路口拉锯弯道与 Dual-CFG 三点矢量解耦（Ch05 §5.2.3）"
    subtitle = "左栏解析“条件路径笔直但边际轨迹弯曲”及 Sway 加密早期；右栏展示 MegaTTS 3 文本/音色独立外推而不重复叠加文本"
    footer = (
        "核心洞见：早期 τ ≈ 0 处两条相反方向的条件直线相互拉锯，导致净速度偏小、中期急拐成弯道，因此 Sway (s=−1) 把 57.14% 内部节点压入 τ < 0.30；"
        "Dual-CFG 将外推拆为两段首尾相连增量，调高音色权重 w_spk 时绝不重复放大文本。"
    )

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: 1D OT-CFM Crossroads ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) OT-CFM 1D 十字路口拉锯：条件笔直 → 边际急拐弯道",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    px0, py0 = lx + 46.0, ly + 18.0
    pw, ph = lw - 62.0, 276.0
    c.rect(px0, py0, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=4)

    def map_left(tau: float, x_val: float) -> tuple[float, float]:
        sx = px0 + tau * pw
        sy = py0 + ph * (2.5 - x_val) / 5.0
        return (sx, sy)

    # Early high-curvature zone τ ∈ [0, 0.30]
    x_sway_end, _ = map_left(0.30, 0.0)
    c.rect(px0 + 1, py0 + 1, x_sway_end - px0 - 1, ph - 2, fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.45)
    c.line(x_sway_end, py0, x_sway_end, py0 + ph, stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, dash="4,3")
    c.text((px0 + x_sway_end) / 2.0, py0 + 15, "早期拉锯区 τ<0.3", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # Grid lines & ticks
    for xv in [-2, -1, 0, 1, 2]:
        _, gy = map_left(0.0, float(xv))
        c.line(px0, gy, px0 + pw, gy, stroke=PALETTE["line_strong"] if xv == 0 else PALETTE["grid"], stroke_width=1.1 if xv == 0 else 0.9)
        c.text(px0 - 8, gy, f"{xv:+d}" if xv != 0 else "0", size=9.2, fill=PALETTE["ink_3"], anchor="end", mono=True)
    for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gx, _ = map_left(tv, 0.0)
        c.line(gx, py0, gx, py0 + ph, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(gx, py0 + ph + 13, f"{tv:.2f}", size=9.0, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.text(px0 - 30, py0 + ph / 2.0, "x", size=11.0, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    c.text(px0 + pw / 2.0, py0 + ph + 29, "流匹配时间 τ（0 = 纯噪声 → 1 = 目标声学）", size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Exact marginal velocity for 1D 2-mode mixture x1 in {+2, -2}, x0 ~ N(0,1)
    # x_tau = (1 - tau) x0 + tau x1 => x_tau | x1 ~ N(tau * x1, (1 - tau)^2)
    # E[x1 - x0 | x_tau = x] = (E[x1 | x_tau = x] - x) / (1 - tau)
    def marginal_v(tau: float, xv: float) -> float:
        s = max(1.0 - tau, 1e-4)
        lp = -0.5 * ((xv - 2.0 * tau) / s) ** 2
        lm = -0.5 * ((xv + 2.0 * tau) / s) ** 2
        m = max(lp, lm)
        wp = math.exp(lp - m)
        wm = math.exp(lm - m)
        e_x1 = 2.0 * (wp - wm) / (wp + wm)
        return (e_x1 - xv) / s

    # Integrate marginal curve from (tau=0, x=0.2) using RK4
    traj: list[tuple[float, float]] = [(0.0, 0.2)]
    dt = 0.01
    t_cur, x_cur = 0.0, 0.2
    for _ in range(99):
        k1 = marginal_v(t_cur, x_cur)
        k2 = marginal_v(t_cur + 0.5 * dt, x_cur + 0.5 * dt * k1)
        k3 = marginal_v(t_cur + 0.5 * dt, x_cur + 0.5 * dt * k2)
        k4 = marginal_v(t_cur + dt, x_cur + dt * k3)
        x_cur += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t_cur += dt
        traj.append((t_cur, x_cur))
    traj.append((1.0, 2.0))

    # Draw two conditional straight lines from (0, 0.2) to (1, +2) and (1, -2)
    p_start = map_left(0.0, 0.2)
    p_top = map_left(1.0, 2.0)
    p_bot = map_left(1.0, -2.0)
    c.line(p_start[0], p_start[1], p_top[0], p_top[1], stroke=SEMANTIC["teal"]["border"], stroke_width=1.8, dash="6,4")
    c.line(p_start[0], p_start[1], p_bot[0], p_bot[1], stroke=SEMANTIC["amber"]["border"], stroke_width=1.8, dash="6,4")

    # Draw curved marginal ODE trajectory in bold indigo/green
    traj_px = [map_left(t, x) for t, x in traj]
    svg_polyline(c, traj_px, stroke=SEMANTIC["indigo"]["fg"], stroke_width=3.0)

    # Draw tug-of-war opposing velocity arrows near (tau=0.08, x=0.21)
    p_tug = map_left(0.08, 0.20)
    c.line(p_tug[0], p_tug[1], p_tug[0] + 44, p_tug[1] - 32, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")
    c.line(p_tug[0], p_tug[1], p_tug[0] + 44, p_tug[1] + 38, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.0, arrow_end="amber")
    c.circle(p_start[0], p_start[1], 4.5, fill=PALETTE["ink"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(p_top[0], p_top[1], 5.0, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(p_bot[0], p_bot[1], 5.0, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.2)

    # Labels on plot (well separated, zero overlap with tug-of-war arrows or conditional lines)
    c.text(p_start[0] + 6, p_start[1] + 52, "起点 (0, 0.2)", size=9.2, fill=PALETTE["ink"], weight=700)
    c.text(p_top[0] - 8, p_top[1] - 12, "条件直线 → x_1 = +2", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end")
    c.text(p_bot[0] - 8, p_bot[1] + 14, "条件直线 → x_1 = −2", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end")

    # Mid-curve sharp turn label
    p_turn = map_left(0.50, 0.65)
    c.rect(p_turn[0] + 10, p_turn[1] + 8, 178, 40, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.1, rx=5)
    c.text(p_turn[0] + 99, p_turn[1] + 21, "真实边际 ODE 弯道", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(p_turn[0] + 99, p_turn[1] + 37, "早期拉锯慢，中期急拐奔 +2", size=8.8, fill=PALETTE["ink_2"], anchor="middle")

    # Bottom Sway vs Uniform 8-step tick strip inside left card
    sw_y = py0 + ph + 44.0
    c.rect(lx, sw_y, lw, 68, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 10, sw_y + 16, "均匀 8 步网格", size=9.2, fill=PALETTE["ink_3"], weight=600)
    c.text(lx + 10, sw_y + 44, "Sway (s=−1)", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700)
    bx0, bx1 = lx + 114.0, lx + lw - 124.0
    c.line(bx0, sw_y + 16, bx1, sw_y + 16, stroke=PALETTE["line_strong"], stroke_width=1.4)
    c.line(bx0, sw_y + 44, bx1, sw_y + 44, stroke=SEMANTIC["amber"]["fg"], stroke_width=1.6)
    for k in range(9):
        u = k / 8.0
        ux = bx0 + u * (bx1 - bx0)
        c.circle(ux, sw_y + 16, 3.6, fill=PALETTE["muted"], stroke="#FFFFFF", stroke_width=0.9)
        sw_tau = 1.0 - math.cos(0.5 * math.pi * u)
        sx = bx0 + sw_tau * (bx1 - bx0)
        c.circle(sx, sw_y + 44, 4.0, fill=SEMANTIC["amber"]["fg"] if 0 < sw_tau < 0.30 else SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=0.9)
    c.text(bx1 + 10, sw_y + 16, "早期 2/7 (28.6%)", size=8.8, fill=PALETTE["ink_3"])
    c.text(bx1 + 10, sw_y + 44, "早期 4/7 (57.1%)", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700)

    # ---------------- Right Panel: MegaTTS 3 Dual-CFG ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) MegaTTS 3 Dual-CFG：三点矢量折线解耦拉伸（式 5-16）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    gx0, gy0 = rx + 42.0, ry + 18.0
    gw, gh = rw - 54.0, 276.0
    c.rect(gx0, gy0, gw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=4)

    # Axes inside vector space
    c.line(gx0 + 18, gy0 + gh - 24, gx0 + gw - 16, gy0 + gh - 24, stroke=PALETTE["ink_3"], stroke_width=1.3, arrow_end="ink")
    c.line(gx0 + 18, gy0 + gh - 24, gx0 + 18, gy0 + 16, stroke=PALETTE["ink_3"], stroke_width=1.3, arrow_end="ink")
    c.text(gx0 + gw - 16, gy0 + gh - 9, "文本清晰度方向 Δv_txt →", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end")
    c.text(gx0 + 28, gy0 + 18, "↑ 音色 / 口音相似度方向 Δv_spk", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="start")

    # Red overshoot danger zone in upper-right corner (positioned so collinear single-CFG arrow points cleanly to its left edge)
    c.rect(gx0 + gw - 122, gy0 + 8, 114, 60, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=6, dash="4,3")
    c.text(gx0 + gw - 65, gy0 + 28, "单标量高 CFG 过冲区", size=8.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(gx0 + gw - 65, gy0 + 48, "口音过重 / 共振峰削波", size=8.2, fill=SEMANTIC["red"]["dark"], anchor="middle")

    # 3 base velocity points:
    # P0 = v(∅, ∅), P1 = v(c_txt, ∅), P2 = v(c_txt, c_spk)
    p0 = (gx0 + 56.0, gy0 + gh - 54.0)
    p1 = (gx0 + 162.0, gy0 + gh - 70.0)
    p2 = (gx0 + 186.0, gy0 + gh - 142.0)
    # Dual-CFG stretch: stays safely outside red overshoot zone
    w_txt, w_spk = 1.68, 1.65
    p1_s = (p0[0] + w_txt * (p1[0] - p0[0]), p0[1] + w_txt * (p1[1] - p0[1]))
    p_dual = (p1_s[0] + w_spk * (p2[0] - p1[0]), p1_s[1] + w_spk * (p2[1] - p1[1]))

    # Naive single-CFG line: strictly collinear scalar extrapolation p0 + w_single * (p2 - p0)
    # Passes strictly through p2 and terminates cleanly at the left border of the red overshoot box
    w_single = 2.12
    p_single = (p0[0] + w_single * (p2[0] - p0[0]), p0[1] + w_single * (p2[1] - p0[1]))
    c.line(p0[0], p0[1], p_single[0], p_single[1], stroke=SEMANTIC["red"]["border"], stroke_width=1.6, dash="5,4", arrow_end="red")
    c.text(p0[0] + 150, p0[1] - 180, "传统单 CFG 强绑外推", size=8.8, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")

    # Base segments P0 -> P1 (teal dashed) and P1 -> P2 (indigo dashed)
    c.line(p0[0], p0[1], p1[0], p1[1], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.0, arrow_end="teal")
    c.line(p1[0], p1[1], p2[0], p2[1], stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.0, arrow_end="indigo")

    # Stretched Dual-CFG piecewise segments: P0 -> P1_s (bold teal) -> P_dual (bold green)
    c.line(p1[0], p1[1], p1_s[0], p1_s[1], stroke=SEMANTIC["teal"]["fg"], stroke_width=2.8, arrow_end="teal")
    c.line(p1_s[0], p1_s[1], p_dual[0], p_dual[1], stroke=SEMANTIC["green"]["fg"], stroke_width=2.8, arrow_end="green")

    # Nodes
    c.circle(p0[0], p0[1], 5.5, fill=PALETTE["muted"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(p1[0], p1[1], 5.5, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(p2[0], p2[1], 5.5, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(p1_s[0], p1_s[1], 4.5, fill=SEMANTIC["teal"]["dark"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(p_dual[0], p_dual[1], 6.5, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.5)

    # Clear non-overlapping point annotations
    c.text(p0[0] + 6, p0[1] + 16, "v(∅, ∅) 无条件", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="start")
    c.text(p1[0] - 8, p1[1] + 18, "v(c_txt, ∅)", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(p2[0] - 12, p2[1] - 12, "v(c_txt, c_spk)", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end", mono=True)

    c.text(p1_s[0] + 6, p1_s[1] + 18, "× w_txt 拉伸文本", size=9.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text((p1_s[0] + p_dual[0]) / 2.0 + 14, (p1_s[1] + p_dual[1]) / 2.0 + 6, "× w_spk 仅拉音色", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")
    c.text(p_dual[0] - 10, p_dual[1] - 10, "v_tilde (Dual-CFG 落点)", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")

    # Bottom equation & non-duplication box inside right card
    eq_y = gy0 + gh + 14.0
    c.rect(rx, eq_y, rw, 98, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.15, rx=6)
    c.text(rx + 12, eq_y + 20, "三点折线解耦公式（式 5-16）：", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(rx + 12, eq_y + 42, "v_tilde = v(∅,∅) + w_txt[v(c_txt,∅)−v(∅,∅)] + w_spk[v(c_txt,c_spk)−v(c_txt,∅)]", size=8.9, fill=PALETTE["ink"], weight=700, mono=True)
    c.text(rx + 12, eq_y + 64, "• 第 2 段以 v(c_txt, ∅) 为起点减去文本基底 → 绝不重复叠加文本", size=9.2, fill=PALETTE["ink_2"])
    c.text(rx + 12, eq_y + 84, "• 当 w_txt = w_spk = 1 时，中间项恰好相消还原标准 v(c_txt, c_spk)", size=9.2, fill=SEMANTIC["green"]["dark"], weight=600)

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 4. figures/svg/svg_ch08_sisdr_phase_trap.svg
#    Left: SI-SDR orthogonal projection right triangle
#    Right: 250 Hz pure tone shifted 1 ms (90 deg) -> dot product zero -> -inf dB
# ---------------------------------------------------------------------------

def build_ch08_sisdr_phase_trap() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "SI-SDR 正交投影几何与 250 Hz 纯音 1 ms 相移归零陷阱（Ch08 §8.4.2）"
    subtitle = "左栏展示去尺度正交分解对增益 c≠0 严格不变（却对反相 c=−1 失察）；右栏实绘 1 ms = 90° 相移如何把 SI-SDR 砸进 −∞ dB"
    footer = (
        "工程启示：纯音相移 φ 即向量夹角 θ → SI-SDR = 10 log10(cot^2 θ)，极度依赖逐采样点相位对齐；"
        "生成式分轨模型即使听感完全无损，只要出现 1 ms（250 Hz 处 1/4 周期）相移就会得 −∞ dB，必须搭配无参考感知裁判 SAJ 与盲听评测。"
    )

    body_h = 462.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: Orthogonal Projection Right Triangle ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) SI-SDR 正交投影直角三角形（式 8-12）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Drawing box
    bx0, by0, bw, bh = lx, ly + 8.0, lw, 266.0
    c.rect(bx0, by0, bw, bh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    ox, oy = bx0 + 58.0, by0 + 216.0
    # Reference ray along +x
    sx_ref = ox + 210.0
    sx_proj = ox + 286.0
    # Estimated vector s_hat above right
    hx, hy = sx_proj, oy - 132.0
    # Scaled c * s_hat ray continuation
    cx_sc, cy_sc = ox + 362.0, oy - 167.0

    # Shaded right triangle
    tri_d = _polygon_path([(ox, oy), (sx_proj, oy), (hx, hy)])
    c.path(tri_d, fill=SEMANTIC["teal"]["soft"], stroke="none", opacity=0.45, bounds=(ox, hy, sx_proj, oy))

    # Extended target line
    c.line(ox - 16, oy, bx0 + bw - 22, oy, stroke=PALETTE["line_strong"], stroke_width=1.2, dash="4,3")
    # Scaled estimate ray c * s_hat
    c.line(hx, hy, cx_sc, cy_sc, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.8, dash="5,3", arrow_end="indigo")
    c.text(cx_sc - 4, cy_sc - 14, "放大 c·s_hat（夹角 θ 不变）", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=600, anchor="end")

    # Vectors: α* s (teal bold), s (green marker along base), s_hat (indigo bold), e_perp (red bold)
    c.line(ox, oy, sx_proj, oy, stroke=SEMANTIC["teal"]["fg"], stroke_width=3.2, arrow_end="teal")
    c.line(ox, oy + 7, sx_ref, oy + 7, stroke=SEMANTIC["green"]["fg"], stroke_width=2.0, arrow_end="green")
    c.line(ox, oy, hx, hy, stroke=SEMANTIC["indigo"]["fg"], stroke_width=3.0, arrow_end="indigo")
    c.line(sx_proj, oy, hx, hy, stroke=SEMANTIC["red"]["fg"], stroke_width=2.8, arrow_end="red")

    # Right angle square at (sx_proj, oy)
    sq = 15.0
    c.path(
        f"M {_fmt(sx_proj - sq)} {_fmt(oy)} L {_fmt(sx_proj - sq)} {_fmt(oy - sq)} L {_fmt(sx_proj)} {_fmt(oy - sq)}",
        stroke=SEMANTIC["red"]["fg"], stroke_width=1.5,
        bounds=(sx_proj - sq, oy - sq, sx_proj, oy),
    )
    c.text(sx_proj - sq - 8, oy - sq - 6, "90°", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end", mono=True)

    # Angle arc θ at origin
    ang_h = math.degrees(math.atan2(oy - hy, hx - ox))
    c.path(_arc_path(ox, oy, 54.0, 0.0, ang_h), stroke=SEMANTIC["amber"]["fg"], stroke_width=1.8, bounds=(ox, oy - 54, ox + 54, oy))
    c.text(ox + 68, oy - 14, "θ", size=11.0, fill=SEMANTIC["amber"]["dark"], weight=700, mono=True)

    # Origin dot & vector labels
    c.circle(ox, oy, 4.2, fill=PALETTE["ink"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(ox - 10, oy + 14, "O", size=10.0, fill=PALETTE["ink_2"], weight=700, anchor="end", mono=True)
    c.text((ox + hx) / 2.0 - 16, (oy + hy) / 2.0 - 16, "估计波形 s_hat", size=10.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")
    c.text((ox + sx_proj) / 2.0 + 24, oy - 14, "投影信号 α* s", size=10.2, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text((ox + sx_ref) / 2.0, oy + 24, "参考真值 s", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(sx_proj + 12, (oy + hy) / 2.0 - 8, "正交误差", size=10.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(sx_proj + 12, (oy + hy) / 2.0 + 10, "e_⊥ = s_hat − α* s", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start", mono=True)

    # Formula & invariant/polarity callout boxes underneath
    fy = by0 + bh + 12.0
    c.rect(lx, fy, lw, 54, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.15, rx=6)
    c.text(lx + lw / 2.0, fy + 18, "α* = ⟨s_hat, s⟩ / ‖s‖^2     |     SI-SDR = 10 log10(‖α* s‖^2 / ‖e_⊥‖^2)", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(lx + lw / 2.0, fy + 38, "几何等价：SI-SDR = 10 log10(cot^2 θ)，仅取决于夹角 θ", size=9.5, fill=PALETTE["ink_2"], weight=600, anchor="middle")

    # Two side-by-side property cards
    py2 = fy + 64.0
    pw2 = (lw - 12.0) / 2.0
    c.rect(lx, py2, pw2, 68, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.15, rx=6)
    c.text(lx + 12, py2 + 20, "✓ 任意非零增益缩放不变", size=9.8, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(lx + 12, py2 + 40, "放大 3.7×（E08-14）分子分母同消 c^2，", size=9.0, fill=PALETTE["ink_2"])
    c.text(lx + 12, py2 + 56, "SI-SDR 变动精确为 0.0 dB。", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700)

    c.rect(lx + pw2 + 12.0, py2, pw2, 68, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.15, rx=6)
    c.text(lx + pw2 + 24.0, py2 + 20, "⚠ 极性盲区：反相 c = −1 不扣分", size=9.8, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(lx + pw2 + 24.0, py2 + 40, "(−α*)^2 仍得同分，但回混会相互抵消，", size=9.0, fill=PALETTE["ink_2"])
    c.text(lx + pw2 + 24.0, py2 + 56, "工程验收须额外核查 α* > 0。", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700)

    # ---------------- Right Panel: 250 Hz 1 ms Phase Shift Trap ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) 250 Hz 纯音右移 1 ms（1/4 周期 = 90°）正交归零陷阱",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Upper legend bar strictly above waveform box (zero overlap with shift arrow!)
    c.line(rx + 42, ry + 11, rx + 64, ry + 11, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.5)
    c.text(rx + 70, ry + 11, "参考 s(t) = cos(ωt)", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.line(rx + 216, ry + 11, rx + 238, ry + 11, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.4, dash="5,2")
    c.text(rx + 244, ry + 11, "右移 1 ms：s_hat(t) = sin(ωt)", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700)

    # Upper waveform chart: 0 .. 8 ms (2 full periods of 250 Hz, T = 4 ms)
    wx0, wy0, ww, wh = rx + 42.0, ry + 24.0, rw - 54.0, 154.0
    c.rect(wx0, wy0, ww, wh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)

    def map_w(t_ms: float, amp: float) -> tuple[float, float]:
        return (wx0 + (t_ms / 8.0) * ww, wy0 + wh * (0.55 - 0.34 * amp))

    # Zero line & ms ticks
    _, wz_y = map_w(0.0, 0.0)
    c.line(wx0, wz_y, wx0 + ww, wz_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    for t_ms in range(0, 9):
        tx, _ = map_w(float(t_ms), 0.0)
        c.line(tx, wy0, tx, wy0 + wh, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(tx, wy0 + wh + 12, f"{t_ms}", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    c.text(wx0 + ww, wy0 + wh + 25, "时间 t (ms)，周期 T = 4 ms", size=9.0, fill=PALETTE["ink_3"], anchor="end")
    c.text(wx0 - 8, map_w(0, 1.0)[1], "+1", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(wx0 - 8, wz_y, "0", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(wx0 - 8, map_w(0, -1.0)[1], "−1", size=8.8, fill=PALETTE["ink_3"], anchor="end", mono=True)

    # Cos (reference) and Sin (shifted by 1 ms = T/4)
    n_pts = 160
    cos_pts = [map_w(8.0 * i / n_pts, math.cos(2.0 * math.pi * 0.25 * (8.0 * i / n_pts))) for i in range(n_pts + 1)]
    sin_pts = [map_w(8.0 * i / n_pts, math.sin(2.0 * math.pi * 0.25 * (8.0 * i / n_pts))) for i in range(n_pts + 1)]
    svg_polyline(c, cos_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=2.5)
    svg_polyline(c, sin_pts, stroke=SEMANTIC["amber"]["fg"], stroke_width=2.4, dash="6,3")

    # Shift arrow cleanly inside top headroom of waveform box
    p_c4 = map_w(4.0, 1.0)
    p_s5 = map_w(5.0, 1.0)
    c.line(p_c4[0], p_c4[1] - 10, p_s5[0], p_s5[1] - 10, stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, arrow_end="red", arrow_start="red")
    c.text((p_c4[0] + p_s5[0]) / 2.0, wy0 + 11, "Δt = 1 ms (φ = 90°)", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Lower product plot: s(t)*s_hat(t) = 0.5 sin(2ωt) with positive (green) & negative (red) lobes canceling
    py_prod = wy0 + wh + 38.0
    ph_prod = 98.0
    c.rect(wx0, py_prod, ww, ph_prod, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)
    c.text(wx0 + 8, py_prod + 13, "逐点乘积 s(t)·s_hat(t) = 0.5 sin(2ωt)：正负面积精确抵消！", size=9.2, fill=PALETTE["ink_2"], weight=700)

    def map_p(t_ms: float, val: float) -> tuple[float, float]:
        return (wx0 + (t_ms / 8.0) * ww, py_prod + 56.0 - 30.0 * val)

    _, pz_y = map_p(0.0, 0.0)
    c.line(wx0, pz_y, wx0 + ww, pz_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # 8 half-lobes of sin(2ωt) over 0..8 ms (each lobe is 1 ms wide)
    for lobe in range(8):
        t0, t1 = float(lobe), float(lobe + 1)
        is_pos = (lobe % 2 == 0)
        pts_l = [(map_p(t0, 0.0))]
        for k in range(21):
            tk = t0 + k / 20.0
            vk = math.sin(2.0 * math.pi * 0.5 * tk)
            pts_l.append(map_p(tk, vk))
        pts_l.append(map_p(t1, 0.0))
        lcol = "green" if is_pos else "red"
        c.path(_polygon_path(pts_l), fill=SEMANTIC[lcol]["soft"], stroke=SEMANTIC[lcol]["fg"], stroke_width=1.2, opacity=0.9)
        c.text(map_p(t0 + 0.5, 0.48 if is_pos else -0.48)[0], map_p(t0 + 0.5, 0.48 if is_pos else -0.48)[1],
               "+" if is_pos else "−", size=9.5, fill=SEMANTIC[lcol]["dark"], weight=700, anchor="middle")

    # Bottom collapse summary card
    cy_col = py_prod + ph_prod + 14.0
    c.rect(rx, cy_col, rw, 84, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.4, rx=6)
    c.text(rx + rw / 2.0, cy_col + 21, "正交内积归零 → SI-SDR 断崖坍缩", size=10.6, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(rx + rw / 2.0, cy_col + 44, "⟨cos, sin⟩ = 0  ⇒  α* = 0  ⇒  SI-SDR = 10 log10(0 / ‖s_hat‖^2) = −∞ dB", size=9.4, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    c.text(rx + rw / 2.0, cy_col + 67, "人耳几乎听不出 1 ms 整体时移差异 → 生成式分轨切忌单凭 SI-SDR 判决", size=9.3, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="red")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 5. figures/svg/svg_ch09_ctmc_vap_windows.svg
#    Left: 4-state CTMC rate ring (Q matrix, mean holding times)
#    Right: VAP future 2.0 s 4 non-uniform windows, 8-bit 256-state aggregation
# ---------------------------------------------------------------------------

def build_ch09_ctmc_vap_windows() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "全双工四态 CTMC 转移速率环与 VAP 未来 2.0 s 非均匀窗编码（Ch09 §9.4）"
    subtitle = "左栏按式 9-22 生成元矩阵 Q 绘出四态瞬时风险率与平均驻留时长；右栏拆解 VAP 四窗 8-bit 与 256 联合态聚合"
    footer = (
        "建模互补：四态 CTMC 通过矩阵指数 p(t)=p(0)exp(tQ) 给出亚秒级轮次竞争解析律（互静时系统接话 66.7% vs 用户续说 33.3%）；"
        "VAP 用单一 256 态联合 Softmax 预测未来 2.0 s 双人活动，按加权活跃时长划分为 115 保持 / 115 交接 / 26 平局态。"
    )

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: 4-State CTMC Ring ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) 四态 CTMC 节点速率环（生成元 Q，单位 s^−1，式 9-22）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    cx = lx + lw / 2.0
    cy = ly + 178.0
    # 4 node box centers (diamond)
    nw, nh = 136.0, 56.0
    pos = {
        0: (cx, ly + 44.0),          # Top: Mutual Silence (0,0)
        1: (lx + 76.0, cy),          # Left: User Only (1,0)
        2: (lx + lw - 76.0, cy),     # Right: System Only (0,1)
        3: (cx, ly + 312.0),         # Bottom: Overlap (1,1)
    }

    # Draw curved bidirectional transition edges first (underneath nodes)
    def quad_edge(
        p_from: tuple[float, float],
        p_to: tuple[float, float],
        ctrl: tuple[float, float],
        *,
        col: str,
        label: str,
        lbl_pos: tuple[float, float],
        dash: str = "",
    ) -> None:
        tk = color_token(col)
        d = f"M {_fmt(p_from[0])} {_fmt(p_from[1])} Q {_fmt(ctrl[0])} {_fmt(ctrl[1])} {_fmt(p_to[0])} {_fmt(p_to[1])}"
        c.path(d, stroke=tk["fg"], stroke_width=1.9, dash=dash, arrow_end=col)
        # Clean pill behind rate number
        c.rect(lbl_pos[0] - 24, lbl_pos[1] - 10, 48, 20, fill=PALETTE["surface"], stroke=tk["border"], stroke_width=1.0, rx=4)
        c.text(lbl_pos[0], lbl_pos[1], label, size=9.2, fill=tk["dark"], weight=700, anchor="middle", mono=True)

    # Top-Left pair: 0 <-> 1
    quad_edge((cx - 68, ly + 42), (lx + 68, cy - 30), (lx + 84, ly + 62), col="teal", label="1.5", lbl_pos=(lx + 104, ly + 72))
    quad_edge((lx + 114, cy - 28), (cx - 46, ly + 74), (lx + 152, ly + 112), col="slate", label="1.6", lbl_pos=(lx + 168, ly + 118))

    # Top-Right pair: 0 <-> 2
    quad_edge((cx + 68, ly + 42), (lx + lw - 68, cy - 30), (lx + lw - 84, ly + 62), col="indigo", label="3.0", lbl_pos=(lx + lw - 104, ly + 72))
    quad_edge((lx + lw - 114, cy - 28), (cx + 46, ly + 74), (lx + lw - 152, ly + 112), col="slate", label="1.4", lbl_pos=(lx + lw - 168, ly + 118))

    # Bottom-Left pair: 1 <-> 3
    quad_edge((lx + 68, cy + 30), (cx - 68, ly + 314), (lx + 84, ly + 294), col="amber", label="0.4", lbl_pos=(lx + 104, ly + 286))
    quad_edge((cx - 46, ly + 284), (lx + 114, cy + 28), (lx + 152, ly + 244), col="teal", label="2.8", lbl_pos=(lx + 168, ly + 238))

    # Bottom-Right pair: 2 <-> 3
    quad_edge((lx + lw - 68, cy + 30), (cx + 68, ly + 314), (lx + lw - 84, ly + 294), col="amber", label="0.8", lbl_pos=(lx + lw - 104, ly + 286))
    quad_edge((cx + 46, ly + 284), (lx + lw - 114, cy + 28), (lx + lw - 152, ly + 244), col="indigo", label="2.0", lbl_pos=(lx + lw - 168, ly + 238))

    # Center vertical rare edge: 3 -> 0 (0.2)
    c.line(cx, ly + 282, cx, ly + 76, stroke=SEMANTIC["red"]["fg"], stroke_width=1.6, dash="4,3", arrow_end="red")
    c.rect(cx - 56, cy - 12, 112, 24, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.0, rx=5)
    c.text(cx, cy, "双退场 λ_30 = 0.2", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # Draw 4 state nodes on top
    node_meta = [
        (0, "0:(0,0) 互静", "驻留 0.222 s", "slate"),
        (1, "1:(1,0) 仅用户", "驻留 0.500 s", "teal"),
        (2, "2:(0,1) 仅系统", "驻留 0.455 s", "indigo"),
        (3, "3:(1,1) 双重叠", "驻留 0.200 s", "amber"),
    ]
    for nid, ntitle, nsub, ncol in node_meta:
        nx, ny = pos[nid]
        tk = color_token(ncol)
        c.rect(nx - nw / 2.0, ny - nh / 2.0, nw, nh, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.7, rx=8)
        c.text(nx, ny - 10, ntitle, size=10.2, fill=tk["dark"], weight=700, anchor="middle")
        c.text(nx, ny + 11, nsub, size=9.4, fill=PALETTE["ink_2"], weight=600, anchor="middle", mono=True)

    # Bottom competition risk readout inside left card
    c.rect(lx, ly + 356, lw, 60, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(lx + 12, ly + 375, "首次跳转竞争风险 R_ij = Q_ij / (−Q_ii)（式 9-22，E09-17）：", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700)
    c.text(lx + 12, ly + 397, "• 互静离态：系统接话 66.7% vs 用户续说 33.3%   |   • 双重叠：用户打断胜 56.0%", size=9.2, fill=PALETTE["ink_2"], weight=600)

    # ---------------- Right Panel: VAP Future 2.0 s 4 Windows ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) VAP 未来 2.0 s 非均匀 4 窗、8-bit 编码与 256 态聚合（式 9-25）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Top timeline & 4 proportional non-uniform windows: 0.2 / 0.4 / 0.6 / 0.8 s (sum = 2.0 s)
    tx0 = rx + 82.0
    tw = rw - 92.0
    t_top = ry + 18.0

    # Current time t vertical marker
    c.line(tx0, t_top, tx0, t_top + 148, stroke=SEMANTIC["red"]["fg"], stroke_width=2.0, dash="4,2")
    c.text(tx0, t_top - 6, "当前 t", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    win_durs = [0.2, 0.4, 0.6, 0.8]
    win_cols = ["teal", "indigo", "amber", "green"]
    # Example TRP shift state s = 224: user u=[0,0,0,0], system v=[0,1,1,1]
    u_bits = [0, 0, 0, 0]
    v_bits = [0, 1, 1, 1]

    # Row labels on left
    c.text(tx0 - 10, t_top + 22, "时间窗", size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="end")
    c.text(tx0 - 10, t_top + 68, "用户 u_k", size=9.6, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="end")
    c.text(tx0 - 10, t_top + 114, "系统 v_k", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")

    cur_x = tx0
    cum_t = 0.0
    for k, (dur, wcol) in enumerate(zip(win_durs, win_cols)):
        ww_k = (dur / 2.0) * tw
        tk = color_token(wcol)
        # Window duration header bar
        c.rect(cur_x + 1.5, t_top + 6, ww_k - 3.0, 32, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.2, rx=4)
        c.text(cur_x + ww_k / 2.0, t_top + 22, f"{dur:.1f}s" if k == 0 else f"W{k}: {dur:.1f} s", size=9.2, fill=tk["dark"], weight=700, anchor="middle", mono=True)

        # User bit cell
        ub = u_bits[k]
        c.rect(
            cur_x + 1.5, t_top + 50, ww_k - 3.0, 34,
            fill=SEMANTIC["teal"]["soft"] if ub else PALETTE["panel"],
            stroke=SEMANTIC["teal"]["fg"] if ub else PALETTE["line_strong"],
            stroke_width=1.3 if ub else 1.0, rx=4,
        )
        c.text(cur_x + ww_k / 2.0, t_top + 67, f"{ub}", size=10.5, fill=SEMANTIC["teal"]["dark"] if ub else PALETTE["muted"], weight=700, anchor="middle", mono=True)

        # System bit cell
        vb = v_bits[k]
        c.rect(
            cur_x + 1.5, t_top + 96, ww_k - 3.0, 34,
            fill=SEMANTIC["indigo"]["soft"] if vb else PALETTE["panel"],
            stroke=SEMANTIC["indigo"]["fg"] if vb else PALETTE["line_strong"],
            stroke_width=1.5 if vb else 1.0, rx=4,
        )
        c.text(cur_x + ww_k / 2.0, t_top + 113, f"{vb}", size=10.5, fill=SEMANTIC["indigo"]["dark"] if vb else PALETTE["muted"], weight=700, anchor="middle", mono=True)

        cum_t += dur
        cur_x += ww_k
        c.text(cur_x, t_top + 144, f"+{cum_t:.1f}s", size=8.8, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # 8-bit encoding equation card
    ey = t_top + 160.0
    c.rect(rx, ey, rw, 64, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.15, rx=6)
    c.text(rx + 12, ey + 20, "8-bit 单一联合 Softmax（低 4 位用户 u，高 4 位系统 v）：", size=9.6, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(rx + 12, ey + 44, "s = Σ 2^k (u_k + 16 v_k) ∈ {0..255}   |   上图示例：s = 224（系统接话）", size=9.2, fill=PALETTE["ink"], weight=700, mono=True)

    # 256-state proportional stacked bar (115 Hold / 26 Tie / 115 Shift)
    by_bar = ey + 78.0
    c.text(rx, by_bar, "256 联合态按加权活跃时长精确互斥聚合（115 + 26 + 115 = 256）：", size=9.6, fill=PALETTE["ink_2"], weight=700)
    bar_y = by_bar + 16.0
    bar_h = 44.0
    w_hold = rw * (115.0 / 256.0)
    w_tie = rw * (26.0 / 256.0)
    w_shift = rw - w_hold - w_tie

    c.rect(rx, bar_y, w_hold, bar_h, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.4, rx=5)
    c.text(rx + w_hold / 2.0, bar_y + 15, "115 保持态 (Hold)", size=9.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(rx + w_hold / 2.0, bar_y + 32, "usr > sys (44.9%)", size=8.9, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    c.rect(rx + w_hold, bar_y, w_tie, bar_h, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.4, rx=2)
    c.text(rx + w_hold + w_tie / 2.0, bar_y + 15, "26", size=9.8, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(rx + w_hold + w_tie / 2.0, bar_y + 32, "平局", size=8.6, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    c.rect(rx + w_hold + w_tie, bar_y, w_shift, bar_h, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.4, rx=5)
    c.text(rx + w_hold + w_tie + w_shift / 2.0, bar_y + 15, "115 交接态 (Shift)", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(rx + w_hold + w_tie + w_shift / 2.0, bar_y + 32, "sys > usr (44.9%)", size=8.9, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Bottom E09-18 numerical anchor box
    ny_vap = bar_y + bar_h + 16.0
    c.rect(rx, ny_vap, rw, 78, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.15, rx=6)
    c.text(rx + 12, ny_vap + 20, "TRP 交权场景实算锚点（E09-18，总和严格 = 1.0000）：", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(rx + 12, ny_vap + 42, "P_shift = 0.9074   >>   P_hold = 0.0570   |   P_tie = 0.0355", size=9.6, fill=PALETTE["ink"], weight=700, mono=True)
    c.text(rx + 12, ny_vap + 62, "单一联合分布直接捕捉双讲互斥，避开 8 个独立 Sigmoid 的误判。", size=9.1, fill=PALETTE["ink_2"])

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="teal")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 6. figures/svg/svg_ch13_flow_rl_zero_grid.svg
#    Left: Audio Flow-Matching RL 3 routes (ODE vs FlowTTS-GRPO vs DiffusionNFT)
#    Right: ZeRO-0/1/2/3 across 4 GPUs memory block sharding
# ---------------------------------------------------------------------------

def build_ch13_flow_rl_zero_grid() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "音频流匹配 RL 三路线对比与 ZeRO-0/1/2/3 四卡显存切分（Ch13 §13.2.4 & §13.3.4）"
    subtitle = "左栏对比确定性 ODE、FlowTTS-GRPO 反向 SDE 撒噪探索与 DiffusionNFT 前向推拉；右栏展示 16 B/参静态显存逐级切分"
    footer = (
        "选型与显存账：FlowTTS-GRPO 靠反向 SDE 获显式高斯 log π 接入外部 WER/SIM-o；DiffusionNFT 在前向速度场直接正拉负推且兼容 2 步蒸馏。"
        "7B 稠密全参（E13-07，含 3.06 GiB 激活）：1 卡 ZeRO-0 需 107.4 GiB，4 卡 ZeRO-2 降至 38.9 GiB，ZeRO-3 降至 29.1 GiB。"
    )

    body_h = 472.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: 3 Flow RL Routes ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) 音频原生流匹配 RL 三路线几何对比（§13.2.4）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    lane_h = 128.0
    lane_gap = 12.0

    # Lane 1: Deterministic ODE Rail
    y1 = ly + 4.0
    c.rect(lx, y1, lw, lane_h, fill=SEMANTIC["slate"]["tint"], stroke=SEMANTIC["slate"]["border"], stroke_width=1.2, rx=6)
    c.text(lx + 12, y1 + 18, "① 基准：确定性流匹配 ODE 铁轨（无探索宽度）", size=10.2, fill=SEMANTIC["slate"]["dark"], weight=700)
    rx0, rx1, rmid = lx + 48.0, lx + lw - 52.0, y1 + 64.0
    c.line(rx0, rmid, rx1, rmid, stroke=PALETTE["ink_2"], stroke_width=3.0, arrow_end="ink")
    c.circle(rx0, rmid, 5.0, fill=PALETTE["muted"], stroke="#FFFFFF", stroke_width=1.2)
    c.circle(rx1, rmid, 5.0, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(rx0, rmid + 18, "ε (τ=1) 噪声", size=9.0, fill=PALETTE["ink_3"], anchor="middle")
    c.text(rx1, rmid + 18, "x_0 (τ=0) 语音", size=9.0, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.rect(lx + 150, rmid - 26, 212, 22, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=4)
    c.text(lx + 256, rmid - 15, "条件转移为狄拉克尖峰，无法算 log π", size=8.9, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.text(lx + 12, y1 + 108, "局限：给定初值 ε 轨迹唯一，外部不可微 WER / SIM-o 奖励无法反传。", size=9.2, fill=PALETTE["ink_2"])

    # Lane 2: FlowTTS-GRPO Reverse SDE
    y2 = y1 + lane_h + lane_gap
    c.rect(lx, y2, lw, lane_h, fill=SEMANTIC["amber"]["tint"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.2, rx=6)
    c.text(lx + 12, y2 + 18, "② 路线 A：FlowTTS-GRPO 反向 SDE 撒噪探索", size=10.2, fill=SEMANTIC["amber"]["dark"], weight=700)
    rmid2 = y2 + 64.0
    # Gaussian exploration cone polygon
    cone = _polygon_path([(rx0, rmid2), (rx1, rmid2 - 28), (rx1, rmid2 + 28)])
    c.path(cone, fill=SEMANTIC["amber"]["soft"], stroke="none", opacity=0.75)
    # 3 stochastic sampled paths
    for amp_s, col_s in [(-18.0, "green"), (3.0, "amber"), (20.0, "red")]:
        pts_s = []
        for k in range(13):
            u = k / 12.0
            sx = rx0 + u * (rx1 - rx0)
            wiggle = 5.5 * math.sin(k * 1.9 + amp_s) * u * (1.0 - 0.3 * u)
            sy = rmid2 + amp_s * u + wiggle
            pts_s.append((sx, sy))
        svg_polyline(c, pts_s, stroke=SEMANTIC[col_s]["fg"], stroke_width=2.0)
    c.circle(rx0, rmid2, 5.0, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(rx1 - 4, rmid2 - 30, "高奖 r+", size=8.8, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")
    c.text(rx1 - 4, rmid2 + 30, "低奖 r−", size=8.8, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    c.text(lx + 240, y2 + 40, "+ σ_τ d w_bar 注入高斯探索", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(lx + 12, y2 + 108, "特点：每步获闭式高斯 log π，直接用组内相对优势优化任意外部奖励。", size=9.2, fill=PALETTE["ink_2"])

    # Lane 3: DiffusionNFT Forward Velocity Push-Pull
    y3 = y2 + lane_h + lane_gap
    c.rect(lx, y3, lw, lane_h, fill=SEMANTIC["green"]["tint"], stroke=SEMANTIC["green"]["border"], stroke_width=1.2, rx=6)
    c.text(lx + 12, y3 + 18, "③ 路线 B：DiffusionNFT 前向速度正拉负推（无 SDE 噪声）", size=10.2, fill=SEMANTIC["green"]["dark"], weight=700)
    vcx, vcy = lx + 188.0, y3 + 68.0
    # Old velocity vector & push-pull arrows
    c.circle(vcx, vcy, 5.0, fill=PALETTE["muted"], stroke="#FFFFFF", stroke_width=1.2)
    c.text(vcx - 10, vcy + 4, "v_old", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="end", mono=True)
    # Positive pull toward good target u_good
    c.line(vcx, vcy, vcx + 120, vcy - 22, stroke=SEMANTIC["green"]["fg"], stroke_width=2.6, arrow_end="green")
    c.text(vcx + 128, vcy - 22, "v^+ 拉向正样本目标 u_τ (r=1)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="start")
    # Negative push away from bad target
    c.line(vcx, vcy, vcx + 114, vcy + 20, stroke=SEMANTIC["red"]["fg"], stroke_width=2.4, dash="5,3", arrow_end="red")
    c.text(vcx + 128, vcy + 20, "v^− 推离负样本轨迹 (r=0)", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")
    c.text(lx + 12, y3 + 108, "特点：免反向 SDE 高频模糊，保留清晰擦音且天然兼容 2 步蒸馏。", size=9.2, fill=PALETTE["ink_2"])

    # ---------------- Right Panel: ZeRO-0/1/2/3 4-GPU Memory Sharding ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) ZeRO-0/1/2/3 跨 P = 4 卡显存切分（16 B/参，式 13-15）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Legend strip at top of right card
    leg_y = ry + 14.0
    leg_items = [
        ("BF16 权重 2B", "teal", rx + 6.0),
        ("BF16 梯度 2B", "indigo", rx + 132.0),
        ("FP32 优化器 12B (主权+m+v)", "amber", rx + 258.0),
    ]
    for ltxt, lcol, lx_l in leg_items:
        tk = color_token(lcol)
        c.rect(lx_l, leg_y - 6, 12, 12, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.2, rx=2.5)
        c.text(lx_l + 17, leg_y, ltxt, size=9.2, fill=PALETTE["ink_2"], weight=600)

    # 4 stages: ZeRO-0, ZeRO-1, ZeRO-2, ZeRO-3
    stages = [
        ("ZeRO-0", "全量复制", 2.0, 2.0, 12.0, "16 B/参", "107.4 GiB", "slate"),
        ("ZeRO-1", "切分优化器", 2.0, 2.0, 3.0, "4 + 12/P = 7 B", "48.7 GiB", "amber"),
        ("ZeRO-2", "切分优化器+梯度", 2.0, 0.5, 3.0, "2 + 14/P = 5.5 B", "38.9 GiB", "indigo"),
        ("ZeRO-3", "全状态切分", 0.5, 0.5, 3.0, "16/P = 4 B", "29.1 GiB", "green"),
    ]
    row_y0 = ry + 34.0
    row_h = 84.0
    row_gap = 10.0
    gpu_area_x = rx + 96.0
    gpu_w = 56.0
    gpu_gap = 10.0
    max_bar_h = 60.0  # corresponds to 16 B/param

    # GPU column headers
    for g in range(4):
        gx = gpu_area_x + g * (gpu_w + gpu_gap) + gpu_w / 2.0
        c.text(gx, row_y0 - 2, f"GPU {g}", size=8.8, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    info_x = gpu_area_x + 4 * (gpu_w + gpu_gap) + 8.0
    info_w = (rx + rw) - info_x - 4.0

    for idx, (st_name, st_sub, b_w, b_g, b_o, formula_s, mem_s, st_col) in enumerate(stages):
        ry_i = row_y0 + 8.0 + idx * (row_h + row_gap)
        tk = color_token(st_col)
        c.rect(rx, ry_i, rw, row_h, fill=tk["tint"], stroke=tk["border"], stroke_width=1.1, rx=6)
        # Stage title on left
        c.text(rx + 10, ry_i + 30, st_name, size=10.6, fill=tk["dark"], weight=700, mono=True)
        c.text(rx + 10, ry_i + 50, st_sub, size=8.8, fill=PALETTE["ink_3"])

        # 4 GPU vertical stacked bars (bottom aligned)
        base_y = ry_i + row_h - 11.0
        for g in range(4):
            gx = gpu_area_x + g * (gpu_w + gpu_gap)
            # Subtle 16B reference frame
            c.rect(gx, base_y - max_bar_h, gpu_w, max_bar_h, fill=PALETTE["surface"], stroke=PALETTE["grid"], stroke_width=0.9, rx=3)

            h_w = (b_w / 16.0) * max_bar_h
            h_g = (b_g / 16.0) * max_bar_h
            h_o = (b_o / 16.0) * max_bar_h

            # Stack bottom -> top: Weights (teal), Gradients (indigo), Optimizer (amber)
            cur_b = base_y
            c.rect(gx, cur_b - h_w, gpu_w, h_w, fill=SEMANTIC["teal"]["soft"], stroke=SEMANTIC["teal"]["fg"], stroke_width=1.0, rx=1.5)
            cur_b -= h_w
            c.rect(gx, cur_b - h_g, gpu_w, h_g, fill=SEMANTIC["indigo"]["soft"], stroke=SEMANTIC["indigo"]["fg"], stroke_width=1.0, rx=1.5)
            cur_b -= h_g
            c.rect(gx, cur_b - h_o, gpu_w, h_o, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["fg"], stroke_width=1.0, rx=1.5)

        # Right-side formula & 7B memory figure
        c.text(info_x + info_w / 2.0, ry_i + 26, formula_s, size=9.2, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
        c.text(info_x + info_w / 2.0, ry_i + 48, f"7B: {mem_s}", size=10.0, fill=tk["dark"], weight=700, anchor="middle", mono=True)
        c.text(info_x + info_w / 2.0, ry_i + 68, "含 3.06 GiB 激活", size=8.4, fill=PALETTE["ink_3"], anchor="middle")

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 7. figures/svg/svg_ch16_tdcf_dirtypaper.svg
#    Left: min-tDCF 2-gate security flow (CM -> ASV) & C0/C1/C2 minus sign
#    Right: Costa dirty-paper 2D orthogonal projection & RVQ safe noise circle
# ---------------------------------------------------------------------------

def build_ch16_tdcf_dirtypaper() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "min-tDCF 双门串联决策树与 Costa 脏纸潜空间水印几何（Ch16 §16.2.2 & §16.3.3）"
    subtitle = "左栏解析三类访客穿过 CM → ASV 如何导出 C_0 / C_1 / C_2 与 C_1 减号由来；右栏展示消宿主底纹投影与 RVQ 安全噪声圆"
    footer = (
        "安全与水印统一直觉：min-tDCF 中 C_1 的减号来自“CM 误拒真声时顺带帮 ASV 拦下了真人冒充者”，故完美 CM 仍有 ASV floor = 0.3242；"
        "Costa 脏纸水印先沿秘密轴 p 抵消宿主投影再写入 +Δ，只要 RVQ 噪声圆半径 < Δ 即永不跨原点，实现零误码盲检。"
    )

    body_h = 496.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: min-tDCF 2-Gate Flow ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) min-tDCF 两道安检门（CM → ASV）三类访客流向（式 16-4）",
        color="teal", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Column x positions inside left card (widened CM column so "误拒 P_miss^cm / 放行" & EN fit comfortably)
    c1_x, c1_w = lx + 4.0, 108.0
    g1_x, g1_w = lx + 134.0, 142.0
    g2_x, g2_w = lx + 298.0, 114.0
    out_x, out_w = lx + 432.0, lw - 436.0

    # Gate headers
    c.text(c1_x + c1_w / 2.0, ly + 12, "三类访客先验", size=9.4, fill=PALETTE["ink_3"], weight=700, anchor="middle")
    c.text(g1_x + g1_w / 2.0, ly + 12, "① CM 反欺骗门", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")
    c.text(g2_x + g2_w / 2.0, ly + 12, "② 固定 ASV 门", size=9.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")
    c.text(out_x + out_w / 2.0, ly + 12, "业务罚金", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")

    # 3 visitor rows
    rows_v = [
        ("本人 Target", "P_tar = 0.9405", "green", ly + 28.0, "误拒 P_miss^cm / 放行", "误拒 P_miss^asv", "C_miss = 1"),
        ("真人冒充 Non", "P_non = 0.0095", "amber", ly + 102.0, "放行 1−P_miss^cm*", "漏放 P_fa^asv", "C_fa = 10"),
        ("深伪 Spoof", "P_spf = 0.0500", "red", ly + 176.0, "漏放 P_fa^cm", "漏放 P_fa,s^asv", "C_fa,s = 10"),
    ]
    row_bh = 56.0
    # Draw tall gate columns behind row arrows
    c.rect(g1_x, ly + 24, g1_w, 214, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.3, rx=6)
    c.rect(g2_x, ly + 24, g2_w, 214, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.3, rx=6)

    for vname, vprior, vcol, vy, cm_lbl, asv_lbl, cost_lbl in rows_v:
        tk = color_token(vcol)
        yc = vy + row_bh / 2.0
        # Visitor box
        c.rect(c1_x, vy, c1_w, row_bh, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.3, rx=6)
        c.text(c1_x + c1_w / 2.0, vy + 19, vname, size=9.6, fill=tk["dark"], weight=700, anchor="middle")
        c.text(c1_x + c1_w / 2.0, vy + 39, vprior, size=8.6, fill=PALETTE["ink_2"], anchor="middle", mono=True)

        # Arrow visitor -> CM
        c.line(c1_x + c1_w, yc, g1_x - 2, yc, stroke=tk["fg"], stroke_width=1.8, arrow_end=vcol)
        # CM internal label pill
        c.rect(g1_x + 5, vy + 11, g1_w - 10, 34, fill=PALETTE["surface"], stroke=tk["border"], stroke_width=1.0, rx=4)
        c.text(g1_x + g1_w / 2.0, yc, cm_lbl, size=8.2, fill=tk["dark"], weight=700, anchor="middle", mono=True)

        # Arrow CM -> ASV
        c.line(g1_x + g1_w, yc, g2_x - 2, yc, stroke=tk["fg"], stroke_width=1.8, arrow_end=vcol)
        # ASV internal label pill
        c.rect(g2_x + 5, vy + 11, g2_w - 10, 34, fill=PALETTE["surface"], stroke=tk["border"], stroke_width=1.0, rx=4)
        c.text(g2_x + g2_w / 2.0, yc, asv_lbl, size=8.4, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)

        # Arrow ASV -> Cost
        c.line(g2_x + g2_w, yc, out_x - 2, yc, stroke=tk["fg"], stroke_width=1.6, arrow_end=vcol)
        c.rect(out_x, vy + 9, out_w, 38, fill=tk["tint"], stroke=tk["border"], stroke_width=1.1, rx=5)
        c.text(out_x + out_w / 2.0, yc, cost_lbl, size=8.5, fill=tk["dark"], weight=700, anchor="middle", mono=True)

    # Bottom C0 / C1 / C2 anatomy box explaining the minus sign in C1 + denominator note
    cy_c = ly + 250.0
    c.rect(lx, cy_c, lw, 192, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(lx + 12, cy_c + 18, "三系数精确拆解（默认先验下 ASV floor = C_0 / (C_0 + min(C_1,C_2)) = 0.3242）：", size=9.4, fill=SEMANTIC["teal"]["dark"], weight=700)

    c_rows = [
        ("C_0 = 0.0480", "ASV 固有底噪（即便 CM 完美，ASV 仍会误拒本人/漏放真人冒充）", "slate"),
        ("C_1 = 0.8925", "P_tar C_miss(1−P_miss^asv) − P_non C_fa P_fa^asv（含减号！）", "amber"),
        ("C_2 = 0.1000", "P_spoof C_fa,spoof P_fa,spoof^asv（CM 与 ASV 双重漏放深伪的净代价）", "red"),
    ]
    for i, (ck, cd, cc) in enumerate(c_rows):
        ry_c = cy_c + 34.0 + i * 31.0
        tk = color_token(cc)
        c.rect(lx + 10, ry_c, 92, 24, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.1, rx=4)
        c.text(lx + 56, ry_c + 12, ck, size=8.9, fill=tk["dark"], weight=700, anchor="middle", mono=True)
        c.text(lx + 110, ry_c + 12, cd, size=8.8, fill=PALETTE["ink_2"], weight=600)

    # Explicit highlighted note on C1 minus sign
    c.rect(lx + 10, cy_c + 130, lw - 20, 24, fill=SEMANTIC["amber"]["soft"], stroke=SEMANTIC["amber"]["border"], stroke_width=1.0, rx=4)
    c.text(lx + lw / 2.0, cy_c + 142, "* 被 CM 以 P_miss^cm 误拒的真人冒充者直接拦下、省去 C_fa，故 C_1 带减号", size=8.7, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")

    # Compact denominator note
    c.rect(lx + 10, cy_c + 160, lw - 20, 24, fill=SEMANTIC["teal"]["tint"], stroke=SEMANTIC["teal"]["border"], stroke_width=1.0, rx=4)
    c.text(lx + lw / 2.0, cy_c + 172, "分母 = 全放 C_0+C_2 与全拒 C_0+C_1 取小", size=8.8, fill=SEMANTIC["teal"]["dark"], weight=700, anchor="middle")

    # ---------------- Right Panel: Costa Dirty-Paper 2D Projection ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) Costa 脏纸潜空间水印：2D 正交投影与 RVQ 噪声圆（式 16-8）",
        color="indigo", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    px0, py0, pw, ph = rx + 10.0, ry + 12.0, rw - 20.0, 294.0
    c.rect(px0, py0, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)

    # Decision boundary vertical line p^T z = 0
    origin_x = px0 + pw * 0.44
    origin_y = py0 + ph - 34.0

    # Shaded half-planes: left (-1 red tint), right (+1 green tint)
    c.rect(px0 + 1, py0 + 1, origin_x - px0 - 1, ph - 2, fill=SEMANTIC["red"]["tint"], stroke="none", opacity=0.65)
    c.rect(origin_x, py0 + 1, (px0 + pw) - origin_x - 1, ph - 2, fill=SEMANTIC["green"]["tint"], stroke="none", opacity=0.65)

    # Axes: horizontal p (secret projection axis), vertical p^⊥ (host audio quality axis)
    c.line(origin_x, py0 + ph - 14, origin_x, py0 + 16, stroke=PALETTE["ink_2"], stroke_width=1.8, arrow_end="ink")
    c.line(px0 + 16, origin_y, px0 + pw - 14, origin_y, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="ink")

    c.text(origin_x - 10, py0 + 24, "判决边界 p^T z = 0", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="end")
    c.text(origin_x + 10, py0 + 24, "p^⊥ 宿主保真子空间 ↑", size=9.2, fill=PALETTE["ink_2"], weight=700, anchor="start")
    c.text(px0 + pw - 16, origin_y + 18, "秘密密钥投影轴 p →", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="end")
    c.text(px0 + 16, py0 + 48, "检出 b_hat = 0 (−1 区)", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(px0 + pw - 16, py0 + 48, "检出 b_hat = 1 (+1 区)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="end")

    # Coordinates in pixel space:
    # Host z lies on left side (negative host interference p^T z < 0) to show dramatic cancellation!
    z_pt = (origin_x - 94.0, origin_y - 122.0)
    # Target margin +Δ on right side
    delta_px = 122.0
    zwm_pt = (origin_x + delta_px, z_pt[1])
    # RVQ noise radius < Δ (safe circle does not cross origin_x)
    r_rvq = 66.0
    zhat_pt = (zwm_pt[0] - 40.0, zwm_pt[1] + 26.0)

    # Draw RVQ safe noise circle centered at z_wm
    c.circle(zwm_pt[0], zwm_pt[1], r_rvq, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.6)
    # Dashed margin line at x = +Δ (broken cleanly around inner z_hat label & bottom caption so zero line-text crossing)
    c.line(zwm_pt[0], zwm_pt[1] + 6, zwm_pt[0], zwm_pt[1] + 24, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2, dash="4,3")
    c.line(zwm_pt[0], zwm_pt[1] + 50, zwm_pt[0], zwm_pt[1] + r_rvq + 2, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2, dash="4,3")
    c.line(zwm_pt[0], zwm_pt[1] + 104, zwm_pt[0], origin_y, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.2, dash="4,3")
    c.text(zwm_pt[0], origin_y + 16, "+Δ", size=10.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle", mono=True)
    c.line(z_pt[0], z_pt[1] + 6, z_pt[0], origin_y, stroke=PALETTE["muted"], stroke_width=1.0, dash="3,3")
    c.text(z_pt[0], origin_y + 16, "p^T z", size=9.6, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    # Step 1 & Step 2 horizontal shift vector: subtract p^T z, then add +Δ (pure horizontal = zero p^⊥ distortion!)
    c.line(z_pt[0] + 6, z_pt[1], origin_x - 4, z_pt[1], stroke=SEMANTIC["amber"]["fg"], stroke_width=2.5, arrow_end="amber")
    c.line(origin_x + 4, z_pt[1], zwm_pt[0] - 7, zwm_pt[1], stroke=SEMANTIC["indigo"]["fg"], stroke_width=2.8, arrow_end="indigo")
    c.text((z_pt[0] + origin_x) / 2.0, z_pt[1] - 16, "① 先减底纹 −p^T z", size=9.0, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="middle")
    # Place step-2 label in open upper-left space outside the green circle (>= 18 px from arc) with vertical leader to purple arrow
    step2_lx, step2_ly = origin_x + 43.2, zwm_pt[1] - 76.0
    c.line(origin_x + 37.2, step2_ly + 10, origin_x + 37.2, z_pt[1] - 7, stroke=SEMANTIC["indigo"]["border"], stroke_width=1.0, dash="2,2")
    c.text(step2_lx, step2_ly, "② 再写入 +Δ", size=9.2, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    # RVQ noise perturbation arrow inside safe circle
    c.line(zwm_pt[0], zwm_pt[1], zhat_pt[0] + 4, zhat_pt[1] - 2.5, stroke=SEMANTIC["red"]["fg"], stroke_width=1.8, arrow_end="red")
    c.text(zwm_pt[0], zwm_pt[1] + 78, "RVQ 噪声圆 r < Δ", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(zwm_pt[0], zwm_pt[1] + 95, "安全不跨原点边界！", size=8.9, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")

    # Points z, z_wm, z_hat (labels kept well clear of green circle arc and dashed guides in both ZH & EN)
    c.circle(z_pt[0], z_pt[1], 5.5, fill=PALETTE["muted"], stroke="#FFFFFF", stroke_width=1.4)
    c.text(z_pt[0] - 8, z_pt[1] + 18, "宿主 z", size=9.6, fill=PALETTE["ink_2"], weight=700, anchor="end")

    c.circle(zwm_pt[0], zwm_pt[1], 6.0, fill=SEMANTIC["indigo"]["fg"], stroke="#FFFFFF", stroke_width=1.5)
    c.text(zwm_pt[0], zwm_pt[1] - 24, "含水印 z_wm", size=9.0, fill=SEMANTIC["indigo"]["dark"], weight=700, anchor="middle")

    c.circle(zhat_pt[0], zhat_pt[1], 5.0, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.3)
    c.text(zhat_pt[0] + 9, zhat_pt[1] + 11, "接收 z_hat", size=9.0, fill=SEMANTIC["red"]["dark"], weight=700, anchor="start")

    # Bottom equation & numerical verification card
    ey_d = py0 + ph + 16.0
    c.rect(rx, ey_d, rw, 118, fill=SEMANTIC["indigo"]["tint"], stroke=SEMANTIC["indigo"]["border"], stroke_width=1.15, rx=6)
    c.text(rx + 12, ey_d + 22, "Costa 脏纸正交写入与盲检（式 16-8）：", size=9.8, fill=SEMANTIC["indigo"]["dark"], weight=700)
    c.text(rx + 12, ey_d + 48, "z_wm = z + P^T(Δ b_tilde − P z)   ⇒   P z_hat = Δ b_tilde + P η_rvq", size=9.2, fill=PALETTE["ink"], weight=700, mono=True)
    c.text(rx + 12, ey_d + 74, "• 沿 p 轴精确清零宿主干扰，p^⊥ 音质维度零改动", size=9.2, fill=PALETTE["ink_2"])
    c.text(rx + 12, ey_d + 98, "• 验算：Δ=+0.50，经 RVQ 噪声 −0.099 后得 +0.401 > 0（零误码）", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700)

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="indigo")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# 8. figures/svg/svg_ch17_vrpo_jensen_antithetic.svg
#    Left: DPO convex bowl Jensen inflation (0 +- 2 -> 0.6931 vs 1.1269)
#    Right: 8-forward-budget 3 strategies (1x8 vs 8x1 vs 4 antithetic pairs)
# ---------------------------------------------------------------------------

def build_ch17_vrpo_jensen_antithetic() -> tuple[str, SvgCanvas]:
    width = 1140.0
    pad_x = 22.0
    avail_w = width - 2 * pad_x
    col_gap = 18.0
    half_w = (avail_w - col_gap) / 2.0

    title = "VRPO 凸碗琴生膨胀几何与 8 次前向预算三策略方差坍缩（Ch17 §17.3.3）"
    subtitle = "左栏以 Δ = 0 ± 2 为例展示严格凸损失为何平白膨胀 62.6%；右栏对比固定 8 次预算下三种采样的方差与偏差"
    footer = (
        "零额外算力消偏机制：DPO 损失 f(z)=−ln σ(z) 严格下凸，期望偏差正比于 (1/8) β^2 Var(Δ_hat)；"
        "在相同 8 次前向预算下，VRPO 先将分配从 1×8 改为 8×1（降噪 3.60×），再配对 4 组互补跷跷板（ρ = −0.4769），累计降噪 5.94×、消偏 6.4×。"
    )

    body_h = 468.0
    footer_lines = wrap_text(footer, avail_w - 30, font_size=10.8)
    footer_h = max(38.0, len(footer_lines) * 16.5 + 16.0)
    total_h = 84.0 + body_h + 14.0 + footer_h + 18.0

    c = SvgCanvas(width, total_h, title=title, desc=subtitle)
    y_cur = _draw_spacious_header(c, title, subtitle, pad_x=pad_x)

    # ---------------- Left Panel: DPO Convex Bowl Jensen Inflation ----------------
    lx, ly, lw, lh = c.card(
        pad_x, y_cur, half_w, body_h,
        header="(a) DPO 严格凸碗琴生膨胀几何：f(z) = −ln σ(z)（式 17-18）",
        color="red", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    px0, py0, pw, ph = lx + 46.0, ly + 18.0, lw - 62.0, 278.0
    c.rect(px0, py0, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5)

    def map_j(zv: float, fv: float) -> tuple[float, float]:
        # z in [-3.0, 3.0], f in [0.0, 3.2]
        sx = px0 + ((zv + 3.0) / 6.0) * pw
        sy = py0 + ph - (fv / 3.2) * ph
        return (sx, sy)

    # Grid & axes
    for zv in [-2, -1, 0, 1, 2]:
        gx, _ = map_j(float(zv), 0.0)
        c.line(gx, py0, gx, py0 + ph, stroke=PALETTE["line_strong"] if zv == 0 else PALETTE["grid"], stroke_width=1.2 if zv == 0 else 0.9)
        c.text(gx, py0 + ph + 13, f"{zv:+d}" if zv != 0 else "0", size=9.2, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    for fv in [0.0, 1.0, 2.0, 3.0]:
        _, gy = map_j(0.0, fv)
        c.line(px0, gy, px0 + pw, gy, stroke=PALETTE["grid"], stroke_width=0.9)
        c.text(px0 - 8, gy, f"{fv:.1f}", size=9.0, fill=PALETTE["ink_3"], anchor="end", mono=True)
    c.text(px0 + pw / 2.0, py0 + ph + 29, "偏好优势估计 z = β Δ_hat（真值 E[z] = 0）", size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="middle")
    c.text(px0 - 30, py0 + ph / 2.0, "f(z)", size=10.2, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # Exact convex curve f(z) = ln(1 + exp(-z))
    curve_pts = []
    for k in range(121):
        zk = -3.0 + 6.0 * k / 120.0
        fk = math.log1p(math.exp(-zk))
        if fk <= 3.18:
            curve_pts.append(map_j(zk, fk))
    svg_polyline(c, curve_pts, stroke=SEMANTIC["teal"]["fg"], stroke_width=3.0)

    # Endpoints A(-2, 2.1269) and B(+2, 0.1269)
    f_m2 = math.log1p(math.exp(2.0))   # 2.126928
    f_p2 = math.log1p(math.exp(-2.0))  # 0.126928
    f_0 = math.log(2.0)                # 0.693147
    f_mid = 0.5 * (f_m2 + f_p2)        # 1.126928

    pa = map_j(-2.0, f_m2)
    pb = map_j(2.0, f_p2)
    p_true = map_j(0.0, f_0)
    p_chord = map_j(0.0, f_mid)

    # Dashed drop lines for -2 and +2
    c.line(pa[0], pa[1], pa[0], py0 + ph, stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, dash="3,3")
    c.line(pb[0], pb[1], pb[0], py0 + ph, stroke=SEMANTIC["amber"]["border"], stroke_width=1.1, dash="3,3")

    # Chord A -- B (red dashed)
    c.line(pa[0], pa[1], pb[0], pb[1], stroke=SEMANTIC["red"]["fg"], stroke_width=2.4, dash="6,3")

    # Vertical Jensen gap double arrow at z = 0
    c.line(p_true[0], p_true[1] - 4, p_chord[0], p_chord[1] + 4, stroke=SEMANTIC["red"]["fg"], stroke_width=2.6, arrow_end="red", arrow_start="red")

    # Key dots
    c.circle(pa[0], pa[1], 5.5, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(pb[0], pb[1], 5.5, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(p_true[0], p_true[1], 5.8, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.4)
    c.circle(p_chord[0], p_chord[1], 5.8, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=1.4)

    # Clean non-overlapping labels (>= 20 px clearance from red dashed chord line)
    c.text(pa[0] + 10, pa[1] - 12, "z=−2 (50%): 2.1269", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="start", mono=True)
    c.text(px0 + pw - 6, pb[1] - 48, "z=+2 (50%): 0.1269", size=9.2, fill=SEMANTIC["amber"]["dark"], weight=700, anchor="end", mono=True)

    # Jensen callout pill on right of z=0 (shifted slightly upward for generous vertical gap above z=+2 label)
    c.rect(p_chord[0] + 18, p_chord[1] - 36, 186, 52, fill=SEMANTIC["red"]["soft"], stroke=SEMANTIC["red"]["fg"], stroke_width=1.2, rx=6)
    c.text(p_chord[0] + 111, p_chord[1] - 19, "弦中点 E[f(z)] = 1.1269", size=9.4, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle", mono=True)
    c.text(p_chord[0] + 111, p_chord[1] + 2, "琴生膨胀 +0.4338 (+62.6%)", size=9.2, fill=SEMANTIC["red"]["dark"], weight=700, anchor="middle")
    c.line(p_chord[0] + 6, p_chord[1], p_chord[0] + 17, p_chord[1], stroke=SEMANTIC["red"]["fg"], stroke_width=1.3)

    # True value callout on left of z=0
    c.rect(p_true[0] - 166, p_true[1] + 4, 150, 38, fill=SEMANTIC["green"]["soft"], stroke=SEMANTIC["green"]["fg"], stroke_width=1.2, rx=5)
    c.text(p_true[0] - 91, p_true[1] + 17, "曲线真值 f(0)", size=9.0, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle")
    c.text(p_true[0] - 91, p_true[1] + 32, "= ln 2 ≈ 0.6931", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle", mono=True)

    # Bottom takeaway inside left card
    by_j = py0 + ph + 44.0
    c.rect(lx, by_j, lw, 72, fill=SEMANTIC["red"]["tint"], stroke=SEMANTIC["red"]["border"], stroke_width=1.15, rx=6)
    c.text(lx + 12, by_j + 20, "二阶泰勒偏差公式：E[f(β Δ_hat)] − f(β Δ) ≈ (1/8) β^2 Var(Δ_hat)", size=9.3, fill=SEMANTIC["red"]["dark"], weight=700, mono=True)
    c.text(lx + 12, by_j + 44, "结论：即便 ELBO 估计本身无偏，高方差也会通过凸碗制造系统性正向失真；", size=9.2, fill=PALETTE["ink_2"])
    c.text(lx + 12, by_j + 61, "把 Var(Δ_hat) 压低，就能在不增加前向次数的前提下同步消偏。", size=9.2, fill=SEMANTIC["green"]["dark"], weight=700)

    # ---------------- Right Panel: 8-Forward-Budget 3 Strategies ----------------
    rx, ry, rw, rh = c.card(
        pad_x + half_w + col_gap, y_cur, half_w, body_h,
        header="(b) 固定 N_mc = 8 次前向预算三策略对比（E17-13，式 17-23）",
        color="green", fill=PALETTE["surface"], header_h=30.0, header_size=11.4,
    )

    # Upper box: Sampling pattern on τ_mask ∈ [ε, 1] for 3 strategies
    pat_y = ry + 8.0
    pat_h = 208.0
    c.rect(rx, pat_y, rw, pat_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=6)
    c.text(rx + 12, pat_y + 18, "掩码时间轴 τ_mask ∈ [ε, 1] 上的 8 次采样落点对比：", size=9.6, fill=PALETTE["ink_2"], weight=700)

    ax_x0 = rx + 132.0
    ax_x1 = rx + rw - 24.0
    ax_w = ax_x1 - ax_x0

    def tx_m(tau: float) -> float:
        return ax_x0 + tau * ax_w

    # Center pivot line at 0.51
    mid_x = tx_m(0.51)
    c.line(mid_x, pat_y + 34, mid_x, pat_y + pat_h - 24, stroke=PALETTE["line_strong"], stroke_width=1.1, dash="3,3")
    c.text(mid_x, pat_y + pat_h - 12, "对称轴 (1+ε)/2", size=8.6, fill=PALETTE["ink_3"], anchor="middle")
    c.text(ax_x0, pat_y + pat_h - 12, "ε_τ (轻掩)", size=8.6, fill=PALETTE["ink_3"], anchor="start")
    c.text(ax_x1, pat_y + pat_h - 12, "1.0 (重掩)", size=8.6, fill=PALETTE["ink_3"], anchor="end")

    # Strategy 1: 1 x 8 (all 8 masks stacked at single random τ = 0.28)
    s1_y = pat_y + 56.0
    c.text(rx + 12, s1_y - 6, "① 1×8 朴素", size=9.6, fill=SEMANTIC["red"]["dark"], weight=700)
    c.text(rx + 12, s1_y + 10, "单时间叠 8 掩码", size=8.5, fill=PALETTE["ink_3"])
    c.line(ax_x0, s1_y, ax_x1, s1_y, stroke=PALETTE["line_strong"], stroke_width=1.4)
    sx_one = tx_m(0.28)
    for k in range(8):
        c.circle(sx_one + (k - 3.5) * 2.2, s1_y - 10 + (k % 2) * 8, 3.8, fill=SEMANTIC["red"]["fg"], stroke="#FFFFFF", stroke_width=0.9)
    c.text(tx_m(0.68), s1_y - 11, "外层时间难度波动完全未平均", size=8.8, fill=SEMANTIC["red"]["dark"], weight=600, anchor="middle")

    # Strategy 2: 8 x 1 independent
    s2_y = pat_y + 108.0
    c.text(rx + 12, s2_y - 6, "② 8×1 独立", size=9.6, fill=SEMANTIC["amber"]["dark"], weight=700)
    c.text(rx + 12, s2_y + 10, "8 独立时间各 1 掩", size=8.5, fill=PALETTE["ink_3"])
    c.line(ax_x0, s2_y, ax_x1, s2_y, stroke=PALETTE["line_strong"], stroke_width=1.4)
    for tv in [0.09, 0.19, 0.34, 0.44, 0.56, 0.67, 0.78, 0.91]:
        c.circle(tx_m(tv), s2_y, 4.4, fill=SEMANTIC["amber"]["fg"], stroke="#FFFFFF", stroke_width=1.0)

    # Strategy 3: 4 Antithetic Seesaw Pairs (τ_k and 1 + ε - τ_k)
    s3_y = pat_y + 162.0
    c.text(rx + 12, s3_y - 6, "③ 4 对互补", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)
    c.text(rx + 12, s3_y + 10, "τ 与 1+ε−τ 配对", size=8.5, fill=SEMANTIC["green"]["dark"], weight=600)
    c.line(ax_x0, s3_y, ax_x1, s3_y, stroke=SEMANTIC["green"]["fg"], stroke_width=1.6)
    pairs = [(0.10, 0.92, 22.0, "teal"), (0.22, 0.80, 16.0, "green"), (0.34, 0.68, 11.0, "indigo"), (0.44, 0.58, 7.0, "teal")]
    for ta, tb, arc_h, pcol in pairs:
        xa, xb = tx_m(ta), tx_m(tb)
        c.path(
            f"M {_fmt(xa)} {_fmt(s3_y)} Q {_fmt(0.5 * (xa + xb))} {_fmt(s3_y - arc_h * 1.9)} {_fmt(xb)} {_fmt(s3_y)}",
            stroke=SEMANTIC[pcol]["fg"], stroke_width=1.4, opacity=0.9,
        )
        c.circle(xa, s3_y, 4.3, fill=SEMANTIC["teal"]["fg"], stroke="#FFFFFF", stroke_width=1.0)
        c.circle(xb, s3_y, 4.3, fill=SEMANTIC["green"]["fg"], stroke="#FFFFFF", stroke_width=1.0)

    # Lower box: Linear proportional horizontal bar chart for Variance & Jensen bias (E17-13)
    bar_box_y = pat_y + pat_h + 14.0
    bar_box_h = 186.0
    c.rect(rx, bar_box_y, rw, bar_box_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6)
    c.text(rx + 12, bar_box_y + 18, "实测 ELBO 方差坍缩与琴生偏差对比（E17-13，8 次前向零增耗）：", size=9.6, fill=SEMANTIC["green"]["dark"], weight=700)

    b_lbl_x = rx + 12.0
    b_x0 = rx + 114.0
    b_max_w = 248.0
    bias_x = b_x0 + b_max_w + 18.0
    max_var = 3.50

    bar_rows = [
        ("1×8 朴素分配", 3.4186, "3.4186 (基线 1.0×)", "偏差 0.02284", "red"),
        ("8×1 独立时间", 0.9498, "0.9498 (降 3.60×)", "偏差 0.00820", "amber"),
        ("4 对互补跷跷板", 0.5753, "0.5753 (降 5.94×)", "偏差 0.00356 (↓6.4×)", "green"),
    ]
    for idx, (blbl, val, vtxt, btxt, bcol) in enumerate(bar_rows):
        ry_b = bar_box_y + 42.0 + idx * 44.0
        tk = color_token(bcol)
        c.text(b_lbl_x, ry_b + 12, blbl, size=9.4, fill=tk["dark"], weight=700)
        c.rect(b_x0, ry_b, b_max_w, 24, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4)
        bw_i = (val / max_var) * b_max_w
        c.rect(b_x0, ry_b, bw_i, 24, fill=tk["soft"], stroke=tk["fg"], stroke_width=1.4, rx=4)
        if bw_i > 120:
            c.text(b_x0 + bw_i - 8, ry_b + 12, vtxt, size=9.0, fill=tk["dark"], weight=700, anchor="end", mono=True)
        else:
            c.text(b_x0 + bw_i + 8, ry_b + 12, vtxt, size=9.0, fill=tk["dark"], weight=700, anchor="start", mono=True)
        c.text(bias_x, ry_b + 12, btxt, size=8.8, fill=tk["dark"], weight=700, mono=True)

    c.text(
        rx + rw / 2.0, bar_box_y + bar_box_h - 14,
        "互补配对实测负相关 ρ = −0.4769 ⇒ 方差再乘 (1 + ρ) = 0.5231，一轻一重自动抵消！",
        size=9.2, fill=SEMANTIC["green"]["dark"], weight=700, anchor="middle",
    )

    c.draw_footer(footer, y_cur + body_h + 14.0, pad_x=pad_x, color="green")
    return c.to_svg(), c


# ---------------------------------------------------------------------------
# Entrypoint & Automated Self-Checks
# ---------------------------------------------------------------------------

PEDAGOGY_SPECS: list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]] = [
    ("svg_ch00_rope_clock.svg", build_ch00_rope_clock),
    ("svg_ch04_ctc_trellis_rules.svg", build_ch04_ctc_trellis_rules),
    ("svg_ch05_flow_crossroads.svg", build_ch05_flow_crossroads),
    ("svg_ch08_sisdr_phase_trap.svg", build_ch08_sisdr_phase_trap),
    ("svg_ch09_ctmc_vap_windows.svg", build_ch09_ctmc_vap_windows),
    ("svg_ch13_flow_rl_zero_grid.svg", build_ch13_flow_rl_zero_grid),
    ("svg_ch16_tdcf_dirtypaper.svg", build_ch16_tdcf_dirtypaper),
    ("svg_ch17_vrpo_jensen_antithetic.svg", build_ch17_vrpo_jensen_antithetic),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for filename, builder in PEDAGOGY_SPECS:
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

        # 3. Zero bare LaTeX brace subscripts & zero banned terms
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

    print(f"\nAll {len(PEDAGOGY_SPECS)} pedagogy SVG figures generated and passed XML + bounds + hygiene checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
