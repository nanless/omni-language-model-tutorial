"""Native bilingual publication SVG renderers for Vol.6 v3 (4 pairs: Ch35-Ch37).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae.svg  (Ch35 Pt.1: G39 bimodal +8/-8 OT-CFM, Euler vs Heun equal-NFE, Sway, Dual-CFG, IntMeanFlow/LSD, sigma-VAE corridor)
  02  svg_v3_v6_02_discrete_diff_vrpo_bd3lm.svg           (Ch35 Pt.2: Case-11 8-word 4-step unmasking, BD3-LM block KV mask, VRPO 5.94x/6.4x & AR RAS entropy loop guard)
  03  svg_v3_v6_03_music_v2a_sam_audio_464d.svg           (Ch36: AdaLN-Zero (1+gamma) + v-pred + REPA, beat drift variance & Scaled-RoPE V2A sync, Meta SAM Audio 464d dual-stem)
  04  svg_v3_v6_04_spatial_mvdr_foa_embodied_estop.svg    (Ch37: Array-before-codec + G40 GCC-PHAT/MVDR, AmbiX FOA SO(3) + <=5 ms comb wall + Semantic Hearing, Case-09 dual anchor)
"""
from __future__ import annotations

import math
from typing import Callable

from .arch_primitives import (
    ACCENT_GREEN,
    ACCENT_RED,
    ArchSvgCanvas,
    T,
    draw_arch_badge,
    draw_arch_legend_bar,
    pick_text,
    role_style,
    wrap_text_lang,
)
from .layouts import PALETTE, SvgCanvas

V6_WIDTH: float = 1140.0


def _draw_panel_card(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    role: str = "encode",
    badge: str = "",
    lang: str = "zh",
    header_h: float = 28.0,
) -> tuple[float, float, float, float]:
    """Draw a warm-paper panel card with tinted header strip; returns inner (ix, iy, iw, ih)."""
    st = role_style(role)
    canvas.rect(x, y, w, h, fill=PALETTE["surface"], stroke=st["stroke"], stroke_width=1.3, rx=7.0)
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, header_h, fill=st["fill"], stroke="none", rx=6.0)
    canvas.line(
        x + 1.0,
        y + header_h + 1.0,
        x + w - 1.0,
        y + header_h + 1.0,
        stroke=st["border_soft"],
        stroke_width=0.95,
    )
    if badge:
        canvas.text(x + 10.0, y + 1.0 + header_h / 2.0, title, size=10.2, fill=st["text"], weight=700, anchor="start")
        draw_arch_badge(
            canvas,
            x + w - 8.0,
            y + 1.0 + header_h / 2.0,
            badge,
            role=role,
            lang=lang,
            font_size=9.5,
            anchor="end",
        )
    else:
        canvas.text(x + w / 2.0, y + 1.0 + header_h / 2.0, title, size=10.2, fill=st["text"], weight=700, anchor="middle")
    return (x + 10.0, y + header_h + 8.0, w - 20.0, h - header_h - 16.0)


def _finalize_canvas(canvas: ArchSvgCanvas, bottom_y: float) -> tuple[str, SvgCanvas]:
    """Snap canvas height cleanly to rendered content bottom with balanced margin."""
    canvas.height = float(math.ceil(bottom_y + 14.0))
    return canvas.to_svg(), canvas


def _polyline_path(pts: list[tuple[float, float]]) -> str:
    cmds = [f"M {pts[0][0]:.2f},{pts[0][1]:.2f}"]
    for px, py in pts[1:]:
        cmds.append(f"L {px:.2f},{py:.2f}")
    return " ".join(cmds)


def _poly_closed(pts: list[tuple[float, float]]) -> str:
    return _polyline_path(pts) + " Z"


# ---------------------------------------------------------------------------
# 01: Acoustic Gen SSOT — G39 OT-CFM, Dual-CFG Distillation & sigma-VAE (Ch35 Pt.1)
# ---------------------------------------------------------------------------

def build_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "声学生成 SSOT：OT-CFM 速度场、Dual-CFG 少步蒸馏与 σ-VAE 稳定走廊（Ch35 上）",
            "Acoustic Gen SSOT: OT-CFM Velocity, Dual-CFG Distillation & sigma-VAE Corridor (Ch35 Pt.1)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏复现 G39 双峰 +8/-8 OT-CFM 轨迹、等 NFE 误差与 Sway 单调域，中栏解析 Dual-CFG 3 次前向与 1-4 NFE 蒸馏，右栏刻画 σ-VAE 双级走廊",
            "Guide: G39 bimodal +8/-8 OT-CFM, equal-NFE Euler vs Heun & Sway domain (left), Dual-CFG 3-fwd & 1-4 NFE distillation (mid), sigma-VAE corridor (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "声学 SSOT 底线：等 NFE 下 Heun 严格优于 Euler，Sway 参数锁 [-1, 1.7519]，Dual-CFG 守 w_{txt}+w_{spk} <= 9，连续 AR 靠 σ-VAE 压 |λ_{cl}| < 1。",
            "Rule: Heun strictly beats Euler at equal NFE, Sway stays in [-1, 1.7519], Dual-CFG caps w_{txt}+w_{spk} <= 9, continuous AR needs sigma-VAE |λ_{cl}| < 1.",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V6_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V6_WIDTH - 2 * pad_x
    w_a = 372.0
    w_b = 348.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 584.0

    # ── PANEL A (Left): G39 1D Bimodal +8/-8 OT-CFM + Equal-NFE + Sway ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. G39 双峰 OT-CFM 与 Sway 单调域", "A. G39 Bimodal OT-CFM & Sway"), lang),
        role="encode",
        badge="G39 Kernel",
        lang=lang,
    )

    # A1: Bimodal +8/-8 trajectory plot
    a1_h = 184.0
    a1x, a1y, a1w, _ = _draw_panel_card(
        canvas,
        ax,
        ay,
        aw,
        a1_h,
        pick_text(T("A1. 1D 双峰 +8/-8 速度场轨迹", "A1. 1D Bimodal +8/-8 Flow Paths"), lang),
        role="input",
        badge="u_{0}(0)=0",
        lang=lang,
        header_h=24.0,
    )
    # Plot box inside A1
    px0, py0 = a1x + 34.0, a1y + 12.0
    pw, ph = a1w - 46.0, 108.0
    py_mid = py0 + ph / 2.0
    canvas.rect(px0, py0, pw, ph, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.0)
    # Horizontal zero line and +/-8 guide lines
    canvas.line(px0, py_mid, px0 + pw, py_mid, stroke="#C6BFB2", stroke_width=0.85, dash="3,2")
    y_plus8 = py0 + 16.0
    y_minus8 = py0 + ph - 16.0
    canvas.line(px0, y_plus8, px0 + pw, y_plus8, stroke="#B7DDD0", stroke_width=0.8, dash="2,2")
    canvas.line(px0, y_minus8, px0 + pw, y_minus8, stroke="#B7DDD0", stroke_width=0.8, dash="2,2")
    # Y-axis labels outside plot box
    canvas.text(px0 - 6.0, y_plus8, "+8", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)
    canvas.text(px0 - 6.0, py_mid, "0", size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)
    canvas.text(px0 - 6.0, y_minus8, "-8", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)
    # X-axis labels below plot box
    canvas.text(px0, py0 + ph + 13.0, "τ=0 (N(0,1))", size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)
    canvas.text(px0 + pw / 2.0, py0 + ph + 13.0, "τ=0.5", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(px0 + pw, py0 + ph + 13.0, "τ=1 (±8)", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)

    # Analytic-style smooth OT-CFM flow trajectories bifurcating toward +8 and -8
    st_enc = role_style("encode")
    st_dec = role_style("decode")
    for x0_val in (1.2, 0.4, -0.5, -1.5):
        pts = []
        sgn = 1.0 if x0_val > 0 else -1.0
        for step_i in range(21):
            t = step_i / 20.0
            # Smooth bifurcation curve matching bimodal OT-CFM shape
            x_val = (1.0 - t) * x0_val + t * (sgn * 8.0) * (1.0 - 0.12 * math.sin(math.pi * t))
            sx = px0 + t * pw
            sy = py_mid - (x_val / 9.8) * (ph / 2.0)
            pts.append((sx, sy))
        canvas.path(_polyline_path(pts), fill="none", stroke=st_enc["stroke"], stroke_width=1.6)
    # Saddle point at x0=0, label placed cleanly below dashed midline inside open wedge
    canvas.circle(px0 + 3.0, py_mid, 3.0, fill=ACCENT_RED, stroke="#FFFFFF", stroke_width=0.8)
    canvas.text(px0 + pw * 0.62, py_mid + 10.0, "u_{0}(0) = 0.0 (saddle)", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    # Coarse 4-step Euler overshoot trace vs smooth Heun
    euler_pts = [
        (px0, py_mid - (0.4 / 9.8) * (ph / 2.0)),
        (px0 + 0.25 * pw, py_mid - (1.05 / 9.8) * (ph / 2.0)),
        (px0 + 0.50 * pw, py_mid - (3.40 / 9.8) * (ph / 2.0)),
        (px0 + 0.75 * pw, py_mid - (6.80 / 9.8) * (ph / 2.0)),
        (px0 + pw, py_mid - (8.95 / 9.8) * (ph / 2.0)),
    ]
    canvas.path(_polyline_path(euler_pts), fill="none", stroke=st_dec["stroke"], stroke_width=1.5, dash="4,2.5")
    canvas.text(px0 + pw * 0.36, py0 + 10.0, pick_text(T("虚线: 粗步 Euler 偏航", "Dash: Coarse Euler"), lang), size=9.5, fill=st_dec["text"], weight=600, anchor="middle")

    # A2: Equal-NFE Euler vs Heun MAE Bar Comparison
    a2_y = ay + a1_h + 10.0
    a2_h = 172.0
    a2x, a2y, a2w, _ = _draw_panel_card(
        canvas,
        ax,
        a2_y,
        aw,
        a2_h,
        pick_text(T("A2. 等 NFE (4/8/16) Euler vs Heun MAE", "A2. Equal-NFE (4/8/16) Euler vs Heun MAE"), lang),
        role="decode",
        badge="Heun Wins",
        lang=lang,
        header_h=24.0,
    )
    # Bars for NFE = 4, 8, 16 (Euler 0.887/0.430/0.207 vs Heun 0.350/0.221/0.081)
    nfe_rows = [
        ("NFE=4", 0.887, 0.350),
        ("NFE=8", 0.430, 0.221),
        ("NFE=16", 0.207, 0.081),
    ]
    lbl_col_w = 50.0
    bar_x0 = a2x + lbl_col_w
    max_bar_w = a2w - lbl_col_w - 86.0
    max_val = 0.92
    for idx, (nfe_lbl, e_val, h_val) in enumerate(nfe_rows):
        ry = a2y + 4.0 + idx * 38.0
        canvas.text(a2x, ry + 14.0, nfe_lbl, size=9.5, fill=PALETTE["ink"], weight=700, anchor="start", mono=True)
        # Euler bar
        ew = max(12.0, (e_val / max_val) * max_bar_w)
        canvas.rect(bar_x0, ry + 1.0, ew, 12.0, fill="#E9A9A4", stroke=ACCENT_RED, stroke_width=0.9, rx=2.5)
        canvas.text(bar_x0 + ew + 6.0, ry + 7.0, f"E: {e_val:.3f}", size=9.5, fill=ACCENT_RED, weight=600, anchor="start", mono=True)
        # Heun bar
        hw = max(12.0, (h_val / max_val) * max_bar_w)
        canvas.rect(bar_x0, ry + 16.0, hw, 12.0, fill="#92CCB1", stroke=ACCENT_GREEN, stroke_width=0.9, rx=2.5)
        canvas.text(bar_x0 + hw + 6.0, ry + 22.0, f"H: {h_val:.3f}", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start", mono=True)
    # Bottom analytic check strip
    canvas.rect(a2x, a2y + 118.0, a2w, 22.0, fill=PALETTE["panel"], stroke=st_dec["border_soft"], stroke_width=0.8, rx=3.5)
    canvas.text(
        a2x + a2w / 2.0,
        a2y + 129.0,
        pick_text(T("解析核验 x'(τ)=2τ 单步: Euler 误差 1.0 vs Heun 0.0", "Check x'(τ)=2τ 1-step: Euler err 1.0 vs Heun 0.0"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        weight=600,
        anchor="middle",
    )

    # A3: Sway Sampling Monotonicity Domain s in [-1, 1.7519]
    a3_y = a2_y + a2_h + 10.0
    a3_h = main_h - (a3_y - y) - 10.0
    a3x, a3y, a3w, _ = _draw_panel_card(
        canvas,
        ax,
        a3_y,
        aw,
        a3_h,
        pick_text(T("A3. Sway Sampling 单调域", "A3. Sway Sampling Monotone Band"), lang),
        role="output",
        badge="s ∈ [-1, 1.7519]",
        lang=lang,
        header_h=24.0,
    )
    canvas.text(
        a3x + a3w / 2.0,
        a3y + 10.0,
        "f(u; s) = u + s(cos(πu/2) - 1 + u)",
        size=9.5,
        fill=PALETTE["ink"],
        weight=700,
        anchor="middle",
        mono=True,
    )
    # 3-zone number line band
    bar_y = a3y + 28.0
    bar_h = 24.0
    w_z1 = a3w * 0.22
    w_z2 = a3w * 0.56
    w_z3 = a3w - w_z1 - w_z2
    st_red = role_style("accent_red")
    st_out = role_style("output")
    canvas.rect(a3x, bar_y, w_z1, bar_h, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=3.0)
    canvas.rect(a3x + w_z1, bar_y, w_z2, bar_h, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.15, rx=3.0)
    canvas.rect(a3x + w_z1 + w_z2, bar_y, w_z3, bar_h, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=3.0)
    canvas.text(a3x + w_z1 / 2.0, bar_y + bar_h / 2.0, "s < -1", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(a3x + w_z1 + w_z2 / 2.0, bar_y + bar_h / 2.0, pick_text(T("单调安全区 f'(u) >= 0", "Monotone Safe f'(u) >= 0"), lang), size=9.5, fill=st_out["text"], weight=700, anchor="middle")
    canvas.text(a3x + w_z1 + w_z2 + w_z3 / 2.0, bar_y + bar_h / 2.0, "s > 1.752", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    # Boundary tick markers & G39 check values below band
    canvas.text(a3x + w_z1, bar_y + bar_h + 13.0, "-1.0", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(a3x + w_z1 + w_z2, bar_y + bar_h + 13.0, "2/(π-2)≈1.7519", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    sway_note = wrap_text_lang(
        T(
            "G39 核验：s=1.75 单调通过；s=-1.2 与 s=1.80 触发时间反折失稳。",
            "G39 check: s=1.75 monotone pass; s=-1.2 & s=1.80 reverse time.",
        ),
        a3w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a3x, bar_y + bar_h + 28.0, sway_note[:2], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL B (Center): Dual-CFG 3-Forward + IntMeanFlow / Kyutai LSD ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. Dual-CFG 3 前向与少步蒸馏", "B. Dual-CFG & Few-Step Distill"), lang),
        role="backbone",
        badge="1-4 NFE",
        lang=lang,
    )

    # B1: Dual-CFG 3-Forward Routing
    b1_h = 264.0
    b1x, b1y, b1w, _ = _draw_panel_card(
        canvas,
        bx,
        by,
        bw,
        b1_h,
        pick_text(T("B1. Dual-CFG 三次前向链路", "B1. Dual-CFG 3-Forward Path"), lang),
        role="backbone",
        badge="3x Fwd / Step",
        lang=lang,
        header_h=24.0,
    )
    # Input pill at top
    in_w = 184.0
    in_x = b1x + (b1w - in_w) / 2.0
    st_in = role_style("input")
    canvas.rect(in_x, b1y + 2.0, in_w, 24.0, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(in_x + in_w / 2.0, b1y + 14.0, pick_text(T("共享状态 (z_{τ}, τ) 广播", "Shared State (z_{τ}, τ)"), lang), size=9.5, fill=st_in["text"], weight=700, anchor="middle")

    # Three parallel forward branches
    f_gap = 8.0
    f_w = (b1w - 2 * f_gap) / 3.0
    f_y = b1y + 44.0
    f_h = 68.0
    branches = [
        ("input", "v(∅, ∅)", T("无条件 v_{0}", "Uncond v_{0}"), T("先验基线", "Prior base")),
        ("encode", "v(c_{txt}, ∅)", T("仅文本 v_{txt}", "Text v_{txt}"), T("纯文本方向", "Text only")),
        ("backbone", "v(c_{txt},c_{spk})", T("联合 v_{ts}", "Joint v_{ts}"), T("文本+音色", "Text + Spk")),
    ]
    for idx, (brl, bmath, blbl, bsub) in enumerate(branches):
        fx = b1x + idx * (f_w + f_gap)
        fcx = fx + f_w / 2.0
        st_b = role_style(brl)
        canvas.line(in_x + in_w / 2.0, b1y + 26.0, fcx, f_y - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.2, arrow_end="arch-data")
        canvas.rect(fx, f_y, f_w, f_h, fill=st_b["fill"], stroke=st_b["stroke"], stroke_width=1.1, rx=5.0)
        canvas.text(fcx, f_y + 15.0, bmath, size=9.5, fill=st_b["text"], weight=700, anchor="middle", mono=True)
        canvas.text(fcx, f_y + 35.0, pick_text(blbl, lang), size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle")
        canvas.text(fcx, f_y + 53.0, pick_text(bsub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        canvas.line(fcx, f_y + f_h, fcx, f_y + f_h + 16.0, stroke=st_b["stroke"], stroke_width=1.2, arrow_end=f"arch-{brl}")

    # Combination formula box
    comb_y = f_y + f_h + 18.0
    comb_h = 48.0
    st_bb = role_style("backbone")
    canvas.rect(b1x, comb_y, b1w, comb_h, fill=st_bb["tint"], stroke=st_bb["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(b1x + b1w / 2.0, comb_y + 15.0, "ṽ = v_{0} + w_{txt}(v_{txt}-v_{0}) + w_{spk}(v_{ts}-v_{txt})", size=9.5, fill=st_bb["text"], weight=700, anchor="middle", mono=True)
    canvas.text(b1x + b1w / 2.0, comb_y + 34.0, pick_text(T("退化极限: w_{txt}=w_{spk}=0 → v_{0}; 均=1 → v_{ts}", "Limits: w_{txt}=w_{spk}=0 -> v_{0}; both=1 -> v_{ts}"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Clipping guardrail box
    clip_y = comb_y + comb_h + 8.0
    canvas.rect(b1x, clip_y, b1w, 42.0, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.05, rx=4.5)
    clip_lines = wrap_text_lang(
        T(
            "单 CFG 甜点 [2,3]，>3.5 共振峰过冲；宽带音效 Dual-CFG 上限 w_{txt}+w_{spk} <= 9。",
            "CFG sweet spot [2,3], >3.5 formant overshoot; wideband Dual-CFG cap w_{txt}+w_{spk} <= 9.",
        ),
        b1w - 14.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b1x + 7.0, clip_y + 6.0, clip_lines, size=9.5, line_height=1.28, fill=ACCENT_RED)

    # B2: Few-Step Distillation (IntMeanFlow & Kyutai LSD)
    b2_y = by + b1_h + 10.0
    b2_h = main_h - (b2_y - y) - 10.0
    b2x, b2y, b2w, _ = _draw_panel_card(
        canvas,
        bx,
        b2_y,
        bw,
        b2_h,
        pick_text(T("B2. IntMeanFlow / Kyutai LSD 少步蒸馏", "B2. IntMeanFlow / Kyutai LSD Distill"), lang),
        role="decode",
        badge="1-4 NFE",
        lang=lang,
        header_h=24.0,
    )
    # Visual chord vs multi-step curved ODE diagram
    ode_y = b2y + 4.0
    ode_h = 84.0
    canvas.rect(b2x, ode_y, b2w, ode_h, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=4.5)
    ox0, oy0 = b2x + 34.0, ode_y + 60.0
    ox1, oy1 = b2x + b2w - 34.0, ode_y + 22.0
    # Curved 16-32 NFE path
    curve_pts = [
        (ox0, oy0),
        (ox0 + (ox1 - ox0) * 0.25, oy0 - 2.0),
        (ox0 + (ox1 - ox0) * 0.50, oy0 - 12.0),
        (ox0 + (ox1 - ox0) * 0.75, oy0 - 30.0),
        (ox1, oy1),
    ]
    canvas.path(_polyline_path(curve_pts), fill="none", stroke=st_dec["stroke"], stroke_width=1.6, dash="4,2.5")
    # Direct 1-4 NFE chord arrow
    canvas.line(ox0 + 4.0, oy0 - 4.0, ox1 - 6.0, oy1 + 4.0, stroke=ACCENT_GREEN, stroke_width=2.1, arrow_end="arch-control")
    canvas.circle(ox0, oy0, 3.2, fill=PALETTE["ink"], stroke="#FFFFFF", stroke_width=0.8)
    canvas.circle(ox1, oy1, 3.2, fill=ACCENT_GREEN, stroke="#FFFFFF", stroke_width=0.8)
    canvas.text(ox0, oy0 + 13.0, "τ_{src}=0", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(ox1, oy1 - 11.0, "τ_{dst}=1", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(b2x + b2w * 0.36, ode_y + 20.0, pick_text(T("1-4 NFE 弦线直达", "1-4 NFE Chord Map"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(b2x + b2w * 0.66, ode_y + 68.0, pick_text(T("16-32 NFE 弯曲 ODE", "16-32 NFE Curved ODE"), lang), size=9.5, fill=st_dec["text"], weight=600, anchor="middle")

    # Two concise cards for IntMeanFlow and Kyutai LSD
    distill_cards = [
        (
            "encode",
            T("IntMeanFlow（区间平均速度）", "IntMeanFlow (Interval Mean Velocity)"),
            T(
                "直接回归区间平均速度 u(z_{τ}, r, t)，把多步积分坍缩至 1-4 NFE，兼顾高保真与低延迟。",
                "Regresses interval mean velocity u(z_{τ}, r, t), collapsing multi-step ODE to 1-4 NFE.",
            ),
        ),
        (
            "output",
            T("Kyutai LSD（CALM / Pocket-TTS）", "Kyutai LSD (CALM / Pocket-TTS)"),
            T(
                "12.5 Hz 连续 Mimi-VAE + 双时间流映射 f_{φ}(·, τ_{src}, τ_{dst}, h_{t})，1 步直达且 CPU 实时。",
                "12.5 Hz continuous Mimi-VAE + dual-time map f_{φ}(·, τ_{src}, τ_{dst}, h_{t}); 1-step CPU real-time.",
            ),
        ),
    ]
    for idx, (drl, dt, dd) in enumerate(distill_cards):
        dy_i = ode_y + ode_h + 10.0 + idx * 72.0
        st_d = role_style(drl)
        canvas.rect(b2x, dy_i, b2w, 64.0, fill=st_d["tint"], stroke=st_d["stroke"], stroke_width=1.05, rx=5.0)
        canvas.text(b2x + 8.0, dy_i + 14.0, pick_text(dt, lang), size=9.6, fill=st_d["text"], weight=700)
        dlines = wrap_text_lang(dd, b2w - 16.0, lang, font_size=9.5)
        canvas.multiline_text(b2x + 8.0, dy_i + 27.0, dlines[:2], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL C (Right): sigma-VAE Dual Corridor & Lyapunov 120-Step Stability ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. σ-VAE 双级走廊与闭环稳定", "C. sigma-VAE Corridor & Stability"), lang),
        role="output",
        badge="VibeVoice 7.5Hz",
        lang=lang,
    )

    # C1: 120-Step Closed-Loop Convergence vs Collapse Chart
    c1_h = 224.0
    c1x, c1y, c1w, _ = _draw_panel_card(
        canvas,
        cx,
        cy,
        cw,
        c1_h,
        pick_text(T("C1. 120 步闭环误差收敛 vs 爆炸", "C1. 120-Step Error: Stable vs Blowup"), lang),
        role="accent_red",
        badge="134x Drop",
        lang=lang,
        header_h=24.0,
    )
    gx0, gy0 = c1x + 38.0, c1y + 10.0
    gw, gh = c1w - 48.0, 126.0
    canvas.rect(gx0, gy0, gw, gh, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.0)
    # Log-scale horizontal guides (0.1, 1.0, 10.0)
    for lbl_y, frac_y in (("10", 0.14), ("1.0", 0.50), ("0.1", 0.86)):
        yy = gy0 + gh * frac_y
        canvas.line(gx0, yy, gx0 + gw, yy, stroke="#DFD9CC", stroke_width=0.8, dash="3,2")
        canvas.text(gx0 - 6.0, yy, lbl_y, size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)
    # X ticks
    canvas.text(gx0, gy0 + gh + 13.0, "0", size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)
    canvas.text(gx0 + gw / 2.0, gy0 + gh + 13.0, pick_text(T("60 步", "60 steps"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
    canvas.text(gx0 + gw, gy0 + gh + 13.0, "120", size=9.5, fill=PALETTE["ink"], weight=700, anchor="end", mono=True)

    # Three curves (log10 y mapped from -1.2 to +1.3 -> gy0+gh..gy0)
    def _map_log_y(val: float) -> float:
        lv = math.log10(max(val, 0.05))
        frac = (1.30 - lv) / (1.30 - (-1.20))
        return gy0 + max(0.04, min(0.96, frac)) * gh

    pts_blowup = []
    pts_under = []
    pts_stable = []
    for k in range(25):
        s = k * 5
        sx = gx0 + (s / 120.0) * gw
        # Analytic closed-loop growth/decay matching Ch17 E17-03 table
        v0 = 0.114 * (1.040 ** s)        # reaches 12.62 at s=120
        v1 = 0.114 * (1.020 ** s)        # reaches ~1.23 at s=120 (10.3x)
        v2 = 0.094 + 0.08 * (0.835 ** (s / 3.0))  # converges to 0.094
        pts_blowup.append((sx, _map_log_y(v0)))
        pts_under.append((sx, _map_log_y(v1)))
        pts_stable.append((sx, _map_log_y(v2)))

    canvas.path(_polyline_path(pts_blowup), fill="none", stroke=ACCENT_RED, stroke_width=2.0)
    canvas.path(_polyline_path(pts_under), fill="none", stroke=st_dec["stroke"], stroke_width=1.6, dash="4,2.5")
    canvas.path(_polyline_path(pts_stable), fill="none", stroke=ACCENT_GREEN, stroke_width=2.1)

    # Clear non-overlapping curve callouts in open whitespace bands
    canvas.text(gx0 + gw * 0.42, gy0 + 15.0, "σ=0.00, λ=1.04 → 12.62", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(gx0 + gw * 0.70, gy0 + 89.0, "σ=0.10, λ=1.02 (10.3x)", size=9.5, fill=st_dec["text"], weight=600, anchor="middle", mono=True)
    canvas.text(gx0 + gw * 0.60, gy0 + 106.0, "σ=0.35, λ=0.835 → 0.094", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)

    # Bottom summary line inside C1
    canvas.text(
        c1x + c1w / 2.0,
        gy0 + gh + 32.0,
        pick_text(T("李雅普诺夫下界: 注入噪声压低闭环谱半径 |λ_{cl}| < 1", "Lyapunov bound: injected noise forces |λ_{cl}| < 1"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        weight=600,
        anchor="middle",
    )

    # C2: Dual-Tier Shannon Corridor & VibeVoice Budget
    c2_y = cy + c1_h + 10.0
    c2_h = main_h - (c2_y - y) - 10.0
    c2x, c2y, c2w, _ = _draw_panel_card(
        canvas,
        cx,
        c2_y,
        cw,
        c2_h,
        pick_text(T("C2. σ-VAE 双级香农走廊与续航", "C2. sigma-VAE Dual Shannon Corridor"), lang),
        role="output",
        badge="[0.1414, 0.393]",
        lang=lang,
        header_h=24.0,
    )

    # 4-segment corridor bar (labels cleanly placed in a legend table below)
    cb_y = c2y + 16.0
    cb_h = 26.0
    seg_ws = [c2w * 0.24, c2w * 0.22, c2w * 0.30, c2w * 0.24]
    seg_fills = [st_red["fill"], "#C9E9D8", st_enc["fill"], "#EDE9DF"]
    seg_strokes = [ACCENT_RED, ACCENT_GREEN, st_enc["stroke"], "#9E9689"]
    seg_txts = [
        (ACCENT_RED, "<0.141"),
        (ACCENT_GREEN, "1 kbps"),
        (st_enc["text"], "500 bps"),
        (PALETTE["ink_2"], ">0.393"),
    ]
    cur_x = c2x
    for sw_i, sf, ss, (stx_c, stx_s) in zip(seg_ws, seg_fills, seg_strokes, seg_txts):
        canvas.rect(cur_x, cb_y, sw_i, cb_h, fill=sf, stroke=ss, stroke_width=1.05, rx=2.5)
        canvas.text(cur_x + sw_i / 2.0, cb_y + cb_h / 2.0, stx_s, size=9.5, fill=stx_c, weight=700, anchor="middle", mono=True)
        cur_x += sw_i

    # Tick thresholds above bar
    t1_x = c2x + seg_ws[0]
    t2_x = t1_x + seg_ws[1]
    t3_x = t2_x + seg_ws[2]
    canvas.text(t1_x, cb_y - 8.0, "0.1414", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(t2_x, cb_y - 8.0, "0.172", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(t3_x, cb_y - 8.0, "0.393", size=9.5, fill=st_enc["text"], weight=700, anchor="middle", mono=True)

    # 4 concise tier rows
    tier_rows = [
        ("accent_red", T("左悬崖 (<0.1414)", "Left Cliff (<0.1414)"), T("|λ_{cl}|>=1 暴露偏差发散", "|λ_{cl}|>=1 AR error blowup")),
        ("output", T("单路严带 [0.141,0.172]", "Solo [0.141, 0.172]"), T("承载 1 kbps 全量声学信息", "Carries full 1 kbps acoustic")),
        ("encode", T("双路宽带 [0.172,0.393]", "Dual [0.172, 0.393]"), T("σ=0.35 (563 bps) 稳落残差带", "σ=0.35 (563 bps) safe band")),
        ("input", T("右悬崖 (>0.393)", "Right Cliff (>0.393)"), T("σ=2.0 仅 40.8 bps 后验坍缩", "σ=2.0 -> 40.8 bps collapse")),
    ]
    for idx, (trl, tt, td) in enumerate(tier_rows):
        ry_i = cb_y + cb_h + 12.0 + idx * 34.0
        st_t = role_style(trl)
        canvas.rect(c2x, ry_i, c2w, 28.0, fill=st_t["tint"], stroke=st_t["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(c2x + 7.0, ry_i + 14.0, pick_text(tt, lang), size=9.5, fill=st_t["text"], weight=700)
        canvas.text(c2x + c2w - 7.0, ry_i + 14.0, pick_text(td, lang), size=9.5, fill=PALETTE["ink_2"], anchor="end")

    # Bottom VibeVoice 7.5 Hz context budget card
    vb_y = cb_y + cb_h + 12.0 + 4 * 34.0 + 6.0
    canvas.rect(c2x, vb_y, c2w, 56.0, fill=PALETTE["panel"], stroke=st_out["stroke"], stroke_width=1.05, rx=5.0)
    vb_lines = wrap_text_lang(
        T(
            "VibeVoice 7.5 Hz（R=3,200, 133.3 ms/帧）：64k 窗可载 116.5 min 语音，较 50 Hz 8 码本（2.18 min）续航拉开 53×。",
            "VibeVoice 7.5 Hz (R=3,200, 133.3 ms/fr): 64k window fits 116.5 min vs 2.18 min for 50 Hz 8-CB (53x longer).",
        ),
        c2w - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(c2x + 8.0, vb_y + 8.0, vb_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 02: Discrete Diffusion, BD3-LM Block KV Reuse & VRPO / RAS (Ch35 Pt.2)
# ---------------------------------------------------------------------------

def build_v3_v6_02_discrete_diff_vrpo_bd3lm(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "离散扩散去掩码、BD3-LM 块 KV 复用与 VRPO / RAS 稳态对齐（Ch35 下）",
            "Discrete Diffusion Unmasking, BD3-LM Block KV Reuse & VRPO / RAS Guard (Ch35 Pt.2)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏走查 Case-11 8 词 4 步去掩码与一步盲猜反例，中栏剖析 BD3-LM 块内双向与跨块因果 KV 缓存，右栏对比 VRPO 降方差与 RAS 防卡带",
            "Guide: Case-11 8-word 4-step unmasking & 1-step failure (left), BD3-LM hybrid block KV mask (mid), VRPO variance reduction & AR RAS entropy guard (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "离散扩散底线：按最低熵 -H_{i} 分 4 步解锁跨过 99.1% 拐点；BD3-LM 把长句 TTFA 压至 17.2 ms；VRPO 降噪 5.94×/消偏 6.4×；AR 用 RAS 守熵走廊。",
            "Rule: Min-entropy unmasking hits 99.1% by step 4; BD3-LM cuts TTFA to 17.2 ms; VRPO cuts var 5.94x & bias 6.4x; AR RAS guards entropy against loops.",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V6_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V6_WIDTH - 2 * pad_x
    w_a = 374.0
    w_b = 348.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 588.0

    st_in = role_style("input")
    st_enc = role_style("encode")
    st_bb = role_style("backbone")
    st_dec = role_style("decode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # ── PANEL A (Left): Case-11 8-Word Absorbing Discrete Diffusion 4-Step Unmasking ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. Case-11：8 词 4 步吸收态去掩码", "A. Case-11: 8-Word 4-Step Unmasking"), lang),
        role="encode",
        badge="4-Step 99.1%",
        lang=lang,
    )

    words_zh = ["今天", "下午", "三点", "在", "会议室", "讨论", "新", "方案"]
    words_en = ["Today", "PM", "3pm", "in", "room", "talk", "new", "plan"]
    words = words_zh if lang == "zh" else words_en

    # Unlock schedule per step (0-indexed slot sets)
    unlock_by_step: list[tuple[str, str, set[int], set[int]]] = [
        ("S0", "τ_{rev}=1.00", set(), set()),
        ("S1", "τ_{rev}=0.75", {0, 7}, set()),
        ("S2", "τ_{rev}=0.50", {1, 5}, {0, 7}),
        ("S3", "τ_{rev}=0.25", {3, 4}, {0, 1, 5, 7}),
        ("S4", "τ_{rev}=0.00", {2, 6}, {0, 1, 3, 4, 5, 7}),
    ]

    # Header caption for slot grid
    canvas.text(
        ax,
        ay + 8.0,
        pick_text(
            T("按最低香农熵 (-H_{i}) 优先锁定笃定骨架，再精修强耦合细节：", "Lock lowest-entropy (-H_{i}) anchors first, then coupled details:"),
            lang,
        ),
        size=9.5,
        fill=PALETTE["ink_2"],
        weight=600,
    )

    # 5 rows x 8 token tiles
    lbl_w = 58.0
    tile_gap = 3.0
    tile_w = (aw - lbl_w - 7 * tile_gap) / 8.0
    tile_h = 38.0
    row_pitch = 56.0
    grid_top = ay + 24.0

    # Slot indices header
    for j in range(8):
        tx = ax + lbl_w + j * (tile_w + tile_gap)
        canvas.text(tx + tile_w / 2.0, grid_top + 6.0, f"#{j+1}", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    rows_start_y = grid_top + 18.0
    for r_idx, (s_tag, tau_s, new_set, prev_set) in enumerate(unlock_by_step):
        ry_i = rows_start_y + r_idx * row_pitch
        # Step badge on left
        canvas.text(ax, ry_i + 12.0, s_tag, size=9.8, fill=st_enc["text"], weight=700, anchor="start", mono=True)
        canvas.text(ax, ry_i + 28.0, tau_s, size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)

        for j in range(8):
            tx = ax + lbl_w + j * (tile_w + tile_gap)
            if j in new_set:
                fill_c, stroke_c, txt_c, wt = st_dec["fill"], st_dec["stroke"], st_dec["text"], 700
                tok_s = words[j]
            elif j in prev_set:
                fill_c, stroke_c, txt_c, wt = st_out["fill"], st_out["stroke"], st_out["text"], 600
                tok_s = words[j]
            else:
                fill_c, stroke_c, txt_c, wt = "#EFECE4", "#C8C1B4", PALETTE["ink_3"], 500
                tok_s = "[M]"
            canvas.rect(tx, ry_i, tile_w, tile_h, fill=fill_c, stroke=stroke_c, stroke_width=1.2 if j in new_set else 0.9, rx=4.0)
            canvas.text(tx + tile_w / 2.0, ry_i + tile_h / 2.0, tok_s, size=9.5, fill=txt_c, weight=wt, anchor="middle", mono=(tok_s == "[M]"))

        # Downward transition arrow between steps
        if r_idx < 4:
            arrow_x = ax + lbl_w + (aw - lbl_w) / 2.0
            canvas.line(arrow_x, ry_i + tile_h + 1.0, arrow_x, ry_i + row_pitch - 2.0, stroke=st_enc["stroke"], stroke_width=1.3, arrow_end="arch-encode")

    # Legend strip for tile colors
    tleg_y = rows_start_y + 5 * row_pitch - 8.0
    canvas.rect(ax, tleg_y, aw, 26.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=4.0)
    tile_leg_items = [
        ("#EFECE4", "#C8C1B4", T("[M] 吸收态掩码", "[M] Masked")),
        (st_dec["fill"], st_dec["stroke"], T("本步低熵新锁", "Newly Locked")),
        (st_out["fill"], st_out["stroke"], T("已定稿骨架", "Fixed Context")),
    ]
    tl_col = aw / 3.0
    for idx, (fl, stc, lb) in enumerate(tile_leg_items):
        lx_i = ax + idx * tl_col + 6.0
        canvas.rect(lx_i, tleg_y + 7.0, 12.0, 12.0, fill=fl, stroke=stc, stroke_width=1.0, rx=2.5)
        canvas.text(lx_i + 17.0, tleg_y + 13.0, pick_text(lb, lang), size=9.5, fill=PALETTE["ink"], weight=600)

    # Anti-pattern box: Step=1 blind parallel guess
    fail_y = tleg_y + 34.0
    fail_h = 84.0
    canvas.rect(ax, fail_y, aw, fail_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.2, rx=5.5)
    canvas.text(ax + 8.0, fail_y + 15.0, pick_text(T("反例：Step=1 一次盲猜全部 8 槽（独立采样撕裂）", "Counterexample: Step=1 Blind Guess (Coupling Tear)"), lang), size=9.6, fill=ACCENT_RED, weight=700)
    fail_lines = wrap_text_lang(
        T(
            "全 [M] 一次独立采样输出错乱搭配（64 帧仅 47.8% vs 4 步 99.1%）；2 步实听 RMSE=1.81 跳帧，8 步降至 0.027。",
            "1-step blind guess breaks word order (47.8% vs 99.1% at 4 steps); 2-step audio RMSE=1.81 vs 8-step 0.027.",
        ),
        aw - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(ax + 8.0, fail_y + 29.0, fail_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Omni-Diffusion trailing [PAD] penalty note
    pad_note_y = fail_y + fail_h + 10.0
    canvas.rect(ax, pad_note_y, aw, 68.0, fill=st_enc["tint"], stroke=st_enc["border_soft"], stroke_width=0.95, rx=5.0)
    pad_lines = wrap_text_lang(
        T(
            "全模态尾部惩罚（Omni-Diffusion）：对 i >= 100 施加 -γ_{p}(i/L) 位置罚项，防止前几步把预算浪费在填空白 [PAD] 槽上（末 40 位平均解锁轮次 4.73 → 7.90）。",
            "Omni-Diffusion tail penalty: adds -γ_{p}(i/L) for i >= 100 so early steps unlock real speech rather than trailing [PAD] (delays tail unlock 4.73 -> 7.90).",
        ),
        aw - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(ax + 8.0, pad_note_y + 8.0, pad_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL B (Center): BD3-LM Block Diffusion Hybrid Attention Mask & KV Reuse ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. BD3-LM 块扩散混合注意力掩码", "B. BD3-LM Block Hybrid KV Mask"), lang),
        role="backbone",
        badge="TTFA 17.2 ms",
        lang=lang,
    )

    # B1: 8x8 Block-Causal + Intra-Block Bidirectional Mask Matrix
    b1_h = 286.0
    b1x, b1y, b1w, _ = _draw_panel_card(
        canvas,
        bx,
        by,
        bw,
        b1_h,
        pick_text(T("B1. 块内双向去噪 + 跨块因果 KV 固化", "B1. Intra-Block Bidir + Inter-Block KV"), lang),
        role="backbone",
        badge="4 Blocks (B=2)",
        lang=lang,
        header_h=24.0,
    )
    cell = 22.0
    mat_sz = 8 * cell
    mx0 = b1x + (b1w - mat_sz) / 2.0 + 14.0
    my0 = b1y + 20.0
    # Top Key block headers
    for blk in range(4):
        bcx = mx0 + (blk * 2 + 1) * cell
        canvas.text(bcx, my0 - 10.0, f"K-B{blk}", size=9.5, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)
    # Left Query block headers & 8x8 cells
    for i in range(8):
        if i % 2 == 0:
            blk = i // 2
            canvas.text(mx0 - 7.0, my0 + (i + 1) * cell, f"Q-B{blk}", size=9.5, fill=PALETTE["ink_2"], weight=700, anchor="end", mono=True)
        for j in range(8):
            bi, bj = i // 2, j // 2
            cx_i = mx0 + j * cell
            cy_i = my0 + i * cell
            if bi == bj:
                cfill, cstr = "#F4C77B", st_dec["stroke"]
            elif bj < bi:
                cfill, cstr = "#A7DEC0", ACCENT_GREEN
            else:
                cfill, cstr = "#F2EFE8", "#D6D0C4"
            canvas.rect(cx_i, cy_i, cell - 1.6, cell - 1.6, fill=cfill, stroke=cstr, stroke_width=0.75, rx=2.5)

    # Block grid dividers
    for b_sep in (2, 4, 6):
        canvas.line(mx0, my0 + b_sep * cell - 0.8, mx0 + mat_sz, my0 + b_sep * cell - 0.8, stroke=st_bb["stroke"], stroke_width=1.0, dash="3,2")
        canvas.line(mx0 + b_sep * cell - 0.8, my0, mx0 + b_sep * cell - 0.8, my0 + mat_sz, stroke=st_bb["stroke"], stroke_width=1.0, dash="3,2")

    # Mask legend strip below 8x8 grid
    ml_y = my0 + mat_sz + 12.0
    mask_leg = [
        ("#F4C77B", st_dec["stroke"], T("块内双向", "Intra Bidir")),
        ("#A7DEC0", ACCENT_GREEN, T("历史 KV 复用", "KV Reuse")),
        ("#F2EFE8", "#D6D0C4", T("未来屏蔽 -∞", "Masked -∞")),
    ]
    ml_col = b1w / 3.0
    for idx, (fl, stc, lb) in enumerate(mask_leg):
        lx_i = b1x + idx * ml_col + 4.0
        canvas.rect(lx_i, ml_y + 2.0, 12.0, 12.0, fill=fl, stroke=stc, stroke_width=0.9, rx=2.5)
        canvas.text(lx_i + 16.0, ml_y + 8.0, pick_text(lb, lang), size=9.5, fill=PALETTE["ink"], weight=600)
    canvas.text(
        b1x + b1w / 2.0,
        ml_y + 30.0,
        pick_text(T("首块定稿即刻流式发声；块宽 B 建议 8-16 帧", "Stream once block 0 finishes; pick B = 8-16 frames"), lang),
        size=9.5,
        fill=st_bb["text"],
        weight=600,
        anchor="middle",
    )

    # B2: Compute & TTFA Comparison across 3 Paradigms (10.24 s, Lp=32, L=128)
    b2_y = by + b1_h + 10.0
    b2_h = main_h - (b2_y - y) - 10.0
    b2x, b2y, b2w, _ = _draw_panel_card(
        canvas,
        bx,
        b2_y,
        bw,
        b2_h,
        pick_text(T("B2. 三范式注意力开销与首包延迟", "B2. Attention Pairs & TTFA (10.24 s)"), lang),
        role="output",
        badge="26.45x Faster",
        lang=lang,
        header_h=24.0,
    )
    paradigm_cards = [
        (
            "accent_red",
            T("全序列双向扩散 (S=32)", "Full-Seq Diffusion (S=32)"),
            "819.2k pairs · TTFA 455.7 ms",
            T("KV 缓存完全失效，3.44 s 句即撞穿 200 ms 线", "KV cache invalid; breaches 200 ms at 3.44 s"),
        ),
        (
            "output",
            T("BD3-LM 块扩散 (B=16, S=4)", "BD3-LM Block (B=16, S=4)"),
            "53.2k (15.4x) · TTFA 17.2 ms",
            T("10.24 s 快 26.45×，30 s 长句快 130× 且恒定", "26.45x faster @10.24s; 130x faster @30s"),
        ),
        (
            "input",
            T("纯自回归 AR (逐帧 KV)", "Pure AR (Per-Frame KV)"),
            "12.4k pairs · TTFA 4.0 ms",
            T("严格串行无原位编辑，易受长程曝光偏差影响", "Strict serial decode; no in-place editing"),
        ),
    ]
    for idx, (prl, pt, pval, pnote) in enumerate(paradigm_cards):
        py_i = b2y + 2.0 + idx * 61.0
        st_p = role_style(prl)
        canvas.rect(b2x, py_i, b2w, 55.0, fill=st_p["tint"], stroke=st_p["stroke"], stroke_width=1.15 if idx == 1 else 0.95, rx=5.0)
        canvas.text(b2x + 8.0, py_i + 12.0, pick_text(pt, lang), size=9.6, fill=st_p["text"], weight=700)
        canvas.text(b2x + 8.0, py_i + 28.0, pval, size=9.5, fill=PALETTE["ink"], weight=700, mono=True)
        canvas.text(b2x + 8.0, py_i + 44.0, pick_text(pnote, lang), size=9.5, fill=PALETTE["ink_2"])

    canvas.rect(b2x, b2y + 186.0, b2w, 22.0, fill=PALETTE["panel"], stroke=st_out["border_soft"], stroke_width=0.8, rx=3.5)
    canvas.text(
        b2x + b2w / 2.0,
        b2y + 197.0,
        pick_text(T("统一极限：B=1,S=1 → AR；B=L → 全句扩散", "Unified limits: B=1,S=1 -> AR; B=L -> Full Diff"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        weight=600,
        anchor="middle",
    )

    # ── PANEL C (Right): VRPO Variance Reduction + AR RAS Step Entropy Guard ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. VRPO 降方差与 AR RAS 防卡带", "C. VRPO Variance & AR RAS Guard"), lang),
        role="output",
        badge="5.94x / 6.4x",
        lang=lang,
    )

    # C1: VRPO Antithetic Sampling ELBO Variance & Jensen Bias
    c1_h = 266.0
    c1x, c1y, c1w, _ = _draw_panel_card(
        canvas,
        cx,
        cy,
        cw,
        c1_h,
        pick_text(T("C1. VRPO 对偶采样 ELBO 降噪与消偏", "C1. VRPO Antithetic ELBO Reduction"), lang),
        role="decode",
        badge="N_{mc}=8 Fixed",
        lang=lang,
        header_h=24.0,
    )
    vrpo_rows = [
        ("accent_red", T("朴素 1×8 (ρ=0)", "Naive 1x8 (ρ=0)"), 3.42, "3.42 (1.00x)", "Bias 0.023"),
        ("decode", T("最优 8×1 (ρ=0)", "Opt 8x1 (ρ=0)"), 0.95, "0.95 (3.60x)", "Bias 0.0082"),
        ("output", T("VRPO 4 对偶 (ρ=-0.48)", "VRPO 4-Pair (ρ=-0.48)"), 0.58, "0.58 (5.94x)", "0.0036 (6.4x)"),
    ]
    v_max = 3.55
    v_bar_max = c1w - 118.0
    for idx, (vrl, vlbl, vval, vtxt, vbias) in enumerate(vrpo_rows):
        vy_i = c1y + 4.0 + idx * 46.0
        st_v = role_style(vrl)
        canvas.text(c1x, vy_i + 8.0, pick_text(vlbl, lang), size=9.5, fill=st_v["text"], weight=700)
        canvas.text(c1x + c1w, vy_i + 8.0, vbias, size=9.5, fill=st_v["text"], weight=700, anchor="end", mono=True)
        bw_v = max(16.0, (vval / v_max) * v_bar_max)
        canvas.rect(c1x, vy_i + 18.0, bw_v, 16.0, fill=st_v["fill"], stroke=st_v["stroke"], stroke_width=1.05, rx=3.0)
        canvas.text(c1x + bw_v + 6.0, vy_i + 26.0, vtxt, size=9.5, fill=PALETTE["ink"], weight=700, anchor="start", mono=True)

    # VRPO 2 pillars summary box
    vp_y = c1y + 146.0
    canvas.rect(c1x, vp_y, c1w, 82.0, fill=st_out["tint"], stroke=st_out["stroke"], stroke_width=1.0, rx=5.0)
    vp_lines = wrap_text_lang(
        T(
            "零额外前向两支柱：(1) n_{mask}=1 拉满时间步数压组间方差；(2) 镜像对偶 τ'_{rev}=1+ε-τ_{rev} 与 1-u（ρ<0 时 Var 缩至 1+ρ 倍），把 DPO 琴生凸碗膨胀压低 6.4×。",
            "2 zero-cost pillars: (1) n_{mask}=1 maximizes time steps; (2) antithetic τ'_{rev}=1+ε-τ_{rev} & 1-u scales Var by (1+ρ) for ρ<0, cutting DPO Jensen bias 6.4x.",
        ),
        c1w - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(c1x + 8.0, vp_y + 8.0, vp_lines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # C2: AR RAS Step-Level Entropy H_t Anti-Loop Corridor
    c2_y = cy + c1_h + 10.0
    c2_h = main_h - (c2_y - y) - 10.0
    c2x, c2y, c2w, _ = _draw_panel_card(
        canvas,
        cx,
        c2_y,
        cw,
        c2_h,
        pick_text(T("C2. AR RAS 步级熵 H_{t} 防卡带回环", "C2. AR RAS Entropy H_{t} Loop Guard"), lang),
        role="encode",
        badge="1.1-2.6 nats",
        lang=lang,
        header_h=24.0,
    )
    # Entropy trajectory plot
    ex0, ey0 = c2x + 34.0, c2y + 8.0
    ew_p, eh_p = c2w - 44.0, 128.0
    canvas.rect(ex0, ey0, ew_p, eh_p, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.0)
    # Healthy corridor band: 1.1 to 2.6 nats (y range 0.0 to 3.2 nats)
    def _ey(nats: float) -> float:
        return ey0 + eh_p * (1.0 - nats / 3.2)

    y_hi = _ey(2.6)
    y_lo = _ey(1.1)
    y_trap = _ey(0.25)
    canvas.rect(ex0 + 1.0, y_hi, ew_p - 2.0, y_lo - y_hi, fill="#E3F4EB", stroke="none")
    canvas.line(ex0, y_hi, ex0 + ew_p, y_hi, stroke=ACCENT_GREEN, stroke_width=0.8, dash="3,2")
    canvas.line(ex0, y_lo, ex0 + ew_p, y_lo, stroke=ACCENT_GREEN, stroke_width=0.8, dash="3,2")
    canvas.line(ex0, y_trap, ex0 + ew_p, y_trap, stroke=ACCENT_RED, stroke_width=0.85, dash="3,2")
    # Y labels
    canvas.text(ex0 - 5.0, y_hi, "2.6", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)
    canvas.text(ex0 - 5.0, y_lo, "1.1", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)
    canvas.text(ex0 - 5.0, y_trap, "0.25", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)

    # RAS + Top-p healthy curve (stays inside 1.1..2.6)
    ras_pts = []
    grd_pts = []
    for k in range(21):
        step = k * 4  # 0..80
        sx = ex0 + (step / 80.0) * ew_p
        h_ras = 1.85 + 0.30 * math.sin(k * 0.75) + 0.14 * math.cos(k * 1.3)
        if step < 40:
            h_grd = 1.80 - 0.014 * step + 0.12 * math.sin(k * 0.9)
        elif step < 48:
            h_grd = 1.24 - 0.13 * (step - 40)
        else:
            h_grd = 0.14 + 0.03 * math.sin(k * 1.7)
        ras_pts.append((sx, _ey(h_ras)))
        grd_pts.append((sx, _ey(max(0.08, h_grd))))

    canvas.path(_polyline_path(ras_pts), fill="none", stroke=ACCENT_GREEN, stroke_width=2.0)
    canvas.path(_polyline_path(grd_pts), fill="none", stroke=ACCENT_RED, stroke_width=1.9, dash="4,2")
    # Vertical marker at step 46 collapse
    x_46 = ex0 + (46.0 / 80.0) * ew_p
    canvas.line(x_46, ey0 + 4.0, x_46, ey0 + eh_p - 4.0, stroke=ACCENT_RED, stroke_width=0.9, dash="2,2")
    canvas.text(ex0 + ew_p * 0.34, ey0 + 13.0, pick_text(T("RAS + Top-p 稳居走廊", "RAS + Top-p Safe"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(ex0 + ew_p * 0.77, _ey(0.55), pick_text(T("贪婪第46步锁死", "Greedy Loop @46"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # X axis labels
    canvas.text(ex0, ey0 + eh_p + 12.0, "t=0", size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)
    canvas.text(x_46, ey0 + eh_p + 12.0, "t=46", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(ex0 + ew_p, ey0 + eh_p + 12.0, "t=80", size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)

    # Bottom RAS rule card
    ras_box_y = ey0 + eh_p + 25.0
    canvas.rect(c2x, ras_box_y, c2w, 72.0, fill=PALETTE["panel"], stroke=st_enc["stroke"], stroke_width=1.0, rx=5.0)
    ras_lines = wrap_text_lang(
        T(
            "RAS 两步拦截：连续 M_{max} 步同词直接置 -∞；滑窗 W_{t} 重复按 λ_{rep} 扣分再除 T_{temp} ∈ [0.65, 0.95]（12.5 Hz 失稳率仅 0.70%）。",
            "RAS 2-step guard: set logit=-∞ after M_{max} repeats; penalize window W_{t} by λ_{rep} with T_{temp} ∈ [0.65, 0.95] (0.70% loop rate @12.5 Hz).",
        ),
        c2w - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(c2x + 8.0, ras_box_y + 8.0, ras_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 03: Music, SFX, V2A Sync & Meta SAM Audio 464d Dual-Stem (Ch36)
# ---------------------------------------------------------------------------

def build_v3_v6_03_music_v2a_sam_audio_464d(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "音频 DiT 机理、长曲节拍与 V2A 锁相及 Meta SAM Audio 464d 分离（Ch36）",
            "Audio DiT Mechanics, Beat Drift & V2A Sync, and Meta SAM Audio 464d (Ch36)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏解剖 AdaLN-Zero (1+γ)、v-预测无奇点与 REPA 向导，中栏推导长曲节拍方差与 Scaled-RoPE 锁相，右栏拆解 SAM Audio 464d 与守恒双轨",
            "Guide: AdaLN-Zero (1+γ), v-pred & REPA (left), beat drift variance & Scaled-RoPE V2A sync (mid), Meta SAM Audio 464d & stem conservation (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "音乐与音画底线：AdaLN-Zero 须写 (1+γ) 破双零死锁；长曲需全局规划抗 b²μ² 漂移；V2A 用 Scaled-RoPE 守 [-125,+45] ms；SAM Audio 守恒平分残差 0.5 e_{cons}。",
            "Rule: AdaLN-Zero needs (1+γ) against zero-grad deadlock; global planning stops b²μ² beat drift; Scaled-RoPE guards [-125,+45] ms; SAM splits 0.5 e_{cons}.",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V6_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V6_WIDTH - 2 * pad_x
    w_a = 354.0
    w_b = 354.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 590.0

    st_in = role_style("input")
    st_enc = role_style("encode")
    st_bb = role_style("backbone")
    st_dec = role_style("decode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # ── PANEL A (Left): AdaLN-Zero (1+gamma) DiT + v-Prediction + REPA ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. AdaLN-Zero、v-预测与 REPA", "A. AdaLN-Zero, v-Pred & REPA"), lang),
        role="encode",
        badge="DiT Core",
        lang=lang,
    )

    # A1: AdaLN-Zero (1+gamma) DiT Block Flow
    a1_h = 228.0
    a1x, a1y, a1w, _ = _draw_panel_card(
        canvas,
        ax,
        ay,
        aw,
        a1_h,
        pick_text(T("A1. AdaLN-Zero (1+γ) 零初始化块", "A1. AdaLN-Zero (1+γ) DiT Block"), lang),
        role="encode",
        badge="Identity @Step0",
        lang=lang,
        header_h=24.0,
    )
    # Left cond bus -> 6 knobs -> right main stem
    cond_w = 104.0
    stem_x = a1x + cond_w + 18.0
    stem_w = a1w - cond_w - 18.0

    canvas.rect(a1x, a1y + 10.0, cond_w, 46.0, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(a1x + cond_w / 2.0, a1y + 24.0, "c_{emb}(τ, dur)", size=9.5, fill=st_in["text"], weight=700, anchor="middle", mono=True)
    canvas.text(a1x + cond_w / 2.0, a1y + 42.0, pick_text(T("零初始化 MLP", "Zero-Init MLP"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    canvas.rect(a1x, a1y + 72.0, cond_w, 56.0, fill=st_dec["tint"], stroke=st_dec["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(a1x + cond_w / 2.0, a1y + 88.0, "(γ_{1}, β_{1}, α_{1})", size=9.5, fill=st_dec["text"], weight=700, anchor="middle", mono=True)
    canvas.text(a1x + cond_w / 2.0, a1y + 110.0, "(γ_{2}, β_{2}, α_{2})", size=9.5, fill=st_dec["text"], weight=700, anchor="middle", mono=True)
    canvas.line(a1x + cond_w / 2.0, a1y + 56.0, a1x + cond_w / 2.0, a1y + 70.0, stroke=st_dec["stroke"], stroke_width=1.3, arrow_end="arch-decode")

    # Right DiT stages
    dit_steps = [
        ("backbone", "H_{1} = (1+γ_{1})⊙LN(X) + β_{1}"),
        ("encode", "Y = X + α_{1}⊙Attn(H_{1})"),
        ("backbone", "H_{2} = (1+γ_{2})⊙LN(Y) + β_{2}"),
        ("output", "Z = Y + α_{2}⊙FFN(H_{2})"),
    ]
    for idx, (drl, dform) in enumerate(dit_steps):
        sy_i = a1y + 4.0 + idx * 34.0
        st_d = role_style(drl)
        canvas.rect(stem_x, sy_i, stem_w, 25.0, fill=st_d["fill"], stroke=st_d["stroke"], stroke_width=1.0, rx=4.0)
        canvas.text(stem_x + stem_w / 2.0, sy_i + 12.5, dform, size=9.5, fill=st_d["text"], weight=700, anchor="middle", mono=True)
        if idx < 3:
            canvas.line(stem_x + stem_w / 2.0, sy_i + 25.0, stem_x + stem_w / 2.0, sy_i + 32.0, stroke=PALETTE["ink_2"], stroke_width=1.1, arrow_end="arch-data")
    # Control arrows from knobs to stem
    canvas.line(a1x + cond_w, a1y + 88.0, stem_x - 2.0, a1y + 16.0, stroke=ACCENT_GREEN, stroke_width=1.2, dash="3,2", arrow_end="arch-control")
    canvas.line(a1x + cond_w, a1y + 110.0, stem_x - 2.0, a1y + 84.0, stroke=ACCENT_GREEN, stroke_width=1.2, dash="3,2", arrow_end="arch-control")

    # Zero-deadlock warning bar
    canvas.rect(a1x, a1y + 144.0, a1w, 44.0, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.05, rx=4.5)
    dl_lines = wrap_text_lang(
        T(
            "为何必须写 (1+γ)：若裸写 γ 且 γ=α=0，则 H_{1}=0 且 Attn=0，α 与 γ 梯度互相锁死归零。",
            "Why (1+γ): bare γ with γ=α=0 zeroes H_{1} and Attn, mutually deadlocking both α and γ gradients.",
        ),
        a1w - 14.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a1x + 7.0, a1y + 150.0, dl_lines[:2], size=9.5, line_height=1.28, fill=ACCENT_RED)

    # A2: v-Prediction No-Singularity
    a2_y = ay + a1_h + 10.0
    a2_h = 138.0
    a2x, a2y, a2w, _ = _draw_panel_card(
        canvas,
        ax,
        a2_y,
        aw,
        a2_h,
        pick_text(T("A2. v-预测无奇点正交反演", "A2. Singularity-Free v-Prediction"), lang),
        role="decode",
        badge="α_{τ}²+σ_{τ}²=1",
        lang=lang,
        header_h=24.0,
    )
    canvas.rect(a2x, a2y + 2.0, a2w, 34.0, fill=st_red["tint"], stroke=st_red["border_soft"], stroke_width=0.9, rx=4.0)
    canvas.text(
        a2x + a2w / 2.0,
        a2y + 19.0,
        pick_text(T("ε-预测: z_{1}=(z_{τ}-σ_{τ}ε)/α_{τ}  (τ=0.05 误差放大 12.71×)", "ε-pred: (z_{τ}-σ_{τ}ε)/α_{τ}  (12.71x error blowup @τ=0.05)"), lang),
        size=9.5,
        fill=ACCENT_RED,
        weight=600,
        anchor="middle",
    )
    canvas.rect(a2x, a2y + 42.0, a2w, 58.0, fill=st_out["tint"], stroke=ACCENT_GREEN, stroke_width=1.05, rx=4.5)
    canvas.text(a2x + a2w / 2.0, a2y + 57.0, "v_{τ} = α_{τ}z_{0} - σ_{τ}z_{1}  →  z_{1} = α_{τ}z_{τ} - σ_{τ}v_{τ}", size=9.5, fill=st_out["text"], weight=700, anchor="middle", mono=True)
    canvas.text(
        a2x + a2w / 2.0,
        a2y + 81.0,
        pick_text(T("零除法全段有界平滑；进阶切 OT-CFM 直线常速流", "Zero division, bounded everywhere; evolves to OT-CFM"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # A3: REPA Mid-Layer Semantic Guide
    a3_y = a2_y + a2_h + 10.0
    a3_h = main_h - (a3_y - y) - 10.0
    a3x, a3y, a3w, _ = _draw_panel_card(
        canvas,
        ax,
        a3_y,
        aw,
        a3_h,
        pick_text(T("A3. REPA 中间层语义向导", "A3. REPA Mid-Layer Semantic Guide"), lang),
        role="output",
        badge="Zero Infer Cost",
        lang=lang,
        header_h=24.0,
    )
    # 3-box mini pipeline: DiT layer l -> Proj h_phi -> CosAlign(Frozen SSL)
    rw_s = (a3w - 2 * 14.0) / 3.0
    repa_boxes = [
        ("backbone", T("DiT 早中层 l", "DiT Layer l"), "h_{t}^{(l)}"),
        ("encode", T("轻投影 h_{φ}", "Proj h_{φ}"), T("训练期启用", "Train only")),
        ("output", T("冻结教师 y_{t}*", "Frozen y_{t}*"), "MERT / ATST"),
    ]
    for idx, (rrl, rt, rs) in enumerate(repa_boxes):
        rx_i = a3x + idx * (rw_s + 14.0)
        st_r = role_style(rrl)
        canvas.rect(rx_i, a3y + 4.0, rw_s, 46.0, fill=st_r["fill"], stroke=st_r["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(rx_i + rw_s / 2.0, a3y + 19.0, pick_text(rt, lang), size=9.5, fill=st_r["text"], weight=700, anchor="middle")
        canvas.text(rx_i + rw_s / 2.0, a3y + 37.0, pick_text(rs, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=(idx != 1))
        if idx < 2:
            canvas.line(rx_i + rw_s + 1.0, a3y + 27.0, rx_i + rw_s + 13.0, a3y + 27.0, stroke=ACCENT_GREEN, stroke_width=1.3, dash="3,2", arrow_end="arch-control")

    repa_note = wrap_text_lang(
        T(
            "负余弦对齐 L_{REPA} 只旋方向不改模长（60 步余弦 0.04→0.58）；推理期拆除零开销，严禁挂 DiT 最末层防糊高频瞬态。",
            "Negative cosine L_{REPA} rotates direction without scaling norm (0.04->0.58 in 60 steps); removed at inference; never attach to final layer.",
        ),
        a3w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a3x, a3y + 60.0, repa_note[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL B (Center): Long-Form Beat Drift + Scaled-RoPE V2A Sync ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. 长曲节拍漂移与 V2A 锁相", "B. Beat Drift & Scaled-RoPE V2A"), lang),
        role="backbone",
        badge="V2A / JAVG",
        lang=lang,
    )

    # B1: Long-Form Beat Drift Variance Decomposition
    b1_h = 250.0
    b1x, b1y, b1w, _ = _draw_panel_card(
        canvas,
        bx,
        by,
        bw,
        b1_h,
        pick_text(T("B1. 长曲节拍漂移方差分解", "B1. Beat Drift Variance Split"), lang),
        role="accent_red",
        badge="b²μ² + bσ²",
        lang=lang,
        header_h=24.0,
    )
    canvas.rect(b1x, b1y + 2.0, b1w, 30.0, fill=st_bb["tint"], stroke=st_bb["stroke"], stroke_width=1.0, rx=4.0)
    canvas.text(b1x + b1w / 2.0, b1y + 17.0, "E[E_{b}^{2}] = b^{2}μ^{2} (bias) + bσ^{2} (walk)", size=9.5, fill=st_bb["text"], weight=700, anchor="middle", mono=True)

    # Mini 4-min coherence curve plot
    mx0, my0 = b1x + 34.0, b1y + 42.0
    mw, mh = b1w - 44.0, 114.0
    canvas.rect(mx0, my0, mw, mh, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.0)
    for lbl_c, frac_c in (("1.0", 0.12), ("0.5", 0.52), ("0.0", 0.92)):
        yy = my0 + mh * frac_c
        canvas.line(mx0, yy, mx0 + mw, yy, stroke="#E2DCD0", stroke_width=0.8, dash="3,2")
        canvas.text(mx0 - 5.0, yy, lbl_c, size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)
    canvas.text(mx0, my0 + mh + 12.0, "0 min", size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)
    canvas.text(mx0 + mw / 2.0, my0 + mh + 12.0, "2 min", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(mx0 + mw, my0 + mh + 12.0, "4 min", size=9.5, fill=PALETTE["ink"], weight=700, anchor="end", mono=True)

    # Planned LM + Block Flow (0.86-0.94) vs Open-Loop AR (drops to 0.08)
    plan_pts = []
    ar_pts = []
    for k in range(21):
        t = k / 20.0
        sx = mx0 + t * mw
        c_plan = 0.91 + 0.03 * math.sin(k * 0.9) - 0.03 * t
        c_ar = 0.92 * math.exp(-2.45 * t) + 0.002
        plan_pts.append((sx, my0 + mh * (0.92 - 0.80 * c_plan)))
        ar_pts.append((sx, my0 + mh * (0.92 - 0.80 * c_ar)))
    canvas.path(_polyline_path(plan_pts), fill="none", stroke=ACCENT_GREEN, stroke_width=2.0)
    canvas.path(_polyline_path(ar_pts), fill="none", stroke=ACCENT_RED, stroke_width=1.9, dash="4,2")
    canvas.text(mx0 + mw * 0.58, my0 + 28.0, pick_text(T("全局规划+流匹配: 0.86-0.94", "Plan LM + Flow: 0.86-0.94"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(mx0 + mw * 0.34, my0 + 96.0, pick_text(T("开环 AR: 4min 跌至 0.08", "Open AR: drops to 0.08"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    canvas.text(
        b1x + b1w / 2.0,
        my0 + mh + 31.0,
        pick_text(T("96 小节偏 276 ms 即错拍；ACE-Step 用 5 Hz 规划锁副歌", "96-bar drift 276 ms breaks beat; 5 Hz plan locks chorus"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # B2: Scaled-RoPE Asymmetric AV Sync Lock (V2A Foley)
    b2_y = by + b1_h + 10.0
    b2_h = main_h - (b2_y - y) - 10.0
    b2x, b2y, b2w, _ = _draw_panel_card(
        canvas,
        bx,
        b2_y,
        bw,
        b2_h,
        pick_text(T("B2. Scaled-RoPE 非对称音画锁相", "B2. Scaled-RoPE & V2A Sync Lock"), lang),
        role="backbone",
        badge="r_{v}/r_{a} Lock",
        lang=lang,
        header_h=24.0,
    )
    # Formula strip
    canvas.rect(b2x, b2y + 2.0, b2w, 30.0, fill=st_enc["tint"], stroke=st_enc["stroke"], stroke_width=1.0, rx=4.0)
    canvas.text(b2x + b2w / 2.0, b2y + 17.0, "θ^{(aud)} = θ^{(vid)} · (r_{v}/r_{a})  →  Δφ ∝ (t_{a}-t_{v})", size=9.5, fill=st_enc["text"], weight=700, anchor="middle", mono=True)

    # Dual clock alignment bars (Video 24 fps vs Audio 25 Hz -> 2s both at 48*theta)
    clk_y = b2y + 42.0
    canvas.rect(b2x, clk_y, b2w, 66.0, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=4.5)
    canvas.text(b2x + 8.0, clk_y + 16.0, pick_text(T("视频 24 fps", "Vid 24 fps"), lang), size=9.5, fill=st_bb["text"], weight=700)
    canvas.text(b2x + 8.0, clk_y + 48.0, pick_text(T("音频 25 Hz", "Aud 25 Hz"), lang), size=9.5, fill=st_enc["text"], weight=700)
    tl_x0 = b2x + 86.0
    tl_w = b2w - 114.0
    canvas.line(tl_x0, clk_y + 16.0, tl_x0 + tl_w, clk_y + 16.0, stroke=st_bb["stroke"], stroke_width=1.8)
    canvas.line(tl_x0, clk_y + 48.0, tl_x0 + tl_w, clk_y + 48.0, stroke=st_enc["stroke"], stroke_width=1.8)
    # Sync alignment vertical ticks at 0s, 1s, 2s
    for idx_t, (frac_t, v_lbl, a_lbl) in enumerate(((0.0, "0θ", "0s"), (0.5, "24θ", "1s"), (1.0, "48θ", "2s"))):
        tx_i = tl_x0 + frac_t * tl_w
        canvas.line(tx_i, clk_y + 11.0, tx_i, clk_y + 53.0, stroke=ACCENT_GREEN, stroke_width=1.1, dash="2,2")
        anc_t = "start" if idx_t == 0 else ("end" if idx_t == 2 else "middle")
        off_t = 3.0 if idx_t == 0 else (-3.0 if idx_t == 2 else 0.0)
        canvas.text(tx_i + off_t, clk_y + 32.0, f"{a_lbl}:{v_lbl}", size=9.5, fill=ACCENT_GREEN, weight=700, anchor=anc_t, mono=True)

    # ITU-R BT.1359 Asymmetric Tolerance Bar [-125, +45] ms
    syn_y = clk_y + 78.0
    canvas.text(b2x, syn_y + 6.0, pick_text(T("ITU-R BT.1359 非对称同步窗（Δ_{AV} = t_{vid} - t_{aud}）：", "ITU-R BT.1359 Asymmetric Window (Δ_{AV}=t_{vid}-t_{aud}):"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    sb_y = syn_y + 20.0
    sb_h = 24.0
    # Range [-180, +100] -> width 280 ms
    def _sx_av(ms: float) -> float:
        return b2x + ((ms - (-180.0)) / 280.0) * b2w

    x_m125 = _sx_av(-125.0)
    x_0 = _sx_av(0.0)
    x_p45 = _sx_av(45.0)
    canvas.rect(b2x, sb_y, x_m125 - b2x, sb_h, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=0.9, rx=2.5)
    canvas.rect(x_m125, sb_y, x_p45 - x_m125, sb_h, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.15, rx=2.5)
    canvas.rect(x_p45, sb_y, b2x + b2w - x_p45, sb_h, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=0.9, rx=2.5)
    # Short top/bottom 0 ms tick marks so zero line never crosses [-125, +45] ms label
    canvas.line(x_0, sb_y - 3.0, x_0, sb_y + 3.0, stroke=PALETTE["ink"], stroke_width=1.3)
    canvas.line(x_0, sb_y + sb_h - 3.0, x_0, sb_y + sb_h + 3.0, stroke=PALETTE["ink"], stroke_width=1.3)
    canvas.text((x_m125 + x_p45) / 2.0, sb_y + sb_h / 2.0, "[-125, +45] ms", size=9.5, fill=st_out["text"], weight=700, anchor="middle", mono=True)
    canvas.text(x_m125, sb_y + sb_h + 13.0, "-125", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(x_0, sb_y + sb_h + 13.0, "0 ms", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(x_p45, sb_y + sb_h + 13.0, "+45", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)

    # Bottom V2A Foley & Audio Sink note (concise, zero truncation in both ZH & EN)
    sink_y = sb_y + sb_h + 26.0
    canvas.rect(b2x, sink_y, b2w, 66.0, fill=PALETTE["panel"], stroke=st_bb["border_soft"], stroke_width=0.9, rx=4.5)
    sink_lines = wrap_text_lang(
        T(
            "V2A 拟音（MMAudio / ThinkSound）：负值声滞后更宽容，>+45 ms 立刻早响穿帮；Attention Sink 吸走 74% 冗余权重防串扰。",
            "V2A Foley (MMAudio / ThinkSound): lag is tolerated more than >+45 ms early audio; Attention Sink absorbs 74% irrelevant weights.",
        ),
        b2w - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b2x + 8.0, sink_y + 7.0, sink_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL C (Right): Meta SAM Audio 464d Channel Concat -> 16-Step Midpoint -> Conservation ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. Meta SAM Audio 464d 双轨分离", "C. Meta SAM Audio 464d Dual-Stem"), lang),
        role="output",
        badge="464d · 16-Mid",
        lang=lang,
    )

    # Stage 1: 464d Frame-Aligned Channel Concatenation
    s1_h = 152.0
    s1x, s1y, s1w, _ = _draw_panel_card(
        canvas,
        cx,
        cy,
        cw,
        s1_h,
        pick_text(T("1. 帧对齐通道拼接 → (1, T, 464)", "1. Frame-Aligned Concat -> (1, T, 464)"), lang),
        role="encode",
        badge="25 Hz",
        lang=lang,
        header_h=24.0,
    )
    # 4 proportional channel blocks summing to 464d (aligned with Ch36 §36.4.2 order)
    ch_specs = [
        ("backbone", 256, T("双轨 x_{τ}", "2-Stem x_{τ}"), "256d"),
        ("input", 128, T("混音 z_{mix}", "Mix z_{mix}"), "128d"),
        ("decode", 64, T("视觉 c_{vis}", "Vis c_{vis}"), "64d"),
        ("output", 16, T("跨度 c_{span}", "Spn c_{span}"), "16d"),
    ]
    ch_gap = 4.0
    # Use readable widths rather than extreme 16/464 narrowness so text fits cleanly
    ch_widths = [s1w * 0.29, s1w * 0.25, s1w * 0.23, s1w - s1w * 0.77 - 3 * ch_gap]
    cur_x = s1x
    for (crl, _, clbl, cdim), cwi in zip(ch_specs, ch_widths):
        st_c = role_style(crl)
        canvas.rect(cur_x, s1y + 4.0, cwi, 52.0, fill=st_c["fill"], stroke=st_c["stroke"], stroke_width=1.05, rx=4.0)
        canvas.text(cur_x + cwi / 2.0, s1y + 20.0, pick_text(clbl, lang), size=9.5, fill=st_c["text"], weight=700, anchor="middle")
        canvas.text(cur_x + cwi / 2.0, s1y + 40.0, cdim, size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
        cur_x += cwi + ch_gap

    # T5-base Cross-Attention side strip
    canvas.rect(s1x, s1y + 66.0, s1w, 46.0, fill=st_bb["tint"], stroke=st_bb["border_soft"], stroke_width=0.95, rx=4.5)
    t5_lines = wrap_text_lang(
        T(
            "合计 256+128+64+16 = 464d 沿通道拼合保毫秒锁相；变长文本提示经冻结 T5-base 走每层 Cross-Attention。",
            "Concat 464d (256+128+64+16) for ms sync; variable text enters via frozen T5-base Cross-Attn.",
        ),
        s1w - 14.0,
        lang,
        font_size=9.5,
    )
    assert len(t5_lines) <= 2, f"t5_lines wrapped to {len(t5_lines)} lines: {t5_lines}"
    canvas.multiline_text(s1x + 7.0, s1y + 72.0, t5_lines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Downward arrow 1 -> 2
    s2_y = cy + s1_h + 16.0
    canvas.line(cx + cw / 2.0, cy + s1_h + 1.0, cx + cw / 2.0, s2_y - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="arch-data")

    # Stage 2: 16-Step Midpoint ODE + Best-of-8 Rerank
    s2_h = 154.0
    s2x, s2y, s2w, _ = _draw_panel_card(
        canvas,
        cx,
        s2_y,
        cw,
        s2_h,
        pick_text(T("2. 16 步 Midpoint ODE 与 Best-of-8", "2. 16-Step Midpoint ODE & Best-of-8"), lang),
        role="backbone",
        badge="32 / 256 NFE",
        lang=lang,
        header_h=24.0,
    )
    # Two stacked sub-cards
    canvas.rect(s2x, s2y + 2.0, s2w, 52.0, fill=st_bb["tint"], stroke=st_bb["stroke"], stroke_width=1.0, rx=4.5)
    m1_lines = wrap_text_lang(
        T(
            "二阶中点 ODE（不开 CFG）：16 步 × 2 = 32 NFE/条，误差较 4 步 Euler 降 37.8×，输出干净双轨 (1, T, 256)。",
            "2nd-order Midpoint ODE (no CFG): 16x2 = 32 NFE/cand (37.8x lower err vs 4-step Euler) -> (1, T, 256).",
        ),
        s2w - 14.0,
        lang,
        font_size=9.5,
    )
    assert len(m1_lines) <= 2, f"m1_lines wrapped to {len(m1_lines)} lines: {m1_lines}"
    canvas.multiline_text(s2x + 7.0, s2y + 8.0, m1_lines, size=9.5, line_height=1.28, fill=PALETTE["ink"])

    canvas.rect(s2x, s2y + 62.0, s2w, 52.0, fill=st_dec["tint"], stroke=st_dec["stroke"], stroke_width=1.0, rx=4.5)
    m2_lines = wrap_text_lang(
        T(
            "并行 k=8（256 NFE）拆 2×(1,T,128) 解码，SAJ+CLAP 择优（SAJ 4.52 / OVR 4.09，领先 FlowSep）。",
            "Parallel k=8 (256 NFE) decodes 2x(1,T,128); SAJ+CLAP rerank hits SAJ 4.52 / OVR 4.09 (ahead of FlowSep).",
        ),
        s2w - 14.0,
        lang,
        font_size=9.5,
    )
    assert len(m2_lines) <= 2, f"m2_lines wrapped to {len(m2_lines)} lines: {m2_lines}"
    canvas.multiline_text(s2x + 7.0, s2y + 68.0, m2_lines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Downward arrow 2 -> 3
    s3_y = s2_y + s2_h + 16.0
    canvas.line(cx + cw / 2.0, s2_y + s2_h + 1.0, cx + cw / 2.0, s3_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.6, arrow_end="arch-control")

    # Stage 3: Dual-Stem Mixture Conservation Projection
    s3_h = main_h - (s3_y - y) - 10.0
    s3x, s3y, s3w, _ = _draw_panel_card(
        canvas,
        cx,
        s3_y,
        cw,
        s3_h,
        pick_text(T("3. 目标/残差双轨混音守恒平分", "3. Dual-Stem Conservation Split"), lang),
        role="output",
        badge="Zero Residual",
        lang=lang,
        header_h=24.0,
    )
    canvas.rect(s3x, s3y + 2.0, s3w, 48.0, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.1, rx=4.5)
    canvas.text(s3x + s3w / 2.0, s3y + 16.0, "e_{cons} = x_{mix} - (ŝ_{tgt} + ŝ_{res})", size=9.5, fill=st_out["text"], weight=700, anchor="middle", mono=True)
    canvas.text(s3x + s3w / 2.0, s3y + 36.0, "s̃_{tgt} = ŝ_{tgt} + 0.5 e_{cons},  s̃_{res} = ŝ_{res} + 0.5 e_{cons}", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)

    # Two output stem pills
    p_gap = 10.0
    pw_s = (s3w - p_gap) / 2.0
    py_s = s3y + 58.0
    canvas.rect(s3x, py_s, pw_s, 36.0, fill=st_enc["tint"], stroke=st_enc["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(s3x + pw_s / 2.0, py_s + 12.0, pick_text(T("目标轨 s̃_{tgt}", "Target s̃_{tgt}"), lang), size=9.5, fill=st_enc["text"], weight=700, anchor="middle")
    canvas.text(s3x + pw_s / 2.0, py_s + 27.0, "SI-SDRi +15.0 dB", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    canvas.rect(s3x + pw_s + p_gap, py_s, pw_s, 36.0, fill=st_in["tint"], stroke=st_in["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(s3x + pw_s + p_gap + pw_s / 2.0, py_s + 12.0, pick_text(T("残差轨 s̃_{res}", "Residual s̃_{res}"), lang), size=9.5, fill=st_in["text"], weight=700, anchor="middle")
    canvas.text(s3x + pw_s + p_gap + pw_s / 2.0, py_s + 27.0, "s̃_{tgt}+s̃_{res} == x_{mix}", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)

    # Offline boundary note
    bnd_y = py_s + 44.0
    bnd_lines = wrap_text_lang(
        T(
            "边界：1 ms 相移即砸穿 SI-SDR，须配 SAJ + 盲听；256 NFE 仅限离线后期，实时降噪交第 37 章阵列前端。",
            "Limit: 1 ms phase shift breaks SI-SDR (pair SAJ + blind AB); 256 NFE is offline-only, use Ch37 arrays for real-time.",
        ),
        s3w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(s3x, bnd_y, bnd_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 04: Spatial Array Phase Law, FOA SO(3) & Embodied E-Stop Blind Zone (Ch37)
# ---------------------------------------------------------------------------

def build_v3_v6_04_spatial_mvdr_foa_embodied_estop(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "空间阵列相位律、FOA 旋转守恒与具身急停盲区（Ch37）",
            "Spatial Array Phase Law, FOA SO(3) Conservation & Embodied E-Stop Blind Zone (Ch37)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏阐明先阵列后编码律与 G40 GCC-PHAT / 2 麦 MVDR，中栏呈现 FOA SO(3) 守恒、≤5 ms 梳状墙与双耳掩码，右栏拆解 Case-09 具身双锚",
            "Guide: Array-before-codec & G40 GCC-PHAT/MVDR (left), AmbiX FOA SO(3), <=5 ms comb wall & Semantic Hearing (mid), Case-09 dual anchor (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "空间与具身铁律：坚持先阵列后编码防 14.7 dB SINR 损失；开放助听器直通 <=5 ms；具身急停须走本地 65 ms 硬件旁路（4.73 cm），禁等云端动作块（50.93 cm）。",
            "Rule: Array before codec prevents 14.7 dB SINR drop; open hearing aids stay <=5 ms; embodied e-stop needs 65 ms local bypass (4.73 cm), never cloud chunks (50.93 cm).",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V6_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V6_WIDTH - 2 * pad_x
    w_a = 364.0
    w_b = 358.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 592.0

    st_in = role_style("input")
    st_enc = role_style("encode")
    st_bb = role_style("backbone")
    st_dec = role_style("decode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # ── PANEL A (Left): Array-Before-Codec + G40 GCC-PHAT & 2-Mic MVDR ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. 先阵列后编码与 G40 GCC-PHAT/MVDR", "A. Array-Before-Codec & G40"), lang),
        role="encode",
        badge="G40 Kernel",
        lang=lang,
    )

    # A1: Array-Before-Codec Phase Destruction Law
    a1_h = 148.0
    a1x, a1y, a1w, _ = _draw_panel_card(
        canvas,
        ax,
        ay,
        aw,
        a1_h,
        pick_text(T("A1. “先阵列、后编码”相位破坏律", "A1. Array-Before-Codec Phase Law"), lang),
        role="accent_red",
        badge="-14.7 dB Risk",
        lang=lang,
        header_h=24.0,
    )
    # Good chain (top)
    r_ok_y = a1y + 4.0
    canvas.rect(a1x, r_ok_y, a1w, 46.0, fill=st_out["tint"], stroke=ACCENT_GREEN, stroke_width=1.1, rx=4.5)
    canvas.text(a1x + 8.0, r_ok_y + 15.0, pick_text(T("正确：相干 PCM → MVDR/WPE → 编解码 → Omni", "OK: Coherent PCM -> MVDR/WPE -> Codec -> Omni"), lang), size=9.5, fill=st_out["text"], weight=700)
    canvas.text(a1x + 8.0, r_ok_y + 33.0, pick_text(T("保留通道间微秒相位差，零陷与波束稳定无损", "Preserves microsecond inter-mic phase for clean nulls"), lang), size=9.5, fill=PALETTE["ink_2"])

    # Bad chain (bottom)
    r_bad_y = r_ok_y + 54.0
    canvas.rect(a1x, r_bad_y, a1w, 48.0, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.1, rx=4.5)
    canvas.text(a1x + 8.0, r_bad_y + 15.0, pick_text(T("反例：各路先编解码 → 60° 相位抖动 → 阵列失效", "Bad: Per-Ch Codec First -> 60° Jitter -> Broken"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    canvas.text(a1x + 8.0, r_bad_y + 34.0, pick_text(T("神经编解码破坏相干相位，SINR 暴跌 14.7 dB", "Neural codec ruins coherence, dropping SINR 14.7 dB"), lang), size=9.5, fill=PALETTE["ink_2"])

    # A2: G40 GCC-PHAT Sign Convention & Peak at k_lag = +2
    a2_y = ay + a1_h + 10.0
    a2_h = 186.0
    a2x, a2y, a2w, _ = _draw_panel_card(
        canvas,
        ax,
        a2_y,
        aw,
        a2_h,
        pick_text(T("A2. G40 GCC-PHAT 符号约定 (k_{lag}=+2)", "A2. G40 GCC-PHAT Sign (k_{lag}=+2)"), lang),
        role="encode",
        badge="R = X_{2}·X_{1}*",
        lang=lang,
        header_h=24.0,
    )
    canvas.text(a2x + a2w / 2.0, a2y + 10.0, "R_{PHAT} = X_{2}·X_{1}* / (|X_{2}·X_{1}*| + ε)", size=9.5, fill=st_enc["text"], weight=700, anchor="middle", mono=True)
    # Impulse peak chart for k_lag in [-8..+8]
    px0, py0 = a2x + 16.0, a2y + 24.0
    pw, ph = a2w - 32.0, 82.0
    base_y = py0 + ph - 10.0
    canvas.rect(px0, py0, pw, ph, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.5)
    canvas.line(px0 + 8.0, base_y, px0 + pw - 8.0, base_y, stroke="#B9B2A5", stroke_width=1.0)
    # Lags -8..+8
    peak_pts = []
    for k_i in range(-8, 9):
        sx = px0 + 14.0 + ((k_i + 8) / 16.0) * (pw - 28.0)
        amp = 0.92 if k_i == 2 else (0.10 if abs(k_i - 2) == 1 else 0.04 * (1.0 + 0.5 * math.sin(k_i * 1.9)))
        sy = base_y - amp * (ph - 20.0)
        peak_pts.append((sx, sy))
    canvas.path(_polyline_path(peak_pts), fill="none", stroke=st_enc["stroke"], stroke_width=1.8)
    # Highlight k_lag = +2 vertical stem & label
    x_k2 = px0 + 14.0 + ((2 + 8) / 16.0) * (pw - 28.0)
    y_k2 = base_y - 0.92 * (ph - 20.0)
    canvas.circle(x_k2, y_k2, 3.3, fill=ACCENT_GREEN, stroke="#FFFFFF", stroke_width=0.8)
    canvas.text(x_k2 + 10.0, y_k2 + 4.0, "k_{lag} = +2", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start", mono=True)
    # Lag axis ticks strictly outside plot rect
    x_k0 = px0 + 14.0 + (8 / 16.0) * (pw - 28.0)
    tick_y = py0 + ph + 11.0
    canvas.text(px0 + 14.0, tick_y, "-8", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)
    canvas.text(x_k0, tick_y, "0", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(x_k2, tick_y, "+2", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(px0 + pw - 14.0, tick_y, "+8", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    canvas.text(
        a2x + a2w / 2.0,
        py0 + ph + 28.0,
        pick_text(T("当 x_{2}[n]=x_{1}[n-2] 时互相关峰精确落于 k_{lag}=+2", "When x_{2}[n]=x_{1}[n-2], peak lands exactly at k_{lag}=+2"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # A3: G40 2-Mic Half-Wavelength MVDR
    a3_y = a2_y + a2_h + 10.0
    a3_h = main_h - (a3_y - y) - 10.0
    a3x, a3y, a3w, _ = _draw_panel_card(
        canvas,
        ax,
        a3_y,
        aw,
        a3_h,
        pick_text(T("A3. G40 两麦半波长 MVDR 零陷", "A3. G40 2-Mic λ/2 MVDR Beamformer"), lang),
        role="output",
        badge="w=[0.5, 0.5]",
        lang=lang,
        header_h=24.0,
    )
    canvas.rect(a3x, a3y + 2.0, a3w, 30.0, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.05, rx=4.0)
    canvas.text(a3x + a3w / 2.0, a3y + 17.0, "w = [0.5, 0.5]  |  w^{H}a_{s} = 1,  w^{H}a_{i} = 0", size=9.5, fill=st_out["text"], weight=700, anchor="middle", mono=True)

    # 2 side-by-side constraint cards: Broadside target vs Endfire null
    mc_gap = 10.0
    mc_w = (a3w - mc_gap) / 2.0
    mc_y = a3y + 40.0
    canvas.rect(a3x, mc_y, mc_w, 72.0, fill=st_out["tint"], stroke=st_out["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(a3x + mc_w / 2.0, mc_y + 15.0, pick_text(T("正前方目标 (Broadside)", "Broadside Target"), lang), size=9.5, fill=st_out["text"], weight=700, anchor="middle")
    canvas.text(a3x + mc_w / 2.0, mc_y + 36.0, "a_{s} = [1, 1]", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(a3x + mc_w / 2.0, mc_y + 56.0, pick_text(T("w^{H}a_{s} = 1 无失真通过", "w^{H}a_{s} = 1 Distortionless"), lang), size=9.5, fill=ACCENT_GREEN, weight=600, anchor="middle")

    canvas.rect(a3x + mc_w + mc_gap, mc_y, mc_w, 72.0, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.0, rx=4.5)
    canvas.text(a3x + mc_w + mc_gap + mc_w / 2.0, mc_y + 15.0, pick_text(T("端射干扰 (Endfire)", "Endfire Interferer"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(a3x + mc_w + mc_gap + mc_w / 2.0, mc_y + 36.0, "a_{i} = [1, -1]", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(a3x + mc_w + mc_gap + mc_w / 2.0, mc_y + 56.0, pick_text(T("w^{H}a_{i} = 0 精确零陷", "w^{H}a_{i} = 0 Exact Null"), lang), size=9.5, fill=ACCENT_RED, weight=600, anchor="middle")

    canvas.text(
        a3x + a3w / 2.0,
        mc_y + 92.0,
        pick_text(
            T("d = λ/2 线性 MVDR 零正交伪影（白噪降 3 dB，噪功 0.05）", "d = λ/2 linear MVDR: 0 artifact (-3 dB noise, var=0.05)"),
            lang,
        ),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # ── PANEL B (Center): AmbiX FOA SO(3) + <=5 ms Comb Wall + Semantic Hearing ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. FOA SO(3) 守恒、≤5 ms 墙与双耳掩码", "B. FOA SO(3), <=5 ms & Binaural Mask"), lang),
        role="backbone",
        badge="AmbiX / ≤5 ms",
        lang=lang,
    )

    # B1: AmbiX FOA [W, Y, Z, X] SO(3) Rotation Energy Conservation
    b1_h = 196.0
    b1x, b1y, b1w, _ = _draw_panel_card(
        canvas,
        bx,
        by,
        bw,
        b1_h,
        pick_text(T("B1. AmbiX FOA [W,Y,Z,X] SO(3) 守恒", "B1. AmbiX FOA [W,Y,Z,X] SO(3)"), lang),
        role="backbone",
        badge="ACN / SN3D",
        lang=lang,
        header_h=24.0,
    )
    canvas.rect(b1x, b1y + 2.0, b1w, 30.0, fill=st_bb["fill"], stroke=st_bb["stroke"], stroke_width=1.0, rx=4.0)
    canvas.text(b1x + b1w / 2.0, b1y + 17.0, "D_{AmbiX}(R) = block_diag(1, P R_{xyz} P^{T})", size=9.5, fill=st_bb["text"], weight=700, anchor="middle", mono=True)

    foa_rows = [
        ("output", T("全向压力 W", "Omni W"), T("任意三维转头纹丝不动 (err=0)", "Strictly invariant (err=0)")),
        ("encode", T("总/帧能量 E", "Energy E"), T("正交旋转能量严格守恒 (<4e-15)", "Exact conservation (<4e-15)")),
        ("backbone", T("声强矢量 I_{xyz}", "Intensity I"), T("随 R 严格 SO(3) 等变 (≈1e-17)", "Exact SO(3) equivariant (<1e-16)")),
    ]
    for idx, (frl, ft, fd) in enumerate(foa_rows):
        fy_i = b1y + 40.0 + idx * 34.0
        st_f = role_style(frl)
        canvas.rect(b1x, fy_i, b1w, 28.0, fill=st_f["tint"], stroke=st_f["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(b1x + 8.0, fy_i + 14.0, pick_text(ft, lang), size=9.5, fill=st_f["text"], weight=700)
        canvas.text(b1x + b1w - 8.0, fy_i + 14.0, pick_text(fd, lang), size=9.5, fill=PALETTE["ink_2"], anchor="end")

    canvas.text(
        b1x + b1w / 2.0,
        b1y + 150.0,
        pick_text(T("严禁混缩单声道（致 ||I_{a}||=0 塌缩）；高频胶囊混叠 >4-5 kHz", "Never downmix to mono (||I_{a}||->0); capsule aliasing >4-5 kHz"), lang),
        size=9.5,
        fill=ACCENT_RED,
        weight=600,
        anchor="middle",
    )

    # B2: Open-Fit Hearing Aid <= 5 ms Comb-Filter Wall
    b2_y = by + b1_h + 10.0
    b2_h = 178.0
    b2x, b2y, b2w, _ = _draw_panel_card(
        canvas,
        bx,
        b2_y,
        bw,
        b2_h,
        pick_text(T("B2. 开放式助听器 ≤ 5 ms 梳状滤波墙", "B2. Open-Fit <= 5 ms Comb Wall"), lang),
        role="decode",
        badge="Δf = 1/τ_{p}",
        lang=lang,
        header_h=24.0,
    )
    # Mini comb response comparison: labels strictly above each waveform band
    cb_x0, cb_y0 = b2x + 8.0, b2y + 2.0
    cb_w, cb_h = b2w - 16.0, 96.0
    canvas.rect(cb_x0, cb_y0, cb_w, cb_h, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.5)
    # Upper green band: label at +11, wave in [+22..+42]
    canvas.text(cb_x0 + 10.0, cb_y0 + 11.0, pick_text(T("2 ms: 7 道凹口 (Δf=500 Hz, 通透)", "2 ms: 7 notches (Δf=500 Hz, clean)"), lang), size=9.5, fill=ACCENT_GREEN, weight=700)
    pts_2ms = []
    for k in range(61):
        u = k / 60.0
        sx = cb_x0 + 8.0 + u * (cb_w - 16.0)
        val = abs(math.cos(math.pi * u * 3.5))
        sy = cb_y0 + 42.0 - val * 18.0
        pts_2ms.append((sx, sy))
    canvas.path(_polyline_path(pts_2ms), fill="none", stroke=ACCENT_GREEN, stroke_width=1.7)

    # Lower red band: label at +56, wave in [+67..+89]
    canvas.text(cb_x0 + 10.0, cb_y0 + 56.0, pick_text(T("12 ms: 44 道凹口 (Δf=83.3 Hz, 铁罐染色)", "12 ms: 44 notches (Δf=83.3 Hz, tinny)"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    pts_12ms = []
    for k in range(121):
        u = k / 120.0
        sx = cb_x0 + 8.0 + u * (cb_w - 16.0)
        val = abs(math.cos(math.pi * u * 18.0))
        sy = cb_y0 + 89.0 - val * 18.0
        pts_12ms.append((sx, sy))
    canvas.path(_polyline_path(pts_12ms), fill="none", stroke=ACCENT_RED, stroke_width=1.3)

    comb_note = wrap_text_lang(
        T(
            "直达漏声与晚到处理声耳道相干抵消；直通路径须严守 <= 5 ms（目标 2.0 ms），语义理解放旁路。",
            "Direct leak interferes with delayed sound; pass-through stays <= 5 ms (target 2.0 ms), semantics on sidecar.",
        ),
        b2w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b2x, cb_y0 + cb_h + 7.0, comb_note[:2], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # B3: Semantic Hearing Shared Real Binaural Mask
    b3_y = b2_y + b2_h + 10.0
    b3_h = main_h - (b3_y - y) - 10.0
    b3x, b3y, b3w, _ = _draw_panel_card(
        canvas,
        bx,
        b3_y,
        bw,
        b3_h,
        pick_text(T("B3. Semantic Hearing 共享实数掩码", "B3. Semantic Hearing Shared Mask"), lang),
        role="output",
        badge="ΔILD=ΔIPD=0",
        lang=lang,
        header_h=24.0,
    )
    # Visual flow: (S_L, S_R) -> Shared M[k,l] in [0,1] -> M*S_L, M*S_R
    sh_w = (b3w - 2 * 14.0) / 3.0
    sh_boxes = [
        ("input", "(S_{L}, S_{R})", T("双耳复谱", "Binaural STFT")),
        ("encode", "M_{shared}∈[0,1]", T("同份非负实掩码", "1 Real Mask")),
        ("output", "(M·S_{L}, M·S_{R})", "ΔILD=0, ΔIPD=0"),
    ]
    for idx, (srl, st1, st2) in enumerate(sh_boxes):
        sx_i = b3x + idx * (sh_w + 14.0)
        st_s = role_style(srl)
        canvas.rect(sx_i, b3y + 4.0, sh_w, 48.0, fill=st_s["fill"], stroke=st_s["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(sx_i + sh_w / 2.0, b3y + 19.0, st1, size=9.5, fill=st_s["text"], weight=700, anchor="middle", mono=True)
        canvas.text(sx_i + sh_w / 2.0, b3y + 38.0, pick_text(st2, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 2:
            canvas.line(sx_i + sh_w + 1.0, b3y + 28.0, sx_i + sh_w + 13.0, b3y + 28.0, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="arch-data")

    sh_note = wrap_text_lang(
        T(
            "自然语言选声源时左右耳同乘 M_{shared}[k,ℓ]，传递函数比中掩码精确约去，双耳声像方位零漂移。",
            "Multiplying both ears by one real M_{shared}[k,ℓ] cancels M in ITF ratio, locking spatial cues with zero ILD/IPD drift.",
        ),
        b3w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b3x, b3y + 62.0, sh_note[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL C (Right): Case-09 Embodied Closed-Loop Dual Anchor ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. Case-09 具身双锚与急停盲区", "C. Case-09 Embodied Dual Anchor"), lang),
        role="output",
        badge="Case-09",
        lang=lang,
    )

    # C1: Anchor 1 — Digital Avatar ITU-R [-125, +45] ms & 120 ms Raised-Cosine Damping
    c1_h = 240.0
    c1x, c1y, c1w, _ = _draw_panel_card(
        canvas,
        cx,
        cy,
        cw,
        c1_h,
        pick_text(T("C1. 锚点 1：数字人锁相与 120 ms 阻尼", "C1. Anchor 1: Avatar Sync & 120 ms Ramp"), lang),
        role="encode",
        badge="K=3 C¹ Ramp",
        lang=lang,
        header_h=24.0,
    )
    # ITU-R & EBU R37 sync summary pill
    canvas.rect(c1x, c1y + 2.0, c1w, 34.0, fill=st_enc["tint"], stroke=st_enc["stroke"], stroke_width=0.95, rx=4.0)
    canvas.text(
        c1x + c1w / 2.0,
        c1y + 13.0,
        pick_text(T("ITU-R BT.1359 [-125, +45] ms | EBU R37 [-60, +40] ms", "ITU-R [-125, +45] ms | EBU R37 [-60, +40] ms"), lang),
        size=9.5,
        fill=st_enc["text"],
        weight=700,
        anchor="middle",
    )
    canvas.text(
        c1x + c1w / 2.0,
        c1y + 27.0,
        pick_text(T("3DGS 90Hz (28 ms) 达标 vs 2D 扩散 (380 ms) 失锁", "3DGS 90Hz (28 ms) OK vs 2D Diff (380 ms) desync"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # 120 ms raised-cosine mouth closure curve (0.80 -> 0.68 -> 0.40 -> 0.12 -> 0.00)
    rc_x0, rc_y0 = c1x + 34.0, c1y + 46.0
    rc_w, rc_h = c1w - 46.0, 102.0
    canvas.rect(rc_x0, rc_y0, rc_w, rc_h, fill="#FAF8F3", stroke="#D6D0C4", stroke_width=0.9, rx=3.5)
    canvas.text(rc_x0 - 5.0, rc_y0 + 14.0, "0.80", size=9.5, fill=PALETTE["ink"], weight=700, anchor="end", mono=True)
    canvas.text(rc_x0 - 5.0, rc_y0 + rc_h - 12.0, "0.00", size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)

    # Hard-drop step (red dashed) vs smooth raised-cosine (green solid)
    rc_pts = []
    for k in range(25):
        u = k / 24.0
        sx = rc_x0 + 8.0 + u * (rc_w - 16.0)
        w_u = 0.5 * (1.0 - math.cos(math.pi * u))
        mouth = 0.80 * (1.0 - w_u)
        sy = rc_y0 + (rc_h - 12.0) - (mouth / 0.85) * (rc_h - 24.0)
        rc_pts.append((sx, sy))
    # Hard drop reference
    hd_pts = [
        (rc_x0 + 8.0, rc_y0 + (rc_h - 12.0) - (0.80 / 0.85) * (rc_h - 24.0)),
        (rc_x0 + 8.0 + 0.12 * (rc_w - 16.0), rc_y0 + (rc_h - 12.0) - (0.80 / 0.85) * (rc_h - 24.0)),
        (rc_x0 + 8.0 + 0.12 * (rc_w - 16.0), rc_y0 + rc_h - 12.0),
        (rc_x0 + rc_w - 8.0, rc_y0 + rc_h - 12.0),
    ]
    canvas.path(_polyline_path(hd_pts), fill="none", stroke=ACCENT_RED, stroke_width=1.4, dash="4,2")
    canvas.path(_polyline_path(rc_pts), fill="none", stroke=ACCENT_GREEN, stroke_width=2.1)
    # Mark K=3 transition dots at u=0.25, 0.50, 0.75
    for u_k, val_k in ((0.25, "0.68"), (0.50, "0.40"), (0.75, "0.12")):
        sx = rc_x0 + 8.0 + u_k * (rc_w - 16.0)
        w_u = 0.5 * (1.0 - math.cos(math.pi * u_k))
        mouth = 0.80 * (1.0 - w_u)
        sy = rc_y0 + (rc_h - 12.0) - (mouth / 0.85) * (rc_h - 24.0)
        canvas.circle(sx, sy, 2.8, fill=ACCENT_GREEN, stroke="#FFFFFF", stroke_width=0.7)

    canvas.text(rc_x0 + rc_w * 0.68, rc_y0 + 18.0, pick_text(T("120 ms 升余弦收口", "120 ms Raised-Cos"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(rc_x0 + rc_w * 0.34, rc_y0 + rc_h - 22.0, pick_text(T("硬丢抽搐", "Hard-Drop"), lang), size=9.5, fill=ACCENT_RED, weight=600, anchor="middle")
    canvas.text(rc_x0 + 8.0, rc_y0 + rc_h + 12.0, "0 ms", size=9.5, fill=PALETTE["ink_2"], anchor="start", mono=True)
    canvas.text(rc_x0 + rc_w / 2.0, rc_y0 + rc_h + 12.0, "60 ms", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(rc_x0 + rc_w - 8.0, rc_y0 + rc_h + 12.0, "120 ms", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)

    canvas.text(
        c1x + c1w / 2.0,
        rc_y0 + rc_h + 32.0,
        pick_text(T("w(u)=0.5(1-cos πu): 0.80→0.68→0.40→0.12→0.00 起止零速", "w(u)=0.5(1-cos πu): 0.80->0.68->0.40->0.12->0 smooth stop"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # C2: Anchor 2 — Robotic Arm Action-Chunk Open-Loop Blind Zone & Contact Acoustics
    c2_y = cy + c1_h + 10.0
    c2_h = main_h - (c2_y - y) - 10.0
    c2x, c2y, c2w, _ = _draw_panel_card(
        canvas,
        cx,
        c2_y,
        cw,
        c2_h,
        pick_text(T("C2. 锚点 2：机械臂急停盲区与声学峰度", "C2. Anchor 2: Robot E-Stop & Kurtosis"), lang),
        role="accent_red",
        badge="4.73 vs 50.93 cm",
        lang=lang,
        header_h=24.0,
    )

    # Horizontal stopping distance bar comparison against 15 cm clearance line
    st_bar_y = c2y + 8.0
    max_cm = 56.0
    bar_w_avail = c2w - 10.0
    x_redline = c2x + (15.0 / max_cm) * bar_w_avail

    # Row 1: Local hardware bypass (65 ms / 4.73 cm)
    canvas.text(c2x, st_bar_y + 8.0, pick_text(T("本地硬件急停旁路 (65 ms)", "Local Hardware Bypass (65 ms)"), lang), size=9.5, fill=st_out["text"], weight=700)
    w_loc = max(18.0, (4.73 / max_cm) * bar_w_avail)
    canvas.rect(c2x, st_bar_y + 18.0, w_loc, 20.0, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.15, rx=3.5)
    # Place label strictly to the right of the 15 cm redline so vertical dash never crosses text
    loc_lbl_x = max(c2x + w_loc + 8.0, x_redline + 8.0)
    canvas.text(loc_lbl_x, st_bar_y + 28.0, pick_text(T("4.73 cm（安全余量 10.3 cm）", "4.73 cm (10.3 cm margin)"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start")

    # Row 2: Cloud + Full Action Chunk (1,385 ms / 50.93 cm)
    r2_y = st_bar_y + 52.0
    canvas.text(c2x, r2_y + 8.0, pick_text(T("云端 + 满动作块开环盲区 (1,385 ms)", "Cloud + Full Action Chunk (1,385 ms)"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    w_cld = (50.93 / max_cm) * bar_w_avail
    canvas.rect(c2x, r2_y + 18.0, w_cld, 20.0, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=1.15, rx=3.5)
    # Center text in the overshoot segment strictly to the right of x_redline
    canvas.text((x_redline + c2x + w_cld) / 2.0, r2_y + 28.0, pick_text(T("50.93 cm（冲出 35.9 cm）", "50.93 cm (+35.9 cm)"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # 15 cm safety line drawn cleanly without crossing any label text
    canvas.line(x_redline, st_bar_y + 18.0, x_redline, st_bar_y + 39.0, stroke=ACCENT_RED, stroke_width=1.2, dash="3,2")
    canvas.line(x_redline, r2_y + 18.0, x_redline, r2_y + 42.0, stroke=ACCENT_RED, stroke_width=1.2, dash="3,2")
    canvas.text(x_redline + 4.0, r2_y + 53.0, pick_text(T("↑ 15 cm 红线｜E19-10 慢速标定 (0.35 m/s)", "↑ 15 cm line | E19-10 slow (0.35 m/s)"), lang), size=9.5, fill=ACCENT_RED, weight=600)

    # Contact Acoustics Kurtosis Card (10.4 vs Gaussian 3.0)
    kt_y = r2_y + 68.0
    canvas.rect(c2x, kt_y, c2w, 126.0, fill=st_dec["tint"], stroke=st_dec["stroke"], stroke_width=1.1, rx=5.5)
    canvas.text(c2x + 8.0, kt_y + 15.0, pick_text(T("接触声学瞬态探针：卡扣咬合峰度 10.4", "Contact Acoustics Probe: Snap Kurtosis 10.4"), lang), size=9.6, fill=st_dec["text"], weight=700)

    # Mini bar compare: Gaussian 3.0 vs Elastic Snap 10.4
    kb_x = c2x + 8.0
    kb_max = c2w - 132.0
    canvas.rect(kb_x, kt_y + 28.0, (3.0 / 11.0) * kb_max, 14.0, fill="#D8D2C6", stroke="#9E9689", stroke_width=0.9, rx=2.5)
    canvas.text(kb_x + (3.0 / 11.0) * kb_max + 6.0, kt_y + 35.0, pick_text(T("平稳高斯基准 3.0", "Gaussian Base 3.0"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="start")
    canvas.rect(kb_x, kt_y + 48.0, (10.4 / 11.0) * kb_max, 14.0, fill=st_dec["fill"], stroke=st_dec["stroke"], stroke_width=1.05, rx=2.5)
    canvas.text(kb_x + (10.4 / 11.0) * kb_max + 6.0, kt_y + 55.0, pick_text(T("10 ms 撞击 10.4", "10 ms Snap 10.4"), lang), size=9.5, fill=st_dec["text"], weight=700, anchor="start")

    kt_lines = wrap_text_lang(
        T(
            "瞬态弹性撞击（10 ms 脉冲）以 10.4 高峰度穿透稳态噪声，与本地硬件急停旁路共同构成毫秒级具身触听安全闭环。",
            "A 10 ms elastic snap spikes kurtosis to 10.4 above noise, pairing with hardware e-stop bypass for millisecond embodied safety.",
        ),
        c2w - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(c2x + 8.0, kt_y + 72.0, kt_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae.svg", build_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae),
    ("svg_v3_v6_02_discrete_diff_vrpo_bd3lm.svg", build_v3_v6_02_discrete_diff_vrpo_bd3lm),
    ("svg_v3_v6_03_music_v2a_sam_audio_464d.svg", build_v3_v6_03_music_v2a_sam_audio_464d),
    ("svg_v3_v6_04_spatial_mvdr_foa_embodied_estop.svg", build_v3_v6_04_spatial_mvdr_foa_embodied_estop),
]
