#!/usr/bin/env python3
"""Native bilingual system architecture SVG renderer (Module 05: Serving, Safety & Frontiers).

Renders six publication-grade native bilingual (zh / en) system architecture SVGs
at fixed canvas width W = 1140.0 px using the unified 5-role + 3-line visual grammar
from ``scripts.svg_kit.arch_primitives``:

  1. ARCH-25  svg_arch_ch14_serving_vllm_sglang_voxserve.svg   (Vol.1 Ch14 §14.2)
  2. ARCH-26  svg_arch_ch16_deepfake_tfl_watermark_stack.svg   (Vol.1 Ch16 §16.2)
  3. ARCH-27  svg_arch_ch17_continuous_diffusion_full_map.svg  (Vol.2 Ch17 §17.2)
  4. ARCH-28  svg_arch_ch18_spatial_array_aut_hearing_aid.svg  (Vol.2 Ch18 §18.1)
  5. ARCH-29  svg_arch_ch19_avatar_vgui_audiovla_systems.svg   (Vol.2 Ch19 §19.2)
  6. ARCH-30  svg_arch_ch20_bci_sparc_bio_industrial.svg       (Vol.2 Ch20 §20.1)

Exports ``SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]]``.
"""
from __future__ import annotations

from typing import Callable, Sequence

from .arch_primitives import (
    ACCENT_GREEN,
    ACCENT_RED,
    ARCH_PALETTE,
    DEFAULT_ARCH_WIDTH,
    MIN_LABEL_FONT_SIZE,
    ArchSvgCanvas,
    BilingualText,
    T,
    _estimate_footer_height,
    _estimate_header_height,
    _estimate_legend_height,
    draw_arch_legend_bar,
    draw_bus_arrow,
    measure_text,
    pick_text,
    role_style,
    wrap_text_lang,
)
from .layouts import PALETTE

W: float = DEFAULT_ARCH_WIDTH
PAD_X: float = 18.0
AVAIL_W: float = W - 2.0 * PAD_X


# ---------------------------------------------------------------------------
# Compact Layout Helpers (Dynamic Per-Language Measurement + Generous Padding)
# ---------------------------------------------------------------------------

def _safe_badge(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    text: BilingualText,
    *,
    role: str = "encode",
    lang: str = "zh",
    font_size: float = 9.6,
    anchor: str = "middle",
    mono: bool = True,
    max_width: float | None = None,
) -> tuple[float, float, float, float]:
    """Draw a semantic badge with generous padding to guarantee 0 rectOverflows."""
    s = pick_text(text, lang)
    fs = max(float(font_size), MIN_LABEL_FONT_SIZE)
    st = role_style(role)
    tw = measure_text(s, lang, font_size=fs, mono=mono, bold=True)
    if max_width is not None and tw + 16.0 > max_width and max_width >= 56.0:
        lines = wrap_text_lang(s, max_width - 14.0, lang, font_size=fs, mono=mono, bold=True)
    else:
        lines = [s]
    lw = max((measure_text(ln, lang, font_size=fs, mono=mono, bold=True) for ln in lines), default=tw)
    bw = lw + 16.0
    if max_width is not None:
        bw = min(max_width, max(bw, lw + 12.0))
    if len(lines) == 1:
        bh = fs + 9.0
    else:
        bh = len(lines) * (fs * 1.28) + 8.0
    if anchor == "middle":
        bx = x - bw / 2.0
    elif anchor == "end":
        bx = x - bw
    else:
        bx = x
    by = y - bh / 2.0
    canvas.rect(bx, by, bw, bh, fill=st["fill"], stroke=st["stroke"], stroke_width=1.05, rx=4.2)
    if len(lines) == 1:
        canvas.text(bx + bw / 2.0, y, lines[0], size=fs, fill=st["text"], weight=700, anchor="middle", mono=mono)
    else:
        canvas.multiline_text(
            bx + bw / 2.0,
            y,
            lines,
            size=fs,
            line_height=1.28,
            fill=st["text"],
            weight=700,
            anchor="middle",
            mono=mono,
            v_align="middle",
        )
    return (bx, by, bw, bh)


def _plan_card(
    title: BilingualText,
    lines: Sequence[BilingualText],
    width: float,
    lang: str,
    *,
    badge: BilingualText | None = None,
    title_size: float = 11.0,
    body_size: float = 10.5,
    mono_lines: bool = False,
    badge_mono: bool = True,
) -> dict[str, object]:
    """Pre-wrap card title, body lines, and optional badge to obtain exact height."""
    inner_w = max(56.0, width - 18.0)
    t_lines = wrap_text_lang(title, inner_w, lang, font_size=title_size, bold=True) or [pick_text(title, lang)]
    head_h = max(23.0, len(t_lines) * (title_size * 1.28) + 8.0)

    flat_body: list[str] = []
    for ln in lines:
        wls = wrap_text_lang(ln, inner_w, lang, font_size=body_size, mono=mono_lines)
        if wls:
            flat_body.extend(wls)

    line_h = 1.40
    if flat_body:
        body_h = body_size + (len(flat_body) - 1) * (body_size * line_h) + 3.0
    else:
        body_h = 0.0

    badge_h = 0.0
    if badge is not None:
        s = pick_text(badge, lang)
        tw = measure_text(s, lang, font_size=9.6, mono=badge_mono, bold=True)
        if tw + 16.0 > inner_w and inner_w >= 56.0:
            bl = wrap_text_lang(s, inner_w - 14.0, lang, font_size=9.6, mono=badge_mono, bold=True)
            badge_h = len(bl) * (9.6 * 1.28) + 12.0
        else:
            badge_h = 22.0

    pad_top = 6.5 if flat_body else 3.0
    pad_mid = 6.0 if (flat_body and badge is not None) else 0.0
    pad_bot = 6.5
    total_h = max(46.0, head_h + pad_top + body_h + pad_mid + badge_h + pad_bot)
    return {
        "t_lines": t_lines,
        "head_h": head_h,
        "flat_body": flat_body,
        "line_h": line_h,
        "body_h": body_h,
        "badge_h": badge_h,
        "height": total_h,
        "title_size": title_size,
        "body_size": body_size,
        "mono_lines": mono_lines,
        "badge_mono": badge_mono,
    }


def _draw_card(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    plan: dict[str, object],
    *,
    role: str = "encode",
    badge: BilingualText | None = None,
    badge_role: str | None = None,
    lang: str = "zh",
    dashed: bool = False,
    fill_bg: str = PALETTE["surface"],
    stroke_width: float = 1.35,
) -> tuple[float, float, float, float]:
    """Draw a semantic architecture card from a pre-measured plan."""
    st = role_style(role)
    head_h = float(plan["head_h"])
    t_lines: list[str] = plan["t_lines"]  # type: ignore[assignment]
    flat_body: list[str] = plan["flat_body"]  # type: ignore[assignment]
    line_h = float(plan["line_h"])
    title_size = float(plan["title_size"])
    body_size = float(plan["body_size"])
    mono_lines = bool(plan["mono_lines"])
    badge_mono = bool(plan["badge_mono"])
    badge_h = float(plan["badge_h"])

    canvas.rect(
        x,
        y,
        w,
        h,
        fill=fill_bg,
        stroke=st["stroke"],
        stroke_width=stroke_width,
        rx=6.5,
        dash="5,3" if dashed else "",
    )
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, head_h, fill=st["fill"], stroke="none", rx=5.5)
    if head_h > 10.0:
        canvas.rect(x + 1.0, y + head_h - 4.5, w - 2.0, 5.5, fill=st["fill"], stroke="none")
    canvas.line(x + 1.0, y + head_h + 1.0, x + w - 1.0, y + head_h + 1.0, stroke=st["border_soft"], stroke_width=0.9)

    canvas.multiline_text(
        x + w / 2.0,
        y + 1.0 + head_h / 2.0,
        t_lines,
        size=title_size,
        line_height=1.28,
        fill=st["text"],
        weight=700,
        anchor="middle",
        v_align="middle",
    )

    if flat_body:
        canvas.multiline_text(
            x + 9.0,
            y + head_h + 7.5,
            flat_body,
            size=body_size,
            line_height=line_h,
            fill=PALETTE["ink_2"],
            anchor="start",
            mono=mono_lines,
            v_align="top",
        )

    if badge is not None:
        by_c = y + h - badge_h / 2.0 - 4.5
        _safe_badge(
            canvas,
            x + w / 2.0,
            by_c,
            badge,
            role=badge_role or role,
            lang=lang,
            font_size=9.6,
            anchor="middle",
            mono=badge_mono,
            max_width=w - 14.0,
        )

    return (x, y, x + w, y + h)


def _draw_panel_container(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: BilingualText,
    *,
    role: str = "backbone",
    lang: str = "zh",
    right_badge: BilingualText | None = None,
    right_badge_role: str | None = None,
    dashed: bool = False,
) -> float:
    """Draw a top-banded section container and return the inner top y coordinate."""
    st = role_style(role)
    canvas.rect(
        x,
        y,
        w,
        h,
        fill=st["tint"],
        stroke=st["stroke"],
        stroke_width=1.25,
        rx=8.0,
        dash="6,3.5" if dashed else "",
    )
    band_h = 24.0
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, band_h, fill=st["header_bg"], stroke="none", rx=7.0)
    canvas.rect(x + 1.0, y + band_h - 5.0, w - 2.0, 6.0, fill=st["header_bg"], stroke="none")
    canvas.line(x + 1.0, y + band_h + 1.0, x + w - 1.0, y + band_h + 1.0, stroke=st["border_soft"], stroke_width=0.9)
    canvas.rect(x, y, 4.5, band_h + 1.0, fill=st["stroke"], stroke="none", rx=2.0)

    canvas.text(
        x + 12.0,
        y + 1.0 + band_h / 2.0,
        pick_text(title, lang),
        size=11.0,
        fill=st["text"],
        weight=700,
        anchor="start",
    )
    if right_badge is not None:
        _safe_badge(
            canvas,
            x + w - 10.0,
            y + 1.0 + band_h / 2.0,
            right_badge,
            role=right_badge_role or role,
            lang=lang,
            font_size=9.6,
            anchor="end",
            mono=True,
        )
    return y + band_h + 8.0


def _draw_inline_arrow(
    canvas: ArchSvgCanvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    kind: str = "data",
    label: BilingualText | None = None,
    lang: str = "zh",
    label_dy: float = -12.0,
    mono_label: bool = False,
) -> None:
    """Draw a straight bus arrow with an optional centered pill label offset cleanly above/below."""
    draw_bus_arrow(canvas, x1, y1, x2, y2, kind=kind, routing="straight", lang=lang)
    if label is not None:
        mx = (x1 + x2) / 2.0
        my = (y1 + y2) / 2.0 + label_dy
        s = pick_text(label, lang)
        fs = 9.6
        tw = measure_text(s, lang, font_size=fs, mono=mono_label, bold=True)
        bw = tw + 12.0
        bh = fs + 7.5
        if kind == "interrupt":
            bg, st_c, fg = "#FCECEB", ACCENT_RED, "#821810"
        elif kind == "control":
            bg, st_c, fg = "#E7F4EE", ACCENT_GREEN, "#134A31"
        else:
            bg, st_c, fg = PALETTE["surface"], PALETTE["line_strong"], PALETTE["ink"]
        canvas.rect(mx - bw / 2.0, my - bh / 2.0, bw, bh, fill=bg, stroke=st_c, stroke_width=0.9, rx=4.0)
        canvas.text(mx, my, s, size=fs, fill=fg, weight=700, anchor="middle", mono=mono_label)


# ---------------------------------------------------------------------------
# ARCH-25: Ch14 §14.2 Cloud Omni Streaming Serving Dual-Paradigm Architecture
# Target limits: H_zh <= 580, H_en <= 680
# ---------------------------------------------------------------------------

def build_arch25_serving(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "云端全模态流式 Serving 双范式：跨卡三池隔离 vs. VoxServe 单卡 132 SM 切分",
        "Cloud Omni Streaming Serving: Multi-GPU Three-Pool Disaggregation vs. VoxServe 132-SM Partitioning",
    )
    subtitle = T(
        "对标 TTFA <= 200 ms p99 尾延迟红线：跨卡消除长音频队头阻塞，单卡 CUDA Green Contexts 压低尾抖动",
        "Hitting the TTFA <= 200 ms p99 SLO: cross-GPU pool isolation removes HoL blocking; single-GPU SM slicing tames tail jitter",
    )
    footer = T(
        "选型红线：百亿级多机高并发选 vLLM-Omni / SGLang-Omni 三池解耦与控数分离；1B–7B 单卡严守 200 ms SLO 选 VoxServe 100/32 SM 切分；验收只认首帧可播 PCM（防 14 ms WAV 头骗局）。",
        "Rule: choose vLLM-Omni/SGLang-Omni three-pool disaggregation for large multi-GPU fleets; choose VoxServe 100/32-SM slicing for 1B-7B single-GPU 200 ms SLOs; always measure playable PCM TTFA (not 14 ms WAV headers).",
    )

    # Top panel cards (4 cards across AVAIL_W - 24)
    in_w = AVAIL_W - 24.0
    gap_top = 34.0
    w_top = [195.0, 222.0, 278.0, in_w - 195.0 - 222.0 - 278.0 - 3.0 * gap_top]
    top_cards_spec = [
        (
            "input",
            T("接入与 Chunked Prefill", "Ingress & Chunked Prefill"),
            [
                T("长音频切微块交替调度", "Micro-chunk long audio prefill"),
                T("破除解码队头阻塞 (HoL)", "Breaks decode HoL blocking"),
            ],
            T("双工路由 / SHM", "Duplex / SHM"),
        ),
        (
            "encode",
            T("池 1 · Encoder 副本池", "Pool 1: Encoder Replicas"),
            [
                T("AuT / Whisper 连续听觉编码", "AuT / Whisper audio encoding"),
                T("异步批处理与特征压缩", "Async batching & downsampling"),
            ],
            T("特征直传 NCCL/RDMA", "RDMA / NCCL"),
        ),
        (
            "backbone",
            T("池 2 · Thinker 推理池", "Pool 2: Thinker LLM Pool"),
            [
                T("PagedAttention + Radix 前缀复用", "PagedAttention + Radix prefix reuse"),
                T("SGLang 控数分离 + 抢话回滚", "SGLang ctrl/data split + rollback"),
            ],
            T("vLLM / SGLang / TRT-LLM", "vLLM / SGLang / TRT-LLM"),
        ),
        (
            "decode",
            T("池 3 · Talker + Vocoder 池", "Pool 3: Talker + Vocoder"),
            [
                T("流式声学码 + Code2Wav", "Streaming tokens + Code2Wav"),
                T("严守 FP16/FP32 防嗡鸣", "FP16/FP32 vocoder (no buzz)"),
            ],
            T("首帧 PCM 输出", "First PCM Out"),
        ),
    ]
    top_plans = [
        _plan_card(t, ls, w, lang, badge=b)
        for (_, t, ls, b), w in zip(top_cards_spec, w_top)
    ]
    top_card_h = max(float(p["height"]) for p in top_plans)
    # Extra space under Thinker/Talker for red interrupt rollback line
    top_panel_h = 24.0 + 10.0 + top_card_h + 26.0

    # Bottom panel: VoxServe single-GPU H100 (132 SM) 3-lane hardware partition + right throughput box
    vox_left_w = 180.0
    vox_right_w = 246.0
    vox_gap = 26.0
    vox_mid_w = in_w - vox_left_w - vox_right_w - 2.0 * vox_gap

    p_vox_in = _plan_card(
        T("单卡零拷贝入队", "Zero-Copy Ingress"),
        [
            T("统一请求环缓冲", "Unified ring buffer"),
            T("首包急件优先标记", "First-chunk priority tag"),
        ],
        vox_left_w,
        lang,
        badge=T("1x H100 80GB", "1x H100 80GB"),
    )
    # Inside H100 box: 3 horizontal lanes (LM 100 SMs, Codec 32 SMs, Emergency 132 SMs)
    lane_txt_w = vox_mid_w - 146.0
    l1_lines = wrap_text_lang(
        T("LM 常规推理车道：持续批处理 Prefill/Decode，不与声码争抢算力", "LM lane: continuous Prefill/Decode isolated from vocoder bursts"),
        lane_txt_w,
        lang,
        font_size=10.5,
    )
    l2_lines = wrap_text_lang(
        T("后台 Codec 车道：流式声码并行解码，零拷贝读取共享显存块", "Background Codec lane: parallel vocoding via zero-copy VRAM blocks"),
        lane_txt_w,
        lang,
        font_size=10.5,
    )
    l3_lines = wrap_text_lang(
        T("全卡紧急抢占车道：临近 TTFA 红线瞬时借满 132 SM 抢发首帧", "Full-GPU emergency lane: borrows all 132 SMs to rescue near-SLO TTFA"),
        lane_txt_w,
        lang,
        font_size=10.5,
    )
    l1_h = max(26.0, len(l1_lines) * 14.0 + 8.0)
    l2_h = max(26.0, len(l2_lines) * 14.0 + 8.0)
    l3_h = max(26.0, len(l3_lines) * 14.0 + 8.0)
    h100_inner_h = 22.0 + l1_h + 6.0 + l2_h + 6.0 + l3_h + 8.0

    p_vox_out = _plan_card(
        T("p99 吞吐与零卡顿实测", "p99 Goodput @ 200 ms"),
        [
            T("朴素串行：4 req/s", "Naive serial: 4 req/s"),
            T("通用引擎：10–12 req/s", "Generic engine: 10-12 req/s"),
            T("VoxServe：44 req/s (11x)", "VoxServe: 44 req/s (11x)"),
        ],
        vox_right_w,
        lang,
        badge=T("Qwen3-TTS-1.7B p99", "Qwen3-TTS-1.7B p99"),
    )
    vox_body_h = max(float(p_vox_in["height"]), h100_inner_h, float(p_vox_out["height"]))
    bot_panel_h = 24.0 + 10.0 + vox_body_h + 10.0

    # Budget bar height
    budget_h = 54.0 if lang == "zh" else 58.0

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + top_panel_h + 10.0 + bot_panel_h + 10.0 + budget_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    # --- Top Panel: Disaggregated 3-Pool ---
    y_in = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        top_panel_h,
        T("范式 A · 跨卡三池物理隔离（vLLM-Omni / SGLang-Omni / TRT-LLM）", "Paradigm A: Cross-GPU Three-Pool Disaggregation (vLLM-Omni / SGLang-Omni / TRT-LLM)"),
        role="backbone",
        lang=lang,
        right_badge=T("多机百亿并发 / 35–50 路 FP8", "Multi-GPU Fleet / 35-50 streams FP8"),
        right_badge_role="backbone",
    )
    cx = PAD_X + 12.0
    card_boxes: list[tuple[float, float, float, float]] = []
    for (role, _, _, bdg), plan, cw in zip(top_cards_spec, top_plans, w_top):
        box = _draw_card(canvas, cx, y_in, cw, top_card_h, plan, role=role, badge=bdg, lang=lang)
        card_boxes.append(box)
        cx += cw + gap_top

    for i in range(3):
        x1 = card_boxes[i][2] + 1.0
        x2 = card_boxes[i + 1][0] - 2.0
        my = y_in + top_card_h / 2.0
        draw_bus_arrow(canvas, x1, my, x2, my, kind="data", routing="straight", lang=lang)

    # Control / Interrupt return rail below Pool 2 <-> Pool 3
    y_rail = y_in + top_card_h + 13.0
    p2_cx = (card_boxes[2][0] + card_boxes[2][2]) / 2.0
    p3_cx = (card_boxes[3][0] + card_boxes[3][2]) / 2.0
    p0_cx = (card_boxes[0][0] + card_boxes[0][2]) / 2.0
    # Green control line: ingress -> Thinker (duplex affinity)
    draw_bus_arrow(
        canvas,
        p0_cx,
        card_boxes[0][3] + 1.0,
        p2_cx - 24.0,
        card_boxes[2][3] + 1.0,
        kind="control",
        routing="u_bottom",
        via_y=y_rail,
        lang=lang,
    )
    ctrl_lbl = pick_text(T("双工亲和与控制面调度", "Duplex affinity & control plane"), lang)
    cw_l = measure_text(ctrl_lbl, lang, font_size=9.5, bold=True) + 14.0
    ctrl_mx = (p0_cx + p2_cx - 24.0) / 2.0
    canvas.rect(ctrl_mx - cw_l / 2.0, y_rail - 8.5, cw_l, 17.0, fill="#E7F4EE", stroke=ACCENT_GREEN, stroke_width=0.9, rx=4.0)
    canvas.text(ctrl_mx, y_rail, ctrl_lbl, size=9.5, fill="#134A31", weight=700, anchor="middle")

    # Red interrupt line: Talker -> Thinker (barge-in rollback)
    draw_bus_arrow(
        canvas,
        p3_cx,
        card_boxes[3][3] + 1.0,
        p2_cx + 24.0,
        card_boxes[2][3] + 1.0,
        kind="interrupt",
        routing="u_bottom",
        via_y=y_rail,
        lang=lang,
    )
    int_lbl = pick_text(T("打断回滚与缓冲冲刷", "Barge-in rollback & flush"), lang)
    iw_l = measure_text(int_lbl, lang, font_size=9.5, bold=True) + 14.0
    int_mx = (p2_cx + 24.0 + p3_cx) / 2.0
    canvas.rect(int_mx - iw_l / 2.0, y_rail - 8.5, iw_l, 17.0, fill="#FCECEB", stroke=ACCENT_RED, stroke_width=0.9, rx=4.0)
    canvas.text(int_mx, y_rail, int_lbl, size=9.5, fill="#821810", weight=700, anchor="middle")

    y += top_panel_h + 10.0

    # --- Bottom Panel: VoxServe 132 SM ---
    y_vin = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        bot_panel_h,
        T("范式 B · VoxServe 单卡 H100 132 SM 空间切分与三车道抢占调度", "Paradigm B: VoxServe Single-GPU H100 132-SM Spatial Partitioning & 3-Lane Preemption"),
        role="encode",
        lang=lang,
        right_badge=T("CUDA Green Contexts / 零拷贝", "CUDA Green Contexts / Zero-Copy"),
        right_badge_role="encode",
    )
    vx0 = PAD_X + 12.0
    b_in = _draw_card(
        canvas,
        vx0,
        y_vin,
        vox_left_w,
        vox_body_h,
        p_vox_in,
        role="input",
        badge=T("1x H100 80GB", "1x H100 80GB"),
        lang=lang,
    )

    vx_mid = vx0 + vox_left_w + vox_gap
    canvas.rect(vx_mid, y_vin, vox_mid_w, vox_body_h, fill=PALETTE["surface"], stroke=ARCH_PALETTE["encode"]["stroke"], stroke_width=1.4, rx=7.0)
    canvas.rect(vx_mid + 1.0, y_vin + 1.0, vox_mid_w - 2.0, 20.0, fill=ARCH_PALETTE["encode"]["fill"], stroke="none", rx=6.0)
    canvas.text(
        vx_mid + vox_mid_w / 2.0,
        y_vin + 11.0,
        pick_text(T("单卡 H100 硬件 132 SM 空间隔离与零拷贝显存池", "Single H100 132-SM Spatial Lanes + Zero-Copy Shared VRAM"), lang),
        size=10.5,
        fill=ARCH_PALETTE["encode"]["text"],
        weight=700,
        anchor="middle",
    )

    ly_cur = y_vin + 25.0
    lane_specs = [
        ("backbone", T("LM 车道 (100 SM)", "LM Lane (100 SM)"), l1_lines, l1_h, False),
        ("decode", T("Codec 车道 (32 SM)", "Codec (32 SM)"), l2_lines, l2_h, False),
        ("accent_red", T("紧急抢占 (132 SM)", "Urgent (132 SM)"), l3_lines, l3_h, True),
    ]
    badge_col_w = 128.0
    for l_role, l_tag, l_txt, l_h, is_dash in lane_specs:
        lst = role_style(l_role)
        lx = vx_mid + 8.0
        lw = vox_mid_w - 16.0
        canvas.rect(lx, ly_cur, lw, l_h, fill=lst["tint"], stroke=lst["stroke"], stroke_width=1.15, rx=5.0, dash="5,3" if is_dash else "")
        canvas.rect(lx + 1.0, ly_cur + 1.0, badge_col_w, l_h - 2.0, fill=lst["fill"], stroke="none", rx=4.2)
        canvas.text(lx + 1.0 + badge_col_w / 2.0, ly_cur + l_h / 2.0, pick_text(l_tag, lang), size=9.6, fill=lst["text"], weight=700, anchor="middle", mono=True)
        canvas.multiline_text(
            lx + badge_col_w + 10.0,
            ly_cur + l_h / 2.0,
            l_txt,
            size=10.5,
            line_height=1.32,
            fill=PALETTE["ink_2"],
            anchor="start",
            v_align="middle",
        )
        ly_cur += l_h + 6.0

    vx_out = vx_mid + vox_mid_w + vox_gap
    b_out = _draw_card(
        canvas,
        vx_out,
        y_vin,
        vox_right_w,
        vox_body_h,
        p_vox_out,
        role="output",
        badge=T("Qwen3-TTS-1.7B p99", "Qwen3-TTS-1.7B p99"),
        lang=lang,
    )
    draw_bus_arrow(canvas, b_in[2] + 1.0, y_vin + vox_body_h / 2.0, vx_mid - 2.0, y_vin + vox_body_h / 2.0, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, vx_mid + vox_mid_w + 1.0, y_vin + vox_body_h / 2.0, b_out[0] - 2.0, y_vin + vox_body_h / 2.0, kind="data", routing="straight", lang=lang)

    y += bot_panel_h + 10.0

    # --- TTFA <= 200 ms Budget Distribution Bar ---
    canvas.rect(PAD_X, y, AVAIL_W, budget_h, fill=PALETTE["surface"], stroke=ACCENT_RED, stroke_width=1.2, rx=6.5)
    canvas.text(
        PAD_X + 12.0,
        y + 13.0,
        pick_text(T("端到端首帧音频延迟预算拆分（总红线 TTFA <= 200 ms，按首帧可播 PCM 计）", "End-to-End First-Audio Budget Breakdown (Hard SLO: TTFA <= 200 ms to Playable PCM)"), lang),
        size=10.5,
        fill="#821810",
        weight=700,
        anchor="start",
    )
    bar_x = PAD_X + 12.0
    bar_y = y + 24.0
    bar_w = AVAIL_W - 24.0
    bar_h = budget_h - 31.0
    segs = [
        (48, "input", T("接入/SFU 48 ms", "Ingress/SFU 48 ms")),
        (28, "encode", T("Encoder 28 ms", "Encoder 28 ms")),
        (38, "backbone", T("Thinker 38 ms", "Thinker 38 ms")),
        (50, "decode", T("Talker+Voc 50 ms", "Talker+Voc 50 ms")),
        (36, "output", T("网络/抖动缓冲 36 ms", "Net/JB 36 ms")),
    ]
    sx = bar_x
    for ms, srole, slbl in segs:
        sw = bar_w * (ms / 200.0)
        sst = role_style(srole)
        canvas.rect(sx, bar_y, sw - 2.0, bar_h, fill=sst["fill"], stroke=sst["stroke"], stroke_width=1.0, rx=4.0)
        canvas.text(sx + (sw - 2.0) / 2.0, bar_y + bar_h / 2.0, pick_text(slbl, lang), size=9.6, fill=sst["text"], weight=700, anchor="middle")
        sx += sw

    y += budget_h + 10.0
    y = draw_arch_legend_bar(canvas, y, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y, pad_x=PAD_X, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-26: Ch16 §16.2 Deepfake Detection, TFL & 3-Gen Watermark Stack
# Target limits: H_zh <= 560, H_en <= 650
# ---------------------------------------------------------------------------

def build_arch26_deepfake_watermark(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "音频鉴伪、局部篡改定位（TFL）与三代抗神经 Codec 水印闭环",
        "Audio Deepfake Detection, Frame-Level TFL & Three-Gen Codec-Resilient Watermarking",
    )
    subtitle = T(
        "上栏：20 ms 帧级 TFL + 施密特滞回破除固定阈值坍塌；下栏：波形洗白 -> 潜空间脏纸 -> Token 图谱内生溯源",
        "Top: 20 ms TFL + Schmitt hysteresis prevents fixed-threshold collapse; Bottom: waveform washout -> latent dirty-paper -> token-graph provenance",
    )
    footer = T(
        "安全底线：单靠整句 EER 掩盖 200 ms 拼接与野外 48% AUC 跌落；生产需以被动 TFL + 二/三代主动水印 + PeakNetFP 指纹 + C2PA 2.5 软绑定协同防语义重述洗白。",
        "Defense depth: utterance EER misses 200 ms splices and 48% wild AUC drops; pair passive TFL with Gen-2/Gen-3 watermarks, PeakNetFP fingerprints, and C2PA 2.5 soft bindings.",
    )

    in_w = AVAIL_W - 24.0
    gap_top = 22.0
    w_top = [168.0, 218.0, 218.0, 206.0, in_w - 168.0 - 218.0 - 218.0 - 206.0 - 4.0 * gap_top]
    top_specs = [
        (
            "input",
            T("可疑音频输入", "Suspect Audio"),
            [
                T("整句合成 / 局部拼接", "Full spoof or splice"),
                T("200 ms 关键词替换", "200 ms keyword swap"),
            ],
            T("16 kHz PCM", "16 kHz PCM"),
            None,
        ),
        (
            "encode",
            T("自监督与状态空间骨干", "SSL & SSM Backbones"),
            [
                T("Wav2Vec2-AASIST 图注意", "Wav2Vec2-AASIST graph attn"),
                T("RawBMamba + CodecFake+", "RawBMamba + CodecFake+"),
            ],
            T("31 种 Codec 加固", "31-Codec Hardened"),
            None,
        ),
        (
            "backbone",
            T("20 ms 帧级 TFL 定位", "20 ms Frame-Level TFL"),
            [
                T("输出逐帧伪造后验 p_{t}", "Per-frame spoof prob p_{t}"),
                T("SAL 段内一致 + Platt 校准", "SAL intra-seg + Platt cal."),
            ],
            T("防固定阈值 Seg-F1=0", "Stops Seg-F1=0"),
            None,
        ),
        (
            "decode",
            T("施密特双门限滞回 FSM", "Schmitt Hysteresis FSM"),
            [
                T("起跳 τ_{high}=0.65 / 维持 0.38", "τ_{high}=0.65 / τ_{low}=0.38"),
                T("脉宽 L_{min} 滤除孤立毛刺", "L_{min} merges 4 frags -> 1"),
            ],
            T("Seg-F1 97.5% / 4.7 ms", "Seg-F1 97.5% / 4.7 ms"),
            None,
        ),
        (
            "output",
            T("篡改区间与串联门禁", "Splice Span & Gate"),
            [
                T("精确区间 [a, b] IoU", "Exact span [a, b] IoU"),
                T("CM+ASV 串联 min-tDCF", "CM+ASV AND min-tDCF"),
            ],
            T("防野外 48% 跌落", "Wild AUC Guard"),
            None,
        ),
    ]
    top_plans = [_plan_card(t, ls, w, lang, badge=b) for (_, t, ls, b, _), w in zip(top_specs, w_top)]
    top_ch = max(float(p["height"]) for p in top_plans)
    top_panel_h = 24.0 + 10.0 + top_ch + 10.0

    # Bottom panel: 3 generations + right C2PA / PeakNetFP complement (3 large cards across with arrow transitions)
    gap_bot = 26.0
    w_bot = [(in_w - 2.0 * gap_bot) * 0.32, (in_w - 2.0 * gap_bot) * 0.33, (in_w - 2.0 * gap_bot) * 0.35]
    bot_specs = [
        (
            "accent_red",
            T("一代 · 后置波形 (AudioSeal / WavMark)", "Gen-1: Waveform (AudioSeal / WavMark)"),
            [
                T("高频残差扩频叠加 + 匹配滤波二项检验", "HF spread-spectrum residual + binomial test"),
                T("抗 MP3 强，但过 EnCodec/Mimi 高频相位重写", "Survives MP3, yet RVQ rewrites HF phase"),
                T("信道容量仅 113 bps，听感无差却静默洗白", "Only 113 bps channel; silent washout"),
            ],
            T("过 RVQ 误码 BER 45–50% 洗白", "RVQ Washout: BER 45-50%"),
            "accent_red",
            True,
        ),
        (
            "encode",
            T("二代 · 潜空间脏纸 (Latent-Mark)", "Gen-2: Latent Dirty-Paper (Latent-Mark)"),
            [
                T("水印刻入低频感知潜流形，与可懂度共命运", "Embedded in low-freq perceptual latent space"),
                T("Costa 零宿主干扰：z_{wm} = z + P^{T}(Δb − Pz)", "Costa nulling: z_{wm} = z + P^{T}(Δb - Pz)"),
                T("低频潜空间容量 2,780 bps（提升 24.7x）", "2,780 bps capacity (24.7x vs. HF waveform)"),
            ],
            T("过未见 4 层 RVQ 16/16 全存活", "Unseen 4-RVQ: 16/16 Survived"),
            "accent_green",
            False,
        ),
        (
            "output",
            T("三代 · Token 内生 + 指纹 + C2PA 2.5", "Gen-3: Token-Native + FP + C2PA 2.5"),
            [
                T("Redwing：重编码替换图 Fiedler 整簇涂绿", "Redwing: Fiedler graph colors swap clusters"),
                T("PeakNetFP：三峰对数比抗 0.75x–1.35x 变速", "PeakNetFP: tri-peak ratio resists 0.75-1.35x"),
                T("C2PA 2.5 软绑定签名清单防转码剥离元数据", "C2PA 2.5 soft-binding resists stripping"),
            ],
            T("82.9% 重编码 z=6.97 / 变速 100%", "82.9% Rewrite z=6.97 / 100% Speed"),
            "output",
            False,
        ),
    ]
    bot_plans = [_plan_card(t, ls, w, lang, badge=b) for (_, t, ls, b, _, _), w in zip(bot_specs, w_bot)]
    bot_ch = max(float(p["height"]) for p in bot_plans)
    bot_panel_h = 24.0 + 10.0 + bot_ch + 10.0

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + top_panel_h + 10.0 + bot_panel_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    # Top panel
    y_in = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        top_panel_h,
        T("上栏 · 被动鉴伪与 20 ms 帧级局部篡改定位（TFL + 施密特滞回）", "Top: Passive Deepfake Detection & 20 ms Temporal Forgery Localization (TFL + Hysteresis)"),
        role="encode",
        lang=lang,
        right_badge=T("PartialSpoof / ASVspoof 5", "PartialSpoof / ASVspoof 5"),
    )
    cx = PAD_X + 12.0
    t_boxes = []
    for (role, _, _, bdg, _), plan, cw in zip(top_specs, top_plans, w_top):
        t_boxes.append(_draw_card(canvas, cx, y_in, cw, top_ch, plan, role=role, badge=bdg, lang=lang))
        cx += cw + gap_top
    for i in range(4):
        draw_bus_arrow(canvas, t_boxes[i][2] + 1.0, y_in + top_ch / 2.0, t_boxes[i + 1][0] - 2.0, y_in + top_ch / 2.0, kind="data", routing="straight", lang=lang)

    y += top_panel_h + 10.0

    # Bottom panel
    y_bin = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        bot_panel_h,
        T("下栏 · 三代主动水印抗神经 Codec 演进与被动指纹 / C2PA 2.5 双层闭环", "Bottom: Three-Gen Active Watermark Evolution + Passive Fingerprint & C2PA 2.5"),
        role="output",
        lang=lang,
        right_badge=T("抗重编码演进链路", "Codec-Resilience Evolution"),
    )
    cx = PAD_X + 12.0
    b_boxes = []
    for (role, _, _, bdg, b_role, is_dash), plan, cw in zip(bot_specs, bot_plans, w_bot):
        b_boxes.append(
            _draw_card(
                canvas,
                cx,
                y_bin,
                cw,
                bot_ch,
                plan,
                role=role,
                badge=bdg,
                badge_role=b_role,
                lang=lang,
                dashed=is_dash,
            )
        )
        cx += cw + gap_bot

    # Evolution arrows: Gen-1 -> Gen-2 (red dashed washout warning -> upgrade), Gen-2 -> Gen-3 (solid upgrade)
    draw_bus_arrow(canvas, b_boxes[0][2] + 1.0, y_bin + bot_ch / 2.0, b_boxes[1][0] - 2.0, y_bin + bot_ch / 2.0, kind="interrupt", routing="straight", lang=lang)
    draw_bus_arrow(canvas, b_boxes[1][2] + 1.0, y_bin + bot_ch / 2.0, b_boxes[2][0] - 2.0, y_bin + bot_ch / 2.0, kind="data", routing="straight", lang=lang)

    y += bot_panel_h + 10.0
    y = draw_arch_legend_bar(canvas, y, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y, pad_x=PAD_X, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-27: Ch17 §17.2 Tokenizer-Free Continuous Latent & Masked Diffusion Map
# Target limits: H_zh <= 640, H_en <= 740
# ---------------------------------------------------------------------------

def build_arch27_continuous_diffusion(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "范式 F 全景：无 Tokenizer 连续潜空间 AR 与吸收态掩码离散扩散双路线",
        "Paradigm F Map: Tokenizer-Free Continuous Latent AR vs. Masked Discrete Diffusion",
    )
    subtitle = T(
        "上栏：打破 RVQ 量化瓶颈的四条连续潜空间流派；下栏：全句并行解蔽理解与块间因果 KV 复用流式扩散",
        "Top: four continuous-latent AR families removing RVQ loss; Bottom: full-sequence masked understanding & block-causal KV streaming diffusion",
    )
    footer = T(
        "选型坐标：长音频高保真低延迟优先连续潜空间（σ-VAE 稳走廊 / LSD 1 步 / VoxCPM2 48 kHz 超分）；原位换词编辑与多模态并行解蔽选掩码离散扩散（BD3-LM 块宽 8–16 帧兼顾流式 TTFA）。",
        "Selection: pick continuous latents (σ-VAE / 1-step LSD / VoxCPM2 48 kHz) for long-form high-fidelity streaming; pick masked discrete diffusion (BD3-LM B=8-16) for in-place editing and parallel decoding.",
    )

    in_w = AVAIL_W - 24.0
    gap4 = 12.0
    w4 = (in_w - 3.0 * gap4) / 4.0

    # Top panel: 4 continuous AR systems side-by-side
    cont_specs = [
        (
            "encode",
            T("1. MELLE（变分梅尔 AR）", "1. MELLE (Variational Mel AR)"),
            [
                T("文本 -> 因果 LM -> 高斯 (μ, σ)", "Text -> Causal LM -> (μ, σ)"),
                T("变分采样避开 MSE 均值糊化", "Variational sample avoids MSE blur"),
                T("频谱通量损失防帧间抄写卡死", "Spectral flux stops frame copy-lock"),
            ],
            T("免离散码本 / 连续梅尔", "No Codebook / Cont. Mel"),
        ),
        (
            "backbone",
            T("2. VibeVoice（7.5 Hz σ-VAE）", "2. VibeVoice (7.5 Hz σ-VAE)"),
            [
                T("24 kHz 3,200x 压缩 -> 7.5 Hz 潜态", "24 kHz 3,200x -> 7.5 Hz latent"),
                T("σ-VAE 防方差坍缩（漂移降 134x）", "σ-VAE cuts 120-step drift 134x"),
                T("Qwen2.5 + 4 层 AdaLN 扩散头", "Qwen2.5 + 4L AdaLN diffusion head"),
            ],
            T("64k 窗装 116.5 min 音频", "116.5 min in 64k ctx"),
        ),
        (
            "decode",
            T("3. Kyutai CALM / Pocket-TTS", "3. Kyutai CALM / Pocket-TTS"),
            [
                T("Mimi-VAE 连续潜态替代 RVQ", "Mimi-VAE continuous latents"),
                T("1 步 LSD 拉格朗日自蒸馏流映射", "1-step LSD flow-map distillation"),
                T("穿山直达免 16 步多轮 ODE 绕弯", "Direct jump skips 16-step ODE"),
            ],
            T("1-NFE 单步 / CPU 实时", "1-NFE / CPU Realtime"),
        ),
        (
            "output",
            T("4. VoxCPM2（48 kHz 半离散流）", "4. VoxCPM2 (48 kHz Hybrid)"),
            [
                T("16 kHz 非对称 AudioVAE 编码", "16 kHz asymmetric AudioVAE enc"),
                T("LocEnc (6.25 Hz 块) -> TSLM 语义", "LocEnc (6.25 Hz) -> TSLM backbone"),
                T("LocDiT 局域流匹配 -> 48 kHz 解码", "LocDiT local flow -> 48 kHz dec"),
            ],
            T("3x 带宽超分 / Apache-2.0", "3x SR / Apache-2.0"),
        ),
    ]
    cont_plans = [_plan_card(t, ls, w4, lang, badge=b) for (_, t, ls, b) in cont_specs]
    cont_ch = max(float(p["height"]) for p in cont_plans)
    top_panel_h = 24.0 + 10.0 + cont_ch + 10.0

    # Bottom panel: 2 subsystems + compact 6x6 block-causal attention mask diagram on the far right
    mask_w = 188.0
    gap_b_arrow = 30.0
    gap_b_mask = 14.0
    b_left_w = (in_w - mask_w - gap_b_arrow - gap_b_mask) * 0.45
    b_mid_w = (in_w - mask_w - gap_b_arrow - gap_b_mask) * 0.55

    p_diffa = _plan_card(
        T("路线 II-A · DIFFA-2（理解与全句解蔽）", "Track II-A: DIFFA-2 (Understanding)"),
        [
            T("Whisper-Large-V3 双适配器 -> LLaDA-8B", "Whisper-Large-V3 dual adapter -> LLaDA-8B"),
            T("吸收态 [MASK] 1/τ 拉平 ELBO + VRPO 偏好对齐", "Absorbing [MASK] 1/τ ELBO + VRPO alignment"),
            T("全句双向并行置信度解蔽（4 步达 99.1%）", "Full-seq bidirectional unmask (4 steps: 99.1%)"),
            T("短板：全句改写致 KV 缓存失效，长句 TTFA 455.7 ms", "Limit: no KV reuse; 10.2 s TTFA hits 455.7 ms"),
        ],
        b_left_w,
        lang,
        badge=T("理解 / 无 KV 复用", "Understanding / No KV"),
    )
    p_bd3 = _plan_card(
        T("路线 II-B · BD3-LM & LLaDA-TTS（块扩散流式生成）", "Track II-B: BD3-LM & LLaDA-TTS (Block Streaming)"),
        [
            T("切分为定长块（B=8–16 帧）：块内双向并行去噪 S=4 步", "Fixed blocks (B=8-16): bidirectional intra-block (S=4)"),
            T("块间严格因果永久固化历史 KV 缓存，首块完即刻发声", "Inter-block causal KV cache reuse; streams on block 1"),
            T("LLaDA-TTS：冻结左右语境原位换词编辑，零外围改动", "LLaDA-TTS: freezes left/right context for in-place edit"),
            T("10.24 s 语音 TTFA：455.7 -> 17.2 ms（提速 26.5x）", "10.24 s TTFA: 455.7 -> 17.2 ms (26.5x faster)"),
        ],
        b_mid_w,
        lang,
        badge=T("块间因果 KV / 流式 TTFA 17.2 ms", "Causal KV / TTFA 17.2 ms"),
    )
    bot_ch = max(float(p_diffa["height"]), float(p_bd3["height"]), 162.0)
    bot_panel_h = 24.0 + 10.0 + bot_ch + 10.0

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("encode", "backbone", "decode", "output")
    legend_lines = ("data", "control")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + top_panel_h + 10.0 + bot_panel_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    # Top panel
    y_in = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        top_panel_h,
        T("上栏 · 路线 I：无 Tokenizer 连续潜空间自回归（消除离散 RVQ 码本信息损失）", "Top · Track I: Tokenizer-Free Continuous Latent Autoregression (Zero RVQ Quantization Loss)"),
        role="backbone",
        lang=lang,
        right_badge=T("连续高斯 / 扩散头 / 1 步流映射", "Gaussian / Diff-Head / 1-Step Flow"),
    )
    cx = PAD_X + 12.0
    for (role, _, _, bdg), plan in zip(cont_specs, cont_plans):
        _draw_card(canvas, cx, y_in, w4, cont_ch, plan, role=role, badge=bdg, lang=lang)
        cx += w4 + gap4

    y += top_panel_h + 10.0

    # Bottom panel
    y_bin = _draw_panel_container(
        canvas,
        PAD_X,
        y,
        AVAIL_W,
        bot_panel_h,
        T("下栏 · 路线 II：吸收态掩码离散扩散（全句并行理解 -> 分块阶梯因果 KV 复用）", "Bottom · Track II: Absorbing Masked Discrete Diffusion (Full-Seq -> Block-Causal KV Reuse)"),
        role="encode",
        lang=lang,
        right_badge=T("MDLM / ReMDM / BD3-LM", "MDLM / ReMDM / BD3-LM"),
    )
    bx0 = PAD_X + 12.0
    box_d = _draw_card(
        canvas,
        bx0,
        y_bin,
        b_left_w,
        bot_ch,
        p_diffa,
        role="encode",
        badge=T("理解 / 无 KV 复用", "Understanding / No KV"),
        lang=lang,
    )
    bx1 = bx0 + b_left_w + gap_b_arrow
    box_b = _draw_card(
        canvas,
        bx1,
        y_bin,
        b_mid_w,
        bot_ch,
        p_bd3,
        role="output",
        badge=T("块间因果 KV / 流式 TTFA 17.2 ms", "Causal KV / TTFA 17.2 ms"),
        lang=lang,
    )
    draw_bus_arrow(canvas, box_d[2] + 1.0, y_bin + bot_ch / 2.0, box_b[0] - 2.0, y_bin + bot_ch / 2.0, kind="control", routing="straight", lang=lang)

    # Mini 6x6 Block-Causal Staircase Attention Mask visual panel
    mx0 = bx1 + b_mid_w + gap_b_mask
    canvas.rect(mx0, y_bin, mask_w, bot_ch, fill=PALETTE["surface"], stroke=ARCH_PALETTE["backbone"]["stroke"], stroke_width=1.25, rx=6.5)
    canvas.rect(mx0 + 1.0, y_bin + 1.0, mask_w - 2.0, 22.0, fill=ARCH_PALETTE["backbone"]["fill"], stroke="none", rx=5.5)
    canvas.text(
        mx0 + mask_w / 2.0,
        y_bin + 12.0,
        pick_text(T("块扩散注意力掩码", "Block-Causal Mask"), lang),
        size=10.5,
        fill=ARCH_PALETTE["backbone"]["text"],
        weight=700,
        anchor="middle",
    )
    cell = 15.0
    grid_w = 6.0 * cell
    gx0 = mx0 + (mask_w - grid_w) / 2.0
    gy0 = y_bin + 30.0
    # 3 blocks of size 2x2: diagonal 2x2 = intra-block bidirectional (decode orange), lower triangle = cached causal KV (output green), upper = masked (light gray)
    for r in range(6):
        br = r // 2
        for c in range(6):
            bc = c // 2
            if bc == br:
                cfill = ARCH_PALETTE["decode"]["header_bg"]
                cstrk = ARCH_PALETTE["decode"]["stroke"]
            elif bc < br:
                cfill = ARCH_PALETTE["output"]["header_bg"]
                cstrk = ARCH_PALETTE["output"]["stroke"]
            else:
                cfill = "#F3F2EE"
                cstrk = "#D8D4CA"
            canvas.rect(gx0 + c * cell, gy0 + r * cell, cell - 1.5, cell - 1.5, fill=cfill, stroke=cstrk, stroke_width=0.7, rx=2.0)

    leg_y = gy0 + grid_w + 11.0
    canvas.rect(mx0 + 14.0, leg_y - 4.5, 10.0, 10.0, fill=ARCH_PALETTE["decode"]["header_bg"], stroke=ARCH_PALETTE["decode"]["stroke"], stroke_width=0.8, rx=2.0)
    canvas.text(mx0 + 28.0, leg_y, pick_text(T("块内双向去噪", "Intra-block bidir"), lang), size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="start")
    leg_y2 = leg_y + 15.0
    canvas.rect(mx0 + 14.0, leg_y2 - 4.5, 10.0, 10.0, fill=ARCH_PALETTE["output"]["header_bg"], stroke=ARCH_PALETTE["output"]["stroke"], stroke_width=0.8, rx=2.0)
    canvas.text(mx0 + 28.0, leg_y2, pick_text(T("历史因果固化 KV", "Cached causal KV"), lang), size=9.6, fill=PALETTE["ink_2"], weight=600, anchor="start")

    y += bot_panel_h + 10.0
    y = draw_arch_legend_bar(canvas, y, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y, pad_x=PAD_X, role="backbone")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-28: Ch18 §18.1 Spatial Acoustic Frontend & Omni LLM Bridge
# Target limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def build_arch28_spatial_array_hearing_aid(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "空间声学物理前端到全模态 LLM 与开放式助听器双路桥接架构",
        "Spatial Acoustic Frontend to Omni LLM & Open-Fit Hearing Aid Dual-Path Bridge",
    )
    subtitle = T(
        "严守“先相干阵列、后神经编码”相位契约：物理前级收敛后分叉至 Spatial AuT 双流注入与 <= 2 ms 助听直通",
        "Array-before-codec phase contract: coherent PCM frontend feeds Spatial AuT LLM injection and <= 2 ms open-fit bypass",
    )
    footer = T(
        "物理硬边界：独立先编码引入 60° 相位抖动即跌 14.7 dB SINR（90° 造 59.5% 伪扩散度）；开放式助听直通须 <= 2 ms 非对称 STFT，严禁把 20–80 ms 神经 Codec 串入耳道直通。",
        "Hard physics: per-mic encoding adds 60° jitter (-14.7 dB SINR; 90° creates 59.5% fake diffuseness); open-fit hearing aids require <= 2 ms asymmetric STFT, never 20-80 ms codecs inline.",
    )

    in_w = AVAIL_W
    col_gap = 22.0
    w_left = 204.0
    w_mid = 336.0
    w_right = in_w - w_left - w_mid - 2.0 * col_gap

    # Left cards
    p_in = _plan_card(
        T("多通道相干阵列采集", "Coherent Array Input"),
        [
            T("4 麦线阵 ULA / 4 通道 FOA", "4-mic ULA / 4-ch FOA"),
            T("AmbiX [W,Y,Z,X] 同源时钟", "Synced [W,Y,Z,X] clock"),
            T("SO(3) 转头 IMU 旋转等变", "SO(3) IMU head rotation"),
        ],
        w_left,
        lang,
        badge=T("原始相干 PCM", "Coherent PCM"),
    )
    p_warn = _plan_card(
        T("反例红线：先编码后波束", "Anti-Pattern: Encode First"),
        [
            T("单麦独立 RVQ 破坏跨麦相位", "Per-mic RVQ breaks phase"),
            T("60° 抖动跌 14.7 dB SINR", "60° jitter: -14.7 dB SINR"),
            T("单声道混缩方向信息归零", "Mono downmix zeroes DOA"),
        ],
        w_left,
        lang,
        badge=T("90° 伪扩散度 59.5%", "90°: 59.5% Fake Diff."),
    )

    # Center coherent physical frontend (4 stacked compact stages in a 2x2 grid inside w_mid)
    mid_inner_w = w_mid - 20.0
    mgap = 12.0
    mw2 = (mid_inner_w - mgap) / 2.0
    p_aec = _plan_card(
        T("1. 多通道 AEC", "1. Multi-Ch AEC"),
        [
            T("接扬声器参考信号", "Speaker ref cancel"),
            T("剔除外放防自打断", "Stops self-barge-in"),
        ],
        mw2,
        lang,
        badge=T("线性自适应", "Linear Ref"),
    )
    p_wpe = _plan_card(
        T("2. WPE 去混响", "2. WPE Dereverb"),
        [
            T("清除晚期房间拖尾", "Removes late reverb"),
            T("保留清辅音瞬态", "Preserves transients"),
        ],
        mw2,
        lang,
        badge=T("无谱孔洞", "No Spec Holes"),
    )
    p_mvdr = _plan_card(
        T("3. MVDR 零陷波束", "3. MVDR Beamformer"),
        [
            T("+45° 切 -57.3 dB 零陷", "-57.3 dB null @ +45°"),
            T("目标方向无失真约束", "Distortionless target"),
        ],
        mw2,
        lang,
        badge=T("相干相位差", "Phase-Coherent"),
    )
    p_oa = _plan_card(
        T("4. OA 原音回混", "4. OA Remix"),
        [
            T("y = α·s + (1-α)·x", "y = α·s + (1-α)·x"),
            T("抑 OPD 伪影稳住 WER", "Cuts OPD / WER rise"),
        ],
        mw2,
        lang,
        badge=T("防过度抑制", "Anti-OverSupp"),
    )
    mid_r1_h = max(float(p_aec["height"]), float(p_wpe["height"]))
    mid_r2_h = max(float(p_mvdr["height"]), float(p_oa["height"]))
    mid_box_h = 24.0 + 12.0 + mid_r1_h + 22.0 + mid_r2_h + 12.0

    # Right branch 1: Spatial AuT + SING / Semantic Hearing
    r_inner_w = w_right - 20.0
    rgap = 14.0
    rw_l = r_inner_w * 0.56
    rw_r = r_inner_w - rw_l - rgap
    p_aut = _plan_card(
        T("Spatial AuT 保相双流注入", "Spatial AuT Phase-Safe Injection"),
        [
            T("输入：[Mel, I_{x}, I_{y}, I_{z}] 有功声强", "Input: [Mel, I_{x}, I_{y}, I_{z}] intensity"),
            T("轻量适配器多层注入冻结 LLM", "Adapter multi-layer into frozen LLM"),
            T("保单声道 ASR + 解锁方位/距离/T_{60}", "Keeps mono ASR + DOA/dist/T_{60}"),
        ],
        rw_l,
        lang,
        badge=T("冻结主干零退化", "Frozen LLM Safe"),
    )
    p_sing = _plan_card(
        T("SING & Semantic Hearing", "SING & Semantic Hearing"),
        [
            T("SING：单麦 2–7.5 kHz 凹口", "SING: 1-mic 2-7.5 kHz notch"),
            T("双耳共享实数掩码 M_{shared}", "Shared binaural mask M_{shared}"),
            T("目标 ΔILD = 0, ΔIPD = 0", "Zero target ILD/IPD skew"),
        ],
        rw_r,
        lang,
        badge=T("声像零漂移", "0 Image Drift"),
    )
    b1_ch = max(float(p_aut["height"]), float(p_sing["height"]))
    b1_h = 24.0 + 10.0 + b1_ch + 10.0

    # Right branch 2: Open-fit hearing aid <= 2 ms direct + async neural bypass
    p_ha_dir = _plan_card(
        T("<= 2 ms 非对称 STFT 直通", "<= 2 ms Asym-STFT Direct"),
        [
            T("长分析窗保频分 + 1–2 ms 短合成尾", "Long analysis + 1-2 ms synth tail"),
            T("防 12 ms 44 道铁罐梳状滤波（压至 7 道）", "7 notches vs. 44 at 12 ms comb wall"),
        ],
        rw_l,
        lang,
        badge=T("严格 <= 5 ms 延迟墙", "Hard <= 5 ms Wall"),
    )
    p_ha_byp = _plan_card(
        T("异步神经场景旁路", "Async Neural Bypass"),
        [
            T("慢速场景理解 / 语义选声", "Slow scene / target selector"),
            T("异步下发滤波增益参数", "Async mask parameter update"),
        ],
        rw_r,
        lang,
        badge=T("不入直通主干", "Off Direct Path"),
    )
    b2_ch = max(float(p_ha_dir["height"]), float(p_ha_byp["height"]))
    b2_h = 24.0 + 10.0 + b2_ch + 10.0

    left_total_h = float(p_in["height"]) + 16.0 + float(p_warn["height"])
    right_total_h = b1_h + 12.0 + b2_h
    body_h = max(left_total_h, mid_box_h, right_total_h)

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + body_h + 12.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y0 = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    # Left column
    lx = PAD_X
    in_h = float(p_in["height"])
    warn_h = body_h - in_h - 16.0
    box_in = _draw_card(canvas, lx, y0, w_left, in_h, p_in, role="input", badge=T("原始相干 PCM", "Coherent PCM"), lang=lang)
    box_warn = _draw_card(
        canvas,
        lx,
        y0 + in_h + 16.0,
        w_left,
        warn_h,
        p_warn,
        role="accent_red",
        badge=T("90° 伪扩散度 59.5%", "90°: 59.5% Fake Diff."),
        lang=lang,
        dashed=True,
    )

    # Center container: Physical Frontend
    mx = lx + w_left + col_gap
    y_mid_in = _draw_panel_container(
        canvas,
        mx,
        y0,
        w_mid,
        body_h,
        T("物理前级（同源时钟相干 PCM 域）", "Physical Frontend (Coherent PCM)"),
        role="encode",
        lang=lang,
        right_badge=T("10–30 ms", "10-30 ms"),
    )
    # Center the 2x2 grid vertically inside the center container
    grid_h = mid_r1_h + 24.0 + mid_r2_h
    gy_start = y_mid_in + max(4.0, (body_h - (y_mid_in - y0) - 10.0 - grid_h) / 2.0)
    gx1 = mx + 10.0
    gx2 = gx1 + mw2 + mgap
    b_aec = _draw_card(canvas, gx1, gy_start, mw2, mid_r1_h, p_aec, role="encode", badge=T("线性自适应", "Linear Ref"), lang=lang)
    b_wpe = _draw_card(canvas, gx2, gy_start, mw2, mid_r1_h, p_wpe, role="encode", badge=T("无谱孔洞", "No Spec Holes"), lang=lang)
    gy_r2 = gy_start + mid_r1_h + 24.0
    b_mvdr = _draw_card(canvas, gx1, gy_r2, mw2, mid_r2_h, p_mvdr, role="encode", badge=T("相干相位差", "Phase-Coherent"), lang=lang)
    b_oa = _draw_card(canvas, gx2, gy_r2, mw2, mid_r2_h, p_oa, role="decode", badge=T("防过度抑制", "Anti-OverSupp"), lang=lang)

    # Internal flow: AEC -> WPE -> (Z down-left) MVDR -> OA
    draw_bus_arrow(canvas, b_aec[2] + 1.0, gy_start + mid_r1_h / 2.0, b_wpe[0] - 2.0, gy_start + mid_r1_h / 2.0, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(
        canvas,
        (b_wpe[0] + b_wpe[2]) / 2.0,
        b_wpe[3] + 1.0,
        (b_mvdr[0] + b_mvdr[2]) / 2.0,
        b_mvdr[1] - 2.0,
        kind="data",
        routing="v_mid",
        via_y=gy_start + mid_r1_h + 12.0,
        lang=lang,
    )
    draw_bus_arrow(canvas, b_mvdr[2] + 1.0, gy_r2 + mid_r2_h / 2.0, b_oa[0] - 2.0, gy_r2 + mid_r2_h / 2.0, kind="data", routing="straight", lang=lang)

    # Right column: Branch 1 (top) & Branch 2 (bottom)
    rx = mx + w_mid + col_gap
    y_b1_in = _draw_panel_container(
        canvas,
        rx,
        y0,
        w_right,
        b1_h,
        T("输出支路 1 · Spatial AuT 保相双流注入与空间传感", "Branch 1: Spatial AuT Phase-Safe LLM Injection & Sensing"),
        role="backbone",
        lang=lang,
        right_badge=T("三维声景理解", "3D Scene LLM"),
    )
    b_aut = _draw_card(canvas, rx + 10.0, y_b1_in, rw_l, b1_ch, p_aut, role="backbone", badge=T("冻结主干零退化", "Frozen LLM Safe"), lang=lang)
    b_sing = _draw_card(canvas, rx + 10.0 + rw_l + rgap, y_b1_in, rw_r, b1_ch, p_sing, role="output", badge=T("声像零漂移", "0 Image Drift"), lang=lang)
    draw_bus_arrow(canvas, b_aut[2] + 1.0, y_b1_in + b1_ch / 2.0, b_sing[0] - 2.0, y_b1_in + b1_ch / 2.0, kind="control", routing="straight", lang=lang)

    y_b2 = y0 + b1_h + 12.0
    b2_draw_h = body_h - b1_h - 12.0
    y_b2_in = _draw_panel_container(
        canvas,
        rx,
        y_b2,
        w_right,
        b2_draw_h,
        T("输出支路 2 · 开放式助听器 <= 2 ms 直通 + 异步神经旁路", "Branch 2: Open-Fit Hearing Aid <= 2 ms Direct + Async Neural Bypass"),
        role="output",
        lang=lang,
        right_badge=T("防梳状滤波", "Anti-Comb"),
    )
    b2_card_h = max(b2_ch, b2_draw_h - (y_b2_in - y_b2) - 10.0)
    b_had = _draw_card(canvas, rx + 10.0, y_b2_in, rw_l, b2_card_h, p_ha_dir, role="output", badge=T("严格 <= 5 ms 延迟墙", "Hard <= 5 ms Wall"), lang=lang)
    b_hab = _draw_card(canvas, rx + 10.0 + rw_l + rgap, y_b2_in, rw_r, b2_card_h, p_ha_byp, role="decode", badge=T("不入直通主干", "Off Direct Path"), lang=lang, dashed=True)
    # Green control line from async neural bypass back to direct STFT filter
    draw_bus_arrow(canvas, b_hab[0] - 1.0, y_b2_in + b2_card_h / 2.0, b_had[2] + 2.0, y_b2_in + b2_card_h / 2.0, kind="control", routing="straight", lang=lang)

    # Inter-column arrows: Input -> Physical Frontend, Warn -x-> Frontend, Frontend -> Branch 1 & Branch 2
    draw_bus_arrow(canvas, box_in[2] + 1.0, y0 + in_h / 2.0, mx - 2.0, y0 + in_h / 2.0, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, box_warn[2] + 1.0, box_warn[1] + warn_h / 2.0, mx - 2.0, box_warn[1] + warn_h / 2.0, kind="interrupt", routing="straight", lang=lang)

    mid_out_x = mx + w_mid + 1.0
    mid_out_y1 = y0 + b1_h / 2.0
    mid_out_y2 = y_b2 + b2_draw_h / 2.0
    draw_bus_arrow(canvas, mid_out_x, mid_out_y1, rx - 2.0, mid_out_y1, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, mid_out_x, mid_out_y2, rx - 2.0, mid_out_y2, kind="data", routing="straight", lang=lang)

    y_end = y0 + body_h + 12.0
    y_end = draw_arch_legend_bar(canvas, y_end, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y_end, pad_x=PAD_X, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-29: Ch19 §19.2 Embodied Avatars, Voice-to-GUI & Audio-VLA Systems
# Strictly R3-05 aligned (only systems genuinely covered in Ch19 prose!)
# Target limits: H_zh <= 620, H_en <= 720
# ---------------------------------------------------------------------------

def build_arch29_avatar_vgui_audiovla(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "具身数字人、看屏 Voice-to-GUI 与 Audio-VLA 三大跨时钟系统全景",
        "Three Multi-Clock Systems: Embodied Avatars, Voice-to-GUI Agents & Audio-VLA",
    )
    subtitle = T(
        "统一底律：慢时钟渲染/规划绝不阻塞快感知与安全回路——数字人 PTS 锁相，GUI 确认闸门，机器人硬件急停旁路",
        "Unified rule: slow rendering/planning must never block fast safety loops—PTS lip-sync, GUI confirmation gate, and hardware E-stop bypass",
    )
    footer = T(
        "三大验收红线：数字人须同时卡死 BT.1359 [-125, +45] ms（EBU 特写 [-60, +40] ms）防 LSE-C 掩盖滞后；高危 GUI 必经口语确认与逆序回滚；Audio-VLA 急停必须绕开云端 LLM 与动作块。",
        "Three sign-off gates: keep avatars inside BT.1359 [-125, +45] ms (EBU [-60, +40] ms); gate irreversible GUI writes with spoken confirmation + rollback; wire Audio-VLA E-stop around cloud LLM and action chunks.",
    )

    col_gap = 14.0
    col_w = (AVAIL_W - 2.0 * col_gap) / 3.0
    in_cw = col_w - 20.0

    # --- Column 1: Talking Avatar 3 Routes ---
    c1_cards = [
        (
            "encode",
            T("路线 1 · 3DGS / 运动扩散", "Route 1: 3DGS / Motion Diff."),
            [
                T("LivePortrait + Ditto 运动扩散", "LivePortrait + Ditto motion diff."),
                T("TaoAvatar 3DGS 达 90 FPS (11 ms)", "TaoAvatar 3DGS: 90 FPS (11 ms)"),
            ],
            T("超低延迟 / XR 头显", "Ultra-Low Latency / XR"),
            False,
        ),
        (
            "backbone",
            T("路线 2 · 电影级 2D 视频扩散", "Route 2: Cinematic 2D DiT"),
            [
                T("Wan2.2-S2V / InfiniteTalk", "Wan2.2-S2V / InfiniteTalk"),
                T("发丝躯干高表现力（离线/秒级）", "Full-body fidelity (offline/sec)"),
            ],
            T("高表现力上限", "Peak Fidelity"),
            False,
        ),
        (
            "decode",
            T("路线 3 · 流式双工双锚点 DiT", "Route 3: Streaming Dual-Anchor"),
            [
                T("Live Avatar (RSFM) & AvatarForcing", "Live Avatar (RSFM) & AvatarForcing"),
                T("双锚点 KV 压 60 s 漂移 22.2x", "Dual-anchor KV cuts drift 22.2x"),
                T("120 ms 升余弦阻尼防打断空嚼", "120 ms cosine damping on barge-in"),
            ],
            T("ITU-R BT.1359 [-125, +45] ms", "ITU-R BT.1359 [-125, +45] ms"),
            False,
        ),
    ]
    c1_plans = [_plan_card(t, ls, in_cw, lang, badge=b) for (_, t, ls, b, _) in c1_cards]

    # --- Column 2: Voice-to-GUI ---
    c2_cards = [
        (
            "input",
            T("看屏自适应抽帧节流", "Adaptive Screen Sampling"),
            [
                T("活跃 1.0 / 空闲 0.3 FPS（省 52.5%）", "1.0 / 0.3 FPS dual-rate (-52.5% tok)"),
                T("网络拥塞严格丢旧保新", "Drop stale frames on congestion"),
            ],
            T("441k tok/h vs 929k", "441k vs 929k tok/h"),
            False,
        ),
        (
            "backbone",
            T("Gander + UITron-Speech 混合定位", "Gander + UITron-Speech"),
            [
                T("UITron-Speech 端到端语音+截图", "UITron-Speech E2E speech+screen"),
                T("DOM / ARIA 优先 (0.2–0.6 s)", "DOM / ARIA first (0.2-0.6 s)"),
                T("自绘 Canvas 回退视觉坐标 (1–2.5 s)", "Canvas fallback: pixel (1-2.5 s)"),
            ],
            T("异步边做边播报", "Async Voice Progress"),
            False,
        ),
        (
            "accent_red",
            T("不可逆写入确认闸门 + 回滚", "Confirmation Gate & Rollback"),
            [
                T("汇款/删库硬阻塞待口语明确授权", "Hard-blocks wire/delete for voice OK"),
                T("中途语音改口逆序补偿回滚", "Mid-flight barge-in reverse rollback"),
            ],
            T("三级风险权限闸门", "3-Tier Safety Gate"),
            True,
        ),
    ]
    c2_plans = [_plan_card(t, ls, in_cw, lang, badge=b) for (_, t, ls, b, _) in c2_cards]

    # --- Column 3: Audio-VLA (reserve 18 px right gutter for bold red dashed hardware E-stop bypass) ---
    in_cw_vla = in_cw - 18.0
    c3_cards = [
        (
            "encode",
            T("视听触觉传感（> 2 kHz 接触声）", "AV Tactile (> 2 kHz Contact)"),
            [
                T("MoshiVis / VLM 慢环语义感知", "MoshiVis / VLM slow semantic loop"),
                T("> 2 kHz 带通抑电机嗡鸣 37.5 dB", "> 2 kHz suppresses motor 37.5 dB"),
                T("峰度 10.4 辨撞击 vs 3.7 辨打滑", "Kurtosis 10.4 impact vs 3.7 slip"),
            ],
            T("零遮挡高频触觉", "Occlusion-Free Tactile"),
            False,
        ),
        (
            "backbone",
            T("Action Expert 动作块执行", "Action Expert Chunking"),
            [
                T("5–10 Hz 吐 0.5–2.0 s 动作块", "5-10 Hz emits 0.5-2.0 s chunks"),
                T("云端+满块急停滑行 50.9 cm 撞线", "Cloud + chunk coasts 50.9 cm!"),
            ],
            T("开环急停盲区", "Open-Loop Blind Spot"),
            False,
        ),
        (
            "accent_red",
            T("< 50 ms 本地硬件急停旁路", "< 50 ms Hardware E-Stop Bypass"),
            [
                T("VoiceGuard 绕开云端直连伺服总线", "VoiceGuard bypasses cloud to servo"),
                T("制动距离 50.9 -> 4.7 cm（余 10.3 cm）", "Stopping: 50.9 -> 4.7 cm (safe)"),
                T("SocialVLA 惊呼+退缩提前 320 ms", "SocialVLA gasp+recoil: -320 ms"),
            ],
            T("红虚线硬件直停", "Red Dashed HW E-Stop"),
            True,
        ),
    ]
    c3_plans = [_plan_card(t, ls, in_cw_vla, lang, badge=b) for (_, t, ls, b, _) in c3_cards]

    card_gap_y = 14.0
    h1 = 24.0 + 10.0 + sum(float(p["height"]) for p in c1_plans) + 2.0 * card_gap_y + 10.0
    h2 = 24.0 + 10.0 + sum(float(p["height"]) for p in c2_plans) + 2.0 * card_gap_y + 10.0
    h3 = 24.0 + 10.0 + sum(float(p["height"]) for p in c3_plans) + 2.0 * card_gap_y + 10.0
    cols_h = max(h1, h2, h3)

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + cols_h + 12.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y0 = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    col_defs = [
        (
            T("系统 1 · 音频驱动数字人三路线", "System 1: Audio-Driven Avatars"),
            "decode",
            T("PTS 锁相", "PTS Lock"),
            c1_cards,
            c1_plans,
            "routes",
        ),
        (
            T("系统 2 · 看屏 Voice-to-GUI 智能体", "System 2: Voice-to-GUI Agent"),
            "backbone",
            T("确认闸门", "Auth Gate"),
            c2_cards,
            c2_plans,
            "chain_gate",
        ),
        (
            T("系统 3 · 具身 Audio-VLA 急停", "System 3: Embodied Audio-VLA"),
            "output",
            T("<50 ms 旁路", "<50 ms E-Stop"),
            c3_cards,
            c3_plans,
            "vla_bypass",
        ),
    ]

    for idx, (ctitle, crole, cbadge, cards, plans, link_mode) in enumerate(col_defs):
        cx = PAD_X + idx * (col_w + col_gap)
        y_in = _draw_panel_container(canvas, cx, y0, col_w, cols_h, ctitle, role=crole, lang=lang, right_badge=cbadge)
        # Distribute vertical slack evenly across cards so bottom aligns crisply
        raw_sum = sum(float(p["height"]) for p in plans)
        slack = max(0.0, (cols_h - (y_in - y0) - 10.0) - raw_sum - 2.0 * card_gap_y)
        extra_each = slack / 3.0

        boxes = []
        cy = y_in
        card_w = in_cw_vla if link_mode == "vla_bypass" else in_cw
        for (role, _, _, bdg, is_dash), plan in zip(cards, plans):
            ch = float(plan["height"]) + extra_each
            b_role = "accent_red" if role == "accent_red" else ("accent_red" if (idx == 0 and bdg.zh.startswith("ITU-R")) else role)
            boxes.append(_draw_card(canvas, cx + 10.0, cy, card_w, ch, plan, role=role, badge=bdg, badge_role=b_role, lang=lang, dashed=is_dash))
            cy += ch + card_gap_y

        mid_x = cx + 10.0 + card_w / 2.0
        if link_mode == "chain_gate":
            draw_bus_arrow(canvas, mid_x, boxes[0][3] + 1.0, mid_x, boxes[1][1] - 2.0, kind="data", routing="straight", lang=lang)
            draw_bus_arrow(canvas, mid_x, boxes[1][3] + 1.0, mid_x, boxes[2][1] - 2.0, kind="interrupt", routing="straight", lang=lang)
        elif link_mode == "vla_bypass":
            draw_bus_arrow(canvas, mid_x, boxes[0][3] + 1.0, mid_x, boxes[1][1] - 2.0, kind="data", routing="straight", lang=lang)
            # Prominent red dashed hardware E-stop bypass in dedicated right gutter
            gx = cx + 10.0 + card_w + 13.0
            draw_bus_arrow(
                canvas,
                boxes[0][2] + 1.0,
                (boxes[0][1] + boxes[0][3]) / 2.0,
                boxes[2][2] + 2.0,
                (boxes[2][1] + boxes[2][3]) / 2.0,
                kind="interrupt",
                routing="h_mid",
                via_x=gx,
                stroke_width=2.1,
                lang=lang,
            )
            # Red dashed override arrow from E-Stop upward into Action Expert
            draw_bus_arrow(canvas, mid_x, boxes[2][1] - 1.0, mid_x, boxes[1][3] + 2.0, kind="interrupt", routing="straight", stroke_width=1.9, lang=lang)
        else:
            # Avatar routes are three parallel rendering paradigms (no fake serial flow)
            pass

    y_end = y0 + cols_h + 12.0
    y_end = draw_arch_legend_bar(canvas, y_end, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y_end, pad_x=PAD_X, role="decode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-30: Ch20 §20.1 Cross-Disciplinary Acoustic Four-Domain Shift Loop
# Target limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def build_arch30_bci_sparc_bio_industrial(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "跨学科声学四大域偏移闭环：临床健康、构音反演、10 ms 脑机 BCI 与生物工业声学",
        "Cross-Disciplinary Acoustics: Clinical Health, Articulatory Inversion, 10 ms BCI & Bio-Industrial",
    )
    subtitle = T(
        "走出标准 16 kHz / 80-Mel / 固定 VAD 窄带假设：按四类物理传感与域偏移机理定制表征、门控与解码链",
        "Breaking the 16 kHz / 80-Mel / fixed-VAD assumptions: four domain-shift closed loops with tailored sensors, gating, and physics",
    )
    footer = T(
        "共性红线：临床声学须做录音设备去混杂审计且严守非诊断红线；SPARC 仅限人类发声器官；BCI 需密码词解锁守住内心言语隐私；生物/工业声学须 >= 32 kHz 防奈奎斯特折叠与双中心适配破安静轴膨胀。",
        "Common gates: de-confound clinical audio (non-diagnostic boundary); SPARC applies only to human vocal tracts; gate inner-speech BCI with a codeword; use >= 32 kHz + dual-center Mahalanobis for bio/industrial shifts.",
    )

    q_gap_x = 14.0
    q_gap_y = 12.0
    qw = (AVAIL_W - q_gap_x) / 2.0
    q_in_w = qw - 20.0
    step_gap = 16.0
    sw3 = (q_in_w - 2.0 * step_gap) / 3.0

    def _plan_quad(steps: Sequence[tuple[str, BilingualText, Sequence[BilingualText], BilingualText | None, bool]]) -> tuple[list[dict[str, object]], float]:
        plans = [_plan_card(t, ls, sw3, lang, badge=b, title_size=10.6, body_size=10.5) for (_, t, ls, b, _) in steps]
        ch = max(float(p["height"]) for p in plans)
        return plans, ch

    # Q1: Clinical Health & Atypical Speech
    q1_steps = [
        (
            "input",
            T("咳嗽 / 呼吸 / 构音", "Clinical Audio Input"),
            [T("非典型口吃与构音", "Stutter & dysarthria"), T("句法自适应挂起", "Syntax-adaptive VAD")],
            T("防固定 VAD 截断", "No Fixed-VAD Cut"),
            False,
        ),
        (
            "encode",
            T("Google HeAR / OPERA", "Google HeAR / OPERA"),
            [T("海量咳嗽呼吸预训练", "Breath/cough SSL"), T("元音三角 VSA / FCR", "Vowel VSA & FCR")],
            T("FCR 0.838 -> 2.0", "FCR 0.838 -> 2.0"),
            False,
        ),
        (
            "output",
            T("去混杂审计与合规", "De-Confounded Audit"),
            [T("剥离设备/环境捷径", "Strip mic shortcuts"), T("非诊断临床红线", "Non-diagnostic gate")],
            T("精确 ROC-AUC", "Exact ROC-AUC"),
            False,
        ),
    ]

    # Q2: Articulatory Inversion (SPARC / Sylber 2.0)
    q2_steps = [
        (
            "input",
            T("原始语音波形", "Raw Speech Wave"),
            [T("舌唇下颌肌肉惯性", "Articulator inertia"), T("物理带宽 5–15 Hz", "5-15 Hz motor band")],
            T("低频运动学约束", "Smooth Kinematics"),
            False,
        ),
        (
            "encode",
            T("SPARC 构音反演", "SPARC Inversion"),
            [T("50 Hz / 14 维声道轨迹", "50 Hz, 14-dim tract"), T("声门基频 + 构音解耦", "Pitch + tract split")],
            T("物理可解释因子", "Interpretable"),
            False,
        ),
        (
            "decode",
            T("Sylber 2.0 音节压缩", "Sylber 2.0 Syllables"),
            [T("沿音节边界压至 4.5 Hz", "Syllabic 4.5 Hz rate"), T("仅 54 bps 驱动重建", "54 bps synthesis")],
            T("仅限人声发声器官", "Human Vocal Only"),
            False,
        ),
    ]

    # Q3: 10 ms Streaming Microelectrode / ECoG BCI
    q3_steps = [
        (
            "input",
            T("微电极 / ECoG 尖峰", "Spikes / ECoG Grid"),
            [T("256 通道 6v/4/55b 区", "256-ch 6v/4/55b"), T("ECoG 80 ms 增量", "ECoG 80 ms step")],
            T("高信噪比皮层传感", "Cortical Sensing"),
            False,
        ),
        (
            "backbone",
            T("因果神经流式解码", "Causal Neural Dec."),
            [T("跳过文本 10 ms 直出", "10 ms text-free"), T("保留疑问升调与哼唱", "Pitch & singing")],
            T("vs 离线 3,630 ms", "vs 3,630 ms batch"),
            False,
        ),
        (
            "output",
            T("密码词安全门控发声", "Codeword-Gated Voice"),
            [T("内心言语口令解锁", "Inner-speech unlock"), T("实测门控准率 >98%", ">98% gate accuracy")],
            T("防私密思绪泄露", "Privacy Gate"),
            True,
        ),
    ]

    # Q4: Bioacoustics (Perch 2.0) & Industrial Bearing (DCASE BPFO)
    q4_steps = [
        (
            "input",
            T("宽带传感 + 高频带通", "Wideband + HF Band"),
            [T(">=32 kHz 防折叠伪影", ">=32 kHz no alias"), T("轴承 2–6.5 kHz 载波", "2-6.5 kHz carrier")],
            T("破 16k/80-Mel 牢笼", "Break 80-Mel Cage"),
            False,
        ),
        (
            "encode",
            T("Perch 2.0 / 希尔伯特", "Perch 2.0 / Hilbert"),
            [T("14,597 物种满秩迁移", "14.6k spp full-rank"), T("希尔伯特包络脱载波", "Hilbert envelope")],
            T("海洋 5-shot 98.7%", "Marine 98.7%"),
            False,
        ),
        (
            "output",
            T("BPFO 与马氏距离", "BPFO & Mahalanobis"),
            [T("BPFO 107.3/107.8 Hz", "BPFO 107.3/107.8 Hz"), T("DCASE 双中心抗偏移", "DCASE dual-center")],
            T("破安静轴 100x 膨胀", "Fixes 100x Shift"),
            False,
        ),
    ]

    p1, ch1 = _plan_quad(q1_steps)
    p2, ch2 = _plan_quad(q2_steps)
    p3, ch3 = _plan_quad(q3_steps)
    p4, ch4 = _plan_quad(q4_steps)

    row1_ch = max(ch1, ch2)
    row2_ch = max(ch3, ch4)
    row1_h = 24.0 + 10.0 + row1_ch + 10.0
    row2_h = 24.0 + 10.0 + row2_ch + 10.0

    header_end = _estimate_header_height(pick_text(title, lang), pick_text(subtitle, lang), W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(pick_text(footer, lang), W, PAD_X, lang)

    total_h = header_end + row1_h + q_gap_y + row2_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=pick_text(title, lang), desc=pick_text(subtitle, lang), lang=lang)
    y0 = canvas.draw_arch_header(pick_text(title, lang), pick_text(subtitle, lang), pad_x=PAD_X)

    quad_defs = [
        (
            PAD_X,
            y0,
            row1_h,
            row1_ch,
            T("域偏移 1 · 临床健康与非典型语音", "Domain 1: Clinical Health & Atypical Speech"),
            "encode",
            T("HeAR / OPERA / VSA", "HeAR / OPERA / VSA"),
            q1_steps,
            p1,
            ("data", "data"),
        ),
        (
            PAD_X + qw + q_gap_x,
            y0,
            row1_h,
            row1_ch,
            T("域偏移 2 · 物理构音运动学反演", "Domain 2: Articulatory Kinematics Inversion"),
            "decode",
            T("SPARC / Sylber 2.0", "SPARC / Sylber 2.0"),
            q2_steps,
            p2,
            ("data", "data"),
        ),
        (
            PAD_X,
            y0 + row1_h + q_gap_y,
            row2_h,
            row2_ch,
            T("域偏移 3 · 10 ms 因果流式脑机语音 BCI", "Domain 3: 10 ms Streaming Microelectrode / ECoG BCI"),
            "backbone",
            T("10 ms 因果 / 密码词门", "10 ms / Codeword"),
            q3_steps,
            p3,
            ("data", "control"),
        ),
        (
            PAD_X + qw + q_gap_x,
            y0 + row1_h + q_gap_y,
            row2_h,
            row2_ch,
            T("域偏移 4 · 宽带生物声学与工业轴承异常检测", "Domain 4: Wideband Bioacoustics & Industrial Bearings"),
            "output",
            T("Perch 2.0 / DCASE", "Perch 2.0 / DCASE"),
            q4_steps,
            p4,
            ("data", "data"),
        ),
    ]

    for qx, qy, qh, qch, qtitle, qrole, qbadge, steps, plans, arrow_kinds in quad_defs:
        y_in = _draw_panel_container(canvas, qx, qy, qw, qh, qtitle, role=qrole, lang=lang, right_badge=qbadge)
        sx = qx + 10.0
        boxes = []
        for (role, _, _, bdg, is_dash), plan in zip(steps, plans):
            boxes.append(_draw_card(canvas, sx, y_in, sw3, qch, plan, role=role, badge=bdg, lang=lang, dashed=is_dash))
            sx += sw3 + step_gap
        draw_bus_arrow(canvas, boxes[0][2] + 1.0, y_in + qch / 2.0, boxes[1][0] - 2.0, y_in + qch / 2.0, kind=arrow_kinds[0], routing="straight", lang=lang)
        draw_bus_arrow(canvas, boxes[1][2] + 1.0, y_in + qch / 2.0, boxes[2][0] - 2.0, y_in + qch / 2.0, kind=arrow_kinds[1], routing="straight", lang=lang)

    y_end = y0 + row1_h + q_gap_y + row2_h + 10.0
    y_end = draw_arch_legend_bar(canvas, y_end, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(pick_text(footer, lang), y_end, pad_x=PAD_X, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Exported Native Bilingual Registry
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]] = [
    ("svg_arch_ch14_serving_vllm_sglang_voxserve.svg", build_arch25_serving),
    ("svg_arch_ch16_deepfake_tfl_watermark_stack.svg", build_arch26_deepfake_watermark),
    ("svg_arch_ch17_continuous_diffusion_full_map.svg", build_arch27_continuous_diffusion),
    ("svg_arch_ch18_spatial_array_aut_hearing_aid.svg", build_arch28_spatial_array_hearing_aid),
    ("svg_arch_ch19_avatar_vgui_audiovla_systems.svg", build_arch29_avatar_vgui_audiovla),
    ("svg_arch_ch20_bci_sparc_bio_industrial.svg", build_arch30_bci_sparc_bio_industrial),
]


if __name__ == "__main__":
    for fname, builder in SPECS:
        for lg in ("zh", "en"):
            _, c = builder(lg)
            print(f"{fname} [{lg}]: {c.width:.1f} x {c.height:.1f}")
