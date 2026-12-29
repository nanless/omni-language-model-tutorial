#!/usr/bin/env python3
"""Native bilingual architecture SVG renderers (Wave 2 Module 08: ARCH-43 .. ARCH-47).

Covers Vol.2 systems & frontiers:
  1. svg_arch_hb06_eval_license_4layer_gate.svg  (ARCH-43, HB-06 §1)
  2. svg_arch_hb07_four_workshops_capstone_map.svg (ARCH-44, HB-07 §1)
  3. svg_arch_hb04_quant_distill_edge_stacks.svg (ARCH-45, HB-04 §5)
  4. svg_arch_hb06_safety_guardrails_privacy.svg (ARCH-46, HB-06 §4)
  5. svg_arch_ch18_neural_se_separation_routes.svg (ARCH-47, Ch18 §18.2)

Exports:
  SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]]
"""
from __future__ import annotations

from typing import Callable, Sequence

from .arch_primitives import (
    ACCENT_GREEN,
    ACCENT_RED,
    ArchSvgCanvas,
    BilingualText,
    DEFAULT_ARCH_WIDTH,
    T,
    _estimate_footer_height,
    _estimate_header_height,
    _estimate_legend_height,
    draw_arch_badge,
    draw_arch_legend_bar,
    draw_bus_arrow,
    measure_text,
    pick_text,
    role_style,
    wrap_text_lang,
)
from .layouts import PALETTE

W: float = DEFAULT_ARCH_WIDTH
PAD_X: float = 20.0


# ---------------------------------------------------------------------------
# Compact Card & Band Layout Helpers (Zero-Overflow, Dual-Language Exact Fit)
# ---------------------------------------------------------------------------

def _wrap_card_content(
    title: BilingualText,
    lines: Sequence[BilingualText],
    card_w: float,
    lang: str,
    *,
    title_size: float = 11.0,
    body_size: float = 10.0,
    has_badge: bool = False,
    inner_pad_x: float = 10.0,
) -> tuple[list[str], list[list[str]], float, float]:
    """Wrap card title and body lines cleanly and return (t_lines, b_lines, header_h, total_h)."""
    avail_w = max(56.0, card_w - 2.0 * inner_pad_x - 2.0)
    t_safety = 1.14 if lang == "en" else 1.15
    b_safety = 1.10 if lang == "en" else 1.12

    t_lines = wrap_text_lang(title, avail_w, lang, font_size=title_size, bold=True, safety=t_safety)
    if not t_lines:
        t_lines = [pick_text(title, lang)]
    header_h = max(24.0, len(t_lines) * (title_size * 1.32) + 8.0)

    b_wrapped: list[list[str]] = []
    body_h = 0.0
    line_step = body_size * 1.36
    for ln in lines:
        wls = wrap_text_lang(ln, avail_w, lang, font_size=body_size, safety=b_safety)
        if wls:
            b_wrapped.append(wls)
            body_h += len(wls) * line_step + 2.5
    if body_h > 0.0:
        body_h -= 2.5

    badge_h = 22.0 if has_badge else 0.0
    total_h = header_h + (7.0 if b_wrapped else 4.0) + body_h + badge_h + 8.0
    return t_lines, b_wrapped, header_h, max(54.0, total_h)


def _draw_card(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    role: str,
    t_lines: Sequence[str],
    b_wrapped: Sequence[Sequence[str]],
    header_h: float,
    lang: str,
    badge: BilingualText | None = None,
    badge_role: str | None = None,
    title_size: float = 11.0,
    body_size: float = 10.0,
    dashed: bool = False,
    inner_pad_x: float = 10.0,
) -> tuple[float, float, float, float]:
    """Draw a publication-grade semantic architecture card with crisp header & optional bottom badge."""
    st = role_style(role)
    canvas.rect(
        x,
        y,
        w,
        h,
        fill=PALETTE["surface"],
        stroke=st["stroke"],
        stroke_width=1.35,
        rx=6.5,
        dash="5,3" if dashed else "",
    )
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, header_h, fill=st["fill"], stroke="none", rx=5.5)
    if header_h > 10.0:
        canvas.rect(x + 1.0, y + header_h - 5.0, w - 2.0, 6.0, fill=st["fill"], stroke="none")
    canvas.line(
        x + 1.0,
        y + header_h + 1.0,
        x + w - 1.0,
        y + header_h + 1.0,
        stroke=st["border_soft"],
        stroke_width=0.9,
    )
    canvas.multiline_text(
        x + w / 2.0,
        y + 1.0 + header_h / 2.0,
        t_lines,
        size=title_size,
        line_height=1.28,
        fill=st["text"],
        weight=700,
        anchor="middle",
        v_align="middle",
    )

    cur_y = y + header_h + 7.5
    for wls in b_wrapped:
        th = canvas.multiline_text(
            x + inner_pad_x,
            cur_y,
            wls,
            size=body_size,
            line_height=1.34,
            fill=PALETTE["ink_2"],
            anchor="start",
            v_align="top",
        )
        cur_y += th + 2.5

    if badge is not None:
        _draw_safe_badge(
            canvas,
            x + w / 2.0,
            y + h - 13.0,
            badge,
            role=badge_role or role,
            lang=lang,
            font_size=9.5,
            anchor="middle",
            max_w=w - 12.0,
        )
    return (x, y, x + w, y + h)


def _draw_safe_badge(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    text: BilingualText,
    *,
    role: str = "encode",
    lang: str = "zh",
    font_size: float = 9.5,
    anchor: str = "middle",
    mono: bool = False,
    max_w: float | None = None,
) -> tuple[float, float, float, float]:
    """Draw a generous-padding semantic badge guaranteed not to overflow its rect in Chrome."""
    s = pick_text(text, lang)
    eff_size = max(float(font_size), 9.5)
    st = role_style(role)
    safety = 1.26 if lang == "en" else 1.28
    tw = measure_text(s, lang, font_size=eff_size, mono=mono, bold=True, safety=safety)
    bw = tw + 16.0
    if max_w is not None and bw > max_w:
        bw = max_w
    bh = eff_size + 8.5
    if anchor == "middle":
        bx = x - bw / 2.0
    elif anchor == "end":
        bx = x - bw
    else:
        bx = x
    by = y - bh / 2.0
    canvas.rect(bx, by, bw, bh, fill=st["fill"], stroke=st["stroke"], stroke_width=1.0, rx=4.0)
    canvas.text(
        bx + bw / 2.0,
        y,
        s,
        size=eff_size,
        fill=st["text"],
        weight=700,
        anchor="middle",
        mono=mono,
    )
    return (bx, by, bw, bh)


def _draw_band_container(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: BilingualText,
    role: str,
    lang: str,
    right_badge: BilingualText | None = None,
    right_badge_role: str | None = None,
    dashed: bool = True,
) -> None:
    """Draw a top-titled band container for upper/lower architectural panels."""
    st = role_style(role)
    canvas.rect(
        x,
        y,
        w,
        h,
        fill=st["tint"],
        stroke=st["stroke"],
        stroke_width=1.25,
        rx=8.5,
        dash="6,3.5" if dashed else "",
    )
    t_str = pick_text(title, lang)
    t_w = measure_text(t_str, lang, font_size=10.5, bold=True, safety=1.26) + 18.0
    t_box_w = min(t_w, w - 210.0 if right_badge else w - 20.0)
    canvas.rect(x + 10.0, y + 6.0, t_box_w, 19.0, fill=st["header_bg"], stroke="none", rx=4.5)
    canvas.text(x + 18.0, y + 15.5, t_str, size=10.5, fill=st["text"], weight=700, anchor="start")
    if right_badge is not None:
        _draw_safe_badge(
            canvas,
            x + w - 10.0,
            y + 15.5,
            right_badge,
            role=right_badge_role or role,
            lang=lang,
            font_size=9.5,
            anchor="end",
        )


# ---------------------------------------------------------------------------
# ARCH-43: HB-06 §1 Full-Stack Audio Eval & 278-Repo 4-Layer License Gate
# Limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def render_arch43_eval_license_gate(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "全栈音频评测防污染流水线与 278 仓四层许可门禁（HB-06）",
        "Full-Stack Audio Evaluation Pipeline & 278-Repo 4-Layer License Gate (HB-06)",
    )
    subtitle = T(
        "上栏：八要素同口径防污染评测底座与 SIM-o/SIM-r 共偏核验；下栏：代码、权重、上游数据与运行时依赖四层商用拦截闸门",
        "Top: 8-element leakage-free evaluation pipeline with SIM-o/SIM-r vocoder-bias audit; Bottom: 4-layer license gate across code, weights, data & runtime deps",
    )
    footer = T(
        "上线双底线：单点高分缺 95% CI 或仅报 SIM-r 均判无效；四层许可任一命中 L01-L29 红线即 fail-closed 拦截，杜绝 MIT 壳藏 NC 语料。",
        "Dual release bar: point scores without 95% CI or SIM-r alone are invalid; any L01-L29 hit across the 4 license layers triggers fail-closed blocking.",
    )

    # Upper band: 5 horizontal pipeline cards
    eval_specs = [
        (
            "input",
            T("1. 三隔离数据集", "1. 3-Way Isolated Splits"),
            [
                T("说话人 / 会话 / 设备严格隔离", "Strict speaker/session/device splits"),
                T("禁用已饱和历史榜单作主判据", "Ban saturated benchmarks as primary"),
            ],
            T("防泄露底座", "Anti-Leakage"),
        ),
        (
            "encode",
            T("2. 双边同口径归一化", "2. Symmetric Normalization"),
            [
                T("参考与假设走同一文本正则脚本", "Same regex for ref & hypothesis"),
                T("中英混读锁 MER/CER/WER 逐词 diff", "Lock MER/CER/WER token diff"),
            ],
            T("零口径漂移", "Same Script"),
        ),
        (
            "backbone",
            T("3. 五路客观与裁判打分", "3. 5-Track Objective + Judge"),
            [
                T("WER · UTMOS · SIM · FAD · 盲听 CMOS", "WER, UTMOS, SIM, FAD & blind CMOS"),
                T("禁止单维预测器替代同组人工盲听", "No single MOS proxy over human CMOS"),
            ],
            T("五维交叉", "5-Track Eval"),
        ),
        (
            "decode",
            T("4. Bootstrap 95% CI", "4. Bootstrap 95% CI"),
            [
                T("配对重采样计算区间与显著性", "Paired bootstrap CI & significance"),
                T("同步披露样本量 N 与硬件并发路数", "Report sample N & hardware SKU"),
            ],
            T("统计显著", "Paired CI"),
        ),
        (
            "output",
            T("5. 声码器共偏核验", "5. Vocoder Co-Bias Audit"),
            [
                T("并列拆检 SIM-o 原声与 SIM-r 重编码", "Split SIM-o (orig) vs SIM-r (re-enc)"),
                T("拦截有损染色反超真冠军 (+0.06)", "Catch +0.06 codec coloration bias"),
            ],
            T("评测放行", "Eval Pass"),
        ),
    ]

    # Lower band: 4 license gates + 1 final L01-L29 verdict
    lic_specs = [
        (
            "input",
            T("第 1 层 · 代码许可", "L1: Code License"),
            [
                T("核查根目录 LICENSE 与子模块", "Audit root LICENSE & submodules"),
                T("警惕缺根许可(L14)与 AGPL 界面(L09)", "Flag missing root (L14) / AGPL UI (L09)"),
            ],
            T("MIT / Apache-2.0", "MIT / Apache-2.0"),
        ),
        (
            "encode",
            T("第 2 层 · 权重许可", "L2: Weight License"),
            [
                T("防同仓分裂(L01 3B / L03 Voxtral-TTS)", "Catch split weights (L01 3B / L03 TTS)"),
                T("核查营收/MAU/地域限制(L15-L18)", "Check ARR/MAU/region caps (L15-L18)"),
            ],
            T("商用权重核验", "Weight Audit"),
        ),
        (
            "backbone",
            T("第 3 层 · 上游数据 NC", "L3: Upstream Data NC"),
            [
                T("拦截原版 Emilia / WavCaps NC 传染", "Block Emilia / WavCaps NC taint"),
                T("白名单切分(如 Emilia-YODAS CC-BY)", "Whitelist clean shards (Emilia-YODAS)"),
            ],
            T("L05-L06 红线", "L05-L06 Redline"),
        ),
        (
            "decode",
            T("第 4 层 · 运行时依赖", "L4: Runtime Deps"),
            [
                T("Mimi CC-BY / OpenMDW / InsightFace", "Mimi CC-BY / OpenMDW / InsightFace"),
                T("LiveKit(L07)与 TEN 限制条款(L08)", "LiveKit (L07) & TEN clauses (L08)"),
            ],
            T("L07-L12 红线", "L07-L12 Redline"),
        ),
        (
            "accent_red",
            T("L01-L29 审计红线闸", "L01-L29 Audit Gate"),
            [
                T("278 锁定仓全量 SBOM（210 启用 / 68 隔离）", "278-repo SBOM (210 active / 68 isolated)"),
                T("四层全绿放行；任一违规即阻断", "4x green to ship; any hit blocks"),
            ],
            T("Fail-Closed", "Fail-Closed"),
        ),
    ]

    avail_w = W - 2.0 * PAD_X
    band_pad_x = 12.0
    gap_x = 20.0
    card_w = (avail_w - 2.0 * band_pad_x - 4.0 * gap_x) / 5.0

    eval_wrapped = [
        _wrap_card_content(t, lns, card_w, lang, title_size=10.8, body_size=9.8, has_badge=True, inner_pad_x=9.0)
        for _, t, lns, _ in eval_specs
    ]
    eval_card_h = max(item[3] for item in eval_wrapped)
    band1_h = 34.0 + eval_card_h + 14.0

    lic_wrapped = [
        _wrap_card_content(t, lns, card_w, lang, title_size=10.8, body_size=9.8, has_badge=True, inner_pad_x=9.0)
        for _, t, lns, _ in lic_specs
    ]
    lic_card_h = max(item[3] for item in lic_wrapped)
    band2_h = 34.0 + lic_card_h + 14.0

    title_s = pick_text(title, lang)
    sub_s = pick_text(subtitle, lang)
    foot_s = pick_text(footer, lang)

    header_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    band_gap = 12.0
    total_h = header_y + band1_h + band_gap + band2_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y_cur = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Draw Band 1
    _draw_band_container(
        canvas,
        PAD_X,
        y_cur,
        avail_w,
        band1_h,
        title=T("上栏 · 八要素防污染评测流水线（含硬件 SKU 与置信区间披露）", "Top Band: 8-Element Anti-Leakage Evaluation Pipeline (w/ Hardware SKU & 95% CI)"),
        role="encode",
        lang=lang,
        right_badge=T("HB-06 §1.1 四红线", "HB-06 Sec 1.1 Redlines"),
        right_badge_role="output",
    )
    cy1 = y_cur + 32.0
    b1_boxes: list[tuple[float, float, float, float]] = []
    for idx, ((role, _, _, badge), (tl, bl, hh, _)) in enumerate(zip(eval_specs, eval_wrapped)):
        cx = PAD_X + band_pad_x + idx * (card_w + gap_x)
        box = _draw_card(
            canvas,
            cx,
            cy1,
            card_w,
            eval_card_h,
            role=role,
            t_lines=tl,
            b_wrapped=bl,
            header_h=hh,
            lang=lang,
            badge=badge,
            title_size=10.8,
            body_size=9.8,
            inner_pad_x=9.0,
        )
        b1_boxes.append(box)
        if idx > 0:
            px2 = b1_boxes[idx - 1][2]
            draw_bus_arrow(
                canvas,
                px2 + 1.0,
                cy1 + eval_card_h / 2.0,
                cx - 2.0,
                cy1 + eval_card_h / 2.0,
                kind="data",
                lang=lang,
                routing="straight",
            )

    y_cur += band1_h + band_gap

    # Draw Band 2
    _draw_band_container(
        canvas,
        PAD_X,
        y_cur,
        avail_w,
        band2_h,
        title=T("下栏 · 278 仓四层开源许可拦截闸门（210 默认启用 / 68 隔离，L01-L29 全检）", "Bottom Band: 278-Repo 4-Layer License Gate (210 Active / 68 Isolated, L01-L29)"),
        role="accent_red",
        lang=lang,
        right_badge=T("HB-06 §3.3 L01-L29", "HB-06 Sec 3.3 L01-L29"),
        right_badge_role="accent_red",
    )
    cy2 = y_cur + 32.0
    b2_boxes: list[tuple[float, float, float, float]] = []
    for idx, ((role, _, _, badge), (tl, bl, hh, _)) in enumerate(zip(lic_specs, lic_wrapped)):
        cx = PAD_X + band_pad_x + idx * (card_w + gap_x)
        box = _draw_card(
            canvas,
            cx,
            cy2,
            card_w,
            lic_card_h,
            role=role,
            t_lines=tl,
            b_wrapped=bl,
            header_h=hh,
            lang=lang,
            badge=badge,
            title_size=10.8,
            body_size=9.8,
            inner_pad_x=9.0,
        )
        b2_boxes.append(box)
        if idx > 0:
            px2 = b2_boxes[idx - 1][2]
            kind = "interrupt" if idx == 4 else "data"
            draw_bus_arrow(
                canvas,
                px2 + 1.0,
                cy2 + lic_card_h / 2.0,
                cx - 2.0,
                cy2 + lic_card_h / 2.0,
                kind=kind,
                lang=lang,
                routing="straight",
            )

    y_cur += band2_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="accent_red")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-44: HB-07 §1 Four Zero-GPU Workshops Capstone End-to-End Map
# Limits: H_zh <= 620, H_en <= 730
# ---------------------------------------------------------------------------

def render_arch44_four_workshops_map(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "四大零 GPU 工程实战营（Workshop 1-4）端到端串联拓扑（HB-07）",
        "Four Zero-GPU Engineering Workshops (WS 1-4) End-to-End Topology (HB-07)",
    )
    subtitle = T(
        "统一由 workshops/conftest.py 挂载 16 kHz PCM16 真实 WAV 资产，贯通全双工交互、红线 CI、清洗回拼与安全急停闭环",
        "Unified 16 kHz PCM16 real WAV assets via workshops/conftest.py linking full-duplex agent, redline CI, SFT stitching, and streaming safety",
    )
    footer = T(
        "全量零 GPU 验收（Stage A < 5 min）：20 项冒烟测试全绿且 4 营 overall_passed = true；Stage B 故障探针全数触发 fail-closed 拦截。",
        "Zero-GPU acceptance (Stage A < 5 min): all 20 smoke tests green with 4-workshop overall_passed = true; Stage B fault probes trigger fail-closed gates.",
    )

    workshops = [
        {
            "role": "encode",
            "header": T("营 1 · 全双工与 MCP", "WS 1: Full-Duplex + MCP"),
            "sub": T("ws01 · 双处理器解耦 (<400 ms)", "ws01: Dual-Processor (<400 ms)"),
            "steps": [
                ("input", T("BargeInFenceProcessor", "BargeInFenceProcessor"), T("上游打断 · event_id 去重 · 代际围栏", "Barge-in, event_id dedup & gen fence")),
                ("encode", T("LLM + 异步 Loopback MCP", "LLM + Async Loopback MCP"), T("0.35 s / 3.0 s 垫话心跳防静默", "0.35 s / 3.0 s filler heartbeats")),
                ("backbone", T("AssistantTurnAssembler", "AssistantTurnAssembler"), T("词级时间戳回滚 · item_id 对齐", "Word-level rollback & item_id sync")),
                ("output", T("TTS + 双声道单时钟取证", "TTS + Dual-Channel Audit"), T("ERLE >= 20 dB · 300-400 ms 灰区", "ERLE >= 20 dB; 300-400 ms gray zone")),
            ],
            "badge": T("Ch9-10 · HB-04", "Ch9-10 / HB-04"),
        },
        {
            "role": "backbone",
            "header": T("营 2 · 听诊与四红线 CI", "WS 2: Probes & Redline CI"),
            "sub": T("ws02 · 编解码听诊与门禁", "ws02: Codec Audit & CI Gate"),
            "steps": [
                ("input", T("声学探针体检", "Acoustic Probes"), T("四声 f0 cents · 4-8 kHz 擦音 · SI-SDR", "4-tone f0 cents, 4-8 kHz fricatives")),
                ("encode", T("双边锁定 MER 归一化", "Symmetric MER Norm"), T("中英混读 MER/CER/WER 逐词 diff", "Bilingual MER/CER/WER token diff")),
                ("backbone", T("实测 JSON 证据落盘", "Measured JSON Evidence"), T("全指标与随机种子绑定 CI 产物", "Bind metrics & seeds to CI artifacts")),
                ("accent_red", T("四红线 CI + Gate 5 SBOM", "4 Redlines CI + Gate 5 SBOM"), T("自动拦截全 INT4 与 NC 语料污染", "Auto-block INT4 buzz & NC taint")),
            ],
            "badge": T("Ch3-4 · Ch15 · HB-06", "Ch3-4 / Ch15 / HB-06"),
        },
        {
            "role": "decode",
            "header": T("营 3 · 清洗、SFT 与回拼", "WS 3: Clean, SFT & Stitch"),
            "sub": T("ws03 · 防遗忘微调三塔回拼", "ws03: Anti-Forgetting SFT"),
            "steps": [
                ("input", T("Emilia 清洗与四层许可", "Emilia Clean & 4L License"), T("PCM16 削波 · SNR · 16x8 MinHash", "PCM16 clip, SNR & 16x8 MinHash")),
                ("encode", T("0% vs 50% 文本回放 LoRA", "0% vs 50% Text Replay LoRA"), T("50% 回放抑制跨模态遗忘退化", "50% replay prevents forgetting")),
                ("decode", T("resolve_and_stitch 回拼", "resolve_and_stitch Merger"), T("解析 checkpoint-N 权重安全映射", "Resolve checkpoint-N shard mapping")),
                ("output", T("三塔全模态权重回拼", "3-Tower Weight Stitching"), T("Thinker + Talker + Token2Wav 复原", "Restore Thinker + Talker + Token2Wav")),
            ],
            "badge": T("Ch11-13 · HB-03", "Ch11-13 / HB-03"),
        },
        {
            "role": "output",
            "header": T("营 4 · 流式、水印与急停", "WS 4: Serving & Safety"),
            "sub": T("ws04 · 压测与安全护栏", "ws04: RTF, Watermark & E-Stop"),
            "steps": [
                ("input", T("流式 RTF_hop 与显存账本", "Streaming RTF_hop & KV"), T("24 GiB FP8 压测 · 端侧回退校验", "24 GiB FP8 budget & edge fallback")),
                ("encode", T("水印抗 RVQ 洗白测试", "Watermark vs RVQ Wash"), T("扩频 vs 潜空间脏纸编码存活对比", "Spread-spectrum vs latent survival")),
                ("backbone", T("鉴伪与隐私匿名化", "Anti-Spoof & Privacy"), T("PartialSpoof TFL · McAdams 极点移位", "PartialSpoof TFL & McAdams shift")),
                ("accent_red", T("BT.1359 与急停安全护栏", "BT.1359 & E-Stop Guard"), T("AV 同步 [-125, +45] ms · 急停净空", "AV sync [-125,+45] ms & E-stop")),
            ],
            "badge": T("Ch14 · Ch16 · Ch19", "Ch14 / Ch16 / Ch19"),
        },
    ]

    avail_w = W - 2.0 * PAD_X
    col_gap = 18.0
    col_w = (avail_w - 3.0 * col_gap) / 4.0
    inner_w = col_w - 18.0
    step_gap = 12.0

    # Measure every sub-step height uniformly per row index so columns align neatly
    col_plans = []
    max_steps_h = 0.0
    for ws in workshops:
        step_layouts = []
        total_sh = 0.0
        for s_role, s_title, s_desc in ws["steps"]:
            tl = wrap_text_lang(s_title, inner_w - 14.0, lang, font_size=10.2, bold=True, safety=1.24)
            dl = wrap_text_lang(s_desc, inner_w - 14.0, lang, font_size=9.6, safety=1.24)
            sh = max(46.0, len(tl) * 13.6 + len(dl) * 13.0 + 14.0)
            step_layouts.append((s_role, tl, dl, sh))
            total_sh += sh
        total_sh += (len(ws["steps"]) - 1) * step_gap
        max_steps_h = max(max_steps_h, total_sh)
        col_plans.append(step_layouts)

    col_head_h = 40.0
    col_h = col_head_h + 10.0 + max_steps_h + 30.0

    title_s = pick_text(title, lang)
    sub_s = pick_text(subtitle, lang)
    foot_s = pick_text(footer, lang)
    header_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    asset_bar_h = 28.0
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    total_h = header_y + asset_bar_h + 14.0 + col_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y_cur = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Top shared real-WAV asset bar
    st_in = role_style("input")
    canvas.rect(PAD_X, y_cur, avail_w, asset_bar_h, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.25, rx=6.0)
    asset_txt = T(
        "共享真实 WAV 资产总线：workshops/conftest.py -> assets/audio/v2/（回退 real_voice/downloaded/，18 段 16 kHz PCM16）-> 注册 ws01..ws04",
        "Shared Real WAV Bus: workshops/conftest.py -> assets/audio/v2/ (fallback real_voice/downloaded/, 18x 16 kHz PCM16) -> ws01..ws04",
    ).pick(lang)
    canvas.text(W / 2.0, y_cur + asset_bar_h / 2.0, asset_txt, size=10.0, fill=st_in["text"], weight=700, anchor="middle")
    asset_bot_y = y_cur + asset_bar_h

    y_cols = asset_bot_y + 14.0
    for c_idx, (ws, step_layouts) in enumerate(zip(workshops, col_plans)):
        cx = PAD_X + c_idx * (col_w + col_gap)
        ast = role_style(ws["role"])
        # Vertical feed arrow from asset bar to each workshop column
        draw_bus_arrow(
            canvas,
            cx + col_w / 2.0,
            asset_bot_y + 1.0,
            cx + col_w / 2.0,
            y_cols - 2.0,
            kind="control",
            lang=lang,
            routing="straight",
            stroke_width=1.4,
        )

        # Outer workshop container
        canvas.rect(cx, y_cols, col_w, col_h, fill=ast["tint"], stroke=ast["stroke"], stroke_width=1.35, rx=8.0)
        canvas.rect(cx + 1.0, y_cols + 1.0, col_w - 2.0, col_head_h, fill=ast["header_bg"], stroke="none", rx=7.0)
        canvas.rect(cx + 1.0, y_cols + col_head_h - 6.0, col_w - 2.0, 7.0, fill=ast["header_bg"], stroke="none")
        canvas.line(cx + 1.0, y_cols + col_head_h + 1.0, cx + col_w - 1.0, y_cols + col_head_h + 1.0, stroke=ast["border_soft"], stroke_width=0.95)
        canvas.text(cx + col_w / 2.0, y_cols + 14.0, pick_text(ws["header"], lang), size=11.4, fill=ast["text"], weight=700, anchor="middle")
        canvas.text(cx + col_w / 2.0, y_cols + 30.0, pick_text(ws["sub"], lang), size=9.6, fill=PALETTE["ink_3"], weight=600, anchor="middle")

        # Sub-step boxes inside each workshop column
        sy = y_cols + col_head_h + 10.0
        sx = cx + 9.0
        for s_idx, (s_role, tl, dl, sh) in enumerate(step_layouts):
            sst = role_style(s_role)
            canvas.rect(sx, sy, inner_w, sh, fill=PALETTE["surface"], stroke=sst["stroke"], stroke_width=1.15, rx=5.5)
            canvas.rect(sx, sy, 4.0, sh, fill=sst["stroke"], stroke="none", rx=2.0)
            ty = sy + 6.0
            th = canvas.multiline_text(sx + 10.0, ty, tl, size=10.2, line_height=1.28, fill=sst["text"], weight=700, v_align="top")
            canvas.multiline_text(sx + 10.0, ty + th + 2.5, dl, size=9.6, line_height=1.30, fill=PALETTE["ink_2"], v_align="top")
            if s_idx > 0:
                draw_bus_arrow(
                    canvas,
                    sx + inner_w / 2.0,
                    sy - step_gap + 1.0,
                    sx + inner_w / 2.0,
                    sy - 1.5,
                    kind="interrupt" if s_role == "accent_red" else "data",
                    lang=lang,
                    routing="straight",
                    stroke_width=1.45,
                )
            sy += sh + step_gap

        # Bottom chapter badge
        _draw_safe_badge(
            canvas,
            cx + col_w / 2.0,
            y_cols + col_h - 14.0,
            ws["badge"],
            role=ws["role"],
            lang=lang,
            font_size=9.5,
            anchor="middle",
            max_w=col_w - 14.0,
        )

        # Horizontal arrow chaining Workshop c_idx-1 -> c_idx
        if c_idx > 0:
            prev_x2 = PAD_X + (c_idx - 1) * (col_w + col_gap) + col_w
            mid_y = y_cols + col_head_h + (col_h - col_head_h) / 2.0
            draw_bus_arrow(
                canvas,
                prev_x2 + 1.0,
                mid_y,
                cx - 2.0,
                mid_y,
                kind="data",
                lang=lang,
                routing="straight",
                stroke_width=1.9,
            )

    y_cur = y_cols + col_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="backbone")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-45: HB-04 §5 Quantization, Few-Step Distillation & 3 Edge Stacks
# Limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def render_arch45_quant_distill_edge(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "量化、少步蒸馏、动态剪枝与三大异构端侧栈全景（HB-04 / Ch14）",
        "Quantization, Few-Step Distillation, Dynamic Pruning & 3 Edge Stacks (HB-04 / Ch14)",
    )
    subtitle = T(
        "上栏：正交旋转消峰、GPU 架构分流量化、少步流蒸馏与周期 KV 刷新；下栏：ExecuTorch、mlx-audio、LiteRT-LM.js 与 Overlap-Add 拼接",
        "Top: Orthogonal rotation, arch-routed quantization, few-step flow distillation & SPAR-K/AudioKV; Bottom: 3 edge runtimes + Overlap-Add vocoder",
    )
    footer = T(
        "三子系统铁律：LLM 骨干重非词义声学验收；音频编码器守 W4A8/动态 INT8；声码器末层留 FP32 防全 INT4 金属蜂鸣，流式块经 Overlap-Add 消咔嗒声。",
        "3-subsystem rule: validate LLM on non-lexical tasks; keep audio encoder at W4A8/INT8; keep vocoder tail FP32 against INT4 buzz & stitch chunks via Overlap-Add.",
    )

    top_specs = [
        (
            "input",
            T("1. 旋转消峰 + 2-bit KV", "1. Rotation + 2-bit KV"),
            [
                T("QuaRot Hadamard / SpinQuant 压离群峰", "QuaRot Hadamard / SpinQuant outliers"),
                T("KIVI 2-bit 非对称 KV 缓存极致压显存", "KIVI 2-bit asymmetric KV compression"),
            ],
            T("抗离群值", "Outlier Smooth"),
        ),
        (
            "encode",
            T("2. GPU 架构分流量化", "2. Arch-Routed Quant"),
            [
                T("A800 (sm_80): W4A16 Marlin / BF16", "A800 (sm_80): W4A16 Marlin / BF16"),
                T("4090/H100 (sm_89/90): FP8; sm_120: NVFP4", "sm_89/90: FP8; Blackwell sm_120: NVFP4"),
            ],
            T("禁 sm_80 原生 FP8", "No sm_80 FP8"),
        ),
        (
            "backbone",
            T("3. 少步蒸馏与特征投机", "3. Few-Step & EAGLE-ASR"),
            [
                T("IntMeanFlow 免 JVP 拉直轨迹(1-4 NFE)", "IntMeanFlow JVP-free 1-4 NFE flow"),
                T("EAGLE-ASR 特征级草稿加速前缀解码", "EAGLE-ASR feature-level draft decode"),
            ],
            T("1-4 NFE 甜点区", "1-4 NFE Sweet Spot"),
        ),
        (
            "decode",
            T("4. 长音频动态剪枝刷新", "4. SPAR-K & AudioKV"),
            [
                T("SPAR-K 每 P 帧全深复位抑制漂移发散", "SPAR-K periodic full-depth reset"),
                T("AudioKV 浅层 25% / 深层 60% 省 53.1%", "AudioKV 25%/60% saves 53.1% KV"),
            ],
            T("稳长程 KV", "Long-Audio KV"),
        ),
    ]

    edge_specs = [
        (
            "encode",
            T("ExecuTorch Delegate 栈", "ExecuTorch Delegate"),
            [
                T("手机/嵌入式 PyTorch 统一导出管线", "Mobile/embedded PyTorch export"),
                T("路由 XNNPACK / CoreML / QNN / Vulkan", "Route XNNPACK / CoreML / QNN / Vulkan"),
            ],
            T("防 NPU 回落 CPU", "Zero CPU Fallback"),
        ),
        (
            "backbone",
            T("mlx-audio 统一内存栈", "mlx-audio Unified Mem"),
            [
                T("Apple Silicon CPU/GPU 零拷贝共享内存", "Apple Silicon zero-copy shared RAM"),
                T("异构 4/8-bit 权重直跑 Thinker+声码器", "Heterogeneous 4/8-bit Thinker+vocoder"),
            ],
            T("Mac / iOS 原生", "Apple Silicon"),
        ),
        (
            "decode",
            T("LiteRT-LM.js 浏览器栈", "LiteRT-LM.js Browser"),
            [
                T("WebGPU 着色器本地并行执行低比特推理", "WebGPU local low-bit shader infer"),
                T("独立 AudioWorklet 线程隔离渲染阻塞", "Isolated AudioWorklet audio thread"),
            ],
            T("零安装零上传", "In-Browser Edge"),
        ),
        (
            "output",
            T("流式声码器 Overlap-Add", "Streaming Overlap-Add"),
            [
                T("三端分块波形经汉宁窗重叠相加拼接", "Hann-windowed overlap-add stitching"),
                T("末两层留 FP32 消除块边界咔嗒声", "FP32 tail removes chunk-edge clicks"),
            ],
            T("平滑连续波形", "Click-Free Audio"),
        ),
    ]

    avail_w = W - 2.0 * PAD_X
    band_pad_x = 12.0
    gap_x = 22.0
    card_w = (avail_w - 2.0 * band_pad_x - 3.0 * gap_x) / 4.0

    top_wrapped = [
        _wrap_card_content(t, lns, card_w, lang, title_size=11.0, body_size=10.0, has_badge=True, inner_pad_x=10.0)
        for _, t, lns, _ in top_specs
    ]
    top_card_h = max(item[3] for item in top_wrapped)
    band1_h = 34.0 + top_card_h + 14.0

    edge_wrapped = [
        _wrap_card_content(t, lns, card_w, lang, title_size=11.0, body_size=10.0, has_badge=True, inner_pad_x=10.0)
        for _, t, lns, _ in edge_specs
    ]
    edge_card_h = max(item[3] for item in edge_wrapped)
    band2_h = 34.0 + edge_card_h + 24.0

    title_s = pick_text(title, lang)
    sub_s = pick_text(subtitle, lang)
    foot_s = pick_text(footer, lang)
    header_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    band_gap = 14.0
    total_h = header_y + band1_h + band_gap + band2_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y_cur = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Band 1: Quantization & Acceleration
    _draw_band_container(
        canvas,
        PAD_X,
        y_cur,
        avail_w,
        band1_h,
        title=T("上栏 · 量化、少步流蒸馏与动态剪枝加速链路", "Top Band: Quantization, Few-Step Distillation & Dynamic Pruning Pipeline"),
        role="backbone",
        lang=lang,
        right_badge=T("HB-04 §5.2 异构量化", "HB-04 Sec 5.2 Quant"),
        right_badge_role="backbone",
    )
    cy1 = y_cur + 32.0
    for idx, ((role, _, _, badge), (tl, bl, hh, _)) in enumerate(zip(top_specs, top_wrapped)):
        cx = PAD_X + band_pad_x + idx * (card_w + gap_x)
        _draw_card(
            canvas,
            cx,
            cy1,
            card_w,
            top_card_h,
            role=role,
            t_lines=tl,
            b_wrapped=bl,
            header_h=hh,
            lang=lang,
            badge=badge,
            title_size=11.0,
            body_size=10.0,
            inner_pad_x=10.0,
        )
        if idx > 0:
            prev_x2 = PAD_X + band_pad_x + (idx - 1) * (card_w + gap_x) + card_w
            draw_bus_arrow(
                canvas,
                prev_x2 + 1.0,
                cy1 + top_card_h / 2.0,
                cx - 2.0,
                cy1 + top_card_h / 2.0,
                kind="data",
                lang=lang,
                routing="straight",
            )

    # Downward handoff arrow connecting Band 1 -> Band 2
    band1_bot = y_cur + band1_h
    y_b2 = band1_bot + band_gap
    draw_bus_arrow(
        canvas,
        W / 2.0,
        band1_bot - 1.0,
        W / 2.0,
        y_b2 + 1.0,
        kind="control",
        lang=lang,
        routing="straight",
        stroke_width=1.6,
    )

    # Band 2: Three Heterogeneous Edge Runtimes + Streaming Vocoder Overlap-Add
    _draw_band_container(
        canvas,
        PAD_X,
        y_b2,
        avail_w,
        band2_h,
        title=T("下栏 · 三大异构端侧运行时与流式声码器 Overlap-Add 拼接", "Bottom Band: 3 Heterogeneous Edge Runtimes & Streaming Overlap-Add Vocoder"),
        role="output",
        lang=lang,
        right_badge=T("HB-04 §6 / Ch14 §14.5", "HB-04 Sec 6 / Ch14.5"),
        right_badge_role="output",
    )
    cy2 = y_b2 + 32.0
    for idx, ((role, _, _, badge), (tl, bl, hh, _)) in enumerate(zip(edge_specs, edge_wrapped)):
        cx = PAD_X + band_pad_x + idx * (card_w + gap_x)
        _draw_card(
            canvas,
            cx,
            cy2,
            card_w,
            edge_card_h,
            role=role,
            t_lines=tl,
            b_wrapped=bl,
            header_h=hh,
            lang=lang,
            badge=badge,
            title_size=11.0,
            body_size=10.0,
            inner_pad_x=10.0,
        )
        # Visual connectors: parallel markers between the 3 edge stacks; bottom bus merges all 3 into Overlap-Add
        if idx in (1, 2):
            prev_x2 = PAD_X + band_pad_x + (idx - 1) * (card_w + gap_x) + card_w
            mid_x = (prev_x2 + cx) / 2.0
            canvas.text(mid_x, cy2 + edge_card_h / 2.0, "||", size=11.5, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)

    # Converging bottom bus: all 3 edge runtimes feed into Streaming Vocoder Overlap-Add
    merge_y = cy2 + edge_card_h + 12.0
    xs_edge = [PAD_X + band_pad_x + i * (card_w + gap_x) + card_w / 2.0 for i in range(4)]
    for ex in xs_edge[:3]:
        canvas.line(ex, cy2 + edge_card_h + 1.0, ex, merge_y, stroke="#2E3A47", stroke_width=1.6)
    draw_bus_arrow(
        canvas,
        xs_edge[0],
        merge_y,
        xs_edge[3],
        cy2 + edge_card_h + 2.0,
        kind="data",
        lang=lang,
        routing="l_hv",
        stroke_width=1.65,
    )

    y_cur = y_b2 + band2_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-46: HB-06 §4 / Ch16 Real-Time Audio Safety Guardrails & Voice Privacy
# Limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def render_arch46_safety_guardrails_privacy(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "实时音频安全纵深护栏与神经声纹匿名化双闭环（HB-06 / Ch16）",
        "Real-Time Audio Safety Defense-in-Depth & Neural Voice Anonymization (HB-06 / Ch16)",
    )
    subtitle = T(
        "上栏：CADV 前置净化、并行 AudioGuard、推理期 SARSteer 与声纹授权四级纵深拦截；下栏：McAdams 极点移位 vs VoicePrivacy 三路解耦",
        "Top: CADV purification, parallel AudioGuard, SARSteer activation steering & voiceprint gate; Bottom: McAdams shift vs VoicePrivacy 3-way disentanglement",
    )
    footer = T(
        "纵深与隐私铁律：纯文本护栏对声文组合伤害漏检 100%，必须声学+语义并行取或；声纹匿名强度须以自适应知情重训攻击者 EER 验收。",
        "Safety & privacy rule: text-only guards miss 100% of audio-text combo harm; voice anonymization must pass adaptive informed-attacker EER evaluation.",
    )

    avail_w = W - 2.0 * PAD_X
    band_pad_x = 12.0
    gap_x = 18.0
    card_w = (avail_w - 2.0 * band_pad_x - 4.0 * gap_x) / 5.0

    # Upper band cards (index 1 is custom parallel AudioGuard dual-probe card)
    guard_specs = [
        (
            "input",
            T("1. 输入音频 + CADV", "1. Input + CADV"),
            [
                T("前景源分离剥离背景扬声器", "Foreground separation strips TV/bg"),
                T("交叉核验：背景注入 80.2% -> 2.9%", "Cross-check cuts injection 80.2%->2.9%"),
            ],
            T("对抗净化", "Purification"),
        ),
        (
            "encode",
            T("2. 并行 AudioGuard", "2. Parallel AudioGuard"),
            [],  # Custom dual sub-box (SoundGuard || ContentGuard)
            T("逻辑 OR 拦截", "Logical OR Gate"),
        ),
        (
            "backbone",
            T("3. 推理期 SARSteer", "3. SARSteer Steering"),
            [
                T("借稀疏自编码特征识别越狱偏移", "SAE safety directions detect drift"),
                T("潜空间实时方向抑制拉回安全区", "Steer hidden activations back safe"),
            ],
            T("激活转向", "Latent Steer"),
        ),
        (
            "decode",
            T("4. 声纹授权门禁", "4. Voiceprint Gate"),
            [
                T("锁定授权说话人白名单与同意书", "Verify authorized speaker consent"),
                T("独立流式音色分类器防克隆滥用", "Streaming voice classifier blocks clone"),
            ],
            T("防克隆滥用", "Consent Gate"),
        ),
        (
            "output",
            T("5. 输出合规拦截", "5. Output Compliance"),
            [
                T("安全音频附抗洗白水印 + C2PA 放行", "Safe audio ships w/ watermark + C2PA"),
                T("任一级越界即触发红线静音截断", "Any stage trip triggers hard mute"),
            ],
            T("Fail-Closed", "Fail-Closed"),
        ),
    ]

    guard_wrapped = [
        _wrap_card_content(t, lns, card_w, lang, title_size=10.6, body_size=9.7, has_badge=True, inner_pad_x=9.0)
        for _, t, lns, _ in guard_specs
    ]
    # Ensure AudioGuard parallel sub-boxes have enough height
    ag_sub1 = wrap_text_lang(
        T("SoundGuard：声学攻击 / 微扰", "SoundGuard: acoustic / HF attacks"),
        card_w - 22.0,
        lang,
        font_size=9.5,
        safety=1.12,
    )
    ag_sub2 = wrap_text_lang(
        T("ContentGuard：语义风险 (漏检 0%)", "ContentGuard: semantic harm (0% miss)"),
        card_w - 22.0,
        lang,
        font_size=9.5,
        safety=1.12,
    )
    ag_sub1_h = max(24.0, len(ag_sub1) * 12.6 + 9.0)
    ag_sub2_h = max(24.0, len(ag_sub2) * 12.6 + 9.0)
    ag_needed_h = guard_wrapped[1][2] + 8.0 + ag_sub1_h + 7.0 + ag_sub2_h + 28.0
    guard_card_h = max(max(item[3] for item in guard_wrapped), ag_needed_h)
    band1_h = 34.0 + guard_card_h + 26.0  # extra 26 px bottom lane for red interrupt bus

    # Bottom band: two side-by-side privacy anonymization comparison panels
    priv_gap = 16.0
    priv_w = (avail_w - 2.0 * band_pad_x - priv_gap) / 2.0
    mc_notes = [
        wrap_text_lang(
            T("机理：零训练微秒级开销，复极点角度幂弯曲（2,546 Hz 不动枢纽）。", "Mechanism: zero-train microsecond LPC pole-angle power warp (2,546 Hz pivot)."),
            priv_w - 22.0,
            lang,
            font_size=9.8,
            safety=1.24,
        ),
        wrap_text_lang(
            T("攻防权衡：无知攻击者 EER 60.6%，但知情重训攻击者骤降至 6.8%。", "Trade-off: 60.6% EER vs ignorant attacker, drops to 6.8% vs informed retraining."),
            priv_w - 22.0,
            lang,
            font_size=9.8,
            safety=1.24,
        ),
    ]
    vp_notes = [
        wrap_text_lang(
            T("机理：三路神经解耦，剔除原声纹特征并注入匿名伪说话人嵌入重合成。", "Mechanism: 3-way neural disentanglement replacing speaker ID with pseudo-voice."),
            priv_w - 22.0,
            lang,
            font_size=9.8,
            safety=1.24,
        ),
        wrap_text_lang(
            T("攻防权衡：强抗自适应知情攻击者；需权衡流式延迟、情感与副语言保真。", "Trade-off: strong vs adaptive attackers; balances streaming latency & emotion."),
            priv_w - 22.0,
            lang,
            font_size=9.8,
            safety=1.24,
        ),
    ]
    notes_h = max(
        sum(len(ln) * 13.4 + 3.0 for ln in mc_notes),
        sum(len(ln) * 13.4 + 3.0 for ln in vp_notes),
    )
    mini_flow_h = 38.0
    priv_card_h = 28.0 + 10.0 + mini_flow_h + 10.0 + notes_h + 10.0
    band2_h = 34.0 + priv_card_h + 12.0

    title_s = pick_text(title, lang)
    sub_s = pick_text(subtitle, lang)
    foot_s = pick_text(footer, lang)
    header_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    band_gap = 12.0
    total_h = header_y + band1_h + band_gap + band2_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y_cur = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Band 1: Real-Time Safety Defense-in-Depth
    _draw_band_container(
        canvas,
        PAD_X,
        y_cur,
        avail_w,
        band1_h,
        title=T("上栏 · 实时音频安全纵深护栏（四级联防 + Fail-Closed 拦截总线）", "Top Band: Real-Time Audio Safety Defense-in-Depth (4-Stage + Fail-Closed Bus)"),
        role="accent_red",
        lang=lang,
        right_badge=T("Ch16 §16.1.4 三道纵深", "Ch16 Sec 16.1.4 Guards"),
        right_badge_role="accent_red",
    )
    cy1 = y_cur + 32.0
    g_boxes: list[tuple[float, float, float, float]] = []
    for idx, ((role, _, _, badge), (tl, bl, hh, _)) in enumerate(zip(guard_specs, guard_wrapped)):
        cx = PAD_X + band_pad_x + idx * (card_w + gap_x)
        if idx == 1:
            # Custom parallel AudioGuard dual-probe card
            box = _draw_card(
                canvas,
                cx,
                cy1,
                card_w,
                guard_card_h,
                role=role,
                t_lines=tl,
                b_wrapped=[],
                header_h=hh,
                lang=lang,
                badge=badge,
                badge_role="accent_red",
                title_size=10.6,
                body_size=9.7,
                inner_pad_x=9.0,
            )
            st_enc = role_style("encode")
            st_red = role_style("accent_red")
            sb_x = cx + 8.0
            sb_w = card_w - 16.0
            sb1_y = cy1 + hh + 8.0
            canvas.rect(sb_x, sb1_y, sb_w, ag_sub1_h, fill=st_enc["tint"], stroke=st_enc["stroke"], stroke_width=1.0, rx=4.5)
            canvas.multiline_text(sb_x + sb_w / 2.0, sb1_y + ag_sub1_h / 2.0, ag_sub1, size=9.5, line_height=1.28, fill=st_enc["text"], weight=600, anchor="middle", v_align="middle")
            sb2_y = sb1_y + ag_sub1_h + 6.0
            canvas.rect(sb_x, sb2_y, sb_w, ag_sub2_h, fill=st_red["tint"], stroke=st_red["stroke"], stroke_width=1.0, rx=4.5)
            canvas.multiline_text(sb_x + sb_w / 2.0, sb2_y + ag_sub2_h / 2.0, ag_sub2, size=9.5, line_height=1.28, fill=st_red["text"], weight=600, anchor="middle", v_align="middle")
        else:
            box = _draw_card(
                canvas,
                cx,
                cy1,
                card_w,
                guard_card_h,
                role=role,
                t_lines=tl,
                b_wrapped=bl,
                header_h=hh,
                lang=lang,
                badge=badge,
                badge_role="accent_red" if idx == 4 else role,
                title_size=10.6,
                body_size=9.7,
                inner_pad_x=9.0,
            )
        g_boxes.append(box)
        if idx > 0:
            prev_x2 = g_boxes[idx - 1][2]
            draw_bus_arrow(
                canvas,
                prev_x2 + 1.0,
                cy1 + guard_card_h / 2.0,
                cx - 2.0,
                cy1 + guard_card_h / 2.0,
                kind="data",
                lang=lang,
                routing="straight",
            )

    # Bottom red interrupt bus inside Band 1: AudioGuard / SARSteer / Voiceprint Gate -> Output Compliance
    bus_y = cy1 + guard_card_h + 13.0
    x_ag = (g_boxes[1][0] + g_boxes[1][2]) / 2.0
    x_ss = (g_boxes[2][0] + g_boxes[2][2]) / 2.0
    x_vp = (g_boxes[3][0] + g_boxes[3][2]) / 2.0
    x_out = (g_boxes[4][0] + g_boxes[4][2]) / 2.0
    # Draw taps down to shared red bus and route into card 5 bottom
    for tap_x in (x_ag, x_ss, x_vp):
        canvas.line(tap_x, cy1 + guard_card_h + 1.0, tap_x, bus_y, stroke=ACCENT_RED, stroke_width=1.5, dash="4,3")
    draw_bus_arrow(
        canvas,
        x_ag,
        bus_y,
        x_out,
        cy1 + guard_card_h + 2.0,
        kind="interrupt",
        lang=lang,
        routing="l_hv",
        stroke_width=1.6,
    )
    bus_lbl = T("越界直连合规急停（静音/拒答）", "Violation trips fail-closed mute").pick(lang)
    lbl_w = measure_text(bus_lbl, lang, font_size=9.5, bold=True, safety=1.16) + 14.0
    lbl_cx = (x_ss + x_vp) / 2.0
    canvas.rect(lbl_cx - lbl_w / 2.0, bus_y - 8.5, lbl_w, 17.0, fill="#FCECEB", stroke=ACCENT_RED, stroke_width=0.9, rx=4.0)
    canvas.text(lbl_cx, bus_y, bus_lbl, size=9.5, fill="#821810", weight=700, anchor="middle")

    y_cur += band1_h + band_gap

    # Band 2: Voice Privacy Anonymization Comparison
    _draw_band_container(
        canvas,
        PAD_X,
        y_cur,
        avail_w,
        band2_h,
        title=T("下栏 · 声纹隐私匿名化双路线对比（传统信号处理 vs 神经三路解耦）", "Bottom Band: Voice Anonymization Comparison (DSP Pole Shift vs Neural Disentanglement)"),
        role="output",
        lang=lang,
        right_badge=T("Ch16 §16.5.2 隐私-效用", "Ch16 Sec 16.5.2 Privacy"),
        right_badge_role="output",
    )
    cy2 = y_cur + 32.0

    # Left panel: Traditional McAdams
    lx = PAD_X + band_pad_x
    st_mc = role_style("decode")
    canvas.rect(lx, cy2, priv_w, priv_card_h, fill=PALETTE["surface"], stroke=st_mc["stroke"], stroke_width=1.3, rx=6.5)
    canvas.rect(lx + 1.0, cy2 + 1.0, priv_w - 2.0, 26.0, fill=st_mc["fill"], stroke="none", rx=5.5)
    canvas.rect(lx + 1.0, cy2 + 21.0, priv_w - 2.0, 6.0, fill=st_mc["fill"], stroke="none")
    canvas.line(lx + 1.0, cy2 + 27.0, lx + priv_w - 1.0, cy2 + 27.0, stroke=st_mc["border_soft"], stroke_width=0.9)
    canvas.text(
        lx + priv_w / 2.0,
        cy2 + 14.0,
        T("传统路线：McAdams 线性共振峰移位（LPC 极点弯曲）", "Legacy: McAdams Linear Formant Shift (LPC Pole Warp)").pick(lang),
        size=10.8,
        fill=st_mc["text"],
        weight=700,
        anchor="middle",
    )
    # 3 mini boxes inside McAdams flow
    mf_y = cy2 + 35.0
    m_gap = 18.0
    m_w = (priv_w - 24.0 - 2.0 * m_gap) / 3.0
    mc_steps = [
        ("input", T("LPC 分析 A(z)", "LPC Analysis A(z)"), T("提取声道复极点", "Extract vocal poles")),
        ("decode", T("极点幂弯曲 φ'", "Pole Warp φ'"), T("sign(φ)|φ|^{α}", "sign(φ)|φ|^{α}")),
        ("output", T("合成 1/Ã(z)", "Synth 1/Ã(z)"), T("保留声带激励", "Keep excitation")),
    ]
    for mi, (mr, mt, md) in enumerate(mc_steps):
        mx = lx + 12.0 + mi * (m_w + m_gap)
        mst = role_style(mr)
        canvas.rect(mx, mf_y, m_w, mini_flow_h, fill=mst["tint"], stroke=mst["stroke"], stroke_width=1.05, rx=4.5)
        canvas.text(mx + m_w / 2.0, mf_y + 12.0, mt.pick(lang), size=9.8, fill=mst["text"], weight=700, anchor="middle")
        canvas.text(mx + m_w / 2.0, mf_y + 27.0, md.pick(lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if mi > 0:
            draw_bus_arrow(canvas, mx - m_gap + 1.0, mf_y + mini_flow_h / 2.0, mx - 2.0, mf_y + mini_flow_h / 2.0, kind="data", lang=lang, routing="straight", stroke_width=1.4)
    ny = mf_y + mini_flow_h + 9.0
    for note_lines in mc_notes:
        nh = canvas.multiline_text(lx + 11.0, ny, note_lines, size=9.8, line_height=1.32, fill=PALETTE["ink_2"], v_align="top")
        ny += nh + 3.0

    # Right panel: Modern VoicePrivacy Neural Disentanglement
    rx = lx + priv_w + priv_gap
    st_vp = role_style("output")
    canvas.rect(rx, cy2, priv_w, priv_card_h, fill=PALETTE["surface"], stroke=st_vp["stroke"], stroke_width=1.3, rx=6.5)
    canvas.rect(rx + 1.0, cy2 + 1.0, priv_w - 2.0, 26.0, fill=st_vp["fill"], stroke="none", rx=5.5)
    canvas.rect(rx + 1.0, cy2 + 21.0, priv_w - 2.0, 6.0, fill=st_vp["fill"], stroke="none")
    canvas.line(rx + 1.0, cy2 + 27.0, rx + priv_w - 1.0, cy2 + 27.0, stroke=st_vp["border_soft"], stroke_width=0.9)
    canvas.text(
        rx + priv_w / 2.0,
        cy2 + 14.0,
        T("现代路线：VoicePrivacy 神经内容 / 音色 / 韵律三路解耦重合成", "Modern: VoicePrivacy Neural Content / Timbre / Prosody Resynthesis").pick(lang),
        size=10.8,
        fill=st_vp["text"],
        weight=700,
        anchor="middle",
    )
    vp_steps = [
        ("encode", T("内容 + 韵律提取", "Content + Prosody"), T("SSL/ASR + F0 能量", "SSL/ASR + F0 energy")),
        ("backbone", T("匿名伪音色替换", "Pseudo-Speaker ID"), T("剥离原声纹嵌入", "Drop source x-vec")),
        ("output", T("神经声码器重合成", "Neural Vocoder"), T("高抗知情攻击 EER", "High informed EER")),
    ]
    for vi, (vr, vt, vd) in enumerate(vp_steps):
        vx = rx + 12.0 + vi * (m_w + m_gap)
        vst = role_style(vr)
        canvas.rect(vx, mf_y, m_w, mini_flow_h, fill=vst["tint"], stroke=vst["stroke"], stroke_width=1.05, rx=4.5)
        canvas.text(vx + m_w / 2.0, mf_y + 12.0, vt.pick(lang), size=9.8, fill=vst["text"], weight=700, anchor="middle")
        canvas.text(vx + m_w / 2.0, mf_y + 27.0, vd.pick(lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if vi > 0:
            draw_bus_arrow(canvas, vx - m_gap + 1.0, mf_y + mini_flow_h / 2.0, vx - 2.0, mf_y + mini_flow_h / 2.0, kind="control" if vi == 1 else "data", lang=lang, routing="straight", stroke_width=1.4)
    ny = mf_y + mini_flow_h + 9.0
    for note_lines in vp_notes:
        nh = canvas.multiline_text(rx + 11.0, ny, note_lines, size=9.8, line_height=1.32, fill=PALETTE["ink_2"], v_align="top")
        ny += nh + 3.0

    y_cur += band2_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-47: Ch18 §18.2 Neural Speech Enhancement & Multi-Speaker Separation (4 Routes)
# Limits: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def render_arch47_neural_se_routes(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    title = T(
        "神经语音增强与多说话人分离四路线对比（Ch18 §18.2）",
        "Four Architectural Routes for Neural Speech Enhancement & Separation (Ch18 Sec 18.2)",
    )
    subtitle = T(
        "对比判别式时频骨干、1-NFE 单步流匹配、冻结 SSL 并行适配器与双通道连续 SSL 统一多任务，标清幻觉风险与极低 SNR 还原度权衡",
        "Compares discriminative T-F backbones, 1-NFE MeanFlowSE, frozen SSL adapters, and dual-channel LLaSE-G1 on hallucination vs extreme-SNR fidelity",
    )
    footer = T(
        "URGENT 指标-感知裂谷：-5 dB 下保留连续声学似然可将音素幻觉降 3.2x（48.2% -> 15.1%）；报数/医疗优先判别式或观测回混，商用须替换 NC 权重。",
        "URGENT metric-perception gap: continuous likelihood cuts -5 dB hallucination 3.2x (48.2%->15.1%); critical digits favor discriminative/OA; replace NC codecs.",
    )

    routes = [
        {
            "role": "input",
            "name": T("路线 1 · 判别式时频骨干", "Route 1: Discriminative T-F"),
            "models": T("TF-GridNet / BSRNN / SpatialNet", "TF-GridNet / BSRNN / SpatialNet"),
            "stages": [
                ("input", T("输入：复数 STFT / 多麦频谱", "Input: Complex STFT / Array"), T("完整保留相位与空间方位线索", "Preserves phase & spatial cues")),
                ("encode", T("机制：时频交叉 / 子带 / 空间建模", "Core: T-F / Subband / Spatial"), T("直接回归实数/复数掩码或谱映射", "Direct mask or complex spec map")),
                ("output", T("特点：0 音素幻觉 · 严格保真", "Output: 0 Hallucination"), T("极低 SNR 易均值模糊与高频过抑制", "Extreme SNR yields mean-blur")),
            ],
            "badge": T("幻觉风险：极低（0%）", "Hallucination: Minimal (0%)"),
            "badge_role": "output",
        },
        {
            "role": "encode",
            "name": T("路线 2 · 单步生成式流匹配", "Route 2: 1-NFE Flow Matching"),
            "models": T("MeanFlowSE (1-NFE 单步生成)", "MeanFlowSE (1-NFE Single-Step)"),
            "stages": [
                ("input", T("输入：带噪谱/潜态 + 噪声先验", "Input: Noisy Spec + Prior"), T("在连续声学流形构造速度场起点", "Starts flow on continuous manifold")),
                ("encode", T("机制：平均速度场 + JVP 拉直", "Core: Mean Velocity + JVP"), T("免教师蒸馏压缩至 1-NFE 单步前向", "Teacher-free 1-NFE single step")),
                ("output", T("特点：低延迟 + 高流形锐度", "Output: Low-Latency Sharp"), T("避开判别式模糊；极噪防擦音畸变", "Avoids blur; watch extreme SNR")),
            ],
            "badge": T("延迟-锐度平衡（1-NFE）", "Latency-Sharpness (1-NFE)"),
            "badge_role": "encode",
        },
        {
            "role": "backbone",
            "name": T("路线 3 · 冻结 SSL + 适配器", "Route 3: Frozen SSL + Adapter"),
            "models": T("Miipher-2 (USM) / SELM / UniSE", "Miipher-2 (USM) / SELM / UniSE"),
            "stages": [
                ("input", T("输入：冻结 USM / WavLM 表征", "Input: Frozen USM / WavLM"), T("连续特征优于 k-means 硬离散量化", "Continuous beats k-means tokens")),
                ("backbone", T("机制：并行轻量适配器 + WaveFit", "Core: Parallel Adapter + WaveFit"), T("Miipher-2 批 8 跑出 RTF = 0.0078", "Miipher-2 hits RTF = 0.0078 (B8)")),
                ("output", T("特点：百万小时离线清洗吞吐", "Output: 1M-Hr Clean Scale"), T("SELM 离散输入 -5 dB 幻觉高达 48.2%", "Discrete SELM: 48.2% hallucination")),
            ],
            "badge": T("吞吐最高（RTF 0.0078）", "Peak Throughput (RTF 0.0078)"),
            "badge_role": "backbone",
        },
        {
            "role": "decode",
            "name": T("路线 4 · 双通道统一多任务", "Route 4: Dual-Ch Unified LM"),
            "models": T("LLaSE-G1 + X-Codec 2.0", "LLaSE-G1 + X-Codec 2.0"),
            "stages": [
                ("input", T("输入：双通道连续 WavLM 特征", "Input: Dual-Ch Cont. WavLM"), T("免任务 ID 统一 SE/TSE/AEC/PLC/分离", "No task ID: SE/TSE/AEC/PLC/Sep")),
                ("decode", T("机制：音频 LM 融合连续置信度", "Core: Audio LM + Cont. Conf."), T("-5 dB 幻觉压降 3.2x 至 15.1%", "Cuts -5 dB hallucination to 15.1%")),
                ("accent_red", T("输出：X-Codec 2.0 声学重建", "Output: X-Codec 2.0 Synth"), T("代码 Apache-2.0；X-Codec2 为 NC 权重", "Apache code; X-Codec2 is CC-BY-NC")),
            ],
            "badge": T("商用须替换 X-Codec2", "Swap X-Codec2 for Comm."),
            "badge_role": "accent_red",
        },
    ]

    # Bottom 2-row trade-off matrix aligned strictly to the 4 route columns
    matrix_rows = [
        (
            T("极低 SNR 权衡", "Extreme-SNR Trade-off"),
            [
                T("最稳内容保真，离流形 MSE 偏高", "Best fidelity; higher off-manifold MSE"),
                T("高自然度与实时性，中度幻觉风险", "Sharp & fast; moderate hallucination"),
                T("连续适配器稳；离散 SELM 幻觉 48.2%", "Cont. steady; discrete SELM 48.2% err"),
                T("连续融合降幻觉 3.2x，强统一 TSE", "3.2x lower hallucination; unified TSE"),
            ],
        ),
        (
            T("推荐落地场景", "Best Deployment Fit"),
            [
                T("医疗/报数验证码、多麦阵列前置", "Digits/medical ASR & array front-end"),
                T("0 至 +15 dB 实时语音通话与会议", "0 to +15 dB live calls & meetings"),
                T("百万小时语料离线提纯（19.2x 省卡）", "1M-hr offline cleaning (19.2x faster)"),
                T("全能前端原型（商用换清白编解码器）", "All-in-one front-end (swap NC codec)"),
            ],
        ),
    ]

    avail_w = W - 2.0 * PAD_X
    col_gap = 14.0
    col_w = (avail_w - 3.0 * col_gap) / 4.0
    inner_w = col_w - 16.0
    stage_gap = 12.0

    route_plans = []
    max_stages_h = 0.0
    for rt in routes:
        st_layouts = []
        tot_h = 0.0
        for sr, st_t, st_d in rt["stages"]:
            tl = wrap_text_lang(st_t, inner_w - 14.0, lang, font_size=10.0, bold=True, safety=1.24)
            dl = wrap_text_lang(st_d, inner_w - 14.0, lang, font_size=9.5, safety=1.24)
            sh = max(44.0, len(tl) * 13.2 + len(dl) * 12.8 + 13.0)
            st_layouts.append((sr, tl, dl, sh))
            tot_h += sh
        tot_h += (len(rt["stages"]) - 1) * stage_gap
        max_stages_h = max(max_stages_h, tot_h)
        route_plans.append(st_layouts)

    col_head_h = 40.0
    col_h = col_head_h + 10.0 + max_stages_h + 28.0

    # Measure bottom comparison matrix
    dim_w = 136.0
    val_w = (avail_w - dim_w) / 4.0
    mat_layouts = []
    mat_total_h = 0.0
    for dim_lbl, vals in matrix_rows:
        dl = wrap_text_lang(dim_lbl, dim_w - 16.0, lang, font_size=9.8, bold=True, safety=1.24)
        vls = [wrap_text_lang(v, val_w - 14.0, lang, font_size=9.5, safety=1.24) for v in vals]
        rh = max(28.0, max([len(dl)] + [len(v) for v in vls]) * 13.2 + 10.0)
        mat_layouts.append((dl, vls, rh))
        mat_total_h += rh

    title_s = pick_text(title, lang)
    sub_s = pick_text(subtitle, lang)
    foot_s = pick_text(footer, lang)
    header_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    legend_roles = ("input", "encode", "backbone", "decode", "output")
    legend_lines = ("data", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, legend_roles, legend_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    total_h = header_y + col_h + 10.0 + mat_total_h + 10.0 + legend_h + 8.0 + footer_h + 12.0
    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y_top = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Draw 4 route columns
    for c_idx, (rt, st_layouts) in enumerate(zip(routes, route_plans)):
        cx = PAD_X + c_idx * (col_w + col_gap)
        ast = role_style(rt["role"])
        canvas.rect(cx, y_top, col_w, col_h, fill=ast["tint"], stroke=ast["stroke"], stroke_width=1.35, rx=8.0)
        canvas.rect(cx + 1.0, y_top + 1.0, col_w - 2.0, col_head_h, fill=ast["header_bg"], stroke="none", rx=7.0)
        canvas.rect(cx + 1.0, y_top + col_head_h - 6.0, col_w - 2.0, 7.0, fill=ast["header_bg"], stroke="none")
        canvas.line(cx + 1.0, y_top + col_head_h + 1.0, cx + col_w - 1.0, y_top + col_head_h + 1.0, stroke=ast["border_soft"], stroke_width=0.95)
        canvas.text(cx + col_w / 2.0, y_top + 14.0, pick_text(rt["name"], lang), size=11.0, fill=ast["text"], weight=700, anchor="middle")
        canvas.text(cx + col_w / 2.0, y_top + 30.0, pick_text(rt["models"], lang), size=9.6, fill=PALETTE["ink_3"], weight=600, anchor="middle")

        sy = y_top + col_head_h + 10.0
        sx = cx + 8.0
        for s_idx, (sr, tl, dl, sh) in enumerate(st_layouts):
            sst = role_style(sr)
            canvas.rect(sx, sy, inner_w, sh, fill=PALETTE["surface"], stroke=sst["stroke"], stroke_width=1.15, rx=5.5)
            canvas.rect(sx, sy, 4.0, sh, fill=sst["stroke"], stroke="none", rx=2.0)
            ty = sy + 6.0
            th = canvas.multiline_text(sx + 10.0, ty, tl, size=10.0, line_height=1.28, fill=sst["text"], weight=700, v_align="top")
            canvas.multiline_text(sx + 10.0, ty + th + 2.5, dl, size=9.5, line_height=1.30, fill=PALETTE["ink_2"], v_align="top")
            if s_idx > 0:
                draw_bus_arrow(
                    canvas,
                    sx + inner_w / 2.0,
                    sy - stage_gap + 1.0,
                    sx + inner_w / 2.0,
                    sy - 1.5,
                    kind="interrupt" if sr == "accent_red" else "data",
                    lang=lang,
                    routing="straight",
                    stroke_width=1.45,
                )
            sy += sh + stage_gap

        _draw_safe_badge(
            canvas,
            cx + col_w / 2.0,
            y_top + col_h - 14.0,
            rt["badge"],
            role=rt["badge_role"],
            lang=lang,
            font_size=9.5,
            anchor="middle",
            max_w=col_w - 14.0,
        )

    # Draw bottom trade-off comparison matrix
    my = y_top + col_h + 10.0
    canvas.rect(PAD_X, my, avail_w, mat_total_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.15, rx=6.5)
    cur_my = my
    for r_idx, (dl, vls, rh) in enumerate(mat_layouts):
        if r_idx > 0:
            canvas.line(PAD_X, cur_my, PAD_X + avail_w, cur_my, stroke=PALETTE["line"], stroke_width=0.9)
        if r_idx % 2 == 1:
            canvas.rect(PAD_X + 1.0, cur_my + 0.5, avail_w - 2.0, rh - 1.0, fill="#FAF9F5", stroke="none")
        canvas.rect(PAD_X + 1.0, cur_my + 0.5, dim_w - 1.0, rh - 1.0, fill=PALETTE["panel"], stroke="none")
        canvas.multiline_text(PAD_X + 10.0, cur_my + rh / 2.0, dl, size=9.8, line_height=1.30, fill=PALETTE["ink"], weight=700, anchor="start", v_align="middle")
        for vi, vl in enumerate(vls):
            vx = PAD_X + dim_w + vi * val_w
            canvas.line(vx, cur_my, vx, cur_my + rh, stroke=PALETTE["line"], stroke_width=0.9)
            canvas.multiline_text(vx + val_w / 2.0, cur_my + rh / 2.0, vl, size=9.5, line_height=1.30, fill=PALETTE["ink_2"], anchor="middle", v_align="middle")
        cur_my += rh

    y_cur = my + mat_total_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=legend_roles, lines=legend_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="backbone")
    return canvas.to_svg(), canvas


SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]] = [
    ("svg_arch_hb06_eval_license_4layer_gate.svg", render_arch43_eval_license_gate),
    ("svg_arch_hb07_four_workshops_capstone_map.svg", render_arch44_four_workshops_map),
    ("svg_arch_hb04_quant_distill_edge_stacks.svg", render_arch45_quant_distill_edge),
    ("svg_arch_hb06_safety_guardrails_privacy.svg", render_arch46_safety_guardrails_privacy),
    ("svg_arch_ch18_neural_se_separation_routes.svg", render_arch47_neural_se_routes),
]
