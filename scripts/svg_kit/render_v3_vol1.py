"""Native bilingual publication SVG renderers for Vol.1 v3 (14 pairs: Ch01-Ch09).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  00  svg_v3_v1_00_funnel_paradigms.svg            (Ch01: 4-layer funnel + 6,000x span + 6 paradigms)
  01  svg_v3_v1_01_hardware_pathologies.svg        (Ch02: 5 capture pathologies + 62.5 ppm drift)
  02  svg_v3_v1_02_front_gate_aec_bifurcation.svg  (Ch03: 3-gate + AEC bifurcation + VAD hangover)
  03  svg_v3_v1_03_conformer_zipformer.svg         (Ch04: Conformer vs FastConformer vs Zipformer)
  04  svg_v3_v1_04_aut_dynamic_window.svg          (Ch04: AuT 12.5->6.25 Hz + 1s/2s/4s/8s FlashAttn)
  05  svg_v3_v1_05_adapters_norm_calib.svg         (Ch04: 5 adapters + Pre-RMSNorm norm calibration)
  06  svg_v3_v1_06_ssl_eight_families.svg          (Ch05: 8 SSL families across 4 pretext tracks)
  07  svg_v3_v1_07_ctc_rnnt_tdt_lattice.svg        (Ch06: CTC -> RNN-T -> Pruned S=5 -> TDT skip)
  08  svg_v3_v1_08_flagship_asr_evolution.svg      (Ch07: Flagship ASR evolution & 4-stage recipe)
  09  svg_v3_v1_09_asr_engineering_pipeline.svg    (Ch08: 5 production ASR loops)
  10  svg_v3_v1_10_simulst_reorder_walkthrough.svg (Ch08: Wait-k / AlignAtt / SeamlessStreaming SOV)
  11  svg_v3_v1_11_speaker_stack_tse.svg           (Ch09: Full speaker stack + PSE/AV-TSE gating)
  12  svg_v3_v1_12_cocktail_table_filter.svg       (Ch09: 3-speaker cocktail table BSS vs PSE vs AV-TSE)
  13  svg_v3_v1_13_avsr_lip_fusion.svg             (Ch09: AVSR 3-step lip fusion + tanh(0)=0 + 3.5 tok/s)
"""
from __future__ import annotations

import math
from typing import Callable

from .arch_primitives import (
    ACCENT_GREEN,
    ACCENT_RED,
    ArchBlockDiagram,
    ArchEdge,
    ArchNode,
    ArchSvgCanvas,
    ArchTopologyCompare,
    CompareLink,
    CompareNode,
    DimensionRow,
    SubsystemGroup,
    T,
    TopologySystem,
    draw_arch_badge,
    draw_arch_legend_bar,
    draw_bus_arrow,
    measure_text,
    pick_text,
    role_style,
    wrap_text_lang,
)
from .layouts import PALETTE, SvgCanvas, _fmt, svg_polyline

V3_WIDTH: float = 1040.0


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
    """Draw a crisp warm-paper panel card with tinted header strip; returns inner (ix, iy, iw, ih)."""
    st = role_style(role)
    canvas.rect(x, y, w, h, fill=PALETTE["surface"], stroke=st["stroke"], stroke_width=1.3, rx=7.0)
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, header_h, fill=st["fill"], stroke="none", rx=6.0)
    canvas.rect(x + 1.0, y + header_h - 5.0, w - 2.0, 6.0, fill=st["fill"], stroke="none")
    canvas.line(x + 1.0, y + header_h + 1.0, x + w - 1.0, y + header_h + 1.0, stroke=st["border_soft"], stroke_width=0.95)
    if badge:
        canvas.text(x + 10.0, y + 1.0 + header_h / 2.0, title, size=11.0, fill=st["text"], weight=700, anchor="start")
        draw_arch_badge(canvas, x + w - 8.0, y + 1.0 + header_h / 2.0, badge, role=role, lang=lang, font_size=9.5, anchor="end")
    else:
        canvas.text(x + w / 2.0, y + 1.0 + header_h / 2.0, title, size=11.0, fill=st["text"], weight=700, anchor="middle")
    return (x + 10.0, y + header_h + 8.0, w - 20.0, h - header_h - 16.0)


# ---------------------------------------------------------------------------
# 00: Four-Layer Auditory Funnel + 6,000x Rate Span + Six Paradigms (Ch01)
# ---------------------------------------------------------------------------

def build_v3_v1_00_funnel_paradigms(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "听觉四层信息漏斗、6,000x 步长倍率与六大架构范式（范式 A～F）",
            "Four-Layer Auditory Funnel, 6,000x Step Ratio, and Six Paradigms (A-F)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：从 24 kHz 物理采样点逐级抽象至 4 tok/s 语义决策，沿因果链推演第 1 章 §1.3 六大架构范式拓扑演化",
            "Guide: Abstracting 24 kHz PCM samples to 4 tok/s semantics and tracing Ch01 §1.3 Paradigms A-F topology evolution",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "核心权衡：漏斗越往下步长越短、推理上下文越长，但副语言/声调/相位细节同步流失；全模态系统必须按任务层级与范式边界选型。",
            "Core trade-off: Lower layers shrink step counts for long-context reasoning yet discard prosody, tone, and phase; select entry layer and paradigm by task.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 646.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top Section: 4-Layer Auditory Information Funnel (left 710 px) + Rate Span Callout (right 274 px)
    sec1_y = y
    sec1_h = 224.0
    funnel_x = pad_x
    funnel_w = 708.0
    span_x = funnel_x + funnel_w + 16.0
    span_w = V3_WIDTH - pad_x - span_x

    canvas.rect(funnel_x, sec1_y, funnel_w, sec1_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=8.0)
    canvas.text(
        funnel_x + 12.0,
        sec1_y + 15.0,
        pick_text(T("A. 听觉四层信息漏斗（时域采样 -> 短时谱 -> 神经表征 -> 语义决策）", "A. Four-Layer Auditory Funnel (Waveform -> Spectrogram -> Neural Reps -> Semantics)"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
        anchor="start",
    )

    layers = [
        (
            "input",
            T("L1 物理声波 PCM", "L1 Raw PCM Wave"),
            T("16-48 kHz · 256-768 kbps", "16-48 kHz · 256-768 kbps"),
            T("完整相位、声景与高频细节，直接建模过长", "Full phase & acoustics; too long for LMs"),
            668.0,
        ),
        (
            "encode",
            T("L2 短时声学特征", "L2 Short-Time Mel"),
            T("50-100 Hz · 10-20 ms 帧移", "50-100 Hz · 10-20 ms hop"),
            T("STFT / Log-Mel 压缩至帧级能量包络", "STFT / Log-Mel frame energy envelope"),
            596.0,
        ),
        (
            "backbone",
            T("L3 神经连续 / 离散码", "L3 Neural / Codec"),
            T("6.25-50 Hz · 0.16-2.2 kbps", "6.25-50 Hz · 0.16-2.2 kbps"),
            T("AuT / SSL 连续向量或 Mimi/FSQ 离散流", "AuT / SSL vectors or Mimi/FSQ discrete tokens"),
            524.0,
        ),
        (
            "output",
            T("L4 语义文本 / 动作", "L4 Semantics / Act"),
            T("3-6 tok/s · ~40-120 bps", "3-6 tok/s · ~40-120 bps"),
            T("文字、意图与工具调用，丢弃音色与副语言", "Text, intent & tool calls; drops speaker timbre"),
            452.0,
        ),
    ]
    ly = sec1_y + 30.0
    lh = 40.0
    lgap = 8.0
    for idx, (role, name_t, rate_t, desc_t, lw) in enumerate(layers):
        st = role_style(role)
        lx = funnel_x + (funnel_w - lw) / 2.0
        canvas.rect(lx, ly, lw, lh, fill=st["fill"], stroke=st["stroke"], stroke_width=1.35, rx=6.0)
        canvas.text(lx + 12.0, ly + 13.0, pick_text(name_t, lang), size=11.0, fill=st["text"], weight=700, anchor="start")
        draw_arch_badge(canvas, lx + lw - 10.0, ly + 13.0, rate_t, role=role, lang=lang, font_size=9.5, anchor="end")
        canvas.text(lx + 12.0, ly + 30.0, pick_text(desc_t, lang), size=10.5, fill=PALETTE["ink_2"], anchor="start")
        if idx < len(layers) - 1:
            mid_x = funnel_x + funnel_w / 2.0
            canvas.line(mid_x, ly + lh + 1.0, mid_x, ly + lh + lgap - 1.5, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")
        ly += lh + lgap

    # Right callout: 6,000x Step-Rate Ratio Meter
    ix, iy, iw, ih = _draw_panel_card(
        canvas,
        span_x,
        sec1_y,
        span_w,
        sec1_h,
        pick_text(T("6,000x 步长倍率跨度", "6,000x Step-Rate Span"), lang),
        role="accent_red",
        lang=lang,
    )
    # Vertical double-arrow scale bar inside right card
    bar_x = ix + 14.0
    bar_y1 = iy + 10.0
    bar_y2 = iy + ih - 58.0
    canvas.line(bar_x, bar_y1, bar_x, bar_y2, stroke=ACCENT_RED, stroke_width=2.2, arrow_end="arch-interrupt", arrow_start="arch-interrupt")
    canvas.text(bar_x + 14.0, bar_y1 + 6.0, "24,000 samples/s (24 kHz)", size=10.5, fill=PALETTE["ink"], weight=700, mono=True)
    canvas.text(bar_x + 14.0, (bar_y1 + bar_y2) / 2.0 - 12.0, "6,000x", size=18.0, fill=ACCENT_RED, weight=700, mono=True)
    canvas.text(
        bar_x + 14.0,
        (bar_y1 + bar_y2) / 2.0 + 10.0,
        pick_text(T("24,000 ÷ 4 tok/s（步长倍率）", "24,000 / 4 tok/s (step ratio)"), lang),
        size=10.5,
        fill=PALETTE["ink_2"],
    )
    canvas.text(
        bar_x + 14.0,
        bar_y2 - 4.0,
        pick_text(T("4 tok/s（自然口语文本步速）", "4 tok/s (spoken text steps)"), lang),
        size=10.5,
        fill=ACCENT_GREEN,
        weight=700,
    )
    note_lines = wrap_text_lang(
        T(
            "口径：6,000x 为步长压缩倍率（非比特率比值），决定了长上下文注意力与 KV 显存边界。",
            "Definition: 6,000x is the step-rate ratio (not bit-rate), setting context & KV limits.",
        ),
        iw - 4.0,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix + 2.0, bar_y2 + 14.0, note_lines, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Bottom Section: Six Architectural Paradigms (A-F) 2x3 Evolution Grid
    sec2_y = sec1_y + sec1_h + 14.0
    canvas.text(
        pad_x + 4.0,
        sec2_y + 8.0,
        pick_text(T("B. 六大架构范式（范式 A～F）拓扑演化全景（与 Ch01 §1.3 一一对应）", "B. Six Architectural Paradigms (A-F) Topology Evolution (Aligned with Ch01 §1.3)"), lang),
        size=11.2,
        fill=PALETTE["ink"],
        weight=700,
        anchor="start",
    )

    grid_y = sec2_y + 22.0
    cols = 3
    cg = 12.0
    rg = 10.0
    cw = (V3_WIDTH - 2 * pad_x - (cols - 1) * cg) / cols
    ch = 106.0

    paradigms = [
        (
            "input",
            T("范式 A · 级联管线", "Paradigm A · Cascaded"),
            "ASR->LLM->TTS",
            T("三段串行（ASR→LLM→TTS），文本智力零损耗、全程留痕；纯文本窄门丢失语气，首响 700-1,500 ms。", "3-stage serial ASR->LLM->TTS; zero IQ loss & auditable, but text gate drops prosody (700-1,500 ms)."),
        ),
        (
            "encode",
            T("范式 B · 连续特征适配器", "Paradigm B · Cont. Adapter"),
            "Enc+Proj->LLM",
            T("连续编码器（Whisper/AuT）经投影直入 LLM（Qwen2-Audio/AF3）；保留副语言，但右侧仅输出文本。", "Continuous encoder + projector -> LLM (Qwen2-Audio/AF3); keeps prosody, text-only output."),
        ),
        (
            "backbone",
            T("范式 C · 离散 Codec 单流融合", "Paradigm C · Single-Stream"),
            "12.5 Hz AR",
            T("离散声码并入文本词表交错自回归（GLM-4-Voice/Step-Audio）；300-800 ms 原生发声，单码本容量有限。", "Interleaves discrete speech tokens in LLM (GLM-4-Voice/Step-Audio); 300-800 ms, single-codebook cap."),
        ),
        (
            "decode",
            T("范式 D · 多流并行延迟自回归", "Paradigm D · Multi-Stream"),
            "Temp + Depth",
            T("对角延迟或时间-深度双层主干（MusicGen/Moshi）；12.5 Hz 原生 L2 全双工、160-250 ms 超低首包。", "Delayed parallel or Temporal+Depth AR (MusicGen/Moshi); 12.5 Hz native L2 duplex, 160-250 ms."),
        ),
        (
            "output",
            T("范式 E · Thinker-Talker 双脑解耦", "Paradigm E · Thinker-Talker"),
            "Dual-Brain",
            T("大脑专职推理、嘴巴直听原声发声（Qwen3/3.5-Omni/MiniCPM-o）；近零语音税且首包 210-250 ms。", "Thinker reasons while Talker hears raw audio (Qwen3/3.5-Omni/MiniCPM-o); near-zero tax, 210-250 ms."),
        ),
        (
            "accent_red",
            T("范式 F · 连续潜空间与扩散生成", "Paradigm F · Cont. / Diffusion"),
            "VAE + Flow",
            T("免离散码本，在连续潜块/谱上流匹配或扩散生成（F5-TTS/VibeVoice/VoxCPM2/DIFFA-2）；音质标杆。", "Tokenizer-free latent flow matching or diffusion (F5-TTS/VibeVoice/VoxCPM2/DIFFA-2); studio fidelity."),
        ),
    ]
    for idx, (role, title_t, badge_t, desc_t) in enumerate(paradigms):
        r, c = divmod(idx, cols)
        px = pad_x + c * (cw + cg)
        py = grid_y + r * (ch + rg)
        pix, piy, piw, _ = _draw_panel_card(
            canvas,
            px,
            py,
            cw,
            ch,
            pick_text(title_t, lang),
            role=role,
            badge=badge_t,
            lang=lang,
            header_h=27.0,
        )
        dlines = wrap_text_lang(desc_t, piw, lang, font_size=10.5)
        canvas.multiline_text(pix, piy + 2.0, dlines, size=10.5, line_height=1.36, fill=PALETTE["ink_2"])

    leg_y = grid_y + 2 * ch + rg + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "interrupt"),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 01: Five Hardware Capture Pathologies + 62.5 ppm Clock Drift (Ch02)
# ---------------------------------------------------------------------------

def build_v3_v1_01_hardware_pathologies(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "真实声学采集五大物理病灶与双晶振 62.5 ppm 漂移失效机理",
            "Five Real-World Audio Capture Pathologies and 62.5 ppm Dual-Clock Drift",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：模型误差常源于声卡与物理链路——OS AGC 泵吸、硬削波、DC 偏置、RIR 拖尾及异步晶振滑出 AEC 滤波窗",
            "Guide: Upstream failures start before the model—OS AGC pumping, hard clipping, DC offset, RIR tail, and async clock drift",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程核查单：采集端先关 OS AGC/NS、留足 -6 dBFS 峰值余量、高通 20 Hz 去 DC，并对播放/采集双时钟启用 ASRC 重采样对齐。",
            "Checklist: Disable OS AGC/NS, keep >= 6 dBFS headroom, apply 20 Hz HPF for DC, and enable ASRC resampling across async playback/capture clocks.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 618.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Row 1: 3 cards (AGC pumping, Hard clipping, DC offset)
    cg = 12.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg) / 3.0
    h1 = 204.0

    # Card 1: OS AGC Pumping
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w3,
        h1,
        pick_text(T("1. OS AGC 泵吸（呼吸效应）", "1. OS AGC Pumping"), lang),
        role="decode",
        badge="Gain Surge",
        lang=lang,
    )
    gy, gh = iy + 4.0, 74.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    ymid = gy + gh / 2.0
    canvas.line(ix + 4.0, ymid, ix + iw - 4.0, ymid, stroke=PALETTE["line_strong"], stroke_width=0.8)
    # Speech burst in middle, rising noise floor in quiet intervals
    pts_agc = []
    for i in range(96):
        u = i / 95.0
        px = ix + 6.0 + u * (iw - 12.0)
        if 0.30 <= u <= 0.62:
            amp = 24.0 * math.sin(math.pi * (u - 0.30) / 0.32)
            val = amp * math.sin(2.0 * math.pi * 16.0 * u)
        elif u < 0.30:
            amp = 4.0 + 14.0 * (u / 0.30)
            val = amp * math.sin(2.0 * math.pi * 43.0 * u) * math.cos(2.0 * math.pi * 19.0 * u)
        else:
            amp = 3.0 + 16.0 * ((u - 0.62) / 0.38)
            val = amp * math.sin(2.0 * math.pi * 47.0 * u) * math.cos(2.0 * math.pi * 23.0 * u)
        pts_agc.append((px, ymid - val))
    svg_polyline(canvas, pts_agc, stroke=role_style("decode")["stroke"], stroke_width=1.45)
    canvas.text(ix + 10.0, gy + 11.0, pick_text(T("静音段底噪被拉升", "Noise pulled up"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    canvas.text(ix + iw - 8.0, gy + 11.0, pick_text(T("开口增益骤降", "Gain ducks"), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="end")
    d1 = wrap_text_lang(
        T(
            "现象：人声停顿后系统自动拉高增益，底噪呼吸起伏。\n后果：破坏 VAD 能量门限与相对响度校准，触发虚假语音段。",
            "Symptom: OS boosts gain during pauses, causing breathing noise.\nImpact: Breaks VAD energy thresholds and triggers false speech.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 8.0, d1, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Card 2: Hard Clipping
    x2 = pad_x + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x2,
        y,
        w3,
        h1,
        pick_text(T("2. 硬削波（满量程饱和）", "2. Hard Clipping"), lang),
        role="accent_red",
        badge="0 dBFS",
        lang=lang,
    )
    gy, gh = iy + 4.0, 74.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    ymid = gy + gh / 2.0
    rail = 19.0
    canvas.line(ix + 4.0, ymid - rail, ix + iw - 4.0, ymid - rail, stroke=ACCENT_RED, stroke_width=1.0, dash="4,3")
    canvas.line(ix + 4.0, ymid + rail, ix + iw - 4.0, ymid + rail, stroke=ACCENT_RED, stroke_width=1.0, dash="4,3")
    canvas.line(ix + 4.0, ymid, ix + iw - 4.0, ymid, stroke=PALETTE["line_strong"], stroke_width=0.7)
    pts_clip = []
    for i in range(96):
        u = i / 95.0
        px = ix + 6.0 + u * (iw - 12.0)
        raw_v = 30.0 * math.sin(2.0 * math.pi * 3.5 * u)
        clipped = max(-rail, min(rail, raw_v))
        pts_clip.append((px, ymid - clipped))
    svg_polyline(canvas, pts_clip, stroke=ACCENT_RED, stroke_width=1.65)
    canvas.text(ix + iw - 8.0, ymid - rail - 8.0, "+1.0 FS", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)
    canvas.text(ix + iw - 8.0, ymid + rail + 9.0, "-1.0 FS", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)
    d2 = wrap_text_lang(
        T(
            "现象：近讲爆音撞上 ADC ±1.0 轨，波峰被削成平顶方波。\n后果：注入 3/5/7 次奇次谐波毛刺，污染高频谱与声纹。",
            "Symptom: Loud peaks hit +/-1.0 ADC rails and flatten cleanly.\nImpact: Injects odd harmonics (3rd/5th/7th), corrupting spectra & SV.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 8.0, d2, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Card 3: DC Offset
    x3 = x2 + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x3,
        y,
        w3,
        h1,
        pick_text(T("3. DC 直流偏置", "3. DC Offset Bias"), lang),
        role="backbone",
        badge="0 Hz Leak",
        lang=lang,
    )
    gy, gh = iy + 4.0, 74.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    ymid = gy + gh / 2.0 + 8.0
    yoff = ymid - 16.0
    canvas.line(ix + 4.0, ymid, ix + iw - 4.0, ymid, stroke=PALETTE["muted"], stroke_width=1.0, dash="4,3")
    canvas.line(ix + 4.0, yoff, ix + iw - 4.0, yoff, stroke=role_style("backbone")["stroke"], stroke_width=0.9, dash="2,2")
    pts_dc = []
    for i in range(90):
        u = i / 89.0
        px = ix + 6.0 + u * (iw - 12.0)
        val = 12.0 * math.sin(2.0 * math.pi * 4.5 * u) * (0.4 + 0.6 * math.sin(math.pi * u))
        pts_dc.append((px, yoff - val))
    svg_polyline(canvas, pts_dc, stroke=role_style("backbone")["stroke"], stroke_width=1.6)
    canvas.text(ix + iw - 8.0, ymid + 10.0, "y = 0", size=9.5, fill=PALETTE["muted"], weight=700, anchor="end", mono=True)
    canvas.text(ix + 8.0, gy + 11.0, "DC = +0.18", size=9.5, fill=role_style("backbone")["text"], weight=700, mono=True)
    d3 = wrap_text_lang(
        T(
            "现象：电路偏压使波形均值长期偏离 0 轴，非对称偏移。\n后果：0 Hz 能量泄漏进低频 Mel，切块拼接产生咔哒爆音。",
            "Symptom: Analog bias shifts waveform mean away from zero.\nImpact: 0 Hz leaks into low Mel bins; chunk splices click loudly.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 8.0, d3, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Row 2: 2 wide cards (RIR Tail + Dual-Clock 62.5 ppm Drift)
    y2 = y + h1 + 14.0
    h2 = 224.0
    w_left = 446.0
    w_right = V3_WIDTH - 2 * pad_x - w_left - cg

    # Card 4: RIR Reverberation Tail
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y2,
        w_left,
        h2,
        pick_text(T("4. 房间冲激响应 RIR 拖尾", "4. Room Impulse Response (RIR) Tail"), lang),
        role="encode",
        badge="RT60 = 0.6 s",
        lang=lang,
    )
    gy, gh = iy + 4.0, 92.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    base_y = gy + gh - 16.0
    canvas.line(ix + 10.0, base_y, ix + iw - 10.0, base_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # Direct path impulse
    dx0 = ix + 28.0
    canvas.line(dx0, base_y, dx0, gy + 14.0, stroke=role_style("encode")["stroke"], stroke_width=2.6)
    canvas.circle(dx0, gy + 14.0, 3.0, fill=role_style("encode")["stroke"])
    canvas.text(dx0 + 6.0, gy + 18.0, pick_text(T("直达声", "Direct"), lang), size=9.5, fill=role_style("encode")["text"], weight=700)
    # Early reflections
    for offset, amp in ((26.0, 44.0), (46.0, 36.0), (68.0, 28.0)):
        canvas.line(dx0 + offset, base_y, dx0 + offset, base_y - amp, stroke=role_style("decode")["stroke"], stroke_width=1.8)
    canvas.text(dx0 + 48.0, gy + 34.0, pick_text(T("早期反射", "Early Refl."), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="middle")
    # Late dense exponential tail
    tail_pts = []
    for i in range(85):
        u = i / 84.0
        px = dx0 + 86.0 + u * (iw - 124.0)
        env = 24.0 * math.exp(-3.4 * u)
        val = env * abs(math.sin(2.0 * math.pi * 19.0 * u))
        tail_pts.append((px, base_y - val))
    svg_polyline(canvas, tail_pts, stroke=PALETTE["ink_3"], stroke_width=1.25)
    canvas.text(dx0 + 185.0, gy + 46.0, pick_text(T("晚期混响指数衰减尾", "Late Diffuse Reverb Tail"), lang), size=9.5, fill=PALETTE["ink_3"], weight=700)
    canvas.text(ix + iw - 12.0, base_y + 9.0, "t (ms)", size=9.5, fill=PALETTE["muted"], anchor="end", mono=True)
    d4 = wrap_text_lang(
        T(
            "机理：y(t) = s(t) * h_RIR(t)，600 ms 拖尾把前一个音节能量糊进后续帧。\n后果：远场语音谱峰模糊、尾音粘连，未经 RIR 数据增广的模型 WER 陡增。",
            "Physics: y(t) = s(t) * h_RIR(t); a 600 ms tail smears syllables across frames.\nImpact: Blurs formants and spikes far-field WER without RIR augmentation.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 8.0, d4, size=10.5, line_height=1.36, fill=PALETTE["ink_2"])

    # Card 5: Dual-Clock 62.5 ppm Drift Sliding Out of 128-Tap AEC Window
    x5 = pad_x + w_left + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x5,
        y2,
        w_right,
        h2,
        pick_text(T("5. 双晶振 62.5 ppm 漂移：3 min 滑出 128 抽头 AEC 窗", "5. Dual-Clock 62.5 ppm Drift: Slides Out of 128-Tap AEC in 3 min"), lang),
        role="accent_red",
        badge="180 > 128 taps",
        lang=lang,
    )
    gy, gh = iy + 4.0, 92.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    # Plot cumulative sample drift vs time (0..3 min) with 128-tap green band & overflow red zone
    px0 = ix + 48.0
    px1 = ix + iw - 18.0
    py_bot = gy + gh - 20.0
    py_top = gy + 12.0
    plot_w = px1 - px0
    plot_h = py_bot - py_top
    # 128-tap safe region (y from 0 to 128 out of 200 max)
    y_128 = py_bot - (128.0 / 200.0) * plot_h
    canvas.rect(px0, y_128, plot_w, py_bot - y_128, fill=role_style("output")["tint"], stroke="none")
    canvas.rect(px0, py_top, plot_w, y_128 - py_top, fill=role_style("accent_red")["tint"], stroke="none")
    canvas.line(px0, y_128, px1, y_128, stroke=ACCENT_RED, stroke_width=1.2, dash="5,3")
    canvas.line(px0, py_bot, px1, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.0)
    canvas.line(px0, py_top, px0, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.0)
    # Drift line: at 16 kHz, 62.5 ppm = 1.0 sample/s => at 180 s (3 min), drift = 180 samples!
    y_180 = py_bot - (180.0 / 200.0) * plot_h
    x_128s = px0 + (128.0 / 180.0) * plot_w
    svg_polyline(canvas, [(px0, py_bot), (x_128s, y_128), (px1, y_180)], stroke=ACCENT_RED, stroke_width=2.1)
    canvas.circle(x_128s, y_128, 3.5, fill=ACCENT_RED)
    canvas.circle(px1, y_180, 3.5, fill=ACCENT_RED)
    canvas.text(px0 - 5.0, y_128, "128", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)
    canvas.text(px0 - 5.0, py_bot, "0", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    canvas.text(px0 + 8.0, py_bot - 12.0, pick_text(T("128 抽头 AEC 滤波窗内（可收敛）", "Inside 128-tap AEC window"), lang), size=9.5, fill=ACCENT_GREEN, weight=700)
    canvas.text(px0 + 8.0, py_top + 9.0, pick_text(T("滑出滤波窗 -> AEC 回声发散！", "Outside window -> AEC diverges!"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    canvas.text(x_128s, py_bot + 10.0, "2.1 min", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(px1, py_bot + 10.0, "3 min (180)", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)
    d5 = wrap_text_lang(
        T(
            "算账：16 kHz 下 62.5 ppm = 1.0 样点/秒；仅 3 分钟累积漂移 180 样点 > 128 抽头窗。\n后果：参考信号与回声脱锁，AEC 自适应滤波器彻底失效，引发全双工自激误打断。",
            "Math: At 16 kHz, 62.5 ppm = 1.0 sample/s; 3 min drifts 180 samples > 128 taps.\nImpact: Reference unlocks from echo, diverging AEC and causing false barge-ins.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 8.0, d5, size=10.5, line_height=1.36, fill=PALETTE["ink_2"])

    leg_y = y2 + h2 + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("interrupt",),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="accent_red")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 02: Three-Layer Front Gate + AEC Bifurcation + VAD Hangover (Ch03)
# ---------------------------------------------------------------------------

def build_v3_v1_02_front_gate_aec_bifurcation(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "三层前端门控、AEC 后双路分叉契约与主流流式 VAD 尾挂对照",
            "Three-Layer Front Gate, Post-AEC Bifurcation Contract, and Streaming VAD Hangover",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：先用线性 AEC 剥离播放回声，再分叉为“保真降噪 -> ASR”与“原声直通 -> 全模态理解”，防止激进降噪抹除副语言",
            "Guide: Strip playback echo via AEC first, then split into mild-SE ASR vs raw-pass Omni paths to protect paralinguistics",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "双路契约红线：全模态情绪/笑声/声景分支严禁串接激进降噪；VAD 尾挂过短会截断清辅音尾音，过长则直接累加全双工响应延迟。",
            "Bifurcation rule: Never feed aggressive SE into Omni emotion/scene paths; short VAD hangover clips unvoiced tails, while long hangover adds latency.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 640.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top Zone: Three-Layer Gate + Post-AEC Bifurcation Flow (y..y+254)
    flow_y = y
    flow_h = 256.0
    canvas.rect(pad_x, flow_y, V3_WIDTH - 2 * pad_x, flow_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=8.0)
    canvas.text(
        pad_x + 12.0,
        flow_y + 15.0,
        pick_text(T("A. 三层前端门控与 AEC 后双路分叉契约（保护副语言与声景信息）", "A. Three-Layer Front Gate & Post-AEC Bifurcation Contract"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    # Left input + L1 AEC
    in_x, in_y, in_w, in_h = pad_x + 14.0, flow_y + 42.0, 152.0, 86.0
    ix, iy, iw, _ = _draw_panel_card(canvas, in_x, in_y, in_w, in_h, pick_text(T("麦阵 / 单麦采集", "Mic Capture"), lang), role="input", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("16/24 kHz 原始流\n含人声+回声+环境", "16/24 kHz raw PCM\nSpeech+echo+scene"), iw, lang, font_size=10.5), size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    ref_x, ref_y, ref_w, ref_h = pad_x + 14.0, flow_y + 158.0, 152.0, 74.0
    ix, iy, iw, _ = _draw_panel_card(canvas, ref_x, ref_y, ref_w, ref_h, pick_text(T("播放参考 x_ref", "Playback x_ref"), lang), role="output", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("同源时钟 / ASRC\n对齐 TTS 输出", "Clock-locked / ASRC\naligned TTS out"), iw, lang, font_size=10.5), size=10.5, line_height=1.32, fill=PALETTE["ink_2"])

    aec_x, aec_y, aec_w, aec_h = in_x + in_w + 26.0, flow_y + 72.0, 166.0, 118.0
    ix, iy, iw, _ = _draw_panel_card(canvas, aec_x, aec_y, aec_w, aec_h, pick_text(T("L1 线性+残差 AEC", "L1 Linear+Res AEC"), lang), role="encode", badge="Gate 1", lang=lang, header_h=25.0)
    canvas.multiline_text(
        ix,
        iy,
        wrap_text_lang(
            T("只扣扬声器线性回声\n保留近端人声与声景\n输出干净残差 e(n)", "Cancels playback echo\nKeeps near speech\nOutputs clean e(n)"),
            iw,
            lang,
            font_size=10.5,
        ),
        size=10.5,
        line_height=1.35,
        fill=PALETTE["ink_2"],
    )

    # Bifurcation Hub
    hub_x = aec_x + aec_w + 30.0
    hub_y = aec_y + aec_h / 2.0
    canvas.circle(hub_x, hub_y, 12.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.8)
    canvas.text(hub_x, hub_y, "Y", size=11.0, fill=role_style("backbone")["text"], weight=700, anchor="middle", mono=True)
    canvas.text(hub_x, hub_y - 22.0, pick_text(T("双路分叉点", "Bifurcation"), lang), size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle")

    # Branch A (Top): L2 Mild SE -> L3 Streaming VAD -> ASR
    ba_y = flow_y + 34.0
    ba_h = 92.0
    se_x, se_w = hub_x + 34.0, 168.0
    ix, iy, iw, _ = _draw_panel_card(canvas, se_x, ba_y, se_w, ba_h, pick_text(T("L2 轻量降噪", "L2 Mild SE"), lang), role="encode", badge="Branch A", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("轻抑稳态噪，控伪影\n防过度抹除擦音/声调", "Mild steady denoise\nPreserves fricatives"), iw, lang, font_size=10.5), size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    vad_x, vad_w = se_x + se_w + 26.0, 166.0
    ix, iy, iw, _ = _draw_panel_card(canvas, vad_x, ba_y, vad_w, ba_h, pick_text(T("L3 流式 VAD 门控", "L3 Streaming VAD"), lang), role="backbone", badge="Gate 3", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("起止判定 + 尾挂缓冲\n拦截静音段 ASR 幻觉", "Onset/offset+hangover\nBlocks silence halluc."), iw, lang, font_size=10.5), size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    asr_x, asr_w = vad_x + vad_w + 26.0, V3_WIDTH - pad_x - 14.0 - (vad_x + vad_w + 26.0)
    ix, iy, iw, _ = _draw_panel_card(canvas, asr_x, ba_y, asr_w, ba_h, pick_text(T("ASR / 端点切分", "ASR / Endpoint"), lang), role="output", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("低噪稳态转写\n低误唤醒率", "Clean streaming\nLow false wake"), iw, lang, font_size=10.5), size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Branch B (Bottom): Raw Direct Bypass -> Omni Understanding
    bb_y = flow_y + 148.0
    bb_h = 92.0
    raw_x, raw_w = se_x, se_w + 26.0 + vad_w
    ix, iy, iw, _ = _draw_panel_card(canvas, raw_x, bb_y, raw_w, bb_h, pick_text(T("原声直通旁路（零激进降噪，保留副语言）", "Raw Direct Bypass (No Aggressive SE)"), lang), role="output", badge="Branch B", lang=lang, header_h=24.0)
    canvas.multiline_text(
        ix,
        iy,
        wrap_text_lang(
            T("完整保留笑声、叹息、语调微颤、背景音乐与环境事件；由 L3 VAD 仅传递时间边界时间戳，不截碎原声特征。", "Preserves laughter, sighs, prosody, music, and scene events; L3 VAD shares boundary timestamps without distorting raw acoustics."),
            iw,
            lang,
            font_size=10.5,
        ),
        size=10.5,
        line_height=1.34,
        fill=PALETTE["ink_2"],
    )

    omni_x, omni_w = asr_x, asr_w
    ix, iy, iw, _ = _draw_panel_card(canvas, omni_x, bb_y, omni_w, bb_h, pick_text(T("全模态 Omni", "Omni Model"), lang), role="decode", lang=lang, header_h=24.0)
    canvas.multiline_text(ix, iy, wrap_text_lang(T("情感/声景理解\n原生音频推理", "Emotion & scenes\nAudio reasoning"), iw, lang, font_size=10.5), size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Arrows
    draw_bus_arrow(canvas, in_x + in_w, in_y + in_h / 2.0, aec_x, aec_y + 34.0, kind="data", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, ref_x + ref_w, ref_y + ref_h / 2.0, aec_x, aec_y + aec_h - 24.0, kind="control", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, aec_x + aec_w, hub_y, hub_x - 12.0, hub_y, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, hub_x + 12.0, hub_y - 4.0, se_x, ba_y + ba_h / 2.0, kind="data", routing="h_mid", via_x=hub_x + 22.0, lang=lang)
    draw_bus_arrow(canvas, hub_x + 12.0, hub_y + 4.0, raw_x, bb_y + bb_h / 2.0, kind="control", routing="h_mid", via_x=hub_x + 22.0, lang=lang)
    draw_bus_arrow(canvas, se_x + se_w, ba_y + ba_h / 2.0, vad_x, ba_y + ba_h / 2.0, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, vad_x + vad_w, ba_y + ba_h / 2.0, asr_x, ba_y + ba_h / 2.0, kind="data", routing="straight", lang=lang)
    draw_bus_arrow(canvas, raw_x + raw_w, bb_y + bb_h / 2.0, omni_x, bb_y + bb_h / 2.0, kind="control", routing="straight", lang=lang)
    # Dashed red forbidden arrow / timestamp cue from VAD down to Branch B
    draw_bus_arrow(
        canvas,
        vad_x + vad_w / 2.0,
        ba_y + ba_h,
        vad_x + vad_w / 2.0,
        bb_y,
        kind="control",
        label=T("仅传边界", "Timestamps"),
        routing="straight",
        lang=lang,
    )

    # Bottom Zone: Streaming VAD Hangover Comparison (arXiv:2610.14607)
    bot_y = flow_y + flow_h + 14.0
    bot_h = 206.0
    canvas.rect(pad_x, bot_y, V3_WIDTH - 2 * pad_x, bot_h, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.15, rx=8.0)
    canvas.text(
        pad_x + 14.0,
        bot_y + 16.0,
        pick_text(T("B. 流式 VAD 尾挂（Hangover）与抗噪/合规特性对照（参考 arXiv:2610.14607 评测框架 · 示意时间轴）", "B. Streaming VAD Hangover, Noise & License Contrast (per arXiv:2610.14607 Protocol · Illustrative Timeline)"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    # Timeline geometry
    tl_x0 = pad_x + 166.0
    tl_w = 516.0
    end_x = tl_x0 + 250.0  # True speech offset t_end
    note_x = tl_x0 + tl_w + 18.0
    note_w = V3_WIDTH - pad_x - 14.0 - note_x

    # Header axis labels
    canvas.text(tl_x0 + 115.0, bot_y + 38.0, pick_text(T("真实语音活跃段", "Ground-Truth Speech"), lang), size=9.8, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.text(end_x + 128.0, bot_y + 38.0, pick_text(T("静默区与尾挂释放窗口 ->", "Silence & Hangover Release ->"), lang), size=9.8, fill=PALETTE["ink_3"], weight=700, anchor="middle")
    canvas.text(note_x, bot_y + 38.0, pick_text(T("工程定位、典型权衡与合规边界", "Engineering Trade-off & License"), lang), size=9.8, fill=PALETTE["ink"], weight=700)

    # Vertical dashed line at t_end
    canvas.line(end_x, bot_y + 46.0, end_x, bot_y + bot_h - 14.0, stroke=ACCENT_RED, stroke_width=1.3, dash="4,3")
    canvas.text(end_x, bot_y + bot_h - 8.0, pick_text(T("语音终点 t_end", "Speech end t_end"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    vad_rows = [
        (
            "Silero-VAD",
            "encode",
            10.0,
            182.0,
            T("尾挂偏宽 (MIT)", "Wider (MIT)"),
            T("轻量通用、默认静音释放较稳，实时打断首包偏慢。", "Lightweight MIT default; conservative release adds lag."),
        ),
        (
            "TEN-VAD",
            "decode",
            4.0,
            82.0,
            T("快收尾 · Non-OSI 限制", "Fast · Non-OSI (L08)"),
            T("尾挂短响应快，但含 Non-OSI 附加限制（禁端侧/禁竞争，L08）。", "Snappy offset, but Non-OSI restrictions (L08: non-compete/edge)."),
        ),
        (
            "FireRedVAD",
            "backbone",
            6.0,
            122.0,
            T("均衡尾挂 (抗强噪)", "Balanced + noise"),
            T("中文/强噪人声场景误触低、起止精准，适合 ASR 前置门控。", "Low false triggers in heavy noise; sharp ASR gating."),
        ),
    ]
    ry = bot_y + 54.0
    rh = 42.0
    for name, role, onset_dx, hang_w, bar_lbl, desc_t in vad_rows:
        st = role_style(role)
        canvas.text(pad_x + 16.0, ry + 16.0, name, size=11.0, fill=st["text"], weight=700, anchor="start")
        # Full track bg
        canvas.rect(tl_x0, ry + 5.0, tl_w, 22.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
        # Active speech detected bar
        canvas.rect(tl_x0 + onset_dx, ry + 6.0, (end_x - tl_x0) - onset_dx, 20.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.1, rx=3.5)
        # Hangover tail bar
        canvas.rect(end_x, ry + 6.0, hang_w, 20.0, fill=st["header_bg"], stroke=st["stroke"], stroke_width=1.1, dash="3,2", rx=3.5)
        canvas.text(tl_x0 + 120.0, ry + 16.0, pick_text(T("活跃检测", "Active"), lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        canvas.text(end_x + hang_w + 8.0, ry + 16.0, pick_text(bar_lbl, lang), size=9.5, fill=st["text"], weight=700, anchor="start")
        # Right trade-off text
        dlines = wrap_text_lang(desc_t, note_w, lang, font_size=10.5)
        canvas.multiline_text(note_x, ry + 16.0, dlines, size=10.5, line_height=1.24, fill=PALETTE["ink_2"], v_align="middle")
        ry += rh + 4.0

    leg_y = bot_y + bot_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 03: Conformer vs Cache-Aware FastConformer vs Zipformer (Ch04)
# ---------------------------------------------------------------------------

def build_v3_v1_03_conformer_zipformer(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "语音编码器三代核心架构：Conformer vs. Cache-Aware FastConformer vs. Zipformer",
            "Three Speech Encoder Architectures: Conformer, Cache-Aware FastConformer, and Zipformer",
        ),
        subtitle=T(
            "导览：从经典 4x Macaron 双向块，演进至 8x 双环缓零重叠流式与 U-Net 六栈降采“一次 QK^T 三用”",
            "Guide: Evolving from 4x Macaron blocks to 8x dual ring-cache streaming and U-Net 6-stack shared-QK^T Zipformer",
        ),
        mode="columns",
        width=V3_WIDTH,
        col_gap=14.0,
        systems=[
            TopologySystem(
                name=T("1. Conformer (Macaron)", "1. Conformer (Macaron)"),
                subtitle=T("4x 降采 · 全局局部兼顾", "4x Subsample · Global + Local"),
                accent_role="input",
                highlight_badge="25 Hz (40 ms)",
                highlight_role="input",
                nodes=[
                    CompareNode(
                        id="cf_stem",
                        role="input",
                        title=T("2D Conv 4x 下采样", "2D Conv 4x Stem"),
                        lines=[T("100 Hz Mel -> 25 Hz 帧序列", "100 Hz Mel -> 25 Hz frames")],
                    ),
                    CompareNode(
                        id="cf_mac",
                        role="encode",
                        title=T("Macaron 半步 FFN + MHSA", "Half-Step FFN + MHSA"),
                        lines=[T("0.5 FFN -> 相对位置多头自注意", "0.5 FFN -> Rel-Pos MHSA")],
                    ),
                    CompareNode(
                        id="cf_conv",
                        role="backbone",
                        title=T("深度可分离 ConvMod + 0.5 FFN", "Depthwise ConvMod + 0.5 FFN"),
                        lines=[T("GLU + 31 核深度卷积 + Swish + LN", "GLU + k=31 DWConv + Swish + LN")],
                    ),
                ],
                summary=T("双向离线精度基准；流式滑窗存在重复计算。", "Strong offline baseline; sliding-window streaming recomputes."),
            ),
            TopologySystem(
                name=T("2. Cache-Aware FastConformer", "2. Cache-Aware FastConformer"),
                subtitle=T("8x 深度可分离 + 双环缓", "8x DW Stem + Dual Ring Cache"),
                accent_role="encode",
                highlight_badge="12.5 Hz · Zero Overlap",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="fc_stem",
                        role="encode",
                        title=T("3级深度可分离 8x Stem", "3-Stage DW 8x Stem"),
                        lines=[T("100 Hz -> 12.5 Hz (80 ms/帧)", "100 Hz -> 12.5 Hz (80 ms/fr)")],
                    ),
                    CompareNode(
                        id="fc_kv",
                        role="backbone",
                        title=T("有界左向 KV 环缓注意力", "Bounded Left KV-Cache Attn"),
                        lines=[T("仅缓存左侧 L 帧 KV，拒绝无限增长", "Caches last L left KV frames; O(1) mem")],
                    ),
                    CompareNode(
                        id="fc_cc",
                        role="output",
                        title=T("因果卷积左上下文环缓", "Causal Conv Left-Context Cache"),
                        lines=[T("仅补 k-1 帧历史状态，块间零重叠", "Pads k-1 past frames; zero chunk overlap")],
                    ),
                ],
                links=[
                    CompareLink(src="fc_stem", dst="fc_kv", kind="data"),
                    CompareLink(src="fc_kv", dst="fc_cc", kind="control", label=T("双环缓接力", "Dual Cache")),
                ],
                summary=T("Parakeet 系列底座；流式推理吞吐提升 2.4-2.8x。", "Parakeet backbone; 2.4-2.8x faster streaming inference."),
            ),
            TopologySystem(
                name=T("3. Zipformer (U-Net 六栈)", "3. Zipformer (6-Stack U-Net)"),
                subtitle=T("多尺度 [1,2,4,8,4,2] + 权重复用", "Multi-Scale [1,2,4,8,4,2]"),
                accent_role="backbone",
                highlight_badge="1x QK^T -> 3x Reuse",
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="zf_unet",
                        role="backbone",
                        title=T("U-Net 六栈 [1, 2, 4, 8, 4, 2]", "U-Net 6 Stacks [1,2,4,8,4,2]"),
                        lines=[T("中层压至 6.25 Hz (8x) 省算力，末栈还原 25 Hz", "Middle stack runs at 6.25 Hz (8x); exits at 25 Hz")],
                    ),
                    CompareNode(
                        id="zf_qk",
                        role="decode",
                        title=T("一次 QK^T 权重三用", "Compute QK^T Once, Reuse 3x"),
                        lines=[T("同一 A 矩阵复用：2x Value 聚合 + 1x NonlinAttn", "Shared A matrix feeds 2x Value + 1x NonlinAttn")],
                    ),
                    CompareNode(
                        id="zf_bn",
                        role="output",
                        title=T("BiasNorm + SwooshR + Bypass", "BiasNorm + SwooshR + Bypass"),
                        lines=[T("防深层归一化退化与梯度消失，收敛更快", "Prevents norm collapse; faster convergence")],
                    ),
                ],
                links=[
                    CompareLink(src="zf_unet", dst="zf_qk", kind="data"),
                    CompareLink(src="zf_qk", dst="zf_bn", kind="control", label=T("残差旁路", "Bypass")),
                ],
                summary=T("同算力下显存更低、WER 更优；流式端侧热门。", "Lower memory & WER at equal FLOPs; edge streaming favorite."),
            ),
        ],
        dimensions=[
            DimensionRow(
                dimension=T("主干帧率", "Frame Rate"),
                values=[T("25 Hz (4x)", "25 Hz (4x)"), T("12.5 Hz (8x)", "12.5 Hz (8x)"), T("50->25->12.5->6.25->12.5->25 Hz", "50->25->12.5->6.25->12.5->25 Hz")],
                highlight_idx=2,
            ),
            DimensionRow(
                dimension=T("流式状态机制", "Streaming State"),
                values=[T("外部滑窗重叠重算", "Overlap recompute"), T("KV + Conv 双环缓零重算", "KV + Conv dual cache"), T("逐栈因果环缓状态", "Per-stack causal cache")],
                highlight_idx=1,
            ),
            DimensionRow(
                dimension=T("核心加速来源", "Speedup Lever"),
                values=[T("局部卷积补足全局注意", "Local conv + global attn"), T("8x 下采样 + 深度卷积 Stem", "8x stem + DWConv"), T("U-Net 压缩 + 一次 QK^T 三用", "U-Net + 3x QK^T reuse")],
                highlight_idx=2,
            ),
        ],
        footer=T(
            "失效边界：8x 降采（80 ms/帧）遇极快语速或密集短词时容易挤占 CTC 帧预算（须配 BPE 大词表或 TDT/LLM 解码）；缓存环长过短会损失远距共指语境。",
            "Boundary: 8x downsampling (80 ms/fr) can starve CTC frames on rapid speech (pair with larger BPE or TDT/LLM); short ring caches lose long-range context.",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 04: AuT Three Generations & Dynamic Block-Diagonal FlashAttention (Ch04)
# ---------------------------------------------------------------------------

def build_v3_v1_04_aut_dynamic_window(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "AuT 音频编码器三代演进（12.5 -> 6.25 Hz）与动态块对角 FlashAttention 窗",
            "AuT Encoder Evolution (12.5 -> 6.25 Hz) and Dynamic Block-Diagonal FlashAttention",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：从第一代 Qwen3-Omni (20M h, 12.5 Hz) 经第二代 Qwen3-ASR (40M h) 至第三代 Qwen3.5-Omni (6.25 Hz)，配合动态块窗流离一体",
            "Guide: Gen 1 Qwen3-Omni (20M h, 12.5 Hz) -> Gen 2 Qwen3-ASR (40M h) -> Gen 3 Qwen3.5-Omni (6.25 Hz) with dynamic block windows",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "失效边界：1 s 窄窗适合 <200 ms 实时交互但削弱跨句共指与噪音自适应；6.25 Hz（160 ms/帧）大幅压缩长音频 KV，但对细粒度音素时间戳精度有折损。",
            "Boundary: 1 s narrow windows suit <200 ms streaming yet weaken cross-sentence context; 6.25 Hz halves long-audio KV at the cost of fine timestamp resolution.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 602.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Left column (474 px): Three generations vertical chain
    left_w = 474.0
    right_x = pad_x + left_w + 16.0
    right_w = V3_WIDTH - pad_x - right_x
    zone_h = 414.0

    canvas.rect(pad_x, y, left_w, zone_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=8.0)
    canvas.text(
        pad_x + 12.0,
        y + 16.0,
        pick_text(T("A. AuT 音频编码器三代压缩演进", "A. Three-Generation AuT Compression Lineage"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    gens = [
        (
            "input",
            T("第一代 · Qwen3-Omni AuT", "Gen 1 · Qwen3-Omni AuT"),
            "20M h · 12.5 Hz (80 ms)",
            T("20M h 预训，3 层 Conv2D 8x 下采样至 12.5 Hz (80 ms)。\n彻底去除 30 s 补零，引入动态块对角 FlashAttention。", "20M h pretrain; 3-layer Conv2D 8x -> 12.5 Hz (80 ms).\nDrops 30 s padding and introduces dynamic block FlashAttention."),
        ),
        (
            "encode",
            T("第二代 · Qwen3-ASR AuT", "Gen 2 · Qwen3-ASR AuT"),
            "40M h · 12.5 Hz (80 ms)",
            T("40M h 多语音频预训，保持 8x 骨架（12.5 Hz / 80 ms）。\n强化多语/方言、歌声伴奏抗噪与 RL 后训练转写能力。", "40M h multilingual pretrain, keeping 8x (12.5 Hz / 80 ms).\nBoosts multilingual/dialect, singing, noise & RL-enhanced ASR."),
        ),
        (
            "output",
            T("第三代 · Qwen3.5-Omni AuT", "Gen 3 · Qwen3.5-Omni AuT"),
            "40M h · 6.25 Hz (160 ms)",
            T("40M h 预训，4 层 Conv2D 16x 压至 6.25 Hz (160 ms)。\n10 min 仅 3,750 步，超低帧率统一流式与长音频理解。", "40M h pretrain; 4-layer Conv2D 16x -> 6.25 Hz (160 ms).\nOnly 3,750 steps/10 min, unifying streaming & long-audio."),
        ),
    ]
    gy = y + 32.0
    gh = 108.0
    ggap = 22.0
    for idx, (role, gtitle, gbadge, gdesc) in enumerate(gens):
        gx = pad_x + 12.0
        gw = left_w - 24.0
        ix, iy, iw, _ = _draw_panel_card(canvas, gx, gy, gw, gh, pick_text(gtitle, lang), role=role, badge=gbadge, lang=lang, header_h=26.0)
        canvas.multiline_text(ix, iy, wrap_text_lang(gdesc, iw, lang, font_size=10.5), size=10.5, line_height=1.36, fill=PALETTE["ink_2"])
        if idx < len(gens) - 1:
            mx = gx + gw / 2.0
            lbl = T("数据翻倍 20M -> 40M h + RL", "2x data (40M h) + RL") if idx == 0 else T("4 层 Conv2D 16x -> 帧率减半", "4L Conv2D 16x -> 1/2 rate")
            draw_bus_arrow(canvas, mx, gy + gh + 1.0, mx, gy + gh + ggap - 1.5, kind="data", label=lbl, routing="straight", lang=lang)
        gy += gh + ggap

    # Right column (510 px): 2x2 Dynamic Block-Diagonal FlashAttention Matrices
    canvas.rect(right_x, y, right_w, zone_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=8.0)
    canvas.text(
        right_x + 12.0,
        y + 16.0,
        pick_text(T("B. 动态块对角 FlashAttention 窗（12.5 Hz 基准帧数；6.25 Hz 减半）", "B. Dynamic Block-Diagonal FlashAttn (12.5 Hz Base; Halved at 6.25 Hz)"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    mw = (right_w - 36.0) / 2.0
    mh = 148.0
    mgap = 12.0
    windows = [
        ("output", "1 s Window", "8 blk x ~13 fr", 8, T("超低延迟实时流式（首包快）", "Ultra-low latency streaming")),
        ("encode", "2 s Window", "4 blk x 25 fr", 4, T("标准实时对话平衡档（常用）", "Balanced realtime default")),
        ("backbone", "4 s Window", "2 blk x 50 fr", 2, T("长语境语音识别与翻译档", "Extended-context ASR / ST")),
        ("decode", "8 s Window", "1 blk x 100 fr", 1, T("整段近离线高精度上限档", "Near-offline max accuracy")),
    ]
    m_start_y = y + 32.0
    for idx, (role, wtitle, wbadge, nblocks, wdesc) in enumerate(windows):
        r, c = divmod(idx, 2)
        mx = right_x + 12.0 + c * (mw + mgap)
        my = m_start_y + r * (mh + mgap)
        ix, iy, iw, _ = _draw_panel_card(canvas, mx, my, mw, mh, wtitle, role=role, badge=wbadge, lang=lang, header_h=24.0)
        # Draw 8x8 visual attention matrix on left of card body
        grid_sz = 84.0
        gx0 = ix + 4.0
        gy0 = iy + 2.0
        canvas.rect(gx0, gy0, grid_sz, grid_sz, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=3.0)
        cells = 8
        cs = grid_sz / cells
        block_cells = cells // nblocks
        st = role_style(role)
        for bi in range(nblocks):
            bx = gx0 + bi * block_cells * cs
            by = gy0 + bi * block_cells * cs
            bsz = block_cells * cs
            canvas.rect(bx + 0.8, by + 0.8, bsz - 1.6, bsz - 1.6, fill=st["stroke"], stroke="none", opacity=0.82, rx=1.5)
        # Grid hairlines
        for k in range(1, cells):
            canvas.line(gx0 + k * cs, gy0, gx0 + k * cs, gy0 + grid_sz, stroke=PALETTE["surface"], stroke_width=0.6)
            canvas.line(gx0, gy0 + k * cs, gx0 + grid_sz, gy0 + k * cs, stroke=PALETTE["surface"], stroke_width=0.6)
        # Right text inside card
        tx = gx0 + grid_sz + 10.0
        tw = iw - grid_sz - 14.0
        tlines = wrap_text_lang(wdesc, tw, lang, font_size=10.5)
        canvas.multiline_text(tx, gy0 + 10.0, tlines, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])
        canvas.text(tx, gy0 + 68.0, pick_text(T("块内满注意\n块间零泄露", "Dense inside\nZero across"), lang).split("\n")[0], size=9.5, fill=st["text"], weight=700)
        canvas.text(tx, gy0 + 81.0, pick_text(T("块内满注意\n块间零泄露", "Dense inside\nZero across"), lang).split("\n")[1], size=9.5, fill=PALETTE["muted"], weight=600)

    # Bottom synthesis strip inside right box
    syn_y = m_start_y + 2 * mh + mgap + 6.0
    syn_h = (y + zone_h) - syn_y - 10.0
    canvas.rect(right_x + 12.0, syn_y, right_w - 24.0, syn_h, fill=PALETTE["surface"], stroke=role_style("encode")["border_soft"], stroke_width=1.1, rx=6.0)
    syn_txt = wrap_text_lang(
        T(
            "12.5 Hz 基准：1 s≈13 fr / 2 s=25 fr / 4 s=50 fr / 8 s=100 fr（6.25 Hz 下为 6/13/25/50 fr）；训练随机采 W 经 varlen FlashAttn 零补零，单权重按延迟热切换。",
            "12.5 Hz base: 1 s~13 / 2 s=25 / 4 s=50 / 8 s=100 fr (6/13/25/50 fr at 6.25 Hz); training samples W via varlen FlashAttn (zero pad) for live single-checkpoint switching.",
        ),
        right_w - 44.0,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(right_x + 22.0, syn_y + syn_h / 2.0, syn_txt, size=10.5, line_height=1.34, fill=PALETTE["ink_2"], v_align="middle")

    leg_y = y + zone_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 05: Five Cross-Modal Adapters + Pre-RMSNorm Norm Calibration (Ch04)
# ---------------------------------------------------------------------------

def build_v3_v1_05_adapters_norm_calib(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "五类跨模态适配器对照与 Pre-RMSNorm 残差主干模长校准机理",
            "Five Audio-to-LLM Adapters and Pre-RMSNorm Residual Norm Calibration",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：先按帧率与推理深度选定适配器结构，再用末端归一化 + 可学习门控把音频模长对齐至文本嵌入分布带",
            "Guide: Match adapter topology to frame rate and reasoning depth, then align audio vector norms to the text embedding band",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程铁律：未做模长校准的音频前缀直接注入 Pre-RMSNorm 主干会引发早期梯度冲击与指令遗忘；推荐在投影末端加 RMSNorm + 标量门 γ。",
            "Rule of thumb: Uncalibrated audio prefixes shock Pre-RMSNorm residuals and cause instruction forgetting; terminate projectors with RMSNorm + learnable gate gamma.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 616.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top Zone: 5 Adapters side-by-side cards
    canvas.text(
        pad_x + 4.0,
        y + 8.0,
        pick_text(T("A. 五类跨模态适配器架构谱系（从 100/50 Hz 听觉帧到 LLM 嵌入空间）", "A. Five Audio-to-LLM Adapter Families (Compressing 50-100 Hz Frames to LLM Space)"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )
    c_y = y + 22.0
    c_h = 166.0
    cg = 10.0
    cw = (V3_WIDTH - 2 * pad_x - 4 * cg) / 5.0

    adapters = [
        (
            "encode",
            T("1. 拼帧 MLP", "1. Stack-MLP"),
            "12.5 Hz (r=4/8)",
            T("相邻 r 帧拼接后过 2 层 MLP。\n时序保真最高，Qwen/SLAM 首选；长音频前缀略长。", "Concats r frames + 2-layer MLP.\nBest temporal fidelity (Qwen/SLAM); longer prefix."),
        ),
        (
            "output",
            T("2. 因果 Conv1D", "2. Causal Conv1D"),
            "12.5 Hz · 0 ms",
            T("跨步因果一维卷积平滑降采样。\n严格零前瞻，天然适配实时流式前端。", "Strided causal 1D conv smoothing.\nZero lookahead; ideal for realtime streaming."),
        ),
        (
            "backbone",
            T("3. 窗级 Q-Former", "3. Win Q-Former"),
            "~3.0 Hz (17x)",
            T("每窗用 Nq 个可学查询交叉聚合。\n极短前缀省显存，但窗过宽会模糊音节边界。", "Nq learned queries attend per window.\nTiny KV footprint; wide windows blur syllables."),
        ),
        (
            "decode",
            T("4. CIF 软单调", "4. CIF Soft-Align"),
            T("~3.5 Hz 变长", "~3.5 Hz Var"),
            T("按帧权重累加满 1.0 触发发射。\n自动跳过静音段，边界清晰但受训练对齐质量制约。", "Accumulates frame weights to 1.0.\nSkips silence cleanly; relies on alignment labels."),
        ),
        (
            "input",
            T("5. 门控 XATTN", "5. Gated XATTN"),
            T("0 前缀 (+外KV)", "0-Pfx (+Ext KV)"),
            T("音频存外置 KV，经门控交叉注意注入。\n不占文本上下文，但深层多跳推理弱于前缀拼接。", "Audio stays in external KV via gated XATTN.\nZero prefix cost; weaker deep multi-hop reasoning."),
        ),
    ]
    for idx, (role, atitle, abadge, adesc) in enumerate(adapters):
        ax = pad_x + idx * (cw + cg)
        ix, iy, iw, _ = _draw_panel_card(canvas, ax, c_y, cw, c_h, pick_text(atitle, lang), role=role, lang=lang, header_h=25.0)
        draw_arch_badge(canvas, ax + cw / 2.0, iy + 8.0, abadge, role=role, lang=lang, font_size=9.5, anchor="middle")
        dlines = wrap_text_lang(adesc, iw, lang, font_size=10.5)
        canvas.multiline_text(ix, iy + 24.0, dlines, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Bottom Zone: Pre-RMSNorm Norm Calibration Before vs After
    b_y = c_y + c_h + 16.0
    b_h = 224.0
    canvas.text(
        pad_x + 4.0,
        b_y + 8.0,
        pick_text(T("B. Pre-RMSNorm 残差主干模长校准前后对比（防止音频表征淹没文本指令）", "B. Pre-RMSNorm Residual Norm Calibration: Before vs. After"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )
    panel_y = b_y + 22.0
    panel_h = b_h - 22.0
    pw = (V3_WIDTH - 2 * pad_x - 38.0) / 2.0

    # Left panel: Before calibration (Mismatch)
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        panel_y,
        pw,
        panel_h,
        pick_text(T("校准前：音频投影模长失配（15x 越界冲击）", "Before: Audio Norm Mismatch (15x Spike)"), lang),
        role="accent_red",
        badge="Unstable",
        lang=lang,
    )
    # Bar chart: Text embed ||e_txt|| ~ 1.2 vs Audio proj ||h_aud|| ~ 18.5
    ch_x, ch_y, ch_w, ch_h = ix + 4.0, iy + 4.0, iw - 8.0, 90.0
    canvas.rect(ch_x, ch_y, ch_w, ch_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    base_y = ch_y + ch_h - 20.0
    canvas.line(ch_x + 14.0, base_y, ch_x + ch_w - 14.0, base_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # Text target band (bars region only, never crossing right annotation)
    band_y = base_y - 10.0
    canvas.rect(ch_x + 14.0, band_y - 4.0, 236.0, 12.0, fill=role_style("output")["tint"], stroke="none")
    # Text bar
    b1x = ch_x + 36.0
    canvas.rect(b1x, base_y - 10.0, 62.0, 10.0, fill=role_style("output")["stroke"], rx=2.5)
    canvas.text(b1x + 31.0, base_y - 19.0, "||e_txt|| ~ 1.2", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(b1x + 31.0, base_y + 10.0, pick_text(T("文本嵌入", "Text Emb"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
    # Uncalibrated audio bar
    b2x = ch_x + 162.0
    canvas.rect(b2x, base_y - 48.0, 62.0, 48.0, fill=ACCENT_RED, rx=2.5)
    canvas.text(b2x + 31.0, base_y - 57.0, "||h_aud|| ~ 18.5", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(b2x + 31.0, base_y + 10.0, pick_text(T("裸投影音频", "Raw Audio Proj"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    # Right warning callout inside chart
    w_lines = wrap_text_lang(T("残差流被音频模长主导\n浅层注意力偏移与梯度飙升", "Audio dominates residual\nEarly attn skews & spikes"), ch_w - 266.0, lang, font_size=9.8)
    canvas.multiline_text(ch_x + 258.0, ch_y + 38.0, w_lines, size=9.8, line_height=1.32, fill=ACCENT_RED, weight=700, v_align="middle")
    b1_desc = wrap_text_lang(
        T("Pre-RMSNorm 虽在子层输入做归一化，但跳过连接的残差主干 x + F(RMSNorm(x)) 直接叠加原始模长，导致大模长音频 token 压制系统提示词。", "Pre-RMSNorm normalizes sublayer inputs, yet the skip stream x + F(RMSNorm(x)) carries raw magnitudes—letting huge audio norms drown out text prompts."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, ch_y + ch_h + 8.0, b1_desc, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Middle arrow
    mid_ax1 = pad_x + pw + 3.0
    mid_ax2 = pad_x + pw + 35.0
    mid_ay = panel_y + panel_h / 2.0
    draw_bus_arrow(canvas, mid_ax1, mid_ay, mid_ax2, mid_ay, kind="control", routing="straight", lang=lang)

    # Right panel: After calibration (Aligned)
    rx = pad_x + pw + 38.0
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        rx,
        panel_y,
        pw,
        panel_h,
        pick_text(T("校准后：末端 RMSNorm + 标量门 γ 对齐模长带", "After: End RMSNorm + Scalar Gate gamma Aligned"), lang),
        role="output",
        badge="Aligned",
        lang=lang,
    )
    ch_x, ch_y, ch_w, ch_h = ix + 4.0, iy + 4.0, iw - 8.0, 90.0
    canvas.rect(ch_x, ch_y, ch_w, ch_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.0)
    base_y = ch_y + ch_h - 20.0
    canvas.line(ch_x + 14.0, base_y, ch_x + ch_w - 14.0, base_y, stroke=PALETTE["line_strong"], stroke_width=1.0)
    # Aligned target band (bars region only, never crossing right annotation)
    canvas.rect(ch_x + 14.0, base_y - 36.0, 236.0, 20.0, fill=role_style("output")["fill"], stroke=role_style("output")["border_soft"], stroke_width=0.9, dash="4,2", rx=3.0)
    b1x = ch_x + 36.0
    canvas.rect(b1x, base_y - 26.0, 62.0, 26.0, fill=role_style("output")["stroke"], rx=2.5)
    canvas.text(b1x + 31.0, base_y - 44.0, "||e_txt|| ~ 1.2", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(b1x + 31.0, base_y + 10.0, pick_text(T("文本嵌入", "Text Emb"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
    b2x = ch_x + 162.0
    canvas.rect(b2x, base_y - 28.0, 62.0, 28.0, fill=role_style("encode")["stroke"], rx=2.5)
    canvas.text(b2x + 31.0, base_y - 44.0, "||h'_aud|| ~ 1.3", size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle", mono=True)
    canvas.text(b2x + 31.0, base_y + 10.0, pick_text(T("校准音频", "Calib Audio"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")
    ok_lines = wrap_text_lang(T("h' = gamma * RMSNorm(MLP(z))\n同量级注入残差主干", "h' = gamma * RMSNorm(MLP(z))\nMatched residual magnitude"), ch_w - 266.0, lang, font_size=9.8)
    canvas.multiline_text(ch_x + 258.0, ch_y + 38.0, ok_lines, size=9.8, line_height=1.32, fill=ACCENT_GREEN, weight=700, v_align="middle")
    b2_desc = wrap_text_lang(
        T("末端 RMSNorm 剥离编码器尺度漂移，配合初值贴近文本范数的标量门 γ（或冻结 LLM 首步校准），使图文声 token 在残差主干和平共处。", "Terminal RMSNorm removes encoder scale drift while scalar gate gamma matches the text embedding norm band, letting audio and text tokens coexist smoothly."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, ch_y + ch_h + 8.0, b2_desc, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    leg_y = b_y + b_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("control",),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 06: Eight SSL Families Across Four Pretext Supervision Tracks (Ch05)
# ---------------------------------------------------------------------------

def build_v3_v1_06_ssl_eight_families(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "八大音频自监督（SSL）家族的四类“监考闭环”全景对照",
            "Eight Self-Supervised Audio Families Across Four Pretext Supervision Tracks",
        ),
        subtitle=T(
            "导览：无标注声波如何自我出题——对比量化、离线聚类去混叠、固定随机尺直扩、2D 声景谱重构与 EMA 潜预测",
            "Guide: How unlabeled audio supervises itself—contrastive quant, offline k-means, frozen random codes, and 2D scene/EMA targets",
        ),
        mode="lanes",
        width=V3_WIDTH,
        lane_gap=8.0,
        header_w=192.0,
        systems=[
            TopologySystem(
                name=T("路线 1 · 对比量化", "Track 1 · Contrastive"),
                subtitle=T("wav2vec 2.0", "wav2vec 2.0"),
                accent_role="input",
                highlight_badge="1D · 50 Hz · InfoNCE",
                highlight_role="input",
                nodes=[
                    CompareNode(
                        id="t1_in",
                        role="input",
                        title=T("7L CNN + 掩码编码器", "7L CNN + Masked TF"),
                        lines=[T("原始波形 -> 50 Hz 潜帧 z_t", "Raw wave -> 50 Hz latent z_t")],
                    ),
                    CompareNode(
                        id="t1_q",
                        role="encode",
                        title=T("Gumbel 乘积量化器", "Gumbel Product Quant"),
                        lines=[T("2 组码本 q_t + 熵多样性正则", "2 codebooks q_t + diversity loss")],
                    ),
                    CompareNode(
                        id="t1_loss",
                        role="backbone",
                        title=T("句内 K=100 对比 InfoNCE", "In-Utt K=100 InfoNCE"),
                        lines=[T("区分真量化帧与同句负样本", "Distinguish true q_t vs K distractors")],
                    ),
                ],
                links=[
                    CompareLink(src="t1_in", dst="t1_q", kind="data", tensor_pill="z_t"),
                    CompareLink(src="t1_q", dst="t1_loss", kind="control", label=T("正/负对比", "Pos/Neg")),
                ],
                summary=T("奠基路线；需精心防码本坍缩与负样本采样偏差。", "Pioneering track; needs diversity loss vs collapse."),
            ),
            TopologySystem(
                name=T("路线 2 · 离线聚类", "Track 2 · K-Means"),
                subtitle=T("HuBERT / WavLM", "HuBERT / WavLM"),
                accent_role="encode",
                highlight_badge="1D · 50 Hz · Masked CE",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="t2_in",
                        role="input",
                        title=T("干净或加噪混叠语音", "Clean / Noisy Mix"),
                        lines=[T("WavLM 混入干扰人声 + 门控偏置", "WavLM adds overlap + gated rel-pos")],
                    ),
                    CompareNode(
                        id="t2_km",
                        role="encode",
                        title=T("离线两轮 K-Means 监考", "Offline 2-Iter K-Means"),
                        lines=[T("MFCC -> 中层特征聚类 K=100->500", "MFCC -> mid-layer clusters K=100->500")],
                    ),
                    CompareNode(
                        id="t2_ce",
                        role="output",
                        title=T("掩码帧交叉熵 (预测主声)", "Masked CE (Primary)"),
                        lines=[T("单帧多类分类，兼得音素与说话人", "Clean target IDs yield ASR + SV peak")],
                    ),
                ],
                links=[
                    CompareLink(src="t2_in", dst="t2_km", kind="data", tensor_pill="50 Hz"),
                    CompareLink(src="t2_km", dst="t2_ce", kind="control", label=T("伪标签", "Pseudo IDs")),
                ],
                summary=T("语音/声纹与 Mimi 教师标杆；离线聚类 I/O 偏重。", "Speech/SV & Mimi teacher gold standard; heavy k-means I/O."),
            ),
            TopologySystem(
                name=T("路线 3 · 随机尺联合", "Track 3 · Random-Code"),
                subtitle=T("BEST-RQ / w2v-BERT 2", "BEST-RQ / w2v-BERT 2"),
                accent_role="backbone",
                highlight_badge="12.5-50 Hz · 4.5M hr",
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="t3_in",
                        role="input",
                        title=T("Mel + Conformer 主干", "Mel + Conformer"),
                        lines=[T("单阶段端到端，免离线聚类迭代", "Single-stage training; zero k-means")],
                    ),
                    CompareNode(
                        id="t3_rq",
                        role="backbone",
                        title=T("冻结随机投影 / 双目标", "Frozen Proj / Dual Loss"),
                        lines=[T("BEST-RQ 冻结码本；w2v-BERT2 对比+掩码", "BEST-RQ fixed codes; w2v-BERT2 Cont+MLM")],
                    ),
                    CompareNode(
                        id="t3_sc",
                        role="output",
                        title=T("百万小时多语统一底座", "Multi-M-Hr Multilingual"),
                        lines=[T("覆盖 143 语，支撑 USM 与无缝翻译", "143 langs; powers USM & SeamlessM4T")],
                    ),
                ],
                links=[
                    CompareLink(src="t3_in", dst="t3_rq", kind="data", tensor_pill="Mel"),
                    CompareLink(src="t3_rq", dst="t3_sc", kind="interrupt", label=T("冻结免梯", "Frozen/NoGrad")),
                ],
                summary=T("超大规模预训练性价比最高；小数据集纯度稍弱。", "Best mega-scale cost ratio; slightly weaker on small data."),
            ),
            TopologySystem(
                name=T("路线 4 · 2D 声景重构", "Track 4 · 2D Scene"),
                subtitle=T("BEATs / Dasheng / EAT", "BEATs / Dasheng / EAT"),
                accent_role="decode",
                highlight_badge="2D 16x16 · AudioSet",
                highlight_role="decode",
                nodes=[
                    CompareNode(
                        id="t4_in",
                        role="input",
                        title=T("2D 时频 Mel 谱块", "2D Time-Freq Patches"),
                        lines=[T("75%-80% 高比例块掩码保留并发多源", "75-80% masking keeps polyphonic events")],
                    ),
                    CompareNode(
                        id="t4_sup",
                        role="decode",
                        title=T("词典 / MAE / EMA 潜师", "Iter-Tok / MAE / EMA"),
                        lines=[T("BEATs 迭代词典；Dasheng MAE；EAT EMA", "BEATs tok; Dasheng MAE; EAT EMA teacher")],
                    ),
                    CompareNode(
                        id="t4_out",
                        role="output",
                        title=T("通用音频事件与声景理解", "Audio Events & Scenes"),
                        lines=[T("EAT 帧+句双损；Dasheng 达 1.2B 规模", "EAT frame+utt MSE; Dasheng scales to 1.2B")],
                    ),
                ],
                links=[
                    CompareLink(src="t4_in", dst="t4_sup", kind="data", tensor_pill="2D Patch"),
                    CompareLink(src="t4_sup", dst="t4_out", kind="control", label=T("声景对齐", "Scene Align")),
                ],
                summary=T("环境声/音乐/多源事件首选；1D 音素精度不如路线 2。", "Leads AudioSet/scenes; 1D phoneme accuracy trails Track 2."),
            ),
        ],
        footer=T(
            "层选择规律：声学重建/音色常集中于浅中层（L2-L6），音素与语义集中于中高层（L7-L11），最顶层常因贴近监考目标反而退化；下游务必用可学层加权融合。",
            "Layer rule: Acoustics/timbre peak in lower-mid layers (L2-L6) and phonemes in mid-upper layers (L7-L11); top layers overfit pretext targets—use learned layer fusion.",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 07: CTC 1D -> RNN-T 2D (t,u) -> Pruned RNN-T S=5 -> TDT Skip (Ch06)
# ---------------------------------------------------------------------------

def build_v3_v1_07_ctc_rnnt_tdt_lattice(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "对齐与解码几何演化：CTC 1D 折叠 -> RNN-T 2D 格点 -> Pruned S=5 -> TDT 跳帧",
            "Alignment Geometry: CTC 1D Collapse -> RNN-T 2D Lattice -> Pruned S=5 -> TDT Skip",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：一步步突破条件独立假设、4D 显存墙与逐帧空转瓶颈，守住 TDT “<blank> 严禁 d=0” 防死循环铁律",
            "Guide: Overcoming conditional independence, 4D memory walls, and frame-by-frame blank churn while keeping TDT blank d >= 1",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "失效边界：CTC 要求输出长度 U <= T 且难学强语言依赖；全量 RNN-T 联合张量 (B,T,U,V) 极易 OOM；TDT 若允许 <blank> 取 d=0 会陷入 (t,u)->(t,u) 原地死循环。",
            "Boundary: CTC requires U <= T and assumes frame independence; dense RNN-T (B,T,U,V) OOMs easily; TDT must forbid d=0 on <blank> to prevent infinite self-loops.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 562.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    cg = 12.0
    cw = (V3_WIDTH - 2 * pad_x - 3 * cg) / 4.0
    ch = 374.0

    # Helper to draw a compact 5x4 (t=0..4, u=0..3) lattice grid inside a panel
    def _draw_lattice(
        gx: float,
        gy: float,
        gw: float,
        gh: float,
        *,
        pruned_band: bool = False,
        tdt_mode: bool = False,
    ) -> list[list[tuple[float, float]]]:
        canvas.rect(gx, gy, gw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
        cols_n, rows_n = 5, 4  # t=0..4, u=0..3 (bottom to top)
        ox, oy = gx + 30.0, gy + gh - 26.0
        dx = (gw - 46.0) / (cols_n - 1)
        dy = (gh - 48.0) / (rows_n - 1)
        pts: list[list[tuple[float, float]]] = []
        for t in range(cols_n):
            col_pts = []
            for u in range(rows_n):
                px = ox + t * dx
                py = oy - u * dy
                col_pts.append((px, py))
            pts.append(col_pts)

        # Optional pruned diagonal band shading
        if pruned_band:
            band_poly = [
                (ox - 10.0, oy + 10.0),
                (ox + 1.5 * dx, oy + 10.0),
                (ox + 4.0 * dx + 10.0, oy - 1.5 * dy),
                (ox + 4.0 * dx + 10.0, oy - 3.0 * dy - 10.0),
                (ox + 2.3 * dx, oy - 3.0 * dy - 10.0),
                (ox - 10.0, oy - 1.3 * dy),
            ]
            d_band = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in band_poly) + " Z"
            canvas.path(d_band, fill=role_style("encode")["fill"], stroke=role_style("encode")["border_soft"], stroke_width=1.0, opacity=0.85)

        # Grid edges & nodes
        for t in range(cols_n):
            for u in range(rows_n):
                in_band = (not pruned_band) or abs(u - t * 0.72) <= 1.18
                px, py = pts[t][u]
                if t + 1 < cols_n:
                    nx, ny = pts[t + 1][u]
                    canvas.line(px, py, nx, ny, stroke=PALETTE["line_strong"] if in_band else PALETTE["grid"], stroke_width=0.9)
                if u + 1 < rows_n:
                    nx, ny = pts[t][u + 1]
                    canvas.line(px, py, nx, ny, stroke=PALETTE["line_strong"] if in_band else PALETTE["grid"], stroke_width=0.9)
        for t in range(cols_n):
            for u in range(rows_n):
                in_band = (not pruned_band) or abs(u - t * 0.72) <= 1.18
                px, py = pts[t][u]
                canvas.circle(
                    px,
                    py,
                    3.2 if in_band else 2.2,
                    fill=role_style("encode")["stroke"] if (pruned_band and in_band) else (PALETTE["ink_2"] if in_band else PALETTE["line"]),
                )

        # Axes labels
        canvas.text(gx + gw / 2.0 + 8.0, gy + gh - 9.0, "time t ->", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)
        canvas.text(gx + 13.0, gy + 12.0, "u", size=9.5, fill=PALETTE["ink_3"], weight=700, anchor="middle", mono=True)
        if not tdt_mode:
            # Example monotonic path in RNN-T / Pruned
            path_coords = [pts[0][0], pts[0][1], pts[1][1], pts[2][1], pts[2][2], pts[3][2], pts[3][3], pts[4][3]]
            svg_polyline(canvas, path_coords, stroke=role_style("backbone")["stroke"], stroke_width=2.1)
        else:
            # TDT skip arcs: (0,0)->(2,1) d=2; (2,1)->(2,2) d=0 non-blank; (2,2)->(4,3) d=2
            p0, p1, p2, p3 = pts[0][0], pts[2][1], pts[2][2], pts[4][3]
            canvas.line(p0[0], p0[1], p1[0] - 2.0, p1[1] + 1.0, stroke=ACCENT_GREEN, stroke_width=2.2, arrow_end="arch-control")
            canvas.line(p1[0], p1[1], p2[0], p2[1] + 3.0, stroke=role_style("decode")["stroke"], stroke_width=2.2, arrow_end="arch-decode")
            canvas.line(p2[0], p2[1], p3[0] - 2.0, p3[1] + 1.0, stroke=ACCENT_GREEN, stroke_width=2.2, arrow_end="arch-control")
            canvas.text((p0[0] + p1[0]) / 2.0 + 8.0, (p0[1] + p1[1]) / 2.0 + 11.0, "d=2", size=9.5, fill=ACCENT_GREEN, weight=700, mono=True)
            canvas.text(p1[0] + 16.0, (p1[1] + p2[1]) / 2.0, "d=0", size=9.5, fill=role_style("decode")["text"], weight=700, mono=True)
            canvas.text((p2[0] + p3[0]) / 2.0 - 12.0, (p2[1] + p3[1]) / 2.0 - 10.0, "d=2", size=9.5, fill=ACCENT_GREEN, weight=700, mono=True)
        return pts

    # Panel 1: CTC 1D Collapse
    x1 = pad_x
    ix, iy, iw, _ = _draw_panel_card(canvas, x1, y, cw, ch, pick_text(T("1. CTC 1D 折叠", "1. CTC 1D Collapse"), lang), role="input", badge="O(T·V)", lang=lang)
    # 1D frame strip graphic
    gy, gh = iy + 6.0, 174.0
    canvas.rect(ix, gy, iw, gh, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    canvas.text(ix + iw / 2.0, gy + 16.0, pick_text(T("逐帧独立输出（含空白 b）", "Frame-Sync Tokens (+blank b)"), lang), size=9.5, fill=PALETTE["ink_3"], weight=700, anchor="middle")
    toks = ["c", "c", "b", "a", "t", "t"]
    bw = (iw - 22.0) / len(toks)
    for k, tk in enumerate(toks):
        bx = ix + 11.0 + k * bw
        is_b = tk == "b"
        canvas.rect(bx + 2.0, gy + 30.0, bw - 4.0, 28.0, fill=role_style("accent_red")["fill"] if is_b else role_style("encode")["fill"], stroke=ACCENT_RED if is_b else role_style("encode")["stroke"], stroke_width=1.1, rx=4.0)
        canvas.text(bx + bw / 2.0, gy + 44.0, "<b>" if is_b else tk, size=10.0, fill=ACCENT_RED if is_b else role_style("encode")["text"], weight=700, anchor="middle", mono=True)
    # Down arrow to collapsed sequence
    draw_bus_arrow(canvas, ix + iw / 2.0, gy + 62.0, ix + iw / 2.0, gy + 94.0, kind="data", label=T("合并重连 + 删 <b>", "Dedup + Drop <b>"), routing="straight", lang=lang)
    out_toks = ["c", "a", "t"]
    obw = 46.0
    ox0 = ix + (iw - len(out_toks) * (obw + 8.0) + 8.0) / 2.0
    for k, tk in enumerate(out_toks):
        bx = ox0 + k * (obw + 8.0)
        canvas.rect(bx, gy + 100.0, obw, 28.0, fill=role_style("output")["fill"], stroke=role_style("output")["stroke"], stroke_width=1.2, rx=5.0)
        canvas.text(bx + obw / 2.0, gy + 114.0, tk, size=11.0, fill=role_style("output")["text"], weight=700, anchor="middle", mono=True)
    canvas.text(ix + iw / 2.0, gy + 150.0, "B(c,c,b,a,t,t) = 'cat'", size=10.0, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    d1 = wrap_text_lang(
        T("特点：整段并行极速解码、幻觉极低。\n局限：强制 U <= T，帧间条件独立假设导致弱语言建模，难独立处理复杂同音词。", "Pros: Single-pass parallel speed, minimal hallucinations.\nLimit: Enforces U <= T and frame independence; weaker language modeling."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, gy + gh + 10.0, d1, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Panel 2: RNN-T 2D Lattice
    x2 = x1 + cw + cg
    ix, iy, iw, _ = _draw_panel_card(canvas, x2, y, cw, ch, pick_text(T("2. RNN-T 2D (t,u) 格点", "2. RNN-T 2D Lattice"), lang), role="backbone", badge="O(T·U·V)", lang=lang)
    _draw_lattice(ix, iy + 6.0, iw, 174.0)
    d2 = wrap_text_lang(
        T("机理：横走输出 <b>（步进时间 t+1），竖走输出非空标签（更新预测器 u+1）。\n瓶颈：联合网络输出完整 4D 张量 (B,T,U,V)，长句训练显存爆炸。", "Rule: Right emits <b> (t+1); up emits token (u+1) via Predictor.\nBottleneck: Full 4D joiner (B,T,U,V) causes severe training memory bloat."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, iy + 190.0, d2, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Panel 3: Pruned RNN-T S=5
    x3 = x2 + cw + cg
    ix, iy, iw, _ = _draw_panel_card(canvas, x3, y, cw, ch, pick_text(T("3. Pruned RNN-T (S=5)", "3. Pruned RNN-T (S=5)"), lang), role="encode", badge="O(T·S·V)", lang=lang)
    _draw_lattice(ix, iy + 6.0, iw, 174.0, pruned_band=True)
    d3 = wrap_text_lang(
        T("机理：先用轻量线性投影粗估每帧最可能的 S=5 个相邻 u 槽，仅在青色剪枝带内计算完整 Joiner。\n收益：显存直降 10x+，精度几乎无损（k2 / icefall 标配）。", "Rule: Cheap linear pre-pass picks S=5 active u slots per frame; full Joiner runs only inside the teal band.\nGain: >10x memory cut at matched WER (k2/icefall standard)."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, iy + 190.0, d3, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Panel 4: TDT Skip + Blank Rule
    x4 = x3 + cw + cg
    ix, iy, iw, _ = _draw_panel_card(canvas, x4, y, cw, ch, pick_text(T("4. TDT 跨步跳帧", "4. TDT Duration Skip"), lang), role="output", badge="d in {0..4}", lang=lang)
    _draw_lattice(ix, iy + 6.0, iw, 174.0, tdt_mode=True)
    # Red invariant box
    inv_y = iy + 188.0
    inv_h = 44.0
    canvas.rect(ix, inv_y, iw, inv_h, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.2, rx=5.0)
    canvas.multiline_text(
        ix + iw / 2.0,
        inv_y + inv_h / 2.0,
        wrap_text_lang(T("铁律：<blank> 严禁 d = 0\n（否则原地死循环）", "Invariant: <blank> forbids d=0\n(prevents infinite loop)"), iw - 12.0, lang, font_size=10.0, bold=True),
        size=10.0,
        line_height=1.28,
        fill=ACCENT_RED,
        weight=700,
        anchor="middle",
        v_align="middle",
    )
    d4 = wrap_text_lang(
        T("双头联合输出 P_tok x P_dur：一次跨过稳态元音/静音 d 帧，流式解码提速 2-3.5x（Parakeet-TDT）。", "Dual joiner P_tok x P_dur jumps d frames across steady vowels/silence, speeding decoding 2-3.5x (Parakeet-TDT)."),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, inv_y + inv_h + 8.0, d4, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])

    # Horizontal evolution arrows between panel headers
    for ax_end in (x2, x3, x4):
        canvas.line(ax_end - cg + 1.0, y + 14.0, ax_end - 1.5, y + 14.0, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="arch-data")

    leg_y = y + ch + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 08: Flagship ASR Evolution Causal Chain & 4-Stage Training Recipe (Ch07)
# ---------------------------------------------------------------------------

def build_v3_v1_08_flagship_asr_evolution(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "旗舰 ASR 架构演化因果链与现代四阶段训练流水线",
            "Flagship ASR Architectural Evolution Chain and Four-Stage Training Recipe",
        ),
        subtitle=T(
            "导览：从 Whisper 弱监督多任务出发，分化出极速流式 TDT/TurboCTC、多分支工业 ASR、LLM-ASR 与零前瞻原生实时流式",
            "Guide: From Whisper weak supervision to high-throughput TDT/TurboCTC, industrial dual-track ASR, LLM-ASR, and 0 ms realtime streaming",
        ),
        width=V3_WIDTH,
        row_gap=26.0,
        col_weights=(1.02, 1.08, 1.12, 1.08),
        nodes=[
            ArchNode(
                id="whisper",
                role="input",
                title=T("Whisper (30s 块 AED)", "Whisper (30s Block AED)"),
                lines=[
                    T("680k h 弱监督多任务前缀", "680k h weak multi-task prompt"),
                    T("瓶颈：30s 补零 + 静音复读", "Limit: 30s pad + silence loops"),
                ],
                badge="50 Hz · AED",
                col=0,
                row=0,
            ),
            ArchNode(
                id="sensevoice",
                role="input",
                title=T("SenseVoice (多任务 NAR)", "SenseVoice (Multi-Task NAR)"),
                lines=[
                    T("SAN-M 非自回归 CTC 极速转写", "SAN-M fast non-AR CTC"),
                    T("同步输出语种 / 情感 / 音频事件", "Joint lang, emotion & events"),
                ],
                badge="NAR · <70 ms",
                col=0,
                row=1,
            ),
            ArchNode(
                id="parakeet",
                role="encode",
                title=T("Parakeet-TDT (流式标杆)", "Parakeet-TDT (Streaming)"),
                lines=[
                    T("FastConformer 8x + TDT 跨步跳帧", "FastConformer 8x + TDT skip"),
                    T("高吞吐 + 精准词级时间戳", "High throughput + word stamps"),
                ],
                badge="12.5 Hz · TDT",
                col=1,
                row=0,
            ),
            ArchNode(
                id="granite",
                role="decode",
                title=T("Granite-5.0-TurboCTC", "Granite-5.0-TurboCTC"),
                lines=[
                    T("金字塔编码器 + 单遍并行 CTC", "Pyramid enc + 1-pass CTC"),
                    T("批量吞吐天花板，幻觉极低", "Batch speed ceiling, low hall."),
                ],
                badge="470M · 1-Pass",
                col=1,
                row=1,
            ),
            ArchNode(
                id="qwen3asr",
                role="backbone",
                title=T("Qwen3-ASR (AuT + LLM)", "Qwen3-ASR (AuT + LLM)"),
                lines=[
                    T("动态窗 12.5 Hz AuT + LLM 纠错", "Dyn-win 12.5 Hz AuT + LLM"),
                    T("旁路 0.6B 强制对齐 + VAD 门控", "0.6B ForcedAlign + VAD gate"),
                ],
                badge="30 Lang + 22 Dial.",
                col=2,
                row=0,
            ),
            ArchNode(
                id="firered",
                role="backbone",
                title=T("FireRedASR2S (AED+LLM)", "FireRedASR2S (AED+LLM)"),
                lines=[
                    T("AED 高保真声学 + LLM 双轨协同", "Dual AED + LLM tracks"),
                    T("中文普通话、方言与歌唱强项", "Strong ZH, dialects & singing"),
                ],
                badge="Dual-Track ZH",
                col=2,
                row=1,
            ),
            ArchNode(
                id="voxtral",
                role="output",
                title=T("Voxtral-Realtime (0 ms)", "Voxtral-Realtime (0 ms)"),
                lines=[
                    T("严格因果 0 ms 前瞻前端 + 12.5 Hz", "Strict 0 ms causal stem + 12.5 Hz"),
                    T("流式直出与实时对话无缝衔接", "Native realtime speech-to-text"),
                ],
                badge="0 ms Causal",
                col=3,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="stage_recipe",
                role="output",
                title=T(
                    "统一四阶段训练流水线：S1 声学预训练 -> S2 投影对齐 -> S3 多域/方言/长音频 SFT -> S4 热词/抗幻觉/RL 后训练",
                    "Unified 4-Stage Training: S1 Acoustic Pretrain -> S2 Projector Align -> S3 Multi-Domain/Long SFT -> S4 Bias/Anti-Hallucination RL",
                ),
                lines=[
                    T(
                        "核心顺序：先冻结 LLM 校准跨模态模长（S2），再联合解冻扩多语与抗噪（S3），最后注入静音负样本与热词偏好对齐（S4）。",
                        "Order: Freeze LLM to align projector norms (S2), jointly unfreeze for multilingual/noise SFT (S3), then add silence negatives & biasing RL (S4).",
                    ),
                ],
                dashed=True,
                col=0,
                row=2,
                col_span=4,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_origin",
                title=T("奠基多任务", "Foundations"),
                node_ids=["whisper", "sensevoice"],
                role="input",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_fast",
                title=T("高效专有解码", "High-Speed Specialized"),
                node_ids=["parakeet", "granite"],
                role="encode",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_llm",
                title=T("LLM 深度融合", "LLM-Fused ASR"),
                node_ids=["qwen3asr", "firered"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_rt",
                title=T("零前瞻实时", "0 ms Realtime"),
                node_ids=["voxtral"],
                role="output",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
        ],
        edges=[
            ArchEdge(src="whisper", dst="parakeet", kind="data", label=T("去 30s 补零", "No 30s Pad")),
            ArchEdge(src="sensevoice", dst="granite", kind="data", label=T("单遍提速", "1-Pass CTC")),
            ArchEdge(src="parakeet", dst="qwen3asr", kind="data", label=T("12.5 Hz + LLM", "12.5 Hz+LLM")),
            ArchEdge(src="granite", dst="firered", kind="control", label=T("强噪/中文", "ZH/Noise")),
            ArchEdge(src="qwen3asr", dst="voxtral", kind="data", label=T("因果流式", "Causal RT")),
            ArchEdge(src="firered", dst="voxtral", kind="control", label=T("工程闭环", "Prod Loop")),
        ],
        footer=T(
            "选型原则：批量离线吞吐看 TurboCTC / Parakeet-TDT；多语方言与语义纠错看 Qwen3-ASR / FireRedASR2S；端到端超低延迟语音代理优先严格因果流式前端。",
            "Selection rule: Pick TurboCTC/Parakeet-TDT for batch/streaming throughput, Qwen3-ASR/FireRedASR2S for multilingual/dialect accuracy, and 0 ms causal stems for live agents.",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 09: ASR Production Engineering Five Loops (Ch08)
# ---------------------------------------------------------------------------

def build_v3_v1_09_asr_engineering_pipeline(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "ASR 生产工程五道闭环：30s Seek 三阀 -> 热词偏置 -> LCP 防闪烁 -> 词级对齐 -> 语义 ITN",
            "ASR Production Five-Loop Pipeline: 30s Seek -> Biasing -> LCP -> Forced Alignment -> ITN",
        ),
        subtitle=T(
            "导览：裸模型 WER 低不等于可上线——必须串联防幻觉切窗、零微调热词、稳态字幕、精确定时与规范文本五道工程关卡",
            "Guide: Low raw WER is not production-ready—wire anti-hallucination seek, hotword biasing, flicker-free LCP, alignment, and semantic ITN",
        ),
        width=V3_WIDTH,
        row_gap=28.0,
        col_weights=(1.0, 1.0, 1.0, 1.0, 1.0),
        nodes=[
            ArchNode(
                id="seek",
                role="input",
                title=T("1. 30s Seek 三阀", "1. 30s Seek 3-Valve"),
                lines=[
                    T("阀 A：VAD 静音门控", "V1: VAD silence gate"),
                    T("阀 B：zlib 压缩比 > 2.4", "V2: zlib ratio > 2.4"),
                    T("阀 C：no_speech + 退火", "V3: no_speech + temp"),
                ],
                badge=T("掐断复读幻觉", "Anti-Halluc."),
                col=0,
                row=0,
            ),
            ArchNode(
                id="tcpgen",
                role="encode",
                title=T("2. TCPGen Trie 偏置", "2. TCPGen Trie Bias"),
                lines=[
                    T("领域热词编为前缀树", "Compile hotwords Trie"),
                    T("实时算指针门 P_gen", "Dynamic pointer P_gen"),
                    T("融合词表，零微调召回", "Zero-shot rare recall"),
                ],
                badge=T("专词召回", "Hotword Boost"),
                col=1,
                row=0,
            ),
            ArchNode(
                id="lcp",
                role="backbone",
                title=T("3. LCP 稳态防闪烁", "3. LCP Anti-Flicker"),
                lines=[
                    T("相邻两拍取最长公共前缀", "Longest common prefix"),
                    T("前缀定稿，尾部标草稿", "Commit prefix, draft tail"),
                    T("权衡稳态率 vs 展示延迟", "Stability vs lag trade"),
                ],
                badge="LocalAgreement",
                col=2,
                row=0,
            ),
            ArchNode(
                id="align",
                role="decode",
                title=T("4. 词级强制对齐", "4. Word Alignment"),
                lines=[
                    T("五路线择一精定毫秒边", "5 routes for ms edges"),
                    T("支撑字幕、剪辑与质检", "Captions, edit & QA"),
                    T("分离转写与定位误差", "Decouple ASR & stamp"),
                ],
                badge="5 Align Routes",
                col=3,
                row=0,
            ),
            ArchNode(
                id="itn",
                role="output",
                title=T("5. 语义级 ITN 规整", "5. Semantic ITN"),
                lines=[
                    T("口语数字 -> 金额/日期", "Spoken -> dates/money"),
                    T("保留语境防机械误改", "Context-aware rewrite"),
                    T("评测须同步算规范 WER", "Audit raw + ITN WER"),
                ],
                badge=T("可交付文本", "Shippable Text"),
                col=4,
                row=0,
            ),
            ArchNode(
                id="align_5",
                role="decode",
                title=T(
                    "五路线词级强制对齐速查：A. CTC Viterbi 路径  |  B. AED 交叉注意 DTW  |  C. TDT 原生时长头  |  D. Wav2Vec2 音素对齐  |  E. 专有 NAR 对齐器（Qwen3-ForcedAligner）",
                    "Five Forced-Alignment Routes: A. CTC Viterbi  |  B. AED Cross-Attn DTW  |  C. TDT Duration Head  |  D. Wav2Vec2 Phoneme  |  E. Dedicated NAR Aligner (Qwen3-ForcedAligner)",
                ),
                lines=[
                    T(
                        "工程选型：CTC/TDT 适合流式顺带出时间戳；长音频高精度毫秒级边界优先独立 CTC 音素模型或专有非自回归对齐器，避免自回归注意力漂移。",
                        "Tip: CTC/TDT give free streaming timestamps; for tight millisecond bounds on long audio, use a dedicated phoneme CTC or NAR aligner to avoid AR attention drift.",
                    ),
                ],
                dashed=True,
                col=0,
                row=1,
                col_span=5,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_loops",
                title=T("在线 / 离线生产主链路（五道闭环串联）", "Production ASR Main Chain (Five Closed Loops)"),
                node_ids=["seek", "tcpgen", "lcp", "align", "itn"],
                role="backbone",
                pad_top=24.0,
                pad_bottom=8.0,
                pad_x=8.0,
            ),
        ],
        edges=[
            ArchEdge(src="seek", dst="tcpgen", kind="data"),
            ArchEdge(src="tcpgen", dst="lcp", kind="data"),
            ArchEdge(src="lcp", dst="align", kind="data"),
            ArchEdge(src="align", dst="itn", kind="data"),
            ArchEdge(
                src="align_5",
                dst="align",
                kind="control",
                label=T("插件路由", "Pluggable"),
                src_port="top",
                dst_port="bottom",
                routing="straight",
            ),
            ArchEdge(
                src="itn",
                dst="seek",
                kind="interrupt",
                label=T("异常回滚 / 质检闭环", "QA Feedback / Retry"),
                routing="u_top",
                u_offset=22.0,
            ),
        ],
        footer=T(
            "失效边界：热词表过大（>5,000 词）会抬高误偏置率（须先做声学/语境检索裁剪）；LCP 连续确认拍数每 +1，稳态率升但端到端延迟同步增加一拍。",
            "Boundary: Oversized hotword lists (>5,000 terms) increase false biasing (pre-filter by context); each extra LCP confirmation step cuts flicker at +1 chunk latency.",
        ),
        footer_role="decode",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 10: SimulST German SOV Verb Reordering Beat-by-Beat Walkthrough (Ch08)
# ---------------------------------------------------------------------------

def build_v3_v1_10_simulst_reorder_walkthrough(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "同声传译德语 SOV 动词后置倒装逐拍延迟走查：Wait-k vs. AlignAtt vs. SeamlessStreaming",
            "SimulST German SOV Verb-Reordering Walkthrough: Wait-k vs. AlignAtt vs. SeamlessStreaming",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：德语过去分词“gelesen”压轴在第 6 拍才出现，而英语 SVO 需先吐动词“read”——对比固定等待与自适应对齐策略",
            "Guide: German 'gelesen' arrives at beat t6 while English SVO needs 'read' early—comparing fixed Wait-k vs adaptive policies",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "核心权衡：固定 Wait-k 遇跨语序倒装（德/日 SOV -> 英/中 SVO）必在“过早盲猜幻觉”与“全句高延迟”间两难；AlignAtt 与 EMMA 动态延后 WRITE 守住 Pareto 前沿。",
            "Core trade-off: Fixed Wait-k on SOV->SVO reordering must choose between blind verb guessing or high latency; AlignAtt and EMMA dynamically defer WRITE on the Pareto frontier.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 600.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Beat grid geometry: left label col (184 px) + 7 beat columns (t1..t7)
    lbl_w = 186.0
    grid_x = pad_x + lbl_w
    grid_w = V3_WIDTH - pad_x - grid_x
    nbeats = 7
    bw = grid_w / nbeats

    # Source German SOV Track
    src_y = y
    src_h = 74.0
    canvas.rect(pad_x, src_y, V3_WIDTH - 2 * pad_x, src_h, fill=role_style("input")["tint"], stroke=role_style("input")["stroke"], stroke_width=1.2, rx=7.0)
    canvas.text(pad_x + 12.0, src_y + 24.0, pick_text(T("源语输入 (德语 SOV)", "Source (German SOV)"), lang), size=11.0, fill=role_style("input")["text"], weight=700)
    canvas.text(pad_x + 12.0, src_y + 48.0, pick_text(T("目标参考 (英语 SVO)", "Target (English SVO)"), lang), size=10.5, fill=PALETTE["ink_3"], weight=600)

    de_beats = [
        ("t1", "Ich", "I", False),
        ("t2", "habe", "have", False),
        ("t3", "gestern", "(time)", False),
        ("t4", "ein", "a", False),
        ("t5", "Buch", "book", False),
        ("t6", "gelesen.", "READ!", True),
        ("t7", "<EOS>", "yesterday.", False),
    ]
    for i, (bt, de_w, gloss, is_verb) in enumerate(de_beats):
        bx = grid_x + i * bw + 4.0
        w_in = bw - 8.0
        st = role_style("accent_red" if is_verb else "encode")
        canvas.rect(bx, src_y + 8.0, w_in, 34.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.3 if is_verb else 1.0, rx=5.0)
        canvas.text(bx + w_in / 2.0, src_y + 18.0, bt, size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)
        canvas.text(bx + w_in / 2.0, src_y + 32.0, de_w, size=11.0, fill=st["text"], weight=700, anchor="middle")
        canvas.text(bx + w_in / 2.0, src_y + 56.0, gloss, size=9.8, fill=ACCENT_RED if is_verb else PALETTE["ink_3"], weight=700 if is_verb else 400, anchor="middle")

    # Vertical beat guide lines spanning the 3 policy tracks
    tr_start_y = src_y + src_h + 14.0
    tr_h = 96.0
    tr_gap = 12.0
    tracks_bottom = tr_start_y + 3 * tr_h + 2 * tr_gap

    for i in range(nbeats + 1):
        lx = grid_x + i * bw
        canvas.line(lx, tr_start_y - 4.0, lx, tracks_bottom + 2.0, stroke=PALETTE["grid"], stroke_width=1.0)
    # Highlight beat t6 vertical arrival line
    t6_cx = grid_x + 5 * bw + bw / 2.0
    canvas.line(t6_cx, src_y + src_h, t6_cx, tracks_bottom + 2.0, stroke=ACCENT_RED, stroke_width=1.2, dash="4,3")

    policies = [
        (
            "decode",
            T("策略 1 · Wait-k (k=3)", "Policy 1 · Wait-k (k=3)"),
            T("机械等 3 拍后每拍必写", "Fixed wait 3, then write"),
            "LAAL: Low · BLEU: Drop",
            [
                ("read", "READ"),
                ("read", "READ"),
                ("write", "I"),
                ("write", "have"),
                ("err", "bought?"),
                ("warn", "a book [!]"),
                ("write", "yesterday"),
            ],
            T("t5 尚未听到 gelesen 被迫盲猜动词，引发不可逆错译", "t5 guesses verb before hearing gelesen -> irreversible error"),
        ),
        (
            "backbone",
            T("策略 2 · AlignAtt", "Policy 2 · AlignAtt"),
            T("监测交叉注意力尾缘 f_bar", "Tracks cross-attn edge f_bar"),
            "Adaptive · Training-Free",
            [
                ("read", "READ"),
                ("read", "READ"),
                ("write", "I"),
                ("write", "have"),
                ("hold", "WAIT (f>=t)"),
                ("ok", "read a book"),
                ("write", "yesterday."),
            ],
            T("t5 发现注意力贴紧输入尾缘主动推迟 WRITE，t6 见动词后准确输出", "t5 sees attn pinned to input edge -> defers WRITE until t6 verb arrives"),
        ),
        (
            "output",
            T("策略 3 · SeamlessStreaming", "Policy 3 · SeamlessStream"),
            T("EMMA 端到端单调语音直译", "EMMA monotonic speech-ST"),
            "Pareto · Audio-Direct",
            [
                ("read", "LISTEN"),
                ("read", "LISTEN"),
                ("write", "I"),
                ("write", "have"),
                ("hold", "HOLD (p<th)"),
                ("ok", "read a book"),
                ("write", "yesterday."),
            ],
            T("省去中间 ASR 错传，端到端学出语序边界，在延迟-质量 Pareto 前沿最优", "No ASR error cascade; learned EMMA policy hits latency-quality Pareto frontier"),
        ),
    ]

    for idx, (role, pname, psub, pbadge, cells, note_t) in enumerate(policies):
        py = tr_start_y + idx * (tr_h + tr_gap)
        st = role_style(role)
        canvas.rect(pad_x, py, V3_WIDTH - 2 * pad_x, tr_h, fill=PALETTE["surface"], stroke=st["border_soft"], stroke_width=1.2, rx=7.0)
        canvas.rect(pad_x + 1.0, py + 1.0, lbl_w - 2.0, tr_h - 2.0, fill=st["tint"], stroke="none", rx=6.0)
        canvas.rect(pad_x, py, 4.5, tr_h, fill=st["stroke"], stroke="none", rx=2.0)
        canvas.text(pad_x + 12.0, py + 20.0, pick_text(pname, lang), size=11.0, fill=st["text"], weight=700)
        canvas.text(pad_x + 12.0, py + 39.0, pick_text(psub, lang), size=10.0, fill=PALETTE["ink_3"])
        draw_arch_badge(canvas, pad_x + 12.0, py + 72.0, pbadge, role=role, lang=lang, font_size=9.5, anchor="start")

        for bi, (ctype, clbl) in enumerate(cells):
            bx = grid_x + bi * bw + 5.0
            w_in = bw - 10.0
            by = py + 14.0
            bh = 42.0
            if ctype == "read":
                fill_c, str_c, txt_c, dash_c = PALETTE["panel"], PALETTE["line_strong"], PALETTE["muted"], "3,2"
            elif ctype == "hold":
                fill_c, str_c, txt_c, dash_c = role_style("backbone")["fill"], role_style("backbone")["stroke"], role_style("backbone")["text"], "4,2"
            elif ctype == "err":
                fill_c, str_c, txt_c, dash_c = role_style("accent_red")["fill"], ACCENT_RED, ACCENT_RED, ""
            elif ctype == "warn":
                fill_c, str_c, txt_c, dash_c = role_style("decode")["fill"], role_style("decode")["stroke"], role_style("decode")["text"], ""
            elif ctype == "ok":
                fill_c, str_c, txt_c, dash_c = role_style("output")["fill"], ACCENT_GREEN, role_style("output")["text"], ""
            else:
                fill_c, str_c, txt_c, dash_c = role_style("encode")["fill"], role_style("encode")["stroke"], role_style("encode")["text"], ""
            canvas.rect(bx, by, w_in, bh, fill=fill_c, stroke=str_c, stroke_width=1.25, rx=5.0, dash=dash_c)
            canvas.text(bx + w_in / 2.0, by + bh / 2.0, clbl, size=10.5, fill=txt_c, weight=700, anchor="middle")

        # Bottom observation line inside each policy track
        canvas.text(grid_x + 10.0, py + 76.0, pick_text(note_t, lang), size=10.5, fill=ACCENT_RED if idx == 0 else PALETTE["ink_2"], weight=600)

    leg_y = tracks_bottom + 14.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("interrupt",),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 11: Full Speaker Intelligence Stack + PSE / AV-TSE Gating (Ch09)
# ---------------------------------------------------------------------------

def build_v3_v1_11_speaker_stack_tse(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "说话人智能全栈架构：ReDimNet2 -> Powerset 7 类 -> DiariZen/Sortformer -> PSE/AV-TSE",
            "Full Speaker Intelligence Stack: ReDimNet2 -> Powerset 7 -> DiariZen/Sortformer -> PSE/AV-TSE",
        ),
        subtitle=T(
            "导览：用 7 类局部幂集过滤重叠污染帧，串联离线/流式分离日志与声纹 FiLM / 唇动四态闭嘴门控目标提取",
            "Guide: Filter overlap frames via 7-class powerset, linking diarization engines with FiLM PSE and 4-state gated AV-TSE",
        ),
        width=V3_WIDTH,
        row_gap=28.0,
        col_weights=(0.98, 1.04, 1.14, 1.14),
        nodes=[
            ArchNode(
                id="redimnet2",
                role="encode",
                title=T("ReDimNet2 声纹前端", "ReDimNet2 Voiceprint"),
                lines=[
                    T("2D-1D 频时重塑主干", "2D-1D time-freq reshape"),
                    T("AAM-Softmax 超球面嵌入", "AAM-Softmax hypersphere"),
                    T("输出 192d 单位向量 e_spk", "Outputs 192d unit e_spk"),
                ],
                badge="Vox1-O 0.287%",
                col=0,
                row=0,
            ),
            ArchNode(
                id="lip_25",
                role="input",
                title=T("25 fps 视觉唇动前端", "25 fps Lip-Motion Front"),
                lines=[
                    T("人脸检测 + 唇部 ROI", "Face det + lip ROI crop"),
                    T("LR-ASD 视听同步打分", "LR-ASD audio-lip sync"),
                    T("零预注册实时视觉锁定", "Zero-enroll visual lock"),
                ],
                badge="25 fps · Zero-SV",
                col=0,
                row=1,
            ),
            ArchNode(
                id="powerset",
                role="backbone",
                title=T("Powerset 7 类 + 纯净掩码", "Powerset 7 + Clean Mask"),
                lines=[
                    T("3 人局部窗 7 互斥类：", "3-spk local 7 classes:"),
                    T("{empty, A, B, C, AB, AC, BC}", "{empty, A, B, C, AB, AC, BC}"),
                    T("剔除重叠帧生成纯净掩码", "Drops overlap for pure SV"),
                ],
                badge=T("纯净单人帧掩码", "Pure Single-Spk"),
                col=1,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="diarizen",
                role="backbone",
                title=T("DiariZen s80 + VBx", "DiariZen s80 + VBx"),
                lines=[
                    T("WavLM + Conformer 局部 7 类", "WavLM + Conformer 7-cls"),
                    T("仅在纯净帧抽取 ReDimNet2", "Extract SV on pure frames"),
                    T("贝叶斯 HMM VBx 全局聚类", "Bayesian HMM VBx cluster"),
                ],
                badge=T("离线高精度日志", "Offline High-Acc"),
                col=2,
                row=0,
            ),
            ArchNode(
                id="sortformer",
                role="decode",
                title=T("Sortformer AOSC 流式", "Sortformer AOSC Stream"),
                lines=[
                    T("到达序排列损失 (免 S! 匹配)", "Arrival-order loss (no S!)"),
                    T("AOSC 到达序压缩缓存", "Arrival-order cache AOSC"),
                    T("端到端流式免外部聚类", "End-to-end streaming EEND"),
                ],
                badge=T("实时流式日志", "Streaming EEND"),
                col=2,
                row=1,
            ),
            ArchNode(
                id="pse_film",
                role="output",
                title=T("PSE FiLM 调制分离", "PSE FiLM Separation"),
                lines=[
                    T("h' = gamma(e)·h + beta(e)", "h' = gamma(e)*h + beta(e)"),
                    T("条件掩蔽保留注册目标声", "Conditioned target mask"),
                    T("需 3-5 s 干净注册语料", "Needs 3-5 s clean enroll"),
                ],
                badge=T("声纹引导提取", "Voiceprint TSE"),
                col=3,
                row=0,
            ),
            ArchNode(
                id="avtse_fsm",
                role="accent_red",
                title=T("AV-TSE 四态闭嘴门控", "AV-TSE 4-State Gate"),
                lines=[
                    T("未锁 / 视锁 / 遮挡 / 释放", "Idle/Lock/Occl/Release"),
                    T("遮挡借 e_online 续命保持", "Holds e_online on occl."),
                    T("闭嘴双级门控压至 -40 dB", "Closed-lip mute -40 dB"),
                ],
                badge=T("零声纹抗串台", "Anti-Leak Gate"),
                col=3,
                row=1,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_id",
                title=T("声纹与唇动传感", "Identity & Lip"),
                node_ids=["redimnet2", "lip_25"],
                role="encode",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_diar",
                title=T("分离日志双路线", "Diarization Engines"),
                node_ids=["diarizen", "sortformer"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_tse",
                title=T("目标提取与门控", "TSE & Silence Gate"),
                node_ids=["pse_film", "avtse_fsm"],
                role="output",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
        ],
        edges=[
            ArchEdge(src="redimnet2", dst="powerset", kind="data", tensor_pill="e_spk"),
            ArchEdge(src="powerset", dst="diarizen", kind="control", label=T("纯净帧", "Pure Mask")),
            ArchEdge(src="powerset", dst="sortformer", kind="data", label=T("重叠态", "Overlap")),
            ArchEdge(src="diarizen", dst="pse_film", kind="data", label=T("目标声纹", "Target e")),
            ArchEdge(src="sortformer", dst="avtse_fsm", kind="control", label=T("活跃帧", "Active")),
            ArchEdge(src="lip_25", dst="avtse_fsm", kind="control", label=T("唇动同步锁 + 闭嘴判定", "Lip Sync + Closed-Lip"), routing="u_bottom", u_offset=20.0),
            ArchEdge(src="pse_film", dst="avtse_fsm", kind="interrupt", label=T("双级静音门控", "Silence Gate"), src_port="bottom", dst_port="top", routing="straight"),
        ],
        footer=T(
            "失效边界：若在重叠帧上直接抽声纹，聚类中心会被拉偏导致日志换人；AV-TSE 缺闭嘴门控时，目标沉默期间可能把旁人声伪造成目标音色。",
            "Boundary: Extracting embeddings on overlap frames drifts speaker clusters; without closed-lip gating, AV-TSE can morph bystander speech into the target voice.",
        ),
        footer_role="accent_red",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 12: Three-Speaker Cocktail Table Filter Contrast (Ch09)
# ---------------------------------------------------------------------------

def build_v3_v1_12_cocktail_table_filter(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "3 人咖啡桌鸡尾酒会滤镜对照：盲源分离 BSS vs. 声纹 PSE vs. 零声纹唇动 AV-TSE",
            "3-Speaker Cocktail Table Filter Contrast: BSS vs. Voiceprint PSE vs. Lip-Guided AV-TSE",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：同一路 3 人混叠咖啡桌录音，看三种滤镜如何解决“排列模糊、预先注册与目标闭嘴防串台”三大难题",
            "Guide: Given the same 3-speaker cafe mixture, see how three filters handle permutation ambiguity, enrollment, and silent-target leakage",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "选型结论：无视觉且无人声样本只能用 BSS（需下游选轨）；有固定用户注册选 PSE；带摄像头的会议/穿戴设备优先 25 fps 零声纹 AV-TSE。",
            "Takeaway: Use BSS with downstream track selection when unconditioned, PSE for enrolled users, and 25 fps zero-enroll AV-TSE whenever a camera sees the speaker.",
        ),
        lang,
    )

    pad_x = 20.0
    total_h = 610.0
    canvas = ArchSvgCanvas(V3_WIDTH, total_h, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top Banner: 3-Speaker Coffee Table Scene Diagram
    top_h = 128.0
    canvas.rect(pad_x, y, V3_WIDTH - 2 * pad_x, top_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.15, rx=8.0)
    canvas.text(
        pad_x + 14.0,
        y + 16.0,
        pick_text(T("共享输入场景：3 人咖啡桌混叠录音 y(t) = s_A(t) + s_B(t) + s_C(t) + n_cafe(t)", "Shared Input Scene: 3-Speaker Cafe Mixture y(t) = s_A(t) + s_B(t) + s_C(t) + n_cafe(t)"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    # Coffee table circle + 3 speakers on left half
    tx, ty = pad_x + 150.0, y + 74.0
    canvas.circle(tx, ty, 24.0, fill="#EFE6D5", stroke="#A89274", stroke_width=1.4)
    canvas.text(tx, ty, pick_text(T("咖啡桌", "Table"), lang), size=9.8, fill="#6E5A42", weight=700, anchor="middle")
    # Speaker A (Target, teal, top-left)
    ax, ay = tx - 78.0, ty - 14.0
    canvas.circle(ax, ay, 16.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.8)
    canvas.text(ax, ay, "A", size=11.5, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.text(ax, ay + 25.0, pick_text(T("目标说话人 A", "Target Spk A"), lang), size=9.8, fill=role_style("encode")["text"], weight=700, anchor="middle")
    # Speaker B (Interferer, amber, top-right)
    bx, by = tx + 78.0, ty - 22.0
    canvas.circle(bx, by, 15.0, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.4)
    canvas.text(bx, by, "B", size=11.0, fill=role_style("decode")["text"], weight=700, anchor="middle")
    canvas.text(bx + 24.0, by, pick_text(T("邻座干扰 B", "Interferer B"), lang), size=9.8, fill=role_style("decode")["text"], weight=600, anchor="start")
    # Speaker C (Background, slate, bottom-right)
    cx, cy = tx + 78.0, ty + 20.0
    canvas.circle(cx, cy, 15.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=1.4)
    canvas.text(cx, cy, "C", size=11.0, fill=role_style("input")["text"], weight=700, anchor="middle")
    canvas.text(cx + 24.0, cy, pick_text(T("远端旁人 C + 机噪", "Bystander C + Noise"), lang), size=9.8, fill=PALETTE["ink_3"], anchor="start")

    # Mixed waveform box on right half of top banner
    mx, my, mw, mh = pad_x + 436.0, y + 36.0, 546.0, 76.0
    canvas.rect(mx, my, mw, mh, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=6.0)
    # Draw tangled mixed waveform
    wpts = []
    for i in range(110):
        u = i / 109.0
        px = mx + 12.0 + u * 210.0
        val = (
            12.0 * math.sin(2.0 * math.pi * 6.0 * u)
            + 9.0 * math.sin(2.0 * math.pi * 15.0 * u + 0.8)
            + 6.0 * math.cos(2.0 * math.pi * 29.0 * u)
        )
        wpts.append((px, my + mh / 2.0 - val))
    svg_polyline(canvas, wpts, stroke=PALETTE["ink_2"], stroke_width=1.4)
    canvas.text(mx + 236.0, my + 22.0, pick_text(T("单路混合音频 y(t)（SNR ~ 0 dB）", "Single-Channel Mixture y(t) (~0 dB SNR)"), lang), size=11.0, fill=PALETTE["ink"], weight=700)
    canvas.multiline_text(
        mx + 236.0,
        my + 36.0,
        wrap_text_lang(T("三位说话人在时频谱高度重叠；下方三种滤镜分别用不同先验条件解开混叠。", "All 3 voices overlap heavily in time-frequency; below, 3 filters separate them using different priors."), mw - 248.0, lang, font_size=10.5),
        size=10.5,
        line_height=1.32,
        fill=PALETTE["ink_2"],
    )
    draw_bus_arrow(canvas, tx + 194.0, ty, mx - 2.0, my + mh / 2.0, kind="data", routing="straight", lang=lang)

    # Bottom 3 Filter Cards
    fy = y + top_h + 18.0
    fh = 282.0
    fg = 14.0
    fw = (V3_WIDTH - 2 * pad_x - 2 * fg) / 3.0

    filters = [
        (
            "decode",
            T("滤镜 1 · 盲源分离 BSS", "Filter 1 · Blind Separation (BSS)"),
            "MossFormer2 / TF-GridNet",
            T("引导线索：无外部先验（仅看混合波形）", "Cue: None (mixture audio only)"),
            T("输出形态：N 条匿名轨道 [s1, s2, s3]", "Output: N anonymous tracks [s1, s2, s3]"),
            "accent_red",
            T("核心难题：排列模糊（PIT）", "Bottleneck: Permutation (PIT)"),
            T("• 必须预知或估计人数 N\n• 输出轨道无身份标签，不知哪路是 A\n• 适合离线全轨转写与后期分轨", "- Must know or estimate speaker count N\n- Anonymous tracks need post-ID to find A\n- Best for offline full-track separation"),
        ),
        (
            "backbone",
            T("滤镜 2 · 声纹注册 PSE", "Filter 2 · Voiceprint PSE"),
            "ReDimNet2 + FiLM / UDiT",
            T("引导线索：目标 A 的 3-5 s 干净注册音", "Cue: 3-5 s clean enrollment of Target A"),
            T("输出形态：单一纯净目标流 s_hat_A", "Output: Single target stream s_hat_A"),
            "backbone",
            T("核心权衡：免 PIT 但需预注册", "Trade-off: No PIT, Needs Enroll"),
            T("• 直接锚定目标 A，彻底消除排列模糊\n• 遇同性相似音色或强噪易串台\n• 适合手机/个人耳机固定机主场景", "- Anchors Target A, removing PIT ambiguity\n- Similar same-gender voices can bleed\n- Ideal for personal phones & earbuds"),
        ),
        (
            "output",
            T("滤镜 3 · 25 fps 唇动 AV-TSE", "Filter 3 · 25 fps Lip AV-TSE"),
            "SCRFD + LR-ASD + 4-State Gate",
            T("引导线索：目标 A 25 fps 唇部画面", "Cue: Target A 25 fps lip video (zero-SV)"),
            T("输出形态：门控纯净目标流 s_hat_A", "Output: Gated target stream s_hat_A"),
            "output",
            T("核心优势：零注册 + 闭嘴防串台", "Edge: Zero-Enroll + Silence Gate"),
            T("• 视听同步即锁目标，零预先注册成本\n• 滚存 e_online 抗低头遮挡，闭嘴压零\n• 局限：依赖摄像头可见且算力略增", "- Locks via lip-audio sync; zero enrollment\n- Rolling e_online handles brief occlusion\n- Limit: needs camera sight & visual compute"),
        ),
    ]

    for idx, (role, ftitle, fbadge, cue_t, out_t, box_role, box_t, bullets_t) in enumerate(filters):
        fx = pad_x + idx * (fw + fg)
        ix, iy, iw, _ = _draw_panel_card(canvas, fx, fy, fw, fh, pick_text(ftitle, lang), role=role, lang=lang, header_h=27.0)
        # Top badge
        draw_arch_badge(canvas, fx + fw / 2.0, iy + 9.0, fbadge, role=role, lang=lang, font_size=9.5, anchor="middle")
        # Cue & output boxes
        cy1 = iy + 24.0
        canvas.rect(ix, cy1, iw, 36.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
        canvas.multiline_text(ix + 8.0, cy1 + 18.0, wrap_text_lang(cue_t, iw - 16.0, lang, font_size=10.5), size=10.5, line_height=1.28, fill=PALETTE["ink"], v_align="middle")
        cy2 = cy1 + 42.0
        st_out = role_style(role)
        canvas.rect(ix, cy2, iw, 36.0, fill=st_out["tint"], stroke=st_out["border_soft"], stroke_width=1.0, rx=5.0)
        canvas.multiline_text(ix + 8.0, cy2 + 18.0, wrap_text_lang(out_t, iw - 16.0, lang, font_size=10.5, bold=True), size=10.5, line_height=1.28, fill=st_out["text"], weight=700, v_align="middle")
        # Highlight box
        cy3 = cy2 + 44.0
        st_hi = role_style(box_role)
        canvas.rect(ix, cy3, iw, 26.0, fill=st_hi["fill"], stroke=st_hi["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(ix + iw / 2.0, cy3 + 13.0, pick_text(box_t, lang), size=10.0, fill=st_hi["text"], weight=700, anchor="middle")
        # Bullets
        blines = wrap_text_lang(bullets_t, iw, lang, font_size=10.5)
        canvas.multiline_text(ix, cy3 + 34.0, blines, size=10.5, line_height=1.35, fill=PALETTE["ink_2"])
        # Incoming arrow from top banner
        draw_bus_arrow(canvas, fx + fw / 2.0, y + top_h, fx + fw / 2.0, fy - 2.0, kind="data", routing="straight", lang=lang)

    leg_y = fy + fh + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 13: AVSR Three-Step Lip-Reading Anti-Noise Fusion Chain (Ch09)
# ---------------------------------------------------------------------------

def build_v3_v1_13_avsr_lip_fusion(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "AVSR 唇读抗噪三步融合链：25 fps ROI -> AV-HuBERT -> Whisper-Flamingo -> MMS-LLaMA",
            "AVSR Three-Step Lip-Fusion Chain: 25 fps ROI -> AV-HuBERT -> Whisper-Flamingo -> MMS-LLaMA",
        ),
        subtitle=T(
            "导览：强噪下声学频谱坍塌时，用视觉唇动补位；靠 tanh(0)=0 零初始化保住安静精度，并压至 3.5 tok/s 直连 LLM",
            "Guide: Recover speech in heavy noise via lip motion—tanh(0)=0 protects clean ASR while 3.5 tok/s feeds LLMs cheaply",
        ),
        width=V3_WIDTH,
        row_gap=32.0,
        col_weights=(0.98, 1.08, 1.24, 1.06),
        nodes=[
            ArchNode(
                id="noisy_aud",
                role="input",
                title=T("强噪音频流 (SNR <= 0 dB)", "Noisy Audio (SNR <= 0 dB)"),
                lines=[
                    T("100 Hz Log-Mel -> 50 Hz 帧", "100 Hz Log-Mel -> 50 Hz fr"),
                    T("低信噪比下清辅音与元音受损", "Fricatives & vowels masked"),
                ],
                badge="50 Hz Mel",
                col=0,
                row=0,
            ),
            ArchNode(
                id="lip_roi",
                role="input",
                title=T("25 fps 唇部 ROI 帧序列", "25 fps Lip ROI Sequence"),
                lines=[
                    T("88x88 嘴唇关键点仿射裁剪", "88x88 affine-aligned lips"),
                    T("100% 免疫声学背景噪声", "100% immune to acoustic noise"),
                ],
                badge="25 fps Video",
                col=0,
                row=1,
            ),
            ArchNode(
                id="whisper_enc",
                role="encode",
                title=T("冻结 Whisper 音频主干", "Frozen Whisper Audio Enc"),
                lines=[
                    T("保留大规模纯音频多语先验", "Keeps massive audio priors"),
                    T("安静场景零退化基线锚点", "Zero-regression clean anchor"),
                ],
                badge=T("主干冻结", "Frozen Base"),
                col=1,
                row=0,
            ),
            ArchNode(
                id="avhubert",
                role="encode",
                title=T("Step 1 · AV-HuBERT / Auto-AVSR", "Step 1 · AV-HuBERT / Auto-AVSR"),
                lines=[
                    T("3D ResNet-18 + 视听掩码聚类", "3D ResNet-18 + AV masking"),
                    T("唇动对齐音素，25->50 Hz 插值", "Lip-to-viseme, 25->50 Hz"),
                ],
                badge=T("唇读语义特征", "Viseme Reps"),
                col=1,
                row=1,
            ),
            ArchNode(
                id="flamingo",
                role="backbone",
                title=T("Step 2 · Whisper-Flamingo 门控", "Step 2 · Whisper-Flamingo Gate"),
                lines=[
                    T("h' = h + tanh(alpha) * XATTN(h, v)", "h' = h + tanh(alpha)*XATTN(h,v)"),
                    T("零初始化 alpha=0 => tanh(0)=0", "Zero-init alpha=0 => tanh(0)=0"),
                    T("第 0 步等价纯音频，平稳开启视觉", "Step 0 = pure audio; smooth ramp"),
                ],
                badge="tanh(0) = 0 Gate",
                col=2,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="mms_llama",
                role="output",
                title=T("Step 3 · MMS-LLaMA 融合", "Step 3 · MMS-LLaMA Fusion"),
                lines=[
                    T("视听特征时域极度压缩入 LLM", "Heavy temporal compression"),
                    T("视觉序列仅占 3.5 tok/s 预算", "Visual stream = 3.5 tok/s"),
                    T("强噪 WER 大降，上下文纠错", "Huge low-SNR WER drop + LLM"),
                ],
                badge="3.5 tok/s -> LLM",
                col=3,
                row=0,
                row_span=2,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_step1",
                title=T("双模态编码与对齐", "Dual-Modal Encoding"),
                node_ids=["whisper_enc", "avhubert"],
                role="encode",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
            SubsystemGroup(
                id="g_step23",
                title=T("门控抗噪融合与 LLM 低率解码", "Gated Anti-Noise Fusion & Low-Rate LLM"),
                node_ids=["flamingo", "mms_llama"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=7.0,
            ),
        ],
        edges=[
            ArchEdge(src="noisy_aud", dst="whisper_enc", kind="data", tensor_pill="Log-Mel"),
            ArchEdge(src="lip_roi", dst="avhubert", kind="data", tensor_pill="25 fps"),
            ArchEdge(src="whisper_enc", dst="flamingo", kind="data", tensor_pill="h (50 Hz)"),
            ArchEdge(src="avhubert", dst="flamingo", kind="control", label=T("门控交叉注入", "Gated XATTN")),
            ArchEdge(src="flamingo", dst="mms_llama", kind="data", tensor_pill="3.5 tok/s"),
            ArchEdge(
                src="lip_roi",
                dst="mms_llama",
                kind="interrupt",
                label=T("遮挡/侧脸退化 -> 自动回落纯音频", "Occlusion/Profile -> Audio Fallback"),
                routing="u_bottom",
                u_offset=20.0,
            ),
        ],
        footer=T(
            "失效边界：纯视觉唇读受同视位音素（如 /p,b,m/ 唇形相同）制约，单独识别上限有限；训练须随机整段丢弃视频（modality dropout），确保侧脸或遮挡时平稳回退至纯音频。",
            "Boundary: Visual-only lipreading hits homophene limits (/p,b,m/ share lip shapes); train with modality dropout so occluded or profile faces fall back cleanly to audio.",
        ),
        footer_role="output",
        legend_roles=("input", "encode", "backbone", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# Exported Native Bilingual Registry (14 Vol.1 v3 SVG pairs)
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v1_00_funnel_paradigms.svg", build_v3_v1_00_funnel_paradigms),
    ("svg_v3_v1_01_hardware_pathologies.svg", build_v3_v1_01_hardware_pathologies),
    ("svg_v3_v1_02_front_gate_aec_bifurcation.svg", build_v3_v1_02_front_gate_aec_bifurcation),
    ("svg_v3_v1_03_conformer_zipformer.svg", build_v3_v1_03_conformer_zipformer),
    ("svg_v3_v1_04_aut_dynamic_window.svg", build_v3_v1_04_aut_dynamic_window),
    ("svg_v3_v1_05_adapters_norm_calib.svg", build_v3_v1_05_adapters_norm_calib),
    ("svg_v3_v1_06_ssl_eight_families.svg", build_v3_v1_06_ssl_eight_families),
    ("svg_v3_v1_07_ctc_rnnt_tdt_lattice.svg", build_v3_v1_07_ctc_rnnt_tdt_lattice),
    ("svg_v3_v1_08_flagship_asr_evolution.svg", build_v3_v1_08_flagship_asr_evolution),
    ("svg_v3_v1_09_asr_engineering_pipeline.svg", build_v3_v1_09_asr_engineering_pipeline),
    ("svg_v3_v1_10_simulst_reorder_walkthrough.svg", build_v3_v1_10_simulst_reorder_walkthrough),
    ("svg_v3_v1_11_speaker_stack_tse.svg", build_v3_v1_11_speaker_stack_tse),
    ("svg_v3_v1_12_cocktail_table_filter.svg", build_v3_v1_12_cocktail_table_filter),
    ("svg_v3_v1_13_avsr_lip_fusion.svg", build_v3_v1_13_avsr_lip_fusion),
]
