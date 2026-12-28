"""Native bilingual publication SVG renderers for Vol.2 v3 (10 pairs: Ch10-Ch16).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v2_01_sed_music_lalm.svg           (Ch10: Speech/Env/Music + PSDS1/2 + CQT->MERT/MuQ + LALM flow)
  02  svg_v3_v2_02_dpi_asa_scene.svg            (Ch11: 4-track ASA + bypassing DPI funnel + speaker z-norm debiasing)
  03  svg_v3_v2_03_emotion2vec_secap.svg        (Ch11: emotion2vec + SECap CLUB MI + SD-Eval 4D 7,303 utt / 8.76 h)
  04  svg_v3_v2_04_6frontends_bbpe_kv.svg       (Ch12: 6 frontends ledger + G18 BBPE masked_scatter + 4-stage KV)
  05  svg_v3_v2_05_tmrope_3d_interleaved.svg    (Ch12: 1D RoPE clocks -> 3D Interleaved TMRoPE 6.40s wrap vs 108.19h / 112.52h)
  06  svg_v3_v2_06_moe_deltanet_memory.svg      (Ch12: Multimodal MoE pathologies + Gated DeltaNet 3:1 vs 1-hr A/V GQA KV)
  07  svg_v3_v2_07_qwen_omni_evolution.svg      (Ch13: Qwen2.5 -> 3 -> 3.5 -> 3.8-Omni-Flash 4-gen Thinker-Talker)
  08  svg_v3_v2_08_thinker_15_landscape.svg     (Ch14: 15 flagship Thinker families 4-quadrant technical landscape)
  09  svg_v3_v2_09_reasoning_zoom_memory.svg    (Ch15: Inverse scaling + periodic re-injection/bias + 4 tools + 4 memory engines)
  10  svg_v3_v2_10_audiosae_sarsteer_4steps.svg (Ch16: Probes/LatentLens -> Delta IE -> AudioSAE -> SARSteer SVD)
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
    """Draw a warm-paper panel card with tinted header strip; returns inner (ix, iy, iw, ih)."""
    st = role_style(role)
    canvas.rect(x, y, w, h, fill=PALETTE["surface"], stroke=st["stroke"], stroke_width=1.3, rx=7.0)
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, header_h, fill=st["fill"], stroke="none", rx=6.0)
    canvas.rect(x + 1.0, y + header_h - 5.0, w - 2.0, 6.0, fill=st["fill"], stroke="none")
    canvas.line(x + 1.0, y + header_h + 1.0, x + w - 1.0, y + header_h + 1.0, stroke=st["border_soft"], stroke_width=0.95)
    if badge:
        canvas.text(x + 10.0, y + 1.0 + header_h / 2.0, title, size=10.8, fill=st["text"], weight=700, anchor="start")
        draw_arch_badge(canvas, x + w - 8.0, y + 1.0 + header_h / 2.0, badge, role=role, lang=lang, font_size=9.5, anchor="end")
    else:
        canvas.text(x + w / 2.0, y + 1.0 + header_h / 2.0, title, size=10.8, fill=st["text"], weight=700, anchor="middle")
    return (x + 10.0, y + header_h + 8.0, w - 20.0, h - header_h - 16.0)


def _finalize_canvas(canvas: ArchSvgCanvas, bottom_y: float) -> tuple[str, SvgCanvas]:
    """Snap canvas height cleanly to rendered content bottom with balanced margin."""
    canvas.height = float(math.ceil(bottom_y + 14.0))
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 01: Speech/Env/Music 3D Diff + Weak SED PSDS1/2 + Music SSL + Early LALM (Ch10)
# ---------------------------------------------------------------------------

def build_v3_v2_01_sed_music_lalm(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "非语音音频理解全景：三维声学差异、SED 容差带、音乐表征与早期 LALM 演进",
            "Non-Speech Audio Landscape: 3D Acoustics, SED PSDS1/2, Music SSL & Early LALMs",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：跨越纯语音边界——辨析语音/环境音/音乐物理差异，用 PSDS 替代 mAP 盲区，串联 CQT->MERT/MuQ 与早期 LALM 演进",
            "Guide: Beyond speech—contrasting 3 acoustic domains, PSDS1/2 vs frame mAP, CQT->MERT/MuQ, and early LALM evolution",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "核心启示：纯语音编码器缺乏对非谐波瞬态与多声部音乐的分辨力；统一音频理解需要事件定位评测（PSDS1/2）与多域表征协同。",
            "Takeaway: Speech-only encoders under-represent transient events and polyphonic music; unified audio understanding pairs PSDS1/2 evaluation with multi-domain encoders.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top row: 3 equal cards
    cg = 12.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg) / 3.0
    h1 = 296.0

    # Card 1: 3D Acoustic Differences (Speech / Environmental / Music)
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w3,
        h1,
        pick_text(T("1. 三类音频三维声学差异", "1. 3-Domain Acoustic Profile"), lang),
        role="encode",
        badge="3D Axes",
        lang=lang,
    )
    # 3 normalized bar comparison rows: Temporal Structure, Harmonicity, Polyphonic Overlap
    chart_y = iy + 2.0
    chart_h = 152.0
    canvas.rect(ix, chart_y, iw, chart_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    # Mini legend at top of chart
    leg_items = [
        (pick_text(T("语音", "Speech"), lang), role_style("encode")["stroke"], ix + 10.0),
        (pick_text(T("环境音", "Env"), lang), role_style("decode")["stroke"], ix + 94.0),
        (pick_text(T("音乐", "Music"), lang), role_style("backbone")["stroke"], ix + 188.0),
    ]
    for lbl, col, lx in leg_items:
        canvas.rect(lx, chart_y + 8.0, 9.0, 9.0, fill=col, stroke="none", rx=2.0)
        canvas.text(lx + 13.0, chart_y + 12.5, lbl, size=9.5, fill=PALETTE["ink_2"], weight=700)

    axes = [
        (T("时序规律 (音素/节拍)", "Temporal Order"), (0.85, 0.30, 0.92)),
        (T("谐波/音高结构", "Harmonic Pitch"), (0.72, 0.22, 0.96)),
        (T("多源重叠密度", "Overlap Density"), (0.28, 0.88, 0.94)),
    ]
    ay = chart_y + 30.0
    bar_x0 = ix + 10.0
    bar_max = iw - 20.0
    cols_3 = [role_style("encode")["stroke"], role_style("decode")["stroke"], role_style("backbone")["stroke"]]
    for ax_t, vals in axes:
        canvas.text(bar_x0, ay + 5.0, pick_text(ax_t, lang), size=9.5, fill=PALETTE["ink"], weight=700)
        for bi, v in enumerate(vals):
            by = ay + 14.0 + bi * 7.5
            canvas.rect(bar_x0, by, bar_max, 5.5, fill=PALETTE["grid"], stroke="none", rx=2.5)
            canvas.rect(bar_x0, by, bar_max * v, 5.5, fill=cols_3[bi], stroke="none", rx=2.5)
        ay += 40.0

    d1 = wrap_text_lang(
        T(
            "语音：共振峰+音素序列；\n环境音：非谐波瞬态+强重叠（撞击/警笛/风声）；\n音乐：对数倍频程和声、跨小节节拍与多乐器复调。",
            "Speech: formants & phoneme chains;\nEnv: non-harmonic transients & heavy overlap;\nMusic: log-octave harmony, meter & polyphony.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, chart_y + chart_h + 8.0, d1, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Card 2: Weakly Supervised SED: PSDS1/2 Tolerance Bands vs Frame mAP Blindspot
    x2 = pad_x + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x2,
        y,
        w3,
        h1,
        pick_text(T("2. 弱监督 SED：PSDS1/2 vs mAP", "2. Weak SED: PSDS1/2 vs mAP"), lang),
        role="decode",
        badge="DTC / GTC",
        lang=lang,
    )
    box_y = iy + 2.0
    box_h = 152.0
    canvas.rect(ix, box_y, iw, box_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    # Row A: Ground Truth Event
    tx0 = ix + 62.0
    tw = iw - 72.0
    canvas.text(ix + 8.0, box_y + 24.0, pick_text(T("真值事件", "GT Event"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    canvas.rect(tx0, box_y + 15.0, tw, 18.0, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.8, rx=3.0)
    gt_x, gt_w = tx0 + tw * 0.22, tw * 0.46
    canvas.rect(gt_x, box_y + 16.0, gt_w, 16.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=3.0)
    canvas.text(gt_x + gt_w / 2.0, box_y + 24.0, "Dog Bark", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)

    # Row B: Fragmented Pred (High frame mAP, fails PSDS1)
    canvas.text(ix + 8.0, box_y + 62.0, pick_text(T("碎片预测", "Frag Pred"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    canvas.rect(tx0, box_y + 53.0, tw, 18.0, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.8, rx=3.0)
    for fx, fw in ((0.23, 0.10), (0.37, 0.08), (0.49, 0.09), (0.61, 0.06)):
        canvas.rect(tx0 + tw * fx, box_y + 55.0, tw * fw, 14.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=2.0)
    canvas.text(tx0 + tw / 2.0, box_y + 82.0, pick_text(T("帧 mAP 偏高，但边界碎裂被 PSDS1 重罚", "High frame mAP, yet PSDS1 penalizes splits"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Row C: PSDS1/2 Tolerance Band
    canvas.text(ix + 8.0, box_y + 114.0, "PSDS1/2", size=9.5, fill=role_style("decode")["text"], weight=700, mono=True)
    canvas.rect(tx0, box_y + 104.0, tw, 18.0, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.8, rx=3.0)
    # DTC/GTC tolerance band around GT
    canvas.rect(gt_x - 12.0, box_y + 102.0, gt_w + 24.0, 22.0, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.0, dash="3,2", rx=3.5)
    canvas.rect(gt_x - 3.0, box_y + 106.0, gt_w + 6.0, 14.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.2, rx=2.5)
    canvas.text(tx0 + tw / 2.0, box_y + 136.0, pick_text(T("PSDS1 严卡起止 | PSDS2 重类间抗混淆", "PSDS1: tight onset/offset | PSDS2: class sep."), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="middle")

    d2 = wrap_text_lang(
        T(
            "弱监督仅给整段 clip 标签；帧级 mAP 独立判帧忽视起止完整度，PSDS1/2 引入 DTC/GTC 容差与交叉触发惩罚，成为事件检测金标准。",
            "Weak labels give clip tags only; frame mAP ignores fragmentation, while PSDS1/2 enforce DTC/GTC tolerances and cross-trigger penalties.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, box_y + box_h + 8.0, d2, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Card 3: Music Representation CQT/Chroma -> MERT/MuQ
    x3 = x2 + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x3,
        y,
        w3,
        h1,
        pick_text(T("3. 音乐表征：CQT/Chroma->MERT/MuQ", "3. Music: CQT/Chroma -> MERT/MuQ"), lang),
        role="backbone",
        badge="Log-Pitch",
        lang=lang,
    )
    m_y = iy + 2.0
    m_h = 152.0
    canvas.rect(ix, m_y, iw, m_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    # Two-tier vertical flow inside box
    s1_x, s1_y, s1_w, s1_h = ix + 10.0, m_y + 10.0, iw - 20.0, 52.0
    canvas.rect(s1_x, s1_y, s1_w, s1_h, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.1, rx=5.0)
    canvas.text(s1_x + 8.0, s1_y + 15.0, pick_text(T("传统声学前置：CQT + 12 维 Chroma", "Acoustic Prior: CQT + 12D Chroma"), lang), size=9.8, fill=role_style("encode")["text"], weight=700)
    canvas.text(s1_x + 8.0, s1_y + 34.0, pick_text(T("等比频率格对齐半音，折叠八度提炼和弦轮廓", "Log-spaced bins match semitones & fold octaves"), lang), size=9.5, fill=PALETTE["ink_2"])

    # Down arrow
    mid_mx = ix + iw / 2.0
    canvas.line(mid_mx, s1_y + s1_h + 1.0, mid_mx, s1_y + s1_h + 22.0, stroke=role_style("backbone")["stroke"], stroke_width=1.6, arrow_end="arch-backbone")
    canvas.text(mid_mx + 8.0, s1_y + s1_h + 11.0, pick_text(T("声学+音乐双师自监督", "Acoustic+Music SSL"), lang), size=9.5, fill=role_style("backbone")["text"], weight=700)

    s2_y, s2_h = s1_y + s1_h + 24.0, 56.0
    canvas.rect(s1_x, s2_y, s1_w, s2_h, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(s1_x + 8.0, s2_y + 15.0, "MERT / MuQ (Music SSL)", size=10.0, fill=role_style("backbone")["text"], weight=700, mono=True)
    canvas.text(s1_x + 8.0, s2_y + 34.0, pick_text(T("MERT: EnCodec+CQT 伪标 | MuQ: Mel-RVQ 掩码", "MERT: EnCodec+CQT targets | MuQ: Mel-RVQ mask"), lang), size=9.5, fill=PALETTE["ink_2"])

    d3 = wrap_text_lang(
        T(
            "线性 Mel 在低频分辨率不足，易把贝斯与和弦混成一团；CQT 对齐十二平均律，MERT/MuQ 借掩码预测兼顾乐器音色与和声结构。",
            "Linear Mel blurs bass & chords; CQT aligns with 12-TET semitones, and MERT/MuQ learn timbre plus harmonic structure via masked prediction.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, m_y + m_h + 8.0, d3, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Bottom Section: Early LALM Evolution Flow (LTU-AS -> SALMONN -> Qwen2-Audio -> Native Omni)
    sec2_y = y + h1 + 14.0
    sec2_h = 166.0
    canvas.rect(pad_x, sec2_y, V3_WIDTH - 2 * pad_x, sec2_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.1, rx=8.0)
    canvas.text(
        pad_x + 12.0,
        sec2_y + 15.0,
        pick_text(T("4. 早期音频大语言模型（LALM）架构演进流：从外挂拼接走向统一原生全模态", "4. Early LALM Evolution Stream: From Multi-Encoder Patching to Unified Omni Thinkers"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    stages = [
        (
            "input",
            "LTU-AS (2023)",
            "Whisper + AT",
            T("Whisper 语音 + AST/Whisper-AT 事件特征拼接，LoRA 接入 LLaMA，首证联合问答。", "Pairs Whisper speech + Whisper-AT event features via LoRA into LLaMA for joint QA."),
        ),
        (
            "encode",
            "SALMONN (2023)",
            "Dual + Q-Former",
            T("Whisper + BEATs 双编码器经窗口 Q-Former 对齐 Vicuna，涌现跨音频推理与讲故事。", "Whisper + BEATs dual encoders bridged by Window Q-Former; unlocks emergent reasoning."),
        ),
        (
            "backbone",
            "Qwen2-Audio (2024)",
            "Unified Enc",
            T("单一 Whisper-large-v3 连续投影直入 LLM，取消显式任务标签，自由语音对话+声景分析。", "Single Whisper-large-v3 continuous projector; drops task tags for free chat + audio analysis."),
        ),
        (
            "output",
            T("原生 Omni Thinker", "Native Omni Thinker"),
            "Ch12-Ch14 ->",
            T("自研 AuT 低帧率编码、3D TMRoPE 时空对齐与双脑全双工发声，进入本卷核心主线。", "Custom low-rate AuT encoders, 3D TMRoPE alignment, and dual-brain duplex (Ch12-Ch14)."),
        ),
    ]
    n_st = len(stages)
    gap_st = 22.0
    st_w = (V3_WIDTH - 2 * pad_x - 24.0 - (n_st - 1) * gap_st) / n_st
    st_y = sec2_y + 30.0
    st_h = 124.0
    for idx, (role, title_t, bdg, desc_t) in enumerate(stages):
        sx = pad_x + 12.0 + idx * (st_w + gap_st)
        six, siy, siw, _ = _draw_panel_card(
            canvas,
            sx,
            st_y,
            st_w,
            st_h,
            pick_text(title_t, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=26.0,
        )
        lines = wrap_text_lang(desc_t, siw, lang, font_size=10.5)
        canvas.multiline_text(six, siy + 2.0, lines, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])
        if idx < n_st - 1:
            ax1 = sx + st_w + 2.0
            ax2 = sx + st_w + gap_st - 2.0
            ay_m = st_y + st_h / 2.0
            canvas.line(ax1, ay_m, ax2, ay_m, stroke=PALETTE["ink_2"], stroke_width=1.8, arrow_end="arch-data")

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 02: 4-Track ASA Unified View + Bypassing DPI Funnel + Speaker z-norm Debiasing (Ch11)
# ---------------------------------------------------------------------------

def build_v3_v2_02_dpi_asa_scene(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "四轨听觉场景分析（ASA）统一视图、规避 DPI 文本漏斗与说话人 z-norm 去偏",
            "Four-Track Auditory Scene Analysis (ASA), Bypassing DPI Funnel & Speaker z-norm",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：将单轨混合声波拆解为身份/词面/副语言/声景四路并行表征，规避纯文本 DPI 信息漏斗，并用说话人 z-norm 消除基线偏差",
            "Guide: Factorizing raw audio into 4 parallel ASA tracks to bypass the text DPI funnel, plus per-speaker z-norm debiasing",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "反讽与误判边界：只看文本会漏掉嘲讽语调，不做说话人归一化会把天生高音/急语速误判为愤怒；四轨联合与基线去偏缺一不可。",
            "Sarcasm & bias boundary: Text-only misses irony, while raw acoustics misread naturally high-pitched/fast speakers as angry; combine 4-track ASA with z-norm.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 680.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Left 62%: 4-Track ASA Unified Architecture; Right 38%: Speaker z-norm Before/After
    gap_lr = 14.0
    left_w = 612.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 446.0

    # Left Container
    lx, ly, lw, lh = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 四轨听觉场景分析（ASA）并行解耦视图", "A. Four-Track Auditory Scene Analysis (ASA) View"), lang),
        role="encode",
        badge="4-Track ASA",
        lang=lang,
    )
    # Input node on far left of panel
    in_x, in_y, in_w, in_h = lx, ly + 104.0, 108.0, 184.0
    st_in = role_style("input")
    canvas.rect(in_x, in_y, in_w, in_h, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.3, rx=6.0)
    canvas.text(in_x + in_w / 2.0, in_y + 18.0, pick_text(T("混合声波", "Mixed Audio"), lang), size=10.5, fill=st_in["text"], weight=700, anchor="middle")
    # Mini waveform inside input box
    pts_w = []
    wy_mid = in_y + 62.0
    for i in range(44):
        u = i / 43.0
        px = in_x + 10.0 + u * (in_w - 20.0)
        amp = 16.0 * (0.35 + 0.65 * math.sin(math.pi * u))
        val = amp * math.sin(2.0 * math.pi * 6.0 * u) * math.cos(2.0 * math.pi * 2.5 * u)
        pts_w.append((px, wy_mid - val))
    svg_polyline(canvas, pts_w, stroke=st_in["stroke"], stroke_width=1.4)
    in_desc = wrap_text_lang(T("一句话同时叠加：谁、说什么、怎么说、身处何地", "One wave carries: who, what, how & where"), in_w - 14.0, lang, font_size=9.5)
    canvas.multiline_text(in_x + in_w / 2.0, in_y + 98.0, in_desc, size=9.5, line_height=1.32, fill=PALETTE["ink_2"], anchor="middle")

    # 4 Horizontal Parallel Tracks in middle
    tr_x = in_x + in_w + 22.0
    tr_w = 344.0
    tr_h = 88.0
    tr_gap = 12.0
    out_x = tr_x + tr_w + 22.0
    out_w = lx + lw - out_x

    tracks = [
        (
            "encode",
            T("轨 1 · 说话人身份 (Who)", "Track 1 · Speaker ID (Who)"),
            "e_{spk}",
            T("声道共振峰与音色嵌入，锁定多轮角色与说话人基线参数。", "Vocal-tract timbre embedding; locks turn identity & baseline stats."),
        ),
        (
            "input",
            T("轨 2 · 文本词面 (What)", "Track 2 · Lexical Content (What)"),
            "y_{txt}",
            T("音素与字词语义转写，提供事实命题与字面情感极性。", "Phoneme & lexical transcript; yields literal statement polarity."),
        ),
        (
            "backbone",
            T("副语言/情绪/反讽（规避 DPI 文本漏斗）", "Paralinguistics & Irony (Bypassing DPI Funnel)"),
            "",
            T("直通 f_{0} 轮廓、语速、能量、笑叹；绕过纯文本漏斗捕捉词面-韵律冲突反讽。", "Preserves f_{0}, tempo, energy & laughs; bypasses text funnel to catch irony."),
        ),
        (
            "decode",
            T("轨 4 · 背景声学事件 (Where)", "Track 4 · Background Events (Where)"),
            "SED",
            T("识别警笛/雨声/掌声/混响与配乐，补全物理空间上下文。", "Detects sirens, rain, applause, reverb & music for scene context."),
        ),
    ]
    tr_y0 = ly + 4.0
    out_y = ly + 98.0
    out_h = 196.0
    st_out = role_style("output")
    canvas.rect(out_x, out_y, out_w, out_h, fill=st_out["fill"], stroke=st_out["stroke"], stroke_width=1.35, rx=6.0)
    canvas.text(out_x + out_w / 2.0, out_y + 20.0, pick_text(T("联合意图", "Joint Intent"), lang), size=10.5, fill=st_out["text"], weight=700, anchor="middle")
    canvas.text(out_x + out_w / 2.0, out_y + 38.0, pick_text(T("场景决策", "Decision"), lang), size=10.5, fill=st_out["text"], weight=700, anchor="middle")
    out_lines = wrap_text_lang(
        T("词面「太棒了」+ 拖长降调 + 叹息 => 识别反讽并安抚回应", "Literal 'Great!' + flat drawl + sigh => detect sarcasm & empathize"),
        out_w - 12.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(out_x + out_w / 2.0, out_y + 62.0, out_lines, size=9.5, line_height=1.32, fill=PALETTE["ink_2"], anchor="middle")

    for idx, (role, t_title, bdg, desc_t) in enumerate(tracks):
        ty = tr_y0 + idx * (tr_h + tr_gap)
        tix, tiy, tiw, _ = _draw_panel_card(
            canvas,
            tr_x,
            ty,
            tr_w,
            tr_h,
            pick_text(t_title, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=26.0,
        )
        tlines = wrap_text_lang(desc_t, tiw, lang, font_size=10.2)
        canvas.multiline_text(tix, tiy, tlines, size=10.2, line_height=1.32, fill=PALETTE["ink_2"])
        # Arrows from input -> track and track -> output
        draw_bus_arrow(
            canvas,
            in_x + in_w,
            in_y + 28.0 + idx * 42.0,
            tr_x,
            ty + tr_h / 2.0,
            kind="data" if idx != 2 else "control",
            routing="h_mid",
            via_x=in_x + in_w + 11.0,
            lang=lang,
        )
        draw_bus_arrow(
            canvas,
            tr_x + tr_w,
            ty + tr_h / 2.0,
            out_x,
            out_y + 34.0 + idx * 42.0,
            kind="data" if idx != 2 else "control",
            routing="h_mid",
            via_x=tr_x + tr_w + 11.0,
            lang=lang,
        )

    # Right Container: Speaker z-norm Debiasing Before vs After
    rx_box = pad_x + left_w + gap_lr
    rix, riy, riw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 说话人 z-norm 去偏前后对照", "B. Speaker z-norm Debiasing"), lang),
        role="accent_red",
        badge="Debias",
        lang=lang,
    )

    # Top subplot: BEFORE z-norm (Absolute Acoustic Space -> False Anger)
    p1_y, p1_h = riy + 2.0, 152.0
    canvas.rect(rix, p1_y, riw, p1_h, fill=PALETTE["panel"], stroke=role_style("accent_red")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(rix + 8.0, p1_y + 13.0, pick_text(T("去偏前：原始绝对声学坐标（基线混叠）", "Before: Raw Acoustic Features (Baseline Shift)"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    # Axes
    ax_x0, ax_x1 = rix + 32.0, rix + riw - 14.0
    ax_y0, ax_y1 = p1_y + 26.0, p1_y + p1_h - 24.0
    canvas.line(ax_x0, ax_y1, ax_x1, ax_y1, stroke=PALETTE["ink_3"], stroke_width=1.0)
    canvas.line(ax_x0, ax_y0, ax_x0, ax_y1, stroke=PALETTE["ink_3"], stroke_width=1.0)
    # Threshold line (Global "Angry" threshold)
    thr_x = ax_x0 + (ax_x1 - ax_x0) * 0.56
    canvas.line(thr_x, ax_y0, thr_x, ax_y1, stroke=ACCENT_RED, stroke_width=1.2, dash="4,3")
    canvas.text(thr_x, ax_y0 + 7.0, pick_text(T("全局愤怒门限", "Global Anger Thr"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    # Speaker A (calm low-pitched) vs Speaker B (calm high-pitched/fast -> falls right of threshold!)
    canvas.rect(ax_x0 + 16.0, ax_y1 - 44.0, 68.0, 34.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.1, rx=14.0)
    canvas.text(ax_x0 + 50.0, ax_y1 - 27.0, pick_text(T("甲·平静", "Spk A Calm"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.rect(thr_x + 12.0, ax_y0 + 22.0, 104.0, 36.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.2, rx=14.0)
    canvas.text(thr_x + 64.0, ax_y0 + 34.0, pick_text(T("乙·平静(高音)", "Spk B Calm"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(thr_x + 64.0, ax_y0 + 48.0, pick_text(T("误判为愤怒!", "False Anger!"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(ax_x1, ax_y1 + 11.0, pick_text(T("原始 f_{0} / 语速 ->", "Raw f_{0} / Tempo ->"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="end")

    # Middle Formula Pill
    fm_y = p1_y + p1_h + 10.0
    fm_h = 34.0
    canvas.rect(rix, fm_y, riw, fm_h, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=5.0)
    canvas.text(
        rix + riw / 2.0,
        fm_y + fm_h / 2.0,
        "z_{s,t} = (x_{s,t} - μ_{s}) / (σ_{s} + ε)",
        size=10.8,
        fill=ACCENT_GREEN,
        weight=700,
        anchor="middle",
        mono=True,
    )

    # Bottom subplot: AFTER z-norm (Normalized Deviation Space -> Clean Emotion Separation)
    p2_y, p2_h = fm_y + fm_h + 10.0, 152.0
    canvas.rect(rix, p2_y, riw, p2_h, fill=PALETTE["panel"], stroke=role_style("output")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(rix + 8.0, p2_y + 13.0, pick_text(T("去偏后：说话人 z-norm 相对偏移（情绪纯净）", "After: Per-Speaker z-norm (Clean Emotion)"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)
    bx_x0, bx_x1 = rix + 32.0, rix + riw - 14.0
    bx_y0, bx_y1 = p2_y + 26.0, p2_y + p2_h - 24.0
    canvas.line(bx_x0, bx_y1, bx_x1, bx_y1, stroke=PALETTE["ink_3"], stroke_width=1.0)
    canvas.line(bx_x0, bx_y0, bx_x0, bx_y1, stroke=PALETTE["ink_3"], stroke_width=1.0)
    z0_x = bx_x0 + (bx_x1 - bx_x0) * 0.34
    z_thr = bx_x0 + (bx_x1 - bx_x0) * 0.62
    canvas.line(z0_x, bx_y0, z0_x, bx_y1, stroke=PALETTE["muted"], stroke_width=1.0, dash="2,2")
    canvas.line(z_thr, bx_y0, z_thr, bx_y1, stroke=ACCENT_GREEN, stroke_width=1.2, dash="4,3")
    canvas.text(z0_x, bx_y0 + 7.0, "z = 0", size=9.5, fill=PALETTE["muted"], weight=700, anchor="middle", mono=True)
    canvas.text(z_thr + 6.0, bx_y0 + 7.0, "z > +1.5σ", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start", mono=True)
    # Both Speaker A & B calm clusters align at z=0
    canvas.rect(z0_x - 42.0, bx_y1 - 56.0, 84.0, 44.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=16.0)
    canvas.text(z0_x, bx_y1 - 40.0, pick_text(T("甲/乙 平静对齐", "Spk A/B Calm"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(z0_x, bx_y1 - 24.0, pick_text(T("零偏误", "Aligned"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    # True anger cluster clearly right of threshold
    canvas.rect(z_thr + 12.0, bx_y0 + 26.0, 96.0, 40.0, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.2, rx=14.0)
    canvas.text(z_thr + 60.0, bx_y0 + 46.0, pick_text(T("真实激动/愤怒", "True Anger"), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="middle")
    canvas.text(bx_x1, bx_y1 + 11.0, pick_text(T("归一化偏移 z ->", "Normalized Delta z ->"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="end")

    note_r = wrap_text_lang(
        T("在线场景可用前 5-10 s 指数滑动均值估计 μ_{s}, σ_{s}，快速消除男女音高与方言语速基线差。", "Streaming uses 5-10 s EMA for μ_{s}, σ_{s}, removing gender/pitch & dialect tempo bias."),
        riw,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(rix, p2_y + p2_h + 6.0, note_r, size=10.2, line_height=1.32, fill=PALETTE["ink_2"])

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
# 03: emotion2vec + SECap + SD-Eval (4D Paralinguistic Eval: 7,303 / 8.76 h) (Ch11)
# ---------------------------------------------------------------------------

def build_v3_v2_03_emotion2vec_secap(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "情感表征、自然语言描述与副语言评测对照：emotion2vec、SECap 与 SD-Eval",
            "Emotion SSL, Captioning & Paralinguistic Eval: emotion2vec, SECap & SD-Eval",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧 emotion2vec 借帧级+句级自监督提炼通用表征，右侧 SECap 解耦语言与声学生成描述，底部锚定 SD-Eval 四维基准",
            "Guide: emotion2vec frame+utterance SSL (left), SECap content/emotion disentanglement (right), anchored by SD-Eval 4D eval",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "评测范式跃迁：从 4-7 类闭集情感分类转向开放式副语言描述（SECap）与对话级四维应答评测（SD-Eval 7,303 句 / 8.76 h）。",
            "Paradigm shift: Moving from 4-7 fixed emotion classes to open-ended captions (SECap) and 4D spoken-dialogue evaluation (SD-Eval: 7,303 utt / 8.76 h).",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 680.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    half_w = (V3_WIDTH - 2 * pad_x - gap_lr) / 2.0
    top_h = 264.0

    # Left Card: emotion2vec (Frame + Utterance Self-Supervised Online Distillation)
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        half_w,
        top_h,
        pick_text(T("A. emotion2vec：逐帧 + 逐句自监督情感表征", "A. emotion2vec: Frame + Utterance SSL"), lang),
        role="encode",
        badge="Online Distill",
        lang=lang,
    )
    # Mini architecture diagram inside card
    box_y = iy + 2.0
    box_h = 146.0
    canvas.rect(ix, box_y, iw, box_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    # Teacher branch (top) & Student branch (bottom)
    bw_l, bw_m, bw_r = 98.0, 152.0, 166.0
    bx1 = ix + 10.0
    bx2 = bx1 + bw_l + 22.0
    bx3 = bx2 + bw_m + 22.0
    # Input audio on left
    canvas.rect(bx1, box_y + 44.0, bw_l, 56.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=1.1, rx=5.0)
    canvas.text(bx1 + bw_l / 2.0, box_y + 64.0, pick_text(T("原始语音", "Raw Speech"), lang), size=9.8, fill=role_style("input")["text"], weight=700, anchor="middle")
    canvas.text(bx1 + bw_l / 2.0, box_y + 82.0, pick_text(T("无情感标签", "Unlabeled"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    # Teacher (EMA, full view)
    canvas.rect(bx2, box_y + 12.0, bw_m, 48.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(bx2 + bw_m / 2.0, box_y + 28.0, pick_text(T("EMA 教师 (全视图)", "EMA Teacher (Full)"), lang), size=9.8, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.text(bx2 + bw_m / 2.0, box_y + 45.0, pick_text(T("无掩码目标特征", "Unmasked targets"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Student (Masked + Learnable Utterance Tokens)
    canvas.rect(bx2, box_y + 84.0, bw_m, 50.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(bx2 + bw_m / 2.0, box_y + 100.0, pick_text(T("学生 (掩码 + [UTT])", "Student (Mask+[UTT])"), lang), size=9.8, fill=role_style("backbone")["text"], weight=700, anchor="middle")
    canvas.text(bx2 + bw_m / 2.0, box_y + 118.0, pick_text(T("可学习全局句级 Token", "Learnable global token"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Dual Losses on right
    canvas.rect(bx3, box_y + 12.0, bw_r, 52.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.15, rx=5.0)
    canvas.text(bx3 + bw_r / 2.0, box_y + 28.0, pick_text(T("逐帧局部损失 L_{frame}", "Frame Loss L_{frame}"), lang), size=9.8, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(bx3 + bw_r / 2.0, box_y + 47.0, pick_text(T("捕获局部重音/颤音", "Local pitch/tremor"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    canvas.rect(bx3, box_y + 80.0, bw_r, 54.0, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(bx3 + bw_r / 2.0, box_y + 98.0, pick_text(T("逐句全局损失 L_{utt}", "Utterance Loss L_{utt}"), lang), size=9.8, fill=role_style("decode")["text"], weight=700, anchor="middle")
    canvas.text(bx3 + bw_r / 2.0, box_y + 117.0, pick_text(T("聚合整句主情绪态", "Global emotion state"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    draw_bus_arrow(canvas, bx1 + bw_l, box_y + 58.0, bx2, box_y + 36.0, kind="data", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, bx1 + bw_l, box_y + 86.0, bx2, box_y + 109.0, kind="data", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, bx2 + bw_m, box_y + 36.0, bx3, box_y + 38.0, kind="control", routing="straight", lang=lang)
    draw_bus_arrow(canvas, bx2 + bw_m, box_y + 109.0, bx3, box_y + 107.0, kind="data", routing="straight", lang=lang)
    # Cross comparison arrow
    canvas.line(bx2 + bw_m + 11.0, box_y + 38.0, bx2 + bw_m + 11.0, box_y + 107.0, stroke=PALETTE["ink_3"], stroke_width=1.0, dash="2,2")

    e_desc = wrap_text_lang(
        T(
            "优势：冻结通用特征提取器，仅需极轻线性头即可在多语种 SER、歌唱情绪与对话情感任务上刷新精度，免去全参数微调。",
            "Strength: Frozen universal extractor needs only a tiny linear head across multilingual SER, singing & dialogue emotion without full fine-tuning.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, box_y + box_h + 8.0, e_desc, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Right Card: SECap (Speech Emotion Captioning via Content/Emotion Disentanglement)
    rx = pad_x + half_w + gap_lr
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        rx,
        y,
        half_w,
        top_h,
        pick_text(T("B. SECap：语言与声学情感解耦生成自然描述", "B. SECap: Content/Emotion Disentangled Captioning"), lang),
        role="backbone",
        badge="Open Caption",
        lang=lang,
    )
    box_y = iy + 2.0
    box_h = 146.0
    canvas.rect(ix, box_y, iw, box_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    sb1 = ix + 10.0
    sw1 = 82.0
    sb2 = sb1 + sw1 + 16.0
    sw2 = 212.0
    sb3 = sb2 + sw2 + 16.0
    sw3 = ix + iw - 10.0 - sb3

    canvas.rect(sb1, box_y + 44.0, sw1, 56.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(sb1 + sw1 / 2.0, box_y + 64.0, pick_text(T("音频编码器", "Audio Enc"), lang), size=9.8, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.text(sb1 + sw1 / 2.0, box_y + 82.0, "HuBERT", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Top branch: Speech Content (Transcript / MI suppression)
    canvas.rect(sb2, box_y + 10.0, sw2, 48.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=1.1, rx=5.0)
    canvas.text(sb2 + sw2 / 2.0, box_y + 26.0, pick_text(T("语言内容分支 (ASR)", "Content Branch (ASR)"), lang), size=9.8, fill=role_style("input")["text"], weight=700, anchor="middle")
    canvas.text(sb2 + sw2 / 2.0, box_y + 43.0, pick_text(T("词面约束，剥离语义泄露", "Isolates lexical text"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    # CLUB Mutual Information Upper-Bound Disentanglement label between branches
    canvas.text(
        sb2 + sw2 / 2.0,
        box_y + 71.0,
        pick_text(T("CLUB 互信息上界解耦", "CLUB MI-Upper-Bound Disentanglement"), lang),
        size=9.5,
        fill=ACCENT_RED,
        weight=700,
        anchor="middle",
    )

    # Bottom branch: Pure Acoustic Emotion Q-Former
    canvas.rect(sb2, box_y + 84.0, sw2, 50.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(sb2 + sw2 / 2.0, box_y + 100.0, pick_text(T("声学情感 Q-Former", "Emotion Q-Former"), lang), size=9.8, fill=role_style("backbone")["text"], weight=700, anchor="middle")
    canvas.text(sb2 + sw2 / 2.0, box_y + 118.0, pick_text(T("仅保留韵律/语气特征", "Pure prosody & affect"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Right: LLM Emotion Caption Generator
    canvas.rect(sb3, box_y + 28.0, sw3, 96.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=5.0)
    canvas.text(sb3 + sw3 / 2.0, box_y + 44.0, pick_text(T("LLM 描述生成", "LLM Captioner"), lang), size=9.8, fill=ACCENT_GREEN, weight=700, anchor="middle")
    cap_ex = wrap_text_lang(T("「压低声音、语速急促，显露克制焦虑」", "'Low hurried voice, restrained anxiety'"), sw3 - 10.0, lang, font_size=9.5)
    canvas.multiline_text(sb3 + sw3 / 2.0, box_y + 58.0, cap_ex, size=9.5, line_height=1.26, fill=PALETTE["ink_2"], anchor="middle")

    draw_bus_arrow(canvas, sb1 + sw1, box_y + 58.0, sb2, box_y + 34.0, kind="data", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, sb1 + sw1, box_y + 86.0, sb2, box_y + 109.0, kind="control", routing="h_mid", lang=lang)
    draw_bus_arrow(canvas, sb2 + sw2, box_y + 109.0, sb3, box_y + 82.0, kind="control", routing="h_mid", lang=lang)

    s_desc = wrap_text_lang(
        T(
            "价值：借 CLUB 互信息上界解耦剥离文本词面干扰，使 LLM 依据纯声学线索生成细粒度自然语言情绪描述，打破离散标签瓶颈。",
            "Value: CLUB MI-upper-bound disentanglement strips lexical leakage so the LLM writes rich emotion captions directly from acoustics.",
        ),
        iw,
        lang,
        font_size=10.5,
    )
    canvas.multiline_text(ix, box_y + box_h + 8.0, s_desc, size=10.5, line_height=1.34, fill=PALETTE["ink_2"])

    # Bottom Section: SD-Eval 4D Paralinguistic Evaluation Suite (7,303 utt / 8.76 h)
    sec2_y = y + top_h + 14.0
    sec2_h = 186.0
    canvas.rect(pad_x, sec2_y, V3_WIDTH - 2 * pad_x, sec2_h, fill=PALETTE["surface"], stroke=role_style("decode")["stroke"], stroke_width=1.25, rx=8.0)
    canvas.rect(pad_x + 1.0, sec2_y + 1.0, V3_WIDTH - 2 * pad_x - 2.0, 29.0, fill=role_style("decode")["fill"], stroke="none", rx=7.0)
    canvas.rect(pad_x + 1.0, sec2_y + 24.0, V3_WIDTH - 2 * pad_x - 2.0, 6.0, fill=role_style("decode")["fill"], stroke="none")
    canvas.text(
        pad_x + 14.0,
        sec2_y + 15.5,
        pick_text(T("C. SD-Eval 四维副语言对话评测基准（考“听懂语气并得体回应”，非纯分类）", "C. SD-Eval 4D Paralinguistic Spoken-Dialogue Benchmark (Response-Level)"), lang),
        size=11.0,
        fill=role_style("decode")["text"],
        weight=700,
    )
    draw_arch_badge(
        canvas,
        V3_WIDTH - pad_x - 10.0,
        sec2_y + 15.5,
        T("7,303 句 · 8.76 h · 4 维度", "7,303 utt · 8.76 h · 4D"),
        role="decode",
        lang=lang,
        font_size=9.5,
        anchor="end",
    )

    dims = [
        (
            "accent_red",
            T("1. 情绪 (Emotion)", "1. Emotion"),
            "Empathy",
            T("同一句话带愤怒、悲伤或兴奋；考察模型能否感知情绪并给出共情回应，而非机械复读文字。", "Same text spoken angrily, sadly, or joyfully; tests empathetic replies instead of literal parroting."),
        ),
        (
            "encode",
            T("2. 口音 (Accent)", "2. Accent"),
            "Regional",
            T("覆盖多区域英语/方言口音差异；检验跨口音指令理解与稳健应答，避免口音偏见。", "Multi-region accent variations; checks cross-accent comprehension and bias-free replies."),
        ),
        (
            "backbone",
            T("3. 年龄 (Age)", "3. Age"),
            "Child/Senior",
            T("区分儿童、成人与老年声学特质；要求自动调整措辞复杂度、礼貌度与安全引导策略。", "Child, adult & senior vocal profiles; requires adapting tone, simplicity, and safety framing."),
        ),
        (
            "output",
            T("4. 环境 (Environment)", "4. Environment"),
            "Acoustic Scene",
            T("叠加咖啡馆、街头、雨声或警报等背景；考模型主动结合声景提出合理建议的能力。", "Cafe, traffic, rain, or alarm scenes; tests scene-aware conversational suggestions."),
        ),
    ]
    dg = 12.0
    dw = (V3_WIDTH - 2 * pad_x - 24.0 - 3 * dg) / 4.0
    dy = sec2_y + 40.0
    dh = 134.0
    for idx, (role, d_title, bdg, d_body) in enumerate(dims):
        dx = pad_x + 12.0 + idx * (dw + dg)
        dix, diy, diw, _ = _draw_panel_card(
            canvas,
            dx,
            dy,
            dw,
            dh,
            pick_text(d_title, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=25.0,
        )
        dlines = wrap_text_lang(d_body, diw, lang, font_size=10.2)
        canvas.multiline_text(dix, diy + 2.0, dlines, size=10.2, line_height=1.34, fill=PALETTE["ink_2"])

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="decode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 04: 6 Frontends Ledger + G18 BBPE masked_scatter + 4-Stage Streaming KV Cache (Ch12)
# ---------------------------------------------------------------------------

def build_v3_v2_04_6frontends_bbpe_kv(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "六类音频前端入 Thinker 账本、G18 BBPE 原地替换与四阶段流式 KV 接续",
            "Six Audio Frontends Ledger, G18 BBPE masked_scatter & 4-Stage Streaming KV Cache",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：先横向对账 6 类音频前端的帧率与维度，再用 G18 占位符 masked_scatter 注入主干，并在 4 阶段流式 KV 中支持打断回滚",
            "Guide: Auditing 6 frontend rates/dims, splicing via G18 BBPE masked_scatter, and managing 4-stage streaming KV with barge-in rollback",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程铁律：音频进入 Thinker 的帧率直接决定长上下文显存线性倍率；流式全双工必须在 KV 层记录每个输出块的时间边界，实现毫秒级回滚。",
            "Engineering rule: Frontend frame rate linearly scales context KV memory; duplex systems must stamp output KV blocks with timestamps for instant rollback.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 574.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    top_h = 286.0

    # Left Panel: 6 Audio Frontends Frame-Rate / Dim Ledger Table
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        top_h,
        pick_text(T("A. 六类音频前端统一进 Thinker 的帧率 / 维度账本", "A. Six Audio Frontends Rate & Dimension Ledger"), lang),
        role="encode",
        badge="6 Frontends",
        lang=lang,
    )
    cols_x = [ix, ix + 136.0, ix + 228.0, ix + 324.0, ix + iw]
    headers = [
        T("前端类型", "Frontend"),
        T("入脑帧率", "Frame Rate"),
        T("特征形态/维度", "Shape / Dim"),
        T("代表系统与特长", "Systems & Trade-off"),
    ]
    hy = iy + 2.0
    hh = 24.0
    canvas.rect(ix, hy, iw, hh, fill=role_style("encode")["header_bg"], stroke=role_style("encode")["border_soft"], stroke_width=0.9, rx=4.0)
    for ci, h_t in enumerate(headers):
        canvas.text(cols_x[ci] + 6.0, hy + hh / 2.0, pick_text(h_t, lang), size=9.8, fill=role_style("encode")["text"], weight=700)

    rows_fe = [
        ("1. Whisper + 2x", "25.0 Hz", "Cont. (50->25)", T("Qwen2-Audio/2.5-Omni；30 s 窗重，2x KV", "Qwen2-Audio/2.5-Omni; 30s chunk, 2x KV"), "encode"),
        ("2. AuT / Conformer", "12.5 / 6.25 Hz", "8x/16x Cont.", T("Qwen3/3.5-Omni, Phi-4；流式动态窗无截断", "Qwen3/3.5-Omni, Phi-4; streaming dyn win"), "backbone"),
        ("3. Single-Codebook", "12.5 Hz", "1D 16K VQ", T("GLM-4-Voice；13:26 交错，细声学有损", "GLM-4-Voice; 13:26 interleave, VQ loss"), "input"),
        ("4. Multi-RVQ Codec", "100 / 12.5 Hz", "8-RVQ Flat/Dly", T("Moshi/Mimi；展平 64x，延迟需 Depth 头", "Moshi/Mimi; flat 64x, delay needs Depth"), "decode"),
        ("5. Cont. + Disc. Sum", "12.5 Hz", "Dual-Path Add", T("Kimi-Audio；同帧相加，编码 ~1.4x", "Kimi-Audio; same-frame sum, ~1.4x enc"), "output"),
        ("6. Patch Fold / AV", "6.25 / ~3.5 Hz", "32:1 / AV Rate", T("MiMo-Audio / MMS-LLaMA；160 ms 起播", "MiMo-Audio / MMS-LLaMA; 160 ms floor"), "decode"),
    ]
    ry = hy + hh + 3.0
    rh = 34.0
    for idx, (f_name, f_rate, f_dim, f_note, r_role) in enumerate(rows_fe):
        bg_c = PALETTE["panel"] if idx % 2 == 0 else PALETTE["surface"]
        canvas.rect(ix, ry, iw, rh - 2.0, fill=bg_c, stroke=PALETTE["line"], stroke_width=0.75, rx=3.5)
        canvas.text(cols_x[0] + 6.0, ry + rh / 2.0 - 1.0, f_name, size=9.8, fill=role_style(r_role)["text"], weight=700)
        canvas.text(cols_x[1] + 6.0, ry + rh / 2.0 - 1.0, f_rate, size=9.5, fill=PALETTE["ink"], weight=600, mono=True)
        canvas.text(cols_x[2] + 6.0, ry + rh / 2.0 - 1.0, f_dim, size=9.5, fill=PALETTE["ink_2"], mono=True)
        canvas.text(cols_x[3] + 6.0, ry + rh / 2.0 - 1.0, pick_text(f_note, lang), size=9.5, fill=PALETTE["ink_2"])
        ry += rh

    # Right Panel: G18 BBPE Vocab Offset + masked_scatter In-Place Splice
    rx = pad_x + left_w + gap_lr
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        rx,
        y,
        right_w,
        top_h,
        pick_text(T("B. G18 BBPE 词表偏移与 masked_scatter 原地替换", "B. G18 BBPE Offset & masked_scatter Splice"), lang),
        role="backbone",
        badge="G18 Splice",
        lang=lang,
    )
    # Row 1: Token ID sequence with BBPE offset
    y_tok = iy + 4.0
    canvas.text(ix, y_tok + 7.0, pick_text(T("1. 统一 Token 序列（音频占位/码本 ID 接在文本词表后）", "1. Token Sequence (Audio IDs Offset After V_{txt})"), lang), size=9.8, fill=PALETTE["ink"], weight=700)
    toks = [("<|im|>", "input"), (pick_text(T("听下", "Hear"), lang), "input"), ("<|A|>", "backbone"), ("<|A|>", "backbone"), ("<|A|>", "backbone"), (pick_text(T("情绪?", "Mood?"), lang), "input")]
    tw_cell = (iw - 5 * 5.0) / 6.0
    for ti, (tlbl, trole) in enumerate(toks):
        tx = ix + ti * (tw_cell + 5.0)
        st = role_style(trole)
        canvas.rect(tx, y_tok + 18.0, tw_cell, 26.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.1, rx=4.0)
        canvas.text(tx + tw_cell / 2.0, y_tok + 31.0, tlbl, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=(tlbl.startswith("<")))
    canvas.text(ix + iw / 2.0, y_tok + 56.0, "G18: id_{glob}(q,k) = V_{txt} + q·V_{a} + k", size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle", mono=True)

    # Row 2: Audio Projector Output
    y_proj = y_tok + 74.0
    canvas.rect(ix, y_proj, iw, 44.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(ix + 10.0, y_proj + 14.0, pick_text(T("2. 前端特征经 Adapter 投影至 Thinker 隐维 d_{model}", "2. Frontend Adapter -> Thinker Hidden d_{model}"), lang), size=9.8, fill=role_style("encode")["text"], weight=700)
    canvas.text(ix + 10.0, y_proj + 31.0, "h_{aud} ∈ R^{N_a x d_model}   (Pre-RMSNorm norm-calibrated)", size=9.5, fill=PALETTE["ink_2"], mono=True)

    # Down arrow into masked_scatter
    mid_rx = ix + iw / 2.0
    canvas.line(mid_rx, y_proj + 45.0, mid_rx, y_proj + 64.0, stroke=role_style("backbone")["stroke"], stroke_width=1.6, arrow_end="arch-backbone")
    canvas.text(mid_rx + 8.0, y_proj + 54.0, "embeds.masked_scatter(mask, h_{aud})", size=9.5, fill=role_style("backbone")["text"], weight=700, mono=True)

    # Row 3: Unified Embedding Matrix into Thinker
    y_uni = y_proj + 66.0
    canvas.rect(ix, y_uni, iw, 54.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.25, rx=5.0)
    canvas.text(ix + 10.0, y_uni + 14.0, pick_text(T("3. 原地替换后的统一隐状态矩阵 -> Thinker Transformer", "3. Spliced Unified Embeddings -> Thinker Transformer"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)
    u_cells = [("E_txt", "input"), ("E_txt", "input"), ("h_a0", "encode"), ("h_a1", "encode"), ("h_a2", "encode"), ("E_txt", "input")]
    for ti, (ulbl, urole) in enumerate(u_cells):
        tx = ix + 8.0 + ti * ((iw - 16.0 - 25.0) / 6.0 + 5.0)
        uw = (iw - 16.0 - 25.0) / 6.0
        st = role_style(urole)
        canvas.rect(tx, y_uni + 26.0, uw, 21.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.0, rx=3.5)
        canvas.text(tx + uw / 2.0, y_uni + 36.5, ulbl, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)

    g_note = wrap_text_lang(
        T("<|audio_pad|> 嵌入零梯度，连续音频原地覆盖，定界符正常回传。", "Zero grad on <|audio_pad|>; in-place audio write; delimiters train normally."),
        iw,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(ix, y_uni + 61.0, g_note, size=10.2, line_height=1.3, fill=PALETTE["ink_2"])

    # Bottom Section: 4-Stage Streaming KV Cache Continuation (Prefill -> Chunk Append -> Decode -> Barge-in Rollback)
    sec2_y = y + top_h + 14.0
    sec2_h = 186.0
    canvas.rect(pad_x, sec2_y, V3_WIDTH - 2 * pad_x, sec2_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.15, rx=8.0)
    canvas.text(
        pad_x + 14.0,
        sec2_y + 16.0,
        pick_text(T("C. 四阶段流式 KV Cache 接续与打断回滚状态机（避免重复预填充）", "C. Four-Stage Streaming KV Cache Continuation & Barge-in Rollback"), lang),
        size=11.0,
        fill=PALETTE["ink"],
        weight=700,
    )

    kv_stages = [
        (
            "input",
            T("阶段 1 · Prefill 钉住", "1. Prefill Pin"),
            "Sys + Hist",
            [("SYS", "input"), ("HIST", "input")],
            T("一次性编码系统提示与历史轮次 KV，常驻显存钉住不重复计算。", "Encodes system prompt & turn history once; pinned in KV without recompute."),
        ),
        (
            "encode",
            T("阶段 2 · Chunk Append", "2. Chunk Append"),
            "80-160 ms",
            [("SYS", "input"), ("A0", "encode"), ("A1", "encode")],
            T("用户说话时按块增量追加音频 KV，复用历史缓存维持 O(L) 增量开销。", "Appends incoming audio chunks incrementally into KV at O(L) step cost."),
        ),
        (
            "output",
            T("阶段 3 · Decode 生成", "3. Decode"),
            "AR + Stamp",
            [("SYS", "input"), ("A*", "encode"), ("D0", "output"), ("D1", "output")],
            T("自回归产出文本/潜向量并记录每块播报时间戳，供打断定位。", "Autoregressively appends reply KV blocks tagged with playback timestamps."),
        ),
        (
            "accent_red",
            T("阶段 4 · Barge-in 回滚", "4. Barge-in Rollback"),
            "Truncate KV",
            [("SYS", "input"), ("A*", "encode"), ("D0", "output"), ("X", "accent_red")],
            T("检测到插话：截断未播完的 D1..Dn KV 至实际播报点，立即续接新块。", "On barge-in: truncates unplayed D1..Dn KV to heard offset & appends new audio."),
        ),
    ]
    kg = 22.0
    kw = (V3_WIDTH - 2 * pad_x - 24.0 - 3 * kg) / 4.0
    ky = sec2_y + 30.0
    kh = 144.0
    for idx, (role, k_title, bdg, blocks, desc_t) in enumerate(kv_stages):
        kx = pad_x + 12.0 + idx * (kw + kg)
        kix, kiy, kiw, _ = _draw_panel_card(
            canvas,
            kx,
            ky,
            kw,
            kh,
            pick_text(k_title, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=25.0,
        )
        # Draw mini KV block strip
        nb = len(blocks)
        bw_c = (kiw - (nb - 1) * 4.0) / 4.0
        for bi, (blbl, brole) in enumerate(blocks):
            bx = kix + bi * (bw_c + 4.0)
            st = role_style(brole)
            dash_b = "3,2" if blbl == "X" else ""
            canvas.rect(bx, kiy + 2.0, bw_c, 22.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.1, dash=dash_b, rx=3.5)
            canvas.text(bx + bw_c / 2.0, kiy + 13.0, blbl, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        klines = wrap_text_lang(desc_t, kiw, lang, font_size=10.2)
        canvas.multiline_text(kix, kiy + 32.0, klines, size=10.2, line_height=1.34, fill=PALETTE["ink_2"])
        if idx < 3:
            ax1 = kx + kw + 2.0
            ax2 = kx + kw + kg - 2.0
            ay_m = ky + kh / 2.0
            is_int = (idx == 2)
            canvas.line(
                ax1,
                ay_m,
                ax2,
                ay_m,
                stroke=ACCENT_RED if is_int else PALETTE["ink_2"],
                stroke_width=1.8,
                dash="4,2.5" if is_int else "",
                arrow_end="arch-interrupt" if is_int else "arch-data",
            )

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 05: 1D RoPE Clocks -> 3D Interleaved TMRoPE (Blocked 6.40s Wrap vs 108.19h / 112.52h) (Ch12)
# ---------------------------------------------------------------------------

def build_v3_v2_05_tmrope_3d_interleaved(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "从 1D RoPE 时钟阶梯到 3D 交错 TMRoPE（分块 6.40 s 卷绕上限 vs 108.19 h / 112.52 h）",
            "From 1D RoPE Clocks to 3D Interleaved TMRoPE (Blocked 6.40 s Wrap vs 108.19 h / 112.52 h)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：对比分块 MRoPE [16,24,24] 的 6.40 s 提前卷绕与交错 TMRoPE [24,20,20] 的 T/H/W 通道分配（θ_base=10^6）",
            "Guide: Contrasting blocked MRoPE [16,24,24] (6.40 s early wrap) vs interleaved [24,20,20] T/H/W channels at theta_base=10^6",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "关键机制：分块 [16,24,24] 将时间 T 锁死在前 16 对高频通道（j_{max}=15 @ 25 Hz 仅 6.40 s 即卷绕）；交错 [24,20,20] 将最慢通道 j=60..63 配给时间 T，把跨模态音画无碰撞上限拉长至 108.19 h (13/s) / 112.52 h (12.5 Hz)。",
            "Key mechanism: Blocked [16,24,24] traps Time T in j=0..15 (wraps at 6.40 s @ 25 Hz); interleaved [24,20,20] gives slowest pairs j=60..63 to T, extending AV sync to 108.19 h (13/s) / 112.52 h (12.5 Hz).",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 382.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    top_h = 266.0

    # Top-Left: 1D RoPE Multi-Frequency Clock Ladder
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        top_h,
        pick_text(T("A. 1D RoPE 多频时钟阶梯", "A. 1D RoPE Clock Ladder"), lang),
        role="encode",
        badge="θ_{base}=10^{6}",
        lang=lang,
    )
    # Draw 3 clock dials: High Freq (fast hand), Mid Freq, Low Freq (slow hand)
    dials = [
        (T("高频对 i=0", "High i=0"), T("快转·细分辨", "Fast·Fine"), 35.0, role_style("accent_red")["stroke"]),
        (T("中频对 i=d/4", "Mid i=d/4"), T("中速·句段", "Mid·Phrase"), 125.0, role_style("encode")["stroke"]),
        (T("低频对 i=d/2-1", "Low i=d/2-1"), T("慢转·长程", "Slow·Long"), 215.0, role_style("backbone")["stroke"]),
    ]
    dial_cy = iy + 52.0
    dial_r = 30.0
    step_dx = iw / 3.0
    for idx, (lbl_t, sub_t, deg, col) in enumerate(dials):
        cx = ix + step_dx * (idx + 0.5)
        canvas.circle(cx, dial_cy, dial_r, fill=PALETTE["panel"], stroke=col, stroke_width=1.6)
        # Tick marks at 12, 3, 6, 9
        for ang_t in (0, 90, 180, 270):
            rad_t = math.radians(ang_t)
            canvas.line(
                cx + (dial_r - 5.0) * math.cos(rad_t),
                dial_cy + (dial_r - 5.0) * math.sin(rad_t),
                cx + (dial_r - 1.5) * math.cos(rad_t),
                dial_cy + (dial_r - 1.5) * math.sin(rad_t),
                stroke=PALETTE["muted"],
                stroke_width=1.0,
            )
        # Clock hand
        rad = math.radians(deg - 90.0)
        canvas.line(cx, dial_cy, cx + (dial_r - 8.0) * math.cos(rad), dial_cy + (dial_r - 8.0) * math.sin(rad), stroke=col, stroke_width=2.2)
        canvas.circle(cx, dial_cy, 3.0, fill=col)
        canvas.text(cx, dial_cy + dial_r + 14.0, pick_text(lbl_t, lang), size=9.8, fill=col, weight=700, anchor="middle")
        canvas.text(cx, dial_cy + dial_r + 29.0, pick_text(sub_t, lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    # Formula box + concise note
    f_y = dial_cy + dial_r + 44.0
    canvas.rect(ix, f_y, iw, 28.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["border_soft"], stroke_width=1.0, rx=4.5)
    canvas.text(ix + iw / 2.0, f_y + 14.0, "ω_{i} = θ_{base}^{-2i/d} ,   T_{i} = 2π / ω_{i}", size=10.2, fill=role_style("encode")["text"], weight=700, anchor="middle", mono=True)
    d_c1 = wrap_text_lang(
        T("内积仅依赖相对位移 (m - n)；高频抓毫秒音素，低频保长程不卷绕。", "Dot product depends only on (m - n); high freqs track phonemes while low freqs prevent wrap-around."),
        iw,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(ix, f_y + 36.0, d_c1, size=10.2, line_height=1.32, fill=PALETTE["ink_2"])

    # Top-Right: Blocked MRoPE (Mismatch) vs 3D Interleaved TMRoPE (Balanced)
    rx = pad_x + left_w + gap_lr
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        rx,
        y,
        right_w,
        top_h,
        pick_text(T("B. 传统分块 MRoPE 频带失配 vs 修正 3D 交错 TMRoPE", "B. Blocked MRoPE Mismatch vs 3D Interleaved TMRoPE"), lang),
        role="backbone",
        badge="T / H / W",
        lang=lang,
    )

    # Frequency axis arrow at top
    fx0, fx1 = ix + 6.0, ix + iw - 6.0
    canvas.text(fx0, iy + 8.0, pick_text(T("高频通道 (短周期 / 细粒度)", "High Freq (Short Period)"), lang), size=9.5, fill=ACCENT_RED, weight=700)
    canvas.text(fx1, iy + 8.0, pick_text(T("低频通道 (长周期 / 长程)", "Low Freq (Long Period)"), lang), size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="end")
    canvas.line(fx0 + 160.0, iy + 8.0, fx1 - 160.0, iy + 8.0, stroke=PALETTE["line_strong"], stroke_width=1.1, arrow_end="arch-data")

    # Strip 1: Traditional Blocked MRoPE [16, 24, 24] -> [T]*4 + [H]*7 + [W]*7
    b1_y = iy + 26.0
    canvas.text(ix, b1_y + 6.0, pick_text(T("分块 MRoPE [16,24,24]（时间 T 锁死在 j=0..15 高频段，6.40 s 即提前卷绕！）", "Blocked MRoPE [16,24,24] (Time T trapped in j=0..15 -> wraps at 6.40 s!)"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    n_slots = 18
    sw_s = (iw - (n_slots - 1) * 3.0) / n_slots
    axis_colors = {
        "T": (role_style("accent_red")["fill"], ACCENT_RED),
        "H": (role_style("encode")["fill"], role_style("encode")["stroke"]),
        "W": (role_style("decode")["fill"], role_style("decode")["stroke"]),
    }
    blocked_seq = ["T"] * 4 + ["H"] * 7 + ["W"] * 7
    for si, ax_c in enumerate(blocked_seq):
        sx = ix + si * (sw_s + 3.0)
        fc, sc = axis_colors[ax_c]
        canvas.rect(sx, b1_y + 18.0, sw_s, 28.0, fill=fc, stroke=sc, stroke_width=1.1, rx=3.5)
        canvas.text(sx + sw_s / 2.0, b1_y + 32.0, ax_c, size=10.0, fill=sc, weight=700, anchor="middle", mono=True)
    canvas.text(ix + iw * 0.14, b1_y + 56.0, pick_text(T("T 止步 j=15 -> 6.40 s 卷绕", "T stops at j=15 -> 6.40 s wrap"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(ix + iw * 0.68, b1_y + 56.0, pick_text(T("H/W 占满低频长程预算", "H/W waste low-freq budget"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    # Strip 2: Revised 3D Interleaved TMRoPE [24, 20, 20] -> [T,H,W]*5 + [T]*3
    b2_y = b1_y + 78.0
    canvas.text(ix, b2_y + 6.0, pick_text(T("修正交错 TMRoPE [24,20,20]（T/H/W 轮发 + 最慢尾段 j=60..63 全配给 T）", "Interleaved TMRoPE [24,20,20] (T/H/W cycles + slowest tail j=60..63 to T)"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)
    inter_seq = ["T", "H", "W"] * 5 + ["T"] * 3
    for si, ax_c in enumerate(inter_seq):
        sx = ix + si * (sw_s + 3.0)
        fc, sc = axis_colors[ax_c]
        canvas.rect(sx, b2_y + 18.0, sw_s, 28.0, fill=fc, stroke=sc, stroke_width=1.1, rx=3.5)
        canvas.text(sx + sw_s / 2.0, b2_y + 32.0, ax_c, size=10.0, fill=sc, weight=700, anchor="middle", mono=True)
    canvas.text(ix + iw / 2.0, b2_y + 58.0, pick_text(T("对应式 12-10：最右侧最低频通道落给时间 T，音画共享物理时钟且长程不卷绕", "Matches Eq. 12-10: slowest right-end channels go to Time T; audio & video share physical clock"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")

    b_note = wrap_text_lang(
        T("核心修正：Qwen3/3.5-Omni 改用交错发牌 [24,20,20]，让时间 T 拿到最慢旋转对 j=60..63，跨模态音画对齐拉长逾 6 万倍。", "Fix: Qwen3/3.5-Omni interleaves [24,20,20] so Time T owns slowest pairs j=60..63, extending AV sync by >60,000x."),
        iw,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(ix, b2_y + 72.0, b_note, size=10.2, line_height=1.32, fill=PALETTE["ink_2"])

    # Bottom Section: Quantitative Log-Time Scale (j=0 0.25s -> Blocked 6.40s Cap -> Interleaved 108.19h / 112.52h)
    sec2_y = y + top_h + 14.0
    sec2_h = 158.0
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        V3_WIDTH - 2 * pad_x,
        sec2_h,
        pick_text(T("C. θ_{base} = 10^{6} 物理时钟标尺：分块 [16,24,24] 6.40 s 卷绕上限 vs 交错 [24,20,20] 108.19 h / 112.52 h", "C. Physical Scale at θ_{base} = 10^{6}: Blocked 6.40 s Wrap Cap vs Interleaved 108.19 h / 112.52 h"), lang),
        role="output",
        badge="Log Scale",
        lang=lang,
    )
    # Horizontal log scale axis
    bar_x0, bar_x1 = ix + 24.0, ix + iw - 24.0
    bar_y = iy + 64.0
    canvas.line(bar_x0, bar_y, bar_x1, bar_y, stroke=PALETTE["ink_2"], stroke_width=2.0, arrow_end="arch-data")

    # Key log-scale landmarks
    x_j0 = bar_x0
    x_blk_fail = bar_x0 + (bar_x1 - bar_x0) * 0.30
    x_108 = bar_x0 + (bar_x1 - bar_x0) * 0.72
    x_112 = bar_x0 + (bar_x1 - bar_x0) * 0.92

    # Finest high-freq tick j=0 (0.25 s) -> Blocked wrap cap 6.40 s band
    canvas.rect(x_j0, bar_y - 9.0, x_blk_fail - x_j0, 18.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.1, rx=4.0)
    canvas.circle(x_j0, bar_y, 4.0, fill=role_style("encode")["stroke"])
    canvas.text(x_j0, bar_y - 24.0, "j=0 (0.25 s)", size=9.6, fill=role_style("encode")["text"], weight=700, anchor="start", mono=True)
    canvas.text(x_j0, bar_y + 24.0, pick_text(T("最快高频刻度 @ 25 Hz", "Finest tick @ 25 Hz"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="start")
    canvas.text((x_j0 + x_blk_fail) / 2.0, bar_y, "0.25 s -> 6.40 s", size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle", mono=True)

    # Blocked MRoPE [16,24,24] early wrap cap precisely pinned at 6.40 s (j_max=15 @ 25 Hz)
    canvas.line(x_blk_fail, bar_y - 18.0, x_blk_fail, bar_y + 18.0, stroke=ACCENT_RED, stroke_width=1.8, dash="3,2")
    canvas.circle(x_blk_fail, bar_y, 4.2, fill=ACCENT_RED)
    canvas.text(x_blk_fail, bar_y - 30.0, pick_text(T("分块 [16,24,24] 提前卷绕上限：6.40 s", "Blocked [16,24,24] Wrap Cap: 6.40 s"), lang), size=9.6, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(x_blk_fail, bar_y + 24.0, pick_text(T("j_{max}=15 @ 25 Hz（秒级卷绕！）", "j_{max}=15 @ 25 Hz (sec-scale wrap!)"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Interleaved [24,20,20] long-range collision-free band (j_max=63: 108.19 h / 112.52 h)
    canvas.rect(x_blk_fail + 10.0, bar_y - 8.0, x_112 - x_blk_fail - 10.0, 16.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.1, rx=4.0)
    canvas.circle(x_108, bar_y, 4.5, fill=ACCENT_GREEN)
    canvas.circle(x_112, bar_y, 4.5, fill=role_style("backbone")["stroke"])
    canvas.text(x_108, bar_y - 28.0, "108.19 h (13/s)", size=9.8, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(x_112, bar_y - 28.0, "112.52 h (12.5 Hz)", size=9.8, fill=role_style("backbone")["text"], weight=700, anchor="middle", mono=True)
    canvas.text((x_blk_fail + 10.0 + x_112) / 2.0 + 36.0, bar_y + 24.0, pick_text(T("交错 [24,20,20] j_{max}=63：108.19 h (13/s) / 112.52 h (12.5 Hz)", "Interleaved [24,20,20] j_{max}=63: 108.19 h (13/s) / 112.52 h (12.5 Hz)"), lang), size=9.6, fill=ACCENT_GREEN, weight=700, anchor="middle")

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 06: Multimodal Sparse MoE Dual Pathologies + Gated DeltaNet 3:1 vs Softmax KV (Ch12)
# ---------------------------------------------------------------------------

def build_v3_v2_06_moe_deltanet_memory(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "多模态稀疏 MoE 双病灶治理与 Gated DeltaNet 3:1 混合显存架构",
            "Multimodal Sparse MoE Dual Pathologies & Gated DeltaNet 3:1 Hybrid Memory",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧化解多模态 MoE 负载坍塌与梯度撕裂，右侧拆解 Gated DeltaNet 三步白板擦写与 1 小时视听流显存优势",
            "Guide: Resolving MoE collapse & gradient tearing (left) and Gated DeltaNet 3-step whiteboard vs 1-hour A/V GQA KV (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "扩展定律结论：稀疏 MoE 以低激活参数保住文本智力，3:1 混合架构将 1 小时视听流（12.5 Hz + 2 fps）显存从 30.87 GiB 压至 7.81 GiB（含 96 MiB 8 快照）。",
            "Scaling takeaway: Sparse MoE preserves text IQ at low active FLOPs, while 3:1 hybrid cuts 1-hour A/V KV from 30.87 GiB to 7.81 GiB (incl. 96 MiB 8 snapshots).",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 474.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 446.0

    # LEFT PANEL: Multimodal Sparse MoE Pathologies -> Solutions
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 多模态稀疏 MoE 双病灶与治理解法", "A. Multimodal Sparse MoE Pathologies & Fixes"), lang),
        role="backbone",
        badge="MoE Routing",
        lang=lang,
    )
    # Top sub-box: Dual Pathologies (Red)
    p_y, p_h = iy + 2.0, 174.0
    canvas.rect(ix, p_y, iw, p_h, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.2, rx=6.0)
    canvas.text(ix + 10.0, p_y + 15.0, pick_text(T("双病灶：直接把音频 Token 灌进文本 MoE 的崩坏机理", "Dual Pathologies When Feeding Audio into Text MoE"), lang), size=10.0, fill=ACCENT_RED, weight=700)

    half_p = (iw - 24.0) / 2.0
    # Pathology 1: Modality Load Collapse
    c1x, c1y, c1h = ix + 8.0, p_y + 28.0, 136.0
    canvas.rect(c1x, c1y, half_p, c1h, fill=PALETTE["surface"], stroke=role_style("accent_red")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(c1x + 8.0, c1y + 14.0, pick_text(T("1. 模态负载坍塌", "1. Load Collapse"), lang), size=10.0, fill=ACCENT_RED, weight=700)
    # Mini skewed expert bar chart
    ex_vals = [0.95, 0.88, 0.14, 0.08, 0.10, 0.06]
    ex_w = (half_p - 26.0) / 6.0
    ex_base = c1y + 70.0
    for ei, ev in enumerate(ex_vals):
        eh = 40.0 * ev
        col_e = ACCENT_RED if ev > 0.7 else PALETTE["line_strong"]
        canvas.rect(c1x + 8.0 + ei * (ex_w + 2.0), ex_base - eh, ex_w, eh, fill=col_e, stroke="none", rx=2.0)
    canvas.line(c1x + 6.0, ex_base, c1x + half_p - 6.0, ex_base, stroke=PALETTE["ink_3"], stroke_width=0.9)
    p1_txt = wrap_text_lang(T("音频扎堆涌入 1-2 个热点专家，容量溢出丢 Token，其余专家饥饿。", "Audio floods 1-2 hot experts, dropping tokens while others starve."), half_p - 14.0, lang, font_size=9.5)
    canvas.multiline_text(c1x + 7.0, ex_base + 8.0, p1_txt, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Pathology 2: Gradient Tearing
    c2x = c1x + half_p + 8.0
    canvas.rect(c2x, c1y, half_p, c1h, fill=PALETTE["surface"], stroke=role_style("accent_red")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(c2x + 8.0, c1y + 14.0, pick_text(T("2. 跨模态梯度撕裂", "2. Gradient Tearing"), lang), size=10.0, fill=ACCENT_RED, weight=700)
    # Opposing gradient arrows visual
    gy_m = c1y + 48.0
    gcx = c2x + half_p / 2.0
    canvas.circle(gcx, gy_m, 7.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.2)
    canvas.line(gcx - 8.0, gy_m, c2x + 16.0, gy_m - 12.0, stroke=role_style("encode")["stroke"], stroke_width=2.0, arrow_end="arch-encode")
    canvas.line(gcx + 8.0, gy_m, c2x + half_p - 16.0, gy_m + 12.0, stroke=ACCENT_RED, stroke_width=2.0, arrow_end="arch-interrupt")
    canvas.text(c2x + 12.0, gy_m - 19.0, "∇L_{text}", size=9.5, fill=role_style("encode")["text"], weight=700, mono=True)
    canvas.text(c2x + half_p - 10.0, gy_m + 20.0, "∇L_{audio}", size=9.5, fill=ACCENT_RED, weight=700, anchor="end", mono=True)
    p2_txt = wrap_text_lang(T("连续声学幅值梯度压过文本梯度，共享路由器参数震荡，引发语音税。", "High-norm audio gradients fight text gradients, destabilizing shared routers."), half_p - 14.0, lang, font_size=9.5)
    canvas.multiline_text(c2x + 7.0, ex_base + 8.0, p2_txt, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Downward transition arrow
    mid_lx = ix + iw / 2.0
    canvas.line(mid_lx, p_y + p_h + 2.0, mid_lx, p_y + p_h + 24.0, stroke=ACCENT_GREEN, stroke_width=2.0, arrow_end="arch-control")
    canvas.text(mid_lx + 10.0, p_y + p_h + 13.0, pick_text(T("工程治理方案", "Engineering Fixes"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)

    # Bottom sub-box: Two Clean Solutions (Green/Teal)
    s_y = p_y + p_h + 26.0
    s_h = 196.0
    canvas.rect(ix, s_y, iw, s_h, fill=role_style("output")["tint"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=6.0)
    canvas.text(ix + 10.0, s_y + 15.0, pick_text(T("解法：Aux-Loss-Free 动态偏置 + 分模态路由与共享专家", "Fixes: Aux-Loss-Free Bias + Modality-Aware & Shared Experts"), lang), size=10.0, fill=ACCENT_GREEN, weight=700)

    # Solution 1 box
    sb1_y, sb1_h = s_y + 28.0, 74.0
    canvas.rect(ix + 8.0, sb1_y, iw - 16.0, sb1_h, fill=PALETTE["surface"], stroke=role_style("output")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(ix + 16.0, sb1_y + 15.0, pick_text(T("解法 1 · Aux-Loss-Free 偏置平衡 (g'_{i,e} = s_{i,e} + b_{e})", "Fix 1 · Aux-Loss-Free Dynamic Bias (g'_{i,e} = s_{i,e} + b_{e})"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)
    s1_lines = wrap_text_lang(
        T("去掉干扰主损失的均衡惩罚项，仅对过载专家下调偏置 b_{e}、欠载专家上调 b_{e}；负载拉平且零额外梯度冲突。", "Replaces interfering aux loss with per-expert bias b_{e} updates: lowers overloaded experts without polluting task gradients."),
        iw - 32.0,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix + 16.0, sb1_y + 28.0, s1_lines, size=10.0, line_height=1.32, fill=PALETTE["ink_2"])

    # Solution 2 box
    sb2_y, sb2_h = sb1_y + sb1_h + 10.0, 74.0
    canvas.rect(ix + 8.0, sb2_y, iw - 16.0, sb2_h, fill=PALETTE["surface"], stroke=role_style("backbone")["border_soft"], stroke_width=1.0, rx=5.0)
    canvas.text(ix + 16.0, sb2_y + 15.0, pick_text(T("解法 2 · 分模态路由门控 + 常驻共享专家 (Shared Expert)", "Fix 2 · Modality-Aware Routing + Shared Expert"), lang), size=9.8, fill=role_style("backbone")["text"], weight=700)
    s2_lines = wrap_text_lang(
        T("按模态标识区分门控权重，保留常驻共享专家沉淀跨模态公共语义，隔离声学/文本专属梯度，压低“语音税”。", "Modality-aware gates isolate modality gradients while a shared expert holds common reasoning, minimizing the speech tax."),
        iw - 32.0,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix + 16.0, sb2_y + 28.0, s2_lines, size=10.0, line_height=1.32, fill=PALETTE["ink_2"])

    # RIGHT PANEL: Gated DeltaNet 3-Step Whiteboard + 3:1 Hybrid Memory Curve
    rx = pad_x + left_w + gap_lr
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        rx,
        y,
        right_w,
        main_h,
        pick_text(T("B. Gated DeltaNet 白板擦写与 3:1 混合常驻显存", "B. Gated DeltaNet Whiteboard & 3:1 Hybrid Memory"), lang),
        role="encode",
        badge="O(1) State",
        lang=lang,
    )

    # Top sub-box: 3-Step Whiteboard Erase-Query-Write Flow
    wb_y, wb_h = iy + 2.0, 152.0
    canvas.rect(ix, wb_y, iw, wb_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=6.0)
    canvas.text(ix + 10.0, wb_y + 14.0, pick_text(T("Gated DeltaNet 三步白板擦写（固定状态矩阵 S_{t} ∈ R^{d_v x d_k}）", "Gated DeltaNet 3-Step Whiteboard (Fixed State S_{t} ∈ R^{d_v x d_k})"), lang), size=9.8, fill=role_style("encode")["text"], weight=700)

    steps_dn = [
        ("decode", T("1. α_{t} 遗忘擦除", "1. α_{t} Decay"), "S <- α_{t} S_{t-1}", T("按门控 α_{t} 整体淡化陈旧历史", "Fades stale entries via α_{t}")),
        ("backbone", T("2. 误差查询", "2. Error Query"), "δ_{t} = v_{t} - S k_{t}", T("用键 k_{t} 读旧值算预测残差", "Reads old memory; gets error")),
        ("output", T("3. β_{t} 精准写回", "3. β_{t} Write"), "S_{t} += β_{t} δ_{t} k_{t}^{T}", T("仅把新误差增量覆写进白板", "Writes only residual update")),
    ]
    sg = 14.0
    sw_d = (iw - 20.0 - 2 * sg) / 3.0
    sy_d = wb_y + 26.0
    sh_d = 88.0
    for idx, (srole, stitle, sform, sdesc) in enumerate(steps_dn):
        sx = ix + 10.0 + idx * (sw_d + sg)
        st = role_style(srole)
        canvas.rect(sx, sy_d, sw_d, sh_d, fill=st["fill"], stroke=st["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(sx + sw_d / 2.0, sy_d + 14.0, pick_text(stitle, lang), size=9.8, fill=st["text"], weight=700, anchor="middle")
        canvas.rect(sx + 6.0, sy_d + 25.0, sw_d - 12.0, 22.0, fill=PALETTE["surface"], stroke=st["border_soft"], stroke_width=0.8, rx=3.5)
        canvas.text(sx + sw_d / 2.0, sy_d + 36.0, sform, size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
        slines = wrap_text_lang(sdesc, sw_d - 12.0, lang, font_size=9.5)
        canvas.multiline_text(sx + sw_d / 2.0, sy_d + 54.0, slines, size=9.5, line_height=1.24, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 2:
            canvas.line(sx + sw_d + 1.5, sy_d + sh_d / 2.0, sx + sw_d + sg - 1.5, sy_d + sh_d / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    canvas.text(
        ix + iw / 2.0,
        wb_y + wb_h - 15.0,
        pick_text(T("全状态更新：S_{t} = α_{t} S_{t-1}(I - β_{t} k_{t} k_{t}^{T}) + β_{t} v_{t} k_{t}^{T}（显存恒定）", "Full rule: S_{t} = α_{t} S_{t-1}(I - β_{t} k_{t} k_{t}^{T}) + β_{t} v_{t} k_{t}^{T} (O(1) RAM)"), lang),
        size=9.6,
        fill=role_style("encode")["text"],
        weight=700,
        anchor="middle",
    )

    # Bottom sub-box: 1-Hour A/V Streaming Memory Curve (Full GQA 30.87 GiB vs 3:1 Hybrid 7.81 GiB)
    pl_y = wb_y + wb_h + 12.0
    pl_h = 232.0
    canvas.rect(ix, pl_y, iw, pl_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=6.0)
    canvas.text(
        ix + 10.0,
        pl_y + 15.0,
        pick_text(
            T("1 小时视听流（12.5 Hz 音频 + 2 fps 视频）显存曲线", "1-Hour A/V Stream (12.5 Hz Audio + 2 fps Video) Memory"),
            lang,
        ),
        size=9.8,
        fill=PALETTE["ink"],
        weight=700,
    )

    # Plot coordinates (0..32 GiB scale aligned with Ch12 SSOT: 30.87 GiB vs 7.81 GiB)
    px0, px1 = ix + 52.0, ix + iw - 18.0
    py_top, py_bot = pl_y + 34.0, pl_y + pl_h - 54.0
    pw_p = px1 - px0
    ph_p = py_bot - py_top

    # Grid lines
    for frac, ylbl in ((0.25, "8G"), (0.50, "16G"), (0.75, "24G"), (1.0, "32G")):
        gy = py_bot - frac * ph_p
        canvas.line(px0, gy, px1, gy, stroke=PALETTE["grid"], stroke_width=0.9)
        canvas.text(px0 - 6.0, gy, ylbl, size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    canvas.line(px0, py_bot, px1, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.1)
    canvas.line(px0, py_top, px0, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.1)

    # OOM red dashed threshold at 24 GiB
    y_oom = py_bot - (24.0 / 32.0) * ph_p
    canvas.line(px0, y_oom, px1, y_oom, stroke=ACCENT_RED, stroke_width=1.1, dash="5,3")
    canvas.text(px0 + 6.0, y_oom - 8.0, pick_text(T("单卡 24 GiB 显存红线", "24 GiB Single-GPU OOM Line"), lang), size=9.5, fill=ACCENT_RED, weight=700)

    # Full GQA linear growth: 0 GiB at 0m -> 30.87 GiB at 60m
    pts_sm = [(px0 + u * pw_p, py_bot - ((30.87 * u) / 32.0) * ph_p) for u in (0.0, 0.25, 0.5, 0.75, 1.0)]
    svg_polyline(canvas, pts_sm, stroke=ACCENT_RED, stroke_width=2.3)
    canvas.circle(pts_sm[-1][0], pts_sm[-1][1], 3.5, fill=ACCENT_RED)
    canvas.text(px1 - 6.0, pts_sm[-1][1] + 13.0, pick_text(T("全 GQA: 30.87 GiB", "Full GQA: 30.87 GiB"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="end")

    # 3:1 Hybrid (incl. 8 snapshots): 96 MiB (0.094 GiB) baseline at 0m -> 7.81 GiB at 60m
    pts_hy = [(px0 + u * pw_p, py_bot - ((0.094 + (7.81 - 0.094) * u) / 32.0) * ph_p) for u in (0.0, 0.25, 0.5, 0.75, 1.0)]
    svg_polyline(canvas, pts_hy, stroke=ACCENT_GREEN, stroke_width=2.4)
    canvas.circle(pts_hy[0][0], pts_hy[0][1], 3.0, fill=ACCENT_GREEN)
    canvas.circle(pts_hy[-1][0], pts_hy[-1][1], 3.5, fill=ACCENT_GREEN)
    canvas.text(px0 + 6.0, py_bot - 10.0, pick_text(T("0m: 96 MiB 快照基线", "0m: 96 MiB snap base"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start")
    canvas.text(px1 - 6.0, pts_hy[-1][1] - 11.0, pick_text(T("3:1 混合 (含8快照): 7.81 GiB", "3:1 Hybrid (8 snaps): 7.81 GiB"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end")

    # X-axis ticks
    for frac, xlbl in ((0.0, "0m"), (0.25, "15m"), (0.50, "30m"), (0.75, "45m"), (1.0, "60m")):
        tx = px0 + frac * pw_p
        canvas.text(tx, py_bot + 12.0, xlbl, size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    hy_note = wrap_text_lang(
        T("Ch12 SSOT（32L 视听流 12.5 Hz + 2 fps）：全 GQA 30.87 GiB vs 3:1 混合含 8 快照 7.81 GiB（省 ~74.7%）。", "Ch12 SSOT (32L A/V 12.5 Hz + 2 fps): Full GQA 30.87 GiB vs 3:1 hybrid + 8 snaps 7.81 GiB (-74.7%)."),
        iw - 16.0,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix + 8.0, py_bot + 24.0, hy_note, size=10.0, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 07: Qwen-Omni Four-Generation Thinker-Talker Evolution (Ch13)
# ---------------------------------------------------------------------------

def build_v3_v2_07_qwen_omni_evolution(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Qwen-Omni 四代 Thinker-Talker 架构演进纵览（Qwen2.5 → 3 → 3.5 → 3.8-Flash）",
            "Qwen-Omni Four-Generation Thinker-Talker Evolution (Qwen2.5 -> 3 -> 3.5 -> 3.8-Flash)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：纵向拆解音频前端压缩（25 -> 12.5 -> 6.25 Hz + Spatial）、Thinker 大脑与 Talker/声码器四代升级脉络",
            "Guide: Tracing 4 generations across audio encoders (25 -> 12.5 -> 6.25 Hz + Spatial), Thinker backbones, and Talker/vocoders",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "演进主线：音频前端帧率压缩 4x（25 -> 6.25 Hz）释放长上下文，Talker 由单流 DiT 演进至 ARIA 与 48 kHz Code2Wav，迈向空间全双工。",
            "Trajectory: 4x audio rate compression (25 -> 6.25 Hz) unlocks long context, while Talker evolves from DiT to ARIA and 48 kHz Code2Wav with spatial hearing.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # 4 Generation Columns + Left Row-Header Track? Even cleaner: 4 structured cards with aligned 4 internal tiers!
    cg = 16.0
    cw = (V3_WIDTH - 2 * pad_x - 3 * cg) / 4.0
    ch = 398.0

    gens = [
        {
            "role": "input",
            "title": T("Gen 1 · Qwen2.5-Omni", "Gen 1 · Qwen2.5-Omni"),
            "badge": "25 Hz",
            "fe_t": T("音频前端：流式 Whisper", "Frontend: Chunk Whisper"),
            "fe_d": T("分块流式 Whisper 编码器，25 Hz 输出；首创 TMRoPE 音视频绝对时钟同步。", "Blockwise Whisper encoder at 25 Hz; debuts TMRoPE AV clock sync."),
            "th_t": T("Thinker：稠密 7B 解耦", "Thinker: Dense 7B"),
            "th_d": T("确立 Thinker-Talker 双脑解耦范式，大脑专职多模态理解与文本生成。", "Establishes Thinker-Talker split; dense brain focuses on multimodal reasoning."),
            "tk_t": T("Talker：单流 + DiT", "Talker: Single + DiT"),
            "tk_d": T("单轨离散码自回归 + 滑动窗 DiT Token2Wav 流式合成，验证端到端发声。", "Single-track AR tokens + sliding-window DiT Token2Wav streaming vocoder."),
            "kpi": T("里程碑：双脑架构奠基", "Milestone: Dual-Brain Base"),
        },
        {
            "role": "encode",
            "title": T("Gen 2 · Qwen3-Omni", "Gen 2 · Qwen3-Omni"),
            "badge": "12.5 Hz",
            "fe_t": T("音频前端：AuT 8x", "Frontend: AuT 8x"),
            "fe_d": T("自研 AuT 8x 下采样至 12.5 Hz，动态窗 FlashAttn（1s/2s/4s/8s）替代 Whisper。", "Custom AuT 8x at 12.5 Hz with dynamic-window FlashAttn replacing Whisper."),
            "th_t": T("Thinker：MoE 零语音税", "Thinker: MoE Zero-Tax"),
            "th_d": T("稀疏 MoE（30B-A3B）大幅降激活算力，音视频联合训练不损纯文本能力。", "Sparse MoE (30B-A3B) preserves pure-text IQ with low active compute."),
            "tk_t": T("Talker：多码本 + Code2Wav", "Talker: Multi-CB + C2W"),
            "tk_d": T("多码本自回归 Talker + 8L 因果 Transformer + 卷积 Code2Wav；纯音 C=1 首包 234 ms。", "Multi-codebook AR + 8L causal Transformer + Conv Code2Wav; audio C=1 TTFA 234 ms."),
            "kpi": T("实测：234 ms 纯音 C=1", "Spec: 234 ms Audio C=1"),
        },
        {
            "role": "backbone",
            "title": T("Gen 3 · Qwen3.5-Omni", "Gen 3 · Qwen3.5-Omni"),
            "badge": "6.25 Hz",
            "fe_t": T("音频前端：AuT 16x", "Frontend: AuT 16x"),
            "fe_d": T("AuT 16x 下采样压至 6.25 Hz，序列长度再折半，同等显存承载双倍时长。", "AuT 16x compresses rate to 6.25 Hz, halving tokens and doubling duration."),
            "th_t": T("Thinker：3:1 GDN 混合 MoE (256K 窗)", "Thinker: 3:1 GDN Hybrid MoE (256K)"),
            "th_d": T("3:1 Gated DeltaNet 混合稀疏 MoE 与 256K 长窗，强化小时级音视频推理与记忆。", "3:1 Gated DeltaNet hybrid MoE with 256K window for hour-long AV reasoning & memory."),
            "tk_t": T("Talker：ARIA 架构", "Talker: ARIA Talker"),
            "tk_d": T("引入 ARIA 新一代流式 Talker，提升韵律自然度、情感表现与实时打断衔接。", "Introduces ARIA streaming Talker for richer prosody, affect & smooth barge-in."),
            "kpi": T("突破：6.25 Hz + ARIA", "Leap: 6.25 Hz + ARIA"),
        },
        {
            "role": "output",
            "title": T("Gen 4 · Qwen3.8-Flash", "Gen 4 · Qwen3.8-Flash"),
            "badge": "48 kHz",
            "fe_t": T("前端：AuT + Spatial AuT", "Frontend: AuT + Spatial"),
            "fe_d": T("6.25 Hz AuT 叠加 Spatial AuT 空间听觉分支，解析多声道声源方位与声场。", "6.25 Hz AuT + Spatial AuT captures multichannel source direction & room field."),
            "th_t": T("Thinker：Flash 极速", "Thinker: Flash Sparse"),
            "th_d": T("高吞吐 Flash 稀疏推理主干，兼顾低首响实时交互与多路高并发部署。", "High-throughput Flash sparse backbone tuned for low latency & high concurrency."),
            "tk_t": T("声码：48 kHz Code2Wav", "Vocoder: 48 kHz C2W"),
            "tk_d": T("全带宽 48 kHz Code2Wav 因果重建，高保真覆盖人声唇齿音、音乐与空间声效。", "Full-band 48 kHz causal Code2Wav covering speech, music & spatial audio."),
            "kpi": T("旗舰：空间听觉 + 48 kHz", "Flagship: Spatial + 48 kHz"),
        },
    ]

    for idx, g in enumerate(gens):
        gx = pad_x + idx * (cw + cg)
        gix, giy, giw, _ = _draw_panel_card(
            canvas,
            gx,
            y,
            cw,
            ch,
            pick_text(g["title"], lang),
            role=g["role"],
            badge=g["badge"],
            lang=lang,
            header_h=28.0,
        )
        # 3 aligned sub-cards inside each generation column
        tiers = [
            ("encode", g["fe_t"], g["fe_d"], 100.0),
            ("backbone", g["th_t"], g["th_d"], 100.0),
            ("decode", g["tk_t"], g["tk_d"], 104.0),
        ]
        ty = giy + 2.0
        for trole, tt, td, th in tiers:
            st = role_style(trole)
            canvas.rect(gix, ty, giw, th, fill=st["tint"], stroke=st["border_soft"], stroke_width=1.0, rx=5.0)
            canvas.text(gix + 7.0, ty + 14.0, pick_text(tt, lang), size=9.5, fill=st["text"], weight=700)
            tlines = wrap_text_lang(td, giw - 14.0, lang, font_size=9.8)
            canvas.multiline_text(gix + 7.0, ty + 27.0, tlines, size=9.8, line_height=1.30, fill=PALETTE["ink_2"])
            ty += th + 8.0

        # Bottom KPI pill inside card
        st_g = role_style(g["role"])
        canvas.rect(gix, ty + 2.0, giw, 26.0, fill=st_g["fill"], stroke=st_g["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(gix + giw / 2.0, ty + 15.0, pick_text(g["kpi"], lang), size=9.8, fill=st_g["text"], weight=700, anchor="middle")

        # Evolution arrow to next generation
        if idx < 3:
            ax1 = gx + cw + 1.5
            ax2 = gx + cw + cg - 1.5
            canvas.line(ax1, y + 14.0, ax2, y + 14.0, stroke=PALETTE["ink_2"], stroke_width=1.8, arrow_end="arch-data")
            canvas.line(ax1, y + ch / 2.0, ax2, y + ch / 2.0, stroke=PALETTE["ink_3"], stroke_width=1.4, arrow_end="arch-data")

    # Bottom Evolution Metrics Ribbon (3 compact metric tracks)
    rib_y = y + ch + 12.0
    rib_h = 56.0
    canvas.rect(pad_x, rib_y, V3_WIDTH - 2 * pad_x, rib_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.05, rx=6.0)
    m_items = [
        ("encode", T("音频帧率压缩：25 Hz -> 12.5 Hz (AuT 8x) -> 6.25 Hz (AuT 16x)", "Audio Rate: 25 Hz -> 12.5 Hz (AuT 8x) -> 6.25 Hz (AuT 16x)")),
        ("backbone", T("感知维度升级：单声道语音/声景 -> 多声道 Spatial AuT 空间听觉", "Perception: Mono Speech/Scene -> Multichannel Spatial AuT")),
        ("output", T("声学输出跃迁：DiT -> 8L Tf+Conv Code2Wav (234 ms) -> ARIA / 48 kHz", "Synthesis: DiT -> 8L Tf+Conv C2W (234 ms) -> ARIA / 48 kHz")),
    ]
    mw = (V3_WIDTH - 2 * pad_x - 36.0) / 3.0
    for mi, (mrole, mtxt) in enumerate(m_items):
        mx = pad_x + 12.0 + mi * (mw + 6.0)
        st = role_style(mrole)
        canvas.rect(mx, rib_y + 8.0, 4.0, rib_h - 16.0, fill=st["stroke"], stroke="none", rx=2.0)
        mlines = wrap_text_lang(mtxt, mw - 14.0, lang, font_size=9.8, bold=True)
        canvas.multiline_text(mx + 10.0, rib_y + rib_h / 2.0, mlines, size=9.8, line_height=1.30, fill=st["text"], weight=700, v_align="middle")

    leg_y = rib_y + rib_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 08: 15 Flagship Thinkers Four-Quadrant Technical Landscape (Ch14)
# ---------------------------------------------------------------------------

def build_v3_v2_08_thinker_15_landscape(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "全卷 15 大主流 Thinker 旗舰四象限技术版图",
            "Four-Quadrant Technical Landscape of 15 Flagship Audio Thinkers",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：横轴映射部署体量（端侧轻量 <4 GiB <-> 云端百亿稀疏 MoE），纵轴映射表征范式（离散/单流交错 <-> 连续投影/模态隔离 LoRA）",
            "Guide: X-axis spans scale (Edge <4 GiB <-> Cloud Sparse MoE); Y-axis spans paradigm (Discrete/Interleaved <-> Continuous/Isolated LoRA)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "选型坐标：端侧隐私与零网延迟看左区（Phi-4-MM/Gemma/MiniCPM-o/Voxtral/LFM3）；强推理与稀疏 MoE 看右上（Qwen3/3.8-Omni/ZONOS3-Small/AF3/LongCat）；单卡单流与离散对话看下区（Baichuan-1.5/GLM-4-Voice/Kimi/MiMo）。",
            "Selection map: Edge privacy sits Left (Phi-4-MM/Gemma/MiniCPM-o/Voxtral/LFM3); cloud sparse MoE sits Top-Right (Qwen3/3.8-Omni/ZONOS3-Small/AF3/LongCat); single-stream discrete sits Bottom (Baichuan-1.5/GLM-4-Voice/Kimi/MiMo).",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 740.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Coordinate plot box
    plot_x = pad_x + 48.0
    plot_y = y + 26.0
    plot_w = V3_WIDTH - 2 * pad_x - 64.0
    plot_h = 468.0
    mid_x = plot_x + plot_w * 0.47
    mid_y = plot_y + plot_h * 0.50

    # Four subtle tinted quadrant backgrounds
    canvas.rect(plot_x, plot_y, mid_x - plot_x, mid_y - plot_y, fill=role_style("encode")["tint"], stroke="none")
    canvas.rect(mid_x, plot_y, plot_x + plot_w - mid_x, mid_y - plot_y, fill=role_style("backbone")["tint"], stroke="none")
    canvas.rect(plot_x, mid_y, mid_x - plot_x, plot_y + plot_h - mid_y, fill=role_style("output")["tint"], stroke="none")
    canvas.rect(mid_x, mid_y, plot_x + plot_w - mid_x, plot_y + plot_h - mid_y, fill=role_style("decode")["tint"], stroke="none")

    # Outer border & subtle grid lines
    canvas.rect(plot_x, plot_y, plot_w, plot_h, fill="none", stroke=PALETTE["line_strong"], stroke_width=1.2, rx=6.0)
    for gx_f in (0.235, 0.735):
        gx = plot_x + plot_w * gx_f
        canvas.line(gx, plot_y, gx, plot_y + plot_h, stroke=PALETTE["grid"], stroke_width=0.9, dash="3,3")
    for gy_f in (0.25, 0.75):
        gy = plot_y + plot_h * gy_f
        canvas.line(plot_x, gy, plot_x + plot_w, gy, stroke=PALETTE["grid"], stroke_width=0.9, dash="3,3")

    # Main quadrant cross-axes
    canvas.line(plot_x, mid_y, plot_x + plot_w, mid_y, stroke=PALETTE["ink_2"], stroke_width=1.45, dash="5,3")
    canvas.line(mid_x, plot_y, mid_x, plot_y + plot_h, stroke=PALETTE["ink_2"], stroke_width=1.45, dash="5,3")

    # Axis pole labels (placed cleanly outside plot box)
    canvas.text(mid_x, plot_y - 12.0, pick_text(T("↑ 连续投影 / 模态隔离 LoRA（保留连续声学与强推理）", "↑ Continuous Projection / Modality-Isolated LoRA"), lang), size=10.5, fill=role_style("backbone")["text"], weight=700, anchor="middle")
    canvas.text(mid_x, plot_y + plot_h + 15.0, pick_text(T("↓ 离散 Codec / 单流交错自回归（统一词表与原声发声）", "↓ Discrete Codec / Single-Stream Interleaved AR"), lang), size=10.5, fill=role_style("decode")["text"], weight=700, anchor="middle")
    canvas.text(plot_x, plot_y + plot_h + 33.0, pick_text(T("← 端侧轻量 (<4 GiB)", "← Edge Lightweight (<4 GiB)"), lang), size=10.2, fill=role_style("encode")["text"], weight=700, anchor="start")
    canvas.text(plot_x + plot_w, plot_y + plot_h + 33.0, pick_text(T("云端百亿 / 稀疏 MoE →", "Cloud Multi-10B / Sparse MoE →"), lang), size=10.2, fill=role_style("backbone")["text"], weight=700, anchor="end")

    # Left vertical mini-labels for Y-axis
    canvas.text(pad_x + 22.0, plot_y + plot_h * 0.25, pick_text(T("连续", "Cont."), lang), size=9.8, fill=role_style("encode")["text"], weight=700, anchor="middle")
    canvas.text(pad_x + 22.0, plot_y + plot_h * 0.75, pick_text(T("离散", "Disc."), lang), size=9.8, fill=role_style("decode")["text"], weight=700, anchor="middle")

    # Quadrant corner tags (well away from points)
    draw_arch_badge(canvas, plot_x + 10.0, plot_y + 15.0, T("Q2 · 端侧连续 / 隔离 LoRA", "Q2 · Edge Cont. / LoRA"), role="encode", lang=lang, font_size=9.5, anchor="start")
    draw_arch_badge(canvas, plot_x + plot_w - 10.0, plot_y + 15.0, T("Q1 · 云端连续 / 稀疏 MoE", "Q1 · Cloud Cont. / MoE"), role="backbone", lang=lang, font_size=9.5, anchor="end")
    draw_arch_badge(canvas, plot_x + 10.0, plot_y + plot_h - 15.0, T("Q3 · 端侧离散 / 轻量对话", "Q3 · Edge Discrete / Chat"), role="output", lang=lang, font_size=9.5, anchor="start")
    draw_arch_badge(canvas, plot_x + plot_w - 10.0, plot_y + plot_h - 15.0, T("Q4 · 云端离散 / 单流混合", "Q4 · Cloud Discrete / Hybrid"), role="decode", lang=lang, font_size=9.5, anchor="end")

    # 15 Flagship Thinker Families (16 representative nodes matching Ch14 §14.8 ledger):
    # (fx, fy_from_bottom, role, label_text, sub_tag, pill_dx, pill_dy, pill_anchor)
    # Carefully placed in non-overlapping bands per quadrant so 0 overlaps in ZH & EN!
    models_15 = [
        # --- Q2: Edge + Continuous / Modality-Isolated LoRA (4 models) ---
        (0.03, 0.87, "encode", "Phi-4-MM", T("模态隔离 LoRA", "Isolated LoRA"), 10.0, 0.0, "start"),
        (0.03, 0.72, "encode", "Gemma 3n/4", T("端侧 USM / PLE", "Edge USM/PLE"), 10.0, 0.0, "start"),
        (0.24, 0.84, "encode", "MiniCPM-o 4.5", T("端侧全双工旗舰", "Edge Duplex"), 10.0, 0.0, "start"),
        (0.22, 0.62, "encode", "Voxtral Mini/Realtime", T("因果滑窗 480 ms", "Causal 480 ms"), 10.0, 0.0, "start"),

        # --- Q3: Edge/Single-GPU + Discrete / Single-Stream (4 models) ---
        (0.03, 0.39, "output", "LFM3-Audio-2B", T("液态混合 2B", "Liquid 2B"), 10.0, 0.0, "start"),
        (0.03, 0.21, "output", T("LLaMA-Omni 2 (半双工)", "LLaMA-Omni 2 (Half-Duplex)"), T("8B 半双工语音", "8B Half-Duplex"), 10.0, 0.0, "start"),
        (0.26, 0.41, "output", "GLM-4-Voice", T("12.5 Hz 单码本", "12.5 Hz 1-CB"), 10.0, 0.0, "start"),
        (0.27, 0.23, "output", "Baichuan-Omni-1.5", T("7B 单流 8-RVQ", "7B Single 8-RVQ"), 10.0, 0.0, "start"),

        # --- Q1: Cloud/Single-GPU + Continuous / Sparse MoE (6 models) ---
        (0.49, 0.87, "backbone", "AF3 / AF-Next", T("深层音频推理", "Audio Reason"), 10.0, 0.0, "start"),
        (0.49, 0.56, "backbone", "Step-Audio 2", T("连续入+离散出", "Cont-In + Disc-Out"), 10.0, 0.0, "start"),
        (0.69, 0.88, "backbone", "Qwen3/3.8-Omni", T("AuT + MoE 双脑", "AuT+MoE Dual"), 10.0, 0.0, "start"),
        (0.73, 0.78, "backbone", "ZONOS3-Small", T("61B/3.9B Latent MoE", "61B/3.9B Latent MoE"), 10.0, 0.0, "start"),
        (0.71, 0.67, "backbone", "Ming-Omni", T("多模态稀疏 MoE", "Sparse MoE"), 10.0, 0.0, "start"),
        (0.96, 0.56, "accent_red", "LongCat-Flash-Omni (560B/27B MIT)", T("超大稀疏 MIT 开源", "560B/27B MIT"), -10.0, 0.0, "end"),

        # --- Q4: Single-GPU/Cloud + Discrete / Dual-Path Hybrid (2 models) ---
        (0.55, 0.37, "decode", "MiMo-Audio", T("离散少样本泛化", "Few-Shot Disc."), 10.0, 0.0, "start"),
        (0.56, 0.20, "decode", "Kimi-Audio", T("连续+离散双路", "Cont.+Disc."), 10.0, 0.0, "start"),
    ]

    for fx, fy, role, m_name, m_sub, pdx, pdy, anch in models_15:
        px = plot_x + fx * plot_w
        py = plot_y + (1.0 - fy) * plot_h
        st = role_style(role)
        # Dot with crisp white halo
        canvas.circle(px, py, 6.2, fill=PALETTE["surface"], stroke=st["stroke"], stroke_width=2.0)
        canvas.circle(px, py, 3.0, fill=st["stroke"])

        name_s = pick_text(m_name, lang)
        sub_s_m = pick_text(m_sub, lang)
        w1 = measure_text(name_s, lang, font_size=9.8, bold=True)
        w2 = measure_text(sub_s_m, lang, font_size=9.5, bold=False)
        box_w = max(w1, w2) + 12.0
        box_h = 30.0
        lx = px + pdx
        ly = py + pdy
        if anch == "start":
            bx = lx
        elif anch == "end":
            bx = lx - box_w
        else:
            bx = lx - box_w / 2.0
        by = ly - box_h / 2.0
        # Keep strictly inside plot bounds
        bx = max(plot_x + 4.0, min(plot_x + plot_w - box_w - 4.0, bx))
        by = max(plot_y + 28.0, min(plot_y + plot_h - box_h - 28.0, by))

        canvas.rect(bx, by, box_w, box_h, fill=PALETTE["surface"], stroke=st["border_soft"], stroke_width=1.0, rx=4.5)
        canvas.text(bx + 6.0, by + 9.5, name_s, size=9.8, fill=st["text"], weight=700, anchor="start")
        canvas.text(bx + 6.0, by + 22.0, sub_s_m, size=9.5, fill=PALETTE["ink_3"], anchor="start")

    leg_y = plot_y + plot_h + 48.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=(),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 09: Inverse Scaling + Re-injection | Think-with-Audio 4 Tools | 4 Memory Engines (Ch15)
# ---------------------------------------------------------------------------

def build_v3_v2_09_reasoning_zoom_memory(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "音频深度推理三栏联动：周期重注与音频偏置、Think-with-Audio 与小时级记忆",
            "Deep Audio Reasoning Triad: Periodic Re-Injection & Bias, Think-with-Audio & Memory",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：1. 周期锚点重注 + 音频偏置稳守 17.71% / 26.19% | 2. 四大听觉工具原语（省 87.3% Token）| 3. 小时级四类记忆引擎",
            "Guide: 1. Periodic re-injection + audio bias (17.71% / 26.19%) | 2. 4 audio tool primitives (-87.3% tokens) | 3. 4 memory engines",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "深度推理铁律：长思考链不能靠纯文本盲猜——必须结合周期锚点重注与音频偏置、按需 crop_and_zoom 四工具与分层记忆，稳住小时级证据链。",
            "Reasoning rule: Long CoT cannot guess from text alone—combine periodic re-injection + audio bias, 4 on-demand audio tools, and tiered memory.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    cg = 12.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg) / 3.0
    ch = 448.0

    # --- Column 1: Inverse Scaling Decay & Periodic Anchor Re-Injection + Audio Bias ---
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w3,
        ch,
        pick_text(T("1. 逆向缩放衰减与重注偏置", "1. Inverse Scaling & Audio Bias"), lang),
        role="accent_red",
        badge="17.71% / 26.19%",
        lang=lang,
    )
    # Plot: Audio Attention Share (0%-45%) vs CoT Length (0..400 CoT)
    pl_y, pl_h = iy + 2.0, 214.0
    canvas.rect(ix, pl_y, iw, pl_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.0)
    canvas.text(ix + 8.0, pl_y + 14.0, pick_text(T("音频注意力占比 (0%-45%) vs 思考步 k", "Audio Attention (0%-45%) vs CoT Step k"), lang), size=9.8, fill=PALETTE["ink"], weight=700)

    px0, px1 = ix + 40.0, ix + iw - 14.0
    py_top, py_bot = pl_y + 32.0, pl_y + pl_h - 32.0
    pw_p = px1 - px0
    ph_p = py_bot - py_top

    for frac, ylbl in ((1.0 / 3.0, "15%"), (2.0 / 3.0, "30%"), (1.0, "45%")):
        gy = py_bot - frac * ph_p
        canvas.line(px0, gy, px1, gy, stroke=PALETTE["grid"], stroke_width=0.85)
        canvas.text(px0 - 5.0, gy, ylbl, size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    canvas.line(px0, py_bot, px1, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.0)
    canvas.line(px0, py_top, px0, py_bot, stroke=PALETTE["ink_2"], stroke_width=1.0)

    def _pt_k(k_val: float, pct: float) -> tuple[float, float]:
        return (px0 + (k_val / 400.0) * pw_p, py_bot - (pct / 45.0) * ph_p)

    # Red dashed decaying baseline: k=10 (41.96%) -> k=400 (1.92%)
    pts_dec = []
    for k_v in range(10, 401, 10):
        u = (k_v - 10.0) / 390.0
        # Exact Ch15 endpoints: 41.96% at k=10 -> 1.92% at k=400
        pct = 1.92 + (41.96 - 1.92) * math.exp(-4.6 * u)
        if k_v == 400:
            pct = 1.92
        pts_dec.append(_pt_k(float(k_v), pct))
    svg_polyline(canvas, pts_dec, stroke=ACCENT_RED, stroke_width=2.1, dash="5,3")

    # Independent Curve A (Blue): Periodic re-injection + audio bias b=1.5 -> settles smoothly to 17.71% at k=400
    pts_b15 = [
        _pt_k(10.0, 41.96),
        _pt_k(64.0, 26.8),
        _pt_k(128.0, 22.0),
        _pt_k(192.0, 19.8),
        _pt_k(256.0, 18.7),
        _pt_k(320.0, 18.1),
        _pt_k(400.0, 17.71),
    ]
    svg_polyline(canvas, pts_b15, stroke=role_style("encode")["stroke"], stroke_width=2.2)

    # Independent Curve B (Green): Periodic re-injection + audio bias b=2.0 -> settles smoothly to 26.19% at k=400
    pts_b20 = [
        _pt_k(10.0, 41.96),
        _pt_k(64.0, 35.4),
        _pt_k(128.0, 31.2),
        _pt_k(192.0, 28.8),
        _pt_k(256.0, 27.5),
        _pt_k(320.0, 26.7),
        _pt_k(400.0, 26.19),
    ]
    svg_polyline(canvas, pts_b20, stroke=ACCENT_GREEN, stroke_width=2.3)

    # Annotated exact endpoints (zero overlap)
    p_start = _pt_k(10.0, 41.96)
    p_end_red = _pt_k(400.0, 1.92)
    p_end_b15 = _pt_k(400.0, 17.71)
    p_end_b20 = _pt_k(400.0, 26.19)
    canvas.circle(p_start[0], p_start[1], 3.5, fill=ACCENT_RED)
    canvas.circle(p_end_red[0], p_end_red[1], 3.5, fill=ACCENT_RED)
    canvas.circle(p_end_b15[0], p_end_b15[1], 3.6, fill=role_style("encode")["stroke"])
    canvas.circle(p_end_b20[0], p_end_b20[1], 3.6, fill=ACCENT_GREEN)

    canvas.text(p_start[0] + 8.0, p_start[1] + 2.0, "k=10: 41.96%", size=9.5, fill=ACCENT_RED, weight=700, anchor="start", mono=True)
    canvas.text(p_end_b20[0] - 6.0, p_end_b20[1] - 11.0, "26.19% (b=2.0)", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)
    canvas.text(p_end_b15[0] - 6.0, p_end_b15[1] - 11.0, "17.71% (b=1.5)", size=9.5, fill=role_style("encode")["text"], weight=700, anchor="end", mono=True)
    canvas.text(p_end_red[0] - 6.0, p_end_red[1] - 10.0, pick_text(T("1.92% (无重注)", "1.92% (No bias)"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="end")

    for frac, xlbl in ((0.0, "0"), (0.5, "200"), (1.0, "400 CoT")):
        canvas.text(px0 + frac * pw_p, py_bot + 12.0, xlbl, size=9.5, fill=PALETTE["ink_3"], anchor="middle" if frac < 1.0 else "end", mono=True)

    # Explanation card below plot
    ex1_y = pl_y + pl_h + 10.0
    ex1_h = 178.0
    canvas.rect(ix, ex1_y, iw, ex1_h, fill=role_style("output")["tint"], stroke=role_style("output")["border_soft"], stroke_width=1.0, rx=5.0)
    ex1_lines = wrap_text_lang(
        T(
            "病灶机理：对称 RoPE 衰减叠加文本亲和偏置，无重注时 k=10->400 音频注意力从 41.96% 崩塌至 1.92%（逆向缩放）。\n\n周期锚点重注 + 音频偏置（可辅跨层重注）：每 64 步重注锚点并加偏置，k=400 稳守 17.71% (b=1.5) 与 26.19% (b=2.0)。",
            "Pathology: RoPE decay + text bias drop audio attention from 41.96% (k=10) to 1.92% (k=400) (inverse scaling).\n\nPeriodic Re-injection + Audio Bias (optional cross-layer): Re-injecting every 64 steps with bias holds 17.71% (b=1.5) & 26.19% (b=2.0).",
        ),
        iw - 16.0,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(ix + 8.0, ex1_y + 10.0, ex1_lines, size=10.2, line_height=1.34, fill=PALETTE["ink_2"])

    # --- Column 2: Think-with-Audio 4 Standard Tool Primitives (Ch15) ---
    x2 = pad_x + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x2,
        y,
        w3,
        ch,
        pick_text(T("2. Think-with-Audio 四大原语", "2. Think-with-Audio 4 Primitives"), lang),
        role="encode",
        badge="-87.3% Tok",
        lang=lang,
    )
    # 4 vertical connected standard Ch15 primitives
    tools = [
        ("output", T("1. crop_and_zoom（局部精听）", "1. crop_and_zoom"), T("截取关键秒段切至 100 Hz 重编码——化解 12.5 Hz 脉冲粘连，较全段高帧率省 87.3% Token！", "Crops target span at 100 Hz fine rate—resolves fast transients while saving 87.3% tokens!")),
        ("encode", T("2. separate_source（声源分离）", "2. separate_source"), T("调用轻量目标分离前端剥离重叠人声、音乐或宽带掩蔽噪声，提取弱背景警笛/乐器证据。", "Runs lightweight source separation to isolate overlapping speech, music, or masked sirens.")),
        ("backbone", T("3. pitch_tempo_probe（韵律探针）", "3. pitch_tempo_probe"), T("确定性 DSP 提取基频 f_{0} 四分位距、语速音节率与停顿毫秒，零幻觉坐实反讽与犹豫。", "Deterministic DSP extracts f_{0} IQR, syllable rate & pauses (<5 ms) for zero-hallucination proof.")),
        ("decode", T("4. verify_timestamp（边界精修）", "4. verify_timestamp"), T("在候选区间周边做 10 ms 频谱通量突变与能量交叉验证，把事件起止边界精修至 ±20 ms。", "Runs 10 ms spectral-flux & energy check around hints, tightening event bounds to ±20 ms.")),
    ]
    ty = iy + 2.0
    th_t = 82.0
    tgap = 16.0
    for idx, (trole, t_title, t_desc) in enumerate(tools):
        st = role_style(trole)
        canvas.rect(ix, ty, iw, th_t, fill=st["fill"] if idx == 0 else PALETTE["panel"], stroke=st["stroke"], stroke_width=1.4 if idx == 0 else 1.1, rx=5.5)
        canvas.text(ix + 9.0, ty + 14.0, pick_text(t_title, lang), size=9.8, fill=st["text"], weight=700)
        if idx == 0:
            draw_arch_badge(canvas, ix + iw - 7.0, ty + 14.0, "-87.3%", role="output", lang=lang, font_size=9.5, anchor="end")
        tlines = wrap_text_lang(t_desc, iw - 18.0, lang, font_size=10.0)
        canvas.multiline_text(ix + 9.0, ty + 27.0, tlines, size=10.0, line_height=1.30, fill=PALETTE["ink_2"])
        if idx < 3:
            mx = ix + iw / 2.0
            canvas.line(mx, ty + th_t + 1.0, mx, ty + th_t + tgap - 1.5, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")
        ty += th_t + tgap

    # Loop-back summary bar at bottom of Col 2
    lb_y = ty - tgap + 8.0
    canvas.rect(ix, lb_y, iw, 24.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["border_soft"], stroke_width=0.95, rx=4.5)
    canvas.text(ix + iw / 2.0, lb_y + 12.0, pick_text(T("↻ 证据不足时自动循环：再裁剪 -> 再放大", "↻ Iterative loop if unsure: re-crop -> zoom"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")

    # --- Column 3: Hour-Long 4 Memory Engines ---
    x3 = x2 + w3 + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x3,
        y,
        w3,
        ch,
        pick_text(T("3. 小时级四类长记忆引擎", "3. Four Hour-Long Memory Engines"), lang),
        role="backbone",
        badge="1+ Hour",
        lang=lang,
    )
    mems = [
        ("encode", T("1. 滑动窗记忆 (Sliding Window)", "1. Sliding Window KV"), "O(W)", T("仅保留最近 W 秒高保真声学 KV，延迟极稳；超出窗口的早年细节直接丢弃。", "Keeps last W sec of high-res KV at flat latency; evicts older details.")),
        ("input", T("2. 层次摘要 (Hierarchical Summary)", "2. Hierarchical Summary"), "Text Tree", T("每 1-5 分钟滚动压缩为结构化事件与发言纪要，支撑长会跨段逻辑追踪。", "Rolls 1-5 min chunks into structured notes for multi-hour coherence.")),
        ("decode", T("3. 向量索引 (Vector RAG Index)", "3. Vector RAG Index"), "Top-k", T("把历史音频块与说话人嵌入写入向量库，按当前查询精确召回远端原始片段。", "Indexes audio/speaker embeddings to retrieve exact distant clips on demand.")),
        ("output", T("4. 状态压缩 (State Compression)", "4. State Compression"), "O(1) S_{t}", T("借 Gated DeltaNet / SSM 递归压缩为定长状态矩阵，实现无上限连续流记忆。", "Folds history into fixed-size DeltaNet/SSM states for unbounded streams.")),
    ]
    my = iy + 2.0
    mh_m = 90.0
    mgap = 12.0
    for idx, (mrole, m_title, mbdg, m_desc) in enumerate(mems):
        st = role_style(mrole)
        canvas.rect(ix, my, iw, mh_m, fill=st["tint"], stroke=st["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(ix + 9.0, my + 15.0, pick_text(m_title, lang), size=9.8, fill=st["text"], weight=700)
        draw_arch_badge(canvas, ix + iw - 7.0, my + 15.0, mbdg, role=mrole, lang=lang, font_size=9.5, anchor="end")
        mlines = wrap_text_lang(m_desc, iw - 18.0, lang, font_size=10.0)
        canvas.multiline_text(ix + 9.0, my + 30.0, mlines, size=10.0, line_height=1.32, fill=PALETTE["ink_2"])
        my += mh_m + mgap

    leg_y = y + ch + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 10: Training-Free 4-Step Surgical Intervention: Probes -> Delta IE -> AudioSAE -> SARSteer (Ch16)
# ---------------------------------------------------------------------------

def build_v3_v2_10_audiosae_sarsteer_4steps(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "生产级免重训四步微创手术：探针初筛、因果定层、AudioSAE 与 SARSteer",
            "Training-Free 4-Step Surgical Intervention: Probes, Causal Patching, AudioSAE & SARSteer",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：先筛真因果层，再用 AudioSAE 残差减法压降 ~70% 非人声幻觉，最后以 SARSteer 正交投影护住良性能力",
            "Guide: Screen probes -> localize via Delta IE(l) -> cut ~70% non-speech hallucinations via AudioSAE -> protect utility via SARSteer SVD",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "微创铁律：不改主干权重、不重新训练；仅在因果关键层做单语义减法（γ∈[1.15,1.25]）与单位化正交引导（Q_{safe}^{T} h' ≡ Q_{safe}^{T} h），兼得低幻觉与零能力退化。",
            "Surgical rule: Zero weight retraining; apply monosemantic subtraction (γ in [1.15,1.25]) and unit-norm orthogonal steering (Q_{safe}^{T} h' = Q_{safe}^{T} h) only at causal layers.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    cg = 14.0
    cw = (V3_WIDTH - 2 * pad_x - 3 * cg) / 4.0
    ch = 398.0

    # --- Step 1: Selective Probes + LatentLens Screening ---
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        cw,
        ch,
        pick_text(T("Step 1 · 探针 + LatentLens", "Step 1 · Probes + LatentLens"), lang),
        role="input",
        badge="Screen",
        lang=lang,
    )
    vg_y, vg_h = iy + 2.0, 146.0
    canvas.rect(ix, vg_y, iw, vg_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    canvas.text(ix + 8.0, vg_y + 13.0, pick_text(T("选择性探针精度 vs 对照基线", "Selectivity = Probe - Control"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    # 4 pairs of bars (Probe vs Random Control)
    p_base = vg_y + vg_h - 24.0
    bar_pairs = [("L4", 0.45, 0.38, False), ("L10", 0.88, 0.20, True), ("L14", 0.92, 0.22, True), ("L22", 0.68, 0.56, False)]
    bw_p = 14.0
    slot_w = (iw - 16.0) / 4.0
    for bi, (lbl, vp, vc, keep) in enumerate(bar_pairs):
        bx = ix + 8.0 + bi * slot_w + (slot_w - 2 * bw_p - 3.0) / 2.0
        hp = 82.0 * vp
        hc = 82.0 * vc
        col_p = role_style("encode")["stroke"] if keep else PALETTE["line_strong"]
        canvas.rect(bx, p_base - hp, bw_p, hp, fill=col_p, stroke="none", rx=2.0)
        canvas.rect(bx + bw_p + 3.0, p_base - hc, bw_p, hc, fill=PALETTE["line"], stroke="none", rx=2.0)
        canvas.text(bx + bw_p + 1.5, p_base + 11.0, lbl, size=9.5, fill=col_p if keep else PALETTE["ink_3"], weight=700 if keep else 400, anchor="middle", mono=True)
    canvas.line(ix + 6.0, p_base, ix + iw - 6.0, p_base, stroke=PALETTE["ink_3"], stroke_width=0.9)
    canvas.text(ix + iw / 2.0, vg_y + 30.0, pick_text(T("高选择性候选层: L10-L14", "High-selectivity: L10-L14"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")

    d1 = wrap_text_lang(
        T(
            "目标：用选择性探针扣除随机标签记忆，再借 LatentLens 投影词表快速初筛真正编码听觉/幻觉概念的候选层。\n\n防误伤：筛除高相关但无因果的伪探针层，避免后续盲目改层。",
            "Goal: Subtract random-label control accuracy and use LatentLens vocab projections to shortlist real concept layers.\n\nGuard: Filters out spurious correlation layers before intervention.",
        ),
        iw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix, vg_y + vg_h + 10.0, d1, size=10.0, line_height=1.34, fill=PALETTE["ink_2"])

    # --- Step 2: Causal Activation Patching Delta IE(l) ---
    x2 = pad_x + cw + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x2,
        y,
        cw,
        ch,
        pick_text(T("Step 2 · 因果修补 ΔIE(l)", "Step 2 · Patching ΔIE(l)"), lang),
        role="encode",
        badge="Localize",
        lang=lang,
    )
    vg_y, vg_h = iy + 2.0, 146.0
    canvas.rect(ix, vg_y, iw, vg_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    canvas.text(ix + 8.0, vg_y + 13.0, pick_text(T("逐层因果间接效应 ΔIE(l)", "Layer Causal Effect ΔIE(l)"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    px0, px1 = ix + 14.0, ix + iw - 12.0
    py_bot, py_top = vg_y + vg_h - 24.0, vg_y + 34.0
    canvas.line(px0, py_bot, px1, py_bot, stroke=PALETTE["ink_3"], stroke_width=0.9)
    # Sharp causal peak around layer l*
    pts_ie = []
    for i in range(36):
        u = i / 35.0
        val = 0.08 + 0.85 * math.exp(-((u - 0.48) / 0.12) ** 2)
        pts_ie.append((px0 + u * (px1 - px0), py_bot - val * (py_bot - py_top)))
    # Shaded peak window
    pk_x = px0 + 0.36 * (px1 - px0)
    pk_w = 0.24 * (px1 - px0)
    canvas.rect(pk_x, py_top, pk_w, py_bot - py_top, fill=role_style("encode")["fill"], stroke="none", rx=3.0)
    svg_polyline(canvas, pts_ie, stroke=role_style("encode")["stroke"], stroke_width=2.1)
    canvas.circle(px0 + 0.48 * (px1 - px0), py_bot - 0.93 * (py_bot - py_top), 3.5, fill=ACCENT_RED)
    canvas.text(px0 + 0.48 * (px1 - px0), py_top - 4.0, "l* (Peak ΔIE)", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(px0, py_bot + 11.0, "l=0", size=9.5, fill=PALETTE["ink_3"], mono=True)
    canvas.text(px1, py_bot + 11.0, "l=L", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)

    d2 = wrap_text_lang(
        T(
            "方法：构造干净/诱发幻觉的反事实音频对，逐层置换隐状态并测输出翻转幅度 ΔIE(l)。\n\n定层结果：仅锁定 ΔIE(l) 尖峰中层 l* 实施手术，其余层保持原封不动。",
            "Method: Swap hidden states across clean vs hallucination counterfactual audio pairs and measure logit flip ΔIE(l).\n\nResult: Restricts edits strictly to peak causal layers l*.",
        ),
        iw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix, vg_y + vg_h + 10.0, d2, size=10.0, line_height=1.34, fill=PALETTE["ink_2"])

    # --- Step 3: AudioSAE Wide Dictionary + Residual-Preserving Subtraction ---
    x3 = x2 + cw + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x3,
        y,
        cw,
        ch,
        pick_text(T("Step 3 · AudioSAE 残差减法", "Step 3 · AudioSAE Subtract"), lang),
        role="backbone",
        badge="~70% Cut",
        lang=lang,
    )
    vg_y, vg_h = iy + 2.0, 146.0
    canvas.rect(ix, vg_y, iw, vg_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    canvas.text(ix + 8.0, vg_y + 13.0, pick_text(T("宽字典稀疏开关 (仅关幻觉特征)", "Wide SAE (Clamp Halluc. Feature)"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    # Sparse feature bars (most near 0, 1 green speech kept, 1 red hallucination suppressed)
    s_base = vg_y + 92.0
    s_vals = [(0.12, "in"), (0.72, "ok"), (0.08, "in"), (0.86, "bad"), (0.14, "in"), (0.58, "ok"), (0.06, "in")]
    sbw = (iw - 28.0) / 7.0
    for si, (sv, skind) in enumerate(s_vals):
        sbx = ix + 10.0 + si * (sbw + 1.5)
        sbh = 58.0 * sv
        if skind == "bad":
            canvas.rect(sbx, s_base - sbh, sbw, sbh, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.2, dash="3,2", rx=2.0)
            canvas.text(sbx + sbw / 2.0, s_base - sbh - 8.0, "OFF", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
        elif skind == "ok":
            canvas.rect(sbx, s_base - sbh, sbw, sbh, fill=ACCENT_GREEN, stroke="none", rx=2.0)
        else:
            canvas.rect(sbx, s_base - sbh, sbw, sbh, fill=PALETTE["line_strong"], stroke="none", rx=2.0)
    canvas.line(ix + 6.0, s_base, ix + iw - 6.0, s_base, stroke=PALETTE["ink_3"], stroke_width=0.9)
    # Formula strip inside box
    canvas.rect(ix + 6.0, s_base + 10.0, iw - 12.0, 32.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["border_soft"], stroke_width=0.9, rx=4.0)
    canvas.text(ix + iw / 2.0, s_base + 20.0, "h' = h - γ · f_{hal} · d_{hal}", size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle", mono=True)
    canvas.text(ix + iw / 2.0, s_base + 34.0, "γ ∈ [1.15, 1.25]  (keeps residual)", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    d3 = wrap_text_lang(
        T(
            "机制：不拿 SAE 重建值整体替换 h，而是从原隐状态中仅减去单语义幻觉方向，完整保留 SAE 重建残差。\n\n效果：γ ∈ [1.15, 1.25] 即可压降约 70% 非人声背景幻觉，语音识别不退化。",
            "Mechanism: Subtracts only the monosemantic hallucination atom from h, preserving the SAE reconstruction residual.\n\nGain: γ in [1.15, 1.25] cuts ~70% non-speech hallucinations without hurting ASR.",
        ),
        iw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix, vg_y + vg_h + 10.0, d3, size=10.0, line_height=1.34, fill=PALETTE["ink_2"])

    # --- Step 4: SARSteer SVD Orthogonal Projection ---
    x4 = x3 + cw + cg
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        x4,
        y,
        cw,
        ch,
        pick_text(T("Step 4 · SARSteer 正交投影", "Step 4 · SARSteer SVD"), lang),
        role="output",
        badge="90° Ortho",
        lang=lang,
    )
    vg_y, vg_h = iy + 2.0, 146.0
    canvas.rect(ix, vg_y, iw, vg_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=5.0)
    canvas.text(ix + 8.0, vg_y + 13.0, pick_text(T("SVD 把拒答向量 90° 掰正至法线", "SVD Projects Refusal to 90° Normal"), lang), size=9.5, fill=PALETTE["ink"], weight=700)

    # 2D Orthogonal Geometry Diagram
    ox, oy = ix + 34.0, vg_y + 100.0
    # Horizontal plane Q_safe
    canvas.line(ox - 16.0, oy, ix + iw - 14.0, oy, stroke=role_style("encode")["stroke"], stroke_width=2.2)
    canvas.text(ix + iw - 14.0, oy - 10.0, "Q_{safe}", size=9.8, fill=role_style("encode")["text"], weight=700, anchor="end", mono=True)
    # Original oblique refusal vector v_ref (red dashed)
    vx, vy = ox + 86.0, oy - 56.0
    canvas.line(ox, oy, vx, vy, stroke=ACCENT_RED, stroke_width=1.8, dash="4,3", arrow_end="arch-interrupt")
    canvas.text(vx + 4.0, vy - 2.0, "v_{ref}", size=9.5, fill=ACCENT_RED, weight=700, mono=True)
    # Projection drop line from v_ref to normal v_perp
    canvas.line(vx, vy, ox, vy, stroke=PALETTE["muted"], stroke_width=1.0, dash="2,2")
    # Orthogonal steered vector v_perp (green solid, 90 deg!)
    canvas.line(ox, oy, ox, vy, stroke=ACCENT_GREEN, stroke_width=2.4, arrow_end="arch-control")
    canvas.text(ox + 6.0, vy - 10.0, "v_{⊥} (90°)", size=9.8, fill=ACCENT_GREEN, weight=700, mono=True)
    # Right-angle square symbol
    canvas.rect(ox, oy - 10.0, 10.0, 10.0, fill="none", stroke=ACCENT_GREEN, stroke_width=1.1)
    # Invariant identity highlight pill at bottom of chart
    canvas.rect(ix + 6.0, vg_y + 122.0, iw - 12.0, 20.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=0.95, rx=3.5)
    canvas.text(ix + iw / 2.0, vg_y + 132.0, "Q_{safe}^{T} h' ≡ Q_{safe}^{T} h", size=9.8, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)

    d4 = wrap_text_lang(
        T(
            "原理：用 SVD 提取良性子空间 Q_{safe}，投影至 90° 法线并单位化：v_{⊥} = P_{⊥}v_{ref} / ||P_{⊥}v_{ref}||_{2}（P_{⊥}=I-Q_{safe}Q_{safe}^{T}）。\n\n保证：恒等满足 Q_{safe}^{T}h' ≡ Q_{safe}^{T}h，拉高越狱拦截且良性任务零降分。",
            "Principle: Extract benign subspace Q_{safe} via SVD, project onto 90° normal & unit-norm: v_{⊥} = P_{⊥}v_{ref} / ||P_{⊥}v_{ref}||_{2} (P_{⊥}=I-Q_{safe}Q_{safe}^{T}).\n\nGuarantee: Q_{safe}^{T}h' = Q_{safe}^{T}h strictly preserves benign utility.",
        ),
        iw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(ix, vg_y + vg_h + 10.0, d4, size=10.0, line_height=1.34, fill=PALETTE["ink_2"])

    # Horizontal step arrows connecting Step 1 -> 2 -> 3 -> 4
    for ax_end in (x2, x3, x4):
        canvas.line(ax_end - cg + 1.5, y + 14.0, ax_end - 1.5, y + 14.0, stroke=PALETTE["ink_2"], stroke_width=1.8, arrow_end="arch-data")

    # Bottom Production Readiness Strip
    st_y = y + ch + 12.0
    st_h = 46.0
    canvas.rect(pad_x, st_y, V3_WIDTH - 2 * pad_x, st_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.05, rx=6.0)
    badges_bot = [
        ("input", T("部署形态：免重训前向 Hook 热插拔", "Deploy: Training-free forward hook")),
        ("backbone", T("幻觉压降：AudioSAE 减 ~70% 非人声幻觉", "Hallucination: ~70% non-speech cut")),
        ("output", T("效用守恒：SARSteer 严格保良性投影不变", "Utility: Exact Q_{safe} invariance")),
    ]
    bw_b = (V3_WIDTH - 2 * pad_x - 36.0) / 3.0
    for bi, (brole, btxt) in enumerate(badges_bot):
        bx = pad_x + 12.0 + bi * (bw_b + 6.0)
        st = role_style(brole)
        canvas.rect(bx, st_y + 8.0, 4.0, st_h - 16.0, fill=st["stroke"], stroke="none", rx=2.0)
        canvas.text(bx + 11.0, st_y + st_h / 2.0, pick_text(btxt, lang), size=9.8, fill=st["text"], weight=700)

    leg_y = st_y + st_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# Exported Native Bilingual Registry (10 Vol.2 v3 SVG pairs)
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v2_01_sed_music_lalm.svg", build_v3_v2_01_sed_music_lalm),
    ("svg_v3_v2_02_dpi_asa_scene.svg", build_v3_v2_02_dpi_asa_scene),
    ("svg_v3_v2_03_emotion2vec_secap.svg", build_v3_v2_03_emotion2vec_secap),
    ("svg_v3_v2_04_6frontends_bbpe_kv.svg", build_v3_v2_04_6frontends_bbpe_kv),
    ("svg_v3_v2_05_tmrope_3d_interleaved.svg", build_v3_v2_05_tmrope_3d_interleaved),
    ("svg_v3_v2_06_moe_deltanet_memory.svg", build_v3_v2_06_moe_deltanet_memory),
    ("svg_v3_v2_07_qwen_omni_evolution.svg", build_v3_v2_07_qwen_omni_evolution),
    ("svg_v3_v2_08_thinker_15_landscape.svg", build_v3_v2_08_thinker_15_landscape),
    ("svg_v3_v2_09_reasoning_zoom_memory.svg", build_v3_v2_09_reasoning_zoom_memory),
    ("svg_v3_v2_10_audiosae_sarsteer_4steps.svg", build_v3_v2_10_audiosae_sarsteer_4steps),
]
