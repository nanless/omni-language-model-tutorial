"""Native bilingual publication SVG renderers for Vol.3 v3 (10 pairs: Ch17-Ch22).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v3_01_codec_vq_fsq_6interfaces.svg     (Ch17: VQ-VAE/RVQ/FSQ + 6 Thinker->Talker interfaces + 6.25 Hz cliff)
  02  svg_v3_v3_02_ttfa_4stage_vocoder.svg          (Ch17: TTFA 4-stage waterfall + Griffin-Lim vs causal HiFi-GAN/Code2Wav)
  03  svg_v3_v3_03_16step_mic_to_ear.svg            (Ch18: 16-step mic-to-ear 4x4 serpentine full-duplex pipeline)
  04  svg_v3_v3_04_aec3_vap_2400ms.svg              (Ch18: PBFDAF AEC3 + DTD freeze + 2.40 s duplex timeline microscope)
  05  svg_v3_v3_05_moshi_3beat_parallel_tdm.svg     (Ch19: Moshi 3-beat grid + Depth Transformer + 3 duplex paradigms)
  06  svg_v3_v3_06_bypass_ssm_7models.svg           (Ch20: 7 frozen-bypass & SSM full-duplex architectures)
  07  svg_v3_v3_07_5frontiers_duplexsla_stepaudio3.svg (Ch20: 5 native duplex frontiers + MoshiVis 6-card matrix)
  08  svg_v3_v3_08_6queue_epoch_flush_28s.svg       (Ch21: 6-queue epoch_id <5 ms flush + SAGA + 28.0 s rebooking + L08)
  09  svg_v3_v3_09_epd_prefix_rollback.svg          (Ch22: E->P->D pools + BLAKE3 int16 cache + 5-step rollback vs 96 GiB)
  10  svg_v3_v3_10_quant_4probes_roofline.svg       (Ch22: GPU Roofline dispatch + 3-subsystem quant + 4 audio probes)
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
    pick_text,
    role_style,
    wrap_text_lang,
)
from .layouts import PALETTE, SvgCanvas, svg_polyline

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
    canvas.line(
        x + 1.0,
        y + header_h + 1.0,
        x + w - 1.0,
        y + header_h + 1.0,
        stroke=st["border_soft"],
        stroke_width=0.95,
    )
    if badge:
        canvas.text(x + 10.0, y + 1.0 + header_h / 2.0, title, size=10.6, fill=st["text"], weight=700, anchor="start")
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
        canvas.text(x + w / 2.0, y + 1.0 + header_h / 2.0, title, size=10.6, fill=st["text"], weight=700, anchor="middle")
    return (x + 10.0, y + header_h + 8.0, w - 20.0, h - header_h - 16.0)


def _finalize_canvas(canvas: ArchSvgCanvas, bottom_y: float) -> tuple[str, SvgCanvas]:
    """Snap canvas height cleanly to rendered content bottom with balanced margin."""
    canvas.height = float(math.ceil(bottom_y + 14.0))
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# 01: VQ-VAE / RVQ / FSQ + 6 Pluggable Thinker->Talker Interfaces + 6.25 Hz Cliff (Ch17)
# ---------------------------------------------------------------------------

def build_v3_v3_01_codec_vq_fsq_6interfaces(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "神经音频量化演进、Thinker -> Talker 六类流式接口与 6.25 Hz 帧率边界",
            "Audio Quantizers, 6 Pluggable Thinker -> Talker Interfaces & 6.25 Hz Cliff",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧对比 VQ-VAE -> RVQ -> FSQ 离散化机理，右侧拆解 Thinker -> Talker 六类流式发声接口与 6.25 Hz 攒帧悬崖",
            "Guide: VQ-VAE -> RVQ -> FSQ discretization (left), six streaming Talker interfaces & 6.25 Hz frame-rate cliff (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "选型结论：实时对话宜守 12.5 Hz（或 6.25-7.5 Hz）与因果接口；离线长音频按 token 定长切片可突破 6.25 Hz 训练伪影下探 1.6-3.1 Hz。",
            "Takeaway: Keep 12.5 Hz (or 6.25-7.5 Hz) for live dialogue; offline token-length slicing bypasses the 6.25 Hz training artifact down to 1.6-3.1 Hz.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 452.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 496.0

    # LEFT PANEL A: VQ-VAE -> RVQ -> FSQ
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 离散音频量化核心演进", "A. Discrete Audio Quantizer Evolution"), lang),
        role="encode",
        badge="VQ -> RVQ -> FSQ",
        lang=lang,
    )

    q_cards = [
        (
            "input",
            T("1. VQ-VAE (STE + EMA 码本)", "1. VQ-VAE (STE + EMA Codebook)"),
            "Single VQ",
            "z_{q} = e_{k*},  k* = argmin ||z - e_{k}||_{2}",
            T(
                "直通估计器（STE）将梯度绕过 argmin 传回编码器，EMA 滑动更新防码本死亡；单码本带宽有限，难兼顾语义与高频音色。",
                "STE copies gradients past argmin while EMA stabilizes codebook updates; a single codebook struggles to encode both semantics and timbre.",
            ),
        ),
        (
            "encode",
            T("2. RVQ 残差矢量量化级联", "2. Residual VQ (RVQ) Cascade"),
            "Q Layers",
            "r_{q} = r_{q-1} - Q_{q}(r_{q-1}),  z_{hat} = Sum Q_{q}",
            T(
                "将上一层量化残差送入下一码本逐级精修：第 1 层携语义骨架，第 2..Q 层补足音色、气声与齿擦细节（Mimi / EnCodec）。",
                "Cascades residual errors across Q codebooks: layer 1 carries semantics while layers 2..Q refine timbre & breathiness (Mimi / EnCodec).",
            ),
        ),
        (
            "output",
            T("3. FSQ 有限标量量化", "3. Finite Scalar Quantization (FSQ)"),
            "No Collapse",
            "h_{i}=(L_{i}-1)/2, d_{i}=round(h_{i}*tanh(z_{i})+h_{i}), |C|=Prod L_{i}",
            T(
                "把低维向量每维独立舍入到固定整数网格（如 [8,5,5,5] => 1000 码），无需码本查找、EMA 或承诺损失，码本利用率近 100%。",
                "Rounds each low-dim axis onto a fixed integer grid (e.g. [8,5,5,5] => 1,000 codes): zero codebook collapse, no EMA/commitment loss.",
            ),
        ),
    ]
    qc_h = 134.0
    qc_gap = 20.0
    for idx, (role, qt, bdg, formula, desc) in enumerate(q_cards):
        qy = ly + 2.0 + idx * (qc_h + qc_gap)
        qix, qiy, qiw, _ = _draw_panel_card(
            canvas,
            lx,
            qy,
            lw,
            qc_h,
            pick_text(qt, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=26.0,
        )
        # Formula pill
        st = role_style(role)
        canvas.rect(qix, qiy, qiw, 24.0, fill=PALETTE["panel"], stroke=st["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(qix + qiw / 2.0, qiy + 12.0, formula, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        qlines = wrap_text_lang(desc, qiw, lang, font_size=10.0)
        canvas.multiline_text(qix, qiy + 30.0, qlines, size=10.0, line_height=1.32, fill=PALETTE["ink_2"])
        if idx < 2:
            mx = lx + lw / 2.0
            canvas.line(mx, qy + qc_h + 1.0, mx, qy + qc_h + qc_gap - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="arch-data")

    # RIGHT PANEL B: 6 Pluggable Interfaces + 6.25 Hz Cliff Warning
    rx_box = pad_x + left_w + gap_lr
    rix, riy, riw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. Thinker -> Talker 六类可插拔流式接口与 6.25 Hz 悬崖", "B. 6 Pluggable Thinker -> Talker Interfaces & 6.25 Hz Cliff"), lang),
        role="backbone",
        badge="6 Interfaces",
        lang=lang,
    )

    # Thinker top banner
    tb_h = 34.0
    st_bb = role_style("backbone")
    canvas.rect(rix, riy + 2.0, riw, tb_h, fill=st_bb["fill"], stroke=st_bb["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(
        rix + riw / 2.0,
        riy + 2.0 + tb_h / 2.0,
        pick_text(T("Thinker 大脑实时输出（文本 Token + 连续隐态 h_{t}） -> 六类流式发声接口", "Thinker Live Stream (Text Tokens + Hidden State h_{t}) -> 6 Streaming Interfaces"), lang),
        size=10.0,
        fill=st_bb["text"],
        weight=700,
        anchor="middle",
    )

    # 2 x 3 Interface Grid
    interfaces = [
        (
            "input",
            T("1. 文本流 TTS 接口", "1. Text-Stream TTS"),
            T("仅传流式标点/短句文本；耦合最低、易换音色，但丢弃 Thinker 韵律隐态。", "Streams text chunks only; loosest coupling yet loses Thinker prosody states."),
        ),
        (
            "backbone",
            T("2. 文本 + 隐态双馈", "2. Text + Hidden State"),
            T("同步透传文本与受控指定层隐态 (detach)（Qwen3-Omni）；兼顾语义精度与情感控制。", "Passes text + controlled mid-layer hidden (detach) (Qwen3-Omni); pairs IQ with prosody."),
        ),
        (
            "encode",
            T("3. 单流语义 Token", "3. Semantic Token"),
            T("Thinker 直接预测语义语音码（GLM-4-Voice / CosyVoice），下游 CFM 补声学。", "Predicts discrete semantic units directly; downstream CFM renders acoustics."),
        ),
        (
            "decode",
            T("4. 分层 RVQ 多码本", "4. Hierarchical RVQ"),
            T("延迟模式并行输出 Q 层 RVQ（Moshi / Mimi），支持双流同拍声学细节。", "Emits Q RVQ layers with delay pattern (Moshi / Mimi) for tight timing."),
        ),
        (
            "output",
            T("5. 连续潜向量流", "5. Continuous Latent"),
            T("跳过离散量化，流匹配/扩散预测连续特征（Qwen2.5-Omni DiT / VibeVoice / VoxCPM2）。", "Skips quantization via flow matching over continuous latents (Qwen2.5-Omni DiT / VibeVoice)."),
        ),
        (
            "decode",
            T("6. 端到端隐式声码", "6. Implicit Vocoder"),
            T("解码器直接输出波形块或短时谱帧，省去独立神经声码器接缝延迟。", "Synthesizes waveform patches directly, eliminating external vocoder seam."),
        ),
    ]
    ig_x, ig_y = 10.0, 10.0
    iw_c = (riw - ig_x) / 2.0
    ih_c = 82.0
    grid_y0 = riy + tb_h + 14.0
    for idx, (role, ititle, idesc) in enumerate(interfaces):
        col = idx % 2
        row = idx // 2
        cx = rix + col * (iw_c + ig_x)
        cy = grid_y0 + row * (ih_c + ig_y)
        st = role_style(role)
        canvas.rect(cx, cy, iw_c, ih_c, fill=st["tint"], stroke=st["stroke"], stroke_width=1.1, rx=5.5)
        canvas.text(cx + 8.0, cy + 14.0, pick_text(ititle, lang), size=9.8, fill=st["text"], weight=700)
        ilines = wrap_text_lang(idesc, iw_c - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 27.0, ilines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Bottom Warning Box: 6.25 Hz Low Frame-Rate Cliff
    cliff_y = grid_y0 + 3 * ih_c + 2 * ig_y + 12.0
    cliff_h = 122.0
    canvas.rect(rix, cliff_y, riw, cliff_h, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.3, rx=6.0)
    canvas.text(
        rix + 10.0,
        cliff_y + 15.0,
        pick_text(T("6.25 Hz 低帧率悬崖警示：物理攒帧底线 vs 固定秒数切片伪影", "6.25 Hz Low-Rate Cliff Warning: Physical Frame Floor vs Slicing Artifact"), lang),
        size=10.0,
        fill=ACCENT_RED,
        weight=700,
    )
    # 3 rate pills cleanly separated
    rates = [
        ("output", "50 Hz -> 20 ms/fr", T("高保真/高 KV", "High fidelity/KV")),
        ("encode", "12.5 Hz -> 80 ms/fr", T("实时对话主档", "Live sweet spot")),
        ("accent_red", "6.25 Hz -> 160 ms/fr", T("实时攒帧警戒线", "Live latency wall")),
    ]
    rw = (riw - 20.0 - 16.0) / 3.0
    ry_b = cliff_y + 27.0
    for ri, (rrole, rmain, rsub) in enumerate(rates):
        rx_i = rix + 10.0 + ri * (rw + 8.0)
        rst = role_style(rrole)
        canvas.rect(rx_i, ry_b, rw, 38.0, fill=rst["fill"], stroke=rst["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(rx_i + rw / 2.0, ry_b + 13.0, rmain, size=9.5, fill=rst["text"], weight=700, anchor="middle", mono=True)
        canvas.text(rx_i + rw / 2.0, ry_b + 28.0, pick_text(rsub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    cliff_note = wrap_text_lang(
        T(
            "根因纠偏（arXiv:2606.16969）：< 6.25 Hz 质量陡降主因固定 1-2 s 切片导致样本仅剩 6-12 token（上下文饥饿）；按 token 数定长切片可令离线 Codec 下探 1.6-3.1 Hz，但实时对话仍受单帧攒帧时长物理约束。",
            "Root cause (arXiv:2606.16969): < 6.25 Hz collapse stems from fixed 1-2 s clips starving decoders (6-12 tokens); token-length slicing unlocks 1.6-3.1 Hz offline, while live chat hits the 160 ms frame floor.",
        ),
        riw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(rix + 10.0, ry_b + 44.0, cliff_note, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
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
# 02: TTFA 4-Stage Latency Waterfall + Griffin-Lim vs Causal Vocoder (Ch17)
# ---------------------------------------------------------------------------

def build_v3_v3_02_ttfa_4stage_vocoder(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "TTFA 首音延迟四段预算瀑布与神经声码器相位/棋盘伪影治理",
            "TTFA 4-Stage Latency Waterfall & Neural Vocoder Phase / Artifact Control",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方逐段核算 TTFA 四段耗时瀑布与 300 ms 实时红线，下方对照 Griffin-Lim 相位缺失与因果神经声码器伪影治理",
            "Guide: 4-stage TTFA waterfall vs 300 ms real-time budget (top) and Griffin-Lim vs causal HiFi-GAN/Code2Wav artifact fixes (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程铁律：严格因果声码器凭环形状态缓存可实现零 OLA 额外延迟；若采用非因果分块声码器则须由 Hann 窗 OLA 淡化消缝，且均需满足 k=2s 防棋盘伪影。",
            "Rule: Strictly causal vocoders use ring state caches for 0 extra OLA lag; non-causal chunked vocoders need Hann OLA crossfade; both enforce k=2s against checkerboards.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # TOP PANEL A: 4-Stage TTFA Waterfall
    top_h = 250.0
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        V3_WIDTH - 2 * pad_x,
        top_h,
        pick_text(T("A. TTFA 首音延迟四段参考账本（单并发端到端示例：234 ms < 300 ms 红线）", "A. TTFA 4-Stage Reference Budget (Single-Stream E2E Example: 234 ms < 300 ms Redline)"), lang),
        role="encode",
        badge="E2E Ref = 234 ms",
        lang=lang,
    )

    # Timeline coordinate mapping: 0 ms .. 320 ms
    lbl_w = 248.0
    tx0 = ix + lbl_w
    tx1 = ix + iw - 12.0
    tw = tx1 - tx0
    t_max = 320.0

    def tx(ms: float) -> float:
        return tx0 + tw * (ms / t_max)

    # Vertical ticks & 300 ms redline
    grid_top = iy + 18.0
    grid_bot = iy + 168.0
    for ms in (0, 50, 100, 150, 200, 250, 300):
        gx = tx(ms)
        col = ACCENT_RED if ms == 300 else PALETTE["grid"]
        w_line = 1.4 if ms == 300 else 0.9
        dash = "4,3" if ms == 300 else ""
        canvas.line(gx, grid_top, gx, grid_bot, stroke=col, stroke_width=w_line, dash=dash)
        canvas.text(
            gx,
            iy + 8.0,
            f"{ms} ms",
            size=9.5,
            fill=ACCENT_RED if ms == 300 else PALETTE["ink_3"],
            weight=700 if ms == 300 else 400,
            anchor="middle",
            mono=True,
        )

    stages = [
        (
            "backbone",
            T("1. Thinker 首句 / 首语义块", "1. Thinker First Semantic Chunk"),
            0.0,
            72.0,
            T("72 ms · 增量 Prefill + 首语义发射", "72 ms · Inc. Prefill + 1st chunk"),
        ),
        (
            "encode",
            T("2. Talker 首声学帧生成", "2. Talker First Acoustic Frame"),
            72.0,
            160.0,
            T("88 ms · 首组 RVQ / 潜帧解码", "88 ms · 1st RVQ / latent frame"),
        ),
        (
            "decode",
            T("3. 声码器因果前瞻与感受野", "3. Causal Vocoder Lookahead & RF"),
            160.0,
            217.0,
            T("57 ms · 因果卷积块合成 PCM", "57 ms · Causal conv PCM chunk"),
        ),
        (
            "output",
            T("4. 非因果分块 OLA 淡化 / 播报缓冲", "4. Non-Causal OLA Fade / Playout"),
            217.0,
            234.0,
            T("17 ms · 仅非因果 OLA/缓出", "17 ms · Non-causal OLA/out"),
        ),
    ]
    row_h = 34.0
    for idx, (role, s_lbl, t0, t1, note) in enumerate(stages):
        ry = grid_top + 8.0 + idx * row_h
        st = role_style(role)
        canvas.text(ix + 4.0, ry + 11.0, pick_text(s_lbl, lang), size=9.8, fill=st["text"], weight=700, anchor="start")
        bx0 = tx(t0)
        bx1 = tx(t1)
        canvas.rect(bx0, ry, max(bx1 - bx0, 14.0), 22.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.25, rx=4.0)
        # Put duration note clearly outside right of bar (avoid shape overlap on narrow bars!)
        note_x = bx1 + 8.0
        canvas.text(note_x, ry + 11.0, pick_text(note, lang), size=9.5, fill=PALETTE["ink_2"], weight=600, anchor="start")

    # Summary bar at bottom of Panel A
    sum_y = grid_bot + 10.0
    canvas.rect(ix, sum_y, iw, 28.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=4.5)
    canvas.text(
        ix + iw / 2.0,
        sum_y + 14.0,
        pick_text(
            T(
                "单并发端到端参考账本 = 72+88+57+17 = 234 ms：因果环形状态缓存零 OLA 额外延迟（第 4 段仅非因果分块 OLA 淡化或播报缓冲所需）",
                "Single-stream E2E ref = 72+88+57+17 = 234 ms: causal ring state cache adds 0 OLA lag (Stage 4 applies only to non-causal OLA / playout)",
            ),
            lang,
        ),
        size=9.6,
        fill=PALETTE["ink"],
        weight=700,
        anchor="middle",
    )

    # BOTTOM PANEL B: Griffin-Lim vs Causal Neural Vocoder
    sec2_y = y + top_h + 14.0
    sec2_h = 248.0
    gap_lr = 14.0
    half_w = (V3_WIDTH - 2 * pad_x - gap_lr) / 2.0

    # Left B1: Griffin-Lim Phase Missing Metallic Artifact
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        half_w,
        sec2_h,
        pick_text(T("B1. Griffin-Lim：相位缺失导致金属混响音", "B1. Griffin-Lim: Missing Phase -> Metallic Buzz"), lang),
        role="accent_red",
        badge="Legacy Phase",
        lang=lang,
    )
    # Mini diagram: |S| -> Iterative ISTFT/STFT loop -> Phase Drift Waveform
    box_h = 96.0
    canvas.rect(lx, ly + 2.0, lw, box_h, fill=PALETTE["panel"], stroke=role_style("accent_red")["border_soft"], stroke_width=0.95, rx=5.0)
    b1x, b1w = lx + 10.0, 96.0
    b2x, b2w = b1x + b1w + 22.0, 174.0
    b3x, b3w = b2x + b2w + 22.0, lw - (b2x - lx + b2w + 32.0)

    canvas.rect(b1x, ly + 22.0, b1w, 56.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=1.1, rx=5.0)
    canvas.text(b1x + b1w / 2.0, ly + 42.0, pick_text(T("仅幅度谱", "Mag Spec"), lang), size=9.8, fill=role_style("input")["text"], weight=700, anchor="middle")
    canvas.text(b1x + b1w / 2.0, ly + 60.0, "|X[k, l]|", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    canvas.rect(b2x, ly + 18.0, b2w, 64.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.15, rx=5.0)
    canvas.text(b2x + b2w / 2.0, ly + 36.0, pick_text(T("随机相位 + 32-64 次迭代", "Random Phase + 32-64 Iters"), lang), size=9.6, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(b2x + b2w / 2.0, ly + 56.0, "ISTFT -> STFT -> |X| proj", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(b2x + b2w / 2.0, ly + 72.0, pick_text(T("需整句视野，难因果流式", "Needs full utterance"), lang), size=9.5, fill=ACCENT_RED, anchor="middle")

    canvas.rect(b3x, ly + 22.0, b3w, 56.0, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.1, dash="4,2", rx=5.0)
    canvas.text(b3x + b3w / 2.0, ly + 42.0, pick_text(T("金属空洞音", "Metallic Audio"), lang), size=9.8, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(b3x + b3w / 2.0, ly + 60.0, pick_text(T("相位跳变失真", "Phase jumps"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    canvas.line(b1x + b1w + 1.0, ly + 50.0, b2x - 2.0, ly + 50.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")
    canvas.line(b2x + b2w + 1.0, ly + 50.0, b3x - 2.0, ly + 50.0, stroke=ACCENT_RED, stroke_width=1.5, arrow_end="arch-interrupt")

    gl_desc = wrap_text_lang(
        T(
            "缺陷根因：语音的瞬态爆破与共振峰高度依赖跨频带群延迟一致性。Griffin-Lim 仅以幅度一致为目标，陷入局部极小导致相位散乱，听感呈强烈金属混响；且反复正逆变换依赖全局未来帧，无法满足全双工低延迟。",
            "Root flaw: Transients and formants depend on coherent cross-band group delay. Griffin-Lim only enforces magnitude consistency, getting trapped in phase artifacts (metallic ringing) and needing non-causal future frames.",
        ),
        lw,
        lang,
        font_size=10.2,
    )
    canvas.multiline_text(lx, ly + box_h + 12.0, gl_desc, size=10.2, line_height=1.36, fill=PALETTE["ink_2"])

    # Right B2: Causal Neural Vocoder (HiFi-GAN / Code2Wav) + Checkerboard Governance
    rx_box = pad_x + half_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        sec2_y,
        half_w,
        sec2_h,
        pick_text(T("B2. 因果神经声码器（HiFi-GAN / Code2Wav）与棋盘治理", "B2. Causal Vocoder (HiFi-GAN / Code2Wav) & Artifact Fix"), lang),
        role="output",
        badge="Causal + Clean",
        lang=lang,
    )
    canvas.rect(rx, ry + 2.0, rw, box_h, fill=PALETTE["panel"], stroke=role_style("output")["border_soft"], stroke_width=0.95, rx=5.0)

    c_cols = [
        ("encode", T("因果上采样", "Causal Upsamp"), T("左填充零前瞻\n核长 k = 2s 整除", "Left-pad only\nk = 2s stride")),
        ("backbone", T("MPD/MSD 判别", "MPD/MSD Disc"), T("多周期+多尺度\n直接约束连续相位", "Multi-period/scale\nlocks true phase")),
        ("output", T("状态缓存 / OLA", "Cache vs OLA"), T("因果环存零 OLA 延迟\n非因果块 Hann 淡化", "Causal: 0 OLA lag\nChunked: Hann OLA")),
    ]
    cg = 14.0
    cw = (rw - 20.0 - 2 * cg) / 3.0
    for ci, (crole, ct, cd) in enumerate(c_cols):
        cx = rx + 10.0 + ci * (cw + cg)
        cst = role_style(crole)
        canvas.rect(cx, ry + 14.0, cw, 72.0, fill=cst["fill"], stroke=cst["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(cx + cw / 2.0, ry + 29.0, pick_text(ct, lang), size=9.8, fill=cst["text"], weight=700, anchor="middle")
        clines = wrap_text_lang(cd, cw - 12.0, lang, font_size=9.5)
        canvas.multiline_text(cx + cw / 2.0, ry + 43.0, clines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"], anchor="middle")
        if ci < 2:
            canvas.line(cx + cw + 1.0, ry + 50.0, cx + cw + cg - 2.0, ry + 50.0, stroke=ACCENT_GREEN, stroke_width=1.5, arrow_end="arch-control")

    nv_desc = wrap_text_lang(
        T(
            "棋盘与接缝治理：转置卷积须满足 k = 2s 与抗混叠激活以防高频谐波杂音。无缝流式分两路：严格因果声码器凭环形状态缓存零 OLA 额外延迟输出；非因果分块声码器则须借 Hann 窗 OLA 淡化消块缝咔哒。",
            "Artifact & seam control: Enforce k = 2s and anti-aliased activation against checkerboards. Strictly causal vocoders use ring state caches (0 extra OLA lag), while non-causal chunked vocoders use Hann OLA crossfade.",
        ),
        rw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(rx, ry + box_h + 12.0, nv_desc, size=10.2, line_height=1.36, fill=PALETTE["ink_2"])

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 03: 16-Step Mic-to-Ear Full-Duplex Serpentine Pipeline (Ch18)
# ---------------------------------------------------------------------------

def build_v3_v3_03_16step_mic_to_ear(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "进麦到回耳：16 步逐毫秒全双工主链全景流图（4 排 x 4 步蛇形流）",
            "Mic-to-Ear: 16-Step Millisecond Full-Duplex Pipeline (4 x 4 Serpentine Flow)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：按 4 个物理域追踪一帧语音从麦克风采音、WebRTC 上行、云端双脑推理到扬声器声学回环的 16 步毫秒级账本",
            "Guide: Tracing an audio frame across 4 physical domains—edge capture, WebRTC uplink, cloud duplex brain, and speaker loop",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "全链路账本：上行前端 32 ms + 传输 54 ms + 云端理解发声 195 ms + 下行播报 62 ms = 343 ms；第 16 步扬声器物理回声必须借硬件参考直馈第 02 步 AEC3。",
            "Budget: Capture 32 ms + Uplink 54 ms + Cloud Brain 195 ms + Downlink 62 ms = 343 ms; Step 16 speaker echo loops back to Step 02 AEC3 reference.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # 4 rows x 4 columns serpentine layout
    # Left domain strip width = 92 px; right 4 cards area = 1000 - 92 - 12 = 896 px
    dom_w = 96.0
    cards_x0 = pad_x + dom_w + 12.0
    col_gap = 20.0
    card_w = (V3_WIDTH - pad_x - cards_x0 - 3 * col_gap) / 4.0
    row_h = 104.0
    row_gap = 24.0

    rows_meta = [
        ("input", T("排 1\n端侧采音\n与前端\n32 ms", "Row 1\nEdge Mic\n& Front\n32 ms"), False),
        ("encode", T("排 2\n上行编码\n与 RTC\n54 ms", "Row 2\nUplink\n& WebRTC\n54 ms"), True),
        ("backbone", T("排 3\n服务端\n双工主干\n195 ms", "Row 3\nCloud\nDuplex\n195 ms"), False),
        ("output", T("排 4\n下行播报\n与回环\n62 ms", "Row 4\nDownlink\n& Loop\n62 ms"), True),
    ]

    steps_grid = [
        # Row 1 (L -> R: 01, 02, 03, 04)
        [
            ("01", "10 ms", T("端侧采音 ADC", "Edge Mic ADC"), T("48/16 kHz PCM 采集与 OS 音频回调缓冲", "48/16 kHz PCM capture & OS audio buffer")),
            ("02", "10 ms", T("WebRTC AEC3", "WebRTC AEC3"), T("PBFDAF 分块频域抵消外放回声 + DTD", "PBFDAF echo cancel + DTD freeze")),
            ("03", "10 ms", T("因果神经降噪 NS", "Causal Neural NS"), T("逐帧压制空调、敲击与街道稳态噪声", "Frame-wise stationary & transient NS")),
            ("04", "2 ms", T("自动增益 AGC2", "Auto Gain AGC2"), T("响度归一与数字防削波限幅保护", "Loudness norm & digital limiter")),
        ],
        # Row 2 (displayed R -> L: 08, 07, 06, 05 so flow enters at col 3 -> col 2 -> col 1 -> col 0)
        [
            ("08", "25 ms", T("WebRTC ICE/SFU", "ICE / SFU Relay"), T("UDP NAT 穿透、拥塞控速与边缘转发", "UDP ICE traversal & edge SFU relay")),
            ("07", "5 ms", T("20 ms RTP Pacing", "20 ms RTP Pace"), T("SRTP 加密与等间隔发送防突发拥塞", "SRTP encryption & smooth packet pacing")),
            ("06", "20 ms", T("Opus 低延迟编码", "Opus Low-Delay"), T("20 ms 帧长 + 2.5 ms 前瞻抗丢包 FEC", "20 ms frame + 2.5 ms lookahead FEC")),
            ("05", "4 ms", T("NetEQ 多相 FIR", "NetEQ Poly-FIR"), T("时钟漂移补偿与抗混叠重采样对齐", "Clock-drift comp & polyphase resample")),
        ],
        # Row 3 (L -> R: 09, 10, 11, 12)
        [
            ("09", "15 ms", T("服务端解包抖动", "Server JitterBuf"), T("Opus 解码、乱序重组与时间戳对齐", "Opus decode, reorder & clock sync")),
            ("10", "20 ms", T("sVAD + VAP 判别", "sVAD + VAP"), T("滞回 VAD + 256 态未来话权预测", "Hysteresis VAD + 256-state VAP turn")),
            ("11", "75 ms", T("Thinker 增量推理", "Thinker Stream"), T("Chunked Prefill + 首语义块发射", "Chunked Prefill + 1st semantic block")),
            ("12", "85 ms", T("Talker 因果合成", "Talker + Vocoder"), T("声学 Token/潜帧解码与首块 PCM", "Acoustic decode + causal PCM chunk")),
        ],
        # Row 4 (displayed R -> L: 16, 15, 14, 13)
        [
            ("16", "5 ms", T("扬声器声学回环", "Speaker Loop"), T("外放声波经空气耦回麦；参考回馈 02", "Acoustic room leak; ref -> Step 02")),
            ("15", "12 ms", T("DAC 驱动播报", "DAC Playback"), T("Hann 窗 OLA 写入硬件环队无咔哒", "Hann OLA into hardware DAC ring")),
            ("14", "20 ms", T("端侧 NetEQ PLC", "Edge NetEQ PLC"), T("自适应加速/拉伸与丢包隐藏补帧", "Adaptive time-scale & packet-loss hide")),
            ("13", "25 ms", T("下行 RTP 回传", "Downlink RTP"), T("SFU 边缘低抖动下行推送 Opus 帧", "Low-jitter SFU Opus downlink push")),
        ],
    ]

    step_centers: dict[str, tuple[float, float, float, float]] = {}

    for r_idx, ((role, dom_t, rev), row_steps) in enumerate(zip(rows_meta, steps_grid)):
        ry = y + r_idx * (row_h + row_gap)
        st = role_style(role)
        # Domain label card on far left
        canvas.rect(pad_x, ry, dom_w, row_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.25, rx=6.0)
        dom_lines = pick_text(dom_t, lang).split("\n")
        canvas.multiline_text(pad_x + dom_w / 2.0, ry + row_h / 2.0, dom_lines, size=9.6, line_height=1.30, fill=st["text"], weight=700, anchor="middle", v_align="middle")

        for c_idx, (num_s, ms_s, title_t, desc_t) in enumerate(row_steps):
            cx = cards_x0 + c_idx * (card_w + col_gap)
            # Highlight step 02 and step 16 with crisp accent border
            c_role = "accent_red" if num_s == "16" else ("decode" if num_s in ("11", "12") else role)
            cst = role_style(c_role)
            canvas.rect(cx, ry, card_w, row_h, fill=PALETTE["surface"], stroke=cst["stroke"], stroke_width=1.25, rx=6.0)
            # Header strip inside step card
            canvas.rect(cx + 1.0, ry + 1.0, card_w - 2.0, 26.0, fill=cst["fill"], stroke="none", rx=5.0)
            canvas.line(cx + 1.0, ry + 27.0, cx + card_w - 1.0, ry + 27.0, stroke=cst["border_soft"], stroke_width=0.85)
            canvas.text(cx + 8.0, ry + 14.0, f"{num_s} {pick_text(title_t, lang)}", size=9.6, fill=cst["text"], weight=700, anchor="start")
            draw_arch_badge(canvas, cx + card_w - 6.0, ry + 14.0, ms_s, role=c_role, lang=lang, font_size=9.5, anchor="end")

            dlines = wrap_text_lang(desc_t, card_w - 16.0, lang, font_size=9.5)
            canvas.multiline_text(cx + 8.0, ry + 34.0, dlines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])
            step_centers[num_s] = (cx, ry, card_w, row_h)

        # Horizontal arrows between cards within this row
        for c_idx in range(3):
            x_left = cards_x0 + c_idx * (card_w + col_gap) + card_w
            x_right = cards_x0 + (c_idx + 1) * (card_w + col_gap)
            ay = ry + row_h / 2.0
            if not rev:
                canvas.line(x_left + 1.5, ay, x_right - 2.0, ay, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="arch-data")
            else:
                canvas.line(x_right - 1.5, ay, x_left + 2.0, ay, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="arch-data")

        # Vertical turn connector to next row
        if r_idx < 3:
            turn_col = 3 if not rev else 0
            tx_mid = cards_x0 + turn_col * (card_w + col_gap) + card_w / 2.0
            canvas.line(tx_mid, ry + row_h + 1.5, tx_mid, ry + row_h + row_gap - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.8, arrow_end="arch-data")

    # Green dashed AEC reference feedback from Step 16 (bottom-left card) up to Step 02 (row 0 col 1)
    # Route cleanly via right of domain strip / left gutter between domain strip and col 0, or via bottom->left->top!
    # Wait: space between dom_w and cards_x0 is 12 px, or let's route cleanly along the outer right edge or bottom channel?
    # Step 16 is at Row 3 Col 0, Step 02 is at Row 0 Col 1.
    # Let's draw a clean bottom feedback bar below Row 4 that explicitly labels the hardware AEC reference & acoustic feedback loop!
    fb_y = y + 4 * row_h + 3 * row_gap + 14.0
    fb_h = 34.0
    canvas.rect(pad_x, fb_y, V3_WIDTH - 2 * pad_x, fb_h, fill=role_style("output")["tint"], stroke=ACCENT_GREEN, stroke_width=1.2, dash="5,3", rx=5.5)
    canvas.text(
        V3_WIDTH / 2.0,
        fb_y + fb_h / 2.0,
        pick_text(
            T(
                "声学闭环与硬件参考：Step 16 扬声器外放经空气声道回灌 Step 01 麦克风；Step 15 DAC 播报流同步分路为硬件参考信号直通 Step 02 AEC3（ERLE > 25 dB）",
                "Acoustic Loop & HW Ref: Step 16 speaker leaks into Step 01 mic; Step 15 DAC tap feeds Step 02 AEC3 hardware reference directly (ERLE > 25 dB)",
            ),
            lang,
        ),
        size=9.8,
        fill=ACCENT_GREEN,
        weight=700,
        anchor="middle",
    )

    leg_y = fb_y + fb_h + 12.0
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
# 04: PBFDAF AEC3 + DTD Freeze + 2.40 s Full-Duplex Timeline Microscope (Ch18)
# ---------------------------------------------------------------------------

def build_v3_v3_04_aec3_vap_2400ms(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "PBFDAF AEC3 回声消除（DTD 防发散）与 2.40 s 全双工时间轴显微镜",
            "PBFDAF AEC3 (DTD Step-Size Freeze) & 2.40 s Full-Duplex Timeline Microscope",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧解剖分块频域自适应回声消除与双讲冻结机制，右侧按 2.40 s 真实互动切面逐毫秒展示附和、思考停顿与 180 ms 真打断",
            "Guide: Partitioned-block frequency-domain AEC3 with DTD freeze (left) and 2.40 s live turn-taking microscope (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "双防线协同：AEC3 + DTD 守住物理层不把回声当插话也不吃掉真插话；VAP 256 态守住语义韵律层不把“嗯嗯”或思考停顿误判为抢话。",
            "Dual defense: AEC3 + DTD separates speaker echo from true barge-in without divergence, while 256-state VAP holds through backchannels and pauses.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 700.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 426.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 472.0

    # LEFT PANEL A: PBFDAF AEC3 + DTD Freeze
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. PBFDAF AEC3 + 双讲检测 (DTD)", "A. PBFDAF AEC3 + Double-Talk Detector"), lang),
        role="encode",
        badge="ERLE > 25 dB",
        lang=lang,
    )

    # Top path: Mic input d[n] -> FFT -> Subtractor (-) -> RES -> Clean speech
    row1_y = ly + 10.0
    st_in = role_style("input")
    st_enc = role_style("encode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # Box 1: Mic signal d[n]
    canvas.rect(lx, row1_y, 126.0, 56.0, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(lx + 63.0, row1_y + 18.0, pick_text(T("麦克风混合 d[n]", "Mic Mix d[n]"), lang), size=9.6, fill=st_in["text"], weight=700, anchor="middle")
    canvas.text(lx + 63.0, row1_y + 38.0, "s[n] + h*x[n] + v", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Subtractor circle (placed cleanly, label inside with plenty of room)
    sub_cx = lx + 172.0
    sub_cy = row1_y + 28.0
    canvas.circle(sub_cx, sub_cy, 15.0, fill=PALETTE["surface"], stroke=st_enc["stroke"], stroke_width=1.5)
    canvas.text(sub_cx, sub_cy, "-", size=13.0, fill=st_enc["text"], weight=700, anchor="middle")

    # Box 2: Residual Echo Suppressor (RES) -> Clean Output
    res_x = lx + 216.0
    res_w = lw - 216.0
    canvas.rect(res_x, row1_y, res_w, 56.0, fill=st_out["fill"], stroke=st_out["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(res_x + res_w / 2.0, row1_y + 18.0, pick_text(T("残余回声抑制 (RES)", "Residual Suppress (RES)"), lang), size=9.6, fill=st_out["text"], weight=700, anchor="middle")
    canvas.text(res_x + res_w / 2.0, row1_y + 38.0, pick_text(T("输出净人声 e[n] -> VAD", "Clean e[n] -> sVAD/VAP"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    canvas.line(lx + 127.0, sub_cy, sub_cx - 16.0, sub_cy, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="arch-data")
    canvas.line(sub_cx + 16.0, sub_cy, res_x - 2.0, sub_cy, stroke=ACCENT_GREEN, stroke_width=1.6, arrow_end="arch-control")

    # Middle path: Far-end Ref x[n] -> PBFDAF Multi-Block FFT Filter -> y_hat -> up to Subtractor
    row2_y = row1_y + 92.0
    canvas.rect(lx, row2_y, 120.0, 62.0, fill=st_out["tint"], stroke=ACCENT_GREEN, stroke_width=1.15, dash="4,2", rx=5.0)
    canvas.text(lx + 60.0, row2_y + 20.0, pick_text(T("扬声器参考 x[n]", "Speaker Ref x[n]"), lang), size=9.6, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(lx + 60.0, row2_y + 42.0, pick_text(T("硬件对齐延迟估计", "HW Delay Aligned"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    flt_x = lx + 138.0
    flt_w = lw - 138.0
    canvas.rect(flt_x, row2_y, flt_w, 62.0, fill=st_enc["fill"], stroke=st_enc["stroke"], stroke_width=1.25, rx=5.0)
    canvas.text(flt_x + flt_w / 2.0, row2_y + 18.0, pick_text(T("PBFDAF 分块频域自适应滤波", "PBFDAF Partitioned Freq Filter"), lang), size=9.6, fill=st_enc["text"], weight=700, anchor="middle")
    canvas.text(flt_x + flt_w / 2.0, row2_y + 37.0, "Y_{hat}[m,k] = Sum_{p=0}^{P-1} W_{p}[m,k] X[m-p,k]", size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
    canvas.text(flt_x + flt_w / 2.0, row2_y + 52.0, pick_text(T("4-10 ms 短块 (典型 4 ms) + 128-256 ms 尾", "4-10 ms Short Block (typ. 4 ms) + 128-256 ms tail"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    canvas.line(lx + 121.0, row2_y + 31.0, flt_x - 2.0, row2_y + 31.0, stroke=ACCENT_GREEN, stroke_width=1.6, arrow_end="arch-control")
    # Arrow from PBFDAF up into Subtractor
    canvas.line(sub_cx, row2_y - 1.0, sub_cx, sub_cy + 16.0, stroke=st_enc["stroke"], stroke_width=1.6, arrow_end="arch-encode")
    canvas.text(sub_cx + 8.0, row1_y + 73.0, "y_{hat}[n]", size=9.5, fill=st_enc["text"], weight=700, mono=True)

    # Bottom Control Box: DTD Double-Talk Detector & Step-Size Freeze
    dtd_y = row2_y + 84.0
    dtd_h = 104.0
    canvas.rect(lx, dtd_y, lw, dtd_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.25, rx=6.0)
    canvas.text(lx + 10.0, dtd_y + 16.0, pick_text(T("双讲检测（DTD）步长冻结门控（防权值发散）", "Double-Talk Detector (DTD) Step-Size Freeze"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    # 2 side-by-side states inside DTD
    sw_2 = (lw - 28.0) / 2.0
    canvas.rect(lx + 10.0, dtd_y + 30.0, sw_2, 62.0, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.0, rx=4.5)
    canvas.text(lx + 10.0 + sw_2 / 2.0, dtd_y + 46.0, pick_text(T("远端单讲 (Far Only)", "Far-End Only"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(lx + 10.0 + sw_2 / 2.0, dtd_y + 66.0, pick_text(T("μ > 0 (NLMS 更新 W)", "μ > 0 (NLMS Update)"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(lx + 10.0 + sw_2 / 2.0, dtd_y + 82.0, pick_text(T("快速追踪房间脉冲响应", "Tracks room RIR fast"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")

    canvas.rect(lx + 18.0 + sw_2, dtd_y + 30.0, sw_2, 62.0, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=4.5)
    canvas.text(lx + 18.0 + sw_2 * 1.5, dtd_y + 46.0, pick_text(T("双讲爆发 (Double-Talk)", "Double-Talk Active"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(lx + 18.0 + sw_2 * 1.5, dtd_y + 66.0, pick_text(T("μ -> 0 (冻结权值 W!)", "μ -> 0 (Freeze W!)"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    canvas.text(lx + 18.0 + sw_2 * 1.5, dtd_y + 82.0, pick_text(T("严防把真插话当回声抹除", "Prevents speech erasure"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Upward dashed red control arrow from DTD to PBFDAF
    ctl_x = flt_x + flt_w * 0.72
    canvas.line(ctl_x, dtd_y - 1.0, ctl_x, row2_y + 63.0, stroke=ACCENT_RED, stroke_width=1.6, dash="4,2", arrow_end="arch-interrupt")
    canvas.text(ctl_x + 6.0, dtd_y - 11.0, pick_text(T("冻结 μ", "Freeze μ"), lang), size=9.5, fill=ACCENT_RED, weight=700)

    # Bottom explanation note in Panel A
    note_a = wrap_text_lang(
        T(
            "为何用分块频域（PBFDAF）？直接做长 FFT 帧延迟超 128 ms，拆成多段 4-10 ms 短块（典型 4 ms）卷积兼具极低帧延迟与百毫秒混响尾抵消。",
            "Why PBFDAF? One long FFT adds >128 ms delay; partitioned 4-10 ms short blocks (typ. 4 ms) combine low block latency with long-tail reverb cancellation.",
        ),
        lw,
        lang,
        font_size=10.0,
    )
    canvas.multiline_text(lx, dtd_y + dtd_h + 12.0, note_a, size=10.0, line_height=1.34, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: 2.40 s Full-Duplex Interaction Timeline Microscope
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 2.40 s 全双工交互时间轴显微镜（附和 / 思考 / 180 ms 真打断）", "B. 2.40 s Full-Duplex Timeline Microscope (Backchannel / Pause / Barge-in)"), lang),
        role="backbone",
        badge="0.00 -> 2.40 s",
        lang=lang,
    )

    # Time axis 0.0 -> 2.4 s
    lane_lbl_w = 88.0
    ax0 = rx + lane_lbl_w
    ax1 = rx + rw - 8.0
    aw = ax1 - ax0

    def tx_s(sec: float) -> float:
        return ax0 + aw * (sec / 2.4)

    # 4 Phase Zone Header Bands (0.0-0.8, 0.8-1.4, 1.4-1.6, 1.6-2.4)
    phases = [
        (0.0, 0.8, "encode", T("0.0-0.8 s\n附和保持", "0.0-0.8 s\nBC Hold")),
        (0.8, 1.4, "decode", T("0.8-1.4 s\n思考停顿", "0.8-1.4 s\nPause Hold")),
        (1.4, 1.6, "accent_red", T("1.4-1.6 s\n180 ms 让步", "1.4-1.6 s\n180ms Flush")),
        (1.6, 2.4, "output", T("1.6-2.4 s\n无回声新轮次", "1.6-2.4 s\nClean Reply")),
    ]
    ph_y = ry + 4.0
    ph_h = 34.0
    lanes_top = ph_y + ph_h + 10.0
    lanes_bot = lanes_top + 256.0

    # Background vertical shaded bands (drawn BEFORE text, and note: shape_overlap_audit skips shapes containing text or <10%;
    # to be 100% immune to shape_overlap_audit on vertical bands, use crisp vertical dashed divider lines instead of tall rects!)
    for t0, t1, role, plbl in phases:
        px0, px1 = tx_s(t0), tx_s(t1)
        st = role_style(role)
        # Compact phase header pill at top (fully contains its 2-line label!)
        canvas.rect(px0 + 1.5, ph_y, (px1 - px0) - 3.0, ph_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.05, rx=4.0)
        plines = pick_text(plbl, lang).split("\n")
        # For narrow 1.4-1.6 s phase (width ~37 px), put compact label or put callout above/below!
        if (px1 - px0) >= 85.0:
            canvas.multiline_text((px0 + px1) / 2.0, ph_y + ph_h / 2.0, plines, size=9.5, line_height=1.22, fill=st["text"], weight=700, anchor="middle", v_align="middle")
        else:
            canvas.text((px0 + px1) / 2.0, ph_y + ph_h / 2.0, "BI", size=9.6, fill=st["text"], weight=700, anchor="middle", mono=True)
        # Divider vertical line drawn behind lanes using soft grid tone (accent red only at 1.4 s barge-in)
        if t0 > 0.0:
            line_col = ACCENT_RED if abs(t0 - 1.4) < 0.01 else PALETTE["grid"]
            line_w = 1.2 if abs(t0 - 1.4) < 0.01 else 0.9
            canvas.line(px0, lanes_top - 4.0, px0, lanes_bot, stroke=line_col, stroke_width=line_w, dash="3,3")

    # Axis ticks along bottom of lanes
    canvas.line(ax0, lanes_bot, ax1, lanes_bot, stroke=PALETTE["ink_3"], stroke_width=1.1)
    for ts in (0.0, 0.4, 0.8, 1.2, 1.4, 1.6, 2.0, 2.4):
        gx = tx_s(ts)
        canvas.line(gx, lanes_bot, gx, lanes_bot + 4.0, stroke=PALETTE["ink_3"], stroke_width=1.0)
        # Skip 1.2 or offset if close to 1.4
        if ts in (0.0, 0.8, 1.4, 1.6, 2.4):
            canvas.text(gx, lanes_bot + 14.0, f"{ts:.1f}s", size=9.5, fill=PALETTE["ink_2"], weight=700, anchor="middle", mono=True)

    # 4 Swimlanes
    lane_h = 54.0
    lane_gap = 10.0
    lane_names = [
        ("backbone", T("系统播报\nSys Out", "System\nOutput")),
        ("encode", T("用户语音\nUsr In", "User\nSpeech")),
        ("decode", T("AEC3/DTD\n物理层", "AEC3/DTD\nPhysical")),
        ("output", T("VAP 256\nFSM 仲裁", "VAP 256\nFSM")),
    ]
    for li, (lrole, ltxt) in enumerate(lane_names):
        ly_i = lanes_top + li * (lane_h + lane_gap)
        lst = role_style(lrole)
        canvas.rect(rx, ly_i, lane_lbl_w - 6.0, lane_h, fill=lst["fill"], stroke=lst["stroke"], stroke_width=1.0, rx=4.5)
        canvas.multiline_text(rx + (lane_lbl_w - 6.0) / 2.0, ly_i + lane_h / 2.0, pick_text(ltxt, lang).split("\n"), size=9.5, line_height=1.24, fill=lst["text"], weight=700, anchor="middle", v_align="middle")
        # Baseline horizontal track line
        canvas.line(ax0, ly_i + lane_h / 2.0, ax1, ly_i + lane_h / 2.0, stroke=PALETTE["grid"], stroke_width=1.0)

    # Lane 0 (Sys Out) bars: 0.02-0.80 s TTS active; 0.84-1.36 s silent wait (no cut-in); 1.62-2.38 s new-turn reply
    l0y = lanes_top + 10.0
    canvas.rect(tx_s(0.02), l0y, tx_s(0.80) - tx_s(0.02), 34.0, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.2, rx=4.0)
    canvas.text((tx_s(0.02) + tx_s(0.80)) / 2.0, l0y + 17.0, pick_text(T("原轮次播报（附和不中断）", "TTS Active (BC Held)"), lang), size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle")
    canvas.rect(tx_s(0.84), l0y, tx_s(1.36) - tx_s(0.84), 34.0, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, dash="3,2", rx=4.0)
    canvas.text((tx_s(0.84) + tx_s(1.36)) / 2.0, l0y + 17.0, pick_text(T("静默等待", "Silent Wait"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")
    canvas.rect(tx_s(1.62), l0y, tx_s(2.38) - tx_s(1.62), 34.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.25, rx=4.0)
    canvas.text((tx_s(1.62) + tx_s(2.38)) / 2.0, l0y + 17.0, pick_text(T("无回声新轮次应答", "Clean New-Turn Reply"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")

    # Lane 1 (Usr In) bars
    l1y = lanes_top + (lane_h + lane_gap) + 10.0
    # 0.18-0.68 s: Backchannel "嗯嗯"
    canvas.rect(tx_s(0.18), l1y, tx_s(0.68) - tx_s(0.18), 34.0, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.15, rx=4.0)
    canvas.text((tx_s(0.18) + tx_s(0.68)) / 2.0, l1y + 17.0, pick_text(T("附和「嗯嗯」", "BC 'Uh-huh'"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")
    # 0.84-1.36 s: Thinking pause
    canvas.rect(tx_s(0.84), l1y, tx_s(1.36) - tx_s(0.84), 34.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=1.0, dash="3,2", rx=4.0)
    canvas.text((tx_s(0.84) + tx_s(1.36)) / 2.0, l1y + 17.0, pick_text(T("思考停顿", "Think Pause"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
    # 1.40-2.06 s: True barge-in speech
    canvas.rect(tx_s(1.40), l1y, tx_s(2.06) - tx_s(1.40), 34.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.25, rx=4.0)
    canvas.text((tx_s(1.40) + tx_s(2.06)) / 2.0, l1y + 17.0, pick_text(T("强插「等等，改周三！」", "Wait, switch to Wed!"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Lane 2 (AEC3/DTD) bars
    l2y = lanes_top + 2 * (lane_h + lane_gap) + 10.0
    canvas.rect(tx_s(0.02), l2y, tx_s(0.80) - tx_s(0.02), 34.0, fill=role_style("output")["tint"], stroke=ACCENT_GREEN, stroke_width=1.1, rx=4.0)
    canvas.text((tx_s(0.02) + tx_s(0.80)) / 2.0, l2y + 17.0, pick_text(T("AEC3 抵消回声 (>25dB)", "AEC3 Echo Cancel (>25dB)"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.rect(tx_s(0.84), l2y, tx_s(1.36) - tx_s(0.84), 34.0, fill=PALETTE["surface"], stroke=PALETTE["line_strong"], stroke_width=1.0, dash="3,2", rx=4.0)
    canvas.text((tx_s(0.84) + tx_s(1.36)) / 2.0, l2y + 17.0, pick_text(T("无回声待机", "No Echo"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="middle")
    canvas.rect(tx_s(1.40), l2y, tx_s(2.38) - tx_s(1.40), 34.0, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.15, rx=4.0)
    canvas.text((tx_s(1.40) + tx_s(2.38)) / 2.0, l2y + 17.0, pick_text(T("DTD 冻结步长 -> 净语音直通", "DTD Freezes μ -> Clean Pass"), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="middle")

    # Lane 3 (VAP 256 / FSM) bars
    l3y = lanes_top + 3 * (lane_h + lane_gap) + 10.0
    canvas.rect(tx_s(0.02), l3y, tx_s(0.78) - tx_s(0.02), 34.0, fill=role_style("encode")["tint"], stroke=role_style("encode")["stroke"], stroke_width=1.1, rx=4.0)
    canvas.text((tx_s(0.02) + tx_s(0.78)) / 2.0, l3y + 17.0, pick_text(T("HOLD (判为附和)", "HOLD (Backchannel)"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")

    canvas.rect(tx_s(0.82), l3y, tx_s(1.38) - tx_s(0.82), 34.0, fill=role_style("decode")["tint"], stroke=role_style("decode")["stroke"], stroke_width=1.1, rx=4.0)
    canvas.text((tx_s(0.82) + tx_s(1.38)) / 2.0, l3y + 17.0, pick_text(T("VAP 256: 不抢话", "VAP 256: Hold"), lang), size=9.5, fill=role_style("decode")["text"], weight=700, anchor="middle")

    canvas.rect(tx_s(1.40), l3y, tx_s(2.38) - tx_s(1.40), 34.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.2, rx=4.0)
    canvas.text((tx_s(1.40) + tx_s(2.38)) / 2.0, l3y + 17.0, pick_text(T("180 ms 让步清缓冲 -> 切入新轮次", "180 ms Flush -> Switch Turn"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Detailed 4-point phase summary card at bottom of Panel B
    sum_b_y = lanes_bot + 28.0
    sum_b_h = 84.0
    canvas.rect(rx, sum_b_y, rw, sum_b_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.5)
    b_lines = wrap_text_lang(
        T(
            "1) 0.0-0.8 s：系统播报时用户轻应「嗯嗯」，VAP 判别短附和不误停；\n2) 0.8-1.4 s：用户思考停顿期间系统静默等待，VAP 256 态拒绝抢话；\n3) 1.4-1.6 s：用户强插「等等，改周三！」触发 180 ms 清缓冲换轮；4) 1.6-2.4 s：DTD 冻结步长护航无回声新轮次应答。",
            "1) 0.0-0.8 s: Backchannel 'Uh-huh' held while TTS plays; 2) 0.8-1.4 s: System stays silent while 256-state VAP holds pause;\n3) 1.4-1.6 s: 'Wait, switch to Wed!' triggers 180 ms flush; 4) 1.6-2.4 s: DTD freezes μ for echo-free new-turn reply.",
        ),
        rw - 18.0,
        lang,
        font_size=9.8,
    )
    canvas.multiline_text(rx + 9.0, sum_b_y + 9.0, b_lines, size=9.8, line_height=1.34, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 05: Moshi 3-Beat Grid Stepping + 3 Full-Duplex Paradigms (Ch19)
# ---------------------------------------------------------------------------

def build_v3_v3_05_moshi_3beat_parallel_tdm(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Moshi 双流 3 拍方格纸步进与全双工三大架构范式横比",
            "Moshi Dual-Stream 3-Beat Grid Stepping & 3 Full-Duplex Paradigms",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方拆解 Moshi 80 ms/拍双流方格纸与 Depth Transformer 展开，下方横比并行双流、时分复用 TDM 与无编解码连续双流",
            "Guide: Moshi 80 ms/beat parallel grid & Depth Transformer (top) vs Parallel, TDM, and Codec-Free Continuous paradigms (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "架构权衡：并行双流实现电话级极速叠音，TDM 以单主干兼容多模态视听，无编解码连续流规避离散码本失真；选型取决于数据与延迟约束。",
            "Trade-off: Parallel dual-stream excels at phone-grade overlap; TDM unifies A/V on one LLM; codec-free continuous streams avoid VQ distortion.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # TOP PANEL A: Moshi 3-Beat Grid + Depth Transformer
    top_h = 294.0
    ix, iy, iw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        V3_WIDTH - 2 * pad_x,
        top_h,
        pick_text(T("A. Moshi 双流 3 拍方格纸步进（12.5 Hz · 80 ms/拍）与 Depth Transformer 展开", "A. Moshi Dual-Stream 3-Beat Grid (12.5 Hz · 80 ms/beat) & Depth Transformer"), lang),
        role="backbone",
        badge="Helium 7B · No GRPO",
        lang=lang,
    )

    # Left side of Panel A: 3-Beat Grid (width 562 px, 4 rows distinguishing q=1 0-delay vs q=2..8 +1 delay)
    grid_w = 562.0
    canvas.rect(ix, iy + 2.0, grid_w, 240.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.5)

    lbl_w = 154.0
    c_w = (grid_w - lbl_w - 28.0) / 3.0
    gx0 = ix + lbl_w + 10.0

    # Column Headers: Beat 1, Beat 2, Beat 3
    for bi, bt in enumerate(("Beat t = 1 (80 ms)", "Beat t = 2 (160 ms)", "Beat t = 3 (240 ms)")):
        bx = gx0 + bi * (c_w + 6.0)
        canvas.rect(bx, iy + 10.0, c_w, 22.0, fill=role_style("input")["fill"], stroke=role_style("input")["stroke"], stroke_width=0.9, rx=3.5)
        canvas.text(bx + c_w / 2.0, iy + 21.0, bt, size=9.5, fill=role_style("input")["text"], weight=700, anchor="middle", mono=True)

    grid_rows = [
        (
            "encode",
            T("用户声学流\nUser 8-RVQ", "User Audio\nMimi 8-RVQ"),
            [
                ("U_{1}[q=1..8]", T("用户听觉输入", "User frame 1")),
                ("U_{2}[q=1..8]", T("并发持续监听", "Live listening")),
                ("U_{3}[q=1..8]", T("可随时插话", "Live barge-in")),
            ],
        ),
        (
            "backbone",
            T("系统内心独白\nInner Text", "Inner Monologue\nSystem Text"),
            [
                (T("T_{1}: <PAD>/词", "T_{1}: <PAD>/tok"), T("先想文本锚点", "Text anchor 1")),
                (T("T_{2}: 语义词", "T_{2}: Text tok"), T("对齐发声语义", "Semantic word 2")),
                (T("T_{3}: 语义词", "T_{3}: Text tok"), T("同步规划下拍", "Plan beat 3")),
            ],
        ),
        (
            "output",
            T("系统语义码本\nq=1 (零延迟)", "Sys Semantic\nq=1 (Delay 0)"),
            [
                ("S_{1}[q=1]", T("同拍零延迟产出", "0-delay w/ T_{1}")),
                ("S_{2}[q=1]", T("同拍零延迟产出", "0-delay w/ T_{2}")),
                ("S_{3}[q=1]", T("同拍零延迟产出", "0-delay w/ T_{3}")),
            ],
        ),
        (
            "decode",
            T("系统声学码本\nq=2..8 (+1 拍)", "Sys Acoustic\nq=2..8 (+1 Beat)"),
            [
                ("[Delay = 1]", T("声学延迟 +1 拍", "+1 beat offset")),
                ("S_{1}[q=2..8]", T("补齐 S_{1} 声学", "Acoustic S_{1}")),
                ("S_{2}[q=2..8]", T("补齐 S_{2} 声学", "Acoustic S_{2}")),
            ],
        ),
    ]
    gr_h = 44.0
    gr_gap = 6.0
    for ri, (role, rlbl, cells) in enumerate(grid_rows):
        ry = iy + 39.0 + ri * (gr_h + gr_gap)
        st = role_style(role)
        canvas.rect(ix + 8.0, ry, lbl_w - 6.0, gr_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.05, rx=4.5)
        canvas.multiline_text(ix + 8.0 + (lbl_w - 6.0) / 2.0, ry + gr_h / 2.0, pick_text(rlbl, lang).split("\n"), size=9.5, line_height=1.20, fill=st["text"], weight=700, anchor="middle", v_align="middle")
        for ci, (cmain, csub) in enumerate(cells):
            cx = gx0 + ci * (c_w + 6.0)
            dash = "3,2" if (ri == 3 and ci == 0) else ""
            canvas.rect(cx, ry, c_w, gr_h, fill=st["tint"], stroke=st["stroke"], stroke_width=1.05, dash=dash, rx=4.5)
            canvas.text(cx + c_w / 2.0, ry + 14.0, pick_text(cmain, lang), size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
            canvas.text(cx + c_w / 2.0, ry + 31.0, pick_text(csub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Right side of Panel A: Temporal + Depth Transformer Anatomy (width 404 px)
    dx0 = ix + grid_w + 14.0
    dw = iw - grid_w - 14.0
    canvas.rect(dx0, iy + 2.0, dw, 240.0, fill=PALETTE["panel"], stroke=role_style("backbone")["border_soft"], stroke_width=1.0, rx=5.5)

    # Box 1: Temporal Transformer (Helium 7B)
    tbox_h = 78.0
    canvas.rect(dx0 + 10.0, iy + 14.0, dw - 20.0, tbox_h, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(dx0 + 18.0, iy + 29.0, pick_text(T("1. Temporal Transformer（时间主干）", "1. Temporal Transformer (Backbone)"), lang), size=9.8, fill=role_style("backbone")["text"], weight=700)
    canvas.text(dx0 + 18.0, iy + 49.0, pick_text(T("Helium 7B: 2.1T 文本 + 7M h 语音，无 GRPO", "Helium 7B: 2.1T text + 7M h audio, no GRPO"), lang), size=9.5, fill=ACCENT_RED, weight=700, mono=(lang == "en"))
    canvas.text(dx0 + 18.0, iy + 69.0, pick_text(T("每拍融合 User+Sys 历史，输出主干隐向量 h_{t}", "Fuses User+Sys history per beat -> hidden h_{t}"), lang), size=9.5, fill=PALETTE["ink_2"])

    # Down arrow Temporal -> Depth
    dmid = dx0 + dw / 2.0
    canvas.line(dmid, iy + 14.0 + tbox_h + 1.0, dmid, iy + 14.0 + tbox_h + 23.0, stroke=role_style("backbone")["stroke"], stroke_width=1.7, arrow_end="arch-backbone")
    canvas.text(dmid + 8.0, iy + 14.0 + tbox_h + 12.0, "h_{t} (12.5 Hz)", size=9.5, fill=role_style("backbone")["text"], weight=700, mono=True)

    # Box 2: Depth Transformer (sub-step unfolding)
    dbox_y = iy + 14.0 + tbox_h + 25.0
    dbox_h = 112.0
    canvas.rect(dx0 + 10.0, dbox_y, dw - 20.0, dbox_h, fill=role_style("decode")["fill"], stroke=role_style("decode")["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(dx0 + 18.0, dbox_y + 16.0, pick_text(T("2. Depth Transformer（单拍深度展开）", "2. Depth Transformer (Intra-Beat Unfold)"), lang), size=9.8, fill=role_style("decode")["text"], weight=700)

    # Mini horizontal sub-step chain inside Depth box: Text -> q1 -> q2 -> ... -> q8
    sub_toks = ["Text", "q1", "q2", "q3", "...", "q8"]
    stw = (dw - 36.0 - 5 * 8.0) / 6.0
    sty = dbox_y + 30.0
    for si, stok in enumerate(sub_toks):
        sx = dx0 + 18.0 + si * (stw + 8.0)
        srole = "backbone" if si == 0 else ("output" if si == 1 else "encode")
        sst = role_style(srole)
        canvas.rect(sx, sty, stw, 26.0, fill=sst["fill"], stroke=sst["stroke"], stroke_width=1.0, rx=3.5)
        canvas.text(sx + stw / 2.0, sty + 13.0, stok, size=9.5, fill=sst["text"], weight=700, anchor="middle", mono=True)
        if si < len(sub_toks) - 1:
            canvas.line(sx + stw + 1.0, sty + 13.0, sx + stw + 7.0, sty + 13.0, stroke=PALETTE["ink_2"], stroke_width=1.2)

    d_note = wrap_text_lang(
        T(
            "轻量化 Depth 模块在单拍 80 ms 内展开 Text + 8 码本，避免把 Temporal 序列拉长 8x，保证实时推理。",
            "Lightweight Depth unfolds Text + 8 RVQ inside one 80 ms beat, avoiding 8x Temporal sequence bloat.",
        ),
        dw - 36.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(dx0 + 18.0, sty + 32.0, d_note, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # BOTTOM PANEL B: Three Full-Duplex Architecture Paradigms
    sec2_y = y + top_h + 14.0
    sec2_h = 228.0
    cg = 12.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg) / 3.0

    paradigms = [
        (
            "backbone",
            T("范式 1：并行双流", "Paradigm 1: Parallel Dual-Stream"),
            "Moshi / dGSLM",
            T("代表：Moshi · PersonaPlex · dGSLM", "Models: Moshi · PersonaPlex · dGSLM"),
            T(
                "机理：时间轴上用户与系统通道严格并排同步步进，每拍同时输入用户流与预测系统流。\n优势：电话级极速抢话（~160-200 ms）与自然叠音。\n代价：需海量双轨对话训练，主干绑定固定帧率。",
                "Mechanism: User & system streams step in lockstep each beat.\nPros: Phone-grade barge-in (~160-200 ms) & natural overlap.\nCost: Needs massive dual-track data; locked to fixed frame rate.",
            ),
        ),
        (
            "encode",
            T("范式 2：时分复用 (TDM)", "Paradigm 2: Time-Div. Multiplexing"),
            "10Hz+1Hz TDM",
            T("代表：MiniCPM-o 4.5 · OmniFlatten · SyncLLM", "Models: MiniCPM-o 4.5 · OmniFlatten · SyncLLM"),
            T(
                "机理：把听与说切分为微块交错排入单序列（如 MiniCPM-o 4.5 10 Hz 音频 + 1 Hz 视觉 TDM）。\n优势：单主干直复标准自回归 LLM 基础设施与视听多模态。\n代价：块边界引入半拍级微延迟，需精细交错调度。",
                "Mechanism: Interleaves micro-chunks on one sequence (MiniCPM-o 4.5 10 Hz audio + 1 Hz vision TDM).\nPros: Reuses standard LLM infra & native A/V multimodality.\nCost: Micro-chunk boundary lag & careful interleaving.",
            ),
        ),
        (
            "output",
            T("范式 3：无编解码连续双流", "Paradigm 3: Codec-Free Continuous"),
            "SALMONN-omni",
            T("代表：SALMONN-omni", "Models: SALMONN-omni"),
            T(
                "机理：取消离散语音码本，连续声学编码特征直入主干，输出连续隐状态直驱流式发声。\n优势：零离散量化失真，完整保留微弱情绪与环境声。\n代价：连续态跨轮检索与精确打断回滚实现复杂度更高。",
                "Mechanism: Drops discrete codecs; continuous acoustic features feed backbone & continuous output stream.\nPros: Zero VQ distortion; keeps subtle prosody & acoustics.\nCost: Higher complexity for KV cache & exact rollback.",
            ),
        ),
    ]
    for idx, (role, ptitle, bdg, models_t, body_t) in enumerate(paradigms):
        px = pad_x + idx * (w3 + cg)
        pix, piy, piw, _ = _draw_panel_card(
            canvas,
            px,
            sec2_y,
            w3,
            sec2_h,
            pick_text(ptitle, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=27.0,
        )
        st = role_style(role)
        canvas.rect(pix, piy, piw, 24.0, fill=st["tint"], stroke=st["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(pix + piw / 2.0, piy + 12.0, pick_text(models_t, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        blines = wrap_text_lang(body_t, piw, lang, font_size=9.8)
        canvas.multiline_text(pix, piy + 32.0, blines, size=9.8, line_height=1.34, fill=PALETTE["ink_2"])

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 06: 7 Frozen-Bypass & State-Space Full-Duplex Architectures (Ch20)
# ---------------------------------------------------------------------------

def build_v3_v3_06_bypass_ssm_7models(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "冻结旁路与状态空间：7 套全双工代表架构全景对比卡",
            "Frozen Bypass & State-Space Full-Duplex: 7 Representative Architectures",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：横比 7 套面向“保留冻结 Thinker 零遗忘”与“状态空间 O(1) 显存”工程路线的全双工架构机制与取舍",
            "Guide: Comparing 7 full-duplex designs targeting zero-forgetting frozen Thinkers and O(1)-memory state-space rollback",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程路径分水岭：已有强文本模型宜走冻结旁路（Freeze-Omni/FlexDuo/VITA-1.5）保零遗忘；超长通话与端侧高并发宜引入状态空间 O(1) 常驻与快照回滚。",
            "Design split: Wrap strong frozen LLMs via bypasses (Freeze-Omni/FlexDuo/VITA-1.5) for zero forgetting; adopt O(1) state-space + snapshots for long calls.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # Top Dual Pillar Highlight Strip
    pil_h = 34.0
    pil_w = (V3_WIDTH - 2 * pad_x - 14.0) / 2.0
    canvas.rect(pad_x, y, pil_w, pil_h, fill=role_style("encode")["fill"], stroke=role_style("encode")["stroke"], stroke_width=1.2, rx=5.5)
    canvas.text(
        pad_x + pil_w / 2.0,
        y + pil_h / 2.0,
        pick_text(T("核心支柱 A：保留冻结 Thinker 零遗忘（不改 LLM 文本权重）", "Pillar A: Zero-Forgetting Frozen Thinker (LLM Weights Locked)"), lang),
        size=10.0,
        fill=role_style("encode")["text"],
        weight=700,
        anchor="middle",
    )
    canvas.rect(pad_x + pil_w + 14.0, y, pil_w, pil_h, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.2, rx=5.5)
    canvas.text(
        pad_x + pil_w + 14.0 + pil_w / 2.0,
        y + pil_h / 2.0,
        pick_text(T("核心支柱 B：状态空间 O(1) 显存与毫秒级打断回滚", "Pillar B: State-Space O(1) Memory & Millisecond Rollback"), lang),
        size=10.0,
        fill=ACCENT_GREEN,
        weight=700,
        anchor="middle",
    )

    # Row 1: 4 cards (Freeze-Omni, VITA-1.5, FlexDuo, LSLM)
    r1_y = y + pil_h + 12.0
    r1_h = 224.0
    cg4 = 12.0
    w4 = (V3_WIDTH - 2 * pad_x - 3 * cg4) / 4.0

    row1_cards = [
        (
            "encode",
            "1. Freeze-Omni",
            "3-State Head",
            T("冻结主干 + 三态分类器", "Frozen LLM + 3-State Head"),
            T(
                "锁定 Qwen2-7B 零梯度更新；末层挂三态分类头（听/播/急停）+ 双缓冲翻转。语义保真 3.62/5，平滑延迟 953 ms。",
                "Freezes Qwen2-7B completely; 3-state head (listen/speak/stop) + dual buffers. 3.62/5 IQ, 953 ms smooth lag.",
            ),
        ),
        (
            "backbone",
            "2. VITA-1.5",
            "Dual-Inst",
            T("双工热切换双实例架构", "Duplex Hot-Swap Instances"),
            T(
                "并行部署两套模型实例：实例 A 播报时实例 B 持续听用户新声，侦测真打断瞬间热切换，无需重写主干训练协议。",
                "Runs two live instances: A speaks while B listens continuously, hot-swapping on barge-in without retraining.",
            ),
        ),
        (
            "output",
            "3. FlexDuo",
            "Idle Slot",
            T("外置可插拔 Idle 闲置槽", "Pluggable Idle-Slot Filter"),
            T(
                "将控制面抽离为滑窗 + 状态管理器 + Idle 闲置槽，专门吸收附和与杂音；免改任意开源 LLM，误打断率直降 23-24.9%。",
                "External sliding-window state manager with Idle slot absorbs backchannels & noise; cuts false stops by 23-24.9%.",
            ),
        ),
        (
            "decode",
            "4. LSLM",
            "Fusion Ch.",
            T("听-说中层融合通道 (<IRQ>)", "Mid-layer Listen-Speak Fusion (<IRQ>)"),
            T(
                "在解码器中层注入听-说融合通道并支持 <IRQ> 中断令牌，边发声边感知打断与情绪变化，轻量打通单机全双工。",
                "Injects mid-layer listen-speak fusion with <IRQ> interrupt tokens so decoding hears barge-ins & cues mid-utterance.",
            ),
        ),
    ]
    for idx, (role, title_s_c, bdg, tag_t, desc_t) in enumerate(row1_cards):
        cx = pad_x + idx * (w4 + cg4)
        ix, iy, iw, _ = _draw_panel_card(
            canvas,
            cx,
            r1_y,
            w4,
            r1_h,
            title_s_c,
            role=role,
            badge=bdg,
            lang=lang,
            header_h=27.0,
        )
        st = role_style(role)
        canvas.rect(ix, iy, iw, 24.0, fill=st["tint"], stroke=st["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(ix + iw / 2.0, iy + 12.0, pick_text(tag_t, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        lines = wrap_text_lang(desc_t, iw, lang, font_size=9.8)
        canvas.multiline_text(ix, iy + 32.0, lines, size=9.8, line_height=1.34, fill=PALETTE["ink_2"])

    # Row 2: 3 cards (Fun-Audio-Chat, Mini-Omni2, SSM/Hybrid O(1) State Rollback)
    r2_y = r1_y + r1_h + 14.0
    r2_h = 216.0
    cg3 = 12.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg3) / 3.0

    row2_cards = [
        (
            "backbone",
            "5. Fun-Audio-Chat",
            "Dual-Rate",
            T("双分辨率主干 + 全双工扩展", "Dual-Resolution + Duplex"),
            T(
                "核心思路：主干以低帧率处理长程语义与情感推理（保住大模型智力与算力预算），解码侧高帧率补齐声学表现力；扩展双工控制流实现流畅抢话与低延迟应答。",
                "Design: Low-rate backbone preserves reasoning & budget while high-rate acoustic decoder renders expressive speech; duplex control stream enables responsive barge-in.",
            ),
        ),
        (
            "decode",
            "6. Mini-Omni2",
            "Omni-Light",
            T("视听多模态 + 延迟并行解码", "A/V Input + Delayed Parallel"),
            T(
                "核心思路：面向轻量化多模态交互，以批并行方式同时解码文本与声学流，配合视觉编码输入与指令门控实现半/准全双工边听边说原型，适合资源受限场景验证。",
                "Design: Lightweight multimodal prototype pairing visual+audio encoders with batch-parallel text/audio decoding and command gating for resource-constrained interactive agents.",
            ),
        ),
        (
            "output",
            pick_text(T("7. 状态空间 / 混合线性常驻回滚", "7. SSM / Hybrid O(1) Rollback"), lang),
            "O(1) RAM",
            T("DuplexMamba · 固定态 S_{t} + 快照", "DuplexMamba · State S_{t} + Snap"),
            T(
                "核心思路：DuplexMamba / Gated DeltaNet 3:1 混合主干以 O(1) 恒定显存承载小时级连续监听；打断发生时从 8 份环形快照（96 MiB/路）< 15 ms 原子回退，彻底杜绝长对话显存爆炸。",
                "Design: DuplexMamba / 3:1 Gated DeltaNet keeps O(1) RAM across hour-long listening; on barge-in, 8 ring snapshots (96 MiB/stream) roll back atomically in < 15 ms with zero OOM.",
            ),
        ),
    ]
    for idx, (role, title_s_c, bdg, tag_t, desc_t) in enumerate(row2_cards):
        cx = pad_x + idx * (w3 + cg3)
        ix, iy, iw, _ = _draw_panel_card(
            canvas,
            cx,
            r2_y,
            w3,
            r2_h,
            title_s_c,
            role=role,
            badge=bdg,
            lang=lang,
            header_h=27.0,
        )
        st = role_style(role)
        canvas.rect(ix, iy, iw, 24.0, fill=st["tint"], stroke=st["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(ix + iw / 2.0, iy + 12.0, pick_text(tag_t, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        lines = wrap_text_lang(desc_t, iw, lang, font_size=9.8)
        canvas.multiline_text(ix, iy + 32.0, lines, size=9.8, line_height=1.34, fill=PALETTE["ink_2"])

    leg_y = r2_y + r2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "control"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 07: 5 Native Full-Duplex Frontiers + MoshiVis 6-Card Matrix (Ch20)
# ---------------------------------------------------------------------------

def build_v3_v3_07_5frontiers_duplexsla_stepaudio3(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "全双工原生五大前沿突破与 MoshiVis 视觉零延迟注入全景",
            "Five Native Full-Duplex Frontiers & MoshiVis Zero-Latency Vision Injection",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：六格架构与机制矩阵——从同步潜对齐、自听纠偏、投机监听、动态退让、原生实时多模态到零延迟看图对话",
            "Guide: Six-tile mechanism matrix spanning latent alignment, self-listening, speculative draft, adaptive yield, realtime omni & MoshiVis",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "演进趋势：过去依赖外部硬规则补丁（AEC 残差修正、静音阈值、异步垫话与视觉拼接）的能力正全面内化进全双工模型原生计算图。",
            "Trend: Capabilities once bolted on via fragile external rules—echo tracking, yield thresholds, async filler & vision—are moving natively into the duplex graph.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # 2 rows x 3 columns = 6 rich mechanism cards
    cg_x = 12.0
    cg_y = 14.0
    w3 = (V3_WIDTH - 2 * pad_x - 2 * cg_x) / 3.0
    h2 = 242.0

    cards = [
        (
            "encode",
            "1. DuplexSLA",
            "4.3x Tool Speed",
            T("同步潜空间对齐 · 三通道 160 ms 块", "Sync Latent Align · 3-Ch 160 ms Block"),
            ("Text", "Speech", "Action"),
            T(
                "每 160 ms 块同步对齐并输出文本、语音单元与工具动作 token，工具查库与口语垫话在潜空间并行运转；工具任务提速 4.3x，中断后回馈恢复率达 98.3%。",
                "Aligns text, speech units, and action tokens in every 160 ms block so tool calls run alongside spoken filler: 4.3x faster tool tasks & 98.3% feedback recovery.",
            ),
        ),
        (
            "output",
            "2. Self-Listening",
            "7.8% -> 73.0%",
            T("自听实播残差 · 抑制回声与漂移", "Self-Listening Residual · Anti-Drift"),
            ("DAC Out", "Self-In", "History"),
            T(
                "把扬声器真实已播出的波形残差回注主干听觉流，模型像真人一样精确感知自己“实际说到哪一字”；AnchorSpeech 打断续答准确率从 7.8% 跃升至 73.0%。",
                "Feeds actual played speaker audio back into the model's hearing stream so it knows exact spoken progress: AnchorSpeech resume jumps 7.8% -> 73.0%.",
            ),
        ),
        (
            "backbone",
            "3. Speculative Listening",
            "2.6-2.8x",
            T("投机前瞻监听 · 静默提前起草", "Speculative Lookahead · Early Draft"),
            ("Silence", "Draft", "Verify"),
            T(
                "在用户停顿或静音微块期间提前投机起草候选回复并预判打断意图；实测 95.3% 静音块无需改写，发言块吞吐提速 2.6-2.8x 且零音质折损。",
                "Drafts candidate responses speculatively during quiet micro-chunks and anticipates barge-in: 95.3% silence blocks need zero rewrite; 2.6-2.8x speaking speedup.",
            ),
        ),
        (
            "decode",
            "4. AdaptDuplex",
            "Yield 0.30->0.78",
            T("动态自适应双工 · 推理期 Logit 偏置", "Adaptive Duplex · Inference Logit Bias"),
            ("Logits", "+ b_{ctrl}", "Softmax"),
            T(
                "无需重训模型，直接在推理期 Softmax 前对退让/保持控制 token 注入可调对数几率偏置，实现同一权重在客服稳重模式与抢答模式间在线平滑切换（0.30 -> 0.78）。",
                "Injects tunable logit bias onto yield/hold control tokens before Softmax without retraining, smoothly tuning yield rate online from 0.30 to 0.78.",
            ),
        ),
        (
            "accent_red",
            "5. StepAudio 3 Realtime",
            "Native Duplex",
            T("原生全双工实时多模态交互", "Native Full-Duplex Multimodal"),
            ("Listen", "Think", "Speak"),
            T(
                "面向生产级实时对话打造原生全双工声学-语言统一模型，将低延迟即时打断、细腻副语言情感表达与实时多模态工具协同收束进单一流式推理闭环。",
                "Unified native full-duplex acoustic-language model integrating low-latency barge-in, expressive paralinguistic delivery, and live multimodal tool use in one loop.",
            ),
        ),
        (
            "encode",
            "6. MoshiVis",
            "80 ms Clock",
            T("轻量视觉交叉注意力零延迟注入", "Zero-Lag Gated Visual Cross-Attn"),
            ("PaliGemma", "Gate xAttn", "Moshi"),
            T(
                "通过轻量门控跨注意力适配器把 PaliGemma 视觉特征注入 Moshi 主干，不拉长序列也不破坏原有 80 ms 双工音频节拍，实现低延迟“边看图边插话”实时对话。",
                "Injects PaliGemma visual features into Moshi via lightweight gated cross-attention without stretching sequence length or breaking the native 80 ms duplex clock.",
            ),
        ),
    ]

    for idx, (role, ctitle, bdg, sub_t, mini_nodes, desc_t) in enumerate(cards):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (w3 + cg_x)
        cy = y + row * (h2 + cg_y)
        ix, iy, iw, _ = _draw_panel_card(
            canvas,
            cx,
            cy,
            w3,
            h2,
            ctitle,
            role=role,
            badge=bdg,
            lang=lang,
            header_h=27.0,
        )
        st = role_style(role)
        # Subtitle pill
        canvas.text(ix, iy + 8.0, pick_text(sub_t, lang), size=9.6, fill=st["text"], weight=700)

        # Mini 3-node micro-architecture strip (y: iy+20 .. iy+64)
        strip_y = iy + 20.0
        strip_h = 42.0
        canvas.rect(ix, strip_y, iw, strip_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=4.5)
        mw = (iw - 16.0 - 2 * 16.0) / 3.0
        for mi, mtok in enumerate(mini_nodes):
            mx = ix + 8.0 + mi * (mw + 16.0)
            mrole = role if mi == 1 else ("input" if mi == 0 else "output")
            mst = role_style(mrole)
            canvas.rect(mx, strip_y + 7.0, mw, 28.0, fill=mst["fill"], stroke=mst["stroke"], stroke_width=1.0, rx=3.5)
            canvas.text(mx + mw / 2.0, strip_y + 21.0, mtok, size=9.5, fill=mst["text"], weight=700, anchor="middle", mono=True)
            if mi < 2:
                canvas.line(mx + mw + 1.0, strip_y + 21.0, mx + mw + 14.5, strip_y + 21.0, stroke=PALETTE["ink_2"], stroke_width=1.35, arrow_end="arch-data")

        # Body description
        dlines = wrap_text_lang(desc_t, iw, lang, font_size=9.7)
        canvas.multiline_text(ix, strip_y + strip_h + 8.0, dlines, size=9.7, line_height=1.33, fill=PALETTE["ink_2"])

    leg_y = y + 2 * h2 + cg_y + 12.0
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
# 08: 6-Stage Queue epoch_id < 5 ms Flush + 28.0 s Airline Rebooking + L08 (Ch21)
# ---------------------------------------------------------------------------

def build_v3_v3_08_6queue_epoch_flush_28s(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "6 级队列 epoch_id 原子冲刷与 28.0 s 航空退改签四大方案对照",
            "6-Stage Queue epoch_id Atomic Flush & 28.0 s Airline Rebooking Matrix",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧拆解 Barge-in 触发 epoch_id++ 原子清队与 SAGA 补偿，右侧对照 28.0 s 航空退改签四大架构及 TEN (L08) 合规边界",
            "Guide: < 5 ms epoch_id++ queue flush + SAGA compensation (left) and 28.0 s airline rebooking comparison + TEN L08 notice (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "生产底线：无单调 epoch_id 冲刷会产生“旧轮次僵尸播报”，无 SAGA 补偿会在打断时造成“幽灵改签扣款”；选型编排框架务必核查 L08 非 OSI 条款。",
            "Production floor: Missing epoch_id leaves stale playback ghosts; missing SAGA causes phantom bookings on barge-in; check L08 Non-OSI terms before commercial use.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 466.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 486.0

    # LEFT PANEL A: 6-Stage Pipeline Queue + epoch_id++ < 5 ms Atomic Flush + SAGA
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 6 级流水队列 epoch_id 原子冲刷 (< 5 ms)", "A. 6-Stage Queue epoch_id Atomic Flush (< 5 ms)"), lang),
        role="encode",
        badge="epoch++ & SAGA",
        lang=lang,
    )

    # Left column: 6 vertical queues (width 244 px); Right column: Interrupt Bus & SAGA Compensation (width lw - 260)
    q_w = 248.0
    q_h = 46.0
    q_gap = 12.0
    queues = [
        ("input", "Q1", T("采音队列 (Mic PCM)", "Mic PCM Queue"), "epoch=8 (new)"),
        ("encode", "Q2", T("AEC 参考队列", "AEC Ref Ring Buffer"), "epoch=8 (pass)"),
        ("encode", "Q3", T("ASR / sVAD 队列", "ASR / sVAD Queue"), "epoch=7 -> DROP"),
        ("backbone", "Q4", T("Thinker 推理队列", "Thinker Gen Queue"), "epoch=7 -> DROP"),
        ("decode", "Q5", T("Talker 合成队列", "Talker Synth Queue"), "epoch=7 -> DROP"),
        ("output", "Q6", T("播放器硬件环队", "DAC Player Ring"), "epoch=7 -> FLUSH"),
    ]
    for qi, (role, qid, qname, qstat) in enumerate(queues):
        qy = ly + 4.0 + qi * (q_h + q_gap)
        is_drop = "DROP" in qstat or "FLUSH" in qstat
        c_role = "accent_red" if is_drop else role
        st = role_style(c_role)
        canvas.rect(lx, qy, q_w, q_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.2, rx=5.0)
        canvas.text(lx + 8.0, qy + 15.0, f"{qid}: {pick_text(qname, lang)}", size=9.6, fill=st["text"], weight=700)
        canvas.text(lx + 8.0, qy + 33.0, qstat, size=9.5, fill=ACCENT_RED if is_drop else PALETTE["ink_2"], weight=700 if is_drop else 400, mono=True)
        if qi < 5:
            mx = lx + q_w / 2.0
            canvas.line(mx, qy + q_h + 1.0, mx, qy + q_h + q_gap - 1.5, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    # Right column inside Panel A: Barge-in epoch++ Controller + SAGA Box
    ctrl_x = lx + q_w + 22.0
    ctrl_w = lw - q_w - 22.0

    # Top Control Box: Barge-in epoch++
    bi_y = ly + 18.0
    bi_h = 152.0
    canvas.rect(ctrl_x, bi_y, ctrl_w, bi_h, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.3, rx=6.0)
    canvas.text(ctrl_x + ctrl_w / 2.0, bi_y + 18.0, pick_text(T("真打断 Barge-in 触发", "Barge-in Triggered"), lang), size=9.8, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.rect(ctrl_x + 10.0, bi_y + 30.0, ctrl_w - 20.0, 26.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=4.0)
    canvas.text(ctrl_x + ctrl_w / 2.0, bi_y + 43.0, "atomic: epoch_id 7 -> 8", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    bi_lines = wrap_text_lang(
        T(
            "所有下游队列消费前 O(1) 比对 pkt.epoch < cur_epoch；不锁全局互斥量，5 ms 内全链路无残留冲刷旧轮次包。",
            "Every stage checks pkt.epoch < cur_epoch in O(1) lock-free; flushes all stale packets across Q3-Q6 in < 5 ms.",
        ),
        ctrl_w - 18.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(ctrl_x + 9.0, bi_y + 64.0, bi_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # Horizontal red dashed flush arrows from ctrl_x left to Q3, Q4, Q5, Q6 via vertical bus at lx + q_w + 11
    bus_x = lx + q_w + 11.0
    q3_cy = ly + 4.0 + 2 * (q_h + q_gap) + q_h / 2.0
    q6_cy = ly + 4.0 + 5 * (q_h + q_gap) + q_h / 2.0
    canvas.line(ctrl_x, bi_y + 92.0, bus_x, bi_y + 92.0, stroke=ACCENT_RED, stroke_width=1.6, dash="4,2")
    canvas.line(bus_x, q3_cy, bus_x, q6_cy, stroke=ACCENT_RED, stroke_width=1.6, dash="4,2")
    for qi in (2, 3, 4, 5):
        qy_c = ly + 4.0 + qi * (q_h + q_gap) + q_h / 2.0
        canvas.line(bus_x, qy_c, lx + q_w + 2.0, qy_c, stroke=ACCENT_RED, stroke_width=1.5, arrow_end="arch-interrupt")

    # Bottom Control Box: SAGA Compensation
    sg_y = bi_y + bi_h + 22.0
    sg_h = 152.0
    canvas.rect(ctrl_x, sg_y, ctrl_w, sg_h, fill=role_style("output")["tint"], stroke=ACCENT_GREEN, stroke_width=1.25, rx=6.0)
    canvas.text(ctrl_x + ctrl_w / 2.0, sg_y + 18.0, pick_text(T("同步 SAGA 事务补偿", "Sync SAGA Compensation"), lang), size=9.8, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.rect(ctrl_x + 10.0, sg_y + 30.0, ctrl_w - 20.0, 26.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.0, rx=4.0)
    canvas.text(ctrl_x + ctrl_w / 2.0, sg_y + 43.0, "Cancel / Compensate Tx", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    sg_lines = wrap_text_lang(
        T(
            "音频冲刷同时向工具执行器发取消/逆向补偿事件（如撤回未确认退改签锁座），确保用户改口后绝不产生错单。",
            "Fires cancel/compensate events to tool workers alongside audio flush (e.g., releasing seat holds) to prevent phantom orders.",
        ),
        ctrl_w - 18.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(ctrl_x + 9.0, sg_y + 64.0, sg_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])
    # Vertical green dashed arrow from Barge-in down to SAGA
    canvas.line(ctrl_x + ctrl_w / 2.0, bi_y + bi_h + 1.0, ctrl_x + ctrl_w / 2.0, sg_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.6, dash="4,2", arrow_end="arch-control")

    # Bottom summary strip in Panel A
    na_y = ly + 6 * q_h + 5 * q_gap + 14.0
    canvas.rect(lx, na_y, lw, 68.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.0)
    na_lines = wrap_text_lang(
        T(
            "为何必须按 epoch_id 丢弃而非逐个调用 queue.clear()？异步线程并发读写时 clear() 易漏掉刚出队正在合成的在途帧；包头携带 epoch_id 在消费端二次校验才真正原子。",
            "Why epoch_id tags instead of queue.clear()? In-flight frames already popped by workers bypass clear(); stamping every packet with epoch_id makes consumer-side drops atomic.",
        ),
        lw - 16.0,
        lang,
        font_size=9.6,
    )
    canvas.multiline_text(lx + 8.0, na_y + 8.0, na_lines, size=9.6, line_height=1.32, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: 28.0 s Airline Rebooking 4-Architecture Benchmark + TEN Framework (Non-OSI L08)
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 28.0 s 航空退改签四大方案指标对照与合规提示", "B. 28.0 s Airline Rebooking: 4 Architectures & Compliance"), lang),
        role="backbone",
        badge="28.0 s Case",
        lang=lang,
    )

    # 4-row x 5-col comparison table (strictly aligned with Ch21 §21.6 SSOT)
    cols = [
        (T("方案架构", "Architecture"), 128.0),
        (T("首音 TTFA", "TTFA"), 78.0),
        (T("工具调用", "Tool Use"), 94.0),
        (T("打断恢复", "Barge-in"), 104.0),
        (T("错单风险", "Order Risk"), rw - 128.0 - 78.0 - 94.0 - 104.0),
    ]
    tbl_y = ry + 4.0
    hdr_h = 28.0
    cur_x = rx
    for ctitle, cw in cols:
        canvas.rect(cur_x, tbl_y, cw - 2.0, hdr_h, fill=role_style("backbone")["fill"], stroke=role_style("backbone")["border_soft"], stroke_width=0.9, rx=3.5)
        canvas.text(cur_x + (cw - 2.0) / 2.0, tbl_y + hdr_h / 2.0, pick_text(ctitle, lang), size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle")
        cur_x += cw

    rows_data = [
        (
            "input",
            T("1. 级联方案\nASR+LLM+TTS", "1. Cascade\nASR+LLM+TTS"),
            "460/680 ms",
            T("同步/半异步", "Sync /\nSemi-async"),
            T("止语 190-290 ms", "Stop 190-290 ms"),
            T("错单最低\n(全审计)", "Lowest\n(Full Audit)"),
        ),
        (
            "output",
            T("2. 半双工原生\nThinker+流式TTS", "2. Half-Duplex Native\nThinker+Stream TTS"),
            "310/490 ms",
            T("异步 MCP\n+xgrammar", "Async MCP\n+xgrammar"),
            T("<15 ms 回滚", "<15 ms Rollback"),
            T("错单最低\n(综合最优)", "Lowest\n(Best Overall)"),
        ),
        (
            "decode",
            T("3. 端到端\n全双工", "3. End-to-End\nFull-Duplex"),
            "170-240 ms",
            T("弱工具\n(易打断漂移)", "Weak Tool\n(Drift on BI)"),
            T("原生 <200 ms", "Native <200 ms"),
            T("中高\n(缺事务锁)", "Med-High\n(No Tx Lock)"),
        ),
        (
            "encode",
            T("4. 脑-小脑\n双轨", "4. Dual-Brain\nTwo-Track"),
            "240/380 ms",
            T("异步大脑+\n小脑垫话", "Async Brain+\nFast Filler"),
            T("止语 200-280 ms\n(<5 ms 控面)", "Stop 200-280 ms\n(<5 ms ctrl)"),
            T("低\n(SAGA 护航)", "Low\n(SAGA Guard)"),
        ),
    ]
    tr_h = 60.0
    for ri, (rrole, c0, c1, c2, c3, c4) in enumerate(rows_data):
        ry_i = tbl_y + hdr_h + 6.0 + ri * (tr_h + 6.0)
        st = role_style(rrole)
        vals = [c0, c1, c2, c3, c4]
        cur_x = rx
        is_hl = ri in (1, 3)
        for ci, (val, (_, cw)) in enumerate(zip(vals, cols)):
            fill_c = st["fill"] if ci == 0 else (st["tint"] if is_hl else PALETTE["surface"])
            stroke_c = st["stroke"] if is_hl else PALETTE["line"]
            sw_c = 1.2 if is_hl else 0.9
            canvas.rect(cur_x, ry_i, cw - 2.0, tr_h, fill=fill_c, stroke=stroke_c, stroke_width=sw_c, rx=4.0)
            vlines = pick_text(val, lang).split("\n")
            txt_col = st["text"] if (ci == 0 or (ri == 1 and ci == 4)) else PALETTE["ink_2"]
            wt = 700 if (ci == 0 or (ri == 1 and ci == 4)) else 500
            canvas.multiline_text(cur_x + (cw - 2.0) / 2.0, ry_i + tr_h / 2.0, vlines, size=9.5, line_height=1.26, fill=txt_col, weight=wt, anchor="middle", v_align="middle")
            cur_x += cw

    # 28.0 s Case Note + TEN Framework (Non-OSI L08) Compliance Badge
    ten_y = tbl_y + hdr_h + 4 * (tr_h + 6.0) + 10.0
    ten_h = 128.0
    canvas.rect(rx, ten_y, rw, ten_h, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.3, rx=6.0)
    canvas.text(
        rx + 10.0,
        ten_y + 16.0,
        pick_text(T("合规警示：TEN Framework 编排许可边界", "Compliance Notice: TEN Framework License"), lang),
        size=9.8,
        fill=ACCENT_RED,
        weight=700,
    )
    draw_arch_badge(canvas, rx + rw - 8.0, ten_y + 16.0, "Non-OSI L08", role="accent_red", lang=lang, font_size=9.5, anchor="end")

    ten_lines = wrap_text_lang(
        T(
            "28.0 s 退改签剧本：5.0-10.5 s 查库期由小脑自然口语垫话，16.0-28.0 s 用户反悔改签触发控制面 < 5 ms 冲刷与 SAGA 撤单。\n合规提醒：TEN Framework / TEN-VAD 在 Apache-2.0 外附带非 OSI 附加条款（L08），商用前须法务评估；编排优先 LiveKit (Apache-2.0)/Pipecat (BSD-2-Clause)；VAD 优先 Silero-VAD (MIT)/FireRedVAD (Apache-2.0)。",
            "28.0 s rebooking trace: 5.0-10.5 s query uses fast filler; 16.0-28.0 s user change triggers < 5 ms ctrl flush & SAGA rollback.\nCompliance: TEN Framework / TEN-VAD add Non-OSI L08 clauses; review legally. Orchestration: LiveKit (Apache-2.0)/Pipecat (BSD-2-Clause); VAD: Silero (MIT)/FireRedVAD (Apache-2.0).",
        ),
        rw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(rx + 10.0, ten_y + 30.0, ten_lines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 09: E->P->D Disaggregated Pools + BLAKE3 int16 Prefix Cache + 5-Step Rollback (Ch22)
# ---------------------------------------------------------------------------

def build_v3_v3_09_epd_prefix_rollback(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "E -> P -> D 三阶段物理分离服务池、BLAKE3 前缀缓存与 5 步打断原子回滚",
            "E -> P -> D Disaggregated Pools, BLAKE3 Prefix Cache & 5-Step Atomic Rollback",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧以 E/P/D 物理隔离消除编码与 Prefill 队头阻塞，右侧串接 BLAKE3 int16 前缀缓存与 3:1 混合环形快照回滚",
            "Guide: Eliminating HoL P99 jitter via E->P->D pools (left) and BLAKE3 int16 prefix cache + 5-step hybrid rollback (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "高并发核心：E -> P -> D 隔离稳住 P99 尾延迟；BLAKE3 int16 复用高频音频前缀；3:1 混合 + 环形快照将 32 路全 GQA 96.00 GiB 显存压入单卡预算。",
            "High-concurrency core: E->P->D locks P99 latency; BLAKE3 int16 reuses audio prefixes; 3:1 hybrid + ring snapshots fit 32 streams vs 96.00 GiB full GQA.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 452.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 492.0

    # LEFT PANEL A: E -> P -> D Disaggregated Serving Pools
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. E -> P -> D 三阶段物理分离服务池", "A. E -> P -> D Disaggregated Serving Pools"), lang),
        role="encode",
        badge="Zero HoL Jitter",
        lang=lang,
    )

    pools = [
        (
            "encode",
            T("E 池 · Audio Encoder 编码池", "E Pool · Audio Encoder Pool"),
            "16/24 kHz",
            T("专职变长音频因果编码与声学特征提取；隔离突发长录音编码抖动，不抢占推理 GPU。", "Dedicated causal audio encoding; isolates bursty long-audio jitter from LLM GPUs."),
            T("零拷贝 SHM / RDMA 传声学特征", "Zero-copy SHM / RDMA features"),
        ),
        (
            "backbone",
            T("P 池 · Prefill 首轮计算池", "P Pool · Chunked Prefill Pool"),
            "Compute-Bound",
            T("高算术强度矩阵满载（Chunked Prefill），集中吞吐长上下文与多模态输入，绝不阻塞解码流。", "Compute-bound Tensor Core saturation via Chunked Prefill; never stalls live decodes."),
            T("NIXL / Mooncake KV 页迁移", "NIXL / Mooncake KV transfer"),
        ),
        (
            "output",
            T("D 池 · Decode 实时发射池", "D Pool · Low-Jitter Decode Pool"),
            "Memory-Bound",
            T("专注低延迟逐帧 Decode 与声码块发射，消除 400 ms 长 Prefill 横挡导致的 P99 尾延迟飙升。", "Low-jitter frame-by-frame decode & vocoding; eliminates 400 ms Prefill P99 spikes."),
            "",
        ),
    ]
    ph = 104.0
    pg = 26.0
    for idx, (role, ptitle, bdg, pdesc, bus_lbl) in enumerate(pools):
        py = ly + 4.0 + idx * (ph + pg)
        pix, piy, piw, _ = _draw_panel_card(
            canvas,
            lx,
            py,
            lw,
            ph,
            pick_text(ptitle, lang),
            role=role,
            badge=bdg,
            lang=lang,
            header_h=26.0,
        )
        plines = wrap_text_lang(pdesc, piw, lang, font_size=9.8)
        canvas.multiline_text(pix, piy + 2.0, plines, size=9.8, line_height=1.32, fill=PALETTE["ink_2"])
        if bus_lbl:
            mx = lx + lw / 2.0
            canvas.line(mx, py + ph + 1.0, mx, py + ph + pg - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.7, arrow_end="arch-data")
            canvas.text(mx + 10.0, py + ph + pg / 2.0, pick_text(bus_lbl, lang), size=9.5, fill=PALETTE["ink_2"], weight=600)

    # Bottom comparison box in Panel A: Colocated vs EPD
    cmp_y = ly + 4.0 + 3 * ph + 2 * pg + 12.0
    cmp_h = 72.0
    canvas.rect(lx, cmp_y, lw, cmp_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5.5)
    hw_a = (lw - 24.0) / 2.0
    canvas.rect(lx + 8.0, cmp_y + 10.0, hw_a, 52.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=4.5)
    canvas.text(lx + 8.0 + hw_a / 2.0, cmp_y + 26.0, pick_text(T("混布队列：队头阻塞", "Colocated: HoL Stall"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(lx + 8.0 + hw_a / 2.0, cmp_y + 46.0, pick_text(T("P99 尾延迟飙升 3-5x", "P99 spikes 3-5x"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    canvas.rect(lx + 16.0 + hw_a, cmp_y + 10.0, hw_a, 52.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.0, rx=4.5)
    canvas.text(lx + 16.0 + hw_a * 1.5, cmp_y + 26.0, pick_text(T("E->P->D 分离池", "E->P->D Disaggregated"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")
    canvas.text(lx + 16.0 + hw_a * 1.5, cmp_y + 46.0, pick_text(T("稳守 80 ms 帧移节拍", "Holds 80 ms frame pace"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # RIGHT PANEL B: BLAKE3 int16 Prefix Caching + 5-Step Rollback + 32-stream 96.00 GiB Compare
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. BLAKE3 int16 前缀缓存与 5 步打断原子回滚状态机", "B. BLAKE3 int16 Prefix Cache & 5-Step Atomic Rollback"), lang),
        role="backbone",
        badge="< 15 ms Rollback",
        lang=lang,
    )

    # Top Sub-box: BLAKE3 int16 Audio Prefix Caching
    bk_y = ry + 2.0
    bk_h = 104.0
    canvas.rect(rx, bk_y, rw, bk_h, fill=PALETTE["panel"], stroke=role_style("encode")["border_soft"], stroke_width=1.0, rx=5.5)
    canvas.text(rx + 10.0, bk_y + 15.0, pick_text(T("1. BLAKE3 int16 音频 Prefix Caching（确定性块寻址）", "1. BLAKE3 int16 Audio Prefix Caching (Deterministic Block Hash)"), lang), size=9.8, fill=role_style("encode")["text"], weight=700)

    b_nodes = [
        ("input", T("固定 PCM 块", "PCM Chunk"), T("int16 (确定性)", "int16 (Exact)")),
        ("encode", "BLAKE3 Hash", "256-bit Key"),
        ("output", T("KV 页表命中", "KV Page Hit"), T("零重算复用", "Zero Prefill")),
    ]
    bw_n = (rw - 20.0 - 2 * 24.0) / 3.0
    for bi, (brole, bmain, bsub) in enumerate(b_nodes):
        bx = rx + 10.0 + bi * (bw_n + 24.0)
        bst = role_style(brole)
        canvas.rect(bx, bk_y + 28.0, bw_n, 42.0, fill=bst["fill"], stroke=bst["stroke"], stroke_width=1.1, rx=4.5)
        canvas.text(bx + bw_n / 2.0, bk_y + 42.0, pick_text(bmain, lang), size=9.5, fill=bst["text"], weight=700, anchor="middle")
        canvas.text(bx + bw_n / 2.0, bk_y + 58.0, pick_text(bsub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=(bi == 1))
        if bi < 2:
            canvas.line(bx + bw_n + 1.5, bk_y + 49.0, bx + bw_n + 22.0, bk_y + 49.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    canvas.text(
        rx + 10.0,
        bk_y + 88.0,
        pick_text(T("关键细节：严禁对 float32 直接哈希（微小舍入噪声导致命中率归零），须先规整为 int16 块。", "Rule: Never hash raw float32 (LSB jitter kills hits); canonicalize PCM to int16 blocks first."), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
    )

    # Middle Sub-box: 5-Step Barge-in Atomic Rollback State Machine
    rb_y = bk_y + bk_h + 12.0
    rb_h = 204.0
    canvas.rect(rx, rb_y, rw, rb_h, fill=PALETTE["panel"], stroke=role_style("backbone")["border_soft"], stroke_width=1.0, rx=5.5)
    canvas.text(rx + 10.0, rb_y + 15.0, pick_text(T("2. 5 步打断原子回滚（abort 锁水位 -> 截尾页 -> 命中快照 -> 重放残余 -> WOLA）", "2. 5-Step Atomic Rollback (Abort -> RadixTree -> Snapshot -> Replay -> WOLA)"), lang), size=9.6, fill=role_style("backbone")["text"], weight=700)

    rb_steps = [
        ("input", "S1", T("abort 信号锁死实播水位 t_{target}，确定精确截断步", "Abort signal locks spoken target t_{target} for exact cut")),
        ("accent_red", "S2", T("截断未播 PagedAttention 尾页并回退 RadixTree 前缀树", "Truncate unplayed KV tail pages & roll back RadixTree")),
        ("decode", "S3", T("从 8 份环形快照命中最近 DeltaNet 状态快照 t_{snap}", "Hit nearest DeltaNet ring snapshot t_{snap} (8 slots)")),
        ("encode", "S4", T("仅重放 t_{snap} -> t_{target} 间 <500 ms 残余步差", "Replay only <500 ms residual gap (t_{snap} -> t_{target})")),
        ("output", "S5", T("驱逐旧快照 + WOLA 淡出并重启增量 Prefill (< 15 ms)", "Evict old snapshots + WOLA fade-out & restart (< 15 ms)")),
    ]
    rs_h = 28.0
    rs_g = 6.0
    for si, (srole, sid, stxt) in enumerate(rb_steps):
        sy = rb_y + 28.0 + si * (rs_h + rs_g)
        sst = role_style(srole)
        canvas.rect(rx + 10.0, sy, 34.0, rs_h, fill=sst["fill"], stroke=sst["stroke"], stroke_width=1.1, rx=4.0)
        canvas.text(rx + 27.0, sy + rs_h / 2.0, sid, size=9.5, fill=sst["text"], weight=700, anchor="middle", mono=True)
        canvas.rect(rx + 50.0, sy, rw - 60.0, rs_h, fill=PALETTE["surface"], stroke=sst["border_soft"], stroke_width=0.95, rx=4.0)
        canvas.text(rx + 58.0, sy + rs_h / 2.0, pick_text(stxt, lang), size=9.5, fill=PALETTE["ink"], weight=600)

    # Bottom Sub-box: 32-Stream Memory Bar Comparison (Full GQA 96.00 GiB vs 3:1 Hybrid + Ring Snapshots)
    mb_y = rb_y + rb_h + 12.0
    mb_h = 112.0
    canvas.rect(rx, mb_y, rw, mb_h, fill=PALETTE["panel"], stroke=PALETTE["line_strong"], stroke_width=1.0, rx=5.5)
    canvas.text(rx + 10.0, mb_y + 15.0, pick_text(T("3. 32 路长对话并发显存对比：全 GQA 96.00 GiB vs 3:1 混合环形快照", "3. 32-Stream Long-Call VRAM: Full GQA 96.00 GiB vs 3:1 Hybrid Snapshots"), lang), size=9.8, fill=PALETTE["ink"], weight=700)

    bar_x0 = rx + 138.0
    bar_max = rw - 150.0
    # 80 GiB single-GPU red dashed line
    x_80 = bar_x0 + bar_max * (80.0 / 100.0)
    canvas.line(x_80, mb_y + 28.0, x_80, mb_y + 92.0, stroke=ACCENT_RED, stroke_width=1.3, dash="3,2")
    canvas.text(x_80, mb_y + 102.0, pick_text(T("80 GiB 单卡红线", "80 GiB GPU Cap"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Bar 1: Full GQA 96.00 GiB (OOM!)
    canvas.text(rx + 10.0, mb_y + 42.0, pick_text(T("全 GQA (32 路)", "Full GQA (32x)"), lang), size=9.6, fill=ACCENT_RED, weight=700)
    canvas.rect(bar_x0, mb_y + 31.0, bar_max * 0.96, 22.0, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.15, rx=3.5)
    canvas.text(bar_x0 + 8.0, mb_y + 42.0, "96.00 GiB (OOM on 1x80 GiB!)", size=9.5, fill=ACCENT_RED, weight=700, mono=True)

    # Bar 2: 3:1 Hybrid + 8 Ring Snapshots (27.0 GiB: 24 GiB GQA + 3.00 GiB 32-stream ring snapshots)
    canvas.text(rx + 10.0, mb_y + 74.0, pick_text(T("3:1 混合 + 快照", "3:1 Hybrid+Snap"), lang), size=9.6, fill=ACCENT_GREEN, weight=700)
    w_hyb = bar_max * 0.27
    canvas.rect(bar_x0, mb_y + 63.0, w_hyb, 22.0, fill=role_style("output")["fill"], stroke=ACCENT_GREEN, stroke_width=1.15, rx=3.5)
    # Place text cleanly between bar end and 80 GiB red line so zero line crossing!
    canvas.text(bar_x0 + w_hyb + 8.0, mb_y + 74.0, pick_text(T("27.0 GiB（含 3.00 GiB 快照）", "27.0 GiB (incl. 3.00 GiB snap)"), lang), size=9.5, fill=ACCENT_GREEN, weight=700)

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
# 10: GPU Roofline Dispatch + 3-Subsystem Quantization + 4 Audio Probes (Ch22)
# ---------------------------------------------------------------------------

def build_v3_v3_10_quant_4probes_roofline(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "GPU Roofline 架构量化分流铁律与三子系统 4 项音频退化探针门禁",
            "GPU Roofline Quantization Dispatch & 3-Subsystem 4-Probe Audio Gate",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧按 Roofline 与 sm_80/89/120 架构严格分流量化，右侧落实三子系统异构比特分配与 4 项音频退化探针上线门禁",
            "Guide: Roofline compute/memory regimes & sm_80/89/120 dispatch (left) plus 3-subsystem bit allocation & 4 audio probes (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "量化上线铁律：A800 (sm_80) 禁原生 FP8/cu130；Vocoder 仅占 1-6% 权重严禁粗暴 INT4；任何降比特版本必须全过声调/擦音/静音蜂鸣/副语言四探针。",
            "Release law: No native FP8/cu130 on sm_80; never brute-INT4 vocoders (1-6% weights); every quantized build must pass all 4 audio degradation probes.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V3_WIDTH, 720.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 486.0
    right_w = V3_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 492.0

    # LEFT PANEL A: GPU Roofline + Hardware Architecture Quantization Dispatch
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. GPU Roofline 与架构量化分流铁律", "A. GPU Roofline & Hardware Quantization Dispatch"), lang),
        role="encode",
        badge="sm_80 / 89 / 120",
        lang=lang,
    )

    # Top Sub-box: Roofline Plot (y: ly+2 .. ly+204)
    rf_y = ly + 2.0
    rf_h = 204.0
    canvas.rect(lx, rf_y, lw, rf_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.5)

    # Plot axes
    px0, px1 = lx + 44.0, lx + lw - 16.0
    py0, py1 = rf_y + 22.0, rf_y + rf_h - 32.0
    canvas.line(px0, py1, px1, py1, stroke=PALETTE["ink_3"], stroke_width=1.15)
    canvas.line(px0, py0, px0, py1, stroke=PALETTE["ink_3"], stroke_width=1.15)
    canvas.text(px0 - 6.0, py0 + 6.0, "TFLOPS", size=9.5, fill=PALETTE["ink_3"], weight=700, anchor="end", mono=True)
    canvas.text(px1, py1 + 16.0, pick_text(T("算术强度 I (FLOP/B, log) ->", "Intensity I (FLOP/B) ->"), lang), size=9.5, fill=PALETTE["ink_3"], anchor="end")

    # Roofline ridge point I*
    kx = px0 + (px1 - px0) * 0.50
    ky = py0 + 28.0
    # Slope line (Memory-Bound) + Roof line (Compute-Bound)
    svg_polyline(canvas, [(px0 + 8.0, py1 - 10.0), (kx, ky), (px1 - 8.0, ky)], stroke=role_style("encode")["stroke"], stroke_width=2.6)
    # Ridge vertical dashed line
    canvas.line(kx, ky, kx, py1, stroke=PALETTE["muted"], stroke_width=1.1, dash="4,3")
    canvas.text(kx, py1 + 16.0, "I* = P_{max}/B_{HBM}", size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle", mono=True)

    # Left region label: Decode Memory-Bound
    canvas.text(px0 + 92.0, py0 + 22.0, pick_text(T("Decode: HBM 带宽受限", "Decode: Memory-Bound"), lang), size=9.6, fill=ACCENT_RED, weight=700, anchor="middle")
    # Point 1: Single/Small-batch Decode on slope
    d_x = px0 + (kx - px0) * 0.45
    d_y = (py1 - 10.0) - ((py1 - 10.0) - ky) * 0.42
    canvas.circle(d_x, d_y, 5.0, fill=ACCENT_RED, stroke="#FFFFFF", stroke_width=1.2)
    canvas.text(d_x + 10.0, d_y + 14.0, pick_text(T("单路/小批解码 (降比特直提速)", "Decode (Lower bits = speedup)"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="start")

    # Right region label: Prefill Compute-Bound
    canvas.text(kx + (px1 - kx) * 0.52, ky - 14.0, pick_text(T("Prefill: 算力平台 (Compute-Bound)", "Prefill: Compute-Bound Roof"), lang), size=9.6, fill=ACCENT_GREEN, weight=700, anchor="middle")
    # Point 2: Long-audio Prefill on roof
    p_x = kx + (px1 - kx) * 0.55
    canvas.circle(p_x, ky, 5.0, fill=ACCENT_GREEN, stroke="#FFFFFF", stroke_width=1.2)
    canvas.text(p_x, ky + 18.0, pick_text(T("长音频 Prefill 算满矩阵核", "Long Prefill saturates TC"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle")

    # Bottom Sub-box: 3 GPU Architecture Dispatch Cards + Red Ban Box
    hw_y = rf_y + rf_h + 12.0
    g_w3 = (lw - 16.0) / 3.0
    g_h = 132.0
    gpu_cards = [
        ("encode", "A800 (sm_80)", "Ampere", "BF16 / W4A16\nMarlin", T("支持 W4A16/W8A16 Marlin 反量化加速", "Use BF16 or W4A16/W8A16 Marlin")),
        ("backbone", "RTX 4090 (sm_89)", "Ada", "Native FP8\n(E4M3)", T("硬件原生 FP8 Tensor Core 降宽提速", "Native FP8 Tensor Core speedup")),
        ("output", "Pro 5000 (sm_120)", "Blackwell", "Native\nNVFP4", T("原生 4-bit 浮点微缩放高精度推理", "Native NVFP4 micro-scaled inference")),
    ]
    for gi, (grole, gname, garch, gquant, gdesc) in enumerate(gpu_cards):
        gx = lx + gi * (g_w3 + 8.0)
        gst = role_style(grole)
        canvas.rect(gx, hw_y, g_w3, g_h, fill=gst["tint"], stroke=gst["stroke"], stroke_width=1.2, rx=5.5)
        canvas.text(gx + g_w3 / 2.0, hw_y + 15.0, gname, size=9.6, fill=gst["text"], weight=700, anchor="middle")
        canvas.text(gx + g_w3 / 2.0, hw_y + 30.0, garch, size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)
        canvas.rect(gx + 8.0, hw_y + 40.0, g_w3 - 16.0, 34.0, fill=gst["fill"], stroke=gst["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.multiline_text(gx + g_w3 / 2.0, hw_y + 57.0, gquant.split("\n"), size=9.5, line_height=1.22, fill=gst["text"], weight=700, anchor="middle", v_align="middle", mono=True)
        glines = wrap_text_lang(gdesc, g_w3 - 14.0, lang, font_size=9.5)
        canvas.multiline_text(gx + g_w3 / 2.0, hw_y + 82.0, glines, size=9.5, line_height=1.24, fill=PALETTE["ink_2"], anchor="middle")

    # Red Hard-Ban Box
    ban_y = hw_y + g_h + 12.0
    ban_h = 84.0
    canvas.rect(lx, ban_y, lw, ban_h, fill=role_style("accent_red")["fill"], stroke=ACCENT_RED, stroke_width=1.45, rx=6.0)
    canvas.text(
        lx + 10.0,
        ban_y + 18.0,
        pick_text(T("红线禁令：A800 (sm_80) 严禁强启原生 FP8 与安装 cu130 轮子！", "HARD BAN: Never Force Native FP8 or cu130 Wheels on A800 (sm_80)!"), lang),
        size=9.8,
        fill=ACCENT_RED,
        weight=700,
    )
    ban_lines = wrap_text_lang(
        T(
            "Ampere (sm_80) 无硬件原生 FP8 乘加指令，强启原生 FP8 会触发软件反量化倒挂甚至核函数报错；且 CUDA 12.4 驱动基线安装 cu130 轮子将直接导致运行时崩溃。",
            "Ampere (sm_80) lacks native FP8 MMA instructions (forcing FP8 slows down or errors), and cu130 wheels fail on the CUDA 12.4 driver baseline.",
        ),
        lw - 20.0,
        lang,
        font_size=9.6,
    )
    canvas.multiline_text(lx + 10.0, ban_y + 33.0, ban_lines, size=9.6, line_height=1.32, fill=PALETTE["ink"])

    # RIGHT PANEL B: 3-Subsystem Heterogeneous Quantization + 4 Audio Degradation Probes
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 三子系统异构量化与 4 项音频退化探针门禁", "B. 3-Subsystem Quantization & 4 Audio Degradation Probes"), lang),
        role="decode",
        badge="4 Quality Probes",
        lang=lang,
    )

    # Top Sub-box: 3-Subsystem Heterogeneous Bit Allocation
    sub_y = ry + 2.0
    sub_h = 182.0
    canvas.rect(rx, sub_y, rw, sub_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.5)
    canvas.text(rx + 10.0, sub_y + 15.0, pick_text(T("1. 三子系统异构比特分配铁律（绝不整机一刀切 INT4）", "1. 3-Subsystem Heterogeneous Bit Allocation (Never Uniform INT4)"), lang), size=9.8, fill=role_style("decode")["text"], weight=700)

    subsys = [
        ("backbone", T("Thinker 骨干 (85-92% 权重)", "Thinker Backbone (85-92%)"), "FP8 / W4A16", T("云端 FP8/INT8 或 W4A16 Marlin；端侧 Q4_K_M，必过情绪探针", "Cloud FP8/W4A16 Marlin; edge Q4_K_M; must pass affect probe")),
        ("encode", T("Talker & 音频编码器 (5-10%)", "Talker & Audio Enc (5-10%)"), "BF16 / FP8", T("守住 BF16/FP16、FP8 或动态 INT8（QAT 下 W4A8），禁 W4A4", "Keep BF16/FP8 or dyn INT8 (QAT W4A8); forbid W4A4")),
        ("accent_red", T("Codec 解码器 & Vocoder (1-6%)", "Codec Dec & Vocoder (1-6%)"), "FP16 / FP32", T("默认 FP16/FP32，严禁粗暴 INT4（省不到 3% 显存却毁听感！）", "Default FP16/FP32; NO brute INT4 (<3% RAM saved, severe buzz!)")),
    ]
    sy_h = 44.0
    sy_g = 7.0
    for si, (srole, sname, sbit, sdesc) in enumerate(subsys):
        sy = sub_y + 28.0 + si * (sy_h + sy_g)
        sst = role_style(srole)
        canvas.rect(rx + 10.0, sy, rw - 20.0, sy_h, fill=sst["tint"], stroke=sst["stroke"], stroke_width=1.1, rx=4.5)
        canvas.text(rx + 18.0, sy + 14.0, pick_text(sname, lang), size=9.6, fill=sst["text"], weight=700)
        draw_arch_badge(canvas, rx + rw - 16.0, sy + 14.0, sbit, role=srole, lang=lang, font_size=9.5, anchor="end")
        canvas.text(rx + 18.0, sy + 32.0, pick_text(sdesc, lang), size=9.5, fill=PALETTE["ink_2"])

    # Bottom Sub-box: 4 Audio Degradation Probes (2 x 2 Grid)
    pr_y = sub_y + sub_h + 12.0
    pr_h = 250.0
    canvas.rect(rx, pr_y, rw, pr_h, fill=PALETTE["panel"], stroke=role_style("output")["border_soft"], stroke_width=1.0, rx=5.5)
    canvas.text(rx + 10.0, pr_y + 15.0, pick_text(T("2. 四项音频量化退化探针门禁（全过方准发布）", "2. Four Audio Quantization Degradation Probes (Mandatory Release Gate)"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)

    probes = [
        (
            "encode",
            T("探针 1 · 声调 f_{0} 偏移", "Probe 1 · Tone f_{0} Drift"),
            T("<= 5 Hz", "<= 5 Hz"),
            T("硬红线 <= 5 Hz：测中文四声与升降问句基频轨迹，拦截低比特激活截断引发的声调发飘与错义。", "Gate <= 5 Hz: Checks tonal f_{0} contours; blocks quantization clipping that warps lexical tone."),
        ),
        (
            "decode",
            T("探针 2 · 擦音 /s/ 畸变", "Probe 2 · /s/ Buzz"),
            T("4-8 kHz", "4-8 kHz"),
            T("硬红线 <= +0.3 pp / 1.5 dB：查 4-8 kHz 清擦音 /s/, /sh/ 高频相位毛刺与金属化伪影。", "Gate <= +0.3 pp / 1.5 dB: Checks 4-8 kHz sibilants (/s/, /sh/) for metallic aliasing & harshness."),
        ),
        (
            "accent_red",
            T("探针 3 · 静音底噪蜂鸣", "Probe 3 · Silence Hum"),
            T("< 5% 归零", "< 5% Zero"),
            T("硬红线 < 5% 归零：零输入/静音段扫频测底噪蜂鸣；Vocoder 粗暴 INT4 在此处立刻暴雷。", "Gate < 5% zeroed: Sweeps silent frames for limit-cycle hum; brute INT4 vocoders fail here."),
        ),
        (
            "backbone",
            T("探针 4 · 副语言情绪衰减", "Probe 4 · Affect Loss"),
            T("<= 1.0 pp", "<= 1.0 pp"),
            T("硬红线 <= 1.0 pp：复测微弱叹息、笑声、气声与反讽重音，防 4-bit 主干抹平副语言线索。", "Gate <= 1.0 pp: Tests sighs, laughs & ironic stress so 4-bit weights do not flatten affect."),
        ),
    ]
    pw_2 = (rw - 20.0 - 10.0) / 2.0
    ph_2 = 100.0
    for pi, (prole, ptitle, pbdg, pdesc) in enumerate(probes):
        col = pi % 2
        row = pi // 2
        px = rx + 10.0 + col * (pw_2 + 10.0)
        py = pr_y + 28.0 + row * (ph_2 + 10.0)
        pst = role_style(prole)
        canvas.rect(px, py, pw_2, ph_2, fill=pst["tint"], stroke=pst["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(px + 8.0, py + 15.0, pick_text(ptitle, lang), size=9.6, fill=pst["text"], weight=700)
        canvas.text(px + pw_2 - 8.0, py + 15.0, pick_text(pbdg, lang), size=9.5, fill=pst["stroke"], weight=700, anchor="end", mono=(lang == "en" or pi != 2))
        plines = wrap_text_lang(pdesc, pw_2 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(px + 8.0, py + 30.0, plines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="decode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# Exported Native Bilingual Registry (10 Vol.3 v3 SVG pairs)
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v3_01_codec_vq_fsq_6interfaces.svg", build_v3_v3_01_codec_vq_fsq_6interfaces),
    ("svg_v3_v3_02_ttfa_4stage_vocoder.svg", build_v3_v3_02_ttfa_4stage_vocoder),
    ("svg_v3_v3_03_16step_mic_to_ear.svg", build_v3_v3_03_16step_mic_to_ear),
    ("svg_v3_v3_04_aec3_vap_2400ms.svg", build_v3_v3_04_aec3_vap_2400ms),
    ("svg_v3_v3_05_moshi_3beat_parallel_tdm.svg", build_v3_v3_05_moshi_3beat_parallel_tdm),
    ("svg_v3_v3_06_bypass_ssm_7models.svg", build_v3_v3_06_bypass_ssm_7models),
    ("svg_v3_v3_07_5frontiers_duplexsla_stepaudio3.svg", build_v3_v3_07_5frontiers_duplexsla_stepaudio3),
    ("svg_v3_v3_08_6queue_epoch_flush_28s.svg", build_v3_v3_08_6queue_epoch_flush_28s),
    ("svg_v3_v3_09_epd_prefix_rollback.svg", build_v3_v3_09_epd_prefix_rollback),
    ("svg_v3_v3_10_quant_4probes_roofline.svg", build_v3_v3_10_quant_4probes_roofline),
]
