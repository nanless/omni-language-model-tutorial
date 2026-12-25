#!/usr/bin/env python3
"""Deterministic generator and verifier for README hero SVGs.

Generates six bespoke academic-editorial SVGs matching the companion book's
visual design language (warm paper canvas #FAF8F3, subtle dot grid, 6-color
academic palette, accessible <title>/<desc>, and prefers-reduced-motion support):

  - assets/readme/course-cover.svg          (ZH, animated)
  - assets/readme/course-cover-still.svg    (ZH, static fallback)
  - assets/readme/course-cover-en.svg       (EN, animated)
  - assets/readme/course-cover-still-en.svg (EN, static fallback)
  - assets/readme/duplex-compare.svg        (ZH, static schematic)
  - assets/readme/duplex-compare-en.svg     (EN, static schematic)

Usage:
  python3 scripts/generate_readme_svgs.py          # Generate/update all 6 SVGs
  python3 scripts/generate_readme_svgs.py --check  # Read-only byte-exact CI check
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "readme"

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")

# Shared 6-color academic palette + warm paper surfaces (companion repo standard)
PAPER = "#FAF8F3"
BORDER_OUTER = "#D5CFC2"
DOT_COLOR = "#8D8577"
BANNER_BG = "#F1EDE4"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#DDD7CB"
SUBCARD_BG = "#F6F3EC"
SUBCARD_BORDER = "#D8D2C5"

BLUE = "#1F5A92"
TERRACOTTA = "#B84A2E"
TEAL = "#237263"
TEAL_LIGHT = "#3C8E7E"
AMBER = "#A8761A"
PLUM = "#6F4B7E"
INK = "#2A2F35"

INK_TITLE = "#4A4640"
INK_SUB = "#5D5951"
INK_MUTED = "#6E695F"
ARROW_GRAY = "#8A8275"
RULE_LIGHT = "#E6E1D6"

FONT_ZH = "system-ui,-apple-system,'PingFang SC','Microsoft YaHei',sans-serif"
FONT_EN = "'Helvetica Neue',Arial,system-ui,-apple-system,sans-serif"
FONT_MONO = "ui-monospace,SFMono-Regular,Menlo,monospace"


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _speech_wave_path(
    x0: float,
    x1: float,
    y_mid: float,
    amp: float,
    n_pts: int,
    bursts: list[tuple[float, float, float]],
    freq_scale: float = 1.0,
    phase: float = 0.0,
) -> str:
    """Build a deterministic smooth speech-like waveform SVG path."""
    pts: list[str] = []
    width = x1 - x0
    for i in range(n_pts + 1):
        u = i / n_pts
        x = x0 + u * width
        env = 0.0
        for center, sigma, weight in bursts:
            env += weight * math.exp(-0.5 * ((u - center) / sigma) ** 2)
        carrier = (
            0.58 * math.sin(2.0 * math.pi * (8.5 * freq_scale * u) + phase)
            + 0.28 * math.sin(2.0 * math.pi * (17.0 * freq_scale * u) + 0.7 + phase)
            + 0.14 * math.cos(2.0 * math.pi * (26.5 * freq_scale * u) + 1.3)
        )
        y = y_mid - amp * env * carrier
        cmd = "M" if i == 0 else "L"
        pts.append(f"{cmd}{x:.1f} {y:.1f}")
    return " ".join(pts)


def _mel_heatmap_rects(
    x0: float,
    y0: float,
    width: float,
    height: float,
    cols: int = 20,
    rows: int = 6,
) -> list[str]:
    """Deterministic stylized 100 Hz Log-Mel formant heatmap cells."""
    cw = width / cols
    ch = height / rows
    lines: list[str] = []
    for c in range(cols):
        u = (c + 0.5) / cols
        # Two formant tracks smoothly moving across time (vowel trajectory)
        f1 = 1.2 + 0.85 * math.sin(2.0 * math.pi * (0.9 * u + 0.1))
        f2 = 3.7 + 1.15 * math.cos(2.0 * math.pi * (0.8 * u - 0.15))
        burst = (
            0.95 * math.exp(-0.5 * ((u - 0.24) / 0.16) ** 2)
            + 0.85 * math.exp(-0.5 * ((u - 0.62) / 0.15) ** 2)
            + 0.72 * math.exp(-0.5 * ((u - 0.88) / 0.10) ** 2)
        )
        for r in range(rows):
            # Row 0 is high freq (top), row rows-1 is low freq (bottom)
            freq_idx = (rows - 1) - r
            e1 = math.exp(-0.5 * ((freq_idx - f1) / 0.95) ** 2)
            e2 = 0.82 * math.exp(-0.5 * ((freq_idx - f2) / 1.05) ** 2)
            energy = min(1.0, burst * (0.18 + 0.88 * e1 + 0.72 * e2))
            if energy >= 0.78:
                fill, op = TERRACOTTA, 0.84
            elif energy >= 0.56:
                fill, op = AMBER, 0.76
            elif energy >= 0.36:
                fill, op = BLUE, 0.52
            elif energy >= 0.20:
                fill, op = BLUE, 0.24
            else:
                fill, op = "#DDD6C8", 0.42
            rx = x0 + c * cw + 0.7
            ry = y0 + r * ch + 0.7
            rw = max(1.0, cw - 1.4)
            rh = max(1.0, ch - 1.4)
            lines.append(
                f'    <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
                f'rx="1.1" fill="{fill}" opacity="{op:.2f}"/>'
            )
    return lines


def build_course_cover(lang: str, animated: bool) -> str:
    """Render course-cover SVG (viewBox 0 0 980 520) for lang in {'zh', 'en'}."""
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    if is_zh:
        title = "全模态与实时全双工语音语言模型三步核心机制示意图"
        desc = (
            "顶部三步路径以通俗副标题概括全书主线。左上方展示 24 kHz 连续波形（附 100 Hz 对数梅尔时频视图）"
            "经 Split-RVQ 编码压缩为 12.5 Hz 的 8 路离散码本（CB0 语义 + CB1–7 声学）；左下方展示 Thinker 大脑与 "
            "Talker 嘴巴双流解耦、3D TMRoPE 40 ms 音视时钟、同帧 8 码本帧内多码本残差头 (MTP)（CB0 + CB1 + CB2–7）及因果 "
            "Code2Wav 流式合成；右侧以同色图例对比级联管线 1150 ms 与原生全双工 320 ms 延迟瀑布，并展示回馈词保流与真实打断 150 ms 让话及 KV 回滚。"
        )
        step1 = "01 · 连续声波 → 12.5 Hz 离散码"
        step1_sub = "把声音切块编码（说啥 + 音色）"
        step2 = "02 · Thinker–Talker + 3D TMRoPE"
        step2_sub = "大脑思考 + 嘴巴流式发声"
        step3 = "03 · 原生全双工 320 ms 交互"
        step3_sub = "像真人边听边聊 · 不误断 · 秒让话"
        banner_fs = "12.0"
        banner_sub_fs = "10.2"

        p1_title = "声学编解码 · 24 kHz 波形 → 12.5 Hz Split-RVQ"
        p1_badge = "1920× 压缩 · 8 码本 · 80 ms/帧"
        p1_pcm_cue = "原始声波"
        p1_mel_arrow = "↓ STFT 时频视图（参考）"
        p1_cap_l = "连续声波与时频视图"
        p1_enc_sub = "分层残差量化"
        p1_enc_cb0 = "CB0 语义"
        p1_enc_cb1 = "CB1–7 声学"
        p1_enc_tot = "共 8 路码本"
        p1_cap_r = "8 路码本：CB0 语义(说啥) + CB1–7 声学(音色)"

        p2_title = "多流主干 · Thinker–Talker 解耦与流式合成"
        p2_badge = "3D TMRoPE · 40 ms 时钟 · 8 码本"
        p2_thinker_hdr = "Thinker (大脑)"
        p2_tmrope_lbl = "3D TMRoPE · 40 ms 音视时钟"
        p2_aud_lbl = "听A"
        p2_vid_lbl = "视V"
        p2_tok_lbls = ("词1", "词2", "词3")
        p2_thinker_sub1 = "理解音视频 · 专注文本推理"
        p2_thinker_sub2_svg = '隐态 h<tspan dy="2" font-size="8.4">t</tspan><tspan dy="-2"> / 语义桥接</tspan>'
        p2_talker_hdr = "Talker (帧内残差头 MTP)"
        p2_frame_t = "帧 t (同帧)"
        p2_mtp_cb0 = "语义 809"
        p2_mtp_cb1 = "声学 518"
        p2_mtp_cb2 = "残差 2–7"
        p2_talker_sub = "帧内多码本残差头 (MTP) · 8 码本"
        p2_voc_sub = "因果声码器"
        p2_footer = "解耦优势：隔离声学梯度、显著压低输出侧语音税，按 80 ms 帧流式出声"

        p3_title = "延迟瀑布对比与全双工重叠交互"
        p3_sub = "级联 1150 ms vs 原生全双工 320 ms（快 3.59×）"
        p3_human = "人类轮次停顿 ~200 ms"
        p3_cas_lbl = "级联管线 (Cascade)"
        p3_dup_lbl = "原生全双工 (Native)"
        p3_dup_pill = "320 ms · 快 3.59×"
        p3_ov_title = "双通道重叠 · 回馈词 vs 真实打断"
        p3_user = "用户"
        p3_sys = "系统"
        p3_bc_tag = "回馈词“嗯”"
        p3_bi_tag = "打断 · 回滚"
        p3_bul1 = "● 回馈词（嗯/对）：系统持续输出不误断"
        p3_bul2 = "● 真实打断：回滚 KV 记忆，150 ms 让话"
    else:
        title = "End-to-End Architecture of Omni and Full-Duplex Speech Language Models"
        desc = (
            "Three-stage overview with plain-language subtitles: top-left compresses a 24 kHz "
            "waveform (paired with a 100 Hz Log-Mel spectral view) via Split-RVQ into 8 discrete "
            "12.5 Hz codebooks (CB0 semantic plus CB1–7 acoustic); bottom-left bridges a 40 ms "
            "3D TMRoPE Thinker into a same-frame 8-codebook residual Talker head (MTP: CB0, CB1, CB2–7) "
            "and causal Code2Wav vocoder; right uses color-matched legends to compare the 1150 ms "
            "cascaded latency waterfall against 320 ms native full-duplex (3.59x faster) plus "
            "backchannel preservation vs. 150 ms barge-in yield with KV rollback."
        )
        step1 = "01 · Wave → 12.5 Hz Codec Tokens"
        step1_sub = "Slice audio into words + timbre"
        step2 = "02 · Thinker–Talker + 3D TMRoPE"
        step2_sub = "LLM brain + streaming speech mouth"
        step3 = "03 · Native Full-Duplex 320 ms"
        step3_sub = "Listen while speaking · fast barge-in"
        banner_fs = "11.6"
        banner_sub_fs = "10.0"

        p1_title = "Acoustic Codec · 24 kHz Wave → 12.5 Hz Split-RVQ"
        p1_badge = "1920× hop · 8 CBs · 80 ms"
        p1_pcm_cue = "raw wave"
        p1_mel_arrow = "↓ STFT spectral view"
        p1_cap_l = "Continuous Wave & Mel View"
        p1_enc_sub = "Split Codec"
        p1_enc_cb0 = "CB0 Sem."
        p1_enc_cb1 = "CB1–7 Aco."
        p1_enc_tot = "8 codebooks"
        p1_cap_r = "8 CBs: CB0 Semantic (words) + CB1–7 Acoustic"

        p2_title = "Dual-Stream Backbone · Thinker–Talker + Code2Wav"
        p2_badge = "3D TMRoPE · 40 ms tick · 8 CBs"
        p2_thinker_hdr = "Thinker (Brain)"
        p2_tmrope_lbl = "3D TMRoPE · 40 ms clock"
        p2_aud_lbl = "Aud"
        p2_vid_lbl = "Vid"
        p2_tok_lbls = ("T1", "T2", "T3")
        p2_thinker_sub1 = "Multimodal LLM reasoning"
        p2_thinker_sub2_svg = 'Hidden h<tspan dy="2" font-size="8.4">t</tspan><tspan dy="-2"> / semantic bridge</tspan>'
        p2_talker_hdr = "Talker (8-CB MTP Head)"
        p2_frame_t = "Frame t"
        p2_mtp_cb0 = "Sem 809"
        p2_mtp_cb1 = "Aco 518"
        p2_mtp_cb2 = "Res 2–7"
        p2_talker_sub = "Same-frame 8-CB Residual Head (MTP)"
        p2_voc_sub = "Causal Voc."
        p2_footer = "Isolates acoustic gradients to curb output voice tax while streaming 80 ms chunks"

        p3_title = "Latency Waterfall & Full-Duplex Overlap"
        p3_sub = "Cascade 1150 ms vs Native 320 ms (3.59× faster)"
        p3_human = "Human pause ~200 ms"
        p3_cas_lbl = "Cascade Pipeline"
        p3_dup_lbl = "Native Full-Duplex"
        p3_dup_pill = "320 ms · 3.59× faster"
        p3_ov_title = "Dual-Channel · Backchannel vs Barge-in"
        p3_user = "User"
        p3_sys = "Sys."
        p3_bc_tag = "Backchannel"
        p3_bi_tag = "Barge-in"
        p3_bul1 = '● Backchannel ("uh-huh"): keeps talking'
        p3_bul2 = "● True barge-in: KV rollback, 150 ms yield"

    # Style block: animated version includes pure-CSS @keyframes + explicit reduced-motion guard
    if animated:
        style_block = """  <style>
    .scan-line { opacity: 0; }
    .tok-pulse { opacity: 1; }
    .bridge-dot { opacity: 0; }
    .duplex-dot { opacity: 0; }
    @media (prefers-reduced-motion: no-preference) {
      .scan-line {
        opacity: 0.78;
        animation: omni-scan 3.6s linear infinite;
      }
      .tok-col-0 { animation: omni-tok 3.6s ease-in-out infinite 0.00s; }
      .tok-col-1 { animation: omni-tok 3.6s ease-in-out infinite 0.72s; }
      .tok-col-2 { animation: omni-tok 3.6s ease-in-out infinite 1.44s; }
      .tok-col-3 { animation: omni-tok 3.6s ease-in-out infinite 2.16s; }
      .tok-col-4 { animation: omni-tok 3.6s ease-in-out infinite 2.88s; }
      .bridge-dot {
        opacity: 0;
        animation: omni-bridge 2.4s ease-in-out infinite;
      }
      .duplex-dot {
        opacity: 0;
        animation: omni-duplex 2.8s ease-out infinite;
      }
      @keyframes omni-scan {
        0% { transform: translateX(0px); opacity: 0.15; }
        10% { opacity: 0.82; }
        90% { opacity: 0.82; }
        100% { transform: translateX(136px); opacity: 0.15; }
      }
      @keyframes omni-tok {
        0%, 100% { opacity: 0.88; }
        16% { opacity: 1; }
        34% { opacity: 0.88; }
      }
      @keyframes omni-bridge {
        0% { transform: translateX(0px); opacity: 0; }
        18% { opacity: 0.95; }
        78% { opacity: 0.95; }
        100% { transform: translateX(22px); opacity: 0; }
      }
      @keyframes omni-duplex {
        0%, 100% { opacity: 0.25; }
        45% { opacity: 1; }
      }
    }
    @media (prefers-reduced-motion: reduce) {
      .scan-line, .tok-col-0, .tok-col-1, .tok-col-2, .tok-col-3, .tok-col-4,
      .bridge-dot, .duplex-dot {
        animation: none !important;
      }
      .scan-line, .bridge-dot, .duplex-dot { opacity: 0; }
    }
  </style>"""
    else:
        style_block = """  <style>
    .scan-line, .bridge-dot, .duplex-dot { display: none; }
  </style>"""

    # Panel 1 waveforms & Log-Mel cells
    pcm_path = _speech_wave_path(
        x0=35,
        x1=173,
        y_mid=140,
        amp=16.5,
        n_pts=96,
        bursts=[(0.24, 0.12, 1.0), (0.60, 0.13, 0.90), (0.86, 0.08, 0.72)],
        freq_scale=1.2,
    )
    mel_cells = "\n".join(_mel_heatmap_rects(x0=35, y0=206, width=138, height=40, cols=20, rows=6))

    # Panel 1 Split-RVQ token grid (5 frames x 4 rows covering 8 codebooks: CB0 + CB1–7)
    cb0_ids = ["412", "809", "104", "627", "953"]
    cb1_ids = ["073", "518", "294", "841", "162"]
    cb2_ids = ["319", "642", "088", "475", "910"]
    cb7_ids = ["128", "704", "531", "219", "684"]
    col_xs = [372, 411, 450, 489, 528]
    tick_ms = ["0", "80", "160", "240", "320"]

    tok_lines: list[str] = []
    for idx, (cx, t_lbl) in enumerate(zip(col_xs, tick_ms)):
        cls = f' class="tok-pulse tok-col-{idx}"' if animated else ""
        tok_lines.append(
            f'    <text x="{cx + 16.5:.1f}" y="116" text-anchor="middle" fill="{INK_MUTED}" '
            f'font-family="{FONT_MONO}" font-size="10.0">{t_lbl}</text>'
        )
        tok_lines.append(f"    <g{cls}>")
        # CB0 semantic pill (deep blue)
        tok_lines.append(
            f'      <rect x="{cx}" y="124" width="33" height="23" rx="4" fill="{BLUE}"/>'
            f'<text x="{cx + 16.5:.1f}" y="139.5" text-anchor="middle" fill="#FFFFFF" '
            f'font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{cb0_ids[idx]}</text>'
        )
        # CB1 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="161" width="33" height="21" rx="3.5" fill="#EDD29A" '
            f'stroke="{AMBER}" stroke-width="0.9"/>'
            f'<text x="{cx + 16.5:.1f}" y="175" text-anchor="middle" fill="#5D3E08" '
            f'font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{cb1_ids[idx]}</text>'
        )
        # CB2 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="186" width="33" height="21" rx="3.5" fill="#F5E3BD" '
            f'stroke="{AMBER}" stroke-width="0.8"/>'
            f'<text x="{cx + 16.5:.1f}" y="200" text-anchor="middle" fill="#6F4C10" '
            f'font-family="{FONT_MONO}" font-size="10.0" font-weight="600">{cb2_ids[idx]}</text>'
        )
        # CB3..7 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="211" width="33" height="21" rx="3.5" fill="#FAF0DC" '
            f'stroke="#C79E49" stroke-width="0.8" stroke-dasharray="2.5 1.5"/>'
            f'<text x="{cx + 16.5:.1f}" y="225" text-anchor="middle" fill="#7D5C1F" '
            f'font-family="{FONT_MONO}" font-size="10.0">{cb7_ids[idx]}</text>'
        )
        tok_lines.append("    </g>")
    tok_svg = "\n".join(tok_lines)

    # Panel 2 Code2Wav output wave
    voc_wave = _speech_wave_path(
        x0=484,
        x1=560,
        y_mid=406,
        amp=14.5,
        n_pts=48,
        bursts=[(0.30, 0.16, 0.95), (0.72, 0.17, 1.0)],
        freq_scale=1.1,
        phase=0.4,
    )

    # Panel 3 latency waterfall geometry (0..1200 ms -> x=614..938, 0.27 px/ms)
    x_zero = 614.0
    scale = 0.27
    x_200 = x_zero + 200.0 * scale  # 668.0

    cas_segs = [
        ("VAD", 300.0, AMBER, "300"),
        ("ASR", 200.0, PLUM, "200"),
        ("LLM", 350.0, BLUE, "350"),
        ("TTS", 220.0, TERRACOTTA, "220"),
        ("Net", 80.0, INK_SUB, "80"),
    ]
    cas_bars: list[str] = []
    cur = x_zero
    for idx, (lbl, ms, color, val_txt) in enumerate(cas_segs):
        w = ms * scale
        rx_attr = ' rx="3"' if idx in (0, len(cas_segs) - 1) else ""
        cas_bars.append(
            f'    <rect x="{cur:.1f}" y="153" width="{w:.1f}" height="28"{rx_attr} '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="0.9"/>'
        )
        mid = cur + w / 2.0
        if w >= 50:
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="165.5" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{lbl}</text>'
            )
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="177.5" text-anchor="middle" fill="#FAF8F3" '
                f'font-family="{FONT_MONO}" font-size="9.6">{val_txt}</text>'
            )
        else:
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="171.0" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="{FONT_MONO}" font-size="9.6" font-weight="700">{val_txt}</text>'
            )
        cur += w
    cas_bars_svg = "\n".join(cas_bars)

    # Color-matched legend swatches for Cascade row (exact fill match to plotted bars)
    cas_leg_items = [
        (614.0, AMBER, "VAD 300"),
        (682.0, PLUM, "ASR 200"),
        (750.0, BLUE, "LLM 350"),
        (818.0, TERRACOTTA, "TTS 220"),
        (886.0, INK_SUB, "Net 80"),
    ]
    cas_leg_lines: list[str] = []
    for lx, color, txt in cas_leg_items:
        cas_leg_lines.append(
            f'    <rect x="{lx:.1f}" y="189.0" width="7.0" height="7.0" rx="1.4" fill="{color}" stroke="#FFFFFF" stroke-width="0.5"/>'
            f'<text x="{lx + 9.5:.1f}" y="196.2" fill="{color}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700" '
            f'paint-order="stroke" stroke="{CARD_BG}" stroke-width="3" stroke-linejoin="round">{txt}</text>'
        )
    cas_leg_svg = "\n".join(cas_leg_lines)

    dup_segs = [
        ("Codec 80", 80.0, BLUE),
        ("Step 100", 100.0, TEAL),
        ("Voc 60", 60.0, TEAL_LIGHT),
        ("Net 80", 80.0, INK_SUB),
    ]
    dup_bars: list[str] = []
    cur = x_zero
    for idx, (_lbl, ms, color) in enumerate(dup_segs):
        w = ms * scale
        rx_attr = ' rx="3"' if idx in (0, len(dup_segs) - 1) else ""
        dup_bars.append(
            f'    <rect x="{cur:.1f}" y="224" width="{w:.1f}" height="28"{rx_attr} '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="0.8"/>'
        )
        cur += w
    dup_bars_svg = "\n".join(dup_bars)

    # Color-matched legend swatches for Native Full-Duplex row (exact fill match to plotted bars)
    dup_leg_items = [
        (614.0, BLUE, "Codec 80"),
        (696.0, TEAL, "Step 100"),
        (780.0, TEAL_LIGHT, "Voc 60"),
        (852.0, INK_SUB, "Net 80"),
    ]
    dup_leg_lines: list[str] = []
    for lx, color, txt in dup_leg_items:
        dup_leg_lines.append(
            f'    <rect x="{lx:.1f}" y="260.0" width="7.0" height="7.0" rx="1.4" fill="{color}" stroke="#FFFFFF" stroke-width="0.5"/>'
            f'<text x="{lx + 9.5:.1f}" y="267.2" fill="{color}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700" '
            f'paint-order="stroke" stroke="{CARD_BG}" stroke-width="3" stroke-linejoin="round">{txt}</text>'
        )
    dup_leg_svg = "\n".join(dup_leg_lines)

    # Panel 3 dual-channel overlap waves (x: 662..934)
    ov_user_bc = _speech_wave_path(
        x0=704,
        x1=772,
        y_mid=372,
        amp=8.0,
        n_pts=30,
        bursts=[(0.50, 0.24, 0.95)],
        freq_scale=0.95,
    )
    ov_user_bi = _speech_wave_path(
        x0=832,
        x1=924,
        y_mid=372,
        amp=12.5,
        n_pts=44,
        bursts=[(0.30, 0.19, 1.0), (0.72, 0.20, 0.92)],
        freq_scale=1.1,
        phase=0.5,
    )
    ov_sys_wave = _speech_wave_path(
        x0=664,
        x1=848,
        y_mid=414,
        amp=11.5,
        n_pts=80,
        bursts=[(0.16, 0.12, 0.95), (0.48, 0.16, 0.98), (0.80, 0.14, 0.88)],
        freq_scale=1.35,
        phase=1.0,
    )

    dup_pill_w = 156 if is_zh else 172
    dup_pill_tx = 708 + 16 + (dup_pill_w - 16) / 2.0
    p1_cap_r_fs = "10.2" if is_zh else "10.0"
    p2_footer_fs = "10.2" if is_zh else "10.0"
    p3_bul_fs = "10.2" if is_zh else "10.0"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" class="omni-cover" viewBox="0 0 980 520" role="img" aria-labelledby="omni-cover-title omni-cover-desc">
  <title id="omni-cover-title">{_xml_escape(title)}</title>
  <desc id="omni-cover-desc">{_xml_escape(desc)}</desc>
  <defs>
    <pattern id="course-dots" width="18" height="18" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="{DOT_COLOR}" opacity=".24"/>
    </pattern>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.2L9 5L0 8.8Z" fill="{ARROW_GRAY}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.2L9 5L0 8.8Z" fill="{BLUE}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.2L9 5L0 8.8Z" fill="{AMBER}"/>
    </marker>
    <marker id="arr-plum" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.2L9 5L0 8.8Z" fill="{PLUM}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.2L9 5L0 8.8Z" fill="{TEAL}"/>
    </marker>
  </defs>
{style_block}
  <!-- Outer warm paper canvas + subtle dot grid -->
  <rect x="1" y="1" width="978" height="518" rx="10" fill="{PAPER}" stroke="{BORDER_OUTER}" stroke-width="1.5"/>
  <rect x="2" y="2" width="976" height="516" rx="9" fill="url(#course-dots)"/>

  <!-- Top 3-step pipeline banner with plain-language beginner subtitles -->
  <rect x="16" y="10" width="948" height="48" rx="6" fill="{BANNER_BG}" stroke="{CARD_BORDER}"/>
  <g font-family="{font}" text-anchor="middle">
    <text x="168" y="28.5" fill="{BLUE}" font-size="{banner_fs}" font-weight="700">{_xml_escape(step1)}</text>
    <text x="168" y="47.5" fill="{INK_SUB}" font-size="{banner_sub_fs}" font-weight="600">{_xml_escape(step1_sub)}</text>
    <text x="328" y="38.0" fill="{ARROW_GRAY}" font-size="12.0" font-weight="700">──▶</text>
    <text x="490" y="28.5" fill="{TEAL}" font-size="{banner_fs}" font-weight="700">{_xml_escape(step2)}</text>
    <text x="490" y="47.5" fill="{INK_SUB}" font-size="{banner_sub_fs}" font-weight="600">{_xml_escape(step2_sub)}</text>
    <text x="652" y="38.0" fill="{ARROW_GRAY}" font-size="12.0" font-weight="700">──▶</text>
    <text x="814" y="28.5" fill="{TERRACOTTA}" font-size="{banner_fs}" font-weight="700">{_xml_escape(step3)}</text>
    <text x="814" y="47.5" fill="{INK_SUB}" font-size="{banner_sub_fs}" font-weight="600">{_xml_escape(step3_sub)}</text>
  </g>

  <!-- PANEL 1 (Left-Top): Continuous 24 kHz Waveform (+ 100 Hz Mel view) -> Split-RVQ 12.5 Hz (8 CBs) -->
  <rect x="16" y="66" width="568" height="224" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="30" y="88" fill="{INK_TITLE}" font-family="{font}" font-size="12.2" font-weight="700">{_xml_escape(p1_title)}</text>
  <text x="570" y="88" text-anchor="end" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_xml_escape(p1_badge)}</text>

  <!-- Stage A: 24 kHz PCM (primary encoder input) + 100 Hz Log-Mel (spectral reference view) -->
  <rect x="28" y="99" width="152" height="66" rx="6" fill="{PAPER}" stroke="{BLUE}" stroke-opacity=".45" stroke-width="1.1"/>
  <text x="35" y="114" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">24 kHz PCM</text>
  <text x="173" y="114" text-anchor="end" fill="{INK_MUTED}" font-family="{font}" font-size="10.0">{_xml_escape(p1_pcm_cue)}</text>
  <path d="M35 140H173" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <path d="{pcm_path}" fill="none" stroke="{BLUE}" stroke-width="1.7" stroke-linejoin="round"/>

  <text x="104" y="180" text-anchor="middle" fill="{INK_MUTED}" font-family="{font}" font-size="10.0">{_xml_escape(p1_mel_arrow)}</text>

  <rect x="28" y="187" width="152" height="66" rx="6" fill="{PAPER}" stroke="{SUBCARD_BORDER}" stroke-dasharray="3 2"/>
  <text x="35" y="201" fill="{AMBER}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">100 Hz Log-Mel</text>
  <g>
{mel_cells}
  </g>
  <line class="scan-line" x1="36" y1="120" x2="36" y2="160" stroke="{TEAL}" stroke-width="2" stroke-linecap="round"/>
  <line class="scan-line" x1="36" y1="206" x2="36" y2="246" stroke="{TEAL}" stroke-width="2" stroke-linecap="round"/>
  <text x="104" y="274" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="10.4" font-weight="600">{_xml_escape(p1_cap_l)}</text>

  <!-- Stage B: Direct linear flow 24 kHz PCM -> Split-RVQ Encoder -->
  <path d="M180 132H190V165H198" fill="none" stroke="{BLUE}" stroke-width="1.65" marker-end="url(#arr-blue)"/>
  <rect x="200" y="114" width="90" height="118" rx="7" fill="{INK}" stroke="#555B64" stroke-width="1.2"/>
  <text x="245" y="135" text-anchor="middle" fill="{PAPER}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">Split-RVQ</text>
  <text x="245" y="152" text-anchor="middle" fill="#D5CFC2" font-family="{font}" font-size="10.0">{_xml_escape(p1_enc_sub)}</text>
  <path d="M210 161H280" stroke="#555B64" stroke-width="1"/>
  <text x="245" y="178" text-anchor="middle" fill="#89C9E8" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_xml_escape(p1_enc_cb0)}</text>
  <text x="245" y="196" text-anchor="middle" fill="#EFC97D" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_xml_escape(p1_enc_cb1)}</text>
  <text x="245" y="215" text-anchor="middle" fill="#C7C1B5" font-family="{font}" font-size="10.0">{_xml_escape(p1_enc_tot)}</text>

  <!-- Split arrows from Encoder to Semantic CB0 and Acoustic CB1–7 -->
  <path d="M290 148H300V136H308" fill="none" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <path d="M290 192H300V196H308" fill="none" stroke="{AMBER}" stroke-width="1.6" marker-end="url(#arr-amber)"/>

  <!-- Stage C: 12.5 Hz Discrete Token Grid (8 codebooks: CB0 + CB1–7) -->
  <rect x="310" y="99" width="260" height="154" rx="6" fill="{PAPER}" stroke="{SUBCARD_BORDER}"/>
  <text x="318" y="116" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="10.0" font-weight="600">t(ms)</text>
  <text x="318" y="140" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">CB0</text>
  <path d="M316 154H562" stroke="{BORDER_OUTER}" stroke-width="1" stroke-dasharray="3 3"/>
  <text x="318" y="175" fill="{AMBER}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">CB1</text>
  <text x="318" y="200" fill="{AMBER}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">CB2</text>
  <text x="318" y="225" fill="{AMBER}" font-family="{FONT_MONO}" font-size="9.8" font-weight="600">CB3–7</text>
  <g>
{tok_svg}
  </g>
  <text x="440" y="274" text-anchor="middle" fill="{BLUE}" font-family="{font}" font-size="{p1_cap_r_fs}" font-weight="700">{_xml_escape(p1_cap_r)}</text>

  <!-- PANEL 2 (Left-Bottom): Thinker-Talker + 3D TMRoPE -> Unified 8-CB Head -> Causal Code2Wav -->
  <rect x="16" y="298" width="568" height="210" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="30" y="320" fill="{INK_TITLE}" font-family="{font}" font-size="12.2" font-weight="700">{_xml_escape(p2_title)}</text>
  <text x="570" y="320" text-anchor="end" fill="{PLUM}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_xml_escape(p2_badge)}</text>

  <!-- Thinker Card -->
  <rect x="28" y="332" width="184" height="140" rx="7" fill="#F8F5FA" stroke="{PLUM}" stroke-width="1.35"/>
  <text x="37" y="351" fill="{PLUM}" font-family="{font}" font-size="10.8" font-weight="700">{_xml_escape(p2_thinker_hdr)}</text>
  <text x="203" y="351" text-anchor="end" fill="{PLUM}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">LLM</text>
  <rect x="36" y="360" width="168" height="24" rx="4" fill="#EFE8F4" stroke="#CBB7D7" stroke-width="0.9"/>
  <text x="120" y="376" text-anchor="middle" fill="{PLUM}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(p2_tmrope_lbl)}</text>

  <!-- Multimodal input chips -> Text token chips -->
  <g font-family="{font}" font-size="10.0" font-weight="700" text-anchor="middle">
    <rect x="36" y="393" width="32" height="22" rx="3.5" fill="{BLUE}"/>
    <text x="52" y="408" fill="#FFFFFF">{_xml_escape(p2_aud_lbl)}</text>
    <rect x="72" y="393" width="32" height="22" rx="3.5" fill="{TEAL}"/>
    <text x="88" y="408" fill="#FFFFFF">{_xml_escape(p2_vid_lbl)}</text>
    <text x="112.5" y="408" fill="{ARROW_GRAY}" font-size="10.6">→</text>
    <rect x="121" y="393" width="25" height="22" rx="3.5" fill="{PLUM}"/>
    <text x="133.5" y="408" fill="#FFFFFF">{_xml_escape(p2_tok_lbls[0])}</text>
    <rect x="150" y="393" width="25" height="22" rx="3.5" fill="{PLUM}"/>
    <text x="162.5" y="408" fill="#FFFFFF">{_xml_escape(p2_tok_lbls[1])}</text>
    <rect x="179" y="393" width="25" height="22" rx="3.5" fill="{PLUM}" opacity=".84"/>
    <text x="191.5" y="408" fill="#FFFFFF">{_xml_escape(p2_tok_lbls[2])}</text>
  </g>
  <text x="120" y="436" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="10.0">{_xml_escape(p2_thinker_sub1)}</text>
  <text x="120" y="456" text-anchor="middle" fill="{PLUM}" font-family="{font}" font-size="10.0" font-weight="700">{p2_thinker_sub2_svg}</text>

  <!-- Hidden-state bridge Thinker -> Talker -->
  <path d="M212 402H236" fill="none" stroke="{PLUM}" stroke-width="1.8" marker-end="url(#arr-plum)"/>
  <circle class="bridge-dot" cx="213" cy="402" r="3.4" fill="{PLUM}"/>
  <text x="225" y="391" text-anchor="middle" fill="{PLUM}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">h<tspan dy="2" font-size="8.4">t</tspan></text>

  <!-- Talker Card (Unified 8-Codebook Same-Frame Residual Head: CB0 + CB1 + CB2-7) -->
  <rect x="240" y="332" width="214" height="140" rx="7" fill="#F1F8F6" stroke="{TEAL}" stroke-width="1.35"/>
  <text x="249" y="351" fill="{TEAL}" font-family="{font}" font-size="10.6" font-weight="700">{_xml_escape(p2_talker_hdr)}</text>
  <text x="446" y="351" text-anchor="end" fill="{TEAL}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">12.5 Hz</text>

  <!-- Unified 8-CB same-frame residual grid matching Panel 1 tokens (412/073/319 -> 809/518/2-7) -->
  <g font-weight="700">
    <!-- Column headers -->
    <text x="316" y="369" text-anchor="middle" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="10.0" font-weight="600">t-1</text>
    <text x="402" y="369" text-anchor="middle" fill="{TEAL}" font-family="{font}" font-size="10.0">{_xml_escape(p2_frame_t)}</text>

    <!-- Row labels (8 codebooks total: CB0 + CB1 + CB2-7) -->
    <text x="248" y="389" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.0">CB0</text>
    <text x="248" y="413" fill="{TEAL}" font-family="{FONT_MONO}" font-size="10.0">CB1</text>
    <text x="248" y="437" fill="{AMBER}" font-family="{FONT_MONO}" font-size="9.8">CB2–7</text>

    <!-- Same-frame 8-CB dashed highlight box around frame column t -->
    <rect x="358" y="373" width="88" height="74" rx="4" fill="{TEAL}" fill-opacity=".07" stroke="{TEAL}" stroke-width="1.15" stroke-dasharray="3 2"/>

    <!-- Column t-1 pills (echoing Panel 1 frame 0 tokens) -->
    <rect x="293" y="376" width="46" height="18" rx="3" fill="{BLUE}" opacity=".86"/>
    <text x="316" y="389" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_MONO}" font-size="10.0">412</text>
    <rect x="293" y="400" width="46" height="18" rx="3" fill="{TEAL}" opacity=".86"/>
    <text x="316" y="413" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_MONO}" font-size="10.0">073</text>
    <rect x="293" y="424" width="46" height="18" rx="3" fill="{AMBER}" opacity=".86"/>
    <text x="316" y="437" text-anchor="middle" fill="#FFFFFF" font-family="{FONT_MONO}" font-size="10.0">319…</text>

    <text x="348.5" y="413" text-anchor="middle" fill="{ARROW_GRAY}" font-family="{FONT_MONO}" font-size="10.6">→</text>

    <!-- Column t pills (same-frame residual CB0 -> CB1 -> CB2-7) -->
    <rect x="363" y="376" width="78" height="18" rx="3" fill="{BLUE}"/>
    <text x="402" y="389" text-anchor="middle" fill="#FFFFFF" font-family="{font}" font-size="10.0">{_xml_escape(p2_mtp_cb0)}</text>

    <path d="M402 394.5V399.0M399.8 397.2L402 399.5L404.2 397.2" fill="none" stroke="{TEAL}" stroke-width="1.15" stroke-linecap="round" stroke-linejoin="round"/>

    <rect x="363" y="400" width="78" height="18" rx="3" fill="{TEAL}"/>
    <text x="402" y="413" text-anchor="middle" fill="#FFFFFF" font-family="{font}" font-size="10.0">{_xml_escape(p2_mtp_cb1)}</text>

    <path d="M402 418.5V423.0M399.8 421.2L402 423.5L404.2 421.2" fill="none" stroke="{AMBER}" stroke-width="1.15" stroke-linecap="round" stroke-linejoin="round"/>

    <rect x="363" y="424" width="78" height="18" rx="3" fill="{AMBER}"/>
    <text x="402" y="437" text-anchor="middle" fill="#FFFFFF" font-family="{font}" font-size="10.0">{_xml_escape(p2_mtp_cb2)}</text>
  </g>
  <text x="347" y="462" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="10.0" font-weight="600">{_xml_escape(p2_talker_sub)}</text>

  <!-- Arrow Talker -> Causal Code2Wav -->
  <path d="M454 402H470" fill="none" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <!-- Causal Code2Wav Card -->
  <rect x="472" y="332" width="100" height="140" rx="7" fill="{PAPER}" stroke="{BLUE}" stroke-width="1.35"/>
  <text x="522" y="351" text-anchor="middle" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">Code2Wav</text>
  <text x="522" y="368" text-anchor="middle" fill="{TEAL}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(p2_voc_sub)}</text>
  <rect x="480" y="377" width="84" height="58" rx="5" fill="{CARD_BG}" stroke="{SUBCARD_BORDER}"/>
  <path d="M484 406H560" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <path d="M522 380V432" stroke="{BORDER_OUTER}" stroke-width="1" stroke-dasharray="2.5 2.5"/>
  <path d="{voc_wave}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>
  <text x="522" y="456" text-anchor="middle" fill="{TEAL}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700">24 kHz · 60 ms</text>

  <text x="30" y="494" fill="{INK_SUB}" font-family="{font}" font-size="{p2_footer_fs}" font-weight="600">{_xml_escape(p2_footer)}</text>

  <!-- PANEL 3 (Right Full-Height): Latency Waterfall (Color-Matched Legends) + Dual-Channel Overlap -->
  <rect x="596" y="66" width="368" height="442" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="612" y="88" fill="{INK_TITLE}" font-family="{font}" font-size="12.2" font-weight="700">{_xml_escape(p3_title)}</text>
  <text x="612" y="108" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="10.2" font-weight="600">{_xml_escape(p3_sub)}</text>

  <!-- Vertical dashed ~200 ms human turn-taking pause line -->
  <line x1="{x_200:.1f}" y1="123" x2="{x_200:.1f}" y2="133" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="3 2.5"/>
  <line x1="{x_200:.1f}" y1="153" x2="{x_200:.1f}" y2="182" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="4 3"/>
  <line x1="{x_200:.1f}" y1="224" x2="{x_200:.1f}" y2="253" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="4 3"/>
  <circle cx="{x_200:.1f}" cy="123" r="2.8" fill="{TEAL}"/>
  <text x="{x_200 + 6:.1f}" y="127" fill="{TEAL}" font-family="{font}" font-size="10.2" font-weight="700">{_xml_escape(p3_human)}</text>

  <!-- Row 1: Cascade Pipeline (1150 ms) -->
  <text x="614" y="146" fill="{TERRACOTTA}" font-family="{font}" font-size="10.8" font-weight="700" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_cas_lbl)}</text>
  <text x="944" y="146" text-anchor="end" fill="{TERRACOTTA}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">1150 ms</text>
  <g>
{cas_bars_svg}
  </g>
  <g>
{cas_leg_svg}
  </g>

  <!-- Row 2: Native Full-Duplex (320 ms) -->
  <text x="614" y="217" fill="{TEAL}" font-family="{font}" font-size="10.8" font-weight="700" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_dup_lbl)}</text>
  <g>
{dup_bars_svg}
  </g>
  <!-- Highlight badge next to 320 ms bar -->
  <rect x="708" y="224" width="{dup_pill_w}" height="28" rx="5" fill="#EBF4F2" stroke="{TEAL}" stroke-width="1.1"/>
  <circle cx="719" cy="238" r="3" fill="{TEAL}" opacity=".35"/>
  <circle class="duplex-dot" cx="719" cy="238" r="3" fill="{TEAL}"/>
  <text x="{dup_pill_tx:.1f}" y="242" text-anchor="middle" fill="{TEAL}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(p3_dup_pill)}</text>
  <g>
{dup_leg_svg}
  </g>

  <!-- Waterfall X-axis (0 .. 1200 ms) -->
  <path d="M614 277H938" stroke="{BORDER_OUTER}" stroke-width="1.1"/>
  <g stroke="{BORDER_OUTER}" stroke-width="1">
    <path d="M614 275v5M668 275v5M776 275v5M884 275v5M938 275v5"/>
  </g>
  <g fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="9.8" text-anchor="middle">
    <text x="614" y="293">0</text>
    <text x="668" y="293" fill="{TEAL}" font-weight="700">200</text>
    <text x="776" y="293">600</text>
    <text x="884" y="293">1000</text>
    <text x="934" y="293">1200ms</text>
  </g>

  <!-- Dual-Channel Overlap Callout Box (Backchannel vs Barge-in) -->
  <rect x="612" y="306" width="336" height="190" rx="6" fill="{SUBCARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="624" y="327" fill="{INK_TITLE}" font-family="{font}" font-size="11.0" font-weight="700">{_xml_escape(p3_ov_title)}</text>

  <!-- Highlight bands for backchannel (amber) and barge-in (terracotta) -->
  <rect x="698" y="337" width="80" height="96" rx="4" fill="{AMBER}" fill-opacity=".12" stroke="{AMBER}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="738" y="351" text-anchor="middle" fill="{AMBER}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(p3_bc_tag)}</text>

  <rect x="826" y="337" width="106" height="96" rx="4" fill="{TERRACOTTA}" fill-opacity=".11" stroke="{TERRACOTTA}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="879" y="351" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(p3_bi_tag)}</text>

  <!-- User & System channel baselines + waveforms -->
  <path d="M662 372H934M662 414H934" stroke="#DDD6C9" stroke-width="1"/>
  <text x="622" y="376" fill="{BLUE}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(p3_user)}</text>
  <text x="622" y="418" fill="{TEAL}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(p3_sys)}</text>

  <path d="{ov_user_bc}" fill="none" stroke="{AMBER}" stroke-width="1.75" stroke-linejoin="round"/>
  <path d="{ov_user_bi}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.95" stroke-linejoin="round"/>
  <path d="{ov_sys_wave}" fill="none" stroke="{TEAL}" stroke-width="1.95" stroke-linejoin="round"/>

  <!-- Barge-in rollback vertical cut marker -->
  <line x1="848" y1="355" x2="848" y2="430" stroke="{TERRACOTTA}" stroke-width="1.6" stroke-dasharray="3 2"/>
  <circle cx="848" cy="414" r="3.6" fill="{TERRACOTTA}" stroke="#FFFFFF" stroke-width="1.3"/>
  <path d="M852 414H930" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="2 3" opacity=".55"/>

  <!-- Two takeaway bullets -->
  <text x="624" y="458" fill="{AMBER}" font-family="{font}" font-size="{p3_bul_fs}" font-weight="700">{_xml_escape(p3_bul1)}</text>
  <text x="624" y="482" fill="{TERRACOTTA}" font-family="{font}" font-size="{p3_bul_fs}" font-weight="700">{_xml_escape(p3_bul2)}</text>
</svg>
"""


def build_duplex_compare(lang: str) -> str:
    """Render duplex-compare SVG (viewBox 0 0 980 376) for lang in {'zh', 'en'}."""
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    if is_zh:
        title = "半双工级联与原生全双工双流交互时序对比图"
        desc = (
            "共享 0 至 3.5 秒时间轴上下对比两种语音交互范式，标注三段真实用户对话气泡："
            "①“帮我算码率”、②“嗯”（礼貌回馈词）、③“等等，改 12.5 Hz!”（真实打断）。"
            "上方半双工级联管线在 0.85 秒用户说完后经历 1150 ms 静默墙，且打断被阻塞截断；"
            "下方原生全双工双流以倾听 (LISTEN)、播报 (SPEAK)、双工保流 (DUAL) 与打断回滚 (ROLLBACK) "
            "状态同步运行用户音频、内心独白与系统音频，320 ms 即开始播报，回馈词不断话，"
            "真实打断在 150 ms 内让话并触发 KV 回滚。"
        )
        b_left = "上：半双工级联（串行等待 1150 ms 静默墙）"
        b_right = "下：原生全双工双流（内心独白 + 320 ms 首响）"
        p1_title = "半双工级联管线（Half-Duplex Cascade）"
        p1_badge = "首响 1150 ms · 轮次锁死"
        ch_user = "用户通道"
        ch_sys = "系统通道"
        ch_user2 = "用户音频"
        ch_mono = "内心独白"
        ch_sys2 = "系统音频"
        dead_title = "1150 ms 静默墙"
        dead_sub = "VAD + ASR + LLM + TTS + Net"
        a_col_cue = "③ 尝试打断（失效）"
        col_lbl = "× 阻塞 / 丢弃缓冲"
        turn_end_lbl = "← 用户说完 (0.85s)"

        p2_title = "原生全双工双流（用户音频 + 内心独白 + 系统音频三轨同步）"
        p2_badge = "首响 320 ms（快 3.59×）· 150 ms 让话"
        bc_badge = "双工保流 (DUAL)"
        bi_badge = "打断回滚 · 150 ms 让话"

        bub1 = "① “帮我算码率”"
        bub2 = "② “嗯”"
        bub3 = "③ “等等，改 12.5 Hz!”"

        tok_listen = "倾听 (LISTEN)"
        tok_speak = "播报 (SPEAK)"
        tok_lead = "先看码率"
        tok_cont = "保流 (DUAL)"
        tok_mid = "再算…"
        tok_rb = "回滚 (ROLLBACK)"
        tok_new1 = "明白，改"
        tok_new2 = "12.5 Hz"
    else:
        title = "Half-Duplex Cascade vs. Native Full-Duplex Dual-Stream Timeline"
        desc = (
            "Aligned 0 to 3.5 second timeline comparing half-duplex cascaded pipelines against "
            "native full-duplex dual-stream speech language models across three user speech bubbles: "
            '(1) "Compute bitrate", (2) "Uh-huh" polite backchannel, and (3) "Wait—use 12.5 Hz!" '
            "true barge-in. Top panel shows 1150 ms serial dead air after 0.85 s and blocked barge-in; "
            "bottom panel synchronizes user audio, inner-monologue states (LISTEN, SPEAK, DUAL, "
            "ROLLBACK), and system audio, replying in 320 ms, keeping speech flowing through the "
            "backchannel, and yielding in 150 ms with KV rollback on true barge-in."
        )
        b_left = "Top: Half-Duplex Cascade (1150 ms Serial Dead Air)"
        b_right = "Bottom: Native Full-Duplex (Inner Monologue · 320 ms)"
        p1_title = "Half-Duplex Cascade Pipeline"
        p1_badge = "1150 ms V2V · Turn-Locked"
        ch_user = "User Ch."
        ch_sys = "System Ch."
        ch_user2 = "User Audio"
        ch_mono = "Monologue"
        ch_sys2 = "System Out"
        dead_title = "1150 ms Serial Dead Air"
        dead_sub = "VAD + ASR + LLM + TTS + Net"
        a_col_cue = "③ Barge-in (ignored)"
        col_lbl = "× Blocked / Drop"
        turn_end_lbl = "← User done (0.85s)"

        p2_title = "Native Full-Duplex Dual-Stream (User + Inner Monologue + System)"
        p2_badge = "320 ms (3.59× faster) · 150 ms yield"
        bc_badge = "Backchannel (DUAL)"
        bi_badge = "Barge-in · 150 ms Yield"

        bub1 = '① "Compute bitrate"'
        bub2 = '② "Uh-huh"'
        bub3 = '③ "Wait—use 12.5 Hz!"'

        tok_listen = "LISTEN"
        tok_speak = "SPEAK"
        tok_lead = "Check rate"
        tok_cont = "DUAL (CONT)"
        tok_mid = "then…"
        tok_rb = "ROLLBACK"
        tok_new1 = "Got it,"
        tok_new2 = "12.5 Hz"

    # Shared time axis mapping: t in [0.0, 3.5] s -> x in [126, 931] (230 px/s)
    def tx(sec: float) -> float:
        return 126.0 + 230.0 * sec

    def speech_bubble(
        cx: float,
        top_y: float,
        w: float,
        label: str,
        stroke: str,
        fill: str,
        txt_color: str,
        fs: str = "10.0",
    ) -> str:
        h = 20.0
        x0 = cx - w / 2.0
        bot = top_y + h
        return (
            f'    <rect x="{x0:.1f}" y="{top_y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>'
            f'<path d="M{cx - 4.0:.1f} {bot - 0.5:.1f} L{cx:.1f} {bot + 4.2:.1f} L{cx + 4.0:.1f} {bot - 0.5:.1f} Z" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.1" stroke-linejoin="round"/>'
            f'<line x1="{cx - 3.5:.1f}" y1="{bot - 0.4:.1f}" x2="{cx + 3.5:.1f}" y2="{bot - 0.4:.1f}" '
            f'stroke="{fill}" stroke-width="1.7"/>'
            f'<text x="{cx:.1f}" y="{top_y + 13.8:.1f}" text-anchor="middle" fill="{txt_color}" '
            f'font-family="{font}" font-size="{fs}" font-weight="700">{_xml_escape(label)}</text>'
        )

    # Panel A (Half-Duplex Cascade) waves
    a_user_q = _speech_wave_path(
        tx(0.02), tx(0.84), 112, 8.4, 56, [(0.26, 0.16, 0.95), (0.70, 0.18, 1.0)], 1.25
    )
    a_sys_r = _speech_wave_path(
        tx(2.00), tx(3.38), 142, 9.0, 76,
        [(0.18, 0.12, 0.92), (0.50, 0.15, 1.0), (0.82, 0.13, 0.88)], 1.45, 0.7
    )
    a_user_col = _speech_wave_path(
        tx(2.35), tx(2.88), 112, 8.0, 38, [(0.45, 0.25, 0.96)], 1.15, 0.3
    )

    # Panel B (Native Full-Duplex) waves (temporally aligned with Panel A)
    b_user_q = _speech_wave_path(
        tx(0.02), tx(0.84), 255, 8.8, 56, [(0.26, 0.16, 0.95), (0.70, 0.18, 1.0)], 1.25
    )
    b_user_bc = _speech_wave_path(
        tx(1.62), tx(1.92), 255, 6.8, 24, [(0.50, 0.24, 0.92)], 0.95
    )
    b_user_bi = _speech_wave_path(
        tx(2.35), tx(2.88), 255, 9.6, 42, [(0.32, 0.18, 1.0), (0.72, 0.19, 0.92)], 1.20, 0.5
    )
    # System speaks from 1.17s and yields at 2.50s (exact 150 ms after 2.35s barge-in start)
    b_sys_r1 = _speech_wave_path(
        tx(1.17), tx(2.50), 319, 9.0, 74,
        [(0.18, 0.12, 0.92), (0.52, 0.15, 1.0), (0.84, 0.13, 0.90)], 1.45, 0.9
    )
    b_sys_r2 = _speech_wave_path(
        tx(3.05), tx(3.48), 319, 8.8, 26, [(0.48, 0.24, 0.96)], 1.05, 0.2
    )

    # Time ruler ticks
    tick_lines: list[str] = []
    for k in range(8):
        sec = k * 0.5
        xx = tx(sec)
        tick_lines.append(f'    <line x1="{xx:.1f}" y1="338" x2="{xx:.1f}" y2="344" stroke="{BORDER_OUTER}" stroke-width="1"/>')
        tick_lines.append(
            f'    <text x="{xx:.1f}" y="357" text-anchor="middle" fill="{INK_MUTED}" '
            f'font-family="{FONT_MONO}" font-size="10.0">{sec:.1f}s</text>'
        )
    ticks_svg = "\n".join(tick_lines)

    # Inner monologue / FSM state pills helper (Track 2, y=276..298, all fonts >= 9.8)
    def chip(x: float, w: float, label: str, fill: str, txt: str = "#FFFFFF", stroke: str = "none", fs: str = "10.0") -> str:
        st = f' stroke="{stroke}" stroke-width="0.95"' if stroke != "none" else ""
        return (
            f'    <rect x="{x:.1f}" y="276" width="{w:.1f}" height="22" rx="4.2" fill="{fill}"{st}/>'
            f'<text x="{x + w / 2:.1f}" y="290.8" text-anchor="middle" fill="{txt}" '
            f'font-family="{font}" font-size="{fs}" font-weight="700">{_xml_escape(label)}</text>'
        )

    if is_zh:
        mono_chips = "\n".join([
            chip(162, 110, tok_listen, "#EFE8F4", PLUM, "#CBB7D7", fs="10.0"),
            chip(322, 84, tok_speak, "#EBF4F2", TEAL, TEAL, fs="10.0"),
            chip(412, 56, tok_lead, PLUM, "#FFFFFF", fs="10.0"),
            chip(478, 106, tok_cont, "#FBF2DC", AMBER, AMBER, fs="10.0"),
            chip(596, 54, tok_mid, PLUM, "#FFFFFF", fs="10.0"),
            chip(702, 106, tok_rb, TERRACOTTA, "#FFFFFF", fs="9.8"),
            chip(816, 60, tok_new1, PLUM, "#FFFFFF", fs="10.0"),
            chip(882, 54, tok_new2, TEAL, "#FFFFFF", fs="10.0"),
        ])
        bub1_w, bub2_w, bub3_w = 122.0, 68.0, 142.0
        bub_fs, bub3_fs = "10.0", "10.0"
        a_bub1_w = 122.0
    else:
        mono_chips = "\n".join([
            chip(182, 76, tok_listen, "#EFE8F4", PLUM, "#CBB7D7", fs="10.0"),
            chip(322, 66, tok_speak, "#EBF4F2", TEAL, TEAL, fs="10.0"),
            chip(394, 78, tok_lead, PLUM, "#FFFFFF", fs="10.0"),
            chip(482, 104, tok_cont, "#FBF2DC", AMBER, AMBER, fs="10.0"),
            chip(596, 54, tok_mid, PLUM, "#FFFFFF", fs="10.0"),
            chip(704, 98, tok_rb, TERRACOTTA, "#FFFFFF", fs="10.0"),
            chip(814, 60, tok_new1, PLUM, "#FFFFFF", fs="10.0"),
            chip(880, 56, tok_new2, TEAL, "#FFFFFF", fs="10.0"),
        ])
        bub1_w, bub2_w, bub3_w = 136.0, 80.0, 146.0
        bub_fs, bub3_fs = "10.0", "9.8"
        a_bub1_w = 136.0

    a_bub1_svg = speech_bubble(tx(0.43), 77.0, a_bub1_w, bub1, BLUE, "#F2F7FC", BLUE, fs=bub_fs)
    b_bub1_svg = speech_bubble(tx(0.43), 214.0, bub1_w, bub1, BLUE, "#FFFFFF", BLUE, fs=bub_fs)
    b_bub2_svg = speech_bubble(tx(1.77), 214.0, bub2_w, bub2, AMBER, "#FFFFFF", AMBER, fs=bub_fs)
    b_bub3_svg = speech_bubble(tx(2.645), 214.0, bub3_w, bub3, TERRACOTTA, "#FFFFFF", TERRACOTTA, fs=bub3_fs)

    vs_x = 478 if is_zh else 486
    r_dot_x = 518 if is_zh else 522
    banner_fs = "11.2" if is_zh else "10.8"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" class="omni-duplex" viewBox="0 0 980 376" role="img" aria-labelledby="duplex-title duplex-desc">
  <title id="duplex-title">{_xml_escape(title)}</title>
  <desc id="duplex-desc">{_xml_escape(desc)}</desc>
  <defs>
    <pattern id="duplex-dots" width="18" height="18" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="{DOT_COLOR}" opacity=".24"/>
    </pattern>
  </defs>

  <!-- Outer warm paper canvas + subtle dot grid -->
  <rect x="1" y="1" width="978" height="374" rx="10" fill="{PAPER}" stroke="{BORDER_OUTER}" stroke-width="1.5"/>
  <rect x="2" y="2" width="976" height="372" rx="9" fill="url(#duplex-dots)"/>

  <!-- Top comparison banner -->
  <rect x="16" y="10" width="948" height="32" rx="6" fill="{BANNER_BG}" stroke="{CARD_BORDER}"/>
  <g font-family="{font}" font-size="{banner_fs}" font-weight="700">
    <circle cx="34" cy="26" r="4" fill="{TERRACOTTA}"/>
    <text x="45" y="30.5" fill="{TERRACOTTA}">{_xml_escape(b_left)}</text>
    <text x="{vs_x}" y="30.5" text-anchor="middle" fill="{ARROW_GRAY}" font-family="{FONT_MONO}" font-size="10.8">vs</text>
    <circle cx="{r_dot_x}" cy="26" r="4" fill="{TEAL}"/>
    <text x="{r_dot_x + 11}" y="30.5" fill="{TEAL}">{_xml_escape(b_right)}</text>
  </g>

  <!-- PANEL A (Top): Half-Duplex Cascade -->
  <rect x="16" y="50" width="948" height="108" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="28" y="69" fill="{TERRACOTTA}" font-family="{font}" font-size="11.6" font-weight="700">{_xml_escape(p1_title)}</text>
  <text x="950" y="69" text-anchor="end" fill="{TERRACOTTA}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_xml_escape(p1_badge)}</text>

  <!-- Baselines & track labels -->
  <path d="M126 112H934M126 142H934" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="28" y="116" fill="{BLUE}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(ch_user)}</text>
  <text x="28" y="146" fill="{TEAL}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(ch_sys)}</text>

  <!-- Panel A speech bubble (1) -->
  <g>
{a_bub1_svg}
  </g>

  <!-- 1150 ms dead-air serial block (t=0.85..2.00s -> width 264.5px) -->
  <rect x="{tx(0.85):.1f}" y="91" width="264.5" height="60" rx="5" fill="#F9EFEA" stroke="{TERRACOTTA}" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="{tx(0.85) + 132.25:.1f}" y="117" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="10.6" font-weight="700">{_xml_escape(dead_title)}</text>
  <text x="{tx(0.85) + 132.25:.1f}" y="135" text-anchor="middle" fill="{INK_SUB}" font-family="{FONT_MONO}" font-size="9.8" font-weight="600">{_xml_escape(dead_sub)}</text>

  <!-- Half-duplex collision marker when user attempts barge-in at t=2.35..2.88s -->
  <rect x="{tx(2.32):.1f}" y="92" width="133.4" height="59" rx="5" fill="{TERRACOTTA}" fill-opacity=".09" stroke="{TERRACOTTA}" stroke-opacity=".45" stroke-width="0.9"/>
  <text x="{tx(2.61):.1f}" y="86.0" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(a_col_cue)}</text>
  <rect x="{tx(2.94):.1f}" y="100" width="132" height="22" rx="4.0" fill="#F9EFEA" stroke="{TERRACOTTA}" stroke-width="0.95"/>
  <text x="{tx(2.94) + 66:.1f}" y="114.8" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(col_lbl)}</text>

  <!-- Panel A waves -->
  <path d="{a_user_q}" fill="none" stroke="{BLUE}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{a_sys_r}" fill="none" stroke="{TEAL}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{a_user_col}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.65" stroke-dasharray="3 2" stroke-linejoin="round"/>

  <!-- PANEL B (Bottom): Native Full-Duplex Dual-Stream -->
  <rect x="16" y="166" width="948" height="200" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="28" y="186" fill="{TEAL}" font-family="{font}" font-size="11.6" font-weight="700">{_xml_escape(p2_title)}</text>
  <text x="950" y="186" text-anchor="end" fill="{TEAL}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_xml_escape(p2_badge)}</text>

  <!-- Shared vertical alignment guide at User Turn End (t=0.85s), split across Panel B title band -->
  <line x1="{tx(0.85):.1f}" y1="151" x2="{tx(0.85):.1f}" y2="170" stroke="{BLUE}" stroke-opacity=".38" stroke-width="1.15" stroke-dasharray="3 3"/>
  <line x1="{tx(0.85):.1f}" y1="193" x2="{tx(0.85):.1f}" y2="306" stroke="{BLUE}" stroke-opacity=".38" stroke-width="1.15" stroke-dasharray="3 3"/>
  <text x="{tx(0.85) + 6:.1f}" y="206" fill="{BLUE}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(turn_end_lbl)}</text>

  <!-- Backchannel band (amber, t=1.51..2.03s -> width 119.6px) -->
  <rect x="{tx(1.51):.1f}" y="194" width="119.6" height="140" rx="5" fill="{AMBER}" fill-opacity=".10" stroke="{AMBER}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="{tx(1.77):.1f}" y="208" text-anchor="middle" fill="{AMBER}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(bc_badge)}</text>

  <!-- True Barge-in band (terracotta, t=2.31..2.98s -> width 154.1px) -->
  <rect x="{tx(2.31):.1f}" y="194" width="154.1" height="140" rx="5" fill="{TERRACOTTA}" fill-opacity=".09" stroke="{TERRACOTTA}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="{tx(2.645):.1f}" y="208" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(bi_badge)}</text>

  <!-- 3 Track Baselines & Labels (drawn BEFORE pills and waveforms so baselines never cut text) -->
  <path d="M126 255H934M126 287H934M126 319H934" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="28" y="259" fill="{BLUE}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(ch_user2)}</text>
  <text x="28" y="291" fill="{PLUM}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(ch_mono)}</text>
  <text x="28" y="323" fill="{TEAL}" font-family="{font}" font-size="10.4" font-weight="700">{_xml_escape(ch_sys2)}</text>

  <!-- 3 Vivid User Speech Bubbles along the timeline -->
  <g>
{b_bub1_svg}
{b_bub2_svg}
{b_bub3_svg}
  </g>

  <!-- 320 ms Native Full-Duplex Latency Bracket (t=0.85..1.17s -> width 73.6px) -->
  <rect x="{tx(0.85):.1f}" y="307" width="73.6" height="22" rx="4" fill="#EBF4F2" stroke="{TEAL}" stroke-width="1.15"/>
  <text x="{tx(1.01):.1f}" y="321.8" text-anchor="middle" fill="{TEAL}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">320 ms</text>

  <!-- Barge-in rollback vertical line (t=2.50s -> exact 150 ms after 2.35s barge-in start) -->
  <line x1="{tx(2.50):.1f}" y1="244" x2="{tx(2.50):.1f}" y2="332" stroke="{TERRACOTTA}" stroke-width="1.7" stroke-dasharray="3.5 2.5"/>

  <!-- Track 1: User Audio -->
  <path d="{b_user_q}" fill="none" stroke="{BLUE}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{b_user_bc}" fill="none" stroke="{AMBER}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{b_user_bi}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.95" stroke-linejoin="round"/>

  <!-- Track 2: Inner Monologue & Canonical FSM State Stream -->
  <g>
{mono_chips}
  </g>

  <!-- Track 3: System Audio + 150 ms Barge-in Rollback Cut -->
  <path d="{b_sys_r1}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>
  <circle cx="{tx(2.50):.1f}" cy="319" r="4.0" fill="{TERRACOTTA}" stroke="#FFFFFF" stroke-width="1.4"/>
  <path d="M{tx(2.53):.1f} 319H{tx(3.03):.1f}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="2.5 3" opacity=".55"/>
  <path d="{b_sys_r2}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>

  <!-- Shared Time Axis Footer -->
  <line x1="126" y1="338" x2="931" y2="338" stroke="{BORDER_OUTER}" stroke-width="1.1"/>
  <g>
{ticks_svg}
  </g>
</svg>
"""


def expected_outputs() -> dict[Path, str]:
    """Return mapping from target SVG path to deterministic UTF-8 content."""
    return {
        OUT_DIR / "course-cover.svg": build_course_cover("zh", animated=True),
        OUT_DIR / "course-cover-still.svg": build_course_cover("zh", animated=False),
        OUT_DIR / "course-cover-en.svg": build_course_cover("en", animated=True),
        OUT_DIR / "course-cover-still-en.svg": build_course_cover("en", animated=False),
        OUT_DIR / "duplex-compare.svg": build_duplex_compare("zh"),
        OUT_DIR / "duplex-compare-en.svg": build_duplex_compare("en"),
    }


def validate_svg(path: Path, content: str) -> list[str]:
    """Run structural, accessibility, motion, and bilingual integrity checks."""
    errors: list[str] = []
    name = path.name
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        return [f"{name}: invalid XML ({exc})"]

    if root.attrib.get("role") != "img":
        errors.append(f"{name}: missing role='img'")
    if not root.attrib.get("aria-labelledby"):
        errors.append(f"{name}: missing aria-labelledby")

    ns = {"svg": "http://www.w3.org/2000/svg"}
    if root.find("svg:title", ns) is None:
        errors.append(f"{name}: missing <title>")
    if root.find("svg:desc", ns) is None:
        errors.append(f"{name}: missing <desc>")

    if "\u2225" in content:
        errors.append(f"{name}: forbidden U+2225 parallel glyph found")

    if name.endswith("-en.svg"):
        cjk = CJK_RE.findall(content)
        if cjk:
            errors.append(f"{name}: stray CJK/fullwidth characters found: {''.join(cjk[:12])!r}")

    if "still" in name or name.startswith("duplex-compare"):
        if "@keyframes" in content:
            errors.append(f"{name}: static SVG must not contain @keyframes")
    else:
        if "@keyframes" not in content:
            errors.append(f"{name}: animated cover must contain @keyframes")
        if "prefers-reduced-motion: reduce" not in content:
            errors.append(f"{name}: animated cover must handle prefers-reduced-motion: reduce")

    # Enforce >= 9.6 px legible font-size on all <text> elements (>= 8.0 px on subscript <tspan>)
    def _check_fonts(elem: ET.Element, inherited_fs: float | None = None) -> None:
        raw_fs = elem.attrib.get("font-size")
        cur_fs = inherited_fs
        if raw_fs is not None:
            try:
                cur_fs = float(raw_fs.removesuffix("px"))
            except ValueError:
                errors.append(f"{name}: non-numeric font-size={raw_fs!r}")
        tag = elem.tag.split("}")[-1]
        if tag in ("text", "tspan"):
            is_sub = False
            if tag == "tspan":
                try:
                    is_sub = float(elem.attrib.get("dy", "0")) > 0
                except ValueError:
                    is_sub = False
            min_fs = 8.0 if is_sub else 9.6
            if cur_fs is None:
                errors.append(f"{name}: <{tag}> missing font-size ({(elem.text or '').strip()!r})")
            elif cur_fs < min_fs:
                errors.append(
                    f"{name}: <{tag}> font-size {cur_fs} < {min_fs} ({(elem.text or '').strip()!r})"
                )
        for child in elem:
            _check_fonts(child, cur_fs)

    _check_fonts(root)

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify deterministic README SVGs.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only verification: assert all 6 SVGs match deterministic generator output byte-for-byte.",
    )
    args = parser.parse_args(argv)

    outputs = expected_outputs()
    all_errors: list[str] = []

    for path, content in outputs.items():
        all_errors.extend(validate_svg(path, content))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.check:
        mismatches: list[str] = []
        for path, expected in outputs.items():
            if not path.is_file():
                mismatches.append(f"MISSING: {path.relative_to(ROOT)}")
                continue
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                mismatches.append(f"STALE/DIFF: {path.relative_to(ROOT)}")
        if mismatches:
            for m in mismatches:
                print(m, file=sys.stderr)
            print("Run `python3 scripts/generate_readme_svgs.py` to regenerate.", file=sys.stderr)
            return 1
        print(f"OK: all {len(outputs)} README SVGs verified byte-exact and structurally valid.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"WROTE {path.relative_to(ROOT)} ({len(content.encode('utf-8'))} bytes)")
    print(f"DONE: generated and validated {len(outputs)} README SVGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
