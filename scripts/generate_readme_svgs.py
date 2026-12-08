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

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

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
    """Render course-cover SVG (viewBox 0 0 860 444) for lang in {'zh', 'en'}."""
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    if is_zh:
        title = "全模态与实时全双工语音语言模型三步核心机制示意图"
        desc = (
            "顶部三步路径概括全书主线。左上方展示 24 kHz 连续波形与 100 Hz 对数梅尔谱经 "
            "Split-RVQ 压缩为 12.5 Hz 语义与声学离散 token；左下方展示 Thinker 与 Talker 双流解耦、"
            "3D TMRoPE 40 ms 时钟及因果 Code2Wav 流式合成；右侧对比级联管线 1150 ms 与原生全双工 "
            "320 ms 延迟瀑布，并展示回馈词与真实打断的双通道重叠。"
        )
        step1 = "01 · 连续声波 → 12.5 Hz 离散 token"
        step2 = "02 · 多流 Thinker–Talker + 3D TMRoPE"
        step3 = "03 · 原生全双工 320 ms 实时交互"
        s1_x, a1_x, s2_x, a2_x, s3_x = 34, 260, 300, 574, 614
        banner_fs = "12.0"

        p1_title = "声学编解码 · 24 kHz 波形 → 12.5 Hz Split-RVQ"
        p1_badge = "1920× 降采样 · 80 ms/帧"
        p1_cap_l = "连续声波与时频谱"
        p1_enc_sub = "残差量化"
        p1_enc_cb0 = "CB0 语义"
        p1_enc_cb1 = "CB1..7 声学"
        p1_cap_r = "CB0 语义蒸馏 · CB1..7 声学残差（80 ms/帧）"

        p2_title = "多流主干 · Thinker–Talker 解耦与因果合成"
        p2_badge = "3D TMRoPE · 40 ms 时钟"
        p2_thinker_sub = "语义推理 + 隐状态桥接"
        p2_talker_sub = "同帧多码本 MTP 残差预测"
        p2_voc_sub = "因果声码器"
        p2_footer = "解耦优势：保住文本推理智商（零语音税），流式首包合成无需等待整句"

        p3_title = "延迟瀑布对比与全双工重叠交互"
        p3_sub = "级联 1150 ms vs 原生全双工 320 ms（快 3.59×）"
        p3_human = "人类轮次停顿 ~200 ms"
        p3_cas_lbl = "级联管线 (Cascade)"
        p3_cas_brk = "VAD 300 + ASR 200 + LLM 350 + TTS 220 + Net 80"
        p3_dup_lbl = "原生全双工 (Native)"
        p3_dup_pill = "320 ms · 快 3.59×"
        p3_dup_brk = "Codec 80 + Step 100 + Voc 60 + Net 80"
        p3_ov_title = "双通道重叠 · 回馈词 vs 真实打断"
        p3_user = "用户"
        p3_sys = "系统"
        p3_bc_tag = "回馈词“嗯”"
        p3_bi_tag = "打断 · 回滚"
        p3_bul1 = "● 回馈词（嗯/对）：系统持续输出不误断"
        p3_bul2 = "● 真实打断：触发 KV 回滚并 <320 ms 让话"
    else:
        title = "End-to-End Architecture of Omni and Full-Duplex Speech Language Models"
        desc = (
            "Three-stage overview: top-left compresses a 24 kHz waveform and 100 Hz Log-Mel "
            "spectrogram via Split-RVQ into 12.5 Hz semantic CB0 and acoustic CB1..7 tokens; "
            "bottom-left bridges a 40 ms 3D TMRoPE Thinker into a same-frame residual multi-codebook MTP "
            "Talker and causal Code2Wav vocoder; right compares the 1150 ms cascaded latency "
            "waterfall against 320 ms native full-duplex (3.59x faster) plus backchannel vs. "
            "barge-in overlap."
        )
        step1 = "01 · Waveform → 12.5 Hz Codec Tokens"
        step2 = "02 · Thinker–Talker + 3D TMRoPE"
        step3 = "03 · Native Full-Duplex 320 ms"
        s1_x, a1_x, s2_x, a2_x, s3_x = 34, 290, 336, 578, 624
        banner_fs = "11.6"

        p1_title = "Acoustic Codec · 24 kHz Wave → 12.5 Hz Split-RVQ"
        p1_badge = "1920× hop · 80 ms/frame"
        p1_cap_l = "Continuous Audio & Mel"
        p1_enc_sub = "Encoder"
        p1_enc_cb0 = "CB0 Sem."
        p1_enc_cb1 = "CB1..7 Aco."
        p1_cap_r = "CB0 Semantic · CB1..7 Acoustic (80 ms/frame)"

        p2_title = "Dual-Stream Backbone · Thinker–Talker + Code2Wav"
        p2_badge = "3D TMRoPE · 40 ms tick"
        p2_thinker_sub = "Text reasoning + hidden bridge"
        p2_talker_sub = "Same-frame residual MTP"
        p2_voc_sub = "Causal Vocoder"
        p2_footer = "Decoupled backbone: preserves LLM IQ while streaming first-chunk audio"

        p3_title = "Latency Waterfall & Full-Duplex Overlap"
        p3_sub = "Cascade 1150 ms vs Native 320 ms (3.59× faster)"
        p3_human = "Human pause ~200 ms"
        p3_cas_lbl = "Cascade Pipeline"
        p3_cas_brk = "VAD 300 + ASR 200 + LLM 350 + TTS 220 + Net 80"
        p3_dup_lbl = "Native Full-Duplex"
        p3_dup_pill = "320 ms · 3.59× faster"
        p3_dup_brk = "Codec 80 + Step 100 + Voc 60 + Net 80"
        p3_ov_title = "Dual-Channel · Backchannel vs Barge-in"
        p3_user = "User"
        p3_sys = "Sys."
        p3_bc_tag = "Backchannel"
        p3_bi_tag = "Barge-in"
        p3_bul1 = '● Backchannel ("uh-huh"): system keeps talking'
        p3_bul2 = "● True barge-in: KV rollback & yield <320 ms"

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
        100% { transform: translateX(118px); opacity: 0.15; }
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
        x0=34,
        x1=156,
        y_mid=129,
        amp=16.5,
        n_pts=96,
        bursts=[(0.24, 0.12, 1.0), (0.60, 0.13, 0.90), (0.86, 0.08, 0.72)],
        freq_scale=1.2,
    )
    mel_cells = "\n".join(_mel_heatmap_rects(x0=34, y0=179, width=122, height=37, cols=20, rows=6))

    # Panel 1 Split-RVQ token grid (5 frames x 4 rows)
    cb0_ids = ["412", "809", "104", "627", "953"]
    cb1_ids = ["073", "518", "294", "841", "162"]
    cb2_ids = ["319", "642", "088", "475", "910"]
    cb7_ids = ["128", "704", "531", "219", "684"]
    col_xs = [324, 358, 392, 426, 460]
    tick_ms = ["0", "80", "160", "240", "320"]

    tok_lines: list[str] = []
    for idx, (cx, t_lbl) in enumerate(zip(col_xs, tick_ms)):
        cls = f' class="tok-pulse tok-col-{idx}"' if animated else ""
        # Column tick label & subtle vertical guide
        tok_lines.append(
            f'    <text x="{cx + 14}" y="106" text-anchor="middle" fill="{INK_MUTED}" '
            f'font-family="{FONT_MONO}" font-size="8.8">{t_lbl}</text>'
        )
        tok_lines.append(f"    <g{cls}>")
        # CB0 semantic pill (deep blue)
        tok_lines.append(
            f'      <rect x="{cx}" y="114" width="28" height="20" rx="4" fill="{BLUE}"/>'
            f'<text x="{cx + 14}" y="127.5" text-anchor="middle" fill="#FFFFFF" '
            f'font-family="{FONT_MONO}" font-size="8.6" font-weight="700">{cb0_ids[idx]}</text>'
        )
        # CB1 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="148" width="28" height="18" rx="3.5" fill="#EDD29A" '
            f'stroke="{AMBER}" stroke-width="0.9"/>'
            f'<text x="{cx + 14}" y="160" text-anchor="middle" fill="#5D3E08" '
            f'font-family="{FONT_MONO}" font-size="8.4" font-weight="700">{cb1_ids[idx]}</text>'
        )
        # CB2 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="170" width="28" height="18" rx="3.5" fill="#F5E3BD" '
            f'stroke="{AMBER}" stroke-width="0.8"/>'
            f'<text x="{cx + 14}" y="182" text-anchor="middle" fill="#6F4C10" '
            f'font-family="{FONT_MONO}" font-size="8.4" font-weight="600">{cb2_ids[idx]}</text>'
        )
        # CB3..7 acoustic pill
        tok_lines.append(
            f'      <rect x="{cx}" y="192" width="28" height="18" rx="3.5" fill="#FAF0DC" '
            f'stroke="#C79E49" stroke-width="0.8" stroke-dasharray="2.5 1.5"/>'
            f'<text x="{cx + 14}" y="204" text-anchor="middle" fill="#7D5C1F" '
            f'font-family="{FONT_MONO}" font-size="8.4">{cb7_ids[idx]}</text>'
        )
        tok_lines.append("    </g>")
    tok_svg = "\n".join(tok_lines)

    # Panel 2 Code2Wav output wave
    voc_wave = _speech_wave_path(
        x0=421,
        x1=489,
        y_mid=358,
        amp=13.5,
        n_pts=48,
        bursts=[(0.30, 0.16, 0.95), (0.72, 0.17, 1.0)],
        freq_scale=1.1,
        phase=0.4,
    )

    # Panel 3 latency waterfall geometry (0..1200 ms -> x=544..820, 0.23 px/ms)
    x_zero = 544.0
    scale = 0.23
    x_200 = x_zero + 200.0 * scale  # 590.0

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
            f'    <rect x="{cur:.1f}" y="140" width="{w:.1f}" height="24"{rx_attr} '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="0.9"/>'
        )
        mid = cur + w / 2.0
        if w >= 42:
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="151" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="{FONT_MONO}" font-size="8.5" font-weight="700">{lbl}</text>'
            )
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="160.5" text-anchor="middle" fill="#FAF8F3" '
                f'font-family="{FONT_MONO}" font-size="7.8">{val_txt}</text>'
            )
        else:
            cas_bars.append(
                f'    <text x="{mid:.1f}" y="155" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="{FONT_MONO}" font-size="7.8" font-weight="700">{val_txt}</text>'
            )
        cur += w
    cas_bars_svg = "\n".join(cas_bars)

    dup_segs = [
        (80.0, BLUE),
        (100.0, TEAL),
        (60.0, TEAL_LIGHT),
        (80.0, INK_SUB),
    ]
    dup_bars: list[str] = []
    cur = x_zero
    for idx, (ms, color) in enumerate(dup_segs):
        w = ms * scale
        rx_attr = ' rx="3"' if idx in (0, len(dup_segs) - 1) else ""
        dup_bars.append(
            f'    <rect x="{cur:.1f}" y="199" width="{w:.1f}" height="24"{rx_attr} '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="0.8"/>'
        )
        cur += w
    dup_bars_svg = "\n".join(dup_bars)

    # Panel 3 dual-channel overlap waves (x: 586..816)
    ov_user_bc = _speech_wave_path(
        x0=624,
        x1=680,
        y_mid=317,
        amp=7.2,
        n_pts=30,
        bursts=[(0.50, 0.24, 0.95)],
        freq_scale=0.95,
    )
    ov_user_bi = _speech_wave_path(
        x0=736,
        x1=812,
        y_mid=317,
        amp=11.5,
        n_pts=44,
        bursts=[(0.30, 0.19, 1.0), (0.72, 0.20, 0.92)],
        freq_scale=1.1,
        phase=0.5,
    )
    ov_sys_wave = _speech_wave_path(
        x0=588,
        x1=748,
        y_mid=353,
        amp=10.5,
        n_pts=80,
        bursts=[(0.16, 0.12, 0.95), (0.48, 0.16, 0.98), (0.80, 0.14, 0.88)],
        freq_scale=1.35,
        phase=1.0,
    )

    dup_pill_w = 136 if is_zh else 148
    dup_pill_tx = 625 + 14 + (dup_pill_w - 14) / 2.0

    return f"""<svg xmlns="http://www.w3.org/2000/svg" class="omni-cover" viewBox="0 0 860 444" role="img" aria-labelledby="omni-cover-title omni-cover-desc">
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
  <rect x="1" y="1" width="858" height="442" rx="10" fill="{PAPER}" stroke="{BORDER_OUTER}" stroke-width="1.5"/>
  <rect x="2" y="2" width="856" height="440" rx="9" fill="url(#course-dots)"/>

  <!-- Top 3-step pipeline banner -->
  <rect x="16" y="14" width="828" height="32" rx="6" fill="{BANNER_BG}" stroke="{CARD_BORDER}"/>
  <g font-family="{font}" font-size="{banner_fs}" font-weight="700">
    <text x="{s1_x}" y="34.5" fill="{BLUE}">{_xml_escape(step1)}</text>
    <text x="{a1_x}" y="34.5" fill="{ARROW_GRAY}">──▶</text>
    <text x="{s2_x}" y="34.5" fill="{TEAL}">{_xml_escape(step2)}</text>
    <text x="{a2_x}" y="34.5" fill="{ARROW_GRAY}">──▶</text>
    <text x="{s3_x}" y="34.5" fill="{TERRACOTTA}">{_xml_escape(step3)}</text>
  </g>

  <!-- PANEL 1 (Left-Top): Continuous 24 kHz Waveform + 100 Hz Mel -> Split-RVQ 12.5 Hz -->
  <rect x="16" y="56" width="496" height="198" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="30" y="77" fill="{INK_TITLE}" font-family="{font}" font-size="11.8" font-weight="700">{_xml_escape(p1_title)}</text>
  <text x="498" y="77" text-anchor="end" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_xml_escape(p1_badge)}</text>

  <!-- Stage A: 24 kHz PCM + 100 Hz Log-Mel -->
  <rect x="28" y="90" width="134" height="60" rx="6" fill="{PAPER}" stroke="{SUBCARD_BORDER}"/>
  <text x="35" y="102.5" fill="{BLUE}" font-family="{FONT_MONO}" font-size="9.0" font-weight="700">24 kHz PCM</text>
  <path d="M34 129H156" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <path d="{pcm_path}" fill="none" stroke="{BLUE}" stroke-width="1.65" stroke-linejoin="round"/>

  <text x="95" y="160.5" text-anchor="middle" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="8.6">↓ STFT / 10 ms hop</text>

  <rect x="28" y="165" width="134" height="57" rx="6" fill="{PAPER}" stroke="{SUBCARD_BORDER}"/>
  <text x="35" y="176" fill="{AMBER}" font-family="{FONT_MONO}" font-size="9.0" font-weight="700">100 Hz Log-Mel</text>
  <g>
{mel_cells}
  </g>
  <line class="scan-line" x1="36" y1="108" x2="36" y2="147" stroke="{TEAL}" stroke-width="2" stroke-linecap="round"/>
  <line class="scan-line" x1="36" y1="180" x2="36" y2="217" stroke="{TEAL}" stroke-width="2" stroke-linecap="round"/>
  <text x="95" y="239" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="10.0" font-weight="600">{_xml_escape(p1_cap_l)}</text>

  <!-- Stage B: Split-RVQ Encoder Funnel -->
  <path d="M162 120H169V156H176M162 194H169V156" fill="none" stroke="{ARROW_GRAY}" stroke-width="1.5"/>
  <path d="M169 156H177" fill="none" stroke="{ARROW_GRAY}" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <rect x="180" y="114" width="68" height="84" rx="7" fill="{INK}" stroke="#555B64" stroke-width="1.2"/>
  <text x="214" y="135" text-anchor="middle" fill="{PAPER}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700">Split-RVQ</text>
  <text x="214" y="150" text-anchor="middle" fill="#D5CFC2" font-family="{font}" font-size="9.2">{_xml_escape(p1_enc_sub)}</text>
  <path d="M190 159H238" stroke="#555B64" stroke-width="1"/>
  <text x="214" y="174" text-anchor="middle" fill="#89C9E8" font-family="{FONT_MONO}" font-size="8.6" font-weight="700">{_xml_escape(p1_enc_cb0)}</text>
  <text x="214" y="188" text-anchor="middle" fill="#EFC97D" font-family="{FONT_MONO}" font-size="8.6" font-weight="700">{_xml_escape(p1_enc_cb1)}</text>

  <!-- Split arrows from Encoder to Semantic CB0 and Acoustic CB1..7 -->
  <path d="M248 140H260V124H271" fill="none" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <path d="M248 172H260V179H271" fill="none" stroke="{AMBER}" stroke-width="1.6" marker-end="url(#arr-amber)"/>

  <!-- Stage C: 12.5 Hz Discrete Token Grid -->
  <rect x="274" y="90" width="224" height="132" rx="6" fill="{PAPER}" stroke="{SUBCARD_BORDER}"/>
  <text x="281" y="106" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="8.6" font-weight="600">t(ms)</text>
  <text x="281" y="128" fill="{BLUE}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">CB0</text>
  <path d="M280 141H492" stroke="{BORDER_OUTER}" stroke-width="1" stroke-dasharray="3 3"/>
  <text x="281" y="160.5" fill="{AMBER}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">CB1</text>
  <text x="281" y="182.5" fill="{AMBER}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">CB2</text>
  <text x="281" y="204.5" fill="{AMBER}" font-family="{FONT_MONO}" font-size="8.6" font-weight="600">CB3–7</text>
  <g>
{tok_svg}
  </g>
  <text x="386" y="239" text-anchor="middle" fill="{BLUE}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(p1_cap_r)}</text>

  <!-- PANEL 2 (Left-Bottom): Thinker-Talker + 3D TMRoPE -> Causal Code2Wav -->
  <rect x="16" y="264" width="496" height="166" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="30" y="285" fill="{INK_TITLE}" font-family="{font}" font-size="11.8" font-weight="700">{_xml_escape(p2_title)}</text>
  <text x="498" y="285" text-anchor="end" fill="{PLUM}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_xml_escape(p2_badge)}</text>

  <!-- Thinker Card -->
  <rect x="28" y="296" width="166" height="104" rx="7" fill="#F8F5FA" stroke="{PLUM}" stroke-width="1.35"/>
  <text x="37" y="312" fill="{PLUM}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">Thinker (LLM)</text>
  <text x="186" y="312" text-anchor="end" fill="{PLUM}" font-family="{FONT_MONO}" font-size="8.5">Text+hₜ</text>
  <rect x="36" y="319" width="150" height="20" rx="4" fill="#EFE8F4" stroke="#CBB7D7" stroke-width="0.9"/>
  <text x="111" y="332" text-anchor="middle" fill="{PLUM}" font-family="{FONT_MONO}" font-size="8.5" font-weight="700">3D TMRoPE (t, h, w) · 40 ms</text>

  <!-- Multimodal chips -> Text token chips -->
  <g font-family="{FONT_MONO}" font-size="8.5" font-weight="700" text-anchor="middle">
    <rect x="37" y="348" width="19" height="18" rx="3.5" fill="{BLUE}"/>
    <text x="46.5" y="360" fill="#FFFFFF">A</text>
    <rect x="59" y="348" width="19" height="18" rx="3.5" fill="{TEAL}"/>
    <text x="68.5" y="360" fill="#FFFFFF">V</text>
    <text x="86" y="360" fill="{ARROW_GRAY}" font-size="9.5">→</text>
    <rect x="94" y="348" width="28" height="18" rx="3.5" fill="{PLUM}"/>
    <text x="108" y="360" fill="#FFFFFF">T₁</text>
    <rect x="125" y="348" width="28" height="18" rx="3.5" fill="{PLUM}"/>
    <text x="139" y="360" fill="#FFFFFF">T₂</text>
    <rect x="156" y="348" width="28" height="18" rx="3.5" fill="{PLUM}" opacity=".82"/>
    <text x="170" y="360" fill="#FFFFFF">T₃</text>
  </g>
  <text x="111" y="388" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="9.3">{_xml_escape(p2_thinker_sub)}</text>

  <!-- Hidden-state bridge Thinker -> Talker -->
  <path d="M194 348H218" fill="none" stroke="{PLUM}" stroke-width="1.8" marker-end="url(#arr-plum)"/>
  <circle class="bridge-dot" cx="195" cy="348" r="3.4" fill="{PLUM}"/>
  <text x="207" y="339" text-anchor="middle" fill="{PLUM}" font-family="{FONT_MONO}" font-size="8.8" font-weight="700">hₜ</text>

  <!-- Talker Card (Same-Frame Residual Multi-Codebook MTP) -->
  <rect x="222" y="296" width="168" height="104" rx="7" fill="#F1F8F6" stroke="{TEAL}" stroke-width="1.35"/>
  <text x="230" y="308.5" fill="{TEAL}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">Talker (MTP)</text>
  <text x="383" y="308.5" text-anchor="end" fill="{TEAL}" font-family="{FONT_MONO}" font-size="8.4" font-weight="700">12.5 Hz</text>

  <!-- Same-frame residual MTP multi-codebook grid (aligned in same frame column t, Eq. 4-19) -->
  <g font-family="{FONT_MONO}" font-weight="700">
    <!-- Frame column headers -->
    <text x="279" y="319.0" text-anchor="middle" fill="{INK_MUTED}" font-size="7.0" font-weight="600">t=0</text>
    <text x="317" y="319.0" text-anchor="middle" fill="{INK_MUTED}" font-size="7.0" font-weight="600">t=1</text>
    <text x="365" y="319.0" text-anchor="middle" fill="{TEAL}" font-size="7.4" font-weight="700">t</text>

    <!-- Row labels -->
    <text x="227" y="333.2" fill="{BLUE}" font-size="7.0">CB0</text>
    <text x="227" y="351.7" fill="{TEAL}" font-size="7.0">CB1</text>
    <text x="227" y="370.2" fill="{AMBER}" font-size="6.8">CB2..15</text>

    <!-- Same-frame MTP highlight box around frame column t -->
    <rect x="344.5" y="322" width="41" height="55" rx="3.5" fill="{TEAL}" fill-opacity=".07" stroke="{TEAL}" stroke-width="1.15" stroke-dasharray="3 2"/>

    <!-- Row CB0 (Talker AR): c_(0,0), c_(1,0), ..., c_(t,0) -->
    <rect x="262" y="324" width="34" height="13.5" rx="2.5" fill="{BLUE}" opacity=".85"/>
    <text x="279" y="332.8" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">0,0</tspan></text>
    <rect x="300" y="324" width="34" height="13.5" rx="2.5" fill="{BLUE}" opacity=".92"/>
    <text x="317" y="332.8" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">1,0</tspan></text>
    <text x="340.5" y="333.0" text-anchor="middle" fill="{ARROW_GRAY}" font-size="8.0">…</text>
    <rect x="347" y="324" width="36" height="13.5" rx="2.5" fill="{BLUE}"/>
    <text x="365" y="332.8" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">t,0</tspan></text>

    <!-- Same-frame MTP residual step CB0 -> CB1 inside frame t -->
    <path d="M365 337.8V341.2M363.2 339.9L365 341.9L366.8 339.9" fill="none" stroke="{TEAL}" stroke-width="1.05" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Row CB1 (MTP residual): c_(0,1), c_(1,1), ..., c_(t,1) -->
    <rect x="262" y="342.5" width="34" height="13.5" rx="2.5" fill="{TEAL}" opacity=".85"/>
    <text x="279" y="351.3" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">0,1</tspan></text>
    <rect x="300" y="342.5" width="34" height="13.5" rx="2.5" fill="{TEAL}" opacity=".92"/>
    <text x="317" y="351.3" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">1,1</tspan></text>
    <text x="340.5" y="351.5" text-anchor="middle" fill="{ARROW_GRAY}" font-size="8.0">…</text>
    <rect x="347" y="342.5" width="36" height="13.5" rx="2.5" fill="{TEAL}"/>
    <text x="365" y="351.3" text-anchor="middle" fill="#FFFFFF" font-size="7.2">c<tspan dy="1.8" font-size="5.6">t,1</tspan></text>

    <!-- Same-frame MTP residual step CB1 -> CB2..15 inside frame t -->
    <path d="M365 356.3V359.7M363.2 358.4L365 360.4L366.8 358.4" fill="none" stroke="{AMBER}" stroke-width="1.05" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Row CB2..15 (MTP residual): c_(0,2..15), c_(1,2..15), ..., c_(t,2..15) -->
    <rect x="262" y="361" width="34" height="13.5" rx="2.5" fill="{AMBER}" opacity=".85"/>
    <text x="279" y="369.6" text-anchor="middle" fill="#FFFFFF" font-size="6.9">c<tspan dy="1.7" font-size="5.1">0,2..15</tspan></text>
    <rect x="300" y="361" width="34" height="13.5" rx="2.5" fill="{AMBER}" opacity=".92"/>
    <text x="317" y="369.6" text-anchor="middle" fill="#FFFFFF" font-size="6.9">c<tspan dy="1.7" font-size="5.1">1,2..15</tspan></text>
    <text x="340.5" y="370.0" text-anchor="middle" fill="{ARROW_GRAY}" font-size="8.0">…</text>
    <rect x="347" y="361" width="36" height="13.5" rx="2.5" fill="{AMBER}"/>
    <text x="365" y="369.6" text-anchor="middle" fill="#FFFFFF" font-size="6.9">c<tspan dy="1.7" font-size="5.1">t,2..15</tspan></text>
  </g>
  <text x="306" y="390.5" text-anchor="middle" fill="{INK_SUB}" font-family="{font}" font-size="9.2">{_xml_escape(p2_talker_sub)}</text>

  <!-- Arrow Talker -> Causal Code2Wav -->
  <path d="M390 348H407" fill="none" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <!-- Causal Code2Wav Card -->
  <rect x="411" y="296" width="89" height="104" rx="7" fill="{PAPER}" stroke="{BLUE}" stroke-width="1.35"/>
  <text x="455.5" y="312" text-anchor="middle" fill="{BLUE}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">Code2Wav</text>
  <text x="455.5" y="325.5" text-anchor="middle" fill="{TEAL}" font-family="{font}" font-size="9.0" font-weight="700">{_xml_escape(p2_voc_sub)}</text>
  <rect x="418" y="333" width="75" height="47" rx="5" fill="{CARD_BG}" stroke="{SUBCARD_BORDER}"/>
  <path d="M421 358H489" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <path d="M455 336V377" stroke="{BORDER_OUTER}" stroke-width="1" stroke-dasharray="2.5 2.5"/>
  <path d="{voc_wave}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>
  <text x="455.5" y="392.5" text-anchor="middle" fill="{TEAL}" font-family="{FONT_MONO}" font-size="8.6" font-weight="700">24 kHz · 60 ms</text>

  <text x="30" y="418" fill="{INK_SUB}" font-family="{font}" font-size="10.2" font-weight="600">{_xml_escape(p2_footer)}</text>

  <!-- PANEL 3 (Right Full-Height): Latency Waterfall + Dual-Channel Overlap -->
  <rect x="524" y="56" width="320" height="374" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="540" y="77" fill="{INK_TITLE}" font-family="{font}" font-size="11.8" font-weight="700">{_xml_escape(p3_title)}</text>
  <text x="540" y="94" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="9.8" font-weight="600">{_xml_escape(p3_sub)}</text>

  <!-- Vertical dashed ~200 ms human turn-taking pause line (broken cleanly around y=123..138 & y=183..198 headings and breakdown rows) -->
  <line x1="{x_200:.1f}" y1="112" x2="{x_200:.1f}" y2="122" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="3 2.5"/>
  <line x1="{x_200:.1f}" y1="139" x2="{x_200:.1f}" y2="165" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="4 3"/>
  <line x1="{x_200:.1f}" y1="198" x2="{x_200:.1f}" y2="224" stroke="{TEAL}" stroke-opacity=".70" stroke-width="1.4" stroke-dasharray="4 3"/>
  <circle cx="{x_200:.1f}" cy="112" r="2.8" fill="{TEAL}"/>
  <text x="{x_200 + 6:.1f}" y="115.5" fill="{TEAL}" font-family="{font}" font-size="9.6" font-weight="700">{_xml_escape(p3_human)}</text>

  <!-- Row 1: Cascade Pipeline (1150 ms) -->
  <text x="544" y="133" fill="{TERRACOTTA}" font-family="{font}" font-size="10.4" font-weight="700" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_cas_lbl)}</text>
  <text x="824" y="133" text-anchor="end" fill="{TERRACOTTA}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">1150 ms</text>
  <g>
{cas_bars_svg}
  </g>
  <text x="544" y="176" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="8.4" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_cas_brk)}</text>

  <!-- Row 2: Native Full-Duplex (320 ms) -->
  <text x="544" y="193" fill="{TEAL}" font-family="{font}" font-size="10.4" font-weight="700" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_dup_lbl)}</text>
  <g>
{dup_bars_svg}
  </g>
  <!-- Highlight badge next to 320 ms bar -->
  <rect x="625" y="199" width="{dup_pill_w}" height="24" rx="5" fill="#EBF4F2" stroke="{TEAL}" stroke-width="1.1"/>
  <circle cx="635" cy="211" r="3" fill="{TEAL}" opacity=".35"/>
  <circle class="duplex-dot" cx="635" cy="211" r="3" fill="{TEAL}"/>
  <text x="{dup_pill_tx:.1f}" y="214.5" text-anchor="middle" fill="{TEAL}" font-family="{font}" font-size="10.2" font-weight="700">{_xml_escape(p3_dup_pill)}</text>
  <text x="544" y="233" fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="8.4" paint-order="stroke" stroke="{CARD_BG}" stroke-width="4" stroke-linejoin="round">{_xml_escape(p3_dup_brk)}</text>

  <!-- Waterfall X-axis (0 .. 1200 ms) -->
  <path d="M544 240H820" stroke="{BORDER_OUTER}" stroke-width="1.1"/>
  <g stroke="{BORDER_OUTER}" stroke-width="1">
    <path d="M544 238v5M590 238v5M682 238v5M774 238v5M820 238v5"/>
  </g>
  <g fill="{INK_MUTED}" font-family="{FONT_MONO}" font-size="8.6" text-anchor="middle">
    <text x="544" y="253">0</text>
    <text x="590" y="253" fill="{TEAL}" font-weight="700">200</text>
    <text x="682" y="253">600</text>
    <text x="774" y="253">1000</text>
    <text x="818" y="253">1200ms</text>
  </g>

  <!-- Dual-Channel Overlap Callout Box (Backchannel vs Barge-in) -->
  <rect x="540" y="264" width="288" height="154" rx="6" fill="{SUBCARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="552" y="281" fill="{INK_TITLE}" font-family="{font}" font-size="10.8" font-weight="700">{_xml_escape(p3_ov_title)}</text>

  <!-- Highlight bands for backchannel (amber) and barge-in (terracotta) -->
  <rect x="620" y="288" width="64" height="82" rx="4" fill="{AMBER}" fill-opacity=".12" stroke="{AMBER}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="652" y="299" text-anchor="middle" fill="{AMBER}" font-family="{font}" font-size="8.4" font-weight="700">{_xml_escape(p3_bc_tag)}</text>

  <rect x="734" y="288" width="80" height="82" rx="4" fill="{TERRACOTTA}" fill-opacity=".11" stroke="{TERRACOTTA}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="774" y="299" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="8.4" font-weight="700">{_xml_escape(p3_bi_tag)}</text>

  <!-- User & System channel baselines + waveforms -->
  <path d="M586 317H816M586 353H816" stroke="#DDD6C9" stroke-width="1"/>
  <text x="551" y="320.5" fill="{BLUE}" font-family="{font}" font-size="9.6" font-weight="700">{_xml_escape(p3_user)}</text>
  <text x="551" y="356.5" fill="{TEAL}" font-family="{font}" font-size="9.6" font-weight="700">{_xml_escape(p3_sys)}</text>

  <path d="{ov_user_bc}" fill="none" stroke="{AMBER}" stroke-width="1.75" stroke-linejoin="round"/>
  <path d="{ov_user_bi}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.95" stroke-linejoin="round"/>
  <path d="{ov_sys_wave}" fill="none" stroke="{TEAL}" stroke-width="1.95" stroke-linejoin="round"/>

  <!-- Barge-in rollback vertical cut marker -->
  <line x1="749" y1="302" x2="749" y2="368" stroke="{TERRACOTTA}" stroke-width="1.6" stroke-dasharray="3 2"/>
  <circle cx="749" cy="353" r="3.6" fill="{TERRACOTTA}" stroke="#FFFFFF" stroke-width="1.3"/>
  <path d="M753 353H814" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="2 3" opacity=".55"/>

  <!-- Two takeaway bullets -->
  <text x="552" y="388" fill="{AMBER}" font-family="{font}" font-size="10.2" font-weight="700">{_xml_escape(p3_bul1)}</text>
  <text x="552" y="407" fill="{TERRACOTTA}" font-family="{font}" font-size="10.2" font-weight="700">{_xml_escape(p3_bul2)}</text>
</svg>
"""


def build_duplex_compare(lang: str) -> str:
    """Render duplex-compare SVG (viewBox 0 0 860 280) for lang in {'zh', 'en'}."""
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    if is_zh:
        title = "半双工级联与原生全双工双流交互时序对比图"
        desc = (
            "共享 0 至 3.5 秒时间轴上下对比两种语音交互范式。上方半双工级联管线在用户说完后经历 "
            "1150 ms 静默墙（VAD、ASR、LLM、TTS 串行），且无法处理中途打断；下方原生全双工双流"
            "同步运行用户音频、内心独白文本流与系统音频，320 ms 即开始回复，识别回馈词不误断，"
            "并在真实打断处触发 KV 回滚与平滑让话。"
        )
        b_left = "上：半双工级联（串行等待 1150 ms 静默墙）"
        b_right = "下：原生全双工双流（Inner Monologue + 320 ms 首响）"
        p1_title = "半双工级联管线（Half-Duplex Cascade）"
        p1_badge = "首响 1150 ms · 重叠冲突"
        ch_user = "用户通道"
        ch_sys = "系统通道"
        ch_user2 = "用户音频"
        ch_mono = "内心独白"
        ch_sys2 = "系统音频"
        dead_lbl = "1150 ms 静默（VAD+ASR+LLM+TTS+Net）"
        col_lbl = "× 阻塞 / 截断"

        p2_title = "原生全双工双流（Native Full-Duplex Dual-Stream）"
        p2_badge = "首响 320 ms（快 3.59×）· 边听边想边说"
        bc_badge = "回馈词 · 不中断"
        bi_badge = "真实打断 · KV 回滚"
        tok_listen = "[LISTEN]"
        tok_lead = ["好的", "先看", "码率"]
        tok_cont = "[CONT]"
        tok_mid = "再算"
        tok_rb = "[ROLLBACK]"
        tok_new = ["明白", "改用", "12.5 Hz"]
    else:
        title = "Half-Duplex Cascade vs. Native Full-Duplex Dual-Stream Timeline"
        desc = (
            "Aligned 0 to 3.5 second timeline comparing half-duplex cascaded pipelines against "
            "native full-duplex dual-stream speech language models. Top panel shows 1150 ms "
            "serial dead air (VAD, ASR, LLM, TTS) and blocked barge-in; bottom panel shows "
            "parallel user audio, inner-monologue text stream, and system audio starting in "
            "320 ms, absorbing backchannels without stopping, and executing KV rollback on true barge-in."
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
        dead_lbl = "1150 ms dead air (VAD+ASR+LLM+TTS+Net)"
        col_lbl = "× Blocked / Drop"

        p2_title = "Native Full-Duplex Dual-Stream (User + Inner Monologue + System)"
        p2_badge = "320 ms (3.59× faster) · Simultaneous"
        bc_badge = "Backchannel (cont.)"
        bi_badge = "Barge-in · KV Rollback"
        tok_listen = "[LISTEN]"
        tok_lead = ["Sure,", "check", "rate"]
        tok_cont = "[CONT]"
        tok_mid = "then"
        tok_rb = "[ROLLBACK]"
        tok_new = ["Got it,", "use", "12.5 Hz"]

    # Shared time axis mapping: t in [0.0, 3.5] s -> x in [112, 812] (200 px/s)
    def tx(sec: float) -> float:
        return 112.0 + 200.0 * sec

    # Panel A (Half-Duplex Cascade) waves
    a_user_q = _speech_wave_path(
        tx(0.02), tx(0.84), 85, 8.8, 56, [(0.26, 0.16, 0.95), (0.70, 0.18, 1.0)], 1.25
    )
    a_sys_r = _speech_wave_path(
        tx(2.00), tx(3.38), 111, 8.8, 76,
        [(0.18, 0.12, 0.92), (0.50, 0.15, 1.0), (0.82, 0.13, 0.88)], 1.45, 0.7
    )
    a_user_col = _speech_wave_path(
        tx(2.40), tx(2.96), 85, 8.0, 38, [(0.45, 0.25, 0.96)], 1.15, 0.3
    )

    # Panel B (Native Full-Duplex) waves
    b_user_q = _speech_wave_path(
        tx(0.02), tx(0.84), 184, 8.8, 56, [(0.26, 0.16, 0.95), (0.70, 0.18, 1.0)], 1.25
    )
    b_user_bc = _speech_wave_path(
        tx(1.62), tx(1.92), 184, 6.2, 24, [(0.50, 0.24, 0.92)], 0.95
    )
    b_user_bi = _speech_wave_path(
        tx(2.40), tx(2.92), 184, 9.6, 42, [(0.32, 0.18, 1.0), (0.72, 0.19, 0.92)], 1.20, 0.5
    )
    b_sys_r1 = _speech_wave_path(
        tx(1.17), tx(2.47), 237, 8.8, 74,
        [(0.18, 0.12, 0.92), (0.52, 0.15, 1.0), (0.84, 0.13, 0.90)], 1.45, 0.9
    )
    b_sys_r2 = _speech_wave_path(
        tx(3.12), tx(3.48), 237, 8.4, 26, [(0.48, 0.24, 0.96)], 1.05, 0.2
    )

    # Time ruler ticks
    tick_lines: list[str] = []
    for k in range(8):
        sec = k * 0.5
        xx = tx(sec)
        tick_lines.append(f'    <line x1="{xx:.1f}" y1="248" x2="{xx:.1f}" y2="253" stroke="{BORDER_OUTER}" stroke-width="1"/>')
        tick_lines.append(
            f'    <text x="{xx:.1f}" y="263" text-anchor="middle" fill="{INK_MUTED}" '
            f'font-family="{FONT_MONO}" font-size="8.8">{sec:.1f}s</text>'
        )
    ticks_svg = "\n".join(tick_lines)

    # Inner monologue token pills helper
    def chip(x: float, w: float, label: str, fill: str, txt: str = "#FFFFFF", stroke: str = "none", fs: str = "8.6") -> str:
        st = f' stroke="{stroke}" stroke-width="0.9"' if stroke != "none" else ""
        return (
            f'    <rect x="{x:.1f}" y="202" width="{w:.1f}" height="17" rx="3.5" fill="{fill}"{st}/>'
            f'<text x="{x + w / 2:.1f}" y="213.4" text-anchor="middle" fill="{txt}" '
            f'font-family="{font}" font-size="{fs}" font-weight="700">{_xml_escape(label)}</text>'
        )

    mono_chips = "\n".join([
        chip(tx(0.08), 58, tok_listen, "#EFE8F4", PLUM, "#CBB7D7"),
        chip(tx(0.88), 36, tok_lead[0], PLUM),
        chip(tx(1.09), 36, tok_lead[1], PLUM),
        chip(tx(1.30), 36, tok_lead[2], PLUM),
        chip(tx(1.64), 52, tok_cont, "#FBF2DC", AMBER, AMBER),
        chip(tx(2.05), 36, tok_mid, PLUM),
        chip(tx(2.51), 66, tok_rb, TERRACOTTA),
        chip(tx(2.96), 36, tok_new[0], PLUM),
        chip(tx(3.155), 27, tok_new[1], PLUM),
        chip(tx(3.30), 43, tok_new[2], TEAL, fs="8.1"),
    ])
    bc_fs = "8.4" if is_zh else "8.0"

    vs_x = 420 if is_zh else 426
    r_dot_x = 456 if is_zh else 456

    return f"""<svg xmlns="http://www.w3.org/2000/svg" class="omni-duplex" viewBox="0 0 860 280" role="img" aria-labelledby="duplex-title duplex-desc">
  <title id="duplex-title">{_xml_escape(title)}</title>
  <desc id="duplex-desc">{_xml_escape(desc)}</desc>
  <defs>
    <pattern id="duplex-dots" width="18" height="18" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="{DOT_COLOR}" opacity=".24"/>
    </pattern>
  </defs>

  <!-- Outer warm paper canvas + subtle dot grid -->
  <rect x="1" y="1" width="858" height="278" rx="10" fill="{PAPER}" stroke="{BORDER_OUTER}" stroke-width="1.5"/>
  <rect x="2" y="2" width="856" height="276" rx="9" fill="url(#duplex-dots)"/>

  <!-- Top comparison banner -->
  <rect x="16" y="11" width="828" height="28" rx="6" fill="{BANNER_BG}" stroke="{CARD_BORDER}"/>
  <g font-family="{font}" font-size="11.2" font-weight="700">
    <circle cx="34" cy="25" r="4" fill="{TERRACOTTA}"/>
    <text x="44" y="29" fill="{TERRACOTTA}">{_xml_escape(b_left)}</text>
    <text x="{vs_x}" y="29" text-anchor="middle" fill="{ARROW_GRAY}" font-family="{FONT_MONO}" font-size="10.5">vs</text>
    <circle cx="{r_dot_x}" cy="25" r="4" fill="{TEAL}"/>
    <text x="{r_dot_x + 10}" y="29" fill="{TEAL}">{_xml_escape(b_right)}</text>
  </g>

  <!-- PANEL A (Top): Half-Duplex Cascade -->
  <rect x="16" y="46" width="828" height="79" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="28" y="62.5" fill="{TERRACOTTA}" font-family="{font}" font-size="11.0" font-weight="700">{_xml_escape(p1_title)}</text>
  <text x="832" y="62.5" text-anchor="end" fill="{TERRACOTTA}" font-family="{FONT_MONO}" font-size="9.6" font-weight="700">{_xml_escape(p1_badge)}</text>

  <!-- Baselines & track labels -->
  <path d="M112 85H814M112 111H814" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="28" y="88.5" fill="{BLUE}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(ch_user)}</text>
  <text x="28" y="114.5" fill="{TEAL}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(ch_sys)}</text>

  <!-- 1150 ms dead-air serial block (t=0.85..2.00s -> x=282..512) -->
  <rect x="{tx(0.85):.1f}" y="72" width="230.0" height="46" rx="5" fill="#F9EFEA" stroke="{TERRACOTTA}" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="{tx(0.85) + 115:.1f}" y="99" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="9.0" font-weight="700">{_xml_escape(dead_lbl)}</text>

  <!-- Half-duplex collision marker when user speaks mid-reply -->
  <rect x="{tx(2.38):.1f}" y="72" width="120.0" height="46" rx="5" fill="{TERRACOTTA}" fill-opacity=".09" stroke="{TERRACOTTA}" stroke-opacity=".45" stroke-width="0.9"/>
  <rect x="{tx(3.01):.1f}" y="76" width="96" height="17" rx="3.5" fill="#F9EFEA" stroke="{TERRACOTTA}" stroke-width="0.9"/>
  <text x="{tx(3.01) + 48:.1f}" y="87.5" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="8.6" font-weight="700">{_xml_escape(col_lbl)}</text>

  <!-- Panel A waves -->
  <path d="{a_user_q}" fill="none" stroke="{BLUE}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{a_sys_r}" fill="none" stroke="{TEAL}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{a_user_col}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.65" stroke-dasharray="3 2" stroke-linejoin="round"/>

  <!-- PANEL B (Bottom): Native Full-Duplex Dual-Stream -->
  <rect x="16" y="132" width="828" height="137" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
  <text x="28" y="148.5" fill="{TEAL}" font-family="{font}" font-size="11.0" font-weight="700">{_xml_escape(p2_title)}</text>
  <text x="832" y="148.5" text-anchor="end" fill="{TEAL}" font-family="{FONT_MONO}" font-size="9.6" font-weight="700">{_xml_escape(p2_badge)}</text>

  <!-- Shared vertical alignment guide at User Turn End (t=0.85s), drawn neatly behind pills -->
  <line x1="{tx(0.85):.1f}" y1="118" x2="{tx(0.85):.1f}" y2="224" stroke="{BLUE}" stroke-opacity=".35" stroke-width="1.1" stroke-dasharray="3 3"/>

  <!-- Backchannel band (amber, t=1.53..2.01s -> width 96px for crisp >= 6px left/right label padding) -->
  <rect x="{tx(1.53):.1f}" y="156" width="96.0" height="90" rx="5" fill="{AMBER}" fill-opacity=".11" stroke="{AMBER}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="{tx(1.77):.1f}" y="167.5" text-anchor="middle" fill="{AMBER}" font-family="{font}" font-size="{bc_fs}" font-weight="700">{_xml_escape(bc_badge)}</text>

  <!-- True Barge-in band (terracotta, t=2.38..2.94s -> width 112px) -->
  <rect x="{tx(2.38):.1f}" y="156" width="112.0" height="90" rx="5" fill="{TERRACOTTA}" fill-opacity=".10" stroke="{TERRACOTTA}" stroke-opacity=".42" stroke-width="0.9"/>
  <text x="{tx(2.66):.1f}" y="167.5" text-anchor="middle" fill="{TERRACOTTA}" font-family="{font}" font-size="8.4" font-weight="700">{_xml_escape(bi_badge)}</text>

  <!-- 3 Track Baselines & Labels (drawn BEFORE pills and waveforms so baselines never cut text) -->
  <path d="M112 184H814M112 210.5H814M112 237H814" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="28" y="187.5" fill="{BLUE}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(ch_user2)}</text>
  <text x="28" y="214.0" fill="{PLUM}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(ch_mono)}</text>
  <text x="28" y="240.5" fill="{TEAL}" font-family="{font}" font-size="10.0" font-weight="700">{_xml_escape(ch_sys2)}</text>

  <!-- 320 ms Native Full-Duplex Latency Bracket (t=0.85..1.17s -> x=282..346, cleanly over baseline) -->
  <rect x="{tx(0.85):.1f}" y="225" width="64.0" height="19" rx="4" fill="#EBF4F2" stroke="{TEAL}" stroke-width="1.15"/>
  <text x="{tx(1.01):.1f}" y="237.7" text-anchor="middle" fill="{TEAL}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">320 ms</text>

  <!-- Barge-in rollback vertical line (t=2.47s -> x=606, cleanly to the left of [ROLLBACK] chip) -->
  <line x1="{tx(2.47):.1f}" y1="174" x2="{tx(2.47):.1f}" y2="246" stroke="{TERRACOTTA}" stroke-width="1.7" stroke-dasharray="3.5 2.5"/>

  <!-- Track 1: User Audio -->
  <path d="{b_user_q}" fill="none" stroke="{BLUE}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{b_user_bc}" fill="none" stroke="{AMBER}" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="{b_user_bi}" fill="none" stroke="{TERRACOTTA}" stroke-width="1.95" stroke-linejoin="round"/>

  <!-- Track 2: Inner Monologue Text Stream -->
  <g>
{mono_chips}
  </g>

  <!-- Track 3: System Audio + Barge-in Rollback Cut -->
  <path d="{b_sys_r1}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>
  <circle cx="{tx(2.47):.1f}" cy="237" r="4.0" fill="{TERRACOTTA}" stroke="#FFFFFF" stroke-width="1.4"/>
  <path d="M{tx(2.50):.1f} 237H{tx(3.10):.1f}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="2.5 3" opacity=".55"/>
  <path d="{b_sys_r2}" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>

  <!-- Shared Time Axis Footer -->
  <line x1="112" y1="248" x2="812" y2="248" stroke="{BORDER_OUTER}" stroke-width="1.1"/>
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

    if name.endswith("-en.svg"):
        cjk = CJK_RE.findall(content)
        if cjk:
            errors.append(f"{name}: stray CJK characters found: {''.join(cjk[:12])!r}")

    if "still" in name or name.startswith("duplex-compare"):
        if "@keyframes" in content:
            errors.append(f"{name}: static SVG must not contain @keyframes")
    else:
        if "@keyframes" not in content:
            errors.append(f"{name}: animated cover must contain @keyframes")
        if "prefers-reduced-motion: reduce" not in content:
            errors.append(f"{name}: animated cover must handle prefers-reduced-motion: reduce")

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
