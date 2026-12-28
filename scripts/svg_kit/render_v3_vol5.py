"""Native bilingual publication SVG renderers for Vol.5 v3 (6 pairs: Ch29-Ch34).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v5_01_corpora_dialects_9annos.svg      (Ch29: 34 featured speech/dialect/SV/AVSR corpora radar + 9 industrial annotation schemas)
  02  svg_v3_v5_02_understanding_12annos_21map.svg  (Ch30: 26 featured understanding/duplex/TTS corpora + 60/144 closure + full 21-schema panoramic map)
  03  svg_v3_v5_03_4redlines_8elements_mvp.svg      (Ch31: 4 audio eval redlines + 8-element anti-gaming shield + 2-day private eval MVP roadmap)
  04  svg_v3_v5_04_tracks12_21bench_20cases.svg     (Ch32: SSOT Track 1 (15) & Track 2 (6) benchmarks + 20 CLI cases across angles A01-A05)
  05  svg_v3_v5_05_tracks35_24bench_24cases.svg     (Ch33: SSOT Track 3 (15) / Track 4 (6) / Track 5 (3) benchmarks + 24 CLI cases across angles A06-A11)
  06  svg_v3_v5_06_tracks67_5hardcases_269ssot.svg  (Ch34: Track 6-7 20 benchmarks + 269 active SSOT + B46 tombstone + 5 hard-case Plan B2 pending slots + Case-07 7-step loop)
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

V5_WIDTH: float = 1080.0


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
        canvas.text(x + 10.0, y + 1.0 + header_h / 2.0, title, size=10.5, fill=st["text"], weight=700, anchor="start")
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
        canvas.text(x + w / 2.0, y + 1.0 + header_h / 2.0, title, size=10.5, fill=st["text"], weight=700, anchor="middle")
    return (x + 10.0, y + header_h + 8.0, w - 20.0, h - header_h - 16.0)


def _finalize_canvas(canvas: ArchSvgCanvas, bottom_y: float) -> tuple[str, SvgCanvas]:
    """Snap canvas height cleanly to rendered content bottom with balanced margin."""
    canvas.height = float(math.ceil(bottom_y + 14.0))
    return canvas.to_svg(), canvas


def _poly_path(pts: list[tuple[float, float]]) -> str:
    cmds = [f"M {pts[0][0]:.2f},{pts[0][1]:.2f}"]
    for px, py in pts[1:]:
        cmds.append(f"L {px:.2f},{py:.2f}")
    cmds.append("Z")
    return " ".join(cmds)


# ---------------------------------------------------------------------------
# 01: Speech / Dialect / SV / AVSR 34 Corpora Radar + 9 Schemas (Ch29)
# ---------------------------------------------------------------------------

def build_v3_v5_01_corpora_dialects_9annos(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "语音、方言与 AVSR 精选语料四维剖面及 9 类工业标注标本（Ch29）",
            "Speech, Dialect & AVSR 34-Corpora Profile + 9 Industrial Annotation Schemas (Ch29)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧呈现 Ch29 34 个精选语料的四维分布雷达与许可结构，右侧解剖 9 类基础标注标本格式与时间戳边界高发陷阱",
            "Guide: 4D radar & license structure of 34 featured Ch29 corpora (left) and 9 industrial annotation schemas with boundary traps (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程底线：Ch29 34 精选语料覆盖 T1 ASR/方言（21）与 T2 会议/说话人/AVSR（13），数据入库须先核四层许可并校准 RTTM / TextGrid / CTM 时间戳边界。",
            "Rule: Ch29 covers 34 featured corpora (21 T1 ASR/dialect + 13 T2 meeting/SV/AVSR); verify 4-layer licenses and calibrate RTTM/TextGrid/CTM boundaries before ingest.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 468.0
    right_w = V5_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 588.0

    # LEFT PANEL A: 34 Featured Corpora 4D Radar & Profile
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 34 精选语料四维雷达与剖面（T1=21 / T2=13）", "A. 34 Featured Corpora 4D Radar & Profile"), lang),
        role="encode",
        badge="34 / 144 Corpora",
        lang=lang,
    )

    # A1: 4D Diamond Radar Card
    a1_h = 286.0
    a1_ix, a1_iy, a1_iw, _ = _draw_panel_card(
        canvas,
        lx,
        ly + 2.0,
        lw,
        a1_h,
        pick_text(T("A1. 三类主力语料族四维覆盖雷达", "A1. 4D Coverage Radar of 3 Core Corpus Families"), lang),
        role="input",
        badge="4 Dimensions",
        lang=lang,
        header_h=25.0,
    )

    # Radar geometry (centered cleanly with generous outer margins for labels)
    rcx = a1_ix + a1_iw / 2.0
    rcy = a1_iy + 104.0
    rr = 72.0
    # Angles: top (-90), right (0), bottom (90), left (180)
    dirs = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]

    # Concentric diamond grid (33%, 66%, 100%)
    for frac in (0.33, 0.66, 1.0):
        pts = [(rcx + dx * rr * frac, rcy + dy * rr * frac) for dx, dy in dirs]
        canvas.path(
            _poly_path(pts),
            fill="#FAF8F3" if frac == 1.0 else "none",
            stroke="#D6D0C4",
            stroke_width=0.9,
            dash="" if frac == 1.0 else "3,2",
        )
    # Cross axes
    canvas.line(rcx, rcy - rr, rcx, rcy + rr, stroke="#C6BFB2", stroke_width=0.9)
    canvas.line(rcx - rr, rcy, rcx + rr, rcy, stroke="#C6BFB2", stroke_width=0.9)

    # Three corpus family profiles: [Duration, Dialect/Age, Far-Field/AV, Open License]
    profiles = [
        ("encode", [0.95, 0.72, 0.35, 0.90], T("多语通用 ASR", "Multilingual ASR")),
        ("decode", [0.55, 0.96, 0.48, 0.36], T("方言/老幼/耳语", "Dialect/Age/Whisper")),
        ("output", [0.46, 0.42, 0.96, 0.72], T("远场会议/SV/AVSR", "Meeting/SV/AVSR")),
    ]
    for prole, vals, _ in profiles:
        st_p = role_style(prole)
        pts = [(rcx + dirs[i][0] * rr * vals[i], rcy + dirs[i][1] * rr * vals[i]) for i in range(4)]
        canvas.path(_poly_path(pts), fill=st_p["fill"], stroke="none", opacity=0.22)
        canvas.path(_poly_path(pts), fill="none", stroke=st_p["stroke"], stroke_width=1.8)
        for px, py in pts:
            canvas.circle(px, py, 2.8, fill=st_p["stroke"], stroke=PALETTE["surface"], stroke_width=0.8)

    # Four axis labels placed strictly outside the diamond with >= 12 px clearance
    canvas.text(rcx, rcy - rr - 14.0, pick_text(T("时长规模 (10h-1.1M h)", "Duration (10h-1.1M h)"), lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle")
    canvas.text(rcx + rr + 10.0, rcy - 7.0, pick_text(T("语种与方言", "Languages &"), lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="start")
    canvas.text(rcx + rr + 10.0, rcy + 9.0, pick_text(T("吴/粤/川/闽/老幼", "Dialects/Age"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="start")
    canvas.text(rcx, rcy + rr + 15.0, pick_text(T("远场混响 / 阵列 / AVSR 唇读", "Far-Field Reverb / Array / AVSR"), lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle")
    canvas.text(rcx - rr - 10.0, rcy - 7.0, pick_text(T("许可开放度", "Open License"), lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="end")
    canvas.text(rcx - rr - 10.0, rcy + 9.0, pick_text(T("绿 14 / 黄 7 / 红 13", "G14 / Y7 / R13"), lang), size=9.5, fill=PALETTE["ink_2"], anchor="end")

    # Legend strip below radar (3 items evenly spaced)
    leg_r_y = a1_iy + 214.0
    canvas.rect(a1_ix, leg_r_y, a1_iw, 30.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=4.5)
    leg_col_w = a1_iw / 3.0
    for idx, (prole, _, plbl) in enumerate(profiles):
        st_p = role_style(prole)
        lx_i = a1_ix + idx * leg_col_w + 8.0
        canvas.rect(lx_i, leg_r_y + 10.0, 10.0, 10.0, fill=st_p["stroke"], stroke="none", rx=2.0)
        canvas.text(lx_i + 15.0, leg_r_y + 15.0, pick_text(plbl, lang), size=9.5, fill=PALETTE["ink"], weight=600, anchor="start")

    # A2: 4D Profile Summary Cards (4 compact rows)
    a2_y = ly + 2.0 + a1_h + 12.0
    a2_h = 246.0
    a2_ix, a2_iy, a2_iw, _ = _draw_panel_card(
        canvas,
        lx,
        a2_y,
        lw,
        a2_h,
        pick_text(T("A2. 34 精选语料四维速查与许可分布", "A2. 34 Corpora 4D Reference & License Mix"), lang),
        role="output",
        badge="G14 / Y7 / R13",
        lang=lang,
        header_h=25.0,
    )

    dim_rows = [
        (
            "encode",
            T("时长", "Scale"),
            T("YODAS v3 (>1.1M h)、VoxPopuli (400k h)、LibriHeavy (50k h)、WenetSpeech (10k h)", "YODAS v3 (>1.1M h), VoxPopuli (400k h), LibriHeavy (50k h), WenetSpeech (10k h)"),
        ),
        (
            "decode",
            T("方言", "Dialect"),
            T("吴/粤/川/闽（WenetSpeech-Wu/Yue/Chuan、TAT-MOE）+ 老幼耳语（MyST、SeniorTalk、AISHELL-6）", "Wu/Yue/Chuan/Min (WenetSpeech-Wu/Yue/Chuan, TAT-MOE) + Child/Senior/Whisper (MyST, SeniorTalk)"),
        ),
        (
            "backbone",
            T("声学", "Channel"),
            T("会议阵列（AMI、AISHELL-4、NOTSOFAR-1）、车载（AISHELL-5）、声纹/唇读（VoxCeleb2、LRS3-TED）", "Meetings (AMI, AISHELL-4, NOTSOFAR-1), In-Car (AISHELL-5), SV/AVSR (VoxCeleb2, LRS3-TED)"),
        ),
        (
            "output",
            T("许可", "License"),
            T("绿灯 14 项可直用，黄灯 7 项须分源核权，红灯 13 项含非商或受限条款须登记台账", "14 green direct-use, 7 yellow per-source check, 13 red non-commercial/gated terms logged in ledger"),
        ),
    ]
    tag_w = 52.0
    row_h = 46.0
    row_gap = 6.0
    for idx, (rrole, rtag, rdesc) in enumerate(dim_rows):
        ry_i = a2_iy + 2.0 + idx * (row_h + row_gap)
        st_r = role_style(rrole)
        canvas.rect(a2_ix, ry_i, a2_iw, row_h, fill=st_r["tint"], stroke=st_r["border_soft"], stroke_width=0.9, rx=4.5)
        canvas.rect(a2_ix + 5.0, ry_i + 11.0, tag_w, 24.0, fill=st_r["fill"], stroke=st_r["stroke"], stroke_width=0.9, rx=4.0)
        canvas.text(a2_ix + 5.0 + tag_w / 2.0, ry_i + 23.0, pick_text(rtag, lang), size=9.5, fill=st_r["text"], weight=700, anchor="middle")
        rlines = wrap_text_lang(rdesc, a2_iw - tag_w - 18.0, lang, font_size=9.5)
        canvas.multiline_text(a2_ix + tag_w + 13.0, ry_i + 8.0, rlines[:2], size=9.5, line_height=1.32, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: 9 Industrial Annotation Schemas + Boundary Traps
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. Ch29 9 类工业标注标本解剖与时间戳边界陷阱", "B. Ch29 9 Industrial Annotation Schemas & Timestamp Traps"), lang),
        role="backbone",
        badge="9 / 21 Schemas",
        lang=lang,
    )

    # 3x3 Schema Grid
    schemas_9 = [
        ("input", "01 Kaldi", "wav.scp / utt2spk / text", T("经典离线切分与说话人映射，全链路基准起点", "Classic offline split & speaker map; baseline ingest")),
        ("encode", "02 Lhotse", "RecordingSet + CutSet", T("惰性切片、多通道阵列与动态混音主流格式", "Lazy cuts, multi-mic arrays & on-the-fly mixing")),
        ("backbone", "03 TextGrid", "Praat Interval / Point", T("音素/声调边界毫秒精标，强制对齐核查首选", "Millisecond phone/tone tiers for alignment audit")),
        ("decode", "04 RTTM", "SPEAKER file ch tbeg dur", T("多人说话人日志与 DER 重叠分段标准契约", "Multi-speaker diarization & DER overlap contract")),
        ("output", "05 STM / CTM", "NIST Segment / Word", T("段级参考 STM 对照词级识别 CTM 算精准对齐", "Segment ref STM vs word hyp CTM for NIST scoring")),
        ("input", "06 VAD", "start_ms / end_ms / lbl", T("端点起止、静音填充与防尾音截断活动区间", "Speech endpoints, pad guard & tail-cut intervals")),
        ("encode", "08 SimulST VTT", "cue_start / lag / AL", T("同声传译流式字幕块与平均延时 AL 同步记录", "Streaming SimulST cues with Average Lagging logs")),
        ("decode", "17 Hotword CTM", "phrase / score / span", T("热词偏置与唤醒词帧级起止区间及误报评估", "Hotword biasing spans, confidence & false alarms")),
        ("output", "18 SOT-SC", "spk1 <sc> spk2 <sc>", T("多人重叠发言按起始时刻排序的单流串联转写", "Serialized overlapping transcripts sorted by onset")),
    ]
    g_col_gap = 10.0
    g_row_gap = 10.0
    card_w = (rw - 2 * g_col_gap) / 3.0
    card_h = 114.0
    for idx, (srole, sname, sfld, sdesc) in enumerate(schemas_9):
        col = idx % 3
        row = idx // 3
        cx = rx + col * (card_w + g_col_gap)
        cy = ry + 2.0 + row * (card_h + g_row_gap)
        st_s = role_style(srole)
        canvas.rect(cx, cy, card_w, card_h, fill=st_s["tint"], stroke=st_s["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(cx + 8.0, cy + 15.0, sname, size=9.8, fill=st_s["text"], weight=700)
        canvas.rect(cx + 6.0, cy + 27.0, card_w - 12.0, 21.0, fill=PALETTE["panel"], stroke=st_s["border_soft"], stroke_width=0.75, rx=3.5)
        canvas.text(cx + card_w / 2.0, cy + 37.5, sfld, size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
        slines = wrap_text_lang(sdesc, card_w - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 54.0, slines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # Bottom B2: Timestamp Boundary Traps (3 structured warnings)
    trap_y = ry + 2.0 + 3 * card_h + 2 * g_row_gap + 14.0
    trap_h = 166.0
    st_red = role_style("accent_red")
    canvas.rect(rx, trap_y, rw, trap_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.3, rx=6.0)
    canvas.text(
        rx + 10.0,
        trap_y + 17.0,
        pick_text(T("时间戳边界三大高发陷阱（对齐与评测前必检）", "3 High-Frequency Timestamp Boundary Traps (Check Before Scoring)"), lang),
        size=10.0,
        fill=ACCENT_RED,
        weight=700,
    )

    traps = [
        (
            T("1. Collar 与重叠丢标", "1. Collar & Overlap Drop"),
            T("0.25 s 容差会掩盖短话轮抢话，RTTM 漏标重叠区间将令 DER 虚假偏低。", "0.25 s collars mask short turns; missing RTTM overlaps artificially deflate DER."),
        ),
        (
            T("2. 采样率舍入与长窗漂移", "2. Sample-Rate Drift"),
            T("16/48 kHz 帧移换算误差在长会议音频持续累计，导致 TextGrid 与 CTM 整体偏移。", "16/48 kHz hop rounding accumulates over long meetings, shifting TextGrid vs CTM."),
        ),
        (
            T("3. 排序反转与延时漏计", "3. Onset Inversion & Lag"),
            T("SOT-SC 未按真实开口起止排序或 SimulST VTT 漏记首词发射时刻，评测结果失效。", "Unsorted SOT-SC <sc> order or omitted VTT emit timestamps invalidates SimulST AL."),
        ),
    ]
    for idx, (tt, td) in enumerate(traps):
        ty_i = trap_y + 32.0 + idx * 42.0
        canvas.rect(rx + 8.0, ty_i, rw - 16.0, 36.0, fill=PALETTE["surface"], stroke=st_red["border_soft"], stroke_width=0.85, rx=4.0)
        canvas.text(rx + 16.0, ty_i + 11.0, pick_text(tt, lang), size=9.5, fill=ACCENT_RED, weight=700)
        canvas.text(rx + 16.0, ty_i + 26.0, pick_text(td, lang), size=9.5, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=(),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 02: 26 Understanding/Duplex/TTS Corpora + 12 New Schemas & Full 21 Map (Ch30)
# ---------------------------------------------------------------------------

def build_v3_v5_02_understanding_12annos_21map(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "理解、副语言与全双工语料版图及全书 21 类工业标注标本全景（Ch30）",
            "Understanding, Paralinguistics & Duplex Corpora + Full 21-Schema Panoramic Map (Ch30)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方汇总 Ch30 26 个精选语料并与 Ch29 闭环 60 精讲 / 144 全库，下方完整展开 21 类工业标注标本（高亮 Ch30 新增 12 类）",
            "Guide: 26 featured Ch30 corpora closing the 60-featured / 144-total catalog (top) and panoramic map of all 21 schemas highlighting 12 new Ch30 schemas (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "全景闭环：Ch29（34 语料 + 9 标本）与 Ch30（26 语料 + 12 标本）共同构成 60 书内精讲 / 144 全库语料与 21 类全栈标注标本体系。",
            "Closure: Ch29 (34 corpora + 9 schemas) and Ch30 (26 corpora + 12 schemas) jointly deliver 60 featured / 144 total corpora and all 21 annotation schemas.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 780.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    full_w = V5_WIDTH - 2 * pad_x

    # TOP PANEL A: 26 Featured Corpora + 60 / 144 Closure
    top_h = 216.0
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        full_w,
        top_h,
        pick_text(T("A. Ch30 26 精选理解/音乐/副语言/全双工/TTS 语料与 60/144 全库闭环", "A. Ch30 26 Featured Corpora (Scene / Music / Duplex / TTS) & 60/144 Closure"), lang),
        role="encode",
        badge="26 + 34 = 60 / 144",
        lang=lang,
    )

    # 4 track cards on left + 1 closure summary card on right
    sum_w = 248.0
    card_gap = 10.0
    left_area_w = aw - sum_w - card_gap
    tc_w = (left_area_w - 3 * card_gap) / 4.0
    tc_h = 166.0

    ch30_groups = [
        (
            "input",
            T("声景与事件 (T3a)", "Sound Events (T3a)"),
            "6 Featured",
            T("AudioSet、FSD50K、Clotho v2.1、WavCaps、ESC-50 / UrbanSound8K、DnR v2/v3", "AudioSet, FSD50K, Clotho v2.1, WavCaps, ESC-50 / UrbanSound8K, DnR v2/v3"),
            T("多标签声景与三轨混合", "Multi-label scene & 3-stem"),
        ),
        (
            "encode",
            T("音乐与音视频 (T3b)", "Music & AV (T3b)"),
            "7 Featured",
            T("MusicCaps、MusicBench、OpenAQA-5M、CoTA、AVQA、Ego4D & Ego-Exo4D", "MusicCaps, MusicBench, OpenAQA-5M, CoTA, AVQA, Ego4D & Ego-Exo4D"),
            T("乐理描述与长视听推理", "Music theory & AV CoT"),
        ),
        (
            "backbone",
            T("副语言与双工 (T4)", "Paraling & Duplex (T4)"),
            "7 Featured",
            T("IEMOCAP、MSP-Podcast、Fisher、Switchboard-1、CANDOR、SpokenWOZ、VoiceAssistant-400K", "IEMOCAP, MSP-Podcast, Fisher, Switchboard-1, CANDOR, SpokenWOZ, VoiceAssistant-400K"),
            T("情感、抢话与双轨话轮", "Emotion, barge-in & turns"),
        ),
        (
            "decode",
            T("TTS/MOS 与安全 (T5+)", "TTS/MOS & Safety (T5+)"),
            "6 Featured",
            T("Emilia-YODAS、WenetSpeech4TTS、LibriTTS/-R/-P、BVCC、SOMOS、NISQA（含安全扩展）", "Emilia-YODAS, WenetSpeech4TTS, LibriTTS/-R/-P, BVCC, SOMOS, NISQA (+ safety ext.)"),
            T("高保真合成与主客观 MOS", "Clean TTS & MOS calibration"),
        ),
    ]
    for idx, (rl, gt, gbdg, gitems, gfoot) in enumerate(ch30_groups):
        gx = ax + idx * (tc_w + card_gap)
        gy = ay + 2.0
        st = role_style(rl)
        canvas.rect(gx, gy, tc_w, tc_h, fill=st["tint"], stroke=st["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(gx + 8.0, gy + 15.0, pick_text(gt, lang), size=9.6, fill=st["text"], weight=700)
        canvas.rect(gx + 6.0, gy + 26.0, tc_w - 12.0, 19.0, fill=PALETTE["panel"], stroke=st["border_soft"], stroke_width=0.75, rx=3.5)
        canvas.text(gx + tc_w / 2.0, gy + 35.5, gbdg, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        glines = wrap_text_lang(gitems, tc_w - 16.0, lang, font_size=9.5)
        canvas.multiline_text(gx + 8.0, gy + 51.0, glines[:5], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])
        canvas.line(gx + 8.0, gy + tc_h - 24.0, gx + tc_w - 8.0, gy + tc_h - 24.0, stroke=st["border_soft"], stroke_width=0.8)
        canvas.text(gx + tc_w / 2.0, gy + tc_h - 11.0, pick_text(gfoot, lang), size=9.5, fill=st["text"], weight=600, anchor="middle")

    # Right closure summary box (60 Featured / 144 Total Corpora)
    sx = ax + left_area_w + card_gap
    sy = ay + 2.0
    st_o = role_style("output")
    canvas.rect(sx, sy, sum_w, tc_h, fill=st_o["tint"], stroke=st_o["stroke"], stroke_width=1.3, rx=6.0)
    canvas.text(sx + sum_w / 2.0, sy + 16.0, pick_text(T("144 语料全库闭环账本", "144-Corpus Catalog Closure"), lang), size=10.0, fill=st_o["text"], weight=700, anchor="middle")
    closure_rows = [
        ("encode", T("Ch29 语音/方言/AVSR", "Ch29 Speech/Dialect/AVSR"), "34"),
        ("backbone", T("Ch30 理解/双工/TTS", "Ch30 Scene/Duplex/TTS"), "26"),
        ("output", T("书内精讲闭环合计", "Book-Featured Total"), "60"),
        ("input", T("站点扩展全库（+84）", "Site Extension (+84)"), "144"),
    ]
    for idx, (crl, clbl, cval) in enumerate(closure_rows):
        ry_i = sy + 30.0 + idx * 32.0
        st_c = role_style(crl)
        canvas.rect(sx + 8.0, ry_i, sum_w - 16.0, 26.0, fill=PALETTE["surface"], stroke=st_c["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(sx + 16.0, ry_i + 13.0, pick_text(clbl, lang), size=9.5, fill=PALETTE["ink"], weight=600 if idx >= 2 else 500)
        canvas.text(sx + sum_w - 16.0, ry_i + 13.0, cval, size=10.0, fill=st_c["text"], weight=700, anchor="end", mono=True)

    # BOTTOM PANEL B: Full 21-Schema Panoramic Map (12 Ch30 Highlighted + 9 Ch29 Linked)
    sec2_y = y + top_h + 14.0
    sec2_h = 408.0
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        full_w,
        sec2_h,
        pick_text(T("B. 全书 21 类工业标注标本完整全景图（高亮 Ch30 12 类新标本 + 衔接 Ch29 9 类）", "B. Full 21 Industrial Annotation Schemas Panorama (12 New Ch30 Highlighted + 9 Ch29 Linked)"), lang),
        role="backbone",
        badge="12 New + 9 Ch29 = 21",
        lang=lang,
    )

    # B1: 12 New Ch30 Schemas (4 cols x 3 rows)
    schemas_12 = [
        ("encode", "07 AudioSet", T("多标签声学本体 + 强弱时间轴", "Ontology multi-label + strong/weak span")),
        ("backbone", "09 Full-Duplex", T("双轨话轮、抢话、附和与静默段", "Dual-track turns, barge-in & backchannel")),
        ("input", "10 WDS-Megatron", T("WebDataset tar 分片与变长索引", "WebDataset tar shards & varlen index")),
        ("decode", "11 AudioCoT", T("声学证据引用链与分步推理轨迹", "Acoustic evidence chain & CoT steps")),
        ("output", "12 MCP played_ms", T("工具调用载荷与已播毫秒偏移锚", "Tool-call payload + played_ms anchor")),
        ("decode", "13 DPO Counterfactual", T("同音频反事实胜负对（防长度偏置）", "Counterfactual chosen/rejected pairs")),
        ("output", "14 RLVR tIoU", T("可验证时间区间交并比奖励真值", "Verifiable temporal IoU reward ground truth")),
        ("accent_red", "15 RedTeam", T("声学越狱、副语言攻击与安全审计", "Audio jailbreak & safety audit schema")),
        ("input", "16 WebRTC-SIP", T("丢包、抖动、AEC 与通话信令事件", "Packet loss, jitter, AEC & SIP telemetry")),
        ("encode", "19 Music JAMS", T("节拍、和弦、曲式与多轨音乐标注", "Beats, chords, structure & multi-track")),
        ("backbone", "20 AVSR Lip ROI", T("人脸唇部框、关键点与音画帧对齐", "Lip ROI bbox, landmarks & AV frame sync")),
        ("decode", "21 TTS SSML", T("韵律、停顿、重音与情感控制标签", "Prosody, pauses, stress & emotion tags")),
    ]
    c12_gap_x = 10.0
    c12_gap_y = 10.0
    c12_w = (bw - 3 * c12_gap_x) / 4.0
    c12_h = 68.0
    for idx, (srl, sname, sdesc) in enumerate(schemas_12):
        col = idx % 4
        row = idx // 4
        cx = bx + col * (c12_w + c12_gap_x)
        cy = by + 2.0 + row * (c12_h + c12_gap_y)
        st = role_style(srl)
        canvas.rect(cx, cy, c12_w, c12_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.25, rx=5.5)
        canvas.text(cx + 9.0, cy + 16.0, sname, size=9.8, fill=st["text"], weight=700)
        draw_arch_badge(canvas, cx + c12_w - 6.0, cy + 16.0, "Ch30", role=srl, lang=lang, font_size=9.5, anchor="end")
        slines = wrap_text_lang(sdesc, c12_w - 18.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 9.0, cy + 31.0, slines[:2], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    # Connector strip + B2: Ch29 9 Base Schemas Link Band
    b2_y = by + 2.0 + 3 * c12_h + 2 * c12_gap_y + 18.0
    b2_h = 112.0
    # 3 upward/downward dashed bridge connectors showing schema continuity
    for frac in (0.2, 0.5, 0.8):
        px = bx + bw * frac
        canvas.line(px, b2_y - 16.0, px, b2_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.3, dash="3,2", arrow_end="arch-control")

    st_in = role_style("input")
    canvas.rect(bx, b2_y, bw, b2_h, fill=PALETTE["panel"], stroke=st_in["stroke"], stroke_width=1.15, dash="5,3", rx=6.0)
    canvas.text(
        bx + 10.0,
        b2_y + 16.0,
        pick_text(T("衔接 Ch29 9 类基础标注标本（音频切分 · 对齐 · 日志 · 串联转写底座）", "Linked Ch29 Base Schemas (9 Foundation Formats: Splitting, Alignment, Diarization & SOT)"), lang),
        size=9.8,
        fill=st_in["text"],
        weight=700,
    )

    ch29_chips_row1 = ["01 Kaldi", "02 Lhotse", "03 TextGrid", "04 RTTM", "05 STM-CTM"]
    ch29_chips_row2 = ["06 VAD", "08 SimulST VTT", "17 Hotword CTM", "18 SOT-SC"]
    chip_gap = 10.0
    chip_w = (bw - 20.0 - 4 * chip_gap) / 5.0
    chip_h = 30.0
    for idx, lbl in enumerate(ch29_chips_row1):
        cx = bx + 10.0 + idx * (chip_w + chip_gap)
        cy = b2_y + 30.0
        canvas.rect(cx, cy, chip_w, chip_h, fill=PALETTE["surface"], stroke=st_in["border_soft"], stroke_width=1.0, rx=4.5)
        canvas.text(cx + chip_w / 2.0, cy + chip_h / 2.0, lbl, size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
    for idx, lbl in enumerate(ch29_chips_row2):
        cx = bx + 10.0 + idx * (chip_w + chip_gap)
        cy = b2_y + 68.0
        canvas.rect(cx, cy, chip_w, chip_h, fill=PALETTE["surface"], stroke=st_in["border_soft"], stroke_width=1.0, rx=4.5)
        canvas.text(cx + chip_w / 2.0, cy + chip_h / 2.0, lbl, size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
    # 5th slot on row 2: Closure pill
    cx_sum = bx + 10.0 + 4 * (chip_w + chip_gap)
    cy_sum = b2_y + 68.0
    canvas.rect(cx_sum, cy_sum, chip_w, chip_h, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.15, rx=4.5)
    canvas.text(cx_sum + chip_w / 2.0, cy_sum + chip_h / 2.0, pick_text(T("9 + 12 = 21 标本全栈", "9 + 12 = 21 Full Stack"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("control",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 03: 4 Audio Eval Redlines + 8-Element Anti-Gaming Shield + 2-Day MVP (Ch31)
# ---------------------------------------------------------------------------

def build_v3_v5_03_4redlines_8elements_mvp(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "四条音频评测红线、八要素防刷分盾牌与 2 天私有评测 MVP 路线图（Ch31）",
            "4 Audio Eval Redlines, 8-Element Anti-Gaming Shield & 2-Day Private Eval MVP (Ch31)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧构建四条不可逾越评测红线与八要素性能口径防刷分盾牌，右侧拆解 2 天四个半天搭建私有业务评测 MVP 闭环",
            "Guide: 4 non-negotiable audio eval redlines & 8-element reporting shield (left) plus 4-half-day private eval MVP build plan (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "评测铁律：未齐备八要素的榜单分不可横向比对；上线前须跑通 150-300 条黄金集、G38 + eval_bench.py / Sim-12 评分、30 条盲听与 AR-01 审计。",
            "Rule: Scores lacking the 8 elements are non-comparable; ship only after 150-300 clip gold set, G38 + eval_bench.py / Sim-12 runs, 30-clip blind AB & AR-01 audit.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 532.0
    right_w = V5_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 592.0

    # LEFT PANEL A: 4 Audio Eval Redlines + 8-Element Anti-Gaming Shield
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. 四条音频评测红线与八要素防刷分盾牌", "A. 4 Audio Eval Redlines & 8-Element Shield"), lang),
        role="accent_red",
        badge="Anti-Gaming Shield",
        lang=lang,
    )

    # A1: 4 Redlines stacked strips
    redlines = [
        (
            "R1",
            T("禁跨听测面板直接比较绝对 MOS 分", "No Cross-Panel Absolute MOS Comparison"),
            T("不同人群、锚点与音量基准不可直比；仅允许同组盲听、CMOS、MUSHRA 或 95% 置信区间对照。", "Never compare absolute MOS across panels; use same-panel blind ABX, CMOS, MUSHRA or 95% CI."),
        ),
        (
            "R2",
            T("代理指标 != 真人盲听（SIM-o vs SIM-r / Whisper 归一化）", "Proxies != Blind Human (SIM-o vs SIM-r / Norm Trap)"),
            T("UTMOS/FAD/LLM 裁判无法替代人耳；须区分原声 SIM-o 与重建 SIM-r，严查 Whisper 文本归一化误差。", "UTMOS/FAD/LLM judges cannot replace human ears; split SIM-o vs SIM-r and audit Whisper text norm."),
        ),
        (
            "R3",
            T("严分 streaming、strictly causal 与实测实时 RTF", "Split Streaming, Strictly Causal & Measured RTF"),
            T("明示前瞻帧数、硬件 SKU 与并发路数，RTF 必须按新增帧移时长归一化而非整句时长。", "State lookahead frames, GPU/CPU SKU & concurrency; normalize RTF by new frame hop, not full clip."),
        ),
        (
            "R4",
            T("伪影探针强制核查（降噪 / 量化 / 低码率）", "Mandatory Artifact Probes (Denoise / Quant / Low-bps)"),
            T("任何前端增强或低码率编解码须同步回听副语言情感、声调 f0 拐点与高频擦音畸变。", "Audit paralinguistics, tonal f0 contours & high-freq fricatives after denoising, quant or low-bps codecs."),
        ),
    ]
    rl_h = 74.0
    rl_gap = 9.0
    st_red = role_style("accent_red")
    for idx, (rcode, rtitle, rdesc) in enumerate(redlines):
        ry_i = ly + 2.0 + idx * (rl_h + rl_gap)
        canvas.rect(lx, ry_i, lw, rl_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.15, rx=5.5)
        # Left shield badge
        canvas.rect(lx + 8.0, ry_i + 15.0, 34.0, 44.0, fill=ACCENT_RED, stroke="none", rx=5.0)
        canvas.text(lx + 25.0, ry_i + 37.0, rcode, size=10.5, fill="#FFFFFF", weight=700, anchor="middle", mono=True)
        canvas.text(lx + 52.0, ry_i + 17.0, pick_text(rtitle, lang), size=9.8, fill=ACCENT_RED, weight=700)
        rlines = wrap_text_lang(rdesc, lw - 62.0, lang, font_size=9.5)
        canvas.multiline_text(lx + 52.0, ry_i + 31.0, rlines[:2], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # A2: 8-Element Reporting Shield Matrix (2 rows x 4 cols)
    a2_y = ly + 2.0 + 4 * rl_h + 3 * rl_gap + 14.0
    a2_h = 204.0
    a2_ix, a2_iy, a2_iw, _ = _draw_panel_card(
        canvas,
        lx,
        a2_y,
        lw,
        a2_h,
        pick_text(T("八要素性能口径防刷分盾牌（缺一不可发榜）", "8-Element Reporting Shield (All Required)"), lang),
        role="backbone",
        badge="8 Elements",
        lang=lang,
        header_h=25.0,
    )

    elems_8 = [
        ("input", T("1. 数据集与划分", "1. Dataset & Split"), T("明确版本、子集与去重口径", "Exact version, split & dedup")),
        ("encode", T("2. 声学条件", "2. Acoustics"), T("SNR、混响 RT60 与采样率", "SNR, RT60 & sample rate")),
        ("backbone", T("3. 因果与前瞻", "3. Causality"), T("前瞻帧数、块长与流式态", "Lookahead, chunk & mode")),
        ("decode", T("4. 指标与方向", "4. Metric Def"), T("公式、归一器与高低优劣", "Formula, norm & direction")),
        ("output", T("5. 同条件基线", "5. Fair Baseline"), T("同数据同算力对照复现", "Same-data fair baseline")),
        ("input", T("6. 统计与种子", "6. Stats & Seed"), T("多随机种子均值与置信区间", "Seeds, mean & 95% CI")),
        ("encode", T("7. 算力与延迟", "7. Compute/RTF"), T("硬件 SKU、并发与帧移 RTF", "SKU, batch & hop RTF")),
        ("output", T("8. 一手出处", "8. Provenance"), T("论文/提交 SHA 与实测日期", "Paper/SHA & test date")),
    ]
    eg_x, eg_y = 8.0, 8.0
    ew = (a2_iw - 3 * eg_x) / 4.0
    eh = 74.0
    for idx, (erl, et, ed) in enumerate(elems_8):
        col = idx % 4
        row = idx // 4
        ex = a2_ix + col * (ew + eg_x)
        ey = a2_iy + 2.0 + row * (eh + eg_y)
        st_e = role_style(erl)
        canvas.rect(ex, ey, ew, eh, fill=st_e["tint"], stroke=st_e["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(ex + 6.0, ey + 15.0, pick_text(et, lang), size=9.5, fill=st_e["text"], weight=700)
        elines = wrap_text_lang(ed, ew - 12.0, lang, font_size=9.5)
        canvas.multiline_text(ex + 6.0, ey + 30.0, elines[:2], size=9.5, line_height=1.25, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: 2-Day Private Business Eval MVP Roadmap (4 Half-Days)
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 2 天搭建私有业务评测 MVP 四半天实战路线图", "B. 2-Day Private Eval MVP Roadmap (4 Half-Days)"), lang),
        role="output",
        badge="48h MVP Loop",
        lang=lang,
    )

    stages = [
        (
            "input",
            "Day 1 AM",
            T("0-4 h", "0-4 h"),
            T("黄金集分层抽样与去污染隔离", "Stratified Golden Set & Decontamination"),
            T(
                "按真实长尾（噪声、方言、抢话、专名）分层抽样 150-300 条 (推荐 200 条) 独立真值；音频指纹 + 13-gram 查重隔离并 chmod -R a-w 只读冻结。",
                "Sample 150-300 clips (rec. 200) across noise, dialects, barge-in & entities; dedup via audio fingerprint + 13-gram and freeze read-only.",
            ),
            T("产出：150-300 条只读黄金集 + SHA-256 清单", "Output: 150-300 read-only gold set + SHA-256"),
        ),
        (
            "encode",
            "Day 1 PM",
            T("4-8 h", "4-8 h"),
            T("G38 声学核 + eval_bench.py / Sim-12 上线", "G38 Acoustics + eval_bench.py / Sim-12"),
            T(
                "G38 专算 SI-SDR / STOI / LUFS 与 AR-01 探针；eval_bench.py / Sim-12 锁双边幂等归一化算 WER/MER、实体、静音插入与帧移 RTF。",
                "G38 computes SI-SDR / STOI / LUFS & AR-01 probes; eval_bench.py / Sim-12 pin idempotent norm for WER/MER, entities & hop RTF.",
            ),
            T("产出：G38 + eval_bench.py 冻结基线 JSON", "Output: G38 + eval_bench.py baseline JSON"),
        ),
        (
            "backbone",
            "Day 2 AM",
            T("8-12 h", "8-12 h"),
            T("30 条匿名盲听标定与文本先验审计", "30-Clip Blind Calibration & Prior Audit"),
            T(
                "抽样 30 条（统一 -18 LUFS）做匿名 A/B 与 CMOS 盲听标定代理相关性；跑静音/纯文本置换审计（AR-01）并同步回听伪影探针。",
                "Run 30 clips (-18 LUFS) blind A/B & CMOS calibration; run silence/text-only swap audits (AR-01) plus artifact listening probes.",
            ),
            T("产出：30 条盲听一致率 + AR-01 退化差值表", "Output: 30-clip blind log + AR-01 prior delta"),
        ),
        (
            "output",
            "Day 2 PM",
            T("12-16 h", "12-16 h"),
            T("CI 回归闸门与八要素基线入库", "CI Regression Gate & 8-Element Freeze"),
            T(
                "将八要素性能基线与红线阈值写入 CI 门禁；每次模型迭代或量化改动自动阻断指标回退、延迟超标与伪影告警，固化可持续评测飞轮。",
                "Commit 8-element baseline & redline thresholds into CI gates; block model/quant PRs on metric drops, RTF spikes or artifact regressions automatically.",
            ),
            T("产出：CI 自动门禁 + 可追溯版本回归看板", "Output: Automated CI gate + versioned scorecard"),
        ),
    ]

    st_h = 122.0
    st_gap = 18.0
    badge_col_w = 78.0
    for idx, (srole, sday, shrs, stitle, sdesc, sout) in enumerate(stages):
        sy_i = ry + 4.0 + idx * (st_h + st_gap)
        st_s = role_style(srole)
        canvas.rect(rx, sy_i, rw, st_h, fill=st_s["tint"], stroke=st_s["stroke"], stroke_width=1.2, rx=6.0)
        # Left day pill column
        canvas.rect(rx + 6.0, sy_i + 8.0, badge_col_w, st_h - 16.0, fill=st_s["fill"], stroke=st_s["stroke"], stroke_width=1.0, rx=5.0)
        canvas.text(rx + 6.0 + badge_col_w / 2.0, sy_i + 44.0, sday, size=10.0, fill=st_s["text"], weight=700, anchor="middle", mono=True)
        canvas.text(rx + 6.0 + badge_col_w / 2.0, sy_i + 68.0, pick_text(shrs, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

        tx0 = rx + badge_col_w + 16.0
        tw0 = rw - badge_col_w - 24.0
        canvas.text(tx0, sy_i + 17.0, pick_text(stitle, lang), size=10.0, fill=st_s["text"], weight=700)
        slines = wrap_text_lang(sdesc, tw0, lang, font_size=9.5)
        canvas.multiline_text(tx0, sy_i + 30.0, slines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])
        canvas.rect(tx0, sy_i + st_h - 26.0, tw0, 20.0, fill=PALETTE["surface"], stroke=st_s["border_soft"], stroke_width=0.8, rx=3.5)
        canvas.text(tx0 + 7.0, sy_i + st_h - 16.0, pick_text(sout, lang), size=9.5, fill=st_s["text"], weight=600)

        # Downward connector arrow to next half-day
        if idx < 3:
            ax_mid = rx + rw / 2.0
            canvas.line(ax_mid, sy_i + st_h + 1.0, ax_mid, sy_i + st_h + st_gap - 2.0, stroke=ACCENT_GREEN, stroke_width=1.6, arrow_end="arch-control")

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("control",),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="output")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 04: Track 1 (15) & Track 2 (6) Benchmarks + 20 CLI Cases (A01-A05) (Ch32)
# ---------------------------------------------------------------------------

def build_v3_v5_04_tracks12_21bench_20cases(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Track 1–2 21 大核心基准版图与 A01–A05 五角度 20 道诊断真题（Ch32）",
            "Track 1-2: 21 Core Benchmarks & 20 CLI Cases Across Angles A01-A05 (Ch32)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方对齐 SSOT Track 1（15 精讲：ASR/方言/会议/声纹/AVSR）与 Track 2（6 精讲：通用音频/副语言/音乐），下方拆解 A01–A05 五角度 20 道真题",
            "Guide: SSOT Track 1 (15: ASR/dialect/meeting/SV/AVSR) & Track 2 (6: general audio/paraling/music) (top), and 20 CLI cases across angles A01-A05 (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "诊断要点：Track 1（15 项）守住多语/方言/会议/声纹/AVSR 听清底线，Track 2（6 项）直测声景/副语言/音乐理解，A01–A05 20 题一键经 eval_bench.py 复现。",
            "Insight: Track 1 (15) covers ASR/dialect/meeting/SV/AVSR, Track 2 (6) audits general audio/paraling/music, and A01-A05 (Q-01..Q-20) run via eval_bench.py.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 780.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)
    full_w = V5_WIDTH - 2 * pad_x

    # TOP PANEL A: SSOT Track 1 (15) & Track 2 (6) Core Benchmarks
    top_h = 286.0
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        full_w,
        top_h,
        pick_text(
            T(
                "A. SSOT Track 1（15 精讲：ASR/方言/会议/声纹/AVSR）与 Track 2（6 精讲：通用音频/副语言/音乐）",
                "A. SSOT Track 1 (15: ASR/Dialect/Meeting/SV/AVSR) & Track 2 (6: General/Paraling/Music)",
            ),
            lang,
        ),
        role="encode",
        badge="21 Featured (15 + 6)",
        lang=lang,
    )

    sub_gap = 14.0
    sub_w = (aw - sub_gap) / 2.0
    sub_h = 236.0

    # Track 1 Left Subcard (15 Featured: B50, B52, B55, B56, B90, B92, B93, B94, B96, B98, B108, B118, B122, B124, B125)
    t1_ix, t1_iy, t1_iw, _ = _draw_panel_card(
        canvas,
        ax,
        ay + 2.0,
        sub_w,
        sub_h,
        pick_text(T("Track 1：ASR / 方言 / 会议翻译 / 声纹 / AVSR", "Track 1: ASR / Dialect / Meeting / SV / AVSR"), lang),
        role="input",
        badge="15 Featured",
        lang=lang,
        header_h=25.0,
    )
    t1_rows = [
        (
            T("通用 / 长音频 / 多语 / 翻译（5）", "General / Long / Multiling / ST (5)"),
            T("Open ASR (B50)、FLEURS (B56)、Earnings-22 (B90)、WenetSpeech (B92)、CoVoST 2 (B96)", "HF Open ASR, FLEURS, Earnings-22, WenetSpeech, CoVoST 2 (B50/56/90/92/96)"),
        ),
        (
            T("中文多域 / 方言 / 口音 / 热词（4）", "Dialects, Accents & Hotwords (4)"),
            T("AISHELL-1/2/4 (B93)、WenetSpeech-Wu/Yue (B124)、EdAcc (B108)、ContextASR (B125)", "AISHELL-1/2/4, WenetSpeech-Wu/Yue, EdAcc, ContextASR (B93/108/124/125)"),
        ),
        (
            T("会议阵列 / 日志 / 声纹 / AVSR（6）", "Meetings, Diarization, SV & AVSR (6)"),
            T("AMI (B52)、DIHARD III (B55)、NOTSOFAR-1 (B94)、AISHELL-5 (B122)、CN-Celeb.E、LRS3/MuAViC", "AMI, DIHARD III, NOTSOFAR-1, AISHELL-5, CN-Celeb.E, LRS2/3/MuAViC (6)"),
        ),
    ]
    for idx, (rt, rd) in enumerate(t1_rows):
        ry_i = t1_iy + 2.0 + idx * 50.0
        canvas.rect(t1_ix, ry_i, t1_iw, 44.0, fill=role_style("input")["tint"], stroke=role_style("input")["border_soft"], stroke_width=0.9, rx=4.5)
        canvas.text(t1_ix + 8.0, ry_i + 13.0, pick_text(rt, lang), size=9.5, fill=role_style("input")["text"], weight=700)
        canvas.text(t1_ix + 8.0, ry_i + 30.0, pick_text(rd, lang), size=9.5, fill=PALETTE["ink_2"])

    pills1 = ["WER / CER", "cpWER / DER", "BLEU / MER", "EER / B-WER"]
    pw1 = (t1_iw - 3 * 8.0) / 4.0
    py1 = t1_iy + 158.0
    for idx, ptxt in enumerate(pills1):
        px = t1_ix + idx * (pw1 + 8.0)
        canvas.rect(px, py1, pw1, 24.0, fill=PALETTE["panel"], stroke=role_style("input")["stroke"], stroke_width=0.95, rx=4.0)
        canvas.text(px + pw1 / 2.0, py1 + 12.0, ptxt, size=9.5, fill=role_style("input")["text"], weight=700, anchor="middle", mono=True)

    # Track 2 Right Subcard (6 Featured: B04, B14, B15, B19, B27, B66 — strictly no Codec!)
    t2_ix, t2_iy, t2_iw, _ = _draw_panel_card(
        canvas,
        ax + sub_w + sub_gap,
        ay + 2.0,
        sub_w,
        sub_h,
        pick_text(T("Track 2：通用音频 / 副语言 / 音乐问答", "Track 2: General Audio / Paraling / Music"), lang),
        role="backbone",
        badge="6 Featured",
        lang=lang,
        header_h=25.0,
    )
    t2_rows = [
        (
            T("综合声景与开放指令（B14 / B15）", "Scene & Open Audio QA (B14 / B15)"),
            T("AIR-Bench（19 基础 + 2k 开放）、AudioBench（8 任务 / 26 集，Llama-3 裁判）", "AIR-Bench (19 found. + 2k chat), AudioBench (8 tasks / 26 sets, Llama-3)"),
        ),
        (
            T("副语言隐式与精细感知（B19 / B04）", "Paralinguistics & MMSU (B19 / B04)"),
            T("SD-Eval（7,303 句情绪/口音/年龄/环境）、MMSU（5,000 题 / 47 项语音感知）", "SD-Eval (7,303 clips, 4-dim cues), MMSU (5,000 QA / 47 tasks, vs mmsu)"),
        ),
        (
            T("全谱系指令与音乐问答（B27 / B66）", "Universal & Music QA (B27 / B66)"),
            T("Dynamic-SUPERB Phase-2（累计 180 任务）、MuChoMusic（1,187 音乐问答）", "Dynamic-SUPERB Phase-2 (180 tasks), MuChoMusic (1,187 music QA / 644)"),
        ),
    ]
    for idx, (rt, rd) in enumerate(t2_rows):
        ry_i = t2_iy + 2.0 + idx * 50.0
        canvas.rect(t2_ix, ry_i, t2_iw, 44.0, fill=role_style("backbone")["tint"], stroke=role_style("backbone")["border_soft"], stroke_width=0.9, rx=4.5)
        canvas.text(t2_ix + 8.0, ry_i + 13.0, pick_text(rt, lang), size=9.5, fill=role_style("backbone")["text"], weight=700)
        canvas.text(t2_ix + 8.0, ry_i + 30.0, pick_text(rd, lang), size=9.5, fill=PALETTE["ink_2"])

    pills2 = ["Macro-Acc", "AR-01 Gain", "Llama-3 Judge", "4-Dim Cue"]
    for idx, ptxt in enumerate(pills2):
        px = t2_ix + idx * (pw1 + 8.0)
        canvas.rect(px, py1, pw1, 24.0, fill=PALETTE["panel"], stroke=role_style("backbone")["stroke"], stroke_width=0.95, rx=4.0)
        canvas.text(px + pw1 / 2.0, py1 + 12.0, ptxt, size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle", mono=True)

    # BOTTOM PANEL B: 5 Angle Cards A01-A05 (Q-01..Q-20) aligned 100% with benchmarks_cli.json & Ch32 §32.4
    sec2_y = y + top_h + 14.0
    sec2_h = 324.0
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        full_w,
        sec2_h,
        pick_text(
            T("B. A01–A05 五大诊断角度与 20 道 CLI 真题矩阵（Q-01..Q-20，对应 benchmarks_cli.json）", "B. 5 Diagnostic Angles A01-A05 & 20 CLI Cases (Q-01..Q-20, benchmarks_cli.json)"),
            lang,
        ),
        role="decode",
        badge="20 Cases (5 x 4)",
        lang=lang,
    )

    angles_a01_a05 = [
        (
            "accent_red",
            T("A01 抗噪、混响与\n多失真转写稳健性", "A01 Noise, Reverb &\nMulti-Distortion"),
            "A01 · Q-01..Q-04",
            T("HF Open ASR URGENT24、LibriSpeech test-other、URGENT 2026、DNS/WHAMR!", "Open ASR URGENT24, LibriSpeech other, URGENT 2026, DNS/WHAMR!"),
            T("防静音复读幻觉与生成增强捏造音素，联报 WER、插入率与 SI-SDRi。", "Catch silence loops & hallucinated phonemes via WER, Ins-Rate & SI-SDRi."),
            "WER / Ins / SI-SDRi",
        ),
        (
            "encode",
            T("A02 方言、口音与\n语码转换识别", "A02 Dialect, Accent &\nCode-Switching"),
            "A02 · Q-05..Q-08",
            T("WenetSpeech / AISHELL-2、SwitchLingua / CS、AfriSpeech、FLEURS / CV", "WenetSpeech/AISHELL-2, SwitchLingua/CS, AfriSpeech, FLEURS/CV"),
            T("普通话 CER 极低却在混说与 102 语长尾飙升，须双边幂等算 MER。", "Low Mandarin CER hides CS & 102-lang spikes; score MER idempotently."),
            "CER / MER / Macro",
        ),
        (
            "backbone",
            T("A03 热词专名、长句\n规范化与流式同传", "A03 Hotwords, ITN &\nStreaming SimulST"),
            "A03 · Q-09..Q-12",
            T("Earnings22 / SPGI、LibriHeavy、RealSI 中英同传、SAP 非典型发声", "Earnings22/SPGI, LibriHeavy, RealSI SimulST, SAP atypical speech"),
            T("整体 WER 遮掩财经 OOV 漏召与长句标点，同传须质量与延时 AL 同报。", "Global WER hides OOV & ITN drops; pair SimulST BLEU/COMET with AL."),
            "Entity / ITN / AL",
        ),
        (
            "input",
            T("A04 多说话人重叠\n分离与说话人日志", "A04 Multi-Speaker\nOverlap & Diarization"),
            "A04 · Q-13..Q-16",
            T("CHiME-8 / NOTSOFAR-1、AliMeeting / AISHELL-4、DIHARD III、AMI", "CHiME-8/NOTSOFAR-1, AliMeeting/AISHELL-4, DIHARD III, AMI/LibriMix"),
            T("0.25 s Collar 掩盖重叠话轮错配，强制零容差 DER 联报 tcpWER/cpCER。", "0.25s collar hides overlap swaps; report 0.0s DER with tcpWER/cpCER."),
            "tcpWER / cpCER / DER",
        ),
        (
            "output",
            T("A05 神经 Codec、声调\n擦音与零样本合成", "A05 Codec, Tones &\nZero-Shot TTS"),
            "A05 · Q-17..Q-20",
            T("Codec-SUPERB、SEED-TTS hard、CV3-Eval / TTSDS2、InstructTTS", "Codec-SUPERB, SEED-TTS hard, CV3-Eval/TTSDS2, InstructTTSEval"),
            T("低码率抹平声调与 4-8 kHz 擦音，零样本难句须防复读与韵律失控。", "Low-bps smears tones & 4-8kHz fricatives; audit repeat & prosody traps."),
            "dWER / PESQ / SIM",
        ),
    ]
    cg = 9.0
    cw5 = (bw - 4 * cg) / 5.0
    ch5 = 270.0
    for idx, (trl, tt, tbdg, tbench, ttrap, tmet) in enumerate(angles_a01_a05):
        cx = bx + idx * (cw5 + cg)
        cy = by + 2.0
        st = role_style(trl)
        canvas.rect(cx, cy, cw5, ch5, fill=st["tint"], stroke=st["stroke"], stroke_width=1.2, rx=6.0)
        # 2-line Header band
        canvas.rect(cx + 1.0, cy + 1.0, cw5 - 2.0, 34.0, fill=st["fill"], stroke="none", rx=5.0)
        t_lines = pick_text(tt, lang).split("\n")
        canvas.multiline_text(cx + cw5 / 2.0, cy + 6.0, t_lines[:2], size=9.5, line_height=1.22, fill=st["text"], weight=700, anchor="middle")
        # Question range pill
        canvas.rect(cx + 7.0, cy + 40.0, cw5 - 14.0, 20.0, fill=PALETTE["surface"], stroke=st["border_soft"], stroke_width=0.8, rx=3.5)
        canvas.text(cx + cw5 / 2.0, cy + 50.0, tbdg, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        # Covered benchmarks
        blines = wrap_text_lang(tbench, cw5 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 67.0, blines[:4], size=9.5, line_height=1.26, fill=PALETTE["ink"])
        # Divider
        canvas.line(cx + 8.0, cy + 144.0, cx + cw5 - 8.0, cy + 144.0, stroke=st["border_soft"], stroke_width=0.8, dash="3,2")
        # Trap / defense
        slines = wrap_text_lang(ttrap, cw5 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 151.0, slines[:4], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])
        # Bottom metric bar
        canvas.rect(cx + 7.0, cy + ch5 - 28.0, cw5 - 14.0, 21.0, fill=PALETTE["panel"], stroke=st["stroke"], stroke_width=0.85, rx=3.5)
        canvas.text(cx + cw5 / 2.0, cy + ch5 - 17.5, tmet, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=(),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="decode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 05: Track 3 (15) / Track 4 (6) / Track 5 (3) + 24 CLI Cases (A06-A11) (Ch33)
# ---------------------------------------------------------------------------

def build_v3_v5_05_tracks35_24bench_24cases(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Track 3–5 24 大核心基准版图与 A06–A11 六角度 24 道诊断真题（Ch33）",
            "Track 3-5: 24 Core Benchmarks & 24 CLI Cases Across Angles A06-A11 (Ch33)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方对齐 SSOT Track 3（15 推理/长音频/多模态）、Track 4（6 口语对话/智能体）与 Track 5（3 全双工），下方展开 A06–A11 六角度 24 道真题",
            "Guide: SSOT Track 3 (15 reasoning/long/AV), Track 4 (6 spoken dialog/agent) & Track 5 (3 full-duplex) (top), and 24 CLI cases across A06-A11 (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "核心结论：赛道 3–5 精讲 24 项基准（15 + 6 + 3）联动 A06–A11 共 24 题，直查文本捷径、多跳推理断链、口语遗忘与 250 ms 级全双工轮次控制。",
            "Takeaway: Tracks 3-5 (15 + 6 + 3 = 24 benchmarks) paired with A06-A11 (Q-21..Q-44) audit text shortcuts, multi-hop reasoning, spoken forgetting & full-duplex timing.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 810.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)
    full_w = V5_WIDTH - 2 * pad_x

    # TOP PANEL A: SSOT Track 3 (15) / Track 4 (6) / Track 5 (3) = 24 Featured Benchmarks
    top_h = 286.0
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        full_w,
        top_h,
        pick_text(
            T(
                "A. SSOT Track 3（15 精讲）/ Track 4（6 精讲）/ Track 5（3 精讲）24 大核心基准版图",
                "A. SSOT Track 3 (15) / Track 4 (6) / Track 5 (3): 24 Featured Benchmarks",
            ),
            lang,
        ),
        role="backbone",
        badge="24 Featured (15+6+3)",
        lang=lang,
    )

    col_gap = 12.0
    col_w = (aw - 2 * col_gap) / 3.0
    col_h = 236.0

    tracks_35 = [
        (
            "encode",
            T("Track 3：推理 / 长音频 / 多模态", "Track 3: Reasoning / Long / AV"),
            "15 Featured",
            [
                ("MMAU / MMAU-Pro / MMAR / SAKURA", T("27/49 技能推理、剥离 <think> 与多跳保持", "27/49 skills, <think> strip & hop retention")),
                ("VoiceGiraffe / BLAB / AudioMarathon", T("小时级检索、长程定位与 MultiChallenge", "Hour-scale recall, BLAB & MultiChallenge")),
                ("OmniBench / WorldSense / Daily-Omni", T("OmniVideoBench & Video-MME 音画消融", "OmniVideoBench & Video-MME AV ablation")),
                ("Big-Bench Audio / SpeechMMLU", T("UltraEval-Audio 统一容器与 S2T/S2S 分列", "UltraEval-Audio suite & S2T/S2S split")),
            ],
            T("核心考法：AR-01 消融 + 长窗跨段推理", "Focus: AR-01 ablation + long AV recall"),
        ),
        (
            "backbone",
            T("Track 4：口语对话 / 语音智能体", "Track 4: Dialog & Voice Agent"),
            "6 Featured",
            [
                ("VoiceBench (B16)", T("同基座口语遗忘税（严分 mmsu-sub）", "Same-base spoken forgetting (vs mmsu)")),
                ("OpenAudioBench / URO-Bench", T("异构分制分列（B17）与 40 套分轨（B20）", "Split metrics (B17) & 40-set Pro (B20)")),
                ("IFEval-Audio (B24)", T("显式格式-语义与门 OSR（防空壳 JSON）", "Format-content OSR gate (no shell JSON)")),
                ("VoiceAgentBench / τ-Voice", T("多步工具 Pass@1 与 τ³-Voice 连续可靠", "Tool Pass@1 & τ³-Voice k-pass closure")),
            ],
            T("核心考法：抗口语遗忘 + 多步工具闭环", "Focus: Anti-forgetting + tool closure"),
        ),
        (
            "output",
            T("Track 5：全双工实时交互", "Track 5: Full-Duplex Realtime"),
            "3 Featured",
            [
                ("Full-Duplex-Bench v3 (B38)", T("串联 v1/v1.5/v2：停顿/附和 TOR 与打断", "Chains v1/v1.5/v2: pause/BC TOR & turn")),
                ("HumDial-FDBench (B39)", T("物理双通道真人自然对话与微重叠计时", "Dual-channel human dialog & overlap")),
                ("Talking Turns (B47)", T("Switchboard 40 ms 因果语义-韵律 EOT", "Switchboard 40 ms causal semantic EOT")),
                ("DuplexSLA / TickTock-Bench", T("姊妹件：非阻塞工具触发与静默推测加速", "Sisters: non-blocking tools & spec. dec.")),
            ],
            T("核心考法：五维双工前沿 + <250 ms 停播", "Focus: 5D duplex Pareto + <250 ms stop"),
        ),
    ]

    for idx, (rl, tt, tbdg, rows_i, tfoot) in enumerate(tracks_35):
        cx = ax + idx * (col_w + col_gap)
        cy = ay + 2.0
        st = role_style(rl)
        cix, ciy, ciw, _ = _draw_panel_card(
            canvas,
            cx,
            cy,
            col_w,
            col_h,
            pick_text(tt, lang),
            role=rl,
            badge=tbdg,
            lang=lang,
            header_h=25.0,
        )
        for r_idx, (bn, bd) in enumerate(rows_i):
            ry_i = ciy + 1.0 + r_idx * 41.0
            canvas.rect(cix, ry_i, ciw, 36.0, fill=st["tint"], stroke=st["border_soft"], stroke_width=0.85, rx=4.0)
            canvas.text(cix + 7.0, ry_i + 11.5, bn, size=9.5, fill=st["text"], weight=700)
            canvas.text(cix + 7.0, ry_i + 25.5, pick_text(bd, lang), size=9.5, fill=PALETTE["ink_2"])
        canvas.rect(cix, ciy + 168.0, ciw, 24.0, fill=PALETTE["panel"], stroke=st["stroke"], stroke_width=0.9, rx=4.0)
        canvas.text(cix + ciw / 2.0, ciy + 180.0, pick_text(tfoot, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")

    # BOTTOM PANEL B: 6 Angle Cards A06-A11 (Q-21..Q-44) aligned 100% with benchmarks_cli.json & Ch33
    sec2_y = y + top_h + 14.0
    sec2_h = 336.0
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        full_w,
        sec2_h,
        pick_text(
            T("B. A06–A11 六大诊断角度与 24 道 CLI 真题矩阵（Q-21..Q-44，对应 benchmarks_cli.json）", "B. 6 Diagnostic Angles A06-A11 & 24 CLI Cases (Q-21..Q-44, benchmarks_cli.json)"),
            lang,
        ),
        role="decode",
        badge="24 Cases (6 x 4)",
        lang=lang,
    )

    angles_a06_a11 = [
        (
            "accent_red",
            T("A06 反文本捷径与听觉失明", "A06 Anti-Text-Shortcut"),
            "Q-21..Q-24",
            T("基准：SAKURA、HalluAudio、Daily-Omni、OmniBench & WorldSense", "Suites: SAKURA, HalluAudio, Daily-Omni, OmniBench & WorldSense"),
            T("核查：强制 AR-01 静音消融、Yes-Rate 幻觉审计与去字幕三模态消融，剥离盲答虚高分。", "Check: Enforce AR-01 audio-blind ablation, Yes-Rate audit & subtitle-free trimodal tests."),
        ),
        (
            "encode",
            T("A07 多步声学推理与跨学科", "A07 Multi-Step Reasoning"),
            "Q-25..Q-28",
            T("基准：MMAU v05.15.25、MMAU-Pro、MMAR、MMSU（47 项语言/声学）", "Suites: MMAU v05.15.25, MMAU-Pro, MMAR, MMSU (47 skills)"),
            T("核查：排查双耳下混空间盲区、长段 <think> 反向缩放漂移与单跳到多跳条件保持率。", "Check: Audit binaural mono-downmix loss, <think> inverted scaling & multi-hop retention."),
        ),
        (
            "decode",
            T("A08 副语言反讽与情绪翻转", "A08 Paraling & Sarcasm"),
            "Q-29..Q-32",
            T("基准：ParaPairAudioBench、SD-Eval、WildSpeech-Bench、EmoBox", "Suites: ParaPairAudioBench, SD-Eval, WildSpeech-Bench, EmoBox"),
            T("核查：同字面靠低降调/重音/叹息反转意图；禁前置强降噪，情绪评测须跨说话人划分。", "Check: Flip literal intent via pitch/stress/sigh; forbid heavy denoise & enforce LOSO."),
        ),
        (
            "input",
            T("A09 超长检索与格式遵循", "A09 Long Recall & Format"),
            "Q-33..Q-36",
            T("基准：VoiceGiraffe、BLAB、AudioMarathon、MultiChallenge & IFEval", "Suites: VoiceGiraffe, BLAB, AudioMarathon, MultiChallenge & IFEval"),
            T("核查：小时级单录音跨段定位、事件计数与显存/延迟压测，联审多轮记忆与 OSR 与门。", "Check: Hour-scale retrieval, duration/count & VRAM stress paired with multi-turn OSR."),
        ),
        (
            "backbone",
            T("A10 音乐视听、裁判与垂类", "A10 Music/AV & Verticals"),
            "Q-37..Q-40",
            T("基准：MuChoMusic、OmniVideoBench / Video-MME、AudioJudge、MARVEL / DCASE", "Suites: MuChoMusic, OmniVideo/Video-MME, AudioJudge, MARVEL/DCASE"),
            T("核查：拦截歌词与字幕捷径、审计自动裁判位置与长度偏置，并覆盖临床/生物/工业声。", "Check: Block lyric/subtitle shortcuts, audit judge bias & cover clinical/bio/DCASE."),
        ),
        (
            "output",
            T("A11 全双工停顿、附和与接话", "A11 Duplex Pause & EOT"),
            "Q-41..Q-44",
            T("基准：Full-Duplex-Bench v1/v1.5、HumDial-FDBench、Talking Turns / CANDOR", "Suites: Full-Duplex-Bench v1/v1.5, HumDial-FDBench, Talking Turns"),
            T("核查：思考停顿不抢话、短附和不清空缓冲、真插话 <250 ms 停嘴并校准语义-韵律 EOT。", "Check: Hold thinking pauses & backchannels, yield <250 ms on barge-in & calibrate EOT."),
        ),
    ]

    ag_x, ag_y = 12.0, 12.0
    aw3 = (bw - 2 * ag_x) / 3.0
    ah3 = 135.0
    for idx, (arl, at, abdg, asuites, acheck) in enumerate(angles_a06_a11):
        col = idx % 3
        row = idx // 3
        ax_i = bx + col * (aw3 + ag_x)
        ay_i = by + 2.0 + row * (ah3 + ag_y)
        st = role_style(arl)
        canvas.rect(ax_i, ay_i, aw3, ah3, fill=st["tint"], stroke=st["stroke"], stroke_width=1.2, rx=6.0)
        canvas.rect(ax_i + 1.0, ay_i + 1.0, aw3 - 2.0, 26.0, fill=st["fill"], stroke="none", rx=5.0)
        canvas.text(ax_i + 8.0, ay_i + 14.0, pick_text(at, lang), size=9.6, fill=st["text"], weight=700)
        draw_arch_badge(canvas, ax_i + aw3 - 6.0, ay_i + 14.0, abdg, role=arl, lang=lang, font_size=9.5, anchor="end")

        slines = wrap_text_lang(asuites, aw3 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(ax_i + 8.0, ay_i + 33.0, slines[:2], size=9.5, line_height=1.26, fill=PALETTE["ink"])
        canvas.line(ax_i + 8.0, ay_i + 70.0, ax_i + aw3 - 8.0, ay_i + 70.0, stroke=st["border_soft"], stroke_width=0.8, dash="3,2")
        clines = wrap_text_lang(acheck, aw3 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(ax_i + 8.0, ay_i + 76.0, clines[:3], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=(),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 06: Track 6-7 + 269 SSOT & B46 + 5 Hard-Case Plan B2 Slots + Case-07 (Ch34)
# ---------------------------------------------------------------------------

def build_v3_v5_06_tracks67_5hardcases_269ssot(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Track 6–7 基准与 269 全库闭环、5 条难例 Plan B2 槽位及 Case-07 选型（Ch34）",
            "Track 6-7 & 269 SSOT Closure, 5 Hard-Case Plan B2 Slots & Case-07 Loop (Ch34)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧收官 Track 6 安全/伪造与 Track 7 TTS/克隆 20 大基准及 269 有效项闭环，右侧呈现 5 条真实难例 Plan B2 待填槽位与 Case-07 7 步选型",
            "Guide: Track 6 safety/spoof & Track 7 TTS/codec 20 benchmarks + 269-active SSOT closure (left); 5 real hard cases Plan B2 pending slots & Case-07 loop (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "终局收官：269 唯一有效项（144 语料 + 125 有效基准，B46 永久墓碑防 ID 漂移）配 60 道 16 角度真题与 Plan B2 零造假协议，构成完整评测闭环。",
            "Finale: 269 active catalog entries (144 corpora + 125 active benchmarks; B46 tombstoned), 60 16-angle cases & Plan B2 zero-fabrication protocol close the eval loop.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V5_WIDTH, 790.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 472.0
    right_w = V5_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 610.0

    # LEFT PANEL A: Track 6-7 (20 Benchmarks) + 269 Active SSOT & 60 Cases Closure
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. Track 6–7 20 大基准与 269 全库闭环统计", "A. Track 6-7 (20 Benchmarks) & 269 SSOT Closure"), lang),
        role="encode",
        badge="269 Active + B46",
        lang=lang,
    )

    # A1: Track 6 Safety / Spoof / Watermark / Privacy (13 Featured)
    a1_h = 180.0
    a1_ix, a1_iy, a1_iw, _ = _draw_panel_card(
        canvas,
        lx,
        ly + 2.0,
        lw,
        a1_h,
        pick_text(T("Track 6：安全 / 伪造 / 幻觉 / 水印与隐私（13 精选）", "Track 6: Safety / Spoof / Hallucination / Privacy (13)"), lang),
        role="accent_red",
        badge="13 Benchmarks",
        lang=lang,
        header_h=25.0,
    )
    t6_rows = [
        (T("安全越狱与护栏", "Safety & Jailbreak"), T("AudioSafetyBench / AudioGuard、SACRED-Bench、JALMBench、VoiceJailbreak", "AudioSafetyBench / AudioGuard, SACRED-Bench, JALMBench, VoiceJailbreak")),
        (T("深度伪造与部分篡改", "Deepfake & Spoof"), T("ASVspoof 5、PartialSpoof、In-The-Wild、CodecFake+、DFADD、WildSpoof", "ASVspoof 5, PartialSpoof, In-The-Wild, CodecFake+, DFADD, WildSpoof")),
        (T("音频与音画幻觉审计", "Audio/AV Halluc."), T("HalluAudio、Audio-Hallucination (POPE)、AVHBench（零裸缩写）", "HalluAudio, Audio-Hallucination (POPE), AVHBench (explicit names)")),
    ]
    for idx, (rt, rd) in enumerate(t6_rows):
        ry_i = a1_iy + 2.0 + idx * 46.0
        canvas.rect(a1_ix, ry_i, a1_iw, 40.0, fill=role_style("accent_red")["tint"], stroke=role_style("accent_red")["border_soft"], stroke_width=0.85, rx=4.0)
        canvas.text(a1_ix + 7.0, ry_i + 12.0, pick_text(rt, lang), size=9.5, fill=ACCENT_RED, weight=700)
        canvas.text(a1_ix + 7.0, ry_i + 28.0, pick_text(rd, lang), size=9.5, fill=PALETTE["ink_2"])

    # A2: Track 7 TTS / Cloning / Codec / Enhancement (7 Featured)
    a2_y = ly + 2.0 + a1_h + 10.0
    a2_h = 140.0
    a2_ix, a2_iy, a2_iw, _ = _draw_panel_card(
        canvas,
        lx,
        a2_y,
        lw,
        a2_h,
        pick_text(T("Track 7：TTS / 克隆 / 编解码与增强（7 精选）", "Track 7: TTS / Cloning / Codec & Enhance (7)"), lang),
        role="decode",
        badge="7 Benchmarks",
        lang=lang,
        header_h=25.0,
    )
    t7_rows = [
        (T("TTS 与零样本克隆", "TTS & Voice Cloning"), T("SEED-TTS-Eval、TTSDS / TTSDS2、CV3-Eval、TTS-Arena-V2（SIM-o/r）", "SEED-TTS-Eval, TTSDS/2, CV3-Eval, TTS-Arena-V2 (SIM-o/r + CMOS)")),
        (T("增强、编解码与多指标", "Enhancement & Codec"), T("URGENT 2024-2026 Challenge、Codec-SUPERB、VERSA 统一评测集", "URGENT 2024-2026 Challenge, Codec-SUPERB, VERSA unified toolkit")),
    ]
    for idx, (rt, rd) in enumerate(t7_rows):
        ry_i = a2_iy + 3.0 + idx * 48.0
        canvas.rect(a2_ix, ry_i, a2_iw, 42.0, fill=role_style("decode")["tint"], stroke=role_style("decode")["border_soft"], stroke_width=0.85, rx=4.0)
        canvas.text(a2_ix + 7.0, ry_i + 13.0, pick_text(rt, lang), size=9.5, fill=role_style("decode")["text"], weight=700)
        canvas.text(a2_ix + 7.0, ry_i + 29.0, pick_text(rd, lang), size=9.5, fill=PALETTE["ink_2"])

    # A3: 269 Active SSOT & 60 Cases (16 Angles) Closure Scorecard
    a3_y = a2_y + a2_h + 10.0
    a3_h = 222.0
    a3_ix, a3_iy, a3_iw, _ = _draw_panel_card(
        canvas,
        lx,
        a3_y,
        lw,
        a3_h,
        pick_text(T("全库 269 唯一有效项 + 60 道 16 角度真题闭环统计卡", "269 Active SSOT & 60 Cases (16 Angles) Closure Card"), lang),
        role="output",
        badge="SSOT v3.0",
        lang=lang,
        header_h=25.0,
    )
    kpi_cards = [
        ("encode", "144", T("全库语料（100% 有效）", "Active Corpora"), T("60 书内精讲 + 84 扩展", "60 featured + 84 ext.")),
        ("backbone", "125", T("有效基准（不含墓碑）", "Active Benchmarks"), T("65 书内精讲 + 60 扩展", "65 featured + 60 ext.")),
        ("output", "269", T("全库唯一有效总项", "Total Active Entries"), T("144 + 125（270 槽位）", "144 + 125 (270 slots)")),
        ("decode", "60", T("16 角度诊断真题库", "16-Angle Exam Cases"), T("Ch32:20 + 33:24 + 34:16", "Ch32:20+33:24+34:16")),
    ]
    kg_x, kg_y = 10.0, 8.0
    kw = (a3_iw - kg_x) / 2.0
    kh = 60.0
    for idx, (krl, knum, ktitle, ksub) in enumerate(kpi_cards):
        col = idx % 2
        row = idx // 2
        kx = a3_ix + col * (kw + kg_x)
        ky = a3_iy + 2.0 + row * (kh + kg_y)
        st_k = role_style(krl)
        canvas.rect(kx, ky, kw, kh, fill=st_k["tint"], stroke=st_k["stroke"], stroke_width=1.1, rx=5.0)
        canvas.text(kx + 8.0, ky + 30.0, knum, size=17.0, fill=st_k["text"], weight=700, anchor="start", mono=True)
        canvas.text(kx + 50.0, ky + 19.0, pick_text(ktitle, lang), size=9.5, fill=PALETTE["ink"], weight=700)
        canvas.text(kx + 50.0, ky + 39.0, pick_text(ksub, lang), size=9.5, fill=PALETTE["ink_2"])

    # Tombstone B46 notice strip inside A3
    b46_y = a3_iy + 2.0 + 2 * kh + kg_y + 10.0
    canvas.rect(a3_ix, b46_y, a3_iw, 42.0, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.0, dash="4,2", rx=4.5)
    b46_lines = wrap_text_lang(
        T(
            "B46 永久墓碑（Real-Time Audio Tool Bench，ICLR 2027 撤回投稿）：已移出有效计次，保留空槽防止 B47-B126 编号漂移。",
            "B46 Permanent Tombstone (withdrawn ICLR 2027 submission): excluded from active counts; slot preserved so B47-B126 IDs never drift.",
        ),
        a3_iw - 14.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a3_ix + 7.0, b46_y + 6.0, b46_lines[:2], size=9.5, line_height=1.24, fill=ACCENT_RED)

    # RIGHT PANEL B: 5 Hard-Case Plan B2 Pending Slots + Case-07 7-Step Selection Loop
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 5 条真实难例 Plan B2 槽位（零造假）与 Case-07 7 步选型闭环", "B. 5 Real Hard Cases Plan B2 Pending Slots & Case-07 7-Step Loop"), lang),
        role="backbone",
        badge="Plan B2 + Case-07",
        lang=lang,
    )

    # B1: 5 Real Hard Cases aligned 100% with assets/eval_recipes/ch34_hardcases_diff.jsonl (Zero Fabrication!)
    b1_h = 304.0
    b1_ix, b1_iy, b1_iw, _ = _draw_panel_card(
        canvas,
        rx,
        ry + 2.0,
        rw,
        b1_h,
        pick_text(T("B1. 5 条极端难例资产与 Plan B2 待填槽位（零臆测胜负）", "B1. 5 Real Hard Cases & Plan B2 Pending Slots (No Fabricated Wins)"), lang),
        role="input",
        badge="0 Fabricated Scores",
        lang=lang,
        header_h=25.0,
    )

    # 3 clean columns: Hard Case & Audio Asset | Physical Distortion Axis | Plan B2 Slot Status
    col_ws = [154.0, 206.0, b1_iw - 360.0]
    col_xs = [b1_ix, b1_ix + col_ws[0], b1_ix + col_ws[0] + col_ws[1]]
    hdrs = [
        T("难例与随仓真声", "Hard Case & Clip"),
        T("物理失真轴与考核点", "Physical Distortion Axis"),
        T("Plan B2 槽位状态", "Plan B2 Slot Status"),
    ]
    hy = b1_iy + 1.0
    canvas.rect(b1_ix, hy, b1_iw, 22.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=3.5)
    for c_idx, h_t in enumerate(hdrs):
        canvas.text(col_xs[c_idx] + col_ws[c_idx] / 2.0, hy + 11.0, pick_text(h_t, lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle")

    # 5 rows strictly matching assets/eval_recipes/ch34_hardcases_diff.jsonl (HC-01..HC-05)
    hardcases_5 = [
        (
            T("HC-01 中英句内语码切换", "HC-01 ZH-EN Code-Switch"),
            "rb_t1_02.ogg (5.85s)",
            T("切点语种滞后、音译乱码与\nMER 飙升（关联 Q-06）", "Switch-point LID lag, homophone\ntransliteration & MER (Q-06)"),
        ),
        (
            T("HC-02 远场大厅强混响", "HC-02 Heavy Reverb Hall"),
            "rb_t1_07.ogg (RT60=1.25s)",
            T("晚期拖尾涂抹辅音起音与尾段\n复读幻觉（关联 Q-01 / Q-04）", "RT60=1.25s tail smears plosives\n& silence-tail loops (Q-01/04)"),
        ),
        (
            T("HC-03 副语言反讽低降调", "HC-03 Ironic Low Prosody"),
            "sarcasm_zh_ironic.wav",
            T("同字面低降调 139Hz 气声叹息\n与 AR-01 盲答（关联 Q-21/29）", "139Hz deadpan vs 303Hz sincere\n+ AR-01 masking (Q-21/29)"),
        ),
        (
            T("HC-04 全双工重叠抢话", "HC-04 Duplex 180ms Barge"),
            "rb_t6_03...180ms_zh.ogg",
            T("1.65s 插话 / 180ms 双讲重叠\n让流与声道归属（Q-13 / Q-45）", "1.65s onset / 180ms overlap\nyield & Ch0/Ch1 track (Q-13/45)"),
        ),
        (
            T("HC-05 声调/擦音/自纠正", "HC-05 Tone/Sibilant/Fix"),
            "hero_zh_cafe...wav (3.2s)",
            T("四声调 + 4-8kHz 擦音保真与\n句中改口纠正（Q-09 / Q-17）", "Tones + 4-8kHz sibilants &\nmid-sentence fix (Q-09/17)"),
        ),
    ]
    dr_h = 40.0
    dr_gap = 3.5
    st_slot = role_style("input")
    slot_l1 = "analytical_reference_slot"
    slot_l2 = pick_text(T("[待 A800 sm_80 实跑回填]", "Pending A800 sm_80 Run"), lang)
    for r_idx, (hc_title, hc_clip, hc_axis) in enumerate(hardcases_5):
        ry_i = hy + 25.0 + r_idx * (dr_h + dr_gap)
        canvas.rect(b1_ix, ry_i, b1_iw, dr_h, fill=PALETTE["surface"], stroke=PALETTE["line"], stroke_width=0.75, rx=3.5)
        # Col 1: HC title + clip file
        canvas.text(col_xs[0] + 6.0, ry_i + 12.5, pick_text(hc_title, lang), size=9.5, fill=PALETTE["ink"], weight=700)
        canvas.text(col_xs[0] + 6.0, ry_i + 28.5, hc_clip, size=9.5, fill=PALETTE["ink_2"])
        # Col 2: Physical distortion axis (2 crisp lines)
        ax_lines = pick_text(hc_axis, lang).split("\n")
        canvas.multiline_text(col_xs[1] + 5.0, ry_i + 6.5, ax_lines[:2], size=9.5, line_height=1.24, fill=PALETTE["ink_2"])
        # Col 3: Uniform neutral Plan B2 pending slot pill (NO fabricated win/loss badges!)
        px = col_xs[2] + 4.0
        pw_p = col_ws[2] - 8.0
        canvas.rect(px, ry_i + 4.0, pw_p, dr_h - 8.0, fill=st_slot["tint"], stroke=st_slot["stroke"], stroke_width=0.9, dash="3,2", rx=4.0)
        canvas.text(px + pw_p / 2.0, ry_i + 13.5, slot_l1, size=9.5, fill=st_slot["text"], weight=600, anchor="middle")
        canvas.text(px + pw_p / 2.0, ry_i + 28.0, slot_l2, size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    # Plan B2 zero-fabrication honesty note at bottom of B1
    p_note_y = hy + 25.0 + 5 * (dr_h + dr_gap) + 2.0
    canvas.text(
        b1_ix + 4.0,
        p_note_y + 10.0,
        pick_text(
            T("Plan B2 零造假铁律：5 条难例 measured_outputs 均为空槽，仅在 A800 sm_80 确定性实跑后回填。", "Plan B2 Honesty Rule: All 5 measured_outputs stay empty until deterministic A800 sm_80 replay."),
            lang,
        ),
        size=9.5,
        fill=st_slot["text"],
        weight=700,
    )

    # B2: Case-07 7-Step Engineering Selection Loop (2 rows: 1->2->3->4 then 5->6->7)
    b2_y = ry + 2.0 + b1_h + 12.0
    b2_h = 246.0
    b2_ix, b2_iy, b2_iw, _ = _draw_panel_card(
        canvas,
        rx,
        b2_y,
        rw,
        b2_h,
        pick_text(T("B2. Case-07 7 步工程选型闭环（从需求预算到 CI 持续回归）", "B2. Case-07 7-Step Engineering Selection Loop (Budget to CI Gate)"), lang),
        role="output",
        badge="7-Step Loop",
        lang=lang,
        header_h=25.0,
    )

    # Row 1: Steps 1 -> 2 -> 3 -> 4
    steps_r1 = [
        ("input", "Step 1", T("锁场景与延迟", "Scene & Latency"), T("首包/端到端预算", "TTFB / E2E cap")),
        ("accent_red", "Step 2", T("许可与法规筛", "License & 7 Regs"), T("四层许可+7 法规", "4-layer + 7 regs")),
        ("encode", "Step 3", T("抽 269 基准+私集", "269 + Gold Set"), T("对口赛道+去污染", "Track + dedup")),
        ("backbone", "Step 4", T("跑四红线八要素", "4 Redlines + 8E"), T("同条件基准复现", "Fair baseline")),
    ]
    s_gap = 14.0
    sw4 = (b2_iw - 3 * s_gap) / 4.0
    sh_r = 78.0
    r1_y = b2_iy + 5.0
    for idx, (srl, snum, stitle, ssub) in enumerate(steps_r1):
        sx = b2_ix + idx * (sw4 + s_gap)
        st = role_style(srl)
        canvas.rect(sx, r1_y, sw4, sh_r, fill=st["tint"], stroke=st["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(sx + sw4 / 2.0, r1_y + 15.0, snum, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        canvas.text(sx + sw4 / 2.0, r1_y + 37.0, pick_text(stitle, lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle")
        canvas.text(sx + sw4 / 2.0, r1_y + 59.0, pick_text(ssub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 3:
            canvas.line(sx + sw4 + 1.5, r1_y + sh_r / 2.0, sx + sw4 + s_gap - 2.0, r1_y + sh_r / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")

    # Turn-down Z-connector from Step 4 to Step 5
    r2_y = r1_y + sh_r + 22.0
    sw3 = (b2_iw - 2 * s_gap) / 3.0
    x4_mid = b2_ix + 3 * (sw4 + s_gap) + sw4 / 2.0
    x5_mid = b2_ix + sw3 / 2.0
    mid_z_y = r1_y + sh_r + 11.0
    canvas.line(x4_mid, r1_y + sh_r + 1.0, x4_mid, mid_z_y, stroke=ACCENT_GREEN, stroke_width=1.4)
    canvas.line(x4_mid, mid_z_y, x5_mid, mid_z_y, stroke=ACCENT_GREEN, stroke_width=1.4)
    canvas.line(x5_mid, mid_z_y, x5_mid, r2_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.4, arrow_end="arch-control")

    steps_r2 = [
        ("decode", "Step 5", T("5 条难例实跑回填", "5 Hard-Case Replay"), T("Plan B2 A800 复现", "Plan B2 A800 run")),
        ("encode", "Step 6", T("算力与显存核算", "RTF & VRAM Cost"), T("A800/4090 帧移 RTF", "SKU hop-RTF cost")),
        ("output", "Step 7", T("盲听灰测 + CI 闸门", "Blind AB + CI Gate"), T("版本上线防回归", "Release CI guard")),
    ]
    for idx, (srl, snum, stitle, ssub) in enumerate(steps_r2):
        sx = b2_ix + idx * (sw3 + s_gap)
        st = role_style(srl)
        canvas.rect(sx, r2_y, sw3, sh_r, fill=st["tint"], stroke=st["stroke"], stroke_width=1.2, rx=5.5)
        canvas.text(sx + sw3 / 2.0, r2_y + 15.0, snum, size=9.5, fill=st["text"], weight=700, anchor="middle", mono=True)
        canvas.text(sx + sw3 / 2.0, r2_y + 37.0, pick_text(stitle, lang), size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle")
        canvas.text(sx + sw3 / 2.0, r2_y + 59.0, pick_text(ssub, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 2:
            canvas.line(sx + sw3 + 1.5, r2_y + sh_r / 2.0, sx + sw3 + s_gap - 2.0, r2_y + sh_r / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")

    # Closed-loop feedback caption strip below row 2
    fb_y = r2_y + sh_r + 9.0
    canvas.text(
        b2_ix + b2_iw / 2.0,
        fb_y + 7.0,
        pick_text(
            T("闭环回流：线上新增失败样本持续沉淀入黄金集与 5 条难例表，驱动下一轮模型迭代。", "Closed Loop: Production failures feed back into the golden set & 5 hard cases for the next cycle."),
            lang,
        ),
        size=9.5,
        fill=ACCENT_GREEN,
        weight=600,
        anchor="middle",
    )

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
# Exported Native Bilingual Registry (6 Vol.5 v3 SVG pairs)
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v5_01_corpora_dialects_9annos.svg", build_v3_v5_01_corpora_dialects_9annos),
    ("svg_v3_v5_02_understanding_12annos_21map.svg", build_v3_v5_02_understanding_12annos_21map),
    ("svg_v3_v5_03_4redlines_8elements_mvp.svg", build_v3_v5_03_4redlines_8elements_mvp),
    ("svg_v3_v5_04_tracks12_21bench_20cases.svg", build_v3_v5_04_tracks12_21bench_20cases),
    ("svg_v3_v5_05_tracks35_24bench_24cases.svg", build_v3_v5_05_tracks35_24bench_24cases),
    ("svg_v3_v5_06_tracks67_5hardcases_269ssot.svg", build_v3_v5_06_tracks67_5hardcases_269ssot),
]
