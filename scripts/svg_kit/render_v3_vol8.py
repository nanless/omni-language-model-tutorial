"""Native bilingual publication SVG renderers for Vol.8 v3 (2 pairs: HB-03 & HB-00).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v8_01_a800_recipes_5workshops.svg  (HB-03: 8 single-GPU 1x A800-80GB recipes r01..r08 + eval_bench.py + live_mic_100loc.py & 5-workshop 28-smoke pipeline)
  02  svg_v3_v8_02_source_code_map_278repos.svg (HB-00: 278 pinned repos 5-tier 4-layer license + 20 HF Config specimens + HB-00..07 <-> Vol.0-Vol.7 bidirectional map)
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

V8_WIDTH: float = 1140.0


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


# ---------------------------------------------------------------------------
# 01: Single-GPU 1x A800-80GB Recipes (r01-r08) & 5-Workshop 28-Smoke Pipeline
# ---------------------------------------------------------------------------

def build_v3_v8_01_a800_recipes_5workshops(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "单卡 1×A800-80GB 工程食谱（r01–r08）与五营 28 冒烟实测流水线全景（HB-03）",
            "Single-GPU 1x A800-80GB Recipes (r01-r08) & 5-Workshop 28-Smoke Pipeline (HB-03)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏汇总 8 套 sm_80 单卡食谱与量化门禁，中栏拆解 60 题评测 CLI、百行实麦与双域隔离，右栏串联 5 营 28 项零 GPU 冒烟回归",
            "Guide: 8 sm_80 single-GPU recipes & dtype guards (left), 60-Q eval CLI, <120-LOC mic & isolation (mid), 5-workshop 28-smoke offline pipeline (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程边界底线：A800 (sm_80) 锁定 BF16 / W4A16-W8A16 Marlin（禁原生 FP8 与 cu130），codes/recipes/ 与 workshops/ 零 GPU 28 冒烟严格隔离。",
            "Rule: A800 (sm_80) enforces BF16 / W4A16-W8A16 Marlin (no native FP8 or cu130); codes/recipes/ stays strictly isolated from zero-GPU 28-smoke workshops/.",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V8_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V8_WIDTH - 2 * pad_x
    w_a = 388.0
    w_b = 324.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 596.0

    st_in = role_style("input")
    st_enc = role_style("encode")
    st_bb = role_style("backbone")
    st_dec = role_style("decode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # ── PANEL A (Left): 8 Single-GPU A800 Recipes (r01..r08) ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. 8 套单卡 A800 食谱 (codes/recipes/)", "A. 8 A800 Recipes (codes/recipes/)"), lang),
        role="encode",
        badge="1x A800-80GB",
        lang=lang,
    )

    # Hardware architecture dispatch guard banner
    hw_h = 54.0
    canvas.rect(ax, ay, aw, hw_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.1, rx=5.0)
    canvas.text(
        ax + 8.0,
        ay + 14.0,
        pick_text(
            T("sm_80 硬件分流门禁（CUDA 12.4 · 禁原生 FP8 / cu130）", "sm_80 Fail-Closed Guard (CUDA 12.4 | No FP8 / cu130)"),
            lang,
        ),
        size=9.5,
        fill=ACCENT_RED,
        weight=700,
    )
    hw_lines = wrap_text_lang(
        T(
            "A800 走 BF16/TF32/Marlin；sm_89 走 FP8；sm_120 走 NVFP4；全脚本支持 CPU --mode dry-run。",
            "A800 uses BF16/TF32/Marlin; sm_89 uses FP8; sm_120 uses NVFP4; every recipe supports pure-CPU --mode dry-run.",
        ),
        aw - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(ax + 8.0, ay + 27.0, hw_lines[:2], size=9.5, line_height=1.24, fill=PALETTE["ink_2"])

    # 8 recipe rows (r01..r08)
    recipes: list[tuple[str, str, T, T, str]] = [
        ("r01", "encode", T("Whisper-v3-Turbo LoRA SFT", "Whisper-v3-Turbo LoRA SFT"), T("Ch07/24 · 单卡 BF16 领域微调", "Ch07/24 | 1-GPU BF16 LoRA"), "BF16"),
        ("r02", "encode", T("Qwen2.5/3-Omni Thinker SFT", "Qwen2.5/3-Omni Thinker SFT"), T("Ch13/23/24 · cu_seqlens + -100", "Ch13/23/24 | cu_seqlens -100"), "BF16"),
        ("r03", "backbone", T("Thinker RLVR / DAPO / GSPO", "Thinker RLVR / DAPO / GSPO"), T("Ch25/26 · 4e-4 + MGRD 遮音门控", "Ch25/26 | 4e-4 + MGRD Gate"), "BF16/DDP"),
        ("r04", "decode", T("Parakeet-TDT 流式 ONNX 导出", "Parakeet-TDT Streaming ONNX"), T("Ch06/22 · Cache-Aware 块延迟校准", "Ch06/22 | Cache-Aware Latency"), "FP32"),
        ("r05", "decode", T("DiariZen s80 + ReDimNet2", "DiariZen s80 + ReDimNet2"), T("Ch09/22/37 · 声纹注册与 RTTM 导出", "Ch09/22/37 | Enroll & RTTM"), "TF32"),
        ("r06", "backbone", T("vLLM-Omni / SGLang E→P→D", "vLLM-Omni / SGLang E->P->D"), T("Ch19/21/22 · Chunked Prefill 8B", "Ch19/21/22 | Chunked 8B GQA"), "W4A16"),
        ("r07", "output", T("AudioSAE Top-K + SARSteer", "AudioSAE Top-K + SARSteer"), T("Ch16/27 · SVD 正交安全防御挂钩", "Ch16/27 | SVD Safety Guard"), "BF16"),
        ("r08", "output", T("Codec / 声码器异构量化", "Codec / Vocoder Hetero Quant"), T("Ch17/22 · 离群通道 + FP32 尾保护", "Ch17/22 | Outlier + FP32 Tail"), "W4/FP32"),
    ]
    row_top = ay + hw_h + 10.0
    row_h = 52.0
    row_gap = 7.5
    pill_w = 38.0
    tag_w = 64.0
    for idx, (rid, rrole, rtitle, rsub, rdtype) in enumerate(recipes):
        ry_i = row_top + idx * (row_h + row_gap)
        st_r = role_style(rrole)
        canvas.rect(ax, ry_i, aw, row_h, fill=st_r["tint"], stroke=st_r["border_soft"], stroke_width=1.0, rx=5.0)
        # Left ID pill
        canvas.rect(ax + 6.0, ry_i + 12.0, pill_w, 28.0, fill=st_r["fill"], stroke=st_r["stroke"], stroke_width=1.0, rx=4.0)
        canvas.text(ax + 6.0 + pill_w / 2.0, ry_i + 26.0, rid, size=9.8, fill=st_r["text"], weight=700, anchor="middle", mono=True)
        # Right dtype tag
        tx_tag = ax + aw - tag_w - 6.0
        canvas.rect(tx_tag, ry_i + 15.0, tag_w, 22.0, fill=PALETTE["surface"], stroke=st_r["stroke"], stroke_width=0.9, rx=10.0)
        canvas.text(tx_tag + tag_w / 2.0, ry_i + 26.0, rdtype, size=9.5, fill=st_r["text"], weight=700, anchor="middle", mono=True)
        # Center title & subtitle
        mid_x = ax + 6.0 + pill_w + 8.0
        canvas.text(mid_x, ry_i + 17.0, pick_text(rtitle, lang), size=9.8, fill=PALETTE["ink"], weight=700)
        canvas.text(mid_x, ry_i + 36.0, pick_text(rsub, lang), size=9.5, fill=PALETTE["ink_2"])

    # ── PANEL B (Center): eval_bench.py + live_mic_100loc.py + Dual Isolation ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. 评测 CLI、实麦与隔离契约", "B. Eval CLI, Live Mic & Isolation"), lang),
        role="backbone",
        badge="CLI + Dry-Run",
        lang=lang,
    )

    # B1: eval_bench.py
    b1_h = 176.0
    b1x, b1y, b1w, _ = _draw_panel_card(
        canvas,
        bx,
        by,
        bw,
        b1_h,
        pick_text(T("B1. eval_bench.py（60 题评测入口）", "B1. eval_bench.py (60-Q Eval CLI)"), lang),
        role="encode",
        badge="16 Angles",
        lang=lang,
        header_h=24.0,
    )
    b1_intro = wrap_text_lang(
        T(
            "单源读取 benchmarks_cli.json（60 题 / 16 角度），在统一脚本中校验四条音频评测红线与八要素口径：",
            "Reads benchmarks_cli.json (60 tasks / 16 angles) and enforces 4 red lines & 8-item reporting:",
        ),
        b1w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b1x, b1y + 2.0, b1_intro[:2], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])
    # 2x2 redline grid
    rl_items = [
        ("input", T("禁跨面板比 MOS", "No Cross-Panel MOS")),
        ("encode", T("代理分 != 盲听", "Proxy != Blind Test")),
        ("backbone", T("帧移归一化 RTF", "Hop-Norm RTF")),
        ("decode", T("副语言/擦音探针", "Artifact Probes")),
    ]
    rl_w = (b1w - 8.0) / 2.0
    rl_h = 26.0
    for idx, (r_rl, r_tx) in enumerate(rl_items):
        col_i = idx % 2
        row_i = idx // 2
        rx_i = b1x + col_i * (rl_w + 8.0)
        ry_i = b1y + 40.0 + row_i * (rl_h + 6.0)
        st_rl = role_style(r_rl)
        canvas.rect(rx_i, ry_i, rl_w, rl_h, fill=st_rl["fill"], stroke=st_rl["stroke"], stroke_width=0.95, rx=4.0)
        canvas.text(rx_i + rl_w / 2.0, ry_i + rl_h / 2.0, pick_text(r_tx, lang), size=9.5, fill=st_rl["text"], weight=700, anchor="middle")
    canvas.rect(b1x, b1y + 106.0, b1w, 26.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.85, rx=4.0)
    canvas.text(
        b1x + b1w / 2.0,
        b1y + 119.0,
        pick_text(T("输出固定 JSON 成绩单 + 独立真值校验", "Emits fixed JSON scorecard + oracle checks"), lang),
        size=9.5,
        fill=PALETTE["ink"],
        weight=600,
        anchor="middle",
    )

    # B2: live_mic_100loc.py
    b2_y = by + b1_h + 10.0
    b2_h = 152.0
    b2x, b2y, b2w, _ = _draw_panel_card(
        canvas,
        bx,
        b2_y,
        bw,
        b2_h,
        pick_text(T("B2. live_mic_100loc.py（实机流式）", "B2. live_mic_100loc.py (<120 LOC)"), lang),
        role="decode",
        badge="16 kHz / 20 ms",
        lang=lang,
        header_h=24.0,
    )
    # 3-stage compact pipeline boxes with arrows
    mic_stages = [
        ("input", T("16 kHz 采集", "16 kHz Capture"), T("20 ms 分块", "20 ms Chunk")),
        ("decode", T("环形缓冲 + VAD", "RingBuf + VAD"), T("能量/滞回门", "Hysteresis")),
        ("output", T("端点切片输出", "Utterance Out"), T("WAV 离线回环", "WAV Loopback")),
    ]
    ms_gap = 12.0
    ms_w = (b2w - 2 * ms_gap) / 3.0
    ms_y = b2y + 4.0
    ms_h = 52.0
    for idx, (mrl, mt1, mt2) in enumerate(mic_stages):
        mx_i = b2x + idx * (ms_w + ms_gap)
        st_m = role_style(mrl)
        canvas.rect(mx_i, ms_y, ms_w, ms_h, fill=st_m["fill"], stroke=st_m["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(mx_i + ms_w / 2.0, ms_y + 17.0, pick_text(mt1, lang), size=9.5, fill=st_m["text"], weight=700, anchor="middle")
        canvas.text(mx_i + ms_w / 2.0, ms_y + 37.0, pick_text(mt2, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 2:
            canvas.line(mx_i + ms_w + 1.0, ms_y + ms_h / 2.0, mx_i + ms_w + ms_gap - 2.0, ms_y + ms_h / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.3, arrow_end="arch-data")

    mic_note = wrap_text_lang(
        T(
            "全脚本仅 110 行，无声卡环境自动切至随仓真实 WAV 分块回环，零硬件阻塞完成流式端点与延迟自检。",
            "110 LOC total; headless hosts fall back to bundled real WAV chunk loopback for deterministic latency tests.",
        ),
        b2w,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(b2x, ms_y + ms_h + 10.0, mic_note[:3], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    # B3: Strict Isolation Contract between codes/recipes/ and workshops/
    b3_y = b2_y + b2_h + 10.0
    b3_h = main_h - (b3_y - y) - 10.0
    b3x, b3y, b3w, _ = _draw_panel_card(
        canvas,
        bx,
        b3_y,
        bw,
        b3_h,
        pick_text(T("B3. 双域隔离与依赖边界契约", "B3. Strict Two-Domain Isolation"), lang),
        role="backbone",
        badge="Zero Leakage",
        lang=lang,
        header_h=24.0,
    )
    iso_cards = [
        (
            "encode",
            T("GPU / 实机域 · codes/recipes/", "GPU / Device Domain: codes/recipes/"),
            T(
                "可选 PyTorch (cu124) / vLLM / ONNX / 麦克风；绝不写入根 pyproject.toml，强制提供 CPU dry-run。",
                "Optional PyTorch (cu124) / vLLM / ONNX / mic; kept out of root pyproject.toml with CPU dry-run.",
            ),
        ),
        (
            "output",
            T("零 GPU 离线域 · workshops/01..05/", "Zero-GPU Offline Domain: workshops/01..05/"),
            T(
                "仅依赖 Python 标准库 + NumPy（.venv）；直接读取 Audio Pack v2 真实 WAV，5 营 28 冒烟 < 5 s 全通。",
                "Python stdlib + NumPy (.venv) only; reads Audio Pack v2 real WAVs; 28 smoke tests pass in < 5 s.",
            ),
        ),
    ]
    for idx, (irl, it, idesc) in enumerate(iso_cards):
        iy_i = b3y + 2.0 + idx * 80.0
        st_i = role_style(irl)
        canvas.rect(b3x, iy_i, b3w, 72.0, fill=st_i["tint"], stroke=st_i["stroke"], stroke_width=1.05, rx=5.0)
        canvas.text(b3x + 8.0, iy_i + 15.0, pick_text(it, lang), size=9.6, fill=st_i["text"], weight=700)
        ilines = wrap_text_lang(idesc, b3w - 16.0, lang, font_size=9.5)
        canvas.multiline_text(b3x + 8.0, iy_i + 29.0, ilines[:3], size=9.5, line_height=1.24, fill=PALETTE["ink_2"])

    # ── PANEL C (Right): 5-Workshop 28-Smoke Offline Verification Pipeline ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. 5 营 28 项零 GPU 冒烟流水线", "C. 5-Workshop 28-Smoke Pipeline"), lang),
        role="output",
        badge="28 Smoke Pass",
        lang=lang,
    )

    # Top shared real-WAV bus bar
    bus_h = 38.0
    canvas.rect(cx, cy, cw, bus_h, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.05, rx=5.0)
    canvas.text(
        cx + cw / 2.0,
        cy + 13.0,
        pick_text(T("共享真实 WAV 总线 · workshops/conftest.py", "Shared Real-WAV Bus: workshops/conftest.py"), lang),
        size=9.6,
        fill=st_in["text"],
        weight=700,
        anchor="middle",
    )
    canvas.text(
        cx + cw / 2.0,
        cy + 28.0,
        pick_text(T("优先加载 Audio Pack v2 → 回退 18 段真实人声母源", "Audio Pack v2 primary -> 18 real voice masters fallback"), lang),
        size=9.5,
        fill=PALETTE["ink_2"],
        anchor="middle",
    )

    # 5 Workshop cards stacked with clean downward flow arrows
    workshops: list[tuple[str, str, str, T, T]] = [
        (
            "WS-01",
            "6 tests",
            "encode",
            T("营 1 · 全双工 Voice Agent + 异步 MCP", "WS-01: Full-Duplex Agent & Async MCP"),
            T("词级时间戳回滚 · 事件去重 · 双处理器 · 单时钟 ERLE 取证", "Word rollback | event dedup | 2-proc duplex | ERLE forensics"),
        ),
        (
            "WS-02",
            "5 tests",
            "decode",
            T("营 2 · 编解码听诊、双语 MER 与四红线 CI", "WS-02: Codec Probes, MER & 4-Redline CI"),
            T("锁定归一化 · 四声 f0/擦音探针 · AR-01 盲听 · cpWER/DER", "Pinned norm | f0/sibilant probes | AR-01 blind | cpWER/DER"),
        ),
        (
            "WS-03",
            "5 tests",
            "backbone",
            T("营 3 · 双语清洗、防遗忘 SFT 与 Talker 回拼", "WS-03: Curation, Anti-Forget SFT & Stitch"),
            T("四类清洗拦截 · 0% vs 50% 回放 · v0/ckpt 解析与分片回拼", "4-fault filter | 0% vs 50% replay | ckpt resolve & stitch"),
        ),
        (
            "WS-04",
            "6 tests",
            "output",
            T("营 4 · 流式压测、端侧回退、水印与急停", "WS-04: Streaming RTF, Watermark & E-Stop"),
            T("帧移 RTF/FP8 账本 · 4 级 RVQ 洗白 · McAdams · 15 cm 刹车", "Hop RTF/KV | 4-stage RVQ wash | McAdams | 15 cm e-stop"),
        ),
        (
            "WS-05",
            "6 tests",
            "accent_red",
            T("营 5 · Thinker RLVR 与音频安全红队", "WS-05: Thinker RLVR & Safety Red-Team"),
            T("cu_seqlens/-100 · 6 优化器/K3 · MGRD/DuplexPO · SARSteer", "cu_seqlens/-100 | 6 opt/K3 | MGRD/DuplexPO | SARSteer"),
        ),
    ]
    ws_top = cy + bus_h + 12.0
    ws_h = 74.0
    ws_gap = 12.0
    # Down arrow from bus to WS-01
    canvas.line(cx + cw / 2.0, cy + bus_h, cx + cw / 2.0, ws_top - 2.0, stroke=st_in["stroke"], stroke_width=1.4, arrow_end="arch-data")

    for idx, (wid, wcnt, wrole, wtitle, wsub) in enumerate(workshops):
        wy_i = ws_top + idx * (ws_h + ws_gap)
        st_w = role_style(wrole)
        canvas.rect(cx, wy_i, cw, ws_h, fill=st_w["tint"], stroke=st_w["stroke"], stroke_width=1.15, rx=5.5)
        # Top row: title on left, count badge on right
        canvas.text(cx + 8.0, wy_i + 15.0, pick_text(wtitle, lang), size=9.6, fill=st_w["text"], weight=700)
        draw_arch_badge(
            canvas,
            cx + cw - 7.0,
            wy_i + 15.0,
            wcnt,
            role=wrole,
            lang=lang,
            font_size=9.5,
            anchor="end",
        )
        # Wrapped detail line
        wlines = wrap_text_lang(wsub, cw - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, wy_i + 30.0, wlines[:2], size=9.5, line_height=1.26, fill=PALETTE["ink_2"])
        # Connector arrow to next workshop
        if idx < 4:
            canvas.line(cx + cw / 2.0, wy_i + ws_h, cx + cw / 2.0, wy_i + ws_h + ws_gap - 2.0, stroke=st_w["stroke"], stroke_width=1.3, arrow_end="arch-control")

    # Bottom aggregate CI bar
    agg_y = ws_top + 5 * ws_h + 4 * ws_gap + 12.0
    canvas.rect(cx, agg_y, cw, 54.0, fill=st_out["fill"], stroke=ACCENT_GREEN, stroke_width=1.25, rx=5.5)
    canvas.text(
        cx + cw / 2.0,
        agg_y + 18.0,
        pick_text(T("一键回归：omni_lab.py workshop smoke", "One-Command Gate: omni_lab.py workshop smoke"), lang),
        size=9.8,
        fill=st_out["text"],
        weight=700,
        anchor="middle",
        mono=(lang == "en"),
    )
    canvas.text(
        cx + cw / 2.0,
        agg_y + 38.0,
        pick_text(
            T("6 + 5 + 5 + 6 + 6 = 28 项冒烟全绿（离线纯 CPU < 5 s）", "6 + 5 + 5 + 6 + 6 = 28 Smoke Tests Green (Offline CPU < 5 s)"),
            lang,
        ),
        size=9.5,
        fill=PALETTE["ink"],
        weight=700,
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
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 02: 278 Pinned Repos 4-Layer License, 20 HF Configs & Vol.0-Vol.7 Map (HB-00)
# ---------------------------------------------------------------------------

def build_v3_v8_02_source_code_map_278repos(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "278 锁定仓四层许可架构、20 组实存 HF 标本与 Vol.0–Vol.8 双向索引图（HB-00）",
            "278 Pinned Repos 4-Layer License, 20 HF Config Specimens & Vol.0-Vol.8 Map (HB-00)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左栏解剖 278 仓五级四层许可与 9 大品类分布，中栏索引 20 组（25 文件）实存 HF Config 标本与 2 项门控排除，右栏给出 Vol.0–7 与 HB-00–07 双向导航",
            "Guide: 278 repos 4-layer license & 9 categories (left), 20 pinned HF config specimens & 2 gated exclusions (mid), Vol.0-7 <-> HB-00-07 index map (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "单源治理底线：278 仓按代码/权重/数据/依赖四层执行 Fail-Closed（210 默认启用 / 68 隔离）；20 组实存配置均经 SHA-256 校验，HTTP 401 门控仓严禁入仓。",
            "Rule: All 278 repos pass 4-layer Fail-Closed auditing (210 default-on / 68 isolated); 20 HF configs carry SHA-256 locks and HTTP 401 gated repos stay excluded.",
        ),
        lang,
    )

    pad_x = 18.0
    gap = 12.0
    canvas = ArchSvgCanvas(V8_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    avail_w = V8_WIDTH - 2 * pad_x
    w_a = 368.0
    w_b = 344.0
    w_c = avail_w - w_a - w_b - 2 * gap
    main_h = 608.0

    st_in = role_style("input")
    st_enc = role_style("encode")
    st_bb = role_style("backbone")
    st_dec = role_style("decode")
    st_out = role_style("output")
    st_red = role_style("accent_red")

    # ── PANEL A (Left): 278 Pinned Repos 4-Layer License Architecture ──
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        w_a,
        main_h,
        pick_text(T("A. 278 锁定仓五级四层许可架构", "A. 278 Repos 4-Layer License"), lang),
        role="encode",
        badge="SOURCES.lock",
        lang=lang,
    )

    # A1: Four-Layer Stacked Audit Funnel
    a1_h = 114.0
    a1x, a1y, a1w, _ = _draw_panel_card(
        canvas,
        ax,
        ay,
        aw,
        a1_h,
        pick_text(T("A1. 四层叠加核验门禁（L01–L29 台账）", "A1. 4-Layer Audit Gate (L01-L29)"), lang),
        role="input",
        badge="Fail-Closed",
        lang=lang,
        header_h=24.0,
    )
    layers_4 = [
        ("encode", T("1. 源码", "1. Code"), "MIT/Apache"),
        ("backbone", T("2. 权重", "2. Weights"), "Card/NC"),
        ("decode", T("3. 语料", "3. Data"), "Emilia/YODAS"),
        ("accent_red", T("4. 依赖", "4. Deps"), "InsightFace"),
    ]
    l4_gap = 6.0
    l4_w = (a1w - 3 * l4_gap) / 4.0
    for idx, (lrl, lt, lsub) in enumerate(layers_4):
        lx_i = a1x + idx * (l4_w + l4_gap)
        st_l = role_style(lrl)
        canvas.rect(lx_i, a1y + 2.0, l4_w, 46.0, fill=st_l["fill"], stroke=st_l["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(lx_i + l4_w / 2.0, a1y + 17.0, pick_text(lt, lang), size=9.5, fill=st_l["text"], weight=700, anchor="middle")
        canvas.text(lx_i + l4_w / 2.0, a1y + 35.0, lsub, size=9.5, fill=PALETTE["ink_2"], anchor="middle")
    canvas.text(
        a1x + a1w / 2.0,
        a1y + 64.0,
        pick_text(
            T("任一层触发 NC / 营收上限 / 传染条款即触发默认拉取隔离", "Any NC, revenue cap, or copyleft hit triggers fetch isolation"),
            lang,
        ),
        size=9.5,
        fill=PALETTE["ink_2"],
        weight=600,
        anchor="middle",
    )

    # A2: 278 Repos Traffic-Light Distribution Bar & Breakdown
    a2_y = ay + a1_h + 10.0
    a2_h = 224.0
    a2x, a2y, a2w, _ = _draw_panel_card(
        canvas,
        ax,
        a2_y,
        aw,
        a2_h,
        pick_text(T("A2. 278 仓许可红绿灯分布", "A2. 278-Repo Traffic-Light Split"), lang),
        role="output",
        badge="210 On / 68 Iso",
        lang=lang,
        header_h=24.0,
    )
    # Proportional stacked horizontal bar (minimum visible slice widths so tiny slices stay legible)
    bar_y = a2y + 4.0
    bar_h = 24.0
    w_green = a2w * 0.68
    w_weak = a2w * 0.06
    w_nc = a2w * 0.22
    w_red = a2w - w_green - w_weak - w_nc
    canvas.rect(a2x, bar_y, w_green, bar_h, fill="#C5E8D5", stroke=ACCENT_GREEN, stroke_width=1.05, rx=3.0)
    canvas.rect(a2x + w_green, bar_y, w_weak, bar_h, fill="#E7F0C5", stroke="#7F9928", stroke_width=1.0, rx=2.0)
    canvas.rect(a2x + w_green + w_weak, bar_y, w_nc, bar_h, fill=st_dec["fill"], stroke=st_dec["stroke"], stroke_width=1.0, rx=2.0)
    canvas.rect(a2x + w_green + w_weak + w_nc, bar_y, w_red, bar_h, fill=st_red["fill"], stroke=ACCENT_RED, stroke_width=1.0, rx=2.0)
    canvas.text(a2x + w_green / 2.0, bar_y + bar_h / 2.0, "206 (74.1%)", size=9.5, fill=st_out["text"], weight=700, anchor="middle", mono=True)
    canvas.text(a2x + w_green + w_weak + w_nc / 2.0, bar_y + bar_h / 2.0, "66 (23.7%)", size=9.5, fill=st_dec["text"], weight=700, anchor="middle", mono=True)

    # 4 tier detail rows
    tiers = [
        ("output", T("绿灯 permissive", "Green: permissive"), "206 (74.1%)", T("MIT/Apache/BSD/CC-BY · 默认放行", "MIT/Apache/BSD/CC-BY | Default on")),
        ("encode", T("浅绿 weak_copyleft", "Light: weak_copyleft"), "4 (1.4%)", T("Zonos/SLAM-LLM/SimulEval/MuCho", "Zonos/SLAM-LLM/SimulEval/MuCho")),
        ("decode", T("橙灯 nc_research", "Amber: nc_research"), "66 (23.7%)", T("NC/营收封顶/无许可 · 默认隔离", "NC/Rev cap/No license | Isolated")),
        ("accent_red", T("红灯 strong_copyleft", "Red: strong_copyleft"), "2 (0.7%)", T("unsloth Studio(AGPL)/seed-vc(GPL)", "unsloth Studio(AGPL)/seed-vc(GPL)")),
    ]
    for idx, (trl, tlbl, tcnt, tnote) in enumerate(tiers):
        ry_i = bar_y + bar_h + 10.0 + idx * 38.0
        st_t = role_style(trl)
        canvas.rect(a2x, ry_i, a2w, 33.0, fill=st_t["tint"], stroke=st_t["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(a2x + 7.0, ry_i + 11.0, pick_text(tlbl, lang), size=9.5, fill=st_t["text"], weight=700)
        canvas.text(a2x + a2w - 7.0, ry_i + 11.0, tcnt, size=9.5, fill=st_t["text"], weight=700, anchor="end", mono=True)
        canvas.text(a2x + 7.0, ry_i + 25.0, pick_text(tnote, lang), size=9.5, fill=PALETTE["ink_2"])

    # A3: 9 Canonical Categories (Cat 1..Cat 9 = 278)
    a3_y = a2_y + a2_h + 10.0
    a3_h = main_h - (a3_y - y) - 10.0
    a3x, a3y, a3w, _ = _draw_panel_card(
        canvas,
        ax,
        a3_y,
        aw,
        a3_h,
        pick_text(T("A3. 9 大核心赛道仓数分布", "A3. 9 Canonical Repo Categories"), lang),
        role="encode",
        badge="Sum = 278",
        lang=lang,
        header_h=24.0,
    )
    cats = [
        ("C1", T("编解码", "Codecs"), "32"),
        ("C2", T("全模态", "Omni/S2S"), "49"),
        ("C3", T("ASR/TTS", "ASR/TTS"), "68"),
        ("C4", T("训推 RL", "Train/RL"), "18"),
        ("C5", T("服务/端", "Serve/Edge"), "18"),
        ("C6", T("双工/VAD", "Duplex"), "23"),
        ("C7", T("评测集", "Eval/Bench"), "35"),
        ("C8", T("安全合规", "Safety"), "17"),
        ("C9", T("增强医学", "Enhance"), "18"),
    ]
    c_gap = 6.0
    c_w = (a3w - 2 * c_gap) / 3.0
    c_h = 42.0
    for idx, (cid, cname, ccnt) in enumerate(cats):
        col_i = idx % 3
        row_i = idx // 3
        cx_i = a3x + col_i * (c_w + c_gap)
        cy_i = a3y + 3.0 + row_i * (c_h + 6.0)
        canvas.rect(cx_i, cy_i, c_w, c_h, fill=PALETTE["panel"], stroke=st_enc["border_soft"], stroke_width=0.9, rx=4.0)
        canvas.text(cx_i + 6.0, cy_i + 14.0, cid, size=9.5, fill=st_enc["text"], weight=700, mono=True)
        canvas.text(cx_i + c_w - 6.0, cy_i + 14.0, ccnt, size=9.8, fill=PALETTE["ink"], weight=700, anchor="end", mono=True)
        canvas.text(cx_i + c_w / 2.0, cy_i + 31.0, pick_text(cname, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # ── PANEL B (Center): 20 Pinned HF Config Specimens ──
    bx_card = pad_x + w_a + gap
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        bx_card,
        y,
        w_b,
        main_h,
        pick_text(T("B. 20 组实存 HF Config 标本库", "B. 20 Pinned HF Config Specimens"), lang),
        role="backbone",
        badge="25 Files / 89.6 KiB",
        lang=lang,
    )

    # Manifest summary banner
    mf_h = 46.0
    canvas.rect(bx, by, bw, mf_h, fill=st_bb["tint"], stroke=st_bb["stroke"], stroke_width=1.05, rx=5.0)
    canvas.text(
        bx + 8.0,
        by + 15.0,
        "assets/configs/specimens/CONFIGS_MANIFEST.json",
        size=9.5,
        fill=st_bb["text"],
        weight=700,
        mono=True,
    )
    canvas.text(
        bx + 8.0,
        by + 33.0,
        pick_text(
            T("20 组 25 文件（89.6 KiB < 120 KiB）· SHA-256 锁 · Diff 抽屉底座", "20 groups / 25 files (89.6 KiB < 120 KiB) | SHA-256 | Diff drawer"),
            lang,
        ),
        size=9.5,
        fill=PALETTE["ink_2"],
    )

    # 4 specimen family cards
    spec_groups: list[tuple[str, T, str, T, float]] = [
        (
            "backbone",
            T("1. 全模态与双工主干（8 组）", "1. Omni & Duplex Backbones (8)"),
            "8 / 20",
            T(
                "#01 Qwen3-Omni (12.5 Hz MoE) · #02 Qwen2.5-Omni (25 Hz) · #05 MiniCPM-o 4.5 · #06 Phi-4-MM · #07 Voxtral-3B · #13 Step-Audio 2 · #14 Kimi-Audio · #17 Fun-Audio-Chat",
                "#01 Qwen3-Omni (12.5Hz MoE) | #02 Qwen2.5-Omni (25Hz) | #05 MiniCPM-o 4.5 | #06 Phi-4-MM | #07 Voxtral-3B | #13 Step-Audio 2 | #14 Kimi-Audio | #17 Fun-Audio-Chat",
            ),
            106.0,
        ),
        (
            "encode",
            T("2. 流式 ASR 与视听 AVSR（5 组）", "2. Streaming ASR & AVSR (5)"),
            "5 / 20",
            T(
                "#03 Whisper-v3-Turbo · #04 Parakeet-TDT-0.6B v3 · #09 SenseVoice-S (yaml+json) · #16 Qwen3-ASR-1.7B (+chat) · #20 Whisper-Flamingo AVSR",
                "#03 Whisper-v3-Turbo | #04 Parakeet-TDT-0.6B v3 | #09 SenseVoice-S (yaml+json) | #16 Qwen3-ASR-1.7B (+chat) | #20 Whisper-Flamingo AVSR",
            ),
            88.0,
        ),
        (
            "decode",
            T("3. 音频理解与实时流（3 组）", "3. Audio Understanding & RT (3)"),
            "3 / 20",
            T(
                "#10 Audio-Flamingo 3 · #11 Qwen2-Audio-7B（锁 transformers 4.48）· #18 Voxtral-Mini-4B-Realtime (2602)",
                "#10 Audio-Flamingo 3 | #11 Qwen2-Audio-7B (transformers 4.48) | #18 Voxtral-Mini-4B-Realtime (2602)",
            ),
            76.0,
        ),
        (
            "output",
            T("4. 神经 Codec 与流式 TTS（4 组）", "4. Neural Codecs & TTS (4)"),
            "4 / 20",
            T(
                "#08 Kyutai Mimi (12.5 Hz) · #12 VibeVoice-1.5B (7.5 Hz) · #15 MiMo-Audio-7B (+Tokenizer) · #19 Qwen3-TTS-12Hz-1.7B (+Tokenizer)",
                "#08 Kyutai Mimi (12.5Hz) | #12 VibeVoice-1.5B (7.5Hz) | #15 MiMo-Audio-7B (+Tokenizer) | #19 Qwen3-TTS-12Hz-1.7B (+Tokenizer)",
            ),
            82.0,
        ),
    ]
    cur_by = by + mf_h + 10.0
    for grl, gtitle, gbadge, gbody, gh_i in spec_groups:
        st_g = role_style(grl)
        canvas.rect(bx, cur_by, bw, gh_i, fill=st_g["tint"], stroke=st_g["stroke"], stroke_width=1.05, rx=5.5)
        canvas.text(bx + 8.0, cur_by + 15.0, pick_text(gtitle, lang), size=9.6, fill=st_g["text"], weight=700)
        draw_arch_badge(canvas, bx + bw - 7.0, cur_by + 15.0, gbadge, role=grl, lang=lang, font_size=9.5, anchor="end")
        glines = wrap_text_lang(gbody, bw - 16.0, lang, font_size=9.5)
        canvas.multiline_text(bx + 8.0, cur_by + 30.0, glines[:4], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])
        cur_by += gh_i + 9.0

    # Gated Exclusions Red Card at bottom of Panel B
    ex_h = main_h - (cur_by - y) - 10.0
    canvas.rect(bx, cur_by, bw, ex_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.2, rx=5.5)
    canvas.text(
        bx + 8.0,
        cur_by + 15.0,
        pick_text(T("门控仓库排除红线（HTTP 401 · 严禁入仓）", "Gated Repo Exclusions (HTTP 401 | Excluded)"), lang),
        size=9.6,
        fill=ACCENT_RED,
        weight=700,
    )
    ex_lines = wrap_text_lang(
        T(
            "google/gemma-3n-E4B-it（人工门控）与 nvidia/personaplex-7b-v1（自动门控）匿名拉取返回 401，仅在 HB-05 提供登录后自检命令。",
            "google/gemma-3n-E4B-it (manual gate) & nvidia/personaplex-7b-v1 (auto gate) return HTTP 401; only logged-in check commands appear in HB-05.",
        ),
        bw - 16.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(bx + 8.0, cur_by + 30.0, ex_lines[:3], size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # ── PANEL C (Right): Bidirectional Index Map (Vol.0-Vol.7 <-> HB-00-HB-07) ──
    cx_card = bx_card + w_b + gap
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        cx_card,
        y,
        w_c,
        main_h,
        pick_text(T("C. Vol.0–7 ↔ HB-00–07 双向索引", "C. Vol.0-7 <-> HB-00-07 Index Map"), lang),
        role="output",
        badge="Vol.8 Hub",
        lang=lang,
    )

    # Column sub-headers
    col_gap = 26.0
    col_w = (cw - col_gap) / 2.0
    left_x = cx
    right_x = cx + col_w + col_gap
    canvas.rect(left_x, cy, col_w, 22.0, fill=st_enc["fill"], stroke=st_enc["stroke"], stroke_width=0.95, rx=4.0)
    canvas.text(
        left_x + col_w / 2.0,
        cy + 11.0,
        pick_text(T("正文与习题分卷（Vol.0–7）", "Core Volumes (Vol.0-7)"), lang),
        size=9.5,
        fill=st_enc["text"],
        weight=700,
        anchor="middle",
    )
    canvas.rect(right_x, cy, col_w, 22.0, fill=st_out["fill"], stroke=st_out["stroke"], stroke_width=0.95, rx=4.0)
    canvas.text(
        right_x + col_w / 2.0,
        cy + 11.0,
        pick_text(T("Vol.8 实战手册（HB-00–07）", "Vol.8 Handbooks (HB-00-07)"), lang),
        size=9.5,
        fill=st_out["text"],
        weight=700,
        anchor="middle",
    )

    # 8 aligned bidirectional mapping rows (zero crossings, crystal clear)
    vol_hb_rows: list[tuple[str, T, T, T, T]] = [
        ("input", T("Vol.0 导引卷", "Vol.0 Ramp"), T("00a–00c 入门路径", "00a-00c Intro"), T("HB-00 总索引", "HB-00 Hub"), T("Tier0-3 路由/锁表", "Tier0-3 & Lock")),
        ("encode", T("Vol.1 感知/ASR", "Vol.1 Percept"), T("Ch01–09 前端/语音", "Ch01-09 SSL/ASR"), T("HB-01 + HB-02", "HB-01 + HB-02"), T("Codec/声码/ASR", "Codec/Voc/ASR")),
        ("backbone", T("Vol.2 Thinker", "Vol.2 Thinker"), T("Ch10–16 理解/推理", "Ch10-16 Omni/CoT"), T("HB-02 + HB-05", "HB-02 + HB-05"), T("旗舰源码/20 标本", "Flagship/20 Cfg")),
        ("decode", T("Vol.3 双工/服务", "Vol.3 Duplex"), T("Ch17–22 Agent/推", "Ch17-22 Agent/Srv"), T("HB-04 部署手册", "HB-04 Serving"), T("vLLM/端侧/MCP", "vLLM/Edge/MCP")),
        ("encode", T("Vol.4 训推/安全", "Vol.4 Train/Safe"), T("Ch23–28 SFT/RL", "Ch23-28 SFT/RL"), T("HB-03 训推手册", "HB-03 Recipes"), T("r01–08/ZeRO-3", "r01-08/ZeRO-3")),
        ("backbone", T("Vol.5 评测/难例", "Vol.5 Eval/Case"), T("Ch29–34 语料/基准", "Ch29-34 Eval/Case"), T("HB-06 评测许可", "HB-06 Eval/Lic"), T("60 题/L01–L29", "60-Q / L01-L29")),
        ("decode", T("Vol.6 选修前沿", "Vol.6 Electives"), T("Ch35–37 生成/空间", "Ch35-37 Gen/Spat"), T("HB-01/02/04 扩展", "HB-01/02/04 Ext"), T("扩散/FOA/急停", "Diff/FOA/E-Stop")),
        ("output", T("Vol.7 题解/附录", "Vol.7 Solutions"), T("全章题解/CAP/A–C", "Solns/CAP/App A-C"), T("HB-05 + HB-07", "HB-05 + HB-07"), T("18 玩具/5 营 28 测", "18 Toys / 5 WS")),
    ]

    map_top = cy + 30.0
    m_h = 54.0
    m_gap = 6.5
    for idx, (mrl, vt, vs, ht, hs) in enumerate(vol_hb_rows):
        my_i = map_top + idx * (m_h + m_gap)
        st_m = role_style(mrl)
        # Left Vol card
        canvas.rect(left_x, my_i, col_w, m_h, fill=st_m["tint"], stroke=st_m["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(left_x + 7.0, my_i + 17.0, pick_text(vt, lang), size=9.6, fill=st_m["text"], weight=700)
        canvas.text(left_x + 7.0, my_i + 37.0, pick_text(vs, lang), size=9.5, fill=PALETTE["ink_2"])
        # Right HB card
        canvas.rect(right_x, my_i, col_w, m_h, fill=st_m["fill"], stroke=st_m["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(right_x + 7.0, my_i + 17.0, pick_text(ht, lang), size=9.6, fill=st_m["text"], weight=700)
        canvas.text(right_x + 7.0, my_i + 37.0, pick_text(hs, lang), size=9.5, fill=PALETTE["ink_2"])
        # Clean bidirectional horizontal connector inside the 26 px channel
        mid_y = my_i + m_h / 2.0
        canvas.line(
            left_x + col_w + 3.0,
            mid_y - 4.0,
            right_x - 3.0,
            mid_y - 4.0,
            stroke=st_m["stroke"],
            stroke_width=1.25,
            arrow_end=f"arch-{mrl}" if mrl in ("encode", "backbone", "decode", "output") else "arch-data",
        )
        canvas.line(
            right_x - 3.0,
            mid_y + 4.0,
            left_x + col_w + 3.0,
            mid_y + 4.0,
            stroke=PALETTE["ink_2"],
            stroke_width=1.15,
            dash="3,2",
            arrow_end="arch-data",
        )

    # Bottom Layer-4 Ecosystem link strip
    eco_y = map_top + 8 * m_h + 7 * m_gap + 10.0
    canvas.rect(cx, eco_y, cw, 34.0, fill=PALETTE["panel"], stroke=st_out["stroke"], stroke_width=1.0, rx=4.5)
    canvas.text(
        cx + cw / 2.0,
        eco_y + 17.0,
        pick_text(
            T("外挂 Layer-4 动态看板：ecosystem/（报价 · 季选 · 退市 · 不入 PDF）", "Linked Layer-4 Live Board: ecosystem/ (TCO | Q4 | Sunsets | Non-PDF)"),
            lang,
        ),
        size=9.5,
        fill=st_out["text"],
        weight=700,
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


SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v8_01_a800_recipes_5workshops.svg", build_v3_v8_01_a800_recipes_5workshops),
    ("svg_v3_v8_02_source_code_map_278repos.svg", build_v3_v8_02_source_code_map_278repos),
]
