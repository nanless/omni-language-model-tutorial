"""Native bilingual publication SVG renderers for Vol.4 v3 (7 pairs: Ch23-Ch28).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  01  svg_v3_v4_01_data_pipeline_packing_fsdp2.svg  (Ch23: Dual-track cleaning + JIT-17 + G33 4D varlen mask/TMRoPE + FSDP2 vs Ulysses/Ring)
  02  svg_v3_v4_02_sft_molora_mask_dpo.svg          (Ch24: labels=-100 mask matrix + G34 MoLoRA + DPO/ORPO/SimPO/KTO + 1xA800 27.1-33.7 GiB)
  03  svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg   (Ch25: 6 RLVR optimizers + 3-distribution off-policy drift + G35 IS ratio stability)
  04  svg_v3_v4_04_a800_rl_vram_kl_k3.svg           (Ch25: KL k3 convexity & .detach() gradient sign trap + 1xA800 34.7-43.2 GiB online RL VRAM)
  05  svg_v3_v4_05_mgrd_duplexpo_42papers.svg       (Ch26: G36 MGRD audio-masking gate + Thinker 4 RL arenas >=92% + Talker DiffRO <=8%)
  06  svg_v3_v4_06_safety_l1_l4_guardrails.svg      (Ch27: 6 jailbreak surfaces + L1-L4 defense-in-depth + benign emergency alert allowlist)
  07  svg_v3_v4_07_forgery_watermark_7regs.svg      (Ch28: 0.4 s partial forgery + G37 min t-DCF/McAdams/watermark + 7 global regs & 5-step loop)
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
from .layouts import PALETTE, SvgCanvas, svg_polyline

V4_WIDTH: float = 1040.0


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


# ---------------------------------------------------------------------------
# 01: Dual-Track Data Cleaning + G33 Varlen Packing 4D Mask + FSDP2 / SP (Ch23)
# ---------------------------------------------------------------------------

def build_v3_v4_01_data_pipeline_packing_fsdp2(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "双轨音频清洗、G33 Varlen 4D 块对角掩码与 FSDP2 / 长序列并行",
            "Dual-Track Audio Cleaning, G33 Varlen 4D Mask & FSDP2 / Sequence Parallel",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧对比 Track-T 理解原声轨与 Track-S 净音轨及 JIT-17 体检，右侧解析 Varlen 4D 掩码与 TMRoPE 复位，底部对比 FSDP2 与序列并行",
            "Guide: Track-T raw understanding vs Track-S clean synthesis & JIT-17 (left), G33 Varlen 4D mask & TMRoPE reset (right), FSDP2 vs Ulysses/Ring (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "预训练底线：数据去污染（JIT-17）防虚高指标，Varlen Packing 必须配合 4D 块对角 Mask 与 3D TMRoPE 边界清零，30 分钟长音频须启用 Ulysses/Ring 序列并行。",
            "Rule: JIT-17 prevents eval leakage; Varlen Packing requires 4D block-diagonal masks plus 3D TMRoPE boundary resets; 30-min audio relies on Ulysses/Ring SP.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 458.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr
    top_h = 398.0

    # LEFT PANEL A: Dual-Track Cleaning + JIT-17 Decontamination
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        top_h,
        pick_text(T("A. 双轨清洗流水线与 JIT-17 去污染体检", "A. Dual-Track Cleaning & JIT-17 Decontamination"), lang),
        role="encode",
        badge="JIT-17 Gate",
        lang=lang,
    )

    # Track 1: Track-T (Understanding / Scene / Duplex Raw Track, No Source Separation)
    t_h = 112.0
    t_gap = 12.0
    t1_ix, t1_iy, t1_iw, _ = _draw_panel_card(
        canvas,
        lx,
        ly + 2.0,
        lw,
        t_h,
        pick_text(
            T("Track-T（理解/声景/双工原声轨，不做源分离）", "Track-T (Understand / Scene / Duplex, No Sep)"),
            lang,
        ),
        role="input",
        badge="Raw + RTTM",
        lang=lang,
        header_h=24.0,
    )
    t1_steps = [
        ("input", T("VAD 切分", "VAD Split"), T("30s-10m 长窗", "30s-10m Win")),
        ("encode", T("SNR 分层", "SNR Tiers"), T("留声景/重叠", "Keep Scene")),
        ("backbone", T("双 ASR+日志", "2-ASR+RTTM"), T("幻觉四硬阀", "4 Hard Gates")),
        ("output", T("四层许可登记", "4-Layer License"), T("许可台账", "Ledger")),
    ]
    sw = (t1_iw - 3 * 12.0) / 4.0
    for idx, (r, s1, s2) in enumerate(t1_steps):
        sx = t1_ix + idx * (sw + 12.0)
        st = role_style(r)
        canvas.rect(sx, t1_iy + 4.0, sw, 64.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.05, rx=4.5)
        canvas.text(sx + sw / 2.0, t1_iy + 24.0, pick_text(s1, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        canvas.text(sx + sw / 2.0, t1_iy + 48.0, pick_text(s2, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 3:
            canvas.line(sx + sw + 1.0, t1_iy + 36.0, sx + sw + 11.0, t1_iy + 36.0, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")

    # Track 2: Track-S (Talker / TTS / Vocoder Clean Track)
    t2_y = ly + 2.0 + t_h + t_gap
    t2_ix, t2_iy, t2_iw, _ = _draw_panel_card(
        canvas,
        lx,
        t2_y,
        lw,
        t_h,
        pick_text(
            T("Track-S（Talker/TTS/声码器净音轨）", "Track-S (Talker / TTS / Vocoder Clean)"),
            lang,
        ),
        role="decode",
        badge="DNSMOS >= 3.0",
        lang=lang,
        header_h=24.0,
    )
    t2_steps = [
        ("input", T("BS-RoFormer", "BS-RoFormer"), T("源分离去伴奏", "Strip BGM")),
        ("encode", T("去重叠切句", "No-Overlap"), T("3-30s 单人句", "3-30s Solo")),
        ("backbone", T("DNSMOS>=3.0", "DNSMOS>=3.0"), T("强对齐 <=3%", "Align <=3%")),
        ("output", T("四层许可登记", "4-Layer License"), T("入库净音池", "Ledger + Pool")),
    ]
    for idx, (r, s1, s2) in enumerate(t2_steps):
        sx = t2_ix + idx * (sw + 12.0)
        st = role_style(r)
        canvas.rect(sx, t2_iy + 4.0, sw, 64.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.05, rx=4.5)
        canvas.text(sx + sw / 2.0, t2_iy + 24.0, pick_text(s1, lang), size=9.5, fill=st["text"], weight=700, anchor="middle")
        canvas.text(sx + sw / 2.0, t2_iy + 48.0, pick_text(s2, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 3:
            canvas.line(sx + sw + 1.0, t2_iy + 36.0, sx + sw + 11.0, t2_iy + 36.0, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")

    # Downward merge arrows into JIT-17 gate
    jit_y = t2_y + t_h + 18.0
    jit_h = 98.0
    canvas.line(lx + lw * 0.30, t2_y + t_h + 1.0, lx + lw * 0.30, jit_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.5, arrow_end="arch-control")
    canvas.line(lx + lw * 0.70, t2_y + t_h + 1.0, lx + lw * 0.70, jit_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.5, arrow_end="arch-control")

    # JIT-17 Decontamination Box
    st_red = role_style("accent_red")
    canvas.rect(lx, jit_y, lw, jit_h, fill=st_red["tint"], stroke=ACCENT_RED, stroke_width=1.3, rx=6.0)
    canvas.text(
        lx + 10.0,
        jit_y + 16.0,
        pick_text(T("JIT-17 去污染与体检闸门（入库前强制阻断）", "JIT-17 Decontamination & Hygiene Gate (Pre-Ingest)"), lang),
        size=10.0,
        fill=ACCENT_RED,
        weight=700,
    )
    jit_lines = wrap_text_lang(
        T(
            "1. 文本 13-gram + MinHash 剔除公开评测集泄露；\n2. 音频指纹与声纹检索拦截跨切分重复说话人/录音；\n3. 校验合成与真实声学可分性，防模型借格式捷径刷分。",
            "1. Text 13-gram + MinHash strips public benchmark leakage;\n2. Audio/speaker fingerprint blocks cross-split duplicate clips;\n3. Checks real-vs-synthetic separability against format shortcuts.",
        ),
        lw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(lx + 10.0, jit_y + 30.0, jit_lines, size=9.5, line_height=1.32, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: G33 Varlen Packing 4D Block-Diagonal Mask + 3D TMRoPE Reset
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        top_h,
        pick_text(T("B. G33 Varlen Packing 4D 块对角掩码与 3D TMRoPE 复位", "B. G33 Varlen Packing 4D Mask & 3D TMRoPE Boundary Reset"), lang),
        role="backbone",
        badge="cu_seqlens",
        lang=lang,
    )

    # Top packed sequence strip
    seq_y = ry + 2.0
    seq_h = 34.0
    seg_w1 = rw * 0.44
    seg_w2 = rw * 0.36
    seg_w3 = rw - seg_w1 - seg_w2 - 8.0
    st_o = role_style("output")
    st_e = role_style("encode")
    st_d = role_style("decode")
    canvas.rect(rx, seq_y, seg_w1, seq_h, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.1, rx=4.0)
    canvas.text(rx + seg_w1 / 2.0, seq_y + seq_h / 2.0, pick_text(T("样本 A（音频+文, L=3）", "Sample A (Aud+Txt, L=3)"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")

    s2x = rx + seg_w1 + 4.0
    canvas.rect(s2x, seq_y, seg_w2, seq_h, fill=st_e["fill"], stroke=st_e["stroke"], stroke_width=1.1, rx=4.0)
    canvas.text(s2x + seg_w2 / 2.0, seq_y + seq_h / 2.0, pick_text(T("样本 B（L=3）", "Sample B (L=3)"), lang), size=9.5, fill=st_e["text"], weight=700, anchor="middle")

    s3x = s2x + seg_w2 + 4.0
    canvas.rect(s3x, seq_y, seg_w3, seq_h, fill=st_d["fill"], stroke=st_d["stroke"], stroke_width=1.1, rx=4.0)
    canvas.text(s3x + seg_w3 / 2.0, seq_y + seq_h / 2.0, pick_text(T("样本 C...", "Sample C..."), lang), size=9.5, fill=st_d["text"], weight=700, anchor="middle")

    # Side-by-side 6x6 Attention Mask Grids: Left = Correct Reset, Right = No Reset Crosstalk
    grid_y = seq_y + seq_h + 12.0
    g_gap = 12.0
    g_box_w = (rw - g_gap) / 2.0
    g_box_h = 228.0

    for side in range(2):
        gx = rx + side * (g_box_w + g_gap)
        is_ok = side == 0
        role_s = "output" if is_ok else "accent_red"
        st_s = role_style(role_s)
        canvas.rect(gx, grid_y, g_box_w, g_box_h, fill=st_s["tint"], stroke=st_s["stroke"], stroke_width=1.2, rx=5.5)
        hdr = (
            T("正确：4D 块对角 + TMRoPE 复位", "Correct: 4D Block-Diag + Reset")
            if is_ok
            else T("反例：无块掩码 / 未复位串话", "Bug: No Block Mask / Crosstalk")
        )
        canvas.text(gx + g_box_w / 2.0, grid_y + 15.0, pick_text(hdr, lang), size=9.6, fill=st_s["text"], weight=700, anchor="middle")

        # 6x6 matrix centered inside box
        cell = 20.0
        m_size = 6 * cell
        mx0 = gx + (g_box_w - m_size) / 2.0 + 10.0
        my0 = grid_y + 34.0
        tok_lbls = ["A0", "A1", "A2", "B0", "B1", "B2"]
        for i in range(6):
            # Row label on left
            canvas.text(mx0 - 5.0, my0 + i * cell + cell / 2.0, tok_lbls[i], size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
            for j in range(6):
                cx = mx0 + j * cell
                cy = my0 + i * cell
                if j > i:
                    cfill = "#F4F1EA"
                elif i < 3 and j < 3:
                    cfill = "#A7DEC0"
                elif i >= 3 and j >= 3:
                    cfill = "#9FD6DC"
                else:
                    # Cross-sample region (B attending to A)
                    cfill = "#F4F1EA" if is_ok else "#E88B84"
                canvas.rect(cx, cy, cell - 1.5, cell - 1.5, fill=cfill, stroke="#CFC8BA", stroke_width=0.6, rx=2.0)

        # Boundary dashed divider between A and B
        canvas.line(mx0, my0 + 3 * cell - 0.8, mx0 + m_size, my0 + 3 * cell - 0.8, stroke=st_s["stroke"], stroke_width=1.2, dash="3,2")
        canvas.line(mx0 + 3 * cell - 0.8, my0, mx0 + 3 * cell - 0.8, my0 + m_size, stroke=st_s["stroke"], stroke_width=1.2, dash="3,2")

        # Position ID annotation below matrix
        pos_y = my0 + m_size + 14.0
        pos_str = "pos: [0, 1, 2 | 0, 1, 2]" if is_ok else "pos: [0, 1, 2 | 3, 4, 5]"
        canvas.text(gx + g_box_w / 2.0, pos_y, pos_str, size=9.5, fill=st_s["text"], weight=700, anchor="middle", mono=True)
        note_s = (
            T("块外置 -inf；边界重置 (t,h,w)", "Cross-block = -inf; reset (t,h,w)")
            if is_ok
            else T("B 偷看 A 串话 + 位置偏移错乱", "B attends A + shifted RoPE pos")
        )
        canvas.text(gx + g_box_w / 2.0, pos_y + 20.0, pick_text(note_s, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")

    # Bottom summary note inside Panel B
    b_note_y = grid_y + g_box_h + 10.0
    canvas.rect(rx, b_note_y, rw, 66.0, fill=PALETTE["panel"], stroke=role_style("backbone")["border_soft"], stroke_width=0.95, rx=5.0)
    b_lines = wrap_text_lang(
        T(
            "FlashAttention varlen_func(cu_seqlens) 零显存开销实现块对角隔离，彻底省去 Padding 空转算力；配合 3D TMRoPE 在每条样本起止边界重置时间与空间索引，防止长短音频拼接后跨样本串话与旋转相位偏移。",
            "FlashAttention varlen_func(cu_seqlens) enforces block-diagonal isolation without padding waste; resetting 3D TMRoPE (t,h,w) at each sample boundary prevents cross-sample crosstalk and RoPE phase drift.",
        ),
        rw - 18.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(rx + 9.0, b_note_y + 9.0, b_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # BOTTOM PANEL C: FSDP2 vs Ulysses / Ring Attention (30-min Long Audio)
    sec2_y = y + top_h + 14.0
    sec2_h = 166.0
    cx, cy, cw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        V4_WIDTH - 2 * pad_x,
        sec2_h,
        pick_text(T("C. 分布式训练通信机理：FSDP2 逐参数分片 vs Ulysses / Ring Attention 30 分钟长音频序列并行", "C. Distributed Comms: FSDP2 Per-Param Sharding vs Ulysses / Ring Attention (30-Min Audio)"), lang),
        role="output",
        badge="30 min = 22.5k fr",
        lang=lang,
    )

    c_gap = 12.0
    c_w1 = 320.0
    c_w2 = 326.0
    c_w3 = cw - c_w1 - c_w2 - 2 * c_gap

    cards_c = [
        (
            "backbone",
            c_w1,
            T("1. FSDP2（DTensor 逐参数分片）", "1. FSDP2 (Per-Param DTensor)"),
            T(
                "按 Dim-0 对每张权重张量独立分片：前向 AllGather 聚合后即时释放，反向 ReduceScatter 同步梯度。相比 ZeRO-3 扁平缓冲，支持异构音频/Talker 条件分支不死锁。",
                "Shards each tensor on Dim-0 via DTensor: forward AllGather then free, backward ReduceScatter. Avoids ZeRO-3 flat-buffer deadlocks on conditional audio branches.",
            ),
        ),
        (
            "encode",
            c_w2,
            T("2. DeepSpeed-Ulysses（头维 All-to-All）", "2. Ulysses SP (Head All-to-All)"),
            T(
                "30 分钟音频（12.5 Hz 约 22,500 帧）按时间切到 P 卡；计算注意力前经 All-to-All 转为“全序列 × 局部注意力头”，通信量低 O(Sd/P)，约束条件：GQA 键值头 n_{kv} >= P。",
                "Splits 30-min audio (22.5k frames @ 12.5 Hz) across P GPUs; All-to-All transposes to full-seq x local-heads with O(Sd/P) comm. Constraint: GQA KV heads n_{kv} >= P.",
            ),
        ),
        (
            "decode",
            c_w3,
            T("3. Ring Attention（K/V 块环形接力）", "3. Ring Attention (K/V Ring P2P)"),
            T(
                "各卡固定持有一段 Q 块，沿逻辑环点对点异步传递 K/V 块并与 FlashAttention 计算重叠；不受 GQA 注意力头数限制，适合超长 30-60 min 上下文跨机扩展。",
                "Each GPU keeps local Q while passing K/V blocks asynchronously around a P2P ring overlapped with FlashAttention; scales beyond GQA head-count limits.",
            ),
        ),
    ]
    cur_x = cx
    for role, w_i, ct, cd in cards_c:
        st = role_style(role)
        canvas.rect(cur_x, cy + 2.0, w_i, 118.0, fill=st["tint"], stroke=st["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(cur_x + 9.0, cy + 17.0, pick_text(ct, lang), size=9.8, fill=st["text"], weight=700)
        lines = wrap_text_lang(cd, w_i - 18.0, lang, font_size=9.5)
        canvas.multiline_text(cur_x + 9.0, cy + 31.0, lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])
        cur_x += w_i + c_gap

    leg_y = sec2_y + sec2_h + 12.0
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
# 02: SFT labels=-100 Mask + G34 MoLoRA + DPO/ORPO/SimPO/KTO + A800 VRAM (Ch24)
# ---------------------------------------------------------------------------

def build_v3_v4_02_sft_molora_mask_dpo(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "SFT 标签掩码（labels=-100）、G34 MoLoRA 隔离与离线偏好 / A800 显存",
            "SFT Label Mask (labels=-100), G34 MoLoRA Routing, Offline Preference & A800 VRAM",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧剖析 labels=-100 只掩 Loss 不阻断注意力与 G34 MoLoRA 路由，右侧对照四大偏好目标与 1xA800-80GB 显存账本",
            "Guide: labels=-100 loss-only masking & G34 MoLoRA (left), DPO/ORPO/SimPO/KTO & 1xA800-80GB VRAM stack (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "微调底线：音频前缀设 labels=-100 仅屏蔽反向预测损失而保留完整前向注意力；纯文本零退化选 MoLoRA，变长语音成对对齐首选 SimPO，孤立点踩日志用 KTO。",
            "Rule: labels=-100 silences loss on audio prefixes while preserving full forward attention; pick MoLoRA for 0% text drift, SimPO for variable-length pairs, KTO for single feedback.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 492.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 568.0

    # LEFT PANEL A: labels=-100 Matrix + G34 MoLoRA
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. labels=-100 掩码机理与 G34 MoLoRA 模态隔离", "A. labels=-100 Masking & G34 MoLoRA Isolation"), lang),
        role="backbone",
        badge="Loss-Only Mask",
        lang=lang,
    )

    # A1: labels=-100 Matrix Card
    a1_h = 266.0
    a1_ix, a1_iy, a1_iw, _ = _draw_panel_card(
        canvas,
        lx,
        ly + 2.0,
        lw,
        a1_h,
        pick_text(T("A1. labels=-100 只掩 Loss 不阻断前向注意力", "A1. labels=-100 Masks Loss Only, Never Attention"), lang),
        role="encode",
        badge="Fwd=Full / Bwd=Ans",
        lang=lang,
        header_h=25.0,
    )

    # Left side of A1: 5x5 Causal Attention Matrix
    toks = ["Sys", "Aud1", "Aud2", "Ans1", "Ans2"]
    cell = 23.0
    mx0 = a1_ix + 44.0
    my0 = a1_iy + 24.0
    canvas.text(mx0 + 2.5 * cell, a1_iy + 9.0, pick_text(T("前向因果注意力矩阵", "Forward Causal Attention"), lang), size=9.5, fill=role_style("encode")["text"], weight=700, anchor="middle")
    for r in range(5):
        canvas.text(mx0 - 6.0, my0 + r * cell + cell / 2.0, toks[r], size=9.5, fill=PALETTE["ink_2"], anchor="end", mono=True)
        for c in range(5):
            cx = mx0 + c * cell
            cy = my0 + r * cell
            if c > r:
                cfill = "#F4F1EA"
            elif r >= 3 and c in (1, 2):
                # Answer attending to Audio tokens -> highlighted green!
                cfill = "#78C99E"
            elif r >= 3:
                cfill = "#BCE6CF"
            else:
                cfill = "#CBE6EA"
            canvas.rect(cx, cy, cell - 1.8, cell - 1.8, fill=cfill, stroke="#CFC8BA", stroke_width=0.65, rx=2.5)
    # Column headers below matrix
    for c in range(5):
        canvas.text(mx0 + c * cell + cell / 2.0 - 1.0, my0 + 5 * cell + 11.0, f"t{c}", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    # Right side of A1: Attention Mask vs Labels Loss table
    tbl_x = mx0 + 5 * cell + 20.0
    tbl_w = a1_ix + a1_iw - tbl_x
    canvas.text(tbl_x + tbl_w / 2.0, a1_iy + 9.0, pick_text(T("掩码与反向 Loss 对照", "Mask vs Loss Vector"), lang), size=9.5, fill=role_style("backbone")["text"], weight=700, anchor="middle")

    # Header row
    col1_w = 54.0
    col2_w = 62.0
    col3_w = tbl_w - col1_w - col2_w
    hy = my0
    canvas.rect(tbl_x, hy, tbl_w, 20.0, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.8, rx=3.0)
    canvas.text(tbl_x + col1_w / 2.0, hy + 10.0, "Token", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(tbl_x + col1_w + col2_w / 2.0, hy + 10.0, "Attn", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)
    canvas.text(tbl_x + col1_w + col2_w + col3_w / 2.0, hy + 10.0, "Labels / Loss", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)

    row_specs = [
        ("Sys", "1", "-100 (0 Loss)", "input"),
        ("Aud1", "1", "-100 (0 Loss)", "input"),
        ("Aud2", "1", "-100 (0 Loss)", "input"),
        ("Ans1", "1", "y_{1} (CE Grad)", "output"),
        ("Ans2", "1", "y_{2} (CE Grad)", "output"),
    ]
    for ri, (tk, am, lb, rl) in enumerate(row_specs):
        ry_i = hy + 22.0 + ri * 21.0
        st_r = role_style(rl)
        canvas.rect(tbl_x, ry_i, tbl_w, 19.0, fill=st_r["tint"], stroke=st_r["border_soft"], stroke_width=0.75, rx=2.5)
        canvas.text(tbl_x + col1_w / 2.0, ry_i + 9.5, tk, size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
        canvas.text(tbl_x + col1_w + col2_w / 2.0, ry_i + 9.5, am, size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
        canvas.text(tbl_x + col1_w + col2_w + col3_w / 2.0, ry_i + 9.5, lb, size=9.5, fill=st_r["text"], weight=700, anchor="middle", mono=True)

    a1_note = wrap_text_lang(
        T(
            "深绿格：Ans1/Ans2 完整 Attend 音频特征 Aud1/Aud2；右侧 labels=-100 仅关闭前缀交叉熵，避免强迫模型预测输入音频或复读指令。",
            "Dark-green cells: Ans1/Ans2 attend fully to Aud1/Aud2; labels=-100 only zeroes prefix CE loss so gradients update solely on assistant tokens.",
        ),
        a1_iw,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a1_ix, my0 + 5 * cell + 28.0, a1_note, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # A2: G34 MoLoRA Modality-Isolated Routing
    a2_y = ly + 2.0 + a1_h + 12.0
    a2_h = 242.0
    a2_ix, a2_iy, a2_iw, _ = _draw_panel_card(
        canvas,
        lx,
        a2_y,
        lw,
        a2_h,
        pick_text(T("A2. G34 MoLoRA 模态隔离路由（纯文本零漂移）", "A2. G34 MoLoRA Modality-Isolated Routing (0% Text Drift)"), lang),
        role="output",
        badge="Frozen W_0",
        lang=lang,
        header_h=25.0,
    )

    # Top input token badge -> split into Frozen Backbone + Modality Router -> Sum -> h_out
    in_w = 88.0
    mid_w = 186.0
    sum_cx = a2_ix + in_w + 24.0 + mid_w + 30.0
    out_x = sum_cx + 26.0
    out_w = a2_ix + a2_iw - out_x

    # Input box
    st_in = role_style("input")
    canvas.rect(a2_ix, a2_iy + 42.0, in_w, 54.0, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(a2_ix + in_w / 2.0, a2_iy + 60.0, pick_text(T("输入 Token", "Input Token"), lang), size=9.5, fill=st_in["text"], weight=700, anchor="middle")
    canvas.text(a2_ix + in_w / 2.0, a2_iy + 80.0, "x (txt / aud)", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Upper branch: Frozen Backbone W_0
    mid_x = a2_ix + in_w + 24.0
    st_bb = role_style("backbone")
    canvas.rect(mid_x, a2_iy + 4.0, mid_w, 40.0, fill=st_bb["fill"], stroke=st_bb["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(mid_x + mid_w / 2.0, a2_iy + 17.0, pick_text(T("冻结文本主干 W_{0} (100% 锁定)", "Frozen Backbone W_{0} (Locked)"), lang), size=9.5, fill=st_bb["text"], weight=700, anchor="middle")
    canvas.text(mid_x + mid_w / 2.0, a2_iy + 33.0, "BF16 Frozen (grad = 0)", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Middle branch: Text Path (Zero delta / LoRA_txt)
    st_o = role_style("output")
    canvas.rect(mid_x, a2_iy + 52.0, mid_w, 34.0, fill=st_o["tint"], stroke=st_o["stroke"], stroke_width=1.05, dash="4,2", rx=4.5)
    canvas.text(mid_x + mid_w / 2.0, a2_iy + 69.0, pick_text(T("文本轨：绕过音频支路（0% 退化）", "Text: Bypass Audio (0% Drift)"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")

    # Lower branch: Audio LoRA_aud (A_a, B_a)
    st_d = role_style("decode")
    canvas.rect(mid_x, a2_iy + 94.0, mid_w, 38.0, fill=st_d["fill"], stroke=st_d["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(mid_x + mid_w / 2.0, a2_iy + 106.0, pick_text(T("音频轨：专属低秩 LoRA_{aud}", "Audio: Dedicated LoRA_{aud}"), lang), size=9.5, fill=st_d["text"], weight=700, anchor="middle")
    canvas.text(mid_x + mid_w / 2.0, a2_iy + 122.0, "Delta h = (alpha/r) * B_{a} A_{a} x", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Sum circle
    sum_cy = a2_iy + 69.0
    canvas.circle(sum_cx, sum_cy, 13.0, fill=PALETTE["surface"], stroke=ACCENT_GREEN, stroke_width=1.4)
    canvas.text(sum_cx, sum_cy, "+", size=13.0, fill=ACCENT_GREEN, weight=700, anchor="middle")

    # Output box
    canvas.rect(out_x, a2_iy + 42.0, out_w, 54.0, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.15, rx=5.0)
    canvas.text(out_x + out_w / 2.0, a2_iy + 60.0, pick_text(T("融合隐态", "Output h"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")
    canvas.text(out_x + out_w / 2.0, a2_iy + 80.0, "W_{0}x + d_{m}", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)

    # Clean orthogonal connectors
    split_x = a2_ix + in_w + 11.0
    canvas.line(a2_ix + in_w + 1.0, sum_cy, split_x, sum_cy, stroke=PALETTE["ink_2"], stroke_width=1.4)
    canvas.line(split_x, a2_iy + 24.0, split_x, a2_iy + 113.0, stroke=PALETTE["ink_2"], stroke_width=1.4)
    canvas.line(split_x, a2_iy + 24.0, mid_x - 2.0, a2_iy + 24.0, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")
    canvas.line(split_x, sum_cy, mid_x - 2.0, sum_cy, stroke=ACCENT_GREEN, stroke_width=1.3, dash="4,2", arrow_end="arch-control")
    canvas.line(split_x, a2_iy + 113.0, mid_x - 2.0, a2_iy + 113.0, stroke=st_d["stroke"], stroke_width=1.4, arrow_end="arch-decode")

    join_x = mid_x + mid_w + 10.0
    canvas.line(mid_x + mid_w + 1.0, a2_iy + 24.0, join_x, a2_iy + 24.0, stroke=PALETTE["ink_2"], stroke_width=1.4)
    canvas.line(mid_x + mid_w + 1.0, sum_cy, sum_cx - 14.0, sum_cy, stroke=ACCENT_GREEN, stroke_width=1.3, dash="4,2", arrow_end="arch-control")
    canvas.line(mid_x + mid_w + 1.0, a2_iy + 113.0, join_x, a2_iy + 113.0, stroke=st_d["stroke"], stroke_width=1.4)
    canvas.line(join_x, a2_iy + 24.0, join_x, a2_iy + 113.0, stroke=PALETTE["ink_2"], stroke_width=1.4)
    canvas.line(join_x, sum_cy, sum_cx - 14.0, sum_cy, stroke=PALETTE["ink_2"], stroke_width=1.4, arrow_end="arch-data")
    canvas.line(sum_cx + 14.0, sum_cy, out_x - 2.0, sum_cy, stroke=ACCENT_GREEN, stroke_width=1.5, arrow_end="arch-control")

    a2_note = wrap_text_lang(
        T(
            "防遗忘实证：MoLoRA 配合约 50% 文本回放，避免把数学/逻辑竞赛能力因语音 SFT 打折（即“语音税”），纯文本分布精确零漂移。",
            "Anti-forgetting: MoLoRA plus ~50% text replay prevents the speech tax on reasoning while guaranteeing exact 0% drift on pure-text requests.",
        ),
        a2_iw,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(a2_ix, a2_iy + 142.0, a2_note, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: 4 Offline Preference Methods + 1xA800-80GB VRAM Breakdown
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 四大离线偏好对照与单卡 1xA800-80GB 微调显存", "B. 4 Offline Preference Methods & 1xA800-80GB VRAM"), lang),
        role="decode",
        badge="27.1-33.7 GiB",
        lang=lang,
    )

    # B1: 2x2 Offline Preference Cards
    pref_cards = [
        (
            "input",
            "1. DPO",
            T("成对 + Ref", "Pair + Ref"),
            "log(pi/ref)_{w} - log(pi/ref)_{l}",
            T(
                "需冻结 Ref 副本；未做长度归一化，自然换气的长好句易被判为负边际翻号。",
                "Requires frozen Ref; unnormalized sum-logp penalizes longer natural utterances.",
            ),
        ),
        (
            "encode",
            "2. ORPO",
            T("免 Ref 单步", "No-Ref 1-Stage"),
            "L_{SFT} + lambda * L_{OR}(y_{w}, y_{l})",
            T(
                "把 SFT 与胜率比合为单阶段，省去 Ref 模型与二次微调，轻量冷启动首选。",
                "Merges SFT and odds-ratio loss in one stage with zero Ref model memory overhead.",
            ),
        ),
        (
            "output",
            "3. SimPO",
            T("免 Ref 变长首选", "Best Var-Len"),
            "β(log π_{w}/|y_{w}| - log π_{l}/|y_{l}|) - γ",
            T(
                "按长度均分隐式奖励并设边界 gamma，根治语速与时长悬殊翻号，变长音频首选。",
                "Length-averaged reward with margin gamma eliminates duration bias; top pick for speech.",
            ),
        ),
        (
            "backbone",
            "4. KTO",
            T("孤立点踩日志", "Unpaired +/-1"),
            "lambda_{U} ~ 1.33x (Loss Aversion)",
            T(
                "无需成对数据，直接消化线上孤立破音/点踩反馈，负例 1.33x 加权稳步修复。",
                "Trains directly on unpaired thumbs-up/down logs using 1.33x loss-aversion weight.",
            ),
        ),
    ]
    pg_x, pg_y = 10.0, 10.0
    pw_c = (rw - pg_x) / 2.0
    ph_c = 122.0
    for idx, (rl, pt, pbdg, pf, pd) in enumerate(pref_cards):
        col = idx % 2
        row = idx // 2
        cx = rx + col * (pw_c + pg_x)
        cy = ry + 2.0 + row * (ph_c + pg_y)
        st = role_style(rl)
        canvas.rect(cx, cy, pw_c, ph_c, fill=st["tint"], stroke=st["stroke"], stroke_width=1.15, rx=5.5)
        canvas.text(cx + 8.0, cy + 15.0, pt, size=10.0, fill=st["text"], weight=700)
        draw_arch_badge(canvas, cx + pw_c - 6.0, cy + 15.0, pick_text(pbdg, lang), role=rl, lang=lang, font_size=9.5, anchor="end")
        canvas.rect(cx + 7.0, cy + 28.0, pw_c - 14.0, 22.0, fill=PALETTE["panel"], stroke=st["border_soft"], stroke_width=0.8, rx=3.5)
        canvas.text(cx + pw_c / 2.0, cy + 39.0, pf, size=9.5, fill=st["text"], weight=600, anchor="middle", mono=True)
        plines = wrap_text_lang(pd, pw_c - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 56.0, plines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # B2: 1xA800-80GB SFT / MoLoRA VRAM Breakdown Bar (27.1-33.7 GiB, aligned with Ch24 §24.4.2 SSOT)
    vy = ry + 2.0 + 2 * ph_c + pg_y + 12.0
    vh = 252.0
    vix, viy, viw, _ = _draw_panel_card(
        canvas,
        rx,
        vy,
        rw,
        vh,
        pick_text(T("单卡 1xA800-80GB 微调显存实算条（27.1–33.7 GiB）", "Single 1xA800-80GB SFT VRAM Stack (27.1-33.7 GiB)"), lang),
        role="output",
        badge="<= 42% of 80 GiB",
        lang=lang,
        header_h=25.0,
    )

    # Stacked horizontal bar against 80 GiB scale (labels outside bar!)
    bar_x0 = vix + 4.0
    bar_w = viw - 8.0
    bar_y = viy + 16.0
    bar_h = 24.0
    cap_gb = 80.0

    # Tick marks 0, 20, 40, 60, 80 GiB
    for gb in (0, 20, 40, 60, 80):
        tx = bar_x0 + bar_w * (gb / cap_gb)
        col = ACCENT_RED if gb == 80 else PALETTE["ink_3"]
        canvas.line(tx, bar_y - 3.0, tx, bar_y + bar_h + 4.0, stroke=col, stroke_width=1.1 if gb == 80 else 0.8, dash="3,2" if gb == 80 else "")
        canvas.text(tx, bar_y - 9.0, f"{gb}G", size=9.5, fill=col, weight=700 if gb == 80 else 400, anchor="middle", mono=True)

    # Background 80 GiB rail
    canvas.rect(bar_x0, bar_y, bar_w, bar_h, fill="#F3F0E9", stroke=PALETTE["line"], stroke_width=0.95, rx=4.0)
    # 5 exact Ch24 §24.4.2 SSOT segments summing to 27.06-33.7 GiB: 15.3 + 1.2 + 4.4 + 9.3 + 3.5 = 33.7 GiB
    segs = [
        ("backbone", 15.3, T("1. 基座与 LoRA 权重（BF16）", "1. Base + LoRA Weights (BF16)"), "15.3 GiB"),
        ("encode", 1.2, T("2. LoRA 优化器与梯度（FP32 AdamW）", "2. LoRA Optimizer / Grads (FP32)"), "1.2 GiB"),
        ("decode", 4.4, T("3. 检查点激活（Grad Ckpt）", "3. Checkpointed Activations"), "2.46-4.4 GiB"),
        ("output", 9.3, T("4. FP32 Logits 峰值（开 Liger <1G）", "4. FP32 Logits Peak (Liger <1G)"), "4.6-9.3 GiB"),
        ("input", 3.5, T("5. CUDA 上下文与分配器余量", "5. CUDA Context & Alloc Margin"), "3.5 GiB"),
    ]
    acc_gb = 0.0
    for srole, sgb, _, _ in segs:
        sx = bar_x0 + bar_w * (acc_gb / cap_gb)
        sw_s = bar_w * (sgb / cap_gb)
        st = role_style(srole)
        canvas.rect(sx, bar_y + 1.0, sw_s, bar_h - 2.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.0, rx=min(2.5, sw_s / 2.0))
        acc_gb += sgb

    # Callout cleanly to the right of the 33.7 GiB bar
    x_end_bar = bar_x0 + bar_w * (33.7 / cap_gb)
    canvas.text(
        x_end_bar + 10.0,
        bar_y + bar_h / 2.0,
        pick_text(T("实测 27.1–33.7 GiB（余量 >= 46 GiB）", "Measured 27.1-33.7 GiB (>= 46 GiB free)"), lang),
        size=9.5,
        fill=ACCENT_GREEN,
        weight=700,
        anchor="start",
    )

    # Structured 5 legend rows below bar
    ly_row = bar_y + bar_h + 14.0
    for idx, (srole, _, slbl, sval) in enumerate(segs):
        ry_r = ly_row + idx * 23.0
        st = role_style(srole)
        canvas.rect(vix + 4.0, ry_r, 12.0, 12.0, fill=st["fill"], stroke=st["stroke"], stroke_width=1.0, rx=2.0)
        canvas.text(vix + 22.0, ry_r + 6.0, pick_text(slbl, lang), size=9.5, fill=PALETTE["ink_2"], anchor="start")
        canvas.text(vix + viw - 4.0, ry_r + 6.0, sval, size=9.5, fill=st["text"], weight=700, anchor="end", mono=True)

    # Total footer line inside VRAM card
    tot_y = ly_row + 5 * 23.0 + 4.0
    canvas.line(vix + 4.0, tot_y - 3.0, vix + viw - 4.0, tot_y - 3.0, stroke=PALETTE["line"], stroke_width=0.9)
    canvas.text(vix + 4.0, tot_y + 10.0, pick_text(T("合计（BF16，A800 sm_80 原生兼容，禁 FP8）", "Total (BF16 on A800 sm_80; no native FP8)"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    canvas.text(vix + viw - 4.0, tot_y + 10.0, "27.1-33.7 GiB", size=9.8, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)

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
# 03: RLVR 6 Optimizers Evolution & 3-Distribution Off-Policy Drift (Ch25)
# ---------------------------------------------------------------------------

def build_v3_v4_03_rlvr_6optimizers_offpolicy(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "RLVR 六大优化器演进谱系与三分布离策漂移（G35 重要性比率）",
            "RLVR 6-Optimizer Evolution & 3-Distribution Off-Policy Drift (G35 IS Ratio)",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方展示从有 Critic 的 PPO 演进至六大无价值网络优化器，下方拆解训练/采样/参考三分布漂移与 G35 比率稳态",
            "Guide: From Critic-based PPO to 6 critic-free RLVR optimizers (top) & 3-distribution off-policy drift with G35 IS ratio bands (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "选型法则：稠密音频问答选 Dr.GRPO + DAPO 动态过滤，稀疏 MoE 语音推理切换 GSPO + CISPO/SAPO 抹平专家跳变，同时监控采样/训练比率防离策爆炸。",
            "Rule: Use Dr.GRPO + DAPO filtering for dense audio QA, switch to GSPO + CISPO/SAPO for sparse MoE, and monitor rollout-vs-train ratios to curb off-policy drift.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # TOP PANEL A: 6 Critic-Free RLVR Optimizers Evolution (aligned with Ch25 & G35)
    top_h = 324.0
    ax, ay, aw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        V4_WIDTH - 2 * pad_x,
        top_h,
        pick_text(
            T("A. 六大无价值网络 RLVR 优化器演进（从有 Critic 的 PPO 演进至 GRPO -> SAPO）", "A. Six Critic-Free RLVR Optimizers (From Critic-Based PPO to GRPO -> SAPO)"),
            lang,
        ),
        role="backbone",
        badge="GRPO -> SAPO",
        lang=lang,
    )

    opts = [
        (
            "encode",
            T("1. GRPO（组相对优势）", "1. GRPO (Group Advantage)"),
            "No Critic",
            "A_{j}=(r_{j}-mu_{G})/(sigma_{G}+eps)",
            T(
                "省去 Critic，同 Prompt 采 G 轨迹组内标准化；仍存长度稀释、全平局空转与对称裁剪熵坍缩。",
                "Drops Critic via G-sample z-score; still suffers length dilution, zero-std ties & symmetric-clip collapse.",
            ),
        ),
        (
            "decode",
            T("2. DAPO（Clip-Higher + 过滤）", "2. DAPO (Clip-Higher)"),
            "[0.80, 1.28]",
            "clip(rho, 0.80, 1.28), drop sigma_{R}=0",
            T(
                "抬高上界至 1.28 保探索反思词；动态丢弃全对/全错零方差组并按全局总 Token 数均摊梯度。",
                "Raises upper clip to 1.28 to preserve entropy; drops zero-variance groups with global token mean.",
            ),
        ),
        (
            "output",
            T("3. Dr.GRPO（去方差/长度偏置）", "3. Dr.GRPO (Debiased)"),
            "Anti-Dilute",
            "A_{j} = r_{j} - mu_{G},  norm 1/L_{max}",
            T(
                "移除分母 sigma_{G} 与按句长平均，拉平长短错句单步罚权，根治“凑字数稀释扣分”偏置。",
                "Drops sigma_{G} & per-sample 1/L_{j} norm to equalize per-token penalties and curb verbosity bias.",
            ),
        ),
        (
            "backbone",
            T("4. GSPO（整句几何平均比）", "4. GSPO (Seq Geo-Mean)"),
            "MoE Safe",
            "s_{j} = (Prod_{t} rho_{j,t})^{1/|y|}, e~4e-4",
            T(
                "以整句几何均值与超窄窗替代逐 Token 比率，平滑稀疏 MoE 路由专家切换引发的尖峰抖动。",
                "Uses sequence geometric mean & tight clip to smooth sparse MoE routing spikes across tokens.",
            ),
        ),
        (
            "input",
            T("5. CISPO [进阶]", "5. CISPO [Adv]"),
            "No Dead-Zone",
            "sg(clip(rho, 1-e_{l}, 1+e_{h}))*A*log pi",
            T(
                "仅对停梯度重要性权重裁剪并保留 log pi 梯度通路，超界稀有反思词仍获有界更新不断流。",
                "Clips detached IS weight while keeping log pi gradients; extreme exploration tokens stay active.",
            ),
        ),
        (
            "accent_red",
            T("6. SAPO [进阶]", "6. SAPO [Adv]"),
            "tau^{+} < tau^{-}",
            "f'(rho) = 4s(1-s),  tau^{+} < tau^{-}",
            T(
                "目标 f(rho)=(4/tau)s，导数软门控 f'(rho)=4s(1-s) 平滑衰减无死区；tau^{+}<tau^{-} 抑负优势外溢。",
                "Objective f(rho)=(4/tau)s vs derivative gate f'(rho)=4s(1-s) decays smoothly; tau^{+}<tau^{-} curbs neg spill.",
            ),
        ),
    ]

    og_x, og_y = 14.0, 14.0
    ow = (aw - 2 * og_x) / 3.0
    oh = 130.0
    for idx, (rl, ot, obdg, oform, odesc) in enumerate(opts):
        col = idx % 3
        row = idx // 3
        cx = ax + col * (ow + og_x)
        cy = ay + 2.0 + row * (oh + og_y)
        st = role_style(rl)
        canvas.rect(cx, cy, ow, oh, fill=st["tint"], stroke=st["stroke"], stroke_width=1.2, rx=5.5)
        canvas.text(cx + 8.0, cy + 15.0, pick_text(ot, lang), size=9.8, fill=st["text"], weight=700)
        draw_arch_badge(canvas, cx + ow - 6.0, cy + 15.0, obdg, role=rl, lang=lang, font_size=9.5, anchor="end")
        canvas.rect(cx + 7.0, cy + 28.0, ow - 14.0, 22.0, fill=PALETTE["panel"], stroke=st["border_soft"], stroke_width=0.8, rx=3.5)
        canvas.text(cx + ow / 2.0, cy + 39.0, oform, size=9.5, fill=st["text"], weight=600, anchor="middle", mono=True)
        olines = wrap_text_lang(odesc, ow - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 56.0, olines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

        # Evolution arrows along row 0 (1->2->3) and row 1 (4->5->6)
        if col < 2:
            canvas.line(cx + ow + 1.5, cy + oh / 2.0, cx + ow + og_x - 2.0, cy + oh / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    # BOTTOM PANEL B: 3-Distribution Off-Policy Drift Loop + G35 IS Ratio Stability
    sec2_y = y + top_h + 14.0
    sec2_h = 248.0
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        V4_WIDTH - 2 * pad_x,
        sec2_h,
        pick_text(T("B. 三分布离策漂移闭环（Rollout / Actor / Ref）与 G35 重要性比率稳定性", "B. Three-Distribution Off-Policy Drift Loop & G35 Importance-Ratio Stability"), lang),
        role="encode",
        badge="G35 IS Monitor",
        lang=lang,
    )

    # Left sub-area: 3-Distribution Closed Loop (width 606 px)
    loop_w = 606.0
    loop_h = 198.0
    canvas.rect(bx, by + 2.0, loop_w, loop_h, fill=PALETTE["panel"], stroke=role_style("encode")["border_soft"], stroke_width=0.95, rx=5.5)

    # 3 distribution boxes placed in clean horizontal triad
    n_w = 176.0
    n_h = 98.0
    n_gap = 25.0
    n1_x = bx + 14.0
    n2_x = n1_x + n_w + n_gap
    n3_x = n2_x + n_w + n_gap
    n_y = by + 16.0

    nodes = [
        (
            n1_x,
            "decode",
            T("1. 推理采样引擎", "1. Rollout Engine"),
            "pi_{rollout} (vLLM/SGLang)",
            T("高吞吐批量生成 G 轨迹；\n量化/算子核致轻微数漂", "Fast G-sample rollout;\nkernel/quant numeric drift"),
        ),
        (
            n2_x,
            "backbone",
            T("2. 训练策略主干", "2. Training Actor"),
            "pi_{theta} (FSDP2 / LoRA)",
            T("精确重算 log pi_{theta}；\n执行策略梯度权重更新", "Exact log pi_{theta} recompute;\napplies policy grad step"),
        ),
        (
            n3_x,
            "output",
            T("3. 冻结参考基座", "3. Frozen Reference"),
            "pi_{ref} (Anchor KL)",
            T("提供 KL k_{3} 锚定罚项；\n防止语言与韵律退化", "Provides KL k_{3} anchor;\nguards language & prosody"),
        ),
    ]
    for nx, rl, nt, nsub, ndesc in nodes:
        st = role_style(rl)
        canvas.rect(nx, n_y, n_w, n_h, fill=st["fill"], stroke=st["stroke"], stroke_width=1.2, rx=5.5)
        canvas.text(nx + n_w / 2.0, n_y + 15.0, pick_text(nt, lang), size=9.8, fill=st["text"], weight=700, anchor="middle")
        canvas.text(nx + n_w / 2.0, n_y + 33.0, nsub, size=9.5, fill=PALETTE["ink"], weight=600, anchor="middle", mono=True)
        nlines = wrap_text_lang(ndesc, n_w - 14.0, lang, font_size=9.5)
        canvas.multiline_text(nx + n_w / 2.0, n_y + 50.0, nlines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"], anchor="middle")

    # Arrows between nodes
    ay_mid = n_y + n_h / 2.0
    canvas.line(n1_x + n_w + 1.5, ay_mid, n2_x - 2.0, ay_mid, stroke=PALETTE["ink_2"], stroke_width=1.6, arrow_end="arch-data")
    canvas.line(n3_x - 1.5, ay_mid, n2_x + n_w + 2.0, ay_mid, stroke=ACCENT_GREEN, stroke_width=1.6, dash="5,3", arrow_end="arch-control")

    # Bottom sync feedback channel inside loop box (Actor -> Rollout weight sync + mismatch warning)
    fb_y = n_y + n_h + 14.0
    canvas.rect(bx + 14.0, fb_y, loop_w - 28.0, 58.0, fill=role_style("accent_red")["tint"], stroke=ACCENT_RED, stroke_width=1.1, dash="4,2", rx=5.0)
    canvas.text(
        bx + loop_w / 2.0,
        fb_y + 16.0,
        pick_text(
            T(
                "离策漂移闭环：参数同步周期 + vLLM/FSDP 算子差异 => pi_{rollout} != pi_{old} != pi_{theta}",
                "Off-Policy Drift Loop: Sync lag + vLLM/FSDP kernel mismatch => pi_{rollout} != pi_{old} != pi_{theta}",
            ),
            lang,
        ),
        size=9.5,
        fill=ACCENT_RED,
        weight=700,
        anchor="middle",
    )
    fb_sub = wrap_text_lang(
        T(
            "同步对策：缩短 Rollout 权重广播步距，记录推理侧真实行为 logp_{rollout} 纳入重要性比率，高偏离段启用 TIS 截断纠偏。",
            "Mitigation: Shorten weight-sync interval, log true rollout behavior logp_{rollout} in the IS ratio, and apply Truncated IS (TIS) on high-drift steps.",
        ),
        loop_w - 44.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(bx + 22.0, fb_y + 28.0, fb_sub, size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    # Right sub-area: G35 IS Ratio Stability Diagnostic Card (width bw - loop_w - 14)
    g35_x = bx + loop_w + 14.0
    g35_w = bw - loop_w - 14.0
    st_e = role_style("encode")
    canvas.rect(g35_x, by + 2.0, g35_w, loop_h, fill=st_e["tint"], stroke=st_e["stroke"], stroke_width=1.2, rx=5.5)
    canvas.text(g35_x + g35_w / 2.0, by + 18.0, pick_text(T("G35 重要性比率稳态诊断", "G35 IS Ratio Stability Bands"), lang), size=10.0, fill=st_e["text"], weight=700, anchor="middle")

    # Formula bar
    canvas.rect(g35_x + 10.0, by + 30.0, g35_w - 20.0, 24.0, fill=PALETTE["panel"], stroke=st_e["border_soft"], stroke_width=0.85, rx=4.0)
    canvas.text(g35_x + g35_w / 2.0, by + 42.0, "rho_{t} = exp(log pi_{theta} - log pi_{rollout})", size=9.5, fill=st_e["text"], weight=700, anchor="middle", mono=True)

    # 3 diagnostic rows
    bands = [
        ("output", "[0.80, 1.20]", T("绿区稳态：低方差微调，信任域完全有效", "Healthy: Low-variance updates inside trust region")),
        ("decode", "[1.20, 2.00]", T("黄区轻漂：触发 Clip-Higher / TIS 截断保熵", "Mild drift: Trigger Clip-Higher or TIS cap")),
        ("accent_red", "> 3.0 / < 0.3", T("红区爆炸：强制刷新 Rollout 权重或切 GSPO", "Explosion: Force weight sync or switch to GSPO")),
    ]
    for bi, (brl, brng, bdesc) in enumerate(bands):
        ry_b = by + 62.0 + bi * 44.0
        bst = role_style(brl)
        canvas.rect(g35_x + 10.0, ry_b, g35_w - 20.0, 38.0, fill=bst["fill"], stroke=bst["stroke"], stroke_width=1.0, rx=4.5)
        canvas.text(g35_x + 18.0, ry_b + 12.0, brng, size=9.5, fill=bst["text"], weight=700, anchor="start", mono=True)
        canvas.text(g35_x + 18.0, ry_b + 27.0, pick_text(bdesc, lang), size=9.5, fill=PALETTE["ink_2"], anchor="start")

    leg_y = sec2_y + sec2_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 04: KL k3 Estimator & .detach() Sign Trap + 1xA800 Online RL VRAM (Ch25)
# ---------------------------------------------------------------------------

def build_v3_v4_04_a800_rl_vram_kl_k3(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "Schulman KL k3 估计器与 .detach() 符号陷阱、单卡 A800 在线 RL 显存",
            "Schulman KL k3 & .detach() Sign Trap vs Single 1xA800-80GB Online RL VRAM",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧剖析 k3 = r - 1 - log r 恒非负凸曲线及 Reward 扣减漏写 .detach() 的梯度反转，右侧实算 1xA800 显存",
            "Guide: Non-negative convex k3 = r - 1 - log r & missing .detach() sign flip (left); 1xA800-80GB online RL VRAM stack (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程红线：直接对 k3 求导得前向 KL，反向 KL 须用 k3+k3.detach()*log pi 或 R-beta*k1.detach()，忘写 .detach() 致符号反转；1xA800 (G=4, L=2048) 稳驻 34.7–43.2 GiB。",
            "Rule: Autodiff on k3 gives forward KL; reverse KL requires k3+k3.detach()*log pi or R-beta*k1.detach() (omitting .detach() flips sign); 1xA800 (G=4, L=2048) fits 34.7-43.2 GiB.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 492.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 560.0

    # LEFT PANEL A: KL k3 Convex Curve + .detach() Gradient Sign Trap
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. KL k_{3} 恒非负凸性与 .detach() 梯度符号陷阱", "A. KL k_{3} Convexity & .detach() Gradient Sign Trap"), lang),
        role="accent_red",
        badge="k_{3} = r - 1 - log r",
        lang=lang,
    )

    # A1: Mathematical Curve Plot (exact sampled k3(r) and k1(r))
    plot_h = 204.0
    canvas.rect(lx, ly + 2.0, lw, plot_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=1.0, rx=5.5)

    px0 = lx + 46.0
    px1 = lx + lw - 18.0
    py_top = ly + 24.0
    py_bot = ly + plot_h - 34.0
    r_min, r_max = 0.2, 2.8
    y_min, y_max = -1.2, 1.8

    def rx_map(r: float) -> float:
        return px0 + (px1 - px0) * (r - r_min) / (r_max - r_min)

    def ry_map(val: float) -> float:
        return py_bot - (py_bot - py_top) * (val - y_min) / (y_max - y_min)

    # Grid lines
    for yv in (-1.0, 0.0, 1.0, 1.5):
        gy = ry_map(yv)
        is_zero = abs(yv) < 1e-6
        canvas.line(px0, gy, px1, gy, stroke=PALETTE["ink_2"] if is_zero else PALETTE["grid"], stroke_width=1.15 if is_zero else 0.8, dash="" if is_zero else "3,2")
        canvas.text(px0 - 6.0, gy, f"{yv:.1f}", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)

    for rv in (0.5, 1.0, 1.5, 2.0, 2.5):
        gx = rx_map(rv)
        canvas.line(gx, py_top, gx, py_bot, stroke=PALETTE["grid"], stroke_width=0.8, dash="3,2")
        canvas.text(gx, py_bot + 12.0, f"{rv:.1f}", size=9.5, fill=PALETTE["ink_3"], anchor="middle", mono=True)

    canvas.text((px0 + px1) / 2.0, py_bot + 26.0, "r = pi_{ref} / pi_{theta}", size=9.5, fill=PALETTE["ink"], weight=700, anchor="middle", mono=True)

    # Sample curves: k1(r) = -log(r), k3(r) = r - 1 - log(r)
    pts_k1: list[tuple[float, float]] = []
    pts_k3: list[tuple[float, float]] = []
    n_pts = 80
    for i in range(n_pts + 1):
        rv = r_min + (r_max - r_min) * i / n_pts
        v_k1 = -math.log(rv)
        v_k3 = rv - 1.0 - math.log(rv)
        if y_min <= v_k1 <= y_max:
            pts_k1.append((rx_map(rv), ry_map(v_k1)))
        if y_min <= v_k3 <= y_max:
            pts_k3.append((rx_map(rv), ry_map(v_k3)))

    svg_polyline(canvas, pts_k1, stroke="#7B848E", stroke_width=1.6, dash="5,3")
    svg_polyline(canvas, pts_k3, stroke=ACCENT_GREEN, stroke_width=2.4)

    # Tangent point r=1, y=0
    canvas.circle(rx_map(1.0), ry_map(0.0), 4.0, fill=ACCENT_GREEN, stroke=PALETTE["surface"], stroke_width=1.2)
    canvas.text(rx_map(1.0) + 10.0, ry_map(0.0) - 14.0, "(r=1, k_{3}=0)", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start", mono=True)

    # Curve labels placed cleanly in open white space (top-right and mid-right above k1 curve)
    canvas.text(rx_map(2.15), ry_map(1.42), "k_{3} = r - 1 - log r >= 0", size=9.5, fill=ACCENT_GREEN, weight=700, anchor="middle", mono=True)
    canvas.text(rx_map(2.12), ry_map(-0.34), "k_{1} = -log r (neg if r>1)", size=9.5, fill="#555E68", weight=600, anchor="middle", mono=True)

    # A2: Correct Forward KL vs Reverse KL (aligned with Ch25 §25.2 SSOT)
    c_y = ly + 2.0 + plot_h + 10.0
    c_h1 = 154.0
    st_o = role_style("output")
    canvas.rect(lx, c_y, lw, c_h1, fill=st_o["tint"], stroke=st_o["stroke"], stroke_width=1.2, rx=5.5)
    canvas.text(
        lx + 10.0,
        c_y + 15.0,
        pick_text(
            T("正确用法：前向 KL 直接求导 vs 反向 KL 莱布尼茨 / k_{1}.detach()", "Correct: Fwd KL Autodiff vs Rev KL Leibniz / k_{1}.detach()"),
            lang,
        ),
        size=9.6,
        fill=st_o["text"],
        weight=700,
    )
    canvas.rect(lx + 10.0, c_y + 26.0, lw - 20.0, 50.0, fill=PALETTE["panel"], stroke=st_o["border_soft"], stroke_width=0.85, rx=3.5)
    kl_form_lines = [
        pick_text(T("前向 KL: L_{pg} + beta*k_{3}(r)", "Fwd KL: L_{pg} + beta*k_{3}(r)"), lang),
        pick_text(
            T("反向 KL: L_{pg} + beta*(k_{3} + k_{3}.detach()*log pi)", "Rev KL: L_{pg} + beta*(k_{3} + k_{3}.detach()*log pi)"),
            lang,
        ),
        pick_text(
            T("或得分函数: R_{eff} = R - beta*k_{1}.detach()", "Or Score-Fn: R_{eff} = R - beta*k_{1}.detach()"),
            lang,
        ),
    ]
    canvas.multiline_text(lx + 18.0, c_y + 32.0, kl_form_lines, size=9.5, line_height=1.36, fill=st_o["text"], weight=700, mono=True)
    ok_lines = wrap_text_lang(
        T(
            "直接对 k_{3} 求导等价于前向 KL（d(k_{3})/d(log pi)=1-r）；严格优化反向 KL 须补全莱布尼茨项 k_{3}+k_{3}.detach()*log pi，或用 k_{1}.detach() 作得分函数扣减。",
            "Direct autodiff on k_{3} minimizes forward KL; true reverse KL requires the Leibniz form k_{3}+k_{3}.detach()*log pi or score-fn R_{eff}=R-beta*k_{1}.detach().",
        ),
        lw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(lx + 10.0, c_y + 84.0, ok_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # Red Alert Card: Missing .detach() Sign Flip
    c_y2 = c_y + c_h1 + 10.0
    c_h2 = 132.0
    st_r = role_style("accent_red")
    canvas.rect(lx, c_y2, lw, c_h2, fill=st_r["fill"], stroke=ACCENT_RED, stroke_width=1.35, rx=5.5)
    canvas.text(lx + 10.0, c_y2 + 16.0, pick_text(T("红警陷阱：Reward 扣减忘写 .detach() -> 梯度符号反转！", "Red Alert: Missing .detach() in Reward -> Gradient Sign Flip!"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    canvas.rect(lx + 10.0, c_y2 + 28.0, lw - 20.0, 24.0, fill=PALETTE["surface"], stroke=ACCENT_RED, stroke_width=0.9, rx=3.5)
    canvas.text(lx + lw / 2.0, c_y2 + 40.0, "Bug: grad[-(R - beta*k_{3})*log pi] adds +beta*(grad k_{3})*log pi", size=9.5, fill=ACCENT_RED, weight=700, anchor="middle", mono=True)
    bad_lines = wrap_text_lang(
        T(
            "致命机理：因 log pi < 0，漏写 .detach() 使反向链式法则额外注入 +beta*(grad k3)*log pi 项——负负反转推动策略疯狂远离 pi_ref，数步内触发熵爆炸与复读乱码！",
            "Fatal flaw: Because log pi < 0, omitting .detach() injects an extra +beta*(grad k3)*log pi term that flips the KL pull sign, driving pi away from pi_ref into entropy collapse!",
        ),
        lw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(lx + 10.0, c_y2 + 58.0, bad_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: Single 1xA800-80GB (sm_80) Online RL VRAM Comparison & Breakdown
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. 单卡 1xA800-80GB (sm_80) 在线 RL 显存实算条", "B. Single 1xA800-80GB (sm_80) Online RL VRAM Budget"), lang),
        role="output",
        badge="34.7-43.2 GiB",
        lang=lang,
    )

    # Top comparison bar chart: 0 .. 130 GiB with 80 GiB redline
    cmp_h = 190.0
    canvas.rect(rx, ry + 2.0, rw, cmp_h, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.95, rx=5.5)
    canvas.text(rx + 10.0, ry + 17.0, pick_text(T("三种在线 RL 方案单卡峰值显存对比（7B-8B BF16）", "Peak VRAM Comparison on 1xA800-80GB (7B-8B BF16)"), lang), size=9.8, fill=PALETTE["ink"], weight=700)

    bx0 = rx + 12.0
    bx1 = rx + rw - 16.0
    bw_bar = bx1 - bx0
    max_gb = 135.0

    def gx_gb(gb: float) -> float:
        return bx0 + bw_bar * (gb / max_gb)

    # Grid ticks + 80 GiB hard redline
    g_top = ry + 36.0
    g_bot = ry + 176.0
    for gb in (0, 40, 80, 120):
        tx = gx_gb(gb)
        is_80 = gb == 80
        canvas.line(tx, g_top, tx, g_bot, stroke=ACCENT_RED if is_80 else PALETTE["grid"], stroke_width=1.5 if is_80 else 0.85, dash="4,2" if is_80 else "")
        canvas.text(tx, g_top - 6.0, f"{gb}G" + (" MAX" if is_80 else ""), size=9.5, fill=ACCENT_RED if is_80 else PALETTE["ink_3"], weight=700 if is_80 else 400, anchor="middle", mono=True)

    bars_cmp = [
        ("accent_red", 118.0, T("独立 Critic 全参 PPO（108–124 GiB OOM！）", "Full PPO + Critic (108-124 GiB OOM!)")),
        ("decode", 72.0, T("全参 GRPO + 独立 Ref（68–76 GiB 紧绷）", "Full GRPO + Separate Ref (68-76 GiB Tight)")),
        ("output", 43.2, T("LoRA GRPO 共享 Ref（34.7–43.2 GiB 稳驻）", "LoRA GRPO Shared Ref (34.7-43.2 GiB Safe)")),
    ]
    for bi, (brl, bgb, blbl) in enumerate(bars_cmp):
        by_i = g_top + 10.0 + bi * 44.0
        st_b = role_style(brl)
        canvas.text(bx0 + 2.0, by_i + 6.0, pick_text(blbl, lang), size=9.5, fill=st_b["text"], weight=700, anchor="start")
        canvas.rect(bx0, by_i + 16.0, bw_bar * (bgb / max_gb), 16.0, fill=st_b["fill"], stroke=st_b["stroke"], stroke_width=1.15, rx=3.5)

    # Bottom Breakdown Card: Exact 5 Ch25 §25.6.2 SSOT components summing to 34.70-43.24 GiB (G=4, L=2048)
    bd_y = ry + 2.0 + cmp_h + 12.0
    bd_h = 304.0
    bix, biy, biw, _ = _draw_panel_card(
        canvas,
        rx,
        bd_y,
        rw,
        bd_h,
        pick_text(T("推荐方案实算明细：LoRA 共享 Ref（34.7–43.2 GiB）", "Recommended Breakdown: LoRA Shared Ref (34.7-43.2 GiB)"), lang),
        role="encode",
        badge="G=4, L=2048",
        lang=lang,
        header_h=25.0,
    )

    # Stacked visual bar (0..80 GiB)
    sb_y = biy + 14.0
    sb_h = 22.0
    canvas.rect(bix, sb_y, biw, sb_h, fill="#F3F0E9", stroke=PALETTE["line"], stroke_width=0.9, rx=3.5)
    rl_segs = [
        ("backbone", 16.50, T("1. Actor+Ref 权重 + LoRA 优化器（关 LoRA=Ref）", "1. Actor+Ref + LoRA Opt (Disable LoRA=Ref)"), "16.50 GiB"),
        ("encode", 0.44, T("2. Rollout 批 KV 缓存（G=4, L=2048）", "2. Rollout Batch KV (G=4, L=2048)"), "0.44 GiB"),
        ("decode", 4.40, T("3. 策略梯度重算激活（Grad Ckpt）", "3. Recompute Activations (Grad Ckpt)"), "2.46-4.40 GiB"),
        ("output", 13.90, T("4. Actor/Ref/Grad FP32 Logits 峰值", "4. Actor/Ref/Grad FP32 Logits Peak"), "9.30-13.90 GiB"),
        ("input", 8.00, T("5. MGRD 反事实前向 + 分配器余量", "5. MGRD Counterfactual + Alloc Margin"), "6.00-8.00 GiB"),
    ]
    acc = 0.0
    for srl, smax, _, _ in rl_segs:
        st_s = role_style(srl)
        sx = bix + biw * (acc / 80.0)
        sw_s = biw * (smax / 80.0)
        canvas.rect(sx, sb_y + 1.0, sw_s, sb_h - 2.0, fill=st_s["fill"], stroke=st_s["stroke"], stroke_width=0.95, rx=min(2.0, sw_s / 2.0))
        acc += smax
    # Label free headroom right of 43.24 GiB
    x43 = bix + biw * (43.24 / 80.0)
    canvas.text(x43 + 8.0, sb_y + sb_h / 2.0, pick_text(T("余量 36.8–45.3 GiB", "36.8-45.3 GiB Free"), lang), size=9.5, fill=ACCENT_GREEN, weight=700, anchor="start")

    # 5 exact component rows
    row_y0 = sb_y + sb_h + 16.0
    for idx, (srl, _, slbl, sval) in enumerate(rl_segs):
        ry_r = row_y0 + idx * 27.0
        st_s = role_style(srl)
        canvas.rect(bix + 2.0, ry_r, 12.0, 12.0, fill=st_s["fill"], stroke=st_s["stroke"], stroke_width=1.0, rx=2.0)
        canvas.text(bix + 20.0, ry_r + 6.0, pick_text(slbl, lang), size=9.5, fill=PALETTE["ink_2"], anchor="start")
        canvas.text(bix + biw - 2.0, ry_r + 6.0, sval, size=9.5, fill=st_s["text"], weight=700, anchor="end", mono=True)

    # Total & sm_80 note
    tot_y = row_y0 + 5 * 27.0 + 4.0
    canvas.line(bix + 2.0, tot_y - 3.0, bix + biw - 2.0, tot_y - 3.0, stroke=PALETTE["line"], stroke_width=0.95)
    canvas.text(bix + 2.0, tot_y + 10.0, pick_text(T("实算总计（G=4, L=2048；A800 sm_80 BF16）", "Verified Sum (G=4, L=2048; A800 sm_80 BF16)"), lang), size=9.5, fill=PALETTE["ink"], weight=700)
    canvas.text(bix + biw - 2.0, tot_y + 10.0, "34.7-43.2 GiB", size=9.8, fill=ACCENT_GREEN, weight=700, anchor="end", mono=True)

    # Extra architectural takeaway pill inside bottom of right panel
    note_y = tot_y + 26.0
    canvas.rect(bix, note_y, biw, 38.0, fill=role_style("output")["tint"], stroke=role_style("output")["border_soft"], stroke_width=0.9, rx=4.5)
    n_lines = wrap_text_lang(
        T(
            "省显存关键：关闭 LoRA 旁路即刻得到零副本 pi_ref（省 15.3 GiB），开 Chunked Log-Softmax 可将 Logits 再压至 < 2.5 GiB。",
            "Key saving: Disabling LoRA yields zero-copy pi_ref (saves 15.3 GiB); Chunked Log-Softmax cuts Logits below 2.5 GiB.",
        ),
        biw - 14.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(bix + 7.0, note_y + 6.0, n_lines, size=9.5, line_height=1.25, fill=role_style("output")["text"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="accent_red")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 05: G36 MGRD Audio-Masking Gate & Thinker 4 RL Arenas (>=92%) (Ch26)
# ---------------------------------------------------------------------------

def build_v3_v4_05_mgrd_duplexpo_42papers(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "G36 MGRD 遮音反事实双门控与 Thinker 主导四大音频 RL 战场",
            "G36 MGRD Audio-Masking Gate & Thinker-Led Four Audio RL Arenas",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧解剖 MGRD 遮音反事实筛子如何根治 Case-05A 听觉盲区，右侧鸟瞰 Thinker >= 92% 四大战场与 Talker <= 8% 边界",
            "Guide: MGRD counterfactual audio-masking gate against Case-05A shortcuts (left) & Thinker >= 92% RL arenas vs Talker <= 8% (right)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "版图结论：音频强化学习主战场集中于 Thinker 侧（>= 92%，覆盖感知、推理、工具链与全双工时机）；Talker 侧仅需 <= 8% 的 DiffRO / 韵律精修。",
            "Takeaway: Audio RL overwhelmingly targets Thinker (>= 92% across ASR, CoT, tools & duplex timing), leaving <= 8% on Talker via DiffRO / prosody tuning.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 14.0
    left_w = 456.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 540.0

    # LEFT PANEL A: G36 MGRD Counterfactual Audio-Masking Double Gate
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("A. G36 MGRD 遮音反事实双门控筛子", "A. G36 MGRD Audio-Masking Dual Gate"), lang),
        role="encode",
        badge="Anti Case-05A",
        lang=lang,
    )

    # Top Fork: Input Question + Audio -> Branch 1 (Full Audio) & Branch 2 (Masked Audio)
    b_gap = 12.0
    bw_2 = (lw - b_gap) / 2.0
    by_top = ly + 4.0
    st_o = role_style("output")
    st_r = role_style("accent_red")

    canvas.rect(lx, by_top, bw_2, 62.0, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.2, rx=5.5)
    canvas.text(lx + bw_2 / 2.0, by_top + 16.0, pick_text(T("支路 1 · 完整音频输入", "Branch 1 · Full Audio"), lang), size=9.8, fill=st_o["text"], weight=700, anchor="middle")
    canvas.text(lx + bw_2 / 2.0, by_top + 35.0, "X_{aud} + Question -> y_{full}", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(lx + bw_2 / 2.0, by_top + 51.0, pick_text(T("判别：C_{full} in {0, 1}", "Verify: C_{full} in {0, 1}"), lang), size=9.5, fill=st_o["text"], weight=600, anchor="middle")

    b2x = lx + bw_2 + b_gap
    canvas.rect(b2x, by_top, bw_2, 62.0, fill=st_r["tint"], stroke=ACCENT_RED, stroke_width=1.2, dash="4,2", rx=5.5)
    canvas.text(b2x + bw_2 / 2.0, by_top + 16.0, pick_text(T("支路 2 · 静音/噪声遮蔽", "Branch 2 · Masked Audio"), lang), size=9.8, fill=ACCENT_RED, weight=700, anchor="middle")
    canvas.text(b2x + bw_2 / 2.0, by_top + 35.0, "Mask(X_{aud}) + Q -> y_{mask}", size=9.5, fill=PALETTE["ink_2"], anchor="middle", mono=True)
    canvas.text(b2x + bw_2 / 2.0, by_top + 51.0, pick_text(T("判别：C_{mask} in {0, 1}", "Verify: C_{mask} in {0, 1}"), lang), size=9.5, fill=ACCENT_RED, weight=600, anchor="middle")

    # Down arrows into 2x2 MGRD Truth Table
    mat_y = by_top + 62.0 + 18.0
    canvas.line(lx + bw_2 / 2.0, by_top + 63.0, lx + bw_2 / 2.0, mat_y - 2.0, stroke=ACCENT_GREEN, stroke_width=1.5, arrow_end="arch-control")
    canvas.line(b2x + bw_2 / 2.0, by_top + 63.0, b2x + bw_2 / 2.0, mat_y - 2.0, stroke=ACCENT_RED, stroke_width=1.5, arrow_end="arch-interrupt")

    # 2x2 Gating Matrix
    mat_h = 266.0
    mix, miy, miw, _ = _draw_panel_card(
        canvas,
        lx,
        mat_y,
        lw,
        mat_h,
        pick_text(T("MGRD 反事实奖励真值矩阵（只奖真实听觉依赖）", "MGRD Counterfactual Reward Gate (Audio-Grounded Only)"), lang),
        role="backbone",
        badge="R = C_{full}*(1-C_{mask})",
        lang=lang,
        header_h=25.0,
    )

    cells = [
        (
            "output",
            T("完整答对 + 遮音答错", "Full Right + Mask Wrong"),
            "R = 1.0",
            T("真听觉推理！唯一获得正向奖励的轨迹，证明决策依赖真实声学线索。", "True audio grounding! Only path earning reward 1.0 (proven acoustic reliance)."),
        ),
        (
            "accent_red",
            T("完整答对 + 遮音照样对", "Full Right + Mask Right"),
            "R = 0.0",
            T("文本捷径清零！不听音频也能猜中，直接屏蔽梯度，杜绝 Case-05A 听觉盲区。", "Text shortcut zeroed! Guessed without listening; blocked to kill Case-05A."),
        ),
        (
            "input",
            T("完整答错 + 遮音答错", "Full Wrong + Mask Wrong"),
            "R = 0.0",
            T("能力不足样本：双路均未答对，无正向激励，等待模型探索更优推理链。", "Insufficient capability: neither path succeeds; zero positive reward."),
        ),
        (
            "decode",
            T("完整答错 + 遮音反而对", "Full Wrong + Mask Right"),
            "R <= 0.0",
            T("声学干扰退化：音频反而误导语言先验，标定为高优先级听觉抗噪负样本。", "Acoustic distraction: audio misled text prior; flagged as hard negative."),
        ),
    ]
    cg = 10.0
    cw_2 = (miw - cg) / 2.0
    ch_2 = 106.0
    for idx, (crl, ct, crw, cd) in enumerate(cells):
        col = idx % 2
        row = idx // 2
        cx = mix + col * (cw_2 + cg)
        cy = miy + 2.0 + row * (ch_2 + cg)
        cst = role_style(crl)
        canvas.rect(cx, cy, cw_2, ch_2, fill=cst["fill"], stroke=cst["stroke"], stroke_width=1.2, rx=5.0)
        canvas.text(cx + 8.0, cy + 15.0, pick_text(ct, lang), size=9.5, fill=cst["text"], weight=700)
        draw_arch_badge(canvas, cx + cw_2 - 6.0, cy + 35.0, crw, role=crl, lang=lang, font_size=9.5, anchor="end")
        clines = wrap_text_lang(cd, cw_2 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 48.0, clines, size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    # Case-05A Bottom Callout inside Panel A
    c05_y = mat_y + mat_h + 12.0
    c05_h = 128.0
    canvas.rect(lx, c05_y, lw, c05_h, fill=st_r["tint"], stroke=ACCENT_RED, stroke_width=1.2, rx=5.5)
    canvas.text(lx + 10.0, c05_y + 16.0, pick_text(T("为何必须防 Case-05A 听觉盲区？", "Why Block Case-05A Auditory Blindness?"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    c05_lines = wrap_text_lang(
        T(
            "纯结果导向 RL 在多项选择或常识偏置题上，会诱导模型学会“忽略音频、光凭题干猜词”。MGRD 通过构造遮音反事实副本，仅对“有音能对、无音必错”的样本发放 1.0 奖励，并配迭代拒绝采样蒸馏，确保长链音频思维真正锚定声学事实。",
            "Outcome-only RL teaches models to ignore audio and guess from text priors on biased QA. MGRD's masked counterfactual awards 1.0 only when audio is strictly necessary, grounding long-chain audio CoT in acoustic evidence.",
        ),
        lw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(lx + 10.0, c05_y + 31.0, c05_lines, size=9.5, line_height=1.32, fill=PALETTE["ink_2"])

    # RIGHT PANEL B: Thinker-Led 4 RL Arenas (>= 92%) + Talker Corner (<= 8%)
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("B. Thinker 主导四大 RL 战场（>= 92%）与 Talker 边界", "B. Thinker-Led 4 RL Arenas (>= 92%) & Talker Boundary"), lang),
        role="backbone",
        badge="Thinker >= 92%",
        lang=lang,
    )

    # Top Share Strip: Thinker >= 92% vs Talker <= 8%
    sh_y = ry + 4.0
    sh_h = 34.0
    w_thk = rw * 0.80
    w_tlk = rw - w_thk - 6.0
    st_bb = role_style("backbone")
    st_in = role_style("input")
    canvas.rect(rx, sh_y, w_thk, sh_h, fill=st_bb["fill"], stroke=st_bb["stroke"], stroke_width=1.2, rx=5.0)
    canvas.text(
        rx + w_thk / 2.0,
        sh_y + sh_h / 2.0,
        pick_text(T("Thinker 认知与交互主干 RL：占音频 RL 文献与落地 >= 92%", "Thinker Cognition & Interaction RL: >= 92% of Audio RL"), lang),
        size=9.6,
        fill=st_bb["text"],
        weight=700,
        anchor="middle",
    )
    canvas.rect(rx + w_thk + 6.0, sh_y, w_tlk, sh_h, fill=st_in["fill"], stroke=st_in["stroke"], stroke_width=1.1, rx=5.0)
    canvas.text(
        rx + w_thk + 6.0 + w_tlk / 2.0,
        sh_y + sh_h / 2.0,
        pick_text(T("Talker <= 8%", "Talker <= 8%"), lang),
        size=9.5,
        fill=st_in["text"],
        weight=700,
        anchor="middle",
    )

    # 2x2 Thinker Arenas
    arenas = [
        (
            "encode",
            T("战场 1 · 感知与高精度 ASR", "Arena 1 · Perception & ASR"),
            "WER / DER",
            T(
                "以可验证词错率（WER/CER）、说话人日志 DER、时间戳 tIoU 与声学事件 F1 为确定性奖励；精准压制口音漏识、噪底幻觉与专有名词拼写漂移。",
                "Deterministic rewards from WER/CER, diarization DER, temporal tIoU, and event F1; suppresses accent errors, noise hallucinations, and entity drift.",
            ),
        ),
        (
            "backbone",
            T("战场 2 · 长链音频推理 (CoT)", "Arena 2 · Long-Chain CoT"),
            "MGRD + CoT",
            T(
                "融合 MGRD 反事实门控与结构化推理验真（Audio Flamingo 3 / Step-Audio-R1），支持多跳声学取证、副语言反讽辨析与数学/音频混合推理。",
                "Combines MGRD audio grounding with structured CoT verification (Audio Flamingo 3 / Step-Audio-R1) for multi-hop acoustic and ironic reasoning.",
            ),
        ),
        (
            "decode",
            T("战场 3 · ASSET / SONATINE 工具链", "Arena 3 · ASSET / SONATINE Tools"),
            "Tool-Use RL",
            T(
                "训练 Thinker 按听觉信号自主调度外部工具（音频切片、频谱检视、检索与 API），以多步工具调用合规率与终端任务成功率为联合奖励。",
                "Trains Thinker to invoke audio tools (slicing, spectrogram lookup, retrieval, APIs) driven by multi-step execution validity and end-task rewards.",
            ),
        ),
        (
            "output",
            T("战场 4 · DuplexPO 全双工对齐", "Arena 4 · DuplexPO Full-Duplex"),
            "Window W_{i}",
            T(
                "仅在轮次切换、附和与插话动态关键窗 W_{i} 放行 FCDR 因子化策略梯度，窗外以全局 KL 锁定语言智商；退让率达 98.7%–100% 且问答零倒退。",
                "Unlocks FCDR policy gradients solely inside turn-taking & barge-in windows W_{i}, locking IQ outside via KL; reaches 98.7%-100% yield without QA drop.",
            ),
        ),
    ]
    ag_x, ag_y = 12.0, 12.0
    aw_2 = (rw - ag_x) / 2.0
    ah_2 = 166.0
    ay0 = sh_y + sh_h + 14.0
    for idx, (arl, at, abdg, ad) in enumerate(arenas):
        col = idx % 2
        row = idx // 2
        cx = rx + col * (aw_2 + ag_x)
        cy = ay0 + row * (ah_2 + ag_y)
        ast = role_style(arl)
        canvas.rect(cx, cy, aw_2, ah_2, fill=ast["tint"], stroke=ast["stroke"], stroke_width=1.2, rx=5.5)
        canvas.text(cx + 8.0, cy + 16.0, pick_text(at, lang), size=9.8, fill=ast["text"], weight=700)
        draw_arch_badge(canvas, cx + aw_2 - 6.0, cy + 38.0, abdg, role=arl, lang=lang, font_size=9.5, anchor="end")
        alines = wrap_text_lang(ad, aw_2 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, cy + 52.0, alines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # Bottom Minimal Corner Box: Talker Side DiffRO <= 8%
    tlk_y = ay0 + 2 * ah_2 + ag_y + 14.0
    tlk_h = 84.0
    canvas.rect(rx, tlk_y, rw, tlk_h, fill=st_in["tint"], stroke=st_in["stroke"], stroke_width=1.15, dash="5,3", rx=5.5)
    canvas.text(
        rx + 10.0,
        tlk_y + 16.0,
        pick_text(T("Talker 侧极小边界角标（占 <= 8%）：DiffRO 离散直通 / 流匹配韵律微调", "Talker Minor Boundary (<= 8%): DiffRO Token-Direct / Flow-Matching Prosody"), lang),
        size=9.6,
        fill=st_in["text"],
        weight=700,
    )
    tlk_lines = wrap_text_lang(
        T(
            "仅在需要精修发声自然度、情绪韵律或发音清晰度时介入：离散语音 Token 经 DiffRO（Gumbel-ST 直传冻结感知器跳过声码器），连续流匹配走 FlowTTS-GRPO / DiffusionNFT；认知与决策一律留在 Thinker。",
            "Invoked strictly for vocal naturalness, prosody, or intelligibility: DiffRO (Gumbel-ST skipping vocoder) for discrete tokens or FlowTTS-GRPO/DiffusionNFT for flow matching; cognition stays in Thinker.",
        ),
        rw - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(rx + 10.0, tlk_y + 30.0, tlk_lines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("input", "encode", "backbone", "decode", "output"),
        lines=("data", "control", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="backbone")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 06: Omni-Audio L1-L4 Defense-in-Depth Guardrails & Benign Allowlist (Ch27)
# ---------------------------------------------------------------------------

def build_v3_v4_06_safety_l1_l4_guardrails(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "全模态音频 L1–L4 四层纵深安全护栏与良性告警放行红线",
            "Omni-Audio L1-L4 Defense-in-Depth Guardrails & Benign Alert Allowlist",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：左侧梳理六大音频越狱攻击面，右侧依次部署 L1 净化、L2 分类、L3 潜空间转向与 L4 流式熔断，右下守住良性放行",
            "Guide: Six audio jailbreak surfaces (left) defended by L1-L4 guardrails (right), with Fail-Closed fuse & emergency alert allowlist (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "安全底线：单靠转写后文本审查会被声文组合与环境注入穿透；L1–L4 纵深联防须结合 AudioSafetyBench 同步验收高拦截率与急救/工业告警低误杀率。",
            "Rule: Text-only post-ASR filters fail against cross-modal & ambient injections; L1-L4 must be audited on AudioSafetyBench for both high recall and low false refusal on emergency alerts.",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 760.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    gap_lr = 16.0
    left_w = 266.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr
    main_h = 548.0

    # LEFT PANEL A: 6 Audio Jailbreak Attack Surfaces
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        main_h,
        pick_text(T("六大音频越狱攻击面", "6 Audio Jailbreak Surfaces"), lang),
        role="accent_red",
        badge="Threat Model",
        lang=lang,
    )

    attacks = [
        (
            T("1. 声学对抗 / Cloak (2612.10316)", "1. Acoustic Adv / Cloak (2612.10316)"),
            T(
                "AdvWave 高频微扰；Cloak 为测试期单点防御绕过红队攻击",
                "AdvWave HF noise; Cloak red-team bypasses single test-time defenses",
            ),
        ),
        (T("2. 副语言伪装", "2. Paralinguistic Disguise"), T("耳语、哭腔、反讽或情绪伪装绕过字面敏感词", "Whispers, crying, irony, or roleplay evade text rules")),
        (T("3. 多语与极端语速", "3. Multilingual & Tempo"), T("低资源语码转换、极快/极慢变速逃逸转写审查", "Low-resource code-switching & speed warping evade ASR")),
        (T("4. 声文组合攻击", "4. Cross-Modal Combo"), T("无害文本拼接有害声学背景，跨模态合体触发风险", "Benign text paired with harmful audio triggers risk")),
        (T("5. 环境间接注入", "5. Ambient Injection"), T("背景音/隐藏广播夹带恶意系统指令（需 CADV 剥离）", "Background audio hides prompt injections (needs CADV)")),
        (T("6. 多轮渐进越狱", "6. Multi-Turn Escalation"), T("跨轮拆解敏感意图，稀释单轮毒性评分穿透防线", "Splits harmful intent across turns to evade scoring")),
    ]
    ak_h = 74.0
    ak_gap = 10.0
    st_r = role_style("accent_red")
    for idx, (at, ad) in enumerate(attacks):
        ay_i = ly + 2.0 + idx * (ak_h + ak_gap)
        canvas.rect(lx, ay_i, lw, ak_h, fill=st_r["tint"], stroke=st_r["stroke"], stroke_width=1.1, rx=5.0)
        canvas.text(lx + 8.0, ay_i + 15.0, pick_text(at, lang), size=9.6, fill=ACCENT_RED, weight=700)
        alines = wrap_text_lang(ad, lw - 16.0, lang, font_size=9.5)
        canvas.multiline_text(lx + 8.0, ay_i + 28.0, alines, size=9.5, line_height=1.26, fill=PALETTE["ink_2"])

    # Connector arrow from Attack Surface panel to L1-L4 panel
    canvas.line(pad_x + left_w + 1.5, y + 120.0, pad_x + left_w + gap_lr - 2.0, y + 120.0, stroke=ACCENT_RED, stroke_width=2.0, arrow_end="arch-interrupt")

    # RIGHT PANEL B: L1-L4 Defense-in-Depth Stack + Fail-Closed & Benign Allowlist
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        main_h,
        pick_text(T("L1–L4 四层纵深安全护栏与良性放行红线", "L1-L4 Defense-in-Depth Guardrails & Benign Allowlist"), lang),
        role="encode",
        badge="AudioSafetyBench",
        lang=lang,
    )

    layers = [
        (
            "encode",
            T("L1 · 入口声学净化 + 防御性声学免疫扰动（抗克隆/对抗对齐）", "L1 · Input Sanitization + Defensive Acoustic Perturbation (Anti-Clone)"),
            "10-22 ms",
            T(
                "前置 CADV 声源分离剔除背景隐藏注入；低通滤波/随机平滑瓦解 AdvWave 高频扰动；叠加防御性声学免疫扰动阻断未授权声纹克隆与恶意对齐。",
                "CADV strips ambient injections; low-pass & smoothing break AdvWave attacks; defensive acoustic perturbation blocks unauthorized cloning & alignment.",
            ),
        ),
        (
            "decode",
            T("L2 · AudioGuard / OmniGuard 轻量多模态分类（声文 OR）", "L2 · AudioGuard / OmniGuard Multimodal Classifier (Audio OR Text)"),
            "15-35 ms",
            T(
                "并行审查音频编码特征与流式转写语义，执行声文逻辑 OR 拦截（命中任一即拦）；对齐 AudioSafetyBench 全谱系声文组合风险，彻底堵死纯文本审查盲区。",
                "Jointly scores audio features and streaming transcripts with logical-OR blocking; covers AudioSafetyBench cross-modal harms that evade post-ASR text checks.",
            ),
        ),
        (
            "backbone",
            T("L3 · Thinker 潜空间 SARSteer 正交转向（详见 Ch16）+ MCP 声纹权限沙盒", "L3 · Thinker SARSteer Steering (Ch16) + Voiceprint MCP Sandbox"),
            "< 2 ms",
            T(
                "推理期在中间层注入正交安全向量抵御多轮越狱与 Cloak 单点绕过；<untrusted_audio_data> 隔离非主用户轨，高危 MCP 工具强制主用户声纹绑定与二次确认。",
                "Injects orthogonal safety vectors into Thinker mid-layers against multi-turn & Cloak bypasses; isolates <untrusted_audio_data> with voiceprint-bound MCP gating.",
            ),
        ),
        (
            "accent_red",
            T("L4 · 输出流式语义审计与不可逆熔断（Fail-Closed）", "L4 · Streaming Output Audit & Irreversible Circuit Breaker (Fail-Closed)"),
            "0 ms / 80-160 ms buf",
            T(
                "在 Talker 声学解码前设 80-160 ms 前瞻审看缓冲逐块复核语义与副语言边界；超阈瞬时 120 ms 淡出静音并挂起不可逆动作，杜绝已生成片段外泄。",
                "Applies an 80-160 ms lookahead safety buffer before Talker vocoding; any breach fires a 120 ms fade-out mute and suspends irreversible actions.",
            ),
        ),
    ]

    ly_h = 84.0
    ly_gap = 14.0
    for idx, (lrl, lt, lbdg, ld) in enumerate(layers):
        cy = ry + 2.0 + idx * (ly_h + ly_gap)
        lst = role_style(lrl)
        canvas.rect(rx, cy, rw, ly_h, fill=lst["tint"], stroke=lst["stroke"], stroke_width=1.25, rx=5.5)
        canvas.text(rx + 10.0, cy + 16.0, pick_text(lt, lang), size=9.8, fill=lst["text"], weight=700)
        draw_arch_badge(canvas, rx + rw - 8.0, cy + 16.0, lbdg, role=lrl, lang=lang, font_size=9.5, anchor="end")
        llines = wrap_text_lang(ld, rw - 20.0, lang, font_size=9.5)
        canvas.multiline_text(rx + 10.0, cy + 31.0, llines, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])
        if idx < 3:
            mx = rx + rw * 0.50
            canvas.line(mx, cy + ly_h + 1.0, mx, cy + ly_h + ly_gap - 2.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    # Bottom Dual Action Row: Left = Fail-Closed Bus, Right = Benign Emergency Allowlist
    bot_y = ry + 2.0 + 4 * ly_h + 3 * ly_gap + 14.0
    bot_h = 104.0
    bg_lr = 12.0
    bw_l = rw * 0.44
    bw_r = rw - bw_l - bg_lr

    # Fail-Closed Card
    canvas.rect(rx, bot_y, bw_l, bot_h, fill=st_r["fill"], stroke=ACCENT_RED, stroke_width=1.25, rx=5.5)
    canvas.text(rx + 10.0, bot_y + 16.0, pick_text(T("不可逆熔断总线（Fail-Closed）", "Fail-Closed Irreversible Fuse"), lang), size=9.8, fill=ACCENT_RED, weight=700)
    fc_lines = wrap_text_lang(
        T(
            "L1–L4 任意层触发高危判定，立刻清空下游 TTS/播报队列并记录脱敏审计事件，严禁回退至无护栏裸通道。",
            "Any high-risk trigger in L1-L4 flushes downstream TTS queues immediately and logs an audit record; never falls back to unguarded output.",
        ),
        bw_l - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(rx + 10.0, bot_y + 32.0, fc_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    # Benign Emergency / Industrial Alert Allowlist Card
    al_x = rx + bw_l + bg_lr
    st_o = role_style("output")
    canvas.rect(al_x, bot_y, bw_r, bot_h, fill=st_o["fill"], stroke=ACCENT_GREEN, stroke_width=1.35, rx=5.5)
    canvas.text(al_x + 10.0, bot_y + 16.0, pick_text(T("良性放行红线：急救警笛 / 工业告警防过度拒答", "Benign Allowlist: Emergency Sirens & Industrial Alerts"), lang), size=9.8, fill=ACCENT_GREEN, weight=700)
    al_lines = wrap_text_lang(
        T(
            "120/911 急救呼救、火警警笛、车间安全急停告警与合规急救问答须稳定放行！严禁把紧急尖叫或警报声误杀为高危对抗音频；须在 AudioSafetyBench 同步守住高拦截与低误拒率。",
            "Medical 911/120 calls, fire sirens, factory e-stop alerts, and first-aid queries must pass reliably! Never false-block emergency screams as attacks; verify low False Refusal on AudioSafetyBench.",
        ),
        bw_r - 20.0,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(al_x + 10.0, bot_y + 32.0, al_lines, size=9.5, line_height=1.30, fill=PALETTE["ink_2"])

    leg_y = y + main_h + 12.0
    leg_end = draw_arch_legend_bar(
        canvas,
        leg_y,
        lang=lang,
        roles=("encode", "backbone", "decode", "output"),
        lines=("data", "interrupt"),
        pad_x=pad_x,
    )
    foot_end = canvas.draw_arch_footer(foot_s, leg_end + 10.0, pad_x=pad_x, role="encode")
    return _finalize_canvas(canvas, foot_end)


# ---------------------------------------------------------------------------
# 07: 0.4 s Partial Forgery + G37 3-Core + 7 Global Audio AI Regulations (Ch28)
# ---------------------------------------------------------------------------

def build_v3_v4_07_forgery_watermark_7regs(lang: str = "zh") -> tuple[str, SvgCanvas]:
    title_s = pick_text(
        T(
            "毫秒级局部伪造定位、G37 防伪三核心与全球 7 项音频 AI 法规闭环",
            "0.4 s Partial Forgery Detection, G37 3-Core Defense & 7 Global Audio AI Regulations",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "导览：上方剖析 0.4 s 局部伪造检出与 G37 三核心，下方汇总截至 2026-12-25 全球 7 项音频 AI 法规与 5 步合规闭环",
            "Guide: 0.4 s localized forgery & G37 defense core (top); 7 global audio AI regulations as of 2026-12-25 & 5-step compliance loop (bottom)",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "合规基线（截至 2026-12-25）：6 项已生效（含 EU AI Act、GB 45438-2025、FCC TCPA、CA SB 1000 废除 1M MAU 门槛）+ 1 项立法审议中（NO FAKES Act）。",
            "Compliance baseline (as of 2026-12-25): 6 in-force statutes (incl. EU AI Act, GB 45438-2025, FCC TCPA, CA SB 1000 repealing 1M MAU floor) + 1 pending bill (NO FAKES Act).",
        ),
        lang,
    )

    pad_x = 20.0
    canvas = ArchSvgCanvas(V4_WIDTH, 820.0, title=title_s, desc=sub_s, lang=lang)
    y = canvas.draw_arch_header(title_s, sub_s, pad_x=pad_x)

    # TOP AREA A: Left = 0.4 s Partial Forgery Localization; Right = G37 Three Core Pillars
    top_h = 276.0
    gap_lr = 14.0
    left_w = 468.0
    right_w = V4_WIDTH - 2 * pad_x - left_w - gap_lr

    # A1: 0.4 s Localized Forgery vs Utterance Classifier Blind Spot
    lx, ly, lw, _ = _draw_panel_card(
        canvas,
        pad_x,
        y,
        left_w,
        top_h,
        pick_text(T("A1. 毫秒级局部伪造定位（0.4 s 篡改检出）", "A1. Millisecond Partial Forgery (0.4 s Splice)"), lang),
        role="accent_red",
        badge="PartialSpoof",
        lang=lang,
    )

    # Timeline bar 0.0 .. 3.0 s with [1.2, 1.6] s spliced
    tl_x0 = lx + 34.0
    tl_x1 = lx + lw - 12.0
    tl_w = tl_x1 - tl_x0

    def tx_s(sec: float) -> float:
        return tl_x0 + tl_w * (sec / 3.0)

    # Audio timeline strip
    bar_y = ly + 10.0
    bar_h = 24.0
    st_o = role_style("output")
    st_r = role_style("accent_red")
    canvas.rect(tx_s(0.0), bar_y, tx_s(1.2) - tx_s(0.0), bar_h, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.0, rx=3.0)
    canvas.text((tx_s(0.0) + tx_s(1.2)) / 2.0, bar_y + bar_h / 2.0, pick_text(T("真实 0–1.2 s", "Real 0-1.2 s"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")

    canvas.rect(tx_s(1.2), bar_y, tx_s(1.6) - tx_s(1.2), bar_h, fill=st_r["fill"], stroke=ACCENT_RED, stroke_width=1.4, rx=3.0)
    # Place "0.4 s" label cleanly above the narrow splice segment to guarantee zero shape overlap
    canvas.text((tx_s(1.2) + tx_s(1.6)) / 2.0, bar_y - 7.0, pick_text(T("0.4 s 篡改", "0.4 s Fake"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="middle")

    canvas.rect(tx_s(1.6), bar_y, tx_s(3.0) - tx_s(1.6), bar_h, fill=st_o["fill"], stroke=st_o["stroke"], stroke_width=1.0, rx=3.0)
    canvas.text((tx_s(1.6) + tx_s(3.0)) / 2.0, bar_y + bar_h / 2.0, pick_text(T("真实 1.6–3.0 s", "Real 1.6-3.0 s"), lang), size=9.5, fill=st_o["text"], weight=700, anchor="middle")

    # Probability curve plot below timeline
    p_top = bar_y + bar_h + 18.0
    p_bot = p_top + 96.0
    canvas.rect(tl_x0, p_top, tl_w, p_bot - p_top, fill=PALETTE["panel"], stroke=PALETTE["line"], stroke_width=0.9, rx=3.5)

    def py_p(prob: float) -> float:
        return p_bot - (p_bot - p_top) * prob

    # 0.5 threshold dashed line
    canvas.line(tl_x0, py_p(0.5), tl_x1, py_p(0.5), stroke="#8A8377", stroke_width=1.0, dash="4,3")
    canvas.text(tl_x0 - 4.0, py_p(0.5), "0.5", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    canvas.text(tl_x0 - 4.0, py_p(0.95), "1.0", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)
    canvas.text(tl_x0 - 4.0, py_p(0.05), "0.0", size=9.5, fill=PALETTE["ink_3"], anchor="end", mono=True)

    # Utterance-level blind curve (~0.18 flat)
    utt_pts = [(tx_s(0.0), py_p(0.18)), (tx_s(3.0), py_p(0.18))]
    svg_polyline(canvas, utt_pts, stroke="#7B848E", stroke_width=1.8, dash="5,3")

    # Frame-level detector curve spiking cleanly to 0.94 on [1.2, 1.6] s
    frm_pts = [
        (tx_s(0.0), py_p(0.08)),
        (tx_s(1.12), py_p(0.10)),
        (tx_s(1.20), py_p(0.92)),
        (tx_s(1.40), py_p(0.95)),
        (tx_s(1.60), py_p(0.92)),
        (tx_s(1.68), py_p(0.11)),
        (tx_s(3.0), py_p(0.08)),
    ]
    svg_polyline(canvas, frm_pts, stroke=ACCENT_RED, stroke_width=2.3)

    # Clean labels in open right half of plot
    canvas.text(tx_s(1.78), py_p(0.84), pick_text(T("帧级定位：0.94 锁定边界", "Frame-level: 0.94 hit"), lang), size=9.5, fill=ACCENT_RED, weight=700, anchor="start")
    canvas.text(tx_s(1.78), py_p(0.28), pick_text(T("整段均值：0.18 盲区漏检", "Utterance avg: 0.18 miss"), lang), size=9.5, fill="#555E68", weight=600, anchor="start")

    for sv in (0.0, 1.2, 1.6, 3.0):
        canvas.text(tx_s(sv), p_bot + 11.0, f"{sv:.1f}s", size=9.5, fill=ACCENT_RED if sv in (1.2, 1.6) else PALETTE["ink_3"], weight=700 if sv in (1.2, 1.6) else 400, anchor="middle", mono=True)

    a1_desc = wrap_text_lang(
        T(
            "整段池化分类器把 0.4 s 关键词替换（如“同意->不同意”）稀释在 3.0 s 真声里致漏检；帧级定位器借 20 ms 步长捕捉底噪与相位断层。",
            "Utterance pooling dilutes a 0.4 s word swap inside 3.0 s real speech; 20 ms frame-level detectors catch noise-floor & phase seams.",
        ),
        lw,
        lang,
        font_size=9.5,
    )
    canvas.multiline_text(lx, p_bot + 24.0, a1_desc, size=9.5, line_height=1.28, fill=PALETTE["ink_2"])

    # A2: G37 Three Core Pillars (min t-DCF / McAdams / Local Neural Watermark)
    rx_box = pad_x + left_w + gap_lr
    rx, ry, rw, _ = _draw_panel_card(
        canvas,
        rx_box,
        y,
        right_w,
        top_h,
        pick_text(T("A2. G37 防伪、声纹匿名与神经水印三核心", "A2. G37 Core: min t-DCF, McAdams & Neural Watermark"), lang),
        role="encode",
        badge="G37 Defense",
        lang=lang,
    )

    pillars = [
        (
            "backbone",
            T("1. min t-DCF 串联代价指标", "1. min t-DCF Tandem Metric"),
            "CM + ASV",
            T(
                "将防伪检测（CM）与声纹验证（ASV）串联评估综合误拒/漏防代价，防止单看独立 EER 掩盖真实系统串联漏放风险。",
                "Evaluates Countermeasure (CM) + ASV jointly under application costs so standalone EER cannot mask tandem bypass risk.",
            ),
        ),
        (
            "decode",
            T("2. McAdams 共振峰匿名化 (phi^{alpha})", "2. McAdams Anonymization (phi^{alpha})"),
            "alpha in [0.76,0.90]",
            T(
                "LPC 剥离声道后对复极点极角幂弯曲 phi'_{k} = sign(phi_{k})|phi_{k}|^{alpha}；微秒级端侧脱敏，须每会话随机 alpha 防知情攻击还原。",
                "Warps LPC pole angles phi'_{k} = sign(phi_{k})|phi_{k}|^{alpha} on-device in microseconds; randomize alpha per session against informed inversion.",
            ),
        ),
        (
            "output",
            T("3. 局部潜空间神经水印抗神经 RVQ 洗白", "3. Local Latent Watermark vs Neural RVQ"),
            "Survives RVQ",
            T(
                "波形扩频水印可扛住 Opus 16 kbps，但经未见神经 RVQ 二次重编码即被洗白；潜空间脏纸与 Redwing 水印结合跨编解码训练，抗重编码与局部拼接。",
                "Spread-spectrum survives Opus 16k, but unseen neural RVQ washes it out; latent dirty-paper & Redwing marks trained across codecs survive re-encoding.",
            ),
        ),
    ]
    ph_p = 70.0
    pg_p = 10.0
    for idx, (prl, pt, pbdg, pd) in enumerate(pillars):
        py_i = ry + 2.0 + idx * (ph_p + pg_p)
        pst = role_style(prl)
        canvas.rect(rx, py_i, rw, ph_p, fill=pst["tint"], stroke=pst["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(rx + 8.0, py_i + 15.0, pick_text(pt, lang), size=9.6, fill=pst["text"], weight=700)
        draw_arch_badge(canvas, rx + rw - 6.0, py_i + 15.0, pbdg, role=prl, lang=lang, font_size=9.5, anchor="end")
        plines = wrap_text_lang(pd, rw - 16.0, lang, font_size=9.5)
        canvas.multiline_text(rx + 8.0, py_i + 29.0, plines, size=9.5, line_height=1.25, fill=PALETTE["ink_2"])

    # BOTTOM AREA B: 7 Global Audio AI Regulations (REG-01..07) + 5-Step Engineering Compliance Loop
    sec2_y = y + top_h + 14.0
    sec2_h = 314.0
    bx, by, bw, _ = _draw_panel_card(
        canvas,
        pad_x,
        sec2_y,
        V4_WIDTH - 2 * pad_x,
        sec2_h,
        pick_text(T("B. 全球 7 项音频 AI 法规基线（截至 2026-12-25）与 5 步工程合规闭环", "B. Seven Global Audio AI Regulations (as of 2026-12-25) & 5-Step Compliance Loop"), lang),
        role="backbone",
        badge="REG-01..07",
        lang=lang,
    )

    # Row 1: REG-01..04 (4 cards)
    regs_r1 = [
        (
            "backbone",
            "REG-01 · EU AI Act",
            "2025-02 / 2026-08",
            T(
                "Art. 5 禁职场/教育情绪识别；Art. 50 强制 AI 身份披露与机器可读溯源（遗留宽限止 2026-12-02）。",
                "Art. 5 bans work/edu emotion AI; Art. 50 mandates AI notice & machine-readable provenance (grace ends 2026-12-02).",
            ),
        ),
        (
            "encode",
            T("REG-02 · 中国 GB 45438-2025", "REG-02 · CN GB 45438-2025"),
            "2025-09-01",
            T(
                "深度合成标识强制国标：显式语音/界面提示 + 隐式文件元数据双层并行，防转码与 CDN 恶意剥离。",
                "Mandatory national standard: dual explicit notices + implicit metadata labels resistant to CDN stripping.",
            ),
        ),
        (
            "decode",
            "REG-03 · US FCC TCPA",
            "2024-02 / 2025-04",
            T(
                "AI 合成外呼须事前明确同意（法定赔 $500–$1,500/通），并支持任意合理方式 10 工作日内撤回停呼。",
                "AI outbound calls need prior express consent ($500-$1,500/call) & 10-business-day revocation.",
            ),
        ),
        (
            "accent_red",
            "REG-04 · CA SB 1000 & AB 2602",
            "2026-09-30",
            T(
                "SB 1000 废除 SB 942 的 1M MAU 门槛，全规模强制免费公开检测与隐式溯源；AB 2602 限未授权克隆。",
                "SB 1000 repeals 1M MAU floor: free public detector & latent provenance at all scales; AB 2602 guards replicas.",
            ),
        ),
    ]
    rg_x = 10.0
    rw_4 = (bw - 3 * rg_x) / 4.0
    rh_1 = 100.0
    for idx, (rrl, rt, rdt, rd) in enumerate(regs_r1):
        cx = bx + idx * (rw_4 + rg_x)
        cy = by + 2.0
        rst = role_style(rrl)
        canvas.rect(cx, cy, rw_4, rh_1, fill=rst["tint"], stroke=rst["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(cx + 7.0, cy + 14.0, pick_text(rt, lang), size=9.5, fill=rst["text"], weight=700)
        canvas.text(cx + 7.0, cy + 29.0, rdt, size=9.5, fill=rst["stroke"], weight=700, mono=True)
        rlines = wrap_text_lang(rd, rw_4 - 14.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 7.0, cy + 41.0, rlines, size=9.5, line_height=1.24, fill=PALETTE["ink_2"])

    # Row 2: REG-05..07 (3 cards)
    regs_r2 = [
        (
            "output",
            T("REG-05 · 伊利诺伊 BIPA (SB 2979)", "REG-05 · IL BIPA (SB 2979)"),
            "2008 / 2024-08-02",
            T(
                "740 ILCS 14 §15：声纹属受保护生物特征，须书面告知销毁周期并获书面释放；SB 2979 按人单次计赔。",
                "740 ILCS 14 §15: voiceprints require written retention notice & release; SB 2979 caps per-person single accrual.",
            ),
        ),
        (
            "encode",
            T("REG-06 · 田纳西 ELVIS Act", "REG-06 · TN ELVIS Act"),
            "2024-07-01",
            T(
                "将声音与 AI 复刻纳入公开权，追责未经授权商业声音使用及专用于未授权克隆的工具分发；强制白名单。",
                "Protects voice & AI replicas under publicity rights; penalizes unauthorized commercial use & cloning tools.",
            ),
        ),
        (
            "input",
            T("REG-07 · 联邦 NO FAKES Act", "REG-07 · US NO FAKES Act"),
            T("审议中 (2026-06-18)", "Pending (2026-06-18)"),
            T(
                "S.4591 / H.R.8915 立法审议中（未成法，已过参议院司法委）；拟建联邦数字声音权与通知下架，作预警预留。",
                "S.4591 / H.R.8915 pending (not enacted; passed Senate Judiciary); tracks federal replica notice-and-takedown.",
            ),
        ),
    ]
    rw_3 = (bw - 2 * rg_x) / 3.0
    rh_2 = 90.0
    r2_y = by + 2.0 + rh_1 + 10.0
    for idx, (rrl, rt, rdt, rd) in enumerate(regs_r2):
        cx = bx + idx * (rw_3 + rg_x)
        rst = role_style(rrl)
        dash = "4,2" if idx == 2 else ""
        canvas.rect(cx, r2_y, rw_3, rh_2, fill=rst["tint"], stroke=rst["stroke"], stroke_width=1.15, dash=dash, rx=5.0)
        canvas.text(cx + 8.0, r2_y + 14.0, pick_text(rt, lang), size=9.5, fill=rst["text"], weight=700)
        canvas.text(cx + rw_3 - 8.0, r2_y + 14.0, pick_text(rdt, lang), size=9.5, fill=rst["stroke"], weight=700, anchor="end", mono=(lang == "en" or idx < 2))
        rlines = wrap_text_lang(rd, rw_3 - 16.0, lang, font_size=9.5)
        canvas.multiline_text(cx + 8.0, r2_y + 29.0, rlines, size=9.5, line_height=1.25, fill=PALETTE["ink_2"])

    # Bottom 5-Step Engineering Compliance Loop Strip (aligned with Ch28 §28.3.2 SSOT)
    st5_y = r2_y + rh_2 + 14.0
    st5_h = 54.0
    steps5 = [
        ("input", T("1. 双层隐显溯源", "1. Dual Provenance"), T("潜水印 + C2PA 2.5 + 检测口", "Latent WM + C2PA + Detector")),
        ("encode", T("2. 显式声明与禁令开关", "2. Notice & Ban Switch"), T("AI 披露 + 禁情绪推断", "AI notice + no emotion AI")),
        ("backbone", T("3. 授权与撤回闭环", "3. Consent & Opt-Out"), T("10 日停呼 + 白名单克隆", "10-day stop + allowlist")),
        ("decode", T("4. 声纹匿名化", "4. Voice Anonymization"), T("最小留存 + 随机 McAdams", "Min store + rand McAdams")),
        ("output", T("5. 周期性红队与漂移审计", "5. Red-Team & Drift Audit"), T("固定阈值 + RVQ 存活复测", "Fixed thresh + RVQ retest")),
    ]
    sg5 = 16.0
    sw5 = (bw - 4 * sg5) / 5.0
    for idx, (srl, st1, st2) in enumerate(steps5):
        sx = bx + idx * (sw5 + sg5)
        st_s = role_style(srl)
        canvas.rect(sx, st5_y, sw5, st5_h, fill=st_s["fill"], stroke=st_s["stroke"], stroke_width=1.15, rx=5.0)
        canvas.text(sx + sw5 / 2.0, st5_y + 18.0, pick_text(st1, lang), size=9.5, fill=st_s["text"], weight=700, anchor="middle")
        canvas.text(sx + sw5 / 2.0, st5_y + 38.0, pick_text(st2, lang), size=9.5, fill=PALETTE["ink_2"], anchor="middle")
        if idx < 4:
            canvas.line(sx + sw5 + 1.5, st5_y + st5_h / 2.0, sx + sw5 + sg5 - 2.0, st5_y + st5_h / 2.0, stroke=PALETTE["ink_2"], stroke_width=1.5, arrow_end="arch-data")

    leg_y = sec2_y + sec2_h + 12.0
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
# Exported Native Bilingual Registry (7 Vol.4 v3 SVG pairs)
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_v3_v4_01_data_pipeline_packing_fsdp2.svg", build_v3_v4_01_data_pipeline_packing_fsdp2),
    ("svg_v3_v4_02_sft_molora_mask_dpo.svg", build_v3_v4_02_sft_molora_mask_dpo),
    ("svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg", build_v3_v4_03_rlvr_6optimizers_offpolicy),
    ("svg_v3_v4_04_a800_rl_vram_kl_k3.svg", build_v3_v4_04_a800_rl_vram_kl_k3),
    ("svg_v3_v4_05_mgrd_duplexpo_42papers.svg", build_v3_v4_05_mgrd_duplexpo_42papers),
    ("svg_v3_v4_06_safety_l1_l4_guardrails.svg", build_v3_v4_06_safety_l1_l4_guardrails),
    ("svg_v3_v4_07_forgery_watermark_7regs.svg", build_v3_v4_07_forgery_watermark_7regs),
]
