#!/usr/bin/env python3
"""Wave 2 native bilingual architecture SVGs (Part 7: HB-02 / HB-03 / HB-04, ARCH-37..ARCH-42).

Exports ``SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]]`` for
``scripts/svg_kit/build_all.py``. Every figure uses fixed canvas width ``W = 1140.0``
and strict per-language height limits with zero post-hoc translation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .arch_primitives import (
    ACCENT_GREEN,
    ACCENT_RED,
    ARCH_PALETTE,
    ArchSvgCanvas,
    ArchTopologyCompare,
    BilingualText,
    CompareLink,
    CompareNode,
    DEFAULT_ARCH_WIDTH,
    MIN_LABEL_FONT_SIZE,
    T,
    TopologySystem,
    _estimate_footer_height,
    _estimate_header_height,
    _estimate_legend_height,
    draw_arch_badge,
    draw_arch_legend_bar,
    draw_bus_arrow,
    draw_tensor_pill,
    measure_text,
    pick_text,
    role_style,
    validate_arch_svg,
    wrap_text_lang,
)
from .layouts import PALETTE

W: float = DEFAULT_ARCH_WIDTH
PAD_X: float = 20.0

HEIGHT_LIMITS: dict[str, dict[str, float]] = {
    "svg_arch_hb02_v2a_mmaudio_thinksound_samaudio.svg": {"zh": 600.0, "en": 700.0},
    "svg_arch_hb03_msswift_verlomni_zero_topology.svg": {"zh": 640.0, "en": 750.0},
    "svg_arch_hb04_closed_omni_contracts.svg": {"zh": 580.0, "en": 680.0},
    "svg_arch_hb04_minicpmo45_gateway_worker_deploy.svg": {"zh": 620.0, "en": 730.0},
    "svg_arch_hb04_llamacpp_omni_gguf_threads.svg": {"zh": 640.0, "en": 750.0},
    "svg_arch_hb04_gander_taskledger_mcp_arch.svg": {"zh": 640.0, "en": 750.0},
}


# ---------------------------------------------------------------------------
# Reusable Dynamic-Height Bilingual Card Primitives (Zero Rect Overflow)
# ---------------------------------------------------------------------------

@dataclass
class _MeasuredCard:
    role: str
    title_lines: list[str]
    body_lines: list[str]
    badge: str
    header_h: float
    total_h: float
    title_size: float
    body_size: float
    mono_body: bool
    dashed: bool


def _measure_card(
    width: float,
    role: str,
    title: BilingualText,
    lines: Sequence[BilingualText],
    lang: str,
    *,
    badge: BilingualText | None = None,
    title_size: float = 11.0,
    body_size: float = 10.2,
    mono_body: bool = False,
    dashed: bool = False,
    min_h: float = 46.0,
) -> _MeasuredCard:
    iw = max(56.0, width - 16.0)
    t_lines = wrap_text_lang(title, iw, lang, font_size=title_size, bold=True) or [pick_text(title, lang)]
    header_h = max(22.0, len(t_lines) * (title_size * 1.28) + 7.5)

    flat_lines: list[str] = []
    for ln in lines:
        wls = wrap_text_lang(ln, iw, lang, font_size=body_size, mono=mono_body)
        if wls:
            flat_lines.extend(wls)

    line_step = body_size * 1.38
    body_h = (body_size + (len(flat_lines) - 1) * line_step) if flat_lines else 0.0

    badge_s = pick_text(badge, lang) if badge is not None else ""
    badge_h = 21.0 if badge_s else 0.0
    pad_mid = 7.0 if flat_lines else 3.0
    pad_bot = 7.5 if (flat_lines or badge_s) else 5.0
    total_h = max(min_h, header_h + pad_mid + body_h + badge_h + pad_bot)
    return _MeasuredCard(
        role=role,
        title_lines=t_lines,
        body_lines=flat_lines,
        badge=badge_s,
        header_h=header_h,
        total_h=total_h,
        title_size=title_size,
        body_size=body_size,
        mono_body=mono_body,
        dashed=dashed,
    )


def _draw_card(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    mc: _MeasuredCard,
    lang: str,
    *,
    fill: str = PALETTE["surface"],
) -> tuple[float, float, float, float]:
    st = role_style(mc.role)
    canvas.rect(
        x,
        y,
        w,
        h,
        fill=fill,
        stroke=st["stroke"],
        stroke_width=1.35,
        rx=6.5,
        dash="5,3" if mc.dashed else "",
    )
    hh = mc.header_h
    canvas.rect(x + 1.0, y + 1.0, w - 2.0, hh, fill=st["fill"], stroke="none", rx=5.5)
    if hh > 10.0:
        canvas.rect(x + 1.0, y + hh - 4.5, w - 2.0, 5.5, fill=st["fill"], stroke="none")
    canvas.line(x + 1.0, y + hh + 1.0, x + w - 1.0, y + hh + 1.0, stroke=st["border_soft"], stroke_width=0.9)
    canvas.multiline_text(
        x + w / 2.0,
        y + 1.0 + hh / 2.0,
        mc.title_lines,
        size=mc.title_size,
        line_height=1.26,
        fill=st["text"],
        weight=700,
        anchor="middle",
        v_align="middle",
    )
    if mc.body_lines:
        canvas.multiline_text(
            x + 8.0,
            y + hh + 7.0,
            mc.body_lines,
            size=mc.body_size,
            line_height=1.38,
            fill=PALETTE["ink_2"],
            anchor="start",
            mono=mc.mono_body,
            v_align="top",
        )
    if mc.badge:
        # Ensure badge text fits inside card width
        max_bw = w - 12.0
        b_size = MIN_LABEL_FONT_SIZE
        b_txt = mc.badge
        bw = measure_text(b_txt, lang, font_size=b_size, mono=True, bold=True) + 12.0
        if bw > max_bw:
            b_wls = wrap_text_lang(b_txt, max_bw - 8.0, lang, font_size=b_size, mono=True, bold=True)
            b_txt = b_wls[0]
        draw_arch_badge(
            canvas,
            x + w / 2.0,
            y + h - 11.5,
            b_txt,
            role=mc.role,
            lang=lang,
            font_size=b_size,
            anchor="middle",
        )
    return (x, y, x + w, y + h)


def _draw_group_box(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: BilingualText,
    role: str,
    lang: str,
    *,
    badge: BilingualText | None = None,
    dashed: bool = True,
    stroke_width: float = 1.3,
) -> tuple[float, float, float, float]:
    st = role_style(role)
    canvas.rect(
        x,
        y,
        w,
        h,
        fill=st["tint"],
        stroke=st["stroke"],
        stroke_width=stroke_width,
        rx=8.0,
        dash="6,3.5" if dashed else "",
    )
    t_str = pick_text(title, lang)
    t_size = 10.4
    tw = measure_text(t_str, lang, font_size=t_size, bold=True) + 14.0
    pill_w = min(tw, w - 16.0)
    canvas.rect(x + 8.0, y + 5.0, pill_w, 18.0, fill=st["header_bg"], stroke="none", rx=4.0)
    canvas.text(x + 15.0, y + 14.0, t_str, size=t_size, fill=st["text"], weight=700, anchor="start")
    if badge is not None:
        draw_arch_badge(canvas, x + w - 8.0, y + 14.0, badge, role=role, lang=lang, font_size=9.5, anchor="end")
    return (x, y, x + w, y + h)


def _draw_inline_pill(
    canvas: ArchSvgCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    text: BilingualText,
    lang: str,
    *,
    fill: str,
    stroke: str,
    text_fill: str,
    size: float = 9.6,
    mono: bool = True,
    weight: int = 700,
    dash: str = "",
) -> tuple[float, float, float, float]:
    canvas.rect(x, y, w, h, fill=fill, stroke=stroke, stroke_width=1.05, rx=4.5, dash=dash)
    lines = wrap_text_lang(text, max(36.0, w - 10.0), lang, font_size=size, mono=mono, bold=(weight >= 600))
    canvas.multiline_text(
        x + w / 2.0,
        y + h / 2.0,
        lines,
        size=size,
        line_height=1.22,
        fill=text_fill,
        weight=weight,
        anchor="middle",
        mono=mono,
        v_align="middle",
    )
    return (x, y, x + w, y + h)


# ---------------------------------------------------------------------------
# ARCH-37: HB-02 §6 (sec-4-5) — MMAudio / ThinkSound / Meta SAM Audio
# ---------------------------------------------------------------------------

def build_arch_37_v2a_mmaudio_thinksound_samaudio(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-37: Three-way topology comparison for V2A & prompted audio separation."""
    comp = ArchTopologyCompare(
        title=T(
            "视频配音（V2A）与多提示指令分离三强拓扑对照",
            "Video-to-Audio (V2A) & Prompted Separation: Three-Way Topology",
        ),
        subtitle=T(
            "HB-02 §4.5 · MMAudio（三流同步 MM-DiT） / ThinkSound（CoT 声学剧本规划） / Meta SAM Audio（三提示 464d 双轨流匹配）",
            "HB-02 Sec 4.5 | MMAudio (Tri-Stream MM-DiT) / ThinkSound (CoT Audio Script) / Meta SAM Audio (Trimodal 464d Dual-Stem Flow)",
        ),
        mode="lanes",
        systems=[
            TopologySystem(
                name=T("MMAudio (1.0B)", "MMAudio (1.0B)"),
                subtitle=T("视/音/文三流同步 V2A", "Tri-stream synced V2A"),
                highlight_badge=T("OT-CFM · H100 < 2 s", "OT-CFM | H100 < 2 s"),
                highlight_role="encode",
                accent_role="encode",
                nodes=[
                    CompareNode(
                        id="m_in",
                        role="input",
                        title=T("8 FPS 视频 + 文本", "8 FPS Video + Text"),
                        lines=[T("CLIP 视觉 + 文本条件", "CLIP vision + text")],
                    ),
                    CompareNode(
                        id="m_sync",
                        role="encode",
                        title=T("Synchformer 25 FPS", "Synchformer 25 FPS"),
                        lines=[T("帧级起音对齐特征\nScaled-RoPE 跨率对齐", "Frame-level sync bias\nScaled-RoPE alignment")],
                    ),
                    CompareNode(
                        id="m_dit",
                        role="backbone",
                        title=T("三流 MM-DiT 主干", "Tri-Stream MM-DiT"),
                        lines=[T("视/音/文联合块 + 单流块\nOT-CFM 速度场回归", "Joint + audio-only blocks\nOT-CFM velocity field")],
                        width_weight=1.18,
                    ),
                    CompareNode(
                        id="m_out",
                        role="output",
                        title=T("44.1 kHz 同步音效", "44.1 kHz Synced Audio"),
                        lines=[T("VAE + BigVGAN 声码", "VAE + BigVGAN vocoder")],
                    ),
                ],
                links=[
                    CompareLink("m_in", "m_sync", kind="data"),
                    CompareLink("m_sync", "m_dit", kind="control", label=T("25 Hz 帧偏置", "25 Hz sync")),
                    CompareLink("m_dit", "m_out", kind="data"),
                ],
                summary=T(
                    "8 FPS 语义 + 25 FPS 节拍双率耦合，显著压低音画偏移 DeSync。",
                    "Couples 8 FPS semantics with 25 FPS beat cues to minimize DeSync drift.",
                ),
            ),
            TopologySystem(
                name=T("ThinkSound (1.3B)", "ThinkSound (1.3B)"),
                subtitle=T("CoT 剧本规划配音", "CoT script-guided V2A"),
                highlight_badge=T("MLLM CoT -> DiT", "MLLM CoT -> DiT"),
                highlight_role="backbone",
                accent_role="backbone",
                nodes=[
                    CompareNode(
                        id="t_in",
                        role="input",
                        title=T("复杂画面 + 指令", "Complex Video + Prompt"),
                        lines=[T("多目标/多事件视频", "Multi-event scene input")],
                    ),
                    CompareNode(
                        id="t_cot",
                        role="encode",
                        title=T("MLLM CoT 声学剧本", "MLLM CoT Script"),
                        lines=[T("显式拆解事件清单\n标注时序/材质/空间", "Lists sound events\nTime, material, space")],
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="t_dit",
                        role="backbone",
                        title=T("多模态流匹配 DiT", "Multimodal Flow DiT"),
                        lines=[T("剧本+视觉联合条件\n支持局部交互重配", "Script + video cond.\nInteractive stem edit")],
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="t_out",
                        role="output",
                        title=T("多事件对齐配音", "Multi-Event Foley"),
                        lines=[T("降低复合指令漏音", "Fewer missed events")],
                    ),
                ],
                links=[
                    CompareLink("t_in", "t_cot", kind="data"),
                    CompareLink("t_cot", "t_dit", kind="control", label=T("事件剧本", "CoT plan")),
                    CompareLink("t_dit", "t_out", kind="data"),
                ],
                summary=T(
                    "先以 CoT 显式规划事件顺序再流匹配合成，缓解多事件漏检与错序。",
                    "Explicit CoT event planning before flow synthesis cuts missed or misordered cues.",
                ),
            ),
            TopologySystem(
                name=T("Meta SAM Audio", "Meta SAM Audio"),
                subtitle=T("500M–3B 三提示双轨分离", "500M-3B Trimodal Sep."),
                highlight_badge=T("16 Midpoint · 256 NFE", "16 Midpoint | 256 NFE"),
                highlight_role="decode",
                accent_role="decode",
                nodes=[
                    CompareNode(
                        id="s_in",
                        role="input",
                        title=T("48 kHz 混音 + 三提示", "48 kHz Mix + 3 Prompts"),
                        lines=[T("DAC-VAE 128d + SAM 2\nSpan 16d + T5 文本", "DAC-VAE 128d + SAM 2\nSpan 16d + T5 text")],
                        width_weight=1.08,
                    ),
                    CompareNode(
                        id="s_cat",
                        role="encode",
                        title=T("464d 拼接画布 (25 Hz)", "464d Canvas (25 Hz)"),
                        lines=[T("双轨256+混128+视/跨80\nT5 走每层 Cross-Attn", "256 dual+128 mix+80 cond\nT5 per-layer Cross-Attn")],
                        width_weight=1.18,
                    ),
                    CompareNode(
                        id="s_ode",
                        role="backbone",
                        title=T("双轨流匹配 DiT", "Dual-Stem Flow DiT"),
                        lines=[T("16 步 Midpoint (32 NFE)\nBest-of-8 = 256 NFE", "16-step Midpoint (32 NFE)\nBest-of-8 = 256 NFE")],
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="s_out",
                        role="output",
                        title=T("目标+残差双轨守恒", "Target + Residual Stems"),
                        lines=[T("DAC-VAE + 守恒投影\nSAJ + CLAP 择优", "DAC-VAE + cons. proj.\nSAJ + CLAP rerank")],
                    ),
                ],
                links=[
                    CompareLink("s_in", "s_cat", kind="data"),
                    CompareLink("s_cat", "s_ode", kind="data", tensor_pill="464d"),
                    CompareLink("s_ode", "s_out", kind="control", label=T("守恒投影", "Cons. proj")),
                ],
                summary=T(
                    "同画布生成目标与残差双轨并做守恒投影；256 NFE 仅适用离线后期。",
                    "Jointly generates target + residual with conservation projection; offline-only at 256 NFE.",
                ),
            ),
        ],
        footer=T(
            "工程分界：MMAudio 主攻帧级同步 V2A，ThinkSound 强化多事件 CoT 规划，SAM Audio 专注离线高精度多提示分轨（实时降噪须走判别/阵列前端）。",
            "Boundary: MMAudio targets frame-synced V2A, ThinkSound adds CoT multi-event planning, and SAM Audio serves offline prompted stem separation (not <50 ms live denoising).",
        ),
        footer_role="decode",
        legend_roles=("input", "encode", "backbone", "output"),
        legend_lines=("data", "control"),
        lane_gap=10.0,
    )
    return comp.render(lang)


# ---------------------------------------------------------------------------
# ARCH-38: HB-03 §2-3 — ms-swift / verl-omni & ZeRO-3 Deadlock Redline
# ---------------------------------------------------------------------------

def build_arch_38_msswift_verlomni_zero_topology(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-38: ms-swift SFT + verl-omni async RL topology + ZeRO-2 vs ZeRO-3 deadlock."""
    title_s = pick_text(
        T(
            "多模态后训练、RL 分布式拓扑与 ZeRO-3 跨卡死锁红线",
            "Multimodal Post-Training, RL Topology & ZeRO-3 Deadlock Redline",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "HB-03 §2–3 · 左栏 ms-swift 冻结与三塔回拼 / 右栏 verl-omni 异步 Rollout+裁判 / 底栏 ZeRO-2 安全 vs ZeRO-3 AllGather 死锁",
            "HB-03 Sec 2-3 | Left: ms-swift Freeze & Weight Stitch / Right: verl-omni Async Rollout + Judges / Bottom: ZeRO-2 Safe vs ZeRO-3 AllGather Deadlock",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "ZeRO-3 红线：DeepSpeed ZeRO-3 或 Megatron 训 Thinker 必设 ENABLE_AUDIO_OUTPUT=0 跳过 Talker 建图，训完再由 resolve_and_stitch 回拼三塔权重。",
            "ZeRO-3 Redline: Always set ENABLE_AUDIO_OUTPUT=0 when training Thinker under ZeRO-3/Megatron to skip Talker instantiation, then restore Talker via resolve_and_stitch.",
        ),
        lang,
    )

    avail_w = W - 2 * PAD_X  # 1100
    col_gap = 16.0
    half_w = (avail_w - col_gap) / 2.0  # 542
    lx0 = PAD_X
    rx0 = PAD_X + half_w + col_gap

    # --- Left pane (ms-swift) measurement ---
    l_inner_w = half_w - 20.0
    l_top_card = _measure_card(
        l_inner_w,
        "input",
        T("四模态混训批 -> Qwen3OmniLoader", "4-Modal Batch -> Qwen3OmniLoader"),
        [
            T("Text + OCR Image + ASR Audio + Video（VIDEO_MAX_PIXELS 限幅）", "Text + OCR Image + ASR Audio + Video (pixel/frame caps)"),
            T("use_submodel_func(base, 'thinker')：前向仅劫持至 Thinker", "use_submodel_func(base, 'thinker'): forward routed to Thinker only"),
        ],
        lang,
        body_size=10.0,
    )
    sub_gap = 8.0
    sub_w = (l_inner_w - 2 * sub_gap) / 3.0
    l_sub1 = _measure_card(
        sub_w,
        "encode",
        T("ViT + Audio Tower", "ViT + Audio Tower"),
        [T("--freeze_vit true", "--freeze_vit true"), T("--freeze_aligner", "--freeze_aligner")],
        lang,
        badge=T("冻结前端", "Frozen"),
        title_size=10.4,
        body_size=9.8,
        mono_body=True,
    )
    l_sub2 = _measure_card(
        sub_w,
        "backbone",
        T("Thinker + LoRA", "Thinker + LoRA"),
        [T("all-linear r=8", "all-linear r=8"), T("BF16 / varlen", "BF16 / varlen")],
        lang,
        badge=T("活跃反传", "Active Grad"),
        title_size=10.4,
        body_size=9.8,
        mono_body=True,
    )
    l_sub3 = _measure_card(
        sub_w,
        "accent_red",
        T("Talker + T2W", "Talker + T2W"),
        [T("未参与前向/反传", "Bypassed in fwd"), T("ENABLE_AUDIO=0", "ENABLE_AUDIO=0")],
        lang,
        badge=T("建图跳过", "Skip Init"),
        title_size=10.4,
        body_size=9.8,
        dashed=True,
    )
    l_mid_h = max(l_sub1.total_h, l_sub2.total_h, l_sub3.total_h)
    l_bot_card = _measure_card(
        l_inner_w,
        "output",
        T("resolve_and_stitch.py 三塔权重回拼", "resolve_and_stitch.py Three-Tower Stitch"),
        [
            T("解析 v0-*/checkpoint-N -> 合并 Thinker + 回拼基座 talker.* / token2wav.* 并验 SHA-256", "Resolves v0-*/checkpoint-N, merges Thinker, stitches base talker.*/token2wav.* + SHA-256"),
        ],
        lang,
        body_size=10.0,
    )
    left_pane_h = 30.0 + l_top_card.total_h + 18.0 + l_mid_h + 18.0 + l_bot_card.total_h + 12.0

    # --- Right pane (verl-omni) measurement ---
    r_inner_w = half_w - 20.0
    r_pair_gap = 46.0
    r_half_w = (r_inner_w - r_pair_gap) / 2.0
    r_actor = _measure_card(
        r_half_w,
        "backbone",
        T("FSDP / Megatron Actor", "FSDP / Megatron Actor"),
        [
            T("GRPO / GSPO / DAPO 更新", "GRPO / GSPO / DAPO step"),
            T("use_kl_in_reward=False", "use_kl_in_reward=False"),
            T("VERL_USE_EXTERNAL_MODULES", "VERL_USE_EXTERNAL_MODULES"),
        ],
        lang,
        badge=T("策略训练群", "Trainer Pool"),
        title_size=10.6,
        body_size=9.9,
    )
    r_rollout = _measure_card(
        r_half_w,
        "decode",
        T("vllm_omni Async Rollout", "vllm_omni Async Rollout"),
        [
            T("TP=2 异步音视频采样", "TP=2 async AV sampling"),
            T("占 70%+ RL 墙钟耗时", "70%+ RL wall-clock time"),
            T("组内多候选并行生成", "Group multi-rollout gen"),
        ],
        lang,
        badge=T("异步采样群", "Rollout Pool"),
        title_size=10.6,
        body_size=9.9,
    )
    r_top_h = max(r_actor.total_h, r_rollout.total_h)

    r_judge_gap = 8.0
    r_j_w = (r_inner_w - 2 * r_judge_gap) / 3.0
    r_j1 = _measure_card(
        r_j_w,
        "output",
        T("RLVR 规则裁判", "RLVR Verifiers"),
        [T("ASR WER / SED tIoU", "ASR WER / SED tIoU"), T("严格 JSON 边界校验", "Strict JSON span check")],
        lang,
        title_size=10.2,
        body_size=9.7,
    )
    r_j2 = _measure_card(
        r_j_w,
        "output",
        T("Rubric 生成裁判", "Rubric Judge RM"),
        [T("韵律/共情/连贯打分", "Prosody/empathy rubric"), T("防纯文本代理退化", "Prevents text-proxy hack")],
        lang,
        title_size=10.2,
        body_size=9.7,
    )
    r_j3 = _measure_card(
        r_j_w,
        "output",
        T("DiffRO 可微奖励", "DiffRO Acoustic"),
        [T("WavLM SIM / UTMOS", "WavLM SIM / UTMOS"), T("直通梯度避离散瓶颈", "Straight-through grad")],
        lang,
        title_size=10.2,
        body_size=9.7,
    )
    r_bot_h = max(r_j1.total_h, r_j2.total_h, r_j3.total_h)
    # Add space for reward feedback banner inside right pane
    r_fb_h = 28.0
    right_pane_h = 30.0 + r_top_h + 22.0 + r_bot_h + 14.0 + r_fb_h + 10.0

    top_section_h = max(left_pane_h, right_pane_h)

    # --- Bottom pane (ZeRO-2 Safe vs ZeRO-3 Deadlock Redline) ---
    z_gap = 14.0
    z_left_w = avail_w * 0.43 - 10.0
    z_right_w = avail_w - 20.0 - z_gap - z_left_w

    z2_lines = [
        T("GPU 0 (语音样本 -> 进 Talker)  ||  GPU 1 (纯文本 -> 跳过 Talker)", "GPU 0 (Audio -> enters Talker)  ||  GPU 1 (Text -> skips Talker)"),
        T("参数全副本本地可见，未执行子模块仅占静态显存，梯度归约不阻断。", "Full parameters reside locally; bypassed Talker costs static VRAM only, no sync hang."),
    ]
    z3_lines_g0 = T("GPU 0：进 Talker -> 触发 ZeRO-3 AllGather 钩子等待", "GPU 0: Enters Talker -> fires ZeRO-3 AllGather hook & blocks")
    z3_lines_g1 = T("GPU 1：纯文本跳过 Talker -> 永不发 AllGather（状态错位）", "GPU 1: Text skips Talker -> never calls AllGather (count skew)")

    z2_card = _measure_card(
        z_left_w,
        "accent_green",
        T("ZeRO-2 安全：参数不跨卡切分（静默容忍）", "ZeRO-2 Safe: Unsharded Params (Silent Tolerance)"),
        z2_lines,
        lang,
        title_size=10.6,
        body_size=10.0,
    )
    # Right side of bottom strip: two rank pills on left + deadlock badge on right
    z3_rank_w = z_right_w * 0.65
    z3_dead_w = z_right_w - z3_rank_w - 24.0
    g0_wls = wrap_text_lang(z3_lines_g0, z3_rank_w - 14.0, lang, font_size=9.9)
    g1_wls = wrap_text_lang(z3_lines_g1, z3_rank_w - 14.0, lang, font_size=9.9)
    rank_h = max(26.0, max(len(g0_wls), len(g1_wls)) * 13.4 + 10.0)
    z3_inner_h = 26.0 + rank_h * 2 + 10.0 + 10.0
    bot_pane_h = 28.0 + max(z2_card.total_h, z3_inner_h) + 10.0

    # --- Total Height Assembly ---
    header_end_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    l_roles = ("input", "encode", "backbone", "decode", "output")
    l_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, l_roles, l_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)

    total_h = header_end_y + top_section_h + 12.0 + bot_pane_h + 10.0 + legend_h + 8.0 + footer_h + 12.0

    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y0 = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # --- Draw Left Pane (ms-swift) ---
    _draw_group_box(
        canvas,
        lx0,
        y0,
        half_w,
        top_section_h,
        T("左栏：ms-swift 冻结策略与三塔权重回拼", "Left: ms-swift Freeze Policy & Weight Stitch"),
        "encode",
        lang,
        badge=T("SFT / LoRA", "SFT / LoRA"),
    )
    ly = y0 + 28.0
    lt_box = _draw_card(canvas, lx0 + 10.0, ly, l_inner_w, l_top_card.total_h, l_top_card, lang)
    ly_mid = lt_box[3] + 18.0
    sx1 = lx0 + 10.0
    sx2 = sx1 + sub_w + sub_gap
    sx3 = sx2 + sub_w + sub_gap
    s1_box = _draw_card(canvas, sx1, ly_mid, sub_w, l_mid_h, l_sub1, lang)
    s2_box = _draw_card(canvas, sx2, ly_mid, sub_w, l_mid_h, l_sub2, lang)
    s3_box = _draw_card(canvas, sx3, ly_mid, sub_w, l_mid_h, l_sub3, lang)

    # Arrows top -> 3 towers
    for bx, k in ((s1_box, "control"), (s2_box, "data"), (s3_box, "interrupt")):
        cx = (bx[0] + bx[2]) / 2.0
        draw_bus_arrow(canvas, cx, lt_box[3] + 1.0, cx, bx[1] - 2.0, kind=k, lang=lang, routing="straight")

    ly_bot = y0 + top_section_h - 10.0 - l_bot_card.total_h
    lb_box = _draw_card(canvas, lx0 + 10.0, ly_bot, l_inner_w, l_bot_card.total_h, l_bot_card, lang)
    # Arrows 3 towers -> resolve_and_stitch
    draw_bus_arrow(canvas, (s1_box[0] + s1_box[2]) / 2.0, s1_box[3] + 1.0, (s1_box[0] + s1_box[2]) / 2.0, lb_box[1] - 2.0, kind="control", lang=lang, routing="straight")
    draw_bus_arrow(canvas, (s2_box[0] + s2_box[2]) / 2.0, s2_box[3] + 1.0, (s2_box[0] + s2_box[2]) / 2.0, lb_box[1] - 2.0, kind="data", lang=lang, routing="straight")
    draw_bus_arrow(canvas, (s3_box[0] + s3_box[2]) / 2.0, s3_box[3] + 1.0, (s3_box[0] + s3_box[2]) / 2.0, lb_box[1] - 2.0, kind="control", lang=lang, routing="straight")

    # --- Draw Right Pane (verl-omni) ---
    _draw_group_box(
        canvas,
        rx0,
        y0,
        half_w,
        top_section_h,
        T("右栏：verl-omni 异步 Rollout + 多维裁判拓扑", "Right: verl-omni Async Rollout + Multi-Judge Pool"),
        "backbone",
        lang,
        badge=T("HybridFlow RL", "HybridFlow RL"),
    )
    ry = y0 + 28.0
    ra_box = _draw_card(canvas, rx0 + 10.0, ry, r_half_w, r_top_h, r_actor, lang)
    rr_box = _draw_card(canvas, rx0 + 10.0 + r_half_w + r_pair_gap, ry, r_half_w, r_top_h, r_rollout, lang)

    # Weight sync arrow Actor -> Rollout
    sync_y = ry + r_top_h * 0.45
    draw_bus_arrow(
        canvas,
        ra_box[2] + 1.0,
        sync_y,
        rr_box[0] - 2.0,
        sync_y,
        kind="control",
        lang=lang,
        routing="straight",
    )
    canvas.text(
        (ra_box[2] + rr_box[0]) / 2.0,
        sync_y - 12.0,
        pick_text(T("权重同步", "Sync"), lang),
        size=9.5,
        fill=ACCENT_GREEN,
        weight=700,
        anchor="middle",
    )

    ry_mid = ry + r_top_h + 22.0
    jx1 = rx0 + 10.0
    jx2 = jx1 + r_j_w + r_judge_gap
    jx3 = jx2 + r_j_w + r_judge_gap
    j1_box = _draw_card(canvas, jx1, ry_mid, r_j_w, r_bot_h, r_j1, lang)
    j2_box = _draw_card(canvas, jx2, ry_mid, r_j_w, r_bot_h, r_j2, lang)
    j3_box = _draw_card(canvas, jx3, ry_mid, r_j_w, r_bot_h, r_j3, lang)

    # Rollout -> Judges (branch bar)
    r_mid_x = (rr_box[0] + rr_box[2]) / 2.0
    bar_y = ry + r_top_h + 10.0
    canvas.line(r_mid_x, rr_box[3] + 1.0, r_mid_x, bar_y, stroke="#2E3A47", stroke_width=1.6)
    canvas.line((j1_box[0] + j1_box[2]) / 2.0, bar_y, (j3_box[0] + j3_box[2]) / 2.0, bar_y, stroke="#2E3A47", stroke_width=1.6)
    for jb in (j1_box, j2_box, j3_box):
        jcx = (jb[0] + jb[2]) / 2.0
        draw_bus_arrow(canvas, jcx, bar_y, jcx, jb[1] - 2.0, kind="data", lang=lang, routing="straight")

    # Bottom reward feedback bar inside right pane -> back to Actor
    fb_y = y0 + top_section_h - 10.0 - r_fb_h
    _draw_inline_pill(
        canvas,
        rx0 + 10.0,
        fb_y,
        r_inner_w,
        r_fb_h,
        T(
            "三元融合奖励 -> 组内归一化优势 A_i -> 异步回传 FSDP Actor 执行策略更新",
            "Tri-source reward -> group-normalized advantage A_i -> async update to FSDP Actor",
        ),
        lang,
        fill=ARCH_PALETTE["output"]["fill"],
        stroke=ACCENT_GREEN,
        text_fill=ARCH_PALETTE["output"]["text"],
        size=9.8,
        mono=False,
        dash="5,3",
    )

    # --- Draw Bottom Pane (ZeRO-2 Safe vs ZeRO-3 Deadlock) ---
    by0 = y0 + top_section_h + 12.0
    _draw_group_box(
        canvas,
        PAD_X,
        by0,
        avail_w,
        bot_pane_h,
        T("底栏红线：DeepSpeed ZeRO-2 安全 vs ZeRO-3 跨卡死锁机理", "Bottom Redline: DeepSpeed ZeRO-2 Safe vs ZeRO-3 Cross-Rank Deadlock"),
        "accent_red",
        lang,
        badge=T("ENABLE_AUDIO_OUTPUT=0", "ENABLE_AUDIO_OUTPUT=0"),
        dashed=True,
        stroke_width=1.55,
    )
    inner_by = by0 + 27.0
    inner_bh = bot_pane_h - 36.0
    _draw_card(canvas, PAD_X + 10.0, inner_by, z_left_w, inner_bh, z2_card, lang)

    # ZeRO-3 Deadlock sub-panel on the right
    zx = PAD_X + 10.0 + z_left_w + z_gap
    canvas.rect(zx, inner_by, z_right_w, inner_bh, fill="#FFF6F5", stroke=ACCENT_RED, stroke_width=1.4, rx=6.5, dash="5,3")
    canvas.rect(zx + 1.0, inner_by + 1.0, z_right_w - 2.0, 22.0, fill="#FCECEB", stroke="none", rx=5.5)
    canvas.text(
        zx + z_right_w / 2.0,
        inner_by + 12.0,
        pick_text(T("ZeRO-3 跨卡死锁：分片参数钩子与条件分支冲突", "ZeRO-3 Cross-Rank Deadlock: Sharded Hook vs Conditional Branch"), lang),
        size=10.5,
        fill="#821810",
        weight=700,
        anchor="middle",
    )

    r0_y = inner_by + 28.0
    r1_y = r0_y + rank_h + 7.0
    _draw_inline_pill(
        canvas,
        zx + 8.0,
        r0_y,
        z3_rank_w - 8.0,
        rank_h,
        z3_lines_g0,
        lang,
        fill="#FFFFFF",
        stroke="#B87314",
        text_fill="#7A4A08",
        size=9.8,
        mono=False,
        weight=600,
    )
    _draw_inline_pill(
        canvas,
        zx + 8.0,
        r1_y,
        z3_rank_w - 8.0,
        rank_h,
        z3_lines_g1,
        lang,
        fill="#FFFFFF",
        stroke=ACCENT_RED,
        text_fill="#821810",
        size=9.8,
        mono=False,
        weight=600,
        dash="4,2.5",
    )

    dead_x = zx + z3_rank_w + 20.0
    dead_y = r0_y + 2.0
    dead_h = rank_h * 2 + 3.0
    _draw_inline_pill(
        canvas,
        dead_x,
        dead_y,
        z3_dead_w - 6.0,
        dead_h,
        T("NCCL AllGather\n跨卡永久卡死\n(Hang / Timeout)", "NCCL AllGather\nCross-Rank Hang\n/ Timeout"),
        lang,
        fill="#FCECEB",
        stroke=ACCENT_RED,
        text_fill="#821810",
        size=10.0,
        mono=False,
        weight=700,
    )
    draw_bus_arrow(canvas, zx + z3_rank_w + 1.0, r0_y + rank_h / 2.0, dead_x - 2.0, dead_y + dead_h * 0.32, kind="interrupt", lang=lang, routing="straight")
    draw_bus_arrow(canvas, zx + z3_rank_w + 1.0, r1_y + rank_h / 2.0, dead_x - 2.0, dead_y + dead_h * 0.68, kind="interrupt", lang=lang, routing="straight")

    # Legend + Footer
    y_cur = by0 + bot_pane_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="accent_red")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-39: HB-04 §1 — Closed Commercial Omni API Black-Box Contracts vs Cascade
# ---------------------------------------------------------------------------

def build_arch_39_closed_omni_contracts(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-39: Closed commercial realtime omni API black-box contracts vs open cascade."""
    title_s = pick_text(
        T(
            "闭源商业实时全模态 API 黑盒契约与开源级联对照",
            "Closed Realtime Omni API Black-Box Contracts vs. Open Cascade",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "HB-04 §1 · 严守观测边界（绝不臆测闭源内部权重）：仅刻画公开传输协议、事件流、VAD 打断与工具回调契约",
            "HB-04 Sec 1 | Strict Black-Box Boundary (No Weight Speculation): Public Transport, Event Protocol, VAD Barge-In & Tool Callbacks",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "工程边界：闭源 API 免运维且音视频同步领先，但黑盒不可控内部权重；数据不出域、定制多麦阵列或防停服场景须保留开源自托管回退。",
            "Boundary: Closed APIs offload GPU serving with strong AV sync, but internal weights remain opaque; retain open self-hosted fallbacks for privacy, custom mic arrays, and API deprecation resilience.",
        ),
        lang,
    )

    avail_w = W - 2 * PAD_X
    gap = 16.0
    half_w = (avail_w - gap) / 2.0
    lx0 = PAD_X
    rx0 = PAD_X + half_w + gap
    in_w = half_w - 20.0

    # Left: OpenAI gpt-realtime / gpt-live-1.2
    oa_top_w = (in_w - 22.0) * 0.54
    oa_back_w = in_w - 22.0 - oa_top_w
    oa_fe = _measure_card(
        oa_top_w,
        "backbone",
        T("实时音视频前台 [黑盒]", "Realtime AV Frontend [Black Box]"),
        [
            T("WebRTC / WS 全双工音视频+录屏", "WebRTC/WS full-duplex audio+video"),
            T("按秒计费：$0.05 音 / $0.07 视音 / $0.02 待机", "Per-sec: $0.05 audio / $0.07 AV / $0.02 idle"),
        ],
        lang,
        badge=T("gpt-realtime / gpt-live-1.2", "gpt-realtime / gpt-live-1.2"),
        dashed=True,
        title_size=10.5,
        body_size=9.8,
    )
    oa_be = _measure_card(
        oa_back_w,
        "decode",
        T("独立后端推理 LLM", "Decoupled Backend LLM"),
        [
            T("快声与慢推理彻底解耦", "Decoupled slow reasoning"),
            T("独立按 token 单独计费", "Billed separately / token"),
        ],
        lang,
        badge=T("慢工具/深推理", "Deep Reason"),
        dashed=True,
        title_size=10.5,
        body_size=9.8,
    )
    oa_ev = _measure_card(
        in_w,
        "encode",
        T("OpenAI Realtime 公开协议事件契约", "OpenAI Realtime Public Event Contract"),
        [
            T("[控制/流] session.update | input_audio_buffer.append | response.create", "[Ctrl/Stream] session.update | input_audio_buffer.append | response.create"),
            T("[VAD/打断] speech_started -> response.cancel + conversation.item.truncate", "[VAD/Barge-In] speech_started -> response.cancel + conversation.item.truncate"),
            T("[工具回调] response.function_call_arguments.done -> conversation.item.create", "[Tool Callback] response.function_call_arguments.done -> conversation.item.create"),
        ],
        lang,
        title_size=10.4,
        body_size=9.7,
        mono_body=True,
    )

    # Right: Google gemini-live-1 / gemini-live-duplex-1
    gg_top_w = (in_w - 22.0) * 0.56
    gg_aux_w = in_w - 22.0 - gg_top_w
    gg_fe = _measure_card(
        gg_top_w,
        "backbone",
        T("Live Interactions API v1beta [黑盒]", "Live Interactions API v1beta [Black Box]"),
        [
            T("WebRTC / WS 双向全双工音视频流", "Bidirectional WebRTC/WS AV streams"),
            T("gemini-live-1: 95% 隐式缓存；duplex-1: $0.09/$0.105", "gemini-live-1: 95% cache; duplex-1: $0.09/$0.105"),
        ],
        lang,
        badge=T("gemini-live-1 / duplex-1", "gemini-live-1 / duplex-1"),
        dashed=True,
        title_size=10.5,
        body_size=9.8,
    )
    gg_be = _measure_card(
        gg_aux_w,
        "decode",
        T("会话状态与后台思考", "Session & Async Think"),
        [
            T("2,000+ 音色 / 70+ 语种", "2,000+ voices / 70+ langs"),
            T("后台思考 token 另计", "Bg thinking tokens sep."),
        ],
        lang,
        badge=T("v1beta 协议", "v1beta API"),
        dashed=True,
        title_size=10.5,
        body_size=9.8,
    )
    gg_ev = _measure_card(
        in_w,
        "encode",
        T("Gemini Live 公开协议事件契约", "Gemini Live Public Event Contract"),
        [
            T("[控制/流] setup / client_content | realtime_input (PCM + 1 FPS 帧)", "[Ctrl/Stream] setup / client_content | realtime_input (PCM + 1 FPS frame)"),
            T("[VAD/打断] server_content.interrupted=true（清播音队列）/ turn_complete", "[VAD/Barge-In] server_content.interrupted=true (flush audio) / turn_complete"),
            T("[工具回调] tool_call (async) -> tool_response | tool_call_cancellation", "[Tool Callback] tool_call (async) -> tool_response | tool_call_cancellation"),
        ],
        lang,
        title_size=10.4,
        body_size=9.7,
        mono_body=True,
    )

    top_cards_h = max(oa_fe.total_h, oa_be.total_h, gg_fe.total_h, gg_be.total_h)
    ev_cards_h = max(oa_ev.total_h, gg_ev.total_h)
    upper_h = 28.0 + top_cards_h + 22.0 + ev_cards_h + 10.0

    # Bottom strip: Open Cascade / Self-Hosted Comparison
    c_node_gap = 20.0
    c_inner_w = avail_w - 20.0
    c_nw = (c_inner_w - 3 * c_node_gap) / 4.0
    c1 = _measure_card(c_nw, "input", T("WebRTC + AEC3", "WebRTC + AEC3"), [T("可定制多麦阵列前端", "Custom mic-array front")], lang, title_size=10.3, body_size=9.8, min_h=44.0)
    c2 = _measure_card(c_nw, "encode", T("开源 VAD + 流式 ASR", "Open VAD + Stream ASR"), [T("Whisper / FireRed / SmartTurn", "Whisper / FireRed / Turn")], lang, title_size=10.3, body_size=9.8, min_h=44.0)
    c3 = _measure_card(c_nw, "backbone", T("自托管 LLM / 开源 OLM", "Self-Hosted LLM / OLM"), [T("权重透明 · 数据不出域", "White-box | data on-prem")], lang, title_size=10.3, body_size=9.8, min_h=44.0)
    c4 = _measure_card(c_nw, "output", T("流式 TTS / 声码器", "Streaming TTS / Vocoder"), [T("TTFA 0.7–1.5 s (级联)", "TTFA 0.7-1.5 s (cascade)")], lang, title_size=10.3, body_size=9.8, min_h=44.0)
    c_row_h = max(c1.total_h, c2.total_h, c3.total_h, c4.total_h)
    lower_h = 28.0 + c_row_h + 10.0

    header_end_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    l_roles = ("input", "encode", "backbone", "decode", "output")
    l_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, l_roles, l_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)
    total_h = header_end_y + upper_h + 12.0 + lower_h + 10.0 + legend_h + 8.0 + footer_h + 12.0

    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y0 = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Draw OpenAI pane
    _draw_group_box(
        canvas,
        lx0,
        y0,
        half_w,
        upper_h,
        T("OpenAI：gpt-realtime / gpt-live-1.2（黑盒契约）", "OpenAI: gpt-realtime / gpt-live-1.2 (Black-Box Contract)"),
        "backbone",
        lang,
        badge=T("前后台解耦", "Decoupled"),
    )
    oa_fe_b = _draw_card(canvas, lx0 + 10.0, y0 + 27.0, oa_top_w, top_cards_h, oa_fe, lang)
    oa_be_b = _draw_card(canvas, oa_fe_b[2] + 22.0, y0 + 27.0, oa_back_w, top_cards_h, oa_be, lang)
    draw_bus_arrow(canvas, oa_fe_b[2] + 1.0, (oa_fe_b[1] + oa_fe_b[3]) / 2.0, oa_be_b[0] - 2.0, (oa_be_b[1] + oa_be_b[3]) / 2.0, kind="control", lang=lang, routing="straight", bidirectional=True)
    oa_ev_b = _draw_card(canvas, lx0 + 10.0, oa_fe_b[3] + 22.0, in_w, ev_cards_h, oa_ev, lang)
    draw_bus_arrow(canvas, lx0 + 10.0 + in_w * 0.28, oa_ev_b[1] - 1.0, lx0 + 10.0 + in_w * 0.28, oa_fe_b[3] + 2.0, kind="data", lang=lang, routing="straight", bidirectional=True)
    draw_bus_arrow(canvas, lx0 + 10.0 + in_w * 0.72, oa_ev_b[1] - 1.0, lx0 + 10.0 + in_w * 0.72, oa_be_b[3] + 2.0, kind="interrupt", lang=lang, routing="straight")

    # Draw Google pane
    _draw_group_box(
        canvas,
        rx0,
        y0,
        half_w,
        upper_h,
        T("Google：gemini-live-1 / gemini-live-duplex-1（黑盒契约）", "Google: gemini-live-1 / gemini-live-duplex-1 (Black-Box)"),
        "encode",
        lang,
        badge=T("全双工流", "Duplex Stream"),
    )
    gg_fe_b = _draw_card(canvas, rx0 + 10.0, y0 + 27.0, gg_top_w, top_cards_h, gg_fe, lang)
    gg_be_b = _draw_card(canvas, gg_fe_b[2] + 22.0, y0 + 27.0, gg_aux_w, top_cards_h, gg_be, lang)
    draw_bus_arrow(canvas, gg_fe_b[2] + 1.0, (gg_fe_b[1] + gg_fe_b[3]) / 2.0, gg_be_b[0] - 2.0, (gg_be_b[1] + gg_be_b[3]) / 2.0, kind="control", lang=lang, routing="straight", bidirectional=True)
    gg_ev_b = _draw_card(canvas, rx0 + 10.0, gg_fe_b[3] + 22.0, in_w, ev_cards_h, gg_ev, lang)
    draw_bus_arrow(canvas, rx0 + 10.0 + in_w * 0.28, gg_ev_b[1] - 1.0, rx0 + 10.0 + in_w * 0.28, gg_fe_b[3] + 2.0, kind="data", lang=lang, routing="straight", bidirectional=True)
    draw_bus_arrow(canvas, rx0 + 10.0 + in_w * 0.72, gg_ev_b[1] - 1.0, rx0 + 10.0 + in_w * 0.72, gg_be_b[3] + 2.0, kind="interrupt", lang=lang, routing="straight")

    # Draw Open Cascade Comparison Strip
    ly0 = y0 + upper_h + 12.0
    _draw_group_box(
        canvas,
        PAD_X,
        ly0,
        avail_w,
        lower_h,
        T("白盒对照：开源级联 / 自托管 OLM（完整可控权重与硬件前端，自担 GPU 编排）", "White-Box Baseline: Open Cascade / Self-Hosted OLM (Full Weight Control, Self-Managed GPU)"),
        "output",
        lang,
        badge=T("零云端锁定", "On-Prem / Open"),
    )
    cy = ly0 + 27.0
    cx = PAD_X + 10.0
    c_boxes = []
    for mc in (c1, c2, c3, c4):
        c_boxes.append(_draw_card(canvas, cx, cy, c_nw, c_row_h, mc, lang))
        cx += c_nw + c_node_gap
    for i in range(3):
        a, b = c_boxes[i], c_boxes[i + 1]
        draw_bus_arrow(canvas, a[2] + 1.0, (a[1] + a[3]) / 2.0, b[0] - 2.0, (b[1] + b[3]) / 2.0, kind="data", lang=lang, routing="straight")

    y_cur = ly0 + lower_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="backbone")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-40: HB-04 §2 — MiniCPM-o 4.5 Production Deployment Topology
# ---------------------------------------------------------------------------

def build_arch_40_minicpmo45_gateway_worker_deploy(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-40: MiniCPM-o 4.5 Gateway / Worker / Backend production topology."""
    title_s = pick_text(
        T(
            "MiniCPM-o 4.5 生产级 Gateway / Worker / Backend 部署拓扑",
            "MiniCPM-o 4.5 Production Deployment: Gateway, Worker & Backend",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "HB-04 §2.2–2.3 · 浏览器 WebRTC/WS -> 无状态 Gateway -> 1 Hz Worker 切片与急停 -> Qwen3-8B + tts_thread/t2w_thread 双线程引擎",
            "HB-04 Sec 2.2-2.3 | Browser WebRTC/WS -> Stateless Gateway -> 1 Hz Worker Loop & Barge-In -> Qwen3-8B + tts_thread/t2w_thread",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "故障与扩缩边界：无状态 Gateway 可水平扩容且重启不丢路由配置；单 Worker 绑定单卡 GPU KV（~21.5 GiB），崩溃仅隔离当前会话并由心跳探活自动拉起。",
            "Fault Boundary: Stateless Gateway scales horizontally; each Worker pins a ~21.5 GiB GPU KV session so crashes stay isolated per worker and auto-recover via health checks.",
        ),
        lang,
    )

    avail_w = W - 2 * PAD_X
    # 4 columns: Client | Gateway | Worker | Backend with extra corridor between Worker and Backend
    c_gap = 20.0
    c_gap_wb = 28.0
    w1, w2, w3 = 186.0, 244.0, 266.0
    w4 = avail_w - w1 - w2 - w3 - 2 * c_gap - c_gap_wb  # 336.0
    x1 = PAD_X
    x2 = x1 + w1 + c_gap
    x3 = x2 + w2 + c_gap
    x4 = x3 + w3 + c_gap_wb

    # Col 1: Browser Client
    n_cli = _measure_card(
        w1,
        "input",
        T("客户端浏览器", "Browser Client"),
        [
            T("WebRTC / WSS 音视频接入", "WebRTC / WSS AV capture"),
            T("16 kHz PCM + 1 FPS 视频帧", "16 kHz PCM + 1 FPS frame"),
            T("24 kHz 播放缓冲 + 客户端 AEC", "24 kHz playout + client AEC"),
            T("入口端口：HTTPS/WSS :443", "Port: HTTPS/WSS :443"),
        ],
        lang,
        badge=T("WebRTC / WSS", "WebRTC / WSS"),
        body_size=10.0,
    )

    # Col 2: Gateway (gateway.py + worker_pool.py)
    g_in_w = w2 - 16.0
    n_gw_top = _measure_card(
        g_in_w,
        "encode",
        T("gateway.py (1,574 行)", "gateway.py (1,574 LOC)"),
        [
            T("会话鉴权、TLS 终结与路由", "Auth, TLS & session routing"),
            T("FastAPI / WSS :8000", "FastAPI / WSS :8000"),
        ],
        lang,
        body_size=10.0,
    )
    n_gw_bot = _measure_card(
        g_in_w,
        "encode",
        T("worker_pool.py 调度层", "worker_pool.py Scheduler"),
        [
            T("LRU KV-Cache 会话亲和", "LRU KV-Cache affinity"),
            T("FIFO 队列上限 1000 + EMA 预估", "FIFO cap 1000 + EMA ETA"),
            T("ref_audio_registry + 录制", "ref_audio_registry + rec"),
        ],
        lang,
        badge=T("无状态可重启", "Stateless"),
        body_size=9.9,
    )

    # Col 3: Worker (worker.py + runtime/)
    wk_in_w = w3 - 16.0
    n_wk_top = _measure_card(
        wk_in_w,
        "backbone",
        T("1 Hz <unit> 切片主循环", "1 Hz <unit> Main Loop"),
        [
            T("Whisper 流式 KV + AvgPool1d(5)", "Stream Whisper KV + Pool(5)"),
            T("duplex_prefill -> listen/speak", "duplex_prefill -> action gate"),
            T("发声 <=20 tok/s，禁 Markdown", "Speak <=20 tok/s, no MD"),
        ],
        lang,
        badge=T("worker.py / runtime", "worker.py / runtime"),
        body_size=9.9,
    )
    n_wk_brk = _measure_card(
        wk_in_w,
        "accent_red",
        T("break_event 子片急停", "break_event Sub-Chunk Stop"),
        [
            T("抢话立即置位原子急停标志", "Barge-in sets atomic stop flag"),
            T("清空音频队列 + 回滚投机 KV", "Flush audio + restore KV snap"),
        ],
        lang,
        badge=T("< 0.1 ms 热切模式", "<0.1 ms hot switch"),
        dashed=True,
        body_size=9.9,
    )

    # Col 4: Backend Inference Engine
    bk_in_w = w4 - 16.0
    n_bk_llm = _measure_card(
        bk_in_w,
        "backbone",
        T("Qwen3-8B 主干 + 滑窗 KV", "Qwen3-8B Backbone + Sliding KV"),
        [
            T("持久化多模态 KV + enforce_window", "Persistent KV + enforce_window"),
            T("_realign_rotary_suffix 防溢位", "_realign_rotary_suffix align"),
        ],
        lang,
        badge=T("单卡 ~21.5 GiB", "1xGPU ~21.5 GiB"),
        body_size=9.9,
    )
    t_gap = 24.0
    tw = (bk_in_w - t_gap) / 2.0
    n_bk_tts = _measure_card(
        tw,
        "decode",
        T("tts_thread", "tts_thread"),
        [T("20L TTS LM + RAS", "20L TTS LM + RAS"), T("每 25+1 码刷缓冲", "Flush 25+1 codes")],
        lang,
        title_size=10.3,
        body_size=9.7,
    )
    n_bk_t2w = _measure_card(
        tw,
        "output",
        T("t2w_thread", "t2w_thread"),
        [T("因果 CFM + HiFT", "Causal CFM + HiFT"), T("输出 24 kHz 流", "Emit 24 kHz PCM")],
        lang,
        title_size=10.3,
        body_size=9.7,
    )
    t_row_h = max(n_bk_tts.total_h, n_bk_t2w.total_h)
    n_bk_dual = _measure_card(
        bk_in_w,
        "output",
        T("双后端热选（内部 RPC :9000+）", "Dual Backend (Internal RPC :9000+)"),
        [
            T("Path A: py_backend/server.py (UnifiedProcessor + SileroVAD)", "Path A: py_backend/server.py (UnifiedProcessor + SileroVAD)"),
            T("Path B: C++ llama-omni-server (零 GIL 高密度端侧/服端)", "Path B: C++ llama-omni-server (zero-GIL edge/server)"),
        ],
        lang,
        title_size=10.2,
        body_size=9.6,
    )

    # Calculate unified group heights
    col2_h = 28.0 + n_gw_top.total_h + 12.0 + n_gw_bot.total_h + 12.0
    col3_h = 28.0 + n_wk_top.total_h + 14.0 + n_wk_brk.total_h + 12.0
    col4_h = 28.0 + n_bk_llm.total_h + 14.0 + t_row_h + 12.0 + n_bk_dual.total_h + 10.0
    main_h = max(n_cli.total_h + 40.0, col2_h, col3_h, col4_h)

    # Bottom fault-restart boundary bar
    fault_h = 28.0

    header_end_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    l_roles = ("input", "encode", "backbone", "decode", "output")
    l_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, l_roles, l_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)
    total_h = header_end_y + main_h + 10.0 + fault_h + 10.0 + legend_h + 8.0 + footer_h + 12.0

    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y0 = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Col 1: Client (vertically centered)
    cli_y = y0 + (main_h - n_cli.total_h) / 2.0
    cli_b = _draw_card(canvas, x1, cli_y, w1, n_cli.total_h, n_cli, lang)

    # Col 2: Gateway group
    _draw_group_box(canvas, x2, y0, w2, main_h, T("Gateway 网关层", "Gateway Tier"), "encode", lang, badge=T(":8000", ":8000"))
    gw_top_b = _draw_card(canvas, x2 + 8.0, y0 + 28.0, g_in_w, n_gw_top.total_h, n_gw_top, lang)
    gw_bot_y = y0 + main_h - 10.0 - n_gw_bot.total_h
    gw_bot_b = _draw_card(canvas, x2 + 8.0, gw_bot_y, g_in_w, n_gw_bot.total_h, n_gw_bot, lang)
    draw_bus_arrow(canvas, x2 + w2 / 2.0, gw_top_b[3] + 1.0, x2 + w2 / 2.0, gw_bot_b[1] - 2.0, kind="control", lang=lang, routing="straight", bidirectional=True)

    # Col 3: Worker group
    _draw_group_box(canvas, x3, y0, w3, main_h, T("Worker 进程层", "Worker Tier"), "backbone", lang, badge=T("1 Hz TDM", "1 Hz TDM"))
    wk_top_b = _draw_card(canvas, x3 + 8.0, y0 + 28.0, wk_in_w, n_wk_top.total_h, n_wk_top, lang)
    wk_brk_y = y0 + main_h - 10.0 - n_wk_brk.total_h
    wk_brk_b = _draw_card(canvas, x3 + 8.0, wk_brk_y, wk_in_w, n_wk_brk.total_h, n_wk_brk, lang)
    draw_bus_arrow(canvas, x3 + w3 / 2.0, wk_brk_b[1] - 1.0, x3 + w3 / 2.0, wk_top_b[3] + 2.0, kind="interrupt", lang=lang, routing="straight")

    # Col 4: Backend group
    _draw_group_box(canvas, x4, y0, w4, main_h, T("Backend 推理引擎层", "Backend Engine Tier"), "decode", lang, badge=T("GPU / C++", "GPU / C++"))
    bk_llm_b = _draw_card(canvas, x4 + 8.0, y0 + 28.0, bk_in_w, n_bk_llm.total_h, n_bk_llm, lang)
    t_y = bk_llm_b[3] + 14.0
    bk_tts_b = _draw_card(canvas, x4 + 8.0, t_y, tw, t_row_h, n_bk_tts, lang)
    bk_t2w_b = _draw_card(canvas, x4 + 8.0 + tw + t_gap, t_y, tw, t_row_h, n_bk_t2w, lang)
    bk_dual_y = y0 + main_h - 10.0 - n_bk_dual.total_h
    _draw_card(canvas, x4 + 8.0, bk_dual_y, bk_in_w, n_bk_dual.total_h, n_bk_dual, lang)

    # Internal Backend arrows: LLM -> tts_thread -> t2w_thread
    draw_bus_arrow(canvas, (bk_tts_b[0] + bk_tts_b[2]) / 2.0, bk_llm_b[3] + 1.0, (bk_tts_b[0] + bk_tts_b[2]) / 2.0, bk_tts_b[1] - 2.0, kind="data", lang=lang, routing="straight")
    draw_bus_arrow(canvas, bk_tts_b[2] + 1.0, t_y + t_row_h / 2.0, bk_t2w_b[0] - 2.0, t_y + t_row_h / 2.0, kind="data", lang=lang, routing="straight")

    # Cross-tier arrows (strictly horizontal / orthogonal channels)
    y_gw_mid = (gw_top_b[1] + gw_top_b[3]) / 2.0
    draw_bus_arrow(canvas, cli_b[2] + 1.0, cli_b[1] + n_cli.total_h * 0.35, x2 - 2.0, y_gw_mid, kind="data", lang=lang, routing="h_mid", bidirectional=True)
    draw_bus_arrow(canvas, x2 + w2 + 1.0, y_gw_mid, x3 - 2.0, y_gw_mid, kind="data", lang=lang, routing="straight", bidirectional=True)
    y_bk_mid = (bk_llm_b[1] + bk_llm_b[3]) / 2.0
    draw_bus_arrow(canvas, x3 + w3 + 1.0, y_bk_mid, x4 - 2.0, y_bk_mid, kind="data", lang=lang, routing="straight", bidirectional=True)
    # Interrupt red arrow from Worker break_event -> Backend tts_thread (centered in wide inter-tier corridor)
    brk_via_x = x3 + w3 + c_gap_wb / 2.0
    draw_bus_arrow(
        canvas,
        wk_brk_b[2] + 1.0,
        (wk_brk_b[1] + wk_brk_b[3]) / 2.0,
        bk_tts_b[0] - 2.0,
        t_y + t_row_h * 0.56,
        kind="interrupt",
        lang=lang,
        routing="h_mid",
        via_x=brk_via_x,
    )

    # Fault-restart boundary indicators below the 4 tiers
    fy = y0 + main_h + 10.0
    stateless_w = w1 + c_gap + w2
    stateful_w = w3 + c_gap_wb + w4
    _draw_inline_pill(
        canvas,
        x1,
        fy,
        stateless_w,
        fault_h,
        T("无状态接入与网关边界：水平扩容 · 零 KV 状态 · 毫秒级故障摘除", "Stateless Edge & Gateway: Horizontal scale | zero KV | fast failover"),
        lang,
        fill=ARCH_PALETTE["encode"]["tint"],
        stroke=ARCH_PALETTE["encode"]["stroke"],
        text_fill=ARCH_PALETTE["encode"]["text"],
        size=9.7,
        mono=False,
        dash="5,3",
    )
    _draw_inline_pill(
        canvas,
        x3,
        fy,
        stateful_w,
        fault_h,
        T("有状态 GPU 会话边界：单 Worker 隔离 KV · 崩溃仅断当前连接 · 心跳拉起重启", "Stateful GPU Session Boundary: Per-worker KV isolation | health-check restart"),
        lang,
        fill="#FFF6F5",
        stroke=ACCENT_RED,
        text_fill="#821810",
        size=9.7,
        mono=False,
        dash="5,3",
    )

    y_cur = fy + fault_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="encode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-41: HB-04 §3 — llama.cpp-omni GGUF + CoreML/ANE + 3-Thread + 4000/3500 KV
# ---------------------------------------------------------------------------

def build_arch_41_llamacpp_omni_gguf_threads(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-41: llama.cpp-omni zero-Python 16 GiB edge runtime & sliding-KV anatomy."""
    title_s = pick_text(
        T(
            "llama.cpp-omni 端侧零 Python 16 GiB 部署与滑窗 KV 解剖",
            "llama.cpp-omni Zero-Python 16 GiB Edge Runtime & Sliding-KV Anatomy",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "HB-04 §3 · 五路 GGUF 异构量化 + Apple CoreML/ANE 视觉卸载 + 三线程无锁环形队列 + 4000/3500 双水位 RoPE 后缀左移",
            "HB-04 Sec 3 | 5-Way GGUF + Apple CoreML/ANE Vision Offload + 3-Thread Lock-Free Rings + 4000/3500 Hysteresis KV & RoPE Shift",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "端侧铁律：ANE 仅偏好 FP16/INT8（INT4 易静默回落 Metal）；RoPE 左移 (-500) 须对齐完整 <unit> 边界且仅适用纯 RoPE 主干（不适用线性注意力/SSM）。",
            "Edge Rules: ANE favors FP16/INT8 (INT4 silently falls back to Metal); RoPE shift (-500) must align to full <unit> boundaries and applies to pure-RoPE backbones only (not SSM/linear attn).",
        ),
        lang,
    )

    avail_w = W - 2 * PAD_X
    pane_gap = 14.0
    left_w = 430.0
    right_w = avail_w - left_w - pane_gap  # 656.0
    lx0 = PAD_X
    rx0 = PAD_X + left_w + pane_gap

    # Left Pane: 5 GGUF Weights + CoreML/ANE Offload (compact stacked rows)
    gguf_rows = [
        (
            "encode",
            T("#1 VPM: SigLIP2 ViT + Resampler", "#1 VPM: SigLIP2 ViT + Resampler"),
            T("FP16 -> CoreML/ANE 卸载 (64x4096)", "FP16 -> CoreML/ANE offload (64x4096)"),
        ),
        (
            "encode",
            T("#2 APM: Whisper-medium + 投影", "#2 APM: Whisper-medium + Proj"),
            T("FP16/Q8_0 · 16 kHz 流式 KV 缓存", "FP16/Q8_0 | 16 kHz stream KV"),
        ),
        (
            "backbone",
            T("#3 LLM: Qwen3-8B 主干", "#3 LLM: Qwen3-8B Backbone"),
            T("Q4_K_M (~4.9 GiB) -> Metal GPU", "Q4_K_M (~4.9 GiB) -> Metal GPU"),
        ),
        (
            "decode",
            T("#4 TTS LM: 20L + projector.gguf", "#4 TTS LM: 20L + projector.gguf"),
            T("FP16/Q8_0 · RAS 抑重复 -> Metal", "FP16/Q8_0 | RAS -> Metal GPU"),
        ),
        (
            "output",
            T("#5 Token2Wav: CFM + HiFT (C++)", "#5 Token2Wav: CFM + HiFT (C++)"),
            T("FP16 · 28-tok 滑窗 (25 主+3 前瞻)", "FP16 | 28-tok win (25+3 look)"),
        ),
    ]
    g_row_h = 34.0 if lang == "zh" else 36.0
    g_row_gap = 6.0
    left_h = 28.0 + len(gguf_rows) * g_row_h + (len(gguf_rows) - 1) * g_row_gap + 10.0

    # Right Pane: 3-Thread Lock-Free Ring Queue Pipeline
    r_in_w = right_w - 20.0
    q_w = 64.0
    t_w = (r_in_w - 2 * q_w - 24.0) / 3.0  # ~161 each
    th1 = _measure_card(
        t_w,
        "backbone",
        T("线程 1: 采集/编码 + llm_thread", "T1: Capture/Enc + llm_thread"),
        [
            T("消费 omni_embeds 队列", "Consumes omni_embeds"),
            T("Metal Prefill + Decode", "Metal Prefill + Decode"),
            T("原子 break_event 急停", "Atomic break_event stop"),
        ],
        lang,
        badge=T("llama_mtx", "llama_mtx"),
        title_size=10.2,
        body_size=9.7,
    )
    th2 = _measure_card(
        t_w,
        "decode",
        T("线程 2: tts_thread", "T2: tts_thread"),
        [
            T("投影 LLM 隐态 -> 码本", "Project hidden -> codes"),
            T("维护 RAS 历史防复读", "RAS history anti-repeat"),
            T("每满 25 tok 刷缓冲块", "Flush every 25 tokens"),
        ],
        lang,
        badge=T("25 tok/chunk", "25 tok/chunk"),
        title_size=10.2,
        body_size=9.7,
    )
    th3 = _measure_card(
        t_w,
        "output",
        T("线程 3: t2w_thread", "T3: t2w_thread"),
        [
            T("取 T2WOut 块 (round_idx)", "Pop T2WOut (round_idx)"),
            T("28-tok 因果 CFM + HiFT", "28-tok causal CFM+HiFT"),
            T("24 kHz 实时声卡播音", "24 kHz live playback"),
        ],
        lang,
        badge=T("24 kHz PCM", "24 kHz PCM"),
        title_size=10.2,
        body_size=9.7,
    )
    t_cards_h = max(th1.total_h, th2.total_h, th3.total_h)
    ane_bar_h = 30.0 if lang == "zh" else 34.0
    right_h = 28.0 + t_cards_h + 12.0 + ane_bar_h + 10.0
    upper_h = max(left_h, right_h)

    # Bottom Pane: 4000 / 3500 Dual-Watermark Sliding KV & RoPE Left-Shift Layout
    bar_h = 34.0
    mid_op_h = 28.0
    lower_h = 28.0 + bar_h + 10.0 + mid_op_h + 10.0 + bar_h + 12.0

    header_end_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    l_roles = ("encode", "backbone", "decode", "output")
    l_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, l_roles, l_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)
    total_h = header_end_y + upper_h + 12.0 + lower_h + 10.0 + legend_h + 8.0 + footer_h + 12.0

    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y0 = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Draw Left Pane (5 GGUF)
    _draw_group_box(
        canvas,
        lx0,
        y0,
        left_w,
        upper_h,
        T("五路 GGUF 异构权重（总运存 ~10–12 GiB < 16 GiB）", "5-Way GGUF Weights (~10-12 GiB < 16 GiB)"),
        "encode",
        lang,
        badge=T("零 Python", "Zero-Python"),
    )
    gy = y0 + 27.0
    row_w = left_w - 16.0
    for role, name_t, spec_t in gguf_rows:
        st = role_style(role)
        canvas.rect(lx0 + 8.0, gy, row_w, g_row_h, fill=PALETTE["surface"], stroke=st["stroke"], stroke_width=1.15, rx=5.0)
        canvas.rect(lx0 + 8.0, gy, 4.5, g_row_h, fill=st["stroke"], stroke="none", rx=2.0)
        canvas.text(lx0 + 18.0, gy + g_row_h * 0.34, pick_text(name_t, lang), size=10.1, fill=st["text"], weight=700, anchor="start")
        canvas.text(lx0 + 18.0, gy + g_row_h * 0.72, pick_text(spec_t, lang), size=9.5, fill=PALETTE["ink_2"], mono=True, anchor="start")
        gy += g_row_h + g_row_gap

    # Draw Right Pane (3-Thread Pipeline + Ring Queues)
    _draw_group_box(
        canvas,
        rx0,
        y0,
        right_w,
        upper_h,
        T("三线程无锁环形队列异步流水线（tools/omni/omni.h）", "3-Thread Lock-Free Ring Queue Pipeline (tools/omni/omni.h)"),
        "backbone",
        lang,
        badge=T("稳态节拍 = 最慢级", "Pace = Slowest"),
    )
    tx1 = rx0 + 10.0
    q1x = tx1 + t_w + 6.0
    tx2 = q1x + q_w + 6.0
    q2x = tx2 + t_w + 6.0
    tx3 = q2x + q_w + 6.0
    ty = y0 + 28.0

    b1 = _draw_card(canvas, tx1, ty, t_w, t_cards_h, th1, lang)
    b2 = _draw_card(canvas, tx2, ty, t_w, t_cards_h, th2, lang)
    b3 = _draw_card(canvas, tx3, ty, t_w, t_cards_h, th3, lang)

    # Ring Queue badges between threads
    q_h = 54.0
    qy = ty + (t_cards_h - q_h) / 2.0
    _draw_inline_pill(
        canvas,
        q1x,
        qy,
        q_w,
        q_h,
        T("无锁\n环队 Q1\nhidden", "Ring Q1\nSPSC\nhidden"),
        lang,
        fill=ARCH_PALETTE["input"]["fill"],
        stroke="#2E3A47",
        text_fill="#1C242C",
        size=9.5,
        mono=False,
    )
    _draw_inline_pill(
        canvas,
        q2x,
        qy,
        q_w,
        q_h,
        T("无锁\n环队 Q2\ntoken", "Ring Q2\nSPSC\ntoken"),
        lang,
        fill=ARCH_PALETTE["input"]["fill"],
        stroke="#2E3A47",
        text_fill="#1C242C",
        size=9.5,
        mono=False,
    )
    mid_ty = ty + t_cards_h / 2.0
    canvas.line(b1[2], mid_ty, q1x, mid_ty, stroke="#2E3A47", stroke_width=1.6)
    draw_bus_arrow(canvas, q1x + q_w, mid_ty, b2[0] - 2.0, mid_ty, kind="data", lang=lang, routing="straight")
    canvas.line(b2[2], mid_ty, q2x, mid_ty, stroke="#2E3A47", stroke_width=1.6)
    draw_bus_arrow(canvas, q2x + q_w, mid_ty, b3[0] - 2.0, mid_ty, kind="data", lang=lang, routing="straight")

    # CoreML / ANE Offload callout bar inside Right Pane bottom
    ane_y = y0 + upper_h - 10.0 - ane_bar_h
    _draw_inline_pill(
        canvas,
        rx0 + 10.0,
        ane_y,
        r_in_w,
        ane_bar_h,
        T(
            "Apple Silicon 硬件分流：-DENABLE_COREML=ON 将 FP16 ViT (.mlmodelc) 卸载至 ANE（omni_warmup_ane 预热），与 Metal GPU 上的 LLM/TTS 零争抢",
            "Apple Silicon Offload: -DENABLE_COREML=ON pins FP16 ViT (.mlmodelc) to ANE (omni_warmup_ane), avoiding Metal GPU contention with LLM/TTS",
        ),
        lang,
        fill=ARCH_PALETTE["output"]["fill"],
        stroke=ACCENT_GREEN,
        text_fill=ARCH_PALETTE["output"]["text"],
        size=9.6,
        mono=False,
        dash="5,3",
    )

    # Draw Bottom Pane: 4000 / 3500 Dual-Watermark Sliding KV & RoPE Shift Memory Layout
    by0 = y0 + upper_h + 12.0
    _draw_group_box(
        canvas,
        PAD_X,
        by0,
        avail_w,
        lower_h,
        T("4000 / 3500 双水位迟滞滑窗 KV 与 RoPE 后缀左移内存布局（omni.cpp: sliding_window_enforce）", "4000 / 3500 Dual-Watermark Sliding KV & RoPE Suffix Left-Shift (omni.cpp)"),
        "decode",
        lang,
        badge=T("n_discard = 500", "n_discard = 500"),
    )
    lbl_w = 152.0
    mem_x = PAD_X + 12.0 + lbl_w
    mem_w = avail_w - 24.0 - lbl_w

    # Track A: Before Eviction (hits 4000 high watermark)
    y_a = by0 + 27.0
    canvas.text(PAD_X + 12.0, y_a + bar_h / 2.0, pick_text(T("驱逐前 (达 4000 高水位)", "Before (4000 High)"), lang), size=10.0, fill="#821810", weight=700, anchor="start")
    w_keep = mem_w * 0.17
    w_disc = mem_w * 0.16
    w_surv = mem_w - w_keep - w_disc
    _draw_inline_pill(canvas, mem_x, y_a, w_keep, bar_h, T("[0..n_keep-1]\n永驻系统+音色", "[0..n_keep-1]\nPinned Sys+Ref"), lang, fill=ARCH_PALETTE["output"]["fill"], stroke=ACCENT_GREEN, text_fill=ARCH_PALETTE["output"]["text"], size=9.5, mono=False)
    _draw_inline_pill(canvas, mem_x + w_keep + 2.0, y_a, w_disc - 4.0, bar_h, T("[n_keep..del_end)\n待删最旧 500", "[n_keep..del_end)\nEvict Old 500"), lang, fill="#FCECEB", stroke=ACCENT_RED, text_fill="#821810", size=9.5, mono=False, dash="4,2.5")
    _draw_inline_pill(canvas, mem_x + w_keep + w_disc, y_a, w_surv, bar_h, T("[del_end .. 4000]  近期存活多模态上下文（需整块 RoPE 左移 -500）", "[del_end .. 4000]  Surviving Recent Multimodal Context (must RoPE-shift -500)"), lang, fill=ARCH_PALETTE["backbone"]["fill"], stroke=ARCH_PALETTE["backbone"]["stroke"], text_fill=ARCH_PALETTE["backbone"]["text"], size=9.8, mono=False)

    # Middle Operations strip
    y_op = y_a + bar_h + 10.0
    op1_w = mem_w * 0.45
    op2_w = mem_w - op1_w - 12.0
    _draw_inline_pill(
        canvas,
        mem_x,
        y_op,
        op1_w,
        mid_op_h,
        T("[1] llama_memory_seq_rm(0, n_keep, del_end) 删旧块", "[1] llama_memory_seq_rm(0, n_keep, del_end) evict"),
        lang,
        fill="#FFF6F5",
        stroke=ACCENT_RED,
        text_fill="#821810",
        size=9.5,
        mono=True,
    )
    _draw_inline_pill(
        canvas,
        mem_x + op1_w + 12.0,
        y_op,
        op2_w,
        mid_op_h,
        T("[2] llama_memory_seq_add(0, del_end, n_past, -500) 左移防乱码", "[2] llama_memory_seq_add(0, del_end, n_past, -500) RoPE shift"),
        lang,
        fill=ARCH_PALETTE["backbone"]["tint"],
        stroke=ARCH_PALETTE["backbone"]["stroke"],
        text_fill=ARCH_PALETTE["backbone"]["text"],
        size=9.5,
        mono=True,
    )

    # Track B: After Eviction (drops to 3500 low watermark)
    y_b = y_op + mid_op_h + 10.0
    canvas.text(PAD_X + 12.0, y_b + bar_h / 2.0, pick_text(T("驱逐后 (回 3500 低水位)", "After (3500 Low)"), lang), size=10.0, fill=ACCENT_GREEN, weight=700, anchor="start")
    w_free = w_disc
    _draw_inline_pill(canvas, mem_x, y_b, w_keep, bar_h, T("[0..n_keep-1]\n永驻锚点不变", "[0..n_keep-1]\nPinned Intact"), lang, fill=ARCH_PALETTE["output"]["fill"], stroke=ACCENT_GREEN, text_fill=ARCH_PALETTE["output"]["text"], size=9.5, mono=False)
    _draw_inline_pill(canvas, mem_x + w_keep + 2.0, y_b, w_surv - 2.0, bar_h, T("[n_keep .. 3500]  左移紧贴系统提示，零 RoPE 相对距离空洞", "[n_keep .. 3500]  Left-shifted flush with system prompt (zero RoPE gap)"), lang, fill=ARCH_PALETTE["backbone"]["fill"], stroke=ARCH_PALETTE["backbone"]["stroke"], text_fill=ARCH_PALETTE["backbone"]["text"], size=9.8, mono=False)
    _draw_inline_pill(canvas, mem_x + w_keep + w_surv + 2.0, y_b, w_free - 2.0, bar_h, T("[3500..4000]\n500 槽滞回带", "[3500..4000]\n500 Hysteresis"), lang, fill=PALETTE["panel"], stroke="#A89F91", text_fill="#5C5346", size=9.5, mono=False, dash="4,2.5")

    y_cur = by0 + lower_h + 10.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="decode")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# ARCH-42: HB-04 §4 — Gander Dual-Brain + TaskLedger Fence + Stdio MCP
# ---------------------------------------------------------------------------

def build_arch_42_gander_taskledger_mcp_arch(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    """ARCH-42: Gander dual-brain orchestration, TaskLedger generation fence & Stdio MCP."""
    title_s = pick_text(
        T(
            "Gander 双脑协同、TaskLedger 代际围栏与 Stdio MCP 源码拓扑",
            "Gander Dual-Brain Orchestration, TaskLedger Generation Fence & Stdio MCP",
        ),
        lang,
    )
    sub_s = pick_text(
        T(
            "HB-04 §4 · AEC3+Opus -> 1 s 因果小脑 || 异步前脑三原语 -> TaskLedger (gen_id) 红线拦截旧代回执 -> Stdio MCP 沙盒",
            "HB-04 Sec 4 | AEC3+Opus -> 1 s Causal Forebrain || Async Planner -> TaskLedger (gen_id) Stale Fence -> Stdio MCP Sandbox",
        ),
        lang,
    )
    foot_s = pick_text(
        T(
            "安全与幂等边界：主重定向 task_send(main) 原子递增 gen_id 并拦截旧代回调（只读 fork 不变）；但外部写操作仍须配幂等键与审批门，围栏无法回滚已落库副作用。",
            "Idempotency Boundary: task_send(main) atomically bumps gen_id to drop stale callbacks (read-only fork keeps gen_id); external writes still require idempotency keys and approval gates.",
        ),
        lang,
    )

    avail_w = W - 2 * PAD_X
    c_gap = 20.0
    # 4 columns: Input (195) | Dual-Brain (295) | TaskLedger Fence (340) | Stdio MCP (210) -> sum + 60 = 1100
    w1, w2, w3 = 195.0, 295.0, 340.0
    w4 = avail_w - w1 - w2 - w3 - 3 * c_gap  # 210.0
    x1 = PAD_X
    x2 = x1 + w1 + c_gap
    x3 = x2 + w2 + c_gap
    x4 = x3 + w3 + c_gap

    # Col 1: Client AEC3 + Dual-Track Input
    c1_top = _measure_card(
        w1,
        "input",
        T("客户端 AEC3 + Opus", "Client AEC3 + Opus"),
        [
            T("WebRTC 语音/屏幕双流", "WebRTC voice + screen"),
            T("回声消除防自激误打断", "AEC3 prevents self-barge"),
        ],
        lang,
        badge=T("16 kHz / 1 FPS", "16 kHz / 1 FPS"),
        body_size=9.9,
    )
    c1_bot = _measure_card(
        w1,
        "encode",
        T("双轨可信时间线", "Dual-Track Timeline"),
        [
            T("原始波形 -> 因果小脑", "Raw PCM -> Forebrain"),
            T("faster-whisper-large-v3", "faster-whisper-large-v3"),
            T("media_timeline 对齐帧", "media_timeline sync"),
        ],
        lang,
        badge=T("asr_process.py", "asr_process.py"),
        body_size=9.8,
    )

    # Col 2: Dual-Brain Parallel Group
    b_in_w = w2 - 16.0
    c2_fast = _measure_card(
        b_in_w,
        "encode",
        T("1 s 因果小脑（快环 · MiniCPM-o 4.5）", "1 s Causal Forebrain (MiniCPM-o 4.5)"),
        [
            T("1 Hz 轮次决策、自然回馈与过渡垫话", "1 Hz turn-taking, backchannels & fillers"),
            T("~200 ms 抢话退让 (listen/speak/stop)", "~200 ms barge-in yield (listen/speak)"),
        ],
        lang,
        badge=T("lean_realtime.py", "lean_realtime.py"),
        body_size=9.8,
    )
    c2_slow = _measure_card(
        b_in_w,
        "backbone",
        T("前脑推理规划（异步慢环 · 2–15 s）", "Async Planner Brain (Slow | 2-15 s)"),
        [
            T("三原语：task_start(启) / task_send(改/叉) / task_resolve(消/批)", "3 Primitives: task_start / task_send(main|fork) / task_resolve"),
            T("coordination.py 四策略控制播报/澄清", "coordination.py 4 policies (Notify/Ask/Auth/Deliver)"),
        ],
        lang,
        badge=T("codex app-server", "codex app-server"),
        body_size=9.8,
    )

    # Col 3: TaskLedger Generation Fence (Core Highlight)
    f_in_w = w3 - 16.0
    c3_model = _measure_card(
        f_in_w,
        "backbone",
        T("TaskLedger 事务账本 (supervision.py)", "TaskLedger Store (supervision.py)"),
        [
            T("对象分层：Projects -> Tasks -> Runs -> Events -> Deliveries", "Hierarchy: Projects -> Tasks -> Runs -> Events -> Deliveries"),
            T("主改向 task_send(main) 递增 gen_id；只读 fork 保持不变", "Main redirect bumps gen_id; read-only fork preserves gen_id"),
        ],
        lang,
        body_size=9.8,
    )
    # Fence Gate visualization box height
    fence_gate_h = 144.0 if lang == "zh" else 154.0

    # Col 4: Stdio MCP Server Sandbox
    m_in_w = w4 - 16.0
    c4_mcp = _measure_card(
        m_in_w,
        "output",
        T("Stdio MCP 工具沙盒", "Stdio MCP Sandbox"),
        [
            T("worker_tool_router 鉴权", "worker_tool_router auth"),
            T("[1] context_fetch 拉工件", "[1] context_fetch state"),
            T("[2] memory_search 记搜", "[2] memory_search hist"),
            T("[3] share 推里程碑播报", "[3] share verified note"),
        ],
        lang,
        badge=T("worker_tools_mcp.py", "worker_tools_mcp.py"),
        body_size=9.8,
    )
    c4_perm = _measure_card(
        m_in_w,
        "decode",
        T("权限与写操作护栏", "Write & Approval Gate"),
        [
            T("request_permission 绑 gen_id", "request_permission(gen_id)"),
            T("外部写配幂等键防重放", "Idempotency key on writes"),
        ],
        lang,
        badge=T("task_resolve", "task_resolve"),
        body_size=9.7,
    )

    col1_h = c1_top.total_h + 14.0 + c1_bot.total_h
    col2_h = 28.0 + c2_fast.total_h + 14.0 + c2_slow.total_h + 10.0
    col3_h = 28.0 + c3_model.total_h + 12.0 + fence_gate_h + 10.0
    col4_h = 28.0 + c4_mcp.total_h + 12.0 + c4_perm.total_h + 10.0
    main_h = max(col1_h + 10.0, col2_h, col3_h, col4_h)

    header_end_y = _estimate_header_height(title_s, sub_s, W, PAD_X, lang)
    l_roles = ("input", "encode", "backbone", "decode", "output")
    l_lines = ("data", "control", "interrupt")
    legend_h = _estimate_legend_height(W, PAD_X, lang, l_roles, l_lines)
    footer_h = _estimate_footer_height(foot_s, W, PAD_X, lang)
    total_h = header_end_y + main_h + 12.0 + legend_h + 8.0 + footer_h + 12.0

    canvas = ArchSvgCanvas(W, total_h, title=title_s, desc=sub_s, lang=lang)
    y0 = canvas.draw_arch_header(title_s, sub_s, pad_x=PAD_X)

    # Col 1: Input
    c1t_y = y0 + (main_h - col1_h) / 2.0
    c1t_b = _draw_card(canvas, x1, c1t_y, w1, c1_top.total_h, c1_top, lang)
    c1b_b = _draw_card(canvas, x1, c1t_b[3] + 14.0, w1, c1_bot.total_h, c1_bot, lang)
    draw_bus_arrow(canvas, x1 + w1 / 2.0, c1t_b[3] + 1.0, x1 + w1 / 2.0, c1b_b[1] - 2.0, kind="data", lang=lang, routing="straight")

    # Col 2: Dual-Brain Parallel Group
    _draw_group_box(canvas, x2, y0, w2, main_h, T("双脑并行协同（快声 || 慢规划）", "Dual-Brain Parallel (Fast || Slow)"), "backbone", lang, badge=T("无阻塞", "Non-Blocking"))
    c2f_b = _draw_card(canvas, x2 + 8.0, y0 + 28.0, b_in_w, c2_fast.total_h, c2_fast, lang)
    c2s_y = y0 + main_h - 10.0 - c2_slow.total_h
    c2s_b = _draw_card(canvas, x2 + 8.0, c2s_y, b_in_w, c2_slow.total_h, c2_slow, lang)
    draw_bus_arrow(canvas, x2 + w2 / 2.0, c2f_b[3] + 1.0, x2 + w2 / 2.0, c2s_b[1] - 2.0, kind="control", lang=lang, routing="straight", bidirectional=True)

    # Col 3: TaskLedger Generation Fence Group
    _draw_group_box(canvas, x3, y0, w3, main_h, T("TaskLedger 代际围栏（gen_id）", "TaskLedger Generation Fence"), "accent_red", lang, badge=T("2,117 行", "2,117 LOC"))
    c3m_b = _draw_card(canvas, x3 + 8.0, y0 + 28.0, f_in_w, c3_model.total_h, c3_model, lang)

    # Inside Fence Gate Box
    fg_y = y0 + main_h - 10.0 - fence_gate_h
    fg_x = x3 + 8.0
    canvas.rect(fg_x, fg_y, f_in_w, fence_gate_h, fill="#FFFFFF", stroke=ACCENT_RED, stroke_width=1.35, rx=6.5, dash="5,3")
    canvas.rect(fg_x + 1.0, fg_y + 1.0, f_in_w - 2.0, 22.0, fill="#FCECEB", stroke="none", rx=5.5)
    canvas.text(
        fg_x + f_in_w / 2.0,
        fg_y + 12.0,
        pick_text(T("执行代际校验门：event_gen == active.gen_id ?", "Generation Check Gate: event_gen == active.gen_id ?"), lang),
        size=10.0,
        fill="#821810",
        weight=700,
        anchor="middle",
    )

    # Top timeline bar inside gate: gen_id 1 -> barge-in redirect -> gen_id 2
    g_step_y = fg_y + 28.0
    g_step_h = 30.0 if lang == "zh" else 34.0
    _draw_inline_pill(
        canvas,
        fg_x + 8.0,
        g_step_y,
        f_in_w - 16.0,
        g_step_h,
        T("task_start -> gen_id=1  |  用户改口 task_send(main) -> gen_id=2", "task_start -> gen_id=1  |  User redirect (main) -> gen_id=2"),
        lang,
        fill=ARCH_PALETTE["backbone"]["tint"],
        stroke=ARCH_PALETTE["backbone"]["stroke"],
        text_fill=ARCH_PALETTE["backbone"]["text"],
        size=9.5,
        mono=False,
    )

    # Two outcome rows inside gate: PASS (green) & STALE DROPPED (red dashed)
    row_h = (fence_gate_h - 46.0 - g_step_h) / 2.0
    pass_y = g_step_y + g_step_h + 6.0
    drop_y = pass_y + row_h + 6.0
    _draw_inline_pill(
        canvas,
        fg_x + 8.0,
        pass_y,
        f_in_w - 16.0,
        row_h,
        T("[放行] 新代回执 event_gen=2 == 2 -> 写入 Deliveries 回注播报", "[PASS] Fresh event_gen=2 == 2 -> Deliveries -> spoken reply"),
        lang,
        fill=ARCH_PALETTE["output"]["fill"],
        stroke=ACCENT_GREEN,
        text_fill=ARCH_PALETTE["output"]["text"],
        size=9.5,
        mono=False,
    )
    _draw_inline_pill(
        canvas,
        fg_x + 8.0,
        drop_y,
        f_in_w - 16.0,
        row_h,
        T("[红线丢弃] 旧代迟到 event_gen=1 != 2 -> STALE_EVENT_DROPPED", "[DROP] Stale event_gen=1 != 2 -> STALE_EVENT_DROPPED"),
        lang,
        fill="#FCECEB",
        stroke=ACCENT_RED,
        text_fill="#821810",
        size=9.5,
        mono=False,
        dash="4,2.5",
    )

    # Col 4: Stdio MCP Sandbox Group
    _draw_group_box(canvas, x4, y0, w4, main_h, T("Stdio MCP 沙盒", "Stdio MCP Sandbox"), "output", lang, badge=T("解耦工具", "Tools"))
    c4m_b = _draw_card(canvas, x4 + 8.0, y0 + 28.0, m_in_w, c4_mcp.total_h, c4_mcp, lang)
    c4p_y = y0 + main_h - 10.0 - c4_perm.total_h
    c4p_b = _draw_card(canvas, x4 + 8.0, c4p_y, m_in_w, c4_perm.total_h, c4_perm, lang)
    draw_bus_arrow(canvas, x4 + w4 / 2.0, c4m_b[3] + 1.0, x4 + w4 / 2.0, c4p_b[1] - 2.0, kind="control", lang=lang, routing="straight", bidirectional=True)

    # Cross-column wiring (strictly orthogonal / horizontal)
    # Col 1 -> Col 2 (raw wave to forebrain, ASR transcript to planner)
    draw_bus_arrow(canvas, c1t_b[2] + 1.0, (c1t_b[1] + c1t_b[3]) / 2.0, x2 - 2.0, (c2f_b[1] + c2f_b[3]) / 2.0, kind="data", lang=lang, routing="h_mid")
    draw_bus_arrow(canvas, c1b_b[2] + 1.0, (c1b_b[1] + c1b_b[3]) / 2.0, x2 - 2.0, (c2s_b[1] + c2s_b[3]) / 2.0, kind="data", lang=lang, routing="h_mid")
    # Col 2 -> Col 3 (3 primitives & redirect)
    y_23_top = (c2f_b[1] + c2f_b[3]) / 2.0
    draw_bus_arrow(canvas, x2 + w2 + 1.0, y_23_top, x3 - 2.0, y_23_top, kind="control", lang=lang, routing="straight", bidirectional=True)
    y_23_bot = (c2s_b[1] + c2s_b[3]) / 2.0
    draw_bus_arrow(canvas, x2 + w2 + 1.0, y_23_bot, x3 - 2.0, y_23_bot, kind="data", lang=lang, routing="straight")
    # Col 3 <-> Col 4 (MCP execution & stale callback red dashed return)
    y_34_top = (c3m_b[1] + c3m_b[3]) / 2.0
    draw_bus_arrow(canvas, x3 + w3 + 1.0, y_34_top, x4 - 2.0, y_34_top, kind="data", lang=lang, routing="straight", bidirectional=True)
    y_34_bot = drop_y + row_h / 2.0
    draw_bus_arrow(canvas, x4 - 1.0, y_34_bot, x3 + w3 + 2.0, y_34_bot, kind="interrupt", lang=lang, routing="straight")

    y_cur = y0 + main_h + 12.0
    y_cur = draw_arch_legend_bar(canvas, y_cur, lang=lang, roles=l_roles, lines=l_lines, pad_x=PAD_X) + 8.0
    canvas.draw_arch_footer(foot_s, y_cur, pad_x=PAD_X, role="accent_red")
    return canvas.to_svg(), canvas


# ---------------------------------------------------------------------------
# Exported Module Specs Registry
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]] = [
    ("svg_arch_hb02_v2a_mmaudio_thinksound_samaudio.svg", build_arch_37_v2a_mmaudio_thinksound_samaudio),
    ("svg_arch_hb03_msswift_verlomni_zero_topology.svg", build_arch_38_msswift_verlomni_zero_topology),
    ("svg_arch_hb04_closed_omni_contracts.svg", build_arch_39_closed_omni_contracts),
    ("svg_arch_hb04_minicpmo45_gateway_worker_deploy.svg", build_arch_40_minicpmo45_gateway_worker_deploy),
    ("svg_arch_hb04_llamacpp_omni_gguf_threads.svg", build_arch_41_llamacpp_omni_gguf_threads),
    ("svg_arch_hb04_gander_taskledger_mcp_arch.svg", build_arch_42_gander_taskledger_mcp_arch),
]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/w2_7_audit")
    all_errors: list[str] = []
    for lang in ("zh", "en"):
        lang_dir = out_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        for fname, builder in SPECS:
            svg_text, canvas = builder(lang)
            max_h = HEIGHT_LIMITS[fname][lang]
            errs = validate_arch_svg(
                svg_text,
                canvas,
                lang=lang,
                expected_width=W,
                max_height=max_h,
            )
            (lang_dir / fname).write_text(svg_text, encoding="utf-8")
            status = "OK" if not errs else f"FAIL ({len(errs)})"
            print(f"[{lang}] {fname}: {canvas.width:.0f}x{canvas.height:.1f} (limit {max_h:.0f}) -> {status}")
            for e in errs:
                print(f"    ERR: {e}")
                all_errors.append(f"[{lang}] {fname}: {e}")
    raise SystemExit(1 if all_errors else 0)
