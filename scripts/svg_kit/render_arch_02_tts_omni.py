#!/usr/bin/env python3
"""Native bilingual system architecture SVG renderer — Wave 2 Slice 02 (ARCH-07 to ARCH-12).

Covers Chapters 05-07 (TTS & Conversational Synthesis, Multistream Omni Backbones,
and Audio Understanding & Paralinguistic Perception):
  - ARCH-07: svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg
  - ARCH-08: svg_arch_ch05_f5tts_maskgct_kokoro.svg
  - ARCH-09: svg_arch_ch06_llama_omni_mini_omni.svg
  - ARCH-10: svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg
  - ARCH-11: svg_arch_ch06_qwen_omni_evolution_25_to_35.svg
  - ARCH-12: svg_arch_ch07_lalm_clap_af3_emotion2vec.svg

Exports ``SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]]``.
"""
from __future__ import annotations

from typing import Callable

from scripts.svg_kit.arch_primitives import (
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
)


# ---------------------------------------------------------------------------
# ARCH-07 (Ch05 §5.1): CosyVoice 2/3 vs Qwen3-TTS-12Hz vs VALL-E
# Budget: W=1140.0, H_zh <= 580, H_en <= 670
# ---------------------------------------------------------------------------

def build_arch07_cosyvoice3_qwen3tts_pipeline(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "自回归与混合流式 TTS 两代旗舰架构对照：CosyVoice 2/3、Qwen3-TTS 与 VALL-E",
            "Autoregressive & Hybrid Streaming TTS: CosyVoice 2/3, Qwen3-TTS, and VALL-E",
        ),
        subtitle=T(
            "对比单码本混合流匹配（25 Hz FSQ + CFM）、双轨多码本因果直出（12.5 Hz MTP）与初代 AR+NAR 范式",
            "Comparing single-codebook hybrid CFM (25 Hz FSQ), dual-track causal Code2Wav (12.5 Hz MTP), and classic AR+NAR",
        ),
        mode="lanes",
        lane_gap=11.0,
        systems=[
            TopologySystem(
                name=T("CosyVoice 2 / 3", "CosyVoice 2 / 3"),
                subtitle=T("混合流式 AR + CFM", "Hybrid Streaming AR+CFM"),
                highlight_badge=T("150 ms 首包 · 0.5B 开源", "150 ms TTFA | 0.5B OSS"),
                highlight_role="encode",
                accent_role="encode",
                summary=T(
                    "双向交错流式输入；DiffRO/RL 对齐；区分闭源 1.5B 与开源 0.5B-2512",
                    "Bidirectional interleaved input; DiffRO/RL aligned; closed 1.5B vs Apache-2.0 0.5B",
                ),
                nodes=[
                    CompareNode(
                        id="cv_in",
                        role="input",
                        title=T("文本 + 参考音", "Text + Ref Audio"),
                        lines=[T("3 s 提示音频", "3 s prompt clip")],
                        width_weight=0.90,
                    ),
                    CompareNode(
                        id="cv_ar",
                        role="backbone",
                        title=T("5:15 双向流式 AR LLM", "5:15 Bi-Stream AR LLM"),
                        lines=[T("文/音块交错续写", "Text/audio chunk AR")],
                        badge=T("25 Hz FSQ", "25 Hz FSQ"),
                        width_weight=1.16,
                    ),
                    CompareNode(
                        id="cv_cfm",
                        role="decode",
                        title=T("分块因果 OT-CFM", "Chunk-Causal OT-CFM"),
                        lines=[T("语义码 -> 梅尔谱", "Semantic -> Mel")],
                        badge=T("流式分块 ODE", "Chunked ODE"),
                        width_weight=1.08,
                    ),
                    CompareNode(
                        id="cv_voc",
                        role="output",
                        title=T("HiFTNet 声码", "HiFTNet Vocoder"),
                        lines=[T("24 kHz 流式波形", "24 kHz stream PCM")],
                        width_weight=0.96,
                    ),
                ],
                links=[
                    CompareLink("cv_in", "cv_ar", "data"),
                    CompareLink("cv_ar", "cv_cfm", "data", tensor_pill=T("25 Hz 码", "25 Hz tok")),
                    CompareLink("cv_cfm", "cv_voc", "data"),
                ],
            ),
            TopologySystem(
                name=T("Qwen3-TTS-12Hz", "Qwen3-TTS-12Hz"),
                subtitle=T("纯离散双轨 + 因果直出", "Dual-Track + Causal Conv"),
                highlight_badge=T("免多步 ODE · vLLM 友好", "Zero ODE | vLLM-Ready"),
                highlight_role="backbone",
                accent_role="backbone",
                summary=T(
                    "纯离散一步直出低首包；同系列另提供 25 Hz 单码本 + 分块流匹配版",
                    "Direct causal waveform without ODE; sibling 25 Hz variant uses chunked CFM",
                ),
                nodes=[
                    CompareNode(
                        id="q3_in",
                        role="input",
                        title=T("流式文本+参考", "Stream Text + Ref"),
                        lines=[T("2-5 字即可起播", "Start on 2-5 tok")],
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="q3_ar",
                        role="backbone",
                        title=T("双轨 AR + MTP (16-cb)", "Dual-Track AR + MTP"),
                        lines=[T("主码 CB0 + 15 层 RVQ", "CB0 + 15 RVQ layers")],
                        badge=T("12.5 Hz 16-cb", "12.5 Hz 16-cb"),
                        width_weight=1.20,
                    ),
                    CompareNode(
                        id="q3_dec",
                        role="decode",
                        title=T("因果卷积 Code2Wav", "Causal Conv Code2Wav"),
                        lines=[T("轻量解码免 ODE", "Direct conv, no ODE")],
                        badge=T("另含 25Hz CFM 版", "Alt 25Hz CFM"),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="q3_out",
                        role="output",
                        title=T("24 kHz 波形", "24 kHz Live PCM"),
                        lines=[T("低首包单步吐帧", "Low-TTFA per frame")],
                        width_weight=0.90,
                    ),
                ],
                links=[
                    CompareLink("q3_in", "q3_ar", "data"),
                    CompareLink("q3_ar", "q3_dec", "data", tensor_pill=T("12.5 Hz", "12.5 Hz")),
                    CompareLink("q3_dec", "q3_out", "data"),
                ],
            ),
            TopologySystem(
                name=T("VALL-E / VALL-E 2", "VALL-E / VALL-E 2"),
                subtitle=T("初代 AR + NAR 范式", "Classic AR + NAR Split"),
                highlight_badge=T("整句级 · RAS 抑卡带", "Utterance | RAS Guard"),
                highlight_role="decode",
                accent_role="decode",
                summary=T(
                    "奠定离散编解码续写范式；VALL-E 2 加 RAS 抑制重复环路，整句解码非流式",
                    "Pioneered discrete codec prompting; VALL-E 2 adds RAS against loops; non-streaming",
                ),
                nodes=[
                    CompareNode(
                        id="ve_in",
                        role="input",
                        title=T("音素 + 3 s 提示", "Phoneme + 3 s Ref"),
                        lines=[T("EnCodec 提示码", "EnCodec prompt")],
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="ve_ar",
                        role="backbone",
                        title=T("AR 解码器 (CB1)", "AR Decoder (CB1)"),
                        lines=[T("自回归韵律与时长", "AR prosody & dur")],
                        badge=T("RAS 重复抑制", "RAS Sampling"),
                        width_weight=1.10,
                    ),
                    CompareNode(
                        id="ve_nar",
                        role="decode",
                        title=T("NAR 迭代 (CB2..8)", "NAR Iterative (CB2..8)"),
                        lines=[T("逐层并行补齐残差", "Parallel residual fill")],
                        badge=T("7 轮全句并行", "7-pass full-utt"),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="ve_out",
                        role="output",
                        title=T("EnCodec 波形", "EnCodec Audio"),
                        lines=[T("整句完成后输出", "Emit after full pass")],
                        width_weight=0.92,
                    ),
                ],
                links=[
                    CompareLink("ve_in", "ve_ar", "data"),
                    CompareLink("ve_ar", "ve_nar", "data", tensor_pill=T("CB1 序列", "CB1 seq")),
                    CompareLink("ve_nar", "ve_out", "data"),
                ],
            ),
        ],
        footer=T(
            "演进主线：从整句级 AR+NAR（VALL-E）走向 5:15 双向流式分块 CFM（CosyVoice 2/3），再至 12.5 Hz 双轨 MTP 因果卷积直出（Qwen3-TTS-12Hz）。",
            "Evolution: utterance-level AR+NAR (VALL-E) -> 5:15 bidirectional chunked CFM (CosyVoice 2/3) -> 12.5 Hz dual-track MTP + causal Code2Wav (Qwen3-TTS-12Hz).",
        ),
        footer_role="encode",
        legend_roles=("input", "backbone", "decode", "output"),
        legend_lines=("data",),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-08 (Ch05 §5.2): F5-TTS vs MaskGCT vs ZipVoice & Kokoro-82M
# Budget: W=1140.0, H_zh <= 560, H_en <= 650
# ---------------------------------------------------------------------------

def build_arch08_f5tts_maskgct_kokoro(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "非自回归、免对齐流匹配与轻量 TTS 三路线：F5-TTS、MaskGCT 与 ZipVoice / Kokoro-82M",
            "Non-AR Alignment-Free Flow Matching & Edge TTS: F5-TTS, MaskGCT, ZipVoice & Kokoro-82M",
        ),
        subtitle=T(
            "绕开显式音素时长对齐，覆盖直线速度场（OT-CFM）、两阶段余弦掩码生成与 82M 无扩散极速前馈",
            "Bypassing explicit duration alignment via OT-CFM velocity fields, two-stage masked generation, and 82M diffusion-free synthesis",
        ),
        mode="lanes",
        lane_gap=11.0,
        systems=[
            TopologySystem(
                name=T("F5-TTS", "F5-TTS"),
                subtitle=T("免对齐流匹配 DiT", "Alignment-Free DiT CFM"),
                highlight_badge=T("Sway + Dual-CFG", "Sway + Dual-CFG"),
                highlight_role="backbone",
                accent_role="backbone",
                summary=T(
                    "以 <filler> 对齐文本与声学长度；Sway 前密后疏采样；默认 32 NFE",
                    "Pads text with <filler> to match mel length; Sway sampling; 32 NFE default",
                ),
                nodes=[
                    CompareNode(
                        id="f5_in",
                        role="input",
                        title=T("文本 + <filler>", "Text + <filler>"),
                        lines=[T("补齐对齐免时长", "Pad, zero aligner")],
                        width_weight=0.95,
                    ),
                    CompareNode(
                        id="f5_conv",
                        role="encode",
                        title=T("ConvNeXt V2 精修", "ConvNeXt V2 Refiner"),
                        lines=[T("平滑文本帧特征", "Smooth text feats")],
                        width_weight=0.98,
                    ),
                    CompareNode(
                        id="f5_dit",
                        role="backbone",
                        title=T("掩码 DiT + Sway 采样", "Masked DiT + Sway"),
                        lines=[T("OT-CFM + Dual-CFG", "OT-CFM + Dual-CFG")],
                        badge=T("32 NFE 直线流", "32 NFE Flow"),
                        width_weight=1.18,
                    ),
                    CompareNode(
                        id="f5_voc",
                        role="output",
                        title=T("Vocos 声码器", "Vocos Vocoder"),
                        lines=[T("梅尔谱 -> 波形", "Mel -> Hi-Fi PCM")],
                        width_weight=0.94,
                    ),
                ],
                links=[
                    CompareLink("f5_in", "f5_conv", "data"),
                    CompareLink("f5_conv", "f5_dit", "data"),
                    CompareLink("f5_dit", "f5_voc", "data", tensor_pill=T("梅尔谱", "Mel")),
                ],
            ),
            TopologySystem(
                name=T("MaskGCT", "MaskGCT"),
                subtitle=T("两阶段掩码生成", "Two-Stage Masked Gen"),
                highlight_badge=T("余弦解蔽 · 免对齐", "Cosine Unmask | NAR"),
                highlight_role="encode",
                accent_role="encode",
                summary=T(
                    "零自回归暴露偏差；两阶段按余弦掩码率并行解蔽语义码与声学码",
                    "Eliminates AR exposure bias via two-stage cosine-schedule parallel unmasking",
                ),
                nodes=[
                    CompareNode(
                        id="mg_in",
                        role="input",
                        title=T("文本 + 参考提示", "Text + Ref Prompt"),
                        lines=[T("免显式音素对齐", "No phoneme align")],
                        width_weight=0.96,
                    ),
                    CompareNode(
                        id="mg_s1",
                        role="backbone",
                        title=T("Stage 1: 文本 -> 语义码", "Stage 1: Text -> Sem"),
                        lines=[T("双向 Transformer 解蔽", "Bi-Dir unmasking")],
                        badge=T("余弦掩码率", "Cosine Schedule"),
                        width_weight=1.15,
                    ),
                    CompareNode(
                        id="mg_s2",
                        role="decode",
                        title=T("Stage 2: 语义 -> 声学码", "Stage 2: Sem -> Acous"),
                        lines=[T("并行补齐多层声学码", "Parallel multi-CB")],
                        badge=T("无自回归漂移", "Zero AR Drift"),
                        width_weight=1.15,
                    ),
                    CompareNode(
                        id="mg_out",
                        role="output",
                        title=T("编解码器输出", "Codec Waveform"),
                        lines=[T("高自然度零样本", "High naturalness")],
                        width_weight=0.88,
                    ),
                ],
                links=[
                    CompareLink("mg_in", "mg_s1", "data"),
                    CompareLink("mg_s1", "mg_s2", "data", tensor_pill=T("语义码", "Sem tok")),
                    CompareLink("mg_s2", "mg_out", "data"),
                ],
            ),
            TopologySystem(
                name=T("ZipVoice & Kokoro-82M", "ZipVoice & Kokoro-82M"),
                subtitle=T("蒸馏极速与 82M 端侧", "Distilled & 82M Edge"),
                highlight_badge=T("4 NFE / 82M CPU", "4 NFE / 82M CPU"),
                highlight_role="output",
                accent_role="output",
                summary=T(
                    "ZipVoice-Distill 4 NFE 提速 23.8x；Kokoro-82M 无扩散纯 CPU 超实时（Apache-2.0）",
                    "ZipVoice-Distill cuts to 4 NFE (23.8x); Kokoro-82M runs faster-than-RT on CPU (Apache-2.0)",
                ),
                nodes=[
                    CompareNode(
                        id="zk_in",
                        role="input",
                        title=T("文本 / G2P 前端", "Text / G2P Front"),
                        lines=[T("轻量音素规整", "Fast text/G2P")],
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="zk_zip",
                        role="encode",
                        title=T("路线 A: ZipVoice 蒸馏", "Path A: ZipVoice CFM"),
                        lines=[T("平均速度蒸馏 4 步", "Mean-flow 4-step")],
                        badge=T("4 NFE · 23.8x", "4 NFE | 23.8x"),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="zk_kok",
                        role="decode",
                        title=T("路线 B: Kokoro-82M", "Path B: Kokoro-82M"),
                        lines=[T("前馈 StyleTTS 无扩散", "Diffusion-free 82M")],
                        badge=T("Apache-2.0 端侧", "Apache-2.0 Edge"),
                        width_weight=1.10,
                    ),
                    CompareNode(
                        id="zk_out",
                        role="output",
                        title=T("端侧流式波形", "Edge Stream PCM"),
                        lines=[T("纯 CPU 远超实时", "Pure CPU >> RT")],
                        width_weight=0.92,
                    ),
                ],
                links=[
                    CompareLink("zk_in", "zk_zip", "data"),
                    CompareLink("zk_zip", "zk_kok", "control", label=T("并列轻量", "parallel alt")),
                    CompareLink("zk_kok", "zk_out", "data"),
                ],
            ),
        ],
        footer=T(
            "选型边界：高表现力零样本克隆选 F5-TTS / MaskGCT；低算力与纯 CPU 端侧优先 ZipVoice-Distill（4 NFE）或 Kokoro-82M（免 ODE，Apache-2.0）。",
            "Selection boundary: use F5-TTS / MaskGCT for zero-shot expressiveness; choose ZipVoice-Distill (4 NFE) or Kokoro-82M (diffusion-free, Apache-2.0) for CPU edge.",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-09 (Ch06 §6.1): LLaMA-Omni 1/2 vs Mini-Omni 1/2
# Budget: W=1140.0, H_zh <= 540, H_en <= 630
# ---------------------------------------------------------------------------

def build_arch09_llama_omni_mini_omni(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "早期并行解耦实时语音对话双星：LLaMA-Omni 1/2 与 Mini-Omni 1/2",
            "Early Parallel Decoupled Realtime Voice Twins: LLaMA-Omni 1/2 vs Mini-Omni 1/2",
        ),
        subtitle=T(
            "拆解边想边说两条轻量原型路线：非自回归 CTC/流式解码 vs 7 层延迟 SNAC 并行码本与 v2 命令打断",
            "Contrasting two lightweight think-while-speaking prototypes: NAR CTC/streaming decoder vs 7-layer delayed SNAC & v2 stop-command barge-in",
        ),
        mode="lanes",
        lane_gap=12.0,
        systems=[
            TopologySystem(
                name=T("LLaMA-Omni 1 / 2", "LLaMA-Omni 1 / 2"),
                subtitle=T("并行文本 + CTC/流式解码", "Parallel Text + CTC/Stream"),
                highlight_badge=T("约 226 ms 低首包", "~226 ms Low TTFA"),
                highlight_role="encode",
                accent_role="encode",
                summary=T(
                    "冻结 Whisper 接轻量下采样 Adaptor；v1 非自回归 CTC 吐离散单元，v2 升级流式语音解码器",
                    "Frozen Whisper + downsampling adaptor; v1 NAR CTC speech units, v2 streaming speech decoder",
                ),
                nodes=[
                    CompareNode(
                        id="lo_enc",
                        role="encode",
                        title=T("Whisper 编码器", "Whisper Encoder"),
                        lines=[T("提取用户语音特征", "Extract user audio")],
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="lo_adp",
                        role="encode",
                        title=T("下采样 Adaptor", "Speech Adaptor"),
                        lines=[T("5x 帧压缩投影", "5x stride proj")],
                        width_weight=0.88,
                    ),
                    CompareNode(
                        id="lo_llm",
                        role="backbone",
                        title=T("Llama-3.1 主干", "Llama-3.1 Backbone"),
                        lines=[T("同步隐态供双头", "Shared hidden state")],
                        badge=T("并行文本头", "Parallel Text Head"),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="lo_dec",
                        role="decode",
                        title=T("CTC / 流式解码器", "CTC / Stream Decoder"),
                        lines=[T("v1 NAR CTC / v2 流式", "v1 CTC / v2 stream")],
                        badge=T("HuBERT 单元 -> 波形", "Units -> Vocoder"),
                        width_weight=1.14,
                    ),
                ],
                links=[
                    CompareLink("lo_enc", "lo_adp", "data"),
                    CompareLink("lo_adp", "lo_llm", "data"),
                    CompareLink("lo_llm", "lo_dec", "data", tensor_pill=T("隐态 H", "Hidden H")),
                ],
            ),
            TopologySystem(
                name=T("Mini-Omni 1 / 2", "Mini-Omni 1 / 2"),
                subtitle=T("边想边说 + 延迟 SNAC", "Think-While-Speak + SNAC"),
                highlight_badge=T("0.5B · stop omni 打断", "0.5B | stop omni"),
                highlight_role="backbone",
                accent_role="backbone",
                summary=T(
                    "文本引导声学并行生成（Batch-Parallel）；v2 加入 CLIP 视觉与 stop omni 语义指令打断",
                    "Text-guided batch-parallel audio; v2 adds CLIP vision and stop-omni command interruption",
                ),
                nodes=[
                    CompareNode(
                        id="mo_in",
                        role="encode",
                        title=T("Whisper [+CLIP v2]", "Whisper [+CLIP v2]"),
                        lines=[T("v2 接入视觉流", "v2 adds vision")],
                        width_weight=0.96,
                    ),
                    CompareNode(
                        id="mo_llm",
                        role="backbone",
                        title=T("Qwen2-0.5B 主干", "Qwen2-0.5B Backbone"),
                        lines=[T("边想边说文本优先", "Text-first thinking")],
                        badge=T("并行文本轨", "Parallel Text"),
                        width_weight=1.10,
                    ),
                    CompareNode(
                        id="mo_snac",
                        role="decode",
                        title=T("7 层延迟 SNAC 码本", "7-Layer Delayed SNAC"),
                        lines=[T("阶梯偏移并行预测", "Delayed parallel CB")],
                        badge=T("1 文 + 7 音流", "1 Txt + 7 Aud"),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="mo_out",
                        role="output",
                        title=T("SNAC 流式波形", "Streaming SNAC PCM"),
                        lines=[T("实时合成与急停", "Live synth & stop")],
                        width_weight=0.94,
                    ),
                ],
                links=[
                    CompareLink("mo_in", "mo_llm", "data"),
                    CompareLink("mo_llm", "mo_snac", "data", tensor_pill=T("延迟 7 轨", "7-stream")),
                    CompareLink("mo_snac", "mo_out", "data"),
                    CompareLink(
                        "mo_in",
                        "mo_out",
                        "interrupt",
                        label=T("v2 stop omni 命令打断", "v2 'stop omni' interrupt"),
                        routing="u_top",
                        u_offset=20.0,
                    ),
                ],
            ),
        ],
        dimensions=[
            DimensionRow(
                dimension=T("发声与打断机制", "Speech & Barge-In"),
                values=[
                    T("隐态旁路驱动 CTC/流式语音解码，无原生命令打断", "Hidden state drives CTC/stream decoder; no native command barge-in"),
                    T("文本+7 层 SNAC 延迟并行；v2 靠 stop omni 指令触发打断", "Text + 7-layer delayed SNAC; v2 triggers barge-in via 'stop omni'"),
                ],
                highlight_idx=1,
            ),
        ],
        footer=T(
            "历史定位：两套早期开源原型验证了“先思后声/边想边说”并行解耦可行性，但受限于单路半双工或命令词打断，后续演进至全双工与 Thinker-Talker。",
            "Historical role: both prototypes proved parallel decoupled speech generation works, before evolving into true full-duplex and Thinker-Talker systems.",
        ),
        footer_role="backbone",
        legend_roles=("encode", "backbone", "decode", "output"),
        legend_lines=("data", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-10 (Ch06 §6.2): GLM-4-Voice vs Step-Audio 2 vs Kimi-Audio vs MiMo-Audio
# Budget: W=1140.0, H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def build_arch10_glm4voice_stepaudio2_kimiaudio(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "四大统一主干交错与双头拓扑对照：GLM-4-Voice、Step-Audio 2、Kimi-Audio 与 MiMo-Audio",
            "Four Unified Backbone Topologies: GLM-4-Voice, Step-Audio 2, Kimi-Audio, and MiMo-Audio",
        ),
        subtitle=T(
            "剖析统一词表交错、原生工具检索、连续+离散逐帧相加消除 Softmax 竞争，以及 4x8 时频块聚合压缩",
            "Comparing unified-vocab interleaving, native tool retrieval, continuous+discrete sum with split heads, and 4x8 patching",
        ),
        mode="columns",
        col_gap=13.0,
        systems=[
            TopologySystem(
                name=T("GLM-4-Voice", "GLM-4-Voice"),
                subtitle=T("12.5 Hz 单 VQ · 13:26 交错", "12.5 Hz 1-VQ | 13:26"),
                accent_role="encode",
                highlight_badge=T("175 bps · 23 步起播", "175 bps | 23-step start"),
                highlight_role="encode",
                summary=T("固定提词交错，后端补全音色", "Fixed text prompt, vocoder timbre"),
                nodes=[
                    CompareNode(
                        id="g_enc",
                        role="encode",
                        title=T("Whisper 中间层单 VQ", "Whisper Mid Single-VQ"),
                        lines=[
                            T("12.5 Hz · 16,384 码表，极低码率仅 175 bps", "12.5 Hz | 16,384 vocab, ultra-low 175 bps"),
                        ],
                    ),
                    CompareNode(
                        id="g_bb",
                        role="backbone",
                        title=T("GLM-4-9B 统一词表", "GLM-4-9B Unified Vocab"),
                        lines=[
                            T("13 文 : 26 音固定交错，文本先行作提词器", "Fixed 13 txt : 26 aud, text leads as prompter"),
                        ],
                    ),
                    CompareNode(
                        id="g_dec",
                        role="decode",
                        title=T("流式 CosyVoice 解码", "Streaming CosyVoice"),
                        lines=[
                            T("攒满 10 语音帧即可起播，后端补全音色", "Starts on 10 aud tokens, vocoder adds timbre"),
                        ],
                    ),
                ],
                links=[
                    CompareLink("g_enc", "g_bb", "data", tensor_pill=T("175 bps", "175 bps")),
                    CompareLink("g_bb", "g_dec", "data"),
                ],
            ),
            TopologySystem(
                name=T("Step-Audio 2", "Step-Audio 2"),
                subtitle=T("2:3 交错 + 原生工具检索", "2:3 Ratio + Native Tools"),
                accent_role="backbone",
                highlight_badge=T("120 ms 周期 · 工具调用", "120 ms | Tool Calling"),
                highlight_role="backbone",
                summary=T("保留歌唱韵律并原生集成检索", "Keeps singing & native retrieval"),
                nodes=[
                    CompareNode(
                        id="s_enc",
                        role="encode",
                        title=T("双码本谐频 / v2 12.5Hz", "Dual-CB / v2 12.5Hz"),
                        lines=[
                            T("16.7+25 Hz 严守 120 ms，v2 统一降采 12.5 Hz", "16.7+25 Hz exact 120 ms; v2 unifies 12.5 Hz"),
                        ],
                    ),
                    CompareNode(
                        id="s_bb",
                        role="backbone",
                        title=T("2:3 交错主干 + 工具", "2:3 Interleaved + Tools"),
                        lines=[
                            T("单流交错无缝触发外部工具，跨分钟零漂移", "Native tool/search calls, zero multi-min drift"),
                        ],
                    ),
                    CompareNode(
                        id="s_dec",
                        role="decode",
                        title=T("流式声码与歌唱还原", "Stream Vocoder / Song"),
                        lines=[
                            T("高保真还原方言韵律与歌唱表现力", "Preserves dialect prosody & singing quality"),
                        ],
                    ),
                ],
                links=[
                    CompareLink("s_enc", "s_bb", "data", tensor_pill=T("2:3 交错", "2:3 mix")),
                    CompareLink("s_bb", "s_dec", "data"),
                ],
            ),
            TopologySystem(
                name=T("Kimi-Audio", "Kimi-Audio"),
                subtitle=T("连续+离散相加 · 双并行头", "Cont+Disc Sum | 2 Heads"),
                accent_role="decode",
                highlight_badge=T("消除 Softmax 竞争", "Zero Softmax Clash"),
                highlight_role="decode",
                summary=T("输入相加不拉长，输出双头隔绝", "Additive input, split output heads"),
                nodes=[
                    CompareNode(
                        id="k_enc",
                        role="encode",
                        title=T("12.5Hz 离散 + Whisper", "12.5Hz Disc + Whisper"),
                        lines=[
                            T("语义与连续特征逐帧相加，不拉长序列保环境声", "Frame-wise sum fusion; no seq bloat, keeps SFX"),
                        ],
                    ),
                    CompareNode(
                        id="k_bb",
                        role="backbone",
                        title=T("Qwen2.5-7B 共享主干", "Qwen2.5-7B Backbone"),
                        lines=[
                            T("整包约 9.8B 多任务统一，承载语义与副语言", "~9.8B unified multitask, speech & acoustic cues"),
                        ],
                    ),
                    CompareNode(
                        id="k_dec",
                        role="output",
                        title=T("分离并行文/音双头", "Split Parallel Txt/Aud"),
                        lines=[
                            T("结构上切断分母竞争，根治统一词表语音税", "Blocks softmax denominator clash & speech tax"),
                        ],
                    ),
                ],
                links=[
                    CompareLink("k_enc", "k_bb", "data", tensor_pill=T("12.5 Hz", "12.5 Hz")),
                    CompareLink("k_bb", "k_dec", "data"),
                ],
            ),
            TopologySystem(
                name=T("MiMo-Audio", "MiMo-Audio"),
                subtitle=T("4x8 Patching 序列压缩", "4x8 Patching Sequence"),
                accent_role="output",
                highlight_badge=T("4x8 块聚合压缩", "4x8 Patch Compress"),
                highlight_role="output",
                summary=T("折叠多码本与时间步降主干开销", "Folds time & CBs to shrink steps"),
                nodes=[
                    CompareNode(
                        id="m_enc",
                        role="encode",
                        title=T("多码本音频序列", "Multi-CB Audio Seq"),
                        lines=[
                            T("8 路 RVQ 码本 x 连续 4 帧，保高频细节", "8 RVQ layers x 4 frames, preserves fine detail"),
                        ],
                    ),
                    CompareNode(
                        id="m_bb",
                        role="backbone",
                        title=T("4x8 Patch 聚合 + LLM", "4x8 Patching + LLM"),
                        lines=[
                            T("每 4 帧并 1 步降 4x 步长，压低主干注意力开销", "4-to-1 step compression cuts backbone attn cost"),
                        ],
                    ),
                    CompareNode(
                        id="m_dec",
                        role="decode",
                        title=T("Patch 解包 + 声码器", "Patch Unpack + Vocoder"),
                        lines=[
                            T("轻量解码展开多层码本，恢复高保真波形", "Lightweight unpack expands patch to RVQ audio"),
                        ],
                    ),
                ],
                links=[
                    CompareLink("m_enc", "m_bb", "data", tensor_pill=T("4x8 Patch", "4x8 Patch")),
                    CompareLink("m_bb", "m_dec", "data"),
                ],
            ),
        ],
        footer=T(
            "核心分歧：统一词表交错（GLM-4-Voice / Step-Audio 2）需防 Softmax 竞争与语音税；Kimi-Audio 以分离双头根治竞争，MiMo-Audio 以 4x8 Patching 压缩序列步数。",
            "Key trade-off: unified vocab interleaving risks Softmax competition; Kimi-Audio isolates text/audio heads, while MiMo-Audio compresses step length via 4x8 patching.",
        ),
        footer_role="decode",
        legend_roles=("encode", "backbone", "decode", "output"),
        legend_lines=("data",),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-11 (Ch06 §6.3): Qwen2.5 -> Qwen3 -> Qwen3.5-Omni Evolution Anatomy
# Budget: W=1140.0, H_zh <= 620, H_en <= 720
# ---------------------------------------------------------------------------

def build_arch11_qwen_omni_evolution_25_to_35(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "Qwen2.5 -> Qwen3 -> Qwen3.5-Omni 三代 Thinker-Talker 旗舰演进解剖",
            "Qwen2.5 -> Qwen3 -> Qwen3.5-Omni: Three-Generation Thinker-Talker Evolution",
        ),
        subtitle=T(
            "拆解三代跃迁：[1] 听视前端与 TMRoPE 挂钟，[2] 稠密 -> MoE -> 3:1 Gated DeltaNet + Engram，[3] 滑窗 DiT -> MTP+Code2Wav 与隔离边界",
            "Tracing 3 leaps: [1] Frontend & TMRoPE clock, [2] Dense -> MoE -> 3:1 Gated DeltaNet + Engram, [3] Sliding DiT -> MTP+Code2Wav & isolation boundary",
        ),
        col_weights=[1.12, 1.15, 0.85, 1.12],
        row_gap=18.0,
        nodes=[
            # Row 0: Qwen2.5-Omni
            ArchNode(
                id="q25_fe",
                role="encode",
                col=0,
                row=0,
                title=T("Qwen2.5 前端: Whisper 25 Hz", "Qwen2.5 Front: Whisper 25 Hz"),
                lines=[
                    T("ViT + 40 ms 连续分块 TMRoPE", "ViT + 40 ms contiguous TMRoPE"),
                    T("2 秒硬分块，时间波长较短", "2 s chunking; short time span"),
                ],
                badge=T("40 ms 挂钟", "40 ms Clock"),
            ),
            ArchNode(
                id="q25_th",
                role="backbone",
                col=1,
                row=0,
                title=T("Qwen2.5 Thinker: 7B 稠密", "Qwen2.5 Thinker: 7B Dense"),
                lines=[
                    T("全层 GQA（整包约 11B）", "Full GQA (~11B total)"),
                    T("长视频 KV 缓存线性膨胀", "Linear KV growth on video"),
                ],
                badge=T("7B Dense GQA", "7B Dense GQA"),
            ),
            ArchNode(
                id="q25_br",
                role="input",
                col=2,
                row=0,
                title=T("顶层隐态桥接", "Top-Layer Bridge"),
                lines=[
                    T("传隐态 + 文本嵌入", "Pass hidden + txt emb"),
                ],
                dashed=True,
            ),
            ArchNode(
                id="q25_tk",
                role="decode",
                col=3,
                row=0,
                title=T("Qwen2.5 Talker: 50 Hz DiT", "Qwen2.5 Talker: 50 Hz DiT"),
                lines=[
                    T("滑窗流匹配 DiT + BigVGAN", "Sliding-window DiT + BigVGAN"),
                    T("首包延迟约 1040 ms", "TTFA approx 1040 ms"),
                ],
                badge=T("~1040 ms 首包", "~1040 ms TTFA"),
            ),
            # Row 1: Qwen3-Omni
            ArchNode(
                id="q30_fe",
                role="encode",
                col=0,
                row=1,
                title=T("Qwen3 前端: AuT 12.5 Hz", "Qwen3 Front: AuT 12.5 Hz"),
                lines=[
                    T("Qwen3-VL ViT [SigLIP2-So400m]", "Qwen3-VL ViT [SigLIP2-So400m]"),
                    T("80 ms 交错 TMRoPE，跨 47 min", "80 ms interleaved TMRoPE"),
                ],
                badge=T("80 ms 交错", "80 ms Interl."),
            ),
            ArchNode(
                id="q30_th",
                role="backbone",
                col=1,
                row=1,
                title=T("Qwen3 Thinker: 30.5B-A3.3B", "Qwen3 Thinker: 30.5B-A3.3B"),
                lines=[
                    T("稀疏 MoE (128 选 8，活跃 11%)", "Sparse MoE (Top-8/128, 11%)"),
                    T("开源 Apache-2.0 含 Captioner", "Apache-2.0 incl. Captioner"),
                ],
                badge=T("30.5B-A3.3B MoE", "30.5B-A3.3B MoE"),
            ),
            ArchNode(
                id="q30_br",
                role="accent_red",
                col=2,
                row=1,
                title=T("梯度隔离 / 异步队列", "Detach / Async Queue"),
                lines=[
                    T("离散词 + 底层特征旁路", "Text tok + low-lvl feat"),
                    T("截断梯度防大脑遗忘", "Stop-grad & cutoff sync"),
                ],
                dashed=True,
            ),
            ArchNode(
                id="q30_tk",
                role="output",
                col=3,
                row=1,
                title=T("Qwen3 Talker: MTP + Code2Wav", "Qwen3 Talker: MTP + Code2Wav"),
                lines=[
                    T("CB0 + 5L MTP (CB1..15)", "CB0 + 5L MTP (CB1..15)"),
                    T("因果卷积直出 24 kHz 波形", "Causal conv -> 24 kHz PCM"),
                ],
                badge=T("234 ms 首包", "234 ms TTFA"),
            ),
            # Row 2: Qwen3.5-Omni (+ 3.8 Engram extension)
            ArchNode(
                id="q35_fe",
                role="encode",
                col=0,
                row=2,
                title=T("Qwen3.5 前端: AuT 6.25 Hz", "Qwen3.5 Front: AuT 6.25 Hz"),
                lines=[
                    T("160 ms 超低帧率 + 256K 窗口", "160 ms ultra-low rate + 256K"),
                    T("后续 3.8 扩至 FOA 空间 AuT", "3.8 adds FOA Spatial AuT"),
                ],
                badge=T("6.25 Hz / 160 ms", "6.25 Hz / 160 ms"),
            ),
            ArchNode(
                id="q35_th",
                role="backbone",
                col=1,
                row=2,
                title=T("Qwen3.5 Thinker: 3:1 DeltaNet", "Qwen3.5 Thinker: 3:1 DeltaNet"),
                lines=[
                    T("3 层 Gated DeltaNet + 1 层 GQA", "3 Gated DeltaNet + 1 GQA"),
                    T("定长黑板省 75% KV + Engram 查表", "-75% KV + Engram O(1) lookup"),
                ],
                badge=T("3:1 线性 + Engram", "3:1 Linear + Engram"),
            ),
            ArchNode(
                id="q35_br",
                role="accent_green",
                col=2,
                row=2,
                title=T("ARIA 动态交错", "ARIA Dynamic Ratio"),
                lines=[
                    T("按全局音文比动态吐字", "Adaptive ratio pacing"),
                ],
                dashed=True,
            ),
            ArchNode(
                id="q35_tk",
                role="output",
                col=3,
                row=2,
                title=T("低延迟流式发声 + 回写", "Low-Latency Voice + Sync"),
                lines=[
                    T("沿用 MTP + Code2Wav 因果直出", "MTP + Code2Wav causal stream"),
                    T("打断截断位精确回写大脑", "Writeback cutoff to Thinker"),
                ],
                badge=T("长对话恒定显存", "Constant-Mem Stream"),
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_fe",
                title=T("[1] 输入前端演进", "[1] Frontend Leap"),
                node_ids=["q25_fe", "q30_fe", "q35_fe"],
                role="encode",
                pad_x=7.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
            SubsystemGroup(
                id="grp_th",
                title=T("[2] Thinker 主干演进", "[2] Thinker Backbone"),
                node_ids=["q25_th", "q30_th", "q35_th"],
                role="backbone",
                pad_x=7.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
            SubsystemGroup(
                id="grp_tk",
                title=T("[3] Talker 发声演进", "[3] Talker & Vocoder"),
                node_ids=["q25_tk", "q30_tk", "q35_tk"],
                role="output",
                pad_x=7.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
        ],
        edges=[
            # Row 0 horizontal
            ArchEdge("q25_fe", "q25_th", "data"),
            ArchEdge("q25_th", "q25_br", "data"),
            ArchEdge("q25_br", "q25_tk", "data"),
            # Row 1 horizontal (red dashed gradient isolation / async queue)
            ArchEdge("q30_fe", "q30_th", "data"),
            ArchEdge("q30_th", "q30_br", "interrupt", label=T("detach 隔离", "detach")),
            ArchEdge("q30_br", "q30_tk", "interrupt", label=T("异步队列", "async Q")),
            # Row 2 horizontal
            ArchEdge("q35_fe", "q35_th", "data"),
            ArchEdge("q35_th", "q35_br", "control", label=T("ARIA 控制", "ARIA")),
            ArchEdge("q35_br", "q35_tk", "data"),
            # Vertical generation progression arrows
            ArchEdge("q25_fe", "q30_fe", "control", src_port="bottom", dst_port="top"),
            ArchEdge("q30_fe", "q35_fe", "control", src_port="bottom", dst_port="top"),
            ArchEdge("q25_th", "q30_th", "control", src_port="bottom", dst_port="top"),
            ArchEdge("q30_th", "q35_th", "control", src_port="bottom", dst_port="top"),
            ArchEdge("q25_tk", "q30_tk", "control", src_port="bottom", dst_port="top"),
            ArchEdge("q30_tk", "q35_tk", "control", src_port="bottom", dst_port="top"),
        ],
        footer=T(
            "三代主线：前端从 25 Hz 降至 6.25 Hz 并升级 80 ms 交错 TMRoPE；主干经 MoE 走向 3:1 Gated DeltaNet+Engram 破长窗显存墙；发声由 1040 ms DiT 跃迁至 234 ms Code2Wav。",
            "Three-gen arc: frontend drops 25 -> 6.25 Hz with 80 ms interleaved TMRoPE; backbone shifts Dense -> MoE -> 3:1 Gated DeltaNet+Engram; vocoder cuts 1040 ms DiT to 234 ms Code2Wav.",
        ),
        footer_role="backbone",
        legend_roles=("encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-12 (Ch07 §7.1): CLAP vs SALMONN/Qwen2-Audio vs AF3/AF-Next vs Emotion2Vec/MiDashengLM
# Budget: W=1140.0, H_zh <= 560, H_en <= 650
# ---------------------------------------------------------------------------

def build_arch12_lalm_clap_af3_emotion2vec(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "音频理解与副语言感知四路拓扑：CLAP、SALMONN/Qwen2-Audio、AF3 与 Emotion2Vec",
            "Audio Understanding & Paralinguistics: CLAP, SALMONN/Qwen2-Audio, AF3, and Emotion2Vec",
        ),
        subtitle=T(
            "对比双塔对称对比对齐、多编码器拼接投影、30 分钟长窗滑窗锚定，以及帧+句双粒情感与 5 Hz 高效表征",
            "Comparing dual-tower contrastive alignment, multi-encoder projection, 30-min sliding-window anchoring, and frame+utterance paralinguistics",
        ),
        mode="columns",
        col_gap=13.0,
        systems=[
            TopologySystem(
                name=T("CLAP 双塔对比", "CLAP Dual-Tower"),
                subtitle=T("零样本超球面内积查询", "Zero-Shot Hypersphere"),
                accent_role="encode",
                highlight_badge=T("对称 InfoNCE", "Symmetric InfoNCE"),
                highlight_role="encode",
                summary=T("片段级检索极快，缺帧级定位", "Fast clip retrieval; weak timing"),
                nodes=[
                    CompareNode(
                        id="c_in",
                        role="encode",
                        title=T("音频塔 + 文本塔", "Audio + Text Towers"),
                        lines=[
                            T("HTSAT 与 RoBERTa 双编码，百万音文对预训练", "HTSAT & RoBERTa dual towers, LAION/MS-CLAP"),
                        ],
                    ),
                    CompareNode(
                        id="c_proj",
                        role="backbone",
                        title=T("L2 单位超球面投影", "L2 Hypersphere Proj"),
                        lines=[
                            T("批内对称温度缩放余弦相似度对齐", "In-batch symmetric temp-scaled cosine sim"),
                        ],
                    ),
                    CompareNode(
                        id="c_out",
                        role="output",
                        title=T("零样本分类 / 检索", "Zero-Shot Tag / Search"),
                        lines=[
                            T("免微调开放词表单次内积快速匹配", "Zero-shot open-vocab dot-product matching"),
                        ],
                    ),
                ],
            ),
            TopologySystem(
                name=T("SALMONN & Qwen2-Audio", "SALMONN & Qwen2-Audio"),
                subtitle=T("多编码器拼接投影入 LLM", "Multi-Encoder -> LLM"),
                accent_role="backbone",
                highlight_badge=T("语音 + 环境音互补", "Speech + Env Fusion"),
                highlight_role="backbone",
                summary=T("Qwen2-Audio 去手工任务标签", "Qwen2-Audio drops task tags"),
                nodes=[
                    CompareNode(
                        id="sq_enc",
                        role="encode",
                        title=T("Whisper + BEATs 双前端", "Whisper + BEATs Dual"),
                        lines=[
                            T("人声与环境音帧级拼接，补齐纯 ASR 盲区", "Voice + event frame concat; fixes ASR blindspot"),
                        ],
                    ),
                    CompareNode(
                        id="sq_adp",
                        role="backbone",
                        title=T("窗口 Q-Former / 投影", "Window Q-Former / Proj"),
                        lines=[
                            T("压缩帧序列并对齐至 LLM 词嵌入空间", "Compresses frames into LLM embedding space"),
                        ],
                    ),
                    CompareNode(
                        id="sq_out",
                        role="output",
                        title=T("自然指令对话与字幕", "Instruction & Caption"),
                        lines=[
                            T("LoRA 激活微调防多任务过拟合与幻觉", "Activation LoRA prevents multitask overfitting"),
                        ],
                    ),
                ],
            ),
            TopologySystem(
                name=T("Audio Flamingo 3 / AF-Next", "Audio Flamingo 3 / AF-Next"),
                subtitle=T("多尺度 + 30 min 长上下文", "Multi-Scale + 30 min"),
                accent_role="decode",
                highlight_badge=T("AF-Whisper · 30 min", "AF-Whisper | 30 min"),
                highlight_role="decode",
                summary=T("拆 Caption / Think / Instruct", "Splits Caption / Think / Inst"),
                nodes=[
                    CompareNode(
                        id="af_enc",
                        role="encode",
                        title=T("统一单塔 AF-Whisper", "Unified AF-Whisper"),
                        lines=[
                            T("语音、环境与音乐统一编码，保 >= 12.5 Hz", "Unified speech+SFX+music, keeps >= 12.5 Hz"),
                        ],
                    ),
                    CompareNode(
                        id="af_win",
                        role="backbone",
                        title=T("长上下文滑窗 + 8.2B", "Long Sliding Win + 8.2B"),
                        lines=[
                            T("AF-Next 连续上下文窗扩至 30 分钟", "AF-Next expands sliding context to 30 min"),
                        ],
                    ),
                    CompareNode(
                        id="af_out",
                        role="output",
                        title=T("时间锚定与声学推理", "Temporal QA & Reason"),
                        lines=[
                            T("破解长录音多跳定位与计数感知盲区", "Solves multi-hop long-audio temporal QA"),
                        ],
                    ),
                ],
            ),
            TopologySystem(
                name=T("Emotion2Vec & MiDashengLM", "Emotion2Vec & MiDashengLM"),
                subtitle=T("帧+句双粒与 5 Hz 高效", "Frame+Utt & 5 Hz Eff."),
                accent_role="output",
                highlight_badge=T("帧+句双粒 · 5 Hz 开源", "Frame+Utt | 5 Hz OSS"),
                highlight_role="output",
                summary=T("捕捉笑声反讽，Apache-2.0 可商用", "Captures irony; Apache-2.0"),
                nodes=[
                    CompareNode(
                        id="em_enc",
                        role="encode",
                        title=T("师生蒸馏 / 5 Hz 编码", "Teacher-Student / 5 Hz"),
                        lines=[
                            T("Emotion2Vec 在线蒸馏 / MiDashengLM 5 Hz", "Emotion2Vec online distill / MiDashengLM 5 Hz"),
                        ],
                    ),
                    CompareNode(
                        id="em_dual",
                        role="backbone",
                        title=T("帧级 + 句级双粒融合", "Frame + Utterance Dual"),
                        lines=[
                            T("同步捕捉笑声叹气瞬态与全局情绪基调", "Captures laugh/sigh transients & global tone"),
                        ],
                    ),
                    CompareNode(
                        id="em_out",
                        role="output",
                        title=T("副语言情感与开放字幕", "Emotion & Open Caption"),
                        lines=[
                            T("配合 SECap 切断词义捷径识别反讽语气", "SECap blocks text shortcut for irony detection"),
                        ],
                    ),
                ],
            ),
        ],
        footer=T(
            "感知边界：CLAP 仅做片段级对齐；计数与精确定位需保持 >= 12.5 Hz（如 AF-Whisper），情感与反讽识别则依赖帧+句双粒表征以防文字捷径盲点。",
            "Perception boundary: CLAP aligns clips only; counting and timing need >= 12.5 Hz (AF-Whisper), while emotion/irony requires frame+utterance cues to avoid text bias.",
        ),
        footer_role="output",
        legend_roles=("encode", "backbone", "output"),
        legend_lines=("data",),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# Exported SPECS Registry
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]] = [
    ("svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg", build_arch07_cosyvoice3_qwen3tts_pipeline),
    ("svg_arch_ch05_f5tts_maskgct_kokoro.svg", build_arch08_f5tts_maskgct_kokoro),
    ("svg_arch_ch06_llama_omni_mini_omni.svg", build_arch09_llama_omni_mini_omni),
    ("svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg", build_arch10_glm4voice_stepaudio2_kimiaudio),
    ("svg_arch_ch06_qwen_omni_evolution_25_to_35.svg", build_arch11_qwen_omni_evolution_25_to_35),
    ("svg_arch_ch07_lalm_clap_af3_emotion2vec.svg", build_arch12_lalm_clap_af3_emotion2vec),
]
