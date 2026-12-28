#!/usr/bin/env python3
"""Native bilingual system architecture SVG renderer (Wave 2, Module 04).

Covers 6 flagship Vol.1 architecture diagrams spanning Audio Reasoning,
Music/SFX Generation, Voice Agent Engineering, Multimodal Pretraining,
SFT/Preference Alignment, and Online Audio RL:
  1. ARCH-13 (Ch07 §7.4)  svg_arch_ch07_audio_reasoning_r1_audiosae.svg
  2. ARCH-14 (Ch08 §8.1)  svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg
  3. ARCH-21 (Ch10 §10.1) svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg
  4. ARCH-22 (Ch11 §11.3) svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg
  5. ARCH-23 (Ch12 §12.1) svg_arch_ch12_sft_dpo_simpo_stack.svg
  6. ARCH-24 (Ch13 §13.1) svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg

Exports:
    SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]]
    HEIGHT_LIMITS: dict[str, tuple[float, float]]  # (H_zh_max, H_en_max)
"""
from __future__ import annotations

from typing import Callable

from .arch_primitives import (
    ArchBlockDiagram,
    ArchEdge,
    ArchNode,
    ArchSvgCanvas,
    ArchTopologyCompare,
    CompareLink,
    CompareNode,
    DEFAULT_ARCH_WIDTH,
    SubsystemGroup,
    T,
    TopologySystem,
)

# Per-diagram strict height budgets (zh_max, en_max) at fixed W = 1140.0 px
HEIGHT_LIMITS: dict[str, tuple[float, float]] = {
    "svg_arch_ch07_audio_reasoning_r1_audiosae.svg": (580.0, 670.0),
    "svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg": (580.0, 670.0),
    "svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg": (600.0, 700.0),
    "svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg": (540.0, 630.0),
    "svg_arch_ch12_sft_dpo_simpo_stack.svg": (520.0, 610.0),
    "svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg": (600.0, 700.0),
}


# ---------------------------------------------------------------------------
# 1. ARCH-13 (Ch07 §7.4): Audio Reasoning Anti-Blindness Loop + AudioSAE
# ---------------------------------------------------------------------------

def build_arch13_audio_reasoning_r1_audiosae(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "声学推理防失明闭环：Step-Audio-R1/R1.5 反倒置 CoT 与 AudioSAE 推理期干预",
            "Anti-Blindness Audio Reasoning Loop: Step-Audio-R1/R1.5 ATT CoT & AudioSAE Steering",
        ),
        subtitle=T(
            "上轨揭示传统 Audio-Reasoner 长链文本替代（TSR）失明退化；下轨串联 ATT + MGRD + replay_segment 回听 + AudioSAE/SARSteer 手术",
            "Top lane shows Audio-Reasoner Textual Surrogate Reasoning (TSR) blindness; bottom chains ATT + MGRD + replay_segment + AudioSAE/SARSteer",
        ),
        nodes=[
            ArchNode(
                id="aud_in",
                role="input",
                col=0,
                row=0,
                row_span=2,
                title=T("原始声学证据", "Raw Audio Evidence"),
                lines=[
                    T("16 kHz -> 25 Hz 帧序列", "16 kHz -> 25 Hz frames"),
                    T("反讽 3.14 s，f0 139 Hz", "Irony 3.14 s, f0 139 Hz"),
                    T("保留原波形供局部重听", "Keep wave for replay"),
                ],
                badge=T("25 Hz / Raw", "25 Hz / Raw"),
            ),
            ArchNode(
                id="tsr_cot",
                role="accent_red",
                col=1,
                row=0,
                col_span=2,
                dashed=True,
                title=T("传统 Audio-Reasoner / 长 CoT 文本替代（TSR）", "Audio-Reasoner / Naive Long CoT (TSR)"),
                lines=[
                    T("自回声稀释音频注意力：150 步 12.9%，500 步仅 1.1%", "Self-echo dilutes audio attn: 12.9% @150, 1.1% @500"),
                    T("越倒置拐点 L* = 44 后顺字面自我强化，越想越偏", "Past L*=44 knee, text self-loop drives error higher"),
                ],
                badge=T("L* = 44 倒置拐点", "L*=44 Knee"),
            ),
            ArchNode(
                id="tsr_fail",
                role="accent_red",
                col=3,
                row=0,
                col_span=2,
                title=T("音频失明误判与开放幻觉（Audio-Blind）", "Audio-Blind Misjudgment & Hallucination"),
                lines=[
                    T("脱离原声误判真诚表扬，L = 400 跌回 50.4%", "Misreads irony as praise; L=400 drops to 50.4%"),
                    T("文本/视觉先验劫持音频，开放幻觉超 30%", "Text/visual prior overrides audio; >30% halluc."),
                ],
                badge=T("Audio-Blind 失效", "Audio-Blind"),
            ),
            ArchNode(
                id="att_cot",
                role="encode",
                col=1,
                row=1,
                title=T("Step-Audio-R1 / R1.5", "Step-Audio-R1 / R1.5"),
                lines=[
                    T("ATT 锚定时间戳与 f0", "ATT pins timestamps/f0"),
                    T("单步音频注意 >= 45%", "Per-step audio >=45%"),
                ],
                badge=T("反倒置 CoT", "ATT CoT"),
            ),
            ArchNode(
                id="mgrd_gate",
                role="backbone",
                col=2,
                row=1,
                title=T("MGRD 奖励门控", "MGRD Grounded Gate"),
                lines=[
                    T("反事实遮音 + R1.5 细则", "Counterfactual + rubric"),
                    T("剔除答对却脱音捷径", "Drops text shortcuts"),
                ],
                badge=T("32B: 68.3->83.6%", "32B: 68.3->83.6%"),
            ),
            ArchNode(
                id="sae_steer",
                role="decode",
                col=3,
                row=1,
                title=T("AudioSAE / SARSteer", "AudioSAE / SARSteer"),
                lines=[
                    T("稀疏字典定位幻觉单元", "Sparse dict finds units"),
                    T("残差减 γ∈[1.15,1.25]+正交", "Sub γ∈[1.15,1.25]+ortho"),
                ],
                badge=T("压 70% 非人声幻觉", "-70% Halluc."),
            ),
            ArchNode(
                id="grounded_out",
                role="output",
                col=4,
                row=1,
                title=T("声学锚定输出", "Grounded Output"),
                lines=[
                    T("L=400 达 81.0% (+30.6pp)", "81.0% @L=400 (+30.6pp)"),
                    T("识破反讽，WER 零损", "Catches irony; 0 WER"),
                ],
                badge=T("免重训保真", "Zero Retrain"),
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_tsr",
                title=T("反例：无锚定长链失明退化", "Failure Mode: Unanchored TSR Collapse"),
                node_ids=["tsr_cot", "tsr_fail"],
                role="accent_red",
                pad_top=22.0,
                pad_bottom=6.0,
            ),
            SubsystemGroup(
                id="grp_r1",
                title=T("Step-Audio-R1 / R1.5 声学锚定闭环", "Step-Audio-R1/R1.5 Grounded Loop"),
                node_ids=["att_cot", "mgrd_gate"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=6.0,
            ),
            SubsystemGroup(
                id="grp_sae",
                title=T("推理期单义定向干预", "Inference Steering"),
                node_ids=["sae_steer"],
                role="decode",
                pad_top=22.0,
                pad_bottom=6.0,
            ),
        ],
        edges=[
            ArchEdge("aud_in", "tsr_cot", kind="data", label=T("音频前缀", "Audio prefix")),
            ArchEdge("tsr_cot", "tsr_fail", kind="data", label=T("注意力 <1.1%", "Attn <1.1%")),
            ArchEdge("aud_in", "att_cot", kind="data", label=T("声学证据", "Acoustics")),
            ArchEdge("att_cot", "mgrd_gate", kind="data", label=T("ATT 轨迹", "ATT trace")),
            ArchEdge("mgrd_gate", "sae_steer", kind="data", label=T("隐藏态 h", "Hidden h")),
            ArchEdge("sae_steer", "grounded_out", kind="data", label=T("修正态 h'", "Steered h'")),
            ArchEdge(
                "att_cot",
                "aud_in",
                kind="control",
                routing="u_bottom",
                tensor_pill=T("replay_segment(t1, t2, 100fps) 按需回听声学证据", "replay_segment(t1, t2, 100fps) on-demand audio replay"),
            ),
            ArchEdge(
                "mgrd_gate",
                "tsr_cot",
                kind="interrupt",
                src_port="top",
                dst_port="bottom",
                routing="v_mid",
                label=T("MGRD 拒收 TSR", "MGRD Rejects TSR"),
                label_dy=-4.0,
            ),
        ],
        col_weights=[1.02, 0.98, 1.02, 1.06, 0.96],
        row_gap=24.0,
        footer=T(
            "防失明底线：长 CoT 须靠 MGRD 锚定保底与 replay_segment 局部重听对抗注意力稀释；AudioSAE 干预系数 γ 不可越过 1.8，否则反噬干净语音识别。",
            "Key boundary: anchor long CoT with MGRD + replay_segment against attention dilution; keep AudioSAE γ <= 1.25 (above 1.8 degrades clean ASR).",
        ),
        footer_role="backbone",
        width=DEFAULT_ARCH_WIDTH,
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 2. ARCH-14 (Ch08 §8.1): Four-Route Full-Song Music & SFX Generation
# ---------------------------------------------------------------------------

def build_arch14_music_acestep_diffrhythm_musicgen(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    compare = ArchTopologyCompare(
        title=T(
            "全曲音乐与宽带音效生成四路线对比：MusicGen / Stable Audio / DiffRhythm / ACE-Step 1.5",
            "Four-Route Music & SFX Generation: MusicGen, Stable Audio Open, DiffRhythm, ACE-Step 1.5",
        ),
        subtitle=T(
            "以 4 分钟全曲（240 s）序列长度、节拍漂移与立体声重建为标尺，对比离散 AR、潜空间 DiT、超压缩 NAR 与混合 LM-DiT 四条架构路线",
            "Comparing 4-min (240 s) sequence budget, beat drift, and stereo fidelity across Delayed AR, Latent DiT, Ultra-Compressed NAR, and Hybrid LM-DiT",
        ),
        mode="lanes",
        systems=[
            TopologySystem(
                name=T("MusicGen", "MusicGen"),
                subtitle=T("延迟 4-RVQ 自回归", "Delayed 4-RVQ AR"),
                accent_role="input",
                highlight_badge=T("50 Hz x 4 · 48k 步", "50 Hz x4 · 48k steps"),
                highlight_role="input",
                nodes=[
                    CompareNode("mg_in", "input", T("文本 / 旋律条件", "Text / Melody"), [T("T5 嵌入 + 色度特征", "T5 + chroma cond.")]),
                    CompareNode("mg_ar", "backbone", T("延迟模式 4-RVQ AR", "Delayed 4-RVQ AR"), [T("4 码本错拍 1 步自回归", "4-codebook 1-step delay")]),
                    CompareNode("mg_dec", "decode", T("EnCodec 32 kHz 解码", "EnCodec 32 kHz Dec."), [T("无全局锚，96 节漂 276 ms", "No anchor; 276 ms drift")]),
                ],
                links=[
                    CompareLink("mg_in", "mg_ar", kind="data"),
                    CompareLink("mg_ar", "mg_dec", kind="interrupt", tensor_pill=T("48k 步长漂移", "48k drift")),
                ],
                summary=T("4 分钟达 48,000 步；开环 AR 易节拍脱轨，适合短段伴奏。", "48k steps/4 min; open-loop AR drifts over long forms."),
            ),
            TopologySystem(
                name=T("Stable Audio Open", "Stable Audio Open"),
                subtitle=T("潜空间 1D DiT + 时长", "Latent 1D DiT + Timing"),
                accent_role="encode",
                highlight_badge=T("21.5 Hz · 5,160 步", "21.5 Hz · 5,160 steps"),
                highlight_role="encode",
                nodes=[
                    CompareNode("sa_in", "input", T("文本 + 时长条件", "Text + Timing Cond."), [T("seconds_start / total", "seconds_start / total")]),
                    CompareNode("sa_dit", "backbone", T("1D 潜空间 DiT", "1D Latent DiT"), [T("v-预测 / OT-CFM 宽带流", "v-pred / OT-CFM flow")]),
                    CompareNode("sa_vae", "decode", T("44.1 kHz 立体声 VAE", "44.1 kHz Stereo VAE"), [T("Small 341M 端侧 <8 s", "Small 341M <8 s edge")]),
                ],
                links=[
                    CompareLink("sa_in", "sa_dit", kind="control", tensor_pill=T("时长门控", "Timing")),
                    CompareLink("sa_dit", "sa_vae", kind="data", tensor_pill=T("21.5 Hz", "21.5 Hz")),
                ],
                summary=T("宽带音效标杆，9.3x 压缩；>3 重叠事件需显式时间剧本。", "SFX benchmark (9.3x); >3 overlapping events need scripts."),
            ),
            TopologySystem(
                name=T("DiffRhythm / 2", "DiffRhythm / 2"),
                subtitle=T("全曲非自回归潜扩散", "Full-Song NAR Diffusion"),
                accent_role="decode",
                highlight_badge=T("5 Hz · 40x 压缩", "5 Hz · 40x compress"),
                highlight_role="decode",
                nodes=[
                    CompareNode("dr_in", "input", T("歌词时间戳 + 风格", "Lyrics + Style Ref."), [T("全曲歌词并行条件输入", "Full-song parallel cond.")]),
                    CompareNode("dr_dit", "backbone", T("全曲 NAR 潜扩散 DiT", "Full-Song NAR DiT"), [T("5 Hz 仅 1,200 步直出", "5 Hz: 1,200 steps only")]),
                    CompareNode("dr_vae", "decode", T("48 kHz 音乐 VAE", "48 kHz Music VAE"), [T("人声与伴奏端到端解码", "End-to-end vocal + mix")]),
                ],
                links=[
                    CompareLink("dr_in", "dr_dit", kind="data"),
                    CompareLink("dr_dit", "dr_vae", kind="data", tensor_pill=T("5 Hz 潜态", "5 Hz latent")),
                ],
                summary=T("40x 极速全曲直出；5 Hz 网格在快曲密集音符易起音碰撞。", "40x fast full-song synth; 5 Hz risks fast-note collisions."),
            ),
            TopologySystem(
                name=T("ACE-Step 1.5", "ACE-Step 1.5"),
                subtitle=T("规划 LM + 分块线性 DiT", "Planner LM + Linear DiT"),
                accent_role="output",
                highlight_badge=T("MIT · <2 s / 曲", "MIT · <2 s / song"),
                highlight_role="output",
                nodes=[
                    CompareNode("as_lm", "encode", T("5 Hz 结构规划 LM", "5 Hz Planner LM"), [T("生成 BPM / 调性 / 主副歌", "BPM, key, chorus outline")]),
                    CompareNode("as_dit", "backbone", T("12.5 Hz 分块线性 DiT", "12.5 Hz Chunked DiT"), [T("OT-CFM 渲染，漂移 <=12 ms", "OT-CFM; drift <=12 ms")]),
                    CompareNode("as_vae", "output", T("48 kHz 立体声 VAE", "48 kHz Stereo VAE"), [T("局部重绘 / -14 LUFS 母带", "Inpaint / -14 LUFS master")]),
                ],
                links=[
                    CompareLink("as_lm", "as_dit", kind="control", tensor_pill=T("5 Hz 网格", "5 Hz grid")),
                    CompareLink("as_dit", "as_vae", kind="data", tensor_pill=T("12.5 Hz", "12.5 Hz")),
                ],
                summary=T("兼顾 4 min 副歌再现、DAW 重绘与极速生成；快跑句仍需符号辅控。", "4-min chorus coherence, DAW inpaint & <2 s speed (MIT)."),
            ),
        ],
        lane_gap=10.0,
        footer=T(
            "长曲物理权衡：开环 AR 固定抢拍按小节数平方漂移（b^2）；5–12.5 Hz 网格大幅降算力，但 160 BPM 密集三十二分音符起音碰撞率可达 37.5%。",
            "Long-form trade-off: open-loop AR beat bias scales quadratically (b^2); 5-12.5 Hz grids cut compute 16-40x but risk up to 37.5% onset collisions at 160 BPM.",
        ),
        footer_role="output",
        width=DEFAULT_ARCH_WIDTH,
    )
    return compare.render(lang)


# ---------------------------------------------------------------------------
# 3. ARCH-21 (Ch10 §10.1): Production Voice Agent Media/Control/Rollback Loop
# ---------------------------------------------------------------------------

def build_arch21_voice_agent_livekit_pipecat_ten(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "生产级 Voice Agent 媒体 / 编排 / 记忆与三元回滚闭环",
            "Production Voice Agent: WebRTC Media, Orchestration, MCP/Memory & 3-Way Rollback",
        ),
        subtitle=T(
            "20 ms WebRTC 媒体面接入四大编排框架，耦合异步幂等 MCP 与预取记忆，由红色打断总线触发实播时钟 played_ms 三元回滚事务",
            "20 ms WebRTC audio into four orchestrators, async idempotent MCP + prefetch memory, and red interrupt bus driving played_ms 3-way rollback",
        ),
        nodes=[
            ArchNode(
                id="client",
                role="input",
                col=0,
                row=0,
                row_span=2,
                title=T("客户端 WebRTC 栈", "Client WebRTC Stack"),
                lines=[
                    T("UDP 20 ms Opus + PLC", "UDP 20 ms Opus + PLC"),
                    T("AEC3 防外放回声自打断", "AEC3 prevents self-barge-in"),
                    T("上报 played_ms 实播时钟", "Reports live played_ms"),
                    T("护 AEC 参考与防 3.4 kHz 窄带", "Guard AEC ref & 3.4 kHz HFP"),
                ],
                badge=T("UDP · 20 ms", "UDP · 20 ms"),
            ),
            ArchNode(
                id="orch",
                role="encode",
                col=1,
                row=0,
                title=T("编排层对照（四框架）", "Orchestrators (4-Way)"),
                lines=[
                    T("LiveKit(SFU+SIP) ｜ Pipecat 双处理器", "LiveKit (SFU+SIP) | Pipecat dual"),
                    T("TEN Graph(10 ms) ｜ Kyutai Unmute", "TEN Graph (10 ms) | Unmute shell"),
                ],
                badge=T("SFU / 帧流 / 图", "SFU / Frames"),
            ),
            ArchNode(
                id="llm",
                role="backbone",
                col=2,
                row=0,
                title=T("流式 LLM + 首短分句", "Streaming LLM + Chunking"),
                lines=[
                    T("EagerEOT 投机省 144 ms（只读）", "EagerEOT saves 144 ms (read)"),
                    T("首 4 词触发 TTS 提前 286 ms", "First 4 words -> TTS (-286 ms)"),
                ],
                badge=T("TTFT 47% 方差", "47% Var. Share"),
            ),
            ArchNode(
                id="tts",
                role="decode",
                col=3,
                row=0,
                title=T("流式 TTS / 原生音频头", "Streaming TTS / Audio Head"),
                lines=[
                    T("合成快 6x（RTF≈0.15）+ 词时间戳", "6x real-time (RTF 0.15) + stamps"),
                    T("收急停指令毫秒级清空未播缓冲", "Flushes unplayed audio on stop"),
                ],
                badge=T("RTF ≈ 0.15", "RTF ~ 0.15"),
            ),
            ArchNode(
                id="rollback",
                role="accent_red",
                col=1,
                row=1,
                title=T("三元回滚事务（Commit Barrier）", "3-Way Rollback Transaction"),
                lines=[
                    T("1. 清 TTS 与客户端播放队列", "1. Flush TTS & playback queue"),
                    T("2. 按 played_ms 词覆写截断历史", "2. Truncate LLM via played_ms"),
                    T("3. 取消在途工具并递增 turn_id", "3. Cancel tools & bump turn_id"),
                ],
                badge=T("零幻影上下文", "0 Phantom Ctx"),
            ),
            ArchNode(
                id="memory",
                role="output",
                col=2,
                row=1,
                title=T("记忆旁路（Mem0 / VoiceRAG）", "Memory (Mem0 / VoiceRAG)"),
                lines=[
                    T("振铃预热 + 边缘 KV (<5 ms)", "Ring warmup + edge KV (<5 ms)"),
                    T("部分 STT 预取等待压至 24 ms", "Partial-STT prefetch -> 24 ms"),
                ],
                badge=T("85% 命中 · 24 ms", "85% Hit · 24 ms"),
            ),
            ArchNode(
                id="mcp",
                role="backbone",
                col=3,
                row=1,
                title=T("异步幂等 MCP 工具层", "Async Idempotent MCP"),
                lines=[
                    T("turn_id / TaskLedger 代际围栏", "turn_id / TaskLedger gen fence"),
                    T("0.35 s 垫话；INTERRUPT/WHEN_IDLE", "0.35 s filler; INTERRUPT/IDLE"),
                ],
                badge=T("turn_id 围栏", "turn_id Fence"),
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_media",
                title=T("边缘传输与编排控制面", "Edge Media & Orchestration"),
                node_ids=["client", "orch"],
                role="encode",
                pad_top=24.0,
                pad_bottom=6.0,
                title_align="right",
            ),
            SubsystemGroup(
                id="grp_brain",
                title=T("流式推理、记忆旁路与异步工具面", "Streaming LLM, Memory & Async MCP"),
                node_ids=["llm", "tts", "memory", "mcp"],
                role="backbone",
                pad_top=24.0,
                pad_bottom=6.0,
            ),
        ],
        edges=[
            ArchEdge("client", "orch", kind="data", label=T("20 ms 上行", "20 ms Up")),
            ArchEdge("orch", "llm", kind="data", label=T("帧流/ASR", "Frames/ASR")),
            ArchEdge("llm", "tts", kind="data", label=T("首 4 词块", "4-word chunk")),
            ArchEdge(
                "tts",
                "client",
                kind="data",
                routing="u_top",
                tensor_pill=T("下行 WebRTC 音频 + 词级时间戳 + played_ms 实播回执", "Downlink WebRTC audio + word timestamps + played_ms ack"),
            ),
            ArchEdge("memory", "llm", kind="control", src_port="top", dst_port="bottom", routing="straight", label=T("预取画像", "Prefetch")),
            ArchEdge("llm", "mcp", kind="control", src_port="bottom", dst_port="top", routing="v_mid", bidirectional=True, label=T("turn_id 围栏", "turn_id fence")),
            ArchEdge("client", "rollback", kind="interrupt", label=T("插话 + played_ms", "Barge-in + ms")),
            ArchEdge("rollback", "orch", kind="interrupt", src_port="top", dst_port="bottom", routing="straight", label=T("清 TTS/播放队", "Flush TTS/Buf")),
            ArchEdge("rollback", "llm", kind="interrupt", src_port="right", dst_port="left", routing="h_mid", label=T("截断历史", "Truncate")),
            ArchEdge(
                "rollback",
                "mcp",
                kind="interrupt",
                routing="u_bottom",
                tensor_pill=T("红色打断总线：取消在途 MCP 并递增 turn_id，丢弃旧代际迟到回调", "Red interrupt bus: cancel in-flight MCP & bump turn_id to drop stale callbacks"),
            ),
        ],
        col_weights=[0.90, 1.12, 0.98, 1.00],
        row_gap=24.0,
        footer=T(
            "安全铁律：投机预生成与只读旁路不可触发不可逆写操作；打断后须先锁 played_ms 提交栅栏，再对已听历史做摘要与 KV 驱逐，防止幻影确认码故障。",
            "Safety rule: speculative EOT and read-only forks must never trigger irreversible writes; lock played_ms Commit Barrier before summarizing or evicting KV.",
        ),
        footer_role="accent_red",
        width=DEFAULT_ARCH_WIDTH,
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 4. ARCH-22 (Ch11 §11.3): Lhotse + FlashAttention varlen -> 5-Stage Pretrain
# ---------------------------------------------------------------------------

def build_arch22_lhotse_varlen_5stage_pretrain(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "流式零填充打包（WebDataset / Lhotse / varlen）接力五阶段全模态预训练",
            "Streaming Zero-Pad Packing (WebDataset / Lhotse / varlen) to 5-Stage Omni Pretraining",
        ),
        subtitle=T(
            "无缝承接 svg_ch11_data_funnel 的 S1-S7 洁净库（零重复漏斗），贯通顺序分片、动态分桶、cu_seqlens 打包与五阶段冻/训路由",
            "Relays clean S1-S7 corpus from svg_ch11_data_funnel (no duplicate funnel) through tar shards, varlen packing, and 5-stage freeze/train routing",
        ),
        nodes=[
            ArchNode(
                id="wds",
                role="input",
                col=0,
                row=0,
                title=T("WebDataset .tar", "WebDataset .tar"),
                lines=[
                    T("接 S1-S7 洁净库", "Relays S1-S7 pool"),
                    T("1k/片，IOPS 降 3000x", "1k/tar; 3000x IOPS"),
                ],
                badge=T("1.2 GiB/s · 4.8x", "1.2 GiB/s · 4.8x"),
            ),
            ArchNode(
                id="lhotse",
                role="encode",
                col=1,
                row=0,
                title=T("Lhotse 动态分桶", "Lhotse Buckets"),
                lines=[
                    T("按时长切分 8 桶采样", "8 duration buckets"),
                    T("防 4 s + 40 s 混批", "Avoids 4s+40s pad"),
                ],
                badge=T("Shar 流式索引", "Shar Streaming"),
            ),
            ArchNode(
                id="varlen",
                role="backbone",
                col=2,
                row=0,
                col_span=2,
                title=T("FlashAttention varlen 零填充打包", "FlashAttention varlen Zero-Pad Packing"),
                lines=[
                    T("紧致拼 1D + cu_seqlens 块对角掩码 + 分段重置 RoPE", "Packs 1D + cu_seqlens block-diag mask + reset RoPE"),
                    T("补零由 69.4% 压至 2.2%（6.6x）；漏传将致跨句串味", "Pad 69.4% -> 2.2% (6.6x); missing leaks timbre"),
                ],
                badge=T("cu_seqlens · 2.2% Pad", "cu_seqlens · 2.2%"),
            ),
            ArchNode(
                id="replay",
                role="output",
                col=4,
                row=0,
                title=T("多域 + 文本回放", "Mix + Text Replay"),
                lines=[
                    T("T_mix∈[2,3] 护方言", "T_mix∈[2,3] dialects"),
                    T("50% 纯文本回放流", "50% text replay"),
                ],
                badge=T("H_bi 70.9% 膝点", "H_bi 70.9% Knee"),
            ),
            ArchNode(
                id="st1",
                role="encode",
                col=0,
                row=1,
                title=T("Stage 1 投影对齐", "Stage 1 Proj. Align"),
                lines=[
                    T("全训投影器 (2e-4)", "Train proj. (2e-4)"),
                    T("冻主干防初期冲击", "Freeze LLM backbone"),
                ],
                badge=T("主干冻结", "LLM Frozen"),
            ),
            ArchNode(
                id="st2",
                role="backbone",
                col=1,
                row=1,
                title=T("Stage 2 音频理解", "Stage 2 Audio"),
                lines=[
                    T("解冻主干 (3e-5)", "Unfreeze LLM (3e-5)"),
                    T("混 50% 文本回放", "Mix 50% text replay"),
                ],
                badge=T("50% 文本回放", "50% Text Replay"),
            ),
            ArchNode(
                id="st3",
                role="decode",
                col=2,
                row=1,
                title=T("Stage 3 语音生成", "Stage 3 Speech"),
                lines=[
                    T("训 Talker 码本/流", "Train Talker flow"),
                    T("冻 Thinker 防回冲", "Freeze Thinker"),
                ],
                badge=T("Thinker 冻结", "Thinker Frozen"),
            ),
            ArchNode(
                id="st4",
                role="backbone",
                col=3,
                row=1,
                title=T("Stage 4 音视频联合", "Stage 4 AV Joint"),
                lines=[
                    T("四模态 γ=0.5 权重", "4-modal γ=0.5 loss"),
                    T("ARIA 自适应交错", "ARIA interleave"),
                ],
                badge=T("γ=0.5 + ARIA", "γ=0.5 + ARIA"),
            ),
            ArchNode(
                id="st5",
                role="output",
                col=4,
                row=1,
                title=T("Stage 5 长窗退火", "Stage 5 LongCtx"),
                lines=[
                    T("128K-1M 长窗退火", "128K-1M + anneal"),
                    T("交棒 Ch12/13 对齐", "Handoff Ch12/13"),
                ],
                badge=T("1M 长窗交棒", "1M Ctx Handoff"),
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_io",
                title=T("零填充流式打包（承接 S1-S7 漏斗）", "Zero-Pad Streaming (Post S1-S7 Funnel)"),
                node_ids=["wds", "lhotse", "varlen"],
                role="encode",
                pad_top=22.0,
                pad_bottom=7.0,
            ),
            SubsystemGroup(
                id="grp_5s",
                title=T("五阶段全模态预训练冻/训路由", "5-Stage Omni Freeze/Train Routing"),
                node_ids=["st1", "st2", "st3", "st4", "st5"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=7.0,
                title_align="center",
            ),
        ],
        edges=[
            ArchEdge("wds", "lhotse", kind="data", label=T(".tar 流", ".tar stream")),
            ArchEdge("lhotse", "varlen", kind="data", label=T("动态桶", "Buckets")),
            ArchEdge("replay", "varlen", kind="control", label=T("50% 文本回放", "50% replay")),
            ArchEdge("varlen", "st1", kind="data", src_port="bottom", dst_port="top", routing="v_mid", label=T("cu_seqlens 无填充批", "Packed batch"), label_pos=0.45),
            ArchEdge("st1", "st2", kind="data"),
            ArchEdge("st2", "st3", kind="data"),
            ArchEdge("st3", "st4", kind="data"),
            ArchEdge("st4", "st5", kind="data"),
            ArchEdge("replay", "st5", kind="control", src_port="bottom", dst_port="top", routing="straight", label=T("退火配比", "Anneal mix")),
            ArchEdge(
                "st1",
                "st3",
                kind="interrupt",
                routing="u_bottom",
                tensor_pill=T("红虚线冻结保护：Stage 1 冻文本主干防初期震碎，Stage 3 冻 Thinker 防声学梯度回冲", "Red freeze shield: Stage 1 freezes LLM vs early shock; Stage 3 freezes Thinker vs acoustic drift"),
            ),
        ],
        col_weights=[1.0, 1.0, 1.0, 1.0, 1.0],
        row_gap=56.0,
        footer=T(
            "前后接力边界：野生清洗与去重（S1-S7）归 svg_ch11_data_funnel；本管线专攻吞吐与课程调度，严禁过采样 T_mix>3.0 撞穿 4 轮过拟合红线。",
            "Handoff boundary: S1-S7 cleaning lives in svg_ch11_data_funnel; this pipeline governs I/O throughput and curriculum (keep T_mix <= 3.0 to avoid >4-epoch overfit).",
        ),
        footer_role="encode",
        width=DEFAULT_ARCH_WIDTH,
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 5. ARCH-23 (Ch12 §12.1): Multimodal Anti-Forgetting SFT + DPO/SimPO/KTO
# ---------------------------------------------------------------------------

def build_arch23_sft_dpo_simpo_stack(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "多模态防遗忘 SFT 与离线偏好对齐栈（掩码 / MoLoRA / DPO vs SimPO vs KTO）",
            "Multimodal Anti-Forgetting SFT & Offline Preference Stack (Masking, MoLoRA, DPO/SimPO/KTO)",
        ),
        subtitle=T(
            "多轮视听语料经 labels=-100 掩码、MoLoRA 隔离与 50% 文本回放稳住语言智商，再分叉至 DPO / SimPO / KTO 消除暴露偏差",
            "Multi-turn AV JSONL passes labels=-100 masking, MoLoRA + 50% text replay to prevent forgetting, then branches to DPO, SimPO, or KTO",
        ),
        nodes=[
            ArchNode(
                id="jsonl",
                role="input",
                col=0,
                row=0,
                row_span=3,
                title=T("多轮视听与偏好语料", "Multi-Turn AV Data"),
                lines=[
                    T("VoiceAssistant-400K / CoTA", "VoiceAssistant-400K/CoTA"),
                    T("双轨对话 + 声学 CoT JSONL", "Dual-track AV + CoT JSONL"),
                    T("成对胜负或孤立 ±1 日志", "Pairs or unpaired +-1 logs"),
                    T("varlen 打包（补零 0.9%）", "varlen packing (0.9% pad)"),
                ],
                badge=T("SFT + 偏好日志", "SFT + Pref Logs"),
            ),
            ArchNode(
                id="mask",
                role="encode",
                col=1,
                row=0,
                row_span=1,
                title=T("单/多流标签掩码（labels=-100）", "Stream Mask (labels=-100)"),
                lines=[
                    T("输入/系统置 -100；<PAD>=0.5；语义:残差 10:1", "Inputs=-100; <PAD>=0.5; sem:aco 10:1"),
                ],
            ),
            ArchNode(
                id="molora",
                role="backbone",
                col=1,
                row=1,
                row_span=2,
                title=T("MoLoRA 隔离 + 文本回放", "MoLoRA + 50% Text Replay"),
                lines=[
                    T("MoLoRA 冻主干：纯文本零掉分", "MoLoRA frozen LLM: 0% drop"),
                    T("冻结教师 KL 软蒸馏保原语感", "Frozen-teacher KL distill"),
                    T("全参续训留 50% 文本回放膝点", "Full-param 50% text replay"),
                ],
                badge=T("防语音税五防线", "Anti-Voice-Tax"),
            ),
            ArchNode(
                id="sft_ckpt",
                role="decode",
                col=2,
                row=0,
                row_span=3,
                title=T("阶段 4 SFT 基座", "Stage-4 SFT Base"),
                lines=[
                    T("口语指令已对齐", "Follows spoken prompts"),
                    T("仍存暴露偏差", "Exposure bias remains"),
                    T("按数据形态分叉", "Route by pref. data"),
                ],
                badge=T("离线偏好起点", "Pref. Base"),
            ),
            ArchNode(
                id="dpo",
                role="backbone",
                col=3,
                row=0,
                title=T("DPO（参考模型 KL 约束 · 宜等长成对）", "DPO (Ref-Model KL · Equal-Len Pairs)"),
                lines=[
                    T("需冻结 π_ref（显存翻倍）；整句求和 >1.25x 易翻号重罚好长语音", "Frozen π_ref (2x VRAM); sum log-p flips sign >1.25x len"),
                ],
            ),
            ArchNode(
                id="simpo",
                role="output",
                col=3,
                row=1,
                title=T("SimPO（免参考长度归一化 · 长语音首选）", "SimPO (Ref-Free Length-Norm · Best Long)"),
                lines=[
                    T("免 π_ref 省半显存，除 |y| 免疫长短翻号 + 安全间隔 γ（控 LR 早停）", "Drops π_ref (50% VRAM); /|y| stops flips + margin γ"),
                ],
            ),
            ArchNode(
                id="kto",
                role="decode",
                col=3,
                row=2,
                title=T("KTO（非成对单边反馈 · 线上点踩修复）", "KTO (Unpaired Binary Logs · Thumbs-Down)"),
                lines=[
                    T("孤立 ±1 日志 + sg(z_0)；1.33x 损失厌恶重罚破音，锁权重比 [1, 4/3]", "Single +-1 + sg(z_0); 1.33x loss aversion, ratio [1, 4/3]"),
                ],
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_sft",
                title=T("SFT 掩码与反遗忘防线", "SFT Masking & Anti-Forget"),
                node_ids=["mask", "molora"],
                role="backbone",
                pad_top=24.0,
                pad_bottom=5.0,
            ),
            SubsystemGroup(
                id="grp_pref",
                title=T("离线偏好对齐三分叉对照", "Offline Preference 3-Way"),
                node_ids=["dpo", "simpo", "kto"],
                role="output",
                pad_top=24.0,
                pad_bottom=5.0,
            ),
        ],
        edges=[
            ArchEdge("jsonl", "mask", kind="interrupt", label=T("屏蔽输入", "Mask inputs")),
            ArchEdge("jsonl", "molora", kind="control", label=T("50% 文本回放", "50% replay")),
            ArchEdge("mask", "sft_ckpt", kind="data", label=T("加权损失", "Weighted loss")),
            ArchEdge("molora", "sft_ckpt", kind="data", label=T("反遗忘权重", "Safe update")),
            ArchEdge("sft_ckpt", "dpo", kind="data", label=T("等长成对", "Equal pairs")),
            ArchEdge("sft_ckpt", "simpo", kind="control", label=T("变长成对", "Var-len pairs")),
            ArchEdge("sft_ckpt", "kto", kind="data", label=T("孤立 ±1", "Unpaired +-1")),
        ],
        col_weights=[0.90, 1.06, 0.72, 1.62],
        row_gap=14.0,
        footer=T(
            "选型底线：8 层码本等权会令残差吞掉 88% 梯度导致漏词；DPO 时长差 >1.25x 会把自然停顿翻号成快进腔，长短悬殊场景改用 SimPO。",
            "Selection rule: equal 8-RVQ weights let residuals eat 88% of gradients; DPO length ratios >1.25x flip natural pauses into rushed speech — use SimPO.",
        ),
        footer_role="output",
        width=DEFAULT_ARCH_WIDTH,
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# 6. ARCH-24 (Ch13 §13.1): Online Audio RL Panorama (verl-omni / DiffRO / Flow / DuplexPO)
# ---------------------------------------------------------------------------

def build_arch24_audio_rl_verl_diffro_duplexpo(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "在线音频强化学习四大架构全景：verl-omni GRPO/GSPO、DiffRO、流匹配 RL 与 DuplexPO/MGRD",
            "Online Audio RL Panorama: verl-omni GRPO/GSPO, DiffRO, Flow RL & DuplexPO/MGRD",
        ),
        subtitle=T(
            "上排展开 verl-omni 组采样与多维可验证裁判工厂（免独立 Critic）；下排并列离散直通、连续流匹配与双工防失明三大音频特化路线",
            "Top row details verl-omni group rollouts + verifiable judge factory (critic-free); bottom contrasts discrete, flow-matching, and duplex/grounded RL",
        ),
        nodes=[
            ArchNode(
                id="prompt",
                role="input",
                col=0,
                row=0,
                title=T("单 Prompt 与声学条件", "Prompt & Audio Cond."),
                lines=[
                    T("语音问答 / TTS / 双工上下文", "Audio QA / TTS / duplex ctx"),
                    T("联训 Talker 必用 ZeRO-2（禁 ZeRO-3）", "Joint Talker needs ZeRO-2"),
                ],
                badge=T("ZeRO-2 联训", "ZeRO-2 Joint"),
            ),
            ArchNode(
                id="rollout",
                role="encode",
                col=1,
                row=0,
                title=T("verl-omni 组采样 Rollout", "verl-omni Group Rollout"),
                lines=[
                    T("单题并行采 G 条音频轨迹", "Samples G audio trajectories"),
                    T("DAPO 过滤 σ_R=0 平局空转组", "DAPO drops σ_R=0 tie groups"),
                ],
                badge=T("1 Prompt -> G 轨", "1 Prompt -> G"),
            ),
            ArchNode(
                id="judge",
                role="decode",
                col=2,
                row=0,
                title=T("多维可验证裁判工厂", "Verifiable Judge Factory"),
                lines=[
                    T("ASR WER + 韵律/情感 + 声纹 SIM-o", "WER + prosody/emo + SIM-o"),
                    T("动态 Rubric 防僵硬答题机与平调", "Rubric prevents flat-pitch hack"),
                ],
                badge=T("WER + 韵律 + SIM", "WER+Prosody+SIM"),
            ),
            ArchNode(
                id="grpo",
                role="backbone",
                col=3,
                row=0,
                title=T("GRPO / GSPO 策略更新", "GRPO / GSPO Policy Update"),
                lines=[
                    T("组内归一化 A_j=(r_j-μ_R)/σ_R 省 Critic", "Group-norm A_j drops Critic"),
                    T("GSPO 序列比 + SAPO/CISPO 稳 MoE", "GSPO + SAPO/CISPO for MoE"),
                ],
                badge=T("免独立 Critic", "Critic-Free"),
            ),
            ArchNode(
                id="diffro",
                role="encode",
                col=0,
                row=1,
                title=T("DiffRO（离散可微 RL）", "DiffRO (Discrete Diff. RL)"),
                lines=[
                    T("Gumbel-ST 跳声码器直通冻结 MTR", "Gumbel-ST -> frozen MTR"),
                    T("T_g ∈ [0.5, 1.0] 传 ASR/SER/SQA", "T_g in [0.5, 1.0] ASR/SER/SQA"),
                ],
                badge=T("CosyVoice WER 2.57%", "WER 2.57%"),
            ),
            ArchNode(
                id="flow_rl",
                role="decode",
                col=1,
                row=1,
                col_span=2,
                title=T("FlowTTS-GRPO & DiffusionNFT（连续流匹配 RL）", "FlowTTS-GRPO & DiffusionNFT (Continuous Flow RL)"),
                lines=[
                    T("FlowTTS-GRPO：ODE 步间加可控高斯噪转 SDE，得闭式似然接 GRPO", "FlowTTS-GRPO: ODE -> noisy SDE for closed-form Gaussian log-p"),
                    T("DiffusionNFT：前向速度场按奖励 r_j 正拉负推（零 SDE 噪保高频）", "DiffusionNFT: forward velocity pull+/push- with zero SDE noise"),
                ],
                badge=T("ODE->SDE vs 前向推拉", "ODE->SDE vs NFT"),
            ),
            ArchNode(
                id="duplex_mgrd",
                role="output",
                col=3,
                row=1,
                title=T("DuplexPO & MGRD", "DuplexPO & MGRD"),
                lines=[
                    T("DuplexPO：仅关键窗 W_i 放行 FCDR", "DuplexPO: FCDR in window W_i"),
                    T("MGRD：反事实遮音防文本失明捷径", "MGRD: counterfactual check"),
                ],
                badge=T("双轴门控 w_i·m_t", "Dual Gate w_i*m_t"),
            ),
        ],
        groups=[
            SubsystemGroup(
                id="grp_verl",
                title=T("主干在线可验证强化学习闭环（verl-omni / GRPO-GSPO）", "Core Online Verifiable RL Loop (verl-omni / GRPO-GSPO)"),
                node_ids=["prompt", "rollout", "judge", "grpo"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=6.0,
            ),
            SubsystemGroup(
                id="grp_spec",
                title=T("三大音频原生特化路线", "Three Audio-Native RL Tracks"),
                node_ids=["diffro", "flow_rl", "duplex_mgrd"],
                role="decode",
                pad_top=22.0,
                pad_bottom=6.0,
                title_align="center",
            ),
        ],
        edges=[
            ArchEdge("prompt", "rollout", kind="data", label=T("输入条件", "Prompt")),
            ArchEdge("rollout", "judge", kind="data", label=T("G 条音频", "G audios")),
            ArchEdge("judge", "grpo", kind="data", label=T("复合奖励 r_j", "Reward r_j")),
            ArchEdge(
                "grpo",
                "rollout",
                kind="control",
                routing="u_top",
                tensor_pill=T("策略权重 θ 同步 + KL 锚定参考分布 π_ref（防语音崩塌）", "Sync policy weights θ + KL anchor π_ref (prevents speech collapse)"),
            ),
            ArchEdge("diffro", "rollout", kind="control", src_port="top", dst_port="bottom", routing="v_mid", label=T("离散 Token 直通", "Token ST"), label_pos=0.68),
            ArchEdge("flow_rl", "judge", kind="control", src_port="top", dst_port="bottom", src_port_frac=0.79, routing="v_mid", label=T("连续轨迹/速度", "Flow traj."), label_pos=0.50),
            ArchEdge("duplex_mgrd", "grpo", kind="interrupt", src_port="top", dst_port="bottom", routing="straight", label=T("窗/锚定门控", "Window/Ground gate")),
        ],
        col_weights=[1.0, 1.0, 1.0, 1.05],
        row_gap=24.0,
        footer=T(
            "工程红线：唯 WER 奖励会诱发 142 Hz 机器人平调投机，必须配韵律+SIM+Rubric 复合裁判；MoE 主干须切换 GSPO + SAPO/CISPO 防专家跳槽震荡。",
            "Guardrail: WER-only reward causes 142 Hz robotic-pitch hacking — pair with prosody, SIM-o & Rubric judges; MoE backbones require GSPO + SAPO/CISPO.",
        ),
        footer_role="backbone",
        width=DEFAULT_ARCH_WIDTH,
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# Exported Native Bilingual Specification Registry
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, ArchSvgCanvas]]]] = [
    ("svg_arch_ch07_audio_reasoning_r1_audiosae.svg", build_arch13_audio_reasoning_r1_audiosae),
    ("svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg", build_arch14_music_acestep_diffrhythm_musicgen),
    ("svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg", build_arch21_voice_agent_livekit_pipecat_ten),
    ("svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg", build_arch22_lhotse_varlen_5stage_pretrain),
    ("svg_arch_ch12_sft_dpo_simpo_stack.svg", build_arch23_sft_dpo_simpo_stack),
    ("svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg", build_arch24_audio_rl_verl_diffro_duplexpo),
]
