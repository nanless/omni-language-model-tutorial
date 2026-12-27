"""Native bilingual architecture SVG renderers for Ch09 Full-Duplex Dialogue (ARCH-15..20).

Exports ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]`` covering
all 6 flagship Chapter 9 full-duplex system architecture diagrams:

- ARCH-15: ``svg_arch_ch09_duplex_roots_dgslm_omniflatten_lslm.svg`` (H_zh<=560, H_en<=650)
- ARCH-16: ``svg_arch_ch09_moshi_personaplex.svg``                   (H_zh<=620, H_en<=720)
- ARCH-17: ``svg_arch_ch09_minicpmo45_tdm.svg``                      (H_zh<=580, H_en<=670)
- ARCH-18: ``svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg``     (H_zh<=580, H_en<=680)
- ARCH-19: ``svg_arch_ch09_variants_syncllm_salmonn_voicechat.svg``  (H_zh<=580, H_en<=680)
- ARCH-20: ``svg_arch_ch09_duplex_control_stack.svg``                (H_zh<=540, H_en<=630)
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
    SubsystemGroup,
    T,
    TopologySystem,
)
from .layouts import SvgCanvas


# ---------------------------------------------------------------------------
# ARCH-15: Full-Duplex Roots — dGSLM / OmniFlatten / LSLM (3 Horizontal Lanes)
# ---------------------------------------------------------------------------

def build_arch15_duplex_roots(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "全双工三大奠基原型对比：dGSLM / OmniFlatten / LSLM",
            "Three Full-Duplex Foundational Prototypes: dGSLM / OmniFlatten / LSLM",
        ),
        subtitle=T(
            "跨越半双工回合制分水岭：从双塔声学对话、微块单序列展平到中层听-说并发融合",
            "Crossing the half-duplex turn barrier: dual-tower units, flattened chunks, and mid-layer listen-speak fusion",
        ),
        mode="lanes",
        lane_gap=11.0,
        systems=[
            TopologySystem(
                name=T("dGSLM", "dGSLM"),
                subtitle=T("双塔声学对话 (2203.16502)", "Dual-Tower SSL (2203.16502)"),
                accent_role="encode",
                highlight_badge=T("无文本头 · 语义 0.20", "No Text · Sem 0.20"),
                highlight_role="accent_red",
                nodes=[
                    CompareNode(
                        id="dg_in",
                        role="input",
                        title=T("双声道 16 kHz", "2-Ch 16 kHz"),
                        lines=(T("双轨同步采音", "Stereo user + sys"),),
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="dg_enc",
                        role="encode",
                        title=T("HuBERT 50 Hz", "HuBERT 50 Hz"),
                        lines=(T("双路单元 + 时长", "Dual units + dur"),),
                        width_weight=0.96,
                    ),
                    CompareNode(
                        id="dg_bb",
                        role="backbone",
                        title=T("共享 6L 双塔", "Shared 6L Towers"),
                        lines=(T("顶 4 层双向 Cross-Attn", "Top-4L bi-Cross-Attn"),),
                        width_weight=1.18,
                    ),
                    CompareNode(
                        id="dg_dec",
                        role="decode",
                        title=T("双路单元+时长头", "Unit + Dur Heads"),
                        lines=(T("双声码器直出波形", "Dual vocoder waves"),),
                        width_weight=1.02,
                    ),
                ],
                links=(
                    CompareLink("dg_in", "dg_enc", kind="data", tensor_pill="50 Hz"),
                    CompareLink("dg_enc", "dg_bb", kind="data"),
                    CompareLink("dg_bb", "dg_dec", kind="data"),
                ),
                summary=T(
                    "无文本对齐头，能自然接笑与抢拍，但 FDB 语义仅 0.20/5。",
                    "No text head: natural laughter & turns, but FDB sem is 0.20/5.",
                ),
            ),
            TopologySystem(
                name=T("OmniFlatten", "OmniFlatten"),
                subtitle=T("微块展平单序列 (2410.17799)", "Chunk Flattening (2410.17799)"),
                accent_role="backbone",
                highlight_badge=T("GPT 架构零改动", "Zero GPT Edits"),
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="of_in",
                        role="input",
                        title=T("用户语音流", "User Speech"),
                        lines=(T("切块 U_{chunk}", "Live U_{chunk}"),),
                        width_weight=0.86,
                    ),
                    CompareNode(
                        id="of_enc",
                        role="encode",
                        title=T("CosyVoice 码本", "CosyVoice Tokens"),
                        lines=(T("语义音频离散码", "Semantic audio IDs"),),
                        width_weight=0.98,
                    ),
                    CompareNode(
                        id="of_bb",
                        role="backbone",
                        title=T("微块展平 -> Qwen2", "Flatten -> Qwen2"),
                        lines=(T("[U_{chunk}, W_{sys}(2), S_{sys}(10)]", "[U_{chunk}, W_{sys}(2), S_{sys}(10)]"),),
                        width_weight=1.32,
                    ),
                    CompareNode(
                        id="of_dec",
                        role="decode",
                        title=T("OT-CFM + HiFi-GAN", "OT-CFM + HiFi-GAN"),
                        lines=(T("流匹配声学还原", "Flow-match vocode"),),
                        width_weight=1.0,
                    ),
                ],
                links=(
                    CompareLink("of_in", "of_enc", kind="data"),
                    CompareLink("of_enc", "of_bb", kind="data"),
                    CompareLink("of_bb", "of_dec", kind="data"),
                ),
                summary=T(
                    "把双工压成标准因果微块交错，零改 GPT 架构即可上线。",
                    "Interleaves chunks into standard causal GPT with zero arch edits.",
                ),
            ),
            TopologySystem(
                name=T("LSLM", "LSLM"),
                subtitle=T("听-说双通道融合 (2408.02622)", "Listen-Speak Fusion (2408.02622)"),
                accent_role="output",
                highlight_badge=T("中层融合最优", "Mid-Fusion Best"),
                highlight_role="accent_green",
                nodes=[
                    CompareNode(
                        id="ls_in",
                        role="input",
                        title=T("上轨听 / 下轨说", "Listen / Speak"),
                        lines=(T("麦流 || 系统历史", "Mic || Sys tokens"),),
                        width_weight=0.94,
                    ),
                    CompareNode(
                        id="ls_enc",
                        role="encode",
                        title=T("流式 SSL 连续特征", "Streaming SSL"),
                        lines=(T("上轨听通道免量化", "Continuous listen"),),
                        width_weight=1.02,
                    ),
                    CompareNode(
                        id="ls_bb",
                        role="backbone",
                        title=T("TF 中层融合主干", "Mid-Fusion TF"),
                        lines=(T("下轨离散 AR + 听注入", "AR speak + listen"),),
                        width_weight=1.08,
                    ),
                    CompareNode(
                        id="ls_out",
                        role="output",
                        title=T("播报 / 打断停播", "Speak / Stop"),
                        lines=(T("检测抢话即停输出", "Halt on barge-in"),),
                        width_weight=0.96,
                    ),
                ],
                links=(
                    CompareLink("ls_in", "ls_enc", kind="data"),
                    CompareLink("ls_enc", "ls_bb", kind="control", label=T("中层融合", "Mid-Fuse")),
                    CompareLink("ls_bb", "ls_out", kind="interrupt", label=T("打断停播", "Stop")),
                ),
                summary=T(
                    "听通道在 TF 中层汇入说通道，兼顾实时打断与生成质量。",
                    "Injecting listen SSL at mid-TF balances barge-in and fluency.",
                ),
            ),
        ],
        footer=T(
            "与 Ch06 半双工分水岭：GLM-4-Voice / Kimi-Audio 须等播完再收音；以上三原型首次在神经主干内部实现并发听-说与主动退让。",
            "Divide vs. Ch06 half-duplex (GLM-4-Voice / Kimi-Audio): these 3 prototypes first unlock concurrent listen-speak inside the backbone.",
        ),
        footer_role="encode",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-16: Moshi 12.5 Hz Lockstep + PersonaPlex-7B Three-Cut Overlay
# ---------------------------------------------------------------------------

def build_arch16_moshi_personaplex(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "Moshi 整机 12.5 Hz 锁步闭环与 PersonaPlex-7B 三刀增量叠层",
            "Moshi 12.5 Hz Lockstep Loop & PersonaPlex-7B Three-Cut Overlay",
        ),
        subtitle=T(
            "17 路正交相加省 289x 注意力，算法地板 160 ms；绿/紫叠层为 PersonaPlex 零样本音色与角色改造",
            "17-stream additive fusion saves 289x attention (160 ms floor); green/violet overlay marks PersonaPlex-7B",
        ),
        col_weights=[0.95, 1.05, 1.28, 1.32, 1.05],
        row_gap=28.0,
        row_gaps=(28.0, 40.0),
        nodes=[
            # Row 0: PersonaPlex-7B Three-Cut Overlay (aligned directly above injection targets)
            ArchNode(
                id="pp_tone",
                role="accent_green",
                title=T("[1] 预填 440 Hz 纯音哨兵", "[1] 440 Hz Prefill Sentinel"),
                lines=(
                    T("预填期用户轨纯音占位", "User-track prefill tone"),
                    T("注：仅稳分布，非单因降抢话", "Note: stabilizes dist only"),
                ),
                col=0,
                row=0,
                col_span=2,
                dashed=True,
            ),
            ArchNode(
                id="pp_prompt",
                role="accent_green",
                title=T("[2] 音色+角色混合 Prompt", "[2] Voice+Role Prompt"),
                lines=(
                    T("音频轨填目标音色", "Audio: target voice"),
                    T("文本轨填角色指令", "Text: role prompt"),
                ),
                col=2,
                row=0,
                dashed=True,
            ),
            ArchNode(
                id="pp_kvpin",
                role="accent_green",
                title=T("[3] 滑窗前端 S_{p} 槽永久 Pinning", "[3] Front S_{p} Slot KV Pinning"),
                lines=(
                    T("发布版 170 ms | Pause TOR 0.358 | 语义 4.29", "v1 170 ms | Pause TOR 0.358 | Sem 4.29"),
                    T("仅滑动后 W-S_{p} 槽，防长对话人设逐出", "Slide W-S_{p} only; zero persona drift"),
                ),
                col=3,
                row=0,
                col_span=2,
                dashed=True,
            ),
            # Row 1: Moshi 12.5 Hz Main Pipeline
            ArchNode(
                id="mic",
                role="input",
                title=T("麦克风 24 kHz", "Mic 24 kHz"),
                lines=(
                    T("[B, 1, 1920] / 80 ms", "[B, 1, 1920] / 80 ms"),
                    T("实时因果收音入帧", "Causal frame capture"),
                ),
                col=0,
                row=1,
            ),
            ArchNode(
                id="mimi_enc",
                role="encode",
                title=T("Mimi Encoder", "Mimi Encoder"),
                lines=(
                    T("用户 8 码本 12.5 Hz", "User 8 RVQ @ 12.5 Hz"),
                    T("[B, 8, 1] · 1.1 kbps", "[B, 8, 1] · 1.1 kbps"),
                ),
                col=1,
                row=1,
            ),
            ArchNode(
                id="emb_sum",
                role="encode",
                title=T("17 路 Emb 相加", "17-Way Emb Sum"),
                lines=(
                    T("1 内心独白 + 8 系统上拍", "1 text + 8 sys prev"),
                    T("+ 8 用户实时 -> [B,1,4096]", "+ 8 usr -> [B,1,4096]"),
                ),
                col=2,
                row=1,
            ),
            ArchNode(
                id="temp_tf",
                role="backbone",
                title=T("32L Temporal TF", "32L Temporal TF"),
                lines=(
                    T("d=4096 跨步时序主干", "d=4096 cross-step core"),
                    T("滑窗 KV 联合建模双流", "Windowed KV dual-stream"),
                ),
                col=3,
                row=1,
            ),
            ArchNode(
                id="txt_head",
                role="backbone",
                title=T("内心独白头 W_{t}", "Monologue Head W_{t}"),
                lines=(
                    T("先定词义再发声", "Lexical plan first"),
                    T("自发切 <PAD> 退让", "Emits <PAD> to yield"),
                ),
                col=4,
                row=1,
            ),
            # Row 2: Depth TF -> Mimi Decoder -> Speaker
            ArchNode(
                id="depth_tf",
                role="decode",
                title=T("6L Depth TF (d=1024)", "6L Depth TF (d=1024)"),
                lines=(
                    T("步内串行生成系统 q=1..8 码本", "In-step serial sys q=1..8 RVQ"),
                    T("声学滞后 Δ_{a}=1 拍 -> 算法地板 160 ms", "Delay Δ_{a}=1 step -> 160 ms floor"),
                ),
                col=2,
                row=2,
                col_span=2,
            ),
            ArchNode(
                id="mimi_dec",
                role="output",
                title=T("Mimi Decoder -> 扬声器", "Mimi Decoder -> Spk"),
                lines=(
                    T("[B, 8, 1] -> 24 kHz", "[B, 8, 1] -> 24 kHz"),
                    T("因果流式低延迟播音", "Causal live playback"),
                ),
                col=4,
                row=2,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_pp",
                title=T("PersonaPlex-7B 三刀增量叠层 (2602.06053)", "PersonaPlex-7B Three-Cut Overlay (2602.06053)"),
                node_ids=("pp_tone", "pp_prompt", "pp_kvpin"),
                role="accent_green",
                dashed=True,
                pad_x=8.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
            SubsystemGroup(
                id="g_moshi",
                title=T("Moshi-7B", "Moshi-7B"),
                badge="12.5 Hz · 2410.00037",
                node_ids=("emb_sum", "temp_tf", "txt_head", "depth_tf"),
                role="backbone",
                dashed=True,
                pad_x=8.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
        ],
        edges=[
            # Main data flow
            ArchEdge("mic", "mimi_enc", kind="control", label=T("外放必前置 AEC", "AEC req")),
            ArchEdge("mimi_enc", "emb_sum", kind="data", tensor_pill="[B,8,1]"),
            ArchEdge("emb_sum", "temp_tf", kind="data", tensor_pill="[B,1,4096]"),
            ArchEdge("temp_tf", "txt_head", kind="data", label="W_{t}"),
            ArchEdge("temp_tf", "depth_tf", kind="data", src_port="bottom", dst_port="top", label="h_{t}+W_{t}"),
            ArchEdge("depth_tf", "mimi_dec", kind="data", tensor_pill="[B,8,1]"),
            # Interrupt / spontaneous yield
            ArchEdge(
                "txt_head",
                "depth_tf",
                kind="interrupt",
                src_port="bottom",
                dst_port="top",
                label=T("自发切 <PAD> 退让", "Joint <PAD> yield"),
                label_pos=0.68,
            ),
            # Self-autoregressive feedback (sys prev step -> 17-way emb)
            ArchEdge(
                "depth_tf",
                "emb_sum",
                kind="data",
                src_port="top",
                dst_port="bottom",
                label=T("上拍系统 8 码回送", "Prev sys 8-RVQ"),
            ),
            # PersonaPlex green dashed injections
            ArchEdge("pp_tone", "mimi_enc", kind="control", src_port="bottom", dst_port="top"),
            ArchEdge("pp_prompt", "emb_sum", kind="control", src_port="bottom", dst_port="top"),
            ArchEdge("pp_kvpin", "temp_tf", kind="control", src_port="bottom", dst_port="top"),
        ],
        footer=T(
            "延迟与取舍：Δ_{a}=1 给出 (1+1)/12.5 = 160 ms 理论地板（实测 ~200 ms）；PersonaPlex-v1 用 KV Pinning 消除长程漂移，但有效对话回看窗缩为 W-S_{p}。",
            "Latency & trade-off: Δ_{a}=1 yields 160 ms floor (~200 ms live); PersonaPlex-v1 pins front S_{p} slots to stop drift, leaving W-S_{p} rolling slots.",
        ),
        footer_role="backbone",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-17: MiniCPM-o 4.5 (9B) 1 Hz Proactive Audiovisual TDM
# ---------------------------------------------------------------------------

def build_arch17_minicpmo45_tdm(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "MiniCPM-o 4.5 (9B) 1 Hz 主动视听 TDM 与异步发声整机解剖",
            "MiniCPM-o 4.5 (9B) 1 Hz Proactive Audiovisual TDM & Async TTS",
        ),
        subtitle=T(
            "每秒 76 tok 因果感知包无阻塞入 KV，首步门控决断听/说；异步 TTS 不占主干 KV，子片级红线快路径秒级急停",
            "76 tok/s causal <unit> packets enter KV non-blocking; async TTS stays off backbone KV with sub-chunk interrupt",
        ),
        col_weights=[1.14, 1.34, 1.06, 1.14, 0.88],
        col_gaps_min=(0.0, 68.0, 82.0, 0.0),
        row_gap=34.0,
        nodes=[
            # Col 0: Dual-modal encoders
            ArchNode(
                id="vis_enc",
                role="encode",
                title=T("1 fps 摄像头 -> 27L SigLIP2", "1 fps Cam -> 27L SigLIP2"),
                lines=(
                    T("+ Resampler 空间压缩", "+ Resampler spatial pool"),
                ),
                badge="64 tok / s",
                col=0,
                row=0,
            ),
            ArchNode(
                id="aud_enc",
                role="encode",
                title=T("16 kHz 麦 -> Whisper-med", "16 kHz Mic -> Whisper-med"),
                lines=(
                    T("流式编码 + AvgPool1d(5)", "Streaming + AvgPool1d(5)"),
                ),
                badge="10 tok / s",
                col=0,
                row=1,
            ),
            # Col 1: 1 Hz <unit> + Qwen3-8B Backbone KV
            ArchNode(
                id="qwen_kv",
                role="backbone",
                title=T("Qwen3-8B 主干 KV (1 Hz TDM)", "Qwen3-8B KV (1 Hz TDM)"),
                lines=(
                    T("每 1.0 s 打包 <unit> 76 tok", "Pack <unit> 76 tok / 1.0 s"),
                    T("(64 视 + 10 音 + 2 界符)", "(64 vis + 10 aud + 2 delim)"),
                    T("4000/3500 双水位 + RoPE 左移", "4000/3500 window + RoPE shift"),
                    T("4-bit 6.5 GiB | 运行态 10-12 GiB", "4-bit 6.5 GiB | 10-12 GiB live"),
                ),
                badge="Apache-2.0 · 9B",
                col=1,
                row=0,
                row_span=2,
            ),
            # Col 2: Top Gate + Bottom Interrupt Fast-Path
            ArchNode(
                id="gate",
                role="backbone",
                title=T("首步门控 listen_prob_scale", "Step-0 listen_prob_scale"),
                lines=(
                    T("<|listen|>: 静音等下秒", "<|listen|>: stay silent"),
                    T("<|speak|>: 吐 <=20 字隐态", "<|speak|>: <=20-char hidden"),
                ),
                col=2,
                row=0,
            ),
            ArchNode(
                id="fast_int",
                role="accent_red",
                title=T("子片 <|interrupt|> 快路径", "Sub-Chunk <|interrupt|>"),
                lines=(
                    T("越过 1.0 s 宏片界急停", "Bypasses 1.0 s chunk lag"),
                    T("截断 tts_thread / t2w_thread", "Aborts tts / t2w threads"),
                ),
                col=2,
                row=1,
                dashed=True,
            ),
            # Col 3: Async TTS Branch (off backbone KV)
            ArchNode(
                id="tts_lm",
                role="decode",
                title=T("2L Proj -> 20L 768d TTS LM", "2L Proj -> 20L 768d TTS LM"),
                lines=(
                    T("25 Hz FSQ 单码本生成", "25 Hz FSQ single-codebook"),
                    T("tts_thread 异步解码", "Async tts_thread decode"),
                ),
                col=3,
                row=0,
            ),
            ArchNode(
                id="t2w",
                role="decode",
                title=T("CosyVoice2 Token2Wav", "CosyVoice2 Token2Wav"),
                lines=(
                    T("28-tok 滑窗流式声码", "28-tok sliding vocoder"),
                    T("t2w_thread 异步渲染", "Async t2w_thread synth"),
                ),
                col=3,
                row=1,
            ),
            # Col 4: Speaker
            ArchNode(
                id="spk",
                role="output",
                title=T("24 kHz 扬声器", "24 kHz Speaker"),
                lines=(
                    T("28-tok 滑窗首包即播", "28-tok low-latency out"),
                    T("接红线急停即刻清队", "Flush queue on halt"),
                ),
                badge="24 kHz PCM",
                col=4,
                row=0,
                row_span=2,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_async_tts",
                title=T("异步发声支路（不占主干 KV）", "Async Speech Branch (Off KV)"),
                node_ids=("tts_lm", "t2w"),
                role="decode",
                dashed=True,
                pad_x=7.0,
                pad_top=24.0,
                pad_bottom=7.0,
            ),
        ],
        edges=[
            ArchEdge("vis_enc", "qwen_kv", kind="data", tensor_pill="64 tok"),
            ArchEdge("aud_enc", "qwen_kv", kind="data", tensor_pill="10 tok"),
            ArchEdge("qwen_kv", "gate", kind="data", tensor_pill="1 Hz"),
            ArchEdge(
                "gate",
                "qwen_kv",
                kind="control",
                routing="u_top",
                label=T("<|listen|> 静音等下秒 <unit>", "<|listen|> wait next 1 s <unit>"),
            ),
            ArchEdge("gate", "tts_lm", kind="data", label="<|speak|>"),
            ArchEdge("tts_lm", "t2w", kind="data", src_port="bottom", dst_port="top", tensor_pill="25 Hz FSQ"),
            ArchEdge("t2w", "spk", kind="data", tensor_pill="24 kHz"),
            # Interrupt fast path from audio stream / backbone to async threads
            ArchEdge("aud_enc", "fast_int", kind="interrupt", routing="u_bottom", label=T("强插检测触发子片级急停", "Barge-in triggers sub-chunk halt")),
            ArchEdge("fast_int", "tts_lm", kind="interrupt", label=T("截断", "Abort"), routing="h_mid", via_x_frac=0.35),
            ArchEdge("fast_int", "t2w", kind="interrupt", label=T("清队", "Flush")),
        ],
        footer=T(
            "端侧账本：50% 占空比下主干 KV 约增 4,770 tok/min（异步语音不占 KV），适配 16 GiB 端侧；子片快路径补齐 1 Hz 片界量化延迟。",
            "On-device budget: ~4,770 KV tok/min at 50% duty (async TTS off-KV) fits 16 GiB RAM; sub-chunk interrupt closes the 1 Hz boundary lag.",
        ),
        footer_role="decode",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-18: Sidecar / Hot-Swap / External Filter — Freeze-Omni / VITA / FlexDuo
# ---------------------------------------------------------------------------

def build_arch18_sidecar_freeze_vita_flexduo(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "冻结主干边车、双实例热切与外置过滤三联对照：Freeze-Omni / VITA-1.5 / FlexDuo",
            "Frozen Sidecar, Dual-Instance Hot-Swap & External Filter: Freeze-Omni / VITA-1.5 / FlexDuo",
        ),
        subtitle=T(
            "不重写原生全双工主干的三条工程路线：零遗忘冻结边车、双实例并发换手、外置 Idle 过滤防误打断",
            "Three routes that preserve text LLM intelligence: frozen sidecar, dual-instance swap, and pluggable Idle filter",
        ),
        mode="lanes",
        lane_gap=11.0,
        link_gap_pad=38.0,
        systems=[
            TopologySystem(
                name=T("Freeze-Omni", "Freeze-Omni"),
                subtitle=T("冻结边车 (2411.00774)", "Frozen Sidecar (2411.00774)"),
                accent_role="backbone",
                highlight_badge=T("冻结零遗忘 · 语义 3.62", "Frozen · Sem 3.62"),
                highlight_role="accent_red",
                nodes=[
                    CompareNode(
                        id="fo_enc",
                        role="encode",
                        title=T("12.5 Hz 编码器", "12.5 Hz Encoder"),
                        lines=(T("~350M 流式收音", "~350M streaming"),),
                        width_weight=1.12,
                    ),
                    CompareNode(
                        id="fo_llm",
                        role="accent_red",
                        title=T("冻结 Qwen2-7B", "Frozen Qwen2-7B"),
                        lines=(T("权重冻结零遗忘", "Frozen, zero forget"),),
                        dashed=True,
                        width_weight=1.06,
                    ),
                    CompareNode(
                        id="fo_head",
                        role="backbone",
                        title=T("三态头 + 双缓冲", "3-State + 2-Buf"),
                        lines=(T("听/播/停读写翻转", "Listen / Speak / Stop"),),
                        width_weight=1.04,
                    ),
                    CompareNode(
                        id="fo_dec",
                        role="decode",
                        title=T("~120M AR + TiCodec", "~120M AR + TiCodec"),
                        lines=(T("Prefix KV · 40 tok/s", "Prefix KV · 40 tok/s"),),
                        width_weight=0.96,
                    ),
                ],
                links=(
                    CompareLink("fo_enc", "fo_llm", kind="data", tensor_pill="12.5 Hz"),
                    CompareLink("fo_llm", "fo_head", kind="interrupt", label=T("冻结", "Frozen")),
                    CompareLink("fo_head", "fo_dec", kind="control", label=T("翻转", "Flip")),
                ),
                summary=T(
                    "保住文本智力（3.62/5），但跨块攒帧致平滑延迟 953 ms。",
                    "Keeps text IQ (3.62/5), but chunk buffering lifts lag to 953 ms.",
                ),
            ),
            TopologySystem(
                name=T("VITA / VITA-1.5", "VITA / VITA-1.5"),
                subtitle=T("双并发热切 (2408.05211)", "Dual-Instance (2408.05211)"),
                accent_role="encode",
                highlight_badge=T("免唤醒 · 角色互换", "Wake-Free Swap"),
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="vi_in",
                        role="input",
                        title=T("常开音视频流", "Always-On AV"),
                        lines=(T("免唤醒持续监听", "Wake-free capture"),),
                        width_weight=0.88,
                    ),
                    CompareNode(
                        id="vi_tok",
                        role="encode",
                        title=T("状态词 <1>/<2>", "State <1>/<2>"),
                        lines=(T("<1> 有效 / <2> 滤噪", "<1> Query / <2> Noise"),),
                        width_weight=1.02,
                    ),
                    CompareNode(
                        id="vi_dual",
                        role="backbone",
                        title=T("双实例 A 播 || B 听", "Inst A Speak || B Listen"),
                        lines=(T("A 播报同时 B 判新输入", "A speaks while B checks"),),
                        width_weight=1.14,
                    ),
                    CompareNode(
                        id="vi_out",
                        role="output",
                        title=T("红线热切接管", "Hot-Swap Output"),
                        lines=(T("停 A 播报，B 接管作答", "Halt A, B takes over"),),
                        width_weight=1.06,
                    ),
                ],
                links=(
                    CompareLink("vi_in", "vi_tok", kind="data"),
                    CompareLink("vi_tok", "vi_dual", kind="control", label="<1>/<2>"),
                    CompareLink("vi_dual", "vi_out", kind="interrupt", label=T("热切", "Swap")),
                ),
                summary=T(
                    "双推理实例并行热切，免改单模型内部结构，代价是 2x 显存。",
                    "Two live instances swap roles on barge-in at 2x VRAM cost.",
                ),
            ),
            TopologySystem(
                name=T("FlexDuo", "FlexDuo"),
                subtitle=T("外置可插拔 (2502.13472)", "Pluggable Gate (2502.13472)"),
                accent_role="output",
                highlight_badge=T("误打断 -23.1%", "False Cut -23.1%"),
                highlight_role="accent_green",
                nodes=[
                    CompareNode(
                        id="fd_win",
                        role="input",
                        title=T("Sliding Window", "Sliding Window"),
                        lines=(T("流式滑窗收帧", "Rolling audio"),),
                        width_weight=0.92,
                    ),
                    CompareNode(
                        id="fd_mgr",
                        role="encode",
                        title=T("Context / State Mgr", "Context / State Mgr"),
                        lines=(T("外置状态与上下文调度", "External state router"),),
                        width_weight=1.10,
                    ),
                    CompareNode(
                        id="fd_idle",
                        role="accent_green",
                        title=T("Idle 静默过滤态", "Idle Filter State"),
                        lines=(T("吸收附和与背景杂音", "Absorbs BC & noise"),),
                        width_weight=1.02,
                    ),
                    CompareNode(
                        id="fd_llm",
                        role="backbone",
                        title=T("任意半双工 LLM", "Any Half-Duplex"),
                        lines=(T("即插即用免改权重", "Plug-and-play core"),),
                        width_weight=0.96,
                    ),
                ],
                links=(
                    CompareLink("fd_win", "fd_mgr", kind="data"),
                    CompareLink("fd_mgr", "fd_idle", kind="control", label=T("三态", "3-State")),
                    CompareLink("fd_idle", "fd_llm", kind="control", label=T("直连", "Plug")),
                ),
                summary=T(
                    "三组件可挂接任意半双工模型，引入 Idle 态让误打断直降 23.1%。",
                    "Plugs onto any half-duplex LLM; Idle state cuts false barge-in 23.1%.",
                ),
            ),
        ],
        footer=T(
            "选型速判：严守文本智力防遗忘选 Freeze-Omni；已有强半双工模型需低成本加装防误打断选 FlexDuo；算力充裕求快速落地选 VITA 双实例。",
            "Selection guide: Freeze-Omni preserves frozen LLM IQ; FlexDuo retrofits any half-duplex LLM; VITA trades 2x VRAM for instant hot-swap.",
        ),
        footer_role="backbone",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-19: Frontier Variants — SyncLLM / SALMONN-omni / Fun-Audio-Duplex / VoiceChat
# ---------------------------------------------------------------------------

def build_arch19_variants_compact(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "全双工四大前沿变体紧凑对照：墙钟抗抖 / 免码本连续流 / 双分辨率 / 并行工具",
            "Four Frontier Duplex Variants: Wall-Clock / Codec-Free / Dual-Rate / Parallel Tool",
        ),
        subtitle=T(
            "围绕广域网 RTT、离散信息损失、主干算力与工具冷场四大瓶颈的定向突破",
            "Targeted breakthroughs for WAN RTT jitter, codec loss, backbone FLOPs, and tool-call dead air",
        ),
        mode="lanes",
        lane_gap=8.0,
        systems=[
            TopologySystem(
                name=T("SyncLLM", "SyncLLM"),
                subtitle=T("墙钟同步 (2409.15594)", "Wall-Clock (2409.15594)"),
                accent_role="encode",
                highlight_badge=T("前瞻 L_{a} 块抗 RTT", "L_{a}-Chunk Buffer"),
                highlight_role="encode",
                nodes=[
                    CompareNode("sy_1", "encode", T("25 Hz HuBERT", "25 Hz HuBERT"), lines=(T("去重离散单元", "Dedup audio units"),), width_weight=0.96),
                    CompareNode("sy_2", "encode", T("160-240 ms 块", "160-240 ms Chunk"), lines=(T("墙钟同步 [S0]/[S1]", "Sync [S0]/[S1]"),), width_weight=1.06),
                    CompareNode("sy_3", "backbone", T("Llama-3-8B", "Llama-3-8B"), lines=(T("双流并发预测", "Dual predictions"),), width_weight=0.88),
                    CompareNode("sy_4", "output", T("客户端 L_{a} 前瞻", "Client L_{a} Buffer"), lines=(T("存粮抗 RTT 抖动", "Hides WAN RTT"),), width_weight=1.02),
                ],
                links=(
                    CompareLink("sy_1", "sy_2", kind="data"),
                    CompareLink("sy_2", "sy_3", kind="data", label="[S0]/[S1]"),
                    CompareLink("sy_3", "sy_4", kind="control", label=T("抗抖动", "Anti-Jitter")),
                ),
                summary=T(
                    "L_{a}*T_{c} >= RTT/2+T_{infer}，吸收广域网抖动不欠载。",
                    "L_{a}*T_{c} >= RTT/2+T_{infer} absorbs WAN jitter without underrun.",
                ),
            ),
            TopologySystem(
                name=T("SALMONN-omni", "SALMONN-omni"),
                subtitle=T("免码本连续流 (2505.17060)", "Codec-Free (2505.17060)"),
                accent_role="backbone",
                highlight_badge=T("动态 thinking 态", "thinking Latent"),
                highlight_role="backbone",
                nodes=[
                    CompareNode("sa_1", "encode", T("25 Hz Mamba 流", "25 Hz Mamba"), lines=(T("连续特征免码本", "Codec-free stream"),), width_weight=1.02),
                    CompareNode("sa_2", "backbone", T("Llama-3-8B", "Llama-3-8B"), lines=(T("统一对话推理核", "Unified core"),), width_weight=0.88),
                    CompareNode("sa_3", "backbone", T("thinking 潜态", "thinking Latent"), lines=(T("听/打断/回声一体", "Listen/Barge/Echo"),), width_weight=1.08),
                    CompareNode("sa_4", "decode", T("CosyVoice2", "CosyVoice2"), lines=(T("流式还原波形", "Streaming wave"),), width_weight=0.92),
                ],
                links=(
                    CompareLink("sa_1", "sa_2", kind="data", label=T("连续流", "No VQ")),
                    CompareLink("sa_2", "sa_3", kind="control", label=T("状态切换", "State")),
                    CompareLink("sa_3", "sa_4", kind="data"),
                ),
                summary=T(
                    "绕开离散码本瓶颈，以可学习 thinking 态统一听、打断与回声屏蔽。",
                    "Skips discrete VQ; thinking latent unifies listen, barge-in & echo.",
                ),
            ),
            TopologySystem(
                name=T("Fun-Audio-Duplex", "Fun-Audio-Duplex"),
                subtitle=T("双分辨率 (2512.20156)", "Dual-Rate (2512.20156)"),
                accent_role="decode",
                highlight_badge=T("主干算力省 ~50%", "~50% Core FLOPs"),
                highlight_role="decode",
                nodes=[
                    CompareNode("fa_1", "input", T("实时流式输入", "Live Audio In"), lines=(T("因果分帧特征", "Causal features"),), width_weight=0.92),
                    CompareNode("fa_2", "backbone", T("5 Hz 压缩主干", "5 Hz Coarse Core"), lines=(T("低帧率省半算力", "Halves LLM FLOPs"),), width_weight=1.02),
                    CompareNode("fa_3", "decode", T("25 Hz 精修头", "25 Hz Refine Head"), lines=(T("上采样补全细节", "5x detail refine"),), width_weight=1.02),
                    CompareNode("fa_4", "output", T("高保真流式波形", "Hi-Fi Live Wave"), lines=(T("Apache-2.0 开源", "Apache-2.0 open"),), width_weight=0.96),
                ],
                links=(
                    CompareLink("fa_1", "fa_2", kind="data", tensor_pill="5 Hz"),
                    CompareLink("fa_2", "fa_3", kind="data", tensor_pill="5x Up"),
                    CompareLink("fa_3", "fa_4", kind="data", tensor_pill="25 Hz"),
                ),
                summary=T(
                    "主干降频至 5 Hz 省半数算力，再由轻量 25 Hz 精修头补齐声学细节。",
                    "5 Hz core halves FLOPs while a 25 Hz head restores acoustic detail.",
                ),
            ),
            TopologySystem(
                name=T("VoiceChat / X-Live", "VoiceChat / X-Live"),
                subtitle=T("11B 并行工具 (2609/2612)", "11B Tool-Dual (2609/2612)"),
                accent_role="output",
                highlight_badge=T("冷场降 ~70%", "Dead-Air -70%"),
                highlight_role="accent_green",
                nodes=[
                    CompareNode("vc_1", "input", T("实时双工语流", "Live Duplex In"), lines=(T("持续监听改口", "Tracks mid-edits"),), width_weight=0.9),
                    CompareNode("vc_2", "backbone", T("主音频垫话 T_{hold}", "Filler Track T_{hold}"), lines=(T("自然口语承接", "Spoken filler"),), width_weight=1.06),
                    CompareNode("vc_3", "accent_green", T("并行工具轨 T_{tool}", "Async Tool T_{tool}"), lines=(T("后台查库不阻塞", "Non-blocking API"),), width_weight=1.06),
                    CompareNode("vc_4", "output", T("核对回执播报", "Verify & Speak"), lines=(T("防双分支改口幻觉", "Blocks stale ack"),), width_weight=0.98),
                ],
                links=(
                    CompareLink("vc_1", "vc_2", kind="data"),
                    CompareLink("vc_2", "vc_3", kind="control", label=T("异步并发", "Parallel")),
                    CompareLink("vc_3", "vc_4", kind="interrupt", label=T("改口核回执", "Check Ack")),
                ),
                summary=T(
                    "主轨垫话并行查库（TOR 0.153/语义 4.33）；红注：改口必核后台回执。",
                    "Filler hides tool wait (TOR 0.153/4.33); always verify receipts on edits.",
                ),
            ),
        ],
        footer=T(
            "四大变体分工互补：SyncLLM 治弱网、SALMONN-omni 去码本、Fun-Audio-Chat-Duplex 压算力、VoiceChat/X-Live Dual 消工具冷场（改口严核回执防幻觉）。",
            "Complementary wins: SyncLLM fights RTT, SALMONN-omni drops VQ, Fun-Audio-Duplex halves FLOPs, VoiceChat/X-Live cuts tool dead air (verify receipts!).",
        ),
        footer_role="output",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-20: Full-Duplex Front-End Perception & Internalized Control Loop
# ---------------------------------------------------------------------------

def build_arch20_duplex_control_stack(lang: str = "zh") -> tuple[str, ArchSvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "全双工前级感知与控制内化端到端闭环（AEC -> VAD -> EOT/VAP -> 五态 FSM）",
            "End-to-End Full-Duplex Front-End Perception & Internalized Control Loop",
        ),
        subtitle=T(
            "硬件参考路除回声、施密特滞回挡碎音、双路 EOT/VAP+口吃挂起判轮次，红线清队与绿线自监听/偏置闭合环路",
            "AEC ref cancels echo, Schmitt VAD stabilizes frames, dual EOT/VAP+stutter hold gates turns, red flush & green feedback close the loop",
        ),
        col_weights=[0.98, 0.96, 1.32, 1.14, 1.14],
        col_gaps_min=(0.0, 0.0, 0.0, 114.0),
        row_gap=18.0,
        nodes=[
            # Col 0: Mic + AEC
            ArchNode(
                id="mic_in",
                role="input",
                title=T("近场麦 + 漏声", "Mic + Room Echo"),
                lines=(
                    T("16/24 kHz 实时采帧", "16/24 kHz live frames"),
                    T("含扬声器直达/反射声", "Mixed speech + echo"),
                ),
                col=0,
                row=0,
            ),
            ArchNode(
                id="aec",
                role="encode",
                title=T("AEC3 / NLMS + DTLN-aec", "AEC3 / NLMS + DTLN-aec"),
                lines=(
                    T("线性抵消 + 非线性残余", "Linear + neural residual"),
                    T("ERLE > 25 dB 防自断", "ERLE > 25 dB anti-loop"),
                ),
                col=0,
                row=1,
            ),
            # Col 1: Schmitt VAD
            ArchNode(
                id="vad",
                role="encode",
                title=T("施密特滞回 VAD", "Schmitt Hysteresis VAD"),
                lines=(
                    T("Silero / FireRedVAD", "Silero / FireRedVAD"),
                    T("挡清塞音 /p,t,k/ 误切", "Blocks plosive splits"),
                    T("双阈值 θ_{hi}/θ_{lo} + N_{hang}", "Dual θ_{hi}/θ_{lo} + N_{hang}"),
                ),
                badge="10-30 ms",
                col=1,
                row=0,
                row_span=2,
            ),
            # Col 2: Dual-Path EOT Parallel Comparison
            ArchNode(
                id="eot_txt",
                role="backbone",
                title=T("上路 · ASR + 文本 EOT", "Top · ASR + Text EOT"),
                lines=(
                    T("LiveKit / TEN Turn Det", "LiveKit / TEN Turn Det"),
                    T("语义句法完整度 p_{sem}", "Syntactic closure p_{sem}"),
                ),
                col=2,
                row=0,
            ),
            ArchNode(
                id="eot_wav",
                role="backbone",
                title=T("下路 · 波形 EOT / VAP 256", "Bottom · Wave EOT / VAP"),
                lines=(
                    T("Smart-Turn v3 / Fish ATD", "Smart-Turn v3 / Fish ATD"),
                    T("VAP 256 态 + 口吃挂起 2 s", "VAP 256 + 2 s stutter hold"),
                ),
                col=2,
                row=1,
            ),
            # Col 3: Five-State FSM
            ArchNode(
                id="fsm",
                role="backbone",
                title=T("五态 FSM 控制核", "5-State FSM Core"),
                lines=(
                    T("SILENCE / LISTEN / THINK", "SILENCE / LISTEN / THINK"),
                    T("SPEAK / DUAL 五态仲裁", "SPEAK / DUAL arbitration"),
                    T("区分轻应回馈与真强插", "Splits BC vs true barge-in"),
                    T("融合 p_{eot} 与抢话分 S_{barge}", "Fuses p_{eot} & S_{barge}"),
                ),
                badge="L0-L2 Control",
                col=3,
                row=0,
                row_span=2,
            ),
            # Col 4: Playback Control + Speaker & Internalized Feedback
            ArchNode(
                id="play_ctl",
                role="decode",
                title=T("AdaptDuplex 播控", "AdaptDuplex Queue"),
                lines=(
                    T("Softmax 前 logit 偏置注入", "Pre-Softmax logit bias"),
                    T("退让率免重训在线可调", "Training-free yield tuning"),
                ),
                col=4,
                row=0,
            ),
            ArchNode(
                id="speaker",
                role="output",
                title=T("扬声器 + 硬件参考", "Speaker + HW Ref"),
                lines=(
                    T("输出 AEC Ref 参考流", "Emits AEC Ref stream"),
                    T("Self-Listening 实播回注", "Self-Listening playback"),
                ),
                col=4,
                row=1,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="g_eot",
                title=T("双路 EOT 并行对照", "Dual-Path EOT Compare"),
                node_ids=("eot_txt", "eot_wav"),
                role="backbone",
                dashed=True,
                pad_x=7.0,
                pad_top=22.0,
                pad_bottom=6.0,
            ),
        ],
        edges=[
            ArchEdge("mic_in", "aec", kind="data", src_port="bottom", dst_port="top"),
            ArchEdge("aec", "vad", kind="data", label=T("净人声", "Clean")),
            ArchEdge("vad", "eot_txt", kind="data"),
            ArchEdge("vad", "eot_wav", kind="data"),
            ArchEdge("eot_txt", "fsm", kind="data", label="p_{sem}"),
            ArchEdge("eot_wav", "fsm", kind="data", label="p_{pros}/VAP"),
            ArchEdge(
                "fsm",
                "play_ctl",
                kind="interrupt",
                label="Cancel/Flush",
                src_port="right",
                dst_port="left",
                src_port_frac=0.16,
                dst_port_frac=0.28,
                routing="h_mid",
                via_x_frac=0.14,
            ),
            ArchEdge(
                "fsm",
                "play_ctl",
                kind="control",
                label="AdaptDuplex",
                src_port="right",
                dst_port="left",
                src_port_frac=0.58,
                dst_port_frac=0.76,
                routing="h_mid",
                via_x_frac=0.86,
            ),
            ArchEdge("play_ctl", "speaker", kind="data", src_port="bottom", dst_port="top"),
            ArchEdge(
                "speaker",
                "fsm",
                kind="control",
                routing="u_bottom",
                label=T("Self-Listening 实播回注", "Self-Listening playback"),
                label_pos=0.66,
            ),
            ArchEdge(
                "speaker",
                "aec",
                kind="control",
                routing="u_bottom",
                label=T("AEC Ref 扬声器硬件参考路", "AEC Ref hardware speaker loopback"),
            ),
        ],
        footer=T(
            "工程红线：AEC 必须前置硬件时钟边界（普通降噪不能替代）；口吃挂起将默认 75% 误截压至 4.5%；Self-Listening 将打断续答准确率从 7.8% 升至 73.0%。",
            "Hard lines: AEC must sit at HW clock boundary; stutter hold cuts false splits 75%->4.5%; Self-Listening lifts post-barge-in accuracy 7.8%->73.0%.",
        ),
        footer_role="encode",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# Exported SPECS Registry for scripts/svg_kit/build_all.py
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_arch_ch09_duplex_roots_dgslm_omniflatten_lslm.svg", build_arch15_duplex_roots),
    ("svg_arch_ch09_moshi_personaplex.svg", build_arch16_moshi_personaplex),
    ("svg_arch_ch09_minicpmo45_tdm.svg", build_arch17_minicpmo45_tdm),
    ("svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg", build_arch18_sidecar_freeze_vita_flexduo),
    ("svg_arch_ch09_variants_syncllm_salmonn_voicechat.svg", build_arch19_variants_compact),
    ("svg_arch_ch09_duplex_control_stack.svg", build_arch20_duplex_control_stack),
]

HEIGHT_LIMITS: dict[str, tuple[float, float]] = {
    "svg_arch_ch09_duplex_roots_dgslm_omniflatten_lslm.svg": (560.0, 650.0),
    "svg_arch_ch09_moshi_personaplex.svg": (620.0, 720.0),
    "svg_arch_ch09_minicpmo45_tdm.svg": (580.0, 670.0),
    "svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg": (580.0, 680.0),
    "svg_arch_ch09_variants_syncllm_salmonn_voicechat.svg": (580.0, 680.0),
    "svg_arch_ch09_duplex_control_stack.svg": (540.0, 630.0),
}
