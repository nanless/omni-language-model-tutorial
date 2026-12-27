"""Native bilingual system architecture SVG renderers for Vol.1 Ch02-Ch04 (ARCH-01 to ARCH-06).

Exports module-level ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]``
conforming to ``scripts/svg_kit/build_all.py`` native bilingual contract.

Covers:
  ARCH-01  svg_arch_ch02_ssl_wavlm_beats_mert.svg         (Ch02 sec-2-3, frontends,   H<=560/650)
  ARCH-02  svg_arch_ch02_aut_salmonn_adapters.svg         (Ch02 sec-2-4, frontends,   H<=560/650)
  ARCH-03  svg_arch_ch03_codec_lineage_encodec_dac_s3.svg (Ch03 sec-3-2, codecs,      H<=580/670)
  ARCH-04  svg_arch_ch03_mimi_moss_focalcodec.svg         (Ch03 sec-3-3, codecs,      H<=580/670)
  ARCH-05  svg_arch_ch04_whisper_parakeet_qwen3asr.svg    (Ch04 sec-4-1, asr_speaker, H<=600/700)
  ARCH-06  svg_arch_ch04_speaker_redimnet_sortformer_tse.svg (Ch04 sec-4-4, asr_speaker, H<=580/670)
"""
from __future__ import annotations

from typing import Callable

from .arch_primitives import (
    ArchBlockDiagram,
    ArchEdge,
    ArchNode,
    ArchTopologyCompare,
    CompareLink,
    CompareNode,
    DEFAULT_ARCH_WIDTH,
    SubsystemGroup,
    T,
    TopologySystem,
)
from .layouts import SvgCanvas


# ---------------------------------------------------------------------------
# ARCH-01: Four SSL Audio Encoder Families (Ch02 sec-2-3)
# Budget: W=1140.0, H_zh <= 560, H_en <= 650
# ---------------------------------------------------------------------------

def build_arch_01_ssl_wavlm_beats_mert(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "自监督听觉编码器四大家族架构对照：WavLM / BEST-RQ / BEATs / EAT & MERT",
            "Four Self-Supervised Audio Encoders: WavLM, BEST-RQ, BEATs, and EAT & MERT",
        ),
        subtitle=T(
            "白话导览：给连续声波造“完形填空答案”的四条路线——离线聚类、随机固定尺、迭代事件词典与 2D 潜预测/乐理双师",
            "Plain guide: Four masked-prediction target paradigms—offline k-means, frozen random codes, iterative event tokens, and 2D EMA/music teachers",
        ),
        mode="lanes",
        lane_gap=4.5,
        width=DEFAULT_ARCH_WIDTH,
        systems=[
            TopologySystem(
                name=T("WavLM", "WavLM"),
                subtitle=T("加噪 + 门控偏置", "Denoise + Rel-Pos"),
                accent_role="encode",
                highlight_badge="16k -> 50 Hz (20ms)",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="w_in",
                        role="input",
                        title=T("混叠输入 + 7L CNN", "Noisy Mix + 7L CNN"),
                        lines=[
                            T(
                                "主+干扰(<50%重叠)；(B,16k)->50Hz",
                                "Prim+Sec (<50% ovl); (B,16k)->50Hz",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="w_enc",
                        role="backbone",
                        title=T("门控相对偏置 TF", "Gated Rel-Pos TF"),
                        lines=[
                            T(
                                "掩码还原主声；中高层音素达峰",
                                "Masked denoise; mid-upper peak",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="w_obj",
                        role="output",
                        title=T("HuBERT K-means CE", "HuBERT K-means CE"),
                        lines=[
                            T(
                                "两轮 K=100->500；T=0.1 猜主声",
                                "2-iter K=100->500; T=0.1 clean",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="w_in",
                        dst="w_enc",
                        kind="data",
                        tensor_pill="(B,50,768) bf16",
                    ),
                    CompareLink(
                        src="w_enc",
                        dst="w_obj",
                        kind="control",
                        label=T("离线伪标签", "Offline ID"),
                    ),
                ],
                summary=T(
                    "ASR/声纹与 Mimi 教师标杆；1D 弱于多声景。",
                    "ASR/SV & Mimi teacher; 1D lags scenes.",
                ),
            ),
            TopologySystem(
                name=T("BEST-RQ / NEST", "BEST-RQ / NEST"),
                subtitle=T("随机固定尺 · 免迭代", "Frozen Proj · 1-Stage"),
                accent_role="backbone",
                highlight_badge="16k -> 12.5-25 Hz",
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="b_in",
                        role="input",
                        title=T("100Hz Mel + 8x 卷积", "100Hz Mel + 8x Conv"),
                        lines=[
                            T(
                                "FastConformer 8x；(B,100,80)->12.5Hz",
                                "FastConformer 8x; (B,100,80)->12.5Hz",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="b_rq",
                        role="encode",
                        title=T("随机固定投影量化", "Frozen Random Quant"),
                        lines=[
                            T(
                                "冻结投影+冻结码本；L2 最近邻",
                                "Fixed proj+codes; L2 NN, zero train",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="b_obj",
                        role="output",
                        title=T("单轮掩码 CE (免聚类)", "1-Stage Mask CE"),
                        lines=[
                            T(
                                "免离线 K-means I/O；千万小时直训",
                                "No k-means I/O; multi-M-hr base",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="b_in",
                        dst="b_rq",
                        kind="data",
                        tensor_pill="(B,12.5,512) bf16",
                    ),
                    CompareLink(
                        src="b_rq",
                        dst="b_obj",
                        kind="interrupt",
                        label=T("冻结免梯", "Frozen/NoGrad"),
                    ),
                ],
                summary=T(
                    "千万小时多语低成本底座；小语料纯度略弱。",
                    "Low-cost mega-scale SSL; weaker on tiny data.",
                ),
            ),
            TopologySystem(
                name=T("BEATs / OpenBEATs", "BEATs / OpenBEATs"),
                subtitle=T("2D 谱块 · 迭代词典", "2D Patch · Iter Tok"),
                accent_role="decode",
                highlight_badge="16x16 · 25-50 Hz",
                highlight_role="decode",
                nodes=[
                    CompareNode(
                        id="bt_in",
                        role="input",
                        title=T("2D 16x16 时频谱块", "2D 16x16 Mel Patch"),
                        lines=[
                            T(
                                "二维分块保留多声部并发；(B,N_p,768) fp32",
                                "2D grid keeps polyphony; (B,N_p,768) fp32",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="bt_enc",
                        role="backbone",
                        title=T("双向 ViT 掩码编码器", "Bidir ViT Encoder"),
                        lines=[
                            T(
                                "75% 谱块掩码建模环境声、瞬态与多源谐波",
                                "75% patch masking models scenes & transients",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="bt_tok",
                        role="decode",
                        title=T("迭代声学 Tokenizer", "Iter Audio Tokenizer"),
                        lines=[
                            T(
                                "随机投影起步交替蒸馏，生成高语义事件码",
                                "Random proj -> iterative semantic event IDs",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="bt_in",
                        dst="bt_enc",
                        kind="data",
                        tensor_pill="(B,N_p,768) bf16",
                    ),
                    CompareLink(
                        src="bt_enc",
                        dst="bt_tok",
                        kind="control",
                        label=T("交替自举", "Iter Distill"),
                    ),
                ],
                summary=T(
                    "通用音频事件理解首选（SALMONN）；非因果。",
                    "Top audio-event encoder (SALMONN); non-causal.",
                ),
            ),
            TopologySystem(
                name=T("EAT & MERT", "EAT & MERT"),
                subtitle=T("EMA 潜预测 / 音乐 CQT", "EMA Latent / CQT"),
                accent_role="output",
                highlight_badge="2D EMA / 75 Hz CQT",
                highlight_role="output",
                nodes=[
                    CompareNode(
                        id="em_in",
                        role="input",
                        title=T("逆块掩码 / 音乐 CQT", "Inv-Block / CQT+Mel"),
                        lines=[
                            T(
                                "EAT 80% 大块涂黑；MERT 12 半音等比 CQT",
                                "EAT 80% inv-block mask; MERT 12-semitone CQT",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="em_enc",
                        role="backbone",
                        title=T("EMA 教师 / 双师蒸馏", "EMA / Dual Teachers"),
                        lines=[
                            T(
                                "EAT 动量 0.999 防坍缩；MERT 声学 RVQ+CQT",
                                "EAT EMA(0.999); MERT acoustic RVQ + CQT",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="em_obj",
                        role="output",
                        title=T("帧+句双损 / REPA 教师", "Frame+Utt / REPA"),
                        lines=[
                            T(
                                "EAT 帧+句 MSE 对齐；MERT 和弦八度几何不变",
                                "EAT Frame+Utt MSE; MERT octave-invariant",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="em_in",
                        dst="em_enc",
                        kind="data",
                        tensor_pill="(B,T,768) bf16",
                    ),
                    CompareLink(
                        src="em_enc",
                        dst="em_obj",
                        kind="control",
                        label=T("潜空间/双师", "Latent/Dual"),
                    ),
                ],
                summary=T(
                    "EAT 强于声景，MERT 为音乐 REPA；弱于音素。",
                    "EAT leads scenes, MERT music REPA; weaker ASR.",
                ),
            ),
        ],
        footer=T(
            "失效边界：切忌盲抽 SSL 最顶层（重构头拉低音素纯度，须用 SUPERB 层融合或验证集中高层）；四家族主体为离线双向，流式场景须改因果/分块前端。",
            "Boundary: Never take the top SSL layer blindly (reconstruction heads lower phoneme purity; use SUPERB fusion); offline encoders need causal/chunked variants for streaming.",
        ),
        footer_role="encode",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-02: Audio Frontend-to-LLM Projectors (Ch02 sec-2-4)
# Budget: W=1140.0, H_zh <= 560, H_en <= 650
# ---------------------------------------------------------------------------

def build_arch_02_aut_salmonn_adapters(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "端到端听觉前端到 LLM 投影器对照：AuT / SALMONN / Voxtral + 五类适配器",
            "Audio Frontend-to-LLM Projectors: AuT, SALMONN, and Voxtral + 5 Adapters",
        ),
        subtitle=T(
            "白话导览：把 100 Hz 梅尔谱压缩成 LLM 吃得下的低率向量——对比入口直压、双路查询重采样与 0 ms 因果适配的 10 分钟显存账",
            "Plain guide: Compressing 100 Hz Mel frames into LLM tokens—comparing native Conv2D stem, dual-encoder Q-Former, and 0 ms causal adapters",
        ),
        mode="lanes",
        lane_gap=10.0,
        width=DEFAULT_ARCH_WIDTH,
        systems=[
            TopologySystem(
                name=T("Qwen-Omni AuT", "Qwen-Omni AuT"),
                subtitle=T("3x Conv2D 原生降采", "Native 3x Conv2D"),
                accent_role="encode",
                highlight_badge="12.5 / 6.25 Hz",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="a_mel",
                        role="input",
                        title=T("100 Hz 128-Mel 动态窗", "100 Hz Mel Dyn Win"),
                        lines=[
                            T(
                                "按实长动态切窗，去 30s 补零；(B,100T,128) fp32",
                                "Dynamic duration (no 30s pad); (B,100T,128) fp32",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="a_conv",
                        role="encode",
                        title=T("3级 Conv2D + 分块 TF", "3x Conv2D + Chunk TF"),
                        lines=[
                            T(
                                "入口 8x 原生 12.5 Hz (80ms)；RF=165ms, 前瞻 70ms",
                                "8x stem -> 12.5 Hz (80ms); RF=165ms, 70ms LA",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="a_proj",
                        role="backbone",
                        title=T("轻投影 -> LLM 前缀", "Light Proj -> LLM"),
                        lines=[
                            T(
                                "T_a -> D_llm (4级可 6.25Hz)；10 min -> 7,500 tok",
                                "T_a -> D_llm (6.25Hz opt); 10 min -> 7,500 tok",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="a_mel",
                        dst="a_conv",
                        kind="data",
                        tensor_pill="3x Conv2D (8x)",
                    ),
                    CompareLink(
                        src="a_conv",
                        dst="a_proj",
                        kind="data",
                        tensor_pill="(B,12.5T,D_a) bf16",
                    ),
                ],
                summary=T(
                    "10 min KV: 953.5 MiB (降 15.6x 算力)；6.25 Hz 再减半至 484.8 MiB。",
                    "10-min KV: 953.5 MiB (15.6x FLOP cut); 6.25 Hz halves KV to 484.8 MiB.",
                ),
            ),
            TopologySystem(
                name=T("SALMONN 双编码器", "SALMONN Dual-Enc"),
                subtitle=T("Whisper+BEATs+Q-Former", "Whisper+BEATs+QF"),
                accent_role="backbone",
                highlight_badge="W=17 -> ~3.0 Hz",
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="s_dual",
                        role="input",
                        title=T("Whisper + BEATs 双路", "Whisper + BEATs Dual"),
                        lines=[
                            T(
                                "Whisper 50Hz 语义 + BEATs 声景帧级对齐拼接",
                                "Whisper 50Hz speech + BEATs audio frame concat",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="s_qf",
                        role="encode",
                        title=T("窗级 Q-Former 重采样", "Window Q-Former"),
                        lines=[
                            T(
                                "每窗 W=17 帧 (0.34s) 经 Nq=1 交叉注意 (~5.1M)",
                                "W=17 frames (0.34s), Nq=1 cross-attn (~5.1M)",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="s_llm",
                        role="backbone",
                        title=T("极短前缀直入 LLM", "Compact LLM Prefix"),
                        lines=[
                            T(
                                "(B, 3T, D_llm) bf16 拼接；10 min 压至 1,765 tok",
                                "(B, 3T, D_llm) bf16; 10 min -> 1,765 tokens",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="s_dual",
                        dst="s_qf",
                        kind="data",
                        tensor_pill="(B,50T,D_w+D_b)",
                    ),
                    CompareLink(
                        src="s_qf",
                        dst="s_llm",
                        kind="control",
                        label=T("查询压缩 17x", "17x Query Comp"),
                    ),
                ],
                summary=T(
                    "10 min KV: 236.6 MiB (降 253x)；窗>0.3s 混叠音节，静音仍占窗。",
                    "10-min KV: 236.6 MiB (253x cut); >0.3s blurs syllables, pads silence.",
                ),
            ),
            TopologySystem(
                name=T("Voxtral + 5类适配器", "Voxtral + 5 Adapters"),
                subtitle=T("0 ms 因果 + SLAM-ASR", "0 ms Causal + 5 Types"),
                accent_role="output",
                highlight_badge=T("0 ms 前瞻 · 五类谱系", "0 ms LA · 5 Adapters"),
                highlight_role="output",
                nodes=[
                    CompareNode(
                        id="v_stem",
                        role="input",
                        title=T("Voxtral 因果流式前端", "Voxtral Causal Stem"),
                        lines=[
                            T(
                                "2L 因果 Stem(50Hz) + 32L 15s 滑窗，前瞻严格 0 ms",
                                "2L Causal Stem(50Hz) + 32L 15s SWA, 0 ms LA",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="v_five",
                        role="decode",
                        title=T("SLAM-ASR 五类投影谱系", "5 Projector Families"),
                        lines=[
                            T(
                                "1.拼帧MLP(r=4/5/8) 2.因果Conv1D 3.Q-Former 4.CIF 5.门控XATTN",
                                "1.Stack-MLP 2.Causal Conv1D 3.Q-Former 4.CIF 5.Gated XATTN",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="v_out",
                        role="output",
                        title=T("T_audio -> D_llm 接口", "T_audio -> D_llm Out"),
                        lines=[
                            T(
                                "Voxtral 用 r=4 MLP -> 12.5 Hz；CIF ~3.5Hz；XATTN 0前缀",
                                "Voxtral r=4 MLP -> 12.5 Hz; CIF ~3.5Hz; XATTN 0-pfx",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="v_stem",
                        dst="v_five",
                        kind="data",
                        tensor_pill="(B,50T,1280) bf16",
                    ),
                    CompareLink(
                        src="v_five",
                        dst="v_out",
                        kind="interrupt",
                        label=T("零前瞻因果", "Strict Causal"),
                    ),
                ],
                summary=T(
                    "10 min KV: MLP/Conv 953.5 MiB; CIF 278.5; XATTN 16(+外置 KV)。",
                    "10-min KV: MLP 953.5; CIF 278.5; XATTN 16 MiB (+ext static KV).",
                ),
            ),
        ],
        footer=T(
            "失效边界：前缀压 r 倍换 r 倍 KV 与 r^2 倍注意力节省；但外置门控 XATTN 削弱深层多跳推理（Audio Flamingo 3 回归前缀 MLP），Q-Former/CIF 过压会损时间定位。",
            "Boundary: r-x prefix compression yields r-x KV and r^2-x attention savings; yet external gated XATTN hurts deep multi-hop reasoning (Audio Flamingo 3 returned to prefix MLP).",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-03: Three Neural Audio Codec Lineages (Ch03 sec-3-2)
# Budget: W=1140.0, H_zh <= 580, H_en <= 670
# ---------------------------------------------------------------------------

def build_arch_03_codec_lineage_encodec_dac_s3(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "三代神经编解码谱系对照：EnCodec / DAC vs. S3 / X-Codec 2.0 vs. Voxtral Codec",
            "Three Neural Codec Lineages: EnCodec/DAC, S3/X-Codec 2.0, and Voxtral Codec",
        ),
        subtitle=T(
            "白话导览：从多级残差字典（高码率难建模），转向语义单流无死码 FSQ，再到“语义 VQ + 36D 声学 FSQ”分流混合",
            "Plain guide: From multi-level RVQ (harder for LMs) to semantic single-stream FSQ and hybrid 1-sem-VQ + 36D unpacked-FSQ designs",
        ),
        mode="lanes",
        lane_gap=10.0,
        width=DEFAULT_ARCH_WIDTH,
        systems=[
            TopologySystem(
                name=T("一代 · 声学 RVQ", "Gen 1 · Acoustic RVQ"),
                subtitle=T("EnCodec / DAC 残差奠基", "EnCodec / DAC Residual"),
                accent_role="encode",
                highlight_badge="50-86 Hz · 8-9cb · 4-7.8k",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="c1_enc",
                        role="input",
                        title=T("SEANet 卷积 + Snake", "SEANet Conv + Snake"),
                        lines=[
                            T(
                                "EnCodec 24k/75Hz 因果；DAC 50/86Hz Snake+L2球面",
                                "EnCodec 24k/75Hz causal; DAC Snake + L2-sphere",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c1_rvq",
                        role="backbone",
                        title=T("8-9级 RVQ + 随机丢弃", "8-9 lvl RVQ + Drop"),
                        lines=[
                            T(
                                "逐级扣残差 r_q = r_{q-1}-q_q；V=1024/级, GAN 重建",
                                "Residual r_q = r_{q-1}-q_q; V=1024/cb, GAN loss",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c1_out",
                        role="decode",
                        title=T("高保真声学波形重建", "High-Fidelity Decode"),
                        lines=[
                            T(
                                "(B,Q,T) int32 码本优先；DAC 4k PESQ 2.72 / 44k基线",
                                "(B,Q,T) int32 cb-first; DAC 4k PESQ 2.72 / 44k",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="c1_enc",
                        dst="c1_rvq",
                        kind="data",
                        tensor_pill="(B,50-86,512) fp32",
                    ),
                    CompareLink(
                        src="c1_rvq",
                        dst="c1_out",
                        kind="interrupt",
                        label=T("多流难建模", "Hard for LM"),
                    ),
                ],
                summary=T(
                    "LLM 权衡：8-9 路码本需延迟/深度子网；截 1 kbps 音质骤跌至 PESQ 1.13。",
                    "LM trade-off: 8-9 streams need delay/RQ heads; 1 kbps drops PESQ to 1.13.",
                ),
            ),
            TopologySystem(
                name=T("二代 · 语义单流 FSQ", "Gen 2 · Semantic FSQ"),
                subtitle=T("S3Tokenizer / X-Codec 2.0", "S3 / X-Codec 2.0"),
                accent_role="backbone",
                highlight_badge="25-50 Hz · 1-cb · 0.8k",
                highlight_role="backbone",
                nodes=[
                    CompareNode(
                        id="c2_enc",
                        role="encode",
                        title=T("ASR / WavLM 语义引导", "ASR / WavLM Guided"),
                        lines=[
                            T(
                                "S3: ASR 语义 25/50Hz；X-Codec 2.0: WavLM+声学",
                                "S3: ASR sem 25/50Hz; X-Codec 2.0: WavLM+ac",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c2_fsq",
                        role="backbone",
                        title=T("单码本无死码 FSQ", "Single-Codebook FSQ"),
                        lines=[
                            T(
                                "[4]^8 网格 V=65,536；16 bit/帧，0 死码 100% 活跃",
                                "[4]^8 grid V=65,536; 16 b/fr, 0 dead codes",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c2_out",
                        role="output",
                        title=T("扁平单流直入文本 LLM", "Flat 1-Stream -> LLM"),
                        lines=[
                            T(
                                "(B,T,1) int32 免改 LM；0.80 kbps, PESQ 2.43/WER 2.47%",
                                "(B,T,1) int32 drop-in; 0.80k, PESQ 2.43 / WER 2.47%",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="c2_enc",
                        dst="c2_fsq",
                        kind="control",
                        label=T("语义锚定", "Sem Anchor"),
                    ),
                    CompareLink(
                        src="c2_fsq",
                        dst="c2_out",
                        kind="data",
                        tensor_pill="(B,25-50,1) int32",
                    ),
                ],
                summary=T(
                    "LLM 最易学：单表直扩词表；代价是 50 Hz 序列较长且多为非流式离线。",
                    "Easiest drop-in for text LMs; 50 Hz runs long and mostly offline.",
                ),
            ),
            TopologySystem(
                name=T("三代 · 混合双支路", "Gen 3 · Hybrid VQ+FSQ"),
                subtitle=T("Voxtral 语义+声学分流", "Voxtral Dual-Branch"),
                accent_role="output",
                highlight_badge="12.5 Hz · 1VQ+36D · 2.14k",
                highlight_role="output",
                nodes=[
                    CompareNode(
                        id="c3_enc",
                        role="input",
                        title=T("12.5 Hz 因果编码器", "12.5 Hz Causal Enc"),
                        lines=[
                            T(
                                "24 kHz -> 12.5 Hz (80 ms/帧)；(B,12.5T,D) bf16",
                                "24 kHz -> 12.5 Hz (80 ms); (B,12.5T,D) bf16",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c3_hyb",
                        role="backbone",
                        title=T("1语义VQ + 36D非打包FSQ", "1 Sem-VQ + 36D FSQ"),
                        lines=[
                            T(
                                "语义 1x8192 VQ (7.6%) + 声学 36x21档 FSQ (1976 bps)",
                                "Sem 1x8192 VQ (7.6%) + Ac 36x21 FSQ (1976 bps)",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="c3_out",
                        role="output",
                        title=T("主干轻语义 + 并行声学头", "Sem LM + Parallel Head"),
                        lines=[
                            T(
                                "主 LM 仅测 7.6% 语义比特；并行头直出 36D 零死码",
                                "Main LM models 7.6% bits; parallel head fills 36D",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="c3_enc",
                        dst="c3_hyb",
                        kind="data",
                        tensor_pill=T("13b + 158b/帧", "13b + 158b/fr"),
                    ),
                    CompareLink(
                        src="c3_hyb",
                        dst="c3_out",
                        kind="control",
                        label=T("语义/声学分担", "Sem/Ac Split"),
                    ),
                ],
                summary=T(
                    "LLM 权衡：12.5 Hz 因果低延迟，把语言推理与声学保真清晰拆给两套头。",
                    "12.5 Hz causal streaming; cleanly splits linguistic and acoustic heads.",
                ),
            ),
        ],
        footer=T(
            "失效边界：十进制码率 R = f_r * sum(log2 V_q)；FSQ 虽无死码，仍须监控归一化熵防分布塌向中心格点；重建 PESQ 高不自动等于 LM 好学（须核验生成 dWER 落差）。",
            "Boundary: Bitrate R = f_r * sum(log2 V_q); FSQ removes dead codes yet still needs entropy checks against center collapse; high PESQ does not guarantee low LM generation dWER.",
        ),
        footer_role="encode",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-04: Mimi Split-RVQ Anatomy + MOSS-Audio-Tokenizer & FocalCodec (Ch03 sec-3-3)
# Budget: W=1140.0, H_zh <= 580, H_en <= 670
# ---------------------------------------------------------------------------

def build_arch_04_mimi_moss_focalcodec(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "Mimi 端到端并行 Split-RVQ 解剖与现役对照（MOSS-Audio-Tokenizer / FocalCodec）",
            "Mimi Parallel Split-RVQ Anatomy with MOSS-Audio-Tokenizer & FocalCodec",
        ),
        subtitle=T(
            "白话导览：把“语义 CB1”与“声学 CB2..8”分家并行，用红线斩断残差梯度倒灌，守住 12.5 Hz / 1.1 kbps 因果流式链路",
            "Plain guide: Splitting semantic CB1 and acoustic CB2..8 into parallel branches blocks gradient leakage across 12.5 Hz / 1.1 kbps causal streaming",
        ),
        width=DEFAULT_ARCH_WIDTH,
        row_gap=34.0,
        col_weights=(0.86, 1.16, 1.32, 1.26, 1.05),
        nodes=[
            ArchNode(
                id="wav_in",
                role="input",
                title=T("24 kHz 因果输入", "24 kHz Causal In"),
                lines=[
                    T("(B, 1, 24000) fp32", "(B, 1, 24000) fp32"),
                    T("每步攒帧 80 ms", "80 ms frame hop"),
                ],
                badge="S = 1,920",
                col=0,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="seanet_enc",
                role="encode",
                title=T("因果 SEANet + 8L TF", "Causal SEANet + 8L TF"),
                lines=[
                    T("10L SEANet (4x5x6x8x2), RF=178ms", "10L SEANet (4x5x6x8x2), RF=178ms"),
                    T("8L 10s 滑窗因果 Transformer", "8L 10s causal window Transformer"),
                ],
                badge="(B,12.5,512) bf16",
                col=1,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="cb1_sem",
                role="backbone",
                title=T("CB1 独立语义 1-VQ", "CB1 Semantic 1-VQ"),
                lines=[
                    T("W_in_sem 256d, V=2048; 11b/帧", "W_in_sem 256d, V=2048; 11b/fr"),
                ],
                col=2,
                row=0,
            ),
            ArchNode(
                id="cb2_8_ac",
                role="decode",
                title=T("CB2..8 声学残差 RVQ", "CB2..8 Acoustic RVQ"),
                lines=[
                    T("W_in_ac->7级RVQ(不吃CB1); 77b/帧", "W_in_ac->7-lvl RVQ(no CB1); 77b/fr"),
                ],
                col=2,
                row=1,
            ),
            ArchNode(
                id="wavlm_tea",
                role="accent_green",
                title=T("WavLM-L6 冻结教师", "Frozen WavLM-L6"),
                lines=[
                    T("k=8,s=4对齐12.5Hz; 仅训练期上线剥离", "Pool k=8,s=4->12.5Hz; train-only"),
                ],
                dashed=True,
                col=3,
                row=0,
            ),
            ArchNode(
                id="sum_stream",
                role="backbone",
                title=T("并行求和 & 12.5 Hz 码流", "Parallel Sum & Stream"),
                lines=[
                    T("z_sem+z_ac (512d); 8层 1.1 kbps", "z_sem+z_ac (512d); 8cb 1.1 kbps"),
                ],
                badge=T("6/8/16层弹性截断", "6/8/16-cb Trunc"),
                col=3,
                row=1,
            ),
            ArchNode(
                id="causal_dec",
                role="output",
                title=T("因果波形解码器", "Causal WAV Dec"),
                lines=[
                    T("8L 因果 TF + 镜像 SEANet", "8L Causal TF + SEANet"),
                    T("环形缓存零咔哒直出", "Ring-cache click-free"),
                ],
                badge="24 kHz WAV",
                col=4,
                row=0,
                row_span=2,
            ),
            ArchNode(
                id="moss_cmp",
                role="encode",
                title=T(
                    "对照 A · MOSS-Audio-Tokenizer（Cat-Transformer 纯因果无卷积）",
                    "Contrast A · MOSS-Audio-Tokenizer (Conv-Free Cat-Transformer)",
                ),
                lines=[
                    T(
                        "1.6B 纯因果 Patch+Transformer（去 SEANet 卷积）；12.5 Hz / 16-cb / 2.00 kbps 达 PESQ-WB 3.41（22M Nano 达 2.89）",
                        "1.6B pure causal Patch+Transformer (no convs); 12.5 Hz / 16-cb / 2.00 kbps hits PESQ-WB 3.41 (22M Nano: 2.89)",
                    ),
                ],
                dashed=True,
                col=0,
                row=2,
                col_span=3,
            ),
            ArchNode(
                id="focal_cmp",
                role="decode",
                title=T(
                    "对照 B · FocalCodec（单二值码本 BSQ 50->12.5 Hz）",
                    "Contrast B · FocalCodec (Single Binary BSQ 50->12.5 Hz)",
                ),
                lines=[
                    T(
                        "单流球面二值 BSQ（V=8192/65536）：50Hz/0.80kbps 因果 80ms；@12.5Hz 压至 0.16 kbps（UTMOS 4.22 / dWER 7.94%）",
                        "Spherical binary BSQ (V=8192/65536): 50Hz/0.80kbps causal 80ms; @12.5Hz hits 0.16 kbps (UTMOS 4.22 / dWER 7.94%)",
                    ),
                ],
                dashed=True,
                col=3,
                row=2,
                col_span=2,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="split_rvq_grp",
                title=T("Mimi 并行 Split-RVQ 解耦核", "Mimi Parallel Split-RVQ Core"),
                node_ids=["cb1_sem", "cb2_8_ac"],
                role="backbone",
                pad_top=22.0,
                pad_bottom=7.0,
                pad_x=8.0,
            ),
            SubsystemGroup(
                id="peer_cmp_grp",
                title=T("底部紧凑对照：无卷积因果架构 vs. 极低率单二值码本", "Compact Contrasts: Conv-Free Causal Transformer vs. Single-Codebook Binary BSQ"),
                node_ids=["moss_cmp", "focal_cmp"],
                role="input",
                pad_top=22.0,
                pad_bottom=6.0,
                pad_x=8.0,
            ),
        ],
        edges=[
            ArchEdge(src="wav_in", dst="seanet_enc", kind="data", tensor_pill="24k PCM"),
            ArchEdge(src="seanet_enc", dst="cb1_sem", kind="data", tensor_pill="W_in_sem"),
            ArchEdge(src="seanet_enc", dst="cb2_8_ac", kind="data", tensor_pill="W_in_ac"),
            ArchEdge(
                src="wavlm_tea",
                dst="cb1_sem",
                kind="control",
                label=T("余弦蒸馏", "Cos Distill"),
                src_port="left",
                dst_port="right",
                src_port_frac=0.42,
                dst_port_frac=0.28,
            ),
            ArchEdge(
                src="cb2_8_ac",
                dst="cb1_sem",
                kind="interrupt",
                label=T("红线梯度隔离", "Grad Isolated"),
                src_port="top",
                dst_port="bottom",
                routing="straight",
            ),
            ArchEdge(
                src="cb1_sem",
                dst="sum_stream",
                kind="data",
                routing="h_mid",
                src_port="right",
                dst_port="left",
                src_port_frac=0.82,
                dst_port_frac=0.30,
                via_x_frac=0.30,
            ),
            ArchEdge(
                src="cb2_8_ac",
                dst="sum_stream",
                kind="data",
                tensor_pill="W_out_ac",
                src_port="right",
                dst_port="left",
            ),
            ArchEdge(
                src="sum_stream",
                dst="causal_dec",
                kind="data",
                tensor_pill="1.1 kbps",
            ),
        ],
        footer=T(
            "失效边界：Mimi 8 层（1.1 kbps）专攻全双工极低延迟但重建 PESQ 为 2.25（16 层 2.2 kbps 升至 2.88）；<1 kbps 路线在声调语言基频与微弱气声上易发闷或坍塌。",
            "Boundary: Mimi 8-cb (1.1 kbps) prioritizes low-latency duplex at PESQ 2.25 (16-cb / 2.2 kbps reaches 2.88); sub-1 kbps codecs risk tonal pitch collapse and dulled breathiness.",
        ),
        footer_role="backbone",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-05: Four Generations of ASR Architectures (Ch04 sec-4-1)
# Budget: W=1140.0, H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def build_arch_05_whisper_parakeet_qwen3asr(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchTopologyCompare(
        title=T(
            "四代 ASR 架构全貌对照：Whisper / Parakeet-TDT / Granite TurboCTC / Qwen3-ASR",
            "Four ASR Generations: Whisper, Parakeet-TDT, Granite TurboCTC, and Qwen3-ASR",
        ),
        subtitle=T(
            "白话导览：从 30 秒整块自回归听写，演进到跳帧换能器、单遍并行极速 CTC，以及 12.5 Hz LLM-ASR + 强制对齐与静音门控",
            "Plain guide: From 30 s block AED to duration-skipping TDT, single-pass parallel TurboCTC, and 12.5 Hz LLM-ASR with alignment and gating",
        ),
        mode="lanes",
        lane_gap=7.0,
        width=DEFAULT_ARCH_WIDTH,
        systems=[
            TopologySystem(
                name=T("Whisper (块 AED)", "Whisper (AED)"),
                subtitle=T("30s 块 + 多任务前缀", "30s Block + Prompt"),
                accent_role="input",
                highlight_badge="50 Hz · 8-Set 7.44%",
                highlight_role="input",
                nodes=[
                    CompareNode(
                        id="wh_in",
                        role="input",
                        title=T("30s 补零 Mel + Conv", "30s Pad Mel + Conv"),
                        lines=[
                            T(
                                "100Hz Mel 强补30s -> (B,1500,1280)",
                                "100Hz Mel pad 30s -> (B,1500,1280)",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="wh_dec",
                        role="backbone",
                        title=T("多任务 Prompt + AED", "Prompt + AED Decode"),
                        lines=[
                            T(
                                "<|lang|><|task|><|ts|> 全局注意解码",
                                "<|lang|><|task|><|ts|> global AR",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="wh_out",
                        role="decode",
                        title=T("三道防线文本输出", "3-Guard Text Output"),
                        lines=[
                            T(
                                "zlib>2.4+no_speech+退火；静音易复读",
                                "zlib>2.4+no_speech+temp; silence loops",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="wh_in",
                        dst="wh_dec",
                        kind="data",
                        tensor_pill=T("50Hz 全局KV", "50Hz Global KV"),
                    ),
                    CompareLink(
                        src="wh_dec",
                        dst="wh_out",
                        kind="interrupt",
                        label=T("复读回退", "Fallback"),
                    ),
                ],
                summary=T(
                    "多语零样本开箱即用；30s 补零拖慢短句。",
                    "Strong zero-shot base; 30s pad slows clips.",
                ),
            ),
            TopologySystem(
                name=T("Parakeet-TDT", "Parakeet-TDT"),
                subtitle=T("FastConf 8x + 跳帧", "FastConf 8x + Skip"),
                accent_role="encode",
                highlight_badge="12.5 Hz · 14,320x",
                highlight_role="encode",
                nodes=[
                    CompareNode(
                        id="pk_enc",
                        role="encode",
                        title=T("FastConformer 8x", "FastConformer 8x"),
                        lines=[
                            T(
                                "100Hz Mel->12.5Hz；(B,12.5T,1024)",
                                "100Hz Mel->12.5Hz; (B,12.5T,1024)",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="pk_tdt",
                        role="backbone",
                        title=T("TDT 双头联合网络", "TDT Dual Joiner"),
                        lines=[
                            T(
                                "P_tok*P_dur；d in {0..4} 跨稳态直跳",
                                "P_tok*P_dur; d in {0..4} skips frames",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="pk_out",
                        role="output",
                        title=T("流式文本 + 词时间戳", "Text + Word Stamps"),
                        lines=[
                            T(
                                "9-Set 6.95% (8-Set 6.32%)；空白禁d=0",
                                "9-Set 6.95% (8-Set 6.32%); blank d>=1",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="pk_enc",
                        dst="pk_tdt",
                        kind="data",
                        tensor_pill=T("(t,u) 2D格点", "(t,u) 2D Lattice"),
                    ),
                    CompareLink(
                        src="pk_tdt",
                        dst="pk_out",
                        kind="control",
                        label=T("跳帧 3.5x", "3.5x Skip"),
                    ),
                ],
                summary=T(
                    "流式吞吐与时间戳极强；指令弱于 LLM。",
                    "Fast streaming w/ stamps; weaker prompts.",
                ),
            ),
            TopologySystem(
                name=T("Granite TurboCTC", "Granite TurboCTC"),
                subtitle=T("单遍并行非自回归", "Single-Pass NAR"),
                accent_role="decode",
                highlight_badge="470M · 21,435x",
                highlight_role="decode",
                nodes=[
                    CompareNode(
                        id="gr_enc",
                        role="encode",
                        title=T("金字塔 Conformer", "Pyramid Conformer"),
                        lines=[
                            T(
                                "多级步幅压缩序列；整段并行零循环",
                                "Multi-stage stride; zero AR decode loop",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="gr_ctc",
                        role="backbone",
                        title=T("单遍并行 CTC 头", "Single-Pass CTC"),
                        lines=[
                            T(
                                "帧级独立输出+blank；严格单调 U<=T",
                                "Frame-sync vocab+blank; monotonic U<=T",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="gr_out",
                        role="output",
                        title=T("极速批转写 / 对齐头", "Fast Batch / Align"),
                        lines=[
                            T(
                                "9-Set EN 7.41% (21,435x)；幻觉 < 3%",
                                "9-Set EN 7.41% (21,435x); hal < 3%",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="gr_enc",
                        dst="gr_ctc",
                        kind="data",
                        tensor_pill=T("并行帧分布", "Parallel Logits"),
                    ),
                    CompareLink(
                        src="gr_ctc",
                        dst="gr_out",
                        kind="data",
                        tensor_pill=T("折叠去重", "Collapse/Dedup"),
                    ),
                ],
                summary=T(
                    "批量吞吐天花板、零复读；语境纠错偏弱。",
                    "Batch throughput ceiling; weaker context.",
                ),
            ),
            TopologySystem(
                name=T("Qwen3-ASR (1.7B)", "Qwen3-ASR (1.7B)"),
                subtitle=T("AuT+LLM+对齐+门控", "AuT+LLM+Align+Gate"),
                accent_role="output",
                highlight_badge="12.5 Hz · 9-Set 6.15%",
                highlight_role="output",
                nodes=[
                    CompareNode(
                        id="q3_aut",
                        role="encode",
                        title=T("AuT 12.5Hz + 投影", "AuT 12.5Hz + Proj"),
                        lines=[
                            T(
                                "动态窗 Mel->(B,12.5T,D)；拼热词 p_ctx",
                                "Dyn Mel->(B,12.5T,D); concat p_ctx",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="q3_llm",
                        role="backbone",
                        title=T("LLM + 强制对齐头", "LLM + ForcedAlign"),
                        lines=[
                            T(
                                "30语+22方言纠错；旁路 0.6B 精定边界",
                                "30 langs+22 dialects; 0.6B NAR aligner",
                            ),
                        ],
                    ),
                    CompareNode(
                        id="q3_out",
                        role="output",
                        title=T("LCP 稳态 + 静音门控", "LCP + Silence Gate"),
                        lines=[
                            T(
                                "VAD 门控掐幻觉 + LCP 稳态 + 语义 ITN",
                                "VAD anti-hallucination + LCP + ITN",
                            ),
                        ],
                    ),
                ],
                links=[
                    CompareLink(
                        src="q3_aut",
                        dst="q3_llm",
                        kind="data",
                        tensor_pill=T("12.5Hz 前缀", "12.5Hz Prefix"),
                    ),
                    CompareLink(
                        src="q3_llm",
                        dst="q3_out",
                        kind="control",
                        label=T("LCP+静音门控", "LCP+VAD Gate"),
                    ),
                ],
                summary=T(
                    "多语/方言精度最强 (836x)；长静音必配 VAD。",
                    "Best multilingual accuracy; needs VAD gate.",
                ),
            ),
        ],
        footer=T(
            "失效边界：无 VAD 门控的 AED / LLM-ASR 遇 >10 s 静音幻觉率可飙至 50%-80%（须配 VAD 门控或混合 CTC 单调打分）；严禁混排 A100 8-Set 与 H200 9-Set 口径。",
            "Boundary: Ungated AED / LLM-ASR hits 50%-80% hallucination on >10 s silence (requires VAD gating or hybrid CTC scoring); never mix A100 8-Set and H200 9-Set splits.",
        ),
        footer_role="output",
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-06: Speaker Intelligence 3-in-1 Loop (Ch04 sec-4-4)
# Budget: W=1140.0, H_zh <= 580, H_en <= 670
# ---------------------------------------------------------------------------

def build_arch_06_speaker_redimnet_sortformer_tse(lang: str = "zh") -> tuple[str, SvgCanvas]:
    diagram = ArchBlockDiagram(
        title=T(
            "说话人智能三合一闭环：声纹提取 -> 实时分离日志 -> 目标提取（PSE / AV-TSE）",
            "Speaker Intelligence 3-in-1 Loop: Verification -> Diarization -> Target Extraction",
        ),
        subtitle=T(
            "白话导览：先用超球面声纹或唇动认清“谁是谁”，再按到达序记录“谁在何时说”，最后只抽目标人声并靠静默门控防伪造",
            "Plain guide: Identify speakers via hypersphere embeddings or lips, track turns in arrival order, and extract target speech with silence gating",
        ),
        width=DEFAULT_ARCH_WIDTH,
        row_gap=34.0,
        col_weights=(0.95, 1.18, 1.24, 1.18),
        nodes=[
            ArchNode(
                id="mix_in",
                role="input",
                title=T("鸡尾酒会混音流", "Cocktail-Party Mixture"),
                lines=[
                    T("16 kHz 多人重叠 + 噪混", "16 kHz overlap + noise"),
                    T("(B, T_s) fp32 -> STFT/Mel", "(B, T_s) fp32 -> STFT/Mel"),
                ],
                badge="16 kHz PCM",
                col=0,
                row=0,
            ),
            ArchNode(
                id="cond_in",
                role="input",
                title=T("目标引导条件源", "Target Conditioning"),
                lines=[
                    T("PSE: 3-5 s 干净注册音", "PSE: 3-5 s clean enroll"),
                    T("AV-TSE: 25 fps 唇部画面", "AV-TSE: 25 fps lip video"),
                ],
                badge=T("声纹 / 零声纹", "Enroll / Zero-Enroll"),
                col=0,
                row=1,
            ),
            ArchNode(
                id="sv_enc",
                role="encode",
                title=T("ReDimNet2 / ECAPA-TDNN", "ReDimNet2 / ECAPA-TDNN"),
                lines=[
                    T("2D-1D 频时重塑 / 统计池化", "2D-1D reshape / stat pool"),
                    T("AAM-Softmax (+m=0.2 rad)", "AAM-Softmax (+m=0.2 rad)"),
                    T("超球面压紧同类夹角", "Tight hypersphere margin"),
                ],
                badge="Vox1-O 0.287% EER",
                col=1,
                row=0,
            ),
            ArchNode(
                id="asd_lip",
                role="encode",
                title=T("唇动主动说话人检测 ASD", "Lip Active Speaker (ASD)"),
                lines=[
                    T("零注册判定嘴唇-声波同步", "Zero-enroll lip-audio sync"),
                    T("高置信帧滚动更新 e_online", "Rolling update e_online"),
                ],
                badge=T("25 fps 视觉锁定", "25 fps Visual Lock"),
                col=1,
                row=1,
            ),
            ArchNode(
                id="diar_core",
                role="backbone",
                title=T("DiariZen / Streaming Sortformer", "DiariZen / Sortformer"),
                lines=[
                    T("到达序排列不变损失 (免 S!)", "Arrival-order loss (no S!)"),
                    T("局部幂集刻画双人抢话重叠", "Local powerset for overlap"),
                    T("评测锚定 DER 与 tcpWER", "Audited by DER & tcpWER"),
                ],
                badge=T("实时多说话人日志", "Streaming Diarization"),
                col=2,
                row=0,
            ),
            ArchNode(
                id="tse_core",
                role="backbone",
                title=T("PSE / AV-TSE 目标掩蔽核", "PSE / AV-TSE Mask Core"),
                lines=[
                    T("FiLM / 帧级 XATTN / 块因果 KV", "FiLM / XATTN / Block-KV"),
                    T("条件掩蔽混合复数语谱", "Conditioned complex mask"),
                    T("训练混入目标静默负样本", "Trained w/ silent negatives"),
                ],
                badge=T("单一目标语音流", "Single Target Stream"),
                col=2,
                row=1,
            ),
            ArchNode(
                id="fsm_gate",
                role="accent_red",
                title=T("四态遮挡保持 + 双级门控", "4-State Hold + Silence Gate"),
                lines=[
                    T("4态: 未锁/视锁/遮挡/释放", "FSM: Idle/Lock/Hold/Free"),
                    T("低头用 e_online; 闭嘴 -40 dB", "Hold e_online; -40 dB mute"),
                ],
                badge=T("拒识防过提取幻觉", "Anti-Fabrication Gate"),
                col=3,
                row=0,
            ),
            ArchNode(
                id="clean_out",
                role="output",
                title=T("纯净目标声 -> 下游 ASR", "Clean Target -> ASR"),
                lines=[
                    T("(B, T_s) 16 kHz 单目标输出", "(B, T_s) 16 kHz target WAV"),
                    T("旁人闭嘴零误唤醒 / 零转写", "Zero bystander ASR trigger"),
                ],
                badge=T("直通 ASR / Agent", "To ASR / Agent"),
                col=3,
                row=1,
            ),
        ],
        groups=[
            SubsystemGroup(
                id="s1_verify",
                title=T("阶段 1 · 声纹与视觉定位", "Stage 1 · Identity & Lip Lock"),
                node_ids=["sv_enc", "asd_lip"],
                role="encode",
                pad_top=24.0,
                pad_bottom=8.0,
                pad_x=8.0,
            ),
            SubsystemGroup(
                id="s2_diar_tse",
                title=T("阶段 2 · 日志分离与目标提取", "Stage 2 · Diarize & Target Extract"),
                node_ids=["diar_core", "tse_core"],
                role="backbone",
                pad_top=24.0,
                pad_bottom=8.0,
                pad_x=8.0,
            ),
            SubsystemGroup(
                id="s3_gate_out",
                title=T("阶段 3 · 门控防幻觉输出", "Stage 3 · Gated Output"),
                node_ids=["fsm_gate", "clean_out"],
                role="output",
                pad_top=24.0,
                pad_bottom=8.0,
                pad_x=8.0,
            ),
        ],
        edges=[
            ArchEdge(src="mix_in", dst="sv_enc", kind="data", tensor_pill=T("混音帧", "Mix Frames")),
            ArchEdge(
                src="cond_in",
                dst="sv_enc",
                kind="data",
                routing="h_mid",
                src_port="right",
                dst_port="left",
            ),
            ArchEdge(src="cond_in", dst="asd_lip", kind="data", tensor_pill=T("25fps唇", "25fps Lip")),
            ArchEdge(
                src="sv_enc",
                dst="diar_core",
                kind="data",
                tensor_pill="e_tgt(192d)",
            ),
            ArchEdge(
                src="sv_enc",
                dst="tse_core",
                kind="control",
                label=T("FiLM/KV注入", "FiLM/KV Cond"),
                routing="h_mid",
                src_port="right",
                dst_port="left",
            ),
            ArchEdge(
                src="asd_lip",
                dst="tse_core",
                kind="control",
                label=T("唇动/e_online", "Lip/e_online"),
            ),
            ArchEdge(
                src="diar_core",
                dst="fsm_gate",
                kind="control",
                label=T("活跃/重叠态", "Active/Ovl"),
            ),
            ArchEdge(
                src="tse_core",
                dst="clean_out",
                kind="data",
                tensor_pill=T("目标复数谱", "Target Spec"),
            ),
            ArchEdge(
                src="fsm_gate",
                dst="clean_out",
                kind="interrupt",
                label=T("闭嘴压零门控", "Silence Gate"),
                src_port="bottom",
                dst_port="top",
                routing="straight",
            ),
        ],
        footer=T(
            "失效边界：单人聚类日志存在不可消除的重叠 DER 地板；纯音频 PSE 遇同性相似音色易串台；若缺“目标静默负样本 + 双级闭嘴门控”，TSE 会在目标闭嘴时把旁人声捏成目标音色引发 ASR 幻觉。",
            "Boundary: Single-speaker clustering hits an irreducible overlap DER floor; audio-only PSE confuses similar voices; without silent negatives plus dual-stage gating, TSE fabricates bystander speech into ASR hallucinations.",
        ),
        footer_role="accent_red",
        legend_roles=("input", "encode", "backbone", "output"),
        legend_lines=("data", "control", "interrupt"),
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# Exported Native Bilingual Registry
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_arch_ch02_ssl_wavlm_beats_mert.svg", build_arch_01_ssl_wavlm_beats_mert),
    ("svg_arch_ch02_aut_salmonn_adapters.svg", build_arch_02_aut_salmonn_adapters),
    ("svg_arch_ch03_codec_lineage_encodec_dac_s3.svg", build_arch_03_codec_lineage_encodec_dac_s3),
    ("svg_arch_ch03_mimi_moss_focalcodec.svg", build_arch_04_mimi_moss_focalcodec),
    ("svg_arch_ch04_whisper_parakeet_qwen3asr.svg", build_arch_05_whisper_parakeet_qwen3asr),
    ("svg_arch_ch04_speaker_redimnet_sortformer_tse.svg", build_arch_06_speaker_redimnet_sortformer_tse),
]
