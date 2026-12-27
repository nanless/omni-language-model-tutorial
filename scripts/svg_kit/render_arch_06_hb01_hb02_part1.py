#!/usr/bin/env python3
"""Native bilingual architecture SVG renderers for Vol.2 Research Handbooks HB-01 & HB-02 (Part 1).

Renders six publication-grade source-level & topology comparison SVGs (W = 1140.0 px):
  1. svg_arch_hb01_codec_tensor_axis_contract.svg      (ARCH-31, HB-01 sec-2, codecs)
  2. svg_arch_hb01_vocoders_bigvgan_vocos_code2wav.svg (ARCH-32, HB-01 sec-3, codecs)
  3. svg_arch_hb02_thinker_talker_asr_source_flow.svg  (ARCH-33, HB-02 sec-2, omni_backbone)
  4. svg_arch_hb02_s2st_seamless_hibiki.svg            (ARCH-34, HB-02 sec-3, asr_speaker)
  5. svg_arch_hb02_dialogue_tts_csm_dia_indextts.svg   (ARCH-35, HB-02 sec-4, tts)
  6. svg_arch_hb02_edge_omni_gemma3n_phi4_voxtral.svg  (ARCH-36, HB-02 sec-5, omni_backbone)

Exports ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]`` for build_all.py.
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
    DimensionRow,
    SubsystemGroup,
    T,
    TopologySystem,
)
from .layouts import SvgCanvas


# ---------------------------------------------------------------------------
# ARCH-31: Codec Source Tensor-Axis Contracts & N9 Transposition Guard
# Target bounds: H_zh <= 600, H_en <= 700
# ---------------------------------------------------------------------------

def render_arch31_codec_tensor_axis_contract(lang: str = "zh") -> tuple[str, SvgCanvas]:
    nodes = [
        # Col 0: Upstream codec outputs
        ArchNode(
            id="mimi_enc",
            role="encode",
            title=T("moshi (Mimi) 编码器", "moshi (Mimi) Encoder"),
            lines=(
                T("24k 因果 Split-RVQ (12.5 Hz)", "24k causal Split-RVQ (12.5 Hz)"),
                T("码本优先: [B, Q=8, T=25]", "Codebook-first: [B, Q=8, T=25]"),
            ),
            badge=T("BQT | V=2048", "BQT | V=2048"),
            col=0,
            row=0,
        ),
        ArchNode(
            id="neucodec_enc",
            role="encode",
            title=T("NeuCodec 编码器", "NeuCodec Encoder"),
            lines=(
                T("50 Hz 单码本 8D FSQ [4]*8", "50 Hz single-CB 8D FSQ [4]*8"),
                T("保留单码本轴: [B, 1, T=50]", "Unit codebook axis: [B, 1, T=50]"),
            ),
            badge=T("B1T | V=65536", "B1T | V=65536"),
            col=0,
            row=1,
        ),
        ArchNode(
            id="s3_enc",
            role="encode",
            title=T("S3Tokenizer (CosyVoice)", "S3Tokenizer (CosyVoice)"),
            lines=(
                T("25 Hz 有监督 8D FSQ [3]*8", "25 Hz supervised 8D FSQ [3]*8"),
                T("无码本维: [B, T=25] + lens", "No Q dim: [B, T=25] + lens"),
            ),
            badge=T("BT + lens | V=6561", "BT + lens | V=6561"),
            col=0,
            row=2,
        ),
        # Col 1: Central N9 defensive guard spanning all 3 rows
        ArchNode(
            id="n9_guard",
            role="backbone",
            title=T("N9 防御性轴序护栏", "N9 Defensive Axis Guard"),
            lines=(
                T("1. 显式传 src_layout，禁猜方形", "1. Require src_layout (no infer)"),
                T("2. assert codes.ndim == 3", "2. assert codes.ndim == 3"),
                T("3. assert codes.shape[1] == Q", "3. assert codes.shape[1] == Q"),
                T("4. assert codes.max() < V", "4. assert codes.max() < V"),
                T("5. 统一规整为 canonical (B,Q,T)", "5. Normalize to canonical (B,Q,T)"),
                T("   - MOSS: permute(1, 0, 2)", "   - MOSS: permute(1, 0, 2)"),
                T("   - LM 路径: transpose(1, 2)", "   - LM path: transpose(1, 2)"),
                T("6. 按 lens 掩码裁剪右补齐尾帧", "6. Mask/trim padded tails by lens"),
                T("7. 拦截 T==Q 方形歧义 (1,8,8)", "7. Block square (1,8,8) T==Q"),
            ),
            badge=T("to_canonical_bqt()", "to_canonical_bqt()"),
            col=1,
            row=0,
            row_span=3,
            mono_lines=False,
        ),
        # Col 2: Downstream expected contracts
        ArchNode(
            id="moshi_lm",
            role="decode",
            title=T("Moshi LM / Delay Grid", "Moshi LM / Delay Grid"),
            lines=(
                T("时间主轴: [B, T=25, Q=8]", "Time-major: [B, T=25, Q=8]"),
                T("Qwen-TTS-12Hz: (B,T,16)", "Qwen-TTS-12Hz: (B,T,16)"),
            ),
            badge=T("BTQ 契约", "BTQ Contract"),
            col=2,
            row=0,
        ),
        ArchNode(
            id="codec_dec",
            role="decode",
            title=T("Mimi / NeuCodec 解码器", "Mimi / NeuCodec Decoder"),
            lines=(
                T("码本主轴: [B,Q,T] -> 24k", "Codebook-major: [B,Q,T]"),
                T("MOSS-CAT 需转 (Q,B,T)", "MOSS-CAT uses (Q,B,T)"),
            ),
            badge=T("BQT / QBT", "BQT / QBT"),
            col=2,
            row=1,
        ),
        ArchNode(
            id="flow_tts",
            role="output",
            title=T("CosyVoice Flow-TTS", "CosyVoice Flow-TTS"),
            lines=(
                T("单流 [B, T] + 有效 lens", "Single stream [B,T] + lens"),
                T("按 lens 遮补齐入 OT-CFM", "Mask padding for OT-CFM"),
            ),
            badge=T("BT + mask", "BT + mask"),
            col=2,
            row=2,
        ),
        # Col 3: Three silent-garbage pitfalls if guard is bypassed
        ArchNode(
            id="pitfall_1",
            role="accent_red",
            title=T("暗坑 1: BQT/BTQ 混用", "Pitfall 1: BQT/BTQ Mix"),
            lines=(
                T("(1,8,25) 误读 25 码本 8 帧", "(1,8,25) read as 25 CB x 8"),
                T("缩至 0.64 s，输出静默乱码", "0.64 s loud gibberish"),
            ),
            badge=T("零报错高危", "Silent Failure"),
            col=3,
            row=0,
            dashed=True,
        ),
        ArchNode(
            id="pitfall_2",
            role="accent_red",
            title=T("暗坑 2: 方形歧义 T==Q", "Pitfall 2: Square T==Q"),
            lines=(
                T("0.64 s (8 帧) Q=8 -> (1,8,8)", "0.64 s (8 fr) Q=8 -> (1,8,8)"),
                T("按 shape 自动推断必漏拦", "Shape auto-infer fails"),
            ),
            badge=T("禁自动推断", "No Auto-Infer"),
            col=3,
            row=1,
            dashed=True,
        ),
        ArchNode(
            id="pitfall_3",
            role="accent_red",
            title=T("暗坑 3: 去维与补齐泄漏", "Pitfall 3: Squeeze / Pad"),
            lines=(
                T("squeeze() 丢 B=1 致错位", "squeeze() drops B=1 axis"),
                T("漏裁 lens 补齐致尾段杂音", "Uncropped pad leaks noise"),
            ),
            badge=T("须显式校验", "Must Assert"),
            col=3,
            row=2,
            dashed=True,
        ),
    ]

    groups = [
        SubsystemGroup(
            id="grp_upstream",
            title=T("上游编解码器输出轴序", "Upstream Encoder Layouts"),
            node_ids=("mimi_enc", "neucodec_enc", "s3_enc"),
            role="encode",
        ),
        SubsystemGroup(
            id="grp_downstream",
            title=T("下游模块期望输入", "Downstream Contracts"),
            node_ids=("moshi_lm", "codec_dec", "flow_tts"),
            role="decode",
        ),
        SubsystemGroup(
            id="grp_pitfalls",
            title=T("绕过护栏引发的三大暗坑", "3 Silent-Garbage Pitfalls"),
            node_ids=("pitfall_1", "pitfall_2", "pitfall_3"),
            role="accent_red",
            dashed=True,
        ),
    ]

    edges = [
        ArchEdge("mimi_enc", "n9_guard", kind="data", tensor_pill=T("(B,8,25)", "(B,8,25)")),
        ArchEdge("neucodec_enc", "n9_guard", kind="data", tensor_pill=T("(B,1,50)", "(B,1,50)")),
        ArchEdge("s3_enc", "n9_guard", kind="data", tensor_pill=T("(B,25)", "(B,25)")),
        ArchEdge("n9_guard", "moshi_lm", kind="data", tensor_pill=T("-> BTQ", "-> BTQ")),
        ArchEdge("n9_guard", "codec_dec", kind="data", tensor_pill=T("-> BQT", "-> BQT")),
        ArchEdge("n9_guard", "flow_tts", kind="control", tensor_pill=T("BT+mask", "BT+mask")),
        ArchEdge("moshi_lm", "pitfall_1", kind="interrupt", label=T("漏转置", "No .T")),
        ArchEdge("codec_dec", "pitfall_2", kind="interrupt", label=T("T=Q=8", "T=Q=8")),
        ArchEdge("flow_tts", "pitfall_3", kind="interrupt", label=T("漏 lens", "No lens")),
    ]

    diagram = ArchBlockDiagram(
        title=T(
            "编解码源码张量轴序契约与 N9 静默转置拦截",
            "Codec Source Tensor-Axis Contracts & N9 Silent-Transposition Guard",
        ),
        subtitle=T(
            "HB-01 §2.3 跨仓实测对照：统一收口为 canonical (B, Q, T) 并用显式 src_layout + assert 阻断静默乱码",
            "HB-01 Sec 2.3 cross-repo contract: normalize to canonical (B, Q, T) with explicit src_layout and shape assertions",
        ),
        nodes=nodes,
        edges=edges,
        groups=groups,
        col_weights=(1.02, 1.16, 1.0, 1.0),
        col_gap=None,
        row_gap=14.0,
        legend_roles=("encode", "backbone", "decode", "output"),
        legend_lines=("data", "control", "interrupt"),
        footer=T(
            "红线法则（N9）：严禁凭张量形状自动猜测 BQT/BTQ；遇到 0.64 s (T=8, Q=8) 等方形张量必须由调用方显式传 src_layout 并执行 assert codes.shape。",
            "N9 red-line rule: never infer BQT vs BTQ from tensor shape alone; require explicit src_layout and assert codes.shape to catch square (1, 8, 8) ambiguities.",
        ),
        footer_role="accent_red",
    )
    return diagram.render(lang)


# ---------------------------------------------------------------------------
# ARCH-32: Four Neural Vocoders Source Architecture Comparison
# Target bounds: H_zh <= 580, H_en <= 680
# ---------------------------------------------------------------------------

def render_arch32_vocoders_comparison(lang: str = "zh") -> tuple[str, SvgCanvas]:
    systems = [
        TopologySystem(
            name=T("BigVGAN v2", "BigVGAN v2"),
            subtitle=T("时域全卷积上采样", "Time-domain upsampling"),
            highlight_badge=T("抗混叠 SnakeBeta", "Anti-alias SnakeBeta"),
            highlight_role="encode",
            accent_role="encode",
            nodes=(
                CompareNode(
                    id="bv_in",
                    role="input",
                    title=T("梅尔频谱输入", "Mel Spectrogram"),
                    lines=(T("80/100 维对数梅尔", "80/100-bin log-Mel"),),
                    width_weight=0.9,
                ),
                CompareNode(
                    id="bv_up",
                    role="encode",
                    title=T("多级转置卷积", "ConvTranspose1d Stack"),
                    lines=(T("256x~512x 逐级时域拉长", "256x-512x time upsample"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="bv_amp",
                    role="backbone",
                    title=T("AMP 抗混叠模块", "AMP Anti-Alias Block"),
                    lines=(T("SnakeBeta 周期激活+低通", "SnakeBeta + Kaiser filter"),),
                    width_weight=1.15,
                ),
                CompareNode(
                    id="bv_out",
                    role="output",
                    title=T("24/44.1 kHz 波形", "24/44.1 kHz Waveform"),
                    lines=(T("高保真通用音乐与人声", "Hi-fi speech & music"),),
                    width_weight=0.95,
                ),
            ),
            summary=T(
                "周期激活压制高频混叠；转置卷积需防棋盘伪影",
                "Periodic act curbs aliasing; convs risk checkerboard",
            ),
        ),
        TopologySystem(
            name=T("Vocos", "Vocos"),
            subtitle=T("频域直出 + iSTFT", "Spectral + Direct iSTFT"),
            highlight_badge=T("零棋盘 · 极速推理", "0 Checkerboard | Fast"),
            highlight_role="backbone",
            accent_role="backbone",
            nodes=(
                CompareNode(
                    id="vc_in",
                    role="input",
                    title=T("Mel / EnCodec 潜态", "Mel / Codec Latents"),
                    lines=(T("定帧率输入，无时域拉长", "Frame-rate input, no upsamp"),),
                    width_weight=0.95,
                ),
                CompareNode(
                    id="vc_bk",
                    role="backbone",
                    title=T("ConvNeXt 等分辨率主干", "ConvNeXt Isotropic Core"),
                    lines=(T("全程保持低帧率序列长度", "Fixed low frame-rate pass"),),
                    width_weight=1.15,
                ),
                CompareNode(
                    id="vc_hd",
                    role="decode",
                    title=T("幅度与相位预测头", "Mag & Phase Head"),
                    lines=(T("直出 exp(m) 与 (cos, sin)", "Direct exp(m) & (cos, sin)"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="vc_out",
                    role="output",
                    title=T("iSTFT -> 24 kHz", "iSTFT -> 24 kHz"),
                    lines=(T("彻底消灭转置卷积伪影", "Zero checkerboard artifacts"),),
                    width_weight=0.95,
                ),
            ),
            summary=T(
                "帧率域推理，提速约十倍且零棋盘噪声",
                "Frame-rate pass; ~10x faster, zero checkerboard",
            ),
        ),
        TopologySystem(
            name=T("HiFTNet", "HiFTNet"),
            subtitle=T("CosyVoice 3 源滤波", "CosyVoice 3 Source-Filter"),
            highlight_badge=T("F0 谐波 + iSTFT", "F0 Harmonic + iSTFT"),
            highlight_role="decode",
            accent_role="decode",
            nodes=(
                CompareNode(
                    id="hf_in",
                    role="input",
                    title=T("OT-CFM 梅尔特征", "OT-CFM Mel Features"),
                    lines=(T("流匹配生成条件声学谱", "Flow-matched Mel cond."),),
                    width_weight=0.95,
                ),
                CompareNode(
                    id="hf_src",
                    role="encode",
                    title=T("NSF 谐波+噪声源", "NSF Harmonic + Noise"),
                    lines=(T("显式预测 F0 正弦基音激励", "Explicit F0 sine excitation"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="hf_flt",
                    role="decode",
                    title=T("源滤波复谱主干", "Source-Filter Net"),
                    lines=(T("融合激励与声道谱输出复频", "Fuses source & vocal tract"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="hf_out",
                    role="output",
                    title=T("iSTFT -> 24 kHz", "iSTFT -> 24 kHz"),
                    lines=(T("基频清晰、长句韵律稳", "Crisp pitch & stable prosody"),),
                    width_weight=0.95,
                ),
            ),
            summary=T(
                "源滤波先验稳控基频，改善声调与韵律",
                "Source-filter prior stabilizes pitch & tonal prosody",
            ),
        ),
        TopologySystem(
            name=T("Qwen3-TTS Code2Wav", "Qwen3-TTS Code2Wav"),
            subtitle=T("12.5 Hz 多码本因果直出", "12.5 Hz Causal Direct"),
            highlight_badge=T("97 ms 首包 · 严因果", "97 ms TTFA | Causal"),
            highlight_role="output",
            accent_role="output",
            nodes=(
                CompareNode(
                    id="c2_in",
                    role="input",
                    title=T("12.5 Hz 16 码本", "12.5 Hz 16-CB Stream"),
                    lines=(T("Talker + 5L MTP 实时吐出", "From Talker + 5L MTP"),),
                    width_weight=0.95,
                ),
                CompareNode(
                    id="c2_st",
                    role="backbone",
                    title=T("因果轻量卷积+缓存", "Causal Conv + Ring Cache"),
                    lines=(T("跨帧继承卷积状态零咔哒", "Stateful ring-buffer conv"),),
                    width_weight=1.15,
                ),
                CompareNode(
                    id="c2_up",
                    role="decode",
                    title=T("单步 1920x 因果解码", "1-Step 1920x Causal Dec"),
                    lines=(T("跳过 Mel 扩散与 OLA 窗口", "No Mel DiT or OLA window"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="c2_out",
                    role="output",
                    title=T("24 kHz 流式直出", "24 kHz Live Stream"),
                    lines=(T("单码帧 80 ms 即出首包", "1 frame (80 ms) first packet"),),
                    width_weight=0.9,
                ),
            ),
            summary=T(
                "跳过 Mel 扩散，因果缓存直出达极低首包",
                "Skips Mel diffusion; causal cache hits ultra-low TTFA",
            ),
        ),
    ]

    cmp = ArchTopologyCompare(
        title=T(
            "四大神经声码器源码架构对照：上采样伪影、频域 iSTFT 与因果直出",
            "Four Neural Vocoder Source Architectures: Aliasing, iSTFT & Causal Direct",
        ),
        subtitle=T(
            "HB-01 §3 与第 3.5 节对照：从时域转置卷积（BigVGAN v2）到频域 iSTFT（Vocos / HiFTNet）与 12.5 Hz 因果直解（Code2Wav）",
            "HB-01 Sec 3 & Ch 3.5: comparing time-domain ConvTranspose, frequency-domain iSTFT, source-filter, and 1-step causal Code2Wav",
        ),
        systems=systems,
        mode="lanes",
        lane_gap=8.0,
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data",),
        footer=T(
            "选型结论：离线高保真与通用音频选 BigVGAN v2；低算力零棋盘伪影选 Vocos；流匹配人声配 HiFTNet；实时全双工首包极限压至 97 ms 选因果 Code2Wav。",
            "Selection: BigVGAN v2 for offline hi-fi audio; Vocos for fast zero-checkerboard synthesis; HiFTNet for flow-matching TTS; causal Code2Wav for 97 ms live TTFA.",
        ),
        footer_role="encode",
    )
    return cmp.render(lang)


# ---------------------------------------------------------------------------
# ARCH-33: HB-02 Source-Level Function Flow Across Four Flagship Repos
# Target bounds: H_zh <= 640, H_en <= 750
# ---------------------------------------------------------------------------

def render_arch33_hb02_source_flow(lang: str = "zh") -> tuple[str, SvgCanvas]:
    systems = [
        TopologySystem(
            name=T("qwen3-asr", "qwen3-asr"),
            subtitle=T("server_mlx.py 流式识别", "server_mlx.py streaming"),
            highlight_badge=T("LCP 去闪烁 + 对齐", "LCP + ForcedAlign"),
            highlight_role="encode",
            accent_role="encode",
            nodes=(
                CompareNode(
                    id="qa_vad",
                    role="input",
                    title=T("VAD 静音门控", "VAD Silence Gate"),
                    lines=(T("vad.is_speech(chunk_pcm)", "vad.is_speech(chunk_pcm)"),),
                    width_weight=1.0,
                ),
                CompareNode(
                    id="qa_aut",
                    role="encode",
                    title=T("AuT 音频编码器", "AuT Audio Encoder"),
                    lines=(T("流式分块提取 12.5 Hz 特征", "Streaming 12.5 Hz features"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="qa_lcp",
                    role="backbone",
                    title=T("LCP 前缀稳定器", "LCP Prefix Stabilizer"),
                    lines=(T("vote_window=4 投票锁定", "4-step vote + CJK sanitize"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="qa_out",
                    role="output",
                    title=T("ForcedAligner 输出", "ForcedAligner Output"),
                    lines=(T("已提交字幕 + 词级时间戳", "Committed text + word times"),),
                    width_weight=1.05,
                ),
            ),
            links=(
                CompareLink("qa_vad", "qa_aut", kind="control", label=T("跳静音", "Skip sil")),
                CompareLink("qa_aut", "qa_lcp", kind="data"),
                CompareLink("qa_lcp", "qa_out", kind="data"),
            ),
            summary=T(
                "Encoder-LLM 缺 blank 锚点；须前置 VAD 防静音幻觉并用 LCP 抑闪烁",
                "No CTC blank anchor; front VAD stops silence hallucination, LCP cuts flicker",
            ),
        ),
        TopologySystem(
            name=T("funasr", "funasr"),
            subtitle=T("SenseVoice / Paraformer", "SenseVoice / Paraformer"),
            highlight_badge=T("CIF + adaptor.py", "CIF + adaptor.py"),
            highlight_role="backbone",
            accent_role="backbone",
            nodes=(
                CompareNode(
                    id="fa_in",
                    role="input",
                    title=T("16 kHz Fbank 序列", "16 kHz Fbank Frames"),
                    lines=(T("50 Hz 声学帧流", "50 Hz acoustic frames"),),
                    width_weight=0.92,
                ),
                CompareNode(
                    id="fa_enc",
                    role="encode",
                    title=T("SAN-M / SenseVoice", "SAN-M / SenseVoice"),
                    lines=(T("输出 (B, 500, 1024)", "Outputs (B, 500, 1024)"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="fa_cif",
                    role="backbone",
                    title=T("CIF / 3 类投影器", "CIF / 3 Projectors"),
                    lines=(T("Linear k=5 / Trans / Q-Former", "Linear k=5 / Trans / Q-Former"),),
                    width_weight=1.22,
                ),
                CompareNode(
                    id="fa_out",
                    role="output",
                    title=T("非自回归文本+标签", "NAR Text + Tags"),
                    lines=(T("10 Hz 或 ~3 Hz 文本+情感", "10 / ~3 Hz text + emotion"),),
                    width_weight=1.0,
                ),
            ),
            summary=T(
                "Paraformer 用 CIF 积分触发字边界；adaptor.py 三投影器权衡对齐与压缩",
                "CIF aligns tokens in 1 pass; adaptor.py trades alignment sharpness vs compression",
            ),
        ),
        TopologySystem(
            name=T("Qwen3-Omni", "Qwen3-Omni"),
            subtitle=T("Thinker -> Talker 闭环", "Thinker -> Talker Loop"),
            highlight_badge=T("3 处同步音频开关", "3x Audio-in-Video"),
            highlight_role="decode",
            accent_role="decode",
            nodes=(
                CompareNode(
                    id="qo_in",
                    role="input",
                    title=T("process_mm_info + AuT", "process_mm_info + AuT"),
                    lines=(T("展开 <|AUDIO|> + 3D TMRoPE", "Expand <|AUDIO|> + TMRoPE"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="qo_thk",
                    role="backbone",
                    title=T("Thinker.forward()", "Thinker.forward()"),
                    lines=(T("30B-A3B 产文本 + 底层隐态", "30B-A3B text + hidden state"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="qo_tlk",
                    role="decode",
                    title=T("Talker + 5L MTP", "Talker + 5L MTP"),
                    lines=(T("CB0 主干 + MTP 补 CB1..15", "CB0 trunk + MTP CB1..15"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="qo_out",
                    role="output",
                    title=T("Code2Wav -> 24 kHz", "Code2Wav -> 24 kHz"),
                    lines=(T("text_ids 切片 + 波形判空", "Slice text_ids + null check"),),
                    width_weight=0.95,
                ),
            ),
            links=(
                CompareLink("qo_in", "qo_thk", kind="data"),
                CompareLink("qo_thk", "qo_tlk", kind="data"),
                CompareLink("qo_tlk", "qo_out", kind="data"),
            ),
            summary=T(
                "三处须同步传 use_audio_in_video；纯文本调用 disable_talker() 省 ~10 GiB",
                "Sync use_audio_in_video in 3 calls; disable_talker() saves ~10 GiB VRAM",
            ),
        ),
        TopologySystem(
            name=T("CosyVoice 3", "CosyVoice 3"),
            subtitle=T("LLM -> Flow -> HiFT", "LLM -> Flow -> HiFT"),
            highlight_badge=T("25 Hz 8D FSQ 克隆", "25 Hz 8D FSQ Clone"),
            highlight_role="output",
            accent_role="output",
            nodes=(
                CompareNode(
                    id="cv_in",
                    role="input",
                    title=T("提示词+行内拼音", "Prompt + Inline Pinyin"),
                    lines=(T("<|endofprompt|> + [hang]", "<|endofprompt|> + [pinyin]"),),
                    width_weight=1.08,
                ),
                CompareNode(
                    id="cv_llm",
                    role="backbone",
                    title=T("自回归语义 LLM", "Autoregressive LLM"),
                    lines=(T("生成 25 Hz 8D FSQ 离散流", "Emits 25 Hz 8D FSQ tokens"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="cv_flw",
                    role="decode",
                    title=T("因果块感知 OT-CFM", "Causal Chunk OT-CFM"),
                    lines=(T("w_cfg=1.5..2.5, 16 步 ODE", "w_cfg=1.5-2.5, 16-step ODE"),),
                    width_weight=1.07,
                ),
                CompareNode(
                    id="cv_out",
                    role="output",
                    title=T("HiFTNet -> 24 kHz", "HiFTNet -> 24 kHz"),
                    lines=(T("源滤波 iSTFT 零样本还原", "Source-filter zero-shot wav"),),
                    width_weight=1.0,
                ),
            ),
            summary=T(
                "漏写 <|endofprompt|> 会朗读系统提示；w_cfg > 3.0 易发金属削波",
                "Missing <|endofprompt|> speaks system prompt; w_cfg > 3.0 clips audio",
            ),
        ),
    ]

    cmp = ArchTopologyCompare(
        title=T(
            "HB-02 四大核心开源仓源码函数级数据流对照",
            "HB-02 Source-Level Function Flow Across Four Core Repositories",
        ),
        subtitle=T(
            "HB-02 §2 一手源码核验：串联流式 ASR 稳定器、投影器降帧、Thinker-Talker 三级同步与 CosyVoice 3 声学渲染链",
            "HB-02 Sec 2 source-verified pipelines: streaming ASR stabilization, projector downsampling, Thinker-Talker sync, and CosyVoice 3",
        ),
        systems=systems,
        mode="lanes",
        lane_gap=8.0,
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control"),
        footer=T(
            "源码排障总诀：流式 ASR 先验 VAD 与 LCP 粘滞边界；Qwen3-Omni 锁紧 3 处 use_audio_in_video 与输出切片；CosyVoice 3 核对 <|endofprompt|> 与 CFG 上限。",
            "Source checklist: verify VAD + LCP stall bounds for ASR, sync all 3 use_audio_in_video flags in Qwen3-Omni, and keep <|endofprompt|> + CFG <= 2.5 in CosyVoice 3.",
        ),
        footer_role="backbone",
    )
    return cmp.render(lang)


# ---------------------------------------------------------------------------
# ARCH-34: End-to-End S2ST Flagships: SeamlessStreaming vs. Hibiki
# Target bounds: H_zh <= 580, H_en <= 680
# ---------------------------------------------------------------------------

def render_arch34_s2st_seamless_hibiki(lang: str = "zh") -> tuple[str, SvgCanvas]:
    systems = [
        TopologySystem(
            name=T("SeamlessStreaming", "SeamlessStreaming"),
            subtitle=T("Meta 单调软注意流式同传", "Meta Monotonic Soft-Attn"),
            highlight_badge=T("EMMA 动态读写", "EMMA Read/Write"),
            highlight_role="encode",
            accent_role="encode",
            nodes=(
                CompareNode(
                    id="ss_in",
                    role="input",
                    title=T("源语流式音频块", "Source Audio Chunks"),
                    lines=(T("16 kHz 分块输入", "16 kHz chunked audio"),),
                    width_weight=0.88,
                ),
                CompareNode(
                    id="ss_enc",
                    role="encode",
                    title=T("w2v-BERT 2.0", "w2v-BERT 2.0"),
                    lines=(T("多语因果自监督编码", "Multilingual causal SSL"),),
                    width_weight=0.95,
                ),
                CompareNode(
                    id="ss_emma",
                    role="backbone",
                    title=T("EMMA 单调软注意", "EMMA Monotonic Attn"),
                    lines=(T("动态 READ/WRITE 破 Wait-k 盲区", "Dynamic READ/WRITE vs Wait-k"),),
                    width_weight=1.28,
                ),
                CompareNode(
                    id="ss_t2u",
                    role="decode",
                    title=T("T2U 离散单元生成", "T2U Unit Generator"),
                    lines=(T("生成目标语声学单元", "Emits target speech units"),),
                    width_weight=0.98,
                ),
                CompareNode(
                    id="ss_voc",
                    role="output",
                    title=T("多语 HiFi-GAN", "Multilingual Vocoder"),
                    lines=(T("还原目标语波形", "Renders target speech"),),
                    width_weight=0.9,
                ),
            ),
            links=(
                CompareLink("ss_in", "ss_enc", kind="data"),
                CompareLink("ss_enc", "ss_emma", kind="data"),
                CompareLink("ss_emma", "ss_t2u", kind="control", label=T("WRITE", "WRITE")),
                CompareLink("ss_t2u", "ss_voc", kind="data"),
            ),
        ),
        TopologySystem(
            name=T("Hibiki", "Hibiki"),
            subtitle=T("Kyutai 双流原生同传", "Kyutai Dual-Stream S2ST"),
            highlight_badge=T("原声跨语种保真", "Native Voice Match"),
            highlight_role="backbone",
            accent_role="backbone",
            nodes=(
                CompareNode(
                    id="hb_in",
                    role="input",
                    title=T("源语连续波形流", "Source Audio Stream"),
                    lines=(T("24 kHz 连续流输入", "24 kHz continuous stream"),),
                    width_weight=0.9,
                ),
                CompareNode(
                    id="hb_enc",
                    role="encode",
                    title=T("Mimi 12.5 Hz 编码", "Mimi 12.5 Hz Enc"),
                    lines=(T("源语 8 码本流式编码", "Source 8-CB live stream"),),
                    width_weight=1.02,
                ),
                CompareNode(
                    id="hb_lm",
                    role="backbone",
                    title=T("Moshi 双流改造主干", "Dual-Stream Backbone"),
                    lines=(T("源语流 + 译语内心独白并行", "Source + target inner text"),),
                    width_weight=1.22,
                ),
                CompareNode(
                    id="hb_dec",
                    role="decode",
                    title=T("目标语 Mimi 码本流", "Target Mimi Codes"),
                    lines=(T("同步 12.5 Hz 8 码本", "Sync 12.5 Hz 8-CB out"),),
                    width_weight=1.0,
                ),
                CompareNode(
                    id="hb_out",
                    role="output",
                    title=T("Mimi 24 kHz 解码", "Mimi 24 kHz Dec"),
                    lines=(T("原生保留原说话人音色", "Preserves speaker voice"),),
                    width_weight=0.98,
                ),
            ),
            links=(
                CompareLink("hb_in", "hb_enc", kind="data"),
                CompareLink("hb_enc", "hb_lm", kind="data"),
                CompareLink("hb_lm", "hb_dec", kind="control", label=T("独白先导", "Text lead")),
                CompareLink("hb_dec", "hb_out", kind="data"),
            ),
        ),
    ]

    dimensions = [
        DimensionRow(
            dimension=T("读写决策与语序", "Read/Write Policy"),
            values=(
                T("EMMA 单调软注意按语义自适应读写，突破 SOV/SVO 固定 Wait-k 动词盲区", "EMMA monotonic attention adapts READ/WRITE, avoiding Wait-k verb blind spots"),
                T("12.5 Hz 固定帧时钟 + 目标语内心独白先导，流式推进并自动调节停顿", "12.5 Hz fixed tick + target inner-monologue lead; paces pauses natively"),
            ),
            highlight_idx=0,
        ),
        DimensionRow(
            dimension=T("跨语种音色保真", "Voice Preservation"),
            values=(
                T("经离散单元解耦，默认音色中性，需额外 Expressivity/声纹分支保持韵律", "Discrete units strip timbre by default; needs extra expressivity/speaker branch"),
                T("源语与译语 Mimi 声学流联合建模，无需显式参考音即原生保留原声色", "Joint source/target Mimi acoustic streams preserve source voice natively"),
            ),
            highlight_idx=1,
        ),
        DimensionRow(
            dimension=T("延迟与失效边界", "Latency & Boundary"),
            values=(
                T("支持百语种泛化；极端倒装仍推高 LAAL，多级串联模块维护较复杂", "Broad multilingual coverage; deep reorderings raise LAAL, multi-stage stack"),
                T("单一端到端模型延迟极稳；受限于定向语对训练，源语强噪会干扰声学隐态", "Single end-to-end model with tight latency; pair-specific, sensitive to noise"),
            ),
        ),
    ]

    cmp = ArchTopologyCompare(
        title=T(
            "端到端同声传译（S2ST）双旗舰架构对照：SeamlessStreaming vs. Hibiki",
            "End-to-End S2ST Flagships: SeamlessStreaming vs. Hibiki",
        ),
        subtitle=T(
            "HB-02 §3 与第 4.3 节对照：EMMA 自适应软注意离散单元链 vs. Moshi 同步双流原生保原声同传",
            "HB-02 Sec 3 & Ch 4.3: EMMA adaptive-read/write unit pipeline vs. Moshi-derived synchronized dual-stream voice-preserving S2ST",
        ),
        systems=systems,
        mode="lanes",
        dimensions=dimensions,
        lane_gap=10.0,
        legend_roles=("input", "encode", "backbone", "decode", "output"),
        legend_lines=("data", "control"),
        footer=T(
            "选型分水岭：多语种广覆盖与灵活语序调优看 SeamlessStreaming（EMMA 破固定 Wait-k 局限）；定向语对低延迟与原生保原声同传看 Hibiki 双流架构。",
            "Design split: SeamlessStreaming (EMMA) excels on broad multilingual coverage and reordering; Hibiki excels on low-latency native voice preservation.",
        ),
        footer_role="backbone",
    )
    return cmp.render(lang)


# ---------------------------------------------------------------------------
# ARCH-35: Conversational & Disentangled TTS: Four Architecture Families
# Target bounds: H_zh <= 580, H_en <= 680
# ---------------------------------------------------------------------------

def render_arch35_dialogue_tts_families(lang: str = "zh") -> tuple[str, SvgCanvas]:
    systems = [
        TopologySystem(
            name=T("Sesame CSM", "Sesame CSM"),
            subtitle=T("多轮说话人上下文对话", "Multi-turn dialogue TTS"),
            highlight_badge=T("12.5 Hz 双层解码", "12.5 Hz Dual-AR"),
            highlight_role="encode",
            accent_role="encode",
            nodes=(
                CompareNode(
                    id="csm_in",
                    role="input",
                    title=T("多轮文+音上下文", "Interleaved Context"),
                    lines=(T("说话人轮换与历史", "Turns + speaker IDs"),),
                    width_weight=1.06,
                ),
                CompareNode(
                    id="csm_bk",
                    role="backbone",
                    title=T("Backbone (文+CB0)", "Backbone (Txt+CB0)"),
                    lines=(T("12.5 Hz 帧级主干", "12.5 Hz frame AR"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="csm_dec",
                    role="decode",
                    title=T("Audio Decoder", "Audio Decoder"),
                    lines=(T("重建 Mimi CB1..31", "Predicts CB1..31"),),
                    width_weight=1.0,
                ),
                CompareNode(
                    id="csm_out",
                    role="output",
                    title=T("Mimi 24 kHz 对话", "Mimi 24 kHz Speech"),
                    lines=(T("承接上轮语气节奏", "Cross-turn prosody"),),
                    width_weight=0.98,
                ),
            ),
            summary=T(
                "历史波形驱动韵律；无显式情感标签",
                "Audio history drives prosody; no explicit emo tags",
            ),
        ),
        TopologySystem(
            name=T("Dia (1.6B)", "Dia (1.6B)"),
            subtitle=T("双人播客 + 副语言", "2-Speaker Podcast"),
            highlight_badge=T("[S1]/[S2] + 笑叹", "[S1]/[S2] + Laughs"),
            highlight_role="backbone",
            accent_role="backbone",
            nodes=(
                CompareNode(
                    id="dia_in",
                    role="input",
                    title=T("角色与副语言脚本", "Dialogue & Cues"),
                    lines=(T("[S1]/[S2] + (laughs)", "[S1]/[S2] + (laughs)"),),
                    width_weight=1.12,
                ),
                CompareNode(
                    id="dia_bk",
                    role="backbone",
                    title=T("Enc-Dec 主干", "Enc-Dec Transformer"),
                    lines=(T("单次建模双人互动", "Joint 2-speaker gen"),),
                    width_weight=1.02,
                ),
                CompareNode(
                    id="dia_dec",
                    role="decode",
                    title=T("DAC 多码本流", "DAC Multi-CB"),
                    lines=(T("含笑声叹气与抢话", "Turns + laughs/sighs"),),
                    width_weight=1.0,
                ),
                CompareNode(
                    id="dia_out",
                    role="output",
                    title=T("DAC 44.1 kHz 播客", "DAC 44.1 kHz Track"),
                    lines=(T("单次直出双人音频", "One-pass podcast"),),
                    width_weight=0.98,
                ),
            ),
            summary=T(
                "原生生成插话笑叹；长段需参考音锚定",
                "Native laughs/overlap; needs prompt for long runs",
            ),
        ),
        TopologySystem(
            name=T("IndexTTS 2", "IndexTTS 2"),
            subtitle=T("时长可控 + 双解耦", "Duration + Disent."),
            highlight_badge=T("显式时长 + 解耦", "Dur Ctrl + Disent."),
            highlight_role="decode",
            accent_role="decode",
            nodes=(
                CompareNode(
                    id="ix_in",
                    role="input",
                    title=T("文+音色+情感输入", "Text+Voice+Emo"),
                    lines=(T("音色与情感独立传", "Split timbre & emo"),),
                    width_weight=1.1,
                ),
                CompareNode(
                    id="ix_bk",
                    role="backbone",
                    title=T("时长可控 AR 语义", "Duration-Ctrl AR"),
                    lines=(T("指定 token 数锁时长", "Target token-count"),),
                    width_weight=1.05,
                ),
                CompareNode(
                    id="ix_flw",
                    role="decode",
                    title=T("双路解耦流匹配", "Disentangled Flow"),
                    lines=(T("梯度反转防串味", "GRL blocks leakage"),),
                    width_weight=1.02,
                ),
                CompareNode(
                    id="ix_out",
                    role="output",
                    title=T("BigVGAN v2 配音", "BigVGAN v2 Dub"),
                    lines=(T("影视级精准卡点", "Frame-exact dubbing"),),
                    width_weight=0.95,
                ),
            ),
            summary=T(
                "等时配音与情感迁移；过强情感损清晰度",
                "Exact dubbing & emo transfer; high emo hurts clarity",
            ),
        ),
        TopologySystem(
            name=T("MegaTTS 3 / Fish S2", "MegaTTS 3 / Fish S2"),
            subtitle=T("稀疏扩散 / Dual-AR", "Sparse DiT / Dual-AR"),
            highlight_badge=T("稀疏扩散 / 流式 AR", "Sparse / Dual-AR"),
            highlight_role="output",
            accent_role="output",
            nodes=(
                CompareNode(
                    id="mf_in",
                    role="input",
                    title=T("文 + 稀疏/参考提示", "Text + Sparse Ref"),
                    lines=(T("多语与口音强度控", "Multi-lang & accent"),),
                    width_weight=1.08,
                ),
                CompareNode(
                    id="mf_bk",
                    role="backbone",
                    title=T("稀疏 DiT / Dual-AR", "Sparse / Dual-AR"),
                    lines=(T("稀疏扩散 / Slow+Fast", "Sparse DiT / 2-AR"),),
                    width_weight=1.08,
                ),
                CompareNode(
                    id="mf_dec",
                    role="decode",
                    title=T("WaveVAE / DAC", "WaveVAE / DAC"),
                    lines=(T("百毫秒级流式还原", "~100 ms streaming"),),
                    width_weight=1.0,
                ),
                CompareNode(
                    id="mf_out",
                    role="output",
                    title=T("高保真多语克隆", "Hi-Fi Multi-Lang"),
                    lines=(T("自然韵律兼高吞吐", "Prosody + throughput"),),
                    width_weight=0.96,
                ),
            ),
            summary=T(
                "稀疏边界解放韵律；Dual-AR 兼顾流式",
                "Sparse align frees prosody; Dual-AR scales streaming",
            ),
        ),
    ]

    cmp = ArchTopologyCompare(
        title=T(
            "对话式与多维解耦 TTS 四家族源码架构对照",
            "Conversational & Disentangled TTS: Four Architecture Families",
        ),
        subtitle=T(
            "HB-02 §4 与第 5.4 节对照：多轮对话承接（CSM）、双人播客副语言（Dia）、时长/情感解耦（IndexTTS 2）与稀疏扩散/Dual-AR",
            "HB-02 Sec 4 & Ch 5.4: multi-turn prosody (CSM), 2-speaker podcast cues (Dia), duration/emotion disentanglement (IndexTTS 2), and Sparse DiT / Dual-AR",
        ),
        systems=systems,
        mode="lanes",
        lane_gap=8.0,
        legend_roles=("input", "backbone", "decode", "output"),
        legend_lines=("data",),
        footer=T(
            "工程选型：多轮对话承接选 CSM；双人播客+笑叹选 Dia；影视等时卡点与情感迁移选 IndexTTS 2；强口音/高吞吐多语克隆选 MegaTTS 3 或 Fish S2-Pro。",
            "Use CSM for multi-turn dialogue, Dia for 2-speaker podcasts with laughs/sighs, IndexTTS 2 for duration-locked dubbing, and MegaTTS 3 / Fish S2-Pro for multilingual cloning.",
        ),
        footer_role="decode",
    )
    return cmp.render(lang)


# ---------------------------------------------------------------------------
# ARCH-36: Edge & Modular Omni Backbones: Gemma 3n/4 vs. Phi-4-MM vs. Voxtral
# Target bounds: H_zh <= 580, H_en <= 680
# ---------------------------------------------------------------------------

def render_arch36_edge_omni_backbones(lang: str = "zh") -> tuple[str, SvgCanvas]:
    systems = [
        TopologySystem(
            name=T("Gemma 3n / Gemma 4", "Gemma 3n / Gemma 4"),
            subtitle=T("弹性嵌套子网 + PLE 压显存", "Nested Subnet + PLE Offload"),
            highlight_badge=T("MatFormer · 动态缩容", "MatFormer | Elastic"),
            highlight_role="backbone",
            accent_role="backbone",
            nodes=(
                CompareNode(
                    id="g_in",
                    role="input",
                    title=T("统一多模态前端（USM + 视觉）", "Unified Front-End (USM + Vision)"),
                    lines=(
                        T("低帧率音频 USM 与图像共享多模态入口", "Low-rate USM audio + vision tokens"),
                    ),
                ),
                CompareNode(
                    id="g_bk",
                    role="backbone",
                    title=T("MatFormer 弹性嵌套主干", "MatFormer Elastic Nested Core"),
                    lines=(
                        T(
                            "单权重内嵌多档子模型（如 2B/4B 活跃参），按端侧内存与功耗即时切片降档运行",
                            "Nested sub-models (e.g. 2B/4B active) sliced on-device by memory and power budget",
                        ),
                    ),
                ),
                CompareNode(
                    id="g_ple",
                    role="decode",
                    title=T("Per-Layer Embeddings (PLE)", "Per-Layer Embeddings (PLE)"),
                    lines=(
                        T(
                            "大词表逐层嵌入常驻 CPU/闪存按需加载，显著压低 GPU/NPU 峰值动态显存占用",
                            "Per-layer embeddings offloaded off VRAM to sharply cut peak accelerator memory",
                        ),
                    ),
                ),
            ),
            summary=T(
                "一套权重适配多档端侧硬件；PLE 带宽依赖高速内存总线",
                "One checkpoint adapts across tiers; PLE relies on fast RAM bus",
            ),
        ),
        TopologySystem(
            name=T("Phi-4-Multimodal", "Phi-4-Multimodal"),
            subtitle=T("冻结主干 + 模态独立 LoRA 路由", "Frozen Core + Modality LoRA"),
            highlight_badge=T("5.6B · 零互相遗忘", "5.6B | 0 Forgetting"),
            highlight_role="encode",
            accent_role="encode",
            nodes=(
                CompareNode(
                    id="p_in",
                    role="input",
                    title=T("视觉编码器 + Conformer 音频前端", "Vision + Conformer Audio Enc"),
                    lines=(
                        T("各模态独立投影至语言主干隐空间", "Dedicated projectors into LLM space"),
                    ),
                ),
                CompareNode(
                    id="p_bk",
                    role="backbone",
                    title=T("冻结语言主干 + 独立 LoRA 路由器", "Frozen LLM + Modality LoRA Router"),
                    lines=(
                        T(
                            "主干权重完全冻结，视觉/音频各挂独立 LoRA；按模态分流杜绝训练梯度冲突",
                            "Frozen backbone with isolated vision/audio LoRAs routed per modality without interference",
                        ),
                    ),
                ),
                CompareNode(
                    id="p_out",
                    role="output",
                    title=T("高保真文本指令输出（纯理解）", "Text Output (Understanding Only)"),
                    lines=(
                        T(
                            "完整保留原文本推理能力且增量扩模态成本低；不含原生发声头，需外接轻量 TTS",
                            "Preserves text reasoning with cheap modal extension; no speech head, pair external TTS",
                        ),
                    ),
                ),
            ),
            summary=T(
                "模块化零遗忘最稳；深度跨模态联合推理受限于 LoRA 秩容量",
                "Rock-solid zero forgetting; deep fusion bounded by LoRA rank",
            ),
        ),
        TopologySystem(
            name=T("Voxtral", "Voxtral"),
            subtitle=T("流式低延迟因果前端 + 紧凑多语主干", "Causal Audio + Compact LLM"),
            highlight_badge=T("低延迟 · 端云一体", "Low-Latency | Open"),
            highlight_role="output",
            accent_role="output",
            nodes=(
                CompareNode(
                    id="v_in",
                    role="input",
                    title=T("流式低延迟因果音频前端", "Streaming Causal Audio Front-End"),
                    lines=(
                        T("面向实时交互优化的因果音频编码与低帧率压缩", "Causal low-rate audio encoder for live use"),
                    ),
                ),
                CompareNode(
                    id="v_bk",
                    role="backbone",
                    title=T("紧凑多语自回归主干（Mistral 谱系）", "Compact Multilingual Backbone"),
                    lines=(
                        T(
                            "原生覆盖多语转写、长音频摘要与语音问答；提供 3B/24B 两档并适配 4-bit 量化",
                            "Native multilingual ASR, long-audio QA & instructions; 3B/24B tiers with 4-bit support",
                        ),
                    ),
                ),
                CompareNode(
                    id="v_out",
                    role="output",
                    title=T("低延迟流式文本与语音交互", "Low-Latency Live Interaction"),
                    lines=(
                        T(
                            "消费级单卡与边缘设备即可低延迟部署；极窄内存场景需联合量化与滑窗 KV 压缩",
                            "Deploys locally on consumer GPU or edge; tight RAM pairs 4-bit weights with KV caps",
                        ),
                    ),
                ),
            ),
            summary=T(
                "音频理解与转写延迟极低；开源权重利于端侧与私有化部署",
                "Ultra-low latency audio QA/ASR; open weights fit private edge",
            ),
        ),
    ]

    cmp = ArchTopologyCompare(
        title=T(
            "端侧与模块化全模态主干三路线对照：Gemma 3n/4 vs. Phi-4-Multimodal vs. Voxtral",
            "Edge & Modular Omni Backbones: Gemma 3n/4 vs. Phi-4-Multimodal vs. Voxtral",
        ),
        subtitle=T(
            "HB-02 §5 与第 6.4 节对照：弹性子网压显存、冻结主干模态隔离 LoRA 与流式因果轻量多语主干",
            "HB-02 Sec 5 & Ch 6.4: elastic MatFormer + PLE offload, frozen-core modality LoRA routing, and streaming causal multilingual backbones",
        ),
        systems=systems,
        mode="columns",
        col_gap=14.0,
        legend_roles=("input", "backbone", "decode", "output"),
        legend_lines=("data",),
        footer=T(
            "路线取舍：端侧动态内存压榨选 Gemma 3n/4（MatFormer + PLE）；零遗忘稳健扩模态选 Phi-4-Multimodal（独立 LoRA）；实时语音理解与开源本地化选 Voxtral。",
            "Trade-offs: Gemma 3n/4 for elastic on-device VRAM budgets; Phi-4-Multimodal for zero-forgetting modular adapters; Voxtral for low-latency open local audio deployment.",
        ),
        footer_role="backbone",
    )
    return cmp.render(lang)


# ---------------------------------------------------------------------------
# Exported registry for scripts/svg_kit/build_all.py
# ---------------------------------------------------------------------------

SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]] = [
    ("svg_arch_hb01_codec_tensor_axis_contract.svg", render_arch31_codec_tensor_axis_contract),
    ("svg_arch_hb01_vocoders_bigvgan_vocos_code2wav.svg", render_arch32_vocoders_comparison),
    ("svg_arch_hb02_thinker_talker_asr_source_flow.svg", render_arch33_hb02_source_flow),
    ("svg_arch_hb02_s2st_seamless_hibiki.svg", render_arch34_s2st_seamless_hibiki),
    ("svg_arch_hb02_dialogue_tts_csm_dia_indextts.svg", render_arch35_dialogue_tts_families),
    ("svg_arch_hb02_edge_omni_gemma3n_phi4_voxtral.svg", render_arch36_edge_omni_backbones),
]
