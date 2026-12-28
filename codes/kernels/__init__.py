"""Isolated v3 teaching kernel package (`G01-G40`) and fast exercises.

This package is strictly isolated from the existing 23 chapter packages under
``codes/chapters/`` and their 58 ``core/*.py`` modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class KernelSpec:
    id: str
    module: str
    chapter_v3: str
    title_zh: str
    title_en: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "module": self.module,
            "chapter_v3": self.chapter_v3,
            "title_zh": self.title_zh,
            "title_en": self.title_en,
        }


KERNEL_REGISTRY: tuple[KernelSpec, ...] = (
    KernelSpec("G01", "codes.kernels.g01_stft_cola_ola", "Ch02", "STFT/ISTFT 与周期/对称 Hann 平方 COLA", "STFT/ISTFT & Periodic vs Symmetric Hann Squared-COLA"),
    KernelSpec("G02", "codes.kernels.g02_mel_filterbank_diag", "Ch02", "128-Mel HTK vs Slaney 死带与等面积倾斜诊断", "128-Mel HTK vs Slaney Dead-Band & Area-Tilt Diagnostics"),
    KernelSpec("G03", "codes.kernels.g03_sro_clock_drift", "Ch02", "双晶振采样率漂移 SRO 与线性 ASRC 补偿", "Dual-Crystal Sample-Rate Offset (SRO) & Linear ASRC"),
    KernelSpec("G04", "codes.kernels.g04_pitch_yin_cmndf", "Ch02", "YIN 基频 f0 与 CMNDF 谷底搜索", "YIN Fundamental Frequency (f0) & CMNDF Valley Search"),
    KernelSpec("G05", "codes.kernels.g05_cepstrum_lpc_mfcc", "Ch02", "实倒谱、Levinson-Durbin LPC 与正交 DCT-II MFCC", "Real Cepstrum, Levinson-Durbin LPC & Orthogonal DCT-II MFCC"),
    KernelSpec("G06", "codes.kernels.g06_spectral_wiener_se", "Ch03", "谱减法、维纳滤波与先验 SNR 音乐噪声诊断", "Spectral Subtraction, Wiener Filtering & Musical-Noise Diagnostics"),
    KernelSpec("G07", "codes.kernels.g07_vad_schmitt_fsm", "Ch03", "四态施密特滞回 VAD 切段状态机", "Four-State Schmitt-Trigger Hysteresis VAD FSM"),
    KernelSpec("G08", "codes.kernels.g08_cache_aware_chunk_attn", "Ch04", "Cache-Aware FastConformer 分块因果掩码与双环缓", "Cache-Aware FastConformer Chunk Mask & Dual Ring-Buffer"),
    KernelSpec("G09", "codes.kernels.g09_ctc_forward_backward", "Ch06", "CTC 折叠算子、对数域前后向与解析梯度", "CTC Collapse, Log-Domain Forward-Backward & Analytic Gradient"),
    KernelSpec("G10", "codes.kernels.g10_ctc_prefix_beam", "Ch06", "CTC 前缀束搜索（分轨 blank/non-blank）", "CTC Prefix Beam Search with Blank/Non-Blank Tracking"),
    KernelSpec("G11", "codes.kernels.g11_shallow_fusion_ilme", "Ch06", "外部 LM 浅融合与内部语言模型扣除 ILME", "External LM Shallow Fusion & Internal LM Estimation (ILME)"),
    KernelSpec("G12", "codes.kernels.g12_pruned_rnnt_tdt", "Ch06", "RNN-T 4D Joiner、Pruned RNN-T 与 TDT 跳步解码", "RNN-T 4D Joiner, Pruned RNN-T & TDT Duration Skipping"),
    KernelSpec("G13", "codes.kernels.g13_whisper_seek_window", "Ch06", "Whisper 30s 滑窗时间戳解码与三阀 Seek 状态机", "Whisper 30s Seek State Machine & Three-Gate Fallback"),
    KernelSpec("G14", "codes.kernels.g14_tcpgen_trie_bias", "Ch08", "TCPGen 前缀树热词偏置与 <OOB> 逃生门", "TCPGen Trie Contextual Biasing & <OOB> Escape Gate"),
    KernelSpec("G15", "codes.kernels.g15_ctc_viterbi_forced_align", "Ch08", "带 <blank> 约束的 CTC 强制对齐 Viterbi Trellis", "CTC Viterbi Forced Alignment Trellis vs Plain DTW"),
    KernelSpec("G16", "codes.kernels.g16_speaker_aam_asnorm_eer", "Ch09", "AAM-Softmax、AS-Norm 与声纹 EER/minDCF 扫描", "AAM-Softmax, AS-Norm & Speaker EER/minDCF Sweep"),
    KernelSpec("G17", "codes.kernels.g17_powerset_diar_cpwer_der", "Ch09", "Powerset 7 类编码、Hungarian cpWER/tcpWER 与 DER", "Powerset 7-Class Coding, Hungarian cpWER/tcpWER & DER"),
    KernelSpec("G18", "codes.kernels.g18_bbpe_vocab_offset", "Ch12", "BBPE 多模态词表偏移拼接与分域输出掩码", "BBPE Multimodal Vocab Offset & Domain-Masked Softmax"),
    KernelSpec("G19", "codes.kernels.g19_tmrope_3d_interleaved", "Ch12", "交错 3D TMRoPE 刻度与多轮单射推进", "Interleaved 3D TMRoPE Ruler Scales & Multi-Turn Monotone IDs"),
    KernelSpec("G20", "codes.kernels.g20_moe_modality_balance", "Ch12", "稀疏 MoE 分模态路由与负载均衡损失", "Sparse MoE Modality-Aware Routing & Load-Balance Loss"),
    KernelSpec("G21", "codes.kernels.g21_gated_deltanet_wy", "Ch12", "Gated DeltaNet 定向擦写与 WY 块并行", "Gated DeltaNet Targeted Erasure & Chunkwise WY Parallelism"),
    KernelSpec("G22", "codes.kernels.g22_rope_decay_reinject", "Ch15", "物理对称 RoPE 长思考衰减、重注与局部回听", "Symmetric RoPE Dilution, Periodic Reinjection & Crop-and-Zoom"),
    KernelSpec("G23", "codes.kernels.g23_audiosae_sarsteer_svd", "Ch16", "AudioSAE 稀疏编码与 SARSteer SVD 正交消融", "AudioSAE Sparse Coding & SARSteer SVD Orthogonal Ablation"),
    KernelSpec("G24", "codes.kernels.g24_vq_ste_ema_fsq", "Ch17", "VQ-STE、EMA 死码复活、RVQ 与 FSQ 双射编码", "VQ-STE, EMA Dead-Code Revival, RVQ & FSQ Bijection"),
    KernelSpec("G25", "codes.kernels.g25_griffin_lim_phase", "Ch17", "Griffin-Lim / FGLA 相位恢复交替投影", "Griffin-Lim & Fast Griffin-Lim Alternating Projections"),
    KernelSpec("G26", "codes.kernels.g26_pbfdaf_aec_dtd", "Ch18", "WebRTC AEC3 分块频域自适应滤波与 Geigel DTD", "WebRTC AEC3 PBFDAF Overlap-Save & Geigel Double-Talk Detector"),
    KernelSpec("G27", "codes.kernels.g27_vap_turn_projection", "Ch18", "VAP 256 态未来 2s 活度投影与轮次边际化", "VAP 256-State Voice Activity Projection & Turn-Shift Marginal"),
    KernelSpec("G28", "codes.kernels.g28_moshi_dual_stream_step", "Ch19", "Moshi 80ms 17 路嵌入正交相加与流式延迟步进", "Moshi 80ms 17-Stream Orthogonal Sum & Delay Stepping"),
    KernelSpec("G29", "codes.kernels.g29_xgrammar_fsm_mask", "Ch21", "xgrammar CI/CD 双集合 FSM 掩码与 played_ms 截断", "xgrammar CI/CD FSM Bitmasking & played_ms Truncation"),
    KernelSpec("G30", "codes.kernels.g30_flash_online_softmax", "Ch22", "FlashAttention Safe Online Softmax 分块递推", "FlashAttention Safe Online Softmax Block Recurrence"),
    KernelSpec("G31", "codes.kernels.g31_paged_prefix_async_prefill", "Ch22", "内容哈希 Prefix/Paged KV、异步 Prefill 与 DeltaNet 快照回滚", "Content-Hash Prefix/Paged KV, Async Prefill & DeltaNet Rollback"),
    KernelSpec("G32", "codes.kernels.g32_speculative_exact_sample", "Ch22", "投机解码 / MTP 无损拒绝采样与残差重采样", "Speculative Decoding / MTP Exact Rejection & Residual Sampling"),
    KernelSpec("G33", "codes.kernels.g33_varlen_packing_tmrope_reset", "Ch23", "varlen Packing cu_seqlens 块对角掩码与 TMRoPE 重置", "varlen Packing cu_seqlens Block-Diagonal Mask & TMRoPE Reset"),
    KernelSpec("G34", "codes.kernels.g34_lora_molora_routing", "Ch24", "LoRA/MoLoRA 梯度隔离与离线偏好损失", "LoRA/MoLoRA Gradient Routing & Offline Preference Losses"),
    KernelSpec("G35", "codes.kernels.g35_six_rlvr_kl_k3", "Ch25", "6 大无 Critic RLVR 优化器与 KL k3 方向检验", "Six Critic-Free RLVR Optimizers & KL k3 Direction Audit"),
    KernelSpec("G36", "codes.kernels.g36_mgrd_duplexpo_counterfactual", "Ch26", "MGRD 反事实遮音双门控与 DuplexPO 关键窗掩码", "MGRD Counterfactual Gate & DuplexPO Key-Window Mask"),
    KernelSpec("G37", "codes.kernels.g37_min_tdcf_mcadams_watermark", "Ch28", "ASVspoof 5 min-tDCF/C_llr、水印 BER 与 McAdams 弯曲", "ASVspoof 5 min-tDCF/C_llr, Watermark BER & McAdams Warping"),
    KernelSpec("G38", "codes.kernels.g38_sisdr_stoi_lufs_blind", "Ch31", "SI-SDR、短时 STOI、门控 LUFS 与 AR-01 遮音门禁", "SI-SDR, Short-Time STOI, Gated LUFS & AR-01 Blind Gate"),
    KernelSpec("G39", "codes.kernels.g39_otcfm_bimodal_euler_heun", "Ch35", "1D 双峰 OT-CFM 速度场、Euler/Heun 与 Sway/Dual-CFG", "1D Bimodal OT-CFM Velocity, Euler/Heun ODE & Sway/Dual-CFG"),
    KernelSpec("G40", "codes.kernels.g40_gcc_phat_mvdr_foa", "Ch37", "GCC-PHAT 修正符号、2 麦 MVDR 零陷与 FOA SO(3) 旋转", "GCC-PHAT Corrected Sign, 2-Mic MVDR Nulling & FOA SO(3) Rotation"),
)

_BY_ID: dict[str, KernelSpec] = {spec.id.upper(): spec for spec in KERNEL_REGISTRY}


def list_kernels() -> list[dict[str, Any]]:
    """Return metadata records for all 40 isolated teaching kernels."""
    return [spec.to_dict() for spec in KERNEL_REGISTRY]


def load_kernel(kernel_id: str) -> ModuleType:
    """Import and return a teaching kernel module by ID (e.g. ``'G01'`` or ``'g35'``)."""
    key = kernel_id.strip().upper()
    if key not in _BY_ID:
        raise KeyError(f"Unknown kernel ID: {kernel_id!r} (expected G01..G40)")
    return importlib.import_module(_BY_ID[key].module)


__all__ = ["KernelSpec", "KERNEL_REGISTRY", "list_kernels", "load_kernel", "exercises"]
