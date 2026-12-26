"""Chapter 0 runnable exercises E00-01 through E00-08 (Gates 1A and 1B bedrock).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-06 --trace
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --json
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch00.core.math_foundations import (
    amp_db,
    conv1d_receptive_field,
    cross_entropy,
    hann_window,
    istft_1d,
    kl_divergence,
    log_mel_spectrogram,
    pcm_sqnr_db,
    perplexity,
    power_db,
    rope_1d,
    scaled_dot_product_attention,
    stable_softmax,
    stft_1d,
)


def _make_ch00_demo_signal() -> np.ndarray:
    """Deterministic 1680-sample (400 + 8*160) 16 kHz two-tone test waveform."""
    t = np.arange(1680, dtype=np.float64) / 16000.0
    return np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.cos(2.0 * np.pi * 1000.0 * t)


def _run_e00_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-01: 12-bit vs 24-bit PCM SQNR under 12 dB speech crest factor & 4x dB gains."""
    cf_db = 12.0
    sine_cf_db = 20.0 * np.log10(np.sqrt(2.0))
    sqnr_12_full = pcm_sqnr_db(12)
    sqnr_24_full = pcm_sqnr_db(24)
    sqnr_12_eff = sqnr_12_full + sine_cf_db - cf_db
    sqnr_24_eff = sqnr_24_full + sine_cf_db - cf_db
    p4 = power_db(4.0)
    a4 = amp_db(4.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "12-bit full-scale vs speech-effective SQNR (CF=12 dB)", f"{sqnr_12_full:.4f} vs {sqnr_12_eff:.4f} dB"))
            print(format_trace_step(2, "24-bit full-scale vs speech-effective SQNR (CF=12 dB)", f"{sqnr_24_full:.4f} vs {sqnr_24_eff:.4f} dB"))
            print(format_trace_step(3, "4x power (10*log10(4)) vs 4x amplitude (20*log10(4))", f"+{p4:.4f} dB vs +{a4:.4f} dB"))
        else:
            print(format_trace_step(1, "12-bit 满幅正弦 vs 真实语音有效 SQNR (CF=12 dB)", f"{sqnr_12_full:.4f} vs {sqnr_12_eff:.4f} dB"))
            print(format_trace_step(2, "24-bit 满幅正弦 vs 真实语音有效 SQNR (CF=12 dB)", f"{sqnr_24_full:.4f} vs {sqnr_24_eff:.4f} dB"))
            print(format_trace_step(3, "4倍功率 (10*log10 4) vs 4倍幅值 (20*log10 4)", f"+{p4:.4f} dB vs +{a4:.4f} dB"))
    return {
        "sqnr_12bit_full_db": round(float(sqnr_12_full), 4),
        "sqnr_12bit_eff_db": round(float(sqnr_12_eff), 4),
        "sqnr_24bit_full_db": round(float(sqnr_24_full), 4),
        "sqnr_24bit_eff_db": round(float(sqnr_24_eff), 4),
        "power_4x_db": round(float(p4), 4),
        "amp_4x_db": round(float(a4), 4),
    }


def _run_e00_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-02: Wide-margin logits [4.0, 1.0, 0.0] at T_temp=1.0 vs 2.0 with a float64 shift check and float16 reduction probe."""
    logits = np.array([4.0, 1.0, 0.0], dtype=np.float64)
    p_t1 = stable_softmax(logits, temperature=1.0)
    p_t2 = stable_softmax(logits, temperature=2.0)
    shift_err = max(
        float(np.max(np.abs(p_t1 - stable_softmax(logits + 80.0, temperature=1.0)))),
        float(np.max(np.abs(p_t2 - stable_softmax(logits + 80.0, temperature=2.0)))),
    )
    ce_t1 = cross_entropy(logits, target_index=0)
    ce_t2 = float(-np.log(p_t2[0]))
    ppl_t1 = perplexity(ce_t1)
    ppl_t2 = perplexity(ce_t2)
    ones = np.ones(70000, dtype=np.float16)
    with np.errstate(over="ignore"):
        half_overflow = bool(np.isinf(np.sum(ones, dtype=np.float16)))
    wide_sum = float(np.sum(ones, dtype=np.float32))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "T_temp=1.0 Softmax([4,1,0]) & CE", f"p={np.round(p_t1, 6).tolist()}, CE={ce_t1:.6f} nats"))
            print(format_trace_step(2, "T_temp=2.0 Softmax([4,1,0]) & NLL", f"p={np.round(p_t2, 6).tolist()}, NLL={ce_t2:.6f} nats"))
            print(format_trace_step(3, "float64 max |Softmax(z) - Softmax(z + 80)|", shift_err))
        else:
            print(format_trace_step(1, "T_temp=1.0 稳定 Softmax([4,1,0]) 与交叉熵", f"p={np.round(p_t1, 6).tolist()}, CE={ce_t1:.6f} nats"))
            print(format_trace_step(2, "T_temp=2.0 高温蒸馏概率与负对数似然", f"p={np.round(p_t2, 6).tolist()}, NLL={ce_t2:.6f} nats"))
            print(format_trace_step(3, "平移 +80 后的 float64 最大绝对误差", shift_err))
        print(format_trace_step(4, "PPL (T=1, T=2)", [round(ppl_t1, 6), round(ppl_t2, 6)]))
        print(format_trace_step(5, "sum(70000 × 1)", f"fp16 overflow={half_overflow}, fp32={wide_sum:g}"))
    return {
        "ppl_t2": round(float(ppl_t2), 6),
        "fp16_sum_overflow": half_overflow,
        "fp32_sum": wide_sum,
        "probs_t1": [round(float(x), 6) for x in p_t1],
        "probs_t2": [round(float(x), 6) for x in p_t2],
        "ce_t1_nats": round(float(ce_t1), 6),
        "ce_t2_nats": round(float(ce_t2), 6),
        "ppl_t1": round(float(ppl_t1), 6),
        "shift_err": shift_err,
    }


def _run_e00_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-03: KL divergence asymmetry on p=[0.90, 0.10] vs q=[0.50, 0.50]."""
    p = np.array([0.90, 0.10], dtype=np.float64)
    q = np.array([0.50, 0.50], dtype=np.float64)
    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Forward KL D_KL(p || q) (mean-seeking)", round(kl_pq, 6), unit="nats"))
            print(format_trace_step(2, "Reverse KL D_KL(q || p) (mode-seeking)", round(kl_qp, 6), unit="nats"))
        else:
            print(format_trace_step(1, "前向 KL D_KL(p || q)", round(kl_pq, 6), unit="nats"))
            print(format_trace_step(2, "反向 KL D_KL(q || p)", round(kl_qp, 6), unit="nats"))
    return {
        "kl_pq": round(float(kl_pq), 6),
        "kl_qp": round(float(kl_qp), 6),
    }


def _run_e00_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-04: Periodic Hann STFT/WOLA at hop=160 (NOLA) vs hop=400 (NOLA breakdown)."""
    sig = _make_ch00_demo_signal()
    spec_160 = stft_1d(sig, n_fft=400, hop_length=160)
    rec_160 = istft_1d(spec_160, hop_length=160, length=sig.size)
    interior_err = float(np.max(np.abs(sig[400:-400] - rec_160[400:-400])))

    spec_400 = stft_1d(sig[:1600], n_fft=400, hop_length=400)
    rec_400 = istft_1d(spec_400, hop_length=400, length=1600)
    zero_overlap_err = float(np.max(np.abs(sig[400:1200] - rec_400[400:1200])))

    def interior_envelope(n_frames: int, hop: int) -> np.ndarray:
        win2 = hann_window(400, periodic=True) ** 2
        sums = np.zeros((n_frames - 1) * hop + 400)
        for start in range(0, n_frames * hop, hop):
            sums[start:start + 400] += win2
        return sums[400:-400]

    w160 = interior_envelope(spec_160.shape[1], 160)
    w400 = interior_envelope(spec_400.shape[1], 400)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "hop=160 (60% overlap, NOLA W_2>0) interior max error", interior_err))
            print(format_trace_step(2, "hop=400 (0% overlap, NOLA violated at seam) max error", round(zero_overlap_err, 6)))
        else:
            print(format_trace_step(1, "hop=160 (60% 重叠满足 NOLA) 内部最大重建误差", interior_err))
            print(format_trace_step(2, "hop=400 (零重叠违背 NOLA) 帧接缝最大误差", round(zero_overlap_err, 6)))
        print(format_trace_step(3, "min W2 (H=160, H=400)", [float(w160.min()), float(w400.min())]))
    return {
        "min_w2_h160": float(w160.min()),
        "max_w2_h160": float(w160.max()),
        "min_w2_h400": float(w400.min()),
        "spec_shape": list(spec_160.shape),
        "interior_max_err": interior_err,
        "zero_overlap_max_err": round(zero_overlap_err, 6),
    }


def _run_e00_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-05: 128-band Log-Mel frequency compression & 100 Hz frame-rate conservation."""
    sig = _make_ch00_demo_signal()
    mel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=128)
    comp_ratio = 201.0 / 128.0
    if trace:
        if lang == "en":
            print(format_trace_step(1, "201 rfft bins -> 128 Mel bands", f"shape={mel.shape}, ratio={comp_ratio:.4f}x"))
            print(format_trace_step(2, "Temporal frame rate preserved", 100.0, unit="Hz"))
        else:
            print(format_trace_step(1, "201 线性频点投影至 128 梅尔频带", f"shape={mel.shape}, 压缩比={comp_ratio:.4f}x"))
            print(format_trace_step(2, "时间帧率严格守恒 (16000 / 160)", 100.0, unit="Hz"))
    return {
        "mel_shape": list(mel.shape),
        "freq_compression_ratio": round(comp_ratio, 4),
        "frame_rate_hz": 100.0,
    }


def _run_e00_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-06: DAC 44.1 kHz 5-stage downsampling backbone (S_5=512, 86.1328 Hz, R_5=1104 / 25.034 ms)."""
    dac_layers = [(7, 1, 1), (4, 2, 1), (8, 4, 1), (16, 8, 1), (16, 8, 1)]
    stride, rf = conv1d_receptive_field(dac_layers)
    rate_hz = 44100.0 / stride
    rf_ms = rf / 44.1
    if trace:
        cum_s, cur_rf = 1, 1
        for i, (k, s, d) in enumerate(dac_layers, start=1):
            cur_rf = cur_rf + (k - 1) * d * cum_s
            cum_s *= s
            lbl = f"DAC Stage {i} (k={k}, s={s})" if lang == "en" else f"DAC 第 {i} 级 (k={k}, s={s})"
            print(format_trace_step(i, lbl, f"cum_stride={cum_s}, RF={cur_rf} samples ({cur_rf / 44.1:.2f} ms)"))
    return {
        "cum_stride_samples": stride,
        "receptive_field_samples": rf,
        "frame_rate_hz": round(rate_hz, 4),
        "receptive_field_ms": round(rf_ms, 4),
    }


def _run_e00_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-07: Mimi 25 Hz 10-layer SEANet pre-attention RF (4280 samples = 178.3333 ms) + post-attn s=2 -> 1920."""
    mimi_seanet_10l = [
        (7, 1, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (12, 6, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ]
    seanet_stride, m_rf = conv1d_receptive_field(mimi_seanet_10l)
    m_stride = seanet_stride * 2
    if trace:
        cum_s, cur_rf = 1, 1
        for i, (k, s, d) in enumerate(mimi_seanet_10l, start=1):
            cur_rf = cur_rf + (k - 1) * d * cum_s
            cum_s *= s
            lbl = f"SEANet L{i} (k={k}, s={s})" if lang == "en" else f"SEANet 第 {i} 层 (k={k}, s={s})"
            print(format_trace_step(i, lbl, f"cum_stride={cum_s}, pre-attn RF={cur_rf} samples ({cur_rf / 24.0:.2f} ms)"))
        tail_lbl = "8L 10s Causal Attn + Post-Conv (4,2,1)" if lang == "en" else "8层10s因果注意力 + 末端下采样 (4,2,1)"
        print(format_trace_step(len(mimi_seanet_10l) + 1, tail_lbl, f"total_stride={m_stride} (12.5 Hz, 80.00 ms hop)"))
    return {
        "mimi_seanet_stride": seanet_stride,
        "mimi_stride": m_stride,
        "mimi_hz": 24000.0 / m_stride,
        "mimi_rf_samples": m_rf,
        "mimi_rf_ms": round(m_rf / 24.0, 4),
    }


def _run_e00_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-08: Asymmetric 2x2 Causal Scaled Dot-Product Attention & 1D RoPE relative shift invariance."""
    q_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    k_mat = np.eye(2, dtype=np.float64)
    v_mat = np.array([[4.0, 0.0], [0.0, 8.0]], dtype=np.float64)
    attn_out, attn_w = scaled_dot_product_attention(q_mat, k_mat, v_mat, causal=True)

    a = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    b = np.array([0.5, -1.5, 2.0, 1.0], dtype=np.float64)
    dot_0_3 = float(np.dot(rope_1d(a, 0), rope_1d(b, 3)))
    dot_7_10 = float(np.dot(rope_1d(a, 7), rope_1d(b, 10)))
    rope_shift_err = abs(dot_0_3 - dot_7_10)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Causal attention weights A", np.round(attn_w, 6)))
            print(format_trace_step(2, "Output matrix A @ V", np.round(attn_out, 4)))
            print(format_trace_step(3, "1D RoPE <R(0)a,R(3)b> vs <R(7)a,R(10)b>", f"{dot_0_3:.12f} (err={rope_shift_err:.2e})"))
        else:
            print(format_trace_step(1, "因果注意力权重 A（上三角严格归零）", np.round(attn_w, 6)))
            print(format_trace_step(2, "注意力输出 A @ V", np.round(attn_out, 4)))
            print(format_trace_step(3, "1D RoPE 相对位移不变性 (0,3) vs (7,10)", f"{dot_0_3:.12f} (误差={rope_shift_err:.2e})"))
    return {
        "w00": round(float(attn_w[0, 0]), 6),
        "w01_masked": round(float(attn_w[0, 1]), 6),
        "w10": round(float(attn_w[1, 0]), 6),
        "w11": round(float(attn_w[1, 1]), 6),
        "out1": [round(float(x), 4) for x in attn_out[1]],
        "rope_dot": round(dot_0_3, 12),
        "rope_shift_err": rope_shift_err,
    }


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E00-01",
        tier=1,
        title_zh="宽动态语音 12/24-bit PCM 有效信噪比与分贝换算",
        title_en="12/24-Bit PCM Effective Speech SQNR and Power vs. Amplitude dB",
        equations=("Eq. 0-2", "Eq. 0-3"),
        epistemic="exact",
        fn=_run_e00_01,
        section="§0.1.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="调整语音峰均比参数 cf_db（如从 12.0 改为 15.0 dB），观察有效信噪比下降幅度。",
        try_it_en="Raise crest factor parameter cf_db from 12.0 to 15.0 dB and observe the effective SQNR drop.",
    ),
    ExerciseSpec(
        id="E00-02",
        tier=1,
        title_zh="大边距 logits 常温与高温蒸馏稳定 Softmax 及 fp16 防溢出",
        title_en="Wide-Margin Stable Softmax Under T_temp=1 vs. 2 & fp16 Shift Shield",
        equations=("Eq. 0-5", "Eq. 0-6"),
        epistemic="exact",
        fn=_run_e00_02,
        section="§0.1.3–0.1.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将温度 T_temp 调至 0.5，观察主类概率如何逼近 1.0。",
        try_it_en="Lower T_temp to 0.5 to watch top-class probability approach 1.0.",
    ),
    ExerciseSpec(
        id="E00-03",
        tier=1,
        title_zh="尖锐分布下前向与反向 KL 散度的不对称性",
        title_en="Asymmetry of Forward vs. Reverse KL on Peaked Distributions",
        equations=("Eq. 0-6",),
        epistemic="exact",
        fn=_run_e00_03,
        section="§0.1.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 p 改为 [0.99, 0.01]，对比前向与反向 KL 的发散速度。",
        try_it_en="Sharpen p to [0.99, 0.01] and compare forward vs. reverse KL growth.",
    ),
    ExerciseSpec(
        id="E00-04",
        tier=2,
        title_zh="周期 Hann 窗 WOLA 60% 重叠（NOLA）与零重叠破裂对比",
        title_en="Periodic Hann WOLA at 60% Overlap (NOLA) vs. Zero-Overlap Breakdown",
        equations=("Eq. 0-7", "Eq. 0-8"),
        epistemic="exact",
        fn=_run_e00_04,
        section="§0.2.1",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="对比 hop_good=100 (75% 重叠常数 COLA) 与默认 hop_good=160 (60% NOLA) 的重建精度。",
        try_it_en="Compare hop_good=100 (75% constant COLA) vs. default hop_good=160 (60% NOLA).",
    ),
    ExerciseSpec(
        id="E00-05",
        tier=1,
        title_zh="128 维对数梅尔投影频域压缩比与时间帧率守恒",
        title_en="128-Band Log-Mel Frequency Compression & Frame-Rate Conservation",
        equations=("Eq. 0-9",),
        epistemic="exact",
        fn=_run_e00_05,
        section="§0.2.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="切换 n_mels=80 与 128，验证时间轴帧数与 100 Hz 帧率完全不变。",
        try_it_en="Toggle n_mels between 80 and 128 and verify 100 Hz frame count stays fixed.",
    ),
    ExerciseSpec(
        id="E00-06",
        tier=2,
        title_zh="DAC 44.1 kHz 五级步长骨架帧率与感受野递推",
        title_en="DAC 44.1 kHz 5-Stage Strided Backbone Rate & Receptive Field",
        equations=("Eq. 0-10",),
        epistemic="exact",
        fn=_run_e00_06,
        section="§0.2.3",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把末级步长从 8 改为 5，观察总步长与潜帧率变化。",
        try_it_en="Change stage-5 stride from 8 to 5 and inspect total stride and latent frame rate.",
    ),
    ExerciseSpec(
        id="E00-07",
        tier=2,
        title_zh="Mimi 25 Hz 十层 SEANet 真实感受野与 12.5 Hz 总下采样链",
        title_en="Mimi 25 Hz 10-Layer Pre-Attention SEANet RF & 12.5 Hz Total Stride",
        equations=("Eq. 0-10",),
        epistemic="exact",
        fn=_run_e00_07,
        section="§0.2.3",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="对比计入与漏掉 5 个步长为 1 的 k=3 卷积层（4 个残差层 + 1 个尾层）时纯卷积感受野的显著差异。",
        try_it_en="Compare pre-attention RF with vs. without the five unit-stride k=3 conv layers (four residual + one tail).",
    ),
    ExerciseSpec(
        id="E00-08",
        tier=2,
        title_zh="非对称 2x2 因果缩放点积注意力与 1D RoPE 相对位移不变性",
        title_en="Asymmetric 2x2 Causal Attention & 1D RoPE Relative Shift Invariance",
        equations=("Eq. 0-11", "Eq. 0-12"),
        epistemic="exact",
        fn=_run_e00_08,
        section="§0.2.4–0.2.5",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 causal=False 改为双向注意力，观察位置 0 如何泄漏读取位置 1 的值。",
        try_it_en="Set causal=False to watch row 0 leak future value 8.0 from position 1.",
    ),
)

CLI = ChapterCLI(
    chapter_id="ch00",
    title_zh="第 0 章 · 全书数学、信号与深度学习预备（关卡 1A–1B 零 GPU 实验台）",
    title_en="Chapter 0: Math, Signal & Deep Learning Foundations (Gates 1A–1B Lab)",
    specs=EXERCISE_SPECS,
)


def run_all_exercises() -> dict[str, Any]:
    """Programmatic runner returning all 8 deterministic exercise outputs."""
    return CLI.run_all()


def main(argv: Sequence[str] | None = None) -> int:
    return CLI.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
