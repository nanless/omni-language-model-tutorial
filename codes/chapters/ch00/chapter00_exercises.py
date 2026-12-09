"""Chapter 0 runnable exercises E00-01 through E00-16 (Gates 1A, 1B, and 2 only).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-01 --trace
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises --json
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch00.core.math_foundations import (
    amp_db,
    cfg_velocity,
    conv1d_receptive_field,
    cross_entropy,
    ctc_forward_logprob,
    delay_pattern_schedule,
    fsq_quantize,
    gqa_attention,
    istft_1d,
    kl_divergence,
    kv_cache_bytes,
    log_mel_spectrogram,
    ot_cfm_euler_1d,
    pcm_sqnr_db,
    perplexity,
    power_db,
    rope_1d,
    rvq_encode_decode,
    scaled_dot_product_attention,
    stable_softmax,
    stft_1d,
    tmrope_3d_position_ids,
)


def _make_ch00_demo_signal() -> np.ndarray:
    """Deterministic 1680-sample (400 + 8*160) 16 kHz two-tone test waveform."""
    t = np.arange(1680, dtype=np.float64) / 16000.0
    return np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.cos(2.0 * np.pi * 1000.0 * t)


# ---------------------------------------------------------------------------
# Standalone per-exercise runners (E00-01 .. E00-16)
# ---------------------------------------------------------------------------


def _run_e00_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-01: PCM SQNR (8-bit vs 16-bit) & dB power vs amplitude."""
    sqnr_8 = pcm_sqnr_db(8)
    sqnr_16 = pcm_sqnr_db(16)
    p2 = power_db(2.0)
    a2 = amp_db(2.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "8-bit PCM SQNR = 6.0206*8 + 1.7609", round(sqnr_8, 4), unit="dB"))
            print(format_trace_step(2, "16-bit PCM SQNR = 6.0206*16 + 1.7609", round(sqnr_16, 4), unit="dB"))
            print(format_trace_step(3, "2x power ratio (10*log10(2)) vs 2x amplitude (20*log10(2))", f"{p2:.4f} dB vs {a2:.4f} dB"))
        else:
            print(format_trace_step(1, "8-bit 均匀 PCM 理论信噪比 (6.0206*8 + 1.7609)", round(sqnr_8, 4), unit="dB"))
            print(format_trace_step(2, "16-bit 均匀 PCM 理论信噪比 (6.0206*16 + 1.7609)", round(sqnr_16, 4), unit="dB"))
            print(format_trace_step(3, "2倍功率 (10*log10 2) vs 2倍幅值 (20*log10 2)", f"{p2:.4f} dB vs {a2:.4f} dB"))
    return {
        "sqnr_8bit_db": round(sqnr_8, 4),
        "sqnr_16bit_db": round(sqnr_16, 4),
        "power_2x_db": round(p2, 4),
        "amp_2x_db": round(a2, 4),
    }


def _run_e00_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-02: Stable Softmax shift invariance & Cross-Entropy / PPL."""
    logits = np.array([2.0, 1.0, 0.0])
    probs = stable_softmax(logits)
    probs_shifted = stable_softmax(logits + 1000.0)
    shift_err = float(np.max(np.abs(probs - probs_shifted)))
    ce = cross_entropy(logits, target_index=0)
    ppl = perplexity(ce)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Raw logits z", logits))
            print(format_trace_step(2, "Softmax(z)", np.round(probs, 6)))
            print(format_trace_step(3, "Max |Softmax(z) - Softmax(z + 1000)|", shift_err))
            print(format_trace_step(4, "Cross-entropy (target=0) & perplexity", f"CE={ce:.6f} nats, PPL={ppl:.6f}"))
        else:
            print(format_trace_step(1, "原始对数几率 logits z", logits))
            print(format_trace_step(2, "稳定 Softmax(z)", np.round(probs, 6)))
            print(format_trace_step(3, "平移 +1000 最大绝对误差", shift_err))
            print(format_trace_step(4, "交叉熵 (目标索引 0) 与困惑度", f"CE={ce:.6f} nats, PPL={ppl:.6f}"))
    return {
        "p0": round(float(probs[0]), 6),
        "shift_err": shift_err,
        "ce_nats": round(ce, 6),
        "ppl": round(ppl, 6),
    }


def _run_e00_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-03: KL divergence asymmetry D_KL(p||q) != D_KL(q||p)."""
    p = np.array([0.8, 0.2])
    q = np.array([0.5, 0.5])
    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Distributions p and q", f"p={p.tolist()}, q={q.tolist()}"))
            print(format_trace_step(2, "Forward KL D_KL(p || q) (mean-seeking)", round(kl_pq, 6), unit="nats"))
            print(format_trace_step(3, "Reverse KL D_KL(q || p) (mode-seeking)", round(kl_qp, 6), unit="nats"))
        else:
            print(format_trace_step(1, "双分布输入", f"p={p.tolist()}, q={q.tolist()}"))
            print(format_trace_step(2, "前向 KL D_KL(p || q)", round(kl_pq, 6), unit="nats"))
            print(format_trace_step(3, "反向 KL D_KL(q || p)", round(kl_qp, 6), unit="nats"))
    return {
        "kl_pq": round(kl_pq, 6),
        "kl_qp": round(kl_qp, 6),
    }


def _run_e00_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-04: STFT -> iSTFT Hann COLA perfect reconstruction on interior window."""
    sig = _make_ch00_demo_signal()
    spec = stft_1d(sig, n_fft=400, hop_length=160)
    rec = istft_1d(spec, hop_length=160, length=sig.size)
    interior_err = float(np.max(np.abs(sig[400:-400] - rec[400:-400])))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Input 16 kHz signal (440 Hz + 1 kHz)", sig))
            print(format_trace_step(2, "Complex Hann STFT (n_fft=400, hop=160)", f"shape={spec.shape}", shape=spec.shape))
            print(format_trace_step(3, "WOLA iSTFT interior max |x - x_hat| on [400:-400]", interior_err))
        else:
            print(format_trace_step(1, "输入 16 kHz 双频波形 (440 Hz + 1 kHz)", sig))
            print(format_trace_step(2, "Hann 窗复谱 STFT (n_fft=400, hop=160)", f"shape={spec.shape}", shape=spec.shape))
            print(format_trace_step(3, "WOLA 逆变换内部区 [400:-400] 最大误差", interior_err))
    return {"spec_shape": list(spec.shape), "interior_max_err": interior_err}


def _run_e00_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-05: Log-Mel spectrogram rate & shape (16 kHz, 10 ms hop -> 100 Hz)."""
    sig = _make_ch00_demo_signal()
    mel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Power STFT bins (201) projected via 80x201 HTK Mel matrix", mel))
            print(format_trace_step(2, "Frame rate preserved: 16000 / 160", 100.0, unit="Hz"))
        else:
            print(format_trace_step(1, "201 线性频点经 80x201 梅尔矩阵投影后的对数梅尔谱", mel))
            print(format_trace_step(2, "时间帧率保持不变: 16000 / 160", 100.0, unit="Hz"))
    return {"mel_shape": list(mel.shape), "frame_rate_hz": 100.0}


def _run_e00_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-06: wav2vec 2.0 7-layer CNN receptive field (stride=320 / 20ms, RF=400 / 25ms)."""
    w2v_layers = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
    stride, rf = conv1d_receptive_field(w2v_layers)
    if trace:
        cum_s, cur_rf = 1, 1
        for i, (k, s, d) in enumerate(w2v_layers, start=1):
            cur_rf = cur_rf + (k - 1) * d * cum_s
            cum_s *= s
            lbl = f"Layer {i} (k={k}, s={s}, d={d})" if lang == "en" else f"第 {i} 层 (k={k}, s={s}, d={d})"
            print(format_trace_step(i, lbl, f"cum_stride={cum_s}, RF={cur_rf} samples ({cur_rf / 16.0:.2f} ms)"))
    return {"cum_stride_samples": stride, "receptive_field_samples": rf, "frame_rate_hz": 16000.0 / stride}


def _run_e00_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-07: Mimi 25 Hz 10-layer SEANet pre-attention RF (4280 samples = 178.33 ms) + post-attn s=2 -> 1920x (12.5 Hz)."""
    mimi_seanet_10l = [
        (7, 1, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (12, 6, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ]
    seanet_stride, m_rf = conv1d_receptive_field(mimi_seanet_10l)
    m_stride = seanet_stride * 2  # post-Transformer (4, 2, 1) causal conv -> 12.5 Hz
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
    """E00-08: 2x2 Causal Self-Attention vs Cross-Attention."""
    q_mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    k_mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    v_mat = np.array([[10.0, 0.0], [0.0, 20.0]])
    attn_out, attn_w = scaled_dot_product_attention(q_mat, k_mat, v_mat, causal=True)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Causal attention weights W (upper triangle strictly 0)", np.round(attn_w, 6)))
            print(format_trace_step(2, "Output matrix W @ V", np.round(attn_out, 4)))
        else:
            print(format_trace_step(1, "因果注意力权重 W（上三角严格归零）", np.round(attn_w, 6)))
            print(format_trace_step(2, "注意力输出 W @ V", np.round(attn_out, 4)))
    return {
        "w00": round(float(attn_w[0, 0]), 6),
        "w01_masked": round(float(attn_w[0, 1]), 6),
        "out0_x": round(float(attn_out[0, 0]), 4),
    }


def _run_e00_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-09: Grouped-Query Attention (H_q=4, H_kv=2) & KV Cache VRAM bytes."""
    q_gqa = np.ones((4, 3, 2), dtype=np.float64)
    k_gqa = np.ones((2, 3, 2), dtype=np.float64)
    v_gqa = np.stack([np.full((3, 2), 1.0), np.full((3, 2), 5.0)], axis=0)
    gqa_out = gqa_attention(q_gqa, k_gqa, v_gqa, causal=True)
    kv_bytes = kv_cache_bytes(n_layers=32, n_kv_heads=8, head_dim=128, seq_len=4096, bytes_per_elem=2)
    kv_mib = kv_bytes / (1024 ** 2)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "GQA output shape (H_q=4, T=3, d_v=2)", f"head0={gqa_out[0, 0, 0]:.1f}, head2={gqa_out[2, 0, 0]:.1f}", shape=gqa_out.shape))
            print(format_trace_step(2, "32L/8KV/128d/4096S BF16 KV cache", f"{kv_bytes:,} bytes = {kv_mib:.2f} MiB"))
        else:
            print(format_trace_step(1, "GQA 输出 (H_q=4 映射至 H_kv=2)", f"head0={gqa_out[0, 0, 0]:.1f}, head2={gqa_out[2, 0, 0]:.1f}", shape=gqa_out.shape))
            print(format_trace_step(2, "32层/8KV头/128维/4096步 BF16 KV 显存", f"{kv_bytes:,} bytes = {kv_mib:.2f} MiB"))
    return {
        "head0_val": round(float(gqa_out[0, 0, 0]), 4),
        "head2_val": round(float(gqa_out[2, 0, 0]), 4),
        "kv_mib": round(kv_mib, 2),
    }


def _run_e00_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-10: 1D RoPE inner-product relative shift invariance + 3D TMRoPE 40ms clock."""
    a = np.array([1.0, 2.0, -1.0, 0.5])
    b = np.array([0.5, -1.5, 2.0, 1.0])
    dot_0_3 = float(np.dot(rope_1d(a, 0), rope_1d(b, 3)))
    dot_7_10 = float(np.dot(rope_1d(a, 7), rope_1d(b, 10)))
    shift_err = abs(dot_0_3 - dot_7_10)
    aud_t, vid_t = tmrope_3d_position_ids(audio_seconds=2.0, audio_hz=25.0, video_fps=2.0, tick_ms=40.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "1D RoPE <R(0)a, R(3)b> vs <R(7)a, R(10)b>", f"{dot_0_3:.12f} vs {dot_7_10:.12f} (err={shift_err:.2e})"))
            print(format_trace_step(2, "3D TMRoPE 2.0 s @ 40 ms tick", f"audio ticks={aud_t.size} (0..{aud_t[-1]}), video ticks={vid_t.tolist()}"))
        else:
            print(format_trace_step(1, "1D RoPE 相对位移不变性 <R(0)a,R(3)b> vs <R(7)a,R(10)b>", f"{dot_0_3:.12f} vs {dot_7_10:.12f} (误差={shift_err:.2e})"))
            print(format_trace_step(2, "3D TMRoPE 2.0 s @ 40 ms 时钟刻度", f"音频 {aud_t.size} 帧 (0..{aud_t[-1]}), 视频刻度={vid_t.tolist()}"))
    return {"rope_shift_err": shift_err, "aud_ticks": int(aud_t.size), "vid_ticks": vid_t.tolist()}


def _run_e00_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-11: 2-stage RVQ residual energy decay (Anchor 0-3)."""
    z = np.array([[1.2, -0.8], [-0.9, 1.1]])
    cb1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
    cb2 = np.array([[0.2, 0.2], [0.1, 0.1]])
    idx, rec_z = rvq_encode_decode(z, [cb1, cb2])
    mse_q2 = float(np.mean((z - rec_z) ** 2))
    if trace:
        _, rec_q1 = rvq_encode_decode(z, [cb1])
        mse_q1 = float(np.mean((z - rec_q1) ** 2))
        if lang == "en":
            print(format_trace_step(1, "Stage-1 RVQ MSE", round(mse_q1, 6)))
            print(format_trace_step(2, "Stage-2 RVQ MSE & code indices", f"MSE={mse_q2:.6f}, indices={idx.tolist()}"))
        else:
            print(format_trace_step(1, "第 1 级 RVQ 重建均方误差 MSE", round(mse_q1, 6)))
            print(format_trace_step(2, "第 2 级 RVQ 残差精修后 MSE 与索引", f"MSE={mse_q2:.6f}, indices={idx.tolist()}"))
    return {"indices": idx.tolist(), "mse_after_q2": round(mse_q2, 6)}


def _run_e00_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-12: FSQ codebook size & zero-collision indexing (S3Tokenizer [3]*8 = 6561; NeuCodec [4]*8 = 65536)."""
    tok_ids, _ = fsq_quantize(np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]), levels=[3, 3, 3])
    neucodec_levels = [4] * 8
    neucodec_ids, _ = fsq_quantize(np.array([[-5.0] * 8, [5.0] * 8]), levels=neucodec_levels)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Toy [3,3,3] FSQ IDs for [0,0,0] and [5,5,5]", tok_ids.tolist()))
            print(format_trace_step(2, "S3Tokenizer [3]*8 implicit vocab", 3 ** 8, unit="codes"))
            print(format_trace_step(3, "NeuCodec [4]*8 vocab & extreme boundary IDs", f"V={int(np.prod(neucodec_levels))}, boundary={neucodec_ids.tolist()}"))
        else:
            print(format_trace_step(1, "玩具 [3,3,3] FSQ 对 [0,0,0] 与 [5,5,5] 的混合进制 ID", tok_ids.tolist()))
            print(format_trace_step(2, "S3Tokenizer [3]*8 隐式词表规模", 3 ** 8, unit="codes"))
            print(format_trace_step(3, "NeuCodec [4]*8 隐式词表与两端边界 ID", f"V={int(np.prod(neucodec_levels))}, 边界={neucodec_ids.tolist()}"))
    return {
        "s3_vocab": 3 ** 8,
        "neucodec_vocab": int(np.prod(neucodec_levels)),
        "toy_ids": tok_ids.tolist(),
        "neucodec_boundary_ids": neucodec_ids.tolist(),
    }


def _run_e00_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-13: 3-frame CTC exact forward DP for target [1] ('a') vs brute-force path sum."""
    probs_ctc = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]])
    lp_ctc = np.log(probs_ctc)
    dp_prob = math.exp(ctc_forward_logprob(lp_ctc, targets=[1], blank=0))
    # Valid 3-frame paths collapsing to [1]: (1,0,0),(0,1,0),(0,0,1),(1,1,0),(0,1,1),(1,1,1) (excludes (0,0,0) and (1,0,1))
    brute_prob = 1.0 - (0.5 * 0.4 * 0.7) - (0.5 * 0.4 * 0.3)
    err = abs(dp_prob - brute_prob)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "3-frame probabilities [P(blank), P(a)]", probs_ctc))
            print(format_trace_step(2, "Complement paths excluded: (b,b,b)=0.14 & (a,b,a)=0.06", round(brute_prob, 6)))
            print(format_trace_step(3, "Exact CTC forward DP vs brute force", f"DP={dp_prob:.6f}, err={err:.2e}"))
        else:
            print(format_trace_step(1, "3 帧概率矩阵 [P(blank), P(a)]", probs_ctc))
            print(format_trace_step(2, "补集排除路径: (b,b,b)=0.14 与 (a,b,a)=0.06", round(brute_prob, 6)))
            print(format_trace_step(3, "精确 CTC 前向 DP 对比补集枚举", f"DP={dp_prob:.6f}, 误差={err:.2e}"))
    return {"ctc_dp_prob": round(dp_prob, 6), "ctc_brute_prob": round(brute_prob, 6), "err": err}


def _run_e00_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-14: MusicGen Delay Pattern grid (T=4, Q=4 -> 7 steps)."""
    grid = delay_pattern_schedule(n_steps=4, n_codebooks=4)
    if trace:
        hdr = "  Step | CB0  CB1  CB2  CB3" if lang == "en" else "  步数 | CB0  CB1  CB2  CB3"
        print(hdr)
        print("  " + "-" * 27)
        for s in range(grid.shape[0]):
            cells = " ".join(f" t{v} " if v >= 0 else " -- " for v in grid[s])
            note = "  <-- first complete frame t0 ready" if s == 3 and lang == "en" else ("  <-- 首帧 t0 四码本齐备" if s == 3 else "")
            print(f"   s={s} | {cells}{note}")
    return {"grid_shape": list(grid.shape), "step0": grid[0].tolist(), "step3": grid[3].tolist()}


def _run_e00_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-15: OT-CFM 1D Euler exactness & CFG scale boundary (w=1 recovers v_cond)."""
    traj = ot_cfm_euler_1d(x0=-1.0, x1=3.0, n_steps=4)
    v_cfg1 = cfg_velocity(np.array([2.0]), np.array([0.5]), w_cfg=1.0)
    v_cfg3 = cfg_velocity(np.array([2.0]), np.array([0.5]), w_cfg=3.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "4-step OT-CFM Euler trajectory (-1 -> 3)", np.round(traj, 4)))
            print(format_trace_step(2, "CFG velocity (v_c=2.0, v_u=0.5): w=1 vs w=3", f"w=1 -> {v_cfg1[0]:.4f}, w=3 -> {v_cfg3[0]:.4f}"))
        else:
            print(format_trace_step(1, "4 步 OT-CFM 直线 Euler 轨迹 (-1 -> 3)", np.round(traj, 4)))
            print(format_trace_step(2, "CFG 速度合成 (v_c=2.0, v_u=0.5)", f"w=1 -> {v_cfg1[0]:.4f} (还原条件流), w=3 -> {v_cfg3[0]:.4f} (外推过冲)"))
    return {"euler_end": round(float(traj[-1]), 6), "cfg_w1": round(float(v_cfg1[0]), 4), "cfg_w3": round(float(v_cfg3[0]), 4)}


def _run_e00_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E00-16: Pure Gate-2 Capstone (Log-Mel -> RVQ -> Delay Grid -> Causal KV Cache Bytes)."""
    sig = _make_ch00_demo_signal()
    mel_cap = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=16)
    n_t = mel_cap.shape[1]
    cap_grid = delay_pattern_schedule(n_steps=n_t, n_codebooks=4)
    cap_kv = kv_cache_bytes(n_layers=12, n_kv_heads=4, head_dim=64, seq_len=cap_grid.shape[0], bytes_per_elem=2)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Log-Mel front-end (16 bins)", f"T={n_t} frames", shape=mel_cap.shape))
            print(format_trace_step(2, "4-codebook Delay Pattern grid", f"S={cap_grid.shape[0]} steps (T + Q - 1)", shape=cap_grid.shape))
            print(format_trace_step(3, "12L/4KV/64d BF16 Causal KV Cache", cap_kv, unit="bytes"))
        else:
            print(format_trace_step(1, "对数梅尔前端输出 (16 维)", f"共 {n_t} 帧", shape=mel_cap.shape))
            print(format_trace_step(2, "4 码本延迟网格展开", f"共 {cap_grid.shape[0]} 步 (T + Q - 1)", shape=cap_grid.shape))
            print(format_trace_step(3, "12层/4KV头/64维 BF16 因果 KV 显存", cap_kv, unit="bytes"))
    return {"mel_frames": n_t, "delayed_steps": int(cap_grid.shape[0]), "kv_bytes": cap_kv}


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (aligned 1:1 with Ch 00 §0.6.2 T1-T4 Roadmap)
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E00-01",
        tier=1,
        title_zh="PCM 量化位深、信噪比与分贝换算",
        title_en="PCM Bit-Depth SQNR and Power vs. Amplitude Decibels",
        equations=("Eq. 0-2", "Eq. 0-4"),
        epistemic="exact",
        fn=_run_e00_01,
        section="§0.1.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将位宽改为 4-bit 或 24-bit，核验每增加 1 bit 是否精确带来 +6.0206 dB。",
        try_it_en="Try 4-bit or 24-bit PCM and verify each bit adds exactly +6.0206 dB.",
    ),
    ExerciseSpec(
        id="E00-02",
        tier=1,
        title_zh="数值稳定 Softmax 平移不变性与交叉熵/困惑度",
        title_en="Numerically Stable Softmax Shift Invariance, CE & Perplexity",
        equations=("Eq. 0-6", "Eq. 0-7"),
        epistemic="exact",
        fn=_run_e00_02,
        section="§0.1.3–0.1.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把温度 T 从 1.0 调到 0.2 或 2.0，观察主概率与困惑度 PPL 如何变化。",
        try_it_en="Sweep temperature between 0.2 and 2.0 to watch top probability and PPL change.",
    ),
    ExerciseSpec(
        id="E00-03",
        tier=1,
        title_zh="KL 散度交换方向的不对称性",
        title_en="Asymmetry of Forward vs. Reverse KL Divergence",
        equations=("Eq. 0-7",),
        epistemic="exact",
        fn=_run_e00_03,
        section="§0.1.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把 p 改成更尖锐的 [0.95, 0.05]，观察 D_KL(p||q) 与 D_KL(q||p) 差距如何拉大。",
        try_it_en="Sharpen p to [0.95, 0.05] to see forward vs. reverse KL diverge further.",
    ),
    ExerciseSpec(
        id="E00-04",
        tier=2,
        title_zh="Hann 窗 STFT 与 WOLA 逆变换双精度完美重建",
        title_en="Hann-Windowed STFT and WOLA Machine-Zero Reconstruction",
        equations=("Eq. 0-8", "Eq. 0-9"),
        epistemic="exact",
        fn=_run_e00_04,
        section="§0.2.1",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="对比 hop_length=160 (60% 重叠，满足 NOLA W_2>0) 与 hop_length=400 (零重叠端点触零违背 NOLA)，观察内部重建误差跳变。",
        try_it_en="Compare hop_length=160 (60% overlap, satisfies NOLA W_2>0) vs hop_length=400 (zero-overlap endpoints hit zero, violating NOLA) to observe reconstruction breakdown.",
    ),
    ExerciseSpec(
        id="E00-05",
        tier=1,
        title_zh="80 维对数梅尔谱维数压缩与时间帧率守恒",
        title_en="80-Band Log-Mel Projection & Frame-Rate Conservation",
        equations=("Eq. 0-10",),
        epistemic="exact",
        fn=_run_e00_05,
        section="§0.2.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把 n_mels 改成 128（Whisper v3 规格），确认时间轴帧数与 100 Hz 帧率完全不变。",
        try_it_en="Change n_mels to 128 (Whisper v3) and verify time frames and 100 Hz rate stay identical.",
    ),
    ExerciseSpec(
        id="E00-06",
        tier=2,
        title_zh="wav2vec 2.0 七层卷积步长与感受野递推",
        title_en="wav2vec 2.0 7-Layer CNN Cumulative Stride & Receptive Field",
        equations=("Eq. 0-11",),
        epistemic="exact",
        fn=_run_e00_06,
        section="§0.2.3",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把第 1 层 stride 从 5 改成 4，观察总步长如何从 320 变为 256 (62.5 Hz)。",
        try_it_en="Change layer-1 stride from 5 to 4 and watch frame rate jump from 50 Hz to 62.5 Hz.",
    ),
    ExerciseSpec(
        id="E00-07",
        tier=2,
        title_zh="Mimi 五级步长链压缩 24 kHz 波形至 12.5 Hz",
        title_en="Mimi 5-Stage Stride Chain (24 kHz Waveform to 12.5 Hz)",
        equations=("Eq. 0-11",),
        epistemic="exact",
        fn=_run_e00_07,
        section="§0.2.3",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="拿掉最后一级 (4, 2, 1)，观察帧率如何翻倍回 25 Hz、单帧时长减半至 40 ms。",
        try_it_en="Remove the final (4, 2, 1) stage to see Mimi revert to 25 Hz (40 ms/frame).",
    ),
    ExerciseSpec(
        id="E00-08",
        tier=2,
        title_zh="2x2 因果缩放点积注意力与未来屏蔽",
        title_en="2x2 Causal Scaled Dot-Product Attention & Future Masking",
        equations=("Eq. 0-12",),
        epistemic="exact",
        fn=_run_e00_08,
        section="§0.2.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 causal=False 改为双向注意力，观察位置 0 如何泄露看到位置 1 的值 20.0。",
        try_it_en="Toggle causal=False to observe position 0 leaking future value 20.0 from position 1.",
    ),
    ExerciseSpec(
        id="E00-09",
        tier=2,
        title_zh="分组查询注意力（GQA）与 KV 缓存字节算术",
        title_en="Grouped-Query Attention Head Mapping & KV-Cache Bytes",
        equations=("Eq. 0-12", "Eq. 0-13"),
        epistemic="exact",
        fn=_run_e00_09,
        section="§0.2.4",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 n_kv_heads 从 8 升到 32（标准 MHA），对比 KV 显存暴涨 4 倍至 2048 MiB。",
        try_it_en="Increase n_kv_heads from 8 to 32 (MHA) and watch KV cache quadruple to 2048 MiB.",
    ),
    ExerciseSpec(
        id="E00-10",
        tier=4,
        title_zh="1D RoPE 相对位移不变性与 3D TMRoPE 40 ms 时钟",
        title_en="1D RoPE Relative Shift Invariance & 3D TMRoPE 40 ms Clock",
        equations=("Eq. 0-14", "Eq. 0-15"),
        epistemic="exact",
        fn=_run_e00_10,
        section="§0.2.5",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 video_fps 改为 5.0 fps，观察视频刻度如何在同一 40 ms 时钟轴上对齐音频。",
        try_it_en="Change video_fps to 5.0 fps and check alignment on the shared 40 ms tick axis.",
    ),
    ExerciseSpec(
        id="E00-11",
        tier=3,
        title_zh="两级残差向量量化（RVQ）误差逐级衰减",
        title_en="Two-Stage Residual Vector Quantization (RVQ) Error Decay",
        equations=("Eq. 0-16", "Eq. 0-18"),
        epistemic="exact",
        fn=_run_e00_11,
        section="§0.3.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="对比仅用 1 级码本 cb1 与叠加 cb2 后的残差 MSE 降幅。",
        try_it_en="Compare residual MSE with 1 codebook (cb1) versus both stages (cb1 + cb2).",
    ),
    ExerciseSpec(
        id="E00-12",
        tier=3,
        title_zh="有限标量量化（FSQ）隐式词表与混合进制无碰撞编码",
        title_en="Implicit FSQ Vocabulary Size & Mixed-Radix Coding (S3 & NeuCodec)",
        equations=("Eq. 0-19",),
        epistemic="exact",
        fn=_run_e00_12,
        section="§0.3.3",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="测试 levels=[2]*8（256 码 LFQ），确认两端边界 ID 精确为 [0, 255]。",
        try_it_en="Try levels=[2]*8 (LFQ) and verify boundary IDs hit [0, 255] with zero dead bins.",
    ),
    ExerciseSpec(
        id="E00-13",
        tier=3,
        title_zh="3 帧 CTC 精确前向动态规划与补集枚举核验",
        title_en="3-Frame Exact CTC Forward DP vs. Complement Path Enumeration",
        equations=("Eq. 0-20", "Eq. 0-21"),
        epistemic="exact",
        fn=_run_e00_13,
        section="§0.4.1",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把目标改成 [1, 1]（重复字符需强制经过空白），手算仅存 (1, 0, 1) 一条路径。",
        try_it_en="Change targets to [1, 1] and verify only path (1, 0, 1) survives blank separation.",
    ),
    ExerciseSpec(
        id="E00-14",
        tier=3,
        title_zh="MusicGen 延迟模式调度网格与首帧齐备时刻",
        title_en="MusicGen Delay-Pattern Grid & First-Audio Readiness Step",
        equations=("Eq. 0-22",),
        epistemic="exact",
        fn=_run_e00_14,
        section="§0.4.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将码本数 Q 改为 8，观察首帧 t0 全部齐备为何必须等到第 8 步 (s=7)。",
        try_it_en="Set n_codebooks=8 and watch first-frame completion shift to step s=7 (Q steps).",
    ),
    ExerciseSpec(
        id="E00-15",
        tier=3,
        title_zh="OT-CFM 一维直线 Euler 精确性与 CFG 缩放边界",
        title_en="1D OT-CFM Constant-Velocity Euler Exactness & CFG Scaling",
        equations=("Eq. 0-23", "Eq. 0-25", "Eq. 0-26"),
        epistemic="exact",
        fn=_run_e00_15,
        section="§0.5.1–0.5.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="把 n_steps 减至 1 步，验证直线最优传输路径单步 Euler 仍精确抵达 x1=3.0。",
        try_it_en="Set n_steps=1 and confirm straight OT-CFM lands exactly on x1=3.0 in a single step.",
    ),
    ExerciseSpec(
        id="E00-16",
        tier=4,
        title_zh="关卡 2 综合串联（对数梅尔 → 延迟网格 → 因果 KV 显存）",
        title_en="Gate-2 Capstone (Log-Mel -> Delay Grid -> Causal KV Memory)",
        equations=("Eq. 0-10", "Eq. 0-13", "Eq. 0-22"),
        epistemic="exact",
        fn=_run_e00_16,
        section="§0.6.2",
        kernel="ch00/core/math_foundations.py",
        try_it_zh="将 hop_length 翻倍至 320（50 Hz），观察帧数、延迟步数与 KV 显存同步减半。",
        try_it_en="Double hop_length to 320 (50 Hz) and watch frames, delay steps, and KV bytes halve.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 0 CLI runner."""
    return ChapterCLI(
        chapter_id="ch00",
        title_zh="第 0 章 · 语音与全模态大模型数学基础",
        title_en="Chapter 0: Mathematical & Deep Learning Foundations",
        specs=EXERCISE_SPECS,
    )


def run_all_exercises() -> dict[str, dict]:
    """Run E00-01..E00-16 deterministically on CPU and return verified numerical summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
