"""Chapter 0 runnable exercises E00-01 through E00-16 (Gates 1A, 1B, and 2 only).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch00.chapter00_exercises
"""
from __future__ import annotations

import math
import numpy as np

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


def run_all_exercises() -> dict[str, dict]:
    """Run E00-01..E00-16 deterministically on CPU and return verified numerical summaries."""
    out: dict[str, dict] = {}

    # E00-01: PCM SQNR (8-bit vs 16-bit) & dB power vs amplitude
    out["E00-01"] = {
        "sqnr_8bit_db": round(pcm_sqnr_db(8), 4),
        "sqnr_16bit_db": round(pcm_sqnr_db(16), 4),
        "power_2x_db": round(power_db(2.0), 4),
        "amp_2x_db": round(amp_db(2.0), 4),
    }

    # E00-02: Stable Softmax shift invariance & Cross-Entropy / PPL
    logits = np.array([2.0, 1.0, 0.0])
    probs = stable_softmax(logits)
    probs_shifted = stable_softmax(logits + 1000.0)
    ce = cross_entropy(logits, target_index=0)
    out["E00-02"] = {
        "p0": round(float(probs[0]), 6),
        "shift_err": float(np.max(np.abs(probs - probs_shifted))),
        "ce_nats": round(ce, 6),
        "ppl": round(perplexity(ce), 6),
    }

    # E00-03: KL divergence asymmetry D_KL(p||q) != D_KL(q||p)
    p = np.array([0.8, 0.2])
    q = np.array([0.5, 0.5])
    out["E00-03"] = {
        "kl_pq": round(kl_divergence(p, q), 6),
        "kl_qp": round(kl_divergence(q, p), 6),
    }

    # E00-04: STFT -> iSTFT Hann COLA perfect reconstruction on interior window
    # Use 1680 samples = 400 + 8 * 160 so frame tiling matches signal length exactly
    t = np.arange(1680, dtype=np.float64) / 16000.0
    sig = np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.cos(2.0 * np.pi * 1000.0 * t)
    spec = stft_1d(sig, n_fft=400, hop_length=160)
    rec = istft_1d(spec, hop_length=160, length=sig.size)
    interior_err = float(np.max(np.abs(sig[400:-400] - rec[400:-400])))
    out["E00-04"] = {"spec_shape": list(spec.shape), "interior_max_err": interior_err}

    # E00-05: Log-Mel spectrogram rate & shape (16 kHz, 10 ms hop -> 100 Hz)
    mel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)
    out["E00-05"] = {"mel_shape": list(mel.shape), "frame_rate_hz": 100.0}

    # E00-06: wav2vec 2.0 7-layer CNN receptive field (stride=320 / 20ms, RF=400 / 25ms)
    w2v_layers = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
    stride, rf = conv1d_receptive_field(w2v_layers)
    out["E00-06"] = {"cum_stride_samples": stride, "receptive_field_samples": rf, "frame_rate_hz": 16000.0 / stride}

    # E00-07: Mimi SEANet downsampling stride chain (4,5,6,8) + stride-2 = 1920x (24kHz -> 12.5Hz)
    mimi_layers = [(8, 4, 1), (10, 5, 1), (12, 6, 1), (16, 8, 1), (4, 2, 1)]
    m_stride, m_rf = conv1d_receptive_field(mimi_layers)
    out["E00-07"] = {"mimi_stride": m_stride, "mimi_hz": 24000.0 / m_stride, "mimi_rf_samples": m_rf}

    # E00-08: 2x2 Causal Self-Attention vs Cross-Attention
    q_mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    k_mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    v_mat = np.array([[10.0, 0.0], [0.0, 20.0]])
    attn_out, attn_w = scaled_dot_product_attention(q_mat, k_mat, v_mat, causal=True)
    out["E00-08"] = {"w00": round(float(attn_w[0, 0]), 6), "w01_masked": round(float(attn_w[0, 1]), 6), "out0_x": round(float(attn_out[0, 0]), 4)}

    # E00-09: Grouped-Query Attention (H_q=4, H_kv=2) & KV Cache VRAM bytes
    q_gqa = np.ones((4, 3, 2), dtype=np.float64)
    k_gqa = np.ones((2, 3, 2), dtype=np.float64)
    v_gqa = np.stack([np.full((3, 2), 1.0), np.full((3, 2), 5.0)], axis=0)
    gqa_out = gqa_attention(q_gqa, k_gqa, v_gqa, causal=True)
    kv_mib = kv_cache_bytes(n_layers=32, n_kv_heads=8, head_dim=128, seq_len=4096, bytes_per_elem=2) / (1024 ** 2)
    out["E00-09"] = {"head0_val": round(float(gqa_out[0, 0, 0]), 4), "head2_val": round(float(gqa_out[2, 0, 0]), 4), "kv_mib": round(kv_mib, 2)}

    # E00-10: 1D RoPE inner-product relative shift invariance + 3D TMRoPE 40ms clock
    a = np.array([1.0, 2.0, -1.0, 0.5])
    b = np.array([0.5, -1.5, 2.0, 1.0])
    dot_0_3 = float(np.dot(rope_1d(a, 0), rope_1d(b, 3)))
    dot_7_10 = float(np.dot(rope_1d(a, 7), rope_1d(b, 10)))
    aud_t, vid_t = tmrope_3d_position_ids(audio_seconds=2.0, audio_hz=25.0, video_fps=2.0, tick_ms=40.0)
    out["E00-10"] = {"rope_shift_err": abs(dot_0_3 - dot_7_10), "aud_ticks": int(aud_t.size), "vid_ticks": vid_t.tolist()}

    # E00-11: 2-stage RVQ residual energy decay (Anchor 0-3)
    z = np.array([[1.2, -0.8], [-0.9, 1.1]])
    cb1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
    cb2 = np.array([[0.2, 0.2], [0.1, 0.1]])
    idx, rec_z = rvq_encode_decode(z, [cb1, cb2])
    out["E00-11"] = {"indices": idx.tolist(), "mse_after_q2": round(float(np.mean((z - rec_z) ** 2)), 6)}

    # E00-12: FSQ codebook size & zero-collision indexing (S3Tokenizer [3]*8 = 6561; NeuCodec [4]*8 = 65536)
    tok_ids, _ = fsq_quantize(np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]), levels=[3, 3, 3])
    neucodec_levels = [4] * 8
    neucodec_ids, _ = fsq_quantize(np.array([[-5.0] * 8, [5.0] * 8]), levels=neucodec_levels)
    out["E00-12"] = {
        "s3_vocab": 3 ** 8,
        "neucodec_vocab": int(np.prod(neucodec_levels)),
        "toy_ids": tok_ids.tolist(),
        "neucodec_boundary_ids": neucodec_ids.tolist(),
    }

    # E00-13: 3-frame CTC exact forward DP for target [1] ("a") vs brute-force path sum
    probs_ctc = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]])
    lp_ctc = np.log(probs_ctc)
    dp_prob = math.exp(ctc_forward_logprob(lp_ctc, targets=[1], blank=0))
    # Valid 3-frame paths collapsing to [1]: (1,0,0),(0,1,0),(0,0,1),(1,1,0),(0,1,1),(1,1,1) (excludes (0,0,0) and (1,0,1))
    brute_prob = 1.0 - (0.5 * 0.4 * 0.7) - (0.5 * 0.4 * 0.3)
    out["E00-13"] = {"ctc_dp_prob": round(dp_prob, 6), "ctc_brute_prob": round(brute_prob, 6), "err": abs(dp_prob - brute_prob)}

    # E00-14: MusicGen Delay Pattern grid (T=4, Q=4 -> 7 steps)
    grid = delay_pattern_schedule(n_steps=4, n_codebooks=4)
    out["E00-14"] = {"grid_shape": list(grid.shape), "step0": grid[0].tolist(), "step3": grid[3].tolist()}

    # E00-15: OT-CFM 1D Euler exactness & CFG scale boundary (w=1 recovers v_cond)
    traj = ot_cfm_euler_1d(x0=-1.0, x1=3.0, n_steps=4)
    v_cfg1 = cfg_velocity(np.array([2.0]), np.array([0.5]), w_cfg=1.0)
    v_cfg3 = cfg_velocity(np.array([2.0]), np.array([0.5]), w_cfg=3.0)
    out["E00-15"] = {"euler_end": round(float(traj[-1]), 6), "cfg_w1": round(float(v_cfg1[0]), 4), "cfg_w3": round(float(v_cfg3[0]), 4)}

    # E00-16: Pure Gate-2 Capstone (Log-Mel -> RVQ -> Delay Grid -> Causal KV Cache Bytes)
    mel_cap = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=16)
    n_t = mel_cap.shape[1]
    cap_grid = delay_pattern_schedule(n_steps=n_t, n_codebooks=4)
    cap_kv = kv_cache_bytes(n_layers=12, n_kv_heads=4, head_dim=64, seq_len=cap_grid.shape[0], bytes_per_elem=2)
    out["E00-16"] = {"mel_frames": n_t, "delayed_steps": int(cap_grid.shape[0]), "kv_bytes": cap_kv}

    return out


def main() -> int:
    results = run_all_exercises()
    print("=== 第 0 章 16 道零 GPU 数学基础练习（E00-01 ～ E00-16）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
