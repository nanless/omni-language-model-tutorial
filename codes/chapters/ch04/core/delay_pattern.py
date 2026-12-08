"""Chapter 4 core module 1: Multi-stream autoregressive factorizations & interleaving.

Implements exact pure-NumPy step-count, latency, attention-cost, causality, and
joint log-probability simulators for:
  1. Flatten (raster-order single stream)
  2. Parallel (simultaneous conditionally independent codebooks)
  3. MusicGen generalized Delay Pattern (Delta_q, incl. Moshi acoustic delay tau)
  4. RQ-Transformer (Temporal + Depth hierarchical factorization & Inner Monologue)
  5. Patch Encoder P-frame grouping (e.g., MiMo-Audio P=4, 25 Hz -> 6.25 Hz)
  6. Single-stream speech-text interleaving (GLM-4-Voice 13:26, Step-Audio 2:3)
  7. Unified vocabulary softmax partition competition vs. separate parallel heads
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Internal numerical helpers
# ---------------------------------------------------------------------------

def _stable_log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("logits must contain finite real values")
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def _stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_stable_log_softmax(logits, axis=axis))


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_positive_float(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return val


# ---------------------------------------------------------------------------
# 1. Generalized Delay Pattern & Multi-Stream Schedule Builders
# ---------------------------------------------------------------------------

def make_delay_offsets(
    n_codebooks: int,
    mode: str = "delay",
    acoustic_delay: int = 1,
) -> np.ndarray:
    """Build delay offset vector Delta of shape (Q,) with non-negative integers.

    Modes:
      - "parallel": [0, 0, ..., 0]
      - "delay": MusicGen linear delay [0, 1, 2, ..., Q-1]
      - "moshi_acoustic": [0, tau, tau, ..., tau] (semantic CB0 un-delayed; CB1..Q-1 shifted by tau)
    """
    q = _validate_positive_int(n_codebooks, "n_codebooks")
    if mode == "parallel":
        return np.zeros(q, dtype=int)
    if mode == "delay":
        return np.arange(q, dtype=int)
    if mode == "moshi_acoustic":
        if isinstance(acoustic_delay, bool) or not isinstance(acoustic_delay, int) or acoustic_delay < 0:
            raise ValueError("acoustic_delay must be a non-negative integer")
        offsets = np.full(q, acoustic_delay, dtype=int)
        offsets[0] = 0
        return offsets
    raise ValueError(f"Unsupported delay mode: {mode!r}")


def generalized_delay_schedule(
    n_frames: int,
    delays: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Build exact autoregressive step-to-frame schedule grid of shape (S, Q).

    At autoregressive step s in {0, ..., S-1} and codebook q in {0, ..., Q-1},
    grid[s, q] = s - delays[q] if 0 <= s - delays[q] < n_frames else -1 (pad/BOS).
    Total steps S = n_frames + max(delays).
    """
    t_len = _validate_positive_int(n_frames, "n_frames")
    d = np.asarray(delays, dtype=int)
    if d.ndim != 1 or d.size < 1:
        raise ValueError("delays must be a non-empty 1D integer sequence")
    if np.any(d < 0):
        raise ValueError("all delay offsets must be non-negative")
    q_len = int(d.size)
    max_d = int(np.max(d))
    total_steps = t_len + max_d
    grid = np.full((total_steps, q_len), -1, dtype=int)
    for q in range(q_len):
        shift = int(d[q])
        grid[shift : shift + t_len, q] = np.arange(t_len, dtype=int)
    return grid


def flatten_schedule(n_frames: int, n_codebooks: int) -> np.ndarray:
    """Raster-order Flatten schedule of shape (T*Q, 2) holding (t, q) pairs."""
    t_len = _validate_positive_int(n_frames, "n_frames")
    q_len = _validate_positive_int(n_codebooks, "n_codebooks")
    t_idx = np.repeat(np.arange(t_len, dtype=int), q_len)
    q_idx = np.tile(np.arange(q_len, dtype=int), t_len)
    return np.stack([t_idx, q_idx], axis=1)


def verify_intraframe_causality(delays: Sequence[int] | np.ndarray) -> dict[str, object]:
    """Check whether codebook q can condition on strictly coarser codebooks q' < q at same frame t.

    At step s = t + Delta_q where c_{t,q} is emitted, c_{t,q'} was emitted at step
    s' = t + Delta_{q'}. Causal access within frame t holds iff s' < s, i.e., Delta_{q'} < Delta_q.
    """
    d = np.asarray(delays, dtype=int)
    if d.ndim != 1 or d.size < 1 or np.any(d < 0):
        raise ValueError("delays must be non-empty non-negative 1D integers")
    q_len = int(d.size)
    accessible = np.zeros((q_len, q_len), dtype=bool)
    for q in range(q_len):
        for qp in range(q):
            accessible[q, qp] = bool(d[qp] < d[q])
    total_pairs = q_len * (q_len - 1) // 2
    covered_pairs = int(np.sum(accessible))
    return {
        "n_codebooks": q_len,
        "strictly_causal_all_pairs": covered_pairs == total_pairs,
        "covered_intraframe_pairs": covered_pairs,
        "total_intraframe_pairs": total_pairs,
        "coverage_ratio": (covered_pairs / total_pairs) if total_pairs > 0 else 1.0,
        "max_delay_frames": int(np.max(d)),
        "access_matrix": accessible,
    }


def compare_ar_patterns(
    n_frames: int,
    n_codebooks: int,
    frame_rate_hz: float = 12.5,
    acoustic_delay: int = 1,
    patch_size: int = 4,
    include_inner_monologue: bool = True,
) -> dict[str, dict[str, float | int | bool]]:
    """Compare step counts, quadratic attention proxy, and algorithmic lag across 5 schemes.

    Returns exact analytical metrics for:
      - flatten: S = T * Q
      - parallel: S = T, zero lag, zero intra-frame conditioning
      - delay: MusicGen Delta_q = q, S = T + Q - 1, lag = (Q - 1) / f_r
      - rq_transformer: S_temp = T, depth micro-steps per frame = Q (+1 for text), lag = acoustic_delay / f_r
      - patch_encoder: S_llm = ceil(T / P), patch lag = P / f_r (first patch requires P frames)
    """
    t_len = _validate_positive_int(n_frames, "n_frames")
    q_len = _validate_positive_int(n_codebooks, "n_codebooks")
    f_r = _validate_positive_float(frame_rate_hz, "frame_rate_hz")
    p_sz = _validate_positive_int(patch_size, "patch_size")
    if isinstance(acoustic_delay, bool) or not isinstance(acoustic_delay, int) or acoustic_delay < 0:
        raise ValueError("acoustic_delay must be a non-negative integer")

    frame_ms = 1000.0 / f_r
    s_flat = t_len * q_len
    s_par = t_len
    s_delay = t_len + q_len - 1
    s_rq = t_len
    dep_steps = q_len + (1 if include_inner_monologue else 0)
    s_patch = math.ceil(t_len / p_sz)

    # Attention pairs S*(S+1)/2 for causal self-attention inside the global backbone
    def _causal_pairs(s: int) -> int:
        return s * (s + 1) // 2

    flat_pairs = _causal_pairs(s_flat)
    return {
        "flatten": {
            "global_steps": s_flat,
            "local_steps_per_global": 1,
            "total_forward_calls": s_flat,
            "causal_attn_pairs": flat_pairs,
            "attn_ratio_vs_flatten": 1.0,
            "first_complete_frame_lag_frames": 0,
            "first_complete_frame_lag_ms": frame_ms,  # 1 frame to emit all Q tokens sequentially
            "exact_intraframe_coupling": True,
        },
        "parallel": {
            "global_steps": s_par,
            "local_steps_per_global": 1,
            "total_forward_calls": s_par,
            "causal_attn_pairs": _causal_pairs(s_par),
            "attn_ratio_vs_flatten": _causal_pairs(s_par) / flat_pairs,
            "first_complete_frame_lag_frames": 0,
            "first_complete_frame_lag_ms": frame_ms,
            "exact_intraframe_coupling": False,
        },
        "delay": {
            "global_steps": s_delay,
            "local_steps_per_global": 1,
            "total_forward_calls": s_delay,
            "causal_attn_pairs": _causal_pairs(s_delay),
            "attn_ratio_vs_flatten": _causal_pairs(s_delay) / flat_pairs,
            "first_complete_frame_lag_frames": q_len - 1,
            "first_complete_frame_lag_ms": q_len * frame_ms,
            "exact_intraframe_coupling": True,
        },
        "rq_transformer": {
            "global_steps": s_rq,
            "local_steps_per_global": dep_steps,
            "total_forward_calls": s_rq * (1 + dep_steps),
            "causal_attn_pairs": _causal_pairs(s_rq),
            "attn_ratio_vs_flatten": _causal_pairs(s_rq) / flat_pairs,
            "first_complete_frame_lag_frames": acoustic_delay,
            "first_complete_frame_lag_ms": (1 + acoustic_delay) * frame_ms,
            "exact_intraframe_coupling": True,
        },
        "patch_encoder": {
            "global_steps": s_patch,
            "local_steps_per_global": p_sz * q_len,
            "total_forward_calls": s_patch,
            "causal_attn_pairs": _causal_pairs(s_patch),
            "attn_ratio_vs_flatten": _causal_pairs(s_patch) / flat_pairs,
            "first_complete_frame_lag_frames": p_sz - 1,
            "first_complete_frame_lag_ms": p_sz * frame_ms,
            "effective_llm_rate_hz": f_r / p_sz,
            "exact_intraframe_coupling": True,
        },
    }


# ---------------------------------------------------------------------------
# 2. Exact Probability Factorization Simulators (Parallel vs Delay vs RQ)
# ---------------------------------------------------------------------------

def evaluate_two_codebook_factorization_gap(
    joint_p: np.ndarray,
) -> dict[str, float]:
    """Quantify the irreducible KL / NLL penalty of Parallel independence on coupled RVQ.

    Given a true intra-frame joint distribution P(c_1, c_2) of shape (V1, V2):
      - Exact coupled factorization (Flatten / Delay / RQ-Transformer) can match P(c_1) P(c_2 | c_1),
        achieving entropy H(c_1, c_2) with 0 excess KL.
      - Parallel head assumes P_par(c_1, c_2) = P(c_1) P(c_2), whose minimum achievable KL
        to P(c_1, c_2) equals the mutual information I(c_1; c_2) in nats (and bits).
    """
    p = np.asarray(joint_p, dtype=np.float64)
    if p.ndim != 2 or p.size == 0:
        raise ValueError("joint_p must be a non-empty 2D probability matrix")
    if np.any(p < 0.0) or not math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError("joint_p must be non-negative and sum to 1")
    p1 = np.sum(p, axis=1, keepdims=True)
    p2 = np.sum(p, axis=0, keepdims=True)
    prod = p1 @ p2

    mask = p > 0.0
    h_joint = -float(np.sum(p[mask] * np.log(p[mask])))
    h_p1 = -float(np.sum(p1[p1 > 0.0] * np.log(p1[p1 > 0.0])))
    h_p2 = -float(np.sum(p2[p2 > 0.0] * np.log(p2[p2 > 0.0])))
    ce_parallel = -float(np.sum(p[mask] * np.log(prod[mask])))
    mi_nats = ce_parallel - h_joint
    return {
        "h_joint_nats": h_joint,
        "h_c1_nats": h_p1,
        "h_c2_nats": h_p2,
        "ce_exact_nats": h_joint,
        "ce_parallel_nats": ce_parallel,
        "irreducible_kl_nats": mi_nats,
        "irreducible_kl_bits": mi_nats / math.log(2.0),
        "ppl_exact": math.exp(h_joint),
        "ppl_parallel": math.exp(ce_parallel),
        "ppl_inflation_ratio": math.exp(mi_nats),
    }


def rq_transformer_step_logprob(
    temporal_hidden: np.ndarray,
    w_text: np.ndarray,
    e_dep_text: np.ndarray,
    w_dep_proj: np.ndarray,
    w_audio_heads: np.ndarray,
    e_dep_audio: np.ndarray,
    target_text_id: int,
    target_audio_codes: Sequence[int],
) -> dict[str, object]:
    """Exact single-frame RQ-Transformer (Inner Monologue + Depth) log-prob factorization.

    Implements a transparent linear-projection Depth recurrence:
      1. P(W_t | h_t) = softmax(W_text @ h_t)
      2. z_0 = W_dep_proj[0] @ h_t + E_dep_text[W_t]
      3. For q = 0..Q-1:
           P(c_{t,q} | h_t, W_t, c_{t,<q}) = softmax(W_audio_heads[q] @ tanh(z_q))
           z_{q+1} = W_dep_proj[q+1] @ h_t + E_dep_audio[q, c_{t,q}] + z_q  (residual depth state)
    """
    h = np.asarray(temporal_hidden, dtype=np.float64)
    wt = np.asarray(w_text, dtype=np.float64)
    et = np.asarray(e_dep_text, dtype=np.float64)
    wp = np.asarray(w_dep_proj, dtype=np.float64)
    wa = np.asarray(w_audio_heads, dtype=np.float64)
    ea = np.asarray(e_dep_audio, dtype=np.float64)
    codes = [int(c) for c in target_audio_codes]
    q_len = len(codes)

    if h.ndim != 1:
        raise ValueError("temporal_hidden must be 1D (d_temp,)")
    if wp.shape[0] != q_len or wa.shape[0] != q_len or ea.shape[0] != q_len:
        raise ValueError("depth parameter leading dim must equal len(target_audio_codes)")
    if not (0 <= target_text_id < wt.shape[0]):
        raise ValueError("target_text_id out of bounds")

    text_logp = float(_stable_log_softmax(wt @ h)[target_text_id])
    depth_logps: list[float] = []
    state = wp[0] @ h + et[target_text_id]
    for q in range(q_len):
        c_q = codes[q]
        if not (0 <= c_q < wa.shape[1]):
            raise ValueError(f"audio code at depth {q} out of bounds")
        act = np.tanh(state)
        lp_q = float(_stable_log_softmax(wa[q] @ act)[c_q])
        depth_logps.append(lp_q)
        if q + 1 < q_len:
            state = state + wp[q + 1] @ h + ea[q, c_q]

    total_logp = text_logp + sum(depth_logps)
    return {
        "text_logprob": text_logp,
        "audio_codebook_logprobs": depth_logps,
        "joint_frame_logprob": total_logp,
        "joint_frame_prob": math.exp(total_logp),
    }


def patch_encoder_group(
    codes_tq: np.ndarray,
    embeddings_qvd: np.ndarray,
    w_up: np.ndarray,
    patch_size: int = 4,
) -> dict[str, object]:
    """Simulate MiMo-Audio style Patch Encoder P-frame grouping.

    Inputs:
      - codes_tq: integer discrete codes of shape (T, Q) at tokenizer rate f_r (e.g., 25 Hz, Q=8)
      - embeddings_qvd: per-codebook embedding tables of shape (Q, V, d_local)
      - w_up: projection matrix of shape (d_llm, d_local)
      - patch_size: P consecutive timesteps per patch (default P=4 -> 6.25 Hz)

    Pads trailing incomplete patch with codebook index 0 if T % P != 0.
    Returns patch tensor of shape (ceil(T/P), d_llm) and compression statistics.
    """
    codes = np.asarray(codes_tq, dtype=int)
    emb = np.asarray(embeddings_qvd, dtype=np.float64)
    w = np.asarray(w_up, dtype=np.float64)
    p_sz = _validate_positive_int(patch_size, "patch_size")

    if codes.ndim != 2:
        raise ValueError("codes_tq must have shape (T, Q)")
    t_len, q_len = codes.shape
    if emb.ndim != 3 or emb.shape[0] != q_len:
        raise ValueError("embeddings_qvd must have shape (Q, V, d_local)")
    if w.ndim != 2 or w.shape[1] != emb.shape[2]:
        raise ValueError("w_up must have shape (d_llm, d_local)")
    if np.any(codes < 0) or np.any(codes >= emb.shape[1]):
        raise ValueError("code indices out of vocabulary range")

    n_patches = math.ceil(t_len / p_sz)
    padded_t = n_patches * p_sz
    pad_frames = padded_t - t_len
    if pad_frames > 0:
        padded = np.zeros((padded_t, q_len), dtype=int)
        padded[:t_len] = codes
    else:
        padded = codes

    # Sum embeddings across Q codebooks at each frame, then mean-pool P frames per patch
    d_local = emb.shape[2]
    frame_vecs = np.zeros((padded_t, d_local), dtype=np.float64)
    for q in range(q_len):
        frame_vecs += emb[q, padded[:, q]]
    patches_local = frame_vecs.reshape(n_patches, p_sz, d_local).mean(axis=1)
    patches_llm = patches_local @ w.T  # shape: (n_patches, d_llm)

    return {
        "n_input_frames": t_len,
        "n_codebooks": q_len,
        "patch_size": p_sz,
        "n_patches": n_patches,
        "padded_frames": pad_frames,
        "codes_per_patch": p_sz * q_len,
        "patches_llm": patches_llm,
        "frame_level_attn_reduction": float(p_sz * p_sz),
        "flatten_level_attn_reduction": float((p_sz * q_len) ** 2),
    }


# ---------------------------------------------------------------------------
# 3. Single-Stream Interleaving & Unified Vocab Softmax Competition
# ---------------------------------------------------------------------------

def fixed_ratio_interleave(
    n_text_tokens: int,
    n_speech_tokens: int,
    text_chunk: int = 13,
    speech_chunk: int = 26,
) -> list[tuple[str, int]]:
    """Deterministic fixed-ratio text:speech interleaving (e.g., GLM-4-Voice 13:26)."""
    if n_text_tokens < 0 or n_speech_tokens < 0:
        raise ValueError("token counts must be non-negative")
    tc = _validate_positive_int(text_chunk, "text_chunk")
    sc = _validate_positive_int(speech_chunk, "speech_chunk")
    seq: list[tuple[str, int]] = []
    it, is_ = 0, 0
    while it < n_text_tokens or is_ < n_speech_tokens:
        for _ in range(tc):
            if it < n_text_tokens:
                seq.append(("text", it))
                it += 1
        for _ in range(sc):
            if is_ < n_speech_tokens:
                seq.append(("speech", is_))
                is_ += 1
    return seq


def dual_codebook_interleave_stats(
    sem_rate_hz: float = 16.6666666667,
    sem_vocab: int = 1024,
    ac_rate_hz: float = 25.0,
    ac_vocab: int = 4096,
    sem_chunk: int = 2,
    ac_chunk: int = 3,
) -> dict[str, float]:
    """Exact temporal-period & bitrate metrics for Step-Audio 2:3 dual-codebook interleaving."""
    f_sem = _validate_positive_float(sem_rate_hz, "sem_rate_hz")
    f_ac = _validate_positive_float(ac_rate_hz, "ac_rate_hz")
    v_sem = _validate_positive_int(sem_vocab, "sem_vocab")
    v_ac = _validate_positive_int(ac_vocab, "ac_vocab")
    n_sem = _validate_positive_int(sem_chunk, "sem_chunk")
    n_ac = _validate_positive_int(ac_chunk, "ac_chunk")

    t_sem_block = n_sem / f_sem
    t_ac_block = n_ac / f_ac
    bits_sem = math.log2(v_sem)
    bits_ac = math.log2(v_ac)
    bps_sem = f_sem * bits_sem
    bps_ac = f_ac * bits_ac
    return {
        "sem_block_sec": t_sem_block,
        "ac_block_sec": t_ac_block,
        "period_mismatch_ms": abs(t_sem_block - t_ac_block) * 1000.0,
        "combined_token_rate_hz": f_sem + f_ac,
        "sem_bps": bps_sem,
        "ac_bps": bps_ac,
        "total_bps": bps_sem + bps_ac,
    }


def unified_vs_parallel_softmax_competition(
    text_logits: np.ndarray,
    audio_logits: np.ndarray,
    target_text_idx: int,
    audio_shift: float = 0.0,
) -> dict[str, float]:
    """Compare unified-vocabulary softmax Z = Z_T + Z_A against separate parallel heads.

    When audio logits experience a mean upward drift `audio_shift` (e.g., from high-rate
    audio token gradients), unified softmax leaks probability mass into audio tokens and
    increases text cross-entropy loss, whereas separate heads remain strictly invariant.
    """
    lt = np.asarray(text_logits, dtype=np.float64)
    la = np.asarray(audio_logits, dtype=np.float64) + float(audio_shift)
    if lt.ndim != 1 or la.ndim != 1 or lt.size == 0 or la.size == 0:
        raise ValueError("text_logits and audio_logits must be non-empty 1D arrays")
    if not (0 <= target_text_idx < lt.size):
        raise ValueError("target_text_idx out of bounds")

    # Separate text head (invariant to audio_logits)
    log_p_sep = _stable_log_softmax(lt)
    p_sep = np.exp(log_p_sep)
    nll_sep = -float(log_p_sep[target_text_idx])

    # Unified vocabulary softmax over [text_logits, audio_logits]
    joint = np.concatenate([lt, la])
    log_p_uni = _stable_log_softmax(joint)
    p_uni = np.exp(log_p_uni)
    p_uni_text_mass = float(np.sum(p_uni[: lt.size]))
    p_uni_audio_leak = float(np.sum(p_uni[lt.size :]))
    nll_uni = -float(log_p_uni[target_text_idx])

    # Exact identity: nll_uni - nll_sep = -log(Z_T / (Z_T + Z_A)) = -log(p_uni_text_mass)
    # And the total gradient norm pushed onto audio logits by a text token equals p_uni_audio_leak!
    return {
        "p_target_separate": float(p_sep[target_text_idx]),
        "p_target_unified": float(p_uni[target_text_idx]),
        "nll_separate_nats": nll_sep,
        "nll_unified_nats": nll_uni,
        "excess_nll_nats": nll_uni - nll_sep,
        "unified_text_mass": p_uni_text_mass,
        "unified_audio_leak_prob": p_uni_audio_leak,
        "cross_modal_grad_l1_on_audio": p_uni_audio_leak,
    }
