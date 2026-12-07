"""Chapter 4 core module 3: Dual-system KV cache, Sparse Top-k MoE & Gated DeltaNet.

Implements pure-NumPy, zero-GPU reference calculations and toy verifiers for:
  1. Dual-system Thinker + Talker + Audio/Vision Encoder KV cache VRAM budget (MiB/GiB)
     including Hybrid-Attention (e.g., 3:1 Gated DeltaNet : Full Softmax GQA) savings
  2. Thinker-to-Talker continuous hidden-state bridge vs. discrete text bottleneck
  3. Sparse Top-k MoE router forward pass, Switch auxiliary load-balancing loss,
     and total vs. active parameter / FLOPs calculator
  4. Gated DeltaNet 1-step linear state recurrence (decay-erase-write identity,
     exact key-value overwrite vs. additive linear attention crosstalk)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


MIB = 1024 ** 2
GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# 1. Dual-System Thinker + Talker + Encoder KV Cache Budget Calculator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransformerKVSpec:
    """KV-cache geometry for one Transformer subsystem (full or hybrid attention)."""
    name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    bytes_per_elem: int = 2
    full_attn_layers: int | None = None
    linear_state_heads: int = 0
    linear_state_dk: int = 0
    linear_state_dv: int = 0
    linear_state_bytes: int = 4  # recurrent state often kept in FP32 for numerical stability

    def __post_init__(self) -> None:
        if self.n_layers < 1 or self.n_kv_heads < 1 or self.head_dim < 1 or self.bytes_per_elem < 1:
            raise ValueError("n_layers, n_kv_heads, head_dim, bytes_per_elem must be >= 1")
        if self.full_attn_layers is not None:
            if not (0 <= self.full_attn_layers <= self.n_layers):
                raise ValueError("full_attn_layers must be in [0, n_layers]")

    @property
    def n_full_layers(self) -> int:
        return self.n_layers if self.full_attn_layers is None else self.full_attn_layers

    @property
    def n_linear_layers(self) -> int:
        return self.n_layers - self.n_full_layers


def subsystem_kv_bytes(
    spec: TransformerKVSpec,
    seq_len: int,
    batch_size: int = 1,
) -> dict[str, int | float]:
    """Exact KV + recurrent state footprint in bytes, MiB, and GiB for one subsystem."""
    if seq_len < 0 or batch_size < 1:
        raise ValueError("seq_len must be >= 0 and batch_size >= 1")
    kv_full_bytes = (
        2
        * spec.n_full_layers
        * batch_size
        * spec.n_kv_heads
        * seq_len
        * spec.head_dim
        * spec.bytes_per_elem
    )
    linear_state_bytes = (
        spec.n_linear_layers
        * batch_size
        * spec.linear_state_heads
        * spec.linear_state_dv
        * spec.linear_state_dk
        * spec.linear_state_bytes
    )
    total = kv_full_bytes + linear_state_bytes
    return {
        "name": spec.name,
        "seq_len": seq_len,
        "full_kv_bytes": kv_full_bytes,
        "linear_state_bytes": linear_state_bytes,
        "total_bytes": total,
        "total_mib": total / MIB,
        "total_gib": total / GIB,
    }


def dual_system_kv_budget(
    thinker_spec: TransformerKVSpec,
    talker_spec: TransformerKVSpec,
    encoder_spec: TransformerKVSpec | None,
    *,
    duration_sec: float,
    thinker_audio_in_hz: float = 12.5,
    thinker_text_hz: float = 3.5,
    thinker_video_tok_per_sec: float = 0.0,
    talker_speech_out_hz: float = 12.5,
    talker_speak_duty_cycle: float = 0.5,
    encoder_window_sec: float = 8.0,
    encoder_frame_hz: float = 12.5,
    batch_size: int = 1,
) -> dict[str, object]:
    """Compute exact Thinker + Talker + streaming Encoder KV cache budget over a session.

    Reflects realistic conversational occupancy:
      - Thinker stores audio input tokens + video tokens + emitted/prompt text tokens.
      - Talker stores emitted speech frames (duration * duty_cycle * talker_speech_out_hz)
        plus aligned Thinker text conditioning tokens.
      - Streaming audio encoder (e.g., AuT dynamic window 1-8 s) keeps only its bounded
        sliding window KV cache (O(1) with session length!).
    """
    if duration_sec <= 0.0 or not math.isfinite(duration_sec):
        raise ValueError("duration_sec must be positive and finite")
    if not (0.0 <= talker_speak_duty_cycle <= 1.0):
        raise ValueError("talker_speak_duty_cycle must be in [0, 1]")

    thinker_seq = int(round(duration_sec * (thinker_audio_in_hz + thinker_text_hz + thinker_video_tok_per_sec)))
    talker_audio_steps = int(round(duration_sec * talker_speak_duty_cycle * talker_speech_out_hz))
    talker_text_steps = int(round(duration_sec * talker_speak_duty_cycle * thinker_text_hz))
    talker_seq = talker_audio_steps + talker_text_steps

    thinker_mem = subsystem_kv_bytes(thinker_spec, thinker_seq, batch_size=batch_size)
    talker_mem = subsystem_kv_bytes(talker_spec, talker_seq, batch_size=batch_size)

    if encoder_spec is not None:
        enc_seq = int(round(min(duration_sec, encoder_window_sec) * encoder_frame_hz))
        enc_mem = subsystem_kv_bytes(encoder_spec, enc_seq, batch_size=batch_size)
    else:
        enc_mem = {"name": "none", "seq_len": 0, "total_bytes": 0, "total_mib": 0.0, "total_gib": 0.0}

    total_bytes = int(thinker_mem["total_bytes"]) + int(talker_mem["total_bytes"]) + int(enc_mem["total_bytes"])
    return {
        "duration_sec": duration_sec,
        "batch_size": batch_size,
        "thinker": thinker_mem,
        "talker": talker_mem,
        "encoder": enc_mem,
        "total_bytes": total_bytes,
        "total_mib": total_bytes / MIB,
        "total_gib": total_bytes / GIB,
        "thinker_share": int(thinker_mem["total_bytes"]) / max(total_bytes, 1),
        "talker_share": int(talker_mem["total_bytes"]) / max(total_bytes, 1),
        "encoder_share": int(enc_mem["total_bytes"]) / max(total_bytes, 1),
    }


def thinker_talker_bridge_fusion(
    h_think: np.ndarray,
    e_text: np.ndarray,
    w_h: np.ndarray,
    w_e: np.ndarray,
    gate_alpha: float = 0.5,
) -> np.ndarray:
    """Continuous Thinker -> Talker bridge: c_i = alpha * (W_h h_think) + (1 - alpha) * (W_e e_text).

    When gate_alpha = 0.0, reduces to a pure hard-text bottleneck (losing all prosodic
    or affective nuances carried in h_think that share the same lexical token w_i).
    When gate_alpha > 0.0, preserves continuous Thinker state separation across identical text.
    """
    ht = np.asarray(h_think, dtype=np.float64)
    et = np.asarray(e_text, dtype=np.float64)
    wh = np.asarray(w_h, dtype=np.float64)
    we = np.asarray(w_e, dtype=np.float64)
    if not (0.0 <= gate_alpha <= 1.0):
        raise ValueError("gate_alpha must lie in [0, 1]")
    return gate_alpha * (ht @ wh.T) + (1.0 - gate_alpha) * (et @ we.T)


# ---------------------------------------------------------------------------
# 2. Sparse Top-k MoE Router Forward, Aux Loss & Active-Param Calculator
# ---------------------------------------------------------------------------

def _softmax_rows(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def sparse_topk_moe_forward(
    x: np.ndarray,
    w_router: np.ndarray,
    expert_w1: np.ndarray,
    expert_w2: np.ndarray,
    top_k: int = 2,
) -> dict[str, object]:
    """Exact Sparse Top-k MoE layer forward pass + Switch auxiliary load-balancing loss.

    Shapes:
      - x: (N, d_model) input token hidden states
      - w_router: (E, d_model) router gate matrix
      - expert_w1: (E, d_ff, d_model) first linear weights (ReLU activation)
      - expert_w2: (E, d_model, d_ff) output projection weights
      - top_k: number of active experts per token (1 <= top_k <= E)

    Computes:
      p_i = softmax(W_router @ x_i)
      S_i = TopK_indices(p_i, k),  g_tilde_{i,e} = p_{i,e} / sum_{j in S_i} p_{i,j}
      y_i = sum_{e in S_i} g_tilde_{i,e} * (W2_e @ ReLU(W1_e @ x_i))
      L_aux = E * sum_{e=1}^E f_e * P_e
        where f_e = fraction of dispatched assignments to expert e (sums to 1)
        and   P_e = mean router probability mass assigned to expert e (sums to 1).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    wr = np.asarray(w_router, dtype=np.float64)
    w1 = np.asarray(expert_w1, dtype=np.float64)
    w2 = np.asarray(expert_w2, dtype=np.float64)

    if x_arr.ndim != 2:
        raise ValueError("x must have shape (N, d_model)")
    n_tok, d_model = x_arr.shape
    n_exp = wr.shape[0]
    if wr.shape != (n_exp, d_model):
        raise ValueError("w_router must have shape (E, d_model)")
    if w1.ndim != 3 or w1.shape[0] != n_exp or w1.shape[2] != d_model:
        raise ValueError("expert_w1 must have shape (E, d_ff, d_model)")
    d_ff = w1.shape[1]
    if w2.shape != (n_exp, d_model, d_ff):
        raise ValueError("expert_w2 must have shape (E, d_model, d_ff)")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= n_exp):
        raise ValueError("top_k must satisfy 1 <= top_k <= E")

    router_logits = x_arr @ wr.T  # (N, E)
    router_probs = _softmax_rows(router_logits)  # (N, E)

    # Deterministic descending sort for exact top-k selection
    order = np.argsort(-router_probs, axis=-1, kind="mergesort")
    topk_idx = order[:, :top_k]  # (N, k)
    topk_raw = np.take_along_axis(router_probs, topk_idx, axis=-1)
    topk_weights = topk_raw / np.sum(topk_raw, axis=-1, keepdims=True)

    y = np.zeros_like(x_arr)
    dispatch_counts = np.zeros(n_exp, dtype=np.float64)
    for i in range(n_tok):
        for j in range(top_k):
            e = int(topk_idx[i, j])
            dispatch_counts[e] += 1.0
            hidden = np.maximum(0.0, w1[e] @ x_arr[i])
            y[i] += topk_weights[i, j] * (w2[e] @ hidden)

    # Normalized dispatch fraction f_e (sums to 1) & mean router prob P_e (sums to 1)
    f_e = dispatch_counts / float(n_tok * top_k)
    p_e = np.mean(router_probs, axis=0)
    aux_loss = float(n_exp * np.sum(f_e * p_e))

    return {
        "output": y,
        "router_probs": router_probs,
        "topk_indices": topk_idx,
        "topk_weights": topk_weights,
        "dispatch_fraction": f_e,
        "mean_router_prob": p_e,
        "aux_load_balance_loss": aux_loss,
    }


def moe_param_and_flops_budget(
    *,
    n_layers: int,
    d_model: int,
    n_experts: int,
    top_k: int,
    d_ff_expert: int,
    n_shared_experts: int = 0,
    d_ff_shared: int = 0,
    n_q_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    vocab_size: int = 151936,
    tie_embeddings: bool = False,
    swiglu: bool = True,
) -> dict[str, float | int]:
    """Exact total vs. active parameter count & per-token FFN FLOPs ratio for a Sparse MoE LLM."""
    if n_layers < 1 or d_model < 1 or n_experts < 1 or not (1 <= top_k <= n_experts):
        raise ValueError("invalid MoE dimensions or top_k")
    ffn_mats = 3 if swiglu else 2  # SwiGLU uses W_gate, W_up, W_down

    # Per-layer attention params (Q, K, V, O)
    q_dim = n_q_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    attn_per_layer = d_model * q_dim + 2 * d_model * kv_dim + q_dim * d_model
    router_per_layer = d_model * n_experts
    one_expert_params = ffn_mats * d_model * d_ff_expert
    shared_ffn_params = n_shared_experts * ffn_mats * d_model * d_ff_shared

    total_layer_params = attn_per_layer + router_per_layer + n_experts * one_expert_params + shared_ffn_params
    active_layer_params = attn_per_layer + router_per_layer + top_k * one_expert_params + shared_ffn_params

    emb_params = vocab_size * d_model * (1 if tie_embeddings else 2)
    total_params = n_layers * total_layer_params + emb_params
    active_params = n_layers * active_layer_params + emb_params

    # Dense-equivalent FFN FLOPs per token vs. Sparse Top-k FFN FLOPs (2 * params per MAC)
    dense_ffn_flops = 2 * n_layers * (n_experts * one_expert_params + shared_ffn_params)
    active_ffn_flops = 2 * n_layers * (top_k * one_expert_params + shared_ffn_params)
    return {
        "total_params": total_params,
        "active_params": active_params,
        "total_params_b": total_params / 1e9,
        "active_params_b": active_params / 1e9,
        "active_ratio": active_params / float(total_params),
        "ffn_compute_sparsity": active_ffn_flops / float(dense_ffn_flops),
        "ffn_speedup_vs_dense": dense_ffn_flops / float(active_ffn_flops),
    }


# ---------------------------------------------------------------------------
# 3. Gated DeltaNet 1-Step Linear Recurrence Toy Verifier (arXiv:2412.06464)
# ---------------------------------------------------------------------------

def gated_deltanet_step(
    state_prev: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    q_t: np.ndarray,
    alpha_t: float,
    beta_t: float,
) -> dict[str, np.ndarray | float]:
    """Single-step Gated DeltaNet associative-memory update and readout.

    Compact matrix form:
        S_t = S_{t-1} @ (alpha_t * (I - beta_t * k_t @ k_t^T)) + beta_t * v_t @ k_t^T
        o_t = S_t @ q_t

    Equivalent explicit 3-term decay -> erase -> write form:
        S_t = alpha_t * S_{t-1}
              - alpha_t * beta_t * (S_{t-1} @ k_t) @ k_t^T
              + beta_t * v_t @ k_t^T
    """
    s_prev = np.asarray(state_prev, dtype=np.float64)
    k = np.asarray(k_t, dtype=np.float64)
    v = np.asarray(v_t, dtype=np.float64)
    q = np.asarray(q_t, dtype=np.float64)

    if s_prev.ndim != 2:
        raise ValueError("state_prev must have shape (d_v, d_k)")
    d_v, d_k = s_prev.shape
    if k.shape != (d_k,) or q.shape != (d_k,) or v.shape != (d_v,):
        raise ValueError("k_t, q_t must have shape (d_k,) and v_t must have shape (d_v,)")
    if not (0.0 <= alpha_t <= 1.0) or not (0.0 <= beta_t <= 1.0):
        raise ValueError("alpha_t and beta_t must lie in [0, 1]")

    # Form A: compact Householder-like transition matrix
    eye_k = np.eye(d_k, dtype=np.float64)
    transition = alpha_t * (eye_k - beta_t * np.outer(k, k))
    s_compact = s_prev @ transition + beta_t * np.outer(v, k)

    # Form B: explicit decay - erase + write
    retrieved_old = s_prev @ k  # (d_v,)
    s_decomposed = (
        alpha_t * s_prev
        - alpha_t * beta_t * np.outer(retrieved_old, k)
        + beta_t * np.outer(v, k)
    )
    decomp_err = float(np.max(np.abs(s_compact - s_decomposed)))
    o_t = s_compact @ q

    return {
        "state": s_compact,
        "output": o_t,
        "retrieved_old_value": retrieved_old,
        "decomposition_max_err": decomp_err,
    }


def gated_deltanet_sequence(
    keys: np.ndarray,
    values: np.ndarray,
    queries: np.ndarray,
    alphas: Sequence[float] | np.ndarray,
    betas: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Gated DeltaNet over a length-T sequence starting from S_0 = 0.

    Shapes: keys (T, d_k), values (T, d_v), queries (T, d_k), alphas (T,), betas (T,).
    Returns: (outputs (T, d_v), final_state (d_v, d_k)).
    """
    k_arr = np.asarray(keys, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    q_arr = np.asarray(queries, dtype=np.float64)
    a_arr = np.asarray(alphas, dtype=np.float64)
    b_arr = np.asarray(betas, dtype=np.float64)

    if k_arr.ndim != 2 or v_arr.ndim != 2 or q_arr.ndim != 2:
        raise ValueError("keys, values, queries must be 2D arrays")
    t_len, d_k = k_arr.shape
    d_v = v_arr.shape[1]
    if v_arr.shape[0] != t_len or q_arr.shape != (t_len, d_k):
        raise ValueError("sequence length and key/query dims must match")
    if a_arr.shape != (t_len,) or b_arr.shape != (t_len,):
        raise ValueError("alphas and betas must have shape (T,)")

    state = np.zeros((d_v, d_k), dtype=np.float64)
    outputs = np.zeros((t_len, d_v), dtype=np.float64)
    for t in range(t_len):
        step_res = gated_deltanet_step(
            state, k_arr[t], v_arr[t], q_arr[t], float(a_arr[t]), float(b_arr[t])
        )
        state = step_res["state"]
        outputs[t] = step_res["output"]
    return outputs, state


def compare_deltanet_vs_additive_overwrite(
    k_unit: np.ndarray,
    v_old: np.ndarray,
    v_new: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict[str, object]:
    """Compare memory overwrite accuracy: Gated DeltaNet vs. additive linear attention.

    Writes (k_unit, v_old) at t=1, then overwrites the SAME unit key (||k_unit||_2 = 1)
    with (k_unit, v_new) at t=2, and queries with q = k_unit.
      - Additive linear attention outputs v_old + v_new (crosstalk error = ||v_old||_2!).
      - Gated DeltaNet with alpha=1, beta=1 outputs exact v_new (error = 0.0!).
    """
    k = np.asarray(k_unit, dtype=np.float64)
    vo = np.asarray(v_old, dtype=np.float64)
    vn = np.asarray(v_new, dtype=np.float64)
    k_norm = float(np.linalg.norm(k))
    if not math.isclose(k_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("k_unit must have unit L2 norm")

    # Additive linear attention: S_2 = v_old k^T + v_new k^T
    s_add = np.outer(vo, k) + np.outer(vn, k)
    o_add = s_add @ k
    err_add = float(np.linalg.norm(o_add - vn))

    # Gated DeltaNet
    ks = np.stack([k, k], axis=0)
    vs = np.stack([vo, vn], axis=0)
    qs = np.stack([k, k], axis=0)
    outs, _ = gated_deltanet_sequence(ks, vs, qs, alphas=[alpha, alpha], betas=[beta, beta])
    o_delta = outs[1]
    err_delta = float(np.linalg.norm(o_delta - vn))

    return {
        "additive_output": o_add,
        "deltanet_output": o_delta,
        "target_v_new": vn,
        "additive_l2_error": err_add,
        "deltanet_l2_error": err_delta,
    }
