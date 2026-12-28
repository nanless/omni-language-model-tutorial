"""G08 (Ch04): Cache-Aware FastConformer Chunk-Causal Mask & Dual Ring-Buffer Recursion.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact chunk-causal banded attention mask:
   ``max(0, b * C_M - C_L) <= j < min(T, (b + 1) * C_M + C_R)`` for ``b = i // C_M``.
2. Full-sequence masked block forward (Pre-LN MHSA + Pre-LN Causal DWConv1D + PW).
3. Streaming chunk-by-chunk forward maintaining two fixed-capacity ring buffers:
   - KV Ring-Buffer of capacity ``C_L`` for chunk-causal MHSA left context.
   - Conv Ring-Buffer of capacity ``K_c - 1`` for strictly causal DWConv1D state.
4. Machine-precision equivalence (``max |full - streaming| < 1e-12``) across both
   ``C_R = 0`` and ``C_R > 0`` and non-divisible sequence lengths ``T``.
"""
from __future__ import annotations

import math
import numpy as np


def build_chunk_causal_mask(
    seq_len: int,
    chunk_size: int,
    left_context: int,
    right_context: int = 0,
) -> np.ndarray:
    """Build boolean chunk-causal banded attention mask of shape ``(seq_len, seq_len)``.

    For query position ``i`` in chunk ``b = i // chunk_size``, key position ``j``
    is visible iff:
    ``max(0, b * chunk_size - left_context) <= j < min(seq_len, (b + 1) * chunk_size + right_context)``.
    """
    if seq_len < 1 or chunk_size < 1 or left_context < 0 or right_context < 0:
        raise ValueError("require seq_len >= 1, chunk_size >= 1, left_context >= 0, right_context >= 0")

    q_idx = np.arange(seq_len, dtype=np.intp)
    chunk_id = q_idx // chunk_size
    lo = np.maximum(0, chunk_id * chunk_size - left_context)[:, None]
    hi = np.minimum(seq_len, (chunk_id + 1) * chunk_size + right_context)[:, None]
    k_idx = np.arange(seq_len, dtype=np.intp)[None, :]
    return (k_idx >= lo) & (k_idx < hi)


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable SiLU without overflow for large negative values.
    return np.where(x >= 0.0, x / (1.0 + np.exp(-np.minimum(x, 60.0))), (x * np.exp(np.maximum(x, -60.0))) / (1.0 + np.exp(np.maximum(x, -60.0))))


def _stable_masked_softmax(scores: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is not None:
        masked = np.where(mask, scores, -np.inf)
    else:
        masked = scores
    row_max = np.max(masked, axis=-1, keepdims=True)
    shifted = masked - row_max
    exps = np.where(np.isfinite(shifted), np.exp(shifted), 0.0)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _init_block_params(
    d_model: int = 16,
    n_heads: int = 4,
    conv_kernel: int = 5,
    seed: int = 202608,
) -> dict:
    """Create deterministic float64 weights for a FastConformer MHSA + DWConv1D block."""
    if d_model % n_heads != 0 or conv_kernel < 1:
        raise ValueError("require d_model % n_heads == 0 and conv_kernel >= 1")
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(d_model)
    return {
        "n_heads": int(n_heads),
        "ln1_g": np.ones(d_model, dtype=np.float64),
        "ln1_b": np.zeros(d_model, dtype=np.float64),
        "w_q": rng.standard_normal((d_model, d_model)) * scale,
        "w_k": rng.standard_normal((d_model, d_model)) * scale,
        "w_v": rng.standard_normal((d_model, d_model)) * scale,
        "w_o": rng.standard_normal((d_model, d_model)) * scale,
        "ln2_g": np.ones(d_model, dtype=np.float64),
        "ln2_b": np.zeros(d_model, dtype=np.float64),
        "dw_w": rng.standard_normal((d_model, conv_kernel)) * (1.0 / math.sqrt(conv_kernel)),
        "dw_b": rng.standard_normal(d_model) * 0.05,
        "pw_w": rng.standard_normal((d_model, d_model)) * scale,
        "pw_b": rng.standard_normal(d_model) * 0.05,
    }


class _RingBuffer:
    """Fixed-capacity FIFO ring buffer along axis 0 for streaming caches."""

    def __init__(self, capacity: int, trailing_shape: tuple[int, ...], *, zero_initialized: bool = False) -> None:
        self.capacity = int(capacity)
        self.trailing_shape = trailing_shape
        self.buf = np.zeros((max(self.capacity, 0),) + trailing_shape, dtype=np.float64)
        self.write_ptr = 0
        self.size = self.capacity if zero_initialized else 0

    def read_ordered(self) -> np.ndarray:
        """Return buffered frames in chronological order ``(size, *trailing_shape)``."""
        if self.capacity == 0 or self.size == 0:
            return np.zeros((0,) + self.trailing_shape, dtype=np.float64)
        if self.size < self.capacity:
            return self.buf[: self.size].copy()
        if self.write_ptr == 0:
            return self.buf.copy()
        return np.concatenate((self.buf[self.write_ptr :], self.buf[: self.write_ptr]), axis=0)

    def push(self, frames: np.ndarray) -> None:
        """Append ``(L, *trailing_shape)`` frames, overwriting oldest entries in ring order."""
        if self.capacity == 0 or frames.shape[0] == 0:
            return
        n_new = frames.shape[0]
        if n_new >= self.capacity:
            self.buf[:] = frames[-self.capacity :]
            self.write_ptr = 0
            self.size = self.capacity
            return
        first = min(n_new, self.capacity - self.write_ptr)
        self.buf[self.write_ptr : self.write_ptr + first] = frames[:first]
        rem = n_new - first
        if rem > 0:
            self.buf[:rem] = frames[first:]
        self.write_ptr = (self.write_ptr + n_new) % self.capacity
        self.size = min(self.capacity, self.size + n_new)


def full_sequence_chunk_block(
    x: np.ndarray,
    params: dict,
    chunk_size: int,
    left_context: int,
    right_context: int = 0,
) -> np.ndarray:
    """Reference full-sequence forward using chunk-causal attention mask and causal DWConv1D."""
    seq = np.asarray(x, dtype=np.float64)
    if seq.ndim != 2 or not np.all(np.isfinite(seq)):
        raise ValueError("x must be a finite 2D array of shape (T, D)")
    t_len, d_model = seq.shape
    n_heads = int(params["n_heads"])
    d_head = d_model // n_heads

    # 1. Pre-LN Chunk-Causal MHSA
    h1 = _layer_norm(seq, params["ln1_g"], params["ln1_b"])
    q = (h1 @ params["w_q"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)  # (H, T, Dh)
    k = (h1 @ params["w_k"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)
    v = (h1 @ params["w_v"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)

    mask = build_chunk_causal_mask(t_len, chunk_size, left_context, right_context)
    scores = np.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(d_head)
    attn_w = _stable_masked_softmax(scores, mask[None, :, :])
    ctx = np.matmul(attn_w, v).transpose(1, 0, 2).reshape(t_len, d_model)
    y_attn = seq + (ctx @ params["w_o"])

    # 2. Pre-LN Strictly Causal DWConv1D + SiLU + Pointwise
    h2 = _layer_norm(y_attn, params["ln2_g"], params["ln2_b"])
    dw_w = params["dw_w"]  # (D, Kc)
    k_c = dw_w.shape[1]
    pad = k_c - 1
    h2_pad = np.pad(h2, ((pad, 0), (0, 0)), mode="constant", constant_values=0.0)
    dw_out = np.broadcast_to(params["dw_b"], (t_len, d_model)).copy()
    for r in range(k_c):
        dw_out += h2_pad[r : r + t_len, :] * dw_w[:, r][None, :]
    conv_out = _silu(dw_out) @ params["pw_w"] + params["pw_b"]
    return y_attn + conv_out


def streaming_chunk_block(
    x: np.ndarray,
    params: dict,
    chunk_size: int,
    left_context: int,
    right_context: int = 0,
) -> tuple[np.ndarray, dict]:
    """Streaming chunk-by-chunk forward using KV and DWConv1D Ring-Buffers.

    Returns ``(output, cache_stats)`` where ``output`` matches
    :func:`full_sequence_chunk_block` to ``< 1e-12`` max absolute error.
    """
    seq = np.asarray(x, dtype=np.float64)
    if seq.ndim != 2 or not np.all(np.isfinite(seq)):
        raise ValueError("x must be a finite 2D array of shape (T, D)")
    if chunk_size < 1 or left_context < 0 or right_context < 0:
        raise ValueError("require chunk_size >= 1, left_context >= 0, right_context >= 0")

    t_len, d_model = seq.shape
    n_heads = int(params["n_heads"])
    d_head = d_model // n_heads
    dw_w = params["dw_w"]
    k_c = dw_w.shape[1]

    k_ring = _RingBuffer(left_context, (n_heads, d_head), zero_initialized=False)
    v_ring = _RingBuffer(left_context, (n_heads, d_head), zero_initialized=False)
    conv_ring = _RingBuffer(k_c - 1, (d_model,), zero_initialized=True)

    outputs: list[np.ndarray] = []
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    max_kv_window = 0

    for b in range(n_chunks):
        start = b * chunk_size
        end = min(t_len, start + chunk_size)
        look_end = min(t_len, end + right_context)
        main_len = end - start

        # Pre-LN on current chunk + optional right lookahead (for K/V only).
        x_win = seq[start:look_end]
        h1_win = _layer_norm(x_win, params["ln1_g"], params["ln1_b"])
        h1_main = h1_win[:main_len]

        q_main = (h1_main @ params["w_q"]).reshape(main_len, n_heads, d_head).transpose(1, 0, 2)  # (H, Lm, Dh)
        k_win = (h1_win @ params["w_k"]).reshape(look_end - start, n_heads, d_head)  # (Lw, H, Dh)
        v_win = (h1_win @ params["w_v"]).reshape(look_end - start, n_heads, d_head)

        k_hist = k_ring.read_ordered()  # (L_hist, H, Dh)
        v_hist = v_ring.read_ordered()
        k_cat = np.concatenate((k_hist, k_win), axis=0).transpose(1, 0, 2)  # (H, L_tot, Dh)
        v_cat = np.concatenate((v_hist, v_win), axis=0).transpose(1, 0, 2)
        max_kv_window = max(max_kv_window, int(k_cat.shape[1]))

        scores = np.matmul(q_main, k_cat.transpose(0, 2, 1)) / math.sqrt(d_head)
        attn_w = _stable_masked_softmax(scores, mask=None)
        ctx = np.matmul(attn_w, v_cat).transpose(1, 0, 2).reshape(main_len, d_model)
        y_attn_chunk = seq[start:end] + (ctx @ params["w_o"])

        # Commit ONLY main chunk frames [start, end) to KV ring buffer (right lookahead is not committed).
        k_ring.push(k_win[:main_len])
        v_ring.push(v_win[:main_len])

        # Pre-LN Strictly Causal DWConv1D via Conv Ring-Buffer
        h2_chunk = _layer_norm(y_attn_chunk, params["ln2_g"], params["ln2_b"])
        conv_hist = conv_ring.read_ordered()  # (Kc - 1, D)
        h2_cat = np.concatenate((conv_hist, h2_chunk), axis=0)  # (Kc - 1 + Lm, D)
        dw_out = np.broadcast_to(params["dw_b"], (main_len, d_model)).copy()
        for r in range(k_c):
            dw_out += h2_cat[r : r + main_len, :] * dw_w[:, r][None, :]
        conv_ring.push(h2_chunk)

        conv_out = _silu(dw_out) @ params["pw_w"] + params["pw_b"]
        outputs.append(y_attn_chunk + conv_out)

    full_out = np.concatenate(outputs, axis=0)
    stats = {
        "n_chunks": int(n_chunks),
        "kv_ring_capacity": int(left_context),
        "kv_ring_final_size": int(k_ring.size),
        "conv_ring_capacity": int(k_c - 1),
        "conv_ring_final_size": int(conv_ring.size),
        "max_kv_window_frames": int(max_kv_window),
    }
    return full_out, stats


def run_demo() -> dict:
    """Run deterministic G08 FastConformer full-mask vs dual ring-buffer equivalence demo."""
    rng = np.random.default_rng(20260801)
    t_len, d_model = 29, 16  # Non-divisible length to exercise tail chunk handling
    x = rng.standard_normal((t_len, d_model))
    params = _init_block_params(d_model=d_model, n_heads=4, conv_kernel=5, seed=202608)

    mask_r0 = build_chunk_causal_mask(t_len, chunk_size=4, left_context=8, right_context=0)
    y_full_r0 = full_sequence_chunk_block(x, params, chunk_size=4, left_context=8, right_context=0)
    y_stream_r0, stats_r0 = streaming_chunk_block(x, params, chunk_size=4, left_context=8, right_context=0)
    diff_r0 = float(np.max(np.abs(y_full_r0 - y_stream_r0)))

    y_full_r2 = full_sequence_chunk_block(x, params, chunk_size=4, left_context=8, right_context=2)
    y_stream_r2, stats_r2 = streaming_chunk_block(x, params, chunk_size=4, left_context=8, right_context=2)
    diff_r2 = float(np.max(np.abs(y_full_r2 - y_stream_r2)))

    return {
        "kernel_id": "G08",
        "seq_len": t_len,
        "chunk_size": 4,
        "left_context": 8,
        "mask_r0_density": round(float(np.mean(mask_r0)), 6),
        "max_abs_diff_cr0": diff_r0,
        "max_abs_diff_cr2": diff_r2,
        "kv_ring_capacity": stats_r0["kv_ring_capacity"],
        "conv_ring_capacity": stats_r0["conv_ring_capacity"],
        "max_kv_window_cr0": stats_r0["max_kv_window_frames"],
        "max_kv_window_cr2": stats_r2["max_kv_window_frames"],
    }


__all__ = [
    "build_chunk_causal_mask",
    "full_sequence_chunk_block",
    "streaming_chunk_block",
    "run_demo",
]
