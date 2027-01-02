"""G08 (Ch04): Cache-Aware FastConformer Chunk-Causal Mask, RelPosMHSA & Dual Ring-Buffer Recursion.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact chunk-causal banded attention mask:
   ``max(0, b * C_M - C_L) <= j < min(T, (b + 1) * C_M + C_R)`` for ``b = i // C_M``.
2. Full Conformer block forward:
   - First Macaron half-step Pre-LN FFN (``0.5 * FFN_1``)
   - Pre-LN Transformer-XL / Conformer Relative-Position MHSA (``sinusoidal_rel_pos_emb`` +
     ``rel_shift`` with dynamic cache-offset alignment)
   - Pre-LN Causal Conformer ConvMod with PWConv1D (``D -> 2D``) + GLU + Causal DWConv1D
     + LayerNorm + SiLU + PWConv1D (``D -> D``)
   - Second Macaron half-step Pre-LN FFN (``0.5 * FFN_2``) + final LayerNorm
3. Streaming chunk-by-chunk forward maintaining two fixed-capacity ring buffers:
   - KV Ring-Buffer of capacity ``C_L`` for chunk-causal RelPosMHSA left context.
   - Conv Ring-Buffer of capacity ``K_c - 1`` for strictly causal DWConv1D state.
4. Machine-precision equivalence (``max |full - streaming| < 1e-12``) across both
   ``C_R = 0`` and ``C_R > 0`` and non-divisible sequence lengths ``T``, plus a
   counterexample toggle ``wrong_offset=True`` reproducing the cache-offset omission bug.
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


def sinusoidal_rel_pos_emb(max_len: int, d_model: int) -> np.ndarray:
    """Generate signed sinusoidal relative positional encodings of shape ``(2 * max_len - 1, d_model)``.

    Row ``p`` encodes relative distance ``d = (max_len - 1) - p`` spanning
    ``+(max_len - 1), ..., +1, 0, -1, ..., -(max_len - 1)``, matching Transformer-XL /
    Conformer / NeMo ``RelPositionalEncoding`` ordering.
    """
    if max_len < 1 or d_model < 2:
        raise ValueError("require max_len >= 1 and d_model >= 2")
    positions = np.arange(max_len - 1, -max_len, -1, dtype=np.float64)[:, None]
    div_term = np.exp(
        np.arange(0, d_model, 2, dtype=np.float64) * (-math.log(10000.0) / d_model)
    )
    pe = np.zeros((2 * max_len - 1, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(positions * div_term)
    pe[:, 1::2] = np.cos(positions * div_term[: d_model // 2])
    return pe


def rel_shift(
    bd: np.ndarray,
    key_len: int | None = None,
    cache_offset: int = 0,
) -> np.ndarray:
    """Shift raw relative-position score matrix ``bd`` to align ``(i, j)`` with distance ``i - j``.

    Args:
        bd: Array of shape ``(..., L_q, 2 * L_k - 1)`` where column ``p`` corresponds to
            relative distance ``(L_k - 1) - p``.
        key_len: Total key length ``L_k``. Inferred as ``(bd.shape[-1] + 1) // 2`` when omitted.
        cache_offset: Number of historical cached key frames prepended before query index 0
            (``L_hist`` in streaming chunk attention; ``0`` in full-sequence attention).

    Returns:
        Aligned relative score matrix of shape ``(..., L_q, L_k)`` satisfying
        ``out[..., r, c] == bd[..., r, (L_k - 1 - cache_offset) - r + c]``,
        which corresponds to relative distance ``r - c + cache_offset``.
    """
    arr = np.asarray(bd, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError("bd must have at least 2 dimensions (..., L_q, 2 * L_k - 1)")
    batch_shape = arr.shape[:-2]
    l_q, l_pos = arr.shape[-2], arr.shape[-1]
    if key_len is None:
        if l_pos % 2 != 1:
            raise ValueError(f"bd last dim must be odd (2*L_k - 1) when key_len is None, got {l_pos}")
        l_k = (l_pos + 1) // 2
    else:
        l_k = int(key_len)
        if l_pos != 2 * l_k - 1:
            raise ValueError(f"expected bd last dim 2*key_len - 1 ({2 * l_k - 1}), got {l_pos}")

    offset = int(cache_offset)
    shift_start = l_k - l_q - offset
    if shift_start < 0 or (l_q - 1) + shift_start + (l_k - 1) >= l_pos:
        raise ValueError(
            f"invalid cache_offset={offset} for l_q={l_q}, key_len={l_k}, l_pos={l_pos}"
        )

    zero_pad = np.zeros((*batch_shape, l_q, 1), dtype=arr.dtype)
    bd_padded = np.concatenate((zero_pad, arr), axis=-1)
    bd_reshaped = bd_padded.reshape(*batch_shape, l_pos + 1, l_q)
    bd_shifted = bd_reshaped[..., 1:, :].reshape(*batch_shape, l_q, l_pos)
    return bd_shifted[..., :, shift_start : shift_start + l_k]


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(
        x >= 0.0,
        1.0 / (1.0 + np.exp(-np.minimum(x, 60.0))),
        np.exp(np.maximum(x, -60.0)) / (1.0 + np.exp(np.maximum(x, -60.0))),
    )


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


def _macaron_ffn(
    x: np.ndarray,
    ln_g: np.ndarray,
    ln_b: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """Pre-LN Conformer FFN sublayer (caller applies 0.5 Macaron half-step scaling)."""
    h = _layer_norm(x, ln_g, ln_b)
    return _silu(h @ w1 + b1) @ w2 + b2


def _init_block_params(
    d_model: int = 16,
    n_heads: int = 4,
    conv_kernel: int = 5,
    seed: int = 202608,
    ffn_expansion: int = 2,
) -> dict:
    """Create deterministic float64 weights for a full Cache-Aware Conformer block."""
    if d_model % n_heads != 0 or conv_kernel < 1 or ffn_expansion < 1:
        raise ValueError("require d_model % n_heads == 0, conv_kernel >= 1, ffn_expansion >= 1")
    rng = np.random.default_rng(seed)
    d_head = d_model // n_heads
    d_ff = d_model * ffn_expansion
    scale = 1.0 / math.sqrt(d_model)
    scale_ff = 1.0 / math.sqrt(d_ff)
    pw2_w = rng.standard_normal((d_model, d_model)) * scale
    pw2_b = rng.standard_normal(d_model) * 0.05
    return {
        "n_heads": int(n_heads),
        # Macaron FFN 1 (half-step 0.5)
        "ffn1_ln_g": np.ones(d_model, dtype=np.float64),
        "ffn1_ln_b": np.zeros(d_model, dtype=np.float64),
        "ffn1_w1": rng.standard_normal((d_model, d_ff)) * scale,
        "ffn1_b1": rng.standard_normal(d_ff) * 0.05,
        "ffn1_w2": rng.standard_normal((d_ff, d_model)) * scale_ff,
        "ffn1_b2": rng.standard_normal(d_model) * 0.05,
        # RelPosMHSA
        "ln1_g": np.ones(d_model, dtype=np.float64),
        "ln1_b": np.zeros(d_model, dtype=np.float64),
        "w_q": rng.standard_normal((d_model, d_model)) * scale,
        "w_k": rng.standard_normal((d_model, d_model)) * scale,
        "w_v": rng.standard_normal((d_model, d_model)) * scale,
        "w_p": rng.standard_normal((d_model, d_model)) * (1.25 * scale),
        "pos_bias_u": rng.standard_normal((n_heads, d_head)) * 0.5,
        "pos_bias_v": rng.standard_normal((n_heads, d_head)) * 0.9,
        "w_o": rng.standard_normal((d_model, d_model)) * (1.2 * scale),
        # Conformer ConvMod (PW1 D->2D + GLU + Causal DWConv1D + LN + SiLU + PW2 D->D)
        "ln2_g": np.ones(d_model, dtype=np.float64),
        "ln2_b": np.zeros(d_model, dtype=np.float64),
        "pw1_w": rng.standard_normal((d_model, 2 * d_model)) * scale,
        "pw1_b": rng.standard_normal(2 * d_model) * 0.05,
        "dw_w": rng.standard_normal((d_model, conv_kernel)) * (1.0 / math.sqrt(conv_kernel)),
        "dw_b": rng.standard_normal(d_model) * 0.05,
        "conv_norm_g": np.ones(d_model, dtype=np.float64),
        "conv_norm_b": np.zeros(d_model, dtype=np.float64),
        "pw2_w": pw2_w,
        "pw2_b": pw2_b,
        # Legacy aliases kept for backwards-compatible parameter inspection
        "pw_w": pw2_w,
        "pw_b": pw2_b,
        # Macaron FFN 2 (half-step 0.5) + Final LayerNorm
        "ffn2_ln_g": np.ones(d_model, dtype=np.float64),
        "ffn2_ln_b": np.zeros(d_model, dtype=np.float64),
        "ffn2_w1": rng.standard_normal((d_model, d_ff)) * scale,
        "ffn2_b1": rng.standard_normal(d_ff) * 0.05,
        "ffn2_w2": rng.standard_normal((d_ff, d_model)) * scale_ff,
        "ffn2_b2": rng.standard_normal(d_model) * 0.05,
        "final_ln_g": np.ones(d_model, dtype=np.float64),
        "final_ln_b": np.zeros(d_model, dtype=np.float64),
    }


def rel_pos_mhsa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    w_p: np.ndarray,
    pos_bias_u: np.ndarray,
    pos_bias_v: np.ndarray,
    w_o: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    cache_offset: int = 0,
) -> np.ndarray:
    """Compute Transformer-XL / Conformer Relative-Position MHSA output ``(L_q, D)``.

    Args:
        q: Query tensor of shape ``(H, L_q, Dh)``.
        k: Key tensor of shape ``(H, L_k, Dh)`` (may include ``cache_offset`` historical frames).
        v: Value tensor of shape ``(H, L_k, Dh)``.
        w_p: Linear projection for relative positional encodings, shape ``(D, D)``.
        pos_bias_u: Global content bias ``u``, shape ``(H, Dh)``.
        pos_bias_v: Global position bias ``v``, shape ``(H, Dh)``.
        w_o: Output linear projection, shape ``(D, D)``.
        mask: Optional boolean mask broadcastable to ``(H, L_q, L_k)``.
        cache_offset: Number of cached left-context frames prepended to ``k``/``v``.
    """
    n_heads, l_q, d_head = q.shape
    l_k = k.shape[1]
    d_model = n_heads * d_head

    pe = sinusoidal_rel_pos_emb(l_k, d_model)  # (2*L_k - 1, D)
    p = (pe @ w_p).reshape(2 * l_k - 1, n_heads, d_head).transpose(1, 0, 2)  # (H, 2*L_k - 1, Dh)

    q_u = q + pos_bias_u[:, None, :]
    q_v = q + pos_bias_v[:, None, :]
    ac = np.matmul(q_u, k.transpose(0, 2, 1))
    bd_raw = np.matmul(q_v, p.transpose(0, 2, 1))
    bd = rel_shift(bd_raw, key_len=l_k, cache_offset=cache_offset)

    scores = (ac + bd) / math.sqrt(d_head)
    attn_w = _stable_masked_softmax(scores, mask=mask)
    ctx = np.matmul(attn_w, v).transpose(1, 0, 2).reshape(l_q, d_model)
    return ctx @ w_o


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
    """Reference full-sequence Conformer forward using chunk-causal RelPosMHSA and causal ConvMod."""
    seq = np.asarray(x, dtype=np.float64)
    if seq.ndim != 2 or not np.all(np.isfinite(seq)):
        raise ValueError("x must be a finite 2D array of shape (T, D)")
    t_len, d_model = seq.shape
    n_heads = int(params["n_heads"])
    d_head = d_model // n_heads

    # 1. First Macaron Half-Step FFN
    x_tilde = seq + 0.5 * _macaron_ffn(
        seq,
        params["ffn1_ln_g"],
        params["ffn1_ln_b"],
        params["ffn1_w1"],
        params["ffn1_b1"],
        params["ffn1_w2"],
        params["ffn1_b2"],
    )

    # 2. Pre-LN Chunk-Causal RelPosMHSA
    h1 = _layer_norm(x_tilde, params["ln1_g"], params["ln1_b"])
    q = (h1 @ params["w_q"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)  # (H, T, Dh)
    k = (h1 @ params["w_k"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)
    v = (h1 @ params["w_v"]).reshape(t_len, n_heads, d_head).transpose(1, 0, 2)

    mask = build_chunk_causal_mask(t_len, chunk_size, left_context, right_context)
    attn_out = rel_pos_mhsa(
        q,
        k,
        v,
        params["w_p"],
        params["pos_bias_u"],
        params["pos_bias_v"],
        params["w_o"],
        mask=mask[None, :, :],
        cache_offset=0,
    )
    y_attn = x_tilde + attn_out

    # 3. Pre-LN Conformer ConvMod: PW1 (D->2D) + GLU + Strictly Causal DWConv1D + LN + SiLU + PW2 (D->D)
    u1 = _layer_norm(y_attn, params["ln2_g"], params["ln2_b"])
    pw1 = u1 @ params["pw1_w"] + params["pw1_b"]
    u2 = pw1[:, :d_model] * _sigmoid(pw1[:, d_model:])

    dw_w = params["dw_w"]  # (D, Kc)
    k_c = dw_w.shape[1]
    pad = k_c - 1
    u2_pad = np.pad(u2, ((pad, 0), (0, 0)), mode="constant", constant_values=0.0)
    dw_out = np.broadcast_to(params["dw_b"], (t_len, d_model)).copy()
    for r in range(k_c):
        dw_out += u2_pad[r : r + t_len, :] * dw_w[:, r][None, :]
    u4 = _silu(_layer_norm(dw_out, params["conv_norm_g"], params["conv_norm_b"]))
    conv_out = u4 @ params["pw2_w"] + params["pw2_b"]
    y_conv = y_attn + conv_out

    # 4. Second Macaron Half-Step FFN + Final LayerNorm
    y_ffn2 = y_conv + 0.5 * _macaron_ffn(
        y_conv,
        params["ffn2_ln_g"],
        params["ffn2_ln_b"],
        params["ffn2_w1"],
        params["ffn2_b1"],
        params["ffn2_w2"],
        params["ffn2_b2"],
    )
    return _layer_norm(y_ffn2, params["final_ln_g"], params["final_ln_b"])


def streaming_chunk_block(
    x: np.ndarray,
    params: dict,
    chunk_size: int,
    left_context: int,
    right_context: int = 0,
    *,
    wrong_offset: bool = False,
) -> tuple[np.ndarray, dict]:
    """Streaming chunk-by-chunk Conformer forward using KV and DWConv1D Ring-Buffers.

    Args:
        x: Input sequence of shape ``(T, D)``.
        params: Conformer block parameter dictionary from :func:`_init_block_params`.
        chunk_size: Main chunk size ``C_M``.
        left_context: KV ring-buffer capacity ``C_L``.
        right_context: Optional right lookahead frames ``C_R`` (never committed to cache).
        wrong_offset: Counterexample toggle. When ``False`` (default), passes dynamic
            ``cache_offset = k_hist.shape[0]`` into RelPosMHSA for ``< 1e-12`` parity with
            :func:`full_sequence_chunk_block`. When ``True``, omits the historical cache
            offset (``cache_offset = 0``), reproducing the real-world streaming relative
            position shift bug (``max_abs_diff > 0.25``).

    Returns:
        ``(output, cache_stats)``.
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

        # 1. First Macaron Half-Step FFN (strictly pointwise over [start, look_end))
        x_win = seq[start:look_end]
        x_tilde_win = x_win + 0.5 * _macaron_ffn(
            x_win,
            params["ffn1_ln_g"],
            params["ffn1_ln_b"],
            params["ffn1_w1"],
            params["ffn1_b1"],
            params["ffn1_w2"],
            params["ffn1_b2"],
        )
        x_tilde_main = x_tilde_win[:main_len]

        # 2. Pre-LN RelPosMHSA with KV Ring-Buffer and dynamic cache_offset alignment
        h1_win = _layer_norm(x_tilde_win, params["ln1_g"], params["ln1_b"])
        h1_main = h1_win[:main_len]

        q_main = (h1_main @ params["w_q"]).reshape(main_len, n_heads, d_head).transpose(1, 0, 2)  # (H, Lm, Dh)
        k_win = (h1_win @ params["w_k"]).reshape(look_end - start, n_heads, d_head)  # (Lw, H, Dh)
        v_win = (h1_win @ params["w_v"]).reshape(look_end - start, n_heads, d_head)

        k_hist = k_ring.read_ordered()  # (L_hist, H, Dh)
        v_hist = v_ring.read_ordered()
        hist_len = int(k_hist.shape[0])
        k_cat = np.concatenate((k_hist, k_win), axis=0).transpose(1, 0, 2)  # (H, L_tot, Dh)
        v_cat = np.concatenate((v_hist, v_win), axis=0).transpose(1, 0, 2)
        max_kv_window = max(max_kv_window, int(k_cat.shape[1]))

        eff_offset = 0 if wrong_offset else hist_len
        attn_out = rel_pos_mhsa(
            q_main,
            k_cat,
            v_cat,
            params["w_p"],
            params["pos_bias_u"],
            params["pos_bias_v"],
            params["w_o"],
            mask=None,
            cache_offset=eff_offset,
        )
        y_attn_chunk = x_tilde_main + attn_out

        # Commit ONLY main chunk frames [start, end) to KV ring buffer (right lookahead is not committed).
        k_ring.push(k_win[:main_len])
        v_ring.push(v_win[:main_len])

        # 3. Pre-LN Conformer ConvMod (PW1 D->2D + GLU + Causal DWConv1D via Conv Ring-Buffer + LN + SiLU + PW2)
        u1_chunk = _layer_norm(y_attn_chunk, params["ln2_g"], params["ln2_b"])
        pw1_chunk = u1_chunk @ params["pw1_w"] + params["pw1_b"]
        u2_chunk = pw1_chunk[:, :d_model] * _sigmoid(pw1_chunk[:, d_model:])

        conv_hist = conv_ring.read_ordered()  # (Kc - 1, D)
        u2_cat = np.concatenate((conv_hist, u2_chunk), axis=0)  # (Kc - 1 + Lm, D)
        dw_out = np.broadcast_to(params["dw_b"], (main_len, d_model)).copy()
        for r in range(k_c):
            dw_out += u2_cat[r : r + main_len, :] * dw_w[:, r][None, :]
        conv_ring.push(u2_chunk)

        u4_chunk = _silu(_layer_norm(dw_out, params["conv_norm_g"], params["conv_norm_b"]))
        conv_out = u4_chunk @ params["pw2_w"] + params["pw2_b"]
        y_conv_chunk = y_attn_chunk + conv_out

        # 4. Second Macaron Half-Step FFN + Final LayerNorm
        y_ffn2_chunk = y_conv_chunk + 0.5 * _macaron_ffn(
            y_conv_chunk,
            params["ffn2_ln_g"],
            params["ffn2_ln_b"],
            params["ffn2_w1"],
            params["ffn2_b1"],
            params["ffn2_w2"],
            params["ffn2_b2"],
        )
        outputs.append(_layer_norm(y_ffn2_chunk, params["final_ln_g"], params["final_ln_b"]))

    full_out = np.concatenate(outputs, axis=0)
    stats = {
        "n_chunks": int(n_chunks),
        "kv_ring_capacity": int(left_context),
        "kv_ring_final_size": int(k_ring.size),
        "conv_ring_capacity": int(k_c - 1),
        "conv_ring_final_size": int(conv_ring.size),
        "max_kv_window_frames": int(max_kv_window),
        "wrong_offset": bool(wrong_offset),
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

    y_stream_wrong, _ = streaming_chunk_block(
        x, params, chunk_size=4, left_context=8, right_context=0, wrong_offset=True
    )
    diff_wrong = float(np.max(np.abs(y_full_r0 - y_stream_wrong)))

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
        "max_abs_diff_wrong_offset_cr0": diff_wrong,
        "kv_ring_capacity": stats_r0["kv_ring_capacity"],
        "conv_ring_capacity": stats_r0["conv_ring_capacity"],
        "max_kv_window_cr0": stats_r0["max_kv_window_frames"],
        "max_kv_window_cr2": stats_r2["max_kv_window_frames"],
    }


__all__ = [
    "build_chunk_causal_mask",
    "sinusoidal_rel_pos_emb",
    "rel_shift",
    "rel_pos_mhsa",
    "full_sequence_chunk_block",
    "streaming_chunk_block",
    "run_demo",
]
