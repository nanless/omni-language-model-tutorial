"""Chapter 2 SSL objectives and five cross-modal adapter architectures (pure NumPy, zero GPU).

Pedagogical Map (Ch 02 §2.3–§2.4, ``chapters/02_acoustic-frontends-ssl.md``):
- §2.3.1 (Eq. 2-19..2-20): Deterministic Lloyd's k-means++ with monotonic inertia & cluster purity.
- §2.3.2 (Eq. 2-21..2-23): wav2vec 2.0 masked contrastive InfoNCE & HuBERT masked cluster CE.
- §2.4.1–§2.4.5 (Eq. 2-26..2-34): Five cross-modal projector / adapter architectures:
    1. Frame-Stack MLP (Eq. 2-27: SLAM-ASR, Ultravox, AF3)
    2. Strided Conv1D / AvgPool causal / centered downsampler (Eq. 2-28: Qwen2-Audio)
    3. Window-Level Q-Former cross-attention resampler (Eq. 2-29: SALMONN)
    4. CIF / C-Former adaptive soft-integration with exact mass conservation (Eq. 2-30..2-31)
    5. Gated Cross-Attention XATTN-Dense with zero-init identity (Eq. 2-32)
  plus 10-minute attention-pair & KV-cache cost comparator (Eq. 2-33..2-34).

Epistemic Layer:
- ``[Exact Algorithm]`` across all SSL loss functions, Lloyd's k-means, and 5 adapter forwards.
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    cross_entropy,
    kv_cache_bytes,
    scaled_dot_product_attention,
    stable_softmax,
)


# ---------------------------------------------------------------------------
# 1. Deterministic k-means Objective & Cluster Purity
# ---------------------------------------------------------------------------

def kmeans_fit_deterministic(
    x: np.ndarray,
    k: int,
    n_iters: int = 20,
    seed: int = 2026,
) -> dict:
    """[Exact Algorithm] Deterministic Lloyd's k-means++ on ``x (T, D)`` (Ch 02 §2.3.1, Eq. 2-19).

    Every assignment + centroid update step is guaranteed non-increasing in squared inertia.
    """
    data = np.asarray(x, dtype=np.float64)  # (T, D)
    if data.ndim != 2 or data.shape[0] < k or k < 1:
        raise ValueError("require 2D x with T >= k >= 1")
    rng = np.random.default_rng(seed)
    # Deterministic k-means++ seeding avoids empty/merged clusters on well-separated data
    centers = np.empty((k, data.shape[1]), dtype=np.float64)  # (K, D)
    first_idx = int(rng.integers(0, data.shape[0]))
    centers[0] = data[first_idx]
    min_sq_dist = np.sum((data - centers[0]) ** 2, axis=-1)
    for c in range(1, k):
        total = float(np.sum(min_sq_dist))
        if total <= 1e-18:
            next_idx = int(rng.integers(0, data.shape[0]))
        else:
            probs = min_sq_dist / total
            next_idx = int(rng.choice(data.shape[0], p=probs))
        centers[c] = data[next_idx]
        d_new = np.sum((data - centers[c]) ** 2, axis=-1)
        min_sq_dist = np.minimum(min_sq_dist, d_new)

    inertia_history: list[float] = []
    assign = np.zeros(data.shape[0], dtype=int)
    for _ in range(n_iters):
        dists = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=-1)
        inertia = float(np.sum(dists[np.arange(data.shape[0]), assign]))
        inertia_history.append(inertia)

        new_centers = centers.copy()
        for c in range(k):
            members = data[assign == c]
            if members.shape[0] > 0:
                new_centers[c] = np.mean(members, axis=0)
        if np.allclose(new_centers, centers, atol=1e-12, rtol=0.0):
            centers = new_centers
            break
        centers = new_centers

    # Final inertia after last centroid update
    final_dists = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    assign = np.argmin(final_dists, axis=-1)
    final_inertia = float(np.sum(final_dists[np.arange(data.shape[0]), assign]))
    if not inertia_history or final_inertia < inertia_history[-1]:
        inertia_history.append(final_inertia)

    return {
        "centers": centers,
        "assignments": assign,
        "inertia": final_inertia,
        "inertia_history": inertia_history,
    }


def cluster_purity(cluster_ids: np.ndarray, true_labels: np.ndarray) -> float:
    """[Exact Algorithm] Cluster purity ``(1/T) sum_c max_a |{t: z_t=c, y_t=a}|`` (Ch 02 §2.3.1, Eq. 2-20)."""
    z = np.asarray(cluster_ids, dtype=int)
    y = np.asarray(true_labels, dtype=int)
    if z.ndim != 1 or z.shape != y.shape or z.size == 0:
        raise ValueError("cluster_ids and true_labels must be non-empty 1D arrays of equal length")
    total_correct = 0
    for c in np.unique(z):
        vals, counts = np.unique(y[z == c], return_counts=True)
        total_correct += int(np.max(counts))
    return total_correct / float(z.size)


# ---------------------------------------------------------------------------
# 2. SSL Masked Contrastive InfoNCE (wav2vec 2.0) & Masked CE (HuBERT)
# ---------------------------------------------------------------------------

def _cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine similarity between a (..., D) and b (..., D) along last axis."""
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    return np.sum((a / np.maximum(na, eps)) * (b / np.maximum(nb, eps)), axis=-1)


def wav2vec2_infonce_loss(
    context: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
    temperature: float = 0.1,
) -> tuple[float, np.ndarray]:
    """[Exact Algorithm] Masked-frame contrastive InfoNCE loss (Ch 02 §2.3.2, Eq. 2-21 & 2-22).

    Shapes:
        context:   ``(M, D)`` contextualized Transformer outputs at masked frames
        positives: ``(M, D)`` true quantized targets at masked frames
        negatives: ``(M, N_neg, D)`` distractor quantized targets per masked frame
    Returns:
        ``(mean_loss_nats, per_frame_losses (M,))``
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    c = np.asarray(context, dtype=np.float64)
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if c.ndim != 2 or pos.shape != c.shape or neg.ndim != 3 or neg.shape[0] != c.shape[0] or neg.shape[2] != c.shape[1]:
        raise ValueError("shape mismatch among context, positives, and negatives")

    sim_pos = _cosine_sim(c, pos)[:, None]  # (M, 1)
    sim_neg = _cosine_sim(c[:, None, :], neg)  # (M, N_neg)
    logits = np.concatenate([sim_pos, sim_neg], axis=1) / temperature  # positive is index 0
    losses = np.array([cross_entropy(logits[i], target_index=0) for i in range(c.shape[0])], dtype=np.float64)
    return float(np.mean(losses)), losses


def hubert_masked_ce_loss(
    context: np.ndarray,
    proj_w: np.ndarray,
    codebook: np.ndarray,
    target_clusters: np.ndarray,
    mask: np.ndarray,
    temperature: float = 0.1,
) -> float:
    """[Exact Algorithm] HuBERT masked discrete cluster cross-entropy (Ch 02 §2.3.2, Eq. 2-23).

    Shapes:
        context:         ``(T, D_ctx)``
        proj_w:          ``(D_ctx, D_emb)``
        codebook:        ``(K, D_emb)``
        target_clusters: ``(T,)`` integer cluster IDs in ``[0, K-1]``
        mask:            ``(T,)`` boolean mask (True = masked frame scored in loss)
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    c = np.asarray(context, dtype=np.float64)
    w = np.asarray(proj_w, dtype=np.float64)
    e = np.asarray(codebook, dtype=np.float64)
    y = np.asarray(target_clusters, dtype=int)
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        raise ValueError("mask must select at least one masked frame")

    projected = c[m] @ w  # (M, D_emb)
    sims = _cosine_sim(projected[:, None, :], e[None, :, :]) / temperature  # (M, K)
    targets = y[m]
    losses = [cross_entropy(sims[i], int(targets[i])) for i in range(projected.shape[0])]
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# 3. Five Cross-Modal Projector / Adapter Architectures (Pure NumPy)
# ---------------------------------------------------------------------------

def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def frame_stack_mlp_adapter(
    h: np.ndarray,
    stack_factor: int,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    *,
    pad_tail: bool = True,
) -> np.ndarray:
    """[Exact Algorithm] Adapter 1: Frame-Stack + 2-layer GELU MLP (Ch 02 §2.4.1, Eq. 2-27).

    Input ``h (B, T, d_a)`` -> stacked ``(B, T_out, r * d_a)`` -> output ``(B, T_out, d_llm)``.
    """
    arr = np.asarray(h, dtype=np.float64)
    if arr.ndim != 3 or stack_factor < 1:
        raise ValueError("h must have shape (B, T, d_a) and stack_factor >= 1")
    bsz, t_len, d_a = arr.shape
    rem = t_len % stack_factor
    if rem != 0:
        if pad_tail:
            pad_len = stack_factor - rem
            arr = np.pad(arr, ((0, 0), (0, pad_len), (0, 0)), mode="constant")
        else:
            arr = arr[:, : t_len - rem, :]
    t_out = arr.shape[1] // stack_factor
    stacked = arr.reshape(bsz, t_out, stack_factor * d_a)
    hidden = _gelu(stacked @ w1 + b1)
    return hidden @ w2 + b2


def strided_conv1d_adapter(
    h: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int = 2,
    *,
    causal: bool = False,
    flush_tail: bool = False,
) -> np.ndarray:
    """[Exact Algorithm] Adapter 2: Strided Conv1D downsampler (Ch 02 §2.4.2, Eq. 2-28).

    Input ``h (B, T, d_a)``, ``weight (d_llm, d_a, k)``, ``bias (d_llm,)`` -> ``(B, T_out, d_llm)``.
    Causal windows end at multiples of stride. At end of stream only, ``flush_tail=True``
    extends the signal with zeros to the next endpoint if necessary. Calling this
    stateless function per chunk would reset both history and stride phase.
    """
    arr = np.asarray(h, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    if arr.ndim != 3 or w.ndim != 3 or stride < 1:
        raise ValueError("invalid shapes for strided_conv1d_adapter")
    bsz, t_len, d_a = arr.shape
    d_llm, d_in, k = w.shape
    if d_in != d_a or b.shape != (d_llm,):
        raise ValueError("channel mismatch in strided_conv1d_adapter")

    if flush_tail and (not causal or k < stride):
        raise ValueError("flush_tail requires causal windows with kernel size >= stride")
    if causal:
        p_left = k - 1
        p_right = (1 - t_len) % stride if flush_tail and t_len else 0
    else:
        p_left = (k - 1) // 2
        p_right = (k - 1) - p_left
    padded = np.pad(arr, ((0, 0), (p_left, p_right), (0, 0)), mode="constant")
    t_out = (t_len + p_left + p_right - k) // stride + 1
    out = np.zeros((bsz, t_out, d_llm), dtype=np.float64)
    for out_t in range(t_out):
        start = out_t * stride
        patch = padded[:, start : start + k, :]  # (B, k, d_a)
        # Contract (B, k, d_a) with (d_llm, d_a, k) -> (B, d_llm)
        out[:, out_t, :] = np.einsum("bka,oak->bo", patch, w) + b
    return out


def window_qformer_adapter(
    h: np.ndarray,
    queries: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    window_size: int = 17,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """[Exact Algorithm] Adapter 3: Window-Level Q-Former resampler (Ch 02 §2.4.3, Eq. 2-29).

    Input ``h (B, T, d_a)``, ``queries (N_q, d_q)`` -> ``(B, M_w * N_q, d_llm)``.
    """
    arr = np.asarray(h, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    if arr.ndim != 3 or q.ndim != 2 or window_size < 1:
        raise ValueError("invalid shapes for window_qformer_adapter")
    bsz, t_len, d_a = arr.shape
    n_q, d_q = q.shape
    n_windows = math.ceil(t_len / window_size)
    pad_len = n_windows * window_size - t_len
    if pad_len > 0:
        arr = np.pad(arr, ((0, 0), (0, pad_len), (0, 0)), mode="constant")

    d_llm = w_o.shape[1]
    out = np.zeros((bsz, n_windows * n_q, d_llm), dtype=np.float64)
    b0_weights: list[np.ndarray] = []

    for b_idx in range(bsz):
        for w_idx in range(n_windows):
            win_h = arr[b_idx, w_idx * window_size : (w_idx + 1) * window_size, :]  # (W, d_a)
            # Only attend to valid (non-padded) frames in the last window
            valid_len = min(window_size, t_len - w_idx * window_size)
            win_valid = win_h[:valid_len]
            k_mat = win_valid @ w_k
            v_mat = win_valid @ w_v
            ctx, attn_w = scaled_dot_product_attention(q, k_mat, v_mat, causal=False)
            out[b_idx, w_idx * n_q : (w_idx + 1) * n_q, :] = ctx @ w_o
            if b_idx == 0:
                b0_weights.append(attn_w)
    return out, b0_weights


def cif_adapter(
    h: np.ndarray,
    w_proj: np.ndarray,
    *,
    w_alpha: np.ndarray | None = None,
    b_alpha: float = 0.0,
    alphas: np.ndarray | None = None,
    beta: float = 1.0,
) -> dict:
    """[Exact Algorithm] Adapter 4: Continuous Integrate-and-Fire (CIF) projector (Ch 02 §2.4.4, Eq. 2-30 & 2-31).

    Operates on a single utterance ``h (T, d_a)`` with firing weights ``alphas (T,)``
    and threshold ``beta > 0``. Uses a ``while`` loop so even when ``beta < 1.0`` and a
    single frame's ``alpha_t`` triggers multiple firings, every emitted vector stays strictly
    inside the convex hull of ``h`` and satisfies ``num_emitted * beta + residual == sum(alphas)``.
    """
    arr = np.asarray(h, dtype=np.float64)
    if arr.ndim != 2 or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError("h must have shape (T, d_a) and beta must be finite and > 0")
    t_len, d_a = arr.shape
    if alphas is None:
        if w_alpha is None:
            raise ValueError("provide either explicit alphas or w_alpha")
        a_vec = _sigmoid(arr @ np.asarray(w_alpha, dtype=np.float64) + b_alpha)
    else:
        a_vec = np.asarray(alphas, dtype=np.float64)
        if a_vec.shape != (t_len,) or not np.all(np.isfinite(a_vec)) or np.any(a_vec < 0.0):
            raise ValueError("alphas must have shape (T,) with finite non-negative entries")

    accum_a = 0.0
    accum_c = np.zeros(d_a, dtype=np.float64)
    emitted_raw: list[np.ndarray] = []
    fire_indices: list[int] = []
    tol = min(1e-12, 1e-6 * beta)

    for t in range(t_len):
        rem = float(a_vec[t])
        while accum_a + rem >= beta - tol:
            need = max(0.0, beta - accum_a)
            take = min(rem, need)
            denom = accum_a + take
            token_vec = (accum_c + take * arr[t]) / denom
            emitted_raw.append(token_vec)
            fire_indices.append(t)
            rem = max(0.0, rem - take)
            accum_a = 0.0
            accum_c = np.zeros(d_a, dtype=np.float64)
        if rem > 0.0:
            accum_a += rem
            accum_c += rem * arr[t]

    if emitted_raw:
        emitted_mat = np.stack(emitted_raw, axis=0)
        projected = emitted_mat @ np.asarray(w_proj, dtype=np.float64)
    else:
        emitted_mat = np.zeros((0, d_a), dtype=np.float64)
        projected = np.zeros((0, np.asarray(w_proj).shape[1]), dtype=np.float64)

    return {
        "alphas": a_vec,
        "emitted_raw": emitted_mat,
        "projected": projected,
        "fire_indices": fire_indices,
        "residual_weight": accum_a,
        "total_alpha": float(np.sum(a_vec)),
    }


def gated_cross_attention_adapter(
    x_text: np.ndarray,
    z_audio: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    gate_gamma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Adapter 5: Gated Cross-Attention XATTN-Dense (Ch 02 §2.4.5, Eq. 2-32).

    Shapes: ``x_text (B, L_txt, d_llm)``, ``z_audio (B, T_a, d_llm)``.
    Why ``tanh(0) == 0`` matters: initializing ``gate_gamma=0.0`` guarantees exact
    identity preservation ``y_text == x_text`` at step 0, protecting frozen LLM text priors.
    """
    xt = np.asarray(x_text, dtype=np.float64)
    za = np.asarray(z_audio, dtype=np.float64)
    if xt.ndim != 3 or za.ndim != 3 or xt.shape[0] != za.shape[0]:
        raise ValueError("x_text and z_audio must be 3D with matching batch size")
    bsz, l_txt, d_llm = xt.shape
    gate = math.tanh(float(gate_gamma))
    out = np.empty_like(xt)
    b0_w = np.empty((l_txt, za.shape[1]), dtype=np.float64)
    for b_idx in range(bsz):
        q = xt[b_idx] @ w_q
        k = za[b_idx] @ w_k
        v = za[b_idx] @ w_v
        ctx, attn_w = scaled_dot_product_attention(q, k, v, causal=False)
        out[b_idx] = xt[b_idx] + gate * (ctx @ w_o)
        if b_idx == 0:
            b0_w = attn_w
    return out, b0_w


# ---------------------------------------------------------------------------
# 4. Sequence-Length, Attention-Pair & KV-Cache Cost Comparator
# ---------------------------------------------------------------------------

def compare_adapter_costs(
    duration_s: float = 600.0,
    encoder_hz: float = 50.0,
    text_tokens: int = 128,
    n_layers: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
) -> list[dict]:
    """[Exact Algorithm] Compare audio tokens, attention pairs & KV VRAM across 5 adapters (Ch 02 §2.4.5, Eq. 2-33 & 2-34)."""
    t_enc = int(round(duration_s * encoder_hz))
    specs = [
        ("Raw 50 Hz (no adapter)", t_enc, "self"),
        ("Frame-Stack MLP (r=4 -> 12.5 Hz)", math.ceil(t_enc / 4), "self"),
        ("Frame-Stack MLP (r=8 -> 6.25 Hz)", math.ceil(t_enc / 8), "self"),
        ("Strided Conv1D (s=4 -> 12.5 Hz)", math.ceil(t_enc / 4), "self"),
        ("Window Q-Former (W=17, Nq=1 -> 2.94 Hz)", math.ceil(t_enc / 17), "self"),
        ("CIF / C-Former (adaptive ~3.5 Hz)", int(round(duration_s * 3.5)), "self"),
        ("Gated Cross-Attention (12.5 Hz KV)", math.ceil(t_enc / 4), "cross"),
    ]
    rows: list[dict] = []
    for label, t_aud, attn_kind in specs:
        if attn_kind == "self":
            total_seq = t_aud + text_tokens
            attn_pairs = total_seq * total_seq
            kv_seq = total_seq
        else:
            # Self-attention only over text_tokens; cross-attention is L_txt * T_aud
            attn_pairs = text_tokens * text_tokens + text_tokens * t_aud
            kv_seq = text_tokens  # self-attention KV cache stays independent of audio length
        kv_mib = kv_cache_bytes(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            seq_len=kv_seq,
            batch_size=1,
            bytes_per_elem=bytes_per_elem,
        ) / (1024.0 ** 2)
        rows.append({
            "adapter": label,
            "audio_tokens": t_aud,
            "eff_hz": round(t_aud / duration_s, 2),
            "attn_pairs": attn_pairs,
            "self_kv_mib": round(kv_mib, 2),
        })
    return rows
