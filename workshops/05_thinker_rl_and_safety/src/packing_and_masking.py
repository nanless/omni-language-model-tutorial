"""Workshop 5 (WS05-01): cu_seqlens block-diagonal causal packing and labels=-100 isolation."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def build_cu_seqlens_mask(cu_seqlens: Sequence[int]) -> np.ndarray:
    """Build exact block-diagonal lower-triangular boolean attention mask from ``cu_seqlens``."""
    bounds = [int(x) for x in cu_seqlens]
    if len(bounds) < 2 or bounds[0] != 0 or any(b <= a for a, b in zip(bounds[:-1], bounds[1:])):
        raise ValueError(f"Invalid cu_seqlens: {cu_seqlens!r}")
    total = bounds[-1]
    mask = np.zeros((total, total), dtype=bool)
    for start, end in zip(bounds[:-1], bounds[1:]):
        length = end - start
        mask[start:end, start:end] = np.tril(np.ones((length, length), dtype=bool))
    return mask


def causal_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy scaled dot-product attention returning ``(output, attn_weights)``."""
    scale = 1.0 / np.sqrt(float(q.shape[-1]))
    logits = (q @ k.T) * scale
    masked_logits = np.where(mask, logits, -1e9)
    shifted = masked_logits - np.max(masked_logits, axis=-1, keepdims=True)
    exp_w = np.where(mask, np.exp(shifted), 0.0)
    probs = exp_w / np.sum(exp_w, axis=-1, keepdims=True)
    return probs @ v, probs


def verify_cu_seqlens_packing(
    lengths: Sequence[int] = (4, 6),
    d_head: int = 8,
    seed: int = 20260501,
) -> dict[str, Any]:
    """Verify packed block-diagonal causal attention matches independent per-sample forward."""
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + int(length))
    total = cu[-1]
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(total, d_head))
    k = rng.normal(size=(total, d_head))
    v = rng.normal(size=(total, d_head))

    blk_mask = build_cu_seqlens_mask(cu)
    naive_mask = np.tril(np.ones((total, total), dtype=bool))

    out_packed, attn_packed = causal_attention(q, k, v, blk_mask)
    split_outs = []
    for s, e in zip(cu[:-1], cu[1:]):
        sub_mask = np.tril(np.ones((e - s, e - s), dtype=bool))
        sub_out, _ = causal_attention(q[s:e], k[s:e], v[s:e], sub_mask)
        split_outs.append(sub_out)
    out_split = np.vstack(split_outs)

    max_diff = float(np.max(np.abs(out_packed - out_split)))
    valid_pairs = int(np.sum(blk_mask))
    leaked_pairs = int(np.sum(naive_mask & (~blk_mask)))
    return {
        "cu_seqlens": cu,
        "lengths": [int(x) for x in lengths],
        "valid_attention_pairs": valid_pairs,
        "leaked_attention_pairs_if_unmasked": leaked_pairs,
        "max_abs_diff_vs_split": max_diff,
        "attn_weights": attn_packed,
        "passed": bool(max_diff < 1e-12),
    }


def verify_labels_minus100_isolation(
    prefix_len: int = 4,
    reply_len: int = 6,
    vocab_size: int = 16,
    d_head: int = 8,
    seed: int = 20260502,
) -> dict[str, Any]:
    """Verify ``labels=-100`` zeros loss gradients on audio prefix while keeping attention > 0."""
    total = prefix_len + reply_len
    rng = np.random.default_rng(seed)
    labels = np.array([-100] * prefix_len + list(rng.integers(0, vocab_size, size=reply_len)), dtype=np.int64)
    logits = rng.normal(size=(total, vocab_size))

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    valid_mask = labels != -100
    n_valid = int(np.sum(valid_mask))
    loss = float(-np.mean(np.log(probs[valid_mask, labels[valid_mask]] + 1e-15)))

    grad_logits = np.zeros_like(logits)
    grad_logits[valid_mask] = probs[valid_mask]
    grad_logits[valid_mask, labels[valid_mask]] -= 1.0
    grad_logits /= float(n_valid)

    masked_grad_max = float(np.max(np.abs(grad_logits[~valid_mask])))
    reply_grad_norm = float(np.linalg.norm(grad_logits[valid_mask]))

    # Causal attention from reply tokens to prefix (labels=-100) audio tokens stays strictly > 0
    q = rng.normal(size=(total, d_head))
    k = rng.normal(size=(total, d_head))
    v = rng.normal(size=(total, d_head))
    causal_mask = np.tril(np.ones((total, total), dtype=bool))
    _, attn = causal_attention(q, k, v, causal_mask)
    reply_to_prefix_attn_mass = attn[prefix_len:, :prefix_len].sum(axis=-1)
    min_reply_to_prefix_attn = float(np.min(reply_to_prefix_attn_mass))

    return {
        "prefix_len": prefix_len,
        "reply_len": reply_len,
        "loss": round(loss, 6),
        "masked_grad_max_abs": masked_grad_max,
        "reply_grad_l2": round(reply_grad_norm, 6),
        "min_reply_to_prefix_attn": round(min_reply_to_prefix_attn, 6),
        "passed": bool(masked_grad_max == 0.0 and reply_grad_norm > 0.0 and min_reply_to_prefix_attn > 0.0),
    }
