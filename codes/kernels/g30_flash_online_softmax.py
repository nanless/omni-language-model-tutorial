"""G30 (Ch22): FlashAttention Safe Online Softmax Blockwise Recurrence.

Implements numerically safe tiled Online Softmax and tiled FlashAttention forward:
- Pure-integer mental-math verification:
  ``s = [0, ln(2), 0, ln(4)]``, ``v = [10, 20, 30, 40]`` -> exact output ``30.0``
  (weights ``[1, 2, 1, 4] / 8``, weighted sum ``240 / 8 = 30``).
- Exact match against full materialized attention softmax to ``< 1e-12``.
- Fully masked ``-inf`` rows produce exact finite ``0.0`` with **0 NaN** and
  **0 RuntimeWarning** (strictly guarded before every subtraction, exp, and division).

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import math
import numpy as np


def online_softmax_1d(
    scores: np.ndarray,
    values: np.ndarray,
    *,
    block_size: int = 2,
) -> dict[str, object]:
    """Single-query safe tiled Online Softmax weighted sum ``sum_j softmax(s)_j * v_j``.

    Maintains running max ``m``, running normalizer ``l``, and unnormalized accumulator
    ``acc`` across blocks of size ``block_size`` without ever materializing full softmax
    weights or raising RuntimeWarnings on all-``-inf`` blocks/rows.
    """
    s = np.asarray(scores, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1D array")
    if v.ndim not in (1, 2) or v.shape[0] != s.size:
        raise ValueError("values must have shape (N,) or (N, D) matching scores")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")

    v_2d = v[:, None] if v.ndim == 1 else v
    d_val = v_2d.shape[1]

    m_prev = -np.inf
    l_prev = 0.0
    acc = np.zeros(d_val, dtype=np.float64)
    trace: list[dict[str, float]] = []

    for start in range(0, s.size, block_size):
        s_blk = s[start : start + block_size]
        v_blk = v_2d[start : start + block_size]

        m_blk = float(np.max(s_blk))
        blk_has_finite = math.isfinite(m_blk)

        if not blk_has_finite:
            # Entire block is -inf: skip without evaluating (-inf) - (-inf).
            trace.append({"start": float(start), "m": m_prev, "l": l_prev})
            continue

        if math.isfinite(m_prev):
            m_new = max(m_prev, m_blk)
            alpha = math.exp(m_prev - m_new)
        else:
            m_new = m_blk
            alpha = 0.0

        # Guarded subtraction: masked entries stay -inf -> exp(-inf) == 0.0 cleanly.
        p_tilde = np.exp(s_blk - m_new)
        l_blk = float(np.sum(p_tilde))
        l_new = alpha * l_prev + l_blk
        acc = alpha * acc + p_tilde @ v_blk

        m_prev = m_new
        l_prev = l_new
        trace.append({"start": float(start), "m": m_prev, "l": l_prev})

    out_2d = acc / l_prev if l_prev > 0.0 else np.zeros(d_val, dtype=np.float64)
    output: float | np.ndarray = float(out_2d[0]) if v.ndim == 1 else out_2d
    return {
        "output": output,
        "running_max": float(m_prev),
        "normalizer": float(l_prev),
        "trace": trace,
    }


def flash_attention_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    block_q: int = 8,
    block_k: int = 8,
    scale: float | None = None,
) -> np.ndarray:
    """Tiled FlashAttention forward pass ``(N_q, d_k) x (N_k, d_k) x (N_k, d_v) -> (N_q, d_v)``.

    Supports arbitrary additive masks (e.g., ``0.0`` for allowed, ``-np.inf`` for masked)
    including completely masked all-``-inf`` query rows with 0 NaN and 0 RuntimeWarning.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if q_arr.ndim != 2 or k_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError("q, k, v must be 2D arrays")
    n_q, d_k = q_arr.shape
    n_k, d_k2 = k_arr.shape
    n_k2, d_v = v_arr.shape
    if d_k != d_k2 or n_k != n_k2:
        raise ValueError("incompatible q, k, v dimensions")
    if block_q < 1 or block_k < 1:
        raise ValueError("block_q and block_k must be >= 1")

    mask_arr: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=np.float64)
        if mask_arr.shape != (n_q, n_k):
            raise ValueError(f"mask shape {mask_arr.shape} must match ({n_q}, {n_k})")

    inv_sqrt_d = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    out = np.zeros((n_q, d_v), dtype=np.float64)

    for q0 in range(0, n_q, block_q):
        q1 = min(q0 + block_q, n_q)
        q_blk = q_arr[q0:q1]
        bq = q1 - q0

        m_prev = np.full(bq, -np.inf, dtype=np.float64)
        l_prev = np.zeros(bq, dtype=np.float64)
        acc = np.zeros((bq, d_v), dtype=np.float64)

        for k0 in range(0, n_k, block_k):
            k1 = min(k0 + block_k, n_k)
            scores = (q_blk @ k_arr[k0:k1].T) * inv_sqrt_d
            if mask_arr is not None:
                scores = scores + mask_arr[q0:q1, k0:k1]

            m_blk = np.max(scores, axis=1)
            blk_finite = np.isfinite(m_blk)
            prev_finite = np.isfinite(m_prev)

            m_new = np.maximum(m_prev, m_blk)
            new_finite = np.isfinite(m_new)
            safe_m_new = np.where(new_finite, m_new, 0.0)

            # Strictly guard every operand BEFORE subtraction so (-inf) - (-inf) never runs.
            prev_diff = np.where(prev_finite, np.where(prev_finite, m_prev, 0.0) - safe_m_new, -np.inf)
            alpha = np.where(prev_finite, np.exp(prev_diff), 0.0)

            # Masked entries remain -inf after subtracting finite safe_m_new -> exp(-inf) == 0.0.
            shifted = scores - safe_m_new[:, None]
            p_tilde = np.where(blk_finite[:, None], np.exp(shifted), 0.0)

            l_new = alpha * l_prev + np.sum(p_tilde, axis=1)
            acc = alpha[:, None] * acc + p_tilde @ v_arr[k0:k1]

            m_prev = m_new
            l_prev = l_new

        has_mass = l_prev > 0.0
        safe_l = np.where(has_mass, l_prev, 1.0)
        out[q0:q1] = np.where(has_mass[:, None], acc / safe_l[:, None], 0.0)

    return out


def exact_attention_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """Full materialized exact Softmax attention reference (safe on all-``-inf`` rows)."""
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    inv_sqrt_d = (1.0 / math.sqrt(float(q_arr.shape[1]))) if scale is None else float(scale)

    scores = (q_arr @ k_arr.T) * inv_sqrt_d
    if mask is not None:
        scores = scores + np.asarray(mask, dtype=np.float64)

    row_max = np.max(scores, axis=1)
    row_finite = np.isfinite(row_max)
    safe_max = np.where(row_finite, row_max, 0.0)
    exp_s = np.where(row_finite[:, None], np.exp(scores - safe_max[:, None]), 0.0)
    denom = np.sum(exp_s, axis=1)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    probs = np.where(denom[:, None] > 0.0, exp_s / safe_denom[:, None], 0.0)
    return probs @ v_arr


def run_demo() -> dict[str, object]:
    """Run G30 integer-30 mental-math, 2D tiled parity, and all-``-inf`` safety demo."""
    # 1. Pure-integer mental-math example: s=[0, ln2, 0, ln4], v=[10, 20, 30, 40] -> 30
    s_toy = np.array([0.0, math.log(2.0), 0.0, math.log(4.0)], dtype=np.float64)
    v_toy = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    toy_res = online_softmax_1d(s_toy, v_toy, block_size=2)

    # 2. 2D FlashAttention tiled forward vs full materialized reference (with causal + all-inf row)
    rng = np.random.default_rng(30)
    n_q, n_k, d_k, d_v = 24, 32, 16, 16
    q = rng.normal(0.0, 1.0, size=(n_q, d_k))
    k = rng.normal(0.0, 1.0, size=(n_k, d_k))
    v = rng.normal(0.0, 1.0, size=(n_k, d_v))

    # Row 0 completely masked (-inf); rows 1..23 causal + sliding mask.
    mask = np.zeros((n_q, n_k), dtype=np.float64)
    mask[0, :] = -np.inf
    for i in range(1, n_q):
        mask[i, i + 1 :] = -np.inf

    out_flash = flash_attention_forward(q, k, v, mask=mask, block_q=6, block_k=7)
    out_exact = exact_attention_reference(q, k, v, mask=mask)
    max_abs_diff = float(np.max(np.abs(out_flash - out_exact)))

    return {
        "kernel_id": "G30",
        "mental_math_30": {
            "output": float(toy_res["output"]),
            "expected": 30.0,
            "abs_err": abs(float(toy_res["output"]) - 30.0),
        },
        "flash_vs_exact": {
            "shape": [n_q, d_v],
            "max_abs_diff": max_abs_diff,
            "all_inf_row_norm": float(np.linalg.norm(out_flash[0])),
            "nan_count": int(np.isnan(out_flash).sum()),
            "inf_count": int(np.isinf(out_flash).sum()),
        },
    }


__all__ = [
    "exact_attention_reference",
    "flash_attention_forward",
    "online_softmax_1d",
    "run_demo",
]
