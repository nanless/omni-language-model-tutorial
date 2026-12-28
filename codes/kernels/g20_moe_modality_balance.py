"""G20 (Ch12): Sparse MoE modality-specific routing & per-modality load-balance loss.

Implements:
1. Standard Switch/GShard load-balance loss ``L = E * sum_e f_e * P_e`` and
   per-modality decoupled load-balance loss
   ``L_bal = sum_m lam_m * E * sum_e f_e^(m) * P_e^(m)``.
2. Modality-specific sparse Top-K MoE router (each modality uses its own router
   projection ``W_r^(m)`` so token-rate-dominant vision/audio streams do not
   drown out text routing).
3. Canonical 90:10 counterexample (90% balanced vision tokens + 10% text tokens
   fully collapsed onto expert 0 with ``P_0^(txt) = 0.90``):
   - Global pooled loss is only ``1.026`` (hiding complete text routing collapse),
   - Per-modality text term immediately exposes ``L_txt = 3.60``.
4. Analytic limits: uniform routing gives ``L == 1.0``; full collapse
   (``f_0 = 1, P_0 = 1``) gives ``L == E``.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=-1, keepdims=True)


def compute_load_balance_loss(
    router_probs: np.ndarray,
    selected_experts: np.ndarray,
    num_experts: int,
) -> dict[str, object]:
    """Compute ``L = E * sum_e f_e * P_e`` on a token pool.

    Args:
        router_probs: ``(N, E)`` router softmax probabilities.
        selected_experts: ``(N,)`` or ``(N, K)`` integer expert indices in ``[0, E)``.
        num_experts: Number of experts ``E``.
    """
    probs = np.asarray(router_probs, dtype=np.float64)
    sel = np.asarray(selected_experts, dtype=np.int64)
    if num_experts < 1:
        raise ValueError("num_experts must be >= 1")
    if probs.ndim != 2 or probs.shape[1] != num_experts:
        raise ValueError(f"router_probs must have shape (N, {num_experts})")
    if probs.shape[0] == 0:
        raise ValueError("router_probs must contain at least 1 token")
    if not np.all(np.isfinite(probs)):
        raise ValueError("router_probs must contain finite values")

    if sel.ndim == 1:
        sel_2d = sel[:, None]
    elif sel.ndim == 2:
        sel_2d = sel
    else:
        raise ValueError("selected_experts must be 1D (N,) or 2D (N, K)")
    if sel_2d.shape[0] != probs.shape[0]:
        raise ValueError("selected_experts batch size must match router_probs")
    if np.any((sel_2d < 0) | (sel_2d >= num_experts)):
        raise ValueError(f"selected_experts must be in [0, {num_experts})")

    # f_e: fraction of routing assignments sent to expert e (sums to 1.0)
    counts = np.bincount(sel_2d.ravel(), minlength=num_experts).astype(np.float64)
    f_e = counts / float(sel_2d.size)
    # P_e: average router probability mass assigned to expert e (sums to 1.0)
    p_e = np.mean(probs, axis=0)
    loss = float(num_experts * np.dot(f_e, p_e))

    return {
        "loss": loss,
        "f_e": f_e,
        "P_e": p_e,
        "num_tokens": int(probs.shape[0]),
    }


def compute_modality_balance_loss(
    router_probs: np.ndarray,
    selected_experts: np.ndarray,
    modality_ids: Sequence[str] | np.ndarray,
    num_experts: int,
    *,
    modality_weights: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Compute decoupled per-modality load-balance loss vs. global pooled loss.

    ``L_bal = sum_m lam_m * E * sum_e f_e^(m) * P_e^(m)``
    where default ``lam_m = 1.0`` for every present modality ``m``.
    """
    probs = np.asarray(router_probs, dtype=np.float64)
    sel = np.asarray(selected_experts, dtype=np.int64)
    mods = np.asarray(list(modality_ids))
    if mods.ndim != 1 or mods.shape[0] != probs.shape[0]:
        raise ValueError("modality_ids must be a 1D sequence matching router_probs length")

    global_res = compute_load_balance_loss(probs, sel, num_experts)

    present_modalities = list(dict.fromkeys(mods.tolist()))
    per_modality: dict[str, dict[str, object]] = {}
    weighted_total = 0.0
    for m in present_modalities:
        mask = mods == m
        res_m = compute_load_balance_loss(probs[mask], sel[mask], num_experts)
        lam_m = 1.0 if modality_weights is None else float(modality_weights.get(str(m), 1.0))
        res_m["weight"] = lam_m
        per_modality[str(m)] = res_m
        weighted_total += lam_m * float(res_m["loss"])

    return {
        "modality_balance_loss": float(weighted_total),
        "global_pooled_loss": float(global_res["loss"]),
        "global_f_e": global_res["f_e"],
        "global_P_e": global_res["P_e"],
        "per_modality": per_modality,
    }


def modality_specific_moe_route(
    x: np.ndarray,
    modality_ids: Sequence[str] | np.ndarray,
    router_weights_by_modality: Mapping[str, np.ndarray],
    *,
    top_k: int = 1,
) -> dict[str, object]:
    """Route tokens through modality-specific linear routers ``x_i @ W_r^(m_i)``.

    Args:
        x: Token hidden states of shape ``(N, D)``.
        modality_ids: Length-``N`` sequence of modality names (e.g. ``"text"``, ``"vision"``).
        router_weights_by_modality: Mapping ``modality -> (D, E)`` router weight matrix.
        top_k: Number of selected experts per token.
    """
    h = np.asarray(x, dtype=np.float64)
    if h.ndim != 2 or not np.all(np.isfinite(h)):
        raise ValueError("x must be a finite 2D array (N, D)")
    n_tokens, d_model = h.shape
    mods = [str(m) for m in modality_ids]
    if len(mods) != n_tokens:
        raise ValueError("modality_ids length must match x.shape[0]")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    num_experts: int | None = None
    for m, w in router_weights_by_modality.items():
        w_arr = np.asarray(w, dtype=np.float64)
        if w_arr.ndim != 2 or w_arr.shape[0] != d_model:
            raise ValueError(f"Router weight for {m!r} must have shape ({d_model}, E)")
        if num_experts is None:
            num_experts = w_arr.shape[1]
        elif w_arr.shape[1] != num_experts:
            raise ValueError("All modality routers must output the same number of experts E")
    if num_experts is None or top_k > num_experts:
        raise ValueError("top_k must satisfy 1 <= top_k <= E")

    logits = np.empty((n_tokens, num_experts), dtype=np.float64)
    for m in set(mods):
        if m not in router_weights_by_modality:
            raise KeyError(f"Missing router weights for modality {m!r}")
        idx = [i for i, val in enumerate(mods) if val == m]
        w_m = np.asarray(router_weights_by_modality[m], dtype=np.float64)
        logits[idx] = h[idx] @ w_m

    probs = _stable_softmax(logits)
    # Deterministic Top-K selection (descending probability, tie-breaking by lowest expert ID)
    order = np.argsort(-probs, axis=1, kind="stable")
    topk_idx = order[:, :top_k]
    topk_probs = np.take_along_axis(probs, topk_idx, axis=1)
    topk_gates = topk_probs / np.sum(topk_probs, axis=1, keepdims=True)

    return {
        "logits": logits,
        "router_probs": probs,
        "selected_experts": topk_idx,
        "dispatch_gates": topk_gates,
        "num_experts": num_experts,
    }


def run_demo() -> dict[str, object]:
    """Run deterministic G20 demo: 90:10 vision/text collapse counterexample & analytic limits."""
    num_experts = 4

    # 1. Analytic 90:10 vision-balanced + text-collapsed counterexample (E = 4)
    # Use 180 vision + 20 text tokens (exact 90:10 ratio, 180 divisible by 4 -> exact 0.25)
    # AND also verify concrete 90 vision + 10 text tokens.
    n_vis_exact, n_txt_exact = 180, 20
    vis_probs_exact = np.full((n_vis_exact, num_experts), 0.25, dtype=np.float64)
    vis_sel_exact = np.tile(np.arange(num_experts, dtype=np.int64), n_vis_exact // num_experts)

    txt_probs_exact = np.tile(
        np.array([0.90, 0.10 / 3.0, 0.10 / 3.0, 0.10 / 3.0], dtype=np.float64),
        (n_txt_exact, 1),
    )
    txt_sel_exact = np.zeros(n_txt_exact, dtype=np.int64)

    res_exact_90_10 = compute_modality_balance_loss(
        np.vstack([vis_probs_exact, txt_probs_exact]),
        np.concatenate([vis_sel_exact, txt_sel_exact]),
        ["vision"] * n_vis_exact + ["text"] * n_txt_exact,
        num_experts=num_experts,
    )

    # Concrete 90-vision + 10-text batch (90 tokens split [22, 23, 23, 22])
    vis_probs_90 = np.full((90, num_experts), 0.25, dtype=np.float64)
    vis_sel_90 = np.concatenate(
        [
            np.full(22, 0, dtype=np.int64),
            np.full(23, 1, dtype=np.int64),
            np.full(23, 2, dtype=np.int64),
            np.full(22, 3, dtype=np.int64),
        ]
    )
    txt_probs_10 = np.tile(
        np.array([0.90, 0.10 / 3.0, 0.10 / 3.0, 0.10 / 3.0], dtype=np.float64),
        (10, 1),
    )
    txt_sel_10 = np.zeros(10, dtype=np.int64)
    res_90_10 = compute_modality_balance_loss(
        np.vstack([vis_probs_90, txt_probs_10]),
        np.concatenate([vis_sel_90, txt_sel_10]),
        ["vision"] * 90 + ["text"] * 10,
        num_experts=num_experts,
    )

    # 2. Analytic uniform (= 1.0) and total collapse (= E) verification
    uniform_res = compute_load_balance_loss(
        np.full((num_experts * 4, num_experts), 1.0 / num_experts),
        np.tile(np.arange(num_experts), 4),
        num_experts=num_experts,
    )
    collapse_probs = np.zeros((16, num_experts), dtype=np.float64)
    collapse_probs[:, 0] = 1.0
    collapse_res = compute_load_balance_loss(
        collapse_probs,
        np.zeros(16, dtype=np.int64),
        num_experts=num_experts,
    )

    return {
        "kernel_id": "G20",
        "num_experts": num_experts,
        "exact_90_10_global_loss": round(res_exact_90_10["global_pooled_loss"], 6),
        "exact_90_10_vision_loss": round(float(res_exact_90_10["per_modality"]["vision"]["loss"]), 6),
        "exact_90_10_text_loss": round(float(res_exact_90_10["per_modality"]["text"]["loss"]), 6),
        "batch_90_10_global_loss": round(res_90_10["global_pooled_loss"], 6),
        "batch_90_10_text_loss": round(float(res_90_10["per_modality"]["text"]["loss"]), 6),
        "batch_90_10_modality_balance_loss": round(res_90_10["modality_balance_loss"], 6),
        "analytic_uniform_loss": uniform_res["loss"],
        "analytic_full_collapse_loss": collapse_res["loss"],
    }


if __name__ == "__main__":
    print(run_demo())
