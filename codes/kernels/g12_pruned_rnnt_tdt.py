"""G12: RNN-T Lattice Flow Conservation, Pruned RNN-T Band (S=5) & TDT Skip Decoding.

Pure-NumPy zero-GPU teaching kernel covering three tightly coupled transducer mechanisms:
1. Full RNN-T (t, u) forward lattice in log domain with explicit probability flow conservation
   across target completion, off-target leak, and premature frame termination.
2. Pruned RNN-T (Kuang et al., k2) band selection keeping S=5 label positions per frame,
   reducing Joiner evaluations from T*(U+1) to T*min(S, U+1).
3. TDT (Token-and-Duration Transducer) skip decoding with strict blank d=0 forbidding
   and renormalization to guarantee loop-free termination (worked example: weights [4, 3, 1]
   => non-blank [0.5, 0.375, 0.125] vs blank-renormalized [0.0, 0.75, 0.25]).
"""

from __future__ import annotations

import json
import math
from typing import Callable, Sequence

import numpy as np

NEG_INF = -np.inf


def _log_softmax_last(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def rnnt_forward_lattice(
    p_blank: np.ndarray,
    p_label: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Compute exact RNN-T (t, u) forward probabilities and verify lattice flow conservation.

    Args:
        p_blank: Array of shape (T, U+1) with transition probabilities for emitting <blank>
                 from node (t, u) -> (t+1, u).
        p_label: Array of shape (T, U) with transition probabilities for emitting target y_{u+1}
                 from node (t, u) -> (t, u+1).

    Returns:
        Dictionary with alpha (T, U+1), log_alpha, target_prob, and flow conservation breakdown:
        total_outflow = target_prob + incomplete_exit_prob + off_target_leak_prob == 1.0.
    """
    pb = np.asarray(p_blank, dtype=np.float64)
    py = np.asarray(p_label, dtype=np.float64)
    if pb.ndim != 2 or py.ndim != 2:
        raise ValueError("p_blank and p_label must be 2D arrays")
    T, U_plus_1 = pb.shape
    U = U_plus_1 - 1
    if py.shape != (T, U):
        raise ValueError(f"p_label must have shape ({T}, {U}), got {py.shape}")
    if np.any(pb < 0.0) or np.any(py < 0.0):
        raise ValueError("transition probabilities must be non-negative")
    if U > 0 and np.any(pb[:, :U] + py > 1.0 + 1e-12):
        raise ValueError("p_blank(t, u) + p_label(t, u) must not exceed 1.0")
    if np.any(pb[:, U] > 1.0 + 1e-12):
        raise ValueError("p_blank(t, U) must not exceed 1.0")

    log_pb = np.where(pb > 0.0, np.log(np.maximum(pb, 1e-300)), NEG_INF)
    log_py = np.where(py > 0.0, np.log(np.maximum(py, 1e-300)), NEG_INF)

    log_alpha = np.full((T, U_plus_1), NEG_INF, dtype=np.float64)
    log_alpha[0, 0] = 0.0

    for t in range(T):
        for u in range(U_plus_1):
            if t == 0 and u == 0:
                continue
            from_left = log_alpha[t - 1, u] + log_pb[t - 1, u] if t > 0 else NEG_INF
            from_down = log_alpha[t, u - 1] + log_py[t, u - 1] if u > 0 else NEG_INF
            if np.isfinite(from_left) and np.isfinite(from_down):
                log_alpha[t, u] = float(np.logaddexp(from_left, from_down))
            elif np.isfinite(from_left):
                log_alpha[t, u] = float(from_left)
            elif np.isfinite(from_down):
                log_alpha[t, u] = float(from_down)

    alpha = np.where(np.isfinite(log_alpha), np.exp(log_alpha), 0.0)

    # Target completion leaves the lattice via blank at (T-1, U).
    target_prob = float(alpha[T - 1, U] * pb[T - 1, U])
    # Incomplete target exits leave via blank at (T-1, u) for u < U.
    incomplete_exit_prob = float(np.sum(alpha[T - 1, :U] * pb[T - 1, :U])) if U > 0 else 0.0

    # Off-target leak at every lattice node (t, u): 1 - p_blank(t, u) - p_label(t, u) (for u < U)
    # and 1 - p_blank(t, U) (for u == U, i.e., emitting any extra symbol past U).
    leak_rate = np.zeros((T, U_plus_1), dtype=np.float64)
    if U > 0:
        leak_rate[:, :U] = np.maximum(0.0, 1.0 - pb[:, :U] - py)
    leak_rate[:, U] = np.maximum(0.0, 1.0 - pb[:, U])
    off_target_leak_prob = float(np.sum(alpha * leak_rate))

    total_outflow = target_prob + incomplete_exit_prob + off_target_leak_prob
    return {
        "alpha": alpha,
        "log_alpha": log_alpha,
        "target_prob": target_prob,
        "log_target_prob": float(log_alpha[T - 1, U] + log_pb[T - 1, U]),
        "incomplete_exit_prob": incomplete_exit_prob,
        "off_target_leak_prob": off_target_leak_prob,
        "total_outflow": total_outflow,
    }


def rnnt_backward_and_grad(
    logits: np.ndarray,
    target: Sequence[int],
    blank_id: int = 0,
) -> dict[str, np.ndarray | float]:
    """Compute exact RNN-T log-domain forward-backward and analytical logit gradients.

    Args:
        logits: Joiner logits of shape ``(T, U + 1, V)``.
        target: Target non-blank token sequence of length ``U``.
        blank_id: Index of ``<blank>`` in ``[0, V)``.

    Returns:
        Dictionary containing ``alpha``, ``beta``, ``log_alpha``, ``log_beta``,
        ``target_prob``, ``log_target_prob``, ``loss``, ``gamma_node``,
        ``gamma_blank``, ``gamma_label``, and ``grad_logits`` (``d(-log P)/d(logits)``).
    """
    z = np.asarray(logits, dtype=np.float64)
    tgt = [int(y) for y in target]
    if z.ndim != 3:
        raise ValueError("logits must be a 3D array of shape (T, U + 1, V)")
    T, U_plus_1, V = z.shape
    U = U_plus_1 - 1
    if T < 1 or len(tgt) != U:
        raise ValueError(f"target length ({len(tgt)}) must match logits.shape[1] - 1 ({U})")
    blank = int(blank_id)
    if not (0 <= blank < V):
        raise ValueError(f"blank_id {blank} out of range [0, {V})")
    if any(y < 0 or y >= V or y == blank for y in tgt):
        raise ValueError("target must contain valid non-blank token IDs")

    log_probs = _log_softmax_last(z)
    probs = np.exp(log_probs)
    log_pb = log_probs[:, :, blank]  # (T, U + 1)
    log_py = np.empty((T, U), dtype=np.float64)
    for u_idx, tok in enumerate(tgt):
        log_py[:, u_idx] = log_probs[:, u_idx, tok]

    # Forward pass in log domain.
    log_alpha = np.full((T, U_plus_1), NEG_INF, dtype=np.float64)
    log_alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U_plus_1):
            if t == 0 and u == 0:
                continue
            from_left = log_alpha[t - 1, u] + log_pb[t - 1, u] if t > 0 else NEG_INF
            from_down = log_alpha[t, u - 1] + log_py[t, u - 1] if u > 0 else NEG_INF
            if np.isfinite(from_left) and np.isfinite(from_down):
                log_alpha[t, u] = float(np.logaddexp(from_left, from_down))
            elif np.isfinite(from_left):
                log_alpha[t, u] = float(from_left)
            elif np.isfinite(from_down):
                log_alpha[t, u] = float(from_down)

    log_z = float(log_alpha[T - 1, U] + log_pb[T - 1, U])

    # Backward pass in log domain.
    log_beta = np.full((T, U_plus_1), NEG_INF, dtype=np.float64)
    log_beta[T - 1, U] = log_pb[T - 1, U]
    for t in range(T - 1, -1, -1):
        for u in range(U, -1, -1):
            if t == T - 1 and u == U:
                continue
            to_right = log_pb[t, u] + log_beta[t + 1, u] if t + 1 < T else NEG_INF
            to_up = log_py[t, u] + log_beta[t, u + 1] if u + 1 <= U else NEG_INF
            if np.isfinite(to_right) and np.isfinite(to_up):
                log_beta[t, u] = float(np.logaddexp(to_right, to_up))
            elif np.isfinite(to_right):
                log_beta[t, u] = float(to_right)
            elif np.isfinite(to_up):
                log_beta[t, u] = float(to_up)

    # Edge & node posteriors and exact softmax chain-rule gradient:
    # d(-log Z) / d(z[t, u, v]) = gamma_node[t, u] * p[t, u, v]
    #                             - gamma_blank[t, u] * I[v == blank]
    #                             - gamma_label[t, u] * I[u < U and v == target[u]]
    gamma_blank = np.zeros((T, U_plus_1), dtype=np.float64)
    if T > 1:
        log_gb = log_alpha[: T - 1, :] + log_pb[: T - 1, :] + log_beta[1:, :] - log_z
        gamma_blank[: T - 1, :] = np.where(np.isfinite(log_gb), np.exp(log_gb), 0.0)
    log_gb_end = log_alpha[T - 1, U] + log_pb[T - 1, U] - log_z
    gamma_blank[T - 1, U] = float(np.exp(log_gb_end)) if np.isfinite(log_gb_end) else 0.0

    gamma_label = np.zeros((T, U), dtype=np.float64)
    if U > 0:
        log_gy = log_alpha[:, :U] + log_py + log_beta[:, 1:] - log_z
        gamma_label = np.where(np.isfinite(log_gy), np.exp(log_gy), 0.0)

    gamma_node = gamma_blank.copy()
    if U > 0:
        gamma_node[:, :U] += gamma_label

    grad_logits = gamma_node[:, :, None] * probs
    grad_logits[:, :, blank] -= gamma_blank
    for u_idx, tok in enumerate(tgt):
        grad_logits[:, u_idx, tok] -= gamma_label[:, u_idx]

    alpha = np.where(np.isfinite(log_alpha), np.exp(log_alpha), 0.0)
    beta = np.where(np.isfinite(log_beta), np.exp(log_beta), 0.0)
    return {
        "alpha": alpha,
        "beta": beta,
        "log_alpha": log_alpha,
        "log_beta": log_beta,
        "target_prob": float(np.exp(log_z)) if np.isfinite(log_z) else 0.0,
        "log_target_prob": log_z,
        "loss": float(-log_z),
        "gamma_node": gamma_node,
        "gamma_blank": gamma_blank,
        "gamma_label": gamma_label,
        "grad_logits": grad_logits,
    }


def compute_pruned_rnnt_bounds(
    p_blank_simple: np.ndarray,
    p_label_simple: np.ndarray,
    band_size: int = 5,
    *,
    allow_disjoint_bug: bool = False,
) -> np.ndarray:
    """Compute monotone per-frame pruning window starts s_begin[t] of width S=band_size.

    Uses a lightweight forward-backward pass on simple (factorized) probabilities to locate
    high-posterior label indices per frame, then constructs a valid monotone connected band
    covering ``(0, 0)`` and ``(T - 1, U)`` with adjacent-frame overlap ``starts[t] - starts[t-1] <= S - 1``.

    Args:
        p_blank_simple: Array of shape ``(T, U + 1)``.
        p_label_simple: Array of shape ``(T, U)``.
        band_size: Pruning band width ``S >= 1``.
        allow_disjoint_bug: Counterexample toggle. When ``False`` (default), enforces
            feasibility ``(T - 1) * (S - 1) >= max_start``, forward connectivity cap
            ``starts[t] <= min(..., starts[t - 1] + S - 1, max_start)``, and backward
            reachability lower bound ``starts[t] = max(starts[t], starts[t + 1] - (S - 1))``.
            When ``True``, reproduces the naive monotone-only bug that can disconnect adjacent
            frames and collapse pruned probability to 0.0.
    """
    pb = np.asarray(p_blank_simple, dtype=np.float64)
    py = np.asarray(p_label_simple, dtype=np.float64)
    T, U_plus_1 = pb.shape
    U = U_plus_1 - 1
    S = min(int(band_size), U_plus_1)
    if S < 1:
        raise ValueError("band_size must be >= 1")
    if S == U_plus_1:
        return np.zeros(T, dtype=np.int64)

    max_start = U_plus_1 - S
    if not allow_disjoint_bug and (T - 1) * (S - 1) < max_start:
        raise ValueError(
            f"Infeasible pruned band: (T - 1) * (S - 1) = {(T - 1) * (S - 1)} < max_start = {max_start}"
        )

    # Forward alpha from simple predictor.
    fwd = rnnt_forward_lattice(pb, py)
    alpha = np.asarray(fwd["alpha"], dtype=np.float64)

    # Backward beta from simple predictor.
    beta = np.zeros((T, U_plus_1), dtype=np.float64)
    beta[T - 1, U] = pb[T - 1, U]
    for t in range(T - 1, -1, -1):
        for u in range(U, -1, -1):
            if t == T - 1 and u == U:
                continue
            val = 0.0
            if t + 1 < T:
                val += pb[t, u] * beta[t + 1, u]
            if u + 1 <= U:
                val += py[t, u] * beta[t, u + 1]
            beta[t, u] = val

    post = alpha * beta

    # Choose s_begin[t] maximizing window mass sum_{u=s}^{s+S-1} post[t, u],
    # subject to monotonicity and covering (0, 0) at t=0 and (T-1, U) at t=T-1.
    raw_starts = np.zeros(T, dtype=np.int64)
    for t in range(T):
        best_s = 0
        best_mass = -1.0
        for s in range(max_start + 1):
            mass = float(np.sum(post[t, s : s + S]))
            if mass > best_mass:
                best_mass = mass
                best_s = s
        raw_starts[t] = best_s

    raw_starts[0] = 0
    raw_starts[T - 1] = max_start

    starts = np.empty(T, dtype=np.int64)
    starts[0] = 0
    if allow_disjoint_bug:
        for t in range(1, T):
            candidate = max(int(starts[t - 1]), int(raw_starts[t]))
            starts[t] = min(candidate, max_start)
        starts[T - 1] = max_start
        return starts

    # Forward connectivity upper bound: jump <= S - 1 guarantees overlap [s[t-1], s[t-1]+S-1] ∩ [s[t], s[t]+S-1] != ∅.
    for t in range(1, T):
        candidate = max(int(starts[t - 1]), int(raw_starts[t]))
        starts[t] = min(candidate, int(starts[t - 1]) + S - 1, max_start)
    starts[T - 1] = max_start

    # Backward reachability lower bound: guarantees starts[t+1] - starts[t] <= S - 1 everywhere.
    for t in range(T - 2, -1, -1):
        starts[t] = max(int(starts[t]), int(starts[t + 1]) - (S - 1))
    return starts


def pruned_rnnt_forward(
    p_blank: np.ndarray,
    p_label: np.ndarray,
    s_begin: np.ndarray,
    band_size: int = 5,
) -> dict[str, float | int | list[int]]:
    """Run RNN-T forward strictly inside the pruned (t, [s_begin[t], s_begin[t]+S-1]) band."""
    pb = np.asarray(p_blank, dtype=np.float64)
    py = np.asarray(p_label, dtype=np.float64)
    T, U_plus_1 = pb.shape
    U = U_plus_1 - 1
    S = min(int(band_size), U_plus_1)
    starts = np.asarray(s_begin, dtype=np.int64)
    if starts.shape != (T,):
        raise ValueError(f"s_begin must have shape ({T},), got {starts.shape}")

    alpha_band = np.zeros((T, S), dtype=np.float64)
    eval_nodes = 0
    for t in range(T):
        s0 = int(starts[t])
        for k in range(S):
            u = s0 + k
            eval_nodes += 1
            if t == 0 and u == 0:
                alpha_band[t, k] = 1.0
                continue
            val = 0.0
            if t > 0:
                prev_k = u - int(starts[t - 1])
                if 0 <= prev_k < S:
                    val += alpha_band[t - 1, prev_k] * pb[t - 1, u]
            if k > 0 and u > 0:
                val += alpha_band[t, k - 1] * py[t, u - 1]
            alpha_band[t, k] = val

    end_k = U - int(starts[T - 1])
    if not (0 <= end_k < S):
        raise ValueError("Pruned band does not cover terminal node (T-1, U)")
    target_prob = float(alpha_band[T - 1, end_k] * pb[T - 1, U])
    full_nodes = T * U_plus_1
    return {
        "band_size": S,
        "s_begin": [int(x) for x in starts],
        "target_prob": target_prob,
        "pruned_nodes": eval_nodes,
        "full_nodes": full_nodes,
        "compute_ratio": float(eval_nodes / full_nodes),
    }


def tdt_duration_distribution(
    duration_weights: Sequence[float],
    is_blank: bool,
) -> np.ndarray:
    """Normalize TDT duration weights; strictly mask d=0 and renormalize when emitting <blank>.

    Args:
        duration_weights: Positive unnormalized weights for durations d = 0, 1, ..., D_max.
        is_blank: Whether the emitted token at this step is <blank>.

    Returns:
        Probability vector over d = 0..D_max summing to 1.0. If is_blank=True, prob[0] == 0.0.
    """
    w = np.asarray(duration_weights, dtype=np.float64).copy()
    if w.ndim != 1 or w.size < 2:
        raise ValueError("duration_weights must be 1D with at least 2 entries (d=0 and d>=1)")
    if np.any(w < 0.0):
        raise ValueError("duration_weights must be non-negative")

    if is_blank:
        w[0] = 0.0
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("Remaining duration weights sum to zero; cannot renormalize")
    return w / total


def tdt_greedy_decode(
    token_probs: np.ndarray,
    duration_weights: np.ndarray,
    blank_id: int = 0,
    max_symbols_per_step: int = 4,
) -> dict[str, object]:
    """Run loop-safe TDT greedy skip decoding over T acoustic frames.

    Args:
        token_probs: Array of shape (T, V) with per-frame token probabilities.
        duration_weights: Array of shape (T, D+1) with positive unnormalized weights for d=0..D.
        blank_id: Index of <blank>.
        max_symbols_per_step: Guard against consecutive non-blank d=0 emissions at one frame.

    Returns:
        Decoded tokens, visited frame indices, step count, and trace of duration selections.
    """
    tp = np.asarray(token_probs, dtype=np.float64)
    dw = np.asarray(duration_weights, dtype=np.float64)
    if tp.ndim != 2 or dw.ndim != 2 or tp.shape[0] != dw.shape[0]:
        raise ValueError("token_probs (T, V) and duration_weights (T, D+1) must share T")
    T = tp.shape[0]

    t = 0
    emitted: list[int] = []
    visited_frames: list[int] = []
    steps = 0
    symbols_at_t = 0
    trace: list[dict[str, object]] = []

    while t < T:
        steps += 1
        visited_frames.append(t)
        tok = int(np.argmax(tp[t]))
        is_blank = tok == blank_id
        d_probs = tdt_duration_distribution(dw[t], is_blank=is_blank)
        dur = int(np.argmax(d_probs))

        if not is_blank:
            emitted.append(tok)
            symbols_at_t += 1
            if dur == 0 and symbols_at_t >= max_symbols_per_step:
                # Force advance by 1 frame after hitting per-frame symbol cap.
                dur = 1
        if dur > 0:
            symbols_at_t = 0

        trace.append(
            {
                "frame": t,
                "token": tok,
                "is_blank": is_blank,
                "duration": dur,
                "duration_probs": [float(x) for x in d_probs],
            }
        )
        t += dur

    return {
        "tokens": emitted,
        "joiner_steps": steps,
        "total_frames": T,
        "step_reduction_ratio": float(1.0 - steps / T),
        "visited_frames": visited_frames,
        "trace": trace,
    }


def tdt_greedy_decode_3d(
    token_probs: np.ndarray | None = None,
    duration_weights: np.ndarray | None = None,
    *,
    joiner_fn: Callable[[int, int], tuple[Sequence[float], Sequence[float]]] | None = None,
    total_frames: int | None = None,
    blank_id: int = 0,
    max_symbols_per_step: int = 4,
    max_tokens: int | None = None,
) -> dict[str, object]:
    """Run state-coupled 3D TDT greedy skip decoding over ``(t, u)`` predictor states.

    Unlike the simplified 2D :func:`tdt_greedy_decode`, emitting a non-blank token
    increments the predictor state ``u += 1`` before the next Joiner query, so
    same-frame ``d = 0`` emissions genuinely transition to a new predictor state and
    emit distinct consecutive tokens.

    Callers may pass either:
    - 3D arrays ``token_probs`` of shape ``(T, U_max + 1, V)`` and ``duration_weights``
      of shape ``(T, U_max + 1, D + 1)``, or
    - a dynamic callable ``joiner_fn(t, u) -> (token_probs_1d, duration_weights_1d)``
      together with ``total_frames=T``.
    """
    if joiner_fn is not None:
        if total_frames is None or int(total_frames) < 1:
            raise ValueError("total_frames >= 1 is required when using joiner_fn")
        T = int(total_frames)
        u_table_max: int | None = None
        tp3: np.ndarray | None = None
        dw3: np.ndarray | None = None
    else:
        if token_probs is None or duration_weights is None:
            raise ValueError("provide either (token_probs, duration_weights) or joiner_fn")
        tp3 = np.asarray(token_probs, dtype=np.float64)
        dw3 = np.asarray(duration_weights, dtype=np.float64)
        if tp3.ndim != 3 or dw3.ndim != 3 or tp3.shape[:2] != dw3.shape[:2]:
            raise ValueError(
                "token_probs (T, U_max+1, V) and duration_weights (T, U_max+1, D+1) must share (T, U_max+1)"
            )
        T = int(tp3.shape[0])
        u_table_max = int(tp3.shape[1] - 1)

    t = 0
    u = 0
    emitted: list[int] = []
    visited_frames: list[int] = []
    visited_states: list[tuple[int, int]] = []
    steps = 0
    symbols_at_t = 0
    trace: list[dict[str, object]] = []

    while t < T:
        steps += 1
        visited_frames.append(t)
        visited_states.append((t, u))

        if joiner_fn is not None:
            tok_raw, dur_raw = joiner_fn(t, u)
            tok_vec = np.asarray(tok_raw, dtype=np.float64)
            dur_vec = np.asarray(dur_raw, dtype=np.float64)
        else:
            assert tp3 is not None and dw3 is not None
            tok_vec = tp3[t, u]
            dur_vec = dw3[t, u]

        tok = int(np.argmax(tok_vec))
        is_blank = tok == int(blank_id)
        d_probs = tdt_duration_distribution(dur_vec, is_blank=is_blank)
        dur = int(np.argmax(d_probs))

        u_before = u
        if not is_blank:
            if max_tokens is not None and len(emitted) >= int(max_tokens):
                # Reached explicit token budget; advance frame to ensure termination.
                dur = max(dur, 1)
            else:
                emitted.append(tok)
                u = u + 1 if u_table_max is None else min(u + 1, u_table_max)
                symbols_at_t += 1
                if dur == 0 and symbols_at_t >= max_symbols_per_step:
                    dur = 1
        if dur > 0:
            symbols_at_t = 0

        trace.append(
            {
                "frame": t,
                "u": u_before,
                "u_next": u,
                "token": tok,
                "is_blank": is_blank,
                "duration": dur,
                "duration_probs": [float(x) for x in d_probs],
            }
        )
        t += dur

    return {
        "tokens": emitted,
        "joiner_steps": steps,
        "total_frames": T,
        "final_u": u,
        "step_reduction_ratio": float(1.0 - steps / T),
        "visited_frames": visited_frames,
        "visited_states": visited_states,
        "trace": trace,
    }


def tdt_forward_3d(
    token_probs: np.ndarray,
    duration_weights: np.ndarray,
    target: Sequence[int],
    blank_id: int = 0,
) -> dict[str, np.ndarray | float]:
    """Compute exact 3D TDT forward lattice probabilities in log domain (Eq. 6-8).

    Evaluates transitions from ``(t, u)`` over ``t in [0, T - 1], u in [0, U]`` into the
    terminal virtual frame ``t = T``:
    - Blank transitions: ``(t, u) -> (t + d, u)`` for ``d in [1, D_max]`` (``d = 0`` strictly masked).
    - Target label ``y_{u+1}`` transitions: ``(t, u) -> (t + d, u + 1)`` for ``d in [0, D_max]``.

    Args:
        token_probs: Array of shape ``(T, U + 1, V)`` with per-node token probabilities.
        duration_weights: Array of shape ``(T, U + 1, D_max + 1)`` with non-negative weights.
        target: Target non-blank token sequence ``[y_1, ..., y_U]`` of length ``U``.
        blank_id: Index of ``<blank>`` in ``[0, V)``.

    Returns:
        Dictionary with ``alpha`` and ``log_alpha`` of shape ``(T + 1, U + 1)``,
        ``target_prob = alpha[T, U]``, ``log_target_prob``, and ``loss = -log_target_prob``.
    """
    tp = np.asarray(token_probs, dtype=np.float64)
    dw = np.asarray(duration_weights, dtype=np.float64)
    tgt = [int(y) for y in target]
    if tp.ndim != 3 or dw.ndim != 3 or tp.shape[:2] != dw.shape[:2]:
        raise ValueError("token_probs (T, U+1, V) and duration_weights (T, U+1, D+1) must share (T, U+1)")
    T, U_plus_1, V = tp.shape
    U = U_plus_1 - 1
    d_count = int(dw.shape[2])
    if T < 1 or d_count < 2 or len(tgt) != U:
        raise ValueError("require T >= 1, D_max >= 1, and len(target) == U")
    blank = int(blank_id)
    if not (0 <= blank < V) or any(y < 0 or y >= V or y == blank for y in tgt):
        raise ValueError("invalid blank_id or target token IDs")
    if np.any(tp < 0.0) or np.any(dw < 0.0):
        raise ValueError("token_probs and duration_weights must be non-negative")

    log_alpha = np.full((T + 1, U_plus_1), NEG_INF, dtype=np.float64)
    log_alpha[0, 0] = 0.0

    for t in range(T):
        for u in range(U_plus_1):
            la = float(log_alpha[t, u])
            if not np.isfinite(la):
                continue

            # 1. Blank transitions (d >= 1 strictly; d = 0 forbidden and renormalized out).
            p_b = float(tp[t, u, blank])
            if p_b > 0.0:
                d_b = tdt_duration_distribution(dw[t, u], is_blank=True)
                log_pb = math.log(p_b)
                for d in range(1, d_count):
                    if t + d <= T and d_b[d] > 0.0:
                        cand = la + log_pb + math.log(float(d_b[d]))
                        cur = float(log_alpha[t + d, u])
                        log_alpha[t + d, u] = cand if not np.isfinite(cur) else float(np.logaddexp(cur, cand))

            # 2. Target label y_{u+1} transitions (d >= 0 allowed).
            if u < U:
                p_y = float(tp[t, u, tgt[u]])
                if p_y > 0.0:
                    d_nb = tdt_duration_distribution(dw[t, u], is_blank=False)
                    log_py = math.log(p_y)
                    for d in range(d_count):
                        if t + d <= T and d_nb[d] > 0.0:
                            cand = la + log_py + math.log(float(d_nb[d]))
                            cur = float(log_alpha[t + d, u + 1])
                            log_alpha[t + d, u + 1] = cand if not np.isfinite(cur) else float(np.logaddexp(cur, cand))

    alpha = np.where(np.isfinite(log_alpha), np.exp(log_alpha), 0.0)
    log_z = float(log_alpha[T, U])
    return {
        "alpha": alpha,
        "log_alpha": log_alpha,
        "target_prob": float(alpha[T, U]),
        "log_target_prob": log_z,
        "loss": float(-log_z) if np.isfinite(log_z) else float("inf"),
    }


def run_demo() -> dict:
    """Run RNN-T flow conservation, Pruned RNN-T (S=5), and TDT [4, 3, 1] worked examples."""
    # 1. TDT [4, 3, 1] worked example.
    weights = [4.0, 3.0, 1.0]
    nonblank_probs = tdt_duration_distribution(weights, is_blank=False)
    blank_probs = tdt_duration_distribution(weights, is_blank=True)

    # 2. RNN-T lattice flow conservation + Pruned RNN-T S=5 on T=10, U=7.
    rng = np.random.default_rng(12)
    T, U = 10, 7
    p_blank = np.full((T, U + 1), 0.55, dtype=np.float64)
    p_label = np.full((T, U), 0.35, dtype=np.float64)
    # Place stronger probability mass along the diagonal path u ≈ round(t * U / (T - 1)).
    for t in range(T):
        u_diag = min(U, int(round(t * U / max(1, T - 1))))
        if u_diag < U:
            p_label[t, u_diag] = 0.70
            p_blank[t, u_diag] = 0.25
        else:
            p_blank[t, U] = 0.90
    # Add small deterministic jitter without breaking p_blank + p_label <= 1.
    jitter = rng.uniform(-0.02, 0.02, size=(T, U))
    p_label = np.clip(p_label + jitter, 0.05, 0.80)
    p_blank[:, :U] = np.minimum(p_blank[:, :U], 0.95 - p_label)

    full_fwd = rnnt_forward_lattice(p_blank, p_label)
    bounds = compute_pruned_rnnt_bounds(p_blank, p_label, band_size=5)
    pruned_fwd = pruned_rnnt_forward(p_blank, p_label, bounds, band_size=5)

    # 3. TDT skip decoding over 12 frames (fast-forwarding silence/steady frames).
    tok_probs = np.zeros((12, 3), dtype=np.float64)
    dur_weights = np.zeros((12, 3), dtype=np.float64)
    for f in range(12):
        if f in (2, 7):
            tok_probs[f] = [0.1, 0.8, 0.1] if f == 2 else [0.1, 0.1, 0.8]
            dur_weights[f] = [1.0, 5.0, 2.0]
        else:
            tok_probs[f] = [0.85, 0.1, 0.05]
            # Even when d=0 has highest raw weight 4, blank masking forces skip >= 1.
            dur_weights[f] = [4.0, 1.0, 3.0] if f % 3 == 0 else [4.0, 3.0, 1.0]
    tdt_res = tdt_greedy_decode(tok_probs, dur_weights, blank_id=0)

    return {
        "kernel_id": "G12",
        "title": "RNN-T Lattice Flow Conservation, Pruned RNN-T (S=5) & TDT Skip Decoding",
        "tdt_worked_example": {
            "raw_weights": weights,
            "non_blank_probs": [float(x) for x in nonblank_probs],
            "blank_renormalized_probs": [float(x) for x in blank_probs],
            "non_blank_argmax_d": int(np.argmax(nonblank_probs)),
            "blank_argmax_d": int(np.argmax(blank_probs)),
            "expected_blank_probs": [0.0, 0.75, 0.25],
        },
        "rnnt_lattice": {
            "T": T,
            "U": U,
            "target_prob": float(full_fwd["target_prob"]),
            "incomplete_exit_prob": float(full_fwd["incomplete_exit_prob"]),
            "off_target_leak_prob": float(full_fwd["off_target_leak_prob"]),
            "total_outflow": float(full_fwd["total_outflow"]),
        },
        "pruned_rnnt": {
            "band_size": int(pruned_fwd["band_size"]),
            "s_begin": pruned_fwd["s_begin"],
            "pruned_target_prob": float(pruned_fwd["target_prob"]),
            "retention_ratio": float(pruned_fwd["target_prob"]) / float(full_fwd["target_prob"]),
            "pruned_nodes": int(pruned_fwd["pruned_nodes"]),
            "full_nodes": int(pruned_fwd["full_nodes"]),
            "compute_ratio": float(pruned_fwd["compute_ratio"]),
        },
        "tdt_skip_decode": {
            "tokens": tdt_res["tokens"],
            "joiner_steps": tdt_res["joiner_steps"],
            "total_frames": tdt_res["total_frames"],
            "step_reduction_ratio": tdt_res["step_reduction_ratio"],
            "visited_frames": tdt_res["visited_frames"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
