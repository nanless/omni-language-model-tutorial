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
from typing import Sequence

import numpy as np

NEG_INF = -np.inf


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


def compute_pruned_rnnt_bounds(
    p_blank_simple: np.ndarray,
    p_label_simple: np.ndarray,
    band_size: int = 5,
) -> np.ndarray:
    """Compute monotone per-frame pruning window starts s_begin[t] of width S=band_size.

    Uses a lightweight forward-backward pass on simple (factorized) probabilities to locate
    high-posterior label indices per frame, then constructs a valid monotone band covering
    (0, 0) and (T-1, U).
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
    max_start = U_plus_1 - S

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

    # Enforce monotone non-decreasing bounds while guaranteeing adjacent frame overlap
    # so horizontal/vertical transitions remain connected inside the pruned band.
    starts = np.empty(T, dtype=np.int64)
    starts[0] = 0
    for t in range(1, T):
        # Also ensure we can reach max_start by t = T - 1 (not needed if jump <= S-1,
        # which guarantees overlap between [starts[t-1], starts[t-1]+S-1] and [starts[t], starts[t]+S-1]).
        candidate = max(int(starts[t - 1]), int(raw_starts[t]))
        starts[t] = min(candidate, max_start)
    starts[T - 1] = max_start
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
