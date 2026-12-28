"""G09: CTC Collapse Operator, Log-Domain Forward-Backward, Posteriors & Analytic Gradient.

Pure-NumPy zero-GPU teaching kernel for Connectionist Temporal Classification (CTC):
- Many-to-one collapse operator B(pi): merge consecutive duplicates, then drop <blank>.
- Numerically stable log-domain forward (log_alpha) and backward (log_beta) recurrences
  on the blank-interleaved label sequence l = [blank, y_1, blank, ..., y_U, blank].
- Exact frame-level symbol posteriors gamma_{t, v} and analytic logit gradient:
      d L_CTC / d logits_{t, v} = P_{t, v} - gamma_{t, v}.
- Worked hand-calculable example: T=3, V=2, uniform P=0.5, y=[a] =>
      Z = 3/4, gamma_1(a) = 2/3, grad_{1, a} = -1/6.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np

NEG_INF = -np.inf


def ctc_collapse(path: Sequence[int], blank_id: int = 0) -> list[int]:
    """Apply CTC collapse operator B(pi): merge repeats first, then drop blank_id."""
    collapsed: list[int] = []
    prev: int | None = None
    for tok in path:
        tok_int = int(tok)
        if tok_int != prev:
            if tok_int != blank_id:
                collapsed.append(tok_int)
            prev = tok_int
    return collapsed


def expand_target_with_blanks(target: Sequence[int], blank_id: int = 0) -> np.ndarray:
    """Interleave blank_id around target tokens: len(l) = 2 * len(target) + 1."""
    target_list = [int(t) for t in target]
    if any(t == blank_id for t in target_list):
        raise ValueError("target sequence must not contain blank_id")
    expanded = np.full(2 * len(target_list) + 1, blank_id, dtype=np.int64)
    if target_list:
        expanded[1::2] = target_list
    return expanded


def min_ctc_frames(target: Sequence[int]) -> int:
    """Minimum number of frames required to align target under CTC rules."""
    if not target:
        return 1
    repeats = sum(1 for i in range(1, len(target)) if int(target[i]) == int(target[i - 1]))
    return len(target) + repeats


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    max_val = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - max_val
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _logsumexp_pair(a: float, b: float) -> float:
    return float(np.logaddexp(a, b))


def _logsumexp_triple(a: float, b: float, c: float) -> float:
    return float(np.logaddexp(np.logaddexp(a, b), c))


def ctc_forward_backward(
    logits: np.ndarray,
    target: Sequence[int],
    blank_id: int = 0,
) -> dict[str, np.ndarray | float]:
    """Run log-domain CTC forward-backward and compute exact loss, gamma, and logit gradient.

    Args:
        logits: Array of shape (T, V), raw unnormalized frame logits.
        target: Sequence of integer token IDs (must not contain blank_id).
        blank_id: Index of the <blank> symbol in [0, V-1].

    Returns:
        Dictionary containing:
        - loss: scalar -log Z
        - log_z: scalar log P(target | logits)
        - z: scalar P(target | logits)
        - probs: (T, V) softmax probabilities P_{t, v}
        - log_probs: (T, V) log-softmax probabilities
        - expanded: (S,) blank-interleaved label sequence
        - log_alpha: (T, S) forward log-variables (inclusive of emission at t)
        - log_beta: (T, S) backward log-variables (exclusive of emission at t)
        - state_gamma: (T, S) state occupation posteriors
        - gamma: (T, V) symbol marginal posteriors
        - grad_logits: (T, V) analytic gradient dL/d(logits) = P - gamma
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    if logits_arr.ndim != 2:
        raise ValueError(f"logits must be 2D (T, V), got shape {logits_arr.shape}")
    T, V = logits_arr.shape
    if not (0 <= blank_id < V):
        raise ValueError(f"blank_id={blank_id} out of range [0, {V - 1}]")
    if T == 0:
        raise ValueError("logits must have T >= 1")

    target_list = [int(t) for t in target]
    if any(t < 0 or t >= V for t in target_list):
        raise ValueError("target contains token id outside [0, V-1]")
    if T < min_ctc_frames(target_list):
        raise ValueError(
            f"T={T} frames insufficient for target length {len(target_list)} "
            f"(minimum required: {min_ctc_frames(target_list)})"
        )

    log_probs = log_softmax(logits_arr, axis=-1)
    probs = np.exp(log_probs)
    expanded = expand_target_with_blanks(target_list, blank_id=blank_id)
    S = len(expanded)

    # Precompute skip-blank eligibility: can_skip[s] is True iff s >= 2, l[s] != blank, l[s] != l[s-2].
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if expanded[s] != blank_id and expanded[s] != expanded[s - 2]:
            can_skip[s] = True

    # Forward pass: log_alpha[t, s] includes emission log_probs[t, expanded[s]].
    log_alpha = np.full((T, S), NEG_INF, dtype=np.float64)
    log_alpha[0, 0] = log_probs[0, expanded[0]]
    if S > 1:
        log_alpha[0, 1] = log_probs[0, expanded[1]]

    for t in range(1, T):
        lp_t = log_probs[t]
        prev = log_alpha[t - 1]
        for s in range(S):
            acc = prev[s]
            if s >= 1:
                acc = _logsumexp_pair(acc, prev[s - 1])
            if can_skip[s]:
                acc = _logsumexp_pair(acc, prev[s - 2])
            if np.isfinite(acc):
                log_alpha[t, s] = acc + lp_t[expanded[s]]

    if S == 1:
        log_z = float(log_alpha[T - 1, 0])
    else:
        log_z = _logsumexp_pair(float(log_alpha[T - 1, S - 1]), float(log_alpha[T - 1, S - 2]))

    # Backward pass: log_beta[t, s] is probability of suffix (t+1..T-1) given state s at time t.
    log_beta = np.full((T, S), NEG_INF, dtype=np.float64)
    log_beta[T - 1, S - 1] = 0.0
    if S > 1:
        log_beta[T - 1, S - 2] = 0.0

    for t in range(T - 2, -1, -1):
        lp_next = log_probs[t + 1]
        nxt = log_beta[t + 1]
        for s in range(S):
            term0 = lp_next[expanded[s]] + nxt[s] if np.isfinite(nxt[s]) else NEG_INF
            term1 = (
                lp_next[expanded[s + 1]] + nxt[s + 1]
                if (s + 1 < S and np.isfinite(nxt[s + 1]))
                else NEG_INF
            )
            term2 = (
                lp_next[expanded[s + 2]] + nxt[s + 2]
                if (s + 2 < S and can_skip[s + 2] and np.isfinite(nxt[s + 2]))
                else NEG_INF
            )
            log_beta[t, s] = _logsumexp_triple(term0, term1, term2)

    # State occupation posteriors and symbol marginal posteriors.
    log_state_gamma = log_alpha + log_beta - log_z
    state_gamma = np.where(np.isfinite(log_state_gamma), np.exp(log_state_gamma), 0.0)

    gamma = np.zeros((T, V), dtype=np.float64)
    for s in range(S):
        gamma[:, expanded[s]] += state_gamma[:, s]

    grad_logits = probs - gamma
    loss = -log_z
    z = float(np.exp(log_z))

    return {
        "loss": float(loss),
        "log_z": float(log_z),
        "z": z,
        "probs": probs,
        "log_probs": log_probs,
        "expanded": expanded,
        "log_alpha": log_alpha,
        "log_beta": log_beta,
        "state_gamma": state_gamma,
        "gamma": gamma,
        "grad_logits": grad_logits,
    }


def enumerate_ctc_paths(
    probs: np.ndarray,
    target: Sequence[int],
    blank_id: int = 0,
) -> tuple[float, np.ndarray, list[tuple[int, ...]]]:
    """Brute-force O(V^T) reference oracle for small T and V (non-circular verification)."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    T, V = probs_arr.shape
    target_list = [int(t) for t in target]
    total_prob = 0.0
    symbol_mass = np.zeros((T, V), dtype=np.float64)
    valid_paths: list[tuple[int, ...]] = []

    def _dfs(t: int, cur_path: list[int], cur_prob: float) -> None:
        nonlocal total_prob
        if t == T:
            if ctc_collapse(cur_path, blank_id=blank_id) == target_list:
                total_prob += cur_prob
                valid_paths.append(tuple(cur_path))
                for frame_idx, sym in enumerate(cur_path):
                    symbol_mass[frame_idx, sym] += cur_prob
            return
        for v in range(V):
            cur_path.append(v)
            _dfs(t + 1, cur_path, cur_prob * float(probs_arr[t, v]))
            cur_path.pop()

    _dfs(0, [], 1.0)
    gamma = symbol_mass / total_prob if total_prob > 0.0 else np.zeros_like(symbol_mass)
    return float(total_prob), gamma, valid_paths


def run_demo() -> dict:
    """Run the T=3, P=0.5, y=[a] worked example and verify exact hand-computed values."""
    # T=3 frames, V=2 symbols {0: <blank>, 1: 'a'}, zero logits => uniform P = 0.5.
    logits = np.zeros((3, 2), dtype=np.float64)
    target = [1]
    res = ctc_forward_backward(logits, target, blank_id=0)
    z = float(res["z"])
    gamma = np.asarray(res["gamma"], dtype=np.float64)
    grad = np.asarray(res["grad_logits"], dtype=np.float64)

    return {
        "kernel_id": "G09",
        "title": "CTC Forward-Backward, Posteriors & Analytic Gradient",
        "worked_example": {
            "T": 3,
            "V": 2,
            "target": ["a"],
            "uniform_prob": 0.5,
            "z": z,
            "expected_z": 0.75,
            "loss": float(res["loss"]),
            "gamma_t1_a": float(gamma[1, 1]),
            "expected_gamma_t1_a": 2.0 / 3.0,
            "grad_t1_a": float(grad[1, 1]),
            "expected_grad_t1_a": -1.0 / 6.0,
            "gamma_matrix": [[float(x) for x in row] for row in gamma],
            "grad_matrix": [[float(x) for x in row] for row in grad],
            "frame_gamma_sums": [float(x) for x in np.sum(gamma, axis=1)],
        },
        "collapse_examples": {
            "[a, a, blank, a]": ctc_collapse([1, 1, 0, 1], blank_id=0),
            "[blank, a, a, blank]": ctc_collapse([0, 1, 1, 0], blank_id=0),
            "[blank, blank, blank]": ctc_collapse([0, 0, 0], blank_id=0),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
