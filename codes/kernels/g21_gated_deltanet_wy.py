"""G21 (Ch12): Gated DeltaNet targeted erase-write recurrence & exact WY chunkwise parallel form.

Implements:
1. Single-step Gated DeltaNet state update:
   ``S_t = alpha_t * S_{t-1} @ (I - beta_t * k_t @ k_t.T) + beta_t * v_t @ k_t.T``
   with output readout ``o_t = S_t @ q_t``.
2. Sequential recurrence over arbitrary sequence lengths ``T``.
3. Exact WY chunkwise parallel formulation (Yang et al., ICLR 2025) using
   log-space cumulative decay ``gamma_t = prod_{j<=t} alpha_j`` and unit
   lower-triangular solve ``A W = diag(beta * gamma) K``, ``A U = diag(beta) V``,
   achieving ``< 1e-12`` max absolute discrepancy vs. step-by-step recurrence.
4. Canonical hand-verifiable targeted overwrite example:
   ``S_0 = [[10, 0]], k = [0.6, 0.8], v = [10], alpha = 1, beta = 1``
   -> ``S_1 = [[12.4, 3.2]]`` and ``S_1 @ k = [10.0]``.
"""
from __future__ import annotations

import numpy as np


def gated_deltanet_step(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> np.ndarray:
    """Single-step Gated DeltaNet update:
    ``S_t = alpha * S_{t-1} (I - beta k k^T) + beta v k^T``.

    Accepts ``state`` of shape ``(d_v, d_k)`` (or 1D ``(d_k,)`` for scalar ``v``).
    """
    s_arr = np.asarray(state, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(k_arr)) and np.all(np.isfinite(v_arr))):
        raise ValueError("state, k, v must contain finite values")
    if not (np.isfinite(alpha) and np.isfinite(beta)):
        raise ValueError("alpha and beta must be finite")

    squeezed = False
    if s_arr.ndim == 1:
        s_arr = s_arr[None, :]
        squeezed = True
    if v_arr.ndim == 0:
        v_arr = v_arr[None]
    if s_arr.ndim != 2 or k_arr.ndim != 1 or v_arr.ndim != 1:
        raise ValueError("Expected state (d_v, d_k), k (d_k,), v (d_v,)")
    if s_arr.shape != (v_arr.shape[0], k_arr.shape[0]):
        raise ValueError(
            f"Incompatible shapes: state {s_arr.shape}, k {k_arr.shape}, v {v_arr.shape}"
        )

    # S_t = alpha * S_{t-1} + beta * (v - alpha * (S_{t-1} @ k)) @ k^T
    recalled = s_arr @ k_arr
    delta = v_arr - float(alpha) * recalled
    s_next = float(alpha) * s_arr + float(beta) * np.outer(delta, k_arr)
    return s_next[0] if squeezed else s_next


def gated_deltanet_recurrent(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact step-by-step Gated DeltaNet recurrence over a length-``T`` sequence.

    Args:
        q, k: Shape ``(T, d_k)``.
        v: Shape ``(T, d_v)``.
        alpha, beta: Shape ``(T,)`` decay and write-step gates.
        initial_state: Optional ``(d_v, d_k)`` initial memory matrix (default zeros).

    Returns:
        ``(outputs, final_state)`` with shapes ``(T, d_v)`` and ``(d_v, d_k)``.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    a_arr = np.asarray(alpha, dtype=np.float64)
    b_arr = np.asarray(beta, dtype=np.float64)

    if q_arr.ndim != 2 or k_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError("q, k, v must be 2D arrays")
    n_steps, d_k = k_arr.shape
    if q_arr.shape != (n_steps, d_k):
        raise ValueError("q and k must have identical shape (T, d_k)")
    if v_arr.shape[0] != n_steps:
        raise ValueError("v must have length T matching k")
    if a_arr.shape != (n_steps,) or b_arr.shape != (n_steps,):
        raise ValueError("alpha and beta must have shape (T,)")
    if not (
        np.all(np.isfinite(q_arr))
        and np.all(np.isfinite(k_arr))
        and np.all(np.isfinite(v_arr))
        and np.all(np.isfinite(a_arr))
        and np.all(np.isfinite(b_arr))
    ):
        raise ValueError("Inputs must contain only finite values")

    d_v = v_arr.shape[1]
    if initial_state is None:
        state = np.zeros((d_v, d_k), dtype=np.float64)
    else:
        state = np.asarray(initial_state, dtype=np.float64).copy()
        if state.shape != (d_v, d_k) or not np.all(np.isfinite(state)):
            raise ValueError(f"initial_state must be finite with shape ({d_v}, {d_k})")

    outputs = np.empty((n_steps, d_v), dtype=np.float64)
    for t in range(n_steps):
        state = gated_deltanet_step(state, k_arr[t], v_arr[t], float(a_arr[t]), float(b_arr[t]))
        outputs[t] = state @ q_arr[t]
    return outputs, state


def gated_deltanet_chunkwise_wy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    chunk_size: int = 8,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chunkwise parallel Gated DeltaNet via Gated WY representation.

    Within each chunk of length ``c <= chunk_size``:
    - Let ``gamma_t = prod_{j=1}^t alpha_j`` (computed in log-space for ``alpha > 0``).
    - Unit lower-triangular ``A_{t, j} = delta_{t,j} + 1[j<t] * beta_t * (gamma_t / gamma_j) * (k_j^T k_t)``.
    - WY factors (state-independent): ``W = A^{-1} diag(beta * gamma) K``, ``U = A^{-1} diag(beta) V``.
    - Effective chunk writes: ``U_eff = U - W S_{start}^T``.
    - Outputs: ``O = diag(gamma) Q S_{start}^T + (M_decay * (Q K^T)) U_eff``.
    - End state: ``S_{end} = gamma_c S_{start} + (diag(gamma_c / gamma) U_eff)^T K``.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    a_arr = np.asarray(alpha, dtype=np.float64)
    b_arr = np.asarray(beta, dtype=np.float64)

    if q_arr.ndim != 2 or k_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError("q, k, v must be 2D arrays")
    n_steps, d_k = k_arr.shape
    if q_arr.shape != (n_steps, d_k) or v_arr.shape[0] != n_steps:
        raise ValueError("Incompatible shapes for q, k, v")
    if a_arr.shape != (n_steps,) or b_arr.shape != (n_steps,):
        raise ValueError("alpha and beta must have shape (T,)")
    if np.any(a_arr <= 0.0) or not np.all(np.isfinite(a_arr)):
        raise ValueError("alpha must be strictly positive and finite for log-space WY chunking")

    d_v = v_arr.shape[1]
    if initial_state is None:
        state = np.zeros((d_v, d_k), dtype=np.float64)
    else:
        state = np.asarray(initial_state, dtype=np.float64).copy()
        if state.shape != (d_v, d_k) or not np.all(np.isfinite(state)):
            raise ValueError(f"initial_state must be finite with shape ({d_v}, {d_k})")

    outputs = np.empty((n_steps, d_v), dtype=np.float64)
    for start in range(0, n_steps, chunk_size):
        end = min(start + chunk_size, n_steps)
        c = end - start
        qc = q_arr[start:end]
        kc = k_arr[start:end]
        vc = v_arr[start:end]
        ac = a_arr[start:end]
        bc = b_arr[start:end]

        log_g = np.cumsum(np.log(ac))
        gamma = np.exp(log_g)
        log_ratio = log_g[:, None] - log_g[None, :]

        tril_strict = np.tril(np.ones((c, c), dtype=bool), k=-1)
        tril_incl = np.tril(np.ones((c, c), dtype=bool), k=0)
        decay_strict = np.where(tril_strict, np.exp(np.where(tril_strict, log_ratio, 0.0)), 0.0)
        decay_incl = np.where(tril_incl, np.exp(np.where(tril_incl, log_ratio, 0.0)), 0.0)

        a_mat = np.eye(c, dtype=np.float64) + (bc[:, None] * decay_strict) * (kc @ kc.T)
        w_mat = np.linalg.solve(a_mat, (bc * gamma)[:, None] * kc)
        u_mat = np.linalg.solve(a_mat, bc[:, None] * vc)
        u_eff = u_mat - w_mat @ state.T

        m_intra = decay_incl * (qc @ kc.T)
        outputs[start:end] = (gamma[:, None] * qc) @ state.T + m_intra @ u_eff

        tail_decay = np.exp(log_g[-1] - log_g)
        state = gamma[-1] * state + (tail_decay[:, None] * u_eff).T @ kc

    return outputs, state


def run_demo() -> dict[str, object]:
    """Run deterministic G21 demo: hand overwrite example & WY chunkwise equivalence."""
    # 1. Exact hand-verifiable targeted overwrite example
    s0_hand = np.array([[10.0, 0.0]], dtype=np.float64)
    k_hand = np.array([0.6, 0.8], dtype=np.float64)
    v_hand = np.array([10.0], dtype=np.float64)
    s1_hand = gated_deltanet_step(s0_hand, k_hand, v_hand, alpha=1.0, beta=1.0)
    recall_hand = float((s1_hand @ k_hand)[0])

    # 2. WY chunkwise parallel vs. step-by-step recurrence equivalence
    rng = np.random.default_rng(21)
    n_steps, d_k, d_v = 40, 16, 12
    q = rng.standard_normal((n_steps, d_k))
    k = rng.standard_normal((n_steps, d_k))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((n_steps, d_v))
    alpha = rng.uniform(0.75, 0.99, size=n_steps)
    beta = rng.uniform(0.2, 1.2, size=n_steps)
    s0 = rng.standard_normal((d_v, d_k)) * 0.5

    out_rec, s_rec = gated_deltanet_recurrent(q, k, v, alpha, beta, initial_state=s0)
    out_wy, s_wy = gated_deltanet_chunkwise_wy(
        q, k, v, alpha, beta, chunk_size=8, initial_state=s0
    )

    max_out_err = float(np.max(np.abs(out_rec - out_wy)))
    max_state_err = float(np.max(np.abs(s_rec - s_wy)))

    return {
        "kernel_id": "G21",
        "hand_s1": np.round(s1_hand[0], 6).tolist(),
        "hand_s1_dot_k": round(recall_hand, 6),
        "wy_max_output_error": max_out_err,
        "wy_max_state_error": max_state_err,
    }


if __name__ == "__main__":
    print(run_demo())
