"""G28 (Ch19): Moshi 80 ms 17-Stream Orthogonal Embedding Addition & Delta_a Delay Step.

Demonstrates the core dual-stream full-duplex mechanics of Moshi (12.5 Hz / 80 ms frame):
- 17 parallel input streams (1 inner-monologue text + 8 system RVQ + 8 user RVQ)
  projected into mutually orthogonal subspaces so summed hidden states incur zero
  cross-stream interference.
- Acoustic delay pattern ``Delta_a``: semantic codebook ``q=0`` has delay ``0``,
  while acoustic codebooks ``q=1..Q-1`` share delay ``Delta_a``. For ``Q=4, Delta_a=1``
  at ``80 ms/frame``, all 4 codebooks of frame 0 arrive together at exact ``160 ms``.
- Inference-time user-side Depth Transformer skipping: because live user audio comes
  from the microphone rather than generation, skipping user Depth yields identical
  system logits/tokens while saving exact 50% of Depth Transformer compute.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import numpy as np


FRAME_MS_DEFAULT: float = 80.0
MOSHI_NUM_STREAMS: int = 17  # 1 text + 8 system audio + 8 user audio


def moshi_delay_align(
    tokens: np.ndarray,
    *,
    delta_a: int = 1,
    pad_token: int = -1,
    frame_ms: float = FRAME_MS_DEFAULT,
) -> dict[str, object]:
    """Apply Moshi acoustic delay pattern ``[0, delta_a, ..., delta_a]`` to ``(T, Q)`` tokens.

    Semantic codebook ``q=0`` is emitted at step ``t`` (``(t + 1) * frame_ms``);
    acoustic codebooks ``q=1..Q-1`` are delayed by ``delta_a`` steps so all ``Q``
    codes of frame 0 are complete at step ``t = delta_a`` (``(delta_a + 1) * frame_ms``).
    """
    tok = np.asarray(tokens, dtype=np.int64)
    if tok.ndim != 2 or tok.shape[0] < 1 or tok.shape[1] < 2:
        raise ValueError("tokens must have shape (T, Q) with T >= 1 and Q >= 2")
    if delta_a < 0 or frame_ms <= 0.0:
        raise ValueError("delta_a must be >= 0 and frame_ms > 0")

    t_len, q_books = tok.shape
    out_len = t_len + delta_a
    delayed = np.full((out_len, q_books), pad_token, dtype=np.int64)
    delayed[:t_len, 0] = tok[:, 0]
    delayed[delta_a : delta_a + t_len, 1:] = tok[:, 1:]

    # Frame 0 semantic arrives at step 0; frame 0 acoustic arrives at step delta_a.
    first_frame_ready_step = int(delta_a)
    first_frame_ready_ms = float((first_frame_ready_step + 1) * frame_ms)
    step_times_ms = [float((step + 1) * frame_ms) for step in range(out_len)]

    return {
        "delayed": delayed,
        "delays": [0] + [int(delta_a)] * (q_books - 1),
        "first_frame_ready_step": first_frame_ready_step,
        "first_frame_ready_ms": first_frame_ready_ms,
        "step_times_ms": step_times_ms,
    }


def moshi_delay_unalign(delayed: np.ndarray, *, delta_a: int = 1) -> np.ndarray:
    """Invert ``moshi_delay_align`` to recover the original aligned ``(T, Q)`` codebooks."""
    arr = np.asarray(delayed, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] <= delta_a or arr.shape[1] < 2:
        raise ValueError("delayed must have shape (T + delta_a, Q) with T >= 1, Q >= 2")
    t_len = arr.shape[0] - delta_a
    recovered = np.empty((t_len, arr.shape[1]), dtype=np.int64)
    recovered[:, 0] = arr[:t_len, 0]
    recovered[:, 1:] = arr[delta_a : delta_a + t_len, 1:]
    return recovered


def build_orthogonal_stream_embeddings(
    n_streams: int = MOSHI_NUM_STREAMS,
    vocab_size: int = 32,
    subspace_dim: int = 4,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct block-orthogonal embedding tables for ``n_streams`` parallel streams.

    Embeds each stream ``s`` into its own disjoint subspace of ``D = n_streams * subspace_dim``
    rotated by a shared Haar-like orthogonal matrix ``Q`` so every pair of streams satisfies
    ``<e_{s1}, e_{s2}> = 0`` while spanning dense coordinates in ``R^D``.
    """
    rng = np.random.default_rng(seed)
    d_model = n_streams * subspace_dim
    # Deterministic orthogonal basis via QR decomposition.
    rand_mat = rng.normal(0.0, 1.0, size=(d_model, d_model))
    q_orth, r_mat = np.linalg.qr(rand_mat)
    q_orth *= np.sign(np.diag(r_mat))[None, :]

    tables = np.zeros((n_streams, vocab_size, d_model), dtype=np.float64)
    for s in range(n_streams):
        local = rng.normal(0.0, 1.0, size=(vocab_size, subspace_dim))
        basis_slice = q_orth[:, s * subspace_dim : (s + 1) * subspace_dim]
        tables[s] = local @ basis_slice.T
    return tables, q_orth


def moshi_dual_stream_step(
    stream_tokens: np.ndarray,
    *,
    n_codebooks: int = 8,
    vocab_size: int = 32,
    subspace_dim: int = 4,
    skip_user_depth: bool = True,
    seed: int = 19,
) -> dict[str, object]:
    """Execute one Moshi 80 ms temporal+depth step with optional user-Depth skipping.

    Parameters
    ----------
    stream_tokens : 1D int array of length ``1 + 2 * n_codebooks``
        Current step input tokens: ``[text, sys_cb0..sys_cb(Q-1), usr_cb0..usr_cb(Q-1)]``.
    skip_user_depth : bool
        - ``False`` (training / full): runs Depth Transformer on both system (``Q`` steps)
          and user (``Q`` steps) streams -> ``2*Q`` Depth steps.
        - ``True`` (inference): skips user-side Depth Transformer (user audio comes from mic)
          -> ``Q`` Depth steps, bit-identical system outputs, exact 50% Depth compute saved.
    """
    toks = np.asarray(stream_tokens, dtype=np.int64)
    expected_streams = 1 + 2 * n_codebooks
    if toks.ndim != 1 or toks.size != expected_streams:
        raise ValueError(f"stream_tokens must have length 1 + 2*Q = {expected_streams}")
    if np.any(toks < 0) or np.any(toks >= vocab_size):
        raise ValueError(f"all stream_tokens must lie in [0, {vocab_size - 1}]")

    tables, _ = build_orthogonal_stream_embeddings(
        n_streams=expected_streams,
        vocab_size=vocab_size,
        subspace_dim=subspace_dim,
        seed=seed,
    )
    d_model = expected_streams * subspace_dim

    # 1. Orthogonal 17-stream embedding lookup and summation.
    stream_vecs = np.stack([tables[s, toks[s]] for s in range(expected_streams)], axis=0)
    gram = stream_vecs @ stream_vecs.T
    off_diag = gram - np.diag(np.diag(gram))
    max_cross_dot = float(np.max(np.abs(off_diag)))
    h_temporal_in = np.sum(stream_vecs, axis=0)

    # 2. Deterministic Temporal Transformer single-step projection (shared across both modes).
    rng = np.random.default_rng(seed + 100)
    w_temp = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(d_model, d_model))
    h_temporal = np.tanh(w_temp @ h_temporal_in)

    # 3. Depth Transformer weights (autoregressive over codebooks q = 0..Q-1).
    d_depth = 32
    w_in_sys = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(d_depth, d_model))
    w_rec_sys = rng.normal(0.0, 1.0 / np.sqrt(d_depth), size=(d_depth, d_depth))
    w_head_sys = rng.normal(0.0, 1.0 / np.sqrt(d_depth), size=(n_codebooks, vocab_size, d_depth))
    emb_depth_sys = rng.normal(0.0, 0.25, size=(vocab_size, d_depth))

    w_in_usr = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(d_depth, d_model))
    w_rec_usr = rng.normal(0.0, 1.0 / np.sqrt(d_depth), size=(d_depth, d_depth))
    w_head_usr = rng.normal(0.0, 1.0 / np.sqrt(d_depth), size=(n_codebooks, vocab_size, d_depth))
    emb_depth_usr = rng.normal(0.0, 0.25, size=(vocab_size, d_depth))

    # FLOPs per single Depth step: recurrence (2*d_depth^2) + output head (2*vocab*d_depth).
    flops_per_depth_step = 2 * d_depth * d_depth + 2 * vocab_size * d_depth

    def _run_depth_branch(
        w_in: np.ndarray,
        w_rec: np.ndarray,
        w_head: np.ndarray,
        emb_prev: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        state = np.tanh(w_in @ h_temporal)
        logits_out = np.zeros((n_codebooks, vocab_size), dtype=np.float64)
        tokens_out = np.zeros(n_codebooks, dtype=np.int64)
        for q in range(n_codebooks):
            state = np.tanh(w_rec @ state)
            logits_q = w_head[q] @ state
            logits_out[q] = logits_q
            tok_q = int(np.argmax(logits_q))
            tokens_out[q] = tok_q
            state = state + emb_prev[tok_q]
        return logits_out, tokens_out

    sys_logits, sys_tokens = _run_depth_branch(w_in_sys, w_rec_sys, w_head_sys, emb_depth_sys)
    depth_steps = n_codebooks

    user_logits: np.ndarray | None = None
    user_tokens: np.ndarray | None = None
    if not skip_user_depth:
        user_logits, user_tokens = _run_depth_branch(w_in_usr, w_rec_usr, w_head_usr, emb_depth_usr)
        depth_steps += n_codebooks

    return {
        "n_streams": expected_streams,
        "max_cross_stream_dot": max_cross_dot,
        "h_temporal": h_temporal,
        "system_logits": sys_logits,
        "system_tokens": sys_tokens,
        "user_logits": user_logits,
        "user_tokens": user_tokens,
        "depth_steps_executed": int(depth_steps),
        "depth_flops": int(depth_steps * flops_per_depth_step),
        "skip_user_depth": bool(skip_user_depth),
    }


def run_demo() -> dict[str, object]:
    """Run G28 Q=4 Delta_a=1 160 ms alignment & 17-stream 50% Depth saving demo."""
    # 1. Q=4, Delta_a=1 delay alignment at 80 ms/frame -> frame 0 all 4 codes ready at 160 ms.
    sample_codes = np.array(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
        ],
        dtype=np.int64,
    )
    aligned = moshi_delay_align(sample_codes, delta_a=1, frame_ms=80.0)
    recovered = moshi_delay_unalign(aligned["delayed"], delta_a=1)

    # 2. 17-stream orthogonal sum (1 text + 8 sys + 8 usr) & skip_user_depth parity.
    stream_tokens = np.arange(MOSHI_NUM_STREAMS, dtype=np.int64) % 32
    full_step = moshi_dual_stream_step(stream_tokens, n_codebooks=8, skip_user_depth=False)
    infer_step = moshi_dual_stream_step(stream_tokens, n_codebooks=8, skip_user_depth=True)

    sys_logit_diff = float(np.max(np.abs(full_step["system_logits"] - infer_step["system_logits"])))
    sys_tokens_exact = bool(np.array_equal(full_step["system_tokens"], infer_step["system_tokens"]))
    depth_flops_saved_ratio = 1.0 - (
        float(infer_step["depth_flops"]) / float(full_step["depth_flops"])
    )

    return {
        "kernel_id": "G28",
        "delay_q4_delta1": {
            "Q": 4,
            "delta_a": 1,
            "frame_ms": 80.0,
            "first_frame_ready_step": int(aligned["first_frame_ready_step"]),
            "first_frame_ready_ms": float(aligned["first_frame_ready_ms"]),
            "roundtrip_exact": bool(np.array_equal(sample_codes, recovered)),
        },
        "dual_stream_17": {
            "n_streams": int(infer_step["n_streams"]),
            "max_cross_stream_dot": float(infer_step["max_cross_stream_dot"]),
            "full_depth_steps": int(full_step["depth_steps_executed"]),
            "infer_depth_steps": int(infer_step["depth_steps_executed"]),
            "depth_flops_saved_ratio": float(depth_flops_saved_ratio),
            "system_logits_max_diff": sys_logit_diff,
            "system_tokens_exact": sys_tokens_exact,
        },
    }


__all__ = [
    "FRAME_MS_DEFAULT",
    "MOSHI_NUM_STREAMS",
    "build_orthogonal_stream_embeddings",
    "moshi_delay_align",
    "moshi_delay_unalign",
    "moshi_dual_stream_step",
    "run_demo",
]
