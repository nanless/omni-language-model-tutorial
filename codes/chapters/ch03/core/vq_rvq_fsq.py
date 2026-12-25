"""Chapter 3 pure-NumPy quantization core: VQ-VAE STE, EMA, SimVQ, Rotation Trick,
Factorized L2-VQ, RVQ / Split-RVQ, and Implicit Quantizers (FSQ / LFQ / BSQ).

Pedagogical Map (Ch 03 §3.1–§3.3, ``chapters/03_neural-codecs-tokenizers.md``):
- §3.1.3 (Eq. 3-5..3-10): VQ-VAE STE exact forward/backward gradients, codebook
  utilization & perplexity, EMA online k-means with dead-code expiration reset,
  SimVQ global coupled projection ``C_eff = C @ W``, and Rotation Trick ``SO(D)``
  gradient transport.
- §3.2.1–§3.2.4 (Eq. 3-11..3-17): Codec bitrate arithmetic, N9 ``(T, Q) <-> (Q, T)``
  axis bridge, multi-stage RVQ with quantizer dropout, DAC factorized L2-normalized
  spherical VQ, and implicit lookup-free quantizers (FSQ, LFQ, BSQ).
- §3.3.1 (Eq. 3-18..3-21): Mimi Split-RVQ parallel semantic/acoustic decoupling and
  WavLM-Large Layer-6 cosine distillation loss.

Epistemic Layer:
- ``[Exact Algorithm]`` across all quantization, gradient, and distillation routines:
  every forward/backward formula matches finite differences to machine precision.
"""
from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# Validation & Tensor Layout Helpers (N9)
# ---------------------------------------------------------------------------

def _as_2d_float(arr: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def swap_time_codebook_axes(tokens: np.ndarray) -> np.ndarray:
    """[Exact Algorithm] Bridge time-major ``(..., T, Q)`` and codebook-major ``(..., Q, T)`` layouts (Ch 03 §3.2.1, N9)."""
    arr = np.asarray(tokens)
    if arr.ndim not in (2, 3):
        raise ValueError("tokens must have shape (T, Q) or (B, T, Q)")
    return np.swapaxes(arr, -2, -1)


# ---------------------------------------------------------------------------
# Bitrate & Utilization / Perplexity Diagnostics
# ---------------------------------------------------------------------------

def codec_bitrate_bps(frame_rate_hz: float, codebook_sizes: list[int] | tuple[int, ...]) -> float:
    """[Exact Algorithm] Discrete codec bitrate ``R = f_r * sum_q log2(V_q)`` in bps (Ch 03 §3.2.1, Eq. 3-11 & 3-21)."""
    if frame_rate_hz <= 0.0 or not math.isfinite(frame_rate_hz):
        raise ValueError("frame_rate_hz must be finite and strictly positive")
    if not codebook_sizes:
        raise ValueError("codebook_sizes must be non-empty")
    bits_per_frame = 0.0
    for v in codebook_sizes:
        if not isinstance(v, (int, np.integer)) or int(v) < 2:
            raise ValueError("every codebook vocabulary size V_q must be an integer >= 2")
        bits_per_frame += math.log2(int(v))
    return float(frame_rate_hz * bits_per_frame)


def hybrid_vq_fsq_bitrate(
    frame_rate_hz: float = 12.5,
    semantic_vocab_size: int = 8192,
    fsq_levels: list[int] | tuple[int, ...] = (21,) * 36,
    *,
    semantic_codebooks: int = 1,
) -> dict[str, float | int]:
    """[Exact Algorithm] Bitrate accounting for hybrid semantic VQ + multi-dim acoustic FSQ codecs.

    Models 2026 hybrid tokenizers such as Voxtral Codec (arXiv:2603.25551, 12.5 Hz semantic VQ
    paired with 36-dimensional acoustic FSQ):
        R_total = f_r * (Q_sem * log2(V_sem) + sum_{d=1}^{D_fsq} log2(L_d)).
    """
    if frame_rate_hz <= 0.0 or not math.isfinite(frame_rate_hz):
        raise ValueError("frame_rate_hz must be finite and strictly positive")
    if not isinstance(semantic_vocab_size, (int, np.integer)) or int(semantic_vocab_size) < 2:
        raise ValueError("semantic_vocab_size must be an integer >= 2")
    if not isinstance(semantic_codebooks, (int, np.integer)) or int(semantic_codebooks) < 1:
        raise ValueError("semantic_codebooks must be an integer >= 1")
    if not fsq_levels:
        raise ValueError("fsq_levels must be non-empty")
    fsq_bits_per_frame = 0.0
    for lv in fsq_levels:
        if not isinstance(lv, (int, np.integer)) or int(lv) < 2:
            raise ValueError("every FSQ level L_d must be an integer >= 2")
        fsq_bits_per_frame += math.log2(int(lv))

    sem_bits_per_frame = int(semantic_codebooks) * math.log2(int(semantic_vocab_size))
    total_bits_per_frame = sem_bits_per_frame + fsq_bits_per_frame
    semantic_bps = float(frame_rate_hz * sem_bits_per_frame)
    fsq_bps = float(frame_rate_hz * fsq_bits_per_frame)
    total_bps = semantic_bps + fsq_bps
    return {
        "frame_rate_hz": float(frame_rate_hz),
        "semantic_codebooks": int(semantic_codebooks),
        "semantic_vocab_size": int(semantic_vocab_size),
        "fsq_dim": int(len(fsq_levels)),
        "semantic_bits_per_frame": float(sem_bits_per_frame),
        "fsq_bits_per_frame": float(fsq_bits_per_frame),
        "total_bits_per_frame": float(total_bits_per_frame),
        "semantic_bps": semantic_bps,
        "fsq_bps": fsq_bps,
        "total_bps": total_bps,
        "total_kbps": total_bps / 1000.0,
        "semantic_share_pct": 100.0 * semantic_bps / max(total_bps, 1e-12),
        "fsq_share_pct": 100.0 * fsq_bps / max(total_bps, 1e-12),
    }


def nonuniform_rvq_bitrate(
    frame_rate_hz: float = 25.0,
    codebook_specs: list[tuple[int, int]] | tuple[tuple[int, int], ...] | list[int] | tuple[int, ...] = (
        (2, 1024),
        (18, 128),
    ),
    *,
    active_codebooks: int | None = None,
) -> dict[str, object]:
    """[Exact Algorithm] Bitrate accounting for non-uniform RVQ layouts (e.g. MiMo-Audio-Tokenizer).

    Default ``((2, 1024), (18, 128))`` at ``25.0 Hz`` matches MiMo-Audio-Tokenizer (arXiv:2512.23808):
      - Full 20-cb: ``25 * (2*10 + 18*7) = 3,650 bps`` (``3.65 kbps``)
      - 12-cb truncation: ``25 * (2*10 + 10*7) = 2,250 bps`` (``2.25 kbps``)
      - 4-cb truncation: ``25 * (2*10 + 2*7) = 850 bps`` (``0.85 kbps``)
    """
    if frame_rate_hz <= 0.0 or not math.isfinite(frame_rate_hz):
        raise ValueError("frame_rate_hz must be finite and strictly positive")
    if not codebook_specs:
        raise ValueError("codebook_specs must be non-empty")

    expanded: list[int] = []
    for item in codebook_specs:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError("tuple spec must be (count, vocab_size)")
            count, vocab = item
            if not isinstance(count, (int, np.integer)) or int(count) < 1:
                raise ValueError("codebook count must be an integer >= 1")
            if not isinstance(vocab, (int, np.integer)) or int(vocab) < 2:
                raise ValueError("vocab_size must be an integer >= 2")
            expanded.extend([int(vocab)] * int(count))
        elif isinstance(item, (int, np.integer)):
            if int(item) < 2:
                raise ValueError("vocab_size must be an integer >= 2")
            expanded.append(int(item))
        else:
            raise TypeError("codebook_specs items must be int or (count, vocab_size)")

    total_cb = len(expanded)
    n_active = total_cb if active_codebooks is None else int(active_codebooks)
    if not (1 <= n_active <= total_cb):
        raise ValueError(f"active_codebooks must lie in [1, {total_cb}]")

    active_sizes = expanded[:n_active]
    bitrate_bps = codec_bitrate_bps(frame_rate_hz, active_sizes)
    bits_per_frame = bitrate_bps / float(frame_rate_hz)

    max_vocab = max(active_sizes)
    uniform_max_bps = codec_bitrate_bps(frame_rate_hz, [max_vocab] * n_active)
    saving_pct = 100.0 * (1.0 - bitrate_bps / max(uniform_max_bps, 1e-12))

    # Group consecutive identical vocabulary sizes for readable stage summaries
    stages: list[dict[str, float | int]] = []
    for v in active_sizes:
        if stages and stages[-1]["vocab_size"] == v:
            stages[-1]["count"] = int(stages[-1]["count"]) + 1
        else:
            stages.append({"count": 1, "vocab_size": v, "bits_each": math.log2(v)})
    for st in stages:
        st["stage_bits_per_frame"] = float(st["count"]) * float(st["bits_each"])
        st["stage_bps"] = float(frame_rate_hz) * float(st["stage_bits_per_frame"])

    return {
        "frame_rate_hz": float(frame_rate_hz),
        "total_codebooks": total_cb,
        "active_codebooks": n_active,
        "active_vocab_sizes": active_sizes,
        "bits_per_frame": float(bits_per_frame),
        "bitrate_bps": float(bitrate_bps),
        "bitrate_kbps": float(bitrate_bps / 1000.0),
        "uniform_max_vocab_kbps": float(uniform_max_bps / 1000.0),
        "bitrate_saving_pct": float(saving_pct),
        "stage_breakdown": stages,
    }


def merge_frame_runs(tokens: list[int], max_run: int) -> list[tuple[int, int]]:
    """Represent each run as (token, duration in frames), splitting long runs (§3.4)."""
    if type(max_run) is not int or max_run < 1:
        raise ValueError("max_run must be a positive integer")
    units: list[tuple[int, int]] = []
    for token in tokens:
        if units and units[-1][0] == token and units[-1][1] < max_run:
            units[-1] = (token, units[-1][1] + 1)
        else:
            units.append((token, 1))
    return units


def merge_acoustic_bigram(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """One left-to-right, nonoverlapping BPE merge pass for E03-12."""
    if new_id in tokens or new_id in pair:
        raise ValueError("new_id must be a fresh token")
    merged: list[int] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def codebook_utilization_and_perplexity(indices: np.ndarray, vocab_size: int) -> dict[str, float]:
    """[Exact Algorithm] Codebook active ratio, entropy (nats), and perplexity ``exp(H)`` (Ch 03 §3.1.3, Eq. 3-6)."""
    if not isinstance(vocab_size, (int, np.integer)) or int(vocab_size) < 2:
        raise ValueError("vocab_size must be an integer >= 2")
    idx = np.asarray(indices, dtype=np.int64).ravel()
    if idx.size == 0:
        raise ValueError("indices must be non-empty")
    if np.any(idx < 0) or np.any(idx >= vocab_size):
        raise ValueError("indices contain out-of-range code IDs")
    counts = np.bincount(idx, minlength=int(vocab_size)).astype(np.float64)
    active = int(np.sum(counts > 0.0))
    probs = counts[counts > 0.0] / float(idx.size)
    entropy = float(-np.sum(probs * np.log(probs)))
    ppl = math.exp(entropy)
    return {
        "active_codes": float(active),
        "vocab_size": float(vocab_size),
        "utilization": float(active / vocab_size),
        "entropy_nats": entropy,
        "perplexity": ppl,
        "normalized_perplexity": float(ppl / vocab_size),
    }


# ---------------------------------------------------------------------------
# 1. VQ-VAE Straight-Through Estimator (STE) & Rotation Trick
# ---------------------------------------------------------------------------

def vq_nearest_neighbors(z_e: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Euclidean nearest-neighbor lookup ``z_e (T, D)``, ``codebook (V, D)`` (Ch 03 §3.1.3, Eq. 3-5)."""
    z = _as_2d_float(z_e, "z_e")  # (T, D)
    cb = _as_2d_float(codebook, "codebook")  # (V, D)
    if z.shape[1] != cb.shape[1]:
        raise ValueError("z_e and codebook must share feature dimension D")
    # Direct (z - e)^2 avoids catastrophic cancellation of ||z||^2 + ||e||^2 - 2 z e^T on close vectors.
    dists = np.sum((z[:, None, :] - cb[None, :, :]) ** 2, axis=-1)  # (T, V)
    indices = np.argmin(dists, axis=-1)  # (T,)
    return indices, cb[indices]  # (T,), (T, D)


def vq_ste_forward_backward(
    z_e: np.ndarray,
    codebook: np.ndarray,
    grad_output: np.ndarray,
    *,
    beta: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] VQ-VAE STE forward & analytical commitment/codebook gradients (Ch 03 §3.1.3, Eq. 3-5).

    Loss per element (mean over ``T`` and ``D``):
        L_cb     = mean((sg[z_e] - z_q)^2)
        L_commit = beta * mean((z_e - sg[z_q])^2)

    Forward surrogate:
        z_q_ste = z_e + sg[z_q - z_e]  (numerically identical to z_q)

    Backward pass:
        dL/dz_e = grad_output + dL_commit/dz_e
        dL/de_k = sum_{t: idx[t]=k} dL_cb/dz_q[t]
    """
    z = _as_2d_float(z_e, "z_e")
    cb = _as_2d_float(codebook, "codebook")
    g_out = _as_2d_float(grad_output, "grad_output")
    if z.shape != g_out.shape:
        raise ValueError("grad_output must have the same shape as z_e")
    if beta < 0.0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and non-negative")

    indices, z_q = vq_nearest_neighbors(z, cb)
    # Exact STE surrogate expression (in NumPy, stop-grad is explicit in backward below)
    z_q_ste = z + (z_q - z)
    diff = z - z_q
    n_elem = float(z.size)

    loss_codebook = float(np.mean(diff ** 2))
    loss_commitment = float(beta * np.mean(diff ** 2))

    # Analytical gradients matching L = L_rec(z_q_ste) + L_cb + L_commit
    grad_z_e_ste = g_out.copy()
    grad_z_e_commit = (2.0 * beta / n_elem) * diff
    grad_z_e_total = grad_z_e_ste + grad_z_e_commit

    grad_codebook = np.zeros_like(cb)
    # d/de_k mean((z_e - e_k)^2) = -2 / (T*D) * (z_e - e_k)
    np.add.at(grad_codebook, indices, (-2.0 / n_elem) * diff)

    return {
        "indices": indices,
        "z_q": z_q,
        "z_q_ste": z_q_ste,
        "loss_codebook": loss_codebook,
        "loss_commitment": loss_commitment,
        "grad_z_e_ste": grad_z_e_ste,
        "grad_z_e_commit": grad_z_e_commit,
        "grad_z_e_total": grad_z_e_total,
        "grad_codebook": grad_codebook,
    }


def rotation_trick_forward_backward(
    z_e: np.ndarray,
    z_q: np.ndarray,
    grad_output: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """[Exact Algorithm] Rotation Trick VQ gradient transport (Ch 03 §3.1.3, Eq. 3-9 & 3-10; arXiv:2410.06424).

    Constructs per-frame proper rotation ``R in SO(D)`` (via two Householder reflections)
    and scalar scale ``lambda = ||z_q|| / ||z_e||`` for ``z_e, z_q, grad_output (T, D)``:
        z_q_rot = sg[lambda * R] @ z_e  ==  z_q   (forward)
        dL/dz_e = lambda * R^T @ grad_output      (backward)
    """
    ze = _as_2d_float(z_e, "z_e")
    zq = _as_2d_float(z_q, "z_q")
    g_out = _as_2d_float(grad_output, "grad_output")
    if ze.shape != zq.shape or ze.shape != g_out.shape:
        raise ValueError("z_e, z_q, and grad_output must share shape (T, D)")

    t_len, dim = ze.shape
    z_q_rot = np.empty_like(ze)
    grad_z_e = np.empty_like(ze)
    rot_mats = np.empty((t_len, dim, dim), dtype=np.float64)
    scales = np.empty(t_len, dtype=np.float64)
    eye = np.eye(dim, dtype=np.float64)

    for t in range(t_len):
        n_e = float(np.linalg.norm(ze[t]))
        n_q = float(np.linalg.norm(zq[t]))
        if n_e < eps or n_q < eps:
            rot = eye.copy()
            lam = 1.0
            z_q_rot[t] = zq[t]
            grad_z_e[t] = g_out[t]
        else:
            e_hat = ze[t] / n_e
            q_hat = zq[t] / n_q
            lam = n_q / n_e
            r_vec = e_hat + q_hat
            r_norm = float(np.linalg.norm(r_vec))
            if r_norm < eps:
                # Antipodal case (q_hat == -e_hat): construct a proper 180-deg rotation in SO(D)
                # (det(R) = +1 for all D >= 2) via two orthogonal Householder reflections H_u H_e.
                if dim == 1:
                    rot = -eye
                else:
                    k_min = int(np.argmin(np.abs(e_hat)))
                    u_vec = np.zeros(dim, dtype=np.float64)
                    u_vec[k_min] = 1.0
                    u_vec = u_vec - e_hat[k_min] * e_hat
                    u_hat = u_vec / float(np.linalg.norm(u_vec))
                    rot = eye - 2.0 * np.outer(e_hat, e_hat) - 2.0 * np.outer(u_hat, u_hat)
            else:
                r_hat = r_vec / r_norm
                # Fifty et al. Eq. (4): R = I - 2 r r^T + 2 q_hat e_hat^T
                # Check: R e_hat = e_hat - 2 (r^T e_hat) r + 2 q_hat (1) = q_hat
                # and R is orthogonal (R^T R = I) since R = H_q_perp H_r
                rot = eye - 2.0 * np.outer(r_hat, r_hat) + 2.0 * np.outer(q_hat, e_hat)
            z_q_rot[t] = lam * (rot @ ze[t])
            grad_z_e[t] = lam * (rot.T @ g_out[t])
        rot_mats[t] = rot
        scales[t] = lam

    return {
        "z_q_rot": z_q_rot,
        "grad_z_e": grad_z_e,
        "rotations": rot_mats,
        "scales": scales,
    }


# ---------------------------------------------------------------------------
# 2. EMA Codebook Update + Dead-Code Expiration & SimVQ + Factorized L2-VQ
# ---------------------------------------------------------------------------

def ema_codebook_update(
    z_e: np.ndarray,
    indices: np.ndarray,
    ema_count: np.ndarray,
    ema_sum: np.ndarray,
    *,
    decay: float = 0.99,
    eps: float = 1e-5,
    dead_threshold: float | None = 2.0,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray | int]:
    """[Exact Algorithm] Online k-means EMA codebook update + dead-code reset (Ch 03 §3.1.3, Eq. 3-7)."""
    z = _as_2d_float(z_e, "z_e")
    idx = np.asarray(indices, dtype=np.int64).ravel()
    count = np.asarray(ema_count, dtype=np.float64).copy()
    csum = _as_2d_float(ema_sum, "ema_sum").copy()
    vocab_size, dim = csum.shape
    if count.shape != (vocab_size,) or idx.size != z.shape[0] or z.shape[1] != dim:
        raise ValueError("shape mismatch among z_e, indices, ema_count, and ema_sum")
    if not (0.0 <= decay < 1.0):
        raise ValueError("decay must lie in [0, 1)")

    batch_counts = np.bincount(idx, minlength=vocab_size).astype(np.float64)
    batch_sums = np.zeros((vocab_size, dim), dtype=np.float64)
    np.add.at(batch_sums, idx, z)

    new_count = decay * count + (1.0 - decay) * batch_counts
    new_sum = decay * csum + (1.0 - decay) * batch_sums

    # Laplace-smoothed denominator prevents divide-by-zero on unvisited codes
    total_n = float(np.sum(new_count))
    if total_n > 0.0:
        denom = (new_count + eps) / (total_n + vocab_size * eps) * total_n
    else:
        denom = np.full(vocab_size, eps, dtype=np.float64)
    new_codebook = new_sum / np.maximum(denom[:, None], eps)

    n_reset = 0
    if dead_threshold is not None:
        dead_mask = new_count < dead_threshold
        dead_ids = np.flatnonzero(dead_mask)
        n_reset = int(dead_ids.size)
        if n_reset > 0:
            gen = rng if rng is not None else np.random.default_rng(0)
            sample_ids = gen.integers(0, z.shape[0], size=n_reset)
            replacement = z[sample_ids]
            new_codebook[dead_ids] = replacement
            new_count[dead_ids] = max(dead_threshold, 1.0)
            new_sum[dead_ids] = replacement * new_count[dead_ids, None]

    return {
        "codebook": new_codebook,
        "ema_count": new_count,
        "ema_sum": new_sum,
        "n_reset": n_reset,
    }


def simvq_forward_backward(
    z_e: np.ndarray,
    frozen_basis: np.ndarray,
    proj_w: np.ndarray,
    grad_output: np.ndarray,
    *,
    beta: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] SimVQ linear reparameterization ``C_eff = C @ W`` (Ch 03 §3.1.3, Eq. 3-8; arXiv:2411.02038).

    Latent basis ``C (V, D_c)`` stays frozen while linear projection ``W (D_c, D)`` is learned.
    Even if only 1 codeword fires, ``dL/dW = C^T dL/dC_eff`` moves all ``V`` rows of ``C_eff``
    together via Gram coupling ``C C^T``, eliminating isolated dead-code drift.
    """
    z = _as_2d_float(z_e, "z_e")
    basis = _as_2d_float(frozen_basis, "frozen_basis")
    w = _as_2d_float(proj_w, "proj_w")
    g_out = _as_2d_float(grad_output, "grad_output")
    if basis.shape[1] != w.shape[0] or w.shape[1] != z.shape[1] or g_out.shape != z.shape:
        raise ValueError("incompatible shapes for SimVQ: C (V, D_c), W (D_c, D), z_e (T, D)")

    c_eff = basis @ w
    vq_res = vq_ste_forward_backward(z, c_eff, g_out, beta=beta)
    indices = vq_res["indices"]
    # Total gradient on C_eff rows from codebook loss (and optional decoder STE)
    grad_c_eff = vq_res["grad_codebook"]
    # Chain rule: C_eff = C @ W => dL/dW = C^T @ dL/dC_eff
    grad_w = basis.T @ grad_c_eff

    return {
        "c_eff": c_eff,
        "indices": indices,
        "z_q": vq_res["z_q"],
        "loss_codebook": vq_res["loss_codebook"],
        "loss_commitment": vq_res["loss_commitment"],
        "grad_z_e_total": vq_res["grad_z_e_total"],
        "grad_c_eff_direct": grad_c_eff,
        "grad_w": grad_w,
    }


def l2_normalized_vq(
    z_e: np.ndarray,
    codebook: np.ndarray,
    *,
    w_in: np.ndarray | None = None,
    w_out: np.ndarray | None = None,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """[Exact Algorithm] Factorized L2-normalized spherical VQ (Ch 03 §3.2.2, Eq. 3-13; DAC arXiv:2306.06546)."""
    z = _as_2d_float(z_e, "z_e")
    cb = _as_2d_float(codebook, "codebook")
    u = z if w_in is None else z @ _as_2d_float(w_in, "w_in")
    if u.shape[1] != cb.shape[1]:
        raise ValueError("projected latent dimension must match codebook dimension d_c")

    u_hat = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), eps)
    cb_hat = cb / np.maximum(np.linalg.norm(cb, axis=-1, keepdims=True), eps)

    # Exact unit-sphere identity: ||u_hat - e_hat||^2 = 2 - 2 <u_hat, e_hat>
    cos_sim = u_hat @ cb_hat.T
    sq_dists = np.maximum(0.0, 2.0 - 2.0 * cos_sim)
    indices = np.argmin(sq_dists, axis=-1)
    q_hat = cb_hat[indices]
    z_q = q_hat if w_out is None else q_hat @ _as_2d_float(w_out, "w_out")

    return {
        "indices": indices,
        "u_hat": u_hat,
        "cb_hat": cb_hat,
        "cos_sim": cos_sim,
        "sq_dists": sq_dists,
        "z_q": z_q,
    }


# ---------------------------------------------------------------------------
# 3. Residual VQ (with Quantizer Dropout) & Mimi Split-RVQ Decoupling
# ---------------------------------------------------------------------------

def rvq_encode_decode(
    z_e: np.ndarray,
    codebooks: list[np.ndarray],
    *,
    active_quantizers: int | None = None,
) -> dict[str, np.ndarray | list[float]]:
    """[Exact Algorithm] Multi-stage RVQ with quantizer dropout / truncation (Ch 03 §3.2.1, Eq. 3-12)."""
    z = _as_2d_float(z_e, "z_e")
    if not codebooks:
        raise ValueError("codebooks must be a non-empty list")
    n_total = len(codebooks)
    n_active = n_total if active_quantizers is None else int(active_quantizers)
    if not (1 <= n_active <= n_total):
        raise ValueError(f"active_quantizers must lie in [1, {n_total}]")

    residual = z.copy()
    recon = np.zeros_like(z)
    sig_power = float(np.mean(z ** 2)) + 1e-12
    all_indices = []
    stage_mse: list[float] = []
    stage_snr_db: list[float] = []

    for q in range(n_active):
        idx, q_vec = vq_nearest_neighbors(residual, codebooks[q])
        recon = recon + q_vec
        residual = residual - q_vec
        mse = float(np.mean(residual ** 2))
        snr = 10.0 * math.log10(sig_power / max(mse, 1e-12))
        all_indices.append(idx)
        stage_mse.append(mse)
        stage_snr_db.append(snr)

    return {
        "indices": np.stack(all_indices, axis=1),  # (T, n_active)
        "recon": recon,
        "residual": residual,
        "stage_mse": stage_mse,
        "stage_snr_db": stage_snr_db,
    }


def wavlm_cosine_distillation_loss(
    z_sem_hat: np.ndarray,
    proj_p: np.ndarray,
    wavlm_target: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """[Exact Algorithm] Mimi WavLM-Large Layer-6 cosine distillation loss (Ch 03 §3.3.1, Eq. 3-20)."""
    z_sem = _as_2d_float(z_sem_hat, "z_sem_hat")
    p_mat = _as_2d_float(proj_p, "proj_p")
    target = _as_2d_float(wavlm_target, "wavlm_target")
    pred = z_sem @ p_mat
    if pred.shape != target.shape:
        raise ValueError("projected z_sem_hat shape must match wavlm_target")
    dot = np.sum(pred * target, axis=-1)
    denom = np.maximum(np.linalg.norm(pred, axis=-1) * np.linalg.norm(target, axis=-1), eps)
    return float(np.mean(1.0 - dot / denom))


def split_rvq_encode_decode(
    z_e: np.ndarray,
    w_in_sem: np.ndarray,
    w_out_sem: np.ndarray,
    sem_codebook: np.ndarray,
    w_in_ac: np.ndarray,
    w_out_ac: np.ndarray,
    ac_codebooks: list[np.ndarray],
    *,
    active_ac_quantizers: int | None = None,
) -> dict[str, np.ndarray | list[float]]:
    """[Exact Algorithm] Mimi Split-RVQ parallel semantic 1-VQ + acoustic RVQ (Ch 03 §3.3.1, Eq. 3-19; arXiv:2410.00037).

    Unlike sequential RVQ, the acoustic branch quantizes ``W_in^ac z_e`` in parallel rather
    than taking the semantic residual, avoiding WavLM distillation gradient interference,
    then recombines ``z_hat = z_sem_hat + z_ac_hat`` of shape ``(T, D)``.
    """
    z = _as_2d_float(z_e, "z_e")
    u_sem = z @ _as_2d_float(w_in_sem, "w_in_sem")
    sem_idx, sem_q = vq_nearest_neighbors(u_sem, sem_codebook)
    z_sem_hat = sem_q @ _as_2d_float(w_out_sem, "w_out_sem")

    u_ac = z @ _as_2d_float(w_in_ac, "w_in_ac")
    ac_res = rvq_encode_decode(u_ac, ac_codebooks, active_quantizers=active_ac_quantizers)
    z_ac_hat = ac_res["recon"] @ _as_2d_float(w_out_ac, "w_out_ac")

    z_hat = z_sem_hat + z_ac_hat
    indices = np.concatenate([sem_idx[:, None], ac_res["indices"]], axis=1)

    return {
        "indices": indices,
        "sem_indices": sem_idx,
        "ac_indices": ac_res["indices"],
        "z_sem_hat": z_sem_hat,
        "z_ac_hat": z_ac_hat,
        "z_hat": z_hat,
        "recon_mse": float(np.mean((z - z_hat) ** 2)),
        "ac_stage_mse": ac_res["stage_mse"],
    }


# ---------------------------------------------------------------------------
# 4. Implicit Lookup-Free Quantizers: FSQ, LFQ, BSQ
# ---------------------------------------------------------------------------

def _mixed_radix_strides(levels: np.ndarray) -> np.ndarray:
    strides = np.ones(levels.size, dtype=np.int64)
    for i in range(levels.size - 2, -1, -1):
        strides[i] = strides[i + 1] * int(levels[i + 1])
    return strides


def fsq_encode_decode(
    z_e: np.ndarray,
    levels: list[int] | tuple[int, ...],
) -> dict[str, np.ndarray | int]:
    """[Exact Algorithm] Finite Scalar Quantization (Ch 03 §3.2.4, Eq. 3-15; arXiv:2309.15505).

    Supports both odd and even levels ``L_d >= 2`` uniformly via half-width shifting before
    rounding so even levels (e.g., NeuCodec ``[4]*8``) never lose half-integer lattice points:
        h_d = (L_d - 1) / 2,  u_d = h_d * tanh(z_d),
        digit_d = clip(round(u_d + h_d), 0, L_d - 1),  z_hat_d = (digit_d - h_d) / h_d.
    """
    z = _as_2d_float(z_e, "z_e")
    lv = np.asarray(levels, dtype=np.int64)
    if lv.ndim != 1 or lv.size != z.shape[1] or np.any(lv < 2):
        raise ValueError("levels must be 1D integers >= 2 matching z_e.shape[1]")

    half_width = (lv.astype(np.float64) - 1.0) / 2.0
    bounded = np.tanh(z) * half_width[None, :]
    digits = np.clip(np.round(bounded + half_width[None, :]).astype(np.int64), 0, lv[None, :] - 1)
    centered = digits.astype(np.float64) - half_width[None, :]
    codes = centered / half_width[None, :]

    strides = _mixed_radix_strides(lv)
    token_ids = digits @ strides
    vocab_size = int(np.prod(lv))
    return {
        "token_ids": token_ids,
        "digits": digits,
        "codes": codes,
        "vocab_size": vocab_size,
    }


def fsq_indices_to_codes(token_ids: np.ndarray, levels: list[int] | tuple[int, ...]) -> np.ndarray:
    """[Exact Algorithm] Exact inverse bijection from FSQ mixed-radix IDs to ``[-1, 1]^d`` (Ch 03 §3.2.4, Eq. 3-15)."""
    lv = np.asarray(levels, dtype=np.int64)
    if lv.ndim != 1 or np.any(lv < 2):
        raise ValueError("levels must be 1D integers >= 2")
    vocab_size = int(np.prod(lv))
    ids = np.asarray(token_ids, dtype=np.int64).ravel()
    if np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("token_ids out of range for given FSQ levels")

    strides = _mixed_radix_strides(lv)
    digits = np.empty((ids.size, lv.size), dtype=np.int64)
    rem = ids.copy()
    for d in range(lv.size):
        digits[:, d] = rem // strides[d]
        rem = rem % strides[d]
    half_width = (lv.astype(np.float64) - 1.0) / 2.0
    return (digits.astype(np.float64) - half_width[None, :]) / half_width[None, :]


def lfq_encode_decode(
    z_e: np.ndarray,
    *,
    gamma: float = 1.0,
    temperature: float = 1.0,
) -> dict[str, np.ndarray | float | int]:
    """[Exact Algorithm] Lookup-Free Quantization with entropy regularizer (Ch 03 §3.2.4, Eq. 3-16; arXiv:2310.05737).

    Binary quantization ``sign(z) in {-1, +1}^d`` (ties >= 0 mapped to +1).
    When ``d <= 12``, computes exact per-sample and marginal code entropies over all ``2^d`` codes:
        L_ent = E_z[H(q(c | z))] - gamma * H(E_z[q(c | z)]).
    """
    z = _as_2d_float(z_e, "z_e")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    dim = z.shape[1]
    bits = (z >= 0.0).astype(np.int64)
    codes = np.where(bits == 1, 1.0, -1.0)
    powers = (1 << np.arange(dim - 1, -1, -1, dtype=np.int64))
    token_ids = bits @ powers
    vocab_size = 1 << dim

    # Exact factorized bit entropy + exact full-code entropy for manageable d <= 12
    # Since coordinates factorize under Euclidean distance to {-1,+1}^d:
    # P(b_i = 1 | z_i) = sigmoid(2 * z_i / temperature)
    logits = np.clip(2.0 * z / temperature, -40.0, 40.0)
    p_pos = 1.0 / (1.0 + np.exp(-logits))
    p_neg = 1.0 - p_pos
    eps = 1e-12
    # Conditional entropy decomposes strictly additively over dimensions!
    cond_ent_per_frame = -np.sum(
        p_pos * np.log(np.maximum(p_pos, eps)) + p_neg * np.log(np.maximum(p_neg, eps)),
        axis=-1,
    )
    sample_entropy = float(np.mean(cond_ent_per_frame))

    if dim <= 12:
        # Build exact soft code distribution q(c | z) of shape (T, 2^d)
        t_len = z.shape[0]
        q_dist = np.ones((t_len, 1), dtype=np.float64)
        for d_idx in range(dim):
            q_dist = np.concatenate(
                [q_dist * p_neg[:, d_idx : d_idx + 1], q_dist * p_pos[:, d_idx : d_idx + 1]],
                axis=1,
            )
        marginal = np.mean(q_dist, axis=0)
        marginal_entropy = float(-np.sum(marginal * np.log(np.maximum(marginal, eps))))
    else:
        # Independent-bit upper bound for large d > 12
        p_bar = np.mean(p_pos, axis=0)
        marginal_entropy = float(
            -np.sum(
                p_bar * np.log(np.maximum(p_bar, eps))
                + (1.0 - p_bar) * np.log(np.maximum(1.0 - p_bar, eps))
            )
        )

    entropy_loss = sample_entropy - gamma * marginal_entropy
    return {
        "token_ids": token_ids,
        "codes": codes,
        "vocab_size": vocab_size,
        "sample_entropy_nats": sample_entropy,
        "marginal_entropy_nats": marginal_entropy,
        "entropy_loss": float(entropy_loss),
    }


def bsq_encode_decode(z_e: np.ndarray, eps: float = 1e-8) -> dict[str, np.ndarray | float | int]:
    """[Exact Algorithm] Binary Spherical Quantization (Ch 03 §3.2.4, Eq. 3-17; arXiv:2406.07548).

    Projects ``z (T, d)`` onto the unit sphere ``u = z / ||z||_2``, quantizes to
    ``u_hat = sign(u) / sqrt(d)``, and enforces the worst-case squared error bound
    ``||u - u_hat||_2^2 <= 2 * (1 - 1 / sqrt(d))``. Reject rows with
    norm below eps: a clipped denominator would violate the unit-norm premise.
    """
    z = _as_2d_float(z_e, "z_e")
    dim = z.shape[1]
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if dim > 63:
        raise ValueError("BSQ token IDs require at most 63 bits in signed int64")
    # Rescale first so even a finite feature near the float64 limit is safe.
    scale = np.max(np.abs(z), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("BSQ needs a nonzero direction in every row")
    scaled = z / scale
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    if np.any(scale < eps / norm):
        raise ValueError("BSQ requires row norms >= eps")
    u = scaled / norm
    bits = (u >= 0.0).astype(np.int64)
    u_hat = np.where(bits == 1, 1.0, -1.0) / math.sqrt(dim)
    powers = (1 << np.arange(dim - 1, -1, -1, dtype=np.int64))
    token_ids = bits @ powers
    sq_errors = np.sum((u - u_hat) ** 2, axis=-1)
    theoretical_bound = 2.0 * (1.0 - 1.0 / math.sqrt(dim))

    return {
        "token_ids": token_ids,
        "u_unit": u,
        "u_hat": u_hat,
        "vocab_size": 1 << dim,
        "sq_errors": sq_errors,
        "max_sq_error": float(np.max(sq_errors)),
        "theoretical_bound": float(theoretical_bound),
    }
