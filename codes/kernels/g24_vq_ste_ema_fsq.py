"""G24 (Ch17): VQ-STE, EMA dead-code revival, multi-stage RVQ & FSQ mixed-radix bijection.

Implements:
1. Vector Quantization with Straight-Through Estimator (``z_q = z_e + sg[e - z_e]``),
   computing exact codebook loss, commitment loss, and analytic STE gradients.
2. Exponential Moving Average (EMA) codebook update with Laplace smoothing and
   dead-code revival (re-seeding inactive codewords from live encoder vectors).
3. Multi-stage Residual Vector Quantization (RVQ) encoder/decoder with residual
   energy decay and per-stage SNR tracking.
4. Finite Scalar Quantization (FSQ, Mentzer et al. 2023; Ch03 Eq. 3-15):
   - Even/odd level shift ``d_j = clip(round(h_j * tanh(z_j) + h_j), 0, L_j - 1)``
     with ``h_j = (L_j - 1) / 2`` preventing even-level vocabulary loss,
   - Big-endian mixed-radix bijective packing ``ID = sum_j d_j * prod_{r > j} L_r``
     and exact inverse unpacking,
   - Textbook anchor: ``L = [5, 3], q = [1, 0] -> d = [3, 1] -> ID = 10``.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def vq_ste_forward_backward(
    z_e: np.ndarray,
    codebook: np.ndarray,
    *,
    grad_z_q: np.ndarray | None = None,
    beta_cmt: float = 0.25,
) -> dict[str, object]:
    """VQ-STE forward pass ``z_q = z_e + sg[e - z_e]`` and exact analytic gradients.

    Args:
        z_e: Encoder outputs of shape ``(N, D)``.
        codebook: Codebook table of shape ``(K, D)``.
        grad_z_q: Upstream decoder gradient ``dL_rec / dz_q`` of shape ``(N, D)``
            (defaults to zeros when omitted).
        beta_cmt: Commitment loss weight (default ``0.25``).
    """
    ze = np.asarray(z_e, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    if ze.ndim != 2 or cb.ndim != 2 or ze.shape[1] != cb.shape[1]:
        raise ValueError("z_e (N, D) and codebook (K, D) must be 2D with matching D")
    if ze.shape[0] == 0 or cb.shape[0] == 0:
        raise ValueError("z_e and codebook must be non-empty")
    if not (np.all(np.isfinite(ze)) and np.all(np.isfinite(cb))):
        raise ValueError("z_e and codebook must be finite")

    # Squared Euclidean distance ||z_e - e_k||^2
    diff = ze[:, None, :] - cb[None, :, :]
    dists_sq = np.sum(diff * diff, axis=-1)
    indices = np.argmin(dists_sq, axis=1)
    quantized = cb[indices]

    # Forward identity z_q = z_e + sg[e - z_e] evaluates identically to quantized
    z_q = ze + (quantized - ze)

    err = ze - quantized
    codebook_loss = float(np.mean(np.sum(err * err, axis=-1)))
    commitment_loss = float(beta_cmt * codebook_loss)
    vq_loss = codebook_loss + commitment_loss

    # Analytic gradients (mean over N samples, sum over D)
    n_samples = float(ze.shape[0])
    if grad_z_q is None:
        g_up = np.zeros_like(ze)
    else:
        g_up = np.asarray(grad_z_q, dtype=np.float64)
        if g_up.shape != ze.shape or not np.all(np.isfinite(g_up)):
            raise ValueError("grad_z_q must be finite with the same shape as z_e")

    # Straight-through copies dL_rec/dz_q straight to z_e, plus commitment gradient
    grad_z_e = g_up + (2.0 * beta_cmt / n_samples) * (ze - quantized)
    grad_codebook = np.zeros_like(cb)
    for k in range(cb.shape[0]):
        mask = indices == k
        if np.any(mask):
            grad_codebook[k] = (2.0 / n_samples) * np.sum(quantized[mask] - ze[mask], axis=0)

    active_codes = int(np.unique(indices).size)
    return {
        "z_q": z_q,
        "indices": indices,
        "codebook_loss": codebook_loss,
        "commitment_loss": commitment_loss,
        "vq_loss": vq_loss,
        "grad_z_e": grad_z_e,
        "grad_codebook": grad_codebook,
        "utilization": active_codes / float(cb.shape[0]),
    }


def vq_ema_update_with_revival(
    z_e: np.ndarray,
    codebook: np.ndarray,
    ema_counts: np.ndarray,
    ema_sums: np.ndarray,
    *,
    decay: float = 0.99,
    laplace_eps: float = 1e-5,
    dead_threshold: float = 0.5,
    revival_noise_std: float = 1e-3,
    seed: int = 24,
) -> dict[str, object]:
    """Perform one EMA VQ codebook update step with deterministic dead-code revival."""
    ze = np.asarray(z_e, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    counts = np.asarray(ema_counts, dtype=np.float64).copy()
    sums = np.asarray(ema_sums, dtype=np.float64).copy()

    n_codes, d = cb.shape
    if ze.ndim != 2 or ze.shape[1] != d or counts.shape != (n_codes,) or sums.shape != (n_codes, d):
        raise ValueError("Inconsistent shapes for z_e, codebook, ema_counts, or ema_sums")
    if not (0.0 <= decay < 1.0):
        raise ValueError("decay must satisfy 0 <= decay < 1")

    diff = ze[:, None, :] - cb[None, :, :]
    indices = np.argmin(np.sum(diff * diff, axis=-1), axis=1)

    batch_counts = np.bincount(indices, minlength=n_codes).astype(np.float64)
    batch_sums = np.zeros((n_codes, d), dtype=np.float64)
    np.add.at(batch_sums, indices, ze)

    counts = decay * counts + (1.0 - decay) * batch_counts
    sums = decay * sums + (1.0 - decay) * batch_sums

    # Laplace smoothing prevents division by zero on low-count clusters
    total_n = float(np.sum(counts))
    if total_n > 0.0:
        smoothed = ((counts + laplace_eps) / (total_n + n_codes * laplace_eps)) * total_n
    else:
        smoothed = np.ones(n_codes, dtype=np.float64)
    new_cb = sums / smoothed[:, None]

    # Dead-code revival: re-seed underutilized codes from active batch encoder vectors
    dead_mask = counts < dead_threshold
    revived_indices = np.where(dead_mask)[0]
    if revived_indices.size > 0:
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, ze.shape[0], size=revived_indices.size)
        noise = rng.normal(0.0, revival_noise_std, size=(revived_indices.size, d))
        revived_vecs = ze[picks] + noise
        new_cb[revived_indices] = revived_vecs
        counts[revived_indices] = float(dead_threshold)
        sums[revived_indices] = revived_vecs * float(dead_threshold)

    return {
        "codebook": new_cb,
        "ema_counts": counts,
        "ema_sums": sums,
        "indices": indices,
        "revived_count": int(revived_indices.size),
        "revived_indices": revived_indices,
    }


def rvq_encode_decode(
    z_e: np.ndarray,
    codebooks: Sequence[np.ndarray],
) -> dict[str, object]:
    """Multi-stage Residual Vector Quantization (Ch03 Eq. 3-12).

    ``r_0 = z_e``, ``q_m = Q_m(r_{m-1})``, ``r_m = r_{m-1} - q_m``,
    ``z_hat = sum_{m=1}^Q q_m``.
    """
    ze = np.asarray(z_e, dtype=np.float64)
    if ze.ndim != 2 or ze.shape[0] == 0 or not np.all(np.isfinite(ze)):
        raise ValueError("z_e must be a finite non-empty 2D array (N, D)")
    if len(codebooks) < 1:
        raise ValueError("codebooks must contain at least 1 stage")

    residual = ze.copy()
    recon = np.zeros_like(ze)
    signal_power = float(np.mean(np.sum(ze * ze, axis=-1)))

    all_indices: list[np.ndarray] = []
    stage_mse: list[float] = []
    stage_snr_db: list[float] = []

    for cb_raw in codebooks:
        cb = np.asarray(cb_raw, dtype=np.float64)
        if cb.ndim != 2 or cb.shape[1] != ze.shape[1]:
            raise ValueError("Every RVQ stage codebook must have shape (K_q, D)")
        diff = residual[:, None, :] - cb[None, :, :]
        idx = np.argmin(np.sum(diff * diff, axis=-1), axis=1)
        q_vec = cb[idx]
        residual = residual - q_vec
        recon = recon + q_vec

        mse = float(np.mean(np.sum(residual * residual, axis=-1)))
        snr = float("inf") if mse == 0.0 else 10.0 * math.log10(signal_power / mse)
        all_indices.append(idx)
        stage_mse.append(mse)
        stage_snr_db.append(snr)

    return {
        "reconstructed": recon,
        "residual": residual,
        "indices": np.stack(all_indices, axis=1),  # (N, Q)
        "stage_mse": stage_mse,
        "stage_snr_db": stage_snr_db,
    }


def _validate_fsq_levels(levels: Sequence[int]) -> np.ndarray:
    lv = np.asarray(levels, dtype=np.int64)
    if lv.ndim != 1 or lv.size == 0 or np.any(lv < 2):
        raise ValueError("FSQ levels must be a non-empty sequence of integers >= 2")
    return lv


def fsq_strides(levels: Sequence[int]) -> np.ndarray:
    """Big-endian mixed-radix strides ``prod_{r > j} L_r`` (Ch03 Eq. 3-15)."""
    lv = _validate_fsq_levels(levels)
    strides = np.ones(lv.size, dtype=np.int64)
    for j in range(lv.size - 2, -1, -1):
        strides[j] = strides[j + 1] * lv[j + 1]
    return strides


def fsq_codes_to_ids(
    codes: np.ndarray,
    levels: Sequence[int],
    *,
    centered: bool = False,
) -> np.ndarray:
    """Pack FSQ per-dimension grid codes into unique mixed-radix IDs in ``[0, prod(L))``.

    Args:
        codes: Array of shape ``(..., D_fsq)``. If ``centered=False`` (default),
            expects integer non-negative digits ``d_j in {0, ..., L_j - 1}``.
            If ``centered=True``, accepts centered grid coordinates
            ``q_j = d_j - (L_j - 1) / 2`` (e.g. ``q = [1, 0]`` for ``L = [5, 3]``
            maps to ``d = [3, 1]`` and ``ID = 3*3 + 1 = 10``).
        levels: Sequence of quantization levels ``L_j >= 2``.
    """
    lv = _validate_fsq_levels(levels)
    arr = np.asarray(codes, dtype=np.float64)
    if arr.shape[-1] != lv.size:
        raise ValueError(f"Expected last dim {lv.size}, got {arr.shape[-1]}")

    if centered:
        half = (lv.astype(np.float64) - 1.0) / 2.0
        digits = np.rint(arr + half).astype(np.int64)
    else:
        digits = np.asarray(codes, dtype=np.int64)

    if np.any(digits < 0) or np.any(digits >= lv):
        raise ValueError("FSQ digits out of valid range [0, L_j - 1]")

    strides = fsq_strides(lv)
    return np.sum(digits * strides, axis=-1, dtype=np.int64)


def fsq_ids_to_codes(
    ids: np.ndarray | int,
    levels: Sequence[int],
    *,
    centered: bool = False,
) -> np.ndarray:
    """Exact inverse of :func:`fsq_codes_to_ids` unpacking IDs to FSQ grid codes."""
    lv = _validate_fsq_levels(levels)
    vocab_size = int(np.prod(lv))
    id_arr = np.asarray(ids, dtype=np.int64)
    if np.any((id_arr < 0) | (id_arr >= vocab_size)):
        raise ValueError(f"FSQ IDs must lie in [0, {vocab_size})")

    strides = fsq_strides(lv)
    rem = id_arr.copy()
    digits = np.empty(id_arr.shape + (lv.size,), dtype=np.int64)
    for j in range(lv.size):
        digits[..., j] = rem // strides[j]
        rem = rem % strides[j]

    if centered:
        half = (lv.astype(np.float64) - 1.0) / 2.0
        return digits.astype(np.float64) - half
    return digits


def fsq_quantize(
    z: np.ndarray,
    levels: Sequence[int],
) -> dict[str, object]:
    """Finite Scalar Quantization with even-level shift preventing vocabulary loss.

    Follows Ch03 Eq. (3-15):
    - ``h_j = (L_j - 1) / 2``, ``u_j = h_j * tanh(z_j)``,
    - ``d_j = clip(round(u_j + h_j), 0, L_j - 1)``,
    - ``q_j = d_j - h_j`` (centered grid) and ``z_hat_j = q_j / h_j`` in ``[-1, 1]``,
    - ``ID = sum_j d_j * prod_{r > j} L_r``.
    """
    lv = _validate_fsq_levels(levels)
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != lv.size or not np.all(np.isfinite(arr)):
        raise ValueError(f"z must be finite with last dim == {lv.size}")

    half = (lv.astype(np.float64) - 1.0) / 2.0
    bounded = half * np.tanh(arr)
    digits = np.clip(np.rint(bounded + half), 0.0, lv - 1.0).astype(np.int64)
    centered = digits.astype(np.float64) - half
    z_hat = centered / half
    ids = fsq_codes_to_ids(digits, lv, centered=False)

    return {
        "digits": digits,
        "centered_codes": centered,
        "z_hat": z_hat,
        "ids": ids,
        "vocab_size": int(np.prod(lv)),
    }


def run_demo() -> dict[str, object]:
    """Run deterministic G24 demo: VQ-STE, EMA revival, RVQ & FSQ odd/even bijection."""
    rng = np.random.default_rng(24)

    # 1. VQ-STE forward/backward
    z_e = rng.standard_normal((16, 4))
    cb = rng.standard_normal((8, 4)) * 0.5
    grad_up = rng.standard_normal((16, 4))
    vq_res = vq_ste_forward_backward(z_e, cb, grad_z_q=grad_up, beta_cmt=0.25)

    # 2. EMA dead-code revival (deliberately kill half the codebook far away)
    cb_dead = cb.copy()
    cb_dead[4:] = 100.0  # unreachable dead codes
    ema_counts = np.array([5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ema_sums = cb_dead * ema_counts[:, None]
    ema_res = vq_ema_update_with_revival(
        z_e, cb_dead, ema_counts, ema_sums, decay=0.9, dead_threshold=0.5, seed=24
    )

    # 3. 2-stage RVQ textbook integer example z_e = [10, 6]
    rvq_res = rvq_encode_decode(
        np.array([[10.0, 6.0]], dtype=np.float64),
        [
            np.array([[0.0, 0.0], [8.0, 8.0]], dtype=np.float64),
            np.array([[0.0, 0.0], [2.0, -2.0]], dtype=np.float64),
        ],
    )

    # 4. FSQ textbook anchor L=[5, 3], q=[1, 0] -> ID = 10 & even-level shift check
    anchor_id = int(fsq_codes_to_ids(np.array([1.0, 0.0]), [5, 3], centered=True))
    anchor_unpacked = fsq_ids_to_codes(anchor_id, [5, 3], centered=True).tolist()

    # Check even-level L=[4, 4] full 16/16 vocabulary coverage via shifted rounding
    grid_1d = np.linspace(-4.0, 4.0, 41)
    gx, gy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    z_grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    fsq_even = fsq_quantize(z_grid, [4, 4])
    even_unique_ids = int(np.unique(fsq_even["ids"]).size)

    return {
        "kernel_id": "G24",
        "vq_ste_loss": round(float(vq_res["vq_loss"]), 6),
        "ema_revived_count": int(ema_res["revived_count"]),
        "rvq_stage_mse": [round(m, 6) for m in rvq_res["stage_mse"]],
        "fsq_anchor_id": anchor_id,
        "fsq_anchor_unpacked_q": anchor_unpacked,
        "fsq_even_4x4_unique_ids": even_unique_ids,
        "fsq_even_4x4_vocab_size": int(fsq_even["vocab_size"]),
    }


if __name__ == "__main__":
    print(run_demo())
