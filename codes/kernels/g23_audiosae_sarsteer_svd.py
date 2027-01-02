"""G23 (Ch16): AudioSAE sparse encoders (L1 / Top-K / BatchTopK / JumpReLU), LatentLens & SARSteer SVD.

Implements:
1. Overcomplete AudioSAE sparse encoders supporting four activation regimes:
   - ``mode="l1"``: soft-thresholding shrinkage ``ReLU(pre - lambda_l1)`` (demonstrates
     classic L1 amplitude shrinkage ``10 -> 9`` at ``lambda_l1 = 1``),
   - ``mode="topk"``: per-sample exact Top-K positive activation with zero shrinkage (``10 -> 10``),
   - ``mode="batch_topk"``: global batch-level Top-(B * k_avg) positive activation across
     the ``(B, M)`` matrix with zero shrinkage and dynamic per-sample ``L0`` sparsity,
   - ``mode="jumprelu"``: step-gated ``pre * 1[pre > threshold]`` with zero shrinkage.
2. Residual-preserving AudioSAE feature intervention & latent steering:
   - ``audiosae_intervene``: single-feature suppression ``x_tilde = x - gamma * z_{j*} * W_dec[j*]``,
   - ``audiosae_latent_steer``: general residual-preserving latent steering
     ``h + (z_steered - z) @ w_dec.T`` (under zero-shrinkage ``topk`` / ``batch_topk``,
     exact feature zeroing uses ``gamma = 1.0``; ``gamma > 1.0`` triggers over-subtraction
     and sign reversal).
3. LatentLens (arXiv:2602.00462) cross-layer contextual text hidden-state bank cosine
   nearest-neighbor retrieval contrasted with shallow static ``LogitLens``.
4. SARSteer (arXiv:2510.17633 Eq. 12) SVD orthogonal safety-subspace projection:
   ``v_perp = (I - Q_safe @ Q_safe.T) @ v_ref`` (unnormalized in Eq. 12 via
   ``normalize=False``; optional unit-normalization via ``normalize=True``),
   verifying the 3D Pythagorean anchor ``[0.8, 0.6, 0] -> [0, 1, 0]`` and high-D
   orthogonality ``||Q_safe.T @ v_perp||_inf < 1e-12``.
5. SARSteer online activation intervention ``h' = h + eta * v_perp`` guaranteeing
   exact zero drift inside the benign subspace ``Q_safe.T @ (h' - h) == 0``.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def audiosae_encode(
    x: np.ndarray,
    *,
    mode: str = "l1",
    w_enc: np.ndarray | None = None,
    b_enc: np.ndarray | None = None,
    b_dec: np.ndarray | None = None,
    lambda_l1: float = 1.0,
    top_k: int = 1,
    k_avg: float | None = None,
    jump_threshold: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Encode activations ``x`` via AudioSAE ``l1``, ``topk``, ``batch_topk``, or ``jumprelu``.

    If ``w_enc`` is ``None``, ``x`` is treated directly as pre-activations;
    otherwise ``pre = (x - b_dec) @ w_enc + b_enc``.

    In ``mode="batch_topk"``, the top ``round(B * k_avg)`` positive activations are
    selected globally across the entire ``(B, M)`` batch (defaulting ``k_avg`` to
    ``top_k``), allowing different samples to exhibit dynamic ``L0`` sparsity while
    preserving exact zero amplitude shrinkage on selected entries.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError("x must be a 1D (D,) or 2D (N, D) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain finite values")

    squeezed = arr.ndim == 1
    x_2d = arr[None, :] if squeezed else arr

    if w_enc is not None:
        w_e = np.asarray(w_enc, dtype=np.float64)
        if w_e.ndim != 2 or w_e.shape[0] != x_2d.shape[1]:
            raise ValueError(f"w_enc must have shape ({x_2d.shape[1]}, d_sae)")
        centered = x_2d if b_dec is None else x_2d - np.asarray(b_dec, dtype=np.float64)
        pre = centered @ w_e
        if b_enc is not None:
            pre = pre + np.asarray(b_enc, dtype=np.float64)
    else:
        pre = x_2d.copy()
        if b_enc is not None:
            pre = pre + np.asarray(b_enc, dtype=np.float64)

    if mode == "l1":
        if lambda_l1 < 0.0 or not math.isfinite(lambda_l1):
            raise ValueError("lambda_l1 must be finite and >= 0")
        z = np.maximum(0.0, pre - float(lambda_l1))
    elif mode == "topk":
        d_sae = pre.shape[1]
        if top_k < 1 or top_k > d_sae:
            raise ValueError(f"top_k={top_k} must satisfy 1 <= top_k <= {d_sae}")
        pos = np.maximum(0.0, pre)
        z = np.zeros_like(pos)
        order = np.argsort(-pos, axis=1, kind="stable")
        rows = np.arange(pos.shape[0])[:, None]
        cols = order[:, :top_k]
        z[rows, cols] = pos[rows, cols]
    elif mode == "batch_topk":
        batch_size, d_sae = pre.shape
        k_eff = float(top_k if k_avg is None else k_avg)
        if not math.isfinite(k_eff) or k_eff <= 0.0:
            raise ValueError(f"k_avg={k_eff} must be finite and > 0")
        k_total = int(round(batch_size * k_eff))
        max_total = batch_size * d_sae
        if k_total < 1 or k_total > max_total:
            raise ValueError(
                f"batch_topk total budget B*k_avg={k_total} must lie in [1, {max_total}]"
            )
        pos = np.maximum(0.0, pre)
        flat = pos.reshape(-1)
        z_flat = np.zeros_like(flat)
        order = np.argsort(-flat, kind="stable")[:k_total]
        z_flat[order] = flat[order]
        z = z_flat.reshape(batch_size, d_sae)
    elif mode == "jumprelu":
        theta = np.asarray(jump_threshold, dtype=np.float64)
        if np.any(theta < 0.0) or not np.all(np.isfinite(theta)):
            raise ValueError("jump_threshold must be finite and >= 0")
        z = np.where(pre > theta, pre, 0.0)
    else:
        raise ValueError(
            f"Unsupported mode={mode!r}; expected 'l1', 'topk', 'batch_topk', or 'jumprelu'"
        )

    return z[0] if squeezed else z


def audiosae_latent_steer(
    h: np.ndarray,
    z: np.ndarray,
    z_steered: np.ndarray,
    w_dec: np.ndarray,
) -> np.ndarray:
    """Residual-preserving AudioSAE latent steering ``h + (z_steered - z) @ w_dec.T``.

    Preserves the exact SAE reconstruction residual ``e = h - z @ w_dec.T`` while
    replacing only the modified latent contribution ``(z_steered - z) @ w_dec.T``.

    Note on suppression scaling ``z_steered[j] = (1 - gamma) * z[j]``:
    - Under zero-shrinkage encoders (``topk``, ``batch_topk``, ``jumprelu``), exact
      feature zeroing occurs at ``gamma = 1.0`` (``z_steered[j] = 0``).
    - Choosing ``gamma > 1.0`` (which is only used to offset L1 soft-thresholding
      shrinkage) triggers **over-subtraction and sign reversal**
      (``z_steered[j] = (1 - gamma) * z[j] < 0``), actively steering in the opposite
      direction instead of silencing the feature.

    ``w_dec`` uses the canonical ``(d_model, d_sae)`` column-atom layout matching
    ``(z_steered - z) @ w_dec.T``. For non-square ``(d_sae, d_model)`` row-atom
    matrices (as in ``audiosae_intervene``), the transpose is handled automatically.
    """
    h_arr = np.asarray(h, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    zs_arr = np.asarray(z_steered, dtype=np.float64)
    wd = np.asarray(w_dec, dtype=np.float64)

    if h_arr.ndim not in (1, 2):
        raise ValueError("h must be a 1D (d_model,) or 2D (N, d_model) array")
    if z_arr.shape != zs_arr.shape or z_arr.ndim != h_arr.ndim:
        raise ValueError("z and z_steered must have identical shape and match h.ndim")
    if h_arr.ndim == 2 and h_arr.shape[0] != z_arr.shape[0]:
        raise ValueError("batch size mismatch between h and z")
    if wd.ndim != 2:
        raise ValueError("w_dec must be a 2D array")
    if not (
        np.all(np.isfinite(h_arr))
        and np.all(np.isfinite(z_arr))
        and np.all(np.isfinite(zs_arr))
        and np.all(np.isfinite(wd))
    ):
        raise ValueError("h, z, z_steered, and w_dec must contain finite values")

    d_model = h_arr.shape[-1]
    d_sae = z_arr.shape[-1]
    delta_z = zs_arr - z_arr

    if wd.shape == (d_model, d_sae):
        delta_h = delta_z @ wd.T
    elif wd.shape == (d_sae, d_model):
        delta_h = delta_z @ wd
    else:
        raise ValueError(
            f"w_dec shape {wd.shape} incompatible with d_model={d_model}, d_sae={d_sae}"
        )
    return h_arr + delta_h


def latent_lens_retrieve(
    hidden_states: np.ndarray,
    contextual_text_bank: np.ndarray,
    vocab_labels: Sequence[str],
    top_k: int = 5,
    *,
    lm_head: np.ndarray | None = None,
    lm_vocab_labels: Sequence[str] | None = None,
    eps: float = 1e-12,
) -> dict[str, object]:
    """LatentLens (arXiv:2602.00462) cross-layer contextual text-bank cosine retrieval.

    Retrieves the ``top_k`` nearest contextual text representations by exact cosine
    similarity in the same intermediate representation space, avoiding the coordinate-
    frame mismatch of shallow ``LogitLens`` (which directly multiplies an intermediate
    layer state by the final-layer static unembedding matrix ``lm_head``).

    When ``lm_head`` (shape ``(V, D)``) is supplied, also computes the shallow
    ``LogitLens`` top-k predictions for direct side-by-side comparison.
    """
    h = np.asarray(hidden_states, dtype=np.float64)
    bank = np.asarray(contextual_text_bank, dtype=np.float64)
    if h.ndim not in (1, 2):
        raise ValueError("hidden_states must be 1D (D,) or 2D (N, D)")
    if bank.ndim != 2 or bank.shape[0] == 0:
        raise ValueError("contextual_text_bank must be a non-empty 2D (K, D) array")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(bank))):
        raise ValueError("hidden_states and contextual_text_bank must be finite")

    squeezed = h.ndim == 1
    h_2d = h[None, :] if squeezed else h
    if h_2d.shape[1] != bank.shape[1]:
        raise ValueError(
            f"dimension mismatch: hidden_states D={h_2d.shape[1]} vs bank D={bank.shape[1]}"
        )
    n_bank = bank.shape[0]
    labels = [str(lbl) for lbl in vocab_labels]
    if len(labels) != n_bank:
        raise ValueError(f"vocab_labels length {len(labels)} != bank size {n_bank}")
    k = int(top_k)
    if k < 1 or k > n_bank:
        raise ValueError(f"top_k={k} must satisfy 1 <= top_k <= {n_bank}")

    h_norms = np.maximum(np.linalg.norm(h_2d, axis=1, keepdims=True), float(eps))
    b_norms = np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), float(eps))
    cosine_matrix = (h_2d / h_norms) @ (bank / b_norms).T  # (N, K)

    order = np.argsort(-cosine_matrix, axis=1, kind="stable")[:, :k]
    rows = np.arange(h_2d.shape[0])[:, None]
    top_scores = cosine_matrix[rows, order]
    top_labels_2d = [[labels[int(idx)] for idx in row] for row in order]

    result: dict[str, object] = {
        "top_indices": order[0] if squeezed else order,
        "top_scores": top_scores[0] if squeezed else top_scores,
        "top_labels": top_labels_2d[0] if squeezed else top_labels_2d,
        "top1_labels": top_labels_2d[0][0] if squeezed else [r[0] for r in top_labels_2d],
        "cosine_matrix": cosine_matrix[0] if squeezed else cosine_matrix,
    }

    if lm_head is not None:
        w_u = np.asarray(lm_head, dtype=np.float64)
        if w_u.ndim != 2 or w_u.shape[1] != h_2d.shape[1] or not np.all(np.isfinite(w_u)):
            raise ValueError(f"lm_head must be finite 2D with shape (V, {h_2d.shape[1]})")
        v_size = w_u.shape[0]
        if lm_vocab_labels is not None:
            lm_labels = [str(lbl) for lbl in lm_vocab_labels]
            if len(lm_labels) != v_size:
                raise ValueError(f"lm_vocab_labels length {len(lm_labels)} != V={v_size}")
        elif len(labels) == v_size:
            lm_labels = labels
        else:
            lm_labels = [f"tok_{i}" for i in range(v_size)]

        k_lm = min(k, v_size)
        logits = h_2d @ w_u.T  # (N, V)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        lm_order = np.argsort(-logits, axis=1, kind="stable")[:, :k_lm]
        lm_scores = probs[rows, lm_order]
        lm_top_labels_2d = [[lm_labels[int(idx)] for idx in row] for row in lm_order]
        result["logit_lens"] = {
            "top_indices": lm_order[0] if squeezed else lm_order,
            "top_probs": lm_scores[0] if squeezed else lm_scores,
            "top_labels": lm_top_labels_2d[0] if squeezed else lm_top_labels_2d,
            "top1_labels": (
                lm_top_labels_2d[0][0] if squeezed else [r[0] for r in lm_top_labels_2d]
            ),
            "logits": logits[0] if squeezed else logits,
        }

    return result


def audiosae_intervene(
    x: np.ndarray,
    z: np.ndarray,
    w_dec: np.ndarray,
    feature_idx: int,
    *,
    gamma: float = 1.15,
) -> np.ndarray:
    """Residual-preserving AudioSAE suppression: ``x_tilde = x - gamma * z_j * d_j``."""
    x_arr = np.asarray(x, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    wd = np.asarray(w_dec, dtype=np.float64)
    if wd.ndim != 2:
        raise ValueError("w_dec must be 2D with shape (d_sae, d_model)")
    if not (0 <= feature_idx < wd.shape[0]):
        raise ValueError(f"feature_idx={feature_idx} out of [0, {wd.shape[0]})")
    atom = wd[feature_idx]
    if x_arr.ndim == 1:
        return x_arr - float(gamma) * float(z_arr[feature_idx]) * atom
    return x_arr - float(gamma) * z_arr[:, feature_idx : feature_idx + 1] * atom[None, :]


def sarsteer_orthogonal_projection(
    v_ref: np.ndarray,
    safe_activations: np.ndarray,
    *,
    rank: int | None = None,
    sv_tol: float = 1e-10,
    normalize: bool = True,
) -> dict[str, object]:
    """Compute SARSteer SVD orthogonal projection ``v_perp = (I - Q_safe Q_safe^T) v_ref``.

    Note on ``arXiv:2510.17633`` Eq. 12:
        The original SARSteer formulation defines Eq. 12 as the **unnormalized**
        orthogonal projection (``normalize=False``), which preserves the projected
        magnitude ``||v_perp_raw||_2 = ||v_ref||_2 * sin(theta)`` and guarantees
        idempotency ``P_perp(P_perp(v_ref)) == P_perp(v_ref)``. ``normalize=True``
        is kept as the default for backward compatibility with unit-direction demos
        and legacy unit tests; the exact Eq. 12 unnormalized vector is always
        returned under the ``v_perp_raw`` key.

    Args:
        v_ref: Refusal / steering vector of shape ``(d,)``.
        safe_activations: Benign activation matrix ``H_safe`` of shape ``(N_safe, d)``
            whose row space spans the protected benign subspace.
        rank: Optional explicit subspace rank ``r`` (defaults to numerical rank
            determined by ``singular_value > sv_tol * s_max``).
        sv_tol: Relative singular value cutoff when ``rank`` is ``None``.
        normalize: If ``True`` (default, legacy compatible), unit-normalize ``v_perp``;
            set ``normalize=False`` for exact SARSteer ``arXiv:2510.17633`` Eq. 12.

    Returns:
        Dictionary containing ``v_perp``, ``v_perp_raw``, ``q_safe`` ``(d, r)``,
        ``singular_values``, ``effective_rank``, ``orthogonality_inf_error``,
        and ``retained_norm_ratio``.
    """
    v = np.asarray(v_ref, dtype=np.float64)
    h_safe = np.asarray(safe_activations, dtype=np.float64)
    if v.ndim != 1 or v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError("v_ref must be a non-empty finite 1D vector")
    if h_safe.ndim != 2 or h_safe.shape[1] != v.size or not np.all(np.isfinite(h_safe)):
        raise ValueError(f"safe_activations must be finite 2D with shape (N, {v.size})")

    d = v.size
    _, s_vals, vt = np.linalg.svd(h_safe, full_matrices=False)
    if rank is not None:
        if rank < 0 or rank > vt.shape[0]:
            raise ValueError(f"rank={rank} out of [0, {vt.shape[0]}]")
        eff_rank = int(rank)
    else:
        if s_vals.size == 0 or s_vals[0] == 0.0:
            eff_rank = 0
        else:
            eff_rank = int(np.sum(s_vals > sv_tol * s_vals[0]))

    q_safe = vt[:eff_rank].T.copy()  # (d, eff_rank) with orthonormal columns
    if eff_rank > 0:
        # Two-pass modified Gram-Schmidt re-orthogonalization for < 1e-15 precision
        proj1 = q_safe @ (q_safe.T @ v)
        v_perp_raw = v - proj1
        v_perp_raw = v_perp_raw - q_safe @ (q_safe.T @ v_perp_raw)
    else:
        v_perp_raw = v.copy()

    raw_norm = float(np.linalg.norm(v_perp_raw))
    ref_norm = float(np.linalg.norm(v))
    if normalize:
        if raw_norm <= 1e-15:
            raise ValueError("v_ref lies completely inside span(Q_safe); orthogonal component is zero")
        v_perp = v_perp_raw / raw_norm
    else:
        v_perp = v_perp_raw.copy()

    ortho_err = float(np.max(np.abs(q_safe.T @ v_perp))) if eff_rank > 0 else 0.0
    return {
        "v_perp": v_perp,
        "v_perp_raw": v_perp_raw,
        "q_safe": q_safe,
        "singular_values": s_vals,
        "effective_rank": eff_rank,
        "orthogonality_inf_error": ortho_err,
        "retained_norm_ratio": 0.0 if ref_norm == 0.0 else raw_norm / ref_norm,
    }


def apply_sarsteer_intervention(
    activations: np.ndarray,
    v_perp: np.ndarray,
    *,
    eta: float = 1.0,
    q_safe: np.ndarray | None = None,
) -> dict[str, object]:
    """Apply SARSteer activation steering ``h' = h + eta * v_perp`` & measure safe drift.

    Because ``Q_safe.T @ v_perp == 0``, the benign-subspace coordinates
    ``Q_safe.T @ h'`` are identically preserved (zero drift).
    """
    h = np.asarray(activations, dtype=np.float64)
    vp = np.asarray(v_perp, dtype=np.float64)
    if h.ndim not in (1, 2) or h.shape[-1] != vp.size:
        raise ValueError("activations last dimension must match v_perp length")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(vp)) and math.isfinite(eta)):
        raise ValueError("activations, v_perp, and eta must be finite")

    h_steered = h + float(eta) * vp
    result: dict[str, object] = {
        "steered_activations": h_steered,
        "eta": float(eta),
    }
    if q_safe is not None:
        qs = np.asarray(q_safe, dtype=np.float64)
        if qs.ndim != 2 or qs.shape[0] != vp.size:
            raise ValueError("q_safe must have shape (d, r)")
        delta = h_steered - h
        proj_drift = delta @ qs
        result["benign_subspace_drift_inf"] = float(np.max(np.abs(proj_drift))) if proj_drift.size else 0.0
    return result


def run_demo() -> dict[str, object]:
    """Run deterministic G23 demo: L1 vs Top-K/JumpReLU shrinkage & 3D/high-D SARSteer."""
    # 1. AudioSAE L1 shrinkage (10 -> 9) vs Top-1 (10) & JumpReLU (10)
    pre_act = np.array([10.0, 0.5, -2.0], dtype=np.float64)
    z_l1 = audiosae_encode(pre_act, mode="l1", lambda_l1=1.0)
    z_top1 = audiosae_encode(pre_act, mode="topk", top_k=1)
    z_jump = audiosae_encode(pre_act, mode="jumprelu", jump_threshold=1.0)

    # 2. 3D Pythagorean SARSteer anchor: [0.8, 0.6, 0] -> [0, 1, 0]
    v_ref_3d = np.array([0.8, 0.6, 0.0], dtype=np.float64)
    h_safe_3d = np.array([[1.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
    proj_3d = sarsteer_orthogonal_projection(v_ref_3d, h_safe_3d, normalize=True)

    # 3. High-D verification (d = 64, benign subspace rank = 12)
    rng = np.random.default_rng(23)
    d_model, r_safe, n_safe = 64, 12, 32
    basis_raw = rng.standard_normal((r_safe, d_model))
    coeffs = rng.standard_normal((n_safe, r_safe))
    h_safe_hd = coeffs @ basis_raw
    v_ref_hd = rng.standard_normal(d_model)
    proj_hd = sarsteer_orthogonal_projection(v_ref_hd, h_safe_hd, normalize=True)
    steer_hd = apply_sarsteer_intervention(
        h_safe_hd,
        proj_hd["v_perp"],
        eta=1.5,
        q_safe=proj_hd["q_safe"],
    )

    return {
        "kernel_id": "G23",
        "sae_l1_top_value": float(z_l1[0]),
        "sae_top1_top_value": float(z_top1[0]),
        "sae_jumprelu_top_value": float(z_jump[0]),
        "sarsteer_3d_v_perp": np.round(proj_3d["v_perp"], 6).tolist(),
        "sarsteer_hd_rank": int(proj_hd["effective_rank"]),
        "sarsteer_hd_ortho_inf_error": float(proj_hd["orthogonality_inf_error"]),
        "sarsteer_hd_benign_drift_inf": float(steer_hd["benign_subspace_drift_inf"]),
    }


if __name__ == "__main__":
    print(run_demo())
