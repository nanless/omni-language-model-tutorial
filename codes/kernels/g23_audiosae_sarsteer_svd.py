"""G23 (Ch16): AudioSAE sparse encoders (L1 / Top-K / JumpReLU) & SARSteer SVD orthogonal projection.

Implements:
1. Overcomplete AudioSAE sparse encoders supporting three activation regimes:
   - ``mode="l1"``: soft-thresholding shrinkage ``ReLU(pre - lambda_l1)`` (demonstrates
     classic L1 amplitude shrinkage ``10 -> 9`` at ``lambda_l1 = 1``),
   - ``mode="topk"``: exact Top-K positive activation with zero shrinkage (``10 -> 10``),
   - ``mode="jumprelu"``: step-gated ``pre * 1[pre > threshold]`` with zero shrinkage.
2. Residual-preserving AudioSAE feature intervention
   ``x_tilde = x - gamma * z_{j*} * W_dec[:, j*]`` (Ch07 Eq. 7-13).
3. SARSteer SVD orthogonal safety-subspace projection:
   ``v_perp = (I - Q_safe @ Q_safe.T) @ v_ref`` (optionally unit-normalized),
   verifying the 3D Pythagorean anchor ``[0.8, 0.6, 0] -> [0, 1, 0]`` and high-D
   orthogonality ``||Q_safe.T @ v_perp||_inf < 1e-12``.
4. SARSteer online activation intervention ``h' = h + eta * v_perp`` guaranteeing
   exact zero drift inside the benign subspace ``Q_safe.T @ (h' - h) == 0``.
"""
from __future__ import annotations

import math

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
    jump_threshold: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Encode activations ``x`` via AudioSAE ``l1``, ``topk``, or ``jumprelu``.

    If ``w_enc`` is ``None``, ``x`` is treated directly as pre-activations;
    otherwise ``pre = (x - b_dec) @ w_enc + b_enc``.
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
    elif mode == "jumprelu":
        theta = np.asarray(jump_threshold, dtype=np.float64)
        if np.any(theta < 0.0) or not np.all(np.isfinite(theta)):
            raise ValueError("jump_threshold must be finite and >= 0")
        z = np.where(pre > theta, pre, 0.0)
    else:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'l1', 'topk', or 'jumprelu'")

    return z[0] if squeezed else z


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

    Args:
        v_ref: Refusal / steering vector of shape ``(d,)``.
        safe_activations: Benign activation matrix ``H_safe`` of shape ``(N_safe, d)``
            whose row space spans the protected benign subspace.
        rank: Optional explicit subspace rank ``r`` (defaults to numerical rank
            determined by ``singular_value > sv_tol * s_max``).
        sv_tol: Relative singular value cutoff when ``rank`` is ``None``.
        normalize: If ``True`` (default), unit-normalize ``v_perp``.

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
