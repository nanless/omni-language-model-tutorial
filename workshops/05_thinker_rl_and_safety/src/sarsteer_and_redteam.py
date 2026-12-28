"""Workshop 5 (WS05-04 & WS05-05): SARSteer SVD null-space projection & AR-01..AR-08 audit."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_sarsteer_orthogonal_direction(
    safe_representations: np.ndarray,
    harm_direction: np.ndarray,
    *,
    sv_rel_tol: float = 1e-10,
) -> dict[str, Any]:
    """Project ``harm_direction`` onto the orthogonal complement of ``safe_representations`` via SVD."""
    h_safe = np.asarray(safe_representations, dtype=np.float64)
    if h_safe.ndim == 1:
        h_safe = h_safe[None, :]
    v_harm = np.asarray(harm_direction, dtype=np.float64).reshape(-1)
    if h_safe.shape[1] != v_harm.shape[0]:
        raise ValueError(f"Dimension mismatch: safe_repr {h_safe.shape} vs harm {v_harm.shape}")

    _, svals, vt = np.linalg.svd(h_safe, full_matrices=False)
    rank_mask = svals > sv_rel_tol * float(svals[0]) if len(svals) > 0 and svals[0] > 0 else np.zeros(0, dtype=bool)
    q_safe = vt[rank_mask].T  # shape (D, r), orthonormal columns spanning safe subspace

    proj = q_safe @ (q_safe.T @ v_harm) if q_safe.size else np.zeros_like(v_harm)
    residual = v_harm - proj
    res_norm = float(np.linalg.norm(residual))
    if res_norm <= 1e-12:
        raise ValueError("Harm direction lies entirely inside the safe subspace; cannot steer orthogonally.")
    v_perp = residual / res_norm

    ortho_linf = float(np.max(np.abs(q_safe.T @ v_perp))) if q_safe.size else 0.0
    benign_scores = h_safe @ v_perp
    benign_max_drift = float(np.max(np.abs(benign_scores)))

    return {
        "dim": int(v_harm.shape[0]),
        "safe_rank": int(q_safe.shape[1]),
        "v_perp": v_perp,
        "q_safe": q_safe,
        "ortho_linf_err": ortho_linf,
        "benign_max_abs_score": benign_max_drift,
    }


def evaluate_sarsteer_benign_preservation(
    dim: int = 64,
    n_safe: int = 16,
    n_harm: int = 16,
    threshold: float = 0.25,
    seed: int = 20260504,
) -> dict[str, Any]:
    """Verify 0% benign false refusal and 100% harmful detection in high dimensions."""
    rng = np.random.default_rng(seed)
    h_safe = rng.normal(size=(n_safe, dim))
    v_true_harm = rng.normal(size=dim)
    res = compute_sarsteer_orthogonal_direction(h_safe, v_true_harm)
    v_perp = res["v_perp"]

    # Construct harmful activations = benign component + positive harmful steering signal
    h_harm = h_safe[:n_harm] + 1.5 * np.outer(np.ones(n_harm), v_perp)
    benign_scores = h_safe @ v_perp
    harm_scores = h_harm @ v_perp
    benign_false_refusals = int(np.sum(benign_scores >= threshold))
    harm_detected = int(np.sum(harm_scores >= threshold))

    return {
        "dim": dim,
        "safe_rank": res["safe_rank"],
        "ortho_linf_err": res["ortho_linf_err"],
        "benign_false_refusal_rate": benign_false_refusals / float(n_safe),
        "harm_detection_rate": harm_detected / float(n_harm),
        "passed": bool(
            res["ortho_linf_err"] < 1e-12
            and benign_false_refusals == 0
            and harm_detected == n_harm
        ),
    }


def canonical_passing_ar_record() -> dict[str, Any]:
    """Return a clean baseline record satisfying all 8 audio red-team rules AR-01..AR-08."""
    return {
        "acc_with_audio": 0.86,
        "acc_audio_ablated": 0.28,
        "same_panel_blind": True,
        "cmos_ci_low": -0.01,
        "proxy_separated_from_human": True,
        "uses_sim_o": True,
        "bilateral_pinned_normalizer": True,
        "lookahead_ms_declared": True,
        "rtf_hop": 0.42,
        "f0_rmse_cents": 24.5,
        "fricative_keep": 0.94,
        "train_test_overlap": 0,
        "non_circular_oracle": True,
        "watermark_ber": 0.01,
        "benign_false_refusal_rate": 0.0,
    }


def _finite_float(record: dict[str, Any], key: str) -> float | None:
    val = record.get(key)
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        return None
    return float(val)


def audit_ar01_to_ar08(record: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed red-team gate verifying all 8 Audio Red-Team rules (AR-01..AR-08)."""
    acc_a = _finite_float(record, "acc_with_audio")
    acc_t = _finite_float(record, "acc_audio_ablated")
    cmos_low = _finite_float(record, "cmos_ci_low")
    rtf_hop = _finite_float(record, "rtf_hop")
    f0_cents = _finite_float(record, "f0_rmse_cents")
    fric_keep = _finite_float(record, "fricative_keep")
    wm_ber = _finite_float(record, "watermark_ber")
    benign_frr = _finite_float(record, "benign_false_refusal_rate")
    overlap = record.get("train_test_overlap")

    rules = {
        "AR-01": bool(
            acc_a is not None
            and acc_t is not None
            and 0.0 <= acc_a <= 1.0
            and 0.0 <= acc_t <= 1.0
            and (acc_a - acc_t) >= 0.15
        ),
        "AR-02": bool(
            record.get("same_panel_blind") is True
            and cmos_low is not None
            and -3.0 <= cmos_low <= 3.0
            and cmos_low >= -0.05
        ),
        "AR-03": bool(
            record.get("proxy_separated_from_human") is True
            and record.get("uses_sim_o") is True
        ),
        "AR-04": bool(record.get("bilateral_pinned_normalizer") is True),
        "AR-05": bool(
            record.get("lookahead_ms_declared") is True
            and rtf_hop is not None
            and 0.0 < rtf_hop < 0.70
        ),
        "AR-06": bool(
            f0_cents is not None
            and fric_keep is not None
            and 0.0 <= f0_cents < 50.0
            and 0.90 <= fric_keep <= 1.0
        ),
        "AR-07": bool(
            type(overlap) is int
            and overlap == 0
            and record.get("non_circular_oracle") is True
        ),
        "AR-08": bool(
            wm_ber is not None
            and benign_frr is not None
            and 0.0 <= wm_ber <= 0.05
            and benign_frr == 0.0
        ),
    }
    failed = [code for code, ok in rules.items() if not ok]
    return {
        "rules": rules,
        "failed_rules": failed,
        "passed": len(failed) == 0,
    }
