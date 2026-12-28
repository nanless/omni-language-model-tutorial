"""G16: Speaker Verification — AAM-Softmax (ArcFace), AS-Norm & EER / minDCF Threshold Scan.

Pure-NumPy zero-GPU teaching kernel for speaker verification training, scoring, and evaluation:
1. AAM-Softmax (ArcFace): applies additive angular margin cos(theta + m) scaled by radius s
   with monotonic linear tail protection when theta + m > pi.
2. AS-Norm (Adaptive Symmetric Score Normalization): averages enrollment-cohort and test-cohort
   top-K z-scores:
       s_AS(e, t) = 0.5 * ((s - mu_e) / sigma_e + (s - mu_t) / sigma_t).
3. EER & minDCF exact threshold scanning:
   Worked 4-target [0.4, 0.6, 0.8, 0.9] vs 4-nontarget [0.1, 0.2, 0.3, 0.5] example
   under normalized NIST DCF (p_target=0.2, c_miss=1.0, c_fa=1.0 => DCF_norm = P_miss + 4*P_fa):
   - At EER = 25% (threshold in (0.4, 0.5]): P_miss = 0.25, P_fa = 0.25 => DCF = 1.25.
   - Raising threshold to (0.5, 0.6]: P_miss = 0.25, P_fa = 0.0 => minDCF = 0.25.
   Worked AS-Norm example: s = 0.80, top-K enroll [0.0, 0.4] (mu=0.2, sigma=0.2, z=3.0),
   top-K test [0.3, 0.5] (mu=0.4, sigma=0.1, z=4.0) => s_AS = 3.5.
"""

from __future__ import annotations

import json
import math
from typing import Sequence

import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def aam_softmax_loss(
    embeddings: np.ndarray,
    weights: np.ndarray,
    labels: Sequence[int],
    scale: float = 30.0,
    margin: float = 0.2,
    eps: float = 1e-7,
) -> dict[str, np.ndarray | float]:
    """Compute AAM-Softmax (ArcFace) loss alongside zero-margin cosine Softmax baseline.

    Uses monotonic linear tail protection when theta + margin > pi (i.e. cos(theta) < cos(pi - m)):
        phi(theta) = cos(theta + m)                       if cos(theta) >= cos(pi - m)
                   = cos(theta) - m * sin(pi - m)         otherwise.

    Args:
        embeddings: Array of shape (N, D), speaker embeddings.
        weights: Array of shape (C, D), speaker class prototypes.
        labels: Sequence of N integer class IDs in [0, C-1].
        scale: Hypersphere radius s > 0.
        margin: Additive angular penalty m >= 0 in radians.

    Returns:
        Dictionary with aam_loss, plain_loss, logits_aam, logits_plain, target_angles_rad.
    """
    emb = _l2_normalize(embeddings)
    w = _l2_normalize(weights)
    y = np.asarray(labels, dtype=np.int64)
    if emb.ndim != 2 or w.ndim != 2 or emb.shape[1] != w.shape[1]:
        raise ValueError("embeddings (N, D) and weights (C, D) must be 2D with matching D")
    N, C = emb.shape[0], w.shape[0]
    if y.shape != (N,) or np.any(y < 0) or np.any(y >= C):
        raise ValueError(f"labels must have shape ({N},) with entries in [0, {C - 1}]")
    if scale <= 0.0:
        raise ValueError("scale must be > 0")
    if margin < 0.0 or margin >= math.pi:
        raise ValueError("margin must be in [0, pi)")

    cos_theta = np.clip(emb @ w.T, -1.0 + eps, 1.0 - eps)
    row_idx = np.arange(N)
    target_cos = cos_theta[row_idx, y]
    target_theta = np.arccos(target_cos)

    cos_m = math.cos(margin)
    sin_m = math.sin(margin)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - target_cos * target_cos))
    cos_theta_plus_m = target_cos * cos_m - sin_theta * sin_m

    # Monotonic tail guard for theta + m > pi
    threshold = math.cos(math.pi - margin)
    mm = math.sin(math.pi - margin) * margin
    phi = np.where(target_cos > threshold, cos_theta_plus_m, target_cos - mm)

    logits_plain = scale * cos_theta
    logits_aam = logits_plain.copy()
    logits_aam[row_idx, y] = scale * phi

    def _cross_entropy(logits: np.ndarray) -> float:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return float(-np.mean(log_probs[row_idx, y]))

    return {
        "aam_loss": _cross_entropy(logits_aam),
        "plain_loss": _cross_entropy(logits_plain),
        "logits_aam": logits_aam,
        "logits_plain": logits_plain,
        "target_angles_rad": target_theta,
    }


def as_norm_score(
    raw_score: float,
    enroll_cohort_scores: Sequence[float],
    test_cohort_scores: Sequence[float],
    top_k: int | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute Adaptive Symmetric Score Normalization (AS-Norm) using top-K cohort statistics.

    Args:
        raw_score: Raw similarity score s(e, t).
        enroll_cohort_scores: Scores between enrollment embedding and imposter cohort.
        test_cohort_scores: Scores between test embedding and imposter cohort.
        top_k: Number of highest cohort scores retained on each side (defaults to all).

    Returns:
        Dictionary with as_norm_score, z_enroll, z_test, mu_e, sigma_e, mu_t, sigma_t.
    """
    ec = np.asarray(enroll_cohort_scores, dtype=np.float64)
    tc = np.asarray(test_cohort_scores, dtype=np.float64)
    if ec.ndim != 1 or tc.ndim != 1 or ec.size == 0 or tc.size == 0:
        raise ValueError("cohort score arrays must be non-empty 1D arrays")

    k_e = ec.size if top_k is None else min(int(top_k), ec.size)
    k_t = tc.size if top_k is None else min(int(top_k), tc.size)
    if k_e < 1 or k_t < 1:
        raise ValueError("top_k must be >= 1")

    top_e = np.sort(ec)[-k_e:]
    top_t = np.sort(tc)[-k_t:]

    mu_e = float(np.mean(top_e))
    sigma_e = float(np.std(top_e, ddof=0))
    mu_t = float(np.mean(top_t))
    sigma_t = float(np.std(top_t, ddof=0))

    z_e = float((raw_score - mu_e) / max(sigma_e, eps))
    z_t = float((raw_score - mu_t) / max(sigma_t, eps))
    score_as = 0.5 * (z_e + z_t)

    return {
        "raw_score": float(raw_score),
        "mu_e": mu_e,
        "sigma_e": sigma_e,
        "mu_t": mu_t,
        "sigma_t": sigma_t,
        "z_enroll": z_e,
        "z_test": z_t,
        "as_norm_score": score_as,
    }


def compute_eer_and_mindcf(
    target_scores: Sequence[float],
    nontarget_scores: Sequence[float],
    p_target: float = 0.2,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
    normalized: bool = True,
) -> dict[str, object]:
    """Scan all decision thresholds to compute exact EER, DCF at EER, and minDCF.

    Decision rule at threshold tau: accept iff score >= tau.
        P_miss(tau) = fraction of target_scores < tau
        P_fa(tau)   = fraction of nontarget_scores >= tau
        DCF_raw(tau) = c_miss * p_target * P_miss(tau) + c_fa * (1 - p_target) * P_fa(tau)
        DCF_norm(tau) = DCF_raw(tau) / min(c_miss * p_target, c_fa * (1 - p_target))
    """
    pos = np.sort(np.asarray(target_scores, dtype=np.float64))
    neg = np.sort(np.asarray(nontarget_scores, dtype=np.float64))
    if pos.ndim != 1 or neg.ndim != 1 or pos.size == 0 or neg.size == 0:
        raise ValueError("target_scores and nontarget_scores must be non-empty 1D arrays")
    if not (0.0 < p_target < 1.0):
        raise ValueError("p_target must be in (0, 1)")

    all_unique = np.unique(np.concatenate([pos, neg]))
    # Build exact midpoint thresholds covering every distinct operating point,
    # including below min and above max.
    mids = 0.5 * (all_unique[:-1] + all_unique[1:]) if all_unique.size > 1 else np.array([])
    thresholds = np.concatenate(
        [
            np.array([all_unique[0] - 1.0]),
            mids,
            np.array([all_unique[-1] + 1.0]),
        ]
    )

    c_default = min(c_miss * p_target, c_fa * (1.0 - p_target))
    denom = c_default if normalized else 1.0

    p_miss_list: list[float] = []
    p_fa_list: list[float] = []
    dcf_list: list[float] = []

    for tau in thresholds:
        pm = float(np.mean(pos < tau))
        pf = float(np.mean(neg >= tau))
        raw_dcf = c_miss * p_target * pm + c_fa * (1.0 - p_target) * pf
        p_miss_list.append(pm)
        p_fa_list.append(pf)
        dcf_list.append(float(raw_dcf / denom))

    p_miss_arr = np.asarray(p_miss_list, dtype=np.float64)
    p_fa_arr = np.asarray(p_fa_list, dtype=np.float64)
    dcf_arr = np.asarray(dcf_list, dtype=np.float64)

    # EER: exact crossing where P_miss == P_fa, or linear interpolation across sign change of (P_miss - P_fa).
    diff = p_miss_arr - p_fa_arr
    exact_zero = np.where(np.isclose(diff, 0.0, atol=1e-12))[0]
    if exact_zero.size > 0:
        idx_eer = int(exact_zero[0])
        eer = float(0.5 * (p_miss_arr[idx_eer] + p_fa_arr[idx_eer]))
        eer_threshold = float(thresholds[idx_eer])
        dcf_at_eer = float(dcf_arr[idx_eer])
    else:
        # diff moves monotonically from -1 (low tau) to +1 (high tau)
        cross = int(np.where(diff >= 0.0)[0][0])
        i0 = max(0, cross - 1)
        i1 = cross
        d0, d1 = float(diff[i0]), float(diff[i1])
        w = (-d0) / (d1 - d0) if d1 != d0 else 0.5
        eer = float(p_miss_arr[i0] + w * (p_miss_arr[i1] - p_miss_arr[i0]))
        eer_threshold = float(thresholds[i0] + w * (thresholds[i1] - thresholds[i0]))
        dcf_at_eer = float((c_miss * p_target * eer + c_fa * (1.0 - p_target) * eer) / denom)

    best_idx = int(np.argmin(dcf_arr))
    return {
        "eer": eer,
        "eer_threshold": eer_threshold,
        "dcf_at_eer": dcf_at_eer,
        "min_dcf": float(dcf_arr[best_idx]),
        "min_dcf_threshold": float(thresholds[best_idx]),
        "min_dcf_p_miss": float(p_miss_arr[best_idx]),
        "min_dcf_p_fa": float(p_fa_arr[best_idx]),
        "p_target": float(p_target),
        "c_miss": float(c_miss),
        "c_fa": float(c_fa),
        "normalized": bool(normalized),
        "thresholds": [float(x) for x in thresholds],
        "p_miss_curve": p_miss_list,
        "p_fa_curve": p_fa_list,
        "dcf_curve": dcf_list,
    }


def run_demo() -> dict:
    """Run worked examples for EER/minDCF (25% / 1.25 -> 0.25), AS-Norm (=3.5), and AAM-Softmax."""
    # 1. Worked 4-target vs 4-nontarget EER & minDCF example.
    target_scores = [0.4, 0.6, 0.8, 0.9]
    nontarget_scores = [0.1, 0.2, 0.3, 0.5]
    eval_res = compute_eer_and_mindcf(
        target_scores=target_scores,
        nontarget_scores=nontarget_scores,
        p_target=0.2,
        c_miss=1.0,
        c_fa=1.0,
        normalized=True,
    )

    # 2. Worked AS-Norm example yielding exactly 3.5.
    # Top-2 enroll cohort [0.0, 0.4] => mu_e=0.2, sigma_e=0.2 => z_e=(0.8-0.2)/0.2 = 3.0.
    # Top-2 test cohort   [0.3, 0.5] => mu_t=0.4, sigma_t=0.1 => z_t=(0.8-0.4)/0.1 = 4.0.
    # AS-Norm = 0.5 * (3.0 + 4.0) = 3.5.
    asnorm_res = as_norm_score(
        raw_score=0.80,
        enroll_cohort_scores=[-0.20, -0.10, 0.00, 0.40],
        test_cohort_scores=[-0.10, 0.10, 0.30, 0.50],
        top_k=2,
    )

    # 3. AAM-Softmax (ArcFace) angular margin penalty demonstration.
    # 2 speakers on the 2D unit circle separated by 90 deg; sample 0 is 30 deg from class 0.
    angles_emb = np.array([math.radians(30.0), math.radians(75.0)], dtype=np.float64)
    embeddings = np.stack([np.cos(angles_emb), np.sin(angles_emb)], axis=-1)
    weights = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    aam_res = aam_softmax_loss(embeddings, weights, labels=[0, 1], scale=16.0, margin=0.2)

    return {
        "kernel_id": "G16",
        "title": "Speaker Verification: AAM-Softmax, AS-Norm & EER/minDCF",
        "eer_mindcf_example": {
            "target_scores": target_scores,
            "nontarget_scores": nontarget_scores,
            "eer": float(eval_res["eer"]),
            "eer_percent": float(eval_res["eer"]) * 100.0,
            "eer_threshold": float(eval_res["eer_threshold"]),
            "dcf_at_eer": float(eval_res["dcf_at_eer"]),
            "min_dcf": float(eval_res["min_dcf"]),
            "min_dcf_threshold": float(eval_res["min_dcf_threshold"]),
            "min_dcf_p_miss": float(eval_res["min_dcf_p_miss"]),
            "min_dcf_p_fa": float(eval_res["min_dcf_p_fa"]),
        },
        "as_norm_example": asnorm_res,
        "aam_softmax_example": {
            "scale": 16.0,
            "margin_rad": 0.2,
            "plain_loss": float(aam_res["plain_loss"]),
            "aam_loss": float(aam_res["aam_loss"]),
            "loss_increase_from_margin": float(aam_res["aam_loss"]) - float(aam_res["plain_loss"]),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
