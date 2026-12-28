"""G32 (Ch22): Speculative Decoding / Multi-Token Prediction (MTP)
Lossless Rejection Sampling & Residual Resampling ``p_res ∝ max(0, p - q)``.

Demonstrates the exact distribution preservation theorem of speculative decoding
(Leviathan et al. 2023; Chen et al. 2023):
- Worked 3-token vocabulary hand-calculation:
  ``p = [0.5, 0.3, 0.2]``, ``q = [0.2, 0.6, 0.2]`` ->
  acceptance rate ``acc = sum(min(p, q)) = 0.7``,
  residual ``p_res = norm(max(0, p - q)) = [1.0, 0.0, 0.0]``.
- Analytical proof check: exact marginal output distribution
  ``P_out(x) = q(x)*min(1, p(x)/q(x)) + (1 - acc)*p_res(x)`` equals target ``p(x)``
  to machine precision (``< 1e-12``), even when ``q(x) = 0`` or ``p == q``.
- Multi-token block verification (MTP / draft length ``gamma``) and closed-form
  expected accepted tokens per step ``(1 - beta^(gamma+1)) / (1 - beta)``.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import math
import numpy as np


def _validate_prob_dist(arr: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(arr, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D probability vector")
    if not np.all(np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError(f"{name} must be finite and non-negative")
    p = np.maximum(p, 0.0)
    total = float(np.sum(p))
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{name} must sum to 1.0 (got {total:.9f})")
    return p / total


def residual_distribution(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute normalized residual ``p_res ∝ max(0, p - q)`` and total rejection mass ``1 - acc``."""
    p_arr = _validate_prob_dist(p, "p")
    q_arr = _validate_prob_dist(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have identical shapes")

    diff_pos = np.maximum(0.0, p_arr - q_arr)
    reject_mass = float(np.sum(diff_pos))
    if reject_mass > 1e-15:
        p_res = diff_pos / reject_mass
    else:
        # p == q everywhere: rejection has zero probability; return p safely without NaN.
        p_res = p_arr.copy()
        reject_mass = 0.0
    return p_res, reject_mass


def speculative_exact_marginal(p: np.ndarray, q: np.ndarray) -> dict[str, object]:
    """Analytically compute acceptance rate, residual distribution, and exact output marginal.

    Verifies ``P_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - acc) * p_res(x) == p(x)``
    with zero division-by-zero warnings when ``q(x) == 0``.
    """
    p_arr = _validate_prob_dist(p, "p")
    q_arr = _validate_prob_dist(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have identical shapes")

    # Guard q > 0 before dividing so q(x) == 0 never triggers RuntimeWarning.
    q_pos = q_arr > 0.0
    safe_q = np.where(q_pos, q_arr, 1.0)
    accept_prob_given_x = np.where(q_pos, np.minimum(1.0, p_arr / safe_q), 0.0)

    accept_contrib = q_arr * accept_prob_given_x  # exact min(p, q)
    accept_rate = float(np.sum(accept_contrib))
    p_res, reject_mass = residual_distribution(p_arr, q_arr)

    marginal = accept_contrib + reject_mass * p_res
    max_abs_err = float(np.max(np.abs(marginal - p_arr)))

    return {
        "accept_rate": accept_rate,
        "reject_rate": float(reject_mass),
        "accept_prob_given_x": accept_prob_given_x,
        "p_res": p_res,
        "exact_marginal": marginal,
        "max_abs_err_vs_p": max_abs_err,
    }


def speculative_step_sample(
    p: np.ndarray,
    q: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, bool]:
    """Draw one exact sample from target ``p`` via draft ``q`` + lossless rejection/residual."""
    p_arr = _validate_prob_dist(p, "p")
    q_arr = _validate_prob_dist(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have identical shapes")

    x_draft = int(rng.choice(q_arr.size, p=q_arr))
    q_x = float(q_arr[x_draft])
    p_x = float(p_arr[x_draft])
    alpha = 1.0 if p_x >= q_x else (p_x / q_x)

    if float(rng.random()) < alpha:
        return x_draft, True

    p_res, _ = residual_distribution(p_arr, q_arr)
    x_res = int(rng.choice(p_res.size, p=p_res))
    return x_res, False


def speculative_block_verify(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    draft_tokens: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Verify ``gamma`` draft tokens in parallel against target probabilities ``(gamma+1, V)``.

    Returns the accepted prefix plus either the resampled token at the first rejection
    position or the bonus token from ``target_probs[gamma]`` if all ``gamma`` tokens pass.
    """
    p_mat = np.asarray(target_probs, dtype=np.float64)
    q_mat = np.asarray(draft_probs, dtype=np.float64)
    toks = np.asarray(draft_tokens, dtype=np.int64)
    if p_mat.ndim != 2 or q_mat.ndim != 2 or toks.ndim != 1:
        raise ValueError("expected target_probs (gamma+1, V), draft_probs (gamma, V), draft_tokens (gamma,)")
    gamma = toks.size
    if q_mat.shape[0] != gamma or p_mat.shape[0] != gamma + 1 or p_mat.shape[1] != q_mat.shape[1]:
        raise ValueError("incompatible shapes for block verification")

    emitted: list[int] = []
    n_accepted = 0
    for i in range(gamma):
        p_i = _validate_prob_dist(p_mat[i], f"target_probs[{i}]")
        q_i = _validate_prob_dist(q_mat[i], f"draft_probs[{i}]")
        x_i = int(toks[i])
        q_x = float(q_i[x_i])
        p_x = float(p_i[x_i])
        alpha = 1.0 if p_x >= q_x else (p_x / max(q_x, 1e-15))
        if float(rng.random()) < alpha:
            emitted.append(x_i)
            n_accepted += 1
        else:
            p_res, _ = residual_distribution(p_i, q_i)
            emitted.append(int(rng.choice(p_res.size, p=p_res)))
            return {
                "emitted_tokens": emitted,
                "n_draft_accepted": int(n_accepted),
                "total_emitted": len(emitted),
                "all_accepted_bonus": False,
            }

    # All gamma draft tokens accepted -> sample bonus token from target_probs[gamma].
    p_bonus = _validate_prob_dist(p_mat[gamma], "target_probs[gamma]")
    emitted.append(int(rng.choice(p_bonus.size, p=p_bonus)))
    return {
        "emitted_tokens": emitted,
        "n_draft_accepted": int(n_accepted),
        "total_emitted": len(emitted),
        "all_accepted_bonus": True,
    }


def expected_tokens_per_step(accept_rate: float, gamma: int) -> float:
    """Closed-form expected emitted tokens per speculative verify step: ``(1 - beta^(gamma+1)) / (1 - beta)``."""
    if not (0.0 <= accept_rate <= 1.0) or gamma < 1:
        raise ValueError("accept_rate must lie in [0, 1] and gamma >= 1")
    if math.isclose(accept_rate, 1.0, abs_tol=1e-12):
        return float(gamma + 1)
    return float((1.0 - accept_rate ** (gamma + 1)) / (1.0 - accept_rate))


def run_demo() -> dict[str, object]:
    """Run G32 3-vocab worked example, analytical exactness check & MTP block demo."""
    # 1. Worked 3-vocab example: p=[0.5, 0.3, 0.2], q=[0.2, 0.6, 0.2] -> acc=0.7, p_res=[1, 0, 0]
    p_toy = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    q_toy = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    exact = speculative_exact_marginal(p_toy, q_toy)

    # 2. Vectorized Monte Carlo sanity check (4000 draws) on the same 3-vocab distribution
    rng = np.random.default_rng(32)
    n_draws = 4000
    draft_idx = rng.choice(3, size=n_draws, p=q_toy)
    u = rng.random(n_draws)
    accept_mask = u < exact["accept_prob_given_x"][draft_idx]
    res_idx = rng.choice(3, size=n_draws, p=exact["p_res"])
    samples = np.where(accept_mask, draft_idx, res_idx)
    emp_probs = np.bincount(samples, minlength=3).astype(np.float64) / float(n_draws)

    # 3. Multi-token MTP (gamma=4) theoretical speedup at accept_rate=0.7
    exp_toks_g4 = expected_tokens_per_step(float(exact["accept_rate"]), gamma=4)

    return {
        "kernel_id": "G32",
        "vocab3_worked_example": {
            "p": p_toy.tolist(),
            "q": q_toy.tolist(),
            "accept_rate": float(exact["accept_rate"]),
            "p_res": exact["p_res"].tolist(),
            "exact_marginal": exact["exact_marginal"].tolist(),
            "max_abs_err_vs_p": float(exact["max_abs_err_vs_p"]),
        },
        "monte_carlo_check": {
            "n_draws": n_draws,
            "empirical_probs": emp_probs.tolist(),
            "empirical_accept_rate": float(np.mean(accept_mask)),
            "max_abs_err_vs_p": float(np.max(np.abs(emp_probs - p_toy))),
        },
        "mtp_gamma4_expected_tokens": exp_toks_g4,
    }


__all__ = [
    "expected_tokens_per_step",
    "residual_distribution",
    "run_demo",
    "speculative_block_verify",
    "speculative_exact_marginal",
    "speculative_step_sample",
]
