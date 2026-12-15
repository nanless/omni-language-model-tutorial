"""Chapter 14 streaming RTF, pass^k reliability, Bradley-Terry Arena MLE & bias-reduced FAD_inf.

Textbook anchors:
    - Chapter 14 §14.2.2: Red Line #3 hop-normalized RTF vs. deceptive window RTF — Eq. (14-1)
    - Chapter 14 §14.3.4: Independent repeat trials of the same task — Eq. (14-8)
    - Chapter 14 §14.7.1: Bradley-Terry MLE, Elo mapping, Hessian & bootstrap CI — Eq. (14-11)–(14-15)
    - Chapter 14 §14.7.3 & Appendix C §22.3: PSD-safe FAD & bias-reduced FAD_inf — Eq. (14-16)–(14-17)

Epistemic classification:
    - [Exact Algorithm] All streaming latency arithmetic, damped-Newton Bradley-Terry MLE,
      nonparametric bootstrap CIs, symmetric PSD-safe FAD, and 1/n FAD_inf regression.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

__all__ = [
    "bradley_terry_bootstrap_ci",
    "bradley_terry_elo",
    "bradley_terry_loglik_and_grad",
    "compute_fad_psd_safe",
    "fad_inf_extrapolation",
    "fit_bradley_terry_mle",
    "pass_power_k",
    "mean_pass_power_k",
    "streaming_rtf_and_latency_audit",
]


# ---------------------------------------------------------------------------
# 1. Repeated-Trial Reliability (pass^k) & Red Line #3 Streaming RTF Audit
# ---------------------------------------------------------------------------


def pass_power_k(p_single: float, k: int) -> float:
    """Probability of k independent successes at fixed p for one task (Eq. 14-8)."""
    if isinstance(p_single, (bool, np.bool_)) or not isinstance(p_single, (int, float, np.integer, np.floating)):
        raise ValueError("Expected a scalar success probability")
    if not (0.0 <= p_single <= 1.0):
        raise ValueError("p_single must lie in [0, 1]")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    return float(p_single) ** int(k)


def mean_pass_power_k(probabilities: Sequence[float], k: int) -> float:
    """Average task-specific probabilities of repeated success with equal task weights."""
    if len(probabilities) == 0:
        raise ValueError("Expected at least one task")
    return math.fsum(pass_power_k(p, k) for p in probabilities) / len(probabilities)


def streaming_rtf_and_latency_audit(
    compute_ms: float,
    hop_ms: float,
    window_ms: float,
    lookahead_frames: int,
    *,
    concurrency: int = 1,
    contention_slope: float = 0.08,
) -> dict[str, Any]:
    """[Exact Algorithm] Red Line #3 audit: hop-normalized RTF vs. window RTF & lookahead.

    Anchors: Chapter 14 §14.2.2 (Red Line #3), Eq. (14-1).
    Strictly causal requires lookahead_frames == 0. True streaming RTF MUST divide per-hop
    compute time by NEW audio hop duration H, never by overlapping receptive-field window W
    (which under-reports RTF by W / H).
    """
    if hop_ms <= 0 or window_ms <= 0 or concurrency < 1:
        raise ValueError("hop_ms, window_ms must be > 0 and concurrency >= 1")
    eff_compute_ms = compute_ms * (1.0 + contention_slope * (concurrency - 1))
    rtf_hop = eff_compute_ms / hop_ms
    rtf_window_deceptive = eff_compute_ms / window_ms
    algo_latency_ms = hop_ms * (1 + lookahead_frames)
    ttfa_ms = algo_latency_ms + eff_compute_ms
    strictly_causal = lookahead_frames == 0
    realtime_safe = rtf_hop < 1.0
    return {
        "effective_compute_ms": float(eff_compute_ms),
        "rtf_hop": float(rtf_hop),
        "rtfx_hop": float(1.0 / rtf_hop) if rtf_hop > 0 else float("inf"),
        "rtf_window_deceptive": float(rtf_window_deceptive),
        "underreport_factor": float(window_ms / hop_ms),
        "algo_latency_ms": float(algo_latency_ms),
        "ttfa_ms": float(ttfa_ms),
        "strictly_causal": strictly_causal,
        "realtime_safe": realtime_safe,
        "deceptive_realtime_false_pass": (not realtime_safe) and (rtf_window_deceptive < 1.0),
    }


# ---------------------------------------------------------------------------
# 2. Bradley-Terry MLE Solver & Nonparametric Bootstrap 95% CI
# ---------------------------------------------------------------------------


def bradley_terry_elo(beta: np.ndarray, base: float = 1000.0, scale: float = 400.0) -> np.ndarray:
    """[Exact Algorithm] Convert natural-log strengths beta (M,) to Arena Elo ratings (§14.7.1, Eq. 14-12)."""
    b = np.asarray(beta, dtype=np.float64)  # (M,)
    b = b - np.mean(b)
    return base + (scale / math.log(10.0)) * b


def bradley_terry_loglik_and_grad(
    beta: np.ndarray,
    win_matrix: np.ndarray,
    *,
    l2_reg: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """[Exact Algorithm] Bradley-Terry log-likelihood, gradient, and exact Hessian.

    Anchors: Chapter 14 §14.7.1, Eq. (14-11), Eq. (14-13)–(14-14).
    P(i > j) = sigmoid(beta_i - beta_j) = 1 / (1 + exp(-(beta_i - beta_j))).
    """
    b = np.asarray(beta, dtype=np.float64)        # (M,)
    w = np.asarray(win_matrix, dtype=np.float64)  # (M, M)
    n_mat = w + w.T                               # (M, M) total matches per pair
    diff = b[:, None] - b[None, :]                # (M, M) pairwise strength gap
    # Why: -logaddexp(0, -diff) avoids overflow/underflow for large |beta_i - beta_j|.
    log_p = -np.logaddexp(0.0, -diff)             # (M, M)
    p = np.exp(log_p)                             # (M, M)
    np.fill_diagonal(p, 0.0)
    np.fill_diagonal(log_p, 0.0)

    ll = float(np.sum(w * log_p) - 0.5 * l2_reg * np.sum(b * b))

    obs_wins = np.sum(w, axis=1)          # (M,)
    exp_wins = np.sum(n_mat * p, axis=1)  # (M,)
    grad = obs_wins - exp_wins - l2_reg * b  # (M,)

    # Hessian of concave log-likelihood (negative semi-definite): H_ij = N_ij * p_ij * (1 - p_ij)
    v = n_mat * p * (1.0 - p)  # (M, M)
    np.fill_diagonal(v, 0.0)
    hess = v.copy()            # (M, M)
    np.fill_diagonal(hess, -np.sum(v, axis=1) - l2_reg)
    return ll, grad, hess


def fit_bradley_terry_mle(
    win_matrix: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-11,
    l2_reg: float = 0.0,
) -> dict[str, Any]:
    """[Exact Algorithm] Exact Bradley-Terry MLE with sum(beta) = 0 via damped Newton (§14.7.1, Eq. 14-13–14)."""
    w = np.asarray(win_matrix, dtype=np.float64)  # (M, M)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 2:
        raise ValueError("win_matrix must be square with at least two models")
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(np.diag(w)) or not w.any():
        raise ValueError("expected finite nonnegative wins, a zero diagonal and at least one match")
    if not math.isfinite(l2_reg) or l2_reg < 0 or not math.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError("require nonnegative regularization and positive tolerance and iteration limit")
    m = w.shape[0]
    if l2_reg == 0:
        # A finite, identifiable centered MLE requires directed paths from
        # model zero to every other model and back. A tiny gradient is insufficient.
        for graph in (w, w.T):
            seen = np.zeros(m, dtype=bool)
            seen[0] = True
            while not seen.all():
                more = np.any(graph[seen] > 0, axis=0) & ~seen
                if not more.any():
                    raise ValueError("unregularized Bradley-Terry wins must be strongly connected")
                seen |= more
    beta = np.zeros(m, dtype=np.float64)                   # (M,)
    ones_proj = np.ones((m, m), dtype=np.float64) / float(m)  # (M, M) rank-1 gauge fixer

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ll, grad, hess = bradley_terry_loglik_and_grad(beta, w, l2_reg=l2_reg)
        grad_centered = grad - np.mean(grad)  # (M,)
        if float(np.max(np.abs(grad_centered))) < tol:
            converged = True
            break
        # Why: adding ones_proj removes the translation nullspace (beta + c*1) cleanly
        # so the Newton linear system is strictly positive-definite even at l2_reg == 0.
        neg_h = -hess + ones_proj + 1e-12 * np.eye(m)  # (M, M)
        step = np.linalg.solve(neg_h, grad_centered)   # (M,)
        step = step - np.mean(step)
        # Backtracking line search guarantees monotone log-likelihood ascent
        alpha = 1.0
        while alpha > 1e-6:
            cand = beta + alpha * step
            cand = cand - np.mean(cand)
            ll_cand, _, _ = bradley_terry_loglik_and_grad(cand, w, l2_reg=l2_reg)
            if ll_cand >= ll - 1e-12:
                beta = cand
                break
            alpha *= 0.5
        else:
            beta = beta + alpha * step
            beta = beta - np.mean(beta)

    ll, grad, _ = bradley_terry_loglik_and_grad(beta, w, l2_reg=l2_reg)
    return {
        "beta": beta,
        "elo": bradley_terry_elo(beta),
        "log_likelihood": ll,
        "grad_inf_norm": float(np.max(np.abs(grad - np.mean(grad)))),
        "iterations": iters,
        "converged": converged,
    }


def bradley_terry_bootstrap_ci(
    comparisons: np.ndarray,
    n_models: int,
    *,
    n_boot: int = 200,
    seed: int = 2026,
    alpha: float = 0.05,
    l2_reg: float = 1e-4,
) -> dict[str, Any]:
    """[Exact Algorithm] Bradley-Terry MLE Elo + nonparametric bootstrap (1 - alpha) CIs.

    Anchors: Chapter 14 §14.7.1, Eq. (14-15).
    Args:
        comparisons: integer array of shape (N_matches, 2) where each row is (winner_id, loser_id).
    """
    for count in (n_models, n_boot):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("model and bootstrap counts must be positive integers")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    comp = np.asarray(comparisons)  # (N_matches, 2)
    if comp.ndim != 2 or comp.shape[1] != 2 or not comp.size or comp.dtype.kind not in "iu":
        raise ValueError("comparisons must contain integer (winner, loser) pairs")
    if np.any(comp < 0) or np.any(comp >= n_models) or np.any(comp[:, 0] == comp[:, 1]):
        raise ValueError("each match must compare two distinct models in range")
    n_matches = comp.shape[0]

    def _to_win_matrix(rows: np.ndarray) -> np.ndarray:
        mat = np.zeros((n_models, n_models), dtype=np.float64)  # (M, M)
        np.add.at(mat, (rows[:, 0], rows[:, 1]), 1.0)
        return mat

    def _fit(rows: np.ndarray, label: str) -> dict[str, Any]:
        try:
            fit = fit_bradley_terry_mle(_to_win_matrix(rows), l2_reg=l2_reg)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        if not fit["converged"]:
            raise RuntimeError(f"{label}: Bradley-Terry solver did not converge")
        return fit

    point = _fit(comp, "original data")

    rng = np.random.default_rng(seed)
    boot_elos = np.zeros((n_boot, n_models), dtype=np.float64)  # (B, M)
    for b in range(n_boot):
        idx = rng.integers(0, n_matches, size=n_matches)  # (N_matches,)
        boot_elos[b] = _fit(comp[idx], f"bootstrap resample {b + 1}")["elo"]

    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    ci_lo = np.percentile(boot_elos, q_lo, axis=0)  # (M,)
    ci_hi = np.percentile(boot_elos, q_hi, axis=0)  # (M,)

    # Identify statistically separable vs. overlapping adjacent rank pairs at (1 - alpha) CI
    order = np.argsort(-point["elo"])  # (M,)
    adjacent_separable = []
    for k in range(n_models - 1):
        hi_idx = int(order[k])
        lo_idx = int(order[k + 1])
        separated = bool(ci_lo[hi_idx] > ci_hi[lo_idx])
        adjacent_separable.append(
            {
                "rank_pair": (hi_idx, lo_idx),
                "elo_gap": float(point["elo"][hi_idx] - point["elo"][lo_idx]),
                "ci_separated": separated,
            }
        )

    return {
        "beta": point["beta"],
        "elo": point["elo"],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_width": ci_hi - ci_lo,
        "grad_inf_norm": point["grad_inf_norm"],
        "order": order,
        "adjacent_separable": adjacent_separable,
    }


# ---------------------------------------------------------------------------
# 3. PSD-Safe Fréchet Audio Distance & Bias-reduced FAD_inf Extrapolation
# ---------------------------------------------------------------------------


def compute_fad_psd_safe(
    emb_ref: np.ndarray,
    emb_gen: np.ndarray,
    *,
    return_diagnostics: bool = False,
) -> float | dict[str, Any]:
    """[Exact Algorithm] PSD-safe Fréchet Audio Distance via symmetric eigendecomposition.

    Anchors: Chapter 14 §14.7.3 & Appendix C §22.3, Eq. (14-16).
    FAD = ||mu_r - mu_g||_2^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r^{1/2} Sigma_g Sigma_r^{1/2})^{1/2}).
    Why: evaluating the symmetric similarity matrix M = Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}
    with eigenvalue clamping at >= 0 prevents spurious imaginary parts when n <= d.
    """
    xr = np.asarray(emb_ref, dtype=np.float64)  # (N_r, D)
    xg = np.asarray(emb_gen, dtype=np.float64)  # (N_g, D)
    if xr.ndim == 1:
        xr = xr[:, None]
    if xg.ndim == 1:
        xg = xg[:, None]
    if xr.ndim != 2 or xg.ndim != 2 or xr.shape[0] < 1 or xg.shape[0] < 1:
        raise ValueError("emb_ref and emb_gen must be non-empty 1D or 2D arrays")
    if xr.shape[1] != xg.shape[1]:
        raise ValueError("emb_ref and emb_gen must have matching feature dimensions")
    dim = xr.shape[1]
    mu_r = np.mean(xr, axis=0)  # (D,)
    mu_g = np.mean(xg, axis=0)  # (D,)
    # Why: n == 1 yields zero empirical covariance (exact point Wasserstein-2^2 without NaN).
    cov_r = (
        np.zeros((dim, dim), dtype=np.float64)
        if xr.shape[0] == 1
        else np.atleast_2d(np.cov(xr, rowvar=False, ddof=1)).astype(np.float64)
    )  # (D, D)
    cov_g = (
        np.zeros((dim, dim), dtype=np.float64)
        if xg.shape[0] == 1
        else np.atleast_2d(np.cov(xg, rowvar=False, ddof=1)).astype(np.float64)
    )  # (D, D)
    cov_r = 0.5 * (cov_r + cov_r.T)
    cov_g = 0.5 * (cov_g + cov_g.T)

    # Symmetric square root Sigma_r^{1/2}
    er, vr = np.linalg.eigh(cov_r)  # (D,), (D, D)
    min_eig_r = float(np.min(er))
    sqrt_r = (vr * np.sqrt(np.maximum(er, 0.0))) @ vr.T  # (D, D)

    # Symmetric product M = Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}
    m_sym = sqrt_r @ cov_g @ sqrt_r  # (D, D)
    m_sym = 0.5 * (m_sym + m_sym.T)
    em = np.linalg.eigvalsh(m_sym)   # (D,)
    min_eig_m = float(np.min(em))
    tr_sqrt = float(np.sum(np.sqrt(np.maximum(em, 0.0))))

    diff = mu_r - mu_g  # (D,)
    fad = float(np.dot(diff, diff) + np.trace(cov_r) + np.trace(cov_g) - 2.0 * tr_sqrt)
    fad = max(fad, 0.0)

    if not return_diagnostics:
        return fad

    # Compare against naive unsymmetric product eigenvalues to expose numerical instability
    naive_eigs = np.linalg.eigvals(cov_r @ cov_g)  # (D,) complex
    naive_max_imag = float(np.max(np.abs(np.imag(naive_eigs))))
    naive_min_real = float(np.min(np.real(naive_eigs)))
    return {
        "fad": fad,
        "min_eig_cov_r": min_eig_r,
        "min_eig_sym_prod": min_eig_m,
        "naive_max_imag": naive_max_imag,
        "naive_min_real": naive_min_real,
    }


def fad_inf_extrapolation(
    emb_ref: np.ndarray,
    emb_gen: np.ndarray,
    sample_sizes: Sequence[int],
    rng: np.random.Generator,
    *,
    n_repeats: int = 8,
) -> dict[str, Any]:
    """[Exact Algorithm] Bias-reduced FAD_inf via linear regression of FAD(n) vs. 1/n -> 0 (fadtk).

    Anchors: Chapter 14 §14.7.3, Eq. (14-17).
    """
    xr = np.asarray(emb_ref, dtype=np.float64)  # (N_r, D)
    xg = np.asarray(emb_gen, dtype=np.float64)  # (N_g, D)
    n_avail = min(xr.shape[0], xg.shape[0])
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)) or n_repeats <= 0:
        raise ValueError("n_repeats must be a positive integer")
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
           or not 1 <= n <= n_avail for n in sample_sizes):
        raise ValueError(f"subsample sizes must be integers between 1 and {n_avail}")
    if len(set(sample_sizes)) < 2:
        raise ValueError("FAD extrapolation needs at least two distinct subsample sizes")

    means_by_n: list[float] = []
    valid_ns: list[int] = []
    for n in sample_sizes:
        vals = []
        for _ in range(n_repeats):
            ir = rng.choice(xr.shape[0], size=n, replace=False)  # (n,)
            ig = rng.choice(xg.shape[0], size=n, replace=False)  # (n,)
            vals.append(float(compute_fad_psd_safe(xr[ir], xg[ig])))
        valid_ns.append(int(n))
        means_by_n.append(float(np.mean(vals)))

    inv_n = 1.0 / np.asarray(valid_ns, dtype=np.float64)  # (S,)
    y = np.asarray(means_by_n, dtype=np.float64)          # (S,)
    slope, intercept = np.polyfit(inv_n, y, 1)
    y_hat = slope * inv_n + intercept                     # (S,)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    # With constant responses there is no variation to explain.
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else None

    return {
        "sample_sizes": valid_ns,
        "fad_by_n": means_by_n,
        "raw_intercept": float(intercept),
        "fad_inf": float(max(intercept, 0.0)),
        "bias_slope_c": float(slope),
        "r2_linear_fit": r2,
    }
