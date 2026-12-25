"""Appendix C (Gate 3) independent pure-NumPy numerical verifiers for sections 22.1-22.6.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_c.verify_gate3
    .venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --list
    .venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --exercise 22.1 --trace
    .venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --tier 4 --lang en
    .venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --json

Verifies:
- 22.1 Policy Gradient baseline, DPO Gibbs cancellation, SimPO, k3 KL, GRPO/GSPO variance,
       and Straight-Through Gumbel-Softmax DiffRO gradient/bias-variance.
- 22.2 Absorbing-mask CTMC idempotent generator expm, continuous-time ELBO, and VRPO
       antithetic Monte Carlo variance reduction.
- 22.3 InfoNCE mutual-information lower bound on analytical correlated Gaussians and
       PSD-safe Bures-Wasserstein FAD eigendecomposition under rank deficiency.
- 22.4 FOA AmbiX active intensity DOA/diffuseness and SO(3) Wigner-D order-1 equivariance.
- 22.5 G/G/1 Kingman tail latency (M/M/1, M/D/1, Lindley sim) and CTMC Kolmogorov forward
       equation conservation, Chapman-Kolmogorov semigroup, and competing-risks hazard.
- 22.6 Second-order Taylor Hessian trace quantization bound, outlier kurtosis inflation,
       and closed-form KKT optimal heterogeneous bit allocation.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import time
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step


def _expm_taylor_ss(mat: np.ndarray, order: int = 18) -> np.ndarray:
    """Pure-NumPy matrix exponential via scaling-and-squaring + Taylor series."""
    A = np.asarray(mat, dtype=np.float64)
    norm = float(np.linalg.norm(A, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1.0)))) + 1)
    A_scaled = A / (2.0 ** s)
    res = np.eye(A.shape[0], dtype=np.float64)
    term = np.eye(A.shape[0], dtype=np.float64)
    for k in range(1, order + 1):
        term = (term @ A_scaled) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def _softmax(z: np.ndarray) -> np.ndarray:
    zs = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(zs)
    return e / np.sum(e, axis=-1, keepdims=True)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    zs = z - np.max(z, axis=-1, keepdims=True)
    return zs - np.log(np.sum(np.exp(zs), axis=-1, keepdims=True))


# ---------------------------------------------------------------------------
# §22.1: Policy Gradient, DPO, SimPO, k3 KL, GRPO/GSPO, DiffRO Gumbel-Softmax
# ---------------------------------------------------------------------------
def verify_sec_22_1_rl_preference_diffro() -> dict[str, Any]:
    """Verify exact gradient, partition cancellation, and variance identities in §23.1."""
    # 1. REINFORCE zero-mean baseline & optimal baseline variance reduction
    logits = np.array([0.6, -0.2, 0.1, -0.5], dtype=np.float64)
    rewards = np.array([1.2, 0.2, 0.8, -0.3], dtype=np.float64)
    probs = _softmax(logits)
    # Score vectors s(a) = e_a - probs, shape (A, A)
    scores = np.eye(probs.size) - probs[None, :]
    # Exact expectation E[s(a) * b] must be strictly zero for any constant b
    baseline_bias_err = float(np.max(np.abs(np.sum(probs[:, None] * scores * 3.7, axis=0))))

    grad_true = np.sum((probs * rewards)[:, None] * scores, axis=0)
    score_norm2 = np.sum(scores ** 2, axis=1)
    b_mean = float(np.sum(probs * rewards))
    b_opt = float(np.sum(probs * rewards * score_norm2) / np.sum(probs * score_norm2))

    def pg_trace_var(b: float) -> float:
        est = (rewards - b)[:, None] * scores
        return float(np.sum(probs * np.sum((est - grad_true[None, :]) ** 2, axis=1)))

    var_b0 = pg_trace_var(0.0)
    var_bmean = pg_trace_var(b_mean)
    var_bopt = pg_trace_var(b_opt)

    # 2. Closed-form Gibbs optimum -> exact DPO partition cancellation + finite-diff grad
    beta_dpo = 0.25
    pi_ref = _softmax(np.array([0.2, 0.5, -0.3, 0.1]))
    unnorm = pi_ref * np.exp(rewards / beta_dpo)
    Z_x = float(np.sum(unnorm))
    pi_star = unnorm / Z_x
    # Verify exact cancellation of Z(x) for (y_w=0, y_l=3)
    dpo_implicit_diff = beta_dpo * (math.log(pi_star[0] / pi_ref[0]) - math.log(pi_star[3] / pi_ref[3]))
    dpo_partition_cancel_err = abs(dpo_implicit_diff - (rewards[0] - rewards[3]))

    # DPO & SimPO analytical gradient vs centered finite difference
    def dpo_loss(theta_w: float, theta_l: float, ref_w: float, ref_l: float, beta: float) -> float:
        m = beta * ((theta_w - ref_w) - (theta_l - ref_l))
        return float(math.log1p(math.exp(-m)))

    tw, tl, rw, rl = -1.2, -2.1, -1.5, -1.8
    margin_dpo = beta_dpo * ((tw - rw) - (tl - rl))
    sig_neg = 1.0 / (1.0 + math.exp(margin_dpo))
    grad_dpo_analytic = np.array([-beta_dpo * sig_neg, +beta_dpo * sig_neg])
    eps = 1e-6
    grad_dpo_fd = np.array([
        (dpo_loss(tw + eps, tl, rw, rl, beta_dpo) - dpo_loss(tw - eps, tl, rw, rl, beta_dpo)) / (2 * eps),
        (dpo_loss(tw, tl + eps, rw, rl, beta_dpo) - dpo_loss(tw, tl - eps, rw, rl, beta_dpo)) / (2 * eps),
    ])
    dpo_grad_err = float(np.max(np.abs(grad_dpo_analytic - grad_dpo_fd)))

    # SimPO length-normalized margin gradient check
    beta_simpo, gamma_simpo = 2.0, 0.5
    lw, ll = 12.0, 20.0
    def simpo_loss(sw: float, sl: float) -> float:
        m = beta_simpo * (sw / lw - sl / ll) - gamma_simpo
        return float(math.log1p(math.exp(-m)))

    sw0, sl0 = -10.0, -24.0
    m_sim = beta_simpo * (sw0 / lw - sl0 / ll) - gamma_simpo
    s_sim = 1.0 / (1.0 + math.exp(m_sim))
    grad_sim_analytic = np.array([-(beta_simpo / lw) * s_sim, +(beta_simpo / ll) * s_sim])
    grad_sim_fd = np.array([
        (simpo_loss(sw0 + eps, sl0) - simpo_loss(sw0 - eps, sl0)) / (2 * eps),
        (simpo_loss(sw0, sl0 + eps) - simpo_loss(sw0, sl0 - eps)) / (2 * eps),
    ])
    simpo_grad_err = float(np.max(np.abs(grad_sim_analytic - grad_sim_fd)))

    # 3. Schulman k3 KL estimator exact unbiasedness, non-negativity & example-dependent variance
    pi_th = _softmax(np.array([0.8, 0.1, -0.4, -0.5]))
    log_r = np.log(pi_ref / pi_th)
    k1_vals = -log_r
    k3_vals = np.exp(log_r) - log_r - 1.0
    kl_exact = float(np.sum(pi_th * (np.log(pi_th) - np.log(pi_ref))))
    k3_mean = float(np.sum(pi_th * k3_vals))
    k1_var = float(np.sum(pi_th * (k1_vals - kl_exact) ** 2))
    k3_var = float(np.sum(pi_th * (k3_vals - kl_exact) ** 2))

    # Full common support guarantees equal means, but variance may increase.
    skew = np.array([0.99, 0.01])
    control = 0.5 / skew - 1
    k1_skew = -np.log1p(control)
    k3_skew = k1_skew + control
    var_skew = [float(skew @ ((v - skew @ v) ** 2)) for v in (k1_skew, k3_skew)]

    # 4. GRPO zero-sum / tie-collapse & GSPO sequence-level ratio variance compression
    r_group = np.array([1.0, 0.0, 1.0, 0.5], dtype=np.float64)
    adv_grpo = (r_group - np.mean(r_group)) / (np.std(r_group) + 1e-8)
    r_tie = np.ones(8, dtype=np.float64)
    adv_tie = (r_tie - np.mean(r_tie)) / (np.std(r_tie) + 1e-8)

    rng = np.random.default_rng(2026)
    n_seq, seq_len = 500, 64
    # Zero-mean MoE routing log-ratio jitter (sigma=0.9 on 15% tokens)
    mask_jit = rng.random((n_seq, seq_len)) < 0.15
    dlogp = np.where(mask_jit, rng.normal(0.0, 0.9, size=(n_seq, seq_len)), rng.normal(0.0, 0.005, size=(n_seq, seq_len)))
    rho_tok = np.exp(dlogp)
    s_gspo = np.exp(np.mean(dlogp, axis=1))
    var_log_tok = float(np.var(dlogp))
    var_log_seq = float(np.var(np.mean(dlogp, axis=1)))
    gspo_var_ratio = float(np.var(rho_tok) / max(np.var(s_gspo), 1e-18))

    # 5. The finite difference below checks only the relaxed objective.
    # Binary cubic loss at equal logits: integrate using the soft output as variable.
    u = (np.arange(4096) + 0.5) / 4096
    noise = 1e-4 * np.log(u / (1 - u))
    density = 1 / (2 + 2 * np.cosh(noise))
    cubic_soft = float(np.mean(3 * u**2 * density))
    cubic_st = float(np.mean(3 * (u > 0.5) * density))

    z_g = np.array([1.1, 0.3, -0.4, -0.9], dtype=np.float64)
    w_mtr = np.array([0.8, -0.5, 0.2, -1.1], dtype=np.float64)
    u_g = rng.uniform(1e-6, 1.0 - 1e-6, size=z_g.size)
    g_noise = -np.log(-np.log(u_g))
    tg = 0.7
    y_soft = _softmax((z_g + g_noise) / tg)
    # Loss L(y) = 0.5 * (w_mtr . y)^2 -> dL/dy = (w_mtr . y) * w_mtr
    dL_dy = float(np.dot(w_mtr, y_soft)) * w_mtr
    grad_gs_analytic = (y_soft / tg) * (dL_dy - float(np.dot(y_soft, dL_dy)))
    grad_gs_fd = np.zeros_like(z_g)
    for k in range(z_g.size):
        zp, zm = z_g.copy(), z_g.copy()
        zp[k] += eps
        zm[k] -= eps
        lp = 0.5 * float(np.dot(w_mtr, _softmax((zp + g_noise) / tg))) ** 2
        lm = 0.5 * float(np.dot(w_mtr, _softmax((zm + g_noise) / tg))) ** 2
        grad_gs_fd[k] = (lp - lm) / (2 * eps)
    diffro_grad_err = float(np.max(np.abs(grad_gs_analytic - grad_gs_fd)))

    # Temperature variance sweep (T_g = 0.2 vs 1.0 vs 2.0)
    u_mc = rng.uniform(1e-6, 1.0 - 1e-6, size=(2000, z_g.size))
    g_mc = -np.log(-np.log(u_mc))
    gs_vars = {}
    for temp in (0.2, 1.0, 2.0):
        ys = _softmax((z_g[None, :] + g_mc) / temp)
        dL = (ys @ w_mtr)[:, None] * w_mtr[None, :]
        grads = (ys / temp) * (dL - np.sum(ys * dL, axis=1, keepdims=True))
        gs_vars[f"T_{temp}"] = round(float(np.sum(np.var(grads, axis=0))), 6)

    return {
        "section": "23.1",
        "skew_k1_k3_variances": var_skew,
        "binary_cubic_soft_grad": cubic_soft,
        "binary_cubic_st_grad": cubic_st,
        "baseline_bias_err": baseline_bias_err,
        "pg_var_b0": round(var_b0, 6),
        "pg_var_bmean": round(var_bmean, 6),
        "pg_var_bopt": round(var_bopt, 6),
        "dpo_partition_cancel_err": dpo_partition_cancel_err,
        "dpo_grad_err": dpo_grad_err,
        "simpo_grad_err": simpo_grad_err,
        "kl_exact": round(kl_exact, 6),
        "k3_unbiased_err": abs(k3_mean - kl_exact),
        "k3_min_val": float(np.min(k3_vals)),
        "k1_var": round(k1_var, 6),
        "k3_var": round(k3_var, 6),
        "grpo_adv_sum_err": abs(float(np.sum(adv_grpo))),
        "grpo_tie_max_abs": float(np.max(np.abs(adv_tie))),
        "gspo_log_var_reduction_x": round(var_log_tok / max(var_log_seq, 1e-18), 2),
        "gspo_linear_var_reduction_x": round(gspo_var_ratio, 1),
        "diffro_grad_err": diffro_grad_err,
        "diffro_temp_vars": gs_vars,
    }


# ---------------------------------------------------------------------------
# §22.2: Absorbing-Mask Continuous-Time Discrete Diffusion ELBO & VRPO
# ---------------------------------------------------------------------------
def verify_sec_22_2_discrete_diffusion_elbo_vrpo() -> dict[str, Any]:
    """Verify absorbing-mask CTMC closed-form marginal, continuous-time ELBO, and VRPO."""
    V = 4  # 4 clean tokens + 1 absorbing [MASK] state at index V=4
    S = V + 1
    e_mask = np.zeros(S, dtype=np.float64)
    e_mask[V] = 1.0
    # Generator Q_abs: rate 1 from any clean token to MASK, 0 from MASK
    Q_abs = np.outer(np.ones(S), e_mask) - np.eye(S)
    # Verify idempotency Q_abs^2 = -Q_abs
    idempotency_err = float(np.max(np.abs(Q_abs @ Q_abs + Q_abs)))

    # Verify closed-form transition P(tau) = exp(Lambda * Q_abs) = alpha_bar*I + (1 - alpha_bar)*1*e_M^T
    Lambda = 0.75
    alpha_bar = math.exp(-Lambda)
    P_analytic = alpha_bar * np.eye(S) + (1.0 - alpha_bar) * np.outer(np.ones(S), e_mask)
    P_expm = _expm_taylor_ss(Lambda * Q_abs)
    expm_match_err = float(np.max(np.abs(P_analytic - P_expm)))
    row_sum_err = float(np.max(np.abs(np.sum(P_analytic, axis=1) - 1.0)))

    # Continuous-time ELBO under linear masking schedule alpha(tau) = 1 - tau
    # Exact analytical weight: w(tau) = -alpha'(tau) / (1 - alpha(tau)) = 1 / tau
    # Suppose for each masked token, cross-entropy under model p_theta is c(tau) = c0 + c1 * tau
    # (harder to predict when more tokens are masked at larger tau).
    # Note: probability a token is masked at tau is (1 - alpha(tau)) = tau,
    # so E[1_{x_tau=M} * (-log p_theta)] = tau * c(tau).
    # Multiplying by w(tau) = 1/tau cancels the singularity cleanly: integrand = c(tau)!
    # Exact integral over [0, 1] is c0 + 0.5 * c1.
    c0, c1 = 0.40, 1.20
    exact_nelbo_per_tok = c0 + 0.5 * c1  # 1.00 nats

    # Compare discrete-time Riemann sum (N=500 steps) of discrete KL bound vs continuous integral
    N_steps = 500
    taus = np.linspace(1.0 / N_steps, 1.0, N_steps)
    dt = 1.0 / N_steps
    # Discrete step weight: (alpha_{t-1} - alpha_t) / (1 - alpha_t) = dt / tau
    # Multiplied by mask prob (1 - alpha_t) = tau and CE c(tau) -> dt * c(tau)
    discrete_nelbo = float(np.sum((dt / taus) * taus * (c0 + c1 * taus)))
    elbo_conv_err = abs(discrete_nelbo - exact_nelbo_per_tok)

    # VRPO antithetic Monte Carlo variance reduction for preference margin Delta_ELBO = ELBO(y_w) - ELBO(y_l)
    # Winning sequence has lower CE curve c_w(tau) = 0.30 + 1.0*tau; losing has c_l(tau) = 0.65 + 1.1*tau
    # True margin = -(0.80) - (-(1.20)) = +0.40
    rng = np.random.default_rng(2026)
    n_mc = 4000
    K_draws = 4  # K timestep samples per preference pair
    t_w = rng.uniform(0.0, 1.0, size=(n_mc, K_draws))
    t_l = rng.uniform(0.0, 1.0, size=(n_mc, K_draws))

    # Independent draws for y_w and y_l
    elbo_w_ind = -np.mean(0.30 + 1.0 * t_w, axis=1)
    elbo_l_ind = -np.mean(0.65 + 1.1 * t_l, axis=1)
    diff_ind = elbo_w_ind - elbo_l_ind

    # VRPO paired + antithetic draws: share tau between y_w and y_l AND pair (u, 1-u)
    u_half = rng.uniform(0.0, 1.0, size=(n_mc, K_draws // 2))
    t_anti = np.concatenate([u_half, 1.0 - u_half], axis=1)
    elbo_w_vrpo = -np.mean(0.30 + 1.0 * t_anti, axis=1)
    elbo_l_vrpo = -np.mean(0.65 + 1.1 * t_anti, axis=1)
    diff_vrpo = elbo_w_vrpo - elbo_l_vrpo

    # Add realistic nonlinear quadratic curvature (0.3 * tau^2) so antithetic variance is non-zero & measurable
    elbo_w_ind_nl = -np.mean(0.30 + 1.0 * t_w + 0.35 * (t_w ** 2), axis=1)
    elbo_l_ind_nl = -np.mean(0.65 + 1.1 * t_l + 0.40 * (t_l ** 2), axis=1)
    diff_ind_nl = elbo_w_ind_nl - elbo_l_ind_nl

    elbo_w_vrpo_nl = -np.mean(0.30 + 1.0 * t_anti + 0.35 * (t_anti ** 2), axis=1)
    elbo_l_vrpo_nl = -np.mean(0.65 + 1.1 * t_anti + 0.40 * (t_anti ** 2), axis=1)
    diff_vrpo_nl = elbo_w_vrpo_nl - elbo_l_vrpo_nl

    true_nl_margin = (0.65 + 0.55 + 0.40 / 3.0) - (0.30 + 0.50 + 0.35 / 3.0)
    vrpo_var_reduction = float(np.var(diff_ind_nl) / max(np.var(diff_vrpo_nl), 1e-18))

    return {
        "section": "23.2",
        "one_position_prediction_kl": float(np.mean(np.log(0.5 / np.array([0.75, 0.25])))),
        "idempotency_err": idempotency_err,
        "expm_match_err": expm_match_err,
        "row_sum_err": row_sum_err,
        "exact_nelbo_nats": exact_nelbo_per_tok,
        "discrete_to_cont_elbo_err": round(elbo_conv_err, 6),
        "vrpo_linear_var": float(np.var(diff_vrpo)),
        "vrpo_nl_true_margin": round(true_nl_margin, 6),
        "vrpo_nl_est_mean": round(float(np.mean(diff_vrpo_nl)), 6),
        "vrpo_ind_var": round(float(np.var(diff_ind_nl)), 6),
        "vrpo_antithetic_var": round(float(np.var(diff_vrpo_nl)), 8),
        "vrpo_var_reduction_x": round(vrpo_var_reduction, 1),
    }


# ---------------------------------------------------------------------------
# §22.3: InfoNCE Mutual-Information Lower Bound & PSD-Safe FAD
# ---------------------------------------------------------------------------
def _psd_fad(mu_r: np.ndarray, cov_r: np.ndarray, mu_g: np.ndarray, cov_g: np.ndarray) -> tuple[float, float]:
    """Compute PSD-safe FAD via symmetrized eigendecomposition; return (fad, min_raw_eig)."""
    sr = 0.5 * (cov_r + cov_r.T)
    sg = 0.5 * (cov_g + cov_g.T)
    eig_r, vec_r = np.linalg.eigh(sr)
    sr_sqrt = (vec_r * np.sqrt(np.maximum(eig_r, 0.0))) @ vec_r.T
    prod_sym = sr_sqrt @ sg @ sr_sqrt
    prod_sym = 0.5 * (prod_sym + prod_sym.T)
    eig_m = np.linalg.eigvalsh(prod_sym)
    tr_sqrt = float(np.sum(np.sqrt(np.maximum(eig_m, 0.0))))
    diff = mu_r - mu_g
    fad = float(np.dot(diff, diff) + np.trace(sr) + np.trace(sg) - 2.0 * tr_sqrt)
    return max(fad, 0.0), float(np.min(eig_m))


def verify_sec_22_3_infonce_mi_and_psd_fad() -> dict[str, Any]:
    """Verify InfoNCE MI lower bound on correlated Gaussians and PSD-safe FAD."""
    rng = np.random.default_rng(2026)
    # 1. Analytical 2D correlated Gaussian (A, T) with correlation rho = 0.85
    # Exact MI: I(A; T) = -0.5 * ln(1 - rho^2) per dimension; for d=2 -> -ln(1 - rho^2)
    rho = 0.85
    d_mi = 2
    true_mi = -0.5 * d_mi * math.log(1.0 - rho ** 2)

    # Optimal critic f*(a, t) = log [p(a, t) / (p(a) p(t))]
    # For standard normal marginals with corr rho:
    # f*(a, t) = -0.5/(1-rho^2) * (rho^2*||a||^2 + rho^2*||t||^2 - 2*rho*a.t) + const
    def estimate_infonce_bound(K: int, n_batches: int = 800) -> float:
        a = rng.normal(size=(n_batches, K, d_mi))
        z = rng.normal(size=(n_batches, K, d_mi))
        t = rho * a + math.sqrt(1.0 - rho ** 2) * z
        # Pairwise scores S[b, i, j] = f*(a[b, i], t[b, j])
        aa = np.sum(a ** 2, axis=-1)[:, :, None]
        tt = np.sum(t ** 2, axis=-1)[:, None, :]
        at = np.matmul(a, np.swapaxes(t, -1, -2))
        scores = (-0.5 / (1.0 - rho ** 2)) * (rho ** 2 * (aa + tt) - 2.0 * rho * at)
        lsm = _log_softmax(scores)
        pos_logp = np.diagonal(lsm, axis1=1, axis2=2)
        loss = -float(np.mean(pos_logp))
        return math.log(K) - loss

    mi_k4 = estimate_infonce_bound(4, n_batches=600)
    mi_k16 = estimate_infonce_bound(16, n_batches=500)
    mi_k64 = estimate_infonce_bound(64, n_batches=300)

    # Independent candidates: f(a,t)=t can give a negative bound, a constant gives zero.
    independent_pairs = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    varying_bound = math.log(2) + float(np.mean(_log_softmax(independent_pairs)[:, 0]))
    zero_scores = np.zeros((10, 16, 16))
    indep_loss = -float(np.mean(np.diagonal(_log_softmax(zero_scores), axis1=1, axis2=2)))
    indep_mi_bound = math.log(16) - indep_loss

    # 2. FAD exact diagonal Gaussian test + symmetry + rank-deficient stabilization
    mu_r = np.array([0.0, 1.0, -0.5, 0.2])
    mu_g = np.array([0.5, 0.2, -0.5, 0.7])
    lam_r = np.array([1.0, 4.0, 9.0, 0.25])
    lam_g = np.array([4.0, 1.0, 16.0, 0.25])
    cov_r = np.diag(lam_r)
    cov_g = np.diag(lam_g)
    fad_diag_num, _ = _psd_fad(mu_r, cov_r, mu_g, cov_g)
    fad_diag_exact = float(np.sum((mu_r - mu_g) ** 2) + np.sum((np.sqrt(lam_r) - np.sqrt(lam_g)) ** 2))
    fad_diag_err = abs(fad_diag_num - fad_diag_exact)

    # Random full-rank SPD symmetry & identity check
    A = rng.normal(size=(6, 6))
    B = rng.normal(size=(6, 6))
    Sr = A @ A.T + 0.5 * np.eye(6)
    Sg = B @ B.T + 0.5 * np.eye(6)
    mr = rng.normal(size=6)
    mg = rng.normal(size=6)
    fad_pq, _ = _psd_fad(mr, Sr, mg, Sg)
    fad_qp, _ = _psd_fad(mg, Sg, mr, Sr)
    fad_pp, _ = _psd_fad(mr, Sr, mr, Sr)

    # Rank-deficient n=5 < d=12 test
    Xr = rng.normal(size=(5, 12))
    Xg = rng.normal(size=(5, 12)) + 0.4
    Cr = np.cov(Xr, rowvar=False)
    Cg = np.cov(Xg, rowvar=False)
    raw_asym_eigs = np.linalg.eigvals(Cr @ Cg)
    raw_has_neg_or_imag = bool(np.any(np.real(raw_asym_eigs) < 0.0) or np.any(np.abs(np.imag(raw_asym_eigs)) > 1e-15))
    fad_rankdef, min_sym_eig = _psd_fad(np.mean(Xr, axis=0), Cr, np.mean(Xg, axis=0), Cg)

    return {
        "section": "23.3",
        "indep_variable_score_bound": varying_bound,
        "fad_two_gaussian_pairs_expectation": 1 + 2 * (1 - math.sqrt(2 / math.pi)**2),
        "true_mi_nats": round(true_mi, 6),
        "infonce_bound_k4": round(mi_k4, 6),
        "infonce_bound_k16": round(mi_k16, 6),
        "infonce_bound_k64": round(mi_k64, 6),
        "indep_mi_bound_err": abs(indep_mi_bound),
        "fad_diag_exact": round(fad_diag_exact, 6),
        "fad_diag_err": fad_diag_err,
        "fad_symmetry_err": abs(fad_pq - fad_qp),
        "fad_identity_err": fad_pp,
        "rankdef_raw_has_neg_or_imag": raw_has_neg_or_imag,
        "rankdef_min_sym_eig": float(min_sym_eig),
        "rankdef_psd_fad": round(fad_rankdef, 6),
    }


# ---------------------------------------------------------------------------
# §22.4: FOA Active Intensity Vector & SO(3) Wigner-D Equivariance
# ---------------------------------------------------------------------------
def verify_sec_22_4_foa_intensity_and_so3() -> dict[str, Any]:
    """Verify FOA AmbiX intensity DOA, diffuseness, and SO(3) rotational equivariance."""
    def unit_vec(az_deg: float, el_deg: float) -> np.ndarray:
        az, el = math.radians(az_deg), math.radians(el_deg)
        return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)

    def encode_ambix_sn3d(sig: np.ndarray, u: np.ndarray) -> np.ndarray:
        # ACN order: [W, Y, Z, X] with SN3D unit gains [1, u_y, u_z, u_x]
        gains = np.array([1.0, u[1], u[2], u[0]], dtype=np.float64)
        return gains[:, None] * sig[None, :]

    def active_intensity(foa: np.ndarray) -> tuple[np.ndarray, float]:
        # foa shape (4, N): [W, Y, Z, X]; velocity vector V = [X, Y, Z]
        W = foa[0]
        V = np.stack([foa[3], foa[1], foa[2]], axis=0)
        Ia = np.mean(np.real(np.conj(W)[None, :] * V), axis=1)
        energy = 0.5 * float(np.mean(np.abs(W) ** 2 + np.sum(np.abs(V) ** 2, axis=0)))
        diffuseness = 1.0 - float(np.linalg.norm(Ia)) / max(energy, 1e-15)
        return Ia, diffuseness

    # 1. Free-field plane wave DOA recovery
    az_true, el_true = 37.0, 22.0
    u_true = unit_vec(az_true, el_true)
    t = np.arange(1024, dtype=np.float64) / 16000.0
    s_clean = np.sin(2.0 * np.pi * 600.0 * t) + 0.5 * np.cos(2.0 * np.pi * 1300.0 * t)
    foa = encode_ambix_sn3d(s_clean, u_true)
    Ia, diff_free = active_intensity(foa)
    u_hat = Ia / np.linalg.norm(Ia)
    az_hat = math.degrees(math.atan2(u_hat[1], u_hat[0]))
    el_hat = math.degrees(math.asin(np.clip(u_hat[2], -1.0, 1.0)))
    doa_err_deg = math.hypot(az_hat - az_true, el_hat - el_true)

    # 2. Diffuse isotropic field (6 orthogonal uncorrelated plane waves along +/-x, +/-y, +/-z)
    rng = np.random.default_rng(2026)
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    # Build exact Gram-Schmidt orthonormal waveforms so cross-terms vanish identically!
    raw_waves = rng.normal(size=(6, 1024))
    Q_waves, _ = np.linalg.qr(raw_waves.T)
    orth_waves = Q_waves.T  # shape (6, 1024), pairwise orthogonal, equal energy
    foa_diff = sum(encode_ambix_sn3d(orth_waves[i], axes[i]) for i in range(6))
    _, diff_isotropic = active_intensity(foa_diff)

    # 3. SO(3) 3D rotation matrix & order-1 Wigner-D ACN block matrix equivariance
    a, b, c = math.radians(48.0), math.radians(-27.0), math.radians(63.0)
    Rz1 = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz2 = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    R = Rz1 @ Ry @ Rz2
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_R = float(np.linalg.det(R))

    # Map Cartesian [X, Y, Z] <-> ACN dipole [Y, Z, X] via permutation P_acn: [Y, Z, X] = P_acn @ [X, Y, Z]
    P_acn = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    D1_acn = np.eye(4, dtype=np.float64)
    D1_acn[1:, 1:] = P_acn @ R @ P_acn.T

    foa_rot_via_D1 = D1_acn @ foa
    foa_rot_direct = encode_ambix_sn3d(s_clean, R @ u_true)
    equivariance_err = float(np.max(np.abs(foa_rot_via_D1 - foa_rot_direct)))

    Ia_rot, _ = active_intensity(foa_rot_via_D1)
    intensity_rot_err = float(np.linalg.norm(Ia_rot - R @ Ia))
    norm_preserve_err = abs(float(np.linalg.norm(Ia_rot)) - float(np.linalg.norm(Ia)))

    # 4. Mono downmix collapse: zeroing dipole channels wipes out intensity norm
    foa_mono = np.zeros_like(foa)
    foa_mono[0] = foa[0]
    Ia_mono, diff_mono = active_intensity(foa_mono)

    # A norm-preserving layer need not commute with rotations.
    flip = np.diag([1., -1., -1.])
    rz = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    return {
        "section": "23.4",
        "norm_only_direction_error": float(np.linalg.norm((flip @ rz - rz @ flip)[:, 0])),
        "doa_err_deg": doa_err_deg,
        "free_field_diffuseness": round(diff_free, 12),
        "isotropic_diffuseness": round(diff_isotropic, 12),
        "so3_orth_err": orth_err,
        "so3_det": round(det_R, 12),
        "wigner_d1_equivariance_err": equivariance_err,
        "intensity_rotation_err": intensity_rot_err,
        "intensity_norm_preserve_err": norm_preserve_err,
        "mono_downmix_intensity_norm": float(np.linalg.norm(Ia_mono)),
        "mono_downmix_diffuseness": round(diff_mono, 6),
    }


# ---------------------------------------------------------------------------
# §22.5: G/G/1 Kingman Tail Latency & CTMC Turn-Taking Kolmogorov Equation
# ---------------------------------------------------------------------------
def verify_sec_22_5_kingman_gg1_and_ctmc_turn() -> dict[str, Any]:
    """Verify Kingman G/G/1 exact limits, Lindley sim, and CTMC Kolmogorov forward equation."""
    def kingman_wq(rho: float, ca2: float, cs2: float, mean_s: float) -> float:
        return (rho / (1.0 - rho)) * 0.5 * (ca2 + cs2) * mean_s

    mean_s = 20.0  # 20 ms mean service time
    # Exact limits at rho=0.8: M/M/1 (ca2=1, cs2=1) -> 80.0 ms; M/D/1 (ca2=1, cs2=0) -> 40.0 ms
    wq_mm1 = kingman_wq(0.8, 1.0, 1.0, mean_s)
    wq_md1 = kingman_wq(0.8, 1.0, 0.0, mean_s)

    # Lindley discrete-event M/M/1 verification across utilizations rho in {0.5, 0.8}
    rng = np.random.default_rng(2026)
    n_jobs = 15000
    sim_vs_exact = {}
    for rho in (0.5, 0.8):
        lam = rho / mean_s
        inter_arr = rng.exponential(1.0 / lam, size=n_jobs)
        serv = rng.exponential(mean_s, size=n_jobs)
        w = 0.0
        waits = np.empty(n_jobs, dtype=np.float64)
        for i in range(n_jobs):
            w = max(0.0, w + serv[i] - inter_arr[i])
            waits[i] = w
        # Drop burn-in 2000 jobs
        steady = waits[2000:]
        sim_mean = float(np.mean(steady))
        theory = kingman_wq(rho, 1.0, 1.0, mean_s)
        sim_vs_exact[f"rho_{rho}"] = {
            "theory_wq_ms": round(theory, 2),
            "sim_wq_ms": round(sim_mean, 2),
            "sim_p95_ms": round(float(np.percentile(steady, 95)), 2),
            "rel_err": round(abs(sim_mean - theory) / theory, 4),
        }

    # Heavy-traffic tail explosion ratio: rho=0.95 vs rho=0.50 -> (0.95/0.05)/(0.5/0.5) = 19x!
    heavy_traffic_blowup = kingman_wq(0.95, 1.0, 1.0, mean_s) / kingman_wq(0.50, 1.0, 1.0, mean_s)

    # CTMC 4-state turn-taking generator Q: [SILENCE, USER, SYSTEM, OVERLAP] (rates in 1/s)
    Q = np.array([
        [-3.0,  1.8,  1.2,  0.0],
        [ 1.5, -2.5,  0.4,  0.6],
        [ 1.2,  0.3, -2.3,  0.8],
        [ 0.2,  3.5,  1.3, -5.0],
    ], dtype=np.float64)
    q_row_sum_err = float(np.max(np.abs(np.sum(Q, axis=1))))

    P_02 = _expm_taylor_ss(0.2 * Q)
    P_05 = _expm_taylor_ss(0.5 * Q)
    P_07 = _expm_taylor_ss(0.7 * Q)
    P_long = _expm_taylor_ss(25.0 * Q)

    prob_conserv_err = float(np.max(np.abs(np.sum(P_07, axis=1) - 1.0)))
    semigroup_err = float(np.max(np.abs(P_02 @ P_05 - P_07)))
    nonneg_min = float(np.min(P_07))

    # Exact stationary distribution pi^T Q = 0, sum(pi) = 1
    M_stat = np.vstack([Q.T[:-1], np.ones((1, 4))])
    rhs = np.array([0.0, 0.0, 0.0, 1.0])
    pi_stat = np.linalg.solve(M_stat, rhs)
    stat_resid_err = float(np.max(np.abs(pi_stat @ Q)))
    ergodic_conv_err = float(np.max(np.abs(P_long - pi_stat[None, :])))

    # Competing-risks pause hazard: user resume lambda_u = 1.2 /s, system takeover lambda_s = 2.8 /s
    lam_u, lam_s = 1.2, 2.8
    t_pause = 0.25  # 250 ms
    surv_250ms = math.exp(-(lam_u + lam_s) * t_pause)
    p_sys_win = lam_s / (lam_u + lam_s)
    # Verify exact integral int_0^inf lambda_s * exp(-(lam_u + lam_s) t) dt via dense grid
    t_grid = np.linspace(0.0, 10.0, 20001)
    p_sys_quad = float(np.trapezoid(lam_s * np.exp(-(lam_u + lam_s) * t_grid), t_grid))
    competing_risk_err = abs(p_sys_win - p_sys_quad)

    return {
        "section": "23.5",
        "mm1_wq_rho08_ms": round(wq_mm1, 4),
        "md1_wq_rho08_ms": round(wq_md1, 4),
        "heavy_traffic_095_over_050_x": round(heavy_traffic_blowup, 4),
        "lindley_sim": sim_vs_exact,
        "q_row_sum_err": q_row_sum_err,
        "prob_conserv_err": prob_conserv_err,
        "semigroup_err": semigroup_err,
        "min_transition_prob": round(nonneg_min, 6),
        "stationary_pi": [round(float(x), 6) for x in pi_stat],
        "stat_resid_err": stat_resid_err,
        "ergodic_conv_err": ergodic_conv_err,
        "surv_250ms": round(surv_250ms, 6),
        "p_sys_takeover": round(p_sys_win, 6),  # Eventual first exit, no time limit
        "p_sys_takeover_by_250ms": round(p_sys_win * (1.0 - surv_250ms), 6),
        "competing_risk_err": competing_risk_err,
    }


# ---------------------------------------------------------------------------
# §22.6: Second-Order Taylor Hessian Trace Quantization Bound & KKT Allocation
# ---------------------------------------------------------------------------
def sym_quant_sqnr_db(x: np.ndarray, bits: int = 4) -> float:
    """Full 2^B-level two's-complement uniform quantization SQNR (dB) with exact zero (Eq. 23-56)."""
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    amax = float(np.max(np.abs(x)))
    step = (2.0 * amax) / float((1 << bits) - 1)
    xq = np.clip(np.round(x / step), qmin, qmax) * step
    return 10.0 * math.log10(float(np.mean(x ** 2)) / max(float(np.mean((x - xq) ** 2)), 1e-15))


def sample_heavy_tail_activations(
    n_samples: int = 50000,
    outlier_prob: float = 0.02,
    outlier_scale: float = 7.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Shared deterministic finite-4th-moment heavy-tail Gaussian scale mixture generator.

    Models (1 - p) * N(0, 1) + p * N(0, outlier_scale^2), normalized to unit variance,
    so ALL moments (including 4th-moment kurtosis and 8th-moment sample kurtosis variance)
    are strictly finite and analytically tractable. Shared by verify_gate3.py and fig87.
    """
    rng = np.random.default_rng(seed)
    x_gauss = rng.normal(0.0, 1.0, size=n_samples)
    is_out = rng.random(n_samples) < outlier_prob
    x_heavy = np.where(
        is_out,
        rng.normal(0.0, outlier_scale, size=n_samples),
        rng.normal(0.0, 1.0, size=n_samples),
    )
    x_heavy = x_heavy / float(np.std(x_heavy))  # Exact unit variance

    kurt_theory = float(
        3.0
        * ((1.0 - outlier_prob) + outlier_prob * (outlier_scale ** 4))
        / (((1.0 - outlier_prob) + outlier_prob * (outlier_scale ** 2)) ** 2)
    )
    kurt_gauss = float(np.mean(x_gauss ** 4) / (np.var(x_gauss) ** 2))
    kurt_heavy = float(np.mean(x_heavy ** 4) / (np.var(x_heavy) ** 2))
    sqnr_gauss_4b = sym_quant_sqnr_db(x_gauss, 4)
    sqnr_heavy_4b = sym_quant_sqnr_db(x_heavy, 4)

    return {
        "x_gauss": x_gauss,
        "x_heavy": x_heavy,
        "outlier_prob": float(outlier_prob),
        "outlier_scale": float(outlier_scale),
        "kurtosis_heavy_theory": kurt_theory,
        "kurtosis_gauss": kurt_gauss,
        "kurtosis_heavy": kurt_heavy,
        "sqnr_4bit_gauss_db": sqnr_gauss_4b,
        "sqnr_4bit_heavy_db": sqnr_heavy_4b,
        "sqnr_4bit_drop_db": sqnr_gauss_4b - sqnr_heavy_4b,
    }


def verify_sec_22_6_hessian_quant_bound() -> dict[str, Any]:
    """Verify E[Delta L] = (Delta^2 / 24) Tr(H), outlier kurtosis inflation, and KKT optimal bits."""
    rng = np.random.default_rng(2026)

    # 1. Quadratic exact Hessian trace identity E[0.5 * dw^T H dw] = (Delta^2 / 24) * Tr(H)
    d = 12
    A = rng.normal(size=(d, d))
    H = A @ A.T + 0.5 * np.eye(d)
    tr_H = float(np.trace(H))
    Delta = 0.05
    n_mc = 20000
    dw = rng.uniform(-Delta / 2.0, Delta / 2.0, size=(n_mc, d))
    # Exact quadratic loss increment = 0.5 * sum_i (dw_i^T H dw_i)
    dl_samples = 0.5 * np.sum((dw @ H) * dw, axis=1)
    mc_mean_dl = float(np.mean(dl_samples))
    theory_dl = (Delta ** 2 / 24.0) * tr_H
    hessian_trace_rel_err = abs(mc_mean_dl - theory_dl) / theory_dl

    # 2. Outlier kurtosis dynamic-range inflation: Gaussian (kappa~3) vs finite-moment Gaussian scale mixture
    ht = sample_heavy_tail_activations(n_samples=50000, outlier_prob=0.02, outlier_scale=7.0, seed=2026)
    kurt_gauss = ht["kurtosis_gauss"]
    kurt_heavy = ht["kurtosis_heavy"]
    sqnr_gauss_4b = ht["sqnr_4bit_gauss_db"]
    sqnr_heavy_4b = ht["sqnr_4bit_heavy_db"]
    sqnr_drop_4b = ht["sqnr_4bit_drop_db"]

    # 3. Closed-form KKT optimal heterogeneous bit allocation across 3 subsystems:
    # [LLM Backbone, Audio Encoder, Vocoder Tail]
    # Parameter counts N_l (millions): [7000, 300, 40]
    # Sensitivity coeff c_l = Tr(H_l) * R_l^2 / 24
    N_l = np.array([7000.0, 300.0, 40.0], dtype=np.float64)
    # Per-parameter weighted sensitivity rho_l = c_l / N_l: vocoder tail 4096x more sensitive than LLM
    rho_l = np.array([1.0, 16.0, 4096.0], dtype=np.float64)
    c_l = rho_l * N_l
    N_tot = float(np.sum(N_l))
    B_bar = 6.0  # average 6.0 bits/param budget

    # Closed-form KKT solution: B_l* = B_bar + 0.5 * log2(rho_l / geom_mean_weighted(rho))
    log_geom_mean = float(np.sum((N_l / N_tot) * np.log2(rho_l)))
    B_opt = B_bar + 0.5 * (np.log2(rho_l) - log_geom_mean)

    # Verify budget constraint sum(N_l * B_l*) / N_tot == B_bar
    budget_err = abs(float(np.sum(N_l * B_opt) / N_tot) - B_bar)

    # Verify KKT stationarity: d/dB_l [c_l * 4^(-B_l)] / N_l = -ln(4) * rho_l * 4^(-B_l*) must be equal across all l!
    kkt_slopes = -math.log(4.0) * rho_l * (4.0 ** (-B_opt))
    kkt_stationarity_err = float(np.max(kkt_slopes) - np.min(kkt_slopes))

    loss_uniform = float(np.sum(c_l * (4.0 ** (-B_bar))))
    loss_kkt_opt = float(np.sum(c_l * (4.0 ** (-B_opt))))
    loss_reduction_x = loss_uniform / loss_kkt_opt

    # Report infeasible candidates for comparison, but exclude them from selection.
    budget_mbit = N_tot * B_bar
    candidates = []
    for bits in ((6, 6, 6), (6, 8, 12), (6, 8, 16)):
        storage = float(N_l @ bits)
        candidates.append({
            "bits": list(bits), "storage_mbit": storage, "feasible": storage <= budget_mbit,
            "proxy_loss": float(c_l @ np.power(0.25, bits)),
        })
    chosen = min((row for row in candidates if row["feasible"]), key=lambda row: row["proxy_loss"])

    # Four budget-feasible discrete tiers (with encoder >= 8-bit heavy-tail guardrail).
    # For intra-layer mixed [5.875, 8, 12] (7/8 of LLM at 6-bit + 1/8 at 5-bit),
    # 4^(-B) is strictly convex so the exact proxy loss uses the convex linear combination,
    # NOT 4^(-5.875).
    mixed_llm_loss = float(c_l[0] * ((7.0 / 8.0) * (4.0 ** -6) + (1.0 / 8.0) * (4.0 ** -5)))
    mixed_loss = mixed_llm_loss + float(c_l[1] * (4.0 ** -8) + c_l[2] * (4.0 ** -12))
    mixed_storage = float(N_l @ np.array([5.875, 8.0, 12.0]))
    feasible_discrete_tiers = [
        {
            "name": "intra_layer_mixed",
            "bits": [5.875, 8, 12],
            "storage_mbit": mixed_storage,
            "feasible": mixed_storage <= budget_mbit,
            "proxy_loss": round(mixed_loss, 4),
            "loss_reduction_x": round(loss_uniform / mixed_loss, 2),
        },
    ]
    for name, bits in (
        ("recommended_native", (5, 8, 16)),
        ("compact_integer", (5, 8, 12)),
        ("zero_custom_kernel", (4, 8, 16)),
    ):
        storage = float(N_l @ bits)
        p_loss = float(c_l @ np.power(0.25, bits))
        feasible_discrete_tiers.append({
            "name": name,
            "bits": list(bits),
            "storage_mbit": storage,
            "feasible": storage <= budget_mbit,
            "proxy_loss": round(p_loss, 4),
            "loss_reduction_x": round(loss_uniform / p_loss, 2),
        })
    loss_5_8_16 = float(c_l @ np.power(0.25, (5, 8, 16)))
    loss_5_16_16 = float(c_l @ np.power(0.25, (5, 16, 16)))
    enc16_extra_reduction_pct = round((loss_5_8_16 - loss_5_16_16) / loss_5_8_16 * 100.0, 2)
    enc16_extra_mbit = float(N_l @ (5, 16, 16)) - float(N_l @ (5, 8, 16))

    return {
        "section": "23.6",
        "budget_mbit": budget_mbit,
        "continuous_storage_mbit": float(N_l @ B_opt),
        "discrete_candidates": candidates,
        "best_feasible_listed_bits": chosen["bits"],
        "feasible_discrete_tiers": feasible_discrete_tiers,
        "enc16_vs_enc8_extra_reduction_pct": enc16_extra_reduction_pct,
        "enc16_vs_enc8_extra_mbit": enc16_extra_mbit,
        "theory_dl": round(theory_dl, 6),
        "mc_mean_dl": round(mc_mean_dl, 6),
        "hessian_trace_rel_err": round(hessian_trace_rel_err, 5),
        "kurtosis_gauss": round(kurt_gauss, 2),
        "kurtosis_heavy": round(kurt_heavy, 2),
        "kurtosis_heavy_theory": round(ht["kurtosis_heavy_theory"], 2),
        "sqnr_4bit_gauss_db": round(sqnr_gauss_4b, 2),
        "sqnr_4bit_heavy_db": round(sqnr_heavy_4b, 2),
        "sqnr_4bit_drop_db": round(sqnr_drop_4b, 2),
        "kkt_optimal_bits": [round(float(b), 4) for b in B_opt],
        "kkt_budget_err": budget_err,
        "kkt_stationarity_err": kkt_stationarity_err,
        "loss_uniform_6b": round(loss_uniform, 4),
        "loss_kkt_opt": round(loss_kkt_opt, 4),
        "kkt_loss_reduction_x": round(loss_reduction_x, 2),
    }


def _assert_21_1(s1: dict[str, Any]) -> None:
    assert s1["skew_k1_k3_variances"][0] < s1["skew_k1_k3_variances"][1]
    assert abs(s1["binary_cubic_soft_grad"] - 0.25) < 1e-7
    assert abs(s1["binary_cubic_st_grad"] - 0.375) < 1e-7
    assert s1["baseline_bias_err"] < 1e-14
    assert s1["pg_var_bopt"] <= s1["pg_var_bmean"] < s1["pg_var_b0"]
    assert s1["dpo_partition_cancel_err"] < 1e-13
    assert s1["dpo_grad_err"] < 1e-9 and s1["simpo_grad_err"] < 1e-9
    assert s1["k3_unbiased_err"] < 1e-14 and s1["k3_min_val"] >= 0.0 and s1["k3_var"] < s1["k1_var"]
    assert s1["grpo_adv_sum_err"] < 1e-12 and s1["grpo_tie_max_abs"] == 0.0
    assert s1["gspo_linear_var_reduction_x"] > 50.0
    assert s1["diffro_grad_err"] < 1e-9
    assert s1["diffro_temp_vars"]["T_0.2"] > s1["diffro_temp_vars"]["T_1.0"] > s1["diffro_temp_vars"]["T_2.0"]


def _assert_21_2(s2: dict[str, Any]) -> None:
    assert abs(s2["one_position_prediction_kl"] - 0.5 * math.log(4 / 3)) < 1e-12
    assert s2["idempotency_err"] < 1e-15
    assert s2["expm_match_err"] < 1e-13 and s2["row_sum_err"] < 1e-15
    assert s2["discrete_to_cont_elbo_err"] < 2e-3
    assert s2["vrpo_linear_var"] < 1e-28
    assert s2["vrpo_var_reduction_x"] > 100.0


def _assert_21_3(s3: dict[str, Any]) -> None:
    assert s3["infonce_bound_k4"] < s3["infonce_bound_k16"] < s3["infonce_bound_k64"] < s3["true_mi_nats"]
    assert s3["indep_variable_score_bound"] < 0
    assert s3["indep_mi_bound_err"] < 1e-14
    assert s3["fad_diag_err"] < 1e-12 and s3["fad_symmetry_err"] < 1e-12 and s3["fad_identity_err"] < 1e-12
    assert s3["rankdef_psd_fad"] >= 0.0 and math.isfinite(s3["rankdef_psd_fad"])


def _assert_21_4(s4: dict[str, Any]) -> None:
    assert s4["norm_only_direction_error"] == 2.0
    assert s4["doa_err_deg"] < 1e-11
    assert s4["free_field_diffuseness"] < 1e-11
    assert abs(s4["isotropic_diffuseness"] - 1.0) < 1e-11
    assert s4["so3_orth_err"] < 1e-14 and abs(s4["so3_det"] - 1.0) < 1e-12
    assert s4["wigner_d1_equivariance_err"] < 1e-14
    assert s4["intensity_rotation_err"] < 1e-14 and s4["intensity_norm_preserve_err"] < 1e-14
    assert s4["mono_downmix_intensity_norm"] == 0.0


def _assert_21_5(s5: dict[str, Any]) -> None:
    assert abs(s5["mm1_wq_rho08_ms"] - 80.0) < 1e-9
    assert abs(s5["md1_wq_rho08_ms"] - 40.0) < 1e-9
    assert abs(s5["heavy_traffic_095_over_050_x"] - 19.0) < 1e-9
    assert s5["lindley_sim"]["rho_0.5"]["rel_err"] < 0.08
    assert s5["q_row_sum_err"] < 1e-15 and s5["prob_conserv_err"] < 1e-13
    assert s5["semigroup_err"] < 1e-13 and s5["min_transition_prob"] >= 0.0
    assert s5["stat_resid_err"] < 1e-14 and s5["ergodic_conv_err"] < 1e-10
    assert s5["p_sys_takeover_by_250ms"] == 0.442484 and s5["p_sys_takeover"] == 0.7
    assert s5["competing_risk_err"] < 1e-5


def _assert_21_6(s6: dict[str, Any]) -> None:
    assert s6["best_feasible_listed_bits"] == [6, 6, 6]
    assert [row["storage_mbit"] for row in s6["discrete_candidates"]] == [44040, 44880, 45040]
    tiers = {row["name"]: row for row in s6["feasible_discrete_tiers"]}
    assert all(row["feasible"] for row in tiers.values())
    assert tiers["intra_layer_mixed"]["bits"] == [5.875, 8, 12]
    assert tiers["intra_layer_mixed"]["storage_mbit"] == 44005.0
    assert tiers["intra_layer_mixed"]["proxy_loss"] == 2.4329
    assert tiers["intra_layer_mixed"]["loss_reduction_x"] == 17.63
    assert tiers["recommended_native"]["proxy_loss"] == 6.9092
    assert tiers["recommended_native"]["loss_reduction_x"] == 6.21
    assert tiers["compact_integer"]["proxy_loss"] == 6.9189
    assert tiers["compact_integer"]["loss_reduction_x"] == 6.2
    assert tiers["zero_custom_kernel"]["proxy_loss"] == 27.417
    assert tiers["zero_custom_kernel"]["loss_reduction_x"] == 1.56
    assert s6["enc16_vs_enc8_extra_reduction_pct"] == 1.06
    assert s6["enc16_vs_enc8_extra_mbit"] == 2400.0
    assert s6["hessian_trace_rel_err"] < 0.02
    assert s6["kurtosis_heavy"] > s6["kurtosis_gauss"] * 3.0
    assert s6["sqnr_4bit_gauss_db"] > s6["sqnr_4bit_heavy_db"] + 6.0
    assert s6["kkt_budget_err"] < 1e-13 and s6["kkt_stationarity_err"] < 1e-13
    assert s6["kkt_loss_reduction_x"] > 10.0


def _make_section_runner(
    sec_id: str,
    verify_fn: Callable[[], dict[str, Any]],
    assert_fn: Callable[[dict[str, Any]], None],
) -> Callable[..., dict[str, Any]]:
    def _runner(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
        res = verify_fn()
        assert_fn(res)
        if trace:
            for idx, (k, v) in enumerate(res.items(), start=1):
                print(format_trace_step(idx, k, v))
            msg = f"§{sec_id} proof assertions verified: PASS" if lang == "en" else f"§{sec_id} 定理数值断言核验: PASS"
            print(format_trace_step(len(res) + 1, "Assert" if lang == "en" else "断言", msg))
        return res

    return _runner


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="23.1", tier=2, aliases=("E23-01", "P23-01", "22.1", "E22-01", "P22-01", "21.1", "P21-01", "E21-01"),
        title_zh="音频强化学习、DPO/SimPO、k3 KL、GRPO/GSPO 与 DiffRO 雅可比核验",
        title_en="Audio RL, DPO/SimPO Partition Cancel, k3 KL, GRPO/GSPO & DiffRO Jacobian",
        equations=("Eq. 23-1..23-14",), epistemic="exact", section="§23.1",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.1", verify_sec_22_1_rl_preference_diffro, _assert_21_1),
    ),
    ExerciseSpec(
        id="23.2", tier=3, aliases=("E23-02", "P23-02", "22.2", "E22-02", "P22-02", "21.2", "P21-02", "E21-02"),
        title_zh="吸收态掩码连续时间离散扩散 ELBO 与 VRPO 对偶采样方差缩减",
        title_en="Absorbing-Mask CTMC Discrete Diffusion ELBO and VRPO Antithetic Variance Reduction",
        equations=("Eq. 23-15..23-23",), epistemic="exact", section="§23.2",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.2", verify_sec_22_2_discrete_diffusion_elbo_vrpo, _assert_21_2),
    ),
    ExerciseSpec(
        id="23.3", tier=2, aliases=("E23-03", "P23-03", "22.3", "E22-03", "P22-03", "21.3", "P21-03", "E21-03"),
        title_zh="InfoNCE 互信息下界与秩亏 PSD 安全 Fréchet 音频距离（FAD）",
        title_en="InfoNCE Mutual-Information Lower Bound and PSD-Safe Rank-Deficient FAD",
        equations=("Eq. 23-24..23-34",), epistemic="exact", section="§23.3",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.3", verify_sec_22_3_infonce_mi_and_psd_fad, _assert_21_3),
    ),
    ExerciseSpec(
        id="23.4", tier=3, aliases=("E23-04", "P23-04", "22.4", "E22-04", "P22-04", "21.4", "P21-04", "E21-04"),
        title_zh="一阶全景声（FOA）有功声强 DOA、扩散度与 SO(3) Wigner-D 等变性",
        title_en="FOA Active Intensity DOA, Diffuseness and SO(3) Wigner-D Equivariance",
        equations=("Eq. 23-35..23-44",), epistemic="exact", section="§23.4",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.4", verify_sec_22_4_foa_intensity_and_so3, _assert_21_4),
    ),
    ExerciseSpec(
        id="23.5", tier=4, aliases=("E23-05", "P23-05", "22.5", "E22-05", "P22-05", "21.5", "P21-05", "E21-05"),
        title_zh="G/G/1 Kingman 排队尾延迟与 CTMC 轮次交替 Kolmogorov 方程",
        title_en="G/G/1 Kingman Tail Latency and CTMC Turn-Taking Kolmogorov Equation",
        equations=("Eq. 23-45..23-52",), epistemic="exact", section="§23.5",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.5", verify_sec_22_5_kingman_gg1_and_ctmc_turn, _assert_21_5),
    ),
    ExerciseSpec(
        id="23.6", tier=4, aliases=("E23-06", "P23-06", "22.6", "E22-06", "P22-06", "21.6", "P21-06", "E21-06"),
        title_zh="二阶泰勒海森迹量化扰动界、离群峰度坍塌与 KKT 最优位宽分配",
        title_en="Second-Order Taylor Hessian Trace Quantization Bound and KKT Bit Allocation",
        equations=("Eq. 23-53..23-60",), epistemic="exact", section="§23.6",
        kernel="appendix_c/verify_gate3.py",
        fn=_make_section_runner("23.6", verify_sec_22_6_hessian_quant_bound, _assert_21_6),
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="appendix_c",
        title_zh="附录 C · 关卡 3 进阶数学定理零 GPU 高精度核验套件（§23.1–§23.6）",
        title_en="Appendix C: Gate-3 Advanced Mathematics Proof Verifiers (§23.1–§23.6)",
        specs=EXERCISE_SPECS,
    )


def verify_all() -> dict[str, Any]:
    """Run and assert all 6 Gate-3 proof verifiers (§23.1-§23.6)."""
    t0 = time.perf_counter()
    s1 = verify_sec_22_1_rl_preference_diffro()
    s2 = verify_sec_22_2_discrete_diffusion_elbo_vrpo()
    s3 = verify_sec_22_3_infonce_mi_and_psd_fad()
    s4 = verify_sec_22_4_foa_intensity_and_so3()
    s5 = verify_sec_22_5_kingman_gg1_and_ctmc_turn()
    s6 = verify_sec_22_6_hessian_quant_bound()

    _assert_21_1(s1)
    _assert_21_2(s2)
    _assert_21_3(s3)
    _assert_21_4(s4)
    _assert_21_5(s5)
    _assert_21_6(s6)

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 4),
        "sections": {
            "23.1": s1,
            "23.2": s2,
            "23.3": s3,
            "23.4": s4,
            "23.5": s5,
            "23.6": s6,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)



# Backward-compatible aliases (ISS-P2-03: legacy §21 -> current §22)
verify_sec_21_1_rl_preference_diffro = verify_sec_22_1_rl_preference_diffro
verify_sec_21_2_discrete_diffusion_elbo_vrpo = verify_sec_22_2_discrete_diffusion_elbo_vrpo
verify_sec_21_3_infonce_mi_and_psd_fad = verify_sec_22_3_infonce_mi_and_psd_fad
verify_sec_21_4_foa_intensity_and_so3 = verify_sec_22_4_foa_intensity_and_so3
verify_sec_21_5_kingman_gg1_and_ctmc_turn = verify_sec_22_5_kingman_gg1_and_ctmc_turn
verify_sec_21_6_hessian_quant_bound = verify_sec_22_6_hessian_quant_bound


# Forward-aligned §23 aliases for Option C (26-chapter layout: Appendix C = 23)
verify_sec_23_1_rl_preference_diffro = verify_sec_22_1_rl_preference_diffro
verify_sec_23_2_discrete_diffusion_elbo_vrpo = verify_sec_22_2_discrete_diffusion_elbo_vrpo
verify_sec_23_3_infonce_mi_and_psd_fad = verify_sec_22_3_infonce_mi_and_psd_fad
verify_sec_23_4_foa_intensity_and_so3 = verify_sec_22_4_foa_intensity_and_so3
verify_sec_23_5_kingman_gg1_and_ctmc_turn = verify_sec_22_5_kingman_gg1_and_ctmc_turn
verify_sec_23_6_hessian_quant_bound = verify_sec_22_6_hessian_quant_bound

__all__ = [
    "EXERCISE_SPECS",
    "verify_all",
    "main",
    "sym_quant_sqnr_db",
    "sample_heavy_tail_activations",
    "verify_sec_22_1_rl_preference_diffro",
    "verify_sec_22_2_discrete_diffusion_elbo_vrpo",
    "verify_sec_22_3_infonce_mi_and_psd_fad",
    "verify_sec_22_4_foa_intensity_and_so3",
    "verify_sec_22_5_kingman_gg1_and_ctmc_turn",
    "verify_sec_22_6_hessian_quant_bound",
    "verify_sec_21_1_rl_preference_diffro",
    "verify_sec_21_2_discrete_diffusion_elbo_vrpo",
    "verify_sec_21_3_infonce_mi_and_psd_fad",
    "verify_sec_21_4_foa_intensity_and_so3",
    "verify_sec_21_5_kingman_gg1_and_ctmc_turn",
    "verify_sec_21_6_hessian_quant_bound",
]

if __name__ == "__main__":
    raise SystemExit(main())
