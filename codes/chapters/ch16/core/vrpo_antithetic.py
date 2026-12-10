"""Chapter 16 VRPO (Variance-Reduced Preference Optimization) for discrete diffusion ELBOs.

Textbook anchors:
    - Chapter 16 §16.4.1: Nonlinear Jensen bias in DPO-ELBO, exact analytical policy gradients,
                          optimal n_mask=1 budget allocation & antithetic (tau, 1-tau) pairing
                          — Eq. (16-18)–(16-23)

Epistemic classification:
    - [Exact Algorithm] `vrpo_elbo_dpo_loss_and_grad`
    - [Mechanistic Toy] `vrpo_variance_reduction_audit`
"""
from __future__ import annotations

import math

import numpy as np

from .absorbing_mdlm_block import absorbing_mask_schedule

__all__ = [
    "vrpo_elbo_dpo_loss_and_grad",
    "vrpo_variance_reduction_audit",
]


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax along the last (vocab) axis: (..., V) -> (..., V)."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _sigmoid(x: float) -> float:
    """Overflow-safe scalar logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def vrpo_elbo_dpo_loss_and_grad(
    theta_logits_w: np.ndarray,
    theta_logits_l: np.ndarray,
    ref_logits_w: np.ndarray,
    ref_logits_l: np.ndarray,
    targets_w: np.ndarray,
    targets_l: np.ndarray,
    taus: np.ndarray,
    mask_w: np.ndarray,
    mask_l: np.ndarray,
    *,
    beta: float = 0.1,
    schedule: str = "linear",
) -> dict[str, float | np.ndarray]:
    """[Exact Algorithm] Discrete-diffusion DPO-ELBO loss & exact analytical policy gradients.

    Anchors: Chapter 16 §16.4.1, Eq. (16-19)–(16-21).

    Parameters
    ----------
    theta_logits_w, ref_logits_w : (N_mc, L, V)
        Policy and reference denoiser logits for preferred response y_w across N_mc MC masks.
    theta_logits_l, ref_logits_l : (N_mc, L, V)
        Policy and reference denoiser logits for dispreferred response y_l.
    targets_w, targets_l : (L,) int
        Ground-truth token IDs for y_w and y_l.
    taus : (N_mc,) float in (0, 1]
        Diffusion timesteps for each MC realization.
    mask_w, mask_l : (N_mc, L) bool
        Indicator I[y_{tau,i} == [MASK]] for each MC realization.
    """
    tw = np.asarray(theta_logits_w, dtype=np.float64)  # (N_mc, L, V)
    tl = np.asarray(theta_logits_l, dtype=np.float64)  # (N_mc, L, V)
    rw = np.asarray(ref_logits_w, dtype=np.float64)    # (N_mc, L, V)
    rl = np.asarray(ref_logits_l, dtype=np.float64)    # (N_mc, L, V)
    yw = np.asarray(targets_w, dtype=np.int64)         # (L,)
    yl = np.asarray(targets_l, dtype=np.int64)         # (L,)
    tau_arr = np.asarray(taus, dtype=np.float64)       # (N_mc,)
    mw = np.asarray(mask_w, dtype=np.float64)          # (N_mc, L)
    ml = np.asarray(mask_l, dtype=np.float64)          # (N_mc, L)

    n_mc, seq_len, vocab = tw.shape
    if tl.shape != tw.shape or rw.shape != tw.shape or rl.shape != tw.shape:
        raise ValueError("all logit tensors must share shape (N_mc, L, V)")
    if mw.shape != (n_mc, seq_len) or ml.shape != (n_mc, seq_len) or tau_arr.shape != (n_mc,):
        raise ValueError("mask shapes must be (N_mc, L) and taus must be (N_mc,)")

    w_tau = np.asarray(absorbing_mask_schedule(tau_arr, schedule=schedule)["elbo_weight"], dtype=np.float64)  # (N_mc,)

    lsm_tw = _log_softmax(tw)  # (N_mc, L, V)
    lsm_tl = _log_softmax(tl)  # (N_mc, L, V)
    lsm_rw = _log_softmax(rw)  # (N_mc, L, V)
    lsm_rl = _log_softmax(rl)  # (N_mc, L, V)

    idx_l = np.arange(seq_len)  # (L,)
    # Per-sample MC ELBO estimate B_hat = w(tau) * sum_i I[mask] * log p(y_i | x_tau) (Eq. 16-19)
    lp_tw = lsm_tw[:, idx_l, yw]  # (N_mc, L)
    lp_tl = lsm_tl[:, idx_l, yl]  # (N_mc, L)
    lp_rw = lsm_rw[:, idx_l, yw]  # (N_mc, L)
    lp_rl = lsm_rl[:, idx_l, yl]  # (N_mc, L)

    elbo_tw_samples = w_tau * np.sum(mw * lp_tw, axis=-1)  # (N_mc,)
    elbo_tl_samples = w_tau * np.sum(ml * lp_tl, axis=-1)  # (N_mc,)
    elbo_rw_samples = w_tau * np.sum(mw * lp_rw, axis=-1)  # (N_mc,)
    elbo_rl_samples = w_tau * np.sum(ml * lp_rl, axis=-1)  # (N_mc,)

    b_tw = float(np.mean(elbo_tw_samples))
    b_tl = float(np.mean(elbo_tl_samples))
    b_rw = float(np.mean(elbo_rw_samples))
    b_rl = float(np.mean(elbo_rl_samples))

    margin = (b_tw - b_rw) - (b_tl - b_rl)
    z_val = beta * margin
    # Why: logaddexp(0, -z) computes -log(sigmoid(z)) cleanly without overflow for negative z.
    loss = float(np.logaddexp(0.0, -z_val))
    sig_neg = _sigmoid(-z_val)  # 1 - sigma(z)

    # Exact analytical policy-logit gradients (Eq. 16-21):
    # dL / d(b_tw) = -beta * (1 - sigma(z)), dL / d(b_tl) = +beta * (1 - sigma(z))
    # d(log_softmax(u)[y]) / du_v = I[v == y] - softmax(u)[v]
    probs_tw = np.exp(lsm_tw)  # (N_mc, L, V)
    probs_tl = np.exp(lsm_tl)  # (N_mc, L, V)

    one_hot_w = np.zeros_like(probs_tw)
    one_hot_w[:, idx_l, yw] = 1.0
    one_hot_l = np.zeros_like(probs_tl)
    one_hot_l[:, idx_l, yl] = 1.0

    coeff_w = (-beta * sig_neg / n_mc) * (w_tau[:, None] * mw)[:, :, None]  # (N_mc, L, 1)
    coeff_l = (+beta * sig_neg / n_mc) * (w_tau[:, None] * ml)[:, :, None]  # (N_mc, L, 1)

    grad_tw = coeff_w * (one_hot_w - probs_tw)  # (N_mc, L, V)
    grad_tl = coeff_l * (one_hot_l - probs_tl)  # (N_mc, L, V)

    return {
        "loss": loss,
        "elbo_theta_w": b_tw,
        "elbo_theta_l": b_tl,
        "elbo_ref_w": b_rw,
        "elbo_ref_l": b_rl,
        "elbo_margin": margin,
        "grad_theta_w": grad_tw,
        "grad_theta_l": grad_tl,
    }


def vrpo_variance_reduction_audit(
    seq_len: int = 16,
    vocab_size: int = 8,
    budget_n: int = 8,
    beta: float = 0.25,
    n_trials: int = 240,
    seed: int = 1513,
) -> dict[str, float]:
    """[Mechanistic Toy] Empirically verify VRPO (DIFFA-2, 2601.23161) variance & Jensen-bias cut.

    Anchors: Chapter 16 §16.4.1, Eq. (16-18), Eq. (16-22)–(16-23).
    Under fixed forward-pass budget N = n_tau * n_mask = budget_n, compares:
      1. Naive allocation: (n_tau = 1, n_mask = budget_n)
      2. Optimal VRPO allocation: (n_tau = budget_n, n_mask = 1)
      3. VRPO Optimal + Antithetic Sampling: pair (tau_k, 1 + eps - tau_k) & (u_k, 1 - u_k)
    """
    if budget_n < 2 or budget_n % 2 != 0:
        raise ValueError("budget_n must be an even integer >= 2 for antithetic pairing")

    rng_setup = np.random.default_rng(seed)
    # Position-dependent log-likelihood gap between policy and ref (stronger advantage at low tau)
    pos_w = rng_setup.uniform(0.08, 0.22, size=seq_len)   # (L,)
    pos_l = rng_setup.uniform(-0.18, -0.04, size=seq_len)  # (L,)

    def _mc_margin(taus: np.ndarray, masks_w: np.ndarray, masks_l: np.ndarray) -> float:
        context_vis = (1.0 - taus)[:, None]  # (N_mc, 1)
        delta_w_tok = pos_w[None, :] * (0.35 + 1.3 * context_vis)  # (N_mc, L)
        delta_l_tok = pos_l[None, :] * (0.35 + 1.3 * context_vis)  # (N_mc, L)
        w_tau = 1.0 / taus  # (N_mc,) linear-schedule weight
        r_w = w_tau * np.sum(masks_w * delta_w_tok, axis=-1)  # (N_mc,)
        r_l = w_tau * np.sum(masks_l * delta_l_tok, axis=-1)  # (N_mc,)
        return float(np.mean(r_w - r_l))

    exact_margin = float(np.sum(pos_w - pos_l)) * (0.35 + 1.3 * 0.5)
    exact_loss = float(np.logaddexp(0.0, -beta * exact_margin))

    rng = np.random.default_rng(seed + 100)
    margins_naive = np.empty(n_trials, dtype=np.float64)  # (R,)
    margins_opt = np.empty(n_trials, dtype=np.float64)    # (R,)
    margins_anti = np.empty(n_trials, dtype=np.float64)   # (R,)

    # Why: truncate tau >= 0.02 to avoid singular 1/tau variance blowup (standard in MDM training),
    # and evaluate exact_margin on the identical support [eps_tau, 1.0] for true Jensen-bias check.
    eps_tau = 0.02
    mean_vis = 1.0 - 0.5 * (eps_tau + 1.0)
    exact_margin = float(np.sum(pos_w - pos_l)) * (0.35 + 1.3 * mean_vis)
    exact_loss = float(np.logaddexp(0.0, -beta * exact_margin))

    half_n = budget_n // 2
    for tr in range(n_trials):
        # 1. Naive: n_tau = 1, n_mask = budget_n
        t1 = rng.uniform(eps_tau, 1.0)
        taus_1 = np.full(budget_n, t1, dtype=np.float64)
        mw_1 = rng.random((budget_n, seq_len)) < taus_1[:, None]
        ml_1 = rng.random((budget_n, seq_len)) < taus_1[:, None]
        margins_naive[tr] = _mc_margin(taus_1, mw_1, ml_1)

        # 2. Optimal VRPO allocation: n_tau = budget_n, n_mask = 1 (Eq. 16-22)
        taus_opt = rng.uniform(eps_tau, 1.0, size=budget_n)
        mw_opt = rng.random((budget_n, seq_len)) < taus_opt[:, None]
        ml_opt = rng.random((budget_n, seq_len)) < taus_opt[:, None]
        margins_opt[tr] = _mc_margin(taus_opt, mw_opt, ml_opt)

        # 3. VRPO Optimal + Antithetic Pairing: symmetric (tau, 1+eps-tau) & (u, 1-u) (Eq. 16-23)
        t_half = rng.uniform(eps_tau, 1.0, size=half_n)
        t_pair = (1.0 + eps_tau) - t_half
        taus_anti = np.concatenate([t_half, t_pair], axis=0)
        u_w = rng.random((half_n, seq_len))
        u_l = rng.random((half_n, seq_len))
        mw_anti = np.concatenate([u_w < t_half[:, None], (1.0 - u_w) < t_pair[:, None]], axis=0)
        ml_anti = np.concatenate([u_l < t_half[:, None], (1.0 - u_l) < t_pair[:, None]], axis=0)
        margins_anti[tr] = _mc_margin(taus_anti, mw_anti, ml_anti)

    def _stats(arr: np.ndarray) -> tuple[float, float]:
        losses = np.logaddexp(0.0, -beta * arr)
        return float(np.var(arr)), abs(float(np.mean(losses)) - exact_loss)

    var_naive, bias_naive = _stats(margins_naive)
    var_opt, bias_opt = _stats(margins_opt)
    var_anti, bias_anti = _stats(margins_anti)

    # Measure direct single-pair antithetic correlation rho < 0
    t_h = rng.uniform(eps_tau, 1.0, size=400)
    t_p = (1.0 + eps_tau) - t_h
    uw = rng.random((400, seq_len))
    ul = rng.random((400, seq_len))
    m_pos = np.array([
        _mc_margin(np.array([t_h[k]]), (uw[k:k + 1] < t_h[k]), (ul[k:k + 1] < t_h[k]))
        for k in range(400)
    ])
    m_neg = np.array([
        _mc_margin(np.array([t_p[k]]), ((1.0 - uw[k:k + 1]) < t_p[k]), ((1.0 - ul[k:k + 1]) < t_p[k]))
        for k in range(400)
    ])
    anti_corr = float(np.corrcoef(m_pos, m_neg)[0, 1])

    return {
        "exact_margin": exact_margin,
        "exact_dpo_loss": exact_loss,
        "var_naive_1x8": var_naive,
        "var_optimal_8x1": var_opt,
        "var_vrpo_antithetic": var_anti,
        "var_reduction_opt_vs_naive": var_naive / max(var_opt, 1e-12),
        "var_reduction_anti_vs_naive": var_naive / max(var_anti, 1e-12),
        "var_reduction_anti_vs_opt": var_opt / max(var_anti, 1e-12),
        "antithetic_pair_corr": anti_corr,
        "jensen_bias_naive": bias_naive,
        "jensen_bias_opt": bias_opt,
        "jensen_bias_anti": bias_anti,
    }
