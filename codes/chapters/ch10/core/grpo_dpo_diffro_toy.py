"""Pure-NumPy zero-GPU Audio RL & Preference Optimization core (Ch. 10).

Textbook anchors: Chapter 10 (§10.3.1–§10.3.2, §10.4.1–§10.4.3, §10.5.1–§10.5.2),
Equations (10-9)–(10-23).

Epistemic scope:
  - [Exact Algorithm]: DPO loss/gradient & duration bias (Eq. 10-9, 10-10), SimPO length-normalized
    margin (Eq. 10-11), KTO prospect-theory unpaired optimization (Eq. 10-12), GRPO group advantage
    & Schulman k3 KL & zero-variance tie collapse (Eq. 10-13..10-15), GSPO length-normalized sequence
    importance ratio (Eq. 10-17, 10-18), DiffRO Straight-Through Gumbel-Softmax Jacobian (Eq. 10-19,
    10-20), DuplexPO FCDR critical-window masked gradient (Eq. 10-21, 10-22), and MGRD acoustic-grounded
    rejection filter & composite RLVR separation (Eq. 10-23).
  - [Mechanistic Toy]: Monte Carlo sparse MoE expert-routing jitter comparison (`simulate_moe_routing_jitter_compare`).
  - [Stylized Model]: Phenomenological 2D clarity/drawl Goodhart reward-hacking curve (`audio_reward_hacking_sim`,
    Eq. 10-16) and exponential Pareto trajectory (`duplexpo_pareto_sim`) — pedagogical illustrations of
    empirical curves, not first-principles acoustic simulators.
"""
from __future__ import annotations

import math

import numpy as np


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


def _softplus(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.maximum(arr, 0.0) + np.log1p(np.exp(-np.abs(arr)))


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_log_softmax(logits, axis=axis))


# ---------------------------------------------------------------------------
# 1. Offline Preference Optimization: DPO, SimPO, KTO
# ---------------------------------------------------------------------------


def dpo_loss_and_grad(
    logp_w: np.ndarray | float,
    logp_l: np.ndarray | float,
    ref_logp_w: np.ndarray | float,
    ref_logp_l: np.ndarray | float,
    beta: float = 0.1,
) -> dict:
    """[Exact Algorithm] Direct Preference Optimization (DPO) loss, implicit rewards & gradients (Ch. 10 §10.3.1, Eq. 10-9–10-10)."""
    lw = np.asarray(logp_w, dtype=np.float64)
    ll = np.asarray(logp_l, dtype=np.float64)
    rw = np.asarray(ref_logp_w, dtype=np.float64)
    rl = np.asarray(ref_logp_l, dtype=np.float64)

    r_hat_w = beta * (lw - rw)
    r_hat_l = beta * (ll - rl)
    margin = r_hat_w - r_hat_l
    per_sample_loss = _softplus(-margin)
    loss = float(np.mean(per_sample_loss))

    n = float(per_sample_loss.size)
    weight = _sigmoid(-margin)
    grad_logp_w = (-beta * weight) / n
    grad_logp_l = (beta * weight) / n

    return {
        "loss": loss,
        "per_sample_loss": per_sample_loss,
        "margin": margin,
        "implicit_r_w": r_hat_w,
        "implicit_r_l": r_hat_l,
        "grad_weight": weight,
        "grad_logp_w": grad_logp_w,
        "grad_logp_l": grad_logp_l,
        "pref_accuracy": float(np.mean(margin > 0.0)),
    }


def dpo_duration_bias_demo(
    avg_logp_w: float = -1.10,
    avg_logp_l: float = -1.35,
    len_w: int = 160,
    len_l: int = 80,
    ref_avg_logp_w: float = -1.15,
    ref_avg_logp_l: float = -1.40,
    beta_dpo: float = 0.1,
    beta_simpo: float = 2.0,
    gamma_simpo: float = 0.3,
) -> dict:
    """[Exact Algorithm] Unnormalized sequence-sum log-prob vs. length-normalized SimPO on mismatched durations (Ch. 10 §10.3.1, Eq. 10-9–10-11).

    When an expressive winning utterance y_w is 2x longer than a rushed losing utterance y_l,
    raw log-likelihood sum_t log pi(y_t) favors the shorter sequence even though y_w has higher
    per-token likelihood (-1.10 > -1.35). DPO depends on the reference gap; SimPO eliminates
    duration scale bias by normalizing by |y|.
    """
    logp_w = avg_logp_w * float(len_w)
    logp_l = avg_logp_l * float(len_l)
    ref_w = ref_avg_logp_w * float(len_w)
    ref_l = ref_avg_logp_l * float(len_l)

    # Unnormalized raw log-likelihood gap (negative despite better per-token quality!)
    raw_seq_gap = logp_w - logp_l
    # Shifted reference uses -1.02 and -1.42 per token.
    # compute both matched-ref and mismatched-ref DPO margins
    dpo_matched = dpo_loss_and_grad(logp_w, logp_l, ref_w, ref_l, beta=beta_dpo)
    dpo_length_skew = dpo_loss_and_grad(logp_w, logp_l, -1.02 * len_w, -1.42 * len_l, beta=beta_dpo)
    simpo_res = simpo_loss_and_grad(logp_w, logp_l, len_w, len_l, beta=beta_simpo, gamma=gamma_simpo)

    return {
        "raw_seq_logp_w": logp_w,
        "raw_seq_logp_l": logp_l,
        "raw_seq_gap": raw_seq_gap,
        "dpo_matched_margin": float(dpo_matched["margin"]),
        "dpo_skewed_margin": float(dpo_length_skew["margin"]),
        "dpo_skewed_grad_w": float(dpo_length_skew["grad_logp_w"]),
        "dpo_skewed_grad_l": float(dpo_length_skew["grad_logp_l"]),
        "dpo_skewed_loss": float(dpo_length_skew["loss"]),
        "simpo_margin": float(simpo_res["margin"]),
        "simpo_loss": float(simpo_res["loss"]),
    }


def simpo_loss_and_grad(
    logp_w: np.ndarray | float,
    logp_l: np.ndarray | float,
    len_w: np.ndarray | int | float,
    len_l: np.ndarray | int | float,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> dict:
    """[Exact Algorithm] Simple Preference Optimization (SimPO, arXiv:2405.14734) loss & gradients (Ch. 10 §10.3.2, Eq. 10-11).

    Reference-free, length-normalized margin:
        Delta_SimPO = (beta / |y_w|) * log pi(y_w|x) - (beta / |y_l|) * log pi(y_l|x) - gamma
    (Note: distinct from SimPOTrans arXiv:2610.35042, which is RL for simultaneous translation.)
    """
    lw = np.asarray(logp_w, dtype=np.float64)
    ll = np.asarray(logp_l, dtype=np.float64)
    nw = np.asarray(len_w, dtype=np.float64)
    nl = np.asarray(len_l, dtype=np.float64)
    if np.any(nw <= 0.0) or np.any(nl <= 0.0):
        raise ValueError("Sequence lengths must be strictly positive.")

    r_w = beta * (lw / nw)
    r_l = beta * (ll / nl)
    margin = r_w - r_l - float(gamma)
    per_sample_loss = _softplus(-margin)
    loss = float(np.mean(per_sample_loss))

    n = float(per_sample_loss.size)
    weight = _sigmoid(-margin)
    grad_logp_w = (-beta / nw) * weight / n
    grad_logp_l = (beta / nl) * weight / n

    return {
        "loss": loss,
        "margin": margin,
        "norm_r_w": r_w,
        "norm_r_l": r_l,
        "grad_logp_w": grad_logp_w,
        "grad_logp_l": grad_logp_l,
        "pref_accuracy": float(np.mean(margin > 0.0)),
    }


def kto_loss_and_grad(
    logp: np.ndarray,
    ref_logp: np.ndarray,
    is_desirable: np.ndarray,
    beta: float = 0.1,
    lambda_d: float = 1.0,
    lambda_u: float = 1.33,
    z_ref: float | None = None,
) -> dict:
    """[Exact Algorithm] Kahneman-Tversky Optimization (KTO, arXiv:2402.01306) for unpaired feedback (Ch. 10 §10.3.2, Eq. 10-12).

    Uses prospect-theory asymmetric weights (lambda_u > lambda_d for loss aversion) with
    stop-gradient KL reference point z_0 = max(0, mean(logp - ref_logp)) unless provided.
    """
    lp = np.asarray(logp, dtype=np.float64)  # (N,)
    rp = np.asarray(ref_logp, dtype=np.float64)  # (N,)
    des = np.asarray(is_desirable, dtype=bool)  # (N,)
    if lp.shape != rp.shape or lp.shape != des.shape:
        raise ValueError("logp, ref_logp, and is_desirable must share identical shapes.")

    log_ratio = lp - rp
    z0 = float(max(0.0, float(np.mean(log_ratio)))) if z_ref is None else float(z_ref)

    sign = np.where(des, 1.0, -1.0)
    lam = np.where(des, float(lambda_d), float(lambda_u))
    arg = float(beta) * sign * (log_ratio - z0)
    sig = _sigmoid(arg)
    per_sample_loss = lam * (1.0 - sig)
    loss = float(np.mean(per_sample_loss))

    # Exact derivative treating z0 as stop-gradient baseline (standard KTO formulation)
    n = float(lp.size)
    grad_logp = (-lam * sig * (1.0 - sig) * float(beta) * sign) / n

    return {
        "loss": loss,
        "z_ref": z0,
        "per_sample_loss": per_sample_loss,
        "grad_logp": grad_logp,
        "desirable_loss_mean": float(np.mean(per_sample_loss[des])) if np.any(des) else 0.0,
        "undesirable_loss_mean": float(np.mean(per_sample_loss[~des])) if np.any(~des) else 0.0,
    }


# ---------------------------------------------------------------------------
# 2. GRPO, Zero-Variance Collapse & Reward Hacking
# ---------------------------------------------------------------------------


def grpo_group_advantage_and_objective(
    rewards: np.ndarray,
    token_logp_new: np.ndarray,
    token_logp_old: np.ndarray,
    token_logp_ref: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    delta_std: float = 1e-8,
) -> dict:
    """[Exact Algorithm] GRPO group-relative advantages, clipped token objective & Schulman k3 KL (Ch. 10 §10.4.1, Eq. 10-13–10-14).

    At a fixed prefix with common support, r = reference / current gives
    k3 = r - log(r) - 1 >= 0. Its expectation under current is KL(current || ref).
    A plain behavior-policy average can be biased. Variance can increase far
    from the reference. Ties remove the surrogate gradient, leaving any KL term.

    Parameters
    ----------
    rewards : np.ndarray, shape (G,)
        Scalar verifiable/composite rewards for G rollouts of a single prompt x.
    token_logp_new : np.ndarray, shape (G, T)
        Current policy per-token log-probabilities log pi_theta(y_{j,t} | x, y_{j,<t}).
    token_logp_old : np.ndarray, shape (G, T)
        Behavior policy per-token log-probabilities log pi_old(...).
    token_logp_ref : np.ndarray or None, shape (G, T)
        Reference policy log-probabilities for Schulman k3 KL penalty.
    mask : np.ndarray or None, shape (G, T)
        Binary mask (1.0 for active response tokens, 0.0 for padding/masked tokens).
    """
    r = np.asarray(rewards, dtype=np.float64)  # (G,)
    lp_new = np.asarray(token_logp_new, dtype=np.float64)  # (G, T)
    lp_old = np.asarray(token_logp_old, dtype=np.float64)  # (G, T)
    if lp_new.ndim != 2 or lp_old.shape != lp_new.shape or r.shape != (lp_new.shape[0],):
        raise ValueError("Expected rewards shape (G,) and token_logp shape (G, T).")

    g_size, t_len = lp_new.shape
    m = np.ones((g_size, t_len), dtype=np.float64) if mask is None else np.asarray(mask, dtype=np.float64)
    if m.shape != lp_new.shape or not np.all((m == 0.) | (m == 1.)):
        raise ValueError("mask must be binary and match the (G, T) log-probabilities")
    active = m.astype(bool)
    seq_lens = np.maximum(np.sum(m, axis=1), 1.0)

    mu_r = float(np.mean(r))
    sigma_r = float(np.sqrt(np.mean((r - mu_r) ** 2)))
    zero_var = bool(sigma_r < 1e-12)
    if zero_var:
        adv = np.zeros_like(r)
    else:
        adv = (r - mu_r) / (sigma_r + float(delta_std))

    # A padded log probability may be -inf. Skip subtraction there so each
    # ignored ratio is neutral before exponentiation and masked reduction.
    log_ratio = np.subtract(lp_new, lp_old, out=np.zeros_like(lp_new), where=active)
    rho = np.exp(log_ratio)
    rho_clipped = np.clip(rho, 1.0 - eps_clip, 1.0 + eps_clip)
    adv_2d = adv[:, None]
    surr1 = rho * adv_2d
    surr2 = rho_clipped * adv_2d
    surr = np.minimum(surr1, surr2)

    # Exact subgradient of -J_GRPO w.r.t. token_logp_new
    # Active where unclipped branch is strictly selected (or inside clip interval)
    inside_clip = (rho >= 1.0 - eps_clip) & (rho <= 1.0 + eps_clip)
    unclipped_active = (surr1 <= surr2) | inside_clip
    # When adv > 0 and rho > 1+eps, surr2 < surr1 -> zero grad; when adv < 0 and rho < 1-eps, zero grad
    active_surr = np.where(
        (adv_2d > 0.0) & (rho > 1.0 + eps_clip),
        False,
        np.where((adv_2d < 0.0) & (rho < 1.0 - eps_clip), False, unclipped_active),
    )

    # Schulman k3 sample penalty: exp(log_ref - log_new) - (log_ref - log_new) - 1
    if token_logp_ref is not None and beta_kl > 0.0:
        lp_ref = np.asarray(token_logp_ref, dtype=np.float64)
        if lp_ref.shape != lp_new.shape:
            raise ValueError("reference log-probabilities must match shape (G, T)")
        diff_ref = np.subtract(lp_ref, lp_new, out=np.zeros_like(lp_new), where=active)
        ratio_ref = np.exp(diff_ref)
        kl_tok = ratio_ref - diff_ref - 1.0
        # d(kl_tok)/d(lp_new) = -ratio_ref + 1
        dkl_dlp = 1.0 - ratio_ref
    else:
        kl_tok = np.zeros_like(lp_new)
        dkl_dlp = np.zeros_like(lp_new)

    per_token_obj = surr - float(beta_kl) * kl_tok
    per_seq_obj = np.sum(per_token_obj * m, axis=1) / seq_lens
    j_grpo = float(np.mean(per_seq_obj))
    mean_kl = float(np.mean(np.sum(kl_tok * m, axis=1) / seq_lens))

    # Gradient of loss L = -J_GRPO w.r.t. token_logp_new
    scale = m / (float(g_size) * seq_lens[:, None])
    d_surr_dlp = np.where(active_surr, rho * adv_2d, 0.0)
    grad_loss_logp_new = -(d_surr_dlp - float(beta_kl) * dkl_dlp) * scale

    clipped_frac = float(np.sum((~active_surr) * m) / np.maximum(np.sum(m), 1.0))

    return {
        "mu_r": mu_r,
        "sigma_r": sigma_r,
        "zero_variance_collapse": zero_var,
        "advantages": adv,
        "ratios": rho,
        "j_grpo": j_grpo,
        "loss": -j_grpo,
        "mean_kl": mean_kl,
        "clipped_frac": clipped_frac,
        "grad_loss_logp_new": grad_loss_logp_new,
        "grad_l2_norm": float(np.linalg.norm(grad_loss_logp_new)),
    }


def grpo_zero_variance_collapse_sim(
    pass_probs: np.ndarray,
    group_size: int = 8,
    n_trials: int = 2000,
    seed: int = 2026,
) -> dict:
    """[Exact Algorithm] Analytical & Monte Carlo verification of GRPO zero-variance tie collapse (Ch. 10 §10.4.1, Eq. 10-15).

    For Bernoulli verifiable rewards r_j ~ Bernoulli(p) in a group of size G:
        P_collapse(p, G) = p^G + (1 - p)^G.
    """
    ps = np.asarray(pass_probs, dtype=np.float64)
    rng = np.random.default_rng(seed)

    analytic_collapse = ps**group_size + (1.0 - ps) ** group_size
    analytic_eff_util = 1.0 - analytic_collapse

    mc_collapse = np.zeros_like(ps)
    for idx, p in enumerate(ps):
        draws = rng.random((n_trials, group_size)) < float(p)
        sums = np.sum(draws, axis=1)
        mc_collapse[idx] = float(np.mean((sums == 0) | (sums == group_size)))

    return {
        "pass_probs": ps,
        "group_size": int(group_size),
        "analytic_collapse_prob": analytic_collapse,
        "mc_collapse_prob": mc_collapse,
        "analytic_effective_util": analytic_eff_util,
        "max_mc_err": float(np.max(np.abs(analytic_collapse - mc_collapse))),
    }


def audio_reward_hacking_sim(
    n_steps: int = 80,
    lr: float = 0.25,
    wer_weight: float = 1.0,
    prosody_weight: float = 0.0,
    beta_kl: float = 0.002,
) -> dict:
    """[Stylized Model] Phenomenological Goodhart's Law / WER reward hacking vs. prosody guardrails (Ch. 10 §10.4.1, Eq. 10-16).

    Epistemic note: parameterized analytical response surface (not a real ASR/MOS model) designed
    to make the mechanism of single-metric proxy over-optimization transparent on a 2D plane.
    Policy parameterizes a 2D speech style mean theta = (u_clarity, u_drawl):
      - u_clarity >= 0 improves both ASR intelligibility and human naturalness (with saturation).
      - u_drawl > 0 slows/flattens speech into robotic hyper-articulation: it keeps lowering
        proxy ASR WER even after clarity saturates, while severely collapsing human prosody MOS!
    """
    u_c, u_d = 0.10, 0.00
    u_c0, u_d0 = 0.10, 0.00

    traj_proxy = []
    traj_wer = []
    traj_mos = []
    traj_kl = []
    trajectory = []
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative")
    for step in range(n_steps + 1):
        # Proxy WER in [0.01, 0.25]: drops with clarity AND robotic drawl
        wer = 0.012 + 0.18 * math.exp(-(0.85 * u_c + 0.55 * u_d))
        r_wer = 1.0 - wer
        # Prosody naturalness score (peaks at u_d = 0; collapses quadratically under robotic drawl)
        r_prosody = 0.72 + 0.22 * (1.0 - math.exp(-1.1 * max(u_c, 0.0))) - 0.18 * (u_d**2)
        # Handcrafted score on [1.0, 5.0] scale combines intelligibility + natural prosody
        true_mos = float(np.clip(2.65 + 1.85 * r_prosody + 0.50 * (r_wer - 0.80), 1.0, 5.0))
        kl = 0.5 * ((u_c - u_c0) ** 2 + (u_d - u_d0) ** 2)

        # In WER-only mode, ASR proxy also gives tiny extra margin to exaggerated pauses/drawl
        proxy_wer_score = r_wer + 0.045 * math.log1p(max(u_d, 0.0))
        proxy_obj = wer_weight * proxy_wer_score + prosody_weight * r_prosody - beta_kl * kl
        traj_proxy.append(float(proxy_obj))
        traj_wer.append(float(wer))
        traj_mos.append(true_mos)
        traj_kl.append(float(kl))
        trajectory.append((u_c, u_d))
        if step == n_steps:
            break

        # Exact analytical gradients of proxy_obj w.r.t. (u_c, u_d)
        exp_term = 0.18 * math.exp(-(0.85 * u_c + 0.55 * u_d))
        d_rwer_dc = 0.85 * exp_term
        d_rwer_dd = 0.55 * exp_term + 0.045 / (1.0 + max(u_d, 0.0))
        d_rpro_dc = 0.22 * 1.1 * math.exp(-1.1 * max(u_c, 0.0))
        d_rpro_dd = -0.36 * u_d
        d_kl_dc = u_c - u_c0
        d_kl_dd = u_d - u_d0

        g_c = wer_weight * d_rwer_dc + prosody_weight * d_rpro_dc - beta_kl * d_kl_dc
        g_d = wer_weight * d_rwer_dd + prosody_weight * d_rpro_dd - beta_kl * d_kl_dd

        u_c += lr * g_c
        u_d = max(0.0, u_d + lr * g_d)

    peak_mos = max(traj_mos)
    return {
        "traj_style": np.array(trajectory, dtype=np.float64),
        "traj_kl": np.array(traj_kl, dtype=np.float64),
        "final_u_clarity": float(u_c),
        "final_u_drawl": float(u_d),
        "start_wer": traj_wer[0],
        "final_wer": traj_wer[-1],
        "start_mos": traj_mos[0],
        "peak_mos": float(peak_mos),
        "final_mos": traj_mos[-1],
        "mos_drop_from_peak": float(peak_mos - traj_mos[-1]),
        "final_kl": traj_kl[-1],
        "traj_wer": np.array(traj_wer, dtype=np.float64),
        "traj_mos": np.array(traj_mos, dtype=np.float64),
        "traj_proxy": np.array(traj_proxy, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# 3. GSPO (Sequence-Level Importance Ratio for MoE Stability)
# ---------------------------------------------------------------------------


def gspo_vs_grpo_moe_stability(
    token_logp_new: np.ndarray,
    token_logp_old: np.ndarray,
    rewards: np.ndarray,
    eps_grpo: float = 0.2,
    eps_gspo: float = 4e-4,
    delta_std: float = 1e-8,
) -> dict:
    """[Exact Algorithm] GSPO (arXiv:2507.18071) sequence-level ratio vs. token-level GRPO (Ch. 10 §10.4.2, Eq. 10-17–10-18).

    Why geometric-mean sequence ratios stabilize sparse MoE RL: expert-routing flips create huge
    zero-mean per-token log-prob spikes that blow up token-level `exp(d_t)` ratios in GRPO, whereas
    averaging `d_t` over length |y_j| cancels routing noise by O(1/sqrt(|y_j|)).
    """
    lp_new = np.asarray(token_logp_new, dtype=np.float64)  # (G, T)
    lp_old = np.asarray(token_logp_old, dtype=np.float64)  # (G, T)
    r = np.asarray(rewards, dtype=np.float64)  # (G,)
    if lp_new.ndim != 2 or lp_old.shape != lp_new.shape or r.shape != (lp_new.shape[0],):
        raise ValueError("Shape mismatch in GSPO inputs.")

    g_size, t_len = lp_new.shape
    mu_r = float(np.mean(r))
    sigma_r = float(np.sqrt(np.mean((r - mu_r) ** 2)))
    adv = np.zeros_like(r) if sigma_r < 1e-12 else (r - mu_r) / (sigma_r + float(delta_std))

    log_diff = lp_new - lp_old
    # Token-level GRPO ratios
    rho_tok = np.exp(log_diff)
    grpo_res = grpo_group_advantage_and_objective(
        r, lp_new, lp_old, token_logp_ref=None, eps_clip=eps_grpo, beta_kl=0.0, delta_std=delta_std
    )

    # Sequence-level GSPO geometric-mean ratios: s_j = exp((1 / |y_j|) * sum_t log_diff_{j,t})
    mean_log_diff = np.mean(log_diff, axis=1)
    s_seq = np.exp(mean_log_diff)
    s_clip = np.clip(s_seq, 1.0 - eps_gspo, 1.0 + eps_gspo)
    surr1 = s_seq * adv
    surr2 = s_clip * adv
    j_gspo = float(np.mean(np.minimum(surr1, surr2)))

    # Analytical gradient of -J_GSPO w.r.t. token_logp_new
    active_seq = ~(((adv > 0.0) & (s_seq > 1.0 + eps_gspo)) | ((adv < 0.0) & (s_seq < 1.0 - eps_gspo)))
    d_seq = np.where(active_seq, s_seq * adv, 0.0) / (float(g_size) * float(t_len))
    grad_loss_gspo = -np.broadcast_to(d_seq[:, None], (g_size, t_len)).copy()

    return {
        "advantages": adv,
        "token_ratios": rho_tok,
        "seq_ratios": s_seq,
        "token_ratio_std": float(np.std(rho_tok)),
        "token_ratio_max": float(np.max(rho_tok)),
        "seq_ratio_std": float(np.std(s_seq)),
        "seq_ratio_max": float(np.max(s_seq)),
        "ratio_var_compression": float(np.var(rho_tok) / max(float(np.var(s_seq)), 1e-18)),
        "j_grpo": grpo_res["j_grpo"],
        "j_gspo": j_gspo,
        "loss_gspo": -j_gspo,
        "grpo_clipped_frac": grpo_res["clipped_frac"],
        "gspo_clipped_frac": float(np.mean(~active_seq)),
        "grad_loss_grpo": grpo_res["grad_loss_logp_new"],
        "grad_loss_gspo": grad_loss_gspo,
        "grpo_grad_norm": float(np.linalg.norm(grpo_res["grad_loss_logp_new"])),
        "gspo_grad_norm": float(np.linalg.norm(grad_loss_gspo)),
    }


def simulate_moe_routing_jitter_compare(
    group_size: int = 8,
    seq_len: int = 128,
    jitter_prob: float = 0.10,
    jitter_log_std: float = 1.15,
    base_drift_std: float = 0.00025,
    n_batches: int = 40,
    seed: int = 2026,
) -> dict:
    """[Mechanistic Toy] Monte Carlo comparison of GRPO vs. GSPO under sparse MoE routing flip spikes (Ch. 10 §10.4.2, Eq. 10-17–10-18)."""
    rng = np.random.default_rng(seed)
    tok_stds, seq_stds = [], []
    tok_maxs, seq_maxs = [], []
    grpo_gnorms, gspo_gnorms = [], []
    grpo_clips, gspo_clips = [], []

    for _ in range(n_batches):
        rewards = rng.normal(0.5, 0.3, size=group_size)
        lp_old = rng.uniform(-3.0, -0.5, size=(group_size, seq_len))
        # Small genuine policy step + zero-mean sparse MoE expert routing flip spikes on jitter_prob tokens
        small_step = rng.normal(0.0, base_drift_std, size=(group_size, seq_len))
        flips = rng.random((group_size, seq_len)) < jitter_prob
        spikes = np.where(flips, rng.normal(0.0, jitter_log_std, size=(group_size, seq_len)), 0.0)
        lp_new = lp_old + small_step + spikes

        res = gspo_vs_grpo_moe_stability(lp_new, lp_old, rewards, eps_grpo=0.2, eps_gspo=4e-4)
        tok_stds.append(res["token_ratio_std"])
        seq_stds.append(res["seq_ratio_std"])
        tok_maxs.append(res["token_ratio_max"])
        seq_maxs.append(res["seq_ratio_max"])
        grpo_gnorms.append(res["grpo_grad_norm"])
        gspo_gnorms.append(res["gspo_grad_norm"])
        grpo_clips.append(res["grpo_clipped_frac"])
        gspo_clips.append(res["gspo_clipped_frac"])

    mean_tok_std = float(np.mean(tok_stds))
    mean_seq_std = float(np.mean(seq_stds))
    return {
        "mean_token_ratio_std": mean_tok_std,
        "mean_seq_ratio_std": mean_seq_std,
        "std_reduction_factor": float(mean_tok_std / max(mean_seq_std, 1e-12)),
        "max_token_ratio_spike": float(np.max(tok_maxs)),
        "max_seq_ratio_spike": float(np.max(seq_maxs)),
        "grpo_mean_clipped_frac": float(np.mean(grpo_clips)),
        "gspo_mean_clipped_frac": float(np.mean(gspo_clips)),
        "grpo_grad_norm_std": float(np.std(grpo_gnorms)),
        "gspo_grad_norm_std": float(np.std(gspo_gnorms)),
    }


# ---------------------------------------------------------------------------
# 4. DiffRO: Straight-Through Gumbel-Softmax Differentiable Reward Optimization
# ---------------------------------------------------------------------------


def diffro_gumbel_softmax_step(
    logits: np.ndarray,
    mtr_embed: np.ndarray,
    target_embed: np.ndarray,
    t_g: float = 1.0,
    ref_logits: np.ndarray | None = None,
    beta_kl: float = 0.05,
    gumbel_noise: np.ndarray | None = None,
    straight_through: bool = True,
    seed: int = 2026,
) -> dict:
    """[Exact Algorithm] DiffRO (arXiv:2507.05911) Straight-Through Gumbel-Softmax forward & Jacobian (Ch. 10 §10.4.3, Eq. 10-19–10-20).

    Parameters
    ----------
    logits : np.ndarray, shape (T, V)
        TTS LM discrete speech token logits before sampling.
    mtr_embed : np.ndarray, shape (V, D)
        Frozen Multi-Task Reward (MTR) embedding table E_MTR.
    target_embed : np.ndarray, shape (T, D)
        Target semantic/acoustic reward representation (proxy for frozen ASR/SER/SQA heads).
    t_g : float
        Gumbel-Softmax temperature T_g > 0.
    straight_through : bool
        If True, uses hard one-hot forward (matching exact discrete MTR domain) with soft backward.
        If False, uses pure soft Gumbel-Softmax forward & backward (exact smooth gradient check).
    """
    z = np.asarray(logits, dtype=np.float64)  # (T, V)
    e_mtr = np.asarray(mtr_embed, dtype=np.float64)  # (V, D)
    e_tgt = np.asarray(target_embed, dtype=np.float64)  # (T, D)
    if t_g <= 0.0:
        raise ValueError("Gumbel temperature t_g must be strictly positive.")
    t_len, vocab = z.shape

    if gumbel_noise is None:
        rng = np.random.default_rng(seed)
        u = rng.uniform(1e-7, 1.0 - 1e-7, size=(t_len, vocab))
        g = -np.log(-np.log(u))
    else:
        g = np.asarray(gumbel_noise, dtype=np.float64)

    y_soft = _softmax((z + g) / float(t_g), axis=-1)
    hard_idx = np.argmax(y_soft, axis=-1)
    y_hard = np.zeros_like(y_soft)
    y_hard[np.arange(t_len), hard_idx] = 1.0

    y_used = y_hard if straight_through else y_soft
    e_pred = y_used @ e_mtr  # (T, D)
    diff = e_pred - e_tgt
    # Toy frozen MTR loss: mean squared distance to target semantic/prosodic embedding
    loss_mtr = float(0.5 * np.mean(np.sum(diff * diff, axis=-1)))

    # Analytical gradient d(loss_mtr)/d(y_used) -> propagated through soft Gumbel-Softmax Jacobian
    d_loss_de = diff / float(t_len)  # (T, D)
    d_loss_dy = d_loss_de @ e_mtr.T  # (T, V)
    # Softmax Jacobian: dy_soft/dz = (1 / T_g) * y_soft * (I - y_soft^T)
    dot_term = np.sum(d_loss_dy * y_soft, axis=-1, keepdims=True)
    grad_mtr_z = (y_soft * (d_loss_dy - dot_term)) / float(t_g)

    # Exact KL(pi_theta || pi_ref) and analytical gradient w.r.t. logits z
    if ref_logits is not None and beta_kl > 0.0:
        z_ref = np.asarray(ref_logits, dtype=np.float64)
        logp = _log_softmax(z, axis=-1)
        p = np.exp(logp)
        logp_ref = _log_softmax(z_ref, axis=-1)
        log_ratio = logp - logp_ref
        kl_per_t = np.sum(p * log_ratio, axis=-1)
        loss_kl = float(np.mean(kl_per_t))
        # d(KL_t)/d(z_{t,v}) = p_{t,v} * (log_ratio_{t,v} - KL_t)
        grad_kl_z = (p * (log_ratio - kl_per_t[:, None])) / float(t_len)
    else:
        loss_kl = 0.0
        grad_kl_z = np.zeros_like(z)

    total_loss = loss_mtr + float(beta_kl) * loss_kl
    grad_z = grad_mtr_z + float(beta_kl) * grad_kl_z

    return {
        "loss_total": float(total_loss),
        "loss_mtr": loss_mtr,
        "loss_kl": loss_kl,
        "y_soft": y_soft,
        "y_hard": y_hard,
        "hard_idx": hard_idx,
        "grad_z": grad_z,
        "grad_mtr_z": grad_mtr_z,
        "grad_kl_z": grad_kl_z,
        "soft_entropy_nats": float(-np.mean(np.sum(y_soft * np.log(np.clip(y_soft, 1e-30, 1.0)), axis=-1))),
    }


def diffro_temperature_bias_variance(
    logits: np.ndarray,
    mtr_embed: np.ndarray,
    target_embed: np.ndarray,
    temps: tuple[float, ...] = (0.1, 0.3, 0.5, 1.0, 2.0, 4.0),
    n_mc: int = 350,
    seed: int = 2026,
) -> dict:
    """[Exact Algorithm] Exact discrete gradient bias & variance sweep across T_g vs. REINFORCE (Ch. 10 §10.4.3, Eq. 10-19–10-20).

    For single-step discrete vocabulary V, enumerates the exact discrete expected loss gradient:
        grad_true = grad_z E_{v ~ pi(z)}[L(v)] = sum_v p_v * (L(v) - E[L]) * e_v
    and compares REINFORCE (unbiased, high variance) against DiffRO soft & ST Gumbel-Softmax.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    e_mtr = np.asarray(mtr_embed, dtype=np.float64)
    e_tgt = np.asarray(target_embed, dtype=np.float64)
    if e_tgt.ndim == 1:
        e_tgt = e_tgt[None, :]

    t_len, vocab = z.shape
    p = _softmax(z, axis=-1)

    # Exact discrete token loss table L[t, v] = 0.5 * ||E_MTR[v] - e_tgt[t]||^2
    diff_all = e_mtr[None, :, :] - e_tgt[:, None, :]  # (T, V, D)
    token_losses = 0.5 * np.sum(diff_all * diff_all, axis=-1)  # (T, V)
    exp_loss = np.sum(p * token_losses, axis=-1, keepdims=True)  # (T, 1)
    # Exact gradient of (1/T) sum_t E_{v~p_t}[L(t,v)] w.r.t. z:
    true_grad = (p * (token_losses - exp_loss)) / float(t_len)
    true_norm = float(np.linalg.norm(true_grad))

    # Vectorized REINFORCE baseline (exact score-function estimator with mean baseline)
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(p, axis=-1)
    cdf[:, -1] = 1.0
    u_rf = rng.random((n_mc, t_len, 1))
    sampled_v = np.argmax(u_rf <= cdf[None, :, :], axis=-1)  # (n_mc, T)
    one_hot_rf = np.zeros((n_mc, t_len, vocab), dtype=np.float64)
    one_hot_rf[np.arange(n_mc)[:, None], np.arange(t_len)[None, :], sampled_v] = 1.0
    sampled_loss = token_losses[np.arange(t_len)[None, :], sampled_v]  # (n_mc, T)
    reinforce_grads = ((sampled_loss - exp_loss.T)[:, :, None] * (one_hot_rf - p[None, :, :])) / float(t_len)
    rf_mean = np.mean(reinforce_grads, axis=0)
    rf_bias = float(np.linalg.norm(rf_mean - true_grad))
    rf_var = float(np.mean(np.sum((reinforce_grads - rf_mean) ** 2, axis=(1, 2))))

    rows = []
    # Vectorized shared Gumbel uniform draws across temperatures for fast monotonic sweep
    u_mc = rng.uniform(1e-7, 1.0 - 1e-7, size=(n_mc, t_len, vocab))
    g_mc = -np.log(-np.log(u_mc))
    for tg in temps:
        y_soft = _softmax((z[None, :, :] + g_mc) / float(tg), axis=-1)  # (n_mc, T, V)
        hard_idx = np.argmax(y_soft, axis=-1)  # (n_mc, T)
        y_hard = np.zeros_like(y_soft)
        y_hard[np.arange(n_mc)[:, None], np.arange(t_len)[None, :], hard_idx] = 1.0

        # Soft branch vectorized grad
        e_soft = y_soft @ e_mtr  # (n_mc, T, D)
        d_soft_dy = ((e_soft - e_tgt[None, :, :]) / float(t_len)) @ e_mtr.T
        dot_soft = np.sum(d_soft_dy * y_soft, axis=-1, keepdims=True)
        g_soft_samples = (y_soft * (d_soft_dy - dot_soft)) / float(tg)

        # Straight-through branch vectorized grad (hard forward, soft backward Jacobian)
        e_hard = y_hard @ e_mtr
        d_st_dy = ((e_hard - e_tgt[None, :, :]) / float(t_len)) @ e_mtr.T
        dot_st = np.sum(d_st_dy * y_soft, axis=-1, keepdims=True)
        g_st_samples = (y_soft * (d_st_dy - dot_st)) / float(tg)

        soft_mean = np.mean(g_soft_samples, axis=0)
        st_mean = np.mean(g_st_samples, axis=0)
        soft_bias = float(np.linalg.norm(soft_mean - true_grad))
        soft_var = float(np.mean(np.sum((g_soft_samples - soft_mean) ** 2, axis=(1, 2))))
        st_bias = float(np.linalg.norm(st_mean - true_grad))
        st_var = float(np.mean(np.sum((g_st_samples - st_mean) ** 2, axis=(1, 2))))
        st_cos = float(
            np.sum(st_mean * true_grad)
            / max(float(np.linalg.norm(st_mean)) * true_norm, 1e-12)
        )
        rows.append(
            {
                "t_g": float(tg),
                "soft_bias_l2": soft_bias,
                "soft_var": soft_var,
                "st_bias_l2": st_bias,
                "st_var": st_var,
                "st_grad_cos": st_cos,
                "soft_var_reduction_vs_reinforce": float(rf_var / max(soft_var, 1e-15)),
                "st_var_reduction_vs_reinforce": float(rf_var / max(st_var, 1e-15)),
                "var_reduction_vs_reinforce": float(rf_var / max(soft_var, 1e-15)),
            }
        )

    return {
        "true_grad": true_grad,
        "true_grad_norm": true_norm,
        "reinforce_bias_l2": rf_bias,
        "reinforce_var": rf_var,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 5. DuplexPO (FCDR Critical-Window Masking) & MGRD Acoustic-Grounded Filter
# ---------------------------------------------------------------------------


def duplexpo_fcdr_windowed_update(
    onset_err_frames: np.ndarray,
    bc_hit: np.ndarray,
    bargein_tail_frames: np.ndarray,
    chatter_excess: np.ndarray,
    event_masks: tuple[float, float, float],
    token_logp_new: np.ndarray,
    token_logp_old: np.ndarray,
    critical_window_mask: np.ndarray,
    weights: tuple[float, float, float, float] = (1.0, 0.8, 0.5, 0.25),
    decay_k: float = 0.35,
    eps_clip: float = 0.2,
    adv_clip: float = 5.0,
    delta_std: float = 1e-8,
    semantic_eval_mask: np.ndarray | None = None,
) -> dict:
    """[Exact Algorithm] DuplexPO (arXiv:2607.07148) FCDR reward & critical-window masked gradient (Ch. 10 §10.5.1, Eq. 10-21–10-22).

    This computes only the local surrogate derivative w.r.t. token log-probabilities.
    Global KL and shared-weight effects are separate. Supply a fixed semantic_eval_mask
    to compare training windows. Empty evaluation sets have no measurable maximum.
    """
    m_on, m_bc, m_off = [float(v) for v in event_masks]
    lam_on, lam_bc, lam_off, lam_reg = [float(v) for v in weights]

    r_on = np.exp(-float(decay_k) * np.abs(np.asarray(onset_err_frames, dtype=np.float64)))
    r_bc = np.asarray(bc_hit, dtype=np.float64)
    r_off = -np.maximum(0.0, np.asarray(bargein_tail_frames, dtype=np.float64))
    r_reg = -np.maximum(0.0, np.asarray(chatter_excess, dtype=np.float64))

    r_fcd = lam_on * m_on * r_on + lam_bc * m_bc * r_bc + lam_off * m_off * r_off + lam_reg * r_reg

    mu = float(np.mean(r_fcd))
    sigma = float(np.sqrt(np.mean((r_fcd - mu) ** 2)))
    if sigma < 1e-12:
        adv_clipped = np.zeros_like(r_fcd)
    else:
        adv_clipped = np.clip((r_fcd - mu) / (sigma + float(delta_std)), -float(adv_clip), float(adv_clip))

    lp_new = np.asarray(token_logp_new, dtype=np.float64)
    lp_old = np.asarray(token_logp_old, dtype=np.float64)
    win_mask = np.asarray(critical_window_mask, dtype=np.float64)
    if lp_new.ndim != 2 or lp_old.shape != lp_new.shape or win_mask.shape != lp_new.shape:
        raise ValueError("log-probabilities and critical_window_mask must share shape (G, T)")
    if not np.all((win_mask == 0.) | (win_mask == 1.)):
        raise ValueError("critical_window_mask must be binary")
    g_size, t_len = lp_new.shape

    # Skip excluded positions before subtraction and exp. Multiplying an
    # overflowing ratio by a zero mask afterward would yield NaN.
    log_ratio = np.subtract(lp_new, lp_old, out=np.zeros_like(lp_new), where=win_mask.astype(bool))
    rho = np.exp(log_ratio)
    rho_c = np.clip(rho, 1.0 - eps_clip, 1.0 + eps_clip)
    adv_2d = adv_clipped[:, None]
    surr = np.minimum(rho * adv_2d, rho_c * adv_2d)

    # Normalize strictly over response length |y_{i,k}| while masking gradient to t in W_i
    j_duplex = float(np.mean(np.sum(surr * win_mask, axis=1) / float(t_len)))

    active = ~(((adv_2d > 0.0) & (rho > 1.0 + eps_clip)) | ((adv_2d < 0.0) & (rho < 1.0 - eps_clip)))
    grad_loss = -np.where(active, rho * adv_2d, 0.0) * win_mask / (float(g_size) * float(t_len))

    evaluation = win_mask == 0 if semantic_eval_mask is None else np.asarray(semantic_eval_mask, dtype=bool)
    if evaluation.shape != grad_loss.shape:
        raise ValueError("semantic_eval_mask must have shape (G, T)")
    semantic_grad_leakage = float(np.max(np.abs(grad_loss[evaluation]))) if np.any(evaluation) else None
    window_grad_norm = float(np.linalg.norm(grad_loss[win_mask > 0.0]))

    return {
        "r_fcd": r_fcd,
        "advantages_clipped": adv_clipped,
        "j_duplexpo": j_duplex,
        "loss": -j_duplex,
        "grad_loss": grad_loss,
        "semantic_grad_leakage": semantic_grad_leakage,
        "semantic_eval_count": int(np.count_nonzero(evaluation)),
        "window_grad_norm": window_grad_norm,
    }


def duplexpo_pareto_sim(n_steps: int = 50) -> dict:
    """[Stylized Model] Phenomenological Pareto curves: Naive Global Duplex RL vs. DuplexPO FCDR (Ch. 10 §10.5.1).

    Epistemic note: stylized exponential-saturation curves calibrated to arXiv:2607.07148 empirical
    endpoints (barge-in yield vs. reasoning retention); use `duplexpo_fcdr_windowed_update` for
    exact gradient decoupling verification.
    """
    steps = np.arange(n_steps + 1, dtype=np.float64)
    # SFT baseline: 76.0% barge-in yield, 78.5% semantic reasoning (OpenBookQA/MMSU proxy)
    y0, s0 = 0.760, 0.785

    # Naive global RL updates all tokens: yield improves to ~97.2%, reasoning suffers -9.4 pp interference
    yield_naive = y0 + (0.974 - y0) * (1.0 - np.exp(-0.085 * steps))
    sem_naive = s0 - 0.098 * (1.0 - np.exp(-0.065 * steps))

    # DuplexPO restricts updates to Dynamics-Critical Windows + KL anchor:
    # yield reaches 99.4% (matching 98.7-100% paper range), reasoning stays >= 78.1% (-0.4 pp max)
    yield_duplexpo = y0 + (0.995 - y0) * (1.0 - np.exp(-0.105 * steps))
    sem_duplexpo = s0 - 0.004 * (1.0 - np.exp(-0.060 * steps))

    return {
        "steps": steps,
        "yield_naive": yield_naive,
        "sem_naive": sem_naive,
        "yield_duplexpo": yield_duplexpo,
        "sem_duplexpo": sem_duplexpo,
        "final_yield_naive": float(yield_naive[-1]),
        "final_sem_naive": float(sem_naive[-1]),
        "final_yield_duplexpo": float(yield_duplexpo[-1]),
        "final_sem_duplexpo": float(sem_duplexpo[-1]),
        "reasoning_saved_pp": float((sem_duplexpo[-1] - sem_naive[-1]) * 100.0),
    }


def mgrd_rejection_and_distill_loop(
    is_correct: np.ndarray,
    grounding_scores: np.ndarray,
    format_ok: np.ndarray,
    grounding_threshold: float = 0.65,
    lam_ground: float = 0.60,
    lam_fmt: float = 0.20,
    delta_std: float = 1e-8,
) -> dict:
    """[Exact Algorithm] MGRD (Step-Audio-R1, arXiv:2511.15848) acoustic-grounded rejection & RLVR (Ch. 10 §10.5.2, Eq. 10-23).

    Contrasts pure-accuracy RLVR (which positively rewards lucky textual-surrogate guesses!)
    against MGRD's modality-grounded reward R = r_acc + lam_g * r_ground + lam_fmt * r_fmt
    and multi-criterion self-distillation filtering.
    """
    acc = np.asarray(is_correct, dtype=np.float64)  # (G,)
    grd = np.asarray(grounding_scores, dtype=np.float64)  # (G,)
    fmt = np.asarray(format_ok, dtype=np.float64)  # (G,)
    if acc.shape != grd.shape or acc.shape != fmt.shape:
        raise ValueError("is_correct, grounding_scores, and format_ok must have matching shapes.")

    # Pure accuracy reward vs. MGRD composite reward
    r_naive = acc
    r_mgrd = acc + float(lam_ground) * grd + float(lam_fmt) * fmt

    def _adv(r_vec: np.ndarray) -> np.ndarray:
        mu = float(np.mean(r_vec))
        sd = float(np.sqrt(np.mean((r_vec - mu) ** 2)))
        return np.zeros_like(r_vec) if sd < 1e-12 else (r_vec - mu) / (sd + float(delta_std))

    adv_naive = _adv(r_naive)
    adv_mgrd = _adv(r_mgrd)

    # Rejection-sampling distillation masks
    naive_keep = (acc > 0.5) & (fmt > 0.5)
    mgrd_keep = naive_keep & (grd >= float(grounding_threshold))
    surrogate_mask = naive_keep & (grd < float(grounding_threshold))

    n_naive_keep = int(np.sum(naive_keep))
    n_mgrd_keep = int(np.sum(mgrd_keep))
    n_surrogate = int(np.sum(surrogate_mask))

    return {
        "r_naive": r_naive,
        "r_mgrd": r_mgrd,
        "adv_naive": adv_naive,
        "adv_mgrd": adv_mgrd,
        "n_total": int(acc.size),
        "n_naive_keep": n_naive_keep,
        "n_mgrd_keep": n_mgrd_keep,
        "n_surrogate_rejected": n_surrogate,
        "surrogate_rejection_rate": float(n_surrogate / max(n_naive_keep, 1)),
        "naive_mean_grounding": float(np.mean(grd[naive_keep])) if n_naive_keep > 0 else 0.0,
        "mgrd_mean_grounding": float(np.mean(grd[mgrd_keep])) if n_mgrd_keep > 0 else 0.0,
        "surrogate_mean_adv_naive": float(np.mean(adv_naive[surrogate_mask])) if n_surrogate > 0 else 0.0,
        "surrogate_mean_adv_mgrd": float(np.mean(adv_mgrd[surrogate_mask])) if n_surrogate > 0 else 0.0,
        "att_mean_adv_mgrd": float(np.mean(adv_mgrd[mgrd_keep])) if n_mgrd_keep > 0 else 0.0,
    }
