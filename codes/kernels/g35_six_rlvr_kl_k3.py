"""G35 (Ch25): Six critic-free RLVR optimizers (GRPO/DAPO/Dr.GRPO/GSPO/CISPO/SAPO),
RLOO / REINFORCE++ advantages, first-minibatch rho=1 verification & KL k3 direction.

Pure-NumPy standalone teaching kernel demonstrating:
1. Schulman `k3` KL-estimator gradient direction verification & analytic non-negativity
   ``k3(r) = r - 1 - log(r) >= 0`` (unique minimum at ``r = 1``):
   - Autodiff through ``E_{y ~ sg(p)}[q/p - log(q/p) - 1]`` yields the **forward KL**
     gradient ``d/dz D_KL(q || p)`` (at ``p=[0.75, 0.25], q=[0.5, 0.5]``, exact ``+0.25``).
   - Stop-gradient reverse-KL surrogate ``E_{y ~ sg(p)}[sg(log(p/q)) * log p]`` (and
     equivalently full Leibniz ``k3 + sg(k3) * log p``) yields the **reverse KL**
     gradient ``d/dz D_KL(p || q) = 0.1875 * ln(3)``.
2. SAPO strict separation of surrogate ``f(rho) = (4/tau) * sigmoid(tau*(rho - 1))``
   and its derivative gate ``f'(rho) = 4 * s * (1 - s)``, verified at analytic points
   ``f'(rho) in {1, 3/4, 7/16}``.
3. Unified critic-free RLVR optimizer step for GRPO, DAPO, Dr.GRPO, GSPO (`eps=4e-4`),
   CISPO, and SAPO, supporting both ``kl_mode="reward_penalty"`` (maximize
   ``J_surr - beta_kl * k3``) and ``kl_mode="minimize_loss"`` (minimize
   ``-J_surr + beta_kl * k3``).
4. ``rloo_advantage`` (Leave-One-Out unbiased baseline), ``reinforce_pp_advantage``
   (global batch whitening), and ``verify_first_minibatch_rho_unity`` proving that
   clipping is strictly inactive when ``logp_new == logp_old``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


def kl_k3_grad_check(
    p_probs: Sequence[float] | np.ndarray = (0.75, 0.25),
    q_probs: Sequence[float] | np.ndarray = (0.5, 0.5),
    eps_fd: float = 1e-6,
) -> dict[str, float]:
    """Verify `k3` autodiff vs stop-gradient (`sg`) KL gradient directions via central FD.

    Parameterizes a binary policy via a single logit ``z`` with ``p(z) = [sigmoid(z), 1 - sigmoid(z)]``.
    At ``p = [0.75, 0.25]`` and ``q = [0.5, 0.5]``:
    - Forward KL gradient ``d/dz D_KL(q || p) = p0 - q0 = +0.25`` equals autodiff of ``E_{sg(p)}[k3]``.
    - Reverse KL gradient ``d/dz D_KL(p || q) = p0*(1-p0)*ln((p0/q0)/(p1/q1)) = 0.1875*ln(3)``
      equals the stop-gradient surrogate ``E_{sg(p)}[sg(ln(p/q)) * ln p]`` and full
      Leibniz ``E_{sg(p)}[k3 + sg(k3) * ln p]``.
    """
    p0_arr = np.asarray(p_probs, dtype=np.float64)
    q0_arr = np.asarray(q_probs, dtype=np.float64)
    if p0_arr.shape != (2,) or q0_arr.shape != (2,):
        raise ValueError("p_probs and q_probs must be length-2 binary distributions.")
    if not (np.isclose(np.sum(p0_arr), 1.0) and np.isclose(np.sum(q0_arr), 1.0)):
        raise ValueError("p_probs and q_probs must each sum to 1.")
    if np.any(p0_arr <= 0.0) or np.any(q0_arr <= 0.0):
        raise ValueError("All probabilities must be strictly positive.")

    z0 = float(np.log(p0_arr[0] / p0_arr[1]))
    p_sg = p0_arr.copy()

    def policy_p(z: float) -> np.ndarray:
        s = float(_sigmoid(z))
        return np.array([s, 1.0 - s], dtype=np.float64)

    def k3_autodiff_obj(z: float) -> float:
        p = policy_p(z)
        ratio = q0_arr / p
        k3 = ratio - np.log(ratio) - 1.0
        return float(np.sum(p_sg * k3))

    def sg_reverse_kl_obj(z: float) -> float:
        p = policy_p(z)
        log_ratio_sg = np.log(p_sg / q0_arr)
        return float(np.sum(p_sg * log_ratio_sg * np.log(p)))

    def sg_k3_leibniz_obj(z: float) -> float:
        # Full derivative of E_p[k3]: pathwise k3(z) + score-function sg(k3) * log p(z).
        p = policy_p(z)
        r_sg = q0_arr / p_sg
        k3_sg = r_sg - np.log(r_sg) - 1.0
        r = q0_arr / p
        k3 = r - np.log(r) - 1.0
        return float(np.sum(p_sg * (k3 + k3_sg * np.log(p))))

    def exact_forward_kl(z: float) -> float:
        p = policy_p(z)
        return float(np.sum(q0_arr * np.log(q0_arr / p)))

    def exact_reverse_kl(z: float) -> float:
        p = policy_p(z)
        return float(np.sum(p * np.log(p / q0_arr)))

    h = float(eps_fd)
    fd_k3_autodiff = (k3_autodiff_obj(z0 + h) - k3_autodiff_obj(z0 - h)) / (2.0 * h)
    fd_sg_reverse = (sg_reverse_kl_obj(z0 + h) - sg_reverse_kl_obj(z0 - h)) / (2.0 * h)
    fd_sg_k3_leibniz = (sg_k3_leibniz_obj(z0 + h) - sg_k3_leibniz_obj(z0 - h)) / (2.0 * h)
    fd_forward_kl = (exact_forward_kl(z0 + h) - exact_forward_kl(z0 - h)) / (2.0 * h)
    fd_reverse_kl = (exact_reverse_kl(z0 + h) - exact_reverse_kl(z0 - h)) / (2.0 * h)

    # Exact closed-form analytical derivatives w.r.t. z:
    # d/dz D_KL(q || p) = p0 - q0
    analytic_forward_kl_grad = float(p0_arr[0] - q0_arr[0])
    # d/dz D_KL(p || q) = p0 * p1 * (ln(p0/q0) - ln(p1/q1))
    analytic_reverse_kl_grad = float(
        p0_arr[0] * p0_arr[1] * (np.log(p0_arr[0] / q0_arr[0]) - np.log(p0_arr[1] / q0_arr[1]))
    )

    return {
        "z0": z0,
        "k3_value": k3_autodiff_obj(z0),
        "exact_reverse_kl": exact_reverse_kl(z0),
        "exact_forward_kl": exact_forward_kl(z0),
        "fd_k3_autodiff_grad": float(fd_k3_autodiff),
        "fd_forward_kl_grad": float(fd_forward_kl),
        "analytic_forward_kl_grad": analytic_forward_kl_grad,
        "fd_sg_reverse_kl_grad": float(fd_sg_reverse),
        "fd_sg_k3_leibniz_grad": float(fd_sg_k3_leibniz),
        "fd_reverse_kl_grad": float(fd_reverse_kl),
        "analytic_reverse_kl_grad": analytic_reverse_kl_grad,
        "k3_vs_forward_err": abs(fd_k3_autodiff - analytic_forward_kl_grad),
        "sg_vs_reverse_err": abs(fd_sg_reverse - analytic_reverse_kl_grad),
        "leibniz_vs_reverse_err": abs(fd_sg_k3_leibniz - analytic_reverse_kl_grad),
    }


def sapo_weight_and_grad(
    rho: np.ndarray | float,
    tau_sapo: float = 1.0,
) -> dict[str, np.ndarray]:
    """Evaluate SAPO soft-gate surrogate ``f(rho)`` and its derivative ``f'(rho)``.

    Strictly separates:
    - Surrogate objective factor: ``f(rho) = (4 / tau_sapo) * sigmoid(tau_sapo * (rho - 1))``
    - Derivative gate weight w.r.t. ``rho``: ``f'(rho) = 4 * s * (1 - s)``,
      where ``s = sigmoid(tau_sapo * (rho - 1))``.
    - Effective log-prob gradient multiplier w.r.t. ``log pi_theta``: ``rho * f'(rho)``.

    Analytic checkpoints for ``f'(rho)``:
    - ``tau_sapo * (rho - 1) = 0``     -> ``s = 1/2`` -> ``f'(rho) = 1``
    - ``tau_sapo * (rho - 1) = ln(3)`` -> ``s = 3/4`` -> ``f'(rho) = 3/4``
    - ``tau_sapo * (rho - 1) = ln(7)`` -> ``s = 7/8`` -> ``f'(rho) = 7/16``
    """
    if tau_sapo <= 0.0:
        raise ValueError("tau_sapo must be strictly positive.")
    rho_arr = np.asarray(rho, dtype=np.float64)
    z = float(tau_sapo) * (rho_arr - 1.0)
    s = _sigmoid(z)
    f_val = (4.0 / float(tau_sapo)) * s
    f_prime = 4.0 * s * (1.0 - s)
    logp_grad_weight = rho_arr * f_prime
    return {
        "rho": rho_arr,
        "sigmoid": s,
        "f_rho": f_val,
        "f_prime_rho": f_prime,
        "logp_grad_weight": logp_grad_weight,
    }


def rloo_advantage(rewards: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute RLOO (REINFORCE Leave-One-Out) unbiased group advantages.

    For a prompt group of ``G >= 2`` rollout rewards ``r_1, ..., r_G``:
    ``b_{-j} = (sum_i r_i - r_j) / (G - 1)`` is independent of trajectory ``j``,
    yielding ``A_j^{RLOO} = r_j - b_{-j} = (G / (G - 1)) * (r_j - mean(r))``.
    """
    rew = np.asarray(rewards, dtype=np.float64)
    if rew.ndim != 1 or rew.size < 2 or not np.all(np.isfinite(rew)):
        raise ValueError("rewards must be a finite 1-D array with at least G >= 2 trajectories.")
    g = float(rew.size)
    total = float(np.sum(rew))
    leave_one_out_baseline = (total - rew) / (g - 1.0)
    return rew - leave_one_out_baseline


def reinforce_pp_advantage(
    rewards: Sequence[float] | np.ndarray,
    *,
    batch_mean: float | None = None,
    batch_std: float | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute REINFORCE++ global batch-whitened advantages.

    Unlike per-prompt group normalization (GRPO), REINFORCE++ normalizes rewards
    using global batch statistics ``(r - mu_batch) / (sigma_batch + eps)`` across
    all prompts/trajectories, avoiding tie-group collapse on single-prompt batches
    when other prompts in the batch carry reward variance.
    """
    rew = np.asarray(rewards, dtype=np.float64)
    if rew.size == 0 or not np.all(np.isfinite(rew)):
        raise ValueError("rewards must be a non-empty finite array.")
    if eps < 0.0:
        raise ValueError("eps must be >= 0.")
    mu = float(np.mean(rew)) if batch_mean is None else float(batch_mean)
    sigma = float(np.std(rew, ddof=0)) if batch_std is None else float(batch_std)
    if sigma <= 1e-12:
        return np.zeros_like(rew, dtype=np.float64)
    return (rew - mu) / (sigma + float(eps))


def rlvr_optimizer_step(
    method: str,
    logp_new: Sequence[np.ndarray],
    logp_old: Sequence[np.ndarray],
    rewards: Sequence[float] | np.ndarray,
    logp_ref: Sequence[np.ndarray] | None = None,
    eps_low: float | None = None,
    eps_high: float | None = None,
    beta_kl: float = 0.01,
    l_max: int | None = None,
    tau_pos: float = 1.0,
    tau_neg: float = 1.05,
    kl_mode: str = "reward_penalty",
) -> dict[str, object]:
    """Compute surrogate objective and exact ``dJ/d(logp_new)`` for 6 critic-free RLVR methods.

    Supported ``method`` values (case-insensitive):
    - ``"grpo"``: Symmetric clip (``eps=0.2``), ``ddof=0`` std-normalized advantage, ``1/|y_j|`` norm.
    - ``"dapo"``: Asymmetric clip-higher (``0.2 / 0.28``), dynamic tie-group drop, token-level mean.
    - ``"dr_grpo"`` / ``"dr.grpo"``: Unnormalized advantage ``r - mean(r)``, fixed ``1/L_max`` norm.
    - ``"gspo"``: Sequence-level geometric-mean ratio with narrow clip ``eps=4e-4``.
    - ``"cispo"``: ``sg(clip(rho)) * A * logp_new`` (capped weight, continuous non-zero gradient).
    - ``"sapo"``: Smooth soft-gate ``f(rho) * A`` with derivative ``rho * f'(rho) * A``.

    ``kl_mode`` controls objective sign convention:
    - ``"reward_penalty"`` (default): maximize ``J = J_surr - beta_kl * k3``.
    - ``"minimize_loss"``: minimize ``L = -J_surr + beta_kl * k3`` (exact negation of
      reward-maximization convention, adding ``+beta_kl * k3`` to the loss).
    """
    if kl_mode not in ("reward_penalty", "minimize_loss"):
        raise ValueError(
            f"Unsupported kl_mode={kl_mode!r}; expected 'reward_penalty' or 'minimize_loss'."
        )
    key = method.strip().lower().replace("-", "_").replace(".", "_")
    if key == "drgrpo":
        key = "dr_grpo"
    valid = {"grpo", "dapo", "dr_grpo", "gspo", "cispo", "sapo"}
    if key not in valid:
        raise ValueError(f"Unsupported RLVR method {method!r}; choose from {sorted(valid)}.")

    g_size = len(logp_new)
    if g_size == 0 or len(logp_old) != g_size:
        raise ValueError("logp_new and logp_old must be non-empty lists of equal group size.")
    rew = np.asarray(rewards, dtype=np.float64)
    if rew.shape != (g_size,):
        raise ValueError(f"rewards must have shape ({g_size},), got {rew.shape}.")

    new_seqs = [np.asarray(x, dtype=np.float64) for x in logp_new]
    old_seqs = [np.asarray(x, dtype=np.float64) for x in logp_old]
    lengths = [int(x.size) for x in new_seqs]
    if any(l <= 0 for l in lengths) or any(a.shape != b.shape for a, b in zip(new_seqs, old_seqs)):
        raise ValueError("Each sequence in logp_new/logp_old must be non-empty and match shapes.")

    if logp_ref is not None:
        ref_seqs = [np.asarray(x, dtype=np.float64) for x in logp_ref]
        if len(ref_seqs) != g_size or any(a.shape != b.shape for a, b in zip(new_seqs, ref_seqs)):
            raise ValueError("logp_ref shapes must match logp_new.")
    else:
        ref_seqs = None

    mean_r = float(np.mean(rew))
    std_r = float(np.std(rew, ddof=0))
    tie_group = std_r <= 1e-12

    # 1. Advantage construction
    if key == "dr_grpo":
        advantages = rew - mean_r
    else:
        advantages = np.zeros_like(rew) if tie_group else (rew - mean_r) / (std_r + 1e-8)

    # DAPO dynamic sampling drops zero-variance tie groups.
    dropped_tie_group = bool(key == "dapo" and tie_group)
    if dropped_tie_group:
        return {
            "method": key,
            "kl_mode": kl_mode,
            "dropped_tie_group": True,
            "advantages": advantages,
            "objective": 0.0,
            "kl_penalty": 0.0,
            "grads_logp_new": [np.zeros_like(x) for x in new_seqs],
            "active_ratio_count": 0,
            "eps_low": 0.2 if eps_low is None else float(eps_low),
            "eps_high": 0.28 if eps_high is None else float(eps_high),
        }

    # 2. Default clip bounds per method
    if key == "gspo":
        e_low = 4e-4 if eps_low is None else float(eps_low)
        e_high = 4e-4 if eps_high is None else float(eps_high)
    elif key in ("dapo", "cispo"):
        e_low = 0.2 if eps_low is None else float(eps_low)
        e_high = 0.28 if eps_high is None else float(eps_high)
    else:
        e_low = 0.2 if eps_low is None else float(eps_low)
        e_high = 0.2 if eps_high is None else float(eps_high)

    # 3. Sequence / token normalization denominators
    total_tokens = float(sum(lengths))
    fixed_l_max = float(max(lengths) if l_max is None else l_max)
    if fixed_l_max <= 0.0:
        raise ValueError("l_max must be positive.")

    obj_total = 0.0
    kl_total = 0.0
    grads: list[np.ndarray] = []
    ratios_out: list[np.ndarray] = []
    active_count = 0

    for j in range(g_size):
        ln_new = new_seqs[j]
        ln_old = old_seqs[j]
        a_j = float(advantages[j])
        l_j = float(lengths[j])

        if key == "dapo":
            token_scale = 1.0 / total_tokens
        elif key == "dr_grpo":
            token_scale = 1.0 / (float(g_size) * fixed_l_max)
        else:
            token_scale = 1.0 / (float(g_size) * l_j)

        if key == "gspo":
            # Sequence-level geometric mean ratio: s_j = exp(mean(logp_new - logp_old)).
            seq_log_ratio = float(np.mean(ln_new - ln_old))
            s_j = float(np.exp(np.clip(seq_log_ratio, -20.0, 20.0)))
            s_clip = float(np.clip(s_j, 1.0 - e_low, 1.0 + e_high))
            unclipped = s_j * a_j
            clipped = s_clip * a_j
            use_unclipped = unclipped <= clipped
            seq_surr = unclipped if use_unclipped else clipped
            # Total sequence contribution equals mean_t(seq_surr) / G.
            surr_j = seq_surr / float(g_size)
            # ds_j / d(ln_new_t) = s_j / l_j
            if use_unclipped:
                grad_j = np.full_like(ln_new, (s_j * a_j) / (float(g_size) * l_j))
                active_count += int(l_j)
            else:
                grad_j = np.zeros_like(ln_new)
            ratios_out.append(np.full_like(ln_new, s_j))
        else:
            rho = np.exp(np.clip(ln_new - ln_old, -20.0, 20.0))
            ratios_out.append(rho)
            if key in ("grpo", "dapo", "dr_grpo"):
                rho_clip = np.clip(rho, 1.0 - e_low, 1.0 + e_high)
                unclipped = rho * a_j
                clipped = rho_clip * a_j
                use_unclipped = unclipped <= clipped
                surr = np.where(use_unclipped, unclipped, clipped)
                surr_j = float(np.sum(surr)) * token_scale
                # d(rho * A)/d(ln_new) = rho * A when unclipped, else 0.
                grad_j = np.where(use_unclipped, rho * a_j, 0.0) * token_scale
                active_count += int(np.sum(use_unclipped))
            elif key == "cispo":
                # sg(clip(rho)) * A * ln_new: weight capped, gradient never zeroed out.
                w_cap = np.clip(rho, 1.0 - e_low, 1.0 + e_high)
                surr = w_cap * a_j * ln_new
                surr_j = float(np.sum(surr)) * token_scale
                grad_j = (w_cap * a_j) * token_scale
                active_count += int(l_j)
            else:
                # SAPO: f(rho) * A, gradient w.r.t. ln_new is rho * f'(rho) * A.
                tau_use = float(tau_pos if a_j > 0.0 else tau_neg)
                sapo_res = sapo_weight_and_grad(rho, tau_sapo=tau_use)
                surr = sapo_res["f_rho"] * a_j
                surr_j = float(np.sum(surr)) * token_scale
                grad_j = (sapo_res["logp_grad_weight"] * a_j) * token_scale
                active_count += int(l_j)

        if kl_mode == "minimize_loss":
            obj_total -= surr_j
            grad_j = -grad_j
        else:
            obj_total += surr_j

        # Optional KL k3 penalty:
        # - reward_penalty: J = J_surr - beta_kl * k3  (d(k3)/d(ln_new) = 1 - r_ref)
        # - minimize_loss:  L = -J_surr + beta_kl * k3
        if ref_seqs is not None and beta_kl > 0.0:
            r_ref = np.exp(np.clip(ref_seqs[j] - ln_new, -20.0, 20.0))
            k3_tok = r_ref - (ref_seqs[j] - ln_new) - 1.0
            kl_j = float(np.sum(k3_tok)) * token_scale
            kl_total += kl_j
            if kl_mode == "minimize_loss":
                obj_total += float(beta_kl) * kl_j
                grad_j = grad_j + float(beta_kl) * (1.0 - r_ref) * token_scale
            else:
                obj_total -= float(beta_kl) * kl_j
                grad_j = grad_j - float(beta_kl) * (1.0 - r_ref) * token_scale

        grads.append(grad_j)

    return {
        "method": key,
        "kl_mode": kl_mode,
        "dropped_tie_group": False,
        "advantages": advantages,
        "ratios": ratios_out,
        "objective": float(obj_total),
        "kl_penalty": float(kl_total),
        "grads_logp_new": grads,
        "active_ratio_count": active_count,
        "eps_low": e_low,
        "eps_high": e_high,
    }


def verify_first_minibatch_rho_unity(
    logp_old: Sequence[np.ndarray],
    rewards: Sequence[float] | np.ndarray,
    *,
    method: str = "grpo",
    clip_pairs: Sequence[tuple[float, float]] = ((0.2, 0.2), (0.2, 0.28), (0.05, 0.50)),
    beta_kl: float = 0.0,
) -> dict[str, object]:
    """Verify that on the first on-policy minibatch (``logp_new == logp_old``):

    1. Every importance sampling ratio satisfies ``rho == 1.0`` identically;
    2. All tokens remain strictly unclipped (clipping term is completely inactive);
    3. Varying ``(eps_low, eps_high)`` (e.g. symmetric GRPO vs DAPO Clip-Higher)
       produces exact zero difference in both objective and gradients, proving that
       PPO/GRPO/DAPO clipping only activates on subsequent off-policy minibatches.
    """
    old_seqs = [np.asarray(x, dtype=np.float64) for x in logp_old]
    new_seqs = [x.copy() for x in old_seqs]
    total_tokens = sum(int(x.size) for x in old_seqs)

    outputs = [
        rlvr_optimizer_step(
            method,
            logp_new=new_seqs,
            logp_old=old_seqs,
            rewards=rewards,
            eps_low=el,
            eps_high=eh,
            beta_kl=beta_kl,
        )
        for el, eh in clip_pairs
    ]

    ref_out = outputs[0]
    max_rho_err = max(
        float(np.max(np.abs(r - 1.0))) for r in ref_out["ratios"]
    )
    max_obj_diff = max(
        abs(float(o["objective"]) - float(ref_out["objective"])) for o in outputs[1:]
    ) if len(outputs) > 1 else 0.0
    max_grad_diff = 0.0
    for o in outputs[1:]:
        for g_ref, g_cur in zip(ref_out["grads_logp_new"], o["grads_logp_new"]):
            max_grad_diff = max(max_grad_diff, float(np.max(np.abs(g_cur - g_ref))))

    all_unclipped = all(int(o["active_ratio_count"]) == total_tokens for o in outputs)
    return {
        "method": ref_out["method"],
        "total_tokens": total_tokens,
        "max_rho_err": max_rho_err,
        "all_unclipped": all_unclipped,
        "clip_active": not all_unclipped,
        "max_obj_diff_across_clips": max_obj_diff,
        "max_grad_diff_across_clips": max_grad_diff,
        "objective": float(ref_out["objective"]),
        "grads_logp_new": ref_out["grads_logp_new"],
    }


def run_demo() -> dict[str, object]:
    """Run Ch25 KL k3 direction check, SAPO analytic checkpoints, and 6-optimizer comparison."""
    kl_res = kl_k3_grad_check(p_probs=[0.75, 0.25], q_probs=[0.5, 0.5])

    # SAPO analytic checkpoints at tau=1: rho in {1, 1 + ln(3), 1 + ln(7)}.
    rhos = np.array([1.0, 1.0 + np.log(3.0), 1.0 + np.log(7.0)], dtype=np.float64)
    sapo_pts = sapo_weight_and_grad(rhos, tau_sapo=1.0)

    # Compare all 6 optimizers on a 4-sequence group with an out-of-clip token ratio (1.5).
    logp_old = [
        np.array([-1.0, -1.0, -1.0]),
        np.array([-1.0, -1.0]),
        np.array([-1.0, -1.0, -1.0, -1.0]),
        np.array([-1.0, -1.0]),
    ]
    # Sequence 0 has ratio exp(0.4055) ~= 1.5 > 1.28 on token 0 to expose clipping differences.
    logp_new = [
        np.array([-1.0 + np.log(1.5), -1.0 + 0.05, -1.0 - 0.02]),
        np.array([-1.0 + 0.01, -1.0 - 0.01]),
        np.array([-1.0 - 0.03, -1.0 + 0.02, -1.0 - 0.01, -1.0 + 0.01]),
        np.array([-1.0 - 0.02, -1.0 + 0.01]),
    ]
    rewards = np.array([1.0, 0.5, -1.0, -0.5], dtype=np.float64)

    summary = {}
    for m in ("grpo", "dapo", "dr_grpo", "gspo", "cispo", "sapo"):
        out = rlvr_optimizer_step(
            m,
            logp_new=logp_new,
            logp_old=logp_old,
            rewards=rewards,
            logp_ref=logp_old,
            beta_kl=0.0,
        )
        summary[m] = {
            "objective": float(out["objective"]),
            "seq0_tok0_grad": float(out["grads_logp_new"][0][0]),
            "eps_high": float(out["eps_high"]),
        }

    return {
        "kernel_id": "G35",
        "kl_k3_autodiff_grad": float(kl_res["fd_k3_autodiff_grad"]),
        "kl_forward_analytic_grad": float(kl_res["analytic_forward_kl_grad"]),
        "kl_sg_reverse_grad": float(kl_res["fd_sg_reverse_kl_grad"]),
        "kl_reverse_analytic_grad": float(kl_res["analytic_reverse_kl_grad"]),
        "sapo_f_rho": [float(v) for v in sapo_pts["f_rho"]],
        "sapo_f_prime_rho": [float(v) for v in sapo_pts["f_prime_rho"]],
        "optimizers": summary,
    }


if __name__ == "__main__":
    print(run_demo())
