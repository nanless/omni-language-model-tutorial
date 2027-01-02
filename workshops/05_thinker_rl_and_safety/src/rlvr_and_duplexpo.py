"""Workshop 5 (WS05-02 & WS05-03): Six RLVR optimizers, KL k3, CF-Gate, Step-Audio-R1 MGRD & DuplexPO."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    s = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def kl_k3_stopgrad_loss_and_grad(
    logits: np.ndarray,
    p_ref: np.ndarray,
    *,
    eps_fd: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate Schulman unbiased positive-definite KL k3 surrogate & central finite-diff gradient.

    For fixed rollout sampling weights ``w = stop_grad(p_theta)``:
        L_k3(z) = sum_i w_i * (p_ref_i / p_theta_i(z) - 1 - log(p_ref_i / p_theta_i(z)))
    Its exact analytical gradient w.r.t. logits ``z`` is ``p_theta - p_ref``.
    At ``p_theta = [0.75, 0.25]`` with uniform ``p_ref = [0.5, 0.5]``, ``dL/dz_0 = +0.25``.
    """
    z = np.asarray(logits, dtype=np.float64)
    q = np.asarray(p_ref, dtype=np.float64)
    p = _softmax(z)
    w = p.copy()  # stop-gradient rollout sampling distribution

    def _surrogate(z_in: np.ndarray) -> float:
        p_in = _softmax(z_in)
        ratio = q / p_in
        k3 = ratio - 1.0 - np.log(ratio)
        return float(np.sum(w * k3))

    loss_val = _surrogate(z)
    analytic_grad = p - q
    fd_grad = np.zeros_like(z)
    for i in range(len(z)):
        dz = np.zeros_like(z)
        dz[i] = eps_fd
        fd_grad[i] = (_surrogate(z + dz) - _surrogate(z - dz)) / (2.0 * eps_fd)

    return {
        "p_theta": p.tolist(),
        "p_ref": q.tolist(),
        "kl_k3": float(loss_val),
        "analytic_grad": analytic_grad.tolist(),
        "finite_diff_grad": fd_grad.tolist(),
        "max_grad_err": float(np.max(np.abs(analytic_grad - fd_grad))),
    }


def sapo_soft_gate(ratio: np.ndarray, tau: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """SAPO smooth surrogate f_tau(r) = (4/tau)*sigmoid(tau*(r-1)) and exact derivative gate.

    Gate g_tau(r) = df/dr = 4 * sigma(z) * (1 - sigma(z)) where z = tau*(r - 1).
    At z in {0, ln 3, ln 7}, g_tau(r) equals exact rational values {1, 3/4, 7/16}.
    """
    r = np.asarray(ratio, dtype=np.float64)
    z = tau * (r - 1.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    f_val = (4.0 / tau) * sig
    gate = 4.0 * sig * (1.0 - sig)
    return f_val, gate


def evaluate_six_rlvr_optimizers() -> dict[str, Any]:
    """Verify GRPO, Dr.GRPO, DAPO, GSPO, CISPO, and SAPO mathematical contracts."""
    # 1) KL k3 finite-difference check at p_theta=[0.75, 0.25], p_ref=[0.5, 0.5] -> grad[0] = +0.25
    z_k3 = np.array([np.log(3.0), 0.0], dtype=np.float64)
    k3_res = kl_k3_stopgrad_loss_and_grad(z_k3, np.array([0.5, 0.5]))

    # 2) GRPO vs Dr.GRPO length-bias elimination
    rewards = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lengths = np.array([4, 16, 4, 16], dtype=np.float64)
    mu, std = float(np.mean(rewards)), float(np.std(rewards))
    adv_grpo = (rewards - mu) / (std + 1e-8)
    per_token_weight_grpo = adv_grpo / lengths  # length-biased: 4x smaller on 16-token seq
    l_max = 16.0
    adv_drgrpo = rewards - mu  # unbiased advantage without std division
    per_token_weight_drgrpo = adv_drgrpo / l_max  # constant per-token weight regardless of length

    # 3) DAPO Clip-Higher asymmetric bounds [1 - 0.20, 1 + 0.28] + dynamic zero-variance filter
    dapo_low, dapo_high = 0.80, 1.28
    r_probe = np.array([0.75, 1.24, 1.35], dtype=np.float64)
    dapo_clipped = np.clip(r_probe, dapo_low, dapo_high)
    dapo_drop_zero_var = bool(np.std([1.0, 1.0, 1.0, 1.0]) == 0.0)

    # 4) GSPO sequence-level geometric mean ratio with tight eps = 4e-4
    gspo_eps = 4e-4
    delta_logp_seq = np.array([0.0002, 0.0002, 0.0002, 0.0002], dtype=np.float64)
    seq_ratio_ok = float(np.exp(np.mean(delta_logp_seq)))
    delta_logp_drift = np.array([0.0010, 0.0010, 0.0010, 0.0010], dtype=np.float64)
    seq_ratio_drift = float(np.exp(np.mean(delta_logp_drift)))
    gspo_clipped_ok = float(np.clip(seq_ratio_ok, 1.0 - gspo_eps, 1.0 + gspo_eps))
    gspo_clipped_drift = float(np.clip(seq_ratio_drift, 1.0 - gspo_eps, 1.0 + gspo_eps))

    # 5) CISPO preserves non-zero log-prob gradient even when ratio exceeds clip bound
    r_extreme = 1.45
    adv_pos = 0.5
    ppo_grad_coeff = 0.0  # clipped out in standard PPO/GRPO when r > 1+eps and A > 0
    cispo_grad_coeff = float(np.clip(r_extreme, 0.8, 1.2) * adv_pos)

    # 6) SAPO smooth gate exact values {1, 3/4, 7/16} at z in {0, ln 3, ln 7}
    tau = 4.0
    r_sapo = np.array([1.0, 1.0 + np.log(3.0) / tau, 1.0 + np.log(7.0) / tau], dtype=np.float64)
    f_sapo, gate_sapo = sapo_soft_gate(r_sapo, tau=tau)
    h = 1e-6
    f_plus, _ = sapo_soft_gate(r_sapo + h, tau=tau)
    f_minus, _ = sapo_soft_gate(r_sapo - h, tau=tau)
    gate_sapo_fd = (f_plus - f_minus) / (2.0 * h)

    return {
        "kl_k3": k3_res,
        "grpo": {"per_token_weights": per_token_weight_grpo.tolist()},
        "dr_grpo": {
            "per_token_weights": per_token_weight_drgrpo.tolist(),
            "length_bias_eliminated": bool(abs(per_token_weight_drgrpo[0] - per_token_weight_drgrpo[1]) < 1e-12),
        },
        "dapo": {
            "clip_bounds": [dapo_low, dapo_high],
            "clipped_probe": dapo_clipped.tolist(),
            "drops_zero_variance_group": dapo_drop_zero_var,
        },
        "gspo": {
            "eps": gspo_eps,
            "seq_ratio_within": seq_ratio_ok,
            "seq_ratio_within_clipped": gspo_clipped_ok,
            "seq_ratio_drift": seq_ratio_drift,
            "seq_ratio_drift_clipped": gspo_clipped_drift,
        },
        "cispo": {
            "ppo_grad_coeff_at_clip": ppo_grad_coeff,
            "cispo_grad_coeff_at_clip": cispo_grad_coeff,
        },
        "sapo": {
            "tau": tau,
            "ratios": r_sapo.tolist(),
            "f_values": f_sapo.tolist(),
            "gate_analytic": gate_sapo.tolist(),
            "gate_finite_diff": gate_sapo_fd.tolist(),
            "max_gate_fd_err": float(np.max(np.abs(gate_sapo - gate_sapo_fd))),
        },
    }


def apply_cf_gate_counterfactual_reward(
    audio_rewards: Sequence[float],
    counterfactual_correct: Sequence[bool],
    *,
    theta_grd: float = 0.50,
    theta_delta_p: float = 0.25,
    p_audio: Sequence[float] | None = None,
    p_muted: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Engineering CF-Gate: strip positive rewards from audio-blind text shortcuts.

    Distinction vs. Step-Audio-R1 (arXiv:2511.15848) MGRD:
      - ``CF-Gate`` (this function) is an engineering counterfactual audio-masking gate
        (unified defaults ``theta_grd=0.50``, ``theta_delta_p=0.25``) that zeroes out
        positive rewards when a trajectory stays correct or overly confident without audio.
      - True Step-Audio-R1 ``MGRD`` (see :func:`evaluate_step_audio_r1_mgrd_filter`) is a
        ``pass@8 in [3, 6]`` difficulty filter paired with ``0.8 * Acc + 0.2 * Fmt`` reward.

    Example: ``[+1, +1, -1, -1]`` with ``[False, True, False, False]`` -> ``[+1, 0, -1, -1]``.
    """
    if len(audio_rewards) != len(counterfactual_correct):
        raise ValueError("audio_rewards and counterfactual_correct must have equal length")
    if (p_audio is None) != (p_muted is None):
        raise ValueError("p_audio and p_muted must be provided together or both omitted")
    if p_audio is not None and len(p_audio) != len(audio_rewards):
        raise ValueError("p_audio and p_muted must match audio_rewards length")

    adjusted: list[float] = []
    stripped_indices: list[int] = []
    for idx, (r, blind_ok) in enumerate(zip(audio_rewards, counterfactual_correct)):
        val = float(r)
        if val > 0.0:
            r_masked = val if bool(blind_ok) else 0.0
            grd = (val - r_masked) / max(val, 1e-6)
            delta_p = (
                max(0.0, float(p_audio[idx]) - float(p_muted[idx]))
                if p_audio is not None and p_muted is not None
                else (0.0 if bool(blind_ok) else 1.0)
            )
            if bool(blind_ok) or grd < theta_grd or delta_p < theta_delta_p:
                adjusted.append(0.0)
                stripped_indices.append(idx)
            else:
                adjusted.append(val)
        else:
            adjusted.append(val)
    return {
        "gate_type": "cf_gate_engineering",
        "theta_grd": float(theta_grd),
        "theta_delta_p": float(theta_delta_p),
        "raw_rewards": [float(r) for r in audio_rewards],
        "adjusted_rewards": adjusted,
        "stripped_indices": stripped_indices,
        "stripped_count": len(stripped_indices),
    }


def evaluate_step_audio_r1_mgrd_filter(
    pass_at_8_counts: Sequence[int],
    acc_scores: Sequence[float],
    fmt_scores: Sequence[float],
) -> dict[str, Any]:
    """Step-Audio-R1 (arXiv:2511.15848) true MGRD: pass@8 in [3, 6] & 0.8*Acc + 0.2*Fmt."""
    if not (len(pass_at_8_counts) == len(acc_scores) == len(fmt_scores)):
        raise ValueError("pass_at_8_counts, acc_scores, and fmt_scores must have equal length")
    kept_indices = [i for i, c in enumerate(pass_at_8_counts) if 3 <= int(c) <= 6]
    dropped_indices = [i for i, c in enumerate(pass_at_8_counts) if not (3 <= int(c) <= 6)]
    composite_rewards = [
        round(0.8 * float(a) + 0.2 * float(f), 6) for a, f in zip(acc_scores, fmt_scores)
    ]
    return {
        "paper_arxiv_id": "2511.15848",
        "pass_at_8_range": [3, 6],
        "kept_indices": kept_indices,
        "dropped_indices": dropped_indices,
        "reward_formula": "0.8 * Acc + 0.2 * Fmt",
        "composite_rewards": composite_rewards,
    }


def apply_mgrd_counterfactual_reward(
    audio_rewards: Sequence[float],
    counterfactual_correct: Sequence[bool],
) -> dict[str, Any]:
    """Backward-compatible alias for :func:`apply_cf_gate_counterfactual_reward`.

    Note: This implements the engineering counterfactual audio-masking gate ``CF-Gate``
    (default ``theta_grd=0.50``, ``theta_delta_p=0.25``), not Step-Audio-R1 (2511.15848)
    ``pass@8 in [3, 6]`` MGRD filtering.
    """
    return apply_cf_gate_counterfactual_reward(audio_rewards, counterfactual_correct)


def compute_duplexpo_key_window_gradients(
    logp_chosen: np.ndarray,
    logp_rejected: np.ndarray,
    key_window: tuple[int, int] = (10, 14),
    beta: float = 0.2,
) -> dict[str, Any]:
    """Compute per-frame DuplexPO gradients restricted strictly to ``key_window = [start, end)``."""
    lc = np.asarray(logp_chosen, dtype=np.float64)
    lr = np.asarray(logp_rejected, dtype=np.float64)
    if lc.shape != lr.shape or lc.ndim != 1:
        raise ValueError("logp_chosen and logp_rejected must be 1D arrays of equal length")
    n_frames = len(lc)
    start, end = key_window
    if not (0 <= start < end <= n_frames):
        raise ValueError(f"Invalid key_window {key_window} for {n_frames} frames")

    mask = np.zeros(n_frames, dtype=np.float64)
    mask[start:end] = 1.0
    margin = float(beta * np.sum(mask * (lc - lr)))
    # Loss = -log sigmoid(margin) -> dL/dmargin = -(1 - sigmoid(margin))
    sig = float(1.0 / (1.0 + np.exp(-margin)))
    d_margin = -(1.0 - sig)
    grad_chosen = d_margin * beta * mask
    grad_rejected = -d_margin * beta * mask
    active_frames = [i for i, g in enumerate(grad_chosen) if abs(g) > 0.0]

    return {
        "n_frames": n_frames,
        "key_window": [start, end],
        "margin": round(margin, 6),
        "loss": round(float(-np.log(sig + 1e-15)), 6),
        "grad_chosen": grad_chosen.tolist(),
        "grad_rejected": grad_rejected.tolist(),
        "active_frames": active_frames,
    }
