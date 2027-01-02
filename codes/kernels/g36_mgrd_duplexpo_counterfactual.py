"""G36 (Ch26): Step-Audio-R1 True MGRD Filter, CF-Gate Counterfactual Audio-Blind Dual-Gate,
ATAR & DuplexPO Critical-Window Mask.

Pure-NumPy standalone teaching kernel demonstrating:
1. Step-Audio-R1 true MGRD (Modality-Grounded Reasoning Distillation, arXiv:2511.15848):
   - ``step_audio_r1_true_mgrd_filter``: difficulty-band filtering ``pass@8 in [3, 6]``
     and composite verifiable reward ``R = 0.8 * Acc + 0.2 * Fmt``.
2. CF-Gate counterfactual audio-blind dual-gate anti-shortcut plugin
   (``cf_gate_counterfactual_reward(..., theta_delta_p=0.25, theta_grd=0.50)``;
   legacy compatibility alias ``mgrd_counterfactual_gate`` retained):
   - Suppresses text-shortcut trajectories that still score positively when audio is blinded.
   - Worked 4-trajectory example: ``[+1, +1, -1, -1] -> [+1, 0, -1, -1]``.
3. ATAR (Audio-to-Text Attribution Ratio) quantification of true acoustic reliance vs
   text-shortcut contamination.
4. DuplexPO dynamic critical-window gradient mask:
   - On a 20-frame turn-taking rollout, only critical window frames ``10..13`` (inclusive)
     receive policy gradient updates; all non-critical frames have exact ``0.0`` policy gradient.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_atar_metrics(
    rewards_audio: Sequence[float] | np.ndarray,
    rewards_blind: Sequence[float] | np.ndarray,
) -> dict[str, float | int]:
    """Compute ATAR (Audio-Text Attribution Ratio) from paired audio vs audio-blind rewards.

    A trajectory is counted as:
    - ``surface_positive`` if ``r_audio > 0``;
    - ``grounded_positive`` if ``r_audio > 0`` and ``r_blind < r_audio`` (degrades when blinded);
    - ``shortcut_positive`` if ``r_audio > 0`` and ``r_blind >= r_audio`` (succeeds without audio).
    """
    r_aud = np.asarray(rewards_audio, dtype=np.float64)
    r_bld = np.asarray(rewards_blind, dtype=np.float64)
    if r_aud.ndim != 1 or r_aud.shape != r_bld.shape or r_aud.size == 0:
        raise ValueError("rewards_audio and rewards_blind must be non-empty 1-D arrays of equal shape.")

    surface_pos = r_aud > 0.0
    grounded_pos = surface_pos & (r_bld < r_aud)
    shortcut_pos = surface_pos & (r_bld >= r_aud)

    n_surface = int(np.sum(surface_pos))
    n_grounded = int(np.sum(grounded_pos))
    n_shortcut = int(np.sum(shortcut_pos))
    atar = float(n_grounded / n_surface) if n_surface > 0 else 0.0
    counterfactual_delta = float(np.mean(r_aud - r_bld))

    return {
        "n_surface_positive": n_surface,
        "n_grounded_positive": n_grounded,
        "n_shortcut_positive": n_shortcut,
        "atar": atar,
        "shortcut_rate": float(n_shortcut / n_surface) if n_surface > 0 else 0.0,
        "mean_counterfactual_delta": counterfactual_delta,
    }


def step_audio_r1_true_mgrd_filter(
    pass_counts: Sequence[int] | np.ndarray,
    *,
    k: int = 8,
    min_pass: int = 3,
    max_pass: int = 6,
    acc_scores: Sequence[float] | np.ndarray | None = None,
    fmt_scores: Sequence[float] | np.ndarray | None = None,
) -> dict[str, object]:
    """Step-Audio-R1 (arXiv:2511.15848) true MGRD ``pass@k`` filter and ``0.8*Acc + 0.2*Fmt`` reward.

    In the original Step-Audio-R1 MGRD pipeline:
    - Each prompt is rolled out ``k = 8`` times and kept iff ``min_pass <= pass_count <= max_pass``
      (default ``pass@8 in [3, 6]``), discarding trivially saturated prompts (7, 8) and
      unsolvable prompts (0, 1, 2).
    - When accuracy and format indicators are supplied, computes the exact verifiable reward
      ``R = 0.8 * Acc + 0.2 * Fmt``.
    """
    counts = np.asarray(pass_counts, dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("pass_counts must be a non-empty 1-D integer array.")
    k_int = int(k)
    lo = int(min_pass)
    hi = int(max_pass)
    if k_int < 1 or not (0 <= lo <= hi <= k_int):
        raise ValueError(f"Invalid pass@k bounds: k={k_int}, min_pass={lo}, max_pass={hi}.")
    if np.any(counts < 0) or np.any(counts > k_int):
        raise ValueError(f"All pass_counts must lie in [0, {k_int}].")

    keep_mask = (counts >= lo) & (counts <= hi)
    too_hard_mask = counts < lo
    too_easy_mask = counts > hi

    rewards: np.ndarray | None = None
    kept_rewards: np.ndarray | None = None
    if acc_scores is not None or fmt_scores is not None:
        if acc_scores is None or fmt_scores is None:
            raise ValueError("acc_scores and fmt_scores must both be provided or both be None.")
        acc = np.asarray(acc_scores, dtype=np.float64)
        fmt = np.asarray(fmt_scores, dtype=np.float64)
        if acc.shape != counts.shape or fmt.shape != counts.shape:
            raise ValueError("acc_scores and fmt_scores must match pass_counts shape.")
        if not (np.all(np.isfinite(acc)) and np.all(np.isfinite(fmt))):
            raise ValueError("acc_scores and fmt_scores must contain finite values.")
        rewards = 0.8 * acc + 0.2 * fmt
        kept_rewards = rewards[keep_mask]

    return {
        "k": k_int,
        "min_pass": lo,
        "max_pass": hi,
        "pass_counts": counts,
        "pass_rates": counts.astype(np.float64) / float(k_int),
        "keep_mask": keep_mask,
        "kept_indices": np.flatnonzero(keep_mask).tolist(),
        "too_hard_mask": too_hard_mask,
        "too_easy_mask": too_easy_mask,
        "n_total": int(counts.size),
        "n_kept": int(np.sum(keep_mask)),
        "n_too_hard": int(np.sum(too_hard_mask)),
        "n_too_easy": int(np.sum(too_easy_mask)),
        "keep_rate": float(np.mean(keep_mask)),
        "rewards": rewards,
        "kept_rewards": kept_rewards,
    }


def cf_gate_counterfactual_reward(
    rewards_audio: Sequence[float] | np.ndarray,
    rewards_blind: Sequence[float] | np.ndarray,
    acoustic_grounding: Sequence[float] | np.ndarray | None = None,
    *,
    theta_delta_p: float = 0.25,
    theta_grd: float = 0.50,
    delta_p: Sequence[float] | np.ndarray | None = None,
    strict_cf: bool = False,
) -> dict[str, object]:
    """CF-Gate engineering counterfactual audio-blind dual-gate reward plugin.

    Unified dual-threshold anti-shortcut gate for positive-reward trajectories
    (``r_audio > 0``):
    - Gate 1 (Counterfactual audio-blind drop): ``cf_drop >= theta_delta_p``
      (default ``theta_delta_p = 0.25``; uses ``delta_p`` if supplied, else
      ``rewards_audio - rewards_blind``; strict ``>`` when ``strict_cf=True``).
    - Gate 2 (Acoustic grounding score, when supplied):
      ``acoustic_grounding >= theta_grd`` (default ``theta_grd = 0.50``).

    Positive trajectories failing either gate have their reward zeroed (``0.0``),
    while negative trajectories retain their negative penalty unchanged.
    """
    r_aud = np.asarray(rewards_audio, dtype=np.float64)
    r_bld = np.asarray(rewards_blind, dtype=np.float64)
    if r_aud.ndim != 1 or r_aud.shape != r_bld.shape or r_aud.size == 0:
        raise ValueError("rewards_audio and rewards_blind must be non-empty 1-D arrays of equal shape.")

    if delta_p is not None:
        cf_drop = np.asarray(delta_p, dtype=np.float64)
        if cf_drop.shape != r_aud.shape:
            raise ValueError("delta_p must match rewards_audio shape.")
    else:
        cf_drop = r_aud - r_bld

    if strict_cf or float(theta_delta_p) == 0.0:
        gate_cf = cf_drop > float(theta_delta_p)
    else:
        gate_cf = cf_drop >= float(theta_delta_p)

    if acoustic_grounding is not None:
        g_score = np.asarray(acoustic_grounding, dtype=np.float64)
        if g_score.shape != r_aud.shape:
            raise ValueError("acoustic_grounding must match rewards_audio shape.")
        gate_ground = g_score >= float(theta_grd)
    else:
        gate_ground = np.ones_like(r_aud, dtype=bool)

    dual_pass = gate_cf & gate_ground
    # Only positive rewards are gated; negative rewards remain negative penalties.
    gated_rewards = np.where((r_aud > 0.0) & (~dual_pass), 0.0, r_aud)

    def _group_adv(r: np.ndarray) -> np.ndarray:
        std = float(np.std(r, ddof=0))
        if std <= 1e-12:
            return np.zeros_like(r)
        return (r - float(np.mean(r))) / std

    adv_before = _group_adv(r_aud)
    adv_after = _group_adv(gated_rewards)
    atar_info = compute_atar_metrics(r_aud, r_bld)

    return {
        "rewards_audio": r_aud,
        "rewards_blind": r_bld,
        "cf_drop": cf_drop,
        "theta_delta_p": float(theta_delta_p),
        "theta_grd": float(theta_grd),
        "gate_counterfactual": gate_cf,
        "gate_grounding": gate_ground,
        "dual_gate_pass": dual_pass,
        "gated_rewards": gated_rewards,
        "advantages_before": adv_before,
        "advantages_after": adv_after,
        "atar": float(atar_info["atar"]),
        "n_suppressed_shortcuts": int(np.sum((r_aud > 0.0) & (~dual_pass))),
    }


def mgrd_counterfactual_gate(
    rewards_audio: Sequence[float] | np.ndarray,
    rewards_blind: Sequence[float] | np.ndarray,
    acoustic_grounding: Sequence[float] | np.ndarray | None = None,
    grounding_threshold: float = 0.5,
    min_counterfactual_drop: float = 1e-9,
) -> dict[str, object]:
    """Legacy compatibility alias for ``cf_gate_counterfactual_reward``.

    Erratum note:
        In Step-Audio-R1 (arXiv:2511.15848), MGRD specifically denotes
        Modality-Grounded Reasoning Distillation with ``pass@8 in [3, 6]``
        filtering and ``R = 0.8 * Acc + 0.2 * Fmt`` (implemented in
        ``step_audio_r1_true_mgrd_filter``). The counterfactual audio-blind
        dual-gate engineering plugin is canonically named
        ``cf_gate_counterfactual_reward(..., theta_delta_p=0.25, theta_grd=0.50)``.
        This alias is preserved with its original signature and defaults to keep
        all existing callers and tests backward-compatible.
    """
    return cf_gate_counterfactual_reward(
        rewards_audio=rewards_audio,
        rewards_blind=rewards_blind,
        acoustic_grounding=acoustic_grounding,
        theta_delta_p=float(min_counterfactual_drop),
        theta_grd=float(grounding_threshold),
        strict_cf=True,
    )


def duplexpo_window_grad_mask(
    num_frames: int,
    critical_start: int,
    critical_end: int,
    raw_frame_grads: Sequence[float] | np.ndarray,
    advantage: float = 1.0,
    kl_weight: float = 0.0,
    kl_grads: Sequence[float] | np.ndarray | None = None,
) -> dict[str, object]:
    """Apply DuplexPO dynamic critical-window gradient mask on frame-level gradients.

    Parameters
    ----------
    num_frames:
        Total number of dialogue frames (e.g. ``20``, indexed ``0..19``).
    critical_start, critical_end:
        Inclusive frame indices ``[critical_start, critical_end]`` of the turn-taking /
        barge-in critical window (e.g. ``10..13``).
    raw_frame_grads:
        Per-frame log-probability gradients, shape ``(num_frames,)`` or ``(num_frames, D)``.
    advantage:
        Scalar trajectory FCDR advantage multiplying masked policy gradients.
    kl_weight:
        Optional global KL anchoring weight outside and inside the window.
    kl_grads:
        Optional per-frame KL gradients with same shape as ``raw_frame_grads``.
    """
    n = int(num_frames)
    if n <= 0:
        raise ValueError("num_frames must be positive.")
    s, e = int(critical_start), int(critical_end)
    if not (0 <= s <= e < n):
        raise ValueError(f"Invalid critical window [{s}, {e}] for num_frames={n}.")

    raw = np.asarray(raw_frame_grads, dtype=np.float64)
    if raw.shape[0] != n:
        raise ValueError(f"raw_frame_grads first dimension {raw.shape[0]} != num_frames {n}.")

    frame_idx = np.arange(n, dtype=np.int64)
    mask_1d = ((frame_idx >= s) & (frame_idx <= e)).astype(np.float64)
    broadcast_shape = (n,) + (1,) * (raw.ndim - 1)
    mask_b = mask_1d.reshape(broadcast_shape)

    policy_grads = mask_b * float(advantage) * raw
    non_critical_mask = mask_1d == 0.0
    non_critical_max_abs = (
        float(np.max(np.abs(policy_grads[non_critical_mask])))
        if np.any(non_critical_mask)
        else 0.0
    )

    if kl_grads is not None and kl_weight != 0.0:
        kl_arr = np.asarray(kl_grads, dtype=np.float64)
        if kl_arr.shape != raw.shape:
            raise ValueError("kl_grads must match raw_frame_grads shape.")
        total_grads = policy_grads - float(kl_weight) * kl_arr
    else:
        total_grads = policy_grads.copy()

    return {
        "mask": mask_1d,
        "active_frames": frame_idx[mask_1d > 0.0].tolist(),
        "n_active_frames": int(np.sum(mask_1d > 0.0)),
        "policy_grads": policy_grads,
        "total_grads": total_grads,
        "non_critical_policy_grad_max_abs": non_critical_max_abs,
    }


def run_demo() -> dict[str, object]:
    """Run Ch26 MGRD 4-trajectory shortcut suppression & 20-frame DuplexPO window demo."""
    # 1. MGRD 4-trajectory worked example: [+1, +1, -1, -1] -> [+1, 0, -1, -1].
    # Traj 0: grounded (+1 audio, -1 blind). Traj 1: text shortcut (+1 audio, +1 blind).
    # Traj 2 & 3: wrong (-1 audio, -1 blind).
    mgrd_res = mgrd_counterfactual_gate(
        rewards_audio=[1.0, 1.0, -1.0, -1.0],
        rewards_blind=[-1.0, 1.0, -1.0, -1.0],
        acoustic_grounding=[0.90, 0.25, 0.40, 0.30],
        grounding_threshold=0.5,
    )

    # 2. DuplexPO 20-frame rollout with critical window 10..13 (inclusive).
    rng = np.random.default_rng(202636)
    raw_grads = rng.standard_normal((20, 4))
    duplex_res = duplexpo_window_grad_mask(
        num_frames=20,
        critical_start=10,
        critical_end=13,
        raw_frame_grads=raw_grads,
        advantage=1.25,
    )

    return {
        "kernel_id": "G36",
        "rewards_before": [float(v) for v in mgrd_res["rewards_audio"]],
        "rewards_after": [float(v) for v in mgrd_res["gated_rewards"]],
        "atar": float(mgrd_res["atar"]),
        "n_suppressed_shortcuts": int(mgrd_res["n_suppressed_shortcuts"]),
        "duplex_active_frames": duplex_res["active_frames"],
        "non_critical_policy_grad_max_abs": float(
            duplex_res["non_critical_policy_grad_max_abs"]
        ),
    }


if __name__ == "__main__":
    print(run_demo())
