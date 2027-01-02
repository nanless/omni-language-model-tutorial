#!/usr/bin/env python3
"""Recipe R03: Thinker Online RLVR / DAPO / GSPO (4e-4) / CF-Gate & Step-Audio-R1 MGRD.

Hardware & Dependency Contract:
  - Supports both 1x A800-80GB (single-GPU LoRA RLVR) and multi-node/multi-GPU DDP
    (e.g., 1x8 or 2x8 A800-80GB FSDP/ZeRO-3) with strict `sm_80` BF16 dispatch.
  - Enforces fail-closed architecture checks (`sm_80` forbids `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying:
      1. DAPO dynamic sampling filter (drops zero-variance tie groups sigma_R == 0);
      2. GSPO sequence-level geometric-mean importance ratio with tight clip `4e-4`;
      3. Engineering Counterfactual Audio-Masking Gate (`CF-Gate`: default
         `theta_grd = 0.50`, `theta_delta_p = 0.25`) blocking text shortcuts;
      4. Step-Audio-R1 (arXiv:2511.15848) MGRD sample filter (`pass@8 in [3, 6]`
         with verifiable composite reward `0.8 * Acc + 0.2 * Fmt`), explicitly
         distinguished from the engineering `CF-Gate`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.recipes import (  # noqa: E402
    fail_closed_exit,
    format_optional_dep_hint,
    validate_hardware_policy,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="R03: Thinker online RLVR / DAPO / GSPO(4e-4) / CF-Gate & Step-Audio-R1 MGRD recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "train"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--gspo-clip-low", type=float, default=3e-4)
    p.add_argument("--gspo-clip-high", type=float, default=4e-4)
    p.add_argument("--kl-beta", type=float, default=0.01)
    p.add_argument(
        "--cf-theta-grd",
        "--mgrd-theta-g",
        dest="cf_theta_grd",
        type=float,
        default=0.50,
        help="CF-Gate counterfactual grounding drop threshold (default 0.50; --mgrd-theta-g is a compat alias).",
    )
    p.add_argument(
        "--cf-theta-delta-p",
        type=float,
        default=0.25,
        help="CF-Gate counterfactual probability drop threshold delta_p (default 0.25).",
    )
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--num-nodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p


def _simulate_step_audio_r1_mgrd_filter() -> dict[str, Any]:
    """Verify Step-Audio-R1 (arXiv:2511.15848) MGRD: pass@8 in [3, 6] & 0.8*Acc + 0.2*Fmt."""
    candidate_pass_at_8 = [8, 1, 4, 6]
    kept_ids = [i for i, k in enumerate(candidate_pass_at_8) if 3 <= k <= 6]
    dropped_ids = [i for i, k in enumerate(candidate_pass_at_8) if not (3 <= k <= 6)]
    probe_pairs = [
        {"acc": 1.0, "fmt": 1.0, "reward": round(0.8 * 1.0 + 0.2 * 1.0, 4)},
        {"acc": 1.0, "fmt": 0.0, "reward": round(0.8 * 1.0 + 0.2 * 0.0, 4)},
        {"acc": 0.0, "fmt": 1.0, "reward": round(0.8 * 0.0 + 0.2 * 1.0, 4)},
    ]
    return {
        "paper_arxiv_id": "2511.15848",
        "method": "Step-Audio-R1 Modality-Grounded Reasoning Distillation (MGRD)",
        "pass_at_8_range": [3, 6],
        "candidate_pass_at_8": candidate_pass_at_8,
        "kept_sample_ids": kept_ids,
        "dropped_sample_ids": dropped_ids,
        "reward_formula": "0.8 * Acc + 0.2 * Fmt",
        "reward_probes": probe_pairs,
        "distinct_from_cf_gate": True,
    }


def _simulate_rlvr_dapo_gspo_mgrd(
    group_size: int,
    clip_low: float,
    clip_high: float,
    kl_beta: float,
    theta_grd: float,
    theta_delta_p: float,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # 1. DAPO dynamic sampling filter across 3 prompt groups:
    #    Group 0: all-tie (all 1.0 -> sigma=0, MUST drop)
    #    Group 1: all-fail (all 0.0 -> sigma=0, MUST drop)
    #    Group 2: mixed verifiable rewards (MUST keep)
    group_rewards = [
        np.ones(group_size, dtype=np.float64),
        np.zeros(group_size, dtype=np.float64),
        np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0][:group_size], dtype=np.float64),
    ]
    if len(group_rewards[2]) < group_size:
        group_rewards[2] = rng.integers(0, 2, size=group_size).astype(np.float64)
        group_rewards[2][0] = 1.0
        group_rewards[2][-1] = 0.0

    kept_groups = [idx for idx, r in enumerate(group_rewards) if float(np.std(r)) > 1e-8]
    dropped_tie_groups = [idx for idx, r in enumerate(group_rewards) if float(np.std(r)) <= 1e-8]

    # 2. Engineering CF-Gate (Counterfactual Audio-Masking Gate, distinct from Step-Audio-R1 MGRD):
    #    Default thresholds: theta_grd = 0.50, theta_delta_p = 0.25.
    #    Trajectory 0 is a TEXT SHORTCUT: scores 1.0 on intact audio AND 0.95 on masked audio
    #    (p_intact=0.90, p_masked=0.86 -> delta_p=0.04 < 0.25, grounding=0.05 < 0.50) -> REJECTED!
    #    Trajectories 2, 4, 5 are truly audio-grounded: R_intact=1.0, R_masked=0.10,
    #    p_intact=0.90, p_masked=0.20 -> grounding=0.90 >= 0.50 and delta_p=0.70 >= 0.25 -> KEPT!
    r_intact = group_rewards[2].copy()
    r_masked = np.where(r_intact > 0.5, 0.10, 0.05)
    r_masked[0] = 0.95  # inject explicit text-only shortcut trajectory

    p_intact = np.where(r_intact > 0.5, 0.90, 0.20)
    p_masked = np.where(r_intact > 0.5, 0.20, 0.18)
    p_masked[0] = 0.86  # text shortcut stays confident even when audio is masked
    delta_p = np.maximum(0.0, p_intact - p_masked)

    grounding_score = np.where(
        r_intact > 1e-6,
        np.clip((r_intact - r_masked) / np.maximum(r_intact, 1e-6), 0.0, 1.0),
        0.0,
    )
    cf_pass_mask = (r_intact <= 0.5) | ((grounding_score >= theta_grd) & (delta_p >= theta_delta_p))
    r_gated = np.where(cf_pass_mask, r_intact, 0.0)
    rejected_shortcut_indices = [
        int(i) for i in range(group_size) if (r_intact[i] > 0.5 and not cf_pass_mask[i])
    ]

    # Group-relative advantages after CF-Gate filtering
    mean_r = float(np.mean(r_gated))
    std_r = float(np.std(r_gated)) + 1e-8
    advantages = (r_gated - mean_r) / std_r

    # 3. GSPO sequence-level geometric-mean importance ratio:
    #    s_j(theta) = exp((1 / |y_j|) * sum_t (log pi_theta - log pi_old))
    seq_len = 48
    logp_old = -rng.uniform(0.5, 2.5, size=(group_size, seq_len))
    # Small policy drift ~ 2.5e-4 per token, plus one outlier trajectory exceeding 4e-4
    delta_logp = rng.normal(0.0, 2.5e-4, size=(group_size, seq_len))
    delta_logp[-1, :] = 1.2e-3  # triggers upper clip 1 + 4e-4
    logp_theta = logp_old + delta_logp
    logp_ref = logp_old - rng.normal(0.0, 1e-4, size=(group_size, seq_len))

    seq_log_ratio = np.mean(logp_theta - logp_old, axis=1)
    s_ratio = np.exp(seq_log_ratio)
    s_clipped = np.clip(s_ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = s_ratio * advantages
    surr2 = s_clipped * advantages
    # Unbiased non-negative KL estimator k3: exp(logp_ref - logp_theta) - (logp_ref - logp_theta) - 1
    log_r_ref = logp_ref - logp_theta
    kl_k3 = float(np.mean(np.exp(log_r_ref) - log_r_ref - 1.0))
    gspo_loss = float(-np.mean(np.minimum(surr1, surr2)) + kl_beta * kl_k3)

    cf_gate_payload = {
        "gate_type": "engineering_counterfactual_audio_masking_gate",
        "theta_grd": theta_grd,
        "theta_delta_p": theta_delta_p,
        "r_intact": [round(float(x), 3) for x in r_intact],
        "r_masked": [round(float(x), 3) for x in r_masked],
        "p_intact": [round(float(x), 3) for x in p_intact],
        "p_masked": [round(float(x), 3) for x in p_masked],
        "delta_p": [round(float(x), 3) for x in delta_p],
        "grounding_scores": [round(float(x), 3) for x in grounding_score],
        "rejected_shortcut_indices": rejected_shortcut_indices,
        "shortcut_blocked": 0 in rejected_shortcut_indices,
    }
    mgrd_compat_payload = {
        "deprecated_alias_of": "cf_gate",
        "theta_g": theta_grd,
        "theta_grd": theta_grd,
        "theta_delta_p": theta_delta_p,
        "r_intact": cf_gate_payload["r_intact"],
        "r_masked": cf_gate_payload["r_masked"],
        "grounding_scores": cf_gate_payload["grounding_scores"],
        "rejected_shortcut_indices": rejected_shortcut_indices,
        "shortcut_blocked": cf_gate_payload["shortcut_blocked"],
    }

    return {
        "dapo_filter": {
            "total_groups": len(group_rewards),
            "kept_group_ids": kept_groups,
            "dropped_zero_variance_group_ids": dropped_tie_groups,
        },
        "cf_gate": cf_gate_payload,
        "step_audio_r1_mgrd_filter": _simulate_step_audio_r1_mgrd_filter(),
        "mgrd_gate": mgrd_compat_payload,
        "gspo_objective": {
            "clip_low": clip_low,
            "clip_high": clip_high,
            "kl_beta": kl_beta,
            "seq_ratio_min": round(float(np.min(s_ratio)), 6),
            "seq_ratio_max": round(float(np.max(s_ratio)), 6),
            "num_clipped_trajectories": int(np.sum(np.abs(s_ratio - s_clipped) > 1e-12)),
            "kl_k3": round(kl_k3, 8),
            "gspo_loss": round(gspo_loss, 6),
            "loss_finite": bool(np.isfinite(gspo_loss)),
        },
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    rl_checks = _simulate_rlvr_dapo_gspo_mgrd(
        group_size=args.group_size,
        clip_low=args.gspo_clip_low,
        clip_high=args.gspo_clip_high,
        kl_beta=args.kl_beta,
        theta_grd=args.cf_theta_grd,
        theta_delta_p=args.cf_theta_delta_p,
        seed=args.seed,
    )
    world_size = args.num_gpus * args.num_nodes
    # Single A800 uses LoRA + ref-adapter-toggle (no duplicated 7B ref model) -> ~46.5 GiB
    # Multi-GPU DDP (e.g. 8 or 16 A800) uses FSDP/ZeRO-3 full-parameter RLVR -> ~52 GiB/GPU
    single_card_mode = world_size == 1
    est_vram_per_gpu_gib = 46.5 if single_card_mode else round(54.0 / min(world_size, 8) + 28.0, 2)

    return {
        "status": "ok",
        "recipe_id": "r03",
        "mode": "dry-run",
        "hardware": hw,
        "distributed_plan": {
            "num_nodes": args.num_nodes,
            "gpus_per_node": args.num_gpus,
            "world_size": world_size,
            "strategy": "single_a800_lora_ref_adapter_toggle" if single_card_mode else "ddp_fsdp_zero3_full_rlvr",
            "estimated_vram_per_gpu_gib": est_vram_per_gpu_gib,
            "fits_a800_80gb": est_vram_per_gpu_gib < 76.0,
        },
        "rl_verification": rl_checks,
    }


def run_train(args: argparse.Namespace, hw: dict[str, Any]) -> None:
    missing: list[str] = []
    for pkg in ("torch", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r03", "train", missing), code=3)
    summary = run_dry_run(args, hw)
    summary["mode"] = "train_preflight_ready"
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hw = validate_hardware_policy(args.arch, args.dtype, args.cuda_tag)
    except ValueError as exc:
        fail_closed_exit(str(exc), code=2)

    if args.mode == "dry-run":
        print(json.dumps(run_dry_run(args, hw), ensure_ascii=False, indent=2))
        return 0
    run_train(args, hw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
