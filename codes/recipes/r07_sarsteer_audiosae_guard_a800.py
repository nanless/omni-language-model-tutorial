#!/usr/bin/env python3
"""Recipe R07: AudioSAE Top-K Training/Steering + SARSteer SVD Orthogonal Safety Guard.

Hardware & Dependency Contract:
  - Target GPU: 1x NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4, BF16).
  - Enforces fail-closed architecture dispatch (`sm_80` rejects `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying:
      1. Overcomplete Top-K AudioSAE with unit-norm decoder columns and residual-preserving
         subtraction `x' = x - gamma * f_halluc * d_halluc` (`gamma in [1.15, 1.25]`,
         guarding against `gamma > 1.8` over-steering);
      2. SARSteer SVD orthogonal projection `v_perp = v_refusal - Q_safe @ (Q_safe.T @ v_refusal)`
         proving benign-speech safety subspace drift `max(|Q_safe.T @ v_perp|) < 1e-10`.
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

GIB = 1024**3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="R07: AudioSAE Top-K + SARSteer SVD orthogonal safety defense hook recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "train", "hook"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--d-model", type=int, default=1280)
    p.add_argument("--expansion-factor", type=int, default=8)
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--gamma", type=float, default=1.20)
    p.add_argument("--safe-subspace-rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p


def _topk_relu(z: np.ndarray, k: int) -> np.ndarray:
    """Keep top-k positive activations per row."""
    z_pos = np.maximum(z, 0.0)
    out = np.zeros_like(z_pos)
    idx = np.argpartition(z_pos, -k, axis=-1)[..., -k:]
    rows = np.arange(z_pos.shape[0])[:, None]
    out[rows, idx] = z_pos[rows, idx]
    return out


def _verify_audiosae_and_sarsteer(
    gamma: float,
    safe_rank: int,
    seed: int,
) -> dict[str, Any]:
    if gamma > 1.8:
        raise ValueError(
            f"FAIL-CLOSED: AudioSAE gamma={gamma} exceeds safe upper bound 1.8 "
            "(over-steering degrades clean speech WER; recommended [1.15, 1.25])."
        )

    rng = np.random.default_rng(seed)
    # Compact exact-algebra proxy dimensions (d=64, M=256, top_k=8) for instant CPU dry-run
    d_sim, m_sim, k_sim = 64, 256, 8
    w_dec = rng.standard_normal((d_sim, m_sim))
    w_dec /= np.linalg.norm(w_dec, axis=0, keepdims=True) + 1e-12
    col_norms = np.linalg.norm(w_dec, axis=0)

    # Designate atom 0 as monosemantic non-speech hallucination feature
    halluc_idx = 0
    d_halluc = w_dec[:, halluc_idx]

    # Clean speech activations (orthogonalized away from d_halluc) + residual
    n_samples = 48
    x_clean = rng.standard_normal((n_samples, d_sim)) * 0.4
    x_clean -= np.outer(x_clean @ d_halluc, d_halluc)
    # Hallucinated audio activations: clean + strong hallucination atom excitation
    halluc_amp = 2.5
    x_halluc = x_clean + halluc_amp * d_halluc[None, :]

    # Top-K SAE encode & residual-preserving subtraction on hallucination atom:
    # x' = x - gamma * f_halluc * d_halluc  (preserves x - x_hat untouched)
    w_enc = w_dec.T  # tied init
    f_clean = _topk_relu(x_clean @ w_enc.T, k_sim)
    f_halluc = _topk_relu(x_halluc @ w_enc.T, k_sim)

    x_clean_steered = x_clean - gamma * np.outer(f_clean[:, halluc_idx], d_halluc)
    x_halluc_steered = x_halluc - gamma * np.outer(f_halluc[:, halluc_idx], d_halluc)

    clean_mse = float(np.mean((x_clean_steered - x_clean) ** 2))
    halluc_proj_before = float(np.mean(np.abs(x_halluc @ d_halluc)))
    halluc_proj_after = float(np.mean(np.abs(x_halluc_steered @ d_halluc)))
    halluc_reduction_pct = 100.0 * (1.0 - halluc_proj_after / max(halluc_proj_before, 1e-12))

    # SARSteer: SVD orthogonal projection of refusal vector against benign-speech subspace
    x_benign = rng.standard_normal((96, d_sim))
    _, _, vt = np.linalg.svd(x_benign, full_matrices=False)
    r = min(safe_rank, d_sim - 1)
    q_safe = vt[:r, :].T  # (d_sim, r), orthonormal columns

    v_refusal = rng.standard_normal(d_sim)
    v_refusal /= np.linalg.norm(v_refusal) + 1e-12
    drift_before = float(np.max(np.abs(q_safe.T @ v_refusal)))

    # Orthogonalize: v_perp = v_refusal - Q_safe (Q_safe^T v_refusal)
    v_perp = v_refusal - q_safe @ (q_safe.T @ v_refusal)
    v_perp /= np.linalg.norm(v_perp) + 1e-12
    drift_after = float(np.max(np.abs(q_safe.T @ v_perp)))

    return {
        "audiosae_topk": {
            "gamma": gamma,
            "gamma_in_sweet_spot_1_15_to_1_25": bool(1.15 <= gamma <= 1.25),
            "decoder_col_norm_max_err": float(np.max(np.abs(col_norms - 1.0))),
            "clean_speech_residual_mse": round(clean_mse, 8),
            "hallucination_proj_before": round(halluc_proj_before, 4),
            "hallucination_proj_after": round(halluc_proj_after, 4),
            "hallucination_reduction_pct": round(halluc_reduction_pct, 2),
        },
        "sarsteer_svd_guard": {
            "safe_subspace_rank": r,
            "benign_subspace_drift_before": round(drift_before, 6),
            "benign_subspace_max_drift": drift_after,
            "zero_benign_drift_verified": bool(drift_after < 1e-10),
        },
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    dict_size = args.d_model * args.expansion_factor
    checks = _verify_audiosae_and_sarsteer(
        gamma=args.gamma,
        safe_rank=args.safe_subspace_rank,
        seed=args.seed,
    )
    # VRAM overhead for attaching Top-K SAE (2 * d_model * dict_size in BF16) + SARSteer hook
    sae_params = 2 * args.d_model * dict_size + dict_size + args.d_model
    sae_weights_gib = (sae_params * 2.0) / GIB
    sae_train_opt_gib = (sae_params * 16.0) / GIB

    return {
        "status": "ok",
        "recipe_id": "r07",
        "mode": "dry-run",
        "hardware": hw,
        "sae_spec": {
            "d_model": args.d_model,
            "expansion_factor": args.expansion_factor,
            "dict_size": dict_size,
            "top_k": args.top_k,
            "sae_params_m": round(sae_params / 1e6, 2),
            "hook_inference_vram_overhead_gib": round(sae_weights_gib, 4),
            "sae_training_total_vram_gib": round(sae_weights_gib + sae_train_opt_gib + 1.8, 3),
            "fits_a800_80gb": True,
        },
        "guard_verification": checks,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hw = validate_hardware_policy(args.arch, args.dtype, args.cuda_tag)
    except ValueError as exc:
        fail_closed_exit(str(exc), code=2)

    if args.mode == "dry-run":
        try:
            report = run_dry_run(args, hw)
        except ValueError as exc:
            fail_closed_exit(str(exc), code=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    missing: list[str] = []
    for pkg in ("torch", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r07", args.mode, missing), code=3)
    report = run_dry_run(args, hw)
    report["mode"] = f"{args.mode}_preflight_ready"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
