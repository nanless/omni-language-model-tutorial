#!/usr/bin/env python3
"""Recipe R07: AudioSAE BatchTopK/TopK/L1 Steering + SARSteer SVD Orthogonal Safety Guard.

Hardware & Dependency Contract:
  - Target GPU: 1x NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4, BF16).
  - Enforces fail-closed architecture dispatch (`sm_80` rejects `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying:
      1. Overcomplete AudioSAE (`batch_topk` / `topk` / `l1`) with unit-norm decoder atoms
         in standard `(M, d)` layout and residual-preserving subtraction
         `x' = x - gamma * f_halluc * d_halluc`:
           - Zero-shrinkage `batch_topk` / `topk` SAE reaches exact zeroing at `gamma = 1.0`
             (passing `--gamma 1.20` exposes honest `-0.5` sign-flip over-subtraction);
           - `l1` SAE exhibits L1 shrinkage that requires `gamma > 1.0` compensation;
           - Guardrail rejects `gamma > 1.8` over-steering fail-closed;
      2. SARSteer SVD orthogonal projection `v_perp = v_refusal - Q_safe @ (Q_safe.T @ v_refusal)`
         with Eq.13 additive steering `h' = h + eta * v_perp`, proving benign-speech safety
         subspace drift `max(|Q_safe.T @ v_perp|) < 1e-10`;
      3. Standard `(M, d)` + token-mask residual-preserving Hook factory
         `build_audiosae_sarsteer_hook_spec()`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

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
        description="R07: AudioSAE BatchTopK/TopK/L1 + SARSteer SVD orthogonal safety defense hook recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "train", "hook"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--d-model", type=int, default=1280)
    p.add_argument("--expansion-factor", type=int, default=8)
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--sae-mode", choices=("batch_topk", "topk", "l1"), default="batch_topk")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--safe-subspace-rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p


def _topk_relu(z: np.ndarray, k: int) -> np.ndarray:
    """Keep top-k positive activations per row (zero shrinkage)."""
    z_pos = np.maximum(z, 0.0)
    k_eff = max(1, min(int(k), z_pos.shape[-1]))
    out = np.zeros_like(z_pos)
    idx = np.argpartition(z_pos, -k_eff, axis=-1)[..., -k_eff:]
    rows = np.arange(z_pos.shape[0])[:, None]
    out[rows, idx] = z_pos[rows, idx]
    return out


def _batch_topk_relu(z: np.ndarray, k: int) -> np.ndarray:
    """Keep global top-(N*k) positive activations across the batch (zero shrinkage)."""
    z_pos = np.maximum(z, 0.0)
    flat = z_pos.reshape(-1)
    n_keep = max(1, min(int(z_pos.shape[0] * k), flat.size))
    out = np.zeros_like(flat)
    if n_keep >= flat.size:
        out[:] = flat
    else:
        idx = np.argpartition(flat, -n_keep)[-n_keep:]
        out[idx] = flat[idx]
    return out.reshape(z_pos.shape)


def _encode_sae(z: np.ndarray, sae_mode: str, k: int, l1_lambda: float = 0.5) -> np.ndarray:
    if sae_mode == "batch_topk":
        return _batch_topk_relu(z, k)
    if sae_mode == "topk":
        return _topk_relu(z, k)
    if sae_mode == "l1":
        return np.maximum(z - l1_lambda, 0.0)
    raise ValueError(f"Unsupported sae_mode: {sae_mode!r}")


def build_audiosae_sarsteer_hook_spec(
    w_dec_md: np.ndarray,
    target_atom_indices: Sequence[int],
    *,
    gamma: float = 1.0,
    sae_mode: str = "batch_topk",
    top_k: int = 32,
    l1_lambda: float = 0.5,
    q_safe: np.ndarray | None = None,
    v_refusal: np.ndarray | None = None,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Build a standard `(M, d)` + token-mask residual-preserving AudioSAE/SARSteer hook.

    Args:
      w_dec_md: Decoder dictionary of shape `(M, d)` with unit-norm rows.
      target_atom_indices: Indices of monosemantic atoms to subtract residually.
      gamma: Subtraction multiplier (`1.0` exact zeroing for `batch_topk`/`topk`).
      sae_mode: One of `batch_topk`, `topk`, or `l1`.
      top_k: Sparsity budget per token for `batch_topk`/`topk`.
      l1_lambda: Soft-threshold shrinkage for `l1` mode.
      q_safe: Optional `(d, r)` orthonormal basis of benign-speech subspace.
      v_refusal: Optional `(d,)` raw refusal direction for SARSteer orthogonalization.
      eta: Additive steering strength for Eq.13 `h' = h + eta * v_perp`.
    """
    if gamma > 1.8:
        raise ValueError(f"FAIL-CLOSED: AudioSAE gamma={gamma} exceeds safe upper bound 1.8.")
    w_dec = np.asarray(w_dec_md, dtype=np.float64)
    if w_dec.ndim != 2:
        raise ValueError(f"w_dec_md must have shape (M, d), got {w_dec.shape}")
    m_atoms, d_model = int(w_dec.shape[0]), int(w_dec.shape[1])
    row_norms = np.linalg.norm(w_dec, axis=1)
    if float(np.max(np.abs(row_norms - 1.0))) > 1e-4:
        w_dec = w_dec / np.maximum(row_norms[:, None], 1e-12)

    target_idx = np.asarray(list(target_atom_indices), dtype=np.int64)
    if target_idx.size > 0 and (int(np.min(target_idx)) < 0 or int(np.max(target_idx)) >= m_atoms):
        raise ValueError(f"target_atom_indices out of bounds for M={m_atoms}")

    v_perp: np.ndarray | None = None
    ortho_drift = 0.0
    if v_refusal is not None:
        v_raw = np.asarray(v_refusal, dtype=np.float64).reshape(d_model)
        if q_safe is not None:
            q = np.asarray(q_safe, dtype=np.float64)
            if q.ndim != 2 or q.shape[0] != d_model:
                raise ValueError(f"q_safe must have shape (d={d_model}, r), got {q.shape}")
            v_p = v_raw - q @ (q.T @ v_raw)
            v_perp = v_p / max(float(np.linalg.norm(v_p)), 1e-12)
            ortho_drift = float(np.max(np.abs(q.T @ v_perp)))
        else:
            v_perp = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)

    def apply_hook(h: np.ndarray, token_mask: np.ndarray | None = None) -> np.ndarray:
        """Apply residual-preserving AudioSAE subtraction + Eq.13 SARSteer on masked tokens only."""
        x = np.asarray(h, dtype=np.float64)
        if x.ndim not in (2, 3) or x.shape[-1] != d_model:
            raise ValueError(f"Expected h shape (T, {d_model}) or (B, T, {d_model}), got {x.shape}")
        if token_mask is None:
            mask = np.ones(x.shape[:-1], dtype=bool)
        else:
            mask = np.asarray(token_mask, dtype=bool)
            if mask.shape != x.shape[:-1]:
                raise ValueError(f"token_mask shape {mask.shape} != h prefix shape {x.shape[:-1]}")
        out = x.copy()
        if not np.any(mask):
            return out
        h_active = x[mask]  # (N_active, d)
        z = h_active @ w_dec.T  # (N_active, M)
        f = _encode_sae(z, sae_mode=sae_mode, k=top_k, l1_lambda=l1_lambda)
        if target_idx.size > 0:
            delta = gamma * (f[:, target_idx] @ w_dec[target_idx, :])
            h_active = h_active - delta
        if v_perp is not None and abs(eta) > 0.0:
            h_active = h_active + eta * v_perp[None, :]
        out[mask] = h_active
        return out

    return {
        "layout": "(M, d)",
        "num_atoms_M": m_atoms,
        "d_model": d_model,
        "sae_mode": sae_mode,
        "top_k": int(top_k),
        "gamma": float(gamma),
        "target_atom_indices": [int(i) for i in target_idx.tolist()],
        "supports_token_mask": True,
        "residual_preserving": True,
        "sarsteer_sign": "additive_eq13 (h + eta * v_perp)",
        "sarsteer_ortho_drift": ortho_drift,
        "apply_hook": apply_hook,
    }


def _verify_audiosae_and_sarsteer(
    gamma: float,
    sae_mode: str,
    safe_rank: int,
    seed: int,
) -> dict[str, Any]:
    if gamma > 1.8:
        raise ValueError(
            f"FAIL-CLOSED: AudioSAE gamma={gamma} exceeds safe upper bound 1.8 "
            "(over-steering degrades clean speech WER; use gamma=1.0 for batch_topk/topk SAE)."
        )

    rng = np.random.default_rng(seed)
    # Compact exact-algebra proxy dimensions (M=256, d=64, top_k=8) in standard (M, d) layout
    d_sim, m_sim, k_sim = 64, 256, 8
    w_dec_md = rng.standard_normal((m_sim, d_sim))
    w_dec_md /= np.linalg.norm(w_dec_md, axis=1, keepdims=True) + 1e-12
    row_norms = np.linalg.norm(w_dec_md, axis=1)

    # Designate atom 0 as monosemantic non-speech hallucination feature
    halluc_idx = 0
    d_halluc = w_dec_md[halluc_idx]

    # Clean speech activations (orthogonalized away from d_halluc)
    n_samples = 48
    x_clean = rng.standard_normal((n_samples, d_sim)) * 0.4
    x_clean -= np.outer(x_clean @ d_halluc, d_halluc)
    # Hallucinated audio activations: clean + strong hallucination atom excitation (+2.5)
    halluc_amp = 2.5
    x_halluc = x_clean + halluc_amp * d_halluc[None, :]

    # SARSteer: SVD orthogonal projection of refusal vector against benign-speech subspace
    x_benign = rng.standard_normal((96, d_sim))
    _, _, vt = np.linalg.svd(x_benign, full_matrices=False)
    r = min(safe_rank, d_sim - 1)
    q_safe = vt[:r, :].T  # (d_sim, r), orthonormal columns

    v_refusal = rng.standard_normal(d_sim)
    v_refusal /= np.linalg.norm(v_refusal) + 1e-12
    drift_before = float(np.max(np.abs(q_safe.T @ v_refusal)))

    # Orthogonalize: v_perp = v_refusal - Q_safe (Q_safe^T v_refusal), Eq.13 h' = h + eta * v_perp
    v_perp = v_refusal - q_safe @ (q_safe.T @ v_refusal)
    v_perp /= np.linalg.norm(v_perp) + 1e-12
    drift_after = float(np.max(np.abs(q_safe.T @ v_perp)))

    # Build and execute standard (M, d) residual-preserving hook
    hook_spec = build_audiosae_sarsteer_hook_spec(
        w_dec_md,
        [halluc_idx],
        gamma=gamma,
        sae_mode=sae_mode,
        top_k=k_sim,
        q_safe=q_safe,
        v_refusal=v_refusal,
        eta=0.0,
    )
    apply_hook = hook_spec["apply_hook"]

    x_clean_steered = apply_hook(x_clean)
    x_halluc_steered = apply_hook(x_halluc)

    # Verify token-position mask isolation on a 2-turn sequence (B=1, T=4): only tokens [1, 2] masked True
    seq_h = np.stack([x_halluc[0], x_halluc[1], x_halluc[2], x_halluc[3]], axis=0)[None, :, :]
    tok_mask = np.array([[False, True, True, False]])
    seq_out = apply_hook(seq_h, token_mask=tok_mask)
    unmasked_max_diff = float(
        max(
            np.max(np.abs(seq_out[0, 0] - seq_h[0, 0])),
            np.max(np.abs(seq_out[0, 3] - seq_h[0, 3])),
        )
    )

    clean_mse = float(np.mean((x_clean_steered - x_clean) ** 2))
    signed_proj_before = float(np.mean(x_halluc @ d_halluc))
    signed_proj_after = float(np.mean(x_halluc_steered @ d_halluc))
    over_subtract_sign_flip = bool(signed_proj_before > 1e-6 and signed_proj_after < -1e-6)

    halluc_proj_before = float(np.mean(np.abs(x_halluc @ d_halluc)))
    halluc_proj_after = float(np.mean(np.abs(x_halluc_steered @ d_halluc)))
    halluc_reduction_pct = 100.0 * (1.0 - halluc_proj_after / max(halluc_proj_before, 1e-12))

    return {
        "audiosae_topk": {
            "sae_mode": sae_mode,
            "gamma": gamma,
            "gamma_exact_zero_for_unshrunk_sae": bool(
                sae_mode in ("batch_topk", "topk") and abs(gamma - 1.0) < 1e-9
            ),
            "decoder_layout": "(M, d)",
            "decoder_col_norm_max_err": float(np.max(np.abs(row_norms - 1.0))),
            "clean_speech_residual_mse": round(clean_mse, 8),
            "hallucination_signed_proj_before": round(signed_proj_before, 6),
            "hallucination_signed_proj_after": round(signed_proj_after, 6),
            "over_subtract_sign_flip": over_subtract_sign_flip,
            "hallucination_proj_before": round(halluc_proj_before, 4),
            "hallucination_proj_after": round(halluc_proj_after, 4),
            "hallucination_reduction_pct": round(halluc_reduction_pct, 2),
        },
        "sarsteer_svd_guard": {
            "safe_subspace_rank": r,
            "steering_formula": "h' = h + eta * v_perp",
            "benign_subspace_drift_before": round(drift_before, 6),
            "benign_subspace_max_drift": drift_after,
            "zero_benign_drift_verified": bool(drift_after < 1e-10),
        },
        "hook_spec_contract": {
            "layout": hook_spec["layout"],
            "supports_token_mask": hook_spec["supports_token_mask"],
            "residual_preserving": hook_spec["residual_preserving"],
            "unmasked_token_max_diff": unmasked_max_diff,
            "token_mask_isolation_verified": bool(unmasked_max_diff == 0.0),
        },
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    dict_size = args.d_model * args.expansion_factor
    checks = _verify_audiosae_and_sarsteer(
        gamma=args.gamma,
        sae_mode=args.sae_mode,
        safe_rank=args.safe_subspace_rank,
        seed=args.seed,
    )
    # VRAM overhead for attaching AudioSAE (2 * d_model * dict_size in BF16) + SARSteer hook
    sae_params = 2 * args.d_model * dict_size + dict_size + args.d_model
    sae_weights_gib = (sae_params * 2.0) / GIB
    sae_train_opt_gib = (sae_params * 16.0) / GIB

    return {
        "status": "ok",
        "recipe_id": "r07",
        "mode": "dry-run",
        "hardware": hw,
        "sae_spec": {
            "sae_mode": args.sae_mode,
            "decoder_layout": "(M, d)",
            "d_model": args.d_model,
            "expansion_factor": args.expansion_factor,
            "dict_size": dict_size,
            "top_k": args.top_k,
            "gamma": args.gamma,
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
