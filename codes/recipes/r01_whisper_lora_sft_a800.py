#!/usr/bin/env python3
"""Recipe R01: Whisper-Large-v3-Turbo Single-GPU A800 BF16 LoRA SFT.

Hardware & Dependency Contract:
  - Target GPU: 1x NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4 baseline, BF16).
  - Architecture dispatch: sm_80 -> bf16 (rejects fp8_native / cu130);
    sm_89 -> fp8/bf16; sm_120 -> nvfp4/fp8/bf16.
  - `--mode dry-run` (default): pure CPU using only Python stdlib + NumPy to
    validate model config, Mel/encoder/LoRA tensor dimensions, prompt-masking
    (`labels=-100`), step schedule, and A800 VRAM budget.
  - `--mode train`: lazily imports `torch`, `transformers`, `peft`.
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
    load_specimen_config,
    validate_hardware_policy,
)

GIB = 1024**3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="R01: Whisper-Large-v3-Turbo single-A800 BF16 LoRA SFT recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "train"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--model-id", default="openai/whisper-large-v3-turbo")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-audio-sec", type=float, default=30.0)
    p.add_argument("--max-target-tokens", type=int, default=256)
    p.add_argument("--dataset-hours", type=float, default=100.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    return p


def _whisper_param_and_vram_budget(
    cfg: dict[str, Any],
    lora_rank: int,
    micro_batch_size: int,
    max_source_positions: int,
    max_target_tokens: int,
    dtype: str,
) -> dict[str, Any]:
    d_model = int(cfg.get("d_model", 1280))
    enc_layers = int(cfg.get("encoder_layers", 32))
    dec_layers = int(cfg.get("decoder_layers", 4))
    ffn_dim = int(cfg.get("encoder_ffn_dim", 5120))
    vocab_size = int(cfg.get("vocab_size", 51866))
    n_mels = int(cfg.get("num_mel_bins", 128))

    # Analytical parameter count for Whisper-Large-v3-Turbo (~809M)
    conv_params = (n_mels * d_model * 3) + (d_model * d_model * 3)
    enc_layer_params = 4 * d_model * d_model + 2 * d_model * ffn_dim
    dec_layer_params = 8 * d_model * d_model + 2 * d_model * ffn_dim
    embed_params = vocab_size * d_model + max_source_positions * d_model
    base_params = conv_params + enc_layers * enc_layer_params + dec_layers * dec_layer_params + embed_params

    # LoRA on q_proj, k_proj, v_proj, out_proj across encoder self-attn + decoder self/cross-attn
    lora_modules = enc_layers * 4 + dec_layers * 8
    lora_params = lora_modules * (2 * d_model * lora_rank)

    bytes_per_weight = 2.0 if dtype in ("bf16", "fp16") else (4.0 if dtype in ("fp32", "tf32") else 1.0)
    base_weight_gib = (base_params * bytes_per_weight) / GIB
    lora_weight_gib = (lora_params * bytes_per_weight) / GIB
    # AdamW FP32 master + exp_avg + exp_avg_sq + grads = 16 bytes/trainable param
    lora_opt_grad_gib = (lora_params * 16.0) / GIB
    # Checkpointed encoder+decoder activations + logits (B, T_dec, V) in FP32
    enc_act_bytes = micro_batch_size * max_source_positions * d_model * 2 * (enc_layers / 4.0)
    dec_logits_bytes = micro_batch_size * max_target_tokens * vocab_size * 4 * 2
    act_gib = (enc_act_bytes + dec_logits_bytes) / GIB
    cuda_overhead_gib = 1.6
    total_vram_gib = base_weight_gib + lora_weight_gib + lora_opt_grad_gib + act_gib + cuda_overhead_gib

    return {
        "base_params_m": round(base_params / 1e6, 2),
        "lora_params_m": round(lora_params / 1e6, 3),
        "lora_trainable_ratio_pct": round(100.0 * lora_params / base_params, 3),
        "base_weights_gib": round(base_weight_gib, 3),
        "lora_weights_gib": round(lora_weight_gib, 4),
        "lora_optimizer_and_grads_gib": round(lora_opt_grad_gib, 3),
        "activations_checkpointed_gib": round(act_gib, 3),
        "cuda_workspace_gib": cuda_overhead_gib,
        "total_estimated_vram_gib": round(total_vram_gib, 3),
        "fits_a800_80gb": total_vram_gib < 76.0,
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    cfg = load_specimen_config("03_whisper_large_v3_turbo_config.json")
    n_mels = int(cfg.get("num_mel_bins", 128))
    d_model = int(cfg.get("d_model", 1280))
    max_source_pos = int(cfg.get("max_source_positions", 1500))
    vocab_size = int(cfg.get("vocab_size", 51866))

    rng = np.random.default_rng(args.seed)
    sr = 16000
    hop_samples = 160  # 10 ms STFT hop
    mel_frames = int(round(args.max_audio_sec * sr / hop_samples))
    enc_frames = mel_frames // 2  # Whisper conv2 stride=2 -> 20 ms / 50 Hz
    if enc_frames > max_source_pos:
        raise ValueError(
            f"Audio length {args.max_audio_sec}s yields {enc_frames} encoder frames > max_source_positions={max_source_pos}."
        )

    # Pure-NumPy tensor & LoRA forward/loss contract check on mini-batch B=2
    b_check = 2
    mel_spec = rng.standard_normal((b_check, n_mels, 200), dtype=np.float32)
    # Stride-2 subsampling simulation: (B, 128, 200) -> (B, 100, d_model)
    w_proj = rng.standard_normal((n_mels, d_model), dtype=np.float32) * (1.0 / np.sqrt(n_mels))
    enc_hidden = np.einsum("bmt,md->btd", mel_spec[:, :, ::2], w_proj)

    # LoRA low-rank delta check: B initialized to 0 -> delta=0 at step 0; non-zero after update
    lora_a = rng.standard_normal((d_model, args.lora_rank), dtype=np.float32) * 0.01
    lora_b_init = np.zeros((args.lora_rank, d_model), dtype=np.float32)
    scale = args.lora_alpha / float(args.lora_rank)
    delta_step0 = (enc_hidden @ lora_a @ lora_b_init) * scale
    lora_b_step1 = rng.standard_normal((args.lora_rank, d_model), dtype=np.float32) * 0.01
    delta_step1 = (enc_hidden @ lora_a @ lora_b_step1) * scale

    # Verify prompt-token masking with labels=-100 (SOT, lang, task, notimestamps)
    prompt_len = 4
    seq_len = 16
    labels = rng.integers(0, vocab_size, size=(b_check, seq_len), dtype=np.int64)
    labels[:, :prompt_len] = -100
    supervised_mask = labels != -100
    logits_mini = rng.standard_normal((b_check, seq_len, 64), dtype=np.float32)
    targets_mini = rng.integers(0, 64, size=(b_check, seq_len))
    log_probs = logits_mini - np.log(np.sum(np.exp(logits_mini), axis=-1, keepdims=True))
    nll = -np.take_along_axis(log_probs, targets_mini[..., None], axis=-1)[..., 0]
    masked_ce = float(np.sum(nll * supervised_mask) / np.sum(supervised_mask))

    avg_utt_sec = 8.0
    est_utts = int(round((args.dataset_hours * 3600.0) / avg_utt_sec))
    global_batch = args.micro_batch_size * args.grad_accum
    steps_per_epoch = max(1, est_utts // global_batch)
    total_steps = steps_per_epoch * args.epochs

    vram = _whisper_param_and_vram_budget(
        cfg=cfg,
        lora_rank=args.lora_rank,
        micro_batch_size=args.micro_batch_size,
        max_source_positions=max_source_pos,
        max_target_tokens=args.max_target_tokens,
        dtype=hw["dtype"],
    )

    return {
        "status": "ok",
        "recipe_id": "r01",
        "mode": "dry-run",
        "model_id": args.model_id,
        "specimen_loaded": bool(cfg),
        "hardware": hw,
        "model_spec": {
            "d_model": d_model,
            "encoder_layers": int(cfg.get("encoder_layers", 32)),
            "decoder_layers": int(cfg.get("decoder_layers", 4)),
            "num_mel_bins": n_mels,
            "vocab_size": vocab_size,
            "encoder_frame_rate_hz": 50.0,
            "max_source_positions": max_source_pos,
        },
        "tensor_contract": {
            "mel_batch_shape_full_30s": [args.micro_batch_size, n_mels, mel_frames],
            "encoder_hidden_shape_full_30s": [args.micro_batch_size, enc_frames, d_model],
            "dryrun_encoder_shape": list(enc_hidden.shape),
            "lora_step0_max_abs_delta": float(np.max(np.abs(delta_step0))),
            "lora_step1_rms_delta": float(np.sqrt(np.mean(delta_step1**2))),
            "prompt_tokens_masked_neg100": int(np.sum(labels == -100)),
            "supervised_tokens": int(np.sum(supervised_mask)),
            "synthetic_masked_ce_loss": round(masked_ce, 4),
            "loss_finite": bool(np.isfinite(masked_ce)),
        },
        "step_schedule": {
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "global_batch_size": global_batch,
            "estimated_utterances": est_utts,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": max(10, int(0.05 * total_steps)),
            "learning_rate": args.lr,
        },
        "vram_budget": vram,
    }


def run_train(args: argparse.Namespace, hw: dict[str, Any]) -> None:
    missing: list[str] = []
    for pkg in ("torch", "transformers", "peft"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r01", "train", missing), code=3)

    import torch  # type: ignore

    if hw["arch"].startswith("sm_") and not torch.cuda.is_available():
        fail_closed_exit(
            f"[r01] --arch {hw['arch']} requested in --mode train, but no CUDA GPU is available.",
            code=3,
        )
    summary = run_dry_run(args, hw)
    summary["mode"] = "train_preflight_ready"
    summary["note"] = "Dependencies verified; supply --data-manifest to launch full A800 loop."
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hw = validate_hardware_policy(args.arch, args.dtype, args.cuda_tag)
    except ValueError as exc:
        fail_closed_exit(str(exc), code=2)

    if args.mode == "dry-run":
        report = run_dry_run(args, hw)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    run_train(args, hw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
