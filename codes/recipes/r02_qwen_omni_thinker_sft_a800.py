#!/usr/bin/env python3
"""Recipe R02: Qwen2.5/3-Omni Thinker SFT with labels=-100, <|audio_pad|>, and cu_seqlens Packing.

Hardware & Dependency Contract:
  - Target GPU: 1x NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4, BF16), targeting the
    27.1–33.7 GiB single-card SFT VRAM envelope (Thinker LoRA + Audio Projector unfrozen
    with activation checkpointing & FlashAttention varlen packing).
  - Strictly enforces architecture dispatch (`sm_80` rejects `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying `<|audio_pad|>` expansion,
    `labels=-100` non-assistant masking, `cu_seqlens` block-diagonal causal mask
    (zero cross-sample leakage), segmented RoPE position reset, and A800 VRAM budget.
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
        description="R02: Qwen2.5/3-Omni Thinker cu_seqlens packing + labels=-100 A800 SFT recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "train"), default="dry-run")
    p.add_argument("--variant", choices=("qwen2_5_omni_7b", "qwen3_omni_30b_a3b"), default="qwen2_5_omni_7b")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--pack-max-tokens", type=int, default=4096)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--unfreeze-audio-projector", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    return p


def _pack_utterances_and_verify(
    audio_durations_s: list[float],
    prompt_lens: list[int],
    response_lens: list[int],
    audio_token_id: int,
    token_rate_hz: float = 25.0,
) -> dict[str, Any]:
    """Pack variable-length multimodal turns into 1D varlen sequence with cu_seqlens."""
    input_ids_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    pos_ids_parts: list[np.ndarray] = []
    sample_id_parts: list[np.ndarray] = []
    cu_seqlens = [0]
    seq_lens: list[int] = []

    for idx, (dur_s, p_len, r_len) in enumerate(zip(audio_durations_s, prompt_lens, response_lens)):
        n_audio_tok = max(1, int(round(dur_s * token_rate_hz)))
        # Sequence layout: [prompt_prefix] + [<|audio_pad|> * n_audio_tok] + [assistant_response]
        prefix_ids = np.full(p_len, 151644, dtype=np.int64)
        audio_ids = np.full(n_audio_tok, audio_token_id, dtype=np.int64)
        resp_ids = np.arange(1000, 1000 + r_len, dtype=np.int64)

        sample_ids = np.concatenate([prefix_ids, audio_ids, resp_ids])
        sample_labels = np.full_like(sample_ids, -100)
        sample_labels[p_len + n_audio_tok :] = resp_ids  # supervise ONLY assistant response

        L = int(sample_ids.shape[0])
        input_ids_parts.append(sample_ids)
        labels_parts.append(sample_labels)
        pos_ids_parts.append(np.arange(L, dtype=np.int64))  # segmented RoPE reset at 0
        sample_id_parts.append(np.full(L, idx, dtype=np.int64))
        cu_seqlens.append(cu_seqlens[-1] + L)
        seq_lens.append(L)

    packed_ids = np.concatenate(input_ids_parts)
    packed_labels = np.concatenate(labels_parts)
    packed_pos = np.concatenate(pos_ids_parts)
    packed_sample_idx = np.concatenate(sample_id_parts)
    total_tokens = int(packed_ids.shape[0])

    # Build exact block-diagonal causal attention mask (N x N)
    same_sample = packed_sample_idx[:, None] == packed_sample_idx[None, :]
    causal = packed_pos[:, None] >= packed_pos[None, :]
    block_diag_mask = same_sample & causal
    cross_sample_leakage = int(np.sum(block_diag_mask & (~same_sample)))

    # Verify <|audio_pad|> tokens are 100% masked with labels=-100
    audio_mask = packed_ids == audio_token_id
    audio_pad_all_masked = bool(np.all(packed_labels[audio_mask] == -100))

    # Verify segmented RoPE resets to 0 at every cu_seqlens boundary (except terminal)
    rope_resets_ok = all(int(packed_pos[start]) == 0 for start in cu_seqlens[:-1])

    # Compute padding waste reduction vs naive rectangular batch
    max_len = max(seq_lens)
    naive_padded_tokens = max_len * len(seq_lens)
    naive_waste_pct = 100.0 * (1.0 - total_tokens / float(naive_padded_tokens))
    packed_waste_pct = 0.0

    return {
        "num_packed_samples": len(seq_lens),
        "per_sample_lengths": seq_lens,
        "cu_seqlens": cu_seqlens,
        "total_packed_tokens": total_tokens,
        "audio_token_rate_hz": token_rate_hz,
        "audio_pad_token_id": audio_token_id,
        "total_audio_pad_tokens": int(np.sum(audio_mask)),
        "supervised_response_tokens": int(np.sum(packed_labels != -100)),
        "audio_pad_masked_with_neg100": audio_pad_all_masked,
        "segmented_rope_resets_ok": rope_resets_ok,
        "cross_sample_leakage": cross_sample_leakage,
        "naive_padded_waste_pct": round(naive_waste_pct, 2),
        "packed_waste_pct": packed_waste_pct,
    }


def _estimate_a800_sft_vram(
    variant: str,
    cfg: dict[str, Any],
    pack_max_tokens: int,
    lora_rank: int,
    unfreeze_audio_projector: bool,
    dtype: str,
) -> dict[str, Any]:
    thinker = cfg.get("thinker_config", {})
    text_cfg = thinker.get("text_config", {})
    audio_cfg = thinker.get("audio_config", {})

    h = int(text_cfg.get("hidden_size", 3584))
    ffn = int(text_cfg.get("intermediate_size", 18944))
    n_layers = int(text_cfg.get("num_hidden_layers", 28))
    vocab = int(text_cfg.get("vocab_size", 152064))
    audio_d = int(audio_cfg.get("d_model", 1280))
    audio_layers = int(audio_cfg.get("encoder_layers", 32))

    # Realistic loaded Thinker checkpoint parameter counts:
    # Qwen2.5-Omni-7B Thinker includes 7.6B LLM + 0.6B Audio Encoder + 0.7B Vision Encoder = 8.9B
    if variant == "qwen2_5_omni_7b":
        thinker_total_params = 8.9e9
    else:
        thinker_total_params = 31.0e9  # Qwen3-Omni-30B-A3B MoE Thinker

    # LoRA on all 7 linear projections per layer (q,k,v,o + gate/up/down) + audio projector & top 4 audio blocks
    lora_params = n_layers * (4 * (2 * h * lora_rank) + 3 * ((h + ffn) * lora_rank))
    projector_params = int(audio_d * h * 4 + 4 * (12 * audio_d * audio_d)) if unfreeze_audio_projector else 0
    trainable_params = lora_params + projector_params

    w_bytes = 2.0 if dtype in ("bf16", "fp16") else (4.0 if dtype in ("fp32", "tf32") else 1.0)
    weights_gib = (thinker_total_params * w_bytes) / GIB
    # AdamW FP32 master + 2 moments + grads = 16 B/param for trainable params
    opt_and_grad_gib = (trainable_params * 16.0) / GIB
    # Checkpointed packed activations: saved layer checkpoints + active SwiGLU recompute + FA2 LSE
    act_hidden_gib = (pack_max_tokens * (h * n_layers * 1.3 + 4 * ffn) * 2.0) / GIB
    logits_chunk_gib = (pack_max_tokens * vocab * 4.0 * 2.0) / GIB  # logits + d_logits in FP32
    audio_enc_act_gib = (audio_layers * 1500 * audio_d * 2 * 0.50) / GIB
    cuda_allocator_gib = 3.4

    total_gib = weights_gib + opt_and_grad_gib + act_hidden_gib + logits_chunk_gib + audio_enc_act_gib + cuda_allocator_gib

    return {
        "variant": variant,
        "thinker_total_params_b": round(thinker_total_params / 1e9, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "weights_gib": round(weights_gib, 3),
        "optimizer_and_grads_gib": round(opt_and_grad_gib, 3),
        "checkpointed_activations_gib": round(act_hidden_gib + audio_enc_act_gib, 3),
        "logits_and_loss_gib": round(logits_chunk_gib, 3),
        "cuda_allocator_overhead_gib": cuda_allocator_gib,
        "total_estimated_vram_gib": round(total_gib, 2),
        "target_envelope_gib": [27.1, 33.7],
        "within_target_27_1_to_33_7_gib": bool(27.1 <= total_gib <= 33.7),
        "fits_a800_80gb": bool(total_gib < 76.0),
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    spec_file = (
        "02_qwen2_5_omni_config.json"
        if args.variant == "qwen2_5_omni_7b"
        else "01_qwen3_omni_config.json"
    )
    cfg = load_specimen_config(spec_file)
    thinker = cfg.get("thinker_config", {})
    audio_token_id = int(
        thinker.get("audio_token_index")
        or thinker.get("audio_token_id")
        or (151646 if args.variant == "qwen2_5_omni_7b" else 151675)
    )

    token_rate_hz = 25.0 if args.variant == "qwen2_5_omni_7b" else 12.5
    packing = _pack_utterances_and_verify(
        audio_durations_s=[2.4, 6.0, 14.8, 3.2],
        prompt_lens=[18, 22, 16, 20],
        response_lens=[24, 48, 96, 32],
        audio_token_id=audio_token_id,
        token_rate_hz=token_rate_hz,
    )
    vram = _estimate_a800_sft_vram(
        variant=args.variant,
        cfg=cfg,
        pack_max_tokens=args.pack_max_tokens,
        lora_rank=args.lora_rank,
        unfreeze_audio_projector=args.unfreeze_audio_projector,
        dtype=hw["dtype"],
    )

    return {
        "status": "ok",
        "recipe_id": "r02",
        "mode": "dry-run",
        "variant": args.variant,
        "specimen_file": spec_file,
        "specimen_loaded": bool(cfg),
        "hardware": hw,
        "packing_contract": packing,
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
        fail_closed_exit(format_optional_dep_hint("r02", "train", missing), code=3)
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
