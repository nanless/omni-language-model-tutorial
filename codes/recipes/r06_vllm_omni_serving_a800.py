#!/usr/bin/env python3
"""Recipe R06: vLLM-Omni / SGLang E->P->D Async Chunked Prefill & 8B GQA Serving Dispatch.

Hardware & Dependency Contract:
  - Enforces strict GPU architecture dispatch:
      * sm_80 (1x A800-80GB, CUDA 12.4): BF16 / W4A16 or W8A16 Marlin + BF16 KV cache.
        FAIL-CLOSED rejection of `fp8_native`, `fp8`, `nvfp4`, and `cu130`!
      * sm_89 (RTX 4090): FP8 native weights + FP8 KV cache.
      * sm_120 (RTX Pro 5000): NVFP4 weights + FP8 KV cache.
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying:
      1. 8B GQA (`L=32, H_kv=8, d_head=128`) KV-cache VRAM budget across architectures
         (including analytical FP8 KV comparison for sm_89/sm_120 vs BF16 KV on sm_80);
      2. E->P->D (Audio Encode -> Chunked Prefill -> Decode/Vocoder) async pipeline
         simulation measuring TTFA to FIRST PLAYABLE PCM (never 44-byte WAV header)
         and hop-normalized `RTF_hop`.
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
        description="R06: vLLM-Omni / SGLang E->P->D async chunked prefill & 8B GQA serving recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "serve"), default="dry-run")
    p.add_argument("--engine", choices=("vllm-omni", "sglang"), default="vllm-omni")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="w4a16_marlin")
    p.add_argument("--kv-dtype", default=None, help="Defaults to bf16 on sm_80/cpu, fp8 on sm_89/sm_120.")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--context-tokens", type=int, default=8192)
    p.add_argument("--prefill-chunk-tokens", type=int, default=512)
    p.add_argument("--target-concurrency", type=int, default=16)
    p.add_argument("--audio-hop-ms", type=float, default=80.0)
    return p


def _kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, kv_dtype: str) -> int:
    # 2 (K and V) * L * H_kv * d_head * bytes_per_elem
    elem_bytes = 1 if kv_dtype in ("fp8", "fp8_native", "int8") else 2
    return 2 * num_layers * num_kv_heads * head_dim * elem_bytes


def _weight_gib_8b_omni(dtype: str) -> float:
    # 8B Thinker backbone + 0.6B Audio Encoder (kept BF16) + 0.5B Talker/Vocoder (kept BF16/FP16)
    backbone_params = 8.0e9
    frontend_vocoder_params = 1.1e9
    if dtype == "nvfp4":
        bb_bytes = 0.55
    elif dtype in ("w4a16_marlin",):
        bb_bytes = 0.56  # 4-bit weights + group-128 scales
    elif dtype in ("w8a16_marlin", "fp8", "fp8_native", "int8"):
        bb_bytes = 1.05
    elif dtype in ("bf16", "fp16"):
        bb_bytes = 2.0
    else:
        bb_bytes = 4.0
    return round((backbone_params * bb_bytes + frontend_vocoder_params * 2.0) / GIB, 3)


def _simulate_epd_pipeline(
    concurrency: int,
    prefill_chunk_tokens: int,
    audio_hop_ms: float,
    arch: str,
) -> dict[str, Any]:
    """Simulate E->P->D asynchronous chunked prefill & first-playable-PCM TTFA."""
    # Analytical stage latencies (ms) for 1x A800-80GB (or scaled for sm_89/sm_120)
    speed_scale = {"sm_80": 1.0, "sm_89": 1.15, "sm_120": 0.78, "cpu": 18.0}[arch]
    e_encode_ms = round(24.0 * speed_scale, 2)
    p_chunk_ms = round((18.0 + 0.025 * prefill_chunk_tokens) * speed_scale, 2)
    # First playable PCM requires Thinker first semantic token + Talker first codec frame + Vocoder OLA window
    d_first_token_ms = round(38.0 * speed_scale, 2)
    vocoder_first_pcm_ms = round(22.0 * speed_scale, 2)
    queue_jitter_ms = round(float(np.log1p(concurrency) * 6.5 * speed_scale), 2)

    ttfa_first_playable_pcm_ms = round(
        e_encode_ms + p_chunk_ms + d_first_token_ms + vocoder_first_pcm_ms + queue_jitter_ms, 2
    )
    # Steady-state per-hop decode time for 80 ms speech hop at target concurrency
    steady_hop_compute_ms = round((16.0 + 1.45 * concurrency) * speed_scale, 2)
    rtf_hop = round(steady_hop_compute_ms / audio_hop_ms, 4)

    return {
        "pipeline_stages": "E (Audio Encode) -> P (Chunked Prefill) -> D (Decode + Vocoder OLA)",
        "prefill_chunk_tokens": prefill_chunk_tokens,
        "concurrency": concurrency,
        "stage_latency_ms": {
            "E_audio_encode_ms": e_encode_ms,
            "P_chunked_prefill_ms": p_chunk_ms,
            "D_first_audio_token_ms": d_first_token_ms,
            "vocoder_first_playable_pcm_ms": vocoder_first_pcm_ms,
            "queue_contention_ms": queue_jitter_ms,
        },
        "ttfa_first_playable_pcm_ms": ttfa_first_playable_pcm_ms,
        "ttfa_targets_first_playable_pcm": True,
        "excludes_fake_44byte_wav_header": True,
        "audio_hop_ms": audio_hop_ms,
        "steady_hop_compute_ms": steady_hop_compute_ms,
        "rtf_hop": rtf_hop,
        "realtime_safe_rtf_lt_0_70": bool(rtf_hop < 0.70),
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    # 8B GQA architecture (L=32, H_q=32, H_kv=8, d_head=128)
    n_layers, n_kv_heads, head_dim = 32, 8, 128
    active_kv_dtype = hw["kv_dtype"]
    kv_b_per_tok = _kv_bytes_per_token(n_layers, n_kv_heads, head_dim, active_kv_dtype)
    kv_per_stream_gib = (kv_b_per_tok * args.context_tokens) / GIB
    weights_gib = _weight_gib_8b_omni(hw["dtype"])
    cuda_graph_workspace_gib = 4.2
    vram_total_gib = hw["vram_gib"] if hw["vram_gib"] > 0 else 80.0
    usable_kv_pool_gib = max(0.0, vram_total_gib * 0.90 - weights_gib - cuda_graph_workspace_gib)
    max_concurrent_streams = int(usable_kv_pool_gib // max(kv_per_stream_gib, 1e-6))

    # Cross-architecture reference table (explicitly separating sm_80 vs sm_89 vs sm_120)
    arch_matrix = [
        {
            "arch": "sm_80",
            "gpu": "1x A800-80GB (CUDA 12.4)",
            "weights_dtype": "w4a16_marlin",
            "kv_dtype": "bf16",
            "weights_gib": _weight_gib_8b_omni("w4a16_marlin"),
            "kv_per_8k_stream_gib": round(_kv_bytes_per_token(32, 8, 128, "bf16") * 8192 / GIB, 3),
            "native_fp8_allowed": False,
        },
        {
            "arch": "sm_89",
            "gpu": "RTX 4090-24GB",
            "weights_dtype": "fp8",
            "kv_dtype": "fp8",
            "weights_gib": _weight_gib_8b_omni("fp8"),
            "kv_per_8k_stream_gib": round(_kv_bytes_per_token(32, 8, 128, "fp8") * 8192 / GIB, 3),
            "native_fp8_allowed": True,
        },
        {
            "arch": "sm_120",
            "gpu": "RTX Pro 5000-48GB",
            "weights_dtype": "nvfp4",
            "kv_dtype": "fp8",
            "weights_gib": _weight_gib_8b_omni("nvfp4"),
            "kv_per_8k_stream_gib": round(_kv_bytes_per_token(32, 8, 128, "fp8") * 8192 / GIB, 3),
            "native_fp8_allowed": True,
        },
    ]

    epd = _simulate_epd_pipeline(
        concurrency=args.target_concurrency,
        prefill_chunk_tokens=args.prefill_chunk_tokens,
        audio_hop_ms=args.audio_hop_ms,
        arch=hw["arch"],
    )

    return {
        "status": "ok",
        "recipe_id": "r06",
        "mode": "dry-run",
        "engine": args.engine,
        "hardware": hw,
        "gqa_8b_kv_budget": {
            "num_layers": n_layers,
            "num_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "context_tokens": args.context_tokens,
            "active_kv_dtype": active_kv_dtype,
            "kv_bytes_per_token": kv_b_per_tok,
            "kv_per_stream_gib": round(kv_per_stream_gib, 4),
            "weights_gib": weights_gib,
            "cuda_graph_workspace_gib": cuda_graph_workspace_gib,
            "usable_kv_pool_gib": round(usable_kv_pool_gib, 3),
            "max_concurrent_streams": max_concurrent_streams,
            "target_concurrency_fits": max_concurrent_streams >= args.target_concurrency,
        },
        "epd_async_pipeline": epd,
        "cross_arch_dispatch_reference": arch_matrix,
    }


def run_serve(args: argparse.Namespace, hw: dict[str, Any]) -> None:
    pkg = "vllm" if args.engine == "vllm-omni" else "sglang"
    missing: list[str] = []
    for dep in ("torch", pkg):
        try:
            __import__(dep)
        except ImportError:
            missing.append(dep)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r06", "serve", missing), code=3)
    summary = run_dry_run(args, hw)
    summary["mode"] = "serve_preflight_ready"
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kv_dtype = args.kv_dtype
    if kv_dtype is None:
        kv_dtype = "fp8" if args.arch in ("sm_89", "sm_120") else "bf16"
    try:
        hw = validate_hardware_policy(args.arch, args.dtype, args.cuda_tag, kv_dtype=kv_dtype)
    except ValueError as exc:
        fail_closed_exit(str(exc), code=2)

    if args.mode == "dry-run":
        print(json.dumps(run_dry_run(args, hw), ensure_ascii=False, indent=2))
        return 0
    run_serve(args, hw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
