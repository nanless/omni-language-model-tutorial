#!/usr/bin/env python3
"""Recipe R04: Parakeet-TDT / Cache-Aware FastConformer Streaming ONNX Export & Latency Calibration.

Hardware & Dependency Contract:
  - Target GPU/CPU: 1x NVIDIA A800-SXM4-80GB (sm_80, CUDA 12.4, FP32/BF16) or CPU ONNXRuntime.
  - Enforces fail-closed architecture checks (`sm_80` forbids `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) verifying:
      1. Real Parakeet-TDT 0.6B v3 architectural spec (`04_parakeet_tdt_0_6b_v3_config.json`);
      2. Exact streaming parity between chunked cache-aware causal depthwise conv (K=9)
         and full-sequence causal reference (`max_abs_diff < 1e-5`);
      3. TDT duration-skip decoding (`durations=[0,1,2,3,4]`) step savings vs RNN-T;
      4. Hop-normalized `RTF_hop` and chunk lookahead latency calibration table.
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="R04: Parakeet-TDT Cache-Aware FastConformer streaming ONNX export & latency calibration."
    )
    p.add_argument("--mode", choices=("dry-run", "export"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--chunk-ms", type=int, default=160, choices=(80, 160, 560, 1120))
    p.add_argument("--left-context-frames", type=int, default=70)
    p.add_argument("--onnx-opset", type=int, default=17)
    p.add_argument("--seed", type=int, default=42)
    return p


def _verify_causal_conv_streaming_parity(
    total_frames: int,
    chunk_frames: int,
    channels: int,
    kernel_size: int,
    seed: int,
) -> dict[str, Any]:
    """Verify exact numerical parity of cache-aware causal depthwise conv vs full offline pass."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((total_frames, channels)).astype(np.float32)
    w = rng.standard_normal((kernel_size, channels)).astype(np.float32) * 0.2

    # Full causal offline reference (left-pad by kernel_size - 1)
    pad = kernel_size - 1
    x_padded = np.pad(x, ((pad, 0), (0, 0)), mode="constant")
    ref_out = np.zeros_like(x)
    for t in range(total_frames):
        ref_out[t] = np.sum(x_padded[t : t + kernel_size] * w, axis=0)

    # Cache-aware chunked streaming execution
    cache = np.zeros((pad, channels), dtype=np.float32)
    stream_chunks: list[np.ndarray] = []
    for start in range(0, total_frames, chunk_frames):
        chunk = x[start : start + chunk_frames]
        buf = np.concatenate([cache, chunk], axis=0)
        y_chunk = np.zeros_like(chunk)
        for i in range(chunk.shape[0]):
            y_chunk[i] = np.sum(buf[i : i + kernel_size] * w, axis=0)
        stream_chunks.append(y_chunk)
        cache = buf[-pad:, :].copy()

    stream_out = np.concatenate(stream_chunks, axis=0)
    max_abs_diff = float(np.max(np.abs(stream_out - ref_out)))
    return {
        "total_encoder_frames": total_frames,
        "chunk_encoder_frames": chunk_frames,
        "conv_kernel_size": kernel_size,
        "cache_frames_per_layer": pad,
        "max_abs_diff": max_abs_diff,
        "parity_pass": bool(max_abs_diff < 1e-5),
    }


def _simulate_tdt_duration_skip(num_frames: int, durations: list[int], seed: int) -> dict[str, Any]:
    """Simulate Token-and-Duration Transducer (TDT) frame skipping vs standard RNN-T."""
    rng = np.random.default_rng(seed)
    max_dur = max(durations)
    t = 0
    tdt_steps = 0
    emitted_tokens = 0
    while t < num_frames:
        tdt_steps += 1
        is_blank = rng.random() < 0.72
        if is_blank:
            # TDT can skip 1..max_dur frames on blank/sustained silence
            skip = int(rng.choice([d for d in durations if d >= 1]))
            t += skip
        else:
            emitted_tokens += 1
            skip = int(rng.choice([d for d in durations if d >= 1]))
            t += skip
    rnnt_steps = num_frames + emitted_tokens
    return {
        "encoder_frames": num_frames,
        "durations": durations,
        "max_duration_skip": max_dur,
        "emitted_tokens": emitted_tokens,
        "rnnt_decoder_steps": rnnt_steps,
        "tdt_decoder_steps": tdt_steps,
        "decoder_step_speedup_x": round(rnnt_steps / max(1, tdt_steps), 2),
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    cfg = load_specimen_config("04_parakeet_tdt_0_6b_v3_config.json")
    enc = cfg.get("encoder_config", {})
    n_layers = int(enc.get("num_hidden_layers", 24))
    hidden_size = int(enc.get("hidden_size", 1024))
    kernel_size = int(enc.get("conv_kernel_size", 9))
    subsampling = int(enc.get("subsampling_factor", 8))
    n_mels = int(enc.get("num_mel_bins", 128))
    durations = list(cfg.get("durations", [0, 1, 2, 3, 4]))

    mel_hop_ms = 10.0
    enc_frame_ms = mel_hop_ms * subsampling  # 80 ms per encoder frame
    chunk_enc_frames = max(1, int(round(args.chunk_ms / enc_frame_ms)))

    parity = _verify_causal_conv_streaming_parity(
        total_frames=chunk_enc_frames * 12,
        chunk_frames=chunk_enc_frames,
        channels=64,  # compact projection for sub-50ms CPU dry-run parity test
        kernel_size=kernel_size,
        seed=args.seed,
    )
    tdt_sim = _simulate_tdt_duration_skip(num_frames=125, durations=durations, seed=args.seed)

    # Hop-normalized latency calibration across standard Cache-Aware chunk profiles
    calibration_profiles = []
    for c_ms in (80, 160, 560, 1120):
        c_frames = int(round(c_ms / enc_frame_ms))
        # Analytical A800 Tensor Core/FP32 compute estimate per chunk (~6.5 ms base + 1.1 ms/enc_frame)
        est_compute_ms = round(6.5 + 1.1 * c_frames, 2)
        rtf_hop = round(est_compute_ms / float(c_ms), 4)
        calibration_profiles.append(
            {
                "chunk_ms": c_ms,
                "encoder_frames_per_chunk": c_frames,
                "algorithmic_lookahead_ms": c_ms,
                "est_a800_chunk_compute_ms": est_compute_ms,
                "rtf_hop": rtf_hop,
                "realtime_safe": rtf_hop < 0.70,
            }
        )

    onnx_contract = {
        "opset_version": args.onnx_opset,
        "inputs": {
            "audio_signal": ["B", n_mels, "T_mel_chunk"],
            "length": ["B"],
            "cache_last_channel": [n_layers, "B", args.left_context_frames, hidden_size],
            "cache_last_time": [n_layers, "B", hidden_size, kernel_size - 1],
            "cache_last_channel_len": ["B"],
        },
        "outputs": {
            "outputs": ["B", hidden_size, "T_enc_chunk"],
            "encoded_lengths": ["B"],
            "cache_last_channel_next": [n_layers, "B", args.left_context_frames, hidden_size],
            "cache_last_time_next": [n_layers, "B", hidden_size, kernel_size - 1],
            "cache_last_channel_len_next": ["B"],
        },
    }

    return {
        "status": "ok",
        "recipe_id": "r04",
        "mode": "dry-run",
        "specimen_loaded": bool(cfg),
        "hardware": hw,
        "model_spec": {
            "architecture": "ParakeetForTDT (Cache-Aware FastConformer)",
            "encoder_layers": n_layers,
            "hidden_size": hidden_size,
            "subsampling_factor": subsampling,
            "encoder_frame_ms": enc_frame_ms,
            "vocab_size": int(cfg.get("vocab_size", 8193)),
            "blank_token_id": int(cfg.get("blank_token_id", 8192)),
            "durations": durations,
        },
        "streaming_parity": parity,
        "tdt_skip_simulation": tdt_sim,
        "onnx_io_contract": onnx_contract,
        "latency_calibration": calibration_profiles,
    }


def run_export(args: argparse.Namespace, hw: dict[str, Any]) -> None:
    missing: list[str] = []
    for pkg in ("torch", "onnx"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r04", "export", missing), code=3)
    summary = run_dry_run(args, hw)
    summary["mode"] = "export_preflight_ready"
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
    run_export(args, hw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
