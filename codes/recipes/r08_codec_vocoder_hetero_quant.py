#!/usr/bin/env python3
"""Recipe R08: Neural Codec & Vocoder Heterogeneous Quantization (Outlier + FP32 Tail Protection).

Hardware & Dependency Contract:
  - Enforces the 3-subsystem heterogeneous quantization rule (Ch14 §14.3):
      1. Thinker LLM backbone: W4A16 Marlin (sm_80) / FP8 (sm_89) / NVFP4 (sm_120);
      2. Audio Encoder / Codec front-end: W8A16/INT8 with low-frequency outlier channel protection;
      3. Neural Vocoder / Mimi decoder tail (last 2 layers): LOCKED to FP32/FP16 to preserve
         4–8 kHz fricatives/sibilants (Audio Redline #4).
  - Enforces fail-closed architecture dispatch (`sm_80` rejects `fp8_native` and `cu130`).
  - `--mode dry-run`: pure CPU (stdlib + NumPy) loading Mimi config (`08_kyutai_mimi_config.json`)
    and running a real spectral quantization probe comparing Naive Uniform INT4 vs
    Heterogeneous Quantization on a synthetic 16 kHz voiced + 4–7.5 kHz sibilant waveform.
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
        description="R08: Neural Codec & Vocoder heterogeneous quantization recipe."
    )
    p.add_argument("--mode", choices=("dry-run", "quantize"), default="dry-run")
    p.add_argument("--arch", choices=("sm_80", "sm_89", "sm_120", "cpu"), default="sm_80")
    p.add_argument("--dtype", default="w4a16_marlin")
    p.add_argument("--cuda-tag", default="cu124")
    p.add_argument("--outlier-channel-pct", type=float, default=5.0)
    p.add_argument("--vocoder-tail-precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--seed", type=int, default=42)
    return p


def _uniform_sym_quant(x: np.ndarray, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    scale = float(np.max(np.abs(x))) / max(qmax, 1)
    if scale < 1e-12:
        return x.copy()
    return np.clip(np.round(x / scale), -qmax, qmax) * scale


def _hf_log_spectral_distance_db(ref: np.ndarray, test: np.ndarray, sr: int = 16000) -> float:
    """Compute 4–8 kHz high-frequency Log-Spectral Distance (dB) for sibilant fidelity."""
    n_fft = 512
    hop = 256
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hf_mask = (freqs >= 4000.0) & (freqs <= 7800.0)

    lsds: list[float] = []
    for start in range(0, len(ref) - n_fft + 1, hop):
        r_mag = np.abs(np.fft.rfft(ref[start : start + n_fft] * win))[hf_mask]
        t_mag = np.abs(np.fft.rfft(test[start : start + n_fft] * win))[hf_mask]
        diff_db = 20.0 * np.log10((t_mag + 1e-6) / (r_mag + 1e-6))
        lsds.append(float(np.sqrt(np.mean(diff_db**2))))
    return float(np.mean(lsds)) if lsds else 0.0


def _sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    sig_pow = float(np.mean(ref**2)) + 1e-12
    err_pow = float(np.mean((ref - test) ** 2)) + 1e-12
    return 10.0 * float(np.log10(sig_pow / err_pow))


def _run_sibilant_and_outlier_probe(outlier_pct: float, seed: int) -> dict[str, Any]:
    """Compare Naive Uniform INT4 vs Heterogeneous Quant (Outlier + FP32 Tail)."""
    rng = np.random.default_rng(seed)
    sr = 16000
    n = sr  # 1.0 s signal
    t = np.arange(n, dtype=np.float64) / sr

    # Low-frequency dominant voiced harmonics (outlier energy channels, 180-540 Hz)
    low_voiced = 0.85 * np.sin(2.0 * np.pi * 180.0 * t) + 0.45 * np.sin(2.0 * np.pi * 360.0 * t)
    # High-frequency 4.5-7.2 kHz sibilant burst (e.g. Mandarin s/sh/x fricatives, lower amplitude)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    sib_band = ((freqs >= 4500.0) & (freqs <= 7200.0)).astype(np.float64)
    sibilant = np.fft.irfft(spec * sib_band, n=n)
    sibilant = sibilant / (np.std(sibilant) + 1e-12) * 0.055
    # Gate sibilant into two realistic fricative bursts
    env = ((t >= 0.15) & (t <= 0.40)) | ((t >= 0.60) & (t <= 0.85))
    sibilant = sibilant * env.astype(np.float64)

    ref_wave = low_voiced + sibilant

    # Subband filterbank (32 channels) simulating codec/vocoder hidden feature channels
    # Channel 0..1 carry strong low-freq outliers; channels 18..30 carry subtle 4-8 kHz sibilants
    n_fft_fb = 64
    hop_fb = 32
    n_frames = (n - n_fft_fb) // hop_fb + 1
    win = np.hanning(n_fft_fb)

    # Naive uniform INT4 across entire vocoder tail -> quantization noise swamps 4-8 kHz sibilants!
    naive_int4_wave = _uniform_sym_quant(ref_wave, bits=4)

    # Heterogeneous quantization:
    # 1) Protect top outlier_pct% high-magnitude low-freq channels in FP16/FP32
    # 2) Quantize mid-band body to INT8 (W8A16/INT8)
    # 3) Lock vocoder tail synthesis (final 2 layers) to FP32 -> preserves HF sibilants cleanly
    out_wave = np.zeros(n, dtype=np.float64)
    norm_win = np.zeros(n, dtype=np.float64)
    n_bins = n_fft_fb // 2 + 1
    n_outlier_bins = max(2, int(round(n_bins * (outlier_pct / 100.0))))

    for i in range(n_frames):
        s = i * hop_fb
        frame = ref_wave[s : s + n_fft_fb] * win
        X = np.fft.rfft(frame)
        # Protect low-freq outlier bins in FP32; quantize remaining intermediate features to INT8
        X_q = X.copy()
        mid_re = _uniform_sym_quant(X.real[n_outlier_bins:], bits=8)
        mid_im = _uniform_sym_quant(X.imag[n_outlier_bins:], bits=8)
        X_q[n_outlier_bins:] = mid_re + 1j * mid_im
        # FP32 vocoder tail inverse transform (zero 4-bit tail collapse)
        rec = np.fft.irfft(X_q, n=n_fft_fb)
        out_wave[s : s + n_fft_fb] += rec * win
        norm_win[s : s + n_fft_fb] += win**2

    valid = norm_win > 1e-8
    hetero_wave = ref_wave.copy()
    hetero_wave[valid] = out_wave[valid] / norm_win[valid]

    naive_hf_lsd = _hf_log_spectral_distance_db(ref_wave, naive_int4_wave, sr)
    hetero_hf_lsd = _hf_log_spectral_distance_db(ref_wave, hetero_wave, sr)
    naive_sqnr = _sqnr_db(ref_wave, naive_int4_wave)
    hetero_sqnr = _sqnr_db(ref_wave, hetero_wave)

    return {
        "outlier_channel_pct_protected": outlier_pct,
        "naive_uniform_int4": {
            "hf_4_8khz_lsd_db": round(naive_hf_lsd, 3),
            "fullband_sqnr_db": round(naive_sqnr, 2),
        },
        "heterogeneous_protected": {
            "hf_4_8khz_lsd_db": round(hetero_hf_lsd, 3),
            "fullband_sqnr_db": round(hetero_sqnr, 2),
        },
        "hf_lsd_improvement_db": round(naive_hf_lsd - hetero_hf_lsd, 3),
        "hetero_beats_naive_int4": bool(hetero_hf_lsd < naive_hf_lsd and hetero_sqnr > naive_sqnr),
    }


def run_dry_run(args: argparse.Namespace, hw: dict[str, Any]) -> dict[str, Any]:
    mimi_cfg = load_specimen_config("08_kyutai_mimi_config.json")
    probe = _run_sibilant_and_outlier_probe(args.outlier_channel_pct, args.seed)

    subsystem_map = {
        "thinker_llm_backbone": {
            "share_of_params_pct": 87.5,
            "precision": hw["dtype"],
            "note": "Bulk memory savings via arch-matched quantization (sm_80: W4A16/W8A16 Marlin).",
        },
        "audio_encoder_and_codec_body": {
            "share_of_params_pct": 8.5,
            "precision": "w8a16_outlier_fp16",
            "outlier_protected_pct": args.outlier_channel_pct,
            "note": "Protects high-kurtosis low-frequency channels from clipping.",
        },
        "neural_vocoder_tail_last_2_layers": {
            "share_of_params_pct": 4.0,
            "precision": args.vocoder_tail_precision,
            "note": "Hard-locked FP32/FP16 to prevent 4–8 kHz sibilant metallic buzz (Redline #4).",
        },
    }

    # Effective weighted compression vs all-BF16 (2.0 B/param)
    bb_b = 0.56 if "4" in hw["dtype"] else (1.05 if "8" in hw["dtype"] else 2.0)
    tail_b = 4.0 if args.vocoder_tail_precision == "fp32" else 2.0
    eff_bytes = 0.875 * bb_b + 0.085 * 1.10 + 0.040 * tail_b
    compression_ratio = round(2.0 / eff_bytes, 2)

    return {
        "status": "ok",
        "recipe_id": "r08",
        "mode": "dry-run",
        "specimen_loaded": bool(mimi_cfg),
        "hardware": hw,
        "codec_spec": {
            "model_type": mimi_cfg.get("model_type", "mimi"),
            "sampling_rate": int(mimi_cfg.get("sampling_rate", 24000)),
            "frame_rate_hz": float(mimi_cfg.get("frame_rate", 12.5)),
            "codebook_size": int(mimi_cfg.get("codebook_size", 2048)),
            "upsampling_ratios": mimi_cfg.get("upsampling_ratios", [8, 6, 5, 4]),
        },
        "three_subsystem_policy": subsystem_map,
        "compression_ratio_vs_bf16": compression_ratio,
        "sibilant_quant_probe": probe,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hw = validate_hardware_policy(args.arch, args.dtype, args.cuda_tag)
    except ValueError as exc:
        fail_closed_exit(str(exc), code=2)

    if args.mode == "dry-run":
        print(json.dumps(run_dry_run(args, hw), ensure_ascii=False, indent=2))
        return 0

    missing: list[str] = []
    for pkg in ("torch", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        fail_closed_exit(format_optional_dep_hint("r08", "quantize", missing), code=3)
    report = run_dry_run(args, hw)
    report["mode"] = "quantize_preflight_ready"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
