"""Standalone zero-GPU teaching lab for Chapter 00a (First Omni Lab).

Demonstrates:
1. 16 kHz four-vowel formant waveform synthesis (/a/ -> /i/ -> /u/ -> /e/).
2. 100 Hz HTK Log-Mel extraction + temporal average pooling (50 Hz default; 12.5 Hz with --pool 8).
3. In-frame multi-stage Residual Vector Quantization (RVQ, Q=1..8) with zero cross-frame encoding delay,
   reporting nominal token hop `frame_buf_ms = 1000.0 / f_tok` (20.0 ms @ 50 Hz, 80.0 ms @ 12.5 Hz).
4. Cascaded half-duplex (1150 ms) vs. native full-duplex (320 ms, 3.59x) TTFA turn-taking budget.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any
import wave
import numpy as np

MAX_Q_STAGES = 32
MAX_BITS = 16


def _validate_lab_params(
    *,
    fs: int,
    dur: float,
    n_fft: int,
    hop: int,
    n_mels: int = 40,
    pool: int,
    q_max: int,
    bits: int,
    vad_eot: float,
) -> tuple[int, int, int]:
    """Validate CLI and API parameters before running synthesis or k-means.

    Returns ``(n_samples, n_frames, t_tok)`` when valid; raises ``ValueError`` with a
    concise pedagogical message otherwise.
    """
    if isinstance(fs, bool) or not isinstance(fs, int) or fs < 1:
        raise ValueError(f"fs must be a positive integer sample rate in Hz (>= 1, got {fs!r}).")
    if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not math.isfinite(dur) or dur <= 0.0:
        raise ValueError(f"dur must be a finite positive duration in seconds (> 0, got {dur!r}).")
    if isinstance(n_fft, bool) or not isinstance(n_fft, int) or n_fft < 2:
        raise ValueError(f"n_fft must be an integer FFT window length >= 2 (got {n_fft!r}).")
    if isinstance(hop, bool) or not isinstance(hop, int) or hop < 1:
        raise ValueError(f"hop must be a positive integer STFT hop length >= 1 (got {hop!r}).")
    if isinstance(n_mels, bool) or not isinstance(n_mels, int) or n_mels < 1:
        raise ValueError(f"n_mels must be a positive integer Mel band count >= 1 (got {n_mels!r}).")

    n = int(round(fs * dur))
    n_frames = 1 + (n - n_fft) // hop
    if n_frames < 1:
        raise ValueError(
            f"Utterance is too short ({n} samples) for n_fft={n_fft}, hop={hop} (yields {n_frames} frames)."
        )

    if pool < 1:
        raise ValueError(
            f"--pool must be a positive integer frame-pooling stride (>= 1, got {pool}). "
            "Try comparing --pool 1 (100 Hz), --pool 2 (50 Hz), and --pool 8 (12.5 Hz)."
        )
    if pool > n_frames:
        raise ValueError(
            f"--pool {pool} exceeds the {n_frames} available 100 Hz Mel frames for this {dur:.2f} s utterance "
            f"(leaves 0 pooled frames). Choose 1 <= --pool <= {n_frames}; try --pool 2 (50 Hz) or --pool 8 (12.5 Hz)."
        )

    if q_max < 1 or q_max > MAX_Q_STAGES:
        raise ValueError(
            f"--q-max must be between 1 and {MAX_Q_STAGES} (got {q_max}). "
            "This lab fits Q=1..q_max sequential RVQ residual stages; try --q-max 4 or --q-max 8."
        )

    if bits < 1 or bits > MAX_BITS:
        raise ValueError(
            f"--bits must be between 1 and {MAX_BITS} (got {bits}) so codebook size K = 2**bits is valid "
            "(2..65536). Try --bits 2 (K=4) or --bits 3 (K=8)."
        )

    if isinstance(vad_eot, bool) or not math.isfinite(vad_eot) or vad_eot < 0.0:
        raise ValueError(
            f"--vad-eot must be a finite non-negative number of milliseconds (got {vad_eot}). "
            "Try --vad-eot 300 (default) or --vad-eot 150."
        )

    t_tok = n_frames // pool
    k_size = 1 << bits
    if k_size > t_tok:
        if t_tok < 2:
            raise ValueError(
                f"--pool {pool} leaves only {t_tok} pooled frame(s) out of {n_frames} Mel frames, "
                f"which is fewer than the minimum codebook size K=2 (--bits 1). "
                f"Reduce --pool (e.g., --pool {n_frames // 2} or lower; default is --pool 2)."
            )
        max_bits_for_pool = min(MAX_BITS, int(math.floor(math.log2(t_tok))))
        raise ValueError(
            f"Codebook size K = 2**{bits} = {k_size} exceeds available pooled frames "
            f"(t_tok = {t_tok} at --pool {pool}). Deterministic k-means needs at least K distinct frames; "
            f"lower --bits (up to --bits {max_bits_for_pool}) or reduce --pool (e.g., default --pool 2 --bits 3)."
        )

    return n, n_frames, t_tok


def run_first_omni_lab(
    *,
    fs: int = 16000,
    dur: float = 2.56,
    n_fft: int = 400,
    hop: int = 160,
    n_mels: int = 40,
    pool: int = 2,
    bits: int = 3,
    q_max: int = 8,
    vad_eot: float = 300.0,
    seed: int = 2026,
    save_wav_path: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute the 00a starter RVQ + TTFA lab and return structured metrics."""
    n, n_frames, t_tok = _validate_lab_params(
        fs=fs,
        dur=dur,
        n_fft=n_fft,
        hop=hop,
        n_mels=n_mels,
        pool=pool,
        q_max=q_max,
        bits=bits,
        vad_eot=vad_eot,
    )
    rng = np.random.default_rng(seed)

    # 1. Synthesize a 16 kHz four-vowel waveform (/a/ -> /i/ -> /u/ -> /e/)
    t = np.arange(n, dtype=np.float64) / fs

    f0 = 135.0 + 35.0 * np.sin(2.0 * np.pi * 0.75 * t) + 12.0 * np.cos(2.0 * np.pi * 1.9 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs

    anchor_t = [0.0, 0.85, 1.71, dur]
    f1 = np.interp(t, anchor_t, [730.0, 270.0, 300.0, 530.0])
    f2 = np.interp(t, anchor_t, [1090.0, 2290.0, 870.0, 1840.0])
    f3 = np.interp(t, anchor_t, [2440.0, 3010.0, 2240.0, 2480.0])

    wav = np.zeros(n, dtype=np.float64)
    for h in range(1, 28):
        harm_hz = h * f0
        formant_env = (
            1.0 / (1.0 + ((harm_hz - f1) / 85.0) ** 2)
            + 1.0 / (1.0 + ((harm_hz - f2) / 115.0) ** 2)
            + 1.0 / (1.0 + ((harm_hz - f3) / 175.0) ** 2)
        )
        wav += (formant_env / (h ** 0.7)) * np.sin(h * phase)

    wav += 0.025 * np.std(wav) * rng.standard_normal(n)
    wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

    if save_wav_path is not None:
        pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(save_wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(pcm16.tobytes())
        if not quiet:
            print(f"Saved playable audio: {save_wav_path} (16 kHz mono PCM16)")

    # 2. Compute 100 Hz Log-Mel spectrogram, then pool to f_tok = (fs / hop) / pool
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
    frames = np.empty((n_frames, n_fft), dtype=np.float64)
    for i in range(n_frames):
        start = i * hop
        frames[i] = wav[start : start + n_fft] * win

    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2

    max_mel = 2595.0 * np.log10(1.0 + (fs / 2.0) / 700.0)
    mel_pts = np.linspace(0.0, max_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    freqs = np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        left_hz, center_hz, right_hz = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        rising = (freqs - left_hz) / max(center_hz - left_hz, 1e-12)
        falling = (right_hz - freqs) / max(right_hz - center_hz, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))

    log_mel = np.log(np.maximum(fb @ power, 1e-10))
    f_tok = (fs / hop) / pool

    ref = log_mel[:, : t_tok * pool].copy()
    ref -= ref.mean(axis=1, keepdims=True)
    x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

    # 3. Deterministic multi-stage RVQ (Q = 1..q_max, codebook size K = 2**bits)
    k_size = 2 ** bits
    sig_pow = float(np.mean(ref ** 2))
    residual = x.copy()
    recon = np.zeros_like(x)
    frame_buf_ms = 1000.0 / f_tok
    first_group_samples = n_fft + (pool - 1) * hop
    first_group_ms = 1000.0 * first_group_samples / fs

    if not quiet:
        print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")

        print(f"First group: {first_group_samples} samples ({first_group_ms:.1f} ms of audio)")

    stages: list[dict[str, float | int]] = []
    for q in range(1, q_max + 1):
        init_idx = rng.choice(t_tok, size=k_size, replace=False)
        cb = residual[init_idx].copy()

        for _ in range(12):
            sq_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
            nearest = np.argmin(sq_dist, axis=-1)
            for c in range(k_size):
                members = residual[nearest == c]
                if members.size > 0:
                    cb[c] = members.mean(axis=0)

        final_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        q_vec = cb[np.argmin(final_dist, axis=-1)]
        recon += q_vec
        residual -= q_vec

        if q in (1, 2, 4, 8) or q == q_max:
            upsampled = np.repeat(recon.T, pool, axis=1)
            err_pow = max(float(np.mean((ref - upsampled) ** 2)), 1e-12)
            snr = 10.0 * np.log10(sig_pow / err_pow)
            bitrate_kbps = f_tok * q * bits / 1000.0
            stages.append(
                {
                    "q": q,
                    "bitrate_kbps": round(float(bitrate_kbps), 4),
                    "mel_snr_db": round(float(snr), 4),
                    "frame_buf_ms": round(float(frame_buf_ms), 4),
                }
            )
            if not quiet:
                print(
                    f"  Q={q} | bitrate={bitrate_kbps:5.2f} kbps | "
                    f"100 Hz Mel SNR={snr:5.2f} dB | frame_buf={frame_buf_ms:4.1f} ms"
                )

    cascaded_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0
    duplex_ms = 80.0 + 100.0 + 60.0 + 80.0
    speedup_x = cascaded_ms / duplex_ms
    if not quiet:
        print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={speedup_x:.2f}x")

    return {
        "samples": n,
        "token_rate_hz": float(f_tok),
        "token_frames": int(t_tok),
        "codebook_size": int(k_size),
        "frame_buf_ms": float(frame_buf_ms),
        "first_group_samples": int(first_group_samples),
        "first_group_ms": float(first_group_ms),
        "stages": stages,
        "cascaded_ms": float(cascaded_ms),
        "duplex_ms": float(duplex_ms),
        "speedup_x": float(speedup_x),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for Chapter 00a First Omni Lab."""
    parser = argparse.ArgumentParser(
        description="Chapter 00a First Omni Lab (in-frame RVQ + TTFA budget)."
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=2,
        help="Temporal pooling factor (positive int, 1..254 for 2.56 s; 2 -> 50 Hz, 8 -> 12.5 Hz).",
    )
    parser.add_argument(
        "--q-max",
        type=int,
        default=8,
        help=f"Number of RVQ residual stages (1..{MAX_Q_STAGES}).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=3,
        help=f"Bits per codebook stage (1..{MAX_BITS}, K = 2**bits <= pooled frames).",
    )
    parser.add_argument(
        "--vad-eot",
        type=float,
        default=300.0,
        help="Cascaded silence endpoint wait in ms (>= 0).",
    )
    parser.add_argument(
        "--save-wav",
        action="store_true",
        help="Write 16 kHz playable first_vowel.wav.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _validate_lab_params(
            fs=16000,
            dur=2.56,
            n_fft=400,
            hop=160,
            pool=args.pool,
            q_max=args.q_max,
            bits=args.bits,
            vad_eot=args.vad_eot,
        )
    except ValueError as exc:
        parser.error(str(exc))

    run_first_omni_lab(
        pool=args.pool,
        q_max=args.q_max,
        bits=args.bits,
        vad_eot=args.vad_eot,
        save_wav_path=Path("first_vowel.wav") if args.save_wav else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
