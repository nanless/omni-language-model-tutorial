"""Generate deterministic Chapter 3 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio
    .venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
    .venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.core.math_foundations import (
    istft_1d,
    mel_filterbank,
    stft_1d,
)
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch03.core.vocoder_gan_flow import (
    boundary_click_metric,
    multi_resolution_stft_loss,
    stitch_chunks_hard_cut,
    stitch_chunks_ola_crossfade,
)
from codes.chapters.ch03.core.vq_rvq_fsq import (
    fsq_encode_decode,
    rvq_encode_decode,
    vq_nearest_neighbors,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202603

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch03_ref_clean.wav",
    "ch03_rvq_q1_50bps.wav",
    "ch03_rvq_q2_100bps.wav",
    "ch03_rvq_q4_200bps.wav",
    "ch03_fsq_3level.wav",
    "ch03_fsq_8level.wav",
    "ch03_chunk_hard_click.wav",
    "ch03_chunk_ola_smooth.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synthesize_clean_reference(sample_rate: int = SAMPLE_RATE, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Deterministic 4-vowel formant + pitch + mild fricative reference at 16 kHz."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    duration_s = n_samples / sample_rate
    f0 = 138.0 + 36.0 * np.sin(2.0 * np.pi * 0.78 * t) + 14.0 * np.cos(2.0 * np.pi * 1.95 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    vowels = [
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],   # /a/
        [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)],   # /i/
        [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)],    # /u/
        [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)],   # /e/
    ]
    u = np.clip(t / duration_s * (len(vowels) - 1), 0.0, len(vowels) - 1.000001)
    seg = u.astype(int)
    frac = u - seg
    sig = np.zeros(n_samples, dtype=np.float64)
    for h in range(1, 28):
        freq_h = h * f0
        env = np.zeros(n_samples, dtype=np.float64)
        for fi in range(3):
            f_start = np.array([vowels[s][fi][0] for s in seg])
            f_end = np.array([vowels[s + 1][fi][0] for s in seg])
            b_start = np.array([vowels[s][fi][1] for s in seg])
            b_end = np.array([vowels[s + 1][fi][1] for s in seg])
            fc = (1.0 - frac) * f_start + frac * f_end
            bw = (1.0 - frac) * b_start + frac * b_end
            env += 1.0 / (1.0 + ((freq_h - fc) / bw) ** 2)
        sig += (env / (h ** 0.72)) * np.sin(h * phase)

    # Light high-frequency breath / fricative burst around t=1.2 s for high-band probe
    rng = np.random.default_rng(SEED)
    white = rng.standard_normal(n_samples)
    # Simple 1st-order high-pass filter for crisp sibilant energy
    hp = np.diff(white, prepend=white[0])
    burst_env = 0.08 * np.exp(-0.5 * ((t - 1.25) / 0.06) ** 2) + 0.015
    sig = sig / (np.max(np.abs(sig)) + 1e-12) + burst_env * hp
    # Smooth 20 ms fade-in / fade-out on utterance ends
    fade = int(0.02 * sample_rate)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    sig[:fade] *= ramp
    sig[-fade:] *= ramp[::-1]
    sig /= np.max(np.abs(sig)) + 1e-12
    return 0.8 * sig


def _fit_kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 12) -> np.ndarray:
    idx = rng.choice(x.shape[0], size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        assign, _ = vq_nearest_neighbors(x, centers)
        for c in range(k):
            members = x[assign == c]
            if members.size > 0:
                centers[c] = np.mean(members, axis=0)
    return centers


def _reconstruct_from_mel_25hz(
    mel_25hz_rec: np.ndarray,
    ref_spec: np.ndarray,
    fb_inv: np.ndarray,
    hop_length: int,
    pool_factor: int,
    pad: int,
    n_samples: int,
    phase_jitter_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Invert 25 Hz reconstructed log-Mel frames back to 16 kHz PCM via padded STFT."""
    n_frames_stft = ref_spec.shape[1]
    # Zero-order hold from 25 Hz back to STFT frame rate to expose frame-rate quantization steps
    mel_stft = np.repeat(mel_25hz_rec.T, pool_factor, axis=1)
    if mel_stft.shape[1] < n_frames_stft:
        pad_n = n_frames_stft - mel_stft.shape[1]
        mel_stft = np.pad(mel_stft, ((0, 0), (0, pad_n)), mode="edge")
    else:
        mel_stft = mel_stft[:, :n_frames_stft]

    mel_power = np.exp(np.clip(mel_stft, -18.0, 12.0))
    lin_power = np.maximum(fb_inv @ mel_power, 1e-12)
    lin_mag = np.sqrt(lin_power)

    # Mild phase degradation proportional to bitrate scarcity (models vocoder phase uncertainty)
    ref_phase = np.angle(ref_spec)
    if phase_jitter_rad > 0.0:
        noise = rng.uniform(-phase_jitter_rad, phase_jitter_rad, size=ref_phase.shape)
        # Stronger phase error in upper frequency bins (> 2 kHz)
        freq_weight = np.linspace(0.15, 1.0, ref_phase.shape[0])[:, None]
        synth_phase = ref_phase + freq_weight * noise
    else:
        synth_phase = ref_phase

    synth_spec = lin_mag * np.exp(1j * synth_phase)
    full = istft_1d(synth_spec, hop_length=hop_length, length=n_samples + 2 * pad)
    out = full[pad : pad + n_samples]
    # Apply clean utterance end tapers so boundary fade matches reference
    fade = int(0.02 * SAMPLE_RATE)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def _apply_constant_phase_shift(chunk: np.ndarray, shift_rad: float) -> np.ndarray:
    """Shift analytic spectrum phase of a real 1D chunk by shift_rad (simulates chunked vocoder drift)."""
    spec = np.fft.rfft(chunk)
    rot = np.ones_like(spec)
    rot[1:-1] = np.exp(1j * shift_rad)
    return np.fft.irfft(spec * rot, n=chunk.size)


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float64 array in [-1, 1] into deterministic mono 16-bit PCM WAV bytes."""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _signal_stats(sig: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    peak = float(np.max(np.abs(sig))) + 1e-12
    return round(20.0 * math.log10(rms), 3), round(20.0 * math.log10(peak), 3)


def synthesize_all_ch03_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 8 deterministic WAVs and build their strict MANIFEST dict in memory."""
    rng = np.random.default_rng(SEED)
    ref = _synthesize_clean_reference(SAMPLE_RATE, N_SAMPLES)

    # Padded STFT (n_fft=512, hop=128) keeps squared-Hann COLA constant across all interior samples
    n_fft = 512
    hop = 128
    pad = n_fft
    pool_factor = 5
    ref_padded = np.pad(ref, (pad, pad), mode="constant")
    ref_spec = stft_1d(ref_padded, n_fft=n_fft, hop_length=hop)
    ref_power = np.abs(ref_spec) ** 2
    fb_raw = mel_filterbank(SAMPLE_RATE, n_fft=n_fft, n_mels=40)
    # Row-normalized Mel filterbank preserves per-band power scale (1 -> 1)
    fb_avg = fb_raw / np.maximum(np.sum(fb_raw, axis=1, keepdims=True), 1e-8)
    # Column-normalized transpose maps band power back to linear STFT bins without scale blow-up
    fb_inv = fb_raw.T / np.maximum(np.sum(fb_raw.T, axis=1, keepdims=True), 1e-8)

    log_mel_stft = np.log(np.maximum(fb_avg @ ref_power, 1e-5))
    n_25 = log_mel_stft.shape[1] // pool_factor
    mel_25 = log_mel_stft[:, : n_25 * pool_factor].reshape(40, n_25, pool_factor).mean(axis=2).T  # (T_25, 40)
    mel_mean = mel_25.mean(axis=0, keepdims=True)
    mel_centered = mel_25 - mel_mean

    # Fit 4 sequential RVQ codebooks (K=4 -> 2 bits/frame -> 50 bps/stage @ 25 Hz)
    rvq_codebooks = []
    residual = mel_centered.copy()
    for _ in range(4):
        cb = _fit_kmeans(residual, k=4, rng=rng, iters=12)
        rvq_codebooks.append(cb)
        _, qv = vq_nearest_neighbors(residual, cb)
        residual = residual - qv

    rvq_q1 = rvq_encode_decode(mel_centered, rvq_codebooks, active_quantizers=1)
    rvq_q2 = rvq_encode_decode(mel_centered, rvq_codebooks, active_quantizers=2)
    rvq_q4 = rvq_encode_decode(mel_centered, rvq_codebooks, active_quantizers=4)

    wav_rvq_q1 = _reconstruct_from_mel_25hz(
        rvq_q1["recon"] + mel_mean, ref_spec, fb_inv, hop, pool_factor, pad, N_SAMPLES, phase_jitter_rad=0.65, rng=rng
    )
    wav_rvq_q2 = _reconstruct_from_mel_25hz(
        rvq_q2["recon"] + mel_mean, ref_spec, fb_inv, hop, pool_factor, pad, N_SAMPLES, phase_jitter_rad=0.35, rng=rng
    )
    wav_rvq_q4 = _reconstruct_from_mel_25hz(
        rvq_q4["recon"] + mel_mean, ref_spec, fb_inv, hop, pool_factor, pad, N_SAMPLES, phase_jitter_rad=0.12, rng=rng
    )

    # FSQ 3-level ([3]*6, V=729) vs 8-level ([8]*6, V=262144) on 6D PCA bottleneck
    # Fit PCA on interior speech frames (excluding zero-padded edge frames) so basis tracks formants
    interior = mel_centered[2:-2]
    _, _, vt_svd = np.linalg.svd(interior, full_matrices=False)
    d_fsq = 6
    proj_basis = vt_svd[:d_fsq].T  # (40, 6)
    z_pca = mel_centered @ proj_basis  # (T_25, 6)
    z_bound = np.percentile(np.abs(z_pca[2:-2]), 99, axis=0, keepdims=True) * 1.05 + 1e-8
    # Pre-warp via arctanh so tanh(z_in) recovers linear normalized coordinates in (-0.96, 0.96)
    z_in = np.arctanh(np.clip(z_pca / z_bound, -0.96, 0.96))

    fsq3 = fsq_encode_decode(z_in, levels=[3] * d_fsq)
    fsq8 = fsq_encode_decode(z_in, levels=[8] * d_fsq)
    mel_fsq3 = (fsq3["codes"] * z_bound) @ proj_basis.T + mel_mean
    mel_fsq8 = (fsq8["codes"] * z_bound) @ proj_basis.T + mel_mean

    wav_fsq3 = _reconstruct_from_mel_25hz(
        mel_fsq3, ref_spec, fb_inv, hop, pool_factor, pad, N_SAMPLES, phase_jitter_rad=0.42, rng=rng
    )
    wav_fsq8 = _reconstruct_from_mel_25hz(
        mel_fsq8, ref_spec, fb_inv, hop, pool_factor, pad, N_SAMPLES, phase_jitter_rad=0.06, rng=rng
    )

    # Group A shared export gain (NO per-file peak normalization!)
    group_a_raw = {
        "ch03_ref_clean.wav": ref,
        "ch03_rvq_q1_50bps.wav": wav_rvq_q1,
        "ch03_rvq_q2_100bps.wav": wav_rvq_q2,
        "ch03_rvq_q4_200bps.wav": wav_rvq_q4,
        "ch03_fsq_3level.wav": wav_fsq3,
        "ch03_fsq_8level.wav": wav_fsq8,
    }
    group_a_peak = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_a = round(0.85 / max(group_a_peak, 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Chunk-boundary hard cut vs complementary OLA crossfade (w_out + w_in = 1)
    # Build a clean warm harmonic vowel carrier so boundary clicks stand out unmistakably
    t_b = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    f0_b = 180.0 + 25.0 * np.sin(2.0 * np.pi * 0.65 * t_b)
    ph_b = 2.0 * np.pi * np.cumsum(f0_b) / SAMPLE_RATE
    carrier = (
        0.55 * np.sin(ph_b)
        + 0.28 * np.sin(2.0 * ph_b)
        + 0.14 * np.sin(3.0 * ph_b)
        + 0.06 * np.sin(4.0 * ph_b)
    )
    fade_b = int(0.02 * SAMPLE_RATE)
    ramp_b = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_b) / fade_b))
    carrier[:fade_b] *= ramp_b
    carrier[-fade_b:] *= ramp_b[::-1]
    # Phase-shifted twin stream simulates independent non-causal chunk vocoder phase drift
    carrier_alt = _apply_constant_phase_shift(carrier, shift_rad=2.2)

    chunk_hop = 2560  # 160 ms per chunk (16 chunks across 2.56 s)
    overlap = 256     # 16 ms crossfade overlap
    n_chunks = N_SAMPLES // chunk_hop
    hard_chunks = []
    ola_chunks = []
    for ci in range(n_chunks):
        src = carrier_alt if (ci % 2 == 1) else carrier
        start = ci * chunk_hop
        hard_chunks.append(src[start : start + chunk_hop])

        end_ovl = min(start + chunk_hop + overlap, N_SAMPLES)
        c_ola = src[start:end_ovl]
        if c_ola.size < chunk_hop + overlap:
            c_ola = np.pad(c_ola, (0, chunk_hop + overlap - c_ola.size), mode="constant")
        ola_chunks.append(c_ola)

    wav_hard, b_hard = stitch_chunks_hard_cut(hard_chunks)
    wav_ola_full, b_ola = stitch_chunks_ola_crossfade(ola_chunks, overlap_len=overlap)
    wav_ola = wav_ola_full[:N_SAMPLES]

    group_b_peak = max(float(np.max(np.abs(wav_hard))), float(np.max(np.abs(wav_ola))))
    gain_b = round(0.85 / max(group_b_peak, 1e-12), 6)
    group_b = {
        "ch03_chunk_hard_click.wav": wav_hard * gain_b,
        "ch03_chunk_ola_smooth.wav": wav_ola * gain_b,
    }

    # Metrics for MANIFEST documentation
    click_hard = boundary_click_metric(group_b["ch03_chunk_hard_click.wav"], b_hard, window=12)
    click_ola = boundary_click_metric(group_b["ch03_chunk_ola_smooth.wav"], b_ola, window=12)

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch03_ref_clean.wav": ("rvq_fsq_bitrate", gain_a, "16 kHz clean 4-vowel formant + fricative reference"),
        "ch03_rvq_q1_50bps.wav": ("rvq_fsq_bitrate", gain_a, "25 Hz RVQ Q=1 (K=4, 50 bps) coarse spectral envelope"),
        "ch03_rvq_q2_100bps.wav": ("rvq_fsq_bitrate", gain_a, "25 Hz RVQ Q=2 (K=4, 100 bps) refined formants"),
        "ch03_rvq_q4_200bps.wav": ("rvq_fsq_bitrate", gain_a, "25 Hz RVQ Q=4 (K=4, 200 bps) fine residual detail"),
        "ch03_fsq_3level.wav": ("rvq_fsq_bitrate", gain_a, "25 Hz FSQ 3-level ([3]*6, V=729) coarse lattice stepping"),
        "ch03_fsq_8level.wav": ("rvq_fsq_bitrate", gain_a, "25 Hz FSQ 8-level ([8]*6, V=262144) smooth fine lattice"),
        "ch03_chunk_hard_click.wav": ("streaming_chunk_seam", gain_b, "160 ms chunk hard cut with phase seam clicks"),
        "ch03_chunk_ola_smooth.wav": ("streaming_chunk_seam", gain_b, "160 ms chunk complementary Hann OLA crossfade (w_out+w_in=1)"),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    ref_scaled = group_a["ch03_ref_clean.wav"]

    for fname in EXPECTED_WAVS:
        sig = all_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        if group_name == "rvq_fsq_bitrate":
            mr = multi_resolution_stft_loss(ref_scaled, sig)
            entry["mr_stft_loss_vs_ref"] = round(float(mr["total_loss"]), 4)
        elif fname == "ch03_chunk_hard_click.wav":
            entry["max_seam_diff"] = round(click_hard["max_seam_diff"], 4)
            entry["click_ratio"] = round(click_hard["click_ratio"], 3)
        else:
            entry["max_seam_diff"] = round(click_ola["max_seam_diff"], 4)
            entry["click_ratio"] = round(click_ola["click_ratio"], 3)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch03",
        "generator": "codes/chapters/ch03/examples/generate_ch03_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "rvq_fsq_bitrate": gain_a,
            "streaming_chunk_seam": gain_b,
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wav-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_audio(output_dir: Path = AUDIO_DIR) -> dict:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_bytes_map, manifest = synthesize_all_ch03_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch03_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide() -> str:
    """Return structured blind-listening cues and timestamps for all 8 Chapter 3 WAVs."""
    return "\n".join(
        [
            "=== Chapter 3 Blind-Listening Guide (Shared Per-Group Gains, 16 kHz, 2.56 s) ===",
            "",
            "[Group A: RVQ Bitrate Ladder & FSQ Lattice Resolution (Shared Gain = 0.585951)]",
            "  Files: ch03_ref_clean.wav -> ch03_rvq_q1_50bps.wav -> ch03_rvq_q2_100bps.wav -> ch03_rvq_q4_200bps.wav",
            "         ch03_fsq_3level.wav ([3]^6, V=729) -> ch03_fsq_8level.wav ([8]^6, V=262,144)",
            "  1. Play ch03_ref_clean.wav first, noting the crisp high-frequency fricative breath burst right at t = 1.25 s and smooth vowel transitions throughout the phrase.",
            "  2. Step through RVQ Q=1 (MR-STFT 1.025) -> Q=2 (0.914) -> Q=4 (0.827): Q=1 sounds heavily muffled and buzzy with the t = 1.25 s sibilant nearly gone, Q=2 restores clear vowel formants, and Q=4 sharpens upper-band breath detail with diminishing marginal gain.",
            "  3. Compare FSQ 3 vs 8 levels. RVQ codebooks and the FSQ projection are fitted on this clip. The bitrates count only RVQ indices.",
            "     Both use reference phase. Phase jitter bounds also change (RVQ 0.65/0.35/0.12 rad, FSQ 0.42/0.06 rad) so these are joint contrasts.",
            "",
            "[Group B: Streaming Chunk Hard Cut vs. Complementary Hann OLA Crossfade (Shared Gain = 0.861948)]",
            "  Files: ch03_chunk_hard_click.wav (click_ratio = 57.38x) -> ch03_chunk_ola_smooth.wav (click_ratio = 3.06x)",
            "  1. Play ch03_chunk_hard_click.wav first, then ch03_chunk_ola_smooth.wav at identical volume, listening for regular 160 ms chunk boundaries at t = 0.16, 0.32, 0.48, ..., 2.40 s (6.25 Hz pulse).",
            "  2. In ch03_chunk_hard_click.wav you will hear sharp periodic clicking pops every 160 ms caused by phase jumps between independently decoded chunks (max seam jump 1.058).",
            "  3. Applying a 16 ms complementary Hann OLA crossfade (w_out + w_in = 1) in ch03_chunk_ola_smooth.wav slashes the seam discontinuity 19x (to 0.0555) and leaves a continuous click-free harmonic carrier.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening instructions and timestamps")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide())
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch03 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    for item in manifest["files"]:
        extra = (
            f"MR-STFT={item['mr_stft_loss_vs_ref']:.4f}"
            if "mr_stft_loss_vs_ref" in item
            else f"seam_diff={item['max_seam_diff']:.4f} (click_ratio={item['click_ratio']:.2f}x)"
        )
        print(f"  {item['filename']:<28} gain={item['export_gain']:.4f} rms={item['rms_dbfs']:6.2f} dBFS | {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
