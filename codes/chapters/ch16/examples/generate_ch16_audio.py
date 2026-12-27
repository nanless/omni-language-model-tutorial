"""Generate 6 deterministic Chapter 16 audio demonstrations + MANIFEST.json (zero GPU).

All 6 WAV clips share one explicit group export gain (no per-file peak normalization)
so relative loudness and spectral distortion differences are faithfully preserved:
  1. ch16_ref_clean_phrase.wav         - Clean 16 kHz vowel-formant reference phrase
  2. ch16_discrete_low_bitrate_buzz.wav - Coarse low-bitrate single-VQ buzz & staircase formants
  3. ch16_cont_ar_drift_no_sigma.wav    - Continuous AR exposure-bias drift without sigma-VAE
  4. ch16_cont_ar_sigma_vae_stable.wav  - sigma-VAE stabilized continuous latent trajectory
  5. ch16_discrete_diff_2step.wav       - 2-step absorbing-mask discrete diffusion (choppy glitches)
  6. ch16_discrete_diff_8step.wav       - 8-step absorbing-mask discrete diffusion refinement

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --guide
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

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.chapters.audio_inputs import fade_edges, generator_inputs, input_digests

from codes.chapters.ch00.core.math_foundations import log_mel_spectrogram
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch16.core.discrete_diffusion_toy import (
    continuous_ar_exposure_bias_rollout,
    discrete_diffusion_iterative_unmask,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
LATENT_FPS = 25  # 40 ms frame rate (64 frames across 2.56 s)
N_FRAMES = int(round(DURATION_S * LATENT_FPS))  # 64
SEED = 202615

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch16_ref_clean_phrase.wav",
    "ch16_discrete_low_bitrate_buzz.wav",
    "ch16_cont_ar_drift_no_sigma.wav",
    "ch16_cont_ar_sigma_vae_stable.wav",
    "ch16_discrete_diff_2step.wav",
    "ch16_discrete_diff_8step.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)

# 12 canonical formant-pitch clusters covering the 5-vowel continuous speech manifold
# Each row: (f0_hz, F1_hz, F2_hz, F3_hz, spectral_tilt_exp)
CLUSTER_CENTERS = np.array(
    [
        [124.0, 730.0, 1090.0, 2440.0, 0.80],  # 0: /a/ low
        [136.0, 680.0, 1260.0, 2490.0, 0.80],  # 1: /a->i/ glide
        [148.0, 480.0, 1780.0, 2760.0, 0.78],  # 2: /i/ onset
        [156.0, 290.0, 2260.0, 2990.0, 0.76],  # 3: /i/ nucleus
        [152.0, 410.0, 2050.0, 2730.0, 0.78],  # 4: /i->e/ glide
        [144.0, 530.0, 1840.0, 2480.0, 0.80],  # 5: /e/ nucleus
        [138.0, 460.0, 1460.0, 2380.0, 0.82],  # 6: /e->u/ glide
        [132.0, 320.0, 910.0, 2260.0, 0.85],   # 7: /u/ nucleus
        [128.0, 390.0, 880.0, 2310.0, 0.84],   # 8: /u->o/ glide
        [122.0, 560.0, 850.0, 2400.0, 0.82],   # 9: /o/ nucleus
        [116.0, 620.0, 960.0, 2420.0, 0.83],   # 10: /o/ cadence
        [112.0, 690.0, 1050.0, 2430.0, 0.84],  # 11: /o->a/ release
    ],
    dtype=np.float64,
)


def _build_reference_latent_and_tokens() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth 64-frame (25 Hz) acoustic latent trajectory [f0, F1, F2, F3, tilt],
    discrete cluster token sequence (0..11), and smooth syllabic amplitude envelope.
    """
    # Token trajectory traverses the 5-vowel phrase smoothly across 64 frames
    token_path = np.round(np.linspace(0.0, 11.0, N_FRAMES)).astype(np.int64)
    # Add gentle expressive melodic undulation across 5 syllables
    frame_t = np.arange(N_FRAMES, dtype=np.float64) / LATENT_FPS
    z_ref = CLUSTER_CENTERS[token_path].copy()
    z_ref[:, 0] += 8.0 * np.sin(2.0 * math.pi * 1.25 * frame_t)
    z_ref[:, 1] += 22.0 * np.sin(2.0 * math.pi * 0.9 * frame_t)
    z_ref[:, 2] += 45.0 * np.cos(2.0 * math.pi * 0.8 * frame_t)

    # 5-syllable raised-cosine energy envelope across 2.56 s
    sample_t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    syllable_windows = (
        (0.08, 0.52),
        (0.58, 1.02),
        (1.08, 1.52),
        (1.58, 2.02),
        (2.08, 2.48),
    )
    env = np.zeros(N_SAMPLES, dtype=np.float64)
    for s_start, s_end in syllable_windows:
        mask = (sample_t >= s_start) & (sample_t <= s_end)
        u = (sample_t[mask] - s_start) / (s_end - s_start)
        env[mask] = np.sin(math.pi * u) ** 0.8
    return z_ref, token_path, env


def _render_waveform_from_latent(
    z_frames: np.ndarray,
    env: np.ndarray,
    *,
    buzz_amount: float = 0.0,
    drift_roughness: np.ndarray | None = None,
    seed_offset: int = 0,
) -> np.ndarray:
    """Synthesize a 16 kHz mono harmonic-formant waveform from 25 Hz latent frames
    [f0, F1, F2, F3, spectral_tilt].
    """
    rng = np.random.default_rng(SEED + seed_offset)
    frame_idx = np.linspace(0.0, N_FRAMES - 1, N_SAMPLES, dtype=np.float64)
    grid_f = np.arange(N_FRAMES, dtype=np.float64)

    f0_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 0]), 65.0, 420.0)
    f1_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 1]), 180.0, 1500.0)
    f2_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 2]), 550.0, 3400.0)
    f3_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 3]), 1600.0, 4500.0)
    tilt_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 4]), 0.30, 1.40)

    phase = 2.0 * math.pi * np.cumsum(f0_s) / SAMPLE_RATE
    sig = np.zeros(N_SAMPLES, dtype=np.float64)
    bw1, bw2, bw3 = 85.0, 115.0, 175.0

    for h in range(1, 25):
        fh = h * f0_s
        spec_env = (
            1.0 / (1.0 + ((fh - f1_s) / bw1) ** 2)
            + 0.85 / (1.0 + ((fh - f2_s) / bw2) ** 2)
            + 0.55 / (1.0 + ((fh - f3_s) / bw3) ** 2)
        )
        sig += (spec_env / (float(h) ** tilt_s)) * np.sin(h * phase)

    if buzz_amount > 0.0:
        # Simulate coarse VQ spectral quantization buzz (high-frequency harmonic aliasing + staircase)
        q_steps = 12.0
        sig_q = np.round(sig * q_steps) / q_steps
        buzz_hf = np.sin(26.0 * phase) * 0.22 + np.sin(31.0 * phase) * 0.16
        sig = (1.0 - buzz_amount) * sig + buzz_amount * (sig_q + buzz_hf)

    if drift_roughness is not None:
        rough_s = np.interp(frame_idx, grid_f, drift_roughness)
        white = rng.standard_normal(N_SAMPLES)
        # Band-limited metallic artifact proportional to off-manifold latent error
        hp = np.diff(white, prepend=white[0])
        sig = sig + rough_s * (0.28 * hp + 0.35 * np.sin(19.0 * phase))

    sig = sig * env
    # Soft saturation guard mimicking neural decoder tanh output bound
    return np.tanh(sig * 0.38)


def _log_mel_rmse(ref: np.ndarray, test: np.ndarray) -> float:
    lm_ref = log_mel_spectrogram(ref, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
    lm_tst = log_mel_spectrogram(test, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
    return float(np.sqrt(np.mean((lm_tst - lm_ref) ** 2)))


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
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


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_speech_ref() -> np.ndarray:
    """Load 2.56 s clean real speech (en_male_clean.wav) as the shared Chapter 16 reference."""
    wav_path = REAL_AUDIO_DIR / "en_male_clean.wav"
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16 real source: {wav_path}")
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    s0 = int(round(0.15 * SAMPLE_RATE))
    seg = data[s0 : s0 + N_SAMPLES].copy()
    if seg.size < N_SAMPLES:
        seg = np.pad(seg, (0, N_SAMPLES - seg.size))
    seg -= float(np.mean(seg))
    peak = float(np.max(np.abs(seg))) + 1e-12
    return fade_edges(0.76 * (seg / peak), SAMPLE_RATE)


def _stft_real(sig: np.ndarray, n_fft: int = 1280, hop: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """25 Hz (hop=640 @ 16 kHz) Hann-windowed STFT aligned to the 64-frame latent grid."""
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    x_pad = np.pad(sig, (hop, n_fft))
    n_frames = N_FRAMES
    specs = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.complex128)
    for idx in range(n_frames):
        s0 = idx * hop
        specs[idx] = np.fft.rfft(x_pad[s0 : s0 + n_fft] * win, n=n_fft)
    return specs, win


def _istft_real(specs: np.ndarray, win: np.ndarray, n_fft: int = 1280, hop: int = 640) -> np.ndarray:
    x_len = N_SAMPLES + hop + n_fft
    out = np.zeros(x_len, dtype=np.float64)
    norm = np.zeros(x_len, dtype=np.float64)
    for idx in range(specs.shape[0]):
        s0 = idx * hop
        y_fr = np.fft.irfft(specs[idx], n=n_fft) * win
        out[s0 : s0 + n_fft] += y_fr
        norm[s0 : s0 + n_fft] += win ** 2
    y = out[hop : hop + N_SAMPLES] / np.maximum(norm[hop : hop + N_SAMPLES], 1e-12)
    return fade_edges(y, SAMPLE_RATE)


def _apply_real_buzz(sig: np.ndarray, ref_env: np.ndarray, buzz_amount: float) -> np.ndarray:
    """Apply coarse waveform quantization + metallic high-frequency (>4 kHz) codec buzz."""
    t = np.arange(sig.size, dtype=np.float64) / SAMPLE_RATE
    q_steps = 9.0
    sig_q = np.round(sig * q_steps) / q_steps
    # High-frequency metallic codec aliasing harmonics strictly above 4.2 kHz
    buzz_hf = ref_env * (
        0.42 * np.sin(2.0 * math.pi * 4650.0 * t)
        + 0.36 * np.sin(2.0 * math.pi * 5450.0 * t + 0.7)
        + 0.28 * np.sin(2.0 * math.pi * 6350.0 * t + 1.4)
    )
    out = (1.0 - buzz_amount) * sig + buzz_amount * (sig_q + buzz_hf)
    return fade_edges(np.tanh(out * 1.05) / 1.05, SAMPLE_RATE)


def _apply_real_ar_drift(
    ref: np.ndarray,
    z_err_norm: np.ndarray,
    z_drift_delta: np.ndarray,
    roughness: np.ndarray,
    *,
    seed_offset: int,
) -> np.ndarray:
    """Render continuous AR exposure-bias drift (or sigma-VAE stabilization) directly on real speech."""
    specs, win = _stft_real(ref)
    n_bins = specs.shape[1]
    freqs = np.fft.rfftfreq(1280, d=1.0 / SAMPLE_RATE)
    bin_idx = np.arange(n_bins, dtype=np.float64)
    rng = np.random.default_rng(SEED + seed_offset)

    out_specs = specs.copy()
    for f in range(N_FRAMES):
        rgh = float(roughness[f])
        if rgh <= 1e-6:
            # Inside the sigma-VAE tolerance manifold: only subtle amplitude/phase micro-jitter
            scale = 1.0 + 0.015 * float(np.clip(z_drift_delta[f, 0], -1.0, 1.0))
            out_specs[f] = specs[f] * scale
            continue
        mag = np.abs(specs[f])
        ang = np.angle(specs[f])
        # Exposure-bias spectral pitch/formant warp + off-manifold resonant distortion
        warp = float(np.clip(1.0 + 0.16 * rgh * math.sin(0.35 * f + 0.5) + 0.12 * float(z_drift_delta[f, 1]), 0.55, 1.75))
        warped_mag = np.interp(bin_idx / warp, bin_idx, mag, left=0.0, right=0.0)
        # Off-manifold metallic screech & broadband haze proportional to roughness
        hf_mask = (freqs >= 2400.0).astype(np.float64)
        noise_mag = rgh * 0.45 * float(np.mean(mag) + 1e-4) * (0.4 + 1.8 * hf_mask) * np.abs(rng.standard_normal(n_bins))
        comb = 1.0 + 0.60 * rgh * np.sin(2.0 * math.pi * freqs / 380.0)
        new_mag = np.maximum(warped_mag * comb + noise_mag, 0.0)
        new_ang = ang + 1.2 * rgh * rng.uniform(-math.pi, math.pi, size=n_bins)
        out_specs[f] = new_mag * np.exp(1j * new_ang)

    y = _istft_real(out_specs, win)
    return fade_edges(np.tanh(y * 1.1) / 1.1, SAMPLE_RATE)


def _render_real_discrete_diffusion(
    ref: np.ndarray,
    token_path: np.ndarray,
    pred_tokens: np.ndarray,
    *,
    seed_offset: int,
) -> np.ndarray:
    """Render absorbing-mask discrete diffusion tokens on real speech STFT frames."""
    specs, win = _stft_real(ref)
    rng = np.random.default_rng(SEED + seed_offset)
    n_bins = specs.shape[1]
    bin_idx = np.arange(n_bins, dtype=np.float64)
    # Build 12 cluster spectral magnitude prototypes from real speech frames
    cluster_mags = np.zeros((12, n_bins), dtype=np.float64)
    for c in range(12):
        idx = np.where(token_path == c)[0]
        if idx.size > 0:
            cluster_mags[c] = np.mean(np.abs(specs[idx]), axis=0)
        else:
            cluster_mags[c] = np.mean(np.abs(specs), axis=0)

    out_specs = specs.copy()
    for f in range(N_FRAMES):
        p_tok = int(pred_tokens[f])
        t_tok = int(token_path[f])
        if p_tok != t_tok:
            # Mismatched unmasked token replaces local timbre with wrong cluster & abrupt phase glitch
            ref_mag = np.abs(specs[f])
            c_mag = cluster_mags[p_tok % 12]
            e_ratio = (float(np.linalg.norm(ref_mag)) + 1e-6) / (float(np.linalg.norm(c_mag)) + 1e-6)
            shift = 1.0 + 0.04 * (p_tok - t_tok)
            warped = np.interp(bin_idx / max(0.6, min(1.5, shift)), bin_idx, c_mag * e_ratio, left=0.0, right=0.0)
            glitch_phase = np.angle(specs[f]) + 0.9 * rng.uniform(-math.pi, math.pi, size=n_bins)
            out_specs[f] = (0.15 * ref_mag + 0.85 * warped) * np.exp(1j * glitch_phase)
    return _istft_real(out_specs, win)


def quantization_controls() -> dict[str, np.ndarray]:
    """Render a two-factor comparison from real speech (en_male_clean.wav) isolating coarse VQ vs HF buzz."""
    ref = _load_real_speech_ref()
    specs, win = _stft_real(ref)
    freqs = np.fft.rfftfreq(1280, d=1.0 / SAMPLE_RATE)

    # Active speech envelope for envelope-following buzz
    kernel = np.ones(320, dtype=np.float64) / 320.0
    ref_env = np.sqrt(np.convolve(ref * ref, kernel, mode="same") + 1e-8)
    ref_env = ref_env / (float(np.max(ref_env)) + 1e-12)

    # Coarse-only: 12.5 Hz frame hold (every 2 frames) + 4-centroid spectral magnitude VQ + 3.6 kHz narrowband cutoff
    _, token_path, _ = _build_reference_latent_and_tokens()
    coarse_ids = (token_path[::2] // 3) * 3
    coarse_seq = np.repeat(coarse_ids, 2)[:N_FRAMES]
    coarse_mags = {}
    for cid in (0, 3, 6, 9):
        mask = (token_path // 3) * 3 == cid
        coarse_mags[cid] = np.mean(np.abs(specs[mask]), axis=0)
    coarse_specs = specs.copy()
    for f in range(N_FRAMES):
        src_mag = np.abs(specs[f])
        c_mag = coarse_mags[int(coarse_seq[f])]
        scale = (float(np.linalg.norm(src_mag)) + 1e-8) / (float(np.linalg.norm(c_mag)) + 1e-8)
        coarse_specs[f] = (c_mag * scale) * np.exp(1j * np.angle(specs[f]))
    # Strict 3.5 kHz low-pass on coarse-only so upper_band_share (>4 kHz) < 0.001
    coarse_specs[:, freqs > 3500.0] = 0.0
    coarse_only = _istft_real(coarse_specs, win)
    # Final brick-wall LPF in full-clip FFT to eliminate any Hann window sidelobe leakage above 4 kHz
    sp_c = np.fft.rfft(coarse_only)
    fr_c = np.fft.rfftfreq(coarse_only.size, d=1.0 / SAMPLE_RATE)
    sp_c[fr_c > 3600.0] = 0.0
    coarse_only = fade_edges(np.fft.irfft(sp_c, n=coarse_only.size), SAMPLE_RATE)

    buzz_only = _apply_real_buzz(ref, ref_env, buzz_amount=0.65)
    coarse_plus_buzz = _apply_real_buzz(coarse_only, ref_env, buzz_amount=0.65)
    return {
        "reference": ref,
        "coarse_only": coarse_only,
        "buzz_only": buzz_only,
        "coarse_plus_buzz": coarse_plus_buzz,
    }


def synthesize_all_ch16_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 16 WAVs + MANIFEST dict from real speech (en_male_clean.wav)."""
    z_ref, token_path, _ = _build_reference_latent_and_tokens()

    controls = quantization_controls()
    wav_ref = controls["reference"]
    wav_disc_buzz = controls["coarse_plus_buzz"]

    # Standardize latent sequence for continuous AR rollout (sigma-VAE vs no sigma-VAE)
    z_mean = np.mean(z_ref, axis=0, keepdims=True)
    z_std = np.std(z_ref, axis=0, keepdims=True) + 1e-6
    z_norm = (z_ref - z_mean) / z_std

    # 3. Continuous AR exposure-bias drift WITHOUT sigma-VAE (sigma_train_inj = 0.0)
    roll_no_sig = continuous_ar_exposure_bias_rollout(
        z_norm,
        transition_a=0.96,
        feedback_gain=0.11,
        sigma_train_inj=0.0,
        step_noise_std=0.025,
        n_trials=8,
        seed=SEED + 3,
    )
    z_drift_norm = np.asarray(roll_no_sig["sample_trajectory"], dtype=np.float64)
    drift_delta = np.clip(z_drift_norm - z_norm, -3.5, 3.5)
    drift_err_frame = np.linalg.norm(z_drift_norm - z_norm, axis=-1)
    roughness_drift = np.clip((drift_err_frame - 0.18) / 1.8, 0.0, 1.45)
    wav_ar_drift = _apply_real_ar_drift(
        wav_ref, drift_err_frame, drift_delta, roughness_drift, seed_offset=3
    )

    # 4. sigma-VAE stabilized continuous AR trajectory (sigma_train_inj = 0.40)
    roll_sigma = continuous_ar_exposure_bias_rollout(
        z_norm,
        transition_a=0.96,
        feedback_gain=0.11,
        sigma_train_inj=0.40,
        step_noise_std=0.025,
        n_trials=8,
        seed=SEED + 3,
    )
    z_stab_norm = np.asarray(roll_sigma["sample_trajectory"], dtype=np.float64)
    stab_delta = z_stab_norm - z_norm
    stab_err_frame = np.linalg.norm(stab_delta, axis=-1)
    roughness_stab = np.clip((stab_err_frame - 0.95) / 2.2, 0.0, 0.4)
    wav_ar_stable = _apply_real_ar_drift(
        wav_ref, stab_err_frame, stab_delta, roughness_stab, seed_offset=4
    )

    # 5 & 6. Absorbing-mask discrete diffusion: 2-step coarse vs. 8-step iterative refinement
    diff_2 = discrete_diffusion_iterative_unmask(
        token_path,
        vocab_size=12,
        mask_id=12,
        n_steps=2,
        schedule="cosine",
        strategy="confidence",
        temperature=0.55,
        coupling_strength=2.8,
        seed=SEED + 5,
    )
    diff_8 = discrete_diffusion_iterative_unmask(
        token_path,
        vocab_size=12,
        mask_id=12,
        n_steps=8,
        schedule="cosine",
        strategy="confidence",
        temperature=0.55,
        coupling_strength=2.8,
        seed=SEED + 5,
    )
    wav_diff2 = _render_real_discrete_diffusion(wav_ref, token_path, diff_2["tokens"], seed_offset=5)
    wav_diff8 = _render_real_discrete_diffusion(wav_ref, token_path, diff_8["tokens"], seed_offset=6)

    raw_signals = {
        "ch16_ref_clean_phrase.wav": wav_ref,
        "ch16_discrete_low_bitrate_buzz.wav": wav_disc_buzz,
        "ch16_cont_ar_drift_no_sigma.wav": wav_ar_drift,
        "ch16_cont_ar_sigma_vae_stable.wav": wav_ar_stable,
        "ch16_discrete_diff_2step.wav": wav_diff2,
        "ch16_discrete_diff_8step.wav": wav_diff8,
    }

    # ONE shared export gain across all 6 tracks (strictly no per-file peak normalization!)
    shared_peak = max(float(np.max(np.abs(s))) for s in raw_signals.values())
    shared_gain = round(0.85 / max(shared_peak, 1e-12), 6)
    scaled_signals = {k: v * shared_gain for k, v in raw_signals.items()}

    ref_scaled = scaled_signals["ch16_ref_clean_phrase.wav"]
    mel_rmse = {
        fname: round(_log_mel_rmse(ref_scaled, sig), 4)
        for fname, sig in scaled_signals.items()
    }
    # Late-half (1.28..2.56 s) vs early-half (0..1.28 s) log-Mel RMSE for exposure-bias audit
    half = N_SAMPLES // 2
    drift_early_rmse = round(_log_mel_rmse(ref_scaled[:half], scaled_signals["ch16_cont_ar_drift_no_sigma.wav"][:half]), 4)
    drift_late_rmse = round(_log_mel_rmse(ref_scaled[half:], scaled_signals["ch16_cont_ar_drift_no_sigma.wav"][half:]), 4)
    stab_late_rmse = round(_log_mel_rmse(ref_scaled[half:], scaled_signals["ch16_cont_ar_sigma_vae_stable.wav"][half:]), 4)

    descriptions = {
        "ch16_ref_clean_phrase.wav": "Clean 16 kHz real speech reference phrase (en_male_clean.wav)",
        "ch16_discrete_low_bitrate_buzz.wav": "Four-centroid 12.5 Hz coarse VQ spectral collapse on real speech with added waveform rounding and HF metallic buzz",
        "ch16_cont_ar_drift_no_sigma.wav": "Open-loop continuous AR rollout without sigma-VAE (lambda_cl=1.07) on real speech: compounding late-half exposure-bias drift",
        "ch16_cont_ar_sigma_vae_stable.wav": "Open-loop continuous AR rollout stabilized by sigma-VAE noise injection (sigma=0.40, lambda_cl<1) on real speech",
        "ch16_discrete_diff_2step.wav": "2-step parallel absorbing-mask discrete diffusion decoding on real speech: premature simultaneous unmasking glitches",
        "ch16_discrete_diff_8step.wav": "8-step iterative confidence-based absorbing-mask discrete diffusion refinement on real speech: restored coherence",
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = scaled_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        entry: dict = {
            "filename": fname,
            "group": "paradigm_f_comparison",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": shared_gain,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "log_mel_rmse_vs_ref": mel_rmse[fname],
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": descriptions[fname],
        }
        if fname == "ch16_discrete_diff_2step.wav":
            entry["diffusion_steps"] = 2
            entry["token_accuracy"] = round(float(diff_2["token_accuracy"]), 4)
            entry["transition_accuracy"] = round(float(diff_2["transition_accuracy"]), 4)
        elif fname == "ch16_discrete_diff_8step.wav":
            entry["diffusion_steps"] = 8
            entry["token_accuracy"] = round(float(diff_8["token_accuracy"]), 4)
            entry["transition_accuracy"] = round(float(diff_8["transition_accuracy"]), 4)
        elif fname == "ch16_cont_ar_drift_no_sigma.wav":
            entry["lambda_closed_loop"] = round(float(roll_no_sig["lambda_closed_loop"]), 4)
            entry["early_half_mel_rmse"] = drift_early_rmse
            entry["late_half_mel_rmse"] = drift_late_rmse
        elif fname == "ch16_cont_ar_sigma_vae_stable.wav":
            entry["lambda_closed_loop"] = round(float(roll_sigma["lambda_closed_loop"]), 4)
            entry["late_half_mel_rmse"] = stab_late_rmse
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch16",
        "generator": "codes/chapters/ch16/examples/generate_ch16_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "paradigm_f_comparison": shared_gain,
        },
        "diagnostics": {
            "quantization_controls_log_mel_rmse": {
                key: round(_log_mel_rmse(ref_scaled, raw * shared_gain), 4)
                for key, raw in controls.items()
            },
            "no_sigma_lambda_cl": round(float(roll_no_sig["lambda_closed_loop"]), 4),
            "sigma_vae_lambda_cl": round(float(roll_sigma["lambda_closed_loop"]), 4),
            "drift_early_half_mel_rmse": drift_early_rmse,
            "drift_late_half_mel_rmse": drift_late_rmse,
            "sigma_vae_late_half_mel_rmse": stab_late_rmse,
            "diff_2step_token_acc": round(float(diff_2["token_accuracy"]), 4),
            "diff_8step_token_acc": round(float(diff_8["token_accuracy"]), 4),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch15_assets = synthesize_all_ch16_assets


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
    wav_bytes_map, manifest = synthesize_all_ch16_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch16_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def _load_or_synthesize_manifest(output_dir: Path = AUDIO_DIR) -> dict:
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists():
        return strict_json_loads(manifest_path.read_bytes())
    _, manifest = synthesize_all_ch16_assets()
    return manifest


def format_listening_guide(lang: str = "zh", output_dir: Path = AUDIO_DIR) -> str:
    """Return concise 3-sentence blind-listening guides for every Chapter 17 (package ch16) audio comparison pair."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    manifest = _load_or_synthesize_manifest(output_dir)
    by_name = {item["filename"]: item for item in manifest["files"]}
    gain = manifest["shared_group_gains"]["paradigm_f_comparison"]
    diag = manifest["diagnostics"]
    qctrl = diag["quantization_controls_log_mel_rmse"]
    f_buzz = by_name["ch16_discrete_low_bitrate_buzz.wav"]
    f_drift = by_name["ch16_cont_ar_drift_no_sigma.wav"]
    f_stab = by_name["ch16_cont_ar_sigma_vae_stable.wav"]
    f_d2 = by_name["ch16_discrete_diff_2step.wav"]
    f_d8 = by_name["ch16_discrete_diff_8step.wav"]
    if lang == "zh":
        return "\n".join(
            [
                f"=== 第 17 章盲听指南（单一共享导出增益 = {gain:.4f}，16 kHz 单声道，真实英文男声母源 en_male_clean.wav）===",
                "",
                "[对比 A：干净真实男声参考 vs. 低码率离散粗量化蜂鸣伪影]",
                "  文件：ch16_ref_clean_phrase.wav -> ch16_discrete_low_bitrate_buzz.wav",
                "  1. 固定音量先播放 ch16_ref_clean_phrase.wav 再播放 ch16_discrete_low_bitrate_buzz.wav，跟踪整段 2.56 s 真实英文男声短语（en_male_clean.wav）。",
                f"  2. 12.5 Hz 帧保持与 4 质心粗 VQ 谱坍缩叠加幅值取整及 >4.2 kHz（4.65/5.45/6.35 kHz）高频金属蜂鸣，使真实男声出现明显发虚与金属刺耳感（实测 log-Mel RMSE = {f_buzz['log_mel_rmse_vs_ref']:.4f}）。",
                f"  3. 对照 quantization_controls() 或清单：同增益下两因素解耦结果为 coarse_only = {qctrl['coarse_only']:.4f}、buzz_only = {qctrl['buzz_only']:.4f}、coarse_plus_buzz = {qctrl['coarse_plus_buzz']:.4f}。",
                "",
                "[对比 B：连续自回归暴露偏差漂移（无 sigma-VAE）vs. sigma-VAE 稳定]",
                "  文件：ch16_cont_ar_drift_no_sigma.wav -> ch16_cont_ar_sigma_vae_stable.wav（参考：ch16_ref_clean_phrase.wav）",
                "  1. 播放 ch16_cont_ar_drift_no_sigma.wav，重点对比前半段 [0.00-1.28 s] 与后半段 [1.28-2.56 s] 的清晰度变化，随后立即播放 ch16_cont_ar_sigma_vae_stable.wav。",
                f"  2. 缺乏 sigma-VAE 噪声注入时（闭环特征值 lambda_cl = {diag['no_sigma_lambda_cl']:.4f} > 1），前半段尚可（log-Mel RMSE = {diag['drift_early_half_mel_rmse']:.4f}）而后半段滚雪球般出现严重音色畸变与离流形金属粗糙杂音（后半段 RMSE 升至 {diag['drift_late_half_mel_rmse']:.4f}）；加入 sigma = 0.40 噪声注入后（lambda_cl = {diag['sigma_vae_lambda_cl']:.4f} < 1），后半段 RMSE 压回 {diag['sigma_vae_late_half_mel_rmse']:.4f}（整段 {f_stab['log_mel_rmse_vs_ref']:.4f}），直至句尾仍紧贴原始真实男声。",
                "  3. 该仿真同时改变了闭环反馈增益与附加粗糙度，用于直观展示暴露偏差放大机理，并不直接测量真实训练模型的可生成时长。",
                "",
                "[对比 C：吸收掩码离散扩散 — 2 步粗解码 vs. 8 步迭代精化]",
                "  文件：ch16_discrete_diff_2step.wav -> ch16_discrete_diff_8step.wav（参考：ch16_ref_clean_phrase.wav）",
                "  1. 交替播放 ch16_discrete_diff_2step.wav 与 ch16_discrete_diff_8step.wav，重点辨听真实男声短语内部的频谱跳变与帧间连贯度。",
                f"  2. ch16_discrete_diff_2step.wav 一次同时解掩码过多耦合 token，实测 token 准确率仅 {100.0 * f_d2['token_accuracy']:.2f}%（转移准确率 {100.0 * f_d2['transition_accuracy']:.2f}%，log-Mel RMSE = {f_d2['log_mel_rmse_vs_ref']:.4f}），导致突兀的音色错配毛刺与相位断续；ch16_discrete_diff_8step.wav 将 token 准确率与转移准确率恢复至 {100.0 * f_d8['token_accuracy']:.1f}%（log-Mel RMSE = {f_d8['log_mel_rmse_vs_ref']:.4f}），流畅还原原始真实男声。",
                "  3. 置信度引导的迭代解掩码借助双向上下文先锁定锚点帧，从而仅用 8 步并行迭代替代 64 步串行 AR 解码。",
            ]
        )
    return "\n".join(
        [
            f"=== Chapter 17 Blind-Listening Guide (Single Shared Export Gain = {gain:.4f}, 16 kHz Mono, Real Male Speech en_male_clean.wav) ===",
            "",
            "[Pair A: Clean Continuous Reference vs. Low-Bitrate Discrete Single-VQ Buzz]",
            "  Files: ch16_ref_clean_phrase.wav -> ch16_discrete_low_bitrate_buzz.wav",
            "  1. Play ch16_ref_clean_phrase.wav first and then ch16_discrete_low_bitrate_buzz.wav at fixed volume across the 2.56 s real English male phrase (en_male_clean.wav).",
            f"  2. Coarse 12.5 Hz frame-hold with 4-centroid spectral VQ combined with waveform rounding and >4.2 kHz (4.65/5.45/6.35 kHz) metallic codec buzz yields hollow, buzzy speech (measured log-Mel RMSE = {f_buzz['log_mel_rmse_vs_ref']:.4f}).",
            f"  3. Compare quantization_controls() or the manifest: at the same export gain, the decoupled two-factor RMSEs are coarse_only = {qctrl['coarse_only']:.4f}, buzz_only = {qctrl['buzz_only']:.4f}, and coarse_plus_buzz = {qctrl['coarse_plus_buzz']:.4f}.",
            "",
            "[Pair B: Continuous AR Exposure-Bias Drift (No sigma-VAE) vs. sigma-VAE Stabilization]",
            "  Files: ch16_cont_ar_drift_no_sigma.wav -> ch16_cont_ar_sigma_vae_stable.wav (ref: ch16_ref_clean_phrase.wav)",
            "  1. Play ch16_cont_ar_drift_no_sigma.wav and compare the first half [0.00-1.28 s] against the second half [1.28-2.56 s], then immediately play ch16_cont_ar_sigma_vae_stable.wav.",
            f"  2. Without sigma-VAE noise injection (lambda_cl = {diag['no_sigma_lambda_cl']:.4f} > 1), the early half starts fairly clean (log-Mel RMSE = {diag['drift_early_half_mel_rmse']:.4f}) before compounding into severe spectral warp and metallic roughness in the late half (late RMSE = {diag['drift_late_half_mel_rmse']:.4f}); with sigma = 0.40 noise injection (lambda_cl = {diag['sigma_vae_lambda_cl']:.4f} < 1), late-half RMSE drops to {diag['sigma_vae_late_half_mel_rmse']:.4f} (full-clip RMSE = {f_stab['log_mel_rmse_vs_ref']:.4f}) and stays locked to the real male reference.",
            "  3. This simulation varies both feedback stability and added roughness to illustrate exposure-bias compounding; it does not directly measure the rollout duration of a trained model.",
            "",
            "[Pair C: Absorbing-Mask Discrete Diffusion — 2-Step Coarse vs. 8-Step Iterative Refinement]",
            "  Files: ch16_discrete_diff_2step.wav -> ch16_discrete_diff_8step.wav (ref: ch16_ref_clean_phrase.wav)",
            "  1. Alternate between ch16_discrete_diff_2step.wav and ch16_discrete_diff_8step.wav, paying close attention to abrupt spectral glitches and frame-to-frame continuity across the real male utterance.",
            f"  2. In ch16_discrete_diff_2step.wav, unmasking too many coupled tokens simultaneously drops token accuracy to {100.0 * f_d2['token_accuracy']:.2f}% (transition accuracy {100.0 * f_d2['transition_accuracy']:.2f}%, log-Mel RMSE = {f_d2['log_mel_rmse_vs_ref']:.4f}) with audible timbral stutters, while ch16_discrete_diff_8step.wav restores {100.0 * f_d8['token_accuracy']:.1f}% token and transition accuracy (log-Mel RMSE = {f_d8['log_mel_rmse_vs_ref']:.4f}).",
            "  3. Confidence-guided iterative unmasking lets bidirectional context lock in anchor frames first so neighboring tokens resolve coherently in 8 parallel steps instead of 64 sequential AR steps.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (zh or en)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(args.lang, output_dir=args.output_dir))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch16 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["diagnostics"]
    print(
        f"  AR Drift (no sigma-VAE): early={diag['drift_early_half_mel_rmse']:.4f} -> "
        f"late={diag['drift_late_half_mel_rmse']:.4f} | sigma-VAE late={diag['sigma_vae_late_half_mel_rmse']:.4f}"
    )
    print(
        f"  Discrete Diffusion: 2-step acc={diag['diff_2step_token_acc']:.4f} -> "
        f"8-step acc={diag['diff_8step_token_acc']:.4f}"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS "
            f"mel_rmse={item['log_mel_rmse_vs_ref']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
