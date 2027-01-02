"""Generate 8 deterministic Chapter 15 STEREO/BINAURAL audio demonstrations
+ MANIFEST.json (zero GPU) using shared per-group export gains.

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio
    .venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --check
    .venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --guide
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

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch15.core.spatial_foa_bridge import (
    ab_sdr_db,
    comb_filter_metrics,
    decode_foa_to_binaural,
    encode_foa_ambix,
    iwamoto_opd_decompose,
    observation_adding_mix,
)

SAMPLE_RATE = 16000
DURATION_S = 3.20
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 51200 samples per channel
SEED = 202614

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch15_01_noisy_reverb_input.wav",
    "ch15_02_aggressive_se_musical_noise.wav",
    "ch15_03_observation_adding_balanced.wav",
    "ch15_04_generative_clean_recon.wav",
    "ch15_05_binaural_left_45deg_foa.wav",
    "ch15_06_binaural_right_45deg_foa.wav",
    "ch15_07_mono_downmix_spatial_collapse.wav",
    "ch15_08_hearing_aid_comb_12ms_vs_2ms.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_wav(
    filename: str,
    n_samples: int,
    *,
    start_s: float = 0.0,
    peak_target: float | None = 0.82,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load a deterministic 16 kHz mono PCM16 slice from assets/audio/real_voice/downloaded/."""
    wav_path = REAL_AUDIO_DIR / filename
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != sample_rate or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16 real source: {wav_path}")
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    s0 = max(0, int(round(start_s * sample_rate)))
    seg = data[s0 : s0 + n_samples].copy()
    if seg.size < n_samples:
        seg = np.pad(seg, (0, n_samples - seg.size))
    seg -= float(np.mean(seg))
    if peak_target is not None:
        peak = float(np.max(np.abs(seg))) + 1e-12
        seg = peak_target * (seg / peak)
    return seg


def _apply_simple_room_reverb(sig: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Lightweight deterministic synthetic RIR (direct path + early reflections + RT60 ~0.35 s tail)."""
    ir_len = int(0.32 * sample_rate)
    rir = np.zeros(ir_len, dtype=np.float64)
    rir[0] = 1.0
    # Discrete early reflections
    for delay_ms, gain in ((11.0, 0.34), (19.5, -0.26), (31.0, 0.20), (47.0, -0.14)):
        idx = int(round(delay_ms * 1e-3 * sample_rate))
        if idx < ir_len:
            rir[idx] += gain
    # Exponentially decaying late diffuse tail
    t_ir = np.arange(ir_len, dtype=np.float64) / sample_rate
    tail = rng.standard_normal(ir_len) * np.exp(-6.9 * t_ir / 0.35) * 0.045
    tail[: int(0.025 * sample_rate)] = 0.0
    rir += tail
    rir /= math.sqrt(float(np.sum(rir ** 2)) + 1e-12)
    return np.convolve(sig, rir)[: sig.size]


def _aggressive_spectral_subtraction(
    noisy: np.ndarray,
    noise_est_sig: np.ndarray,
    n_fft: int = 512,
    hop: int = 256,
    over_sub: float = 2.8,
    floor: float = 0.015,
) -> np.ndarray:
    """Aggressive zero-smoothing STFT spectral subtraction that intentionally exposes
    classic nonlinear musical-noise artifacts and spectral holes (Ch 15 SE-ASR mismatch).
    """
    n = noisy.size
    win = np.sqrt(0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)))
    # Symmetric hop padding guarantees exact COLA (norm == 1.0) across the entire [hop : hop + n] slice
    x_pad = np.pad(noisy, (hop, n_fft))
    n_pad = np.pad(noise_est_sig, (hop, n_fft))
    n_frames = 1 + (x_pad.size - n_fft) // hop

    # Estimate average noise power spectrum
    noise_psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for l_idx in range(n_frames):
        s0 = l_idx * hop
        nf = np.fft.rfft(n_pad[s0 : s0 + n_fft] * win, n=n_fft)
        noise_psd += np.abs(nf) ** 2
    noise_psd /= max(n_frames, 1)

    out = np.zeros_like(x_pad)
    norm = np.zeros_like(x_pad)
    for l_idx in range(n_frames):
        s0 = l_idx * hop
        xf = np.fft.rfft(x_pad[s0 : s0 + n_fft] * win, n=n_fft)
        mag2 = np.abs(xf) ** 2
        # Aggressive hard half-wave rectification -> random isolated residual spectral peaks ("musical noise")!
        clean_mag2 = np.maximum(mag2 - over_sub * noise_psd, floor * mag2)
        gain = np.sqrt(clean_mag2 / (mag2 + 1e-18))
        # Extra sharp gate punching spectral holes in weaker bins
        gain = np.where(gain < 0.28, floor, gain)
        yf = gain * xf
        y_frame = np.fft.irfft(yf, n=n_fft) * win
        out[s0 : s0 + n_fft] += y_frame
        norm[s0 : s0 + n_fft] += win ** 2

    out = out / np.maximum(norm, 1e-12)
    return out[hop : hop + n]


def _decision_directed_wiener_se(
    noisy: np.ndarray,
    n_fft: int = 512,
    hop: int = 256,
    alpha_dd: float = 0.98,
    xi_min: float = 1e-3,
    gain_floor: float = 0.12,
    noise_alpha: float = 0.95,
    spp_prior_q: float = 0.5,
    xi_h1_db: float = 12.0,
) -> np.ndarray:
    """Deterministic pure-NumPy Decision-Directed (Ephraim-Malah 1984) STFT Wiener denoiser.

    Blindly estimates the noise PSD from the noisy observation alone (using neither clean
    speech nor an external noise track), recursively estimates the a priori SNR via the
    decision-directed rule, applies a Wiener spectral gain with a gentle floor to suppress
    musical noise, and reconstructs the waveform with exact-COLA sqrt-Hann overlap-add ISTFT.
    """
    n = noisy.size
    win = np.sqrt(0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)))
    # Symmetric hop padding guarantees exact COLA (norm == 1.0) across [hop : hop + n]
    x_pad = np.pad(noisy, (hop, n_fft))
    n_frames = 1 + (x_pad.size - n_fft) // hop
    n_bins = n_fft // 2 + 1

    spec = np.empty((n_frames, n_bins), dtype=np.complex128)
    for l_idx in range(n_frames):
        s0 = l_idx * hop
        spec[l_idx] = np.fft.rfft(x_pad[s0 : s0 + n_fft] * win, n=n_fft)
    mag2 = np.abs(spec) ** 2

    # Blind initial noise PSD from lowest-energy frames (lowest 15% frames median per bin)
    frame_energy = np.mean(mag2, axis=1)
    n_low = max(4, int(round(0.15 * n_frames)))
    low_idx = np.argsort(frame_energy)[:n_low]
    noise_psd = np.maximum(np.median(mag2[low_idx], axis=0), 1e-12)

    xi_h1 = 10.0 ** (xi_h1_db / 10.0)
    prior_ratio = spp_prior_q / max(1.0 - spp_prior_q, 1e-6)
    prev_clean_mag2 = np.zeros(n_bins, dtype=np.float64)

    out = np.zeros_like(x_pad)
    norm = np.zeros_like(x_pad)
    for l_idx in range(n_frames):
        y2 = mag2[l_idx]
        gamma = y2 / np.maximum(noise_psd, 1e-12)

        # Ephraim-Malah (1984) decision-directed a priori SNR estimate
        xi_ml = np.maximum(gamma - 1.0, 0.0)
        if l_idx == 0:
            xi = np.maximum(xi_ml, xi_min)
        else:
            xi = np.maximum(
                alpha_dd * (prev_clean_mag2 / np.maximum(noise_psd, 1e-12))
                + (1.0 - alpha_dd) * xi_ml,
                xi_min,
            )

        # Classical Wiener spectral amplitude gain with gentle floor
        gain = np.clip(xi / (1.0 + xi), gain_floor, 1.0)
        yf = gain * spec[l_idx]
        prev_clean_mag2 = np.abs(yf) ** 2

        # Soft speech-presence probability (SPP) for slow blind noise PSD tracking
        log_lr = np.clip(-math.log(1.0 + xi_h1) + gamma * (xi_h1 / (1.0 + xi_h1)), -30.0, 30.0)
        spp = 1.0 / (1.0 + prior_ratio * np.exp(-log_lr))
        eff_alpha = noise_alpha + (1.0 - noise_alpha) * spp
        noise_psd = np.maximum(eff_alpha * noise_psd + (1.0 - eff_alpha) * y2, 1e-12)

        s0 = l_idx * hop
        out[s0 : s0 + n_fft] += np.fft.irfft(yf, n=n_fft) * win
        norm[s0 : s0 + n_fft] += win ** 2

    out = out / np.maximum(norm, 1e-12)
    return out[hop : hop + n]


def _encode_stereo_pcm16_wav_bytes(
    ch0_left: np.ndarray,
    ch1_right: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Interleave stereo/binaural [Ch0=Left, Ch1=Right] as 16-bit PCM WAV bytes."""
    left = np.clip(ch0_left, -1.0, 1.0)
    right = np.clip(ch1_right, -1.0, 1.0)
    stereo = np.stack([left, right], axis=1)
    pcm = np.round(stereo * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _channel_stats(sig: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    peak = float(np.max(np.abs(sig))) + 1e-12
    return round(20.0 * math.log10(rms), 3), round(20.0 * math.log10(peak), 3)


def _ild_db(left: np.ndarray, right: np.ndarray) -> float:
    return round(
        10.0 * math.log10((float(np.mean(left ** 2)) + 1e-18) / (float(np.mean(right ** 2)) + 1e-18)),
        3,
    )


def synthesize_all_ch15_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 8 deterministic stereo/binaural Chapter 15 WAVs + MANIFEST from real recordings."""
    rng = np.random.default_rng(SEED)

    # --- Group A: SE-ASR OPD Mismatch, Observation Adding & Classical DD-Wiener Baseline (4 files) ---
    # Real Mandarin speech + real café babble ambient noise + synthetic stereo room reverb
    clean_speech = fade_edges(
        _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.10, peak_target=0.82),
        SAMPLE_RATE,
    )
    reverb_l = _apply_simple_room_reverb(clean_speech, SAMPLE_RATE, rng)
    reverb_r = _apply_simple_room_reverb(clean_speech, SAMPLE_RATE, rng)

    # Decorrelated stereo café babble from real recording (~+2 dB SNR)
    sig_rms = float(np.sqrt(np.mean(clean_speech ** 2))) + 1e-12
    n_l = _load_real_wav("env_cafe_babble_real.wav", N_SAMPLES, start_s=0.0, peak_target=None)
    n_r = _load_real_wav("env_cafe_babble_real.wav", N_SAMPLES, start_s=0.45, peak_target=None)
    noise_scale_l = (sig_rms * (10.0 ** (-2.0 / 20.0))) / (float(np.sqrt(np.mean(n_l ** 2))) + 1e-12)
    noise_scale_r = (sig_rms * (10.0 ** (-2.0 / 20.0))) / (float(np.sqrt(np.mean(n_r ** 2))) + 1e-12)
    n_l = n_l * noise_scale_l
    n_r = n_r * noise_scale_r

    y01_l, y01_r = reverb_l + n_l, reverb_r + n_r
    # Aggressive nonlinear spectral subtraction -> strong musical-noise artifact
    y02_l = _aggressive_spectral_subtraction(y01_l, n_l)
    y02_r = _aggressive_spectral_subtraction(y01_r, n_r)
    # Deterministic pure-NumPy STFT Decision-Directed Wiener baseline reconstructed from noisy input
    y04_l = _decision_directed_wiener_se(y01_l)
    y04_r = _decision_directed_wiener_se(y01_r)
    # Apply identical tapers before mixing and measuring both channels.
    y01_l, y01_r = fade_edges(y01_l, SAMPLE_RATE), fade_edges(y01_r, SAMPLE_RATE)
    y02_l, y02_r = fade_edges(y02_l, SAMPLE_RATE), fade_edges(y02_r, SAMPLE_RATE)
    y04_l, y04_r = fade_edges(y04_l, SAMPLE_RATE), fade_edges(y04_r, SAMPLE_RATE)
    # Observation Adding balanced mix (alpha = 0.60 enhanced + 0.40 noisy observation)
    oa_alpha = 0.60
    y03_l = observation_adding_mix(y02_l, y01_l, alpha=oa_alpha)
    y03_r = observation_adding_mix(y02_r, y01_r, alpha=oa_alpha)

    # Compute exact Iwamoto OPD diagnostics on Left channel relative to dry clean speech & total degradation
    total_deg_l = y01_l - clean_speech
    opd_02 = iwamoto_opd_decompose(y02_l, clean_speech, total_deg_l)
    opd_03 = iwamoto_opd_decompose(y03_l, clean_speech, total_deg_l)
    opd_04 = iwamoto_opd_decompose(y04_l, clean_speech, total_deg_l)
    dd_ab_sdr = ab_sdr_db(opd_04, lambda_art=8.0)
    se_diag = {
        "oa_alpha": oa_alpha,
        "aggressive_se_sar_target_db": opd_02["sar_target_db"],
        "aggressive_se_ab_sdr_db": ab_sdr_db(opd_02, lambda_art=8.0),
        "oa_balanced_sar_target_db": opd_03["sar_target_db"],
        "oa_balanced_ab_sdr_db": ab_sdr_db(opd_03, lambda_art=8.0),
        "oa_sar_gain_db": round(opd_03["sar_target_db"] - opd_02["sar_target_db"], 3),
        "dd_wiener_sar_target_db": opd_04["sar_target_db"],
        "dd_wiener_ab_sdr_db": dd_ab_sdr,
    }

    group_a_raw = {
        "ch15_01_noisy_reverb_input.wav": (y01_l, y01_r),
        "ch15_02_aggressive_se_musical_noise.wav": (y02_l, y02_r),
        "ch15_03_observation_adding_balanced.wav": (y03_l, y03_r),
        "ch15_04_generative_clean_recon.wav": (y04_l, y04_r),
    }
    peak_a = max(
        max(float(np.max(np.abs(l_ch))), float(np.max(np.abs(r_ch))))
        for l_ch, r_ch in group_a_raw.values()
    )
    gain_a = round(0.86 / max(peak_a, 1e-12), 6)
    group_a = {k: (l_ch * gain_a, r_ch * gain_a) for k, (l_ch, r_ch) in group_a_raw.items()}

    # --- Group B: Binaural FOA AmbiX Spatial Localization vs. Mono-Downmix Collapse (3 files) ---
    spatial_base = fade_edges(
        _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.10, peak_target=0.85),
        SAMPLE_RATE,
    )
    # Gentle pre-emphasis so upper speech formants (1.5-4.0 kHz) clearly exhibit spherical-head ILD on headphones
    spatial_speech = np.diff(spatial_base, prepend=0.0) * 0.65 + 0.55 * spatial_base
    spatial_speech = fade_edges(spatial_speech, SAMPLE_RATE)
    spatial_speech /= float(np.max(np.abs(spatial_speech))) + 1e-12
    foa_left45 = encode_foa_ambix(spatial_speech, azimuth_deg=45.0, elevation_deg=0.0)
    foa_right45 = encode_foa_ambix(spatial_speech, azimuth_deg=-45.0, elevation_deg=0.0)
    # Mono downmix collapse: zero out Y, Z, X dipole channels, retaining only omnidirectional W_FOA!
    foa_mono_collapsed = np.vstack([foa_left45[0:1], np.zeros((3, N_SAMPLES), dtype=np.float64)])

    y05_l, y05_r = decode_foa_to_binaural(foa_left45, sample_rate=SAMPLE_RATE)
    y06_l, y06_r = decode_foa_to_binaural(foa_right45, sample_rate=SAMPLE_RATE)
    y07_l, y07_r = decode_foa_to_binaural(foa_mono_collapsed, sample_rate=SAMPLE_RATE)
    y05_l, y05_r = fade_edges(y05_l, SAMPLE_RATE), fade_edges(y05_r, SAMPLE_RATE)
    y06_l, y06_r = fade_edges(y06_l, SAMPLE_RATE), fade_edges(y06_r, SAMPLE_RATE)
    y07_l, y07_r = fade_edges(y07_l, SAMPLE_RATE), fade_edges(y07_r, SAMPLE_RATE)

    group_b_raw = {
        "ch15_05_binaural_left_45deg_foa.wav": (y05_l, y05_r),
        "ch15_06_binaural_right_45deg_foa.wav": (y06_l, y06_r),
        "ch15_07_mono_downmix_spatial_collapse.wav": (y07_l, y07_r),
    }
    peak_b = max(
        max(float(np.max(np.abs(l_ch))), float(np.max(np.abs(r_ch))))
        for l_ch, r_ch in group_b_raw.values()
    )
    gain_b = round(0.86 / max(peak_b, 1e-12), 6)
    group_b = {k: (l_ch * gain_b, r_ch * gain_b) for k, (l_ch, r_ch) in group_b_raw.items()}

    # --- Group C: Open-Fit Hearing-Aid Comb-Filtering A/B (12 ms vs. 2 ms inside one clip) ---
    # Exact 1320 ms dry real-speech phrase placed at [100..1420 ms] and [1780..3100 ms];
    # [1432..1780 ms] remains strictly silent zero to satisfy exact comb inversion audit.
    dry_len = 1320 * 16  # 21120 samples (1.320 s)
    dry_phrase = _load_real_wav("zh_female_clean.wav", dry_len, start_s=0.40, peak_target=0.84)
    # Short 3 ms onset & 2 ms offset ramps keep [1420..1432 ms] delayed tail strongly active
    ramp_in = np.sin(np.linspace(0.0, np.pi / 2.0, 48)) ** 2
    ramp_out = np.sin(np.linspace(np.pi / 2.0, 0.0, 32)) ** 2
    dry_phrase[:48] *= ramp_in
    dry_phrase[-32:] *= ramp_out

    start_a = 100 * 16   # 1600
    start_b = 1780 * 16  # 28480
    seg_a = np.zeros(N_SAMPLES, dtype=np.float64)
    seg_b = np.zeros(N_SAMPLES, dtype=np.float64)
    seg_a[start_a : start_a + dry_len] = dry_phrase
    seg_b[start_b : start_b + dry_len] = dry_phrase

    d12_samp = int(round(0.012 * SAMPLE_RATE))  # 12 ms -> 192 samples (44 speech-band comb notches!)
    d02_samp = int(round(0.002 * SAMPLE_RATE))  # 2 ms  -> 32 samples  (7 broad ripples, <5 ms wall!)
    g_proc = 0.85

    comb_12 = seg_a.copy()
    comb_12[d12_samp:] += g_proc * seg_a[:-d12_samp]
    comb_02 = seg_b.copy()
    comb_02[d02_samp:] += g_proc * seg_b[:-d02_samp]
    y08_mono = comb_12 + comb_02
    peak_c = float(np.max(np.abs(y08_mono))) + 1e-12
    gain_c = round(0.86 / peak_c, 6)
    group_c = {
        "ch15_08_hearing_aid_comb_12ms_vs_2ms.wav": (y08_mono * gain_c, y08_mono * gain_c),
    }

    comb_12_m = comb_filter_metrics(12.0, direct_gain=1.0, processed_gain=g_proc)
    comb_02_m = comb_filter_metrics(2.0, direct_gain=1.0, processed_gain=g_proc)

    all_stereo = {**group_a, **group_b, **group_c}
    meta_desc = {
        "ch15_01_noisy_reverb_input.wav": (
            "se_opd_oa_gen",
            gain_a,
            "Binaural noisy reverberant real speech input (zh_female_clean.wav + env_cafe_babble_real.wav, +2 dB SNR, RT60 ~0.35 s)",
        ),
        "ch15_02_aggressive_se_musical_noise.wav": (
            "se_opd_oa_gen",
            gain_a,
            f"Aggressive nonlinear spectral subtraction on real speech: suppresses noise but injects musical-noise artifacts (SAR={opd_02['sar_target_db']} dB)",
        ),
        "ch15_03_observation_adding_balanced.wav": (
            "se_opd_oa_gen",
            gain_a,
            f"Observation Adding mix (alpha={oa_alpha}): masks harsh spectral holes and lifts SAR by +{se_diag['oa_sar_gain_db']} dB",
        ),
        "ch15_04_generative_clean_recon.wav": (
            "se_opd_oa_gen",
            gain_a,
            f"Classical pure-NumPy STFT Decision-Directed Wiener baseline reconstructed from noisy input (SAR={opd_04['sar_target_db']} dB, AB-SDR={dd_ab_sdr} dB; for real diffusion/flow-matching SE models see assets/audio/v4_real/02_frontend_se_aec_eou/)",
        ),
        "ch15_05_binaural_left_45deg_foa.wav": (
            "foa_binaural_spatial",
            gain_b,
            f"AmbiX FOA (+45 deg Left) on real speech decoded to binaural ears: Left ear louder (ILD={_ild_db(y05_l, y05_r):+.2f} dB) & earlier (+0.38 ms ITD)",
        ),
        "ch15_06_binaural_right_45deg_foa.wav": (
            "foa_binaural_spatial",
            gain_b,
            f"AmbiX FOA (-45 deg Right) on real speech decoded to binaural ears: Right ear louder (ILD={_ild_db(y06_l, y06_r):+.2f} dB) & earlier (-0.38 ms ITD)",
        ),
        "ch15_07_mono_downmix_spatial_collapse.wav": (
            "foa_binaural_spatial",
            gain_b,
            "Mono-downmix collapse (W_FOA only, Y=Z=X=0) on real speech: ILD=0.00 dB, ITD=0.00 ms, entire 3D soundstage collapses dead-center",
        ),
        "ch15_08_hearing_aid_comb_12ms_vs_2ms.wav": (
            "hearing_aid_comb",
            gain_c,
            f"Open-fit hearing-aid comb A/B on real speech (zh_female_clean.wav): [0.10-1.432s] 12 ms delay ({comb_12_m['speech_band_notches']} notches) vs [1.78-3.102s] 2 ms delay ({comb_02_m['speech_band_notches']} notches)",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        l_ch, r_ch = all_stereo[fname]
        raw_bytes = _encode_stereo_pcm16_wav_bytes(l_ch, r_ch, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        l_rms, l_peak = _channel_stats(l_ch)
        r_rms, r_peak = _channel_stats(r_ch)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 2,
            "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
            "sample_width_bytes": 2,
            "n_frames": int(l_ch.size),
            "duration_s": round(l_ch.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "ch0_left_rms_dbfs": l_rms,
            "ch0_left_peak_dbfs": l_peak,
            "ch1_right_rms_dbfs": r_rms,
            "ch1_right_peak_dbfs": r_peak,
            "ild_left_minus_right_db": _ild_db(l_ch, r_ch),
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch15",
        "generator": "codes/chapters/ch15/examples/generate_ch15_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
        "shared_group_gains": {
            "se_opd_oa_gen": gain_a,
            "foa_binaural_spatial": gain_b,
            "hearing_aid_comb": gain_c,
        },
        "diagnostics": {
            "se_opd_oa": se_diag,
            "comb_12ms_speech_notches": comb_12_m["speech_band_notches"],
            "comb_2ms_speech_notches": comb_02_m["speech_band_notches"],
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch14_assets = synthesize_all_ch15_assets

DEFAULT_CUSTOM_OUT = Path(tempfile.gettempdir()) / "omni_custom_audio" / "ch15"
REPO_ROOT = Path(__file__).resolve().parents[4]


def _is_canonical_audio_dir(target: Path) -> bool:
    """Return True if target points inside any canonical codes/chapters/*/audio or assets/audio directory."""
    resolved = target.expanduser().resolve()
    candidates: list[Path] = []
    if (REPO_ROOT / "assets" / "audio").exists():
        candidates.append((REPO_ROOT / "assets" / "audio").resolve())
    for ch_audio in (REPO_ROOT / "codes" / "chapters").glob("ch*/audio"):
        candidates.append(ch_audio.resolve())
    for canon in candidates:
        if resolved == canon or canon in resolved.parents:
            return True
    parts = resolved.parts
    for idx in range(len(parts) - 1):
        if parts[idx] == "assets" and parts[idx + 1] == "audio":
            return True
        if idx + 3 < len(parts) and parts[idx] == "codes" and parts[idx + 1] == "chapters" and parts[idx + 3] == "audio":
            return True
    return False


def _shared_stereo_gain(pairs: dict[str, tuple[np.ndarray, np.ndarray]], target_peak: float = 0.86) -> float:
    peak = max(
        max(float(np.max(np.abs(l_ch))), float(np.max(np.abs(r_ch))))
        for l_ch, r_ch in pairs.values()
    )
    if not math.isfinite(peak) or peak <= 0.0:
        return 1.0
    gain = min(target_peak / peak, 0.999 / peak)
    return round(gain, 6)


def _apply_custom_room_reverb(
    sig: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
    rt60_s: float,
) -> np.ndarray:
    """Deterministic synthetic RIR parameterized by RT60 decay time in seconds."""
    ir_len = max(int(0.32 * sample_rate), int(round(min(rt60_s, 1.5) * sample_rate)))
    rir = np.zeros(ir_len, dtype=np.float64)
    rir[0] = 1.0
    for delay_ms, gain in ((11.0, 0.34), (19.5, -0.26), (31.0, 0.20), (47.0, -0.14)):
        idx = int(round(delay_ms * 1e-3 * sample_rate))
        if idx < ir_len:
            rir[idx] += gain
    t_ir = np.arange(ir_len, dtype=np.float64) / sample_rate
    tail = rng.standard_normal(ir_len) * np.exp(-6.9 * t_ir / max(rt60_s, 1e-3)) * 0.045
    tail[: int(0.025 * sample_rate)] = 0.0
    rir += tail
    rir /= math.sqrt(float(np.sum(rir ** 2)) + 1e-12)
    return np.convolve(sig, rir)[: sig.size]


def _render_custom_html_player(manifest: dict, lang: str = "zh") -> str:
    """Render a zero-CDN, zero-auto-start, offline bilingual HTML comparison player."""
    from html import escape

    cards: list[str] = []
    for item in manifest["files"]:
        fname = escape(item["filename"])
        grp = escape(item["group"])
        gain = item["export_gain"]
        ild = item["ild_left_minus_right_db"]
        l_rms = item["ch0_left_rms_dbfs"]
        r_rms = item["ch1_right_rms_dbfs"]
        desc_zh = escape(item.get("description_zh", item["description"]))
        desc_en = escape(item.get("description", ""))
        metrics_parts = [f"gain={gain:.4f}", f"L={l_rms:.2f} dBFS", f"R={r_rms:.2f} dBFS", f"ILD={ild:+.2f} dB"]
        for key in ("sar_target_db", "ab_sdr_db", "oa_sar_gain_db", "azimuth_deg", "comb_delay_ms", "speech_band_notches"):
            if key in item:
                metrics_parts.append(f"{key}={item[key]}")
        metrics_str = escape(" | ".join(metrics_parts))
        cards.append(
            f'<div class="card" data-group="{grp}">'
            f'<div class="meta"><span class="badge">{grp}</span> <code>{fname}</code></div>'
            f'<p class="desc-zh">{desc_zh}</p>'
            f'<p class="desc-en">{desc_en}</p>'
            f'<p class="metrics">{metrics_str}</p>'
            f'<audio controls preload="none" src="{fname}"></audio>'
            f'</div>'
        )
    cards_html = "\n".join(cards)
    init_lang = "zh" if lang == "zh" else "en"
    return (
        "<!doctype html>\n"
        f'<html lang="{init_lang}">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>Chapter 15 Custom Stereo/Binaural Comparison (Offline)</title>\n"
        "<style>\n"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;background:#f7f8fa;color:#1b2430;}\n"
        ".hdr{display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;}\n"
        ".vol-warn{background:#fff4d6;border:1px solid #d4a72c;border-radius:8px;padding:0.75rem 1rem;margin:1rem 0;font-size:0.95rem;}\n"
        ".card{background:#fff;border:1px solid #d8dee6;border-radius:8px;padding:1rem;margin:0.85rem 0;}\n"
        ".badge{display:inline-block;background:#e8eef6;color:#244875;border-radius:4px;padding:0.1rem 0.45rem;font-size:0.8rem;margin-right:0.4rem;}\n"
        ".metrics{font-family:ui-monospace,SFMono-Regular,monospace;font-size:0.85rem;color:#3d4d61;}\n"
        "audio{width:100%;margin-top:0.35rem;}\n"
        "button{padding:0.35rem 0.8rem;border:1px solid #8fa3b8;border-radius:6px;background:#fff;cursor:pointer;}\n"
        "html[lang='en'] .desc-zh, html[lang='en'] .zh{display:none;}\n"
        "html[lang='zh'] .desc-en, html[lang='zh'] .en{display:none;}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="hdr">\n'
        '<h1><span class="zh">第 15 章自定义双耳/空间声学对比播放器</span><span class="en">Chapter 15 Custom Stereo/Binaural Comparison</span></h1>\n'
        '<button type="button" onclick="var h=document.documentElement;h.lang=(h.lang===\'zh\'?\'en\':\'zh\');">中文 / EN</button>\n'
        "</div>\n"
        '<div class="vol-warn">'
        '<span class="zh">音量与耳机提示：双耳空间对比需佩戴立体声耳机。每组使用单一共享导出增益（无逐文件归一化），请先调低音量再手动播放。零外部 CDN，零自动播放。</span>'
        '<span class="en">Volume Warning: Stereo headphones required for FOA binaural cues. Each comparison group uses one shared export gain (no per-file peak normalization). Lower volume before pressing play. Offline, zero-CDN, zero-auto-start.</span>'
        "</div>\n"
        f"{cards_html}\n"
        "</body>\n"
        "</html>\n"
    )


def generate_custom_audio(
    out_dir: Path,
    *,
    rt60_s: float | None = None,
    oa_alpha: float | None = None,
    azimuth_deg: float | None = None,
    comb_ms: float | None = None,
    lang: str = "zh",
) -> dict:
    """Synthesize parameterized Chapter 15 stereo/binaural tweak-and-listen WAVs, MANIFEST.json, and offline index.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    group_gains: dict[str, float] = {}
    diagnostics: dict[str, object] = {}

    v_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    v_i = [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)]
    v_u = [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)]
    v_e = [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)]
    v_o = [(570.0, 85.0), (840.0, 105.0), (2410.0, 175.0)]

    if rt60_s is not None or oa_alpha is not None:
        eff_rt60 = 0.35 if rt60_s is None else rt60_s
        eff_alpha = 0.60 if oa_alpha is None else oa_alpha
        clean_speech = fade_edges(
            _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.10, peak_target=0.82),
            SAMPLE_RATE,
        )
        reverb_l = _apply_custom_room_reverb(clean_speech, SAMPLE_RATE, rng, eff_rt60)
        reverb_r = _apply_custom_room_reverb(clean_speech, SAMPLE_RATE, rng, eff_rt60)

        sig_rms = float(np.sqrt(np.mean(clean_speech ** 2))) + 1e-12
        n_l = _load_real_wav("env_cafe_babble_real.wav", N_SAMPLES, start_s=0.0, peak_target=None)
        n_r = _load_real_wav("env_cafe_babble_real.wav", N_SAMPLES, start_s=0.45, peak_target=None)
        n_l *= (sig_rms * (10.0 ** (-2.0 / 20.0))) / (float(np.sqrt(np.mean(n_l ** 2))) + 1e-12)
        n_r *= (sig_rms * (10.0 ** (-2.0 / 20.0))) / (float(np.sqrt(np.mean(n_r ** 2))) + 1e-12)

        y01_l = fade_edges(reverb_l + n_l, SAMPLE_RATE)
        y01_r = fade_edges(reverb_r + n_r, SAMPLE_RATE)
        y02_l = fade_edges(_aggressive_spectral_subtraction(y01_l, n_l), SAMPLE_RATE)
        y02_r = fade_edges(_aggressive_spectral_subtraction(y01_r, n_r), SAMPLE_RATE)
        y03_l = fade_edges(observation_adding_mix(y02_l, y01_l, alpha=eff_alpha), SAMPLE_RATE)
        y03_r = fade_edges(observation_adding_mix(y02_r, y01_r, alpha=eff_alpha), SAMPLE_RATE)

        total_deg_l = y01_l - clean_speech
        opd_02 = iwamoto_opd_decompose(y02_l, clean_speech, total_deg_l)
        opd_03 = iwamoto_opd_decompose(y03_l, clean_speech, total_deg_l)
        ab_02 = ab_sdr_db(opd_02, lambda_art=8.0)
        ab_03 = ab_sdr_db(opd_03, lambda_art=8.0)
        sar_gain = round(float(opd_03["sar_target_db"]) - float(opd_02["sar_target_db"]), 3)
        diagnostics["custom_se_opd_oa"] = {
            "rt60_s": eff_rt60,
            "oa_alpha": eff_alpha,
            "aggressive_se_sar_target_db": round(float(opd_02["sar_target_db"]), 3),
            "aggressive_se_ab_sdr_db": round(float(ab_02), 3),
            "oa_custom_sar_target_db": round(float(opd_03["sar_target_db"]), 3),
            "oa_custom_ab_sdr_db": round(float(ab_03), 3),
            "oa_sar_gain_db": sar_gain,
        }
        raw_grp_a = {
            "custom_01_noisy_reverb_input.wav": (y01_l, y01_r),
            "custom_02_aggressive_se.wav": (y02_l, y02_r),
            "custom_03_oa_custom.wav": (y03_l, y03_r),
            "custom_04_dry_ref.wav": (clean_speech, clean_speech),
        }
        gain_a = _shared_stereo_gain(raw_grp_a)
        group_gains["custom_se_opd_oa"] = gain_a
        specs_a = [
            (
                "custom_01_noisy_reverb_input.wav",
                f"Noisy reverberant stereo input (RT60={eff_rt60:.2f} s, +2 dB SNR)",
                f"带噪混响双声道输入（RT60={eff_rt60:.2f} s，+2 dB SNR）",
                {},
            ),
            (
                "custom_02_aggressive_se.wav",
                f"Aggressive spectral subtraction (SAR={opd_02['sar_target_db']:.2f} dB)",
                f"激进谱减法输出（SAR={opd_02['sar_target_db']:.2f} dB）",
                {
                    "sar_target_db": round(float(opd_02["sar_target_db"]), 3),
                    "ab_sdr_db": round(float(ab_02), 3),
                },
            ),
            (
                "custom_03_oa_custom.wav",
                f"Observation Adding custom mix (alpha={eff_alpha:.2f}, SAR={opd_03['sar_target_db']:.2f} dB)",
                f"自定义观测回混输出（alpha={eff_alpha:.2f}，SAR={opd_03['sar_target_db']:.2f} dB）",
                {
                    "oa_alpha": eff_alpha,
                    "sar_target_db": round(float(opd_03["sar_target_db"]), 3),
                    "ab_sdr_db": round(float(ab_03), 3),
                    "oa_sar_gain_db": sar_gain,
                },
            ),
            (
                "custom_04_dry_ref.wav",
                "Dry clean speech reference before reverb and noise",
                "未加混响与噪声的纯净干声参考",
                {},
            ),
        ]
        for fname, desc_en, desc_zh, extra in specs_a:
            l_ch = raw_grp_a[fname][0] * gain_a
            r_ch = raw_grp_a[fname][1] * gain_a
            raw_bytes = _encode_stereo_pcm16_wav_bytes(l_ch, r_ch, SAMPLE_RATE)
            wav_bytes_map[fname] = raw_bytes
            l_rms, l_peak = _channel_stats(l_ch)
            r_rms, r_peak = _channel_stats(r_ch)
            files_meta.append(
                {
                    "filename": fname,
                    "group": "custom_se_opd_oa",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 2,
                    "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
                    "sample_width_bytes": 2,
                    "n_frames": int(l_ch.size),
                    "duration_s": round(l_ch.size / SAMPLE_RATE, 4),
                    "export_gain": gain_a,
                    "ch0_left_rms_dbfs": l_rms,
                    "ch0_left_peak_dbfs": l_peak,
                    "ch1_right_rms_dbfs": r_rms,
                    "ch1_right_peak_dbfs": r_peak,
                    "ild_left_minus_right_db": _ild_db(l_ch, r_ch),
                    "bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "description": desc_en,
                    "description_zh": desc_zh,
                    **extra,
                }
            )

    if azimuth_deg is not None:
        spatial_base = fade_edges(
            _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.10, peak_target=0.85),
            SAMPLE_RATE,
        )
        spatial_speech = np.diff(spatial_base, prepend=0.0) * 0.65 + 0.55 * spatial_base
        spatial_speech /= float(np.max(np.abs(spatial_speech))) + 1e-12
        foa_custom = encode_foa_ambix(spatial_speech, azimuth_deg=azimuth_deg, elevation_deg=0.0)
        foa_mono = np.vstack([foa_custom[0:1], np.zeros((3, N_SAMPLES), dtype=np.float64)])
        yc_l, yc_r = decode_foa_to_binaural(foa_custom, sample_rate=SAMPLE_RATE)
        ym_l, ym_r = decode_foa_to_binaural(foa_mono, sample_rate=SAMPLE_RATE)
        yc_l, yc_r = fade_edges(yc_l, SAMPLE_RATE), fade_edges(yc_r, SAMPLE_RATE)
        ym_l, ym_r = fade_edges(ym_l, SAMPLE_RATE), fade_edges(ym_r, SAMPLE_RATE)
        raw_grp_b = {
            "custom_05_foa_custom_az.wav": (yc_l, yc_r),
            "custom_06_foa_mono_collapse.wav": (ym_l, ym_r),
        }
        gain_b = _shared_stereo_gain(raw_grp_b)
        group_gains["custom_foa_binaural"] = gain_b
        ild_custom = _ild_db(yc_l, yc_r)
        diagnostics["custom_foa_azimuth"] = {
            "azimuth_deg": azimuth_deg,
            "ild_left_minus_right_db": ild_custom,
            "mono_collapse_ild_db": _ild_db(ym_l, ym_r),
        }
        specs_b = [
            (
                "custom_05_foa_custom_az.wav",
                f"AmbiX FOA decoded to binaural headphones at azimuth={azimuth_deg:+.1f} deg (ILD={ild_custom:+.2f} dB)",
                f"AmbiX FOA 双耳解码（方位角={azimuth_deg:+.1f}°，ILD={ild_custom:+.2f} dB）",
                {"azimuth_deg": azimuth_deg},
            ),
            (
                "custom_06_foa_mono_collapse.wav",
                "Mono W_FOA collapse (Y=Z=X=0, spatial cues destroyed)",
                "单声道 W_FOA 坍缩对照（Y=Z=X=0，空间定位线索丢失）",
                {"azimuth_deg": 0.0},
            ),
        ]
        for fname, desc_en, desc_zh, extra in specs_b:
            l_ch = raw_grp_b[fname][0] * gain_b
            r_ch = raw_grp_b[fname][1] * gain_b
            raw_bytes = _encode_stereo_pcm16_wav_bytes(l_ch, r_ch, SAMPLE_RATE)
            wav_bytes_map[fname] = raw_bytes
            l_rms, l_peak = _channel_stats(l_ch)
            r_rms, r_peak = _channel_stats(r_ch)
            files_meta.append(
                {
                    "filename": fname,
                    "group": "custom_foa_binaural",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 2,
                    "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
                    "sample_width_bytes": 2,
                    "n_frames": int(l_ch.size),
                    "duration_s": round(l_ch.size / SAMPLE_RATE, 4),
                    "export_gain": gain_b,
                    "ch0_left_rms_dbfs": l_rms,
                    "ch0_left_peak_dbfs": l_peak,
                    "ch1_right_rms_dbfs": r_rms,
                    "ch1_right_peak_dbfs": r_peak,
                    "ild_left_minus_right_db": _ild_db(l_ch, r_ch),
                    "bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "description": desc_en,
                    "description_zh": desc_zh,
                    **extra,
                }
            )

    if comb_ms is not None:
        dry_seg = fade_edges(
            _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.40, peak_target=0.84),
            SAMPLE_RATE,
        )
        g_proc = 0.85
        d_ref_samp = max(1, int(round(0.002 * SAMPLE_RATE)))
        d_custom_samp = max(1, int(round(comb_ms * 1e-3 * SAMPLE_RATE)))
        ref_comb = dry_seg.copy()
        if d_ref_samp < N_SAMPLES:
            ref_comb[d_ref_samp:] += g_proc * dry_seg[:-d_ref_samp]
        custom_comb = dry_seg.copy()
        if d_custom_samp < N_SAMPLES:
            custom_comb[d_custom_samp:] += g_proc * dry_seg[:-d_custom_samp]
        ref_comb = fade_edges(ref_comb, SAMPLE_RATE)
        custom_comb = fade_edges(custom_comb, SAMPLE_RATE)
        raw_grp_c = {
            "custom_07_comb_ref_2ms.wav": (ref_comb, ref_comb),
            "custom_08_comb_custom.wav": (custom_comb, custom_comb),
        }
        gain_c = _shared_stereo_gain(raw_grp_c)
        group_gains["custom_hearing_aid_comb"] = gain_c
        m_ref = comb_filter_metrics(2.0, direct_gain=1.0, processed_gain=g_proc)
        m_cust = comb_filter_metrics(comb_ms, direct_gain=1.0, processed_gain=g_proc)
        diagnostics["custom_comb"] = {
            "comb_delay_ms": comb_ms,
            "ref_2ms_speech_band_notches": m_ref["speech_band_notches"],
            "custom_speech_band_notches": m_cust["speech_band_notches"],
        }
        specs_c = [
            (
                "custom_07_comb_ref_2ms.wav",
                f"Reference 2.0 ms open-fit delay ({m_ref['speech_band_notches']} speech-band notches)",
                f"参考 2.0 ms 开放式助听器延迟（{m_ref['speech_band_notches']} 个语音频带陷波）",
                {"comb_delay_ms": 2.0, "speech_band_notches": m_ref["speech_band_notches"]},
            ),
            (
                "custom_08_comb_custom.wav",
                f"Custom {comb_ms:.2f} ms open-fit delay ({m_cust['speech_band_notches']} speech-band notches)",
                f"自定义 {comb_ms:.2f} ms 开放式助听器延迟（{m_cust['speech_band_notches']} 个语音频带陷波）",
                {"comb_delay_ms": comb_ms, "speech_band_notches": m_cust["speech_band_notches"]},
            ),
        ]
        for fname, desc_en, desc_zh, extra in specs_c:
            l_ch = raw_grp_c[fname][0] * gain_c
            r_ch = raw_grp_c[fname][1] * gain_c
            raw_bytes = _encode_stereo_pcm16_wav_bytes(l_ch, r_ch, SAMPLE_RATE)
            wav_bytes_map[fname] = raw_bytes
            l_rms, l_peak = _channel_stats(l_ch)
            r_rms, r_peak = _channel_stats(r_ch)
            files_meta.append(
                {
                    "filename": fname,
                    "group": "custom_hearing_aid_comb",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 2,
                    "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
                    "sample_width_bytes": 2,
                    "n_frames": int(l_ch.size),
                    "duration_s": round(l_ch.size / SAMPLE_RATE, 4),
                    "export_gain": gain_c,
                    "ch0_left_rms_dbfs": l_rms,
                    "ch0_left_peak_dbfs": l_peak,
                    "ch1_right_rms_dbfs": r_rms,
                    "ch1_right_peak_dbfs": r_peak,
                    "ild_left_minus_right_db": _ild_db(l_ch, r_ch),
                    "bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "description": desc_en,
                    "description_zh": desc_zh,
                    **extra,
                }
            )

    manifest = {
        "schema_version": "1.0",
        "chapter": "ch15",
        "mode": "custom",
        "license": "MIT",
        "generator": "codes/chapters/ch15/examples/generate_ch15_audio.py",
        "generator_inputs": input_digests(INPUTS),
        "custom_parameters": {
            "rt60_s": rt60_s,
            "oa_alpha": oa_alpha,
            "azimuth_deg": azimuth_deg,
            "comb_ms": comb_ms,
        },
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "channel_layout": "Ch0=Left, Ch1=Right (Stereo/Binaural)",
        "shared_group_gains": group_gains,
        "diagnostics": diagnostics,
        "files": files_meta,
    }
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(out_dir / fname, raw_bytes)
    write_json_report(out_dir / MANIFEST_NAME, manifest)
    html_text = _render_custom_html_player(manifest, lang=lang)
    _atomic_write_bytes(out_dir / "index.html", html_text.encode("utf-8"))
    return manifest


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
    wav_bytes_map, manifest = synthesize_all_ch15_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch15_assets()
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
    _, manifest = synthesize_all_ch15_assets()
    return manifest


def format_listening_guide(lang: str = "zh", output_dir: Path = AUDIO_DIR) -> str:
    """Return concise 3-sentence blind-listening guides for every Chapter 18 (package ch15) stereo/binaural audio group."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    manifest = _load_or_synthesize_manifest(output_dir)
    by_name = {item["filename"]: item for item in manifest["files"]}
    gains = manifest["shared_group_gains"]
    diag = manifest["diagnostics"]
    se_d = diag["se_opd_oa"]
    left_ild = by_name["ch15_05_binaural_left_45deg_foa.wav"]["ild_left_minus_right_db"]
    right_ild = by_name["ch15_06_binaural_right_45deg_foa.wav"]["ild_left_minus_right_db"]
    mono_ild = by_name["ch15_07_mono_downmix_spatial_collapse.wav"]["ild_left_minus_right_db"]
    # EXPECTED_WAVS follows the listening order and also defines the asset contract.
    clips = EXPECTED_WAVS
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 18 章盲听指南（组内共享增益，16 kHz 立体声/双耳，真实普通话女声 + 咖啡馆噪母源）===",
                "",
                f"[组 A：SE-ASR OPD 失配、观测回混（OA）与决策引导 Wiener 统计去噪基线（共享增益 = {gains['se_opd_oa_gen']:.4f}）]",
                f"  文件：{clips[0]} -> {clips[1]} -> {clips[2]} -> {clips[3]}（母源：zh_female_clean.wav + env_cafe_babble_real.wav）",
                f"  1. 佩戴耳机并保持音量不变，按顺序播放 {clips[0]} 至 {clips[3]}（3.20 s），同时比较真实咖啡馆人群底噪（+2 dB SNR，RT60 ~ 0.35 s）与真实普通话女声（zh_female_clean.wav）的语音清晰度。",
                f"  2. 注意 {clips[1]} 虽压制了稳态咖啡馆噪，却引入颤动“音乐噪声”与被挖空的频谱孔洞（实测 SAR = {se_d['aggressive_se_sar_target_db']:.2f} dB，AB-SDR = {se_d['aggressive_se_ab_sdr_db']:.2f} dB）；切至 {clips[2]}（Observation Adding，alpha = {se_d['oa_alpha']:.2f}）后伪影明显缓和，实测 SAR 提升 +{se_d['oa_sar_gain_db']:.2f} dB 至 {se_d['oa_balanced_sar_target_db']:.2f} dB（AB-SDR = {se_d['oa_balanced_ab_sdr_db']:.2f} dB）。",
                f"  3. 将 {clips[2]} 与 {clips[3]} 对比：{clips[3]} 为纯 NumPy 确定性经典 STFT 决策引导（Decision-Directed）Wiener 统计去噪从带噪输入真实重建的对照基线（实测 SAR = {se_d['dd_wiener_sar_target_db']:.2f} dB，AB-SDR = {se_d['dd_wiener_ab_sdr_db']:.2f} dB），并非神经网络生成模型输出；现代生成式扩散/流匹配增强的真实模型对比音频请听 assets/audio/v4_real/02_frontend_se_aec_eou/。",
                "",
                f"[组 B：双耳 AmbiX FOA 空间定位 vs. 单声道混缩坍缩（共享增益 = {gains['foa_binaural_spatial']:.4f}，必须佩戴耳机）]",
                f"  文件：{clips[4]} -> {clips[5]} -> {clips[6]}（母源：zh_female_clean.wav）",
                f"  1. 戴上立体声耳机，在舒适音量下交替播放 {clips[4]}（+45° 左侧）、{clips[5]}（-45° 右侧）与 {clips[6]}（单声道 W_FOA 坍缩）。",
                f"  2. {clips[4]} 中真实普通话女声牢牢锁定在左侧（实测 ILD = {left_ild:+.2f} dB，+0.38 ms ITD），{clips[5]} 对称镜像到右侧（实测 ILD = {right_ild:+.2f} dB，-0.38 ms ITD），而 {clips[6]} 瞬间坍缩至颅内正中（实测 ILD = {mono_ild:.2f} dB，0.00 ms ITD）。",
                "  3. 将 (Y, Z, X) 偶极子通道清零会彻底摧毁方向 Fisher 信息，证明 Spatial-Omni 前端必须保留相位相干的 4 通道 FOA 而非单声道下混。",
                "",
                f"[组 C：开放式助听器 <5 ms 梳状滤波墙（共享增益 = {gains['hearing_aid_comb']:.4f}，同段内 12 ms vs. 2 ms A/B 对比）]",
                f"  文件：{clips[7]}（母源：zh_female_clean.wav）",
                f"  1. 完整连续播放 {clips[7]}（3.20 s），直接对比前半段 [0.10-1.432 s]（12 ms 延迟）与后半段 [1.78-3.102 s]（2 ms 延迟）里完全相同的 1.32 s 真实普通话女声语句（中间 1.432-1.78 s 为静音分隔）。",
                f"  2. 前半段因 300-4000 Hz 范围内 {diag['comb_12ms_speech_notches']} 条密集相消陷波而呈现明显的空洞金属“铁皮管”听感；后半段仅剩 {diag['comb_2ms_speech_notches']} 条宽缓波纹，真实人声音色立即敞亮自然。",
                "  3. 两组对比仅隔离了增益 0.85 的单次拷贝延迟差异，不能用于确定个体感知阈值。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 18 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz Stereo/Binaural, Real Mandarin Speech + Cafe Babble) ===",
            "",
            f"[Group A: SE-ASR OPD Mismatch, Observation Adding & Decision-Directed Wiener Baseline (shared gain = {gains['se_opd_oa_gen']:.4f})]",
            f"  Files: {clips[0]} -> {clips[1]} -> {clips[2]} -> {clips[3]} (sources: zh_female_clean.wav + env_cafe_babble_real.wav)",
            f"  1. Play {clips[0]} through {clips[3]} in order on headphones without changing volume (3.20 s), comparing real cafe babble ambience (+2 dB SNR, RT60 ~ 0.35 s) against the clarity of real Mandarin female speech (zh_female_clean.wav).",
            f"  2. Notice how {clips[1]} suppresses steady babble yet injects warbling 'musical-noise' artifacts and spectral holes (measured SAR = {se_d['aggressive_se_sar_target_db']:.2f} dB, AB-SDR = {se_d['aggressive_se_ab_sdr_db']:.2f} dB), whereas {clips[2]} (Observation Adding, alpha = {se_d['oa_alpha']:.2f}) smoothly masks those artifacts and lifts SAR by +{se_d['oa_sar_gain_db']:.2f} dB to {se_d['oa_balanced_sar_target_db']:.2f} dB (AB-SDR = {se_d['oa_balanced_ab_sdr_db']:.2f} dB).",
            f"  3. Compare {clips[2]} with {clips[3]}, a deterministic pure-NumPy classical STFT Decision-Directed Wiener statistical denoiser reconstructed directly from the noisy input (measured SAR = {se_d['dd_wiener_sar_target_db']:.2f} dB, AB-SDR = {se_d['dd_wiener_ab_sdr_db']:.2f} dB); it serves purely as a classical statistical baseline rather than a neural generative model, while real diffusion/flow-matching SE model comparisons are provided in assets/audio/v4_real/02_frontend_se_aec_eou/.",
            "",
            f"[Group B: Binaural AmbiX FOA Spatial Localization vs. Mono-Downmix Collapse (shared gain = {gains['foa_binaural_spatial']:.4f}, HEADPHONES REQUIRED)]",
            f"  Files: {clips[4]} -> {clips[5]} -> {clips[6]} (source: zh_female_clean.wav)",
            f"  1. Put on stereo headphones and alternate {clips[4]} (+45 deg Left), {clips[5]} (-45 deg Right), and {clips[6]} (mono W_FOA collapse) at a comfortable level.",
            f"  2. In {clips[4]} the real Mandarin female utterance locks firmly to the left (measured ILD = {left_ild:+.2f} dB, +0.38 ms ITD) and mirrors cleanly to the right in {clips[5]} (ILD = {right_ild:+.2f} dB, -0.38 ms ITD), while {clips[6]} collapses instantly to dead-center inside the head (ILD = {mono_ild:.2f} dB, 0.00 ms ITD).",
            "  3. Zeroing the (Y, Z, X) dipole channels destroys directional Fisher information completely, proving why Spatial-Omni front-ends must preserve phase-coherent 4-channel FOA rather than feeding a mono downmix.",
            "",
            f"[Group C: Open-Fit Hearing-Aid <5 ms Comb-Filtering Wall (shared gain = {gains['hearing_aid_comb']:.4f}, 12 ms vs. 2 ms A/B in One Clip)]",
            f"  File: {clips[7]} (source: zh_female_clean.wav)",
            f"  1. Listen continuously to {clips[7]} (3.20 s), contrasting the identical 1.32 s real Mandarin female phrase in the first half [0.10-1.432 s] (12 ms processed delay) directly against its repeat in [1.78-3.102 s] (2 ms processed delay; strict silence across 1.432-1.78 s).",
            f"  2. The first half sounds unmistakably hollow and metallic ('inside a tin pipe') due to {diag['comb_12ms_speech_notches']} dense destructive comb notches across 300-4000 Hz, whereas the second half snaps open into crisp, natural speech with only {diag['comb_2ms_speech_notches']} broad ripples.",
            "  3. The two segments isolate the delay of a single copy at gain 0.85 and cannot establish an individual perceptual threshold.",
        ]
    )


def _validate_float_range(parser: argparse.ArgumentParser, name: str, val: float | None, lo: float, hi: float) -> None:
    if val is None:
        return
    if not math.isfinite(val) or not (lo <= val <= hi):
        parser.error(f"{name} must be finite and in [{lo}, {hi}], got {val}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing stereo/binaural WAVs and MANIFEST.json match exactly",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Print concise 3-sentence blind-listening instructions for all 3 audio groups",
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="zh",
        help="Language for --guide and custom HTML player (zh or en)",
    )
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--custom-rt60", type=float, default=None, help="Synthetic room RT60 in [0.05, 1.50] s")
    parser.add_argument("--custom-oa-alpha", type=float, default=None, help="Observation Adding alpha in [0.0, 1.0]")
    parser.add_argument("--custom-azimuth-deg", type=float, default=None, help="FOA horizontal azimuth in [-180.0, 180.0] deg")
    parser.add_argument("--custom-comb-ms", type=float, default=None, help="Open-fit comb-filtering delay in [0.5, 25.0] ms")
    parser.add_argument(
        "--custom-out",
        type=Path,
        default=None,
        help=f"Output directory for custom mode (default: {DEFAULT_CUSTOM_OUT})",
    )
    args = parser.parse_args(argv)

    has_custom_param = any(
        v is not None for v in (args.custom_rt60, args.custom_oa_alpha, args.custom_azimuth_deg, args.custom_comb_ms)
    )
    if args.check and (has_custom_param or args.custom_out is not None):
        parser.error("--check cannot be combined with --custom-* options")

    _validate_float_range(parser, "--custom-rt60", args.custom_rt60, 0.05, 1.50)
    _validate_float_range(parser, "--custom-oa-alpha", args.custom_oa_alpha, 0.0, 1.0)
    _validate_float_range(parser, "--custom-azimuth-deg", args.custom_azimuth_deg, -180.0, 180.0)
    _validate_float_range(parser, "--custom-comb-ms", args.custom_comb_ms, 0.5, 25.0)

    if args.guide:
        print(format_listening_guide(args.lang, output_dir=args.output_dir))
        return 0

    if has_custom_param:
        out_dir = args.custom_out if args.custom_out is not None else DEFAULT_CUSTOM_OUT
        if _is_canonical_audio_dir(out_dir):
            parser.error(f"--custom-out refuses canonical audio directory: {out_dir}")
        manifest = generate_custom_audio(
            out_dir,
            rt60_s=args.custom_rt60,
            oa_alpha=args.custom_oa_alpha,
            azimuth_deg=args.custom_azimuth_deg,
            comb_ms=args.custom_comb_ms,
            lang=args.lang,
        )
        print(
            f"[OK] Generated {len(manifest['files'])} custom stereo/binaural WAV files + {MANIFEST_NAME} + index.html in {out_dir}"
        )
        print(f"  Diagnostics: {manifest['diagnostics']}")
        return 0

    if args.custom_out is not None:
        parser.error("--custom-out requires at least one of --custom-rt60, --custom-oa-alpha, --custom-azimuth-deg, or --custom-comb-ms")

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch15 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} stereo/binaural WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} stereo/binaural WAV files + {MANIFEST_NAME} in {args.output_dir}")
    se_d = manifest["diagnostics"]["se_opd_oa"]
    print(
        f"  SE OPD -> OA (alpha={se_d['oa_alpha']}): SAR {se_d['aggressive_se_sar_target_db']:.2f} dB -> "
        f"{se_d['oa_balanced_sar_target_db']:.2f} dB (+{se_d['oa_sar_gain_db']:.2f} dB)"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<42} gain={item['export_gain']:.4f} "
            f"L={item['ch0_left_rms_dbfs']:6.2f} dBFS R={item['ch1_right_rms_dbfs']:6.2f} dBFS "
            f"ILD={item['ild_left_minus_right_db']:+6.2f} dB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
