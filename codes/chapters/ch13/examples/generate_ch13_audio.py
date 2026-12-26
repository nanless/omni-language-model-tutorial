"""Generate 8 deterministic Chapter 13 audio demonstrations + MANIFEST.json (zero GPU).

Groups & shared export gains (no per-file peak normalization):
  Group A (vocoder_quant_cliff):
    1. ch13_ref_fp32_speech.wav              — Clean FP32 syllabic speech + fricatives
    2. ch13_vocoder_mixed_int8_fp32tail.wav  — T-Mimi mixed INT8 inner + FP32 tail (smooth)
    3. ch13_vocoder_full_int4_buzz.wav       — Naive full INT4 vocoder (metallic HF buzz)
  Group B (encoder_w4a8_vs_w4a4):
    4. ch13_encoder_w4a8_fricative_clean.wav — Audio encoder W4A8 preserving 4-7 kHz fricatives
    5. ch13_encoder_w4a4_fricative_degraded.wav — Audio encoder W4A4 smearing fricatives
  Group C (fewstep_ode_distill):
    6. ch13_ode_16step_reference.wav         — 16-step curved-flow ODE clean reference
    7. ch13_ode_2step_naive_euler_collapse.wav — 2-step naive Euler spectral overshoot collapse
    8. ch13_ode_2step_meanflow_clean.wav     — 2-step MeanFlow/Consistency distilled recovery

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio
    .venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --check
    .venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --guide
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
from codes.chapters.ch13.core.consistency_pruning_toy import (
    curved_flow_exact_map,
    curved_flow_velocity,
    integrate_ode_euler,
    integrate_ode_midpoint,
    shortcut_forward_avg_velocity,
)
from codes.chapters.ch13.core.hetero_quantization import (
    compute_si_sdr_db,
    high_freq_buzz_ratio_db,
    simulate_encoder_w4a8_vs_w4a4,
    simulate_vocoder_quant_cliff,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202612

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch13_ref_fp32_speech.wav",
    "ch13_vocoder_mixed_int8_fp32tail.wav",
    "ch13_vocoder_full_int4_buzz.wav",
    "ch13_encoder_w4a8_fricative_clean.wav",
    "ch13_encoder_w4a4_fricative_degraded.wav",
    "ch13_ode_16step_reference.wav",
    "ch13_ode_2step_naive_euler_collapse.wav",
    "ch13_ode_2step_meanflow_clean.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_wav(
    filename: str,
    n_samples: int,
    *,
    start_s: float = 0.0,
    peak_target: float = 0.72,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load a deterministic mono slice from assets/audio/real_voice/downloaded/ via stdlib wave."""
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
    peak = float(np.max(np.abs(seg))) + 1e-12
    seg = peak_target * (seg / peak)
    return fade_edges(seg, sample_rate)


def _apply_ode_spectral_distort(
    ref_sig: np.ndarray,
    latent_endpoints: list[np.ndarray],
    exact_endpoints: list[np.ndarray],
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Map per-segment 2D curved-flow ODE terminal error onto real speech via STFT warp/smearing.

    When terminal latent matches the exact ODE endpoint (e.g. 2-step MeanFlow), the real speech
    passes through with near-zero distortion; when naive 2-step Euler overshoots the curved spiral,
    formants warp, high frequencies smear, and spectral phase collapses audibly.
    """
    n = ref_sig.size
    n_fft = 512
    hop = 128
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    x_pad = np.pad(ref_sig, (hop, n_fft))
    n_frames = 1 + (x_pad.size - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    n_bins = freqs.size
    n_seg = len(latent_endpoints)

    out = np.zeros_like(x_pad)
    norm = np.zeros_like(x_pad)
    bin_idx = np.arange(n_bins, dtype=np.float64)

    for f_idx in range(n_frames):
        s0 = f_idx * hop
        frame = x_pad[s0 : s0 + n_fft] * win
        spec = np.fft.rfft(frame, n=n_fft)
        t_center = max(0.0, min(1.0 - 1e-9, (s0 - hop + n_fft * 0.5) / max(n, 1)))
        seg_i = min(n_seg - 1, int(t_center * n_seg))
        z = latent_endpoints[seg_i]
        z_ex = exact_endpoints[seg_i]
        err = float(np.linalg.norm(z - z_ex))
        if err > 1e-6:
            mag = np.abs(spec)
            ang = np.angle(spec)
            radial_err = max(0.0, float(np.linalg.norm(z)) - 1.25)
            # Spectral formant warp + high-frequency damping + overshoot phase dispersion
            warp = float(np.clip(1.0 + 0.18 * (z[0] - z_ex[0]) - 0.14 * (z[1] - z_ex[1]), 0.55, 1.65))
            warped_mag = np.interp(bin_idx / warp, bin_idx, mag, left=0.0, right=0.0)
            damp = np.exp(-0.55 * (err + radial_err) * (freqs / 1800.0))
            hollow = 1.0 + 0.45 * min(err, 2.0) * np.cos(2.0 * math.pi * freqs / 420.0)
            phase_warp = ang + 1.35 * min(err, 2.5) * np.sin(2.0 * math.pi * freqs / 550.0 + 0.4 * seg_i)
            spec = np.maximum(warped_mag * damp * hollow, 0.0) * np.exp(1j * phase_warp)
        y_frame = np.fft.irfft(spec, n=n_fft) * win
        out[s0 : s0 + n_fft] += y_frame
        norm[s0 : s0 + n_fft] += win ** 2

    y = out[hop : hop + n] / np.maximum(norm[hop : hop + n], 1e-12)
    return fade_edges(y, sample_rate)


def _synthesize_rich_speech(
    n_samples: int,
    sample_rate: int,
    *,
    f0_base: float,
    syllables: list[tuple[float, float, list[tuple[float, float]], float | None]],
    seed_offset: int,
) -> np.ndarray:
    """Synthesize syllabic formant speech with explicit high-frequency sibilant/fricative bursts."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(SEED + seed_offset)
    f0 = (
        f0_base
        + 0.13 * f0_base * np.sin(2.0 * np.pi * 1.15 * t + 0.25 * seed_offset)
        + 0.04 * f0_base * np.cos(2.0 * np.pi * 2.5 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    max_harm = min(26, int((sample_rate * 0.44) / max(f0_base, 80.0)))

    for start_s, end_s, formants, fric_fc in syllables:
        s0 = max(0, int(round(start_s * sample_rate)))
        s1 = min(n_samples, int(round(end_s * sample_rate)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
        env_t = np.sin(np.pi * u) ** 0.85
        f0_seg = f0[s0:s1]
        ph_seg = phase[s0:s1]

        seg_sig = np.zeros(seg_len, dtype=np.float64)
        for h in range(1, max_harm + 1):
            fh = h * f0_seg
            spec_env = np.zeros(seg_len, dtype=np.float64)
            for fc, bw in formants:
                spec_env += 1.0 / (1.0 + ((fh - fc) / bw) ** 2)
            seg_sig += (spec_env / (h ** 0.75)) * np.sin(h * ph_seg)

        # Optional 95 ms sibilant/fricative onset (/s/ ~5.4 kHz or /sh/ ~4.1 kHz)
        if fric_fc is not None:
            fric_n = min(int(0.095 * sample_rate), seg_len)
            white = rng.standard_normal(fric_n)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(fric_n, d=1.0 / sample_rate)
            bp = np.exp(-0.5 * ((freqs - fric_fc) / 750.0) ** 2)
            fric = np.fft.irfft(spec * bp, n=fric_n)
            fric = 0.28 * fric / (float(np.max(np.abs(fric))) + 1e-12)
            seg_sig[:fric_n] += fric * np.hanning(fric_n)

        sig[s0:s1] += seg_sig * env_t

    peak = float(np.max(np.abs(sig))) + 1e-12
    return 0.72 * (sig / peak)


def _synthesize_ode_formant_clip(
    latent_endpoints: list[np.ndarray],
    *,
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render speech-like formant utterance directly from 2D ODE terminal latent points.

    Each syllable's terminal latent z = (z_x, z_y) maps smoothly to (F1, F2) formant
    centers and harmonic tilt so ODE trajectory overshoot translates physically into
    audible formant distortion and spectral muffling.
    """
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    f0 = 152.0 + 18.0 * np.sin(2.0 * np.pi * 1.3 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    n_syl = len(latent_endpoints)
    syl_span = (DURATION_S - 0.16) / n_syl

    for idx, z in enumerate(latent_endpoints):
        start_s = 0.08 + idx * syl_span
        end_s = start_s + syl_span * 0.86
        s0 = int(round(start_s * sample_rate))
        s1 = min(n_samples, int(round(end_s * sample_rate)))
        seg_len = s1 - s0
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
        env = np.sin(np.pi * u) ** 0.85

        # Map 2D latent z to physical formants (F1 in 280..950 Hz, F2 in 900..2600 Hz, F3 fixed)
        f1 = float(np.clip(540.0 + 220.0 * z[0], 220.0, 1150.0))
        f2 = float(np.clip(1650.0 + 520.0 * z[1], 750.0, 3100.0))
        f3 = 2650.0
        # Severe overshoot away from unit manifold also adds harmonic damping (muffled/hollow blur)
        radial_err = max(0.0, float(np.linalg.norm(z)) - 1.35)
        tilt = 0.78 + 0.55 * radial_err
        bw_scale = 1.0 + 0.85 * radial_err

        f0_seg = f0[s0:s1]
        ph_seg = phase[s0:s1]
        seg_sig = np.zeros(seg_len, dtype=np.float64)
        for h in range(1, 24):
            fh = h * f0_seg
            spec_env = (
                1.0 / (1.0 + ((fh - f1) / (95.0 * bw_scale)) ** 2)
                + 0.85 / (1.0 + ((fh - f2) / (140.0 * bw_scale)) ** 2)
                + 0.55 / (1.0 + ((fh - f3) / (190.0 * bw_scale)) ** 2)
            )
            seg_sig += (spec_env / (h ** tilt)) * np.sin(h * ph_seg + 0.12 * radial_err * h)
        sig[s0:s1] += seg_sig * env

    return sig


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


def synthesize_all_ch13_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 8 deterministic Chapter 13 WAV demos + MANIFEST dict from real speech sources."""
    # Group A: FP32 real reference vs T-Mimi mixed INT8+FP32 tail vs naive full INT4 vocoder buzz
    ref_fp32 = _load_real_wav("en_female_clean.wav", N_SAMPLES, start_s=0.20, peak_target=0.72)
    voc_mixed_res = simulate_vocoder_quant_cliff(
        ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=8, bits_tail=32, snake_alpha=5.0
    )
    voc_int4_res = simulate_vocoder_quant_cliff(
        ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=4, bits_tail=4, snake_alpha=5.0
    )
    group_a_raw = {
        "ch13_ref_fp32_speech.wav": ref_fp32,
        "ch13_vocoder_mixed_int8_fp32tail.wav": fade_edges(voc_mixed_res["waveform"], SAMPLE_RATE),
        "ch13_vocoder_full_int4_buzz.wav": fade_edges(voc_int4_res["waveform"], SAMPLE_RATE),
    }
    peak_a = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_a = round(0.85 / max(peak_a, 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Audio encoder W4A8 vs W4A4 fricative degradation on noisy real Mandarin speech (8 dB SNR)
    fric_utterance = _load_real_wav("zh_female_clean.wav", N_SAMPLES, start_s=0.15, peak_target=0.72)
    enc_res = simulate_encoder_w4a8_vs_w4a4(fric_utterance, sample_rate=SAMPLE_RATE, snr_db=8.0, seed=1209)
    # Encoder diagnostics are measured before the identical 20 ms playback tapers.
    group_b_raw = {
        "ch13_encoder_w4a8_fricative_clean.wav": fade_edges(enc_res["y_w4a8"], SAMPLE_RATE),
        "ch13_encoder_w4a4_fricative_degraded.wav": fade_edges(enc_res["y_w4a4"], SAMPLE_RATE),
    }
    peak_b = max(float(np.max(np.abs(s))) for s in group_b_raw.values())
    gain_b = round(0.85 / max(peak_b, 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Group C: 16-step curved ODE vs 2-step naive Euler collapse vs 2-step MeanFlow recovery on real speech
    target_latents = [
        np.array([0.82, -0.95]),
        np.array([-1.05, 1.15]),
        np.array([-0.10, 0.45]),
        np.array([-0.92, -1.10]),
        np.array([0.22, -1.18]),
    ]
    z0_latents = [
        np.array([-1.30, 1.05]),
        np.array([1.25, -1.10]),
        np.array([1.10, -1.25]),
        np.array([1.20, 1.15]),
        np.array([-1.15, 1.25]),
    ]
    omega_ode, decay_ode = 2.6, 1.5
    pts_exact, pts_16, pts_eul2, pts_mf2 = [], [], [], []
    err_eul2_list, err_mf2_list = [], []
    for z0, zt in zip(z0_latents, target_latents):
        exact_end = curved_flow_exact_map(z0, 0.0, 1.0, zt, omega=omega_ode, decay=decay_ode)
        v_fn = lambda z, tau, _zt=zt: curved_flow_velocity(z, tau, _zt, omega=omega_ode, decay=decay_ode)
        end_16 = integrate_ode_midpoint(z0, v_fn, n_steps=16)[-1]
        end_eul2 = integrate_ode_euler(z0, v_fn, n_steps=2)[-1]
        # 2-step MeanFlow / Shortcut jump along exact average velocity
        z_half = z0 + 0.5 * shortcut_forward_avg_velocity(z0, 0.0, 0.5, zt, omega=omega_ode, decay=decay_ode)
        end_mf2 = z_half + 0.5 * shortcut_forward_avg_velocity(z_half, 0.5, 0.5, zt, omega=omega_ode, decay=decay_ode)
        pts_exact.append(exact_end)
        pts_16.append(end_16)
        pts_eul2.append(end_eul2)
        pts_mf2.append(end_mf2)
        err_eul2_list.append(float(np.linalg.norm(end_eul2 - exact_end)))
        err_mf2_list.append(float(np.linalg.norm(end_mf2 - exact_end)))

    ode_base_speech = _load_real_wav("en_female_clean.wav", N_SAMPLES, start_s=0.55, peak_target=0.72)
    ode_16_sig = _apply_ode_spectral_distort(ode_base_speech, pts_16, pts_exact)
    ode_eul2_sig = _apply_ode_spectral_distort(ode_base_speech, pts_eul2, pts_exact)
    ode_mf2_sig = _apply_ode_spectral_distort(ode_base_speech, pts_mf2, pts_exact)
    group_c_raw = {
        "ch13_ode_16step_reference.wav": ode_16_sig,
        "ch13_ode_2step_naive_euler_collapse.wav": ode_eul2_sig,
        "ch13_ode_2step_meanflow_clean.wav": ode_mf2_sig,
    }
    peak_c = max(float(np.max(np.abs(s))) for s in group_c_raw.values())
    gain_c = round(0.85 / max(peak_c, 1e-12), 6)
    group_c = {k: v * gain_c for k, v in group_c_raw.items()}

    all_signals = {**group_a, **group_b, **group_c}
    meta_desc = {
        "ch13_ref_fp32_speech.wav": (
            "vocoder_quant_cliff", gain_a,
            "16 kHz FP32 real speech reference (en_female_clean.wav)",
        ),
        "ch13_vocoder_mixed_int8_fp32tail.wav": (
            "vocoder_quant_cliff", gain_a,
            "T-Mimi mixed-precision vocoder (inner INT8 + waveform-adjacent tail FP32) on real speech preserving smoothness",
        ),
        "ch13_vocoder_full_int4_buzz.wav": (
            "vocoder_quant_cliff", gain_a,
            "Naive full-INT4 vocoder through Snake periodicity & polyphase upsampling on real speech (high-frequency metallic buzz)",
        ),
        "ch13_encoder_w4a8_fricative_clean.wav": (
            "encoder_w4a8_vs_w4a4", gain_b,
            "Audio encoder W4A8 on 8 dB SNR noisy real Mandarin speech (zh_female_clean.wav) preserving high-frequency sibilants",
        ),
        "ch13_encoder_w4a4_fricative_degraded.wav": (
            "encoder_w4a8_vs_w4a4", gain_b,
            "Audio encoder W4A4 (4-bit activations) on same real clip exhibiting sibilant smearing & quantization hiss",
        ),
        "ch13_ode_16step_reference.wav": (
            "fewstep_ode_distill", gain_c,
            "16-step curved-flow Midpoint ODE reference on real speech (en_female_clean.wav; high fidelity, 16-step cost)",
        ),
        "ch13_ode_2step_naive_euler_collapse.wav": (
            "fewstep_ode_distill", gain_c,
            "Naive 2-step Euler integration without distillation on real speech (severe trajectory overshoot & spectral collapse)",
        ),
        "ch13_ode_2step_meanflow_clean.wav": (
            "fewstep_ode_distill", gain_c,
            "2-step MeanFlow/Consistency distilled solver cleanly recovering 16-step real speech at 8x fewer steps",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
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
        if fname == "ch13_vocoder_mixed_int8_fp32tail.wav":
            entry["si_sdr_db"] = round(float(voc_mixed_res["si_sdr_db"]), 2)
            entry["hf_buzz_db"] = round(float(voc_mixed_res["hf_buzz_db"]), 2)
        elif fname == "ch13_vocoder_full_int4_buzz.wav":
            entry["si_sdr_db"] = round(float(voc_int4_res["si_sdr_db"]), 2)
            entry["hf_buzz_db"] = round(float(voc_int4_res["hf_buzz_db"]), 2)
        elif fname == "ch13_encoder_w4a8_fricative_clean.wav":
            entry["si_sdr_db"] = round(float(enc_res["w4a8_si_sdr_db"]), 2)
            entry["fricative_err_db"] = round(float(enc_res["w4a8_fricative_err_db"]), 2)
        elif fname == "ch13_encoder_w4a4_fricative_degraded.wav":
            entry["si_sdr_db"] = round(float(enc_res["w4a4_si_sdr_db"]), 2)
            entry["fricative_err_db"] = round(float(enc_res["w4a4_fricative_err_db"]), 2)
        elif fname == "ch13_ode_2step_naive_euler_collapse.wav":
            entry["si_sdr_vs_16step_db"] = round(compute_si_sdr_db(ode_16_sig, ode_eul2_sig), 2)
            entry["mean_latent_l2_err"] = round(float(np.mean(err_eul2_list)), 4)
        elif fname == "ch13_ode_2step_meanflow_clean.wav":
            entry["si_sdr_vs_16step_db"] = round(compute_si_sdr_db(ode_16_sig, ode_mf2_sig), 2)
            entry["mean_latent_l2_err"] = round(float(np.mean(err_mf2_list)), 6)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch13",
        "generator": "codes/chapters/ch13/examples/generate_ch13_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "vocoder_quant_cliff": gain_a,
            "encoder_w4a8_vs_w4a4": gain_b,
            "fewstep_ode_distill": gain_c,
        },
        "diagnostics": {
            "vocoder_mixed_si_sdr_db": round(float(voc_mixed_res["si_sdr_db"]), 2),
            "vocoder_full_int4_si_sdr_db": round(float(voc_int4_res["si_sdr_db"]), 2),
            "vocoder_full_int4_hf_buzz_db": round(float(voc_int4_res["hf_buzz_db"]), 2),
            "encoder_w4a8_fricative_err_db": round(float(enc_res["w4a8_fricative_err_db"]), 2),
            "encoder_w4a4_fricative_err_db": round(float(enc_res["w4a4_fricative_err_db"]), 2),
            "ode_2step_euler_sisdr_db": round(compute_si_sdr_db(ode_16_sig, ode_eul2_sig), 2),
            "ode_2step_meanflow_sisdr_db": round(compute_si_sdr_db(ode_16_sig, ode_mf2_sig), 2),
            "ode_2step_euler_hf_err_db": round(high_freq_buzz_ratio_db(ode_16_sig, ode_eul2_sig, SAMPLE_RATE), 2),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch12_assets = synthesize_all_ch13_assets

DEFAULT_CUSTOM_OUT = Path(tempfile.gettempdir()) / "omni_custom_audio" / "ch13"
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


def _compute_sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    p_ref = float(np.sum(ref.astype(np.float64) ** 2))
    p_err = float(np.sum((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    return round(10.0 * math.log10(max(p_ref, 1e-18) / max(p_err, 1e-18)), 3)


def _shared_gain_for_group(signals: dict[str, np.ndarray], target_peak: float = 0.85) -> float:
    peak = max(float(np.max(np.abs(s))) for s in signals.values())
    if not math.isfinite(peak) or peak <= 0.0:
        return 1.0
    gain = min(target_peak / peak, 0.999 / peak)
    return round(gain, 6)


def _render_custom_html_player(manifest: dict, lang: str = "zh") -> str:
    """Render a zero-CDN, zero-auto-start, offline bilingual HTML comparison player."""
    from html import escape

    cards: list[str] = []
    for item in manifest["files"]:
        fname = escape(item["filename"])
        grp = escape(item["group"])
        gain = item["export_gain"]
        rms = item["rms_dbfs"]
        peak = item["peak_dbfs"]
        desc_zh = escape(item.get("description_zh", item["description"]))
        desc_en = escape(item.get("description", ""))
        metrics_parts = [f"gain={gain:.4f}", f"RMS={rms:.2f} dBFS", f"peak={peak:.2f} dBFS"]
        for key in ("sqnr_db", "si_sdr_db", "si_sdr_vs_16step_db", "hf_buzz_db", "mean_latent_l2_err"):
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
        "<title>Chapter 13 Custom Audio Comparison (Offline)</title>\n"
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
        '<h1><span class="zh">第 13 章自定义声学对比播放器</span><span class="en">Chapter 13 Custom Audio Comparison</span></h1>\n'
        '<button type="button" onclick="var h=document.documentElement;h.lang=(h.lang===\'zh\'?\'en\':\'zh\');">中文 / EN</button>\n'
        "</div>\n"
        '<div class="vol-warn">'
        '<span class="zh">音量安全提示：组内已使用单一共享导出增益（无逐文件归一化），请先调低耳机音量再手动播放。零外部 CDN，零自动播放。</span>'
        '<span class="en">Volume Warning: Each comparison group uses one shared export gain (no per-file peak normalization). Lower headphone volume before pressing play. Offline, zero-CDN, zero-auto-start.</span>'
        "</div>\n"
        f"{cards_html}\n"
        "</body>\n"
        "</html>\n"
    )


def generate_custom_audio(
    out_dir: Path,
    *,
    vocoder_bits: int | None = None,
    ode_steps: int | None = None,
    lang: str = "zh",
) -> dict:
    """Synthesize parameterized Chapter 13 tweak-and-listen WAVs, MANIFEST.json, and offline index.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    group_gains: dict[str, float] = {}
    diagnostics: dict[str, object] = {}

    if vocoder_bits is not None:
        ref_fp32 = _load_real_wav("en_female_clean.wav", N_SAMPLES, start_s=0.20, peak_target=0.72)
        mixed_res = simulate_vocoder_quant_cliff(
            ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=8, bits_tail=32, snake_alpha=5.0
        )
        custom_res = simulate_vocoder_quant_cliff(
            ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=8, bits_tail=vocoder_bits, snake_alpha=5.0
        )
        mixed_sig = fade_edges(np.asarray(mixed_res["waveform"], dtype=np.float64), SAMPLE_RATE)
        custom_sig = fade_edges(np.asarray(custom_res["waveform"], dtype=np.float64), SAMPLE_RATE)
        raw_grp_a = {
            "custom_ref_fp32_speech.wav": ref_fp32,
            "custom_vocoder_mixed_int8_fp32tail.wav": mixed_sig,
            f"custom_vocoder_tail_{vocoder_bits}bit.wav": custom_sig,
        }
        gain_a = _shared_gain_for_group(raw_grp_a)
        group_gains["custom_vocoder_quant_cliff"] = gain_a
        diagnostics["custom_vocoder_bits"] = {
            "bits_inner": 8,
            "bits_tail": vocoder_bits,
            "mixed_sqnr_db": _compute_sqnr_db(ref_fp32, mixed_sig),
            "custom_sqnr_db": _compute_sqnr_db(ref_fp32, custom_sig),
            "custom_si_sdr_db": round(float(custom_res["si_sdr_db"]), 3),
            "custom_hf_buzz_db": round(float(custom_res["hf_buzz_db"]), 3),
        }
        specs_a = [
            (
                "custom_ref_fp32_speech.wav",
                "16 kHz FP32 reference speech with 4.3-5.7 kHz sibilants and pure /o/ tail",
                "16 kHz FP32 参考语音（含 4.3-5.7 kHz 擦音与纯净 /o/ 尾音）",
                {},
            ),
            (
                "custom_vocoder_mixed_int8_fp32tail.wav",
                "Mixed INT8 inner + FP32 tail baseline vocoder",
                "混合精度声码器基线（内层 INT8 + 尾部 FP32）",
                {
                    "sqnr_db": _compute_sqnr_db(ref_fp32, mixed_sig),
                    "si_sdr_db": round(float(mixed_res["si_sdr_db"]), 3),
                    "hf_buzz_db": round(float(mixed_res["hf_buzz_db"]), 3),
                },
            ),
            (
                f"custom_vocoder_tail_{vocoder_bits}bit.wav",
                f"Custom vocoder (INT8 inner + {vocoder_bits}-bit quantized tail)",
                f"自定义声码器（内层 INT8 + 尾部 {vocoder_bits}-bit 量化）",
                {
                    "sqnr_db": _compute_sqnr_db(ref_fp32, custom_sig),
                    "si_sdr_db": round(float(custom_res["si_sdr_db"]), 3),
                    "hf_buzz_db": round(float(custom_res["hf_buzz_db"]), 3),
                },
            ),
        ]
        for fname, desc_en, desc_zh, extra in specs_a:
            sig = raw_grp_a[fname] * gain_a
            raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
            wav_bytes_map[fname] = raw_bytes
            rms_db, peak_db = _signal_stats(sig)
            entry = {
                "filename": fname,
                "group": "custom_vocoder_quant_cliff",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "sample_width_bytes": 2,
                "n_samples": int(sig.size),
                "duration_s": round(sig.size / SAMPLE_RATE, 4),
                "export_gain": gain_a,
                "rms_dbfs": rms_db,
                "peak_dbfs": peak_db,
                "bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "description": desc_en,
                "description_zh": desc_zh,
                **extra,
            }
            files_meta.append(entry)

    if ode_steps is not None:
        target_latents = [
            np.array([0.82, -0.95]),
            np.array([-1.05, 1.15]),
            np.array([-0.10, 0.45]),
            np.array([-0.92, -1.10]),
            np.array([0.22, -1.18]),
        ]
        z0_latents = [
            np.array([-1.30, 1.05]),
            np.array([1.25, -1.10]),
            np.array([1.10, -1.25]),
            np.array([1.20, 1.15]),
            np.array([-1.15, 1.25]),
        ]
        omega_ode, decay_ode = 2.6, 1.5
        pts_exact, pts_16, pts_custom, pts_mf2 = [], [], [], []
        err_custom_list, err_mf2_list = [], []
        for z0, zt in zip(z0_latents, target_latents):
            exact_end = curved_flow_exact_map(z0, 0.0, 1.0, zt, omega=omega_ode, decay=decay_ode)
            v_fn = lambda z, tau, _zt=zt: curved_flow_velocity(z, tau, _zt, omega=omega_ode, decay=decay_ode)
            pts_exact.append(exact_end)
            pts_16.append(integrate_ode_midpoint(z0, v_fn, n_steps=16)[-1])
            end_custom = integrate_ode_euler(z0, v_fn, n_steps=ode_steps)[-1]
            z_half = z0 + 0.5 * shortcut_forward_avg_velocity(z0, 0.0, 0.5, zt, omega=omega_ode, decay=decay_ode)
            end_mf2 = z_half + 0.5 * shortcut_forward_avg_velocity(z_half, 0.5, 0.5, zt, omega=omega_ode, decay=decay_ode)
            pts_custom.append(end_custom)
            pts_mf2.append(end_mf2)
            err_custom_list.append(float(np.linalg.norm(end_custom - exact_end)))
            err_mf2_list.append(float(np.linalg.norm(end_mf2 - exact_end)))

        ode_base = _load_real_wav("en_female_clean.wav", N_SAMPLES, start_s=0.55, peak_target=0.72)
        ode_16 = _apply_ode_spectral_distort(ode_base, pts_16, pts_exact)
        ode_custom = _apply_ode_spectral_distort(ode_base, pts_custom, pts_exact)
        ode_mf2 = _apply_ode_spectral_distort(ode_base, pts_mf2, pts_exact)
        custom_fname = f"custom_ode_euler_{ode_steps}step.wav"
        raw_grp_c = {
            "custom_ode_16step_ref.wav": ode_16,
            custom_fname: ode_custom,
            "custom_ode_meanflow_2step.wav": ode_mf2,
        }
        gain_c = _shared_gain_for_group(raw_grp_c)
        group_gains["custom_fewstep_ode"] = gain_c
        diagnostics["custom_ode_steps"] = {
            "n_steps": ode_steps,
            "custom_euler_sqnr_db": _compute_sqnr_db(ode_16, ode_custom),
            "custom_euler_sisdr_db": round(compute_si_sdr_db(ode_16, ode_custom), 3),
            "custom_euler_hf_buzz_db": round(high_freq_buzz_ratio_db(ode_16, ode_custom, SAMPLE_RATE), 3),
            "custom_euler_mean_latent_l2_err": round(float(np.mean(err_custom_list)), 6),
            "meanflow_2step_sisdr_db": round(compute_si_sdr_db(ode_16, ode_mf2), 3),
            "meanflow_2step_mean_latent_l2_err": round(float(np.mean(err_mf2_list)), 6),
        }
        specs_c = [
            (
                "custom_ode_16step_ref.wav",
                "16-step curved-flow Midpoint ODE clean reference",
                "16 步曲线流中点法 ODE 参考语音",
                {},
            ),
            (
                custom_fname,
                f"Custom {ode_steps}-step naive Euler ODE solver",
                f"自定义 {ode_steps} 步朴素欧拉法 ODE 求解器",
                {
                    "sqnr_db": _compute_sqnr_db(ode_16, ode_custom),
                    "si_sdr_vs_16step_db": round(compute_si_sdr_db(ode_16, ode_custom), 3),
                    "hf_buzz_db": round(high_freq_buzz_ratio_db(ode_16, ode_custom, SAMPLE_RATE), 3),
                    "mean_latent_l2_err": round(float(np.mean(err_custom_list)), 6),
                },
            ),
            (
                "custom_ode_meanflow_2step.wav",
                "2-step MeanFlow/Shortcut distilled comparison",
                "2 步 MeanFlow/Shortcut 蒸馏对照",
                {
                    "sqnr_db": _compute_sqnr_db(ode_16, ode_mf2),
                    "si_sdr_vs_16step_db": round(compute_si_sdr_db(ode_16, ode_mf2), 3),
                    "mean_latent_l2_err": round(float(np.mean(err_mf2_list)), 6),
                },
            ),
        ]
        for fname, desc_en, desc_zh, extra in specs_c:
            sig = raw_grp_c[fname] * gain_c
            raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
            wav_bytes_map[fname] = raw_bytes
            rms_db, peak_db = _signal_stats(sig)
            entry = {
                "filename": fname,
                "group": "custom_fewstep_ode",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "sample_width_bytes": 2,
                "n_samples": int(sig.size),
                "duration_s": round(sig.size / SAMPLE_RATE, 4),
                "export_gain": gain_c,
                "rms_dbfs": rms_db,
                "peak_dbfs": peak_db,
                "bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "description": desc_en,
                "description_zh": desc_zh,
                **extra,
            }
            files_meta.append(entry)

    manifest = {
        "schema_version": "1.0",
        "chapter": "ch13",
        "mode": "custom",
        "license": "MIT",
        "generator": "codes/chapters/ch13/examples/generate_ch13_audio.py",
        "generator_inputs": input_digests(INPUTS),
        "custom_parameters": {
            "vocoder_bits": vocoder_bits,
            "ode_steps": ode_steps,
        },
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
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
    wav_bytes_map, manifest = synthesize_all_ch13_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch13_assets()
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
    _, manifest = synthesize_all_ch13_assets()
    return manifest


def format_listening_guide(lang: str = "zh", output_dir: Path = AUDIO_DIR) -> str:
    """Return structured blind-listening guide & timestamps for all 8 Chapter 14 (package ch13) WAVs."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    manifest = _load_or_synthesize_manifest(output_dir)
    by_name = {item["filename"]: item for item in manifest["files"]}
    gains = manifest["shared_group_gains"]
    vmix = by_name["ch13_vocoder_mixed_int8_fp32tail.wav"]
    vint4 = by_name["ch13_vocoder_full_int4_buzz.wav"]
    ew8 = by_name["ch13_encoder_w4a8_fricative_clean.wav"]
    ew4 = by_name["ch13_encoder_w4a4_fricative_degraded.wav"]
    oref = by_name["ch13_ode_16step_reference.wav"]
    oeul = by_name["ch13_ode_2step_naive_euler_collapse.wav"]
    omf = by_name["ch13_ode_2step_meanflow_clean.wav"]
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 14 章盲听指南（16 kHz 单声道，2.56 s，真实英/中文女声母源，3 组增益匹配对比）===",
                "  提示：组内保持音量恒定（A/B/C 各组仅使用一个共享导出增益，零逐文件归一化）。",
                "",
                f"[组 A：子系统 III 声码器量化悬崖（共享增益 = {gains['vocoder_quant_cliff']:.4f}，母源 en_female_clean.wav）]",
                "  文件：ch13_ref_fp32_speech.wav -> ch13_vocoder_mixed_int8_fp32tail.wav -> ch13_vocoder_full_int4_buzz.wav",
                "  1. 固定音量依次播放 ch13_ref_fp32_speech.wav、ch13_vocoder_mixed_int8_fp32tail.wav 与 ch13_vocoder_full_int4_buzz.wav，覆盖整段 2.56 s 真实英文女声（en_female_clean.wav）。",
                f"  2. 重点辨听有声元音与字尾停顿处的高频底噪：ch13_vocoder_mixed_int8_fp32tail.wav 与 FP32 参考几乎难以区分（实测 SI-SDR = {vmix['si_sdr_db']:.2f} dB，高频蜂鸣比 = {vmix['hf_buzz_db']:.2f} dB），而 ch13_vocoder_full_int4_buzz.wav 在全句上叠加了刺耳的高频金属蜂鸣与颗粒失真（实测 SI-SDR = {vint4['si_sdr_db']:.2f} dB，高频蜂鸣比 = {vint4['hf_buzz_db']:+.2f} dB）。",
                "  3. Snake 周期激活与多相上采样尾部对 4-bit 舍入误差极度敏感，因此 T-Mimi 等端侧部署采用“内层 INT8 + 贴近波形输出尾部保留 FP32”的异构混合精度（第 14 章 §14.3.4，式 14-13，E14-10）。",
                "",
                f"[组 B：子系统 II 音频编码器激活悬崖（共享增益 = {gains['encoder_w4a8_vs_w4a4']:.4f}，母源 zh_female_clean.wav，8 dB SNR）]",
                "  文件：ch13_encoder_w4a8_fricative_clean.wav -> ch13_encoder_w4a4_fricative_degraded.wav",
                "  1. 先播放 ch13_encoder_w4a8_fricative_clean.wav 再切至 ch13_encoder_w4a4_fricative_degraded.wav，跟踪 8 dB SNR 噪声背景下整段 2.56 s 真实普通话女声（zh_female_clean.wav）。",
                f"  2. 盯紧句中清脆的齿擦音与辅音起音：W4A8 仍完整保留高频辅音边缘（实测 SI-SDR = {ew8['si_sdr_db']:.2f} dB，擦音高频误差 = {ew8['fricative_err_db']:.2f} dB）；切至 W4A4 后擦音被明显涂抹成颗粒嘶嘶声且背景粗糙度骤增（实测 SI-SDR = {ew4['si_sdr_db']:.2f} dB，擦音高频误差恶化至 {ew4['fricative_err_db']:.2f} dB）。",
                "  3. 4-bit 逐张量激活量化仅有 15 个对称量化级（含零），会迅速吞噬弱能量高频辅音，因此音频编码器在生产量化中通常保留 8-bit 激活（W4A8）（第 14 章 §14.3.3，E14-09）。",
                "",
                f"[组 C：少步曲线流 ODE 蒸馏（共享增益 = {gains['fewstep_ode_distill']:.4f}，母源 en_female_clean.wav）]",
                "  文件：ch13_ode_16step_reference.wav -> ch13_ode_2step_naive_euler_collapse.wav -> ch13_ode_2step_meanflow_clean.wav",
                "  1. 按顺序播放 ch13_ode_16step_reference.wav、ch13_ode_2step_naive_euler_collapse.wav 与 ch13_ode_2step_meanflow_clean.wav（真实英文女声经 5 段曲线流 ODE 终端误差 STFT 映射，2.56 s）。",
                f"  2. 对比前两段：2 步朴素欧拉法冲过曲线轨迹（潜空间平均 L2 误差 = {oeul['mean_latent_l2_err']:.4f}），导致真实女声共振峰严重扭曲、高频发闷且响度塌陷（RMS 从 {oref['rms_dbfs']:.2f} dBFS 跌至 {oeul['rms_dbfs']:.2f} dBFS，相对 16 步 SI-SDR = {oeul['si_sdr_vs_16step_db']:.2f} dB）。",
                f"  3. 切换至 ch13_ode_2step_meanflow_clean.wav：MeanFlow/Shortcut 平均速度蒸馏将潜空间终端误差压至 {omf['mean_latent_l2_err']:.4f}，以 8 倍更少步数恢复清晰自然的真实女声（相对 16 步 SI-SDR = {omf['si_sdr_vs_16step_db']:.2f} dB；第 14 章 §14.4.1，式 14-16–14-18，E14-12/E14-13）。",
                "",
                f"自检：能否在组 A 辨出全 INT4 的金属蜂鸣（SI-SDR = {vint4['si_sdr_db']:.2f} dB），并确认组 C 的 2 步 MeanFlow 完整还原了 16 步真实女声清晰度？",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 14 Blind-Listening Guide (Mono 16 kHz, 2.56 s, real EN/ZH female speech, 3 gain-matched groups) ===",
            "  Tip: Keep volume constant within each group (Groups A/B/C each use one shared export gain with zero per-file normalization).",
            "",
            f"[Group A: Subsystem III Vocoder Quantization Cliff (shared gain = {gains['vocoder_quant_cliff']:.4f}, source: en_female_clean.wav)]",
            "  Files: ch13_ref_fp32_speech.wav -> ch13_vocoder_mixed_int8_fp32tail.wav -> ch13_vocoder_full_int4_buzz.wav",
            "  1. Play ch13_ref_fp32_speech.wav, then ch13_vocoder_mixed_int8_fp32tail.wav, then ch13_vocoder_full_int4_buzz.wav at fixed volume across the 2.56 s real English female clip (en_female_clean.wav).",
            f"  2. Focus on voiced vowels and utterance tails: ch13_vocoder_mixed_int8_fp32tail.wav stays virtually indistinguishable from FP32 (SI-SDR = {vmix['si_sdr_db']:.2f} dB, HF buzz = {vmix['hf_buzz_db']:.2f} dB), whereas ch13_vocoder_full_int4_buzz.wav overlays harsh metallic high-frequency buzz across the entire clip (SI-SDR = {vint4['si_sdr_db']:.2f} dB, HF buzz = {vint4['hf_buzz_db']:+.2f} dB).",
            "  3. Snake periodic activations and polyphase upsampling amplify 4-bit rounding errors near the waveform output, motivating T-Mimi mixed precision (INT8 inner layers + FP32 waveform-adjacent tail; Ch. 14 §14.3.4, Eq. 14-13, E14-10).",
            "",
            f"[Group B: Subsystem II Audio Encoder Activation Cliff (shared gain = {gains['encoder_w4a8_vs_w4a4']:.4f}, source: zh_female_clean.wav, 8 dB SNR)]",
            "  Files: ch13_encoder_w4a8_fricative_clean.wav -> ch13_encoder_w4a4_fricative_degraded.wav",
            "  1. Play ch13_encoder_w4a8_fricative_clean.wav then ch13_encoder_w4a4_fricative_degraded.wav across the 2.56 s noisy real Mandarin female utterance (zh_female_clean.wav at 8 dB SNR).",
            f"  2. Track high-frequency sibilants and consonant onsets: W4A8 keeps consonant edges crisp (SI-SDR = {ew8['si_sdr_db']:.2f} dB, fricative error = {ew8['fricative_err_db']:.2f} dB), whereas W4A4 smears weak sibilants into granular hiss (SI-SDR = {ew4['si_sdr_db']:.2f} dB, fricative error = {ew4['fricative_err_db']:.2f} dB).",
            "  3. 4-bit per-tensor activation quantization leaves only 15 symmetric levels (including zero), crushing low-energy fricatives and making W4A8 the safer production floor for audio encoders (Ch. 14 §14.3.3, E14-09).",
            "",
            f"[Group C: Few-Step Curved Flow ODE Distillation (shared gain = {gains['fewstep_ode_distill']:.4f}, source: en_female_clean.wav)]",
            "  Files: ch13_ode_16step_reference.wav -> ch13_ode_2step_naive_euler_collapse.wav -> ch13_ode_2step_meanflow_clean.wav",
            "  1. Play ch13_ode_16step_reference.wav, then ch13_ode_2step_naive_euler_collapse.wav, then ch13_ode_2step_meanflow_clean.wav (real English female speech modulated by 5-segment curved-flow ODE terminal error).",
            f"  2. Compare the first two clips: naive 2-step Euler overshoots the curved trajectory (mean latent L2 error = {oeul['mean_latent_l2_err']:.4f}), severely warping formants and collapsing energy (RMS drops from {oref['rms_dbfs']:.2f} to {oeul['rms_dbfs']:.2f} dBFS; SI-SDR vs 16-step = {oeul['si_sdr_vs_16step_db']:.2f} dB).",
            f"  3. Switch to ch13_ode_2step_meanflow_clean.wav: MeanFlow/Shortcut average-velocity distillation drives terminal latent error to {omf['mean_latent_l2_err']:.4f}, recovering natural 16-step speech clarity at 8x fewer steps (SI-SDR vs 16-step = {omf['si_sdr_vs_16step_db']:.2f} dB; Ch. 14 §14.4.1, Eqs. 14-16 to 14-18, E14-12/E14-13).",
            "",
            f"Self-check: Can you hear the full-INT4 metallic buzz in Group A (SI-SDR = {vint4['si_sdr_db']:.2f} dB) and confirm that 2-step MeanFlow restores the 16-step real-speech clarity in Group C?",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide and exit")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide and custom HTML player (zh or en)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument(
        "--custom-vocoder-bits",
        type=int,
        default=None,
        help="Custom vocoder tail quantization bit-width in [2, 16]",
    )
    parser.add_argument(
        "--custom-ode-steps",
        type=int,
        default=None,
        help="Custom Euler ODE integration steps in [1, 32]",
    )
    parser.add_argument(
        "--custom-out",
        type=Path,
        default=None,
        help=f"Output directory for custom mode (default: {DEFAULT_CUSTOM_OUT})",
    )
    args = parser.parse_args(argv)

    has_custom = (
        args.custom_vocoder_bits is not None
        or args.custom_ode_steps is not None
        or args.custom_out is not None
    )
    if args.check and has_custom:
        parser.error("--check cannot be combined with --custom-* options")

    if args.custom_vocoder_bits is not None and not (2 <= args.custom_vocoder_bits <= 16):
        parser.error(f"--custom-vocoder-bits must be in [2, 16], got {args.custom_vocoder_bits}")
    if args.custom_ode_steps is not None and not (1 <= args.custom_ode_steps <= 32):
        parser.error(f"--custom-ode-steps must be in [1, 32], got {args.custom_ode_steps}")

    if args.guide:
        print(format_listening_guide(args.lang, output_dir=args.output_dir))
        return 0

    if args.custom_vocoder_bits is not None or args.custom_ode_steps is not None:
        out_dir = args.custom_out if args.custom_out is not None else DEFAULT_CUSTOM_OUT
        if _is_canonical_audio_dir(out_dir):
            parser.error(f"--custom-out refuses canonical audio directory: {out_dir}")
        manifest = generate_custom_audio(
            out_dir,
            vocoder_bits=args.custom_vocoder_bits,
            ode_steps=args.custom_ode_steps,
            lang=args.lang,
        )
        print(
            f"[OK] Generated {len(manifest['files'])} custom WAV files + {MANIFEST_NAME} + index.html in {out_dir}"
        )
        print(f"  Diagnostics: {manifest['diagnostics']}")
        return 0

    if args.custom_out is not None:
        parser.error("--custom-out requires at least one of --custom-vocoder-bits or --custom-ode-steps")

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch13 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(f"  Diagnostics: {manifest['diagnostics']}")
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<42} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
