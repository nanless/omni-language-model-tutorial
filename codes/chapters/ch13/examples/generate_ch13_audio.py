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


def synthesize_all_ch12_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 8 deterministic Chapter 13 WAV demos + MANIFEST dict in memory."""
    v_a = [(720.0, 90.0), (1120.0, 115.0), (2450.0, 175.0)]
    v_i = [(290.0, 70.0), (2280.0, 125.0), (2980.0, 190.0)]
    v_e = [(520.0, 80.0), (1860.0, 115.0), (2520.0, 180.0)]
    v_u = [(320.0, 75.0), (880.0, 105.0), (2260.0, 165.0)]
    v_o = [(560.0, 85.0), (860.0, 105.0), (2420.0, 175.0)]

    # Group A: FP32 reference vs T-Mimi mixed INT8+FP32 tail vs naive full INT4 vocoder buzz
    ref_fp32 = _synthesize_rich_speech(
        N_SAMPLES,
        SAMPLE_RATE,
        f0_base=142.0,
        syllables=[
            (0.08, 0.52, v_a, 5500.0),
            (0.58, 1.02, v_i, 4300.0),
            (1.10, 1.54, v_e, 5700.0),
            (1.62, 2.04, v_u, 4400.0),
            (2.12, 2.48, v_o, None),
        ],
        seed_offset=1,
    )
    voc_mixed_res = simulate_vocoder_quant_cliff(
        ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=8, bits_tail=32, snake_alpha=5.0
    )
    voc_int4_res = simulate_vocoder_quant_cliff(
        ref_fp32, sample_rate=SAMPLE_RATE, bits_inner=4, bits_tail=4, snake_alpha=5.0
    )
    group_a_raw = {
        "ch13_ref_fp32_speech.wav": ref_fp32,
        "ch13_vocoder_mixed_int8_fp32tail.wav": voc_mixed_res["waveform"],
        "ch13_vocoder_full_int4_buzz.wav": voc_int4_res["waveform"],
    }
    peak_a = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_a = round(0.85 / max(peak_a, 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Audio encoder W4A8 vs W4A4 fricative degradation on noisy speech (8 dB SNR)
    fric_utterance = _synthesize_rich_speech(
        N_SAMPLES,
        SAMPLE_RATE,
        f0_base=188.0,
        syllables=[
            (0.08, 0.50, v_i, 5800.0),
            (0.56, 1.00, v_e, 4600.0),
            (1.08, 1.52, v_a, 5900.0),
            (1.60, 2.02, v_i, 4700.0),
            (2.10, 2.48, v_e, 5600.0),
        ],
        seed_offset=2,
    )
    enc_res = simulate_encoder_w4a8_vs_w4a4(fric_utterance, sample_rate=SAMPLE_RATE, snr_db=8.0, seed=1209)
    # Encoder diagnostics are measured before the identical 20 ms playback tapers.
    group_b_raw = {
        "ch13_encoder_w4a8_fricative_clean.wav": fade_edges(enc_res["y_w4a8"], SAMPLE_RATE),
        "ch13_encoder_w4a4_fricative_degraded.wav": fade_edges(enc_res["y_w4a4"], SAMPLE_RATE),
    }
    peak_b = max(float(np.max(np.abs(s))) for s in group_b_raw.values())
    gain_b = round(0.85 / max(peak_b, 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Group C: 16-step curved ODE vs 2-step naive Euler collapse vs 2-step MeanFlow recovery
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
    pts_16, pts_eul2, pts_mf2 = [], [], []
    err_eul2_list, err_mf2_list = [], []
    for z0, zt in zip(z0_latents, target_latents):
        exact_end = curved_flow_exact_map(z0, 0.0, 1.0, zt, omega=omega_ode, decay=decay_ode)
        v_fn = lambda z, tau, _zt=zt: curved_flow_velocity(z, tau, _zt, omega=omega_ode, decay=decay_ode)
        end_16 = integrate_ode_midpoint(z0, v_fn, n_steps=16)[-1]
        end_eul2 = integrate_ode_euler(z0, v_fn, n_steps=2)[-1]
        # 2-step MeanFlow / Shortcut jump along exact average velocity
        z_half = z0 + 0.5 * shortcut_forward_avg_velocity(z0, 0.0, 0.5, zt, omega=omega_ode, decay=decay_ode)
        end_mf2 = z_half + 0.5 * shortcut_forward_avg_velocity(z_half, 0.5, 0.5, zt, omega=omega_ode, decay=decay_ode)
        pts_16.append(end_16)
        pts_eul2.append(end_eul2)
        pts_mf2.append(end_mf2)
        err_eul2_list.append(float(np.linalg.norm(end_eul2 - exact_end)))
        err_mf2_list.append(float(np.linalg.norm(end_mf2 - exact_end)))

    ode_16_sig = _synthesize_ode_formant_clip(pts_16)
    ode_eul2_sig = _synthesize_ode_formant_clip(pts_eul2)
    ode_mf2_sig = _synthesize_ode_formant_clip(pts_mf2)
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
            "16 kHz FP32 reference syllabic speech with voiced vowels and 4.3-5.7 kHz sibilants",
        ),
        "ch13_vocoder_mixed_int8_fp32tail.wav": (
            "vocoder_quant_cliff", gain_a,
            "T-Mimi mixed-precision vocoder (inner INT8 + waveform-adjacent tail FP32) preserving smoothness",
        ),
        "ch13_vocoder_full_int4_buzz.wav": (
            "vocoder_quant_cliff", gain_a,
            "Naive full-INT4 vocoder through Snake periodicity & polyphase upsampling (high-frequency metallic buzz)",
        ),
        "ch13_encoder_w4a8_fricative_clean.wav": (
            "encoder_w4a8_vs_w4a4", gain_b,
            "Audio encoder W4A8 on 8 dB SNR fricative-rich speech preserving 4.6-5.9 kHz sibilant envelope",
        ),
        "ch13_encoder_w4a4_fricative_degraded.wav": (
            "encoder_w4a8_vs_w4a4", gain_b,
            "Audio encoder W4A4 (4-bit activations) on same clip exhibiting sibilant smearing & quantization hiss",
        ),
        "ch13_ode_16step_reference.wav": (
            "fewstep_ode_distill", gain_c,
            "16-step curved-flow Midpoint ODE formant synthesis baseline (high fidelity, 16x/32-NFE cost)",
        ),
        "ch13_ode_2step_naive_euler_collapse.wav": (
            "fewstep_ode_distill", gain_c,
            "Naive 2-step Euler integration without distillation (severe trajectory overshoot & spectral collapse)",
        ),
        "ch13_ode_2step_meanflow_clean.wav": (
            "fewstep_ode_distill", gain_c,
            "2-step MeanFlow/Consistency distilled solver cleanly recovering 16-step formant trajectory at 8x fewer steps",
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
    wav_bytes_map, manifest = synthesize_all_ch12_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch12_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide() -> str:
    """Return structured blind-listening guide & timestamps for all 8 Chapter 13 WAVs."""
    return "\n".join(
        [
            "=== Chapter 13 Blind-Listening Guide (Mono 16 kHz, 2.56 s, 3 gain-matched comparison groups) ===",
            "  Tip: Keep volume constant within each group (Groups A/B/C each use one shared export gain with zero per-file normalization).",
            "",
            "[Group A: Subsystem III Vocoder Quantization Cliff — FP32 vs. T-Mimi Mixed INT8+FP32 Tail vs. Full-INT4 Buzz]",
            "  Files: ch13_ref_fp32_speech.wav -> ch13_vocoder_mixed_int8_fp32tail.wav -> ch13_vocoder_full_int4_buzz.wav",
            "  1. Five syllables sit at 0.08-0.52 s (/a/, 5.5 kHz sibilant), 0.58-1.02 s (/i/, 4.3 kHz), 1.10-1.54 s (/e/, 5.7 kHz), 1.62-2.04 s (/u/, 4.4 kHz), and 2.12-2.48 s (pure fricative-free /o/).",
            "  2. Listen closely to 0.08-0.18 s and 1.10-1.20 s fricative onsets, then jump straight to the clean vowel /o/ at 2.12-2.48 s.",
            "  3. In ch13_vocoder_full_int4_buzz.wav, harsh metallic HF buzz rides right on top of the pure /o/ vowel (Snake phase shift + polyphase checkerboard mismatch; SI-SDR collapses to ~10.1 dB), whereas ch13_vocoder_mixed_int8_fp32tail.wav stays virtually indistinguishable from FP32 (Ch. 13 §13.3.4, Eq. 13-13, E13-10).",
            "",
            "[Group B: Subsystem II Audio Encoder Activation Cliff — W4A8 vs. W4A4 on 8 dB SNR Noisy Fricatives]",
            "  Files: ch13_encoder_w4a8_fricative_clean.wav -> ch13_encoder_w4a4_fricative_degraded.wav",
            "  1. Five sibilant-led syllables (188 Hz pitch) appear at 0.08-0.50 s, 0.56-1.00 s, 1.08-1.52 s, 1.60-2.02 s, and 2.10-2.48 s under 8 dB background noise.",
            "  2. Focus on the first 95 ms burst of each syllable (0.08, 0.56, 1.08, 1.60, 2.10 s): W4A8 keeps the crisp 4.6-5.9 kHz consonant edges intact.",
            "  3. Switch to W4A4: 4-bit per-tensor activation quantization (15 symmetric levels including zero) smears weak fricatives into granular hiss and raises high-frequency spectral error (Ch. 13 §13.3.3, E13-09).",
            "",
            "[Group C: Few-Step Curved Flow ODE — 16-Step Reference vs. 2-Step Naive Euler Collapse vs. 2-Step MeanFlow]",
            "  Files: ch13_ode_16step_reference.wav -> ch13_ode_2step_naive_euler_collapse.wav -> ch13_ode_2step_meanflow_clean.wav",
            "  1. Five vowel syllables rendered directly from 2D curved spiral ODE endpoints sit at 0.08-0.49 s, 0.56-0.97 s, 1.04-1.45 s, 1.52-1.93 s, and 2.00-2.41 s (152 Hz pitch).",
            "  2. Compare ch13_ode_16step_reference.wav to ch13_ode_2step_naive_euler_collapse.wav: naive 2-step Euler overshoots the curved trajectory, distorting F1/F2 vowel identity into muffled, hollow timbre.",
            "  3. Switch to ch13_ode_2step_meanflow_clean.wav: MeanFlow/Shortcut average-velocity distillation restores exact 16-step formant clarity at 8x fewer ODE steps (Ch. 13 §13.4.1, Eq. 13-16–13-18, E13-12/E13-13).",
            "",
            "Self-check: Can you hear metallic buzz during the pure /o/ tail (2.12-2.48 s) in Group A, and verify that 2-step MeanFlow matches the 16-step vowel timbre in Group C?",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide and exit")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide())
        return 0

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
