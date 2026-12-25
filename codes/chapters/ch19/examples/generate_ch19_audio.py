"""Generate 10 deterministic Chapter 19 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --guide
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
from codes.chapters.ch19.core.tonal_clinical_bio_toy import (
    bearing_bpfo_hz,
    envelope_spectrum_bpfo_probe,
    mandarin_four_tone_f0_contours,
    respiratory_acoustic_features,
    synthesize_bearing_signal,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202618

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch19_mandarin_4tones_clean.wav",
    "ch19_mandarin_4tones_collapsed.wav",
    "ch19_stutter_block_prolong.wav",
    "ch19_dysarthric_slurred.wav",
    "ch19_respiratory_dry_cough.wav",
    "ch19_respiratory_wheeze.wav",
    "ch19_birdsong_fm_chirp.wav",
    "ch19_birdsong_aliased_8k.wav",
    "ch19_bearing_healthy.wav",
    "ch19_bearing_fault_bpfo.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synth_formant_segment(
    f0_traj_hz: np.ndarray,
    formants_traj: list[tuple[np.ndarray, float]],
    sample_rate: int,
    *,
    breathiness: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize voiced harmonic speech segment with time-varying f_0 and formants."""
    n = f0_traj_hz.size
    phase = 2.0 * math.pi * np.cumsum(f0_traj_hz) / sample_rate
    max_harm = min(26, int((sample_rate * 0.44) / max(float(np.min(f0_traj_hz)), 80.0)))
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, max_harm + 1):
        fh = h * f0_traj_hz
        spec_env = np.zeros(n, dtype=np.float64)
        for fc_arr, bw in formants_traj:
            spec_env += 1.0 / (1.0 + ((fh - fc_arr) / bw) ** 2)
        sig += (spec_env / (h ** 0.78)) * np.sin(h * phase)

    if breathiness > 0.0 and rng is not None:
        raw = rng.standard_normal(n)
        hp = np.diff(raw, prepend=raw[0])
        sig += breathiness * hp

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = np.sin(math.pi * u) ** 0.65
    sig *= env
    return sig


def synthesize_mandarin_4tones_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
    f_ref_hz: float = 160.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize Mandarin /ma/ 4-tone clean quartet vs coarse-quantization collapsed quartet."""
    rng = np.random.default_rng(SEED + 1)
    # 4 syllables cleanly spaced across 2.56 s (each 0.50 s)
    windows_s = [(0.08, 0.58), (0.72, 1.22), (1.36, 1.86), (2.00, 2.50)]
    tone_keys = ("T1_55", "T2_35", "T3_214", "T4_51")

    clean = np.zeros(n_samples, dtype=np.float64)
    collapsed = np.zeros(n_samples, dtype=np.float64)

    # /a/ vowel formants (constant across both clean & collapsed to prove segmental preservation)
    vowel_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    # Collapsed semantic centroid flattens lexical f_0 to mean across the 4 tones (~192 Hz)
    f0_flat_hz = 192.0

    for (t0, t1), tkey in zip(windows_s, tone_keys):
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        seg_n = s1 - s0
        contours = mandarin_four_tone_f0_contours(n_frames=seg_n, f_ref_hz=f_ref_hz)
        f0_clean = np.asarray(contours[tkey]["f0_hz"], dtype=np.float64)
        f0_flat = np.full(seg_n, f0_flat_hz, dtype=np.float64)

        formants_seg = [(np.full(seg_n, fc, dtype=np.float64), bw) for fc, bw in vowel_a]

        # Short nasal /m/ onset murmur (first 45 ms)
        m_len = min(int(round(0.045 * sample_rate)), seg_n // 3)
        nasal_formants = [
            (np.full(m_len, 280.0, dtype=np.float64), 70.0),
            (np.full(m_len, 1150.0, dtype=np.float64), 130.0),
        ]
        m_clean = 0.45 * _synth_formant_segment(f0_clean[:m_len], nasal_formants, sample_rate)
        m_flat = 0.45 * _synth_formant_segment(f0_flat[:m_len], nasal_formants, sample_rate)

        v_clean = _synth_formant_segment(f0_clean, formants_seg, sample_rate, breathiness=0.015, rng=rng)
        v_flat = _synth_formant_segment(f0_flat, formants_seg, sample_rate, breathiness=0.015, rng=rng)

        clean[s0 : s0 + m_len] += m_clean
        clean[s0:s1] += v_clean
        collapsed[s0 : s0 + m_len] += m_flat
        collapsed[s0:s1] += v_flat

    return clean, collapsed


def synthesize_stutter_and_dysarthric_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize (1) stuttering 1.25 s silent block + prolongation and (2) dysarthric slurred speech."""
    rng = np.random.default_rng(SEED + 2)
    t_all = np.arange(n_samples, dtype=np.float64) / sample_rate

    # 1. Stuttering speech: [0.06, 0.46] initial syllable -> [0.46, 1.71] 1.25 s silent glottal block
    #    -> [1.71, 2.50] prolonged fricative (/s/-like) + prolonged vowel
    stutter = 0.0022 * rng.standard_normal(n_samples)  # Quiet room noise floor (~ -53 dBFS)
    s0, s1 = int(round(0.06 * sample_rate)), int(round(0.46 * sample_rate))
    n1 = s1 - s0
    f0_init = 138.0 + 12.0 * np.sin(math.pi * np.linspace(0.0, 1.0, n1))
    stutter[s0:s1] += _synth_formant_segment(
        f0_init,
        [(np.full(n1, 560.0), 85.0), (np.full(n1, 1780.0), 120.0), (np.full(n1, 2500.0), 175.0)],
        sample_rate,
    )

    # Prolonged fricative burst [1.71, 2.01] s (300 ms tense /s/ prolongation)
    p0, p1 = int(round(1.71 * sample_rate)), int(round(2.01 * sample_rate))
    np_len = p1 - p0
    raw_f = rng.standard_normal(np_len)
    spec_f = np.fft.rfft(raw_f)
    freqs_f = np.fft.rfftfreq(np_len, d=1.0 / sample_rate)
    bp_f = np.exp(-0.5 * ((freqs_f - 4800.0) / 950.0) ** 2)
    fric = np.fft.irfft(spec_f * bp_f, n=np_len)
    fric /= float(np.max(np.abs(fric))) + 1e-12
    stutter[p0:p1] += 0.42 * fric * (np.sin(math.pi * np.linspace(0.0, 1.0, np_len)) ** 0.5)

    # Prolonged voiced vowel [1.98, 2.50] s (520 ms)
    v0, v1 = int(round(1.98 * sample_rate)), int(round(2.50 * sample_rate))
    nv_len = v1 - v0
    f0_prol = 132.0 + 4.5 * np.sin(2.0 * math.pi * 6.0 * np.linspace(0.0, 0.52, nv_len))  # mild vocal tension tremor
    stutter[v0:v1] += _synth_formant_segment(
        f0_prol,
        [(np.full(nv_len, 720.0), 95.0), (np.full(nv_len, 1140.0), 115.0), (np.full(nv_len, 2450.0), 180.0)],
        sample_rate,
    )

    # 2. Dysarthric slurred speech: slow rate, severely centralized formants (compressed vowel space),
    #    monotone low-variance f_0, mild breathy/hypophonic turbulence
    dys = 0.0022 * rng.standard_normal(n_samples)
    d0, d1 = int(round(0.12 * sample_rate)), int(round(2.44 * sample_rate))
    nd = d1 - d0
    u_d = np.linspace(0.0, 1.0, nd, dtype=np.float64)
    # Slow monotone f_0 with subtle 5 Hz Parkinsonian micro-tremor
    f0_dys = 128.0 + 3.5 * np.sin(2.0 * math.pi * 0.4 * t_all[d0:d1]) + 2.2 * np.sin(2.0 * math.pi * 5.2 * t_all[d0:d1])
    # Slurred centralized formant glide hovering around neutral schwa (F1: 420-580 Hz, F2: 1220-1680 Hz)
    f1_slur = 500.0 + 80.0 * np.sin(2.0 * math.pi * 1.15 * u_d)
    f2_slur = 1450.0 + 210.0 * np.cos(2.0 * math.pi * 1.15 * u_d - 0.5)
    f3_slur = 2480.0 + 90.0 * np.sin(2.0 * math.pi * 0.85 * u_d)
    # Slow blurred syllabic amplitude modulation (weak consonant boundaries)
    syll_mod = 0.62 + 0.38 * np.sin(2.0 * math.pi * 1.35 * u_d) ** 2
    dys_core = _synth_formant_segment(
        f0_dys,
        [(f1_slur, 130.0), (f2_slur, 175.0), (f3_slur, 240.0)],
        sample_rate,
        breathiness=0.14,
        rng=rng,
    )
    dys[d0:d1] += dys_core * syll_mod

    return stutter, dys


def synthesize_respiratory_cough_and_wheeze(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize mechanism-verification (1) dry cough impulsive bursts and (2) ~450 Hz monophonic wheeze.

    Uses a tighter 3-burst dry-cough paroxysm over [0.18, 2.20] s (~45% silence) and physically
    calibrated relative wheeze amplitude so both clips share one export gain with <= 7 dB RMS gap
    (preventing loudness shock) while preserving high cough kurtosis (>20) and narrowband wheeze tonality.
    """
    rng = np.random.default_rng(SEED + 3)

    # 1. Dry cough: 3 clear staccato explosive glottal bursts + broadband expulsive tails across ~2.2 s
    cough = 0.0025 * rng.standard_normal(n_samples)
    cough_onsets_s = (0.14, 0.90, 1.66)
    for idx_c, onset_s in enumerate(cough_onsets_s):
        s0 = int(round(onset_s * sample_rate))
        ev_len = int(round(0.62 * sample_rate))
        s1 = min(n_samples, s0 + ev_len)
        ln = s1 - s0
        te = np.arange(ln, dtype=np.float64) / sample_rate
        # Sharp explosive glottal spike (high kurtosis > 20) + broadband expulsive breath rush (~45% silence)
        env_spike = (1.0 - np.exp(-te / 0.0025)) * np.exp(-te / 0.026)
        env_tail = (1.0 - np.exp(-te / 0.018)) * np.exp(-te / 0.24) * (1.0 - (te / (ln / sample_rate)) ** 4)
        raw_n = rng.standard_normal(ln)
        spec_n = np.fft.rfft(raw_n)
        freqs_n = np.fft.rfftfreq(ln, d=1.0 / sample_rate)
        # Broadband vocal-tract cough resonance (400-3400 Hz)
        tract_filt = (
            1.0 / np.sqrt(1.0 + ((freqs_n - 850.0) / 580.0) ** 2)
            + 0.80 / np.sqrt(1.0 + ((freqs_n - 2150.0) / 760.0) ** 2)
        )
        tract_filt[0] = 0.0
        burst_turb = np.fft.irfft(spec_n * tract_filt, n=ln)
        burst_turb /= float(np.std(burst_turb)) + 1e-12
        # Initial glottal impulse thump (14 ms)
        thump = np.exp(-te / 0.014) * np.sin(2.0 * math.pi * 240.0 * te)
        amp_scale = 1.00 if idx_c < 2 else 0.94
        raw_ev = amp_scale * (
            env_spike * (0.48 * burst_turb + 0.72 * thump)
            + 0.095 * env_tail * burst_turb
        )
        cough[s0:s1] += 1.05 * np.tanh(raw_ev / 1.05)

    # 2. Expiratory wheeze: continuous ~450 Hz monophonic airway oscillation over gentle turbulent airflow
    # Physically calibrated below peak explosive cough level so shared-gain RMS gap stays <= 7 dB
    wheeze = 0.0008 * rng.standard_normal(n_samples)
    w0, w1 = int(round(0.16 * sample_rate)), int(round(2.40 * sample_rate))
    nw = w1 - w0
    tw = np.arange(nw, dtype=np.float64) / sample_rate
    u_w = np.linspace(0.0, 1.0, nw, dtype=np.float64)
    env_w = (np.sin(math.pi * u_w) ** 0.70) * (0.88 + 0.12 * np.sin(2.0 * math.pi * 0.85 * tw))

    # Dominant ~450 Hz monophonic wheeze with gentle expiratory glide + soft 2nd harmonic
    f_w1 = 450.0 + 22.0 * np.sin(math.pi * u_w)
    ph1 = 2.0 * math.pi * np.cumsum(f_w1) / sample_rate
    tonal_wheeze = 0.25 * np.sin(ph1) + 0.055 * np.sin(2.0 * ph1 + 0.35)

    # Soft bandpass turbulent breath backdrop
    breath_raw = rng.standard_normal(nw)
    sp_b = np.fft.rfft(breath_raw)
    fr_b = np.fft.rfftfreq(nw, d=1.0 / sample_rate)
    bp_b = np.exp(-0.5 * ((fr_b - 900.0) / 550.0) ** 2)
    breath = np.fft.irfft(sp_b * bp_b, n=nw)
    breath /= float(np.max(np.abs(breath))) + 1e-12
    wheeze[w0:w1] += env_w * (tonal_wheeze + 0.022 * breath)

    return cough, wheeze


def synthesize_birdsong_and_aliased_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize 3.0-7.5 kHz birdsong FM chirps vs naive 8 kHz Nyquist-aliased foldover."""
    rng = np.random.default_rng(SEED + 4)
    clean_bird = 0.002 * rng.standard_normal(n_samples)
    chirp_specs = [
        (0.12, 0.56, 3200.0, 7200.0, 24.0),   # rapid upward sweep
        (0.76, 1.20, 7400.0, 3400.0, 20.0),   # rapid downward sweep
        (1.40, 1.84, 3600.0, 7100.0, 28.0),   # arched trill up
        (2.04, 2.48, 6900.0, 3100.0, 22.0),   # crisp downward whistle
    ]
    for t0, t1, f_start, f_end, vib_hz in chirp_specs:
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        nc = s1 - s0
        tc = np.arange(nc, dtype=np.float64) / sample_rate
        uc = np.linspace(0.0, 1.0, nc, dtype=np.float64)
        # Smooth FM chirp sweeping strictly in [3.0, 7.5] kHz with vibrato modulation
        f_inst = f_start + (f_end - f_start) * (uc ** 1.1) + 180.0 * np.sin(2.0 * math.pi * vib_hz * tc)
        f_inst = np.clip(f_inst, 3000.0, 7500.0)
        ph = 2.0 * math.pi * np.cumsum(f_inst) / sample_rate
        env = np.sin(math.pi * uc) ** 0.7
        clean_bird[s0:s1] += 0.85 * env * np.sin(ph)

    # Naive 8 kHz capture without anti-aliasing filter: subsample every 2nd sample (f_s = 8 kHz, Nyquist = 4 kHz)
    # and reconstruct back to 16 kHz via ideal 4 kHz LPF (keeps the folded [0, 4 kHz] aliased image!)
    decim = clean_bird[::2]
    # Zero-stuff upsample + ideal brick-wall LPF at 4 kHz -> exact 8 kHz DAC reconstruction at 16 kHz rate
    up = np.zeros(n_samples, dtype=np.float64)
    up[::2] = 2.0 * decim
    spec_u = np.fft.rfft(up)
    freqs_u = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    spec_u[freqs_u > 3950.0] = 0.0
    aliased_bird = np.fft.irfft(spec_u, n=n_samples)

    return clean_bird, aliased_bird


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


def _highband_energy_ratio(sig: np.ndarray, cutoff_hz: float = 4000.0, sample_rate: int = SAMPLE_RATE) -> float:
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size))) ** 2
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate)
    return float(np.sum(spec[freqs >= cutoff_hz]) / (np.sum(spec) + 1e-18))


def synthesize_all_ch19_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 10 deterministic Chapter 19 WAVs + MANIFEST dict in memory."""
    # Group A: Mandarin 4-tone clean vs coarse semantic quantization f_0 collapse
    tonal_clean, tonal_collapsed = synthesize_mandarin_4tones_pair(N_SAMPLES, SAMPLE_RATE)
    group_a_raw = {
        "ch19_mandarin_4tones_clean.wav": tonal_clean,
        "ch19_mandarin_4tones_collapsed.wav": tonal_collapsed,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Accessibility — Stuttering block/prolongation vs Dysarthric slurred formants
    stutter_sig, dys_sig = synthesize_stutter_and_dysarthric_pair(N_SAMPLES, SAMPLE_RATE)
    group_b_raw = {
        "ch19_stutter_block_prolong.wav": stutter_sig,
        "ch19_dysarthric_slurred.wav": dys_sig,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Group C: Clinical respiratory synthetic dry cough vs expiratory wheeze
    cough_sig, wheeze_sig = synthesize_respiratory_cough_and_wheeze(N_SAMPLES, SAMPLE_RATE)
    group_c_raw = {
        "ch19_respiratory_dry_cough.wav": cough_sig,
        "ch19_respiratory_wheeze.wav": wheeze_sig,
    }
    gain_c = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_c_raw.values()), 1e-12), 6)
    group_c = {k: v * gain_c for k, v in group_c_raw.items()}

    # Group D: Bioacoustic birdsong 3.0-7.5 kHz FM chirp vs 8 kHz Nyquist-aliased foldover
    bird_clean, bird_aliased = synthesize_birdsong_and_aliased_pair(N_SAMPLES, SAMPLE_RATE)
    group_d_raw = {
        "ch19_birdsong_fm_chirp.wav": fade_edges(bird_clean, SAMPLE_RATE),
        "ch19_birdsong_aliased_8k.wav": fade_edges(bird_aliased, SAMPLE_RATE),
    }
    gain_d = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_d_raw.values()), 1e-12), 6)
    group_d = {k: v * gain_d for k, v in group_d_raw.items()}

    # Group E: Industrial rotating bearing healthy vs BPFO outer-race fault
    bpfo = bearing_bpfo_hz(n_balls=9, shaft_hz=30.0, ball_diam_mm=8.2, pitch_diam_mm=40.0, contact_angle_deg=0.0)
    bear_healthy = synthesize_bearing_signal(
        N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.0, seed=SEED + 5
    )
    bear_fault = synthesize_bearing_signal(
        N_SAMPLES, SAMPLE_RATE, shaft_hz=30.0, bpfo_hz=bpfo, resonance_hz=3400.0, fault_severity=0.72, seed=SEED + 5
    )
    group_e_raw = {
        "ch19_bearing_healthy.wav": fade_edges(bear_healthy, SAMPLE_RATE),
        "ch19_bearing_fault_bpfo.wav": fade_edges(bear_fault, SAMPLE_RATE),
    }
    gain_e = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_e_raw.values()), 1e-12), 6)
    group_e = {k: v * gain_e for k, v in group_e_raw.items()}

    # Compute acoustic diagnostics for MANIFEST
    cough_feat = respiratory_acoustic_features(group_c["ch19_respiratory_dry_cough.wav"], SAMPLE_RATE)
    wheeze_feat = respiratory_acoustic_features(group_c["ch19_respiratory_wheeze.wav"], SAMPLE_RATE)
    bird_hi_clean = round(_highband_energy_ratio(group_d["ch19_birdsong_fm_chirp.wav"], 4000.0, SAMPLE_RATE), 4)
    bird_hi_alias = round(_highband_energy_ratio(group_d["ch19_birdsong_aliased_8k.wav"], 4000.0, SAMPLE_RATE), 4)
    bear_h_probe = envelope_spectrum_bpfo_probe(group_e["ch19_bearing_healthy.wav"], SAMPLE_RATE, bpfo)
    bear_f_probe = envelope_spectrum_bpfo_probe(group_e["ch19_bearing_fault_bpfo.wav"], SAMPLE_RATE, bpfo)

    all_signals = {**group_a, **group_b, **group_c, **group_d, **group_e}
    meta_desc = {
        "ch19_mandarin_4tones_clean.wav": (
            "tonal_f0_collapse",
            gain_a,
            "16 kHz synthetic Mandarin /ma/ 4-tone clean quartet (T1 55, T2 35, T3 214, T4 51)",
        ),
        "ch19_mandarin_4tones_collapsed.wav": (
            "tonal_f0_collapse",
            gain_a,
            "Mandarin /ma/ quartet flattened to constant f0=192 Hz by coarse semantic quantization (tone collapse)",
        ),
        "ch19_stutter_block_prolong.wav": (
            "accessibility_atypical",
            gain_b,
            "Synthetic stuttered speech: 0.40 s onset + 1.25 s silent glottal block + 0.80 s prolongation",
        ),
        "ch19_dysarthric_slurred.wav": (
            "accessibility_atypical",
            gain_b,
            "Synthetic dysarthric speech: slowed rate, centralized slurred formants, reduced f0 excursion",
        ),
        "ch19_respiratory_dry_cough.wav": (
            "clinical_respiratory",
            gain_c,
            "Synthetic dry cough acoustic mechanism demo (3 staccato explosive broadband bursts at 0.14, 0.90, 1.66 s; non-clinical)",
        ),
        "ch19_respiratory_wheeze.wav": (
            "clinical_respiratory",
            gain_c,
            "Synthetic expiratory wheeze acoustic mechanism demo (continuous ~450 Hz monophonic airway oscillation, whole-clip RMS gap; non-clinical)",
        ),
        "ch19_birdsong_fm_chirp.wav": (
            "bioacoustic_highfreq",
            gain_d,
            "16 kHz high-frequency birdsong FM chirp sequence sweeping 3.0-7.5 kHz with vibrato",
        ),
        "ch19_birdsong_aliased_8k.wav": (
            "bioacoustic_highfreq",
            gain_d,
            "Same birdsong chirps decimated to 8 kHz without anti-aliasing filter (4.0-7.5 kHz folded below 4 kHz)",
        ),
        "ch19_bearing_healthy.wav": (
            "industrial_bearing",
            gain_e,
            "Healthy rotating industrial bearing acoustic signature (30 Hz shaft harmonics + stationary floor)",
        ),
        "ch19_bearing_fault_bpfo.wav": (
            "industrial_bearing",
            gain_e,
            "Outer-race faulty rotating bearing (107.325 Hz BPFO periodic strikes exciting 3.4 kHz housing resonance)",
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
        if fname == "ch19_stutter_block_prolong.wav":
            blk = sig[int(0.50 * SAMPLE_RATE) : int(1.68 * SAMPLE_RATE)]
            blk_rms, _ = _signal_stats(blk)
            entry["silent_block_window_s"] = [0.46, 1.71]
            entry["silent_block_duration_s"] = 1.25
            entry["silent_block_rms_dbfs"] = blk_rms
        elif fname == "ch19_respiratory_dry_cough.wav":
            entry["cough_burst_times_s"] = [0.14, 0.90, 1.66]
            entry["excess_kurtosis"] = round(cough_feat["excess_kurtosis"], 3)
            entry["spectral_flatness"] = round(cough_feat["spectral_flatness"], 4)
        elif fname == "ch19_respiratory_wheeze.wav":
            entry["wheeze_fundamental_hz"] = 450.0
            entry["excess_kurtosis"] = round(wheeze_feat["excess_kurtosis"], 3)
            entry["tonal_peak_to_median_db"] = round(wheeze_feat["tonal_peak_to_median_db"], 3)
        elif fname == "ch19_birdsong_fm_chirp.wav":
            entry["energy_above_4khz_ratio"] = bird_hi_clean
        elif fname == "ch19_birdsong_aliased_8k.wav":
            entry["energy_above_4khz_ratio"] = bird_hi_alias
        elif fname == "ch19_bearing_healthy.wav":
            entry["bpfo_1x_snr_db"] = round(bear_h_probe["bpfo_1x_snr_db"], 3)
            entry["excess_kurtosis"] = round(bear_h_probe["waveform_excess_kurtosis"], 3)
        elif fname == "ch19_bearing_fault_bpfo.wav":
            entry["bpfo_hz"] = round(bpfo, 3)
            entry["bpfo_1x_snr_db"] = round(bear_f_probe["bpfo_1x_snr_db"], 3)
            entry["excess_kurtosis"] = round(bear_f_probe["waveform_excess_kurtosis"], 3)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch19",
        "generator": "codes/chapters/ch19/examples/generate_ch19_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "tonal_f0_collapse": gain_a,
            "accessibility_atypical": gain_b,
            "clinical_respiratory": gain_c,
            "bioacoustic_highfreq": gain_d,
            "industrial_bearing": gain_e,
        },
        "physical_diagnostics": {
            "cough_excess_kurtosis": round(cough_feat["excess_kurtosis"], 3),
            "wheeze_excess_kurtosis": round(wheeze_feat["excess_kurtosis"], 3),
            "cough_spectral_flatness": round(cough_feat["spectral_flatness"], 4),
            "wheeze_tonal_peak_to_median_db": round(wheeze_feat["tonal_peak_to_median_db"], 3),
            "birdsong_clean_gt4khz_ratio": bird_hi_clean,
            "birdsong_aliased_gt4khz_ratio": bird_hi_alias,
            "bearing_bpfo_hz": round(bpfo, 3),
            "bearing_healthy_bpfo_snr_db": round(bear_h_probe["bpfo_1x_snr_db"], 3),
            "bearing_fault_bpfo_snr_db": round(bear_f_probe["bpfo_1x_snr_db"], 3),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch18_assets = synthesize_all_ch19_assets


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
    wav_bytes_map, manifest = synthesize_all_ch19_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch19_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for all 5 Chapter 20 (package ch19) audio groups."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 20 章盲听指南（组内共享导出增益，16 kHz 单声道）===",
                "",
                "[组 A：普通话四声基频量化坍缩]",
                "  文件：ch19_mandarin_4tones_clean.wav -> ch19_mandarin_4tones_collapsed.wav",
                "  1. 先播放 ch19_mandarin_4tones_clean.wav 再播放 ch19_mandarin_4tones_collapsed.wav，跟踪 0.08、0.72、1.36 与 2.00 s 四个 /ma/ 音节。",
                "  2. 辨听清晰的阴平/阳平/上声/去声（T1/T2/T3/T4）音高曲线如何在坍缩片段中扁平化为四个完全相同的 192 Hz 机械单音。",
                "  3. 以英语为中心的语义 K-means 会丢弃声调基频变化，因此声调语言模型需要显式音高监督或残差 f0 码本（ToneUnit FSQ）。",
                "",
                "[组 B：口吃静音卡顿 vs. 构音障碍共振峰含糊]",
                "  文件：ch19_stutter_block_prolong.wav -> ch19_dysarthric_slurred.wav",
                "  1. 播放 ch19_stutter_block_prolong.wav，注意 0.46-1.71 s 长达 1.25 s 的静音声门阻塞及随后 1.71 s 处的拉长 /s/ 与元音，再播放 ch19_dysarthric_slurred.wav（0.12-2.44 s）。",
                "  2. 对比口吃片段中的紧绷停顿与擦音拖长，以及构音障碍片段中缓慢、闷糊、向央元音集中的共振峰过渡与轻微震颤。",
                "  3. 常规 600 ms VAD 截断会过早打断口吃阻塞，而集中化的元音空间会降低 ASR 可懂度，因此需要更有耐心的自适应轮次切换与异常语音适配。",
                "",
                "[组 C：临床呼吸声机制演示 — 干咳 vs. 呼气相哮鸣音（非临床）]",
                "  文件：ch19_respiratory_dry_cough.wav -> ch19_respiratory_wheeze.wav",
                "  1. 在相同增益下先播放 ch19_respiratory_dry_cough.wav（0.14、0.90 与 1.66 s 三次爆发性干咳），再播放 ch19_respiratory_wheeze.wav（0.16-2.40 s 连续呼吸）。",
                "  2. 对比干咳短促的宽带气流爆破与哮鸣音连续平滑的约 450 Hz 单音调哨响（整段 RMS 差 <= 7 dB）。",
                "  3. 时域冲击性（峭度）与窄带频谱调性可清晰区分两类呼吸事件，但真实临床部署仍须排除麦克风与设备混杂。",
                "",
                "[组 D：高频鸟鸣调频啁啾 vs. 8 kHz 混叠折叠]",
                "  文件：ch19_birdsong_fm_chirp.wav -> ch19_birdsong_aliased_8k.wav",
                "  1. 依次播放 ch19_birdsong_fm_chirp.wav 与 ch19_birdsong_aliased_8k.wav，关注 0.12、0.76、1.40 与 2.04 s 四声啁啾。",
                "  2. 第一声啁啾上扫穿过 4 kHz 后在 8 kHz 采样下向下折叠；第二声自高频下扫。清单中的高频能量占比基于整段单汉宁窗及 >= 4 kHz 频点统计。",
                "  3. 面向语音的 8-16 kHz 前端与粗粒度高频 Mel 滤波器会混叠或模糊生物声学叫声，因此需要宽带高分辨率频谱编码器（Perch 2.0）。",
                "",
                "[组 E：工业旋转轴承 — 健康 vs. 外圈 BPFO 故障]",
                "  文件：ch19_bearing_healthy.wav -> ch19_bearing_fault_bpfo.wav",
                "  1. 在完整的 2.56 s 稳态旋转窗口内先后播放 ch19_bearing_healthy.wav 与 ch19_bearing_fault_bpfo.wav。",
                "  2. 故障轴承在平稳低频轴嗡鸣之上叠加了尖锐密集的 107.3 Hz 金属敲击振铃，并激发 3.4 kHz 壳体共振。",
                "  3. 解调高频载波包络可在工厂噪声下准确提取运动学 BPFO 故障谱线，支撑工业声学异常检测（DCASE）。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 20 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz) ===",
            "",
            "[Group A: Mandarin 4-Tone Pitch Quantization Collapse]",
            "  Files: ch19_mandarin_4tones_clean.wav -> ch19_mandarin_4tones_collapsed.wav",
            "  1. Play ch19_mandarin_4tones_clean.wav then ch19_mandarin_4tones_collapsed.wav, tracking the four /ma/ syllables at 0.08, 0.72, 1.36, and 2.00 s.",
            "  2. Notice how the clear level-rising-dipping-falling pitch melodies (T1/T2/T3/T4) flatten into four identical robotic 192 Hz syllables in the collapsed clip.",
            "  3. English-centric semantic K-means discards lexical f0 variation, which is why tonal speech models require explicit pitch supervision or residual f0 codebooks (ToneUnit FSQ).",
            "",
            "[Group B: Stuttering Silent Block vs. Dysarthric Formant Slurring]",
            "  Files: ch19_stutter_block_prolong.wav -> ch19_dysarthric_slurred.wav",
            "  1. Play ch19_stutter_block_prolong.wav and notice the 1.25 s silent glottal block across 0.46-1.71 s before the prolonged /s/ and vowel resume at 1.71 s, then play ch19_dysarthric_slurred.wav (0.12-2.44 s).",
            "  2. Listen for the tense mid-word silence and fricative stretch in the stutter clip versus the slow, muffled, centralized vowel transitions with subtle tremor in the dysarthric clip.",
            "  3. Standard 600 ms VAD cutoffs prematurely interrupt stuttering blocks while centralized vowel spaces shrink ASR intelligibility, motivating patient adaptive turn-taking and disordered-speech adaptation.",
            "",
            "[Group C: Clinical Respiratory Dry Cough vs. Expiratory Wheeze (Non-Clinical Mechanism Demo)]",
            "  Files: ch19_respiratory_dry_cough.wav -> ch19_respiratory_wheeze.wav",
            "  1. Play ch19_respiratory_dry_cough.wav (three crisp explosive bursts at 0.14, 0.90, and 1.66 s) then ch19_respiratory_wheeze.wav (continuous breath across 0.16-2.40 s) at identical gain.",
            "  2. Contrast the sharp broadband air blasts of the dry cough against the smooth, continuous ~450 Hz musical whistling tone of the expiratory wheeze (whole-clip RMS gap <= 7 dB).",
            "  3. Time-domain impulsiveness (kurtosis) and narrowband spectral tonality separate respiratory events cleanly, yet real clinical deployment must de-confound microphone/device shortcuts.",
            "",
            "[Group D: High-Frequency Birdsong FM Chirp vs. 8 kHz Aliasing]",
            "  Files: ch19_birdsong_fm_chirp.wav -> ch19_birdsong_aliased_8k.wav",
            "  1. Play ch19_birdsong_fm_chirp.wav then ch19_birdsong_aliased_8k.wav across the four chirps at 0.12, 0.76, 1.40, and 2.04 s.",
            "  2. The first chirp rises through 4 kHz, then folds downward at 8 kHz sampling. The second chirp starts high and sweeps downward.",
            "     The reported high-band share uses one Hann window over the entire clip and bins at or above 4 kHz.",
            "  3. Speech-centric 8-16 kHz front-ends and coarse high-frequency Mel bins alias or smear bioacoustic calls, motivating wideband high-resolution spectral encoders (Perch 2.0).",
            "",
            "[Group E: Industrial Bearing Healthy vs. Outer-Race BPFO Fault]",
            "  Files: ch19_bearing_healthy.wav -> ch19_bearing_fault_bpfo.wav",
            "  1. Play ch19_bearing_healthy.wav then ch19_bearing_fault_bpfo.wav across the full 2.56 s steady-state rotation window.",
            "  2. Hear the smooth low-frequency shaft hum gain a sharp, rapid 107.3 Hz metallic rattling buzz exciting a 3.4 kHz housing resonance in the faulty bearing.",
            "  3. Demodulating the high-frequency carrier envelope reveals the exact kinematic BPFO fault line even under factory noise, powering industrial acoustic anomaly detection (DCASE).",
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
        print(format_listening_guide(args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch19 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["physical_diagnostics"]
    print(
        f"  Cough kurt={diag['cough_excess_kurtosis']:.2f} vs Wheeze tonal={diag['wheeze_tonal_peak_to_median_db']:.2f} dB"
        f" | Bird >4kHz: clean={diag['birdsong_clean_gt4khz_ratio']:.3f} vs aliased={diag['birdsong_aliased_gt4khz_ratio']:.3f}"
        f" | Bearing BPFO SNR: healthy={diag['bearing_healthy_bpfo_snr_db']:.2f} vs fault={diag['bearing_fault_bpfo_snr_db']:.2f} dB"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
