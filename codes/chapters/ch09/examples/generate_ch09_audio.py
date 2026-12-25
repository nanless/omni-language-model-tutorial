"""Generate 4 deterministic Chapter 9 audio demonstrations + MANIFEST.json (zero GPU).

Group A (emilia_s1_s6_cleaning, shared export gain):
    - ch09_wild_noisy_bgm_clipped.wav   : Synthetic speech with music, hum, noise and clipping. Background continues after speech (3.20 s).
    - ch09_emilia_cleaned_speech.wav    : Synthetic reference prepared before interference was added to the other track (1.92 s).

Group B (recursive_model_collapse, shared export gain):
    - ch09_collapse_gen0_natural_prosody.wav : Designed pitch sweeps, breath pause and crisp consonants (2.56 s).
    - ch09_collapse_gen8_monotone.wav        : Designed monotone pitch and softened consonants (2.56 s). No recursive training.

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --check
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --guide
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

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)

SAMPLE_RATE = 16000
SEED = 2026101

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch09_wild_noisy_bgm_clipped.wav",
    "ch09_emilia_cleaned_speech.wav",
    "ch09_collapse_gen0_natural_prosody.wav",
    "ch09_collapse_gen8_monotone.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synth_consonant_burst(
    length: int,
    sample_rate: int,
    center_hz: float,
    bw_hz: float,
    rng: np.random.Generator,
    *,
    is_fricative: bool = False,
) -> np.ndarray:
    """Band-shaped consonant noise burst (plosive or fricative)."""
    if length <= 1:
        return np.zeros(max(length, 0), dtype=np.float64)
    raw = rng.standard_normal(length)
    sp = np.fft.rfft(raw)
    fr = np.fft.rfftfreq(length, d=1.0 / sample_rate)
    bp = np.exp(-0.5 * ((fr - center_hz) / bw_hz) ** 2)
    bp[0] = 0.0
    sig = np.fft.irfft(sp * bp, n=length)
    sig /= float(np.max(np.abs(sig))) + 1e-12
    if is_fricative:
        u = np.linspace(0.0, 1.0, length, dtype=np.float64)
        env = np.sin(math.pi * u) ** 0.55
    else:
        t = np.arange(length, dtype=np.float64) / sample_rate
        env = (1.0 - np.exp(-t / 0.0015)) * np.exp(-t / 0.0065)
    return sig * env


def _synth_voiced_syllable(
    f0_seg: np.ndarray,
    formants: list[tuple[float, float, float]],
    sample_rate: int,
    *,
    max_freq_hz: float = 6500.0,
    tilt_exp: float = 0.72,
    breathiness: float = 0.015,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a voiced formant syllable from a time-varying f0 trajectory."""
    n = f0_seg.size
    ph = 2.0 * math.pi * np.cumsum(f0_seg) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    max_harm = min(36, int(max_freq_hz / max(float(np.min(f0_seg)), 80.0)))
    for h in range(1, max_harm + 1):
        fh = h * f0_seg
        env_sp = np.zeros(n, dtype=np.float64)
        for fc, bw, g in formants:
            env_sp += g / (1.0 + ((fh - fc) / bw) ** 2)
        sig += (env_sp / (h ** tilt_exp)) * np.sin(h * ph)
    if breathiness > 0.0 and rng is not None:
        raw = rng.standard_normal(n)
        hp = np.diff(raw, prepend=raw[0])
        sig += breathiness * hp / (float(np.std(hp)) + 1e-12) * float(np.std(sig) + 1e-12)
    sig /= float(np.max(np.abs(sig))) + 1e-12
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    win = np.clip(u / 0.07, 0.0, 1.0) * (np.sin(math.pi * u) ** 0.55)
    return sig * win


def _synthesize_emilia_cleaning_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Construct two synthetic tracks from one source. Neither track runs Emilia."""
    rng = np.random.default_rng(SEED + 1)

    # Core clean 4-syllable vocal phrase (active speech spanning 1.72 s inside a 1.92 s trimmed clip)
    n_clean = int(round(1.92 * sample_rate))  # 30720
    clean_vocal = np.zeros(n_clean, dtype=np.float64)
    t_c = np.arange(n_clean, dtype=np.float64) / sample_rate
    f0_c = 152.0 + 30.0 * np.sin(math.pi * t_c / 1.92) + 14.0 * np.sin(2.0 * math.pi * 1.25 * t_c)

    sylls = [
        (0.10, 0.36, 4800.0, 950.0, True, [(720.0, 85.0, 1.0), (1120.0, 110.0, 0.85), (2460.0, 165.0, 0.52)]),
        (0.52, 0.38, 3600.0, 950.0, False, [(310.0, 72.0, 0.95), (2240.0, 120.0, 0.90), (3040.0, 175.0, 0.58)]),
        (0.96, 0.38, 2400.0, 820.0, False, [(520.0, 80.0, 1.0), (1840.0, 115.0, 0.86), (2530.0, 165.0, 0.55)]),
        (1.40, 0.42, 5200.0, 1050.0, True, [(550.0, 84.0, 1.0), (920.0, 105.0, 0.84), (2420.0, 160.0, 0.50)]),
    ]
    for onset_s, dur_s, c_hz, c_bw, is_fric, formants in sylls:
        s0 = int(round(onset_s * sample_rate))
        seg_n = int(round(dur_s * sample_rate))
        s1 = min(n_clean, s0 + seg_n)
        c_dur = 0.068 if is_fric else 0.022
        c_len = min(int(round(c_dur * sample_rate)), s1 - s0)
        burst = _synth_consonant_burst(c_len, sample_rate, c_hz, c_bw, rng, is_fricative=is_fric)
        clean_vocal[s0 : s0 + c_len] += (0.42 if is_fric else 0.48) * burst
        v0 = s0 + (int(round(0.052 * sample_rate)) if is_fric else int(round(0.012 * sample_rate)))
        if s1 > v0:
            v_seg = _synth_voiced_syllable(
                f0_c[v0:s1], formants, sample_rate, breathiness=0.014, rng=rng
            )
            clean_vocal[v0:s1] += 0.72 * v_seg

    # Scale clean vocal to peak 0.58 (unclipped; matches wild clip ceiling under shared gain)
    clean_vocal = clean_vocal / (float(np.max(np.abs(clean_vocal))) + 1e-12) * 0.58
    # Tiny studio room floor (-56 dBFS) so cleaned speech is crisp and natural
    clean_out = clean_vocal + 0.0008 * rng.standard_normal(n_clean)

    # Embed the source at 0.26 s. Speech spans 0.36-2.08 s, followed by 1.12 s of background.
    n_wild = int(round(3.20 * sample_rate))  # 51200
    t_w = np.arange(n_wild, dtype=np.float64) / sample_rate
    wild_speech_bed = np.zeros(n_wild, dtype=np.float64)
    lead_samples = int(round(0.26 * sample_rate))
    # Embed speech into wild recording (before clipping overdrive)
    wild_speech_bed[lead_samples : lead_samples + n_clean] = clean_vocal * 1.28

    # Loud competing BGM (rhythmic sawtooth-like pop synth chords + pulsing bass at 125 BPM)
    bgm = np.zeros(n_wild, dtype=np.float64)
    bgm_chords = [
        (0.00, 0.80, (220.0, 277.18, 329.63, 440.0)),   # A major
        (0.80, 1.60, (196.0, 246.94, 293.66, 392.0)),   # G major
        (1.60, 2.40, (174.61, 220.0, 261.63, 349.23)),  # F major
        (2.40, 3.20, (164.81, 207.65, 246.94, 329.63)), # E major (plays through trailing dead air!)
    ]
    beat_mod = 0.55 + 0.45 * (np.sin(2.0 * math.pi * 2.0833 * t_w) ** 2)
    for t0, t1, notes in bgm_chords:
        b0, b1 = int(round(t0 * sample_rate)), int(round(t1 * sample_rate))
        tb = t_w[b0:b1]
        ch = np.zeros(b1 - b0, dtype=np.float64)
        for f_note in notes:
            ch += 0.55 * np.sin(2.0 * math.pi * f_note * tb) + 0.25 * np.sin(4.0 * math.pi * f_note * tb + 0.4)
        bgm[b0:b1] += ch
    bgm = (bgm / (float(np.max(np.abs(bgm))) + 1e-12)) * 0.44 * beat_mod

    # 60 Hz AC mains hum + harmonics (120, 180 Hz) + broadband room hiss
    hum = (
        0.10 * np.sin(2.0 * math.pi * 60.0 * t_w)
        + 0.065 * np.sin(2.0 * math.pi * 120.0 * t_w + 0.6)
        + 0.045 * np.sin(2.0 * math.pi * 180.0 * t_w + 1.1)
    )
    raw_pink = rng.standard_normal(n_wild)
    sp_p = np.fft.rfft(raw_pink)
    fr_p = np.fft.rfftfreq(n_wild, d=1.0 / sample_rate)
    sp_p /= np.sqrt(1.0 + (fr_p / 700.0) ** 2)
    sp_p[0] = 0.0
    room_noise = np.fft.irfft(sp_p, n=n_wild)
    room_noise = 0.065 * room_noise / (float(np.std(room_noise)) + 1e-12)

    interference = bgm + hum + room_noise
    wild_pre_clip = wild_speech_bed + interference

    # Hard digital ADC clipping at +/- 0.58 (flat-top crackle on loud speech+BGM peaks!)
    clip_thresh = 0.58
    wild_clipped = np.clip(wild_pre_clip, -clip_thresh, clip_thresh)
    clipped_ratio = float(np.mean(np.abs(wild_pre_clip) >= clip_thresh))

    # Measure speech against all interference before clipping and against the reference noise floor.
    act_s0 = lead_samples + int(round(0.10 * sample_rate))
    act_s1 = lead_samples + int(round(1.82 * sample_rate))
    p_sp = float(np.mean(wild_speech_bed[act_s0:act_s1] ** 2)) + 1e-12
    p_int = float(np.mean(interference[act_s0:act_s1] ** 2)) + 1e-12
    wild_snr_db = 10.0 * math.log10(p_sp / p_int)

    p_clean_sp = float(np.mean(clean_vocal[int(0.10 * sample_rate) : int(1.82 * sample_rate)] ** 2)) + 1e-12
    p_clean_floor = float(np.mean((clean_out - clean_vocal) ** 2)) + 1e-12
    clean_snr_db = 10.0 * math.log10(p_clean_sp / p_clean_floor)

    # Gentle 10 ms edge fades on wild clip so playback start/end has no click
    fade_n = int(round(0.010 * sample_rate))
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n) / fade_n))
    wild_clipped[:fade_n] *= ramp
    wild_clipped[-fade_n:] *= ramp[::-1]

    diag = {
        "wild_speech_to_bgm_snr_db": round(wild_snr_db, 2),
        "cleaned_speech_snr_db": round(clean_snr_db, 2),
        "wild_clipped_sample_ratio": round(clipped_ratio, 4),
        "wild_trailing_dead_air_s": 1.12,
        "duration_trimmed_s": round((n_wild - n_clean) / sample_rate, 2),
    }
    return wild_clipped, clean_out, diag


def _synthesize_model_collapse_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Two independently specified synthetic contours illustrate possible prosody loss."""
    rng = np.random.default_rng(SEED + 2)
    n_samples = int(round(2.56 * sample_rate))  # 40960

    # --- Gen-0: Natural expressive 5-syllable utterance with pitch sweep + mid-clause breath pause ---
    gen0 = 0.0009 * rng.standard_normal(n_samples)
    gen0_f0_samples: list[np.ndarray] = []

    # Clause 1: [0.10..1.04] s (3 lively syllables with rising emphasis),
    # Breath inhalation pause: [1.08..1.34] s (soft natural airflow!),
    # Clause 2: [1.40..2.46] s (2 expressive syllables peaking at 245 Hz then declarative fall to 118 Hz)
    gen0_specs = [
        (0.10, 0.28, 132.0, 178.0, 1.00, 4900.0, 1000.0, True, [(730.0, 82.0, 1.0), (1090.0, 105.0, 0.85), (2450.0, 160.0, 0.58), (3600.0, 220.0, 0.36)]),
        (0.41, 0.26, 174.0, 222.0, 1.10, 3800.0, 1050.0, False, [(295.0, 70.0, 0.95), (2290.0, 115.0, 0.92), (3080.0, 170.0, 0.65), (3950.0, 225.0, 0.40)]),
        (0.70, 0.34, 218.0, 168.0, 0.92, 2650.0, 850.0, False, [(520.0, 78.0, 1.0), (1890.0, 112.0, 0.88), (2560.0, 162.0, 0.58), (3680.0, 215.0, 0.35)]),
        (1.40, 0.46, 185.0, 248.0, 1.15, 5500.0, 1100.0, True, [(710.0, 82.0, 1.0), (1140.0, 108.0, 0.88), (2490.0, 162.0, 0.62), (3650.0, 220.0, 0.38)]),
        (1.92, 0.54, 215.0, 116.0, 0.86, 3700.0, 980.0, False, [(340.0, 74.0, 1.0), (880.0, 100.0, 0.86), (2280.0, 155.0, 0.52), (3420.0, 210.0, 0.30)]),
    ]
    for onset_s, dur_s, f_start, f_end, amp_w, c_hz, c_bw, is_fric, formants in gen0_specs:
        s0 = int(round(onset_s * sample_rate))
        seg_n = int(round(dur_s * sample_rate))
        s1 = min(n_samples, s0 + seg_n)
        c_dur = 0.072 if is_fric else 0.024
        c_len = min(int(round(c_dur * sample_rate)), s1 - s0)
        burst = _synth_consonant_burst(c_len, sample_rate, c_hz, c_bw, rng, is_fricative=is_fric)
        gen0[s0 : s0 + c_len] += amp_w * (0.60 if is_fric else 0.64) * burst
        v0 = s0 + (int(round(0.055 * sample_rate)) if is_fric else int(round(0.012 * sample_rate)))
        if s1 > v0:
            u = np.linspace(0.0, 1.0, s1 - v0, dtype=np.float64)
            # Expressive curved pitch trajectory with natural micro-intonation
            f0_seg = f_start + (f_end - f_start) * (0.5 * (1.0 - np.cos(math.pi * u))) + 6.0 * np.sin(math.pi * u)
            gen0_f0_samples.append(f0_seg)
            v_seg = _synth_voiced_syllable(f0_seg, formants, sample_rate, breathiness=0.016, rng=rng)
            gen0[v0:s1] += amp_w * 0.78 * v_seg

    # Soft realistic inhalation breath in pause [1.08, 1.34] s
    b0, b1 = int(round(1.08 * sample_rate)), int(round(1.34 * sample_rate))
    bn = b1 - b0
    raw_br = rng.standard_normal(bn)
    sp_br = np.fft.rfft(raw_br)
    fr_br = np.fft.rfftfreq(bn, d=1.0 / sample_rate)
    bp_br = np.exp(-0.5 * ((fr_br - 1850.0) / 950.0) ** 2)
    bp_br[0] = 0.0
    breath = np.fft.irfft(sp_br * bp_br, n=bn)
    breath /= float(np.max(np.abs(breath))) + 1e-12
    gen0[b0:b1] += 0.085 * breath * (np.sin(math.pi * np.linspace(0.0, 1.0, bn)) ** 1.1)

    # Gen-8 is a label for a manually flattened contour with evenly spaced syllables.
    gen8 = 0.0009 * rng.standard_normal(n_samples)
    gen8_f0_samples: list[np.ndarray] = []

    # 5 homogenized uniform-duration metronomic syllables across [0.12..2.44] s (no breath pause, flat energy)
    schwa = [(520.0, 130.0, 1.0), (1480.0, 175.0, 0.85), (2480.0, 240.0, 0.42)]
    for idx_s in range(5):
        s0 = int(round((0.12 + idx_s * 0.47) * sample_rate))
        seg_n = int(round(0.41 * sample_rate))
        s1 = min(n_samples, s0 + seg_n)
        # Weak, heavily blurred consonant remnant (low-passed below 2.2 kHz!)
        c_len = min(int(round(0.032 * sample_rate)), s1 - s0)
        blur_cons = _synth_consonant_burst(c_len, sample_rate, 1600.0, 520.0, rng, is_fricative=True)
        gen8[s0 : s0 + c_len] += 0.14 * blur_cons

        v0 = s0 + int(round(0.020 * sample_rate))
        if s1 > v0:
            u = np.linspace(0.0, 1.0, s1 - v0, dtype=np.float64)
            # Collapsed f0 around population mean 164 Hz (+/- 2.4 Hz only!)
            f0_flat = 164.0 + 2.4 * np.sin(math.pi * u + 0.4 * idx_s)
            gen8_f0_samples.append(f0_flat)
            # Blend original vowel formants 65% toward neutral schwa mean (mode collapse of timbre!)
            orig_f = gen0_specs[idx_s][8]
            collapsed_f = [
                (
                    0.35 * orig_f[k][0] + 0.65 * schwa[k][0],
                    0.35 * orig_f[k][1] + 0.65 * schwa[k][1],
                    0.35 * orig_f[k][2] + 0.65 * schwa[k][2],
                )
                for k in range(3)
            ]
            v_seg = _synth_voiced_syllable(
                f0_flat,
                collapsed_f,
                sample_rate,
                max_freq_hz=2700.0,
                tilt_exp=1.12,
                breathiness=0.008,
                rng=rng,
            )
            gen8[v0:s1] += 0.80 * v_seg

    # Soften consonants with a low-pass filter on the second synthetic track.
    sp8 = np.fft.rfft(gen8)
    fr8 = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    lpf8 = 1.0 / np.sqrt(1.0 + (fr8 / 2450.0) ** 4)
    gen8 = np.fft.irfft(sp8 * lpf8, n=n_samples)

    # Match RMS closely so perceptual difference is pure prosody/clarity collapse, not volume
    rms0 = float(np.sqrt(np.mean(gen0 ** 2))) + 1e-12
    rms8 = float(np.sqrt(np.mean(gen8 ** 2))) + 1e-12
    gen8 *= (rms0 / rms8) * 0.96

    # Measure physical collapse diagnostics
    f0_std_0 = float(np.std(np.concatenate(gen0_f0_samples)))
    f0_std_8 = float(np.std(np.concatenate(gen8_f0_samples)))
    var_collapse_pct = 100.0 * (1.0 - (f0_std_8 ** 2) / (f0_std_0 ** 2 + 1e-12))

    def _hf_ratio(x: np.ndarray, cutoff: float = 3000.0) -> float:
        sp = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        fr = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
        return float(np.sum(sp[fr >= cutoff]) / (np.sum(sp) + 1e-18))

    hf0 = _hf_ratio(gen0, 3000.0)
    hf8 = _hf_ratio(gen8, 3000.0)
    hf_drop_pct = 100.0 * (1.0 - hf8 / (hf0 + 1e-12))

    diag = {
        "gen0_f0_std_hz": round(f0_std_0, 2),
        "gen8_f0_std_hz": round(f0_std_8, 2),
        "f0_variance_collapse_pct": round(var_collapse_pct, 2),
        "gen0_hf_gt3khz_ratio": round(hf0, 4),
        "gen8_hf_gt3khz_ratio": round(hf8, 4),
        "hf_consonant_contrast_drop_pct": round(hf_drop_pct, 2),
    }
    return gen0, gen8, diag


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


def synthesize_all_ch09_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 4 deterministic Chapter 9 WAVs + MANIFEST dict in memory."""
    wild_raw, cleaned_raw, diag_a = _synthesize_emilia_cleaning_pair(SAMPLE_RATE)
    group_a_raw = {
        "ch09_wild_noisy_bgm_clipped.wav": wild_raw,
        "ch09_emilia_cleaned_speech.wav": cleaned_raw,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    gen0_raw, gen8_raw, diag_b = _synthesize_model_collapse_pair(SAMPLE_RATE)
    group_b_raw = {
        "ch09_collapse_gen0_natural_prosody.wav": gen0_raw,
        "ch09_collapse_gen8_monotone.wav": gen8_raw,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch09_wild_noisy_bgm_clipped.wav": (
            "emilia_s1_s6_cleaning",
            gain_a,
            "Synthetic speech mixed with music, hum and room noise, then clipped. The final 1.12 s contains background only. SNR uses all interference before clipping.",
        ),
        "ch09_emilia_cleaned_speech.wav": (
            "emilia_s1_s6_cleaning",
            gain_a,
            "Synthetic reference with low-level noise. The generator built the clean source first and ran no Emilia separation or trimming.",
        ),
        "ch09_collapse_gen0_natural_prosody.wav": (
            "recursive_model_collapse",
            gain_b,
            "Synthetic Gen-0 illustration with a wide pitch sweep, a simulated breath at 1.08-1.34 s and crisp consonants.",
        ),
        "ch09_collapse_gen8_monotone.wav": (
            "recursive_model_collapse",
            gain_b,
            "Synthetic Gen-8 illustration with a manually flattened pitch contour, evenly spaced syllables and filtered consonants. No recursive training.",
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
        if fname == "ch09_wild_noisy_bgm_clipped.wav":
            entry["speech_to_bgm_snr_db"] = diag_a["wild_speech_to_bgm_snr_db"]
            entry["clipped_sample_ratio"] = diag_a["wild_clipped_sample_ratio"]
            entry["trailing_dead_air_window_s"] = [2.08, 3.20]
        elif fname == "ch09_emilia_cleaned_speech.wav":
            entry["cleaned_speech_snr_db"] = diag_a["cleaned_speech_snr_db"]
            entry["duration_trimmed_s"] = diag_a["duration_trimmed_s"]
        elif fname == "ch09_collapse_gen0_natural_prosody.wav":
            entry["f0_std_hz"] = diag_b["gen0_f0_std_hz"]
            entry["hf_gt3khz_ratio"] = diag_b["gen0_hf_gt3khz_ratio"]
            entry["breath_pause_window_s"] = [1.08, 1.34]
        elif fname == "ch09_collapse_gen8_monotone.wav":
            entry["f0_std_hz"] = diag_b["gen8_f0_std_hz"]
            entry["hf_gt3khz_ratio"] = diag_b["gen8_hf_gt3khz_ratio"]
            entry["f0_variance_collapse_pct"] = diag_b["f0_variance_collapse_pct"]
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch09",
        "generator": "codes/chapters/ch09/examples/generate_ch09_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "emilia_s1_s6_cleaning": gain_a,
            "recursive_model_collapse": gain_b,
        },
        "physical_diagnostics": {**diag_a, **diag_b},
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
    wav_bytes_map, manifest = synthesize_all_ch09_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch09_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return a three-step listening guide for each synthetic comparison."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 11 Listening Guide (16 kHz, shared gain per pair) | Lower playback volume first ===",
                "",
                "[Pair A: Synthetic interference and a clean reference]",
                "  Files: ch09_wild_noisy_bgm_clipped.wav -> ch09_emilia_cleaned_speech.wav",
                "  1. Play the 3.20 s mixture at low volume. Listen for syllables from 0.36 to 2.08 s, then for music and hum after the voice ends.",
                "  2. Play the 1.92 s reference. Compare consonant onsets with the clipped mixture at the same volume.",
                "  3. The script builds both tracks from one synthetic source. It runs no Emilia pipeline, so their SNR difference cannot measure cleaning performance.",
                "",
                "[Pair B: Two synthetic pitch contours]",
                "  Files: ch09_collapse_gen0_natural_prosody.wav -> ch09_collapse_gen8_monotone.wav",
                "  1. In Gen-0, follow the rising and falling pitch and the simulated breath at 1.08-1.34 s.",
                "  2. In Gen-8, listen for regular syllable spacing, pitch near 164 Hz and softer consonants.",
                "  3. The two filenames label designed examples. Their pitch variance describes the input contours. Figure 156 models eight generations separately.",
            ]
        )
    return "\n".join(
        [
            "=== 第 11 章盲听指南（16 kHz，每对共享增益）| 请先调低播放音量 ===",
            "",
            "[Pair A：合成干扰混合与干净参考]",
            "  文件：ch09_wild_noisy_bgm_clipped.wav -> ch09_emilia_cleaned_speech.wav",
            "  1. 低音量播放 3.20 s 混合音频，先听 0.36-2.08 s 内的语音音节，再注意语音结束后仍在持续的背景音乐与交流声。",
            "  2. 保持同一音量播放 1.92 s 参考音频，对比其辅音起音与削波混合音频的差异。",
            "  3. 脚本用同一合成源分别构造两条音轨，并未实际运行 Emilia 清洗流水线，因此两者信噪比差值不能用作清洗效果指标。",
            "",
            "[Pair B：两条合成基频轮廓对比]",
            "  文件：ch09_collapse_gen0_natural_prosody.wav -> ch09_collapse_gen8_monotone.wav",
            "  1. 在 Gen-0 中跟随起伏变化的基频轮廓，并留意 1.08-1.34 s 处的模拟换气声。",
            "  2. 在 Gen-8 中聆听等距机械音节、接近 164 Hz 的平坦基频以及被低通柔化的辅音。",
            "  3. 这两个文件名仅标记手工设计的示例轮廓，其基频方差反映输入设置；图 156 另外单独建模了八代递归坍缩过程。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print the three-step listening guide for each pair")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch09 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    diag = manifest["physical_diagnostics"]
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(
        f"  Synthetic SNR: before clipping={diag['wild_speech_to_bgm_snr_db']:+.2f} dB (clip={diag['wild_clipped_sample_ratio']*100:.1f}%)"
        f" and reference={diag['cleaned_speech_snr_db']:+.2f} dB | Designed contours: f0 std {diag['gen0_f0_std_hz']:.1f}->{diag['gen8_f0_std_hz']:.1f} Hz"
        f" (var drop {diag['f0_variance_collapse_pct']:.1f}%, HF drop {diag['hf_consonant_contrast_drop_pct']:.1f}%)"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<40} dur={item['duration_s']:.2f}s gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
