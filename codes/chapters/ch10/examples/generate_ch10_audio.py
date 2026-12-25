"""Generate 4 deterministic Chapter 10 audio demonstrations + MANIFEST.json (zero GPU).

Group A (wer_reward_hacking_vs_kl_guardrail, shared export gain):
    - ch10_wer_reward_hacking_robotic.wav   : Synthetic drawl with pitch near 142 Hz and 240 ms pauses (3.20 s).
    - ch10_prosody_kl_guarded_natural.wav   : Synthetic control with varying pitch and 60 ms pauses (2.20 s).

Group B (grpo_high_temp_jitter_vs_gspo_smooth, shared export gain):
    - ch10_grpo_collapse_high_temp_jitter.wav : Scripted pitch jumps, formant changes and repeated segments (2.56 s).
    - ch10_gspo_aligned_smooth_speech.wav     : Smooth synthetic control (2.56 s). Neither clip uses a trained policy.

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --check
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --guide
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
SEED = 202611

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch10_wer_reward_hacking_robotic.wav",
    "ch10_prosody_kl_guarded_natural.wav",
    "ch10_grpo_collapse_high_temp_jitter.wav",
    "ch10_gspo_aligned_smooth_speech.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synth_consonant(
    length: int,
    sample_rate: int,
    center_hz: float,
    bw_hz: float,
    rng: np.random.Generator,
    *,
    is_fricative: bool = False,
) -> np.ndarray:
    """Band-shaped consonant transient or fricative burst."""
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
        env = (1.0 - np.exp(-t / 0.0015)) * np.exp(-t / 0.0068)
    return sig * env


def _synth_formant_vowel_dynamic(
    f0_traj: np.ndarray,
    formants_traj: list[tuple[np.ndarray, float, float]],
    sample_rate: int,
    *,
    breathiness: float = 0.015,
    rng: np.random.Generator | None = None,
    sharp_box_env: bool = False,
) -> np.ndarray:
    """Synthesize voiced harmonic speech with time-varying f0 and time-varying formants."""
    n = f0_traj.size
    ph = 2.0 * math.pi * np.cumsum(f0_traj) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    max_harm = min(34, int(6400.0 / max(float(np.min(f0_traj)), 75.0)))
    for h in range(1, max_harm + 1):
        fh = h * f0_traj
        env_sp = np.zeros(n, dtype=np.float64)
        for fc_arr, bw, g in formants_traj:
            env_sp += g / (1.0 + ((fh - fc_arr) / bw) ** 2)
        sig += (env_sp / (h ** 0.70)) * np.sin(h * ph)
    if breathiness > 0.0 and rng is not None:
        raw = rng.standard_normal(n)
        hp = np.diff(raw, prepend=raw[0])
        sig += breathiness * hp / (float(np.std(hp)) + 1e-12) * float(np.std(sig) + 1e-12)
    sig /= float(np.max(np.abs(sig))) + 1e-12
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if sharp_box_env:
        # Mechanical flat plateau envelope (over-articulated robotic ASR-pleasing delivery)
        att = np.clip(u / 0.05, 0.0, 1.0)
        rel = np.clip((1.0 - u) / 0.06, 0.0, 1.0)
        win = (0.5 * (1.0 - np.cos(math.pi * att))) * (0.5 * (1.0 - np.cos(math.pi * rel)))
    else:
        win = np.clip(u / 0.07, 0.0, 1.0) * (np.sin(math.pi * u) ** 0.58)
    return sig * win


def _synthesize_wer_hacking_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Use two synthetic timing and pitch patterns to illustrate the reward-hacking example."""
    rng = np.random.default_rng(SEED + 1)

    syll_phonemes = [
        (1700.0, 820.0, False, [(730.0, 84.0, 1.0), (1100.0, 108.0, 0.85), (2450.0, 160.0, 0.55)]),  # /pa/
        (3900.0, 1050.0, False, [(305.0, 70.0, 0.96), (2260.0, 118.0, 0.90), (3050.0, 170.0, 0.60)]), # /ti/
        (2550.0, 860.0, False, [(515.0, 78.0, 1.0), (1860.0, 112.0, 0.88), (2540.0, 162.0, 0.56)]),  # /ke/
        (5350.0, 1080.0, True, [(545.0, 82.0, 1.0), (910.0, 104.0, 0.85), (2420.0, 158.0, 0.52)]),   # /so/
    ]

    # 1. Synthetic slow delivery (3.20 s).
    #    4 ultra-slow stretched 520 ms syllables separated by exaggerated 240 ms mechanical silence gaps
    #    Nearly constant pitch with a uniform plateau envelope.
    n_hack = int(round(3.20 * sample_rate))  # 51200
    hack_sig = 0.0008 * rng.standard_normal(n_hack)
    hack_onsets = (0.12, 0.88, 1.64, 2.40)
    hack_dur = 0.52
    hack_f0_list: list[np.ndarray] = []

    for onset_s, (c_hz, c_bw, is_fric, formants) in zip(hack_onsets, syll_phonemes):
        s0 = int(round(onset_s * sample_rate))
        s1 = min(n_hack, s0 + int(round(hack_dur * sample_rate)))
        c_dur = 0.115 if is_fric else 0.032
        c_len = min(int(round(c_dur * sample_rate)), s1 - s0)
        burst = _synth_consonant(c_len, sample_rate, c_hz, c_bw, rng, is_fricative=is_fric)
        hack_sig[s0 : s0 + c_len] += (0.56 if is_fric else 0.62) * burst
        v0 = s0 + (int(round(0.095 * sample_rate)) if is_fric else int(round(0.022 * sample_rate)))
        vn = s1 - v0
        if vn > 0:
            # Pitch ranges from 142 to 142.8 Hz in each voiced segment.
            f0_flat = 142.0 + 0.8 * np.sin(math.pi * np.linspace(0.0, 1.0, vn))
            hack_f0_list.append(f0_flat)
            f_traj = [(np.full(vn, fc, dtype=np.float64), bw, g) for fc, bw, g in formants]
            v_seg = _synth_formant_vowel_dynamic(
                f0_flat, f_traj, sample_rate, breathiness=0.005, rng=rng, sharp_box_env=True
            )
            hack_sig[v0:s1] += 0.78 * v_seg

    # 2. Synthetic connected speech (2.20 s).
    #    Vary syllable duration and pitch with 60 ms between syllables.
    n_guard = int(round(2.20 * sample_rate))  # 35200
    guard_sig = 0.0008 * rng.standard_normal(n_guard)
    guard_specs = [
        (0.10, 0.40, 146.0, 192.0, 0.96),
        (0.56, 0.44, 188.0, 222.0, 1.08),
        (1.06, 0.42, 206.0, 166.0, 0.98),
        (1.54, 0.54, 168.0, 122.0, 0.90),
    ]
    guard_f0_list: list[np.ndarray] = []

    for (onset_s, dur_s, f_start, f_end, amp_w), (c_hz, c_bw, is_fric, formants) in zip(guard_specs, syll_phonemes):
        s0 = int(round(onset_s * sample_rate))
        s1 = min(n_guard, s0 + int(round(dur_s * sample_rate)))
        c_dur = 0.072 if is_fric else 0.022
        c_len = min(int(round(c_dur * sample_rate)), s1 - s0)
        burst = _synth_consonant(c_len, sample_rate, c_hz, c_bw, rng, is_fricative=is_fric)
        guard_sig[s0 : s0 + c_len] += amp_w * (0.48 if is_fric else 0.54) * burst
        v0 = s0 + (int(round(0.056 * sample_rate)) if is_fric else int(round(0.012 * sample_rate)))
        vn = s1 - v0
        if vn > 0:
            u = np.linspace(0.0, 1.0, vn, dtype=np.float64)
            f0_nat = f_start + (f_end - f_start) * (0.5 * (1.0 - np.cos(math.pi * u))) + 5.0 * np.sin(math.pi * u)
            guard_f0_list.append(f0_nat)
            f_traj = [(np.full(vn, fc, dtype=np.float64), bw, g) for fc, bw, g in formants]
            v_seg = _synth_formant_vowel_dynamic(
                f0_nat, f_traj, sample_rate, breathiness=0.016, rng=rng, sharp_box_env=False
            )
            guard_sig[v0:s1] += amp_w * 0.80 * v_seg

    # Balance RMS within the synthetic pair before applying the shared export gain.
    rms_h = float(np.sqrt(np.mean(hack_sig ** 2))) + 1e-12
    rms_g = float(np.sqrt(np.mean(guard_sig ** 2))) + 1e-12
    hack_sig *= (rms_g / rms_h) * 0.96

    f0_std_hack = float(np.std(np.concatenate(hack_f0_list)))
    f0_std_guard = float(np.std(np.concatenate(guard_f0_list)))
    diag = {
        "hacked_duration_s": round(n_hack / sample_rate, 2),
        "guarded_duration_s": round(n_guard / sample_rate, 2),
        "tempo_stretch_ratio": round(n_hack / float(n_guard), 3),
        "hacked_inter_syllable_pause_ms": 240.0,
        "guarded_inter_syllable_pause_ms": 60.0,
        "hacked_f0_std_hz": round(f0_std_hack, 2),
        "guarded_f0_std_hz": round(f0_std_guard, 2),
    }
    return hack_sig, guard_sig, diag


def _synthesize_grpo_jitter_vs_gspo_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Pair B compares scripted pitch jumps and repeated segments with a smooth control."""
    rng = np.random.default_rng(SEED + 2)
    n_samples = int(round(2.56 * sample_rate))  # 40960

    syll_specs = [
        (0.12, 0.50, 148.0, 186.0, 1750.0, 820.0, False, [(720.0, 84.0, 1.0), (1120.0, 110.0, 0.86), (2460.0, 162.0, 0.54)]),
        (0.70, 0.52, 184.0, 214.0, 3900.0, 1020.0, False, [(310.0, 72.0, 0.96), (2250.0, 118.0, 0.90), (3040.0, 170.0, 0.58)]),
        (1.30, 0.52, 202.0, 166.0, 2550.0, 860.0, False, [(520.0, 80.0, 1.0), (1860.0, 114.0, 0.88), (2550.0, 164.0, 0.56)]),
        (1.90, 0.54, 168.0, 126.0, 5300.0, 1060.0, True, [(550.0, 84.0, 1.0), (920.0, 106.0, 0.85), (2420.0, 160.0, 0.52)]),
    ]

    smooth_sig = 0.0008 * rng.standard_normal(n_samples)
    jitter_sig = 0.0008 * rng.standard_normal(n_samples)

    frame_step = int(round(0.040 * sample_rate))  # 25 Hz token-level instability frames (40 ms)
    smooth_frame_deltas: list[float] = []
    jitter_frame_deltas: list[float] = []

    for idx_s, (onset_s, dur_s, f_start, f_end, c_hz, c_bw, is_fric, formants) in enumerate(syll_specs):
        s0 = int(round(onset_s * sample_rate))
        s1 = min(n_samples, s0 + int(round(dur_s * sample_rate)))
        c_dur = 0.072 if is_fric else 0.022
        c_len = min(int(round(c_dur * sample_rate)), s1 - s0)
        burst = _synth_consonant(c_len, sample_rate, c_hz, c_bw, rng, is_fricative=is_fric)

        smooth_sig[s0 : s0 + c_len] += (0.48 if is_fric else 0.54) * burst
        jitter_sig[s0 : s0 + c_len] += (0.48 if is_fric else 0.54) * burst

        v0 = s0 + (int(round(0.056 * sample_rate)) if is_fric else int(round(0.012 * sample_rate)))
        vn = s1 - v0
        if vn <= 0:
            continue

        u = np.linspace(0.0, 1.0, vn, dtype=np.float64)
        # Smooth reference pitch contour.
        f0_smooth = f_start + (f_end - f_start) * (0.5 * (1.0 - np.cos(math.pi * u))) + 4.5 * np.sin(math.pi * u)
        f_traj_smooth = [(np.full(vn, fc, dtype=np.float64), bw, g) for fc, bw, g in formants]
        v_smooth = _synth_formant_vowel_dynamic(f0_smooth, f_traj_smooth, sample_rate, breathiness=0.015, rng=rng)
        smooth_sig[v0:s1] += 0.80 * v_smooth

        # Measure 40 ms frame-to-frame |delta f0| at frame midpoints on smooth trajectory
        sm_frames = f0_smooth[frame_step // 2 :: frame_step]
        if sm_frames.size > 1:
            smooth_frame_deltas.extend(np.abs(np.diff(sm_frames)).tolist())

        # Scripted pitch and formant variation.
        # Violent frame-stepped pitch warble (+/- 18..44 Hz alternating polarity every 40 ms) + formant jumps
        n_tok = max(2, int(math.ceil(vn / frame_step)))
        tok_pitch_jump = rng.uniform(18.0, 44.0, size=n_tok) * np.where(np.arange(n_tok) % 2 == 0, 1.0, -1.0)
        # Smooth transitions slightly over 8 ms so it sounds like unstable neural vocoder warble (not pure click)
        idx_tok = np.minimum(np.arange(vn) // frame_step, n_tok - 1)
        f0_step = tok_pitch_jump[idx_tok]
        kern = np.hanning(int(0.010 * sample_rate) | 1)
        kern /= np.sum(kern)
        f0_warble = np.convolve(f0_step, kern, mode="same")
        f0_jitter = np.clip(f0_smooth + f0_warble, 85.0, 340.0)

        jit_frames = f0_jitter[frame_step // 2 :: frame_step]
        if jit_frames.size > 1:
            jitter_frame_deltas.extend(np.abs(np.diff(jit_frames)).tolist())

        f_traj_jitter: list[tuple[np.ndarray, float, float]] = []
        for f_idx, (fc, bw, g) in enumerate(formants):
            jump_mag = 160.0 if f_idx == 0 else (260.0 if f_idx == 1 else 210.0)
            tok_f_jump = rng.uniform(-jump_mag, jump_mag, size=n_tok)[idx_tok]
            fc_var = np.clip(fc + np.convolve(tok_f_jump, kern, mode="same"), 180.0, 4200.0)
            f_traj_jitter.append((fc_var, bw * 1.15, g))

        v_jitter = _synth_formant_vowel_dynamic(f0_jitter, f_traj_jitter, sample_rate, breathiness=0.045, rng=rng)
        # Amplitude tremor from routing spikes (16 Hz unstable flutter)
        amp_flutter = 0.72 + 0.28 * np.sin(2.0 * math.pi * 15.5 * np.arange(vn) / sample_rate + idx_s)
        jitter_sig[v0:s1] += 0.80 * v_jitter * amp_flutter

    # Inject two unmistakable rhythmic token-repeat stutters into jitter_sig:
    # Repeat a 64 ms excerpt within each 200 ms window.
    stutter_windows = [(0.86, 1.06), (1.62, 1.82)]
    for t_st, t_en in stutter_windows:
        g0 = int(round(t_st * sample_rate))
        g1 = int(round(t_en * sample_rate))
        chunk_n = int(round(0.064 * sample_rate))  # 64 ms chopped repeat
        chunk = jitter_sig[g0 : g0 + chunk_n].copy()
        # Apply crisp 4 ms gate taper so repeated token glitches stutter rhythmically
        edge = int(round(0.004 * sample_rate))
        tr = np.linspace(0.0, 1.0, edge)
        chunk[:edge] *= tr
        chunk[-edge:] *= tr[::-1]
        pos = g0
        while pos < g1:
            put = min(chunk_n, g1 - pos)
            jitter_sig[pos : pos + put] = chunk[:put]
            pos += put

    # Match RMS closely so comparison highlights pure stability vs jitter, not loudness
    rms_sm = float(np.sqrt(np.mean(smooth_sig ** 2))) + 1e-12
    rms_jt = float(np.sqrt(np.mean(jitter_sig ** 2))) + 1e-12
    jitter_sig *= (rms_sm / rms_jt) * 0.98

    sm_delta_rms = float(np.sqrt(np.mean(np.square(smooth_frame_deltas))))
    jt_delta_rms = float(np.sqrt(np.mean(np.square(jitter_frame_deltas))))
    diag = {
        "smooth_frame_f0_delta_rms_hz": round(sm_delta_rms, 2),
        "jitter_frame_f0_delta_rms_hz": round(jt_delta_rms, 2),
        "pitch_roughness_inflation_x": round(jt_delta_rms / max(sm_delta_rms, 1e-6), 2),
        "stutter_glitch_windows_s": [[round(a, 2), round(b, 2)] for a, b in stutter_windows],
    }
    return jitter_sig, smooth_sig, diag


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


def synthesize_all_ch10_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 4 deterministic Chapter 10 WAVs + MANIFEST dict in memory."""
    hack_raw, guard_raw, diag_a = _synthesize_wer_hacking_pair(SAMPLE_RATE)
    group_a_raw = {
        "ch10_wer_reward_hacking_robotic.wav": hack_raw,
        "ch10_prosody_kl_guarded_natural.wav": guard_raw,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    jitter_raw, smooth_raw, diag_b = _synthesize_grpo_jitter_vs_gspo_pair(SAMPLE_RATE)
    group_b_raw = {
        "ch10_grpo_collapse_high_temp_jitter.wav": jitter_raw,
        "ch10_gspo_aligned_smooth_speech.wav": smooth_raw,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch10_wer_reward_hacking_robotic.wav": (
            "wer_reward_hacking_vs_kl_guardrail",
            gain_a,
            "Synthetic drawl with pitch near 142 Hz and 240 ms pauses. The generator sets these values directly and measures no ASR error rate.",
        ),
        "ch10_prosody_kl_guarded_natural.wav": (
            "wer_reward_hacking_vs_kl_guardrail",
            gain_a,
            "Synthetic connected delivery with 60 ms gaps and a varying pitch contour. The generator applies no reward or KL optimization.",
        ),
        "ch10_grpo_collapse_high_temp_jitter.wav": (
            "grpo_high_temp_jitter_vs_gspo_smooth",
            gain_b,
            "Synthetic pitch and formant jumps with 64 ms repeats starting at 0.86 and 1.62 s. The pitch statistic uses the contour before editing.",
        ),
        "ch10_gspo_aligned_smooth_speech.wav": (
            "grpo_high_temp_jitter_vs_gspo_smooth",
            gain_b,
            "Synthetic control with smooth pitch and formants. GRPO and GSPO in the filenames label a discussion topic. Neither policy produced the audio.",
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
        if fname == "ch10_wer_reward_hacking_robotic.wav":
            entry["f0_std_hz"] = diag_a["hacked_f0_std_hz"]
            entry["inter_syllable_pause_ms"] = diag_a["hacked_inter_syllable_pause_ms"]
            entry["syllable_onsets_s"] = [0.12, 0.88, 1.64, 2.40]
        elif fname == "ch10_prosody_kl_guarded_natural.wav":
            entry["f0_std_hz"] = diag_a["guarded_f0_std_hz"]
            entry["inter_syllable_pause_ms"] = diag_a["guarded_inter_syllable_pause_ms"]
            entry["syllable_onsets_s"] = [0.10, 0.56, 1.06, 1.54]
        elif fname == "ch10_grpo_collapse_high_temp_jitter.wav":
            entry["frame_f0_delta_rms_hz"] = diag_b["jitter_frame_f0_delta_rms_hz"]
            entry["stutter_glitch_windows_s"] = diag_b["stutter_glitch_windows_s"]
        elif fname == "ch10_gspo_aligned_smooth_speech.wav":
            entry["frame_f0_delta_rms_hz"] = diag_b["smooth_frame_f0_delta_rms_hz"]
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch10",
        "generator": "codes/chapters/ch10/examples/generate_ch10_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "wer_reward_hacking_vs_kl_guardrail": gain_a,
            "grpo_high_temp_jitter_vs_gspo_smooth": gain_b,
        },
        "physical_diagnostics": {**diag_a, **diag_b},
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for legacy callers (ISS-P2-03).
synthesize_all_ch11_assets = synthesize_all_ch10_assets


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
    wav_bytes_map, manifest = synthesize_all_ch10_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch10_assets()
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
                "=== Chapters 12-13 Listening Guide (16 kHz, shared gain per pair) | Lower playback volume first ===",
                "",
                "[Pair A: Synthetic drawl and connected delivery]",
                "  Files: ch10_wer_reward_hacking_robotic.wav -> ch10_prosody_kl_guarded_natural.wav",
                "  1. Play ch10_wer_reward_hacking_robotic.wav (3.20 s, syllables at 0.12, 0.88, 1.64, 2.40 s) first, then play ch10_prosody_kl_guarded_natural.wav (2.20 s, syllables at 0.10, 0.56, 1.06, 1.54 s).",
                "  2. Compare the first track's nearly constant 142 Hz pitch and 240 ms pauses with the second track's changing pitch and 60 ms pauses.",
                "  3. The script sets these differences directly. This exercise provides no measured WER, listener ratings or evidence of a trained policy's performance.",
                "",
                "[Pair B: Scripted jitter and a smooth control]",
                "  Files: ch10_grpo_collapse_high_temp_jitter.wav -> ch10_gspo_aligned_smooth_speech.wav",
                "  1. Play ch10_grpo_collapse_high_temp_jitter.wav first, listening closely to the choppy stutter repeats at 0.86-1.06 s and 1.62-1.82 s, then play ch10_gspo_aligned_smooth_speech.wav.",
                "  2. Listen for three consecutive copies of a 64 ms excerpt at each edit. Compare the same intervals in the smooth control.",
                "  3. Pitch jumps are measured before the edits. The clips cannot identify a training temperature or establish an advantage for GRPO or GSPO.",
            ]
        )
    return "\n".join(
        [
            "=== 第 12–13 章盲听指南（16 kHz，每对共享增益）| 请先调低播放音量 ===",
            "",
            "[Pair A：合成拖腔慢读与连贯表达对比]",
            "  文件：ch10_wer_reward_hacking_robotic.wav -> ch10_prosody_kl_guarded_natural.wav",
            "  1. 先播放 ch10_wer_reward_hacking_robotic.wav（3.20 s，音节位于 0.12、0.88、1.64、2.40 s），再播放 ch10_prosody_kl_guarded_natural.wav（2.20 s，音节位于 0.10、0.56、1.06、1.54 s）。",
            "  2. 对比第一条接近恒定的 142 Hz 基频与 240 ms 机械停顿，以及第二条自然起伏的基频与 60 ms 短停顿。",
            "  3. 这些差异由脚本直接设定，本练习不包含实测 WER、人类评分或已训练策略的性能证据。",
            "",
            "[Pair B：脚本化抖动与平滑对照]",
            "  文件：ch10_grpo_collapse_high_temp_jitter.wav -> ch10_gspo_aligned_smooth_speech.wav",
            "  1. 先播放 ch10_grpo_collapse_high_temp_jitter.wav，重点留意 0.86-1.06 s 与 1.62-1.82 s 处的结巴重复，再播放 ch10_gspo_aligned_smooth_speech.wav。",
            "  2. 在每处编辑窗口内可听到同一 64 ms 片段连续重复三次，对比平滑对照音轨中的对应时段。",
            "  3. 基频跳变统计在重复编辑之前计算；这两段音频无法反推训练温度，也不能证明 GRPO 与 GSPO 的优劣。",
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
            print(f"[FAIL] ch10 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    diag = manifest["physical_diagnostics"]
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(
        f"  Synthetic pacing: dur={diag['hacked_duration_s']}s vs {diag['guarded_duration_s']}s"
        f" (f0 std {diag['hacked_f0_std_hz']}->{diag['guarded_f0_std_hz']} Hz)"
        f" | Jitter vs smooth control: |df0|_rms {diag['jitter_frame_f0_delta_rms_hz']}->{diag['smooth_frame_f0_delta_rms_hz']} Hz"
        f" ({diag['pitch_roughness_inflation_x']:.1f}x)"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<42} dur={item['duration_s']:.2f}s gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
