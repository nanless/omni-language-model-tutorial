"""Generate 10 deterministic Chapter 11 STEREO (Ch0=User, Ch1=System) audio
demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio
    .venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --check
    .venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --guide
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
from codes.chapters.ch11.core.vad_eot_hangover import nlms_aec_cancel

SAMPLE_RATE = 16000
DURATION_S = 3.20
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 51200 samples per channel
SEED = 202609

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch11_01_smooth_trp_200ms.wav",
    "ch11_02_sluggish_vad_1200ms.wav",
    "ch11_03_hesitation_premature_cutoff.wav",
    "ch11_04_hesitation_eot_hold.wav",
    "ch11_05_backchannel_through_dual.wav",
    "ch11_06_backchannel_false_halt.wav",
    "ch11_07_true_bargein_yield.wav",
    "ch11_08_echo_self_interrupt_loop.wav",
    "ch11_09_aec_clean_bargein.wav",
    "ch11_10_personaplex_440hz_prefill.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synth_voice_track(
    n_samples: int,
    sample_rate: int,
    *,
    f0_base: float,
    formant_scale: float,
    syllables: list[tuple[float, float, list[tuple[float, float]], float]],
    seed_offset: int,
    pitch_contour: str = "falling",
) -> np.ndarray:
    """Deterministic formant speech-like synthesizer with controllable prosody & amplitude.

    Each syllable tuple is (start_s, end_s, formants, gain).
    """
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(SEED + seed_offset)

    # Global prosodic pitch drift (falling = finality, rising = hesitation/question)
    if pitch_contour == "falling":
        drift = 1.0 + 0.08 * np.cos(np.pi * t / max(t[-1], 1e-6))
    elif pitch_contour == "flat_hesitate":
        drift = 1.0 + 0.02 * np.sin(2.0 * np.pi * 0.8 * t)
    else:
        drift = 1.0 + 0.07 * np.sin(2.0 * np.pi * 1.1 * t)

    f0 = f0_base * drift + 0.05 * f0_base * np.sin(2.0 * np.pi * 2.2 * t + 0.4 * seed_offset)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    max_harm = min(20, int((sample_rate * 0.42) / max(f0_base, 80.0)))

    for start_s, end_s, formants, amp in syllables:
        s0 = max(0, int(round(start_s * sample_rate)))
        s1 = min(n_samples, int(round(end_s * sample_rate)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
        env_t = np.sin(np.pi * u) ** 0.75
        f0_seg = f0[s0:s1]
        ph_seg = phase[s0:s1]

        seg_sig = np.zeros(seg_len, dtype=np.float64)
        for h in range(1, max_harm + 1):
            fh = h * f0_seg
            spec_env = np.zeros(seg_len, dtype=np.float64)
            for fc, bw in formants:
                fc_s = fc * formant_scale
                bw_s = bw * formant_scale
                spec_env += 1.0 / (1.0 + ((fh - fc_s) / bw_s) ** 2)
            seg_sig += (spec_env / (h ** 0.78)) * np.sin(h * ph_seg)

        burst_n = min(int(0.018 * sample_rate), seg_len)
        white = rng.standard_normal(burst_n)
        hp = np.diff(white, prepend=white[0])
        seg_sig[:burst_n] += 0.10 * hp * np.hanning(burst_n)

        seg_peak = float(np.max(np.abs(seg_sig))) + 1e-12
        sig[s0:s1] += amp * (seg_sig / seg_peak) * env_t

    return sig


def _encode_stereo_pcm16_wav_bytes(
    ch0_user: np.ndarray,
    ch1_sys: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Interleave stereo [Ch0=User, Ch1=System] as 16-bit PCM WAV bytes."""
    left = np.clip(ch0_user, -1.0, 1.0)
    right = np.clip(ch1_sys, -1.0, 1.0)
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


def synthesize_all_ch11_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 10 deterministic stereo (Ch0=User, Ch1=System) WAVs + MANIFEST."""
    rng = np.random.default_rng(SEED)
    t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE

    v_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    v_i = [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)]
    v_u = [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)]
    v_e = [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)]
    v_o = [(570.0, 85.0), (840.0, 105.0), (2410.0, 175.0)]

    # User voice: lower baritone f0=125 Hz, formant_scale=0.95 (Left / Ch0)
    # System voice: brighter soprano f0=225 Hz, formant_scale=1.22 (Right / Ch1)
    def usr(syls, seed_off, contour="falling"):
        return _synth_voice_track(
            N_SAMPLES, SAMPLE_RATE, f0_base=125.0, formant_scale=0.95,
            syllables=syls, seed_offset=seed_off, pitch_contour=contour,
        )

    def sys_v(syls, seed_off, contour="falling"):
        return _synth_voice_track(
            N_SAMPLES, SAMPLE_RATE, f0_base=225.0, formant_scale=1.22,
            syllables=syls, seed_offset=seed_off, pitch_contour=contour,
        )

    # --- Group A: Turn-Taking, Endpointing & PersonaPlex 440 Hz Prefill (5 files) ---
    # 01: Smooth human-like 200 ms TRP gap (User [0.10, 1.35], Sys [1.55, 3.00])
    u01 = usr([(0.10, 0.48, v_a, 0.80), (0.52, 0.90, v_e, 0.80), (0.94, 1.35, v_o, 0.78)], 11, "falling")
    s01 = sys_v([(1.55, 1.98, v_i, 0.80), (2.04, 2.50, v_a, 0.80), (2.56, 3.00, v_u, 0.78)], 12, "falling")

    # 02: Sluggish 1200 ms acoustic VAD silence timeout (User [0.10, 1.35], Sys [2.55, 3.12])
    u02 = u01.copy()
    s02 = sys_v([(2.55, 2.82, v_i, 0.80), (2.85, 3.12, v_a, 0.78)], 14, "falling")

    # 03: Hesitation pause premature cutoff (User pauses 450 ms [0.90, 1.35]; naive VAD hijacks at 1.20 s)
    u_hes = usr(
        [(0.10, 0.46, v_a, 0.80), (0.50, 0.90, v_e, 0.78), (1.35, 1.80, v_o, 0.82), (1.85, 2.30, v_u, 0.80)],
        15, "flat_hesitate",
    )
    s03 = sys_v([(1.20, 1.62, v_i, 0.80), (1.66, 2.08, v_a, 0.78)], 16, "falling")

    # 04: Semantic/prosodic EOT hold rescue (same User hesitation; System holds WAIT and replies at 2.50 s)
    u04 = u_hes.copy()
    s04 = sys_v([(2.50, 2.80, v_i, 0.80), (2.84, 3.12, v_e, 0.78)], 18, "falling")

    # 10: PersonaPlex 440 Hz pure-sine sentinel on Ch0 during voice+text prefill, then live duplex
    u10 = np.zeros(N_SAMPLES, dtype=np.float64)
    p_end = int(1.50 * SAMPLE_RATE)
    env_440 = np.ones(p_end, dtype=np.float64)
    fade = int(0.015 * SAMPLE_RATE)
    env_440[:fade] = np.linspace(0.0, 1.0, fade)
    env_440[-fade:] = np.linspace(1.0, 0.0, fade)
    u10[:p_end] = 0.42 * np.sin(2.0 * np.pi * 440.0 * t[:p_end]) * env_440
    # Live user turn after prefill delimiter [1.65, 2.45] s
    u10 += usr([(1.65, 2.02, v_a, 0.80), (2.06, 2.45, v_o, 0.78)], 20, "falling")
    # Ch1: [0.05, 1.05] voice prompt conditioning timbre; [1.10, 1.50] silence during text role prompt;
    #      [2.52, 3.12] live PersonaPlex reply (70 ms smooth turn gap!)
    s10 = sys_v(
        [(0.08, 0.52, v_e, 0.76), (0.58, 1.04, v_i, 0.76), (2.52, 2.82, v_a, 0.80), (2.86, 3.12, v_o, 0.78)],
        21, "falling",
    )

    group_a_raw = {
        "ch11_01_smooth_trp_200ms.wav": (u01, s01),
        "ch11_02_sluggish_vad_1200ms.wav": (u02, s02),
        "ch11_03_hesitation_premature_cutoff.wav": (u_hes, s03),
        "ch11_04_hesitation_eot_hold.wav": (u04, s04),
        "ch11_10_personaplex_440hz_prefill.wav": (u10, s10),
    }
    peak_a = max(
        max(float(np.max(np.abs(u))), float(np.max(np.abs(s))))
        for u, s in group_a_raw.values()
    )
    gain_a = round(0.85 / max(peak_a, 1e-12), 6)
    group_a = {k: (u * gain_a, s * gain_a) for k, (u, s) in group_a_raw.items()}

    # --- Group B: Overlap, Backchannel, Barge-In & Echo/AEC Diagnostics (5 files) ---
    # 05: Non-interrupting user backchannel ("uh-huh" [1.10, 1.42] s) while System stays fluent
    s05 = sys_v(
        [
            (0.15, 0.62, v_e, 0.80),
            (0.68, 1.18, v_a, 0.80),
            (1.22, 1.72, v_i, 0.80),
            (1.78, 2.30, v_o, 0.80),
            (2.36, 2.95, v_u, 0.78),
        ],
        22, "falling",
    )
    u05 = usr([(1.10, 1.42, v_o, 0.56)], 23, "flat_hesitate")  # gentle short backchannel

    # 06: Naive VAD false halt on same user backchannel (System abruptly cut at 1.18 s, awkward restart 2.15 s)
    u06 = u05.copy()
    s06 = sys_v(
        [
            (0.15, 0.62, v_e, 0.80),
            (0.68, 1.18, v_a, 0.80),
            # Abrupt false halt across [1.18, 2.15] s
            (2.15, 2.58, v_i, 0.78),
            (2.64, 3.05, v_o, 0.76),
        ],
        24, "falling",
    )

    # 07: True floor-seizing barge-in (System yields within 150 ms of 1.30 s interrupt and answers new intent)
    s07 = sys_v(
        [
            (0.10, 0.60, v_a, 0.80),
            (0.66, 1.18, v_e, 0.80),
            (1.22, 1.45, v_i, 0.65),  # fades/yields promptly at 1.45 s
            (2.65, 3.12, v_o, 0.80),  # answers new user intent
        ],
        25, "falling",
    )
    u07 = usr(
        [(1.30, 1.66, v_a, 0.86), (1.70, 2.08, v_i, 0.86), (2.12, 2.45, v_e, 0.84)],
        26, "falling",
    )

    # 08 & 09: Acoustic echo self-interruption loop vs NLMS AEC cleaned barge-in
    # System speaks continuously [0.10, 1.80] s (in 08, echo causes stutter gaps; in 09, smooth until 1.65 s barge-in)
    s08 = sys_v(
        [
            (0.10, 0.42, v_e, 0.80),  # self-interrupted at 0.42 s
            (0.82, 1.16, v_a, 0.80),  # retries, self-interrupted again at 1.16 s
            (1.56, 1.90, v_i, 0.80),  # retries, self-interrupted again at 1.90 s
            (2.32, 2.70, v_o, 0.78),
        ],
        27, "falling",
    )
    h_room = np.zeros(48, dtype=np.float64)
    h_room[18] = 0.40
    h_room[25] = -0.14
    h_room[33] = 0.07
    u08_echo = np.convolve(s08, h_room)[:N_SAMPLES] + 0.002 * rng.standard_normal(N_SAMPLES)

    # 09: Continuous far-end system speech [0.10, 1.80] s + genuine user barge-in [1.65, 2.55] s
    #     System yields at 1.80 s and replies cleanly at [2.72, 3.12] s
    s09 = sys_v(
        [
            (0.10, 0.62, v_e, 0.80),
            (0.68, 1.22, v_a, 0.80),
            (1.28, 1.80, v_i, 0.78),
            (2.72, 3.12, v_u, 0.80),
        ],
        28, "falling",
    )
    u09_near = usr([(1.65, 2.08, v_a, 0.84), (2.12, 2.55, v_o, 0.82)], 29, "falling")
    u09_mic_raw = np.convolve(s09, h_room)[:N_SAMPLES] + u09_near + 0.002 * rng.standard_normal(N_SAMPLES)
    aec_run = nlms_aec_cancel(u09_mic_raw, s09, filter_len=48, mu=0.58, eps=1e-4)
    u09_cleaned = aec_run["residual"]

    # Measure ERLE on echo-only steady region [0.45, 1.55] s
    c0, c1 = int(0.45 * SAMPLE_RATE), int(1.55 * SAMPLE_RATE)
    aec_erle_db = round(
        10.0 * math.log10(
            (float(np.mean(u09_mic_raw[c0:c1] ** 2)) + 1e-18)
            / (float(np.mean(u09_cleaned[c0:c1] ** 2)) + 1e-18)
        ),
        2,
    )

    group_b_raw = {
        "ch11_05_backchannel_through_dual.wav": (u05, s05),
        "ch11_06_backchannel_false_halt.wav": (u06, s06),
        "ch11_07_true_bargein_yield.wav": (u07, s07),
        "ch11_08_echo_self_interrupt_loop.wav": (u08_echo, s08),
        "ch11_09_aec_clean_bargein.wav": (u09_cleaned, s09),
    }
    peak_b = max(
        max(float(np.max(np.abs(u))), float(np.max(np.abs(s))))
        for u, s in group_b_raw.values()
    )
    gain_b = round(0.85 / max(peak_b, 1e-12), 6)
    group_b = {k: (u * gain_b, s * gain_b) for k, (u, s) in group_b_raw.items()}

    all_stereo = {**group_a, **group_b}
    meta_desc = {
        "ch11_01_smooth_trp_200ms.wav": (
            "turn_taking_eot", gain_a,
            "Stereo Ch0=User [0.10-1.35s], Ch1=System [1.55-3.00s]: crisp 200 ms human-like TRP turn handoff",
        ),
        "ch11_02_sluggish_vad_1200ms.wav": (
            "turn_taking_eot", gain_a,
            "Stereo Ch0=User [0.10-1.35s], Ch1=System [2.55-3.12s]: awkward 1200 ms fixed acoustic VAD dead air",
        ),
        "ch11_03_hesitation_premature_cutoff.wav": (
            "turn_taking_eot", gain_a,
            "Stereo Ch0=User mid-turn 450 ms hesitation [0.90-1.35s]; Ch1=System prematurely hijacks floor at 1.20s",
        ),
        "ch11_04_hesitation_eot_hold.wav": (
            "turn_taking_eot", gain_a,
            "Stereo Ch0=User mid-turn hesitation [0.90-1.35s]; Ch1=System holds WAIT and replies smoothly at 2.50s",
        ),
        "ch11_05_backchannel_through_dual.wav": (
            "overlap_bargein_aec", gain_b,
            "Stereo Ch1=System fluent [0.15-2.95s]; Ch0=User gentle 320 ms backchannel [1.10-1.42s] in DUAL state",
        ),
        "ch11_06_backchannel_false_halt.wav": (
            "overlap_bargein_aec", gain_b,
            "Stereo Ch0=User gentle backchannel [1.10-1.42s]; naive VAD falsely halts Ch1=System across [1.18-2.15s]",
        ),
        "ch11_07_true_bargein_yield.wav": (
            "overlap_bargein_aec", gain_b,
            "Stereo Ch0=User decisive barge-in [1.30-2.45s]; Ch1=System yields within 150 ms (1.45s) and answers at 2.65s",
        ),
        "ch11_08_echo_self_interrupt_loop.wav": (
            "overlap_bargein_aec", gain_b,
            "Stereo no-AEC failure: Ch1=System leaks (-8 dB delayed echo) onto Ch0=User mic causing self-interrupt stutters",
        ),
        "ch11_09_aec_clean_bargein.wav": (
            "overlap_bargein_aec", gain_b,
            f"Stereo NLMS-AEC cleaned Ch0 (ERLE={aec_erle_db} dB): echo suppressed so genuine 1.65s barge-in yields cleanly",
        ),
        "ch11_10_personaplex_440hz_prefill.wav": (
            "turn_taking_eot", gain_a,
            "Stereo PersonaPlex prefill: Ch0=440 Hz sentinel [0.00-1.50s] during Ch1 voice/role prompt, then 70 ms live handoff",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        u_ch, s_ch = all_stereo[fname]
        raw_bytes = _encode_stereo_pcm16_wav_bytes(u_ch, s_ch, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        u_rms, u_peak = _channel_stats(u_ch)
        s_rms, s_peak = _channel_stats(s_ch)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 2,
            "channel_layout": "Ch0=User, Ch1=System",
            "sample_width_bytes": 2,
            "n_frames": int(u_ch.size),
            "duration_s": round(u_ch.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "ch0_user_rms_dbfs": u_rms,
            "ch0_user_peak_dbfs": u_peak,
            "ch1_sys_rms_dbfs": s_rms,
            "ch1_sys_peak_dbfs": s_peak,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        if fname == "ch11_09_aec_clean_bargein.wav":
            entry["nlms_erle_db"] = aec_erle_db
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch11",
        "generator": "codes/chapters/ch11/examples/generate_ch11_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "channel_layout": "Ch0=User, Ch1=System",
        "shared_group_gains": {
            "turn_taking_eot": gain_a,
            "overlap_bargein_aec": gain_b,
        },
        "aec_diagnostics": {
            "nlms_erle_db": aec_erle_db,
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for legacy callers (ISS-P2-03).
synthesize_all_ch09_assets = synthesize_all_ch11_assets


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
    wav_bytes_map, manifest = synthesize_all_ch11_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch11_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return structured blind-listening guides & timestamps for all 10 Chapter 11 stereo WAVs."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    # EXPECTED_WAVS follows the listening order and also defines the asset contract.
    clips = EXPECTED_WAVS
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 11 Blind-Listening Guide (Stereo: Left Ch0=User 125 Hz, Right Ch1=System 225 Hz, 16 kHz) ===",
                "  Tip: Use headphones so Left ear tracks User (low voice) and Right ear tracks System (bright voice).",
                "",
                "[Pair 1: Human 200 ms TRP vs. Sluggish 1200 ms Fixed VAD]",
                f"  Files: {clips[0]} -> {clips[1]}",
                f"  1. In both clips User finishes at 1.35 s; in {clips[0]} System enters right at 1.55 s (+200 ms crisp handoff), whereas in {clips[1]} System stalls in awkward dead air until 2.55 s (+1200 ms).",
                "  2. Notice how 200 ms feels effortless and conversational while 1200 ms feels broken or disconnected.",
                "  3. Achieving 200 ms requires anticipatory turn planning or eager EOT because reactive planning exceeds 600 ms (Ch 11 §11.1.1, E11-01).",
                "",
                "[Pair 2: Mid-Turn Hesitation Premature Cutoff vs. Semantic EOT WAIT Hold]",
                f"  Files: {clips[2]} -> {clips[3]}",
                f"  1. User pauses mid-sentence across 0.90-1.35 s (450 ms hesitation) before resuming 1.35-2.30 s; watch 1.20 s in {clips[2]} where naive VAD hijacks the floor right on top of the user.",
                f"  2. Contrast {clips[3]}: System holds quietly in the WAIT state through 0.90-1.35 s and enters cleanly at 2.50 s (+200 ms after true completion).",
                "  3. Semantic+prosodic EOT (Eq. 11-7) breaks the acoustic hangover dilemma where short timers cut off hesitations and long timers add dead air (Ch 11 §11.2.2, E11-03/05).",
                "",
                "[Pair 3: Backchannel-Through (DUAL) vs. False Halt vs. True Barge-In Yield]",
                f"  Files: {clips[4]} -> {clips[5]} -> {clips[6]}",
                f"  1. At 1.10-1.42 s User adds a gentle 'uh-huh' backchannel (Left): {clips[4]} keeps System speaking fluently across 0.15-2.95 s (DUAL), whereas {clips[5]} shows naive VAD abruptly cutting System at 1.18 s with a jarring 1 s silence until 2.15 s.",
                f"  2. Now play {clips[6]}: at 1.30 s User launches a loud multi-syllable barge-in (1.30-2.45 s), and System yields within 150 ms (1.45 s) before answering the new intent at 2.65 s.",
                "  3. Distinguishing backchannels from barge-ins via duration/onset/lexical score (Eq. 11-5) is the core divide between true full-duplex and raw-VAD half-duplex (Ch 11 §11.1.3, E11-05/06).",
                "",
                "[Pair 4: Acoustic Echo Self-Interruption Loop vs. NLMS AEC Clean Barge-In]",
                f"  Files: {clips[7]} -> {clips[8]}",
                f"  1. In {clips[7]} listen to Left ear (Ch0) during 0.10-1.90 s: System voice leaks directly onto the mic as echo, repeatedly triggering false self-interruptions at 0.42, 1.16, and 1.90 s.",
                f"  2. In {clips[8]} NLMS AEC with Double-Talk weight-freeze erases the echo (>25 dB ERLE across 0.45-1.55 s) so System speaks smoothly until the genuine User barge-in at 1.65 s, yields at 1.80 s, and replies cleanly at 2.72 s.",
                "  3. Without hardware/DSP AEC + DTD freeze, full-duplex speakerphone agents collapse into infinite self-halting loops (Ch 11 §11.2.3, E11-07).",
                "",
                "[Clip 10: PersonaPlex 440 Hz User-Channel Prefill Sentinel]",
                f"  File: {clips[9]}",
                "  1. Across 0.00-1.50 s hear the pure 440 Hz A4 sine sentinel in Left ear (Ch0) while Right ear (Ch1) streams the voice prompt (0.08-1.04 s) and role silence (1.10-1.50 s).",
                "  2. At 1.50 s the 440 Hz sentinel stops, User speaks live (1.65-2.45 s), and PersonaPlex responds at 2.52 s (70 ms smooth turn gap!).",
                "  3. The narrowband 440 Hz tone (spectral flatness ~0, Eq. 11-18) separates prefill from live silence so Moshi-based full-duplex weights do not prematurely speak during prompt injection (Ch 11 §11.3.3, E11-12).",
            ]
        )
    return "\n".join(
        [
            "=== 第 11 章盲听指南（双声道：左声道 Ch0=用户 125 Hz，右声道 Ch1=系统 225 Hz，16 kHz）===",
            "  提示：请佩戴耳机，左耳跟踪用户（低沉男声），右耳跟踪系统（明亮女声）。",
            "",
            "[Pair 1：人类 200 ms TRP 接话对比迟缓的 1200 ms 固定 VAD]",
            f"  文件：{clips[0]} -> {clips[1]}",
            f"  1. 两段中用户均在 1.35 s 结束；在 {clips[0]} 中系统于 1.55 s 准时接话（+200 ms），而在 {clips[1]} 中系统卡顿到 2.55 s（+1200 ms 尴尬冷场）。",
            "  2. 感受 200 ms 切换的流畅自然与 1200 ms 停顿的断裂感。",
            "  3. 达到 200 ms 需要预判式轮次规划或急迫 EOT，因为反应式规划通常超过 600 ms（第 11 章 §11.1.1，E11-01）。",
            "",
            "[Pair 2：句中犹豫抢话打断对比语义 EOT WAIT 保持]",
            f"  文件：{clips[2]} -> {clips[3]}",
            f"  1. 用户在 0.90-1.35 s 停顿犹豫 450 ms 后继续说至 2.30 s；在 {clips[2]} 中注意 1.20 s 处朴素 VAD 直接抢话覆盖用户。",
            f"  2. 对比 {clips[3]}：系统在 0.90-1.35 s 安静保持 WAIT 状态，待真正说完后于 2.50 s（+200 ms）平滑切入。",
            "  3. 语义+韵律 EOT（式 11-7）化解了声学 hangover 定时器的两难：太短会截断犹豫，太长会制造冷场（第 11 章 §11.2.2，E11-03/05）。",
            "",
            "[Pair 3：附和穿透（DUAL）对比误停对比真实打断让出]",
            f"  文件：{clips[4]} -> {clips[5]} -> {clips[6]}",
            f"  1. 在 1.10-1.42 s 用户发出轻柔附和（左耳）：{clips[4]} 保持系统在 0.15-2.95 s 流畅输出（DUAL），而 {clips[5]} 中朴素 VAD 在 1.18 s 骤停并产生约 1 s 静音直至 2.15 s。",
            f"  2. 再播放 {clips[6]}：1.30 s 用户发起响亮多音节打断（1.30-2.45 s），系统在 150 ms 内（1.45 s）让出并在 2.65 s 回应新意图。",
            "  3. 通过持续时间/起音/词法分数区分附和与打断（式 11-5），是真全双工与朴素 VAD 半双工的核心分界（第 11 章 §11.1.3，E11-05/06）。",
            "",
            "[Pair 4：声学回声自打断循环对比 NLMS AEC 干净打断]",
            f"  文件：{clips[7]} -> {clips[8]}",
            f"  1. 在 {clips[7]} 中监听 0.10-1.90 s 左耳（Ch0）：系统语音作为回声泄露进麦克风，在 0.42、1.16、1.90 s 反复触发误自打断。",
            f"  2. 在 {clips[8]} 中 NLMS AEC 配合双讲权重冻结消除回声（0.45-1.55 s ERLE > 25 dB），系统平滑说话至 1.65 s 用户真实打断、1.80 s 让出并于 2.72 s 干净回复。",
            "  3. 缺乏硬件或 DSP AEC 与双讲冻结时，免提全双工代理会陷入死循环自停（第 11 章 §11.2.3，E11-07）。",
            "",
            "[Clip 10：PersonaPlex 440 Hz 用户通道预填充哨兵]",
            f"  文件：{clips[9]}",
            "  1. 在 0.00-1.50 s 左耳（Ch0）播放纯 440 Hz A4 正弦哨兵，同时右耳（Ch1）流式注入音色提示（0.08-1.04 s）与角色静音（1.10-1.50 s）。",
            "  2. 在 1.50 s 哨兵停止，用户于 1.65-2.45 s 实时开口，PersonaPlex 在 2.52 s 响应（70 ms 流畅接话间隙）。",
            "  3. 窄带 440 Hz 哨兵（谱平坦度接近 0，式 11-18）将预填充与真实静音区分开，避免 Moshi 系全双工权重在提示注入阶段提前开口（第 11 章 §11.3.3，E11-12）。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing stereo WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening instructions and timestamps")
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
            print(f"[FAIL] ch11 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} stereo WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} stereo WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(f"  NLMS AEC ERLE (ch11_09): {manifest['aec_diagnostics']['nlms_erle_db']:.2f} dB")
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<40} gain={item['export_gain']:.4f} "
            f"Ch0={item['ch0_user_rms_dbfs']:6.2f} dBFS Ch1={item['ch1_sys_rms_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
