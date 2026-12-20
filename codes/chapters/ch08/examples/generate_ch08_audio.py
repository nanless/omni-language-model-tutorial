"""Generate deterministic Chapter 8 audio demonstrations + MANIFEST.json (zero GPU).

Group A (sam_audio_dual_stem, shared export gain):
    - ch08_chord_target.wav          : Clean harmonic chord progression (target stem)
    - ch08_percussion_residual.wav   : Broadband percussive drum/clap hits (residual stem)
    - ch08_mixture_sum.wav           : Exact linear waveform sum (target + residual)
    - ch08_sam_separated_target.wav  : Blind harmonic-percussive soft-Wiener separated target stem

Group B (av_foley_sync, shared export gain):
    - ch08_av_in_sync.wav            : 2.6 kHz visual-beat clicks + Foley knocks aligned at [0.40, 1.00, 1.60, 2.20] s (0 ms lag)
    - ch08_av_desync_120ms.wav       : Same 2.6 kHz visual-beat clicks with Foley knocks delayed +120 ms (audible double-tap)

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --guide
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

from codes.chapters.ch00.core.math_foundations import istft_1d, stft_1d
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch08.core.av_sync_sam_audio import (
    compute_onset_envelope,
    dual_stem_energy_conservation_audit,
    estimate_av_desync_ms,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202608

VISUAL_IMPACT_TIMES_S = (0.40, 1.00, 1.60, 2.20)
VISUAL_CLICK_FREQ_HZ = 2600.0
DESYNC_SHIFT_MS = 120.0

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch08_chord_target.wav",
    "ch08_percussion_residual.wav",
    "ch08_mixture_sum.wav",
    "ch08_sam_separated_target.wav",
    "ch08_av_in_sync.wav",
    "ch08_av_desync_120ms.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synthesize_chord_target(sample_rate: int = SAMPLE_RATE, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Warm 4-bar sustained harmonic progression (C -> F -> G -> C) at 16 kHz."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    chords = [
        (261.63, 329.63, 392.00),  # C major (C4-E4-G4)
        (261.63, 349.23, 440.00),  # F major (C4-F4-A4)
        (246.94, 293.66, 392.00),  # G major (B3-D4-G4)
        (261.63, 329.63, 523.25),  # C major resolution (C4-E4-C5)
    ]
    seg_len = n_samples // len(chords)
    sig = np.zeros(n_samples, dtype=np.float64)

    for idx, freqs in enumerate(chords):
        s0 = idx * seg_len
        s1 = n_samples if idx == len(chords) - 1 else (idx + 1) * seg_len
        t_loc = np.arange(s1 - s0, dtype=np.float64) / sample_rate
        dur_loc = (s1 - s0) / sample_rate
        # Smooth attack/release envelope avoiding broadband clicks
        att = np.minimum(t_loc / 0.045, 1.0)
        rel = np.minimum((dur_loc - t_loc) / 0.055, 1.0)
        env = 0.5 * (1.0 - np.cos(math.pi * np.clip(att, 0.0, 1.0))) * (
            0.5 * (1.0 - np.cos(math.pi * np.clip(rel, 0.0, 1.0)))
        )
        # Gentle sustain tilt
        env *= 0.85 + 0.15 * np.exp(-t_loc / 0.35)
        seg = np.zeros(s1 - s0, dtype=np.float64)
        for f0 in freqs:
            for h, amp in ((1, 1.0), (2, 0.42), (3, 0.22), (4, 0.11), (5, 0.05)):
                seg += amp * np.sin(2.0 * math.pi * h * f0 * t_loc)
        sig[s0:s1] += env * seg

    sig /= np.max(np.abs(sig)) + 1e-12
    return 0.52 * sig


def _synthesize_percussion_residual(
    sample_rate: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
    seed: int = SEED,
) -> np.ndarray:
    """Crisp broadband percussive snare/hi-hat/shaker groove balanced in RMS against chords."""
    rng = np.random.default_rng(seed)
    sig = np.zeros(n_samples, dtype=np.float64)
    # 16 dense 16th-note percussive hits across 2.56 s (every 160 ms)
    hit_times = tuple(round(0.08 + 0.16 * i, 4) for i in range(16))
    white = rng.standard_normal(n_samples)
    # First-order high-pass keeps crisp broadband percussive texture across mid-high freqs
    hp = np.diff(white, prepend=white[0])
    hp /= np.std(hp) + 1e-12

    for i, t_hit in enumerate(hit_times):
        idx0 = int(round(t_hit * sample_rate))
        burst_len = min(int(0.085 * sample_rate), n_samples - idx0)
        if burst_len <= 0:
            continue
        dt = np.arange(burst_len, dtype=np.float64) / sample_rate
        # Alternate heavier snare/clap (28 ms decay) and crisp shaker/hat (18 ms decay)
        is_accent = (i % 2 == 0)
        decay = 0.028 if is_accent else 0.018
        env = np.exp(-dt / decay) * (1.0 - np.exp(-dt / 0.0012))
        noise_part = (0.85 if is_accent else 0.55) * hp[idx0 : idx0 + burst_len]
        sig[idx0 : idx0 + burst_len] += env * noise_part

    # Match RMS energy close to harmonic chord stem so raw mix SI-SDR is ~1 to +3 dB
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    sig = sig * (0.145 / rms)
    # Soft peak limit so transient spikes remain clean within [-0.85, 0.85]
    sig = 0.72 * np.tanh(sig / 0.72)
    return sig


def _median_filter_1d_axis(arr: np.ndarray, kernel_size: int, axis: int) -> np.ndarray:
    """Pure-NumPy 1D sliding median filter along a chosen axis (edge-padded)."""
    pad = kernel_size // 2
    if axis == 1:
        padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
        # Vectorized sliding window via stride-free slice stack (fast for small kernel)
        windows = np.stack([padded[:, i : i + arr.shape[1]] for i in range(kernel_size)], axis=0)
        return np.median(windows, axis=0)
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    windows = np.stack([padded[i : i + arr.shape[0], :] for i in range(kernel_size)], axis=0)
    return np.median(windows, axis=0)


def _blind_hpss_wiener_separate(mixture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blind harmonic-vs-percussive soft-Wiener separator operating strictly on mixture.

    Models SAM Audio's prompted target+residual dual-stem separation without using any
    oracle ground-truth signal: horizontal median isolates sustained chord harmonics,
    vertical median isolates broadband percussive transients, and soft Wiener masks
    satisfy M_h + M_p = 1 exactly so est_target + est_residual == mixture.
    """
    n_fft = 512
    hop = 128
    pad = n_fft
    padded = np.pad(mixture, (pad, pad), mode="constant")
    spec = stft_1d(padded, n_fft=n_fft, hop_length=hop)
    mag = np.abs(spec)

    # Harmonic enhancement via time-axis median (17 frames = 136 ms), percussive via freq-axis median
    h_med = _median_filter_1d_axis(mag, kernel_size=17, axis=1)
    p_med = _median_filter_1d_axis(mag, kernel_size=13, axis=0)

    eps = 1e-12
    h_pow = h_med ** 2
    p_pow = p_med ** 2
    mask_h = h_pow / (h_pow + p_pow + eps)
    mask_p = 1.0 - mask_h

    rec_h = istft_1d(spec * mask_h, hop_length=hop, length=padded.size)[pad : pad + mixture.size]
    rec_p = istft_1d(spec * mask_p, hop_length=hop, length=padded.size)[pad : pad + mixture.size]
    # Exact dual-stem linear conservation projection (removes tiny STFT border float roundoff)
    delta = mixture - (rec_h + rec_p)
    return rec_h + 0.5 * delta, rec_p + 0.5 * delta


def _synthesize_visual_click_track(
    beat_times_s: tuple[float, ...],
    sample_rate: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
    freq_hz: float = VISUAL_CLICK_FREQ_HZ,
) -> np.ndarray:
    """Crisp 2.6 kHz visual-beat cue click track marking exact video impact timestamps.

    Modeled on Chapter 18's visual anchor click: narrowband around 2.6 kHz so human ears
    instantly perceive 0 ms lock vs. +120 ms double-tap lag, while broadband Foley cracks
    still dominate full-band log-spectral-flux onset detection.
    """
    track = np.zeros(n_samples, dtype=np.float64)
    click_len = int(round(0.020 * sample_rate))
    tc = np.arange(click_len, dtype=np.float64) / sample_rate
    att = 0.5 * (1.0 - np.cos(math.pi * np.clip(tc / 0.0012, 0.0, 1.0)))
    pulse = 0.72 * att * np.exp(-tc / 0.0045) * np.sin(2.0 * math.pi * freq_hz * tc)
    for t_beat in beat_times_s:
        idx = int(round(t_beat * sample_rate))
        end = min(n_samples, idx + click_len)
        if end > idx >= 0:
            track[idx:end] += pulse[: end - idx]
    return track


def _synthesize_foley_track(
    impact_times_s: tuple[float, ...],
    sample_rate: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
    seed: int = SEED + 17,
) -> np.ndarray:
    """Crisp Foley impact track (wood/door knock + transient burst + gentle room bed)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    # Very gentle low-level ambient noise bed (-40 dBFS) for natural acoustics
    amb = 0.008 * rng.standard_normal(n_samples)
    sig = amb.copy()

    burst_noise = rng.standard_normal(n_samples)
    for t_imp in impact_times_s:
        idx0 = int(round(t_imp * sample_rate))
        if idx0 < 0 or idx0 >= n_samples:
            continue
        dur = min(int(0.090 * sample_rate), n_samples - idx0)
        dt = np.arange(dur, dtype=np.float64) / sample_rate
        # Sharp 1 ms onset attack + multi-mode damped body resonance + crisp contact crack
        attack = 1.0 - np.exp(-dt / 0.001)
        body = (
            0.55 * np.sin(2.0 * math.pi * 190.0 * dt) * np.exp(-dt / 0.024)
            + 0.35 * np.sin(2.0 * math.pi * 430.0 * dt) * np.exp(-dt / 0.016)
            + 0.25 * np.sin(2.0 * math.pi * 880.0 * dt) * np.exp(-dt / 0.010)
        )
        crack = 0.50 * burst_noise[idx0 : idx0 + dur] * np.exp(-dt / 0.008)
        sig[idx0 : idx0 + dur] += attack * (body + crack)

    # Smooth 15 ms utterance end fades
    fade = int(0.015 * sample_rate)
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade) / fade))
    sig[:fade] *= ramp
    sig[-fade:] *= ramp[::-1]
    _ = t
    return sig


def build_visual_impact_envelope(
    impact_times_s: tuple[float, ...] = VISUAL_IMPACT_TIMES_S,
    duration_s: float = DURATION_S,
    frame_rate_hz: float = 100.0,
    sigma_s: float = 0.012,
) -> np.ndarray:
    """Reference visual motion-impact impulse envelope on a 100 Hz grid."""
    n_frames = int(round(duration_s * frame_rate_hz)) + 1
    times = np.arange(n_frames, dtype=np.float64) / frame_rate_hz
    env = np.zeros(n_frames, dtype=np.float64)
    for t0 in impact_times_s:
        env += np.exp(-0.5 * ((times - t0) / sigma_s) ** 2)
    return env


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float64 signal in [-1, 1] into deterministic mono 16-bit PCM WAV bytes."""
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


def synthesize_all_ch08_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 8 WAVs and build their strict MANIFEST."""
    # --- Group A: SAM Audio dual-stem chord + percussion separation ---
    chord_raw = _synthesize_chord_target(SAMPLE_RATE, N_SAMPLES)
    perc_raw = _synthesize_percussion_residual(SAMPLE_RATE, N_SAMPLES, seed=SEED)
    mix_raw = chord_raw + perc_raw
    sep_tgt_raw, sep_res_raw = _blind_hpss_wiener_separate(mix_raw)

    peak_a = max(
        float(np.max(np.abs(chord_raw))),
        float(np.max(np.abs(perc_raw))),
        float(np.max(np.abs(mix_raw))),
        float(np.max(np.abs(sep_tgt_raw))),
    )
    gain_a = round(0.88 / (peak_a + 1e-12), 6)

    group_a = {
        "ch08_chord_target.wav": chord_raw * gain_a,
        "ch08_percussion_residual.wav": perc_raw * gain_a,
        "ch08_mixture_sum.wav": mix_raw * gain_a,
        "ch08_sam_separated_target.wav": sep_tgt_raw * gain_a,
    }
    sep_audit = dual_stem_energy_conservation_audit(
        mixture=group_a["ch08_mixture_sum.wav"],
        est_tgt=group_a["ch08_sam_separated_target.wav"],
        est_res=sep_res_raw * gain_a,
        ref_tgt=group_a["ch08_chord_target.wav"],
        ref_res=group_a["ch08_percussion_residual.wav"],
    )

    # --- Group B: AV Foley Sync vs. +120 ms DeSync (with 2.6 kHz visual-beat reference click track) ---
    visual_clicks = _synthesize_visual_click_track(VISUAL_IMPACT_TIMES_S, SAMPLE_RATE, N_SAMPLES)
    foley_sync_raw = _synthesize_foley_track(VISUAL_IMPACT_TIMES_S, SAMPLE_RATE, N_SAMPLES, seed=SEED + 17)
    delayed_times = tuple(round(t0 + DESYNC_SHIFT_MS / 1000.0, 6) for t0 in VISUAL_IMPACT_TIMES_S)
    foley_desync_raw = _synthesize_foley_track(delayed_times, SAMPLE_RATE, N_SAMPLES, seed=SEED + 17)

    sync_raw = visual_clicks + foley_sync_raw
    desync_raw = visual_clicks + foley_desync_raw

    peak_b = max(float(np.max(np.abs(sync_raw))), float(np.max(np.abs(desync_raw))))
    gain_b = round(0.85 / (peak_b + 1e-12), 6)

    group_b = {
        "ch08_av_in_sync.wav": sync_raw * gain_b,
        "ch08_av_desync_120ms.wav": desync_raw * gain_b,
    }

    vis_env = build_visual_impact_envelope(VISUAL_IMPACT_TIMES_S, DURATION_S, frame_rate_hz=100.0)
    sync_onset = compute_onset_envelope(group_b["ch08_av_in_sync.wav"], SAMPLE_RATE, frame_rate_hz=100.0, n_fft=256)
    desync_onset = compute_onset_envelope(group_b["ch08_av_desync_120ms.wav"], SAMPLE_RATE, frame_rate_hz=100.0, n_fft=256)
    sync_est = estimate_av_desync_ms(vis_env, sync_onset, frame_rate_hz=100.0)
    desync_est = estimate_av_desync_ms(vis_env, desync_onset, frame_rate_hz=100.0)

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch08_chord_target.wav": ("sam_audio_dual_stem", gain_a, "16 kHz clean C-F-G-C harmonic chord target stem"),
        "ch08_percussion_residual.wav": ("sam_audio_dual_stem", gain_a, "16 kHz crisp broadband percussion residual stem"),
        "ch08_mixture_sum.wav": ("sam_audio_dual_stem", gain_a, "Exact linear mixture sum (chord target + percussion residual)"),
        "ch08_sam_separated_target.wav": ("sam_audio_dual_stem", gain_a, "Blind soft-Wiener separated target chord stem (dual-stem consistent)"),
        "ch08_av_in_sync.wav": (
            "av_foley_sync",
            gain_b,
            "2.6 kHz visual-beat reference clicks + wooden Foley knocks locked at [0.40, 1.00, 1.60, 2.20] s (0 ms lag)",
        ),
        "ch08_av_desync_120ms.wav": (
            "av_foley_sync",
            gain_b,
            "Same 2.6 kHz visual-beat reference clicks at [0.40, 1.00, 1.60, 2.20] s with Foley knocks delayed +120 ms (audible double-tap)",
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
        if fname == "ch08_mixture_sum.wav":
            entry["sisdr_vs_target_db"] = round(sep_audit["mix_sisdr_db"], 3)
        elif fname == "ch08_sam_separated_target.wav":
            entry["sisdr_vs_target_db"] = round(sep_audit["target_sisdr_db"], 3)
            entry["sisdri_db"] = round(sep_audit["target_sisdri_db"], 3)
            entry["consistency_rel_l2"] = round(sep_audit["consistency_rel_l2"], 12)
            entry["residual_bleed_ratio"] = round(sep_audit["residual_bleed_ratio"], 6)
        elif fname == "ch08_av_in_sync.wav":
            entry["visual_click_times_s"] = list(VISUAL_IMPACT_TIMES_S)
            entry["visual_click_freq_hz"] = VISUAL_CLICK_FREQ_HZ
            entry["estimated_desync_ms"] = round(float(sync_est["offset_ms"]), 2)
            entry["peak_corr"] = round(float(sync_est["peak_corr"]), 4)
            entry["within_foley_target"] = bool(sync_est["within_foley_target"])
        elif fname == "ch08_av_desync_120ms.wav":
            entry["visual_click_times_s"] = list(VISUAL_IMPACT_TIMES_S)
            entry["visual_click_freq_hz"] = VISUAL_CLICK_FREQ_HZ
            entry["foley_impact_times_s"] = list(delayed_times)
            entry["estimated_desync_ms"] = round(float(desync_est["offset_ms"]), 2)
            entry["peak_corr"] = round(float(desync_est["peak_corr"]), 4)
            entry["within_foley_target"] = bool(desync_est["within_foley_target"])
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch08",
        "generator": "codes/chapters/ch08/examples/generate_ch08_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "visual_impact_times_s": list(VISUAL_IMPACT_TIMES_S),
        "shared_group_gains": {
            "sam_audio_dual_stem": gain_a,
            "av_foley_sync": gain_b,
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
    wav_bytes_map, manifest = synthesize_all_ch08_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch08_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for every Chapter 8 audio pair."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 8 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz) ===",
                "",
                "[Group A: SAM Audio Dual-Stem Separation]",
                "  Files: ch08_mixture_sum.wav -> ch08_sam_separated_target.wav (refs: ch08_chord_target.wav, ch08_percussion_residual.wav)",
                "  1. Play ch08_mixture_sum.wav first, then ch08_sam_separated_target.wav, tracking the 4 sustained chord bars at 0.00, 0.64, 1.28, and 1.92 s against the 16th-note percussion hits every 0.16 s.",
                "  2. Listen for how the rapid percussive snaps almost vanish in the separated stem while the warm C-F-G-C chords stay intact without loudness pumping.",
                "  3. Dual-stem consistent separation (target + residual = mixture) removes competing transients cleanly, mirroring Meta SAM Audio's prompted DAC-VAE dual-stem modeling.",
                "",
                "[Group B: Audio-Visual Foley Sync vs. 120 ms Lag]",
                "  Delta_AV (ms) = visual click time - sound onset time (Eqs. 8-12 and 18-4). A 120 ms audio lag gives -120 ms.",
                "  Files: ch08_av_in_sync.wav -> ch08_av_desync_120ms.wav",
                "  1. Play ch08_av_in_sync.wav then ch08_av_desync_120ms.wav at moderate volume, locking onto the four crisp high-pitched 2.6 kHz visual-beat clicks at 0.40, 1.00, 1.60, and 2.20 s.",
                "  2. In ch08_av_in_sync.wav each click and wooden knock fuse into one tight impact, whereas in ch08_av_desync_120ms.wav every beat splits into an unmistakable 'tick... TOCK' double-tap 120 ms apart (knocks at 0.52, 1.12, 1.72, 2.32 s).",
                "  3. Even though -120 ms sits just inside the -125 ms ITU-R broadcast limit, percussive Foley demands <=50 ms synchronization via Scaled RoPE and frame-aligned AV conditioning.",
            ]
        )
    return "\n".join(
        [
            "=== 第 8 章盲听指南（按组共享增益，16 kHz）===",
            "",
            "[A 组：SAM Audio 双轨守恒分离]",
            "  文件：ch08_mixture_sum.wav -> ch08_sam_separated_target.wav（参考：ch08_chord_target.wav，ch08_percussion_residual.wav）",
            "  1. 先播放 ch08_mixture_sum.wav，再播放 ch08_sam_separated_target.wav，跟踪 0.00、0.64、1.28、1.92 s 的 4 小节持续和弦与每 0.16 s 一次的十六分音符打击乐敲击。",
            "  2. 注意分离目标轨中密集的打击乐瞬态几乎消失，同时温暖的 C-F-G-C 和弦保持完整且无响度抽吸。",
            "  3. 双轨守恒分离（目标 + 残差 = 混合）能干净剥离竞争瞬态，对应 Meta SAM Audio 的提示式 DAC-VAE 双轨建模。",
            "",
            "[B 组：音画拟音同步与 120 ms 滞后对比]",
            "  Delta_AV (ms) = 视觉点击时刻 - 声音起音时刻（式 8-12 与式 18-4），120 ms 音频滞后对应 -120 ms。",
            "  文件：ch08_av_in_sync.wav -> ch08_av_desync_120ms.wav",
            "  1. 中等音量先后播放 ch08_av_in_sync.wav 与 ch08_av_desync_120ms.wav，锁定 0.40、1.00、1.60、2.20 s 处 4 声清脆的 2.6 kHz 视觉节拍提示音。",
            "  2. 在 ch08_av_in_sync.wav 中点击音与木质敲击声融为一次紧致撞击，而在 ch08_av_desync_120ms.wav 中每拍分裂为间隔 120 ms 的明显双敲（敲击位于 0.52、1.12、1.72、2.32 s）。",
            "  3. 尽管 -120 ms 勉强位于 ITU-R 广播 -125 ms 容限内，打击乐拟音仍要求通过 Scaled RoPE 与帧对齐音画条件将同步误差控制在 <=50 ms。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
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
            print(f"[FAIL] ch08 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    for item in manifest["files"]:
        if "sisdri_db" in item:
            extra = f"SI-SDR={item['sisdr_vs_target_db']:+.2f} dB (SI-SDRi={item['sisdri_db']:+.2f} dB)"
        elif "sisdr_vs_target_db" in item:
            extra = f"mix SI-SDR={item['sisdr_vs_target_db']:+.2f} dB"
        elif "estimated_desync_ms" in item:
            extra = f"DeSync={item['estimated_desync_ms']:+.2f} ms (corr={item['peak_corr']:.3f})"
        else:
            extra = item["group"]
        print(f"  {item['filename']:<32} gain={item['export_gain']:.4f} rms={item['rms_dbfs']:6.2f} dBFS | {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
