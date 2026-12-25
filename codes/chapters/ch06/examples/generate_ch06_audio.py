"""Generate deterministic Chapter 6 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio
    .venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
    .venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --guide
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
from codes.chapters.ch06.core.tts_flow_g2p import cfg_overshoot_probe

SAMPLE_RATE = 16000
SEED = 202606

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch06_prosody_neutral.wav",
    "ch06_prosody_happy_high_f0.wav",
    "ch06_prosody_sad_slow.wav",
    "ch06_cfg_w1_under.wav",
    "ch06_cfg_w3_balanced.wav",
    "ch06_cfg_w8_overshoot.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synthesize_formant_phrase(
    *,
    duration_s: float,
    f0_base_hz: float,
    f0_excursion_hz: float,
    f0_slope_hz: float,
    formants_hz: list[list[tuple[float, float]]],
    harmonic_decay: float,
    amp_scale: float,
    breath_level: float,
    rng: np.random.Generator,
    overdrive: float = 1.0,
    diagnostics: dict | None = None,
    breath_lowpass_cutoff_hz: float | None = None,
) -> np.ndarray:
    """Synthesize a 4-syllable harmonic formant speech-like utterance at 16 kHz."""
    n_samples = int(round(SAMPLE_RATE * duration_s))
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    u_norm = t / max(duration_s, 1e-9)

    # Expressive f0 contour with phrase declination + intonational modulation
    f0 = (
        f0_base_hz
        + f0_slope_hz * (u_norm - 0.5)
        + f0_excursion_hz * np.sin(2.0 * np.pi * 1.35 * u_norm)
        + 0.35 * f0_excursion_hz * np.cos(2.0 * np.pi * 3.10 * u_norm)
    )
    f0 = np.clip(f0, 70.0, 420.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / SAMPLE_RATE

    # 4 smooth syllable envelopes across the utterance
    n_syl = len(formants_hz)
    syl_env = np.zeros(n_samples, dtype=np.float64)
    for k in range(n_syl):
        center = (k + 0.5) / n_syl
        width = 0.34 / n_syl
        syl_env += np.exp(-0.5 * ((u_norm - center) / width) ** 2)
    syl_env = np.clip(syl_env, 0.0, 1.0)

    # Smooth interpolation across vowel formant presets (vectorized for fast zero-GPU synthesis)
    idx_f = np.clip(u_norm * (n_syl - 1), 0.0, n_syl - 1.000001)
    seg = idx_f.astype(int)
    frac = idx_f - seg
    f_arr = np.asarray(formants_hz, dtype=np.float64)  # (n_syl, 3, 2)
    fc_mat = (1.0 - frac)[:, None] * f_arr[seg, :, 0] + frac[:, None] * f_arr[seg + 1, :, 0]  # (N, 3)
    bw_mat = np.maximum(
        (1.0 - frac)[:, None] * f_arr[seg, :, 1] + frac[:, None] * f_arr[seg + 1, :, 1],
        25.0,
    )

    sig = np.zeros(n_samples, dtype=np.float64)
    for h in range(1, 25):
        freq_h = h * f0[:, None]
        env = np.sum(1.0 / (1.0 + ((freq_h - fc_mat) / bw_mat) ** 2), axis=1)
        sig += (env / (h ** harmonic_decay)) * np.sin(h * phase)

    # Normalize raw carrier before applying controlled acoustic amplitude & breath
    sig /= np.max(np.abs(sig)) + 1e-12
    white = rng.standard_normal(n_samples)
    if breath_lowpass_cutoff_hz is not None:
        # Smooth low-pass spectral shaping for warm/dark breathiness (no high-pass hiss)
        freqs_n = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
        lp_resp = 1.0 / (1.0 + (freqs_n / float(breath_lowpass_cutoff_hz)) ** 4)
        breath = np.fft.irfft(np.fft.rfft(white) * lp_resp, n=n_samples)
        breath /= float(np.std(breath)) + 1e-12
    else:
        breath = np.diff(white, prepend=white[0])
    sig = (sig + breath_level * breath) * (0.18 + 0.82 * syl_env) * amp_scale

    # Optional soft/hard overdrive simulating CFG spectral saturation & clipping
    if diagnostics is not None:
        diagnostics["overdrive"] = overdrive
        diagnostics["above_limit_fraction"] = float(np.mean(np.abs(sig * overdrive) > 0.92))
        control = sig.copy()  # same random breath and spectrum, no drive or clipping
    if overdrive > 1.0:
        sig = np.clip(sig * overdrive, -0.92, 0.92)

    fade = int(0.02 * SAMPLE_RATE)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    sig[:fade] *= ramp
    sig[-fade:] *= ramp[::-1]
    if diagnostics is not None:
        control[:fade] *= ramp
        control[-fade:] *= ramp[::-1]
        diagnostics["control_threshold_fraction"] = float(np.mean(np.abs(control) >= 0.919))
        diagnostics["post_fade_threshold_fraction"] = float(np.mean(np.abs(sig) >= 0.919))
    return sig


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


def _high_band_ratio(sig: np.ndarray, cutoff_hz: float = 2400.0) -> float:
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / SAMPLE_RATE)
    return float(np.sum(spec[freqs >= cutoff_hz]) / max(float(np.sum(spec)), 1e-12))


def synthesize_all_ch06_assets(*, cfg_diagnostics: dict | None = None) -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 6 WAVs and strict MANIFEST metadata."""
    rng = np.random.default_rng(SEED)

    # Canonical 4-vowel formant sequence (/a/, /i/, /e/, /o/)
    canonical_vowels = [
        [(730.0, 85.0), (1090.0, 105.0), (2440.0, 165.0)],   # /a/
        [(280.0, 70.0), (2280.0, 115.0), (3000.0, 185.0)],   # /i/
        [(530.0, 80.0), (1840.0, 110.0), (2480.0, 170.0)],   # /e/
        [(460.0, 78.0), (880.0, 100.0), (2400.0, 165.0)],    # /o/
    ]

    # ------------------------------------------------------------------
    # Group A: Expressive Prosody Control (Shared export gain_prosody)
    # ------------------------------------------------------------------
    wav_neutral_raw = _synthesize_formant_phrase(
        duration_s=2.40,
        f0_base_hz=148.0,
        f0_excursion_hz=18.0,
        f0_slope_hz=-16.0,
        formants_hz=canonical_vowels,
        harmonic_decay=0.78,
        amp_scale=0.80,
        breath_level=0.015,
        rng=rng,
    )
    wav_happy_raw = _synthesize_formant_phrase(
        duration_s=1.92,  # 1.25x speaking rate
        f0_base_hz=228.0,
        f0_excursion_hz=52.0,
        f0_slope_hz=14.0,
        formants_hz=canonical_vowels,
        harmonic_decay=0.60,  # brighter upper harmonics
        amp_scale=1.00,
        breath_level=0.012,
        rng=rng,
    )
    wav_sad_raw = _synthesize_formant_phrase(
        duration_s=3.20,  # 0.75x speaking rate
        f0_base_hz=108.0,
        f0_excursion_hz=8.0,
        f0_slope_hz=-24.0,
        formants_hz=canonical_vowels,
        harmonic_decay=1.08,  # darker muted timbre
        amp_scale=0.56,
        breath_level=0.042,  # subtle low-pass warm breathiness
        rng=rng,
        breath_lowpass_cutoff_hz=1200.0,
    )

    group_a_raw = {
        "ch06_prosody_neutral.wav": wav_neutral_raw,
        "ch06_prosody_happy_high_f0.wav": wav_happy_raw,
        "ch06_prosody_sad_slow.wav": wav_sad_raw,
    }
    peak_a = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_prosody = round(0.85 / max(peak_a, 1e-12), 6)
    group_a = {k: v * gain_prosody for k, v in group_a_raw.items()}

    # ------------------------------------------------------------------
    # Group B: OT-CFM CFG Scale Sweep w_cfg in {1.0, 3.0, 8.0} (Shared gain_cfg)
    # Drive formant shifts directly from cfg_overshoot_probe in tts_flow_g2p.py!
    # ------------------------------------------------------------------
    # Normalize (F1, F2) to [-1.2, 1.2] box around centroid (500 Hz, 1522 Hz)
    f1_mean, f1_span = 500.0, 200.0
    f2_mean, f2_span = 1522.5, 620.0
    uncond_norm = np.array(
        [[(v[0][0] - f1_mean) / f1_span, (v[1][0] - f2_mean) / f2_span] for v in canonical_vowels],
        dtype=np.float64,
    )
    x0_init = np.array([0.05, -0.05], dtype=np.float64)

    cfg_metrics: dict[float, dict] = {}
    cfg_wavs_raw: dict[str, np.ndarray] = {}
    cfg_map = [
        (1.0, "ch06_cfg_w1_under.wav", 1.55, 0.88, 0.72, 1.00),
        (3.0, "ch06_cfg_w3_balanced.wav", 1.00, 0.74, 0.84, 1.00),
        (8.0, "ch06_cfg_w8_overshoot.wav", 0.42, 0.44, 0.96, 2.35),
    ]
    for w_val, fname, bw_scale, h_decay, amp_s, overdrive in cfg_map:
        est_vowels = []
        overshoots = []
        dists = []
        for vi, tgt_norm in enumerate(uncond_norm):
            probe = cfg_overshoot_probe(
                x0_init, tgt_norm, uncond_norm, w_values=(w_val,),
                n_steps=16, target_std=0.22, cond_blur=0.40, clip_radius=1.65, method="midpoint",
            )[0]
            end_pt = probe["endpoint"]
            f1_est = float(np.clip(f1_mean + f1_span * end_pt[0], 180.0, 1250.0))
            f2_est = float(np.clip(f2_mean + f2_span * end_pt[1], 620.0, 3450.0))
            f3_est = canonical_vowels[vi][2][0] * (1.0 + 0.08 * probe["radial_overshoot"])
            est_vowels.append([
                (f1_est, canonical_vowels[vi][0][1] * bw_scale),
                (f2_est, canonical_vowels[vi][1][1] * bw_scale),
                (f3_est, canonical_vowels[vi][2][1] * bw_scale),
            ])
            overshoots.append(probe["radial_overshoot"])
            dists.append(probe["dist_to_target"])

        sig_cfg = _synthesize_formant_phrase(
            duration_s=2.40,
            f0_base_hz=152.0,
            f0_excursion_hz=20.0,
            f0_slope_hz=-14.0,
            formants_hz=est_vowels,
            harmonic_decay=h_decay,
            amp_scale=amp_s,
            breath_level=0.014 if w_val < 5.0 else 0.032,
            rng=rng,
            overdrive=overdrive,
            diagnostics=None if cfg_diagnostics is None else cfg_diagnostics.setdefault(fname, {}),
        )
        cfg_wavs_raw[fname] = sig_cfg
        clip_frac = float(np.mean(np.abs(sig_cfg) >= 0.919))
        cfg_metrics[w_val] = {
            "w_cfg": w_val,
            "mean_ode_overshoot": round(float(np.mean(overshoots)), 4),
            "mean_ode_dist": round(float(np.mean(dists)), 4),
            "waveform_clip_fraction": round(clip_frac, 4),
            "high_band_energy_ratio": round(_high_band_ratio(sig_cfg), 4),
        }

    peak_b = max(float(np.max(np.abs(s))) for s in cfg_wavs_raw.values())
    gain_cfg = round(0.88 / max(peak_b, 1e-12), 6)
    group_b = {k: v * gain_cfg for k, v in cfg_wavs_raw.items()}

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch06_prosody_neutral.wav": (
            "prosody_control", gain_prosody,
            "Neutral baseline prosody: f0=148 Hz, moderate declination, 1.0x rate (2.40 s)",
            {"f0_base_hz": 148.0, "rate_scale": 1.0},
        ),
        "ch06_prosody_happy_high_f0.wav": (
            "prosody_control", gain_prosody,
            "Happy high-arousal prosody: elevated f0=228 Hz, wide contour, 1.25x rate (1.92 s)",
            {"f0_base_hz": 228.0, "rate_scale": 1.25},
        ),
        "ch06_prosody_sad_slow.wav": (
            "prosody_control", gain_prosody,
            "Sad low-arousal prosody: lowered f0=108 Hz, flat contour, 0.75x rate (3.20 s)",
            {"f0_base_hz": 108.0, "rate_scale": 0.75},
        ),
        "ch06_cfg_w1_under.wav": (
            "cfg_guidance", gain_cfg,
            "OT-CFM under-guided (w_cfg=1.0): blurred formant contrast & soft spectral envelope",
            cfg_metrics[1.0],
        ),
        "ch06_cfg_w3_balanced.wav": (
            "cfg_guidance", gain_cfg,
            "OT-CFM balanced sweet spot (w_cfg=3.0): crisp vowel formants & zero clipping",
            cfg_metrics[3.0],
        ),
        "ch06_cfg_w8_overshoot.wav": (
            "cfg_guidance", gain_cfg,
            "OT-CFM excessive CFG overshoot (w_cfg=8.0): extrapolated ringing & hard-clipping saturation",
            cfg_metrics[8.0],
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
        group_name, gain_val, desc, extra_fields = meta_desc[fname]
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
        if cfg_diagnostics is not None and fname in cfg_diagnostics:
            pcm = np.rint(np.clip(sig, -1, 1) * 32767)
            cfg_diagnostics[fname].update(
                mean_ode_overshoot=extra_fields["mean_ode_overshoot"],
                pcm_full_scale_count=int(np.count_nonzero(np.abs(pcm) == 32767)),
                pcm_peak_dbfs=float(20 * np.log10(np.max(np.abs(pcm)) / 32767.0)),
            )
        entry.update(extra_fields)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch06",
        "generator": "codes/chapters/ch06/examples/generate_ch06_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "prosody_control": gain_prosody,
            "cfg_guidance": gain_cfg,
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
    wav_bytes_map, manifest = synthesize_all_ch06_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch06_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(output_dir: Path = AUDIO_DIR, *, lang: str = "zh") -> str:
    """Format a structured blind-listening guide for Chapter 5 (package ch06) audio demos (zero WAV changes)."""
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists():
        manifest = strict_json_loads(manifest_path.read_bytes())
    else:
        _, manifest = synthesize_all_ch06_assets()

    by_name = {item["filename"]: item for item in manifest["files"]}
    p_neu = by_name["ch06_prosody_neutral.wav"]
    p_hap = by_name["ch06_prosody_happy_high_f0.wav"]
    p_sad = by_name["ch06_prosody_sad_slow.wav"]
    c_w1 = by_name["ch06_cfg_w1_under.wav"]
    c_w3 = by_name["ch06_cfg_w3_balanced.wav"]
    c_w8 = by_name["ch06_cfg_w8_overshoot.wav"]

    if lang == "en":
        lines = [
            "========================================================================",
            "Chapter 5 Blind-Listening Guide (Prosody Control & OT-CFM CFG Overshoot)",
            "========================================================================",
            f"Asset directory: {output_dir}  (16 kHz mono PCM16, 4-syllable /a-i-e-o/ phrase, shared group gains)",
            "",
            "[Group A: Expressive Prosody Control — Shared Gain"
            f" = {manifest['shared_group_gains']['prosody_control']:.4f}]",
            f"  1. ch06_prosody_neutral.wav       — Neutral: f0={p_neu['f0_base_hz']:.0f} Hz, {p_neu['rate_scale']:.2f}x rate ({p_neu['duration_s']:.2f} s, RMS={p_neu['rms_dbfs']:.2f} dBFS)",
            f"  2. ch06_prosody_happy_high_f0.wav — Happy  : f0={p_hap['f0_base_hz']:.0f} Hz, {p_hap['rate_scale']:.2f}x rate ({p_hap['duration_s']:.2f} s, RMS={p_hap['rms_dbfs']:.2f} dBFS)",
            f"  3. ch06_prosody_sad_slow.wav      — Sad    : f0={p_sad['f0_base_hz']:.0f} Hz, {p_sad['rate_scale']:.2f}x rate ({p_sad['duration_s']:.2f} s, RMS={p_sad['rms_dbfs']:.2f} dBFS)",
            "  Listening Cues:",
            "    - Same underlying vowel sequence (/a/, /i/, /e/, /o/): hear how pitch register, excursion,",
            "      speaking duration (1.92 s vs 3.20 s), and spectral brightness independently shift emotion.",
            "",
            "[Group B: OT-CFM CFG Guidance Scale Sweep — Shared Gain"
            f" = {manifest['shared_group_gains']['cfg_guidance']:.4f}]",
            f"  4. ch06_cfg_w1_under.wav          — w_cfg={c_w1['w_cfg']:.1f}: overshoot={c_w1['mean_ode_overshoot']:.3f}, clip={c_w1['waveform_clip_fraction']:.3f}, hiBand={c_w1['high_band_energy_ratio']:.3f}, RMS={c_w1['rms_dbfs']:.2f} dBFS",
            f"  5. ch06_cfg_w3_balanced.wav       — w_cfg={c_w3['w_cfg']:.1f}: overshoot={c_w3['mean_ode_overshoot']:.3f}, clip={c_w3['waveform_clip_fraction']:.3f}, hiBand={c_w3['high_band_energy_ratio']:.3f}, RMS={c_w3['rms_dbfs']:.2f} dBFS",
            f"  6. ch06_cfg_w8_overshoot.wav      — w_cfg={c_w8['w_cfg']:.1f}: overshoot={c_w8['mean_ode_overshoot']:.3f}, clip={c_w8['waveform_clip_fraction']:.3f}, hiBand={c_w8['high_band_energy_ratio']:.3f}, RMS={c_w8['rms_dbfs']:.2f} dBFS",
            "  Listening Cues (fixed volume — do not re-normalize!):",
            "    - Compare #4 (w=1) -> #5 (w=3): vowel formant separation sharpens cleanly with zero clipping.",
            "    - #6 (w=8) combines spectral changes with 2.35x drive and a ±0.92 limiter.",
            f"      {100.0 * c_w8['waveform_clip_fraction']:.1f}% of samples reach |x| >= 0.919 before export gain. PCM peak: -1.11 dBFS.",
            "========================================================================",
        ]
    else:
        lines = [
            "========================================================================",
            "第 5 章 · 音频盲听导览指南（情感韵律可控性与 OT-CFM CFG 过引导失真）",
            "========================================================================",
            f"音频目录：{output_dir}（16 kHz 单声道 PCM16，四元音 /a-i-e-o/ 乐句，组内共享增益）",
            "",
            f"【A 组：情感与韵律可控性 —— 共享增益 = {manifest['shared_group_gains']['prosody_control']:.4f}】",
            f"  1. ch06_prosody_neutral.wav       — 中性基线：f0={p_neu['f0_base_hz']:.0f} Hz，语速 {p_neu['rate_scale']:.2f}x（{p_neu['duration_s']:.2f} s，RMS={p_neu['rms_dbfs']:.2f} dBFS）",
            f"  2. ch06_prosody_happy_high_f0.wav — 欢快高唤醒：f0={p_hap['f0_base_hz']:.0f} Hz，语速 {p_hap['rate_scale']:.2f}x（{p_hap['duration_s']:.2f} s，RMS={p_hap['rms_dbfs']:.2f} dBFS）",
            f"  3. ch06_prosody_sad_slow.wav      — 悲伤低唤醒：f0={p_sad['f0_base_hz']:.0f} Hz，语速 {p_sad['rate_scale']:.2f}x（{p_sad['duration_s']:.2f} s，RMS={p_sad['rms_dbfs']:.2f} dBFS）",
            "  听辨要点：",
            "    - 三条保持相同元音内容（/a/-/i/-/e/-/o/），体会基频高低、语调起伏、时长伸缩（1.92 s vs 3.20 s）与高频亮度如何解耦表达情绪。",
            "",
            f"【B 组：OT-CFM CFG 引导强度扫描 —— 共享增益 = {manifest['shared_group_gains']['cfg_guidance']:.4f}】",
            f"  4. ch06_cfg_w1_under.wav          — 欠引导 w={c_w1['w_cfg']:.1f}：过冲={c_w1['mean_ode_overshoot']:.3f}，削波={c_w1['waveform_clip_fraction']:.3f}，高频比={c_w1['high_band_energy_ratio']:.3f}，RMS={c_w1['rms_dbfs']:.2f} dBFS",
            f"  5. ch06_cfg_w3_balanced.wav       — 甜点区 w={c_w3['w_cfg']:.1f}：过冲={c_w3['mean_ode_overshoot']:.3f}，削波={c_w3['waveform_clip_fraction']:.3f}，高频比={c_w3['high_band_energy_ratio']:.3f}，RMS={c_w3['rms_dbfs']:.2f} dBFS",
            f"  6. ch06_cfg_w8_overshoot.wav      — 过引导 w={c_w8['w_cfg']:.1f}：过冲={c_w8['mean_ode_overshoot']:.3f}，削波={c_w8['waveform_clip_fraction']:.3f}，高频比={c_w8['high_band_energy_ratio']:.3f}，RMS={c_w8['rms_dbfs']:.2f} dBFS",
            "  听辨要点（保持播放器音量不变，切勿自动响度均衡）：",
            "    - 对比 #4 (w=1) -> #5 (w=3)：共振峰轮廓明显变清晰、元音区分度提升且零削波。",
            f"    - 切至 #6 (w=8)：频谱变化叠加 2.35 倍过驱动和 ±0.92 限幅，导出前 {100.0 * c_w8['waveform_clip_fraction']:.1f}% 的样本满足 |x| ≥ 0.919，PCM 峰值为 −1.11 dBFS。",
            "========================================================================",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide with metrics")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(args.output_dir, lang=args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch06 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    for item in manifest["files"]:
        if item["group"] == "prosody_control":
            extra = f"f0={item['f0_base_hz']:.0f}Hz rate={item['rate_scale']:.2f}x dur={item['duration_s']:.2f}s"
        else:
            extra = (
                f"w={item['w_cfg']:.1f} overshoot={item['mean_ode_overshoot']:.3f} "
                f"clip={item['waveform_clip_fraction']:.3f} hiBand={item['high_band_energy_ratio']:.3f}"
            )
        print(f"  {item['filename']:<32} gain={item['export_gain']:.4f} rms={item['rms_dbfs']:6.2f} dBFS | {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
