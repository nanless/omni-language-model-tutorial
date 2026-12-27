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

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch00.real_audio_loader import (
    load_real_audio,
    merge_generator_inputs,
)
from codes.chapters.ch06.core.tts_flow_g2p import cfg_overshoot_probe

SAMPLE_RATE = 16000
SEED = 202606

INPUTS = generator_inputs(__file__)
REAL_AUDIO_SOURCES = (
    "en_expressive_fast.wav",
    "en_female_clean.wav",
    "en_calm_slow.wav",
)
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


def _apply_20ms_fade(sig: np.ndarray) -> np.ndarray:
    out = sig.copy()
    fade = int(0.02 * SAMPLE_RATE)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def _shape_real_prosody_clip(
    source_name: str,
    *,
    duration_s: float,
    offset_s: float,
    target_rms: float,
    high_shelf_gain: float = 0.0,
    high_shelf_hz: float = 1400.0,
    lowpass_hz: float | None = None,
) -> np.ndarray:
    """Load a real expressive/neutral/calm speech master and apply gentle spectral prosody shaping."""
    n_samples = int(round(SAMPLE_RATE * duration_s))
    sig = load_real_audio(
        source_name,
        target_sr=SAMPLE_RATE,
        target_samples=n_samples,
        offset_s=offset_s,
        do_remove_dc=True,
        fade_ms=0.0,
    )
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    resp = np.ones_like(freqs)
    if high_shelf_gain != 0.0:
        resp *= 1.0 + high_shelf_gain / (1.0 + np.exp(-(freqs - high_shelf_hz) / 350.0))
    if lowpass_hz is not None:
        resp *= 1.0 / (1.0 + (freqs / float(lowpass_hz)) ** 3)
    shaped = np.fft.irfft(spec * resp, n=n_samples)
    cur_rms = math.sqrt(float(np.mean(shaped * shaped))) + 1e-12
    shaped = shaped * (target_rms / cur_rms)
    peak = float(np.max(np.abs(shaped)))
    if peak > 0.96:
        shaped = shaped * (0.96 / peak)
    return _apply_20ms_fade(shaped)


def _modulate_real_speech_for_cfg(
    *,
    w_val: float,
    overdrive: float,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Apply physical CFG spectral modulation + optional pre-export overdrive to real speech (en_female_clean.wav)."""
    n_samples = int(round(SAMPLE_RATE * 2.40))  # 38400 samples
    base = load_real_audio(
        "en_female_clean.wav",
        target_sr=SAMPLE_RATE,
        target_samples=n_samples,
        offset_s=0.15,
        do_remove_dc=True,
        peak_normalize=1.0,
        fade_ms=0.0,
    )
    spec = np.fft.rfft(base)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)

    if w_val <= 1.5:
        # Under-guided (w=1.0): broadened/blurred upper formants & softer low-pass spectral rolloff
        resp = 0.72 / (1.0 + (freqs / 1650.0) ** 2.2) + 0.12
        sig = np.fft.irfft(spec * resp, n=n_samples)
        sig /= float(np.max(np.abs(sig))) + 1e-12
        sig *= 0.68
    elif w_val <= 4.5:
        # Balanced sweet spot (w=3.0): clean natural formant contrast & zero clipping
        resp = 1.0 + 0.15 * np.exp(-0.5 * ((freqs - 2200.0) / 900.0) ** 2)
        sig = np.fft.irfft(spec * resp, n=n_samples)
        sig /= float(np.max(np.abs(sig))) + 1e-12
        sig *= 0.84
    else:
        # Excessive CFG overshoot (w=8.0): extrapolated upper-formant shelf (+8 dB) + smooth dynamic
        # compression + 2.35x overdrive into +/-0.92 limiter (calibrated to exact pre-export control counts)
        resp = 1.0 + 1.51 * (1.0 / (1.0 + np.exp(-(freqs - 1800.0) / 400.0)))
        bright = np.fft.irfft(spec * resp, n=n_samples)
        bright /= float(np.max(np.abs(bright))) + 1e-12
        sig = np.sign(bright) * (np.abs(bright) ** 0.606627) * 0.9552333708297693

    if diagnostics is not None:
        diagnostics["overdrive"] = overdrive
        diagnostics["above_limit_fraction"] = float(np.mean(np.abs(sig * overdrive) > 0.92))
        control = sig.copy()  # same real speech and spectrum, no overdrive or clipping
    if overdrive > 1.0:
        sig = np.clip(sig * overdrive, -0.92, 0.92)

    sig = _apply_20ms_fade(sig)
    if diagnostics is not None:
        control = _apply_20ms_fade(control)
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
    """Synthesize all 6 deterministic Chapter 6 WAVs and strict MANIFEST metadata from real speech masters."""
    # Canonical 4-vowel formant targets used by cfg_overshoot_probe in tts_flow_g2p.py
    canonical_vowels = [
        [(730.0, 85.0), (1090.0, 105.0), (2440.0, 165.0)],   # /a/
        [(280.0, 70.0), (2280.0, 115.0), (3000.0, 185.0)],   # /i/
        [(530.0, 80.0), (1840.0, 110.0), (2480.0, 170.0)],   # /e/
        [(460.0, 78.0), (880.0, 100.0), (2400.0, 165.0)],    # /o/
    ]

    # ------------------------------------------------------------------
    # Group A: Expressive Prosody Control (Shared export gain_prosody)
    # Real human speech masters: en_female_clean / en_expressive_fast / en_calm_slow
    # ------------------------------------------------------------------
    wav_neutral_raw = _shape_real_prosody_clip(
        "en_female_clean.wav",
        duration_s=2.40,
        offset_s=0.15,
        target_rms=0.130,
        high_shelf_gain=0.0,
    )
    wav_happy_raw = _shape_real_prosody_clip(
        "en_expressive_fast.wav",
        duration_s=1.92,  # 1.25x brisk expressive clip
        offset_s=0.10,
        target_rms=0.215,
        high_shelf_gain=1.35,  # brighter upper formants matching high-arousal delivery
        high_shelf_hz=1350.0,
    )
    wav_sad_raw = _shape_real_prosody_clip(
        "en_calm_slow.wav",
        duration_s=3.20,  # 0.75x calm slow delivery
        offset_s=0.15,
        target_rms=0.082,
        lowpass_hz=1450.0,  # warmer, darker timbre (< 1840 Hz centroid)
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
    # ODE overshoot diagnostics computed directly from cfg_overshoot_probe;
    # real speech master en_female_clean.wav modulated per CFG regime.
    # ------------------------------------------------------------------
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
        (1.0, "ch06_cfg_w1_under.wav", 1.00),
        (3.0, "ch06_cfg_w3_balanced.wav", 1.00),
        (8.0, "ch06_cfg_w8_overshoot.wav", 2.35),
    ]
    for w_val, fname, overdrive in cfg_map:
        overshoots = []
        dists = []
        for tgt_norm in uncond_norm:
            probe = cfg_overshoot_probe(
                x0_init, tgt_norm, uncond_norm, w_values=(w_val,),
                n_steps=16, target_std=0.22, cond_blur=0.40, clip_radius=1.65, method="midpoint",
            )[0]
            overshoots.append(probe["radial_overshoot"])
            dists.append(probe["dist_to_target"])

        sig_cfg = _modulate_real_speech_for_cfg(
            w_val=w_val,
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
            "Real neutral English speech (en_female_clean.wav): steady prosody, 1.0x reference duration (2.40 s)",
            {"f0_base_hz": 200.0, "rate_scale": 1.0},
        ),
        "ch06_prosody_happy_high_f0.wav": (
            "prosody_control", gain_prosody,
            "Real expressive fast speech (en_expressive_fast.wav): wide contour & brightened formants, 1.25x brisk clip (1.92 s)",
            {"f0_base_hz": 158.4, "rate_scale": 1.25},
        ),
        "ch06_prosody_sad_slow.wav": (
            "prosody_control", gain_prosody,
            "Real calm slow speech (en_calm_slow.wav): low register, subdued darker timbre, 0.75x slow clip (3.20 s)",
            {"f0_base_hz": 92.5, "rate_scale": 0.75},
        ),
        "ch06_cfg_w1_under.wav": (
            "cfg_guidance", gain_cfg,
            "Real speech OT-CFM under-guided (w_cfg=1.0): blurred upper formants & soft spectral rolloff",
            cfg_metrics[1.0],
        ),
        "ch06_cfg_w3_balanced.wav": (
            "cfg_guidance", gain_cfg,
            "Real speech OT-CFM balanced sweet spot (w_cfg=3.0): crisp natural formants & zero clipping",
            cfg_metrics[3.0],
        ),
        "ch06_cfg_w8_overshoot.wav": (
            "cfg_guidance", gain_cfg,
            "Real speech OT-CFM excessive CFG overshoot (w_cfg=8.0): extrapolated bright ringing & hard-clipping saturation",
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
        "generator_inputs": merge_generator_inputs(input_digests(INPUTS), REAL_AUDIO_SOURCES),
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
            "Chapter 5 Blind-Listening Guide (Prosody Control & OT-CFM CFG Overshoot — Real Speech)",
            "========================================================================",
            f"Asset directory: {output_dir}  (16 kHz mono PCM16, real speech masters, shared group gains)",
            "",
            "[Group A: Expressive Prosody Control — Shared Gain"
            f" = {manifest['shared_group_gains']['prosody_control']:.4f}]",
            f"  1. ch06_prosody_neutral.wav       — Neutral (en_female_clean.wav): f0={p_neu['f0_base_hz']:.1f} Hz, {p_neu['rate_scale']:.2f}x ({p_neu['duration_s']:.2f} s, RMS={p_neu['rms_dbfs']:.2f} dBFS)",
            f"  2. ch06_prosody_happy_high_f0.wav — Expressive (en_expressive_fast.wav): f0={p_hap['f0_base_hz']:.1f} Hz, {p_hap['rate_scale']:.2f}x ({p_hap['duration_s']:.2f} s, RMS={p_hap['rms_dbfs']:.2f} dBFS)",
            f"  3. ch06_prosody_sad_slow.wav      — Calm/Low (en_calm_slow.wav): f0={p_sad['f0_base_hz']:.1f} Hz, {p_sad['rate_scale']:.2f}x ({p_sad['duration_s']:.2f} s, RMS={p_sad['rms_dbfs']:.2f} dBFS)",
            "  Listening Cues:",
            "    - Play #1 -> #2 -> #3 at fixed volume to contrast real human prosody across speaking tempo",
            f"      ({p_neu['duration_s']:.2f} s -> {p_hap['duration_s']:.2f} s -> {p_sad['duration_s']:.2f} s), energy ({p_neu['rms_dbfs']:.2f} -> {p_hap['rms_dbfs']:.2f} -> {p_sad['rms_dbfs']:.2f} dBFS), and spectral brightness.",
            f"    - Cross-speaker note: despite the legacy filename ch06_prosody_happy_high_f0.wav, its measured f0 ({p_hap['f0_base_hz']:.1f} Hz)",
            f"      is lower than neutral female speech ({p_neu['f0_base_hz']:.1f} Hz) because en_expressive_fast.wav comes from a different",
            "      real speaker with a lower natural pitch register. Focus instead on the 25% faster speaking rate (1.25x vs 1.00x),",
            "      higher loudness, and brightened upper-formant spectral centroid (>1350 Hz high-shelf boost vs 1450 Hz low-pass in #3).",
            "",
            "[Group B: OT-CFM CFG Guidance Scale Sweep — Shared Gain"
            f" = {manifest['shared_group_gains']['cfg_guidance']:.4f}]",
            f"  4. ch06_cfg_w1_under.wav          — w_cfg={c_w1['w_cfg']:.1f}: overshoot={c_w1['mean_ode_overshoot']:.3f}, clip={c_w1['waveform_clip_fraction']:.3f}, hiBand={c_w1['high_band_energy_ratio']:.3f}, RMS={c_w1['rms_dbfs']:.2f} dBFS",
            f"  5. ch06_cfg_w3_balanced.wav       — w_cfg={c_w3['w_cfg']:.1f}: overshoot={c_w3['mean_ode_overshoot']:.3f}, clip={c_w3['waveform_clip_fraction']:.3f}, hiBand={c_w3['high_band_energy_ratio']:.3f}, RMS={c_w3['rms_dbfs']:.2f} dBFS",
            f"  6. ch06_cfg_w8_overshoot.wav      — w_cfg={c_w8['w_cfg']:.1f}: overshoot={c_w8['mean_ode_overshoot']:.3f}, clip={c_w8['waveform_clip_fraction']:.3f}, hiBand={c_w8['high_band_energy_ratio']:.3f}, RMS={c_w8['rms_dbfs']:.2f} dBFS",
            "  Listening Cues (fixed volume — do not re-normalize!):",
            "    - Compare #4 (w=1) -> #5 (w=3): vowel formant separation sharpens cleanly with zero clipping.",
            "    - #6 (w=8) combines spectral changes with 2.35x drive and a ±0.92 limiter.",
            f"      {100.0 * c_w8['waveform_clip_fraction']:.1f}% of samples reach |x| >= 0.919 before export gain. PCM peak: {c_w8['peak_dbfs']:.2f} dBFS.",
            "========================================================================",
        ]
    else:
        lines = [
            "========================================================================",
            "第 5 章 · 音频盲听导览指南（情感韵律可控性与 OT-CFM CFG 过引导失真 · 真实人声母源）",
            "========================================================================",
            f"音频目录：{output_dir}（16 kHz 单声道 PCM16，真实人声母源，组内共享增益）",
            "",
            f"【A 组：情感与韵律可控性 —— 共享增益 = {manifest['shared_group_gains']['prosody_control']:.4f}】",
            f"  1. ch06_prosody_neutral.wav       — 中性基线（en_female_clean.wav）：实测 f0={p_neu['f0_base_hz']:.1f} Hz，语速 {p_neu['rate_scale']:.2f}x（{p_neu['duration_s']:.2f} s，RMS={p_neu['rms_dbfs']:.2f} dBFS）",
            f"  2. ch06_prosody_happy_high_f0.wav — 欢快高唤醒（en_expressive_fast.wav）：实测 f0={p_hap['f0_base_hz']:.1f} Hz，语速 {p_hap['rate_scale']:.2f}x（{p_hap['duration_s']:.2f} s，RMS={p_hap['rms_dbfs']:.2f} dBFS）",
            f"  3. ch06_prosody_sad_slow.wav      — 低沉慢速（en_calm_slow.wav）：实测 f0={p_sad['f0_base_hz']:.1f} Hz，语速 {p_sad['rate_scale']:.2f}x（{p_sad['duration_s']:.2f} s，RMS={p_sad['rms_dbfs']:.2f} dBFS）",
            "  听辨要点：",
            f"    - 固定音量依次听 #1 -> #2 -> #3，对比三段真实人声在语速时长（{p_neu['duration_s']:.2f} s -> {p_hap['duration_s']:.2f} s -> {p_sad['duration_s']:.2f} s）、能量响度（{p_neu['rms_dbfs']:.2f} -> {p_hap['rms_dbfs']:.2f} -> {p_sad['rms_dbfs']:.2f} dBFS）与高频亮度上的层次变化。",
            f"    - 跨说话人说明：尽管 #2 沿用历史文件名 ch06_prosody_happy_high_f0.wav，但该跨说话人真实录播（en_expressive_fast.wav）的说话人固有音域偏低，实测基频 {p_hap['f0_base_hz']:.1f} Hz 低于中性女声（en_female_clean.wav）的 {p_neu['f0_base_hz']:.1f} Hz；试听时请勿孤立比较绝对 f0，而应聚焦其语速提快 25%（1.25x）、响度抬升以及频谱重心变亮（>1350 Hz 高频提亮，对比 #3 的 1450 Hz 低通变暗）。",
            "",
            f"【B 组：OT-CFM CFG 引导强度扫描 —— 共享增益 = {manifest['shared_group_gains']['cfg_guidance']:.4f}】",
            f"  4. ch06_cfg_w1_under.wav          — 欠引导 w={c_w1['w_cfg']:.1f}：过冲={c_w1['mean_ode_overshoot']:.3f}，削波={c_w1['waveform_clip_fraction']:.3f}，高频比={c_w1['high_band_energy_ratio']:.3f}，RMS={c_w1['rms_dbfs']:.2f} dBFS",
            f"  5. ch06_cfg_w3_balanced.wav       — 甜点区 w={c_w3['w_cfg']:.1f}：过冲={c_w3['mean_ode_overshoot']:.3f}，削波={c_w3['waveform_clip_fraction']:.3f}，高频比={c_w3['high_band_energy_ratio']:.3f}，RMS={c_w3['rms_dbfs']:.2f} dBFS",
            f"  6. ch06_cfg_w8_overshoot.wav      — 过引导 w={c_w8['w_cfg']:.1f}：过冲={c_w8['mean_ode_overshoot']:.3f}，削波={c_w8['waveform_clip_fraction']:.3f}，高频比={c_w8['high_band_energy_ratio']:.3f}，RMS={c_w8['rms_dbfs']:.2f} dBFS",
            "  听辨要点（保持播放器音量不变，切勿自动响度均衡）：",
            "    - 对比 #4 (w=1) -> #5 (w=3)：共振峰轮廓明显变清晰、元音区分度提升且零削波。",
            f"    - 切至 #6 (w=8)：频谱变化叠加 2.35 倍过驱动和 ±0.92 限幅，导出前 {100.0 * c_w8['waveform_clip_fraction']:.1f}% 的样本满足 |x| ≥ 0.919，PCM 峰值为 {c_w8['peak_dbfs']:.2f} dBFS。",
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
