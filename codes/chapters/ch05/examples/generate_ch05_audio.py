"""Generate deterministic Chapter 5 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio
    .venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
    .venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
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

from codes.chapters.ch00.core.math_foundations import log_mel_spectrogram
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch00.real_audio_loader import (
    apply_edge_fade,
    load_real_audio,
    merge_generator_inputs,
)
from codes.chapters.ch05.core.s2st_waitk_diarize import cosine_similarity

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202605

ACTIVE_SPEECH_WINDOWS_MS = (
    (100, 520),
    (580, 980),
    (1120, 1560),
    (1640, 2040),
    (2120, 2460),
)

INPUTS = generator_inputs(__file__)
REAL_AUDIO_SOURCES = (
    "en_male_clean.wav",
    "en_female_clean.wav",
    "env_cafe_babble_real.wav",
)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch05_clean_speech_sim.wav",
    "ch05_noisy_snr5_sim.wav",
    "ch05_silence_halluc_trigger.wav",
    "ch05_speaker_a_ref.wav",
    "ch05_speaker_b_ref.wav",
    "ch05_overlap_two_talkers.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _place_real_speech_in_windows(
    source_name: str,
    n_samples: int,
    sample_rate: int,
    windows_ms: tuple[tuple[int, int], ...],
    *,
    offset_s: float = 0.0,
    window_fade_ms: float = 12.0,
    peak_target: float = 0.75,
) -> np.ndarray:
    """Slice real speech continuously across specified active windows with smooth window edges."""
    total_active = sum((stop - start) * (sample_rate // 1000) for start, stop in windows_ms)
    src = load_real_audio(
        source_name,
        target_sr=sample_rate,
        target_samples=total_active,
        offset_s=offset_s,
        do_remove_dc=True,
        fade_ms=0.0,
    )
    out = np.zeros(n_samples, dtype=np.float64)
    cursor = 0
    for start_ms, stop_ms in windows_ms:
        s0 = int(round((start_ms / 1000.0) * sample_rate))
        s1 = int(round((stop_ms / 1000.0) * sample_rate))
        seg_len = s1 - s0
        seg = src[cursor : cursor + seg_len].copy()
        cursor += seg_len
        seg = apply_edge_fade(seg, sample_rate, fade_ms=window_fade_ms)
        out[s0:s1] = seg
    peak = float(np.max(np.abs(out))) + 1e-12
    return peak_target * (out / peak)


def _calibrated_snr_noise(
    clean: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    active_mask: np.ndarray | None = None,
    active_snr_db: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Add real cafe babble noise calibrated to exact whole-clip (and optional active-window) SNR (dB)."""
    del rng  # deterministic real cafe babble master
    noise = load_real_audio(
        "env_cafe_babble_real.wav",
        target_sr=SAMPLE_RATE,
        target_samples=clean.size,
        offset_s=0.0,
        do_remove_dc=True,
        fade_ms=20.0,
    )

    e_sig_total = float(np.sum(clean ** 2)) + 1e-12
    if active_mask is not None and active_snr_db is not None:
        e_sig_act = float(np.sum(clean[active_mask] ** 2)) + 1e-12
        target_e_n_total = e_sig_total / (10.0 ** (snr_db / 10.0))
        target_e_n_act = e_sig_act / (10.0 ** (active_snr_db / 10.0))
        target_e_n_out = max(target_e_n_total - target_e_n_act, 1e-12)

        # Natural cafe babble already has ~80.4% energy inside active windows (vs 79.4% target),
        # so per-region scale factors differ by <3%; keep exact two-region energy calibration.
        e_n_act = float(np.sum(noise[active_mask] ** 2)) + 1e-12
        e_n_out = float(np.sum(noise[~active_mask] ** 2)) + 1e-12
        scale_act = math.sqrt(target_e_n_act / e_n_act)
        scale_out = math.sqrt(target_e_n_out / e_n_out)
        noise_scaled = np.where(active_mask, noise * scale_act, noise * scale_out)
        return clean + noise_scaled, noise_scaled

    e_noise_raw = float(np.sum(noise ** 2)) + 1e-12
    target_noise_energy = e_sig_total / (10.0 ** (snr_db / 10.0))
    noise_scaled = noise * math.sqrt(target_noise_energy / e_noise_raw)
    return clean + noise_scaled, noise_scaled


def _lowpass_room_hum_from_cafe(n_samples: int, sample_rate: int, target_rms: float = 0.0048) -> np.ndarray:
    """Create a realistic low-level ambient room floor by heavily low-passing real cafe ambience."""
    raw = load_real_audio(
        "env_cafe_babble_real.wav",
        target_sr=sample_rate,
        target_samples=n_samples,
        offset_s=0.80,
        do_remove_dc=True,
        fade_ms=0.0,
    )
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    lp = 1.0 / (1.0 + (freqs / 240.0) ** 4)
    lp[0] = 0.0
    hum = np.fft.irfft(spec * lp, n=n_samples)
    cur_rms = math.sqrt(float(np.mean(hum * hum))) + 1e-12
    hum = hum * (target_rms / cur_rms)
    return apply_edge_fade(hum, sample_rate, fade_ms=20.0)


def _speaker_spectral_embedding(sig: np.ndarray) -> np.ndarray:
    """Deterministic spectral-envelope speaker proxy embedding (mean log-Mel over active frames)."""
    lm = log_mel_spectrogram(sig, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
    frame_energy = np.mean(lm, axis=0)
    thresh = float(np.percentile(frame_energy, 55))
    active = lm[:, frame_energy >= thresh]
    emb = np.mean(active, axis=1)
    return emb - np.mean(emb)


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


def synthesize_all_ch05_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 5 WAVs + MANIFEST dict from real speech & noise masters."""
    rng = np.random.default_rng(SEED)

    # Group A: Clean speech (Speaker A: en_male_clean.wav), 5 dB SNR noisy speech (env_cafe_babble_real.wav),
    # and silence-hallucination probe
    clean_a = _place_real_speech_in_windows(
        "en_male_clean.wav",
        N_SAMPLES,
        SAMPLE_RATE,
        ACTIVE_SPEECH_WINDOWS_MS,
        offset_s=0.10,
        window_fade_ms=12.0,
        peak_target=0.75,
    )
    active_mask = np.zeros(N_SAMPLES, dtype=bool)
    for start_ms, stop_ms in ACTIVE_SPEECH_WINDOWS_MS:
        active_mask[start_ms * 16 : stop_ms * 16] = True

    noisy_snr5, noise_5db = _calibrated_snr_noise(
        clean_a,
        snr_db=5.0,
        rng=rng,
        active_mask=active_mask,
        active_snr_db=6.0,
    )
    measured_snr_db = 10.0 * math.log10(
        (float(np.mean(clean_a ** 2)) + 1e-12) / (float(np.mean(noise_5db ** 2)) + 1e-12)
    )

    # Silence hallucination trigger: brief 0.48 s real speech burst + 2.00 s low-level ambient room hum (~ -46 dBFS)
    brief_speech = _place_real_speech_in_windows(
        "en_male_clean.wav",
        N_SAMPLES,
        SAMPLE_RATE,
        ((80, 560),),
        offset_s=0.35,
        window_fade_ms=15.0,
        peak_target=0.75,
    )
    room_hum = _lowpass_room_hum_from_cafe(N_SAMPLES, SAMPLE_RATE, target_rms=0.0046)
    halluc_trigger = brief_speech + room_hum

    group_a_raw = {
        "ch05_clean_speech_sim.wav": clean_a,
        "ch05_noisy_snr5_sim.wav": noisy_snr5,
        "ch05_silence_halluc_trigger.wav": halluc_trigger,
    }
    group_a_peak = max(float(np.max(np.abs(s))) for s in group_a_raw.values())
    gain_a = round(0.85 / max(group_a_peak, 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Speaker A enrollment (different excerpt of en_male_clean.wav),
    # Speaker B enrollment (en_female_clean.wav), and 2-talker overlapping mixture
    spk_a_ref = load_real_audio(
        "en_male_clean.wav",
        target_sr=SAMPLE_RATE,
        target_samples=N_SAMPLES,
        offset_s=1.55,
        do_remove_dc=True,
        peak_normalize=0.75,
        fade_ms=20.0,
    )
    spk_b_ref = load_real_audio(
        "en_female_clean.wav",
        target_sr=SAMPLE_RATE,
        target_samples=N_SAMPLES,
        offset_s=0.10,
        do_remove_dc=True,
        peak_normalize=0.75,
        fade_ms=20.0,
    )

    # Overlap mixture: Speaker A talks [0.08, 1.62] s; Speaker B talks [0.92, 2.46] s
    # Two 40 ms pauses reduce the nominal 0.70 s span to 0.62 s of simultaneous speech.
    mix_a = _place_real_speech_in_windows(
        "en_male_clean.wav",
        N_SAMPLES,
        SAMPLE_RATE,
        ((80, 560), (620, 1100), (1140, 1620)),
        offset_s=0.20,
        window_fade_ms=12.0,
        peak_target=0.75,
    )
    mix_b = _place_real_speech_in_windows(
        "en_female_clean.wav",
        N_SAMPLES,
        SAMPLE_RATE,
        ((920, 1400), (1440, 1920), (1980, 2460)),
        offset_s=0.25,
        window_fade_ms=12.0,
        peak_target=0.75,
    )
    overlap_mix = 0.72 * mix_a + 0.72 * mix_b

    group_b_raw = {
        "ch05_speaker_a_ref.wav": spk_a_ref,
        "ch05_speaker_b_ref.wav": spk_b_ref,
        "ch05_overlap_two_talkers.wav": overlap_mix,
    }
    group_b_peak = max(float(np.max(np.abs(s))) for s in group_b_raw.values())
    gain_b = round(0.85 / max(group_b_peak, 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Compute speaker cosine similarity diagnostics for MANIFEST
    emb_clean_a = _speaker_spectral_embedding(group_a["ch05_clean_speech_sim.wav"])
    emb_a_ref = _speaker_spectral_embedding(group_b["ch05_speaker_a_ref.wav"])
    emb_b_ref = _speaker_spectral_embedding(group_b["ch05_speaker_b_ref.wav"])
    cos_a_vs_a = round(cosine_similarity(emb_clean_a, emb_a_ref), 4)
    cos_a_vs_b = round(cosine_similarity(emb_clean_a, emb_b_ref), 4)
    cos_ref_ab = round(cosine_similarity(emb_a_ref, emb_b_ref), 4)

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch05_clean_speech_sim.wav": ("asr_snr_halluc", gain_a, "16 kHz real English male speech across 5 active windows (Speaker A, en_male_clean.wav, f0~122 Hz)"),
        "ch05_noisy_snr5_sim.wav": ("asr_snr_halluc", gain_a, "Speaker A real speech corrupted with real cafe babble (env_cafe_babble_real.wav) at exact 5.00 dB whole-clip / 6.00 dB active-window SNR"),
        "ch05_silence_halluc_trigger.wav": ("asr_snr_halluc", gain_a, "0.48 s real speech at 0.08-0.56 s followed by 2.00 s low-level ambient room floor (AED silence-hallucination trigger)"),
        "ch05_speaker_a_ref.wav": ("speaker_overlap_diarize", gain_b, "Speaker A real enrollment reference (en_male_clean.wav, distinct excerpt, f0~122 Hz)"),
        "ch05_speaker_b_ref.wav": ("speaker_overlap_diarize", gain_b, "Speaker B real enrollment reference (en_female_clean.wav, f0~200 Hz)"),
        "ch05_overlap_two_talkers.wav": ("speaker_overlap_diarize", gain_b, "Real two-talker cocktail-party mixture (Speaker A [0.08-1.62s] + Speaker B [0.92-2.46s], 0.70 s span, 0.62 s simultaneous speech)"),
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
        if fname == "ch05_noisy_snr5_sim.wav":
            entry["target_snr_db"] = 5.0
            entry["measured_snr_db"] = round(measured_snr_db, 4)
        elif fname == "ch05_silence_halluc_trigger.wav":
            tail = sig[int(0.70 * SAMPLE_RATE):]
            tail_rms, _ = _signal_stats(tail)
            entry["silence_tail_rms_dbfs"] = tail_rms
        elif fname == "ch05_overlap_two_talkers.wav":
            entry["overlap_window_s"] = [0.92, 1.62]
            entry["overlap_window_duration_s"] = 0.70
            entry["overlap_duration_s"] = 0.62
        files_meta.append(entry)

    manifest = {
        "generator_inputs": merge_generator_inputs(input_digests(INPUTS), REAL_AUDIO_SOURCES),
        "schema_version": "1.0",
        "chapter": "ch05",
        "generator": "codes/chapters/ch05/examples/generate_ch05_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "asr_snr_halluc": gain_a,
            "speaker_overlap_diarize": gain_b,
        },
        "speaker_verification_diagnostics": {
            "cos_clean_a_vs_ref_a": cos_a_vs_a,
            "cos_clean_a_vs_ref_b": cos_a_vs_b,
            "cos_ref_a_vs_ref_b": cos_ref_ab,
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
    wav_bytes_map, manifest = synthesize_all_ch05_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch05_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(output_dir: Path = AUDIO_DIR, *, lang: str = "zh") -> str:
    """Format a structured blind-listening guide for Chapter 4 (package ch05) audio demos (zero WAV changes)."""
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists():
        manifest = strict_json_loads(manifest_path.read_bytes())
    else:
        _, manifest = synthesize_all_ch05_assets()

    by_name = {item["filename"]: item for item in manifest["files"]}
    sv = manifest["speaker_verification_diagnostics"]
    noisy = by_name["ch05_noisy_snr5_sim.wav"]
    halluc = by_name["ch05_silence_halluc_trigger.wav"]
    ovl = by_name["ch05_overlap_two_talkers.wav"]
    ovl_w = ovl["overlap_window_s"]

    if lang == "en":
        lines = [
            "========================================================================",
            "Chapter 4 Blind-Listening Guide (ASR Noise, Hallucination & Overlap — Real Speech)",
            "========================================================================",
            f"Asset directory: {output_dir}  (16 kHz mono PCM16, 2.56 s/clip, shared group gains)",
            "",
            "[Group A: ASR Noise & Silence Hallucination — Shared Gain"
            f" = {manifest['shared_group_gains']['asr_snr_halluc']:.4f}]",
            "  1. ch05_clean_speech_sim.wav        — Clean real Speaker A (en_male_clean.wav, f0~122 Hz, 5 windows across 0.10–2.46 s)",
            f"  2. ch05_noisy_snr5_sim.wav          — Same speech + real cafe babble (env_cafe_babble_real.wav), {noisy['measured_snr_db']:.1f} dB SNR",
            f"  3. ch05_silence_halluc_trigger.wav  — Brief real speech [0.08–0.56 s] + 2.00 s ambient room floor ({halluc['silence_tail_rms_dbfs']:.2f} dBFS)",
            "  Listening Cues:",
            "    - Compare #1 vs #2 at fixed volume: real multi-talker cafe babble masks consonant onsets & high formants.",
            "    - In #3, listen past 0.60 s: steady low-level room ambience keeps low-energy frames non-zero,",
            "      a test condition for possible AED silence hallucinations (see E04-08 AUDIORATIO collapse & subspace projection).",
            "",
            "[Group B: Speaker Verification & Two-Talker Overlap — Shared Gain"
            f" = {manifest['shared_group_gains']['speaker_overlap_diarize']:.4f}]",
            "  4. ch05_speaker_a_ref.wav           — Real Speaker A enrollment (en_male_clean.wav, distinct excerpt, f0~122 Hz)",
            "  5. ch05_speaker_b_ref.wav           — Real Speaker B enrollment (en_female_clean.wav, f0~200 Hz)",
            f"  6. ch05_overlap_two_talkers.wav     — Real cocktail-party mix: Spk A [0.08–1.62 s] + Spk B [0.92–2.46 s]",
            f"                                        Central overlap window [{ovl_w[0]:.2f}–{ovl_w[1]:.2f} s] (span 0.70 s, simultaneous speech {ovl['overlap_duration_s']:.2f} s)",
            "  Listening Cues & Objective Diagnostics:",
            f"    - Proxy spectral cosine: cos(A_clean, A_ref)={sv['cos_clean_a_vs_ref_a']:.4f} vs"
            f" cos(A_clean, B_ref)={sv['cos_clean_a_vs_ref_b']:.4f} (gap={sv['cos_clean_a_vs_ref_a'] - sv['cos_clean_a_vs_ref_b']:.4f}).",
            f"    - Focus on [{ovl_w[0]:.2f}–{ovl_w[1]:.2f} s] in #6: A pauses at 1.10–1.14 s and B at 1.40–1.44 s.",
            "      During simultaneous speech, a single-label system necessarily misses one speaker (E04-17).",
            "========================================================================",
        ]
    else:
        lines = [
            "========================================================================",
            "第 4 章 · 音频盲听导览指南（ASR 噪声、静音幻觉与双人重叠对话 · 真实录音母源）",
            "========================================================================",
            f"音频目录：{output_dir}（16 kHz 单声道 PCM16，每条 2.56 s，组内共享增益）",
            "",
            f"【A 组：ASR 信噪比退化与静音幻觉诱发 —— 共享增益 = {manifest['shared_group_gains']['asr_snr_halluc']:.4f}】",
            "  1. ch05_clean_speech_sim.wav        — 干净真实说话人 A（en_male_clean.wav，f0≈122 Hz，0.10–2.46 s 五窗口）",
            f"  2. ch05_noisy_snr5_sim.wav          — 叠加真实咖啡馆多人喧闹噪声（env_cafe_babble_real.wav），全段 SNR = {noisy['measured_snr_db']:.1f} dB",
            f"  3. ch05_silence_halluc_trigger.wav  — 0.08–0.56 s 短语音 + 2.00 s 低电平房间环境底噪（尾段 {halluc['silence_tail_rms_dbfs']:.2f} dBFS）",
            "  听辨要点：",
            "    - 固定音量对比 #1 与 #2：关注真实多人背景喧闹如何掩蔽辅音起音爆发与高共振峰。",
            "    - 细听 #3 的 0.60 s 之后：持续微弱环境底噪容易诱发 AED 静音幻觉（对应 E04-08 注意力探针与正交投影）。",
            "",
            f"【B 组：声纹验证与双说话人鸡尾酒会重叠 —— 共享增益 = {manifest['shared_group_gains']['speaker_overlap_diarize']:.4f}】",
            "  4. ch05_speaker_a_ref.wav           — 真实说话人 A 注册参考（en_male_clean.wav 另一句段，f0≈122 Hz）",
            "  5. ch05_speaker_b_ref.wav           — 真实说话人 B 注册参考（en_female_clean.wav，f0≈200 Hz）",
            f"  6. ch05_overlap_two_talkers.wav     — 真实双人重叠混合：A [0.08–1.62 s] + B [0.92–2.46 s]",
            f"                                        中段重叠窗口 [{ovl_w[0]:.2f}–{ovl_w[1]:.2f} s]（跨度 0.70 s，同时发声 {ovl['overlap_duration_s']:.2f} s）",
            "  听辨要点与客观诊断：",
            f"    - 谱包络声纹余弦：cos(A_clean, A_ref)={sv['cos_clean_a_vs_ref_a']:.4f} vs"
            f" cos(A_clean, B_ref)={sv['cos_clean_a_vs_ref_b']:.4f}（分离间隔 {sv['cos_clean_a_vs_ref_a'] - sv['cos_clean_a_vs_ref_b']:.4f}）。",
            f"    - 重点听 #6 的 [{ovl_w[0]:.2f}–{ovl_w[1]:.2f} s]：A 在 1.10～1.14 s 停顿，B 在 1.40～1.44 s 停顿。",
            "      传统单人聚类每帧只能指派 1 人，必然产生不可突破的 DER 漏检地板（对应 E04-16 / E04-17）。",
            "========================================================================",
        ]
    return "\n".join(lines)


ROOT = Path(__file__).resolve().parents[4]


def _is_canonical_audio_dir(path: Path) -> bool:
    resolved = path.resolve()
    assets_audio = (ROOT / "assets" / "audio").resolve()
    if resolved == assets_audio or assets_audio in resolved.parents:
        return True
    chapters_root = (ROOT / "codes" / "chapters").resolve()
    if chapters_root in resolved.parents:
        rel_parts = resolved.relative_to(chapters_root).parts
        if "audio" in rel_parts:
            return True
    return False


def _render_custom_html_player(chapter: str, title_zh: str, title_en: str, entries: list[dict], params: dict) -> str:
    """Render a self-contained offline bilingual HTML player (zero CDN, zero auto-start, .vol-warn)."""
    cards_html = []
    rows_html = []
    for e in entries:
        fname = html.escape(e["filename"])
        grp = html.escape(e["group"])
        desc = html.escape(e["description"])
        metric_pairs = [
            f"rms={e['rms_dbfs']:.2f} dBFS",
            f"peak={e['peak_dbfs']:.2f} dBFS",
            f"gain={e['export_gain']:.4f}",
        ]
        for k in ("target_snr_db", "measured_snr_db", "target_sir_db", "measured_sir_db"):
            if k in e:
                metric_pairs.append(f"{k}={e[k]}")
        metrics_str = html.escape(", ".join(metric_pairs))
        cards_html.append(
            f'<div class="card"><div class="meta"><strong>{fname}</strong> <span class="tag">{grp}</span></div>'
            f'<p class="desc">{desc}</p>'
            f'<audio controls preload="metadata" src="{fname}"></audio>'
            f'<div class="metrics">{metrics_str}</div></div>'
        )
        rows_html.append(
            f"<tr><td>{fname}</td><td>{grp}</td><td>{e['export_gain']:.4f}</td>"
            f"<td>{e['rms_dbfs']:.2f}</td><td>{e['peak_dbfs']:.2f}</td>"
            f"<td>{metrics_str}</td></tr>"
        )
    params_json = html.escape(json.dumps(params, ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>{html.escape(chapter.upper())} Custom Audio Lab</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1e293b;background:#f8fafc;line-height:1.5}}
header{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
h1{{font-size:1.35rem;margin:0}}
button{{padding:6px 12px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer}}
.vol-warn{{background:#fef3c7;border-left:4px solid #d97706;padding:10px 14px;border-radius:4px;margin-bottom:16px;font-size:0.95rem}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;margin-bottom:12px}}
.meta{{display:flex;justify-content:space-between;align-items:center;gap:8px}}
.tag{{font-size:0.75rem;background:#e0f2fe;color:#0369a1;padding:2px 8px;border-radius:999px}}
.desc{{margin:6px 0;font-size:0.9rem;color:#475569}}
.metrics{{font-family:ui-monospace,monospace;font-size:0.8rem;color:#334155;margin-top:6px}}
audio{{width:100%;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#fff;margin-top:16px;font-size:0.85rem}}
th,td{{border:1px solid #e2e8f0;padding:6px 8px;text-align:left}}
th{{background:#f1f5f9}}
</style>
</head>
<body>
<header>
<h1 id="page-title">{html.escape(title_zh)}</h1>
<button id="lang-btn" type="button">English</button>
</header>
<div class="vol-warn" id="vol-warn">安全提示：请先将设备音量调低再手动点击播放；本页不启用自动播放，所有对比音轨共用组内导出增益。</div>
<p class="desc"><strong id="param-label">参数：</strong><code>{params_json}</code></p>
{''.join(cards_html)}
<h2 id="tbl-title" style="font-size:1.05rem;margin-top:20px">实测物理指标表</h2>
<table>
<thead><tr><th>File</th><th>Group</th><th>Gain</th><th>RMS (dBFS)</th><th>Peak (dBFS)</th><th>Measured Metrics</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
<script>
(function(){{
  var qs = new URLSearchParams(window.location.search);
  var lang = qs.get("lang") === "en" ? "en" : "zh";
  var copy = {{
    zh: {{
      title: {json.dumps(title_zh, ensure_ascii=False)},
      btn: "English",
      warn: "安全提示：请先将设备音量调低再手动点击播放；本页不启用自动播放，所有对比音轨共用组内导出增益。",
      param: "参数：",
      tbl: "实测物理指标表"
    }},
    en: {{
      title: {json.dumps(title_en, ensure_ascii=False)},
      btn: "中文",
      warn: "Safety notice: Start at low device volume before clicking play. Playback is manual-click only and all paired tracks share one group export gain.",
      param: "Parameters: ",
      tbl: "Measured Physical Metrics"
    }}
  }};
  function apply(){{
    var c = copy[lang];
    document.documentElement.lang = lang;
    document.getElementById("page-title").textContent = c.title;
    document.getElementById("lang-btn").textContent = c.btn;
    document.getElementById("vol-warn").textContent = c.warn;
    document.getElementById("param-label").textContent = c.param;
    document.getElementById("tbl-title").textContent = c.tbl;
  }}
  document.getElementById("lang-btn").addEventListener("click", function(){{
    lang = lang === "zh" ? "en" : "zh";
    apply();
  }});
  apply();
}})();
</script>
</body>
</html>
"""


def generate_custom_ch05(
    out_dir: Path,
    *,
    custom_snr_db: float | None,
    custom_sir_db: float | None,
) -> dict:
    """Generate parameterized ch05 trial WAVs (SNR / SIR), MANIFEST.json, and offline bilingual index.html."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if custom_snr_db is None and custom_sir_db is None:
        custom_snr_db = 5.0
        custom_sir_db = 0.0

    rng = np.random.default_rng(SEED)
    files_written: list[dict] = []
    shared_gains: dict[str, float] = {}

    if custom_snr_db is not None:
        clean_a = _place_real_speech_in_windows(
            "en_male_clean.wav",
            N_SAMPLES,
            SAMPLE_RATE,
            ACTIVE_SPEECH_WINDOWS_MS,
            offset_s=0.10,
            window_fade_ms=12.0,
            peak_target=0.75,
        )
        noisy_sig, noise_vec = _calibrated_snr_noise(clean_a, snr_db=float(custom_snr_db), rng=rng)
        clean_a = fade_edges(clean_a, SAMPLE_RATE)
        noisy_sig = fade_edges(noisy_sig, SAMPLE_RATE)
        measured_snr = 10.0 * math.log10(
            (float(np.mean(clean_a ** 2)) + 1e-12) / (float(np.mean(noise_vec ** 2)) + 1e-12)
        )
        peak_a = max(float(np.max(np.abs(clean_a))), float(np.max(np.abs(noisy_sig))), 1e-12)
        gain_a = round(0.85 / peak_a, 6)
        shared_gains["asr_snr_custom"] = gain_a

        snr_tag = f"{custom_snr_db:+.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
        for fname, sig_raw, desc, extra in (
            (
                "ref_baseline.wav",
                clean_a,
                "Baseline clean real Speaker A English male speech (en_male_clean.wav).",
                {},
            ),
            (
                f"custom_snr_{snr_tag}db.wav",
                noisy_sig,
                f"Speaker A real speech with real cafe babble at {custom_snr_db:.1f} dB target whole-clip SNR.",
                {"target_snr_db": float(custom_snr_db), "measured_snr_db": round(measured_snr, 4)},
            ),
        ):
            sig = sig_raw * gain_a
            raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
            (out_dir / fname).write_bytes(raw_bytes)
            rms_db, peak_db = _signal_stats(sig)
            files_written.append({
                "filename": fname,
                "group": "asr_snr_custom",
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
                "description": desc,
                **extra,
            })

    if custom_sir_db is not None:
        mix_a = _place_real_speech_in_windows(
            "en_male_clean.wav",
            N_SAMPLES,
            SAMPLE_RATE,
            ((80, 560), (620, 1100), (1140, 1620)),
            offset_s=0.20,
            window_fade_ms=12.0,
            peak_target=0.75,
        )
        mix_b = _place_real_speech_in_windows(
            "en_female_clean.wav",
            N_SAMPLES,
            SAMPLE_RATE,
            ((920, 1400), (1440, 1920), (1980, 2460)),
            offset_s=0.25,
            window_fade_ms=12.0,
            peak_target=0.75,
        )
        # Scale Speaker B so whole-clip Speaker-A-to-Speaker-B power ratio equals custom_sir_db
        p_a = float(np.mean(mix_a ** 2)) + 1e-12
        p_b = float(np.mean(mix_b ** 2)) + 1e-12
        b_scale_0db = math.sqrt(p_a / p_b)
        b_scale = math.sqrt(p_a / (p_b * (10.0 ** (float(custom_sir_db) / 10.0))))
        mix_a_ref = fade_edges(0.72 * mix_a + 0.72 * (mix_b * b_scale_0db), SAMPLE_RATE)
        mix_b_scaled = mix_b * b_scale
        mix_trial = fade_edges(0.72 * mix_a + 0.72 * mix_b_scaled, SAMPLE_RATE)
        measured_sir = 10.0 * math.log10(
            (float(np.mean((0.72 * mix_a) ** 2)) + 1e-12)
            / (float(np.mean((0.72 * mix_b_scaled) ** 2)) + 1e-12)
        )
        peak_b = max(float(np.max(np.abs(mix_a_ref))), float(np.max(np.abs(mix_trial))), 1e-12)
        gain_b = round(0.85 / peak_b, 6)
        shared_gains["speaker_overlap_sir_custom"] = gain_b

        ref_sir_name = "ref_overlap_0db.wav" if custom_snr_db is not None else "ref_baseline.wav"
        sir_tag = f"{custom_sir_db:+.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
        for fname, sig_raw, desc, extra in (
            (
                ref_sir_name,
                mix_a_ref,
                "Equal-weight two-talker overlap baseline (Speaker A + Speaker B).",
                {"target_sir_db": 0.0, "measured_sir_db": round(10.0 * math.log10((float(np.mean((0.72 * mix_a) ** 2)) + 1e-12) / (float(np.mean((0.72 * mix_b * b_scale_0db) ** 2)) + 1e-12)), 4)},
            ),
            (
                f"custom_sir_{sir_tag}db.wav",
                mix_trial,
                f"Two-talker cocktail-party overlap scaled to {custom_sir_db:.1f} dB Speaker-A/Speaker-B SIR.",
                {"target_sir_db": float(custom_sir_db), "measured_sir_db": round(measured_sir, 4)},
            ),
        ):
            sig = sig_raw * gain_b
            raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
            (out_dir / fname).write_bytes(raw_bytes)
            rms_db, peak_db = _signal_stats(sig)
            files_written.append({
                "filename": fname,
                "group": "speaker_overlap_sir_custom",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "sample_width_bytes": 2,
                "n_samples": int(sig.size),
                "duration_s": round(sig.size / SAMPLE_RATE, 4),
                "export_gain": gain_b,
                "rms_dbfs": rms_db,
                "peak_dbfs": peak_db,
                "bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "description": desc,
                **extra,
            })

    custom_params = {
        "custom_snr_db": custom_snr_db,
        "custom_sir_db": custom_sir_db,
    }
    manifest = {
        "schema_version": "1.0",
        "chapter": "ch05",
        "mode": "custom_parameterized",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "license": "MIT code + Public Domain Mark 1.0 real speech & cafe ambience masters",
        "generator": "codes/chapters/ch05/examples/generate_ch05_audio.py",
        "generator_inputs": merge_generator_inputs(input_digests(INPUTS), REAL_AUDIO_SOURCES),
        "custom_parameters": custom_params,
        "shared_group_gains": shared_gains,
        "files": files_written,
    }
    write_json_report(out_dir / MANIFEST_NAME, manifest)
    html_doc = _render_custom_html_player(
        chapter="ch05",
        title_zh="第 5 章参数化音频实验台：语音带噪声 SNR 与双人重叠 SIR",
        title_en="Chapter 5 Parameterized Audio Lab: Speech-Band Noise SNR & Overlap SIR",
        entries=files_written,
        params=custom_params,
    )
    (out_dir / "index.html").write_text(html_doc, encoding="utf-8", newline="\n")
    return {
        "destination": out_dir.as_posix(),
        "mode": "custom_parameterized",
        "files": len(files_written),
        "custom_parameters": custom_params,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide with timestamps")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--custom-snr-db", type=float, default=None, help="Calibrated whole-clip SNR in dB [-10.0, 30.0]")
    parser.add_argument("--custom-sir-db", type=float, default=None, help="Speaker A-to-B overlap SIR in dB [-12.0, 12.0]")
    parser.add_argument("--custom-out", type=Path, default=None, help="Output dir for custom trial WAVs/MANIFEST/index.html")
    args = parser.parse_args(argv)

    has_custom = (
        (args.custom_snr_db is not None)
        or (args.custom_sir_db is not None)
        or (args.custom_out is not None)
    )
    if args.check and has_custom:
        parser.error("--check verifies canonical assets only and cannot be combined with --custom-* flags.")
    if has_custom:
        if args.custom_snr_db is not None and (
            not math.isfinite(args.custom_snr_db) or not (-10.0 <= args.custom_snr_db <= 30.0)
        ):
            parser.error(f"--custom-snr-db must be finite and in [-10.0, 30.0] dB (got {args.custom_snr_db}).")
        if args.custom_sir_db is not None and (
            not math.isfinite(args.custom_sir_db) or not (-12.0 <= args.custom_sir_db <= 12.0)
        ):
            parser.error(f"--custom-sir-db must be finite and in [-12.0, 12.0] dB (got {args.custom_sir_db}).")
        default_tmp = Path(tempfile.gettempdir()) / "omni_custom_audio" / "ch05"
        out_dir = (args.custom_out or default_tmp).resolve()
        if _is_canonical_audio_dir(out_dir):
            parser.error(
                "Refusing to write --custom-* trial WAVs into canonical repository audio directory; "
                "pass a /tmp or scratch path via --custom-out."
            )
        summary = generate_custom_ch05(
            out_dir,
            custom_snr_db=args.custom_snr_db,
            custom_sir_db=args.custom_sir_db,
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.guide:
        print(format_listening_guide(args.output_dir, lang=args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch05 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    sv = manifest["speaker_verification_diagnostics"]
    print(
        f"  Speaker proxy cosine: A-clean vs A-ref={sv['cos_clean_a_vs_ref_a']:.4f} "
        f"| A-clean vs B-ref={sv['cos_clean_a_vs_ref_b']:.4f} | A-ref vs B-ref={sv['cos_ref_a_vs_ref_b']:.4f}"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<32} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
