"""Generate 6 deterministic Chapter 16 audio demonstrations + MANIFEST.json (zero GPU).

All 6 WAV clips share one explicit group export gain (no per-file peak normalization)
so relative loudness and spectral distortion differences are faithfully preserved:
  1. ch16_ref_clean_phrase.wav         - Clean 16 kHz vowel-formant reference phrase
  2. ch16_discrete_low_bitrate_buzz.wav - Coarse low-bitrate single-VQ buzz & staircase formants
  3. ch16_cont_ar_drift_no_sigma.wav    - Continuous AR exposure-bias drift without sigma-VAE
  4. ch16_cont_ar_sigma_vae_stable.wav  - sigma-VAE stabilized continuous latent trajectory
  5. ch16_discrete_diff_2step.wav       - 2-step absorbing-mask discrete diffusion (choppy glitches)
  6. ch16_discrete_diff_8step.wav       - 8-step absorbing-mask discrete diffusion refinement

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
    .venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --guide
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

from codes.chapters.ch00.core.math_foundations import log_mel_spectrogram
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch16.core.discrete_diffusion_toy import (
    continuous_ar_exposure_bias_rollout,
    discrete_diffusion_iterative_unmask,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
LATENT_FPS = 25  # 40 ms frame rate (64 frames across 2.56 s)
N_FRAMES = int(round(DURATION_S * LATENT_FPS))  # 64
SEED = 202615

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch16_ref_clean_phrase.wav",
    "ch16_discrete_low_bitrate_buzz.wav",
    "ch16_cont_ar_drift_no_sigma.wav",
    "ch16_cont_ar_sigma_vae_stable.wav",
    "ch16_discrete_diff_2step.wav",
    "ch16_discrete_diff_8step.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)

# 12 canonical formant-pitch clusters covering the 5-vowel continuous speech manifold
# Each row: (f0_hz, F1_hz, F2_hz, F3_hz, spectral_tilt_exp)
CLUSTER_CENTERS = np.array(
    [
        [124.0, 730.0, 1090.0, 2440.0, 0.80],  # 0: /a/ low
        [136.0, 680.0, 1260.0, 2490.0, 0.80],  # 1: /a->i/ glide
        [148.0, 480.0, 1780.0, 2760.0, 0.78],  # 2: /i/ onset
        [156.0, 290.0, 2260.0, 2990.0, 0.76],  # 3: /i/ nucleus
        [152.0, 410.0, 2050.0, 2730.0, 0.78],  # 4: /i->e/ glide
        [144.0, 530.0, 1840.0, 2480.0, 0.80],  # 5: /e/ nucleus
        [138.0, 460.0, 1460.0, 2380.0, 0.82],  # 6: /e->u/ glide
        [132.0, 320.0, 910.0, 2260.0, 0.85],   # 7: /u/ nucleus
        [128.0, 390.0, 880.0, 2310.0, 0.84],   # 8: /u->o/ glide
        [122.0, 560.0, 850.0, 2400.0, 0.82],   # 9: /o/ nucleus
        [116.0, 620.0, 960.0, 2420.0, 0.83],   # 10: /o/ cadence
        [112.0, 690.0, 1050.0, 2430.0, 0.84],  # 11: /o->a/ release
    ],
    dtype=np.float64,
)


def _build_reference_latent_and_tokens() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth 64-frame (25 Hz) acoustic latent trajectory [f0, F1, F2, F3, tilt],
    discrete cluster token sequence (0..11), and smooth syllabic amplitude envelope.
    """
    # Token trajectory traverses the 5-vowel phrase smoothly across 64 frames
    token_path = np.round(np.linspace(0.0, 11.0, N_FRAMES)).astype(np.int64)
    # Add gentle expressive melodic undulation across 5 syllables
    frame_t = np.arange(N_FRAMES, dtype=np.float64) / LATENT_FPS
    z_ref = CLUSTER_CENTERS[token_path].copy()
    z_ref[:, 0] += 8.0 * np.sin(2.0 * math.pi * 1.25 * frame_t)
    z_ref[:, 1] += 22.0 * np.sin(2.0 * math.pi * 0.9 * frame_t)
    z_ref[:, 2] += 45.0 * np.cos(2.0 * math.pi * 0.8 * frame_t)

    # 5-syllable raised-cosine energy envelope across 2.56 s
    sample_t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    syllable_windows = (
        (0.08, 0.52),
        (0.58, 1.02),
        (1.08, 1.52),
        (1.58, 2.02),
        (2.08, 2.48),
    )
    env = np.zeros(N_SAMPLES, dtype=np.float64)
    for s_start, s_end in syllable_windows:
        mask = (sample_t >= s_start) & (sample_t <= s_end)
        u = (sample_t[mask] - s_start) / (s_end - s_start)
        env[mask] = np.sin(math.pi * u) ** 0.8
    return z_ref, token_path, env


def _render_waveform_from_latent(
    z_frames: np.ndarray,
    env: np.ndarray,
    *,
    buzz_amount: float = 0.0,
    drift_roughness: np.ndarray | None = None,
    seed_offset: int = 0,
) -> np.ndarray:
    """Synthesize a 16 kHz mono harmonic-formant waveform from 25 Hz latent frames
    [f0, F1, F2, F3, spectral_tilt].
    """
    rng = np.random.default_rng(SEED + seed_offset)
    frame_idx = np.linspace(0.0, N_FRAMES - 1, N_SAMPLES, dtype=np.float64)
    grid_f = np.arange(N_FRAMES, dtype=np.float64)

    f0_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 0]), 65.0, 420.0)
    f1_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 1]), 180.0, 1500.0)
    f2_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 2]), 550.0, 3400.0)
    f3_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 3]), 1600.0, 4500.0)
    tilt_s = np.clip(np.interp(frame_idx, grid_f, z_frames[:, 4]), 0.30, 1.40)

    phase = 2.0 * math.pi * np.cumsum(f0_s) / SAMPLE_RATE
    sig = np.zeros(N_SAMPLES, dtype=np.float64)
    bw1, bw2, bw3 = 85.0, 115.0, 175.0

    for h in range(1, 25):
        fh = h * f0_s
        spec_env = (
            1.0 / (1.0 + ((fh - f1_s) / bw1) ** 2)
            + 0.85 / (1.0 + ((fh - f2_s) / bw2) ** 2)
            + 0.55 / (1.0 + ((fh - f3_s) / bw3) ** 2)
        )
        sig += (spec_env / (float(h) ** tilt_s)) * np.sin(h * phase)

    if buzz_amount > 0.0:
        # Simulate coarse VQ spectral quantization buzz (high-frequency harmonic aliasing + staircase)
        q_steps = 12.0
        sig_q = np.round(sig * q_steps) / q_steps
        buzz_hf = np.sin(26.0 * phase) * 0.22 + np.sin(31.0 * phase) * 0.16
        sig = (1.0 - buzz_amount) * sig + buzz_amount * (sig_q + buzz_hf)

    if drift_roughness is not None:
        rough_s = np.interp(frame_idx, grid_f, drift_roughness)
        white = rng.standard_normal(N_SAMPLES)
        # Band-limited metallic artifact proportional to off-manifold latent error
        hp = np.diff(white, prepend=white[0])
        sig = sig + rough_s * (0.28 * hp + 0.35 * np.sin(19.0 * phase))

    sig = sig * env
    # Soft saturation guard mimicking neural decoder tanh output bound
    return np.tanh(sig * 0.38)


def _log_mel_rmse(ref: np.ndarray, test: np.ndarray) -> float:
    lm_ref = log_mel_spectrogram(ref, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
    lm_tst = log_mel_spectrogram(test, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
    return float(np.sqrt(np.mean((lm_tst - lm_ref) ** 2)))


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


def quantization_controls() -> dict[str, np.ndarray]:
    """Render a two-factor comparison from one latent trajectory and envelope."""
    z_ref, token_path, env = _build_reference_latent_and_tokens()
    coarse_ids = (token_path[::2] // 3) * 3
    coarse = np.repeat(CLUSTER_CENTERS[coarse_ids], 2, axis=0)[:N_FRAMES]
    return {
        "reference": _render_waveform_from_latent(z_ref, env),
        "coarse_only": _render_waveform_from_latent(coarse, env),
        "buzz_only": _render_waveform_from_latent(z_ref, env, buzz_amount=0.65),
        "coarse_plus_buzz": _render_waveform_from_latent(coarse, env, buzz_amount=0.65),
    }


def synthesize_all_ch16_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 16 WAVs + MANIFEST dict in memory."""
    z_ref, token_path, env = _build_reference_latent_and_tokens()

    controls = quantization_controls()
    wav_ref = controls["reference"]
    wav_disc_buzz = controls["coarse_plus_buzz"]

    # Standardize latent sequence for continuous AR rollout (sigma-VAE vs no sigma-VAE)
    z_mean = np.mean(z_ref, axis=0, keepdims=True)
    z_std = np.std(z_ref, axis=0, keepdims=True) + 1e-6
    z_norm = (z_ref - z_mean) / z_std

    # 3. Continuous AR exposure-bias drift WITHOUT sigma-VAE (sigma_train_inj = 0.0)
    roll_no_sig = continuous_ar_exposure_bias_rollout(
        z_norm,
        transition_a=0.96,
        feedback_gain=0.11,
        sigma_train_inj=0.0,
        step_noise_std=0.025,
        n_trials=8,
        seed=SEED + 3,
    )
    z_drift_norm = np.asarray(roll_no_sig["sample_trajectory"], dtype=np.float64)
    # Clamp latent excursion moderately so waveform remains audible while clearly warped
    drift_err_frame = np.linalg.norm(z_drift_norm - z_norm, axis=-1)
    z_drift = z_mean + np.clip(z_drift_norm, -3.5, 3.5) * z_std
    # Off-manifold decoder distortion triggers once error exits the narrow unregularized manifold
    roughness_drift = np.clip((drift_err_frame - 0.18) / 2.2, 0.0, 1.35)
    wav_ar_drift = _render_waveform_from_latent(
        z_drift, env, drift_roughness=roughness_drift, seed_offset=3
    )

    # 4. sigma-VAE stabilized continuous AR trajectory (sigma_train_inj = 0.40)
    roll_sigma = continuous_ar_exposure_bias_rollout(
        z_norm,
        transition_a=0.96,
        feedback_gain=0.11,
        sigma_train_inj=0.40,
        step_noise_std=0.025,
        n_trials=8,
        seed=SEED + 3,
    )
    z_stab_norm = np.asarray(roll_sigma["sample_trajectory"], dtype=np.float64)
    stab_err_frame = np.linalg.norm(z_stab_norm - z_norm, axis=-1)
    z_stab = z_mean + z_stab_norm * z_std
    # sigma-VAE decoder is trained inside radius ~0.40*sqrt(D), absorbing small latent jitter cleanly
    roughness_stab = np.clip((stab_err_frame - 0.85) / 2.2, 0.0, 0.5)
    wav_ar_stable = _render_waveform_from_latent(
        z_stab, env, drift_roughness=roughness_stab, seed_offset=4
    )

    # 5 & 6. Absorbing-mask discrete diffusion: 2-step coarse vs. 8-step iterative refinement
    diff_2 = discrete_diffusion_iterative_unmask(
        token_path,
        vocab_size=12,
        mask_id=12,
        n_steps=2,
        schedule="cosine",
        strategy="confidence",
        temperature=0.55,
        coupling_strength=2.8,
        seed=SEED + 5,
    )
    diff_8 = discrete_diffusion_iterative_unmask(
        token_path,
        vocab_size=12,
        mask_id=12,
        n_steps=8,
        schedule="cosine",
        strategy="confidence",
        temperature=0.55,
        coupling_strength=2.8,
        seed=SEED + 5,
    )
    z_diff2 = CLUSTER_CENTERS[diff_2["tokens"]]
    z_diff8 = CLUSTER_CENTERS[diff_8["tokens"]]
    wav_diff2 = _render_waveform_from_latent(z_diff2, env, seed_offset=5)
    wav_diff8 = _render_waveform_from_latent(z_diff8, env, seed_offset=6)

    raw_signals = {
        "ch16_ref_clean_phrase.wav": wav_ref,
        "ch16_discrete_low_bitrate_buzz.wav": wav_disc_buzz,
        "ch16_cont_ar_drift_no_sigma.wav": wav_ar_drift,
        "ch16_cont_ar_sigma_vae_stable.wav": wav_ar_stable,
        "ch16_discrete_diff_2step.wav": wav_diff2,
        "ch16_discrete_diff_8step.wav": wav_diff8,
    }

    # ONE shared export gain across all 6 tracks (strictly no per-file peak normalization!)
    shared_peak = max(float(np.max(np.abs(s))) for s in raw_signals.values())
    shared_gain = round(0.85 / max(shared_peak, 1e-12), 6)
    scaled_signals = {k: v * shared_gain for k, v in raw_signals.items()}

    ref_scaled = scaled_signals["ch16_ref_clean_phrase.wav"]
    mel_rmse = {
        fname: round(_log_mel_rmse(ref_scaled, sig), 4)
        for fname, sig in scaled_signals.items()
    }
    # Late-half (1.28..2.56 s) vs early-half (0..1.28 s) log-Mel RMSE for exposure-bias audit
    half = N_SAMPLES // 2
    drift_early_rmse = round(_log_mel_rmse(ref_scaled[:half], scaled_signals["ch16_cont_ar_drift_no_sigma.wav"][:half]), 4)
    drift_late_rmse = round(_log_mel_rmse(ref_scaled[half:], scaled_signals["ch16_cont_ar_drift_no_sigma.wav"][half:]), 4)
    stab_late_rmse = round(_log_mel_rmse(ref_scaled[half:], scaled_signals["ch16_cont_ar_sigma_vae_stable.wav"][half:]), 4)

    descriptions = {
        "ch16_ref_clean_phrase.wav": "Clean 16 kHz 5-vowel formant reference phrase rendered from 25 Hz continuous latent trajectory",
        "ch16_discrete_low_bitrate_buzz.wav": "Four-centroid 12.5 Hz trajectory with added waveform rounding and harmonics 26 and 31",
        "ch16_cont_ar_drift_no_sigma.wav": "Open-loop continuous AR rollout without sigma-VAE (lambda_cl=1.07): compounding exposure-bias pitch/formant drift",
        "ch16_cont_ar_sigma_vae_stable.wav": "Open-loop continuous AR rollout stabilized by sigma-VAE noise injection (sigma=0.40, lambda_cl<1): locked formants",
        "ch16_discrete_diff_2step.wav": "2-step parallel absorbing-mask discrete diffusion decoding: premature simultaneous unmasking glitches",
        "ch16_discrete_diff_8step.wav": "8-step iterative confidence-based absorbing-mask discrete diffusion refinement: smooth acoustic coherence",
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = scaled_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        entry: dict = {
            "filename": fname,
            "group": "paradigm_f_comparison",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": shared_gain,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "log_mel_rmse_vs_ref": mel_rmse[fname],
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": descriptions[fname],
        }
        if fname == "ch16_discrete_diff_2step.wav":
            entry["diffusion_steps"] = 2
            entry["token_accuracy"] = round(float(diff_2["token_accuracy"]), 4)
            entry["transition_accuracy"] = round(float(diff_2["transition_accuracy"]), 4)
        elif fname == "ch16_discrete_diff_8step.wav":
            entry["diffusion_steps"] = 8
            entry["token_accuracy"] = round(float(diff_8["token_accuracy"]), 4)
            entry["transition_accuracy"] = round(float(diff_8["transition_accuracy"]), 4)
        elif fname == "ch16_cont_ar_drift_no_sigma.wav":
            entry["lambda_closed_loop"] = round(float(roll_no_sig["lambda_closed_loop"]), 4)
            entry["early_half_mel_rmse"] = drift_early_rmse
            entry["late_half_mel_rmse"] = drift_late_rmse
        elif fname == "ch16_cont_ar_sigma_vae_stable.wav":
            entry["lambda_closed_loop"] = round(float(roll_sigma["lambda_closed_loop"]), 4)
            entry["late_half_mel_rmse"] = stab_late_rmse
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch16",
        "generator": "codes/chapters/ch16/examples/generate_ch16_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "paradigm_f_comparison": shared_gain,
        },
        "diagnostics": {
            "quantization_controls_log_mel_rmse": {
                key: round(_log_mel_rmse(ref_scaled, raw * shared_gain), 4)
                for key, raw in controls.items()
            },
            "no_sigma_lambda_cl": round(float(roll_no_sig["lambda_closed_loop"]), 4),
            "sigma_vae_lambda_cl": round(float(roll_sigma["lambda_closed_loop"]), 4),
            "drift_early_half_mel_rmse": drift_early_rmse,
            "drift_late_half_mel_rmse": drift_late_rmse,
            "sigma_vae_late_half_mel_rmse": stab_late_rmse,
            "diff_2step_token_acc": round(float(diff_2["token_accuracy"]), 4),
            "diff_8step_token_acc": round(float(diff_8["token_accuracy"]), 4),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch15_assets = synthesize_all_ch16_assets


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
    wav_bytes_map, manifest = synthesize_all_ch16_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch16_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for every Chapter 17 (package ch16) audio comparison pair."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 17 章盲听指南（单一共享导出增益，16 kHz 单声道）===",
                "",
                "[对比 A：干净连续参考 vs. 低码率离散单 VQ 蜂鸣伪影]",
                "  文件：ch16_ref_clean_phrase.wav -> ch16_discrete_low_bitrate_buzz.wav",
                "  1. 固定音量先播放 ch16_ref_clean_phrase.wav 再播放 ch16_discrete_low_bitrate_buzz.wav，跟踪 0.08-2.48 s 间五音节元音滑移（/a/ -> /i/ -> /e/ -> /u/ -> /o/）。",
                "  2. 编码仅在 32 个槽位的第 8、16 与 25 处（从 0 计数）切换；生成器另外施加幅值取整并叠加 26 与 31 次谐波。",
                "  3. 对照 quantization_controls() 或清单：coarse-only 与 buzz-only 在相同导出增益下将两项退化因素解耦。",
                "",
                "[对比 B：连续自回归暴露偏差漂移（无 sigma-VAE）vs. sigma-VAE 稳定]",
                "  文件：ch16_cont_ar_drift_no_sigma.wav -> ch16_cont_ar_sigma_vae_stable.wav（参考：ch16_ref_clean_phrase.wav）",
                "  1. 播放 ch16_cont_ar_drift_no_sigma.wav，重点比较前两音节 [0.08-1.02 s] 与后两音节 [1.58-2.48 s]，随后立即播放 ch16_cont_ar_sigma_vae_stable.wav。",
                "  2. 缺乏 sigma-VAE 噪声注入（lambda_cl > 1）时，前半段尚可而下半段滚雪球般出现严重音高偏移与离流形金属粗糙感；ch16_cont_ar_sigma_vae_stable.wav 则直至末音节仍紧贴参考。",
                "  3. 该仿真同时改变了反馈增益与附加粗糙度，并不直接测量真实训练模型的可生成时长。",
                "",
                "[对比 C：吸收掩码离散扩散 — 2 步粗解码 vs. 8 步迭代精化]",
                "  文件：ch16_discrete_diff_2step.wav -> ch16_discrete_diff_8step.wav（参考：ch16_ref_clean_phrase.wav）",
                "  1. 交替播放 ch16_discrete_diff_2step.wav 与 ch16_discrete_diff_8step.wav，重点辨听音节内部的共振峰跳变与帧间连贯度。",
                "  2. ch16_discrete_diff_2step.wav 同时解掩码过多耦合 token，造成突兀的元音毛刺与断续音色；ch16_discrete_diff_8step.wav 则恢复平滑音节轨迹。",
                "  3. 置信度引导的迭代解掩码借助双向上下文先锁定锚点帧，从而仅用 8 步并行迭代替代 64 步串行 AR 解码。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 17 Blind-Listening Guide (Single Shared Export Gain, 16 kHz Mono) ===",
            "",
            "[Pair A: Clean Continuous Reference vs. Low-Bitrate Discrete Single-VQ Buzz]",
            "  Files: ch16_ref_clean_phrase.wav -> ch16_discrete_low_bitrate_buzz.wav",
            "  1. Play ch16_ref_clean_phrase.wav first and then ch16_discrete_low_bitrate_buzz.wav at fixed volume, tracking the smooth 5-syllable vowel glide (/a/ -> /i/ -> /e/ -> /u/ -> /o/) across 0.08-2.48 s.",
            "  2. The code changes only at slots 8, 16 and 25 of 32 (zero-based). The generator separately rounds amplitudes and adds harmonics 26 and 31.",
            "  3. Compare quantization_controls() or the manifest. Coarse-only and buzz-only runs isolate each factor at the same export gain.",
            "",
            "[Pair B: Continuous AR Exposure-Bias Drift (No sigma-VAE) vs. sigma-VAE Stabilization]",
            "  Files: ch16_cont_ar_drift_no_sigma.wav -> ch16_cont_ar_sigma_vae_stable.wav (ref: ch16_ref_clean_phrase.wav)",
            "  1. Play ch16_cont_ar_drift_no_sigma.wav and focus specifically on how syllables 1-2 [0.08-1.02 s] compare against syllables 4-5 [1.58-2.48 s], then immediately play ch16_cont_ar_sigma_vae_stable.wav.",
            "  2. Without sigma-VAE noise injection (lambda_cl > 1), the early syllables start reasonable but the late half snowballs into severe pitch warp and metallic off-manifold roughness, whereas ch16_cont_ar_sigma_vae_stable.wav stays cleanly locked to the reference through the final syllable.",
            "  3. This simulation changes both feedback and added roughness. It does not measure the duration a trained model can generate.",
            "",
            "[Pair C: Absorbing-Mask Discrete Diffusion — 2-Step Coarse vs. 8-Step Iterative Refinement]",
            "  Files: ch16_discrete_diff_2step.wav -> ch16_discrete_diff_8step.wav (ref: ch16_ref_clean_phrase.wav)",
            "  1. Alternate between ch16_discrete_diff_2step.wav and ch16_discrete_diff_8step.wav, paying close attention to mid-syllable formant jumps and frame-to-frame continuity.",
            "  2. In ch16_discrete_diff_2step.wav, unmasking too many coupled tokens simultaneously causes abrupt vowel glitches and choppy timbral stutters, while ch16_discrete_diff_8step.wav restores smooth syllable trajectories.",
            "  3. Confidence-guided iterative unmasking lets bidirectional context lock in anchor frames first so neighboring tokens resolve coherently in just 8 parallel steps instead of 64 sequential AR steps.",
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
            print(f"[FAIL] ch16 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["diagnostics"]
    print(
        f"  AR Drift (no sigma-VAE): early={diag['drift_early_half_mel_rmse']:.4f} -> "
        f"late={diag['drift_late_half_mel_rmse']:.4f} | sigma-VAE late={diag['sigma_vae_late_half_mel_rmse']:.4f}"
    )
    print(
        f"  Discrete Diffusion: 2-step acc={diag['diff_2step_token_acc']:.4f} -> "
        f"8-step acc={diag['diff_8step_token_acc']:.4f}"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS "
            f"mel_rmse={item['log_mel_rmse_vs_ref']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
