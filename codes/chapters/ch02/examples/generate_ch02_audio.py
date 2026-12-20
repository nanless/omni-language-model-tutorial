"""Deterministic zero-GPU audio asset generator for Chapter 2.

Generates 6 controlled listening WAV files in ``codes/chapters/ch02/audio/`` plus
``MANIFEST.json`` using ONE shared explicit export gain across the entire group
(no per-file peak normalization):
  1. ch02_vowel_clean.wav       - 16 kHz synthetic 4-vowel + transient burst anchor
  2. ch02_stft_cola_recon.wav   - Exact Hann STFT -> iSTFT COLA reconstruction
  3. ch02_mel_40bin_inv.wav     - 40-bin HTK Mel pseudo-inverse + Griffin-Lim
  4. ch02_mel_8bin_coarse.wav   - 8-bin coarse HTK Mel pseudo-inverse + Griffin-Lim
  5. ch02_stride_50hz.wav       - 50 Hz (20 ms) temporal block-averaged STFT + GL
  6. ch02_stride_12hz.wav       - 12.5 Hz (80 ms) temporal block-averaged STFT + GL

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio
    .venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
    .venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
from pathlib import Path
import sys
import wave

import numpy as np

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.core.math_foundations import istft_1d, stft_1d
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    validate_parent_chain,
    write_json_report,
)
from codes.chapters.ch02.core.stft_mel import griffin_lim, mel_inversion_probe

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES_100HZ = 200
N_SAMPLES = N_FFT + (N_FRAMES_100HZ - 1) * HOP_LENGTH  # 32240 samples = 2.015 s
SEED = 2026
SHARED_EXPORT_GAIN = 0.60

WAV_SPECS: list[tuple[str, str]] = [
    ("ch02_vowel_clean.wav", "16 kHz 四元音与短爆发音基准波形（Clean Anchor）"),
    ("ch02_stft_cola_recon.wav", "Hann 窗 STFT 到 iSTFT 的 COLA 精确重建"),
    ("ch02_mel_40bin_inv.wav", "40 通道 HTK 梅尔谱伪逆与 Griffin-Lim 相位重建"),
    ("ch02_mel_8bin_coarse.wav", "8 通道粗粒度梅尔谱伪逆重建（共振峰与谐波模糊反例）"),
    ("ch02_stride_50hz.wav", "50 Hz（20 ms 步幅）时间分块平均重建"),
    ("ch02_stride_12hz.wav", "12.5 Hz（80 ms 步幅）时间分块平均重建（瞬态抹平反例）"),
]


def synthesize_ch02_utterance(sample_rate: int = SAMPLE_RATE, n_samples: int = N_SAMPLES, seed: int = SEED) -> np.ndarray:
    """Deterministic 4-vowel formant sequence with brief consonant-like burst transitions."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    duration_s = n_samples / sample_rate
    # Smooth rising-falling f0 contour (125..195 Hz)
    f0 = 150.0 + 30.0 * np.sin(2.0 * np.pi * 0.65 * t) + 12.0 * np.cos(2.0 * np.pi * 1.45 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate

    vowels = [
        [(730.0, 85.0), (1090.0, 105.0), (2440.0, 165.0)],   # /a/
        [(270.0, 65.0), (2290.0, 115.0), (3010.0, 185.0)],   # /i/
        [(300.0, 70.0), (870.0, 95.0), (2240.0, 155.0)],     # /u/
        [(530.0, 75.0), (1840.0, 110.0), (2480.0, 175.0)],   # /e/
    ]
    seg_len = n_samples // 4
    sig = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Smooth formant trajectories across 4 vowel segments
    u = np.clip(t / duration_s * (len(vowels) - 1), 0.0, len(vowels) - 1.000001)
    seg = u.astype(int)
    frac = u - seg
    for h in range(1, 26):
        freq_h = h * f0
        env = np.zeros(n_samples, dtype=np.float64)
        for fi in range(3):
            f_start = np.array([vowels[s][fi][0] for s in seg])
            f_end = np.array([vowels[s + 1][fi][0] for s in seg])
            b_start = np.array([vowels[s][fi][1] for s in seg])
            b_end = np.array([vowels[s + 1][fi][1] for s in seg])
            fc = (1.0 - frac) * f_start + frac * f_end
            bw = (1.0 - frac) * b_start + frac * b_end
            env += 1.0 / (1.0 + ((freq_h - fc) / bw) ** 2)
        sig += (env / (h ** 0.72)) * np.sin(h * phase)

    # Fade in/out edges cleanly (25 ms) so STFT boundaries match zero smoothly
    fade = 400
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade, dtype=np.float64) / fade)
    sig[:fade] *= ramp
    sig[-fade:] *= ramp[::-1]

    # Insert three crisp 25 ms plosive-like transients between vowel segments
    noise = rng.standard_normal(n_samples)
    # High-pass emphasize burst via first difference
    hp_noise = np.diff(noise, prepend=noise[0])
    sig /= np.max(np.abs(sig)) + 1e-12
    for b_idx in (1, 2, 3):
        center = b_idx * seg_len
        gap_s = max(0, center - 240)
        gap_e = min(n_samples, center + 160)
        sig[gap_s:gap_e] *= 0.05
        burst_s = center
        burst_e = min(n_samples, center + 160)  # 10 ms crisp plosive release
        b_win = np.sin(np.pi * np.arange(burst_e - burst_s) / max(burst_e - burst_s, 1))
        sig[burst_s:burst_e] += 0.45 * b_win * (hp_noise[burst_s:burst_e] / (np.max(np.abs(hp_noise[burst_s:burst_e])) + 1e-12))

    # Normalize raw anchor peak to 1.0 before shared group export gain
    sig /= np.max(np.abs(sig)) + 1e-12
    return sig


def _temporal_block_downsample_recon(signal: np.ndarray, block_frames: int, n_iter: int = 32, seed: int = SEED) -> np.ndarray:
    """Average 100 Hz STFT magnitude over non-overlapping blocks of size block_frames and invert via GL."""
    spec = stft_1d(signal, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT)
    mag = np.abs(spec)
    n_bins, n_frames = mag.shape
    n_blocks = n_frames // block_frames
    mag_blk = mag.copy()
    for b in range(n_blocks):
        s, e = b * block_frames, (b + 1) * block_frames
        mag_blk[:, s:e] = np.mean(mag[:, s:e], axis=1, keepdims=True)
    if n_blocks * block_frames < n_frames:
        s = n_blocks * block_frames
        mag_blk[:, s:] = np.mean(mag[:, s:], axis=1, keepdims=True)
    return griffin_lim(mag_blk, hop_length=HOP_LENGTH, win_length=N_FFT, n_iter=n_iter, length=signal.size, seed=seed)


def synthesize_all_tracks() -> dict[str, np.ndarray]:
    """Generate all 6 raw float64 tracks before applying SHARED_EXPORT_GAIN."""
    clean = synthesize_ch02_utterance()
    spec_clean = stft_1d(clean, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT)
    cola_rec = istft_1d(spec_clean, hop_length=HOP_LENGTH, win_length=N_FFT, length=clean.size)
    mel40 = mel_inversion_probe(clean, sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=40, n_iter=32, seed=SEED)["wav_hat"]
    mel8 = mel_inversion_probe(clean, sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=8, n_iter=32, seed=SEED)["wav_hat"]
    stride50 = _temporal_block_downsample_recon(clean, block_frames=2, n_iter=32, seed=SEED)
    stride12 = _temporal_block_downsample_recon(clean, block_frames=8, n_iter=32, seed=SEED)
    return {
        "ch02_vowel_clean.wav": clean,
        "ch02_stft_cola_recon.wav": cola_rec,
        "ch02_mel_40bin_inv.wav": mel40,
        "ch02_mel_8bin_coarse.wav": mel8,
        "ch02_stride_50hz.wav": stride50,
        "ch02_stride_12hz.wav": stride12,
    }


def encode_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE, export_gain: float = SHARED_EXPORT_GAIN) -> tuple[bytes, float, float]:
    """Encode a 1D float64 signal to 16-bit mono PCM WAV using explicit shared export gain."""
    scaled = np.asarray(signal, dtype=np.float64) * export_gain
    peak = float(np.max(np.abs(scaled)))
    if peak >= 0.999:
        raise ValueError(f"clipping risk with shared_export_gain={export_gain}: peak={peak:.4f}")
    rms = math.sqrt(float(np.mean(scaled * scaled)))
    pcm = np.round(scaled * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-12)), 3)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-12)), 3)
    return buf.getvalue(), rms_dbfs, peak_dbfs


def build_expected_assets() -> tuple[dict[str, bytes], dict]:
    """Build exact deterministic WAV bytes and MANIFEST metadata dictionary."""
    tracks = synthesize_all_tracks()
    wav_bytes: dict[str, bytes] = {}
    entries: list[dict] = []
    for fname, desc in WAV_SPECS:
        raw, rms_dbfs, peak_dbfs = encode_wav_bytes(tracks[fname], SAMPLE_RATE, SHARED_EXPORT_GAIN)
        wav_bytes[fname] = raw
        entries.append({
            "filename": fname,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "n_samples": int(tracks[fname].size),
            "duration_s": round(tracks[fname].size / SAMPLE_RATE, 4),
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "description": desc,
        })
    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch02",
        "sample_rate": SAMPLE_RATE,
        "seed": SEED,
        "shared_export_gain": SHARED_EXPORT_GAIN,
        "normalization_policy": "shared_explicit_export_gain_no_per_file_peak_norm",
        "files": entries,
    }
    return wav_bytes, manifest


def generate_or_check(*, check: bool = False, out_dir: Path = AUDIO_DIR) -> int:
    expected_members = [fname for fname, _ in WAV_SPECS] + ["MANIFEST.json"]
    target_dir = validate_asset_directory(out_dir, expected_members, check=check)
    wav_bytes, expected_manifest = build_expected_assets()

    if check:
        manifest_path = target_dir / "MANIFEST.json"
        actual_manifest = strict_json_loads(manifest_path.read_bytes())
        if not same_metadata(actual_manifest, expected_manifest, allow_int_for_float=False):
            print("CH02 AUDIO CHECK FAILED: MANIFEST.json metadata mismatch", file=sys.stderr)
            return 1
        for fname, expected_raw in wav_bytes.items():
            actual_raw = (target_dir / fname).read_bytes()
            if actual_raw != expected_raw:
                print(f"CH02 AUDIO CHECK FAILED: byte mismatch in {fname}", file=sys.stderr)
                return 1
        print(f"CH02 AUDIO CHECK PASSED: {len(wav_bytes)} WAV files + MANIFEST.json verified (shared gain={SHARED_EXPORT_GAIN}).")
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    for fname, raw in wav_bytes.items():
        wav_path = validate_parent_chain(target_dir / fname)
        wav_path.write_bytes(raw)
    write_json_report(target_dir / "MANIFEST.json", expected_manifest)
    print(f"Generated {len(wav_bytes)} Chapter 2 WAV files + MANIFEST.json in {target_dir} (shared gain={SHARED_EXPORT_GAIN}).")
    return 0


def format_listening_guide(lang: str = "zh") -> str:
    """Return structured blind-listening cues and timestamps for all 6 Chapter 2 WAVs."""
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 2 Blind-Listening Guide (Shared Export Gain = 0.60, 16 kHz, 2.015 s) ===",
                "",
                "[Group 1: STFT -> iSTFT Hann COLA Perfect Reconstruction]",
                "  Files: ch02_vowel_clean.wav (-14.54 dBFS) -> ch02_stft_cola_recon.wav (-14.54 dBFS)",
                "  1. Play ch02_vowel_clean.wav first, then ch02_stft_cola_recon.wav across all four vowels (/a/-/i/-/u/-/e/) and the three crisp 10 ms plosive bursts at t = 0.50 s, 1.01 s, and 1.51 s.",
                "  2. You should hear zero audible difference: periodic Hann STFT + WOLA iSTFT achieves machine-zero interior error (identical PCM16 SHA-256) whenever phase is retained.",
                "  3. Any degradation in the remaining files therefore comes purely from discarding phase, coarsening Mel frequency bins, or averaging across time frames--never from STFT itself.",
                "",
                "[Group 2: Mel Frequency Resolution (40-Bin vs. 8-Bin Coarse Inversion)]",
                "  Files: ch02_mel_40bin_inv.wav (-14.40 dBFS) -> ch02_mel_8bin_coarse.wav (-14.15 dBFS)",
                "  1. Compare ch02_mel_40bin_inv.wav against ch02_vowel_clean.wav, then switch to ch02_mel_8bin_coarse.wav during the vowel glides (0.00-0.50 s and 1.02-1.50 s).",
                "  2. With 40 Mel bins + Griffin-Lim, formant vowels stay intelligible with only mild phase-reconstruction buzz; with 8 bins, distinct formant peaks blur together into a hollow, washed-out metallic drone.",
                "  3. Collapsing 201 linear STFT bins down to too few Mel bands destroys upper harmonic and formant separability irreversibly (matching the LSD jump in E02-04).",
                "",
                "[Group 3: Temporal Downsampling Rate (50 Hz vs. 12.5 Hz Naive Frame Averaging)]",
                "  Files: ch02_stride_50hz.wav (-14.67 dBFS) -> ch02_stride_12hz.wav (-14.96 dBFS)",
                "  1. Play ch02_stride_50hz.wav (20 ms blocks) then ch02_stride_12hz.wav (80 ms blocks), locking your attention tightly onto the three plosive bursts at t = 0.50 s, 1.01 s, and 1.51 s.",
                "  2. At 50 Hz the consonant bursts remain snappy and separated by clean micro-silences, whereas naive 12.5 Hz (80 ms) averaging smears the 10 ms bursts into soft muffled thuds with pre/post-echo.",
                "  3. Reaching 12.5 Hz without smearing speech transients requires learned strided Conv/AuT/codec encoders rather than naive magnitude pooling (matching E02-07 & E02-08).",
            ]
        )
    return "\n".join(
        [
            "=== 第 2 章盲听导览指南（组内共享导出增益 = 0.60，16 kHz，2.015 s） ===",
            "",
            "【第 1 组：STFT -> iSTFT Hann 窗 COLA 精确重建】",
            "  文件：ch02_vowel_clean.wav (-14.54 dBFS) -> ch02_stft_cola_recon.wav (-14.54 dBFS)",
            "  1. 先听 ch02_vowel_clean.wav，再切换至 ch02_stft_cola_recon.wav，完整留意四个元音（/a/-/i/-/u/-/e/）以及 t = 0.50 s、1.01 s、1.51 s 处的三次 10 ms 清脆爆破音。",
            "  2. 两者听感完全一致：在保留相位的前提下，周期 Hann 窗 STFT 与 WOLA iSTFT 达到机器零级内部重建误差（PCM16 SHA-256 完全相同）。",
            "  3. 因此其余音频中的任何劣化，都纯粹源于丢弃相位、压缩梅尔频带或跨帧平均，而非 STFT 变换本身。",
            "",
            "【第 2 组：梅尔频率分辨率（40 通道 vs. 8 通道粗粒度伪逆重建）】",
            "  文件：ch02_mel_40bin_inv.wav (-14.40 dBFS) -> ch02_mel_8bin_coarse.wav (-14.15 dBFS)",
            "  1. 将 ch02_mel_40bin_inv.wav 与 ch02_vowel_clean.wav 对比，再于元音过渡段（0.00-0.50 s 与 1.02-1.50 s）切到 ch02_mel_8bin_coarse.wav。",
            "  2. 40 通道梅尔谱配合 Griffin-Lim 仍能保留清晰可辨的共振峰与轻微相位嗡声；压缩到 8 通道后，共振峰峰值彼此模糊，变成空洞发虚的金属嗡鸣。",
            "  3. 将 201 个线性 STFT 频点压到过少的梅尔带会不可逆地抹掉高频谐波与共振峰可分性（对应 E02-04 的 LSD 跳变）。",
            "",
            "【第 3 组：时间下采样率（50 Hz vs. 12.5 Hz 朴素帧平均）】",
            "  文件：ch02_stride_50hz.wav (-14.67 dBFS) -> ch02_stride_12hz.wav (-14.96 dBFS)",
            "  1. 依次播放 ch02_stride_50hz.wav（20 ms 分块）与 ch02_stride_12hz.wav（80 ms 分块），把注意力牢牢锁定在 t = 0.50 s、1.01 s、1.51 s 的三次爆破瞬态。",
            "  2. 50 Hz 下辅音爆破依然干脆利落且由干净的短静音隔开；而朴素 12.5 Hz（80 ms）平均会把 10 ms 爆发拖糊成带有前后回声的闷响。",
            "  3. 若想在不糊掉瞬态的前提下压到 12.5 Hz，必须使用可学习的步幅卷积 / AuT / 编解码器而非朴素幅度池化（对应 E02-07 与 E02-08）。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify on-disk WAVs and MANIFEST.json byte-for-byte.")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening instructions and timestamps.")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh).")
    args = parser.parse_args(argv)
    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0
    return generate_or_check(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
