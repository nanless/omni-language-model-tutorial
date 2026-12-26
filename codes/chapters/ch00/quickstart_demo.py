"""15-Minute Zero-GPU Quickstart Lab: Formant Vowel -> Log-Mel -> 25 Hz RVQ -> V2V Latency.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch00.quickstart_demo
    .venv/bin/python -m codes.chapters.ch00.quickstart_demo --lang en
    .venv/bin/python -m codes.chapters.ch00.quickstart_demo --help
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parents[3]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

from codes.chapters.ch00.core.math_foundations import (
    log_mel_spectrogram,
    rvq_encode_decode,
)


def synthesize_vowel_sequence(sample_rate: int = 16000, duration_s: float = 2.56) -> np.ndarray:
    """Deterministic 4-vowel voiced formant trajectory (/a/ -> /i/ -> /u/ -> /e/) at 16 kHz."""
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    # Smooth intonation contour across 2.56 s (63 frames at 25 Hz)
    f0 = 135.0 + 35.0 * np.sin(2.0 * np.pi * 0.75 * t) + 12.0 * np.cos(2.0 * np.pi * 1.9 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    vowels = [
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],   # /a/
        [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)],   # /i/
        [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)],    # /u/
        [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)],   # /e/
    ]
    u = np.clip(t / duration_s * (len(vowels) - 1), 0.0, len(vowels) - 1.000001)
    seg = u.astype(int)
    frac = u - seg
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 28):
        freq_h = h * f0
        env = np.zeros(n, dtype=np.float64)
        for fi in range(3):
            f_start = np.array([vowels[s][fi][0] for s in seg])
            f_end = np.array([vowels[s + 1][fi][0] for s in seg])
            b_start = np.array([vowels[s][fi][1] for s in seg])
            b_end = np.array([vowels[s + 1][fi][1] for s in seg])
            fc = (1.0 - frac) * f_start + frac * f_end
            bw = (1.0 - frac) * b_start + frac * b_end
            env += 1.0 / (1.0 + ((freq_h - fc) / bw) ** 2)
        sig += (env / (h ** 0.7)) * np.sin(h * phase)
    # Add light realistic breath aspiration noise (30 dB SNR)
    rng = np.random.default_rng(2026)
    sig += 0.025 * np.std(sig) * rng.standard_normal(n)
    sig /= np.max(np.abs(sig)) + 1e-12
    return 0.7 * sig


def _fit_kmeans_deterministic(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 12) -> np.ndarray:
    """Compact deterministic k-means for zero-GPU teaching codebooks."""
    idx = rng.choice(x.shape[0], size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=-1)
        for c in range(k):
            members = x[assign == c]
            if members.size > 0:
                centers[c] = np.mean(members, axis=0)
    return centers


def run_quickstart(seed: int = 2026) -> dict:
    """Execute the complete 15-minute zero-GPU experiment and return verified metrics."""
    rng = np.random.default_rng(seed)
    fs = 16000
    wav = synthesize_vowel_sequence(sample_rate=fs, duration_s=2.56)
    # 100 Hz Log-Mel (10 ms hop) -> average-pool 4x to 25 Hz audio frames
    log_mel = log_mel_spectrogram(wav, sample_rate=fs, n_fft=400, hop_length=160, n_mels=40)
    n_25hz = log_mel.shape[1] // 4
    frames_25hz = log_mel[:, : n_25hz * 4].reshape(40, n_25hz, 4).mean(axis=2).T  # (T_25, 40)
    frames_centered = frames_25hz - frames_25hz.mean(axis=0, keepdims=True)

    # Fit 4 sequential residual codebooks (K=4 -> 2 bits/frame -> 50 bps/codebook @ 25 Hz)
    codebooks = []
    residual = frames_centered.copy()
    rvq_rows = []
    sig_power = float(np.mean(frames_centered ** 2))
    for q in range(1, 5):
        cb = _fit_kmeans_deterministic(residual, k=4, rng=rng, iters=12)
        codebooks.append(cb)
        _, recon = rvq_encode_decode(frames_centered, codebooks)
        err_power = float(np.mean((frames_centered - recon) ** 2))
        snr_db = 10.0 * np.log10(sig_power / max(err_power, 1e-12))
        bitrate_bps = 25.0 * 2.0 * q
        rvq_rows.append({"Q": q, "bitrate_bps": bitrate_bps, "mel_snr_db": snr_db})
        residual = frames_centered - recon

    # End-to-End Voice-to-Voice (V2V) Latency Budget: Cascaded vs Native Full-Duplex
    cascaded_ms = {
        "VAD_EOT": 300.0,
        "ASR_Final": 200.0,
        "LLM_TTFT": 350.0,
        "TTS_TTFA": 220.0,
        "Network_Buffer": 80.0,
    }
    duplex_ms = {
        "Codec_Frame": 80.0,
        "DualStream_Step": 100.0,
        "Causal_Vocoder": 60.0,
        "Network_Buffer": 80.0,
    }
    total_cascaded = sum(cascaded_ms.values())
    total_duplex = sum(duplex_ms.values())
    speedup = total_cascaded / total_duplex

    return {
        "sample_rate": fs,
        "n_samples": int(wav.size),
        "mel_shape": tuple(int(v) for v in log_mel.shape),
        "frames_25hz_shape": tuple(int(v) for v in frames_25hz.shape),
        "rvq_rows": rvq_rows,
        "cascaded_ms": cascaded_ms,
        "duplex_ms": duplex_ms,
        "total_cascaded_ms": total_cascaded,
        "total_duplex_ms": total_duplex,
        "speedup": speedup,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for quickstart_demo."""
    parser = argparse.ArgumentParser(
        prog="python -m codes.chapters.ch00.quickstart_demo",
        description=(
            "15-minute zero-GPU quickstart lab (4 sanity checks: "
            "16 kHz formant vowel synthesis & rate gap, "
            "100 Hz Log-Mel -> 25 Hz pooled frames, "
            "4-stage RVQ SQNR/SNR curve, and "
            "cascaded vs. full-duplex V2V latency budget)."
        ),
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="zh",
        help="Output language for the printed report (default: zh).",
    )
    return parser


def _print_report(res: dict, lang: str) -> None:
    if lang == "en":
        print("=== 15-Minute Zero-GPU Quickstart Lab (seed=2026) ===")
        print(f"1. 16 kHz vowel waveform: {res['n_samples']} samples ({res['n_samples']/res['sample_rate']:.2f} s)")
        print(f"2. 100 Hz Log-Mel spectrogram: shape={res['mel_shape']} -> 4x pooled 25 Hz frames: shape={res['frames_25hz_shape']}")
        print("3. 25 Hz multi-stage RVQ (K=4, 50 bps per stage):")
        for row in res["rvq_rows"]:
            print(f"   Q={row['Q']}: bitrate = {row['bitrate_bps']:5.1f} bps | Mel recon SNR = {row['mel_snr_db']:5.2f} dB")
        print("4. End-to-end voice-to-voice (V2V) latency comparison:")
        print(f"   Cascaded pipeline (VAD+ASR+LLM+TTS+network): {res['total_cascaded_ms']:.0f} ms")
        print(f"   Native full-duplex (Codec+dual-stream+causal vocoder+network): {res['total_duplex_ms']:.0f} ms ({res['speedup']:.2f}x faster)")
        print("Takeaways (what these 4 numbers mean for beginners):")
        print("  - Rate gap & compression: raw audio is 16,000 samples/s, so 100 Hz Mel -> 25 Hz pooling + RVQ compresses speech into compact discrete tokens.")
        print("  - Diminishing returns & duplex speedup: early RVQ stages deliver the largest SNR jump, while native full-duplex cuts V2V delay by skipping VAD+ASR+TTS waiting.")
        print("  - Next hands-on steps: .venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8  |  .venv/bin/python scripts/omni_lab.py run E00-01 --trace")
        return

    print("=== 15 分钟零 GPU 入门实验（seed=2026）===")
    print(f"1. 16 kHz 元音波形: {res['n_samples']} 采样点 ({res['n_samples']/res['sample_rate']:.2f} s)")
    print(f"2. 100 Hz Log-Mel 谱: shape={res['mel_shape']} -> 4x 降采样 25 Hz 帧: shape={res['frames_25hz_shape']}")
    print("3. 25 Hz 多级残差向量量化 (K=4, 每级 50 bps):")
    for row in res["rvq_rows"]:
        print(f"   Q={row['Q']}: 码率 = {row['bitrate_bps']:5.1f} bps | 梅尔重建 SNR = {row['mel_snr_db']:5.2f} dB")
    print("4. 语音到语音端到端延迟 (V2V) 对比:")
    print(f"   级联管线 (VAD+ASR+LLM+TTS+网络): {res['total_cascaded_ms']:.0f} ms")
    print(f"   原生全双工 (Codec+双流+因果声码+网络): {res['total_duplex_ms']:.0f} ms ({res['speedup']:.2f}x 更快)")
    print("这 4 组数字说明了什么（零基础直觉结论）:")
    print("  - 采样率鸿沟与压缩：原始波形每秒 16,000 点，经 100 Hz 梅尔谱再 4 倍池化到 25 Hz 与 RVQ 量化后，才能变成大模型可处理的紧凑离散 token。")
    print("  - 边际收益与全双工提速：RVQ 前两级贡献最大信噪比增益；原生全双工省去 VAD+ASR+TTS 串联等待，把端到端响应压低到约 1/3.6。")
    print("  - 下一步推荐动手命令：.venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8  |  .venv/bin/python scripts/omni_lab.py run E00-01 --trace")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    res = run_quickstart(seed=2026)
    _print_report(res, args.lang)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
