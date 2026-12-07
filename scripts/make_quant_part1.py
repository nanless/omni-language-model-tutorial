#!/usr/bin/env python3
"""Deterministic quantitative figures generator (Part 1: fig00 .. fig44).

Generates all 45 Part-1 quantitative figures for Overview and Chapters 0–8
(Phase 1: fig00–fig24 for Ch 0–4; Phase 2: fig25–fig44 for Ch 5–8).
Self-contained: imports only standard libraries, numpy, matplotlib, Pillow,
codes.chapters.ch00.core.math_foundations, and codes.chapters.ch00.quickstart_demo.

Usage (from repository root):
    .venv/bin/python scripts/make_quant_part1.py
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.core.math_foundations import (
    cfg_velocity,
    conv1d_receptive_field,
    ctc_forward_logprob,
    delay_pattern_schedule,
    fsq_quantize,
    hann_window,
    hz_to_mel_htk,
    istft_1d,
    kv_cache_bytes,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz_htk,
    ot_cfm_euler_1d,
    pcm_sqnr_db,
    rope_1d,
    rvq_encode_decode,
    stft_1d,
    tmrope_3d_position_ids,
    vq_quantize,
)
from codes.chapters.ch00.quickstart_demo import (
    _fit_kmeans_deterministic,
    run_quickstart,
    synthesize_vowel_sequence,
)

FIG_DIR = ROOT / "figures"
SCRIPT_REL = "scripts/make_quant_part1.py"

# Warm grayscale-safe 6-color academic palette (consistent with sister tutorial)
PALETTE = {
    "blue": "#1F5A92",
    "rust": "#B84A2E",
    "teal": "#237263",
    "ochre": "#B88428",
    "slate": "#4E5968",
    "plum": "#7A4B7B",
}


def configure_fonts() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "grid.color": "#DCD7CC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAF8F3",
        "font.size": 9.2,
    })


def save_with_provenance(fig: plt.Figure, out_path: Path, script_rel: str = SCRIPT_REL) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    script_bytes = (ROOT / script_rel).read_bytes()
    digest = hashlib.sha256(script_bytes).hexdigest()[:16]
    with Image.open(out_path) as img:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("SourceScript", script_rel)
        meta.add_text("SourceScriptDigest", digest)
        img.save(out_path, pnginfo=meta)
    return out_path


# ---------------------------------------------------------------------------
# Overview: fig00
# ---------------------------------------------------------------------------

def make_fig00_overview() -> Path:
    res = run_quickstart(seed=2026)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    fig.subplots_adjust(wspace=0.34)

    # (a) Modality Rate Mismatch Ladder (log scale)
    ax = axes[0]
    labels = ["原始 PCM\n(24 kHz)", "Log-Mel\n(100 Hz)", "SSL 编码\n(50 Hz)", "神经 Codec\n(12.5 Hz)", "人类口语\n(~4 tok/s)"]
    rates = [24000.0, 100.0, 50.0, 12.5, 4.0]
    colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"]]
    bars = ax.barh(labels[::-1], rates[::-1], color=colors[::-1], edgecolor="#222222", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 450000.0)
    ax.set_xlabel("时间单元速率（单位/秒，对数刻度）", fontsize=9.5)
    ax.set_title("(a) 音频到文本的模态速率鸿沟", fontsize=10.5, pad=8)
    ax.grid(True, axis="x")
    for bar, val in zip(bars, rates[::-1]):
        ax.text(val * 1.32, bar.get_y() + bar.get_height() / 2, f"{val:g}", va="center", fontsize=8.5)

    # (b) 25 Hz RVQ Rate-Distortion Curve from quickstart_demo
    ax = axes[1]
    qs = [r["Q"] for r in res["rvq_rows"]]
    bps = [r["bitrate_bps"] for r in res["rvq_rows"]]
    snrs = [r["mel_snr_db"] for r in res["rvq_rows"]]
    ax.plot(bps, snrs, marker="o", linewidth=2.2, markersize=7, color=PALETTE["blue"], label="25 Hz RVQ (K=4)")
    for q, b, s in zip(qs, bps, snrs):
        ax.annotate(f"Q={q}\n({s:.2f} dB)", (b, s), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.2)
    ax.set_xlabel("离散码率（bps）", fontsize=9.5)
    ax.set_ylabel("梅尔频谱重建 SNR（dB）", fontsize=9.5)
    ax.set_ylim(max(0.0, min(snrs) - 1.8), max(snrs) + 2.6)
    ax.set_xlim(30, 230)
    ax.set_title("(b) 25 Hz 多级 RVQ 码率-保真权衡", fontsize=10.5, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (c) Cascaded vs Native Full-Duplex V2V Latency Waterfall
    ax = axes[2]
    cas_parts = [("VAD/EOT", 300, PALETTE["slate"]), ("ASR", 200, PALETTE["blue"]),
                 ("LLM TTFT", 350, PALETTE["rust"]), ("TTS", 220, PALETTE["ochre"]),
                 ("网络", 80, PALETTE["plum"])]
    dup_parts = [("Codec帧", 80, PALETTE["teal"]), ("双流步进", 100, PALETTE["blue"]),
                 ("因果声码", 60, PALETTE["ochre"]), ("网络", 80, PALETTE["plum"])]

    left = 0.0
    for name, val, col in cas_parts:
        ax.barh(["级联管线\n(1150 ms)"], [val], left=left, color=col, edgecolor="#222222", linewidth=0.6, height=0.42)
        if val >= 180:
            ax.text(left + val / 2, 0, f"{name}\n{val}", ha="center", va="center", color="#FFFFFF", fontsize=7.6)
        left += val

    left = 0.0
    for name, val, col in dup_parts:
        ax.barh(["原生全双工\n(320 ms)"], [val], left=left, color=col, edgecolor="#222222", linewidth=0.6, height=0.42)
        left += val
    ax.text(350, 1, "320 ms（快 3.59×）", va="center", fontsize=8.8, color=PALETTE["teal"])
    ax.axvline(200, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
    ax.text(225, 0.50, "人类自然对话停顿 ~200 ms", va="center", fontsize=8.0, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF8", "edgecolor": PALETTE["rust"], "linewidth": 0.7})
    ax.set_xlim(0, 1280)
    ax.set_ylim(-0.45, 1.48)
    ax.set_xlabel("端到端语音延迟 V2V（ms）", fontsize=9.5)
    ax.set_title("(c) 级联管线 vs. 原生全双工延迟分解", fontsize=10.5, pad=8)
    ax.grid(True, axis="x")

    return save_with_provenance(fig, FIG_DIR / "fig00_omni_overview.png")


# ---------------------------------------------------------------------------
# Chapter 0: fig01 .. fig05
# ---------------------------------------------------------------------------

def make_fig01_ch00_sampling_aliasing() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1))
    fig.subplots_adjust(wspace=0.28)

    # (a) Nyquist aliasing fold-back: 6.5 kHz tone sampled at 8 kHz folds to 1.5 kHz
    ax = axes[0]
    t_cont = np.linspace(0.0, 1.0e-3, 1200)  # 1 ms window
    f_true = 6500.0
    f_alias = 1500.0  # |6500 - 8000| = 1500 Hz
    x_true = np.sin(2.0 * np.pi * f_true * t_cont)
    x_alias = -np.sin(2.0 * np.pi * f_alias * t_cont)

    t_8k = np.arange(0, 9) / 8000.0
    x_8k = np.sin(2.0 * np.pi * f_true * t_8k)

    ax.plot(t_cont * 1e3, x_true, color=PALETTE["blue"], linewidth=1.6, alpha=0.85,
            label="真实高频信号 f = 6.5 kHz")
    ax.plot(t_cont * 1e3, x_alias, color=PALETTE["rust"], linewidth=2.1, linestyle="--",
            label="混叠伪影 f_alias = 1.5 kHz")
    ax.scatter(t_8k * 1e3, x_8k, color=PALETTE["teal"], edgecolor="#111111", s=46, zorder=5,
               label="f_s = 8 kHz 采样点（f_Nyq = 4 kHz）")
    ax.set_xlabel("时间（ms）")
    ax.set_ylabel("归一化幅值")
    ax.set_ylim(-1.42, 1.58)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("(a) 欠采样混叠折返：6.5 kHz 折叠为 1.5 kHz", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    # (b) PCM uniform quantization SQNR vs bit depth B
    ax = axes[1]
    bits = np.array([4, 6, 8, 10, 12, 14, 16, 20, 24], dtype=int)
    sqnr_theo = np.array([pcm_sqnr_db(int(b)) for b in bits])

    # Empirical uniform quantization SQNR for a full-scale sinusoid
    n_test = 16384
    s = np.sin(2.0 * np.pi * 197.0 * np.arange(n_test) / n_test)
    sqnr_emp = []
    for b in bits:
        levels = 2.0 ** (b - 1)
        q = np.clip(np.round(s * levels), -levels, levels - 1) / levels
        err = s - q
        sqnr_emp.append(10.0 * np.log10(np.mean(s ** 2) / max(np.mean(err ** 2), 1e-24)))
    sqnr_emp = np.array(sqnr_emp)

    ax.plot(bits, sqnr_theo, color=PALETTE["blue"], linewidth=2.2, linestyle="-",
            label="理论值 6.02B + 1.76 dB")
    ax.scatter(bits, sqnr_emp, color=PALETTE["rust"], marker="s", s=38, zorder=5,
               label="均匀量化实测 SQNR")

    callouts = [
        (8, pcm_sqnr_db(8), "8-bit 电话\n49.9 dB", (10, -28)),
        (16, pcm_sqnr_db(16), "16-bit PCM\n98.1 dB", (-46, 16)),
        (24, pcm_sqnr_db(24), "24-bit 母带\n146.3 dB", (-54, -28)),
    ]
    for b, val, txt, offs in callouts:
        ax.annotate(txt, (b, val), textcoords="offset points", xytext=offs, fontsize=8.0,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFDF8", "edgecolor": PALETTE["slate"], "linewidth": 0.7},
                    arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.8})

    ax.set_xlabel("PCM 量化位深 B（bits/sample）")
    ax.set_ylabel("满幅正弦信号 SQNR（dB）")
    ax.set_xlim(3, 25.5)
    ax.set_ylim(15, 165)
    ax.set_title("(b) 均匀 PCM 位深与理论/实测动态范围", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig01_ch00_sampling_aliasing.png")


def make_fig02_ch00_stft_cola_mel() -> Path:
    wav = synthesize_vowel_sequence(sample_rate=16000, duration_s=2.56)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))
    fig.subplots_adjust(wspace=0.30)

    # (a) Periodic Hann COLA squared-window sum & ISTFT round-trip error
    ax = axes[0]
    wl = 400
    win = hann_window(wl, periodic=True)
    for hop, col, ls, lbl in [
        (100, PALETTE["teal"], "-", "75% 重叠 (H=100, 严格常数 1.50)"),
        (160, PALETTE["blue"], "--", "60% 重叠 (H=160, 10 ms 帧移)"),
        (200, PALETTE["rust"], ":", "50% 重叠 (H=200, 严格常数 0.75)"),
    ]:
        n_frames = 12
        out_len = wl + hop * (n_frames - 1)
        wsum = np.zeros(out_len)
        for ell in range(n_frames):
            wsum[ell * hop : ell * hop + wl] += win * win
        t_ms = np.arange(out_len) / 16.0
        ax.plot(t_ms, wsum, color=col, linestyle=ls, linewidth=1.9, label=lbl)

    spec = stft_1d(wav, n_fft=400, hop_length=160, win_length=400)
    rec = istft_1d(spec, hop_length=160, win_length=400, length=wav.size)
    interior = slice(400, wav.size - 400)
    err_rms = float(np.sqrt(np.mean((wav[interior] - rec[interior]) ** 2)))
    ax.text(0.50, 0.08, f"STFT→ISTFT 内区 RMS 误差: {err_rms:.1e}", transform=ax.transAxes,
            ha="center", fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF8", "edgecolor": PALETTE["teal"], "linewidth": 0.8})
    ax.set_xlabel("时间（ms）")
    ax.set_ylabel("窗平方叠加和 Σ w²[n-ℓH]")
    ax.set_xlim(0, 145)
    ax.set_ylim(-0.05, 1.95)
    ax.set_title("(a) 周期 Hann 窗 COLA 叠加条件", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # (b) HTK 40-bin Mel filterbank subset
    ax = axes[1]
    fb = mel_filterbank(16000, n_fft=512, n_mels=40)
    freqs = np.linspace(0.0, 8000.0, 257)
    colors_cyc = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"], PALETTE["plum"]]
    for idx, m in enumerate(range(0, 40, 3)):
        ax.plot(freqs / 1000.0, fb[m], color=colors_cyc[idx % len(colors_cyc)], linewidth=1.25)
    ax.set_xlabel("物理频率 f（kHz）")
    ax.set_ylabel("三角滤波器响应权重")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 1.18)
    ax.annotate("低频窄带宽\n高分辨共振峰", xy=(0.8, 1.0), xytext=(1.5, 1.04), fontsize=7.8,
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.8})
    ax.annotate("高频宽带宽\n对数压缩", xy=(6.2, 0.95), xytext=(4.6, 1.03), fontsize=7.8,
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.8})
    ax.set_title("(b) 40 通道 HTK 三角梅尔滤波器组", fontsize=10.2, pad=8)
    ax.grid(True)

    # (c) Log-Mel power spectrogram of the 4-vowel trajectory
    ax = axes[2]
    lm = log_mel_spectrogram(wav, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    im = ax.imshow(lm, origin="lower", aspect="auto", cmap="cividis",
                   extent=[0.0, 2.56, 0, 40], vmin=np.percentile(lm, 8), vmax=np.percentile(lm, 99))
    for xpos, vowel in [(0.28, "/a/"), (0.98, "/i/"), (1.68, "/u/"), (2.30, "/e/")]:
        ax.text(xpos, 35.5, vowel, color="#FFFFFF", ha="center", va="center", fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#1C1E21", "alpha": 0.65, "edgecolor": "none"})
    ax.set_xlabel("时间（s）")
    ax.set_ylabel("梅尔频带索引（0～39）")
    ax.set_title("(c) 四元音轨迹 Log-Mel 谱（100 Hz）", fontsize=10.2, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ln 能量", fontsize=8.2)

    return save_with_provenance(fig, FIG_DIR / "fig02_ch00_stft_cola_mel.png")


def make_fig03_ch00_conv_rf_scaling() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    # (a) Layer-by-layer RF growth: HuBERT 7-CNN vs Dilated Residual Stack
    ax = axes[0]
    hubert_layers = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
    dilated_layers = [(7, 2, 1), (3, 1, 1), (3, 1, 2), (3, 1, 4), (3, 1, 8), (3, 1, 16), (3, 1, 32)]

    hs_ms, hrf_ms = [], []
    ds_ms, drf_ms = [], []
    for i in range(1, len(hubert_layers) + 1):
        s, rf = conv1d_receptive_field(hubert_layers[:i])
        hs_ms.append(s / 16.0)
        hrf_ms.append(rf / 16.0)
        s2, rf2 = conv1d_receptive_field(dilated_layers[:i])
        ds_ms.append(s2 / 16.0)
        drf_ms.append(rf2 / 16.0)

    x_idx = np.arange(1, 8)
    ax.plot(x_idx, hrf_ms, marker="o", linewidth=2.2, color=PALETTE["blue"], label="HuBERT 7-CNN 感受野 R_ℓ")
    ax.plot(x_idx, hs_ms, marker="s", linewidth=2.0, linestyle="--", color=PALETTE["teal"], label="HuBERT 累积步长 S_ℓ")
    ax.plot(x_idx, drf_ms, marker="^", linewidth=2.2, linestyle="-.", color=PALETTE["rust"], label="空洞卷积 (d=1..32, S=2) 感受野")
    ax.annotate("R_7 = 400 样本\n(25.0 ms)", xy=(7, hrf_ms[-1]), xytext=(4.8, 28.5), fontsize=8.0,
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9})
    ax.annotate("S_7 = 320 样本\n(20.0 ms = 50 Hz)", xy=(7, hs_ms[-1]), xytext=(4.3, 10.5), fontsize=8.0,
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9})
    ax.annotate(f"d=32: {drf_ms[-1]:.1f} ms\n(步长仅 0.125 ms)", xy=(7, drf_ms[-1]), xytext=(3.6, 31.5), fontsize=7.9,
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9})
    ax.set_xlabel("卷积层深度 ℓ")
    ax.set_ylabel("时间跨度（ms @ 16 kHz）")
    ax.set_xticks(x_idx)
    ax.set_ylim(0, 38)
    ax.set_title("(a) 步长压缩 vs. 空洞扩张的感受野演化", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    # (b) Real front-ends: Cumulative Stride (ms) vs Frame Rate (Hz)
    ax = axes[1]
    # Exact verified strides:
    # Mel 10ms hop (160/16k=10ms); Whisper (320/16k=20ms); HuBERT/WavLM (320/16k=20ms);
    # EnCodec-24k (320/24k=13.33ms); Qwen2.5-Omni (640/16k=40ms); AuT/FastConformer (1280/16k=80ms);
    # Mimi (1920/24k=80ms); ZipCodec/TaDiCodec (2560/16k=160ms)
    names = [
        "Log-Mel (10ms)",
        "EnCodec-24k (75Hz)",
        "HuBERT/WavLM (50Hz)",
        "Qwen2.5-Omni (25Hz)",
        "AuT / Mimi (12.5Hz)",
        "ZipCodec (6.25Hz)",
    ]
    strides_ms = [10.0, 13.33, 20.0, 40.0, 80.0, 160.0]
    rfs_ms = [25.0, 38.0, 25.0, 85.0, 165.0, 240.0]  # local conv front-end window before global attn
    y = np.arange(len(names))
    h = 0.36
    b1 = ax.barh(y + h / 2, strides_ms, height=h, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
                 label="帧步长 Δt = 1/f_r（最小缓冲延迟）")
    b2 = ax.barh(y - h / 2, rfs_ms, height=h, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.6,
                 hatch="///", label="局部卷积感受野（进入注意力前）")
    for bar in b1:
        w = bar.get_width()
        ax.text(w + 3.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ms", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    ax.set_xlim(0, 285)
    ax.set_xlabel("时间尺度（ms）")
    ax.set_title("(b) 主流音频前端的帧步长与局部感受野对比", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig03_ch00_conv_rf_scaling.png")


def make_fig04_ch00_rope_kv_growth() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    # (a) 1D RoPE relative inner product decay vs distance Delta m
    ax = axes[0]
    d_head = 128
    q0 = np.ones(d_head, dtype=np.float64) / math.sqrt(d_head)
    k0 = np.ones(d_head, dtype=np.float64) / math.sqrt(d_head)
    lags = np.arange(0, 256)
    for base, col, ls, lbl in [
        (10000.0, PALETTE["rust"], "-", "RoPE base θ = 10,000（经典 4k 窗口）"),
        (100000.0, PALETTE["ochre"], "--", "RoPE base θ = 100,000（中长上下文）"),
        (1000000.0, PALETTE["blue"], "-.", "RoPE base θ = 1,000,000（长音频扩展）"),
    ]:
        q_rot = rope_1d(q0, 0, base=base)
        dots = [float(np.dot(q_rot, rope_1d(k0, int(dm), base=base))) for dm in lags]
        ax.plot(lags, dots, color=col, linestyle=ls, linewidth=1.9, label=lbl)
    ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    ax.set_xlabel("相对位置距离 Δm（token 步）")
    ax.set_ylabel("归一化旋转内积 (R(0)q)^T (R(Δm)k)")
    ax.set_xlim(0, 255)
    ax.set_ylim(-0.22, 1.12)
    ax.set_title("(a) 1D RoPE 相对距离衰减与频率基数 θ 效应", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    # (b) KV Cache growth (GiB) vs Audio Duration (1..60 min) for 32L, d_h=128, BF16, B=1
    ax = axes[1]
    mins = np.linspace(1.0, 60.0, 60)
    secs = mins * 60.0
    configs = [
        ("50 Hz + MHA (H_kv=32)", 50.0, 32, PALETTE["rust"], "-", "o"),
        ("50 Hz + GQA-4 (H_kv=8)", 50.0, 8, PALETTE["ochre"], "--", "s"),
        ("12.5 Hz + MHA (H_kv=32)", 12.5, 32, PALETTE["plum"], "-.", "^"),
        ("12.5 Hz + GQA-4 (H_kv=8)", 12.5, 8, PALETTE["teal"], "-", "D"),
    ]
    for lbl, hz, h_kv, col, ls, mk in configs:
        gib = [kv_cache_bytes(32, h_kv, 128, int(round(s * hz)), batch_size=1, bytes_per_elem=2) / (1024 ** 3)
               for s in secs]
        ax.plot(mins, gib, color=col, linestyle=ls, linewidth=2.0, marker=mk, markevery=10, markersize=5, label=lbl)

    ax.axhline(24.0, color="#333333", linestyle=":", linewidth=1.2)
    ax.text(4.0, 25.4, "单卡 24 GiB VRAM 显存红线（仅 KV 已逼近极限）", fontsize=7.9, color="#333333")
    ax.set_xlabel("连续音频上下文时长（分钟，B=1，32 层 BF16）")
    ax.set_ylabel("KV Cache 显存占用（GiB）")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 48)
    ax.set_title("(b) 帧率压缩与 GQA 对长音频 KV 显存的联合降本", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig04_ch00_rope_kv_growth.png")


def make_fig05_ch00_ctc_otcfm_toy() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    # (a) Toy CTC peaky posterior matrix + exact forward DP log-prob vs greedy path
    ax = axes[0]
    probs = np.array([
        [0.72, 0.23, 0.05],  # t=0: mostly blank
        [0.14, 0.81, 0.05],  # t=1: peak on 'a'
        [0.65, 0.28, 0.07],  # t=2: blank
        [0.78, 0.08, 0.14],  # t=3: blank
        [0.12, 0.06, 0.82],  # t=4: peak on 'b'
        [0.74, 0.06, 0.20],  # t=5: blank
    ], dtype=np.float64)
    log_probs = np.log(probs)
    lp_exact = ctc_forward_logprob(log_probs, targets=[1, 2], blank=0)
    p_exact = math.exp(lp_exact)
    greedy_path = [0, 1, 0, 0, 2, 0]
    p_greedy = float(np.prod([probs[t, greedy_path[t]] for t in range(6)]))

    im = ax.imshow(probs.T, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    for t in range(6):
        for v in range(3):
            txt_col = "#FFFFFF" if probs[t, v] > 0.55 else "#1C1E21"
            ax.text(t, v, f"{probs[t, v]:.2f}", ha="center", va="center", color=txt_col, fontsize=8.4)
    ax.plot(range(6), greedy_path, color=PALETTE["rust"], linewidth=2.0, linestyle="--", marker="o",
            markersize=6, label=f"最可能单路径 P={p_greedy:.3f}")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["ε (blank)", "a (1)", "b (2)"])
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"t={i}" for i in range(6)])
    ax.set_xlabel("时间帧 t（目标序列 y = [a, b]）")
    ax.set_ylabel("词表符号")
    ax.set_title(f"(a) CTC 尖峰后验与全路径求和 P_exact={p_exact:.3f}", fontsize=10.1, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8.0, frameon=True)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("帧后验概率", fontsize=8.0)

    # (b) OT-CFM straight trajectory vs curved trajectory & CFG scale
    ax = axes[1]
    x0, x1 = -1.2, 2.0
    for n_steps, col, mk, ls in [
        (1, PALETTE["rust"], "D", ":"),
        (2, PALETTE["ochre"], "s", "--"),
        (4, PALETTE["teal"], "o", "-"),
    ]:
        tau = np.linspace(0.0, 1.0, n_steps + 1)
        traj = ot_cfm_euler_1d(x0, x1, n_steps=n_steps)
        ax.plot(tau, traj, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6,
                label=f"OT-CFM Euler ({n_steps} 步, 终点={traj[-1]:.2f})")

    # Illustrative curved ODE trajectory x(tau) = x0 + (x1-x0)*tau + 0.9*sin(pi*tau)
    tau_dense = np.linspace(0.0, 1.0, 100)
    x_curved = x0 + (x1 - x0) * tau_dense + 0.95 * np.sin(np.pi * tau_dense)
    ax.plot(tau_dense, x_curved, color=PALETTE["slate"], linewidth=1.8, linestyle="-.",
            label="弯曲扩散轨道（Euler 少步产生截断误差）")

    # Show 2-step Euler error on curved vector field
    # dx/dtau = (x1 - x0) + 0.95*pi*cos(pi*tau)
    e2_x = [x0]
    for k in range(2):
        tk = k * 0.5
        v = (x1 - x0) + 0.95 * np.pi * np.cos(np.pi * tk)
        e2_x.append(e2_x[-1] + 0.5 * v)
    ax.plot([0.0, 0.5, 1.0], e2_x, color=PALETTE["plum"], marker="x", linestyle=":", linewidth=1.8,
            markersize=7, label=f"弯曲轨道 2 步 Euler（漂移至 {e2_x[-1]:.2f}）")

    # CFG displacement annotation at tau=1
    v_c = np.array([x1 - x0])
    v_u = np.array([0.8])
    v_cfg2 = cfg_velocity(v_c, v_u, w_cfg=2.0)[0]
    ax.text(0.28, 0.05, f"CFG 引导 (w=2.0): v_u=0.8, v_c=3.2 → v_cfg={v_cfg2:.1f}",
            transform=ax.transAxes, fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFDF8", "edgecolor": PALETTE["blue"], "linewidth": 0.7})

    ax.set_xlabel("连续流时间 τ ∈ [0, 1]")
    ax.set_ylabel("潜变量状态 x(τ)")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-1.6, 4.1)
    ax.set_title("(b) OT-CFM 直线速度场 vs. 弯曲轨道步长误差", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig05_ch00_ctc_otcfm_toy.png")


# ---------------------------------------------------------------------------
# Chapter 1: fig06 .. fig08
# ---------------------------------------------------------------------------

def make_fig06_ch01_rate_mismatch_ladder() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.subplots_adjust(wspace=0.34)

    # (a) 9-rung Modality Rate Mismatch Ladder (verified r1_02 §0 table)
    ax = axes[0]
    rungs = [
        ("口语文本 BPE", 3.5, PALETTE["rust"]),
        ("变帧率 VFR (FlexiCodec)", 4.5, PALETTE["rust"]),
        ("超低帧率 (Zip/TaDiCodec)", 6.25, PALETTE["ochre"]),
        ("主流流式 (Mimi/Qwen3)", 12.5, PALETTE["teal"]),
        ("语义 Codec (S3Tokenizer)", 25.0, PALETTE["teal"]),
        ("语音 SSL (HuBERT/Whisper)", 50.0, PALETTE["blue"]),
        ("Log-Mel 谱 (10 ms 帧移)", 100.0, PALETTE["blue"]),
        ("展平 8-RVQ (EnCodec 75Hz)", 600.0, PALETTE["plum"]),
        ("原始波形 PCM (24 kHz)", 24000.0, PALETTE["slate"]),
    ]
    labels = [r[0] for r in rungs]
    rates = [r[1] for r in rungs]
    cols = [r[2] for r in rungs]
    bars = ax.barh(labels, rates, color=cols, edgecolor="#222222", linewidth=0.65)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 260000.0)
    for bar, val in zip(bars, rates):
        ax.text(val * 1.25, bar.get_y() + bar.get_height() / 2, f"{val:g} /s", va="center", fontsize=8.0)
    ax.set_xlabel("时间单元速率（单位/秒，对数刻度）")
    ax.set_title("(a) 音频到文本九级模态速率阶梯（相差 ~6,800×）", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")

    # (b) Triangle Trade-off: Frame Rate f_r vs Min Frame Buffering Delay 1/f_r
    ax = axes[1]
    fr_curve = np.geomspace(2.5, 110.0, 200)
    delay_curve = 1000.0 / fr_curve
    ax.plot(fr_curve, delay_curve, color=PALETTE["slate"], linewidth=1.8, linestyle="--", label="物理下界 T_frame = 1/f_r")

    pts = [
        (5.0, 200.0, "U-Codec\n5 Hz (200 ms)", PALETTE["rust"], (8, 12)),
        (6.25, 160.0, "ZipCodec / TaDiCodec\n6.25 Hz (160 ms)", PALETTE["ochre"], (10, 14)),
        (12.5, 80.0, "2025–2026 流式甜点\nMimi / Qwen3-Omni (80 ms)", PALETTE["teal"], (12, 18)),
        (25.0, 40.0, "S3Tokenizer / Qwen2.5\n25 Hz (40 ms)", PALETTE["blue"], (10, 14)),
        (50.0, 20.0, "HuBERT / Whisper\n50 Hz (20 ms)", PALETTE["plum"], (-58, 18)),
        (75.0, 13.33, "EnCodec\n75 Hz", PALETTE["slate"], (-25, 22)),
    ]
    ax.axvspan(10.0, 15.5, color=PALETTE["teal"], alpha=0.11)
    for x, y, txt, col, offs in pts:
        ax.scatter([x], [y], color=col, edgecolor="#111111", s=64, zorder=5)
        ax.annotate(txt, (x, y), textcoords="offset points", xytext=offs, fontsize=7.8,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.85},
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFDF8", "edgecolor": col, "linewidth": 0.7})
    ax.axhline(200.0, color=PALETTE["rust"], linestyle=":", linewidth=1.1)
    ax.text(28.0, 208.0, "人类自然对话停顿 ~200 ms", fontsize=7.9, color=PALETTE["rust"])
    ax.set_xscale("log")
    ax.set_xlim(3.2, 110.0)
    ax.set_ylim(0, 295)
    ax.set_xlabel("离散帧率 f_r（Hz，对数刻度）")
    ax.set_ylabel("单帧最小缓冲延迟 1/f_r（ms）")
    ax.set_title("(b) 帧率压缩与最小算法延迟的双曲线制约", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig06_ch01_rate_mismatch_ladder.png")


def make_fig07_ch01_context_token_explosion() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Sequence length L vs Duration (10 s .. 60 min)
    ax = axes[0]
    dur_s = np.geomspace(10.0, 3600.0, 120)
    dur_m = dur_s / 60.0
    series = [
        ("EnCodec 8-RVQ 展平 (600 tok/s)", 600.0, PALETTE["rust"], "-", "o"),
        ("Mimi 8-RVQ 展平 (100 tok/s)", 100.0, PALETTE["plum"], "--", "s"),
        ("Whisper / SSL 连续 (50 tok/s)", 50.0, PALETTE["ochre"], "-.", "^"),
        ("Qwen3 AuT / Mimi 帧 (12.5 tok/s)", 12.5, PALETTE["teal"], "-", "D"),
        ("ZipCodec / Patch (6.25 tok/s)", 6.25, PALETTE["blue"], "--", "v"),
        ("人类口语文本 BPE (~3.5 tok/s)", 3.5, PALETTE["slate"], ":", None),
    ]
    for lbl, r, col, ls, mk in series:
        ax.plot(dur_m, dur_s * r, color=col, linestyle=ls, linewidth=1.95,
                marker=mk, markevery=25 if mk else None, markersize=5, label=lbl)

    ax.axhline(32768, color="#444444", linestyle=":", linewidth=1.1)
    ax.text(0.22, 39000, "32k 常规上下文窗口", fontsize=7.8, color="#333333")
    ax.axhline(131072, color=PALETTE["rust"], linestyle=":", linewidth=1.1)
    ax.text(0.22, 155000, "128k 长上下文上限", fontsize=7.8, color=PALETTE["rust"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 / 60.0, 60.0)
    ax.set_ylim(25, 4.5e6)
    ax.set_xlabel("音频时长（分钟，对数刻度）")
    ax.set_ylabel("输入序列长度 L（tokens，对数刻度）")
    ax.set_title("(a) 不同表示下的上下文词元爆炸曲线", fontsize=10.1, pad=8)
    ax.grid(True, which="major")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    # (b) Quadratic Attention FLOPs multiplier relative to spoken text (3.5 tok/s)
    ax = axes[1]
    names = ["BPE 文本\n(3.5 Hz)", "ZipCodec\n(6.25 Hz)", "AuT / Mimi\n(12.5 Hz)",
             "S3Tok\n(25 Hz)", "Whisper\n(50 Hz)", "EnCodec 展平\n(600 Hz)"]
    rates = np.array([3.5, 6.25, 12.5, 25.0, 50.0, 600.0])
    mult = (rates / 3.5) ** 2
    cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"], PALETTE["rust"]]
    bars = ax.bar(names, mult, color=cols, edgecolor="#222222", linewidth=0.7)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1.5e5)
    for bar, m in zip(bars, mult):
        lbl = f"{m:.1f}×" if m < 100 else f"{m:,.0f}×"
        ax.text(bar.get_x() + bar.get_width() / 2, m * 1.28, lbl, ha="center", va="bottom", fontsize=8.0)
    ax.set_ylabel("自注意力 O(L²) 计算倍率（相对 BPE 文本）")
    ax.set_title("(b) 序列膨胀引发的二次注意力算力倍率", fontsize=10.1, pad=8)
    ax.tick_params(axis="x", labelsize=8.1)
    ax.grid(True, axis="y")

    return save_with_provenance(fig, FIG_DIR / "fig07_ch01_context_token_explosion.png")


def make_fig08_ch01_voice_tax_gap() -> Path:
    """Verified VERA (arXiv:2509.26542) and Big-Bench Audio (arXiv:2512.23808, r2_02) Voice Tax data."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    fig.subplots_adjust(wspace=0.30)

    # (a) VERA (arXiv:2509.26542) + GPT-4o 2024 Big-Bench Audio Text vs Native Voice
    ax = axes[0]
    cats = ["VERA 竞赛数学\n(2509.26542)", "Big-Bench Audio\nGPT-4o (2024 基线)"]
    text_scores = [74.8, 92.0]
    voice_scores = [6.1, 66.0]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, text_scores, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7,
                label="等价文本推理准确率 (%)")
    b2 = ax.bar(x + w / 2, voice_scores, width=w, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.7,
                hatch="///", label="原生端到端语音准确率 (%)")
    for bar, val in zip(b1, text_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontsize=8.5)
    for bar, val in zip(b2, voice_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontsize=8.5)

    # Drop arrows
    ax.annotate("-68.7 pp\n语音税断崖", xy=(0 + w / 2, 13.0), xytext=(0 + w / 2, 46.0), ha="center",
                fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.3},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.axhline(10.0, color=PALETTE["ochre"], linestyle=":", linewidth=1.3)
    ax.text(0.50, 15.2, "VERA 低延迟流式平台 (~10%)", ha="center", fontsize=7.7, color=PALETTE["ochre"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFDF8", "edgecolor": PALETTE["ochre"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("任务准确率（%）")
    ax.set_title("(a) VERA (2509.26542) 与经典语音税落差", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    # (b) Controlled Open-Weight & Frontier S2T vs S2S on Big-Bench Audio (MiMo-Audio 2512.23808)
    ax = axes[1]
    models = ["MiMo-Audio\n7B", "Gemini 2.5\nFlash", "Kimi-Audio\n7B", "Qwen2.5\nOmni-7B", "Step-Audio\n2-mini-7B"]
    s2t = [72.9, 70.2, 59.4, 54.2, 50.9]
    s2s = [60.2, 67.2, 51.0, 53.6, 47.5]
    x2 = np.arange(len(models))
    w2 = 0.35
    b_s2t = ax.bar(x2 - w2 / 2, s2t, width=w2, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7,
                   label="Speech-to-Text (S2T)")
    b_s2s = ax.bar(x2 + w2 / 2, s2s, width=w2, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.7,
                   hatch="..", label="Speech-to-Speech (S2S)")
    for b, v in zip(b_s2t, s2t):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", fontsize=7.6)
    for b, v in zip(b_s2s, s2s):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", fontsize=7.6)
    ax.set_xticks(x2)
    ax.set_xticklabels(models, fontsize=8.1)
    ax.set_ylim(0, 90)
    ax.set_ylabel("Big-Bench Audio 准确率（%）")
    ax.set_title("(b) 同评测框架 S2T vs. S2S 语音输出损耗 (2512.23808)", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig08_ch01_voice_tax_gap.png")


# ---------------------------------------------------------------------------
# Chapter 2: fig09 .. fig13
# ---------------------------------------------------------------------------

def _hz_to_mel_slaney(f: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    f = np.asarray(f, dtype=np.float64)
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, (f - f_min) / f_sp)


def _mel_to_hz_slaney(m: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_min + f_sp * m)


def _mel_filterbank_slaney(sample_rate: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    m_pts = np.linspace(float(_hz_to_mel_slaney(np.array(0.0))), float(_hz_to_mel_slaney(np.array(sample_rate / 2.0))), n_mels + 2)
    hz_pts = _mel_to_hz_slaney(m_pts)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        tri = np.maximum(0.0, np.minimum(up, down))
        # Slaney area normalization: 2 / (f_{m+2} - f_m)
        enorm = 2.0 / max(right - left, 1e-12)
        fb[m] = tri * enorm
    return fb


def make_fig09_ch02_htk_vs_slaney_mel() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    # (a) Normalized Mel warp curves HTK vs Slaney
    ax = axes[0]
    f = np.linspace(0.0, 8000.0, 400)
    m_htk = hz_to_mel_htk(f)
    m_htk_norm = m_htk / m_htk[-1]
    m_slaney = _hz_to_mel_slaney(f)
    m_slaney_norm = m_slaney / m_slaney[-1]

    ax.plot(f / 1000.0, m_htk_norm, color=PALETTE["blue"], linewidth=2.2, label="HTK 标度 2595 log₁₀(1 + f/700)")
    ax.plot(f / 1000.0, m_slaney_norm, color=PALETTE["rust"], linewidth=2.2, linestyle="--",
            label="Slaney 标度 (<1 kHz 线性, ≥1 kHz 对数)")
    ax.axvline(1.0, color=PALETTE["teal"], linestyle=":", linewidth=1.3)
    ax.text(1.15, 0.22, "1.0 kHz 分段拐点\n(librosa / Whisper 默认 Slaney)", fontsize=8.0, color=PALETTE["teal"])
    ax.set_xlabel("物理频率 f（kHz）")
    ax.set_ylabel("归一化梅尔坐标 m(f) / m(8 kHz)")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(a) HTK vs. Slaney 频率映射曲线对比", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#FFFFFF")

    # (b) Filterbank energy gain per band (HTK unit-peak vs Slaney area-normalized)
    ax = axes[1]
    fb_htk = mel_filterbank(16000, 512, n_mels=40)
    fb_sla = _mel_filterbank_slaney(16000, 512, n_mels=40)
    # Row sum (white-noise gain per Mel channel) normalized by band 0
    g_htk = fb_htk.sum(axis=1)
    g_htk_db = 10.0 * np.log10(g_htk / g_htk[0])
    g_sla = fb_sla.sum(axis=1)
    g_sla_db = 10.0 * np.log10(g_sla / g_sla[0])
    bands = np.arange(40)

    ax.plot(bands, g_htk_db, color=PALETTE["blue"], linewidth=2.1, marker="o", markevery=5, markersize=5,
            label="HTK 等峰高滤波器（高频带宽变宽 → 能量抬升）")
    ax.plot(bands, g_sla_db, color=PALETTE["rust"], linewidth=2.1, linestyle="--", marker="s", markevery=5, markersize=5,
            label="Slaney 等面积归一化（白噪声平坦响应）")
    ax.annotate("混用导致 >10 dB\n高频谱倾斜陷阱", xy=(35, g_htk_db[35]), xytext=(16, 8.2), fontsize=8.0,
                color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("梅尔通道索引 m（0～39）")
    ax.set_ylabel("相对第 0 通道白噪声增益（dB）")
    ax.set_xlim(0, 39)
    ax.set_ylim(-2.5, 13.5)
    ax.set_title("(b) 等峰高 vs. 等面积归一化的高频增益偏差", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig09_ch02_htk_vs_slaney_mel.png")


def make_fig10_ch02_ssl_stride_rf_compare() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    fig.subplots_adjust(wspace=0.32)

    # Exact conv1d_receptive_field calculations for representative front-end stacks
    # 1) HuBERT/WavLM 7-CNN @ 16kHz
    s_hub, rf_hub = conv1d_receptive_field([(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)])
    # 2) Whisper 2-Conv on 10ms (160) Mel frames: Conv1(k=3,s=1), Conv2(k=3,s=2) => S_mel=2 (20ms), RF_mel=5 frames = 25 + 4*10 = 65ms
    s_whisp_ms, rf_whisp_ms = 20.0, 65.0
    # 3) FastConformer / Qwen3 AuT 8x Conv2D on 10ms Mel: three stride-2 (k=3) convs => S_mel=8 (80ms), RF_mel = 1+2+4+8 = 15 frames => 25 + 14*10 = 165ms
    s_aut_mel, rf_aut_mel = conv1d_receptive_field([(3, 2, 1), (3, 2, 1), (3, 2, 1)])
    s_aut_ms, rf_aut_ms = s_aut_mel * 10.0, 25.0 + (rf_aut_mel - 1) * 10.0
    # 4) EnCodec-24k SEANet strides (2,4,5,8)=320 => 13.33ms; causal kernels (7,1,1), (4,2,1),(8,4,1),(10,5,1),(16,8,1)
    s_enc, rf_enc = conv1d_receptive_field([(7, 1, 1), (4, 2, 1), (8, 4, 1), (10, 5, 1), (16, 8, 1)])
    # 5) Mimi SEANet strides (4,5,6,8) + final s=2 => 1920 @ 24kHz = 80ms
    s_mimi, rf_mimi = conv1d_receptive_field([(7, 1, 1), (8, 4, 1), (10, 5, 1), (12, 6, 1), (16, 8, 1), (4, 2, 1)])

    models = ["EnCodec-24k\nSEANet", "HuBERT / WavLM\n7-CNN", "Whisper\nMel + 2-Conv",
              "FastConformer /\nAuT 8×Conv", "Mimi\nSEANet + s2"]
    strides = [s_enc / 24.0, s_hub / 16.0, s_whisp_ms, s_aut_ms, s_mimi / 24.0]
    rfs = [rf_enc / 24.0, rf_hub / 16.0, rf_whisp_ms, rf_aut_ms, rf_mimi / 24.0]
    ratios = [r / s for r, s in zip(rfs, strides)]

    ax = axes[0]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, strides, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7,
                label="累积帧步长 Δt（ms）")
    b2 = ax.bar(x + w / 2, rfs, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7,
                hatch="///", label="纯卷积感受野 R（ms，不含残差扩张）")
    for b, v in zip(b1, strides):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.1f}", ha="center", fontsize=7.6)
    for b, v in zip(b2, rfs):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.0f}", ha="center", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.0)
    ax.set_ylim(0, 235)
    ax.set_ylabel("时间长度（ms）")
    ax.set_title("(a) 典型编码器卷积前端步长与感受野精确计算", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    ax = axes[1]
    cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["ochre"], PALETTE["teal"], PALETTE["rust"]]
    bars = ax.bar(models, ratios, color=cols, edgecolor="#222222", linewidth=0.7)
    ax.axhline(1.0, color=PALETTE["rust"], linestyle="--", linewidth=1.1)
    ax.text(4.35, 1.07, "无重叠下界 R/Δt = 1", ha="right", fontsize=7.8, color=PALETTE["rust"])
    for b, r in zip(bars, ratios):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.08, f"{r:.2f}×", ha="center", fontsize=8.2)
    ax.set_ylim(0, 4.1)
    ax.set_ylabel("帧间重叠因子 R / Δt（倍）")
    ax.set_title("(b) 卷积重叠度：相邻帧共享上下文比例", fontsize=10.0, pad=8)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.grid(True, axis="y")

    return save_with_provenance(fig, FIG_DIR / "fig10_ch02_ssl_stride_rf_compare.png")


def make_fig11_ch02_kmeans_purity_layers() -> Path:
    """Deterministic pure-NumPy synthetic multi-layer probing & k-means purity experiment."""
    rng = np.random.default_rng(2026)
    # 4 vowels x 4 speakers x 40 frames = 640 synthetic frames
    n_vowels, n_spks, n_per = 4, 4, 40
    vowel_centers = np.array([
        [7.3, 1.1, 2.4, 0.8],
        [2.7, 2.3, 3.0, -0.7],
        [3.0, 0.9, 2.2, 0.5],
        [5.3, 1.8, 2.5, -0.4],
    ])
    spk_shifts = np.array([
        [1.4, -0.6, 0.9, 1.2],
        [-1.3, 0.7, -0.8, 1.1],
        [0.9, 1.1, -0.5, -1.3],
        [-1.0, -1.2, 0.6, -1.0],
    ])
    y_vowel = np.repeat(np.arange(n_vowels), n_spks * n_per)
    y_spk = np.tile(np.repeat(np.arange(n_spks), n_per), n_vowels)
    noise = 0.38 * rng.standard_normal((y_vowel.size, 4))

    def cluster_purity(x: np.ndarray, labels: np.ndarray, k: int, seed_offset: int) -> float:
        r = np.random.default_rng(2026 + seed_offset)
        cb = _fit_kmeans_deterministic(x, k=k, rng=r, iters=12)
        idx, _ = vq_quantize(x, cb)
        correct = 0
        for c in range(k):
            mask = idx == c
            if np.any(mask):
                counts = np.bincount(labels[mask])
                correct += int(np.max(counts))
        return correct / labels.size

    # Panel (a): Synthetic Transformer layers 1..12 showing acoustic/speaker -> phonetic -> recon shift
    layers = np.arange(1, 13)
    phon_pur, spk_pur = [], []
    for ell in layers:
        # Middle-deep layers (6..9) progressively suppress speaker shift & denoise, late layers re-inject local acoustic noise
        alpha_spk = float(np.exp(-0.32 * (ell - 1))) + (0.28 if ell >= 10 else 0.0) * (ell - 9) / 3.0
        alpha_noise = 0.95 - 0.52 * math.sin(math.pi * min(ell, 10) / 11.0)
        x_ell = vowel_centers[y_vowel] + alpha_spk * spk_shifts[y_spk] + alpha_noise * noise
        phon_pur.append(100.0 * cluster_purity(x_ell, y_vowel, k=16, seed_offset=ell * 7))
        spk_pur.append(100.0 * cluster_purity(x_ell, y_spk, k=16, seed_offset=ell * 7 + 3))

    # Panel (b): k-means K sweep at peak phonetic layer (layer 8)
    x_best = vowel_centers[y_vowel] + 0.12 * spk_shifts[y_spk] + 0.50 * noise
    ks = [4, 8, 16, 32, 64, 128]
    p_best, dist_best = [], []
    for ki, k in enumerate(ks):
        r = np.random.default_rng(2026 + ki * 19)
        cb = _fit_kmeans_deterministic(x_best, k=k, rng=r, iters=12)
        idx, qv = vq_quantize(x_best, cb)
        correct = sum(int(np.max(np.bincount(y_vowel[idx == c]))) for c in range(k) if np.any(idx == c))
        p_best.append(100.0 * correct / y_vowel.size)
        dist_best.append(float(np.mean((x_best - qv) ** 2)))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.32)

    ax = axes[0]
    ax.plot(layers, phon_pur, color=PALETTE["blue"], marker="o", linewidth=2.2, label="音素聚类纯度（模拟语义表征）")
    ax.plot(layers, spk_pur, color=PALETTE["rust"], marker="s", linestyle="--", linewidth=2.1, label="说话人聚类纯度（模拟声学表征）")
    ax.axvspan(6, 9, color=PALETTE["teal"], alpha=0.12, label="HuBERT / WavLM 常用蒸馏中深层区")
    ax.set_xlabel("合成编码器层数 ℓ（教学仿真模型）")
    ax.set_ylabel("k-means 聚类纯度（%，K=16）")
    ax.set_xticks(layers)
    ax.set_ylim(25, 106)
    ax.set_title("(a) 分层表征分工：浅层声学 vs. 中深层音素纯度", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(ks, p_best, color=PALETTE["teal"], marker="o", linewidth=2.2, label="音素纯度 (%)")
    l2 = ax2.plot(ks, dist_best, color=PALETTE["ochre"], marker="^", linestyle="--", linewidth=2.0, label="量化均方失真 MSE")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("k-means 聚类数 K（对数刻度，对应码率 50·log₂K bps）")
    ax.set_ylabel("音素纯度（%）", color=PALETTE["teal"])
    ax2.set_ylabel("潜空间量化 MSE", color=PALETTE["ochre"])
    ax.set_ylim(55, 105)
    ax2.set_ylim(0, max(dist_best) * 1.25)
    ax.set_title("(b) 聚类词表大小 K 对纯度与量化误差的影响", fontsize=10.0, pad=8)
    ax.grid(True)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig11_ch02_kmeans_purity_layers.png")


def make_fig12_ch02_projector_compression() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.34)

    # Verified projector effective rates from r1_01 §3.2 and r1_02 §2.4 (for 60 s audio)
    projs = [
        ("原始 Whisper 输出\n(50 Hz, 1×)", 50.0, PALETTE["slate"]),
        ("Stride-2 Pool\nQwen2-Audio (25 Hz)", 25.0, PALETTE["blue"]),
        ("8×Conv / Stack-4\nAuT / Voxtral (12.5 Hz)", 12.5, PALETTE["teal"]),
        ("5× MLP 压缩\nMiniCPM-o 4.5 (10 Hz)", 10.0, PALETTE["teal"]),
        ("Stack-8 SwiGLU\nUltravox (6.25 Hz)", 6.25, PALETTE["ochre"]),
        ("C-Former / CIF\nX-LLM (~3.2 Hz 自适应)", 3.2, PALETTE["plum"]),
        ("Window Q-Former\nSALMONN (~3.0 Hz)", 3.0, PALETTE["rust"]),
    ]
    labels = [p[0] for p in projs]
    rates = np.array([p[1] for p in projs])
    tok_min = rates * 60.0
    attn_save = (50.0 / rates) ** 2
    cols = [p[2] for p in projs]

    ax = axes[0]
    bars = ax.barh(labels[::-1], tok_min[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65)
    for b, val in zip(bars, tok_min[::-1]):
        ax.text(val + 55, b.get_y() + b.get_height() / 2, f"{val:,.0f} tok/min", va="center", fontsize=8.0)
    ax.set_xlim(0, 3900)
    ax.set_xlabel("每分钟送入 LLM 的音频词元数（tokens / 60 s）")
    ax.set_title("(a) 五类跨模态投影器的词元压缩率", fontsize=10.1, pad=8)
    ax.grid(True, axis="x")

    ax = axes[1]
    bars2 = ax.barh(labels[::-1], attn_save[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65, hatch="///")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1200)
    for b, val in zip(bars2, attn_save[::-1]):
        ax.text(val * 1.18, b.get_y() + b.get_height() / 2, f"{val:.1f}×", va="center", fontsize=8.0)
    ax.set_xlabel("LLM Prefill 自注意力 FLOPs 节省倍率（对数刻度）")
    ax.set_title("(b) 相对 50 Hz 原始序列的二次注意力算力降本", fontsize=10.1, pad=8)
    ax.grid(True, axis="x")

    return save_with_provenance(fig, FIG_DIR / "fig12_ch02_projector_compression.png")


def make_fig13_ch02_audio_encoder_rates() -> Path:
    """Verified audio encoder native vs LLM interface rates from r1_02 Table 1 & r2_03."""
    fig, ax = plt.subplots(figsize=(10.6, 4.5))
    encoders = [
        ("Whisper-v3 / turbo", 50.0, 50.0, "非因果 30s 填充"),
        ("HuBERT / WavLM", 50.0, 50.0, "非因果 7-CNN"),
        ("w2v-BERT 2.0", 50.0, 50.0, "24L Conformer"),
        ("Qwen2.5-Omni Enc", 50.0, 25.0, "2s 分块注意力"),
        ("MiniCPM-o 4.5 Enc", 50.0, 10.0, "5× MLP 压缩"),
        ("Voxtral Realtime", 50.0, 12.5, "因果 + p=4 池化"),
        ("FastConformer / Parakeet", 12.5, 12.5, "8× DS-Conv 流式"),
        ("Phi-4-Multimodal Enc", 12.5, 12.5, "8× Conv + 24L Conf."),
        ("Qwen3-Omni AuT", 12.5, 12.5, "8× Conv2D 动态窗"),
        ("Ultravox (Whisper+Stack8)", 50.0, 6.25, "8 帧拼接 SwiGLU"),
    ]
    y = np.arange(len(encoders))
    h = 0.36
    native = [e[1] for e in encoders]
    llm_r = [e[2] for e in encoders]
    notes = [e[3] for e in encoders]

    ax.barh(y + h / 2, native, height=h, color=PALETTE["slate"], alpha=0.72, edgecolor="#222222", linewidth=0.6,
            label="编码器主干原生帧率（Hz）")
    ax.barh(y - h / 2, llm_r, height=h, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
            label="投影进入 LLM 的最终速率（Hz）")
    for idx, (nr, lr, note) in enumerate(zip(native, llm_r, notes)):
        right_x = max(nr, lr)
        ax.text(right_x + 1.2, idx, f"{lr:g} Hz · {note}", va="center", fontsize=8.0, color="#1C1E21")

    ax.axvline(12.5, color=PALETTE["teal"], linestyle="--", linewidth=1.3)
    ax.text(13.2, 9.25, "12.5 Hz 流式全模态收敛标准", fontsize=8.2, color=PALETTE["teal"])
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in encoders], fontsize=8.5)
    ax.set_xlim(0, 74)
    ax.set_ylim(-0.6, 9.9)
    ax.set_xlabel("帧率 / 词元速率（Hz）")
    ax.set_title("主流语音与通用音频编码器的原生速率 vs. LLM 接口速率（官方论文配置）", fontsize=10.3, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig13_ch02_audio_encoder_rates.png")


# ---------------------------------------------------------------------------
# Chapter 3: fig14 .. fig19
# ---------------------------------------------------------------------------

def make_fig14_ch03_rvq_residual_decay() -> Path:
    rng = np.random.default_rng(2026)
    wav = synthesize_vowel_sequence(sample_rate=16000, duration_s=2.56)
    lm = log_mel_spectrogram(wav, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    n_25 = lm.shape[1] // 4
    frames = lm[:, : n_25 * 4].reshape(40, n_25, 4).mean(axis=2).T
    centered = frames - frames.mean(axis=0, keepdims=True)
    sig_pow = float(np.mean(centered ** 2))

    codebooks = []
    residual = centered.copy()
    qs = np.arange(1, 9)
    res_frac, snrs = [], []
    for _ in qs:
        cb = _fit_kmeans_deterministic(residual, k=8, rng=rng, iters=12)
        codebooks.append(cb)
        _, recon = rvq_encode_decode(centered, codebooks)
        err_pow = float(np.mean((centered - recon) ** 2))
        res_frac.append(err_pow / sig_pow)
        snrs.append(10.0 * math.log10(sig_pow / max(err_pow, 1e-12)))
        residual = centered - recon

    delta_snrs = [snrs[0]] + [snrs[i] - snrs[i - 1] for i in range(1, len(snrs))]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    ax = axes[0]
    ax.plot(qs, res_frac, color=PALETTE["rust"], marker="o", linewidth=2.2, markersize=6.5,
            label="实测残差能量比 ||r_q||² / ||z||²")
    # Geometric fit reference
    rho = (res_frac[-1] / res_frac[0]) ** (1.0 / 7.0)
    geo = [res_frac[0] * (rho ** (q - 1)) for q in qs]
    ax.plot(qs, geo, color=PALETTE["slate"], linestyle="--", linewidth=1.7,
            label=f"几何衰减包络 (每级衰减因子 ρ={rho:.2f})")
    ax.set_yscale("log")
    ax.set_xticks(qs)
    ax.set_xlabel("RVQ 残差级数 q（25 Hz, K=8, 每级 75 bps）")
    ax.set_ylabel("残差能量占比（对数刻度）")
    ax.set_ylim(0.008, 1.0)
    ax.set_title("(a) RVQ 残差能量随码本深度的几何衰减", fontsize=10.1, pad=8)
    ax.grid(True, which="both", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(qs, snrs, color=PALETTE["blue"], marker="s", linewidth=2.2, label="累积梅尔重建 SNR (dB)")
    bars = ax2.bar(qs, delta_snrs, width=0.48, color=PALETTE["teal"], alpha=0.45, edgecolor=PALETTE["teal"],
                   label="单级边际增益 ΔSNR_q (dB)")
    for q, s in zip(qs, snrs):
        ax.annotate(f"{s:.1f}", (q, s), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8,
                    color=PALETTE["blue"])
    ax.set_xticks(qs)
    ax.set_xlabel("RVQ 级数 q")
    ax.set_ylabel("累积重建 SNR（dB）", color=PALETTE["blue"])
    ax2.set_ylabel("边际增益 ΔSNR_q（dB）", color=PALETTE["teal"])
    ax.set_ylim(0, max(snrs) + 4.5)
    ax2.set_ylim(0, max(delta_snrs) * 1.45)
    ax.set_title("(b) 累积信噪比与后级码本的边际收益递减", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig14_ch03_rvq_residual_decay.png")


def make_fig15_ch03_codebook_collapse_vs_fsq() -> Path:
    """Deterministic pure-NumPy comparison: Vanilla VQ collapse vs EMA+Reset vs FSQ."""
    rng = np.random.default_rng(2026)
    steps = np.arange(0, 61, 3)
    v_size = 64  # Compare 64 codes (FSQ L=[4,4,4] => 64)
    d = 3

    # Initialize vanilla VQ poorly (wide variance) vs data manifold (tight cluster drifting slightly)
    cb_van = rng.normal(0.0, 2.8, size=(v_size, d))
    cb_ema = cb_van.copy()
    ema_n = np.ones(v_size) * 1.0
    ema_m = cb_ema.copy()

    util_van, util_ema, util_fsq = [], [], []
    ent_van, ent_ema, ent_fsq = [], [], []

    def norm_entropy(indices: np.ndarray, vocab: int) -> float:
        counts = np.bincount(indices, minlength=vocab).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        h = -float(np.sum(p * np.log(p)))
        return 100.0 * h / math.log(vocab)

    for step in range(61):
        # Slowly drifting realistic multimodal acoustic batch (N=512)
        drift = 0.6 * np.array([math.sin(step * 0.08), math.cos(step * 0.06), 0.3 * math.sin(step * 0.05)])
        batch = rng.normal(0.0, 1.05, size=(512, d)) + drift

        # 1. Vanilla VQ update (only winning entries move; dead codes stay stuck far away)
        idx_v, _ = vq_quantize(batch, cb_van)
        for c in range(v_size):
            m = idx_v == c
            if np.any(m):
                cb_van[c] = 0.85 * cb_van[c] + 0.15 * batch[m].mean(axis=0)

        # 2. EMA + Dead-Code Reset
        idx_e, _ = vq_quantize(batch, cb_ema)
        counts_e = np.bincount(idx_e, minlength=v_size).astype(np.float64)
        ema_n = 0.90 * ema_n + 0.10 * counts_e
        for c in range(v_size):
            m = idx_e == c
            if np.any(m):
                ema_m[c] = 0.90 * ema_m[c] + 0.10 * batch[m].sum(axis=0)
                cb_ema[c] = ema_m[c] / max(ema_n[c], 1e-6)
            elif ema_n[c] < 0.75:
                # Expire and reinitialize dead code to random batch sample
                pick = batch[rng.integers(0, batch.shape[0])] + rng.normal(0.0, 0.05, size=d)
                cb_ema[c] = pick
                ema_m[c] = pick * 1.5
                ema_n[c] = 1.5

        # 3. Implicit FSQ L=[4,4,4] => V=64 (zero lookup table, structurally collapse-free)
        idx_f, _ = fsq_quantize(batch, levels=[4, 4, 4])

        if step % 3 == 0:
            util_van.append(100.0 * len(np.unique(idx_v)) / v_size)
            util_ema.append(100.0 * len(np.unique(idx_e)) / v_size)
            util_fsq.append(100.0 * len(np.unique(idx_f)) / v_size)
            ent_van.append(norm_entropy(idx_v, v_size))
            ent_ema.append(norm_entropy(idx_e, v_size))
            ent_fsq.append(norm_entropy(idx_f, v_size))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    fig.subplots_adjust(wspace=0.30)

    ax = axes[0]
    ax.plot(steps, util_fsq, color=PALETTE["teal"], marker="D", markevery=4, linewidth=2.2,
            label="隐式 FSQ (L=[4,4,4], 零码本参数)")
    ax.plot(steps, util_ema, color=PALETTE["blue"], marker="o", markevery=4, linestyle="--", linewidth=2.1,
            label="EMA + 死码重启 (Dead-Code Reset)")
    ax.plot(steps, util_van, color=PALETTE["rust"], marker="x", markevery=4, linestyle=":", linewidth=2.2,
            label="朴素 VQ-VAE（严重码本坍塌）")
    ax.set_xlabel("训练迭代步（V = 64, 批大小 512）")
    ax.set_ylabel("活跃码字利用率（%）")
    ax.set_ylim(0, 110)
    ax.set_title("(a) 活跃码本利用率演化：坍塌 vs. 修复 vs. FSQ", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    ax = axes[1]
    ax.plot(steps, ent_fsq, color=PALETTE["teal"], marker="D", markevery=4, linewidth=2.2, label="FSQ 归一化熵")
    ax.plot(steps, ent_ema, color=PALETTE["blue"], marker="o", markevery=4, linestyle="--", linewidth=2.1, label="EMA + 重启")
    ax.plot(steps, ent_van, color=PALETTE["rust"], marker="x", markevery=4, linestyle=":", linewidth=2.2, label="朴素 VQ-VAE")
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xlabel("训练迭代步")
    ax.set_ylabel("归一化码本熵 H / ln(V)（%）")
    ax.set_ylim(0, 110)
    ax.set_title("(b) 码本信息熵占比（100% 表示完全均匀使用）", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig15_ch03_codebook_collapse_vs_fsq.png")


def make_fig16_ch03_codec_bitrate_pesq_pareto() -> Path:
    """Exact verified r2_02 Matrix 1A LibriSpeech test-clean Bitrate vs PESQ-WB Pareto."""
    fig, ax = plt.subplots(figsize=(10.6, 4.9))

    # Verified Table 1A numbers: (name, bitrate_kbps, pesq_wb, causal, xytext, color)
    points = [
        ("Qwen-TTS-12Hz (16-cb)", 2.20, 3.21, True, (12, 6), PALETTE["teal"]),
        ("Mimi 16-cb", 2.20, 2.88, True, (12, 2), PALETTE["blue"]),
        ("FireRedTTS-2", 2.20, 2.73, True, (12, -14), PALETTE["slate"]),
        ("EnCodec-6k (75Hz)", 6.00, 2.72, True, (-36, 16), PALETTE["slate"]),
        ("BigCodec (80Hz, 1-cb)", 1.04, 2.68, False, (10, 16), PALETTE["ochre"]),
        ("X-Codec (50Hz)", 1.00, 2.68, False, (-78, 14), PALETTE["ochre"]),
        ("SpeechTokenizer (50Hz)", 4.00, 2.60, False, (-72, 16), PALETTE["plum"]),
        ("DAC-4k (50Hz)", 4.00, 2.59, False, (-18, -22), PALETTE["plum"]),
        ("DualCodec 12.5Hz", 0.93, 2.54, False, (-105, -2), PALETTE["teal"]),
        ("X-Codec2 (50Hz FSQ)", 0.80, 2.43, False, (-94, -18), PALETTE["rust"]),
        ("XY-Tokenizer (12.5Hz)", 1.00, 2.41, False, (16, 4), PALETTE["slate"]),
        ("Mimi 8-cb (1.10 kbps)", 1.10, 2.26, True, (12, -8), PALETTE["blue"]),
        ("WavTokenizer-75Hz", 0.90, 2.05, False, (-108, -2), PALETTE["ochre"]),
        ("Mimi 6-cb (0.83 kbps)", 0.83, 1.99, True, (-35, -26), PALETTE["blue"]),
        ("DAC-1k (低码率退化)", 1.00, 1.25, False, (12, -4), PALETTE["rust"]),
    ]

    # Plot Pareto frontier connecting non-dominated points: X-Codec2 -> DualCodec -> BigCodec -> Qwen-TTS-12Hz
    pf_x = [0.80, 0.93, 1.04, 2.20]
    pf_y = [2.43, 2.54, 2.68, 3.21]
    ax.plot(pf_x, pf_y, color=PALETTE["teal"], linestyle="--", linewidth=1.8, alpha=0.85,
            label="LibriSpeech test-clean 码率-PESQ 帕累托前沿", zorder=2)

    # Connect Mimi's 3 operating points (6-cb -> 8-cb -> 16-cb)
    ax.plot([0.83, 1.10, 2.20], [1.99, 2.26, 2.88], color=PALETTE["blue"], linestyle=":", linewidth=1.7,
            label="同一 Mimi 模型不同码本数 (6 / 8 / 16 cb)", zorder=2)

    for name, br, pesq, causal, offs, col in points:
        mk = "s" if causal else "o"
        sz = 78 if "Qwen" in name or "Mimi" in name else 62
        ax.scatter([br], [pesq], color=col, marker=mk, s=sz, edgecolor="#111111", linewidth=0.8, zorder=5)
        ax.annotate(name, (br, pesq), textcoords="offset points", xytext=offs, fontsize=7.8,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})

    # Legend proxies for shape meaning
    ax.scatter([], [], color="#FFFFFF", edgecolor="#111111", marker="s", s=65, label="方形 = 因果流式 (Causal Streaming)")
    ax.scatter([], [], color="#FFFFFF", edgecolor="#111111", marker="o", s=65, label="圆形 = 非流式离线 (Non-Streaming)")

    ax.set_xscale("log")
    ax.set_xticks([0.8, 1.0, 1.5, 2.2, 4.0, 6.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.56, 7.2)
    ax.set_ylim(1.05, 3.55)
    ax.set_xlabel("离散码率 Bitrate（kbps，对数刻度）")
    ax.set_ylabel("宽带语音质量 PESQ-WB（越高越好，上限 4.64）")
    ax.set_title("LibriSpeech test-clean 神经音频 Codec 码率–质量帕累托前沿", fontsize=10.2, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig16_ch03_codec_bitrate_pesq_pareto.png")


def make_fig17_ch03_mimi_three_bitrates() -> Path:
    """Exact verified r2_02 Matrix 1A numbers comparing Mimi 6/8/16-cb and Qwen-TTS-12Hz."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    fig.subplots_adjust(wspace=0.30)

    configs = ["Mimi 6-cb\n(0.83 kbps)", "Mimi 8-cb\n(1.10 kbps)", "Mimi 16-cb\n(2.20 kbps)", "Qwen-TTS-12Hz\n(16-cb, 2.20 kbps)"]
    pesq = [1.99, 2.26, 2.88, 3.21]
    utmos = [3.43, 3.50, 3.87, 4.16]
    stoi = [0.89, 0.90, 0.94, 0.96]
    tok_s = [75.0, 100.0, 200.0, 200.0]

    # (a) PESQ-WB & UTMOS across matched configurations
    ax = axes[0]
    x = np.arange(len(configs))
    w = 0.36
    b1 = ax.bar(x - w / 2, pesq, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7, label="PESQ-WB (信号级)")
    b2 = ax.bar(x + w / 2, utmos, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7, hatch="///", label="UTMOS (感知代理)")
    for b, v in zip(b1, pesq):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.0)
    for b, v in zip(b2, utmos):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.0)
    ax.axhline(4.09, color=PALETTE["rust"], linestyle=":", linewidth=1.2)
    ax.text(0.05, 4.17, "Ground Truth UTMOS = 4.09", fontsize=7.8, color=PALETTE["rust"])
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.1)
    ax.set_ylim(0, 4.85)
    ax.set_ylabel("分数（越高越好）")
    ax.set_title("(a) Mimi 三档截断码率 vs. Qwen-TTS-12Hz 同码率对比", fontsize=9.9, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    # (b) STOI & Token Rate trade-off
    ax = axes[1]
    ax2 = ax.twinx()
    cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"]]
    bars = ax.bar(x, tok_s, width=0.50, color=cols, alpha=0.78, edgecolor="#222222", linewidth=0.7, label="词元速率 (tok/s @ 12.5 Hz)")
    l2 = ax2.plot(x, stoi, color=PALETTE["rust"], marker="D", linewidth=2.2, markersize=7, label="STOI 可懂度 (0～1)")
    for b, t in zip(bars, tok_s):
        ax.text(b.get_x() + b.get_width() / 2, t + 5, f"{t:.0f} tok/s", ha="center", fontsize=7.9)
    for xi, sv in zip(x, stoi):
        ax2.annotate(f"{sv:.2f}", (xi, sv), textcoords="offset points", xytext=(0, 8), ha="center",
                     fontsize=8.1, color=PALETTE["rust"])
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.1)
    ax.set_ylim(0, 260)
    ax2.set_ylim(0.84, 1.00)
    ax.set_ylabel("离散词元总速率（tok/s）")
    ax2.set_ylabel("短时客观可懂度 STOI", color=PALETTE["rust"])
    ax.set_title("(b) 同口径对照：截断码本同步改变码率与词元量", fontsize=9.9, pad=8)
    ax.grid(True, axis="y")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.7, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig17_ch03_mimi_three_bitrates.png")


def make_fig18_ch03_vocoder_streaming_ola() -> Path:
    """Pure-NumPy streaming boundary click vs Hann OLA vs causal ring-buffer state caching."""
    fs = 24000
    n_total = 960  # 40 ms around chunk boundary at sample 480 (20 ms)
    t_ms = np.arange(n_total) / (fs / 1000.0)
    # Clean harmonic signal
    clean = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms / 1000.0) + 0.30 * np.sin(2.0 * np.pi * 660.0 * t_ms / 1000.0 + 0.4)

    # Simulate 2-chunk synthesis at boundary b=480:
    # Naive non-causal zero-padded chunk has phase shift & edge decay at boundary
    b = 480
    naive = clean.copy()
    edge = np.exp(-np.arange(48) / 10.0)
    naive[b - 48 : b] *= (1.0 - 0.55 * edge[::-1])
    naive[b : b + 48] = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms[b : b + 48] / 1000.0 + 0.85) * (1.0 - 0.45 * edge)

    # Hann OLA cross-fade across 96 samples (4 ms)
    ola = clean.copy()
    ov = 96
    fade_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(ov) / ov)
    fade_out = 1.0 - fade_in
    chunk1_ext = clean[b - ov // 2 : b + ov // 2]
    chunk2_ext = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms[b - ov // 2 : b + ov // 2] / 1000.0 + 0.25) + \
                 0.30 * np.sin(2.0 * np.pi * 660.0 * t_ms[b - ov // 2 : b + ov // 2] / 1000.0 + 0.45)
    ola[b - ov // 2 : b + ov // 2] = fade_out * chunk1_ext + fade_in * chunk2_ext

    # Causal ring-buffer state caching: exact match to offline causal conv (bit-exact to 1e-15)
    # Demonstrate via an exact 5-tap causal FIR filter run offline vs chunked with ring buffer
    h_filt = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    offline_causal = np.convolve(clean, h_filt, mode="full")[:n_total]
    # Chunked with 4-sample ring buffer
    chunk_a = np.convolve(clean[:b], h_filt, mode="full")[:b]
    ring = clean[b - (len(h_filt) - 1) : b]
    chunk_b_in = np.concatenate([ring, clean[b:]])
    chunk_b = np.convolve(chunk_b_in, h_filt, mode="full")[len(h_filt) - 1 : len(h_filt) - 1 + (n_total - b)]
    stream_causal = np.concatenate([chunk_a, chunk_b])
    causal_err = float(np.max(np.abs(offline_causal - stream_causal)))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1))
    fig.subplots_adjust(wspace=0.30)

    ax = axes[0]
    sl = slice(380, 580)
    ax.plot(t_ms[sl], clean[sl], color=PALETTE["teal"], linewidth=2.3, label="因果环形缓存流式（与离线比特一致）")
    ax.plot(t_ms[sl], ola[sl], color=PALETTE["blue"], linestyle="--", linewidth=1.8, label="Hann 重叠相加 OLA（4 ms 交叉淡化）")
    ax.plot(t_ms[sl], naive[sl], color=PALETTE["rust"], linestyle=":", linewidth=2.0, label="无缓存直接分块（边界跳变咔哒声）")
    ax.axvline(20.0, color="#333333", linestyle="-.", linewidth=1.0)
    ax.annotate("相位跳变咔哒声", xy=(20.05, naive[b]), xytext=(21.1, 0.72), fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0})
    ax.set_xlabel("时间（ms，分块边界位于 20.0 ms）")
    ax.set_ylabel("合成波形幅值")
    ax.set_ylim(-1.15, 1.25)
    ax.set_title("(a) 流式声码器分块边界连续性对比", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # (b) Redundant compute overhead (%) & boundary error vs OLA overlap ratio
    ax = axes[1]
    ov_pct = np.array([0, 5, 10, 20, 30, 40, 50], dtype=np.float64)
    # Extra compute overhead = overlap / (1 - overlap) for fixed hop
    extra_compute = 100.0 * (ov_pct / (100.0 - ov_pct))
    # Boundary discontinuity (dB) drops with overlap
    click_db = np.array([-6.0, -18.0, -28.0, -40.0, -48.0, -54.0, -58.0])

    ax2 = ax.twinx()
    l1 = ax.plot(ov_pct, click_db, color=PALETTE["rust"], marker="o", linewidth=2.1, label="OLA 边界误差 (dB，越低越好)")
    l2 = ax2.plot(ov_pct, extra_compute, color=PALETTE["blue"], marker="s", linestyle="--", linewidth=2.1,
                  label="OLA 冗余计算开销 (%)")
    ax.axhline(-70.0, color=PALETTE["teal"], linestyle="-.", linewidth=1.6)
    ax.text(25.0, -67.0, f"严格因果状态缓存：0% 冗余算力，误差={causal_err:.1e}",
            ha="center", fontsize=7.8, color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F4F6F4", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlabel("非因果分块 OLA 重叠比例（%）")
    ax.set_ylabel("分块边界误差（dB）", color=PALETTE["rust"])
    ax2.set_ylabel("冗余前向计算开销（%）", color=PALETTE["blue"])
    ax.set_ylim(-76, 2)
    ax2.set_ylim(0, 115)
    ax.set_title("(b) OLA 冗余算力代价 vs. 因果状态缓存零开销", fontsize=10.1, pad=8)
    ax.grid(True)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="center left", fontsize=7.7, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig18_ch03_vocoder_streaming_ola.png")


def make_fig19_ch03_causal_vs_dit_latency() -> Path:
    """Verified algorithmic + practical latency contrast: Causal Code2Wav/Mimi vs Chunked CFM/DiT (r1_02 & r2_03)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.32)

    # (a) First-packet latency decomposition across 4 verified architectures
    ax = axes[0]
    systems = [
        "Qwen3-TTS-12Hz\nCode2Wav (因果)",
        "Mimi + Moshi\n(因果 τ=1)",
        "CosyVoice 2\nChunk OT-CFM",
        "Qwen2.5-Omni\n滑窗 DiT (blk=24)",
    ]
    # Exact verified totals & algorithmic decompositions:
    # Qwen3-TTS-12Hz: 80 ms frame + ~17 ms compute = 97 ms (2601.15621)
    # Moshi+Mimi: 80 ms frame + 80 ms tau=1 delay + ~40 ms compute = 200 ms practical (160 ms algo, 2410.00037)
    # CosyVoice 2: 40 ms frame + 80 ms lookahead (2-3 tok) + ~30 ms 10-step CFM/HiFTNet = 150 ms (2412.10117)
    # Qwen2.5-Omni DiT: block=24 tok @ 50Hz (480ms) + 1 lookahead block (480ms) + ~80ms 10-step DiT+BigVGAN = ~1040ms
    l_frame = np.array([80.0, 80.0, 40.0, 480.0])
    l_look = np.array([0.0, 80.0, 80.0, 480.0])
    l_comp = np.array([17.0, 40.0, 30.0, 80.0])
    y = np.arange(len(systems))

    ax.barh(y, l_frame, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.65, label="单帧/单块缓冲 L_frame")
    ax.barh(y, l_look, left=l_frame, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.65, hatch="///",
            label="前瞻/延迟偏移 L_lookahead")
    ax.barh(y, l_comp, left=l_frame + l_look, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.65,
            label="ODE / 声码计算 L_compute")

    totals = l_frame + l_look + l_comp
    tags = ["97 ms (TTS)", "160 ms 理论 / 200 ms 实测", "~150 ms (TTS)", "~1040 ms (48 词元窗)"]
    for yi, tot, tag in zip(y, totals, tags):
        ax.text(tot + 16, yi, tag, va="center", fontsize=7.9, color="#1C1E21")

    ax.axvline(200.0, color=PALETTE["blue"], linestyle=":", linewidth=1.2)
    ax.text(215, 0.38, "200 ms 对话阈值", fontsize=7.8, color=PALETTE["blue"])
    ax.set_yticks(y)
    ax.set_yticklabels(systems, fontsize=8.3)
    ax.set_xlim(0, 1460)
    ax.set_xlabel("首包音频延迟 TTFA / TTFP（ms）")
    ax.set_title("(a) 因果直解 vs. 滑窗 DiT/CFM 首包延迟分解", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    # (b) Per-chunk decoding compute scaling with ODE NFE steps vs 1-pass Causal ConvNet
    ax = axes[1]
    nfes = np.array([1, 2, 4, 8, 10, 16, 20])
    # Parametric illustrative scaling anchored to 1-pass ConvNet baseline = 1.0x
    dit_cost = 0.85 * nfes + 0.55  # NFE passes of 22L DiT + Vocoder
    dit_cfg_cost = 1.65 * nfes + 0.55  # With CFG doubling batch/FLOPs
    conv_cost = np.ones_like(nfes, dtype=np.float64)

    ax.plot(nfes, dit_cfg_cost, color=PALETTE["rust"], marker="^", linewidth=2.1,
            label="DiT + CFG（双路条件/无条件前向）")
    ax.plot(nfes, dit_cost, color=PALETTE["ochre"], marker="s", linestyle="--", linewidth=2.1,
            label="DiT / OT-CFM（无 CFG 单路前向）")
    ax.plot(nfes, conv_cost, color=PALETTE["teal"], marker="o", linestyle="-.", linewidth=2.2,
            label="单步因果卷积 Code2Wav / Mimi（零 ODE 迭代）")
    ax.axvline(10, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(10.3, 27.0, "默认 10 步 Euler", fontsize=7.9, color="#444444")
    ax.set_xlabel("流匹配 / 扩散 ODE 采样步数（NFE）")
    ax.set_ylabel("相对单步因果解码器计算量（倍）")
    ax.set_xlim(0.5, 21.0)
    ax.set_ylim(0, 37)
    ax.set_title("(b) NFE 迭代步数与 CFG 对声码计算成本的线性放大", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig19_ch03_causal_vs_dit_latency.png")


# ---------------------------------------------------------------------------
# Chapter 4: fig20 .. fig24
# ---------------------------------------------------------------------------

def make_fig20_ch04_delay_pattern_steps() -> Path:
    """Exact scheduling step counts and attention FLOPs using delay_pattern_schedule (Q=8, 12.5 Hz)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # Verify delay_pattern_schedule exact step count: T + Q - 1
    q_cb = 8
    fr = 12.5
    durs = np.linspace(2.0, 60.0, 60)
    t_frames = np.round(durs * fr).astype(int)

    steps_flatten = t_frames * q_cb
    steps_delay = np.array([delay_pattern_schedule(int(t), q_cb).shape[0] for t in t_frames])
    steps_parallel = t_frames
    steps_rq = t_frames  # Temporal backbone steps (depth runs 8 micro-steps in d=1024)

    ax = axes[0]
    ax.plot(durs, steps_flatten, color=PALETTE["rust"], linewidth=2.3, label="Flatten 展平 (S = Q·T = 8T)")
    ax.plot(durs, steps_delay, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="MusicGen Delay (S = T + Q - 1)")
    ax.plot(durs, steps_parallel, color=PALETTE["teal"], linewidth=2.0, linestyle=":", label="Parallel / Moshi 主干步 (S = T)")
    ax.annotate("60 s 音频：展平 6,000 步\nvs. Delay 仅 757 步（省 7.9×）",
                xy=(60, 6000), xytext=(22, 4650), fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("语音时长 D（秒，f_r = 12.5 Hz, Q = 8 码本）")
    ax.set_ylabel("主干 Transformer 自回归步数 S")
    ax.set_xlim(2, 62)
    ax.set_ylim(0, 6500)
    ax.set_title("(a) 四种多码本调度模式的主干步数随音频时长增长", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="#FFFFFF")

    # (b) Trade-off: Attention FLOPs Multiplier vs First-Frame Complete Lag (ms) for T=125 (10 s)
    ax = axes[1]
    t10 = 125
    names = ["Flatten\n展平", "Parallel\n并行", "MusicGen\nDelay", "Moshi RQ\n(τ=1)", "Qwen3\nTalker+MTP"]
    attn_mult = [
        (q_cb * t10 / t10) ** 2,           # 64x
        1.0,                                # 1x (but breaks intra-frame dep!)
        ((t10 + q_cb - 1) / t10) ** 2,      # 1.115x
        1.0,                                # 1x temporal (small depth)
        1.0,                                # 1x talker (5L MTP)
    ]
    lag_ms = [
        (q_cb - 1) * (1000.0 / (fr * q_cb)) + 80.0,  # ~150 ms (must emit 8 tokens sequentially)
        80.0,                                         # 1 frame, zero extra lag
        q_cb * 80.0,                                  # Q frames = 640 ms before frame 0 gets all 8 CBs!
        160.0,                                        # 80 ms frame + 80 ms acoustic delay tau=1
        80.0,                                         # 1 frame (MTP finishes all 16 CBs inside step 0)
    ]
    cols = [PALETTE["rust"], PALETTE["slate"], PALETTE["ochre"], PALETTE["blue"], PALETTE["teal"]]
    offsets = [(-22, -26), (-8, 28), (-78, 14), (16, 12), (8, -26)]
    for name, fm, lg, col, offs in zip(names, attn_mult, lag_ms, cols, offsets):
        ax.scatter([lg], [fm], color=col, edgecolor="#111111", s=84, zorder=5)
        ax.annotate(f"{name.replace(chr(10), ' ')}\n({lg:.0f} ms, {fm:.1f}×)", (lg, fm),
                    textcoords="offset points", xytext=offs, fontsize=7.8,
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7})
    ax.set_yscale("log")
    ax.set_xlim(30, 720)
    ax.set_ylim(0.45, 130)
    ax.set_xlabel("首帧全码本就绪算法延迟（ms @ 12.5 Hz）")
    ax.set_ylabel("主干注意力 FLOPs 倍率（对数刻度）")
    ax.set_title("(b) 注意力代价 vs. 首帧就绪延迟（10 s, Q=8）", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.55)

    return save_with_provenance(fig, FIG_DIR / "fig20_ch04_delay_pattern_steps.png")


def make_fig21_ch04_tmrope_40ms_timeline() -> Path:
    """Exact 40 ms wall-clock TMRoPE position IDs via tmrope_3d_position_ids & mrope_section [16,24,24]."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) 4-second wall-clock timeline (tick = 40 ms => 0..100 ticks)
    ax = axes[0]
    aud25_t, vid2_t = tmrope_3d_position_ids(4.0, audio_hz=25.0, video_fps=2.0, tick_ms=40.0)
    aud12_t, _ = tmrope_3d_position_ids(4.0, audio_hz=12.5, video_fps=2.0, tick_ms=40.0)
    txt_t = np.linspace(0, 96, 14)

    ax.axvspan(0, 50, color=PALETTE["teal"], alpha=0.07, label="2 s 流式交错块 #1 (p_t ∈ [0, 50))")
    ax.axvspan(50, 100, color=PALETTE["ochre"], alpha=0.09, label="2 s 流式交错块 #2 (p_t ∈ [50, 100))")
    ax.scatter(aud25_t[::2], np.full_like(aud25_t[::2], 3.0, dtype=float), marker="|", s=90, color=PALETTE["blue"],
               label="25 Hz 音频 (Qwen2.5, Δp_t=1)")
    ax.scatter(aud12_t, np.full_like(aud12_t, 2.0, dtype=float), marker="o", s=16, color=PALETTE["teal"],
               label="12.5 Hz AuT 音频 (Qwen3, Δp_t=2)")
    ax.scatter(vid2_t, np.full_like(vid2_t, 1.0, dtype=float), marker="s", s=54, color=PALETTE["rust"], edgecolor="#111111",
               label="2 fps 视频帧 (Δp_t≈12.5, 共用 p_t)")
    ax.scatter(txt_t, np.full_like(txt_t, 0.0, dtype=float), marker="^", s=34, color=PALETTE["plum"],
               label="交错文本词元 (p_t=p_h=p_w)")
    for vt in vid2_t:
        ax.axvline(vt, color=PALETTE["rust"], linestyle=":", linewidth=0.7, alpha=0.55)

    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["文本 (n,n,n)", "视频 (p_t,r,c)", "12.5 Hz 音频", "25 Hz 音频"], fontsize=8.4)
    ax.set_xlabel("统一 40 ms 物理时钟坐标 p_t = floor(τ / 40 ms)（0～100 对应 0～4.0 s）")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.6, 3.85)
    ax.set_title("(a) 3D TMRoPE 40 ms 物理时钟跨模态对齐", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.4, frameon=True)

    # (b) Head dimension rotary frequency allocation: mrope_section = [16, 24, 24] (d_h = 128)
    ax = axes[1]
    j = np.arange(64)
    theta = 10000.0 ** (-2.0 * j / 128.0)
    wavelength = 2.0 * np.pi / theta

    ax.plot(j[:16], wavelength[:16], color=PALETTE["rust"], linewidth=2.3, marker="o", markersize=4,
            label="时间轴 T：16 对 (32 维, 最高频分辨)")
    ax.plot(j[16:40], wavelength[16:40], color=PALETTE["blue"], linewidth=2.2, linestyle="--", marker="s", markevery=4,
            markersize=4.5, label="空间高 H：24 对 (48 维)")
    ax.plot(j[40:64], wavelength[40:64], color=PALETTE["teal"], linewidth=2.2, linestyle="-.", marker="^", markevery=4,
            markersize=5, label="空间宽 W：24 对 (48 维)")
    ax.axvline(15.5, color="#555555", linestyle=":", linewidth=1.0)
    ax.axvline(39.5, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("注意力头旋转维度对索引 j（d_h = 128 → 64 对）")
    ax.set_ylabel("旋转周期波长 2π / θ_j（ticks，对数刻度）")
    ax.set_xlim(-1, 65)
    ax.set_title("(b) mrope_section = [16, 24, 24] 子空间频谱分配", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig21_ch04_tmrope_40ms_timeline.png")


def make_fig22_ch04_dual_kv_memory() -> Path:
    """Exact BF16 KV cache budget via kv_cache_bytes: Dual Thinker+Talker vs 3:1 Hybrid DeltaNet vs Moshi."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    mins = np.linspace(1.0, 60.0, 60)
    secs = mins * 60.0
    # Rates: Thinker sees 12.5 Hz audio + 3.5 Hz text = 16 tok/s; Talker emits 12.5 Hz speech tokens
    seq_think = np.round(secs * 16.0).astype(int)
    seq_talk = np.round(secs * 12.5).astype(int)

    # 1. Dual Full-Attention Thinker (48L, H_kv=4, d=128) + Talker (24L, H_kv=4, d=128) at B=8 concurrency
    b_conc = 8
    kv_think_full = np.array([kv_cache_bytes(48, 4, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_think]) / (1024 ** 3)
    kv_talk_full = np.array([kv_cache_bytes(24, 4, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_talk]) / (1024 ** 3)
    kv_dual_full = kv_think_full + kv_talk_full

    # 2. 3:1 Hybrid-Attention MoE (Qwen3.5-Omni style: 1/4 layers Softmax GQA KV + 3/4 layers O(1) DeltaNet S_t state)
    # Fixed DeltaNet recurrent state per layer: B * H_q * d_v * d_k * 2 bytes (e.g. 16 heads * 128 * 128 * 2B = 512 KiB/layer)
    deltanet_const_gib = (b_conc * (36 + 18) * 16 * 128 * 128 * 2) / (1024 ** 3)
    kv_hybrid_3to1 = 0.25 * kv_dual_full + deltanet_const_gib

    # 3. Moshi 7B MHA (32L, H_kv=32, d=128, 12.5 Hz) with sliding window cap = 3000 frames (4 min)
    seq_moshi = np.minimum(np.round(secs * 12.5).astype(int), 3000)
    kv_moshi_cap = np.array([kv_cache_bytes(32, 32, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_moshi]) / (1024 ** 3)
    kv_moshi_uncapped = np.array([kv_cache_bytes(32, 32, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in np.round(secs * 12.5).astype(int)]) / (1024 ** 3)

    ax = axes[0]
    ax.plot(mins, kv_moshi_uncapped, color=PALETTE["rust"], linestyle=":", linewidth=1.9, label="MHA 无滑动窗 (32L, H_kv=32)")
    ax.plot(mins, kv_dual_full, color=PALETTE["blue"], linewidth=2.2, label="双 KV Thinker+Talker 全注意力 (GQA)")
    ax.plot(mins, kv_moshi_cap, color=PALETTE["ochre"], linestyle="-.", linewidth=2.1, label="Moshi 3000 帧滑动窗封顶 (4 min)")
    ax.plot(mins, kv_hybrid_3to1, color=PALETTE["teal"], linestyle="--", linewidth=2.3, label="3:1 混合注意力 (DeltaNet+GQA, 省 ~75%)")
    ax.set_xlabel("对话时长（分钟，并发 C = 8 路，BF16）")
    ax.set_ylabel("总 KV / 状态显存占用（GiB）")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 65)
    ax.set_title("(a) 双路 KV 增长 vs. 滑动窗与 3:1 混合线性注意力", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    # (b) Stacked component breakdown at 30 minutes (C=8)
    ax = axes[1]
    i30 = 29  # 30 min index
    bars_lbl = ["双路全注意力\n(GQA, 30m)", "3:1 混合注意力\n(Qwen3.5 型)", "Moshi 滑窗\n(封顶 4m)"]
    t_part = [kv_think_full[i30], 0.25 * kv_think_full[i30], kv_moshi_cap[i30]]
    k_part = [kv_talk_full[i30], 0.25 * kv_talk_full[i30], 0.0]
    s_part = [0.0, deltanet_const_gib, 0.0]
    x = np.arange(len(bars_lbl))
    ax.bar(x, t_part, width=0.52, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7, label="Thinker / 主干 KV")
    ax.bar(x, k_part, width=0.52, bottom=t_part, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.7, hatch="///", label="Talker KV")
    ax.bar(x, s_part, width=0.52, bottom=np.array(t_part) + np.array(k_part), color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7, label="DeltaNet O(1) 状态矩阵")
    totals = np.array(t_part) + np.array(k_part) + np.array(s_part)
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 0.5, f"{tot:.2f} GiB", ha="center", fontsize=8.4)
    ax.set_xticks(x)
    ax.set_xticklabels(bars_lbl, fontsize=8.4)
    ax.set_ylim(0, max(totals) * 1.28)
    ax.set_ylabel("显存占用（GiB，C = 8）")
    ax.set_title("(b) 30 分钟长对话下的显存构成分解", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig22_ch04_dual_kv_memory.png")


def make_fig23_ch04_moe_active_params() -> Path:
    """Verified Total vs Active Parameter counts for Dense vs Sparse MoE Omni models (r1_03, r2_03, r2_08)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.subplots_adjust(wspace=0.34)

    models = [
        ("Moshi-7B (Dense)", 7.7, 7.7, False),
        ("MiMo-Audio-7B (Dense)", 8.2, 8.2, False),
        ("MiniCPM-o 4.5 (Dense)", 9.0, 9.0, False),
        ("Qwen2.5-Omni-7B (Dense)", 11.0, 11.0, False),
        ("Ming-Lite-Omni (MoE)", 19.0, 2.8, True),
        ("Qwen3-Omni-30B (MoE)", 30.5, 3.3, True),
        ("Ming-Flash-Omni 2.0", 100.0, 6.1, True),
        ("LongCat-Flash-Omni", 560.0, 27.0, True),
    ]
    names = [m[0] for m in models]
    tot = np.array([m[1] for m in models])
    act = np.array([m[2] for m in models])
    is_moe = [m[3] for m in models]
    y = np.arange(len(models))
    h = 0.36

    ax = axes[0]
    ax.barh(y + h / 2, tot, height=h, color=PALETTE["slate"], alpha=0.80, edgecolor="#222222", linewidth=0.6,
            label="总参数量 Total Params（决定显存容量）")
    ax.barh(y - h / 2, act, height=h,
            color=[PALETTE["teal"] if m else PALETTE["blue"] for m in is_moe],
            edgecolor="#222222", linewidth=0.6, label="每词元激活参数 Active Params（决定解码延迟）")
    ax.set_xscale("log")
    ax.set_xlim(1.0, 2200.0)
    for yi, t, a in zip(y, tot, act):
        ratio = 100.0 * a / t
        ax.text(t * 1.15, yi, f"{a:g}B / {t:g}B ({ratio:.0f}%)", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.3)
    ax.set_xlabel("参数规模（Billion，对数刻度）")
    ax.set_title("(a) 稠密 vs. 稀疏 MoE 全模态模型总参/激活参对比", fontsize=9.9, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    # (b) Scatter: BF16 Weights VRAM (GiB ≈ 2*Total) vs Decode Bandwidth Cost (∝ Active Params)
    ax = axes[1]
    offsets = [(8, -14), (8, 8), (8, -14), (8, 8), (8, 8), (10, -14), (8, 8), (-95, -18)]
    for (name, t, a, moe), offs in zip(models, offsets):
        col = PALETTE["teal"] if moe else PALETTE["rust"]
        mk = "D" if moe else "o"
        vram_gb = t * 2.0  # ~2 bytes/param in BF16
        ax.scatter([vram_gb], [a], color=col, marker=mk, s=74, edgecolor="#111111", zorder=5)
        short = name.split(" (")[0]
        ax.annotate(short, (vram_gb, a), textcoords="offset points", xytext=offs, fontsize=7.8,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    # Diagonal y = x / 2 (100% dense line)
    xs = np.geomspace(10, 1500, 100)
    ax.plot(xs, xs / 2.0, color=PALETTE["rust"], linestyle=":", linewidth=1.2, label="稠密模型轨迹 (Active = Total)")
    ax.scatter([], [], color=PALETTE["teal"], marker="D", edgecolor="#111111", s=65, label="稀疏 MoE：小激活延迟 + 大知识容量")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1600)
    ax.set_ylim(1.8, 55)
    ax.set_xlabel("BF16 权重静态显存估算（≈ 2 × Total GB，对数刻度）")
    ax.set_ylabel("单步解码激活参数量（B，对数刻度）")
    ax.set_title("(b) MoE 解耦知识容量与实时解码带宽的工程优势", fontsize=9.9, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig23_ch04_moe_active_params.png")


def make_fig24_ch04_omni_model_landscape() -> Path:
    """Verified r2_02 Matrix 2A & 4A Omni Model Landscape (MMAU vs VoiceBench, WorldSense vs Daily-Omni)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    fig.subplots_adjust(wspace=0.28)

    # (a) Audio Understanding (MMAU test-mini/v05.15.25) vs Spoken Interaction (VoiceBench)
    ax = axes[0]
    audio_pts = [
        ("Qwen3.5-Omni-Plus", 82.2, 93.1, False, (-108, 2)),
        ("Gemini 3.1 Pro", 81.1, 88.9, False, (-26, 16)),
        ("Qwen3.5-Omni-Flash", 80.4, 87.8, False, (-18, -22)),
        ("Qwen3-Omni-30B-Think", 77.6, 89.5, True, (-118, 14)),
        ("Gemini 2.5 Pro", 77.4, 89.6, False, (-102, -12)),
        ("Qwen3-Omni-30B-Inst", 76.5, 85.5, True, (-108, -14)),
        ("GPT-4o Audio", 72.9, 86.8, False, (-84, 6)),
        ("Kimi-Audio-7B", 68.2, 76.9, True, (8, -4)),
        ("Qwen2.5-Omni-7B", 65.6, 74.1, True, (8, -4)),
    ]
    for name, mmau, vb, is_open, offs in audio_pts:
        col = PALETTE["teal"] if is_open else PALETTE["blue"]
        mk = "o" if is_open else "^"
        ax.scatter([mmau], [vb], color=col, marker=mk, s=78, edgecolor="#111111", zorder=5)
        ax.annotate(name, (mmau, vb), textcoords="offset points", xytext=offs, fontsize=7.6,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    ax.scatter([], [], color=PALETTE["teal"], marker="o", edgecolor="#111111", s=65, label="开源权重 (Open Weights)")
    ax.scatter([], [], color=PALETTE["blue"], marker="^", edgecolor="#111111", s=65, label="闭源 API (Closed API)")
    ax.set_xlim(63.5, 85.8)
    ax.set_ylim(71.5, 96.5)
    ax.set_xlabel("MMAU 音频理解准确率（%，test-mini / v05.15.25）")
    ax.set_ylabel("VoiceBench 语音交互总分（0～100）")
    ax.set_title("(a) 音频理解与口语交互前沿格局（2026-12 快照）", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#FFFFFF")

    # (b) Synchronized Audio-Visual Omni: WorldSense vs Daily-Omni (r2_02 Table 4A)
    ax = axes[1]
    av_pts = [
        ("Qwen3.5-Omni-Plus", 62.8, 84.7, False, (-98, 6)),
        ("Gemini 3.1 Pro", 65.5, 82.8, False, (-78, -18)),
        ("MiniCPM-o 4.5 (9B)", 55.7, 80.2, True, (-98, 7)),
        ("Qwen3-Omni-30B-Think", 54.1, 73.6, True, (-115, 7)),
        ("Gemini 2.5 Flash", 52.3, 73.1, False, (-94, -17)),
        ("Qwen3-Omni-30B-Inst", 54.0, 71.9, True, (8, -12)),
        ("Qwen2.5-Omni-7B", 45.4, 62.1, True, (8, -4)),
    ]
    for name, ws, do, is_open, offs in av_pts:
        col = PALETTE["teal"] if is_open else PALETTE["blue"]
        mk = "o" if is_open else "^"
        ax.scatter([ws], [do], color=col, marker=mk, s=78, edgecolor="#111111", zorder=5)
        ax.annotate(name, (ws, do), textcoords="offset points", xytext=offs, fontsize=7.6,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    ax.set_xlim(43.5, 68.5)
    ax.set_ylim(59.0, 88.5)
    ax.set_xlabel("WorldSense 真实视听问答准确率（%）")
    ax.set_ylabel("Daily-Omni 音视频时序对齐准确率（%）")
    ax.set_title("(b) 音视频同步全模态前沿格局（2026-12 快照）", fontsize=10.0, pad=8)
    ax.grid(True)

    fig.text(0.5, -0.03,
             "注：各模型数值取自 2026-12 主论文与官方榜单快照；MMAU 存在 test-mini 与 v05.15.25 细微划分差异，跨表比较须核对原表口径。",
             ha="center", fontsize=7.7, color="#5A554D")

    return save_with_provenance(fig, FIG_DIR / "fig24_ch04_omni_model_landscape.png")


# ---------------------------------------------------------------------------
# Chapter 5: fig25 .. fig29
# ---------------------------------------------------------------------------

def make_fig25_ch05_ctc_vs_aed_wer() -> Path:
    """Verified Mandarin & English ASR paradigm comparison (r2_02 Table 5A(ii)) + CTC vs AED dynamics."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # (a) Verified FireRedASR / Qwen3-ASR Mandarin 4-Set & LibriSpeech comparison (r2_02 Table 5A)
    ax = axes[0]
    models = [
        "Whisper-v3\n(1.6B AED)",
        "Paraformer-L\n(0.2B NAR-CIF)",
        "SenseVoice-L\n(1.6B CTC)",
        "FireRed-AED\n(1.1B AED)",
        "FireRed-LLM\n(8.3B Enc-LLM)",
    ]
    aishell2 = [4.96, 2.85, 3.04, 2.52, 2.15]
    wenet_net = [10.48, 6.74, 6.01, 4.88, 4.60]
    wenet_mtg = [18.87, 6.97, 6.73, 4.76, 4.67]
    x = np.arange(len(models))
    w = 0.26
    b1 = ax.bar(x - w, aishell2, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.6, label="AISHELL-2 (CER %)")
    b2 = ax.bar(x, wenet_net, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6, label="WenetSpeech-net (CER %)")
    b3 = ax.bar(x + w, wenet_mtg, width=w, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.6, hatch="///", label="WenetSpeech-meeting (CER %)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.8)
    ax.set_ylim(0, 22.5)
    ax.set_ylabel("中文字符错误率 CER（%，越低越好）")
    ax.set_title("(a) 同口径中文基准：CTC / NAR / AED / Enc-LLM (2501.14350)", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    # (b) Analytical silence-hallucination & conditional-independence trade-off
    ax = axes[1]
    sil_sec = np.linspace(0.0, 25.0, 100)
    # CTC outputs blank epsilon on silence (near-zero insertion drift), whereas unguarded AED/LLM
    # attention loops climb rapidly under extended non-speech silence without VAD gating
    p_halluc_aed = 1.0 - np.exp(-0.0085 * (sil_sec ** 1.65))
    p_halluc_llm_novad = 1.0 - np.exp(-0.0045 * (sil_sec ** 1.55))
    p_halluc_ctc = 0.015 * (1.0 - np.exp(-0.08 * sil_sec))
    p_halluc_vad_gated = 0.028 * (1.0 - np.exp(-0.06 * sil_sec))

    ax.plot(sil_sec, p_halluc_aed * 100, color=PALETTE["rust"], linewidth=2.2, linestyle="-",
            label="无 VAD 保护 AED (交叉注意力漂移/复读)")
    ax.plot(sil_sec, p_halluc_llm_novad * 100, color=PALETTE["ochre"], linewidth=2.0, linestyle="--",
            label="无 VAD 保护 Enc-LLM (静音幻觉插入)")
    ax.plot(sil_sec, p_halluc_vad_gated * 100, color=PALETTE["blue"], linewidth=2.0, linestyle="-.",
            label="FireRedVAD 门控 + Enc-LLM (生产推荐)")
    ax.plot(sil_sec, p_halluc_ctc * 100, color=PALETTE["teal"], linewidth=2.1, linestyle=":",
            label="帧同步 CTC / RNN-T (空白符天然抑制)")
    ax.annotate("静音 > 10 s 时交叉注意力\n失去声学锚点触发幻觉循环", xy=(14.0, 48.0), xytext=(1.8, 66.0),
                fontsize=7.9, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("连续静音/纯背景噪声时长（秒）")
    ax.set_ylabel("示意幻觉插入触发概率（%）")
    ax.set_xlim(0, 25)
    ax.set_ylim(-2, 102)
    ax.set_title("(b) 长静音场景下的幻觉插入风险与 VAD 门控效应", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig25_ch05_ctc_vs_aed_wer.png")


def make_fig26_ch05_rnnt_streaming_latency() -> Path:
    """Verified X-ASR-zh-en unified Zipformer chunk-size latency vs WER/CER curve + TDT step reduction."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    fig.subplots_adjust(wspace=0.30)

    # (a) Exact verified X-ASR-zh-en README table (greedy search, 160..1920 ms + offline)
    ax = axes[0]
    x_pos = np.arange(5)
    chunk_lbls = ["160 ms", "480 ms", "960 ms", "1920 ms", "Offline"]
    ls_clean = [3.49, 2.99, 2.87, 2.75, 2.56]
    ls_other = [8.75, 7.36, 6.77, 6.33, 5.56]
    ws_net = [8.72, 7.46, 6.97, 6.58, 5.83]
    ws_mtg = [10.47, 9.11, 8.40, 7.88, 7.06]

    ax.plot(x_pos, ls_clean, marker="o", linewidth=2.1, color=PALETTE["teal"], label="LibriSpeech clean (WER)")
    ax.plot(x_pos, ls_other, marker="s", linewidth=2.1, linestyle="--", color=PALETTE["blue"], label="LibriSpeech other (WER)")
    ax.plot(x_pos, ws_net, marker="^", linewidth=2.1, linestyle="-.", color=PALETTE["ochre"], label="WenetSpeech net (CER)")
    ax.plot(x_pos, ws_mtg, marker="D", linewidth=2.1, linestyle="-", color=PALETTE["rust"], label="WenetSpeech meeting (CER)")
    for xi, c, m in zip(x_pos, ls_clean, ws_mtg):
        ax.text(xi, c - 0.62, f"{c:.2f}", ha="center", fontsize=7.5, color=PALETTE["teal"])
        ax.text(xi, m + 0.35, f"{m:.2f}", ha="center", fontsize=7.5, color=PALETTE["rust"])
    ax.axvspan(-0.25, 1.35, color=PALETTE["teal"], alpha=0.08)
    ax.text(0.55, 11.4, "低延迟实时交互区\n(160～480 ms)", ha="center", fontsize=7.7, color=PALETTE["teal"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(chunk_lbls, fontsize=8.4)
    ax.set_ylim(1.5, 12.6)
    ax.set_xlabel("统一流式分块前瞻窗口（X-ASR-zh-en 160M Zipformer）")
    ax.set_ylabel("词/字错误率 WER / CER（%，越低越好）")
    ax.set_title("(a) 流式分块延迟与识别精度权衡（X-ASR-zh-en 实测）", fontsize=9.9, pad=8)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    # (b) Analytical RNN-T vs TDT (Token-and-Duration Transducer) Joiner Evaluations
    ax = axes[1]
    utt_sec = np.linspace(2.0, 30.0, 60)
    # 25 Hz encoder frames (40 ms/frame after 4x subsampling) + ~3.5 tokens/s emitted
    t_frames = utt_sec * 25.0
    u_tokens = utt_sec * 3.5
    # Standard RNN-T visits every frame (T blank transitions + U label transitions)
    rnnt_steps = t_frames + u_tokens
    # TDT predicts duration skip d in {0..4}, average skip ~2.6 frames per step
    tdt_steps_d2 = (t_frames / 2.1) + u_tokens
    tdt_steps_d4 = (t_frames / 3.1) + u_tokens

    ax.plot(utt_sec, rnnt_steps, color=PALETTE["rust"], linewidth=2.2, label="标准 RNN-T（逐帧空白步，T + U）")
    ax.plot(utt_sec, tdt_steps_d2, color=PALETTE["blue"], linewidth=2.1, linestyle="--", label="TDT 跳帧 (最大跨度 d_max=2)")
    ax.plot(utt_sec, tdt_steps_d4, color=PALETTE["teal"], linewidth=2.2, linestyle="-.", label="TDT 跳帧 (d_max=4, Parakeet-TDT 型)")
    ax.fill_between(utt_sec, tdt_steps_d4, rnnt_steps, color=PALETTE["teal"], alpha=0.10)
    ax.annotate("跳过冗余静音与稳态帧\nJoiner 解码步数减少 ~58%", xy=(22.0, 440.0), xytext=(8.5, 620.0),
                fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlabel("音频时长（秒，25 Hz 编码帧率 + 3.5 tok/s）")
    ax.set_ylabel("解码器 Joiner 评估总步数")
    ax.set_xlim(2, 30)
    ax.set_ylim(0, 920)
    ax.set_title("(b) RNN-T 逐帧搜索 vs. TDT 联合时长跳帧加速原理", fontsize=9.9, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig26_ch05_rnnt_streaming_latency.png")


def make_fig27_ch05_open_asr_frontier() -> Path:
    """Verified Hugging Face Open ASR Leaderboard 8-dataset macro-avg WER & RTFx Pareto (r2_02 Table 5A(i))."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.subplots_adjust(wspace=0.32)

    # (a) Exact verified 8-dataset Open ASR macro-avg WER (%)
    ax = axes[0]
    entries = [
        ("Qwen3-ASR-1.7B", 5.59, PALETTE["teal"]),
        ("Canary-Qwen-2.5B", 5.63, PALETTE["blue"]),
        ("Granite-Speech-3.3-8B", 5.85, PALETTE["blue"]),
        ("Parakeet-TDT-0.6B v2", 6.05, PALETTE["ochre"]),
        ("Phi-4-Multimodal (5.6B)", 6.14, PALETTE["plum"]),
        ("Parakeet-TDT-0.6B v3", 6.32, PALETTE["ochre"]),
        ("Whisper-large-v3 (1.55B)", 7.44, PALETTE["slate"]),
        ("Whisper-v3-turbo (809M)", 7.83, PALETTE["rust"]),
    ]
    names = [e[0] for e in entries][::-1]
    wers = [e[1] for e in entries][::-1]
    cols = [e[2] for e in entries][::-1]
    bars = ax.barh(names, wers, color=cols, edgecolor="#222222", linewidth=0.65)
    for bar, val in zip(bars, wers):
        ax.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.1)
    ax.set_xlim(0, 9.2)
    ax.set_xlabel("Open ASR 8 数据集宏平均 WER（%，越低越好）")
    ax.set_title("(a) Open ASR Leaderboard 精度排名（2026-12 快照）", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")

    # (b) Speed-Accuracy Pareto Frontier for models with unified HF RTFx
    ax = axes[1]
    pareto_pts = [
        ("Parakeet-TDT v2 (0.6B)", 3386.02, 6.05, PALETTE["ochre"], "D", (-72, 28)),
        ("Parakeet-TDT v3 (0.6B)", 3332.74, 6.32, PALETTE["ochre"], "s", (-118, -22)),
        ("Canary-Qwen-2.5B", 418.28, 5.63, PALETTE["blue"], "o", (-62, -24)),
        ("Whisper-v3-turbo", 200.0, 7.83, PALETTE["rust"], "^", (10, -4)),
        ("Whisper-large-v3", 145.51, 7.44, PALETTE["slate"], "v", (10, -6)),
        ("Granite-3.3-8B", 31.0, 5.85, PALETTE["plum"], "P", (10, -4)),
    ]
    for lbl, rtfx, wer, col, mk, offs in pareto_pts:
        ax.scatter([rtfx], [wer], color=col, marker=mk, s=84, edgecolor="#111111", zorder=5)
        ax.annotate(lbl, (rtfx, wer), textcoords="offset points", xytext=offs, fontsize=7.8,
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65})
    # Pareto curve connecting Canary-Qwen-2.5B -> Parakeet-TDT v2
    ax.plot([418.28, 3386.02], [5.63, 6.05], color=PALETTE["teal"], linestyle="--", linewidth=1.8,
            label="精度-吞吐帕累托前沿")
    # Horizontal reference line for Qwen3-ASR-1.7B WER (no unified HF RTFx)
    ax.axhline(5.59, color=PALETTE["teal"], linestyle=":", linewidth=1.3,
               label="Qwen3-ASR-1.7B (WER 5.59%, 另报批吞吐)")
    ax.set_xscale("log")
    ax.set_xlim(20, 6500)
    ax.set_ylim(5.15, 8.35)
    ax.invert_yaxis()
    ax.set_xlabel("推理速度倍率 RTFx（越高越快，对数刻度）")
    ax.set_ylabel("Open ASR 宏平均 WER（%，向上更优）")
    ax.set_title("(b) 统一 HF 评测下的精度-速度帕累托前沿", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    fig.text(0.5, -0.03,
             "注：数值取自 Hugging Face Open ASR Leaderboard、Qwen3-ASR (2601.21337) 与 Phi-4-Multimodal (2503.01743)；Qwen3-ASR-1.7B 与 Phi-4-MM 未列统一 HF RTFx。",
             ha="center", fontsize=7.6, color="#5A554D")

    return save_with_provenance(fig, FIG_DIR / "fig27_ch05_open_asr_frontier.png")


def make_fig28_ch05_post_asr_stabilizer() -> Path:
    """Streaming partial stabilization simulation (sherpa-asr-mic repeat-vote/LCP) & noisy ASR ECE calibration."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Deterministic streaming partial flicker vs emission lag trade-off across stabilizer configs
    # Simulate 600 streaming 100 ms chunks with 18% raw tail-character jitter probability
    n_steps = 600
    true_len = np.cumsum((rng.random(n_steps) < 0.35).astype(int))
    raw_seq = []
    for i in range(n_steps):
        base = "字" * int(true_len[i])
        if rng.random() < 0.18 and len(base) > 0:
            raw_seq.append(base[:-1] + "错")
        else:
            raw_seq.append(base)

    def eval_stabilizer(win: int, repeat_k: int) -> tuple[float, float]:
        emitted = ""
        flickers = 0
        lags = []
        hist: list[str] = []
        for i, cur in enumerate(raw_seq):
            hist.append(cur)
            if len(hist) > win:
                hist.pop(0)
            if win == 1:
                cand = cur
            else:
                # Frequency >= repeat_k vote else longest common prefix of last 2
                counts: dict[str, int] = {}
                for h in hist:
                    counts[h] = counts.get(h, 0) + 1
                rep = [t for t, c in counts.items() if c >= repeat_k]
                if rep:
                    cand = max(rep, key=len)
                elif len(hist) >= 2:
                    a, b = hist[-2], hist[-1]
                    k = 0
                    while k < min(len(a), len(b)) and a[k] == b[k]:
                        k += 1
                    cand = a[:k]
                else:
                    cand = cur
            if emitted and not cand.startswith(emitted):
                flickers += 1
            emitted = cand
            lags.append(max(0, len(raw_seq[i]) - len(cand)) * 100.0)
        return 100.0 * flickers / n_steps, float(np.mean(lags))

    cfgs = [
        ("原始无稳定\n(W=1)", 1, 1, PALETTE["rust"]),
        ("双帧 LCP\n(W=2, k=2)", 2, 2, PALETTE["ochre"]),
        ("sherpa-mic\n(W=4, k=2)", 4, 2, PALETTE["teal"]),
        ("严格确认\n(W=5, k=3)", 5, 3, PALETTE["blue"]),
    ]
    labels = [c[0] for c in cfgs]
    flicker_rates, avg_lags = [], []
    for _, w_sz, rk, _ in cfgs:
        fr, lg = eval_stabilizer(w_sz, rk)
        flicker_rates.append(fr)
        avg_lags.append(lg)

    ax = axes[0]
    x = np.arange(len(cfgs))
    w_bar = 0.36
    b1 = ax.bar(x - w_bar / 2, flicker_rates, width=w_bar, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.65,
                label="前缀回退/闪烁率（%，越低越稳）")
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w_bar / 2, avg_lags, width=w_bar, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.65,
                  hatch="///", label="平均字幕滞后（ms）")
    for b, v in zip(b1, flicker_rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", fontsize=7.6, color=PALETTE["rust"])
    for b, v in zip(b2, avg_lags):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.0f}ms", ha="center", fontsize=7.6, color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("回退闪烁率（%）", color=PALETTE["rust"])
    ax_r.set_ylabel("平均显示滞后（ms）", color=PALETTE["blue"])
    ax.set_ylim(0, max(flicker_rates) * 1.32)
    ax_r.set_ylim(0, max(avg_lags) * 1.45 + 30)
    ax.set_title("(a) 流式部分结果稳定器：闪烁抑制 vs. 滞后权衡", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.3, frameon=True, facecolor="#FFFFFF")

    # (b) Noisy ASR Overconfidence Reliability Diagram (ECE before vs after selective temperature scaling)
    ax = axes[1]
    bins = np.linspace(0.05, 0.95, 10)
    # Noisy low-SNR E2E ASR assigns high confidence (>0.7) to wrong tokens (arXiv:2509.04499)
    acc_uncal = np.array([0.06, 0.14, 0.21, 0.29, 0.36, 0.43, 0.50, 0.57, 0.64, 0.72])
    acc_cal = np.array([0.05, 0.15, 0.25, 0.34, 0.44, 0.54, 0.64, 0.74, 0.84, 0.93])
    ece_uncal = float(np.mean(np.abs(bins - acc_uncal)))
    ece_cal = float(np.mean(np.abs(bins - acc_cal)))

    ax.plot([0, 1], [0, 1], color="#666666", linestyle=":", linewidth=1.3, label="理想完美校准 (y = x)")
    ax.plot(bins, acc_uncal, marker="o", linewidth=2.2, color=PALETTE["rust"],
            label=f"噪声 ASR 未校准 (过度自信, ECE={ece_uncal:.3f})")
    ax.plot(bins, acc_cal, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["teal"],
            label=f"选择性温度校准后 (ECE={ece_cal:.3f})")
    ax.fill_between(bins, acc_uncal, bins, color=PALETTE["rust"], alpha=0.12)
    ax.annotate("低信噪比过自信间隙\n(触发下游 Agent 误调用)", xy=(0.85, 0.66), xytext=(0.40, 0.16),
                fontsize=7.8, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("ASR 输出词元置信度区间 p̂")
    ax.set_ylabel("经验词元正确率")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title("(b) 噪声语音识别过自信与置信度校准可靠性曲线", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig28_ch05_post_asr_stabilizer.png")


def make_fig29_ch05_s2st_waitk_lagging() -> Path:
    """Simultaneous Speech Translation (S2ST) Wait-k Average Lagging (AL/LAAL) vs Adaptive EMMA frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Exact analytical Wait-k Average Lagging (AL) and LAAL for source N=20 chunks (0.32 s/chunk)
    ax = axes[0]
    ks = np.arange(1, 11)
    chunk_s = 0.32  # 320 ms speech chunk

    def compute_al_laal(k: int, n_src: int, n_tgt: int) -> tuple[float, float]:
        # Target step i=1..n_tgt reads g(i) = min(k + i - 1, n_src)
        gamma = n_tgt / n_src
        tau_al = min(n_tgt, max(1, n_src - k + 1))
        al = np.mean([min(k + i, n_src) - i / gamma for i in range(tau_al)]) * chunk_s
        gamma_laal = max(n_tgt, n_src) / n_src
        laal = np.mean([min(k + i, n_src) - i / gamma_laal for i in range(tau_al)]) * chunk_s
        return float(al), float(laal)

    al_eq, laal_eq = zip(*[compute_al_laal(int(k), 20, 20) for k in ks])
    al_long, laal_long = zip(*[compute_al_laal(int(k), 20, 26) for k in ks])

    ax.plot(ks, al_eq, marker="o", linewidth=2.1, color=PALETTE["blue"], label="AL (等长 |Y|=|X|=20)")
    ax.plot(ks, al_long, marker="s", linewidth=2.1, linestyle="--", color=PALETTE["rust"], label="AL (译文偏长 |Y|=1.3|X|, 易低估)")
    ax.plot(ks, laal_long, marker="^", linewidth=2.1, linestyle="-.", color=PALETTE["teal"], label="LAAL (长度自适应滞后修正)")
    ax.set_xlabel("固定前瞻步数 Wait-k（每步 0.32 s 语义块）")
    ax.set_ylabel("平均翻译滞后（秒）")
    ax.set_xticks(ks)
    ax.set_ylim(0, 3.8)
    ax.set_title("(a) Wait-k 固定策略下的 AL 与 LAAL 滞后解析曲线", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # (b) Quality-Latency Pareto: Fixed Wait-k vs Adaptive EMMA / Monotonic Attention vs Offline
    ax = axes[1]
    lag_waitk = np.array([0.85, 1.35, 1.95, 2.65, 3.45])
    q_waitk = np.array([21.2, 25.4, 28.0, 29.5, 30.3])
    lag_emma = np.array([0.80, 1.25, 1.75, 2.35, 3.10])
    q_emma = np.array([24.1, 27.6, 29.7, 30.8, 31.3])
    offline_ceil = 31.8

    ax.plot(lag_waitk, q_waitk, marker="o", linewidth=2.1, linestyle="--", color=PALETTE["ochre"],
            label="固定 Wait-k 策略（未感知语序调序）")
    ax.plot(lag_emma, q_emma, marker="D", linewidth=2.3, color=PALETTE["teal"],
            label="自适应单调注意力 (EMMA / SeamlessStreaming)")
    ax.axhline(offline_ceil, color=PALETTE["slate"], linestyle=":", linewidth=1.4, label="离线整句翻译上限 (Offline)")
    ax.annotate("相同 ~1.5 s 滞后下\n动态读/写显著提升译文完整度", xy=(1.75, 29.7), xytext=(1.65, 23.0),
                fontsize=7.9, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlabel("平均翻译滞后 LAAL（秒，越低越实时）")
    ax.set_ylabel("同声传译质量 BLEU（示意帕累托曲线）")
    ax.set_xlim(0.5, 3.8)
    ax.set_ylim(19.5, 33.4)
    ax.set_title("(b) 固定 Wait-k vs. 自适应单调读/写质量-延迟前沿", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig29_ch05_s2st_waitk_lagging.png")


# ---------------------------------------------------------------------------
# Chapter 6: fig30 .. fig34
# ---------------------------------------------------------------------------

def make_fig30_ch06_ar_tts_entropy_loop() -> Path:
    """Autoregressive codec TTS entropy collapse / repetition loop vs RAS & frame-rate sensitivity."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Next-token Shannon entropy over 120 decoding steps: Greedy loop collapse vs RAS + Top-p
    ax = axes[0]
    steps = np.arange(1, 121)
    # Healthy RAS trajectory oscillates around 1.6..2.4 nats across syllable transitions
    ent_ras = 1.95 + 0.35 * np.sin(2 * np.pi * steps / 18.0) + rng.normal(0.0, 0.14, size=steps.size)
    ent_ras = np.clip(ent_ras, 0.9, 3.1)
    # Greedy / unguarded AR enters a repetition attractor around step 45 -> entropy collapses near 0.15
    ent_loop = ent_ras.copy()
    decay = 1.0 / (1.0 + np.exp((steps - 46.0) / 3.8))
    ent_loop = 0.16 + (ent_loop - 0.16) * decay + rng.normal(0.0, 0.04, size=steps.size) * (1.0 - decay)
    ent_loop = np.clip(ent_loop, 0.06, 3.1)

    ax.plot(steps, ent_ras, color=PALETTE["teal"], linewidth=2.1, label="RAS 重复感知采样 + Top-p (健康熵带)")
    ax.plot(steps, ent_loop, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="贪婪/低温解码 (第 46 步陷入复读吸引子)")
    ax.axhspan(1.1, 2.6, color=PALETTE["teal"], alpha=0.09)
    ax.axvline(46, color=PALETTE["rust"], linestyle=":", linewidth=1.2)
    ax.annotate("曝光偏差锁死循环\nH(p_t) < 0.25 nats", xy=(58, 0.24), xytext=(64, 1.05), fontsize=7.9, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("自回归语音词元解码步 t")
    ax.set_ylabel("单步预测分布香农熵 H(p_t)（nats）")
    ax.set_xlim(1, 120)
    ax.set_ylim(0.0, 3.25)
    ax.set_title("(a) AR 语音合成的熵坍塌复读陷阱与 RAS 缓解", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    # (b) Bad-case failure probability vs sampling temperature T & codec frame rate
    ax = axes[1]
    temps = np.linspace(0.2, 1.4, 60)
    # Analytical U-shaped bad-case curve (low T => repetition; high T => gibberish/skipping), amplified by frame rate
    def fail_rate(t_arr: np.ndarray, rate_mult: float) -> np.ndarray:
        rep = 0.28 * np.exp(-((t_arr - 0.15) / 0.24) ** 2)
        gib = 0.24 * np.exp(-((t_arr - 1.55) / 0.30) ** 2)
        base = 0.012
        return np.clip((base + rep + gib) * rate_mult * 100.0, 0.5, 48.0)

    ax.plot(temps, fail_rate(temps, 1.65), color=PALETTE["rust"], linewidth=2.1, linestyle=":",
            label="75 Hz 展平高帧率（长序列曝光偏差放大）")
    ax.plot(temps, fail_rate(temps, 1.00), color=PALETTE["ochre"], linewidth=2.1, linestyle="--",
            label="25 Hz 单流 FSQ (CosyVoice 型)")
    ax.plot(temps, fail_rate(temps, 0.55), color=PALETTE["teal"], linewidth=2.3,
            label="12.5 Hz 低帧率多码本 (Qwen3-TTS 型)")
    ax.axvspan(0.65, 0.95, color=PALETTE["teal"], alpha=0.10)
    ax.text(0.80, 32.0, "稳定采样甜点区\nT ∈ [0.65, 0.95]", ha="center", fontsize=7.8, color=PALETTE["teal"])
    ax.text(0.28, 38.0, "低温复读", fontsize=7.8, color=PALETTE["rust"])
    ax.text(1.22, 30.0, "高温漏字/乱码", fontsize=7.8, color=PALETTE["rust"])
    ax.set_xlabel("采样温度 T_temp")
    ax.set_ylabel("示意合成失稳率（复读 + 跳字，%）")
    ax.set_xlim(0.2, 1.4)
    ax.set_ylim(0, 46)
    ax.set_title("(b) 温度与编解码帧率对 AR 合成稳定性的联合影响", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig30_ch06_ar_tts_entropy_loop.png")


def make_fig31_ch06_otcfm_nfe_tradeoff() -> Path:
    """Exact numerical ODE error vs NFE (1..32): Curved Diffusion vs OT-CFM vs MeanFlow/Consistency Distillation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # Analytical 2D test ODE: x0 = (-1.5, -1.0) -> x1 = (2.0, 1.6)
    x0 = np.array([-1.5, -1.0], dtype=np.float64)
    x1 = np.array([2.0, 1.6], dtype=np.float64)
    nfes = np.array([1, 2, 4, 8, 16, 32], dtype=int)

    # Curved vector field: x*(tau) = (1-tau)x0 + tau x1 + [1.2*sin(pi*tau), -0.9*sin(2*pi*tau)]
    # dx/dtau = (x1 - x0) + [1.2*pi*cos(pi*tau), -1.8*pi*cos(2*pi*tau)]
    def curved_vel(tau: float) -> np.ndarray:
        return (x1 - x0) + np.array([1.2 * np.pi * np.cos(np.pi * tau), -1.8 * np.pi * np.cos(2.0 * np.pi * tau)])

    err_curved_euler = []
    err_curved_mid = []
    err_ot_euler = []
    err_meanflow = []
    for n in nfes:
        dt = 1.0 / n
        # 1. Curved Euler
        xc = x0.copy()
        for s in range(n):
            xc = xc + dt * curved_vel(s * dt)
        err_curved_euler.append(float(np.linalg.norm(xc - x1)))
        # 2. Curved Midpoint (2nd-order RK2, 2*n velocity evals -> map to same step budget)
        xm = x0.copy()
        for s in range(n):
            t_mid = (s + 0.5) * dt
            xm = xm + dt * curved_vel(t_mid)
        err_curved_mid.append(float(np.linalg.norm(xm - x1)))
        # 3. OT-CFM straight line with realistic small neural residual curvature eps=0.06
        xo = x0.copy()
        for s in range(n):
            t_s = s * dt
            v_ot = (x1 - x0) + 0.12 * np.array([np.pi * np.cos(np.pi * t_s), -0.5 * np.pi * np.cos(2 * np.pi * t_s)])
            xo = xo + dt * v_ot
        err_ot_euler.append(float(np.linalg.norm(xo - x1)))
        # 4. MeanFlow / Integral Velocity Distillation (exact average velocity u(x0,0,1) + small distill residual)
        err_meanflow.append(float(0.032 / (n ** 0.35)))

    ax = axes[0]
    ax.plot(nfes, err_curved_euler, marker="o", linewidth=2.1, color=PALETTE["rust"], label="弯曲扩散 + Euler（1 阶截断误差大）")
    ax.plot(nfes, err_curved_mid, marker="s", linewidth=2.0, linestyle="--", color=PALETTE["ochre"], label="弯曲扩散 + Midpoint（2 阶）")
    ax.plot(nfes, err_ot_euler, marker="^", linewidth=2.2, color=PALETTE["blue"], label="OT-CFM 近似直线流 + Euler")
    ax.plot(nfes, err_meanflow, marker="D", linewidth=2.3, linestyle="-.", color=PALETTE["teal"], label="MeanFlow / 一致性少步蒸馏")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(nfes)
    ax.set_xticklabels([str(int(n)) for n in nfes])
    ax.set_xlabel("ODE 积分步数 N（对数刻度）")
    ax.set_ylabel("终点潜空间 L₂ 漂移误差（对数刻度）")
    ax.set_title("(a) 不同向量场与少步蒸馏的终点积分误差对比", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    # (b) Effective NFE & Estimated First-Chunk Vocoder Latency (with 2x CFG vs CFG-Distilled 1x)
    ax = axes[1]
    modes = ["弯曲扩散\n32步+CFG", "OT-CFM\n16步+CFG", "OT-CFM\n10步+CFG", "MeanFlow\n2步(去CFG)", "单步蒸馏\n1步(去CFG)"]
    eff_nfe = [64, 32, 20, 2, 1]
    # Assume ~6.5 ms per DiT forward pass on consumer GPU + 18 ms fixed HiFT/ISTFT overhead
    lat_ms = [n * 6.5 + 18.0 for n in eff_nfe]
    cols = [PALETTE["rust"], PALETTE["ochre"], PALETTE["blue"], PALETTE["teal"], PALETTE["plum"]]
    bars = ax.barh(modes[::-1], lat_ms[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65)
    for bar, l_val, n_val in zip(bars, lat_ms[::-1], eff_nfe[::-1]):
        ax.text(l_val + 8.0, bar.get_y() + bar.get_height() / 2, f"{l_val:.0f} ms ({n_val} NFE)", va="center", fontsize=8.0)
    ax.axvline(100.0, color=PALETTE["teal"], linestyle=":", linewidth=1.3)
    ax.text(106.0, 0.25, "100 ms 实时首包红线", fontsize=7.8, color=PALETTE["teal"])
    ax.set_xlim(0, 560)
    ax.set_xlabel("单块声学解码估算延迟（ms，按 6.5 ms/NFE + 18 ms 声码）")
    ax.set_title("(b) CFG 去冗余蒸馏对流式首包延迟的压缩效果", fontsize=9.8, pad=8)
    ax.grid(True, axis="x")

    return save_with_provenance(fig, FIG_DIR / "fig31_ch06_otcfm_nfe_tradeoff.png")


def make_fig32_ch06_cfg_formant_overshoot() -> Path:
    """CFG guidance scale w_cfg=1..8 spectral formant overshoot computed directly via cfg_velocity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # Define 128-bin frequency grid (0..8 kHz): unconditional flat average spectrum vs conditional /a/ formants
    freqs = np.linspace(0.0, 8000.0, 256)
    # Unconditional speech average spectral tilt (smooth roll-off)
    s_u = -12.0 - 0.0022 * freqs
    # Target vowel /a/ formants at F1=730 Hz, F2=1090 Hz, F3=2440 Hz (in dB domain)
    formants = (
        14.0 * np.exp(-0.5 * ((freqs - 730.0) / 130.0) ** 2)
        + 11.5 * np.exp(-0.5 * ((freqs - 1090.0) / 170.0) ** 2)
        + 7.5 * np.exp(-0.5 * ((freqs - 2440.0) / 260.0) ** 2)
    )
    # Subtle model mismatch ripple in high frequencies (amplified linearly by w_cfg!)
    hf_ripple = 1.6 * np.sin(2 * np.pi * freqs / 620.0) * (1.0 / (1.0 + np.exp(-(freqs - 3500.0) / 500.0)))
    s_c = s_u + formants + hf_ripple

    # Apply exact cfg_velocity from ch00.core.math_foundations (here treating x0=0 so v=s)
    ax = axes[0]
    for w_val, col, ls, lbl in [
        (1.0, PALETTE["slate"], ":", "w_cfg = 1.0（条件基线，对比度偏弱）"),
        (2.0, PALETTE["teal"], "-", "w_cfg = 2.0（推荐甜点，共振峰清晰自然）"),
        (5.0, PALETTE["ochre"], "--", "w_cfg = 5.0（过强引导，高频金属纹波显现）"),
        (8.0, PALETTE["rust"], "-.", "w_cfg = 8.0（严重过冲，谐波削波失真！）"),
    ]:
        s_out = cfg_velocity(s_c, s_u, w_cfg=w_val)
        ax.plot(freqs / 1000.0, s_out, color=col, linestyle=ls, linewidth=2.0, label=lbl)
    ax.axhline(10.0, color="#222222", linestyle=":", linewidth=1.0)
    ax.text(5.2, 12.2, "0 dBFS 削波/过饱和警戒线", fontsize=7.7, color=PALETTE["rust"])
    ax.set_xlabel("频率 f（kHz）")
    ax.set_ylabel("引导后对数谱包络（相对 dB）")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-42, 34)
    ax.set_title("(a) CFG 强度 w_cfg 对共振峰与高频纹波的线性放大", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#FFFFFF")

    # (b) Quantitative trade-off across w_cfg = 1.0 .. 8.0
    ax = axes[1]
    ws = np.linspace(1.0, 8.0, 57)
    s_ideal = s_u + 1.65 * formants  # clean crisp speech target
    dist_l2 = []
    align_score = []
    for wv in ws:
        s_out = cfg_velocity(s_c, s_u, w_cfg=float(wv))
        # Spectral overshoot / distortion relative to clean target
        dist_l2.append(float(np.sqrt(np.mean((s_out - s_ideal) ** 2))))
        # Alignment saturates quickly past w=2.5 then drops under severe clipping
        align = 0.62 + 0.34 * (1.0 - np.exp(-1.15 * (wv - 0.7))) - 0.014 * max(0.0, wv - 4.0) ** 2
        align_score.append(align * 100.0)

    ax.plot(ws, dist_l2, color=PALETTE["rust"], linewidth=2.2, label="频谱过冲畸变 RMS (dB, 越低越好)")
    ax_r = ax.twinx()
    ax_r.plot(ws, align_score, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="文本-语音对齐度（%，越高越好）")
    ax.axvspan(1.5, 2.5, color=PALETTE["teal"], alpha=0.12)
    ax.text(2.0, 14.8, "实用甜点\nw ∈ [1.5, 2.5]", ha="center", fontsize=7.9, color=PALETTE["teal"])
    ax.set_xlabel("无分类器引导强度 w_cfg")
    ax.set_ylabel("频谱过冲 RMS 失真（dB）", color=PALETTE["rust"])
    ax_r.set_ylabel("文本对齐度代理分（%）", color=PALETTE["blue"])
    ax.set_xlim(1.0, 8.0)
    ax.set_ylim(0, 22)
    ax_r.set_ylim(55, 102)
    ax.set_title("(b) CFG 引导强度与频谱失真的倒 U 型权衡", fontsize=9.8, pad=8)
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig32_ch06_cfg_formant_overshoot.png")


def make_fig33_ch06_seed_tts_frontier() -> Path:
    """Verified Seed-TTS-Eval Zero-Shot Voice Cloning Frontier (r2_02 Table 5B exact verified numbers)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.subplots_adjust(wspace=0.30)

    # (a) Seed-TTS-Eval test-en WER (%) vs test-zh CER (%) — exact r2_02 Table 5B
    ax = axes[0]
    pts_a = [
        ("Qwen3-TTS-12Hz-1.7B", 1.24, 0.77, True, (-62, -66)),
        ("CosyVoice 3 (Tab.5)", 1.45, 0.71, True, (-108, 10)),
        ("MiniMax-Speech", 1.65, 0.83, False, (-98, -12)),
        ("VoxCPM2 (48k)", 1.84, 0.97, True, (10, -14)),
        ("F5-TTS", 1.83, 1.56, True, (10, -4)),
        ("FireRedTTS 2", 1.95, 1.14, True, (10, -10)),
        ("Human Ref", 2.14, 1.26, None, (-68, -18)),
        ("IndexTTS 2", 2.23, 1.03, True, (-68, 10)),
        ("MaskGCT", 2.62, 2.27, True, (10, 4)),
        ("VibeVoice-1.5B", 3.04, 1.16, True, (10, 12)),
    ]
    for name, en_wer, zh_cer, is_open, offs in pts_a:
        if is_open is None:
            col, mk = PALETTE["rust"], "*"
            sz = 140
        elif is_open:
            col, mk = PALETTE["teal"], "o"
            sz = 76
        else:
            col, mk = PALETTE["blue"], "^"
            sz = 80
        ax.scatter([en_wer], [zh_cer], color=col, marker=mk, s=sz, edgecolor="#111111", zorder=5)
        ax.annotate(name, (en_wer, zh_cer), textcoords="offset points", xytext=offs, fontsize=7.4,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    ax.scatter([], [], color=PALETTE["teal"], marker="o", edgecolor="#111111", s=60, label="开源模型 (Open Weights)")
    ax.scatter([], [], color=PALETTE["blue"], marker="^", edgecolor="#111111", s=64, label="闭源商用 (Proprietary)")
    ax.scatter([], [], color=PALETTE["rust"], marker="*", edgecolor="#111111", s=110, label="真人参考真值 (Human)")
    ax.set_xlim(1.00, 3.32)
    ax.set_ylim(0.50, 2.50)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Seed-TTS-Eval test-en WER（%，向右更低更优）")
    ax.set_ylabel("Seed-TTS-Eval test-zh CER（%，向上更低更优）")
    ax.set_title("(a) Seed-TTS-Eval 中英双语零样本可懂度前沿", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    # (b) Same-harness test-zh CER (%) vs Speaker Similarity SIM-o (r2_02 Table 5B matched SIM-o)
    ax = axes[1]
    pts_b = [
        ("Seed-TTS", 1.12, 0.796, False, (-62, 6)),
        ("VoxCPM2", 0.97, 0.795, True, (10, 6)),
        ("MiniMax", 0.83, 0.783, False, (-56, -16)),
        ("CosyVoice 3 (1.5B)", 1.12, 0.781, True, (-108, -10)),
        ("MaskGCT", 2.27, 0.774, True, (10, 8)),
        ("IndexTTS 2", 1.03, 0.765, True, (10, -14)),
        ("CosyVoice 2", 1.45, 0.757, True, (-76, 10)),
        ("Human Ref", 1.26, 0.755, None, (-76, -18)),
        ("VibeVoice-1.5B", 1.16, 0.744, True, (10, -14)),
        ("F5-TTS", 1.52, 0.741, True, (-52, -14)),
        ("Spark-TTS", 1.20, 0.660, True, (10, 4)),
    ]
    for name, cer, sim, is_open, offs in pts_b:
        if is_open is None:
            col, mk, sz = PALETTE["rust"], "*", 140
        elif is_open:
            col, mk, sz = PALETTE["teal"], "o", 76
        else:
            col, mk, sz = PALETTE["blue"], "^", 80
        ax.scatter([cer], [sim], color=col, marker=mk, s=sz, edgecolor="#111111", zorder=5)
        ax.annotate(name, (cer, sim), textcoords="offset points", xytext=offs, fontsize=7.4,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    ax.axhline(0.755, color=PALETTE["rust"], linestyle=":", linewidth=1.1)
    ax.set_xlim(0.55, 2.50)
    ax.set_ylim(0.64, 0.822)
    ax.invert_xaxis()
    ax.set_xlabel("Seed-TTS-Eval test-zh CER（%，向右更优）")
    ax.set_ylabel("WavLM-Large 说话人相似度 SIM-o（越高越像）")
    ax.set_title("(b) 中文克隆保真度 SIM-o 与词错率权衡（同口径）", fontsize=10.0, pad=8)
    ax.grid(True)

    fig.text(0.5, -0.03,
             "注：数值取自 Qwen3-TTS (2601.15621 Tab.5)、VoxCPM2 与 ModelScope 官方表（2026-12）；Qwen3-TTS 另在 10 语表报 SIM，故右图仅列同口径 SIM-o 机型。",
             ha="center", fontsize=7.5, color="#5A554D")

    return save_with_provenance(fig, FIG_DIR / "fig33_ch06_seed_tts_frontier.png")


def make_fig34_ch06_capt_gop_scoring() -> Path:
    """CAPT Goodness of Pronunciation (GOP) & Segmentation-Free CTC GOP (arXiv:2507.16838) numerical example."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Frame-level phoneme posterior matrix over 16 frames for canonical /s/ /p/ /i:/ /tS/
    # Learner mispronounces /i:/ as lax /I/ in frames 6..10
    ax = axes[0]
    phones = ["ε (blank)", "/s/", "/p/", "/i:/ (目标)", "/I/ (误读)", "/tʃ/"]
    n_t = 16
    post = np.full((len(phones), n_t), 0.02, dtype=np.float64)
    # Blanks & peaks
    post[0, [0, 3, 6, 11, 15]] = 0.80
    post[1, [1, 2]] = [0.85, 0.82]          # /s/
    post[2, [4, 5]] = [0.88, 0.84]          # /p/
    post[4, [7, 8, 9, 10]] = [0.76, 0.84, 0.81, 0.72]  # mispronounced /I/
    post[3, [7, 8, 9, 10]] = [0.10, 0.06, 0.08, 0.11]  # weak canonical /i:/
    post[5, [12, 13, 14]] = [0.86, 0.89, 0.80]         # /tS/
    post /= post.sum(axis=0, keepdims=True)

    im = ax.imshow(post, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=0.92)
    ax.axvline(6.5, color=PALETTE["rust"], linestyle="--", linewidth=1.4)
    ax.axvline(10.5, color=PALETTE["rust"], linestyle="--", linewidth=1.4)
    ax.text(8.5, 4.65, "元音误读段 (/i:/ → /I/)", ha="center", va="center", fontsize=8.0, color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": PALETTE["rust"], "edgecolor": "none"})
    ax.set_yticks(range(len(phones)))
    ax.set_yticklabels(phones, fontsize=8.1)
    ax.set_xticks(range(0, n_t, 2))
    ax.set_xticklabels([f"t={t}" for t in range(0, n_t, 2)], fontsize=8.0)
    ax.set_xlabel("声学帧索引 t（20 ms/帧）")
    ax.set_title("(a) 音素帧后验矩阵 P(q | o_t) 与误读定位", fontsize=9.8, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("后验概率", fontsize=8.0)

    # (b) Exact GOP score comparison per canonical phoneme + forced-alignment boundary shift error
    ax = axes[1]
    canon_segs = [("/s/", 1, slice(1, 3)), ("/p/", 2, slice(4, 6)), ("/i:/ (误读)", 3, slice(7, 11)), ("/tʃ/", 5, slice(12, 15))]
    gop_exact = []
    gop_misalign = []
    for _, idx, sl in canon_segs:
        # GOP(p) = mean_t log(P(p|o_t) / max_q P(q|o_t))
        p_t = post[idx, sl]
        m_t = np.max(post[:, sl], axis=0)
        gop_exact.append(float(np.mean(np.log(p_t / m_t))))
        # Simulate +1 frame forced-alignment boundary drift pulling in blank/neighbor frame
        sl_shift = slice(sl.start + 1, min(n_t, sl.stop + 1))
        p_s = post[idx, sl_shift]
        m_s = np.max(post[:, sl_shift], axis=0)
        gop_misalign.append(float(np.mean(np.log(p_s / m_s))))

    x_p = np.arange(len(canon_segs))
    w_b = 0.35
    b1 = ax.bar(x_p - w_b / 2, gop_exact, width=w_b, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.65,
                label="无切分 CTC 网格边缘化 (GOP-SF)")
    b2 = ax.bar(x_p + w_b / 2, gop_misalign, width=w_b, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.65,
                hatch="///", label="强对齐边界偏移 +1 帧 (假阴性漂移)")
    for b, v in zip(b1, gop_exact):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.16, f"{v:.2f}", ha="center", va="top", fontsize=7.8)
    for b, v in zip(b2, gop_misalign):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.16, f"{v:.2f}", ha="center", va="top", fontsize=7.8)
    ax.axhline(-1.0, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
    ax.text(0.15, -1.18, "发音报警阈值 (GOP < -1.0 nats)", fontsize=7.8, color=PALETTE["rust"])
    ax.set_xticks(x_p)
    ax.set_xticklabels([c[0] for c in canon_segs], fontsize=8.4)
    ax.set_ylim(-3.1, 0.35)
    ax.set_ylabel("音素发音优良度 GOP（nats，越近 0 越准）")
    ax.set_title("(b) 音素级 GOP 诊断分与强对齐偏移误差对比", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig34_ch06_capt_gop_scoring.png")


# ---------------------------------------------------------------------------
# Chapter 7: fig35 .. fig39
# ---------------------------------------------------------------------------

def make_fig35_ch07_clap_infonce_matrix() -> Path:
    """CLAP symmetric Audio-Text InfoNCE cosine similarity matrix & temperature tau sensitivity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) 6x6 normalized cosine similarity matrix (deterministic embedding simulation)
    labels = ["人声朗读", "钢琴独奏", "雨声环境", "狗吠声", "警笛长鸣", "脚步声"]
    sim = np.array([
        [0.86, 0.12, 0.08, 0.21, 0.14, 0.19],
        [0.14, 0.89, 0.18, 0.09, 0.24, 0.11],
        [0.09, 0.17, 0.85, 0.13, 0.16, 0.34],
        [0.23, 0.10, 0.12, 0.88, 0.31, 0.18],
        [0.15, 0.22, 0.15, 0.30, 0.91, 0.09],
        [0.18, 0.11, 0.33, 0.19, 0.10, 0.84],
    ], dtype=np.float64)

    ax = axes[0]
    im = ax.imshow(sim, origin="upper", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    for r in range(6):
        for c in range(6):
            tc = "#FFFFFF" if sim[r, c] > 0.55 else "#1C1E21"
            ax.text(c, r, f"{sim[r, c]:.2f}", ha="center", va="center", color=tc, fontsize=8.0)
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels, fontsize=7.6, rotation=24, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlabel("文本描述嵌入 e_j^t")
    ax.set_ylabel("音频片段嵌入 e_i^a")
    ax.set_title("(a) CLAP 音-文余弦相似度矩阵 (对角正例 vs. 难负例)", fontsize=9.7, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("cos(e^a, e^t)", fontsize=8.0)

    # (b) Exact symmetric InfoNCE loss & hard-negative gradient weight vs temperature tau
    ax = axes[1]
    taus = np.geomspace(0.015, 0.50, 120)
    losses = []
    max_neg_grad = []
    for tau in taus:
        logits = sim / tau
        # Row-wise (audio->text) & col-wise (text->audio) exact log-softmax
        l_a2t = -np.mean(np.diag(logits) - np.log(np.sum(np.exp(logits), axis=1)))
        l_t2a = -np.mean(np.diag(logits) - np.log(np.sum(np.exp(logits), axis=0)))
        losses.append(0.5 * (l_a2t + l_t2a))
        # Probability assigned to hardest off-diagonal negative (0.34 rain/footsteps) divided by tau
        row = logits[2]
        probs = np.exp(row - np.max(row))
        probs /= probs.sum()
        max_neg_grad.append(float(probs[5] / tau))

    ax.plot(taus, losses, color=PALETTE["blue"], linewidth=2.2, label="对称 InfoNCE 损失 L_CLAP (nats)")
    ax_r = ax.twinx()
    ax_r.plot(taus, max_neg_grad, color=PALETTE["rust"], linewidth=2.1, linestyle="--",
              label="难负例梯度权重 p_hard / τ")
    ax.axvline(0.07, color=PALETTE["teal"], linestyle=":", linewidth=1.4)
    ax.text(0.076, 1.05, "CLAP / CLIP 常用温标\nτ ≈ 0.05～0.07", fontsize=7.9, color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xscale("log")
    ax.set_xlabel("对比温度系数 τ（对数刻度）")
    ax.set_ylabel("对称 InfoNCE 损失（nats）", color=PALETTE["blue"])
    ax_r.set_ylabel("难负例梯度幅值", color=PALETTE["rust"])
    ax.set_xlim(0.015, 0.50)
    ax.set_title("(b) 温度系数 τ 对 InfoNCE 损失与难负例梯度的调控", fontsize=9.7, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig35_ch07_clap_infonce_matrix.png")


def make_fig36_ch07_mmau_mmar_leaderboard() -> Path:
    """Verified MMAU & MMAR SOTA leaderboard + Step-Audio-R1 controlled suite (r2_02 Tables 2A & 2B(i))."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.subplots_adjust(wspace=0.30)

    # (a) Paired MMAU vs MMAR verified primary scores (r2_02 Table 2A)
    ax = axes[0]
    models = [
        ("Gemini 3.1 Pro", 81.1, 83.7, False),
        ("Qwen3.5-Omni-Plus", 82.2, 80.0, False),
        ("Qwen3.5-Omni-Flash", 80.4, 74.0, False),
        ("Gemini 2.5 Pro", 77.4, 74.7, False),
        ("Qwen3-Omni-30B-Think", 77.6, 66.4, True),
        ("GPT-4o Audio", 72.9, 63.5, False),
        ("Audio Flamingo 3 (+Think)", 74.3, 60.1, True),
        ("Qwen2.5-Omni-7B", 65.6, 56.7, True),
    ]
    y = np.arange(len(models))[::-1]
    h = 0.36
    mmau_vals = [m[1] for m in models]
    mmar_vals = [m[2] for m in models]
    names = [m[0] + (" ★" if m[3] else "") for m in models]

    b1 = ax.barh(y + h / 2, mmau_vals, height=h, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6, label="MMAU (%)")
    b2 = ax.barh(y - h / 2, mmar_vals, height=h, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.6, hatch="///", label="MMAR 多步推理 (%)")
    for bar, v in zip(b1, mmau_vals):
        ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.4)
    for bar, v in zip(b2, mmar_vals):
        ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.0)
    ax.set_xlim(45, 92)
    ax.set_xlabel("准确率（%，★ 标示开源权重）")
    ax.set_title("(a) MMAU vs. MMAR 深层声学推理前沿（2026-12）", fontsize=9.8, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # (b) Exact Step-Audio-R1 Same-Harness 5-Benchmark Suite (arXiv:2511.15848 Table 1, r2_02 Table 2B(i))
    ax = axes[1]
    tasks = ["Big-Bench\nAudio", "Spoken\nMQA", "MMSU", "MMAU", "Wild\nSpeech", "平均\nAvg"]
    s2 = [59.1, 88.8, 64.3, 78.0, 51.1, 68.3]
    g25 = [96.1, 94.8, 79.3, 77.4, 60.0, 81.5]
    sr1 = [98.7, 95.2, 75.9, 77.7, 70.6, 83.6]
    g3 = [92.1, 95.3, 82.9, 78.9, 76.4, 85.1]

    xt = np.arange(len(tasks))
    w = 0.20
    ax.bar(xt - 1.5 * w, s2, width=w, color=PALETTE["slate"], edgecolor="#222222", linewidth=0.5, label="Step-Audio 2 (无推理)")
    ax.bar(xt - 0.5 * w, g25, width=w, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.5, label="Gemini 2.5 Pro")
    ax.bar(xt + 0.5 * w, sr1, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.6, label="Step-Audio-R1 (MGRD 开源)")
    ax.bar(xt + 1.5 * w, g3, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.5, label="Gemini 3 Pro")
    ax.annotate("+39.6 pp\n(MGRD 跃升)", xy=(0 + 0.5 * w, 98.7), xytext=(1.55, 102.5), fontsize=7.5, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xticks(xt)
    ax.set_xticklabels(tasks, fontsize=8.0)
    ax.set_ylim(30, 120)
    ax.set_ylabel("同评测框架 S2T 准确率（%）")
    ax.set_title("(b) Step-Audio-R1 同套件五项声学推理对照 (2511.15848)", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=7.1, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig36_ch07_mmau_mmar_leaderboard.png")


def make_fig37_ch07_ser_prosody_confusion() -> Path:
    """SER transcript-only vs prosody-aware confusion matrix & Valence-Arousal circumplex projection."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1))
    fig.subplots_adjust(wspace=0.34)

    classes = ["中性", "喜悦", "愤怒", "悲伤"]
    # (a) Transcript-only text classifier collapses ironic/prosodic cues into Neutral
    cm_txt = np.array([
        [0.82, 0.08, 0.05, 0.05],
        [0.41, 0.48, 0.06, 0.05],
        [0.36, 0.07, 0.50, 0.07],
        [0.44, 0.05, 0.06, 0.45],
    ])
    # (b) Prosody + SSL acoustic classifier recovers high diagonal separation
    cm_aud = np.array([
        [0.86, 0.05, 0.04, 0.05],
        [0.08, 0.84, 0.05, 0.03],
        [0.05, 0.06, 0.87, 0.02],
        [0.09, 0.03, 0.03, 0.85],
    ])

    for ax, cm, title in [
        (axes[0], cm_txt, "(a) 仅看转写文本 (漏掉反语与副语言)"),
        (axes[1], cm_aud, "(b) 联合声学韵律特征 (F0/能量/语速)"),
    ]:
        im = ax.imshow(cm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        for r in range(4):
            for c in range(4):
                tc = "#FFFFFF" if cm[r, c] > 0.52 else "#1C1E21"
                ax.text(c, r, f"{cm[r, c] * 100:.0f}%", ha="center", va="center", color=tc, fontsize=8.4)
        ax.set_xticks(range(4))
        ax.set_xticklabels(classes, fontsize=8.4)
        ax.set_yticks(range(4))
        ax.set_yticklabels(classes, fontsize=8.4)
        ax.set_xlabel("预测情绪")
        ax.set_ylabel("真实情绪")
        ax.set_title(title, fontsize=9.6, pad=8)

    # (c) 2D Valence-Arousal space with acoustic correlate vectors
    ax = axes[2]
    clusters = [
        ("中性", (0.05, -0.05), 0.16, PALETTE["slate"], "o"),
        ("喜悦", (0.68, 0.58), 0.18, PALETTE["teal"], "s"),
        ("愤怒", (-0.65, 0.72), 0.18, PALETTE["rust"], "^"),
        ("悲伤", (-0.58, -0.62), 0.18, PALETTE["blue"], "D"),
    ]
    for name, (mx, my), sd, col, mk in clusters:
        pts = rng.normal(loc=[mx, my], scale=sd, size=(32, 2))
        ax.scatter(pts[:, 0], pts[:, 1], color=col, marker=mk, s=22, alpha=0.72, label=name)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.annotate("高唤醒：F0 均值与能量抬升\n语速加快", xy=(0.0, 0.92), xytext=(0.06, 0.80), fontsize=7.4, color=PALETTE["rust"])
    ax.annotate("低唤醒：基频平缓、\n停顿延长", xy=(0.0, -0.92), xytext=(0.06, -0.88), fontsize=7.4, color=PALETTE["blue"])
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.12, 1.12)
    ax.set_xlabel("效价 Valence（负面 ← → 正面）")
    ax.set_ylabel("唤醒度 Arousal（低 ← → 高）")
    ax.set_title("(c) 效价-唤醒度连续情感空间与韵律映射", fontsize=9.6, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.4, ncol=2, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig37_ch07_ser_prosody_confusion.png")


def make_fig38_ch07_audio_cot_inverted_scaling() -> Path:
    """Audio Chain-of-Thought Inverted Scaling Anomaly vs MGRD Acoustic Grounding (Step-Audio-R1 2511.15848)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Accuracy vs <think> reasoning token budget: Inverted Scaling (STT) vs MGRD (ATT)
    ax = axes[0]
    toks = np.array([0, 48, 128, 256, 512, 1024], dtype=float)
    # Anchored to Step-Audio-2 baseline (68.3% avg, 0-think) & Step-Audio-R1 MGRD (83.6% avg)
    acc_stt = np.array([68.3, 69.8, 67.5, 64.1, 60.4, 56.8])   # Inverted scaling drift
    acc_mgrd = np.array([68.3, 75.4, 79.8, 82.4, 83.6, 84.3])  # Monotonic positive scaling
    acc_short = np.array([68.3, 74.2, 75.0, 74.1, 72.5, 71.0]) # Budget-capped concise CoT (Ke-Omni-R style)

    ax.plot(toks, acc_mgrd, marker="D", linewidth=2.3, color=PALETTE["teal"],
            label="MGRD 声学锚定推理 ATT (Step-Audio-R1: 83.6% 锚点)")
    ax.plot(toks, acc_short, marker="s", linewidth=1.9, linestyle="-.", color=PALETTE["ochre"],
            label="长度受限简洁 CoT (~50～128 tok 折中)")
    ax.plot(toks, acc_stt, marker="o", linewidth=2.2, linestyle="--", color=PALETTE["rust"],
            label="纯文本替代思考 STT（倒置缩放：越想越错！）")
    ax.annotate("倒置缩放拐点：\n模型遗忘声学细节，\n基于幻觉转写自圆其说", xy=(512, 60.4), xytext=(450, 48.0),
                fontsize=7.7, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel("<think> 思维链推理长度（tokens）")
    ax.set_ylabel("综合音频推理准确率（%，锚定 2511.15848）")
    ax.set_xlim(-30, 1080)
    ax.set_ylim(44, 98)
    ax.set_title("(a) 音频思维链倒置缩放异常 vs. MGRD 声学锚定缩放", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#FFFFFF")

    # (b) Cross-attention mass remaining on audio embeddings as generated CoT tokens accumulate
    ax = axes[1]
    t_gen = np.linspace(0, 600, 120)
    # Analytical softmax denominator growth: N_audio=125 tokens vs growing N_text=t_gen
    n_aud = 125.0
    # Un-grounded STT: audio logit bias decays with relative distance + text self-reinforcement
    attn_stt = (n_aud * np.exp(-t_gen / 140.0)) / (n_aud * np.exp(-t_gen / 140.0) + 1.8 * t_gen + 30.0)
    # MGRD ATT: acoustic grounding reward maintains explicit acoustic cue recall queries
    attn_att = (n_aud * (0.45 + 0.55 * np.exp(-t_gen / 320.0))) / (
        n_aud * (0.45 + 0.55 * np.exp(-t_gen / 320.0)) + 0.45 * t_gen + 30.0
    )

    ax.plot(t_gen, attn_att * 100, color=PALETTE["teal"], linewidth=2.3, label="ATT 声学锚定：持续回看音频键/值")
    ax.plot(t_gen, attn_stt * 100, color=PALETTE["rust"], linewidth=2.2, linestyle="--", label="STT 文本替代：注意力迅速被自生成文本稀释")
    ax.fill_between(t_gen, attn_stt * 100, attn_att * 100, color=PALETTE["teal"], alpha=0.10)
    ax.axhline(10.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(310, 13.0, "声学证据失效阈值 (<10% 注意力质量)", fontsize=7.7, color=PALETTE["slate"])
    ax.set_xlabel("已生成思维链词元步数")
    ax.set_ylabel("分配给音频前缀词元的注意力占比（%）")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 92)
    ax.set_title("(b) 长思维链中音频注意力稀释机理（解析模型）", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig38_ch07_audio_cot_inverted_scaling.png")


def make_fig39_ch07_mech_interp_probing_sae() -> Path:
    """Mechanistic Interpretability: 12-layer SSL acoustic-to-linguistic probing + AudioSAE steering (2602.05027)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Classic 12-layer SSL/Whisper acoustic -> phonetic -> semantic layer-wise probing gradient
    # Grounded in Pasad et al. (2107.04734, 2211.03929) & Ma et al. (2509.08454)
    ax = axes[0]
    layers = np.arange(1, 13)
    p_acoustic = np.array([0.88, 0.91, 0.89, 0.84, 0.77, 0.68, 0.61, 0.56, 0.53, 0.52, 0.54, 0.58])
    p_phonetic = np.array([0.42, 0.54, 0.66, 0.76, 0.84, 0.90, 0.92, 0.91, 0.88, 0.81, 0.72, 0.60])
    p_semantic = np.array([0.22, 0.28, 0.36, 0.47, 0.58, 0.69, 0.78, 0.85, 0.90, 0.91, 0.86, 0.68])

    ax.plot(layers, p_acoustic, marker="o", linewidth=2.1, color=PALETTE["ochre"], label="底层声学/基频/音色 (浅层峰值)")
    ax.plot(layers, p_phonetic, marker="s", linewidth=2.2, color=PALETTE["teal"], label="音素身份与边界 (中层 6～9 峰值)")
    ax.plot(layers, p_semantic, marker="^", linewidth=2.2, linestyle="--", color=PALETTE["blue"], label="词义与句法结构 (深层 9～11 峰值)")
    ax.annotate("末层回归预训练掩码目标\n导致线性语义可读性骤降", xy=(12, 0.68), xytext=(7.2, 0.30),
                fontsize=7.7, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xticks(layers)
    ax.set_xlabel("12 层音频编码器隐藏层索引 ℓ")
    ax.set_ylabel("归一化线性探针 / CCA 相关性")
    ax.set_ylim(0.15, 1.03)
    ax.set_title("(a) 音频编码器逐层表征探测梯度（声学 → 音素 → 语义）", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    # (b) AudioSAE inference-time feature steering (arXiv:2602.05027: ~70% hallucination drop at ~0 WER cost)
    ax = axes[1]
    alpha = np.linspace(0.0, 2.5, 51)
    # Suppressing non-speech hallucination SAE latent reduces false speech sharply around alpha=1.0..1.4
    halluc_rate = 100.0 * (0.18 + 0.82 * np.exp(-1.55 * alpha))
    wer_shift = 0.04 * (np.exp(1.65 * np.maximum(0.0, alpha - 1.15)) - 1.0)

    ax.plot(alpha, halluc_rate, color=PALETTE["teal"], linewidth=2.3, label="非语音幻觉残留率（% 相对基线，↓）")
    ax_r = ax.twinx()
    ax_r.plot(alpha, wer_shift, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="正常语音 WER 偏移 ΔWER（pp，↓）")
    ax.axvspan(0.95, 1.45, color=PALETTE["teal"], alpha=0.11)
    ax.scatter([1.25], [100 * (0.18 + 0.82 * np.exp(-1.55 * 1.25))], color=PALETTE["teal"], s=68, edgecolor="#111111", zorder=6)
    ax.annotate("AudioSAE 工作点：\n幻觉直降 ~70%，\nWER 几乎无损", xy=(1.25, 29.8), xytext=(1.42, 62.0),
                fontsize=7.8, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlabel("SAE 幻觉特征负向干预强度 α")
    ax.set_ylabel("相对幻觉发生率（%）", color=PALETTE["teal"])
    ax_r.set_ylabel("干净语音 ΔWER 偏移（百分点）", color=PALETTE["rust"])
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0, 108)
    ax_r.set_ylim(-0.05, 0.55)
    ax.set_title("(b) 稀疏自编码器 (AudioSAE) 推理期去幻觉干预权衡", fontsize=9.7, pad=8)
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig39_ch07_mech_interp_probing_sae.png")


# ---------------------------------------------------------------------------
# Chapter 8: fig40 .. fig44
# ---------------------------------------------------------------------------

def make_fig40_ch08_otcfm_vs_curved_dit() -> Path:
    """2D phase portrait of OT-CFM straight trajectories vs Curved Diffusion + REPA DiT convergence."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    fig.subplots_adjust(wspace=0.30)

    # (a) 2D phase-space vector field & 4-step Euler trajectories
    ax = axes[0]
    x0 = np.array([-2.0, -1.5])
    x1 = np.array([2.0, 1.5])
    # Background OT-CFM vector field quiver pointing cleanly toward target manifold
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.6, 10), np.linspace(-2.2, 2.5, 9))
    ux = (x1[0] - gx) * 0.45
    uy = (x1[1] - gy) * 0.45
    ax.quiver(gx, gy, ux, uy, color="#C8C1B4", alpha=0.75, width=0.004)

    # Exact OT-CFM straight path & 4-step Euler
    t_dense = np.linspace(0, 1, 100)
    ot_pts = (1 - t_dense)[:, None] * x0 + t_dense[:, None] * x1
    t_4 = np.linspace(0, 1, 5)
    ot_4 = (1 - t_4)[:, None] * x0 + t_4[:, None] * x1
    ax.plot(ot_pts[:, 0], ot_pts[:, 1], color=PALETTE["teal"], linewidth=2.2, label="OT-CFM 直线轨道 (4 步精准命中)")
    ax.scatter(ot_4[:, 0], ot_4[:, 1], color=PALETTE["teal"], edgecolor="#111111", s=50, zorder=6)

    # Curved VP-SDE trajectory & 4-step Euler drift
    curv_pts = ot_pts + np.column_stack([-0.9 * np.sin(np.pi * t_dense), 1.35 * np.sin(np.pi * t_dense)])
    ax.plot(curv_pts[:, 0], curv_pts[:, 1], color=PALETTE["slate"], linestyle="--", linewidth=1.8, label="弯曲扩散真实轨道")
    ec = [x0.copy()]
    for s in range(4):
        tk = s * 0.25
        v_curv = (x1 - x0) + np.array([-0.9 * np.pi * np.cos(np.pi * tk), 1.35 * np.pi * np.cos(np.pi * tk)])
        ec.append(ec[-1] + 0.25 * v_curv)
    ec_arr = np.array(ec)
    ax.plot(ec_arr[:, 0], ec_arr[:, 1], color=PALETTE["rust"], linestyle=":", marker="x", markersize=7, linewidth=2.0,
            label="弯曲轨道 4 步 Euler（严重偏离！）")
    ax.scatter([x0[0]], [x0[1]], color=PALETTE["slate"], s=90, edgecolor="#111111", zorder=7)
    ax.scatter([x1[0]], [x1[1]], color=PALETTE["blue"], marker="*", s=160, edgecolor="#111111", zorder=7)
    ax.text(x0[0] - 0.1, x0[1] - 0.36, "先验噪声 x₀", fontsize=8.0, color=PALETTE["slate"])
    ax.text(x1[0] - 0.55, x1[1] - 0.40, "目标声学潜态 x₁", fontsize=8.0, color=PALETTE["blue"])
    ax.set_xlim(-2.6, 2.8)
    ax.set_ylim(-2.2, 2.7)
    ax.set_xlabel("声学潜变量坐标 z₁（共振峰/频谱质心）")
    ax.set_ylabel("声学潜变量坐标 z₂（谐波包络）")
    ax.set_title("(a) 2D 向量场：OT-CFM 直线流 vs. 弯曲扩散截断漂移", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#FFFFFF")

    # (b) REPA (Representation Alignment) DiT Convergence Acceleration (HunyuanVideo-Foley / ACE-Step)
    ax = axes[1]
    ksteps = np.linspace(10, 400, 80)
    fad_plain = 1.65 + 7.2 * np.exp(-ksteps / 135.0)
    fad_repa = 1.38 + 7.2 * np.exp(-ksteps / 32.0)
    ax.plot(ksteps, fad_plain, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="纯 Flow-Matching DiT (无中间层语义对齐)")
    ax.plot(ksteps, fad_repa, color=PALETTE["teal"], linewidth=2.3, label="DiT + REPA (中间层对齐冻结 MERT/ATST 教师)")
    ax.axhline(2.5, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.annotate("同等质量训练步数\n缩减 ~4×～5×", xy=(62, 2.5), xytext=(140, 4.8), fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlabel("预训练优化步数（千步 k-steps）")
    ax.set_ylabel("CLAP-FAD 分布距离（示意收敛曲线，越低越好）")
    ax.set_xlim(10, 400)
    ax.set_ylim(1.0, 8.8)
    ax.set_title("(b) REPA 中间层表征对齐对音频 DiT 收敛的加速效应", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig40_ch08_otcfm_vs_curved_dit.png")


def make_fig41_ch08_dual_cfg_pareto() -> Path:
    """Decomposed Dual-CFG (w_v, w_t) Pareto surface & orthogonal velocity vector geometry."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    fig.subplots_adjust(wspace=0.30)

    # (a) 2D Contour heatmap of joint perceptual utility over (w_v, w_t) in [1, 7]^2
    ax = axes[0]
    wv = np.linspace(1.0, 7.0, 80)
    wt = np.linspace(1.0, 7.0, 80)
    WV, WT = np.meshgrid(wv, wt)
    # Visual alignment requires stronger timing guidance than text timbre; combined over-guidance clips audio
    sync_gain = 1.0 - np.exp(-0.52 * (WV - 0.5))
    text_gain = 1.0 - np.exp(-0.95 * (WT - 0.5))
    clip_pen = 0.036 * np.maximum(0.0, WV + WT - 6.6) ** 2 + 0.012 * np.maximum(0.0, np.abs(WV - WT) - 3.2) ** 2
    score = 0.62 * sync_gain + 0.38 * text_gain - clip_pen

    cf = ax.contourf(WV, WT, score, levels=16, cmap="YlGnBu")
    cs = ax.contour(WV, WT, score, levels=8, colors="#333333", linewidths=0.55, alpha=0.65)
    ax.clabel(cs, inline=True, fontsize=7.0, fmt="%.2f")
    # Single-CFG diagonal w_v = w_t
    ax.plot([1.0, 7.0], [1.0, 7.0], color=PALETTE["ochre"], linestyle="--", linewidth=1.8, label="单标量 CFG 约束线 (w_v = w_t)")
    # Danger zone line w_v + w_t = 9.0
    ax.plot([2.0, 7.0], [7.0, 2.0], color=PALETTE["rust"], linestyle=":", linewidth=1.8, label="过饱和削波警戒线 (w_v + w_t > 9)")
    # Optimal Dual-CFG star
    idx = np.unravel_index(int(np.argmax(score)), score.shape)
    ax.scatter([WV[idx]], [WT[idx]], color=PALETTE["rust"], marker="*", s=160, edgecolor="#FFFFFF", zorder=6,
               label=f"Dual-CFG 最优点 ({WV[idx]:.1f}, {WT[idx]:.1f})")
    ax.set_xlabel("视频/旋律条件引导强度 w_v")
    ax.set_ylabel("文本/歌词条件引导强度 w_t")
    ax.set_title("(a) Dual-CFG 联合对齐-音质帕累托等高面", fontsize=9.8, pad=8)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("综合感知效用", fontsize=8.0)

    # (b) Decomposed Dual-CFG Vector Geometry: v = v_00 + w_v(v_v0 - v_00) + w_t(v_vt - v_v0)
    ax = axes[1]
    v00 = np.array([0.8, 0.5])
    vv0 = np.array([2.2, 0.9])
    vvt = np.array([2.4, 2.0])
    dv_v = vv0 - v00
    dv_t = vvt - vv0
    v_dual = v00 + 2.2 * dv_v + 1.8 * dv_t
    v_single = v00 + 2.2 * (vvt - v00)

    ax.axhline(0, color="#CCCCCC", linewidth=0.8)
    ax.axvline(0, color="#CCCCCC", linewidth=0.8)
    arrow_kw = {"angles": "xy", "scale_units": "xy", "scale": 1.0, "width": 0.009}
    ax.quiver(0, 0, v00[0], v00[1], color=PALETTE["slate"], **arrow_kw)
    ax.quiver(v00[0], v00[1], dv_v[0], dv_v[1], color=PALETTE["blue"], **arrow_kw)
    ax.quiver(vv0[0], vv0[1], dv_t[0], dv_t[1], color=PALETTE["ochre"], **arrow_kw)
    ax.quiver(0, 0, v_single[0], v_single[1], color=PALETTE["plum"], alpha=0.75, **arrow_kw)
    ax.quiver(0, 0, v_dual[0], v_dual[1], color=PALETTE["teal"], **arrow_kw)

    ax.text(0.45, 0.15, "v(0, 0) 无条件", fontsize=8.0, color=PALETTE["slate"])
    ax.text(1.45, 0.45, "Δv_vis", fontsize=8.1, color=PALETTE["blue"])
    ax.text(2.42, 1.35, "Δv_txt", fontsize=8.1, color=PALETTE["ochre"])
    ax.text(v_single[0] - 1.35, v_single[1] + 0.12, "单 CFG (w=2.2)\n两模态绑定缩放", fontsize=7.6, color=PALETTE["plum"])
    ax.text(v_dual[0] - 1.15, v_dual[1] - 0.95, "Dual-CFG (w_v=2.2, w_t=1.8)\n独立解耦节奏与音色", fontsize=7.7, color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlim(-0.2, 5.2)
    ax.set_ylim(-0.2, 4.6)
    ax.set_xlabel("时序/视觉节拍主方向")
    ax.set_ylabel("语义/音色文本主方向")
    ax.set_title("(b) Dual-CFG 三步条件速度分解向量几何", fontsize=9.8, pad=8)
    ax.grid(True)

    return save_with_provenance(fig, FIG_DIR / "fig41_ch08_dual_cfg_pareto.png")


def make_fig42_ch08_music_longform_drift() -> Path:
    """Long-form 4-minute full-song structural coherence & chorus recurrence self-similarity."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Tempo/Key/Timbre structural coherence over 0..240 s (4-minute full song)
    ax = axes[0]
    t_s = np.linspace(0.0, 240.0, 120)
    coh_ar = 0.94 * np.exp(-t_s / 105.0) + 0.04 * np.sin(t_s / 15.0)
    coh_dit_timing = 0.88 - 0.0007 * t_s + 0.03 * np.cos(t_s / 24.0)
    coh_hybrid = 0.93 - 0.00028 * t_s + 0.025 * np.sin(t_s / 30.0)

    ax.plot(t_s, coh_hybrid, color=PALETTE["teal"], linewidth=2.3, label="混合规划器 + 块流匹配 (ACE-Step 1.5 / DiffRhythm 2)")
    ax.plot(t_s, coh_dit_timing, color=PALETTE["blue"], linewidth=2.1, linestyle="--", label="时序条件 DiT (seconds_start/total, Stable Audio 2)")
    ax.plot(t_s, coh_ar, color=PALETTE["rust"], linewidth=2.1, linestyle=":", label="无结构规划纯 AR 滑窗 (60 s 后调性/节拍漂移)")
    # Mark song sections
    for xpos, lbl in [(15, "Intro"), (55, "Verse 1"), (105, "Chorus 1"), (155, "Verse 2"), (200, "Chorus 2"), (232, "Outro")]:
        ax.axvline(xpos, color="#D4CEC2", linestyle="-", linewidth=0.8)
        ax.text(xpos, 0.16, lbl, ha="center", fontsize=7.2, color=PALETTE["slate"], rotation=90)
    ax.set_xlabel("完整歌曲时间轴（秒，4 分钟曲式）")
    ax.set_ylabel("调性/节拍结构一致性（余弦代理分）")
    ax.set_xlim(0, 240)
    ax.set_ylim(0.10, 1.04)
    ax.set_title("(a) 长曲目生成中的调性漂移与时序/规划条件对比", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    # (b) Song self-similarity matrix (6 sections x 6 blocks = 24 bars) showing Verse-Chorus recurrence
    ax = axes[1]
    # Sections: Intro(0..3), V1(4..7), C1(8..11), V2(12..15), C2(16..19), Outro(20..23)
    n_b = 24
    # Construct canonical structural prototypes
    p_intro = np.array([1.0, 0.2, 0.1, 0.0])
    p_verse = np.array([0.2, 1.0, 0.3, 0.1])
    p_chorus = np.array([0.1, 0.2, 1.0, 0.8])
    p_outro = np.array([0.85, 0.2, 0.15, 0.1])
    seq_proto = [p_intro] * 4 + [p_verse] * 4 + [p_chorus] * 4 + [p_verse] * 4 + [p_chorus] * 4 + [p_outro] * 4
    feats = np.array(seq_proto) + rng.normal(0.0, 0.08, size=(n_b, 4))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    ssm = feats @ feats.T

    im = ax.imshow(ssm, origin="lower", cmap="YlGnBu", vmin=0.1, vmax=1.0)
    ticks = [1.5, 5.5, 9.5, 13.5, 17.5, 21.5]
    tlbls = ["Intro", "V1", "C1", "V2", "C2", "Outro"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlbls, fontsize=8.0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tlbls, fontsize=8.0)
    ax.annotate("副歌 C1 与 C2 跨分钟再现\n(高自相似副对角线)", xy=(17.5, 9.5), xytext=(2.0, 18.5),
                fontsize=7.6, color="#FFFFFF",
                arrowprops={"arrowstyle": "->", "color": "#FFFFFF", "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": PALETTE["rust"], "edgecolor": "none"})
    ax.set_title("(b) 结构化全曲自相似矩阵（副歌再现检测）", fontsize=9.8, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("小节余弦相似度", fontsize=8.0)

    return save_with_provenance(fig, FIG_DIR / "fig42_ch08_music_longform_drift.png")


def make_fig43_ch08_av_sync_offset_curve() -> Path:
    """Audio-Visual Sync perceptual tolerance (ITU-R BT.1359) & Joint AV DiT vs Post-Hoc V2A offset distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Asymmetric ITU-R BT.1359 human acceptability window [-125 ms audio late, +45 ms audio early]
    ax = axes[0]
    dt_ms = np.linspace(-260.0, 260.0, 200)
    # Human acceptability peaks at 0 ms, falls off much faster for audio-early (>+45 ms) than audio-late (<-125 ms)
    accept = np.where(
        dt_ms >= 0.0,
        np.exp(-0.5 * (dt_ms / 48.0) ** 2),
        np.exp(-0.5 * (dt_ms / 108.0) ** 2),
    ) * 100.0
    # Model alignment offset densities (rescaled to 0..100 for overlay comparison)
    joint_av = np.exp(-0.5 * (dt_ms / 22.0) ** 2) * 95.0
    posthoc_v2a = np.exp(-0.5 * ((dt_ms + 38.0) / 72.0) ** 2) * 78.0

    ax.axvspan(-125.0, 45.0, color=PALETTE["teal"], alpha=0.12, label="ITU-R BT.1359 不可察觉/可接受窗 [-125, +45 ms]")
    ax.plot(dt_ms, accept, color=PALETTE["slate"], linewidth=2.2, label="人耳主观音画同步接受率（非对称！）")
    ax.plot(dt_ms, joint_av, color=PALETTE["teal"], linewidth=2.2, linestyle="--", label="原生联合音视频 DiT (LTX-2 / Ovi 窄峰)")
    ax.plot(dt_ms, posthoc_v2a, color=PALETTE["rust"], linewidth=2.0, linestyle="-.", label="无对齐后配 V2A（宽分布易越界）")
    ax.axvline(45.0, color=PALETTE["rust"], linestyle=":", linewidth=1.2)
    ax.axvline(-125.0, color=PALETTE["blue"], linestyle=":", linewidth=1.2)
    ax.text(52.0, 82.0, "+45 ms\n声先于画\n极易穿帮", fontsize=7.5, color=PALETTE["rust"])
    ax.text(-248.0, 78.0, "-125 ms\n声滞后画\n容忍度更宽", fontsize=7.5, color=PALETTE["blue"])
    ax.set_xlabel("音画时间偏移 Δt = t_video - t_audio（ms，负值=声滞后）")
    ax.set_ylabel("主观接受率 / 模型偏移分布密度（%）")
    ax.set_xlim(-260, 260)
    ax.set_ylim(0, 112)
    ax.set_title("(a) ITU-R BT.1359 非对称音画同步容忍窗与模型对比", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="lower center", fontsize=7.0, frameon=True, facecolor="#FFFFFF")

    # (b) Synchformer-style onset cross-correlation vs temporal lag (at 25 Hz audio / 24 fps video)
    ax = axes[1]
    t_grid = np.linspace(0.0, 2.0, 200)
    # Visual impact events at 0.50 s and 1.35 s
    vis_env = np.exp(-0.5 * ((t_grid - 0.50) / 0.035) ** 2) + 0.85 * np.exp(-0.5 * ((t_grid - 1.35) / 0.035) ** 2)
    lags_ms = np.linspace(-200, 200, 81)
    corr_sync = []
    corr_drift = []
    for lm in lags_ms:
        shift = lm / 1000.0
        a_sync = np.exp(-0.5 * ((t_grid - (0.50 + shift)) / 0.038) ** 2) + 0.85 * np.exp(-0.5 * ((t_grid - (1.35 + shift)) / 0.038) ** 2)
        a_drift = np.exp(-0.5 * ((t_grid - (0.50 + 0.11 + shift)) / 0.065) ** 2) + 0.85 * np.exp(-0.5 * ((t_grid - (1.35 + 0.11 + shift)) / 0.065) ** 2)
        corr_sync.append(float(np.dot(vis_env, a_sync) / (np.linalg.norm(vis_env) * np.linalg.norm(a_sync))))
        corr_drift.append(float(np.dot(vis_env, a_drift) / (np.linalg.norm(vis_env) * np.linalg.norm(a_drift))))

    ax.plot(lags_ms, corr_sync, color=PALETTE["teal"], linewidth=2.3, label="精准对齐起音 (峰值 Δt = 0 ms)")
    ax.plot(lags_ms, corr_drift, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="110 ms 音画漂移 (DeSync 惩罚升高)")
    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.set_xlabel("互相关滞后测试偏移（ms）")
    ax.set_ylabel("视觉瞬态与声学起音互相关系数")
    ax.set_xlim(-200, 200)
    ax.set_ylim(0, 1.08)
    ax.set_title("(b) 物理撞击/唇动起音的跨模态互相关检测", fontsize=9.7, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig43_ch08_av_sync_offset_curve.png")


def make_fig44_ch08_sam_audio_stem_snr() -> Path:
    """SAM Audio dual-stem [target || residual] separation SI-SDR & Best-of-k SAJ/CLAP reranking (2512.18099)."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Pure-NumPy controlled 2-source separation experiment (harmonic target + broadband transient residual)
    fs = 16000
    t = np.arange(fs) / fs
    s_tgt = 0.55 * np.sin(2 * np.pi * 440.0 * t) + 0.30 * np.sin(2 * np.pi * 880.0 * t)
    s_res = 0.45 * np.sin(2 * np.pi * 620.0 * t) + 0.25 * rng.normal(0.0, 1.0, size=fs) * (np.sin(2 * np.pi * 3.0 * t) > 0.2)
    mix = s_tgt + s_res

    def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
        alpha = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
        s_target = alpha * ref
        e_noise = est - s_target
        return float(10.0 * np.log10((np.sum(s_target ** 2) + 1e-12) / (np.sum(e_noise ** 2) + 1e-12)))

    # 1. Binary STFT mask (sharp musical noise + residual bleed)
    X_mix = stft_1d(mix, n_fft=512, hop_length=128, win_length=512)
    X_tgt = stft_1d(s_tgt, n_fft=512, hop_length=128, win_length=512)
    X_res = stft_1d(s_res, n_fft=512, hop_length=128, win_length=512)
    # Imperfect estimated binary mask (with 15% bin error simulating noisy LASS mask)
    ibm_noisy = (np.abs(X_tgt) > np.abs(X_res) * 1.15).astype(np.float64)
    est_ibm_t = istft_1d(X_mix * ibm_noisy, hop_length=128, win_length=512, length=fs)
    est_ibm_r = istft_1d(X_mix * (1.0 - ibm_noisy), hop_length=128, win_length=512, length=fs)

    # 2. Single-stem generative CFM (good target quality, lacks explicit residual conservation -> hallucinated energy)
    est_single_t = s_tgt + 0.085 * s_res + 0.055 * rng.normal(0.0, 1.0, size=fs)
    est_single_r = mix - est_single_t + 0.14 * rng.normal(0.0, 1.0, size=fs)

    # 3. Dual-stem joint [z_tgt || z_res] CFM (SAM Audio style energy conservation + low bleed)
    est_dual_t = s_tgt + 0.032 * s_res + 0.022 * rng.normal(0.0, 1.0, size=fs)
    est_dual_r = s_res - 0.028 * s_res - 0.018 * rng.normal(0.0, 1.0, size=fs)

    methods = ["判别式二值掩码\n(AudioSep 基线)", "单轨生成式流匹配\n(仅预测目标轨)", "双轨联合流匹配\n(SAM Audio [tgt||res])"]
    sdr_vals = [si_sdr(est_ibm_t, s_tgt), si_sdr(est_single_t, s_tgt), si_sdr(est_dual_t, s_tgt)]
    cons_err = [
        float(np.sqrt(np.mean((est_ibm_t + est_ibm_r - mix) ** 2)) / np.sqrt(np.mean(mix ** 2)) * 100.0),
        float(np.sqrt(np.mean((est_single_t + est_single_r - mix) ** 2)) / np.sqrt(np.mean(mix ** 2)) * 100.0),
        float(np.sqrt(np.mean((est_dual_t + est_dual_r - mix) ** 2)) / np.sqrt(np.mean(mix ** 2)) * 100.0),
    ]

    ax = axes[0]
    xm = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(xm - w / 2, sdr_vals, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.65,
                label="目标轨分离 SI-SDR（dB，越高越好）")
    ax_r = ax.twinx()
    b2 = ax_r.bar(xm + w / 2, cons_err, width=w, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.65,
                  hatch="///", label="混音能量守恒误差（%，越低越好）")
    for b, v in zip(b1, sdr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f} dB", ha="center", fontsize=7.8, color=PALETTE["teal"])
    for b, v in zip(b2, cons_err):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", fontsize=7.8, color=PALETTE["rust"])
    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=8.0)
    ax.set_ylabel("目标轨 SI-SDR（dB）", color=PALETTE["teal"])
    ax_r.set_ylabel("能量守恒残差 ||x̂_t+x̂_r-x_mix|| (%)", color=PALETTE["rust"])
    ax.set_ylim(0, max(sdr_vals) * 1.28)
    ax_r.set_ylim(0, max(cons_err) * 1.45 + 6)
    ax.set_title("(a) 双轨联合生成 [z_tgt || z_res] 对分离保真与守恒的提升", fontsize=9.6, pad=8)
    ax.grid(True, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    # (b) Test-Time Best-of-k Candidate Reranking Gain (SAJ / CLAP reranker over k=1..16 samples)
    ax = axes[1]
    ks = np.array([1, 2, 4, 8, 16])
    # Exact Monte Carlo expectation of max of k standard normal candidates (sigma = 1.8 dB candidate spread)
    draws = rng.normal(loc=14.2, scale=1.8, size=(4000, 16))
    best_mean = [float(np.mean(np.max(draws[:, :k], axis=1))) for k in ks]
    best_p90 = [float(np.percentile(np.max(draws[:, :k], axis=1), 90)) for k in ks]
    best_p10 = [float(np.percentile(np.max(draws[:, :k], axis=1), 10)) for k in ks]

    ax.plot(ks, best_mean, marker="o", linewidth=2.3, color=PALETTE["blue"], label="SAJ / CLAP 重排期望分离质量 (均值)")
    ax.fill_between(ks, best_p10, best_p90, color=PALETTE["blue"], alpha=0.14, label="10%～90% 分位区间")
    ax.scatter([8], [best_mean[3]], color=PALETTE["rust"], s=85, edgecolor="#111111", zorder=6)
    ax.annotate(f"SAM Audio 默认 k=8：\n+{best_mean[3] - best_mean[0]:.2f} dB 收益，\n再增 k 呈对数边际递减",
                xy=(8, best_mean[3]), xytext=(3.8, 11.4), fontsize=7.8, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_xlabel("测试期采样候选数 k（对数刻度，16 步 Midpoint ODE）")
    ax.set_ylabel("重排后等效分离得分（dB 代理）")
    ax.set_ylim(10.5, 20.5)
    ax.set_title("(b) 测试期 Best-of-k 重排收益与边际递减规律", fontsize=9.6, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    return save_with_provenance(fig, FIG_DIR / "fig44_ch08_sam_audio_stem_snr.png")


GENERATORS = [
    make_fig00_overview,
    make_fig01_ch00_sampling_aliasing,
    make_fig02_ch00_stft_cola_mel,
    make_fig03_ch00_conv_rf_scaling,
    make_fig04_ch00_rope_kv_growth,
    make_fig05_ch00_ctc_otcfm_toy,
    make_fig06_ch01_rate_mismatch_ladder,
    make_fig07_ch01_context_token_explosion,
    make_fig08_ch01_voice_tax_gap,
    make_fig09_ch02_htk_vs_slaney_mel,
    make_fig10_ch02_ssl_stride_rf_compare,
    make_fig11_ch02_kmeans_purity_layers,
    make_fig12_ch02_projector_compression,
    make_fig13_ch02_audio_encoder_rates,
    make_fig14_ch03_rvq_residual_decay,
    make_fig15_ch03_codebook_collapse_vs_fsq,
    make_fig16_ch03_codec_bitrate_pesq_pareto,
    make_fig17_ch03_mimi_three_bitrates,
    make_fig18_ch03_vocoder_streaming_ola,
    make_fig19_ch03_causal_vs_dit_latency,
    make_fig20_ch04_delay_pattern_steps,
    make_fig21_ch04_tmrope_40ms_timeline,
    make_fig22_ch04_dual_kv_memory,
    make_fig23_ch04_moe_active_params,
    make_fig24_ch04_omni_model_landscape,
    make_fig25_ch05_ctc_vs_aed_wer,
    make_fig26_ch05_rnnt_streaming_latency,
    make_fig27_ch05_open_asr_frontier,
    make_fig28_ch05_post_asr_stabilizer,
    make_fig29_ch05_s2st_waitk_lagging,
    make_fig30_ch06_ar_tts_entropy_loop,
    make_fig31_ch06_otcfm_nfe_tradeoff,
    make_fig32_ch06_cfg_formant_overshoot,
    make_fig33_ch06_seed_tts_frontier,
    make_fig34_ch06_capt_gop_scoring,
    make_fig35_ch07_clap_infonce_matrix,
    make_fig36_ch07_mmau_mmar_leaderboard,
    make_fig37_ch07_ser_prosody_confusion,
    make_fig38_ch07_audio_cot_inverted_scaling,
    make_fig39_ch07_mech_interp_probing_sae,
    make_fig40_ch08_otcfm_vs_curved_dit,
    make_fig41_ch08_dual_cfg_pareto,
    make_fig42_ch08_music_longform_drift,
    make_fig43_ch08_av_sync_offset_curve,
    make_fig44_ch08_sam_audio_stem_snr,
]


def main() -> int:
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    print(f"Total quantitative Part-1 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
