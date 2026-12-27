#!/usr/bin/env python3
"""Deterministic quantitative figures generator (Part 1: fig00 .. fig44, excluding retired fig05).

Generates all 44 Part-1 quantitative figures for Overview and Chapters 0–8
(Phase 1: fig00–fig24 for Ch 0–4; Phase 2: fig25–fig44 for Ch 5–8).
Self-contained: imports only standard libraries, numpy, matplotlib, Pillow,
codes.chapters.ch00.core.math_foundations, and codes.chapters.ch00.quickstart_demo.

Usage (from repository root):
    .venv/bin/python scripts/make_quant_part1.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.core.math_foundations import (
    cfg_velocity,
    conv1d_receptive_field,
    delay_pattern_schedule,
    fsq_quantize,
    hann_window,
    hz_to_mel_htk,
    istft_1d,
    kv_cache_bytes,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz_htk,
    pcm_sqnr_db,
    rope_1d,
    rvq_encode_decode,
    stft_1d,
    tmrope_3d_position_ids,
    vq_quantize,
)
from codes.chapters.ch00.io_contracts import (
    strict_json_loads,
    validate_report_destination,
)
from codes.chapters.ch00.quickstart_demo import (
    _fit_kmeans_deterministic,
    run_quickstart,
    synthesize_vowel_sequence,
)
from scripts.quant_style import (
    DEFAULT_DPI,
    DEFAULT_MIN_FONT_PT,
    PALETTE,
    PANEL_BG,
    PAPER_BG,
    add_better_corner,
    add_takeaway_suptitle as _qs_add_takeaway_suptitle,
    audit_figure_typography,
    configure_quant_rcparams,
    finalize_figure,
    prepare_print_layout,
    save_figure_png,
    style_dual_axis,
)

FIG_DIR = ROOT / "figures"
PART1_SUMMARY_PATH = ROOT / "reports" / "quant_part1_data.json"
SCRIPT_REL = "scripts/make_quant_part1.py"
GENERATOR_INPUT_PATHS = (
    "codes/chapters/ch00/core/math_foundations.py",
    "codes/chapters/ch00/io_contracts.py",
    "codes/chapters/ch00/quickstart_demo.py",
    "scripts/make_quant_part1.py",
    "scripts/quant_style.py",
)

_COLLECTED_REPORTS: list[dict[str, Any]] = []


def configure_fonts() -> None:
    configure_quant_rcparams()


def add_takeaway_suptitle(
    fig: plt.Figure,
    text: str,
    *,
    fontsize: float = 11.5,
    y: float = 0.978,
    max_chars_per_line: int | None = None,
):
    """Wrap quant_style.add_takeaway_suptitle with width-aware line budget."""
    if max_chars_per_line is None:
        max_chars_per_line = max(58, int(round(float(fig.get_figwidth()) * 6.2)))
    return _qs_add_takeaway_suptitle(
        fig,
        text,
        fontsize=fontsize,
        y=y,
        max_chars_per_line=max_chars_per_line,
    )


def _compute_generator_inputs() -> dict[str, str]:
    return {
        rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        for rel in GENERATOR_INPUT_PATHS
    }


def _chapter_for_stem(stem: str) -> str:
    match = re.search(r"_(ch\d{2})_", stem)
    return match.group(1) if match else "ch00"


def _report_rel_for_png(png_name: str) -> tuple[str, str]:
    stem = Path(png_name).stem
    chapter = _chapter_for_stem(stem)
    report_stem = f"figure{stem[3:]}" if stem.startswith("fig") else stem
    return chapter, f"codes/chapters/{chapter}/reports/{report_stem}.json"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float in report metrics: {val}")
        return round(val, 8)
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"Unsupported type in report metrics: {type(obj).__name__}")


def save_with_provenance(
    fig: plt.Figure,
    out_path: Path,
    metrics: dict[str, Any],
    *,
    seed: int | None = None,
    script_rel: str = SCRIPT_REL,
) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    finalize_figure(fig, min_font_pt=DEFAULT_MIN_FONT_PT)
    typo_issues = audit_figure_typography(fig, min_font_pt=DEFAULT_MIN_FONT_PT)
    if typo_issues:
        plt.close(fig)
        raise RuntimeError(
            f"Typography audit failed for {out_path.name}: " + "; ".join(typo_issues)
        )

    chapter, report_rel = _report_rel_for_png(out_path.name)
    gen_inputs = _compute_generator_inputs()
    if out_path.name.startswith("fig26_"):
        from scripts.asr_plot_data import INPUTS
        gen_inputs.update({rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in INPUTS})
    if out_path.name.startswith("fig34_"):
        rel = "codes/chapters/ch06/core/tts_align_prosody.py"
        gen_inputs[rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    script_sha256 = gen_inputs[script_rel]
    script_digest16 = script_sha256[:16]

    report_payload = {
        "schema_version": 1,
        "figure": out_path.name,
        "chapter": chapter,
        "seed": seed,
        "source_script": script_rel,
        "source_script_sha256": script_sha256,
        "generator_inputs": gen_inputs,
        "metrics": _sanitize_json(metrics),
    }
    report_text = json.dumps(report_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    strict_json_loads(report_text)
    report_bytes = report_text.encode("utf-8")
    report_digest = hashlib.sha256(report_bytes).hexdigest()

    report_path = ROOT / report_rel
    validate_report_destination(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    metadata = {
        "FigureFilename": out_path.name,
        "SourceScript": script_rel,
        "SourceScriptDigest": script_digest16,
        "SourceScriptSHA256": script_sha256,
        "GeneratorInputs": json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")),
        "NumericalReport": report_rel,
        "NumericalReportDigest": report_digest,
    }
    prepare_print_layout(fig, concept=False)
    save_figure_png(
        fig,
        out_path,
        dpi=DEFAULT_DPI,
        metadata=metadata,
        tight=True,
        facecolor=PAPER_BG,
        close=True,
        palette_quantize="auto",
    )

    _COLLECTED_REPORTS.append({
        "figure": out_path.name,
        "chapter": chapter,
        "seed": seed,
        "report": report_rel,
        "report_sha256": report_digest,
    })
    return out_path


# ---------------------------------------------------------------------------
# Overview: fig00
# ---------------------------------------------------------------------------

def make_fig00_overview() -> Path:
    res = run_quickstart(seed=2026)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.85))
    fig.subplots_adjust(wspace=0.36, top=0.79)
    add_takeaway_suptitle(fig, "全书核心矛盾：须将语音压缩 6,000 倍，方能迈入类人实时对话")

    # (a) Modality Rate Mismatch Ladder (log scale)
    ax = axes[0]
    labels = ["原始 PCM\n(24 kHz)", "Log-Mel\n(100 Hz)", "SSL 编码\n(50 Hz)", "神经 Codec\n(12.5 Hz)", "人类口语\n(≈4 tok/s)"]
    rates = [24000.0, 100.0, 50.0, 12.5, 4.0]
    colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"]]
    bars = ax.barh(labels[::-1], rates[::-1], color=colors[::-1], edgecolor="#222222", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 550000.0)
    ax.set_xlabel("时间单元速率（单位/秒，对数刻度）", fontsize=9.6)
    ax.set_title("(a) 音频到文本的模态速率鸿沟", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")
    for bar, val in zip(bars, rates[::-1]):
        ax.text(val * 1.35, bar.get_y() + bar.get_height() / 2, f"{val:g}", va="center", fontsize=8.8)
    add_better_corner(ax, "down-right", "← 越短越适合大模型", xy=(0.975, 0.04))

    # (b) 25 Hz RVQ Rate-Distortion Curve from quickstart_demo
    ax = axes[1]
    qs = [r["Q"] for r in res["rvq_rows"]]
    bps = [r["bitrate_bps"] for r in res["rvq_rows"]]
    snrs = [r["mel_snr_db"] for r in res["rvq_rows"]]
    ax.plot(bps, snrs, marker="o", linewidth=2.2, markersize=7, color=PALETTE["blue"], label=r"25 Hz RVQ ($K=4$)")
    for q, b, s in zip(qs, bps, snrs):
        offs = (-10, 14) if q == 1 else ((-16, 13) if q in (2, 3) else (-6, 12))
        ax.annotate(f"$Q={q}$\n({s:.2f} dB)", (b, s), textcoords="offset points", xytext=offs, ha="center", fontsize=8.5)
    ax.set_xlabel("离散码率（bps）", fontsize=9.6)
    ax.set_ylabel("梅尔频谱重建 SNR（dB）", fontsize=9.6)
    ax.set_ylim(max(0.0, min(snrs) - 1.8), max(snrs) + 3.8)
    ax.set_xlim(10, 232)
    ax.set_title("(b) 25 Hz 多级 RVQ 码率–保真权衡", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.6, frameon=True)
    add_better_corner(ax, "up-left", "↖ 低码率 + 高保真更优")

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
            ax.text(left + val / 2, 0, f"{name}\n{val}", ha="center", va="center", color="#FFFFFF", fontsize=8.0)
        left += val
    cas_total = left

    left = 0.0
    for name, val, col in dup_parts:
        ax.barh(["原生全双工\n(320 ms)"], [val], left=left, color=col, edgecolor="#222222", linewidth=0.6, height=0.42)
        left += val
    dup_total = left
    speedup = cas_total / dup_total
    ax.annotate("网络 80", xy=(1110, 0.21), xytext=(1190, 0.44), ha="center", va="center",
                fontsize=8.0, color=PALETTE["plum"],
                arrowprops={"arrowstyle": "-", "color": PALETTE["plum"], "lw": 0.9})
    ax.text(355, 1, f"320 ms（快 {speedup:.2f}×）", va="center", fontsize=8.8, color=PALETTE["teal"])
    ax.axvline(200, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
    ax.text(235, 0.57, "人类停顿约 200 ms", va="center", fontsize=8.3, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF8", "edgecolor": PALETTE["rust"], "linewidth": 0.7})
    dup_handles = [
        Patch(facecolor=col, edgecolor="#222222", linewidth=0.55, label=f"{name} {val}")
        for name, val, col in dup_parts
    ]
    ax.legend(handles=dup_handles, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, fontsize=8.0,
              frameon=True, facecolor="#FFFFFF", title="原生全双工分段（ms）", title_fontsize=8.0,
              columnspacing=0.6, handlelength=0.9, handletextpad=0.32, borderpad=0.35)
    ax.set_xlim(0, 1340)
    ax.set_ylim(-0.45, 2.08)
    ax.set_xlabel("端到端语音延迟 V2V（ms）", fontsize=9.6)
    ax.set_title("(c) 级联 vs. 原生全双工延迟分解（典型预算示意）", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")
    add_better_corner(ax, "left", "← 更低", xy=(0.018, 0.82))

    metrics = {
        "modality_ladder_rates_hz": dict(zip(["pcm_24k", "log_mel", "ssl", "neural_codec", "spoken_text"], rates)),
        "rvq_rows": res["rvq_rows"],
        "cascaded_v2v_ms": cas_total,
        "duplex_v2v_ms": dup_total,
        "v2v_speedup": speedup,
    }
    return save_with_provenance(fig, FIG_DIR / "fig00_omni_overview.png", metrics, seed=2026)


# ---------------------------------------------------------------------------
# Chapter 0: fig01 .. fig05
# ---------------------------------------------------------------------------

def make_fig01_ch00_sampling_aliasing() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "采样率不足引发高频折返混叠，每增加 1 bit 位深换取 +6.02 dB 动态范围")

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
            label=r"真实高频信号 $f = 6.5\,\mathrm{kHz}$")
    ax.plot(t_cont * 1e3, x_alias, color=PALETTE["rust"], linewidth=2.1, linestyle="--",
            label=r"混叠伪影 $f_{\mathrm{alias}} = 1.5\,\mathrm{kHz}$")
    ax.scatter(t_8k * 1e3, x_8k, color=PALETTE["teal"], edgecolor="#111111", s=46, zorder=5,
               label=r"$f_s = 8\,\mathrm{kHz}$ 采样点（$f_{\mathrm{Nyq}} = 4\,\mathrm{kHz}$）")
    ax.text(0.50, -1.24, "采样点完全重合：机器无法区分 6.5 kHz 真音与 1.5 kHz 伪影",
            ha="center", va="center", fontsize=8.1, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "linewidth": 0.65})
    ax.set_xlabel("时间（ms）")
    ax.set_ylabel("归一化幅值")
    ax.set_ylim(-1.44, 1.84)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("(a) 欠采样混叠折返：6.5 kHz 折叠为 1.5 kHz", fontsize=10.4, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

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
            label=r"理论值 $6.02B + 1.76\,\mathrm{dB}$")
    ax.scatter(bits, sqnr_emp, color=PALETTE["rust"], marker="s", s=40, zorder=5,
               label="均匀量化实测 SQNR")

    callouts = [
        (8, pcm_sqnr_db(8), "8-bit 电话\n49.9 dB", (14, -30)),
        (16, pcm_sqnr_db(16), "16-bit PCM\n98.1 dB", (-64, 18)),
        (24, pcm_sqnr_db(24), "24-bit 母带\n146.3 dB", (-82, -22)),
    ]
    for b, val, txt, offs in callouts:
        ax.annotate(txt, (b, val), textcoords="offset points", xytext=offs, fontsize=8.3,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFDF8", "edgecolor": PALETTE["slate"], "linewidth": 0.7},
                    arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.8})

    ax.text(17.5, 42.0, "每 +1 bit ≈ +6.02 dB", ha="center", fontsize=8.3, color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "linewidth": 0.65})
    add_better_corner(ax, "down-right", "↑ 动态范围越高越好")
    ax.set_xlabel(r"PCM 量化位深 $B$（bits/sample）")
    ax.set_ylabel("满幅正弦信号 SQNR（dB）")
    ax.set_xlim(3, 25.5)
    ax.set_ylim(15, 168)
    ax.set_title("(b) 均匀 PCM 位深与理论/实测动态范围", fontsize=10.4, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True)

    metrics = {
        "f_true_hz": f_true,
        "f_s_hz": 8000.0,
        "f_nyq_hz": 4000.0,
        "f_alias_hz": f_alias,
        "sample_points_alias_max_diff": float(np.max(np.abs(x_8k - (-np.sin(2.0 * np.pi * f_alias * t_8k))))),
        "bits": bits.tolist(),
        "sqnr_theoretical_db": sqnr_theo.tolist(),
        "sqnr_empirical_db": sqnr_emp.tolist(),
        "sqnr_max_abs_diff_db": float(np.max(np.abs(sqnr_theo - sqnr_emp))),
    }
    return save_with_provenance(fig, FIG_DIR / "fig01_ch00_sampling_aliasing.png", metrics)


def make_fig02_ch00_stft_cola_mel() -> Path:
    wav = synthesize_vowel_sequence(sample_rate=16000, duration_s=2.56)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    fig.subplots_adjust(wspace=0.35, top=0.81)
    add_takeaway_suptitle(fig, "WOLA 仅需 NOLA (W₂>0) 即达机器零重建，75% 重叠退化为免除法常数 COLA")

    # (a) Periodic Hann NOLA (>0) vs 75% strict squared-window COLA & ISTFT round-trip error
    ax = axes[0]
    wl = 400
    win = hann_window(wl, periodic=True)
    cola_stats: dict[str, dict[str, float]] = {}
    for hop, col, ls, lbl in [
        (100, PALETTE["teal"], "-", r"75% 重叠 ($H=100$, COLA 常数 $1.50$)"),
        (160, PALETTE["blue"], "--", r"60% 重叠 ($H=160$, NOLA $W_2>0$)"),
        (200, PALETTE["rust"], ":", r"50% 重叠 ($H=200$, NOLA $[0.5,1.0]$)"),
    ]:
        n_frames = 12
        out_len = wl + hop * (n_frames - 1)
        wsum = np.zeros(out_len)
        for ell in range(n_frames):
            wsum[ell * hop : ell * hop + wl] += win * win
        t_ms = np.arange(out_len) / 16.0
        ax.plot(t_ms, wsum, color=col, linestyle=ls, linewidth=1.9, label=lbl)
        mid = wsum[wl : out_len - wl]
        cola_stats[f"H_{hop}"] = {"min": float(np.min(mid)), "max": float(np.max(mid)), "mean": float(np.mean(mid))}

    spec = stft_1d(wav, n_fft=400, hop_length=160, win_length=400)
    rec = istft_1d(spec, hop_length=160, win_length=400, length=wav.size)
    interior = slice(400, wav.size - 400)
    err_rms = float(np.sqrt(np.mean((wav[interior] - rec[interior]) ** 2)))
    ax.text(0.03, 0.78, f"WOLA 归一化 (H=160)\n内部 RMS 误差: {err_rms:.1e}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFDF8", "edgecolor": PALETTE["teal"], "linewidth": 0.8})
    ax.annotate("仅绘 12 帧：步长小\n故 ≈90 ms 先达右边界", xy=(80.5, 1.22), xytext=(145.0, 1.94),
                ha="right", va="top", fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.65})
    ax.set_xlabel("时间（ms）")
    ax.set_ylabel(r"窗平方叠加和 $\sum_{\ell} w^2[n - \ell H]$")
    ax.set_xlim(0, 148)
    ax.set_ylim(-0.08, 3.08)
    ax.set_title("(a) Hann 平方窗 NOLA (>0) 与 75% COLA", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) HTK 40-bin Mel filterbank subset
    ax = axes[1]
    fb = mel_filterbank(16000, n_fft=512, n_mels=40)
    freqs = np.linspace(0.0, 8000.0, 257)
    colors_cyc = [PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"], PALETTE["plum"]]
    for idx, m in enumerate(range(0, 40, 3)):
        ax.plot(freqs / 1000.0, fb[m], color=colors_cyc[idx % len(colors_cyc)], linewidth=1.25)
    ax.set_xlabel(r"物理频率 $f$（kHz）")
    ax.set_ylabel("三角滤波器响应权重")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 1.26)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.annotate("低频窄带宽\n高分辨共振峰", xy=(0.8, 1.0), xytext=(1.35, 1.08), fontsize=8.1,
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.85})
    ax.annotate("高频宽带宽\n对数压缩", xy=(6.15, 0.96), xytext=(4.45, 1.08), fontsize=8.1,
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.85})
    ax.set_title("(b) 40 通道 HTK 梅尔组（隔 3 抽 1 示意）", fontsize=10.2, pad=8)
    ax.grid(True)

    # (c) Log-Mel power spectrogram of the 4-vowel trajectory
    ax = axes[2]
    lm = log_mel_spectrogram(wav, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    vmin_lm, vmax_lm = float(np.percentile(lm, 8)), float(np.percentile(lm, 99))
    im = ax.imshow(lm, origin="lower", aspect="auto", cmap="cividis",
                   extent=[0.0, 2.56, 0, 40], vmin=vmin_lm, vmax=vmax_lm)
    for xpos, vowel in [(0.28, "/a/"), (0.98, "/i/"), (1.68, "/u/"), (2.30, "/e/")]:
        ax.text(xpos, 35.5, vowel, color="#FFFFFF", ha="center", va="center", fontsize=9.2,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#1C1E21", "alpha": 0.65, "edgecolor": "none"})
    ax.annotate("F1/F2 共振峰亮带", xy=(0.98, 21.5), xytext=(1.42, 27.5), fontsize=8.1, color="#FFFFFF",
                arrowprops={"arrowstyle": "->", "color": "#FFFFFF", "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#1C1E21", "alpha": 0.72, "edgecolor": "none"})
    ax.set_xlabel("时间（s）")
    ax.set_ylabel("梅尔频带索引（0～39）")
    ax.set_title("(c) 四元音轨迹 Log-Mel 谱（100 Hz）", fontsize=10.3, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\ln$ 能量", fontsize=8.6)

    metrics = {
        "cola_interior_window_sq_sum": cola_stats,
        "stft_istft_interior_rms_error": err_rms,
        "mel_filterbank_shape": list(fb.shape),
        "log_mel_shape": list(lm.shape),
        "log_mel_p08": vmin_lm,
        "log_mel_p99": vmax_lm,
    }
    return save_with_provenance(fig, FIG_DIR / "fig02_ch00_stft_cola_mel.png", metrics, seed=2026)


def make_fig03_ch00_conv_rf_scaling() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.85))
    fig.subplots_adjust(wspace=0.46, top=0.81)
    add_takeaway_suptitle(fig, "步长连乘成倍放大后期感受野，主流流式音频前端正收敛于 80 ms 单帧步长")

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
    ax.plot(x_idx, hrf_ms, marker="o", linewidth=2.2, color=PALETTE["blue"], label=r"HuBERT 7-CNN 感受野 $R_\ell$")
    ax.plot(x_idx, hs_ms, marker="s", linewidth=2.0, linestyle="--", color=PALETTE["teal"], label=r"HuBERT 累积步长 $S_\ell$")
    ax.plot(x_idx, drf_ms, marker="^", linewidth=2.2, linestyle="-.", color=PALETTE["rust"],
            label=r"空洞卷积 ($d=1,\dots,32,\ S=2$) 感受野")
    ax.annotate(r"$R_7 = 400$ 样本" + "\n(25.0 ms)", xy=(7, hrf_ms[-1]), xytext=(4.3, 28.8), fontsize=8.4,
                color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.95})
    ax.annotate(r"$S_7 = 320$ 样本" + "\n(20.0 ms = 50 Hz)", xy=(7, hs_ms[-1]), xytext=(2.7, 17.8), fontsize=8.4,
                color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95})
    ax.annotate(f"$d=32$: {drf_ms[-1]:.1f} ms\n(步长仅 0.125 ms)", xy=(7, drf_ms[-1]), xytext=(5.25, 2.2), fontsize=8.2,
                color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95})
    ax.set_xlabel(r"卷积层深度 $\ell$")
    ax.set_ylabel("时间跨度（ms @ 16 kHz）")
    ax.set_xticks(x_idx)
    ax.set_xlim(0.75, 7.35)
    ax.set_ylim(0, 41)
    ax.set_title("(a) 步长压缩 vs. 空洞扩张的感受野演化", fontsize=10.4, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # (b) Real front-ends: Cumulative Stride (ms) vs Pre-Attention Local Receptive Field (ms)
    # EnCodec-24k & Mimi 25 Hz 10-layer pre-attention SEANet include stem k=7, 4x res(k=3), and tail k=3:
    # EnCodec-24k: S=320 (13.33 ms), R=1438 (59.92 ms); Mimi SEANet (25 Hz): S=960 (40.00 ms), R=4280 (178.33 ms)
    ax = axes[1]
    s_enc, rf_enc = conv1d_receptive_field([
        (7, 1, 1),
        (3, 1, 1), (4, 2, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ])
    s_q25_mel, rf_q25_mel = conv1d_receptive_field([(3, 2, 1), (3, 2, 1)])
    s_aut_mel, rf_aut_mel = conv1d_receptive_field([(3, 2, 1), (3, 2, 1), (3, 2, 1)])
    s_mimi, rf_mimi = conv1d_receptive_field([
        (7, 1, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (12, 6, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ])
    names = [
        "Log-Mel (10 ms)",
        "EnCodec-24k (75 Hz)",
        "HuBERT/WavLM (50 Hz)",
        "Qwen2.5-Omni (25 Hz)",
        "Mimi 前10层 (25→12.5 Hz)",
        "AuT (12.5 Hz)",
        "ZipCodec (6.25 Hz)",
    ]
    strides_ms = [10.0, s_enc / 24.0, hs_ms[-1], s_q25_mel * 10.0, s_mimi / 24.0, s_aut_mel * 10.0, 160.0]
    rfs_ms = [25.0, rf_enc / 24.0, hrf_ms[-1], 25.0 + (rf_q25_mel - 1) * 10.0, rf_mimi / 24.0, 25.0 + (rf_aut_mel - 1) * 10.0, 240.0]
    y = np.arange(len(names))
    h = 0.36
    b1 = ax.barh(y + h / 2, strides_ms, height=h, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
                 label=r"帧步长 $\Delta t = 1/f_r$（最小缓冲延迟）")
    b2 = ax.barh(y - h / 2, rfs_ms, height=h, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.6,
                 hatch="///", label="局部卷积感受野（进入注意力前）")
    for bar in b1:
        w = bar.get_width()
        ax.text(w + 4.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ms", va="center", fontsize=8.1)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 4.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ms", va="center", fontsize=8.1, color="#7A5616")
    add_better_corner(ax, "right", "← 步长越短流式延迟越低", xy=(0.975, 0.42))
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.6)
    ax.set_xlim(0, 315)
    ax.set_xlabel("时间尺度（ms）")
    ax.set_title("(b) 七大主流音频前端步长与局部感受野对比", fontsize=10.3, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    metrics = {
        "layers": x_idx.tolist(),
        "hubert_rf_ms": hrf_ms,
        "hubert_stride_ms": hs_ms,
        "dilated_rf_ms": drf_ms,
        "dilated_stride_ms": ds_ms,
        "frontends": [
            {"name": n, "stride_ms": s, "local_rf_ms": r}
            for n, s, r in zip(names, strides_ms, rfs_ms)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig03_ch00_conv_rf_scaling.png", metrics)


def make_fig04_ch00_rope_kv_growth() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.85))
    fig.subplots_adjust(wspace=0.32, top=0.81)
    add_takeaway_suptitle(fig, "固定向量的 RoPE 内积随距离起伏，降帧率与 GQA 联合将 KV 缓存压至 1/16")

    # (a) 1D RoPE relative inner product decay vs distance Delta m
    ax = axes[0]
    d_head = 128
    q0 = np.ones(d_head, dtype=np.float64) / math.sqrt(d_head)
    k0 = np.ones(d_head, dtype=np.float64) / math.sqrt(d_head)
    lags = np.arange(0, 256)
    rope_samples: dict[str, dict[str, float]] = {}
    for base, col, ls, lbl in [
        (10000.0, PALETTE["rust"], "-", r"RoPE $B_{\mathrm{rope}} = 10{,}000$（经典 4k 窗口）"),
        (100000.0, PALETTE["ochre"], "--", r"RoPE $B_{\mathrm{rope}} = 100{,}000$（中长上下文）"),
        (1000000.0, PALETTE["blue"], "-.", r"RoPE $B_{\mathrm{rope}} = 10^6$（长音频扩展）"),
    ]:
        q_rot = rope_1d(q0, 0, base=base)
        dots = [float(np.dot(q_rot, rope_1d(k0, int(dm), base=base))) for dm in lags]
        ax.plot(lags, dots, color=col, linestyle=ls, linewidth=1.9, label=lbl)
        rope_samples[f"base_{int(base)}"] = {
            f"lag_{dm}": dots[dm] for dm in (0, 32, 64, 128, 255)
        }
    ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    ax.axvline(250, color=PALETTE["slate"], linewidth=1.0, linestyle=":")
    ax.text(246, -0.14, "250 步 ≈ 20 s\n(@ 12.5 Hz)", ha="right", va="bottom", fontsize=8.0, color=PALETTE["slate"])
    ax.text(118, 0.14, r"128 步处，增大基数也可降低内积", ha="center", fontsize=8.2, color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.65})
    ax.set_xlabel(r"相对位置距离 $\Delta m$（token 步）")
    ax.set_ylabel(r"归一化旋转内积 $(\mathbf{R}(0)\mathbf{q})^\top (\mathbf{R}(\Delta m)\mathbf{k})$")
    ax.set_xlim(0, 258)
    ax.set_ylim(-0.22, 1.18)
    ax.set_title(r"(a) 1D RoPE 相对距离衰减与频率基数 $B_{\mathrm{rope}}$ 效应", fontsize=10.3, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    # (b) KV Cache growth (GiB) vs Audio Duration (1..60 min) for 32L, d_h=128, BF16, B=1
    ax = axes[1]
    mins = np.linspace(1.0, 60.0, 60)
    secs = mins * 60.0
    configs = [
        (r"50 Hz + MHA ($H_{\mathrm{kv}}=32$)", "50hz_mha32", 50.0, 32, PALETTE["rust"], "-", "o"),
        (r"50 Hz + GQA-4 ($H_{\mathrm{kv}}=8$)", "50hz_gqa8", 50.0, 8, PALETTE["ochre"], "--", "s"),
        (r"12.5 Hz + MHA ($H_{\mathrm{kv}}=32$)", "12p5hz_mha32", 12.5, 32, PALETTE["plum"], "-.", "^"),
        (r"12.5 Hz + GQA-4 ($H_{\mathrm{kv}}=8$)", "12p5hz_gqa8", 12.5, 8, PALETTE["teal"], "-", "D"),
    ]
    kv_summary: dict[str, dict[str, float]] = {}
    for lbl, key, hz, h_kv, col, ls, mk in configs:
        gib = [kv_cache_bytes(32, h_kv, 128, int(round(s * hz)), batch_size=1, bytes_per_elem=2) / (1024 ** 3)
               for s in secs]
        ax.plot(mins, gib, color=col, linestyle=ls, linewidth=2.0, marker=mk, markevery=10, markersize=5, label=lbl)
        kv_summary[key] = {"10m_gib": gib[9], "30m_gib": gib[29], "60m_gib": gib[59]}

    ax.axhline(24.0, color="#333333", linestyle=":", linewidth=1.2)
    ax.text(59.0, 25.0, "单卡 24 GiB VRAM 红线", ha="right", fontsize=8.2, color="#333333")
    ax.annotate("≈17 分钟即爆\n单卡显存！", xy=(16.8, 24.0), xytext=(2.4, 30.2), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.annotate("两线完全重合\n(4× 降帧率 ≡ 4× GQA)", xy=(38.0, 13.9), xytext=(29.5, 17.6), ha="center", fontsize=8.1, color=PALETTE["plum"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["plum"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F8F3FA", "edgecolor": PALETTE["plum"], "lw": 0.65})
    add_better_corner(ax, "down-right", "↓ 显存越低越好", xy=(0.975, 0.20))
    ax.set_xlabel(r"连续音频上下文时长（分钟，$B=1$，32 层 BF16）")
    ax.set_ylabel("KV Cache 显存占用（GiB）")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 50)
    ax.set_title("(b) 帧率压缩与 GQA 对长音频 KV 显存的联合降本", fontsize=10.3, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "d_head": d_head,
        "rope_inner_products": rope_samples,
        "kv_cache_gib_b1_32l_bf16": kv_summary,
    }
    return save_with_provenance(fig, FIG_DIR / "fig04_ch00_rope_kv_growth.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 1: fig06 .. fig08
# ---------------------------------------------------------------------------

def make_fig06_ch01_rate_mismatch_ladder() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.95))
    fig.subplots_adjust(wspace=0.34, top=0.81)
    add_takeaway_suptitle(fig, "语音到文本存在 6,000 倍速率鸿沟，12.5 Hz 成为低延迟流式甜点")

    # (a) 9-rung Modality Rate Mismatch Ladder (verified r1_02 §0 table)
    ax = axes[0]
    rungs = [
        ("口语文本 BPE", 4.0, PALETTE["rust"]),
        ("变帧率 VFR (FlexiCodec)", 4.5, PALETTE["rust"]),
        ("超低帧率 (Zip/TaDiCodec)", 6.25, PALETTE["ochre"]),
        ("主流流式 (Mimi/Qwen3)", 12.5, PALETTE["teal"]),
        ("语义 Codec (S3 Tokenizer)", 25.0, PALETTE["teal"]),
        ("语音 SSL (HuBERT/Whisper)", 50.0, PALETTE["blue"]),
        ("Log-Mel 谱 (10 ms 帧移)", 100.0, PALETTE["blue"]),
        ("展平 8-RVQ (EnCodec 75 Hz)", 600.0, PALETTE["plum"]),
        ("原始波形 PCM (24 kHz)", 24000.0, PALETTE["slate"]),
    ]
    labels = [r[0] for r in rungs]
    rates = [r[1] for r in rungs]
    cols = [r[2] for r in rungs]
    bars = ax.barh(labels, rates, color=cols, edgecolor="#222222", linewidth=0.65)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 320000.0)
    for bar, val in zip(bars, rates):
        ax.text(val * 1.28, bar.get_y() + bar.get_height() / 2, f"{val:g} /s", va="center", fontsize=8.4)
    ax.set_xlabel("时间单元速率（单位/秒，对数刻度）")
    ax.set_title("(a) 九级音频–文本速率阶梯（6,000×）", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")
    add_better_corner(ax, "down-right", "← 越左序列越短")

    # (b) Triangle Trade-off: Frame Rate f_r vs Min Frame Buffering Delay 1/f_r
    ax = axes[1]
    fr_curve = np.geomspace(2.5, 110.0, 200)
    delay_curve = 1000.0 / fr_curve
    ax.plot(fr_curve, delay_curve, color=PALETTE["slate"], linewidth=1.8, linestyle="--",
            label=r"物理下界 $T_{\mathrm{frame}} = 1/f_r$")

    pts = [
        (5.0, 200.0, "U-Codec\n5 Hz (200 ms)", PALETTE["rust"], (6.6, 224.0)),
        (6.25, 160.0, "ZipCodec / TaDiCodec\n6.25 Hz (160 ms)", PALETTE["ochre"], (9.0, 169.0)),
        (12.5, 80.0, "流式甜点\nMimi / Qwen3-Omni (80 ms)", PALETTE["teal"], (15.5, 118.0)),
        (25.0, 40.0, "S3 Tokenizer / Qwen2.5\n25 Hz (40 ms)", PALETTE["blue"], (3.5, 14.0)),
        (50.0, 20.0, "HuBERT / Whisper\n50 Hz (20 ms)", PALETTE["plum"], (26.5, 45.0)),
        (75.0, 13.33, "EnCodec\n75 Hz (13.3 ms)", PALETTE["slate"], (52.0, 86.0)),
    ]
    ax.axvspan(10.0, 15.5, color=PALETTE["teal"], alpha=0.11)
    ax.text(12.4, 286.0, "10–15 Hz\n流式甜点", ha="center", va="top", fontsize=8.0, color=PALETTE["teal"])
    for x, y, txt, col, txt_xy in pts:
        ax.scatter([x], [y], color=col, edgecolor="#111111", s=64, zorder=5)
        ax.annotate(txt, (x, y), textcoords="data", xytext=txt_xy, fontsize=8.0,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.85},
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFDF8", "edgecolor": col, "linewidth": 0.7})
    ax.axhline(200.0, color=PALETTE["rust"], linestyle=":", linewidth=1.1)
    ax.text(28.0, 208.0, "人类自然对话停顿 ≈200 ms", fontsize=8.2, color=PALETTE["rust"])
    add_better_corner(ax, "up-right", "↙ 低延迟 + 短序列平衡", xy=(0.975, 0.84))
    ax.set_xscale("log")
    ax.set_xlim(3.2, 142.0)
    ax.set_ylim(0, 305)
    ax.set_xlabel(r"离散帧率 $f_r$（Hz，对数刻度）")
    ax.set_ylabel(r"单帧最小缓冲延迟 $1/f_r$（ms）")
    ax.set_title("(b) 帧率压缩与单帧延迟的双曲线制约", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    metrics = {
        "rungs": [{"label": r[0], "rate_hz": r[1]} for r in rungs],
        "max_to_min_ratio": rates[-1] / rates[0],
        "operating_points": [
            {"label": p[2].replace("\n", " "), "frame_rate_hz": p[0], "min_delay_ms": p[1]}
            for p in pts
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig06_ch01_rate_mismatch_ladder.png", metrics)


def make_fig07_ch01_context_token_explosion() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.15))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "帧率高 10 倍则序列长 10 倍，标准自注意力算力随之暴涨 100 倍")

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
        ("人类口语文本 BPE (≈4.0 tok/s)", 4.0, PALETTE["slate"], ":", None),
    ]
    for lbl, r, col, ls, mk in series:
        ax.plot(dur_m, dur_s * r, color=col, linestyle=ls, linewidth=1.95,
                marker=mk, markevery=25 if mk else None, markersize=5, label=lbl)

    ax.axvline(10.0, color=PALETTE["slate"], linestyle="--", linewidth=1.05, alpha=0.8)
    ax.scatter([10.0, 10.0], [360000.0, 7500.0], color=[PALETTE["rust"], PALETTE["teal"]],
               edgecolor="#111111", s=42, zorder=6)
    ax.annotate("10 分钟锚点：\nEnCodec 36 万 (爆 128k)\nvs. Mimi 仅 7,500",
                xy=(10.0, 360000.0), xytext=(0.42, 6.2e5), fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.axhline(32768, color="#444444", linestyle=":", linewidth=1.1)
    ax.text(0.185, 43500, "32k 常规窗口", fontsize=8.1, color="#333333",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.94})
    ax.axhline(131072, color=PALETTE["rust"], linestyle=":", linewidth=1.1)
    ax.text(0.185, 165000, "128k 长窗上限", fontsize=8.1, color=PALETTE["rust"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10.0 / 60.0, 1.0, 10.0, 60.0])
    ax.set_xticklabels(["10秒", "1分钟", "10分钟", "60分钟"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(10 / 60.0, 64.0)
    ax.set_ylim(25, 5.5e6)
    ax.set_xlabel("音频时长（对数刻度）")
    ax.set_ylabel(r"输入序列长度 $L$（tokens，对数刻度）")
    ax.set_title("(a) 不同表示下的上下文 token 爆炸曲线", fontsize=10.3, pad=8)
    ax.grid(True, which="major")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=8.0, frameon=True)
    add_better_corner(ax, "down-right", "↓ 序列越短越省窗口")

    # (b) Quadratic Attention FLOPs multiplier relative to spoken text (4.0 tok/s)
    ax = axes[1]
    names = ["BPE 文本\n(4.0 Hz)", "ZipCodec\n(6.25 Hz)", "AuT / Mimi\n(12.5 Hz)",
             "S3Tok\n(25 Hz)", "Whisper\n(50 Hz)", "EnCodec 展平\n(600 Hz)"]
    rates = np.array([4.0, 6.25, 12.5, 25.0, 50.0, 600.0])
    mult = (rates / 4.0) ** 2
    cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["ochre"], PALETTE["plum"], PALETTE["rust"]]
    xtick_labels = [*names[:-1], "EnCodec\n展平\n(600 Hz)"]
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, mult, color=cols, edgecolor="#222222", linewidth=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xtick_labels)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 2.2e5)
    for bar, m in zip(bars, mult):
        lbl = f"{m:.1f}×" if m < 100 else f"{m:,.0f}×"
        ax.text(bar.get_x() + bar.get_width() / 2, m * 1.30, lbl, ha="center", va="bottom", fontsize=8.4)
    add_better_corner(ax, "left", "↓ 算力倍率越低越省")
    ax.set_ylabel(r"自注意力 $\mathcal{O}(L^2)$ 计算倍率（相对 BPE 文本）")
    ax.set_title("(b) 序列膨胀引发的二次注意力算力倍率", fontsize=10.3, pad=8)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.grid(True, axis="y")

    metrics = {
        "tokens_by_duration": [
            {"label": lbl, "rate_hz": r, "tokens_1m": r * 60.0, "tokens_10m": r * 600.0, "tokens_60m": r * 3600.0}
            for lbl, r, *_ in series
        ],
        "quadratic_flops_multipliers": [
            {"name": n.replace("\n", " "), "rate_hz": float(r), "flops_mult_vs_text": float(m)}
            for n, r, m in zip(names, rates, mult)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig07_ch01_context_token_explosion.png", metrics)


def make_fig08_ch01_voice_tax_gap() -> Path:
    """Verified VERA (arXiv:2509.26542) and Big-Bench Audio (arXiv:2512.23808, r2_02) Voice Tax data."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "原生端到端语音存在显著“语音税”，复杂推理较纯文本暴跌 26～69 个百分点")

    # (a) VERA + GPT-4o 2024 Big-Bench Audio Text vs Native Voice
    ax = axes[0]
    cats = ["VERA 竞赛数学", "Big-Bench Audio\nGPT-4o (2024 基线)"]
    text_scores = [74.8, 92.0]
    voice_scores = [6.1, 66.0]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, text_scores, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7,
                label="等价文本推理准确率 (%)")
    b2 = ax.bar(x + w / 2, voice_scores, width=w, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.7,
                hatch="///", label="原生端到端语音准确率 (%)")
    for bar, val in zip(b1, text_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontsize=8.8)
    for bar, val in zip(b2, voice_scores):
        kw = (
            {"va": "bottom", "zorder": 8,
             "bbox": {"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 1.0}}
            if val < 12.0 else {}
        )
        y_pos = val + 0.9 if val < 12.0 else val + 1.8
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.1f}%", ha="center", fontsize=8.8, **kw)

    ax.annotate("$-68.7\\,\\mathrm{pp}$\n语音税断崖", xy=(0 + w / 2, 16.5), xytext=(0.20, 62.0), ha="center",
                fontsize=8.3, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.25},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("$-26.0\\,\\mathrm{pp}$\n语音落差", xy=(1 + w / 2, 73.5), xytext=(1.22, 95.0), ha="center",
                fontsize=8.3, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.25},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    # Restrict 10% VERA streaming baseline strictly to the left pair
    ax.hlines(10.0, -0.42, 0.42, color=PALETTE["ochre"], linestyle=":", linewidth=1.6, zorder=3)
    ax.annotate("VERA 低延迟\n流式基线 (≈10%)", xy=(0.38, 10.0), xytext=(0.50, 26.0), ha="center",
                fontsize=8.0, color=PALETTE["ochre"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["ochre"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFDF8", "edgecolor": PALETTE["ochre"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_xlim(-0.52, 1.56)
    ax.set_ylim(0, 118)
    ax.set_ylabel("任务准确率（%）")
    ax.set_title("(a) VERA 与 Big-Bench 经典语音税落差", fontsize=10.3, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    add_better_corner(ax, "up", "↑ 越高越好")

    # (b) Controlled Open-Weight & Frontier S2T vs S2S on Big-Bench Audio
    ax = axes[1]
    models = ["MiMo-Audio\n7B", "Gemini 2.5\nFlash", "Kimi-Audio\n7B", "Qwen2.5\nOmni-7B", "Step-Audio\n2-mini-7B"]
    s2t = [72.9, 70.2, 59.4, 54.2, 50.9]
    s2s = [60.2, 67.2, 51.0, 53.6, 47.5]
    x2 = np.arange(len(models))
    w2 = 0.35
    b_s2t = ax.bar(x2 - w2 / 2, s2t, width=w2, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7,
                   label="Speech-to-Text (S2T)")
    b_s2s = ax.bar(x2 + w2 / 2, s2s, width=w2, color=PALETTE["ochre"], alpha=0.88, edgecolor="#222222", linewidth=0.7,
                   hatch="//", label="Speech-to-Speech (S2S)")
    for b, v, v_other in zip(b_s2t, s2t, s2s):
        dx_l = -0.05 if abs(v - v_other) < 2.0 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + dx_l, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.2)
    for xi, (b, v, a) in enumerate(zip(b_s2s, s2s, s2t)):
        dx_r = 0.05 if abs(v - a) < 2.0 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + dx_r, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.2)
        gap = v - a
        ax.text(xi, max(a, v) + 7.4, f"{gap:+.1f} pp", ha="center", fontsize=8.0, color=PALETTE["rust"],
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.5})
    ax.set_xticks(x2)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Big-Bench Audio 准确率（%）")
    ax.set_title("(b) 同框架 S2T vs. S2S 语音输出损耗", fontsize=10.3, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    add_better_corner(ax, "up-left", "↑ 越高越好")

    metrics = {
        "voice_tax_benchmarks": [
            {"benchmark": c.replace("\n", " "), "text_pct": t, "voice_pct": v, "drop_pp": v - t}
            for c, t, v in zip(cats, text_scores, voice_scores)
        ],
        "s2t_vs_s2s_bigbench_audio": [
            {"model": m.replace("\n", " "), "s2t_pct": a, "s2s_pct": b, "gap_pp": b - a}
            for m, a, b in zip(models, s2t, s2s)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig08_ch01_voice_tax_gap.png", metrics)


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
        enorm = 2.0 / max(right - left, 1e-12)
        fb[m] = tri * enorm
    return fb


def make_fig09_ch02_htk_vs_slaney_mel() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.85))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "HTK 与 Slaney 梅尔标度混用会引入超 10 dB 的高频能量谱倾斜")

    # (a) Normalized Mel warp curves HTK vs Slaney
    ax = axes[0]
    f = np.linspace(0.0, 8000.0, 400)
    m_htk = hz_to_mel_htk(f)
    m_htk_norm = m_htk / m_htk[-1]
    m_slaney = _hz_to_mel_slaney(f)
    m_slaney_norm = m_slaney / m_slaney[-1]

    ax.plot(f / 1000.0, m_htk_norm, color=PALETTE["blue"], linewidth=2.2,
            label=r"HTK 标度 $2595\log_{10}(1 + f/700)$")
    ax.plot(f / 1000.0, m_slaney_norm, color=PALETTE["rust"], linewidth=2.2, linestyle="--",
            label=r"Slaney 标度 ($<1\,\mathrm{kHz}$ 线性, $\geq 1\,\mathrm{kHz}$ 对数)")
    ax.axvline(1.0, color=PALETTE["teal"], linestyle=":", linewidth=1.3)
    ax.text(1.18, 0.24, "1.0 kHz 分段拐点\n(librosa / Whisper 默认 Slaney)", fontsize=8.4, color=PALETTE["teal"])
    ax.set_xlabel(r"物理频率 $f$（kHz）")
    ax.set_ylabel(r"归一化梅尔坐标 $m(f) / m(8\,\mathrm{kHz})$")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(a) HTK vs. Slaney 频率映射曲线对比", fontsize=10.4, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # (b) Filterbank energy gain per band (HTK unit-peak vs Slaney area-normalized)
    ax = axes[1]
    fb_htk = mel_filterbank(16000, 512, n_mels=40)
    fb_sla = _mel_filterbank_slaney(16000, 512, n_mels=40)
    g_htk = fb_htk.sum(axis=1)
    g_htk_db = 10.0 * np.log10(g_htk / g_htk[0])
    g_sla = fb_sla.sum(axis=1)
    g_sla_db = 10.0 * np.log10(g_sla / g_sla[0])
    bands = np.arange(40)

    ax.axhline(0.0, color=PALETTE["teal"], linestyle=":", linewidth=1.15)
    ax.text(38.5, -1.65, "理想白噪声平坦基线 = 0 dB", ha="right", fontsize=8.1, color=PALETTE["teal"])
    ax.plot(bands, g_htk_db, color=PALETTE["blue"], linewidth=2.1, marker="o", markevery=5, markersize=5,
            label="HTK 等峰高滤波器（高频带宽变宽 → 能量抬升）")
    ax.plot(bands, g_sla_db, color=PALETTE["rust"], linewidth=2.1, linestyle="--", marker="s", markevery=5, markersize=5,
            label="Slaney 等面积归一化（白噪声平坦响应）")
    ax.annotate("混用导致 $>10\\,\\mathrm{dB}$\n高频谱倾斜陷阱", xy=(35, g_htk_db[35]), xytext=(14, 7.6), fontsize=8.3,
                color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel(r"梅尔通道索引 $m$（0～39）")
    ax.set_ylabel("相对第 0 通道白噪声增益（dB）")
    ax.set_xlim(0, 39)
    ax.set_ylim(-2.6, 14.2)
    ax.set_title("(b) 等峰高 vs. 等面积归一化的高频增益偏差", fontsize=10.4, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    probe_hz = [1000.0, 2000.0, 4000.0, 8000.0]
    metrics = {
        "normalized_mel_warp": {
            f"{int(hz)}Hz": {
                "htk": float(hz_to_mel_htk(np.array(hz)) / m_htk[-1]),
                "slaney": float(_hz_to_mel_slaney(np.array(hz)) / m_slaney[-1]),
            }
            for hz in probe_hz
        },
        "htk_band39_gain_db": float(g_htk_db[-1]),
        "slaney_band39_gain_db": float(g_sla_db[-1]),
        "max_band_gain_diff_db": float(np.max(np.abs(g_htk_db - g_sla_db))),
    }
    return save_with_provenance(fig, FIG_DIR / "fig09_ch02_htk_vs_slaney_mel.png", metrics)


def make_fig10_ch02_ssl_stride_rf_compare() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.85))
    fig.subplots_adjust(wspace=0.32, top=0.81)
    add_takeaway_suptitle(fig, "前端卷积步长决定流式缓冲延迟，局部感受野普遍比步长宽 1.25～4.49 倍")

    s_hub, rf_hub = conv1d_receptive_field([(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)])
    s_whisp_ms, rf_whisp_ms = 20.0, 65.0
    s_aut_mel, rf_aut_mel = conv1d_receptive_field([(3, 2, 1), (3, 2, 1), (3, 2, 1)])
    s_aut_ms, rf_aut_ms = s_aut_mel * 10.0, 25.0 + (rf_aut_mel - 1) * 10.0
    s_enc, rf_enc = conv1d_receptive_field([
        (7, 1, 1),
        (3, 1, 1), (4, 2, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ])
    s_mimi, rf_mimi = conv1d_receptive_field([
        (7, 1, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (12, 6, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ])

    models = ["EnCodec\n24k", "HuBERT /\nWavLM", "Whisper\nMel+2Conv",
              "FastConf.\nAuT 8×", "Mimi\nSEANet"]
    strides = [s_enc / 24.0, s_hub / 16.0, s_whisp_ms, s_aut_ms, s_mimi / 24.0]
    rfs = [rf_enc / 24.0, rf_hub / 16.0, rf_whisp_ms, rf_aut_ms, rf_mimi / 24.0]
    ratios = [r / s for r, s in zip(rfs, strides)]

    ax = axes[0]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, strides, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7,
                label=r"累积帧步长 $\Delta t$（ms）")
    b2 = ax.bar(x + w / 2, rfs, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7,
                hatch="///", label=r"进入注意力前纯卷积感受野 $R$（ms）")
    for b, v in zip(b1, strides):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.1f}", ha="center", fontsize=8.2)
    for b, v in zip(b2, rfs):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.1f}", ha="center", fontsize=8.2)
    add_better_corner(ax, "left", "↓ 步长越短最小延迟越低", xy=(0.025, 0.72))
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.6)
    ax.set_ylim(0, 235)
    ax.set_ylabel("时间长度（ms）")
    ax.set_title("(a) 典型编码器卷积前端步长与感受野精确计算", fontsize=10.2, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    ax = axes[1]
    cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["ochre"], PALETTE["teal"], PALETTE["rust"]]
    bars = ax.bar(models, ratios, color=cols, edgecolor="#222222", linewidth=0.7)
    ax.axhline(1.0, color=PALETTE["rust"], linestyle="--", linewidth=1.2)
    ax.annotate(r"无重叠下界 $R/\Delta t = 1$", xy=(1.55, 1.0), xytext=(1.55, 3.85), ha="center",
                fontsize=8.3, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFDF8", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.text(2.85, 4.78, "高重叠 = 相邻帧计算冗余更高", ha="center", fontsize=8.2, color=PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F6F4EE", "edgecolor": PALETTE["slate"], "lw": 0.65})
    for b, r in zip(bars, ratios):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.09, f"{r:.2f}×", ha="center", fontsize=8.5)
    ax.set_ylim(0, 5.25)
    ax.set_ylabel(r"帧间重叠因子 $R / \Delta t$（倍）")
    ax.set_title("(b) 卷积重叠度：相邻帧共享上下文比例", fontsize=10.2, pad=8)
    ax.tick_params(axis="x", labelsize=8.6)
    ax.grid(True, axis="y")

    metrics = {
        "architectures": [
            {"name": m.replace("\n", " "), "stride_ms": s, "receptive_field_ms": r, "overlap_ratio": rt}
            for m, s, r, rt in zip(models, strides, rfs, ratios)
        ]
    }
    return save_with_provenance(fig, FIG_DIR / "fig10_ch02_ssl_stride_rf_compare.png", metrics)


def make_fig11_ch02_kmeans_purity_layers() -> Path:
    """Deterministic pure-NumPy synthetic multi-layer probing & k-means purity experiment."""
    rng = np.random.default_rng(2026)
    # 12 synthetic phonemes x 4 speakers x 15 utterances = 720 embeddings in 4D
    n_ph, n_spks, n_per = 12, 4, 15
    angles = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    ph_centers = np.column_stack([
        2.4 * np.cos(angles),
        2.4 * np.sin(angles),
        1.3 * np.cos(2.0 * angles),
        1.1 * np.sin(3.0 * angles),
    ])
    spk_shifts = np.array([
        [1.6, -0.7, 1.0, 1.4],
        [-1.5, 0.8, -0.9, 1.3],
        [1.1, 1.3, -0.6, -1.5],
        [-1.2, -1.4, 0.7, -1.2],
    ])
    y_ph = np.repeat(np.arange(n_ph), n_spks * n_per)
    y_spk = np.tile(np.repeat(np.arange(n_spks), n_per), n_ph)
    noise = 0.78 * rng.standard_normal((y_ph.size, 4))

    def cluster_purity_and_mse(x: np.ndarray, labels: np.ndarray, k: int, seed_offset: int) -> tuple[float, float]:
        best_mse = 1e18
        best_idx = None
        for trial in range(3):
            r = np.random.default_rng(2026 + seed_offset * 13 + trial)
            cb = _fit_kmeans_deterministic(x, k=k, rng=r, iters=15)
            idx, qv = vq_quantize(x, cb)
            mse = float(np.mean((x - qv) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_idx = idx
        assert best_idx is not None
        correct = sum(
            int(np.max(np.bincount(labels[best_idx == c])))
            for c in range(k)
            if np.any(best_idx == c)
        )
        return correct / labels.size, best_mse

    layers = np.arange(1, 13)
    phon_pur, spk_pur = [], []
    for ell in layers:
        alpha_spk = float(1.45 * np.exp(-0.38 * (ell - 1))) + (0.65 * ((ell - 9) / 3.0) ** 1.25 if ell > 9 else 0.0)
        alpha_noise = 1.20 - 0.56 * math.sin(math.pi * min(ell, 11) / 14.0) + (0.35 * ((ell - 9) / 3.0) ** 1.2 if ell > 9 else 0.0)
        x_ell = ph_centers[y_ph] + alpha_spk * spk_shifts[y_spk] + alpha_noise * noise
        pp, _ = cluster_purity_and_mse(x_ell, y_ph, k=16, seed_offset=int(ell) * 7)
        sp, _ = cluster_purity_and_mse(x_ell, y_spk, k=16, seed_offset=int(ell) * 7 + 3)
        phon_pur.append(100.0 * pp)
        spk_pur.append(100.0 * sp)

    x_best = ph_centers[y_ph] + 0.16 * spk_shifts[y_spk] + 0.80 * noise
    ks = [4, 8, 16, 32, 64, 128]
    p_best, dist_best = [], []
    for ki, k in enumerate(ks):
        pp, mse = cluster_purity_and_mse(x_best, y_ph, k=k, seed_offset=200 + ki * 19)
        p_best.append(100.0 * pp)
        dist_best.append(mse)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.85))
    fig.subplots_adjust(wspace=0.35, top=0.81)
    add_takeaway_suptitle(fig, "语音编码器中深层音素纯度呈倒 U 形达峰，词表 K 增大至 16 后呈边际饱和")

    ax = axes[0]
    ax.plot(layers, phon_pur, color=PALETTE["blue"], marker="o", linewidth=2.2, label="音素聚类纯度（倒 U 形语义峰）")
    ax.plot(layers, spk_pur, color=PALETTE["rust"], marker="s", linestyle="--", linewidth=2.1, label="说话人聚类纯度（浅层高、末层回升）")
    ax.axvspan(6, 9, color=PALETTE["teal"], alpha=0.12, label="HuBERT / WavLM 常用蒸馏中深层区")
    ax.annotate("末层回归掩码声学目标\n音素纯度回落", xy=(12, phon_pur[-1]), xytext=(8.2, 19.0),
                fontsize=8.1, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.65})
    ax.set_xlabel(r"合成编码器层数 $\ell$（12 音素分层探测）")
    ax.set_ylabel(r"$k$-means 聚类纯度（%，$K=16$）")
    ax.set_xticks(layers)
    ax.set_ylim(12, 108)
    ax.set_title("(a) 分层表征分工：浅层声学 vs. 中深层音素纯度", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(ks, p_best, color=PALETTE["teal"], marker="o", linewidth=2.2, label="音素纯度 (%，左轴)")
    l2 = ax2.plot(ks, dist_best, color=PALETTE["ochre"], marker="^", linestyle="--", linewidth=2.0, label="量化均方失真 MSE (右轴)")
    ax.annotate("K ≥ 16 纯度趋于饱和\n(12 类合成音素，再增 K 主降误差)", xy=(32, p_best[3]), xytext=(18.5, 86.5),
                fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.65})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"$k$-means 聚类数 $K$（对数刻度，对应码率 $50\log_2 K\,\mathrm{bps}$）")
    ax.set_ylabel("音素纯度（%，↑ 越高越好）", color=PALETTE["teal"])
    ax2.set_ylabel("潜空间量化 MSE（↓ 越低越好）", color=PALETTE["ochre"])
    ax.set_ylim(22, 102)
    ax2.set_ylim(0, max(dist_best) * 1.28)
    ax.set_title(r"(b) 聚类词表大小 $K$ 对纯度饱和与量化误差的影响", fontsize=10.2, pad=8)
    ax.grid(True)
    style_dual_axis(ax, ax2, PALETTE["teal"], PALETTE["ochre"])
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "layers": layers.tolist(),
        "phoneme_purity_pct": phon_pur,
        "speaker_purity_pct": spk_pur,
        "k_sweep": ks,
        "k_sweep_purity_pct": p_best,
        "k_sweep_mse": dist_best,
    }
    return save_with_provenance(fig, FIG_DIR / "fig11_ch02_kmeans_purity_layers.png", metrics, seed=2026)


def make_fig12_ch02_projector_compression() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.85), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.81)
    add_takeaway_suptitle(fig, "跨模态投影器压缩音频帧率，可将 LLM Prefill 自注意力算力直降 4～278 倍")

    projs = [
        ("原始 Whisper 输出\n(50 Hz, 1×)", 50.0, PALETTE["slate"]),
        ("Stride-2 Pool\nQwen2-Audio (25 Hz)", 25.0, PALETTE["blue"]),
        ("8×Conv / Stack-4\nAuT / Voxtral (12.5 Hz)", 12.5, PALETTE["teal"]),
        ("5× MLP 压缩\nMiniCPM-o 4.5 (10 Hz)", 10.0, PALETTE["teal"]),
        ("Stack-8 SwiGLU\nUltravox (6.25 Hz)", 6.25, PALETTE["ochre"]),
        ("C-Former / CIF\nX-LLM (≈3.2 Hz 自适应)", 3.2, PALETTE["plum"]),
        ("Window Q-Former\nSALMONN (≈3.0 Hz)", 3.0, PALETTE["rust"]),
    ]
    labels = [p[0] for p in projs]
    rates = np.array([p[1] for p in projs])
    tok_min = rates * 60.0
    attn_save = (50.0 / rates) ** 2
    cols = [p[2] for p in projs]

    ax = axes[0]
    bars = ax.barh(labels[::-1], tok_min[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65)
    for b, val in zip(bars, tok_min[::-1]):
        ax.text(val + 60, b.get_y() + b.get_height() / 2, f"{val:,.0f} tok/min", va="center", fontsize=8.4)
    add_better_corner(ax, "down-right", "← 越左序列越紧凑")
    ax.set_xlim(0, 4150)
    ax.set_xticks([0, 1000, 2000, 3000, 4000])
    ax.set_xlabel("每分钟送入 LLM 的音频 token 数（tokens / 60 s）")
    ax.set_title("(a) 七种前缀投影方案的 token 压缩量", fontsize=10.3, pad=8)
    ax.grid(True, axis="x")

    ax = axes[1]
    bars2 = ax.barh(labels[::-1], attn_save[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65, hatch="///")
    ax.set_xscale("log")
    ax.set_xlim(0.85, 1800)
    ax.set_xticks([1, 10, 100, 1000])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for b, val in zip(bars2, attn_save[::-1]):
        ax.text(val * 1.18, b.get_y() + b.get_height() / 2, f"{val:.1f}×", va="center", fontsize=8.4)
    add_better_corner(ax, "up-right", "→ 越右省算力越多")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_xlabel("LLM Prefill 自注意力 FLOPs 节省倍率（对数刻度）")
    ax.set_title("(b) 相对 50 Hz 原始序列的二次注意力算力降本", fontsize=10.3, pad=8)
    ax.grid(True, axis="x")

    metrics = {
        "projectors": [
            {"name": lbl.replace("\n", " "), "rate_hz": float(r), "tokens_per_min": float(tm), "attn_flops_saving_x": float(sv)}
            for lbl, r, tm, sv in zip(labels, rates, tok_min, attn_save)
        ]
    }
    return save_with_provenance(fig, FIG_DIR / "fig12_ch02_projector_compression.png", metrics)


def make_fig13_ch02_audio_encoder_rates() -> Path:
    """Verified audio encoder native vs LLM interface rates from r1_02 Table 1, r2_03 & 2026-12 updates."""
    fig, ax = plt.subplots(figsize=(11.8, 5.95))
    fig.subplots_adjust(top=0.83, bottom=0.18)
    add_takeaway_suptitle(fig, "主流流式接口收敛于 12.5 Hz，前沿连续/超低帧率已下探至 7.5 Hz 并破 6.25 Hz 悬崖")
    encoders = [
        ("Whisper-v3 / turbo", 50.0, 50.0, "非因果 30s 填充"),
        ("HuBERT / WavLM", 50.0, 50.0, "非因果 7-CNN"),
        ("w2v-BERT 2.0", 50.0, 50.0, "24L Conformer"),
        ("Qwen2.5-Omni Enc", 50.0, 25.0, "2s 分块注意力"),
        ("MiniCPM-o 4.5 Enc", 50.0, 10.0, "5× MLP 压缩"),
        ("Voxtral Realtime", 50.0, 12.5, "因果 + 4× 帧拼接 MLP"),
        ("FastConformer / Parakeet", 12.5, 12.5, "8× DS-Conv 流式"),
        ("Phi-4-Multimodal Enc", 12.5, 12.5, "8× Conv + 24L Conf."),
        ("Qwen3-Omni AuT", 12.5, 12.5, "8× Conv2D 动态窗"),
        ("VibeVoice (连续 σ-VAE)", 7.5, 7.5, "7.5 Hz 声学+语义双路"),
        ("Ultravox (Whisper+Stack8)", 50.0, 6.25, "8 帧拼接 SwiGLU"),
        ("超低帧率探索 (离线压缩)", 50.0, 3.125, "破 6.25 Hz 悬崖 · 离线 1.6–3.1 Hz"),
    ]
    y = np.arange(len(encoders))
    h = 0.36
    native = [e[1] for e in encoders]
    llm_r = [e[2] for e in encoders]
    notes = [e[3] for e in encoders]

    ax.axvspan(10.0, 15.0, color=PALETTE["teal"], alpha=0.09, zorder=0)
    ax.axvspan(1.6, 6.25, color=PALETTE["rust"], alpha=0.06, zorder=0)
    ax.barh(y + h / 2, native, height=h, color=PALETTE["slate"], alpha=0.72, edgecolor="#222222", linewidth=0.6,
            label="编码器主干原生帧率（Hz）", zorder=2)
    ax.barh(y - h / 2, llm_r, height=h, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
            label="投影进入 LLM 的最终速率（Hz）", zorder=2)
    ax.axvline(12.5, color=PALETTE["teal"], linestyle="--", linewidth=1.35, zorder=3)
    ax.axvline(6.25, color=PALETTE["rust"], linestyle=":", linewidth=1.35, zorder=3)

    for idx, (nr, lr, note) in enumerate(zip(native, llm_r, notes)):
        right_x = max(nr, lr)
        # Keep VibeVoice label cleanly to the right of the 12.5 Hz green dashed line with a white backing box
        if right_x < 12.5:
            ax.plot([right_x + 0.3, 13.4], [idx, idx], color="#777777", linewidth=0.8, zorder=4)
            ax.text(13.8, idx, f"{lr:g} Hz · {note}", va="center", fontsize=8.3, color="#1C1E21", zorder=6,
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.94})
        else:
            ax.text(right_x + 1.2, idx, f"{lr:g} Hz · {note}", va="center", fontsize=8.3, color="#1C1E21", zorder=6)

    ax.text(13.8, 11.95, "12.5 Hz 流式全模态收敛甜点带", fontsize=8.3, color=PALETTE["teal"], zorder=6,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate("前沿突破 6.25 Hz 悬崖\n(离线可平滑探至 1.6–3.1 Hz)",
                xy=(6.25, 11.1), xytext=(44.0, 12.05), ha="left", va="center", fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95}, zorder=6,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    add_better_corner(ax, "up-right", "← 越左序列越短")
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in encoders], fontsize=8.5)
    ax.set_xlim(0, 86)
    ax.set_ylim(-0.65, 13.05)
    ax.set_xlabel("帧率 / token 速率（Hz）")
    ax.set_title("主流语音与通用音频编码器的原生速率 vs. LLM 接口速率（官方论文配置）", fontsize=10.3, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5, frameon=True)

    metrics = {
        "encoders": [
            {"name": e[0], "native_hz": e[1], "llm_hz": e[2], "compression_x": e[1] / e[2]}
            for e in encoders
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig13_ch02_audio_encoder_rates.png", metrics)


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

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.85))
    fig.subplots_adjust(wspace=0.34, top=0.79)
    add_takeaway_suptitle(fig, "RVQ 残差能量呈几何衰减，前两级码本即贡献超半数重建信噪比收益", y=0.985)

    ax = axes[0]
    ax.plot(qs, res_frac, color=PALETTE["rust"], marker="o", linewidth=2.2, markersize=6.5,
            label=r"仿真残差能量比 $\|\mathbf{r}_q\|_2^2 / \|\mathbf{z}\|_2^2$")
    rho = (res_frac[-1] / res_frac[0]) ** (1.0 / 7.0)
    geo = [res_frac[0] * (rho ** (q - 1)) for q in qs]
    ax.plot(qs, geo, color=PALETTE["slate"], linestyle="--", linewidth=1.7,
            label=f"几何衰减包络（每级衰减因子 $\\rho={rho:.2f}$）")
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0])
    ax.set_yticklabels(["1%", "3%", "10%", "30%", "100%"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(qs)
    ax.set_xlabel(r"RVQ 残差级数 $q$（25 Hz, $K=8$, 每级 75 bps）")
    ax.set_ylabel("剩余残差能量占比（对数刻度）")
    ax.set_ylim(0.008, 1.15)
    ax.set_title("(a) RVQ 残差能量随码本深度的几何衰减", fontsize=10.0, pad=8)
    ax.grid(True, which="major", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    add_better_corner(ax, "down-left", "↓ 残差越低重建越准")

    ax = axes[1]
    ax2 = ax.twinx()
    ax2.bar(qs, delta_snrs, width=0.44, color=PALETTE["teal"], alpha=0.34, edgecolor=PALETTE["teal"],
            linewidth=0.85, zorder=2, label=r"单级边际增益 $\Delta\mathrm{SNR}_q$ (dB，右轴)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(qs, snrs, color=PALETTE["blue"], marker="s", linewidth=2.2, zorder=5,
            label="累积梅尔重建 SNR (dB，左轴)")
    for q, s in zip(qs, snrs):
        offs = (23, -16) if q == 1 else (0, 9)
        ax.annotate(f"{s:.1f}", (q, s), textcoords="offset points", xytext=offs, ha="center",
                    fontsize=8.3, color=PALETTE["blue"], fontweight="bold", zorder=6,
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.5, "alpha": 0.96})
    top2_share = 100.0 * (snrs[1] / snrs[-1])
    ax.text(5.8, 7.6, f"前 2 级贡献 {top2_share:.0f}% 累积收益\n后级进入边际递减区", ha="center", fontsize=8.1,
            color=PALETTE["teal"], zorder=6,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.65})
    ax.set_xticks(qs)
    ax.set_xlabel(r"RVQ 级数 $q$")
    ax.set_ylabel("累积重建 SNR（dB，↑ 越高越好）", color=PALETTE["blue"])
    ax2.set_ylabel(r"边际增益 $\Delta\mathrm{SNR}_q$（dB）", color=PALETTE["teal"])
    ax.set_ylim(0, max(snrs) + 5.8)
    ax2.set_ylim(0, max(delta_snrs) * 3.15)
    ax.set_title("(b) 累积信噪比与后级码本的边际收益递减", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    style_dual_axis(ax, ax2, PALETTE["blue"], PALETTE["teal"])
    ax2.patch.set_visible(True)
    ax2.set_facecolor(PANEL_BG)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "q_levels": qs.tolist(),
        "residual_energy_fraction": res_frac,
        "geometric_decay_rho": float(rho),
        "cumulative_snr_db": snrs,
        "marginal_delta_snr_db": delta_snrs,
    }
    return save_with_provenance(fig, FIG_DIR / "fig14_ch03_rvq_residual_decay.png", metrics, seed=2026)


def make_fig15_ch03_codebook_collapse_vs_fsq() -> Path:
    """Deterministic pure-NumPy comparison: Vanilla VQ winner-take-all collapse vs EMA+Reset vs FSQ."""
    rng = np.random.default_rng(2026)
    steps = np.arange(0, 61, 3)
    v_size = 64
    d = 3

    # Realistic codebook collapse regime:
    # Codebook starts spread around origin; encoder latent manifold drifts & contracts during training.
    cb_van = rng.normal(0.0, 1.55, size=(v_size, d))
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
        prog = 1.0 - math.exp(-step / 14.0)
        drift = np.array([3.6 * prog, -2.8 * prog, 2.2 * prog])
        scale = 1.10 - 0.55 * prog
        batch = rng.normal(0.0, scale, size=(512, d)) + drift

        # 1. Vanilla VQ-VAE: starved codes receive no gradient and freeze dead as manifold shifts
        idx_v, _ = vq_quantize(batch, cb_van)
        counts_v = np.bincount(idx_v, minlength=v_size)
        for c in range(v_size):
            if counts_v[c] >= 8:
                m = idx_v == c
                cb_van[c] = 0.72 * cb_van[c] + 0.28 * batch[m].mean(axis=0)

        # 2. EMA + Dead-Code Reset: revives cold/dead codes onto active encoder representations
        idx_e, _ = vq_quantize(batch, cb_ema)
        counts_e = np.bincount(idx_e, minlength=v_size).astype(np.float64)
        ema_n = 0.80 * ema_n + 0.20 * counts_e
        for c in range(v_size):
            m = idx_e == c
            if np.any(m):
                ema_m[c] = 0.80 * ema_m[c] + 0.20 * batch[m].sum(axis=0)
                cb_ema[c] = ema_m[c] / max(ema_n[c], 1e-6)
            if ema_n[c] < 2.5:
                pick = batch[rng.integers(0, batch.shape[0])] + rng.normal(0.0, 0.06, size=d)
                cb_ema[c] = pick
                ema_m[c] = pick * 3.0
                ema_n[c] = 3.0

        # 3. Implicit FSQ (LayerNorm + bounded [4,4,4] grid): zero learnable codebook, shift-invariant
        batch_norm = (batch - batch.mean(axis=0, keepdims=True)) / (batch.std(axis=0, keepdims=True) + 1e-6)
        idx_f, _ = fsq_quantize(batch_norm, levels=[4, 4, 4])

        if step % 3 == 0:
            util_van.append(100.0 * len(np.unique(idx_v)) / v_size)
            util_ema.append(100.0 * len(np.unique(idx_e)) / v_size)
            util_fsq.append(100.0 * len(np.unique(idx_f)) / v_size)
            ent_van.append(norm_entropy(idx_v, v_size))
            ent_ema.append(norm_entropy(idx_e, v_size))
            ent_fsq.append(norm_entropy(idx_f, v_size))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.79)
    add_takeaway_suptitle(fig, "流形漂移下朴素 VQ-VAE 活跃率跌穿 20% 锁死，EMA 重启与隐式 FSQ 守住近 100% 利用率")

    ax = axes[0]
    ax.axhspan(10.0, 20.0, color=PALETTE["rust"], alpha=0.09, zorder=0)
    ax.plot(steps, util_fsq, color=PALETTE["teal"], marker="D", markevery=4, linewidth=2.3,
            label=r"隐式 FSQ ($L=[4,4,4]$, 零码本参数)")
    ax.plot(steps, util_ema, color=PALETTE["blue"], marker="o", markevery=4, linestyle="--", linewidth=2.2,
            label="EMA + 死码重启 (Dead-Code Reset)")
    ax.plot(steps, util_van, color=PALETTE["rust"], marker="x", markevery=4, linestyle="-.", linewidth=2.3,
            label="朴素 VQ-VAE（赢家通吃坍塌）")
    ax.text(61.6, util_fsq[-1] + 2.4, f"FSQ {util_fsq[-1]:.0f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["teal"], fontweight="bold")
    ax.text(61.6, util_ema[-1] - 4.0, f"EMA {util_ema[-1]:.1f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["blue"], fontweight="bold")
    ax.text(61.6, util_van[-1], f"VQ {util_van[-1]:.1f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["rust"], fontweight="bold")
    ax.annotate("死码锁死区 (10%–20%)\n仅少数赢家码字存活",
                xy=(42, util_van[14]), xytext=(36, 35.0), ha="center", va="center",
                fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down-left", "↑ 利用率越高越好", xy=(0.03, 0.04))
    ax.set_xlabel(r"训练迭代步（$V = 64$, batch size 512）")
    ax.set_ylabel("活跃码字利用率（%）")
    ax.set_xlim(-2, 74)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylim(0, 118)
    ax.set_title("(a) 活跃码本利用率演化：坍塌 vs. 重启 vs. FSQ", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.56), fontsize=8.0, frameon=True)

    ax = axes[1]
    ax.plot(steps, ent_fsq, color=PALETTE["teal"], marker="D", markevery=4, linewidth=2.3, label="FSQ 归一化熵")
    ax.plot(steps, ent_ema, color=PALETTE["blue"], marker="o", markevery=4, linestyle="--", linewidth=2.2, label="EMA + 死码重启")
    ax.plot(steps, ent_van, color=PALETTE["rust"], marker="x", markevery=4, linestyle="-.", linewidth=2.3, label="朴素 VQ-VAE（熵同步下坠）")
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.text(61.6, ent_fsq[-1] + 2.2, f"{ent_fsq[-1]:.1f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["teal"], fontweight="bold")
    ax.text(61.6, ent_ema[-1] - 3.6, f"{ent_ema[-1]:.1f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["blue"], fontweight="bold")
    ax.text(61.6, ent_van[-1], f"{ent_van[-1]:.1f}%", ha="left", va="center", fontsize=8.1, color=PALETTE["rust"], fontweight="bold")
    ax.annotate("信息熵骤降约 40 pp\n有效词表容量腰斩",
                xy=(27, ent_van[9]), xytext=(26, 25.0), ha="center", va="center",
                fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down-left", "↑ 越近 100% 越均匀", xy=(0.03, 0.04))
    ax.set_xlabel("训练迭代步")
    ax.set_ylabel(r"归一化码本熵 $H / \ln V$（%）")
    ax.set_xlim(-2, 72)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylim(0, 118)
    ax.set_title("(b) 码本信息熵占比（100% 为均匀使用）", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    metrics = {
        "steps": steps.tolist(),
        "util_vanilla_pct": util_van,
        "util_ema_pct": util_ema,
        "util_fsq_pct": util_fsq,
        "entropy_vanilla_pct": ent_van,
        "entropy_ema_pct": ent_ema,
        "entropy_fsq_pct": ent_fsq,
        "final_util_pct": {"vanilla": util_van[-1], "ema_reset": util_ema[-1], "fsq": util_fsq[-1]},
        "final_entropy_pct": {"vanilla": ent_van[-1], "ema_reset": ent_ema[-1], "fsq": ent_fsq[-1]},
    }
    return save_with_provenance(fig, FIG_DIR / "fig15_ch03_codebook_collapse_vs_fsq.png", metrics, seed=2026)


def make_fig16_ch03_mimi_three_bitrates() -> Path:
    """Mimi results from DualCodec Table 3 E5, SAC Table 1 and Qwen3-TTS Table 4."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.35, top=0.81)
    add_takeaway_suptitle(fig, "加深码本显著拉升 Mimi 重建音质，同 200 tok/s 下 Qwen-TTS-12Hz 凭 +0.33 PESQ 胜出")

    configs = ["Mimi 6-cb\n(0.83 kbps)", "Mimi 8-cb\n(1.10 kbps)", "Mimi 16-cb\n(2.20 kbps)", "Qwen-TTS-12Hz\n(16-cb, 2.20 kbps)"]
    pesq = [1.99, 2.26, 2.88, 3.21]
    utmos = [3.43, 3.63, 3.87, 4.16]
    stoi = [0.89, 0.91, 0.94, 0.96]
    tok_s = [75.0, 100.0, 200.0, 200.0]

    # Only the final pair was evaluated together. No shared reference level.
    ax = axes[0]
    x = np.arange(len(configs))
    w = 0.36
    b1 = ax.bar(x - w / 2, pesq, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7, label="PESQ-WB (信号级, 上限 4.64)")
    b2 = ax.bar(x + w / 2, utmos, width=w, color=PALETTE["teal"], alpha=0.86, edgecolor="#222222", linewidth=0.7, hatch="//", label="UTMOS (感知代理, 上限 5.0)")
    for b, v in zip(b1, pesq):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.09, f"{v:.2f}", ha="center", fontsize=8.4)
    for b, v in zip(b2, utmos):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.09, f"{v:.2f}", ha="center", fontsize=8.4)
    # Place the +0.33 PESQ matched comparison annotation on the left panel where PESQ is actually plotted
    ax.annotate("同表同 200 tok/s：\nQwen-TTS 胜 +0.33 PESQ",
                xy=(3 - w / 2, 3.44), xytext=(1.55, 4.72), ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up-right", "↑ 分数越高越好")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.4)
    ax.set_ylim(0, 5.75)
    ax.set_ylabel("分数（PESQ ≤ 4.64 ｜ UTMOS ≤ 5.0）")
    ax.set_title("(a) 重建分数（前三档独立评测，末两列同表对比）", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) STOI & Token Rate trade-off: scale axes cleanly so ALL red STOI diamonds sit ABOVE the blue bars
    ax = axes[1]
    ax2 = ax.twinx()
    bars = ax.bar(x, tok_s, width=0.46, color=PALETTE["blue"], alpha=0.76, edgecolor="#222222", linewidth=0.7,
                  label="token 速率 (tok/s @ 12.5 Hz，左轴)")
    ax2.plot(x, stoi, color=PALETTE["rust"], marker="D", linestyle="none", markersize=7.5, markeredgecolor="#111111",
             markeredgewidth=0.7, zorder=6, label="STOI 可懂度 (0～1，右轴)")
    for b, t in zip(bars, tok_s):
        ax.text(b.get_x() + b.get_width() / 2, t * 0.48, f"{t:.0f}\ntok/s", ha="center", va="center",
                fontsize=8.3, color="#FFFFFF", fontweight="bold")
    for xi, sv in zip(x, stoi):
        ax2.annotate(f"{sv:.2f}", (xi, sv), textcoords="offset points", xytext=(0, 10), ha="center",
                     fontsize=8.5, color=PALETTE["rust"], fontweight="bold",
                     bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.92})
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.4)
    ax.set_ylim(0, 395)
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax2.set_ylim(0.75, 1.02)
    ax2.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_ylabel("离散 token 总速率（tok/s，左轴）", color=PALETTE["blue"])
    ax2.set_ylabel("短时客观可懂度 STOI（↑ 越高越好，右轴）", color=PALETTE["rust"])
    ax.set_title("(b) token 速率由码本层数决定，STOI 同步提升", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    style_dual_axis(ax, ax2, PALETTE["blue"], PALETTE["rust"])
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True)

    metrics = {
        "matched_pesq_gap": round(pesq[3] - pesq[2], 2),
        "source_rows": [
            "https://arxiv.org/html/2505.13000v1",
            "https://aclanthology.org/2026.acl-long.138.pdf#page=6",
            "https://arxiv.org/html/2601.15621v1",
            "https://arxiv.org/html/2601.15621v1",
        ],
        "configs": [
            {"name": c.replace("\n", " "), "pesq_wb": p, "utmos": u, "stoi": s, "token_rate_hz": t}
            for c, p, u, s, t in zip(configs, pesq, utmos, stoi, tok_s)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig16_ch03_mimi_three_bitrates.png", metrics)


def _codec_pareto_frontier(pairs):
    """Minimize bitrate and maximize score, using the displayed precision."""
    frontier = []
    for rate, score in sorted(pairs, key=lambda pair: (pair[0], -pair[1])):
        if not frontier or score > frontier[-1][1]:
            frontier.append((rate, score))
    return frontier


def make_fig17_ch03_codec_bitrate_pesq_pareto() -> Path:
    """LibriSpeech test-clean bitrate vs PESQ-WB frontier over the displayed snapshot."""
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    fig.subplots_adjust(top=0.84)
    add_takeaway_suptitle(fig, "按图中 18 个 LibriSpeech 配置筛选，码率与 PESQ-WB 的前沿包含 4 个点")

    points = [
        ("MOSS-Audio-Tokenizer (16-cb)", 2.00, 3.41, True, (14, 6), PALETTE["teal"]),
        ("Qwen3-TTS-12Hz (16-cb)", 2.20, 3.21, True, (14, 8), PALETTE["teal"]),
        ("Higgs Audio v2 (25 Hz)", 2.00, 3.11, False, (1.42, 3.16), PALETTE["ochre"]),
        ("MiMo-Audio-Tokenizer (非均匀码本)", 2.25, 3.05, False, (2.68, 3.03), PALETTE["plum"]),
        ("Mimi 16-cb", 2.20, 2.88, True, (14, -4), PALETTE["blue"]),
        ("FireRedTTS-2", 2.20, 2.73, True, (14, -15), PALETTE["teal"]),
        ("EnCodec-6k (75 Hz)", 6.00, 2.72, True, (-42, 18), PALETTE["teal"]),
        ("BigCodec (80 Hz, 1-cb)", 1.04, 2.68, False, (-92, 44), PALETTE["ochre"]),
        ("X-Codec (50 Hz)", 1.00, 2.68, False, (-98, 20), PALETTE["ochre"]),
        ("SpeechTokenizer (50 Hz)", 4.00, 2.60, False, (-84, 18), PALETTE["ochre"]),
        ("DAC-4k (50 Hz)", 4.00, 2.59, False, (-22, -24), PALETTE["ochre"]),
        ("DualCodec (12.5 Hz)", 0.93, 2.54, False, (-118, 4), PALETTE["ochre"]),
        ("X-Codec2 (50 Hz FSQ)", 0.80, 2.43, False, (-52, -28), PALETTE["ochre"]),
        ("XY-Tokenizer (12.5 Hz)", 1.00, 2.41, False, (16, 12), PALETTE["ochre"]),
        ("Mimi 8-cb (1.10 kbps)", 1.10, 2.26, True, (14, -14), PALETTE["blue"]),
        ("WavTokenizer (75 Hz)", 0.90, 2.05, False, (-118, -2), PALETTE["ochre"]),
        ("Mimi 6-cb (0.83 kbps)", 0.83, 1.99, True, (-32, -28), PALETTE["blue"]),
        ("DAC-1k (低码率退化)", 1.00, 1.25, False, (14, -4), PALETTE["ochre"]),
    ]

    pf_x, pf_y = zip(*_codec_pareto_frontier((p[1], p[2]) for p in points))
    ax.axhspan(2.5, 3.68, color=PALETTE["teal"], alpha=0.055, zorder=0)
    ax.text(7.55, 3.63, "PESQ-WB > 2.5 参考区", ha="right", va="top", fontsize=8.2, color=PALETTE["teal"])
    ax.plot(pf_x, pf_y, color=PALETTE["teal"], linestyle="--", linewidth=1.8, alpha=0.85,
            label="LibriSpeech test-clean 码率–PESQ 帕累托前沿", zorder=2)

    # Voxtral Codec (arXiv:2603.25551): 2.14 kbps, 12.5 Hz hybrid 1-VQ + 36-FSQ; evaluated on Expresso (no LS PESQ)
    ax.axvline(2.14, color=PALETTE["rust"], linestyle=":", linewidth=1.35, alpha=0.80, zorder=1)
    fig.subplots_adjust(top=0.84, bottom=0.19)
    fig.text(
        0.50,
        0.025,
        "注：红点线标出 Voxtral Codec（12.5 Hz VQ+FSQ，2.14 kbps）的码率位置；该模型未报告 LibriSpeech PESQ-WB（仅在 Expresso 胜 Mimi 16-cb），故不绘入纵轴散点。",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=PALETTE["rust"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7},
    )

    ax.scatter([], [], color=PALETTE["blue"], marker="s", edgecolor="#111111", s=65,
            label="Mimi 各档独立测量（8 码本取 SAC 表 1）", zorder=2)

    for name, br, pesq, causal, offs, col in points:
        mk = "s" if causal else ("D" if "MiMo" in name else "o")
        sz = 84 if ("MOSS" in name or "Qwen" in name or "Mimi" in name or "MiMo" in name) else 64
        if name.startswith("SpeechTokenizer"):
            ax.scatter([br], [pesq], facecolors="none", edgecolors=col, marker="o", s=148, linewidths=2.0, zorder=6)
        else:
            ax.scatter([br], [pesq], color=col, marker=mk, s=sz, edgecolor="#111111", linewidth=0.8, zorder=5)
        disp_name = "XY-Tokenizer\n(12.5 Hz)" if name == "XY-Tokenizer (12.5 Hz)" else name
        if name in ("Higgs Audio v2 (25 Hz)", "MiMo-Audio-Tokenizer (非均匀码本)"):
            ha_val = "right" if "Higgs" in name else "left"
            ax.annotate(disp_name, (br, pesq), textcoords="data", xytext=offs, ha=ha_val, va="center",
                        fontsize=8.0, color=col if "MiMo" in name else "#1C1E21",
                        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
        else:
            ax.annotate(disp_name, (br, pesq), textcoords="offset points", xytext=offs, fontsize=8.0,
                        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})

    ax.scatter([], [], color=PALETTE["teal"], edgecolor="#111111", marker="s", s=65, label="其他因果流式 Codec (Causal Streaming)")
    ax.scatter([], [], color=PALETTE["ochre"], edgecolor="#111111", marker="o", s=65, label="非流式离线 Codec (Non-Streaming)")
    ax.scatter([], [], color=PALETTE["plum"], edgecolor="#111111", marker="D", s=65, label="非均匀码本 Codec (MiMo 2×1024+18×128)")
    ax.scatter([], [], facecolors="none", edgecolors=PALETTE["ochre"], marker="o", s=110, linewidths=1.9,
               label="空心环 = 重合坐标防遮挡 (SpeechTokenizer 与 DAC-4k)")

    add_better_corner(ax, "up-left", "↖ 左上更优（低码率 + 高音质）")
    ax.set_xscale("log")
    ax.set_xticks([0.6, 0.8, 1.0, 1.5, 2.0, 4.0, 6.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.50, 7.8)
    ax.set_ylim(1.05, 3.70)
    ax.set_xlabel("离散码率 Bitrate（kbps，对数刻度）")
    ax.set_ylabel("宽带语音质量 PESQ-WB（越高越好，上限 4.64）")
    ax.set_title("LibriSpeech test-clean 神经音频 Codec 码率–质量帕累托前沿", fontsize=10.5, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    metrics = {
        "codecs": [
            {"name": n, "bitrate_kbps": br, "pesq_wb": pq, "causal_streaming": c}
            for n, br, pq, c, _, _ in points
        ],
        "pareto_frontier": [{"bitrate_kbps": x, "pesq_wb": y} for x, y in zip(pf_x, pf_y)],
    }
    return save_with_provenance(fig, FIG_DIR / "fig17_ch03_codec_bitrate_pesq_pareto.png", metrics)


def make_fig18_ch03_vocoder_streaming_ola() -> Path:
    """Pure-NumPy streaming boundary click vs Hann OLA vs causal ring-buffer state caching."""
    fs = 24000
    n_total = 960
    t_ms = np.arange(n_total) / (fs / 1000.0)
    clean = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms / 1000.0) + 0.30 * np.sin(2.0 * np.pi * 660.0 * t_ms / 1000.0 + 0.4)

    b = 480
    naive = clean.copy()
    edge = np.exp(-np.arange(48) / 10.0)
    naive[b - 48 : b] *= (1.0 - 0.55 * edge[::-1])
    naive[b : b + 48] = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms[b : b + 48] / 1000.0 + 0.85) * (1.0 - 0.45 * edge)

    ola = clean.copy()
    ov = 96
    fade_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(ov) / ov)
    fade_out = 1.0 - fade_in
    chunk1_ext = clean[b - ov // 2 : b + ov // 2]
    chunk2_ext = 0.65 * np.sin(2.0 * np.pi * 220.0 * t_ms[b - ov // 2 : b + ov // 2] / 1000.0 + 0.25) + \
                 0.30 * np.sin(2.0 * np.pi * 660.0 * t_ms[b - ov // 2 : b + ov // 2] / 1000.0 + 0.45)
    ola[b - ov // 2 : b + ov // 2] = fade_out * chunk1_ext + fade_in * chunk2_ext

    h_filt = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    offline_causal = np.convolve(clean, h_filt, mode="full")[:n_total]
    chunk_a = np.convolve(clean[:b], h_filt, mode="full")[:b]
    ring = clean[b - (len(h_filt) - 1) : b]
    chunk_b_in = np.concatenate([ring, clean[b:]])
    chunk_b = np.convolve(chunk_b_in, h_filt, mode="full")[len(h_filt) - 1 : len(h_filt) - 1 + (n_total - b)]
    stream_causal = np.concatenate([chunk_a, chunk_b])
    causal_err = float(np.max(np.abs(offline_causal - stream_causal)))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.85))
    fig.subplots_adjust(wspace=0.35, top=0.79)
    add_takeaway_suptitle(fig, "因果环形状态缓存以零冗余算力实现离线比特一致，根除分块咔哒声")

    ax = axes[0]
    sl = slice(380, 580)
    ax.plot(t_ms[sl], clean[sl], color=PALETTE["teal"], linewidth=2.3, label="因果环形缓存流式（与离线比特一致）")
    ax.plot(t_ms[sl], ola[sl], color=PALETTE["blue"], linestyle="--", linewidth=1.8, label="Hann 重叠相加 OLA（4 ms 交叉淡化）")
    ax.plot(t_ms[sl], naive[sl], color=PALETTE["rust"], linestyle=":", linewidth=2.0, label="无缓存直接分块（边界跳变咔哒声）")
    ax.axvline(20.0, color="#333333", linestyle="-.", linewidth=1.0)
    ax.annotate("相位跳变咔哒声", xy=(20.05, naive[b]), xytext=(21.1, 0.72), fontsize=8.4, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0})
    ax.set_xlabel("时间（ms，分块边界位于 20.0 ms）")
    ax.set_ylabel("合成波形幅值")
    ax.set_ylim(-1.22, 1.25)
    ax.set_title("(a) 流式声码器分块边界连续性对比（合成波形仿真）", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    ax = axes[1]
    ov_pct = np.array([0, 5, 10, 20, 30, 40, 50], dtype=np.float64)
    extra_compute = 100.0 * (ov_pct / (100.0 - ov_pct))
    click_db = np.array([-6.0, -18.0, -28.0, -40.0, -48.0, -54.0, -58.0])

    ax2 = ax.twinx()
    ax.plot(ov_pct, click_db, color=PALETTE["rust"], marker="o", linewidth=2.1, label="OLA 边界误差 (dB，左轴)")
    ax2.plot(ov_pct, extra_compute, color=PALETTE["blue"], marker="s", linestyle="--", linewidth=2.1,
             label="OLA 冗余计算开销 (%，右轴)")
    # Mark strictly causal ring-buffer operating point truthfully at (0% overlap, 0% extra compute) — NO fake -70 dB line!
    ax2.scatter([0.0], [0.0], marker="*", s=240, color=PALETTE["teal"], edgecolor="#111111", linewidth=0.9,
                zorder=9, label="严格因果环形缓存（0% 冗余，误差 = 0）")
    err_str = "0" if causal_err == 0.0 else f"{causal_err:.1e}"
    ax2.annotate(
        f"★ 严格因果环形缓存 (x=0%, 冗余=0%)\n零截断误差 (最大绝对误差 = {err_str}，−∞ dB)",
        xy=(0.0, 0.0), xytext=(10.0, -5.5), ha="left", va="center",
        fontsize=7.9, fontweight="bold", color=PALETTE["teal"], zorder=9,
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.15, "connectionstyle": "arc3,rad=-0.08"},
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.8},
    )
    add_better_corner(ax, "left", "↓ 误差与冗余开销均越低越好", xy=(0.025, 0.39))
    ax.set_xlabel("非因果分块 OLA 重叠比例（%）")
    ax.set_ylabel("分块边界误差（dB，↓ 越低越好）", color=PALETTE["rust"])
    ax2.set_ylabel("冗余前向计算开销（%，↓ 越低越好）", color=PALETTE["blue"])
    ax.set_xlim(-3.2, 53.0)
    ax.set_ylim(-76, 12)
    ax2.set_ylim(-16, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("(b) OLA 冗余算力代价 vs. 因果状态缓存零开销", fontsize=10.0, pad=8)
    ax.grid(True)
    style_dual_axis(ax, ax2, PALETTE["rust"], PALETTE["blue"])
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper center", fontsize=8.0, frameon=True)

    metrics = {
        "sample_rate_hz": fs,
        "boundary_sample": b,
        "naive_boundary_jump_abs": float(abs(naive[b] - naive[b - 1])),
        "ola_boundary_jump_abs": float(abs(ola[b] - ola[b - 1])),
        "causal_ring_buffer_max_abs_err": causal_err,
        "ola_overlap_pct": ov_pct.tolist(),
        "ola_extra_compute_pct": extra_compute.tolist(),
        "ola_boundary_error_db": click_db.tolist(),
    }
    return save_with_provenance(fig, FIG_DIR / "fig18_ch03_vocoder_streaming_ola.png", metrics)


def make_fig19_ch03_causal_vs_dit_latency() -> Path:
    """Verified algorithmic + practical latency contrast: Causal Code2Wav/Mimi vs Chunked CFM/DiT + 1-2 NFE distillation."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(wspace=0.34, top=0.79)
    add_takeaway_suptitle(fig, "单步因果直解将首包压至 97 ms (93+4)，少步蒸馏亦将 DiT 拉回 1–2 NFE 折返区")

    ax = axes[0]
    systems = [
        "Qwen3-TTS-12Hz\n(0.6B 单步直解)",
        "Mimi + Moshi\n" + r"(因果 $\Delta=1$)",
        "CosyVoice 2\nChunk OT-CFM",
        "Qwen2.5-Omni\n滑窗 DiT (blk=24)",
    ]
    l_frame = np.array([93.0, 80.0, 40.0, 480.0])
    l_look = np.array([0.0, 80.0, 80.0, 480.0])
    l_comp = np.array([4.0, 40.0, 30.0, 80.0])
    y = np.arange(len(systems))

    ax.barh(y, l_frame, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.65, label=r"首包帧/LM 缓冲 $L_{\mathrm{frame/LM}}$")
    ax.barh(y, l_look, left=l_frame, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.65, hatch="///",
            label=r"前瞻/延迟偏移 $L_{\mathrm{lookahead}}$")
    ax.barh(y, l_comp, left=l_frame + l_look, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.65,
            label=r"ODE / 声码解码 $L_{\mathrm{decode}}$")

    totals = l_frame + l_look + l_comp
    tags = ["97 ms (93 + 4)", "160 ms 理论 / 200 ms 实测", "≈150 ms (TTS)", "≈1040 ms (48 梅尔帧窗)"]
    for yi, tot, tag in zip(y, totals, tags):
        ax.text(tot + 18, yi, tag, va="center", fontsize=8.2, color="#1C1E21")

    ax.axvline(200.0, color=PALETTE["blue"], linestyle=":", linewidth=1.2)
    ax.text(220, 0.36, "200 ms 对话阈值", fontsize=8.2, color=PALETTE["blue"])
    add_better_corner(ax, "right", "← 越左首包延迟越低", xy=(0.975, 0.56))
    ax.set_yticks(y)
    ax.set_yticklabels(systems, fontsize=8.5)
    ax.set_xlim(0, 1680)
    ax.set_xlabel("首包音频延迟 TTFA / TTFP（ms）")
    ax.set_title("(a) 因果直解 vs. 滑窗 DiT/CFM 首包延迟分解（官方与典型预算）", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    nfes = np.array([1, 2, 4, 8, 10, 16, 20])
    dit_cost = 0.85 * nfes + 0.55
    dit_cfg_cost = 1.65 * nfes + 0.55
    conv_cost = np.ones_like(nfes, dtype=np.float64)

    ax.axvspan(0.6, 2.5, color=PALETTE["plum"], alpha=0.09, zorder=0)
    ax.plot(nfes, dit_cfg_cost, color=PALETTE["rust"], marker="^", linewidth=2.1,
            label="DiT + CFG（双路条件/无条件前向）")
    ax.plot(nfes, dit_cost, color=PALETTE["ochre"], marker="s", linestyle="--", linewidth=2.1,
            label="DiT / OT-CFM（无 CFG 单路前向）")
    ax.plot(nfes, conv_cost, color=PALETTE["teal"], marker="o", linestyle="-.", linewidth=2.2,
            label="单步因果卷积 Code2Wav / Mimi（零 ODE 迭代）")
    ax.scatter([1, 2], [float(dit_cost[0]), float(dit_cost[1])],
               color=PALETTE["plum"], marker="*", s=135, edgecolor="#111111", zorder=7,
               label="1–2 NFE 少步蒸馏折返锚点")
    ax.axvline(10, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(10.35, 29.0, "默认 10 步 Euler", fontsize=8.2, color="#444444")
    ax.annotate("17.05× (CFG)", xy=(10, float(dit_cfg_cost[4])), xytext=(6.2, 23.8), ha="center",
                fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.annotate("9.05× (无 CFG)", xy=(10, float(dit_cost[4])), xytext=(14.8, 17.8), ha="center",
                fontsize=8.1, color=PALETTE["ochre"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["ochre"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFDF8", "edgecolor": PALETTE["ochre"], "lw": 0.65})
    ax.annotate("LongCat-AudioDiT2\n(2 步 NFT+DMDR)", xy=(2.0, float(dit_cost[1])), xytext=(6.4, 9.6), ha="center",
                fontsize=8.0, color=PALETTE["plum"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["plum"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F8F3FA", "edgecolor": PALETTE["plum"], "lw": 0.65})
    ax.annotate("MeanFlowSE (1-NFE)", xy=(1.0, float(dit_cost[0])), xytext=(6.2, 4.4), ha="center",
                fontsize=8.0, color=PALETTE["plum"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["plum"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F8F3FA", "edgecolor": PALETTE["plum"], "lw": 0.65})
    add_better_corner(ax, "down-right", "↓ 算力开销越低越省", xy=(0.975, 0.14))
    ax.set_xlabel("流匹配 / 扩散 ODE 采样步数（NFE）")
    ax.set_ylabel("相对单步因果解码器计算量（倍）")
    ax.set_xlim(0.4, 21.0)
    ax.set_ylim(0, 41)
    ax.set_title("(b) NFE 算力放大与 1–2 NFE 少步蒸馏折返锚点（机理模型）", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    metrics = {
        "systems_latency_ms": [
            {"system": s.replace("\n", " "), "frame_ms": float(lf), "lookahead_ms": float(ll), "compute_ms": float(lc), "total_ms": float(t)}
            for s, lf, ll, lc, t in zip(systems, l_frame, l_look, l_comp, totals)
        ],
        "nfe_compute_scaling": {
            "nfes": nfes.tolist(),
            "dit_single_x": dit_cost.tolist(),
            "dit_cfg_x": dit_cfg_cost.tolist(),
            "causal_conv_x": conv_cost.tolist(),
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig19_ch03_causal_vs_dit_latency.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 4: fig20 .. fig24
# ---------------------------------------------------------------------------

def make_fig20_ch04_delay_pattern_steps() -> Path:
    """Exact scheduling step counts and attention FLOPs using delay_pattern_schedule (Q=8, 12.5 Hz)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.32, top=0.81)
    add_takeaway_suptitle(fig, "多码本调度决定算力与首帧延迟，Delay/RQ-MTP 避免展平的 64 倍算力爆炸")

    q_cb = 8
    fr = 12.5
    durs = np.linspace(2.0, 60.0, 60)
    t_frames = np.round(durs * fr).astype(int)

    steps_flatten = t_frames * q_cb
    steps_delay = np.array([delay_pattern_schedule(int(t), q_cb).shape[0] for t in t_frames])
    steps_parallel = t_frames

    ax = axes[0]
    ax.plot(durs, steps_flatten, color=PALETTE["rust"], linewidth=2.3, label=r"Flatten 展平 ($S = Q \cdot T = 8T$)")
    ax.plot(durs, steps_delay, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label=r"MusicGen Delay ($S = T + Q - 1$)")
    ax.plot(durs, steps_parallel, color=PALETTE["teal"], linewidth=2.0, linestyle=":", label=r"Parallel / Moshi 主干步 ($S = T$)")
    ax.annotate("60 s 音频：展平 6,000 步\nvs. Delay 仅 757 步（省 7.9×）",
                xy=(60, 6000), xytext=(12, 4150), fontsize=8.3, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("Delay (757 步) 与 Parallel (750 步)\n仅差 Q−1 = 7 步，视觉重合",
                xy=(34, 432), xytext=(46.5, 2550), ha="center", fontsize=8.1, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.7})
    add_better_corner(ax, "down-right", "↓ 步数越少解码越快", xy=(0.975, 0.22))
    ax.set_xlabel(r"语音时长 $D$（秒，$f_r = 12.5\,\mathrm{Hz},\ Q = 8$ 码本）")
    ax.set_ylabel(r"主干 Transformer 自回归步数 $S$")
    ax.set_xlim(2, 62)
    ax.set_ylim(0, 6800)
    ax.set_title("(a) 多码本调度模式的主干步数随音频时长增长", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    ax = axes[1]
    t10 = 125
    names = ["Flatten 展平", "Parallel 并行", "MusicGen Delay", r"Moshi RQ ($\Delta=1$)", "Qwen3 Talker+MTP"]
    attn_mult = [
        (q_cb * t10 / t10) ** 2,
        1.0,
        ((t10 + q_cb - 1) / t10) ** 2,
        1.0,
        1.0,
    ]
    lag_ms = [
        80.0,
        80.0,
        q_cb * 80.0,
        160.0,
        80.0,
    ]
    cols = [PALETTE["rust"], PALETTE["slate"], PALETTE["ochre"], PALETTE["blue"], PALETTE["teal"]]
    markers = ["o", "o", "s", "^", "D"]
    sizes = [88, 155, 88, 92, 64]
    offsets = [(16, -6), (34, 108), (-92, 18), (18, 14), (18, -28)]
    for name, fm, lg, col, mk, sz, offs in zip(names, attn_mult, lag_ms, cols, markers, sizes, offsets):
        is_par = name == "Parallel 并行"
        fc = "none" if is_par else col
        ec = col if is_par else "#111111"
        lw = 2.1 if is_par else 0.9
        ax.scatter([lg], [fm], facecolors=fc, edgecolors=ec, marker=mk, s=sz, linewidths=lw, zorder=5)
        if is_par:
            lbl_txt = f"{name} ({lg:.0f} ms, {fm:.1f}×)\n注意：Parallel 缺乏码本条件依赖 → 音质裂化"
            ax.annotate(lbl_txt, (lg, fm), textcoords="offset points", xytext=offs, fontsize=8.0,
                        color=PALETTE["rust"],
                        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
        else:
            ax.annotate(f"{name}\n({lg:.0f} ms, {fm:.1f}×)", (lg, fm),
                        textcoords="offset points", xytext=offs, fontsize=8.2,
                        arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7})
    ax.scatter([], [], facecolors="none", edgecolors=PALETTE["slate"], marker="o", s=115, linewidths=2.0,
               label="空心环 = 重合坐标防遮挡（Parallel 与 Qwen3）")
    add_better_corner(ax, "down-right", "↙ 左下更优（低延迟 + 低算力）")
    ax.set_yscale("log")
    ax.set_xlim(30, 735)
    ax.set_ylim(0.36, 155)
    ax.set_xlabel("首帧全码本就绪算法延迟（ms @ 12.5 Hz）")
    ax.set_ylabel("主干注意力 FLOPs 倍率（对数刻度）")
    ax.set_title(r"(b) 注意力代价 vs. 首帧就绪延迟（10 s, $Q=8$）", fontsize=10.2, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    metrics = {
        "q_codebooks": q_cb,
        "frame_rate_hz": fr,
        "steps_at_60s": {
            "flatten": int(steps_flatten[-1]),
            "delay": int(steps_delay[-1]),
            "parallel": int(steps_parallel[-1]),
        },
        "t10s_patterns": [
            {"name": n, "first_frame_lag_ms": lg, "attn_flops_mult": fm}
            for n, lg, fm in zip(names, lag_ms, attn_mult)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig20_ch04_delay_pattern_steps.png", metrics)


def make_fig21_ch04_tmrope_40ms_timeline() -> Path:
    """Exact 40 ms wall-clock TMRoPE position IDs via tmrope_3d_position_ids & mrope_section [16,24,24]."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.15))
    fig.subplots_adjust(wspace=0.34, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "Qwen2.5-Omni 基准：3D TMRoPE 40 ms 时钟对齐（Qwen3 演进至 80 ms [24,20,20]）")

    ax = axes[0]
    aud25_t, _ = tmrope_3d_position_ids(4.0, audio_hz=25.0, video_fps=2.0, tick_ms=40.0)
    aud12_t, _ = tmrope_3d_position_ids(4.0, audio_hz=12.5, video_fps=2.0, tick_ms=40.0)
    # Strict causal floor-bin scheduling per Ch06 Eq. (6-21): p_t = floor(t_c / 40 ms)
    # 2 fps over 4.0 s (t_c = 0..3.5 s) -> ticks [0, 12, 25, 37, 50, 62, 75, 87]
    vid2_t = np.floor((np.arange(8) / 2.0) * (1000.0 / 40.0)).astype(int)
    txt_t = np.linspace(0, 96, 14)

    ax.axvspan(0, 50, color=PALETTE["teal"], alpha=0.07, label=r"2 s 流式交错块 #1 ($p_t \in [0, 50)$)")
    ax.axvspan(50, 100, color=PALETTE["ochre"], alpha=0.09, label=r"2 s 流式交错块 #2 ($p_t \in [50, 100)$)")
    # Plot ALL 100 frames at 25 Hz (no [::2] decimation!) to faithfully display 2x visual density over 12.5 Hz
    ax.scatter(aud25_t, np.full_like(aud25_t, 3.0, dtype=float), marker="|", s=85, linewidths=1.05, color=PALETTE["blue"],
               label=r"25 Hz 音频（完整 100 帧，$\Delta p_t=1$）")
    ax.scatter(aud12_t, np.full_like(aud12_t, 2.0, dtype=float), marker="o", s=20, color=PALETTE["teal"],
               label=r"12.5 Hz 音频对照（50 帧，$\Delta p_t=2$）")
    ax.scatter(vid2_t, np.full_like(vid2_t, 1.0, dtype=float), marker="s", s=54, color=PALETTE["rust"], edgecolor="#111111",
               label=r"2 fps 视频帧（因果下取整 $\lfloor t_c/40\,\mathrm{ms}\rfloor$）")
    ax.scatter(txt_t, np.full_like(txt_t, 0.0, dtype=float), marker="^", s=34, color=PALETTE["plum"],
               label=r"交错文本 token ($p_t=p_h=p_w$)")
    for vt in vid2_t:
        ax.axvline(vt, color=PALETTE["rust"], linestyle=":", linewidth=0.7, alpha=0.55)
    for half_vt, half_lbl in ((37, "37\n(1.5s)"), (87, "87\n(3.5s)")):
        ax.annotate(
            half_lbl,
            xy=(half_vt, 1.0),
            xytext=(half_vt, 1.56),
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["rust"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.75},
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.55},
        )
    ax.text(50.0, 3.62, "红虚线：同物理时刻对齐（25 Hz 密度 = 12.5 Hz 的 2×）", ha="center", va="center",
            fontsize=8.0, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.6})

    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([r"文本 $(n,n,n)$", r"视频 $(p_t,r,c)$", "12.5 Hz 音频", "25 Hz 音频"], fontsize=8.8)
    ax.set_xlabel(r"40 ms 时钟刻度（因果下取整 $\lfloor t_c/40\,\mathrm{ms}\rfloor$，1.5/3.5 s 记 37/87）")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.6, 3.98)
    ax.set_title("(a) Qwen2.5-Omni 40 ms 物理时钟四轨对齐基准", fontsize=10.1, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.0, frameon=True)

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
    ax.set_xlabel(r"注意力头旋转维度对索引 $j$（$d_h = 128 \rightarrow 64$ 对）")
    ax.set_ylabel(r"旋转周期波长 $2\pi / \theta_j$（ticks，对数刻度）")
    ax.set_xlim(-1, 65)
    ax.set_title("(b) Qwen2.5 mrope_section = [16, 24, 24] 频谱分配", fontsize=10.1, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "duration_s": 4.0,
        "tick_ms": 40.0,
        "aud25_tick_count": int(len(aud25_t)),
        "aud12_tick_count": int(len(aud12_t)),
        "vid2_ticks": vid2_t.tolist(),
        "mrope_section": [16, 24, 24],
        "wavelength_ranges_ticks": {
            "T": [float(wavelength[0]), float(wavelength[15])],
            "H": [float(wavelength[16]), float(wavelength[39])],
            "W": [float(wavelength[40]), float(wavelength[63])],
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig21_ch04_tmrope_40ms_timeline.png", metrics)


def make_fig22_ch04_dual_kv_memory() -> Path:
    """Exact BF16 KV cache budget via kv_cache_bytes: Dual Thinker+Talker vs 3:1 Hybrid DeltaNet vs Moshi."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.15))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "并发长对话显存受控于 KV 缓存，3:1 混合线性注意力较全注意力直省约 75%")

    mins = np.linspace(1.0, 60.0, 60)
    secs = mins * 60.0
    seq_think = np.round(secs * 16.0).astype(int)
    seq_talk = np.round(secs * 12.5).astype(int)

    b_conc = 8
    kv_think_full = np.array([kv_cache_bytes(48, 4, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_think]) / (1024 ** 3)
    kv_talk_full = np.array([kv_cache_bytes(24, 4, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_talk]) / (1024 ** 3)
    kv_dual_full = kv_think_full + kv_talk_full

    deltanet_const_gib = (b_conc * (36 + 18) * 16 * 128 * 128 * 2) / (1024 ** 3)
    kv_hybrid_3to1 = 0.25 * kv_dual_full + deltanet_const_gib

    seq_moshi = np.minimum(np.round(secs * 12.5).astype(int), 3000)
    kv_moshi_cap = np.array([kv_cache_bytes(32, 32, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in seq_moshi]) / (1024 ** 3)
    kv_moshi_uncapped = np.array([kv_cache_bytes(32, 32, 128, int(s), batch_size=b_conc, bytes_per_elem=2) for s in np.round(secs * 12.5).astype(int)]) / (1024 ** 3)

    ax = axes[0]
    ax.plot(mins, kv_moshi_uncapped, color=PALETTE["rust"], linestyle=":", linewidth=2.0,
            label=r"MHA 无滑动窗 (32L, $H_{\mathrm{kv}}=32$)")
    ax.plot(mins, kv_dual_full, color=PALETTE["blue"], linewidth=2.2,
            label="双 KV Thinker+Talker 全注意力 (GQA)")
    ax.plot(mins, kv_moshi_cap, color=PALETTE["ochre"], linestyle="-.", linewidth=2.1,
            label="Moshi 3000 帧滑动窗封顶 (4 min)")
    ax.plot(mins, kv_hybrid_3to1, color=PALETTE["teal"], linestyle="--", linewidth=2.3,
            label="3:1 混合注意力 (DeltaNet+GQA, 省 ≈75%)")
    ax.axhline(24.0, color=PALETTE["rust"], linestyle="--", linewidth=1.15, alpha=0.85)
    ax.text(59.0, 25.4, "单卡 24 GiB VRAM 红线", ha="right", fontsize=8.1, color=PALETTE["rust"])
    add_better_corner(ax, "down-right", "↓ 显存占用越低越省")
    ax.set_xlabel(r"对话时长（分钟，并发 $C = 8$ 路，BF16）")
    ax.set_ylabel("总 KV / 状态显存占用（GiB）")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 66)
    ax.set_title("(a) 双路 KV 增长 vs. 滑动窗与 3:1 混合线性注意力", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.0, frameon=True)

    ax = axes[1]
    i30 = 29
    bars_lbl = ["双路全注意力\n(GQA, 30m)", "3:1 混合注意力\n(Qwen3.5 型)", "Moshi 滑窗\n(封顶 4m)"]
    t_part = [kv_think_full[i30], 0.25 * kv_think_full[i30], kv_moshi_cap[i30]]
    k_part = [kv_talk_full[i30], 0.25 * kv_talk_full[i30], 0.0]
    s_part = [0.0, deltanet_const_gib, 0.0]
    x = np.arange(len(bars_lbl))
    ax.bar(x, t_part, width=0.52, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.7, label="Thinker / 主干 KV")
    ax.bar(x, k_part, width=0.52, bottom=t_part, color=PALETTE["ochre"], edgecolor="#222222", linewidth=0.7, hatch="///", label="Talker KV")
    ax.bar(x, s_part, width=0.52, bottom=np.array(t_part) + np.array(k_part), color=PALETTE["teal"], edgecolor="#222222", linewidth=0.7,
           label=r"DeltaNet $\mathcal{O}(1)$ 状态矩阵")
    totals = np.array(t_part) + np.array(k_part) + np.array(s_part)
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 0.6, f"{tot:.2f} GiB", ha="center", fontsize=8.8)
    add_better_corner(ax, "right", "↓ 显存越低越好", xy=(0.975, 0.56))
    ax.set_xticks(x)
    ax.set_xticklabels(bars_lbl, fontsize=8.8)
    ax.set_ylim(0, max(totals) * 1.32)
    ax.set_ylabel(r"显存占用（GiB，$C = 8$）")
    ax.set_title("(b) 30 分钟长对话下的显存构成分解", fontsize=10.2, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    metrics = {
        "concurrency": b_conc,
        "deltanet_const_gib": deltanet_const_gib,
        "at_30min_gib": {
            "dual_full": float(kv_dual_full[i30]),
            "hybrid_3to1": float(kv_hybrid_3to1[i30]),
            "moshi_cap": float(kv_moshi_cap[i30]),
            "moshi_uncapped": float(kv_moshi_uncapped[i30]),
        },
        "at_60min_gib": {
            "dual_full": float(kv_dual_full[-1]),
            "hybrid_3to1": float(kv_hybrid_3to1[-1]),
            "moshi_cap": float(kv_moshi_cap[-1]),
            "moshi_uncapped": float(kv_moshi_uncapped[-1]),
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig22_ch04_dual_kv_memory.png", metrics)


def make_fig23_ch04_moe_active_params() -> Path:
    """Verified Total vs Active Parameter counts for Dense vs Sparse MoE Omni models (r1_03, r2_03, r2_08)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.25))
    fig.subplots_adjust(wspace=0.34, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "稀疏 MoE 解耦知识容量与实时解码带宽，单步仅需激活 5%～15% 参数")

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
    ax.barh(y + h / 2, tot, height=h, color=PALETTE["slate"], alpha=0.80, edgecolor="#222222", linewidth=0.6)
    ax.barh(y - h / 2, act, height=h,
            color=[PALETTE["teal"] if m else PALETTE["blue"] for m in is_moe],
            edgecolor="#222222", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 6200.0)
    for yi, t, a in zip(y, tot, act):
        ratio = 100.0 * a / t
        ax.text(t * 1.16, yi, f"{a:g}B / {t:g}B ({ratio:.0f}%)", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.6)
    ax.set_xlabel("参数规模（Billion，对数刻度）")
    ax.set_title("(a) 稠密 vs. 稀疏 MoE 全模态模型总参/激活参对比", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")
    leg_handles_a = [
        Patch(facecolor=PALETTE["slate"], alpha=0.80, edgecolor="#222222", linewidth=0.6,
              label="总参数量 Total Params（决定显存容量）"),
        Patch(facecolor=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
              label="稠密激活参数 Dense Active（100% 参与解码）"),
        Patch(facecolor=PALETTE["teal"], edgecolor="#222222", linewidth=0.6,
              label="稀疏 MoE 激活参数 MoE Active（低解码延迟）"),
    ]
    ax.legend(handles=leg_handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=1, fontsize=8.0, frameon=True)

    ax = axes[1]
    gib_per_b = 2.0 * (1e9 / (1024 ** 3))
    offsets = [(-6, -28), (28, -2), (26, 4), (18, 22), (-36, -24), (14, -14), (10, 10), (-112, -20)]
    for (name, t, a, moe), offs in zip(models, offsets):
        col = PALETTE["teal"] if moe else PALETTE["rust"]
        mk = "D" if moe else "o"
        vram_gib = t * gib_per_b
        ax.scatter([vram_gib], [a], color=col, marker=mk, s=76, edgecolor="#111111", zorder=5)
        short = name.split(" (")[0]
        ax.annotate(short, (vram_gib, a), textcoords="offset points", xytext=offs, fontsize=8.2,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
    xs = np.geomspace(10, 1500, 100)
    ax.plot(xs, xs / gib_per_b, color=PALETTE["rust"], linestyle=":", linewidth=1.2, label="稠密模型轨迹 (Active = Total)")
    ax.scatter([], [], color=PALETTE["teal"], marker="D", edgecolor="#111111", s=65, label="稀疏 MoE：小激活延迟 + 大知识容量")
    add_better_corner(ax, "down-right", "↘ 右下：大容量 + 低解码延迟")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1800)
    ax.set_ylim(1.5, 62)
    ax.set_yticks([2, 3, 5, 10, 20, 50])
    ax.set_yticklabels(["2", "3", "5", "10", "20", "50"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"BF16 权重静态显存估算（$1.86 \times \mathrm{Total}$ GiB，对数刻度）")
    ax.set_ylabel("单步解码激活参数量（B，对数刻度）")
    ax.set_title("(b) MoE 解耦知识容量与实时解码带宽的工程优势", fontsize=10.2, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "models": [
            {"name": n, "total_b": t, "active_b": a, "active_pct": 100.0 * a / t, "is_moe": moe, "bf16_vram_gb": t * 2.0}
            for n, t, a, moe in models
        ]
    }
    return save_with_provenance(fig, FIG_DIR / "fig23_ch04_moe_active_params.png", metrics)


def make_fig24_ch04_omni_model_landscape() -> Path:
    """Verified r2_02 Matrix 2A & 4A Omni Model Landscape (MMAU vs VoiceBench, WorldSense vs Daily-Omni)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.25))
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "开源全模态模型已逼近闭源音频理解前沿，音视频时序对齐仍是核心分水岭")

    ax = axes[0]
    audio_pts = [
        ("Qwen3.5-Omni-Plus", 82.2, 93.1, False, (-118, 2)),
        ("Gemini 3.1 Pro", 81.1, 88.9, False, (-28, 18)),
        ("Qwen3.5-Omni-Flash", 80.4, 87.8, False, (-32, -22)),
        ("Qwen3-Omni-30B-Think", 75.4, 88.8, True, (69.5, 89.8)),
        ("Gemini 2.5 Pro", 77.4, 89.6, False, (77.4, 91.5)),
        ("Qwen3-Omni-30B-Inst", 77.5, 85.5, True, (-115, -16)),
        ("GPT-4o Audio", 72.9, 86.8, False, (-84, 8)),
        ("Kimi-Audio-7B", 68.2, 76.9, True, (10, -4)),
        ("Qwen2.5-Omni-7B", 65.6, 74.1, True, (10, -4)),
    ]
    for name, mmau, vb, is_open, offs in audio_pts:
        col = PALETTE["teal"] if is_open else PALETTE["blue"]
        mk = "o" if is_open else "^"
        sz = 68 if name == "Gemini 2.5 Pro" else 80
        ax.scatter([mmau], [vb], color=col, marker=mk, s=sz, edgecolor="#111111", zorder=5)
        if name in ("Qwen3-Omni-30B-Think", "Gemini 2.5 Pro"):
            ax.annotate(name, (mmau, vb), textcoords="data", xytext=offs, ha="center", fontsize=8.0,
                        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
        else:
            ax.annotate(name, (mmau, vb), textcoords="offset points", xytext=offs, fontsize=8.0,
                        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
    ax.annotate("", xy=(75.4, 88.8), xytext=(77.5, 85.5),
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.15, "ls": "--"})
    ax.scatter([], [], color=PALETTE["teal"], marker="o", edgecolor="#111111", s=65, label="开源权重 (Open Weights)")
    ax.scatter([], [], color=PALETTE["blue"], marker="^", edgecolor="#111111", s=65, label="闭源 API (Closed API)")
    add_better_corner(ax, "up-left", "↗ 右上更优（理解 + 交互双强）")
    ax.set_xlim(63.5, 85.8)
    ax.set_ylim(71.5, 97.6)
    ax.set_xlabel("MMAU 音频理解准确率（%，test-mini / v05.15.25）")
    ax.set_ylabel("VoiceBench 语音交互总分（0～100）")
    ax.set_title("(a) 音频理解与口语交互前沿格局（2026-12 快照）", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    av_pts = [
        ("Qwen3.5-Omni-Plus", 62.8, 84.7, False, (-108, 6)),
        ("Gemini 3.1 Pro", 65.5, 82.8, False, (-84, -18)),
        ("MiniCPM-o 4.5 (9B)", 55.7, 80.2, True, (-106, 8)),
        ("Qwen3-Omni-30B-Think", 54.1, 73.6, True, (-124, 8)),
        ("Gemini 2.5 Flash", 52.3, 73.1, False, (-100, -18)),
        ("Qwen3-Omni-30B-Inst", 54.0, 71.9, True, (10, -12)),
        ("Qwen2.5-Omni-7B", 45.4, 62.1, True, (10, -4)),
    ]
    ax.plot([62.8, 65.5], [84.7, 82.8], color=PALETTE["blue"], linestyle="--", linewidth=1.3, alpha=0.65, zorder=2)
    for name, ws, do, is_open, offs in av_pts:
        col = PALETTE["teal"] if is_open else PALETTE["blue"]
        mk = "o" if is_open else "^"
        ax.scatter([ws], [do], color=col, marker=mk, s=80, edgecolor="#111111", zorder=5)
        ax.annotate(name, (ws, do), textcoords="offset points", xytext=offs, fontsize=8.0,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
    add_better_corner(ax, "up-left", "↗ 右上更优（视听问答 + 时序对齐）")
    ax.set_xlim(43.5, 68.5)
    ax.set_ylim(59.0, 89.5)
    ax.set_xlabel("WorldSense 真实视听问答准确率（%）")
    ax.set_ylabel("Daily-Omni 音视频时序对齐准确率（%）")
    ax.set_title("(b) 音视频同步全模态前沿格局（2026-12 快照）", fontsize=10.2, pad=8)
    ax.grid(True)

    fig.text(0.5, 0.01,
             "注：各模型数值取自 2026-12 主论文与官方榜单快照；MMAU 存在 test-mini 与 v05.15.25 细微划分差异，跨表比较须核对原表口径。",
             ha="center", fontsize=8.2, color="#5A554D")

    metrics = {
        "audio_landscape": [
            {"model": n, "mmau_pct": m, "voicebench": v, "open_weights": o}
            for n, m, v, o, _ in audio_pts
        ],
        "av_landscape": [
            {"model": n, "worldsense_pct": w, "daily_omni_pct": d, "open_weights": o}
            for n, w, d, o, _ in av_pts
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig24_ch04_omni_model_landscape.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 5: fig25 .. fig29
# ---------------------------------------------------------------------------

def make_fig25_ch05_ctc_vs_aed_wer() -> Path:
    """Verified Mandarin & English ASR paradigm comparison (r2_02 Table 5A(ii)) + CTC vs AED dynamics."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.95))
    fig.subplots_adjust(wspace=0.28, top=0.81)
    add_takeaway_suptitle(fig, "中文专精 ASR 将会议字错率压低 4 倍，VAD 门控把长静音幻觉稳锁 3% 以内")

    ax = axes[0]
    models = [
        "Whisper-v3\n(1.6B AED)",
        "Paraformer-L\n(0.2B NAR-CIF)",
        "SenseVoice-L\n(1.6B CTC)",
        "FireRed-AED\n(1.1B AED)",
        "FireRed-LLM\n(8.3B Enc-LLM)",
    ]
    xtick_labels = [
        "Whisper\n1.6B AED",
        "Paraformer\n0.2B CIF",
        "SenseVoice\n1.6B CTC",
        "FireRed\n1.1B AED",
        "FireRed\n8.3B LLM",
    ]
    aishell2 = [4.96, 2.85, 3.04, 2.52, 2.15]
    wenet_net = [10.48, 6.74, 6.01, 4.88, 4.60]
    wenet_mtg = [18.87, 6.97, 6.73, 4.76, 4.67]
    x = np.arange(len(models))
    w = 0.27
    b1 = ax.bar(x - w, aishell2, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.6, label="AISHELL-2 (CER %)")
    b2 = ax.bar(x, wenet_net, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6, label="WenetSpeech-net (CER %)")
    b3 = ax.bar(x + w, wenet_mtg, width=w, color=PALETTE["rust"], edgecolor="#222222", linewidth=0.6, hatch="///", label="WenetSpeech-meeting (CER %)")
    for grp_idx, bars in enumerate((b1, b2, b3)):
        dx_nudge = (-0.025 if grp_idx == 0 else (0.025 if grp_idx == 2 else 0.0))
        for idx_m, bar in enumerate(bars):
            h = bar.get_height()
            dy_nudge = 0.95 if (grp_idx == 1 and idx_m >= 3) else 0.38
            ax.text(bar.get_x() + bar.get_width() / 2 + dx_nudge, h + dy_nudge, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.annotate("会议 CER 暴降 4×\n(18.9% → 4.7%)", xy=(4 + w, 6.2), xytext=(2.05, 12.0), ha="center",
                fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    add_better_corner(ax, "right", "↓ 字错率越低越准", xy=(0.975, 0.56))
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=8.0)
    ax.set_ylim(0, 23.5)
    ax.set_ylabel("中文字符错误率 CER（%，越低越好）")
    ax.set_title("(a) 同口径中文 ASR 基准：CTC / NAR / AED / Enc-LLM", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.1, frameon=True)

    ax = axes[1]
    sil_sec = np.linspace(0.0, 25.0, 101)  # sample 60 is exactly 15 s
    p_halluc_aed = 1.0 - np.exp(-0.0085 * (sil_sec ** 1.65))
    p_halluc_llm_novad = 1.0 - np.exp(-0.0045 * (sil_sec ** 1.55))
    p_halluc_ctc = 0.015 * (1.0 - np.exp(-0.08 * sil_sec))
    p_halluc_vad_gated = 0.028 * (1.0 - np.exp(-0.06 * sil_sec))

    ax.axhspan(0.0, 4.0, color=PALETTE["teal"], alpha=0.10, zorder=0)
    ax.axvline(10.0, color=PALETTE["slate"], linestyle=":", linewidth=1.1, zorder=1)
    ax.plot(sil_sec, p_halluc_aed * 100, color=PALETTE["rust"], linewidth=2.2, linestyle="-",
            label="无 VAD 保护 AED (交叉注意力漂移/复读)")
    ax.plot(sil_sec, p_halluc_llm_novad * 100, color=PALETTE["ochre"], linewidth=2.0, linestyle="--",
            label="无 VAD 保护 Enc-LLM (静音幻觉插入)")
    ax.plot(sil_sec, p_halluc_vad_gated * 100, color=PALETTE["blue"], linewidth=2.0, linestyle="-.",
            label="VAD 静音门控 + Enc-LLM")
    ax.plot(sil_sec, p_halluc_ctc * 100, color=PALETTE["teal"], linewidth=2.1, linestyle=":",
            label="帧同步 CTC / RNN-T (空白符天然抑制)")
    ax.annotate("静音 > 10 s 时交叉注意力\n失去声学锚点触发幻觉循环", xy=(13.6, 45.0), xytext=(0.45, 52.0),
                fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.05},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("底线重合：VAD 门控与 CTC/RNN-T\n均稳锁 <3% 安全带", xy=(13.0, 2.2), xytext=(18.2, 13.5),
                ha="center", fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.65})
    add_better_corner(ax, "down-right", "↓ 幻觉风险越低越稳", xy=(0.975, 0.06))
    ax.set_xlabel("连续静音/纯背景噪声时长（秒）")
    ax.set_ylabel("示意幻觉插入触发概率（%）")
    ax.set_xlim(0, 25)
    ax.set_ylim(-3, 108)
    ax.set_title("(b) 长静音场景下的幻觉插入风险与 VAD 门控效应", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    metrics = {
        "mandarin_cer_pct": [
            {"model": m.replace("\n", " "), "aishell2": a, "wenetspeech_net": wn, "wenetspeech_meeting": wm}
            for m, a, wn, wm in zip(models, aishell2, wenet_net, wenet_mtg)
        ],
        "silence_hallucination_prob_pct": {
            "at_15s": {
                "aed_novad": float(p_halluc_aed[60] * 100),
                "llm_novad": float(p_halluc_llm_novad[60] * 100),
                "vad_gated_llm": float(p_halluc_vad_gated[60] * 100),
                "ctc_rnnt": float(p_halluc_ctc[60] * 100),
            },
            "at_25s": {
                "aed_novad": float(p_halluc_aed[-1] * 100),
                "llm_novad": float(p_halluc_llm_novad[-1] * 100),
                "vad_gated_llm": float(p_halluc_vad_gated[-1] * 100),
                "ctc_rnnt": float(p_halluc_ctc[-1] * 100),
            },
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig25_ch05_ctc_vs_aed_wer.png", metrics)


def make_fig27_ch05_rnnt_streaming_latency() -> Path:
    """Verified X-ASR-zh-en unified Zipformer chunk-size latency vs WER/CER curve + TDT step reduction."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "放宽流式分块窗口换取更低错误率，TDT 跳帧可砍掉近六成 Joiner 解码步数")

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
        ax.text(xi, c - 0.68, f"{c:.2f}", ha="center", fontsize=8.0, color=PALETTE["teal"])
        ax.text(xi, m + 0.36, f"{m:.2f}", ha="center", fontsize=8.0, color=PALETTE["rust"])
    ax.axvspan(-0.25, 1.35, color=PALETTE["teal"], alpha=0.08)
    ax.text(0.55, 12.45, "低延迟实时交互区\n(160～480 ms)", ha="center", fontsize=8.2, color=PALETTE["teal"])
    add_better_corner(ax, "down-left", "↙ 越低越准（左为低延迟）")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(chunk_lbls, fontsize=8.8)
    ax.set_ylim(0.5, 14.2)
    ax.set_xlabel("统一流式分块前瞻窗口（X-ASR-zh-en 160M Zipformer）")
    ax.set_ylabel("词/字错误率 WER / CER（%，越低越好）")
    ax.set_title("(a) 流式分块延迟与识别精度权衡（X-ASR-zh-en 实测）", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax = axes[1]
    utt_sec = np.linspace(2.0, 30.0, 60)
    t_frames = utt_sec * 25.0
    u_tokens = utt_sec * 3.5
    rnnt_steps = t_frames + u_tokens
    tdt_steps_d2 = (t_frames / 2.1) + u_tokens
    tdt_steps_d4 = (t_frames / 3.1) + u_tokens

    ax.plot(utt_sec, rnnt_steps, color=PALETTE["rust"], linewidth=2.2, label=r"标准 RNN-T（逐帧空白步，$T + U$）")
    ax.plot(utt_sec, tdt_steps_d2, color=PALETTE["blue"], linewidth=2.1, linestyle="--", label=r"TDT 跳帧（最大跨度 $d_{\max}=2$）")
    ax.plot(utt_sec, tdt_steps_d4, color=PALETTE["teal"], linewidth=2.2, linestyle="-.", label=r"TDT 跳帧（$d_{\max}=4$，Parakeet-TDT 型）")
    ax.fill_between(utt_sec, tdt_steps_d4, rnnt_steps, color=PALETTE["teal"], alpha=0.10)
    reduction_pct = 100.0 * (1.0 - tdt_steps_d4[-1] / rnnt_steps[-1])
    ax.annotate(f"跳过冗余静音与稳态帧\nJoiner 解码步数减少 ~{reduction_pct:.0f}%", xy=(21.0, 243.0), xytext=(21.0, 355.0),
                ha="center", va="bottom", fontsize=8.3, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.05},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down-right", "↓ 解码步数越少越快")
    ax.set_xlabel("音频时长（秒，25 Hz 编码帧率 + 3.5 tok/s）")
    ax.set_ylabel("解码器 Joiner 评估总步数")
    ax.set_xlim(2, 30)
    ax.set_ylim(0, 960)
    ax.set_title("(b) RNN-T 逐帧搜索 vs. TDT 联合时长跳帧加速原理", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    metrics = {
        "x_asr_chunk_eval": [
            {"chunk": ch, "ls_clean_wer": c, "ls_other_wer": o, "ws_net_cer": n, "ws_meeting_cer": m}
            for ch, c, o, n, m in zip(chunk_lbls, ls_clean, ls_other, ws_net, ws_mtg)
        ],
        "joiner_steps_at_30s": {
            "rnnt": float(rnnt_steps[-1]),
            "tdt_d2": float(tdt_steps_d2[-1]),
            "tdt_d4": float(tdt_steps_d4[-1]),
            "tdt_d4_reduction_pct": float(reduction_pct),
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig27_ch05_rnnt_streaming_latency.png", metrics)


def make_fig26_ch05_open_asr_frontier() -> Path:
    """Verified Hugging Face Open ASR Leaderboard Legacy 8-Set macro-avg WER & RTFx Pareto."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.25))
    fig.subplots_adjust(wspace=0.32, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "开源 ASR 呈现精度–吞吐双极前沿，轻量 TDT/CTC 吞吐领先大模型数十倍")

    ax = axes[0]
    from scripts.asr_plot_data import points
    series = points()
    entries = [(name, wer, PALETTE[color]) for name, _, wer, color, _, _ in series]
    names = [e[0] for e in entries][::-1]
    wers = [e[1] for e in entries][::-1]
    cols = [e[2] for e in entries][::-1]
    bars = ax.barh(names, wers, color=cols, edgecolor="#222222", linewidth=0.65)
    for bar, val in zip(bars, wers):
        ax.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.4)
    add_better_corner(ax, "up-right", "← WER 越低越准")
    ax.set_xlim(0, 9.8)
    ax.set_xlabel("Open ASR Legacy 8-Set 宏平均 WER（%，越低越好）")
    ax.set_title("(a) Open ASR Legacy 8-Set 精度排名", fontsize=10.2, pad=8)
    ax.grid(True, axis="x")

    ax = axes[1]
    pareto_pts = [(name, speed, wer, PALETTE[color], marker, offset)
                  for name, speed, wer, color, marker, offset in series]
    for lbl, rtfx, wer, col, mk, offs in pareto_pts:
        ax.scatter([rtfx], [wer], color=col, marker=mk, s=86, edgecolor="#111111", zorder=5)
        ax.annotate(lbl, (rtfx, wer), textcoords="offset points", xytext=offs, fontsize=8.1,
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65})
    ax.plot([418.28, 3386.02], [5.63, 6.05], color=PALETTE["teal"], linestyle="--", linewidth=1.8,
            label="Legacy 8-Set 精度–吞吐前沿")
    ax.text(0.025, 0.965,
            "新版：九集 WER，七公开集 H200 吞吐\nCohere Transcribe 2 (4.97%, 8,718×)\nGranite 5.0 TurboCTC (21,435×)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color=PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F6F4EE", "edgecolor": PALETTE["slate"], "lw": 0.65})
    add_better_corner(ax, "up-right", "↗ 右上更优（更快 + 更准）")
    ax.set_xscale("log")
    ax.set_xlim(30, 7200)
    ax.set_ylim(4.10, 8.60)
    ax.invert_yaxis()
    ax.set_xlabel("推理速度倍率 RTFx（越高越快，对数刻度）")
    ax.set_ylabel("Legacy 8-Set 宏平均 WER（%，向上更优）")
    ax.set_title("(b) Legacy 8-Set 精度–吞吐帕累托前沿", fontsize=10.2, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.text(0.5, 0.01,
             "主图：Open ASR 经典八集，A100，Canary-Qwen-2.5B 论文表 3 中的六个模型。灰框列出另一套协议，不参与排序。",
             ha="center", fontsize=8.0, color="#5A554D")

    metrics = {
        "open_asr_ranking": [{"model": e[0], "macro_wer_pct": e[1]} for e in entries],
        "rtfx_pareto": [{"model": p[0], "rtfx": p[1], "macro_wer_pct": p[2]} for p in pareto_pts],
    }
    return save_with_provenance(fig, FIG_DIR / "fig26_ch05_open_asr_frontier.png", metrics)


def make_fig28_ch05_post_asr_stabilizer() -> Path:
    """Streaming partial stabilization simulation (sherpa-asr-mic repeat-vote/LCP) & noisy ASR ECE calibration."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.35, top=0.81)
    add_takeaway_suptitle(fig, "滑窗投票以约 50～60 ms 平均滞后大幅压低字幕闪烁，温度校准消除噪声 ASR 过自信")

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
        ("原始无稳定\n" + r"($W=1$)", 1, 1, PALETTE["rust"]),
        ("双帧 LCP\n" + r"($W=2, k=2$)", 2, 2, PALETTE["ochre"]),
        ("sherpa-mic\n" + r"($W=4, k=2$)", 4, 2, PALETTE["teal"]),
        ("严格确认\n" + r"($W=5, k=3$)", 5, 3, PALETTE["blue"]),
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
                label="前缀回退/闪烁率（%，左轴）")
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w_bar / 2, avg_lags, width=w_bar, color=PALETTE["blue"], alpha=0.82, edgecolor="#222222", linewidth=0.65,
                  hatch="//", label="平均字幕滞后（ms，右轴）")
    for b, v in zip(b1, flicker_rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", fontsize=8.1, color=PALETTE["rust"])
    for b, v in zip(b2, avg_lags):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.0f} ms", ha="center", fontsize=8.1, color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("回退闪烁率（%，↓ 越低越稳）", color=PALETTE["rust"])
    ax_r.set_ylabel("平均显示滞后（ms，↓ 越低越快）", color=PALETTE["blue"])
    ax.set_ylim(0, max(flicker_rates) * 1.46)
    ax_r.set_ylim(0, max(avg_lags) * 1.56 + 32)
    ax.set_title("(a) 流式部分结果稳定器：闪烁抑制 vs. 滞后权衡", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    style_dual_axis(ax, ax_r, PALETTE["rust"], PALETTE["blue"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=8.0, frameon=True)

    ax = axes[1]
    bins = np.linspace(0.05, 0.95, 10)
    acc_uncal = np.array([0.06, 0.14, 0.21, 0.29, 0.36, 0.43, 0.50, 0.57, 0.64, 0.72])
    acc_cal = np.array([0.05, 0.15, 0.25, 0.34, 0.44, 0.54, 0.64, 0.74, 0.84, 0.93])
    ece_uncal = float(np.mean(np.abs(bins - acc_uncal)))
    ece_cal = float(np.mean(np.abs(bins - acc_cal)))

    ax.plot([0, 1], [0, 1], color="#666666", linestyle=":", linewidth=1.3, label=r"理想完美校准 ($y = x$)")
    ax.plot(bins, acc_uncal, marker="o", linewidth=2.2, color=PALETTE["rust"],
            label=f"噪声 ASR 未校准 (过度自信, $\\mathrm{{ECE}}={ece_uncal:.3f}$)")
    ax.plot(bins, acc_cal, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["teal"],
            label=f"选择性温度校准后 ($\\mathrm{{ECE}}={ece_cal:.3f}$)")
    ax.fill_between(bins, acc_uncal, bins, color=PALETTE["rust"], alpha=0.12)
    ax.annotate("低信噪比过自信间隙\n(触发下游 Agent 误调用)", xy=(0.85, 0.66), xytext=(0.40, 0.16),
                fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "left", "↖ 越贴近对角线越准", xy=(0.025, 0.64))
    ax.set_xlabel(r"ASR 输出 token 置信度区间 $\hat{p}$")
    ax.set_ylabel("经验 token 正确率")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("(b) 噪声语音识别过自信与置信度校准可靠性曲线", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    metrics = {
        "stabilizer_configs": [
            {"window": w_sz, "repeat_k": rk, "flicker_rate_pct": fr, "avg_lag_ms": lg}
            for (_, w_sz, rk, _), fr, lg in zip(cfgs, flicker_rates, avg_lags)
        ],
        "ece_uncalibrated": ece_uncal,
        "ece_calibrated": ece_cal,
        "confidence_bins": bins.tolist(),
        "accuracy_uncalibrated": acc_uncal.tolist(),
        "accuracy_calibrated": acc_cal.tolist(),
    }
    return save_with_provenance(fig, FIG_DIR / "fig28_ch05_post_asr_stabilizer.png", metrics, seed=2026)


def make_fig29_ch05_s2st_waitk_lagging() -> Path:
    """Simultaneous Speech Translation (S2ST) Wait-k Average Lagging (AL/LAAL) vs Adaptive EMMA frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "LAAL 堵住短译文滞后低估漏洞，自适应单调读/写全面支配固定 Wait-k 前沿")

    ax = axes[0]
    ks = np.arange(1, 11)
    chunk_s = 0.32  # 320 ms speech chunk

    def compute_al_laal(k: int, n_src: int, n_tgt: int, n_ref: int) -> tuple[float, float]:
        # Target step i=0..tau-1 reads g(i) = min(k + i, n_src)
        gamma_al = n_tgt / n_src
        tau_al = min(n_tgt, max(1, n_src - k + 1))
        al = np.mean([min(k + i, n_src) - i / gamma_al for i in range(tau_al)]) * chunk_s
        # Papi et al. (2022) LAAL uses gamma_LAAL = max(|Y|, |Y*|) / |X|
        gamma_laal = max(n_tgt, n_ref) / n_src
        laal = np.mean([min(k + i, n_src) - i / gamma_laal for i in range(tau_al)]) * chunk_s
        return float(al), float(laal)

    al_eq, _ = zip(*[compute_al_laal(int(k), 20, 20, 20) for k in ks])
    al_short, laal_short = zip(*[compute_al_laal(int(k), 20, 14, 20) for k in ks])
    al_long, _ = zip(*[compute_al_laal(int(k), 20, 26, 20) for k in ks])
    # Over-generation (|Y|=1.3|X|=26, |Y*|=20) uniform rate r=1.3: AL_ref underestimates (<0 at small k),
    # while LAAL uses gamma*=max(1.3, 1.0)=1.3 and recovers al_eq > 0 (two-sided protection).
    al_ref_over = [
        float(
            np.mean([
                min(int(k) + i / 1.3, 20.0) - i / 1.0
                for i in range(min(26, int((20 - int(k)) * 1.3) + 1))
            ]) * chunk_s
        )
        for k in ks
    ]

    ax.plot(ks, al_long, marker="^", linewidth=2.0, linestyle=":", color=PALETTE["ochre"],
            label=r"$\mathrm{AL}_{\mathrm{hyp}}$ (偏长译文 $|Y|=1.3|X|$，高估)")
    ax.plot(ks, al_eq, marker="o", markersize=9.5, markerfacecolor="none", markeredgewidth=2.0,
            linewidth=2.5, color=PALETTE["blue"], zorder=4,
            label=r"$\mathrm{AL}=\mathrm{LAAL}$ (等长 $|Y|=|Y^*|=20$)")
    ax.plot(ks, laal_short, marker="D", markersize=5.2, linewidth=1.9, linestyle="-.", color=PALETTE["teal"], zorder=5,
            label=r"$\mathrm{LAAL}$ (短译文 $|Y|=0.7|X|$，修正漏洞)")
    ax.plot(ks, al_short, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["rust"],
            label=r"$\mathrm{AL}_{\mathrm{hyp}}$ (短译文 $|Y|=0.7|X|$，低估甚至为负)")
    ax.plot(ks, al_ref_over, marker="v", markersize=4.8, linewidth=1.85, linestyle=(0, (3, 1, 1, 1)),
            color=PALETTE["plum"], zorder=4,
            label=r"$\mathrm{AL}_{\mathrm{ref}}$ (过生成 $|Y|=1.3|X|$，双向负滞后漏洞)")
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.annotate("AL 双向偷懒漏洞：\n短译与过生成均跌破 0 s！", xy=(1, al_ref_over[0]), xytext=(4.0, -0.58),
                fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.set_xlabel(r"固定前瞻步数 Wait-$k$（每步 0.32 s 语义块）")
    ax.set_ylabel("平均翻译滞后（秒）")
    ax.set_xticks(ks)
    ax.set_ylim(-0.85, 5.75)
    ax.set_title(r"(a) Wait-$k$ 策略下的 AL 长度漏洞与 LAAL 修正解析曲线", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[1]
    lag_waitk = np.array([0.85, 1.35, 1.95, 2.65, 3.45])
    q_waitk = np.array([21.2, 25.4, 28.0, 29.5, 30.3])
    lag_emma = np.array([0.80, 1.25, 1.75, 2.35, 3.10])
    q_emma = np.array([24.1, 27.6, 29.7, 30.8, 31.3])
    offline_ceil = 31.8

    ax.plot(lag_waitk, q_waitk, marker="o", linewidth=2.1, linestyle="--", color=PALETTE["ochre"],
            label=r"固定 Wait-$k$ 策略（未感知语序调序）")
    ax.plot(lag_emma, q_emma, marker="D", linewidth=2.3, color=PALETTE["teal"],
            label="自适应单调注意力 (EMMA / SeamlessStreaming)")
    ax.axhline(offline_ceil, color=PALETTE["slate"], linestyle=":", linewidth=1.4, label="离线整句翻译上限 (Offline)")
    ax.annotate("相同 ≈1.5 s 滞后下\n动态读/写显著提升译文完整度", xy=(1.50, 28.65), xytext=(1.65, 25.2),
                fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up-left", "↖ 左上更优（低延迟 + 高质量）")
    ax.set_xlabel("平均翻译滞后 LAAL（秒，越低越实时）")
    ax.set_ylabel("同声传译质量 BLEU（示意帕累托曲线）")
    ax.set_xlim(0.34, 3.8)
    ax.set_ylim(19.5, 35.6)
    ax.set_title(r"(b) 固定 Wait-$k$ vs. 自适应单调读/写质量–延迟前沿", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    metrics = {
        "ks": ks.tolist(),
        "al_equal_s": list(al_eq),
        "al_long_1p3x_s": list(al_long),
        "al_short_0p7x_s": list(al_short),
        "laal_short_0p7x_s": list(laal_short),
        "waitk_pareto": {"laal_s": lag_waitk.tolist(), "bleu": q_waitk.tolist()},
        "emma_pareto": {"laal_s": lag_emma.tolist(), "bleu": q_emma.tolist()},
        "offline_ceiling_bleu": offline_ceil,
    }
    return save_with_provenance(fig, FIG_DIR / "fig29_ch05_s2st_waitk_lagging.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 6: fig30 .. fig34
# ---------------------------------------------------------------------------

def make_fig30_ch06_ar_tts_entropy_loop() -> Path:
    """Autoregressive codec TTS entropy collapse / repetition loop vs RAS & frame-rate sensitivity."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "低温与高帧率易触发暴露偏差熵坍塌，RAS 采样与 12.5 Hz 低帧率稳住合成")

    ax = axes[0]
    steps = np.arange(1, 121)
    ent_ras = 1.95 + 0.35 * np.sin(2 * np.pi * steps / 18.0) + rng.normal(0.0, 0.14, size=steps.size)
    ent_ras = np.clip(ent_ras, 0.9, 3.1)
    ent_loop = ent_ras.copy()
    decay = 1.0 / (1.0 + np.exp((steps - 46.0) / 3.8))
    ent_loop = 0.16 + (ent_loop - 0.16) * decay + rng.normal(0.0, 0.04, size=steps.size) * (1.0 - decay)
    ent_loop = np.clip(ent_loop, 0.06, 3.1)

    ax.plot(steps, ent_ras, color=PALETTE["teal"], linewidth=2.1, label="RAS 重复感知采样 + Top-$p$ (健康熵带)")
    ax.plot(steps, ent_loop, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="贪婪/低温解码 (第 46 步陷入复读吸引子)")
    ax.axhspan(1.1, 2.6, color=PALETTE["teal"], alpha=0.09)
    ax.text(8.0, 1.24, "健康中熵走廊", fontsize=8.1, color=PALETTE["teal"])
    ax.axvline(46, color=PALETTE["rust"], linestyle=":", linewidth=1.2)
    ax.annotate("暴露偏差锁死循环\n" + r"$H(p_t) < 0.25\,\mathrm{nats}$", xy=(58, 0.24), xytext=(64, 1.02),
                fontsize=8.3, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlabel(r"自回归语音 token 解码步 $t$")
    ax.set_ylabel(r"单步预测分布香农熵 $H(p_t)$（nats）")
    ax.set_xlim(1, 120)
    ax.set_ylim(0.0, 3.35)
    ax.set_title("(a) AR 语音合成的熵坍塌复读陷阱与 RAS 缓解", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax = axes[1]
    temps = np.linspace(0.2, 1.4, 61)  # include the reported operating point 0.8

    def fail_rate(t_arr: np.ndarray, rate_mult: float) -> np.ndarray:
        rep = 0.28 * np.exp(-((t_arr - 0.15) / 0.24) ** 2)
        gib = 0.24 * np.exp(-((t_arr - 1.55) / 0.30) ** 2)
        base = 0.012
        return np.clip((base + rep + gib) * rate_mult * 100.0, 0.5, 48.0)

    fr_75 = fail_rate(temps, 1.65)
    fr_25 = fail_rate(temps, 1.00)
    fr_12 = fail_rate(temps, 0.55)
    ax.plot(temps, fr_75, color=PALETTE["rust"], linewidth=2.1, linestyle=":",
            label="75 Hz 展平高帧率（长序列暴露偏差放大）")
    ax.plot(temps, fr_25, color=PALETTE["ochre"], linewidth=2.1, linestyle="--",
            label="25 Hz 单流 FSQ (CosyVoice 型)")
    ax.plot(temps, fr_12, color=PALETTE["teal"], linewidth=2.3,
            label="12.5 Hz 低帧率多码本 (Qwen3-TTS 型)")
    ax.axvspan(0.65, 0.95, color=PALETTE["teal"], alpha=0.10)
    ax.text(0.80, 18.0, "稳定采样甜点区\n" + r"$T \in [0.65, 0.95]$", ha="center", fontsize=8.2, color=PALETTE["teal"])
    ax.text(0.34, 38.0, "低温复读", ha="left", fontsize=8.2, color=PALETTE["rust"])
    ax.text(1.36, 35.5, "高温漏字/乱码", ha="right", fontsize=8.2, color=PALETTE["rust"])
    add_better_corner(ax, "down-right", "↓ 失稳率越低越稳", xy=(0.86, 0.52))
    ax.set_xlabel(r"采样温度 $T_{\mathrm{temp}}$")
    ax.set_ylabel("示意合成失稳率（复读 + 跳字，%）")
    ax.set_xlim(0.2, 1.4)
    ax.set_ylim(0, 53)
    ax.set_title("(b) 温度与编解码帧率对 AR 合成稳定性的联合影响", fontsize=10.1, pad=8)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    idx_08 = int(np.argmin(np.abs(temps - 0.8)))
    metrics = {
        "mean_entropy_ras_nats": float(np.mean(ent_ras)),
        "mean_entropy_loop_post50_nats": float(np.mean(ent_loop[50:])),
        "fail_rate_at_T0p8_pct": {
            "75hz_flatten": float(fr_75[idx_08]),
            "25hz_fsq": float(fr_25[idx_08]),
            "12p5hz_multicodebook": float(fr_12[idx_08]),
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig30_ch06_ar_tts_entropy_loop.png", metrics, seed=2026)


def make_fig31_ch06_otcfm_nfe_tradeoff() -> Path:
    """Exact numerical ODE error vs NFE (1..32): Curved Diffusion vs OT-CFM vs MeanFlow/Consistency Distillation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.32, top=0.81)
    add_takeaway_suptitle(fig, "OT-CFM 直线流配合少步去 CFG 蒸馏，将声学解码延迟压进 100 ms 红线内")

    x0 = np.array([-1.5, -1.0], dtype=np.float64)
    x1 = np.array([2.0, 1.6], dtype=np.float64)
    nfes = np.array([1, 2, 4, 8, 16, 32], dtype=int)

    # Zero-integral curved perturbation with nonzero 2nd-derivative quadratic term so Midpoint exhibits true O(1/N^2)
    def curved_vel(tau: float) -> np.ndarray:
        return (x1 - x0) + np.array([
            1.2 * np.pi * np.cos(np.pi * tau) + 1.4 * (3.0 * tau * tau - 1.0),
            -1.4 * np.pi * np.cos(2.0 * np.pi * tau) + 1.0 * (3.0 * tau * tau - 1.0),
        ])

    err_curved_euler = []
    err_curved_mid = []
    err_ot_euler = []
    err_meanflow = []
    for n in nfes:
        dt = 1.0 / n
        xc = x0.copy()
        for s in range(n):
            xc = xc + dt * curved_vel(s * dt)
        err_curved_euler.append(float(np.linalg.norm(xc - x1)))

        xm = x0.copy()
        for s in range(n):
            t_mid = (s + 0.5) * dt
            xm = xm + dt * curved_vel(t_mid)
        err_curved_mid.append(float(np.linalg.norm(xm - x1)))

        xo = x0.copy()
        for s in range(n):
            t_s = s * dt
            v_ot = (x1 - x0) + 0.12 * np.array([np.pi * np.cos(np.pi * t_s), -0.5 * np.pi * np.cos(2 * np.pi * t_s)])
            xo = xo + dt * v_ot
        err_ot_euler.append(float(np.linalg.norm(xo - x1)))

        err_meanflow.append(float(0.032 / (n ** 0.35)))

    ax = axes[0]
    ax.axvspan(0.85, 2.35, color=PALETTE["teal"], alpha=0.08, zorder=0)
    ax.text(1.42, 14.5, "少步甜点\n(N=1～2)", ha="center", va="top", fontsize=8.0, color=PALETTE["teal"])
    ax.plot(nfes, err_curved_euler, marker="o", linewidth=2.1, color=PALETTE["rust"], label=r"弯曲扩散 + Euler（$\mathcal{O}(1/N)$ 一阶误差）")
    ax.plot(nfes, err_curved_mid, marker="s", linewidth=2.0, linestyle="--", color=PALETTE["ochre"], label=r"弯曲扩散 + Midpoint（$\mathcal{O}(1/N^2)$ 二阶）")
    ax.plot(nfes, err_ot_euler, marker="^", linewidth=2.2, color=PALETTE["blue"], label="OT-CFM 近似直线流 + Euler")
    ax.plot(nfes, err_meanflow, marker="D", linewidth=2.3, linestyle="-.", color=PALETTE["teal"], label="MeanFlow / 一致性少步蒸馏")
    add_better_corner(ax, "up-right", "↙ 左下更优（少步 + 低误差）")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(nfes)
    ax.set_xticklabels([str(int(n)) for n in nfes])
    ax.set_ylim(2e-4, 28.0)
    ax.set_xlabel(r"ODE 积分步数 $N$（对数刻度）")
    ax.set_ylabel(r"终点潜空间 $L_2$ 漂移误差（对数刻度）")
    ax.set_title("(a) 不同向量场与少步蒸馏的终点积分误差对比", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    ax = axes[1]
    modes = ["弯曲扩散\n32步+CFG", "OT-CFM\n16步+CFG", "OT-CFM\n10步+CFG", "MeanFlow\n2步(去CFG)", "单步蒸馏\n1步(去CFG)"]
    eff_nfe = [64, 32, 20, 2, 1]
    lat_ms = [n * 6.5 + 18.0 for n in eff_nfe]
    cols = [PALETTE["rust"], PALETTE["ochre"], PALETTE["blue"], PALETTE["teal"], PALETTE["plum"]]
    bars = ax.barh(modes[::-1], lat_ms[::-1], color=cols[::-1], edgecolor="#222222", linewidth=0.65)
    for bar, l_val, n_val in zip(bars, lat_ms[::-1], eff_nfe[::-1]):
        lbl_bbox = (
            {"boxstyle": "round,pad=0.18", "facecolor": PANEL_BG, "edgecolor": "none", "alpha": 1.0}
            if l_val < 120.0 else None
        )
        ms_str = f"{l_val:.1f}" if abs(l_val - round(l_val)) > 1e-6 else f"{l_val:.0f}"
        ax.text(l_val + 9.0, bar.get_y() + bar.get_height() / 2, f"{ms_str} ms ({n_val} NFE)",
                va="center", fontsize=8.4, zorder=8, bbox=lbl_bbox)
    ax.axvline(100.0, color=PALETTE["rust"], linestyle="--", linewidth=1.45, zorder=2)
    ax.text(114.0, 0.22, "100 ms 实时首包红线", fontsize=8.2, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down-right", "← 越左首包延迟越低")
    ax.set_xlim(0, 620)
    ax.set_xlabel("单块声学解码估算延迟（ms，按 6.5 ms/NFE + 18 ms 声码）")
    ax.set_title("(b) CFG 去冗余蒸馏对流式首包延迟的压缩效果", fontsize=10.0, pad=8)
    ax.grid(True, axis="x")

    metrics = {
        "nfes": nfes.tolist(),
        "err_curved_euler": err_curved_euler,
        "err_curved_midpoint": err_curved_mid,
        "err_ot_cfm_euler": err_ot_euler,
        "err_meanflow": err_meanflow,
        "modes_latency": [
            {"mode": m.replace("\n", " "), "effective_nfe": n, "latency_ms": l}
            for m, n, l in zip(modes, eff_nfe, lat_ms)
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig31_ch06_otcfm_nfe_tradeoff.png", metrics)


def make_fig32_ch06_cfg_formant_overshoot() -> Path:
    """CFG guidance scale w_cfg=1..8 spectral formant overshoot computed directly via cfg_velocity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.15))
    fig.subplots_adjust(wspace=0.34, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "CFG 强度过大会线性放大共振峰导致削波失真，实用甜点锁定 w = 1.5～2.5（频谱代理示意）")

    freqs = np.linspace(0.0, 8000.0, 256)
    s_u = -36.0 - 0.0022 * freqs
    formants = (
        14.0 * np.exp(-0.5 * ((freqs - 730.0) / 130.0) ** 2)
        + 11.5 * np.exp(-0.5 * ((freqs - 1090.0) / 170.0) ** 2)
        + 7.5 * np.exp(-0.5 * ((freqs - 2440.0) / 260.0) ** 2)
    )
    hf_ripple = 1.6 * np.sin(2 * np.pi * freqs / 620.0) * (1.0 / (1.0 + np.exp(-(freqs - 3500.0) / 500.0)))
    s_c = s_u + formants + hf_ripple

    ax = axes[0]
    peak_db_by_w: dict[str, float] = {}
    for w_val, col, ls, lbl in [
        (1.0, PALETTE["slate"], ":", r"$w_{\mathrm{cfg}} = 1.0$（条件基线，对比度偏弱）"),
        (2.0, PALETTE["teal"], "-", r"$w_{\mathrm{cfg}} = 2.0$（推荐甜点，共振峰清晰自然）"),
        (5.0, PALETTE["ochre"], "--", r"$w_{\mathrm{cfg}} = 5.0$（过强引导，高频金属纹波显现）"),
        (8.0, PALETTE["rust"], "-.", r"$w_{\mathrm{cfg}} = 8.0$（严重过冲，谐波削波失真！）"),
    ]:
        s_out = cfg_velocity(s_c, s_u, w_cfg=w_val)
        peak_db_by_w[f"w_{w_val:.1f}"] = float(np.max(s_out))
        ax.plot(freqs / 1000.0, s_out, color=col, linestyle=ls, linewidth=2.0, label=lbl)
    ax.axhline(0.0, color=PALETTE["rust"], linestyle=":", linewidth=1.35)
    ax.axhspan(0.0, 102.0, color=PALETTE["rust"], alpha=0.045, zorder=0)
    ax.text(5.45, 4.5, "0 dBFS 削波/过饱和警戒线", ha="center", va="bottom", fontsize=8.1, color=PALETTE["rust"])
    ax.set_xlabel(r"频率 $f$（kHz）")
    ax.set_ylabel("未限幅引导对数谱包络（dBFS）")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-68, 104)
    ax.set_title(r"(a) CFG 强度 $w_{\mathrm{cfg}}$ 对共振峰与高频纹波的线性放大", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax = axes[1]
    ws = np.linspace(1.0, 8.0, 57)
    s_ideal = s_u + 1.65 * formants
    dist_l2 = []
    align_score = []
    for wv in ws:
        s_out = cfg_velocity(s_c, s_u, w_cfg=float(wv))
        dist_l2.append(float(np.sqrt(np.mean((s_out - s_ideal) ** 2))))
        align = 0.62 + 0.34 * (1.0 - np.exp(-1.15 * (wv - 0.7))) - 0.014 * max(0.0, wv - 4.0) ** 2
        align_score.append(align * 100.0)

    ax.plot(ws, dist_l2, color=PALETTE["rust"], linewidth=2.2, label="频谱过冲畸变 RMS (dB，左轴)")
    ax_r = ax.twinx()
    ax_r.plot(ws, align_score, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="文本–语音对齐度（%，右轴）")
    ax.axvspan(1.5, 2.5, color=PALETTE["teal"], alpha=0.12)
    ax.text(2.0, 6.4, "实用甜点\n" + r"$w \in [1.5, 2.5]$", ha="center", fontsize=8.2, color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.6})
    ax.set_xlabel(r"无分类器引导强度 $w_{\mathrm{cfg}}$")
    ax.set_ylabel("频谱过冲 RMS 失真（dB，↓ 越低越好）", color=PALETTE["rust"])
    ax_r.set_ylabel("文本对齐度代理分（%，↑ 越高越好）", color=PALETTE["blue"])
    ax.set_xlim(1.0, 8.0)
    ax.set_ylim(0, 28.5)
    ax_r.set_ylim(55, 108)
    ax.set_title("(b) CFG 引导强度与频谱失真的倒 U 型权衡", fontsize=10.0, pad=8)
    ax.grid(True)
    style_dual_axis(ax, ax_r, PALETTE["rust"], PALETTE["blue"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.0, frameon=True)

    opt_idx = int(np.argmin(dist_l2))
    metrics = {
        "peak_envelope_db_by_w": peak_db_by_w,
        "min_rms_distortion_w": float(ws[opt_idx]),
        "min_rms_distortion_db": float(dist_l2[opt_idx]),
        "sample_points": {
            f"w_{ws[i]:.1f}": {"rms_dist_db": dist_l2[i], "align_score_pct": align_score[i]}
            for i in (0, 8, 32, 56)
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig32_ch06_cfg_formant_overshoot.png", metrics)


def make_fig33_ch06_seed_tts_frontier() -> Path:
    """Verified Seed-TTS-Eval Zero-Shot Voice Cloning Frontier (r2_02 Table 5B exact verified numbers)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.25))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "零样本克隆的识别错率和说话人相似度须分开比较")

    ax = axes[0]
    pts_a = [
        ("Qwen3-TTS-12Hz-1.7B", 1.24, 0.77, True, (36, -22)),
        ("CosyVoice 3 (1.5B, RL)", 1.45, 0.71, False, (-42, 22)),
        ("MiniMax-Speech", 1.65, 0.83, False, (-78, 4)),
        ("VoxCPM2 (48k)", 1.84, 0.97, True, (12, -16)),
        ("F5-TTS", 1.83, 1.56, True, (12, -4)),
        ("FireRedTTS 2", 1.95, 1.14, True, (12, -10)),
        ("Human Ref", 2.14, 1.26, None, (-74, -18)),
        ("IndexTTS 2", 2.23, 1.03, True, (-66, 14)),
        ("MaskGCT", 2.62, 2.27, True, (12, 4)),
        ("VibeVoice-1.5B", 3.04, 1.16, True, (12, 12)),
    ]
    for name, en_wer, zh_cer, is_open, offs in pts_a:
        if is_open is None:
            col, mk, sz = PALETTE["rust"], "*", 145
        elif is_open:
            col, mk, sz = PALETTE["teal"], "o", 78
        else:
            col, mk, sz = PALETTE["blue"], "^", 82
        ax.scatter([en_wer], [zh_cer], color=col, marker=mk, s=sz, edgecolor="#111111", zorder=5)
        ap = {"arrowstyle": "-", "color": "#777777", "lw": 0.65}
        ha_lbl = "left"
        if name == "Qwen3-TTS-12Hz-1.7B":
            ha_lbl = "right"
            ap["relpos"] = (0.72, 1.0)
        ax.annotate(name, (en_wer, zh_cer), textcoords="offset points", xytext=offs, ha=ha_lbl, fontsize=8.0,
                    arrowprops=ap)
    ax.scatter([], [], color=PALETTE["teal"], marker="o", edgecolor="#111111", s=62, label="开源模型 (Open Weights)")
    ax.scatter([], [], color=PALETTE["blue"], marker="^", edgecolor="#111111", s=66, label="闭源商用 (Proprietary)")
    ax.scatter([], [], color=PALETTE["rust"], marker="*", edgecolor="#111111", s=115, label="真人参考真值 (Human)")
    add_better_corner(ax, "up-left", "↗ 右上更优（中英错率双低）")
    ax.set_xlim(0.76, 3.35)
    ax.set_ylim(0.46, 2.52)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Seed-TTS-Eval test-en WER（%，向右更低更优）")
    ax.set_ylabel("Seed-TTS-Eval test-zh CER（%，向上更低更优）")
    ax.set_title("(a) Seed-TTS-Eval 中英双语零样本可懂度前沿", fontsize=10.2, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    pts_b = [
        ("Seed-TTS", 1.12, 0.796, False, (-68, 6)),
        ("VoxCPM2", 0.97, 0.795, True, (12, 6)),
        ("MiniMax", 0.83, 0.783, False, (-4, -15)),
        ("CosyVoice 3 (1.5B, base)", 1.12, 0.781, False, (-124, -8)),
        ("MaskGCT", 2.27, 0.774, True, (12, 8)),
        ("IndexTTS 2", 1.03, 0.765, True, (12, -2)),
        ("CosyVoice 2", 1.45, 0.757, True, (-82, 10)),
        ("Human Ref", 1.26, 0.755, None, (-34, -46)),
        ("VibeVoice-1.5B", 1.16, 0.744, True, (14, -14)),
        ("F5-TTS", 1.56, 0.741, True, (-56, -14)),
        ("Spark-TTS", 1.20, 0.660, True, (12, 4)),
    ]
    for name, cer, sim, is_open, offs in pts_b:
        if is_open is None:
            col, mk, sz = PALETTE["rust"], "*", 145
        elif is_open:
            col, mk, sz = PALETTE["teal"], "o", 78
        else:
            col, mk, sz = PALETTE["blue"], "^", 82
        ax.scatter([cer], [sim], color=col, marker=mk, s=sz, edgecolor="#111111", zorder=5)
        ha_b = "center" if name == "MiniMax" else "left"
        ax.annotate(name, (cer, sim), textcoords="offset points", xytext=offs, ha=ha_b, fontsize=8.0,
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65})
    ax.axhline(0.755, color=PALETTE["rust"], linestyle=":", linewidth=1.15)
    ax.text(2.44, 0.751, "真人参考 SIM-o = 0.755", ha="left", va="top", fontsize=8.0, color=PALETTE["rust"])
    add_better_corner(ax, "up-left", "↗ 右上更优（低错率 + 高相似）")
    ax.set_xlim(0.55, 2.52)
    ax.set_ylim(0.64, 0.830)
    ax.invert_xaxis()
    ax.set_xlabel("Seed-TTS-Eval test-zh CER（%，向右更优）")
    ax.set_ylabel("WavLM-Large 说话人相似度 SIM-o（越高越像）")
    ax.set_title("(b) 中文克隆保真度 SIM-o 与字错率 CER 权衡（同口径）", fontsize=10.2, pad=8)
    ax.grid(True)

    fig.text(0.5, 0.01,
             "来源含 CosyVoice 3 表 4、Qwen3-TTS 与 VoxCPM2。CosyVoice 3 左图为 RL 版，右图为原版。",
             ha="center", fontsize=8.0, color="#5A554D")

    metrics = {
        "en_zh_intelligibility": [
            {"model": n, "test_en_wer_pct": ew, "test_zh_cer_pct": zc, "open_weights": op}
            for n, ew, zc, op, _ in pts_a
        ],
        "zh_speaker_similarity_sim_o": [
            {"model": n, "test_zh_cer_pct": zc, "sim_o": sm, "open_weights": op}
            for n, zc, sm, op, _ in pts_b
        ],
    }
    return save_with_provenance(fig, FIG_DIR / "fig33_ch06_seed_tts_frontier.png", metrics)


def make_fig34_ch06_capt_gop_scoring() -> Path:
    """Compare the two scores for /ae/ on the six-frame E05-17 cases."""
    from codes.chapters.ch06.core.tts_align_prosody import (
        classical_forced_alignment_gop, ctc_gop_segmentation_free,
    )

    # E05-17 weights in the order blank, /k/, /ae/, /t/, /e/.
    clean = np.array([
        [8, 86, 2, 2, 2], [10, 84, 2, 2, 2],
        [8, 2, 86, 2, 2], [10, 2, 84, 2, 2],
        [8, 2, 2, 86, 2], [12, 2, 2, 82, 2],
    ], dtype=float) / 100
    misread = clean.copy()
    misread[2:4] = [[.08, .02, .03, .02, .85], [.10, .02, .03, .02, .83]]
    shifted = clean.copy()
    shifted[2:] = [[.10, .82, .04, .02, .02], clean[2], clean[2], [.10, .02, .02, .84, .02]]
    cases = ("干净", "错音", "偏移")
    scores = []
    for case, post in zip(cases, (clean, misread, shifted)):
        lp = np.log(post)
        sf = ctc_gop_segmentation_free(lp, [1, 2, 3])["per_phoneme"][1]["gop_sf"]
        fa = classical_forced_alignment_gop(lp, [(2, 2, 4)], exclude_blank=True)[0]["gop_fa"]
        scores.append({"case": case, "gop_sf_nats": sf, "gop_fa_nats": fa})

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.32, top=0.81)
    add_takeaway_suptitle(fig, "元音后移一帧时，固定窗误报，CTC 路径求和仍能识别正确发音")
    ax = axes[0]
    im = ax.imshow(shifted.T, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    for boundary in (1.5, 3.5):
        ax.axvline(boundary, color=PALETTE["rust"], linestyle="--", linewidth=1.6)
    for t, frame in enumerate(shifted):
        for phone, prob in enumerate(frame):
            ax.text(t, phone, f"{prob:.2f}", ha="center", va="center", fontsize=8.6,
                    color="#FFFFFF" if prob > .5 else "#222222")
    ax.set_yticks(range(5), ["blank", "/k/", "/ae/", "/t/", "/e/"])
    ax.set_xticks(range(6))
    ax.set_xlabel("帧索引（虚线间为固定窗 [2, 4)，元音实际占 [3, 5)）")
    ax.set_title("(a) 偏移组的帧后验概率（六帧受控算例）", fontsize=10.0, pad=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    x = np.arange(len(cases))
    for key, shift, color, hatch, label in [
        ("gop_sf_nats", -0.21, "teal", "", "无切分 CTC 网格边缘化 (GOP-SF)"),
        ("gop_fa_nats", 0.21, "ochre", "///", "固定窗 [2, 4) (GOP-FA)"),
    ]:
        bars = ax.bar(x + shift, [d[key] for d in scores], width=0.36, color=PALETTE[color],
                      edgecolor="#222222", linewidth=.65, hatch=hatch, label=label)
        for bar in bars:
            v = bar.get_height()
            txt = f"{v:.5f}" if abs(v) < .02 else f"{v:.4f}"
            if abs(v) < 0.05:
                dx_zero = -0.045 if shift < 0 else 0.045
                ax.text(bar.get_x() + bar.get_width() / 2 + dx_zero, max(v, 0.0) + 0.14, txt,
                        ha="center", va="bottom", fontsize=8.0)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, v - 0.12, txt,
                        ha="center", va="top", fontsize=8.0)
    threshold = -1.0
    ax.axhline(threshold, color=PALETTE["rust"], linestyle=":", linewidth=1.35,
               label="示意报警线 (GOP < −1)")
    ax.set_xticks(x, cases)
    ax.set_ylim(-7.0, 0.95)
    ax.set_ylabel("元音 /ae/ 发音优度（nats）")
    ax.set_title("(b) 同一目标元音的三组对照（固定窗 vs. CTC 路径）", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, borderpad=.4)
    metrics = {"alarm_threshold_nats": threshold, "vowel_gop_scores": scores}
    return save_with_provenance(fig, FIG_DIR / "fig34_ch06_capt_gop_scoring.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 7: fig35 .. fig39
# ---------------------------------------------------------------------------

def make_fig35_ch07_clap_infonce_matrix() -> Path:
    """CLAP symmetric Audio-Text InfoNCE cosine similarity matrix & temperature tau sensitivity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.30))
    fig.subplots_adjust(wspace=0.36, top=0.83, bottom=0.19)
    add_takeaway_suptitle(fig, r"温标 $T_{\mathrm{temp}} \approx 0.07$ 在训练中段精准放大难负例梯度，收敛后期边距拉大后梯度自然回落")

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
            ax.text(c, r, f"{sim[r, c]:.2f}", ha="center", va="center", color=tc, fontsize=8.4)
    # Highlight the 4 hard-negative off-diagonal cells (rain<->footsteps, bark<->siren)
    for r_hn, c_hn in [(2, 5), (5, 2), (3, 4), (4, 3)]:
        ax.add_patch(
            Rectangle(
                (c_hn - 0.48, r_hn - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor=PALETTE["rust"],
                linewidth=2.1,
                zorder=6,
            )
        )
    ax.text(0.00, -0.23, "红框 = 4 组高混淆难负例（雨声/脚步 0.34、狗吠/警笛 0.31）",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color=PALETTE["rust"])
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels, fontsize=8.2, rotation=24, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlabel(r"文本描述嵌入 $\mathbf{e}_j^t$")
    ax.set_ylabel(r"音频片段嵌入 $\mathbf{e}_i^a$")
    ax.set_title("(a) CLAP 收敛后期音–文相似度矩阵（红框为难负例）", fontsize=10.1, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\cos(\mathbf{e}^a, \mathbf{e}^t)$", fontsize=8.6)

    ax = axes[1]
    taus = np.geomspace(0.015, 0.50, 120)
    # Mid-training hard-negative regime (pos=0.55 vs hard-neg=0.35) where T~0.07-0.10 drives peak gradient
    sim_mid = np.array([
        [0.55, 0.22, 0.18, 0.25, 0.21, 0.23],
        [0.21, 0.56, 0.24, 0.19, 0.26, 0.20],
        [0.19, 0.23, 0.55, 0.22, 0.24, 0.35],
        [0.24, 0.18, 0.21, 0.56, 0.35, 0.22],
        [0.20, 0.25, 0.22, 0.34, 0.57, 0.19],
        [0.22, 0.19, 0.35, 0.23, 0.18, 0.54],
    ], dtype=np.float64)

    def symmetric_loss(logits: np.ndarray) -> float:
        normalizers = [np.logaddexp.reduce(logits, axis=i) for i in (0, 1)]
        return float(np.mean(0.5 * (normalizers[0] + normalizers[1]) - np.diag(logits)))

    losses_mid, grad_mid = [], []
    losses_late, grad_late = [], []
    for tau in taus:
        logits_m = sim_mid / tau
        losses_mid.append(symmetric_loss(logits_m))
        row_m = logits_m[2]
        probs_m = np.exp(row_m - np.max(row_m))
        probs_m /= probs_m.sum()
        grad_mid.append(float(probs_m[5] / tau))

        logits_l = sim / tau
        losses_late.append(symmetric_loss(logits_l))
        row_l = logits_l[2]
        probs_l = np.exp(row_l - np.max(row_l))
        probs_l /= probs_l.sum()
        grad_late.append(float(probs_l[5] / tau))

    ax.axvspan(0.05, 0.10, color=PALETTE["teal"], alpha=0.10, zorder=0)
    ax.axvline(0.07, color=PALETTE["teal"], linestyle=":", linewidth=1.4)
    ax.plot(taus, losses_mid, color=PALETTE["blue"], linewidth=2.2,
            label="训练中段 InfoNCE 损失 (pos=0.55, 左轴)")
    ax.plot(taus, losses_late, color=PALETTE["blue"], linewidth=1.5, linestyle="--", alpha=0.50,
            label="收敛后期对称损失 (左轴)")
    ax_r = ax.twinx()
    ax_r.plot(taus, grad_mid, color=PALETTE["rust"], linewidth=2.3, marker="o", markevery=15, markersize=3.8,
              label="训练中段难负例梯度 (0.55 vs 0.35, 右轴)")
    ax_r.plot(taus, grad_late, color=PALETTE["rust"], linewidth=1.5, linestyle="--", alpha=0.50,
              label="收敛后期难负例梯度 (0.85 vs 0.34, 右轴)")

    peak_idx = int(np.argmax(grad_mid))
    ax_r.scatter([taus[peak_idx]], [grad_mid[peak_idx]], color=PALETTE["rust"], s=65, edgecolor="#111111", zorder=6)
    ax_r.annotate(f"中段梯度峰 $T_{{\\mathrm{{temp}}}}\\approx {taus[peak_idx]:.2f}$\nCLAP 常用温标 0.05～0.07\n正落于高梯度驱动区",
                  xy=(taus[peak_idx], grad_mid[peak_idx]), xytext=(0.54, 1.46), ha="right", va="center",
                  fontsize=8.0, color=PALETTE["teal"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=0.12"},
                  bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xscale("log")
    tick_vals = [0.02, 0.05, 0.07, 0.1, 0.2, 0.5]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(["0.02", "0.05", "0.07", "0.10", "0.20", "0.50"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"对比温度系数 $T_{\mathrm{temp}}$（对数刻度）")
    ax.set_ylabel("对称 InfoNCE 损失（nats，左轴）", color=PALETTE["blue"])
    ax_r.set_ylabel("难负例梯度权重（右轴）", color=PALETTE["rust"])
    ax.set_xlim(0.015, 0.65)
    ax.set_ylim(-0.05, 2.75)
    ax_r.set_ylim(-0.05, 2.50)
    ax.set_title(r"(b) 温度系数 $T_{\mathrm{temp}}$ 在训练中段 vs. 后期对梯度的调控", fontsize=10.0, pad=8)
    ax.grid(True, which="major", alpha=0.65)
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["rust"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    off_mask = ~np.eye(6, dtype=bool)
    metrics = {
        "labels": labels,
        "diag_sim_mean": float(np.mean(np.diag(sim))),
        "off_diag_sim_max": float(np.max(sim[off_mask])),
        "hard_neg_grad_peak_tau": float(taus[peak_idx]),
        "hard_neg_grad_peak_val": float(grad_mid[peak_idx]),
        "sample_losses": {
            f"tau_{t:.2f}": symmetric_loss(sim_mid / t)
            for t in (0.05, 0.07, 0.20, 0.50)
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig35_ch07_clap_infonce_matrix.png", metrics)


def make_fig36_ch07_mmau_mmar_leaderboard() -> Path:
    """Verified MMAU & MMAR SOTA leaderboard + Step-Audio-R1 controlled suite (r2_02 Tables 2A & 2B(i))."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "深层推理基准 MMAR 显著拉开模型差距，声学锚定推理带来跨任务跃升")

    ax = axes[0]
    models = [
        ("Gemini 3.1 Pro", 81.1, 83.7, False),
        ("Qwen3.5-Omni-Plus", 82.2, 80.0, False),
        ("Qwen3.5-Omni-Flash", 80.4, 74.0, False),
        ("Gemini 2.5 Pro", 77.4, 74.7, False),
        ("Qwen3-Omni-30B-Think", 75.4, 66.4, True),
        ("GPT-4o Audio", 72.9, 63.5, False),
        ("Audio Flamingo 3 (+Think)", 74.3, 60.1, True),
        ("Qwen2.5-Omni-7B", 65.6, 56.7, True),
    ]
    y = np.arange(len(models))[::-1]
    h = 0.36
    mmau_vals = [m[1] for m in models]
    mmar_vals = [m[2] for m in models]
    names = [m[0] + (" ★" if m[3] else "") for m in models]

    b1 = ax.barh(y + h / 2, mmau_vals, height=h, color=PALETTE["blue"], alpha=0.86, edgecolor="#333333", linewidth=0.55, label="MMAU (%)")
    b2 = ax.barh(y - h / 2, mmar_vals, height=h, color=PALETTE["ochre"], alpha=0.84, edgecolor="#333333", linewidth=0.55, hatch="//", label="MMAR 多步推理 (%)")
    for bar, v in zip(b1, mmau_vals):
        ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.0)
    for bar, v in zip(b2, mmar_vals):
        ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.0)
    add_better_corner(ax, "down-right", "→ 准确率越高越好", xy=(0.975, 0.28))
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    ax.set_xlim(45, 96)
    ax.set_xlabel("准确率（%，★ 标示开源权重）")
    ax.set_title("(a) MMAU vs. MMAR 深层声学推理前沿（2026-12）", fontsize=10.1, pad=8)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.1, frameon=True)

    ax = axes[1]
    tasks = ["Big-Bench\nAudio", "Spoken\nMQA", "MMSU", "MMAU", "Wild\nSpeech", "平均\nAvg"]
    s2 = [59.1, 88.8, 64.3, 78.0, 51.1, 68.3]
    g25 = [96.1, 94.8, 79.3, 77.4, 60.0, 81.5]
    sr1 = [98.7, 95.2, 75.9, 77.7, 70.6, 83.6]
    g3 = [92.1, 95.3, 82.9, 78.9, 76.4, 85.1]

    xt = np.arange(len(tasks))
    w = 0.20
    ax.bar(xt - 1.5 * w, s2, width=w, color=PALETTE["slate"], alpha=0.84, edgecolor="#333333", linewidth=0.5, label="Step-Audio 2 (无推理)")
    ax.bar(xt - 0.5 * w, g25, width=w, color=PALETTE["ochre"], alpha=0.86, edgecolor="#333333", linewidth=0.5, label="Gemini 2.5 Pro")
    ax.bar(xt + 0.5 * w, sr1, width=w, color=PALETTE["teal"], alpha=0.90, edgecolor="#222222", linewidth=0.6, label="Step-Audio-R1 (MGRD 开源)")
    ax.bar(xt + 1.5 * w, g3, width=w, color=PALETTE["blue"], alpha=0.86, edgecolor="#333333", linewidth=0.5, label="Gemini 3 Pro")
    ax.annotate("+39.6 pp\n(MGRD 跃升)", xy=(0 + 0.5 * w, 98.7), xytext=(1.75, 102.0), fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.05},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up", "↑ 越高越好", xy=(0.975, 0.77))
    ax.set_xticks(xt)
    ax.set_xticklabels(tasks, fontsize=8.4)
    ax.set_ylim(30, 136)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_ylabel("同评测框架 S2T 准确率（%）")
    ax.set_title("(b) Step-Audio-R1 同套件五项声学推理对照", fontsize=10.1, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    metrics = {
        "mmau_mmar": [
            {"model": m[0], "mmau_pct": m[1], "mmar_pct": m[2], "open_weights": m[3]}
            for m in models
        ],
        "step_audio_r1_suite": {
            "tasks": [t.replace("\n", " ") for t in tasks],
            "step_audio_2": s2,
            "gemini_2p5_pro": g25,
            "step_audio_r1": sr1,
            "gemini_3_pro": g3,
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig36_ch07_mmau_mmar_leaderboard.png", metrics)


def make_fig37_ch07_ser_prosody_confusion() -> Path:
    """SER transcript-only vs prosody-aware confusion matrix & Valence-Arousal circumplex projection."""
    from matplotlib.gridspec import GridSpec

    rng = np.random.default_rng(2026)
    fig = plt.figure(figsize=(14.8, 5.0))
    # Explicit 4-column GridSpec: equal-sized (a) & (b) matrices + dedicated colorbar track + (c) VA space
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.0, 0.055, 1.18], wspace=0.32)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.81, bottom=0.16)
    add_takeaway_suptitle(fig, "仅看转写抹平近半情绪，联合声学韵律将宏平均召回率拉升至 85.5%")

    ax_cm0 = fig.add_subplot(gs[0, 0])
    ax_cm1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax_va = fig.add_subplot(gs[0, 3])

    classes = ["中性", "喜悦", "愤怒", "悲伤"]
    cm_txt = np.array([
        [0.82, 0.08, 0.05, 0.05],
        [0.41, 0.48, 0.06, 0.05],
        [0.36, 0.07, 0.50, 0.07],
        [0.44, 0.05, 0.06, 0.45],
    ])
    cm_aud = np.array([
        [0.86, 0.05, 0.04, 0.05],
        [0.08, 0.84, 0.05, 0.03],
        [0.05, 0.06, 0.87, 0.02],
        [0.09, 0.03, 0.03, 0.85],
    ])

    im_last = None
    for idx_cm, (ax, cm, title) in enumerate([
        (ax_cm0, cm_txt, "(a) 仅看转写文本（宏召回 56.3%）"),
        (ax_cm1, cm_aud, r"(b) 联合声学韵律 $f_0$/能量/语速（85.5%）"),
    ]):
        im_last = ax.imshow(cm, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
        for r in range(4):
            for c in range(4):
                tc = "#FFFFFF" if cm[r, c] > 0.52 else "#1C1E21"
                ax.text(c, r, f"{cm[r, c] * 100:.0f}%", ha="center", va="center", color=tc, fontsize=8.8)
        if idx_cm == 0:
            ax.add_patch(
                Rectangle((-0.46, 0.54), 0.92, 2.92, fill=False, edgecolor=PALETTE["rust"],
                          linestyle="--", linewidth=2.0, zorder=6)
            )
            ax.text(0.02, -0.22, "红框：36%～44% 真情绪被误判为中性！",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color=PALETTE["rust"])
        ax.set_xticks(range(4))
        ax.set_xticklabels(classes, fontsize=8.8)
        ax.set_yticks(range(4))
        ax.set_yticklabels(classes, fontsize=8.8)
        ax.set_xlabel("预测情绪")
        ax.set_ylabel("真实情绪")
        ax.set_title(title, fontsize=10.0, pad=8)

    # Align colorbar height strictly to the rendered equal-aspect matrix box (without premature text draw)
    ax_cm1.apply_aspect()
    pos1 = ax_cm1.get_position()
    pos_c = cax.get_position()
    cax.set_position([pos1.x1 + 0.012, pos1.y0, pos_c.width * 0.85, pos1.height])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label("行归一化召回比例", fontsize=8.4)

    ax = ax_va
    clusters = [
        ("中性", (0.05, -0.05), 0.16, PALETTE["slate"], "o"),
        ("喜悦", (0.68, 0.58), 0.18, PALETTE["teal"], "s"),
        ("愤怒", (-0.65, 0.72), 0.18, PALETTE["rust"], "^"),
        ("悲伤", (-0.58, -0.62), 0.18, PALETTE["blue"], "D"),
    ]
    for name, (mx, my), sd, col, mk in clusters:
        pts = rng.normal(loc=[mx, my], scale=sd, size=(32, 2))
        ax.scatter(pts[:, 0], pts[:, 1], color=col, marker=mk, s=24, alpha=0.74, label=name)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(0.0, 1.44, r"高唤醒：$f_0$ 与能量抬升、语速加快", ha="center", va="top", fontsize=8.0, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.6})
    ax.text(0.56, -0.44, "低唤醒：基频平缓\n停顿延长", ha="center", va="center", fontsize=8.0, color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.6})
    ax.set_xlim(-1.40, 1.25)
    ax.set_ylim(-1.25, 1.50)
    ax.set_xlabel("效价 Valence（负面 ← → 正面）")
    ax.set_ylabel("唤醒度 Arousal（低 ← → 高）")
    ax.set_title("(c) 效价–唤醒度连续情感空间", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, ncol=2, frameon=True)

    metrics = {
        "classes": classes,
        "cm_text_only": cm_txt.tolist(),
        "cm_prosody_audio": cm_aud.tolist(),
        "macro_recall_text_pct": float(np.mean(np.diag(cm_txt)) * 100.0),
        "macro_recall_audio_pct": float(np.mean(np.diag(cm_aud)) * 100.0),
        "va_centers": {name: list(center) for name, center, *_ in clusters},
    }
    return save_with_provenance(fig, FIG_DIR / "fig37_ch07_ser_prosody_confusion.png", metrics, seed=2026)


def make_fig38_ch07_audio_cot_inverted_scaling() -> Path:
    """Audio Chain-of-Thought Inverted Scaling Anomaly vs MGRD Acoustic Grounding (Eq. 7-7 unified)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "纯文本替代思考 TSR 越想越错，声学重锚定打破倒置扩展")

    ax = axes[0]
    toks = np.array([0, 48, 128, 256, 512, 1024], dtype=float)
    acc_tsr = np.array([68.3, 69.8, 67.5, 64.1, 60.4, 56.8])
    acc_mgrd = np.array([68.3, 75.4, 79.8, 82.4, 83.6, 84.3])
    acc_short = np.array([68.3, 74.2, 75.0, 74.1, 72.5, 71.0])

    ax.plot(toks, acc_mgrd, marker="D", linewidth=2.3, color=PALETTE["teal"],
            label="声学重锚定 CoT（ATT / MGRD，单调正向扩展）")
    ax.plot(toks, acc_short, marker="s", linewidth=1.9, linestyle="-.", color=PALETTE["ochre"],
            label="长度受限简洁 CoT (≈50～128 tok 折中)")
    ax.plot(toks, acc_tsr, marker="o", linewidth=2.2, linestyle="--", color=PALETTE["rust"],
            label="纯文本替代思考 TSR（倒置扩展：越想越错）")
    ax.scatter([48.0], [69.8], facecolors="none", edgecolors=PALETTE["rust"], s=160, linewidths=2.0, zorder=6)
    ax.annotate("倒置扩展拐点 (≈50 tok)：\n呼应式 (7-8) 精确峰 $L^*=44$ / 网格点 40，\n此后声学注意力持续稀释",
                xy=(48, 69.8), xytext=(45, 48.5),
                fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.15},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down-right", "↑ 准确率越高越好", xy=(0.975, 0.05))
    ax.set_xlabel("<think> 思维链总长度 $L_{\\mathrm{cot}}$（tokens）")
    ax.set_ylabel("综合音频推理准确率（%，仿真）")
    ax.set_xlim(-35, 1080)
    ax.set_ylim(42, 104)
    ax.set_title("(a) 纯文本替代 TSR vs. MGRD 声学重锚定", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[1]
    # Exact Eq. (7-7) calibration: T_a = 200, Delta_mod = 1.6, lambda_echo = 0.004
    # Unified across Ch07 prose, E07-10, fig38(b), and fig111!
    t_gen = np.arange(601, dtype=float)
    n_aud = 200.0
    delta_mod = 1.6
    lambda_echo = 0.004
    attn_tsr = n_aud / (n_aud + t_gen * np.exp(delta_mod + lambda_echo * t_gen))
    # Acoustic-anchored ATT floor (A_floor = 45%) derived from the exact same Eq. (7-7) curve
    a_floor = 0.45
    attn_att = a_floor + (1.0 - a_floor) * attn_tsr

    ax.plot(t_gen, attn_att * 100, color=PALETTE["teal"], linewidth=2.3,
            label="ATT 声学锚定：式 (7-7) + 保底回看 ≥45%")
    ax.plot(t_gen, attn_tsr * 100, color=PALETTE["rust"], linewidth=2.2, linestyle="--",
            label="TSR 文本替代：式 (7-7) 精确稀释 ($T_a=200$)")
    ax.fill_between(t_gen, attn_tsr * 100, attn_att * 100, color=PALETTE["teal"], alpha=0.10)
    ax.axhline(10.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(588, 13.0, "10% 观察参考线（TSR 第 179 步跌破）", ha="right", fontsize=8.0, color=PALETTE["slate"])

    # Mark the exact shared checkpoints also shown in fig111 (s=20, 150, 400)
    for step_m, y_off_tsr, y_off_att in [(20, -9.0, 5.5), (150, 8.5, 6.0), (400, 6.0, 6.0)]:
        y_t = float(attn_tsr[step_m] * 100)
        y_a = float(attn_att[step_m] * 100)
        ax.scatter([step_m], [y_t], color=PALETTE["rust"], s=28, zorder=6)
        ax.scatter([step_m], [y_a], color=PALETTE["teal"], s=28, zorder=6)
    ax.annotate("单步 s=20: 65.1%\n单步 s=150: 12.9%\n单步 s=400: 2.0%",
                xy=(150, float(attn_tsr[150] * 100)), xytext=(225, 22.0),
                fontsize=7.9, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "up-right", "↑ 声学注意力保持越高越稳", xy=(0.975, 0.74))
    ax.set_xlabel("已生成思维链单步步数 $s$（tokens）")
    ax.set_ylabel("单步音频前缀注意力占比 $A_{\\mathrm{aud}}(s)$（%）")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 108)
    ax.set_title("(b) 长链音频注意力稀释（$T_a=200,\\,\\Delta_{\\mathrm{mod}}=1.6,\\,\\lambda_{\\mathrm{echo}}=0.004$）", fontsize=9.3, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Preserve report JSON schema keys (acc_stt_pct / stt) for portable_figure_report_checks compatibility
    metrics = {
        "think_token_budgets": toks.tolist(),
        "acc_stt_pct": acc_tsr.tolist(),
        "acc_mgrd_pct": acc_mgrd.tolist(),
        "acc_short_cot_pct": acc_short.tolist(),
        "audio_attn_share_pct": {
            f"t_{int(t_gen[i])}": {"att": float(attn_att[i] * 100), "stt": float(attn_tsr[i] * 100)}
            for i in (0, 100, 302, 600)
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig38_ch07_audio_cot_inverted_scaling.png", metrics)


def make_fig39_ch07_mech_interp_probing_sae() -> Path:
    """Mechanistic Interpretability: 12-layer SSL acoustic-to-linguistic probing (aligned to E07-13) + AudioSAE steering."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.36, top=0.81)
    add_takeaway_suptitle(fig, "音频编码器呈声学→音素→语义分层梯度，稀疏自编码器可低损压制约 70% 幻觉")

    ax = axes[0]
    layers = np.arange(1, 13)
    # Aligned with Ch07 E07-13 peak hierarchy: acoustic peak L2, phonetic peak L7, semantic peak L11
    p_acoustic = np.array([0.88, 0.91, 0.89, 0.84, 0.77, 0.68, 0.61, 0.56, 0.53, 0.52, 0.54, 0.58])
    p_phonetic = np.array([0.42, 0.54, 0.66, 0.76, 0.84, 0.90, 0.92, 0.91, 0.88, 0.81, 0.72, 0.60])
    p_semantic = np.array([0.22, 0.27, 0.34, 0.43, 0.54, 0.65, 0.74, 0.82, 0.88, 0.91, 0.93, 0.80])

    ax.plot(layers, p_acoustic, marker="o", linewidth=2.1, color=PALETTE["ochre"], label="底层声学 / 基频 / 音色（浅层 $l=2$ 峰值）")
    ax.plot(layers, p_phonetic, marker="s", linewidth=2.2, color=PALETTE["teal"], label="音素身份与边界（中层 $l=7$ 峰值）")
    ax.plot(layers, p_semantic, marker="^", linewidth=2.2, linestyle="--", color=PALETTE["blue"], label="词义与句法结构（深层 $l=11$ 峰值）")
    ax.annotate("末层 ($l=12$) 可读性回落：\n须结合训练目标与因果修补验证，\n不可仅凭探针单因归因",
                xy=(12, 0.80), xytext=(5.0, 0.24),
                fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xticks(layers)
    ax.set_xlabel(r"12 层音频编码器隐藏层索引 $l$")
    ax.set_ylabel("归一化线性探针 / CCA 相关性")
    ax.set_ylim(-0.02, 1.08)
    ax.set_title("(a) 音频编码器逐层表征探测梯度", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    ax = axes[1]
    # Subtraction strength gamma = 1 - alpha (Ch7 Eq. 7-12 & 7-13): gamma=0 -> no-op, gamma=1 -> zeroing, gamma>1 -> L1 shrinkage compensation
    gamma = np.linspace(0.0, 2.5, 51)
    halluc_rate = 100.0 * (0.18 + 0.82 * np.exp(-1.55 * gamma))
    wer_shift = 0.04 * (np.exp(1.65 * np.maximum(0.0, gamma - 1.15)) - 1.0)
    op_gamma = 1.25
    op_halluc = float(100.0 * (0.18 + 0.82 * np.exp(-1.55 * op_gamma)))
    op_wer = float(0.04 * (np.exp(1.65 * max(0.0, op_gamma - 1.15)) - 1.0))

    ax.plot(gamma, halluc_rate, color=PALETTE["teal"], linewidth=2.3, label="非语音幻觉残留率（% 相对基线，左轴）")
    ax_r = ax.twinx()
    ax_r.plot(gamma, wer_shift, color=PALETTE["rust"], linewidth=2.1, linestyle="--",
              label=r"干净语音 $\Delta\mathrm{WER}$ 偏移（pp，右轴）")
    ax.axvspan(1.15, 1.35, color=PALETTE["teal"], alpha=0.12)
    ax.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.1)
    ax.text(0.96, 86.0, "硬置零\n(α=0)", ha="right", va="top", fontsize=8.0, color=PALETTE["slate"])
    ax.scatter([op_gamma], [op_halluc], color=PALETTE["teal"], s=70, edgecolor="#111111", zorder=6)
    ax.annotate("工作点 γ=1.25 (α=-0.25)：\n抵消 L1 收缩残余\n幻觉直降 ≈70%，WER 几乎无损",
                xy=(op_gamma, op_halluc), xytext=(1.06, 55.5),
                fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down-right", "↓ 幻觉与 WER 偏移均越低越好", xy=(0.975, 0.05))
    ax.set_xlabel(r"式 (7-13) 抑制强度 $\gamma = 1 - \alpha$（$\gamma=0$ 无干预，$\gamma=1$ 硬置零）")
    ax.set_ylabel("相对幻觉发生率（%，↓ 越低越好）", color=PALETTE["teal"])
    ax_r.set_ylabel(r"干净语音 $\Delta\mathrm{WER}$ 偏移（pp，右轴）", color=PALETTE["rust"])
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0, 114)
    ax_r.set_ylim(-0.05, 0.56)
    ax.set_title("(b) 稀疏自编码器推理期去幻觉干预权衡", fontsize=9.8, pad=8)
    ax.grid(True)
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["rust"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    metrics = {
        "layers": layers.tolist(),
        "p_acoustic": p_acoustic.tolist(),
        "p_phonetic": p_phonetic.tolist(),
        "p_semantic": p_semantic.tolist(),
        "sae_operating_point": {
            "alpha": 1.0 - op_gamma,
            "halluc_remaining_pct": op_halluc,
            "halluc_drop_pct": 100.0 - op_halluc,
            "clean_delta_wer_pp": op_wer,
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig39_ch07_mech_interp_probing_sae.png", metrics)


# ---------------------------------------------------------------------------
# Chapter 8: fig40 .. fig44
# ---------------------------------------------------------------------------

def make_fig41_ch08_otcfm_vs_curved_dit() -> Path:
    """2D phase portrait of OT-CFM straight trajectories vs Curved Diffusion + REPA DiT convergence."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "OT-CFM 直线速度场消除少步采样漂移，REPA 语义对齐将 DiT 训练提速 4.8 倍（教学示意）")

    ax = axes[0]
    x0 = np.array([-2.0, -1.5])
    x1 = np.array([2.0, 1.5])
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.6, 10), np.linspace(-2.2, 2.5, 9))
    ux = (x1[0] - gx) * 0.45
    uy = (x1[1] - gy) * 0.45
    ax.quiver(gx, gy, ux, uy, color="#C8C1B4", alpha=0.75, width=0.004)

    t_dense = np.linspace(0, 1, 100)
    ot_pts = (1 - t_dense)[:, None] * x0 + t_dense[:, None] * x1
    t_4 = np.linspace(0, 1, 5)
    ot_4 = (1 - t_4)[:, None] * x0 + t_4[:, None] * x1
    ax.plot(ot_pts[:, 0], ot_pts[:, 1], color=PALETTE["teal"], linewidth=2.2, label="OT-CFM 直线轨道 (4 步精准命中)")
    ax.scatter(ot_4[:, 0], ot_4[:, 1], color=PALETTE["teal"], edgecolor="#111111", s=50, zorder=6)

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
    ax.scatter([x1[0]], [x1[1]], color=PALETTE["blue"], marker="*", s=165, edgecolor="#111111", zorder=7)
    ax.text(x0[0] - 0.15, x0[1] - 0.42, r"先验噪声 $\mathbf{x}_0$", fontsize=8.4, color=PALETTE["slate"])
    ax.text(x1[0] - 0.65, x1[1] + 0.28, r"目标声学潜态 $\mathbf{x}_1$", fontsize=8.4, color=PALETTE["blue"])
    ax.set_xlim(-2.6, 2.8)
    ax.set_ylim(-2.25, 2.85)
    ax.set_xlabel(r"声学潜变量坐标 $z_1$（共振峰/频谱质心）")
    ax.set_ylabel(r"声学潜变量坐标 $z_2$（谐波包络）")
    ax.set_title("(a) 2D 向量场：OT-CFM 直线流 vs. 弯曲扩散截断漂移", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    ksteps = np.linspace(10, 400, 80)
    fad_plain = 1.65 + 7.2 * np.exp(-ksteps / 135.0)
    fad_repa = 1.38 + 7.2 * np.exp(-ksteps / 32.0)
    step_plain_2p5 = float(-135.0 * math.log((2.5 - 1.65) / 7.2))
    step_repa_2p5 = float(-32.0 * math.log((2.5 - 1.38) / 7.2))
    speedup_repa = step_plain_2p5 / step_repa_2p5

    ax.plot(ksteps, fad_plain, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label="纯 Flow-Matching DiT (无中间层语义对齐)")
    ax.plot(ksteps, fad_repa, color=PALETTE["teal"], linewidth=2.3, label="DiT + REPA (中间层对齐冻结 MERT/ATST 教师)")
    ax.axhline(2.5, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.annotate("目标阈值 CLAP-FAD = 2.5", xy=(365.0, 2.5), xytext=(394.0, 3.65),
                ha="right", va="center", fontsize=8.0, color=PALETTE["slate"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.85})
    ax.annotate("", xy=(step_repa_2p5, 2.5), xytext=(step_plain_2p5, 2.5),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["teal"], "lw": 1.6})
    ax.text(0.5 * (step_repa_2p5 + step_plain_2p5), 2.02,
            f"{step_plain_2p5:.0f}k → {step_repa_2p5:.0f}k（快 {speedup_repa:.1f}×）",
            ha="center", va="center", fontsize=8.2, color=PALETTE["teal"], fontweight="bold",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down-left", "↙ 左下更优（少步数 + 低距离）")
    ax.set_xlabel("预训练优化步数（千步 k-steps）")
    ax.set_ylabel("CLAP-FAD 分布距离（示意收敛曲线，越低越好）")
    ax.set_xlim(10, 400)
    ax.set_ylim(0.20, 9.2)
    ax.set_title("(b) REPA 中间层表征对齐对音频 DiT 收敛的加速效应", fontsize=10.0, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    metrics = {
        "x0": x0.tolist(),
        "x1": x1.tolist(),
        "ot_4step_endpoint": ot_4[-1].tolist(),
        "curved_4step_euler_endpoint": ec_arr[-1].tolist(),
        "curved_4step_drift_l2": float(np.linalg.norm(ec_arr[-1] - x1)),
        "ksteps_to_fad_2p5_plain": step_plain_2p5,
        "ksteps_to_fad_2p5_repa": step_repa_2p5,
        "repa_speedup_x": speedup_repa,
    }
    return save_with_provenance(fig, FIG_DIR / "fig41_ch08_otcfm_vs_curved_dit.png", metrics)


def make_fig40_ch08_dual_cfg_pareto() -> Path:
    """Decomposed Dual-CFG (w_v, w_t) Pareto surface & orthogonal velocity vector geometry."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.34, top=0.81)
    add_takeaway_suptitle(fig, "Dual-CFG 解耦视频节拍与文本音色引导，突破单标量 CFG 对角线束缚")

    ax = axes[0]
    wv = np.linspace(1.0, 7.0, 80)
    wt = np.linspace(1.0, 7.0, 80)
    WV, WT = np.meshgrid(wv, wt)
    sync_gain = 1.0 - np.exp(-0.52 * (WV - 0.5))
    text_gain = 1.0 - np.exp(-0.95 * (WT - 0.5))
    clip_pen = 0.036 * np.maximum(0.0, WV + WT - 6.6) ** 2 + 0.012 * np.maximum(0.0, np.abs(WV - WT) - 3.2) ** 2
    score = 0.62 * sync_gain + 0.38 * text_gain - clip_pen

    # Lighter alpha reduces heavy ink density while keeping contour hierarchy crystal clear
    cf = ax.contourf(WV, WT, score, levels=14, cmap="YlGnBu", alpha=0.72)
    cs_light = ax.contour(WV, WT, score, levels=[-0.50, -0.25, 0.00, 0.25],
                          colors="#3B424A", linewidths=0.55, alpha=0.65)
    ax.clabel(cs_light, levels=[-0.25, 0.00, 0.25], inline=True, fontsize=8.0, fmt="%.2f",
              manual=[(6.45, 5.95), (6.15, 5.50), (5.85, 4.95)])
    cs_dark = ax.contour(WV, WT, score, levels=[0.50, 0.75],
                         colors="#1F3B5C", linewidths=0.65, alpha=0.75)
    ax.clabel(cs_dark, levels=[0.50, 0.75], inline=True, fontsize=8.0, fmt="%.2f", colors="#10253F",
              manual=[(3.65, 6.08), (2.48, 4.22)])
    ax.plot([1.0, 7.0], [1.0, 7.0], color=PALETTE["ochre"], linestyle="--", linewidth=1.8,
            label=r"单标量 CFG 约束线 ($w_v = w_t$)")
    ax.plot([2.0, 7.0], [7.0, 2.0], color=PALETTE["rust"], linestyle=":", linewidth=1.8,
            label=r"过饱和削波警戒线 ($w_v + w_t > 9$)")
    diag_scores = np.diag(score)
    d_idx = int(np.argmax(diag_scores))
    opt_single_w = float(wv[d_idx])
    idx = np.unravel_index(int(np.argmax(score)), score.shape)
    opt_wv, opt_wt, opt_score = float(WV[idx]), float(WT[idx]), float(score[idx])
    ax.scatter([opt_single_w], [opt_single_w], color=PALETTE["ochre"], marker="D", s=85, edgecolor="#111111", zorder=6,
               label=f"单 CFG 对角最优点 ({opt_single_w:.1f}, {opt_single_w:.1f})")
    ax.scatter([opt_wv], [opt_wt], color=PALETTE["rust"], marker="*", s=185, edgecolor="#FFFFFF", zorder=7,
               label=f"Dual-CFG 最优点 ({opt_wv:.1f}, {opt_wt:.1f})")
    ax.set_xlabel(r"视频/旋律条件引导强度 $w_v$")
    ax.set_ylabel(r"文本/歌词条件引导强度 $w_t$")
    ax.set_title("(a) Dual-CFG 联合对齐–音质帕累托等高面", fontsize=10.1, pad=8)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("综合感知效用（↑ 越深越优）", fontsize=8.4)

    # (b) Use the exact same optimal weights (4.4, 2.7) vs single-CFG diagonal optimum (3.4, 3.4) from panel (a)
    ax = axes[1]
    wv_disp = round(opt_wv, 1)
    wt_disp = round(opt_wt, 1)
    ws_disp = round(opt_single_w, 1)
    v00 = np.array([0.60, 0.40])
    vv0 = np.array([1.40, 0.65])
    vvt = np.array([1.55, 1.35])
    dv_v = vv0 - v00
    dv_t = vvt - vv0
    v_dual = v00 + wv_disp * dv_v + wt_disp * dv_t
    v_single = v00 + ws_disp * (vvt - v00)

    ax.axhline(0, color="#CCCCCC", linewidth=0.8)
    ax.axvline(0, color="#CCCCCC", linewidth=0.8)
    arrow_kw = {"angles": "xy", "scale_units": "xy", "scale": 1.0, "width": 0.009}
    ax.quiver(0, 0, v00[0], v00[1], color=PALETTE["slate"], **arrow_kw)
    ax.quiver(v00[0], v00[1], dv_v[0], dv_v[1], color=PALETTE["blue"], **arrow_kw)
    ax.quiver(vv0[0], vv0[1], dv_t[0], dv_t[1], color=PALETTE["ochre"], **arrow_kw)
    ax.quiver(0, 0, v_single[0], v_single[1], color=PALETTE["plum"], alpha=0.82, **arrow_kw)
    ax.quiver(0, 0, v_dual[0], v_dual[1], color=PALETTE["teal"], **arrow_kw)

    ax.text(0.32, 0.08, r"$\mathbf{v}(0, 0)$ 无条件", fontsize=8.2, color=PALETTE["slate"])
    ax.text(1.05, 0.30, r"$\Delta\mathbf{v}_{\mathrm{vis}}$", fontsize=8.8, color=PALETTE["blue"])
    ax.text(1.62, 0.94, r"$\Delta\mathbf{v}_{\mathrm{txt}}$", fontsize=8.8, color=PALETTE["ochre"])
    ax.annotate(f"单 CFG 对角最优 ($w={ws_disp:.1f}$)\n两模态绑定缩放",
                xy=(v_single[0], v_single[1]), xytext=(1.15, 3.85),
                fontsize=8.1, color=PALETTE["plum"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["plum"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F8F3FA", "edgecolor": PALETTE["plum"], "lw": 0.65})
    ax.annotate(f"Dual-CFG 最优 ($w_v={wv_disp:.1f},\\ w_t={wt_disp:.1f}$)\n与左图参数一致，独立放大节拍方向",
                xy=(v_dual[0], v_dual[1]), xytext=(2.45, 1.30),
                fontsize=8.0, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EAF4F1", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlim(-0.2, 5.4)
    ax.set_ylim(-0.2, 4.7)
    ax.set_xlabel("时序/视觉节拍主方向")
    ax.set_ylabel("语义/音色文本主方向")
    ax.set_title("(b) Dual-CFG 三步条件速度分解向量几何（同参数对照）", fontsize=10.0, pad=8)
    ax.grid(True)

    metrics = {
        "optimal_dual_cfg": {"w_v": opt_wv, "w_t": opt_wt, "utility": opt_score},
        "best_single_cfg_utility": float(np.max(diag_scores)),
        "v_00": v00.tolist(),
        "v_single": v_single.tolist(),
        "v_dual": v_dual.tolist(),
    }
    return save_with_provenance(fig, FIG_DIR / "fig40_ch08_dual_cfg_pareto.png", metrics)


def make_fig42_ch08_music_longform_drift() -> Path:
    """Long-form 4-minute full-song structural coherence & chorus recurrence self-similarity."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.15))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.22)
    add_takeaway_suptitle(fig, "全局规划与时序锚点抑制长曲漂移并召回副歌")

    ax = axes[0]
    t_s = np.linspace(0.0, 240.0, 121)
    coh_ar = 0.94 * np.exp(-t_s / 105.0) + 0.04 * np.sin(t_s / 15.0)
    coh_dit_timing = 0.88 - 0.0007 * t_s + 0.03 * np.cos(t_s / 24.0)
    coh_hybrid = 0.93 - 0.00028 * t_s + 0.025 * np.sin(t_s / 30.0)

    ax.plot(t_s, coh_hybrid, color=PALETTE["teal"], linewidth=2.3, label="全局结构规划 + 块流匹配（示意曲线）")
    ax.plot(t_s, coh_dit_timing, color=PALETTE["blue"], linewidth=2.1, linestyle="--", label="8 小节周期时序锚点流匹配")
    ax.plot(t_s, coh_ar, color=PALETTE["rust"], linewidth=2.1, linestyle=":", label="开环局部自回归滑窗（60 s 后调性/节拍漂移）")
    for xpos, lbl in [(15, "Intro"), (55, "Verse 1"), (105, "Chorus 1"), (155, "Verse 2"), (200, "Chorus 2"), (231, "Outro")]:
        ax.axvline(xpos, color="#D4CEC2", linestyle="-", linewidth=0.85, zorder=1)
        ax.text(xpos, 1.04, lbl, ha="center", va="bottom", fontsize=8.0, color=PALETTE["slate"])
    add_better_corner(ax, "down-left", "↑ 一致性越高结构越稳")
    ax.set_xlabel("完整歌曲时间轴（秒，4 分钟曲式）")
    ax.set_ylabel("调性/节拍结构一致性（余弦代理分）")
    ax.set_xlim(0, 248)
    ax.set_ylim(0.0, 1.16)
    ax.set_title("(a) 四分钟长曲调性/节拍一致性演进", fontsize=10.0, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=8.0, frameon=True)

    ax = axes[1]
    n_b = 24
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
    ax.set_xticklabels(tlbls, fontsize=8.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tlbls, fontsize=8.5)
    ax.annotate("副歌 C1 与 C2 跨分钟再现\n(高自相似副对角线)", xy=(17.5, 9.5), xytext=(8.2, 1.5),
                fontsize=8.0, color="#FFFFFF",
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.3},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": PALETTE["rust"], "edgecolor": "none"})
    ax.set_title("(b) 结构化全曲自相似矩阵（副歌再现）", fontsize=10.0, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("小节余弦相似度", fontsize=8.5)

    c1_c2_sim = float(np.mean(ssm[8:12, 16:20]))
    metrics = {
        "coherence_at_60s_120s_240s": {
            "hybrid": [float(coh_hybrid[30]), float(coh_hybrid[60]), float(coh_hybrid[-1])],
            "dit_timing": [float(coh_dit_timing[30]), float(coh_dit_timing[60]), float(coh_dit_timing[-1])],
            "ar_sliding": [float(coh_ar[30]), float(coh_ar[60]), float(coh_ar[-1])],
        },
        "ssm_chorus_c1_c2_mean_cosine": c1_c2_sim,
    }
    return save_with_provenance(fig, FIG_DIR / "fig42_ch08_music_longform_drift.png", metrics, seed=2026)


def make_fig43_ch08_av_sync_offset_curve() -> Path:
    """Audio-Visual Sync perceptual tolerance (ITU-R BT.1359 & EBU R37 mechanistic simulation)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.45))
    fig.subplots_adjust(wspace=0.30, top=0.76, bottom=0.25)
    add_takeaway_suptitle(fig, "ITU-R BT.1359 非对称音画同步窗与互相关检测", y=0.988)
    fig.text(
        0.5,
        0.885,
        "全书统一 ITU-R BT.1359 符号约定：负值 = 声滞后 [-125 ms] ｜ 正值 = 声超前 [+45 ms]",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EEF4FA", "edgecolor": PALETTE["blue"], "linewidth": 0.9},
    )

    # ITU-R BT.1359 standard sign convention (unified with fig78 & fig114):
    # Delta_AV < 0 => audio lags video (wider tolerance to -125 ms)
    # Delta_AV > 0 => audio leads video (tighter tolerance to +45 ms)
    ax = axes[0]
    dt_ms = np.linspace(-260.0, 260.0, 200)
    accept = np.where(
        dt_ms <= 0.0,
        np.exp(-0.5 * (dt_ms / 108.0) ** 2),
        np.exp(-0.5 * (dt_ms / 48.0) ** 2),
    ) * 100.0
    joint_av = np.exp(-0.5 * (dt_ms / 22.0) ** 2) * 95.0
    posthoc_v2a = np.exp(-0.5 * ((dt_ms + 38.0) / 72.0) ** 2) * 78.0

    ax.axvspan(-125.0, 45.0, color=PALETTE["teal"], alpha=0.10, label="ITU-R BT.1359 可接受窗 [-125, +45] ms")
    ax.axvspan(-60.0, 40.0, color=PALETTE["blue"], alpha=0.13, label="EBU R37 严苛播出窗 [-60, +40] ms")
    ax.plot(dt_ms, accept, color=PALETTE["slate"], linewidth=2.2, label="ITU-R BT.1359 主观同步接受率（非对称曲线）")
    ax.plot(dt_ms, joint_av, color=PALETTE["teal"], linewidth=2.2, linestyle="--", label="共享时间步联合音视频生成（窄峰分布）")
    ax.plot(dt_ms, posthoc_v2a, color=PALETTE["rust"], linewidth=2.0, linestyle="-.", label="无跨模态对齐后配音生成（宽分布）")
    ax.axvline(-125.0, color=PALETTE["blue"], linestyle=":", linewidth=1.25)
    ax.axvline(45.0, color=PALETTE["rust"], linestyle=":", linewidth=1.25)
    ax.text(-135.0, 78.0, "-125 ms\n声滞后画\n容忍度更宽", ha="right", fontsize=8.0, color=PALETTE["blue"])
    ax.text(55.0, 82.0, "+45 ms\n声超前画\n极易穿帮", ha="left", fontsize=8.0, color=PALETTE["rust"])
    ax.set_xlabel(r"音画同步偏移 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$（ms，负=声滞后，正=声超前）")
    ax.set_ylabel("主观接受率 / 偏移分布密度（%，仿真）")
    ax.set_xlim(-260, 260)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("(a) ITU-R BT.1359 / EBU R37 同步窗与偏移分布", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, frameon=True)

    ax = axes[1]
    t_grid = np.linspace(0.0, 2.0, 200)
    vis_env = np.exp(-0.5 * ((t_grid - 0.50) / 0.035) ** 2) + 0.85 * np.exp(-0.5 * ((t_grid - 1.35) / 0.035) ** 2)
    lags_ms = np.linspace(-200, 200, 81)
    corr_sync = []
    corr_drift = []
    for lm in lags_ms:
        # Unified sign: lm = t_video - t_audio; audio lagged by 120 ms peaks at lm = -120 ms
        shift = -lm / 1000.0
        a_sync = np.exp(-0.5 * (((t_grid + shift) - 0.50) / 0.038) ** 2) + 0.85 * np.exp(-0.5 * (((t_grid + shift) - 1.35) / 0.038) ** 2)
        a_drift = np.exp(-0.5 * (((t_grid + shift) - (0.50 + 0.12)) / 0.065) ** 2) + 0.85 * np.exp(-0.5 * (((t_grid + shift) - (1.35 + 0.12)) / 0.065) ** 2)
        corr_sync.append(float(np.dot(vis_env, a_sync) / (np.linalg.norm(vis_env) * np.linalg.norm(a_sync))))
        corr_drift.append(float(np.dot(vis_env, a_drift) / (np.linalg.norm(vis_env) * np.linalg.norm(a_drift))))

    ax.plot(lags_ms, corr_sync, color=PALETTE["teal"], linewidth=2.3, label=r"精准对齐起音 (峰值 $\Delta_{\mathrm{AV}} = 0\,\mathrm{ms}$)")
    ax.plot(lags_ms, corr_drift, color=PALETTE["rust"], linewidth=2.1, linestyle="--", label=r"120 ms 声滞后拟音 (DeSync 峰值 $-120\,\mathrm{ms}$)")
    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.set_xlabel(r"互相关检测偏移 $\Delta_{\mathrm{AV}}$（ms，负=声滞后，正=声超前）")
    ax.set_ylabel("视觉瞬态与声学起音互相关系数")
    ax.set_xlim(-200, 200)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("(b) 物理撞击/唇动起音跨模态互相关检测", fontsize=9.8, pad=8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    in_win = (dt_ms >= -125.0) & (dt_ms <= 45.0)
    metrics = {
        "itu_bt1359_window_ms": [-125.0, 45.0],
        "joint_av_in_window_mass_pct": float(100.0 * np.sum(joint_av[in_win]) / np.sum(joint_av)),
        "posthoc_v2a_in_window_mass_pct": float(100.0 * np.sum(posthoc_v2a[in_win]) / np.sum(posthoc_v2a)),
        "xcorr_peak_sync_ms": float(lags_ms[int(np.argmax(corr_sync))]),
        "xcorr_peak_drift_ms": float(lags_ms[int(np.argmax(corr_drift))]),
    }
    return save_with_provenance(fig, FIG_DIR / "fig43_ch08_av_sync_offset_curve.png", metrics)


def make_fig44_ch08_sam_audio_stem_snr() -> Path:
    """SAM Audio empirical SAJ/OVR scores (arXiv:2512.18099 Table 10) & Best-of-k reranking simulation."""
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, "SAM Audio 实测 SAJ/主观分全面领先，Best-of-8 达重排拐点")

    # (a) Empirical 6-domain macro-average SAJ & Human OVR (1-5 Likert scale) from arXiv:2512.18099v1 Table 10:
    # FlowSep:   SAJ=(2.36+2.18+1.85+2.73+2.37+2.13)/6=2.27, OVR=(2.65+2.14+2.13+2.90+2.69+2.02)/6=2.42
    # AudioSep:  SAJ=(2.63+2.93+2.50+3.47+2.16+2.34)/6=2.67, OVR=(2.88+2.85+2.79+3.51+2.59+2.45)/6=2.85
    # SAM Audio: SAJ=(4.35+4.67+4.51+4.45+4.32+4.82)/6=4.52, OVR=(3.59+4.29+4.15+4.05+4.00+4.45)/6=4.09
    methods = [
        "FlowSep\n(单轨流匹配)",
        "AudioSep\n(判别式时频掩码)",
        "SAM Audio\n" + r"(双轨 $[\mathrm{tgt} \Vert \mathrm{res}]$)",
    ]
    method_keys = ["flowsep", "audiosep", "sam_audio"]
    saj_vals = [2.27, 2.67, 4.52]
    ovr_vals = [2.42, 2.85, 4.09]

    ax = axes[0]
    xm = np.arange(len(methods))
    w = 0.35
    b1 = ax.bar(
        xm - w / 2, saj_vals, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.65,
        label="SAJ 无参考裁判总分（六域均值，1–5）",
    )
    b2 = ax.bar(
        xm + w / 2, ovr_vals, width=w, color=PALETTE["blue"], alpha=0.86, edgecolor="#222222", linewidth=0.65,
        hatch="//", label="真人主观 OVR 总分（六域均值，1–5）",
    )
    for b, v in zip(b1, saj_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.3, color=PALETTE["teal"], fontweight="bold")
    for b, v in zip(b2, ovr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.3, color=PALETTE["blue"], fontweight="bold")
    add_better_corner(ax, "up-right", "↑ 得分越高越好", xy=(0.975, 0.81))
    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=8.4)
    ax.set_ylabel("评测得分（1–5 李克特分制，↑ 越高越好）")
    ax.set_ylim(1.0, 6.20)
    ax.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_title("(a) 六类文本提示分离实测得分（arXiv:2512.18099 表 10）", fontsize=9.8, pad=8)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[1]
    ks = np.array([1, 2, 4, 8, 16])
    draws = rng.normal(loc=14.2, scale=1.8, size=(4000, 16))
    best_mean = [float(np.mean(np.max(draws[:, :k], axis=1))) for k in ks]
    best_p90 = [float(np.percentile(np.max(draws[:, :k], axis=1), 90)) for k in ks]
    best_p10 = [float(np.percentile(np.max(draws[:, :k], axis=1), 10)) for k in ks]

    ax.plot(ks, best_mean, marker="o", linewidth=2.3, color=PALETTE["blue"], label="校准裁判重排期望质量（均值）")
    ax.fill_between(ks, best_p10, best_p90, color=PALETTE["blue"], alpha=0.14, label="10%～90% 分位区间")
    ax.scatter([8], [best_mean[3]], color=PALETTE["rust"], s=88, edgecolor="#111111", zorder=6)
    k1_8_gain = best_mean[3] - best_mean[0]
    k8_16_gain = best_mean[4] - best_mean[3]
    ax.annotate(
        f"Best-of-8 性价比拐点（256 NFE）：\nk=1→8 净增 +{k1_8_gain:.2f} dB，\nk=8→16 仅再增 +{k8_16_gain:.2f} dB（边际递减）",
        xy=(8, best_mean[3]), xytext=(1.40, 12.1), fontsize=8.0, color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7},
    )
    add_better_corner(ax, "down-right", "↑ 分离得分越高越好")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"$k={k}$" for k in ks])
    ax.set_xlabel(r"测试期采样候选数 $k$（16 步 Midpoint ODE，$k=8$ 计 256 NFE）")
    ax.set_ylabel("重排后等效分离质量（dB 等效代理分）")
    ax.set_ylim(9.8, 21.2)
    ax.set_title(r"(b) 测试期 Best-of-$k$ 重排边际递减规律", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    metrics = {
        "separation_methods": [
            {"method": m, "saj_overall": s, "human_ovr": o}
            for m, s, o in zip(method_keys, saj_vals, ovr_vals)
        ],
        "best_of_k": {
            "ks": ks.tolist(),
            "mean_db": best_mean,
            "p10_db": best_p10,
            "p90_db": best_p90,
            "k8_gain_over_k1_db": best_mean[3] - best_mean[0],
        },
    }
    return save_with_provenance(fig, FIG_DIR / "fig44_ch08_sam_audio_stem_snr.png", metrics, seed=2026)


GENERATORS = [
    make_fig00_overview,
    make_fig01_ch00_sampling_aliasing,
    make_fig02_ch00_stft_cola_mel,
    make_fig03_ch00_conv_rf_scaling,
    make_fig04_ch00_rope_kv_growth,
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
    make_fig16_ch03_mimi_three_bitrates,
    make_fig17_ch03_codec_bitrate_pesq_pareto,
    make_fig18_ch03_vocoder_streaming_ola,
    make_fig19_ch03_causal_vs_dit_latency,
    make_fig20_ch04_delay_pattern_steps,
    make_fig21_ch04_tmrope_40ms_timeline,
    make_fig22_ch04_dual_kv_memory,
    make_fig23_ch04_moe_active_params,
    make_fig24_ch04_omni_model_landscape,
    make_fig25_ch05_ctc_vs_aed_wer,
    make_fig27_ch05_rnnt_streaming_latency,
    make_fig26_ch05_open_asr_frontier,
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
    make_fig41_ch08_otcfm_vs_curved_dit,
    make_fig40_ch08_dual_cfg_pareto,
    make_fig42_ch08_music_longform_drift,
    make_fig43_ch08_av_sync_offset_curve,
    make_fig44_ch08_sam_audio_stem_snr,
]


def _write_part1_summary() -> Path:
    gen_inputs = _compute_generator_inputs()
    summary = {
        "schema_version": 1,
        "source_script": SCRIPT_REL,
        "source_script_sha256": gen_inputs[SCRIPT_REL],
        "generator_inputs": gen_inputs,
        "figure_count": len(_COLLECTED_REPORTS),
        "figures": list(_COLLECTED_REPORTS),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    strict_json_loads(text)
    validate_report_destination(PART1_SUMMARY_PATH)
    PART1_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PART1_SUMMARY_PATH.write_text(text, encoding="utf-8")
    return PART1_SUMMARY_PATH


def main() -> int:
    _COLLECTED_REPORTS.clear()
    configure_fonts()
    for fn in GENERATORS:
        p = fn()
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    summary_path = _write_part1_summary()
    print(f"Wrote {summary_path.relative_to(ROOT)} ({len(_COLLECTED_REPORTS)} per-chapter JSON reports)")
    print(f"Total quantitative Part-1 figures generated: {len(GENERATORS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
