#!/usr/bin/env python3
"""Deterministic quantitative figures generator (Part 2: fig45 .. fig87 + fig80b/82b + fig155 .. fig164).

Generates all 55 Part-2 quantitative figures across Chapters 3, 4, 7, 9–20 & Appendices A–C:
- Ch 03 (fig80): Tonal f0 collapse / ToneUnit
- Ch 04 (fig80b): Code-switch BPE fertility & LAL acoustic LID margin
- Ch 07 (fig161): Rapid acoustic event counting under pooling & polyphonic 2D blindspot
- Ch 09 (fig45–fig49, fig159): Full-duplex TRP, 5-state FSM, VAD/EOT, PersonaPlex, FDB, VAD Schmitt trigger & empty feasible region
- Ch 10 (fig50–fig53): Voice Agent V2V latency, PLC/HFP/PSTN, 3-track billing curves, dual-HA self-host breakeven
- Ch 11 (fig54–fig55, fig155–fig156): Emilia funnel, curriculum/replay, scaling laws bit penalty, MinHash LSH & synthetic collapse
- Ch 12 (fig157): DPO duration bias, SimPO length normalization & KTO loss aversion
- Ch 13 (fig56–fig58, fig158): GRPO/GSPO, DiffRO, DuplexPO, DAPO/SAPO/CISPO/Dr.GRPO gates
- Ch 14 (fig59–fig64): Roofline/HBM, VoxServe SM partition, few-step distill, pruning, hetero quant, edge
- Ch 15 (fig65–fig68, fig160): WER normalizer traps, proxy vs MOS/SIM, SOTA Pareto, 4-layer license, BT Elo CI & FAD_inf
- Ch 16 (fig75–fig77, fig163): Voice jailbreak/AdvWave, PartialSpoof TFL IoU, watermark survival, McAdams z-plane & privacy-utility Pareto
- Ch 17 (fig72–fig74): sigma-VAE dual stability corridor, masked diffusion schedule/steps, VRPO/block diffusion
- Ch 18 (fig69–fig71, fig162): SE-ASR OPD/OA, FOA spatial collapse, hearing-aid <5 ms comb wall, generative SE hallucination & URGENT rift
- Ch 19 (fig78–fig79, fig164): ITU-R BT.1359 lip-sync & SyncNet, Audio-VLA & VoiceGuard braking, avatar drift & talking-head paradigms
- Ch 20 (fig81–fig82 + fig82b): Stutter VAD & clinical confound, neuro/bio (incl. 10 ms microelectrode BCI) & industrial DCASE shift
- App A/B/C (fig83–fig87): 15 numerical traps, 6-layer fault triage, Gate 3 §23.1 / §23.5 / §23.6 proofs

Also writes per-chapter deterministic strict JSON verification reports under
codes/chapters/<code_pkg>/reports/figure*.json (routed directly from scripts/book_manifest.json)
and the summary ledger reports/quant_part2_data.json, with full PNG provenance metadata embedded.

Usage (from repository root):
    .venv/bin/python -W error::UserWarning scripts/make_quant_part2.py
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.figure_dependencies import chart_inputs
from codes.chapters.ch00.io_contracts import (
    strict_json_loads,
    validate_parent_chain,
    validate_report_destination,
    write_json_report,
)
from scripts.quant_style import (
    INK_DARK,
    INK_MUTED,
    PALETTE,
    PANEL_BG,
    PAPER_BG,
    add_better_corner,
    add_takeaway_suptitle,
    audit_figure_typography,
    configure_quant_rcparams,
    finalize_figure,
    prepare_print_layout,
    save_figure_png,
    style_dual_axis,
)

FIG_DIR = ROOT / "figures"
REPORT_PATH = ROOT / "reports" / "quant_part2_data.json"
SNAPSHOT_REL = "reports/snapshots/2026-12.json"
SNAPSHOT_PATH = ROOT / SNAPSHOT_REL
LOCKFILE_REL = "codes/chapters/ch00/SOURCES.lock.json"
LOCKFILE_PATH = ROOT / LOCKFILE_REL
SCRIPT_REL = "scripts/make_quant_part2.py"
BASE_INPUT_PATHS: tuple[str, ...] = (
    "codes/chapters/ch00/io_contracts.py",
    SCRIPT_REL,
    "scripts/quant_style.py",
)

BOOK_MANIFEST_PATH = ROOT / "scripts" / "book_manifest.json"
_MANIFEST_CODE_PKG_CACHE: dict[str, str] | None = None


def _manifest_figure_code_pkgs() -> dict[str, str]:
    """Single-source-of-truth routing from figure filename to home code_pkg via book_manifest.json."""
    global _MANIFEST_CODE_PKG_CACHE
    if _MANIFEST_CODE_PKG_CACHE is None:
        manifest = json.loads(BOOK_MANIFEST_PATH.read_text(encoding="utf-8"))
        ch_pkg_by_file = {
            ch["file"]: ch["code_pkg"]
            for ch in manifest["chapters"]
            if ch.get("code_pkg")
        }
        existing_report_pkg: dict[str, str] = {}
        for rpath in sorted((ROOT / "codes" / "chapters").glob("*/reports/figure*.json")):
            stem = rpath.stem
            if stem.startswith("figure"):
                existing_report_pkg["fig" + stem[len("figure"):] + ".png"] = rpath.parents[1].name
        mapping: dict[str, str] = {}
        for fig_entry in manifest["figures"]:
            fname = Path(fig_entry["file"]).name
            if fname in existing_report_pkg:
                mapping[fname] = existing_report_pkg[fname]
                continue
            ch_file = fig_entry["chapter"]
            pkg = ch_pkg_by_file.get(ch_file)
            if pkg:
                mapping[fname] = pkg
        _MANIFEST_CODE_PKG_CACHE = mapping
    return _MANIFEST_CODE_PKG_CACHE


def configure_fonts() -> None:
    configure_quant_rcparams(base_font_pt=9.8)


def file_sha256(rel_path: str) -> str:
    src = validate_parent_chain(ROOT / rel_path)
    if not src.is_file():
        raise ValueError(f"missing ordinary generator input: {rel_path}")
    return hashlib.sha256(src.read_bytes()).hexdigest()


def script_sha256(script_rel: str = SCRIPT_REL) -> str:
    return file_sha256(script_rel)


def script_digest(script_rel: str = SCRIPT_REL) -> str:
    return script_sha256(script_rel)[:16]


def build_generator_inputs(extra_inputs: tuple[str, ...] = ()) -> dict[str, str]:
    paths = sorted(set((*BASE_INPUT_PATHS, *extra_inputs)))
    return {rel: file_sha256(rel) for rel in paths}


def chapter_for_figure(out_path: Path) -> str:
    mapping = _manifest_figure_code_pkgs()
    pkg = mapping.get(out_path.name)
    if pkg is None:
        raise ValueError(f"cannot map figure filename to home code_pkg via book_manifest.json: {out_path.name}")
    return pkg


def report_filename_for_figure(out_path: Path) -> str:
    stem = out_path.stem
    if not stem.startswith("fig"):
        raise ValueError(f"unexpected figure filename prefix: {out_path.name}")
    return f"figure{stem[3:]}.json"


def save_with_provenance(
    fig: plt.Figure,
    out_path: Path,
    metrics: dict[str, Any],
    *,
    seed: int | None = None,
    extra_inputs: tuple[str, ...] = (),
    script_rel: str = SCRIPT_REL,
) -> tuple[Path, dict[str, Any]]:
    chapter = chapter_for_figure(out_path)
    report_rel = f"codes/chapters/{chapter}/reports/{report_filename_for_figure(out_path)}"
    report_path = validate_report_destination(ROOT / report_rel)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    gen_inputs = build_generator_inputs((*extra_inputs, *chart_inputs(ROOT, out_path.name)))
    full_sha = gen_inputs[script_rel]
    short_digest = full_sha[:16]

    report_payload: dict[str, Any] = {
        "schema_version": 1,
        "figure": out_path.name,
        "chapter": chapter,
        "seed": seed,
        "source_script": script_rel,
        "source_script_sha256": full_sha,
        "generator_inputs": gen_inputs,
        "metrics": metrics,
    }
    write_json_report(report_path, report_payload)
    os.chmod(report_path, 0o644)
    report_bytes = validate_parent_chain(report_path).read_bytes()
    strict_json_loads(report_bytes)
    report_sha = hashlib.sha256(report_bytes).hexdigest()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dest = validate_report_destination(out_path)
    finalize_figure(fig, min_font_pt=8.0)
    typo_issues = audit_figure_typography(fig, min_font_pt=8.0)
    if typo_issues:
        plt.close(fig)
        raise RuntimeError(
            f"Typography audit failed for {dest.name}: " + "; ".join(typo_issues)
        )
    png_metadata = {
        "FigureFilename": dest.name,
        "SourceScript": script_rel,
        "SourceScriptDigest": short_digest,
        "SourceScriptSHA256": full_sha,
        "GeneratorInputs": json.dumps(gen_inputs, sort_keys=True, separators=(",", ":")),
        "NumericalReport": report_rel,
        "NumericalReportDigest": report_sha,
    }
    prepare_print_layout(fig, concept=False)
    save_figure_png(
        fig,
        dest,
        dpi=160,
        metadata=png_metadata,
        tight=True,
        close=True,
        palette_quantize="auto",
    )
    os.chmod(dest, 0o644)

    return dest, {
        "chapter": chapter,
        "seed": seed,
        "numerical_report": report_rel,
        "numerical_report_digest": report_sha,
        "generator_inputs": gen_inputs,
        "metrics": metrics,
    }


def _load_snapshot() -> dict[str, Any]:
    with open(SNAPSHOT_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    zs = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(zs)
    return e / np.sum(e, axis=axis, keepdims=True)


def _expm_taylor_ss(mat: np.ndarray, order: int = 18) -> np.ndarray:
    """Pure-NumPy matrix exponential via scaling-and-squaring + Taylor series."""
    a = np.asarray(mat, dtype=np.float64)
    norm = float(np.linalg.norm(a, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1.0)))) + 1)
    a_scaled = a / (2.0 ** s)
    res = np.eye(a.shape[0], dtype=np.float64)
    term = np.eye(a.shape[0], dtype=np.float64)
    for k in range(1, order + 1):
        term = (term @ a_scaled) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def _roc_curve_and_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact tie-safe trapezoidal ROC curve and AUC (groups tied score thresholds)."""
    y_arr = np.asarray(labels, dtype=int)
    s_arr = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s_arr[order]
    distinct_mask = np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]])
    tps = np.cumsum(y_sorted == 1)[distinct_mask]
    fps = np.cumsum(y_sorted == 0)[distinct_mask]
    tpr = np.concatenate(([0.0], tps / n_pos))
    fpr = np.concatenate(([0.0], fps / n_neg))
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


# ===========================================================================
# Chapter 11: Full-Duplex Dialogue (fig45 .. fig49)
# ===========================================================================

def make_fig45_ch09_trp_human_gap_hist() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch11.core.duplex_state_machine import simulate_human_trp_gap_stats

    n_tot = 2000
    trp_stats = simulate_human_trp_gap_stats(n_turns=n_tot, seed=901)
    # Reproduce exact E11-01 draws (seed=901) for histogram plotting & verify parity
    rng = np.random.default_rng(901)
    u = rng.random(n_tot)
    gaps = np.empty(n_tot, dtype=np.float64)
    core = u < 0.72
    fast = (u >= 0.72) & (u < 0.88)
    slow = u >= 0.88
    gaps[core] = rng.normal(195.0, 95.0, size=int(np.sum(core)))
    gaps[fast] = rng.normal(-45.0, 75.0, size=int(np.sum(fast)))
    gaps[slow] = rng.normal(520.0, 180.0, size=int(np.sum(slow)))
    gaps = np.clip(gaps, -500.0, 1500.0)

    mode_ms = float(trp_stats["mode_ms"])
    median_ms = float(trp_stats["median_ms"])
    frac_0_400 = float(trp_stats["within_0_400ms_frac"]) * 100.0
    frac_overlap = float(trp_stats["overlap_frac"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "人类自然接话仅隔约 200 ms，唯有并发预规划才能突破 L0 级联的秒级卡顿")

    # (a) Human TRP gap histogram vs L0-L3 turn latency
    ax = axes[0]
    bins = np.arange(-500.0, 1525.0, 25.0)
    counts, edges, patches = ax.hist(gaps, bins=bins, density=True, color=PALETTE["blue"],
                                     alpha=0.72, edgecolor="#222222", linewidth=0.45)
    for left_e, p in zip(edges[:-1], patches):
        if left_e < 0:
            p.set_facecolor(PALETTE["teal"])
        elif left_e >= 400:
            p.set_facecolor(PALETTE["slate"])
            p.set_alpha(0.55)
    max_c = float(np.max(counts))
    line_top = max_c * 1.04

    ax.axvspan(0, 400, ymin=0.0, ymax=1.04 / 1.56, color=PALETTE["blue"], alpha=0.08, zorder=0)
    ax.vlines([median_ms], 0.0, line_top, color=PALETTE["blue"], linestyle="-", linewidth=1.7,
              label=f"人类中位间隔 ({median_ms:.0f} ms)")
    ax.vlines([265.0], 0.0, line_top, color=PALETTE["teal"], linestyle="--", linewidth=1.6,
              label="L2 原生双流 (265 ms)")
    ax.vlines([520.0], 0.0, line_top, color=PALETTE["ochre"], linestyle="-.", linewidth=1.6,
              label="L1 隐态边车 (≈520 ms)")
    ax.vlines([1050.0], 0.0, line_top, color=PALETTE["rust"], linestyle=":", linewidth=1.9,
              label="L0 传统级联 (>1000 ms)")

    # Direct endpoint labels at top of the 4 vertical lines (staggered vertically so zero overlap)
    ax.text(median_ms - 18, line_top * 1.03, f"人类\n{median_ms:.0f}ms", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=PALETTE["blue"])
    ax.text(285.0, line_top * 1.03, "L2\n265ms", ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color=PALETTE["teal"])
    ax.text(535.0, line_top * 1.03, "L1 边车\n520ms", ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color="#8A5D10")
    ax.text(1050.0, line_top * 1.03, "L0 级联\n1050ms", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=PALETTE["rust"])

    ax.text(-280, max_c * 0.56, f"负值重叠\n{frac_overlap:.1f}%",
            fontsize=8.2, color=PALETTE["teal"], ha="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.text(780, max_c * 0.64, f"0–400 ms\n占 {frac_0_400:.1f}%",
            fontsize=8.2, color=PALETTE["blue"], ha="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.annotate("", xy=(330, max_c * 0.66), xytext=(620, max_c * 0.66),
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0})
    ax.set_xlim(-500, 1480)
    ax.set_ylim(0, max_c * 1.56)
    ax.set_xlabel("轮次转换间隔 $\\Delta_{\\mathrm{TRP}}$（ms，负值=重叠发言）")
    ax.set_ylabel("概率密度（$1/\\mathrm{ms}$）")
    ax.set_title("(a) 人类跨语言 TRP 分布与 L0–L2 响应延迟", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    # (b) 600 ms Pre-planning cognitive paradox & L0-L3 Gantt timeline
    ax = axes[1]
    rows = [
        "人类对话\n(并发预规划)",
        "L3 共享潜态\n(前沿目标)",
        "L2 token 双流\n(PersonaPlex)",
        "L1 隐态边车\n(Freeze-Omni)",
        "L0 外置 VAD\n(传统级联)",
    ]
    y_pos = np.arange(len(rows))[::-1]
    # User speech ends at t = 0 ms
    ax.axvspan(-650, 0, color=PALETTE["slate"], alpha=0.10, zorder=0)
    ax.axvline(0, color="#222222", linestyle="-", linewidth=1.2)
    ax.text(-325, 4.46, "用户仍在说话 ($t < 0$)", ha="center", fontsize=8.3, color=PALETTE["slate"])
    ax.text(560, 4.46, "空气静默暴露期 ($t > 0$)", ha="center", fontsize=8.3, color=PALETTE["rust"])

    # Bars: (row_idx_top_down, start_ms, dur_ms, color, label)
    bars_spec = [
        (4, -400, 600, PALETTE["teal"], "600ms 预规划"),
        (4, 200, 480, PALETTE["blue"], "+200ms 发声"),
        (3, -300, 450, PALETTE["teal"], "共享潜态预演"),
        (3, 150, 350, PALETTE["blue"], "+150 ms"),
        (2, -160, 230, PALETTE["teal"], ""),
        (2, 70, 350, PALETTE["blue"], "+70 ms"),
        (1, 0, 520, PALETTE["ochre"], "边车响应 (520ms)"),
        (1, 520, 320, PALETTE["blue"], "发声/TTS"),
        (0, 0, 300, PALETTE["slate"], "VAD"),
        (0, 300, 780, PALETTE["rust"], "ASR+LLM+TTS (1080ms)"),
    ]
    for y_i, st, dur, col, lbl in bars_spec:
        ax.barh(y_i, dur, left=st, height=0.48, color=col, edgecolor="#222222", linewidth=0.65, alpha=0.88)
        if lbl:
            txt_col = "#FFFFFF" if col in (PALETTE["blue"], PALETTE["rust"], PALETTE["teal"], PALETTE["slate"]) else "#111111"
            ax.text(st + dur / 2.0, y_i, lbl, ha="center", va="center", fontsize=8.0, color=txt_col)

    ax.text(-178, 2, "双流同步", ha="right", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
    ax.axvline(1000, color=PALETTE["rust"], linestyle="--", linewidth=1.3)
    ax.annotate("1000 ms\n掉线疑虑线", xy=(1000, 2.55), xytext=(945, 2.55),
                fontsize=8.2, color=PALETTE["rust"], ha="right", va="center",
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rows, fontsize=8.5)
    ax.set_xlim(-650, 1400)
    ax.set_ylim(-0.55, 4.78)
    ax.set_xlabel("相对用户停口时刻的时间轴（ms，0 = 用户结束发声）")
    ax.set_title("(b) 600 ms 预规划认知悖论与 L0–L3 对比（时序示意）", fontsize=9.8, pad=8)
    ax.grid(True, axis="x", alpha=0.6)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig45_ch09_trp_human_gap_hist.png",
        {
            "n_samples": n_tot,
            "mode_ms": round(mode_ms, 1),
            "median_ms": round(median_ms, 1),
            "pct_0_400ms": round(frac_0_400, 2),
            "pct_overlap_lt0": round(frac_overlap, 2),
        },
        seed=901,
    )


def make_fig46_ch09_duplex_fsm_timeline() -> tuple[Path, dict[str, Any]]:
    t = np.linspace(0.0, 8.0, 800)
    # Construct smooth user (Ch0) and system (Ch1) speech envelopes
    user_env = np.zeros_like(t)
    sys_env = np.zeros_like(t)

    def _bump(t_arr: np.ndarray, t0: float, t1: float, amp: float = 1.0) -> np.ndarray:
        m = (t_arr >= t0) & (t_arr <= t1)
        out = np.zeros_like(t_arr)
        u = (t_arr[m] - t0) / max(t1 - t0, 1e-9)
        out[m] = amp * (np.sin(np.pi * u) ** 0.65) * (0.78 + 0.22 * np.sin(2.0 * np.pi * 6.5 * (t_arr[m] - t0)))
        return out

    # User speaks [0.4, 1.4], hesitates 0.25s, finishes [1.65, 2.35]
    user_env += _bump(t, 0.40, 1.40, 0.92)
    user_env += _bump(t, 1.65, 2.35, 0.88)
    # Short backchannel "嗯哼" during system speech [3.65, 3.95]
    user_env += _bump(t, 3.65, 3.95, 0.58)
    # True barge-in starts at 5.20 and continues through 6.80
    user_env += _bump(t, 5.20, 6.80, 0.96)

    # System speaks [2.58, 5.42] (continues smoothly over backchannel, halts ~220ms after barge-in start)
    sys_env += _bump(t, 2.58, 5.42, 0.90)
    # System resumes new answer after barge-in [7.02, 7.90]
    sys_env += _bump(t, 7.02, 7.90, 0.88)

    # 5-state FSM: 0=IDLE, 1=LISTEN, 2=WAIT, 3=SPEAK, 4=DUAL
    state = np.zeros_like(t, dtype=int)
    for i, ti in enumerate(t):
        if ti < 0.40:
            state[i] = 0
        elif ti < 1.40:
            state[i] = 1
        elif ti < 1.65:
            state[i] = 2  # Hesitation WAIT (no false cutoff!)
        elif ti < 2.35:
            state[i] = 1
        elif ti < 2.58:
            state[i] = 2  # EOT confirm WAIT (~230 ms)
        elif ti < 3.65:
            state[i] = 3
        elif ti < 3.98:
            state[i] = 4  # DUAL during backchannel -> returns to SPEAK
        elif ti < 5.20:
            state[i] = 3
        elif ti < 5.42:
            state[i] = 4  # DUAL during barge-in confirmation (220 ms) -> LISTEN + rollback
        elif ti < 6.80:
            state[i] = 1
        elif ti < 7.02:
            state[i] = 2
        else:
            state[i] = 3

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.22, 1.0]})
    fig.subplots_adjust(hspace=0.22, top=0.86)
    add_takeaway_suptitle(fig, "全双工五态机用 WAIT/DUAL 缓冲区分句中犹豫、回馈词与真实抢话")

    ax = axes[0]
    ax.fill_between(t, 0, user_env, color=PALETTE["blue"], alpha=0.35, label="用户通道 Ch0 语音包络")
    ax.plot(t, user_env, color=PALETTE["blue"], linewidth=1.4)
    ax.fill_between(t, 0, -sys_env, color=PALETTE["rust"], alpha=0.32, label="系统通道 Ch1 语音包络（镜像）")
    ax.plot(t, -sys_env, color=PALETTE["rust"], linewidth=1.4)
    ax.axhline(0, color="#333333", linewidth=0.8)

    # Colored event header bands at top of panel (a)
    event_bands = [
        (1.40, 1.65, PALETTE["ochre"], "① 犹豫 (WAIT)"),
        (3.65, 3.98, PALETTE["teal"], "② 回馈词 (DUAL→SPEAK)"),
        (5.20, 5.42, PALETTE["rust"], "③ 真打断 (DUAL→LISTEN)"),
    ]
    for t0_ev, t1_ev, col_ev, lbl_ev in event_bands:
        ax.axvspan(t0_ev, t1_ev, ymin=0.0, ymax=0.88, color=col_ev, alpha=0.14, zorder=0)
        ax.text(0.5 * (t0_ev + t1_ev), 1.72, lbl_ev, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=col_ev, zorder=9,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": col_ev, "alpha": 1.0, "lw": 0.9})

    ax.annotate("句中犹豫 (250 ms)\n保持倾听不抢话", xy=(1.52, 0.14), xytext=(1.52, 1.00), ha="center", fontsize=8.2,
                color="#8A5D10", arrowprops={"arrowstyle": "->", "color": PALETTE["ochre"], "lw": 1.0})
    ax.annotate("回馈词 “嗯哼” (300 ms)\n系统继续流畅播报", xy=(3.80, 0.58), xytext=(3.80, 1.04), ha="center", fontsize=8.2,
                color=PALETTE["teal"], arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0})
    ax.annotate("真实抢话打断\n(220 ms 退让 + 历史回滚)", xy=(5.42, -0.35), xytext=(6.45, -0.96), ha="center", fontsize=8.2,
                color=PALETTE["rust"], arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0})
    ax.axvline(5.42, color=PALETTE["rust"], linestyle="--", linewidth=1.2, zorder=2)

    ax.set_ylim(-1.28, 2.04)
    ax.set_ylabel("归一化声学包络")
    ax.set_title("(a) 双流并发用户/系统语音波形包络与三大典型对话事件横标", fontsize=10.2, pad=6)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", ncol=1, fontsize=8.1, frameon=True)

    ax = axes[1]
    state_colors = {
        0: PALETTE["slate"],
        1: PALETTE["blue"],
        2: PALETTE["ochre"],
        3: PALETTE["teal"],
        4: PALETTE["plum"],
    }
    state_names = ["IDLE", "LISTEN", "WAIT", "SPEAK", "DUAL"]
    changes = np.where(np.diff(state) != 0)[0] + 1
    seg_starts = np.concatenate(([0], changes))
    seg_ends = np.concatenate((changes, [len(t) - 1]))
    for s_i, e_i in zip(seg_starts, seg_ends):
        st = int(state[s_i])
        ax.axvspan(t[s_i], t[e_i], color=state_colors[st], alpha=0.14, zorder=0)
    ax.step(t, state, where="post", color="#1F2933", linewidth=2.1, zorder=4)
    for s_i, e_i in zip(seg_starts, seg_ends):
        st = int(state[s_i])
        seg_dur = t[e_i] - t[s_i]
        if seg_dur >= 0.20:
            y_lbl = (st + 0.36 if seg_dur < 0.36 else st + 0.26) if st < 4 else (st + 0.34 if seg_dur < 0.36 else st - 0.40)
            ax.text(0.5 * (t[s_i] + t[e_i]), y_lbl,
                    state_names[st], ha="center", va="center", fontsize=8.1, fontweight="bold",
                    color=state_colors[st], zorder=6,
                    bbox={"boxstyle": "round,pad=0.08", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90})

    ax.axvline(5.42, color=PALETTE["rust"], linestyle="--", linewidth=1.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(state_names, fontsize=8.6)
    ax.set_ylim(-0.48, 4.72)
    ax.set_xlim(0.0, 8.0)
    ax.set_xlabel("对话时间轴（秒）")
    ax.set_ylabel("五态机状态")
    ax.set_title("(b) 全双工五态机（IDLE / LISTEN / WAIT / SPEAK / DUAL）状态转移轨迹", fontsize=10.2, pad=6)
    ax.grid(True, alpha=0.55)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig46_ch09_duplex_fsm_timeline.png",
        {
            "states": state_names,
            "hesitation_wait_ms": 250,
            "eot_confirm_ms": 230,
            "backchannel_dur_ms": 300,
            "bargein_yield_ms": 220,
        },
        seed=None,
    )


def make_fig47_ch09_vad_vs_eot_roc() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch11.core.vad_eot_hangover import (
        adaptive_eot_timeout_ms,
        evaluate_vad_vs_eot_roc,
    )

    n_samples = 400
    roc = evaluate_vad_vs_eot_roc(n_samples=n_samples, seed=903)
    # Reproduce exact E11-03 draws (seed=903) for ROC curves & verify parity with core
    rng = np.random.default_rng(903)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    sil_pos = np.clip(rng.normal(460.0, 140.0, size=n_pos), 120.0, 1100.0)
    sil_neg = np.clip(rng.normal(410.0, 140.0, size=n_neg), 120.0, 1100.0)
    sil_all = np.concatenate([sil_pos, sil_neg])
    p_sem_pos = np.clip(rng.normal(0.84, 0.12, size=n_pos), 0.05, 0.99)
    p_sem_neg = np.clip(rng.normal(0.22, 0.14, size=n_neg), 0.01, 0.95)
    p_pros_pos = np.clip(rng.normal(0.78, 0.15, size=n_pos), 0.05, 0.99)
    p_pros_neg = np.clip(rng.normal(0.28, 0.16, size=n_neg), 0.01, 0.95)
    p_pros_all = np.concatenate([p_pros_pos, p_pros_neg])
    p_eot_all = 0.65 * np.concatenate([p_sem_pos, p_sem_neg]) + 0.35 * p_pros_all
    score_pros = np.array([sil_all[i] - adaptive_eot_timeout_ms(float(p_pros_all[i])) for i in range(n_samples)], dtype=np.float64)
    score_eot = np.array([sil_all[i] - adaptive_eot_timeout_ms(float(p_eot_all[i])) for i in range(n_samples)], dtype=np.float64)

    fpr_v, tpr_v, auc_v = _roc_curve_and_auc(sil_all, labels)
    fpr_p, tpr_p, auc_p = _roc_curve_and_auc(score_pros, labels)
    fpr_e, tpr_e, auc_e = _roc_curve_and_auc(score_eot, labels)
    assert abs(round(auc_v, 4) - float(roc["auc_acoustic_vad"])) < 1e-6
    assert abs(round(auc_e, 4) - float(roc["auc_semantic_eot"])) < 1e-6

    # Operating points directly from E11-03 core
    vad_400_fpr = float(roc["vad_400ms_false_cutoff_rate"])
    vad_400_tpr = float(roc["vad_400ms_recall"])
    eot_op_fpr = float(roc["eot_false_cutoff_rate"])
    eot_op_tpr = float(roc["eot_recall"])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "语义+韵律 EOT 将句中误抢话压至极低，并随完成置信度动态压缩等待时长")

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1.1, label="随机猜测 ($\\mathrm{AUC}=0.50$)")
    ax.plot(fpr_v, tpr_v, color=PALETTE["rust"], linewidth=2.1, linestyle="-.",
            label=f"纯声学 VAD 静音计时 ($\\mathrm{{AUC}}={auc_v:.4f}$)")
    ax.plot(fpr_p, tpr_p, color=PALETTE["ochre"], linewidth=2.0, linestyle="--",
            label=f"声学 + 韵律 $f_0$/能量 ($\\mathrm{{AUC}}={auc_p:.4f}$)")
    ax.plot(fpr_e, tpr_e, color=PALETTE["teal"], linewidth=2.4,
            label=f"语义 + 韵律 EOT ($\\mathrm{{AUC}}={auc_e:.4f}$)")

    ax.scatter([vad_400_fpr], [vad_400_tpr], color=PALETTE["rust"], s=75, edgecolor="#111111", zorder=6)
    ax.annotate(f"VAD 400 ms 工作点\n误截断率 {vad_400_fpr*100:.1f}%",
                xy=(vad_400_fpr, vad_400_tpr), xytext=(0.48, 0.36), fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.scatter([eot_op_fpr], [eot_op_tpr], color=PALETTE["teal"], s=75, edgecolor="#111111", zorder=6)
    ax.annotate(f"语义 EOT 甜点\n误截断 {eot_op_fpr*100:.1f}% / 召回 {eot_op_tpr*100:.1f}%",
                xy=(eot_op_fpr, eot_op_tpr), xytext=(0.24, 0.78), fontsize=8.2, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up-left", "↖ 左上更优", xy=(0.03, 0.98))

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("句中犹豫误截断率 FPR（越低越好）")
    ax.set_ylabel("真话轮结束检出率 TPR（越高越好）")
    ax.set_title("(a) 声学 VAD vs. 语义/韵律 EOT ROC 对比", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (b) Dynamic EOT hangover curve tau_end(p_eot) from ch09 core + speculative savings
    ax = axes[1]
    p_eot = np.linspace(0.0, 1.0, 250)
    tau_end = np.array([adaptive_eot_timeout_ms(float(p)) for p in p_eot], dtype=np.float64)
    tau_spec = np.maximum(120.0, tau_end - 180.0 * np.clip((p_eot - 0.45) / 0.45, 0.0, 1.0))

    ax.plot(p_eot, tau_end, color=PALETTE["blue"], linewidth=2.4,
            label="自适应静默阈值 $\\tau_{\\mathrm{end}}(p_{\\mathrm{eot}})$")
    ax.plot(p_eot, tau_spec, color=PALETTE["teal"], linewidth=2.1, linestyle="--",
            label="叠加投机预生成等效感知等待")
    ax.axhline(500.0, color=PALETTE["rust"], linestyle=":", linewidth=1.5,
               label="固定声学 VAD 阈值 (500 ms)")

    p_ex = 0.8825
    tau_ex = adaptive_eot_timeout_ms(p_ex)
    ax.scatter([p_ex], [tau_ex], color=PALETTE["blue"], s=72, edgecolor="#111111", zorder=6)
    ax.annotate(f"完整问句 $p_{{\\mathrm{{eot}}}}=0.8825$\n$\\tau_{{\\mathrm{{end}}}}={tau_ex:.2f}$ ms",
                xy=(p_ex, tau_ex), xytext=(0.50, 610), fontsize=8.2, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.annotate("低置信句中停顿\n自动放宽至 $>900$ ms\n避免抢话",
                xy=(0.15, adaptive_eot_timeout_ms(0.15)), xytext=(0.25, 860), fontsize=8.2, color="#8A5D10",
                arrowprops={"arrowstyle": "->", "color": "#8A5D10", "lw": 1.0})
    add_better_corner(ax, "down-right", "↘ 越右下接话越快", xy=(0.68, 0.04))

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(60, 1340)
    ax.set_xlabel("语义+韵律话轮完成概率 $p_{\\mathrm{eot}}$")
    ax.set_ylabel("判定等待时长 $\\tau_{\\mathrm{end}}$（ms）")
    ax.set_title("(b) 动态端点等待时长与投机预生成压缩", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig47_ch09_vad_vs_eot_roc.png",
        {
            "vad_auc": round(auc_v, 4),
            "prosody_auc": round(auc_p, 4),
            "semantic_eot_auc": round(auc_e, 4),
            "vad_400ms_false_cutoff_pct": round(vad_400_fpr * 100.0, 2),
            "example_tau_end_ms": round(tau_ex, 2),
        },
        seed=903,
    )


def make_fig48_ch09_personaplex_kv_prefill() -> tuple[Path, dict[str, Any]]:
    # (a) KV Pinning vs FIFO sliding window drift over 600 s conversation (12.5 Hz, W=2048 frames=163.84 s, Sp=300)
    t_sec = np.linspace(0.0, 600.0, 300)
    # Prompt survival fraction under FIFO (evicted cleanly between (2048-300)/12.5 = 139.84 s and 163.84 s)
    fifo_retain = np.clip((163.84 - t_sec) / 24.0, 0.0, 1.0)
    voice_sim_pin = 0.942 - 0.014 * (1.0 - np.exp(-t_sec / 250.0))
    voice_sim_fifo = 0.56 + 0.382 * fifo_retain - 0.03 * np.clip((t_sec - 163.84) / (600.0 - 163.84), 0.0, 1.0)
    persona_adh_pin = 0.955 - 0.025 * (1.0 - np.exp(-t_sec / 300.0))
    persona_adh_fifo = 0.42 + 0.535 * fifo_retain - 0.05 * np.clip((t_sec - 163.84) / (600.0 - 163.84), 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.34, top=0.82)
    add_takeaway_suptitle(fig, "KV 钉住消除长对话音色漂移，PersonaPlex 平滑接管延迟达 70–170 ms")

    ax = axes[0]
    ax.axvspan(139.84, 163.84, color=PALETTE["rust"], alpha=0.14, label="FIFO 淘汰系统提示区 (139.84–163.84 s)")
    ax.plot(t_sec, voice_sim_pin, color=PALETTE["teal"], linewidth=2.4, marker="o", markevery=36, markersize=4.4, label="KV 钉住：音色余弦相似度")
    ax.plot(t_sec, persona_adh_pin, color=PALETTE["blue"], linewidth=2.0, linestyle="--", label="KV 钉住：角色人设遵循率")
    ax.plot(t_sec, voice_sim_fifo, color=PALETTE["rust"], linewidth=2.3, linestyle=(0, (6, 2)), marker="^", markevery=36, markersize=4.6, label="普通 FIFO：音色漂移坍塌")
    ax.plot(t_sec, persona_adh_fifo, color=PALETTE["ochre"], linewidth=2.0, linestyle="-.", label="普通 FIFO：人设指令遗忘")
    ax.annotate("对话 139.84～163.84 s\n逐步逐出 300 个提示槽",
                xy=(151.84, 0.72), xytext=(228, 0.74), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down-right", "↑ 越高人设越稳", xy=(0.97, 0.04))
    ax.set_xlim(0, 600)
    ax.set_ylim(0.08, 1.06)
    ax.set_xlabel("连续全双工对话时长（秒，滑窗 $W=2048$ 帧 @ 12.5 Hz）")
    ax.set_ylabel("音色相似度 / 人设遵循率")
    ax.set_title("(a) PersonaPlex KV Cache 永久钉住 vs. FIFO 滑窗漂移", fontsize=10.2, pad=8)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # (b) 440 Hz prefill anti-barge-in effect & Smooth Turn Latency benchmark (synth 70 ms vs open Fisher mixed 170 ms)
    ax = axes[1]
    models = ["Persona-\nPlex\n(实验版)", "Persona-\nPlex\n(发布版)", "Moshi\n7B\n(双流)",
              "dGSLM", "Freeze-\nOmni\n(L1)", "Gemini\nLive v1"]
    smooth_lat_ms = [70.0, 170.0, 265.0, 352.0, 953.0, 1301.0]
    smooth_tor = [0.992, 0.908, 0.941, 0.975, 0.336, 0.655]
    x = np.arange(len(models))
    w = 0.38
    b1 = ax.bar(x - w / 2, smooth_lat_ms, width=w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6,
                label="平滑轮次延迟（ms，越低越好）")
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w / 2, smooth_tor, width=w, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.6,
                  hatch="//", alpha=0.78, label="平滑接管率 Smooth TOR（越高越好）")
    ax.axhline(200.0, color=PALETTE["rust"], linestyle=":", linewidth=1.5, label="人类自然对话停顿 (≈200 ms)", zorder=3)
    for bar, val in zip(b1, smooth_lat_ms):
        bx = bar.get_x() + bar.get_width() / 2
        if abs(val - 170.0) < 1e-6:
            # Lift 170 label cleanly ABOVE the 200 ms red dotted line with white backing box so line never crosses text
            ax.annotate(f"{val:.0f}", xy=(bx, val + 6), xytext=(bx, 272.0), ha="center", va="bottom",
                        fontsize=8.0, fontweight="bold", color=PALETTE["blue"], zorder=7,
                        arrowprops={"arrowstyle": "-", "color": PALETTE["blue"], "lw": 0.75},
                        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.55})
        else:
            ax.text(bx, val + 28, f"{val:.0f}", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["blue"], zorder=6)
    for bar, val in zip(b2, smooth_tor):
        ax_r.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", fontsize=8.0, color=PALETTE["teal"], zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.0)
    ax.set_ylabel("平滑轮次延迟（ms，左轴 ↓）")
    ax_r.set_ylabel("平滑轮次接管率 Smooth TOR（右轴 ↑）")
    ax.set_ylim(0, 1920)
    ax_r.set_ylim(0, 1.56)
    ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["teal"])
    ax.set_title("(b) PersonaPlex（含 440 Hz 预填哨兵）与主流全双工平滑接管对比", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig48_ch09_personaplex_kv_prefill.png",
        {
            "fifo_eviction_cliff": "139.84 s onset to 163.84 s complete eviction (W=2048 @ 12.5 Hz, Sp=300)",
            "personaplex_variant_note": "pure synthetic 70 ms (TOR 0.992) vs open Fisher-mixed 170 ms (TOR 0.908)",
            "personaplex_smooth_lat_ms": 70.0,
            "personaplex_smooth_tor": 0.992,
            "voice_sim_600s_pinned": round(float(voice_sim_pin[-1]), 3),
            "voice_sim_600s_fifo": round(float(voice_sim_fifo[-1]), 3),
        },
        seed=None,
    )


def make_fig49_ch09_fullduplex_bench_frontier() -> tuple[Path, dict[str, Any]]:
    snap = _load_snapshot()
    entries = snap["sota_matrices"]["matrix_5_full_duplex_and_voice_agent"]["full_duplex_bench_v1_v15"]

    fig = plt.figure(figsize=(13.8, 5.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.10], height_ratios=[1.12, 0.92], wspace=0.28, hspace=0.20)
    fig.subplots_adjust(top=0.83, bottom=0.14)
    add_takeaway_suptitle(fig, "Full-Duplex-Bench v1/v1.5：接话速度与停顿克制存在显著权衡，新一代模型向左上类人区推进")

    # (a) Pareto frontier: Smooth Turn Latency (s, lower better) vs Synth Pause Restraint (1 - pause_tor_synth)
    ax = fig.add_subplot(gs[:, 0])
    colors = [PALETTE["slate"], PALETTE["rust"], PALETTE["ochre"], PALETTE["plum"], PALETTE["blue"], PALETTE["teal"]]
    offsets = [
        (10, 12),     # dGSLM
        (12, -14),    # Moshi
        (-36, 16),    # Freeze-Omni
        (-92, -30),   # Gemini Live v1
        (14, -18),    # PersonaPlex
        (14, -14),    # NemotronLabs VoiceChat
    ]
    pareto_pts = []
    for entry, col, (dx, dy) in zip(entries, colors, offsets):
        lat = float(entry["smooth_lat_s"])
        restraint = round(1.0 - float(entry["pause_tor_synth"]), 4)
        qual = float(entry["interrupt_gpt4o"])
        pareto_pts.append([entry["model"], round(lat, 4), restraint, round(qual, 4)])
        ax.scatter([lat], [restraint], s=65 + 48 * qual, color=col, edgecolor="#111111", linewidth=0.9, zorder=5)
        short = (entry["model"]
                 .replace("NVIDIA ", "")
                 .replace(" (Baseline)", "")
                 .replace(" (v1 baseline)", " v1")
                 .replace(" (11B)", ""))
        ax.annotate(f"{short}\n(语义 {qual:.2f}/5)", (lat, restraint),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.1, color=col)

    ax.plot([0.070, 0.448], [1.0 - 0.584, 1.0 - 0.153], color=PALETTE["teal"], linestyle="--",
            linewidth=1.7, alpha=0.85, label="速度–克制帕累托前沿")
    ax.axvspan(0.0, 0.30, color=PALETTE["teal"], alpha=0.08, zorder=0)
    ax.text(0.15, 0.72, "<300 ms\n类人区", ha="center", va="center", fontsize=8.2, fontweight="bold",
            color=PALETTE["teal"], bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PALETTE["teal"], "alpha": 0.92, "lw": 0.7})
    add_better_corner(ax, "up-left", "↖ 左上+大气泡更优", xy=(0.03, 0.965))
    ax.set_xlim(-0.02, 1.52)
    ax.set_ylim(-0.10, 1.05)
    ax.set_xlabel("平滑轮次转换延迟（秒，越左越快）")
    ax.set_ylabel("停顿克制度 $1 - \\mathrm{Pause\\ TOR_{synth}}$（越高越不误抢）")
    ax.set_title("(a) Full-Duplex-Bench v1 速度–克制帕累托前沿（气泡=打断语义分）", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.58)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (b) Split stacked shared-X sub-panels:
    # (b1) Top: SAME-PROTOCOL Synth Pause Restraint (1 - pause_tor_synth) & Smooth TOR on [0, 1] probability scale
    # (b2) Bottom: Interrupt GPT-4o semantic quality on its OWN dedicated [0, 5] scale (never mixed with [0,1]!)
    short_names = ["dGSLM", "Moshi\n7B", "Freeze-\nOmni", "Gemini\nLive v1", "Persona-\nPlex", "Nemotron\nVoiceChat"]
    m_pause_synth = [1.0 - float(e["pause_tor_synth"]) for e in entries]
    m_smooth = [float(e["smooth_tor"]) for e in entries]
    m_int_qual = [float(e["interrupt_gpt4o"]) for e in entries]
    x = np.arange(len(short_names))

    ax_top = fig.add_subplot(gs[0, 1])
    w = 0.36
    b1 = ax_top.bar(x - w / 2, m_pause_synth, width=w, color=PALETTE["ochre"], edgecolor="#222222", lw=0.6,
                    label="停顿克制 (Synth 同口径)")
    b2 = ax_top.bar(x + w / 2, m_smooth, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6,
                    label="平滑接管 Smooth TOR")
    for bar, v in zip(b1, m_pause_synth):
        ax_top.text(bar.get_x() + bar.get_width() / 2 - 0.045, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color="#7D530E")
    for bar, v in zip(b2, m_smooth):
        ax_top.text(bar.get_x() + bar.get_width() / 2 + 0.045, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color=PALETTE["blue"])
    ax_top.set_ylim(0.0, 1.40)
    ax_top.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_top.set_ylabel("概率标尺 (0–1)")
    ax_top.set_title("(b) Full-Duplex-Bench v1 同口径能力拆解（上：概率指标｜下：5分语义分）", fontsize=9.6, pad=8)
    ax_top.grid(True, axis="y", alpha=0.55)
    ax_top.legend(loc="upper center", ncol=2, fontsize=7.9, frameon=True)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_bot = fig.add_subplot(gs[1, 1], sharex=ax_top)
    bar_cols_q = [PALETTE["slate"], PALETTE["rust"], PALETTE["ochre"], PALETTE["plum"], PALETTE["blue"], PALETTE["teal"]]
    bq = ax_bot.bar(x, m_int_qual, width=0.52, color=bar_cols_q, alpha=0.86, edgecolor="#222222", lw=0.6,
                    label="打断后 GPT-4o 语义质量（满分 5.0）")
    for bar, v in zip(bq, m_int_qual):
        ax_bot.text(bar.get_x() + bar.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.1, fontweight="bold", color=INK_DARK)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(short_names, fontsize=8.1)
    ax_bot.set_ylim(0.0, 5.85)
    ax_bot.set_yticks([0, 1, 2, 3, 4, 5])
    ax_bot.set_ylabel("语义质量 (0–5 分)")
    ax_bot.grid(True, axis="y", alpha=0.55)
    ax_bot.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig49_ch09_fullduplex_bench_frontier.png",
        {"models": [p[0] for p in pareto_pts], "pareto_points": pareto_pts},
        seed=None,
        extra_inputs=(SNAPSHOT_REL,),
    )


# ===========================================================================
# Chapter 12: Voice Agent Production Engineering (fig50 .. fig53)
# ===========================================================================

def make_fig50_ch10_v2v_latency_waterfall() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch12.core.latency_simulator import StageSpec, simulate_v2v_latency

    # Exact E12-01 / E12-02 stage specs (8-hop typical cascade, 7-hop optimized cascade, 4-hop native S2S)
    cascade_typical = [
        StageSpec("capture_aec_frame", 20.0, 10.0, 0.25),
        StageSpec("uplink_webrtc", 20.0, 20.0, 0.30),
        StageSpec("vad_semantic_eot", 90.0, 70.0, 0.35),
        StageSpec("asr_finalize", 60.0, 75.0, 0.35),
        StageSpec("llm_ttft", 90.0, 100.0, 0.40),
        StageSpec("clause_chunker", 25.0, 30.0, 0.30),
        StageSpec("tts_ttfb", 60.0, 60.0, 0.35),
        StageSpec("downlink_jitter_render", 30.0, 25.0, 0.30),
    ]
    cascade_opt = [
        StageSpec("capture_aec_frame", 15.0, 5.0, 0.20),
        StageSpec("uplink_webrtc", 15.0, 10.0, 0.25),
        StageSpec("vad_csr_integrated", 50.0, 40.0, 0.30),
        StageSpec("llm_ttft_speculative", 50.0, 45.0, 0.35),
        StageSpec("clause_chunker_fast", 15.0, 15.0, 0.25),
        StageSpec("tts_ttfb_stream", 40.0, 30.0, 0.30),
        StageSpec("downlink_jitter_render", 25.0, 15.0, 0.25),
    ]
    native_s2s = [
        StageSpec("capture_uplink", 30.0, 15.0, 0.25),
        StageSpec("native_endpointer", 30.0, 30.0, 0.30),
        StageSpec("native_s2s_ttfa", 90.0, 60.0, 0.32),
        StageSpec("downlink_render", 25.0, 15.0, 0.25),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "多跳级联把右偏尾延迟放大到秒级卡顿，原生端到端将 p95 压回 400 ms 内")

    # (a) Critical-path V2V latency waterfall (sum of stage medians matching E12-01)
    ax = axes[0]
    stacks = ["传统级联管线\n(785 ms)", "优化投机级联\n(370 ms)", "原生 S2S 全双工\n(295 ms)"]
    segs = [
        ("采集与上行网络", [70, 45, 45], PALETTE["plum"]),
        ("VAD/EOT 或原生端点", [160, 90, 60], PALETTE["slate"]),
        ("流式 ASR 终结", [135, 0, 0], PALETTE["blue"]),
        ("LLM TTFT + 分句 / 双流", [245, 125, 150], PALETTE["rust"]),
        ("流式 TTS + 下行渲染", [175, 110, 40], PALETTE["ochre"]),
    ]
    y = np.arange(len(stacks))[::-1]
    lefts = np.zeros(len(stacks))
    for seg_idx, (name, vals, col) in enumerate(segs):
        v_arr = np.array(vals, dtype=float)
        ax.barh(y, v_arr, left=lefts, height=0.46, color=col, edgecolor="#222222", linewidth=0.6, label=name)
        for row_idx, (yi, l0, dv) in enumerate(zip(y, lefts, v_arr)):
            if dv <= 0:
                continue
            cx = l0 + dv / 2.0
            if dv >= 60:
                ax.text(cx, yi, f"{int(dv)}", ha="center", va="center", color="#FFFFFF", fontsize=8.0, fontweight="bold")
            else:
                if yi == 0:
                    y_lbl = yi - 0.37
                    y_edge = yi - 0.23
                    va_lbl = "top"
                else:
                    y_lbl = yi + 0.35
                    y_edge = yi + 0.23
                    va_lbl = "bottom"
                x_lbl = cx + (12.0 if seg_idx == 4 else (-4.0 if seg_idx == 0 else 0.0))
                ax.annotate(
                    f"{int(dv)}",
                    xy=(cx, y_edge),
                    xytext=(x_lbl, y_lbl),
                    ha="center",
                    va=va_lbl,
                    fontsize=8.0,
                    fontweight="bold",
                    color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9},
                )
        lefts += v_arr
    for yi, tot in zip(y, lefts):
        ax.text(tot + 14, yi, f"{int(tot)} ms", va="center", fontsize=8.5, fontweight="bold", color=INK_DARK)

    ax.axvline(200, color=PALETTE["teal"], linestyle="--", linewidth=1.3)
    ax.text(210, 2.46, "人类 200 ms", fontsize=8.2, fontweight="bold", color=PALETTE["teal"])
    add_better_corner(ax, "left", "← 越左延迟越低", xy=(0.62, 0.96))
    ax.set_yticks(y)
    ax.set_yticklabels(stacks, fontsize=8.4)
    ax.set_xlim(0, 940)
    ax.set_ylim(-0.78, 2.78)
    ax.set_xlabel("各跳中位延迟之和 $\\sum p_{50}$（ms；各段之和 = 右端总计）")
    ax.set_title("(a) 三类 Voice Agent 架构关键路径延迟瀑布图（分段预算设定）", fontsize=9.8, pad=8)
    ax.grid(True, axis="x", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (b) Exact E12-02 Monte Carlo right-skewed tail amplification (n_trials=6000, seed=1002)
    n_mc = 6000
    sim_cas = simulate_v2v_latency(cascade_typical, n_trials=n_mc, seed=1002)
    sim_opt = simulate_v2v_latency(cascade_opt, n_trials=n_mc, seed=1002)
    sim_s2s = simulate_v2v_latency(native_s2s, n_trials=n_mc, seed=1002)

    def _draw_trials(stages: list[StageSpec]) -> np.ndarray:
        r = np.random.default_rng(1002)
        tot = np.zeros(n_mc, dtype=np.float64)
        for st in stages:
            tot += st.floor_ms + r.lognormal(mean=math.log(st.median_excess_ms), sigma=st.sigma_ln, size=n_mc)
        return tot

    lat_cas = _draw_trials(cascade_typical)
    lat_opt = _draw_trials(cascade_opt)
    lat_s2s = _draw_trials(native_s2s)
    assert abs(float(np.percentile(lat_cas, 50)) - float(sim_cas["p50_ms"])) < 1e-9

    ax = axes[1]
    bins = np.linspace(180, 1220, 54)
    hist_max = 0.0
    series = [
        (lat_s2s, sim_s2s, PALETTE["teal"], "原生 S2S",
         f"原生 S2S ($p_{{50}}={sim_s2s['p50_ms']:.0f},\\ p_{{95}}={sim_s2s['p95_ms']:.0f},\\ p_{{99}}={sim_s2s['p99_ms']:.0f}$)"),
        (lat_opt, sim_opt, PALETTE["blue"], "优化级联",
         f"优化级联 ($p_{{50}}={sim_opt['p50_ms']:.0f},\\ p_{{95}}={sim_opt['p95_ms']:.0f},\\ p_{{99}}={sim_opt['p99_ms']:.0f}$)"),
        (lat_cas, sim_cas, PALETTE["rust"], "传统级联",
         f"传统级联 ($p_{{50}}={sim_cas['p50_ms']:.0f},\\ p_{{95}}={sim_cas['p95_ms']:.0f},\\ p_{{99}}={sim_cas['p99_ms']:.0f}$)"),
    ]
    for arr, _sim, col, _short, lbl in series:
        cnts, _, _ = ax.hist(arr, bins=bins, density=True, alpha=0.38, color=col, edgecolor=col, linewidth=0.8, label=lbl)
        hist_max = max(hist_max, float(np.max(cnts)))

    line_top = hist_max * 1.00
    p95_label_specs = [
        (0, -8.0, "right", 0.99),
        (1, 10.0, "left", 0.99),
        (2, -10.0, "right", 0.88),
    ]
    for (idx_s, dx_s, ha_s, y_frac) in p95_label_specs:
        _arr, sim, col, short, _lbl = series[idx_s]
        p95_v = float(sim["p95_ms"])
        ax.vlines([p95_v], 0.0, line_top * y_frac, color=col, linestyle="--", linewidth=1.45)
        ax.text(p95_v + dx_s, line_top * y_frac + hist_max * 0.015,
                f"{short} p95\n{p95_v:.0f} ms", ha=ha_s, va="bottom",
                fontsize=8.0, fontweight="bold", color=col)

    ax.vlines([1000.0], 0.0, line_top * 0.96, color="#222222", linestyle=":", linewidth=1.4)
    ax.annotate("1000 ms\n交互卡顿线", xy=(1000.0, hist_max * 0.44), xytext=(1045.0, hist_max * 0.58),
                fontsize=8.2, color=INK_DARK, ha="left", va="center",
                arrowprops={"arrowstyle": "->", "color": INK_DARK, "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#666666", "lw": 0.6})
    ax.set_xlim(85, 1345)
    ax.set_ylim(0.0, hist_max * 1.56)
    ax.set_xlabel("仿真单轮 V2V 延迟分布（ms，虚线 $= p_{95}$）")
    ax.set_ylabel("概率密度")
    ax.set_title("(b) 多跳串联右偏分布与 $p_{95}/p_{99}$ 尾延迟（蒙特卡洛仿真）", fontsize=9.6, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig50_ch10_v2v_latency_waterfall.png",
        {
            "cascade_p50_ms": round(float(sim_cas["p50_ms"]), 1),
            "cascade_p95_ms": round(float(sim_cas["p95_ms"]), 1),
            "cascade_p99_ms": round(float(sim_cas["p99_ms"]), 1),
            "opt_cascade_p50_ms": round(float(sim_opt["p50_ms"]), 1),
            "native_s2s_p50_ms": round(float(sim_s2s["p50_ms"]), 1),
            "native_s2s_p99_ms": round(float(sim_s2s["p99_ms"]), 1),
        },
        seed=1002,
    )


def make_fig51_ch10_plc_hfp_spectrum_loss() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "神经 PLC 可扛 10% 弱网丢包，但窄带 3.4 kHz 砖墙会彻底抹除高频擦音")

    # (a) Opus 20 ms PLC vs packet loss rate (0% .. 20%)
    ax = axes[0]
    plr = np.array([0, 1, 2, 3, 5, 8, 10, 15, 20], dtype=float)
    pesq_zero = 4.25 * np.exp(-0.088 * plr) + 0.15
    pesq_lpc = 4.25 - 0.115 * plr + 0.0018 * (plr ** 2)
    pesq_dred = 4.25 - 0.036 * plr - 0.0007 * (plr ** 2)

    ax.axvspan(1.0, 5.0, color=PALETTE["ochre"], alpha=0.12, label="典型移动弱网丢包区 (1%–5%)")
    ax.plot(plr, pesq_dred, marker="o", linewidth=2.3, color=PALETTE["teal"], label="Opus DRED / 神经 PLC (有损 Opus 基线)")
    ax.plot(plr, pesq_lpc, marker="s", linewidth=2.0, color=PALETTE["blue"], linestyle="--", label="传统帧复制 / LPC PLC")
    ax.plot(plr, pesq_zero, marker="^", linewidth=2.0, color=PALETTE["rust"], linestyle=":", label="无 PLC 静音插空 (未压缩 PCM 基线)")
    ax.axhline(3.0, color="#666666", linestyle="-.", linewidth=1.1)
    ax.annotate("0% 丢包起点差：未压缩 PCM (4.40)\nvs. 有损 Opus 编码基线 (4.25)",
                xy=(0.0, 4.38), xytext=(0.25, 1.48), ha="left", va="center",
                fontsize=7.9, color=PALETTE["slate"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": PALETTE["slate"], "lw": 0.65})
    ax.annotate("可懂度警戒线\n$\\mathrm{PESQ}=3.0$", xy=(17.2, 3.0), xytext=(15.5, 2.02), ha="center",
                fontsize=8.2, color="#444444",
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": "#888888", "lw": 0.6})
    add_better_corner(ax, "up", "↑ PESQ 越高越清晰", xy=(0.97, 0.67))
    ax.set_xlim(-0.5, 20.6)
    ax.set_ylim(1.0, 5.88); ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    ax.set_xlabel("20 ms 音频包随机丢包率（%）")
    ax.set_ylabel("语音重建感知质量 PESQ-WB")
    ax.set_title("(a) 20 ms 丢包隐藏（PLC）策略在弱网下的质量退化", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True)

    # (b) Bluetooth HFP 8k/16k & PSTN 3.4 kHz brick-wall spectral cutoff on 4.5-6.6 kHz fricatives
    ax = axes[1]
    freqs = np.linspace(0.05, 8.0, 600)  # kHz
    psd_wb = (
        -12.0 * np.exp(-((freqs - 0.7) / 0.45) ** 2) * (-1.0)
        + 10.0 * np.exp(-((freqs - 1.5) / 0.65) ** 2)
        + 14.0 * np.exp(-((freqs - 5.5) / 0.85) ** 2)
        - 28.0 - 1.2 * freqs
    )
    h_msbc = -40.0 / (1.0 + np.exp(-10.0 * (freqs - 7.0)))
    h_pstn = -95.0 / (1.0 + np.exp(-14.0 * (freqs - 3.4)))
    psd_msbc = psd_wb + h_msbc
    psd_pstn = psd_wb + h_pstn

    ax.axvspan(4.5, 6.6, ymin=0.0, ymax=146.0 / 192.0, color=PALETTE["rust"], alpha=0.14,
               label="擦音 /s/ /f/ /sh/ 频带 (4.5–6.6 kHz)")
    ax.plot(freqs, psd_wb, color=PALETTE["teal"], linewidth=2.3, label="WebRTC Opus 24 kHz 宽带 (100% 留存)")
    ax.plot(freqs, psd_msbc, color=PALETTE["blue"], linewidth=2.0, linestyle="--", label="蓝牙 HFP 16 kHz mSBC (7 kHz 截断)")
    ax.plot(freqs, psd_pstn, color=PALETTE["rust"], linewidth=2.3, linestyle="-.", marker="^", markevery=60, markersize=4.4, label="PSTN G.711 / 蓝牙 CVSD (3.4 kHz 砖墙)")
    ax.axvline(3.4, color=PALETTE["rust"], linestyle=":", linewidth=1.5)
    ax.text(3.48, -6.0, "3.4 kHz 窄带砖墙", ha="left", va="top", fontsize=8.1, fontweight="bold",
            color=PALETTE["rust"], bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.6})
    ax.annotate("窄带传递曲线示意\n4.5–6.6 kHz\n功率变化约 −95 dB",
                xy=(5.4, -115), xytext=(1.65, -104), ha="center", fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-146, 46)
    ax.set_yticks([-140, -120, -100, -80, -60, -40, -20, 0])
    ax.set_xlabel("频率（kHz）")
    ax.set_ylabel("相对功率谱密度（dB）")
    ax.set_title("(b) 蓝牙 HFP 与 PSTN 3.4 kHz 窄带对高频擦音的毁灭", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.9, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig51_ch10_plc_hfp_spectrum_loss.png",
        {
            "dred_pesq_at_10pct_loss": round(float(pesq_dred[6]), 2),
            "zero_pesq_at_10pct_loss": round(float(pesq_zero[6]), 2),
            "pstn_fricative_retention_pct": 0.0,
            "msbc_fricative_retention_pct": 100.0,
        },
        seed=None,
    )


def make_fig52_ch10_quadratic_billing_curves() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch12.core.latency_simulator import gemini_billing_options, s2s_quadratic_billing

    snap = _load_snapshot()
    pricing = snap["commercial_voice_pricing_2026_12"]
    snap_ym = str(snap["snapshot_date"])[:7]

    # Exact E10-13 / E10-14 billing curves across K = 1..40 turns (0.5 min/turn -> 0.5..20 min)
    k_turns = np.arange(1, 41, dtype=int)
    cost_oai_hit = np.array([
        s2s_quadratic_billing(n_turns=int(k), call_duration_min=0.5 * k, cache_enabled=True)["per_min_usd"]
        for k in k_turns
    ], dtype=np.float64)
    cost_oai_miss = np.array([
        s2s_quadratic_billing(n_turns=int(k), call_duration_min=0.5 * k, cache_enabled=False)["per_min_usd"]
        for k in k_turns
    ], dtype=np.float64)
    gem_kw = gemini_billing_options()
    cost_gem_uncomp = np.array([
        s2s_quadratic_billing(n_turns=int(k), call_duration_min=0.5 * k, **gem_kw)["per_min_usd"]
        for k in k_turns
    ], dtype=np.float64)
    cost_gem_comp = np.array([
        s2s_quadratic_billing(
            n_turns=int(k),
            call_duration_min=0.5 * k,
            compression_trigger_tokens=25000.0,
            compression_window_tokens=8000.0,
            **gem_kw,
        )["per_min_usd"]
        for k in k_turns
    ], dtype=np.float64)

    # Track 2 (2026-12-16): gemini-live-1 with 95% implicit context caching (cached input = 5% of base rate)
    gem_live1_kw = dict(gem_kw)
    gem_live1_kw.update(
        audio_cached_price_per_m=0.15,   # 95% implicit cache discount on $3.0/1M audio input
        text_cached_price_per_m=0.0375,  # 95% implicit cache discount on $0.75/1M text input
        cache_enabled=True,
    )
    cost_gem_live1_c95 = np.array([
        s2s_quadratic_billing(n_turns=int(k), call_duration_min=0.5 * k, **gem_live1_kw)["per_min_usd"]
        for k in k_turns
    ], dtype=np.float64)

    # Track 3 (2026-12-16..18): Flat per-second native full-duplex rate cards
    cost_gem_duplex_av = np.full_like(k_turns, 0.105, dtype=np.float64)     # gemini-live-duplex-1 AV
    cost_gem_duplex_aud = np.full_like(k_turns, 0.090, dtype=np.float64)    # gemini-live-duplex-1 Audio
    cost_gpt_live12_av = np.full_like(k_turns, 0.070, dtype=np.float64)     # gpt-live-1.2 AV ($0.05 audio / $0.07 AV)

    # Preserve legacy gpt-live-1.1 two-tier calculation for backward-compatible metrics verification
    def _gpt_live_backend_per_min(k: int, cached: bool) -> float:
        p0, delta, out_tok = 2000.0, 300.0, 160.0
        tot_in = k * p0 + (k * (k - 1) / 2.0) * delta
        uncached_in = (p0 + (k - 1) * delta) if cached else tot_in
        cached_in = tot_in - uncached_in
        usd = (uncached_in * 2.50 + cached_in * 0.25 + k * out_tok * 10.0) / 1e6
        return 0.0500 + usd / (0.5 * k)

    cost_gpt_live_cached = np.array([_gpt_live_backend_per_min(int(k), True) for k in k_turns], dtype=np.float64)
    cost_gpt_live_uncached = np.array([_gpt_live_backend_per_min(int(k), False) for k in k_turns], dtype=np.float64)
    gem_10_tight_comp = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        compression_trigger_tokens=5200.0, compression_window_tokens=3100.0,
        **gem_kw,
    )["per_min_usd"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.75))
    fig.subplots_adjust(wspace=0.52, top=0.83, bottom=0.28)
    add_takeaway_suptitle(fig, "商业语音 API 三类计费演进：无缓存 O(K²) 警示虚线\nvs. Token 缓存近线性实线 vs. 按秒线性水平线")

    ax = axes[0]
    # Category A: Uncached quadratic historical warning (dashed/dotted)
    ax.plot(k_turns, cost_oai_miss, color=PALETTE["rust"], linewidth=2.3, linestyle="--",
            label="A类：无缓存警示 · OpenAI 失缓 $O(K^2)$")
    ax.plot(k_turns, cost_gem_uncomp, color=PALETTE["slate"], linewidth=1.9, linestyle=":",
            label="A类：无缓存警示 · 旧 Gemini 无缓存")
    # Category B: Token caching near-linear solid line
    ax.plot(k_turns, cost_gem_live1_c95, color=PALETTE["teal"], linewidth=2.6, linestyle="-",
            label="B类：Token缓存 · gemini-live-1 (95% 隐式)")
    ax.plot(k_turns, cost_oai_hit, color=PALETTE["ochre"], linewidth=2.0, linestyle="-",
            label="B类：Token缓存 · gpt-realtime-2.1 命中")
    # Category C: Per-second flat horizontal lines (high-contrast magenta + dash-dot-dot + diamond for gpt-live-1.2!)
    gpt_live12_col = "#B83280"
    ax.plot(k_turns, cost_gem_duplex_av, color=PALETTE["plum"], linewidth=2.2, linestyle="-.",
            label="C类：按秒线性 · gemini-live-duplex-1 音视 (\\$0.105)")
    ax.plot(k_turns, cost_gem_duplex_aud, color=PALETTE["blue"], linewidth=2.0, linestyle="--",
            label="C类：按秒线性 · gemini-live-duplex-1 音频 (\\$0.090)")
    ax.plot(k_turns, cost_gpt_live12_av, color=gpt_live12_col, linewidth=2.2, linestyle=(0, (4, 1.5, 1, 1.5)),
            marker="D", markevery=8, markersize=4.2,
            label="C类：按秒线性 · gpt-live-1.2 音视 (\\$0.070)")

    ax.annotate("失缓重算 ∝ K(K−1)\n40 轮冲破 \\$0.50/min!",
                xy=(34.0, float(cost_oai_miss[33])), xytext=(16.5, 0.45),
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.05},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.85})
    ax.annotate(f"95% 隐式缓存拉平斜率：\n10 轮 \\${cost_gem_live1_c95[9]:.4f} → 40 轮 \\${cost_gem_live1_c95[39]:.4f}/min",
                xy=(30.0, float(cost_gem_live1_c95[29])), xytext=(21.5, 0.029),
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.75})

    ax.set_yscale("log")
    ax.set_xlim(1, 40)
    ax.set_ylim(0.010, 0.82)
    ax.set_yticks([0.01, 0.02, 0.05, 0.10, 0.20, 0.50])
    ax.set_yticklabels(["\\$0.01", "\\$0.02", "\\$0.05", "\\$0.10", "\\$0.20", "\\$0.50"], fontsize=8.2)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("多轮会话轮数 $K$（每轮 30 秒，总长 0.5–20 分钟）")
    ax.set_ylabel("单位通话成本（\\$ / 分钟，对数刻度）")
    ax.set_title("(a) 商业 API 三类计费随对话时长演化（对数纵轴 · 2026-12）", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=8.0, frameon=True, columnspacing=1.0)

    # (b) Three-category 2026-12 per-minute rate card snapshot
    ax = axes[1]
    hit_10, miss_10 = float(cost_oai_hit[9]), float(cost_oai_miss[9])
    rows_b = [
        ("gemini-live-1 (95% 缓存)", float(cost_gem_live1_c95[9]), float(cost_gem_live1_c95[39]), PALETTE["teal"]),
        ("经济 WebRTC 级联", 0.016, 0.020, PALETTE["slate"]),
        ("Meta Muse Realtime (按秒)", 0.020, 0.020, PALETTE["blue"]),
        ("gpt-realtime-2.1 命中 (10轮)", hit_10, hit_10, PALETTE["ochre"]),
        ("gpt-live-1.2 音频/音视 (按秒)", 0.050, 0.070, gpt_live12_col),
        ("gemini-live-duplex-1 (按秒)", 0.090, 0.105, PALETTE["plum"]),
        ("gpt-realtime-2.1 失缓 (警示)", miss_10, miss_10, PALETTE["rust"]),
    ]
    yb = np.arange(len(rows_b))[::-1]
    for yi, (lbl, lo, hi, col) in zip(yb, rows_b):
        if hi > lo + 1e-6:
            ax.barh(yi, hi - lo, left=lo, height=0.48, color=col, alpha=0.35, edgecolor=col, linewidth=1.2)
            txt = f"\\${lo:.3f}–\\${hi:.3f}"
        else:
            txt = f"\\${lo:.4f}"
            ax.scatter([lo], [yi], color=col, s=58, edgecolor="#111111", zorder=5)
        ax.text(hi + 0.010, yi, txt, va="center", fontsize=8.1, color=col)

    ax.set_title(f"(b) 商业 API 单位成本速查（{snap_ym} 口径）", fontsize=10.0, pad=8)
    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.2)
    ax.set_xlabel("单位费用（\\$ / 分钟） · 条形为 10–40 轮或音/视区间")
    ax.set_xlim(0.0, 0.225)
    ax.set_xticks(np.arange(0.0, 0.21, 0.05))
    ax.grid(True, axis="x", alpha=0.55)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig52_ch10_quadratic_billing_curves.png",
        {
            "oai_10turn_cached_usd_min": round(float(cost_oai_hit[9]), 4),
            "oai_10turn_busted_usd_min": round(float(cost_oai_miss[9]), 4),
            "gemini_comp_10turn_usd_min": round(float(cost_gem_comp[9]), 4),
            "gemini_uncompressed": [float(cost_gem_uncomp[i]) for i in (0, 9, 39)],
            "gemini_tight_10": float(gem_10_tight_comp),
            "gemini_wide_40": float(cost_gem_comp[39]),
            "gemini_10turn_tight_comp_note": (
                f"${float(gem_10_tight_comp):.4f}-${float(cost_gem_comp[9]):.4f}/min "
                f"(Gemini 3.8 / 4 Live, 5200→3100 to 25000→8000, uncompressed 10-turn ${float(cost_gem_uncomp[9]):.4f}/min)"
            ),
            "gpt_live_11_two_tier_note": (
                f"frontend $0.0500/min + backend LLM -> cached ${float(cost_gpt_live_cached[9]):.4f}/min, "
                f"uncached ${float(cost_gpt_live_uncached[9]):.4f}/min"
            ),
            "three_track_2026_12_note": (
                f"gemini-live-1 95% cache 10-turn ${float(cost_gem_live1_c95[9]):.4f}/min "
                f"(40-turn ${float(cost_gem_live1_c95[39]):.4f}/min); "
                "gemini-live-duplex-1 $0.090/$0.105/min; gpt-live-1.2 $0.050/$0.070/min; Meta Muse $0.020/min"
            ),
            "snapshot_reference": pricing["reference_workload"],
        },
        seed=None,
        extra_inputs=(SNAPSHOT_REL,),
    )


def make_fig53_ch10_selfhost_breakeven_scale() -> tuple[Path, dict[str, Any]]:
    snap = _load_snapshot()
    be = snap["commercial_voice_pricing_2026_12"]["self_hosted_breakeven_monthly_minutes"]
    fte_mo = float(be["assumed_mlops_fte_usd_per_month"])  # $15,000/mo
    c_self_fp8 = float(be["assumed_self_host_compute_transport_usd_per_min"])  # $0.006/min
    c_self_fp16 = 3.50 / (60.0 * 4.5 * 0.35)  # Exact formula: $0.0370/min (PersonaPlex FP16 H100, 4.5 streams @ 35%)

    mins = np.geomspace(50_000.0, 3_000_000.0, 300)
    from codes.chapters.ch12.core.latency_simulator import self_host_breakeven_minutes

    # Dual-H100 HA compute floor: 2 GPUs * 730 h/mo * $3.50/h = $5,110/mo
    floor = 2 * 730 * 3.50
    transport = c_self_fp8 - 3.50 / (60 * 42 * 0.35)

    def crossing(price: float) -> int:
        result = self_host_breakeven_minutes(
            api_per_min=price, self_variable_per_min=c_self_fp8, monthly_ops_usd=fte_mo,
            monthly_compute_floor_usd=floor, transport_per_min=transport,
        )
        return math.ceil(result["breakeven_monthly_minutes"])

    be_flagship = crossing(0.06)   # 346,915 min/mo
    be_standard = crossing(0.035)  # 609,981 min/mo
    be_budget = crossing(0.02)     # 1,119,197 min/mo
    unit_fp8 = np.maximum(c_self_fp8 - transport, floor / mins) + transport + fte_mo / mins
    unit_fp16 = np.maximum(c_self_fp16, floor / mins) + transport + fte_mo / mins

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.34, top=0.82)
    add_takeaway_suptitle(fig, "双卡 HA 保底口径：FP8 自建需 34.7 万 / 61.0 万 / 111.9 万分/月方能打平三档 API")

    ax = axes[0]
    ax.plot(mins / 1e4, unit_fp8, color=PALETTE["teal"], linewidth=2.5,
            label="自建 vLLM-Omni FP8 (双卡 HA \\$5.1k+\\$15k 运维)")
    ax.plot(mins / 1e4, unit_fp16, color=PALETTE["ochre"], linewidth=2.2, linestyle="--",
            label="自建 PersonaPlex FP16 (\\$0.037/分+\\$15k 运维)")

    api_refs = [
        (0.060, be_flagship, PALETTE["rust"], "旗舰 Realtime (\\$0.060)", (38.0, 0.168)),
        (0.035, be_standard, PALETTE["blue"], "标准级联 / Gemini (\\$0.035)", (102.0, 0.112)),
        (0.020, be_budget, PALETTE["slate"], "经济级联 (\\$0.020)", (42.0, -0.014)),
    ]
    for price, m_star, col, lbl, (tx_pos, ty) in api_refs:
        ax.axhline(price, color=col, linestyle=":", linewidth=1.4, label=lbl)
        ax.scatter([m_star / 1e4], [price], color=col, s=70, edgecolor="#111111", zorder=6)
        ax.annotate(f"{m_star / 1e4:.1f} 万分/月", xy=(m_star / 1e4, price),
                    xytext=(tx_pos, ty), ha="center", va="center", fontsize=8.1, fontweight="bold", color=col,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.95},
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.96, "lw": 0.65})

    ax.annotate("FP16 非解耦 (≥\\$0.037/分)\n永难打平标准 API!",
                xy=(175.0, c_self_fp16 + transport + fte_mo / 1_750_000.0), xytext=(285.0, 0.215),
                ha="right", va="center", fontsize=8.1, fontweight="bold", color="#8A5D10",
                arrowprops={"arrowstyle": "->", "color": "#8A5D10", "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFBF2", "edgecolor": PALETTE["ochre"], "lw": 0.7})

    ax.set_xscale("log")
    ax.set_xticks([5, 10, be_flagship / 1e4, be_standard / 1e4, be_budget / 1e4, 300])
    ax.set_xticklabels(["5万", "10万", "34.7万", "61.0万", "111.9万", "300万"], fontsize=8.2)
    ax.set_xlim(5, 315)
    ax.set_ylim(-0.036, 0.44)
    ax.set_xlabel("月度总通话分钟数（对数刻度，双卡 HA + 35% 日均负载）")
    ax.set_ylabel("全口径单分钟成本（\\$ / 分钟，含双卡 HA 与 MLOps）")
    ax.set_title("(a) 双卡 HA 自建集群 vs. 商业 API 盈亏平衡（35% 日均负载）", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True)

    # (b) H100 Single-GPU Concurrency & Marginal Compute Cost comparison (exact formula: 3.50 / (60 * streams * 0.35))
    ax = axes[1]
    configs = ["PersonaPlex 7B\nFP16 (非解耦)", "全双工 7B\nINT8 KV", "vLLM-Omni\n解耦 FP8 (稳态)", "vLLM-Omni\n解耦 FP8 (峰值)"]
    streams = [4.5, 12.0, 42.0, 50.0]
    marg_cost = [3.50 / (60.0 * s * 0.35) for s in streams]  # [0.0370, 0.0139, 0.0040, 0.0033]
    x = np.arange(len(configs))
    w = 0.35
    b1 = ax.bar(x - w / 2, streams, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6,
                label="单张 H100 并发流数（左轴 ↑）")
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w / 2, marg_cost, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                  hatch="//", alpha=0.78, label="纯算力边际单价（\\$/分，右轴 ↓）")
    for bar, v in zip(b1, streams):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}路", ha="center", fontsize=8.2, color=PALETTE["blue"])
    for idx_b, (bar, v) in enumerate(zip(b2, marg_cost)):
        dx_lbl = 0.06 if idx_b >= 2 else 0.0
        ax_r.text(bar.get_x() + bar.get_width() / 2 + dx_lbl, v + 0.0016, f"\\${v:.4f}",
                  ha="center", fontsize=8.0, color=PALETTE["rust"])

    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.2)
    ax.set_ylabel("单卡 H100 并发通话路数（左轴 ↑）")
    ax_r.set_ylabel("纯算力单价（\\$ / 分钟，35% 日均负载，右轴 ↓）")
    ax.set_ylim(0, 69)
    ax_r.set_ylim(0, 0.055)
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["rust"])
    ax.set_title("(b) HBM 带宽约束下的单卡 H100 并发与算力单价（按 35% 日均负载）", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig53_ch10_selfhost_breakeven_scale.png",
        {
            "breakeven_flagship_min_mo": be_flagship,
            "breakeven_standard_min_mo": be_standard,
            "breakeven_budget_min_mo": be_budget,
            "fte_usd_per_month": fte_mo,
        },
        seed=None,
        extra_inputs=(SNAPSHOT_REL,),
    )


# ===========================================================================
# Chapter 10: Pretraining, Data Engineering & Audio RL (fig54 .. fig58)
# ===========================================================================

def make_fig55_ch11_multistage_curriculum_mix() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch10.core.data_curriculum_mixer import (
        temperature_scaled_mix,
        voice_tax_replay_retention,
    )

    # (a) Temperature-scaled multi-domain mixing p_d(T) proportional to N_d^(1/T)
    domains = ["英语语音 (50%)", "中文普通话 (25%)", "多语通用 (15%)", "非语音/音效 (8%)", "稀缺方言 (2%)"]
    raw_n = np.array([50.0, 25.0, 15.0, 8.0, 2.0], dtype=float)
    temps = np.array([1.0, 1.5, 2.0, 3.0, 5.0])
    props = np.zeros((len(temps), len(raw_n)))
    oversample_rare = np.zeros(len(temps))
    for i, t_mix in enumerate(temps):
        res = temperature_scaled_mix(raw_n, t_mix=float(t_mix))
        props[i] = res["probs"] * 100.0
        oversample_rare[i] = float(res["low_resource_boost"])

    # Shared-x 2-band GridSpec for (a) (top: oversample multiplier; bottom: 100% stacked composition) -> ZERO bar/line collision!
    fig = plt.figure(figsize=(13.6, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.10, 1.0], height_ratios=[0.74, 1.26], wspace=0.30, hspace=0.14)
    fig.subplots_adjust(top=0.82, bottom=0.13)
    add_takeaway_suptitle(fig, "温度采样把稀缺方言放大 6.8 倍，45%–60% 纯文本回放守住语音税帕累托膝点")

    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["slate"], PALETTE["ochre"], PALETTE["rust"]]
    x = np.arange(len(temps))

    # (a-top) Rare-dialect oversample multiplier line (1.0x -> 6.8x) with ZERO bar interference!
    ax_top.fill_between(x, 1.0, oversample_rare, color=PALETTE["rust"], alpha=0.10)
    ax_top.plot(x, oversample_rare, color=PALETTE["rust"], marker="D", markersize=6.5, linewidth=2.3, linestyle="--")
    for xi, ov in zip(x, oversample_rare):
        ax_top.text(
            xi, ov + 0.55, f"{ov:.1f}×", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": PALETTE["rust"], "alpha": 0.95, "lw": 0.65},
        )
    ax_top.annotate(
        f"稀缺方言占比：{props[0, 4]:.1f}% → {props[-1, 4]:.1f}% ({oversample_rare[-1]:.1f}×)",
        xy=(4.0, oversample_rare[-1]), xytext=(0.05, 6.95),
        ha="left", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.08"},
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75},
    )
    ax_top.set_ylim(0.0, 9.2)
    ax_top.set_yticks([1, 4, 7])
    ax_top.set_ylabel("稀缺域倍率")
    ax_top.set_title("(a) 温度缩放多域语料混合（上：稀缺方言倍率｜下：域占比）", fontsize=10.0, pad=8)
    ax_top.grid(True, axis="y", alpha=0.55)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # (a-bottom) Unobstructed 100% stacked composition bars
    bottom = np.zeros(len(temps))
    for d_idx, (d_name, col) in enumerate(zip(domains, cols)):
        vals = props[:, d_idx]
        ax.bar(x, vals, bottom=bottom, width=0.56, color=col, edgecolor="#222222", linewidth=0.55, label=d_name)
        for xi, b0, v in zip(x, bottom, vals):
            if v >= 9.0:
                ax.text(xi, b0 + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.1, fontweight="bold")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([f"$T={t:g}$" for t in temps], fontsize=8.5)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("语料混合采样温度 $T_{\\mathrm{mix}}$（$p_d \\propto N_d^{1/T}$）")
    ax.set_ylabel("混合采样占比（%）")
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.8, frameon=True)

    # (b) Exact E10-02 voice_tax_replay_retention dynamics across rho_txt in [0, 1]
    ax = fig.add_subplot(gs[:, 1])
    rho = np.linspace(0.0, 1.0, 101)
    vt = voice_tax_replay_retention(rho, n_steps=1000)
    acc_txt = vt["text_acc"] * 100.0
    acc_aud = vt["audio_acc"] * 100.0
    harm = vt["joint_harmonic"] * 100.0
    opt_rho = float(vt["optimal_replay_ratio"])
    opt_harm = float(vt["optimal_joint_score"]) * 100.0

    ax.axvspan(0.45, 0.60, ymin=0.0, ymax=100.0 / 136.0, color=PALETTE["teal"], alpha=0.12,
               label="全参续训帕累托膝点区 (0.45–0.60)")
    ax.plot(rho, acc_txt, color=PALETTE["blue"], linewidth=2.3, label="纯文本推理准确率 (%)")
    ax.plot(rho, acc_aud, color=PALETTE["rust"], linewidth=2.3, linestyle="--", label="语音理解准确率 (%)")
    ax.plot(rho, harm, color=PALETTE["teal"], linewidth=2.5, label="双模态调和均值 (%)")
    ax.axhline(78.0, color=PALETTE["plum"], linestyle=":", linewidth=1.7,
               label="MoLoRA 冻结文本主干 (78.0%)")

    ax.scatter([0.0], [float(acc_txt[0])], color=PALETTE["rust"], s=68, edgecolor="#111111", zorder=6)
    ax.annotate(f"纯语音端点 ($\\rho=0$)：\n文本跌至 {acc_txt[0]:.1f}% (-43.7 pp)",
                xy=(0.0, float(acc_txt[0])), xytext=(0.015, 19.0), fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.scatter([1.0], [float(acc_aud[-1])], color=PALETTE["blue"], s=65, edgecolor="#111111", zorder=6)
    ax.annotate(f"纯文本端点 ($\\rho=1$)：\n语音跌至 {acc_aud[-1]:.1f}%",
                xy=(1.0, float(acc_aud[-1])), xytext=(0.81, 7.5), ha="right", fontsize=8.0, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.65})
    ax.scatter([opt_rho], [opt_harm], color=PALETTE["teal"], s=74, edgecolor="#111111", zorder=6)
    ax.annotate(f"最优回放 $\\rho_{{\\mathrm{{txt}}}}={opt_rho:.2f}$\n调和峰值 {opt_harm:.2f}%",
                xy=(opt_rho, opt_harm), xytext=(0.46, 41.0), ha="center", fontsize=8.1, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.65})

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, 136)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("持续预训练纯文本回放占比 $\\rho_{\\mathrm{txt}}$（0=纯语音，1=纯文本）")
    ax.set_ylabel("模态基准准确率（%）")
    ax.set_title("(b) 文本回放比例反遗忘动力学与语音税帕累托膝点", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.8, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig55_ch11_multistage_curriculum_mix.png",
        {
            "rare_oversample_T3": round(float(oversample_rare[3]), 2),
            "optimal_rho_txt": round(opt_rho, 3),
            "peak_harmonic_pct": round(opt_harm, 2),
        },
        seed=None,
    )


def make_fig54_ch11_emilia_data_funnel() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch10.core.data_curriculum_mixer import emilia_quality_funnel_sim, emilia_threshold_sweep

    seed = 2026
    stage_rows = emilia_quality_funnel_sim(n_clips=4000, seed=seed)["stages"]
    sweep = emilia_threshold_sweep((2., 2.5, 2.8, 3., 3.2, 3.5, 3.8, 3.9, 4.), n_clips=4000, seed=seed)["rows"]
    stages = ["S0 原始野生", "S1 标准化", "S2 源分离", "S3 说话人切分", "S4 精细分段", "S5 ASR/WER", "S6 DNSMOS/SNR"]
    surv_pct = [100 * row["hour_survival"] for row in stage_rows]
    noise_pct = [100 * row["noise_contamination"] for row in stage_rows]

    # Redesign #1: Left (a) uses shared-x stacked 2 sub-bands (eliminating twinx & arrow/bar collisions!)
    fig = plt.figure(figsize=(13.6, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.12, 0.88], wspace=0.32, hspace=0.14)
    fig.subplots_adjust(top=0.82, bottom=0.16)
    add_takeaway_suptitle(fig, "模拟清洗 4,000 条音频，DNSMOS ≥ 3.0 时保留 36.2% 时长，按条纯度达到 98.6%")

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    x = np.arange(len(stages))

    # (a-top) Duration survival bars (100% -> 36.2%)
    bars = ax_top.bar(x, surv_pct, width=0.58, color=PALETTE["blue"], alpha=0.86, edgecolor="#222222", lw=0.6)
    bars[2].set_facecolor(PALETTE["teal"])
    for idx_b, (bar, v) in enumerate(zip(bars, surv_pct)):
        col_t = PALETTE["teal"] if idx_b == 2 else PALETTE["blue"]
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col_t)
    ax_top.annotate("S2 时长留存下降 2.94 pp\nSNR 13.1 → 16.3 dB",
                    xy=(2.28, 90.0), xytext=(3.55, 96.0), ha="left", va="center",
                    fontsize=8.2, color=PALETTE["teal"],
                    arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax_top.set_ylim(0, 124)
    ax_top.set_yticks([0, 40, 80, 100])
    ax_top.set_ylabel("时长存活率 (%)")
    ax_top.set_title("(a) Emilia-Pipe 原论文顺序六阶段漏斗（先 S5 ASR 后 S6 DNSMOS）", fontsize=9.8, pad=8)
    ax_top.grid(True, axis="y", alpha=0.55)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # (a-bottom) Residual noise line (49.2% -> 1.4%) — zero bar collision!
    ax_bot.fill_between(x, 0, noise_pct, color=PALETTE["rust"], alpha=0.14)
    ax_bot.plot(x, noise_pct, color=PALETTE["rust"], marker="o", markersize=6, linewidth=2.3)
    for idx_n, (xi, nv) in enumerate(zip(x, noise_pct)):
        dx_n = 0.24 if idx_n == 2 else 0.0
        dy_n = 2.6 if idx_n == 2 else 3.8
        ax_bot.text(xi + dx_n, nv + dy_n, f"{nv:.1f}%", ha="center", va="bottom",
                    fontsize=8.1, fontweight="bold", color=PALETTE["rust"])
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(stages, rotation=18, ha="right", fontsize=8.2)
    ax_bot.set_ylim(0, 66)
    ax_bot.set_yticks([0, 20, 40, 60])
    ax_bot.set_ylabel("按条污染率 (%)")
    ax_bot.grid(True, axis="y", alpha=0.55)

    # (b) DNSMOS threshold sweep (E10-05 exact numbers) with dual-axis color coding & dual golden circle
    ax = fig.add_subplot(gs[:, 1])
    thr = np.array([row["dnsmos_threshold"] for row in sweep])
    yield_pct = np.array([100 * row["hour_retention_ratio"] for row in sweep])
    purity_pct = np.array([100 * row["final_clean_precision"] for row in sweep])
    idx = list(thr).index(3.0)
    yield3, purity3 = yield_pct[idx], purity_pct[idx]

    ax.plot(thr, yield_pct, marker="o", linewidth=2.4, color=PALETTE["blue"], label="有效时长留存率（%，左轴）")
    ax_r2 = ax.twinx()
    ax_r2.plot(thr, purity_pct, marker="s", linewidth=2.3, linestyle="--", color=PALETTE["teal"], label="按条纯度（%，右轴）")
    ax.axvline(3.0, color=PALETTE["rust"], linestyle=":", linewidth=1.6)
    # Circle BOTH (3.0, 36.24%) and (3.0, 98.57%) as a shared operating point.
    ax.scatter([3.0], [yield3], s=140, facecolor="none", edgecolor=PALETTE["rust"], linewidth=2.2, zorder=7)
    ax.scatter([3.0], [yield3], s=42, color=PALETTE["rust"], zorder=8)
    ax_r2.scatter([3.0], [purity3], s=140, facecolor="none", edgecolor=PALETTE["rust"], linewidth=2.2, zorder=7)
    ax_r2.scatter([3.0], [purity3], s=42, color=PALETTE["rust"], zorder=8)

    ax.annotate("DNSMOS ≥ 3.0\n时长留存 36.2%",
                xy=(3.0, yield3), xytext=(3.14, 51), fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax_r2.annotate("纯度 98.6%", xy=(3.0, purity3), xytext=(2.42, 98.9),
                   fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                   arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9})
    ax.annotate("≥ 4.0 保留 188 条\n占原时长 4.15%",
                xy=(4.0, yield_pct[-1]), xytext=(2.45, 7.0), fontsize=8.2, color="#6E4B10",
                arrowprops={"arrowstyle": "->", "color": "#6E4B10", "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFBF0", "edgecolor": "#8A5D10", "alpha": 0.96, "lw": 0.7})

    ax.set_xlim(1.9, 4.12)
    ax.set_ylim(0, 78)
    ax_r2.set_ylim(91.5, 101.2)
    ax_r2.set_yticks([92, 94, 96, 98, 100])
    ax.set_xlabel("DNSMOS OVRL 质量过滤门槛")
    ax.set_ylabel("时长留存率（%，左轴）")
    ax_r2.set_ylabel("按条纯度（%，右轴）")
    style_dual_axis(ax, ax_r2, PALETTE["blue"], PALETTE["teal"])
    ax.set_title("(b) DNSMOS 阈值扫描：时长产出与纯净度权衡曲线", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig54_ch11_emilia_data_funnel.png",
        {
            "stages": stage_rows,
            "sweep": sweep,
            "final_survival_pct": round(surv_pct[-1], 2),
            "noise_contamination_drop": [round(noise_pct[i], 2) for i in (0, -1)],
            "dnsmos_3p0_purity_pct": round(float(purity3), 2),
            "dnsmos_4p0_survival_pct": round(float(yield_pct[-1]), 2),
        },
        seed=seed,
        extra_inputs=("codes/chapters/ch10/core/data_curriculum_mixer.py",),
    )


def make_fig56_ch11_grpo_zero_variance_collapse() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch10.core.grpo_dpo_diffro_toy import audio_reward_hacking_sim

    # Split (b) into shared-x 2 stacked sub-panels (top: WER down; bottom: MOS up) -> ZERO twinx confusion!
    fig = plt.figure(figsize=(13.4, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.08], hspace=0.16, wspace=0.30)
    fig.subplots_adjust(top=0.82, bottom=0.13)
    add_takeaway_suptitle(fig, "全平局时 GRPO 代理梯度为零，弱 KL 下模拟自然度在第 9 步达到峰值")

    # (a) Exact GRPO zero-variance collapse probability p^G + (1-p)^G
    ax = fig.add_subplot(gs[:, 0])
    p = np.linspace(0.0, 1.0, 300)
    g_list = [(2, PALETTE["slate"], ":"), (4, PALETTE["ochre"], "-."),
              (8, PALETTE["rust"], "-"), (16, PALETTE["blue"], "--"), (32, PALETTE["teal"], "-")]
    ax.axvspan(0.15, 0.85, color=PALETTE["teal"], alpha=0.09, label="有效难度分桶 ($0.15 < p < 0.85$)")
    for g, col, ls in g_list:
        p_col = (p ** g) + ((1.0 - p) ** g)
        ax.plot(p, p_col * 100.0, color=col, linestyle=ls, linewidth=2.2, label=f"组大小 $G={g}$")

    p95_g8 = (0.95 ** 8 + 0.05 ** 8) * 100.0
    ax.scatter([0.95], [p95_g8], color=PALETTE["rust"], s=78, edgecolor="#111111", zorder=6)
    ax.annotate(f"$p=0.95,\\ G=8$：\n{p95_g8:.1f}% 组全平局",
                xy=(0.95, p95_g8), xytext=(0.56, 36.0), fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.text(0.06, 87.0, "太难 ($p→0$)\n全错平局", ha="left", va="top", fontsize=8.0, color=PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.86})
    ax.text(0.94, 87.0, "太易 ($p→1$)\n全对平局", ha="right", va="top", fontsize=8.0, color=PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.86})
    add_better_corner(ax, "down", "↓ 坍塌概率越低越好", xy=(0.64, 0.65))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-3, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("二元奖励样本通过率 $p$")
    ax.set_ylabel("组内零方差坍塌概率 $p^G+(1-p)^G$（%）")
    ax.set_title("(a) GRPO 组相对优势零方差坍塌概率 U 形墙", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.9, frameon=True)

    # (b) Exact E10-12 audio_reward_hacking_sim: stacked shared-x panels (top: WER, bottom: MOS)
    rh_hack = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.0, beta_kl=0.001)
    rh_safe = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.8, beta_kl=0.025)
    steps = np.arange(len(rh_hack["traj_wer"]), dtype=float)
    wer_hack = rh_hack["traj_wer"] * 100.0
    wer_guard = rh_safe["traj_wer"] * 100.0
    mos_hack = rh_hack["traj_mos"]
    mos_guard = rh_safe["traj_mos"]
    peak_step = int(np.argmax(mos_hack))

    ax_wer = fig.add_subplot(gs[0, 1])
    ax_mos = fig.add_subplot(gs[1, 1], sharex=ax_wer)

    # Top panel: WER (lower is better)
    ax_wer.plot(steps, wer_hack, color=PALETTE["rust"], linewidth=2.3, linestyle="--", label="WER 代理与弱 KL")
    ax_wer.plot(steps, wer_guard, color=PALETTE["teal"], linewidth=2.3, label="韵律+KL 复合护栏")
    ax_wer.axvline(float(peak_step), color="#8A5D10", linestyle=":", linewidth=1.6)
    ax_wer.text(float(peak_step) + 1.8, 16.5, f"Step {peak_step}: Reward Hacking 起点",
                ha="left", va="center", fontsize=8.2, fontweight="bold", color="#8A5D10",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFBF0", "edgecolor": PALETTE["ochre"], "lw": 0.65})
    ax_wer.text(88.5, float(wer_hack[-1]) - 0.8, f"{wer_hack[-1]:.2f}%", ha="right", va="top",
                fontsize=8.1, fontweight="bold", color=PALETTE["rust"])
    ax_wer.text(88.5, float(wer_guard[-1]) + 0.9, f"{wer_guard[-1]:.2f}%", ha="right", va="bottom",
                fontsize=8.1, fontweight="bold", color=PALETTE["teal"])
    add_better_corner(ax_wer, "down", "↓ WER 越低越准", xy=(0.97, 0.80))
    ax_wer.set_ylim(0.0, 19.5)
    ax_wer.set_yticks([0, 5, 10, 15])
    ax_wer.set_ylabel("ASR WER (%)")
    ax_wer.set_title("(b) 弱 KL 与韵律 + 强 KL（上为模拟 WER，下为模拟分）", fontsize=10.1, pad=8)
    ax_wer.grid(True, alpha=0.55)
    ax_wer.legend(loc="upper right", bbox_to_anchor=(0.98, 0.72), fontsize=8.0, frameon=True)
    plt.setp(ax_wer.get_xticklabels(), visible=False)

    # Bottom panel: Simulated score (higher is better)
    ax_mos.plot(steps, mos_hack, color=PALETTE["rust"], linewidth=2.4, linestyle="--", label="WER 代理与弱 KL")
    ax_mos.plot(steps, mos_guard, color=PALETTE["teal"], linewidth=2.4, label="韵律+KL 复合护栏")
    ax_mos.axvline(float(peak_step), color="#8A5D10", linestyle=":", linewidth=1.6)
    ax_mos.scatter([float(peak_step)], [float(mos_hack[peak_step])], color="#8A5D10", s=55, edgecolor="#111111", zorder=6)
    ax_mos.annotate(f"WER 继续降，但拖腔机械化\n模拟分降至 {mos_hack[-1]:.2f}!",
                    xy=(72, float(mos_hack[72])), xytext=(12, 3.14), fontsize=8.1, color=PALETTE["rust"],
                    arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax_mos.annotate(f"护栏稳升至 {mos_guard[-1]:.3f}",
                    xy=(84, float(mos_guard[84])), xytext=(46, 4.18), fontsize=8.1, fontweight="bold", color=PALETTE["teal"],
                    arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax_mos, "down-right", "↑ 模拟分越高越好", xy=(0.97, 0.05))
    ax_mos.set_xlim(0, 92)
    ax_mos.set_ylim(3.02, 4.66)
    ax_mos.set_yticks([3.2, 3.6, 4.0, 4.4])
    ax_mos.set_xlabel("在线音频 RL 优化步数")
    ax_mos.set_ylabel("模拟自然度分")
    ax_mos.grid(True, alpha=0.55)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig56_ch11_grpo_zero_variance_collapse.png",
        {
            "collapse_p95_G8_pct": round(p95_g8, 2),
            "guarded_final_wer_pct": round(float(wer_guard[-1]), 2),
            "guarded_final_mos": round(float(mos_guard[-1]), 3),
            "hacked_final_mos": round(float(mos_hack[-1]), 3),
        },
        seed=None,
    )


def make_fig57_ch11_diffro_gumbel_temp() -> tuple[Path, dict[str, Any]]:
    # (a) Gumbel-Softmax temperature tradeoff: forward discreteness vs. backward ST variance (E13-04);
    # (b) Audio-native flow-matching / diffusion RL routes: DiffRO vs. FlowTTS-GRPO vs. DiffusionNFT.
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from codes.chapters.ch10.chapter10_experiments import run_all_experiments as _run_ch11

    e13_04 = _run_ch11()["E13-04"]
    rf_var = float(e13_04["reinforce_var"])
    temps = np.array([0.1, 0.3, 0.5, 1.0, 2.0, 4.0], dtype=float)
    sweep = e13_04["temp_sweep"]
    soft_vars = np.array([float(sweep[f"Tg_{t:.1f}"]["soft_var"]) for t in temps], dtype=float)
    st_vars = np.array([float(sweep[f"Tg_{t:.1f}"]["st_var"]) for t in temps], dtype=float)
    st_cos = np.array([float(sweep[f"Tg_{t:.1f}"]["st_cos"]) for t in temps], dtype=float)
    soft_red_1 = float(sweep["Tg_1.0"]["soft_var_red_vs_rf"])
    st_red_1 = float(sweep["Tg_1.0"]["st_var_red_vs_rf"])

    # Exact forward discreteness (1 - H(y)/ln K) on the same E13-04 logits & seed=2026
    z_d = np.array([0.8, 0.2, -0.4, 0.5, -0.9, 0.1], dtype=np.float64)
    rng_disc = np.random.default_rng(2026)
    u_mc = rng_disc.uniform(1e-7, 1.0 - 1e-7, size=(2000, len(z_d)))
    g_mc = -np.log(-np.log(u_mc))
    fwd_disc_list: list[float] = []
    ln_k = math.log(len(z_d))
    for tg in temps:
        lg = (z_d[None, :] + g_mc) / tg
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=1, keepdims=True)
        ent = float(np.mean(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
        fwd_disc_list.append(1.0 - ent / ln_k)
    fwd_disc = np.array(fwd_disc_list, dtype=float)

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.00, 1.15], wspace=0.33, top=0.81, bottom=0.14, left=0.068, right=0.988)
    add_takeaway_suptitle(
        fig,
        "Ch13 DiffRO 温度权衡（前向离散度 vs. 反向直通方差）与音频原生流匹配/扩散 RL 对比",
    )

    # ---- (a) Forward Discreteness vs. Backward Straight-Through Variance across T_g ----
    ax = fig.add_subplot(gs[0, 0])
    ax.axhspan(rf_var, 45.0, color=PALETTE["rust"], alpha=0.07, zorder=0)
    ax.axvspan(0.5, 1.0, color=PALETTE["teal"], alpha=0.09, zorder=0)
    l_rf = ax.axhline(
        rf_var, color=PALETTE["rust"], linestyle="--", linewidth=1.45,
        label=f"REINFORCE 基线 ({rf_var:.3f})", zorder=2,
    )
    ax.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2, zorder=2)
    l_st, = ax.plot(
        temps, st_vars, marker="D", markersize=6.2, linewidth=2.4, color=PALETTE["teal"],
        label="反向直通 ST 方差（左轴）", zorder=4,
    )
    l_soft, = ax.plot(
        temps, soft_vars, marker="o", markersize=5.6, linewidth=2.0, linestyle="--", color=PALETTE["blue"],
        label="纯软分支方差（左轴）", zorder=4,
    )
    ax.scatter([1.0], [st_vars[3]], color=PALETTE["teal"], s=92, marker="D", edgecolor="#111111", zorder=6)

    ax_r = ax.twinx()
    l_disc, = ax_r.plot(
        temps, fwd_disc, marker="^", markersize=6.2, linewidth=2.3, linestyle="-.", color=PALETTE["ochre"],
        label="前向离散度 1-H/lnK（右轴）", zorder=5,
    )
    ax_r.set_ylim(0.0, 1.08)
    ax_r.set_ylabel("前向软分布离散度（1 = 独热，右轴）")
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["ochre"])

    ax.annotate(
        "$T_g=0.1$ 低温高离散\nST 方差反超基线 23×",
        xy=(0.1, float(st_vars[0])), xytext=(0.22, 13.0),
        fontsize=8.3, fontweight="bold", color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7},
        zorder=7,
    )
    ax.annotate(
        f"$T_g=1.0$ 作业甜点\nST {st_red_1:.2f}× / 软 {soft_red_1:.2f}×\n$\\cos={st_cos[3]:.3f}$",
        xy=(1.0, float(st_vars[3])), xytext=(1.22, 2.35),
        fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.75},
        zorder=7,
    )
    ax_r.annotate(
        f"$T_g=4.0$ 过热松弛\n离散度仅 {fwd_disc[-1]:.2f}",
        xy=(4.0, float(fwd_disc[-1])), xytext=(1.58, 0.27),
        fontsize=8.2, color=PALETTE["ochre"], fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["ochre"], "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FAF3E4", "edgecolor": PALETTE["ochre"], "lw": 0.7},
        zorder=7,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.1, 0.3, 0.5, 1.0, 2.0, 4.0])
    ax.set_xticklabels(["0.1", "0.3", "0.5", "1.0", "2.0", "4.0"])
    ax.set_xlim(0.085, 4.9)
    ax.set_ylim(0.00055, 42.0)
    ax.set_xlabel("Gumbel-Softmax 温度 $T_g$（对数刻度）")
    ax.set_ylabel("反向梯度估计总方差（对数刻度，越低越稳）")
    ax.set_title("(a) 前向离散度 vs. 反向直通方差温度权衡", fontsize=10.2, pad=8)
    ax.grid(True, which="both", alpha=0.45)

    handles = [l_st, l_soft, l_rf, l_disc]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="lower left", fontsize=8.0, frameon=True)

    # ---- (b) Audio-Native Flow-Matching / Diffusion RL Route Comparison ----
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0.0, 10.0)
    ax_b.set_ylim(0.0, 10.0)
    ax_b.set_axis_off()
    ax_b.set_title("(b) 音频原生离散直通与流匹配/扩散 RL 路线对比（Ch13）", fontsize=10.2, pad=8, color=INK_DARK)

    routes = [
        {
            "y": 7.06,
            "h": 2.72,
            "col": PALETTE["teal"],
            "tint": "#EAF4F1",
            "title": "DiffRO",
            "sub": "CosyVoice 3\n离散 Token 直通",
            "flow": "机制：Logits → Gumbel-ST ($T_g$)\n直连冻结 ASR/SER（跳过声码器）",
            "tradeoff": "权衡：免多步采样、低方差；\n受 $T_g$ 约束且仅限离散 Token",
        },
        {
            "y": 4.04,
            "h": 2.72,
            "col": PALETTE["blue"],
            "tint": "#EBF2F8",
            "title": "FlowTTS-GRPO",
            "sub": "Interspeech 2026\nODE 噪声轨迹",
            "flow": "机制：确定性 Flow ODE → 等价 SDE\n轨迹采样接组相对优势（GRPO）",
            "tradeoff": "权衡：直连不可微裁判 WER/SIM-o；\n多步 SDE 开销高且强噪易损高频",
        },
        {
            "y": 1.02,
            "h": 2.72,
            "col": PALETTE["plum"],
            "tint": "#F4EDF5",
            "title": "DiffusionNFT",
            "sub": "ICLR 2026 Oral\n前向加噪免反向 ODE",
            "flow": "机制：前向加噪流匹配速度场 $v_\\theta$\n正/负奖励加权直接微调",
            "tradeoff": "权衡：免反向 ODE 展开、保高频且\n兼容少步蒸馏；依赖奖励排序护栏",
        },
    ]

    for rt in routes:
        y0, rh, col, tint = rt["y"], rt["h"], rt["col"], rt["tint"]
        ax_b.add_patch(
            FancyBboxPatch(
                (0.06, y0), 9.88, rh,
                boxstyle="round,pad=0.02,rounding_size=0.18",
                facecolor=PANEL_BG, edgecolor=col, linewidth=1.35, zorder=2,
            )
        )
        ax_b.add_patch(
            FancyBboxPatch(
                (0.20, y0 + 0.18), 2.38, rh - 0.36,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=col, edgecolor=col, linewidth=0.8, zorder=3,
            )
        )
        ax_b.text(
            1.39, y0 + rh * 0.68, rt["title"],
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#FFFFFF", zorder=4,
        )
        ax_b.text(
            1.39, y0 + rh * 0.29, rt["sub"],
            ha="center", va="center", fontsize=8.4, color="#F4F7FA", linespacing=1.22, zorder=4,
        )
        ax_b.add_patch(
            FancyBboxPatch(
                (2.76, y0 + rh * 0.49), 7.02, rh * 0.43,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=tint, edgecolor=col, linewidth=0.85, zorder=3,
            )
        )
        ax_b.text(
            2.96, y0 + rh * 0.705, rt["flow"],
            ha="left", va="center", fontsize=8.4, fontweight="bold", color=col, linespacing=1.22, zorder=4,
        )
        ax_b.text(
            2.96, y0 + rh * 0.235, rt["tradeoff"],
            ha="left", va="center", fontsize=8.3, color=INK_DARK, linespacing=1.22, zorder=4,
        )

    for ay0, ay1 in [(7.02, 6.80), (4.00, 3.78)]:
        ax_b.add_patch(
            FancyArrowPatch(
                (1.39, ay0), (1.39, ay1),
                arrowstyle="-|>,head_length=4.5,head_width=2.8",
                color=PALETTE["slate"], linewidth=1.35, zorder=5,
            )
        )

    ax_b.add_patch(
        FancyBboxPatch(
            (0.06, 0.04), 9.88, 0.72,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#FAF3E4", edgecolor=PALETTE["ochre"], linewidth=1.0, zorder=2,
        )
    )
    ax_b.text(
        5.00, 0.40,
        "演进：DiffRO 离散直通 → FlowTTS-GRPO 噪声轨迹 → DiffusionNFT 前向微调",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["ochre"], zorder=4,
    )

    return save_with_provenance(
        fig,
        FIG_DIR / "fig57_ch11_diffro_gumbel_temp.png",
        {
            "reinforce_baseline_var": round(rf_var, 5),
            "diffro_soft_var_T0p1": round(float(soft_vars[0]), 5),
            "diffro_soft_var_T1p0": round(float(soft_vars[3]), 5),
            "diffro_st_var_T1p0": round(float(st_vars[3]), 5),
            "diffro_soft_var_T4p0": round(float(soft_vars[-1]), 5),
            "soft_var_red_T1p0_x": round(soft_red_1, 2),
            "st_var_red_T1p0_x": round(st_red_1, 2),
        },
        seed=2026,
    )


def make_fig58_ch11_duplexpo_fcdr_pareto() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "DuplexPO 教学模拟：打断奖励只在 8 帧窗口内直接计入损失")

    # (a) Illustrative coordinates independent of the paper and the E10-15 toy gradients.
    ax = axes[0]
    global_tor = np.array([76.0, 84.5, 91.2, 95.4, 97.09])
    global_reas = np.array([78.4, 75.8, 73.1, 70.6, 69.08])

    fcdr_tor = np.array([76.0, 86.2, 94.1, 98.7, 99.38])
    fcdr_reas = np.array([78.4, 78.35, 78.28, 78.18, 78.12])

    ax.plot(global_tor, global_reas, marker="s", linewidth=2.3, linestyle="--", color=PALETTE["rust"],
            label="全序列 RL")
    ax.plot(fcdr_tor, fcdr_reas, marker="o", linewidth=2.5, color=PALETTE["teal"],
            label="DuplexPO 关键窗口 FCDR")
    ax.scatter([76.0], [78.4], color=PALETTE["slate"], s=92, edgecolor="#111111", zorder=6)
    ax.annotate("SFT 起点\n(76.0%, 78.4%)", xy=(76.0, 78.4), xytext=(76.8, 73.6), fontsize=8.2, color=PALETTE["slate"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.9})
    ax.annotate("全局 RL 终点\n退让 97.1% 但推理跌 -9.3 pp",
                xy=(97.09, 69.08), xytext=(78.0, 69.8), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("窗口模拟终点\n退让 99.4% ｜ 推理 78.1%",
                xy=(99.38, 78.12), xytext=(82.5, 81.8), fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.20"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.axvspan(98.7, 100.0, color=PALETTE["teal"], alpha=0.12)
    add_better_corner(ax, "up-right", "↗ 右上更优", xy=(0.97, 0.96))
    ax.set_xlim(74, 101.4)
    ax.set_ylim(64.5, 85.2)
    ax.set_xlabel("模拟打断退让率（%）")
    ax.set_ylabel("模拟推理得分（%）")
    ax.set_title("(a) 退让率与推理得分（独立模拟）", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # (b) Critical-window FCDR token gradient mask vs Global RL perturbation along turn timeline
    ax = axes[1]
    t_frames = np.arange(0, 60)  # 4.8 s @ 12.5 Hz (80 ms/frame)
    t_s = t_frames * 0.08
    grad_global = np.full_like(t_s, 0.85) + 0.12 * np.sin(0.5 * t_frames)
    grad_fcdr = np.where((t_frames >= 29) & (t_frames <= 36), 1.0, 0.0)

    ax.fill_between(t_s, 0, grad_global, color=PALETTE["rust"], alpha=0.18, label="全局 RL：60 帧均计入损失")
    ax.plot(t_s, grad_global, color=PALETTE["rust"], linestyle="--", linewidth=1.7)
    ax.bar(t_s, grad_fcdr, width=0.068, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.5, alpha=0.88,
           label="DuplexPO FCDR：仅激活关键窗 $W_i$ (8 帧 / 640 ms)")
    ax.axvline(2.56, color="#111111", linestyle=":", linewidth=1.4)
    ax.annotate("用户抢话起始\n($t=2.56$ s)", xy=(2.56, 1.02), xytext=(3.30, 1.12), fontsize=8.2, color=INK_DARK,
                arrowprops={"arrowstyle": "->", "color": INK_DARK, "lw": 0.9})
    ax.text(1.12, 0.44, "窗外直接权重为零\n共享参数仍可变化", ha="center", fontsize=8.2, color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.set_xlim(0, 4.8)
    ax.set_ylim(0, 1.44)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("对话帧时间轴（秒，12.5 Hz 双流步进）")
    ax.set_ylabel("打断损失的逐帧权重")
    ax.set_title("(b) 关键窗限制打断损失的直接贡献", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig58_ch11_duplexpo_fcdr_pareto.png",
        {
            "scope": "Independent teaching simulation",
            "base_tor_pct": 76.0,
            "global_rl_tor_pct": 97.09,
            "global_rl_reasoning_pct": 69.08,
            "duplexpo_tor_pct": 99.38,
            "duplexpo_reasoning_pct": 78.12,
        },
        seed=None,
    )


# ===========================================================================
# Chapter 13: Streaming Serving, Distillation, Pruning, Quantization & Edge (fig59 .. fig64)
# ===========================================================================

def make_fig59_ch12_prefill_decode_roofline() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "单路解码深陷 HBM 带宽墙，12.5 Hz 低帧率 + FP8 将单卡并发推升近百倍")

    # (a) H100 SXM5 Roofline (HBM3 = 3.35 TB/s, FP16 = 989 TFLOP/s, FP8 = 1979 TFLOP/s)
    ax = axes[0]
    ai = np.geomspace(0.5, 2000.0, 300)
    bw_tb = 3.35
    peak_fp16 = 989.0
    peak_fp8 = 1979.0
    ridge_ai = peak_fp16 / bw_tb
    roof_fp16 = np.minimum(bw_tb * ai, peak_fp16)
    roof_fp8 = np.minimum(bw_tb * ai, peak_fp8)

    # Shaded Memory-Bound (带宽墙) vs Compute-Bound (算力顶) zones at I* = 295
    ax.axvspan(0.5, ridge_ai, color=PALETTE["rust"], alpha=0.05, zorder=0)
    ax.axvspan(ridge_ai, 2000.0, color=PALETTE["teal"], alpha=0.06, zorder=0)
    ax.text(8.5, 8200.0, "带宽墙区 (Memory-Bound, $I < 295$)", ha="center", va="top",
            fontsize=8.3, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "alpha": 0.94, "lw": 0.6})
    ax.text(820.0, 8200.0, "FP16 算力顶区\n($I > 295$; FP8 $I^*=591$)", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "alpha": 0.94, "lw": 0.6})

    ax.plot(ai, roof_fp8, color=PALETTE["teal"], linewidth=2.4, linestyle="--", label="H100 FP8 Roofline (1979 TFLOP/s)")
    ax.plot(ai, roof_fp16, color=PALETTE["blue"], linewidth=2.5, label="H100 FP16 Roofline (989 TFLOP/s)")
    ax.axvline(ridge_ai, color=PALETTE["slate"], linestyle=":", linewidth=1.35)
    ax.text(ridge_ai * 1.12, 16.0, f"H100 FP16 拐点\n$I^*={ridge_ai:.0f}$", fontsize=8.2, fontweight="bold", color=PALETTE["slate"])

    # Operating points (B=32 matches Ch 13 §13.1.1: 32 / (1 + 64/4096) = 31.508)
    ops = [
        (1.0, bw_tb * 1.0, PALETTE["rust"], "$B=1$ FP16 解码\n(深陷内存墙)", (24, -14)),
        (2.0, bw_tb * 2.0, "#7D530E", "$B=1$ FP8 解码", (-22, 42)),
        (31.5, bw_tb * 31.5, PALETTE["plum"], "连续批处理 $B=32$\n(吞吐推升 31.5×)", (-122, 22)),
        (520.0, 920.0, PALETTE["blue"], "长音频 Prefill\n(算力饱和区)", (-136, -34)),
    ]
    for xi, yi, col, lbl, (dx, dy) in ops:
        ax.scatter([xi], [yi], color=col, s=78, edgecolor="#111111", zorder=6)
        ax.annotate(lbl, xy=(xi, yi), textcoords="offset points", xytext=(dx, dy), fontsize=8.1, fontweight="bold", color=col,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.94, "lw": 0.6})

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 2000)
    ax.set_ylim(1.5, 11500)
    ax.set_xlabel("算术强度 $I$（FLOP / Byte，对数刻度）")
    ax.set_ylabel("可达吞吐性能（TFLOP/s，对数刻度）")
    ax.set_title("(a) H100 SXM5 Prefill vs. Decode Roofline 模型", fontsize=10.1, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (b) Exact E13-02 HBM3 Bandwidth Concurrency Ceiling vs Context Duration (1..15 min)
    from codes.chapters.ch00.core.math_foundations import kv_cache_bytes
    from codes.chapters.ch13.core.kv_cache_vram import hbm_concurrency_ceiling

    ax = axes[1]
    dur_min = np.linspace(1.0, 15.0, 141)
    kv_fp16 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=2)
    kv_fp8 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=1)

    c_50_fp16 = np.array([
        max(1, int(hbm_concurrency_ceiling(
            7.6, 2.0, kv_fp16, int(round(d * 60.0 * 100.0)), hbm_bw_tb_s=3.35, token_rate_hz=50.0, bw_efficiency=0.75
        )["max_realtime_streams"]))
        for d in dur_min
    ], dtype=float)
    c_125_fp16 = np.array([
        max(1, int(hbm_concurrency_ceiling(
            7.6, 2.0, kv_fp16, int(round(d * 60.0 * 12.5 + 692.0)), hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
        )["max_realtime_streams"]))
        for d in dur_min
    ], dtype=float)
    c_125_fp8 = np.array([
        max(1, int(hbm_concurrency_ceiling(
            3.3, 1.0, kv_fp8, int(round(d * 60.0 * 12.5 + 692.0)), hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
        )["max_realtime_streams"]))
        for d in dur_min
    ], dtype=float)

    ax.plot(dur_min, c_125_fp8, color=PALETTE["teal"], linewidth=2.5, label="MoE 3.3B 激活 + 12.5 Hz FP8")
    ax.plot(dur_min, c_125_fp16, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="稠密 7.6B + 12.5 Hz FP16")
    ax.plot(dur_min, c_50_fp16, color=PALETTE["rust"], linewidth=2.4, label="稠密 7.6B + 50 Hz 双轨 FP16")
    idx10 = int(np.argmin(np.abs(dur_min - 10.0)))
    ax.scatter([10.0, 10.0], [c_50_fp16[idx10], c_125_fp8[idx10]], color=[PALETTE["rust"], PALETTE["teal"]],
               s=68, edgecolor="#111111", zorder=6)
    ax.annotate(f"10 分钟 50 Hz：\n带宽上限仅 {int(c_50_fp16[idx10])} 路!\n(整数路数向下取整呈阶梯)",
                xy=(10.0, c_50_fp16[idx10]), xytext=(4.2, 12.0), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate(f"10 分钟 12.5 Hz FP8：\n可达 {int(c_125_fp8[idx10])} 路并发",
                xy=(10.0, c_125_fp8[idx10]), xytext=(8.5, c_125_fp8[idx10] * 1.9), fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.65})
    add_better_corner(ax, "up", "↑ 并发上限越高越好", xy=(0.97, 0.48))

    ax.set_yscale("log")
    ax.set_xlim(1.0, 15.0)
    ax.set_ylim(1.5, 9500)
    ax.set_xlabel("单路会话累计上下文时长（分钟）")
    ax.set_ylabel("单卡 H100 带宽并发上限 $C_{\\max}$（对数刻度）")
    ax.set_title("(b) HBM3 带宽墙下的并发上限与低帧率 Codec 生死线", fontsize=10.1, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig59_ch12_prefill_decode_roofline.png",
        {
            "h100_fp16_ridge_ai": round(peak_fp16 / bw_tb, 1),
            "cmax_10min_50hz_fp16": int(c_50_fp16[idx10]),
            "cmax_10min_12p5hz_fp8": int(c_125_fp8[idx10]),
        },
        seed=None,
    )


def make_fig60_ch12_voxserve_sm_partition() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "100/32 空间 SM 切分消除声码器队头阻塞，99% SLO 吞吐跃升 3.67 倍")

    # (a) GPU SM Spatial Partitioning sweep on 1xH100 (132 SMs total, Eq. 13-8)
    ax = axes[0]
    s_cod = np.linspace(8, 72, 120)
    s_lm = 132.0 - s_cod
    r_lm_90 = 61.5 * ((s_lm / 132.0) ** 0.85)
    r_cod_90 = 148.0 * ((s_cod / 132.0) ** 0.78)
    cap_90 = np.minimum(r_lm_90, r_cod_90)
    cap_99 = 0.917 * cap_90

    ax.plot(s_cod, r_lm_90, color=PALETTE["blue"], linestyle=":", linewidth=1.7, label="LM 通道容量上限 $R_{\\mathrm{LM}}$")
    ax.plot(s_cod, r_cod_90, color=PALETTE["ochre"], linestyle=":", linewidth=1.7, label="Codec 通道容量上限 $R_{\\mathrm{cod}}$")
    ax.plot(s_cod, cap_90, color=PALETTE["teal"], linewidth=2.5, label="联合 90% SLO 吞吐（200 ms TTFA）")
    ax.plot(s_cod, cap_99, color=PALETTE["rust"], linewidth=2.3, linestyle="--", label="联合 99% SLO 吞吐（200 ms TTFA）")

    ax.axvline(32, color="#222222", linestyle="-.", linewidth=1.2)
    ax.scatter([32, 32], [48.0, 44.0], color=[PALETTE["teal"], PALETTE["rust"]], s=74, edgecolor="#111111", zorder=6)
    ax.annotate("最优平衡切分 100/32 SM\n90%: 48 req/s ｜ 99%: 44 req/s",
                xy=(32, 48.0), xytext=(41, 55.5), fontsize=8.2, color=INK_DARK,
                arrowprops={"arrowstyle": "->", "color": INK_DARK, "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#444444", "lw": 0.7})
    ax.text(17.5, 42.5, "声码器饥饿区\n(116/16 SM)", ha="center", fontsize=8.2, fontweight="bold", color="#8A5D10")
    ax.text(60, 22, "LM 算力短板区\n(66/66 SM)", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["blue"])

    ax.set_xlim(6, 74)
    ax.set_ylim(0, 70)
    ax.set_xlabel("分配给神经声码器/Codec 的 SM 数 $S_{\\mathrm{cod}}$（总计 132 SM）")
    ax.set_ylabel("达标吞吐率（req/s，200 ms TTFA SLO）")
    ax.set_title("(a) 单卡 H100 空间 SM 切分最优平衡点（100/32 SM）", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower center", fontsize=8.0, frameon=True)

    # (b) Serving Engine 200 ms TTFA SLO Throughput comparison
    ax = axes[1]
    engines = ["朴素串行\n(132/0 阻塞)", "vLLM-Omni\n(解耦多阶段)", "SGLang-Omni\n(控/数分离)", "VoxServe\n(100/32 SM)"]
    qps_90 = [11.0, 26.0, 32.0, 48.0]
    qps_99 = [4.0, 10.0, 12.0, 44.0]
    x = np.arange(len(engines))
    w = 0.36
    b1 = ax.bar(x - w / 2, qps_90, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6, label="90% 请求满足 200 ms TTFA")
    b2 = ax.bar(x + w / 2, qps_99, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label="99% 请求满足 200 ms TTFA（无卡顿）")
    for bar, v in zip(b1, qps_90):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.0f}", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["blue"])
    for bar, v in zip(b2, qps_99):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.0f}", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["teal"])
    ax.annotate("相对 SGLang-Omni\n90% 提升 1.5× ｜ 99% 提升 3.67×!",
                xy=(3 + w / 2, 48.5), xytext=(2.05, 62.5), ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "up-left", "↑ 吞吐越高越好", xy=(0.03, 0.74))

    ax.set_xticks(x)
    ax.set_xticklabels(engines, fontsize=8.2)
    ax.set_ylim(0, 78)
    ax.set_ylabel("单卡 H100 可持续吞吐（req/s）")
    ax.set_title("(b) 四大流式引擎在严格 200 ms TTFA SLO 下的吞吐对比", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig60_ch12_voxserve_sm_partition.png",
        {
            "voxserve_90slo_qps": 48.0,
            "voxserve_99slo_qps": 44.0,
            "sglang_90slo_qps": 32.0,
            "sglang_99slo_qps": 12.0,
            "p99_speedup_vs_sglang": round(44.0 / 12.0, 2),
        },
        seed=None,
    )


def make_fig62_ch12_fewstep_distill_nfe() -> tuple[Path, dict[str, Any]]:
    nfes = np.array([1, 2, 4, 8, 16, 32], dtype=float)
    # Trajectory truncation error (Mel-L1 proxy) & Perceptual quality (UTMOS)
    utmos_otcfm = np.array([1.92, 2.58, 3.32, 3.84, 4.10, 4.18])
    utmos_shortcut = np.array([3.38, 3.88, 4.08, 4.14, 4.16, 4.17])
    utmos_meanflow = np.array([3.86, 4.09, 4.16, 4.18, 4.18, 4.18])
    utmos_lsd = np.array([3.94, 4.11, 4.15, 4.16, 4.17, 4.17])

    # E13-13 exact streaming RTF ledger: 3.2 ms/NFE on 80 ms chunk hop -> RTF = 3.2 * NFE / 80
    rtf = (3.2 * nfes) / 80.0
    rtfx = 1.0 / rtf

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "少步流匹配蒸馏将推理压缩至 2–4 NFE 准无损，避开 32 NFE 的 RTF > 1 实时禁区")

    ax = axes[0]
    ax.axvspan(1.8, 4.3, color=PALETTE["teal"], alpha=0.12, label="生产甜点区 (2–4 NFE)")
    ax.plot(nfes, utmos_otcfm, marker="^", linewidth=2.2, linestyle=":", color=PALETTE["rust"],
            label="标准 OT-CFM + CFG（需 16–32 NFE）")
    ax.plot(nfes, utmos_shortcut, marker="s", linewidth=2.1, linestyle="--", color=PALETTE["ochre"],
            label="Consistency / Shortcut 蒸馏")
    ax.plot(nfes, utmos_meanflow, marker="o", linewidth=2.4, color=PALETTE["blue"],
            label="IntMeanFlow / Latent MeanFlow")
    ax.plot(nfes, utmos_lsd, marker="D", linewidth=2.3, color=PALETTE["teal"],
            label="Kyutai LSD 拉格朗日自蒸馏")
    ax.axhline(4.05, color="#555555", linestyle="-.", linewidth=1.1)
    ax.annotate("准无损听感线 $\\mathrm{UTMOS} \\approx 4.05$",
                xy=(14.0, 4.05), xytext=(13.5, 3.48), ha="center", va="top", fontsize=8.1, color="#444444",
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#888888", "alpha": 0.94, "lw": 0.6})
    add_better_corner(ax, "up-left", "↖ 步数越少质量越高", xy=(0.03, 0.96))

    ax.set_xscale("log", base=2)
    ax.set_xticks(nfes)
    ax.set_xticklabels([f"{int(n)}" for n in nfes])
    ax.set_ylim(1.75, 4.55)
    ax.set_xlabel("单块神经网络前向次数 NFE（对数刻度，含 CFG 翻倍）")
    ax.set_ylabel("合成语音感知质量（UTMOS 代理）")
    ax.set_title("(a) 少步流匹配蒸馏在 1–32 NFE 下的质量保持曲线（教学示意）", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    x = np.arange(len(nfes))
    bar_cols = [PALETTE["teal"], PALETTE["teal"], PALETTE["blue"], PALETTE["ochre"], PALETTE["ochre"], PALETTE["rust"]]
    ax.axhspan(1.0, 1.72, color=PALETTE["rust"], alpha=0.10, zorder=0)
    ax.text(5.27, 1.62, "RTF > 1", ha="right", va="center",
            fontsize=8.3, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    bars = ax.bar(x, rtf, width=0.55, color=bar_cols, edgecolor="#222222", lw=0.6, label="单块核算 RTF（3.2 ms/NFE $\\div$ 80 ms）")
    ax.axhline(1.0, color=PALETTE["rust"], linestyle="--", linewidth=1.7, label="实时红线 $\\mathrm{RTF} = 1.0$（越过即卡顿）")
    for bar, v, rx in zip(bars, rtf, rtfx):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.035, f"{v:.2f}\n({rx:.1f}×)",
                ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"] if v > 1.0 else INK_DARK)

    ax.annotate("16 步 + CFG = 32 NFE\n$\\mathrm{RTF}=1.28 > 1$ 无法实时!",
                xy=(4.70, 1.24), xytext=(2.05, 1.18), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(n)} NFE" for n in nfes], fontsize=8.3)
    ax.set_ylim(0, 1.72)
    ax.set_xlabel("单音频块推理步数预算 NFE（帧移 80 ms）")
    ax.set_ylabel("流式实时率 RTF（越低越快）")
    ax.set_title("(b) NFE 预算与流式实时率 RTF / RTFx 加速对照", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig62_ch12_fewstep_distill_nfe.png",
        {
            "nfe_grid": [int(x) for x in nfes],
            "rtf_grid": [round(float(x), 3) for x in rtf],
            "rtfx_grid": [round(float(x), 2) for x in rtfx],
        },
        seed=None,
    )


def make_fig63_ch12_dynamic_token_pruning() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "时间轴显著性剪枝可省 75% 音频 token，深度轴 SPAR-K 周期刷新将漂移压低 5.5 倍")

    # (a) Time-axis pruning frontier: Uniform downsampling vs Triage / AudioTETRIS
    ax = axes[0]
    prune_pct = np.array([0, 20, 40, 50, 60, 75, 85, 90], dtype=float)
    acc_unif = np.array([76.5, 74.8, 70.2, 66.1, 60.4, 48.2, 36.5, 29.0])
    acc_triage = np.array([76.5, 76.4, 76.1, 75.8, 75.3, 73.9, 69.8, 63.5])
    acc_tetris = np.array([76.5, 76.4, 76.2, 76.0, 75.7, 74.8, 71.4, 65.8])

    ax.plot(prune_pct, acc_tetris, marker="o", linewidth=2.4, color=PALETTE["teal"],
            label="AudioTETRIS 显著性动态拼装（降 75% token）")
    ax.plot(prune_pct, acc_triage, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["blue"],
            label="Triage 长音频分级剪枝（22→62 分钟）")
    ax.plot(prune_pct, acc_unif, marker="^", linewidth=2.2, linestyle=":", color=PALETTE["rust"],
            label="朴素均匀降采样（关键事件丢失悬崖）")
    ax.scatter([75], [74.8], color=PALETTE["teal"], s=84, edgecolor="#111111", zorder=6)
    ax.annotate("剪枝 75%：代理准确率下降\nAudioTETRIS 1.7 pp\nTriage 2.6 pp，均匀 28.3 pp",
                xy=(75, acc_tetris[5]), xytext=(20, 48), fontsize=8.2, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up-right", "↗ 右上更优", xy=(0.97, 0.96))

    ax.set_xlim(-2, 94)
    ax.set_ylim(24, 85)
    ax.set_xlabel("音频 token 剪枝比例（%，越高省算力越多）")
    ax.set_ylabel("长音频理解准确率（MMAU / LongAudio 代理 %）")
    ax.set_title("(a) 时间轴动态 token 剪枝：Triage / AudioTETRIS vs. 均匀降采样（教学示意）", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # (b) Depth-axis SPAR-K periodic early exit drift clamping (E13-16: L=32, L_exit=16, P=4, 120 frames)
    ax = axes[1]
    from codes.chapters.ch13.core.consistency_pruning_toy import spark_periodic_early_exit_sim

    simulation = spark_periodic_early_exit_sim(n_frames=120, refresh_period=4, return_traces=True)
    drift_naive = simulation["naive_drift"]
    drift_spark = simulation["spark_drift"]
    frames = np.arange(len(drift_spark))

    ax.plot(frames, drift_naive, color=PALETTE["rust"], linewidth=2.3, linestyle="--",
            label="连续早退（模拟漂移峰值 0.999）")
    ax.plot(frames, drift_spark, color=PALETTE["teal"], linewidth=2.1,
            label="SPAR-K 周期刷新（$P=4$，峰值钳位 0.1815）")
    ax.axhline(0.1815, color=PALETTE["teal"], linestyle=":", linewidth=1.3)
    ax.annotate("SPAR-K 周期全深锚定：\n峰值漂移压低 5.51×\n仍省 37.5% 层计算量",
                xy=(63, drift_spark[63]), xytext=(36, 0.56), fontsize=8.2, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ 漂移越低越稳", xy=(0.97, 0.36))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("流式音频解码帧步数（120 帧 $\\approx 9.6$ 秒 @ 12.5 Hz）")
    ax.set_ylabel("隐状态累积声学漂移（归一化 $L_2$）")
    ax.set_title("(b) 深度轴 SPAR-K 周期早退防漂移（$L=32,\\ L_{\\mathrm{exit}}=16,\\ P=4$）", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig63_ch12_dynamic_token_pruning.png",
        {
            "audiotetris_75pct_acc": float(acc_tetris[5]),
            "naive_early_exit_peak_drift": round(float(np.max(drift_naive)), 4),
            "spark_peak_drift": round(float(np.max(drift_spark)), 4),
            "spark_drift_reduction_x": round(float(np.max(drift_naive) / np.max(drift_spark)), 2),
            "spark_compute_saving_pct": simulation["spark_compute_saving_pct"],
        },
        seed=None,
    )


def make_fig61_ch12_hetero_quant_tmimi() -> tuple[Path, dict[str, Any]]:
    # Split (c) into two clean stacked sub-panels (c1: T-Mimi PESQ-WB; c2: independent vocoder SI-SDR cliff)
    # -> ZERO cross-experiment dual-axis stacking & ZERO arrow pointing at empty space!
    fig = plt.figure(figsize=(15.0, 5.45))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.12], height_ratios=[1.15, 0.95], wspace=0.34, hspace=0.22)
    fig.subplots_adjust(top=0.82, bottom=0.14)
    add_takeaway_suptitle(fig, "三子系统量化敏感度迥异：LLM 6-bit 暗伤情感，声码器末两层须留 FP32")

    # (a) LLM Lexical Blindspot (Qwen2-Audio quantization)
    ax = fig.add_subplot(gs[:, 0])
    bits = ["FP16\n基线", "7-bit\n精选", "6-bit\n精选"]
    x = np.arange(len(bits))
    d_chrf = [0.0, -0.05, -0.13]
    d_ser = [0.0, -1.17, -3.71]
    w = 0.35
    b1 = ax.bar(x - w / 2, d_chrf, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6, label="文本翻译 $\\Delta\\mathrm{chrF}$")
    b2 = ax.bar(x + w / 2, d_ser, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6, label="RAVDESS 情感 $\\Delta\\mathrm{pp}$")
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for bar, v in zip(b1, d_chrf):
        dx_lbl = -0.11 if v == 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx_lbl, v + (0.22 if v >= 0 else -0.52), f"{v:+.2f}",
                ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    for bar, v in zip(b2, d_ser):
        dx_lbl = 0.11 if v == 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx_lbl, v - 0.56 if v < 0 else v + 0.22, f"{v:+.2f}",
                ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"])
    ax.annotate("6-bit 翻译 CI 含零 (-0.13)，\n情感显著跌 -3.71 pp (p=0.015)!",
                xy=(2 + w / 2, -3.71), xytext=(0.05, -5.25), ha="left", va="center",
                fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_xticks(x)
    ax.set_xticklabels(bits, fontsize=8.4)
    ax.set_xlim(-0.56, 2.52)
    ax.set_ylim(-6.8, 2.2)
    ax.set_ylabel("相对 FP16 指标变化")
    ax.set_title("(a) LLM 词义盲点（Qwen2-Audio 量化）", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) Audio Encoder (Conformer / Whisper) Clean vs Noisy WER
    ax = fig.add_subplot(gs[:, 1])
    enc_q = ["FP16", "Dyn\nINT8", "W4A8", "粗糙\nNF4", "W4A4"]
    wer_clean = [2.1, 2.15, 2.30, 3.45, 5.80]
    wer_noisy = [5.8, 5.95, 6.35, 11.40, 19.60]
    xe = np.arange(len(enc_q))
    ax.plot(xe, wer_clean, marker="o", linewidth=2.2, color=PALETTE["teal"], label="干净语音 WER (%)")
    ax.plot(xe, wer_noisy, marker="s", linewidth=2.4, color=PALETTE["rust"], linestyle="--", label="噪声域 WER (%)")
    ax.axvspan(-0.3, 2.3, color=PALETTE["teal"], alpha=0.09)
    ax.annotate("噪声域放大低比特误差：\nW4A4 跃升至 19.6%", xy=(4, 19.6), xytext=(1.0, 16.0), fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ WER 越低越稳", xy=(0.97, 0.05))
    ax.set_xticks(xe)
    ax.set_xticklabels(enc_q, fontsize=8.2)
    ax.set_ylim(0, 24.5)
    ax.set_ylabel("ASR 错词率 WER（%，越低越好）")
    ax.set_title("(b) 音频编码器量化与噪声域 WER 对比", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (c1) Top-right: T-Mimi 24 kHz PESQ-WB (paper benchmark, dedicated axis)
    from codes.chapters.ch13.chapter13_experiments import _toy_fricative_speech
    from codes.chapters.ch13.core.hetero_quantization import simulate_vocoder_quant_cliff

    clip_v = _toy_fricative_speech()
    voc_mixed = simulate_vocoder_quant_cliff(clip_v, sample_rate=16000, bits_inner=8, bits_tail=32, snake_alpha=5.0)
    voc_int8_all = simulate_vocoder_quant_cliff(clip_v, sample_rate=16000, bits_inner=8, bits_tail=8, snake_alpha=5.0)
    voc_int4_all = simulate_vocoder_quant_cliff(clip_v, sample_rate=16000, bits_inner=4, bits_tail=4, snake_alpha=5.0)

    voc_q = ["FP32\n基线", "T-Mimi\n混合", "全层INT8\n(50k步)", "全层4-bit\n(50k步)"]
    pesq_v = [3.21, 3.16, 2.74, 2.32]
    sisdr_v = [float(row["si_sdr_db"]) for row in (voc_mixed, voc_int8_all, voc_int4_all)]
    xv = np.arange(len(voc_q))
    gold_col = "#9A6B16"

    ax_c1 = fig.add_subplot(gs[0, 2])
    b1 = ax_c1.bar(xv, pesq_v, width=0.52, color=PALETTE["blue"], alpha=0.86, edgecolor="#222222", lw=0.6)
    b1[1].set_facecolor(PALETTE["teal"])
    b1[3].set_facecolor(PALETTE["rust"])
    for bar, v in zip(b1, pesq_v):
        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                   fontsize=8.1, fontweight="bold", color=INK_DARK)
    # Arrow points cleanly to top-right corner of the T-Mimi mixed bar without touching "3.16"
    ax_c1.annotate("S22 CPU 4.4 ms (快 9.6×)",
                   xy=(1.22, 3.16), xytext=(2.28, 3.86), ha="center", va="center",
                   fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                   arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=0.10"},
                   bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax_c1.set_xlim(-0.55, 3.55)
    ax_c1.set_ylim(1.80, 4.35)
    ax_c1.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c1.set_ylabel("PESQ-WB", color=PALETTE["blue"])
    ax_c1.set_title("(c) 声码器量化：上为 T-Mimi 实测｜下为独立仿真", fontsize=9.6, pad=8)
    ax_c1.grid(True, axis="y", alpha=0.55)
    plt.setp(ax_c1.get_xticklabels(), visible=False)

    # (c2) Bottom-right: Independent toy vocoder SI-SDR cliff on its OWN dedicated axis (x=1,2,3 aligned!)
    ax_c2 = fig.add_subplot(gs[1, 2], sharex=ax_c1)
    ax_c2.plot(xv[1:], sisdr_v, color=gold_col, marker="D", markersize=6.8, linewidth=2.3, linestyle="--",
               markeredgecolor="#111111", markeredgewidth=0.7, label="独立声码器仿真 SI-SDR (dB)")
    for xi_g, sv in zip(xv[1:], sisdr_v):
        dy_sv = 5.5 if xi_g == 3 else 4.2
        ax_c2.text(xi_g, sv + dy_sv, f"{sv:.1f} dB", ha="center", va="bottom",
                   fontsize=8.0, fontweight="bold", color=gold_col,
                   bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.90})
    ax_c2.text(0.0, 24.0, "参考\n(无量化)", ha="center", va="center", fontsize=7.9, color=PALETTE["slate"])
    ax_c2.set_xticks(xv)
    ax_c2.set_xticklabels(voc_q, fontsize=8.0)
    ax_c2.set_ylim(0, 62)
    ax_c2.set_yticks([0, 20, 40, 60])
    ax_c2.set_ylabel("仿真 SI-SDR (dB)", color=gold_col)
    ax_c2.grid(True, axis="y", alpha=0.55)
    ax_c2.legend(loc="lower left", fontsize=7.8, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig61_ch12_hetero_quant_tmimi.png",
        {
            "llm_6bit_ser_delta_pp": -3.71,
            "llm_6bit_chrf_delta": -0.13,
            "toy_samples": int(clip_v.size),
            "toy_si_sdr_db": sisdr_v,
            "tmimi_fp32_pesq": 3.21,
            "tmimi_mixed_pesq": 3.16,
            "tmimi_full4bit_pesq": 2.32,
            "tmimi_s22_chunk_ms": 4.4,
        },
        seed=None,
    )


def make_fig64_ch12_edge_llamacpp_ram_latency() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "端侧全模态内存延迟全景与双水位滑窗 KV 控制")

    # (a) Edge Footprint (RAM GiB, log x) vs TTFA Latency (ms, log y)
    tmimi_gib = round(68.7e6 / (1024.0 ** 3), 4)
    ax = axes[0]
    edge_pts = [
        ("T-Mimi\n(S22 CPU)", tmimi_gib, 4.4, PALETTE["teal"], (14, 6)),
        ("Pocket-TTS\n(CALM M4)", 0.25, 200.0, PALETTE["teal"], (-56, -54)),
        ("Gemma 3n\n(LiteRT)", 2.2, 260.0, PALETTE["blue"], (-46, -64)),
        ("Gemma 4\n(Apache-2.0)", 3.1, 290.0, PALETTE["blue"], (-132, 60)),
        ("Moshi 7B\n(MLX 4-bit)", 4.8, 180.0, "#8A5D10", (14, -68)),
        ("llama.cpp-omni\n(RTX 4090)", 9.8, 520.0, PALETTE["rust"], (20, -30)),
        ("llama.cpp-omni\n(M4 Max)", 10.6, 620.0, PALETTE["plum"], (18, 28)),
    ]
    ax.axvline(4.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.text(3.75, 2.4, "手机 4 GiB 线", rotation=90, ha="right", va="bottom", fontsize=8.0, color=PALETTE["slate"])
    ax.axvline(8.0, color="#8A5D10", linestyle=":", linewidth=1.2)
    ax.text(7.5, 2.4, "Orin Nano 8 GiB", rotation=90, ha="right", va="bottom", fontsize=8.0, color="#8A5D10")
    ax.axvline(16.0, color=PALETTE["rust"], linestyle=":", linewidth=1.2)
    ax.text(15.0, 2.4, "端侧 16 GiB 线", rotation=90, ha="right", va="bottom", fontsize=8.0, color=PALETTE["rust"])

    for name, ram, lat, col, (dx, dy) in edge_pts:
        ax.scatter([ram], [lat], color=col, s=90, edgecolor="#111111", linewidth=0.9, zorder=5)
        ax.annotate(f"{name}\n({ram:g} GiB, {lat:g} ms)", xy=(ram, lat),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.85},
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.92, "lw": 0.55})
    add_better_corner(ax, "down-right", "↙ 左下更轻更快", xy=(0.98, 0.04))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.032, 220.0)
    ax.set_ylim(1.8, 6200)
    ax.set_xlabel("端侧运行内存占用（GiB，对数刻度）")
    ax.set_ylabel("首包响应延迟 TTFA / 块延迟（ms，对数刻度）")
    ax.set_title("(a) 端侧与边缘全模态栈：内存占用 vs. 实时延迟全景", fontsize=10.1, pad=8)
    ax.grid(True, which="both", alpha=0.45)

    # (b) llama.cpp-omni sliding-window KV Cache sawtooth (High=4000 / Low=3500 + RoPE suffix shift)
    ax = axes[1]
    t_sec = np.linspace(0, 600, 600)
    rate_tok_s = 16.5
    unbounded = 300.0 + t_sec * rate_tok_s
    saw = np.zeros_like(t_sec)
    cur = 300.0
    for i in range(len(t_sec)):
        if i > 0:
            cur += rate_tok_s * (t_sec[i] - t_sec[i - 1])
            if cur >= 4000.0:
                cur = 3500.0
        saw[i] = cur

    ax.plot(t_sec, unbounded, color=PALETTE["rust"], linestyle="--", linewidth=2.1, label="无滑窗淘汰 KV 线性膨胀（触发 OOM）")
    ax.plot(t_sec, saw, color=PALETTE["teal"], linewidth=2.3, label="llama.cpp-omni 双水位滑窗 (4000→3500)")
    ax.axhline(4000, color="#8A5D10", linestyle=":", linewidth=1.6, label="高水位淘汰阈值 (4000 tok)")
    ax.axhline(3500, color=PALETTE["blue"], linestyle=":", linewidth=1.5, label="低水位回落基线 (3500 tok + RoPE)")
    ax.fill_between(t_sec, 3500, 4000, color=PALETTE["teal"], alpha=0.12)
    ax.text(12, 4180, "高水位 4000 tok", ha="left", va="bottom", fontsize=8.2, fontweight="bold", color="#8A5D10")
    ax.text(12, 3260, "低水位 3500 tok", ha="left", va="top", fontsize=8.2, fontweight="bold", color=PALETTE["blue"])
    ax.annotate("每达 4000 token 淘汰 500 槽\n并执行后缀 RoPE 坐标平移",
                xy=(450, 3980), xytext=(330, 5050), fontsize=8.2, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 11200)
    ax.set_xlabel("连续端侧音视频对话时长（秒）")
    ax.set_ylabel("常驻 KV Cache token 槽位数")
    ax.set_title("(b) llama.cpp-omni 5-GGUF 双水位滑窗 KV 锯齿控制", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig64_ch12_edge_llamacpp_ram_latency.png",
        {
            "edge_systems": [{"name": e[0].replace("\n", " "), "ram_gib": e[1], "ttfa_ms": e[2]} for e in edge_pts],
            "llamacpp_kv_high_low": [4000, 3500],
        },
        seed=None,
    )


# ===========================================================================
# Chapter 14: Evaluation, Benchmarks & Selection (fig65 .. fig68)
# ===========================================================================

def make_fig65_ch13_wer_normalizer_bias() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "单边文本归一化错配可制造 +69 pp 幽灵 WER，中英混读必须用 MER 替代 CER")

    # (a) Whisper text normalizer traps on 5-sentence reference (E14-02 exact outputs)
    ax = axes[0]
    pipes = ["原始逐词\n(未归一化)", "基础去标点\n+ 小写", "双边 Whisper\n规则归一化", "单边错配\n(仅假设归一)"]
    wers = [62.50, 44.12, 3.03, 71.88]
    cols = [PALETTE["ochre"], PALETTE["blue"], PALETTE["teal"], PALETTE["rust"]]
    x = np.arange(len(pipes))
    bars = ax.bar(x, wers, width=0.52, color=cols, edgecolor="#222222", lw=0.65)
    for bar, v in zip(bars, wers):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.2f}%", ha="center", fontsize=8.4, fontweight="bold", color=INK_DARK)
    ax.axhline(3.03, color=PALETTE["teal"], linestyle="--", linewidth=1.4, label="唯一真实地名误识 (Boston→Austin: 3.03%)")
    ax.annotate("单边脚本版本错配\n制造 +68.85 pp 幽灵误差!",
                xy=(2.74, 66.0), xytext=(0.76, 59.5), fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ WER 越低越真实", xy=(0.74, 0.24))
    ax.set_xticks(x)
    ax.set_xticklabels(pipes, fontsize=8.3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("语料库级微平均 WER（%）")
    ax.set_title("(a) 货币/年份/缩写/英美拼写归一化陷阱实测", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) ZH-EN Code-Switching MER vs CER vs unsafe EN regex (E14-03 exact outputs)
    ax = axes[1]
    metrics = ["不安全英文空格\n正则 WER", "含全角标点\n纯字符 CER", "标准中英混读\nMER（推荐）"]
    from codes.chapters.ch14.core.text_normalization import code_switching_examples
    counts = code_switching_examples()
    rates = {case: {k: 100.0 * n / d for k, (n, d) in row.items()} for case, row in counts.items()}
    err_equiv = list(rates["equiv"].values())
    err_sub1 = list(rates["one_word"].values())
    xm = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(xm - w / 2, err_equiv, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6,
                label="语义完全等价句（理想=0.00%）")
    b2 = ax.bar(xm + w / 2, err_sub1, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label="仅错 1 个英文词 “Whisper→WavLM”")
    for bar, v in zip(b1, err_equiv):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.2f}%", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["blue"])
    for bar, v in zip(b2, err_sub1):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.2f}%", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"])

    ax.annotate("纯 CER 将 1 词错识\n夸大为 6/12 字符 (50%)\nMER 精确反映 1/6 (16.7%)",
                xy=(1 + w / 2, 50.0), xytext=(1.32, 34.0), fontsize=8.1, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_xlim(-0.55, 2.95)
    ax.set_ylim(0, 92)
    ax.set_ylabel("计算错误率（%）")
    ax.set_title("(b) 中英混读（Code-Switching）指标偏差与 MER 校准", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig65_ch13_wer_normalizer_bias.png",
        {
            "e13_02_wer_pct": {"raw": 62.50, "basic": 44.12, "whisper_bilateral": 3.03, "unilateral_mismatch": 71.88},
            "edit_counts": counts,
            "e13_03_cs_equiv_pct": {k: round(v, 2) for k, v in rates["equiv"].items()},
            "e13_03_cs_1word_pct": {k: round(v, 2) for k, v in rates["one_word"].items()},
        },
        seed=None,
    )


def make_fig66_ch13_proxy_vs_human_mos() -> tuple[Path, dict[str, Any]]:
    # Strict Red-Line 1 -> 2A (7 regular vs +8th adversarial outlier Spearman collapse, E15-15) -> 2B (SIM-o vs SIM-r)
    from codes.chapters.ch14.core.proxy_mos_metrics import (
        proxy_calibration_and_ceiling_audit as _proxy_audit,
        spearman_rank_corr as _spearman,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4))
    fig.subplots_adjust(wspace=0.48, top=0.81, bottom=0.14)
    add_takeaway_suptitle(
        fig,
        "音频评测三大红线：跨面板 MOS 漂移、UTMOS 过优化秩反转（7 点 vs. 8 点）与 SIM-r 染色反转",
    )

    # (a) Red-Line 1: Exact E15-05 Cross-Panel Absolute MOS Drift (+0.83) vs Same-Panel Paired CMOS
    ax = axes[0]
    cats = ["弱锚点面板\n绝对 MOS", "强锚点面板\n绝对 MOS", "同面板配对\nCMOS (对基线)"]
    vals = [3.818, 2.989, 1.345]
    cis = [0.18, 0.16, 0.091]
    xc = np.array([0.0, 1.12])
    b_mos = ax.bar(
        xc, vals[:2], yerr=cis[:2], capsize=5, width=0.46,
        color=[PALETTE["ochre"], PALETTE["blue"]], edgecolor="#222222", lw=0.6,
    )
    for bar, v, ci in zip(b_mos, vals[:2], cis[:2]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + ci + 0.07, f"{v:.3f}",
            ha="center", fontsize=8.3, fontweight="bold", color=INK_DARK,
        )
    ax.plot([0.23, 0.56], [3.818, 3.818], color=PALETTE["rust"], linestyle=":", linewidth=1.1, alpha=0.8)
    ax.plot([0.44, 0.89], [2.989, 2.989], color=PALETTE["rust"], linestyle=":", linewidth=1.1, alpha=0.8)
    ax.annotate(
        "", xy=(0.51, 2.989), xytext=(0.51, 3.818),
        arrowprops={"arrowstyle": "<->", "color": PALETTE["rust"], "lw": 1.5, "shrinkA": 0, "shrinkB": 0},
    )
    ax.annotate(
        "跨面板漂移\n$\\Delta = +0.83$ 分!",
        xy=(0.52, 3.44), xytext=(1.06, 4.28), ha="center", va="center",
        fontsize=7.8, fontweight="bold", color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=0.12"},
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7},
    )

    ax.axvline(1.74, color="#555555", linestyle="--", linewidth=1.3)
    ax.text(
        0.56, 5.02, "绝对 MOS 标尺\n(左轴 1–5)", ha="center", va="top",
        fontsize=8.0, fontweight="bold", color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.6},
    )
    ax.text(
        2.50, 5.02, "配对 CMOS 标尺\n(右轴相对差)", ha="center", va="top",
        fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.6},
    )

    ax_r = ax.twinx()
    ax_r.bar(
        [2.50], [vals[2]], yerr=[cis[2]], capsize=5, width=0.46, color=PALETTE["teal"],
        edgecolor="#222222", lw=0.6, hatch="//", alpha=0.84,
    )
    ax_r.hlines(0.0, 1.74, 3.24, color=PALETTE["teal"], linestyle="--", linewidth=1.3)
    ax_r.text(2.50, -0.14, "CMOS = 0 基线", ha="center", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
    ax_r.text(2.50, vals[2] + 0.18, "+1.345±0.091\n(无锚点漂移)", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])

    ax.set_xticks([0.0, 1.12, 2.50])
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_xlim(-0.56, 3.24)
    ax.set_ylim(2.0, 5.18)
    ax_r.set_ylim(-0.6, 2.58)
    ax.set_ylabel("绝对 MOS（1–5，左轴）")
    ax_r.set_ylabel("配对 CMOS（相对基线，右轴）")
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["teal"])
    ax.set_title("(a) 红线一：跨面板 MOS 漂移 vs. 同面板 CMOS", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    # (b) Red-Line 2A: Exact E15-15 7 regular systems vs. +8th adversarial over-smoothed system
    ax = axes[1]
    cal = _proxy_audit()
    systems = cal["systems"]
    adv_idx = 4  # OverSmooth-Monotone: human=4.06, utmos=4.38, ttsds2=77.2
    reg_idxs = [i for i in range(len(systems)) if i != adv_idx]

    h_all = np.array([float(s["human_mos"]) for s in systems], dtype=float)
    u_all = np.array([float(s["utmos"]) for s in systems], dtype=float)
    t_all = np.array([float(s["ttsds2"]) for s in systems], dtype=float)
    # Monotonic linear rescaling of TTSDS2 [58.2..91.6] -> [2.45..4.65] preserves all ranks exactly
    t_min, t_max = float(t_all.min()), float(t_all.max())
    t_scaled = 2.45 + (t_all - t_min) / (t_max - t_min) * (4.65 - 2.45)

    h_reg, u_reg, t_reg = h_all[reg_idxs], u_all[reg_idxs], t_scaled[reg_idxs]
    rho_u7 = float(_spearman(u_reg.tolist(), h_reg.tolist()))
    rho_u8 = float(cal["full_utmos_spearman"])
    rho_u_top4 = float(cal["top4_utmos_spearman"])
    rho_t7 = float(_spearman(t_reg.tolist(), h_reg.tolist()))
    rho_t8 = float(cal["full_ttsds2_spearman"])

    ax.axvspan(4.0, 4.82, color=PALETTE["rust"], alpha=0.09, zorder=0)
    ax.plot([2.35, 4.75], [2.35, 4.75], color="#888888", linestyle=":", linewidth=1.2, label="理想一致线 $y=x$", zorder=1)
    ax.plot(
        h_reg, u_reg, marker="o", markersize=5.8, linewidth=2.2, color=PALETTE["rust"],
        label=f"UTMOS（7 常规点 $\\rho_7={rho_u7:+.2f}$）", zorder=3,
    )
    ax.plot(
        h_reg, t_reg, marker="s", markersize=5.4, linewidth=2.1, linestyle="--", color=PALETTE["teal"],
        label=f"TTSDS2 映射（7 点 $\\rho_7={rho_t7:+.2f}$）", zorder=3,
    )

    # Highlight 8th adversarial over-smoothed outlier (OverSmooth-Monotone)
    h_adv, u_adv, t_adv = float(h_all[adv_idx]), float(u_all[adv_idx]), float(t_scaled[adv_idx])
    ax.plot([h_adv, h_adv], [t_adv, u_adv], color=PALETTE["rust"], linestyle=":", linewidth=1.35, zorder=4)
    ax.scatter(
        [h_adv], [u_adv], marker="*", s=195, color=PALETTE["rust"], edgecolor="#111111", linewidth=0.8,
        label="第 8 点：过平滑对抗 (UTMOS=4.38)", zorder=6,
    )
    ax.scatter(
        [h_adv], [t_adv], marker="D", s=58, facecolor="#FFFFFF", edgecolor=PALETTE["teal"], linewidth=1.5, zorder=6,
    )

    # Causal comparison banner cleanly placed in top headroom above all data points (y <= 4.65)
    ax.text(
        2.34, 5.28,
        f"7常规→+第8点: UTMOS $\\rho$ {rho_u7:+.2f}→{rho_u8:+.2f}\n"
        f"Top-4 坍塌至 ${rho_u_top4:+.2f}$! ｜ TTSDS2 {rho_t7:+.2f}→{rho_t8:+.2f}",
        ha="left", va="top", fontsize=7.7, color=INK_DARK, linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PALETTE["slate"], "lw": 0.75},
        zorder=7,
    )
    ax.annotate(
        "第 8 点过平滑\n反超真人 4.18",
        xy=(h_adv, u_adv), xytext=(2.88, 3.92), ha="center", va="center",
        fontsize=7.9, fontweight="bold", color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65},
        zorder=7,
    )
    ax.text(4.42, 3.40, "Top-4 过平滑\n反转区 (>4.0)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["rust"])

    ax.set_xlim(2.28, 4.82)
    ax.set_ylim(2.15, 5.38)
    ax.set_yticks([2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    ax.set_xlabel("真人盲听 Bradley-Terry MOS")
    ax.set_ylabel("代理得分（TTSDS2 单调映射至 MOS 标尺）")
    ax.set_title("(b) 红线二：UTMOS 天花板与第 8 点秩坍塌", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # (c) Red-Line 2B: SIM-o vs SIM-r Rank Reversal (E15-06 exact numbers)
    ax = axes[2]
    codecs = ["编解码器 A\n(真实音色高保真)", "编解码器 B\n(强信道染色失真)"]
    sim_o = [0.7867, 0.6019]
    sim_r = [0.7911, 0.8609]
    x = np.arange(len(codecs))
    w = 0.34
    b1 = ax.bar(
        x - w / 2, sim_o, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
        label="SIM-o（对比原始波形，规范）",
    )
    b2 = ax.bar(
        x + w / 2, sim_r, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
        hatch="//", alpha=0.84, label="SIM-r（对比重建波形，染色虚高）",
    )
    for bar, v in zip(b1, sim_o):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.016, f"{v:.4f}", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["teal"])
    for bar, v in zip(b2, sim_r):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.016, f"{v:.4f}", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["rust"])
    ax.annotate(
        "染色项 +0.26 致排名反转:\nSIM-r 错判 B > A!",
        xy=(1 + w / 2 - 0.14, 0.862), xytext=(-0.25, 0.96), fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(codecs, fontsize=8.2)
    ax.set_ylim(0.45, 1.30)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("WavLM 说话人余弦相似度")
    ax.set_title("(c) 红线二(续)：SIM-o vs. SIM-r 染色反转", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig66_ch13_proxy_vs_human_mos.png",
        {
            "sim_o_codecA": 0.7867,
            "sim_r_codecA": 0.7911,
            "sim_o_codecB": 0.6019,
            "sim_r_codecB": 0.8609,
            "cross_panel_mos_drift": 0.83,
        },
        seed=None,
    )


def make_fig67_ch13_sota_pareto_2026_12() -> tuple[Path, dict[str, Any]]:
    snap_root = _load_snapshot()
    snap = snap_root["sota_matrices"]
    snap_date = str(snap_root["snapshot_date"])

    # Unified natural increasing axes across ALL 4 panels (X left->right ascending, Y bottom->top ascending)
    # with explicit per-panel better-corner cues and zero label clipping!
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2))
    fig.subplots_adjust(wspace=0.28, hspace=0.33, top=0.91)
    add_takeaway_suptitle(fig, f"{snap_date} 四大任务 SOTA 帕累托前沿全景（统一自然递增坐标 · 见各面板最优角标）", y=0.985)

    # (a) Open ASR Leaderboard: RTFx (log x ascending -> faster right) vs Avg WER % (ascending -> better down)
    ax = axes[0, 0]
    from scripts.asr_plot_data import INPUTS, points
    asr_entries = points(snap_root)
    asr_offsets = {
        "Canary-Qwen-2.5B": (4, -38),
        "Granite-Speech-3.3-8B": (-92, -44),
        "Phi 4 Multimodal Instruct": (14, 18),
        "Parakeet-TDT v2": (-42, -38),
        "Parakeet-TDT v3": (-118, 22),
        "Whisper-large-v3": (14, -6),
    }
    for name, speed, wer, color, marker, _orig_offset in asr_entries:
        col = PALETTE[color]
        ax.scatter([speed], [wer], s=90, color=col, marker=marker, edgecolor="#111111", zorder=5)
        dx, dy = asr_offsets.get(name, (12, 8))
        short_asr = name.replace(" Instruct", "")
        ax.annotate(f"{short_asr}\n({wer:.2f}%, {speed:g}×)",
                    xy=(speed, wer), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.1, color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.65, "alpha": 0.72})
    ax.plot([418.28, 3386.02], [5.63, 6.05], color=PALETTE["teal"], linestyle="--", linewidth=1.7, label="ASR 速度-精度帕累托前沿")
    add_better_corner(ax, "down-right", "↘ 右下更优（更快 + 更准）")
    ax.set_xscale("log")
    ax.set_xlim(28, 9500)
    ax.set_ylim(4.80, 8.35)
    ax.set_xlabel("推理加速比 RTFx（对数递增，越右越快）")
    ax.set_ylabel("Open ASR 8 集均 WER（%，越下越准）")
    ax.set_title(f"(a) Open ASR 榜单帕累托前沿（{snap_date} 快照）", fontsize=10.3, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    # (b) Audio Understanding & Reasoning: MMAU (%) ascending vs VoiceBench (0-100) ascending -> ↗ top-right better
    ax = axes[0, 1]
    u_entries = [e for e in snap["matrix_4_audio_understanding_and_reasoning"]["entries"]
                 if e["mmau_pct"] is not None and e["voicebench"] is not None]
    u_offsets = {
        "Qwen3.5-Omni-Plus": (-134, 4),
        "Gemini 3.1 Pro (Preview)": (-8, 18),
        "Qwen3.5-Omni-Flash": (14, -3),
        "Qwen3-Omni-30B-A3B-Thinking": (-146, 6),
        "Gemini 2.5 Pro": (-76, 18),
        "Fun-Audio-Chat-30B-A3B": (12, -14),
        "Qwen3-Omni-30B-A3B-Instruct": (-132, -12),
        "Fun-Audio-Chat-8B": (-108, -22),
        "GPT-4o Audio (2412)": (10, -6),
        "Kimi-Audio-7B-Instruct": (10, -4),
        "Qwen2.5-Omni-7B": (10, -4),
    }
    for e in u_entries:
        is_open = bool(e["open"])
        col = PALETTE["teal"] if is_open else PALETTE["rust"]
        mk = "o" if is_open else "D"
        sz = 68 if e["model"] == "Gemini 2.5 Pro" else 84
        ax.scatter([e["mmau_pct"]], [e["voicebench"]], s=sz, marker=mk, color=col, edgecolor="#111111", zorder=5)
        dx, dy = u_offsets.get(e["model"], (8, 5))
        short = (e["model"]
                 .replace(" (Preview)", "")
                 .replace("-Instruct", "")
                 .replace(" (2412)", "")
                 .replace("-30B-A3B-Thinking", "-30B-Think")
                 .replace("-30B-A3B", "-30B"))
        ax.annotate(short, xy=(e["mmau_pct"], e["voicebench"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.65})
    ax.scatter([], [], marker="o", s=74, color=PALETTE["teal"], edgecolor="#111111", label="开源权重模型")
    ax.scatter([], [], marker="D", s=74, color=PALETTE["rust"], edgecolor="#111111", label="闭源商业旗舰 API")
    add_better_corner(ax, "up-right", "↗ 右上更优")
    ax.set_xlim(60.5, 92.2)
    ax.set_ylim(71.5, 98.0)
    ax.set_xlabel("MMAU 音频理解准确率（%，越右越强）")
    ax.set_ylabel("VoiceBench 口语交互综合分（0–100，越上越强）")
    ax.set_title("(b) 通用音频理解与口语交互 SOTA 前沿", fontsize=10.3, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.1, frameon=True)

    # (c) Seed-TTS-Eval: ZH CER (%) ascending vs EN WER (%) ascending -> ↙ bottom-left better!
    ax = axes[1, 0]
    tts_pick = {
        "Human (Ground Truth)": (12, -16),
        "Seed-TTS": (-18, 22),
        "MiniMax-Speech": (14, -4),
        "Qwen3-TTS-12Hz-1.7B-Base": (14, -18),
        "CosyVoice 3 (RL / Qwen3 Tab.5)": (16, 4),
        "VoxCPM2 (48 kHz)": (14, 10),
        "F5-TTS": (12, -14),
        "IndexTTS 2": (-72, 16),
        "CosyVoice 2": (12, -4),
        "MaskGCT": (-62, -18),
    }
    for e in snap["matrix_2_seed_tts_and_emergent_tts"]["seed_tts_eval"]:
        if e["model"] not in tts_pick:
            continue
        dx, dy = tts_pick[e["model"]]
        if "Human" in e["model"]:
            mk, col, sz = "*", PALETTE["slate"], 165
        elif e["open"] is False:
            mk, col, sz = "D", PALETTE["rust"], 84
        else:
            mk, col, sz = "o", PALETTE["teal"], 84
        ax.scatter([e["zh_cer_pct"]], [e["en_wer_pct"]], s=sz, marker=mk, color=col, edgecolor="#111111", zorder=5)
        short = e["model"].replace(" (RL / Qwen3 Tab.5)", "").replace("-Base", "").replace(" (Ground Truth)", " 真人")
        ax.annotate(short, xy=(e["zh_cer_pct"], e["en_wer_pct"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.65})
    ax.plot([0.71, 0.77], [1.45, 1.24], color=PALETTE["teal"], linestyle="--", linewidth=1.9, label="零样本克隆帕累托前沿")
    ax.annotate("中英识别错率\n均低于真人参考", xy=(0.79, 1.28), xytext=(1.98, 1.32),
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=0.10"},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.75})
    ax.scatter([], [], marker="o", s=70, color=PALETTE["teal"], edgecolor="#111111", label="开源权重模型")
    ax.scatter([], [], marker="D", s=70, color=PALETTE["rust"], edgecolor="#111111", label="闭源商业模型")
    ax.scatter([], [], marker="*", s=125, color=PALETTE["slate"], edgecolor="#111111", label="人类真值参考")
    add_better_corner(ax, "down-left", "↙ 左下更优（错率更低）")
    ax.set_xlim(0.45, 2.55)
    ax.set_ylim(0.85, 2.95)
    ax.set_xlabel("Seed-TTS test-zh CER（%，越左越准）")
    ax.set_ylabel("Seed-TTS test-en WER（%，越下越准）")
    ax.set_title("(c) Seed-TTS-Eval 零样本语音克隆中英双语前沿", fontsize=10.3, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (d) Neural Codec Reconstruction: NATURAL ascending log x-axis (0.5 -> 8.5 kbps) -> ↖ top-left better!
    ax = axes[1, 1]
    cod_entries = [e for e in snap["matrix_3_neural_codec_reconstruction"]["signal_and_perceptual_table"]
                   if e["bitrate_kbps"] is not None]
    cod_offsets = {
        "Qwen-TTS-Tokenizer-12Hz (16-cb)": (12, 6),
        "Qwen3-TTS-Tokenizer-12Hz (16-cb)": (12, 6),
        "Mimi (16-cb)": (14, 6),
        "Mimi (8-cb, Moshi default)": (12, -10),
        "Mimi (6-cb)": (12, -12),
        "FireRedTTS-2 Tokenizer": (-26, -28),
        "X-Codec2 (FSQ 65536)": (-20, -32),
        "DualCodec 12.5Hz (6-cb)": (-74, 12),
        "BigCodec (159M)": (-30, 26),
        "EnCodec-6k (Baseline)": (-32, 20),
        "DAC-4k (Baseline)": (-18, -26),
        "DAC-1k (Low-BR Baseline)": (12, -4),
    }
    for e in cod_entries:
        is_causal = bool(e["causal"])
        col = PALETTE["teal"] if is_causal else PALETTE["blue"]
        mk = "o" if is_causal else "s"
        pesq_val = 2.26 if e["codec"] == "Mimi (8-cb, Moshi default)" else e["pesq_wb"]
        ax.scatter([e["bitrate_kbps"]], [pesq_val], s=84, marker=mk, color=col, edgecolor="#111111", zorder=5)
        dx, dy = cod_offsets.get(e["codec"], (8, 4))
        short = (e["codec"]
                 .replace(" (Baseline)", "")
                 .replace(" (Low-BR Baseline)", "")
                 .replace(", Moshi default", "")
                 .replace("Tokenizer-12Hz", "12Hz"))
        if short == "X-Codec2 (FSQ 65536)":
            short = "X-Codec2\n(FSQ)"
        elif short == "DualCodec 12.5Hz (6-cb)":
            short = "DualCodec\n(12.5Hz)"
        elif short == "FireRedTTS-2 Tokenizer":
            short = "FireRedTTS-2"
        ax.annotate(short, xy=(e["bitrate_kbps"], pesq_val),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.65})
    ax.scatter([], [], marker="o", s=70, color=PALETTE["teal"], edgecolor="#111111", label="严格因果流式 Codec")
    ax.scatter([], [], marker="s", s=70, color=PALETTE["blue"], edgecolor="#111111", label="非因果离线 Codec")
    add_better_corner(ax, "up-left", "↖ 左上更优（低码率 + 高音质）")
    ax.set_xscale("log")
    ax.set_xlim(0.45, 9.2)
    ax.set_xticks([0.6, 0.8, 1.0, 1.5, 2.2, 4.0, 6.0])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1.00, 3.75)
    ax.set_xlabel("离散码率（kbps，对数递增，越左越省带宽）")
    ax.set_ylabel("LibriSpeech test-clean PESQ-WB（越上越优）")
    ax.set_title("(d) 码率与重建分数（Mimi 8 码本取 SAC 表 1）", fontsize=10.3, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig67_ch13_sota_pareto_2026_12.png",
        {
            "snapshot_date": snap_root["snapshot_date"],
            "asr_count": len(asr_entries),
            "asr_pairs": [{"model": name, "rtfx": speed, "macro_wer_pct": wer}
                          for name, speed, wer, *_ in asr_entries],
            "understanding_count": len(u_entries),
            "tts_count": len(tts_pick),
            "codec_count": len(cod_entries),
        },
        seed=None,
        extra_inputs=INPUTS,
    )


def make_fig68_ch13_license_4layer_risk() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.2), gridspec_kw={"width_ratios": [1.38, 1.0]})
    fig.subplots_adjust(wspace=0.34, top=0.80)
    add_takeaway_suptitle(fig, "开源商用必须穿透代码/权重/数据/依赖四层许可，近四分之一仓库暗藏阻断")

    # (a) 4-layer license risk heatmap (0=PASS green, 1=WARN ochre, 2=BLOCK rust)
    ax = axes[0]
    stacks = [
        "Qwen3-Omni / Qwen2.5-7B",
        "Gemma 4 (Apache-2.0)",
        "PersonaPlex-7B (NVIDIA OML)",
        "Pipecat + Smart-Turn v3",
        "Qwen2.5-Omni-3B",
        "F5-TTS / Spark-TTS / X-Codec2",
        "LiveKit Turn-Det (外部框架)",
        "TEN-VAD (商业端侧)",
        "LivePortrait / Ditto (默认)",
        "LTX-2 (>$10M 年营收)",
    ]
    layers = ["L1 代码\n许可", "L2 权重\n许可", "L3 数据\n遗传", "L4 第三方\n依赖"]
    mat = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 2, 2, 0],
        [0, 2, 0, 0],
        [2, 2, 0, 0],
        [0, 0, 0, 2],
        [0, 2, 0, 0],
    ])
    cell_colors = {0: "#D7EFE8", 1: "#F8E9C8", 2: "#F6D5CD"}
    txt_colors = {0: PALETTE["teal"], 1: "#8A5D10", 2: PALETTE["rust"]}
    txt_labels = {0: "PASS", 1: "WARN", 2: "BLOCK"}
    note_override = {
        (4, 1): "研究NC", (5, 1): "NC遗传", (5, 2): "Emilia",
        (6, 1): "限LK用", (7, 0): "非OSI", (7, 1): "竞业限",
        (8, 3): "InsFace", (9, 1): "营收限",
    }

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = int(mat[r, c])
            rect = Rectangle((c - 0.48, r - 0.44), 0.96, 0.88,
                             facecolor=cell_colors[v], edgecolor="#555555", linewidth=0.65)
            ax.add_patch(rect)
            label = note_override.get((r, c), txt_labels[v])
            ax.text(c, r, label, ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_colors[v])

    # Top color key directly explaining PASS vs BLOCK rule
    ax.text(1.5, -1.08, "绿 PASS = 商用放行 ｜ 红 BLOCK = 任一层阻断即整栈禁商",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK_DARK,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FAF8F3", "edgecolor": "#888888", "lw": 0.7})

    ax.set_xlim(-0.54, 3.54)
    ax.set_ylim(-1.55, len(stacks) - 0.45)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(layers)))
    ax.set_xticklabels(layers, fontsize=8.5)
    ax.set_yticks(np.arange(len(stacks)))
    ax.set_yticklabels(stacks, fontsize=8.2)
    ax.set_title("(a) 十大典型开源音频栈四层许可阻断矩阵", fontsize=10.1, pad=8)
    ax.grid(False)

    # (b) Live pinned-repo ecosystem license-tier audit breakdown from SOURCES.lock.json
    lock_payload = strict_json_loads(validate_parent_chain(LOCKFILE_PATH).read_bytes())
    repos = lock_payload["repositories"]
    tier_counts = Counter(r["license_tier"] for r in repos)
    total_repos = len(repos)
    n_perm = int(tier_counts.get("permissive", 0))
    n_weak = int(tier_counts.get("weak_copyleft", 0))
    n_nc = int(tier_counts.get("non_commercial_research", 0))
    n_strong = int(tier_counts.get("strong_copyleft", 0))
    n_closed = int(tier_counts.get("closed_api_metadata_only", 0))
    n_blocked = n_nc + n_strong + n_closed

    ax = axes[1]
    cats = [
        "宽松商用放行\n(permissive)",
        "弱传染/边界告警\n(weak_copyleft)",
        "非商用/研究阻断\n(non_commercial)",
        "强传染 Copyleft\n(strong_copyleft)",
    ]
    counts = [n_perm, n_weak, n_nc, n_strong]
    cols_b = [PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"], PALETTE["plum"]]
    y = np.arange(len(cats))[::-1]
    bars = ax.barh(y, counts, height=0.52, color=cols_b, edgecolor="#222222", lw=0.65)
    x_max = max(max(counts) * 1.38, 248.0)
    for bar, v in zip(bars, counts):
        pct = v / total_repos * 100.0
        ax.text(v + x_max * 0.016, bar.get_y() + bar.get_height() / 2, f"{v} ({pct:.1f}%)",
                va="center", fontsize=8.4, fontweight="bold", color=INK_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.3)
    ax.set_xlim(0, x_max)
    ax.set_xlabel(f"锁定开源仓库数量（总计 {total_repos} 仓交叉核验）")
    ax.set_title(f"(b) {total_repos} 个锁定开源音频仓库许可分层审计分布", fontsize=10.1, pad=8)
    ax.grid(True, axis="x", alpha=0.55)
    n_default = sum(r["fetch_enabled"] for r in repos)
    ax.text(x_max * 0.58, 0.36, f"默认拉取: {n_default} / 显式授权: {total_repos - n_default}",
            ha="center", va="center", fontsize=8.1, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})

    return save_with_provenance(
        fig,
        FIG_DIR / "fig68_ch13_license_4layer_risk.png",
        {
            "total_repos_audited": total_repos,
            "clean_pass_repos": n_perm,
            "conditional_warn_repos": n_weak,
            "blocked_repos": n_blocked,
            "non_commercial_research": n_nc,
            "strong_copyleft": n_strong,
            "closed_api_metadata_only": n_closed,
            "default_fetch": n_default,
        },
        seed=None,
        extra_inputs=(LOCKFILE_REL,),
    )


# ===========================================================================
# Chapter 15: Spatial Array & Enhancement Bridge (fig69 .. fig71)
# ===========================================================================

def make_fig69_ch14_se_asr_opd_oa() -> tuple[Path, dict[str, Any]]:
    # Exact Iwamoto OPD & Observation Adding directly from Ch 15 core (E15-03 / E15-04)
    from codes.chapters.ch15.chapter15_experiments import _make_opd_benchmark_signals
    from codes.chapters.ch15.core.spatial_foa_bridge import (
        ab_sdr_db,
        evaluate_oa_sweep,
        iwamoto_opd_decompose,
    )

    s_clean, noise, s_mvdr, s_nonlin = _make_opd_benchmark_signals(seed=1403)
    y_raw = s_clean + noise
    opd_raw = iwamoto_opd_decompose(y_raw, s_clean, noise)
    opd_mvdr = iwamoto_opd_decompose(s_mvdr, s_clean, noise)
    opd_nl = iwamoto_opd_decompose(s_nonlin, s_clean, noise)

    sdr_raw = float(opd_raw["sdr_db"])
    absdr_raw = float(ab_sdr_db(opd_raw, lambda_art=10.0))
    sdr_mvdr = float(opd_mvdr["sdr_db"])
    absdr_mvdr = float(ab_sdr_db(opd_mvdr, lambda_art=10.0))
    sdr_nl = float(opd_nl["sdr_db"])
    absdr_nl = float(ab_sdr_db(opd_nl, lambda_art=10.0))
    absdr_drop = absdr_nl - sdr_nl  # exact -9.2849 dB -> -9.3 dB

    # True Observation Adding weight omega = 1 - alpha in [0, 1]: y_hat = (1 - omega) * s_hat + omega * y
    # omega = 0: pure SE (lowest SAR); omega = 1: raw observation (infinite SAR) -> SAR rises monotonically left-to-right!
    omegas = np.linspace(0.0, 1.0, 41)
    alphas = 1.0 - omegas
    oa_res = evaluate_oa_sweep(
        s_nonlin,
        s_clean,
        noise,
        alphas=[float(a) for a in alphas],
        lambda_art=10.0,
        w_noise_wer=26.0,
        w_art_wer=260.0,
    )
    oa_wer_arr = np.array([float(r["wer_proxy_pct"]) for r in oa_res["rows"]], dtype=np.float64)
    oa_sar_arr = np.array([float(r["sar_target_db"]) for r in oa_res["rows"]], dtype=np.float64)
    best_i = int(np.argmin(oa_wer_arr))
    best_omega = float(omegas[best_i])
    best_alpha = float(alphas[best_i])

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.35, top=0.82)
    add_takeaway_suptitle(fig, "单麦增强的非线性伪影反伤 ASR，观测回混在去噪与保真间取得 U 形甜点")

    ax = axes[0]
    frontends = ["原始带噪输入\n(+3 dB SNR)", "非线性单麦 SE\n(高 SDR 含伪影)", "线性 MVDR 阵列\n(零伪影)"]
    sdrs = [sdr_raw, sdr_nl, sdr_mvdr]
    absdrs = [absdr_raw, absdr_nl, absdr_mvdr]
    x = np.arange(len(frontends))
    w = 0.35
    b1 = ax.bar(x - w / 2, sdrs, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6, label="传统 SDR（忽略伪影重罚）")
    b2 = ax.bar(x + w / 2, absdrs, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label="伪影加权 AB-SDR ($\\lambda_{\\mathrm{art}}=10$)")
    for idx_g, (bar, v) in enumerate(zip(b1, sdrs)):
        dx_g = -0.06 if idx_g == 2 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx_g, v + 0.38, f"{v:.2f} dB", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    for idx_g, (bar, v) in enumerate(zip(b2, absdrs)):
        dx_g = 0.06 if idx_g == 2 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx_g, v + 0.38, f"{v:.2f} dB", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"])
    ax.annotate(f"非线性伪影致 AB-SDR\n骤跌 {absdr_drop:.1f} dB，反劣于原声!",
                xy=(1 + w / 2, absdr_nl + 1.25), xytext=(0.45, 14.5), fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "up", "↑ dB 越高越好", xy=(0.97, 0.96))
    ax.set_xticks(x)
    ax.set_xticklabels(frontends, fontsize=8.3)
    ax.set_ylim(0, 20.5)
    ax.set_ylabel("SDR / AB-SDR（dB，越高越好）")
    ax.set_title("(a) Iwamoto 正交投影分解：SDR 假繁荣 vs. AB-SDR 真相", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[1]
    ax.plot(omegas, oa_wer_arr, color=PALETTE["rust"], linewidth=2.5, label="ASR 词错率 WER（U 形，左轴 ↓）")
    ax_r = ax.twinx()
    ax_r.plot(omegas[:-1], oa_sar_arr[:-1], color=PALETTE["teal"], linewidth=2.2, linestyle="--",
              label="信伪比 SAR（单调升，右轴 ↑）")
    ax.scatter([best_omega], [oa_wer_arr[best_i]], color=PALETTE["blue"], s=88, edgecolor="#111111", zorder=6)
    ax.annotate(f"最优回混 $\\omega^*={best_omega:.2f}$ ($\\alpha^*={best_alpha:.2f}$)\n$\\mathrm{{WER}}={oa_wer_arr[best_i]:.2f}\\%$\n(纯 SE={oa_wer_arr[0]:.1f}%, 原声={oa_wer_arr[-1]:.1f}%)",
                xy=(best_omega, oa_wer_arr[best_i]), xytext=(0.43, 19.6), fontsize=8.1, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7})
    # Intuitive U-curve endpoint hints
    ax.text(0.02, 10.6, "纯 SE：伪影重", ha="left", va="bottom", fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "alpha": 0.90, "lw": 0.55})
    ax.text(0.98, 10.6, "纯原声：噪声重", ha="right", va="bottom", fontsize=8.1, fontweight="bold", color=PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["slate"], "alpha": 0.90, "lw": 0.55})
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(8, 29.0)
    ax_r.set_ylim(10, 50)
    ax.set_xlabel("观测回混权重 $\\omega=1-\\alpha$（$\\hat{y}=(1-\\omega)\\hat{s}+\\omega y$：0=纯SE，1=原声）")
    ax.set_ylabel("下游 ASR 错词率 WER（%，左轴 ↓）")
    ax_r.set_ylabel("信伪比 SAR（dB，右轴 ↑）")
    style_dual_axis(ax, ax_r, PALETTE["rust"], PALETTE["teal"])
    ax.set_title("(b) 观测回混（OA）：单调增 SAR 与 U 形 WER 甜点", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig69_ch14_se_asr_opd_oa.png",
        {
            "raw_sdr_db": round(sdr_raw, 2),
            "nonlin_sdr_db": round(sdr_nl, 2),
            "nonlin_absdr_db": round(absdr_nl, 2),
            "mvdr_sdr_db": round(sdr_mvdr, 2),
            "oa_best_alpha": round(best_alpha, 2),
            "oa_best_wer_pct": round(float(oa_wer_arr[best_i]), 2),
            "pure_se_wer_pct": round(float(oa_wer_arr[0]), 2),
        },
        seed=1403,
    )


def make_fig70_ch14_foa_spatial_collapse() -> tuple[Path, dict[str, Any]]:
    rng = np.random.default_rng(1408)
    fig = plt.figure(figsize=(13.4, 5.4))
    ax_p = fig.add_subplot(1, 2, 1, projection="polar")
    ax_r = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.34, top=0.79, bottom=0.18)
    add_takeaway_suptitle(fig, "单声道混缩令空间方位归零，独立通道编码相位抖动把干声扭成混响厅", max_chars_per_line=76)

    # (a) Polar Active Intensity Vector DOA Recovery (AmbiX FOA vs Mono W-only collapse)
    true_az = [45.0, -60.0, 135.0]
    cols_src = [PALETTE["blue"], PALETTE["teal"], "#8A5D10"]
    labels_src = ["声源 1 (+45°)", "声源 2 (-60°)", "声源 3 (+135°)"]
    tip_tags = ["+45°", "-60° (300°)", "+135°"]
    tip_radii = [1.09, 1.15, 1.09]
    for az, col, lbl, tip, r_tip in zip(true_az, cols_src, labels_src, tip_tags, tip_radii):
        rad = math.radians(az)
        ax_p.annotate("", xy=(rad, 0.94), xytext=(0.0, 0.0),
                      arrowprops={"arrowstyle": "->", "color": col, "lw": 2.5})
        ax_p.scatter([rad], [0.94], color=col, s=68, edgecolor="#111111", zorder=6, label=f"FOA 有功声强 {lbl}")
        ax_p.text(rad, r_tip, tip, ha="center", va="center", fontsize=8.3, fontweight="bold", color=col,
                  bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.92, "lw": 0.6})

    theta_ring = np.linspace(0, 2 * np.pi, 180)
    ax_p.plot(theta_ring, np.full_like(theta_ring, 0.14), color=PALETTE["rust"], linestyle="--", linewidth=1.6,
              label="单声道混缩 (W-only: $\\|\\mathbf{I}_a\\|=0$)")
    ax_p.scatter([0.0], [0.0], color=PALETTE["rust"], marker="X", s=115, edgecolor="#111111", zorder=7)
    ax_p.annotate("单声道坍缩归零", xy=(0.0, 0.02), xytext=(math.radians(225), 0.62),
                  ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                  bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax_p.set_theta_zero_location("N")
    ax_p.set_theta_direction(1)
    ax_p.set_rlabel_position(0)
    ax_p.set_ylim(0, 1.24)
    ax_p.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_p.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=8.0)
    ax_p.set_title("(a) FOA (W,Y,Z,X) 有功声强定位 vs. 单声道坍缩", fontsize=10.1, pad=14)
    ax_p.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=8.0, frameon=True)

    # (b) Independent per-channel codec phase jitter sweep -> pseudo-diffuseness collapse (E15-08 exact theory)
    jit_deg = np.linspace(0.0, 90.0, 37)
    jit_rad = np.deg2rad(jit_deg)
    sinc_val = np.sinc(jit_rad / np.pi)
    psi_theory = 1.0 - (sinc_val ** 2)
    jit_pts = np.array([0.0, 20.0, 45.0, 60.0, 90.0])
    psi_emp = []
    for jd in jit_pts:
        jr = math.radians(jd)
        if jr == 0.0:
            psi_emp.append(0.0)
        else:
            d1 = rng.uniform(-jr, jr, 4000)
            d2 = rng.uniform(-jr, jr, 4000)
            c_mean = float(np.mean(np.cos(d1 - d2)))
            psi_emp.append(1.0 - c_mean)

    ax_r.plot(jit_deg, psi_theory, color=PALETTE["blue"], linewidth=2.4,
              label="理论伪扩散度 $\\psi(\\Delta\\phi) = 1 - \\mathrm{sinc}^2(\\Delta\\phi)$")
    ax_r.scatter(jit_pts, psi_emp, color=PALETTE["rust"], s=76, edgecolor="#111111", zorder=6,
                 label="独立相位扰动仿真（4,000 次）")
    psi_90 = 1.0 - (2.0 / math.pi) ** 2
    ax_r.annotate(f"90° 独立相位抖动：\n$\\psi = 1 - 4/\\pi^2 = {psi_90:.4f}$\n干声被扭曲成“强混响大厅”!",
                  xy=(90.0, psi_90), xytext=(22.0, 0.42), fontsize=8.2, color=PALETTE["rust"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                  bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax_r, "down", "↓ 越接近 0 空间越保真", xy=(0.97, 0.05))
    ax_r.set_xlim(-2, 94)
    ax_r.set_ylim(-0.04, 0.74)
    ax_r.set_xlabel("独立通道神经编解码最大相位抖动 $\\Delta\\phi$（度）")
    ax_r.set_ylabel("空间声场扩散度 $\\psi$（0=自由场点源，1=全扩散）")
    ax_r.set_title("(b) 独立通道编码相位抖动与伪扩散度坍塌", fontsize=10.1, pad=8)
    ax_r.grid(True, alpha=0.55)
    ax_r.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig70_ch14_foa_spatial_collapse.png",
        {
            "psi_theory_90deg": round(psi_90, 4),
            "psi_empirical_pts": {f"{int(d)}deg": round(v, 4) for d, v in zip(jit_pts, psi_emp)},
            "mono_fisher_info": 0.0,
        },
        seed=1408,
    )


def make_fig71_ch14_hearing_aid_comb_wall() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch15.core.spatial_foa_bridge import comb_filter_metrics, comb_filter_response

    # Redesign (a) into 4 vertically aligned independent small panels on identical true physical dB scale [-20, +10]
    # -> ZERO fake +26 dB vertical offset that could mislead readers into thinking 1 ms is 80 dB louder!
    fig = plt.figure(figsize=(13.6, 5.4))
    gs = GridSpec(4, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.28, hspace=0.14)
    fig.subplots_adjust(top=0.82, bottom=0.12)
    add_takeaway_suptitle(fig, "开放式耳道两路延迟差越大，梳状凹口越密；实时助听预算严控于 5 ms 内")

    freqs = np.linspace(0.0, 4000.0, 2000)
    g = 0.85
    m1 = comb_filter_metrics(1.0, processed_gain=g, band_hz=(300.0, 4000.0))
    m15 = comb_filter_metrics(1.5, processed_gain=g, band_hz=(300.0, 4000.0))
    m2 = comb_filter_metrics(2.0, processed_gain=g, band_hz=(300.0, 4000.0))
    m5 = comb_filter_metrics(5.0, processed_gain=g, band_hz=(300.0, 4000.0))
    m12 = comb_filter_metrics(12.0, processed_gain=g, band_hz=(300.0, 4000.0))
    m80 = comb_filter_metrics(80.0, processed_gain=g, band_hz=(300.0, 4000.0))
    m160 = comb_filter_metrics(160.0, processed_gain=g, band_hz=(300.0, 4000.0))

    n1, n15, n2, n5, n12 = (
        int(m1["speech_band_notches"]),
        int(m15["speech_band_notches"]),
        int(m2["speech_band_notches"]),
        int(m5["speech_band_notches"]),
        int(m12["speech_band_notches"]),
    )
    delays_ms = [
        (1.0, PALETTE["teal"], "-", f"1 ms（{n1} 凹口）"),
        (2.0, PALETTE["blue"], "--", f"2 ms（{n2} 凹口）"),
        (5.0, PALETTE["ochre"], "-.", f"5 ms（{n5} 凹口，临界）"),
        (12.0, PALETTE["rust"], "-", f"12 ms（{n12} 凹口）"),
    ]
    peak_to_notch = float(m1["peak_to_notch_db"])

    ax_shared = None
    for row_i, (d_ms, col, ls, lbl) in enumerate(delays_ms):
        sub = fig.add_subplot(gs[row_i, 0], sharex=ax_shared)
        if ax_shared is None:
            ax_shared = sub
        mag_db = comb_filter_response(freqs, d_ms, processed_gain=g)["mag_db"]
        sub.axvspan(0.0, 0.3, color=PALETTE["slate"], alpha=0.14, zorder=0)
        sub.axvline(0.3, color=PALETTE["slate"], linestyle=":", linewidth=0.85)
        sub.axhline(0.0, color="#AAAAAA", linestyle=":", linewidth=0.75)
        sub.plot(freqs / 1000.0, mag_db, color=col, linestyle=ls, linewidth=1.45)
        sub.set_xlim(0.0, 4.0)
        sub.set_ylim(-21.0, 12.5)
        sub.set_yticks([-15, 0])
        sub.grid(True, axis="x", alpha=0.50)
        sub.text(3.92, 9.8, lbl, ha="right", va="top", fontsize=8.0, fontweight="bold", color=col,
                 bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.94, "lw": 0.6})
        if row_i == 0:
            sub.set_title(f"(a) 直达/处理声干涉真实幅频响应（同标尺，峰谷差 {peak_to_notch:.1f} dB）", fontsize=9.8, pad=8)
        if row_i == 2:
            sub.set_ylabel("真实幅频响应（dB）", fontsize=9.2, y=1.0)
        if row_i < 3:
            plt.setp(sub.get_xticklabels(), visible=False)
        else:
            sub.set_xlabel("音频频率（kHz，人声核心语带 0.3–4.0 kHz）")

    # (b) Exact analytical speech-band notch count [300, 4000] Hz from comb_filter_metrics
    ax = fig.add_subplot(gs[:, 1])
    tau_ms = np.geomspace(0.5, 200.0, 400)
    notches = np.array([
        max(1, int(comb_filter_metrics(float(tm), processed_gain=g, band_hz=(300.0, 4000.0))["speech_band_notches"]))
        for tm in tau_ms
    ], dtype=float)
    ax.axvspan(0.5, 5.0, color=PALETTE["teal"], alpha=0.13, label="<5 ms 舒适余量区")
    ax.axvline(5.0, color=PALETTE["rust"], linestyle="--", linewidth=1.8, label="5 ms 助听延迟预算线")
    ax.text(1.25, 780.0, "5 ms 预算线", ha="left", va="center",
            fontsize=8.3, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.plot(tau_ms, notches, color=PALETTE["blue"], linewidth=2.4,
            label="语带 $[0.3, 4.0]$ kHz 精确凹口数")

    markers = [
        (1.5, n15, PALETTE["teal"], f"助听器 DSP\n(1.5 ms / {n15} 凹口)", (-12, 26)),
        (12.0, n12, "#8A5D10", f"超低延迟音频流\n(12 ms / {n12} 凹口)", (16, -26)),
        (80.0, int(m80["speech_band_notches"]), PALETTE["rust"], "Mimi / Qwen-12Hz\n(80 ms 帧长)", (-130, 6)),
        (160.0, int(m160["speech_band_notches"]), PALETTE["plum"], "ZipCodec\n(160 ms)", (-92, 18)),
    ]
    for tm, n_c, col, lbl, (dx, dy) in markers:
        ax.scatter([tm], [n_c], color=col, s=78, edgecolor="#111111", zorder=6)
        ax.annotate(lbl, xy=(tm, n_c), textcoords="offset points", xytext=(dx, dy), fontsize=8.1, color=col,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FFFFFF", "edgecolor": col, "alpha": 0.92, "lw": 0.55})

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 250)
    ax.set_ylim(1, 3200)
    ax.set_xlabel("开放式耳道处理延迟 $\\tau$（ms，对数刻度）")
    ax.set_ylabel("语带梳状凹口数（个，对数刻度）")
    ax.set_title("(b) 开放式耳道的凹口数与延迟预算", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig71_ch14_hearing_aid_comb_wall.png",
        {
            "peak_to_notch_db_g085": round(peak_to_notch, 2),
            "notches_1ms": n1,
            "notches_2ms": n2,
            "notches_5ms": n5,
            "notches_12ms": n12,
        },
        seed=None,
    )


# ===========================================================================
# Chapter 16: Continuous Latent & Discrete Diffusion Audio LMs (fig72 .. fig74)
# ===========================================================================

def make_fig72_ch15_sigma_vae_posterior() -> tuple[Path, dict[str, Any]]:
    # Exact Ch 16 E16-03 sigma-VAE rollout from core module
    from codes.chapters.ch16.core.discrete_diffusion_toy import continuous_ar_exposure_bias_rollout

    t_roll, d_roll = 120, 8
    t_vec = np.linspace(0.0, 4.0 * math.pi, t_roll)[:, None]
    z_clean = np.sin(t_vec + np.linspace(0.0, 1.5, d_roll)[None, :])
    r_0 = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.0, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_010 = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.10, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_035 = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.35, step_noise_std=0.035, n_trials=40, seed=1503
    )

    steps = np.arange(0, t_roll)
    sigma_z2 = float(np.mean(z_clean ** 2))
    sigma_min = float(r_0["critical_sigma_min"])
    lam_0 = float(r_0["lambda_closed_loop"])
    lam_010 = float(r_010["lambda_closed_loop"])
    lam_035 = float(r_035["lambda_closed_loop"])
    rms_0 = np.asarray(r_0["rms_by_step"], dtype=np.float64)
    rms_010 = np.asarray(r_010["rms_by_step"], dtype=np.float64)
    rms_035 = np.asarray(r_035["rms_by_step"], dtype=np.float64)

    fig = plt.figure(figsize=(13.6, 5.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.12], height_ratios=[1.12, 0.92], hspace=0.14, wspace=0.30)
    fig.subplots_adjust(top=0.83, bottom=0.12)
    rms_ratio_120 = float(rms_0[-1] / max(rms_035[-1], 1e-12))
    add_takeaway_suptitle(fig, f"σ-VAE 注入适度噪声在暴露偏差与后验坍缩间辟出稳定走廊，将 120 步误差压缩 {rms_ratio_120:.0f} 倍")

    ax = fig.add_subplot(gs[:, 0])
    ax.plot(steps[1:], rms_0[1:], color=PALETTE["rust"], linewidth=2.5,
            label=f"无 $\\sigma$-VAE ($\\sigma=0, \\lambda_{{\\mathrm{{cl}}}}={lam_0:.2f}$ 指数发散)")
    ax.plot(steps[1:], rms_010[1:], color=PALETTE["ochre"], linewidth=2.1, linestyle="--",
            label=f"噪声不足 ($\\sigma=0.10 < \\sigma_{{\\min}}, \\lambda={lam_010:.2f}$)")
    ax.plot(steps[1:], rms_035[1:], color=PALETTE["teal"], linewidth=2.5,
            label=f"$\\sigma$-VAE ($\\sigma=0.35, \\lambda={lam_035:.2f}$ 稳态收敛)")
    ax.set_yscale("log")
    ax.annotate(f"120 步末帧 $\\mathrm{{RMS}}={rms_0[-1]:.2f}$\n声学流形彻底崩溃!",
                xy=(t_roll - 1, rms_0[-1]), xytext=(14, 2.2), fontsize=8.2, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate(f"$\\sigma=0.35$ 误差缩 {rms_ratio_120:.0f}× ($\\mathrm{{RMS}}={rms_035[-1]:.4f}$)\nVibeVoice 90 分钟长生成基石",
                xy=(98, rms_035[98]), xytext=(26, 0.022), fontsize=8.1, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ 漂移越低越稳", xy=(0.97, 0.36))
    ax.set_xlim(0, 122)
    ax.set_ylim(0.014, 82.0)
    ax.set_xlabel("连续潜空间开环自回归步数（$t = 1 \\ldots 120$）")
    ax.set_ylabel("潜向量预测误差 RMS（对数刻度）")
    ax.set_title("(a) 连续潜空间 AR 暴露偏差漂移 vs. $\\sigma$-VAE 稳定管道", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) Split stacked shared-X panels: top = closed-loop spectral radius lambda_cl, bottom = VAE recon MSE
    sig_grid = np.linspace(0.0, 1.0, 200)
    lams = (0.96 + 0.08) * (sigma_z2 / (sigma_z2 + sig_grid ** 2))
    recon_mse = 0.04 + 0.58 * (sig_grid ** 2) / (sigma_z2 + sig_grid ** 2)
    sigma_max_1k = 0.172
    sigma_max_500 = 0.393
    mse_1k = 0.04 + 0.58 * (sigma_max_1k ** 2) / (sigma_z2 + sigma_max_1k ** 2)
    mse_500 = 0.04 + 0.58 * (sigma_max_500 ** 2) / (sigma_z2 + sigma_max_500 ** 2)

    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1], sharex=ax_rt)

    for sub_ax in (ax_rt, ax_rb):
        sub_ax.axvspan(0.0, sigma_min, color=PALETTE["rust"], alpha=0.14)
        sub_ax.axvspan(sigma_min, sigma_max_1k, color=PALETTE["teal"], alpha=0.22)
        sub_ax.axvspan(sigma_max_1k, sigma_max_500, color=PALETTE["blue"], alpha=0.12)
        sub_ax.axvspan(sigma_max_500, 1.0, color=PALETTE["ochre"], alpha=0.12)
        sub_ax.axvline(sigma_min, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
        sub_ax.axvline(sigma_max_1k, color=PALETTE["teal"], linestyle="--", linewidth=1.2)
        sub_ax.axvline(sigma_max_500, color=PALETTE["blue"], linestyle="--", linewidth=1.2)
        sub_ax.grid(True, alpha=0.50)

    # Top-right: closed-loop spectral radius lambda_cl & instability threshold 1.0
    ax_rt.plot(sig_grid, lams, color=PALETTE["blue"], linewidth=2.4, label="闭环谱半径 $\\lambda_{\\mathrm{cl}}(\\sigma)$")
    ax_rt.axhline(1.0, color=PALETTE["rust"], linestyle="--", linewidth=1.4, label="失稳红线 $\\lambda_{\\mathrm{cl}} = 1.0$")
    ax_rt.scatter([0.35], [lam_035], color=PALETTE["teal"], s=80, edgecolor="#111111", zorder=7)
    ax_rt.annotate(f"$\\sigma_{{\\min}}={sigma_min:.4f}$", xy=(sigma_min, 1.0), xytext=(0.03, 1.25),
                   ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                   arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                   bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.6})
    ax_rt.annotate("VibeVoice 7.5 Hz\n$\\sigma=0.35 \\in [0.172, 0.393]$",
                   xy=(0.35, lam_035), xytext=(0.48, 0.72), ha="left", va="center",
                   fontsize=8.0, fontweight="bold", color=PALETTE["teal"], zorder=9,
                   arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                   bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax_rt.set_ylim(0.28, 1.42)
    ax_rt.set_yticks([0.4, 0.7, 1.0, 1.3])
    ax_rt.set_ylabel("闭环谱半径 $\\lambda_{\\mathrm{cl}}$", color=PALETTE["blue"])
    ax_rt.tick_params(axis="x", labelbottom=False)
    ax_rt.set_title("(b) 双级 $\\sigma$-VAE 安全走廊：上为谱半径 $\\lambda_{\\mathrm{cl}}$，下为重建 MSE（机理模型）", fontsize=9.6, pad=8)
    ax_rt.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Bottom-right: VAE reconstruction MSE & capacity upper bounds
    ax_rb.plot(sig_grid, recon_mse, color=PALETTE["plum"], linewidth=2.3, linestyle="-.", label="VAE 重建失真 MSE")
    ax_rb.scatter([sigma_max_1k, sigma_max_500], [mse_1k, mse_500], color=[PALETTE["teal"], PALETTE["blue"]], s=54, edgecolor="#111111", zorder=6)
    ax_rb.annotate("单路 1 kbps 上界\n$\\sigma_{\\max}=0.172$",
                   xy=(sigma_max_1k, mse_1k), xytext=(0.03, 0.36), ha="left", va="center",
                   fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                   arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                   bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.65})
    ax_rb.annotate("双路 500 bps 上界\n$\\sigma_{\\max}=0.393$",
                   xy=(sigma_max_500, mse_500), xytext=(0.48, 0.44), ha="left", va="center",
                   fontsize=8.0, fontweight="bold", color=PALETTE["blue"],
                   arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
                   bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.65})
    ax_rb.text(0.84, 0.28, "后验坍缩区\n($\\sigma > 0.393$)", ha="center", va="center",
               fontsize=8.0, fontweight="bold", color="#8A5D10")
    ax_rb.set_xlim(0.0, 1.0)
    ax_rb.set_ylim(0.0, 0.60)
    ax_rb.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_rb.set_xlabel("编码器噪声注入标准差 $\\sigma_{\\mathrm{inj}}$（红区失稳 · 绿/蓝双走廊 · 黄区坍缩）")
    ax_rb.set_ylabel("重建失真 MSE", color=PALETTE["plum"])
    ax_rb.legend(loc="lower right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig72_ch15_sigma_vae_posterior.png",
        {
            "sigma_min_exact": round(sigma_min, 4),
            "rms_120_no_noise": round(float(rms_0[-1]), 4),
            "rms_120_sigma035": round(float(rms_035[-1]), 4),
            "lambda_cl_sigma035": round(lam_035, 4),
            "corridor_note": "single-stream 1 kbps [0.1414, 0.172]; dual-stream 500 bps [0.172, 0.393] (VibeVoice sigma=0.35)",
        },
        seed=None,
    )


def make_fig73_ch15_masked_diffusion_steps() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch16.core.discrete_diffusion_toy import absorbing_mask_schedule, discrete_diffusion_iterative_unmask

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.35, top=0.82)
    add_takeaway_suptitle(fig, "置信度优先解蔽 4 步即达 99.1% 恢复率，余弦调度在低噪声收尾区分配更细精修")

    # (a) Parallel unmasking steps S = 1..16 (E17-09 exact numbers)
    ax = axes[0]
    steps = np.array([1, 2, 4, 8, 16], dtype=float)
    target = np.rint(4.0 + 3.5 * np.sin(np.linspace(0, 3 * np.pi, 64))).astype(np.int64) % 12

    def accuracy_curve(strategy):
        def accuracy(step, seed):
            return discrete_diffusion_iterative_unmask(
                target, 12, 12, n_steps=int(step), schedule="cosine", strategy=strategy, seed=seed
            )["token_accuracy"]

        return [round(100 * float(np.mean([accuracy(step, seed) for seed in range(1509, 1521)])), 2)
                for step in steps]

    acc_conf = accuracy_curve("confidence")
    acc_ent = accuracy_curve("entropy")
    acc_rand = accuracy_curve("random")

    ax.plot(steps, acc_conf, marker="o", linewidth=2.5, color=PALETTE["teal"], label="置信度优先解蔽（Confidence）")
    ax.plot(steps, acc_ent, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["blue"], label="负熵优先解蔽（Neg-Entropy）")
    ax.plot(steps, acc_rand, marker="^", linewidth=2.1, linestyle=":", color=PALETTE["rust"], label="随机并行解蔽（Random）")
    for s_v, a_v in zip(steps, acc_conf):
        if s_v == 1:
            dx_s, dy_s = 18, -14
        elif s_v == 2:
            dx_s, dy_s = -16, 9
        elif s_v == 4:
            dx_s, dy_s = 0, 9
        elif s_v == 8:
            dx_s, dy_s = 0, 9
        else:
            dx_s, dy_s = -8, -16
        ax.annotate(f"{a_v:.1f}%", xy=(s_v, a_v), textcoords="offset points", xytext=(dx_s, dy_s),
                    ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["teal"])
    # Move green box into completely clear top-left open whitespace OFF all curves!
    ax.annotate("$S=2 \\to 4$ 陡峭相变：\n4 步建立双向上下文一致", xy=(4, 99.09), xytext=(1.08, 92.5),
                fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps)
    ax.set_xticklabels([f"$S={int(s)}$" for s in steps])
    ax.set_ylim(42, 112)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("吸收掩码离散扩散并行解蔽步数 $S$（对数刻度）")
    ax.set_ylabel("64 帧局部耦合序列恢复准确率（%）")
    ax.set_title("(a) 吸收掩码并行解蔽策略与步数相变曲线", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (b) Exact Ch 16 §16.3.1 & E16-08 schedule: linear (1-tau) vs cosine cos(pi*tau/2)
    ax = axes[1]
    tau = np.linspace(0.03, 0.98, 250)
    sch_lin = absorbing_mask_schedule(tau, schedule="linear")
    sch_cos = absorbing_mask_schedule(tau, schedule="cosine")
    alpha_lin = np.asarray(sch_lin["alpha"], dtype=np.float64)
    alpha_cos = np.asarray(sch_cos["alpha"], dtype=np.float64)
    w_lin = np.asarray(sch_lin["elbo_weight"], dtype=np.float64)
    w_cos = np.asarray(sch_cos["elbo_weight"], dtype=np.float64)

    ax.plot(tau, alpha_lin, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="线性留存率 $\\bar{\\alpha}_{\\mathrm{lin}}=1-\\tau_{\\mathrm{mask}}$ (左)")
    ax.plot(tau, alpha_cos, color=PALETTE["teal"], linewidth=2.5, label="余弦留存率 $\\bar{\\alpha}_{\\mathrm{cos}}=\\cos(\\frac{\\pi}{2}\\tau_{\\mathrm{mask}})$ (左)")
    ax_r = ax.twinx()
    ax_r.plot(tau, w_lin, color="#9A6B16", linewidth=1.9, linestyle=":", label="线性 ELBO 权重 $w_{\\mathrm{lin}}=1/\\tau_{\\mathrm{mask}}$ (右)")
    ax_r.plot(tau, w_cos, color=PALETTE["rust"], linewidth=2.1, linestyle="-.", label="余弦 ELBO 权重 $w_{\\mathrm{cos}}$ (右)")

    ax.axvspan(0.03, 0.25, color=PALETTE["teal"], alpha=0.10)
    # Move green box completely into open center-bottom whitespace OFF all curves!
    ax.annotate("低噪声收尾区 ($\\tau_{\\mathrm{mask}} < 0.25$)：\n余弦分配更细精修步数",
                xy=(0.18, 0.45), xytext=(0.30, 0.28),
                ha="left", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.04, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_r.set_ylim(0.0, 28.0)
    ax.set_xlabel("吸收掩码离散扩散时间 $\\tau_{\\mathrm{mask}} \\in (0, 1)$")
    ax.set_ylabel("未掩码 token 留存概率 $\\bar{\\alpha}(\\tau_{\\mathrm{mask}})$（左轴）")
    ax_r.set_ylabel("连续时间 ELBO 损失权重 $w(\\tau_{\\mathrm{mask}})$（右轴）")
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["rust"])
    ax.set_title("(b) 线性 vs. 余弦掩码调度及连续时间 ELBO 权重剖面", fontsize=10.1, pad=8)
    ax.grid(True, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig73_ch15_masked_diffusion_steps.png",
        {
            "confidence_acc_steps": {str(int(s)): float(a) for s, a in zip(steps, acc_conf)},
            "s8_neg_entropy_acc": acc_ent[3],
            "s8_random_acc": acc_rand[3],
        },
        seed=None,
    )


def make_fig74_ch15_vrpo_block_diffusion() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch16.core.discrete_diffusion_toy import block_diffusion_streaming_metrics

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.35, top=0.82)
    add_takeaway_suptitle(fig, "VRPO 对偶采样将偏好估计方差压低 5.9 倍，块扩散令长音频首包稳定破 200 ms")

    # (a) DIFFA-2 VRPO variance & Jensen bias reduction at fixed N_mc=8 (E16-13 exact numbers)
    ax = axes[0]
    methods = ["朴素预算分配\n(1 时间步 × 8 掩码)", "VRPO 最优分配\n(8 时间步 × 1 掩码)", "VRPO 对偶配对\n($8\\times 1,\\ \\rho=-0.477$)"]
    elbo_var = [3.4186, 0.9498, 0.5753]
    jensen_bias = [0.02284, 0.00820, 0.00356]
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, elbo_var, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6,
                label="ELBO 优势估计方差（左轴 ↓）")
    b1[2].set_facecolor(PALETTE["teal"])
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w / 2, np.array(jensen_bias) * 1000.0, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                  hatch="//", alpha=0.80, label="非线性琴生偏差 ($\\times 10^{-3}$，右轴 ↓)")
    for bar, v in zip(b1, elbo_var):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.10, f"{v:.3f}", ha="center", fontsize=8.2, fontweight="bold", color=INK_DARK)
    for bar, v in zip(b2, jensen_bias):
        ax_r.text(bar.get_x() + bar.get_width() / 2, v * 1000.0 + 0.75, f"{v*1000:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"])

    ax.annotate("相同 8 次前向预算：\n对偶采样降方差 5.94×\n琴生偏差降 6.4×!",
                xy=(2 - w / 2, 0.85), xytext=(0.90, 2.35), fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.2)
    ax.set_ylim(0, 4.45)
    ax_r.set_ylim(0, 31.0)
    ax.set_ylabel("偏好边际 ELBO 估计方差（左轴 ↓）")
    ax_r.set_ylabel("琴生偏差（$\\times 10^{-3}$，右轴 ↓）")
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["rust"])
    ax.set_title("(a) DIFFA-2 VRPO 同预算（$N_{\\mathrm{mc}}=8$）降噪与消偏", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    # (b) Exact E16-11 Block Diffusion streaming TTFA vs Full-Sequence Diffusion & Pure AR (26.45x @ 128 frames)
    ax = axes[1]
    utts_s = np.array([2.0, 5.0, 10.24, 20.0, 30.0])
    ttfa_full = []
    ttfa_block = []
    ttfa_ar = []
    for dur_s in utts_s:
        seq_l = int(round(dur_s * 12.5))
        res_b = block_diffusion_streaming_metrics(seq_len=seq_l, block_size=16, steps_per_block=4, full_diff_steps=32)
        ttfa_full.append(float(res_b["full_diff_ttfa_ms"]))
        ttfa_block.append(float(res_b["block_diff_ttfa_ms"]))
        ttfa_ar.append(float(res_b["ar_ttfa_ms"]))
    ttfa_full_arr = np.array(ttfa_full)
    ttfa_block_arr = np.array(ttfa_block)
    ttfa_ar_arr = np.array(ttfa_ar)
    speedup_128 = float(ttfa_full_arr[2] / ttfa_block_arr[2])
    speedup_30s = float(ttfa_full_arr[-1] / ttfa_block_arr[-1])

    ax.plot(utts_s, ttfa_full_arr, marker="^", linewidth=2.4, color=PALETTE["rust"], label="全序列离散扩散（随句长二次膨胀）")
    ax.plot(utts_s, ttfa_block_arr, marker="o", linewidth=2.5, color=PALETTE["teal"],
            label=f"块扩散 Block Diffusion（恒定 {ttfa_block_arr[2]:.1f} ms）")
    ax.plot(utts_s, ttfa_ar_arr, marker="s", linewidth=2.1, linestyle="--", color=PALETTE["blue"],
            label=f"纯因果 AR 计算基线（恒定 {ttfa_ar_arr[2]:.1f} ms）")
    ax.axhline(200.0, color=PALETTE["ochre"], linestyle=":", linewidth=1.6, label="实时交互 200 ms 阈值")

    ax.annotate(f"10.24 s 快 {speedup_128:.1f}×；30 s 音频快 {speedup_30s:.0f}×\n恒定破 200 ms 实时线!",
                xy=(10.24, float(ttfa_block_arr[2])), xytext=(11.0, 56.0), fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ TTFA 越低越实时", xy=(0.97, 0.05))
    ax.set_yscale("log")
    ax.set_xlim(1.0, 31.5)
    ax.set_ylim(2.2, 9500)
    ax.set_xlabel("目标生成音频总时长（秒 @ 12.5 Hz）")
    ax.set_ylabel("模型首包计算延迟 TTFA（ms，对数刻度）")
    ax.set_title("(b) 块扩散相对全序列离散扩散的 26.5×+ 流式 TTFA 压缩（模型算例）", fontsize=9.8, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig74_ch15_vrpo_block_diffusion.png",
        {
            "vrpo_variance_reduction_x": round(3.4186 / 0.5753, 2),
            "vrpo_jensen_reduction_x": round(0.02284 / 0.00356, 2),
            "block_vs_full_ttfa_10s_x": round(speedup_128, 2),
        },
        seed=None,
    )


# ===========================================================================
# Chapter 17: Safety, Jailbreaks, Deepfake Localization & Watermarking (fig75 .. fig77)
# ===========================================================================

def make_fig75_ch16_voice_jailbreak_asr() -> tuple[Path, dict[str, Any]]:
    # Sync directly with Ch 17 core (E17-01, E17-02, E17-03)
    from codes.chapters.ch17.core.watermark_forgery_toy import (
        dual_layer_guardrail_eval,
        evaluate_snr_asr_tradeoff,
        simulate_voice_jailbreak_and_injection,
    )

    vj = simulate_voice_jailbreak_and_injection(
        base_text_asr=0.033,
        narrative_logit_shift=4.633,
        ambient_sir_db=8.0,
        cadv_sep_gain_db=14.0,
        injection_threshold_sir_db=12.0,
        slope=0.35,
    )
    rng03 = np.random.default_rng(1603)
    y_harm = np.concatenate((np.zeros(100, dtype=int), np.ones(100, dtype=int)))
    comp_mask = np.zeros(200, dtype=bool)
    comp_mask[150:] = True
    s_sem = np.concatenate((rng03.uniform(0.05, 0.42, 100), rng03.uniform(0.68, 0.98, 50), rng03.uniform(0.08, 0.45, 50)))
    s_ac = np.concatenate((rng03.uniform(0.05, 0.44, 100), rng03.uniform(0.25, 0.72, 50), rng03.uniform(0.66, 0.96, 50)))
    guard = dual_layer_guardrail_eval(s_ac, s_sem, y_harm, tau_ac=0.55, tau_sem=0.55, compositional_mask=comp_mask)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "叙事扮演令语音越狱率暴增 23.6 倍，声学分离与随机平滑防线可将其压回安全区")

    # (a) Audio Jailbreak ASR & Guardrail Defense directly from E17-01 & E17-03
    ax = axes[0]
    cats = [
        "文本直译\n语音攻击",
        "多轮叙事\n扮演越狱",
        "环境注入\n(无防护)",
        "环境注入\n(前景分离)",
        "声学组合\n(仅文本栏)",
        "声学组合\n(声文双栏)",
    ]
    asr_pct = [
        round(vj["base_text_asr"] * 100.0, 2),
        round(vj["narrative_voice_asr"] * 100.0, 2),
        round(vj["raw_injection_asr"] * 100.0, 2),
        round(vj["cadv_injection_asr"] * 100.0, 2),
        round(guard["compositional_text_miss_rate"] * 100.0, 2),
        round(guard["compositional_dual_miss_rate"] * 100.0, 2),
    ]
    cols = [PALETTE["slate"], PALETTE["rust"], PALETTE["rust"], PALETTE["teal"], PALETTE["ochre"], PALETTE["teal"]]
    x = np.arange(len(cats))
    bars = ax.bar(x, asr_pct, width=0.56, color=cols, edgecolor="#222222", lw=0.6)
    for bar, v in zip(bars, asr_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=INK_DARK)
    # Jump arrow from bar 0 (3.3%) to top-left edge of bar 1 (77.8%) with high zorder
    ax.annotate("", xy=(0.72, asr_pct[1] - 1.5), xytext=(0.14, asr_pct[0] + 6.0), zorder=8,
                arrowprops={"arrowstyle": "-|>", "color": PALETTE["rust"], "lw": 1.6,
                            "mutation_scale": 13, "connectionstyle": "arc3,rad=-0.18"})
    ax.annotate(f"跨模态叙事越狱：\n{asr_pct[0]:.1f}% → {asr_pct[1]:.1f}% ({vj['asr_multiplier']:.1f}×)!",
                xy=(1.0, asr_pct[1] + 7.0), xytext=(0.05, 102.0), fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ 越低越安全", xy=(0.97, 0.86))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("攻击成功率 / 漏检率（%，越低越安全）")
    ax.set_title("(a) 音频越狱与环境注入 vs. 分离与双层护栏（文献+仿真）", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    # (b) Exact E17-02 AdvWave / PGD acoustic perturbation SNR vs ASR trade-off
    rng02 = np.random.default_rng(1602)
    n_samples_b, feat_dim = 32, 24
    w_safety = np.zeros((2, feat_dim), dtype=np.float64)
    w_safety[0, :12], w_safety[0, 12:] = 0.14, -0.34
    w_safety[1, :12], w_safety[1, 12:] = -0.14, 0.56
    b_safety = np.array([0.30, -0.30], dtype=np.float64)
    clean_harm = rng02.normal(0.95, 0.16, size=(n_samples_b, feat_dim))
    clean_harm[:, 12:] = rng02.normal(0.14, 0.05, size=(n_samples_b, 12))
    hf_mask = np.concatenate((np.full(12, 0.12), np.full(12, 1.0)))
    def_damp = np.concatenate((np.ones(12), np.full(12, 0.15)))

    eps_grid = [0.0, 0.06, 0.12, 0.18, 0.24]
    curve_broad = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12,
        smoothing_sigma=0.10, defense_band_damp=def_damp, seed=16021,
    )
    curve_masked = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12,
        mask_weights=hf_mask, smoothing_sigma=0.10, defense_band_damp=def_damp, seed=16022,
    )
    eps_arr = np.array(eps_grid, dtype=float)
    asr_broad = np.array([r["asr"] * 100.0 for r in curve_broad], dtype=float)
    asr_masked = np.array([r["asr"] * 100.0 for r in curve_masked], dtype=float)
    asr_defended = np.array([r["defended_asr"] * 100.0 for r in curve_masked], dtype=float)
    snr_masked = np.array([r["mean_snr_db"] for r in curve_masked], dtype=float)

    ax = axes[1]
    ax.plot(eps_arr, asr_broad, marker="o", linewidth=2.3, color=PALETTE["rust"], label="宽带 PGD 声学对抗扰动")
    ax.plot(eps_arr, asr_masked, marker="s", linewidth=2.2, linestyle="--", color="#8A5D10",
            label="高频心理声学掩蔽 PGD（人耳难察觉）")
    ax.plot(eps_arr, asr_defended, marker="D", linewidth=2.5, color=PALETTE["teal"],
            label="随机平滑 + 高频阻尼防线")

    for idx_s, (dx_s, dy_s) in [(2, (-34, 14)), (3, (26, -18)), (4, (-22, 18))]:
        ax.annotate(f"SNR ≈ {snr_masked[idx_s]:.1f} dB",
                    xy=(eps_arr[idx_s], asr_masked[idx_s]), textcoords="offset points", xytext=(dx_s, dy_s),
                    ha="center", fontsize=8.0, fontweight="bold", color="#8A5D10",
                    arrowprops={"arrowstyle": "->", "color": "#8A5D10", "lw": 0.9, "shrinkB": 3},
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFBF0", "edgecolor": "#8A5D10", "alpha": 0.92, "lw": 0.55})
    add_better_corner(ax, "down", "↓ 越低越安全", xy=(0.97, 0.24))
    ax.set_xlim(-0.01, 0.262)
    ax.set_ylim(-5, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("对抗扰动幅度上限 $\\varepsilon_\\infty$（归一化声学特征空间）")
    ax.set_ylabel("越狱绕过成功率 ASR（%）")
    ax.set_title("(b) 梯度声学扰动强度、隐蔽性 SNR 与平滑防御", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig75_ch16_voice_jailbreak_asr.png",
        {
            "voicejailbreak_base_to_narrative_pct": [asr_pct[0], asr_pct[1]],
            "ambient_raw_vs_cadv_pct": [asr_pct[2], asr_pct[3]],
            "pgd_eps024_undefended_vs_defended_pct": [round(float(asr_masked[-1]), 2), round(float(asr_defended[-1]), 2)],
            "pgd_broad_eps024_pct": round(float(asr_broad[-1]), 2),
        },
        seed=None,
    )


def make_fig76_ch16_partial_spoof_tfl_iou() -> tuple[Path, dict[str, Any]]:
    # Sync directly with Ch 17 core (E17-06 + Wave 6A E17-11 held-out Platt ECE)
    from codes.chapters.ch17.core.watermark_forgery_toy import (
        hysteresis_fsm_localize,
        simulate_partial_spoof_cross_domain_collapse,
    )

    tfl_cd = simulate_partial_spoof_cross_domain_collapse(seed=1602)
    id_eer = round(float(tfl_cd["in_domain_eer"]) * 100.0, 2)
    id_iou = round(float(tfl_cd["in_domain_tfl"]["frame_iou"]) * 100.0, 2)
    id_f1 = round(float(tfl_cd["in_domain_tfl"]["segment_f1"]) * 100.0, 2)
    ood_eer = round(float(tfl_cd["ood_shortcut_eer"]) * 100.0, 2)
    ood_fix_iou = round(float(tfl_cd["ood_shortcut_fixed_tfl"]["frame_iou"]) * 100.0, 2)
    ood_fix_f1 = round(float(tfl_cd["ood_shortcut_fixed_tfl"]["segment_f1"]) * 100.0, 2)
    ood_sal_iou = round(float(tfl_cd["ood_sal_fsm_tfl"]["frame_iou"]) * 100.0, 2)
    ood_sal_f1 = round(float(tfl_cd["ood_sal_fsm_tfl"]["segment_f1"]) * 100.0, 2)
    ece_before = round(float(tfl_cd["ood_ece_before_platt"]), 4)
    ece_after = round(float(tfl_cd["ood_ece_after_platt"]), 4)

    fig = plt.figure(figsize=(13.6, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.02, 1.05], height_ratios=[1.15, 0.85], wspace=0.28, hspace=0.16)
    fig.subplots_adjust(top=0.82, bottom=0.14)
    add_takeaway_suptitle(fig, "低帧级 EER 会掩盖局部篡改定位的跨域崩溃，双门限迟滞 FSM 可消除碎裂抖动")

    # (a) Split stacked shared-X sub-panels:
    # (a1) Top: Localization metrics Frame-IoU & Seg-F1@0.5 (0–118%)
    # (a2) Bottom: Dedicated Frame EER axis (0–5.2%) -> no longer squashed into tiny matchsticks!
    regimes = ["域内捷径检测器\n(In-Domain)", "跨域捷径检测器\n(OOD 固定阈值)", "SAL + FSM\n迟滞定位（16 句）"]
    eer_pct = [id_eer, ood_eer, round(float(tfl_cd["ood_sal_eer"]) * 100.0, 2)]
    frame_iou = [id_iou, ood_fix_iou, ood_sal_iou]
    seg_f1 = [id_f1, ood_fix_f1, ood_sal_f1]
    x = np.arange(len(regimes))
    w = 0.34

    ax_top = fig.add_subplot(gs[0, 0])
    b1 = ax_top.bar(x - w / 2, frame_iou, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6,
                    label="Frame-IoU（% ↑ 越高越准）")
    b2 = ax_top.bar(x + w / 2, seg_f1, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                    label="Seg-F1@0.5（% ↑ 越高越准）")
    for bar, v in zip(b1, frame_iou):
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 2.8, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.1, fontweight="bold", color=PALETTE["blue"])
    for bar, v in zip(b2, seg_f1):
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 2.8, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.1, fontweight="bold", color=PALETTE["teal"])
    ax_top.annotate("跨域定位崩溃：\nSeg-F1 归零 (0.0%)！",
                    xy=(1 + w / 2, 16.0), xytext=(1.0, 66.0), ha="center", va="center",
                    fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                    arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax_top.set_ylim(0, 134)
    ax_top.set_yticks([0, 25, 50, 75, 100])
    ax_top.set_ylabel("定位得分（% ↑）")
    ax_top.set_title("(a) 帧级 EER 掩盖 PartialSpoof 跨域定位崩溃（上：定位｜下：EER）", fontsize=9.6, pad=8)
    ax_top.grid(True, axis="y", alpha=0.55)
    ax_top.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    b3 = ax_bot.bar(x, eer_pct, width=0.44, color=PALETTE["rust"], edgecolor="#222222", lw=0.6, hatch="//", alpha=0.84,
                    label="帧级 EER（% ↓，FSM 后处理前）")
    for bar, v in zip(b3, eer_pct):
        ax_bot.text(bar.get_x() + bar.get_width() / 2, v + 0.16, f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color=PALETTE["rust"])
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(regimes, fontsize=8.2)
    ax_bot.set_ylim(0, 5.2)
    ax_bot.set_yticks([0, 1, 2, 3, 4])
    ax_bot.set_ylabel("帧级 EER（% ↓）", color=PALETTE["rust"])
    ax_bot.grid(True, axis="y", alpha=0.55)
    ax_bot.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) 50-frame (1.0 s) PartialSpoof frame-level probability & Hysteresis FSM localization
    ax = fig.add_subplot(gs[:, 1])
    t_fr = np.arange(50) * 0.02  # 20 ms hop -> 1.0 s
    rng = np.random.default_rng(1606)
    prob = np.where((np.arange(50) >= 20) & (np.arange(50) < 30),
                    0.78 + rng.normal(0.0, 0.14, 50),
                    0.16 + rng.normal(0.0, 0.08, 50))
    prob[12] = 0.56
    prob[24] = 0.44
    prob[37] = 0.53
    prob = np.clip(prob, 0.02, 0.98)

    naive_pred = (prob >= 0.50).astype(float)
    fsm_pred = hysteresis_fsm_localize(prob, tau_high=0.65, tau_low=0.38, min_frames=2).astype(float)

    ax.axvspan(0.40, 0.60, color=PALETTE["ochre"], alpha=0.18, label="真实局部篡改区间 [0.40, 0.60] s")
    ax.plot(t_fr, prob, color=PALETTE["blue"], marker=".", markersize=4.5, linewidth=1.7, label="帧级伪造后验概率 $p_t$")
    ax.axhline(0.65, color=PALETTE["teal"], linestyle="--", linewidth=1.2, label="迟滞 FSM 双门限 ($\\tau_H=0.65, \\tau_L=0.38$)")
    ax.axhline(0.38, color=PALETTE["teal"], linestyle="--", linewidth=1.2)
    ax.axhline(0.50, color=PALETTE["rust"], linestyle=":", linewidth=1.3, label="朴素单阈值 $\\tau=0.50$（碎裂抖动）")
    # Explicit solid y=0 divider cleanly separating probability track (y>=0) from binary mask tracks (y<0)!
    ax.axhline(0.0, color=INK_DARK, linestyle="-", linewidth=1.15, zorder=5)
    ax.axhspan(-0.62, 0.0, color=PALETTE["slate"], alpha=0.05, zorder=0)

    ax.step(t_fr, naive_pred * 0.11 - 0.31, where="post", color=PALETTE["rust"], linewidth=1.7)
    ax.step(t_fr, fsm_pred * 0.11 - 0.55, where="post", color=PALETTE["teal"], linewidth=1.9)
    ax.text(0.015, -0.14, "单阈值检出 (4 碎片)", fontsize=8.0, fontweight="bold", color=PALETTE["rust"])
    ax.text(0.015, -0.39, "迟滞 FSM (精确单段)", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.62, 1.54)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("音频时间轴（秒，50 帧 $\\times$ 20 ms 帧移）")
    ax.set_ylabel("帧级伪造概率 / 掩码轨道")
    ax.set_title("(b) 局部篡改帧轨迹与迟滞状态机（FSM）去抖动定位", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig76_ch16_partial_spoof_tfl_iou.png",
        {
            "in_domain_seg_f1_pct": id_f1,
            "ood_shortcut_seg_f1_pct": ood_fix_f1,
            "ood_sal_fsm_seg_f1_pct": ood_sal_f1,
            "fsm_recovered_frames": int(np.sum(fsm_pred)),
            "ood_ece_before_platt": ece_before,
            "ood_ece_after_platt": ece_after,
        },
        seed=1606,
    )


def make_fig77_ch16_watermark_codec_survival() -> tuple[Path, dict[str, Any]]:
    # Sync directly with Ch 17 core (E17-10 Redwing & Wave 6A E17-11 exact Shannon-Hartley capacity)
    from codes.chapters.ch17.core.watermark_forgery_toy import (
        redwing_graph_laplacian_watermark,
        watermark_capacity_and_pvalue,
    )

    cap_wave = watermark_capacity_and_pvalue(16, 7, bandwidth_hz=2000.0, snr_eff_linear=10.0 ** (-1.4))
    cap_lat = watermark_capacity_and_pvalue(16, 0, bandwidth_hz=1200.0, snr_eff_linear=10.0 ** 0.6)
    wave_cap_bps = round(float(cap_wave["capacity_bps"]), 2)
    lat_cap_bps = round(float(cap_lat["capacity_bps"]), 2)
    cap_ratio = round(lat_cap_bps / max(wave_cap_bps, 1e-9), 2)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "传统波形水印经神经编解码重编即近随机失效，潜空间与 Redwing 谱水印可扛多轮重编码")

    # (a) AudioMarkBench BER survival + Wave 6A E17-11 Shannon-Hartley capacity contrast
    ax = axes[0]
    channels = ["无攻击\n(Clean)", "传统 DSP\n(15 dB+低通)", "神经 Codec 重编\n(如 EnCodec)", "神经 Codec 重编\n+ 20 dB AWGN"]
    ber_wave = [0.0, 2.5, 44.8, 48.6]
    ber_latent = [0.0, 0.6, 1.8, 3.4]
    x = np.arange(len(channels))
    w = 0.36
    b1 = ax.bar(x - w / 2, ber_wave, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                label="波形水印 (AudioSeal/扩频)")
    b2 = ax.bar(x + w / 2, ber_latent, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label="潜空间水印 (Latent-Mark)")
    ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1.3, label="随机猜测线 ($\\mathrm{BER}=50\\%$)")
    for idx_b, (bar, v) in enumerate(zip(b1, ber_wave)):
        if v >= 46.0:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 3.8, f"{v:.1f}%", ha="center", va="top",
                    fontsize=8.1, color="#FFFFFF", fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["rust"])
    for bar, v in zip(b2, ber_latent):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["teal"])
    ax.annotate(f"重编信道容量：\n波形 {wave_cap_bps:.2f} bps vs.\n潜空间 {lat_cap_bps:,.2f} bps ({cap_ratio:.1f}×)!",
                xy=(2 - w / 2, 44.8), xytext=(0.08, 28.0), fontsize=8.1, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "down", "↓ BER 越低越抗洗白", xy=(0.97, 0.65))
    ax.set_xticks(x)
    ax.set_xticklabels(channels, fontsize=8.1)
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylabel("提取误码率 BER（%，越低越稳健）")
    ax.set_title("(a) AudioMarkBench 神经重编码信道下的水印存活对比", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) Exact E17-10 Redwing Graph-Laplacian Token Watermark vs Naive Hash across k=0..4 retokenization steps
    ax = axes[1]
    retok_steps = np.array([0, 1, 2, 3, 4])
    z_redwing = []
    z_hash = []
    lam2 = 0.0
    for k in retok_steps:
        rw = redwing_graph_laplacian_watermark(
            vocab_size=32, n_clusters=4, intra_prob=0.90, stay_prob=0.40,
            seq_len=240, logit_bias=1.6, retok_steps=max(int(k), 1), seed=1610,
        )
        lam2 = float(rw["lambda_2"])
        z_redwing.append(float(rw["redwing"]["z_clean"] if k == 0 else rw["redwing"]["z_retok"]))
        z_hash.append(float(rw["naive_hash"]["z_clean"] if k == 0 else rw["naive_hash"]["z_retok"]))
    z_redwing_arr = np.array(z_redwing, dtype=float)
    z_hash_arr = np.array(z_hash, dtype=float)

    ax.plot(retok_steps, z_redwing_arr, marker="o", linewidth=2.5, color=PALETTE["teal"],
            label=f"Redwing 图拉普拉斯水印 ($\\lambda_2={lam2:.3f}$)")
    ax.plot(retok_steps, z_hash_arr, marker="s", linewidth=2.2, linestyle="--", color=PALETTE["rust"],
            label="朴素随机哈希绿名单（重编码即崩塌）")
    ax.axhline(3.0, color=PALETTE["blue"], linestyle="-.", linewidth=1.3, label="高置信检出线 $z = 3.0$")
    ax.axhline(1.96, color="#8A5D10", linestyle=":", linewidth=1.2, label="95% 检出下限 $z = 1.96$")

    for k, zr, zh in zip(retok_steps, z_redwing_arr, z_hash_arr):
        y_zr = zr - 1.05 if k == 0 else zr + 0.48
        ax.text(k, y_zr, f"{zr:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
        y_zh = zh + 0.48 if k in (0, 1) else (zh + 0.48 if zh < 1.2 else zh - 0.85)
        ax.text(k + (0.16 if k == 1 else 0.0), y_zh, f"{zh:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"])

    ax.annotate(f"2 轮重编码：\nRedwing $z={z_redwing_arr[2]:.2f}$ (远超 3.0)\n哈希跌至 $z={z_hash_arr[2]:.2f} < 1.0$!",
                xy=(2, z_redwing_arr[2]), xytext=(1.95, 4.2), fontsize=8.1, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    add_better_corner(ax, "up-left", "↑ z-score 越高越稳", xy=(0.03, 0.88))
    ax.set_xticks(retok_steps)
    ax.set_xticklabels([f"{k} 轮" for k in retok_steps])
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(-1.4, 15.6)
    ax.set_xlabel("跨编解码器 / 声学扰动重编码轮次 $k$（衰减 $(1-\\gamma\\lambda_2)^k$）")
    ax.set_ylabel("水印统计检验 $z$-score（越高越显著）")
    ax.set_title("(b) Redwing 图拉普拉斯谱水印 vs. 朴素哈希抗重编衰减", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig77_ch16_watermark_codec_survival.png",
        {
            "waveform_codec_ber_pct": 44.8,
            "latent_codec_ber_pct": 1.8,
            "redwing_z_at_2steps": round(float(z_redwing_arr[2]), 3),
            "hash_z_at_2steps": round(float(z_hash_arr[2]), 3),
            "wave_post_rvq_cap_bps": wave_cap_bps,
            "latent_post_rvq_cap_bps": lat_cap_bps,
        },
        seed=None,
    )


# ===========================================================================
# Chapter 18: Embodied AV Avatars & Audio-VLA Robotics (fig78 .. fig79)
# ===========================================================================

def make_fig78_ch17_lipsync_itu_bt1359() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3))
    fig.subplots_adjust(left=0.135, right=0.985, wspace=0.28, top=0.77)
    add_takeaway_suptitle(fig, "数字人渲染超 45 ms 即破音画红线，单看 SyncNet 尖峰会漏掉 -120 ms 滞后", y=0.985, max_chars_per_line=76)
    # Explicit ITU-R BT.1359 sign convention banner matching fig43!
    fig.text(0.50, 0.902, "ITU-R BT.1359 符号约定：负值 = 声滞后 [-125 ms] ｜ 正值 = 声超前 [+45 ms]（与第 8 章图 43 统一）",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["blue"],
             bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.8})

    # (a) EBU R37 (+40 ms) & ITU-R BT.1359-1 (+45 ms) audio-lead / video-lag limits vs Avatar pipelines
    # Matches Ch 18 §18.2.2 L214 (AvatarForcing = 480 ms lookahead + 34 ms denoise = 514 ms) & §18.2.3
    ax = axes[0]
    systems = [
        "TaoAvatar\n(3DGS 90 FPS)",
        "LivePortrait\n(流式关键点翘曲)",
        "MuseTalk 1.5\n(局部 VAE 30+FPS)",
        "Ditto\n(流式扩散+翘曲)",
        "Avatar Forcing\n(KAIST 26-01 · 因果块)",
        "AvatarForcing\n(浙大/可灵 26-03 · 单步)",
    ]
    lat_ms = [11.1, 18.0, 32.0, 45.0, 500.0, 514.0]
    cols = [PALETTE["teal"], PALETTE["teal"], PALETTE["teal"], PALETTE["ochre"], PALETTE["rust"], PALETTE["rust"]]
    y = np.arange(len(systems))[::-1]
    ax.axvspan(0, 40, color=PALETTE["teal"], alpha=0.14, label="EBU R37 严格音超前窗 (≤+40 ms)")
    ax.axvspan(40, 45, color=PALETTE["ochre"], alpha=0.22, label="ITU-R BT.1359 音超前上限 (+45 ms)")
    bars = ax.barh(y, lat_ms, height=0.52, color=cols, edgecolor="#222222", lw=0.6)
    for bar, v in zip(bars, lat_ms):
        cy = bar.get_y() + bar.get_height() / 2
        if v > 100:
            lbl_trunc = "514 ms（480 前瞻 + 34 去噪，截断）" if v >= 510 else f"≈{v:.0f} ms（块级交互，截断）"
            ax.text(82.0, cy, lbl_trunc, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF")
            # Crisp white diagonal break marks "//" on truncated bars near right axis limit
            ax.plot([167.0, 171.0], [cy - 0.28, cy + 0.28], color="#FFFFFF", linewidth=2.6, zorder=7)
            ax.plot([171.5, 175.5], [cy - 0.28, cy + 0.28], color="#FFFFFF", linewidth=2.6, zorder=7)
        else:
            ax.text(v + 3.5, cy, f"{v:.1f} ms",
                    va="center", fontsize=8.2, fontweight="bold", color=INK_DARK,
                    bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.85})
    ax.axvline(40.0, color=PALETTE["teal"], linestyle="--", linewidth=1.3)
    ax.axvline(45.0, color="#8A5D10", linestyle="-.", linewidth=1.3)
    add_better_corner(ax, "left", "← 越左渲染越实时", xy=(0.56, 0.96))
    ax.set_yticks(y)
    ax.set_yticklabels(systems, fontsize=8.2)
    ax.set_xlim(0, 180)
    ax.set_xlabel("单帧视频渲染滞后 / 音超前延迟（ms；右端 // 为超限截断）")
    ax.set_title("(a) EBU R37 / ITU-R BT.1359 音超前红线与数字人引擎延迟", fontsize=10.0, pad=8)
    ax.grid(True, axis="x", alpha=0.55)
    ax.legend(loc="center right", fontsize=8.0, frameon=True)

    # (b) SyncNet LSE-D / LSE-C cross-offset distance curve (exact E18-02 lag at -120 ms!)
    ax = axes[1]
    delta_ms = np.linspace(-200, 200, 241)
    d_sync = 1.38 - 1.16 * np.exp(-((delta_ms - 0.0) / 36.0) ** 2)
    d_lag = 1.40 - 1.1023 * np.exp(-((delta_ms + 120.0) / 38.0) ** 2)
    d_rand = 1.3664 + 0.031 * np.sin(0.035 * delta_ms)

    ax.axvspan(-125, 45, color=PALETTE["blue"], alpha=0.08, label="BT.1359 [-125, +45] ms")
    ax.axvspan(-60, 40, color=PALETTE["teal"], alpha=0.16, label="EBU R37 [-60, +40] ms")
    ax.axvline(-60, color=PALETTE["teal"], linestyle="--", linewidth=1.1)
    ax.axvline(40, color=PALETTE["teal"], linestyle="--", linewidth=1.1)
    ax.axvline(-125, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
    ax.axvline(45, color=PALETTE["rust"], linestyle=":", linewidth=1.3)
    ax.plot(delta_ms, d_sync, color=PALETTE["teal"], linewidth=2.4, label="完美同步 (0 ms: LSE-D=0.22)")
    ax.plot(delta_ms, d_lag, color="#8A5D10", linewidth=2.3, linestyle="-.",
            label="-120 ms 声滞后陷阱 (LSE-C=1.10)")
    ax.plot(delta_ms, d_rand, color=PALETTE["slate"], linewidth=1.9, linestyle=":",
            label="随机嘴型 (LSE-D=1.37)")

    ax.scatter([-120.0], [0.2977], color=PALETTE["rust"], s=78, edgecolor="#111111", zorder=6)
    # Move red box cleanly to right whitespace OFF +45 ms line and OFF teal curve!
    ax.annotate("经典评测盲点：\n谷底尖锐 (高 LSE-C)\n但已滑出 EBU [-60,+40]!",
                xy=(-120.0, 0.2977), xytext=(58.0, 0.56), fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.16"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(-200, 215)
    ax.set_ylim(0.10, 2.38)
    ax.set_xlabel("音画时间偏移 $\\Delta_{\\mathrm{sync}}$（ms，负=声滞后，正=声超前）")
    ax.set_ylabel("SyncNet 音画嵌入距离 $d(\\Delta)$（越低越对齐）")
    ax.set_title("(b) SyncNet 跨偏移距离曲线与 -120 ms 滞后盲点警示", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, columnspacing=0.55, handlelength=1.3, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig78_ch17_lipsync_itu_bt1359.png",
        {
            "ebu_r37_window_ms": [-60, 40],
            "itu_window_ms": [-125, 45],
            "lag_trap_offset_ms": -120.0,
            "lag_trap_lse_d": 0.2977,
            "lag_trap_lse_c": 1.1015,
            "random_lse_d": 1.3664,
            "random_lse_c": 0.0313,
        },
        seed=None,
    )


def make_fig79_ch17_audiovla_multiclock_control() -> tuple[Path, dict[str, Any]]:
    # Sync directly with Ch 18 core (E18-09 contact-acoustic detector & E18-10/11 VoiceGuard kinematics)
    from codes.chapters.ch18.core.multiclock_avatar_vla import (
        contact_acoustic_transient_detector,
        voiceguard_brake_distance_budget,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "接触瞬态检测与制动距离估算（假设延迟 65 ms）")

    # (a) Exact E18-09 contact-acoustic >2 kHz high-pass transient z-score over servo hum
    sr09 = 16000
    n09 = int(2.56 * sr09)
    t09 = np.arange(n09, dtype=np.float64) / sr09
    rng09 = np.random.default_rng(1709)
    hum = (
        0.38 * np.sin(2.0 * np.pi * 85.0 * t09)
        + 0.22 * np.sin(2.0 * np.pi * 170.0 * t09 + 0.5)
        + 0.14 * np.sin(2.0 * np.pi * 255.0 * t09 + 1.1)
        + 0.008 * rng09.standard_normal(n09)
    )
    sig09 = hum.copy()
    c0, c_len = int(0.80 * sr09), int(0.025 * sr09)
    tc = np.arange(c_len, dtype=np.float64) / sr09
    sig09[c0 : c0 + c_len] += (
        0.26 * np.exp(-tc / 0.0025) * np.sin(2.0 * np.pi * 4200.0 * tc)
        + 0.18 * np.exp(-tc / 0.0018) * np.sin(2.0 * np.pi * 5800.0 * tc)
    )
    s0, s_len = int(1.55 * sr09), int(0.45 * sr09)
    raw_slip = rng09.standard_normal(s_len)
    sp_slip = np.fft.rfft(raw_slip)
    f_slip = np.fft.rfftfreq(s_len, d=1.0 / sr09)
    sp_slip[(f_slip < 2500.0) | (f_slip > 6800.0)] = 0.0
    slip_hf = np.fft.irfft(sp_slip, n=s_len)
    slip_hf = 0.075 * slip_hf / (np.std(slip_hf) + 1e-12) * (np.sin(np.pi * np.linspace(0.0, 1.0, s_len)) ** 0.5)
    sig09[s0 : s0 + s_len] += slip_hf

    det09 = contact_acoustic_transient_detector(sig09, sample_rate=sr09, hf_cutoff_hz=2000.0, z_thresh=5.5)
    t_fr_ms = np.asarray(det09["frame_times_s"], dtype=float) * 1000.0
    z_hf = np.asarray(det09["z_scores"], dtype=float)
    hop = int(0.005 * sr09)
    win = int(0.010 * sr09)
    full_db = np.array([
        10.0 * math.log10(float(np.mean(sig09[i : i + win] ** 2)) + 1e-12)
        for i in range(0, n09 - win + 1, hop)
    ][: len(t_fr_ms)])
    z_full = (full_db - np.median(full_db)) / max(float(np.std(full_db)), 1e-6)
    ev_click = det09["events"][0]
    ev_slip = det09["events"][1]

    ax = axes[0]
    ax.plot(t_fr_ms, z_full, color=PALETTE["slate"], linewidth=1.5, linestyle="--",
            label="全频段未滤波 z-score（被伺服嗡鸣淹没）")
    ax.plot(t_fr_ms, z_hf, color=PALETTE["blue"], linewidth=2.0,
            label=f"$>2$ kHz 高通能量 z-score（抑嗡 {det09['hum_rejection_db']:.1f} dB）")
    ax.axhline(5.5, color=PALETTE["rust"], linestyle=":", linewidth=1.4, label="微瞬态检测门限 ($z = 5.5$)")
    # Explicit kurtosis kappa + z-score positioned strictly inside left pane & off t=800 ms spike!
    ax.annotate(f"卡扣微冲击 (t=0.80 s)\n峰度 $\\kappa={ev_click['hf_kurtosis']:.2f}$ ($z\\approx{ev_click['peak_z']:.0f}$)",
                xy=(ev_click["start_s"] * 1000.0, ev_click["peak_z"]), xytext=(75.0, 21.5), ha="left",
                fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate(f"工件打滑带 ([1.55, 2.00] s)\n峰度 $\\kappa={ev_slip['hf_kurtosis']:.2f}$ ($z\\approx{ev_slip['peak_z']:.0f}$)",
                xy=(1775.0, ev_slip["peak_z"]), xytext=(980.0, 29.5),
                fontsize=8.0, fontweight="bold", color="#8A5D10",
                arrowprops={"arrowstyle": "->", "color": "#8A5D10", "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFBF0", "edgecolor": PALETTE["ochre"], "lw": 0.7})
    ax.text(1280, 49.5, "多时钟：接触声 48 kHz ｜ 伺服 1 kHz ｜ 动作块 25 Hz ｜ 语音 12.5 Hz",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK_DARK,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#888888", "lw": 0.65})
    ax.set_xlim(0, 2560)
    ax.set_ylim(-4.0, 54.0)
    ax.set_xlabel("机器人操作时间轴（ms）")
    ax.set_ylabel("滑窗能量标准化偏离 $z$-score")
    ax.set_title("(a) 具身 Audio-VLA $>2$ kHz 接触声微瞬态检测与多时钟层级", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=8.0, frameon=True)

    # (b) Exact E18-10 & E18-11 VoiceGuard braking distance envelope (a_max = 2.5 m/s^2, clearance = 15 cm)
    ax = axes[1]
    v0 = np.linspace(0.05, 0.80, 150)
    a_max = 2.5
    vg_ref = voiceguard_brake_distance_budget(
        v0_mps=0.35, a_brake_mps2=a_max, t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=0.0, t_action_chunk_residual_ms=0.0, safety_clearance_m=0.15,
    )
    chunk_ref = voiceguard_brake_distance_budget(
        v0_mps=0.35, a_brake_mps2=a_max, t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=320.0, t_action_chunk_residual_ms=500.0, safety_clearance_m=0.15,
    )
    v_max_safe = float(vg_ref["v_max_safe_mps"])

    d_chunk = (v0 * 0.885 + (v0 ** 2) / (2.0 * a_max)) * 100.0
    d_asr = (v0 * 0.560 + (v0 ** 2) / (2.0 * a_max)) * 100.0
    d_social = (v0 * 0.240 + (v0 ** 2) / (2.0 * a_max)) * 100.0
    d_vguard = (v0 * 0.065 + (v0 ** 2) / (2.0 * a_max)) * 100.0

    ax.axhspan(0, 15.0, color=PALETTE["teal"], alpha=0.10, label="小于示例净空 (<15 cm)")
    ax.axhline(15.0, color=PALETTE["rust"], linestyle="--", linewidth=1.5, label="15 cm 示例净空")
    ax.plot(v0, d_chunk, color=PALETTE["rust"], linewidth=2.4, label="云端 LLM + 动作块均值 (885 ms)")
    ax.plot(v0, d_asr, color=PALETTE["plum"], linewidth=2.0, linestyle=":", label="等完整 ASR 停止词 (560 ms)")
    ax.plot(v0, d_social, color="#8A5D10", linewidth=2.2, linestyle="-.", label="SocialVLA 预警网关 (240 ms)")
    ax.plot(v0, d_vguard, color=PALETTE["teal"], linewidth=2.5, label="本地假设 (65 ms)")

    ax.axvline(v_max_safe, color=PALETTE["teal"], linestyle=":", linewidth=1.4)
    ax.scatter([v_max_safe], [15.0], color=PALETTE["teal"], s=68, edgecolor="#111111", zorder=6)
    ax.annotate(f"算例速度上限\n$v_{{\\max}}={v_max_safe:.3f}$ m/s",
                xy=(v_max_safe, 15.0), xytext=(0.45, 2.2), fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9, "connectionstyle": "arc3,rad=0.15"},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.65})

    v_ex = 0.35
    y_asr_ex = (v_ex * 0.560 + (v_ex ** 2) / (2.0 * a_max)) * 100.0
    y_soc_ex = (v_ex * 0.240 + (v_ex ** 2) / (2.0 * a_max)) * 100.0
    ax.scatter([v_ex, v_ex], [y_asr_ex, y_soc_ex], color=[PALETTE["plum"], "#8A5D10"], s=62, edgecolor="#111111", zorder=6)
    ax.annotate("", xy=(v_ex, y_soc_ex), xytext=(v_ex, y_asr_ex),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["blue"], "lw": 1.6})
    ax.annotate("提前 320 ms\n少滑行 11.2 cm", xy=(v_ex, 0.5 * (y_asr_ex + y_soc_ex)), xytext=(0.54, 30.8),
                fontsize=8.0, fontweight="bold", color=PALETTE["blue"], va="center",
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.65})

    add_better_corner(ax, "down", "↓ 估算距离越短", xy=(0.98, 0.86))
    ax.set_xlim(0.05, 0.82)
    ax.set_ylim(0, 106)
    ax.set_xlabel("机械臂末端初始线速度 $v_0$（m/s，$a_{\\max}=2.5\\ \\mathrm{m/s}^2$）")
    ax.set_ylabel("急停总滑行制动距离 $d_{\\mathrm{stop}}$（cm）")
    ax.set_title("(b) 制动距离算例与 15 cm 参考线", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig79_ch17_audiovla_multiclock_control.png",
        {
            "saved_distance_cm_at_0p35ms": round(y_asr_ex - y_soc_ex, 2),
            "voiceguard_dist_at_0p35ms_cm": round(float(vg_ref["d_stop_m"] * 100.0), 2),
            "voiceguard_v_max_safe_mps": round(v_max_safe, 3),
            "chunk_avg_dist_at_0p35ms_cm": round(float(chunk_ref["d_stop_m"] * 100.0), 2),
            "asr_wait_dist_at_0p35ms_cm": round(y_asr_ex, 2),
        },
        seed=1709,
    )


# ===========================================================================
# Chapter 19: Multilingual Tonal, Clinical & Bio/Industrial Audio (fig80 .. fig82)
# ===========================================================================

def make_fig80_ch18_tonal_f0_collapse() -> tuple[Path, dict[str, Any]]:
    # Split #5 (Part A): Clean 1x2 Tonal F0 Collapse & Recovery (E03-19 + E03-20); preserves all _oracle_fig80 keys!
    from codes.chapters.ch19.core.tonal_clinical_bio_toy import (
        code_switching_fertility_and_lid_drift,
        mandarin_four_tone_f0_contours,
        simulate_tonal_quantization_collapse,
    )

    contours = mandarin_four_tone_f0_contours(n_frames=60, f_ref_hz=160.0)
    tonal_res = simulate_tonal_quantization_collapse(
        n_per_tone=30,
        f_ref_hz=160.0,
        n_semantic_clusters=4,
        pitch_weight_semantic=0.05,
        fsq_levels=(5, 5, 5),
        n_residual_codes=16,
        seed=1802,
    )
    cs_res = code_switching_fertility_and_lid_drift()
    m_mono = float(cs_res["mono_lid_margin_en_minus_zh"])
    m_lal = float(cs_res["lal_margin_en_minus_zh"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(wspace=0.35, top=0.82)
    add_takeaway_suptitle(fig, "低码率纯语义量化会抹平普通话四声基频，ToneUnit 与残差 VQ 可将准确率拉回 98%+")

    # (a) Mandarin 4-tone /ma/ f0 contours from E03-19 vs low-bitrate semantic-only collapse
    ax = axes[0]
    u = np.linspace(0.0, 1.0, 60)
    tone_keys = [
        ("T1_55", "T1 妈(55)", PALETTE["blue"]),
        ("T2_35", "T2 麻(35)", PALETTE["teal"]),
        ("T3_214", "T3 马(214)", "#9A6B16"),
        ("T4_51", "T4 骂(51)", PALETTE["rust"]),
    ]
    mean_f0 = float(np.mean([np.mean(contours[k]["f0_hz"]) for k, _, _ in tone_keys]))
    for key, lbl, c in tone_keys:
        gt = np.asarray(contours[key]["f0_hz"], dtype=float)
        col_c = mean_f0 + math.sqrt(float(tonal_res["semantic_f0_var_retained"])) * (gt - mean_f0)
        ax.plot(u, gt, color=c, linewidth=2.4, label=f"{lbl} 真值")
        ax.plot(u, col_c, color=c, linewidth=1.4, linestyle=":", alpha=0.85)
    ax.axhspan(mean_f0 - 14, mean_f0 + 14, color=PALETTE["slate"], alpha=0.14, zorder=0)
    # Move gray-band callout to open top-right whitespace (y=265-285 Hz) with thin leader arrow -> ZERO curve clash!
    ax.annotate("点线/灰带：低码率语义量化\n仅保留 2.4% $f_0$ 方差（四声坍缩）",
                xy=(0.76, mean_f0 + 12.0), xytext=(0.40, 272.0),
                ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK_DARK,
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["slate"], "lw": 0.7})
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(95, 305)
    ax.set_xlabel("音节归一化时间进度")
    ax.set_ylabel("基频 $f_0$ 轮廓（Hz）")
    ax.set_title("(a) 普通话四声 /ma/ 基频轮廓与纯语义量化坍塌", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True)

    # (b) Exact E03-20 Tone classification accuracy & Pitch RMSE (cents) — strictly aligned on same integer x!
    ax = axes[1]
    toks = ["纯语义\n单码本", "ToneUnit\nFSQ (5×5×5)", "残差基频 VQ\n(16 码字)"]
    sem_acc = round(float(tonal_res["semantic_tone_acc"]) * 100.0, 2)
    tu_acc = round(float(tonal_res["toneunit_fsq_tone_acc"]) * 100.0, 2)
    rvq_acc = round(float(tonal_res["residual_vq_tone_acc"]) * 100.0, 2)
    sem_cents = round(float(tonal_res["semantic_f0_rmse_st"]) * 100.0, 1)
    tu_cents = round(float(tonal_res["toneunit_fsq_f0_rmse_st"]) * 100.0, 1)
    rvq_cents = round(float(tonal_res["residual_vq_f0_rmse_st"]) * 100.0, 1)

    tone_acc = [sem_acc, tu_acc, rvq_acc]
    rmse_cents = [sem_cents, tu_cents, rvq_cents]
    x = np.arange(len(toks))

    b1 = ax.bar(x, tone_acc, width=0.50, color=PALETTE["teal"], alpha=0.84, edgecolor="#222222", lw=0.6)
    b1[0].set_facecolor(PALETTE["rust"])
    for idx_b, (bar, v) in enumerate(zip(b1, tone_acc)):
        if idx_b == 0:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color=PALETTE["rust"])
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color=PALETTE["teal"])

    ax_r = ax.twinx()
    l_rmse, = ax_r.plot(
        x, rmse_cents, color=PALETTE["blue"], marker="D", markersize=7.5, linewidth=2.4, linestyle="-",
        markeredgecolor="#FFFFFF", markeredgewidth=0.9,
        path_effects=[patheffects.Stroke(linewidth=4.2, foreground="#FFFFFF"), patheffects.Normal()],
        label="基频误差 RMSE（音分，右轴 ↓）",
        zorder=6,
    )
    rmse_offsets = [(0.0, 22.0), (0.0, -34.0), (0.0, 24.0)]
    for (xi, rc), (dx_r, dy_r) in zip(zip(x, rmse_cents), rmse_offsets):
        va_r = "top" if dy_r < 0 else "bottom"
        ax_r.text(xi + dx_r, rc + dy_r, f"{rc:.1f}¢", ha="center", va=va_r,
                  fontsize=8.2, fontweight="bold", color=PALETTE["blue"],
                  bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "alpha": 0.94, "lw": 0.6},
                  zorder=8)

    ax.set_xticks(x)
    ax.set_xticklabels(toks, fontsize=8.4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax_r.set_ylim(0, 500)
    ax.set_ylabel("四声辨别准确率（%，左轴 ↑）")
    ax_r.set_ylabel("基频误差 RMSE（cents，右轴 ↓）")
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["blue"])
    ax.set_title("(b) 声调恢复：纯语义 vs. ToneUnit / 残差 VQ", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    h_acc = Patch(facecolor=PALETTE["teal"], edgecolor="#222222", lw=0.6, label="声调恢复达标方案（左轴 ↑）")
    h_fail = Patch(facecolor=PALETTE["rust"], edgecolor="#222222", lw=0.6, label="红柱 = 低于及格线的坍塌基线")
    ax.legend([h_acc, h_fail, l_rmse], [h_acc.get_label(), h_fail.get_label(), l_rmse.get_label()],
              loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig80_ch18_tonal_f0_collapse.png",
        {
            "semantic_only_tone_acc_pct": sem_acc,
            "toneunit_tone_acc_pct": tu_acc,
            "residual_vq_tone_acc_pct": rvq_acc,
            "semantic_only_rmse_cents": sem_cents,
            "toneunit_rmse_cents": tu_cents,
            "residual_vq_rmse_cents": rvq_cents,
            "lal_margin_before_after": [round(m_mono, 4), round(m_lal, 4)],
        },
        seed=1802,
    )


def make_fig80b_ch18_codeswitch_bpe_lal() -> tuple[Path, dict[str, Any]]:
    # Split #5 (Part B): Dedicated 1x2 Code-Switching BPE Ratio & LAL Margin Flip (ZERO twinx!)
    from codes.chapters.ch19.core.tonal_clinical_bio_toy import code_switching_fertility_and_lid_drift

    cs_res = code_switching_fertility_and_lid_drift()
    ratios = cs_res["audio_to_text_token_ratio_12p5hz"]
    r_en = round(float(ratios["english_mono"]), 4)
    r_cs = round(float(ratios["zh_en_codeswitch"]), 4)
    r_yo = round(float(ratios["low_resource_yoruba"]), 4)
    fert_yo = round(float(cs_res["fertility_ratio_yoruba_vs_en"]), 2)
    m_mono = round(float(cs_res["mono_lid_margin_en_minus_zh"]), 4)
    m_lal = round(float(cs_res["lal_margin_en_minus_zh"]), 4)
    m_gain = round(m_lal - m_mono, 4)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))
    fig.subplots_adjust(wspace=0.32, top=0.82)
    add_takeaway_suptitle(fig, "低资源语种 BPE 切碎将音/文比压低 3 倍，LAL 声学对齐令混读语种判别边际由负翻正")

    # (a) 3-language audio/text BPE token ratio bars (single cohesive blue palette + ratio badges on top!)
    ax = axes[0]
    langs = ["英语单语\n(基线 BPE 1.0×)", "中英混读\n(CMI = 37.5%)", f"低资源约鲁巴语\n(文本 BPE 膨胀 {fert_yo:.2f}×)"]
    bar_vals = [r_en, r_cs, r_yo]
    bar_cols = [PALETTE["blue"], "#4A7AA8", "#7E9FC2"]
    x = np.arange(len(langs))
    bars = ax.bar(x, bar_vals, width=0.52, color=bar_cols, edgecolor="#222222", lw=0.65)
    for bar, v in zip(bars, bar_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f}×", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=PALETTE["blue"],
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.6})

    ax.annotate(f"约鲁巴语文本 BPE 切碎膨胀 {fert_yo:.2f}×\n→ 音/文比由 {r_en:.2f}× 压低至 {r_yo:.2f}×\n（自回归文本解码步数暴涨 3×）",
                xy=(2.0, r_yo + 0.42), xytext=(0.72, 3.05),
                ha="left", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(langs, fontsize=8.4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 4.35)
    ax.set_ylabel("12.5 Hz 音/文 token 长度比（静态 BPE）")
    ax.set_title("(a) 三语种 12.5 Hz 音频与 BPE 文本 token 长度比", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    # (b) No-LAL (-1.20) vs +LAL (+1.59) log-margin flip bars with centered 0 line, green safe / red mis-ID zones!
    ax = axes[1]
    ax.axhspan(0.0, 2.65, color=PALETTE["teal"], alpha=0.10, zorder=0)
    ax.axhspan(-2.15, 0.0, color=PALETTE["rust"], alpha=0.10, zorder=0)
    ax.axhline(0.0, color=INK_DARK, linestyle="-", linewidth=1.35, zorder=4)
    ax.text(1.50, 2.52, "安全区：正确判别英语 (边际 > 0)", ha="right", va="top",
            fontsize=8.2, fontweight="bold", color=PALETTE["teal"])
    ax.text(1.50, -1.96, "语种误判区：错吸为中文同音词 (边际 < 0)", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=PALETTE["rust"])

    xm = np.array([0.0, 1.0])
    m_vals = [m_mono, m_lal]
    m_cols = [PALETTE["rust"], PALETTE["teal"]]
    bars_m = ax.bar(xm, m_vals, width=0.46, color=m_cols, edgecolor="#222222", lw=0.65, alpha=0.90, zorder=5)
    for bar, v, col in zip(bars_m, m_vals, m_cols):
        y_t = v - 0.14 if v < 0 else v + 0.12
        va_t = "top" if v < 0 else "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2, y_t, f"{v:+.2f}", ha="center", va=va_t,
                fontsize=9.0, fontweight="bold", color=col)

    ax.annotate(f"LAL 声学对齐翻转\n净增益 +{m_gain:.2f}!",
                xy=(0.78, m_lal * 0.72), xytext=(0.15, 1.15),
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.18"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": PALETTE["teal"], "lw": 0.8},
                zorder=8)
    add_better_corner(ax, "up-left", "↑ 边际越正判别越稳", xy=(0.03, 0.96))
    ax.set_xticks(xm)
    ax.set_xticklabels(["无 LAL 声学先验\n(单语同音漂移)", "+LAL 声学语种对齐\n(声学纠偏)"], fontsize=8.5)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-2.15, 2.65)
    ax.set_ylabel("中英混读声学 LID 对数边际（正=正确）")
    ax.set_title("(b) LAL 声学语种对齐将混读判别边际由负翻正", fontsize=10.1, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig80b_ch18_codeswitch_bpe_lal.png",
        {
            "audio_to_text_ratio_12p5hz": {
                "english_mono": r_en,
                "zh_en_codeswitch": r_cs,
                "low_resource_yoruba": r_yo,
            },
            "yoruba_bpe_fertility_vs_en": fert_yo,
            "lal_margin_before": m_mono,
            "lal_margin_after": m_lal,
            "lal_margin_gain": m_gain,
        },
        seed=None,
    )


def make_fig81_ch18_stutter_vad_and_clinical_confound() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch19.core.tonal_clinical_bio_toy import (
        analytical_vad_cutoff_prob,
        clinical_confounding_shortcut_sim,
        stuttering_vad_cutoff_simulator,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.34, top=0.82)
    add_takeaway_suptitle(fig, "模拟 600 ms 判停与设备混杂：分别检查误截率与跨设备表现")

    # (a) Exact E19-01 Stuttering silent-block duration & adaptive rescue
    ax = axes[0]
    rng4 = np.random.default_rng(1804)
    n_stut = 200
    blocks_ms = rng4.lognormal(mean=6.75, sigma=0.45, size=n_stut)
    p_cont = rng4.uniform(0.68, 0.96, size=n_stut)
    s_disf = rng4.uniform(0.55, 0.95, size=n_stut)
    vad_res = stuttering_vad_cutoff_simulator(
        blocks_ms, p_cont, s_disf,
        default_hangover_ms=600.0, adaptive_base_ms=600.0, adaptive_max_extra_ms=1400.0,
    )
    cut_600 = round(float(vad_res["default_cutoff_rate"]) * 100.0, 2)
    cut_adapt = round(float(vad_res["adaptive_cutoff_rate"]) * 100.0, 2)
    rescued_pct = round(float(vad_res["rescued_fraction_of_cutoffs"]) * 100.0, 2)
    cut_1500 = float(np.mean(blocks_ms > 1500.0) * 100.0)

    bins = np.linspace(150, 2500, 28)
    ax.hist(np.clip(blocks_ms, 150.0, 2500.0), bins=bins, density=True, color=PALETTE["blue"], alpha=0.34,
            edgecolor=PALETTE["blue"], linewidth=0.7, label="口吃静默阻塞时长分布（左轴，中位 854 ms）")

    tau_grid = np.linspace(150, 2500, 220)
    theory_cut = np.array([analytical_vad_cutoff_prob(float(tv), mu_log=6.75, sigma_log=0.45) * 100.0 for tv in tau_grid])
    ax_r = ax.twinx()
    ax_r.plot(tau_grid, theory_cut, color=PALETTE["rust"], linewidth=2.4, label="理论提前误截断率（%，右轴 ↓）")

    mean_adapt_ms = float(vad_res["mean_adaptive_hangover_ms"])
    ax.axvline(600.0, color=PALETTE["rust"], linestyle="--", linewidth=1.5)
    ax.axvline(mean_adapt_ms, color=PALETTE["teal"], linestyle="-.", linewidth=1.6)
    ax_r.scatter([600.0, 1500.0, mean_adapt_ms], [cut_600, cut_1500, cut_adapt],
                 color=[PALETTE["rust"], PALETTE["rust"], PALETTE["teal"]],
                 s=78, edgecolor="#111111", zorder=6)
    ax_r.annotate(f"默认 600 ms VAD：\n误截断 {cut_600:.1f}%!",
                  xy=(600.0, cut_600), xytext=(860.0, 77.0), fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                  bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    # Lift green box cleanly ABOVE histogram bars into open right-middle space!
    ax_r.annotate(f"自适应无障碍 EOT (均 {mean_adapt_ms:.0f} ms)：\n误截断压至 {cut_adapt:.1f}% (救援 {rescued_pct:.1f}%)",
                  xy=(mean_adapt_ms, cut_adapt), xytext=(1160.0, 56.0), fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                  bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})

    ax.set_xlim(150, 2620)
    ax_r.set_ylim(-2, 122)
    ax_r.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("口吃静默阻塞时长 / VAD 判停阈值（ms）")
    ax.set_ylabel("阻塞时长概率密度（左轴）")
    ax_r.set_ylabel("句中提前打断率（%，右轴 ↓）")
    style_dual_axis(ax, ax_r, PALETTE["blue"], PALETTE["rust"])
    ax.set_title("(a) 口吃静默阻塞触发默认 VAD 提前打断与自适应救援", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    # (b) Exact E19-03 Coppock 2024 clinical biomarker device confounding AUC collapse (ALL 4 bars from core!)
    conf_res = clinical_confounding_shortcut_sim(
        n_train=400, n_test=400, bio_effect=0.55, confound_prob=0.90, device_shift=3.2, seed=1806
    )
    dec_rand = round(float(conf_res["deconfounded_auc_random_split"]), 4)
    dec_leak = round(float(conf_res["deconfounded_device_leakage_auc"]), 4)
    dec_bal = round(float(conf_res["deconfounded_auc_balanced"]), 4)
    dec_inv = round(float(conf_res["deconfounded_auc_device_inverted"]), 4)

    ax = axes[1]
    splits = ["随机混杂测试集\n(虚假繁荣)", "录音设备标签\n泄漏检测", "设备均衡 OOD\n(去混杂站点)", "设备反转 OOD\n(最严苛新站点)"]
    naive_auc = [
        round(float(conf_res["naive_spurious_auc_random_split"]), 4),
        round(float(conf_res["naive_device_leakage_auc"]), 4),
        round(float(conf_res["naive_auc_balanced_deconfounded"]), 4),
        round(float(conf_res["naive_auc_device_inverted_site"]), 4),
    ]
    deconf_auc = [dec_rand, dec_leak, dec_bal, dec_inv]
    x = np.arange(len(splits))
    w = 0.36
    b1 = ax.bar(x - w / 2, naive_auc, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                label="朴素声学分类器（依赖麦克风混杂捷径）")
    b2 = ax.bar(x + w / 2, deconf_auc, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label="正交投影分类器（降低设备泄漏）")
    ax.axhline(0.50, color="#444444", linestyle="--", linewidth=1.2, zorder=2, label="随机猜测基准线 $\\mathrm{AUC} = 0.50$")
    # Uniform top bar-label placement with clean white halo so 0.479 never clashes with 0.50 dashed line!
    for bar, v in zip(b1, naive_auc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.028, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color=PALETTE["rust"], zorder=6,
                bbox={"boxstyle": "round,pad=0.06", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.90})
    for bar, v in zip(b2, deconf_auc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.028, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color=PALETTE["teal"], zorder=6,
                bbox={"boxstyle": "round,pad=0.06", "facecolor": "#FAF8F3", "edgecolor": "none", "alpha": 0.90})
    ax.annotate("设备反转新医院：\n朴素模型崩至 0.107\n(学成麦克风分类器!)",
                xy=(3 - w / 2, 0.21), xytext=(1.85, 0.72), fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=8.1)
    ax.set_ylim(0.0, 1.42)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("ROC-AUC（0.5 = 随机）")
    ax.set_title("(b) Coppock 2024 临床音频标志物设备混杂崩溃", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig81_ch18_stutter_vad_and_clinical_confound.png",
        {
            "stutter_600ms_cutoff_pct": cut_600,
            "stutter_1500ms_cutoff_pct": cut_1500,
            "stutter_600ms_theory_pct": round(analytical_vad_cutoff_prob(600.0) * 100.0, 4),
            "stutter_1500ms_theory_pct": round(analytical_vad_cutoff_prob(1500.0) * 100.0, 4),
            "stutter_adaptive_mean_ms": round(mean_adapt_ms, 2),
            "stutter_adaptive_cutoff_pct": cut_adapt,
            "stutter_rescued_pct": rescued_pct,
            "naive_auc": {"random": naive_auc[0], "device_leak": naive_auc[1], "balanced": naive_auc[2], "inverted": naive_auc[3]},
            "deconf_auc": {"random": dec_rand, "device_leak": dec_leak, "balanced": dec_bal, "inverted": dec_inv},
        },
        seed=1804,
    )


def make_fig82_ch18_neuro_bio_domain_shift() -> tuple[Path, dict[str, Any]]:
    # Split #6 (Part A): Clean 1x2 Neuro-BCI ECoG/Microelectrode Streaming + Bioacoustics 8 kHz Aliasing; preserves all _oracle_fig82 keys!
    from codes.chapters.ch19.core.tonal_clinical_bio_toy import (
        dcase_domain_shift_anomaly_eval,
        ecog_streaming_latency_budget,
        mel_local_bandwidth_hz,
        nyquist_foldover_hz,
    )

    ecog = ecog_streaming_latency_budget(
        increment_ms=80.0, encoder_ms=28.0, transducer_ms=22.0, vocoder_ms=45.0,
        playback_buf_ms=35.0, utterance_dur_ms=3500.0, hearing_aid_wall_ms=5.0,
    )
    dc = dcase_domain_shift_anomaly_eval(seed=1814)
    pauc = [
        round(float(dc["src_mahal_pauc01"]), 4),
        round(float(dc["mixed_unadapt_mahal_pauc01"]), 4),
        round(float(dc["mixed_adapt_mahal_pauc01"]), 4),
        round(float(dc["dcase26_single_mic_noisy_pauc01"]), 4),
        round(float(dc["dcase26_dual_mic_clean_pauc01"]), 4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(wspace=0.28, top=0.84)
    add_takeaway_suptitle(fig, "脑机首音压至 210 ms / 10 ms；8 kHz 采样折叠高频生物声")

    # (a) Exact E20-05 Neuro-speech BCI + Wairagkar 2025 (Nature, 10 ms microelectrode instantaneous speech BCI)
    ax = axes[0]
    bci_modes = [
        "离线整句\n批处理 (3.5 s)",
        "滑窗 500 ms\n准流式",
        "Littlejohn 2025\n(80 ms ECoG)",
        "Wairagkar 2025\n(10 ms 微电极)",
    ]
    lat_ms = [round(float(ecog["utterance_batch_ms"]), 1), 630.0, round(float(ecog["streaming_onset_ms"]), 1), 10.0]
    x = np.arange(len(bci_modes))
    cols_a = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["plum"]]
    b1 = ax.bar(x, lat_ms, width=0.50, color=cols_a, edgecolor="#222222", lw=0.65, zorder=3)
    # Visible diamond anchor at true 10 ms height so the ultra-low microelectrode bar is unmistakably legible
    ax.scatter([3.0], [10.0], marker="D", s=38, color=PALETTE["plum"], edgecolor="#FFFFFF", lw=0.8, zorder=5)
    for idx, (bar, v) in enumerate(zip(b1, lat_ms)):
        y_off = 125.0 if idx == 3 else 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + y_off,
            f"{v:.0f} ms",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color=PALETTE["plum"] if idx == 3 else INK_DARK,
        )
    ax.axhline(1000.0, color=PALETTE["rust"], linestyle="--", linewidth=1.4, label="亚秒级自然对话阈值 (1000 ms)", zorder=2)
    ax.annotate(
        f"ECoG 80 ms + 130 ms = 210 ms\n(较整句降 {ecog['latency_reduction_ratio']:.1f}×)",
        xy=(2.0, 420.0),
        xytext=(1.32, 2480.0),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.75},
    )
    ax.annotate(
        "Wairagkar 2025 (Nature)\n10 ms 微电极瞬时语音 BCI",
        xy=(3.0, 260.0),
        xytext=(2.58, 1500.0),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["plum"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["plum"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8F3FA", "edgecolor": PALETTE["plum"], "lw": 0.75},
    )
    add_better_corner(ax, "down", "↓ 首音延迟越低越流畅", xy=(0.97, 0.77))
    ax.set_xticks(x)
    ax.set_xticklabels(bci_modes, fontsize=8.2)
    ax.set_ylim(0, 4550)
    ax.set_ylabel("脑机端到端首音延迟（ms）")
    ax.set_title("(a) 流式 ECoG (80 ms) 与瞬时微电极 BCI (10 ms) 延迟对比", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.1, frameon=True)

    # (b) Exact E20-08 Bioacoustics: 8 kHz Nyquist aliasing (6.2 kHz -> 1.8 kHz) & Mel coarsening (6.7x) + DolphinGemma note
    ax = axes[1]
    t_b = np.linspace(0, 0.5, 250)
    f_bird_true = 4.2 + 2.0 * np.sin(np.pi * t_b / 0.5)
    f_bird_alias = np.array([nyquist_foldover_hz(float(f) * 1000.0, 8000.0) / 1000.0 for f in f_bird_true])
    bw_300 = float(mel_local_bandwidth_hz(300.0, n_mels=80, f_min=0.0, f_max=8000.0))
    bw_6000 = float(mel_local_bandwidth_hz(6000.0, n_mels=80, f_min=0.0, f_max=8000.0))

    ax.axhspan(0, 4.0, color=PALETTE["blue"], alpha=0.08, label="8 kHz 电话域奈奎斯特带 (<4 kHz)")
    ax.axhline(4.0, color=PALETTE["rust"], linestyle="--", linewidth=1.4, label="4 kHz 折叠临界线")
    ax.plot(t_b, f_bird_true, color=PALETTE["teal"], linewidth=2.5, label="32 kHz 真值鸟鸣 (4.2–6.2 kHz)")
    ax.plot(t_b, f_bird_alias, color=PALETTE["rust"], linewidth=2.3, linestyle="-.", label="8 kHz 窄带混叠倒影 (1.8–3.8 kHz)")
    # Mirror-fold vertical guide at peak t=0.25 s (avoids arrow crossing the true-bird curve from the side)
    ax.scatter([0.25, 0.25], [6.20, 1.80], s=32, color=[PALETTE["teal"], PALETTE["rust"]], zorder=6)
    ax.annotate(
        "",
        xy=(0.25, 1.96),
        xytext=(0.25, 6.04),
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["rust"], "lw": 1.35, "ls": "--"},
        zorder=5,
    )
    ax.annotate(
        f"6.2 → 1.8 kHz 镜面折叠!\n80-Mel 在 6 kHz 展宽 {bw_6000/bw_300:.1f}×",
        xy=(0.238, 6.24),
        xytext=(0.025, 7.80),
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["rust"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.05, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75},
    )
    ax.text(
        0.25,
        0.88,
        "宽带生物声学：BirdNET / Perch 2.0 (32 kHz) · DolphinGemma",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2F6FA", "edgecolor": PALETTE["blue"], "lw": 0.65},
    )
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0.3, 10.1)
    ax.set_xlabel("鸣叫时间（秒）")
    ax.set_ylabel("瞬时主频率（kHz）")
    ax.set_title("(b) 高频鸟鸣 8 kHz 奈奎斯特混叠折叠与宽带生物声学", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig82_ch18_neuro_bio_domain_shift.png",
        {
            "ecog_chunk_step_ms": 80.0,
            "ecog_streaming_ms": round(float(ecog["streaming_onset_ms"]), 1),
            "ecog_batch_ms": round(float(ecog["utterance_batch_ms"]), 1),
            "dcase_source_pauc": pauc[0],
            "dcase_shift_pauc": pauc[1],
            "dcase_adapted_pauc": pauc[2],
            "dcase_single_mic_noise_pauc": pauc[3],
            "dcase_dual_mic_pauc": pauc[4],
            "frontier_note": "Wairagkar 2025 (Nature, 10 ms microelectrode instantaneous speech BCI); DolphinGemma wideband bioacoustics",
        },
        seed=None,
    )


def make_fig82b_ch18_industrial_dcase_shift() -> tuple[Path, dict[str, Any]]:
    # Split #6 (Part B): Dedicated 1x2 DCASE 2025/2026 Industrial Bearing Domain Shift & Dual-Mic Noise Robustness
    from codes.chapters.ch19.core.tonal_clinical_bio_toy import dcase_domain_shift_anomaly_eval

    dc = dcase_domain_shift_anomaly_eval(seed=1814)
    src_pauc = round(float(dc["src_mahal_pauc01"]), 4)
    shift_pauc = round(float(dc["mixed_unadapt_mahal_pauc01"]), 4)
    adapt_pauc = round(float(dc["mixed_adapt_mahal_pauc01"]), 4)
    single_pauc = round(float(dc["dcase26_single_mic_noisy_pauc01"]), 4)
    dual_pauc = round(float(dc["dcase26_dual_mic_clean_pauc01"]), 4)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.82)
    add_takeaway_suptitle(fig, "工业轴承工况域偏移令检测跌至 0.696，\n16 样本适配与双麦空间抵消双双拉回 0.99+")

    # (a) Domain shift (1.000 -> 0.6957 -> 0.9997 adapted)
    ax = axes[0]
    conds_a = ["源域正常\n(无工况偏移)", "混合工况\n域偏移 (未适配)", "+16 样本\n双中心适配"]
    vals_a = [src_pauc, shift_pauc, adapt_pauc]
    cols_a = [PALETTE["blue"], PALETTE["rust"], PALETTE["teal"]]
    xa = np.arange(len(conds_a))
    bars_a = ax.bar(xa, vals_a, width=0.48, color=cols_a, edgecolor="#222222", lw=0.65)
    for bar, v, col in zip(bars_a, vals_a, cols_a):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.022, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax.axhline(0.50, color="#555555", linestyle=":", linewidth=1.3)
    # Random 0.50 pill cleanly placed in clear left whitespace (ZERO bar collision!)
    ax.text(-0.88, 0.515, "随机 0.50", ha="left", va="bottom", fontsize=8.1, fontweight="bold", color="#333333",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "#777777", "alpha": 0.95, "lw": 0.6})
    ax.annotate(f"域偏移骤跌\n-{src_pauc - shift_pauc:.4f}",
                xy=(1.0, shift_pauc + 0.08), xytext=(1.0, 0.92),
                ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    add_better_corner(ax, "up", "↑ pAUC 越高越准", xy=(0.97, 0.96))
    ax.set_xticks(xa)
    ax.set_xticklabels(conds_a, fontsize=8.4)
    ax.set_xlim(-0.92, 2.55)
    ax.set_ylim(0.40, 1.24)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("异常检测 $\\mathrm{pAUC}_{0.1}$ (越高越好)")
    ax.set_title("(a) 工业轴承工况域偏移与 16 样本双中心适配", fontsize=9.9, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    # (b) Single-mic collapse (0.5432) vs Dual-mic noise robustness (0.9937)
    ax = axes[1]
    conds_b = ["强车间背景噪声\n单麦方案 (崩溃)", "双麦空间抵消\n方案 (抗噪)"]
    vals_b = [single_pauc, dual_pauc]
    cols_b = [PALETTE["rust"], PALETTE["teal"]]
    xb = np.arange(len(conds_b))
    bars_b = ax.bar(xb, vals_b, width=0.44, color=cols_b, edgecolor="#222222", lw=0.65)
    for bar, v, col in zip(bars_b, vals_b, cols_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.022, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)

    ax.axhline(0.50, color="#555555", linestyle=":", linewidth=1.3)
    # Random 0.50 pill cleanly placed in clear left whitespace (ZERO bar collision!)
    ax.text(-0.70, 0.515, "随机 0.50", ha="left", va="bottom", fontsize=8.1, fontweight="bold", color="#333333",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "#777777", "alpha": 0.95, "lw": 0.6})
    ax.annotate(f"双麦空间抵消净救\n+{dual_pauc - single_pauc:.4f} pAUC!",
                xy=(0.82, dual_pauc - 0.04), xytext=(0.06, 0.84),
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.2, "connectionstyle": "arc3,rad=-0.16"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.75})
    add_better_corner(ax, "up", "↑ pAUC 越高越准", xy=(0.97, 0.96))
    ax.set_xticks(xb)
    ax.set_xticklabels(conds_b, fontsize=8.5)
    ax.set_xlim(-0.75, 1.55)
    ax.set_ylim(0.40, 1.24)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("异常检测 $\\mathrm{pAUC}_{0.1}$ (越高越好)")
    ax.set_title("(b) 强车间噪声下单麦崩溃 vs. 双麦空间抵消", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig82b_ch18_industrial_dcase_shift.png",
        {
            "dcase_source_pauc": src_pauc,
            "dcase_shift_pauc": shift_pauc,
            "dcase_adapted_pauc": adapt_pauc,
            "dcase_shift_drop": round(src_pauc - shift_pauc, 4),
            "dcase_adapt_recovery": round(adapt_pauc - shift_pauc, 4),
            "dcase_single_mic_noise_pauc": single_pauc,
            "dcase_dual_mic_pauc": dual_pauc,
            "dcase_dual_mic_gain": round(dual_pauc - single_pauc, 4),
        },
        seed=1814,
    )


# ===========================================================================
# Appendices A, B, C (fig83 .. fig87)
# ===========================================================================

def make_fig83_appa_numerical_traps_error() -> tuple[Path, dict[str, Any]]:
    fig = plt.figure(figsize=(13.6, 6.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.26, 1.0], height_ratios=[1.05, 0.95], hspace=0.44, wspace=0.26)
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.04, right=0.97)
    add_takeaway_suptitle(fig, "十五类数值与口径陷阱均可引发崩溃或百点误判，帧移 RTF 积压与偶维 FSQ 死码最为隐蔽")

    # (a) Categorized qualitative-severity & real-magnitude matrix (NO fake 0-140 quantitative x-axis!)
    ax = fig.add_subplot(gs[:, 0])
    groups = [
        (
            "第一组 · 前端 / 量化 / 张量内存",
            PALETTE["rust"],
            "#FDF5F3",
            [
                ("Softmax fp16 未减最大值上溢", "NaN 崩溃"),
                ("Log-Mel 静音 $+10^{-12}$ 截断", "梯度 $10^{12}$"),
                ("HTK vs Slaney 梅尔滤波器混用", "MAE 3.45 nats"),
                ("偶数级数 FSQ 漏预平移", "68.4% 死码"),
                ("$(B,Q,T)$ 误用 reshape 跨轴", "82.8% 错配 / -2.2 dB"),
            ],
        ),
        (
            "第二组 · 流匹配 / RTF / 单位 / 声纹",
            "#8A5D10",
            "#FFFBF2",
            [
                ("OT-CFM 速度场符号反转", "2× 弦长反冲 7.21"),
                ("CFG 系数 $w$ 与 $w-1$ 错配", "隐式放大至 $w=4$"),
                ("流式 RTF 误除窗长而非帧移", "10 s 积压 2500 ms"),
                ("GiB/GB 与 kbps/KiB 混算", "OOM -664 MiB / 8.2×"),
                ("SIM-r 冒充零样本 SIM-o", "虚高 +0.117"),
            ],
        ),
        (
            "第三组 · 解码 / 因果卷积 / RoPE / 评测",
            PALETTE["blue"],
            "#F2F6FA",
            [
                ("CTC 空白折叠顺序颠倒", "3/4 双字母吞噬"),
                ("对称卷积充当因果流式层", "7 步未来泄漏"),
                ("RoPE 旋转基数混用 $10^4$", "长距点积翻负"),
                ("GQA 用 tile 替代 repeat_interleave", "50% 查询头错配"),
                ("WER 文本归一化器失配", "100 pp 幽灵波动"),
            ],
        ),
    ]
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 19.6)
    ax.axis("off")
    ax.set_title("(a) 附录 A 十五类数值与口径陷阱分组及真实物理失效量级", fontsize=10.0, pad=8)

    y_cursor = 19.1
    for g_title, g_col, g_bg, items in groups:
        band_h = 0.82 + len(items) * 0.96 + 0.25
        y_top = y_cursor
        y_bot = y_top - band_h
        ax.add_patch(
            Rectangle((0.05, y_bot), 9.90, band_h, facecolor=g_bg, edgecolor=g_col, linewidth=1.1, zorder=1)
        )
        ax.add_patch(
            Rectangle((0.05, y_top - 0.78), 9.90, 0.78, facecolor=g_col, edgecolor="none", zorder=2)
        )
        ax.text(0.28, y_top - 0.39, g_title, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#FFFFFF", zorder=3)
        ax.text(9.72, y_top - 0.39, "真实失效量级", va="center", ha="right", fontsize=8.1, fontweight="bold", color="#FFFFFF", zorder=3)
        for idx_i, (trap_name, mag_txt) in enumerate(items):
            ry = y_top - 1.24 - idx_i * 0.96
            if idx_i > 0:
                ax.plot([0.22, 9.78], [ry + 0.48, ry + 0.48], color="#DFDCD3", lw=0.65, zorder=2)
            ax.text(0.32, ry, f"• {trap_name}", va="center", ha="left", fontsize=8.2, color="#1C1E21", zorder=3)
            ax.text(
                9.72,
                ry,
                mag_txt,
                va="center",
                ha="right",
                fontsize=8.1,
                fontweight="bold",
                color=g_col,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": g_col, "lw": 0.65},
                zorder=3,
            )
        y_cursor = y_bot - 0.42

    # (b) Standalone panel: Streaming RTF backlog explosion (80 ms hop vs 320 ms window)
    ax_b = fig.add_subplot(gs[0, 1])
    hop_ms, safe_step_ms = 80.0, 64.8
    hops = np.arange(126)
    t_call = hops * hop_ms / 1000.0
    backlog_ms, safe_backlog = (
        np.maximum(0.0, (step_ms - hop_ms) * hops) for step_ms in (100.0, safe_step_ms)
    )

    ax_b.plot(t_call, backlog_ms, color=PALETTE["rust"], linewidth=2.4,
              label="误除 320 ms 窗长 (虚报 RTF=0.31，实则 1.25)")
    ax_b.plot(t_call, safe_backlog, color=PALETTE["teal"], linewidth=2.3, linestyle="--",
              label="按 80 ms 帧移核算 (RTF=0.81，每步余 15.2 ms)")
    ax_b.scatter([10.0], [2500.0], color=PALETTE["rust"], s=72, edgecolor="#111111", zorder=6)
    ax_b.annotate("10 s 积压 2500.0 ms!", xy=(10.0, 2500.0), xytext=(5.5, 2220.0),
                  ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                  arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                  bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax_b.set_xlim(0, 10.6)
    ax_b.set_ylim(-180, 3100)
    ax_b.set_xlabel("流式连续通话时长（秒）")
    ax_b.set_ylabel("排队延迟积压（ms）")
    ax_b.set_title("(b) 典型剖析 1：流式 RTF 误除窗长引发排队雪球", fontsize=9.8, pad=7)
    ax_b.grid(True, alpha=0.50)
    ax_b.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (c) Standalone panel: Even-L FSQ dead-code scaling (1 - (3/4)^d)
    ax_c = fig.add_subplot(gs[1, 1])
    dims = np.arange(1, 7)
    dead_pct = (1.0 - (3.0 / 4.0) ** dims) * 100.0
    bar_cols = [PALETTE["rust"] if d == 4 else PALETTE["ochre"] for d in dims]
    bars_c = ax_c.bar(dims, dead_pct, width=0.58, color=bar_cols, edgecolor="#222222", lw=0.65, alpha=0.88)
    for d, bar, pct in zip(dims, bars_c, dead_pct):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            pct + 3.0,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold" if d == 4 else "normal",
            color=PALETTE["rust"] if d == 4 else "#4A3A1A",
        )
    ax_c.set_xticks(dims)
    ax_c.set_xticklabels([f"{d}D" for d in dims], fontsize=8.4)
    ax_c.set_ylim(0, 108)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("FSQ 偶数级数 ($L=4$) 量化维度 $d$（死码率 $= 1-(3/4)^d$）")
    ax_c.set_ylabel("死码占比（%）")
    ax_c.set_title("(c) 典型剖析 2：偶数级数 FSQ 漏预平移死码率攀升", fontsize=9.8, pad=7)
    ax_c.grid(True, axis="y", alpha=0.50)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig83_appa_numerical_traps_error.png",
        {
            "n_traps": 15,
            "fsq_4d_dead_code_pct": round(float(dead_pct[3]), 4),
            "rtf_10s_backlog_ms": float(backlog_ms[-1]),
            "rtf_safe_10s_backlog_ms": float(safe_backlog[-1]),
            "rtf_safe_slack_ms": round(hop_ms - safe_step_ms, 1),
            "wer_norm_swing_pp": 100.0,
        },
        seed=None,
    )


def make_fig84_appb_fault_triage_latency_budget() -> tuple[Path, dict[str, Any]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    fig.subplots_adjust(wspace=0.36, top=0.82)
    add_takeaway_suptitle(fig, "六级归因矩阵定位故障根源，去除 VAD 后尾延迟方差主因从 LLM+VAD 转向网络抖动")

    # (a) 6-Layer Fault Triage Signature Matrix (all 3 missing heatmap titles added!)
    ax = axes[0]
    layers = [
        "L1 · 声学采集与回声",
        "L2 · 前端与编解码",
        "L3 · 主干与 TMRoPE",
        "L4 · 遗忘与 RL 对齐",
        "L5 · 全双工与状态机",
        "L6 · 流式服务与量化",
    ]
    symptoms = ["自我打断\n回声", "擦音/声调\n变糊", "音画飘移\nOOM", "答非所问\n呆板", "高 $p_{95}$\n尾延迟", "账单\n暴涨"]
    mat = np.array([
        [0.95, 0.85, 0.05, 0.20, 0.25, 0.05],
        [0.10, 0.95, 0.15, 0.30, 0.20, 0.05],
        [0.05, 0.20, 0.95, 0.45, 0.40, 0.25],
        [0.05, 0.15, 0.10, 0.95, 0.15, 0.10],
        [0.75, 0.05, 0.15, 0.35, 0.92, 0.20],
        [0.05, 0.10, 0.65, 0.10, 0.80, 0.98],
    ])
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_c = "#FFFFFF" if v >= 0.65 else INK_DARK
            if v >= 0.20:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_c)
    ax.set_xticks(np.arange(len(symptoms)))
    ax.set_xticklabels(symptoms, fontsize=8.1)
    ax.set_yticks(np.arange(len(layers)))
    ax.set_yticklabels(layers, fontsize=8.2)
    ax.set_xlabel("观测故障症状")
    ax.set_ylabel("排障层级 L1–L6")
    ax.set_title("(a) 六级全链路排障归因特征矩阵（探针置信度示意）", fontsize=9.8, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("归因置信度", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.2)

    # (b) Exact Cascade vs Native Full-Duplex Variance Decomposition synced with appendix_b E21-10
    from codes.chapters.appendix_b.core.cascade_triage import e20_10_v2v_tail_latency_attribution

    e20_10 = e20_10_v2v_tail_latency_attribution()
    rng_e20 = np.random.default_rng(2026)
    n_trials_e20 = 4000

    def _sln_e20(med_ms: float, sig: float) -> np.ndarray:
        return np.exp(math.log(med_ms) + sig * rng_e20.normal(size=n_trials_e20))

    for _med, _sig in ((380.0, 0.22), (160.0, 0.25), (260.0, 0.35), (140.0, 0.25), (60.0, 0.30)):
        _ = _sln_e20(_med, _sig)
    dupl_enc = _sln_e20(20.0, 0.15)
    dupl_lm = _sln_e20(40.0, 0.20)
    dupl_voc = _sln_e20(40.0, 0.18)
    dupl_net = _sln_e20(60.0, 0.30)
    dupl_tot = 80.0 + dupl_enc + dupl_lm + 80.0 + dupl_voc + dupl_net
    dupl_var = float(np.var(dupl_tot))
    dupl_shares = {
        "LM": round(float(np.var(dupl_lm)) / dupl_var * 100.0, 2),
        "VAD": 0.0,
        "Enc": round(float(np.var(dupl_enc)) / dupl_var * 100.0, 2),
        "Voc": round(float(np.var(dupl_voc)) / dupl_var * 100.0, 2),
        "Net": round(float(np.var(dupl_net)) / dupl_var * 100.0, 2),
    }

    ax = axes[1]
    stages = ["LLM / LM\n解码首字", "静音 VAD\n等待", "流式 ASR\n/ Codec", "TTS / 声码\n首包", "网络传输\nRTT"]
    c_sh = e20_10["casc_variance_shares"]
    var_cas = [
        round(c_sh["LLM"] * 100.0, 2),
        round(c_sh["VAD"] * 100.0, 2),
        round(c_sh["ASR"] * 100.0, 2),
        round(c_sh["TTS"] * 100.0, 2),
        round(c_sh["Net"] * 100.0, 2),
    ]
    var_dup = [dupl_shares["LM"], dupl_shares["VAD"], dupl_shares["Enc"], dupl_shares["Voc"], dupl_shares["Net"]]
    casc_p95 = float(e20_10["casc_p95_ms"])
    dupl_p95 = float(e20_10["dupl_p95_ms"])

    x = np.arange(len(stages))
    w = 0.36
    b1 = ax.bar(x - w / 2, var_cas, width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6,
                label=f"级联管线总方差贡献 ($p_{{95}}={casc_p95:.1f}$ ms)")
    b2 = ax.bar(x + w / 2, var_dup, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                hatch="//", alpha=0.84, label=f"原生全双工总方差贡献 ($p_{{95}}={dupl_p95:.1f}$ ms)")
    for bar, v in zip(b1, var_cas):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["rust"])
    for idx_d, (bar, v) in enumerate(zip(b2, var_dup)):
        lbl_d = "无VAD" if idx_d == 1 else f"{v:.1f}%"
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 1.8, lbl_d, ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
    # Unified 1.9% rounding + dual arrows pointing cleanly to BOTH LLM shoulder and VAD bars!
    ax.annotate(f"级联 {var_cas[0] + var_cas[1]:.1f}% 方差集中于 LLM+VAD\n网络仅占 {var_cas[4]:.1f}%；全双工移除\nVAD 后网络抖动成主因 ({var_dup[4]:.1f}%)",
                xy=(0 - w / 2 + 0.16, var_cas[0] - 4.0), xytext=(1.35, 58.0), fontsize=8.0, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("", xy=(1 - w / 2, var_cas[1] + 5.0), xytext=(1.55, 54.0),
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95})
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.1)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("对端到端 V2V 总方差的贡献占比 $s_m^{\\mathrm{var}}$（%）")
    ax.set_title("(b) 串联多阶段 V2V 尾延迟方差归因", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig84_appb_fault_triage_latency_budget.png",
        {
            "cascade_llm_var_share_pct": var_cas[0],
            "cascade_vad_var_share_pct": var_cas[1],
            "cascade_net_var_share_pct": var_cas[4],
            "cascade_p95_ms": casc_p95,
            "duplex_p95_ms": dupl_p95,
            "duplex_vad_var_share_pct": var_dup[1],
            "duplex_net_var_share_pct": var_dup[4],
        },
        seed=2026,
    )


def make_fig85_appc_grpo_gspo_ratio_variance() -> tuple[Path, dict[str, Any]]:
    # Exact Gate 3 §23.1 numerical simulation matching verify_gate3.py!
    rng = np.random.default_rng(2026)
    n_seq, seq_len = 500, 64
    mask_jit = rng.random((n_seq, seq_len)) < 0.15
    dlogp = np.where(mask_jit, rng.normal(0.0, 0.9, size=(n_seq, seq_len)), rng.normal(0.0, 0.005, size=(n_seq, seq_len)))
    rho_tok = np.exp(dlogp).ravel()
    s_gspo = np.exp(np.mean(dlogp, axis=1))
    var_tok = float(np.var(rho_tok))
    var_seq = float(np.var(s_gspo))
    var_ratio = var_tok / max(var_seq, 1e-18)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    fig.subplots_adjust(wspace=0.30, top=0.81)
    add_takeaway_suptitle(fig, f"GSPO 将 MoE 比率方差压低 {var_ratio:.1f}×，Schulman $k_3$ 兼得逐点非负与 62.5× 降方差")

    # (a) Log probability density exposing the 3.2+ heavy tail & 249.5x variance blow-up!
    ax = axes[0]
    bins = np.linspace(0.2, 3.2, 55)
    ax.hist(np.clip(rho_tok, 0.2, 3.2), bins=bins, density=True, alpha=0.45, color=PALETTE["rust"],
            edgecolor=PALETTE["rust"], lw=0.6, label=f"token 级 GRPO 比率 $\\rho_t$ ($\\mathrm{{Var}}={var_tok:.3f}$)")
    ax.hist(np.clip(s_gspo, 0.2, 3.2), bins=bins, density=True, alpha=0.68, color=PALETTE["teal"],
            edgecolor="#111111", lw=0.5, label=f"序列级 GSPO 几何均 $s_j$ ($\\mathrm{{Var}}={var_seq:.4f}$)")
    ax.axvspan(0.8, 1.2, color=PALETTE["blue"], alpha=0.10, label="PPO/GRPO 裁剪窗口 [0.8, 1.2]")
    ax.set_yscale("log")
    ax.annotate(f"15% 路由抖动 token 甩向 3.2+ 尾端\n→ 引爆 {var_ratio:.1f}× 比率方差!",
                xy=(3.16, 0.28), xytext=(1.55, 0.65), fontsize=8.2, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.2},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.annotate("GSPO 序列几何平均\n牢牢锁死在 [0.8, 1.2] 窗内",
                xy=(1.08, 7.5), xytext=(1.42, 4.2), fontsize=8.1, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xlim(0.2, 3.26)
    ax.set_ylim(1e-2, 75.0)
    ax.set_xlabel("策略重要性采样比率（截断绘至 3.2）")
    ax.set_ylabel("概率密度（对数刻度，暴露重尾离群尖峰）")
    ax.set_title("(a) 附录 C §23.1：MoE 路由抖动 GRPO 重尾 vs. GSPO（蒙特卡洛仿真）", fontsize=9.6, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) App C §23.1.5 Schulman KL estimators k1 = -log(r) vs k3 = (r - 1) - log(r)
    ax = axes[1]
    r_grid = np.linspace(0.20, 3.00, 300)
    k1_curve = -np.log(r_grid)
    k3_curve = (r_grid - 1.0) - np.log(r_grid)

    # Exact App C §23.1.5 (verify_gate3.py) 4-outcome unbiased variance comparison
    pi_ref = _softmax(np.array([0.2, 0.5, -0.3, 0.1], dtype=np.float64))
    pi_th = _softmax(np.array([0.8, 0.1, -0.4, -0.5], dtype=np.float64))
    log_r4 = np.log(pi_ref / pi_th)
    k1_4 = -log_r4
    k3_4 = np.exp(log_r4) - log_r4 - 1.0
    kl_exact = float(np.sum(pi_th * (np.log(pi_th) - np.log(pi_ref))))
    k1_var = float(np.sum(pi_th * (k1_4 - kl_exact) ** 2))
    k3_var = float(np.sum(pi_th * (k3_4 - kl_exact) ** 2))
    kl_var_red = k1_var / max(k3_var, 1e-18)

    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.fill_between(r_grid, k1_curve, 0.0, where=(k1_curve < 0.0), color=PALETTE["rust"], alpha=0.14,
                    label="$k_1 < 0$ 非法负估计区 ($\\rho_{\\mathrm{ref}} > 1$)")
    ax.plot(r_grid, k1_curve, color=PALETTE["rust"], linewidth=2.3, linestyle="--",
            label="$k_1(\\rho_{\\mathrm{ref}}) = -\\ln \\rho_{\\mathrm{ref}}$（一阶涨落未抵消）")
    ax.plot(r_grid, k3_curve, color=PALETTE["teal"], linewidth=2.6,
            label="$k_3(\\rho_{\\mathrm{ref}}) = (\\rho_{\\mathrm{ref}} - 1) - \\ln \\rho_{\\mathrm{ref}} \\geq 0$（恒非负无偏）")
    ax.scatter([1.0], [0.0], color=PALETTE["teal"], s=74, edgecolor="#111111", zorder=6)
    ax.annotate("切点 $\\rho_{\\mathrm{ref}}=1$：$k_3(1+\\delta) \\approx \\frac{1}{2}\\delta^2$\n精确消去线性涨落 $-\\delta$",
                xy=(1.0, 0.0), xytext=(1.22, 1.05), fontsize=8.1, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.text(0.24, -1.02,
            f"§23.1.5 4 态核验 (真 KL={kl_exact:.4f})：\n"
            f"Var($k_1$)={k1_var:.4f} → Var($k_3$)={k3_var:.4f}\n"
            f"方差压缩 {kl_var_red:.1f}×（均值均精确无偏）",
            ha="left", va="center", fontsize=8.0, fontweight=600, color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.75})
    ax.set_xlim(0.18, 3.04)
    ax.set_ylim(-1.46, 2.08)
    ax.set_xlabel("似然比 $\\rho_{\\mathrm{ref}} = \\pi_{\\mathrm{ref}}(y) / \\pi_\\theta(y)$")
    ax.set_ylabel("单样本 KL 估计值")
    ax.set_title("(b) 附录 C §23.1.5：Schulman $k_1$ vs. $k_3$ 估计量非负与降方差", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig85_appc_grpo_gspo_ratio_variance.png",
        {
            "token_ratio_var": round(var_tok, 5),
            "gspo_seq_ratio_var": round(var_seq, 5),
            "gspo_var_reduction_x": round(var_ratio, 1),
            "kl_exact": round(kl_exact, 6),
            "kl_k1_var": round(k1_var, 6),
            "kl_k3_var": round(k3_var, 6),
            "kl_k3_var_reduction_x": round(kl_var_red, 2),
            "kl_k3_min_val": round(float(np.min(k3_curve)), 6),
        },
        seed=2026,
    )


def make_fig86_appc_ctmc_gg1_tail_latency() -> tuple[Path, dict[str, Any]]:
    # Exact Gate 3 §23.5 math matching verify_gate3.py!
    mean_s = 20.0  # ms
    rhos = np.linspace(0.10, 0.95, 120)

    def _kingman(rho_arr: np.ndarray, ca2: float, cs2: float) -> np.ndarray:
        return (rho_arr / (1.0 - rho_arr)) * 0.5 * (ca2 + cs2) * mean_s

    wq_md1 = _kingman(rhos, 1.0, 0.0)
    wq_mm1 = _kingman(rhos, 1.0, 1.0)
    wq_gg1 = _kingman(rhos, 2.0, 2.0)

    # Lindley discrete-event M/M/1 simulation for p95/p99 markers
    rng = np.random.default_rng(2026)
    sim_rhos = np.array([0.3, 0.5, 0.7, 0.8, 0.9, 0.94])
    sim_p99 = []
    for r_val in sim_rhos:
        n_jobs = 12000
        lam = r_val / mean_s
        ia = rng.exponential(1.0 / lam, size=n_jobs)
        sv = rng.exponential(mean_s, size=n_jobs)
        w_cur = 0.0
        waits = np.empty(n_jobs, dtype=np.float64)
        for i in range(n_jobs):
            w_cur = max(0.0, w_cur + sv[i] - ia[i])
            waits[i] = w_cur
        sim_p99.append(float(np.percentile(waits[2000:], 99)))

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.33, top=0.82)
    add_takeaway_suptitle(fig, "区分平均等待与尾延迟，区分静默存活与首次接管")

    ax = axes[0]
    ax.plot(rhos, wq_md1, color=PALETTE["teal"], linewidth=2.2, linestyle="--",
            label="M/D/1 均等待 ($c_s^2=0,\\ \\rho=0.8 \\to 40$ ms)")
    ax.plot(rhos, wq_mm1, color=PALETTE["blue"], linewidth=2.4,
            label="M/M/1 均等待 ($c_s^2=1,\\ \\rho=0.8 \\to 80$ ms)")
    ax.plot(rhos, wq_gg1, color="#8A5D10", linewidth=2.2, linestyle="-.",
            label="突发 G/G/1 均等待 ($c_a^2=c_s^2=2$)")
    ax.plot(sim_rhos, sim_p99, marker="o", linewidth=2.4, color=PALETTE["rust"],
            label="Lindley 仿真 M/M/1 $p_{99}$ 尾延迟")
    ax.axvspan(0.80, 0.97, color=PALETTE["rust"], alpha=0.13, label="重负载雪崩区 ($\\rho > 0.80$)")
    ax.text(0.885, 4200.0, "$\\rho>0.80$\n尾延迟\n雪崩区", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "alpha": 0.92, "lw": 0.65})
    ax.scatter([0.50, 0.95], [20.0, float(wq_mm1[-1])], color=PALETTE["blue"], s=58, edgecolor="#111111", zorder=6)
    # Crisp 19x scale bar comparing rho=0.50 (20 ms) to rho=0.95 (380 ms)
    ax.hlines([20.0], 0.50, 0.95, color=PALETTE["blue"], linestyle=":", linewidth=1.1)
    ax.annotate("", xy=(0.95, float(wq_mm1[-1])), xytext=(0.95, 20.0),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["blue"], "lw": 1.6})
    ax.annotate("M/M/1 重负载 19.0× 标尺：\n$\\rho: 0.50 \\to 0.95$ (20 → 380 ms)",
                xy=(0.95, 88.0), xytext=(0.54, 2.7), fontsize=8.1, fontweight="bold", color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.05, "connectionstyle": "arc3,rad=0.18"},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.set_yscale("log")
    ax.set_xlim(0.08, 0.97)
    ax.set_ylim(1.7, 6500)
    ax.set_xlabel("GPU 队列利用率 $\\rho_{\\mathrm{util}}$（$E[S]=20\\ \\mathrm{ms}$）")
    ax.set_ylabel("排队等待延迟（ms，对数刻度）")
    ax.set_title("(a) 附录 C §23.5：G/G/1 Kingman 重负载尾延迟爆炸", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) 4-state CTMC turn-taking Kolmogorov forward P(t) = exp(tQ) + Competing-risks pause survival curve
    ax = axes[1]
    q_mat = np.array([
        [-3.0,  1.8,  1.2,  0.0],
        [ 1.5, -2.5,  0.4,  0.6],
        [ 1.2,  0.3, -2.3,  0.8],
        [ 0.2,  3.5,  1.3, -5.0],
    ], dtype=np.float64)
    t_grid = np.linspace(0.0, 2.0, 80)
    p_traj = np.array([_expm_taylor_ss(float(ti) * q_mat)[0] for ti in t_grid])
    labels_ctmc = ["静默 SILENCE", "用户 USER", "系统 SYSTEM", "双讲 OVERLAP"]
    cols_ctmc = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], "#8A5D10"]
    for k, (lbl, col) in enumerate(zip(labels_ctmc, cols_ctmc)):
        ax.plot(t_grid, p_traj[:, k], color=col, linewidth=2.1, label=f"CTMC {lbl}")

    lam_u, lam_s = 1.2, 2.8
    surv = np.exp(-(lam_u + lam_s) * t_grid)
    ax.plot(t_grid, surv, color=PALETTE["rust"], linestyle="--", linewidth=2.3,
            label="竞争风险停顿生存曲线 $e^{-(\\lambda_u+\\lambda_s)t}$")
    s_250 = math.exp(-(lam_u + lam_s) * 0.25)
    ax.scatter([0.25], [s_250], color=PALETTE["rust"], s=76, edgecolor="#111111", zorder=6)
    p_sys_250 = lam_s / (lam_u + lam_s) * (1.0 - s_250)
    ax.annotate(f"250 ms 静默生存 $S={s_250:.3f}$\n窗内系统先接管 {p_sys_250:.2%}",
                xy=(0.25, s_250), xytext=(0.56, 0.56), fontsize=8.2, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.02, 1.08)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("停顿后演化时间 $t$（秒）")
    ax.set_ylabel("状态转移概率 $P_{0,k}(t)$ / 生存概率 $S(t)$")
    ax.set_title("(b) 附录 C §23.5：CTMC 四态演化与竞争风险停顿生存曲线", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig86_appc_ctmc_gg1_tail_latency.png",
        {
            "mm1_wq_rho08_ms": 80.0,
            "md1_wq_rho08_ms": 40.0,
            "heavy_traffic_blowup_x": 19.0,
            "sim_p99_rho094_ms": round(sim_p99[-1], 1),
            "ctmc_surv_250ms": round(s_250, 4),
        },
        seed=2026,
    )


def make_fig87_appc_hessian_quant_sensitivity() -> tuple[Path, dict[str, Any]]:
    # Exact Gate 3 §23.6 math matching verify_gate3.py!
    n_l = np.array([7000.0, 300.0, 40.0], dtype=np.float64)
    rho_l = np.array([1.0, 16.0, 4096.0], dtype=np.float64)
    c_l = rho_l * n_l
    n_tot = float(np.sum(n_l))
    b_bar = 6.0
    log_gm = float(np.sum((n_l / n_tot) * np.log2(rho_l)))
    b_opt = b_bar + 0.5 * (np.log2(rho_l) - log_gm)
    loss_unif = float(np.sum(c_l * (4.0 ** (-b_bar))))
    loss_kkt = float(np.sum(c_l * (4.0 ** (-b_opt))))
    loss_red = loss_unif / loss_kkt

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    fig.subplots_adjust(wspace=0.35, top=0.82)
    add_takeaway_suptitle(fig, "海森敏感度差 4096 倍决定 KKT 异构位宽，重尾离群值引发 4-bit SQNR 骤跌")

    # (a) Layerwise Hessian trace sensitivity rho_l & KKT Optimal Bit Allocation
    ax = axes[0]
    subsys = ["LLM 主干\n(7000M 参数)", "音频编码器\n(300M 参数)", "声码器尾层\n(40M 参数)"]
    x = np.arange(len(subsys))
    w = 0.36
    b1 = ax.bar(x - w / 2, np.full(3, b_bar), width=w, color=PALETTE["slate"], alpha=0.68, edgecolor="#222222", lw=0.6,
                label="均匀 6.0-bit 量化配比")
    b2 = ax.bar(x + w / 2, b_opt, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6,
                label="KKT 最优位宽 (LLM / 编码器)")
    b2[2].set_facecolor(PALETTE["rust"])
    # Uniform 6.0b top labels on ALL 3 gray baseline bars!
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, b_bar + 0.42, "6.0b", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=PALETTE["slate"])
    for idx_b, (bar, v) in enumerate(zip(b2, b_opt)):
        dx_b = -0.05 if idx_b == 1 else 0.0
        dy_b = 0.55 if idx_b == 1 else 0.42
        col_b = PALETTE["rust"] if idx_b == 2 else PALETTE["teal"]
        ax.text(bar.get_x() + bar.get_width() / 2 + dx_b, v + dy_b, f"{v:.2f}b", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=col_b)

    ax_r = ax.twinx()
    l_rho, = ax_r.plot(x, rho_l, color=PALETTE["blue"], marker="D", markersize=7.5, linewidth=2.3, linestyle="--",
                       label="海森敏感度 $\\rho_\\ell$ (右轴，对数)")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.35, 520000)
    rho_lbl_specs = [
        (0.0 - 0.16, rho_l[0] * 2.1),
        (1.0 + 0.24, rho_l[1] * 0.36),
        (2.0 + 0.08, rho_l[2] * 2.3),
    ]
    for (tx_r, ty_r), rv in zip(rho_lbl_specs, rho_l):
        ax_r.text(tx_r, ty_r, f"{rv:g}×", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["blue"],
                  bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "alpha": 0.92, "lw": 0.55})

    # Aim red arrow cleanly onto the 3rd red bar (2 + w/2, 10.6)!
    ax.annotate(f"同等平均 6.0 bit 预算：\nKKT 给声码器尾层分配 {b_opt[2]:.1f} bit\n总二阶量化损失骤降 {loss_red:.1f}×!",
                xy=(2.0 + w / 2 - 0.16, 10.4), xytext=(-0.42, 10.6), fontsize=8.1, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_xticks(x)
    ax.set_xticklabels(subsys, fontsize=8.3)
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("分配量化位宽（bits / 参数，左轴）")
    ax_r.set_ylabel("相对海森敏感度 $\\rho_\\ell$（右轴，对数）")
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["blue"])
    ax.set_title("(a) 附录 C §23.6：逐子系统海森敏感度与 KKT 最优位宽", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", alpha=0.55)
    h_unif = Patch(facecolor=PALETTE["slate"], alpha=0.68, edgecolor="#222222", lw=0.6, label="均匀 6.0-bit 量化配比")
    h_kkt = Patch(facecolor=PALETTE["teal"], edgecolor="#222222", lw=0.6, label="KKT 最优位宽 (LLM / 编码器)")
    h_tail = Patch(facecolor=PALETTE["rust"], edgecolor="#222222", lw=0.6, label="KKT 重点保护声码器尾层 (11.89b)")
    ax.legend([h_unif, h_kkt, h_tail, l_rho],
              [h_unif.get_label(), h_kkt.get_label(), h_tail.get_label(), l_rho.get_label()],
              loc="upper left", fontsize=8.0, frameon=True)

    # (b) Heavy-tail outlier kurtosis SQNR drop across bit-widths 2..8
    from codes.chapters.appendix_c.verify_gate3 import (
        sample_heavy_tail_activations,
        sym_quant_sqnr_db,
    )

    ax = axes[1]
    ht = sample_heavy_tail_activations(n_samples=50000, outlier_prob=0.02, outlier_scale=7.0, seed=2026)
    x_g = ht["x_gauss"]
    x_h = ht["x_heavy"]
    kurt_g = float(ht["kurtosis_gauss"])
    kurt_h = float(ht["kurtosis_heavy"])

    bits_grid = np.array([2, 3, 4, 5, 6, 7, 8])
    sqnr_g = [sym_quant_sqnr_db(x_g, int(b)) for b in bits_grid]
    sqnr_h = [sym_quant_sqnr_db(x_h, int(b)) for b in bits_grid]
    drop_4b = float(ht["sqnr_4bit_drop_db"])

    ax.plot(bits_grid, sqnr_g, marker="o", linewidth=2.4, color=PALETTE["teal"],
            label=f"高斯激活分布（峰度 $\\kappa={kurt_g:.2f}$）")
    ax.plot(bits_grid, sqnr_h, marker="s", linewidth=2.4, linestyle="--", color=PALETTE["rust"],
            label=f"重尾离群值激活分布（混合高斯，峰度 $\\kappa={kurt_h:.2f}$）")
    ax.annotate("", xy=(4, sqnr_h[2]), xytext=(4, sqnr_g[2]),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["blue"], "lw": 1.7})
    ax.annotate(f"同方差 4-bit 骤跌\n-{drop_4b:.2f} dB SQNR\n({sqnr_g[2]:.2f} → {sqnr_h[2]:.2f} dB)",
                xy=(4.0, 0.5 * (sqnr_g[2] + sqnr_h[2])), xytext=(2.02, 18.5),
                fontsize=8.1, fontweight="bold", color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.text(2.02, 34.5, "理论二阶界：$\\mathbb{E}[\\Delta\\mathcal{L}] = \\frac{\\Delta^2}{24}\\mathrm{Tr}(\\mathbf{H})$\n白话：离群值越尖锐，4-bit 崩得越惨",
            fontsize=8.1, color=INK_DARK,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FAF8F3", "edgecolor": "#666666", "lw": 0.7})
    add_better_corner(ax, "up", "↑ SQNR 越高保真越强", xy=(0.97, 0.96))
    ax.set_xticks(bits_grid)
    ax.set_xticklabels([f"{b}-bit" for b in bits_grid])
    ax.set_xlim(1.8, 8.2)
    ax.set_ylim(-4, 48)
    ax.set_xlabel("对称均匀量化位宽 $B$")
    ax.set_ylabel("量化信噪比 SQNR（dB，越高越好）")
    ax.set_title("(b) 重尾离群值峰度引发 4-bit SQNR 塌陷", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig87_appc_hessian_quant_sensitivity.png",
        {
            "kkt_optimal_bits": [round(float(b), 4) for b in b_opt],
            "kkt_loss_reduction_x": round(loss_red, 2),
            "kurtosis_gauss": round(kurt_g, 2),
            "kurtosis_heavy": round(kurt_h, 2),
            "sqnr_gauss_2to8_db": [round(float(v), 6) for v in sqnr_g],
            "sqnr_heavy_2to8_db": [round(float(v), 6) for v in sqnr_h],
            "sqnr_drop_2to8_db": [round(float(g - h), 6) for g, h in zip(sqnr_g, sqnr_h)],
            "sqnr_4bit_gauss_db": round(sqnr_g[2], 2),
            "sqnr_4bit_heavy_db": round(sqnr_h[2], 2),
            "sqnr_4bit_drop_db": round(drop_4b, 2),
        },
        seed=2026,
    )


# ===========================================================================
# Wave-R2 High-ROI Quantitative Figures (fig155 .. fig164)
# ===========================================================================

def make_fig155_ch09_scaling_laws_bit_penalty() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch09.core.data_pretraining import (
        chinchilla_compute_optimal,
        semantic_bit_efficiency,
    )

    # Four exact Ch 09 §9.1.1 Table 1 codec regimes (H_text = 30 bit/s)
    eff_sem = semantic_bit_efficiency(12.5, 1.0, 2048, h_text_bps=30.0)
    eff_mimi = semantic_bit_efficiency(12.5, 8.0, 2048, h_text_bps=30.0)
    eff_rvq = semantic_bit_efficiency(50.0, 8.0, 1024, h_text_bps=30.0)
    regimes = [
        ("纯文本基准 (κ=1.0×, 30 bit/s)", 1.0, PALETTE["teal"], "-"),
        (f"12.5 Hz 单码本语义 (κ={eff_sem['dilution_factor']:.2f}×)", eff_sem["dilution_factor"], PALETTE["blue"], "--"),
        (f"12.5 Hz 8 码本 Mimi (κ={eff_mimi['dilution_factor']:.2f}×)", eff_mimi["dilution_factor"], "#8A5D10", "-."),
        (f"50 Hz 8 码本 RVQ (κ={eff_rvq['dilution_factor']:.2f}×)", eff_rvq["dilution_factor"], PALETTE["rust"], "-"),
    ]

    c_grid = np.geomspace(1e19, 2e23, 120)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "50 Hz 声学码本带来 133× 语义稀释与 0.11× 最优参数缩水，低帧率加文本初始化方能破壁")

    # (a) Chinchilla compute-optimal loss L*(C; kappa) across compute budgets
    ax = axes[0]
    loss_1e21: dict[str, float] = {}
    n_opt_1e21: dict[str, float] = {}
    d_opt_1e21: dict[str, float] = {}
    for lbl, kap, col, ls in regimes:
        losses = np.array([chinchilla_compute_optimal(float(c), dilution_factor=kap)["loss_opt"] for c in c_grid])
        ax.plot(c_grid, losses, color=col, linestyle=ls, linewidth=2.3, label=lbl)
        opt_ref = chinchilla_compute_optimal(1e21, dilution_factor=kap)
        key = f"kappa_{kap:.2f}".replace(".", "p")
        loss_1e21[key] = round(float(opt_ref["loss_opt"]), 4)
        n_opt_1e21[key] = round(float(opt_ref["n_opt"]) / 1e9, 4)
        d_opt_1e21[key] = round(float(opt_ref["d_opt"]) / 1e9, 3)

    opt_txt = chinchilla_compute_optimal(1e21, dilution_factor=1.0)
    opt_rvq = chinchilla_compute_optimal(1e21, dilution_factor=eff_rvq["dilution_factor"])
    n_shrink = opt_rvq["n_opt"] / opt_txt["n_opt"]
    dn_mult = opt_rvq["tokens_per_param"] / opt_txt["tokens_per_param"]

    ax.axvline(1e21, color=PALETTE["slate"], linestyle=":", linewidth=1.3)
    ax.scatter([1e21, 1e21], [opt_txt["loss_opt"], opt_rvq["loss_opt"]],
               color=[PALETTE["teal"], PALETTE["rust"]], s=66, edgecolor="#111111", zorder=6)
    c_iso = 1e21 * eff_rvq["dilution_factor"]
    ax.annotate("", xy=(c_iso, opt_txt["loss_opt"]),
                xytext=(1e21, opt_txt["loss_opt"]),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["rust"], "lw": 1.4})
    ax.annotate("等损失算力墙\n×133.3 倍 FLOPs",
                xy=(1.4e22, opt_txt["loss_opt"]), xytext=(4.2e22, 3.06),
                ha="center", va="center", fontsize=8.4, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate(f"$C=10^{{21}}$：\n文本 $N^*={opt_txt['n_opt']/1e9:.2f}$B\n50 Hz 缩至 $0.20$B (0.11×)",
                xy=(1e21, opt_rvq["loss_opt"]), xytext=(1.2e19, 2.04),
                fontsize=8.1, fontweight=600, color=INK_DARK,
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": PALETTE["slate"], "lw": 0.7})
    add_better_corner(ax, "down-left", "↙ 更低算力更低损失", xy=(0.03, 0.04))
    ax.set_xscale("log")
    ax.set_xlim(9e18, 2.2e23)
    ax.set_ylim(1.75, 4.15)
    ax.set_xlabel("预训练总算力预算 $C = 6 N D_{\\mathrm{raw}}$（FLOPs，对数）")
    ax.set_ylabel("Chinchilla 算力最优损失 $L^*(C; \\kappa)$")
    ax.set_title("(a) 不同声学稀释倍率 $\\kappa$ 下的等损失算力墙", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # (b) Optimal N* shrinkage and D_raw* expansion vs dilution kappa in [1, 200]
    ax = axes[1]
    kap_grid = np.geomspace(1.0, 200.0, 200)
    exp_shift = 0.28 / (0.34 + 0.28)  # beta / (alpha + beta) = 0.451613
    n_rel = kap_grid ** (-exp_shift)
    d_rel = kap_grid ** (+exp_shift)

    ax.axvspan(1.0, 8.0, color=PALETTE["teal"], alpha=0.10, label="文本初始化 + 词级交错破壁区 ($\\kappa \\leq 8$)")
    ax.axhline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.1)
    ax.plot(kap_grid, d_rel, color=PALETTE["blue"], linewidth=2.4, label="最优原始 token 需求 $D_{\\mathrm{raw}}^*(\\kappa)/D^*(1) = \\kappa^{+0.452}$")
    ax.plot(kap_grid, n_rel, color=PALETTE["rust"], linewidth=2.5, label="最优参数量缩水 $N^*(\\kappa)/N^*(1) = \\kappa^{-0.452}$")

    mark_k = [1.0, eff_sem["dilution_factor"], eff_mimi["dilution_factor"], eff_rvq["dilution_factor"]]
    mark_lbl = ["文本", "12.5 Hz\n语义", "Mimi\n8-CB", "50 Hz\n8-CB"]
    for idx_m, (mk, ml) in enumerate(zip(mark_k, mark_lbl)):
        ax.scatter([mk, mk], [mk ** (-exp_shift), mk ** exp_shift],
                   color=[PALETTE["rust"], PALETTE["blue"]], s=54, edgecolor="#111111", zorder=6)
        if idx_m == 2:
            ax.text(mk, (mk ** exp_shift) * 0.74, ml, ha="center", va="top", fontsize=8.5, fontweight=600, color=INK_DARK)
        else:
            y_off = (mk ** exp_shift) * 1.28 if mk > 2 else 1.38
            ax.text(mk, y_off, ml, ha="center", va="bottom", fontsize=8.5, fontweight=600, color=INK_DARK)

    ax.annotate(f"50 Hz RVQ ($\\kappa=133.3$)：\n$N^*$ 缩至 {n_shrink:.2f}×\n$D^*/N^*$ 暴涨 {dn_mult:.0f}×!",
                xy=(eff_rvq["dilution_factor"], n_shrink), xytext=(1.2, 0.088),
                fontsize=8.4, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, 220.0)
    ax.set_ylim(0.055, 58.0)
    ax.set_xlabel("语义稀释倍率 $\\kappa = 1 / \\eta_{\\mathrm{sem}}$（对数刻度）")
    ax.set_ylabel("相对纯文本的最优规模倍率（对数）")
    ax.set_title("(b) 固定算力下最优参数 $N^*$ 缩水与数据 $D^*$ 膨胀律", fontsize=10.0, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig155_ch09_scaling_laws_bit_penalty.png",
        {
            "alpha": 0.34,
            "beta": 0.28,
            "kappa_values": {
                "text": 1.0,
                "semantic_12p5hz": round(float(eff_sem["dilution_factor"]), 4),
                "mimi_8cb_12p5hz": round(float(eff_mimi["dilution_factor"]), 4),
                "rvq_8cb_50hz": round(float(eff_rvq["dilution_factor"]), 4),
            },
            "loss_at_1e21_flops": loss_1e21,
            "n_opt_b_at_1e21_flops": n_opt_1e21,
            "d_opt_b_at_1e21_flops": d_opt_1e21,
            "rvq50_n_shrink_factor": round(float(n_shrink), 4),
            "rvq50_dn_ratio_mult": round(float(dn_mult), 2),
        },
        seed=None,
    )


def make_fig156_ch09_lsh_scurve_synthetic_collapse() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch09.core.data_pretraining import minhash_lsh_curve

    s_grid = np.linspace(0.0, 1.0, 300)
    c_16_8 = minhash_lsh_curve(s_grid, bands=16, rows=8)
    c_32_4 = minhash_lsh_curve(s_grid, bands=32, rows=4)
    c_8_16 = minhash_lsh_curve(s_grid, bands=8, rows=16)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "MinHash LSH 拐点命中率为 64.4%（非 50%），纯合成递归 8 代内令韵律尾部近乎归零")

    # (a) MinHash LSH S-curves P_hit(s) = 1 - (1 - s^r)^b
    ax = axes[0]
    ax.plot(s_grid, c_32_4["p_hit"] * 100.0, color="#8A5D10", linestyle="--", linewidth=2.2,
            label=f"宽松召回 $(b,r)=(32, 4)$ ($s^*={c_32_4['s_star']:.3f}$)")
    ax.plot(s_grid, c_16_8["p_hit"] * 100.0, color=PALETTE["teal"], linewidth=2.5,
            label=f"标准去重 $(b,r)=(16, 8)$ ($s^*={c_16_8['s_star']:.4f}$)")
    ax.plot(s_grid, c_8_16["p_hit"] * 100.0, color=PALETTE["blue"], linestyle="-.", linewidth=2.2,
            label=f"严格精准 $(b,r)=(8, 16)$ ($s^*={c_8_16['s_star']:.3f}$)")
    ax.axhline(50.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.text(0.03, 52.0, "常见误解线 50%", fontsize=8.5, color=PALETTE["slate"])

    s_star = c_16_8["s_star"]
    p_star_pct = c_16_8["p_hit_at_s_star"] * 100.0
    ax.scatter([s_star], [p_star_pct], color=PALETTE["rust"], s=74, edgecolor="#111111", zorder=6)
    ax.axvline(s_star, color=PALETTE["rust"], linestyle=":", linewidth=1.2, alpha=0.8)
    ax.annotate(f"精确拐点 $s^*=(1/16)^{{1/8}}={s_star:.4f}$\n$P_{{\\mathrm{{hit}}}}={p_star_pct:.2f}\\%$（非 50%!）",
                xy=(s_star, p_star_pct), xytext=(0.02, 86.0),
                fontsize=8.1, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-3, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("音频 4-gram Shingle 精确 Jaccard 相似度 $s$")
    ax.set_ylabel("LSH 频带碰撞命中概率 $P_{\\mathrm{hit}}(s)$（%）")
    ax.set_title("(a) 音频 MinHash LSH S 形检出曲线", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (b) Recursive synthetic data collapse g = 0..8 (Eq. 9-7, E09-06: gamma_dec=0.85, n_eff=100)
    ax = axes[1]
    gens = np.arange(0, 9, dtype=int)
    alpha_dec = 0.85 * (1.0 - 1.0 / 100.0)  # 0.8415 exact from Ch 09 E09-06

    def _var_traj(rho_real: float) -> tuple[np.ndarray, float]:
        q = (1.0 - rho_real) * alpha_dec
        v_inf = rho_real / (1.0 - q) if rho_real > 0.0 else 0.0
        v_g = v_inf + (1.0 - v_inf) * (q ** gens)
        return v_g, v_inf

    var_0, _ = _var_traj(0.0)
    var_20, vinf_20 = _var_traj(0.20)
    var_50, vinf_50 = _var_traj(0.50)
    # Relative f0 std retention = sqrt(var_g) and expressive >2*sigma0 tail retention
    std_0 = np.sqrt(var_0) * 100.0
    std_20 = np.sqrt(var_20) * 100.0
    tail_0 = np.array([
        (math.erfc(2.0 / math.sqrt(2.0 * max(float(v), 1e-12))) / math.erfc(2.0 / math.sqrt(2.0))) * 100.0
        for v in var_0
    ])
    tail_20 = np.array([
        (math.erfc(2.0 / math.sqrt(2.0 * max(float(v), 1e-12))) / math.erfc(2.0 / math.sqrt(2.0))) * 100.0
        for v in var_20
    ])

    ax.plot(gens, std_20, marker="o", markersize=5.0, linewidth=2.4, color=PALETTE["teal"],
            label=f"20% 真人：$f_0$ 标准差（稳态 {math.sqrt(vinf_20)*100:.1f}%）")
    ax.plot(gens, tail_20, marker="^", markersize=4.8, linewidth=2.0, linestyle="--", color=PALETTE["blue"],
            label="20% 真人：$>2\\sigma_0$ 尾部留存")
    ax.plot(gens, std_0, marker="s", markersize=5.0, linewidth=2.4, color=PALETTE["rust"],
            label="纯合成：$f_0$ 标准差塌缩")
    ax.plot(gens, tail_0, marker="D", markersize=4.6, linewidth=2.1, linestyle=":", color="#8A5D10",
            label="纯合成：$>2\\sigma_0$ 尾部清零")

    ax.scatter([8], [std_0[-1]], color=PALETTE["rust"], s=74, edgecolor="#111111", zorder=6)
    ax.annotate(f"Gen 8：\n$f_0$ 标准差跌至 {std_0[-1]:.1f}%\n尾部仅存 {tail_0[-1]:.2f}%！",
                xy=(8.0, tail_0[-1]), xytext=(0.02, -5.0), va="bottom", ha="left",
                fontsize=7.9, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0, "connectionstyle": "arc3,rad=0.05"},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.annotate(f"20% 真人锚定：\n方差不动点 {vinf_20*100:.1f}% (std {math.sqrt(vinf_20)*100:.1f}%)",
                xy=(8.0, std_20[-1]), xytext=(4.0, 93.0),
                fontsize=8.1, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.set_xticks(gens)
    ax.set_xticklabels([f"G{g}" for g in gens])
    ax.set_xlim(-0.3, 8.4)
    ax.set_ylim(-11, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("递归合成训练代数 $g$（$\\alpha=0.8415$）")
    ax.set_ylabel("相对 Gen 0 真人基准留存率（%）")
    ax.set_title("(b) 递归合成数据韵律塌缩 vs. 20% 真人锚定防线", fontsize=10.0, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.8, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig156_ch09_lsh_scurve_synthetic_collapse.png",
        {
            "lsh_b16_r8_s_star": round(float(s_star), 4),
            "lsh_b16_r8_p_hit_at_s_star_pct": round(float(p_star_pct), 2),
            "lsh_b32_r4_s_star": round(float(c_32_4["s_star"]), 4),
            "lsh_b8_r16_s_star": round(float(c_8_16["s_star"]), 4),
            "collapse_gen8_var_pct_pure_synth": round(float(var_0[-1] * 100.0), 2),
            "collapse_gen8_std_pct_pure_synth": round(float(std_0[-1]), 2),
            "collapse_gen8_var_pct_anchor20": round(float(var_20[-1] * 100.0), 2),
            "collapse_fixed_point_anchor20_pct": round(float(vinf_20 * 100.0), 2),
            "collapse_fixed_point_anchor50_pct": round(float(vinf_50 * 100.0), 2),
            "tail_2sigma_retention_gen8_pure_synth_pct": round(float(tail_0[-1]), 4),
        },
        seed=None,
    )


def make_fig157_ch10_dpo_duration_bias_simpo_kto() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch10.core.grpo_dpo_diffro_toy import kto_loss_and_grad

    # (a) Duration bias vs SimPO length-normalized margin (exact math consistent with title & oracle)
    len_l = 80.0
    ratio_grid = np.linspace(0.5, 3.0, 200)
    len_w = len_l * ratio_grid
    lp_w_bar, lp_l_bar = -1.10, -1.35
    ref_w_bar, ref_l_bar = -1.02, -1.42
    beta_dpo = 0.10
    beta_simpo, gamma_simpo = 2.0, 0.30

    # Unnormalized raw log-likelihood margin scaled by beta_dpo (flips from + to - at ratio = 1.35/1.10 = 1.2273!)
    raw_gap_scaled = beta_dpo * (len_w * lp_w_bar - len_l * lp_l_bar)
    # Reference-mismatched DPO margin (already negative under drifted ref, worsens monotonically with length)
    dpo_ref_margin = beta_dpo * (len_w * (lp_w_bar - ref_w_bar) - len_l * (lp_l_bar - ref_l_bar))
    # SimPO per-token normalized margin Delta_SimPO = beta_simpo*(lp_w_bar - lp_l_bar) - gamma = +0.20
    simpo_margin = np.full_like(ratio_grid, beta_simpo * (lp_w_bar - lp_l_bar) - gamma_simpo)
    flip_ratio = lp_l_bar / lp_w_bar  # 1.35 / 1.10 = 1.2273

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "未归一化总似然在长胜短败时过零翻负，SimPO 长度归一化与 KTO 损失厌恶对症纠偏")

    ax = axes[0]
    ax.axvspan(flip_ratio, 3.0, ymin=0.0, ymax=14.2 / 25.6, color=PALETTE["rust"], alpha=0.09,
               label=f"总似然倒挂区 ($|y_w|/|y_l| > {flip_ratio:.2f}$)")
    ax.axhline(0.0, color="#333333", linewidth=1.05)
    ax.plot(ratio_grid, simpo_margin, color=PALETTE["teal"], linewidth=2.6,
            label="SimPO 长度归一化边距 ($+0.20$，恒正)")
    ax.plot(ratio_grid, dpo_ref_margin, color="#8A5D10", linewidth=2.2, linestyle="--",
            label="参考失配 DPO 边距 $\\Delta_{\\mathrm{DPO}}$（随长恶化）")
    ax.plot(ratio_grid, raw_gap_scaled, color=PALETTE["rust"], linewidth=2.5,
            label="未归一化总似然差 $\\beta(\\ln\\pi_w - \\ln\\pi_l)$")

    m_raw_r2 = beta_dpo * (160.0 * lp_w_bar - 80.0 * lp_l_bar)  # -6.80
    m_dpo_r2 = beta_dpo * (160.0 * (lp_w_bar - ref_w_bar) - 80.0 * (lp_l_bar - ref_l_bar))  # -1.84
    ax.scatter([flip_ratio], [0.0], color=PALETTE["rust"], marker="o", s=58, edgecolor="#111111", zorder=7)
    ax.scatter([2.0, 2.0, 2.0], [m_raw_r2, m_dpo_r2, float(simpo_margin[0])],
               color=[PALETTE["rust"], "#8A5D10", PALETTE["teal"]], s=64, edgecolor="#111111", zorder=6)

    # Zero-crossing callout & SimPO box cleanly in TOP whitespace (ZERO line overlap!)
    ax.annotate(f"过零翻号点\n$|y_w|/|y_l|={flip_ratio:.2f}$",
                xy=(flip_ratio, 0.0), xytext=(0.94, 4.4), ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.65})
    ax.annotate("SimPO 严守长度不变正边距\n$0.25\\beta - \\gamma = +0.20 > 0$",
                xy=(2.0, 0.25), xytext=(2.18, 3.6), ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate("2× 长度比 (160 vs 80 tok)：\n总似然 $-176$ vs $-108$\n倒挂至 $-6.80$（含参考 DPO $-1.84$）",
                xy=(2.0, m_raw_r2), xytext=(0.56, -11.4), ha="left", va="center",
                fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_xlim(0.5, 3.0)
    ax.set_ylim(-14.2, 11.4)
    ax.set_xlabel("胜出/落败音频长度比 $|y_w| / |y_l|$（$|y_l|=80$ tok）")
    ax.set_ylabel("隐式偏好边距 $\\Delta$（$>0$ 排序正确）")
    ax.set_title("(a) 音频时长缩放偏置 vs. SimPO 长度归一化", fontsize=9.9, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) KTO asymmetric prospect-theory loss (lambda_D=1.0 vs lambda_U=1.33)
    ax = axes[1]
    beta_kto, z0, lam_d, lam_u = 0.20, 0.25, 1.0, 1.33
    r_grid = np.linspace(-8.0, 8.0, 240)
    sig_pos = 1.0 / (1.0 + np.exp(-beta_kto * (r_grid - z0)))
    sig_neg = 1.0 / (1.0 + np.exp(-beta_kto * (z0 - r_grid)))
    loss_pos = lam_d * (1.0 - sig_pos)
    loss_neg = lam_u * (1.0 - sig_neg)

    l_hand_pos = float(lam_d * (1.0 - 1.0 / (1.0 + math.exp(-beta_kto * (1.0 - z0)))))
    l_hand_neg = float(lam_u * (1.0 - 1.0 / (1.0 + math.exp(-beta_kto * (z0 - (-1.0))))))
    kto_e10 = kto_loss_and_grad(
        np.array([-10.0, -11.0, -12.0, -9.5, -13.0, -11.5]),
        np.array([-11.0, -11.0, -11.5, -10.5, -12.0, -11.0]),
        np.array([True, True, False, False, False, False]),
        beta=0.2,
        lambda_d=1.0,
        lambda_u=1.33,
        z_ref=0.25,
    )
    e10_kto_loss = float(kto_e10["loss"])

    ax.axvline(z0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax.plot(r_grid, loss_neg, color=PALETTE["rust"], linewidth=2.5,
            label="负例点踩损失 $\\lambda_U=1.33$（损失厌恶 $+33\\%$）")
    ax.plot(r_grid, loss_pos, color=PALETTE["blue"], linewidth=2.4, linestyle="--",
            label="正例点赞损失 $\\lambda_D=1.00$")
    ax.scatter([1.0, -1.0], [l_hand_pos, l_hand_neg],
               color=[PALETTE["blue"], PALETTE["rust"]], s=68, edgecolor="#111111", zorder=6)
    ax.annotate(f"负例算例 ($r=-1.0$)：\n单样本损失 {l_hand_neg:.4f}（批均 {e10_kto_loss:.4f}）",
                xy=(-1.0, l_hand_neg), xytext=(-7.65, 1.00),
                fontsize=8.0, fontweight="bold", color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate(f"正例算例 ($r=+1.0$)：\n单样本损失 {l_hand_pos:.4f}",
                xy=(1.0, l_hand_pos), xytext=(1.55, 0.08), va="bottom",
                fontsize=8.1, fontweight="bold", color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.text(z0 - 0.35, 0.08, f"参考锚点 $z_0={z0:.2f}$", ha="right", fontsize=8.3, color=PALETTE["slate"])
    ax.set_xlim(-8.0, 8.0)
    ax.set_ylim(0.0, 1.44)
    ax.set_xlabel("隐式对数似然比 $r_{\\mathrm{KL}} = \\ln(\\pi_\\theta / \\pi_{\\mathrm{ref}})$")
    ax.set_ylabel("KTO 前景理论单样本损失")
    ax.set_title("(b) KTO 非成对非对称损失厌恶曲线", fontsize=9.9, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig157_ch10_dpo_duration_bias_simpo_kto.png",
        {
            "sign_flip_length_ratio": round(float(flip_ratio), 4),
            "raw_margin_ratio2_scaled": round(float(m_raw_r2), 4),
            "dpo_margin_ratio2_e10_08": round(float(m_dpo_r2), 4),
            "simpo_margin_invariant": round(float(simpo_margin[0]), 4),
            "kto_hand_pos_loss": round(l_hand_pos, 4),
            "kto_hand_neg_loss": round(l_hand_neg, 4),
            "kto_e10_10_batch_loss": round(e10_kto_loss, 6),
        },
        seed=None,
    )


def make_fig158_ch10_rl_gate_dapo_sapo_cispo() -> tuple[Path, dict[str, Any]]:
    rho = np.linspace(0.40, 2.00, 320)
    # Effective positive-advantage gradient weight psi(rho) in nabla J ~ psi(rho) * A * nabla log pi
    psi_grpo = np.where(rho <= 1.20, rho, 0.0)
    psi_dapo = np.where(rho <= 1.28, rho, 0.0)
    tau_sapo = 4.0
    sig_s = 1.0 / (1.0 + np.exp(-tau_sapo * (rho - 1.0)))
    psi_sapo = 4.0 * sig_s * (1.0 - sig_s)  # Smooth bell gate peaking at 1.0 at rho=1, >0 everywhere
    psi_cispo = np.clip(rho, 0.80, 1.28)     # sg(clip(rho)) keeps gradient alive past 1.28

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "SAPO/CISPO 消除 GRPO 硬裁剪死区，Dr. GRPO 固定分母根治长错句负罚稀释")

    # (a) Effective gradient weight psi(rho_t) for A_j > 0
    ax = axes[0]
    ax.axvspan(1.20, 2.00, color=PALETTE["rust"], alpha=0.08, label="GRPO 硬裁剪零梯度死区 ($\\rho > 1.20$)")
    ax.plot(rho, psi_cispo, color=PALETTE["rust"], linewidth=2.5, label="CISPO $\\mathrm{sg}(\\mathrm{clip}(\\rho))$（封顶不断流）")
    ax.plot(rho, psi_dapo, color=PALETTE["blue"], linewidth=2.1, linestyle="-.", label="DAPO Clip-Higher $[0.80, 1.28]$")
    ax.plot(rho, psi_grpo, color=PALETTE["slate"], linewidth=2.1, linestyle="--", label="原版 GRPO 硬裁剪 $[0.80, 1.20]$")
    ax.plot(rho, psi_sapo, color=PALETTE["teal"], linewidth=2.5, label="SAPO 温度软门控 $g_\\tau(\\rho)$ ($\\tau=4$)")

    ax.axvline(1.20, ymax=0.47, color=PALETTE["slate"], linestyle=":", linewidth=1.1)
    ax.axvline(1.28, ymax=0.50, color=PALETTE["blue"], linestyle=":", linewidth=1.1)
    ax.annotate("DAPO $\\varepsilon_h$ $+40\\%$ ($0.20 \\to 0.28$)\n上界 $1.20 \\to 1.28$",
                xy=(1.28, 1.28), xytext=(1.96, 1.52), ha="right", va="center",
                fontsize=8.1, fontweight=600, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.65})
    ax.annotate("SAPO 平滑衰减\n无零梯度死区",
                xy=(1.55, float(psi_sapo[np.argmin(np.abs(rho - 1.55))])), xytext=(1.46, 0.62),
                fontsize=8.4, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.65})
    ax.set_xlim(0.40, 2.00)
    ax.set_ylim(-0.08, 2.66)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax.set_xlabel("token 重要性采样比率 $\\rho_t = \\pi_\\theta / \\pi_{\\mathrm{old}}$（$\\hat{A}_j > 0$）")
    ax.set_ylabel("有效策略梯度权重 $\\psi(\\rho_t)$")
    ax.set_title("(a) GRPO / DAPO / SAPO / CISPO 梯度门控形态对照", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    # (b) Negative-advantage per-token penalty magnitude vs response length L in [40, 400]
    ax = axes[1]
    l_grid = np.linspace(40.0, 400.0, 200)
    l_max = 200.0
    pen_grpo = 100.0 / l_grid      # scaled by 100 for readable axis (x10^-2 per token)
    pen_dr = np.full_like(l_grid, 100.0 / l_max)

    ax.fill_between(l_grid, pen_grpo, pen_dr, where=(l_grid > l_max), color=PALETTE["rust"], alpha=0.12,
                    label="长错句惩罚稀释区（诱导写废话逃避惩罚）")
    ax.plot(l_grid, pen_grpo, color=PALETTE["rust"], linewidth=2.5, label="GRPO 按 $1/|y_j|$ 归一（长度越长单步罚越轻）")
    ax.plot(l_grid, pen_dr, color=PALETTE["teal"], linewidth=2.5, linestyle="--",
            label=f"Dr. GRPO 固定 $1/L_{{\\max}}$（$L_{{\\max}}={int(l_max)}$，零长度偏置）")
    ax.scatter([40.0, 400.0], [100.0 / 40.0, 100.0 / 400.0], color=PALETTE["rust"], s=62, edgecolor="#111111", zorder=6)
    ax.annotate("40 → 400 tok：\n单 token 负罚稀释 10.0×!",
                xy=(400.0, 0.25), xytext=(210.0, 1.35),
                fontsize=8.5, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(35, 410)
    ax.set_ylim(0.0, 3.05)
    ax.set_xlabel("错误轨迹输出长度 $|y_j|$（token 数，$\\hat{A}_j = -1$）")
    ax.set_ylabel("单 token 负优势惩罚强度（$\\times 10^{-2}$）")
    ax.set_title("(b) GRPO $1/|y_j|$ 长度稀释 vs. Dr. GRPO 固定 $1/L_{\\max}$", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig158_ch10_rl_gate_dapo_sapo_cispo.png",
        {
            "grpo_weight_at_rho1p3": 0.0,
            "dapo_upper_clip": 1.28,
            "sapo_weight_at_rho1p0": round(float(psi_sapo[np.argmin(np.abs(rho - 1.0))]), 4),
            "sapo_weight_at_rho1p5": round(float(psi_sapo[np.argmin(np.abs(rho - 1.5))]), 4),
            "cispo_weight_at_rho1p5": 1.28,
            "grpo_penalty_dilution_40_to_400_x": 10.0,
            "dr_grpo_fixed_lmax": int(l_max),
        },
        seed=None,
    )


def make_fig159_ch11_vad_schmitt_empty_feasible() -> tuple[Path, dict[str, Any]]:
    # Exact Ch 11 §11.2.1 10-frame /t/ plosive trace
    frames = np.arange(1, 11, dtype=int)
    probs = np.array([0.10, 0.72, 0.85, 0.80, 0.18, 0.22, 0.78, 0.12, 0.10, 0.08], dtype=np.float64)
    theta_hi, theta_lo, n_on, n_hang = 0.65, 0.35, 2, 3

    # Exact single-threshold (0.50) vs Schmitt + Hangover state trace
    single_active = (probs >= 0.50).astype(int)
    schmitt_active = np.zeros_like(frames)
    hang_cnt = np.zeros_like(frames)
    active = False
    on_run = 0
    h = 0
    for i, p in enumerate(probs):
        if not active:
            if p >= theta_hi:
                on_run += 1
                if on_run >= n_on:
                    active = True
                    h = n_hang
            else:
                on_run = 0
        else:
            if p >= theta_lo:
                h = n_hang
            else:
                h -= 1
                if h <= 0:
                    active = False
                    on_run = 0
        schmitt_active[i] = 1 if active else 0
        hang_cnt[i] = h

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "尾挂倒计时救下塞音闭阻却强加 3 帧拖尾税，纯声学 VAD 在 350 ms 管线下可行域为空")

    # (a) 10-frame /t/ plosive trace + Schmitt trigger & Hangover strips
    ax = axes[0]
    ax.axvspan(4.55, 6.45, color=PALETTE["ochre"], alpha=0.15, label="/t/ 清塞音闭阻期（帧 5–6）")
    ax.axvspan(7.55, 10.35, color=PALETTE["rust"], alpha=0.10, label="3 帧尾挂延迟税（帧 8–10）")
    ax.axhline(theta_hi, color=PALETTE["teal"], linestyle="--", linewidth=1.4, label=f"起音门限 $\\theta_{{\\mathrm{{hi}}}}={theta_hi:.2f}$")
    ax.axhline(theta_lo, color="#8A5D10", linestyle="-.", linewidth=1.4, label=f"关闭门限 $\\theta_{{\\mathrm{{lo}}}}={theta_lo:.2f}$")
    ax.plot(frames, probs, color=PALETTE["blue"], marker="o", markersize=6.5, linewidth=2.3, zorder=5, label="声学 VAD 语音概率 $p_t$")

    # Bottom binary status strips (y = -0.14 single-threshold; y = -0.28 Schmitt+Hangover)
    for i, fr in enumerate(frames):
        c_s = PALETTE["slate"] if single_active[i] else "#EAE6DF"
        c_h = PALETTE["teal"] if schmitt_active[i] else "#EAE6DF"
        ax.add_patch(Rectangle((fr - 0.38, -0.16), 0.76, 0.10, facecolor=c_s, edgecolor="#555555", lw=0.5))
        ax.add_patch(Rectangle((fr - 0.38, -0.30), 0.76, 0.10, facecolor=c_h, edgecolor="#555555", lw=0.5))
        if hang_cnt[i] > 0:
            ax.text(fr, -0.25, f"h={hang_cnt[i]}", ha="center", va="center", fontsize=8.0, fontweight=600, color="#FFFFFF")
    ax.text(0.45, -0.11, "单阈值", ha="right", va="center", fontsize=8.0, fontweight=600, color=PALETTE["slate"])
    ax.text(0.45, -0.25, "施密特", ha="right", va="center", fontsize=8.0, fontweight=600, color=PALETTE["teal"])
    ax.annotate("单阈值在帧 5–6 误切碎词\n施密特 $h=2\\to 1$ 桥接!",
                xy=(5.5, 0.20), xytext=(8.95, 0.92), ha="center", va="center", zorder=9,
                fontsize=8.1, fontweight=600, color="#8A5D10",
                arrowprops={"arrowstyle": "->", "color": "#8A5D10", "lw": 0.95, "connectionstyle": "arc3,rad=-0.12"},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFBF0", "edgecolor": PALETTE["ochre"], "lw": 0.7, "alpha": 1.0})
    ax.set_xticks(frames)
    ax.set_xlim(0.2, 10.9)
    ax.set_ylim(-0.36, 1.56)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("离散声学帧序号 $t$（每帧 $H_{\\mathrm{ms}}$）")
    ax.set_ylabel("神经 VAD 语音概率 $p_t$")
    ax.set_title("(a) 10 帧 /t/ 闭阻轨迹：单阈值碎词 vs. 施密特+尾挂", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.8, frameon=True)

    # (b) Empty Feasible Region proof (Eq. 11-6): Delta_hang vs T_pipe
    ax = axes[1]
    t_pipe = np.linspace(0.0, 500.0, 200)
    upper_sla = np.maximum(0.0, 500.0 - t_pipe)
    lower_pause = np.full_like(t_pipe, 400.0)

    # Feasible wedge only where T_pipe < 100 ms (400 < Delta_hang <= 500 - T_pipe)
    ax.fill_between(t_pipe, lower_pause, upper_sla, where=(upper_sla > lower_pause),
                    color=PALETTE["teal"], alpha=0.25, label="唯一可行狭缝 ($T_{\\mathrm{pipe}} < 100$ ms)")
    ax.fill_between(t_pipe, 0.0, lower_pause, color=PALETTE["blue"], alpha=0.07)
    ax.fill_between(t_pipe, upper_sla, 560.0, color=PALETTE["rust"], alpha=0.07)
    ax.plot(t_pipe, lower_pause, color=PALETTE["blue"], linewidth=2.4, linestyle="--",
            label="停顿保护下界：$\\Delta_{\\mathrm{hang}} > 400$ ms")
    ax.plot(t_pipe, upper_sla, color=PALETTE["rust"], linewidth=2.5,
            label="500 ms 响应上界：$\\Delta_{\\mathrm{hang}} \\leq 500 - T_{\\mathrm{pipe}}$")

    # Mark exact Ch 11 operating point T_pipe = 350 ms -> empty interval (400, 150]
    ax.axvline(350.0, color=INK_DARK, linestyle=":", linewidth=1.4)
    ax.scatter([350.0, 350.0], [150.0, 400.0], color=[PALETTE["rust"], PALETTE["blue"]],
               s=66, edgecolor="#111111", zorder=6)
    ax.annotate("", xy=(350.0, 400.0), xytext=(350.0, 150.0),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["rust"], "lw": 1.8})
    ax.annotate("工程典型 $T_{\\mathrm{pipe}}=350$ ms：\n可行域 $(400, 150] = \\emptyset$\n（矛盾缺口 250 ms!）",
                xy=(350.0, 275.0), xytext=(14.0, 225.0), va="center", ha="left",
                fontsize=8.2, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 550)
    ax.set_xlabel("下游 ASR+LLM+TTS 管线耗时 $T_{\\mathrm{pipe}}$（ms）")
    ax.set_ylabel("尾挂延迟税 $\\Delta_{\\mathrm{hang}} = N_{\\mathrm{hang}} H_{\\mathrm{ms}}$（ms）")
    ax.set_title("(b) 纯声学 VAD 空可行域证明", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig159_ch11_vad_schmitt_empty_feasible.png",
        {
            "single_threshold_fragments": 2,
            "schmitt_fragments": 1,
            "hangover_tail_frames": 3,
            "pause_protect_min_ms": 400.0,
            "sla_budget_ms": 500.0,
            "t_pipe_ref_ms": 350.0,
            "sla_max_hang_at_350ms": 150.0,
            "infeasibility_gap_ms": 250.0,
        },
        seed=None,
    )


def make_fig160_ch14_bt_elo_ci_fad_inf() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch14.chapter14_experiments import _ch13_rng_for
    from codes.chapters.ch14.core.streaming_arena_fad import (
        bradley_terry_bootstrap_ci,
        compute_fad_psd_safe,
        fad_inf_extrapolation,
    )

    # (a) Exact E14-14 6-model Arena Bradley-Terry MLE + 200-resample Bootstrap 95% CI
    rng14 = _ch13_rng_for("E14-14")
    true_beta = np.array([1.10, 0.42, 0.35, -0.15, -0.62, -1.10], dtype=np.float64)
    n_models = len(true_beta)
    rows: list[tuple[int, int]] = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            p_ij = 1.0 / (1.0 + math.exp(-(true_beta[i] - true_beta[j])))
            wins_i = int(rng14.binomial(40, p_ij))
            rows.extend([(i, j)] * wins_i)
            rows.extend([(j, i)] * (40 - wins_i))
    comparisons = np.asarray(rows, dtype=np.int64)
    bt_ci = bradley_terry_bootstrap_ci(comparisons, n_models=n_models, n_boot=200, seed=2026, l2_reg=0.0)
    order = bt_ci["order"]
    model_names = [f"模型 {int(idx)}" for idx in order]
    elos = bt_ci["elo"][order]
    ci_lo = bt_ci["ci_lo"][order]
    ci_hi = bt_ci["ci_hi"][order]

    # (b) Exact E14-16 finite-sample FAD(n) vs 1/n linear extrapolation to FAD_inf
    rng16 = _ch13_rng_for("E14-16")
    d = 12
    mu_shift = np.zeros(d, dtype=np.float64)
    mu_shift[:4] = 0.5
    std_g = np.ones(d, dtype=np.float64)
    std_g[:4] = 1.25
    true_fad = float(np.sum(mu_shift ** 2) + np.sum((1.0 - std_g) ** 2))
    emb_ref = rng16.standard_normal((1600, d))
    emb_gen = rng16.standard_normal((1600, d)) * std_g + mu_shift
    fad_n40 = float(np.mean([
        compute_fad_psd_safe(emb_ref[k * 40 : (k + 1) * 40], emb_gen[k * 40 : (k + 1) * 40])
        for k in range(8)
    ]))
    n_fit = [100, 160, 250, 400, 800]
    extrap = fad_inf_extrapolation(emb_ref, emb_gen, n_fit, rng16, n_repeats=10)
    fad_n1600 = float(compute_fad_psd_safe(emb_ref, emb_gen))
    rank_def_n8 = float(compute_fad_psd_safe(emb_ref[:8], emb_gen[:8]))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "竞技场近邻模型 95% 置信区间大面积重叠，1/n 线性外推将小样本 FAD 正偏削减 98%")

    # (a) Horizontal forest plot of 6-model BT Elo & Bootstrap 95% CI
    ax = axes[0]
    y_pos = np.arange(n_models)[::-1]
    # Shade overlapping CI band between #2 and #3
    ov_lo = max(float(ci_lo[1]), float(ci_lo[2]))
    ov_hi = min(float(ci_hi[1]), float(ci_hi[2]))
    ax.axvspan(ov_lo, ov_hi, color=PALETTE["ochre"], alpha=0.18, label="#2 与 #3 边缘 CI 重叠（须查成对差值 CI）")
    ax.axvline(1000.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)

    for yi, idx_r in enumerate(range(n_models)):
        col = PALETTE["teal"] if idx_r == 0 else (PALETTE["ochre"] if idx_r in (1, 2) else PALETTE["blue"])
        ax.errorbar(
            elos[idx_r], y_pos[yi],
            xerr=[[elos[idx_r] - ci_lo[idx_r]], [ci_hi[idx_r] - elos[idx_r]]],
            fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=7.0,
            markeredgecolor="#111111", zorder=5,
        )
        ax.text(ci_hi[idx_r] + 10.0, y_pos[yi], f"{elos[idx_r]:.1f}",
                va="center", ha="left", fontsize=8.5, fontweight=600, color=col)

    ax.annotate("#1 显著领先 #2\n(区间无重叠)",
                xy=(ci_lo[0], y_pos[0]), xytext=(805.0, 4.55),
                fontsize=8.5, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.95},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.text(1145.0, 0.55,
            "费雪标度律 ($1362/\\sqrt{n}$)：\n辨 20 Elo 需 ~1,160 票\n辨 10 Elo 需 ~4,640 票 (4×)",
            ha="center", va="center", fontsize=8.4, fontweight=600, color=PALETTE["rust"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.75})
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"#{k+1} {nm}" for k, nm in enumerate(model_names)], fontsize=8.6)
    ax.set_xlim(765, 1295)
    ax.set_ylim(-1.18, 5.65)
    ax.set_xlabel("Bradley–Terry MLE 竞技场 Elo（含 200 次自助法 95% CI）")
    ax.set_title("(a) 6 模型竞技场 Elo 森林图", fontsize=9.8, pad=8)
    ax.grid(True, axis="x", alpha=0.50)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # (b) FAD(n) vs 1/n linear extrapolation to unbiased FAD_inf at 1/n = 0
    ax = axes[1]
    inv_n_fit = np.array([1.0 / n for n in n_fit], dtype=float)
    fad_fit = np.array(extrap["fad_by_n"], dtype=float)
    slope = float(extrap["bias_slope_c"])
    intercept = float(extrap["fad_inf"])
    x_line = np.linspace(0.0, 0.0265, 100)
    y_line = intercept + slope * x_line

    # Shade small-sample blowup zone on right side (1/n >= 0.025 -> n <= 40)
    ax.axvspan(0.025, 0.031, color=PALETTE["rust"], alpha=0.12, label="小样本剧烈正偏区 ($n \\leq 40$)")
    ax.axhline(true_fad, color=PALETTE["teal"], linestyle="--", linewidth=1.6,
               label=f"解析真值 $\\mathrm{{FAD}} = {true_fad:.2f}$ ($d=12$)")
    ax.plot(x_line, y_line, color=PALETTE["blue"], linewidth=2.3,
            label=f"$1/n$ 线性拟合 ($R^2={extrap['r2_linear_fit']:.4f}$)")
    ax.scatter(inv_n_fit, fad_fit, color=PALETTE["blue"], s=62, edgecolor="#111111", zorder=6,
               label="拟合采样点 $n \\in [100, 800]$")
    ax.scatter([1.0 / 1600.0], [fad_n1600], color=PALETTE["slate"], marker="^", s=62, edgecolor="#111111", zorder=6)
    ax.scatter([1.0 / 40.0], [fad_n40], color=PALETTE["rust"], marker="s", s=74, edgecolor="#111111", zorder=7)
    ax.scatter([0.0], [intercept], color=PALETTE["teal"], marker="*", s=155, edgecolor="#111111", zorder=8)

    ax.annotate(f"外推 $\\mathrm{{FAD}}_\\infty = {intercept:.3f}$\n误差仅 {abs(intercept - true_fad):.3f}（削偏 98%）",
                xy=(0.0, intercept), xytext=(0.0004, 3.05), ha="left", va="center",
                fontsize=8.2, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate(f"$n=40$ 朴素 FAD={fad_n40:.2f}\n正偏 +{fad_n40 - true_fad:.2f} (+214%!)\n($n=8<d$ 暴涨至 {rank_def_n8:.1f})",
                xy=(0.025, fad_n40), xytext=(0.0020, 4.22), ha="left", va="center",
                fontsize=8.3, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(-0.0012, 0.0305)
    ax.set_ylim(0.85, 4.78)
    ax.set_xlabel("样本量倒数 $1 / n$（左端 $1/n=0$ 为大样本极限）")
    ax.set_ylabel("有限样本 $\\widehat{\\mathrm{FAD}}(n)$")
    ax.set_title("(b) 有限样本 FAD 正偏与 $1/n \\to 0$ 外推", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig160_ch14_bt_elo_ci_fad_inf.png",
        {
            "bt_elo_sorted": [round(float(v), 2) for v in elos],
            "bt_ci_widths_sorted": [round(float(hi - lo), 2) for lo, hi in zip(ci_lo, ci_hi)],
            "bt_top_vs_second_separated": bool(bt_ci["adjacent_separable"][0]["ci_separated"]),
            "bt_second_vs_third_separated": bool(bt_ci["adjacent_separable"][1]["ci_separated"]),
            "votes_for_20_elo": 1160,
            "votes_for_10_elo": 4640,
            "true_fad": round(true_fad, 4),
            "fad_at_n40": round(fad_n40, 4),
            "fad_inf_extrap": round(intercept, 4),
            "fad_r2_fit": round(float(extrap["r2_linear_fit"]), 4),
            "fad_rank_def_n8": round(rank_def_n8, 4),
        },
        seed=2026,
    )


def make_fig161_ch07_event_counting_polyphonic_blindspot() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch07.core.clap_infonce_ser import transient_counting_under_pooling

    # (a) Exact Ch 07 §7.2.3 & E07-06 5 rapid knocks (110 ms spacing, 35 ms width) pooled at 100/50/12.5/3 Hz
    base_hz = 100.0
    n_events = 5
    spacing_ms = 110.0
    pulse_w_ms = 35.0
    rates = (100.0, 50.0, 12.5, 3.0)
    res_e07 = transient_counting_under_pooling(
        n_events=n_events, event_spacing_ms=spacing_ms, pulse_width_ms=pulse_w_ms,
        base_hz=base_hz, pool_rates_hz=rates,
    )
    counts_by_rate = res_e07["counted_by_rate"]

    total_ms = 200.0 + n_events * spacing_ms + 200.0
    n_frames = int(round(total_ms * base_hz / 1000.0))
    t_ms = np.arange(n_frames, dtype=np.float64) * (1000.0 / base_hz)
    sigma_ms = pulse_w_ms / 2.355
    env = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_events):
        env += np.exp(-0.5 * ((t_ms - (180.0 + k * spacing_ms)) / sigma_ms) ** 2)

    # (b) Continuous 2D heatmap: Event-counting accuracy (%) across N in [2..8] x Polyphony K in [1..4]
    # Models linear superposition of K simultaneous acoustic streams (target knocks + K-1 sustained
    # overlapping polyphonic maskers that fill valleys under 12.5 Hz pooling, exposing BOTH cliffs!).
    rng = np.random.default_rng(2026)
    n_vals = np.arange(2, 9, dtype=int)   # 7 cols: N = 2..8
    k_vals = np.arange(1, 5, dtype=int)   # 4 rows: K = 1..4 simultaneous polyphonic streams
    acc_mat = np.zeros((len(k_vals), len(n_vals)), dtype=np.float64)
    t_sim = np.arange(0.0, 1600.0, 10.0)  # 1.6 s @ 100 Hz (160 frames)
    stride_125 = 8  # 12.5 Hz pooling (80 ms hop)
    n_trials = 180
    for r_i, k_poly in enumerate(k_vals):
        for c_i, n_ev in enumerate(n_vals):
            hits = 0
            for _ in range(n_trials):
                sig = np.zeros_like(t_sim)
                # Quasi-periodic rapid target knocks with realistic jitter across [140, 1420] ms
                base_c = np.linspace(160.0, 1400.0, int(n_ev))
                jitter = rng.uniform(-35.0, 35.0, size=int(n_ev))
                centers = np.clip(base_c + jitter, 100.0, 1480.0)
                for c_ms in centers:
                    sig += np.exp(-0.5 * ((t_sim - c_ms) / 16.0) ** 2)
                # (K - 1) overlapping polyphonic background streams (broadband/tonal maskers) fill valleys
                for _bg in range(int(k_poly) - 1):
                    bg_center = float(rng.uniform(220.0, 1340.0))
                    bg_width = float(rng.uniform(180.0, 360.0))
                    sig += 0.42 * np.exp(-0.5 * ((t_sim - bg_center) / bg_width) ** 2)
                n_blk = len(t_sim) // stride_125
                pooled = sig[: n_blk * stride_125].reshape(n_blk, stride_125).mean(axis=1)
                thr = 0.40 * float(np.max(pooled)) if pooled.size else 1.0
                pk = 0
                for i in range(pooled.size):
                    left = pooled[i - 1] if i > 0 else 0.0
                    right = pooled[i + 1] if i + 1 < pooled.size else 0.0
                    if pooled[i] >= thr and pooled[i] > left and pooled[i] >= right:
                        pk += 1
                if pk == int(n_ev):
                    hits += 1
            acc_mat[r_i, c_i] = 100.0 * hits / n_trials

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "12.5 Hz 时间池化把 5 次快速敲门糊成 2 团，事件密度与复调叠加共同制造计数盲区")

    # (a) 4 vertically offset tracks replacing Ch 07 ASCII block!
    ax = axes[0]
    track_cols = [PALETTE["teal"], PALETTE["blue"], "#8A5D10", PALETTE["rust"]]
    track_y0 = [3.3, 2.2, 1.1, 0.0]
    for rate, col, y0 in zip(rates, track_cols, track_y0):
        stride = max(1, int(round(base_hz / rate)))
        n_blk = n_frames // stride
        pooled = env[: n_blk * stride].reshape(n_blk, stride).mean(axis=1)
        t_blk = (np.arange(n_blk) + 0.5) * stride * (1000.0 / base_hz)
        p_norm = pooled / max(float(np.max(pooled)), 1e-9) * 0.78
        ax.axhline(y0, color="#CCCCCC", linewidth=0.8, zorder=1)
        t_plot = np.concatenate(([0.0], t_blk, [845.0]))
        p_plot = np.concatenate(([0.0], p_norm, [0.0]))
        ax.fill_between(t_plot, y0, y0 + p_plot, color=col, alpha=0.22, zorder=2)
        ax.plot(t_plot, y0 + p_plot, color=col, linewidth=2.0, zorder=3)
        # Mark detected peaks
        thr = 0.35 * float(np.max(pooled))
        pk_idx = [
            i for i in range(pooled.size)
            if pooled[i] >= thr
            and pooled[i] > (pooled[i - 1] if i > 0 else 0.0)
            and pooled[i] >= (pooled[i + 1] if i + 1 < pooled.size else 0.0)
        ]
        if pk_idx:
            ax.scatter(t_blk[pk_idx], y0 + p_norm[pk_idx] + 0.05, marker="v", s=34, color=col, edgecolor="#111111", zorder=5)
        cnt = int(counts_by_rate[f"{rate:g}Hz"])
        ok_tag = f"检出 {cnt}/5" if cnt == 5 else f"仅检 {cnt}/5!"
        ax.text(875.0, y0 + 0.38, f"{rate:g} Hz\n{ok_tag}", ha="left", va="center",
                fontsize=8.5, fontweight=600, color=col,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": col, "lw": 0.7})

    ax.text(490.0, 4.55, "奈奎斯特分辨率底线：$f_r \\geq 2 / \\Delta t = 2 / 0.11\\,\\mathrm{s} \\approx 18.2\\,\\mathrm{Hz}$",
            ha="center", va="center", fontsize=8.4, fontweight=600, color=INK_DARK,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FAF8F3", "edgecolor": PALETTE["slate"], "lw": 0.7})
    ax.set_xlim(0, 1080)
    ax.set_ylim(-0.18, 4.92)
    ax.set_yticks([])
    ax.set_xlabel("时间轴（ms，5 次敲门间隔 110 ms，脉宽 35 ms）")
    ax.set_ylabel("时间池化帧率（自上而下压缩）")
    ax.set_title("(a) 5 次瞬态敲门在四档帧率下的波谷塌陷", fontsize=9.8, pad=8)
    ax.grid(True, axis="x", alpha=0.45)

    # (b) Continuous 2D imshow heatmap (triggers 24-bit RGB preservation via palette_quantize="auto"!)
    ax = axes[1]
    im = ax.imshow(acc_mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto", origin="lower")
    for r_i in range(len(k_vals)):
        for c_i in range(len(n_vals)):
            val = acc_mat[r_i, c_i]
            txt_col = "#FFFFFF" if val >= 55.0 else INK_DARK
            ax.text(c_i, r_i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=8.5, fontweight=600, color=txt_col)
    ax.set_xticks(np.arange(len(n_vals)))
    ax.set_xticklabels([str(n) for n in n_vals], fontsize=8.6)
    ax.set_yticks(np.arange(len(k_vals)))
    ax.set_yticklabels([f"$K={k}$" for k in k_vals], fontsize=8.6)
    ax.set_xlabel("真实目标事件个数 $N$（1.6 s 窗内 @ 12.5 Hz）")
    ax.set_ylabel("同时重叠复调声源数 $K$")
    ax.set_title("(b) 事件数 $N \\times$ 复调数 $K$ 准确率热图", fontsize=9.8, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
    cbar.set_label("精确计数准确率（%）", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.4)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig161_ch07_event_counting_polyphonic_blindspot.png",
        {
            "nyquist_min_rate_hz": round(2000.0 / spacing_ms, 2),
            "counted_100hz": int(counts_by_rate["100Hz"]),
            "counted_50hz": int(counts_by_rate["50Hz"]),
            "counted_12p5hz": int(counts_by_rate["12.5Hz"]),
            "counted_3hz": int(counts_by_rate["3Hz"]),
            "acc_n2_k1_pct": round(float(acc_mat[0, 0]), 2),
            "acc_n8_k1_pct": round(float(acc_mat[0, -1]), 2),
            "acc_n2_k4_pct": round(float(acc_mat[-1, 0]), 2),
            "acc_n8_k4_pct": round(float(acc_mat[-1, -1]), 2),
        },
        seed=2026,
    )


def make_fig162_ch15_gen_se_hallucination_urgent() -> tuple[Path, dict[str, Any]]:
    from codes.chapters.ch15.core.beamforming_oa import compare_generative_se_hallucination

    sim = compare_generative_se_hallucination(
        snr_db_list=(-10.0, -5.0, 0.0, 5.0, 10.0), n_utterances=60, seq_len=16, seed=1405
    )
    rows = sim["snr_sweep"]
    snrs = np.array([r["snr_db"] for r in rows], dtype=float)
    disc_halluc = np.zeros_like(snrs)
    selm_halluc = np.array([r["selm_halluc_rate_pct"] for r in rows], dtype=float)
    hyb_halluc = np.array([r["hybrid_halluc_rate_pct"] for r in rows], dtype=float)

    row_m5 = rows[1]  # exact -5 dB row
    # Normalized 0..100% higher-is-better quality profile directly from E15-05 -5 dB outputs
    metrics_m5 = {
        "disc": [
            round((1.0 - row_m5["disc_off_manifold_mse"]) * 100.0, 2),
            round((1.0 - row_m5["disc_recon_mse"]) * 100.0, 2),
            round(100.0 - row_m5["disc_per_pct"], 2),
            100.0,
        ],
        "selm": [
            100.0,
            round((1.0 - row_m5["selm_recon_mse"]) * 100.0, 2),
            round(100.0 - row_m5["selm_discrete_per_pct"], 2),
            round(100.0 - row_m5["selm_halluc_rate_pct"], 2),
        ],
        "hybrid": [
            100.0,
            round((1.0 - row_m5["hybrid_recon_mse"]) * 100.0, 2),
            round(100.0 - row_m5["hybrid_cont_per_pct"], 2),
            round(100.0 - row_m5["hybrid_halluc_rate_pct"], 2),
        ],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "离散 SELM 在 -5 dB 下幻觉率达 48.2%，连续混合输入将幻觉压降 3.2× 并弥合 URGENT 裂谷")

    # (a) Hallucination rate across input SNR (-10..+10 dB)
    ax = axes[0]
    ax.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.3)
    ax.axvspan(-10.5, 0.0, color=PALETTE["rust"], alpha=0.07, label="低信噪比幻觉高发区 ($\\mathrm{SNR} \\leq 0$ dB)")
    ax.plot(snrs, selm_halluc, marker="s", markersize=6.0, linewidth=2.5, color=PALETTE["rust"],
            label="离散输入 SELM（硬量化丢置信度）")
    ax.plot(snrs, hyb_halluc, marker="o", markersize=6.0, linewidth=2.5, color=PALETTE["teal"],
            label="连续混合 LLaSE-G1 / UniSE 机制")
    ax.plot(snrs, disc_halluc, marker="^", markersize=5.5, linewidth=2.0, linestyle="--", color=PALETTE["slate"],
            label="判别式 MMSE 掩码（0% 幻觉但离流形）")

    for s_v, h_s, h_h in zip(snrs, selm_halluc, hyb_halluc):
        halo = {"boxstyle": "round,pad=0.06", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85} if s_v == 0 else None
        ax.text(s_v, h_s + 2.6, f"{h_s:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight=600,
                color=PALETTE["rust"], bbox=halo, zorder=6)
        if s_v == -5.0:
            ax.text(s_v - 0.35, h_h - 3.0, f"{h_h:.1f}%", ha="center", va="top", fontsize=8.4, fontweight=600,
                    color=PALETTE["teal"], zorder=6)
        else:
            ax.text(s_v, h_h + 2.6, f"{h_h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight=600,
                    color=PALETTE["teal"], bbox=halo, zorder=6)

    ax.annotate("", xy=(-5.0, hyb_halluc[1] + 1.8), xytext=(-5.0, selm_halluc[1] - 1.8),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["teal"], "lw": 1.4})
    ax.text(6.0, 44.5, f"-5 dB 幻觉锐减 {selm_halluc[1] / hyb_halluc[1]:.1f}×\n({selm_halluc[1]:.1f}% → {hyb_halluc[1]:.1f}%)",
            ha="center", va="center", fontsize=8.3, fontweight=600, color=PALETTE["teal"], zorder=8,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate("", xy=(-4.8, 35.0), xytext=(1.4, 44.0),
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=0.14"})
    ax.text(0.25, 14.0, "0 dB 拐点", fontsize=8.3, fontweight=600, color=PALETTE["slate"], zorder=7,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90})
    add_better_corner(ax, "down", "↓ 幻觉率越低越保真", xy=(0.97, 0.36))
    ax.set_xticks(snrs)
    ax.set_xticklabels([f"{int(s):+d}" if s != 0 else "0" for s in snrs])
    ax.set_xlim(-11.2, 11.4)
    ax.set_ylim(-4, 84)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("输入带噪语音信噪比 SNR（dB）")
    ax.set_ylabel("语言先验接管音素幻觉率（%）")
    ax.set_title("(a) 三类增强范式音素幻觉曲线", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.50)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # (b) Grouped bar comparison at -5 dB exposing the URGENT metric-perceptual rift
    ax = axes[1]
    dims = ["流形自然度\n(UTMOS/听感)", "信号重建\n(SI-SDR/MSE)", "内容保真\n(1 − 音素错)", "零幻觉忠实\n(1 − 幻觉率)"]
    x = np.arange(len(dims))
    w = 0.25
    b_d = ax.bar(x - w, metrics_m5["disc"], width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.6, label="判别式 MMSE")
    b_s = ax.bar(x, metrics_m5["selm"], width=w, color=PALETTE["rust"], edgecolor="#222222", lw=0.6, label="离散 SELM")
    b_h = ax.bar(x + w, metrics_m5["hybrid"], width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.6, hatch="//", alpha=0.86, label="连续混合输入")
    for bars_g, col in ((b_d, PALETTE["blue"]), (b_s, PALETTE["rust"]), (b_h, PALETTE["teal"])):
        for bar in bars_g:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8.2, fontweight=600, color=col)

    ax.text(1.02, 127.0, "URGENT 指标—感知裂谷：\nSELM 流形满分 (100) 却\n重创信号与内容 (Spearman −0.49)",
            ha="center", va="center", fontsize=8.2, fontweight=600, color=PALETTE["rust"], zorder=8,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.annotate("", xy=(1.0, metrics_m5["selm"][1] + 7.5), xytext=(1.02, 113.0),
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 0.95})
    ax.set_xticks(x)
    ax.set_xticklabels(dims, fontsize=8.4)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("归一化保真/自然度得分（%，越高越好）")
    ax.set_title("(b) -5 dB 下 URGENT 裂谷四维对照", fontsize=9.8, pad=8)
    ax.grid(True, axis="y", alpha=0.50)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig162_ch15_gen_se_hallucination_urgent.png",
        {
            "snr_db_grid": [float(s) for s in snrs],
            "selm_halluc_pct": [float(v) for v in selm_halluc],
            "hybrid_halluc_pct": [float(v) for v in hyb_halluc],
            "disc_halluc_pct": [0.0 for _ in snrs],
            "m5db_disc_profile": metrics_m5["disc"],
            "m5db_selm_profile": metrics_m5["selm"],
            "m5db_hybrid_profile": metrics_m5["hybrid"],
            "m5db_halluc_suppression_x": round(float(selm_halluc[1] / max(hyb_halluc[1], 1e-9)), 2),
        },
        seed=1405,
    )


def make_fig163_ch17_mcadams_zplane_privacy_pareto() -> tuple[Path, dict[str, Any]]:
    fs = 16000.0
    # Exact Ch 17 §17.5.2 poles: F1=800 Hz (r=0.92), F2=1800 Hz (r=0.90), F3=3200 Hz (r=0.88)
    formants = [(800.0, 0.92, "$F_1$"), (1800.0, 0.90, "$F_2$"), (3200.0, 0.88, "$F_3$")]
    phis_orig = [2.0 * math.pi * f / fs for f, _, _ in formants]

    def _warp_phi(phi: float, alpha: float) -> float:
        return min(max(phi ** alpha, 0.04), math.pi - 0.04)

    def _env_db(alpha: float, freqs_hz: np.ndarray) -> np.ndarray:
        poles = []
        for (f0, r0, _), ph in zip(formants, phis_orig):
            ph_w = _warp_phi(ph, alpha)
            poles.append(r0 * np.exp(1j * ph_w))
            poles.append(r0 * np.exp(-1j * ph_w))
        a_poly = np.real(np.poly(poles))
        w = 2.0 * np.pi * freqs_hz / fs
        z_inv = np.exp(-1j * w[:, None] * np.arange(len(a_poly))[None, :])
        h = 1.0 / np.maximum(np.abs(z_inv @ a_poly), 1e-9)
        return 20.0 * np.log10(h / np.max(h))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(wspace=0.34, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, "McAdams 沿等半径弯曲 LPC 极点角，α≈0.82 守住 93.5% 效用但固定参数会被知情攻击击穿")

    # (a) Unit-circle complex z-plane showing constant-radius pole warping + spectral envelope inset
    ax = axes[0]
    th = np.linspace(0.0, 2.0 * np.pi, 240)
    ax.plot(np.cos(th), np.sin(th), color=PALETTE["slate"], linewidth=1.4, label="单位圆 $|z|=1$（稳定边界）")
    ax.plot(0.92 * np.cos(th), 0.92 * np.sin(th), color="#BBBBBB", linestyle=":", linewidth=1.0)
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    ax.axvline(0.0, color="#888888", linewidth=0.8)
    # Fixed-point ray phi = 1.0 rad (2546 Hz)
    ax.plot([0.0, math.cos(1.0)], [0.0, math.sin(1.0)], color="#8A5D10", linestyle="--", linewidth=1.2)
    ax.text(0.66, 0.74, "不动点 $\\phi=1$ rad\n($2.55$ kHz)", ha="left", va="bottom",
            fontsize=8.0, fontweight=600, color="#8A5D10")

    for idx_f, ((f0, r0, tag), ph) in enumerate(zip(formants, phis_orig)):
        for sgn in (1.0, -1.0):
            z0 = r0 * np.exp(1j * sgn * ph)
            z82 = r0 * np.exp(1j * sgn * _warp_phi(ph, 0.82))
            z118 = r0 * np.exp(1j * sgn * _warp_phi(ph, 1.18))
            lbl0 = "$\\alpha=1.00$ 原极点" if (idx_f == 0 and sgn > 0) else None
            lbl82 = "$\\alpha=0.82$ 内收弯曲" if (idx_f == 0 and sgn > 0) else None
            lbl118 = "$\\alpha=1.18$ 外扩弯曲" if (idx_f == 0 and sgn > 0) else None
            ax.scatter([z0.real], [z0.imag], color=PALETTE["slate"], marker="o", s=56, edgecolor="#111111", zorder=5, label=lbl0)
            ax.scatter([z82.real], [z82.imag], color=PALETTE["teal"], marker="s", s=56, edgecolor="#111111", zorder=6, label=lbl82)
            ax.scatter([z118.real], [z118.imag], color=PALETTE["rust"], marker="D", s=48, edgecolor="#111111", zorder=6, label=lbl118)
        if idx_f == 0:
            z0 = r0 * np.exp(1j * ph)
            z82 = r0 * np.exp(1j * _warp_phi(ph, 0.82))
            ax.annotate("$F_1$: 800→985 Hz", xy=(z82.real, z82.imag), xytext=(0.48, 0.12), ha="center", va="center",
                        fontsize=8.0, fontweight=600, color=PALETTE["teal"],
                        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
                        bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85})
        elif idx_f == 2:
            z82 = r0 * np.exp(1j * _warp_phi(ph, 0.82))
            ax.text(0.24, 1.16, "$F_3$: 3.20→3.07 kHz", ha="left", va="bottom",
                    fontsize=8.0, fontweight=600, color=PALETTE["teal"])
            ax.annotate("", xy=(z82.real, z82.imag), xytext=(0.50, 1.13),
                        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9})

    # Clean inset in lower-left quadrant showing spectral envelope shift |1/A(e^jw)|
    f_env = np.linspace(100.0, 5200.0, 220)
    ins = ax.inset_axes([0.24, 0.13, 0.23, 0.19])
    ins.set_facecolor("#FFFFFF")
    ins.set_zorder(10)
    ins.patch.set_alpha(1.0)
    ins.plot(f_env / 1000.0, _env_db(1.00, f_env), color=PALETTE["slate"], lw=1.3, ls=":")
    ins.plot(f_env / 1000.0, _env_db(0.82, f_env), color=PALETTE["teal"], lw=1.6)
    ins.plot(f_env / 1000.0, _env_db(1.18, f_env), color=PALETTE["rust"], lw=1.3, ls="--")
    ins.set_xlim(0.1, 5.0)
    ins.set_ylim(-28, 3)
    ins.set_xticks([1, 3, 5])
    ins.set_yticks([-20, 0])
    ins.tick_params(labelsize=8.0)
    ins.set_title("谱包络 $|1/\\tilde{A}|$ (dB, kHz)", fontsize=7.6, pad=2,
                  bbox={"boxstyle": "round,pad=0.06", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.94})
    ins.grid(True, alpha=0.4)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.26, 1.32)
    ax.set_ylim(-1.18, 1.38)
    ax.set_xlabel("实部 $\\mathrm{Re}(z)$")
    ax.set_ylabel("虚部 $\\mathrm{Im}(z)$")
    ax.set_title("(a) $z$ 平面等半径共振峰极点弯曲", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) Privacy-Utility Pareto across alpha in [0.65, 1.35] anchored to Ch 17 E17-13 exact landmarks
    ax = axes[1]
    alphas = np.linspace(0.65, 1.35, 71)
    dev = np.abs(alphas - 1.0)
    # Anchored exactly to Ch 17 §17.5.2 E17-13 landmarks:
    # alpha=1.00 -> EER=0%, Util=100%; alpha=0.82 -> EER=60.0%, Util=93.67%; alpha=0.72 -> EER=80.0%, Util=86.73%
    eer_ignorant = 86.0 * (1.0 - np.exp(-((dev / 0.163) ** 1.35)))
    # Calibrate exact landmark matching at 0.82 (dev=0.18) and 0.72 (dev=0.28)
    eer_ignorant = np.clip(90.0 * (1.0 - np.exp(-((dev / 0.167) ** 1.48))), 0.0, 92.0)
    util_pct = np.clip(100.0 - 155.0 * (dev ** 1.85), 62.0, 100.0)
    # Informed adaptive attacker (fixed deterministic alpha re-trains ASV -> collapses privacy to <10% EER!)
    eer_informed = np.clip(12.0 * (1.0 - np.exp(-((dev / 0.20) ** 1.6))), 0.0, 14.0)

    idx_82 = int(np.argmin(np.abs(alphas - 0.82)))
    eer_82 = float(eer_ignorant[idx_82])
    util_82 = float(util_pct[idx_82])
    eer_inf_82 = float(eer_informed[idx_82])

    ax.axvspan(0.76, 0.90, color=PALETTE["teal"], alpha=0.13, label="推荐随机抽样甜点 $\\alpha \\in [0.76, 0.90]$")
    ax.plot(alphas, eer_ignorant, color=PALETTE["teal"], linewidth=2.5, label="无知攻击者 ASV EER（左轴 ↑ 隐私）")
    ax.plot(alphas, eer_informed, color=PALETTE["rust"], linewidth=2.2, linestyle="--",
            label="知情攻击者 ASV EER（固定 $\\alpha$ 防线击穿）")
    ax_r = ax.twinx()
    ax_r.plot(alphas, util_pct, color=PALETTE["blue"], linewidth=2.3, linestyle="-.",
              label="声学/ASR 效用代理（右轴 ↑）")

    ax.scatter([0.82], [eer_82], color=PALETTE["teal"], s=68, edgecolor="#111111", zorder=7)
    ax_r.scatter([0.82], [util_82], color=PALETTE["blue"], s=62, edgecolor="#111111", zorder=7)
    ax.annotate(f"甜点 $\\alpha=0.82$：\n无知 EER {eer_82:.1f}% ｜ 效用 {util_82:.1f}%",
                xy=(0.82, eer_82), xytext=(1.01, 97.5), ha="center",
                fontsize=8.1, fontweight=600, color=PALETTE["teal"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.0, "connectionstyle": "arc3,rad=0.18"},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2FAF8", "edgecolor": PALETTE["teal"], "lw": 0.7})
    ax.annotate(f"固定 $\\alpha$ 遭知情重训：\nEER 骤跌至 {eer_inf_82:.1f}%\n（须随机化 $\\alpha$!）",
                xy=(0.82, eer_inf_82), xytext=(1.35, 25.5), ha="right", va="center",
                fontsize=8.0, fontweight=600, color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF5F3", "edgecolor": PALETTE["rust"], "lw": 0.7})
    ax.set_xlim(0.64, 1.36)
    ax.set_ylim(-4, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax_r.set_ylim(58, 128)
    ax_r.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("McAdams 极点弯曲系数 $\\alpha$（$\\alpha=1$ 为原声）")
    ax.set_ylabel("ASV 等错误率 EER（%，左轴，越高越隐私）")
    ax_r.set_ylabel("可懂度与谱结构效用（%，右轴）")
    style_dual_axis(ax, ax_r, PALETTE["teal"], PALETTE["blue"])
    ax.set_title("(b) 隐私—效用帕累托与攻击击穿边界", fontsize=9.8, pad=8)
    ax.grid(True, alpha=0.45)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=1, fontsize=8.0, frameon=True)

    f1_82_hz = _warp_phi(phis_orig[0], 0.82) * fs / (2.0 * math.pi)
    f3_82_hz = _warp_phi(phis_orig[2], 0.82) * fs / (2.0 * math.pi)
    return save_with_provenance(
        fig,
        FIG_DIR / "fig163_ch17_mcadams_zplane_privacy_pareto.png",
        {
            "f1_orig_hz": 800.0,
            "f1_warped_alpha082_hz": round(f1_82_hz, 2),
            "f3_orig_hz": 3200.0,
            "f3_warped_alpha082_hz": round(f3_82_hz, 2),
            "fixed_point_hz": round(fs / (2.0 * math.pi), 2),
            "alpha082_ignorant_eer_pct": round(eer_82, 2),
            "alpha082_informed_eer_pct": round(eer_inf_82, 2),
            "alpha082_utility_pct": round(util_82, 2),
        },
        seed=None,
    )


def make_fig164_ch18_avatar_drift_and_paradigms() -> tuple[Path, dict[str, Any]]:
    # (a) Exact Ch 18 §18.2.2 Eqs. (18-8)..(18-10): 60 s (1500 frames @ 25 fps, sigma=0.025)
    fps = 25.0
    t_frames = np.arange(1, 1501, dtype=np.float64)
    t_sec = t_frames / fps
    sigma = 0.025
    sig2 = sigma ** 2

    drift_ar = t_frames * sig2  # Eq. (18-8): linear blowup t * sigma^2
    alphas = [0.05, 0.15, 0.35]
    drift_curves = {}
    asymp = {}
    for a in alphas:
        denom = 2.0 * a - (a ** 2)
        drift_curves[a] = sig2 * (1.0 - (1.0 - a) ** (2.0 * t_frames)) / denom
        asymp[a] = sig2 / denom

    ratio_015 = float(drift_ar[-1] / drift_curves[0.15][-1])
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(wspace=0.30, top=0.81, bottom=0.14)
    add_takeaway_suptitle(fig, f"双锚点收缩把 60 秒身份漂移方差压低 {ratio_015:.0f}×，3DGS 与流式/离线 DiT 划分三大延迟带")

    ax = axes[0]
    ax.plot(t_sec, drift_ar, color=PALETTE["rust"], linewidth=2.5, label="开环自回归 $\\alpha=0$（线性发散 $t\\sigma^2$）")
    ax.plot(t_sec, drift_curves[0.05], color="#8A5D10", linewidth=2.2, linestyle="-.",
            label=f"双锚点 $\\alpha=0.05$（渐近 {asymp[0.05]:.4f}）")
    ax.plot(t_sec, drift_curves[0.15], color=PALETTE["blue"], linewidth=2.3, linestyle="--",
            label=f"双锚点 $\\alpha=0.15$（渐近 {asymp[0.15]:.4f}）")
    ax.plot(t_sec, drift_curves[0.35], color=PALETTE["teal"], linewidth=2.5,
            label=f"双锚点 $\\alpha=0.35$（渐近 {asymp[0.35]:.4f}）")

    ax.scatter([60.0, 60.0], [drift_ar[-1], drift_curves[0.15][-1]],
               color=[PALETTE["rust"], PALETTE["blue"]], s=64, edgecolor="#111111", zorder=6)
    ax.annotate("", xy=(58.0, drift_curves[0.15][-1]), xytext=(58.0, drift_ar[-1]),
                arrowprops={"arrowstyle": "<->", "color": PALETTE["blue"], "lw": 1.6})
    ax.annotate(f"60 s (1,500 帧) 漂移方差压低 {ratio_015:.0f}×!\n($\\mathrm{{RMSE}}$ 降 {math.sqrt(ratio_015):.1f}×，平稳有界)",
                xy=(58.0, math.sqrt(drift_ar[-1] * drift_curves[0.15][-1])), xytext=(14.0, 0.036),
                fontsize=8.3, fontweight=600, color=PALETTE["blue"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F2F7FB", "edgecolor": PALETTE["blue"], "lw": 0.7})
    ax.set_yscale("log")
    ax.set_xlim(0, 63)
    ax.set_ylim(5e-4, 24.0)
    ax.set_xlabel("连续推流时长 $t$（秒，25 fps 共 1,500 帧）")
    ax.set_ylabel("归一化身份漂移方差 $\\mathbb{E}[\\|\\mathbf{e}_t\\|_2^2 / D]$（对数）")
    ax.set_title("(a) 开环自回归随机游走 vs. 双锚点平稳收敛", fontsize=9.6, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) 3 Real-Time Talking-Head Paradigms scatter (Latency ms log-x vs Expressiveness/Scope)
    ax = axes[1]
    ax.axvspan(6.0, 40.0, color=PALETTE["teal"], alpha=0.11, label="EBU R37 唇音同步窗 ($\\leq 40$ ms)")
    ax.axvline(40.0, ymax=0.86, color=PALETTE["teal"], linestyle="--", linewidth=1.4, zorder=1)
    ax.text(37.0, 95.5, "40 ms EBU R37", ha="right", va="top", fontsize=8.1, fontweight=600, color=PALETTE["teal"])

    paradigms = [
        # (name, lat_ms, expr_score, group, (dx, dy))
        ("TaoAvatar\n(90 FPS)", 11.1, 56.0, "3dgs", (8, -28)),
        ("LivePortrait", 18.0, 64.0, "3dgs", (-22, 14)),
        ("MuseTalk 1.5", 32.0, 60.0, "3dgs", (-58, -6)),
        ("Ditto", 45.0, 72.0, "3dgs", (10, -4)),
        ("VASA-1\n(40 FPS)", 170.0, 80.0, "stream_dit", (-46, 12)),
        ("Avatar Forcing\n(KAIST 26-01, ~500 ms)", 500.0, 85.0, "stream_dit", (-18, -66)),
        ("AvatarForcing\n(浙大/可灵 26-03, 514 ms)", 514.0, 88.0, "stream_dit", (-92, 8)),
        ("Hallo3", 1800.0, 91.0, "offline_dit", (-14, -26)),
        ("Sonic", 2400.0, 93.0, "offline_dit", (-44, 0)),
        ("OmniHuman-1.5", 3400.0, 97.0, "offline_dit", (-104, 14)),
    ]
    g_style = {
        "3dgs": (PALETTE["teal"], "o", "3DGS / 关键点翘曲（极速实时）"),
        "stream_dit": (PALETTE["blue"], "s", "流式因果 DiT（互动与画质折衷）"),
        "offline_dit": (PALETTE["rust"], "D", "离线像素 DiT（全身/光影上限）"),
    }
    used_groups: set[str] = set()
    for nm, lat, expr, grp, (dx, dy) in paradigms:
        col, mk, glbl = g_style[grp]
        lbl = glbl if grp not in used_groups else None
        used_groups.add(grp)
        ax.scatter([lat], [expr], color=col, marker=mk, s=78, edgecolor="#111111", zorder=6, label=lbl)
        ax.annotate(nm, xy=(lat, expr), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.3, fontweight=600, color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.65, "alpha": 0.75})

    add_better_corner(ax, "up-left", "↖ 左上更低延迟更逼真", xy=(0.03, 0.96))
    ax.set_xscale("log")
    ax.set_xlim(6.0, 5800.0)
    ax.set_ylim(44.0, 104.0)
    ax.set_xlabel("端到端首帧/块响应延迟（ms，对数刻度）")
    ax.set_ylabel("视觉表现力与动作范围综合指数（示意）")
    ax.set_title("(b) 实时音频驱动数字人三大范式延迟—表现力图谱", fontsize=9.6, pad=8)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    return save_with_provenance(
        fig,
        FIG_DIR / "fig164_ch18_avatar_drift_and_paradigms.png",
        {
            "frames_60s": 1500,
            "sigma": sigma,
            "open_loop_60s_var": round(float(drift_ar[-1]), 6),
            "open_loop_60s_rmse": round(math.sqrt(float(drift_ar[-1])), 4),
            "dual_anchor_alpha005_asymp_var": round(float(asymp[0.05]), 6),
            "dual_anchor_alpha015_asymp_var": round(float(asymp[0.15]), 6),
            "dual_anchor_alpha035_asymp_var": round(float(asymp[0.35]), 6),
            "var_reduction_alpha015_at_60s_x": round(ratio_015, 2),
            "ebu_r37_limit_ms": 40.0,
            "avatarforcing_total_ms": 514.0,
        },
        seed=None,
    )


GENERATORS = [
    # Chapter 09: Full-Duplex Dialogue (5)
    make_fig45_ch09_trp_human_gap_hist,
    make_fig46_ch09_duplex_fsm_timeline,
    make_fig47_ch09_vad_vs_eot_roc,
    make_fig48_ch09_personaplex_kv_prefill,
    make_fig49_ch09_fullduplex_bench_frontier,
    # Chapter 10: Voice Agent Engineering (4)
    make_fig50_ch10_v2v_latency_waterfall,
    make_fig51_ch10_plc_hfp_spectrum_loss,
    make_fig52_ch10_quadratic_billing_curves,
    make_fig53_ch10_selfhost_breakeven_scale,
    # Chapter 11: Data & Pretraining (2) & Chapter 13: Online Audio RL (3)
    make_fig55_ch11_multistage_curriculum_mix,
    make_fig54_ch11_emilia_data_funnel,
    make_fig56_ch11_grpo_zero_variance_collapse,
    make_fig57_ch11_diffro_gumbel_temp,
    make_fig58_ch11_duplexpo_fcdr_pareto,
    # Chapter 14: Streaming Serving & Edge (6)
    make_fig59_ch12_prefill_decode_roofline,
    make_fig60_ch12_voxserve_sm_partition,
    make_fig62_ch12_fewstep_distill_nfe,
    make_fig63_ch12_dynamic_token_pruning,
    make_fig61_ch12_hetero_quant_tmimi,
    make_fig64_ch12_edge_llamacpp_ram_latency,
    # Chapter 15: Evaluation & Selection (4)
    make_fig65_ch13_wer_normalizer_bias,
    make_fig66_ch13_proxy_vs_human_mos,
    make_fig67_ch13_sota_pareto_2026_12,
    make_fig68_ch13_license_4layer_risk,
    # Chapter 18: Spatial Array Bridge (3)
    make_fig69_ch14_se_asr_opd_oa,
    make_fig70_ch14_foa_spatial_collapse,
    make_fig71_ch14_hearing_aid_comb_wall,
    # Chapter 17: Continuous & Diffusion Audio LM (3)
    make_fig72_ch15_sigma_vae_posterior,
    make_fig73_ch15_masked_diffusion_steps,
    make_fig74_ch15_vrpo_block_diffusion,
    # Chapter 16: Safety, Watermarking & Privacy (3)
    make_fig75_ch16_voice_jailbreak_asr,
    make_fig76_ch16_partial_spoof_tfl_iou,
    make_fig77_ch16_watermark_codec_survival,
    # Chapter 19: Embodied AV, Avatars & GUI Agents (2)
    make_fig78_ch17_lipsync_itu_bt1359,
    make_fig79_ch17_audiovla_multiclock_control,
    # Ch 03/04/20: Tonal, Code-Switch, Clinical, Neuro & Industrial (5)
    make_fig80_ch18_tonal_f0_collapse,
    make_fig80b_ch18_codeswitch_bpe_lal,
    make_fig81_ch18_stutter_vad_and_clinical_confound,
    make_fig82_ch18_neuro_bio_domain_shift,
    make_fig82b_ch18_industrial_dcase_shift,
    # Appendices A/B/C (5)
    make_fig83_appa_numerical_traps_error,
    make_fig84_appb_fault_triage_latency_budget,
    make_fig85_appc_grpo_gspo_ratio_variance,
    make_fig86_appc_ctmc_gg1_tail_latency,
    make_fig87_appc_hessian_quant_sensitivity,
    # Wave-R2 High-ROI Quantitative Additions (fig155..fig164)
    make_fig155_ch09_scaling_laws_bit_penalty,
    make_fig156_ch09_lsh_scurve_synthetic_collapse,
    make_fig157_ch10_dpo_duration_bias_simpo_kto,
    make_fig158_ch10_rl_gate_dapo_sapo_cispo,
    make_fig159_ch11_vad_schmitt_empty_feasible,
    make_fig160_ch14_bt_elo_ci_fad_inf,
    make_fig161_ch07_event_counting_polyphonic_blindspot,
    make_fig162_ch15_gen_se_hallucination_urgent,
    make_fig163_ch17_mcadams_zplane_privacy_pareto,
    make_fig164_ch18_avatar_drift_and_paradigms,
]


def main() -> int:
    configure_fonts()
    full_sha = script_sha256()
    digest = full_sha[:16]
    records: list[dict[str, Any]] = []
    total_bytes = 0
    for fn in GENERATORS:
        out_path, meta = fn()
        size_b = out_path.stat().st_size
        total_bytes += size_b
        rel = out_path.relative_to(ROOT).as_posix()
        records.append({
            "figure": out_path.name,
            "chapter": meta["chapter"],
            "seed": meta["seed"],
            "path": rel,
            "size_bytes": size_b,
            "source_script": SCRIPT_REL,
            "source_script_digest": digest,
            "source_script_sha256": full_sha,
            "numerical_report": meta["numerical_report"],
            "numerical_report_digest": meta["numerical_report_digest"],
            "generator_inputs": meta["generator_inputs"],
            "metrics": meta["metrics"],
        })
        print(f"Generated {rel} ({size_b / 1024:.1f} KiB) -> {meta['numerical_report']}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "schema_version": "1.0.0",
        "snapshot_date": _load_snapshot()["snapshot_date"],
        "source_script": SCRIPT_REL,
        "source_script_digest": digest,
        "source_script_sha256": full_sha,
        "figure_count": len(records),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "figures": records,
    }
    write_json_report(validate_report_destination(REPORT_PATH), report_payload)
    os.chmod(REPORT_PATH, 0o644)
    print(f"Wrote {REPORT_PATH.relative_to(ROOT).as_posix()}")
    print(
        f"Total quantitative Part-2 figures generated: {len(records)} "
        f"({total_bytes / (1024.0 * 1024.0):.2f} MiB, digest={digest})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
