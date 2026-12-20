"""Chapter 6 student micro-lab registry (`STUDENT_TASKS`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import stubs as _stubs
from codes.chapters.ch06.core.tts_align_prosody import (
    ar_tts_entropy_and_loop_detector,
    repetition_aware_sampling_logits,
)
from codes.chapters.ch06.core.tts_flow_g2p import (
    integrate_ode_trajectory,
    marginal_gmm_ot_velocity,
    sway_sampling_grid,
)

try:
    from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
except ImportError:
    StudentTodoError = _stubs.StudentTodoError  # type: ignore[assignment,misc]

    @dataclass(frozen=True)
    class ParamSpec:  # type: ignore[no-redef]
        name: str
        kind: str
        default: Any
        min_val: Any = None
        max_val: Any = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:  # type: ignore[no-redef]
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., dict[str, Any]]
        ref_param_fn: Callable[..., dict[str, Any]] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _make_peaked_row(vocab: int, top_idx: int, top_prob: float) -> np.ndarray:
    row = np.full(vocab, (1.0 - top_prob) / (vocab - 1), dtype=np.float64)
    row[top_idx] = top_prob
    return row


def _ch06_x0_batch() -> np.ndarray:
    rng = np.random.default_rng(202606)
    return rng.normal(0.0, 0.85, size=(32, 2))


def _format_e06_01(det: dict[str, Any], det16: dict[str, Any], *, peaks16: list[float]) -> dict[str, Any]:
    ln2 = math.log(2.0)
    values = np.asarray(det16["entropies_nats"], dtype=np.float64)[[0, 4, 8]]
    paper = {
        "vocab": 16,
        "peak_probs": [peaks16[t] for t in (0, 4, 8)],
        "nats": np.round(values, 4).tolist(),
        "bits": np.round(values / ln2, 4).tolist(),
        "spike_steps": det16["entropy_spike_steps"],
        "loop_steps": det16["high_confidence_loop_steps"],
    }
    ent = np.asarray(det["entropies_nats"], dtype=np.float64)
    h_healthy_bits = float(ent[0]) / ln2
    h_uniform_bits = float(ent[4]) / ln2
    h_loop_bits = float(ent[8]) / ln2
    raw_logits = np.array([1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0], dtype=np.float64)
    rep_fix = repetition_aware_sampling_logits(
        raw_logits, recent_tokens=[3, 1, 1], penalty_strength=1.5, max_consecutive_same=2
    )
    return {
        "worked_example": paper,
        "max_entropy_nats": round(float(det["max_entropy_nats"]), 4),
        "max_entropy_bits": round(h_uniform_bits, 4),
        "healthy_step0_h": round(float(ent[0]), 4),
        "healthy_step0_bits": round(h_healthy_bits, 4),
        "spike_step4_h": round(float(ent[4]), 4),
        "loop_step8_h": round(float(ent[8]), 4),
        "loop_step8_bits": round(h_loop_bits, 4),
        "loop_below_half_bit_trigger": bool(h_loop_bits < 0.5),
        "spike_steps": list(det["entropy_spike_steps"]),
        "loop_steps": list(det["high_confidence_loop_steps"]),
        "rep_tok1_prob_before": round(float(rep_fix["probs_before"][1]), 4),
        "rep_tok1_prob_after": round(float(rep_fix["probs_after"][1]), 6),
        "hard_masked_token": rep_fix["hard_masked_token"],
    }


def _build_e06_01_inputs(loop_peak_prob: float) -> tuple[np.ndarray, list[int], np.ndarray, list[float]]:
    vocab = 32
    probs_seq = np.zeros((12, vocab), dtype=np.float64)
    tokens_seq = [1, 2, 3, 4, 9, 5, 6, 5, 6, 5, 6, 5]
    for t in range(4):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], 0.55)
    probs_seq[4] = np.full(vocab, 1.0 / vocab, dtype=np.float64)
    for t in range(5, 12):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], loop_peak_prob)
    peaks16 = [0.72] * 4 + [0.14] + [0.96] * 7
    probs16 = np.stack([_make_peaked_row(16, tok, p) for tok, p in zip(tokens_seq, peaks16)])
    return probs_seq, tokens_seq, probs16, peaks16


def _run_e06_01_student(*, loop_peak_prob: float = 0.97) -> dict[str, Any]:
    probs_seq, tokens_seq, probs16, peaks16 = _build_e06_01_inputs(loop_peak_prob)
    det = _stubs.todo_e06_01_entropy_loop_guard(probs_seq, tokens_seq, ngram_n=2, ngram_window=8)
    det16 = _stubs.todo_e06_01_entropy_loop_guard(probs16, tokens_seq, ngram_n=2, ngram_window=8)
    return _format_e06_01(det, det16, peaks16=peaks16)


def _ref_e06_01(*, loop_peak_prob: float = 0.97) -> dict[str, Any]:
    probs_seq, tokens_seq, probs16, peaks16 = _build_e06_01_inputs(loop_peak_prob)
    det = ar_tts_entropy_and_loop_detector(probs_seq, tokens_seq, ngram_n=2, ngram_window=8)
    det16 = ar_tts_entropy_and_loop_detector(probs16, tokens_seq, ngram_n=2, ngram_window=8)
    return _format_e06_01(det, det16, peaks16=peaks16)


def _format_e06_07(grid_u8: np.ndarray, grid_s8: np.ndarray) -> dict[str, Any]:
    x0_batch = _ch06_x0_batch()
    early_frac_u8 = float(np.mean(grid_u8[1:-1] < 0.30))
    early_frac_s8 = float(np.mean(grid_s8[1:-1] < 0.30))
    wide_modes = np.array([[3.2, -2.4], [-3.0, 2.8], [-2.6, -2.8], [2.8, 2.6]], dtype=np.float64)
    vel_wide = lambda x, tau: marginal_gmm_ot_velocity(x, tau, wide_modes, target_std=0.45)
    ref_batch = integrate_ode_trajectory(vel_wide, x0_batch, np.linspace(0.0, 1.0, 513), method="midpoint")["endpoint"]
    u8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_u8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    s8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_s8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    return {
        "uniform_step1_tau": round(float(grid_u8[1]), 5),
        "sway_step1_tau": round(float(grid_s8[1]), 5),
        "early_points_frac_uniform": round(early_frac_u8, 4),
        "early_points_frac_sway": round(early_frac_s8, 4),
        "mean_err_uniform_n8": round(u8_err, 5),
        "mean_err_sway_n8": round(s8_err, 5),
        "sway_err_reduction_pct": round((1.0 - s8_err / u8_err) * 100.0, 2),
    }


def _run_e06_07_student(*, sway_coef: float = -1.0) -> dict[str, Any]:
    grid_u8 = np.asarray(_stubs.todo_e06_07_sway_grid(8, sway_coef=0.0), dtype=np.float64)
    grid_s8 = np.asarray(_stubs.todo_e06_07_sway_grid(8, sway_coef=sway_coef), dtype=np.float64)
    return _format_e06_07(grid_u8, grid_s8)


def _ref_e06_07(*, sway_coef: float = -1.0) -> dict[str, Any]:
    grid_u8 = sway_sampling_grid(8, sway_coef=0.0)
    grid_s8 = sway_sampling_grid(8, sway_coef=sway_coef)
    return _format_e06_07(grid_u8, grid_s8)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E06-01": StudentTaskSpec(
        id="E06-01",
        stub_file="codes/chapters/ch06/student/stubs.py",
        todo_fn_name="todo_e06_01_entropy_loop_guard",
        fn=_run_e06_01_student,
        ref_param_fn=_ref_e06_01,
        params=(
            ParamSpec(
                name="loop_peak_prob",
                kind="float",
                default=0.97,
                min_val=0.70,
                max_val=0.999,
                desc_zh="复读阶段主 token 峰值概率",
                desc_en="Top-token peak probability during the autoregressive loop segment.",
            ),
        ),
        goal_zh="实现自回归 TTS 步级香农熵监控、熵峰告警与低熵 n-gram 循环检测。",
        goal_en="Implement AR TTS stepwise Shannon entropy tracking, spike alerts, and low-entropy n-gram loop detection.",
        hint_zh="结合 log(V) 熵峰阈值与滑窗内 n-gram 重复标记高置信复读步。",
        hint_en="Combine near-uniform entropy spike thresholds with sliding-window n-gram repetition for loop flags.",
    ),
    "E06-07": StudentTaskSpec(
        id="E06-07",
        stub_file="codes/chapters/ch06/student/stubs.py",
        todo_fn_name="todo_e06_07_sway_grid",
        fn=_run_e06_07_student,
        ref_param_fn=_ref_e06_07,
        params=(
            ParamSpec(
                name="sway_coef",
                kind="float",
                default=-1.0,
                min_val=-1.0,
                max_val=1.0,
                desc_zh="F5-TTS Sway Sampling 摇摆系数 s",
                desc_en="F5-TTS Sway Sampling warp coefficient s.",
            ),
        ),
        goal_zh="实现 F5-TTS Sway Sampling 流时间网格映射并验证低 NFE 误差降幅。",
        goal_en="Implement F5-TTS Sway Sampling flow-time grid warping and verify low-NFE Euler error reduction.",
        hint_zh="使用 u + s * (cos((pi / 2) * u) - 1 + u) 并在 s < 0 时加密 tau 接近 0 的步点。",
        hint_en="Apply u + s * (cos((pi / 2) * u) - 1 + u) to concentrate steps near tau=0 when s < 0.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
