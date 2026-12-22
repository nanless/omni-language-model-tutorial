"""Chapter 19 student micro-lab registry (E19-01, E19-10)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import stubs

try:
    from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
except ImportError:
    StudentTodoError = stubs.StudentTodoError

    @dataclass(frozen=True)
    class ParamSpec:
        name: str
        kind: str
        default: Any
        min_val: float | None = None
        max_val: float | None = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., Any]
        ref_param_fn: Callable[..., Any] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _assemble_e19_01(prob_fn: Callable[..., float], *, hangover_ms: float = 600.0) -> dict[str, Any]:
    from codes.chapters.ch19.core.clinical_stutter_respiratory import stuttering_vad_cutoff_simulator

    rng4 = np.random.default_rng(1804)
    n_stut = 200
    blocks_ms = rng4.lognormal(mean=6.75, sigma=0.45, size=n_stut)
    p_cont = rng4.uniform(0.68, 0.96, size=n_stut)
    s_disf = rng4.uniform(0.55, 0.95, size=n_stut)
    vad_res = stuttering_vad_cutoff_simulator(
        blocks_ms, p_cont, s_disf,
        default_hangover_ms=hangover_ms, adaptive_base_ms=hangover_ms, adaptive_max_extra_ms=1400.0,
    )
    theory_p_cut_600 = float(prob_fn(hangover_ms, mu_log=6.75, sigma_log=0.45))
    theory_p_cut_1500 = float(prob_fn(1500.0, mu_log=6.75, sigma_log=0.45))
    theory_p_cut_1800 = float(prob_fn(1800.0, mu_log=6.75, sigma_log=0.45))
    return {
        "theory_cutoff_prob_600ms": round(theory_p_cut_600, 4),
        "theory_cutoff_prob_1500ms": round(theory_p_cut_1500, 6),
        "fixed_1500ms_cutoff_rate": float(np.mean(blocks_ms > 1500.0)),
        "mean_adaptive_hangover_ms": round(float(vad_res["mean_adaptive_hangover_ms"]), 2),
        "theory_cutoff_prob_1800ms": round(theory_p_cut_1800, 4),
        "default_600ms_cutoff_rate": round(float(vad_res["default_cutoff_rate"]), 4),
        "adaptive_cutoff_rate": round(float(vad_res["adaptive_cutoff_rate"]), 4),
        "rescued_fraction": round(float(vad_res["rescued_fraction_of_cutoffs"]), 4),
        "fluent_turn_end_hangover_ms": round(float(vad_res["fluent_turn_end_hangover_ms"]), 1),
    }


def _run_e19_01_student(*, hangover_ms: float = 600.0) -> dict[str, Any]:
    return _assemble_e19_01(stubs.todo_e19_01_analytical_vad_cutoff_prob, hangover_ms=hangover_ms)


def _run_e19_01_ref(*, hangover_ms: float = 600.0) -> dict[str, Any]:
    from codes.chapters.ch19.core.clinical_stutter_respiratory import analytical_vad_cutoff_prob

    return _assemble_e19_01(analytical_vad_cutoff_prob, hangover_ms=hangover_ms)


def _assemble_e19_10(
    bpfo_fn: Callable[..., float],
    *,
    shaft_hz: float = 30.0,
    contact_angle_deg: float = 0.0,
) -> dict[str, Any]:
    from codes.chapters.ch19.core.neuro_bio_industrial import (
        envelope_spectrum_bpfo_probe,
        synthesize_bearing_signal,
    )
    from codes.chapters.ch19.examples.generate_ch19_audio import N_SAMPLES, SAMPLE_RATE

    bpfo = float(
        bpfo_fn(
            n_balls=9,
            shaft_hz=shaft_hz,
            ball_diam_mm=8.2,
            pitch_diam_mm=40.0,
            contact_angle_deg=contact_angle_deg,
        )
    )
    sig_h = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=shaft_hz, bpfo_hz=bpfo, fault_severity=0.0, seed=1813)
    sig_f = synthesize_bearing_signal(N_SAMPLES, SAMPLE_RATE, shaft_hz=shaft_hz, bpfo_hz=bpfo, fault_severity=0.72, seed=1813)
    pr_h = envelope_spectrum_bpfo_probe(sig_h, SAMPLE_RATE, bpfo)
    pr_f = envelope_spectrum_bpfo_probe(sig_f, SAMPLE_RATE, bpfo)
    return {
        "analytic_bpfo_hz": round(bpfo, 3),
        "detected_fault_bpfo_hz": round(pr_f["detected_bpfo_hz"], 3),
        "healthy_bpfo_1x_snr_db": round(pr_h["bpfo_1x_snr_db"], 2),
        "fault_bpfo_1x_snr_db": round(pr_f["bpfo_1x_snr_db"], 2),
        "fault_bpfo_2x_snr_db": round(pr_f["bpfo_2x_snr_db"], 2),
        "healthy_kurtosis": round(pr_h["waveform_excess_kurtosis"], 3),
        "fault_kurtosis": round(pr_f["waveform_excess_kurtosis"], 3),
    }


def _run_e19_10_student(*, shaft_hz: float = 30.0, contact_angle_deg: float = 0.0) -> dict[str, Any]:
    return _assemble_e19_10(
        stubs.todo_e19_10_bearing_bpfo_hz,
        shaft_hz=shaft_hz,
        contact_angle_deg=contact_angle_deg,
    )


def _run_e19_10_ref(*, shaft_hz: float = 30.0, contact_angle_deg: float = 0.0) -> dict[str, Any]:
    from codes.chapters.ch19.core.neuro_bio_industrial import bearing_bpfo_hz

    return _assemble_e19_10(
        bearing_bpfo_hz,
        shaft_hz=shaft_hz,
        contact_angle_deg=contact_angle_deg,
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E20-01": StudentTaskSpec(
        id="E20-01",
        stub_file="codes/chapters/ch19/student/stubs.py",
        todo_fn_name="todo_e19_01_analytical_vad_cutoff_prob",
        fn=_run_e19_01_student,
        ref_param_fn=_run_e19_01_ref,
        params=(
            ParamSpec(
                name="hangover_ms",
                kind="float",
                default=600.0,
                min_val=50.0,
                max_val=5000.0,
                desc_zh="VAD 静默挂起等待时间（毫秒）",
                desc_en="VAD silence hangover duration in milliseconds.",
            ),
        ),
        goal_zh="计算口吃静默阻塞时长分布下默认 VAD 误截概率的解析尾概率。",
        goal_en="Compute the analytical log-normal tail probability of premature VAD cutoff during stuttering silent blocks.",
        hint_zh="使用互补误差函数 math.erfc 精确求右尾概率，避免对小尾概率做 1 - cdf 的精度损失。",
        hint_en="Use math.erfc directly for the upper tail to preserve precision for small cutoff probabilities.",
        rtol=1e-4,
        atol=1e-4,
    ),
    "E20-10": StudentTaskSpec(
        id="E20-10",
        stub_file="codes/chapters/ch19/student/stubs.py",
        todo_fn_name="todo_e19_10_bearing_bpfo_hz",
        fn=_run_e19_10_student,
        ref_param_fn=_run_e19_10_ref,
        params=(
            ParamSpec(
                name="shaft_hz",
                kind="float",
                default=30.0,
                min_val=1.0,
                max_val=500.0,
                desc_zh="转轴基频（Hz）",
                desc_en="Shaft rotational frequency in Hz.",
            ),
            ParamSpec(
                name="contact_angle_deg",
                kind="float",
                default=0.0,
                min_val=0.0,
                max_val=45.0,
                desc_zh="滚动轴承接触角（度）",
                desc_en="Bearing contact angle in degrees.",
            ),
        ),
        goal_zh="实现滚动轴承外圈故障特征频率（BPFO）的几何运动学解析公式。",
        goal_en="Implement the analytical kinematic formula for rolling-bearing outer-race fault frequency (BPFO).",
        hint_zh="当接触角非零时，使用 cos(phi) 修正滚珠直径与节圆直径之比。",
        hint_en="Scale the ball-to-pitch diameter ratio by cos(phi) when contact_angle_deg is non-zero.",
        rtol=1e-4,
        atol=1e-4,
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError", "stubs"]
