"""Chapter 18 student micro-lab registry (E18-03, E18-10)."""
from __future__ import annotations

from dataclasses import dataclass
import math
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


def _assemble_e18_03(
    mc_fn: Callable[..., dict[str, Any]],
    *,
    duration_s: float = 3600.0,
    ppm_drift: float = 100.0,
) -> dict[str, Any]:
    from codes.chapters.ch18.core.multiclock_sync import causal_linear_clock_resample

    mc = mc_fn(
        duration_s=duration_s,
        clock_rates_hz={
            "audio_pcm": 16000.0, "audio_codec": 12.5, "lip_motion": 25.0,
            "render_3dgs": 90.0, "robot_vla": 50.0, "robot_servo": 1000.0,
        },
        clock_ppm_drift={"audio_pcm": 0.0, "lip_motion": ppm_drift, "render_3dgs": -50.0},
        reference_clock="audio_pcm",
    )
    lip = mc["clocks"]["lip_motion"]
    age = ((25 * np.arange(90 // math.gcd(25, 90))) % 90) * 1000.0 / (90 * 25)
    t_src = np.arange(0, 50, dtype=np.float64) / 25.0
    f_syll = 2.5
    src_mouth = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_src))
    t_dst = np.arange(0, 176, dtype=np.float64) / 90.0
    gt_dst = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_dst))
    res_zoh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_zoh")
    res_foh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_foh")
    res_lin = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="lookahead_linear")
    rmse_zoh = float(np.sqrt(np.mean((res_zoh["values"] - gt_dst) ** 2)))
    rmse_foh = float(np.sqrt(np.mean((res_foh["values"] - gt_dst) ** 2)))
    rmse_lin = float(np.sqrt(np.mean((res_lin["values"] - gt_dst) ** 2)))
    return {
        "ratio_3dgs_to_lip": round(mc["clocks"]["render_3dgs"]["rate_hz"] / mc["clocks"]["lip_motion"]["rate_hz"], 2),
        "lip_60min_100ppm_drift_ms": round(mc["clocks"]["lip_motion"]["cumulative_drift_ms"], 2),
        "lip_zoh_mean_stale_ms": round(lip["zoh_mean_staleness_ms"], 3),
        "lip_zoh_std_stale_ms": round(lip["zoh_std_staleness_ms"], 3),
        "grid_age_ms": {
            "mean": round(float(age.mean()), 3),
            "std": round(float(age.std()), 3),
            "rms": round(float(np.mean(age**2) ** 0.5), 3),
        },
        "lip_zoh_rms_stale_ms": round(mc["clocks"]["lip_motion"]["zoh_rms_staleness_ms"], 3),
        "zoh_rmse": round(rmse_zoh, 5),
        "foh_rmse": round(rmse_foh, 5),
        "linear_lookahead_rmse": round(rmse_lin, 5),
        "linear_lookahead_ms": res_lin["lookahead_ms"],
        "zoh_max_jump": round(res_zoh["max_step_jump"], 4),
        "linear_max_jump": round(res_lin["max_step_jump"], 4),
    }


def _run_e18_03_student(*, duration_s: float = 3600.0, ppm_drift: float = 100.0) -> dict[str, Any]:
    return _assemble_e18_03(
        stubs.todo_e18_03_multiclock_schedule_timeline,
        duration_s=duration_s,
        ppm_drift=ppm_drift,
    )


def _run_e18_03_ref(*, duration_s: float = 3600.0, ppm_drift: float = 100.0) -> dict[str, Any]:
    from codes.chapters.ch18.core.multiclock_sync import multiclock_schedule_timeline

    return _assemble_e18_03(
        multiclock_schedule_timeline,
        duration_s=duration_s,
        ppm_drift=ppm_drift,
    )


def _assemble_e18_10(
    vg_fn: Callable[..., dict[str, Any]],
    *,
    v0_mps: float = 0.35,
    a_brake_mps2: float = 2.5,
) -> dict[str, Any]:
    vg_local = vg_fn(
        v0_mps=v0_mps, a_brake_mps2=a_brake_mps2,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=0.0, t_action_chunk_residual_ms=0.0, safety_clearance_m=0.15,
    )
    vla_chunk_avg = vg_fn(
        v0_mps=v0_mps, a_brake_mps2=a_brake_mps2,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=320.0, t_action_chunk_residual_ms=500.0, safety_clearance_m=0.15,
    )
    vla_chunk_worst = vg_fn(
        v0_mps=v0_mps, a_brake_mps2=a_brake_mps2,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=320.0, t_action_chunk_residual_ms=1000.0, safety_clearance_m=0.15,
    )
    return {
        "local_t_react_ms": vg_local["t_react_ms"],
        "local_d_stop_cm": round(vg_local["d_stop_m"] * 100.0, 2),
        "local_safe": vg_local["safe"],
        "local_v_max_mps": round(vg_local["v_max_safe_mps"], 3),
        "chunk_avg_t_react_ms": vla_chunk_avg["t_react_ms"],
        "chunk_avg_d_stop_cm": round(vla_chunk_avg["d_stop_m"] * 100.0, 2),
        "chunk_avg_safe": vla_chunk_avg["safe"],
        "chunk_worst_d_stop_cm": round(vla_chunk_worst["d_stop_m"] * 100.0, 2),
        "chunk_worst_v_max_mps": round(vla_chunk_worst["v_max_safe_mps"], 3),
    }


def _run_e18_10_student(*, v0_mps: float = 0.35, a_brake_mps2: float = 2.5) -> dict[str, Any]:
    return _assemble_e18_10(
        stubs.todo_e18_10_voiceguard_brake_distance_budget,
        v0_mps=v0_mps,
        a_brake_mps2=a_brake_mps2,
    )


def _run_e18_10_ref(*, v0_mps: float = 0.35, a_brake_mps2: float = 2.5) -> dict[str, Any]:
    from codes.chapters.ch18.core.gui_and_audiovla import voiceguard_brake_distance_budget

    return _assemble_e18_10(
        voiceguard_brake_distance_budget,
        v0_mps=v0_mps,
        a_brake_mps2=a_brake_mps2,
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E19-03": StudentTaskSpec(
        id="E19-03",
        stub_file="codes/chapters/ch18/student/stubs.py",
        todo_fn_name="todo_e18_03_multiclock_schedule_timeline",
        fn=_run_e18_03_student,
        ref_param_fn=_run_e18_03_ref,
        params=(
            ParamSpec(
                name="duration_s",
                kind="float",
                default=3600.0,
                min_val=1.0,
                max_val=86400.0,
                desc_zh="连续运行总时长（秒）",
                desc_en="Continuous session duration in seconds.",
            ),
            ParamSpec(
                name="ppm_drift",
                kind="float",
                default=100.0,
                min_val=-500.0,
                max_val=500.0,
                desc_zh="口型时钟相对参考时钟的频偏（ppm）",
                desc_en="Relative oscillator frequency drift of the lip tracker clock in ppm.",
            ),
        ),
        goal_zh="计算异构多时钟系统的 ZOH 陈旧度统计与长时晶振累计漂移。",
        goal_en="Compute heterogeneous multi-clock ZOH staleness statistics and cumulative oscillator drift.",
        hint_zh="reference_clock 为 None 时取第一个键；ratio_to_reference = rate_hz / ref_rate_hz；单位换算 duration_s * rel_ppm * 1e-3 (ms)。",
        hint_en="Default reference_clock to the first key when None; ratio_to_reference = rate_hz / ref_rate_hz; unit check: duration_s * rel_ppm * 1e-6 s equals duration_s * rel_ppm * 1e-3 ms.",
        rtol=1e-4,
        atol=1e-4,
    ),
    "E19-10": StudentTaskSpec(
        id="E19-10",
        stub_file="codes/chapters/ch18/student/stubs.py",
        todo_fn_name="todo_e18_10_voiceguard_brake_distance_budget",
        fn=_run_e18_10_student,
        ref_param_fn=_run_e18_10_ref,
        params=(
            ParamSpec(
                name="v0_mps",
                kind="float",
                default=0.35,
                min_val=0.0,
                max_val=2.0,
                desc_zh="机械臂初始速度（m/s）",
                desc_en="Initial manipulator speed in meters per second.",
            ),
            ParamSpec(
                name="a_brake_mps2",
                kind="float",
                default=2.5,
                min_val=0.5,
                max_val=20.0,
                desc_zh="恒定减速度大小（m/s^2）",
                desc_en="Constant braking deceleration magnitude in m/s^2.",
            ),
        ),
        goal_zh="实现 VoiceGuard 本地急停运动学制动距离预算与最大安全速度求解。",
        goal_en="Implement the VoiceGuard local e-stop kinematic stopping-distance budget and max safe speed solver.",
        hint_zh="将总反应延迟换算为秒后再计算 d_react = v0 * t_react_s。",
        hint_en="Convert total reaction latency from milliseconds to seconds before computing d_react = v0 * t_react_s.",
        rtol=1e-4,
        atol=1e-4,
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError", "stubs"]
