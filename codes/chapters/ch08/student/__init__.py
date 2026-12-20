"""Chapter 8 student micro-lab registry (`STUDENT_TASKS`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import stubs as _stubs
from codes.chapters.ch08.core.flow_matching_dit import (
    compare_otcfm_vs_curved_vp_ode,
    dual_cfg_pareto_audit,
    dual_cfg_velocity,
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


def _format_e08_03(cmp: dict[str, Any], *, n_steps: int) -> dict[str, Any]:
    return {
        "ot_tortuosity": round(float(cmp["ot_metrics"]["tortuosity"]), 6),
        "ot_rf_curvature": round(float(cmp["ot_metrics"]["rf_curvature"]), 12),
        "curved_tortuosity": round(float(cmp["curved_metrics"]["tortuosity"]), 6),
        "curved_rf_curvature": round(float(cmp["curved_metrics"]["rf_curvature"]), 6),
        "ot_euler_1step_err": round(float(cmp["errors_by_steps"][1]["ot_euler_err"]), 12),
        "curved_euler_4step_err": round(float(cmp["errors_by_steps"][n_steps]["curved_euler_err"]), 6),
        "curved_midpoint_4step_err": round(float(cmp["errors_by_steps"][n_steps]["curved_midpoint_err"]), 6),
        "curved_midpoint_16step_err": round(float(cmp["errors_by_steps"][16]["curved_midpoint_err"]), 6),
    }


def _run_e08_03_student(*, n_steps: int = 4) -> dict[str, Any]:
    z0_path = np.array([1.0, 0.0, -0.8, 0.6], dtype=np.float64)
    z1_path = np.array([-0.5, 1.2, 0.9, -0.4], dtype=np.float64)
    step_counts = tuple(sorted({1, n_steps, 8, 16}))
    cmp = _stubs.todo_e08_03_otcfm_vs_vp(z0_path, z1_path, step_counts=step_counts)
    return _format_e08_03(cmp, n_steps=n_steps)


def _ref_e08_03(*, n_steps: int = 4) -> dict[str, Any]:
    z0_path = np.array([1.0, 0.0, -0.8, 0.6], dtype=np.float64)
    z1_path = np.array([-0.5, 1.2, 0.9, -0.4], dtype=np.float64)
    step_counts = tuple(sorted({1, n_steps, 8, 16}))
    cmp = compare_otcfm_vs_curved_vp_ode(z0_path, z1_path, step_counts=step_counts)
    return _format_e08_03(cmp, n_steps=n_steps)


def _e08_05_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vu = np.array([0.2, -0.1, 0.15, 0.05], dtype=np.float64)
    v1 = np.array([0.8, 0.3, 0.15, -0.05], dtype=np.float64)
    v12 = np.array([0.9, 0.4, 0.85, 0.55], dtype=np.float64)
    return vu, v1, v12


def _run_e08_05_student(*, w_eq: float = 4.0) -> dict[str, Any]:
    vu, v1, v12 = _e08_05_inputs()
    v_dual_eq = np.asarray(_stubs.todo_e08_05_dual_cfg(vu, v1, v12, w_1=w_eq, w_2=w_eq), dtype=np.float64)
    v_single = vu + w_eq * (v12 - vu)
    v_unguided = np.asarray(_stubs.todo_e08_05_dual_cfg(vu, v1, v12, w_1=1.0, w_2=1.0), dtype=np.float64)
    pareto = dual_cfg_pareto_audit(vu, v1, v12, w1_grid=[3.0], w2_grid=[1.0, 3.0, 6.0, 10.0], clip_radius=3.5)
    return {
        "telescope_err": float(np.max(np.abs(v_dual_eq - v_single))),
        "unguided_recovery_err": float(np.max(np.abs(v_unguided - v12))),
        "nfe_ratio_dual_vs_single": 1.5,
        "w2_1_clip_dist": round(pareto[0]["clip_distortion"], 6),
        "w2_3_clip_dist": round(pareto[1]["clip_distortion"], 6),
        "w2_6_clip_dist": round(pareto[2]["clip_distortion"], 6),
        "w2_10_clip_dist": round(pareto[3]["clip_distortion"], 6),
    }


def _ref_e08_05(*, w_eq: float = 4.0) -> dict[str, Any]:
    vu, v1, v12 = _e08_05_inputs()
    v_dual_eq = dual_cfg_velocity(vu, v1, v12, w_1=w_eq, w_2=w_eq)
    v_single = vu + w_eq * (v12 - vu)
    v_unguided = dual_cfg_velocity(vu, v1, v12, w_1=1.0, w_2=1.0)
    pareto = dual_cfg_pareto_audit(vu, v1, v12, w1_grid=[3.0], w2_grid=[1.0, 3.0, 6.0, 10.0], clip_radius=3.5)
    return {
        "telescope_err": float(np.max(np.abs(v_dual_eq - v_single))),
        "unguided_recovery_err": float(np.max(np.abs(v_unguided - v12))),
        "nfe_ratio_dual_vs_single": 1.5,
        "w2_1_clip_dist": round(pareto[0]["clip_distortion"], 6),
        "w2_3_clip_dist": round(pareto[1]["clip_distortion"], 6),
        "w2_6_clip_dist": round(pareto[2]["clip_distortion"], 6),
        "w2_10_clip_dist": round(pareto[3]["clip_distortion"], 6),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E08-03": StudentTaskSpec(
        id="E08-03",
        stub_file="codes/chapters/ch08/student/stubs.py",
        todo_fn_name="todo_e08_03_otcfm_vs_vp",
        fn=_run_e08_03_student,
        ref_param_fn=_ref_e08_03,
        params=(
            ParamSpec(
                name="n_steps",
                kind="int",
                default=4,
                choices=(2, 4, 8, 16),
                desc_zh="对比 VP 轨迹 Euler 与 Midpoint 误差的积分步数 N",
                desc_en="ODE integration step count N used to compare VP Euler and Midpoint errors.",
            ),
        ),
        goal_zh="比较 OT-CFM 直线轨迹与弯曲三角 VP 轨迹的曲率及 ODE 离散积分误差。",
        goal_en="Compare path curvature and ODE discretization error for straight OT-CFM versus curved VP flows.",
        hint_zh="OT-CFM 速度场为常数向量 z1 - z0，单步 Euler 即可精确到达终点。",
        hint_en="OT-CFM has a constant velocity z1 - z0 so a single Euler step reaches the exact endpoint.",
    ),
    "E08-05": StudentTaskSpec(
        id="E08-05",
        stub_file="codes/chapters/ch08/student/stubs.py",
        todo_fn_name="todo_e08_05_dual_cfg",
        fn=_run_e08_05_student,
        ref_param_fn=_ref_e08_05,
        params=(
            ParamSpec(
                name="w_eq",
                kind="float",
                default=4.0,
                min_val=1.0,
                max_val=10.0,
                desc_zh="双条件相等权重 w_1 = w_2 以验证伸缩恒等式",
                desc_en="Equal guidance weight w_1 = w_2 for verifying the dual-CFG telescoping identity.",
            ),
        ),
        goal_zh="实现双条件 CFG 速度合成并核验 w_1=w_2 退化恒等式与削波帕累托扫描。",
        goal_en="Implement dual-condition CFG velocity combination and verify telescoping and clipping behavior.",
        hint_zh="使用 v_u + w_1*(v_1 - v_u) + w_2*(v_12 - v_1) 实现线性伸缩。",
        hint_en="Use v_u + w_1*(v_1 - v_u) + w_2*(v_12 - v_1) to satisfy the telescoping identity.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
