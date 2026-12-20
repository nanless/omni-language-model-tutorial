"""Student TODO stubs for Chapter 8 hands-on micro-labs (E08-03, E08-05).

Rules:
- Each ``todo_*`` function raises ``StudentTodoError`` by default.
- Never import target solution functions from ``codes.chapters.ch08.core``.
- Do not hardcode oracle numeric outputs anywhere in this module.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:
    class StudentTodoError(NotImplementedError):  # type: ignore[no-redef]
        """Raised when a student scaffold TODO function has not been implemented."""

        def __init__(
            self,
            todo_id: str,
            *,
            equation: str = "",
            hint_zh: str = "",
            hint_en: str = "",
            expected_contract: str = "",
        ) -> None:
            self.todo_id = todo_id
            self.equation = equation
            self.hint_zh = hint_zh
            self.hint_en = hint_en
            self.expected_contract = expected_contract
            parts = [f"[{todo_id}] Not implemented."]
            if equation:
                parts.append(f"Equation: {equation}.")
            if hint_en:
                parts.append(f"Hint: {hint_en}")
            super().__init__(" ".join(parts))


def todo_e08_03_otcfm_vs_vp(
    z0: np.ndarray,
    z1: np.ndarray,
    *,
    step_counts: Sequence[int] = (1, 4, 8, 16),
) -> dict[str, Any]:
    """Compare OT-CFM straight-line path vs. curved trigonometric VP path geometry and ODE error."""
    raise StudentTodoError(
        "E08-03",
        equation=(
            "OT: v_ot(z, tau) = z1 - z0; "
            "VP: z_curved_exact(tau) = cos(pi*tau/2)*z0 + sin(pi*tau/2)*z1, "
            "v_curved(z, tau) = (pi/2)*(-sin(pi*tau/2)*z0 + cos(pi*tau/2)*z1) + 0.35*(z - z_curved_exact(tau)); "
            "tortuosity = arc_length / chord_length, rf_curvature = mean_i(||v_i - (z_end - z_start)||_2^2)"
        ),
        hint_zh=(
            "分别构造直线 OT-CFM 速度场 v_ot = z1 - z0 与带离弧状态反馈耦合项的弯曲 VP 速度场 "
            "v_curved(z, tau) = v_arc(tau) + 0.35 * (z - z_curved_exact(tau))，"
            "其中 z_curved_exact(tau) = cos(pi*tau/2)*z0 + sin(pi*tau/2)*z1，"
            "v_arc(tau) = (pi/2)*(-sin(pi*tau/2)*z0 + cos(pi*tau/2)*z1)。"
            "几何曲折度与 RF 曲率指标在精细参考网格（n_steps=256，method='midpoint'）上计算；"
            "再分别用 Euler 与 Midpoint 方法对 step_counts 中的每个 N 积分比较终端 L2 误差 ||z_N - z1||_2。"
        ),
        hint_en=(
            "Build the straight OT-CFM velocity v_ot(z, tau) = z1 - z0 and the curved trigonometric VP velocity "
            "with off-arc state-feedback coupling: v_curved(z, tau) = v_arc(tau) + 0.35 * (z - z_curved_exact(tau)), "
            "where z_curved_exact(tau) = cos(pi*tau/2)*z0 + sin(pi*tau/2)*z1 and "
            "v_arc(tau) = (pi/2)*(-sin(pi*tau/2)*z0 + cos(pi*tau/2)*z1). "
            "Compute tortuosity (arc length / chord length) and rf_curvature on the fine reference grid "
            "(n_steps=256, method='midpoint'). Then integrate with Euler and Midpoint solvers across step_counts "
            "and report terminal L2 errors ||z_N - z1||_2."
        ),
        expected_contract=(
            "dict with keys: ot_metrics (dict with tortuosity, rf_curvature), "
            "curved_metrics (dict with tortuosity, rf_curvature), "
            "errors_by_steps (dict[int, dict with ot_euler_err, curved_euler_err, curved_midpoint_err])"
        ),
    )


def todo_e08_05_dual_cfg(
    v_uncond: np.ndarray,
    v_c1: np.ndarray,
    v_c12: np.ndarray,
    *,
    w_1: float = 4.0,
    w_2: float = 4.0,
) -> np.ndarray:
    """Compute dual-condition classifier-free guidance (CFG) velocity."""
    raise StudentTodoError(
        "E08-05",
        equation="v_dual = v_u + w_1 * (v_1 - v_u) + w_2 * (v_12 - v_1)",
        hint_zh=(
            "按双条件伸缩公式线性组合无条件速度 v_uncond、单条件速度 v_c1 与联合条件速度 v_c12；"
            "当 w_1 == w_2 时应精确退化为单条件 CFG。"
        ),
        hint_en=(
            "Combine the unconditional, single-condition, and joint-condition velocities using the "
            "telescoping dual-CFG formula; it must collapse exactly to single-condition CFG when w_1 == w_2."
        ),
        expected_contract="float64 np.ndarray with the same shape as v_uncond",
    )


__all__ = [
    "StudentTodoError",
    "todo_e08_03_otcfm_vs_vp",
    "todo_e08_05_dual_cfg",
]
