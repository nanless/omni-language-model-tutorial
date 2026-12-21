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
    """Compare OT-CFM straight-line path vs. curved trigonometric VP path geometry and ODE error.

    Inputs:
        z0: Finite float array of shape (D,) (or arbitrary matching shape), initial state at tau=0.
        z1: Finite float array with the same shape as z0, target state at tau=1.
        step_counts: Sequence of positive integers N for ODE solver comparisons (default (1, 4, 8, 16)).

    Returns:
        dict with keys:
            - ot_metrics: dict with float keys tortuosity, rf_curvature.
            - curved_metrics: dict with float keys tortuosity, rf_curvature.
            - errors_by_steps: dict[int, dict[str, float]] mapping each step count N to
              {ot_euler_err, curved_euler_err, curved_midpoint_err}.

    Contracts:
        - Deterministic (no RNG); no internal rounding of floating-point outputs.
        - Validate finite arrays with identical shape for z0 and z1.
        - Compute geometric metrics on a fine 256-step midpoint reference trajectory, and
          terminal L2 error against z1 for each step count N in step_counts.
    """
    raise StudentTodoError(
        "E08-03",
        equation="Ch 08 §8.1.3, Eq. (8-3), (8-5)–(8-6): OT-CFM constant velocity vs. curved trigonometric VP arc, tortuosity, and RF curvature",
        hint_zh=(
            "参考第 8 章 §8.1.3 式 (8-3) 与式 (8-5)–(8-6)。"
            "构建两个速度场：其一是恒定直线 OT-CFM 速度场；其二是基于正余弦时间表（角频率 pi/2）的弯曲 VP 弧线切向速度，"
            "并叠加系数为 0.35 的离弧状态反馈耦合项（该项在精确弧线上为零）。"
            "在精细参考网格（256 步显式中点法）上评估两条轨迹的曲折度（弧长/弦长）与 RF 速度曲率泛函。"
            "随后对 step_counts 中的每个步数 N，分别用 Euler 法积分直线与弯曲场、用显式中点法积分弯曲场，报告终点与 z1 的 L2 误差。"
            "边界约束：输入须为有限且同形数组；无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 08 §8.1.3 Eq. (8-3) and Eq. (8-5)–(8-6). "
            "Construct two velocity fields: the constant straight-line OT-CFM field, and the curved trigonometric VP arc "
            "(quarter-period angle pi*tau/2) augmented with a 0.35 off-arc state-feedback restoring/drift coupling term "
            "that vanishes on the exact arc. Evaluate path tortuosity (arc length over chord length) and Rectified Flow "
            "curvature on a fine 256-step explicit midpoint reference trajectory. For each step count N in step_counts, "
            "integrate OT-CFM with Euler, the curved field with Euler, and the curved field with explicit midpoint, "
            "reporting terminal L2 error relative to z1. Boundary contract: require identical-shape finite arrays; "
            "deterministic (no RNG); do not round."
        ),
        expected_contract=(
            "dict with keys: ot_metrics (dict[str, float]: tortuosity, rf_curvature), "
            "curved_metrics (dict[str, float]: tortuosity, rf_curvature), "
            "errors_by_steps (dict[int, dict[str, float]]: ot_euler_err, curved_euler_err, curved_midpoint_err)"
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
    """Compute dual-condition classifier-free guidance (CFG) velocity.

    Inputs:
        v_uncond: Finite float array of arbitrary shape, unconditional velocity v(null, null).
        v_c1: Finite float array matching v_uncond shape, single-condition velocity v(c_1, null).
        v_c12: Finite float array matching v_uncond shape, joint-condition velocity v(c_1, c_2).
        w_1: Finite float guidance scale for primary condition c_1 (default 4.0).
        w_2: Finite float guidance scale for incremental condition c_2 given c_1 (default 4.0).

    Returns:
        float64 np.ndarray with the same shape as v_uncond.

    Contracts:
        - Deterministic (no RNG); no internal rounding of floating-point outputs.
        - Validate finite weights w_1, w_2 and finite matching-shape arrays.
        - Must telescope exactly to single-condition CFG when w_1 == w_2, and recover
          v_c12 identically when w_1 == w_2 == 1.0.
    """
    raise StudentTodoError(
        "E08-05",
        equation="Ch 08 §8.1.3, Eq. (8-7): sequential Dual-CFG velocity decomposition with two guidance scales",
        hint_zh=(
            "参考第 8 章 §8.1.3 式 (8-7)。"
            "在无条件速度基础上，依次叠加主条件增量（按 w_1 缩放）与给定主条件后的次条件增量（按 w_2 缩放）。"
            "边界约束：当 w_1 == w_2 时须精确退化为单条件 CFG；当 w_1 == w_2 == 1.0 时须精确还原联合条件速度 v_c12；"
            "要求权重与输入数组均为有限值且形状一致。无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 08 §8.1.3 Eq. (8-7). "
            "Starting from the unconditional velocity, add the primary-condition increment scaled by w_1 "
            "and the conditional increment of the second modality given the first scaled by w_2. "
            "Boundary contract: collapse exactly to single-condition CFG when w_1 == w_2, recover v_c12 "
            "identically when w_1 == w_2 == 1.0, and require finite weights and matching-shape finite arrays. "
            "Deterministic (no RNG); do not round."
        ),
        expected_contract="float64 np.ndarray with the same shape as v_uncond",
    )


__all__ = [
    "StudentTodoError",
    "todo_e08_03_otcfm_vs_vp",
    "todo_e08_05_dual_cfg",
]
