"""Chapter 20 student-facing zero-oracle-leakage micro-lab stubs (package ch19; E20-01, E20-10)."""
from __future__ import annotations

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:
    class StudentTodoError(NotImplementedError):
        """Raised when a student scaffold function has not been implemented yet."""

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
            super().__init__(
                f"TODO[{todo_id}] not implemented. {equation} | {hint_en} | contract: {expected_contract}"
            )


def todo_e19_01_analytical_vad_cutoff_prob(
    hangover_ms: float,
    mu_log: float = 6.75,
    sigma_log: float = 0.45,
) -> float:
    """Compute tail cutoff probability P(T_block > hangover_ms) for log-normal stuttering blocks.

    Inputs:
      - ``hangover_ms``: ``float`` silence hangover threshold in ms (boundary: ``<= 0`` gives ``1.0``).
      - ``mu_log``: ``float`` mean of the underlying normal distribution in log-ms space.
      - ``sigma_log``: strictly positive ``float`` std dev in log-ms space.

    Returns:
      - Finite Python ``float`` scalar strictly in ``[0.0, 1.0]`` (unrounded).
    """
    raise StudentTodoError(
        "E20-01",
        equation="Eq. 20-1",
        hint_zh="按 Eq. 20-1，将静默阻塞阈值映射到对数正态分布的底层正态空间并做标准化，直接利用互补误差函数计算右尾超越概率以避免小尾概率下 1 - CDF 的数值抵消；注意 hangover_ms <= 0 时的边界返回值为 1.0。",
        hint_en="Following Eq. 20-1, map the hangover threshold into the underlying log-normal Gaussian space, standardize it, and evaluate the upper-tail survival probability directly via the complementary error function to avoid catastrophic cancellation in small tails; return 1.0 when hangover_ms <= 0.",
        expected_contract="inputs: hangover_ms float (<= 0 -> 1.0), mu_log float, sigma_log > 0 float | output: finite Python float scalar in [0.0, 1.0] representing P(T_block > hangover_ms) (unrounded)",
    )


def todo_e19_10_bearing_bpfo_hz(
    n_balls: int,
    shaft_hz: float,
    ball_diam_mm: float,
    pitch_diam_mm: float,
    contact_angle_deg: float = 0.0,
) -> float:
    """Compute rolling-bearing Ball Pass Frequency Outer-race (BPFO) in Hz.

    Inputs:
      - ``n_balls``: positive ``int`` rolling element count.
      - ``shaft_hz``: non-negative ``float`` inner-ring rotational frequency (Hz).
      - ``ball_diam_mm``: positive ``float`` rolling element diameter (mm).
      - ``pitch_diam_mm``: positive ``float`` bearing pitch diameter (mm, ``> ball_diam_mm``).
      - ``contact_angle_deg``: ``float`` contact angle in degrees (range typically ``[0, 45]``).

    Returns:
      - Finite non-negative Python ``float`` scalar representing outer-race fault frequency BPFO in Hz (unrounded).
    """
    raise StudentTodoError(
        "E20-10",
        equation="Eq. 20-12",
        hint_zh="按 Eq. 20-12 的滚动轴承外圈几何运动学关系计算 BPFO：由滚珠数、转轴基频及滚珠/节圆直径比决定保持架相对外圈的通过频率，并注意先将接触角从角度制转换为弧度制再做余弦投影修正。",
        hint_en="Compute BPFO from rolling-bearing outer-race kinematics per Eq. 20-12 using rolling-element count, shaft frequency, and the ball-to-pitch diameter ratio; convert the contact angle from degrees to radians before applying the cosine projection factor.",
        expected_contract="inputs: n_balls int > 0, shaft_hz float >= 0, ball_diam_mm > 0 float, pitch_diam_mm > ball_diam_mm float, contact_angle_deg float (deg) | output: finite non-negative Python float scalar (BPFO in Hz, unrounded)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e19_01_analytical_vad_cutoff_prob",
    "todo_e19_10_bearing_bpfo_hz",
]
