"""Chapter 19 student-facing zero-oracle-leakage micro-lab stubs (E19-01, E19-10)."""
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

    Used to evaluate default acoustic VAD premature turn-end risk under clinical silent blocks.
    """
    raise StudentTodoError(
        "E19-01",
        equation="Eq. 19-1",
        hint_zh="计算标准化对数阈值 z = (ln(hangover_ms) - mu_log) / (sigma_log * sqrt(2))，并返回 0.5 * math.erfc(z)。",
        hint_en="Compute the standardized log threshold z = (ln(hangover_ms) - mu_log) / (sigma_log * sqrt(2)) and return 0.5 * math.erfc(z).",
        expected_contract="float scalar in [0, 1] representing P(T_block > hangover_ms)",
    )


def todo_e19_10_bearing_bpfo_hz(
    n_balls: int,
    shaft_hz: float,
    ball_diam_mm: float,
    pitch_diam_mm: float,
    contact_angle_deg: float = 0.0,
) -> float:
    """Compute rolling-bearing Ball Pass Frequency Outer-race (BPFO) in Hz.

    Kinematic bearing geometry formula used to locate outer-race spall envelope harmonics.
    """
    raise StudentTodoError(
        "E19-10",
        equation="Eq. 19-12",
        hint_zh="将接触角转为弧度 phi = radians(contact_angle_deg)，返回 0.5 * n_balls * shaft_hz * (1 - (ball_diam_mm / pitch_diam_mm) * cos(phi))。",
        hint_en="Convert contact_angle_deg to radians phi, then return 0.5 * n_balls * shaft_hz * (1 - (ball_diam_mm / pitch_diam_mm) * cos(phi)).",
        expected_contract="float scalar representing outer-race fault frequency BPFO in Hz",
    )


__all__ = [
    "StudentTodoError",
    "todo_e19_01_analytical_vad_cutoff_prob",
    "todo_e19_10_bearing_bpfo_hz",
]
