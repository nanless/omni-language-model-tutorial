"""Chapter 18 student-facing zero-oracle-leakage micro-lab stubs (E18-03, E18-10)."""
from __future__ import annotations

from typing import Any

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


def todo_e18_03_multiclock_schedule_timeline(
    duration_s: float,
    clock_rates_hz: dict[str, float],
    clock_ppm_drift: dict[str, float] | None = None,
    reference_clock: str | None = None,
) -> dict[str, Any]:
    """Analyze heterogeneous multi-clock tick budgets, ZOH staleness, and SRO drift.

    For uniform phase, ZOH staleness has mean T_k/2, std T_k/sqrt(12), and RMS T_k/sqrt(3).
    When ``reference_clock`` is ``None``, default to the first key in ``clock_rates_hz``
    (``next(iter(clock_rates_hz))``). Define ``ratio_to_reference = rate_hz / ref_rate_hz``.
    """
    raise StudentTodoError(
        "E18-03",
        equation="Eq. 18-1..18-2",
        hint_zh="当 reference_clock 为 None 时默认取 clock_rates_hz 的第一个键；对每个时钟计算 period_ms=1000/r、ZOH 均值/标准差/RMS 延迟、ratio_to_reference = rate_hz / ref_rate_hz、相对参考时钟的频偏 rel_ppm 以及累计漂移 duration_s * rel_ppm * 1e-3 (ms)。",
        hint_en="When reference_clock is None, default to the first key of clock_rates_hz. For each clock compute period_ms = 1000/r, ZOH mean/std/RMS staleness, ratio_to_reference = rate_hz / ref_rate_hz, relative drift rel_ppm = ppm - ref_ppm, and cumulative_drift_ms = duration_s * rel_ppm * 1e-3.",
        expected_contract="dict with keys: duration_s (float), reference_clock (str), clocks (dict mapping clock name to rate_hz, period_ms, zoh_worst_staleness_ms, zoh_mean_staleness_ms, zoh_std_staleness_ms, zoh_rms_staleness_ms, ticks_over_duration, ratio_to_reference, relative_ppm, cumulative_drift_ms)",
    )


def todo_e18_10_voiceguard_brake_distance_budget(
    *,
    v0_mps: float,
    a_brake_mps2: float,
    t_audio_frame_ms: float = 20.0,
    t_detect_ms: float = 35.0,
    t_bus_ms: float = 10.0,
    t_llm_ms: float = 0.0,
    t_action_chunk_residual_ms: float = 0.0,
    safety_clearance_m: float = 0.15,
) -> dict[str, Any]:
    """Compute Newtonian emergency-braking stopping distance and max safe speed.

    Models d_stop = v0 * t_react + v0^2 / (2 * a_brake) and solves d_stop(v_max) = safety_clearance_m.
    """
    raise StudentTodoError(
        "E18-10",
        equation="Eq. 18-19..18-20",
        hint_zh="求和反应时间 t_react_ms，计算反应位移 v0*t_react_s 与制动位移 v0^2/(2*a)，再求解一元二次方程正根 v_max_safe_mps = a*(sqrt(t_react_s^2 + 2*d_clear/a) - t_react_s)。",
        hint_en="Sum reaction latencies into t_react_ms (and t_react_s), compute d_react_m = v0 * t_react_s and d_decel_m = v0^2 / (2 * a), then solve the positive quadratic root v_max_safe_mps = a * (sqrt(t_react_s^2 + 2 * d_clear / a) - t_react_s).",
        expected_contract="dict with keys: t_react_ms, t_react_s, d_react_m, d_decel_m, d_stop_m, safety_clearance_m, clearance_margin_m, safe (bool), v_max_safe_mps",
    )


__all__ = [
    "StudentTodoError",
    "todo_e18_03_multiclock_schedule_timeline",
    "todo_e18_10_voiceguard_brake_distance_budget",
]
