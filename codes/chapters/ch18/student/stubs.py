"""Chapter 19 student-facing zero-oracle-leakage micro-lab stubs (package ch18; E19-03, E19-10)."""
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

    Inputs:
      - ``duration_s``: positive ``float`` session duration in seconds.
      - ``clock_rates_hz``: non-empty ``dict[str, float]`` mapping clock name to positive rate (Hz).
      - ``clock_ppm_drift``: optional ``dict[str, float]`` of oscillator drift in ppm (missing clocks = ``0.0``).
      - ``reference_clock``: optional clock name; when ``None``, defaults to the first key of ``clock_rates_hz``.

    Returns:
      - ``dict[str, Any]`` with keys: ``duration_s`` (``float``), ``reference_clock`` (``str``),
        ``clocks`` (``dict[str, dict[str, float | int]]``).
      - Each per-clock entry must contain finite unrounded keys: ``rate_hz`` (``float``),
        ``period_ms`` (``float``), ``zoh_worst_staleness_ms`` (``float``),
        ``zoh_mean_staleness_ms`` (``float``), ``zoh_std_staleness_ms`` (``float``),
        ``zoh_rms_staleness_ms`` (``float``), ``ticks_over_duration`` (``float`` or ``int``),
        ``ratio_to_reference`` (``float``), ``relative_ppm`` (``float``),
        ``cumulative_drift_ms`` (``float``).
      - Boundaries: ``relative_ppm`` and ``cumulative_drift_ms`` are ``0.0`` for the reference clock;
        watch the ``s`` vs. ``ms`` unit conversion for ppm drift.
    """
    raise StudentTodoError(
        "E19-03",
        equation="Eq. 19-1..19-2",
        hint_zh="按 Eq. 19-1..19-2：当 reference_clock 为 None 时默认取 clock_rates_hz 的第一个键，并将未给出的 ppm 漂移视为 0。对每个时钟由采样率推导周期（ms）、均匀相位零阶保持（ZOH）的最坏/均值/标准差/RMS 陈旧度、相对参考时钟的速率比与频偏，并注意将时长与相对 ppm 的累计漂移正确换算为毫秒（ms）。",
        hint_en="Following Eq. 19-1..19-2, default reference_clock to the first key of clock_rates_hz when None and treat omitted ppm drifts as 0. For each clock, derive period (ms), uniform-phase ZOH worst/mean/std/RMS staleness, rate ratio and relative drift against the reference clock, and convert cumulative ppm drift carefully into milliseconds (ms).",
        expected_contract="inputs: duration_s > 0 float, clock_rates_hz non-empty dict[str, float > 0], clock_ppm_drift optional dict[str, float], reference_clock optional str | output: dict with keys {duration_s (float), reference_clock (str), clocks (dict[str, dict with rate_hz, period_ms, zoh_worst_staleness_ms, zoh_mean_staleness_ms, zoh_std_staleness_ms, zoh_rms_staleness_ms, ticks_over_duration, ratio_to_reference, relative_ppm, cumulative_drift_ms])} (unrounded)",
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

    Inputs (all keyword-only scalars):
      - ``v0_mps``: non-negative ``float`` initial speed (m/s).
      - ``a_brake_mps2``: strictly positive ``float`` constant deceleration magnitude (m/s^2).
      - ``t_*_ms``: non-negative ``float`` pipeline reaction latency components (ms).
      - ``safety_clearance_m``: non-negative ``float`` available clearance distance (m).

    Returns:
      - ``dict[str, Any]`` with exact keys (all numeric fields finite Python ``float``, unrounded):
        ``t_react_ms``, ``t_react_s``, ``d_react_m``, ``d_decel_m``, ``d_stop_m``,
        ``safety_clearance_m``, ``clearance_margin_m``, ``safe`` (Python ``bool``),
        ``v_max_safe_mps``.
      - Boundaries: ``safe`` is ``True`` iff ``d_stop_m <= safety_clearance_m``;
        ``clearance_margin_m = safety_clearance_m - d_stop_m``; ``v_max_safe_mps >= 0.0``.
    """
    raise StudentTodoError(
        "E19-10",
        equation="Eq. 19-19..19-20",
        hint_zh="按 Eq. 19-19..19-20 建立恒定减速度急停模型：汇总各阶段反应延迟并先将总时间由毫秒换算为秒，分别计算反应阶段匀速位移与制动阶段减速位移，进而求总停车距离、安全余量及安全判定布尔值；最后求解使总停车距离恰好等于安全间隙的非负最大安全速度。",
        hint_en="Model constant-deceleration emergency braking per Eq. 19-19..19-20: sum the pipeline latency stages and convert total reaction time from milliseconds to seconds, compute constant-speed reaction displacement and braking displacement, derive total stopping distance, clearance margin, and safety flag, and solve for the non-negative maximum safe speed matching the safety clearance.",
        expected_contract="inputs: keyword-only float scalars (v0_mps >= 0, a_brake_mps2 > 0, t_*_ms >= 0, safety_clearance_m >= 0) | output: dict with exact keys {t_react_ms, t_react_s, d_react_m, d_decel_m, d_stop_m, safety_clearance_m, clearance_margin_m, safe (bool), v_max_safe_mps} (all numeric values finite Python float, unrounded)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e18_03_multiclock_schedule_timeline",
    "todo_e18_10_voiceguard_brake_distance_budget",
]
