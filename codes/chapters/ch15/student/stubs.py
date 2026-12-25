"""Chapter 18 student-facing zero-oracle-leakage micro-lab stubs (package ch15; E18-07, E18-12)."""
from __future__ import annotations

from typing import Any

import numpy as np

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


def todo_e15_07_foa_active_intensity_doa(
    foa_acn: np.ndarray,
    n_fft: int = 512,
    hop: int = 256,
) -> dict[str, Any]:
    """Estimate 3D DOA and diffuseness from AmbiX FOA (ACN/SN3D) audio.

    Args:
        foa_acn: Real-valued array of shape ``(4, N)`` (cast to ``float64``) in
            AmbiX ACN/SN3D order ``[W, Y, Z, X]`` with no extra ``sqrt(3)``
            factor (Cartesian velocity order is ``[X, Y, Z]``). Raise
            ``ValueError`` if shape is not ``(4, N)``.
        n_fft: Positive STFT window/FFT length in samples (default ``512``).
        hop: Positive frame hop size in samples (default ``256``).

    Returns:
        Dictionary with keys:
          - ``direction_valid`` (``bool``): True iff intensity norm strictly
            exceeds ``1e-12`` times total energy density.
          - ``intensity_vec`` (``np.ndarray``, shape ``(3,)``, dtype ``float64``):
            Global active intensity vector ``[I_x, I_y, I_z]``.
          - ``unit_doa`` (``np.ndarray``, shape ``(3,)``, dtype ``float64``):
            Normalized direction-of-arrival unit vector (guarded by ``1e-18``
            in the denominator).
          - ``azimuth_deg`` (``float``): Azimuth in degrees (``+x`` front at
            ``0``, ``+y`` left at ``+90``), rounded to 4 decimals.
          - ``elevation_deg`` (``float``): Elevation in degrees (``+z`` up at
            ``+90``), rounded to 4 decimals.
          - ``diffuseness`` (``float``): Sound-field diffuseness clipped to
            ``[0.0, 1.0]``, rounded to 6 decimals.
          - ``energy_density`` (``float``): Global time-frequency energy density.

    Contract:
        - Framing: When ``N < n_fft``, right zero-pad along the time axis to
          length ``n_fft``. Use only complete frames of length ``n_fft`` spaced
          by ``hop``.
        - Window & FFT: Apply a **periodic** Hann window (sample indices
          ``0..n_fft-1`` divided by ``n_fft``, NOT the symmetric ``N-1`` window
          from ``np.hanning``) and compute positive-frequency real FFT bins
          per frame along the time axis.
        - Active intensity & energy (Eq. 18-12 to 18-15): Accumulate the real
          part of the pressure-velocity cross-spectrum across all time-frequency
          bins, and define total energy density as half the sum of pressure
          energy and total Cartesian velocity energy. Derive azimuth, elevation,
          and diffuseness from Eq. (18-15) with ``1e-18`` denominator guards.
        - Validity threshold: Set ``direction_valid`` to ``True`` only when the
          active intensity norm exceeds ``1e-12`` times the total energy density.
    """
    raise StudentTodoError(
        "E18-07",
        equation="Eq. (18-12)-(18-15)",
        hint_zh="按 AmbiX ACN/SN3D 顺序 [W, Y, Z, X]（无额外 sqrt(3) 系数）处理 (4, N) 输入；N < n_fft 时右侧补零，仅保留完整帧。使用周期性汉宁窗（索引 0..n_fft-1 除以 n_fft，勿用对称窗 np.hanning）并逐帧取正频率 rfft。按式 (18-13)–(18-15) 累加有功声强矢量与总声能密度，用 1e-12 * E 判定 direction_valid，方位角/俯仰角保留 4 位小数，扩散度裁剪至 [0, 1] 并保留 6 位小数。",
        hint_en="Expect (4, N) float64 input in AmbiX ACN/SN3D order [W, Y, Z, X] (no extra sqrt(3) factor). Right zero-pad when N < n_fft and keep only full frames. Apply a periodic Hann window (0..n_fft-1 divided by n_fft, NOT symmetric np.hanning) and take positive-frequency rfft bins per frame. Accumulate active intensity and total energy density per Eq. (18-13)-(18-15), gate direction_valid on intensity norm > 1e-12 * energy, round azimuth/elevation (deg) to 4 decimals, and clip diffuseness to [0, 1] rounded to 6 decimals.",
        expected_contract="dict with keys: direction_valid (bool), intensity_vec (ndarray shape (3,), float64), unit_doa (ndarray shape (3,), float64), azimuth_deg (float, 4dp), elevation_deg (float, 4dp), diffuseness (float in [0, 1], 6dp), energy_density (float)",
    )


def todo_e15_12_comb_filter_metrics(
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
    band_hz: tuple[float, float] = (300.0, 4000.0),
) -> dict[str, Any]:
    """Compute open-fit hearing-aid comb-filtering notch geometry and ripple metrics.

    Args:
        delay_ms: Strictly positive processed-path delay relative to the direct
            acoustic leak, in milliseconds. Raise ``ValueError`` if ``<= 0``.
        direct_gain: Linear gain of the direct acoustic path (default ``1.0``).
        processed_gain: Linear gain of the delayed processed path (default ``0.85``).
        band_hz: Closed frequency band ``(f_lo, f_hi)`` in Hz for notch counting
            and ripple evaluation (default ``(300.0, 4000.0)``).

    Returns:
        Dictionary with keys:
          - ``delay_ms`` (``float``): Input delay echoed as float.
          - ``first_notch_hz`` (``float``): First destructive notch frequency
            in Hz, rounded to 2 decimals.
          - ``notch_spacing_hz`` (``float``): Adjacent notch spacing in Hz,
            rounded to 2 decimals.
          - ``speech_band_notches`` (``int``): Count of odd half-cycle
            destructive notches inside ``[f_lo, f_hi]``.
          - ``peak_to_notch_db`` (``float``): Peak-to-trough magnitude ratio in
            dB (using ``1e-12`` guards), rounded to 2 decimals.
          - ``ripple_std_db`` (``float``): Standard deviation of dB magnitude
            response across a uniform 3701-point grid on ``band_hz``, rounded
            to 3 decimals.
          - ``within_5ms_wall`` (``bool``): True iff ``delay_ms <= 5.0``.
          - ``exceeds_haas_echo_20ms`` (``bool``): True iff ``delay_ms >= 20.0``.

    Contract:
        - Follow the linear two-path superposition model and analytical notch
          geometry in Eq. (18-25)–(18-27) with delay converted from ms to s.
        - Count only non-negative odd half-cycle notch indices whose frequency
          falls within the closed interval ``[f_lo, f_hi]``.
    """
    raise StudentTodoError(
        "E18-12",
        equation="Eq. (18-25)-(18-27)",
        hint_zh="将 delay_ms 换算为秒，按式 (18-25)–(18-27) 计算首个凹口频率、凹口间距、语音频带闭区间内的非负奇数半周期凹口数、峰谷比 (dB) 以及 3701 点均匀频网上的响应标准差 (dB)，并按 5 ms 与 20 ms 阈值给出布尔标志。",
        hint_en="Convert delay_ms to seconds (must be > 0) and apply Eq. (18-25)-(18-27) for first notch frequency, notch spacing, non-negative odd half-cycle notch count inside closed band_hz, peak-to-notch depth (dB), and dB-magnitude std over a 3701-point grid across band_hz. Round frequencies/depth to 2 decimals and ripple std to 3 decimals, and emit the 5 ms and 20 ms boolean thresholds.",
        expected_contract="dict with keys: delay_ms (float), first_notch_hz (float, 2dp), notch_spacing_hz (float, 2dp), speech_band_notches (int), peak_to_notch_db (float, 2dp), ripple_std_db (float, 3dp), within_5ms_wall (bool), exceeds_haas_echo_20ms (bool)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e15_07_foa_active_intensity_doa",
    "todo_e15_12_comb_filter_metrics",
]
