"""Chapter 15 student-facing zero-oracle-leakage micro-lab stubs (E15-07, E15-12)."""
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

    Input ``foa_acn`` has shape ``(4, N)`` in ACN/SN3D order ``[W, Y, Z, X]``
    (no extra sqrt(3) factor; ``W=1, Y=cos(el)*sin(az), Z=sin(el), X=cos(el)*cos(az)``).

    STFT framing convention:
      - If ``N < n_fft``, right zero-pad with zeros to length ``n_fft``.
      - ``n_frames = 1 + (n_sig - n_fft) // hop``.
      - Periodic Hann window (NOT symmetric ``np.hanning(n_fft)``):
        ``win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft))``.
      - For frame ``l in range(n_frames)``: ``seg = x[:, l*hop : l*hop + n_fft] * win[None, :]``,
        then ``np.fft.rfft(seg, n=n_fft, axis=1)``.

    Active intensity & diffuseness:
      - ``I_a = [sum Re(conj(W)*X), sum Re(conj(W)*Y), sum Re(conj(W)*Z)]``
      - ``E = 0.5 * (sum |W|^2 + sum(|X|^2 + |Y|^2 + |Z|^2))``
      - ``direction_valid = bool(np.linalg.norm(I_a) > 1e-12 * E)``
      - ``diffuseness = float(np.clip(1.0 - i_norm / (E + 1e-18), 0.0, 1.0))``
      - ``unit_doa = I_a / (i_norm + 1e-18)``
      - ``azimuth_deg = round(degrees(atan2(iy, ix)), 4)``,
        ``elevation_deg = round(degrees(atan2(iz, hypot(ix, iy))), 4)``,
        ``diffuseness = round(diffuseness, 6)``.
    """
    raise StudentTodoError(
        "E15-07",
        equation="Eq. 15-13..15-15",
        hint_zh="对 ACN/SN3D [W, Y, Z, X]（无额外 sqrt(3) 系数）做周期性汉宁窗 STFT：win = 0.5 * (1 - cos(2*pi*arange(n_fft)/n_fft))（勿用对称窗 np.hanning），N<n_fft 时右侧补零，n_frames = 1 + (n_sig - n_fft) // hop；累加 I_a = Re(W^* [X, Y, Z])、E = 0.5*(E_W + E_V)，direction_valid = bool(||I_a|| > 1e-12 * E)，再求方位角/俯仰角与扩散度 psi = clip(1 - ||I_a||/(E+1e-18), 0, 1)。",
        hint_en="Use ACN/SN3D order [W, Y, Z, X] (no extra sqrt(3) factor) and a periodic Hann window win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)) (NOT symmetric np.hanning). Right zero-pad if N < n_fft, use n_frames = 1 + (n_sig - n_fft) // hop with rfft per frame, accumulate I_a = sum(Re(conj(W) * [X, Y, Z])) and total_e = 0.5 * (E_W + E_V), set direction_valid = bool(i_norm > 1e-12 * total_e), then compute azimuth/elevation (deg, rounded to 4 decimals), unit_doa = I_a / (i_norm + 1e-18), and diffuseness = round(clip(1.0 - i_norm / (total_e + 1e-18), 0.0, 1.0), 6).",
        expected_contract="dict with keys: direction_valid (bool), intensity_vec (ndarray shape (3,)), unit_doa (ndarray shape (3,)), azimuth_deg (float), elevation_deg (float), diffuseness (float in [0, 1]), energy_density (float)",
    )


def todo_e15_12_comb_filter_metrics(
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
    band_hz: tuple[float, float] = (300.0, 4000.0),
) -> dict[str, Any]:
    """Compute open-fit hearing-aid comb-filtering notch geometry and ripple metrics.

    Model H_comb(f) = g_d + g_p * exp(-j 2 pi f tau_p) where tau_p = delay_ms * 1e-3.
    """
    raise StudentTodoError(
        "E15-12",
        equation="Eq. 15-25..15-27",
        hint_zh="根据 tau_s = delay_ms * 1e-3 计算首个凹口 1/(2*tau_s)、凹口间距 1/tau_s、语音频带内奇数半周期凹口数及峰谷比 (dB)。",
        hint_en="Using tau_s = delay_ms * 1e-3, compute first_notch_hz = 1/(2*tau_s), notch_spacing_hz = 1/tau_s, count odd half-cycle notches inside band_hz, peak-to-notch depth (dB), and std ripple (dB).",
        expected_contract="dict with keys: delay_ms (float), first_notch_hz (float), notch_spacing_hz (float), speech_band_notches (int), peak_to_notch_db (float), ripple_std_db (float), within_5ms_wall (bool), exceeds_haas_echo_20ms (bool)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e15_07_foa_active_intensity_doa",
    "todo_e15_12_comb_filter_metrics",
]
