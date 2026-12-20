"""Chapter 2 student micro-lab scaffolds (E02-01, E02-05).

Zero imports from ``codes.chapters.ch02.core``.
"""
from __future__ import annotations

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
            super().__init__(f"[{todo_id}] TODO ({equation}): {hint_en}")


def todo_e02_01_empty_mel_bands(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> tuple[int, int]:
    """Count empty triangular Mel filters (row sum <= 1e-12) for HTK and Slaney scales."""
    raise StudentTodoError(
        "E02-01",
        equation="Eq. 2-2, Eq. 2-3",
        hint_zh=(
            "在频率网格 freqs = linspace(0, sample_rate/2, n_fft//2 + 1) 上，"
            "分别按 HTK (2595*log10(1+f/700)) 与 Slaney "
            "(f_sp = 200.0/3.0, min_log_hz = 1000.0, min_log_mel = 15.0, logstep = ln(6.4)/27.0) "
            "在 [f_min, f_max] 端点间均匀取 n_mels+2 个锚点并转回 Hz，构造三角滤波器 "
            "max(0, min((f-l)/(c-l), (r-f)/(r-c)))，统计行和 <= 1e-12 的空带数。"
        ),
        hint_en=(
            "On freqs = linspace(0, sample_rate/2, n_fft//2 + 1), place n_mels + 2 evenly spaced anchor edges "
            "between [f_min, f_max] in HTK (2595*log10(1+f/700)) and Slaney "
            "(f_sp = 200.0/3.0, min_log_hz = 1000.0, min_log_mel = 15.0, logstep = ln(6.4)/27.0) Mel spaces, "
            "convert back to Hz, build triangular weights max(0, min((f-l)/(c-l), (r-f)/(r-c))), "
            "and count rows whose sum is <= 1e-12."
        ),
        expected_contract="Return a 2-tuple of non-negative ints: (empty_htk, empty_slaney).",
    )


def todo_e02_05_conv_rf_and_waveform_span(
    n_stages: int,
    stft_win: int = 400,
    stft_hop: int = 160,
) -> tuple[int, int, int]:
    """Compute cumulative stride, Mel-frame RF, and raw waveform RF in samples."""
    raise StudentTodoError(
        "E02-05",
        equation="Eq. 2-12, Eq. 2-13, Eq. 2-17",
        hint_zh=(
            "初始化 rf=1, cum_stride=1，循环 n_stages 次更新 "
            "rf = rf + (k - 1) * d * cum_stride 与 cum_stride = cum_stride * s（k=3, s=2, d=1）；"
            "再通过 wav_rf = stft_win + (rf - 1) * stft_hop 换算为原始波形采样点数。"
        ),
        hint_en=(
            "Initialize rf = 1 and cum_stride = 1; repeat n_stages times with (k=3, s=2, d=1): "
            "rf += (k - 1) * d * cum_stride and cum_stride *= s; "
            "then map Mel RF to raw waveform samples via stft_win + (rf - 1) * stft_hop."
        ),
        expected_contract="Return a 3-tuple of positive ints: (cum_stride, mel_rf_frames, wav_rf_samples).",
    )


__all__ = [
    "StudentTodoError",
    "todo_e02_01_empty_mel_bands",
    "todo_e02_05_conv_rf_and_waveform_span",
]
