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
    """Count empty triangular Mel filters (row sum <= 1e-12) for HTK and Slaney scales.

    Args:
        sample_rate: Audio sampling rate in Hz (positive int).
        n_fft: FFT size (int >= 2); rfft grid has ``n_fft // 2 + 1`` bins up to Nyquist.
        n_mels: Number of triangular Mel channels (positive int).
        f_min: Lower frequency bound in Hz (0 <= f_min < f_max).
        f_max: Upper frequency bound in Hz (f_max <= sample_rate / 2).

    Returns:
        2-tuple of non-negative Python ints: ``(empty_htk, empty_slaney)``.
    """
    raise StudentTodoError(
        "E02-01",
        equation="Eq. 2-2 (HTK), Eq. 2-3 (Slaney piecewise linear-log)",
        hint_zh=(
            "在 [0, sample_rate/2] 的 n_fft//2 + 1 个均匀 FFT 频点上，分别按 HTK（式 2-2）与 "
            "Slaney（式 2-3：1 kHz 以下线性、以上对数，在 1 kHz / 15 Mel 处连续衔接）将 "
            "[f_min, f_max] 等距划分为 n_mels + 2 个锚点并映射回 Hz。"
            "用相邻三点构造三角带通权重（分母加微小下界防除零），统计行和 <= 1e-12 的空滤波器数量。"
        ),
        hint_en=(
            "Over the ``n_fft // 2 + 1`` uniformly spaced rfft frequency bins spanning "
            "[0, sample_rate / 2], place ``n_mels + 2`` evenly spaced Mel anchor edges in "
            "[f_min, f_max] under both the HTK scale (Eq. 2-2) and the piecewise linear-log "
            "Slaney scale (Eq. 2-3: linear below 1 kHz, logarithmic above, continuous at 1 kHz / 15 Mel). "
            "Map anchors back to Hz, construct triangular filter rows (guarding degenerate intervals "
            "against division by zero), and count rows whose sum is <= 1e-12."
        ),
        expected_contract="Return a 2-tuple of non-negative ints: (empty_htk, empty_slaney).",
    )


def todo_e02_05_conv_rf_and_waveform_span(
    n_stages: int,
    stft_win: int = 400,
    stft_hop: int = 160,
) -> tuple[int, int, int]:
    """Compute cumulative stride, Mel-frame RF, and raw waveform RF in samples.

    Args:
        n_stages: Number of stacked ``(kernel=3, stride=2, dilation=1)`` conv stages (positive int).
        stft_win: STFT analysis window length in samples (positive int, default 400).
        stft_hop: STFT frame hop length in samples (positive int, default 160).

    Returns:
        3-tuple of positive Python ints: ``(cum_stride, mel_rf_frames, wav_rf_samples)``.
    """
    raise StudentTodoError(
        "E02-05",
        equation="Eq. 2-12, Eq. 2-13, Eq. 2-17",
        hint_zh=(
            "按式 (2-12)–(2-13) 从单位感受野与单位步长出发，递推 n_stages 层 (k=3, s=2, d=1) 卷积："
            "每层须先用进入本层前的累积步长更新感受野，再将累积步长乘以本层 stride。"
            "最后按式 (2-17) 结合 STFT 窗长与帧移将梅尔帧感受野换算为原始波形采样点跨度。"
        ),
        hint_en=(
            "Starting from unit receptive field and unit stride on the Mel-frame grid, recurse "
            "through ``n_stages`` identical ``(k=3, s=2, d=1)`` conv layers (Eq. 2-12, Eq. 2-13): "
            "at each stage expand the receptive field using the *incoming* cumulative stride "
            "before multiplying the stride by ``s``. Finally, project the Mel-frame span back to "
            "raw waveform samples via STFT window length and hop size (Eq. 2-17)."
        ),
        expected_contract="Return a 3-tuple of positive ints: (cum_stride, mel_rf_frames, wav_rf_samples).",
    )


__all__ = [
    "StudentTodoError",
    "todo_e02_01_empty_mel_bands",
    "todo_e02_05_conv_rf_and_waveform_span",
]
