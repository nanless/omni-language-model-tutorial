"""Chapter 1 student micro-lab scaffolds (E01-02, E01-04).

Zero imports from ``codes.chapters.ch01.core``.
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


_RATE_LADDER_SPECS: tuple[tuple[str, float, int], ...] = (
    ("pcm_24k", 24000.0, 1),
    ("mel_100hz", 100.0, 1),
    ("ssl_50hz", 50.0, 1),
    ("encodec_75hz_q8", 75.0, 8),
    ("mimi_12p5hz_q8", 12.5, 8),
    ("speech_text_4tps", 4.0, 1),
)


def todo_e01_02_rate_ladder(
    duration_s: float,
    text_rate_tps: float,
) -> dict[str, dict[str, int | float]]:
    """Compute temporal steps, flattened units, and ratios vs ``text_rate_tps``.

    Args:
        duration_s: Positive audio duration in seconds (float).
        text_rate_tps: Positive reference spoken-text token rate in tokens/s (float).

    Returns:
        dict[str, dict[str, int | float]] keyed by each ``rep_id`` in ``_RATE_LADDER_SPECS``.
        Each inner dict has ``temporal_steps`` (int), ``flattened_units`` (int),
        ``ratio_temporal_vs_text`` (float), and ``ratio_flattened_vs_text`` (float).
    """
    raise StudentTodoError(
        "E01-02",
        equation="Eq. 1-2, Eq. 1-3",
        hint_zh=(
            "遍历 _RATE_LADDER_SPECS 中的 (rep_id, f_r, Q)：区分时间步率 f_r 与多码本展平速率 f_r * Q。"
            "时间步数四舍五入取整为 int，展平单元数为时间步数乘以码本数 Q，"
            "再分别计算时间步率与展平速率相对于参考文本速率 text_rate_tps 的倍率。"
        ),
        hint_en=(
            "For each (rep_id, f_r, Q) entry in ``_RATE_LADDER_SPECS``, separate the temporal "
            "frame rate f_r from the flattened multi-codebook rate f_r * Q (Eq. 1-2, Eq. 1-3). "
            "Round temporal step counts to the nearest integer, derive flattened unit counts "
            "from Q codebooks per step, and compute both temporal and flattened ratios relative "
            "to ``text_rate_tps``."
        ),
        expected_contract=(
            "Return dict[str, dict[str, int | float]] keyed by rep_id from _RATE_LADDER_SPECS, "
            "each containing temporal_steps (int), flattened_units (int), "
            "ratio_temporal_vs_text (float), ratio_flattened_vs_text (float)."
        ),
    )


def todo_e01_04_attention_pairs(
    duration_s: float,
    rates_hz: list[float],
    d_model: int,
) -> dict[float, dict[str, int | float]]:
    """Compute sequence length ``N``, ``N^2`` attention pairs, and per-layer GFLOPs.

    Args:
        duration_s: Positive audio duration in seconds (float).
        rates_hz: Sequence of positive frame rates in Hz (list[float]).
        d_model: Positive model hidden dimension (int).

    Returns:
        dict[float, dict[str, int | float]] keyed by each ``rate_hz``, containing
        ``seq_len`` (int), ``attn_pairs`` (int), and ``per_layer_attn_gflops`` (float).
    """
    raise StudentTodoError(
        "E01-04",
        equation="Eq. 1-6",
        hint_zh=(
            "按式 (1-6) 对每个帧率计算四舍五入后的整数序列长度 N、二次自注意力对数 N^2，"
            "以及单层 QK^T 与 AV 两次矩阵乘的浮点算力（每次乘加计 2 FLOPs，合计除以 10^9 换算为 GFLOPs）。"
        ),
        hint_en=(
            "Using Eq. (1-6), compute for each frame rate the rounded integer sequence length N, "
            "the quadratic number of attention pairs, and the per-layer FLOPs for QK^T plus AV "
            "expressed in GFLOPs (2 FLOPs per multiply-add across both matmuls, divided by 1e9)."
        ),
        expected_contract=(
            "Return dict[float, dict[str, int | float]] keyed by rate_hz with keys "
            "seq_len (int), attn_pairs (int), and per_layer_attn_gflops (float)."
        ),
    )


__all__ = [
    "StudentTodoError",
    "_RATE_LADDER_SPECS",
    "todo_e01_02_rate_ladder",
    "todo_e01_04_attention_pairs",
]
