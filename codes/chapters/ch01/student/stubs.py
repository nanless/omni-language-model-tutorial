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
    """Compute temporal steps, flattened units, and ratios vs ``text_rate_tps``."""
    raise StudentTodoError(
        "E01-02",
        equation="Eq. 1-2, Eq. 1-3",
        hint_zh=(
            "对 _RATE_LADDER_SPECS 中每个 (rep_id, f_r, Q) 计算时间步 T = round(duration_s * f_r)、"
            "展平单元数 T * Q，以及相对参考文本速率 text_rate_tps 的倍率 f_r/text_rate_tps 和 (f_r*Q)/text_rate_tps。"
        ),
        hint_en=(
            "For each (rep_id, f_r, Q) in _RATE_LADDER_SPECS, compute temporal_steps = int(round(duration_s * f_r)), "
            "flattened_units = temporal_steps * Q, ratio_temporal_vs_text = f_r / text_rate_tps, and "
            "ratio_flattened_vs_text = (f_r * Q) / text_rate_tps."
        ),
        expected_contract=(
            "Return dict[str, dict[str, int | float]] keyed by rep_id from _RATE_LADDER_SPECS, "
            "each containing temporal_steps, flattened_units, ratio_temporal_vs_text, ratio_flattened_vs_text."
        ),
    )


def todo_e01_04_attention_pairs(
    duration_s: float,
    rates_hz: list[float],
    d_model: int,
) -> dict[float, dict[str, int | float]]:
    """Compute sequence length ``N``, ``N^2`` attention pairs, and per-layer GFLOPs."""
    raise StudentTodoError(
        "E01-04",
        equation="Eq. 1-6",
        hint_zh=(
            "对每个帧率 f_r 计算序列长度 N = round(duration_s * f_r)、"
            "注意力对数 N^2，以及单层 QK^T+AV 浮点算力 (4 * N^2 * d_model) / 1e9 GFLOPs。"
        ),
        hint_en=(
            "For each rate_hz, compute seq_len = int(round(duration_s * rate_hz)), "
            "attn_pairs = seq_len ** 2, and per_layer_attn_gflops = (4.0 * attn_pairs * d_model) / 1e9."
        ),
        expected_contract=(
            "Return dict[float, dict[str, int | float]] keyed by rate_hz with keys "
            "seq_len, attn_pairs, and per_layer_attn_gflops."
        ),
    )


__all__ = [
    "StudentTodoError",
    "_RATE_LADDER_SPECS",
    "todo_e01_02_rate_ladder",
    "todo_e01_04_attention_pairs",
]
