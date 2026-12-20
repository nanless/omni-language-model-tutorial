"""Student TODO stubs for Chapter 6 hands-on micro-labs (E06-01, E06-07).

Rules:
- Each ``todo_*`` function raises ``StudentTodoError`` by default.
- Never import target solution functions from ``codes.chapters.ch06.core``.
- Do not hardcode oracle numeric outputs anywhere in this module.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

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
            parts = [f"[{todo_id}] Not implemented."]
            if equation:
                parts.append(f"Equation: {equation}.")
            if hint_en:
                parts.append(f"Hint: {hint_en}")
            super().__init__(" ".join(parts))


def todo_e06_01_entropy_loop_guard(
    probs: np.ndarray,
    tokens: Sequence[int],
    *,
    low_entropy_ratio: float = 0.20,
    high_entropy_ratio: float = 0.78,
    ngram_n: int = 2,
    ngram_window: int = 8,
    ngram_repeat_thresh: int = 2,
    low_entropy_run: int = 3,
) -> dict[str, Any]:
    """Compute stepwise Shannon entropy, entropy-spike steps, and high-confidence loop steps."""
    raise StudentTodoError(
        "E06-01",
        equation="H_t = -sum_v p_{t,v} * ln(p_{t,v}), H_max = ln(V), norm_h = H_t / H_max",
        hint_zh=(
            "使用安全下界 eps=1e-12（仅对 p > eps 项计入 p*ln(p)，否则为 0）计算每步自然对数香农熵 H_t（nats）"
            "与归一化熵 norm_h = H_t / ln(V)。"
            "熵峰步满足 norm_h[t] >= high_entropy_ratio（默认 0.78）；"
            "低熵锁定步需连续至少 low_entropy_run（默认 3）步满足 norm_h[t] <= low_entropy_ratio（默认 0.20）；"
            "n-gram 重复步为窗内 [max(0, t - ngram_window + 1), t - ngram_n + 2) 中当前 n-gram 出现次数 >= ngram_repeat_thresh（默认 2）的步；"
            "最终 high_confidence_loop_steps = sorted(set(ngram_loop_steps) & set(low_run_steps))，"
            "若交集为空则回退为 ngram_loop_steps。"
        ),
        hint_en=(
            "Compute per-step Shannon entropy H_t = -sum_v p_{t,v} ln(p_{t,v}) in nats using clipping floor eps=1e-12 "
            "(include p * ln(p) only where p > eps, else 0), H_max = ln(V), and norm_h = H_t / H_max. "
            "Flag spike steps where norm_h[t] >= high_entropy_ratio (default 0.78); "
            "flag low_run_steps where norm_h[t] <= low_entropy_ratio (default 0.20) for a consecutive streak >= low_entropy_run (default 3); "
            "flag ngram_loop_steps for t >= ngram_n - 1 where the trailing ngram_n-gram appears >= ngram_repeat_thresh (default 2) times "
            "in window starts [max(0, t - ngram_window + 1), t - ngram_n + 2). "
            "Set combined_loop = sorted(set(ngram_loop_steps) & set(low_run_steps)), "
            "with fallback: if not combined_loop: combined_loop = ngram_loop_steps."
        ),
        expected_contract=(
            "dict with keys: entropies_nats (np.ndarray[T]), max_entropy_nats (float), "
            "entropy_spike_steps (list[int]), high_confidence_loop_steps (list[int])"
        ),
    )


def todo_e06_07_sway_grid(
    n_steps: int,
    *,
    sway_coef: float = -1.0,
) -> np.ndarray:
    """Construct an F5-TTS Sway Sampling flow-time grid on [0, 1]."""
    raise StudentTodoError(
        "E06-07",
        equation="tau(u) = u + s * (cos((pi / 2) * u) - 1 + u),  u in linspace(0, 1, N + 1)",
        hint_zh=(
            "在均匀网格 u = linspace(0, 1, n_steps + 1) 上应用余弦摇摆映射函数，"
            "当 s < 0 时在 tau 接近 0 的初始噪声端加密采样点，并确保端点精确保持 0 与 1。"
        ),
        hint_en=(
            "Apply the cosine sway warp to uniform u = linspace(0, 1, n_steps + 1). "
            "Negative sway_coef concentrates interior nodes near tau=0 while preserving exact endpoints 0 and 1."
        ),
        expected_contract="1D float64 np.ndarray of length n_steps + 1 spanning [0.0, 1.0]",
    )


__all__ = [
    "StudentTodoError",
    "todo_e06_01_entropy_loop_guard",
    "todo_e06_07_sway_grid",
]
