"""Student TODO stubs for Chapter 5 hands-on micro-labs (package ch06; E05-01, E05-07).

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
    """Compute stepwise Shannon entropy, entropy-spike steps, and high-confidence loop steps.

    Inputs:
        probs: 2D float array of shape (T, V), per-step token probability distributions.
        tokens: Sequence of length T containing integer token IDs.
        low_entropy_ratio: Normalized entropy ceiling for low-entropy collapse (default 0.20).
        high_entropy_ratio: Normalized entropy floor for alignment-skip spikes (default 0.78).
        ngram_n: N-gram length for repetition checks (must satisfy 1 <= ngram_n <= ngram_window).
        ngram_window: Sliding window length in steps (default 8).
        ngram_repeat_thresh: Minimum occurrences in the window to flag a repeat (default 2).
        low_entropy_run: Minimum consecutive low-entropy steps for collapse (default 3).

    Returns:
        dict with keys:
            - entropies_nats: 1D float64 np.ndarray of shape (T,), stepwise entropy in nats.
            - max_entropy_nats: float, maximum entropy ln(V) for vocabulary size V.
            - entropy_spike_steps: list[int], 0-based step indices flagged as entropy spikes.
            - high_confidence_loop_steps: list[int], sorted step indices flagged as loops.

    Contracts:
        - Deterministic (no RNG); no internal rounding of floating-point outputs.
        - Numerical stability: natural-log entropy with floor eps = 1e-12 (skip entries <= eps).
    """
    raise StudentTodoError(
        "E05-01",
        equation="Ch 05 §5.1.3, Eq. (5-4), Eq. (5-6): stepwise Shannon entropy H_t in nats and normalized entropy H_t / ln(V)",
        hint_zh=(
            "参考第 5 章 §5.1.3 式 (5-4)。"
            "第一步：以自然对数计算每步香农熵（nats），对不大于下界 eps=1e-12 的概率项记 0 贡献，并除以 ln(V) 得到归一化熵。"
            "第二步：将归一化熵达到或超过 high_entropy_ratio（默认 0.78）的时间步记为熵峰步。"
            "第三步：追踪连续满足归一化熵不大于 low_entropy_ratio（默认 0.20）的步数，达到或超过 low_entropy_run（默认 3）后记为低熵锁定步。"
            "第四步：对每个可形成完整 n-gram 的时间步，在长度不超过 ngram_window 的最近滑窗内统计当前尾随 n-gram 的出现次数，达到 ngram_repeat_thresh（默认 2）则记为重复步。"
            "边界与回退：高置信循环步取重复步与低熵锁定步的升序交集；若交集为空，则回退返回重复步列表。无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 05 §5.1.3 Eq. (5-4). "
            "Step 1: Compute per-step natural-log Shannon entropy in nats using a clipping floor eps=1e-12 "
            "(ignore probability entries at or below eps), and normalize by ln(V). "
            "Step 2: Flag spike steps where normalized entropy is at or above high_entropy_ratio (default 0.78). "
            "Step 3: Track consecutive steps with normalized entropy at or below low_entropy_ratio (default 0.20), "
            "flagging steps once the streak reaches low_entropy_run (default 3). "
            "Step 4: For each step long enough to form a trailing ngram_n-gram, count its occurrences within the "
            "most recent ngram_window-step sliding window and flag steps reaching ngram_repeat_thresh (default 2). "
            "Boundary/fallback: return the sorted intersection of n-gram repeat steps and low-entropy collapse steps, "
            "falling back to the n-gram repeat steps if the intersection is empty. Deterministic (no RNG); do not round."
        ),
        expected_contract=(
            "dict with keys: entropies_nats (np.ndarray[T], float64), max_entropy_nats (float), "
            "entropy_spike_steps (list[int]), high_confidence_loop_steps (list[int])"
        ),
    )


def todo_e06_07_sway_grid(
    n_steps: int,
    *,
    sway_coef: float = -1.0,
) -> np.ndarray:
    """Construct an F5-TTS Sway Sampling flow-time grid on [0, 1].

    Inputs:
        n_steps: int >= 1, number of ODE integration steps (produces n_steps + 1 grid nodes).
        sway_coef: float in [-1.0, 2 / (pi - 2)], sway warp coefficient s (default -1.0).

    Returns:
        1D float64 np.ndarray of shape (n_steps + 1,) strictly increasing from 0.0 to 1.0.

    Contracts:
        - Deterministic (no RNG); no internal rounding.
        - Validate n_steps >= 1, monotonicity domain of sway_coef, exact endpoints 0.0 and 1.0,
          and strictly positive step increments across consecutive nodes.
    """
    raise StudentTodoError(
        "E05-07",
        equation="Ch 05 §5.2.3, Eq. (5-13)–(5-14): cosine sway warp f_sway(u; s) on uniform u in [0, 1]",
        hint_zh=(
            "参考第 5 章 §5.2.3 式 (5-13)–(5-14)。"
            "在区间 [0, 1] 上取 n_steps + 1 个等距节点 u，并施加余弦摇摆映射以重分配采样密度。"
            "当 s < 0 时，内部节点向初始噪声端 tau=0 加密；当 s = 0 时退化为均匀网格。"
            "边界约束：n_steps >= 1，s 需落在单调区间 [-1.0, 2/(pi-2)] 内，首尾端点须精确保持 0.0 与 1.0，且相邻节点严格递增。无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 05 §5.2.3 Eq. (5-13)–(5-14). "
            "Construct a uniform grid of n_steps + 1 nodes on [0, 1] and apply the cosine sway warp to redistribute density. "
            "Negative sway_coef concentrates interior nodes near tau=0, while s = 0 reduces to the uniform grid. "
            "Boundary contract: require n_steps >= 1, enforce the monotonicity domain s in [-1.0, 2/(pi-2)], "
            "preserve exact endpoints 0.0 and 1.0, and verify strictly increasing consecutive nodes. "
            "Deterministic (no RNG); do not round."
        ),
        expected_contract="1D float64 np.ndarray of shape (n_steps + 1,) spanning [0.0, 1.0]",
    )


__all__ = [
    "StudentTodoError",
    "todo_e06_01_entropy_loop_guard",
    "todo_e06_07_sway_grid",
]
