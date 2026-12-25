"""Student TODO stubs for Chapter 4 hands-on micro-labs (package ch05; E04-02, E04-13, E04-16).

Rules:
- Each ``todo_*`` function raises ``StudentTodoError`` by default.
- Never import target solution functions from ``codes.chapters.ch05.core``.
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


def todo_e05_02_ctc_prefix_marginal(
    log_probs: np.ndarray,
    *,
    blank: int = 0,
    beam_width: int = 4,
) -> dict[str, Any]:
    """Compare CTC greedy best-path decoding against prefix beam marginal search.

    Args:
        log_probs: Frame-level log-probabilities of shape ``(T, V)``, real ``float64``.
        blank: Token index reserved for the CTC blank symbol (default ``0``).
        beam_width: Positive integer beam size for prefix pruning (default ``4``).

    Returns:
        dict[str, Any]: Dictionary containing:
            - ``greedy_tokens``: Collapsed token IDs of the framewise argmax path (``list[int]``;
              empty list ``[]`` if all frames select blank).
            - ``greedy_best_path_prob``: Probability of that single argmax alignment (``float``).
            - ``beam_top_tokens``: Highest-probability collapsed prefix from beam search (``list[int]``).
            - ``beam_top_prob``: Marginal probability of the top prefix summed over its alignments (``float``).
    """
    raise StudentTodoError(
        "E04-02",
        equation="Eq. (4-1), Eq. (4-2)",
        hint_zh=(
            "贪心解码取每帧最大概率符号，折叠连续重复符号并剔除 blank 后得到单路径概率（全 blank 时返回空列表）。"
            "前缀束搜索需在对数域分别为每个折叠前缀维护以 blank 结尾与以 non-blank 结尾的对数概率："
            "重复发射相同非 blank 符号时，仅当其间被 blank 隔开才扩展前缀长度；"
            "用数值稳定的对数求和指数合并等价路径，每帧按总边缘对数概率截断至 beam_width，返回最优前缀及其概率。"
        ),
        hint_en=(
            "Greedy decoding picks the framewise argmax symbol, collapses consecutive repeats, drops "
            "blanks (returning [] for an all-blank path), and reports that single alignment's probability. "
            "Prefix beam search tracks blank-ending and non-blank-ending log-probabilities separately "
            "for each collapsed prefix in log space: repeating the last non-blank symbol only appends "
            "a new token when separated by a blank. Merge colliding paths with numerically stable "
            "log-sum-exp, prune to beam_width each frame, and return the top prefix and its marginal probability."
        ),
        expected_contract=(
            "dict with keys: greedy_tokens (list[int]), greedy_best_path_prob (float), "
            "beam_top_tokens (list[int]), beam_top_prob (float)"
        ),
    )


def todo_e05_13_laal_latency(
    delays: Sequence[float],
    *,
    src_len: float,
    ref_len: int,
) -> dict[str, float]:
    """Compute AL_hyp, AL_ref, and LAAL streaming translation latency metrics.

    Args:
        delays: Non-empty 1D sequence of finite, non-negative, non-decreasing emission
            delays (one per hypothesis token, length ``|y|``).
        src_len: Finite strictly positive source sequence length ``|x|``.
        ref_len: Positive integer reference translation length ``|y*|``.

    Returns:
        dict[str, float]: Dictionary with float keys ``al_hyp``, ``al_ref``, and ``laal``.
    """
    raise StudentTodoError(
        "E04-13",
        equation="Eq. (4-19)",
        hint_zh=(
            "确定截断步 tau 为首个满足已读入全部源序列（即延迟达到 src_len，判等容差 1e-12）的 1-based 目标索引；"
            "若始终未达则取假设序列总长。校验输入延迟有限、非负且单调非减，src_len > 0，ref_len >= 1。"
            "基于截至 tau 的平均滞后公式，分别代入假设长度率、参考长度率以及二者较大值对应的长度率，"
            "得到 al_hyp、al_ref 与 laal。"
        ),
        hint_en=(
            "Find the 1-based cutoff index tau at the first token whose delay reaches src_len "
            "(using a 1e-12 tolerance), or fall back to the full hypothesis length if never reached. "
            "Validate that delays are finite, non-negative, and non-decreasing, src_len > 0, and ref_len >= 1. "
            "Evaluate average lagging up to tau under the hypothesis length rate, reference length rate, "
            "and their maximum length rate to obtain al_hyp, al_ref, and laal."
        ),
        expected_contract="dict with float keys: al_hyp, al_ref, laal",
    )


def todo_e05_16_pit_bce(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    eps: float = 1e-7,
) -> dict[str, Any]:
    """Compute fixed-order BCE and permutation-invariant training (PIT) BCE for S speakers.

    Args:
        probs: Predicted speaker activity probabilities of shape ``(T, S)`` (speakers on axis 1),
            real ``float64`` with ``S <= 6``.
        targets: Binary ground-truth labels of shape ``(T, S)``, matching ``probs``.
        eps: Small clipping margin keeping probabilities strictly inside ``(0, 1)``
            (default ``1e-7``).

    Returns:
        dict[str, Any]: Dictionary containing:
            - ``fixed_order_loss``: Mean BCE under the identity speaker ordering (``float``).
            - ``pit_loss``: Minimum mean BCE across all ``S!`` speaker permutations (``float``).
            - ``best_permutation``: Winning permutation as ``list[int]`` of length ``S``.
            - ``loss_gap``: Difference ``fixed_order_loss - pit_loss`` (``float``).
    """
    raise StudentTodoError(
        "E04-16",
        equation="Eq. (4-23)",
        hint_zh=(
            "输入 probs 与 targets 形状均为 (T, S)（扬声器通道位于第 1 轴，精确枚举支持 S <= 6）。"
            "先将预测概率裁剪至闭区间 [eps, 1 - eps]（默认 eps=1e-7）以防对数发散，"
            "计算恒等通道顺序下的平均二元交叉熵；再按字典序遍历全部 S! 种扬声器通道置换，"
            "采用严格小于号（<）更新最小损失与最佳置换（确保平局时保留字典序最前者），"
            "最后返回固定顺序损失、PIT 最小损失、最佳置换及二者之差。"
        ),
        hint_en=(
            "Both probs and targets have shape (T, S) with speakers on axis 1 (exact enumeration supports S <= 6). "
            "Clip predicted probabilities to [eps, 1 - eps] (default eps=1e-7) to avoid log singularities, "
            "and compute the mean binary cross-entropy under the identity speaker order. "
            "Traverse all S! speaker channel permutations in lexicographic order, updating the minimum "
            "loss and best permutation with strict `<` so ties keep the earliest permutation. "
            "Return the fixed-order loss, minimum PIT loss, best permutation, and fixed-minus-PIT gap."
        ),
        expected_contract=(
            "dict with keys: fixed_order_loss (float), pit_loss (float), "
            "best_permutation (list[int]), loss_gap (float)"
        ),
    )


__all__ = [
    "StudentTodoError",
    "todo_e05_02_ctc_prefix_marginal",
    "todo_e05_13_laal_latency",
    "todo_e05_16_pit_bce",
]
