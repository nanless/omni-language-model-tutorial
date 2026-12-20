"""Student TODO stubs for Chapter 5 hands-on micro-labs (E05-02, E05-13, E05-16).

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
    """Compare CTC greedy best-path decoding against prefix beam marginal search."""
    raise StudentTodoError(
        "E05-02",
        equation="P(y|x) = sum_{pi in B^{-1}(y)} prod_t P(pi_t | x)",
        hint_zh=(
            "先在每帧取 argmax 并在折叠重复符号与 blank 后计算单路径概率；"
            "再使用前缀束搜索维护每个折叠前缀的 blank 与 non-blank 结尾概率，"
            "按 logsumexp 合并同前缀路径后返回 Top-1 序列及概率。"
        ),
        hint_en=(
            "First run framewise argmax decoding and collapse repeats and blanks for the greedy path. "
            "Then maintain blank-ending and non-blank-ending probabilities per collapsed prefix in a beam, "
            "merging equivalent paths via logsumexp to return the top prefix and its marginal probability."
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
    """Compute AL_hyp, AL_ref, and LAAL streaming translation latency metrics."""
    raise StudentTodoError(
        "E05-13",
        equation=(
            "AL(d, tau, L) = (1/tau) * sum_{t=1}^{tau} (d_t - (t-1)/gamma), "
            "LAAL = (1/tau) * sum_{t=1}^{tau} (d_t - (t-1)/gamma_star) with gamma_star = max(|y|, |y*|) / |x|"
        ),
        hint_zh=(
            "计算截断步数 tau = min{t : d_t >= |x|}（若全部未达则取 len(d)），"
            "分别以 gamma_hyp = |y|/|x|、gamma_ref = |y*|/|x| 以及 "
            "gamma_star = max(|y|, |y*|)/|x| 计算延迟均值。"
        ),
        hint_en=(
            "Find cutoff tau = first 1-based index with d_t >= src_len (or len(delays) if never reached). "
            "Evaluate average lagging using gamma_hyp = |y|/src_len, gamma_ref = ref_len/src_len, "
            "and gamma_star = max(|y|, ref_len)/src_len."
        ),
        expected_contract="dict with float keys: al_hyp, al_ref, laal",
    )


def todo_e05_16_pit_bce(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    eps: float = 1e-7,
) -> dict[str, Any]:
    """Compute fixed-order BCE and permutation-invariant training (PIT) BCE for S speakers."""
    raise StudentTodoError(
        "E05-16",
        equation="L_PIT = min_{pi in S_S} mean_{t, s} BCE(p_{t, pi(s)}, y_{t, s})",
        hint_zh=(
            "输入 probs 与 targets 形状均为 (T, S)（扬声器通道在第 1 轴）。"
            "先将 probs 裁剪到 [eps, 1 - eps]（默认 eps=1e-7）并计算固定顺序平均二元交叉熵；"
            "再按字典序遍历 itertools.permutations(range(S))，使用严格小于 `<` 更新最优损失与最佳置换，"
            "并返回 fixed_order_loss、pit_loss、best_permutation 与 loss_gap = fixed_order_loss - pit_loss。"
        ),
        hint_en=(
            "Input probs and targets both have shape (T, S) with speakers on axis 1. "
            "Clip probs to [eps, 1 - eps] (default eps=1e-7) and compute mean binary cross-entropy "
            "for the identity order. Iterate over itertools.permutations(range(S)) in lexicographic order, "
            "updating the best permutation with strict `<` on BCE(probs[:, list(perm)], targets), "
            "and return fixed_order_loss, pit_loss, best_permutation, and loss_gap = fixed_order_loss - pit_loss."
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
