"""Chapter 6 student micro-lab scaffolds (package ch04; E06-02, E06-10, E06-16).

Zero imports from ``codes.chapters.ch04.core``.
"""
from __future__ import annotations

from typing import Sequence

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
            super().__init__(f"[{todo_id}] TODO ({equation}): {hint_en}")


def todo_e04_02_delay_grid_and_causality(
    n_frames: int,
    delays: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, int, bool]:
    """Build step-to-frame Delay grid ``(S, Q)`` and count causally ordered pairs.

    Args:
        n_frames: Positive integer number of audio frames ``T``.
        delays: Non-empty 1D sequence of ``Q`` non-negative integer delay offsets.

    Returns:
        tuple[np.ndarray, int, bool]: ``(grid, covered_pairs, all_causal)`` where:
            - ``grid``: Integer array of shape ``(S, Q)`` mapping each autoregressive step
              and codebook to its emitted frame index (or ``-1`` for BOS/padding).
            - ``covered_pairs``: Count of unordered codebook pairs ``(q', q)`` with
              ``q' < q`` whose delay offset strictly increases.
            - ``all_causal``: Whether every unordered codebook pair satisfies strict
              intra-frame causal ordering.
    """
    raise StudentTodoError(
        "E06-02",
        equation="Eq. (6-5), Eq. (6-6), Eq. (6-10)",
        hint_zh=(
            "在广义延迟调度中，总自回归步数由帧数与最大延迟偏移之和决定，网格中的无效/填充位置以 -1 标记；"
            "每个码本将其帧索引序列按各自的非负延迟偏移整体平移写入对应列。"
            "帧内因果性要求更粗粒度码本先于更细粒度码本发射：统计所有满足严格顺序条件的无序码本对数，"
            "并判断其是否覆盖了全部码本对。"
        ),
        hint_en=(
            "In a generalized Delay Pattern schedule, the total number of autoregressive steps equals the "
            "frame count plus the maximum delay offset, with padding/BOS positions marked by -1. "
            "Each codebook column holds its frame indices shifted by its non-negative delay offset. "
            "Check intra-frame causality by counting unordered codebook pairs where the coarser codebook "
            "emits strictly earlier than the finer one, and test whether all possible pairs are covered."
        ),
        expected_contract=(
            "Return (grid, covered_pairs, all_causal) where grid is an int ndarray of shape (S, Q), "
            "covered_pairs is int, and all_causal is bool."
        ),
    )


def todo_e04_10_tmrope_3d_rotate(
    x: np.ndarray,
    pos_3d: tuple[int | float, int | float, int | float],
    mrope_section: tuple[int, int, int] = (16, 24, 24),
    base: float = 10000.0,
) -> np.ndarray:
    """Apply 3D TMRoPE split-rotation across ``(s_t, s_h, s_w)`` frequency pairs.

    Args:
        x: Input tensor of shape ``(..., d_h)`` with finite real values and a positive
            even head dimension ``d_h``.
        pos_3d: Finite 3-tuple of coordinates ``(p_t, p_h, p_w)`` for time, height, and width.
        mrope_section: Three positive integers ``(s_t, s_h, s_w)`` whose sum equals ``d_h // 2``
            (default ``(16, 24, 24)`` for ``d_h = 128``).
        base: Finite positive rotary frequency base (default ``10000.0``).

    Returns:
        np.ndarray: ``float64`` array with the same shape as ``x`` after 3D rotary transformation.
    """
    raise StudentTodoError(
        "E06-10",
        equation="Eq. (6-20), Eq. (6-22)",
        hint_zh=(
            "按标准 RoPE 几何级数构造 d_h/2 个逆频率，并将频率对依次划分为时间、高度、宽度三段"
            "（各段长度之和须等于 d_h/2），分别乘以对应的三维坐标得到旋转角。"
            "对每个连续的偶/奇维度对施加二维正交旋转：当三轴坐标相等时应严格退化为 1D RoPE，"
            "且满足向量欧氏范数守恒与相对三维位移下的内积不变性。注意返回 float64 数组。"
        ),
        hint_en=(
            "Construct the d_h/2 standard RoPE inverse frequencies and partition the frequency pairs "
            "into three contiguous segments for time, height, and width (summing to d_h/2), multiplying "
            "each segment by its corresponding coordinate to obtain rotation angles. "
            "Apply a 2D orthogonal rotation to each consecutive even/odd coordinate pair so that equal "
            "axes degenerate identically to 1D RoPE, Euclidean norm is preserved, and inner products "
            "depend only on relative 3D offsets. Return a float64 array."
        ),
        expected_contract="Return a float64 ndarray with the same shape as x.",
    )


def todo_e04_16_hybrid_kv_bytes(
    n_layers: int,
    full_attn_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    bytes_per_elem: int,
    linear_heads: int,
    dk: int,
    dv: int,
    linear_bytes: int,
) -> tuple[int, int]:
    """Compute total KV-cache bytes for full GQA vs hybrid (full + linear state).

    Args:
        n_layers: Total number of Transformer layers (``>= 1``).
        full_attn_layers: Number of full-attention layers in the hybrid stack
            (``0 <= full_attn_layers <= n_layers``).
        n_kv_heads: Number of KV heads per full-attention layer (``>= 1``).
        head_dim: Per-head dimension for full attention (``>= 1``).
        seq_len: Context sequence length (``>= 0``).
        bytes_per_elem: Bytes per element in the full-attention KV cache (``>= 1``).
        linear_heads: Number of recurrent heads per linear-attention layer (``>= 0``).
        dk: Key state dimension per linear-attention head (``>= 0``).
        dv: Value state dimension per linear-attention head (``>= 0``).
        linear_bytes: Bytes per element in the linear-attention recurrent state (``>= 1``).

    Returns:
        tuple[int, int]: Non-negative integer pair ``(full_total_bytes, hybrid_total_bytes)``
            for batch size ``1``.
    """
    raise StudentTodoError(
        "E06-16",
        equation="Eq. (6-28), Eq. (6-29), Eq. (6-30)",
        hint_zh=(
            "以批大小 1 核算单层内存：全注意力 GQA 层需同时缓存 Key 与 Value，字节数随序列长度、"
            "KV 头数、头维度及元素字节宽线性增长；线性注意力层为每个头维护与序列长度无关的固定"
            "二维循环状态矩阵（按 linear_bytes 计宽）。"
            "对比全量采用全注意力的总字节数，以及保留 full_attn_layers 层全注意力、其余层采用线性状态时的总字节数。"
        ),
        hint_en=(
            "Compute per-layer memory at batch size 1: each full-attention GQA layer caches both Key "
            "and Value tensors scaling linearly with sequence length, KV head count, head dimension, "
            "and element byte width; each linear-attention layer holds a fixed per-head recurrent state "
            "matrix independent of sequence length (using linear_bytes per element). "
            "Compare the total bytes of an all-full-attention stack against a hybrid stack with "
            "full_attn_layers full layers and the remaining layers using linear state."
        ),
        expected_contract="Return a 2-tuple of non-negative ints: (full_total_bytes, hybrid_total_bytes).",
    )


__all__ = [
    "StudentTodoError",
    "todo_e04_02_delay_grid_and_causality",
    "todo_e04_10_tmrope_3d_rotate",
    "todo_e04_16_hybrid_kv_bytes",
]
