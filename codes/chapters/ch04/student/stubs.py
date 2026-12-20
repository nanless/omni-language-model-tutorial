"""Chapter 4 student micro-lab scaffolds (E04-02, E04-10, E04-16).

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
    """Build step-to-frame Delay grid ``(S, Q)`` and count causally ordered pairs."""
    raise StudentTodoError(
        "E04-02",
        equation="Eq. 4-5, Eq. 4-6",
        hint_zh=(
            "计算总步数 S = n_frames + max(delays)，初始化全 -1 的整数网格 grid (S, Q)；"
            "对每个码本 q，令 grid[delays[q] : delays[q] + n_frames, q] = arange(n_frames)；"
            "统计所有满足 q' < q 且 delays[q'] < delays[q] 的码本对数 covered_pairs，"
            "并设 all_causal = (covered_pairs == Q * (Q - 1) // 2)。"
        ),
        hint_en=(
            "Set S = n_frames + max(delays) and initialize an int array grid of shape (S, Q) filled with -1; "
            "for each codebook q assign grid[delays[q] : delays[q] + n_frames, q] = np.arange(n_frames); "
            "count pairs (q', q) with q' < q and delays[q'] < delays[q] as covered_pairs, "
            "and set all_causal = (covered_pairs == Q * (Q - 1) // 2)."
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
    """Apply 3D TMRoPE split-rotation across ``(s_t, s_h, s_w)`` frequency pairs."""
    raise StudentTodoError(
        "E04-10",
        equation="Eq. 4-20, Eq. 4-22",
        hint_zh=(
            "设 d_h = x.shape[-1]，计算逆频率 inv_freq = 1 / base**(arange(0, d_h, 2) / d_h)；"
            "按 mrope_section = (s_t, s_h, s_w) 拼接三段位置编号 (p_t, p_h, p_w) 得到 angles = pos_per_pair * inv_freq；"
            "对偶/奇索引分量分别应用二维正交旋转 (x_even*cos - x_odd*sin, x_even*sin + x_odd*cos)。"
        ),
        hint_en=(
            "Set d_h = x.shape[-1] and compute inv_freq = 1.0 / (base ** (np.arange(0, d_h, 2) / d_h)); "
            "concatenate full arrays of p_t, p_h, p_w with lengths (s_t, s_h, s_w) to form angles = pos_per_pair * inv_freq; "
            "rotate (even, odd) pairs by (cos(angles), sin(angles))."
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
    """Compute total KV-cache bytes for full GQA vs hybrid (full + linear state)."""
    raise StudentTodoError(
        "E04-16",
        equation="Eq. 4-23, Eq. 4-30",
        hint_zh=(
            "全注意力单层 KV 字节数为 2 * n_kv_heads * seq_len * head_dim * bytes_per_elem；"
            "线性注意力单层固定状态字节数为 linear_heads * dv * dk * linear_bytes；"
            "返回 (full_bytes, hybrid_bytes)。"
        ),
        hint_en=(
            "Per full-attention layer KV bytes = 2 * n_kv_heads * seq_len * head_dim * bytes_per_elem; "
            "per linear-attention layer constant state bytes = linear_heads * dv * dk * linear_bytes; "
            "return (n_layers * full_per_layer, full_attn_layers * full_per_layer + (n_layers - full_attn_layers) * lin_per_layer)."
        ),
        expected_contract="Return a 2-tuple of non-negative ints: (full_total_bytes, hybrid_total_bytes).",
    )


__all__ = [
    "StudentTodoError",
    "todo_e04_02_delay_grid_and_causality",
    "todo_e04_10_tmrope_3d_rotate",
    "todo_e04_16_hybrid_kv_bytes",
]
