"""Chapter 0 student micro-lab scaffolds (E00-01, E00-04, E00-08).

Each ``todo_e00_XX_*`` function raises ``StudentTodoError`` until a learner fills in
the formula referenced in its hint. Zero imports from ``codes.chapters.ch00.core``.
"""
from __future__ import annotations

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


def todo_e00_01_pcm_sqnr_and_db(
    bits_low: int,
    bits_high: int,
    cf_db: float,
    ratio: float,
) -> tuple[float, float, float, float, float, float]:
    """Implement Eq. 0-2 and Eq. 0-3 for PCM SQNR and decibel conversion."""
    raise StudentTodoError(
        "E00-01",
        equation="Eq. 0-2, Eq. 0-3",
        hint_zh=(
            "满幅正弦量化信噪比 SQNR(B) = 20*log10(2)*B + 10*log10(3/2)；"
            "扣除峰均比惩罚后 SQNR_eff = SQNR(B) + 20*log10(sqrt(2)) - CF_dB；"
            "功率比转分贝用 10*log10(ratio)，幅值比转分贝用 20*log10(ratio)。"
        ),
        hint_en=(
            "Full-scale sinusoid SQNR(B) = 20*log10(2)*B + 10*log10(3/2); "
            "adjust for speech crest factor via SQNR_eff = SQNR(B) + 20*log10(sqrt(2)) - cf_db; "
            "power ratio in dB is 10*log10(ratio) while amplitude ratio in dB is 20*log10(ratio)."
        ),
        expected_contract=(
            "Return a 6-tuple of finite floats: "
            "(sqnr_low_full, sqnr_low_eff, sqnr_high_full, sqnr_high_eff, p_db, a_db)."
        ),
    )


def todo_e00_04_wola_envelope(
    win: np.ndarray,
    n_frames: int,
    hop: int,
) -> np.ndarray:
    """Compute the interior WOLA squared-window overlap-add sum ``W_2[n]``."""
    raise StudentTodoError(
        "E00-04",
        equation="Eq. 0-7, Eq. 0-8",
        hint_zh=(
            "构造长度 L = (n_frames - 1) * hop + W 的全零数组 sums；"
            "对每一帧起点 start = l * hop (l=0..n_frames-1) 累加 win**2；"
            "最后切片返回内部平稳段 sums[W:-W]。"
        ),
        hint_en=(
            "Allocate a zero array sums of length (n_frames - 1) * hop + len(win); "
            "for each frame start = l * hop (l = 0..n_frames-1) add win**2 onto sums[start:start+len(win)]; "
            "return the interior slice sums[len(win):-len(win)]."
        ),
        expected_contract=(
            "Return a 1D float64 ndarray of shape ((n_frames - 1) * hop - len(win),)."
        ),
    )


def todo_e00_08_causal_sdpa(
    q_mat: np.ndarray,
    k_mat: np.ndarray,
    v_mat: np.ndarray,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (optionally causal) scaled dot-product attention."""
    raise StudentTodoError(
        "E00-08",
        equation="Eq. 0-11, Eq. 0-12",
        hint_zh=(
            "计算 scores = (Q @ K^T) / sqrt(d_k)；若 causal=True，"
            "将严格上三角 (j > i) 设为 -inf 后再按行做稳定 softmax："
            "A = softmax(scores - max(scores, axis=-1, keepdims=True))；输出为 (A @ V, A)。"
        ),
        hint_en=(
            "Compute scores = (Q @ K.T) / sqrt(d_k); when causal is True, "
            "mask strictly upper-triangular entries (j > i) to -inf before applying "
            "row-wise max-shifted stable softmax; return (A @ V, A)."
        ),
        expected_contract=(
            "Return (attn_out, attn_w) as float64 ndarrays with shapes (T_q, d_v) and (T_q, T_k); "
            "rows of attn_w must sum to 1."
        ),
    )


__all__ = [
    "StudentTodoError",
    "todo_e00_01_pcm_sqnr_and_db",
    "todo_e00_04_wola_envelope",
    "todo_e00_08_causal_sdpa",
]
