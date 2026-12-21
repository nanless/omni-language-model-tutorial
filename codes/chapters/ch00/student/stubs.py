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
    """Implement Eq. 0-2 and Eq. 0-3 for PCM SQNR and decibel conversion.

    Args:
        bits_low: Lower uniform-PCM bit depth (positive int).
        bits_high: Higher uniform-PCM bit depth (positive int).
        cf_db: Speech crest factor in dB (finite float).
        ratio: Strictly positive linear ratio (finite float) to express in power/amplitude dB.

    Returns:
        6-tuple of finite Python floats:
        ``(sqnr_low_full, sqnr_low_eff, sqnr_high_full, sqnr_high_eff, p_db, a_db)``.
    """
    raise StudentTodoError(
        "E00-01",
        equation="Eq. 0-2, Eq. 0-3",
        hint_zh=(
            "按式 (0-2) 计算均匀量化满幅正弦的理论 SQNR（每增加 1 bit 提升约 6.02 dB，"
            "并含正弦波相对均匀噪声的峰均比常数项）；"
            "换算实际语音有效 SQNR 时需扣除语音峰均比相对于满幅正弦峰均比（约 3.01 dB）的余量惩罚。"
            "按式 (0-3) 区分功率比与幅值比的分贝系数（功率为幅值平方）。"
        ),
        hint_en=(
            "Use Eq. (0-2) for theoretical full-scale sinusoid SQNR of uniform B-bit PCM "
            "(per-bit amplitude doubling plus the sinusoid-vs-uniform-noise constant term). "
            "To obtain effective speech SQNR, adjust by the headroom gap between a full-scale "
            "sinusoid crest factor (~3.01 dB) and ``cf_db``. "
            "Use Eq. (0-3) for power vs. amplitude decibel conversion (power scales as amplitude squared)."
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
    """Compute the interior WOLA squared-window overlap-add sum ``W_2[n]``.

    Args:
        win: 1D float64 analysis/synthesis window of shape ``(W,)``.
        n_frames: Number of overlapping frames (positive int).
        hop: Frame hop size in samples (positive int).

    Returns:
        1D float64 ndarray of shape ``((n_frames - 1) * hop - W,)`` containing the
        interior steady-state squared-window envelope after trimming the leading and
        trailing boundary transients of length ``W``.
    """
    raise StudentTodoError(
        "E00-04",
        equation="Eq. 0-7, Eq. 0-8: W_2[n] = sum_{l=0}^{N_frames-1} w^2[n - l*H]",
        hint_zh=(
            "按式 (0-8) 计算分析与合成双重加窗后的平方窗重叠相加包络 W_2[n]："
            "完整支撑区间涵盖全部 n_frames 帧按步长 hop 平移后的总长度，"
            "并在返回前剔除首尾各一个窗长 W 的非平稳边界段。"
        ),
        hint_en=(
            "Evaluate the WOLA squared-window overlap-add sum W_2[n] from Eq. (0-8) across "
            "the full span covered by ``n_frames`` shifts of stride ``hop``, then exclude "
            "the leading and trailing boundary transients of width ``W`` to return only the "
            "interior steady-state region."
        ),
        expected_contract=(
            "Return a 1D float64 ndarray of shape ((n_frames - 1) * hop - W,)."
        ),
    )


def todo_e00_08_causal_sdpa(
    q_mat: np.ndarray,
    k_mat: np.ndarray,
    v_mat: np.ndarray,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (optionally causal) scaled dot-product attention.

    Args:
        q_mat: Query matrix, 2D float64 ndarray of shape ``(T_q, d_k)``.
        k_mat: Key matrix, 2D float64 ndarray of shape ``(T_k, d_k)``.
        v_mat: Value matrix, 2D float64 ndarray of shape ``(T_k, d_v)``.
        causal: If True, forbid query position ``i`` from attending to future keys ``j > i``.

    Returns:
        Tuple ``(attn_out, attn_w)`` of float64 ndarrays with shapes ``(T_q, d_v)``
        and ``(T_q, T_k)``; each row of ``attn_w`` sums to 1 and strictly upper-triangular
        entries are 0 when ``causal=True``.
    """
    raise StudentTodoError(
        "E00-08",
        equation="Eq. 0-11, Eq. 0-12",
        hint_zh=(
            "按式 (0-11) 对查询与键的内积做 1/sqrt(d_k) 缩放；"
            "当 causal=True 时，在归一化前屏蔽严格上三角的未来位置（j > i）；"
            "对每一行先减去该行最大值以保证指数运算数值稳定，再归一化得到注意力权重并加权聚合值向量。"
        ),
        hint_en=(
            "Scale query-key inner products by the inverse square root of the key dimension "
            "(Eq. 0-11). When ``causal=True``, mask strictly upper-triangular future positions "
            "(j > i) to negative infinity before normalization. Apply row-wise max-shifted "
            "softmax for numerical stability, then form the weighted combination of value rows."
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
