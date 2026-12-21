"""Chapter 3 student micro-lab scaffolds (E03-03, E03-08, E03-11).

Zero imports from ``codes.chapters.ch03.core``.
"""
from __future__ import annotations

from typing import Any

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


def todo_e03_03_vq_ste_step(
    z_e: np.ndarray,
    codebook: np.ndarray,
    grad_output: np.ndarray,
    beta: float = 0.25,
) -> dict[str, Any]:
    """Compute VQ-VAE STE forward pass, codebook/commitment MSE, and commitment gradient.

    Args:
        z_e: Encoder latent vectors of shape ``(T, D)``, finite real ``float64``.
        codebook: Codebook embeddings of shape ``(V, D)``, finite real ``float64``.
        grad_output: Upstream task gradient of shape ``(T, D)``, finite real ``float64``.
            Retained for STE backward signature compatibility; not required in the returned dict.
        beta: Non-negative finite commitment loss weight (default ``0.25``).

    Returns:
        dict[str, Any]: Dictionary containing:
            - ``indices``: Nearest-codeword integer indices, shape ``(T,)``.
            - ``z_q``: Quantized latent vectors, shape ``(T, D)``.
            - ``z_q_ste``: Straight-through forward surrogate matching ``z_q`` numerically, shape ``(T, D)``.
            - ``loss_codebook``: Mean squared codebook loss over all ``T * D`` elements (``float``).
            - ``loss_commitment``: ``beta``-weighted mean squared commitment loss over all ``T * D`` elements (``float``).
            - ``grad_z_e_commit``: Analytical gradient of commitment loss w.r.t. ``z_e``, shape ``(T, D)``.
    """
    raise StudentTodoError(
        "E03-03",
        equation="Eq. (3-5)",
        hint_zh=(
            "按欧氏距离为每帧选择最近邻码字并构造数值等价于量化结果的直通估计（STE）前向替代；"
            "码本损失与承诺损失均对全部 T×D 个元素取均方误差（承诺损失乘以权重 beta），"
            "并对编码器输入 z_e 求承诺损失的解析梯度（判分将用中心有限差分核验精度）。"
            "注意 grad_output 仅用于保持 STE 反向签名兼容，返回字典无需包含任务梯度字段。"
        ),
        hint_en=(
            "Select each frame's nearest codeword by Euclidean distance and form a straight-through "
            "estimator (STE) forward surrogate numerically equal to the quantized vectors. "
            "Compute both codebook and commitment MSE averaged over all T * D elements (scaling "
            "commitment loss by beta), and derive the analytical gradient of commitment loss with "
            "respect to z_e (verified via central finite differences). "
            "grad_output is kept for STE backward signature compatibility and is not required in the returned dict."
        ),
        expected_contract=(
            "Return dict with keys: indices (T,), z_q (T, D), z_q_ste (T, D), "
            "loss_codebook (float), loss_commitment (float), grad_z_e_commit (T, D)."
        ),
    )


def todo_e03_08_rvq_loop(
    z: np.ndarray,
    codebooks: list[np.ndarray] | tuple[np.ndarray, ...],
    active_quantizers: int,
) -> dict[str, Any]:
    """Run residual vector quantization for ``active_quantizers`` stages.

    Args:
        z: Input continuous latent sequence of shape ``(T, D)``, finite real ``float64``.
        codebooks: Non-empty sequence of codebook arrays, each of shape ``(V_q, D)``,
            finite real ``float64``.
        active_quantizers: Number of leading quantizer stages to apply
            (``1 <= active_quantizers <= len(codebooks)``).

    Returns:
        dict[str, Any]: Dictionary containing:
            - ``indices``: Time-major codeword indices, integer array of shape ``(T, Q)``
              where ``Q = active_quantizers``.
            - ``stage_mse``: Per-stage residual MSE after each quantizer (``list[float]`` of length ``Q``).
            - ``stage_snr_db``: Per-stage cumulative SNR in dB (``list[float]`` of length ``Q``).
            - ``tokens_qt``: Codebook-major view of ``indices``, integer array of shape ``(Q, T)``.
    """
    raise StudentTodoError(
        "E03-08",
        equation="Eq. (3-12)",
        hint_zh=(
            "逐级对当前残差做欧氏最近邻量化，累加重建向量并从残差中扣除本级码字，"
            "确保前 k 级截断结果与完整链的第 k 级严格一致（要求 1 <= active_quantizers <= len(codebooks)）。"
            "每级记录残差 MSE 与分贝 SNR（信号功率与分母 MSE 均使用 1e-12 数值下限保护以避免除零），"
            "最后将索引矩阵从时间优先布局 (T, Q) 转换为码本优先布局 (Q, T)。"
        ),
        hint_en=(
            "Sequentially quantize the running residual against each active codebook using Euclidean "
            "nearest neighbors, accumulating the reconstruction and subtracting the chosen codeword so "
            "any prefix truncation matches the corresponding stage of a deeper chain "
            "(require 1 <= active_quantizers <= len(codebooks)). "
            "Record per-stage residual MSE and SNR in dB using a 1e-12 numerical floor on signal power "
            "and residual MSE to prevent division by zero, and transpose the index layout from "
            "time-major (T, Q) to codebook-major (Q, T)."
        ),
        expected_contract=(
            "Return dict with keys: indices (T, Q), stage_mse (list[float]), "
            "stage_snr_db (list[float]), tokens_qt (Q, T)."
        ),
    )


def todo_e03_11_codec_bitrate_bps(
    frame_rate_hz: float,
    codebook_sizes: list[int] | tuple[int, ...],
) -> float:
    """Compute theoretical discrete audio codec bitrate in bits per second (bps).

    Args:
        frame_rate_hz: Finite strictly positive codec frame rate in Hz.
        codebook_sizes: Non-empty sequence of integer codebook vocabulary sizes,
            each at least ``2``.

    Returns:
        float: Strictly positive theoretical bitrate in bps (exact base-2 entropy
            rate rather than fixed-width rounded-up bit packing).
    """
    raise StudentTodoError(
        "E03-11",
        equation="Eq. (3-11), Eq. (3-21)",
        hint_zh=(
            "理论码率由帧率乘以各激活码本的每帧信息比特数之和得到（对每个码本规模取以 2 为底的对数）。"
            "边界条件：frame_rate_hz 为有限正数，codebook_sizes 非空且每个词表规模为不小于 2 的整数；"
            "注意区分理论信息熵码率与工程定长打包所需的向上取整比特率。"
        ),
        hint_en=(
            "Theoretical bitrate equals the frame rate multiplied by the total bits per frame across "
            "all active codebooks (using exact base-2 logarithms of each vocabulary size). "
            "Validate that frame_rate_hz is finite and strictly positive and codebook_sizes is non-empty "
            "with every entry an integer >= 2; keep exact entropy rate distinct from ceiling-rounded "
            "fixed-width bit packing."
        ),
        expected_contract="Return a single strictly positive float representing bitrate in bps.",
    )


__all__ = [
    "StudentTodoError",
    "todo_e03_03_vq_ste_step",
    "todo_e03_08_rvq_loop",
    "todo_e03_11_codec_bitrate_bps",
]
