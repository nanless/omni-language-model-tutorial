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
    """Compute VQ-VAE STE forward pass, codebook/commitment MSE, and commitment gradient."""
    raise StudentTodoError(
        "E03-03",
        equation="Eq. 3-5",
        hint_zh=(
            "先求最近邻索引 indices 与码字 z_q；STE 前向替代为 z_q_ste = z_e + (z_q - z_e)；"
            "令 diff = z_e - z_q，码本损失 L_cb = mean(diff**2)，承诺损失 L_cmt = beta * mean(diff**2)；"
            "承诺损失对 z_e 的解析梯度为 (2 * beta / z_e.size) * diff。"
            "（参数 grad_output 仅为保持 STE 反向签名兼容性：grad_z_e_task = grad_output，本任务返回 dict 中不要求包含该字段。）"
        ),
        hint_en=(
            "Find nearest-neighbor indices and z_q; form STE surrogate z_q_ste = z_e + (z_q - z_e); "
            "with diff = z_e - z_q, compute loss_codebook = mean(diff**2), "
            "loss_commitment = beta * mean(diff**2), and grad_z_e_commit = (2 * beta / z_e.size) * diff. "
            "(grad_output is passed for STE backward signature compatibility: grad_z_e_task = grad_output; "
            "it is not required in the returned dict.)"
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
    """Run residual vector quantization for ``active_quantizers`` stages."""
    raise StudentTodoError(
        "E03-08",
        equation="Eq. 3-12",
        hint_zh=(
            "初始化 residual = z.copy(), z_hat = zeros_like(z)，信号功率 sig_pow = mean(z**2)；"
            "逐级对 residual 做最近邻量化得到 (idx_q, q_vec)，更新 residual -= q_vec, z_hat += q_vec；"
            "记录每级 MSE 与 10*log10(sig_pow / max(mse, 1e-12)) dB，最后用 swapaxes 将 indices 从 (T, Q) 转为 (Q, T)。"
        ),
        hint_en=(
            "Initialize residual = z.copy(), z_hat = zeros_like(z), and sig_pow = mean(z**2); "
            "for each stage q < active_quantizers, quantize residual against codebooks[q], update residual -= q_vec and z_hat += q_vec, "
            "record stage_mse and 10*log10(sig_pow / max(mse, 1e-12)), and swap indices axes from (T, Q) to (Q, T)."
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
    """Compute discrete audio codec bitrate ``R = f_r * sum_q log2(V_q)`` in bps."""
    raise StudentTodoError(
        "E03-11",
        equation="Eq. 3-11, Eq. 3-21",
        hint_zh=(
            "按公式 R = frame_rate_hz * sum(log2(V_q) for V_q in codebook_sizes) 计算比特率 (bps)；"
            "注意区分理论信息熵码率 log2(V_q) 与定长打包 ceil(log2(V_q))。"
        ),
        hint_en=(
            "Compute bitrate in bps as R = frame_rate_hz * sum(math.log2(V_q) for V_q in codebook_sizes). "
            "Keep exact log2 bits per frame distinct from fixed-width ceil(log2(V_q)) packing."
        ),
        expected_contract="Return a single strictly positive float representing bitrate in bps.",
    )


__all__ = [
    "StudentTodoError",
    "todo_e03_03_vq_ste_step",
    "todo_e03_08_rvq_loop",
    "todo_e03_11_codec_bitrate_bps",
]
