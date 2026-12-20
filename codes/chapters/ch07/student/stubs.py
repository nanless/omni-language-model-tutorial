"""Student TODO stubs for Chapter 7 hands-on micro-labs (E07-01, E07-16).

Rules:
- Each ``todo_*`` function raises ``StudentTodoError`` by default.
- Never import target solution functions from ``codes.chapters.ch07.core``.
- Do not hardcode oracle numeric outputs anywhere in this module.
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
            parts = [f"[{todo_id}] Not implemented."]
            if equation:
                parts.append(f"Equation: {equation}.")
            if hint_en:
                parts.append(f"Hint: {hint_en}")
            super().__init__(" ".join(parts))


def todo_e07_01_symmetric_infonce(
    audio_embeds: np.ndarray,
    text_embeds: np.ndarray,
    *,
    temperature: float = 0.10,
) -> dict[str, Any]:
    """Compute symmetric CLAP InfoNCE contrastive loss and batch mutual-information lower bound."""
    raise StudentTodoError(
        "E07-01",
        equation=(
            "S = (A_norm @ T_norm.T), L_a2t = mean(-log_softmax(S/T, axis=1)[i,i]), "
            "L_t2a = mean(-log_softmax(S/T, axis=0)[i,i]), L = 0.5*(L_a2t + L_t2a)"
        ),
        hint_zh=(
            "先对音频与文本向量做 L2 归一化并计算相似度矩阵 S；分别沿行与列做数值稳定的 "
            "log-softmax 得到双向交叉熵损失 L_a2t、L_t2a，平均得对称损失 L，"
            "并计算单批互信息下界 log(B) - L。"
        ),
        hint_en=(
            "L2-normalize both embedding matrices and form the cosine similarity matrix S. "
            "Apply numerically stable log-softmax along rows (a2t) and columns (t2a), average the two "
            "cross-entropy losses, and compute the batch mutual-information lower bound ln(B) - L."
        ),
        expected_contract=(
            "dict with keys: loss_a2t (float), loss_t2a (float), loss (float), "
            "mi_lower_bound_nats (float), similarity (np.ndarray[B, B])"
        ),
    )


def todo_e07_16_sarsteer_projection(
    h_harmful: np.ndarray,
    h_benign: np.ndarray,
    v_refusal: np.ndarray,
    safe_basis: np.ndarray,
    *,
    eta: float = 1.0,
) -> dict[str, float]:
    """Compute naive vs. safety-subspace orthogonally ablated SARSteer refusal drifts."""
    raise StudentTodoError(
        "E07-16",
        equation=(
            "vr_unit = v_refusal / (||v_refusal||_2 + 1e-12), "
            "v_perp = vr_unit - Q @ (Q.T @ vr_unit), "
            "u = v_perp / (||v_perp||_2 + 1e-12), h_tilde = h + eta * u"
        ),
        hint_zh=(
            "safe_basis 形状为 (D, K_safe)（每列为一个安全子空间基向量），通过 QR 分解得到列正交基 Q。"
            "先将 v_refusal 单位化得到 vr_unit = v_refusal / (norm(v_refusal) + 1e-12)；"
            "再做正交投影 v_perp = vr_unit - Q @ (Q.T @ vr_unit) 并重新单位化 u = v_perp / (norm(v_perp) + 1e-12)。"
            "安全子空间内的良性漂移定义为 naive_benign_safe_drift = ||Q.T @ (eta * vr_unit)||_2 "
            "与 sar_benign_safe_drift = ||Q.T @ (eta * u)||_2。"
        ),
        hint_en=(
            "safe_basis has shape (D, K_safe) with column basis vectors; orthonormalize via Q, _ = np.linalg.qr(safe_basis). "
            "First unit-normalize vr_unit = v_refusal / (norm(v_refusal) + 1e-12), "
            "then project out the safe-subspace component v_perp = vr_unit - Q @ (Q.T @ vr_unit) and re-normalize "
            "u = v_perp / (norm(v_perp) + 1e-12). "
            "Compute drift inside span(Q) as naive_benign_safe_drift = ||Q.T @ (eta * vr_unit)||_2 "
            "and sar_benign_safe_drift = ||Q.T @ (eta * u)||_2. "
            "(h_tilde = h + eta * u uses the same sign convention as core; L2 drift is sign-invariant.)"
        ),
        expected_contract=(
            "dict with float keys: naive_benign_safe_drift, sar_benign_safe_drift"
        ),
    )


__all__ = [
    "StudentTodoError",
    "todo_e07_01_symmetric_infonce",
    "todo_e07_16_sarsteer_projection",
]
