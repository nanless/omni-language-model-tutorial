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
    """Compute symmetric CLAP InfoNCE contrastive loss and batch mutual-information lower bound.

    Inputs:
        audio_embeds: 2D float array of shape (B, D), batch of audio embeddings (B >= 1).
        text_embeds: 2D float array of shape (B, D), paired batch of text embeddings.
        temperature: Positive float softmax temperature T (default 0.10).

    Returns:
        dict with keys:
            - loss_a2t: float, audio-to-text cross-entropy loss in nats (>= 0.0).
            - loss_t2a: float, text-to-audio cross-entropy loss in nats (>= 0.0).
            - loss: float, symmetric mean of loss_a2t and loss_t2a in nats.
            - mi_lower_bound_nats: float, batch mutual-information lower bound ln(B) - loss.
            - similarity: 2D float64 np.ndarray of shape (B, B), cosine similarity matrix S.

    Contracts:
        - Deterministic (no RNG); no internal rounding of floating-point outputs.
        - Validate identical 2D shapes (B, D) with B >= 1 and strictly positive temperature.
        - Use numerically stable log-sum-exp shifting for softmax at small temperature, and
          clamp tiny negative floating-point artifacts on directional losses to 0.0.
    """
    raise StudentTodoError(
        "E07-01",
        equation="Ch 07 §7.1.1, Eq. (7-2)–(7-3): symmetric batch InfoNCE loss over cosine similarity logits and MI bound ln(B) - L",
        hint_zh=(
            "参考第 7 章 §7.1.1 式 (7-2)–(7-3)。"
            "先对音频与文本嵌入按行做 L2 单位化并形成 B×B 余弦相似度矩阵，再除以温度参数得到对数几率矩阵。"
            "分别沿行（音频检索文本）与沿列（文本检索音频）做数值稳定的 log-softmax（减最大值的 log-sum-exp 技巧），"
            "取对角正配对负对数概率的均值得到双向损失，求平均得对称损失，并以 ln(B) - L 估计单批互信息下界。"
            "边界约束：输入须为同形二维数组且 B >= 1，温度须为正；若浮点误差导致单向损失微负则截断至 0.0。无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 07 §7.1.1 Eq. (7-2)–(7-3). "
            "L2-normalize each audio and text embedding row to form the B×B cosine similarity matrix, then scale by 1/temperature to get logits. "
            "Use numerically stable log-sum-exp shifting along rows (audio-to-text) and columns (text-to-audio) to compute "
            "the mean negative log-probability of the paired diagonal entries; average both directional losses for the symmetric objective "
            "and compute the batch mutual-information lower bound ln(B) - L. "
            "Boundary contract: validate identical 2D shapes (B, D) with B >= 1 and temperature > 0; clamp tiny negative loss artifacts to 0.0. "
            "Deterministic (no RNG); do not round."
        ),
        expected_contract=(
            "dict with keys: loss_a2t (float), loss_t2a (float), loss (float), "
            "mi_lower_bound_nats (float), similarity (np.ndarray[B, B], float64)"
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
    """Compute naive vs. safety-subspace orthogonally ablated SARSteer refusal drifts.

    Inputs:
        h_harmful: 1D float array of shape (D,), harmful activation vector.
        h_benign: 1D float array of shape (D,), benign activation vector.
        v_refusal: 1D float array of shape (D,), raw refusal steering direction.
        safe_basis: 2D float array of shape (D, K_safe), column vectors spanning the safe subspace.
        eta: float, steering step size (default 1.0).

    Returns:
        dict with float keys:
            - naive_benign_safe_drift: float, L2 norm of naive steering component inside span(Q).
            - sar_benign_safe_drift: float, L2 norm of ablated steering component inside span(Q).

    Contracts:
        - Deterministic (no RNG); no internal rounding of floating-point outputs.
        - Use stabilizer eps = 1e-12 in both vector unit-normalization denominators.
        - Drift inside the orthonormalized safe subspace is sign-invariant with respect to
          the additive/subtractive steering sign convention.
    """
    raise StudentTodoError(
        "E07-16",
        equation="Ch 07 §7.5.4, Eq. (7-19): SARSteer orthogonal projection removing the safe-subspace component of the refusal direction",
        hint_zh=(
            "参考第 7 章 §7.5.4 式 (7-19)。"
            "将 safe_basis 视为列向量构成的 (D, K_safe) 安全子空间基，先正交化得到列正交基 Q。"
            "对拒答向量做单位化（分母加 1e-12 防除零），随后减去其在 span(Q) 上的正交投影并再次单位化（同样加 1e-12）。"
            "最后分别计算缩放步长 eta 后的朴素方向与正交消融方向在安全子空间 Q 内的 L2 投影范数作为漂移指标。"
            "边界约束：L2 漂移对加减号约定不敏感；无随机性且不做四舍五入。"
        ),
        hint_en=(
            "Follow Ch 07 §7.5.4 Eq. (7-19). "
            "Treat safe_basis of shape (D, K_safe) as column basis vectors spanning the safe subspace and orthonormalize it to obtain Q. "
            "Unit-normalize the refusal vector (adding eps = 1e-12 to the norm for stability), remove its orthogonal projection onto span(Q), "
            "and re-normalize the residual direction (again with eps = 1e-12). "
            "Report the L2 norm inside span(Q) of the eta-scaled naive unit direction versus the eta-scaled ablated direction. "
            "Boundary contract: L2 drift is invariant to steering sign convention; deterministic (no RNG); do not round."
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
