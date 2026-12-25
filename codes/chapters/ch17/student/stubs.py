"""Chapter 16 student-facing zero-oracle-leakage micro-lab stubs (package ch17; E16-02, E16-04)."""
from __future__ import annotations

import numpy as np

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:
    class StudentTodoError(NotImplementedError):
        """Raised when a student scaffold function has not been implemented yet."""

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
            super().__init__(
                f"TODO[{todo_id}] not implemented. {equation} | {hint_en} | contract: {expected_contract}"
            )


def todo_e17_02_compute_snr_db(
    clean: np.ndarray,
    distorted: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute global signal-to-noise ratio (dB) between clean and perturbed audio.

    Inputs:
      - ``clean``: real-valued ``np.ndarray``, any broadcast-free matching shape (flattened as float64).
      - ``distorted``: real-valued ``np.ndarray``, same element count as ``clean`` (flattened as float64).
      - ``eps``: positive float floor (default ``1e-12``) preventing ``log10(0)``.

    Returns:
      - Finite Python ``float`` scalar representing global SNR in decibels (dB).
      - Boundary: do not round internally; preserve full float64 precision.
    """
    raise StudentTodoError(
        "E16-02",
        equation="Eq. 16-4",
        hint_zh="按 Eq. 16-4，在浮点域上比较干净参考信号与扰动误差的全局平均能量比并转换为分贝刻度；分子与分母均须加入正数 eps 以防止静音或零误差边界触发 log10(0)。",
        hint_en="Following Eq. 16-4, convert the global mean-square energy ratio of clean signal to perturbation error into decibels; apply the positive eps floor to both numerator and denominator to handle silent or zero-error inputs safely.",
        expected_contract="inputs: clean/distorted real np.ndarray (equal size, cast to float64), eps > 0 float | output: finite Python float scalar (SNR in dB, unrounded)",
    )


def todo_e17_04_compute_min_tdcf(
    cm_scores: np.ndarray,
    cm_labels: np.ndarray,
    *,
    p_spoof: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    c_fa_spoof: float = 10.0,
    p_miss_asv: float = 0.05,
    p_fa_asv: float = 0.01,
    p_fa_spoof_asv: float = 0.20,
    pi_tar: float = 0.99,
) -> dict[str, float]:
    """Compute ASVspoof 2021 normalized minimum tandem Detection Cost Function (min-tDCF).

    Inputs:
      - ``cm_scores``: 1D real-valued ``np.ndarray`` shape ``(N,)`` (float64), higher = more bonafide.
      - ``cm_labels``: 1D binary integer/bool ``np.ndarray`` shape ``(N,)`` (``1`` = bonafide, ``0`` = spoof).
      - Keyword parameters: prior/cost/ASV error scalars in standard ASVspoof ranges (``float``).

    Label polarity & normalization convention (ASVspoof):
      - Trials with score >= threshold are accepted as bonafide.
      - ``pi_tar`` is conditioned on bonafide trials (so ``p_spoof`` and ``pi_tar`` do not sum to 1).
      - Retain the fixed ASV floor weight ``c0`` in both numerator and normalization denominator.

    Returns:
      - ``dict[str, float]`` with exact keys (all finite Python ``float``, unrounded):
        ``min_tdcf``, ``opt_threshold``, ``opt_p_miss_cm``, ``opt_p_fa_cm``,
        ``c0``, ``c1``, ``c2``, ``asv_floor``, ``eer``, ``auc``.
      - Boundaries: ``opt_p_miss_cm``, ``opt_p_fa_cm``, ``eer``, ``auc`` in ``[0.0, 1.0]``;
        ``min_tdcf >= asv_floor`` for non-negative costs.
    """
    raise StudentTodoError(
        "E16-04",
        equation="Eq. 16-5..16-8",
        hint_zh="按 Eq. 16-5..16-8 实现 ASVspoof 2021 串联检测代价：注意 cm_labels 极性为 1=bonafide、0=spoof（大于等于阈值判为 bonafide），且 pi_tar 是 bonafide 条件下的目标先验（与 p_spoof 之和不为 1）。分别推导固定 ASV 底噪项 c0 及 CM 漏检/误报权重 c1、c2，再以包含 c0 的默认串联代价归一化，扫描候选阈值求最小归一化代价及对应 EER 与 AUC。",
        hint_en="Implement ASVspoof 2021 normalized min-tDCF per Eq. 16-5..16-8: keep polarity 1=bonafide and 0=spoof (score >= threshold accepted as bonafide), and treat pi_tar as conditional on bonafide trials (p_spoof + pi_tar != 1). Derive the fixed ASV floor term c0 and CM miss/FA weights c1, c2, normalize by the default tandem cost including c0, sweep candidate thresholds for minimum normalized risk, and report EER and AUC.",
        expected_contract="inputs: cm_scores 1D float array (N,), cm_labels 1D binary array (N,) with 1=bonafide/0=spoof | output: dict[str, float] with exact keys {min_tdcf, opt_threshold, opt_p_miss_cm, opt_p_fa_cm, c0, c1, c2, asv_floor, eer, auc} (all finite Python float, unrounded; rates/eer/auc in [0, 1])",
    )


__all__ = [
    "StudentTodoError",
    "todo_e17_02_compute_snr_db",
    "todo_e17_04_compute_min_tdcf",
]
