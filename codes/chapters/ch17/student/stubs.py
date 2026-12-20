"""Chapter 17 student-facing zero-oracle-leakage micro-lab stubs (E17-02, E17-04)."""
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

    Used to evaluate psychoacoustically masked PGD perturbation budgets.
    """
    raise StudentTodoError(
        "E17-02",
        equation="Eq. 17-4",
        hint_zh="展平 clean 与 distorted 后计算均方功率 p_sig = mean(x^2) 与误差功率 p_err = mean((y-x)^2)，返回 10 * log10((p_sig + eps) / (p_err + eps))。",
        hint_en="Flatten clean and distorted arrays, compute p_sig = mean(x^2) and p_err = mean((y - x)^2), then return 10 * log10((p_sig + eps) / (p_err + eps)).",
        expected_contract="float scalar representing global SNR in decibels (dB)",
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

    Label polarity (ASVspoof convention):
      - ``cm_labels == 1`` denotes bonafide (higher score); ``cm_labels == 0`` denotes spoof.
      - Trials with ``score >= tau`` are accepted as bonafide.

    Conditional priors (note ``p_spoof=0.05`` and ``pi_tar=0.99`` do NOT sum to 1 because
    ``pi_tar`` is conditioned on bonafide trials):
      - ``p_tar = (1.0 - p_spoof) * pi_tar``
      - ``p_non = (1.0 - p_spoof) * (1.0 - pi_tar)``

    Tandem risk weights & normalization (retaining fixed ASV floor C0):
      - ``c0 = p_tar * c_miss * p_miss_asv + p_non * c_fa * p_fa_asv``
      - ``c1 = p_tar * c_miss * (1.0 - p_miss_asv) - p_non * c_fa * p_fa_asv``
      - ``c2 = p_spoof * c_fa_spoof * p_fa_spoof_asv``
      - ``tDCF_norm(tau) = (c0 + c1 * P_miss_cm(tau) + c2 * P_fa_cm(tau)) / (c0 + min(c1, c2))``
      - ``asv_floor = c0 / (c0 + min(c1, c2))``
    """
    raise StudentTodoError(
        "E17-04",
        equation="Eq. 17-5..17-8",
        hint_zh="cm_labels 极性为 1=bonafide、0=spoof（score >= tau 判定为 bonafide）。先算条件先验 p_tar = (1 - p_spoof) * pi_tar 与 p_non = (1 - p_spoof) * (1 - pi_tar)（注意 p_spoof 与 pi_tar 之和不为 1），再算 C0 = p_tar*c_miss*p_miss_asv + p_non*c_fa*p_fa_asv、C1 = p_tar*c_miss*(1-p_miss_asv) - p_non*c_fa*p_fa_asv、C2 = p_spoof*c_fa_spoof*p_fa_spoof_asv；归一化分母为 tdcf_default = C0 + min(C1, C2)，asv_floor = C0 / tdcf_default；扫描阈值取最小归一化代价，同时返回 EER 与 AUC。",
        hint_en="Label polarity: cm_labels == 1 is bonafide (0 = spoof), accepting score >= tau as bonafide. Compute conditional priors p_tar = (1 - p_spoof) * pi_tar and p_non = (1 - p_spoof) * (1 - pi_tar). Compute C0 = p_tar*c_miss*p_miss_asv + p_non*c_fa*p_fa_asv, C1 = p_tar*c_miss*(1 - p_miss_asv) - p_non*c_fa*p_fa_asv, C2 = p_spoof*c_fa_spoof*p_fa_spoof_asv, and denominator tdcf_default = C0 + min(C1, C2) with asv_floor = C0 / tdcf_default. Sweep thresholds for (P_miss_cm, P_fa_cm) and return min((C0 + C1*P_miss_cm + C2*P_fa_cm) / tdcf_default) along with EER and AUC.",
        expected_contract="dict with keys: min_tdcf, opt_threshold, opt_p_miss_cm, opt_p_fa_cm, c0, c1, c2, asv_floor, eer, auc (all float)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e17_02_compute_snr_db",
    "todo_e17_04_compute_min_tdcf",
]
