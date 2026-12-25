"""Chapter 17 student-facing zero-oracle-leakage micro-lab stubs (package ch16; E17-03, E17-08)."""
from __future__ import annotations

from typing import Any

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


def todo_e16_03_sigma_vae_encode(
    mu_clean: np.ndarray,
    c_sigma: float,
    rng: np.random.Generator,
    *,
    per_frame_random_scale: bool = True,
) -> dict[str, np.ndarray | float]:
    """Encode clean latent means with externalized sigma-VAE noise scale.

    Args:
        mu_clean: Clean encoder mean array of shape ``(..., D)`` (cast to
            ``float64``).
        c_sigma: Non-negative external noise standard-deviation scale. Raise
            ``ValueError`` if negative.
        rng: NumPy random generator (e.g., ``np.random.default_rng(seed)``) used
            for deterministic sampling.
        per_frame_random_scale: When ``True``, draw a random per-vector folded
            normal scale; when ``False``, use constant ``c_sigma``.

    Returns:
        Dictionary with keys:
          - ``z_noisy`` (``np.ndarray``, shape ``mu_clean.shape``, dtype ``float64``):
            Noisy latent sample.
          - ``sigma`` (``np.ndarray``, dtype ``float64``): Applied non-negative
            noise scale with shape ``(*mu.shape[:-1], 1)`` for ``ndim >= 2`` or
            ``mu.shape`` for 1D input.
          - ``signal_var`` (``float``): Centered variance of ``mu``.
          - ``noise_var`` (``float``): Uncentered mean squared perturbation of
            ``z_noisy - mu``.
          - ``latent_snr_db`` (``float``): Latent signal-to-noise ratio in dB.
          - ``capacity_bits_per_dim`` (``float``): Per-dimension Gaussian
            channel capacity in bits (``inf`` if ``noise_var == 0.0``).

    Contract:
        - Deterministic RNG draw order: Using the provided ``rng``, draw the
          unit standard-normal perturbation matching ``mu.shape`` FIRST. For
          arrays with at least 2 dimensions, broadcast one scalar scale across
          the last axis (trailing singleton dimension); for 1D arrays, match
          ``mu.shape``. When ``per_frame_random_scale`` is ``True``, draw the
          per-vector noise scale SECOND from a folded zero-mean normal with
          standard deviation ``c_sigma``; otherwise fill that shape with the
          constant ``c_sigma`` (``float64``).
        - Moment definitions (Eq. 17-1, 17-5, 17-26 to 17-27): Measure signal
          power using the **centered** variance of ``mu``, and noise power
          using the **uncentered** mean squared perturbation of ``z_noisy - mu``
          (do NOT use centered variance for the perturbation). Floor both
          ``noise_var`` and linear SNR at ``1e-12`` when converting to dB.
    """
    raise StudentTodoError(
        "E17-03",
        equation="Eq. (17-1), (17-5), (17-26)-(17-27)",
        hint_zh="严格固定 RNG 采样顺序：先按 mu.shape 采样标准正态扰动；再确定尺度形状（ndim >= 2 时末维置 1 广播，一维时与 mu 同形），当 per_frame_random_scale=True 时第二次采样零均值、标准差 c_sigma 的折叠正态幅度作为 sigma，否则填充常数 c_sigma。信号功率取 mu 的中心化方差，噪声功率取扰动 (z_noisy - mu) 的非中心化均方（勿用中心化方差），再按式 (17-1) 与 (17-5) 计算 SNR(dB)（底限 1e-12）与单维容量（noise_var 为 0 时返回 inf）。",
        hint_en="Preserve exact RNG draw order: draw the unit standard-normal perturbation with shape mu.shape FIRST; then determine the scale shape (trailing singleton axis for ndim >= 2, else mu.shape) and, if per_frame_random_scale is True, draw a folded zero-mean normal with std c_sigma SECOND (otherwise fill with constant c_sigma). Use centered variance for mu signal power and uncentered mean squared perturbation for noise power (NOT centered variance), floor noise_var and linear SNR at 1e-12 for dB, and compute Shannon capacity per dim per Eq. (17-1) and (17-5) (inf when noise_var is 0).",
        expected_contract="dict with keys: z_noisy (ndarray matching mu.shape, float64), sigma (ndarray broadcastable over last axis, float64), signal_var (float), noise_var (float), latent_snr_db (float), capacity_bits_per_dim (float)",
    )


def todo_e16_08_absorbing_mask_schedule(
    tau: float | np.ndarray,
    schedule: str = "linear",
) -> dict[str, np.ndarray | float]:
    """Compute absorbing discrete-diffusion survival alpha(tau), derivative, and ELBO weight.

    Args:
        tau: Scalar float or array of diffusion times strictly in ``(0, 1]``
            (cast to ``float64``). Raise ``ValueError`` if any value lies
            outside ``(0, 1]``.
        schedule: Schedule name in ``{"linear", "cosine", "cosine_sq"}``.
            Raise ``ValueError`` for unsupported names.

    Returns:
        Dictionary with keys ``alpha``, ``mask_prob``, ``alpha_prime``, and
        ``elbo_weight``. Each value is a Python ``float`` when ``tau`` is a
        scalar, or a ``float64`` ``np.ndarray`` matching ``tau.shape`` when
        ``tau`` is an array.

    Contract:
        - Implement survival probability, its time derivative, complement mask
          probability, and continuous-time ELBO unmasking hazard weight for
          ``linear``, ``cosine``, and ``cosine_sq`` schedules per Eq. (17-13)
          to (17-15).
        - Floor ``mask_prob`` at ``1e-12`` in the ELBO weight denominator to
          prevent division by zero near ``tau -> 0``.
    """
    raise StudentTodoError(
        "E17-08",
        equation="Eq. (17-13)-(17-15)",
        hint_zh="支持 linear、cosine 与 cosine_sq 三种吸收态调度，校验 tau 严格位于 (0, 1] 内。按式 (17-13)–(17-15) 返回存活概率、掩码概率、存活率导数与连续时间 ELBO 权重（分母掩码概率下限 1e-12）；标量输入返回 float，数组输入返回同形 float64 ndarray。",
        hint_en="Support linear, cosine, and cosine_sq absorbing schedules and validate tau in (0, 1]. Return survival probability, mask probability, survival derivative, and continuous-time ELBO hazard weight per Eq. (17-13)-(17-15) with mask_prob floored at 1e-12 in the denominator. Return Python floats for scalar tau and float64 ndarrays matching tau.shape for array tau.",
        expected_contract="dict with keys: alpha (float or float64 ndarray), mask_prob (float or float64 ndarray), alpha_prime (float or float64 ndarray), elbo_weight (float or float64 ndarray)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e16_03_sigma_vae_encode",
    "todo_e16_08_absorbing_mask_schedule",
]
