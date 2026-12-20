"""Chapter 16 student-facing zero-oracle-leakage micro-lab stubs (E16-03, E16-08)."""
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

    Exact RNG draw order & shape convention:
      1. ``mu = np.asarray(mu_clean, dtype=np.float64)``.
      2. Draw ``eps = rng.standard_normal(mu.shape)`` FIRST.
      3. ``scale_shape = (*mu.shape[:-1], 1) if mu.ndim >= 2 else mu.shape``.
      4. If ``per_frame_random_scale`` is True, draw
         ``sigma = np.abs(rng.normal(0.0, c_sigma, size=scale_shape))`` SECOND;
         otherwise ``sigma = np.full(scale_shape, c_sigma, dtype=np.float64)``.
      5. ``z_noisy = mu + sigma * eps``.

    Exact moment definitions:
      - Centered signal variance: ``signal_var = float(np.var(mu))``
      - Uncentered noise second moment: ``noise_var = float(np.mean((z_noisy - mu) ** 2))``
        (NOT ``np.var(z_noisy - mu)``)
      - ``snr = signal_var / max(noise_var, 1e-12)``
      - ``latent_snr_db = 10.0 * math.log10(max(snr, 1e-12))``
      - ``capacity_bits_per_dim = 0.5 * math.log2(1.0 + snr) if noise_var > 0.0 else float("inf")``
    """
    raise StudentTodoError(
        "E16-03",
        equation="Eq. 16-5",
        hint_zh="严格按顺序采样：先 eps = rng.standard_normal(mu.shape)，再定义 scale_shape = (*mu.shape[:-1], 1)（若 mu.ndim >= 2 否则 mu.shape）；当 per_frame_random_scale=True 时采样 sigma = np.abs(rng.normal(0.0, c_sigma, size=scale_shape))，否则为常值 c_sigma。信号方差用中心化 np.var(mu)，噪声方差用非中心化二阶矩 np.mean((z_noisy - mu) ** 2)（勿用 np.var），再计算 SNR(dB) 与 0.5*log2(1+SNR)。",
        hint_en="Draw RNG in exact order: first eps = rng.standard_normal(mu.shape), then set scale_shape = (*mu.shape[:-1], 1) if mu.ndim >= 2 else mu.shape; if per_frame_random_scale is True draw sigma = np.abs(rng.normal(0.0, c_sigma, size=scale_shape)) else constant np.full(scale_shape, c_sigma, dtype=np.float64). Use centered signal_var = float(np.var(mu)) and uncentered noise_var = float(np.mean((z_noisy - mu) ** 2)) (NOT np.var), then snr = signal_var / max(noise_var, 1e-12), latent_snr_db = 10.0 * log10(max(snr, 1e-12)), and capacity_bits_per_dim = 0.5 * log2(1.0 + snr) if noise_var > 0 else inf.",
        expected_contract="dict with keys: z_noisy (ndarray), sigma (ndarray), signal_var (float), noise_var (float), latent_snr_db (float), capacity_bits_per_dim (float)",
    )


def todo_e16_08_absorbing_mask_schedule(
    tau: float | np.ndarray,
    schedule: str = "linear",
) -> dict[str, np.ndarray | float]:
    """Compute absorbing discrete-diffusion survival alpha(tau), derivative, and ELBO weight.

    Supports schedule in {"linear", "cosine", "cosine_sq"} for tau in (0, 1].
    """
    raise StudentTodoError(
        "E16-08",
        equation="Eq. 16-13..16-14",
        hint_zh="实现 linear (1-tau)、cosine (cos(pi/2*tau)) 与 cosine_sq (cos^2(pi/2*tau)) 的存活概率 alpha、导数 alpha_prime、掩码概率 1-alpha 及 ELBO 权重 -alpha_prime/(1-alpha)。",
        hint_en="Compute survival alpha, derivative alpha_prime, mask_prob = 1 - alpha, and elbo_weight = -alpha_prime / max(mask_prob, 1e-12) for linear, cosine, and cosine_sq schedules on tau in (0, 1].",
        expected_contract="dict with keys: alpha (float or ndarray), mask_prob (float or ndarray), alpha_prime (float or ndarray), elbo_weight (float or ndarray)",
    )


__all__ = [
    "StudentTodoError",
    "todo_e16_03_sigma_vae_encode",
    "todo_e16_08_absorbing_mask_schedule",
]
