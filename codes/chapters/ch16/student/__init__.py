"""Chapter 16 student micro-lab registry (E16-03, E16-08)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

from . import stubs

try:
    from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
except ImportError:
    StudentTodoError = stubs.StudentTodoError

    @dataclass(frozen=True)
    class ParamSpec:
        name: str
        kind: str
        default: Any
        min_val: float | None = None
        max_val: float | None = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., Any]
        ref_param_fn: Callable[..., Any] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _assemble_e16_03(encode_fn: Callable[..., dict[str, Any]], *, c_sigma: float = 0.35) -> dict[str, Any]:
    from codes.chapters.ch16.core.continuous_ar_vae import continuous_ar_exposure_bias_rollout

    t_roll, d_roll = 120, 8
    t_vec = np.linspace(0.0, 4.0 * math.pi, t_roll)[:, None]
    z_clean = np.sin(t_vec + np.linspace(0.0, 1.5, d_roll)[None, :])
    r_no_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.0, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_opt_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=c_sigma, step_noise_std=0.035, n_trials=40, seed=1503
    )
    r_huge_sig = continuous_ar_exposure_bias_rollout(
        z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=2.0, step_noise_std=0.035, n_trials=40, seed=1503
    )
    sv_enc = encode_fn(z_clean, c_sigma=c_sigma, rng=np.random.default_rng(15031))
    return {
        "critical_sigma_min": round(float(r_no_sig["critical_sigma_min"]), 4),
        "no_sigma_lambda_cl": round(float(r_no_sig["lambda_closed_loop"]), 4),
        "no_sigma_final_rms": round(float(r_no_sig["final_rms"]), 4),
        "opt_sigma_lambda_cl": round(float(r_opt_sig["lambda_closed_loop"]), 4),
        "opt_sigma_final_rms": round(float(r_opt_sig["final_rms"]), 4),
        "huge_sigma_capacity_bits_per_dim": round(float(r_huge_sig["capacity_bits_per_dim"]), 4),
        "sigma_vae_sample_snr_db": round(float(sv_enc["latent_snr_db"]), 3),
    }


def _run_e16_03_student(*, c_sigma: float = 0.35) -> dict[str, Any]:
    return _assemble_e16_03(stubs.todo_e16_03_sigma_vae_encode, c_sigma=c_sigma)


def _run_e16_03_ref(*, c_sigma: float = 0.35) -> dict[str, Any]:
    from codes.chapters.ch16.core.continuous_ar_vae import sigma_vae_encode

    return _assemble_e16_03(sigma_vae_encode, c_sigma=c_sigma)


def _assemble_e16_08(
    sched_fn: Callable[..., dict[str, Any]],
    *,
    tau: float = 0.25,
    schedule: str = "linear",
) -> dict[str, Any]:
    from codes.chapters.ch16.core.absorbing_mdlm_block import absorbing_forward_corrupt

    lin_025 = sched_fn(tau, schedule=schedule)
    cos_025 = sched_fn(tau, schedule="cosine")
    cos_050 = sched_fn(0.50, schedule="cosine")
    rng8 = np.random.default_rng(1508)
    x0_big = rng8.integers(0, 16, size=20000)
    _, is_m_lin = absorbing_forward_corrupt(x0_big, tau=0.40, mask_id=16, rng=rng8, schedule=schedule)
    _, is_m_cos = absorbing_forward_corrupt(x0_big, tau=0.50, mask_id=16, rng=rng8, schedule="cosine")
    return {
        "linear_tau025_weight": round(float(lin_025["elbo_weight"]), 4),
        "cosine_tau025_mask_prob": round(float(cos_025["mask_prob"]), 4),
        "cosine_tau025_weight": round(float(cos_025["elbo_weight"]), 4),
        "cosine_tau050_mask_prob": round(float(cos_050["mask_prob"]), 4),
        "empirical_mask_rate_lin040": round(float(np.mean(is_m_lin)), 4),
        "empirical_mask_rate_cos050": round(float(np.mean(is_m_cos)), 4),
    }


def _run_e16_08_student(*, tau: float = 0.25, schedule: str = "linear") -> dict[str, Any]:
    return _assemble_e16_08(stubs.todo_e16_08_absorbing_mask_schedule, tau=tau, schedule=schedule)


def _run_e16_08_ref(*, tau: float = 0.25, schedule: str = "linear") -> dict[str, Any]:
    from codes.chapters.ch16.core.absorbing_mdlm_block import absorbing_mask_schedule

    return _assemble_e16_08(absorbing_mask_schedule, tau=tau, schedule=schedule)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E17-03": StudentTaskSpec(
        id="E17-03",
        stub_file="codes/chapters/ch16/student/stubs.py",
        todo_fn_name="todo_e16_03_sigma_vae_encode",
        fn=_run_e16_03_student,
        ref_param_fn=_run_e16_03_ref,
        params=(
            ParamSpec(
                name="c_sigma",
                kind="float",
                default=0.35,
                min_val=0.0,
                max_val=5.0,
                desc_zh="sigma-VAE 外部噪声标准差尺度参数 c_sigma",
                desc_en="Externalized sigma-VAE noise scale parameter c_sigma.",
            ),
        ),
        goal_zh="实现 sigma-VAE 外部噪声注入编码并核算潜空间信噪比与通道容量。",
        goal_en="Implement externalized sigma-VAE latent encoding and compute latent SNR and channel capacity.",
        hint_zh="先采样 standard_normal(mu.shape) 再按 scale_shape=(*mu.shape[:-1], 1) 采样 normal(0, c_sigma)；信号方差用 np.var(mu)，噪声方差用 mean((z_noisy - mu)^2)，容量为 0.5 * log2(1 + snr)。",
        hint_en="Draw standard_normal(mu.shape) before normal(0, c_sigma, size=scale_shape) where scale_shape=(*mu.shape[:-1], 1) for mu.ndim>=2; use signal_var=var(mu), noise_var=mean((z_noisy - mu)^2), and capacity=0.5 * log2(1 + snr).",
        rtol=1e-4,
        atol=1e-4,
    ),
    "E17-08": StudentTaskSpec(
        id="E17-08",
        stub_file="codes/chapters/ch16/student/stubs.py",
        todo_fn_name="todo_e16_08_absorbing_mask_schedule",
        fn=_run_e16_08_student,
        ref_param_fn=_run_e16_08_ref,
        params=(
            ParamSpec(
                name="tau",
                kind="float",
                default=0.25,
                min_val=0.01,
                max_val=1.0,
                desc_zh="连续扩散时间 tau，范围 (0, 1]",
                desc_en="Continuous diffusion time tau in (0, 1].",
            ),
            ParamSpec(
                name="schedule",
                kind="str",
                default="linear",
                choices=("linear", "cosine", "cosine_sq"),
                desc_zh="吸收态掩码调度类型",
                desc_en="Absorbing mask schedule type.",
            ),
        ),
        goal_zh="实现吸收态离散扩散存活率、掩码概率与连续时间 ELBO 权重。",
        goal_en="Implement absorbing discrete-diffusion survival probability, mask probability, and continuous-time ELBO weight.",
        hint_zh="ELBO 权重公式为 w(tau) = -alpha'(tau) / (1 - alpha(tau))。",
        hint_en="The continuous-time ELBO weight is w(tau) = -alpha'(tau) / (1 - alpha(tau)).",
        rtol=1e-4,
        atol=1e-4,
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError", "stubs"]
