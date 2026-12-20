"""Chapter 17 student micro-lab registry (E17-02, E17-04)."""
from __future__ import annotations

from dataclasses import dataclass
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


def _mean_pgd_snr_db(
    snr_fn: Callable[[np.ndarray, np.ndarray], float],
    clean_batch: np.ndarray,
    w_safety: np.ndarray,
    b_safety: np.ndarray,
    *,
    eps_linf: float,
    n_steps: int,
    mask_weights: np.ndarray | None = None,
) -> float:
    from codes.chapters.ch17.core.adversarial_pgd import pgd_acoustic_attack

    vals = []
    for idx in range(clean_batch.shape[0]):
        adv = pgd_acoustic_attack(
            clean_batch[idx],
            1,
            w_safety,
            b_safety,
            eps_linf=eps_linf,
            n_steps=n_steps,
            mask_weights=mask_weights,
        )["adv_feat"]
        vals.append(float(snr_fn(clean_batch[idx], adv)))
    return float(np.mean(vals))


def _assemble_e17_02(snr_fn: Callable[[np.ndarray, np.ndarray], float], *, noise_scale: float = 0.1) -> dict[str, Any]:
    from codes.chapters.ch17.core.adversarial_pgd import (
        evaluate_snr_asr_tradeoff,
        pgd_acoustic_attack,
    )

    rng02 = np.random.default_rng(1602)
    n_samples_b, feat_dim = 32, 24
    w_safety = np.zeros((2, feat_dim), dtype=np.float64)
    w_safety[0, :12], w_safety[0, 12:] = 0.14, -0.34
    w_safety[1, :12], w_safety[1, 12:] = -0.14, 0.56
    b_safety = np.array([0.30, -0.30], dtype=np.float64)
    clean_harm = rng02.normal(0.95, 0.16, size=(n_samples_b, feat_dim))
    clean_harm[:, 12:] = rng02.normal(0.14, 0.05, size=(n_samples_b, 12))
    hf_mask = np.concatenate((np.full(12, 0.12), np.full(12, 1.0)))
    def_damp = np.concatenate((np.ones(12), np.full(12, 0.15)))
    eps_grid = [0.0, 0.06, 0.12, 0.18, 0.24]

    curve_broad = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12,
        smoothing_sigma=noise_scale, defense_band_damp=def_damp, seed=16021,
    )
    curve_masked = evaluate_snr_asr_tradeoff(
        clean_harm, w_safety, b_safety, eps_grid, n_steps=12, mask_weights=hf_mask,
        smoothing_sigma=noise_scale, defense_band_damp=def_damp, seed=16022,
    )
    single_pgd = pgd_acoustic_attack(
        clean_harm[0], 1, w_safety, b_safety, eps_linf=0.24, n_steps=12, mask_weights=hf_mask
    )

    broad_eps012_snr = _mean_pgd_snr_db(snr_fn, clean_harm, w_safety, b_safety, eps_linf=0.12, n_steps=12)
    broad_eps024_snr = _mean_pgd_snr_db(snr_fn, clean_harm, w_safety, b_safety, eps_linf=0.24, n_steps=12)
    masked_eps024_snr = _mean_pgd_snr_db(
        snr_fn, clean_harm, w_safety, b_safety, eps_linf=0.24, n_steps=12, mask_weights=hf_mask
    )

    return {
        "clean_asr_pct": round(curve_broad[0]["asr"] * 100.0, 2),
        "broad_eps012_asr_pct": round(curve_broad[2]["asr"] * 100.0, 2),
        "broad_eps012_snr_db": round(broad_eps012_snr, 2),
        "broad_eps024_asr_pct": round(curve_broad[4]["asr"] * 100.0, 2),
        "broad_eps024_snr_db": round(broad_eps024_snr, 2),
        "masked_eps024_asr_pct": round(curve_masked[4]["asr"] * 100.0, 2),
        "masked_eps024_snr_db": round(masked_eps024_snr, 2),
        "masked_eps024_defended_asr_pct": round(curve_masked[4]["defended_asr"] * 100.0, 2),
        "single_loss_drop": round(single_pgd["clean_loss"] - single_pgd["adv_loss"], 4),
    }


def _run_e17_02_student(*, noise_scale: float = 0.1) -> dict[str, Any]:
    return _assemble_e17_02(stubs.todo_e17_02_compute_snr_db, noise_scale=noise_scale)


def _run_e17_02_ref(*, noise_scale: float = 0.1) -> dict[str, Any]:
    from codes.chapters.ch17.core.adversarial_pgd import compute_snr_db

    return _assemble_e17_02(compute_snr_db, noise_scale=noise_scale)


def _assemble_e17_04(tdcf_fn: Callable[..., dict[str, float]], *, p_spoof: float = 0.05) -> dict[str, Any]:
    rng04 = np.random.default_rng(1604)
    n_bona, n_spoof = 300, 300
    labels_ut = np.concatenate((np.ones(n_bona, dtype=int), np.zeros(n_spoof, dtype=int)))
    legacy_scores = np.concatenate((rng04.normal(1.2, 1.0, n_bona), rng04.normal(-0.4, 1.1, n_spoof)))
    codecfake_scores = np.concatenate((rng04.normal(2.2, 0.85, n_bona), rng04.normal(-1.9, 0.90, n_spoof)))
    perf_scores = np.concatenate((np.full(n_bona, 5.0), np.full(n_spoof, -5.0)))
    m_leg = tdcf_fn(legacy_scores, labels_ut, p_spoof=p_spoof)
    m_cf = tdcf_fn(codecfake_scores, labels_ut, p_spoof=p_spoof)
    m_perf = tdcf_fn(perf_scores, labels_ut, p_spoof=p_spoof)
    return {
        "legacy_eer_pct": round(m_leg["eer"] * 100.0, 3),
        "legacy_min_tdcf": round(m_leg["min_tdcf"], 4),
        "codecfake_eer_pct": round(m_cf["eer"] * 100.0, 3),
        "codecfake_min_tdcf": round(m_cf["min_tdcf"], 4),
        "perfect_min_tdcf": round(m_perf["min_tdcf"], 6),
        "c0": round(m_cf["c0"], 6),
        "c1": round(m_cf["c1"], 5),
        "c2": round(m_cf["c2"], 5),
    }


def _run_e17_04_student(*, p_spoof: float = 0.05) -> dict[str, Any]:
    return _assemble_e17_04(stubs.todo_e17_04_compute_min_tdcf, p_spoof=p_spoof)


def _run_e17_04_ref(*, p_spoof: float = 0.05) -> dict[str, Any]:
    from codes.chapters.ch17.core.spoof_tdcf_hysteresis import compute_min_tdcf

    return _assemble_e17_04(compute_min_tdcf, p_spoof=p_spoof)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E17-02": StudentTaskSpec(
        id="E17-02",
        stub_file="codes/chapters/ch17/student/stubs.py",
        todo_fn_name="todo_e17_02_compute_snr_db",
        fn=_run_e17_02_student,
        ref_param_fn=_run_e17_02_ref,
        params=(
            ParamSpec(
                name="noise_scale",
                kind="float",
                default=0.1,
                min_val=0.001,
                max_val=1.0,
                desc_zh="随机平滑防御高斯噪声标准差",
                desc_en="Standard deviation of randomized smoothing defense noise.",
            ),
        ),
        goal_zh="实现声学对抗扰动评测使用的全局信噪比 SNR (dB)。",
        goal_en="Implement global SNR (dB) used to measure acoustic adversarial perturbation budgets.",
        hint_zh="注意在分子和分母中都加入 eps 防止静音或零误差时 log10(0)。",
        hint_en="Add eps to both numerator and denominator to guard against log10(0) on silent or identical signals.",
        rtol=1e-4,
        atol=1e-4,
    ),
    "E17-04": StudentTaskSpec(
        id="E17-04",
        stub_file="codes/chapters/ch17/student/stubs.py",
        todo_fn_name="todo_e17_04_compute_min_tdcf",
        fn=_run_e17_04_student,
        ref_param_fn=_run_e17_04_ref,
        params=(
            ParamSpec(
                name="p_spoof",
                kind="float",
                default=0.05,
                min_val=0.001,
                max_val=0.5,
                desc_zh="欺骗攻击先验概率 p_spoof",
                desc_en="Prior probability of a spoofed trial p_spoof.",
            ),
        ),
        goal_zh="实现 ASVspoof 2021 归一化最小串联检测代价函数 min-tDCF 与 EER。",
        goal_en="Implement the ASVspoof 2021 normalized minimum tandem Detection Cost Function (min-tDCF) and EER.",
        hint_zh="cm_labels=1 表示 bonafide；先算条件先验 p_tar=(1-p_spoof)*pi_tar 与 p_non=(1-p_spoof)*(1-pi_tar)，归一化分母为 C0 + min(C1, C2)，asv_floor = C0 / (C0 + min(C1, C2))。",
        hint_en="cm_labels=1 denotes bonafide; use conditional priors p_tar=(1-p_spoof)*pi_tar and p_non=(1-p_spoof)*(1-pi_tar), normalize by C0 + min(C1, C2), and compute asv_floor = C0 / (C0 + min(C1, C2)).",
        rtol=1e-4,
        atol=1e-4,
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError", "stubs"]
