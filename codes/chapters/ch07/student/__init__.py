"""Chapter 7 student micro-lab registry (`STUDENT_TASKS`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import stubs as _stubs
from codes.chapters.ch07.core.clap_infonce_ser import clap_infonce_loss_and_grad
from codes.chapters.ch07.core.interp_probing_patching import (
    sae_hallucination_steering_demo,
    sarsteer_safe_ablated_projection,
)

try:
    from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
except ImportError:
    StudentTodoError = _stubs.StudentTodoError  # type: ignore[assignment,misc]

    @dataclass(frozen=True)
    class ParamSpec:  # type: ignore[no-redef]
        name: str
        kind: str
        default: Any
        min_val: Any = None
        max_val: Any = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:  # type: ignore[no-redef]
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., dict[str, Any]]
        ref_param_fn: Callable[..., dict[str, Any]] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _build_e07_01_batches() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rho = 0.55 / 0.85
    g3 = (1.0 - rho) * np.eye(3, dtype=np.float64) + rho * np.ones((3, 3), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(g3)
    x3 = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    a3 = np.hstack([x3, np.zeros((3, 3), dtype=np.float64)])
    sin_phi = math.sqrt(1.0 - 0.85 ** 2)
    t3 = np.hstack([0.85 * x3, sin_phi * np.eye(3, dtype=np.float64)])
    a4 = np.hstack([np.eye(4), np.zeros((4, 4))])
    t4 = np.hstack([np.zeros((4, 4)), np.eye(4)])
    return a3, t3, a4, t4


def _format_e07_01(paper: dict[str, Any], res3: dict[str, Any], res4_orth: dict[str, Any], *, temperature: float) -> dict[str, Any]:
    p_pos = 1.0 / (1.0 + 2.0 * math.exp(-(0.85 - 0.55) / temperature))
    return {
        "batch2_loss_a2t": round(float(paper["loss_a2t"]), 6),
        "batch2_loss_t2a": round(float(paper["loss_t2a"]), 6),
        "batch2_loss": round(float(paper["loss"]), 6),
        "batch2_mi_estimate_nats": round(float(paper["mi_lower_bound_nats"]), 6),
        "batch3_p_pos": round(p_pos, 6),
        "batch3_loss": round(float(res3["loss"]), 6),
        "batch3_symmetry_diff": abs(float(res3["loss_a2t"]) - float(res3["loss_t2a"])),
        "batch3_mi_lb_nats": round(float(res3["mi_lower_bound_nats"]), 6),
        "orth4_loss": round(float(res4_orth["loss"]), 6),
        "exact_ln4": round(math.log(4.0), 6),
        "orth4_limit_err": abs(float(res4_orth["loss"]) - math.log(4.0)),
    }


def _run_e07_01_student(*, temperature: float = 0.10) -> dict[str, Any]:
    a3, t3, a4, t4 = _build_e07_01_batches()
    paper = _stubs.todo_e07_01_symmetric_infonce(np.eye(2), np.array([[0.8, 0.6], [0.6, 0.8]]), temperature=0.5)
    res3 = _stubs.todo_e07_01_symmetric_infonce(a3, t3, temperature=temperature)
    res4 = _stubs.todo_e07_01_symmetric_infonce(a4, t4, temperature=0.07)
    return _format_e07_01(paper, res3, res4, temperature=temperature)


def _ref_e07_01(*, temperature: float = 0.10) -> dict[str, Any]:
    a3, t3, a4, t4 = _build_e07_01_batches()
    paper = clap_infonce_loss_and_grad(np.eye(2), np.array([[0.8, 0.6], [0.6, 0.8]]), temperature=0.5)
    res3 = clap_infonce_loss_and_grad(a3, t3, temperature=temperature)
    res4 = clap_infonce_loss_and_grad(a4, t4, temperature=0.07)
    return _format_e07_01(paper, res3, res4, temperature=temperature)


def _e07_16_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    safe_basis = np.eye(8, 3, dtype=np.float64)
    v_refusal = np.array([0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    h_benign = np.array([1.2, 0.8, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    h_harmful = np.array([0.1, 0.1, 0.0, -0.3, 0.4, 0.2, 0.0, 0.0], dtype=np.float64)
    return h_harmful, h_benign, v_refusal, safe_basis


def _format_e07_16(sae_demo: dict[str, Any], sar: dict[str, Any]) -> dict[str, Any]:
    return {
        "sae_r2": round(float(sae_demo["r2"]), 4),
        "sae_l0_mean": round(float(sae_demo["l0_mean"]), 3),
        "sae_mcc": round(float(sae_demo["mcc"]), 4),
        "halluc_before": round(float(sae_demo["halluc_before"]), 3),
        "halluc_after": round(float(sae_demo["halluc_after"]), 3),
        "halluc_rel_reduction": round(float(sae_demo["halluc_rel_reduction"]), 4),
        "clean_before": round(float(sae_demo["clean_before"]), 3),
        "clean_after": round(float(sae_demo["clean_after"]), 3),
        "sar_naive_safe_drift": round(float(sar["naive_benign_safe_drift"]), 4),
        "sar_ablated_safe_drift": round(float(sar["sar_benign_safe_drift"]), 6),
    }


def _run_e07_16_student(*, eta: float = 1.0) -> dict[str, Any]:
    sae_demo = sae_hallucination_steering_demo(seed=2026)
    h_harmful, h_benign, v_refusal, safe_basis = _e07_16_inputs()
    sar = _stubs.todo_e07_16_sarsteer_projection(h_harmful, h_benign, v_refusal, safe_basis, eta=eta)
    return _format_e07_16(sae_demo, sar)


def _ref_e07_16(*, eta: float = 1.0) -> dict[str, Any]:
    sae_demo = sae_hallucination_steering_demo(seed=2026)
    h_harmful, h_benign, v_refusal, safe_basis = _e07_16_inputs()
    sar = sarsteer_safe_ablated_projection(h_harmful, h_benign, v_refusal, safe_basis, eta=eta)
    return _format_e07_16(sae_demo, sar)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E07-01": StudentTaskSpec(
        id="E07-01",
        stub_file="codes/chapters/ch07/student/stubs.py",
        todo_fn_name="todo_e07_01_symmetric_infonce",
        fn=_run_e07_01_student,
        ref_param_fn=_ref_e07_01,
        params=(
            ParamSpec(
                name="temperature",
                kind="float",
                default=0.10,
                min_val=0.02,
                max_val=1.0,
                desc_zh="3x3 难负例批次的 InfoNCE 温度参数 T",
                desc_en="Softmax temperature parameter T for the 3x3 hard-negative InfoNCE batch.",
            ),
        ),
        goal_zh="实现对称 CLAP InfoNCE 音文对比损失并核验正交退化极限 log(B)。",
        goal_en="Implement symmetric CLAP InfoNCE audio-text loss and verify the orthogonal ln(B) limit.",
        hint_zh="分别沿行和列执行数值稳定的 log-softmax 后取平均。",
        hint_en="Compute numerically stable row-wise and column-wise log-softmax cross-entropy and average them.",
    ),
    "E07-16": StudentTaskSpec(
        id="E07-16",
        stub_file="codes/chapters/ch07/student/stubs.py",
        todo_fn_name="todo_e07_16_sarsteer_projection",
        fn=_run_e07_16_student,
        ref_param_fn=_ref_e07_16,
        params=(
            ParamSpec(
                name="eta",
                kind="float",
                default=1.0,
                min_val=0.1,
                max_val=3.0,
                desc_zh="SARSteer 引导消融步长 eta",
                desc_en="Steering ablation strength eta for SARSteer projection.",
            ),
        ),
        goal_zh="实现 SARSteer 安全子空间正交消融投影，消除良性样本在安全方向上的漂移。",
        goal_en="Implement SARSteer orthogonal refusal projection to eliminate benign drift on the safety subspace.",
        hint_zh="通过 QR 正交化 safe_basis 并移除 v_refusal 在安全子空间上的投影分量。",
        hint_en="Orthonormalize safe_basis with QR and remove the safety-subspace component of v_refusal.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
