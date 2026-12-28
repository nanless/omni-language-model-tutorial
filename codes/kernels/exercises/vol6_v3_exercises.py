"""Vol.6 v3.0 isolated pure-NumPy exercise suite (4 exercises: Ch35 & Ch37).

Covers 4 core kernel exercises backed by G39 (1D +8/-8 bimodal OT-CFM Euler vs
Heun ODE solvers, Sway Sampling monotonicity boundary, Dual-CFG) and G40
(GCC-PHAT corrected sign k_lag=+2, 2-mic half-wavelength MVDR nulling, FOA SO(3)
energy & active-intensity equivariance).

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol6_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol6_v3_exercises --exercise V3-E35-11 --trace
    .venv/bin/python -m codes.kernels.exercises.vol6_v3_exercises --json --lang en
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.kernels.g39_otcfm_bimodal_euler_heun import (
    SWAY_S_MAX,
    SWAY_S_MIN,
    dual_cfg_velocity,
    ode_integrate_euler,
    ode_integrate_heun,
    ode_integrate_rk4,
    otcfm_bimodal_velocity,
    sway_sampling_schedule,
)
from codes.kernels.g40_gcc_phat_mvdr_foa import (
    euler_zyx_rotation,
    foa_so3_rotate,
    gcc_phat_tdoa,
    mvdr_beamformer_weights,
)


# ---------------------------------------------------------------------------
# Ch35 (2 exercises): V3-E35-11 .. V3-E35-12
# ---------------------------------------------------------------------------


def _run_v3_e35_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E35-11 (G39): 1D +8/-8 bimodal OT-CFM u_0(0)=0, x'=2*tau 1-step & equal-NFE Euler vs Heun."""
    u0_zero = float(otcfm_bimodal_velocity(0.0, 0.0, mu=8.0, sigma0=1.0, sigma1=0.0))

    # Analytic quadratic ODE check: x'(tau) = 2*tau, x(0) = 0 => exact x(1) = 1.0
    quad_fn = lambda _x, tau: np.asarray(2.0 * tau, dtype=np.float64)
    x_e1, _ = ode_integrate_euler(quad_fn, 0.0, np.array([0.0, 1.0], dtype=np.float64))
    x_h1, _ = ode_integrate_heun(quad_fn, 0.0, np.array([0.0, 1.0], dtype=np.float64))
    euler_1step_err = abs(float(x_e1) - 1.0)
    heun_1step_err = abs(float(x_h1) - 1.0)

    # Equal-NFE comparison (NFE in {4, 8, 16}) on smooth bimodal OT-CFM (mu=8, sigma0=1, sigma1=0.5)
    x0_batch = np.array([-1.5, -0.5, 0.4, 1.2], dtype=np.float64)
    vel_fn = lambda x, tau: otcfm_bimodal_velocity(x, tau, mu=8.0, sigma0=1.0, sigma1=0.5)
    x_ref = ode_integrate_rk4(vel_fn, x0_batch, np.linspace(0.0, 1.0, 51, dtype=np.float64))

    mae_by_nfe: dict[str, dict[str, float]] = {}
    heun_strictly_better = True
    for nfe in (4, 8, 16):
        xe, _ = ode_integrate_euler(vel_fn, x0_batch, np.linspace(0.0, 1.0, nfe + 1, dtype=np.float64))
        xh, _ = ode_integrate_heun(vel_fn, x0_batch, np.linspace(0.0, 1.0, nfe // 2 + 1, dtype=np.float64))
        e_mae = float(np.mean(np.abs(xe - x_ref)))
        h_mae = float(np.mean(np.abs(xh - x_ref)))
        mae_by_nfe[f"nfe_{nfe}"] = {"euler_mae": round(e_mae, 6), "heun_mae": round(h_mae, 6)}
        if not (h_mae < e_mae):
            heun_strictly_better = False

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Bimodal +8/-8 symmetry u_0(0)", u0_zero))
            print(format_trace_step(2, "x'(tau)=2*tau 1-step error (Euler vs Heun)", [euler_1step_err, heun_1step_err]))
            print(format_trace_step(3, "Equal-NFE (4/8/16) MAE (Euler vs Heun)", mae_by_nfe))
        else:
            print(format_trace_step(1, "双峰 +8/-8 对称中心速度 u_0(0)", u0_zero))
            print(format_trace_step(2, "二次常微分方程单步误差（Euler vs Heun）", [euler_1step_err, heun_1step_err]))
            print(format_trace_step(3, "等 NFE (4/8/16) 平均绝对误差（Euler vs Heun）", mae_by_nfe))

    return {
        "u0_at_zero": u0_zero,
        "quad_1step_euler_err": round(euler_1step_err, 6),
        "quad_1step_heun_err": round(heun_1step_err, 6),
        "nfe_4_euler_mae": mae_by_nfe["nfe_4"]["euler_mae"],
        "nfe_4_heun_mae": mae_by_nfe["nfe_4"]["heun_mae"],
        "nfe_8_euler_mae": mae_by_nfe["nfe_8"]["euler_mae"],
        "nfe_8_heun_mae": mae_by_nfe["nfe_8"]["heun_mae"],
        "nfe_16_euler_mae": mae_by_nfe["nfe_16"]["euler_mae"],
        "nfe_16_heun_mae": mae_by_nfe["nfe_16"]["heun_mae"],
        "heun_beats_euler_all_nfe": heun_strictly_better,
    }


def _run_v3_e35_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E35-12 (G39): Sway Sampling monotonicity boundary & Dual-CFG degenerate limits."""
    # Exact closed-form point: f(0.5; s=-1) = 0.5 - (cos(pi/4) - 0.5) = 1 - cos(pi/4)
    sway_m1 = sway_sampling_schedule(num_steps=2, s=-1.0)
    f_half_m1 = float(sway_m1["t_grid"][1])
    analytic_f_half_m1 = 1.0 - math.cos(math.pi / 4.0)

    sway_ok = sway_sampling_schedule(num_steps=10, s=1.75)
    sway_low_bad = sway_sampling_schedule(num_steps=10, s=-1.2)
    sway_high_bad = sway_sampling_schedule(num_steps=10, s=1.80)

    # Dual-CFG degenerate limit verifications
    vu = np.array([0.5, -1.0], dtype=np.float64)
    va = np.array([1.5, 0.5], dtype=np.float64)
    vab = np.array([3.5, 2.0], dtype=np.float64)
    v_00 = dual_cfg_velocity(vu, va, vab, w_a=0.0, w_b=0.0)
    v_11 = dual_cfg_velocity(vu, va, vab, w_a=1.0, w_b=1.0)
    v_22 = dual_cfg_velocity(vu, va, vab, w_a=2.0, w_b=2.0)
    v_single2 = vu + 2.0 * (vab - vu)
    v_decoupled = dual_cfg_velocity(vu, va, vab, w_a=1.5, w_b=2.5)

    limits_err = float(
        max(
            np.max(np.abs(v_00 - vu)),
            np.max(np.abs(v_11 - vab)),
            np.max(np.abs(v_22 - v_single2)),
        )
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Sway f(0.5; -1) vs analytic 1-cos(pi/4)", f"{f_half_m1:.6f} vs {analytic_f_half_m1:.6f}"))
            print(format_trace_step(2, "Sway monotone flags (s=1.75 / -1.2 / 1.80)", [sway_ok["is_monotone"], sway_low_bad["is_monotone"], sway_high_bad["is_monotone"]]))
            print(format_trace_step(3, "Dual-CFG degenerate limits max err & decoupled sample", f"err={limits_err:.2e}, v={v_decoupled.tolist()}"))
        else:
            print(format_trace_step(1, "Sway 采样点 f(0.5; -1) 与解析值 1-cos(pi/4)", f"{f_half_m1:.6f} vs {analytic_f_half_m1:.6f}"))
            print(format_trace_step(2, "Sway 单调性判定 (s=1.75 / -1.2 / 1.80)", [sway_ok["is_monotone"], sway_low_bad["is_monotone"], sway_high_bad["is_monotone"]]))
            print(format_trace_step(3, "Dual-CFG 三退化极限最大误差与解耦速度", f"误差={limits_err:.2e}, 速度={v_decoupled.tolist()}"))

    return {
        "sway_s_min": SWAY_S_MIN,
        "sway_s_max": round(SWAY_S_MAX, 6),
        "sway_f_half_neg1": round(f_half_m1, 6),
        "sway_f_half_neg1_err": abs(f_half_m1 - analytic_f_half_m1),
        "sway_1p75_monotone": bool(sway_ok["is_monotone"]),
        "sway_neg1p2_monotone": bool(sway_low_bad["is_monotone"]),
        "sway_1p80_monotone": bool(sway_high_bad["is_monotone"]),
        "dual_cfg_limits_max_err": limits_err,
        "dual_cfg_decoupled": [round(float(v), 6) for v in v_decoupled],
    }


# ---------------------------------------------------------------------------
# Ch37 (2 exercises): V3-E37-10 .. V3-E37-11
# ---------------------------------------------------------------------------


def _run_v3_e37_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E37-10 (G40): GCC-PHAT corrected sign k_lag=+2 (multi-lag sweep) & 2-mic half-wavelength MVDR."""
    rng = np.random.default_rng(20263710)
    n_len = 256
    x1 = rng.standard_normal(n_len)

    sweep_lags = [-3, 0, 2, 5]
    estimated_lags: list[int] = []
    for k0 in sweep_lags:
        x2 = np.zeros_like(x1)
        if k0 > 0:
            x2[k0:] = x1[:-k0]
        elif k0 < 0:
            x2[:k0] = x1[-k0:]
        else:
            x2[:] = x1
        res = gcc_phat_tdoa(x1, x2, max_lag=16)
        estimated_lags.append(int(res["k_lag"]))

    # 2-mic half-wavelength MVDR: broadside a_s=[1,1], endfire interferer a_i=[1,-1]
    a_s = np.array([1.0, 1.0], dtype=np.complex128)
    a_i = np.array([1.0, -1.0], dtype=np.complex128)
    r_nn = 10.0 * np.outer(a_i, np.conj(a_i)) + 0.1 * np.eye(2, dtype=np.complex128)
    mvdr = mvdr_beamformer_weights(a_s, r_nn)
    w = mvdr["weights"]
    resp_s = complex(np.vdot(w, a_s))
    resp_i = complex(np.vdot(w, a_i))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "GCC-PHAT lag sweep [-3, 0, +2, +5]", estimated_lags))
            print(format_trace_step(2, "2-mic half-wavelength MVDR weights", [round(float(v), 6) for v in np.real(w)]))
            print(format_trace_step(3, "Target response & 90-deg null |w^H a_i|", [round(float(np.real(resp_s)), 6), float(abs(resp_i))]))
        else:
            print(format_trace_step(1, "GCC-PHAT 修正符号时延扫描 [-3, 0, +2, +5]", estimated_lags))
            print(format_trace_step(2, "2 麦半波长 MVDR 最优权重（解析 [0.5, 0.5]）", [round(float(v), 6) for v in np.real(w)]))
            print(format_trace_step(3, "正前保真响应与 90 度零陷幅值", [round(float(np.real(resp_s)), 6), float(abs(resp_i))]))

    return {
        "gcc_sweep_true_lags": sweep_lags,
        "gcc_sweep_estimated_lags": estimated_lags,
        "gcc_k_lag_plus2": estimated_lags[2],
        "gcc_sign_exact_match": bool(estimated_lags == sweep_lags),
        "mvdr_weights_real": [round(float(v), 6) for v in np.real(w)],
        "mvdr_target_response": round(float(np.real(resp_s)), 6),
        "mvdr_interferer_null_abs": float(abs(resp_i)),
        "mvdr_null_verified": bool(abs(resp_s - 1.0) < 1e-12 and abs(resp_i) < 1e-12),
    }


def _run_v3_e37_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E37-11 (G40): First-order Ambisonics (FOA AmbiX) SO(3) rotation invariants."""
    rng = np.random.default_rng(20263711)
    foa = rng.standard_normal((4, 128))
    R = euler_zyx_rotation(yaw=0.7, pitch=-0.35, roll=0.4)
    res = foa_so3_rotate(foa, R)

    # Also verify rotation composition closure: D(R^T) @ D(R) == I_4
    D = res["D_ambix"]
    orth_err = float(np.max(np.abs(D.T @ D - np.eye(4))))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "FOA total & max per-frame energy errors", [float(res["total_energy_err"]), float(res["max_frame_energy_err"])]))
            print(format_trace_step(2, "W-channel invariance & intensity SO(3) equivariance err", [float(res["w_channel_max_err"]), float(res["intensity_equivariance_err"])]))
            print(format_trace_step(3, "4x4 AmbiX orthogonality err ||D^T D - I||_inf", orth_err))
        else:
            print(format_trace_step(1, "FOA 总能量与逐帧能量守恒误差", [float(res["total_energy_err"]), float(res["max_frame_energy_err"])]))
            print(format_trace_step(2, "全向 W 通道不变性与有功声强 SO(3) 等变误差", [float(res["w_channel_max_err"]), float(res["intensity_equivariance_err"])]))
            print(format_trace_step(3, "4x4 AmbiX 旋转阵正交误差 ||D^T D - I||_inf", orth_err))

    return {
        "total_energy_err": float(res["total_energy_err"]),
        "max_frame_energy_err": float(res["max_frame_energy_err"]),
        "w_channel_max_err": float(res["w_channel_max_err"]),
        "intensity_equivariance_err": float(res["intensity_equivariance_err"]),
        "ambix_orthogonality_err": orth_err,
        "all_so3_invariants_verified": bool(
            float(res["total_energy_err"]) < 1e-11
            and float(res["max_frame_energy_err"]) < 1e-12
            and float(res["w_channel_max_err"]) < 1e-12
            and float(res["intensity_equivariance_err"]) < 1e-12
            and orth_err < 1e-12
        ),
    }


# ---------------------------------------------------------------------------
# Suite registration (exact 4 specs)
# ---------------------------------------------------------------------------


def build_cli() -> ChapterCLI:
    specs = [
        ExerciseSpec(
            id="V3-E35-11",
            tier=3,
            title_zh="1D 双峰 +8/-8 OT-CFM 解析速度场与等 NFE Euler vs Heun 精度验证",
            title_en="1D Bimodal +8/-8 OT-CFM Analytic Velocity and Equal-NFE Euler vs Heun ODE",
            equations=("Eq. 35-1",),
            epistemic="exact",
            fn=_run_v3_e35_11,
            section="Ch35",
            kernel="codes/kernels/g39_otcfm_bimodal_euler_heun.py",
        ),
        ExerciseSpec(
            id="V3-E35-12",
            tier=3,
            title_zh="Sway Sampling 精确单调边界与 Dual-CFG 三退化极限检验",
            title_en="Sway Sampling Exact Monotonicity Boundary and Dual-CFG Degenerate Limits",
            equations=("Eq. 35-2",),
            epistemic="exact",
            fn=_run_v3_e35_12,
            section="Ch35",
            kernel="codes/kernels/g39_otcfm_bimodal_euler_heun.py",
        ),
        ExerciseSpec(
            id="V3-E37-10",
            tier=3,
            title_zh="GCC-PHAT 修正符号（k_lag=+2）与 2 麦半波长 MVDR 零陷证明",
            title_en="GCC-PHAT Corrected Sign Convention (k_lag=+2) and 2-Mic Half-Wavelength MVDR Null",
            equations=("Eq. 37-1",),
            epistemic="exact",
            fn=_run_v3_e37_10,
            section="Ch37",
            kernel="codes/kernels/g40_gcc_phat_mvdr_foa.py",
        ),
        ExerciseSpec(
            id="V3-E37-11",
            tier=3,
            title_zh="一阶 Ambisonics（FOA AmbiX）SO(3) 旋转能量守恒与声强等变性检验",
            title_en="First-Order Ambisonics (FOA AmbiX) SO(3) Energy Conservation and Intensity Equivariance",
            equations=("Eq. 37-2",),
            epistemic="exact",
            fn=_run_v3_e37_11,
            section="Ch37",
            kernel="codes/kernels/g40_gcc_phat_mvdr_foa.py",
        ),
    ]
    return ChapterCLI(
        chapter_id="vol6_v3",
        title_zh="卷六 v3.0 隔离习题包（Ch35/Ch37：OT-CFM 流匹配、阵列 MVDR 与空间音频）",
        title_en="Vol.6 v3.0 Isolated Exercise Suite (Ch35/Ch37: OT-CFM Flow Matching, MVDR & Spatial FOA)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
