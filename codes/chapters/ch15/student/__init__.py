"""Chapter 15 student micro-lab registry (E15-07, E15-12)."""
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


def _assemble_e15_07(doa_fn: Callable[..., dict[str, Any]], *, n_fft: int = 512) -> dict[str, Any]:
    from codes.chapters.ch15.core.foa_ambix_so3 import (
        angular_error_deg,
        encode_foa_ambix,
        unit_direction_vector,
    )

    rng7 = np.random.default_rng(1407)
    sig7 = rng7.standard_normal(4096)
    test_dirs = [(45.0, 0.0), (-60.0, 30.0), (135.0, -20.0)]
    max_free_err = 0.0
    recovered = []
    hop = n_fft // 2
    for az, el in test_dirs:
        foa_f = encode_foa_ambix(sig7, az, el)
        est = doa_fn(foa_f, n_fft=n_fft, hop=hop)
        err = angular_error_deg(unit_direction_vector(az, el), est["unit_doa"])
        max_free_err = max(max_free_err, err)
        recovered.append([est["azimuth_deg"], est["elevation_deg"], est["diffuseness"]])

    foa_diff = np.zeros((4, 4096), dtype=np.float64)
    n_iso = 24
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    for k in range(n_iso):
        z_k = 1.0 - 2.0 * (k + 0.5) / n_iso
        r_xy = math.sqrt(max(0.0, 1.0 - z_k * z_k))
        phi_k = 2.0 * math.pi * k / golden
        el_k = math.degrees(math.asin(z_k))
        az_k = math.degrees(math.atan2(r_xy * math.sin(phi_k), r_xy * math.cos(phi_k)))
        foa_diff += encode_foa_ambix(rng7.standard_normal(4096), az_k, el_k)
    diff_est = doa_fn(foa_diff, n_fft=n_fft, hop=hop)

    return {
        "recovered_az_el_psi": recovered,
        "max_free_field_err_deg": round(max_free_err, 6),
        "isotropic_diffuse_psi": diff_est["diffuseness"],
    }


def _run_e15_07_student(*, n_fft: int = 512) -> dict[str, Any]:
    return _assemble_e15_07(stubs.todo_e15_07_foa_active_intensity_doa, n_fft=n_fft)


def _run_e15_07_ref(*, n_fft: int = 512) -> dict[str, Any]:
    from codes.chapters.ch15.core.foa_ambix_so3 import foa_active_intensity_doa

    return _assemble_e15_07(foa_active_intensity_doa, n_fft=n_fft)


def _assemble_e15_12(
    comb_fn: Callable[..., dict[str, Any]],
    *,
    delay_ms: float = 5.0,
    processed_gain: float = 0.85,
) -> dict[str, Any]:
    delay_entries = (
        ("1ms", 1.0),
        ("2ms", 2.0),
        ("5ms", delay_ms),
        ("12ms", 12.0),
        ("80ms", 80.0),
    )
    comb_rows = {
        k: comb_fn(delay_ms=d, direct_gain=1.0, processed_gain=processed_gain)
        for k, d in delay_entries
    }
    return {
        k: {
            "first_notch_hz": v["first_notch_hz"],
            "notch_spacing_hz": v["notch_spacing_hz"],
            "speech_band_notches": v["speech_band_notches"],
            "peak_to_notch_db": v["peak_to_notch_db"],
            "within_5ms_wall": v["within_5ms_wall"],
        }
        for k, v in comb_rows.items()
    }


def _run_e15_12_student(*, delay_ms: float = 5.0, processed_gain: float = 0.85) -> dict[str, Any]:
    return _assemble_e15_12(
        stubs.todo_e15_12_comb_filter_metrics,
        delay_ms=delay_ms,
        processed_gain=processed_gain,
    )


def _run_e15_12_ref(*, delay_ms: float = 5.0, processed_gain: float = 0.85) -> dict[str, Any]:
    from codes.chapters.ch15.core.hearing_aid_comb import comb_filter_metrics

    return _assemble_e15_12(
        comb_filter_metrics,
        delay_ms=delay_ms,
        processed_gain=processed_gain,
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E15-07": StudentTaskSpec(
        id="E15-07",
        stub_file="codes/chapters/ch15/student/stubs.py",
        todo_fn_name="todo_e15_07_foa_active_intensity_doa",
        fn=_run_e15_07_student,
        ref_param_fn=_run_e15_07_ref,
        params=(
            ParamSpec(
                name="n_fft",
                kind="int",
                default=512,
                min_val=128,
                max_val=2048,
                choices=(128, 256, 512, 1024, 2048),
                desc_zh="STFT 窗口长度（采样点）",
                desc_en="STFT FFT length in samples.",
            ),
        ),
        goal_zh="实现 AmbiX (ACN/SN3D) 一阶全景声有功声强 3D DOA 与扩散度估计。",
        goal_en="Implement AmbiX (ACN/SN3D) FOA active-intensity 3D DOA and diffuseness estimation.",
        hint_zh="ACN/SN3D 顺序为 [W, Y, Z, X]（笛卡尔速度向量为 [X, Y, Z]）；使用周期性汉宁窗 0.5*(1-cos(2*pi*arange(n_fft)/n_fft)) 而非对称 np.hanning，且 direction_valid = (i_norm > 1e-12 * total_e)。",
        hint_en="ACN/SN3D order is [W, Y, Z, X] (Cartesian velocity is [X, Y, Z]); use a periodic Hann window 0.5*(1-cos(2*pi*arange(n_fft)/n_fft)) rather than symmetric np.hanning, and direction_valid = (i_norm > 1e-12 * total_e).",
        rtol=1e-4,
        atol=1e-4,
    ),
    "E15-12": StudentTaskSpec(
        id="E15-12",
        stub_file="codes/chapters/ch15/student/stubs.py",
        todo_fn_name="todo_e15_12_comb_filter_metrics",
        fn=_run_e15_12_student,
        ref_param_fn=_run_e15_12_ref,
        params=(
            ParamSpec(
                name="delay_ms",
                kind="float",
                default=5.0,
                min_val=0.5,
                max_val=80.0,
                desc_zh="助听器处理通路相对直达声的延迟（ms）",
                desc_en="Processed-path delay relative to direct acoustic leak in milliseconds.",
            ),
            ParamSpec(
                name="processed_gain",
                kind="float",
                default=0.85,
                min_val=0.0,
                max_val=1.5,
                desc_zh="处理通路线性增益 g_p",
                desc_en="Linear gain g_p of the processed path.",
            ),
        ),
        goal_zh="计算开放式助听器梳状滤波凹口频率、语音频带凹口数与峰谷深度。",
        goal_en="Compute open-fit hearing-aid comb-filter notch frequencies, in-band notch count, and peak-to-notch depth.",
        hint_zh="奇数半周期凹口满足 f_m = (2m + 1) / (2 * tau_s)。",
        hint_en="Destructive odd half-cycle notches occur at f_m = (2m + 1) / (2 * tau_s).",
        rtol=1e-4,
        atol=1e-4,
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError", "stubs"]
