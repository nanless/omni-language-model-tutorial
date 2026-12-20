"""Chapter 0 student micro-lab registry (E00-01, E00-04, E00-08)."""
from __future__ import annotations

from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
from codes.chapters.ch00.core.math_foundations import (
    amp_db,
    hann_window,
    istft_1d,
    pcm_sqnr_db,
    power_db,
    rope_1d,
    scaled_dot_product_attention,
    stft_1d,
)
from . import stubs as _stubs


def _make_ch00_demo_signal() -> np.ndarray:
    t = np.arange(1680, dtype=np.float64) / 16000.0
    return np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.cos(2.0 * np.pi * 1000.0 * t)


def student_run_e00_01(*, cf_db: float = 12.0, trace: bool = False) -> dict[str, Any]:
    sqnr_12_full, sqnr_12_eff, sqnr_24_full, sqnr_24_eff, p4, a4 = (
        _stubs.todo_e00_01_pcm_sqnr_and_db(12, 24, float(cf_db), 4.0)
    )
    if trace:
        print(f"[E00-01] CF={cf_db} dB -> 12b={sqnr_12_eff:.4f} dB, 24b={sqnr_24_eff:.4f} dB")
    return {
        "sqnr_12bit_full_db": round(float(sqnr_12_full), 4),
        "sqnr_12bit_eff_db": round(float(sqnr_12_eff), 4),
        "sqnr_24bit_full_db": round(float(sqnr_24_full), 4),
        "sqnr_24bit_eff_db": round(float(sqnr_24_eff), 4),
        "power_4x_db": round(float(p4), 4),
        "amp_4x_db": round(float(a4), 4),
    }


def _ref_e00_01(*, cf_db: float = 12.0) -> dict[str, Any]:
    cf_val = float(cf_db)
    sine_cf_db = 20.0 * np.log10(np.sqrt(2.0))
    sqnr_12_full = pcm_sqnr_db(12)
    sqnr_24_full = pcm_sqnr_db(24)
    sqnr_12_eff = sqnr_12_full + sine_cf_db - cf_val
    sqnr_24_eff = sqnr_24_full + sine_cf_db - cf_val
    return {
        "sqnr_12bit_full_db": round(float(sqnr_12_full), 4),
        "sqnr_12bit_eff_db": round(float(sqnr_12_eff), 4),
        "sqnr_24bit_full_db": round(float(sqnr_24_full), 4),
        "sqnr_24bit_eff_db": round(float(sqnr_24_eff), 4),
        "power_4x_db": round(float(power_db(4.0)), 4),
        "amp_4x_db": round(float(amp_db(4.0)), 4),
    }


def student_run_e00_04(*, hop_good: int = 160, trace: bool = False) -> dict[str, Any]:
    hop_val = int(hop_good)
    sig = _make_ch00_demo_signal()
    win = hann_window(400, periodic=True)
    spec_good = stft_1d(sig, n_fft=400, hop_length=hop_val)
    rec_good = istft_1d(spec_good, hop_length=hop_val, length=sig.size)
    interior_err = float(np.max(np.abs(sig[400:-400] - rec_good[400:-400])))
    spec_400 = stft_1d(sig[:1600], n_fft=400, hop_length=400)
    rec_400 = istft_1d(spec_400, hop_length=400, length=1600)
    zero_overlap_err = float(np.max(np.abs(sig[400:1200] - rec_400[400:1200])))
    w_good = _stubs.todo_e00_04_wola_envelope(win, spec_good.shape[1], hop_val)
    w_400 = _stubs.todo_e00_04_wola_envelope(win, spec_400.shape[1], 400)
    if trace:
        print(f"[E00-04] hop_good={hop_val} min_w2={float(w_good.min()):.6f}")
    return {
        "min_w2_h160": float(w_good.min()),
        "max_w2_h160": float(w_good.max()),
        "min_w2_h400": float(w_400.min()),
        "spec_shape": list(spec_good.shape),
        "interior_max_err": interior_err,
        "zero_overlap_max_err": round(zero_overlap_err, 6),
    }


def _ref_e00_04(*, hop_good: int = 160) -> dict[str, Any]:
    hop_val = int(hop_good)
    sig = _make_ch00_demo_signal()
    spec_good = stft_1d(sig, n_fft=400, hop_length=hop_val)
    rec_good = istft_1d(spec_good, hop_length=hop_val, length=sig.size)
    interior_err = float(np.max(np.abs(sig[400:-400] - rec_good[400:-400])))
    spec_400 = stft_1d(sig[:1600], n_fft=400, hop_length=400)
    rec_400 = istft_1d(spec_400, hop_length=400, length=1600)
    zero_overlap_err = float(np.max(np.abs(sig[400:1200] - rec_400[400:1200])))

    def _interior_env(n_frames: int, hop: int) -> np.ndarray:
        win2 = hann_window(400, periodic=True) ** 2
        sums = np.zeros((n_frames - 1) * hop + 400, dtype=np.float64)
        for start in range(0, n_frames * hop, hop):
            sums[start:start + 400] += win2
        return sums[400:-400]

    w_good = _interior_env(spec_good.shape[1], hop_val)
    w_400 = _interior_env(spec_400.shape[1], 400)
    return {
        "min_w2_h160": float(w_good.min()),
        "max_w2_h160": float(w_good.max()),
        "min_w2_h400": float(w_400.min()),
        "spec_shape": list(spec_good.shape),
        "interior_max_err": interior_err,
        "zero_overlap_max_err": round(zero_overlap_err, 6),
    }


def student_run_e00_08(*, causal: bool = True, trace: bool = False) -> dict[str, Any]:
    q_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    k_mat = np.eye(2, dtype=np.float64)
    v_mat = np.array([[4.0, 0.0], [0.0, 8.0]], dtype=np.float64)
    attn_out, attn_w = _stubs.todo_e00_08_causal_sdpa(q_mat, k_mat, v_mat, causal=bool(causal))
    a = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    b = np.array([0.5, -1.5, 2.0, 1.0], dtype=np.float64)
    dot_0_3 = float(np.dot(rope_1d(a, 0), rope_1d(b, 3)))
    dot_7_10 = float(np.dot(rope_1d(a, 7), rope_1d(b, 10)))
    rope_shift_err = abs(dot_0_3 - dot_7_10)
    if trace:
        print(f"[E00-08] causal={causal} rope_err={rope_shift_err:.2e}")
    return {
        "w00": round(float(attn_w[0, 0]), 6),
        "w01_masked": round(float(attn_w[0, 1]), 6),
        "w10": round(float(attn_w[1, 0]), 6),
        "w11": round(float(attn_w[1, 1]), 6),
        "out1": [round(float(x), 4) for x in attn_out[1]],
        "rope_dot": round(dot_0_3, 12),
        "rope_shift_err": rope_shift_err,
    }


def _ref_e00_08(*, causal: bool = True) -> dict[str, Any]:
    q_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    k_mat = np.eye(2, dtype=np.float64)
    v_mat = np.array([[4.0, 0.0], [0.0, 8.0]], dtype=np.float64)
    attn_out, attn_w = scaled_dot_product_attention(q_mat, k_mat, v_mat, causal=bool(causal))
    a = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    b = np.array([0.5, -1.5, 2.0, 1.0], dtype=np.float64)
    dot_0_3 = float(np.dot(rope_1d(a, 0), rope_1d(b, 3)))
    dot_7_10 = float(np.dot(rope_1d(a, 7), rope_1d(b, 10)))
    rope_shift_err = abs(dot_0_3 - dot_7_10)
    return {
        "w00": round(float(attn_w[0, 0]), 6),
        "w01_masked": round(float(attn_w[0, 1]), 6),
        "w10": round(float(attn_w[1, 0]), 6),
        "w11": round(float(attn_w[1, 1]), 6),
        "out1": [round(float(x), 4) for x in attn_out[1]],
        "rope_dot": round(dot_0_3, 12),
        "rope_shift_err": rope_shift_err,
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E00-01": StudentTaskSpec(
        id="E00-01",
        stub_file="codes/chapters/ch00/student/stubs.py",
        todo_fn_name="todo_e00_01_pcm_sqnr_and_db",
        fn=student_run_e00_01,
        ref_param_fn=_ref_e00_01,
        params=(
            ParamSpec(
                name="cf_db",
                kind="float",
                default=12.0,
                min_val=0.0,
                max_val=30.0,
                desc_zh="语音信号峰均比 (dB)",
                desc_en="Speech crest factor in dB.",
            ),
        ),
        goal_zh="实现 PCM 满幅/语音有效 SQNR 公式与功率/幅值分贝换算。",
        goal_en="Implement full-scale and speech-effective PCM SQNR plus power/amplitude dB conversion.",
        hint_zh="区分功率比 10*log10 与幅值比 20*log10，并扣除峰均比惩罚。",
        hint_en="Distinguish power 10*log10 from amplitude 20*log10 and subtract crest-factor headroom.",
    ),
    "E00-04": StudentTaskSpec(
        id="E00-04",
        stub_file="codes/chapters/ch00/student/stubs.py",
        todo_fn_name="todo_e00_04_wola_envelope",
        fn=student_run_e00_04,
        ref_param_fn=_ref_e00_04,
        params=(
            ParamSpec(
                name="hop_good",
                kind="int",
                default=160,
                min_val=40,
                max_val=400,
                desc_zh="良好重叠配置帧移 (采样点)",
                desc_en="Hop length in samples for the overlapping WOLA check.",
            ),
        ),
        goal_zh="计算周期 Hann 窗 WOLA 叠加包络 W_2[n] 并验证 NOLA 完备重建条件。",
        goal_en="Compute the periodic Hann WOLA squared-window envelope W_2[n] to verify NOLA reconstruction.",
        hint_zh="按帧移 hop 累加 win**2 并截取内部平稳区间 sums[W:-W]。",
        hint_en="Accumulate win**2 at stride hop and slice the interior region sums[W:-W].",
    ),
    "E00-08": StudentTaskSpec(
        id="E00-08",
        stub_file="codes/chapters/ch00/student/stubs.py",
        todo_fn_name="todo_e00_08_causal_sdpa",
        fn=student_run_e00_08,
        ref_param_fn=_ref_e00_08,
        params=(
            ParamSpec(
                name="causal",
                kind="bool",
                default=True,
                desc_zh="是否启用上三角因果掩码",
                desc_en="Whether to apply strictly upper-triangular causal masking.",
            ),
        ),
        goal_zh="实现带可选因果掩码的缩放点积注意力并对比未来信息泄漏。",
        goal_en="Implement scaled dot-product attention with an optional causal mask to verify future masking.",
        hint_zh="严格上三角 j > i 在 softmax 前掩码为 -inf。",
        hint_en="Mask strictly upper-triangular entries (j > i) to -inf prior to row-wise softmax.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
