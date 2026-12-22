"""Student micro-lab task registry for Chapter 13 (2 tasks: E13-04, E13-07)."""

from __future__ import annotations

from typing import Any

import numpy as np

from codes.chapters.ch13.core.hetero_quantization import (
    pcm_sqnr_db,
    per_tensor_vs_per_channel_sqnr,
    uniform_quantize_asymmetric,
    uniform_quantize_symmetric,
)
from codes.chapters.ch13.core.kv_cache_vram import (
    speculative_codec_speedup,
    streaming_metrics_summary,
)
from codes.chapters.ch13.student import stubs

try:
    from codes.chapters.ch00.cli_runner import (
        ParamSpec,
        StudentTaskSpec,
        StudentTodoError,
    )
except ImportError:
    from dataclasses import dataclass
    from typing import Callable

    StudentTodoError = stubs.StudentTodoError  # type: ignore[misc]

    @dataclass(frozen=True)
    class ParamSpec:
        name: str
        kind: str
        default: Any
        min_val: Any = None
        max_val: Any = None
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


def _canonical_e13_04_chunks() -> list[float]:
    return [62.0, 68.0, 66.0, 146.0, 62.0, 60.0, 60.0, 60.0]


def _canonical_e13_07_signals(outlier_scale: float = 12.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_sin = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    sine_wave = np.sin(7.0 * t_sin)
    rng_q = np.random.default_rng(1207)
    act_relu = np.maximum(0.0, rng_q.standard_normal(2048) + 0.5)
    w_out = rng_q.standard_normal((32, 64)) * 0.25
    w_out[0, :] *= float(outlier_scale)
    return sine_wave, act_relu, w_out


def _ref_e13_04(
    hop_duration_ms: float = 80.0,
    jitter_buffer_ms: float = 45.0,
    alpha_asg: float = 0.78,
) -> dict[str, Any]:
    chunk_ms = _canonical_e13_04_chunks()
    m_nojbuf = streaming_metrics_summary(
        chunk_ms, float(hop_duration_ms), header_byte_ms=14.0, first_pcm_ms=218.0, jitter_buffer_ms=0.0
    )
    m_jbuf = streaming_metrics_summary(
        chunk_ms,
        float(hop_duration_ms),
        header_byte_ms=14.0,
        first_pcm_ms=218.0,
        jitter_buffer_ms=float(jitter_buffer_ms),
    )
    spec_exact = speculative_codec_speedup(alpha_accept=0.35, draft_len=4, draft_cost_ratio=0.12)
    spec_asg = speculative_codec_speedup(alpha_accept=float(alpha_asg), draft_len=4, draft_cost_ratio=0.12)
    return {
        "ttfb_ms": m_nojbuf["ttfb_ms"],
        "ttfa_ms": m_nojbuf["ttfa_ms"],
        "header_trap_gap_ms": m_nojbuf["header_illusion_gap_ms"],
        "mean_rtf": round(m_nojbuf["mean_rtf"], 4),
        "rtfx": round(m_nojbuf["rtfx"], 3),
        "jitter_mad_ms": round(m_nojbuf["jitter_mad_ms"], 3),
        "late_chunks_no_jbuf": m_nojbuf["late_chunk_count"],
        "interruptions_no_jbuf": m_nojbuf["interruption_count"],
        "pause_ms_no_jbuf": m_nojbuf["pause_ms"],
        "interruptions_jbuf45": m_jbuf["interruption_count"],
        "pause_ms_jbuf45": m_jbuf["pause_ms"],
        "stalls_no_jbuf": int(m_nojbuf["stall_count"]),
        "max_lateness_ms": round(m_nojbuf["max_lateness_ms"], 1),
        "stalls_jbuf45": int(m_jbuf["stall_count"]),
        "exact_spec_speedup_x": round(spec_exact["effective_speedup_x"], 3),
        "asg_spec_speedup_x": round(spec_asg["effective_speedup_x"], 3),
    }


def _ref_e13_07(
    bits_low: int = 4,
    outlier_scale: float = 12.0,
) -> dict[str, Any]:
    sine_wave, act_relu, w_out = _canonical_e13_07_signals(outlier_scale=outlier_scale)
    q8_sin = uniform_quantize_symmetric(sine_wave, bits=8)
    q4_sin = uniform_quantize_symmetric(sine_wave, bits=int(bits_low))
    sym_relu = uniform_quantize_symmetric(act_relu, bits=int(bits_low))
    asym_relu = uniform_quantize_asymmetric(act_relu, bits=int(bits_low))
    pt_pc = per_tensor_vs_per_channel_sqnr(w_out, bits=int(bits_low))
    return {
        "sin_int8_sqnr_db": round(float(q8_sin["sqnr_db"]), 2),
        "sin_int8_pcm_theory_db": round(pcm_sqnr_db(8), 2),
        "sin_int4_sqnr_db": round(float(q4_sin["sqnr_db"]), 2),
        "relu_int4_sym_sqnr_db": round(float(sym_relu["sqnr_db"]), 2),
        "relu_int4_asym_sqnr_db": round(float(asym_relu["sqnr_db"]), 2),
        "outlier_per_tensor_sqnr_db": round(pt_pc["per_tensor_sqnr_db"], 2),
        "outlier_per_channel_sqnr_db": round(pt_pc["per_channel_sqnr_db"], 2),
        "per_channel_gain_db": round(pt_pc["sqnr_gain_db"], 2),
    }


def _call_e13_04(
    hop_duration_ms: float = 80.0,
    jitter_buffer_ms: float = 45.0,
    alpha_asg: float = 0.78,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    return stubs.todo_e13_04_hop_normalized_rtf(
        _canonical_e13_04_chunks(),
        float(hop_duration_ms),
        jitter_buffer_ms=float(jitter_buffer_ms),
        alpha_asg=float(alpha_asg),
        header_byte_ms=14.0,
        first_pcm_ms=218.0,
    )


def _call_e13_07(
    bits_low: int = 4,
    outlier_scale: float = 12.0,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    sine_wave, act_relu, w_out = _canonical_e13_07_signals(outlier_scale=outlier_scale)
    return stubs.todo_e13_07_hetero_quant_sqnr(
        sine_wave,
        act_relu,
        w_out,
        bits_low=int(bits_low),
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E14-04": StudentTaskSpec(
        id="E14-04",
        stub_file="codes/chapters/ch13/student/stubs.py",
        todo_fn_name="todo_e13_04_hop_normalized_rtf",
        fn=_call_e13_04,
        ref_param_fn=_ref_e13_04,
        params=(
            ParamSpec("hop_duration_ms", "float", 80.0, min_val=20.0, max_val=200.0, desc_zh="新音频帧跳时长 (ms)", desc_en="New audio hop duration (ms)"),
            ParamSpec("jitter_buffer_ms", "float", 45.0, min_val=0.0, max_val=150.0, desc_zh="抖动缓冲大小 (ms)", desc_en="Playout jitter buffer size (ms)"),
            ParamSpec("alpha_asg", "float", 0.78, min_val=0.0, max_val=0.99, desc_zh="ASG 投机解码接受率", desc_en="ASG speculative acceptance probability"),
        ),
        goal_zh="计算按 hop 归一化的流式 RTF、WAV 头陷阱、卡顿次数与 ASG 投机加速比。",
        goal_en="Compute hop-normalized streaming RTF, WAV header trap gap, playout stalls, and ASG speculative speedup.",
        hint_zh="RTF 分母必须使用新音频 hop_duration_ms，而非重叠窗口长度。",
        hint_en="Always normalize streaming RTF by the new hop_duration_ms, not the overlapped window length.",
    ),
    "E14-07": StudentTaskSpec(
        id="E14-07",
        stub_file="codes/chapters/ch13/student/stubs.py",
        todo_fn_name="todo_e13_07_hetero_quant_sqnr",
        fn=_call_e13_07,
        ref_param_fn=_ref_e13_07,
        params=(
            ParamSpec("bits_low", "int", 4, choices=(2, 3, 4, 6, 8), desc_zh="低比特量化位宽", desc_en="Low-bit quantization width"),
            ParamSpec("outlier_scale", "float", 12.0, min_val=1.0, max_val=32.0, desc_zh="离群通道放大倍数", desc_en="Outlier channel scale factor"),
        ),
        goal_zh="验证 6.02B+1.76 理论 SQNR、ReLU 非对称量化与每通道离群值挽回增益。",
        goal_en="Verify 6.02B+1.76 theoretical SQNR, asymmetric ReLU quantization, and per-channel outlier rescue.",
        hint_zh="每张量量化会被单个离群通道拉大步长，而每通道独立缩放可隔离该误差。",
        hint_en="Per-tensor scaling expands the step size for one outlier row; per-channel scaling isolates it.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
