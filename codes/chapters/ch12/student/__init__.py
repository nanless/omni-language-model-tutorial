"""Student micro-lab task registry for Chapter 12 (3 tasks: E12-01, E12-05, E12-09)."""

from __future__ import annotations

from typing import Any

import numpy as np

from codes.chapters.ch12.chapter12_experiments import (
    _cached_speech_probe,
    _default_stage_specs,
)
from codes.chapters.ch12.core.latency_simulator import (
    StageSpec,
    _generate_loss_mask,
    analytic_stage_sum_moments,
    log_spectral_distance_db,
    simulate_packet_loss_plc,
    sqnr_db,
)
from codes.chapters.ch12.core.turn_rollback_memory import (
    PlaybackSyncTracker,
    WordTimestamp,
    truncate_context_on_barge_in,
)
from codes.chapters.ch12.student import stubs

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


def _scale_stages(stages: list[StageSpec], factor: float) -> list[StageSpec]:
    return [
        StageSpec(s.name, s.floor_ms * factor, s.median_excess_ms * factor, s.sigma_ln)
        for s in stages
    ]


def _stages_as_tuples(stages: list[StageSpec]) -> list[tuple[str, float, float, float]]:
    return [(s.name, float(s.floor_ms), float(s.median_excess_ms), float(s.sigma_ln)) for s in stages]


def _canonical_e12_09_words() -> list[WordTimestamp]:
    sentence = [
        "Your", "reservation", "for", "Tuesday", "morning", "is",
        "confirmed", "and", "your", "six", "digit", "code",
        "is", "eight", "four", "nine", "two", "one",
        "seven", "please", "save", "it", "for", "checkin",
    ]
    return [
        WordTimestamp(w, i * 333.3, (i + 1) * 333.3, mark_id=f"m{i // 4}")
        for i, w in enumerate(sentence)
    ]


def _boundary_click_mse(x: np.ndarray, y: np.ndarray, mask: np.ndarray, frame_len: int) -> float:
    n_frames = mask.size
    edge_jumps: list[float] = []
    for f_idx in range(1, n_frames):
        if mask[f_idx] or mask[f_idx - 1]:
            pos = f_idx * frame_len
            jump_rec = abs(float(y[pos] - y[pos - 1]))
            jump_ref = abs(float(x[pos] - x[pos - 1]))
            edge_jumps.append((jump_rec - jump_ref) ** 2)
    return float(np.mean(edge_jumps)) if edge_jumps else 0.0


def _ref_e12_01(
    s2s_scale: float = 1.0,
    typical_scale: float = 1.0,
) -> dict[str, Any]:
    cascade_typical, cascade_opt, native_s2s = _default_stage_specs()
    m_typ = analytic_stage_sum_moments(_scale_stages(cascade_typical, float(typical_scale)))
    m_opt = analytic_stage_sum_moments(cascade_opt)
    m_s2s = analytic_stage_sum_moments(_scale_stages(native_s2s, float(s2s_scale)))
    return {
        "cascade_typical_sum_p50_ms": round(m_typ["sum_stage_medians_ms"], 1),
        "cascade_opt_sum_p50_ms": round(m_opt["sum_stage_medians_ms"], 1),
        "native_s2s_sum_p50_ms": round(m_s2s["sum_stage_medians_ms"], 1),
        "s2s_vs_typical_reduction_pct": round(
            100.0 * (1.0 - m_s2s["sum_stage_medians_ms"] / m_typ["sum_stage_medians_ms"]), 2
        ),
    }


def _ref_e12_05(
    loss_rate: float = 0.05,
    burst_prob: float = 0.35,
    frame_ms: float = 20.0,
) -> dict[str, Any]:
    probe = _cached_speech_probe()
    plc_zero = simulate_packet_loss_plc(
        probe,
        sample_rate=16000,
        frame_ms=float(frame_ms),
        loss_rate=float(loss_rate),
        burst_prob=float(burst_prob),
        mode="zero",
        seed=1005,
    )
    plc_lin = simulate_packet_loss_plc(
        probe,
        sample_rate=16000,
        frame_ms=float(frame_ms),
        mode="linear_plc",
        loss_mask=plc_zero["loss_mask"],
    )
    click_red_pct = 100.0 * (1.0 - float(plc_lin["boundary_click_mse"]) / max(float(plc_zero["boundary_click_mse"]), 1e-12))
    return {
        "lost_frames": int(plc_zero["n_lost_frames"]),
        "zero_snr_db": round(float(plc_zero["snr_db"]), 2),
        "linear_plc_snr_db": round(float(plc_lin["snr_db"]), 2),
        "snr_gain_db": round(float(plc_lin["snr_db"]) - float(plc_zero["snr_db"]), 2),
        "zero_lsd_db": round(float(plc_zero["lsd_db"]), 2),
        "linear_plc_lsd_db": round(float(plc_lin["lsd_db"]), 2),
        "click_mse_reduction_pct": round(click_red_pct, 2),
    }


def _ref_e12_09(
    played_audio_ms: float = 2150.0,
    tts_rtf: float = 0.15,
) -> dict[str, Any]:
    words = _canonical_e12_09_words()
    tracker = PlaybackSyncTracker(tts_rtf=float(tts_rtf))
    synth_wall_ms = tracker.push_synthesized_words(words)
    tracker.advance_playout(float(played_audio_ms))
    rb_openai = tracker.handle_barge_in(mode="audio_end_ms")
    rb_twilio = tracker.handle_barge_in(mode="twilio_mark")
    history = [(i, words[i].word) for i in rb_openai["heard_indices"]]
    audit = truncate_context_on_barge_in(words, tracker.played_audio_ms, written_indices=[i for i, _ in history])
    return {
        "total_audio_ms": round(float(rb_openai["total_audio_ms"]), 1),
        "synth_wall_ms": round(synth_wall_ms, 1),
        "played_ms": float(rb_openai["played_ms"]),
        "unplayed_buffered_ms": round(float(rb_openai["unplayed_buffered_ms"]), 1),
        "openai_heard_words": int(rb_openai["heard_word_count"]),
        "twilio_mark_heard_words": int(rb_twilio["heard_word_count"]),
        "naive_phantom_pct": round(100.0 * float(rb_openai["naive_phantom_ratio"]), 2),
        "rollback_phantom_words": int(audit["rollback_phantom_words"]),
        "tts_waste_ratio_pct": round(100.0 * float(rb_openai["tts_barge_in_waste_ratio"]), 2),
    }


def _call_e12_01(
    s2s_scale: float = 1.0,
    typical_scale: float = 1.0,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    cascade_typical, cascade_opt, native_s2s = _default_stage_specs()
    return stubs.todo_e12_01_v2v_latency_budget(
        _stages_as_tuples(_scale_stages(cascade_typical, float(typical_scale))),
        _stages_as_tuples(cascade_opt),
        _stages_as_tuples(_scale_stages(native_s2s, float(s2s_scale))),
    )


def _call_e12_05(
    loss_rate: float = 0.05,
    burst_prob: float = 0.35,
    frame_ms: float = 20.0,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    sample_rate = 16000
    probe = _cached_speech_probe().copy()
    frame_samples = int(round(sample_rate * float(frame_ms) / 1000.0))
    n_frames = probe.size // frame_samples
    mask = _generate_loss_mask(n_frames, float(loss_rate), float(burst_prob), seed=1005)
    out = stubs.todo_e12_05_opus_causal_linear_plc(
        probe,
        mask,
        frame_samples,
        sample_rate=sample_rate,
    )
    zero_y = np.asarray(out["zerofill_pcm"], dtype=np.float64)
    plc_y = np.asarray(out["plc_pcm"], dtype=np.float64)
    zero_snr = float(sqnr_db(probe, zero_y))
    plc_snr = float(sqnr_db(probe, plc_y))
    zero_lsd = float(log_spectral_distance_db(probe, zero_y))
    plc_lsd = float(log_spectral_distance_db(probe, plc_y))
    zero_click = _boundary_click_mse(probe, zero_y, mask, frame_samples)
    plc_click = _boundary_click_mse(probe, plc_y, mask, frame_samples)
    click_red_pct = 100.0 * (1.0 - plc_click / max(zero_click, 1e-12))
    return {
        "lost_frames": int(np.sum(mask)),
        "zero_snr_db": round(zero_snr, 2),
        "linear_plc_snr_db": round(plc_snr, 2),
        "snr_gain_db": round(plc_snr - zero_snr, 2),
        "zero_lsd_db": round(zero_lsd, 2),
        "linear_plc_lsd_db": round(plc_lsd, 2),
        "click_mse_reduction_pct": round(click_red_pct, 2),
    }


def _call_e12_09(
    played_audio_ms: float = 2150.0,
    tts_rtf: float = 0.15,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    words = [
        {
            "word": w.word,
            "start_ms": float(w.start_ms),
            "end_ms": float(w.end_ms),
            "mark_id": w.mark_id,
        }
        for w in _canonical_e12_09_words()
    ]
    return stubs.todo_e12_09_played_ms_context_rollback(
        words,
        float(played_audio_ms),
        tts_rtf=float(tts_rtf),
        min_word_coverage=0.5,
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E10-01": StudentTaskSpec(
        id="E10-01",
        stub_file="codes/chapters/ch12/student/stubs.py",
        todo_fn_name="todo_e12_01_v2v_latency_budget",
        fn=_call_e12_01,
        ref_param_fn=_ref_e12_01,
        params=(
            ParamSpec("s2s_scale", "float", 1.0, min_val=0.5, max_val=2.0, desc_zh="原生 S2S 延迟缩放因子", desc_en="Native S2S latency scale factor"),
            ParamSpec("typical_scale", "float", 1.0, min_val=0.5, max_val=2.0, desc_zh="常规级联延迟缩放因子", desc_en="Typical cascade latency scale factor"),
        ),
        goal_zh="计算三种语音代理范式（常规级联、优化级联、原生 S2S）的逐跳中位延迟预算。",
        goal_en="Compute stage-sum median latency budgets across typical cascade, optimized cascade, and native S2S paradigms.",
        hint_zh="每个阶段的中位数为 floor_ms + median_excess_ms，求和即可。",
        hint_en="Sum floor_ms + median_excess_ms over each topology's stages.",
    ),
    "E10-05": StudentTaskSpec(
        id="E10-05",
        stub_file="codes/chapters/ch12/student/stubs.py",
        todo_fn_name="todo_e12_05_opus_causal_linear_plc",
        fn=_call_e12_05,
        ref_param_fn=_ref_e12_05,
        params=(
            ParamSpec("loss_rate", "float", 0.05, min_val=0.01, max_val=0.25, desc_zh="丢包率", desc_en="Packet loss rate"),
            ParamSpec("burst_prob", "float", 0.35, min_val=0.0, max_val=0.9, desc_zh="突发丢包转移概率", desc_en="Burst loss continuation probability"),
            ParamSpec("frame_ms", "float", 20.0, choices=(10.0, 20.0, 40.0), desc_zh="帧长 (ms)", desc_en="Packet frame duration (ms)"),
        ),
        goal_zh="对比零填充与因果自相关门控线性 PLC 在 20 ms 突发丢包下的 SNR、LSD 与咔嗒声抑制。",
        goal_en="Compare zero-fill vs causal autocorrelation-gated linear PLC on SNR, LSD, and boundary click MSE.",
        hint_zh="对两种模式复用同一份 loss_mask，按周期性阈值 0.45 切换音高延拓与指数衰减。",
        hint_en="Reuse the provided loss_mask across both modes and gate pitch extrapolation vs exponential decay at periodicity >= 0.45.",
    ),
    "E10-09": StudentTaskSpec(
        id="E10-09",
        stub_file="codes/chapters/ch12/student/stubs.py",
        todo_fn_name="todo_e12_09_played_ms_context_rollback",
        fn=_call_e12_09,
        ref_param_fn=_ref_e12_09,
        params=(
            ParamSpec("played_audio_ms", "float", 2150.0, min_val=500.0, max_val=7500.0, desc_zh="打断时客户端已播时长 (ms)", desc_en="Played audio duration at barge-in (ms)"),
            ParamSpec("tts_rtf", "float", 0.15, min_val=0.05, max_val=1.0, desc_zh="TTS 实时率 RTF", desc_en="TTS synthesis real-time factor"),
        ),
        goal_zh="实现基于客户端已播毫秒数的上下文回滚并审计幻影历史与 TTS 浪费。",
        goal_en="Implement client-synced played-millisecond context rollback and audit phantom history and TTS waste.",
        hint_zh="区分 audio_end_ms 词级截断与 twilio_mark 标记级截断的已听词数差异。",
        hint_en="Contrast exact audio_end_ms word truncation against coarse twilio_mark rollback.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
