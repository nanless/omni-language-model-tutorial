"""Student micro-lab task registry for Chapter 11 (3 tasks: E11-02, E11-05, E11-06)."""

from __future__ import annotations

from typing import Any

from codes.chapters.ch11.core.duplex_state_machine import (
    DuplexFSMConfig,
    run_duplex_fsm_trace,
)
from codes.chapters.ch11.core.vad_eot_hangover import (
    classify_overlap_event,
    vad_hysteresis_hangover,
)
from codes.chapters.ch11.student import stubs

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


def _canonical_e11_05_scenario() -> list[dict[str, Any]]:
    return (
        [{"p_usr_vad": 0.05, "p_eot": 0.0, "p_int": 0.0, "event_tag": "idle"}] * 2
        + [{"p_usr_vad": 0.90, "p_eot": 0.10, "p_int": 0.0, "event_tag": "usr_speech"}] * 3
        + [{"p_usr_vad": 0.10, "p_eot": 0.20, "p_int": 0.0, "event_tag": "hesitation_pause"}] * 4
        + [{"p_usr_vad": 0.88, "p_eot": 0.25, "p_int": 0.0, "event_tag": "usr_speech"}] * 2
        + [{"p_usr_vad": 0.08, "p_eot": 0.88, "p_int": 0.0, "event_tag": "trp_complete", "sys_turn_frames": 14}]
        + [{"p_usr_vad": 0.05, "p_eot": 0.0, "p_int": 0.0, "event_tag": "sys_only"}] * 2
        + [{"p_usr_vad": 0.82, "p_eot": 0.0, "p_int": 0.18, "event_tag": "user_backchannel"}] * 3
        + [{"p_usr_vad": 0.06, "p_eot": 0.0, "p_int": 0.0, "event_tag": "sys_only"}] * 2
        + [{"p_usr_vad": 0.92, "p_eot": 0.0, "p_int": 0.85, "event_tag": "true_bargein"}] * 3
    )


def _canonical_e11_06_events(
    bc_lexical_prior: float = 0.92,
    barge_duration_ms: float = 520.0,
) -> dict[str, dict[str, float]]:
    return {
        "backchannel": {
            "duration_ms": 280.0,
            "onset_slope_db_per_100ms": 7.0,
            "p_lexical_backchannel": float(bc_lexical_prior),
            "snr_db": 14.0,
            "harmonicity": 0.80,
        },
        "barge_in": {
            "duration_ms": float(barge_duration_ms),
            "onset_slope_db_per_100ms": 18.0,
            "p_lexical_backchannel": 0.05,
            "snr_db": 16.0,
            "harmonicity": 0.82,
        },
        "side_talk": {
            "duration_ms": 900.0,
            "onset_slope_db_per_100ms": 10.0,
            "p_lexical_backchannel": 0.10,
            "snr_db": 1.2,
            "harmonicity": 0.72,
        },
        "ambient_noise": {
            "duration_ms": 190.0,
            "onset_slope_db_per_100ms": 22.0,
            "p_lexical_backchannel": 0.00,
            "snr_db": 15.0,
            "harmonicity": 0.18,
        },
    }


def _ref_e11_02(
    thresh_high: float = 0.65,
    thresh_low: float = 0.35,
    hop_ms: float = 20.0,
) -> dict[str, Any]:
    p_vad = (
        [0.05] * 2
        + [0.90] * 11
        + [0.15] * 4
        + [0.88] * 10
        + [0.12] * 12
        + [0.86] * 7
        + [0.08] * 15
    )
    h0 = vad_hysteresis_hangover(
        p_vad, thresh_high=float(thresh_high), thresh_low=float(thresh_low), hangover_frames=1, hop_ms=float(hop_ms)
    )
    h5 = vad_hysteresis_hangover(
        p_vad, thresh_high=float(thresh_high), thresh_low=float(thresh_low), hangover_frames=5, hop_ms=float(hop_ms)
    )
    h13 = vad_hysteresis_hangover(
        p_vad, thresh_high=float(thresh_high), thresh_low=float(thresh_low), hangover_frames=13, hop_ms=float(hop_ms)
    )
    return {
        "hang_20ms_endpoints": h0["n_endpoints"],
        "hang_100ms_endpoints": h5["n_endpoints"],
        "hang_260ms_endpoints": h13["n_endpoints"],
        "hang_20ms_tax_ms": h0["hangover_tax_ms"],
        "hang_100ms_tax_ms": h5["hangover_tax_ms"],
        "hang_260ms_tax_ms": h13["hangover_tax_ms"],
    }


def _ref_e11_05(
    vad_thresh: float = 0.5,
    eot_thresh: float = 0.65,
    int_thresh: float = 0.65,
) -> dict[str, Any]:
    scenario = _canonical_e11_05_scenario()
    fsm_full = run_duplex_fsm_trace(
        scenario,
        DuplexFSMConfig(
            vad_thresh=float(vad_thresh),
            eot_commit_thresh=float(eot_thresh),
            bargein_intent_thresh=float(int_thresh),
            naive_vad_only=False,
        ),
    )
    fsm_naive = run_duplex_fsm_trace(
        scenario,
        DuplexFSMConfig(
            vad_thresh=float(vad_thresh),
            eot_commit_thresh=float(eot_thresh),
            bargein_intent_thresh=float(int_thresh),
            naive_vad_only=True,
        ),
    )
    return {
        "full_visited_states": fsm_full["summary"]["visited_states"],
        "full_premature_takeovers": fsm_full["summary"]["premature_takeovers"],
        "full_backchannel_through": fsm_full["summary"]["backchannel_through"],
        "full_bargein_yields": fsm_full["summary"]["bargein_yields"],
        "naive_premature_takeovers": fsm_naive["summary"]["premature_takeovers"],
        "naive_false_backchannel_halts": fsm_naive["summary"]["false_backchannel_halts"],
    }


def _ref_e11_06(
    bc_lexical_prior: float = 0.92,
    barge_duration_ms: float = 520.0,
) -> dict[str, Any]:
    events = _canonical_e11_06_events(bc_lexical_prior=bc_lexical_prior, barge_duration_ms=barge_duration_ms)
    return {k: classify_overlap_event(**v) for k, v in events.items()}


def _call_e11_02(**kwargs: Any) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    return stubs.todo_e11_02_vad_schmitt_hysteresis(**kwargs)


def _call_e11_05(
    vad_thresh: float = 0.5,
    eot_thresh: float = 0.65,
    int_thresh: float = 0.65,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    scenario = _canonical_e11_05_scenario()
    return stubs.todo_e11_05_duplex_five_state_fsm(
        scenario,
        vad_thresh=float(vad_thresh),
        eot_thresh=float(eot_thresh),
        int_thresh=float(int_thresh),
        sys_turn_frames=14,
    )


def _call_e11_06(
    bc_lexical_prior: float = 0.92,
    barge_duration_ms: float = 520.0,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    events = _canonical_e11_06_events(bc_lexical_prior=bc_lexical_prior, barge_duration_ms=barge_duration_ms)
    return stubs.todo_e11_06_overlap_discrimination(events)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E11-02": StudentTaskSpec(
        id="E11-02",
        stub_file="codes/chapters/ch11/student/stubs.py",
        todo_fn_name="todo_e11_02_vad_schmitt_hysteresis",
        fn=_call_e11_02,
        ref_param_fn=_ref_e11_02,
        params=(
            ParamSpec("thresh_high", "float", 0.65, min_val=0.4, max_val=0.95, desc_zh="起音高阈值", desc_en="Onset high probability threshold"),
            ParamSpec("thresh_low", "float", 0.35, min_val=0.1, max_val=0.6, desc_zh="保持低阈值", desc_en="Hold low probability threshold"),
            ParamSpec("hop_ms", "float", 20.0, min_val=5.0, max_val=80.0, desc_zh="帧移 (ms)", desc_en="Frame hop duration (ms)"),
        ),
        goal_zh="实现施密特双阈值 VAD 迟滞状态机并量化 hangover 延迟税。",
        goal_en="Implement dual-threshold Schmitt trigger VAD hysteresis and quantify the hangover latency tax.",
        hint_zh="注意在语音状态中只有 p >= thresh_low 才重置 hangover 倒计时；静音帧先减 1 再判 0。",
        hint_en="In the speech state, reset hangover on p >= thresh_low; on silent frames decrement before checking == 0.",
    ),
    "E11-05": StudentTaskSpec(
        id="E11-05",
        stub_file="codes/chapters/ch11/student/stubs.py",
        todo_fn_name="todo_e11_05_duplex_five_state_fsm",
        fn=_call_e11_05,
        ref_param_fn=_ref_e11_05,
        params=(
            ParamSpec("vad_thresh", "float", 0.5, min_val=0.2, max_val=0.9, desc_zh="VAD 阈值 (敏感边界 >0.82)", desc_en="User VAD threshold (sensitive above 0.82)"),
            ParamSpec("eot_thresh", "float", 0.65, min_val=0.3, max_val=0.95, desc_zh="语义 EOT 阈值 (敏感边界 >0.88 或 <=0.20)", desc_en="Semantic EOT threshold (sensitive >0.88 or <=0.20)"),
            ParamSpec("int_thresh", "float", 0.65, min_val=0.3, max_val=0.95, desc_zh="真打断阈值 (敏感边界 <=0.18 或 >0.85)", desc_en="True barge-in interruption threshold (sensitive <=0.18 or >0.85)"),
        ),
        goal_zh="对比 Lu et al. 五态全双工状态机与朴素二态 VAD 的抢话与误打断行为。",
        goal_en="Compare the Lu et al. 5-state full-duplex FSM against a naive binary-VAD baseline.",
        hint_zh="WAIT 状态避免停顿抢话，DUAL 状态容纳非打断附和语音。",
        hint_en="Use WAIT to prevent premature takeover during pauses and DUAL to tolerate non-interrupting backchannels.",
    ),
    "E11-06": StudentTaskSpec(
        id="E11-06",
        stub_file="codes/chapters/ch11/student/stubs.py",
        todo_fn_name="todo_e11_06_overlap_discrimination",
        fn=_call_e11_06,
        ref_param_fn=_ref_e11_06,
        params=(
            ParamSpec("bc_lexical_prior", "float", 0.92, min_val=0.0, max_val=1.0, desc_zh="附和词先验概率", desc_en="Backchannel lexical prior probability"),
            ParamSpec("barge_duration_ms", "float", 520.0, min_val=100.0, max_val=1200.0, desc_zh="真打断持续时长 (ms)", desc_en="True barge-in duration (ms)"),
        ),
        goal_zh="实现四类重叠语音（附和、真打断、旁人说话、环境噪声）声学语义判别。",
        goal_en="Implement 4-class acoustic-semantic overlap discrimination (backchannel, barge-in, side-talk, ambient noise).",
        hint_zh="先过滤低谐波噪声与低 SNR 旁人说话，再对剩余事件计算加权打断分。",
        hint_en="Filter low-harmonicity noise and low-SNR side-talk first, then compute the weighted barge-in score.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
