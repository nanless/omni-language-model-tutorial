"""Student micro-lab task registry for Chapter 14 (2 tasks: E14-01, E14-10)."""

from __future__ import annotations

from typing import Any

from codes.chapters.ch14.core.license_and_selection import (
    DEFAULT_LICENSE_CATALOG,
    evaluate_four_layer_license,
)
from codes.chapters.ch14.core.text_normalization import compute_cer, levenshtein_align
from codes.chapters.ch14.student import stubs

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


def _canonical_e14_10_stacks() -> dict[str, list[dict[str, str]]]:
    return {
        "qwen25_7b": [{"name": "Qwen2.5-Omni-7B"}],
        "qwen25_3b": [{"name": "Qwen2.5-Omni-3B"}],
        "f5_tts_emilia": [{"name": "F5-TTS"}],
        "qwen3_tts_clean": [{"name": "Qwen3-TTS-12Hz"}, {"name": "AudioSeal"}],
        "pipecat_livekit_td": [{"name": "livekit-turn-detector"}, {"name": "silero-vad"}],
        "pipecat_smart_turn": [{"name": "pipecat-smart-turn-v3"}, {"name": "silero-vad"}],
        "avatar_insightface": [{"name": "LivePortrait"}],
        "meeting_sortformer": [{"name": "NeMo-Parakeet-TDT-0.6B-v2"}, {"name": "NeMo-Sortformer"}],
    }


def _ref_e14_01(halluc_repeats: int = 4) -> dict[str, Any]:
    toy = levenshtein_align(
        ["we", "test", "clean", "speech", "models", "on", "real", "data"],
        ["we", "build", "clean", "speech", "on", "real", "audio", "data"],
    )
    halluc = levenshtein_align(
        ["hello", "world"],
        ["hello", "world"] + ["thank", "you"] * int(halluc_repeats),
    )
    cer_zh = compute_cer("今天天气非常好", "今天气非常的好")
    return {
        "toy_n_ref": toy["n_ref"],
        "toy_n_c": toy["n_correct"],
        "toy_n_s": toy["n_sub"],
        "toy_n_d": toy["n_del"],
        "toy_n_i": toy["n_ins"],
        "toy_wer": round(toy["error_rate"], 4),
        "halluc_wer": round(halluc["error_rate"], 4),
        "zh_cer": round(cer_zh["cer"], 4),
    }


def _ref_e14_10(
    revenue_arr_usd: int = 2_000_000,
    on_device_edge: bool = False,
) -> dict[str, Any]:
    comm_pipecat_policy = {
        "commercial": True,
        "on_device_edge": bool(on_device_edge),
        "framework": "pipecat",
        "revenue_arr_usd": int(revenue_arr_usd),
    }
    stacks = _canonical_e14_10_stacks()
    reports = {k: evaluate_four_layer_license(v, comm_pipecat_policy) for k, v in stacks.items()}
    verdicts = {k: r["overall_verdict"] for k, r in reports.items()}
    return {
        "verdicts": verdicts,
        "n_blocked": sum(1 for v in verdicts.values() if v == "BLOCK"),
        "n_shippable": sum(1 for v in verdicts.values() if v != "BLOCK"),
    }


def _call_e14_01(
    halluc_repeats: int = 4,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    toy = stubs.todo_e14_01_levenshtein_wer_cer(
        ["we", "test", "clean", "speech", "models", "on", "real", "data"],
        ["we", "build", "clean", "speech", "on", "real", "audio", "data"],
    )
    halluc = stubs.todo_e14_01_levenshtein_wer_cer(
        ["hello", "world"],
        ["hello", "world"] + ["thank", "you"] * int(halluc_repeats),
    )
    cer_zh = stubs.todo_e14_01_levenshtein_wer_cer(
        list("今天天气非常好"),
        list("今天气非常的好"),
    )
    return {
        "toy_n_ref": int(toy["n_ref"]),
        "toy_n_c": int(toy["n_correct"]),
        "toy_n_s": int(toy["n_sub"]),
        "toy_n_d": int(toy["n_del"]),
        "toy_n_i": int(toy["n_ins"]),
        "toy_wer": round(float(toy["error_rate"]), 4),
        "halluc_wer": round(float(halluc["error_rate"]), 4),
        "zh_cer": round(float(cer_zh["error_rate"]), 4),
    }


def _call_e14_10(
    revenue_arr_usd: int = 2_000_000,
    on_device_edge: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    comm_pipecat_policy = {
        "commercial": True,
        "on_device_edge": bool(on_device_edge),
        "framework": "pipecat",
        "revenue_arr_usd": int(revenue_arr_usd),
    }
    return stubs.todo_e14_10_four_layer_license_audit(
        _canonical_e14_10_stacks(),
        DEFAULT_LICENSE_CATALOG,
        comm_pipecat_policy,
    )


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E15-01": StudentTaskSpec(
        id="E15-01",
        stub_file="codes/chapters/ch14/student/stubs.py",
        todo_fn_name="todo_e14_01_levenshtein_wer_cer",
        fn=_call_e14_01,
        ref_param_fn=_ref_e14_01,
        params=(
            ParamSpec("halluc_repeats", "int", 4, min_val=0, max_val=20, desc_zh="静音幻觉重复次数", desc_en="Silence-loop hallucination repeat count"),
        ),
        goal_zh="实现最小编辑距离 WER/CER 并验证无界插入幻觉可突破 100%。",
        goal_en="Implement Levenshtein WER/CER alignment and demonstrate >100% silence-loop insertion hallucination.",
        hint_zh="验证守恒式 N_C + N_S + N_D == N_ref 且 N_C + N_S + N_I == N_hyp。",
        hint_en="Check invariants N_C + N_S + N_D == N_ref and N_C + N_S + N_I == N_hyp.",
    ),
    "E15-10": StudentTaskSpec(
        id="E15-10",
        stub_file="codes/chapters/ch14/student/stubs.py",
        todo_fn_name="todo_e14_10_four_layer_license_audit",
        fn=_call_e14_10,
        ref_param_fn=_ref_e14_10,
        params=(
            ParamSpec("revenue_arr_usd", "int", 2_000_000, min_val=0, max_val=100_000_000, desc_zh="年化营收 ARR (USD; 如需测试 10M 上限请加入 LTX-2 栈)", desc_en="Annual recurring revenue ARR (USD; gate triggers at >=10M for Community-Cap-10M-ARR tags)"),
            ParamSpec("on_device_edge", "bool", False, desc_zh="是否端侧分发 (对 TEN-VAD 等 NoEdge 栈生效)", desc_en="On-device edge redistribution flag (triggers on NoEdge tags such as TEN-VAD)"),
        ),
        goal_zh="执行代码、权重、训练数据与传递依赖四层商用许可证门禁审计。",
        goal_en="Run the 4-layer commercial license gate audit across code, weights, training data, and dependencies.",
        hint_zh="任意一层出现 BLOCK 即判定整体 BLOCK。",
        hint_en="Any BLOCK across the four layers yields an overall BLOCK verdict.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
