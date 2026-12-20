"""Chapter 1 student micro-lab registry (E01-02, E01-04)."""
from __future__ import annotations

from typing import Any

from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
from codes.chapters.ch01.core.rate_mismatch import (
    attention_flops_vs_rate,
    compute_rate_ladder,
)
from . import stubs as _stubs


def student_run_e01_02(*, text_rate_tps: float = 4.0, trace: bool = False) -> dict[str, Any]:
    tr = float(text_rate_tps)
    ladder_60 = _stubs.todo_e01_02_rate_ladder(60.0, tr)
    ladder_600 = _stubs.todo_e01_02_rate_ladder(600.0, tr)
    if trace:
        print(f"[E01-02] text_rate={tr} tps")
    return {
        "units_60s": {
            "pcm_24k": ladder_60["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_60["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_60["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_60["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_60["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_60["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_60["speech_text_4tps"]["temporal_steps"],
        },
        "units_600s": {
            "pcm_24k": ladder_600["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_600["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_600["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_600["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_600["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_600["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_600["speech_text_4tps"]["temporal_steps"],
        },
        "ratio_pcm_vs_text": round(float(ladder_60["pcm_24k"]["ratio_temporal_vs_text"]), 2),
        "ratio_encodec_flat_vs_text": round(float(ladder_60["encodec_75hz_q8"]["ratio_flattened_vs_text"]), 2),
        "ratio_mimi_temporal_vs_text": round(float(ladder_60["mimi_12p5hz_q8"]["ratio_temporal_vs_text"]), 4),
    }


def _ref_e01_02(*, text_rate_tps: float = 4.0) -> dict[str, Any]:
    tr = float(text_rate_tps)
    ladder_60 = {r["id"]: r for r in compute_rate_ladder(60.0, text_rate_tps=tr)}
    ladder_600 = {r["id"]: r for r in compute_rate_ladder(600.0, text_rate_tps=tr)}
    return {
        "units_60s": {
            "pcm_24k": ladder_60["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_60["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_60["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_60["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_60["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_60["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_60["speech_text_4tps"]["temporal_steps"],
        },
        "units_600s": {
            "pcm_24k": ladder_600["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_600["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_600["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_600["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_600["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_600["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_600["speech_text_4tps"]["temporal_steps"],
        },
        "ratio_pcm_vs_text": round(ladder_60["pcm_24k"]["ratio_temporal_vs_text"], 2),
        "ratio_encodec_flat_vs_text": round(ladder_60["encodec_75hz_q8"]["ratio_flattened_vs_text"], 2),
        "ratio_mimi_temporal_vs_text": round(ladder_60["mimi_12p5hz_q8"]["ratio_temporal_vs_text"], 4),
    }


def student_run_e01_04(*, duration_s: float = 600.0, trace: bool = False) -> dict[str, Any]:
    dur = float(duration_s)
    by_rate = _stubs.todo_e01_04_attention_pairs(dur, [100.0, 50.0, 12.5, 4.0], d_model=4096)
    if trace:
        print(f"[E01-04] duration={dur}s")
    return {
        "mel_100hz_pairs": int(by_rate[100.0]["attn_pairs"]),
        "mimi_12p5hz_pairs": int(by_rate[12.5]["attn_pairs"]),
        "text_4tps_pairs": int(by_rate[4.0]["attn_pairs"]),
        "reduction_100_to_50": round(float(by_rate[100.0]["attn_pairs"]) / float(by_rate[50.0]["attn_pairs"]), 4),
        "reduction_100_to_12p5": round(float(by_rate[100.0]["attn_pairs"]) / float(by_rate[12.5]["attn_pairs"]), 4),
        "reduction_100_to_4": round(float(by_rate[100.0]["attn_pairs"]) / float(by_rate[4.0]["attn_pairs"]), 4),
        "mel_100hz_per_layer_gflops": round(float(by_rate[100.0]["per_layer_attn_gflops"]), 2),
        "mimi_12p5hz_per_layer_gflops": round(float(by_rate[12.5]["per_layer_attn_gflops"]), 2),
    }


def _ref_e01_04(*, duration_s: float = 600.0) -> dict[str, Any]:
    attn_rows = attention_flops_vs_rate(float(duration_s), [100.0, 50.0, 12.5, 4.0], d_model=4096, ref_rate_hz=4.0)
    by_rate = {r["rate_hz"]: r for r in attn_rows}
    return {
        "mel_100hz_pairs": int(by_rate[100.0]["attn_pairs"]),
        "mimi_12p5hz_pairs": int(by_rate[12.5]["attn_pairs"]),
        "text_4tps_pairs": int(by_rate[4.0]["attn_pairs"]),
        "reduction_100_to_50": round(by_rate[100.0]["attn_pairs"] / by_rate[50.0]["attn_pairs"], 4),
        "reduction_100_to_12p5": round(by_rate[100.0]["attn_pairs"] / by_rate[12.5]["attn_pairs"], 4),
        "reduction_100_to_4": round(by_rate[100.0]["attn_pairs"] / by_rate[4.0]["attn_pairs"], 4),
        "mel_100hz_per_layer_gflops": round(by_rate[100.0]["per_layer_attn_gflops"], 2),
        "mimi_12p5hz_per_layer_gflops": round(by_rate[12.5]["per_layer_attn_gflops"], 2),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E01-02": StudentTaskSpec(
        id="E01-02",
        stub_file="codes/chapters/ch01/student/stubs.py",
        todo_fn_name="todo_e01_02_rate_ladder",
        fn=student_run_e01_02,
        ref_param_fn=_ref_e01_02,
        params=(
            ParamSpec(
                name="text_rate_tps",
                kind="float",
                default=4.0,
                min_val=1.0,
                max_val=20.0,
                desc_zh="参考口语文本速率 (token/s)",
                desc_en="Reference spoken text rate in tokens per second.",
            ),
        ),
        goal_zh="计算多模态表征在 60 秒与 600 秒下的时间步、展平单元数及相对文本倍率。",
        goal_en="Compute temporal steps, flattened units, and rate ratios vs spoken text across 60 s and 600 s.",
        hint_zh="区分时间步 f_r 与多码本展平速率 f_r * Q。",
        hint_en="Distinguish temporal frame rate f_r from flattened multi-codebook token rate f_r * Q.",
    ),
    "E01-04": StudentTaskSpec(
        id="E01-04",
        stub_file="codes/chapters/ch01/student/stubs.py",
        todo_fn_name="todo_e01_04_attention_pairs",
        fn=student_run_e01_04,
        ref_param_fn=_ref_e01_04,
        params=(
            ParamSpec(
                name="duration_s",
                kind="float",
                default=600.0,
                min_val=10.0,
                max_val=3600.0,
                desc_zh="音频时长 (秒)",
                desc_en="Audio clip duration in seconds.",
            ),
        ),
        goal_zh="计算不同帧率下的二次自注意力对数 N^2 与单层 GFLOPs 算力。",
        goal_en="Compute quadratic self-attention pairs N^2 and per-layer GFLOPs across frame rates.",
        hint_zh="帧率降低 k 倍可使二次注意力对数 N^2 降低 k^2 倍。",
        hint_en="Reducing frame rate by factor k shrinks quadratic attention pairs N^2 by k^2.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
