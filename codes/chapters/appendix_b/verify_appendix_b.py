"""Appendix B zero-GPU verification runner for 6-layer triage & E20-01..E20-12.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --list
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E20-01 --trace
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --tier 3 --lang en
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --json
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import time
from typing import Any

from codes.chapters.appendix_b.core.cascade_triage import (
    e20_01_client_aec_self_interrupt,
    e20_02_hfp_pstn_fricative_wall,
    e20_03_low_bitrate_tonal_f0_collapse,
    e20_04_vocoder_ola_click_removal,
    e20_05_delay_tmrope_av_sync_budget,
    e20_06_dual_kv_vram_rope_shift,
    e20_07_cot_inverted_scaling_grpo_collapse,
    e20_08_reward_hacking_lexical_blindspot,
    e20_09_bargein_phantom_rollback_fencing,
    e20_10_v2v_tail_latency_attribution,
    e20_11_hetero_quant_h100_concurrency,
    e20_12_quadratic_billing_and_breakeven,
    run_all_capstones,
    run_six_layer_triage_suite,
)
from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step


def _assert_e20_01(r: dict[str, Any]) -> None:
    assert not r["healthy_triggers_vad"] and r["bypass_triggers_vad"]


def _assert_e20_02(r: dict[str, Any]) -> None:
    assert r["hfp_pstn_3p4k_fric_retained"] == 0.0
    assert r["webrtc_24k_fric_retained"] == 1.0


def _assert_e20_03(r: dict[str, Any]) -> None:
    assert r["sem_1cb_f0_rmse_cents"] > 200.0
    assert r["split_rvq_f0_rmse_cents"] < 25.0


def _assert_e20_04(r: dict[str, Any]) -> None:
    assert r["jump_reduction_factor"] > 10.0


def _assert_e20_05(r: dict[str, Any]) -> None:
    assert r["exceeds_bt1359_window"]
    assert r["tmrope_exact_round_max_err_ms"] <= 20.0


def _assert_e20_06(r: dict[str, Any]) -> None:
    assert r["rope_shift_lag_err"] < 1e-11
    assert r["rope_unshifted_bug_err"] > 0.1


def _assert_e20_07(r: dict[str, Any]) -> None:
    assert r["grpo_collapse_p95_pct"] > 60.0
    assert r["audio_attn_share_900tok"] < 0.15


def _assert_e20_08(r: dict[str, Any]) -> None:
    assert r["red_line_2_alarm"]


def _assert_e20_09(r: dict[str, Any]) -> None:
    assert r["phantom_unplayed_ratio"] == 0.85
    assert r["fenced_stale_count"] == 1


def _assert_e20_10(r: dict[str, Any]) -> None:
    assert r["p95_speedup"] > 2.5


def _assert_e20_11(r: dict[str, Any]) -> None:
    assert r["h100_cmax_3b_act_fp8"] > r["h100_cmax_7b_fp16"] * 2
    assert r["hetero_distortion_reduction_x"] > 100.0


def _assert_e20_12(r: dict[str, Any]) -> None:
    assert r["cache_miss_multiplier"] > 4.0
    assert r["self_hosted_breakeven_min_mo"] == 450000.0


def _assert_triage(r: dict[str, Any]) -> None:
    assert r["accuracy"] == 1.0 and r["correct"] == 12


_ASSERTIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "E20-01": _assert_e20_01,
    "E20-02": _assert_e20_02,
    "E20-03": _assert_e20_03,
    "E20-04": _assert_e20_04,
    "E20-05": _assert_e20_05,
    "E20-06": _assert_e20_06,
    "E20-07": _assert_e20_07,
    "E20-08": _assert_e20_08,
    "E20-09": _assert_e20_09,
    "E20-10": _assert_e20_10,
    "E20-11": _assert_e20_11,
    "E20-12": _assert_e20_12,
}


def _make_capstone_runner(
    eid: str,
    fn: Callable[[], dict[str, Any]],
    assert_fn: Callable[[dict[str, Any]], None],
) -> Callable[..., dict[str, Any]]:
    def _runner(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
        res = fn()
        assert_fn(res)
        if trace:
            for idx, (k, v) in enumerate(res.items(), start=1):
                print(format_trace_step(idx, k, v))
            msg = f"{eid} invariants verified: PASS" if lang == "en" else f"{eid} 综合诊断断言核验: PASS"
            print(format_trace_step(len(res) + 1, "Assert" if lang == "en" else "断言", msg))
        return res

    return _runner


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E20-01", tier=1,
        title_zh="Layer 1 · 客户端 AEC 旁路自我打断与上游优先归因",
        title_en="Layer 1: Client AEC Bypass Self-Interruption and Upstream-First Attribution",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-01", e20_01_client_aec_self_interrupt, _assert_e20_01),
    ),
    ExerciseSpec(
        id="E20-02", tier=1,
        title_zh="Layer 1 · 蓝牙 HFP 与 PSTN 3.4 kHz 擦音能量墙",
        title_en="Layer 1: Bluetooth HFP and PSTN 3.4 kHz Fricative Energy Wall",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-02", e20_02_hfp_pstn_fricative_wall, _assert_e20_02),
    ),
    ExerciseSpec(
        id="E20-03", tier=3,
        title_zh="Layer 2 · 超低码率单码本声调基频坍塌诊断",
        title_en="Layer 2: Ultra-Low-Rate Single-Codebook Tonal f0 Collapse",
        equations=("§20.2",), epistemic="mechanistic_toy", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-03", e20_03_low_bitrate_tonal_f0_collapse, _assert_e20_03),
    ),
    ExerciseSpec(
        id="E20-04", tier=2,
        title_zh="Layer 2 · 流式声码器块边界爆音与互补 Hann OLA 消噪",
        title_en="Layer 2: Streaming Vocoder Chunk-Boundary Click and Hann OLA Fix",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-04", e20_04_vocoder_ola_click_removal, _assert_e20_04),
    ),
    ExerciseSpec(
        id="E20-05", tier=2,
        title_zh="Layer 3 · 多流延迟模式与 3D TMRoPE 音画时钟漂移预算",
        title_en="Layer 3: Multi-Stream Delay Pattern and 3D TMRoPE Clock Drift Budget",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-05", e20_05_delay_tmrope_av_sync_budget, _assert_e20_05),
    ),
    ExerciseSpec(
        id="E20-06", tier=3,
        title_zh="Layer 3 · 长对话双流 KV 显存核算与滑窗 RoPE 后缀平移",
        title_en="Layer 3: Dual-Stream KV VRAM Budget and Sliding-Window RoPE Shift",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-06", e20_06_dual_kv_vram_rope_shift, _assert_e20_06),
    ),
    ExerciseSpec(
        id="E20-07", tier=2,
        title_zh="Layer 4 · Audio-CoT 注意力稀释与 GRPO 零方差坍塌联合诊断",
        title_en="Layer 4: Audio-CoT Attention Dilution and GRPO Zero-Variance Collapse",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-07", e20_07_cot_inverted_scaling_grpo_collapse, _assert_e20_07),
    ),
    ExerciseSpec(
        id="E20-08", tier=1,
        title_zh="Layer 4 · TTS 单指标 reward hacking 与红线 2 复合告警",
        title_en="Layer 4: Single-Metric TTS Reward Hacking and Red Line 2 Alert",
        equations=("§20.2",), epistemic="mechanistic_toy", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-08", e20_08_reward_hacking_lexical_blindspot, _assert_e20_08),
    ),
    ExerciseSpec(
        id="E20-09", tier=2,
        title_zh="Layer 5 · 幻影上下文回滚与 TaskLedger 代际围栏",
        title_en="Layer 5: Phantom Context Rollback and TaskLedger Generation Fencing",
        equations=("§20.2",), epistemic="mechanistic_toy", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-09", e20_09_bargein_phantom_rollback_fencing, _assert_e20_09),
    ),
    ExerciseSpec(
        id="E20-10", tier=3,
        title_zh="Layer 5 · 五阶段级联 vs. 原生全双工 V2V 尾延迟蒙特卡洛归因",
        title_en="Layer 5: Five-Stage Cascaded vs. Native Full-Duplex V2V Tail Latency",
        equations=("§20.2",), epistemic="mechanistic_toy", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-10", e20_10_v2v_tail_latency_attribution, _assert_e20_10),
    ),
    ExerciseSpec(
        id="E20-11", tier=4,
        title_zh="Layer 6 · H100 带宽并发上限与三子系统异构混合精度分配",
        title_en="Layer 6: H100 Concurrency Ceiling and Heterogeneous Mixed Precision",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-11", e20_11_hetero_quant_h100_concurrency, _assert_e20_11),
    ),
    ExerciseSpec(
        id="E20-12", tier=2,
        title_zh="Layer 6 · 前缀缓存失效 O(K^2) 账单爆炸与自建 GPU 盈亏平衡点",
        title_en="Layer 6: Quadratic O(K^2) Prefix-Cache Bill Shock and Self-Host Breakeven",
        equations=("§20.2",), epistemic="exact", section="§20.3",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("E20-12", e20_12_quadratic_billing_and_breakeven, _assert_e20_12),
    ),
    ExerciseSpec(
        id="TRIAGE", tier=4,
        title_zh="六级 Voice Agent 上游优先故障归因决策树（12 案例全量核验）",
        title_en="Six-Layer Upstream-First Voice Fault Triage Engine (12-Case Suite)",
        equations=("§20.2",), epistemic="exact", section="§20.2",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_capstone_runner("TRIAGE", run_six_layer_triage_suite, _assert_triage),
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="appendix_b",
        title_zh="附录 B · 学习路线、六级故障排障树与 12 项综合实战核验",
        title_en="Appendix B: Learning Tracks, 6-Layer Fault Triage & 12 Capstone Diagnostics",
        specs=EXERCISE_SPECS,
    )


def verify_all() -> dict[str, Any]:
    """Execute and assert all 12 Appendix B capstone diagnostics and 6-layer triage rules."""
    t0 = time.perf_counter()
    triage = run_six_layer_triage_suite()
    res = run_all_capstones()

    _assert_triage(triage)
    for eid, assert_fn in _ASSERTIONS.items():
        assert_fn(res[eid])

    elapsed = time.perf_counter() - t0
    return {"elapsed_s": round(elapsed, 4), "triage_suite": triage, "count": len(res), "results": res}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
