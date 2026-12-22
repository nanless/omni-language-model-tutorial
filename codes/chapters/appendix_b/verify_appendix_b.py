"""Appendix B zero-GPU reference triage runner for 6-layer fault diagnosis & E21-01..E21-08.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --list
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E21-01 --trace
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --tier 3 --lang en
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --json
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import time
from typing import Any

from codes.chapters.appendix_b.core.cascade_triage import (
    diagnose_voice_fault,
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
    run_six_layer_triage_suite,
)
from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step


def _card_01_l1_client_aec_and_bandwidth() -> dict[str, Any]:
    """E21-01 [L1 + L5 Compound]: Client AEC bypass self-interruption + HFP/PSTN 3.4 kHz fricative wall."""
    aec = e20_01_client_aec_self_interrupt()
    bw = e20_02_hfp_pstn_fricative_wall()
    compound = diagnose_voice_fault({"erle_db": 3.0, "effective_bw_hz": 3400.0, "bc_false_interrupt_rate": 0.65})
    assert not aec["healthy_triggers_vad"] and aec["bypass_triggers_vad"]
    assert bw["hfp_pstn_3p4k_fric_retained"] == 0.0 and bw["webrtc_24k_fric_retained"] == 1.0
    assert compound["layer"] == "L1_ACOUSTIC_CLIENT"
    return {
        "id": "E22-01",
        "layer": compound["layer"],
        "primary_fault_code": compound["fault_code"],
        "echo_healthy_power": aec["echo_healthy_power"],
        "echo_bypass_power": aec["echo_bypass_power"],
        "healthy_triggers_vad": aec["healthy_triggers_vad"],
        "bypass_triggers_vad": aec["bypass_triggers_vad"],
        "webrtc_24k_fric_retained": bw["webrtc_24k_fric_retained"],
        "msbc_16k_fric_retained": bw["msbc_16k_fric_retained"],
        "hfp_pstn_3p4k_fric_retained": bw["hfp_pstn_3p4k_fric_retained"],
    }


def _card_02_l2_codec_tonal_and_vocoder_ola() -> dict[str, Any]:
    """E21-02 [L2 Compound]: Low-bitrate 1-CB tonal f0 collapse + streaming vocoder chunk-boundary click."""
    tonal = e20_03_low_bitrate_tonal_f0_collapse()
    ola = e20_04_vocoder_ola_click_removal()
    assert tonal["sem_1cb_f0_rmse_cents"] > 200.0 and tonal["split_rvq_f0_rmse_cents"] < 25.0
    assert ola["jump_reduction_factor"] > 10.0
    return {
        "id": "E22-02",
        "layer": tonal["layer"],
        "tonal_fault_code": tonal["fault_code"],
        "vocoder_fault_code": ola["fault_code"],
        "sem_1cb_f0_rmse_cents": tonal["sem_1cb_f0_rmse_cents"],
        "split_rvq_f0_rmse_cents": tonal["split_rvq_f0_rmse_cents"],
        "naive_click_db": ola["naive_click_db"],
        "ola_excess_step_db": ola["ola_excess_step_db"],
        "jump_reduction_factor": ola["jump_reduction_factor"],
    }


def _card_03_l3_tmrope_and_sliding_kv_rope() -> dict[str, Any]:
    """E21-03 [L3 Compound]: Multi-stream Delay + 3D TMRoPE AV drift + 15-min KV VRAM & post-eviction RoPE shift."""
    av = e20_05_delay_tmrope_av_sync_budget()
    kv = e20_06_dual_kv_vram_rope_shift()
    assert av["exceeds_bt1359_window"] and av["tmrope_exact_round_max_err_ms"] <= 20.0
    assert kv["rope_shift_lag_err"] < 1e-11 and kv["rope_unshifted_bug_err"] > 0.1
    return {
        "id": "E22-03",
        "layer": av["layer"],
        "tmrope_fault_code": av["fault_code"],
        "kv_fault_code": kv["fault_code"],
        "musicgen_delay_ms": av["musicgen_delay_ms"],
        "moshi_delay_ms": av["moshi_delay_ms"],
        "tmrope_int_trunc_drift_5s_ms": av["tmrope_int_trunc_drift_5s_ms"],
        "exceeds_bt1359_window": av["exceeds_bt1359_window"],
        "kv_15min_50hz_gib": kv["kv_15min_50hz_gib"],
        "kv_15min_12p5hz_gib": kv["kv_15min_12p5hz_gib"],
        "rope_shift_lag_err": kv["rope_shift_lag_err"],
        "rope_unshifted_bug_err": kv["rope_unshifted_bug_err"],
    }


def _card_04_l4_cot_grpo_and_reward_hacking() -> dict[str, Any]:
    """E21-04 [L4 Compound]: Audio-CoT attention dilution + GRPO zero-variance collapse + single-metric WER hacking."""
    grpo = e20_07_cot_inverted_scaling_grpo_collapse()
    hack = e20_08_reward_hacking_lexical_blindspot()
    assert grpo["grpo_collapse_p95_pct"] > 60.0 and grpo["audio_attn_share_900tok"] < 0.15
    assert hack["red_line_2_alarm"]
    return {
        "id": "E22-04",
        "layer": grpo["layer"],
        "grpo_fault_code": grpo["fault_code"],
        "hack_fault_code": hack["fault_code"],
        "grpo_collapse_p50_pct": grpo["grpo_collapse_p50_pct"],
        "grpo_collapse_p95_pct": grpo["grpo_collapse_p95_pct"],
        "audio_attn_share_40tok": grpo["audio_attn_share_40tok"],
        "audio_attn_share_900tok": grpo["audio_attn_share_900tok"],
        "wer_delta_pp": hack["wer_delta_pp"],
        "prosody_mos_drop": hack["prosody_mos_drop"],
        "red_line_2_alarm": hack["red_line_2_alarm"],
    }


def _card_05_l5_bargein_phantom_and_taskledger() -> dict[str, Any]:
    """E21-05 [L5 State Machine]: Sub-realtime TTS phantom history rollback + Gander TaskLedger generation fencing."""
    res = dict(e20_09_bargein_phantom_rollback_fencing())
    res["id"] = "E22-05"
    assert res["phantom_unplayed_ratio"] == 0.85 and res["fenced_stale_count"] == 1
    return res


def _card_06_l5_v2v_tail_latency_attribution() -> dict[str, Any]:
    """E21-06 [L5 Tail Latency]: 5-stage cascaded vs native full-duplex V2V log-normal variance attribution."""
    res = dict(e20_10_v2v_tail_latency_attribution())
    res["id"] = "E22-06"
    assert res["p95_speedup"] > 2.5
    return res


def _card_07_l6_hbm_concurrency_and_hetero_quant() -> dict[str, Any]:
    """E21-07 [L6 Serving & Quant]: H100 HBM3 real-time stream ceiling + 3-subsystem Hessian mixed precision."""
    res = dict(e20_11_hetero_quant_h100_concurrency())
    res["id"] = "E22-07"
    assert res["h100_cmax_3b_act_fp8"] > res["h100_cmax_7b_fp16"] * 2
    assert res["hetero_distortion_reduction_x"] > 100.0
    return res


def _card_08_l6_quadratic_billing_and_triage_closure() -> dict[str, Any]:
    """E21-08 [L6 Economics & Full-Stack Closure]: O(K^2) prefix-cache bill shock, breakeven & 12-case triage accuracy."""
    econ = dict(e20_12_quadratic_billing_and_breakeven())
    triage = run_six_layer_triage_suite()
    assert econ["cache_miss_multiplier"] > 4.0 and econ["self_hosted_breakeven_min_mo"] == 450000.0
    assert triage["accuracy"] == 1.0 and triage["correct"] == 12
    assert triage["joint_accuracy"] == 1.0 and triage["joint_correct"] == 12
    econ["id"] = "E22-08"
    econ["six_layer_triage_accuracy"] = triage["accuracy"]
    econ["six_layer_cases_passed"] = triage["correct"]
    econ["six_layer_joint_accuracy"] = triage["joint_accuracy"]
    econ["six_layer_joint_cases_passed"] = triage["joint_correct"]
    return econ


_CARD_FNS: tuple[tuple[str, Callable[[], dict[str, Any]]], ...] = (
    ("E22-01", _card_01_l1_client_aec_and_bandwidth),
    ("E22-02", _card_02_l2_codec_tonal_and_vocoder_ola),
    ("E22-03", _card_03_l3_tmrope_and_sliding_kv_rope),
    ("E22-04", _card_04_l4_cot_grpo_and_reward_hacking),
    ("E22-05", _card_05_l5_bargein_phantom_and_taskledger),
    ("E22-06", _card_06_l5_v2v_tail_latency_attribution),
    ("E22-07", _card_07_l6_hbm_concurrency_and_hetero_quant),
    ("E22-08", _card_08_l6_quadratic_billing_and_triage_closure),
)


def _make_card_runner(eid: str, fn: Callable[[], dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    def _runner(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
        res = fn()
        if trace:
            for idx, (k, v) in enumerate(res.items(), start=1):
                print(format_trace_step(idx, k, v))
            msg = f"{eid} triage card verified: PASS" if lang == "en" else f"{eid} 故障排障卡核验: PASS"
            print(format_trace_step(len(res) + 1, "Assert" if lang == "en" else "断言", msg))
        return res

    return _runner


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E22-01", aliases=("E21-01",), tier=1,
        title_zh="排障卡 1（L1 物理采集优先）· 客户端 AEC 旁路自打断与蓝牙/PSTN 3.4 kHz 擦音墙联合隔离",
        title_en="Triage Card 1 (L1 Physical First): Client AEC Self-Interruption & 3.4 kHz Fricative Wall",
        equations=("Eq. 22-1",), epistemic="exact", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-01", _card_01_l1_client_aec_and_bandwidth),
    ),
    ExerciseSpec(
        id="E22-02", aliases=("E21-02",), tier=2,
        title_zh="排障卡 2（L2 编解码与声码器）· 单码本声调基频坍塌与流式块边界咔哒声 OLA 修复",
        title_en="Triage Card 2 (L2 Codec & Vocoder): Single-Codebook Tonal Collapse & Hann OLA Seam Fix",
        equations=("Eq. 22-2",), epistemic="mechanistic_toy", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-02", _card_02_l2_codec_tonal_and_vocoder_ola),
    ),
    ExerciseSpec(
        id="E22-03", aliases=("E21-03",), tier=3,
        title_zh="排障卡 3（L3 主干时钟与缓存）· 3D TMRoPE 音画漂移与长会话滑窗 KV 驱逐 RoPE 平移",
        title_en="Triage Card 3 (L3 Clock & KV): 3D TMRoPE AV Drift & Post-Eviction RoPE Suffix Shift",
        equations=("Eq. 22-3",), epistemic="exact", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-03", _card_03_l3_tmrope_and_sliding_kv_rope),
    ),
    ExerciseSpec(
        id="E22-04", aliases=("E21-04",), tier=2,
        title_zh="排障卡 4（L4 对齐与奖励坍塌）· 长思维链听觉失忆、GRPO 零方差与单指标 WER 刷分告警",
        title_en="Triage Card 4 (L4 Alignment & RL): Audio-CoT Dilution, GRPO Zero-Variance & WER Hacking",
        equations=("Eq. 22-4",), epistemic="mechanistic_toy", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-04", _card_04_l4_cot_grpo_and_reward_hacking),
    ),
    ExerciseSpec(
        id="E22-05", aliases=("E21-05",), tier=2,
        title_zh="排障卡 5（L5 双工状态机）· 超实时合成幻影历史回滚与 TaskLedger 代际围栏",
        title_en="Triage Card 5 (L5 Duplex State): Fast-TTS Phantom Rollback & TaskLedger Generation Fence",
        equations=("Eq. 22-5",), epistemic="mechanistic_toy", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-05", _card_05_l5_bargein_phantom_and_taskledger),
    ),
    ExerciseSpec(
        id="E22-06", aliases=("E21-06",), tier=3,
        title_zh="排障卡 6（L5 尾延迟归因）· 五跳级联对数正态方差累加 vs. 原生全双工 P95 审计",
        title_en="Triage Card 6 (L5 Tail Latency): 5-Stage Cascaded Variance Attribution vs. Native Full-Duplex",
        equations=("Eq. 22-6",), epistemic="mechanistic_toy", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-06", _card_06_l5_v2v_tail_latency_attribution),
    ),
    ExerciseSpec(
        id="E22-07", aliases=("E21-07",), tier=4,
        title_zh="排障卡 7（L6 并发与异构量化）· H100 带宽并发天花板与三子系统 Hessian 混合位宽",
        title_en="Triage Card 7 (L6 Serving & Quant): H100 Bandwidth Ceiling & 3-Subsystem Hessian Precision",
        equations=("§22.3.2",), epistemic="exact", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-07", _card_07_l6_hbm_concurrency_and_hetero_quant),
    ),
    ExerciseSpec(
        id="E22-08", aliases=("E21-08",), tier=4,
        title_zh="排障卡 8（L6 计费与全栈闭环）· 前缀缓存失效 O(K^2) 账单爆炸、自建盈亏平衡与 12 案排障树总验",
        title_en="Triage Card 8 (L6 Billing & Closure): O(K^2) Cache-Miss Bill Shock, Breakeven & 12-Case Triage",
        equations=("Eq. 22-7", "Eq. 22-8"), epistemic="exact", section="§22.3–§22.4",
        kernel="appendix_b/core/cascade_triage.py",
        fn=_make_card_runner("E22-08", _card_08_l6_quadratic_billing_and_triage_closure),
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="appendix_b",
        title_zh="附录 B · 学习路线、六层故障排障速查表与 8 张值班排障卡（查阅排障型）",
        title_en="Appendix B: Learning Tracks, 6-Layer Fault Triage Table & 8 On-Call Triage Cards",
        specs=EXERCISE_SPECS,
    )


def verify_all() -> dict[str, Any]:
    """Execute and assert all 8 Appendix B multi-layer fault-triage cards and the 6-layer triage engine."""
    t0 = time.perf_counter()
    triage = run_six_layer_triage_suite()
    assert triage["accuracy"] == 1.0 and triage["correct"] == 12
    assert triage["joint_accuracy"] == 1.0 and triage["joint_correct"] == 12
    results = {eid: fn() for eid, fn in _CARD_FNS}
    elapsed = time.perf_counter() - t0
    return {"elapsed_s": round(elapsed, 4), "triage_suite": triage, "count": len(results), "results": results}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
