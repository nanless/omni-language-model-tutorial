"""Chapter 14 runnable zero-GPU experiments E14-01 through E14-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments --list
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments --exercise E14-01 --trace
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments --tier 4 --lang en
    .venv/bin/python -m codes.chapters.ch14.chapter14_experiments --json
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch14.core.license_and_selection import (
    build_selection_scenarios,
    evaluate_four_layer_license,
    pareto_frontier_select,
)
from codes.chapters.ch14.core.proxy_mos_metrics import (
    deaf_and_order_bias_audit,
    proxy_calibration_and_ceiling_audit,
    simulate_cross_panel_mos_shift,
    simulate_sim_o_vs_sim_r,
)
from codes.chapters.ch14.core.streaming_arena_fad import (
    bradley_terry_bootstrap_ci,
    compute_fad_psd_safe,
    fad_inf_extrapolation,
    fit_bradley_terry_mle,
    pass_power_k,
    mean_pass_power_k,
    streaming_rtf_and_latency_audit,
)
from codes.chapters.ch14.core.text_normalization import (
    code_switching_examples,
    compute_cer,
    compute_cpwer,
    compute_mer,
    compute_wer,
    evaluate_normalizer_bias_suite,
    levenshtein_align,
)

try:
    from codes.chapters.ch00.cli_runner import (
        ChapterCLI,
        ExerciseSpec,
        format_trace_step,
    )

    _HAS_CLI_RUNNER = True
except ImportError:  # pragma: no cover - stdlib fallback when ch00.cli_runner is unavailable
    _HAS_CLI_RUNNER = False

    def format_trace_step(
        step_no: int,
        label: str,
        value: Any,
        *,
        shape: tuple[int, ...] | None = None,
        unit: str = "",
    ) -> str:
        shape_part = f" (shape={shape})" if shape is not None else ""
        unit_part = f" {unit}" if unit else ""
        return f"  [Step {step_no:02d}] {label}{shape_part}: {value}{unit_part}"


# ---------------------------------------------------------------------------
# Deterministic RNG state alignment (guarantees standalone == full-suite outputs)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _ch13_rng_states() -> dict[str, dict[str, Any]]:
    """Precompute exact per-exercise bit-generator states matching original sequential RNG(2026)."""
    states: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(2026)

    states["E14-05"] = copy.deepcopy(rng.bit_generator.state)
    simulate_cross_panel_mos_shift([1.8, 2.5, 3.6, 4.3, 4.7], [0, 1, 2], [2, 3, 4], rng=rng, n_raters=30)

    states["E14-06"] = copy.deepcopy(rng.bit_generator.state)
    simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.95, gamma_gen=0.78, eta_content=0.60, beta_coloration=0.10, noise_std=0.06,
    )
    simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.72, gamma_gen=0.66, eta_content=0.55, beta_coloration=0.68, noise_std=0.06,
    )

    states["E14-07"] = copy.deepcopy(rng.bit_generator.state)
    deaf_and_order_bias_audit(rng, n_pairs=200, text_dominance_weight=0.68, position_primacy_bias=0.42)

    states["E14-14"] = copy.deepcopy(rng.bit_generator.state)
    true_beta = np.array([1.10, 0.42, 0.35, -0.15, -0.62, -1.10], dtype=np.float64)
    for i in range(len(true_beta)):
        for j in range(i + 1, len(true_beta)):
            rng.binomial(40, 1.0 / (1.0 + math.exp(-(true_beta[i] - true_beta[j]))))

    states["E14-16"] = copy.deepcopy(rng.bit_generator.state)
    return states


def _ch13_rng_for(exercise_id: str) -> np.random.Generator:
    """Return a fresh Generator restored to the exact deterministic entry state of *exercise_id*."""
    gen = np.random.default_rng(0)
    gen.bit_generator.state = copy.deepcopy(_ch13_rng_states()[exercise_id])
    return gen


# ---------------------------------------------------------------------------
# Individual exercise runners (E14-01 .. E14-16)
# ---------------------------------------------------------------------------


def _run_e13_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-01: Hand-calculable edit distance (N_S, N_D, N_I, N_C) & silence-loop WER > 100%."""
    toy = levenshtein_align(
        ["we", "test", "clean", "speech", "models", "on", "real", "data"],
        ["we", "build", "clean", "speech", "on", "real", "audio", "data"],
    )
    halluc = levenshtein_align(
        ["hello", "world"],
        ["hello", "world"] + ["thank", "you"] * 4,
    )
    cer_zh = compute_cer("今天天气非常好", "今天气非常的好")

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Toy 8-word alignment", f"N_C={toy['n_correct']}, N_S={toy['n_sub']}, N_D={toy['n_del']}, N_I={toy['n_ins']} -> WER={toy['error_rate']:.4f}"))
            print(format_trace_step(2, "Invariant check", f"N_C+N_S+N_D={toy['n_correct']+toy['n_sub']+toy['n_del']}=={toy['n_ref']}, N_C+N_S+N_I={toy['n_correct']+toy['n_sub']+toy['n_ins']}=={toy['n_hyp']}"))
            print(format_trace_step(3, "Silence-loop hallucination", f"2 ref words + 8 inserted words -> WER={halluc['error_rate']*100:.1f}% (>100% unbounded!)"))
            print(format_trace_step(4, "Chinese CER", f"'今天天气非常好' vs '今天气非常的好' -> CER={cer_zh['cer']:.4f}"))
        else:
            print(format_trace_step(1, "8 词手算最小编辑对齐", f"N_C={toy['n_correct']}, N_S={toy['n_sub']}, N_D={toy['n_del']}, N_I={toy['n_ins']} -> WER={toy['error_rate']:.4f}"))
            print(format_trace_step(2, "守恒恒等式校验", f"N_C+N_S+N_D={toy['n_correct']+toy['n_sub']+toy['n_del']}=={toy['n_ref']}, N_C+N_S+N_I={toy['n_correct']+toy['n_sub']+toy['n_ins']}=={toy['n_hyp']}"))
            print(format_trace_step(3, "静音幻觉循环上界", f"2 参考词插入 8 词 -> WER={halluc['error_rate']*100:.1f}%（突破 100%！）"))
            print(format_trace_step(4, "中文字符级 CER", f"'今天天气非常好' vs '今天气非常的好' -> CER={cer_zh['cer']:.4f}"))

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


def _run_e13_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-02: Whisper-style vs Raw vs Asymmetric normalizer traps (5 formatting traps)."""
    trap_pairs = [
        ("itn_currency", "Please transfer $500 before twenty twenty six.", "Please transfer five hundred dollars before 2026."),
        ("contraction_hyphen", "We don't have thirty-five tickets left!", "We do not have thirty five tickets left"),
        ("uk_us_spelling", "The colour of the centre was recognised.", "the color of the center was recognized"),
        ("number_percent", "Growth reached 15% with 1,200 users.", "growth reached fifteen percent with 1200 users"),
        ("genuine_error", "Book a flight to Boston tomorrow.", "Book a flight to Austin tomorrow."),
    ]
    norm_suite = evaluate_normalizer_bias_suite(trap_pairs)

    if trace:
        for idx, mode in enumerate(("raw", "basic", "whisper_en", "asymmetric_hyp_only"), start=1):
            m = norm_suite["modes"][mode]
            print(format_trace_step(idx, f"Normalizer={mode}", f"micro_WER={m['micro_wer']*100:.2f}% (S={m['n_sub']}, D={m['n_del']}, I={m['n_ins']}, ref={m['n_ref']})"))
        print(
            format_trace_step(
                5,
                "Protocol shift" if lang == "en" else "口径偏差量",
                f"raw-whisper=+{norm_suite['raw_minus_whisper_pp']:.2f} pp, asym-whisper=+{norm_suite['asymmetric_minus_whisper_pp']:.2f} pp",
            )
        )

    return {
        "raw_micro_wer_pct": round(norm_suite["modes"]["raw"]["micro_wer"] * 100.0, 2),
        "basic_micro_wer_pct": round(norm_suite["modes"]["basic"]["micro_wer"] * 100.0, 2),
        "whisper_micro_wer_pct": round(norm_suite["modes"]["whisper_en"]["micro_wer"] * 100.0, 2),
        "asymmetric_micro_wer_pct": round(norm_suite["modes"]["asymmetric_hyp_only"]["micro_wer"] * 100.0, 2),
        "raw_minus_whisper_pp": round(norm_suite["raw_minus_whisper_pp"], 2),
        "asymmetric_minus_whisper_pp": round(norm_suite["asymmetric_minus_whisper_pp"], 2),
    }


def _run_e13_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-03: Code-switching MER vs naive space-split WER & CJK-unsafe normalizer."""
    counts = code_switching_examples()
    def pct(case: str, metric: str) -> float:
        edits, size = counts[case][metric]
        return round(100.0 * edits / size, 2)

    if trace:
        case_zh = {"equiv": "中英等义标点例", "one_word": "单英文词替换例"}
        for idx, (case, metrics) in enumerate(counts.items(), 1):
            details = " | ".join(f"{k}={n}/{d} ({pct(case, k):.2f}%)" for k, (n, d) in metrics.items())
            lbl = case if lang == "en" else case_zh.get(case, f"用例 {case}")
            print(format_trace_step(idx, lbl, details))
    return {
        "edit_counts": counts,
        "unsafe_cjk_wer_pct": pct("equiv", "unsafe_regex"),
        "raw_cer_punct_pct": pct("equiv", "cer"),
        "clean_mer_pct": pct("equiv", "mer"),
        "eng_word_sub_wer_pct": pct("one_word", "unsafe_regex"),
        "eng_word_sub_cer_pct": pct("one_word", "cer"),
        "eng_word_sub_mer_pct": pct("one_word", "mer"),
    }


def _run_e13_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-04: Multi-speaker meeting cpWER (exact permutation search) vs unpermuted WER."""
    ref_meeting = {
        "spk_A": ["let us review the quarterly budget", "we need faster latency"],
        "spk_B": ["i agree with the timeline", "let us ship on friday"],
        "spk_C": ["please check the license audit"],
    }
    hyp_meeting = {
        "spk_0": ["i agree with the timeline", "let us ship on friday"],
        "spk_1": ["let us review the quarterly budget", "we need lower latency"],
        "spk_2": ["please check the license audit"],
    }
    cp_res = compute_cpwer(ref_meeting, hyp_meeting, normalizer="whisper_en")

    if trace:
        print(format_trace_step(1, "Unpermuted identity WER" if lang == "en" else "未置换直算 WER", f"{cp_res['unpermuted_wer']*100:.2f}%"))
        print(format_trace_step(2, "Optimal 3! speaker mapping" if lang == "en" else "最优 3! 说话人映射", cp_res["best_mapping"]))
        print(format_trace_step(3, "Minimum-permutation cpWER", f"{cp_res['cpwer']*100:.2f}% (S={cp_res['n_sub']}, D={cp_res['n_del']}, I={cp_res['n_ins']} / {cp_res['n_ref']} words)"))

    return {
        "n_ref_words": cp_res["n_ref"],
        "unpermuted_wer_pct": round(cp_res["unpermuted_wer"] * 100.0, 2),
        "cpwer_pct": round(cp_res["cpwer"] * 100.0, 2),
        "n_sub": cp_res["n_sub"],
        "n_del": cp_res["n_del"],
        "n_ins": cp_res["n_ins"],
    }


def _run_e13_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-05: Red Line #1 — Cross-panel absolute MOS anchor drift vs paired CMOS."""
    rng = _ch13_rng_for("E14-05")
    true_q = [1.8, 2.5, 3.6, 4.3, 4.7]
    mos_res = simulate_cross_panel_mos_shift(
        true_q, panel_a_idx=[0, 1, 2], panel_b_idx=[2, 3, 4], rng=rng, n_raters=30,
    )

    if trace:
        print(format_trace_step(1, "Weak-anchor panel MOS(sys#2)" if lang == "en" else "弱锚点面板 MOS(sys#2)", round(mos_res["panel_a"][2]["mean_mos"], 3)))
        print(format_trace_step(2, "Strong-anchor panel MOS(sys#2)" if lang == "en" else "强锚点面板 MOS(sys#2)", round(mos_res["panel_b"][2]["mean_mos"], 3)))
        print(format_trace_step(3, "Cross-panel phantom shift" if lang == "en" else "跨面板虚假漂移", f"+{mos_res['cross_panel_shifts'][2]:.3f} MOS pts"))
        print(format_trace_step(4, "Same-panel paired CMOS" if lang == "en" else "同面板配对 CMOS", f"{mos_res['paired_cmos']['cmos_mean']:+.3f} +/- {mos_res['paired_cmos']['cmos_ci95_half']:.3f}"))

    return {
        "sys2_mos_weak_panel": round(mos_res["panel_a"][2]["mean_mos"], 3),
        "sys2_mos_strong_panel": round(mos_res["panel_b"][2]["mean_mos"], 3),
        "cross_panel_phantom_shift": round(mos_res["cross_panel_shifts"][2], 3),
        "paired_cmos_mean": round(mos_res["paired_cmos"]["cmos_mean"], 3),
        "paired_cmos_ci95_half": round(mos_res["paired_cmos"]["cmos_ci95_half"], 3),
    }


def _run_e13_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-06: Red Line #2A — SIM-o vs SIM-r coloration inflation & cross-codec rank inversion."""
    rng = _ch13_rng_for("E14-06")
    codec_a = simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.95, gamma_gen=0.78, eta_content=0.60, beta_coloration=0.10, noise_std=0.06,
    )
    codec_b = simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.72, gamma_gen=0.66, eta_content=0.55, beta_coloration=0.68, noise_std=0.06,
    )
    rank_inverted = (codec_a["mean_sim_o"] > codec_b["mean_sim_o"]) and (
        codec_b["mean_sim_r"] > codec_a["mean_sim_r"]
    )

    if trace:
        print(format_trace_step(1, "Clean Codec A (beta=0.10)", f"SIM-o={codec_a['mean_sim_o']:.4f}, SIM-r={codec_a['mean_sim_r']:.4f}"))
        print(format_trace_step(2, "Colored Codec B (beta=0.68)", f"SIM-o={codec_b['mean_sim_o']:.4f}, SIM-r={codec_b['mean_sim_r']:.4f} (theory bias=+{codec_b['theory_bias']:.4f})"))
        print(format_trace_step(3, "Rank inversion under SIM-r" if lang == "en" else "SIM-r 引发排位反转", rank_inverted))

    return {
        "codecA_sim_o": round(codec_a["mean_sim_o"], 4),
        "codecA_sim_r": round(codec_a["mean_sim_r"], 4),
        "codecB_sim_o": round(codec_b["mean_sim_o"], 4),
        "codecB_sim_r": round(codec_b["mean_sim_r"], 4),
        "codecB_theory_bias": round(codec_b["theory_bias"], 4),
        "rank_inverted_under_sim_r": bool(rank_inverted),
    }


def _run_e13_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-07: Red Line #2B — DEAF acoustic-vs-text conflict & AudioJudge order-flip bias."""
    rng = _ch13_rng_for("E14-07")
    judge_res = deaf_and_order_bias_audit(
        rng, n_pairs=200, text_dominance_weight=0.68, position_primacy_bias=0.42,
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "DEAF conflict probe", f"acoustic_faith={judge_res['acoustic_faithfulness']:.4f}, text_hijack={judge_res['text_hijack_rate']:.4f}"))
            print(format_trace_step(2, "AudioJudge one-way bias", f"first_slot_win={judge_res['one_way_first_slot_rate']:.4f}, acc={judge_res['one_way_acc']:.4f}"))
            print(format_trace_step(3, "Swapped (A,B)+(B,A) consensus", f"flip_rate={judge_res['order_flip_rate']:.4f}, consensus_acc={judge_res['consensus_acc_on_decided']:.4f}"))
        else:
            print(format_trace_step(1, "DEAF 声学与文本冲突探针", f"声学忠实度={judge_res['acoustic_faithfulness']:.4f}，文本捷径劫持率={judge_res['text_hijack_rate']:.4f}"))
            print(format_trace_step(2, "AudioJudge 单向评测首位偏置", f"首位胜率={judge_res['one_way_first_slot_rate']:.4f}，单向准确率={judge_res['one_way_acc']:.4f}"))
            print(format_trace_step(3, "双向互换 (A,B)+(B,A) 一致集校准", f"顺序翻转率={judge_res['order_flip_rate']:.4f}，一致集准确率升至 {judge_res['consensus_acc_on_decided']:.4f}"))

    return {
        "deaf_acoustic_faithfulness": round(judge_res["acoustic_faithfulness"], 4),
        "deaf_text_hijack_rate": round(judge_res["text_hijack_rate"], 4),
        "one_way_first_slot_rate": round(judge_res["one_way_first_slot_rate"], 4),
        "order_flip_rate": round(judge_res["order_flip_rate"], 4),
        "one_way_acc": round(judge_res["one_way_acc"], 4),
        "swapped_consensus_acc": round(judge_res["consensus_acc_on_decided"], 4),
    }


def _run_e13_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-08: Fixed task probabilities and a parameter-filling macro average."""
    # Preserve the original output keys for callers. The three inputs are hypothetical.
    p_text = 0.85
    p_voice_frontier = 0.796
    p_voice_mid = 0.38
    res = {
        "text_pass4": round(pass_power_k(p_text, 4), 4),
        "voice_frontier_pass4": round(pass_power_k(p_voice_frontier, 4), 4),
        "voice_mid_pass4": round(pass_power_k(p_voice_mid, 4), 4),
        "voice_frontier_pass8": round(pass_power_k(p_voice_frontier, 8), 4),
        "two_tasks_pass4": mean_pass_power_k([1., 0.], 4),
        "power_of_mean_counterexample": pass_power_k(.5, 4),
        # VoiceAgentBench, Table 3. Joint per-query outcomes are unavailable.
        "qwen25_omni_ts_to_pf_retention": None,  # legacy key, undefined
        "sintc_ts_pct": 99.75,
        "pf_by_task_pct": [1.25, 0.0, 0.29],
        "macro_pf_pct": round((1.25 + 0.0 + 0.29) / 3, 4),
    }

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Task A (p=0.85) pass^4", res["text_pass4"]))
            print(format_trace_step(2, "Task B (p=0.796)", f"pass^4={res['voice_frontier_pass4']}, pass^8={res['voice_frontier_pass8']}"))
            print(format_trace_step(3, "Task C (p=0.38) pass^4", res["voice_mid_pass4"]))
            print(format_trace_step(4, "VoiceAgentBench macro PF", f"{res['macro_pf_pct']:.4f}%"))
            print(format_trace_step(5, "p = [1, 0]", f"mean(p^4)={res['two_tasks_pass4']}, mean(p)^4={res['power_of_mean_counterexample']}"))
        else:
            print(format_trace_step(1, "任务 A (p=0.85) 连续 4 次成功率 pass^4", res["text_pass4"]))
            print(format_trace_step(2, "任务 B (p=0.796) 多次可靠性衰减", f"pass^4={res['voice_frontier_pass4']}，pass^8={res['voice_frontier_pass8']}"))
            print(format_trace_step(3, "任务 C (p=0.38) 连续 4 次成功率 pass^4", res["voice_mid_pass4"]))
            print(format_trace_step(4, "VoiceAgentBench 三任务宏平均填参得分", f"{res['macro_pf_pct']:.4f}%"))
            print(format_trace_step(5, "Jensen 不等式反例 p=[1, 0]", f"先乘方再平均 mean(p^4)={res['two_tasks_pass4']} vs 先平均再乘方 mean(p)^4={res['power_of_mean_counterexample']}"))

    return res


def _run_e13_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-09: Red Line #3 — Streaming vs Strictly Causal vs Hop-Normalized RTF trap."""
    c1 = streaming_rtf_and_latency_audit(65.0, hop_ms=80.0, window_ms=320.0, lookahead_frames=2, concurrency=1)
    c6 = streaming_rtf_and_latency_audit(65.0, hop_ms=80.0, window_ms=320.0, lookahead_frames=2, concurrency=6)
    causal_c1 = streaming_rtf_and_latency_audit(4.4, hop_ms=80.0, window_ms=80.0, lookahead_frames=0, concurrency=1)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "C=1 (hop=80ms, win=320ms, LA=2)", f"RTF_hop={c1['rtf_hop']:.4f}, algo_lat={c1['algo_latency_ms']:.1f}ms, causal={c1['strictly_causal']}"))
            print(format_trace_step(2, "C=6 contention trap", f"RTF_hop={c6['rtf_hop']:.4f} (FAIL!) vs deceptive RTF_win={c6['rtf_window_deceptive']:.4f} (false_pass={c6['deceptive_realtime_false_pass']})"))
            print(format_trace_step(3, "Strictly causal T-Mimi (LA=0)", f"RTF_hop={causal_c1['rtf_hop']:.4f}, algo_lat={causal_c1['algo_latency_ms']:.1f}ms"))
        else:
            print(format_trace_step(1, "单路 C=1（帧移 80 ms，窗长 320 ms，前瞻 2 帧）", f"真实 RTF_hop={c1['rtf_hop']:.4f}，算法延迟={c1['algo_latency_ms']:.1f} ms，严格因果={c1['strictly_causal']}"))
            print(format_trace_step(2, "6 并发资源争用与窗长分母陷阱", f"真实 RTF_hop={c6['rtf_hop']:.4f}（超时失败！）vs 误导性 RTF_win={c6['rtf_window_deceptive']:.4f}（误判达标={c6['deceptive_realtime_false_pass']}）"))
            print(format_trace_step(3, "严格因果 T-Mimi（0 帧前瞻）对照", f"RTF_hop={causal_c1['rtf_hop']:.4f}，算法延迟={causal_c1['algo_latency_ms']:.1f} ms"))

    return {
        "c1_rtf_hop": round(c1["rtf_hop"], 4),
        "c1_algo_latency_ms": round(c1["algo_latency_ms"], 1),
        "c1_strictly_causal": c1["strictly_causal"],
        "c6_rtf_hop": round(c6["rtf_hop"], 4),
        "c6_rtf_window_deceptive": round(c6["rtf_window_deceptive"], 4),
        "c6_deceptive_false_pass": c6["deceptive_realtime_false_pass"],
        "tmimi_causal_rtf": round(causal_c1["rtf_hop"], 4),
    }


def _run_e13_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-10: Four-layer commercial license audit across 8 real-world stacks."""
    comm_pipecat_policy = {"commercial": True, "on_device_edge": False, "framework": "pipecat", "revenue_arr_usd": 2_000_000}
    stacks = {
        "qwen25_7b": [{"name": "Qwen2.5-Omni-7B"}],
        "qwen25_3b": [{"name": "Qwen2.5-Omni-3B"}],
        "f5_tts_emilia": [{"name": "F5-TTS"}],
        "qwen3_tts_clean": [{"name": "Qwen3-TTS-12Hz"}, {"name": "AudioSeal"}],
        "pipecat_livekit_td": [{"name": "livekit-turn-detector"}, {"name": "silero-vad"}],
        "pipecat_smart_turn": [{"name": "pipecat-smart-turn-v3"}, {"name": "silero-vad"}],
        "avatar_insightface": [{"name": "LivePortrait"}],
        "meeting_sortformer": [{"name": "NeMo-Parakeet-TDT-0.6B-v2"}, {"name": "NeMo-Sortformer"}],
    }
    reports = {k: evaluate_four_layer_license(v, comm_pipecat_policy) for k, v in stacks.items()}
    verdicts = {k: r["overall_verdict"] for k, r in reports.items()}

    if trace:
        for idx, (k, r) in enumerate(reports.items(), start=1):
            reason = r["blockers"][0] if r["blockers"] else (r["warnings"][0] if r["warnings"] else ("clean" if lang == "en" else "四层全绿"))
            lbl = k if lang == "en" else f"技术栈 {k}"
            print(format_trace_step(idx, lbl, f"{r['overall_verdict']} ({reason})"))

    return {
        "verdicts": verdicts,
        "n_blocked": sum(1 for v in verdicts.values() if v == "BLOCK"),
        "n_shippable": sum(1 for v in verdicts.values() if v != "BLOCK"),
    }


def _run_e13_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-11: Policy sensitivity sweep (Startup vs Enterprise ARR, Edge vs Cloud, LiveKit vs Pipecat)."""
    edge_pol = {"commercial": True, "on_device_edge": True, "framework": "custom", "allow_custom_aup": False}
    startup_pol = {"commercial": True, "revenue_arr_usd": 3_000_000, "allow_custom_aup": True}
    ent_pol = {"commercial": True, "revenue_arr_usd": 25_000_000, "allow_custom_aup": False}
    lk_pol = {"commercial": True, "framework": "livekit"}
    res = {
        "ten_vad_edge": evaluate_four_layer_license([{"name": "TEN-VAD"}], edge_pol)["overall_verdict"],
        "silero_vad_edge": evaluate_four_layer_license([{"name": "silero-vad"}], edge_pol)["overall_verdict"],
        "ltx2_startup_3m": evaluate_four_layer_license([{"name": "LTX-2"}], startup_pol)["overall_verdict"],
        "ltx2_enterprise_25m": evaluate_four_layer_license([{"name": "LTX-2"}], ent_pol)["overall_verdict"],
        "gemma3n_strict_osi": evaluate_four_layer_license([{"name": "Gemma-3n"}], ent_pol)["overall_verdict"],
        "gemma4_strict_osi": evaluate_four_layer_license([{"name": "Gemma-4"}], ent_pol)["overall_verdict"],
        "livekit_td_on_livekit": evaluate_four_layer_license([{"name": "livekit-turn-detector"}], lk_pol)["overall_verdict"],
    }

    if trace:
        for idx, (k, v) in enumerate(res.items(), start=1):
            lbl = k if lang == "en" else f"策略场景 {k}"
            print(format_trace_step(idx, lbl, v))

    return res


def _run_e13_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-12: Hard-Constraint Pareto Selection — Scenarios S1 & S2."""
    scenarios = build_selection_scenarios()
    s1 = pareto_frontier_select(
        scenarios["S1_sub300ms_support_agent"]["candidates"],
        scenarios["S1_sub300ms_support_agent"]["constraints"],
        scenarios["S1_sub300ms_support_agent"]["objectives"],
    )
    s2 = pareto_frontier_select(
        scenarios["S2_offline_mobile_edge"]["candidates"],
        scenarios["S2_offline_mobile_edge"]["constraints"],
        scenarios["S2_offline_mobile_edge"]["objectives"],
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "S1 Support Agent", f"rejected={s1['n_rejected']}, pareto={s1['pareto_names']}"))
            print(format_trace_step(2, "S2 Offline Mobile Edge", f"rejected={s2['n_rejected']}, pareto={s2['pareto_names']}"))
        else:
            print(format_trace_step(1, "场景 S1 实时客服智能体", f"硬约束淘汰={s1['n_rejected']} 项，帕累托前沿={s1['pareto_names']}"))
            print(format_trace_step(2, "场景 S2 离线手机端侧部署", f"硬约束淘汰={s2['n_rejected']} 项，帕累托前沿={s2['pareto_names']}"))

    return {
        "s1_rejected": s1["n_rejected"],
        "s1_pareto_names": s1["pareto_names"],
        "s2_rejected": s2["n_rejected"],
        "s2_pareto_names": s2["pareto_names"],
    }


def _run_e13_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-13: Hard-Constraint Pareto Selection — Scenarios S3 & S4."""
    scenarios = build_selection_scenarios()
    s3 = pareto_frontier_select(
        scenarios["S3_studio_multilingual_tts"]["candidates"],
        scenarios["S3_studio_multilingual_tts"]["constraints"],
        scenarios["S3_studio_multilingual_tts"]["objectives"],
    )
    s4 = pareto_frontier_select(
        scenarios["S4_private_enterprise_meeting_asr"]["candidates"],
        scenarios["S4_private_enterprise_meeting_asr"]["constraints"],
        scenarios["S4_private_enterprise_meeting_asr"]["objectives"],
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "S3 Studio TTS", f"rejected={s3['n_rejected']}, pareto={s3['pareto_names']}, dominated={list(s3['dominated_by'].keys())}"))
            print(format_trace_step(2, "S4 Enterprise Meeting ASR", f"rejected={s4['n_rejected']}, pareto={s4['pareto_names']}, dominated={list(s4['dominated_by'].keys())}"))
        else:
            print(format_trace_step(1, "场景 S3 商用多语配音 TTS", f"硬约束淘汰={s3['n_rejected']}，前沿={s3['pareto_names']}，被严格支配={list(s3['dominated_by'].keys())}"))
            print(format_trace_step(2, "场景 S4 私有化会议转写 ASR", f"硬约束淘汰={s4['n_rejected']}，前沿={s4['pareto_names']}，被严格支配={list(s4['dominated_by'].keys())}"))

    return {
        "s3_rejected": s3["n_rejected"],
        "s3_pareto_names": s3["pareto_names"],
        "s3_dominated": list(s3["dominated_by"].keys()),
        "s4_pending": s4["pending_measurements"],
        "s4_rejected": s4["n_rejected"],
        "s4_pareto_names": s4["pareto_names"],
        "s4_dominated": list(s4["dominated_by"].keys()),
    }


def _run_e13_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-14: Bradley-Terry MLE exact KKT optimality & 200-resample Bootstrap 95% CI."""
    rng = _ch13_rng_for("E14-14")
    true_beta = np.array([1.10, 0.42, 0.35, -0.15, -0.62, -1.10], dtype=np.float64)
    n_models = len(true_beta)
    rows = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            p_ij = 1.0 / (1.0 + math.exp(-(true_beta[i] - true_beta[j])))
            wins_i = int(rng.binomial(40, p_ij))
            for _ in range(wins_i):
                rows.append((i, j))
            for _ in range(40 - wins_i):
                rows.append((j, i))
    comparisons = np.asarray(rows, dtype=np.int64)  # (N_matches, 2)
    bt_ci = bradley_terry_bootstrap_ci(comparisons, n_models=n_models, n_boot=200, seed=2026, l2_reg=0.0)
    w_mat = np.zeros((n_models, n_models), dtype=np.float64)  # (6, 6)
    np.add.at(w_mat, (comparisons[:, 0], comparisons[:, 1]), 1.0)
    bt_exact = fit_bradley_terry_mle(w_mat, l2_reg=0.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Tournament matches", int(comparisons.shape[0]), shape=comparisons.shape))
            print(format_trace_step(2, "MLE Elo scores", [round(float(x), 1) for x in bt_ci["elo"]]))
            print(format_trace_step(3, "Bootstrap 95% CI widths", [round(float(x), 1) for x in bt_ci["ci_width"]]))
            print(format_trace_step(4, "KKT gradient ||g||_inf", f"{bt_exact['grad_inf_norm']:.2e}"))
            print(format_trace_step(5, "CI separability", f"#1 vs #2={bt_ci['adjacent_separable'][0]['ci_separated']}, #2 vs #3={bt_ci['adjacent_separable'][1]['ci_separated']}"))
        else:
            print(format_trace_step(1, "两两对决总场次", int(comparisons.shape[0]), shape=comparisons.shape))
            print(format_trace_step(2, "Bradley-Terry 极大似然 Elo 分数", [round(float(x), 1) for x in bt_ci["elo"]]))
            print(format_trace_step(3, "200 次自助法 95% 置信区间宽度", [round(float(x), 1) for x in bt_ci["ci_width"]]))
            print(format_trace_step(4, "KKT 驻点梯度残差 ||g||_inf", f"{bt_exact['grad_inf_norm']:.2e}"))
            print(format_trace_step(5, "相邻排位置信区间可分性", f"#1 vs #2={bt_ci['adjacent_separable'][0]['ci_separated']}，#2 vs #3={bt_ci['adjacent_separable'][1]['ci_separated']}"))

    return {
        "n_matches": int(comparisons.shape[0]),
        "elo_rounded": [round(float(x), 1) for x in bt_ci["elo"]],
        "ci_widths": [round(float(x), 1) for x in bt_ci["ci_width"]],
        "mle_grad_inf_norm": float(f"{bt_exact['grad_inf_norm']:.2e}"),
        "top_vs_second_separated": bt_ci["adjacent_separable"][0]["ci_separated"],
        "second_vs_third_separated": bt_ci["adjacent_separable"][1]["ci_separated"],
    }


def _run_e13_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-15: Proxy calibration & ceiling compression (UTMOS vs TTSDS2 rank correlation)."""
    cal = proxy_calibration_and_ceiling_audit()

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Synthetic 8-system Spearman", f"UTMOS={cal['full_utmos_spearman']:.4f}, TTSDS2={cal['full_ttsds2_spearman']:.4f}"))
            print(format_trace_step(2, "Top-4 near-human ceiling", f"UTMOS Spearman={cal['top4_utmos_spearman']:.4f} (inverted!), TTSDS2={cal['top4_ttsds2_spearman']:.4f}"))
            print(format_trace_step(3, "Linear calibration RMSE", f"all={cal['rmse_linear_all']:.4f}, top4={cal['rmse_linear_top4']:.4f}"))
        else:
            print(format_trace_step(1, "全部 8 个系统秩相关 Spearman", f"UTMOS={cal['full_utmos_spearman']:.4f}，TTSDS2={cal['full_ttsds2_spearman']:.4f}"))
            print(format_trace_step(2, "前 4 名近真人高保真天花板区", f"UTMOS Spearman={cal['top4_utmos_spearman']:.4f}（发生秩反转！），TTSDS2={cal['top4_ttsds2_spearman']:.4f}"))
            print(format_trace_step(3, "线性校准均方根误差 RMSE", f"全集={cal['rmse_linear_all']:.4f}，前 4 名={cal['rmse_linear_top4']:.4f}"))

    return {
        "synthetic_systems": cal["systems"],
        "full_utmos_spearman": round(cal["full_utmos_spearman"], 4),
        "full_ttsds2_spearman": round(cal["full_ttsds2_spearman"], 4),
        "top4_utmos_spearman": round(cal["top4_utmos_spearman"], 4),
        "top4_utmos_kendall": round(cal["top4_utmos_kendall"], 4),
        "top4_ttsds2_kendall": round(cal["top4_ttsds2_kendall"], 4),
        "top4_ttsds2_spearman": round(cal["top4_ttsds2_spearman"], 4),
        "rmse_linear_all": round(cal["rmse_linear_all"], 4),
        "rmse_linear_top4": round(cal["rmse_linear_top4"], 4),
    }


def _run_e13_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E14-16: Bias-reduced FAD_inf extrapolation (1/n -> 0) & non-PSD rank-deficient safeguard."""
    rng = _ch13_rng_for("E14-16")
    d = 12
    mu_shift = np.zeros(d, dtype=np.float64)
    mu_shift[:4] = 0.5
    std_g = np.ones(d, dtype=np.float64)
    std_g[:4] = 1.25
    true_fad = float(np.sum(mu_shift**2) + np.sum((1.0 - std_g) ** 2))

    emb_ref = rng.standard_normal((1600, d))             # (1600, 12)
    emb_gen = rng.standard_normal((1600, d)) * std_g + mu_shift  # (1600, 12)
    fad_small_n40 = float(np.mean([
        compute_fad_psd_safe(emb_ref[k * 40 : (k + 1) * 40], emb_gen[k * 40 : (k + 1) * 40])
        for k in range(8)
    ]))
    extrap = fad_inf_extrapolation(emb_ref, emb_gen, [100, 160, 250, 400, 800], rng, n_repeats=10)
    small_diag = compute_fad_psd_safe(emb_ref[:8], emb_gen[:8], return_diagnostics=True)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Analytical Gaussian FAD (d=12)", f"true_FAD={true_fad:.4f}"))
            print(format_trace_step(2, "Small-sample bias (n=40)", f"FAD(40)={fad_small_n40:.4f} (bias=+{fad_small_n40-true_fad:.4f})"))
            print(format_trace_step(3, "1/n extrapolated FAD_inf", f"FAD_inf={extrap['fad_inf']:.4f} (err={abs(extrap['fad_inf']-true_fad):.4f}, R^2={extrap['r2_linear_fit']:.4f})"))
            print(format_trace_step(4, "Rank-deficient n=8 < d=12 guard", f"FAD={small_diag['fad']:.4f}, min_eig={small_diag['min_eig_sym_prod']:.2e}"))
        else:
            print(format_trace_step(1, "12 维高斯分布解析真值 FAD", f"真值 FAD={true_fad:.4f}"))
            print(format_trace_step(2, "小样本正偏置陷阱 (n=40)", f"FAD(40)={fad_small_n40:.4f}（虚高偏置 +{fad_small_n40-true_fad:.4f}）"))
            print(format_trace_step(3, "1/n 线性外推无偏估计 FAD_inf", f"FAD_inf={extrap['fad_inf']:.4f}（与真值误差={abs(extrap['fad_inf']-true_fad):.4f}，R^2={extrap['r2_linear_fit']:.4f}）"))
            print(format_trace_step(4, "秩亏小样本 n=8 < d=12 半正定截断保护", f"FAD={small_diag['fad']:.4f}，最小对称特征值={small_diag['min_eig_sym_prod']:.2e}"))

    return {
        "true_fad": round(true_fad, 4),
        "fad_at_n40": round(fad_small_n40, 4),
        "fad_at_n800": round(extrap["fad_by_n"][-1], 4),
        "fad_raw_intercept": round(extrap["raw_intercept"], 4),
        "fad_inf_extrap": round(extrap["fad_inf"], 4),
        "bias_at_n40": round(fad_small_n40 - true_fad, 4),
        "error_fad_inf": round(abs(extrap["fad_inf"] - true_fad), 4),
        "r2_inv_n_fit": round(extrap["r2_linear_fit"], 4),
        "rank_def_n8_fad": round(small_diag["fad"], 4),
        "rank_def_min_eig_sym": float(f"{small_diag['min_eig_sym_prod']:.2e}"),
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (E14-01 .. E14-16)
# ---------------------------------------------------------------------------

_EXERCISE_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "E15-01", "aliases": ("E14-01",),
        "tier": 1,
        "title_zh": "最小编辑距离 WER / CER 与静音循环幻觉上界",
        "title_en": "Minimum Edit Distance WER / CER and Unbounded Silence-Loop Hallucination",
        "equations": ("§15.3.1 (15-2, 15-3, 15-4)",),
        "epistemic": "exact",
        "section": "§15.3.1",
        "kernel": "ch14/core/text_normalization.py",
        "try_it_zh": "把静音重复次数参数 halluc_repeats 从 4 增至 8，观察 WER 突破 100% 且呈线性无界增长。",
        "try_it_en": "Raise halluc_repeats from 4 to 8 and observe WER exceed 100% unboundedly.",
        "fn": _run_e13_01,
    },
    {
        "id": "E15-02", "aliases": ("E14-02",),
        "tier": 3,
        "title_zh": "Whisper 文本归一化器五大陷阱与单边错配偏差",
        "title_en": "Quantifying Five Whisper Normalizer Traps and Asymmetric Mismatch",
        "equations": ("§15.3.2",),
        "epistemic": "exact",
        "section": "§15.3.2",
        "kernel": "ch14/core/text_normalization.py",
        "try_it_zh": "对比 symmetric whisper_en 与 asymmetric_hyp_only，体会单边归一化造成的虚高偏差。",
        "try_it_en": "Compare symmetric whisper_en vs asymmetric_hyp_only to measure one-sided WER inflation.",
        "fn": _run_e13_02,
    },
    {
        "id": "E15-03", "aliases": ("E14-03",),
        "tier": 1,
        "title_zh": "中英混读 MER 对比不安全英文正则与纯字符 CER",
        "title_en": "Code-Switched MER Versus Unsafe ASCII Regex and Pure CER",
        "equations": ("§15.3.1 (15-2, 15-3, 15-4)",),
        "epistemic": "exact",
        "section": "§15.3.1",
        "kernel": "ch14/core/text_normalization.py",
        "try_it_zh": "比较单个英文词替换（Whisper->WavLM）在 CER(50%) 与 MER(16.7%) 下的惩罚差异。",
        "try_it_en": "Compare CER (50%) vs MER (16.7%) on a single English word substitution in CJK text.",
        "fn": _run_e13_03,
    },
    {
        "id": "E15-04", "aliases": ("E14-04",),
        "tier": 2,
        "title_zh": "多说话人会议 cpWER 的最小置换搜索",
        "title_en": "Multi-Speaker Meeting cpWER via Minimum-Permutation Search",
        "equations": ("Eq. 15-5",),
        "epistemic": "exact",
        "section": "§15.3.1",
        "kernel": "ch14/core/text_normalization.py",
        "try_it_zh": "任意置换假设说话人标签 spk_0/1/2，验证 cpWER 严格置换不变而直算 WER 飙升。",
        "try_it_en": "Permute hypothesis speaker IDs arbitrarily and verify cpWER stays strictly invariant.",
        "fn": _run_e13_04,
    },
    {
        "id": "E15-05", "aliases": ("E14-05",),
        "tier": 3,
        "title_zh": "红线一 —— 跨听测面板 MOS 锚点漂移对比同面板配对 CMOS",
        "title_en": "Red Line 1 — Cross-Panel MOS Drift Versus Within-Panel Paired CMOS",
        "equations": ("§15.2.2",),
        "epistemic": "mechanistic_toy",
        "section": "§15.2.2",
        "kernel": "ch14/core/proxy_mos_metrics.py",
        "try_it_zh": "调大 anchor_weight 至 0.40，观察同一系统在不同面板的绝对 MOS 漂移突破 1 分。",
        "try_it_en": "Raise anchor_weight to 0.40 and watch identical-system MOS shift exceed 1.0 point.",
        "fn": _run_e13_05,
    },
    {
        "id": "E15-06", "aliases": ("E14-06",),
        "tier": 2,
        "title_zh": "红线二 A —— SIM-o 与 SIM-r 染色膨胀及跨编解码器排位反转",
        "title_en": "Red Line 2A — SIM-o Versus SIM-r Coloration Inflation and Rank Inversion",
        "equations": ("§15.3.3 (15-6, 15-7)",),
        "epistemic": "mechanistic_toy",
        "section": "§15.3.3",
        "kernel": "ch14/core/proxy_mos_metrics.py",
        "try_it_zh": "将高失真编解码器 B 的染色权重 beta 从 0.68 降为 0.10，验证 SIM-r 排位反转消失。",
        "try_it_en": "Lower Codec B beta_coloration from 0.68 to 0.10 and watch the SIM-r rank inversion vanish.",
        "fn": _run_e13_06,
    },
    {
        "id": "E15-07", "aliases": ("E14-07",),
        "tier": 3,
        "title_zh": "红线二 B —— DEAF 声学盲区与 AudioJudge 顺序翻转偏置",
        "title_en": "Red Line 2B — DEAF Acoustic Blindness and AudioJudge Order-Flip Bias",
        "equations": ("§15.2.2",),
        "epistemic": "mechanistic_toy",
        "section": "§15.2.2",
        "kernel": "ch14/core/proxy_mos_metrics.py",
        "try_it_zh": "对比单向打分与双向互换 (A,B)+(B,A) 一致集精度，验证互换消除首位偏置。",
        "try_it_en": "Compare one-way judging vs swapped (A,B)+(B,A) consensus accuracy eliminating primacy bias.",
        "fn": _run_e13_07,
    },
    {
        "id": "E15-08", "aliases": ("E14-08",),
        "tier": 1,
        "title_zh": "重复执行任务的可靠性与填参得分的统计范围",
        "title_en": "Repeated-task reliability and parameter-filling denominators",
        "equations": ("Eq. 15-8",),
        "epistemic": "exact",
        "section": "§15.3.4",
        "kernel": "ch14/core/streaming_arena_fad.py",
        "try_it_zh": "令两个任务的成功率分别为 1 和 0，比较先乘方与先平均的结果。",
        "try_it_en": "Compare the two orders of averaging and exponentiation when p is 1 and 0 on two tasks.",
        "fn": _run_e13_08,
    },
    {
        "id": "E15-09", "aliases": ("E14-09",),
        "tier": 1,
        "title_zh": "红线三 —— 流式前瞻因果性与帧移归一化 RTF 审计",
        "title_en": "Red Line 3 — Streaming Lookahead and Hop-Normalized RTF Audit",
        "equations": ("Eq. 15-1",),
        "epistemic": "exact",
        "section": "§15.2.2",
        "kernel": "ch14/core/streaming_arena_fad.py",
        "try_it_zh": "在 6 并发下对比 RTF_hop (>1 超实时) 与虚假 RTF_win (<0.3 误放行)。",
        "try_it_en": "At concurrency=6, compare true RTF_hop (>1.0 fail) against deceptive RTF_win (<0.3 false pass).",
        "fn": _run_e13_09,
    },
    {
        "id": "E15-10", "aliases": ("E14-10",),
        "tier": 4,
        "title_zh": "四层开源许可商用闸门实测",
        "title_en": "Four-Layer Commercial License Gate Audit Across Eight Open Stacks",
        "equations": ("Eq. 15-9",),
        "epistemic": "exact",
        "section": "§15.5.1",
        "kernel": "ch14/core/license_and_selection.py",
        "try_it_zh": "调节年营收阈值 revenue_arr_usd 与端侧开关 on_device_edge（如 True），观察八套真实开源技术栈的商用闸门判定切换。",
        "try_it_en": "Sweep revenue_arr_usd and toggle on_device_edge (e.g., true) to watch commercial license gate verdicts flip across the 8 real-world stacks.",
        "fn": _run_e13_10,
    },
    {
        "id": "E15-11", "aliases": ("E14-11",),
        "tier": 4,
        "title_zh": "许可策略边界扫参 —— 端侧、营收阈值与严格 OSI",
        "title_en": "License Policy Boundary Sweep Across Edge, Revenue, and Strict OSI",
        "equations": ("Eq. 15-9",),
        "epistemic": "exact",
        "section": "§15.5.2",
        "kernel": "ch14/core/license_and_selection.py",
        "try_it_zh": "将营收从 $9.99M 提至 $10.00M，观察 LTX-2 精准跨越社区上限闸门。",
        "try_it_en": "Cross the $10M ARR threshold on LTX-2 and inspect the WARN -> BLOCK transition.",
        "fn": _run_e13_11,
    },
    {
        "id": "E15-12", "aliases": ("E14-12",),
        "tier": 4,
        "title_zh": "硬约束帕累托选型 —— 实时客服（S1）与离线手机端侧（S2）",
        "title_en": "Hard-Constraint Pareto Selection — Support Agent (S1) and Offline Edge (S2)",
        "equations": ("Eq. 15-10",),
        "epistemic": "exact",
        "section": "§15.6.2",
        "kernel": "ch14/core/license_and_selection.py",
        "try_it_zh": "放宽 S2 内存硬约束至 7.0 GiB，观察 MiniCPM-o-4.5-Q4 进入帕累托前沿。",
        "try_it_en": "Relax S2 max_ram_gib to 7.0 GiB and watch MiniCPM-o-4.5-Q4 enter the Pareto frontier.",
        "fn": _run_e13_12,
    },
    {
        "id": "E15-13", "aliases": ("E14-13",),
        "tier": 4,
        "title_zh": "硬约束帕累托选型 —— 商用多语配音（S3）与私有会议转写（S4）",
        "title_en": "Hard-Constraint Pareto Selection — Studio TTS (S3) and On-Prem Meeting ASR (S4)",
        "equations": ("Eq. 15-10",),
        "epistemic": "exact",
        "section": "§15.6.2",
        "kernel": "ch14/core/license_and_selection.py",
        "try_it_zh": "检查 S3/S4 中哪些可行候选因同时劣于前沿模型而被严格支配剔除。",
        "try_it_en": "Inspect which feasible S3/S4 candidates are strictly dominated by frontier models.",
        "fn": _run_e13_13,
    },
    {
        "id": "E15-14", "aliases": ("E14-14",),
        "tier": 3,
        "title_zh": "Bradley-Terry 极大似然与 200 次自助法 95% 置信区间",
        "title_en": "Bradley-Terry MLE and 200-Resample Bootstrap 95% Confidence Intervals",
        "equations": ("§15.7.1 (15-11, 15-12, 15-15)", "Eq. 15-13", "Eq. 15-14"),
        "epistemic": "exact",
        "section": "§15.7.1",
        "kernel": "ch14/core/streaming_arena_fad.py",
        "try_it_zh": "核对 #2 与 #3 置信区间重叠判定，再将每对比赛局数增至 160 观察区间收窄 2×。",
        "try_it_en": "Check #2 vs #3 CI overlap, then quadruple match count to observe 2x narrower Elo CIs.",
        "fn": _run_e13_14,
    },
    {
        "id": "E15-15", "aliases": ("E14-15",),
        "tier": 3,
        "title_zh": "代理指标校准曲线与近真人高保真天花板秩反转",
        "title_en": "Proxy-Metric Calibration and Near-Human Ceiling Rank Inversion",
        "equations": ("§15.7.2",),
        "epistemic": "stylized_model",
        "section": "§15.7.2",
        "kernel": "ch14/core/proxy_mos_metrics.py",
        "try_it_zh": "对比全集 Spearman (+0.81) 与前 4 名近真人子集 UTMOS 秩反转 (-1.00)。",
        "try_it_en": "Contrast full-cohort UTMOS Spearman (+0.81) against its -1.00 inversion on the top-4 near-human tier.",
        "fn": _run_e13_15,
    },
    {
        "id": "E15-16", "aliases": ("E14-16",),
        "tier": 2,
        "title_zh": "减偏 FAD_inf 外推与秩亏协方差半正定截断",
        "title_en": "Bias-reduced FAD_inf Extrapolation and Rank-Deficient PSD Clamping",
        "equations": ("Eq. 15-16", "Eq. 15-17"),
        "epistemic": "exact",
        "section": "§15.7.3",
        "kernel": "ch14/core/streaming_arena_fad.py",
        "try_it_zh": "比较小样本 n=40 的严重正偏置与 1/n 线性外推 FAD_inf 如何精准逼近解析真值 1.25。",
        "try_it_en": "Compare biased FAD(n=40) against 1/n-extrapolated FAD_inf against the population value of 1.25.",
        "fn": _run_e13_16,
    },
)


def _build_cli() -> Any:
    """Build unified ChapterCLI when codes.chapters.ch00.cli_runner is importable."""
    specs = tuple(ExerciseSpec(**entry) for entry in _EXERCISE_DEFS)
    return ChapterCLI(
        chapter_id="ch14",
        title_zh="第 15 章 · 数据集、定量榜单、评测红线与系统选型验收",
        title_en="Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection",
        specs=specs,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Execute E14-01..E14-16 deterministically on CPU (<= 0.5 s) and return summaries."""
    return {entry["id"]: entry["fn"](trace=False, lang="zh") for entry in _EXERCISE_DEFS}


def _fallback_main(argv: Sequence[str] | None = None) -> int:
    """Pure stdlib argparse fallback CLI (zero dependency on ch00.cli_runner)."""
    parser = argparse.ArgumentParser(prog="ch14", description="Chapter 14 zero-GPU experiments (E14-01..E14-16)")
    parser.add_argument("--list", action="store_true", help="List E14-01..E14-16 without executing.")
    parser.add_argument("-e", "--exercise", action="append", help="Exercise ID(s), comma-separated or repeatable.")
    parser.add_argument("--tier", action="append", help="Filter by tier 1..4.")
    parser.add_argument("--trace", action="store_true", help="Print step-by-step pedagogical trace.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Output language.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    by_id = {e["id"].lower(): e for e in _EXERCISE_DEFS}
    selected = list(_EXERCISE_DEFS)
    if args.exercise:
        req = [tok.strip() for raw in args.exercise for tok in raw.split(",") if tok.strip()]
        unknown = [t for t in req if t.lower() not in by_id]
        if unknown:
            parser.error(f"Unknown exercise ID(s): {', '.join(unknown)}")
        selected = [by_id[t.lower()] for t in req]
    if args.tier:
        tiers = {int(tok.strip()) for raw in args.tier for tok in raw.split(",") if tok.strip()}
        selected = [e for e in selected if e["tier"] in tiers]

    if args.list:
        if not args.quiet:
            for e in selected:
                title = e["title_en"] if args.lang == "en" else e["title_zh"]
                print(f"{e['id']} | Tier {e['tier']} | {e['epistemic']} | {', '.join(e['equations'])} | {title}")
        return 0

    results = {
        e["id"]: e["fn"](trace=(args.trace and not args.as_json and not args.quiet), lang=args.lang)
        for e in selected
    }
    if not args.quiet:
        if args.as_json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            for eid, summary in results.items():
                print(f"[{eid}] {summary}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to ch00.cli_runner when available."""
    if _HAS_CLI_RUNNER:
        return _build_cli().main(argv)
    return _fallback_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
