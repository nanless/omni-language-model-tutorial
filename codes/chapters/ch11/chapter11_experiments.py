"""Chapter 11 runnable zero-GPU experiments E11-01 through E11-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments --list
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments --exercise E11-01 --trace
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch11.chapter11_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import sys
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch11.core.duplex_state_machine import (
    DuplexFSMConfig,
    anticipatory_planning_margin,
    compute_fdb_metrics,
    ctmc_turn_hazard_evolution,
    freeze_omni_l1_gate,
    jensen_shannon_divergence,
    minicpm_tdm_schedule,
    moshi_dual_stream_latency,
    moshi_rq_step_probabilities,
    personaplex_440hz_sentinel_separation,
    personaplex_kv_pinning_attention,
    run_duplex_fsm_trace,
    simulate_human_trp_gap_stats,
    syncllm_chunk_lookahead_schedule,
    vap_projection_probabilities,
    unpack_vap_states,
    pack_vap_state,
    voicechat_parallel_tool_timeline,
)
from codes.chapters.ch11.core.vad_eot_hangover import (
    classify_overlap_event,
    compute_bargein_rollback,
    evaluate_vad_vs_eot_roc,
    semantic_eot_decision,
    simulate_echo_self_interruption,
    speculative_eot_expected_cost,
    vad_hysteresis_hangover,
)


# ---------------------------------------------------------------------------
# Individual exercise runners (E11-01 .. E11-18)
# ---------------------------------------------------------------------------


def _run_e09_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-01 [T1]: Human cross-linguistic TRP gap (~200 ms) & Levinson cognitive paradox."""
    trp_stats = simulate_human_trp_gap_stats(n_turns=2000, seed=901)
    margin = anticipatory_planning_margin(planning_ms=600.0, modal_trp_gap_ms=200.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Simulated 2,000 human TRP gaps", f"mode={trp_stats['mode_ms']} ms, median={trp_stats['median_ms']} ms, overlap={trp_stats['overlap_frac']*100:.1f}%, [0,400ms]={trp_stats['within_0_400ms_frac']*100:.1f}%"))
            print(format_trace_step(2, "Levinson Eq. (11-2) anticipatory lead", f"T_plan(600) - Delta_TRP(200) = {margin['required_anticipatory_lead_ms']:.1f} ms ({margin['overlap_planning_ratio']*100:.1f}% overlap planning)"))
        else:
            print(format_trace_step(1, "2,000 轮人类 TRP 切换间隔分布", f"众数={trp_stats['mode_ms']} ms, 中位={trp_stats['median_ms']} ms, 重叠占比={trp_stats['overlap_frac']*100:.1f}%, [0,400ms]={trp_stats['within_0_400ms_frac']*100:.1f}%"))
            print(format_trace_step(2, "Levinson 式(11-2) 必须提前构思时长", f"T_plan(600) - Delta_TRP(200) = {margin['required_anticipatory_lead_ms']:.1f} ms（需提前 {margin['overlap_planning_ratio']*100:.1f}% 重叠规划）"))

    return {
        "mode_ms": trp_stats["mode_ms"],
        "median_ms": trp_stats["median_ms"],
        "overlap_frac": trp_stats["overlap_frac"],
        "within_0_400ms_frac": trp_stats["within_0_400ms_frac"],
        "required_anticipatory_lead_ms": margin["required_anticipatory_lead_ms"],
        "overlap_planning_ratio": round(margin["overlap_planning_ratio"], 4),
    }


def _run_e09_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-02 [T1]: Acoustic VAD Schmitt trigger & hangover latency vs premature cutoff."""
    p_vad = (
        [0.05] * 2
        + [0.90] * 11
        + [0.15] * 4   # 80 ms stop-consonant micro-gap
        + [0.88] * 10
        + [0.12] * 12  # 240 ms hesitation pause
        + [0.86] * 7
        + [0.08] * 15  # 300 ms final silence
    )
    h0 = vad_hysteresis_hangover(p_vad, hangover_frames=1, hop_ms=20.0)
    h5 = vad_hysteresis_hangover(p_vad, hangover_frames=5, hop_ms=20.0)
    h13 = vad_hysteresis_hangover(p_vad, hangover_frames=13, hop_ms=20.0)

    if trace:
        for idx, (lbl_en, lbl_zh, res) in enumerate(
            (
                ("hang=1 (20ms)", "尾挂 1 帧 (20 ms)", h0),
                ("hang=5 (100ms)", "尾挂 5 帧 (100 ms)", h5),
                ("hang=13 (260ms)", "尾挂 13 帧 (260 ms)", h13),
            ),
            start=1,
        ):
            if lang == "en":
                print(format_trace_step(idx, lbl_en, f"endpoints={res['n_endpoints']} (at {res['endpoint_indices']}), tax={res['hangover_tax_ms']} ms"))
            else:
                print(format_trace_step(idx, lbl_zh, f"切分端点数={res['n_endpoints']} (位置 {res['endpoint_indices']})，尾挂延迟税={res['hangover_tax_ms']} ms"))

    return {
        "hang_20ms_endpoints": h0["n_endpoints"],
        "hang_100ms_endpoints": h5["n_endpoints"],
        "hang_260ms_endpoints": h13["n_endpoints"],
        "hang_20ms_tax_ms": h0["hangover_tax_ms"],
        "hang_100ms_tax_ms": h5["hangover_tax_ms"],
        "hang_260ms_tax_ms": h13["hangover_tax_ms"],
    }


def _run_e09_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-03 [T2]: Acoustic silence timer vs Semantic/Prosodic EOT adaptive timeout & ROC AUC."""
    dec_complete = semantic_eot_decision(silence_ms=320.0, p_sem=0.90, p_pros=0.85)
    dec_hesitate = semantic_eot_decision(silence_ms=420.0, p_sem=0.15, p_pros=0.20)
    roc = evaluate_vad_vs_eot_roc(n_samples=400, seed=903)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Complete turn (p_sem=0.90, p_pros=0.85) @ 320 ms", f"tau={dec_complete['adaptive_timeout_ms']} ms -> trigger={dec_complete['trigger_eot']}"))
            print(format_trace_step(2, "Hesitation pause (p_sem=0.15, p_pros=0.20) @ 420 ms", f"tau={dec_hesitate['adaptive_timeout_ms']} ms -> trigger={dec_hesitate['trigger_eot']} (safely held!)"))
            print(format_trace_step(3, "400-turn ROC benchmark (VAD vs Semantic EOT)", f"AUC {roc['auc_acoustic_vad']} -> {roc['auc_semantic_eot']} (+{roc['auc_gain']}), false cutoff {roc['vad_400ms_false_cutoff_rate']} -> {roc['eot_false_cutoff_rate']}"))
        else:
            print(format_trace_step(1, "完整句尾 (p_sem=0.90, p_pros=0.85) 静音 320 ms", f"自适应门限={dec_complete['adaptive_timeout_ms']} ms -> 触发={dec_complete['trigger_eot']}"))
            print(format_trace_step(2, "句中犹豫 (p_sem=0.15, p_pros=0.20) 静音 420 ms", f"自适应门限={dec_hesitate['adaptive_timeout_ms']} ms -> 触发={dec_hesitate['trigger_eot']}（成功忍住！）"))
            print(format_trace_step(3, "400 轮 ROC 基准（纯 VAD 对比语义 EOT）", f"AUC {roc['auc_acoustic_vad']} -> {roc['auc_semantic_eot']} (+{roc['auc_gain']}), 误抢话率 {roc['vad_400ms_false_cutoff_rate']} -> {roc['eot_false_cutoff_rate']}"))

    return {
        "complete_timeout_ms": dec_complete["adaptive_timeout_ms"],
        "complete_trigger_at_320ms": dec_complete["trigger_eot"],
        "hesitate_timeout_ms": dec_hesitate["adaptive_timeout_ms"],
        "hesitate_trigger_at_420ms": dec_hesitate["trigger_eot"],
        "auc_acoustic_vad": roc["auc_acoustic_vad"],
        "auc_semantic_eot": roc["auc_semantic_eot"],
        "auc_gain": roc["auc_gain"],
        "vad_400ms_false_cutoff": roc["vad_400ms_false_cutoff_rate"],
        "eot_false_cutoff": roc["eot_false_cutoff_rate"],
        "eot_positive_count": roc["eot_positive_count"],
        "eot_tp_count": roc["eot_tp_count"],
        "eot_mean_positive_timeout_ms": roc["eot_mean_positive_timeout_ms"],
        "eot_mean_tp_timeout_ms": roc["eot_mean_tp_timeout_ms"],
    }


def _run_e09_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-04 [T1]: Deepgram Flux EagerEndOfTurn speculative LLM pre-computation ledger."""
    spec_78 = speculative_eot_expected_cost(p_hit=0.78, eot_confirm_extra_ms=180.0, llm_ttft_ms=200.0)
    spec_50 = speculative_eot_expected_cost(p_hit=0.50, eot_confirm_extra_ms=180.0, llm_ttft_ms=200.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "p_hit=0.78 (180 ms eager lead, 200 ms TTFT)", f"saved={spec_78['expected_latency_saved_ms']} ms, wasted_compute={spec_78['wasted_compute_pct']}%"))
            print(format_trace_step(2, "p_hit=0.50 (lower accuracy)", f"saved={spec_50['expected_latency_saved_ms']} ms, wasted_compute={spec_50['wasted_compute_pct']}%"))
        else:
            print(format_trace_step(1, "高命中率 p_hit=0.78（提前 180 ms 投机，200 ms TTFT）", f"期望省时={spec_78['expected_latency_saved_ms']} ms，作废算力占比={spec_78['wasted_compute_pct']}%"))
            print(format_trace_step(2, "低命中率 p_hit=0.50 对比", f"期望省时={spec_50['expected_latency_saved_ms']} ms，作废算力升至 {spec_50['wasted_compute_pct']}%"))

    return {
        "p_hit_0p78_saved_ms": spec_78["expected_latency_saved_ms"],
        "p_hit_0p78_wasted_compute_pct": spec_78["wasted_compute_pct"],
        "p_hit_0p50_saved_ms": spec_50["expected_latency_saved_ms"],
        "p_hit_0p50_wasted_compute_pct": spec_50["wasted_compute_pct"],
    }


def _run_e09_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-05 [T2]: Lu et al. 5-State Full-Duplex FSM vs Naive Binary VAD timeline."""
    scenario = (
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
    fsm_full = run_duplex_fsm_trace(scenario, DuplexFSMConfig(naive_vad_only=False))
    fsm_naive = run_duplex_fsm_trace(scenario, DuplexFSMConfig(naive_vad_only=True))

    if trace:
        hdr = "  Tick | Event             | 5-State FSM | Naive VAD" if lang == "en" else "  帧号 | 场景事件          | 五态全双工  | 朴素二态VAD"
        print(hdr)
        print("  " + "-" * 58)
        for idx, (f_r, n_r, ev) in enumerate(zip(fsm_full["trace"], fsm_naive["trace"], scenario)):
            print(f"   {idx:02d}  | {ev['event_tag']:<17} | {f_r['state']:<11} | {n_r['state']}")

    return {
        "full_visited_states": fsm_full["summary"]["visited_states"],
        "full_premature_takeovers": fsm_full["summary"]["premature_takeovers"],
        "full_backchannel_through": fsm_full["summary"]["backchannel_through"],
        "full_bargein_yields": fsm_full["summary"]["bargein_yields"],
        "naive_premature_takeovers": fsm_naive["summary"]["premature_takeovers"],
        "naive_false_backchannel_halts": fsm_naive["summary"]["false_backchannel_halts"],
    }


def _run_e09_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-06 [T2]: 4-class overlap discrimination (backchannel vs barge-in vs side-talk vs cough)."""
    ev_bc = classify_overlap_event(
        duration_ms=280.0, onset_slope_db_per_100ms=7.0, p_lexical_backchannel=0.92, snr_db=14.0, harmonicity=0.80
    )
    ev_barge = classify_overlap_event(
        duration_ms=520.0, onset_slope_db_per_100ms=18.0, p_lexical_backchannel=0.05, snr_db=16.0, harmonicity=0.82
    )
    ev_side = classify_overlap_event(
        duration_ms=900.0, onset_slope_db_per_100ms=10.0, p_lexical_backchannel=0.10, snr_db=1.2, harmonicity=0.72
    )
    ev_cough = classify_overlap_event(
        duration_ms=190.0, onset_slope_db_per_100ms=22.0, p_lexical_backchannel=0.00, snr_db=15.0, harmonicity=0.18
    )

    if trace:
        for idx, (name_en, name_zh, ev) in enumerate(
            (
                ("backchannel", "回馈词 (backchannel)", ev_bc),
                ("barge_in", "真实打断 (barge_in)", ev_barge),
                ("side_talk", "旁人插话 (side_talk)", ev_side),
                ("ambient_noise", "咳嗽/环境噪 (ambient_noise)", ev_cough),
            ),
            start=1,
        ):
            if lang == "en":
                print(format_trace_step(idx, name_en, f"label={ev['label']}, decision={ev['decision']}, score={ev['bargein_score']}"))
            else:
                print(format_trace_step(idx, name_zh, f"判定={ev['label']}，动作={ev['decision']}，打断得分={ev['bargein_score']}"))

    return {
        "backchannel": ev_bc,
        "barge_in": ev_barge,
        "side_talk": ev_side,
        "ambient_noise": ev_cough,
    }


def _run_e09_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-07 [T3]: Loudspeaker echo self-interruption loop & NLMS AEC rescue."""
    echo_res = simulate_echo_self_interruption(seed=907)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "NLMS AEC echo cancellation (3-tap room RIR)", f"ERLE={echo_res['erle_db']} dB"))
            print(format_trace_step(2, "False self-interrupt frames [0.35, 1.00] s", f"raw_mic={echo_res['raw_false_self_interrupt_frames']} -> aec_cleaned={echo_res['aec_false_self_interrupt_frames']}"))
            print(format_trace_step(3, "True user barge-in detection [1.09, 1.42] s", f"aec_detected={echo_res['aec_true_bargein_detected_frames']} frames"))
        else:
            print(format_trace_step(1, "NLMS AEC 回声消除（三径房间冲激响应）", f"ERLE={echo_res['erle_db']} dB"))
            print(format_trace_step(2, "纯回声区间误自打断帧数 [0.35, 1.00] s", f"原始麦={echo_res['raw_false_self_interrupt_frames']} 帧 -> AEC 净化={echo_res['aec_false_self_interrupt_frames']} 帧"))
            print(format_trace_step(3, "真实用户打断检出帧数 [1.09, 1.42] s", f"AEC 检出={echo_res['aec_true_bargein_detected_frames']} 帧"))

    return {
        "nlms_erle_db": echo_res["erle_db"],
        "raw_false_self_interrupt_frames": echo_res["raw_false_self_interrupt_frames"],
        "aec_false_self_interrupt_frames": echo_res["aec_false_self_interrupt_frames"],
        "aec_true_bargein_detected_frames": echo_res["aec_true_bargein_detected_frames"],
    }


def _run_e09_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-08 [T2]: Faster-than-real-time synthesis phantom-context bug & audio_end_ms rollback."""
    utterance = [
        ("Your", 0.0, 260.0),
        ("flight", 260.0, 620.0),
        ("to", 620.0, 820.0),
        ("Chicago", 820.0, 1420.0),
        ("departs", 1420.0, 1980.0),
        ("at", 1980.0, 2200.0),
        ("four", 2200.0, 2600.0),
        ("fifteen", 2600.0, 3200.0),
        ("from", 3200.0, 3550.0),
        ("Gate", 3550.0, 3950.0),
        ("B", 3950.0, 4250.0),
        ("twelve", 4250.0, 4800.0),
        ("and", 4800.0, 5100.0),
        ("confirmation", 5100.0, 5950.0),
        ("code", 5950.0, 6400.0),
        ("is", 6400.0, 6700.0),
        ("Delta", 6700.0, 7300.0),
        ("nine", 7300.0, 8000.0),
    ]
    rb = compute_bargein_rollback(utterance, bargein_ms=2000.0, flush_delay_ms=80.0, tts_rtf=0.15)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "8.0 s utterance synthesized in 1.2 s (RTF=0.15)", f"barge-in @ 2000 ms + 80 ms flush -> audio_end_ms={rb['audio_end_ms']} ms"))
            print(format_trace_step(2, "Heard prefix retained vs phantom truncated", f"heard={rb['heard_word_count']} words ('{rb['heard_prefix']}'), truncated={rb['phantom_unplayed_word_count']} ({rb['phantom_fraction_prevented']*100:.1f}%)"))
        else:
            print(format_trace_step(1, "8.0 s 话语仅 1.2 s 即合成完毕 (RTF=0.15)", f"2000 ms 打断 + 80 ms 冲刷 -> 实播截断点={rb['audio_end_ms']} ms"))
            print(format_trace_step(2, "实播前缀保留 vs 幻影尾段清除", f"已听={rb['heard_word_count']} 词 ('{rb['heard_prefix']}'), 拦截未播幻影={rb['phantom_unplayed_word_count']} 词 ({rb['phantom_fraction_prevented']*100:.1f}%)"))

    return {
        "total_audio_ms": rb["total_audio_ms"],
        "synth_wall_ms": rb["synth_wall_ms"],
        "audio_end_ms": rb["audio_end_ms"],
        "heard_word_count": rb["heard_word_count"],
        "phantom_unplayed_word_count": rb["phantom_unplayed_word_count"],
        "phantom_fraction_prevented": rb["phantom_fraction_prevented"],
        "heard_prefix": rb["heard_prefix"],
    }


def _run_e09_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-09 [T1]: L0-L3 architectural latency floor ledger."""
    l0_cascaded_ms = 20.0 + 35.0 + 180.0 + 140.0 + 180.0 + 60.0 + 120.0 + 50.0
    l0_spec_ms = 20.0 + 25.0 + 90.0 + 60.0 + 95.0 + 30.0 + 65.0 + 40.0
    l1_freeze_ms = 80.0 + 120.0 + 110.0 + 60.0
    l2_moshi = moshi_dual_stream_latency(12.5, acoustic_delay_steps=1, compute_overhead_ms=40.0)
    speedup = round(l0_cascaded_ms / l2_moshi["practical_latency_ms"], 2)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "L0 cascaded (typical vs speculative EOT)", f"{l0_cascaded_ms} ms vs {l0_spec_ms} ms"))
            print(format_trace_step(2, "L1 sidecar (Freeze-Omni) vs L2 lockstep (Moshi)", f"L1={l1_freeze_ms} ms, L2 theory={l2_moshi['theoretical_latency_ms']} ms / practical={l2_moshi['practical_latency_ms']} ms ({speedup}x vs L0)"))
        else:
            print(format_trace_step(1, "L0 级联管线延迟地板（常规 vs 投机 EOT）", f"{l0_cascaded_ms} ms vs {l0_spec_ms} ms"))
            print(format_trace_step(2, "L1 旁路门控 (Freeze-Omni) vs L2 锁步双流 (Moshi)", f"L1={l1_freeze_ms} ms，L2 理论={l2_moshi['theoretical_latency_ms']} ms / 工程={l2_moshi['practical_latency_ms']} ms（相对 L0 提速 {speedup}x）"))

    return {
        "l0_cascaded_typical_ms": l0_cascaded_ms,
        "l0_cascaded_speculative_ms": l0_spec_ms,
        "l1_sidecar_est_ms": l1_freeze_ms,
        "l2_moshi_theoretical_ms": l2_moshi["theoretical_latency_ms"],
        "l2_moshi_practical_ms": l2_moshi["practical_latency_ms"],
        "l2_vs_l0_typical_speedup_x": speedup,
    }


def _run_e09_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-10 [T3]: Moshi 12.5 Hz RQ-Transformer acoustic delay Delta_a & chain-rule check."""
    m_d1 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=1, compute_overhead_ms=40.0)
    m_d2 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=2, compute_overhead_ms=40.0)
    rng10 = np.random.default_rng(910)
    h_t = rng10.standard_normal(16)
    w_txt = rng10.standard_normal((12, 16)) * 0.4
    w_dep = rng10.standard_normal((8, 10, 8)) * 0.4
    e_dep = rng10.standard_normal((8, 12, 8)) * 0.3
    rq = moshi_rq_step_probabilities(h_t, w_txt, w_dep, e_dep, sampled_text=3, sampled_sys_codes=[1, 4, 2, 0, 5, 3, 7, 2])
    residual = abs(rq["joint_logprob"] - (rq["text_logprob"] + rq["codebooks_logprob_sum"]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Moshi 12.5 Hz (80 ms/frame) delay floor", f"Delta_a=1->{m_d1['theoretical_latency_ms']} ms, Delta_a=2->{m_d2['theoretical_latency_ms']} ms, {m_d1['total_parallel_streams']} parallel streams @ {m_d1['single_stream_kbps']} kbps"))
            print(format_trace_step(2, "RQ-Transformer Eq. (9-13) chain rule", f"text_lp={rq['text_logprob']:.4f} + cb_sum={rq['codebooks_logprob_sum']:.4f} = {rq['joint_logprob']:.4f} (res={residual:.2e})"))
        else:
            print(format_trace_step(1, "Moshi 12.5 Hz（每帧 80 ms）双流延迟底线", f"Delta_a=1 -> {m_d1['theoretical_latency_ms']} ms，Delta_a=2 -> {m_d2['theoretical_latency_ms']} ms，共 {m_d1['total_parallel_streams']} 条并行流 @ {m_d1['single_stream_kbps']} kbps"))
            print(format_trace_step(2, "RQ-Transformer 式(9-13) 链式分解校验", f"文本={rq['text_logprob']:.4f} + 8 码本={rq['codebooks_logprob_sum']:.4f} = 联合 {rq['joint_logprob']:.4f}（残差={residual:.2e}）"))

    return {
        "delta1_theoretical_ms": m_d1["theoretical_latency_ms"],
        "delta2_theoretical_ms": m_d2["theoretical_latency_ms"],
        "single_stream_kbps": m_d1["single_stream_kbps"],
        "total_parallel_streams": m_d1["total_parallel_streams"],
        "rq_text_logprob": rq["text_logprob"],
        "rq_codebooks_logprob_sum": rq["codebooks_logprob_sum"],
        "rq_joint_logprob": rq["joint_logprob"],
        "chain_rule_residual": residual,
    }


def _run_e09_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-11 [T4]: PersonaPlex KV-Cache Voice-Prompt Pinning vs FIFO Eviction."""
    kv = personaplex_kv_pinning_attention(n_prompt=16, window_capacity=64, total_steps=240, d_head=32, seed=911)

    if trace:
        for idx, (t_cp, mf, mp, cf, cp) in enumerate(
            zip(kv["checkpoints"], kv["fifo_prompt_attn_mass"], kv["pinned_prompt_attn_mass"], kv["fifo_persona_cosine"], kv["pinned_persona_cosine"]),
            start=1,
        ):
            if lang == "en":
                print(format_trace_step(idx, f"step t={t_cp} (W=64)", f"prompt_mass: FIFO={mf:.4f} vs Pin={mp:.4f} | persona_cos: FIFO={cf:.4f} vs Pin={cp:.4f}"))
            else:
                print(format_trace_step(idx, f"第 {t_cp} 步（滑窗 W=64）", f"音色提示注意力质量：FIFO={mf:.4f} vs 永久钉住={mp:.4f} | 音色余弦：FIFO={cf:.4f} vs 钉住={cp:.4f}"))

    return {
        "checkpoints": kv["checkpoints"],
        "fifo_edge_counts": {str(t): kv["fifo_prompt_counts"][t] for t in (63, 64, 78, 79)},
        "fifo_prompt_attn_mass": kv["fifo_prompt_attn_mass"],
        "pinned_prompt_attn_mass": kv["pinned_prompt_attn_mass"],
        "fifo_persona_cosine": kv["fifo_persona_cosine"],
        "pinned_persona_cosine": kv["pinned_persona_cosine"],
    }


def _run_e09_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-12 [T4]: PersonaPlex 440 Hz pure-sine user-channel sentinel vs silence & speech."""
    s440 = personaplex_440hz_sentinel_separation(sample_rate=16000, duration_s=0.32, sentinel_hz=440.0, seed=912)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "440 Hz narrowband energy concentration", f"sentinel={s440['sentinel_440hz_concentration']:.4f}, silence={s440['silence_440hz_concentration']:.4f}, speech={s440['speech_440hz_concentration']:.4f}"))
            print(format_trace_step(2, "Wiener spectral flatness (Eq. 9-18)", f"sentinel={s440['sentinel_spectral_flatness']:.2e}, silence={s440['silence_spectral_flatness']:.4f}, speech={s440['speech_spectral_flatness']:.4f}"))
            print(format_trace_step(3, "Premature prefill speak probability", f"silence={s440['premature_speak_prob_silence']:.4f} vs 440Hz={s440['premature_speak_prob_440hz']:.6f}"))
        else:
            print(format_trace_step(1, "440 Hz 窄带能量集中度", f"哨兵纯音={s440['sentinel_440hz_concentration']:.4f}，静音={s440['silence_440hz_concentration']:.4f}，语音={s440['speech_440hz_concentration']:.4f}"))
            print(format_trace_step(2, "维纳谱平坦度（式 9-18）", f"哨兵={s440['sentinel_spectral_flatness']:.2e}，静音={s440['silence_spectral_flatness']:.4f}，语音={s440['speech_spectral_flatness']:.4f}"))
            print(format_trace_step(3, "预填阶段误开口概率对比", f"普通静音={s440['premature_speak_prob_silence']:.4f} vs 440 Hz 哨兵={s440['premature_speak_prob_440hz']:.6f}"))

    return s440


def _run_e09_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-13 [T3]: MiniCPM-o 4.5 Omni-Flow 1 Hz proactive TDM token & FSQ stream schedule."""
    tdm = minicpm_tdm_schedule(n_slices=6, speak_decisions=[0, 0, 1, 1, 0, 1])

    if trace:
        for row in tdm["timeline"]:
            if lang == "en":
                print(format_trace_step(int(row["slice"]), f"Slice t={row['t_start_s']}s [{row['gate']}]", f"perc={row['perception_tokens']}, llm_out={row['llm_output_tokens']}, fsq={row['cosyvoice2_fsq_tokens']}, cum_KV={row['cumulative_kv_tokens']}"))
            else:
                print(format_trace_step(int(row["slice"]), f"时间片 t={row['t_start_s']}s [{row['gate']}]", f"感知={row['perception_tokens']}，LLM 输出={row['llm_output_tokens']}，FSQ 语音={row['cosyvoice2_fsq_tokens']}，累计 KV={row['cumulative_kv_tokens']}"))

    return {
        "perception_tokens_per_slice": tdm["perception_tokens_per_slice"],
        "total_llm_kv_tokens_6s": tdm["total_llm_kv_tokens"],
        "total_fsq_speech_tokens_6s": tdm["total_fsq_speech_tokens"],
        "avg_kv_tokens_per_min_50pct_duty": tdm["avg_kv_tokens_per_min"],
        "slice_gates": [row["gate"] for row in tdm["timeline"]],
    }


def _run_e09_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-14 [T3]: SyncLLM synchronous chunk lookahead vs network RTT boundary."""
    sync_1 = syncllm_chunk_lookahead_schedule(chunk_ms=200.0, lookahead_chunks=1, infer_ms=45.0, rtt_ms_list=(40.0, 160.0, 310.0, 420.0))
    sync_2 = syncllm_chunk_lookahead_schedule(chunk_ms=200.0, lookahead_chunks=2, infer_ms=45.0, rtt_ms_list=(40.0, 160.0, 310.0, 420.0))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "L_a=1 (200 ms chunk, 45 ms infer)", f"RTT_max={sync_1['max_zero_stall_rtt_ms']} ms, stall@420ms={sync_1['evaluations'][-1]['underrun_stall_ms']} ms"))
            print(format_trace_step(2, "L_a=2 (400 ms lookahead budget)", f"RTT_max={sync_2['max_zero_stall_rtt_ms']} ms, stall@420ms={sync_2['evaluations'][-1]['underrun_stall_ms']} ms"))
        else:
            print(format_trace_step(1, "前瞻 1 块 L_a=1（200 ms 块长，45 ms 推理）", f"零卡顿最大 RTT={sync_1['max_zero_stall_rtt_ms']} ms，RTT=420 ms 时欠载卡顿={sync_1['evaluations'][-1]['underrun_stall_ms']} ms"))
            print(format_trace_step(2, "前瞻 2 块 L_a=2（400 ms 前瞻预算）", f"零卡顿最大 RTT={sync_2['max_zero_stall_rtt_ms']} ms，RTT=420 ms 时欠载卡顿={sync_2['evaluations'][-1]['underrun_stall_ms']} ms"))

    return {
        "la1_max_zero_stall_rtt_ms": sync_1["max_zero_stall_rtt_ms"],
        "la1_underrun_at_420ms_rtt": sync_1["evaluations"][-1]["underrun_stall_ms"],
        "la2_max_zero_stall_rtt_ms": sync_2["max_zero_stall_rtt_ms"],
        "la2_underrun_at_420ms_rtt": sync_2["evaluations"][-1]["underrun_stall_ms"],
    }


def _run_e09_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-15 [T3]: Freeze-Omni L1 frozen-LLM state head & VoiceChat parallel tool channel."""
    h_chunks = np.array(
        [
            [1.4, -0.5, -0.8, 0.1],
            [-0.4, 1.8, -0.6, 0.2],
            [-0.7, -0.5, 2.0, 0.3],
        ],
        dtype=np.float64,
    )
    w_l1 = np.array(
        [
            [1.6, -0.4, -0.5, 0.0],
            [-0.4, 1.7, -0.5, 0.0],
            [-0.5, -0.4, 1.8, 0.0],
        ],
        dtype=np.float64,
    )
    b_l1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    l1_res = freeze_omni_l1_gate(h_chunks, w_l1, b_l1)
    vc_res = voicechat_parallel_tool_timeline(tool_exec_ms=1400.0, onhold_phrase_ms=1100.0, tts_first_pkt_ms=180.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Freeze-Omni L1 sidecar gate", f"preds={l1_res['predicted_labels']}, LLM_grad_norm={l1_res['llm_backbone_grad_norm']}"))
            print(format_trace_step(2, "VoiceChat parallel tool channel (Eq. 9-21)", f"serial={vc_res['serial_dead_air_ms']} ms -> parallel={vc_res['parallel_total_dead_air_ms']} ms (-{vc_res['dead_air_reduction_pct']}%)"))
        else:
            print(format_trace_step(1, "Freeze-Omni L1 旁路门控状态头", f"预测状态={l1_res['predicted_labels']}，主干 LLM 梯度范数={l1_res['llm_backbone_grad_norm']}（零干扰）"))
            print(format_trace_step(2, "VoiceChat 并行工具通道减冷场（式 9-21）", f"串行冷场={vc_res['serial_dead_air_ms']} ms -> 并行冷场={vc_res['parallel_total_dead_air_ms']} ms（压减 {vc_res['dead_air_reduction_pct']}%）"))

    return {
        "freeze_omni_predicted_labels": l1_res["predicted_labels"],
        "freeze_omni_llm_grad_norm": l1_res["llm_backbone_grad_norm"],
        "voicechat_serial_dead_air_ms": vc_res["serial_dead_air_ms"],
        "voicechat_parallel_dead_air_ms": vc_res["parallel_total_dead_air_ms"],
        "voicechat_dead_air_reduction_pct": vc_res["dead_air_reduction_pct"],
    }


def _run_e09_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-16 [T3]: Full-Duplex-Bench (FDB v1 / v1.5) metric calculation & Pareto frontier audit."""
    fdb_toy = compute_fdb_metrics(
        pause_takeovers=[0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        bc_takeovers=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        bc_emitted_hist=[0.10, 0.35, 0.35, 0.15, 0.05],
        bc_human_hist=[0.12, 0.38, 0.30, 0.14, 0.06],
        smooth_taken=[1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        smooth_latencies_s=[0.18, 0.22, 0.16, 0.25, 0.19, 0.21, 0.24, 0.17, 0.20],
        interrupt_yielded=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        interrupt_latencies_s=[0.32, 0.41, 0.36, 0.39, 0.35, 0.40, 0.38, 0.34, 0.37, 0.38],
        bc_resumed_v15=[1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    )
    verified_models = [
        {"name": "Moshi-7B", "pause_tor": 0.985, "smooth_lat": 0.265},
        {"name": "Freeze-Omni", "pause_tor": 0.642, "smooth_lat": 0.953},
        {"name": "Gemini-Live-v1", "pause_tor": 0.255, "smooth_lat": 1.301},
        {"name": "PersonaPlex-7B", "pause_tor": 0.584, "smooth_lat": 0.070},
        {"name": "NemotronLabs-VoiceChat-11B", "pause_tor": 0.153, "smooth_lat": 0.448},
    ]
    pareto_names = [
        m["name"]
        for m in verified_models
        if not any(
            (o["pause_tor"] <= m["pause_tor"] and o["smooth_lat"] <= m["smooth_lat"])
            and (o["pause_tor"] < m["pause_tor"] or o["smooth_lat"] < m["smooth_lat"])
            for o in verified_models
        )
    ]
    jsd_id = round(jensen_shannon_divergence([0.2, 0.8], [0.2, 0.8]), 12)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Toy FDB v1/v1.5 metrics", f"pause_tor={fdb_toy['pause_tor']}, bc_jsd={fdb_toy['bc_jsd']}, smooth_lat={fdb_toy['smooth_turn_latency_s']}s, v1.5_resump={fdb_toy['bc_resumption_v15_pct']}%"))
            print(format_trace_step(2, "2D Pareto frontier (Pause TOR vs Smooth Latency)", pareto_names))
        else:
            print(format_trace_step(1, "玩具样本 FDB v1/v1.5 核心指标", f"停顿抢话率={fdb_toy['pause_tor']}，回馈 JSD={fdb_toy['bc_jsd']}，平滑接话延迟={fdb_toy['smooth_turn_latency_s']} s，v1.5 续说率={fdb_toy['bc_resumption_v15_pct']}%"))
            print(format_trace_step(2, "二维帕累托前沿（停顿抢话率 vs 平滑延迟）", pareto_names))

    return {
        "toy_fdb_metrics": fdb_toy,
        "verified_pareto_frontier": pareto_names,
        "jsd_identical_check": jsd_id,
    }


def _run_e09_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-17 [T4]: Continuous-time Markov chain (CTMC) 4-state turn-taking hazard rates."""
    q_mat = np.array(
        [
            [-4.5, 1.5, 3.0, 0.0],
            [1.6, -2.0, 0.0, 0.4],
            [1.4, 0.0, -2.2, 0.8],
            [0.2, 2.8, 2.0, -5.0],
        ],
        dtype=np.float64,
    )
    ctmc = ctmc_turn_hazard_evolution(q_mat, p0=[1.0, 0.0, 0.0, 0.0], horizons_s=(0.10, 0.20, 0.50, 2.00))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Expected holding times 1/(-Q_ii)", ctmc["holding_times_s"], unit="s"))
            print(format_trace_step(2, "Competing risks from silence & overlap", f"P(00->sys)={ctmc['competing_risk_matrix'][0][2]}, P(11->usr)={ctmc['competing_risk_matrix'][3][1]}"))
            print(format_trace_step(3, "p(t) = p(0) exp(tQ) at 0.20s / 0.50s / 2.00s", f"0.20s={ctmc['trajectories']['0.20s']}, 2.00s={ctmc['trajectories']['2.00s']}, ode_err={ctmc['max_kolmogorov_ode_err']:.2e}"))
            print(format_trace_step(4, "100 ms occupancy vs first jump", f"sys only={ctmc['trajectories']['0.10s'][2]}, first exit to sys={ctmc['first_jump_by']['0.10s'][0][2]:.6f}"))
        else:
            print(format_trace_step(1, "四态期望驻留时长 1/(-Q_ii)", ctmc["holding_times_s"], unit="s"))
            print(format_trace_step(2, "静音态与重叠态竞争风险转移概率", f"P(00->系统)={ctmc['competing_risk_matrix'][0][2]}，P(11->用户)={ctmc['competing_risk_matrix'][3][1]}"))
            print(format_trace_step(3, "状态演化 p(t) = p(0) exp(tQ) @ 0.20s / 2.00s", f"0.20s={ctmc['trajectories']['0.20s']}，2.00s={ctmc['trajectories']['2.00s']}（Kolmogorov 误差={ctmc['max_kolmogorov_ode_err']:.2e}）"))
            print(format_trace_step(4, "100 ms 瞬时占据概率对比首次跃迁概率", f"系统独说占据={ctmc['trajectories']['0.10s'][2]}，首次跃迁至系统={ctmc['first_jump_by']['0.10s'][0][2]:.6f}"))

    return {
        "holding_times_s": ctmc["holding_times_s"],
        "sys_only_at_100ms": ctmc["trajectories"]["0.10s"][2],
        "first_jump_silence_to_sys_by_100ms": ctmc["first_jump_by"]["0.10s"][0][2],
        "silence_to_sys_competing_prob": ctmc["competing_risk_matrix"][0][2],
        "overlap_to_usr_bargein_prob": ctmc["competing_risk_matrix"][3][1],
        "p_at_0p20s": ctmc["trajectories"]["0.20s"],
        "p_at_0p50s": ctmc["trajectories"]["0.50s"],
        "p_at_2p00s": ctmc["trajectories"]["2.00s"],
        "max_conservation_err": ctmc["max_conservation_err"],
        "max_kolmogorov_ode_err": ctmc["max_kolmogorov_ode_err"],
    }


def _run_e09_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E11-18 [T4]: VAP 256-state projection marginals & VAD/EOT 4-layer license filter."""
    idx = np.arange(256, dtype=int)
    usr, sys = unpack_vap_states(idx)
    usr_sum, sys_sum = usr.sum(axis=1), sys.sum(axis=1)
    vap_trp = vap_projection_probabilities(1.1 * sys_sum - 1.2 * usr_sum)
    vap_hold = vap_projection_probabilities(1.2 * usr_sum - 1.1 * sys_sum)

    catalog = [
        {"name": "Silero-VAD", "license": "MIT", "osi_clean": True, "vendor_lockin": False},
        {"name": "TEN-VAD", "license": "Apache-2.0+NonCompete", "osi_clean": False, "vendor_lockin": True},
        {"name": "LiveKit-Turn-Detector", "license": "LiveKit-Only", "osi_clean": False, "vendor_lockin": True},
        {"name": "Smart-Turn-v3", "license": "BSD-2-Clause", "osi_clean": True, "vendor_lockin": False},
        {"name": "PersonaPlex-7B", "license": "MIT+NVIDIA-Open-Model", "osi_clean": True, "vendor_lockin": False},
        {"name": "MiniCPM-o-4.5", "license": "Apache-2.0", "osi_clean": True, "vendor_lockin": False},
    ]
    unrestricted = [c["name"] for c in catalog if c["osi_clean"] and not c["vendor_lockin"]]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "VAP 256-state TRP logits (Eq. 9-25)", f"p_shift={vap_trp['p_shift_to_sys']}, p_hold={vap_trp['p_hold_usr']}, sum={vap_trp['prob_conservation']}"))
            print(format_trace_step(2, "VAP 256-state mid-turn hold logits", f"p_shift={vap_hold['p_shift_to_sys']}, p_hold={vap_hold['p_hold_usr']}"))
            print(format_trace_step(3, "Unrestricted commercial duplex stack", unrestricted))
        else:
            print(format_trace_step(1, "VAP 256 态轮次转换点边际概率（式 9-25）", f"换手给系统 p_shift={vap_trp['p_shift_to_sys']}，用户续说 p_hold={vap_trp['p_hold_usr']}（概率和={vap_trp['prob_conservation']}）"))
            print(format_trace_step(2, "VAP 256 态句中续说场景边际概率", f"p_shift={vap_hold['p_shift_to_sys']}，p_hold={vap_hold['p_hold_usr']}"))
            print(format_trace_step(3, "无商用限制全双工开源组件清单", unrestricted))

    return {
        "vap_user_last_three": pack_vap_state([0, 1, 1, 1], [0]*4),
        "vap_system_last_three": pack_vap_state([0]*4, [0, 1, 1, 1]),
        "vap_system_all": pack_vap_state([0]*4, [1]*4),
        "vap_trp_p_shift": vap_trp["p_shift_to_sys"],
        "vap_trp_p_hold": vap_trp["p_hold_usr"],
        "vap_hold_p_shift": vap_hold["p_shift_to_sys"],
        "vap_hold_p_hold": vap_hold["p_hold_usr"],
        "vap_prob_conservation": vap_trp["prob_conservation"],
        "unrestricted_commercial_stack": unrestricted,
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (18 Chapter 11 exercises, aligned with §11.5.3)
# ---------------------------------------------------------------------------

_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E09-01",
        aliases=("E11-01",),
        tier=1,
        title_zh="第 9 章 · 全双工对话、轮次预测与自然打断",
        title_en="Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption",
        equations=("Eq. 9-1", "Eq. 9-2"),
        epistemic="mechanistic_toy",
        section="§9.1.1",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将 articulatory_init_ms 设为 50 ms，观察必须提前构思时长增至 450 ms。",
        try_it_en="Set articulatory_init_ms=50 ms and see required anticipatory lead rise to 450 ms.",
        fn=_run_e09_01,
    ),
    ExerciseSpec(
        id="E09-02",
        aliases=("E11-02",),
        tier=1,
        title_zh="声学 VAD 施密特迟滞与尾挂延迟税的刚性权衡",
        title_en="Acoustic VAD Schmitt Hysteresis and the Hangover Latency Tax",
        equations=("Eq. 9-6",),
        epistemic="exact",
        section="§9.2.1",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="调节迟滞门限 thresh_high / thresh_low 与帧移 hop_ms（默认 0.65 / 0.35 / 20.0 ms），对比 hangover=1/5/13 帧的误切与延迟税权衡。",
        try_it_en="Sweep Schmitt thresholds thresh_high / thresh_low and hop_ms (defaults 0.65 / 0.35 / 20.0 ms) to feel the acoustic-only VAD tradeoff.",
        fn=_run_e09_02,
    ),
    ExerciseSpec(
        id="E09-03",
        aliases=("E11-03",),
        tier=2,
        title_zh="固定声学静音计时对比语义/韵律自适应 EOT",
        title_en="Fixed Acoustic Silence Timer vs. Adaptive Semantic/Prosodic EOT",
        equations=("Eq. 9-7",),
        epistemic="mechanistic_toy",
        section="§9.2.2",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="改变幂指数 gamma（0.5 vs 1.5 vs 3.0），观察中等置信度停顿的忍耐曲线形状。",
        try_it_en="Sweep gamma (0.5 vs 1.5 vs 3.0) to reshape timeout patience on mid-confidence pauses.",
        fn=_run_e09_03,
    ),
    ExerciseSpec(
        id="E09-04",
        aliases=("E11-04",),
        tier=1,
        title_zh="Deepgram Flux 投机预生成收益与取消算力账本",
        title_en="Deepgram Flux Speculative Pre-Computation and Cancel Ledger",
        equations=("§9.2.2",),
        epistemic="exact",
        section="§9.2.2",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="把 p_hit 调低至 0.40，测算节省延迟与浪费 LLM 预填算力的盈亏平衡点。",
        try_it_en="Lower p_hit to 0.40 and inspect the latency-saved vs wasted-compute ratio.",
        fn=_run_e09_04,
    ),
    ExerciseSpec(
        id="E09-05",
        aliases=("E11-05",),
        tier=2,
        title_zh="Lu 等人五态全双工 FSM 对比朴素二态 VAD 轨迹",
        title_en="Lu et al. Five-State Full-Duplex FSM vs. Naive Binary VAD",
        equations=("Eq. 9-3", "Eq. 9-4"),
        epistemic="exact",
        section="§9.1.3",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="调节门限 vad_thresh / eot_thresh / int_thresh 并配合 --trace 查看逐帧双轨状态表，对比犹豫停顿与回馈词分支。",
        try_it_en="Tune vad_thresh, eot_thresh, and int_thresh with --trace to inspect the tick-by-tick state table across hesitation and backchannel.",
        fn=_run_e09_05,
    ),
    ExerciseSpec(
        id="E09-06",
        aliases=("E11-06",),
        tier=2,
        title_zh="系统播报期四类重叠声学事件的联合判别",
        title_en="Four-Class Acoustic-Semantic Overlap Discrimination",
        equations=("Eq. 9-5",),
        epistemic="exact",
        section="§9.1.3",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="调节回馈词词法先验 bc_lexical_prior 与打断时长 barge_duration_ms（默认 0.92 / 520.0 ms），观察得分如何越过 0.55 升级为真正打断。",
        try_it_en="Sweep bc_lexical_prior and barge_duration_ms (defaults 0.92 / 520.0 ms) to watch overlap scores cross 0.55 into true barge-in.",
        fn=_run_e09_06,
    ),
    ExerciseSpec(
        id="E09-07",
        aliases=("E11-07",),
        tier=3,
        title_zh="扬声器回声自打断环路与 NLMS AEC 救场",
        title_en="Speaker-Echo Self-Interruption Loop and NLMS AEC Rescue",
        equations=("§9.2.3", "Eq. 10-12"),
        epistemic="mechanistic_toy",
        section="§9.2.3",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="将 dtd_enable 设为 False，观察双讲期间滤波器权重发散导致 ERLE 崩塌。",
        try_it_en="Disable dtd_enable to watch NLMS weights diverge during user double-talk.",
        fn=_run_e09_07,
    ),
    ExerciseSpec(
        id="E09-08",
        aliases=("E11-08",),
        tier=2,
        title_zh="快于实时合成的幻影上下文陷阱与实播截断回滚",
        title_en="Faster-Than-Real-Time Phantom Context and Heard-Prefix Rollback",
        equations=("§9.2.3", "Eq. 10-10"),
        epistemic="exact",
        section="§9.2.3",
        kernel="ch11/core/vad_eot_hangover.py",
        try_it_zh="将打断时刻 bargein_ms 提前到 1000 ms，查看拦截了多少未播航班信息。",
        try_it_en="Move bargein_ms earlier to 1000 ms and check how many unplayed words are truncated.",
        fn=_run_e09_08,
    ),
    ExerciseSpec(
        id="E09-09",
        aliases=("E11-09",),
        tier=1,
        title_zh="L0 ～ L3 全双工架构的端到端延迟地板账本",
        title_en="L0–L3 Full-Duplex Architectural Latency-Floor Ledger",
        equations=("§9.1.2", "Eq. 9-14"),
        epistemic="exact",
        section="§9.1.2",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将 Moshi 声学偏移 Delta_a 从 1 增至 2，重新核算与 L0 级联的加速比。",
        try_it_en="Increase Moshi acoustic_delay_steps to 2 and recompute the speedup vs L0.",
        fn=_run_e09_09,
    ),
    ExerciseSpec(
        id="E09-10",
        aliases=("E11-10",),
        tier=3,
        title_zh="Moshi 12.5 Hz 双流 RQ-Transformer 偏移延迟与链式分解",
        title_en="Moshi 12.5 Hz RQ-Transformer Acoustic Delay and Chain-Rule Check",
        equations=("Eq. 9-11", "Eq. 9-12", "Eq. 9-13", "Eq. 9-14"),
        epistemic="exact",
        section="§9.3.1",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="核对 17 条并行流（1 内心独白 + 8 系统 + 8 用户）与 1.1 kbps 单流码率。",
        try_it_en="Verify 17 parallel streams (1 text + 8 sys + 8 usr) and 1.1 kbps per-stream bitrate.",
        fn=_run_e09_10,
    ),
    ExerciseSpec(
        id="E09-11",
        aliases=("E11-11",),
        tier=4,
        title_zh="PersonaPlex 永久 KV 钉住对比 FIFO 滑窗淘汰",
        title_en="PersonaPlex Permanent KV Pinning vs. FIFO Sliding Eviction",
        equations=("Eq. 9-15", "Eq. 9-16", "Eq. 9-17"),
        epistemic="mechanistic_toy",
        section="§9.3.3",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将 total_steps 增至 500，验证钉住音色锚点在第 500 步仍不坍塌。",
        try_it_en="Extend total_steps to 500 and verify pinned prompt mass stays stable past t >> W.",
        fn=_run_e09_11,
    ),
    ExerciseSpec(
        id="E09-12",
        aliases=("E11-12",),
        tier=4,
        title_zh="PersonaPlex 440 Hz 纯正弦用户哨兵的频谱分离度",
        title_en="PersonaPlex 440 Hz Pure-Sine Sentinel Spectral Separation",
        equations=("Eq. 9-18",),
        epistemic="exact",
        section="§9.3.3",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="运行 generate_ch11_audio.py --guide 盲听 ch11_10 左声道 0.0-1.5 s 440 Hz 哨兵。",
        try_it_en="Listen to ch11_10 left channel (0.0-1.5 s) via generate_ch11_audio.py --guide.",
        fn=_run_e09_12,
    ),
    ExerciseSpec(
        id="E09-13",
        aliases=("E11-13",),
        tier=3,
        title_zh="MiniCPM-o 4.5 Omni-Flow 1 Hz 主动 TDM token 与 KV 账本",
        title_en="MiniCPM-o 4.5 Omni-Flow 1 Hz Proactive TDM Token and KV Budget",
        equations=("Eq. 9-19",),
        epistemic="exact",
        section="§9.3.4",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将 speak_decisions 设为全 1（满载播报），计算每分钟 KV 增长峰值。",
        try_it_en="Set speak_decisions all to 1 to measure peak 1-minute KV growth under continuous speech.",
        fn=_run_e09_13,
    ),
    ExerciseSpec(
        id="E09-14",
        aliases=("E11-14",),
        tier=3,
        title_zh="SyncLLM 同步分块前瞻与广域网 RTT 无卡顿吸收界",
        title_en="SyncLLM Synchronous Chunk Lookahead and WAN RTT Bound",
        equations=("Eq. 9-20",),
        epistemic="exact",
        section="§9.3.5",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将 chunk_ms 减半至 100 ms，观察无卡顿 RTT 上界如何同步收紧。",
        try_it_en="Halve chunk_ms to 100 ms and observe how max zero-stall RTT tightens.",
        fn=_run_e09_14,
    ),
    ExerciseSpec(
        id="E09-15",
        aliases=("E11-15",),
        tier=3,
        title_zh="Freeze-Omni L1 零主干梯度状态头与 VoiceChat 并行工具减冷场",
        title_en="Freeze-Omni L1 Sidecar Isolation and VoiceChat Parallel Tool Channel",
        equations=("Eq. 9-21",),
        epistemic="exact",
        section="§9.3.5",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="增大 onhold_phrase_ms 覆盖整个 1400 ms 工具耗时，观察冷场压到仅剩 TTFP。",
        try_it_en="Extend onhold_phrase_ms to 1400 ms to compress dead air down to TTS first packet.",
        fn=_run_e09_15,
    ),
    ExerciseSpec(
        id="E09-16",
        aliases=("E11-16",),
        tier=3,
        title_zh="Full-Duplex-Bench 指标核算与旗舰模型帕累托前沿审计",
        title_en="Full-Duplex-Bench Metric Calculation and Pareto Frontier Audit",
        equations=("§9.5.1",),
        epistemic="exact",
        section="§9.5.1",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="向 verified_models 加入自研假设点，检验其是否推进帕累托前沿。",
        try_it_en="Add a hypothetical model point to verified_models and test Pareto dominance.",
        fn=_run_e09_16,
    ),
    ExerciseSpec(
        id="E09-17",
        aliases=("E11-17",),
        tier=4,
        title_zh="四态连续时间马尔可夫链（CTMC）轮次风险率演化",
        title_en="Four-State CTMC Turn-Taking Hazard Evolution",
        equations=("Eq. 9-22", "Eq. 9-23", "Eq. 9-24"),
        epistemic="exact",
        section="§9.4",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="将静音到系统的抢话率 Q[0,2] 从 3.0 降到 1.0，观察 0.20 s 抢话概率下降。",
        try_it_en="Lower Q[0,2] from 3.0 to 1.0 and watch 0.20 s system takeover probability drop.",
        fn=_run_e09_17,
    ),
    ExerciseSpec(
        id="E09-18",
        aliases=("E11-18",),
        tier=4,
        title_zh="VAP 256 态投影边际守恒与全双工商用许可合规筛查",
        title_en="VAP 256-State Marginal Conservation and License Compliance Filter",
        equations=("Eq. 9-25", "§9.5.2"),
        epistemic="exact",
        section="§9.4 & §9.5.2",
        kernel="ch11/core/duplex_state_machine.py",
        try_it_zh="传入全零 256 维 logits，验证对称状态下 p_shift == p_hold。",
        try_it_en="Pass all-zero 256 logits to verify exact symmetry p_shift == p_hold.",
        fn=_run_e09_18,
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch11",
        title_zh="第 9 章 · 全双工对话、轮次预测与自然打断",
        title_en="Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E11-01..E11-18 deterministically on CPU (<= 0.5 s) and return verified summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to codes.chapters.ch00.cli_runner."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
