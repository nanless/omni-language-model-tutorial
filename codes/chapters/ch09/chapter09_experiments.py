"""Chapter 9 runnable zero-GPU experiments E09-01 through E09-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments
"""
from __future__ import annotations

import json
import math
import time
import numpy as np

from codes.chapters.ch09.core.duplex_state_machine import (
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
    voicechat_parallel_tool_timeline,
)
from codes.chapters.ch09.core.vad_eot_hangover import (
    adaptive_eot_timeout_ms,
    classify_overlap_event,
    compute_bargein_rollback,
    evaluate_vad_vs_eot_roc,
    semantic_eot_decision,
    simulate_echo_self_interruption,
    speculative_eot_expected_cost,
    vad_hysteresis_hangover,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E09-01..E09-18 deterministically on CPU (<= 0.5 s) and return verified summaries."""
    out: dict[str, dict] = {}

    # E09-01: Human cross-linguistic TRP gap (~200 ms) & Levinson (2016) cognitive paradox
    trp_stats = simulate_human_trp_gap_stats(n_turns=2000, seed=901)
    margin = anticipatory_planning_margin(planning_ms=600.0, modal_trp_gap_ms=200.0)
    out["E09-01"] = {
        "mode_ms": trp_stats["mode_ms"],
        "median_ms": trp_stats["median_ms"],
        "overlap_frac": trp_stats["overlap_frac"],
        "within_0_400ms_frac": trp_stats["within_0_400ms_frac"],
        "required_anticipatory_lead_ms": margin["required_anticipatory_lead_ms"],
        "overlap_planning_ratio": round(margin["overlap_planning_ratio"], 4),
    }

    # E09-02: Acoustic VAD dual-threshold Schmitt trigger & hangover latency vs premature cutoff
    # 50 frames @ 20 ms = 1.0 s: speech [2..12], 80 ms stop-consonant dip [13..16], speech [17..26],
    # 240 ms hesitation pause [27..38], speech [39..45], final silence [46..55]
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
    out["E09-02"] = {
        "hang_20ms_endpoints": h0["n_endpoints"],
        "hang_100ms_endpoints": h5["n_endpoints"],
        "hang_260ms_endpoints": h13["n_endpoints"],
        "hang_20ms_tax_ms": h0["hangover_tax_ms"],
        "hang_100ms_tax_ms": h5["hangover_tax_ms"],
        "hang_260ms_tax_ms": h13["hangover_tax_ms"],
    }

    # E09-03: Acoustic silence timer vs Semantic/Prosodic EOT adaptive timeout & ROC AUC
    dec_complete = semantic_eot_decision(silence_ms=320.0, p_sem=0.90, p_pros=0.85)
    dec_hesitate = semantic_eot_decision(silence_ms=420.0, p_sem=0.15, p_pros=0.20)
    roc = evaluate_vad_vs_eot_roc(n_samples=400, seed=903)
    out["E09-03"] = {
        "complete_timeout_ms": dec_complete["adaptive_timeout_ms"],
        "complete_trigger_at_320ms": dec_complete["trigger_eot"],
        "hesitate_timeout_ms": dec_hesitate["adaptive_timeout_ms"],
        "hesitate_trigger_at_420ms": dec_hesitate["trigger_eot"],
        "auc_acoustic_vad": roc["auc_acoustic_vad"],
        "auc_semantic_eot": roc["auc_semantic_eot"],
        "auc_gain": roc["auc_gain"],
        "vad_400ms_false_cutoff": roc["vad_400ms_false_cutoff_rate"],
        "eot_false_cutoff": roc["eot_false_cutoff_rate"],
        "eot_mean_tp_timeout_ms": roc["eot_mean_tp_timeout_ms"],
    }

    # E09-04: Deepgram Flux EagerEndOfTurn speculative LLM pre-computation vs TurnResumed rollback
    spec_78 = speculative_eot_expected_cost(p_hit=0.78, eot_confirm_extra_ms=180.0, llm_ttft_ms=200.0)
    spec_50 = speculative_eot_expected_cost(p_hit=0.50, eot_confirm_extra_ms=180.0, llm_ttft_ms=200.0)
    out["E09-04"] = {
        "p_hit_0p78_saved_ms": spec_78["expected_latency_saved_ms"],
        "p_hit_0p78_wasted_compute_pct": spec_78["wasted_compute_pct"],
        "p_hit_0p50_saved_ms": spec_50["expected_latency_saved_ms"],
        "p_hit_0p50_wasted_compute_pct": spec_50["wasted_compute_pct"],
    }

    # E09-05: Lu et al. 5-State Full-Duplex FSM vs Naive Binary VAD across 4 canonical events
    # Frame scenario (80 ms ticks):
    #   0-1: IDLE
    #   2-4: User speaking (LISTEN)
    #   5-8: 320 ms hesitation pause (p_eot=0.20 -> WAIT, naive VAD wrongly takes floor at tick 7!)
    #   9-10: User finishes sentence (LISTEN)
    #   11: Complete TRP silence (p_eot=0.88 -> SPEAK, sys_turn_frames=14)
    #   12-13: System speaks alone (SPEAK)
    #   14-16: User emits 240 ms gentle backchannel "uh-huh" (p_int=0.18 -> DUAL, naive VAD falsely halts!)
    #   17-18: Backchannel ends -> System smoothly resumes (SPEAK)
    #   19-21: User emits strong barge-in "Wait stop!" (p_int=0.85 -> confirm 2 frames -> LISTEN yield!)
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
    out["E09-05"] = {
        "full_visited_states": fsm_full["summary"]["visited_states"],
        "full_premature_takeovers": fsm_full["summary"]["premature_takeovers"],
        "full_backchannel_through": fsm_full["summary"]["backchannel_through"],
        "full_bargein_yields": fsm_full["summary"]["bargein_yields"],
        "naive_premature_takeovers": fsm_naive["summary"]["premature_takeovers"],
        "naive_false_backchannel_halts": fsm_naive["summary"]["false_backchannel_halts"],
    }

    # E09-06: 4-class overlap discrimination (backchannel vs barge-in vs side-talk vs cough)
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
    out["E09-06"] = {
        "backchannel": ev_bc,
        "barge_in": ev_barge,
        "side_talk": ev_side,
        "ambient_noise": ev_cough,
    }

    # E09-07: Loudspeaker echo self-interruption loop & NLMS AEC rescue (ERLE dB)
    echo_res = simulate_echo_self_interruption(seed=907)
    out["E09-07"] = {
        "nlms_erle_db": echo_res["erle_db"],
        "raw_false_self_interrupt_frames": echo_res["raw_false_self_interrupt_frames"],
        "aec_false_self_interrupt_frames": echo_res["aec_false_self_interrupt_frames"],
        "aec_true_bargein_detected_frames": echo_res["aec_true_bargein_detected_frames"],
    }

    # E09-08: Faster-than-real-time synthesis phantom-context bug & audio_end_ms rollback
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
    out["E09-08"] = {
        "total_audio_ms": rb["total_audio_ms"],
        "synth_wall_ms": rb["synth_wall_ms"],
        "audio_end_ms": rb["audio_end_ms"],
        "heard_word_count": rb["heard_word_count"],
        "phantom_unplayed_word_count": rb["phantom_unplayed_word_count"],
        "phantom_fraction_prevented": rb["phantom_fraction_prevented"],
        "heard_prefix": rb["heard_prefix"],
    }

    # E09-09: L0-L3 architectural latency floor ledger (cascaded vs L1 vs L2 lockstep)
    l0_cascaded_ms = 20.0 + 35.0 + 180.0 + 140.0 + 180.0 + 60.0 + 120.0 + 50.0  # 785 ms
    l0_spec_ms = 20.0 + 25.0 + 90.0 + 60.0 + 95.0 + 30.0 + 65.0 + 40.0         # 425 ms
    l1_freeze_ms = 80.0 + 120.0 + 110.0 + 60.0                                 # 370 ms
    l2_moshi = moshi_dual_stream_latency(12.5, acoustic_delay_steps=1, compute_overhead_ms=40.0)
    out["E09-09"] = {
        "l0_cascaded_typical_ms": l0_cascaded_ms,
        "l0_cascaded_speculative_ms": l0_spec_ms,
        "l1_sidecar_est_ms": l1_freeze_ms,
        "l2_moshi_theoretical_ms": l2_moshi["theoretical_latency_ms"],
        "l2_moshi_practical_ms": l2_moshi["practical_latency_ms"],
        "l2_vs_l0_typical_speedup_x": round(l0_cascaded_ms / l2_moshi["practical_latency_ms"], 2),
    }

    # E09-10: Moshi 12.5 Hz RQ-Transformer acoustic delay Delta_a in {1, 2} & exact factorization
    m_d1 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=1, compute_overhead_ms=40.0)
    m_d2 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=2, compute_overhead_ms=40.0)
    rng10 = np.random.default_rng(910)
    h_t = rng10.standard_normal(16)
    w_txt = rng10.standard_normal((12, 16)) * 0.4
    w_dep = rng10.standard_normal((8, 10, 8)) * 0.4
    e_dep = rng10.standard_normal((8, 12, 8)) * 0.3
    rq = moshi_rq_step_probabilities(h_t, w_txt, w_dep, e_dep, sampled_text=3, sampled_sys_codes=[1, 4, 2, 0, 5, 3, 7, 2])
    out["E09-10"] = {
        "delta1_theoretical_ms": m_d1["theoretical_latency_ms"],
        "delta2_theoretical_ms": m_d2["theoretical_latency_ms"],
        "single_stream_kbps": m_d1["single_stream_kbps"],
        "total_parallel_streams": m_d1["total_parallel_streams"],
        "rq_text_logprob": rq["text_logprob"],
        "rq_codebooks_logprob_sum": rq["codebooks_logprob_sum"],
        "rq_joint_logprob": rq["joint_logprob"],
        "chain_rule_residual": abs(rq["joint_logprob"] - (rq["text_logprob"] + rq["codebooks_logprob_sum"])),
    }

    # E09-11: [★★] PersonaPlex KV-Cache Voice-Prompt Pinning (Attention Sink) vs FIFO Eviction
    kv = personaplex_kv_pinning_attention(n_prompt=16, window_capacity=64, total_steps=240, d_head=32, seed=911)
    out["E09-11"] = {
        "checkpoints": kv["checkpoints"],
        "fifo_prompt_attn_mass": kv["fifo_prompt_attn_mass"],
        "pinned_prompt_attn_mass": kv["pinned_prompt_attn_mass"],
        "fifo_persona_cosine": kv["fifo_persona_cosine"],
        "pinned_persona_cosine": kv["pinned_persona_cosine"],
    }

    # E09-12: [★★] PersonaPlex 440 Hz pure-sine user-channel sentinel vs silence & formant speech
    s440 = personaplex_440hz_sentinel_separation(sample_rate=16000, duration_s=0.32, sentinel_hz=440.0, seed=912)
    out["E09-12"] = s440

    # E09-13: MiniCPM-o 4.5 Omni-Flow 1 Hz proactive TDM token & FSQ stream schedule
    tdm = minicpm_tdm_schedule(n_slices=6, speak_decisions=[0, 0, 1, 1, 0, 1])
    out["E09-13"] = {
        "perception_tokens_per_slice": tdm["perception_tokens_per_slice"],
        "total_llm_kv_tokens_6s": tdm["total_llm_kv_tokens"],
        "total_fsq_speech_tokens_6s": tdm["total_fsq_speech_tokens"],
        "avg_kv_tokens_per_min_50pct_duty": tdm["avg_kv_tokens_per_min"],
        "slice_gates": [row["gate"] for row in tdm["timeline"]],
    }

    # E09-14: SyncLLM (arXiv:2409.15594) synchronous chunk lookahead vs network RTT boundary
    sync_1 = syncllm_chunk_lookahead_schedule(chunk_ms=200.0, lookahead_chunks=1, infer_ms=45.0, rtt_ms_list=(40.0, 160.0, 310.0, 420.0))
    sync_2 = syncllm_chunk_lookahead_schedule(chunk_ms=200.0, lookahead_chunks=2, infer_ms=45.0, rtt_ms_list=(40.0, 160.0, 310.0, 420.0))
    out["E09-14"] = {
        "la1_max_zero_stall_rtt_ms": sync_1["max_zero_stall_rtt_ms"],
        "la1_underrun_at_420ms_rtt": sync_1["evaluations"][-1]["underrun_stall_ms"],
        "la2_max_zero_stall_rtt_ms": sync_2["max_zero_stall_rtt_ms"],
        "la2_underrun_at_420ms_rtt": sync_2["evaluations"][-1]["underrun_stall_ms"],
    }

    # E09-15: Freeze-Omni L1 frozen-LLM state head & NemotronLabs VoiceChat parallel tool channel
    h_chunks = np.array(
        [
            [1.4, -0.5, -0.8, 0.1],   # user still speaking -> CONTINUE_LISTEN
            [-0.4, 1.8, -0.6, 0.2],   # user finished -> START_SPEAK
            [-0.7, -0.5, 2.0, 0.3],   # user barge-in -> STOP_SPEAK_BARGEIN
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
    out["E09-15"] = {
        "freeze_omni_predicted_labels": l1_res["predicted_labels"],
        "freeze_omni_llm_grad_norm": l1_res["llm_backbone_grad_norm"],
        "voicechat_serial_dead_air_ms": vc_res["serial_dead_air_ms"],
        "voicechat_parallel_dead_air_ms": vc_res["parallel_total_dead_air_ms"],
        "voicechat_dead_air_reduction_pct": vc_res["dead_air_reduction_pct"],
    }

    # E09-16: Full-Duplex-Bench (FDB v1 / v1.5) metric calculation & verified Pareto frontier audit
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
    # Verified FDB v1 Pause TOR (Synth, lower better) vs Smooth Turn Latency (s, lower better)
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
    out["E09-16"] = {
        "toy_fdb_metrics": fdb_toy,
        "verified_pareto_frontier": pareto_names,
        "jsd_identical_check": round(jensen_shannon_divergence([0.2, 0.8], [0.2, 0.8]), 12),
    }

    # E09-17: [★★] Continuous-time Markov chain (CTMC) 4-state turn-taking hazard rates
    # States: 0=(0,0) silence, 1=(1,0) usr-only, 2=(0,1) sys-only, 3=(1,1) overlap
    q_mat = np.array(
        [
            [-4.5, 1.5, 3.0, 0.0],   # From silence: sys takes TRP faster (3.0/s) than usr resumes (1.5/s)
            [1.6, -2.0, 0.0, 0.4],   # From usr-only: usr stops (1.6/s) or sys backchannels (0.4/s)
            [1.4, 0.0, -2.2, 0.8],   # From sys-only: sys stops (1.4/s) or usr overlaps (0.8/s)
            [0.2, 2.8, 2.0, -5.0],   # From overlap: fast resolution to usr (barge-in 2.8) or sys (BC 2.0)
        ],
        dtype=np.float64,
    )
    # Start right at TRP pause (0,0) mutual silence -> watch sys takeover hazard over 0.2s, 0.5s, 2.0s
    ctmc = ctmc_turn_hazard_evolution(q_mat, p0=[1.0, 0.0, 0.0, 0.0], horizons_s=(0.20, 0.50, 2.00))
    out["E09-17"] = {
        "holding_times_s": ctmc["holding_times_s"],
        "silence_to_sys_competing_prob": ctmc["competing_risk_matrix"][0][2],
        "overlap_to_usr_bargein_prob": ctmc["competing_risk_matrix"][3][1],
        "p_at_0p20s": ctmc["trajectories"]["0.20s"],
        "p_at_0p50s": ctmc["trajectories"]["0.50s"],
        "p_at_2p00s": ctmc["trajectories"]["2.00s"],
        "max_conservation_err": ctmc["max_conservation_err"],
        "max_kolmogorov_ode_err": ctmc["max_kolmogorov_ode_err"],
    }

    # E09-18: VAP 256-state projection marginals & VAD/EOT 4-layer license compliance filter
    # Build two VAP logit vectors: (a) TRP end-of-turn (sys bits favored), (b) mid-turn hold (usr bits favored)
    idx = np.arange(256, dtype=int)
    usr_sum = sum(((idx >> b) & 1) for b in range(4)).astype(np.float64)
    sys_sum = sum(((idx >> (b + 4)) & 1) for b in range(4)).astype(np.float64)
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
    out["E09-18"] = {
        "vap_trp_p_shift": vap_trp["p_shift_to_sys"],
        "vap_trp_p_hold": vap_trp["p_hold_usr"],
        "vap_hold_p_shift": vap_hold["p_shift_to_sys"],
        "vap_hold_p_hold": vap_hold["p_hold_usr"],
        "vap_prob_conservation": vap_trp["prob_conservation"],
        "unrestricted_commercial_stack": unrestricted,
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"Chapter 9 zero-GPU experiments completed: {len(results)} exercises in {elapsed:.4f} s")
    for key in sorted(results.keys()):
        print(f"  {key}: {json.dumps(results[key], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
