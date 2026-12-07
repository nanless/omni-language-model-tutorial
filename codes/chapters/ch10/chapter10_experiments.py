"""Chapter 10 runnable zero-GPU experiments E10-01 through E10-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments
"""
from __future__ import annotations

import math
import time
import numpy as np

from codes.chapters.ch10.core.latency_simulator import (
    StageSpec,
    analytic_stage_sum_moments,
    apply_fft_bandpass,
    cascaded_cost_per_min,
    clause_chunker_latency_benefit,
    fricative_band_energy_ratio,
    hbm_bandwidth_concurrency_ceiling,
    mulaw_encode_decode,
    nlms_aec_convergence_sim,
    preemptive_generation_savings,
    s2s_quadratic_billing,
    self_host_breakeven_minutes,
    self_host_gpu_unit_cost,
    simulate_aec_echo_bleed,
    simulate_packet_loss_plc,
    simulate_v2v_latency,
    simulate_webrtc_vs_tcp_hol,
    sqnr_db,
    uniform_8bit_quantize,
)
from codes.chapters.ch10.core.turn_rollback_memory import (
    GanderTaskLedger,
    NonBlockingToolScheduler,
    PlaybackSyncTracker,
    SpeculativeMemoryPrefetcher,
    WordTimestamp,
    analyze_dual_channel_stereo,
    evaluate_backchannel_bargein_confusion,
    evaluate_qa_pyramid_coverage,
    simulate_memory_budget,
)


def _make_speech_probe(n_samples: int = 16000, sample_rate: int = 16000, seed: int = 1005) -> np.ndarray:
    """Fast deterministic 1.0 s speech probe with voiced harmonics and 4.5-6.6 kHz fricatives."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)
    f0 = 132.0 + 16.0 * np.sin(2.0 * np.pi * 1.4 * t)
    ph = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    for h in range(1, 18):
        fh = h * f0
        env = 1.0 / (1.0 + ((fh - 720.0) / 110.0) ** 2) + 1.0 / (1.0 + ((fh - 1950.0) / 160.0) ** 2)
        sig += (env / (h ** 0.78)) * np.sin(h * ph)
    sig *= np.sin(np.pi * np.linspace(0.0, 1.0, n_samples)) ** 0.5
    # Inject crisp voiceless fricative bursts at [0.05..0.18] s and [0.52..0.65] s
    for s_start, s_end in ((0.05, 0.18), (0.52, 0.65)):
        i0, i1 = int(s_start * sample_rate), int(s_end * sample_rate)
        w = rng.standard_normal(i1 - i0)
        fric = apply_fft_bandpass(w, sample_rate, 4500.0, 6600.0, transition_hz=250.0)
        fric /= (float(np.sqrt(np.mean(fric ** 2))) + 1e-12)
        sig[i0:i1] += 0.45 * fric * np.sin(np.pi * np.linspace(0.0, 1.0, i1 - i0))
    return 0.72 * sig / (float(np.max(np.abs(sig))) + 1e-12)


def run_all_experiments() -> dict[str, dict]:
    """Execute E10-01..E10-18 deterministically on CPU (<= 0.5 s)."""
    out: dict[str, dict] = {}

    # E10-01: Three Voice Agent paradigm budgets (Typical Cascade vs Optimized Cascade vs Native S2S)
    cascade_typical = [
        StageSpec("capture_aec_frame", 20.0, 10.0, 0.25),
        StageSpec("uplink_webrtc", 20.0, 20.0, 0.30),
        StageSpec("vad_semantic_eot", 90.0, 70.0, 0.35),
        StageSpec("asr_finalize", 60.0, 75.0, 0.35),
        StageSpec("llm_ttft", 90.0, 100.0, 0.40),
        StageSpec("clause_chunker", 25.0, 30.0, 0.30),
        StageSpec("tts_ttfb", 60.0, 60.0, 0.35),
        StageSpec("downlink_jitter_render", 30.0, 25.0, 0.30),
    ]
    cascade_opt = [
        StageSpec("capture_aec_frame", 15.0, 5.0, 0.20),
        StageSpec("uplink_webrtc", 15.0, 10.0, 0.25),
        StageSpec("vad_csr_integrated", 50.0, 40.0, 0.30),
        StageSpec("llm_ttft_speculative", 50.0, 45.0, 0.35),
        StageSpec("clause_chunker_fast", 15.0, 15.0, 0.25),
        StageSpec("tts_ttfb_stream", 40.0, 30.0, 0.30),
        StageSpec("downlink_jitter_render", 25.0, 15.0, 0.25),
    ]
    native_s2s = [
        StageSpec("capture_uplink", 30.0, 15.0, 0.25),
        StageSpec("native_endpointer", 30.0, 30.0, 0.30),
        StageSpec("native_s2s_ttfa", 90.0, 60.0, 0.32),
        StageSpec("downlink_render", 25.0, 15.0, 0.25),
    ]
    m_typ = analytic_stage_sum_moments(cascade_typical)
    m_opt = analytic_stage_sum_moments(cascade_opt)
    m_s2s = analytic_stage_sum_moments(native_s2s)
    out["E10-01"] = {
        "cascade_typical_sum_p50_ms": round(m_typ["sum_stage_medians_ms"], 1),
        "cascade_opt_sum_p50_ms": round(m_opt["sum_stage_medians_ms"], 1),
        "native_s2s_sum_p50_ms": round(m_s2s["sum_stage_medians_ms"], 1),
        "s2s_vs_typical_reduction_pct": round(
            100.0 * (1.0 - m_s2s["sum_stage_medians_ms"] / m_typ["sum_stage_medians_ms"]), 2
        ),
    }

    # E10-02: V2V Critical-Path Monte Carlo & Percentile Tail Amplification
    sim_typ = simulate_v2v_latency(cascade_typical, n_trials=6000, seed=1002)
    sim_opt = simulate_v2v_latency(cascade_opt, n_trials=6000, seed=1002)
    sim_s2s = simulate_v2v_latency(native_s2s, n_trials=6000, seed=1002)
    out["E10-02"] = {
        "cascade_p50_ms": round(float(sim_typ["p50_ms"]), 1),
        "cascade_p95_ms": round(float(sim_typ["p95_ms"]), 1),
        "cascade_p99_ms": round(float(sim_typ["p99_ms"]), 1),
        "cascade_analytic_mean_ms": round(float(sim_typ["analytic_mean_ms"]), 1),
        "cascade_sim_mean_ms": round(float(sim_typ["mean_ms"]), 1),
        "cascade_p95_over_sum_p50": round(float(sim_typ["tail_ratio_p95_over_sum_p50"]), 3),
        "opt_p95_ms": round(float(sim_opt["p95_ms"]), 1),
        "s2s_p50_ms": round(float(sim_s2s["p50_ms"]), 1),
        "s2s_p95_ms": round(float(sim_s2s["p95_ms"]), 1),
        "s2s_sla_500ms_pct": round(100.0 * float(sim_s2s["sla_500ms_pass_rate"]), 2),
        "cascade_sla_800ms_pct": round(100.0 * float(sim_typ["sla_800ms_pass_rate"]), 2),
    }

    # E10-03: Preemptive Generation (EagerEndOfTurn) & First-Clause Streaming Chunker
    pg_10 = preemptive_generation_savings(680.0, llm_ttft_ms=190.0, eager_lead_ms=160.0, false_resume_prob=0.10)
    pg_25 = preemptive_generation_savings(680.0, llm_ttft_ms=190.0, eager_lead_ms=160.0, false_resume_prob=0.25)
    cc = clause_chunker_latency_benefit(
        words_per_sec_llm=35.0, first_clause_words=4, full_sentence_words=14, tts_ttfb_ms=100.0
    )
    out["E10-03"] = {
        "eager_saved_p10_ms": round(pg_10["expected_saved_ms"], 1),
        "eager_compute_mult_p10": round(pg_10["compute_multiplier"], 4),
        "eager_saved_p25_ms": round(pg_25["expected_saved_ms"], 1),
        "eager_compute_mult_p25": round(pg_25["compute_multiplier"], 4),
        "clause_ttfa_ms": round(cc["ttfa_clause_ms"], 1),
        "sentence_ttfa_ms": round(cc["ttfa_sentence_ms"], 1),
        "clause_saved_ms": round(cc["ttfa_saved_ms"], 1),
        "seamless_handoff": bool(cc["seamless_handoff"]),
    }

    # E10-04: WebRTC (UDP + Jitter Buffer/PLC) vs WebSocket (TCP HoL Blocking) under 2% & 5% Loss
    net_2 = simulate_webrtc_vs_tcp_hol(n_packets=1500, loss_rate=0.02, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=1004)
    net_5 = simulate_webrtc_vs_tcp_hol(n_packets=1500, loss_rate=0.05, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=1004)
    out["E10-04"] = {
        "webrtc_p95_ms": round(net_5["webrtc_p95_ms"], 1),
        "tcp_2pct_p95_ms": round(net_2["tcp_p95_ms"], 1),
        "tcp_5pct_p95_ms": round(net_5["tcp_p95_ms"], 1),
        "tcp_5pct_p99_ms": round(net_5["tcp_p99_ms"], 1),
        "tcp_5pct_freezes": int(net_5["tcp_freeze_events"]),
        "p95_blowup_5pct_x": round(net_5["p95_blowup_ratio"], 2),
    }

    # E10-05: Opus 20 ms Frame 5% Packet Loss — Zero-Fill vs Causal Linear PLC
    probe = _make_speech_probe(n_samples=40960, sample_rate=16000, seed=1005)
    plc_zero = simulate_packet_loss_plc(probe, sample_rate=16000, frame_ms=20.0, loss_rate=0.05, burst_prob=0.35, mode="zero", seed=1005)
    plc_lin = simulate_packet_loss_plc(probe, sample_rate=16000, frame_ms=20.0, mode="linear_plc", loss_mask=plc_zero["loss_mask"])
    click_red_pct = 100.0 * (1.0 - float(plc_lin["boundary_click_mse"]) / max(float(plc_zero["boundary_click_mse"]), 1e-12))
    out["E10-05"] = {
        "lost_frames": int(plc_zero["n_lost_frames"]),
        "zero_snr_db": round(float(plc_zero["snr_db"]), 2),
        "linear_plc_snr_db": round(float(plc_lin["snr_db"]), 2),
        "snr_gain_db": round(float(plc_lin["snr_db"]) - float(plc_zero["snr_db"]), 2),
        "zero_lsd_db": round(float(plc_zero["lsd_db"]), 2),
        "linear_plc_lsd_db": round(float(plc_lin["lsd_db"]), 2),
        "click_mse_reduction_pct": round(click_red_pct, 2),
    }

    # E10-06: Bluetooth HFP/SCO (8 kHz CVSD / 16 kHz mSBC) & PSTN G.711 (3.4 kHz) Fricative Destruction
    fric_wb = fricative_band_energy_ratio(probe, 16000)
    msbc_sig = apply_fft_bandpass(probe, 16000, 50.0, 7000.0, transition_hz=150.0)
    pstn_sig = apply_fft_bandpass(probe, 16000, 300.0, 3400.0, transition_hz=100.0)
    fric_msbc = fricative_band_energy_ratio(msbc_sig, 16000)
    fric_pstn = fricative_band_energy_ratio(pstn_sig, 16000)
    out["E10-06"] = {
        "wideband_fricative_share_pct": round(100.0 * fric_wb, 2),
        "msbc_7k_survival_pct": round(100.0 * fric_msbc / max(fric_wb, 1e-12), 2),
        "pstn_cvsd_3k4_survival_pct": round(100.0 * fric_pstn / max(fric_wb, 1e-12), 3),
        "pstn_fricative_loss_db": round(10.0 * math.log10(max(fric_pstn, 1e-12) / max(fric_wb, 1e-12)), 2),
    }

    # E10-07: ITU-T G.711 mu-law Companding vs 8-bit Linear PCM across Dynamic Range
    t_s = np.arange(4000, dtype=np.float64) / 8000.0
    loud_tone = 0.50 * np.sin(2.0 * np.pi * 440.0 * t_s)   # -6.0 dBFS peak
    soft_tone = 0.025 * np.sin(2.0 * np.pi * 440.0 * t_s)  # -32.0 dBFS peak
    sqnr_loud_mu = sqnr_db(loud_tone, mulaw_encode_decode(loud_tone))
    sqnr_loud_lin = sqnr_db(loud_tone, uniform_8bit_quantize(loud_tone))
    sqnr_soft_mu = sqnr_db(soft_tone, mulaw_encode_decode(soft_tone))
    sqnr_soft_lin = sqnr_db(soft_tone, uniform_8bit_quantize(soft_tone))
    out["E10-07"] = {
        "loud_mulaw_sqnr_db": round(sqnr_loud_mu, 2),
        "loud_lin8_sqnr_db": round(sqnr_loud_lin, 2),
        "soft_mulaw_sqnr_db": round(sqnr_soft_mu, 2),
        "soft_lin8_sqnr_db": round(sqnr_soft_lin, 2),
        "soft_mulaw_advantage_db": round(sqnr_soft_mu - sqnr_soft_lin, 2),
    }

    # E10-08: Chromium Bug 687574 Unreferenced Echo Self-Barge-In & NLMS AEC Convergence Transient
    probe_1s = probe[:16000]
    near_silent = np.zeros(16000, dtype=np.float64)
    bug687574 = simulate_aec_echo_bleed(near_silent, probe_1s, sample_rate=16000, rir_delay_ms=24.0, echo_gain=0.40, aec_erle_db=0.0)
    aec3_ok = simulate_aec_echo_bleed(near_silent, probe_1s, sample_rate=16000, rir_delay_ms=24.0, echo_gain=0.40, aec_erle_db=22.0)
    # Fast 4 kHz NLMS (2.0 s = 8000 samples, 48-tap filter -> < 20 ms CPU) showing 0..2 s convergence
    rng_aec = np.random.default_rng(1008)
    far_4k = rng_aec.standard_normal(8000) * 0.25
    rir_4k = np.zeros(48, dtype=np.float64)
    rir_4k[10], rir_4k[18], rir_4k[29] = 0.42, -0.20, 0.11
    nlms = nlms_aec_convergence_sim(
        far_4k, rir_4k, sample_rate=4000, filter_len=48, step_size=0.18, window_ms=250.0, ambient_noise_std=0.004
    )
    out["E10-08"] = {
        "bug687574_false_bargein_pct": round(100.0 * float(bug687574["false_barge_in_rate"]), 2),
        "aec3_22db_false_bargein_pct": round(100.0 * float(aec3_ok["false_barge_in_rate"]), 2),
        "nlms_first_250ms_erle_db": round(float(nlms["initial_erle_db"]), 2),
        "nlms_final_250ms_erle_db": round(float(nlms["final_erle_db"]), 2),
    }

    # E10-09: Barge-In Played-Millisecond Context Rollback (OpenAI truncate & Twilio clear+mark)
    sentence = [
        "Your", "reservation", "for", "Tuesday", "morning", "is",
        "confirmed", "and", "your", "six", "digit", "code",
        "is", "eight", "four", "nine", "two", "one",
        "seven", "please", "save", "it", "for", "checkin",
    ]
    words = [
        WordTimestamp(w, i * 333.3, (i + 1) * 333.3, mark_id=f"m{i // 4}")
        for i, w in enumerate(sentence)
    ]
    tracker = PlaybackSyncTracker(tts_rtf=0.15)
    synth_wall_ms = tracker.push_synthesized_words(words)  # 8000 ms audio synthesized in 1200 ms!
    tracker.advance_playout(2150.0)  # user interrupts at 2.15 s
    rb_openai = tracker.handle_barge_in(mode="audio_end_ms")
    rb_twilio = tracker.handle_barge_in(mode="twilio_mark")
    out["E10-09"] = {
        "total_audio_ms": round(float(rb_openai["total_audio_ms"]), 1),
        "synth_wall_ms": round(synth_wall_ms, 1),
        "played_ms": float(rb_openai["played_ms"]),
        "unplayed_buffered_ms": round(float(rb_openai["unplayed_buffered_ms"]), 1),
        "openai_heard_words": int(rb_openai["heard_word_count"]),
        "twilio_mark_heard_words": int(rb_twilio["heard_word_count"]),
        "naive_phantom_pct": round(100.0 * float(rb_openai["naive_phantom_ratio"]), 2),
        "rollback_phantom_words": int(rb_openai["rollback_phantom_words"]),
        "tts_waste_ratio_pct": round(100.0 * float(rb_openai["tts_barge_in_waste_ratio"]), 2),
    }

    # E10-10: Asynchronous Non-Blocking Tool Calling (INTERRUPT / WHEN_IDLE / SILENT) + Filler
    sched = NonBlockingToolScheduler()
    sched.agent_speaking = True
    sched.start_tool("c_crm", "log_crm_note", now_ms=0.0, scheduling="SILENT")
    sched.start_tool("c_flight", "lookup_flight", now_ms=100.0, scheduling="WHEN_IDLE", filler_threshold_ms=1500.0)
    sched.start_tool("c_fraud", "fraud_alert", now_ms=200.0, scheduling="INTERRUPT")
    r_crm = sched.resolve_tool("c_crm", now_ms=450.0, payload="CRM updated")
    r_flight = sched.resolve_tool("c_flight", now_ms=900.0, payload="Flight UA412 on time")
    r_fraud = sched.resolve_tool("c_fraud", now_ms=1100.0, payload="Card freeze required")
    sched.start_tool("c_slow", "deep_sql", now_ms=1200.0, scheduling="WHEN_IDLE", filler_threshold_ms=1500.0)
    fillers = sched.poll_filler(now_ms=2800.0)
    flushed = sched.finish_current_utterance(now_ms=3000.0)
    out["E10-10"] = {
        "silent_action": r_crm,
        "when_idle_while_speaking": r_flight,
        "interrupt_action": r_fraud,
        "timeout_filler_triggered": fillers,
        "flushed_deferred_ids": [x["call_id"] for x in flushed],
    }

    # E10-11: Gander (arXiv:2609.08977) Cerebellum-Brain 3 Primitives & TaskLedger Generation Fence
    ledger = GanderTaskLedger()
    t_start = ledger.task_start(name="flight_search", objective="Find Tuesday flights to Tokyo")
    tid = str(t_start["task_id"])
    # Read-only fork MUST NOT increment primary generation (remains 1)
    t_fork = ledger.task_send("flight_search", "Check baggage rules", mode="fork")
    # Primary redirection (`main`) increments generation 1 -> 2
    t_steer = ledger.task_send("flight_search", "Switch to Wednesday nonstop", mode="main")
    # Stale gen=1 worker result arrives late -> MUST be fenced!
    stale_delivery = ledger.deliver_worker_result(tid, run_generation=1, payload="Tuesday 1-stop $820")
    # Fresh gen=2 worker result arrives -> accepted!
    fresh_delivery = ledger.deliver_worker_result(tid, run_generation=2, payload="Wednesday nonstop $910")
    align_10s = GanderTaskLedger.cerebellum_unit_alignment(10)
    out["E10-11"] = {
        "fork_kept_generation": int(t_fork["generation"]),
        "main_steer_generation": int(t_steer["generation"]),
        "stale_gen1_accepted": bool(stale_delivery["accepted"]),
        "stale_gen1_reason": str(stale_delivery["reason"]),
        "fresh_gen2_accepted": bool(fresh_delivery["accepted"]),
        "cerebellum_10s_text_tokens": int(align_10s["text_tokens"]),
        "cerebellum_10s_s3_tokens": int(align_10s["s3_speech_tokens"]),
        "s3_to_text_ratio": round(align_10s["s3_per_text_ratio"], 2),
    }

    # E10-12: Cascaded Voice Agent Cost Economics (Budget WebRTC vs Standard PSTN + Barge-In Tax)
    c_budget = cascaded_cost_per_min(
        stt_per_min=0.0048,  # Deepgram Nova-3 PAYG promo
        llm_input_per_m=0.15,
        llm_cached_input_per_m=0.075,
        llm_output_per_m=0.60,
        tts_per_1k_chars=0.030,  # Deepgram Aura-2
        barge_in_waste_ratio=0.20,
        transport_per_min=0.0015,  # LiveKit Cloud WebRTC
    )
    c_pstn = cascaded_cost_per_min(
        stt_per_min=0.0065,
        llm_input_per_m=0.25,
        llm_cached_input_per_m=0.025,
        llm_output_per_m=2.00,
        tts_per_1k_chars=0.040,
        barge_in_waste_ratio=0.20,
        transport_per_min=0.0125,  # Twilio inbound $0.0085 + Media Streams $0.0040
    )
    c_pstn_high_barge = cascaded_cost_per_min(
        stt_per_min=0.0065,
        llm_input_per_m=0.25,
        llm_cached_input_per_m=0.025,
        llm_output_per_m=2.00,
        tts_per_1k_chars=0.040,
        barge_in_waste_ratio=0.35,
        transport_per_min=0.0125,
    )
    out["E10-12"] = {
        "budget_webrtc_per_min": round(c_budget["total_per_min"], 4),
        "budget_tts_share_pct": round(c_budget["tts_share_pct"], 1),
        "budget_llm_share_pct": round(c_budget["llm_share_pct"], 2),
        "standard_pstn_per_min": round(c_pstn["total_per_min"], 4),
        "pstn_tts_share_pct": round(c_pstn["tts_share_pct"], 1),
        "pstn_llm_share_pct": round(c_pstn["llm_share_pct"], 2),
        "high_barge_35pct_per_min": round(c_pstn_high_barge["total_per_min"], 4),
    }

    # E10-13: OpenAI Realtime O(K^2) Billing, Cache-Invalidation 3.5x-8x Surge & gpt-live-1.1
    oa_cached_10 = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=True)
    oa_bust_10 = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=False)
    # Rapid 25-turn 5-min call (same 2 min user + 2 min agent audio split across 25 turns -> 48 in + 96 out = 144/turn)
    oa_bust_25 = s2s_quadratic_billing(
        n_turns=25, call_duration_min=5.0, audio_in_tok_per_turn=48.0, audio_out_tok_per_turn=96.0,
        text_out_tok_per_turn=16.0, cache_enabled=False,
    )
    oa_mini_10 = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        audio_in_price_per_m=10.0, audio_cached_price_per_m=0.30, audio_out_price_per_m=20.0,
        text_in_price_per_m=0.60, text_cached_price_per_m=0.06, text_out_price_per_m=2.40,
        cache_enabled=True,
    )
    # gpt-live-1.1 (Nov 19, 2026): active $0.05/min (80% active = 4 min) + standby $0.02/min (20% = 1 min)
    gpt_live_11_per_min = 0.80 * 0.05 + 0.20 * 0.02
    out["E10-13"] = {
        "realtime_10t_cached_per_min": round(oa_cached_10["per_min_usd"], 4),
        "realtime_10t_busted_per_min": round(oa_bust_10["per_min_usd"], 4),
        "surge_10t_multiplier": round(oa_bust_10["per_min_usd"] / oa_cached_10["per_min_usd"], 2),
        "realtime_25t_busted_per_min": round(oa_bust_25["per_min_usd"], 4),
        "surge_25t_vs_cached10_x": round(oa_bust_25["per_min_usd"] / oa_cached_10["per_min_usd"], 2),
        "realtime_mini_cached_per_min": round(oa_mini_10["per_min_usd"], 4),
        "gpt_live_11_blended_per_min": round(gpt_live_11_per_min, 4),
    }

    # E10-14: Gemini 4 Live / Nova 2 Sonic ($3/$12, No Context Caching) & contextWindowCompression
    # 5-min 10-turn proactive audio: 30s continuous in (750 tok) + 12s out (300 tok) = 1050 tok/turn
    gem_10_uncomp = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False,
    )
    # 20-min 40-turn call: uncompressed O(K^2) vs contextWindowCompression (trigger=25k, window=8k)
    gem_40_uncomp = s2s_quadratic_billing(
        n_turns=40, call_duration_min=20.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False,
    )
    gem_40_comp = s2s_quadratic_billing(
        n_turns=40, call_duration_min=20.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False,
        compression_trigger_tokens=25000.0,
        compression_window_tokens=8000.0,
    )
    # 5-min 10-turn with 1 FPS low-res video (3000 video tok/turn) uncompressed
    gem_10_vid = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False, video_tok_per_turn=3000.0, video_in_price_per_m=1.0,
    )
    out["E10-14"] = {
        "gemini_10t_uncomp_per_min": round(gem_10_uncomp["per_min_usd"], 4),
        "gemini_40t_uncomp_per_min": round(gem_40_uncomp["per_min_usd"], 4),
        "gemini_40t_compressed_per_min": round(gem_40_comp["per_min_usd"], 4),
        "compression_savings_40t_pct": round(
            100.0 * (1.0 - gem_40_comp["per_min_usd"] / gem_40_uncomp["per_min_usd"]), 2
        ),
        "video_1fps_surcharge_per_min": round(gem_10_vid["per_min_usd"] - gem_10_uncomp["per_min_usd"], 4),
    }

    # E10-15: Self-Hosted H100 HBM-Bandwidth Ceiling & 280k-1.07M min/mo Breakeven Curve
    hbm_fp16 = hbm_bandwidth_concurrency_ceiling(hbm_bw_tb_s=3.35, model_weights_gb=14.7, frame_rate_hz=12.5, active_decode_duty_cycle=1.0)
    pp_fp16_cost = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=4.5, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=500000.0, min_ha_nodes=1)
    vllm_fp8_cost = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=42.0, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=500000.0, min_ha_nodes=1)
    ha_50k = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=42.0, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=50000.0, min_ha_nodes=2)
    be_flagship = self_host_breakeven_minutes(api_per_min=0.060, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    be_standard = self_host_breakeven_minutes(api_per_min=0.035, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    be_budget = self_host_breakeven_minutes(api_per_min=0.020, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    out["E10-15"] = {
        "h100_fp16_weight_read_ms": round(hbm_fp16["single_weight_read_ms"], 2),
        "personaplex_fp16_35pct_per_min": round(pp_fp16_cost["diurnal_compute_per_min"], 4),
        "vllm_omni_fp8_35pct_per_min": round(vllm_fp8_cost["diurnal_compute_per_min"], 4),
        "startup_50k_ha_2gpu_per_min": round(ha_50k["effective_compute_per_min"], 4),
        "breakeven_vs_0060_min": int(round(be_flagship["breakeven_monthly_minutes"])),
        "breakeven_vs_0035_min": int(round(be_standard["breakeven_monthly_minutes"])),
        "breakeven_vs_0020_min": int(round(be_budget["breakeven_monthly_minutes"])),
    }

    # E10-16: Sub-100 ms Persistent Memory & Partial-STT Speculative Prefetch Hit-Rate Model
    pref = SpeculativeMemoryPrefetcher(query_latency_ms=155.0, ram_hit_read_ms=1.0)
    an_50 = pref.analytical_effective_wait(lead_time_ms=450.0, hit_rate=0.50)
    an_85 = pref.analytical_effective_wait(lead_time_ms=450.0, hit_rate=0.85)
    mc_85 = simulate_memory_budget(query_median_ms=155.0, lead_time_ms=450.0, hit_rate=0.85, n_turns=4000, seed=1016)
    out["E10-16"] = {
        "sync_graph_ms": round(an_85["sync_query_ms"], 1),
        "eff_wait_hit50_ms": round(an_50["expected_wait_ms"], 1),
        "eff_wait_hit85_ms": round(an_85["expected_wait_ms"], 1),
        "mc_hit85_p50_ms": round(mc_85["prefetch_p50_ms"], 1),
        "mc_hit85_mean_ms": round(mc_85["prefetch_mean_ms"], 1),
        "mc_under_100ms_pct": round(100.0 * mc_85["under_100ms_rate"], 2),
    }

    # E10-17: 4-Tier Automated Voice QA Pyramid & Backchannel vs Barge-In Confusion Matrix
    qa = evaluate_qa_pyramid_coverage()
    rng_qa = np.random.default_rng(1017)
    bc_scores = np.clip(rng_qa.normal(0.32, 0.14, size=200), 0.0, 1.0)
    bi_scores = np.clip(rng_qa.normal(0.76, 0.12, size=200), 0.0, 1.0)
    cm_agg = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.35)
    cm_opt = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.55)
    cm_slug = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.80)
    out["E10-17"] = {
        "tier_coverage_pct": qa["coverage_pct"],
        "agg_035_bc_false_stop_pct": round(100.0 * cm_agg["backchannel_false_stop_rate"], 1),
        "opt_055_bc_false_stop_pct": round(100.0 * cm_opt["backchannel_false_stop_rate"], 1),
        "opt_055_bargein_recall_pct": round(100.0 * cm_opt["bargein_true_stop_rate"], 1),
        "slug_080_bargein_miss_pct": round(100.0 * cm_slug["bargein_miss_rate"], 1),
    }

    # E10-18: Edge Dual-Channel Stereo Forensics (Ch0=User, Ch1=Agent) & Referee Clock
    sr_st = 16000
    n_st = int(3.0 * sr_st)  # 3.0 s stereo recording
    t_st = np.arange(n_st, dtype=np.float64) / sr_st
    ch0 = np.zeros(n_st, dtype=np.float64)
    ch1 = np.zeros(n_st, dtype=np.float64)
    # User Turn 1: [0.20, 0.90] s; Agent Turn 1 actual speaker onset: 1.46 s (true V2V = 560 ms,
    # whereas server OTel emitted audio at 1.35 s -> server reported 450 ms, missing 110 ms edge buffer!)
    # User Barge-In Turn 2: [2.10, 2.75] s; Agent stops at 2.32 s -> 220 ms barge-in stop & double-talk!
    ch0[int(0.20 * sr_st) : int(0.90 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_st[int(0.20 * sr_st) : int(0.90 * sr_st)])
    ch1[int(1.46 * sr_st) : int(2.32 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 330.0 * t_st[int(1.46 * sr_st) : int(2.32 * sr_st)])
    ch0[int(2.10 * sr_st) : int(2.75 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t_st[int(2.10 * sr_st) : int(2.75 * sr_st)])
    forensics = analyze_dual_channel_stereo(ch0, ch1, sample_rate=sr_st, hop_ms=10.0, server_reported_v2v_ms=450.0)
    out["E10-18"] = {
        "true_v2v_ms": round(float(forensics["true_v2v_ms"]), 1),
        "server_reported_v2v_ms": float(forensics["server_reported_v2v_ms"]),
        "edge_blindspot_ms": round(float(forensics["edge_blindspot_ms"]), 1),
        "barge_in_stop_ms": round(float(forensics["barge_in_stop_ms"]), 1),
        "double_talk_overlap_ms": round(float(forensics["double_talk_overlap_ms"]), 1),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"Chapter 10 zero-GPU experiments completed ({len(results)} items in {elapsed:.3f} s):")
    for eid, summary in results.items():
        print(f"  {eid}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
