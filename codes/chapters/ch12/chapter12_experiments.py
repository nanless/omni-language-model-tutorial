"""Chapter 12 runnable zero-GPU experiments E12-01 through E12-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments --list
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments --exercise E12-01 --trace
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments --json
"""
from __future__ import annotations

from functools import lru_cache
import math
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch12.core.latency_simulator import (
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
from codes.chapters.ch12.core.turn_rollback_memory import (
    GanderChunk,
    GanderTaskLedger,
    NonBlockingToolScheduler,
    PlaybackSyncTracker,
    SpeculativeMemoryPrefetcher,
    WordTimestamp,
    analyze_dual_channel_stereo,
    chunk_structure,
    evaluate_backchannel_bargein_confusion,
    evaluate_qa_pyramid_coverage,
    simulate_memory_budget,
)


def _make_speech_probe(n_samples: int = 16000, sample_rate: int = 16000, seed: int = 1005) -> np.ndarray:
    """Fast deterministic speech probe with voiced harmonics and 4.5-6.6 kHz fricatives."""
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


@lru_cache(maxsize=1)
def _cached_speech_probe() -> np.ndarray:
    """Memoize the deterministic 2.56 s speech probe shared by E12-05, E12-06, and E12-08."""
    return _make_speech_probe(n_samples=40960, sample_rate=16000, seed=1005)


def _default_stage_specs() -> tuple[list[StageSpec], list[StageSpec], list[StageSpec]]:
    """Return canonical shifted-lognormal stage topologies for E12-01 and E12-02."""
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
    return cascade_typical, cascade_opt, native_s2s


def _run_e10_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    cascade_typical, cascade_opt, native_s2s = _default_stage_specs()
    m_typ = analytic_stage_sum_moments(cascade_typical)
    m_opt = analytic_stage_sum_moments(cascade_opt)
    m_s2s = analytic_stage_sum_moments(native_s2s)
    res = {
        "cascade_typical_sum_p50_ms": round(m_typ["sum_stage_medians_ms"], 1),
        "cascade_opt_sum_p50_ms": round(m_opt["sum_stage_medians_ms"], 1),
        "native_s2s_sum_p50_ms": round(m_s2s["sum_stage_medians_ms"], 1),
        "s2s_vs_typical_reduction_pct": round(
            100.0 * (1.0 - m_s2s["sum_stage_medians_ms"] / m_typ["sum_stage_medians_ms"]), 2
        ),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "三范式逐跳中位延迟之和" if lang == "zh" else "Sum of stage medians across 3 paradigms",
                (
                    f"Typical Cascade (8 hops)={res['cascade_typical_sum_p50_ms']:.1f} ms | "
                    f"Optimized Cascade (7 hops)={res['cascade_opt_sum_p50_ms']:.1f} ms | "
                    f"Native S2S (4 hops)={res['native_s2s_sum_p50_ms']:.1f} ms"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "原生 S2S 相对常规级联削减比例" if lang == "zh" else "Native S2S reduction vs. typical cascade",
                f"-{res['s2s_vs_typical_reduction_pct']:.2f}% (analytic mean: {m_typ['analytic_mean_ms']:.1f} -> {m_s2s['analytic_mean_ms']:.1f} ms)",
            )
        )
    return res


def _run_e10_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    cascade_typical, cascade_opt, native_s2s = _default_stage_specs()
    sim_typ = simulate_v2v_latency(cascade_typical, n_trials=6000, seed=1002)
    sim_opt = simulate_v2v_latency(cascade_opt, n_trials=6000, seed=1002)
    sim_s2s = simulate_v2v_latency(native_s2s, n_trials=6000, seed=1002)
    res = {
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
    if trace:
        print(
            format_trace_step(
                1,
                "8 跳级联管线闭式均值与蒙特卡洛尾部放大" if lang == "zh" else "8-hop cascade analytic mean vs. MC tail amplification",
                (
                    f"analytic_mean={res['cascade_analytic_mean_ms']:.1f} ms vs sim_mean={res['cascade_sim_mean_ms']:.1f} ms | "
                    f"P50={res['cascade_p50_ms']:.1f}, P95={res['cascade_p95_ms']:.1f}, P99={res['cascade_p99_ms']:.1f} ms "
                    f"(P95/sumP50={res['cascade_p95_over_sum_p50']:.3f}x)"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "SLA 达标率对比" if lang == "zh" else "SLA compliance comparison",
                (
                    f"Cascade <=800ms: {res['cascade_sla_800ms_pct']:.2f}% | "
                    f"Opt P95={res['opt_p95_ms']:.1f} ms | "
                    f"Native S2S P95={res['s2s_p95_ms']:.1f} ms (<=500ms: {res['s2s_sla_500ms_pct']:.2f}%)"
                ),
            )
        )
    return res


def _run_e10_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    pg_10 = preemptive_generation_savings(680.0, llm_ttft_ms=190.0, eager_lead_ms=160.0, false_resume_prob=0.10)
    pg_25 = preemptive_generation_savings(680.0, llm_ttft_ms=190.0, eager_lead_ms=160.0, false_resume_prob=0.25)
    cc = clause_chunker_latency_benefit(
        words_per_sec_llm=35.0, first_clause_words=4, full_sentence_words=14, tts_ttfb_ms=100.0
    )
    res = {
        "eager_saved_p10_ms": round(pg_10["expected_saved_ms"], 1),
        "eager_compute_mult_p10": round(pg_10["compute_multiplier"], 4),
        "eager_saved_p25_ms": round(pg_25["expected_saved_ms"], 1),
        "eager_compute_mult_p25": round(pg_25["compute_multiplier"], 4),
        "clause_ttfa_ms": round(cc["ttfa_clause_ms"], 1),
        "sentence_ttfa_ms": round(cc["ttfa_sentence_ms"], 1),
        "clause_saved_ms": round(cc["ttfa_saved_ms"], 1),
        "seamless_handoff": bool(cc["seamless_handoff"]),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "EagerEndOfTurn 投机预生成延迟节省 vs 算力倍数" if lang == "zh" else "EagerEndOfTurn savings vs. speculative compute multiplier",
                (
                    f"p_res=0.10 -> -{res['eager_saved_p10_ms']:.1f} ms ({res['eager_compute_mult_p10']:.4f}x) | "
                    f"p_res=0.25 -> -{res['eager_saved_p25_ms']:.1f} ms ({res['eager_compute_mult_p25']:.4f}x)"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "首分句切分 vs 整句缓冲 TTFA" if lang == "zh" else "First-clause chunking vs. full-sentence TTFA",
                (
                    f"clause_ttfa={res['clause_ttfa_ms']:.1f} ms vs sentence_ttfa={res['sentence_ttfa_ms']:.1f} ms "
                    f"(saved {res['clause_saved_ms']:.1f} ms, seamless={res['seamless_handoff']})"
                ),
            )
        )
    return res


def _run_e10_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    net_2 = simulate_webrtc_vs_tcp_hol(n_packets=1500, loss_rate=0.02, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=1004)
    net_5 = simulate_webrtc_vs_tcp_hol(n_packets=1500, loss_rate=0.05, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=1004)
    res = {
        "webrtc_p95_ms": round(net_5["webrtc_p95_ms"], 1),
        "tcp_2pct_p95_ms": round(net_2["tcp_p95_ms"], 1),
        "tcp_5pct_p95_ms": round(net_5["tcp_p95_ms"], 1),
        "tcp_5pct_p99_ms": round(net_5["tcp_p99_ms"], 1),
        "tcp_5pct_freezes": int(net_5["tcp_freeze_events"]),
        "p95_blowup_5pct_x": round(net_5["p95_blowup_ratio"], 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "UDP 定长抖动缓冲 vs TCP 队头阻塞雪崩" if lang == "zh" else "UDP jitter buffer vs. TCP HoL freeze cascade",
                (
                    f"WebRTC P95={res['webrtc_p95_ms']:.1f} ms | "
                    f"TCP 2% loss P95={res['tcp_2pct_p95_ms']:.1f} ms | "
                    f"TCP 5% loss P95={res['tcp_5pct_p95_ms']:.1f} ms ({res['p95_blowup_5pct_x']:.2f}x), "
                    f"P99={res['tcp_5pct_p99_ms']:.1f} ms, freezes={res['tcp_5pct_freezes']}"
                ),
            )
        )
    return res


def _run_e10_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    probe = _cached_speech_probe()
    plc_zero = simulate_packet_loss_plc(probe, sample_rate=16000, frame_ms=20.0, loss_rate=0.05, burst_prob=0.35, mode="zero", seed=1005)
    plc_lin = simulate_packet_loss_plc(probe, sample_rate=16000, frame_ms=20.0, mode="linear_plc", loss_mask=plc_zero["loss_mask"])
    click_red_pct = 100.0 * (1.0 - float(plc_lin["boundary_click_mse"]) / max(float(plc_zero["boundary_click_mse"]), 1e-12))
    res = {
        "lost_frames": int(plc_zero["n_lost_frames"]),
        "zero_snr_db": round(float(plc_zero["snr_db"]), 2),
        "linear_plc_snr_db": round(float(plc_lin["snr_db"]), 2),
        "snr_gain_db": round(float(plc_lin["snr_db"]) - float(plc_zero["snr_db"]), 2),
        "zero_lsd_db": round(float(plc_zero["lsd_db"]), 2),
        "linear_plc_lsd_db": round(float(plc_lin["lsd_db"]), 2),
        "click_mse_reduction_pct": round(click_red_pct, 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "5% 突发 20 ms 丢包：零填充 vs 因果线性 PLC" if lang == "zh" else "5% bursty 20 ms loss: zero-fill vs. causal linear PLC",
                (
                    f"lost={res['lost_frames']} frames | SNR: {res['zero_snr_db']:.2f} -> {res['linear_plc_snr_db']:.2f} dB "
                    f"(+{res['snr_gain_db']:.2f} dB) | LSD: {res['zero_lsd_db']:.2f} -> {res['linear_plc_lsd_db']:.2f} dB | "
                    f"click MSE -{res['click_mse_reduction_pct']:.2f}%"
                ),
            )
        )
    return res


def _run_e10_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    probe = _cached_speech_probe()
    fric_wb = fricative_band_energy_ratio(probe, 16000)
    msbc_sig = apply_fft_bandpass(probe, 16000, 50.0, 7000.0, transition_hz=150.0)
    pstn_sig = apply_fft_bandpass(probe, 16000, 300.0, 3400.0, transition_hz=100.0)
    fric_msbc = fricative_band_energy_ratio(msbc_sig, 16000)
    fric_pstn = fricative_band_energy_ratio(pstn_sig, 16000)
    res = {
        "wideband_fricative_share_pct": round(100.0 * fric_wb, 2),
        "msbc_7k_survival_pct": round(100.0 * fric_msbc / max(fric_wb, 1e-12), 2),
        "pstn_cvsd_3k4_survival_pct": round(100.0 * fric_pstn / max(fric_wb, 1e-12), 3),
        "pstn_fricative_loss_db": round(10.0 * math.log10(max(fric_pstn, 1e-12) / max(fric_wb, 1e-12)), 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "3.8–7.6 kHz 清擦音能量留存审计" if lang == "zh" else "3.8–7.6 kHz voiceless fricative energy audit",
                (
                    f"Wideband share={res['wideband_fricative_share_pct']:.2f}% | "
                    f"HFP mSBC 7 kHz survival={res['msbc_7k_survival_pct']:.2f}% | "
                    f"PSTN/CVSD 3.4 kHz survival={res['pstn_cvsd_3k4_survival_pct']:.3f}% ({res['pstn_fricative_loss_db']:.2f} dB)"
                ),
            )
        )
    return res


def _run_e10_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    t_s = np.arange(4000, dtype=np.float64) / 8000.0
    loud_tone = 0.50 * np.sin(2.0 * np.pi * 440.0 * t_s)   # -6.0 dBFS peak
    soft_tone = 0.025 * np.sin(2.0 * np.pi * 440.0 * t_s)  # -32.0 dBFS peak
    sqnr_loud_mu = sqnr_db(loud_tone, mulaw_encode_decode(loud_tone))
    sqnr_loud_lin = sqnr_db(loud_tone, uniform_8bit_quantize(loud_tone))
    sqnr_soft_mu = sqnr_db(soft_tone, mulaw_encode_decode(soft_tone))
    sqnr_soft_lin = sqnr_db(soft_tone, uniform_8bit_quantize(soft_tone))
    res = {
        "loud_mulaw_sqnr_db": round(sqnr_loud_mu, 2),
        "loud_lin8_sqnr_db": round(sqnr_loud_lin, 2),
        "soft_mulaw_sqnr_db": round(sqnr_soft_mu, 2),
        "soft_lin8_sqnr_db": round(sqnr_soft_lin, 2),
        "soft_mulaw_advantage_db": round(sqnr_soft_mu - sqnr_soft_lin, 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "响音 (-6 dBFS) vs 轻声辅音 (-32 dBFS) 量化信噪比" if lang == "zh" else "Loud (-6 dBFS) vs. soft (-32 dBFS) SQNR",
                (
                    f"Loud: mu-law={res['loud_mulaw_sqnr_db']:.2f} dB vs lin8={res['loud_lin8_sqnr_db']:.2f} dB | "
                    f"Soft: mu-law={res['soft_mulaw_sqnr_db']:.2f} dB vs lin8={res['soft_lin8_sqnr_db']:.2f} dB "
                    f"(mu-law advantage +{res['soft_mulaw_advantage_db']:.2f} dB)"
                ),
            )
        )
    return res


def _run_e10_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    probe_1s = _cached_speech_probe()[:16000]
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
    res = {
        "bug687574_false_bargein_pct": round(100.0 * float(bug687574["false_barge_in_rate"]), 2),
        "aec3_22db_false_bargein_pct": round(100.0 * float(aec3_ok["false_barge_in_rate"]), 2),
        "nlms_first_250ms_erle_db": round(float(nlms["initial_erle_db"]), 2),
        "nlms_final_250ms_erle_db": round(float(nlms["final_erle_db"]), 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "Chromium Bug 687574 未参考回声自打断对比" if lang == "zh" else "Chromium Bug 687574 unreferenced echo false barge-in",
                f"0 dB ERLE false_bargein={res['bug687574_false_bargein_pct']:.2f}% -> 22 dB AEC3={res['aec3_22db_false_bargein_pct']:.2f}%",
            )
        )
        print(
            format_trace_step(
                2,
                "NLMS 自适应滤波器冷启动收敛轨迹" if lang == "zh" else "NLMS adaptive filter cold-start ERLE trajectory",
                f"first_250ms={res['nlms_first_250ms_erle_db']:.2f} dB -> final_250ms={res['nlms_final_250ms_erle_db']:.2f} dB",
            )
        )
    return res


def _run_e10_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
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
    res = {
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
    if trace:
        print(
            format_trace_step(
                1,
                "快于实时合成缓冲与 2.15 s 打断回滚" if lang == "zh" else "Faster-than-real-time TTS buffer & 2.15 s rollback",
                (
                    f"total={res['total_audio_ms']:.1f} ms (synth_wall={res['synth_wall_ms']:.1f} ms) | "
                    f"played={res['played_ms']:.1f} ms, unplayed={res['unplayed_buffered_ms']:.1f} ms"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "OpenAI truncate vs Twilio mark 保留词数与幻影上下文" if lang == "zh" else "OpenAI truncate vs. Twilio mark & phantom context",
                (
                    f"openai_heard={res['openai_heard_words']}/24 words, twilio_mark_heard={res['twilio_mark_heard_words']}/24 | "
                    f"naive_phantom={res['naive_phantom_pct']:.2f}% -> rollback={res['rollback_phantom_words']} | "
                    f"TTS waste={res['tts_waste_ratio_pct']:.2f}%"
                ),
            )
        )
    return res


def _run_e10_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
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
    res = {
        "silent_action": r_crm,
        "when_idle_while_speaking": r_flight,
        "interrupt_action": r_fraud,
        "timeout_filler_triggered": fillers,
        "flushed_deferred_ids": [x["call_id"] for x in flushed],
    }
    if trace:
        print(
            format_trace_step(
                1,
                "三策略并发回调状态机" if lang == "zh" else "Three-policy async tool callbacks",
                f"SILENT->{r_crm} | WHEN_IDLE->{r_flight} | INTERRUPT->{r_fraud}",
            )
        )
        print(
            format_trace_step(
                2,
                "1.5 s 超时垫话与话轮结束冲刷队列" if lang == "zh" else "1.5 s timeout filler & utterance-end queue flush",
                f"fillers@2800ms={fillers} | flushed@3000ms={res['flushed_deferred_ids']}",
            )
        )
    return res


def _run_e10_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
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
    # 10-second chunk trace: each second is one chunk; N_t is model-chosen and may be 0.
    trace_10s = (
        GanderChunk("listen", 0),
        GanderChunk("speak", 8),
        GanderChunk("speak", 4),
        GanderChunk("listen", 0),
        GanderChunk("interrupt", 0),
        GanderChunk("speak", 12),
        GanderChunk("listen", 0),
        GanderChunk("speak", 6),
        GanderChunk("listen", 0),
        GanderChunk("speak", 9),
    )
    chunk_res = chunk_structure(trace_10s)
    res = {
        "fork_kept_generation": int(t_fork["generation"]),
        "main_steer_generation": int(t_steer["generation"]),
        "stale_gen1_accepted": bool(stale_delivery["accepted"]),
        "stale_gen1_reason": str(stale_delivery["reason"]),
        "fresh_gen2_accepted": bool(fresh_delivery["accepted"]),
        "chunk_count": int(chunk_res["n_chunks"]),
        "chunk_listen_count": int(chunk_res["listen_chunks"]),
        "chunk_speak_count": int(chunk_res["speak_chunks"]),
        "chunk_interrupt_count": int(chunk_res["interrupt_chunks"]),
        "chunk_text_tokens_total": int(chunk_res["text_tokens_total"]),
        "chunk_zero_text_count": int(chunk_res["zero_text_chunks"]),
        "chunk_mean_text_per_speak": round(chunk_res["mean_text_tokens_per_speak_chunk"], 2),
        # task_start is wrapped in dedicated special tokens and travels on a bypass.
        "bypass_tool_calls": 1,
    }
    if trace:
        print(
            format_trace_step(
                1,
                "TaskLedger 围栏演进 (fork 保持代际, main 递增代际)" if lang == "zh" else "TaskLedger fence evolution (fork keeps gen, main bumps gen)",
                (
                    f"fork_gen={res['fork_kept_generation']} -> main_steer_gen={res['main_steer_generation']} | "
                    f"stale_gen1={res['stale_gen1_accepted']} ({res['stale_gen1_reason']}) | fresh_gen2={res['fresh_gen2_accepted']}"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "10 s 小脑 chunk 结构与 N_t 复算" if lang == "zh" else "10 s Cerebellum chunk structure and N_t accounting",
                (
                    f"chunks={res['chunk_count']} | listen={res['chunk_listen_count']}, speak={res['chunk_speak_count']}, "
                    f"interrupt={res['chunk_interrupt_count']} | N_total={res['chunk_text_tokens_total']} tok | "
                    f"bypass tool calls={res['bypass_tool_calls']}"
                ),
            )
        )
    return res


def _run_e10_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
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
    res = {
        "budget_webrtc_per_min": round(c_budget["total_per_min"], 4),
        "budget_tts_share_pct": round(c_budget["tts_share_pct"], 1),
        "budget_llm_share_pct": round(c_budget["llm_share_pct"], 2),
        "standard_pstn_per_min": round(c_pstn["total_per_min"], 4),
        "pstn_tts_share_pct": round(c_pstn["tts_share_pct"], 1),
        "pstn_llm_share_pct": round(c_pstn["llm_share_pct"], 2),
        "high_barge_35pct_per_min": round(c_pstn_high_barge["total_per_min"], 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "经济型 WebRTC vs 标准 PSTN 单分钟账单" if lang == "zh" else "Budget WebRTC vs. standard PSTN per-minute receipt",
                (
                    f"Budget=${res['budget_webrtc_per_min']:.4f}/min (TTS={res['budget_tts_share_pct']:.1f}%, LLM={res['budget_llm_share_pct']:.2f}%) | "
                    f"PSTN=${res['standard_pstn_per_min']:.4f}/min (TTS={res['pstn_tts_share_pct']:.1f}%, 35% barge-in=${res['high_barge_35pct_per_min']:.4f}/min)"
                ),
            )
        )
    return res


def _run_e10_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    oa_cached_10 = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=True)
    oa_bust_10 = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=False)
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
    # 10-min 20-turn head-to-head: uncached Gemini 4 Live ($3/$12 per 1M audio tokens, 25 tok/s, 15s+15s/turn)
    # vs two-tier gpt-live-1.1 ($0.05/min active voice frontend + backend text reasoning LLM)
    gem4_20t = s2s_quadratic_billing(
        n_turns=20, call_duration_min=10.0,
        audio_in_tok_per_turn=375.0, audio_out_tok_per_turn=375.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=0.0, text_out_tok_per_turn=0.0,
        text_in_price_per_m=0.0, text_cached_price_per_m=0.0, text_out_price_per_m=0.0,
        cache_enabled=False,
    )
    gpt_live_11_frontend = 0.0500
    gpt_live_11_backend_cached = 0.0080
    gpt_live_11_allin_cached = gpt_live_11_frontend + gpt_live_11_backend_cached
    # Explicit 20-turn 10-min backend text bill (1,500 sys prompt + 300 text tok/turn, $2.50 in / $0.25 cached / $10 out)
    gpt_live_20t_uncached_text_usd = (20 * 1500.0 + 190 * 300.0 + 20 * 150.0) * 2.50 / 1e6 + (20 * 150.0) * 10.0 / 1e6
    gpt_live_20t_cached_text_usd = (1500.0 + 20 * 150.0) * 2.50 / 1e6 + (19 * 1500.0 + 190 * 300.0) * 0.25 / 1e6 + (20 * 150.0) * 10.0 / 1e6
    gpt_live_20t_uncached_total = 10.0 * gpt_live_11_frontend + gpt_live_20t_uncached_text_usd
    gpt_live_20t_cached_total = 10.0 * gpt_live_11_frontend + gpt_live_20t_cached_text_usd
    res = {
        "gem4_live_20t_total_usd": round(gem4_20t["total_call_usd"], 4),
        "gem4_live_20t_per_min": round(gem4_20t["per_min_usd"], 4),
        "gpt_live_20t_uncached_total_usd": round(gpt_live_20t_uncached_total, 4),
        "gpt_live_20t_uncached_per_min": round(gpt_live_20t_uncached_total / 10.0, 4),
        "gpt_live_20t_cached_total_usd": round(gpt_live_20t_cached_total, 4),
        "gpt_live_20t_cached_per_min": round(gpt_live_20t_cached_total / 10.0, 4),
        "realtime_10t_cached_per_min": round(oa_cached_10["per_min_usd"], 4),
        "realtime_10t_busted_per_min": round(oa_bust_10["per_min_usd"], 4),
        "surge_10t_multiplier": round(oa_bust_10["per_min_usd"] / oa_cached_10["per_min_usd"], 2),
        "realtime_25t_busted_per_min": round(oa_bust_25["per_min_usd"], 4),
        "surge_25t_vs_cached10_x": round(oa_bust_25["per_min_usd"] / oa_cached_10["per_min_usd"], 2),
        "realtime_mini_cached_per_min": round(oa_mini_10["per_min_usd"], 4),
        "gpt_live_11_frontend_active_per_min": round(gpt_live_11_frontend, 4),
        "gpt_live_11_backend_cached_per_min": round(gpt_live_11_backend_cached, 4),
        "gpt_live_11_allin_cached_per_min": round(gpt_live_11_allin_cached, 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "10分钟20轮：Gemini 4 Live 无缓存 vs gpt-live-1.1 双层分计" if lang == "zh" else "10-min 20-turn: uncached Gemini 4 Live vs. two-tier gpt-live-1.1",
                (
                    f"Gemini 4 Live=${res['gem4_live_20t_total_usd']:.4f} (${res['gem4_live_20t_per_min']:.4f}/min) | "
                    f"gpt-live-1.1 uncached=${res['gpt_live_20t_uncached_total_usd']:.4f} (${res['gpt_live_20t_uncached_per_min']:.4f}/min), "
                    f"cached=${res['gpt_live_20t_cached_total_usd']:.4f} (${res['gpt_live_20t_cached_per_min']:.4f}/min)"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "OpenAI Realtime 缓存命中 vs 缓存击穿 O(K^2) 暴涨" if lang == "zh" else "OpenAI Realtime cached vs. cache-busted O(K^2) surge",
                (
                    f"10t cached=${res['realtime_10t_cached_per_min']:.4f}/min -> busted=${res['realtime_10t_busted_per_min']:.4f}/min "
                    f"({res['surge_10t_multiplier']:.2f}x) | 25t busted=${res['realtime_25t_busted_per_min']:.4f}/min ({res['surge_25t_vs_cached10_x']:.2f}x)"
                ),
            )
        )
    return res


def _run_e10_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    gem_10_uncomp = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False,
    )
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
    gem_10_vid = s2s_quadratic_billing(
        n_turns=10, call_duration_min=5.0,
        audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0, text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75, text_cached_price_per_m=0.75, text_out_price_per_m=4.50,
        cache_enabled=False, video_tok_per_turn=2100.0, video_in_price_per_m=1.0,
    )
    res = {
        "gemini_10t_uncomp_per_min": round(gem_10_uncomp["per_min_usd"], 4),
        "gemini_40t_uncomp_per_min": round(gem_40_uncomp["per_min_usd"], 4),
        "gemini_40t_compressed_per_min": round(gem_40_comp["per_min_usd"], 4),
        "compression_savings_40t_pct": round(
            100.0 * (1.0 - gem_40_comp["per_min_usd"] / gem_40_uncomp["per_min_usd"]), 2
        ),
        "video_1fps_surcharge_per_min": round(gem_10_vid["per_min_usd"] - gem_10_uncomp["per_min_usd"], 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "无缓存 S2S 长通话复利膨胀 vs 滑窗压缩封顶" if lang == "zh" else "Uncached S2S compounding vs. sliding-window compression",
                (
                    f"10t=${res['gemini_10t_uncomp_per_min']:.4f}/min -> 40t uncomp=${res['gemini_40t_uncomp_per_min']:.4f}/min "
                    f"vs compressed=${res['gemini_40t_compressed_per_min']:.4f}/min (-{res['compression_savings_40t_pct']:.2f}%) | "
                    f"1 FPS video surcharge=+${res['video_1fps_surcharge_per_min']:.4f}/min"
                ),
            )
        )
    return res


def _run_e10_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    hbm_fp16 = hbm_bandwidth_concurrency_ceiling(hbm_bw_tb_s=3.35, model_weights_gb=14.7, frame_rate_hz=12.5, active_decode_duty_cycle=1.0)
    pp_fp16_cost = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=4.5, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=500000.0, min_ha_nodes=1)
    vllm_fp8_cost = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=42.0, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=500000.0, min_ha_nodes=1)
    ha_50k = self_host_gpu_unit_cost(gpu_hourly_usd=3.50, k_max_streams=42.0, effective_utilization=0.35, monthly_ops_usd=0.0, monthly_minutes=50000.0, min_ha_nodes=2)
    be_flagship = self_host_breakeven_minutes(api_per_min=0.060, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    be_standard = self_host_breakeven_minutes(api_per_min=0.035, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    be_budget = self_host_breakeven_minutes(api_per_min=0.020, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
    res = {
        "h100_fp16_weight_read_ms": round(hbm_fp16["single_weight_read_ms"], 2),
        "personaplex_fp16_35pct_per_min": round(pp_fp16_cost["diurnal_compute_per_min"], 4),
        "vllm_omni_fp8_35pct_per_min": round(vllm_fp8_cost["diurnal_compute_per_min"], 4),
        "startup_50k_ha_2gpu_per_min": round(ha_50k["effective_compute_per_min"], 4),
        "breakeven_vs_0060_min": int(round(be_flagship["breakeven_monthly_minutes"])),
        "breakeven_vs_0035_min": int(round(be_standard["breakeven_monthly_minutes"])),
        "breakeven_vs_0020_min": int(round(be_budget["breakeven_monthly_minutes"])),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "H100 HBM 权重读取与昼夜利用率单分钟算力" if lang == "zh" else "H100 HBM weight read & diurnal GPU $/min",
                (
                    f"weight_read={res['h100_fp16_weight_read_ms']:.2f} ms | "
                    f"FP16 4.5-stream=${res['personaplex_fp16_35pct_per_min']:.4f}/min vs "
                    f"FP8 42-stream=${res['vllm_omni_fp8_35pct_per_min']:.4f}/min (50k HA floor=${res['startup_50k_ha_2gpu_per_min']:.4f}/min)"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "月度盈亏平衡通话量 M*" if lang == "zh" else "Monthly break-even volume M*",
                (
                    f"vs $0.060 API: {res['breakeven_vs_0060_min']:,} min/mo | "
                    f"vs $0.035: {res['breakeven_vs_0035_min']:,} | vs $0.020: {res['breakeven_vs_0020_min']:,}"
                ),
            )
        )
    return res


def _run_e10_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    pref = SpeculativeMemoryPrefetcher(query_latency_ms=155.0, ram_hit_read_ms=1.0)
    an_50 = pref.analytical_effective_wait(lead_time_ms=450.0, hit_rate=0.50)
    an_85 = pref.analytical_effective_wait(lead_time_ms=450.0, hit_rate=0.85)
    mc_85 = simulate_memory_budget(query_median_ms=155.0, lead_time_ms=450.0, hit_rate=0.85, n_turns=4000, seed=1016)
    res = {
        "sync_graph_ms": round(an_85["sync_query_ms"], 1),
        "eff_wait_hit50_ms": round(an_50["expected_wait_ms"], 1),
        "eff_wait_hit85_ms": round(an_85["expected_wait_ms"], 1),
        "mc_hit85_p50_ms": round(mc_85["prefetch_p50_ms"], 1),
        "mc_hit85_mean_ms": round(mc_85["prefetch_mean_ms"], 1),
        "mc_under_100ms_pct": round(100.0 * mc_85["under_100ms_rate"], 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "部分 STT 投机记忆预取解析与蒙特卡洛验证" if lang == "zh" else "Partial-STT speculative memory prefetch analytical vs. MC",
                (
                    f"sync={res['sync_graph_ms']:.1f} ms -> hit50%={res['eff_wait_hit50_ms']:.1f} ms, "
                    f"hit85%={res['eff_wait_hit85_ms']:.1f} ms | MC mean={res['mc_hit85_mean_ms']:.1f} ms, "
                    f"P50={res['mc_hit85_p50_ms']:.1f} ms (<100 ms: {res['mc_under_100ms_pct']:.2f}%)"
                ),
            )
        )
    return res


def _run_e10_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    qa = evaluate_qa_pyramid_coverage()
    rng_qa = np.random.default_rng(1017)
    bc_scores = np.clip(rng_qa.normal(0.32, 0.14, size=200), 0.0, 1.0)
    bi_scores = np.clip(rng_qa.normal(0.76, 0.12, size=200), 0.0, 1.0)
    cm_agg = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.35)
    cm_opt = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.55)
    cm_slug = evaluate_backchannel_bargein_confusion(bc_scores, bi_scores, threshold=0.80)
    res = {
        "tier_coverage_pct": qa["coverage_pct"],
        "agg_035_bc_false_stop_pct": round(100.0 * cm_agg["backchannel_false_stop_rate"], 1),
        "opt_055_bc_false_stop_pct": round(100.0 * cm_opt["backchannel_false_stop_rate"], 1),
        "opt_055_bargein_recall_pct": round(100.0 * cm_opt["bargein_true_stop_rate"], 1),
        "slug_080_bargein_miss_pct": round(100.0 * cm_slug["bargein_miss_rate"], 1),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "4 层 QA 金字塔失效覆盖率" if lang == "zh" else "4-tier QA pyramid failure coverage",
                f"{res['tier_coverage_pct']}",
            )
        )
        print(
            format_trace_step(
                2,
                "回馈词误停 vs 真打断漏检阈值扫描" if lang == "zh" else "Backchannel false-stop vs. barge-in miss sweep",
                (
                    f"th=0.35 bc_false_stop={res['agg_035_bc_false_stop_pct']:.1f}% | "
                    f"th=0.55 bc_false_stop={res['opt_055_bc_false_stop_pct']:.1f}% & recall={res['opt_055_bargein_recall_pct']:.1f}% | "
                    f"th=0.80 miss={res['slug_080_bargein_miss_pct']:.1f}%"
                ),
            )
        )
    return res


def _run_e10_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    sr_st = 16000
    n_st = int(3.0 * sr_st)  # 3.0 s stereo recording
    t_st = np.arange(n_st, dtype=np.float64) / sr_st
    ch0 = np.zeros(n_st, dtype=np.float64)
    ch1 = np.zeros(n_st, dtype=np.float64)
    ch0[int(0.20 * sr_st) : int(0.90 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_st[int(0.20 * sr_st) : int(0.90 * sr_st)])
    ch1[int(1.46 * sr_st) : int(2.32 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 330.0 * t_st[int(1.46 * sr_st) : int(2.32 * sr_st)])
    ch0[int(2.10 * sr_st) : int(2.75 * sr_st)] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t_st[int(2.10 * sr_st) : int(2.75 * sr_st)])
    forensics = analyze_dual_channel_stereo(ch0, ch1, sample_rate=sr_st, hop_ms=10.0, server_reported_v2v_ms=450.0)
    res = {
        "true_v2v_ms": round(float(forensics["true_v2v_ms"]), 1),
        "server_reported_v2v_ms": float(forensics["server_reported_v2v_ms"]),
        "edge_blindspot_ms": round(float(forensics["edge_blindspot_ms"]), 1),
        "barge_in_stop_ms": round(float(forensics["barge_in_stop_ms"]), 1),
        "double_talk_overlap_ms": round(float(forensics["double_talk_overlap_ms"]), 1),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "双声道立体声独立裁判时钟与边缘盲区" if lang == "zh" else "Edge dual-channel referee clock & server blindspot",
                (
                    f"true_v2v={res['true_v2v_ms']:.1f} ms vs server_otel={res['server_reported_v2v_ms']:.1f} ms "
                    f"-> blindspot=+{res['edge_blindspot_ms']:.1f} ms | "
                    f"barge_in_stop={res['barge_in_stop_ms']:.1f} ms, overlap={res['double_talk_overlap_ms']:.1f} ms"
                ),
            )
        )
    return res


_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E12-01",
        tier=1,
        title_zh="三大 Voice Agent 架构的中位延迟拆解",
        title_en="Median Latency Budgets Across Three Voice Agent Paradigms",
        equations=("Eq. 12-3", "Eq. 12-4"),
        epistemic="exact",
        fn=_run_e10_01,
        section="§12.1.1 / §12.2.2",
        kernel="analytic_stage_sum_moments",
        try_it_zh="将常规级联的 LLM TTFT 从 190 ms 降至 90 ms，观察端到端总中位延迟缩减是否能赶上原生 S2S。",
        try_it_en="Cut Typical Cascade LLM TTFT from 190 ms to 90 ms and check whether it closes the gap to Native S2S.",
    ),
    ExerciseSpec(
        id="E12-02",
        tier=2,
        title_zh="V2V 关键路径的右偏尾部放大与 SLA 达标率",
        title_en="V2V Critical-Path Tail Amplification and SLA Compliance",
        equations=("Eq. 12-3", "Eq. 12-4", "Eq. 12-5"),
        epistemic="mechanistic_toy",
        fn=_run_e10_02,
        section="§12.2.2",
        kernel="simulate_v2v_latency",
        try_it_zh="开启 correlated_jitter_prob=0.05、correlated_spike_ms=250，观察 8 跳 P99 与 800 ms SLA 达标率变化。",
        try_it_en="Enable correlated_jitter_prob=0.05, correlated_spike_ms=250 and inspect 8-hop P99 and 800 ms SLA pass rate.",
    ),
    ExerciseSpec(
        id="E12-03",
        tier=1,
        title_zh="投机预生成与首分句流式切分的收益核算",
        title_en="Speculative Pre-Generation and First-Clause Streaming Chunking",
        equations=("Eq. 12-6", "Eq. 12-7"),
        epistemic="exact",
        fn=_run_e10_03,
        section="§12.2.3",
        kernel="preemptive_generation_savings, clause_chunker_latency_benefit",
        try_it_zh="把 first_clause_words 从 4 降到 2，检查 chunk2 是否仍能在 chunk1 播完前无缝衔接。",
        try_it_en="Lower first_clause_words from 4 to 2 and test whether chunk 2 still achieves seamless handoff.",
    ),
    ExerciseSpec(
        id="E12-04",
        tier=2,
        title_zh="WebRTC（UDP）与 WebSocket（TCP 队头阻塞）的丢包雪崩",
        title_en="WebRTC (UDP) vs. WebSocket (TCP HoL Blocking) Under Packet Loss",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e10_04,
        section="§12.2.1",
        kernel="simulate_webrtc_vs_tcp_hol",
        try_it_zh="把 loss_rate 调至 0.08 或 base_one_way_ms 增至 80 ms，观察 TCP 冻结次数与 P95 放大倍数。",
        try_it_en="Raise loss_rate to 0.08 or base_one_way_ms to 80 ms and measure TCP freeze events and P95 blowup.",
    ),
    ExerciseSpec(
        id="E12-05",
        tier=2,
        title_zh="Opus 20 ms 帧 5% 突发丢包下的零填充与因果线性 PLC",
        title_en="Opus 20 ms Burst Packet Loss — Zero-Fill vs. Causal Linear PLC",
        equations=("Eq. 12-8",),
        epistemic="exact",
        fn=_run_e10_05,
        section="§12.2.4",
        kernel="simulate_packet_loss_plc",
        try_it_zh="提高 burst_prob 到 0.65，比较连续双帧丢包下零填充与线性 PLC 的 SNR 和边界爆音差距。",
        try_it_en="Increase burst_prob to 0.65 and compare zero-fill vs. linear PLC SNR and boundary click MSE.",
    ),
    ExerciseSpec(
        id="E12-06",
        tier=1,
        title_zh="蓝牙 HFP/SCO 与 PSTN 3.4 kHz 窄带对清擦音的毁灭审计",
        title_en="Bluetooth HFP/SCO and PSTN 3.4 kHz Fricative Destruction Audit",
        equations=(),
        epistemic="exact",
        fn=_run_e10_06,
        section="§12.2.4 / §12.3.3",
        kernel="apply_fft_bandpass, fricative_band_energy_ratio",
        try_it_zh="将截止上限逐步从 3.4 kHz 提升到 5.0 kHz 与 7.0 kHz，量化清擦音能量恢复曲线。",
        try_it_en="Sweep upper cutoff from 3.4 kHz through 5.0 kHz to 7.0 kHz to plot fricative energy recovery.",
    ),
    ExerciseSpec(
        id="E12-07",
        tier=2,
        title_zh="ITU-T G.711 μ-law 对数压扩与 8-bit 线性 PCM 动态范围对比",
        title_en="ITU-T G.711 mu-Law Companding vs. 8-Bit Linear PCM",
        equations=("Eq. 12-9",),
        epistemic="exact",
        fn=_run_e10_07,
        section="§12.2.4",
        kernel="mulaw_encode_decode, uniform_8bit_quantize",
        try_it_zh="将轻声幅度降到 -40 dBFS (0.01)，观察 8-bit 线性 PCM SQNR 崩溃幅度与 μ-law 稳健优势。",
        try_it_en="Drop soft tone to -40 dBFS (0.01) and inspect 8-bit linear PCM collapse vs. mu-law resilience.",
    ),
    ExerciseSpec(
        id="E12-08",
        tier=2,
        title_zh="Chromium Bug 687574 回声自打断与 NLMS 收敛瞬态",
        title_en="Chromium Bug 687574 Echo Self-Barge-In and NLMS Convergence",
        equations=("Eq. 12-12",),
        epistemic="mechanistic_toy",
        fn=_run_e10_08,
        section="§12.3.3",
        kernel="simulate_aec_echo_bleed, nlms_aec_convergence_sim",
        try_it_zh="将 NLMS step_size 调大到 0.90 或调小到 0.05，权衡前 250 ms 冷启动收敛速度与稳态 ERLE。",
        try_it_en="Adjust NLMS step_size to 0.90 or 0.05 to trade off cold-start convergence vs. steady-state ERLE.",
    ),
    ExerciseSpec(
        id="E12-09",
        tier=3,
        title_zh="快于实时合成引发的幻影上下文与毫秒级打断回滚",
        title_en="Played-Millisecond Context Rollback and Phantom History",
        equations=("Eq. 12-10", "Eq. 12-11"),
        epistemic="exact",
        fn=_run_e10_09,
        section="§12.3.2",
        kernel="PlaybackSyncTracker, truncate_context_on_barge_in",
        try_it_zh="把打断时刻提前到 1000 ms，观察 Twilio mark 粗粒度回滚与 OpenAI 毫秒截断的偏差及 TTS 浪费率飙升。",
        try_it_en="Move barge-in earlier to 1000 ms and compare Twilio mark granularity, OpenAI ms truncation, and TTS waste.",
    ),
    ExerciseSpec(
        id="E12-10",
        tier=3,
        title_zh="异步非阻塞工具调度的三策略状态机与超时垫话",
        title_en="Asynchronous Non-Blocking Tool Scheduling and Timeout Fillers",
        equations=(),
        epistemic="exact",
        fn=_run_e10_10,
        section="§12.3.1",
        kernel="NonBlockingToolScheduler",
        try_it_zh="在 2500 ms 调用 cancel_all_on_barge_in，验证未完成工具与延迟播报队列被一次性安全清空。",
        try_it_en="Invoke cancel_all_on_barge_in at 2500 ms to verify in-flight tools and deferred queues clear cleanly.",
    ),
    ExerciseSpec(
        id="E12-11",
        tier=4,
        title_zh="Gander 小脑-大脑三原语与 TaskLedger 代际围栏",
        title_en="Gander Cerebellum-Brain Primitives and TaskLedger Generation Fencing",
        equations=("Eq. 12-1", "Eq. 12-2"),
        epistemic="exact",
        fn=_run_e10_11,
        section="§12.1.3",
        kernel="GanderTaskLedger, chunk_structure, resolve_task_target",
        try_it_zh="尝试同时启动两个并行任务再传 ref=None，验证 resolve_task_target 准确返回 ambiguous 而非盲猜。",
        try_it_en="Launch two concurrent tasks and pass ref=None to verify resolve_task_target returns ambiguous safely.",
    ),
    ExerciseSpec(
        id="E12-12",
        tier=1,
        title_zh="级联 Voice Agent 单分钟成本拆解与高频打断 TTS 税",
        title_en="Cascaded Per-Minute Unit Economics and Barge-In TTS Tax",
        equations=("Eq. 12-13",),
        epistemic="exact",
        fn=_run_e10_12,
        section="§12.4.1",
        kernel="cascaded_cost_per_min",
        try_it_zh="将 TTS 单价降至 $0.015/1k 字符或把 barge_in_waste_ratio 提到 0.50，观察四项费用占比变化。",
        try_it_en="Lower TTS price to $0.015/1k chars or push barge_in_waste_ratio to 0.50 and track cost share shifts.",
    ),
    ExerciseSpec(
        id="E12-13",
        tier=3,
        title_zh="原生 S2S 二次方上下文计费、缓存失效暴涨与双层分计模型对比",
        title_en="Native S2S Quadratic Billing, Cache Busting, and Two-Tier Models",
        equations=("Eq. 12-14", "Eq. 12-15"),
        epistemic="exact",
        fn=_run_e10_13,
        section="§12.4.2",
        kernel="s2s_quadratic_billing",
        try_it_zh="将通话延长到 20 轮 / 10 分钟，对比缓存开启与前缀失效时每分钟成本的二次方背离。",
        try_it_en="Extend the call to 20 turns / 10 min and inspect the quadratic divergence when prefix caching breaks.",
    ),
    ExerciseSpec(
        id="E12-14",
        tier=3,
        title_zh="无缓存 S2S 复利膨胀、滑窗压缩节流与视频附加税",
        title_en="Uncached S2S Compounding, Sliding Compression, and Video Surcharge",
        equations=("Eq. 12-14", "Eq. 12-16"),
        epistemic="exact",
        fn=_run_e10_14,
        section="§12.4.2",
        kernel="s2s_quadratic_billing",
        try_it_zh="将 compression_trigger_tokens 从 25000 收紧至 12000，量化长通话成本节省与上下文窗口权衡。",
        try_it_en="Tighten compression_trigger_tokens from 25000 to 12000 and quantify savings vs. retained memory.",
    ),
    ExerciseSpec(
        id="E12-15",
        tier=3,
        title_zh="自建 H100 HBM 带宽天花板与月通话量盈亏平衡曲线",
        title_en="Self-Hosted H100 Bandwidth Ceiling and Monthly Break-Even Scale",
        equations=("Eq. 12-17", "Eq. 12-18"),
        epistemic="exact",
        fn=_run_e10_15,
        section="§12.4.3",
        kernel="hbm_bandwidth_concurrency_ceiling, self_host_gpu_unit_cost, self_host_breakeven_minutes",
        try_it_zh="将月运维固定费 F_ops 从 $15k 调至 $30k，重算对 $0.060/$0.035/$0.020 API 的盈亏平衡月分钟数。",
        try_it_en="Raise fixed monthly MLOps from $15k to $30k and recompute break-even minutes against each API tier.",
    ),
    ExerciseSpec(
        id="E12-16",
        tier=4,
        title_zh="<100 ms 持久化记忆与部分 STT 投机预取命中率模型",
        title_en="Sub-100 ms Persistent Memory via Partial-STT Speculative Prefetch",
        equations=("Eq. 12-19",),
        epistemic="mechanistic_toy",
        fn=_run_e10_16,
        section="§12.5.1",
        kernel="SpeculativeMemoryPrefetcher, simulate_memory_budget",
        try_it_zh="把 lead_time_ms 缩短至 100 ms 并扫描 hit_rate=0.6..0.95，找出跨过 100 ms 预算红线的临界点。",
        try_it_en="Shorten lead_time_ms to 100 ms and sweep hit_rate=0.6..0.95 to find the 100 ms budget threshold.",
    ),
    ExerciseSpec(
        id="E12-17",
        tier=4,
        title_zh="4 层语音 QA 金字塔覆盖率与回馈词/打断混淆矩阵",
        title_en="Four-Tier Voice QA Coverage and Backchannel/Barge-In Confusion",
        equations=("Eq. 12-20",),
        epistemic="mechanistic_toy",
        fn=_run_e10_17,
        section="§12.5.2",
        kernel="evaluate_qa_pyramid_coverage, evaluate_backchannel_bargein_confusion",
        try_it_zh="在 [0.40, 0.70] 间以 0.05 步长扫描阈值，画出回馈词误停与真打断召回率的平衡准确率峰值。",
        try_it_en="Sweep threshold across [0.40, 0.70] in 0.05 steps to locate peak balanced accuracy.",
    ),
    ExerciseSpec(
        id="E12-18",
        tier=4,
        title_zh="边缘双声道立体声取证与独立能量裁判时钟",
        title_en="Edge Dual-Channel Stereo Forensics and Independent Referee Clock",
        equations=("Eq. 12-21",),
        epistemic="exact",
        fn=_run_e10_18,
        section="§12.5.2",
        kernel="analyze_dual_channel_stereo",
        try_it_zh="把 Agent 开声时刻从 1.46 s 推迟到 1.60 s，检查边缘盲区 edge_blindspot_ms 与服务端上报差值。",
        try_it_en="Delay Agent speaker onset from 1.46 s to 1.60 s and inspect the exposed edge_blindspot_ms.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch12",
        title_zh="第 12 章 · 语音智能体工程实战（V2V 延迟、传输失真、打断回滚与成本经济学）",
        title_en="Chapter 12: Voice Agent Engineering (V2V Latency, Transport DSP, Rollback & Unit Economics)",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Execute E12-01..E12-18 deterministically on CPU (<= 0.5 s)."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
