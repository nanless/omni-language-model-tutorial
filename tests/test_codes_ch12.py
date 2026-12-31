"""Independent unit tests for Chapter 12 Voice Agent latency, DSP/transport,
barge-in rollback, Gander TaskLedger generation fence, cost economics,
E12-01..E12-18 experiments, and deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch11.core.vad_eot_hangover import compute_bargein_rollback
from codes.chapters.ch12.chapter12_experiments import run_all_experiments
from codes.chapters.ch12.core.latency_simulator import (
    StageSpec,
    _generate_loss_mask,
    analytic_stage_sum_moments,
    apply_fft_bandpass,
    cascaded_cost_per_min,
    clause_chunker_latency_benefit,
    fricative_band_energy_ratio,
    hbm_bandwidth_concurrency_ceiling,
    log_spectral_distance_db,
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
    ActiveTask,
    GanderTaskLedger,
    NonBlockingToolScheduler,
    PlaybackSyncTracker,
    SpeculativeMemoryPrefetcher,
    WordTimestamp,
    analyze_dual_channel_stereo,
    evaluate_backchannel_bargein_confusion,
    evaluate_qa_pyramid_coverage,
    resolve_task_target,
    simulate_memory_budget,
    truncate_context_on_barge_in,
)
from codes.chapters.ch12.examples.generate_ch12_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    check_audio,
)


class TestChapter10LatencyTransportAndEconomics(unittest.TestCase):
    def test_v2v_lognormal_moments_and_deterministic_degenerate_limit(self):
        # Degenerate limit: sigma_ln = 0 -> zero variance, P50 == P95 == P99 == exact sum
        det_stages = [StageSpec("a", 30.0, 20.0, 0.0), StageSpec("b", 50.0, 40.0, 0.0)]
        sim_det = simulate_v2v_latency(det_stages, n_trials=500, seed=1)
        self.assertAlmostEqual(float(sim_det["p50_ms"]), 140.0, places=12)
        self.assertAlmostEqual(float(sim_det["p95_ms"]), 140.0, places=12)
        self.assertAlmostEqual(float(sim_det["std_ms"]), 0.0, places=12)

        # Analytical mean & variance of independent shifted log-normal sum vs large Monte Carlo
        stages = [
            StageSpec("s1", 20.0, 80.0, 0.4),
            StageSpec("s2", 40.0, 120.0, 0.5),
            StageSpec("s3", 10.0, 60.0, 0.3),
        ]
        # Independent closed-form check: E[f + m*exp(Z)] = f + m*exp(sigma^2/2)
        expected_mean = (
            20.0 + 80.0 * math.exp(0.08)
            + 40.0 + 120.0 * math.exp(0.125)
            + 10.0 + 60.0 * math.exp(0.045)
        )
        expected_var = (
            (80.0 ** 2) * (math.exp(0.16) - 1.0) * math.exp(0.16)
            + (120.0 ** 2) * (math.exp(0.25) - 1.0) * math.exp(0.25)
            + (60.0 ** 2) * (math.exp(0.09) - 1.0) * math.exp(0.09)
        )
        mom = analytic_stage_sum_moments(stages)
        self.assertAlmostEqual(mom["analytic_mean_ms"], expected_mean, places=10)
        self.assertAlmostEqual(mom["analytic_var_ms2"], expected_var, places=8)

        sim = simulate_v2v_latency(stages, n_trials=20000, seed=42)
        self.assertLess(abs(float(sim["mean_ms"]) - expected_mean), 3.0)
        self.assertGreater(float(sim["p95_ms"]), float(sim["sum_stage_medians_ms"]))
        self.assertGreater(float(sim["p99_ms"]), float(sim["p95_ms"]))

        # P0-09: correlated spike terms (+p_s * delta_s, +p_s*(1-p_s)*delta_s^2) in analytic mean/std
        p_s, delta_s = 0.20, 250.0
        sim_sp = simulate_v2v_latency(
            det_stages, n_trials=20000, seed=43,
            correlated_jitter_prob=p_s, correlated_spike_ms=delta_s,
        )
        self.assertAlmostEqual(float(sim_sp["analytic_mean_ms"]), 140.0 + p_s * delta_s, places=10)
        self.assertAlmostEqual(
            float(sim_sp["analytic_std_ms"]),
            math.sqrt(p_s * (1.0 - p_s) * (delta_s ** 2)),
            places=10,
        )
        self.assertLess(abs(float(sim_sp["mean_ms"]) - float(sim_sp["analytic_mean_ms"])), 4.0)
        self.assertLess(abs(float(sim_sp["std_ms"]) - float(sim_sp["analytic_std_ms"])), 4.0)

        # P0-08: _generate_loss_mask must terminate cleanly even when n_frames <= 4 or loss_rate >= 0.99
        for nf, lr in ((0, 0.5), (3, 0.8), (4, 0.9), (10, 0.99), (20, 1.0)):
            m_mask = _generate_loss_mask(nf, lr, burst_prob=0.5, seed=10)
            self.assertEqual(m_mask.size, nf)
            self.assertLessEqual(int(np.sum(m_mask)), max(0, nf - 4))

    def test_preemptive_generation_and_clause_chunking_identities(self):
        # Analytical check: p_resume = 0 masks min(lead, ttft) with compute mult = 1.0
        pg0 = preemptive_generation_savings(600.0, llm_ttft_ms=180.0, eager_lead_ms=250.0, false_resume_prob=0.0)
        self.assertAlmostEqual(pg0["expected_saved_ms"], 180.0, places=12)
        self.assertAlmostEqual(pg0["effective_v2v_ms"], 420.0, places=12)
        self.assertAlmostEqual(pg0["compute_multiplier"], 1.0, places=12)

        # p_resume = 1 saves 0 ms and incurs full speculative compute fraction
        pg1 = preemptive_generation_savings(600.0, llm_ttft_ms=180.0, eager_lead_ms=120.0, false_resume_prob=1.0, speculative_cost_fraction=0.7)
        self.assertAlmostEqual(pg1["expected_saved_ms"], 0.0, places=12)
        self.assertAlmostEqual(pg1["compute_multiplier"], 1.7, places=12)

        # Clause chunking analytical saving = (full - first) / wps * 1000
        cc = clause_chunker_latency_benefit(words_per_sec_llm=25.0, first_clause_words=5, full_sentence_words=15, tts_ttfb_ms=90.0)
        self.assertAlmostEqual(cc["ttfa_saved_ms"], 400.0, places=10)
        self.assertEqual(cc["seamless_handoff"], 1.0)

    def test_webrtc_vs_tcp_hol_and_dsp_plc_mulaw_aec_invariants(self):
        # Zero loss -> TCP has zero freeze events; 5% loss -> TCP p95 blows up far above WebRTC UDP
        net0 = simulate_webrtc_vs_tcp_hol(n_packets=500, loss_rate=0.0, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=7)
        net5 = simulate_webrtc_vs_tcp_hol(n_packets=1000, loss_rate=0.05, base_one_way_ms=40.0, jitter_buffer_ms=40.0, seed=7)
        self.assertEqual(net0["tcp_freeze_events"], 0.0)
        self.assertGreater(net5["tcp_p95_ms"], 2.0 * net5["webrtc_p95_ms"])
        self.assertGreater(net5["tcp_freeze_events"], 15.0)

        # Pure harmonic sine PLC: causal linear pitch extrapolation must strongly beat zero-fill
        sr = 16000
        t = np.arange(16000, dtype=np.float64) / sr
        sine = 0.6 * np.sin(2.0 * np.pi * 160.0 * t)
        z = simulate_packet_loss_plc(sine, sample_rate=sr, frame_ms=20.0, loss_rate=0.06, mode="zero", seed=9)
        p = simulate_packet_loss_plc(sine, sample_rate=sr, frame_ms=20.0, mode="linear_plc", loss_mask=z["loss_mask"])
        self.assertGreater(float(p["snr_db"]), float(z["snr_db"]) + 5.0)
        self.assertLess(float(p["boundary_click_mse"]), 0.1 * float(z["boundary_click_mse"]))
        self.assertLess(float(p["lsd_db"]), float(z["lsd_db"]))

        # Bandpass brick-wall removes >99.9% of 5.5 kHz tone at 3.4 kHz PSTN cutoff
        tone_hi = np.sin(2.0 * np.pi * 5500.0 * t)
        self.assertGreater(fricative_band_energy_ratio(tone_hi, sr), 0.99)
        filtered = apply_fft_bandpass(tone_hi, sr, 300.0, 3400.0)
        self.assertLess(float(np.sqrt(np.mean(filtered ** 2))), 1e-3)

        # ITU-T G.711 mu-law exact endpoints F(0)=0, F(+-1)=+-1 and low-level SQNR advantage
        self.assertAlmostEqual(float(mulaw_encode_decode(np.array([0.0]))[0]), 0.0, places=9)
        self.assertAlmostEqual(float(mulaw_encode_decode(np.array([1.0]))[0]), 1.0, places=9)
        self.assertAlmostEqual(float(mulaw_encode_decode(np.array([-1.0]))[0]), -1.0, places=9)
        soft = 0.02 * np.sin(2.0 * np.pi * 500.0 * t[:2000])
        self.assertGreater(sqnr_db(soft, mulaw_encode_decode(soft)), sqnr_db(soft, uniform_8bit_quantize(soft)) + 15.0)

        # AEC bleed & NLMS convergence
        far = 0.3 * np.sin(2.0 * np.pi * 300.0 * t[:8000])
        near = np.zeros_like(far)
        bleed = simulate_aec_echo_bleed(near, far, sample_rate=sr, echo_gain=0.45, aec_erle_db=0.0)
        clean = simulate_aec_echo_bleed(near, far, sample_rate=sr, echo_gain=0.45, aec_erle_db=24.0)
        self.assertGreater(float(bleed["false_barge_in_rate"]), 0.8)
        self.assertEqual(float(clean["false_barge_in_rate"]), 0.0)

        rng = np.random.default_rng(77)
        x_w = rng.standard_normal(4000) * 0.25
        h_r = np.zeros(32, dtype=np.float64)
        h_r[8], h_r[15] = 0.5, -0.25
        nlms = nlms_aec_convergence_sim(x_w, h_r, sample_rate=4000, filter_len=32, step_size=0.25, window_ms=250.0, ambient_noise_std=0.003, seed=78)
        self.assertGreater(float(nlms["final_erle_db"]), float(nlms["initial_erle_db"]) + 10.0)

    def test_quadratic_billing_closed_form_and_self_host_breakeven(self):
        # Analytical O(K^2) identity: resent audio history tokens == K*(K-1)/2 * (in + out)
        for k in (1, 5, 10, 25):
            res = s2s_quadratic_billing(n_turns=k, audio_in_tok_per_turn=120.0, audio_out_tok_per_turn=240.0, cache_enabled=True)
            expected_hist = k * (k - 1) / 2.0 * 360.0
            self.assertAlmostEqual(res["resent_audio_hist_tokens"], expected_hist, places=9)
            self.assertAlmostEqual(res["fresh_audio_in_tokens"], k * 120.0, places=9)

        # OpenAI canonical 5-min 10-turn verified hand-calculation:
        # Cached: 1200*32 + 16200*0.40 + 2400*64 + 1000*4 + 9000*0.40 + 400*24 = 215,680 / 1e6 = $0.21568 -> $0.043136/min
        oa_c = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=True)
        self.assertAlmostEqual(oa_c["total_call_usd"], 0.21568, places=6)
        self.assertAlmostEqual(oa_c["per_min_usd"], 0.043136, places=6)

        # Uncached: history jumps 80x from $0.00648 to $0.51840; text prompt $0.04 -> $0.7600 total -> $0.1520/min
        oa_u = s2s_quadratic_billing(n_turns=10, call_duration_min=5.0, cache_enabled=False)
        self.assertAlmostEqual(oa_u["total_call_usd"], 0.7600, places=6)
        self.assertAlmostEqual(oa_u["per_min_usd"], 0.1520, places=6)

        # Compression strictly reduces cost on long calls once context > trigger
        g_raw = s2s_quadratic_billing(
            n_turns=35, call_duration_min=17.5, audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
            audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0, cache_enabled=False,
        )
        g_cmp = s2s_quadratic_billing(
            n_turns=35, call_duration_min=17.5, audio_in_tok_per_turn=750.0, audio_out_tok_per_turn=300.0,
            audio_in_price_per_m=3.0, audio_cached_price_per_m=3.0, audio_out_price_per_m=12.0, cache_enabled=False,
            compression_trigger_tokens=20000.0, compression_window_tokens=8000.0,
        )
        self.assertLess(g_cmp["per_min_usd"], g_raw["per_min_usd"] * 0.75)

        # Self-host breakeven exact M* = F / (c_API - c_self)
        be = self_host_breakeven_minutes(api_per_min=0.035, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
        self.assertAlmostEqual(be["breakeven_monthly_minutes"], 15000.0 / 0.029, places=6)
        # No breakeven if API cheaper than variable self-host cost
        be_neg = self_host_breakeven_minutes(api_per_min=0.005, self_variable_per_min=0.006, monthly_ops_usd=15000.0)
        self.assertTrue(math.isinf(be_neg["breakeven_monthly_minutes"]))

        # Cascaded barge-in waste monotonically increases TTS cost
        c0 = cascaded_cost_per_min(barge_in_waste_ratio=0.0)
        c2 = cascaded_cost_per_min(barge_in_waste_ratio=0.25)
        self.assertAlmostEqual(c2["tts_per_min"], c0["tts_per_min"] * 1.25, places=12)

        # HBM bandwidth read time exact: 14.7 GB / (3350 * 0.65 GB/s) * 1000 ms
        hbm = hbm_bandwidth_concurrency_ceiling(hbm_bw_tb_s=3.35, model_weights_gb=14.7, bw_efficiency=0.65)
        self.assertAlmostEqual(hbm["single_weight_read_ms"], 1000.0 * 14.7 / (3350.0 * 0.65), places=10)
        self.assertGreater(
            self_host_gpu_unit_cost(k_max_streams=4.5, monthly_ops_usd=0.0, min_ha_nodes=1)["diurnal_compute_per_min"],
            self_host_gpu_unit_cost(k_max_streams=42.0, monthly_ops_usd=0.0, min_ha_nodes=1)["diurnal_compute_per_min"] * 8.0,
        )


class TestChapter10RollbackGanderMemoryAndQA(unittest.TestCase):
    def test_rollback_at_fractional_word_midpoint(self):
        span = ("confirmed", 1999.8, 2333.1)
        words = [WordTimestamp(*span)]
        for played, expected in ((2166.44, 0), (2166.45, 1), (2166.46, 1)):
            with self.subTest(played=played):
                ch11 = compute_bargein_rollback([span], bargein_ms=played, flush_delay_ms=0)
                ch12 = truncate_context_on_barge_in(words, played)
                self.assertEqual(ch11["heard_word_count"], expected)
                self.assertEqual(ch12["heard_word_count"], expected)
        for played, expected in ((2333.09, 0), (2333.1, 1)):
            full = truncate_context_on_barge_in(words, played, min_word_coverage=1.0)
            self.assertEqual(full["heard_word_count"], expected)
        for coverage in (0.0, 1.01, math.nan):
            with self.assertRaises(ValueError):
                truncate_context_on_barge_in(words, 2200, min_word_coverage=coverage)

    def test_waste_ratio_requires_an_audible_character(self):
        words = [WordTimestamp("hello", 0, 1000, "m1")]
        for mode in ("audio_end_ms", "twilio_mark"):
            unheard = truncate_context_on_barge_in(words, 0, mode=mode)
            self.assertEqual((unheard["chars_generated"], unheard["chars_heard"]), (5, 0))
            self.assertIsNone(unheard["tts_barge_in_waste_ratio"])
            heard = truncate_context_on_barge_in(words, 1000, mode=mode, acked_marks={"m1"})
            self.assertEqual(heard["tts_barge_in_waste_ratio"], 0.0)

    def test_callback_replay_cannot_revive_a_cleared_announcement(self):
        for policy, first in (("WHEN_IDLE", "queued_until_idle"), ("INTERRUPT", "announced_immediately"),
                              ("SILENT", "absorbed_silently")):
            with self.subTest(policy=policy):
                scheduler = NonBlockingToolScheduler()
                scheduler.agent_speaking = True
                scheduler.start_tool("t", "lookup", 0, scheduling=policy)
                self.assertEqual(scheduler.resolve_tool("t", 1, "ok"), first)
                self.assertEqual(scheduler.resolve_tool("t", 2, "retry"), "ignored_completed")
                self.assertEqual(len(scheduler.deferred_announcements), int(policy == "WHEN_IDLE"))
                scheduler.cancel_all_on_barge_in(3)
                self.assertEqual(scheduler.resolve_tool("t", 4, "retry"), "ignored_completed")
                self.assertFalse(scheduler.agent_speaking)
                self.assertFalse(scheduler.deferred_announcements)
                self.assertEqual(len(scheduler.silent_context_updates), int(policy == "SILENT"))
                with self.assertRaises(ValueError):
                    scheduler.start_tool("t", "lookup", 5)

    def test_permission_redirect_and_replay(self):
        ledger = GanderTaskLedger()
        tid = ledger.task_start("flight", "Tuesday")["task_id"]
        rec = ledger.tasks[tid]
        old = ledger.request_permission(tid, "Book Tuesday?", run_generation=1)
        ledger.task_send("flight", "Wednesday")
        self.assertEqual((rec.status, rec.pending_permission, rec.pending_permission_id), ("running", None, None))
        self.assertEqual(ledger.task_resolve("flight", resolution="approve")["status"], "no_pending_permission")
        with self.assertRaisesRegex(RuntimeError, "run_generation"):
            ledger.request_permission(tid, "Book Tuesday?")
        with self.assertRaises(RuntimeError):
            ledger.request_permission(tid, "Book Tuesday?", run_generation=1)
        self.assertEqual((rec.status, rec.pending_permission, rec.permission_count), ("running", None, 1))
        new = ledger.request_permission(tid, "Book Wednesday?", run_generation=2)
        with self.assertRaisesRegex(RuntimeError, "run_generation"):
            ledger.request_permission(tid, "Late Tuesday retry")
        self.assertEqual((rec.pending_permission, rec.pending_permission_id), ("Book Wednesday?", new))
        self.assertEqual(ledger.task_resolve("flight", resolution="deny", request_id=old)["status"], "stale_permission")
        self.assertEqual(ledger.task_resolve("flight", resolution="approve")["status"], "request_id_required")
        self.assertEqual(ledger.task_resolve("flight", resolution="approve", request_id=new)["status"], "approved")
        self.assertEqual(ledger.task_resolve("flight", resolution="deny", request_id=new)["status"], "no_pending_permission")
        later = ledger.request_permission(tid, "Add bags?", run_generation=2)
        self.assertEqual(ledger.task_resolve("flight", resolution="approve", request_id=new)["status"], "stale_permission")
        self.assertEqual(ledger.task_resolve("flight", resolution="deny", request_id=later)["status"], "denied_and_cancelled")

    def test_only_read_only_forks_deliver_while_permission_is_pending(self):
        ledger = GanderTaskLedger()
        tid = ledger.task_start("flight", "Tuesday")["task_id"]
        request = ledger.request_permission(tid, "Book?")
        fork = ledger.task_send("flight", "baggage", mode="fork")
        self.assertTrue(ledger.deliver_worker_result(tid, 1, "20 kg", is_fork=True, run_id=fork["run_id"])["accepted"])
        blocked = ledger.deliver_worker_result(tid, 1, "booked", event_id="done")
        self.assertEqual(blocked, {"accepted": False, "reason": "awaiting_permission"})
        self.assertEqual(ledger.tasks[tid].pending_permission_id, request)
        self.assertEqual(ledger.task_resolve("flight", resolution="approve", request_id=request)["status"], "approved")
        self.assertTrue(ledger.deliver_worker_result(tid, 1, "booked", event_id="done")["accepted"])
        second = ledger.task_start("flight", "Thursday")["task_id"]
        ledger.request_permission(second, "Book?")
        self.assertEqual(ledger.task_resolve("flight", resolution="approve", request_id=request)["status"], "stale_permission")
        self.assertEqual(ledger.task_resolve("flight", resolution="approve")["status"], "request_id_required")
        self.assertEqual(ledger.task_resolve("flight", resolution="cancel")["status"], "cancelled")
        self.assertIsNone(ledger.tasks[second].pending_permission_id)

    def test_barge_in_played_ms_and_twilio_mark_rollback(self):
        words = [
            WordTimestamp("one", 0.0, 400.0, mark_id="m0"),
            WordTimestamp("two", 400.0, 800.0, mark_id="m0"),
            WordTimestamp("three", 800.0, 1200.0, mark_id="m1"),
            WordTimestamp("four", 1200.0, 1600.0, mark_id="m1"),
        ]
        # At 1050 ms: words 0, 1 (100% heard) and word 2 (250/400 = 62.5% >= 50%) heard -> 3 words.
        # Twilio mark m0 ends at 800 ms (acked), m1 ends at 1600 ms (not acked) -> 2 words.
        tr = PlaybackSyncTracker(tts_rtf=0.2)
        self.assertAlmostEqual(tr.push_synthesized_words(words), 320.0, places=9)
        acked = tr.advance_playout(1050.0)
        self.assertEqual(acked, ["m0"])
        r_oa = tr.handle_barge_in(mode="audio_end_ms")
        r_tw = tr.handle_barge_in(mode="twilio_mark")
        self.assertEqual(r_oa["heard_text"], "one two three")
        self.assertEqual(r_oa["discarded_text"], "four")
        self.assertEqual(r_tw["heard_text"], "one two")
        self.assertIsNone(r_oa["rollback_phantom_words"])

        # Direct call at t=0 discards everything cleanly
        r0 = truncate_context_on_barge_in(words, played_ms=0.0, mode="audio_end_ms")
        self.assertEqual(r0["heard_word_count"], 0)
        self.assertEqual(r0["unheard_word_count"], 4)

    def test_nonblocking_tool_scheduler_and_gander_generation_fence(self):
        sched = NonBlockingToolScheduler()
        sched.agent_speaking = True
        sched.start_tool("t1", "slow_lookup", now_ms=0.0, scheduling="WHEN_IDLE", filler_threshold_ms=1000.0)
        self.assertEqual(sched.poll_filler(900.0), [])
        self.assertEqual(sched.poll_filler(1000.0), ["t1"])
        self.assertEqual(sched.poll_filler(1500.0), [])  # emits filler at most once
        self.assertEqual(sched.resolve_tool("t1", 1600.0, "ok"), "queued_until_idle")
        self.assertEqual(len(sched.finish_current_utterance(1800.0)), 1)

        # Barge-in cancels in-flight tool and prevents late delivery
        sched.start_tool("t2", "db", now_ms=2000.0, scheduling="INTERRUPT")
        self.assertEqual(sched.cancel_all_on_barge_in(2100.0), 1)
        self.assertEqual(sched.resolve_tool("t2", 2500.0, "late"), "ignored_cancelled")

        # Gander target resolution semantics (exact, sole omitted, ambiguous, recent terminal, all)
        a1 = ActiveTask("task_1", "hotel")
        a2 = ActiveTask("task_2", "flight")
        self.assertEqual(resolve_task_target("change", None, [a1]).task_id, "task_1")
        self.assertEqual(resolve_task_target("change", None, [a1, a2]).kind, "ambiguous")
        self.assertEqual(resolve_task_target("stop", "all", [a1, a2]).kind, "all")
        self.assertEqual(resolve_task_target("change", "missing", [a1]).kind, "no_such_task")
        rec_out = resolve_task_target("reply", "hotel", [a2], recent=[a1])
        self.assertEqual(rec_out.kind, "target")
        self.assertTrue(rec_out.terminal)

        # Gander TaskLedger generation fence invariants
        ledger = GanderTaskLedger()
        tid = str(ledger.task_start("deploy", "Deploy v1")["task_id"])
        # Fork keeps gen=1
        f = ledger.task_send("deploy", "Check cluster health", mode="fork")
        self.assertEqual(f["generation"], 1)
        # Main bumps gen 1 -> 2
        m = ledger.task_send("deploy", "Switch target to v2", mode="main")
        self.assertEqual(m["generation"], 2)
        # Stale gen=1 blocked; fork side result allowed; gen=2 accepted
        self.assertFalse(ledger.deliver_worker_result(tid, 1, "v1 done")["accepted"])
        self.assertTrue(ledger.deliver_worker_result(tid, 1, "cluster green", is_final=False, is_fork=True)["accepted"])
        # Permission gate + cancel fence
        with self.assertRaisesRegex(RuntimeError, "run_generation"):
            ledger.request_permission(tid, "Approve v1?")
        self.assertEqual(ledger.task_resolve("deploy", resolution="approve")["status"], "no_pending_permission")
        ledger.request_permission(tid, "Approve prod rollout?", run_generation=m["generation"])
        self.assertEqual(ledger.task_resolve("deploy", resolution="approve")["status"], "approved")
        self.assertEqual(ledger.task_resolve("deploy", resolution="cancel")["status"], "cancelled")
        # Late gen=2 result after cancel MUST also be fenced
        self.assertFalse(ledger.deliver_worker_result(tid, 2, "v2 done")["accepted"])

        # P1-16: task_send / task_resolve MUST reject already-terminal tasks and keep recent_terminal deduplicated
        gen_after_cancel = ledger.tasks[tid].current_generation
        rej_send = ledger.task_send("deploy", "steer cancelled task", mode="main")
        self.assertEqual(rej_send["status"], "task_terminal")
        self.assertEqual(ledger.tasks[tid].status, "cancelled")
        self.assertEqual(ledger.tasks[tid].current_generation, gen_after_cancel)

        rej_approve = ledger.task_resolve("deploy", resolution="approve")
        self.assertEqual(rej_approve["status"], "task_terminal")
        self.assertEqual(ledger.tasks[tid].status, "cancelled")

        rej_cancel_again = ledger.task_resolve("deploy", resolution="cancel")
        self.assertEqual(rej_cancel_again["status"], "task_terminal")
        self.assertEqual([t.task_id for t in ledger.recent_terminal].count(tid), 1)

        # Also test completed task cannot be steered/resolved and is not duplicated in recent_terminal
        tid2 = str(ledger.task_start("report", "Build Q4 report")["task_id"])
        self.assertTrue(ledger.deliver_worker_result(tid2, 1, "done", is_final=True)["accepted"])
        self.assertEqual(ledger.tasks[tid2].status, "completed")
        self.assertEqual(ledger.task_send("report", "edit completed")["status"], "task_terminal")
        self.assertEqual(ledger.task_resolve("report", resolution="cancel")["status"], "task_terminal")
        self.assertEqual([t.task_id for t in ledger.recent_terminal].count(tid2), 1)

    def test_speculative_memory_prefetch_qa_and_dual_channel_referee(self):
        pref = SpeculativeMemoryPrefetcher(query_latency_ms=160.0, ram_hit_read_ms=1.0)
        # Exact closed-form: hit_rate=1.0, lead=400 >= 160 -> wait == ram_hit_read_ms == 1.0
        self.assertAlmostEqual(pref.analytical_effective_wait(400.0, 1.0)["expected_wait_ms"], 1.0, places=12)
        # hit_rate=0.0 -> wait == full sync query == 160.0
        self.assertAlmostEqual(pref.analytical_effective_wait(400.0, 0.0)["expected_wait_ms"], 160.0, places=12)
        # hit_rate=0.75, lead=100 -> 0.75*60 + 0.25*160 = 85.0 ms
        self.assertAlmostEqual(pref.analytical_effective_wait(100.0, 0.75)["expected_wait_ms"], 85.0, places=12)

        mc = simulate_memory_budget(query_median_ms=155.0, lead_time_ms=450.0, hit_rate=0.90, n_turns=2000, seed=11)
        self.assertAlmostEqual(mc["prefetch_p50_ms"], 1.0, places=6)
        self.assertGreater(mc["under_100ms_rate"], 0.85)

        # QA pyramid strict monotonicity
        cov = evaluate_qa_pyramid_coverage()["coverage_pct"]
        self.assertLess(cov["tier1_text_unit"], cov["tier2_local_audio_ci"])
        self.assertLess(cov["tier2_local_audio_ci"], cov["tier3_caller_sim"])
        self.assertEqual(cov["tier4_edge_stereo_replay"], 100.0)

        cm = evaluate_backchannel_bargein_confusion([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], threshold=0.5)
        self.assertEqual(cm["backchannel_false_stop_rate"], 0.0)
        self.assertEqual(cm["bargein_true_stop_rate"], 1.0)
        self.assertEqual(cm["balanced_accuracy"], 1.0)

        # Dual-channel stereo exact geometry check
        sr = 8000
        u = np.zeros(2 * sr, dtype=np.float64)
        a = np.zeros(2 * sr, dtype=np.float64)
        t = np.arange(2 * sr, dtype=np.float64) / sr
        u[int(0.10 * sr) : int(0.50 * sr)] = 0.2 * np.sin(2.0 * np.pi * 200.0 * t[int(0.10 * sr) : int(0.50 * sr)])
        a[int(0.85 * sr) : int(1.40 * sr)] = 0.2 * np.sin(2.0 * np.pi * 300.0 * t[int(0.85 * sr) : int(1.40 * sr)])
        u[int(1.20 * sr) : int(1.70 * sr)] = 0.2 * np.sin(2.0 * np.pi * 200.0 * t[int(1.20 * sr) : int(1.70 * sr)])
        st = analyze_dual_channel_stereo(u, a, sample_rate=sr, hop_ms=10.0, server_reported_v2v_ms=260.0)
        self.assertAlmostEqual(float(st["true_v2v_ms"]), 350.0, places=6)
        self.assertAlmostEqual(float(st["edge_blindspot_ms"]), 90.0, places=6)
        self.assertAlmostEqual(float(st["barge_in_stop_ms"]), 200.0, places=6)
        self.assertAlmostEqual(float(st["double_talk_overlap_ms"]), 200.0, places=6)


class TestChapter10ExperimentsAndAudioAssets(unittest.TestCase):
    def test_all_18_experiments_fast_and_complete(self):
        t0 = time.perf_counter()
        results = run_all_experiments()
        elapsed = time.perf_counter() - t0
        expected_ids = [f"E10-{i:02d}" for i in range(1, 19)]
        self.assertEqual(list(results.keys()), expected_ids)
        self.assertLessEqual(elapsed, 5.0, f"Chapter 12 experiments exceeded 5.0 s budget: {elapsed:.3f} s")

        # Key verified numerical assertions
        self.assertGreater(results["E10-02"]["cascade_p95_ms"], results["E10-01"]["cascade_typical_sum_p50_ms"])
        self.assertGreater(results["E10-04"]["p95_blowup_5pct_x"], 2.5)
        self.assertGreater(results["E10-05"]["snr_gain_db"], 0.5)
        self.assertLess(results["E10-05"]["linear_plc_lsd_db"], results["E10-05"]["zero_lsd_db"])
        self.assertEqual(results["E10-06"]["pstn_cvsd_3k4_survival_pct"], 0.0)
        self.assertGreater(results["E10-07"]["soft_mulaw_advantage_db"], 15.0)
        self.assertEqual(results["E10-08"]["aec3_22db_false_bargein_pct"], 0.0)
        self.assertEqual(results["E10-09"]["rollback_phantom_words"], 0)
        self.assertFalse(results["E10-11"]["stale_gen1_accepted"])
        self.assertTrue(results["E10-11"]["fresh_gen2_accepted"])
        # Eq. 12-1 accounting: N_t is model-chosen; no fixed text-to-speech ratio.
        self.assertEqual(results["E10-11"]["chunk_count"], 10)
        self.assertEqual(results["E10-11"]["chunk_listen_count"], 4)
        self.assertEqual(results["E10-11"]["chunk_speak_count"], 5)
        self.assertEqual(results["E10-11"]["chunk_interrupt_count"], 1)
        self.assertEqual(results["E10-11"]["chunk_text_tokens_total"], 39)
        self.assertEqual(results["E10-11"]["chunk_zero_text_count"], 5)
        self.assertGreater(results["E10-13"]["surge_10t_multiplier"], 3.4)
        # Non-tautological closed-form invariants for 20-turn 10-min head-to-head:
        # Gemini 4 Live resent history = 20*19/2 * 750 = 142,500 tok + 7,500 fresh in = 150,000 in @ $3/M ($0.45) + 7,500 out @ $12/M ($0.09)
        self.assertAlmostEqual(
            results["E10-13"]["gem4_live_20t_total_usd"],
            (150_000 * 3.0 + 7_500 * 12.0) / 1e6,
            places=4,
        )
        self.assertLess(
            results["E10-13"]["gpt_live_20t_cached_per_min"],
            results["E10-13"]["gpt_live_20t_uncached_per_min"],
        )
        self.assertLess(
            results["E10-13"]["gem4_live_20t_per_min"],
            results["E10-13"]["gpt_live_20t_cached_per_min"],
        )
        self.assertAlmostEqual(
            results["E10-13"]["gpt_live_11_allin_cached_per_min"],
            results["E10-13"]["gpt_live_11_frontend_active_per_min"]
            + results["E10-13"]["gpt_live_11_backend_cached_per_min"],
            places=6,
        )
        self.assertGreater(results["E10-14"]["compression_savings_40t_pct"], 25.0)
        self.assertAlmostEqual(results["E10-14"]["video_1fps_surcharge_per_min"], 0.0231, places=4)
        self.assertLess(results["E10-16"]["eff_wait_hit85_ms"], 50.0)
        self.assertAlmostEqual(results["E10-18"]["edge_blindspot_ms"], 110.0, places=6)

    def test_audio_manifest_shared_gain_and_check_mode(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch12")
        names = tuple(f["filename"] for f in manifest["files"])
        self.assertEqual(names, EXPECTED_WAVS)

        # Single shared explicit export gain across the entire comparison group
        gains = {f["export_gain"] for f in manifest["files"]}
        self.assertEqual(len(gains), 1)
        diag = manifest["diagnostics"]
        self.assertGreater(diag["plc_snr_gain_db"], 2.0)
        self.assertGreater(diag["plc_click_reduction_pct"], 85.0)
        self.assertEqual(diag["pstn_fricative_survival_pct"], 0.0)
        self.assertGreater(diag["aec_bleed_false_barge_in_rate"], 0.70)


if __name__ == "__main__":
    unittest.main()
