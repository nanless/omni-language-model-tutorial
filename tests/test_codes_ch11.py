"""Independent unit tests for Chapter 11 zero-GPU full-duplex dialogue cores,
VAD/EOT/hangover/AEC/rollback mechanics, E11-01..E11-18 experiments, and
10 deterministic stereo (Ch0=User, Ch1=System) WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import wave
import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch11.chapter11_experiments import run_all_experiments
from codes.chapters.ch11.core.duplex_state_machine import (
    DuplexFSM,
    DuplexFSMConfig,
    DuplexState,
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
from codes.chapters.ch11.core.vad_eot_hangover import (
    _compute_roc_auc,
    adaptive_eot_timeout_ms,
    classify_overlap_event,
    compute_bargein_rollback,
    compute_frame_vad_features,
    evaluate_vad_vs_eot_roc,
    nlms_aec_cancel,
    semantic_eot_decision,
    simulate_echo_self_interruption,
    speculative_eot_expected_cost,
    vad_hysteresis_hangover,
)
from codes.chapters.ch11.examples.generate_ch11_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    SAMPLE_RATE,
    check_audio,
)


class TestChapter09DuplexStateMachineCore(unittest.TestCase):
    def test_wait_budget_includes_first_silent_frame(self):
        for budget, commit_frame in ((0, 1), (1, 1), (2, 2), (3, 3), (8, 8)):
            with self.subTest(budget=budget):
                fsm = DuplexFSM(DuplexFSMConfig(max_wait_frames=budget))
                fsm.step(p_usr_vad=1.0)
                states = [fsm.step(p_usr_vad=0.0, p_eot=0.1)["state"] for _ in range(commit_frame)]
                self.assertEqual(states, ["WAIT"] * (commit_frame - 1) + ["SPEAK"])

    def test_anticipatory_planning_margin_and_human_trp_distribution(self):
        # Closed-form identity: required_lead = T_plan + T_init - Delta_TRP
        m = anticipatory_planning_margin(planning_ms=600.0, modal_trp_gap_ms=200.0, articulatory_init_ms=50.0)
        self.assertAlmostEqual(m["required_anticipatory_lead_ms"], 450.0, places=12)
        self.assertAlmostEqual(m["reactive_only_min_gap_ms"], 650.0, places=12)

        stats = simulate_human_trp_gap_stats(n_turns=3000, seed=901)
        # Modal peak clusters near Stivers et al. ~200 ms universal window
        self.assertGreaterEqual(stats["mode_ms"], 140.0)
        self.assertLessEqual(stats["mode_ms"], 260.0)
        self.assertGreater(stats["overlap_frac"], 0.05)
        self.assertGreater(stats["within_0_400ms_frac"], 0.65)

    def test_five_state_fsm_transitions_and_naive_vad_failure(self):
        fsm = DuplexFSM(DuplexFSMConfig(bargein_confirm_frames=2, max_wait_frames=5))
        self.assertEqual(fsm.state, DuplexState.IDLE)
        # IDLE -> LISTEN -> WAIT (low EOT hesitation) -> LISTEN (resumed)
        r1 = fsm.step(p_usr_vad=0.90, p_eot=0.10)
        self.assertEqual(r1["state"], "LISTEN")
        r2 = fsm.step(p_usr_vad=0.10, p_eot=0.20)
        self.assertEqual(r2["state"], "WAIT")
        self.assertFalse(r2["system_speaking"])
        r3 = fsm.step(p_usr_vad=0.85, p_eot=0.20)
        self.assertEqual(r3["state"], "LISTEN")
        # High EOT -> SPEAK -> brief low-intent overlap -> DUAL -> backchannel through -> SPEAK
        r4 = fsm.step(p_usr_vad=0.05, p_eot=0.90, sys_turn_frames=10)
        self.assertEqual(r4["state"], "SPEAK")
        r5 = fsm.step(p_usr_vad=0.80, p_int=0.15)
        self.assertEqual(r5["state"], "DUAL")
        self.assertTrue(r5["system_speaking"])
        r6 = fsm.step(p_usr_vad=0.05, p_int=0.0)
        self.assertEqual(r6["state"], "SPEAK")
        self.assertEqual(r6["action"], "BACKCHANNEL_THROUGH_RESUME")
        # Strong persistent barge-in -> DUAL (1st frame) -> LISTEN (2nd frame yield)
        r7 = fsm.step(p_usr_vad=0.92, p_int=0.85)
        self.assertEqual(r7["state"], "DUAL")
        r8 = fsm.step(p_usr_vad=0.92, p_int=0.85)
        self.assertEqual(r8["state"], "LISTEN")
        self.assertEqual(r8["action"], "BARGE_IN_YIELD_AND_ROLLBACK")
        self.assertFalse(r8["system_speaking"])

    def test_fsm_eq9_3_degenerate_limit_eq9_4_last_frame_and_false_halt_accounting(self):
        # Eq. (11-3) degenerate limit: max_wait_frames=0 + bargein_confirm_frames=1 + thresh=0.0
        # eliminates WAIT and DUAL completely, and false backchannel halts are counted!
        cfg_deg = DuplexFSMConfig(
            max_wait_frames=0,
            bargein_confirm_frames=1,
            bargein_intent_thresh=0.0,
            naive_vad_only=False,
        )
        frames = [
            {"p_usr_vad": 0.90, "p_eot": 0.10, "p_int": 0.0, "event_tag": "usr_speech"},
            {"p_usr_vad": 0.10, "p_eot": 0.20, "p_int": 0.0, "event_tag": "hesitation_pause", "sys_turn_frames": 6},
            {"p_usr_vad": 0.85, "p_eot": 0.0, "p_int": 0.15, "event_tag": "user_backchannel"},
        ]
        tr = run_duplex_fsm_trace(frames, cfg_deg)
        self.assertNotIn("WAIT", tr["summary"]["visited_states"])
        self.assertNotIn("DUAL", tr["summary"]["visited_states"])
        self.assertEqual(tr["summary"]["premature_takeovers"], 1)
        self.assertEqual(tr["summary"]["false_backchannel_halts"], 1)

        # Eq. (11-4): SPEAK with system_remaining_frames == 1 transitions to LISTEN (never DUAL) on user overlap
        fsm = DuplexFSM(DuplexFSMConfig(bargein_confirm_frames=2, bargein_intent_thresh=0.60))
        fsm.step(p_usr_vad=0.90, p_eot=0.10)  # IDLE -> LISTEN
        r_spk = fsm.step(p_usr_vad=0.05, p_eot=0.95, sys_turn_frames=1)  # LISTEN -> SPEAK (remaining=1)
        self.assertEqual(r_spk["state"], "SPEAK")
        r_end = fsm.step(p_usr_vad=0.85, p_int=0.10)  # user backchannels on system's final frame
        self.assertEqual(r_end["state"], "LISTEN")
        self.assertEqual(r_end["action"], "SPEAK_ENDED_YIELD_LISTEN")
        self.assertFalse(r_end["system_speaking"])

    def test_moshi_latency_formula_and_rq_chain_rule(self):
        # Closed form: frame_ms = 1000 / 12.5 = 80 ms; (1 + Delta_a) * 80 ms
        m1 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=1, compute_overhead_ms=40.0)
        m2 = moshi_dual_stream_latency(12.5, acoustic_delay_steps=2, compute_overhead_ms=40.0)
        self.assertAlmostEqual(m1["frame_ms"], 80.0, places=12)
        self.assertAlmostEqual(m1["theoretical_latency_ms"], 160.0, places=12)
        self.assertAlmostEqual(m1["practical_latency_ms"], 200.0, places=12)
        self.assertAlmostEqual(m2["theoretical_latency_ms"], 240.0, places=12)
        self.assertAlmostEqual(m1["single_stream_kbps"], 1.1, places=12)
        self.assertEqual(m1["total_parallel_streams"], 17)

        rng = np.random.default_rng(77)
        rq = moshi_rq_step_probabilities(
            rng.standard_normal(12),
            rng.standard_normal((8, 12)),
            rng.standard_normal((4, 6, 6)),
            rng.standard_normal((4, 8, 6)),
            sampled_text=2,
            sampled_sys_codes=[0, 3, 1, 5],
        )
        self.assertAlmostEqual(
            rq["joint_logprob"],
            rq["text_logprob"] + sum(rq["per_codebook_logprobs"]),
            places=6,
        )
        self.assertLessEqual(rq["joint_prob"], 1.0)
        self.assertGreater(rq["joint_prob"], 0.0)

    def test_personaplex_kv_pinning_and_440hz_sentinel(self):
        kv = personaplex_kv_pinning_attention(n_prompt=16, window_capacity=64, total_steps=200, d_head=32, seed=911)
        # Before window overflows (step 24 < 64), FIFO and pinned are strictly identical
        self.assertAlmostEqual(kv["fifo_prompt_attn_mass"][0], kv["pinned_prompt_attn_mass"][0], places=12)
        # After window overflows (step >= 64), FIFO drops prompt attention mass to exact 0.0
        self.assertAlmostEqual(kv["fifo_prompt_attn_mass"][-1], 0.0, places=12)
        # Pinned attention sink maintains strong prompt mass and persona cosine alignment
        self.assertGreater(kv["pinned_prompt_attn_mass"][-1], 0.15)
        self.assertGreater(kv["pinned_persona_cosine"][-1], 0.70)
        self.assertLess(kv["fifo_persona_cosine"][-1], 0.30)

        sep = personaplex_440hz_sentinel_separation(sample_rate=16000, duration_s=0.32, sentinel_hz=440.0)
        self.assertGreater(sep["sentinel_440hz_concentration"], 0.98)
        self.assertLess(sep["silence_440hz_concentration"], 0.05)
        self.assertLess(sep["speech_440hz_concentration"], 0.05)
        self.assertGreater(sep["premature_speak_prob_silence"], 0.75)
        self.assertLess(sep["premature_speak_prob_440hz"], 0.01)

    def test_minicpm_tdm_syncllm_freeze_omni_and_voicechat(self):
        # Closed-form TDM token accounting: (64 + 10 + 2) = 76 perception tokens/slice
        tdm = minicpm_tdm_schedule(n_slices=4, speak_decisions=[0, 1, 0, 1])
        self.assertEqual(tdm["perception_tokens_per_slice"], 76)
        # 4 slices * 76 + 4 gate tokens + 2 speaking slices * 5 text tokens = 304 + 4 + 10 = 318
        self.assertEqual(tdm["total_llm_kv_tokens"], 318)
        self.assertEqual(tdm["total_fsq_speech_tokens"], 50)

        # SyncLLM closed-form RTT threshold: 2 * (L_a * chunk_ms - infer_ms)
        s1 = syncllm_chunk_lookahead_schedule(chunk_ms=200.0, lookahead_chunks=1, infer_ms=50.0, rtt_ms_list=(100.0, 300.0, 400.0))
        self.assertAlmostEqual(s1["max_zero_stall_rtt_ms"], 300.0, places=12)
        self.assertTrue(s1["evaluations"][0]["glitch_free"])
        self.assertTrue(s1["evaluations"][1]["glitch_free"])
        self.assertFalse(s1["evaluations"][2]["glitch_free"])
        self.assertAlmostEqual(s1["evaluations"][2]["underrun_stall_ms"], 50.0, places=12)

        # Freeze-Omni L1 zero gradient on LLM backbone
        l1 = freeze_omni_l1_gate(np.eye(3), np.eye(3) * 3.0, np.zeros(3))
        self.assertEqual(l1["predicted_ids"], [0, 1, 2])
        self.assertEqual(l1["llm_backbone_grad_norm"], 0.0)

        # VoiceChat parallel tool channel strictly cuts dead air whenever on-hold > 0
        vc = voicechat_parallel_tool_timeline(tool_exec_ms=1000.0, onhold_phrase_ms=800.0, tts_first_pkt_ms=200.0)
        self.assertAlmostEqual(vc["serial_dead_air_ms"], 1200.0, places=12)
        self.assertAlmostEqual(vc["parallel_total_dead_air_ms"], 400.0, places=12)
        self.assertAlmostEqual(vc["saved_dead_air_ms"], 800.0, places=12)

    def test_ctmc_exact_analytical_two_state_and_four_state_invariants(self):
        # Analytical 2-state symmetric CTMC: Q = [[-a, a], [b, -b]]
        # Closed-form solution from p(0) = [1, 0]:
        #   p_0(t) = b/(a+b) + a/(a+b) * exp(-(a+b)*t)
        a, b, t_val = 2.5, 1.5, 0.4
        q2 = np.array([[-a, a], [b, -b]], dtype=np.float64)
        res2 = ctmc_turn_hazard_evolution(q2, p0=[1.0, 0.0], horizons_s=(t_val,))
        p0_exact = (b + a * math.exp(-(a + b) * t_val)) / (a + b)
        self.assertAlmostEqual(res2["trajectories"]["0.40s"][0], p0_exact, places=6)
        self.assertAlmostEqual(res2["holding_times_s"][0], 1.0 / a, places=6)
        self.assertLess(res2["max_conservation_err"], 1e-13)
        self.assertLess(res2["max_kolmogorov_ode_err"], 1e-8)

        # Invalid generator (rows do not sum to 0) must raise ValueError
        with self.assertRaises(ValueError):
            ctmc_turn_hazard_evolution(np.array([[-1.0, 0.5], [1.0, -1.0]]), [1.0, 0.0])

    def test_jsd_fdb_metrics_and_vap_conservation(self):
        # JSD bounds: 0 for identical distributions, 1 for disjoint supports (base 2)
        self.assertAlmostEqual(jensen_shannon_divergence([0.3, 0.7], [0.3, 0.7]), 0.0, places=12)
        self.assertAlmostEqual(jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]), 1.0, places=12)

        m = compute_fdb_metrics(
            pause_takeovers=[0, 1, 0, 0],
            bc_takeovers=[0, 0],
            bc_emitted_hist=[0.5, 0.5],
            bc_human_hist=[0.5, 0.5],
            smooth_taken=[1, 1, 1, 0],
            smooth_latencies_s=[0.2, 0.3, 0.4],
            interrupt_yielded=[1, 1],
            interrupt_latencies_s=[0.3, 0.5],
            bc_resumed_v15=[1, 1, 0, 1],
        )
        self.assertAlmostEqual(m["pause_tor"], 0.25, places=12)
        self.assertAlmostEqual(m["smooth_turn_tor"], 0.75, places=12)
        self.assertAlmostEqual(m["smooth_turn_latency_s"], 0.3, places=12)
        self.assertAlmostEqual(m["bc_resumption_v15_pct"], 75.0, places=12)

        # VAP probability conservation across arbitrary logits
        rng = np.random.default_rng(918)
        vap = vap_projection_probabilities(rng.standard_normal(256))
        self.assertAlmostEqual(vap["prob_conservation"], 1.0, places=11)


class TestChapter09VadEotHangoverAndAec(unittest.TestCase):
    def test_vad_hysteresis_and_adaptive_eot_limits(self):
        # Short 2-frame dip should be bridged by hangover >= 3, split by hangover = 1
        seq = [0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1]
        r_short = vad_hysteresis_hangover(seq, hangover_frames=1, hop_ms=20.0)
        r_long = vad_hysteresis_hangover(seq, hangover_frames=3, hop_ms=20.0)
        self.assertEqual(r_short["n_endpoints"], 2)
        self.assertEqual(r_long["n_endpoints"], 1)
        self.assertAlmostEqual(r_long["hangover_tax_ms"], 60.0, places=12)

        # Adaptive EOT exact endpoints
        self.assertAlmostEqual(adaptive_eot_timeout_ms(1.0, tau_min_ms=180.0, tau_max_ms=1200.0), 180.0, places=12)
        self.assertAlmostEqual(adaptive_eot_timeout_ms(0.0, tau_min_ms=180.0, tau_max_ms=1200.0), 1200.0, places=12)
        dec = semantic_eot_decision(silence_ms=300.0, p_sem=1.0, p_pros=1.0, tau_min_ms=180.0, tau_max_ms=1200.0)
        self.assertTrue(dec["trigger_eot"])
        self.assertAlmostEqual(dec["margin_ms"], 120.0, places=12)

        roc = evaluate_vad_vs_eot_roc(n_samples=300, seed=903)
        self.assertGreater(roc["auc_semantic_eot"], roc["auc_acoustic_vad"] + 0.25)
        self.assertLess(roc["eot_false_cutoff_rate"], roc["vad_400ms_false_cutoff_rate"])

        # Tie-safe mid-rank ROC AUC: constant scores yield exact 0.5 regardless of label order
        y_ord1 = np.array([1, 1, 1, 0, 0, 0])
        y_ord2 = np.array([0, 0, 0, 1, 1, 1])
        s_const = np.full(6, 0.5)
        _, _, auc1 = _compute_roc_auc(y_ord1, s_const)
        _, _, auc2 = _compute_roc_auc(y_ord2, s_const)
        self.assertAlmostEqual(auc1, 0.5, places=12)
        self.assertAlmostEqual(auc2, 0.5, places=12)
        # Partial ties: scores [0.9, 0.5, 0.5, 0.1] with labels [1, 0, 1, 0] -> U = (2 + 1.5) / 4 = 0.875
        _, _, auc_tie = _compute_roc_auc(np.array([1, 0, 1, 0]), np.array([0.9, 0.5, 0.5, 0.1]))
        _, _, auc_tie_perm = _compute_roc_auc(np.array([1, 1, 0, 0]), np.array([0.9, 0.5, 0.5, 0.1]))
        self.assertAlmostEqual(auc_tie, 0.875, places=12)
        self.assertAlmostEqual(auc_tie_perm, 0.875, places=12)

    def test_speculative_eot_overlap_classifier_aec_and_rollback(self):
        # Closed-form speculative EOT check
        sp = speculative_eot_expected_cost(
            p_hit=0.75, eot_confirm_extra_ms=160.0, llm_ttft_ms=200.0,
            speculative_tokens_before_cancel=10, normal_turn_tokens=50,
        )
        self.assertAlmostEqual(sp["expected_latency_saved_ms"], 120.0, places=12)
        self.assertAlmostEqual(sp["wasted_compute_pct"], 5.0, places=12)

        # 4-class overlap separation
        self.assertEqual(
            classify_overlap_event(duration_ms=200, onset_slope_db_per_100ms=20, p_lexical_backchannel=0.0, snr_db=15, harmonicity=0.1)["label"],
            "ambient_noise",
        )
        self.assertEqual(
            classify_overlap_event(duration_ms=800, onset_slope_db_per_100ms=12, p_lexical_backchannel=0.1, snr_db=0.5, harmonicity=0.8)["label"],
            "side_talk",
        )
        self.assertEqual(
            classify_overlap_event(duration_ms=260, onset_slope_db_per_100ms=7, p_lexical_backchannel=0.95, snr_db=14, harmonicity=0.8)["label"],
            "backchannel",
        )
        self.assertEqual(
            classify_overlap_event(duration_ms=550, onset_slope_db_per_100ms=19, p_lexical_backchannel=0.05, snr_db=16, harmonicity=0.85)["label"],
            "barge_in",
        )

        # NLMS AEC exact echo cancellation on synthetic white far-end + 1-tap delay
        rng = np.random.default_rng(707)
        x_far = rng.standard_normal(4000) * 0.4
        y_echo = np.zeros_like(x_far)
        y_echo[10:] = 0.5 * x_far[:-10]
        aec = nlms_aec_cancel(y_echo, x_far, filter_len=32, mu=0.6, eps=1e-4)
        erle = 10.0 * math.log10(np.mean(y_echo[1500:] ** 2) / (np.mean(aec["residual"][1500:] ** 2) + 1e-18))
        self.assertGreater(erle, 40.0)
        self.assertAlmostEqual(float(aec["weights"][10]), 0.5, places=2)

        # Full speech-like self-interruption simulation
        sim = simulate_echo_self_interruption(seed=907)
        self.assertGreater(sim["erle_db"], 20.0)
        self.assertGreater(sim["raw_false_self_interrupt_frames"], 15)
        self.assertEqual(sim["aec_false_self_interrupt_frames"], 0)
        self.assertGreater(sim["aec_true_bargein_detected_frames"], 8)

        # Heard-prefix rollback accuracy
        words = [("one", 0.0, 400.0), ("two", 400.0, 900.0), ("three", 900.0, 1500.0), ("four", 1500.0, 2000.0)]
        rb = compute_bargein_rollback(words, bargein_ms=700.0, flush_delay_ms=100.0, tts_rtf=0.2)
        self.assertAlmostEqual(rb["audio_end_ms"], 800.0, places=12)
        self.assertEqual(rb["heard_word_count"], 2)
        self.assertEqual(rb["phantom_unplayed_word_count"], 2)
        self.assertEqual(rb["heard_prefix"], "one two")


class TestChapter09ExperimentsAndStereoAudio(unittest.TestCase):
    def test_all_18_experiments_complete_fast_and_pass_checks(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 18)
        for i in range(1, 19):
            self.assertIn(f"E11-{i:02d}", res)
        self.assertLess(elapsed, 2.0)

        # Key cross-experiment sanity assertions
        self.assertEqual(res["E11-05"]["full_visited_states"], ["DUAL", "IDLE", "LISTEN", "SPEAK", "WAIT"])
        self.assertEqual(res["E11-05"]["full_premature_takeovers"], 0)
        self.assertGreater(res["E11-05"]["naive_premature_takeovers"], 0)
        self.assertEqual(res["E11-10"]["chain_rule_residual"], 0.0)
        self.assertLess(res["E11-17"]["max_conservation_err"], 1e-12)
        self.assertAlmostEqual(res["E11-18"]["vap_prob_conservation"], 1.0, places=11)

    def test_stereo_audio_manifest_and_physical_channel_properties(self):
        # Exact deterministic SHA-256 + metadata verification via io_contracts
        check_audio(AUDIO_DIR)

        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch11")
        self.assertEqual(manifest["channels"], 2)
        self.assertEqual(manifest["channel_layout"], "Ch0=User, Ch1=System")
        self.assertEqual(len(manifest["files"]), 10)
        self.assertGreater(manifest["aec_diagnostics"]["nlms_erle_db"], 20.0)

        # Verify shared export gains per group (no per-file peak normalization)
        group_gains: dict[str, set[float]] = {}
        for item in manifest["files"]:
            group_gains.setdefault(item["group"], set()).add(item["export_gain"])
            wav_path = AUDIO_DIR / item["filename"]
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2)
                self.assertGreater(raw.shape[0], 0)
                # Ensure no digital hard-clipping
                self.assertLess(int(np.max(np.abs(raw))), 32700)
        for grp, gains in group_gains.items():
            self.assertEqual(len(gains), 1, f"Group {grp} must use one shared export gain")

        # Acoustic check on PersonaPlex 440 Hz prefill WAV (Ch0 has dominant 440 Hz peak in [0.1, 1.3] s)
        with wave.open(str(AUDIO_DIR / "ch11_10_personaplex_440hz_prefill.wav"), "rb") as wf:
            pcm10 = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
        ch0_prefill = pcm10[int(0.1 * SAMPLE_RATE) : int(1.3 * SAMPLE_RATE), 0]
        freqs = np.fft.rfftfreq(len(ch0_prefill), d=1.0 / SAMPLE_RATE)
        mag = np.abs(np.fft.rfft(ch0_prefill * np.hanning(len(ch0_prefill))))
        peak_hz = float(freqs[int(np.argmax(mag))])
        self.assertAlmostEqual(peak_hz, 440.0, delta=2.0)

        # Acoustic check: ch09_09 (NLMS AEC) has drastically lower Ch0 echo power in [0.5, 1.5] s than ch09_08
        def _read_ch0_rms(fname: str, s0: float, s1: float) -> float:
            with wave.open(str(AUDIO_DIR / fname), "rb") as wf:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
            seg = arr[int(s0 * SAMPLE_RATE) : int(s1 * SAMPLE_RATE), 0]
            return float(np.sqrt(np.mean(seg ** 2)))

        rms_echo = _read_ch0_rms("ch11_08_echo_self_interrupt_loop.wav", 0.15, 1.15)
        rms_aec = _read_ch0_rms("ch11_09_aec_clean_bargein.wav", 0.50, 1.50)
        self.assertLess(rms_aec, rms_echo * 0.15)

        # P0-01 regression lock: ch09_09 DTD weight-freeze eliminates post-barge-in divergence burst!
        self.assertGreaterEqual(manifest["aec_diagnostics"]["nlms_erle_db"], 25.0)
        rms_barge_db = 20.0 * math.log10(_read_ch0_rms("ch11_09_aec_clean_bargein.wav", 1.65, 2.35) + 1e-18)
        rms_reply_silent_db = 20.0 * math.log10(_read_ch0_rms("ch11_09_aec_clean_bargein.wav", 2.72, 3.12) + 1e-18)
        self.assertGreater(rms_barge_db, -20.0)
        self.assertLess(rms_reply_silent_db, -40.0)


if __name__ == "__main__":
    unittest.main()
