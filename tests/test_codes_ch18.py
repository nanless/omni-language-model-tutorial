"""Independent unit tests for Chapter 18 zero-GPU multi-clock avatar,
Voice-to-GUI, and embodied Audio-VLA core, E18-01..E18-12 experiments,
and deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch18.chapter18_experiments import run_all_experiments
from codes.chapters.ch18.core.multiclock_avatar_vla import (
    adaptive_vision_token_budget,
    audio_visual_mux_pts_plan,
    av_asd_fusion_score,
    av_asr_noise_resilience,
    barge_in_motion_crossfade,
    causal_linear_clock_resample,
    contact_acoustic_transient_detector,
    dual_anchor_drift_simulation,
    dyadic_listener_backchannel_response,
    evaluate_lipsync_window,
    multiclock_schedule_timeline,
    smart_glasses_edge_cloud_energy_budget,
    social_vla_failure_gateway,
    syncnet_lse_metrics,
    voice_gui_dispatch_and_rollback,
    voiceguard_brake_distance_budget,
)
from codes.chapters.ch18.examples.generate_ch18_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    check_audio,
)


class TestChapter17SyncAndMulticlockCore(unittest.TestCase):
    def test_itu_bt1359_asymmetric_bounds_and_sign_duality(self):
        # Exact EBU R37 tight close-up window boundaries [-60, +40] ms (positive = audio leads video)
        self.assertTrue(evaluate_lipsync_window(-60.0)["in_tight_window"])
        self.assertTrue(evaluate_lipsync_window(-60.0)["in_ebu_r37_tight_window"])
        self.assertTrue(evaluate_lipsync_window(+40.0)["in_tight_window"])
        self.assertTrue(evaluate_lipsync_window(+40.0)["in_ebu_r37_tight_window"])
        self.assertFalse(evaluate_lipsync_window(-60.1)["in_tight_window"])
        self.assertFalse(evaluate_lipsync_window(+40.1)["in_tight_window"])

        # General ITU-R BT.1359-1 detectability [-125, +45] ms & acceptability [-185, +90] ms
        e120 = evaluate_lipsync_window(-120.0)
        self.assertFalse(e120["in_tight_window"])
        self.assertTrue(e120["in_bt1359_detectability"])
        self.assertAlmostEqual(e120["audio_lag_ms"], 120.0, places=12)
        self.assertAlmostEqual(e120["margin_to_tight_ms"], -60.0, places=12)

        e50_lead = evaluate_lipsync_window(+50.0)
        self.assertFalse(e50_lead["in_bt1359_detectability"])
        self.assertTrue(e50_lead["in_bt1359_acceptability"])
        self.assertFalse(evaluate_lipsync_window(+95.0)["in_bt1359_acceptability"])
        self.assertFalse(evaluate_lipsync_window(-190.0)["in_bt1359_acceptability"])

    def test_syncnet_lse_degenerate_zero_shift_and_lag_recovery(self):
        rng = np.random.default_rng(171)
        emb = rng.standard_normal((80, 12))
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True)

        # Identical trajectories => exact LSE-D == 0, shift == 0, strong LSE-C > 0
        res0 = syncnet_lse_metrics(emb, emb, fps=25.0, max_shift_frames=8)
        self.assertEqual(res0["best_shift_frames"], 0)
        self.assertAlmostEqual(res0["lse_d"], 0.0, places=12)
        self.assertAlmostEqual(res0["estimated_sync_lead_ms"], 0.0, places=9)
        self.assertGreater(res0["lse_c"], 0.8)

        # Pure shift of +4 frames (+160 ms audio lag -> sync_lead = -160 ms)
        shifted_a = np.roll(emb, shift=4, axis=0)
        res4 = syncnet_lse_metrics(shifted_a, emb, fps=25.0, max_shift_frames=8)
        self.assertEqual(res4["best_shift_frames"], 4)
        self.assertAlmostEqual(res4["lse_d"], 0.0, places=12)
        self.assertAlmostEqual(res4["estimated_sync_lead_ms"], -160.0, places=6)

    def test_pts_remux_plan_eliminates_unmuxed_lead_violation(self):
        plan = audio_visual_mux_pts_plan(
            tts_first_chunk_ms=100.0,
            avatar_render_ms=150.0,
            lookahead_frames=2,
            video_fps=25.0,
            transport_jitter_ms=10.0,
        )
        # 2 frames @ 25 FPS = 80 ms + 150 ms render = 230 ms unmuxed audio lead
        self.assertAlmostEqual(plan["lookahead_ms"], 80.0, places=12)
        self.assertAlmostEqual(plan["unmuxed_sync_lead_ms"], 230.0, places=12)
        self.assertFalse(plan["unmuxed_in_tight_window"])
        self.assertTrue(plan["muxed_in_tight_window"])
        self.assertAlmostEqual(plan["muxed_max_quant_skew_ms"], 20.0, places=12)
        self.assertAlmostEqual(plan["muxed_av_ttfa_ms"], 100.0 + 230.0 + 10.0, places=12)

    def test_compensation_and_offline_timestamps(self):
        steps = [dict(name=str(i+1), latency_s=t) for i,t in enumerate((.45,.35,1.4,.4))]
        for when, expected in [(1.1, ["2","1"]), (.1, [])]:
            res = voice_gui_dispatch_and_rollback(steps, barge_in_time_s=when)
            self.assertEqual(res["compensation_plan"], expected)
            if when == 1.1:
                self.assertEqual(res["executed_steps"], ["1","2"])
                self.assertEqual(res["cancelled_steps"], ["3","4"])
        steps[0]["reversible_state_mutation"] = False
        self.assertEqual(voice_gui_dispatch_and_rollback(steps, barge_in_time_s=1.1)["rolled_back_steps"], ["2"])
        partial = contact_acoustic_transient_detector(np.zeros(12800))
        self.assertEqual(len(partial["frame_times_s"]), 159)
        self.assertAlmostEqual(partial["frame_ready_s"][-1], .8)

    def test_multiclock_drift_resampling_and_dual_anchor_stationary_bound(self):
        # Exact SRO drift formula: 3600 s * 100 ppm * 1e-6 = 0.36 s = 360 ms
        mc = multiclock_schedule_timeline(
            duration_s=3600.0,
            clock_rates_hz={"aud": 16000.0, "vid": 25.0},
            clock_ppm_drift={"aud": 0.0, "vid": 100.0},
            reference_clock="aud",
        )
        self.assertAlmostEqual(mc["clocks"]["vid"]["cumulative_drift_ms"], 360.0, places=12)
        vid = mc["clocks"]["vid"]
        self.assertAlmostEqual(vid["zoh_std_staleness_ms"], 40.0 / math.sqrt(12.0), places=12)
        self.assertAlmostEqual(vid["zoh_rms_staleness_ms"], 40.0 / math.sqrt(3.0), places=12)
        self.assertAlmostEqual(vid["zoh_mean_staleness_ms"], 20.0)
        self.assertAlmostEqual(vid["zoh_rms_staleness_ms"]**2, 20**2 + vid["zoh_std_staleness_ms"]**2)
        for ppm, drift in [(20, 36), (60, 108), (100, 180), (0, 0)]:
            result = multiclock_schedule_timeline(1800, {"a": 25, "b": 90}, {"a": 100, "b": 100 + ppm}, "a")
            self.assertAlmostEqual(result["clocks"]["b"]["cumulative_drift_ms"], drift)

        # Resampling exact linear ramp y(t) = 2*t: FOH and lookahead_linear are exact interiorly
        src_t = np.arange(20, dtype=np.float64) / 25.0
        src_y = 2.0 * src_t
        dst_t = np.linspace(0.08, 0.68, 60)
        r_zoh = causal_linear_clock_resample(src_y, 25.0, dst_t, mode="causal_zoh")
        r_foh = causal_linear_clock_resample(src_y, 25.0, dst_t, mode="causal_foh")
        r_lin = causal_linear_clock_resample(src_y, 25.0, dst_t, mode="lookahead_linear")
        self.assertLess(float(np.max(np.abs(r_lin["values"] - 2.0 * dst_t))), 1e-12)
        self.assertLess(float(np.max(np.abs(r_foh["values"] - 2.0 * dst_t))), 1e-12)
        self.assertGreater(float(np.max(np.abs(r_zoh["values"] - 2.0 * dst_t))), 0.05)

        # Dual-anchor closed-form stationary RMS = sigma / sqrt(1 - (1 - alpha)^2)
        sigma, alpha = 0.02, 0.25
        expected_asymp = sigma / math.sqrt(1.0 - (1.0 - alpha) ** 2)
        dr = dual_anchor_drift_simulation(1000, step_sigma=sigma, anchor_alpha=alpha, dim=8, n_trials=48, seed=7)
        self.assertAlmostEqual(dr["theory_da_asymp_rms"], expected_asymp, places=12)
        self.assertAlmostEqual(dr["dual_anchor_final_rms"], expected_asymp, delta=0.005)
        self.assertGreater(dr["drift_reduction_ratio"], 15.0)


class TestChapter17BargeInGuiAndAudioVlaCore(unittest.TestCase):
    def test_barge_in_crossfade_and_dyadic_listener_invariants(self):
        # Constant speaking state [1, 0] -> constant listening state [0, 0]
        spk = np.tile(np.array([[1.0, 0.0]]), (40, 1))
        lst = np.zeros((40, 2), dtype=np.float64)
        b_hard = barge_in_motion_crossfade(spk, lst, interrupt_frame=15, fps=25.0, mode="hard_drop")
        b_drain = barge_in_motion_crossfade(spk, lst, interrupt_frame=15, fps=25.0, lookahead_frames=6, mode="drain_queue")
        b_damp = barge_in_motion_crossfade(spk, lst, interrupt_frame=15, fps=25.0, fade_ms=160.0, mode="damped_cosine")

        self.assertAlmostEqual(b_hard["peak_transition_velocity"], 1.0, places=12)
        self.assertAlmostEqual(b_drain["silent_mouthing_ms"], 240.0, places=12)
        self.assertLess(b_damp["peak_transition_velocity"], 0.45)
        self.assertLess(b_damp["peak_transition_acceleration"], b_hard["peak_transition_acceleration"])

        # Dyadic listener causality: zero input before trigger yields zero output before trigger
        rms = np.zeros(100)
        bounds = np.zeros(100)
        bounds[40] = 1.0
        dy = dyadic_listener_backchannel_response(rms, bounds, fps=25.0, reaction_lag_ms=200.0)
        # 200 ms @ 25 FPS = 5 frames -> frames 0..44 must be strictly zero
        self.assertTrue(np.allclose(dy["nod_dyadic"][:45], 0.0))
        self.assertGreater(float(np.max(dy["nod_dyadic"][45:])), 0.5)

        # P1-21: RMS entrainment convolution must also be strictly causal (impulse at t=25 -> zero at t<=24)
        rms_imp = np.zeros(60)
        rms_imp[25] = 1.0
        dy_imp = dyadic_listener_backchannel_response(rms_imp, np.zeros(60), fps=25.0)
        self.assertTrue(np.allclose(dy_imp["nod_dyadic"][:25], 0.0))
        self.assertGreater(float(dy_imp["nod_dyadic"][25]), 0.0)

    def test_asd_and_av_asr_analytical_limits(self):
        # Equal lip correlations => 0 bits information gain, uniform posterior
        asd_eq = av_asd_fusion_score(0.9, np.array([0.3, 0.3, 0.3]), temperature=0.2)
        self.assertAlmostEqual(asd_eq["attribution_info_gain_bits"], 0.0, places=12)
        self.assertTrue(np.allclose(asd_eq["av_posterior"], [0.3, 0.3, 0.3]))

        # Distinct active face => positive info gain up to log2(M)
        asd_hi = av_asd_fusion_score(1.0, np.array([0.0, 0.9, 0.0, 0.0]), temperature=0.1)
        self.assertEqual(asd_hi["selected_face"], 1)
        self.assertGreater(asd_hi["attribution_info_gain_bits"], 1.9)

        # AV-ASR asymptotic limits: SNR -> -inf approaches viseme_homophene_floor; SNR -> +inf approaches audio_floor
        res = av_asr_noise_resilience([-60.0, 60.0], viseme_homophene_floor=0.36, audio_floor=0.03)
        self.assertAlmostEqual(float(res["wer_audio_only"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(res["wer_av_fusion"][0]), 0.36, places=6)
        self.assertAlmostEqual(float(res["wer_audio_only"][1]), 0.03, places=6)
        self.assertAlmostEqual(float(res["wer_av_fusion"][1]), 0.03, places=6)
        self.assertGreater(res["effective_snr_gain_20pct_db"], 4.0)

        # P1-22: av_asr_noise_resilience guards viseme_homophene_floor <= 0.20, slope <= 0, and extreme SNRs
        res_low_v = av_asr_noise_resilience([-10000.0, 10000.0], viseme_homophene_floor=0.15, audio_floor=0.03)
        self.assertTrue(np.all(np.isfinite(res_low_v["wer_av_fusion"])))
        self.assertTrue(math.isinf(res_low_v["effective_snr_gain_20pct_db"]))
        with self.assertRaises(ValueError):
            av_asr_noise_resilience([0.0], slope=0.0)

    def test_adaptive_vision_budget_and_gui_confirmation_gate(self):
        # Exact formula check: 100% idle @ 0.3 FPS vs 1.0 FPS saves exactly 70.0%
        b = adaptive_vision_token_budget(100.0, active_ratio=0.0, active_fps=1.0, idle_fps=0.3, naive_fps=1.0, tokens_per_frame=258)
        self.assertAlmostEqual(b["token_reduction_pct"], 70.0, places=12)
        self.assertAlmostEqual(b["adaptive_tokens"], 30.0 * 258, places=12)

        steps = [
            {"name": "s1", "grounding": "dom", "latency_s": 0.5, "irreversible": False},
            {"name": "s2_pay", "grounding": "dom", "latency_s": 0.5, "irreversible": True},
        ]
        blk = voice_gui_dispatch_and_rollback(steps, confirmation_granted=False)
        self.assertEqual(blk["final_state"], "AWAITING_VOICE_CONFIRMATION")
        self.assertEqual(blk["executed_steps"], ["s1"])
        self.assertEqual(blk["blocked_confirmation_steps"], ["s2_pay"])

        ok = voice_gui_dispatch_and_rollback(steps, confirmation_granted=True)
        self.assertEqual(ok["final_state"], "COMPLETED")
        self.assertEqual(ok["executed_steps"], ["s1", "s2_pay"])

    def test_contact_detector_voiceguard_kinematics_socialvla_and_glasses(self):
        # Pure motor hum (< 500 Hz) must trigger zero high-frequency events
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / sr
        hum_only = 0.4 * np.sin(2.0 * np.pi * 100.0 * t) + 0.005 * np.random.default_rng(1).standard_normal(sr)
        det_clean = contact_acoustic_transient_detector(hum_only, sample_rate=sr, hf_cutoff_hz=2000.0, z_thresh=5.5)
        self.assertEqual(len(det_clean["events"]), 0)

        # VoiceGuard exact Newtonian kinematics check:
        # d_stop(v_max) MUST equal safety_clearance_m identically!
        vg = voiceguard_brake_distance_budget(
            v0_mps=0.5, a_brake_mps2=2.0,
            t_audio_frame_ms=20.0, t_detect_ms=40.0, t_bus_ms=10.0,
            safety_clearance_m=0.18,
        )
        # Direct closed-form check: d_stop = 0.5*0.07 + 0.25/4 = 0.035 + 0.0625 = 0.0975 m
        self.assertAlmostEqual(vg["d_stop_m"], 0.0975, places=12)
        self.assertTrue(vg["safe"])
        vg_at_vmax = voiceguard_brake_distance_budget(
            v0_mps=vg["v_max_safe_mps"], a_brake_mps2=2.0,
            t_audio_frame_ms=20.0, t_detect_ms=40.0, t_bus_ms=10.0,
            safety_clearance_m=0.18,
        )
        self.assertAlmostEqual(vg_at_vmax["d_stop_m"], 0.18, places=12)

        # Degenerate limit t_react == 0 => v_max == sqrt(2 * a * d_clear)
        vg0 = voiceguard_brake_distance_budget(
            v0_mps=0.0, a_brake_mps2=2.0,
            t_audio_frame_ms=0.0, t_detect_ms=0.0, t_bus_ms=0.0,
            safety_clearance_m=0.18,
        )
        self.assertAlmostEqual(vg0["d_stop_m"], 0.0, places=12)
        self.assertAlmostEqual(vg0["v_max_safe_mps"], math.sqrt(2.0 * 2.0 * 0.18), places=12)

        # SocialVLA: simultaneous weak cues combine super-additively in log-odds
        pg = np.array([0.05, 0.55, 0.55])
        pv = np.array([0.05, 0.55, 0.55])
        ps = np.array([0.05, 0.05, 0.90])
        sv = social_vla_failure_gateway(pg, pv, ps, frame_ms=40.0, llr_threshold=3.5)
        self.assertEqual(sv["fused_trigger_ms"], 40.0)
        self.assertEqual(sv["verbal_only_trigger_ms"], 80.0)
        self.assertEqual(sv["latency_saved_ms"], 40.0)

        # P1-22: social_vla_failure_gateway rejects invalid prior_fail in {0.0, 1.0}
        with self.assertRaises(ValueError):
            social_vla_failure_gateway(pg, pv, ps, prior_fail=0.0)
        with self.assertRaises(ValueError):
            social_vla_failure_gateway(pg, pv, ps, prior_fail=1.0)

        # Smart glasses exact energy conservation check
        sg = smart_glasses_edge_cloud_energy_budget(
            battery_mah=200.0, voltage_v=4.0,
            base_system_mw=100.0, edge_front_end_mw=100.0,
            cloud_av_radio_mw=1000.0, cloud_duty_cycle=0.2,
        )
        self.assertAlmostEqual(sg["battery_mwh"], 800.0, places=12)
        self.assertAlmostEqual(sg["always_on_power_mw"], 1200.0, places=12)
        self.assertAlmostEqual(sg["always_on_runtime_min"], 40.0, places=12)
        self.assertAlmostEqual(sg["gated_power_mw"], 400.0, places=12)
        self.assertAlmostEqual(sg["gated_runtime_min"], 120.0, places=12)
        self.assertAlmostEqual(sg["runtime_multiplier_x"], 3.0, places=12)


class TestChapter17ExperimentsAndAudioAssets(unittest.TestCase):
    def test_all_12_experiments_fast_and_verified(self):
        t0 = time.perf_counter()
        results = run_all_experiments()
        elapsed = time.perf_counter() - t0
        expected_ids = [f"E19-{i:02d}" for i in range(1, 13)]
        self.assertEqual(list(results.keys()), expected_ids)
        self.assertLess(elapsed, 0.5, f"Chapter 18 experiments exceeded 0.5 s budget: {elapsed:.3f} s")

        # Independent rational-cycle moments of ages 40*k/18 ms.
        grid = results["E19-03"]["grid_age_ms"]
        self.assertAlmostEqual(grid["rms"], 40 * math.sqrt(17*35/6) / 18, places=3)
        self.assertAlmostEqual(grid["mean"], 40 * 17 / 36, places=3)
        self.assertAlmostEqual(grid["std"], 40 * math.sqrt((18**2-1)/12) / 18, places=3)
        self.assertEqual(results["E19-07"]["idle_tokens_1hr"], 1080 * 258)
        self.assertEqual(results["E19-07"]["idle_reduction_vs_5fps_pct"], 94)
        self.assertEqual(results["E19-07"]["tokens_1hr_adaptive"], (900 + 810) * 258)

        event = results["E19-09"]["events"][0]
        self.assertEqual(event["reference_onset_s"], .8)
        self.assertEqual(event["start_s"], 12720/16000)
        self.assertEqual(event["first_window_end_s"], 12880/16000)
        self.assertIsNone(event["online_decision_s"])

        self.assertFalse(results["E19-01"]["unmuxed_in_tight"])
        self.assertEqual(results["E19-02"]["lag120_shift_frames"], 3)
        self.assertLess(results["E19-02"]["rand_lse_c"], 0.15)
        self.assertAlmostEqual(results["E19-03"]["lip_60min_100ppm_drift_ms"], 360.0, places=6)
        self.assertGreater(results["E19-04"]["drift_reduction_x"], 15.0)
        self.assertGreater(results["E19-05"]["dyadic_peak_corr"], 0.45)
        self.assertEqual(results["E19-06"]["asd_av_selected_face"], 1)
        self.assertEqual(results["E19-08"]["unconfirmed_state"], "AWAITING_VOICE_CONFIRMATION")
        self.assertEqual(results["E19-09"]["n_events"], 2)
        self.assertEqual(results["E19-09"]["events"][0]["type"], "impact_click")
        self.assertEqual(results["E19-09"]["events"][1]["type"], "frictional_slip")
        self.assertTrue(results["E19-10"]["local_safe"])
        self.assertFalse(results["E19-10"]["chunk_avg_safe"])
        self.assertGreater(results["E19-11"]["latency_saved_ms"], 200.0)
        self.assertTrue(results["E19-12"]["gated_thermal_ok"])
        self.assertFalse(results["E19-12"]["always_on_thermal_ok"])

    def test_audio_manifest_shared_gains_and_check_mode(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch18")
        names = [f["filename"] for f in manifest["files"]]
        self.assertEqual(tuple(names), EXPECTED_WAVS)
        self.assertEqual(len(names), 4)

        # Shared export gain per group (zero per-file peak normalization)
        gains_by_group: dict[str, set[float]] = {}
        for item in manifest["files"]:
            gains_by_group.setdefault(item["group"], set()).add(item["export_gain"])
        for grp, gain_set in gains_by_group.items():
            self.assertEqual(len(gain_set), 1, f"Group {grp} must share one explicit export gain")

        # Verify contact audio event detection and VoiceGuard SNR calibration in MANIFEST
        contact_item = [f for f in manifest["files"] if f["filename"] == "ch18_robot_contact_slip_impact.wav"][0]
        self.assertEqual(len(contact_item["detected_events"]), 2)
        self.assertEqual(contact_item["detected_events"][0]["event_type"], "impact_click")
        self.assertEqual(contact_item["detected_events"][1]["event_type"], "frictional_slip")

        estop_item = [f for f in manifest["files"] if f["filename"] == "ch18_voiceguard_estop_workshop.wav"][0]
        self.assertAlmostEqual(estop_item["measured_active_snr_db"], 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
