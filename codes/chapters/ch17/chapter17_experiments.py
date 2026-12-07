"""Chapter 17 runnable zero-GPU experiments E17-01 through E17-12.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch17.chapter17_experiments
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch17.core.multiclock_avatar_vla import (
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


def run_all_experiments() -> dict[str, dict]:
    """Run E17-01..E17-12 deterministically on CPU (< 0.25 s) and return verified summaries."""
    out: dict[str, dict] = {}

    # E17-01: ITU-R BT.1359 / EBU R37 asymmetric lip-sync window & Avatar Worker PTS re-muxing
    probes_ms = [-150.0, -120.0, -60.0, 0.0, +40.0, +60.0]
    probe_eval = {f"{int(d):+d}ms": evaluate_lipsync_window(d)["status"] for d in probes_ms}
    mux_plan = audio_visual_mux_pts_plan(
        tts_first_chunk_ms=140.0,
        avatar_render_ms=130.0,
        lookahead_frames=3,  # 3 * 40 ms = 120 ms co-articulation lookahead at 25 FPS
        video_fps=25.0,
        transport_jitter_ms=15.0,
    )
    out["E17-01"] = {
        "probes": probe_eval,
        "tight_pass_neg60": evaluate_lipsync_window(-60.0)["in_tight_window"],
        "tight_pass_pos40": evaluate_lipsync_window(+40.0)["in_tight_window"],
        "tight_pass_neg120": evaluate_lipsync_window(-120.0)["in_tight_window"],
        "bt1359_detect_neg120": evaluate_lipsync_window(-120.0)["in_bt1359_detectability"],
        "unmuxed_sync_lead_ms": mux_plan["unmuxed_sync_lead_ms"],
        "unmuxed_in_tight": mux_plan["unmuxed_in_tight_window"],
        "muxed_audio_hold_ms": mux_plan["muxed_audio_hold_ms"],
        "muxed_max_quant_skew_ms": mux_plan["muxed_max_quant_skew_ms"],
        "muxed_av_ttfa_ms": mux_plan["muxed_av_ttfa_ms"],
    }

    # E17-02: SyncNet LSE-D & LSE-C on aligned (0 ms), +120 ms lagging, and uncorrelated mouth
    rng02 = np.random.default_rng(1702)
    t_frames = 120  # 4.8 s at 25 FPS
    dim = 16
    # Smooth lip-viseme + audio feature trajectory (low-pass filtered random process)
    raw = rng02.standard_normal((t_frames + 10, dim))
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    v_emb = np.vstack([np.convolve(raw[:, d], kernel, mode="valid") for d in range(dim)]).T[:t_frames]
    v_emb = v_emb / (np.linalg.norm(v_emb, axis=-1, keepdims=True) + 1e-12)

    # Case A: exact zero-lag sync (a == v)
    a_sync = v_emb.copy()
    # Case B: audio lags video by 3 frames = +120 ms at 25 FPS (a[t+3] matches v[t]) + mild noise
    a_lag3 = np.roll(v_emb, shift=3, axis=0) + 0.08 * rng02.standard_normal((t_frames, dim))
    a_lag3[:3] = rng02.standard_normal((3, dim)) * 0.25
    a_lag3 = a_lag3 / (np.linalg.norm(a_lag3, axis=-1, keepdims=True) + 1e-12)
    # Case C: uncorrelated mouth trajectory (broken / frozen / mismatched speech)
    a_rand = rng02.standard_normal((t_frames, dim))
    a_rand = a_rand / (np.linalg.norm(a_rand, axis=-1, keepdims=True) + 1e-12)

    m_sync = syncnet_lse_metrics(a_sync, v_emb, fps=25.0, max_shift_frames=10)
    m_lag3 = syncnet_lse_metrics(a_lag3, v_emb, fps=25.0, max_shift_frames=10)
    m_rand = syncnet_lse_metrics(a_rand, v_emb, fps=25.0, max_shift_frames=10)
    out["E17-02"] = {
        "sync_lse_d": round(m_sync["lse_d"], 6),
        "sync_lse_c": round(m_sync["lse_c"], 4),
        "sync_shift_frames": m_sync["best_shift_frames"],
        "lag120_shift_frames": m_lag3["best_shift_frames"],
        "lag120_est_lead_ms": round(m_lag3["estimated_sync_lead_ms"], 2),
        "lag120_lse_d": round(m_lag3["lse_d"], 4),
        "lag120_lse_c": round(m_lag3["lse_c"], 4),
        "rand_lse_d": round(m_rand["lse_d"], 4),
        "rand_lse_c": round(m_rand["lse_c"], 4),
    }

    # E17-03: Multi-clock tick budget, 60-min 100 ppm SRO drift & 25 Hz -> 90 Hz causal vs linear resampling
    mc = multiclock_schedule_timeline(
        duration_s=3600.0,
        clock_rates_hz={
            "audio_pcm": 16000.0,
            "audio_codec": 12.5,
            "lip_motion": 25.0,
            "render_3dgs": 90.0,
            "robot_vla": 50.0,
            "robot_servo": 1000.0,
        },
        clock_ppm_drift={"audio_pcm": 0.0, "lip_motion": 100.0, "render_3dgs": -50.0},
        reference_clock="audio_pcm",
    )
    # 25 Hz smooth syllable mouth-opening curve resampled onto 90 Hz TaoAvatar 3DGS display grid
    t_src = np.arange(0, 50, dtype=np.float64) / 25.0  # 2.0 s
    f_syll = 2.5  # 2.5 Hz syllable oscillation
    src_mouth = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_src))
    t_dst = np.arange(0, 176, dtype=np.float64) / 90.0  # inside [0, 1.944 s]
    gt_dst = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_dst))
    res_zoh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_zoh")
    res_foh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_foh")
    res_lin = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="lookahead_linear")
    rmse_zoh = float(np.sqrt(np.mean((res_zoh["values"] - gt_dst) ** 2)))
    rmse_foh = float(np.sqrt(np.mean((res_foh["values"] - gt_dst) ** 2)))
    rmse_lin = float(np.sqrt(np.mean((res_lin["values"] - gt_dst) ** 2)))
    out["E17-03"] = {
        "ratio_3dgs_to_lip": round(mc["clocks"]["render_3dgs"]["rate_hz"] / mc["clocks"]["lip_motion"]["rate_hz"], 2),
        "lip_60min_100ppm_drift_ms": round(mc["clocks"]["lip_motion"]["cumulative_drift_ms"], 2),
        "lip_zoh_rms_stale_ms": round(mc["clocks"]["lip_motion"]["zoh_rms_staleness_ms"], 3),
        "zoh_rmse": round(rmse_zoh, 5),
        "foh_rmse": round(rmse_foh, 5),
        "linear_lookahead_rmse": round(rmse_lin, 5),
        "linear_lookahead_ms": res_lin["lookahead_ms"],
        "zoh_max_jump": round(res_zoh["max_step_jump"], 4),
        "linear_max_jump": round(res_lin["max_step_jump"], 4),
    }

    # E17-04: Long-horizon AR avatar drift vs. Dual-Anchor Temporal Forcing (60 s @ 25 FPS = 1500 frames)
    drift = dual_anchor_drift_simulation(
        n_frames=1500, step_sigma=0.025, anchor_alpha=0.18, dim=8, n_trials=64, seed=1704
    )
    out["E17-04"] = {
        "n_frames": drift["n_frames"],
        "ar_final_rms": round(drift["ar_final_rms"], 4),
        "theory_ar_final_rms": round(drift["theory_ar_final_rms"], 4),
        "dual_anchor_final_rms": round(drift["dual_anchor_final_rms"], 4),
        "theory_da_asymp_rms": round(drift["theory_da_asymp_rms"], 4),
        "drift_reduction_x": round(drift["drift_reduction_ratio"], 2),
    }

    # E17-05: Full-duplex barge-in transition (hard_drop vs drain_queue vs damped_cosine) & dyadic listener
    t_barge = 80  # 3.2 s @ 25 FPS
    t_sec = np.arange(t_barge, dtype=np.float64) / 25.0
    # 4-D facial blendshape state [jaw_open, lip_round, smile, head_pitch]
    spk_traj = np.column_stack([
        0.55 + 0.35 * np.sin(2.0 * np.pi * 3.0 * t_sec),
        0.40 + 0.25 * np.cos(2.0 * np.pi * 2.2 * t_sec),
        0.15 * np.ones_like(t_sec),
        0.10 * np.sin(2.0 * np.pi * 0.8 * t_sec),
    ])
    lst_traj = np.column_stack([
        0.04 * np.ones_like(t_sec),
        0.05 * np.ones_like(t_sec),
        0.22 + 0.04 * np.sin(2.0 * np.pi * 0.4 * t_sec),
        0.08 * np.sin(2.0 * np.pi * 0.6 * t_sec),
    ])
    int_f = 30
    b_hard = barge_in_motion_crossfade(spk_traj, lst_traj, interrupt_frame=int_f, fps=25.0, mode="hard_drop")
    b_drain = barge_in_motion_crossfade(
        spk_traj, lst_traj, interrupt_frame=int_f, fps=25.0, lookahead_frames=8, mode="drain_queue"
    )
    b_damp = barge_in_motion_crossfade(
        spk_traj, lst_traj, interrupt_frame=int_f, fps=25.0, fade_ms=120.0, mode="damped_cosine"
    )
    # Dyadic listening backchannel prosody correlation
    n_dyad = 250  # 10 s @ 25 FPS
    t_d = np.arange(n_dyad, dtype=np.float64) / 25.0
    user_rms = 0.5 * (1.0 + np.sin(2.0 * np.pi * 0.45 * t_d))
    phrase_bounds = np.zeros(n_dyad, dtype=np.float64)
    cue_shape = np.array([0.35, 0.85, 1.0, 0.55], dtype=np.float64)  # 160 ms phrase-final prosody fall
    for pf in (38, 92, 148, 205):
        phrase_bounds[pf : pf + cue_shape.size] = cue_shape
    dyad = dyadic_listener_backchannel_response(user_rms, phrase_bounds, fps=25.0, reaction_lag_ms=200.0)
    out["E17-05"] = {
        "hard_drop_peak_vel": round(b_hard["peak_transition_velocity"], 4),
        "hard_drop_peak_acc": round(b_hard["peak_transition_acceleration"], 4),
        "drain_queue_silent_mouth_ms": b_drain["silent_mouthing_ms"],
        "damped_peak_vel": round(b_damp["peak_transition_velocity"], 4),
        "damped_peak_acc": round(b_damp["peak_transition_acceleration"], 4),
        "vel_reduction_vs_hard_x": round(b_hard["peak_transition_velocity"] / b_damp["peak_transition_velocity"], 2),
        "dyadic_peak_corr": round(dyad["dyadic_peak_corr"], 4),
        "static_loop_peak_corr": round(dyad["static_loop_peak_corr"], 4),
    }

    # E17-06: Active Speaker Detection (ASD) 3-face fusion & AV-ASR noise resilience / homophene floor
    asd = av_asd_fusion_score(audio_vad_prob=0.92, face_lip_corrs=np.array([0.08, 0.78, 0.14]), temperature=0.18)
    av_asr = av_asr_noise_resilience([-15.0, -5.0, 0.0, +5.0, +20.0], viseme_homophene_floor=0.36)
    out["E17-06"] = {
        "asd_audio_only_max_p": round(float(np.max(asd["audio_only_posterior"])), 4),
        "asd_av_selected_face": asd["selected_face"],
        "asd_av_confidence": round(asd["selected_confidence"], 4),
        "asd_info_gain_bits": round(asd["attribution_info_gain_bits"], 4),
        "wer_audio_neg5db": round(float(av_asr["wer_audio_only"][1]), 4),
        "wer_av_neg5db": round(float(av_asr["wer_av_fusion"][1]), 4),
        "wer_av_neg15db_homophene": round(float(av_asr["wer_av_fusion"][0]), 4),
        "effective_snr_gain_20pct_db": round(av_asr["effective_snr_gain_20pct_db"], 2),
    }

    # E17-07: Real-time camera/screen adaptive frame throttling (LiveKit 1.0/0.3 FPS vs fixed 1.0 & 5.0 FPS)
    b_vs_1fps = adaptive_vision_token_budget(
        duration_s=3600.0, active_ratio=0.25, active_fps=1.0, idle_fps=0.3, naive_fps=1.0,
        tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0,
    )
    b_idle_only = adaptive_vision_token_budget(
        duration_s=3600.0, active_ratio=0.0, active_fps=1.0, idle_fps=0.3, naive_fps=1.0,
        tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0,
    )
    b_vs_5fps = adaptive_vision_token_budget(
        duration_s=3600.0, active_ratio=0.25, active_fps=1.0, idle_fps=0.3, naive_fps=5.0,
        tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0,
    )
    out["E17-07"] = {
        "effective_fps_25pct_active": round(b_vs_1fps["effective_fps"], 3),
        "tokens_1hr_adaptive": int(round(b_vs_1fps["adaptive_tokens"])),
        "tokens_1hr_fixed1fps": int(round(b_vs_1fps["naive_tokens"])),
        "reduction_vs_1fps_pct": round(b_vs_1fps["token_reduction_pct"], 2),
        "idle_reduction_vs_1fps_pct": round(b_idle_only["token_reduction_pct"], 2),
        "reduction_vs_5fps_pct": round(b_vs_5fps["token_reduction_pct"], 2),
        "cost_1hr_adaptive_usd": round(b_vs_1fps["adaptive_cost_usd"], 4),
        "cost_1hr_fixed5fps_usd": round(b_vs_5fps["naive_cost_usd"], 4),
    }

    # E17-08: Voice-to-GUI hybrid DOM/pixel dispatch, barge-in rollback & irreversible confirmation gate
    gui_steps = [
        {"name": "open_invoice_dashboard", "grounding": "dom", "latency_s": 0.45, "irreversible": False},
        {"name": "filter_q3_invoices", "grounding": "dom", "latency_s": 0.35, "irreversible": False},
        {"name": "locate_canvas_export_btn", "grounding": "pixel", "latency_s": 1.40, "irreversible": False},
        {"name": "submit_wire_transfer", "grounding": "dom", "latency_s": 0.40, "irreversible": True},
    ]
    run_unconfirmed = voice_gui_dispatch_and_rollback(gui_steps, confirmation_granted=False)
    run_confirmed = voice_gui_dispatch_and_rollback(gui_steps, confirmation_granted=True)
    run_bargein = voice_gui_dispatch_and_rollback(gui_steps, barge_in_time_s=1.10, confirmation_granted=True)
    out["E17-08"] = {
        "unconfirmed_state": run_unconfirmed["final_state"],
        "unconfirmed_blocked": run_unconfirmed["blocked_confirmation_steps"],
        "confirmed_state": run_confirmed["final_state"],
        "confirmed_total_s": round(run_confirmed["elapsed_s"], 2),
        "confirmed_dom_s": round(run_confirmed["dom_latency_s"], 2),
        "confirmed_pixel_s": round(run_confirmed["pixel_latency_s"], 2),
        "bargein_state": run_bargein["final_state"],
        "bargein_rolled_back": run_bargein["rolled_back_steps"],
        "bargein_cancelled": run_bargein["cancelled_steps"],
    }

    # E17-09: Embodied Audio-VLA contact-acoustic impact click vs. frictional slip over motor hum
    sr09 = 16000
    n09 = int(2.56 * sr09)
    t09 = np.arange(n09, dtype=np.float64) / sr09
    rng09 = np.random.default_rng(1709)
    # Strong low-frequency servo hum (< 400 Hz) + gentle broadband sensor floor
    hum = (
        0.38 * np.sin(2.0 * np.pi * 85.0 * t09)
        + 0.22 * np.sin(2.0 * np.pi * 170.0 * t09 + 0.5)
        + 0.14 * np.sin(2.0 * np.pi * 255.0 * t09 + 1.1)
        + 0.008 * rng09.standard_normal(n09)
    )
    sig09 = hum.copy()
    # Event 1: Snap-fit click impact at t = 0.80 s (damped 4.2 kHz + 5.8 kHz micro-impulse, ~12 ms)
    c0 = int(0.80 * sr09)
    c_len = int(0.025 * sr09)
    tc = np.arange(c_len, dtype=np.float64) / sr09
    click = (
        0.26 * np.exp(-tc / 0.0025) * np.sin(2.0 * np.pi * 4200.0 * tc)
        + 0.18 * np.exp(-tc / 0.0018) * np.sin(2.0 * np.pi * 5800.0 * tc)
    )
    sig09[c0 : c0 + c_len] += click
    # Event 2: Sustained frictional object slip over [1.55, 2.00] s (band-passed 2.5-6.8 kHz)
    s0 = int(1.55 * sr09)
    s_len = int(0.45 * sr09)
    raw_slip = rng09.standard_normal(s_len)
    sp_slip = np.fft.rfft(raw_slip)
    f_slip = np.fft.rfftfreq(s_len, d=1.0 / sr09)
    sp_slip[(f_slip < 2500.0) | (f_slip > 6800.0)] = 0.0
    slip_hf = np.fft.irfft(sp_slip, n=s_len)
    slip_env = np.sin(np.pi * np.linspace(0.0, 1.0, s_len)) ** 0.5
    slip_hf = 0.075 * slip_hf / (np.std(slip_hf) + 1e-12) * slip_env
    sig09[s0 : s0 + s_len] += slip_hf

    det09 = contact_acoustic_transient_detector(sig09, sample_rate=sr09, hf_cutoff_hz=2000.0, z_thresh=5.5)
    ev_summary = [
        {
            "type": e["event_type"],
            "start_s": round(e["start_s"], 3),
            "dur_ms": round(e["duration_ms"], 1),
            "kurt": round(e["hf_kurtosis"], 2),
        }
        for e in det09["events"]
    ]
    out["E17-09"] = {
        "hum_rejection_db": round(det09["hum_rejection_db"], 2),
        "n_events": len(det09["events"]),
        "events": ev_summary,
        "impact_onset_err_ms": round(abs(det09["events"][0]["start_s"] - 0.80) * 1000.0, 2) if det09["events"] else None,
    }

    # E17-10: VoiceGuard decoupled local E-stop vs. cloud LLM + 1.0 s open-loop action-chunk VLA
    vg_local = voiceguard_brake_distance_budget(
        v0_mps=0.35, a_brake_mps2=2.5,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=0.0, t_action_chunk_residual_ms=0.0, safety_clearance_m=0.15,
    )
    vla_chunk_avg = voiceguard_brake_distance_budget(
        v0_mps=0.35, a_brake_mps2=2.5,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=320.0, t_action_chunk_residual_ms=500.0, safety_clearance_m=0.15,
    )
    vla_chunk_worst = voiceguard_brake_distance_budget(
        v0_mps=0.35, a_brake_mps2=2.5,
        t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0,
        t_llm_ms=320.0, t_action_chunk_residual_ms=1000.0, safety_clearance_m=0.15,
    )
    out["E17-10"] = {
        "local_t_react_ms": vg_local["t_react_ms"],
        "local_d_stop_cm": round(vg_local["d_stop_m"] * 100.0, 2),
        "local_safe": vg_local["safe"],
        "local_v_max_mps": round(vg_local["v_max_safe_mps"], 3),
        "chunk_avg_t_react_ms": vla_chunk_avg["t_react_ms"],
        "chunk_avg_d_stop_cm": round(vla_chunk_avg["d_stop_m"] * 100.0, 2),
        "chunk_avg_safe": vla_chunk_avg["safe"],
        "chunk_worst_d_stop_cm": round(vla_chunk_worst["d_stop_m"] * 100.0, 2),
        "chunk_worst_v_max_mps": round(vla_chunk_worst["v_max_safe_mps"], 3),
    }

    # E17-11: SocialVLA paralinguistic + visual recoil + verbal stop fusion latency advantage
    n_sv = 30  # 1.2 s @ 25 FPS (40 ms/frame)
    p_gasp = np.full(n_sv, 0.05)
    p_recoil = np.full(n_sv, 0.05)
    p_verbal = np.full(n_sv, 0.05)
    # Human gasps early at frame 5 (200 ms), visibly recoils at frame 6 (240 ms),
    # whereas complete verbal "Stop!" only finishes ASR confirmation at frame 14 (560 ms).
    p_gasp[5:12] = [0.42, 0.68, 0.75, 0.60, 0.45, 0.30, 0.15]
    p_recoil[6:15] = [0.35, 0.65, 0.80, 0.82, 0.78, 0.70, 0.60, 0.50, 0.40]
    p_verbal[12:18] = [0.22, 0.48, 0.88, 0.94, 0.92, 0.85]
    sv = social_vla_failure_gateway(p_gasp, p_recoil, p_verbal, frame_ms=40.0, llr_threshold=3.5)
    out["E17-11"] = {
        "fused_trigger_ms": sv["fused_trigger_ms"],
        "verbal_only_trigger_ms": sv["verbal_only_trigger_ms"],
        "latency_saved_ms": sv["latency_saved_ms"],
        "extra_arm_travel_prevented_cm_at_0p35mps": round(0.35 * (sv["latency_saved_ms"] / 1000.0) * 100.0, 2),
    }

    # E17-12: Smart-glasses hybrid edge-cloud power & thermal endurance budget
    sg = smart_glasses_edge_cloud_energy_budget(
        battery_mah=200.0, voltage_v=3.85,
        base_system_mw=160.0, edge_front_end_mw=45.0,
        cloud_av_radio_mw=1450.0, cloud_duty_cycle=0.08, thermal_cap_mw=800.0,
    )
    out["E17-12"] = {
        "battery_mwh": round(sg["battery_mwh"], 1),
        "always_on_mw": round(sg["always_on_power_mw"], 1),
        "always_on_min": round(sg["always_on_runtime_min"], 1),
        "always_on_thermal_ok": sg["always_on_within_thermal"],
        "gated_mw": round(sg["gated_power_mw"], 1),
        "gated_min": round(sg["gated_runtime_min"], 1),
        "gated_thermal_ok": sg["gated_within_thermal"],
        "runtime_gain_x": round(sg["runtime_multiplier_x"], 2),
    }

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 17 章 12 道零 GPU 多时钟数字人与具身 Audio-VLA 实验（E17-01 ～ E17-12）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
