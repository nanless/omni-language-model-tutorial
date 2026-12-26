"""Chapter 18 runnable zero-GPU experiments E18-01 through E18-12.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --list
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --exercise E18-01 --trace
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --tier 2 --lang en
    .venv/bin/python -m codes.chapters.ch18.chapter18_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import math

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step
from codes.chapters.ch18.core.avatar_rendering import (
    av_asd_fusion_score,
    av_asr_noise_resilience,
    barge_in_motion_crossfade,
    dual_anchor_drift_simulation,
    dyadic_listener_backchannel_response,
)
from codes.chapters.ch18.core.gui_and_audiovla import (
    adaptive_vision_token_budget,
    contact_acoustic_transient_detector,
    smart_glasses_edge_cloud_energy_budget,
    social_vla_failure_gateway,
    voice_gui_dispatch_and_rollback,
    voiceguard_brake_distance_budget,
)
from codes.chapters.ch18.core.multiclock_sync import (
    audio_visual_mux_pts_plan,
    causal_linear_clock_resample,
    evaluate_lipsync_window,
    multiclock_schedule_timeline,
    syncnet_lse_metrics,
)


# ---------------------------------------------------------------------------
# Individual exercise runners (E18-01 .. E18-12)
# ---------------------------------------------------------------------------

def _run_e18_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    probes_ms = [-150.0, -120.0, -60.0, 0.0, +40.0, +60.0]
    probe_eval = {f"{int(d):+d}ms": evaluate_lipsync_window(d)["status"] for d in probes_ms}
    mux_plan = audio_visual_mux_pts_plan(
        tts_first_chunk_ms=140.0, avatar_render_ms=130.0,
        lookahead_frames=3, video_fps=25.0, transport_jitter_ms=15.0,
    )
    if trace:
        probe_str = ", ".join(f"{k}:{v}" for k, v in probe_eval.items())
        if lang == "en":
            print(format_trace_step(1, "EBU R37 [-60, +40] ms / ITU-R BT.1359-1 probes", probe_str))
            print(format_trace_step(2, "Avatar Worker PTS audio hold", f"unmuxed lead=+{mux_plan['unmuxed_sync_lead_ms']:.1f} ms -> hold={mux_plan['muxed_audio_hold_ms']:.1f} ms (max skew={mux_plan['muxed_max_quant_skew_ms']:.1f} ms, AV TTFA={mux_plan['muxed_av_ttfa_ms']:.1f} ms)"))
        else:
            print(format_trace_step(1, "EBU R37 [-60, +40] ms 与 ITU-R BT.1359-1 音画探针", probe_str))
            print(format_trace_step(2, "Avatar Worker 共享 PTS 音频缓存对齐", f"未复用音超前=+{mux_plan['unmuxed_sync_lead_ms']:.1f} ms -> 缓存等待={mux_plan['muxed_audio_hold_ms']:.1f} ms（最大量化偏差={mux_plan['muxed_max_quant_skew_ms']:.1f} ms，音画首包 TTFA={mux_plan['muxed_av_ttfa_ms']:.1f} ms）"))
    return {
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


def _run_e18_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng02 = np.random.default_rng(1702)
    t_frames, dim = 120, 16
    raw = rng02.standard_normal((t_frames + 10, dim))
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    v_emb = np.vstack([np.convolve(raw[:, d], kernel, mode="valid") for d in range(dim)]).T[:t_frames]
    v_emb = v_emb / (np.linalg.norm(v_emb, axis=-1, keepdims=True) + 1e-12)

    a_sync = v_emb.copy()
    a_lag3 = np.roll(v_emb, shift=3, axis=0) + 0.08 * rng02.standard_normal((t_frames, dim))
    a_lag3[:3] = rng02.standard_normal((3, dim)) * 0.25
    a_lag3 = a_lag3 / (np.linalg.norm(a_lag3, axis=-1, keepdims=True) + 1e-12)
    a_rand = rng02.standard_normal((t_frames, dim))
    a_rand = a_rand / (np.linalg.norm(a_rand, axis=-1, keepdims=True) + 1e-12)

    m_sync = syncnet_lse_metrics(a_sync, v_emb, fps=25.0, max_shift_frames=10)
    m_lag3 = syncnet_lse_metrics(a_lag3, v_emb, fps=25.0, max_shift_frames=10)
    m_rand = syncnet_lse_metrics(a_rand, v_emb, fps=25.0, max_shift_frames=10)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Aligned (0 ms) vs +120 ms lag (3 frames)", f"sync LSE-D={m_sync['lse_d']:.4f}/C={m_sync['lse_c']:.3f} | lag3 shift={m_lag3['best_shift_frames']} ({m_lag3['estimated_sync_lead_ms']:.1f} ms)"))
            print(format_trace_step(2, "Uncorrelated random mouth", f"LSE-D={m_rand['lse_d']:.4f}, LSE-C={m_rand['lse_c']:.4f} (flat distance valley)"))
        else:
            print(format_trace_step(1, "零偏移对齐对比 +120 ms 滞后 (3 帧)", f"对齐 LSE-D={m_sync['lse_d']:.4f}/C={m_sync['lse_c']:.3f} | 滞后 3 帧检出偏移={m_lag3['best_shift_frames']} 帧（{m_lag3['estimated_sync_lead_ms']:.1f} ms）"))
            print(format_trace_step(2, "随机无关联口型基线", f"LSE-D={m_rand['lse_d']:.4f}，置信度 LSE-C={m_rand['lse_c']:.4f}（距离谷底平坦）"))
    return {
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


def _run_e18_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    mc = multiclock_schedule_timeline(
        duration_s=3600.0,
        clock_rates_hz={
            "audio_pcm": 16000.0, "audio_codec": 12.5, "lip_motion": 25.0,
            "render_3dgs": 90.0, "robot_vla": 50.0, "robot_servo": 1000.0,
        },
        clock_ppm_drift={"audio_pcm": 0.0, "lip_motion": 100.0, "render_3dgs": -50.0},
        reference_clock="audio_pcm",
    )
    lip = mc["clocks"]["lip_motion"]
    # One phase cycle on the exact, common-origin grid, independent of the SRO example.
    age = ((25 * np.arange(90 // math.gcd(25, 90))) % 90) * 1000.0 / (90 * 25)
    t_src = np.arange(0, 50, dtype=np.float64) / 25.0
    f_syll = 2.5
    src_mouth = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_src))
    t_dst = np.arange(0, 176, dtype=np.float64) / 90.0
    gt_dst = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_syll * t_dst))
    res_zoh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_zoh")
    res_foh = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="causal_foh")
    res_lin = causal_linear_clock_resample(src_mouth, 25.0, t_dst, mode="lookahead_linear")
    rmse_zoh = float(np.sqrt(np.mean((res_zoh["values"] - gt_dst) ** 2)))
    rmse_foh = float(np.sqrt(np.mean((res_foh["values"] - gt_dst) ** 2)))
    rmse_lin = float(np.sqrt(np.mean((res_lin["values"] - gt_dst) ** 2)))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "60 min @ 100 ppm SRO drift", f"{mc['clocks']['lip_motion']['cumulative_drift_ms']:.1f} ms (uniform ZOH mean={lip['zoh_mean_staleness_ms']:.3f}, std={lip['zoh_std_staleness_ms']:.3f}, RMS={lip['zoh_rms_staleness_ms']:.3f} ms, grid RMS={np.mean(age**2)**0.5:.3f} ms)"))
            print(format_trace_step(2, "25 Hz -> 90 Hz resample RMSE", f"ZOH={rmse_zoh:.5f}, FOH={rmse_foh:.5f}, linear(+{res_lin['lookahead_ms']:.0f}ms)={rmse_lin:.5f}"))
        else:
            print(format_trace_step(1, "60 分钟 @ 100 ppm 晶振漂移", f"累计漂移={mc['clocks']['lip_motion']['cumulative_drift_ms']:.1f} ms（零阶保持陈旧度均值={lip['zoh_mean_staleness_ms']:.3f} ms，标准差={lip['zoh_std_staleness_ms']:.3f} ms，RMS={lip['zoh_rms_staleness_ms']:.3f} ms，网格 RMS={np.mean(age**2)**0.5:.3f} ms）"))
            print(format_trace_step(2, "25 Hz -> 90 Hz 重采样均方根误差", f"零阶保持 ZOH={rmse_zoh:.5f}，因果一阶 FOH={rmse_foh:.5f}，前瞻线性(+{res_lin['lookahead_ms']:.0f}ms)={rmse_lin:.5f}"))
    return {
        "ratio_3dgs_to_lip": round(mc["clocks"]["render_3dgs"]["rate_hz"] / mc["clocks"]["lip_motion"]["rate_hz"], 2),
        "lip_60min_100ppm_drift_ms": round(mc["clocks"]["lip_motion"]["cumulative_drift_ms"], 2),
        "lip_zoh_mean_stale_ms": round(lip["zoh_mean_staleness_ms"], 3),
        "lip_zoh_std_stale_ms": round(lip["zoh_std_staleness_ms"], 3),
        "grid_age_ms": {"mean": round(float(age.mean()), 3), "std": round(float(age.std()), 3),
                        "rms": round(float(np.mean(age**2)**0.5), 3)},
        "lip_zoh_rms_stale_ms": round(mc["clocks"]["lip_motion"]["zoh_rms_staleness_ms"], 3),
        "zoh_rmse": round(rmse_zoh, 5),
        "foh_rmse": round(rmse_foh, 5),
        "linear_lookahead_rmse": round(rmse_lin, 5),
        "linear_lookahead_ms": res_lin["lookahead_ms"],
        "zoh_max_jump": round(res_zoh["max_step_jump"], 4),
        "linear_max_jump": round(res_lin["max_step_jump"], 4),
    }


def _run_e18_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    drift = dual_anchor_drift_simulation(
        n_frames=1500, step_sigma=0.025, anchor_alpha=0.18, dim=8, n_trials=64, seed=1704
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Open-loop AR 60 s (1500 frames)", f"empirical={drift['ar_final_rms']:.4f}, theory={drift['theory_ar_final_rms']:.4f}"))
            print(format_trace_step(2, "Dual-Anchor Temporal Forcing (alpha=0.18)", f"empirical={drift['dual_anchor_final_rms']:.4f}, asymp={drift['theory_da_asymp_rms']:.4f} ({drift['drift_reduction_ratio']:.2f}x reduction)"))
        else:
            print(format_trace_step(1, "开环自回归 60 秒漂移 (1500 帧)", f"实测末帧 RMS={drift['ar_final_rms']:.4f}，随机游走理论值={drift['theory_ar_final_rms']:.4f}"))
            print(format_trace_step(2, "双锚点时序牵引 (alpha=0.18)", f"实测末帧 RMS={drift['dual_anchor_final_rms']:.4f}，平稳渐近值={drift['theory_da_asymp_rms']:.4f}（漂移缩减 {drift['drift_reduction_ratio']:.2f} 倍）"))
    return {
        "n_frames": drift["n_frames"],
        "ar_final_rms": round(drift["ar_final_rms"], 4),
        "theory_ar_final_rms": round(drift["theory_ar_final_rms"], 4),
        "dual_anchor_final_rms": round(drift["dual_anchor_final_rms"], 4),
        "theory_da_asymp_rms": round(drift["theory_da_asymp_rms"], 4),
        "drift_reduction_x": round(drift["drift_reduction_ratio"], 2),
    }


def _run_e18_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    t_barge = 80
    t_sec = np.arange(t_barge, dtype=np.float64) / 25.0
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
    b_drain = barge_in_motion_crossfade(spk_traj, lst_traj, interrupt_frame=int_f, fps=25.0, lookahead_frames=8, mode="drain_queue")
    b_damp = barge_in_motion_crossfade(spk_traj, lst_traj, interrupt_frame=int_f, fps=25.0, fade_ms=120.0, mode="damped_cosine")

    n_dyad = 250
    t_d = np.arange(n_dyad, dtype=np.float64) / 25.0
    user_rms = 0.5 * (1.0 + np.sin(2.0 * np.pi * 0.45 * t_d))
    phrase_bounds = np.zeros(n_dyad, dtype=np.float64)
    cue_shape = np.array([0.35, 0.85, 1.0, 0.55], dtype=np.float64)
    for pf in (38, 92, 148, 205):
        phrase_bounds[pf : pf + cue_shape.size] = cue_shape
    dyad = dyadic_listener_backchannel_response(user_rms, phrase_bounds, fps=25.0, reaction_lag_ms=200.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Barge-in peak velocity / silent mouthing", f"hard={b_hard['peak_transition_velocity']:.3f}, drain={b_drain['silent_mouthing_ms']:.0f}ms silent, damped={b_damp['peak_transition_velocity']:.3f}"))
            print(format_trace_step(2, "Dyadic listener vs static idle loop", f"dyadic corr={dyad['dyadic_peak_corr']:.4f} vs static loop={dyad['static_loop_peak_corr']:.4f}"))
        else:
            print(format_trace_step(1, "全双工打断三策略运动学对比", f"硬切峰值速度={b_hard['peak_transition_velocity']:.3f}，排空队列静音空张嘴={b_drain['silent_mouthing_ms']:.0f} ms，阻尼余弦平滑峰值速度={b_damp['peak_transition_velocity']:.3f}"))
            print(format_trace_step(2, "双轨倾听点头响应对比静态循环", f"双轨倾听峰值相关性={dyad['dyadic_peak_corr']:.4f} vs 静态循环={dyad['static_loop_peak_corr']:.4f}"))
    return {
        "hard_drop_peak_vel": round(b_hard["peak_transition_velocity"], 4),
        "hard_drop_peak_acc": round(b_hard["peak_transition_acceleration"], 4),
        "drain_queue_silent_mouth_ms": b_drain["silent_mouthing_ms"],
        "damped_peak_vel": round(b_damp["peak_transition_velocity"], 4),
        "damped_peak_acc": round(b_damp["peak_transition_acceleration"], 4),
        "vel_reduction_vs_hard_x": round(b_hard["peak_transition_velocity"] / b_damp["peak_transition_velocity"], 2),
        "dyadic_peak_corr": round(dyad["dyadic_peak_corr"], 4),
        "static_loop_peak_corr": round(dyad["static_loop_peak_corr"], 4),
    }


def _run_e18_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    asd = av_asd_fusion_score(audio_vad_prob=0.92, face_lip_corrs=np.array([0.08, 0.78, 0.14]), temperature=0.18)
    av_asr = av_asr_noise_resilience([-15.0, -5.0, 0.0, +5.0, +20.0], viseme_homophene_floor=0.36)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "3-face ASD fusion", f"face {asd['selected_face']} conf={asd['selected_confidence']:.4f} (info gain={asd['attribution_info_gain_bits']:.3f} bits)"))
            print(format_trace_step(2, "AV-ASR @ -5 dB & -15 dB", f"WER audio={av_asr['wer_audio_only'][1]:.3f} -> AV={av_asr['wer_av_fusion'][1]:.3f} (SNR gain@20%={av_asr['effective_snr_gain_20pct_db']:.2f} dB)"))
        else:
            print(format_trace_step(1, "三人脸音视频主动说话人检测 (ASD)", f"选中人脸 #{asd['selected_face']}，置信度={asd['selected_confidence']:.4f}（归因信息增益={asd['attribution_info_gain_bits']:.3f} bits）"))
            print(format_trace_step(2, "强噪 AV-ASR (-5 dB 与 -15 dB)", f"纯音频 WER={av_asr['wer_audio_only'][1]:.3f} -> 音视频融合 WER={av_asr['wer_av_fusion'][1]:.3f}（20% WER 等效信噪比增益={av_asr['effective_snr_gain_20pct_db']:.2f} dB）"))
    return {
        "asd_audio_only_max_p": round(float(np.max(asd["audio_only_posterior"])), 4),
        "asd_av_selected_face": asd["selected_face"],
        "asd_av_confidence": round(asd["selected_confidence"], 4),
        "asd_info_gain_bits": round(asd["attribution_info_gain_bits"], 4),
        "wer_audio_neg5db": round(float(av_asr["wer_audio_only"][1]), 4),
        "wer_av_neg5db": round(float(av_asr["wer_av_fusion"][1]), 4),
        "wer_av_neg15db_homophene": round(float(av_asr["wer_av_fusion"][0]), 4),
        "effective_snr_gain_20pct_db": round(av_asr["effective_snr_gain_20pct_db"], 2),
    }


def _run_e18_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    b_vs_1fps = adaptive_vision_token_budget(3600.0, active_ratio=0.25, active_fps=1.0, idle_fps=0.3, naive_fps=1.0, tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0)
    b_idle_only = adaptive_vision_token_budget(3600.0, active_ratio=0.0, active_fps=1.0, idle_fps=0.3, naive_fps=1.0, tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0)
    b_vs_5fps = adaptive_vision_token_budget(3600.0, active_ratio=0.25, active_fps=1.0, idle_fps=0.3, naive_fps=5.0, tokens_per_frame=258, price_per_1m_vision_tokens_usd=1.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Adaptive 1.0/0.3 FPS effective rate (25% active)", f"eff_fps={b_vs_1fps['effective_fps']:.3f} Hz, 1h adaptive={int(round(b_vs_1fps['adaptive_tokens'])):,} tokens vs fixed 1 fps={int(round(b_vs_1fps['naive_tokens'])):,} tokens"))
            print(format_trace_step(2, "Token savings & 1-hour cost comparison", f"-{b_vs_1fps['token_reduction_pct']:.1f}% vs 1 fps, -{b_vs_5fps['token_reduction_pct']:.1f}% vs 5 fps (USD {b_vs_1fps['adaptive_cost_usd']:.4f} vs {b_vs_5fps['naive_cost_usd']:.4f})"))
        else:
            print(format_trace_step(1, "自适应抽帧有效帧率 (活跃占比 25%，1.0/0.3 FPS)", f"等效帧率={b_vs_1fps['effective_fps']:.3f} Hz，1 小时消耗 {int(round(b_vs_1fps['adaptive_tokens'])):,} tokens（对比固定 1 fps={int(round(b_vs_1fps['naive_tokens'])):,} tokens）"))
            print(format_trace_step(2, "1 小时视觉 token 压缩比与费用对比", f"相比 1 fps 省 {b_vs_1fps['token_reduction_pct']:.1f}%，相比 5 fps 省 {b_vs_5fps['token_reduction_pct']:.1f}%（费用 ${b_vs_1fps['adaptive_cost_usd']:.4f} vs ${b_vs_5fps['naive_cost_usd']:.4f}）"))
    return {
        "effective_fps_25pct_active": round(b_vs_1fps["effective_fps"], 3),
        "tokens_1hr_adaptive": int(round(b_vs_1fps["adaptive_tokens"])),
        "tokens_1hr_fixed1fps": int(round(b_vs_1fps["naive_tokens"])),
        "reduction_vs_1fps_pct": round(b_vs_1fps["token_reduction_pct"], 2),
        "idle_tokens_1hr": int(round(b_idle_only["adaptive_tokens"])),
        "idle_reduction_vs_5fps_pct": round(100 * (1 - b_idle_only["adaptive_tokens"] / b_vs_5fps["naive_tokens"]), 2),
        "idle_reduction_vs_1fps_pct": round(b_idle_only["token_reduction_pct"], 2),
        "reduction_vs_5fps_pct": round(b_vs_5fps["token_reduction_pct"], 2),
        "cost_1hr_adaptive_usd": round(b_vs_1fps["adaptive_cost_usd"], 4),
        "cost_1hr_fixed5fps_usd": round(b_vs_5fps["naive_cost_usd"], 4),
    }


def _run_e18_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    gui_steps = [
        {"name": "open_invoice_dashboard", "grounding": "dom", "latency_s": 0.45, "irreversible": False},
        {"name": "filter_q3_invoices", "grounding": "dom", "latency_s": 0.35, "irreversible": False},
        {"name": "locate_canvas_export_btn", "grounding": "pixel", "latency_s": 1.40, "irreversible": False},
        {"name": "submit_wire_transfer", "grounding": "dom", "latency_s": 0.40, "irreversible": True},
    ]
    run_unconfirmed = voice_gui_dispatch_and_rollback(gui_steps, confirmation_granted=False)
    run_confirmed = voice_gui_dispatch_and_rollback(gui_steps, confirmation_granted=True)
    run_bargein = voice_gui_dispatch_and_rollback(gui_steps, barge_in_time_s=1.10, confirmation_granted=True)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Unconfirmed irreversible wire transfer", f"state={run_unconfirmed['final_state']}, blocked={run_unconfirmed['blocked_confirmation_steps']}"))
            print(format_trace_step(2, "Barge-in at t=1.10 s", f"state={run_bargein['final_state']}, rolled_back={run_bargein['rolled_back_steps']}, cancelled={run_bargein['cancelled_steps']}"))
        else:
            print(format_trace_step(1, "未确认的不可逆转账动作拦截", f"最终状态={run_unconfirmed['final_state']}，被拦截步骤={run_unconfirmed['blocked_confirmation_steps']}"))
            print(format_trace_step(2, "t=1.10 s 语音打断回滚与取消", f"最终状态={run_bargein['final_state']}，已回滚={run_bargein['rolled_back_steps']}，已取消={run_bargein['cancelled_steps']}"))
    return {
        "unconfirmed_state": run_unconfirmed["final_state"],
        "unconfirmed_blocked": run_unconfirmed["blocked_confirmation_steps"],
        "confirmed_state": run_confirmed["final_state"],
        "confirmed_total_s": round(run_confirmed["elapsed_s"], 2),
        "confirmed_dom_s": round(run_confirmed["dom_latency_s"], 2),
        "confirmed_pixel_s": round(run_confirmed["pixel_latency_s"], 2),
        "bargein_executed": run_bargein["executed_steps"],
        "bargein_compensation_plan": run_bargein["compensation_plan"],
        "bargein_state": run_bargein["final_state"],
        "bargein_rolled_back": run_bargein["rolled_back_steps"],
        "bargein_cancelled": run_bargein["cancelled_steps"],
    }


def _run_e18_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    sr09 = 16000
    n09 = int(2.56 * sr09)
    t09 = np.arange(n09, dtype=np.float64) / sr09
    rng09 = np.random.default_rng(1709)
    hum = (
        0.38 * np.sin(2.0 * np.pi * 85.0 * t09)
        + 0.22 * np.sin(2.0 * np.pi * 170.0 * t09 + 0.5)
        + 0.14 * np.sin(2.0 * np.pi * 255.0 * t09 + 1.1)
        + 0.008 * rng09.standard_normal(n09)
    )
    sig09 = hum.copy()
    c0, c_len = int(0.80 * sr09), int(0.025 * sr09)
    tc = np.arange(c_len, dtype=np.float64) / sr09
    sig09[c0 : c0 + c_len] += (
        0.26 * np.exp(-tc / 0.0025) * np.sin(2.0 * np.pi * 4200.0 * tc)
        + 0.18 * np.exp(-tc / 0.0018) * np.sin(2.0 * np.pi * 5800.0 * tc)
    )
    s0, s_len = int(1.55 * sr09), int(0.45 * sr09)
    raw_slip = rng09.standard_normal(s_len)
    sp_slip = np.fft.rfft(raw_slip)
    f_slip = np.fft.rfftfreq(s_len, d=1.0 / sr09)
    sp_slip[(f_slip < 2500.0) | (f_slip > 6800.0)] = 0.0
    slip_hf = np.fft.irfft(sp_slip, n=s_len)
    slip_env = np.sin(np.pi * np.linspace(0.0, 1.0, s_len)) ** 0.5
    sig09[s0 : s0 + s_len] += 0.075 * slip_hf / (np.std(slip_hf) + 1e-12) * slip_env

    det09 = contact_acoustic_transient_detector(sig09, sample_rate=sr09, hf_cutoff_hz=2000.0, z_thresh=5.5)
    ev_summary = [
        {"type": e["event_type"], "start_s": round(e["start_s"], 3),
         "reference_onset_s": (c0 if e["event_type"] == "impact_click" else s0) / sr09,
         "first_window_end_s": round(float(det09["frame_ready_s"][np.searchsorted(det09["frame_times_s"], e["start_s"])]), 3),
         "last_window_end_s": round(e["end_s"], 3),
         "online_decision_s": None,
         "dur_ms": round(e["duration_ms"], 1), "kurt": round(e["hf_kurtosis"], 2)}
        for e in det09["events"]
    ]
    if trace:
        ev_str = "; ".join(f"{e['type']}@{e['start_s']:.3f}s (dur={e['dur_ms']:.1f} ms, kurt={e['kurt']:.2f})" for e in ev_summary)
        if lang == "en":
            print(format_trace_step(1, "Motor hum rejection (>2 kHz)", f"{det09['hum_rejection_db']:.2f} dB"))
            print(format_trace_step(2, "Detected contact events", ev_str))
        else:
            print(format_trace_step(1, "伺服电机低频嗡鸣抑制 (>2 kHz 高通)", f"抑制比={det09['hum_rejection_db']:.2f} dB"))
            print(format_trace_step(2, "检出接触声学瞬态事件", ev_str))
    return {
        "hum_rejection_db": round(det09["hum_rejection_db"], 2),
        "n_events": len(det09["events"]),
        "events": ev_summary,
        "impact_onset_err_ms": round(abs(det09["events"][0]["start_s"] - 0.80) * 1000.0, 2) if det09["events"] else None,
    }


def _run_e18_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    vg_local = voiceguard_brake_distance_budget(v0_mps=0.35, a_brake_mps2=2.5, t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0, t_llm_ms=0.0, t_action_chunk_residual_ms=0.0, safety_clearance_m=0.15)
    vla_chunk_avg = voiceguard_brake_distance_budget(v0_mps=0.35, a_brake_mps2=2.5, t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0, t_llm_ms=320.0, t_action_chunk_residual_ms=500.0, safety_clearance_m=0.15)
    vla_chunk_worst = voiceguard_brake_distance_budget(v0_mps=0.35, a_brake_mps2=2.5, t_audio_frame_ms=20.0, t_detect_ms=35.0, t_bus_ms=10.0, t_llm_ms=320.0, t_action_chunk_residual_ms=1000.0, safety_clearance_m=0.15)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Assumed local reaction budget", f"t_react={vg_local['t_react_ms']:.0f} ms, d_stop={vg_local['d_stop_m']*100:.2f} cm <= 15 cm (within illustrative clearance={vg_local['safe']}, v_max={vg_local['v_max_safe_mps']:.3f} m/s)"))
            print(format_trace_step(2, "Assumed cloud LLM + 1.0 s action-chunk VLA budget", f"avg d_stop={vla_chunk_avg['d_stop_m']*100:.2f} cm (within illustrative clearance={vla_chunk_avg['safe']}), worst={vla_chunk_worst['d_stop_m']*100:.2f} cm"))
        else:
            print(format_trace_step(1, "端侧本地急停反应与制动距离", f"反应时间 t_react={vg_local['t_react_ms']:.0f} ms，制动距离 d_stop={vg_local['d_stop_m']*100:.2f} cm <= 15 cm（安全={vg_local['safe']}，安全速度上限 v_max={vg_local['v_max_safe_mps']:.3f} m/s）"))
            print(format_trace_step(2, "云端 LLM + 1.0 s 动作块 VLA 延迟墙", f"平均制动距离={vla_chunk_avg['d_stop_m']*100:.2f} cm（安全={vla_chunk_avg['safe']}），最坏制动距离={vla_chunk_worst['d_stop_m']*100:.2f} cm"))
    return {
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


def _run_e18_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    n_sv = 30
    p_gasp = np.full(n_sv, 0.05)
    p_recoil = np.full(n_sv, 0.05)
    p_verbal = np.full(n_sv, 0.05)
    p_gasp[5:12] = [0.42, 0.68, 0.75, 0.60, 0.45, 0.30, 0.15]
    p_recoil[6:15] = [0.35, 0.65, 0.80, 0.82, 0.78, 0.70, 0.60, 0.50, 0.40]
    p_verbal[12:18] = [0.22, 0.48, 0.88, 0.94, 0.92, 0.85]
    sv = social_vla_failure_gateway(p_gasp, p_recoil, p_verbal, frame_ms=40.0, llr_threshold=3.5)
    if trace:
        saved_cm = 0.35 * (sv["latency_saved_ms"] / 1000.0) * 100.0
        if lang == "en":
            print(format_trace_step(1, "SocialVLA fused vs verbal-only trigger", f"fused={sv['fused_trigger_ms']:.0f} ms vs verbal={sv['verbal_only_trigger_ms']:.0f} ms"))
            print(format_trace_step(2, "Early intervention safety margin (@ 0.35 m/s)", f"saved={sv['latency_saved_ms']:.0f} ms -> prevented {saved_cm:.2f} cm extra arm travel"))
        else:
            print(format_trace_step(1, "SocialVLA 副语言+视觉融合对比纯口令触发", f"多模态融合触发={sv['fused_trigger_ms']:.0f} ms vs 纯口令触发={sv['verbal_only_trigger_ms']:.0f} ms"))
            print(format_trace_step(2, "提前干预安全位移收益 (@ 0.35 m/s)", f"提前 {sv['latency_saved_ms']:.0f} ms 刹车 -> 避免机械臂多滑行 {saved_cm:.2f} cm"))
    return {
        "fused_trigger_ms": sv["fused_trigger_ms"],
        "verbal_only_trigger_ms": sv["verbal_only_trigger_ms"],
        "latency_saved_ms": sv["latency_saved_ms"],
        "extra_arm_travel_prevented_cm_at_0p35mps": round(0.35 * (sv["latency_saved_ms"] / 1000.0) * 100.0, 2),
    }


def _run_e18_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    sg = smart_glasses_edge_cloud_energy_budget(
        battery_mah=200.0, voltage_v=3.85, base_system_mw=160.0,
        edge_front_end_mw=45.0, cloud_av_radio_mw=1450.0, cloud_duty_cycle=0.08, thermal_cap_mw=800.0,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Always-on cloud AV streaming", f"power={sg['always_on_power_mw']:.0f} mW, runtime={sg['always_on_runtime_min']:.1f} min, within 800 mW thermal cap={sg['always_on_within_thermal']}"))
            print(format_trace_step(2, "Edge-gated wake (8% cloud duty cycle)", f"power={sg['gated_power_mw']:.0f} mW, runtime={sg['gated_runtime_min']:.1f} min ({sg['runtime_multiplier_x']:.2f}x longer, thermal_ok={sg['gated_within_thermal']})"))
        else:
            print(format_trace_step(1, "全天候云端音视频直传基线", f"功耗={sg['always_on_power_mw']:.0f} mW，续航仅 {sg['always_on_runtime_min']:.1f} 分钟，满足 800 mW 温控={sg['always_on_within_thermal']}"))
            print(format_trace_step(2, "端侧门控唤醒 (8% 云端占空比)", f"功耗降至 {sg['gated_power_mw']:.0f} mW，续航延至 {sg['gated_runtime_min']:.1f} 分钟（延长 {sg['runtime_multiplier_x']:.2f} 倍，满足温控={sg['gated_within_thermal']}）"))
    return {
        "battery_mwh": round(sg["battery_mwh"], 1),
        "always_on_mw": round(sg["always_on_power_mw"], 1),
        "always_on_min": round(sg["always_on_runtime_min"], 1),
        "always_on_thermal_ok": sg["always_on_within_thermal"],
        "gated_mw": round(sg["gated_power_mw"], 1),
        "gated_min": round(sg["gated_runtime_min"], 1),
        "gated_thermal_ok": sg["gated_within_thermal"],
        "runtime_gain_x": round(sg["runtime_multiplier_x"], 2),
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry & Unified ChapterCLI
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E19-01",
        aliases=("E18-01",), tier=1,
        title_zh="第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA",
        title_en="Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA",
        equations=("Eq. 19-3", "Eq. 19-4"), epistemic="exact",
        section="§19.1.1 & §19.2.1", kernel="ch18/core/multiclock_sync.py", fn=_run_e18_01,
        try_it_zh="将 lookahead_frames 减为 1 帧，观察 muxed_av_ttfa_ms 缩短多少毫秒。",
        try_it_en="Reduce lookahead_frames to 1 to see how many ms muxed_av_ttfa_ms drops.",
    ),
    ExerciseSpec(
        id="E19-02",
        aliases=("E18-02",), tier=3,
        title_zh="SyncNet 口型误差指标、偏移恢复与评测盲点",
        title_en="SyncNet Lip-Sync Error Metrics, Offset Recovery, and Blind Spots",
        equations=("Eq. 19-5", "Eq. 19-6", "Eq. 19-7"), epistemic="exact",
        section="§19.2.1", kernel="ch18/core/multiclock_sync.py", fn=_run_e18_02,
        try_it_zh="把 shift 改为 -2 帧（音频提前 80 ms），确认 estimated_sync_lead_ms 翻正。",
        try_it_en="Change shift to -2 frames (audio leads 80 ms) and confirm positive sync_lead.",
    ),
    ExerciseSpec(
        id="E19-03",
        aliases=("E18-03",), tier=2,
        title_zh="异构多时钟漂移与 25 Hz 至 90 Hz 重采样权衡",
        title_en="Heterogeneous Clock Drift and 25 Hz to 90 Hz Resampling Trade-Offs",
        equations=("Eq. 19-1", "Eq. 19-2"), epistemic="exact",
        section="§19.1.1", kernel="ch18/core/multiclock_sync.py", fn=_run_e18_03,
        try_it_zh="调整持续时长 duration_s 与晶振频偏 ppm_drift（如 20 ppm），计算需要多长时间漂移才会触碰 40 ms 边界。",
        try_it_en="Vary duration_s and clock drift ppm_drift (e.g., 20 ppm) to compute how long before skew hits 40 ms.",
    ),
    ExerciseSpec(
        id="E19-04",
        aliases=("E18-04",), tier=2,
        title_zh="长时自回归随机游走漂移 vs. 双锚点平稳收敛",
        title_en="Minute-Scale Open-Loop AR Drift vs. Dual-Anchor Stationary Convergence",
        equations=("Eq. 19-8", "Eq. 19-9", "Eq. 19-10"), epistemic="mechanistic_toy",
        section="§19.2.2", kernel="ch18/core/avatar_rendering.py", fn=_run_e18_04,
        try_it_zh="将 anchor_alpha 降至 0.05，验证平稳渐近底噪随 1/sqrt(2*alpha) 抬升。",
        try_it_en="Lower anchor_alpha to 0.05 to observe the 1/sqrt(2*alpha) stationary floor rise.",
    ),
    ExerciseSpec(
        id="E19-05",
        aliases=("E18-05",), tier=3,
        title_zh="全双工打断三策略运动学对比与双轨倾听相关性",
        title_en="Three-Policy Full-Duplex Barge-In and Dyadic Listener Correlation",
        equations=("Eq. 19-11",), epistemic="mechanistic_toy",
        section="§19.2.4", kernel="ch18/core/avatar_rendering.py", fn=_run_e18_05,
        try_it_zh="把 fade_ms 从 120 ms 延长到 240 ms，比较峰值加速度下降与口型尾影时长。",
        try_it_en="Extend fade_ms from 120 ms to 240 ms to compare peak jerk drop vs. fade tail.",
    ),
    ExerciseSpec(
        id="E19-06",
        aliases=("E18-06",), tier=4,
        title_zh="三人脸主动说话人检测（ASD）与 AV-ASR 同口型天花板",
        title_en="Three-Face Active Speaker Detection (ASD) and AV-ASR Homophene Ceiling",
        equations=("Eq. 19-12", "Eq. 19-13", "Eq. 19-14"), epistemic="stylized_model",
        section="§19.3.1–18.3.2", kernel="ch18/core/avatar_rendering.py", fn=_run_e18_06,
        try_it_zh="将 viseme_homophene_floor 设为 0.25，观察 20% WER 下的有效 SNR 增益变化。",
        try_it_en="Lower viseme_homophene_floor to 0.25 and check effective SNR gain at 20% WER.",
    ),
    ExerciseSpec(
        id="E19-07",
        aliases=("E18-07",), tier=1,
        title_zh="实时看屏自适应抽帧 token 与费用账本",
        title_en="Live Screen Adaptive Frame-Throttling Token and Cost Ledger",
        equations=("Eq. 19-15",), epistemic="exact",
        section="§19.4.1", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_07,
        try_it_zh="将 active_ratio 改为 0.50，核算 1 小时视频 token 压缩比与费用。",
        try_it_en="Raise active_ratio to 0.50 to recompute 1-hour vision token savings and cost.",
    ),
    ExerciseSpec(
        id="E19-08",
        aliases=("E18-08",), tier=3,
        title_zh="Voice-to-GUI 混合定位、打断回滚与不可逆确认门控",
        title_en="Voice-to-GUI Hybrid Grounding, Barge-In Rollback, and Confirmation Gate",
        equations=("§19.4.2",), epistemic="mechanistic_toy",
        section="§19.4.2", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_08,
        try_it_zh="把 barge_in_time_s 移至 0.60 s，观察仅第 1 步被回滚而第 2–4 步被取消。",
        try_it_en="Move barge_in_time_s to 0.60 s to see step 1 rolled back and steps 2-4 cancelled.",
    ),
    ExerciseSpec(
        id="E19-09",
        aliases=("E18-09",), tier=4,
        title_zh="Audio-VLA 接触声学高频隔离与撞击/打滑峰度鉴别",
        title_en="Audio-VLA Contact-Acoustic High-Pass Isolation and Impact vs. Slip Kurtosis",
        equations=("Eq. 19-16", "Eq. 19-17", "Eq. 19-18"), epistemic="exact",
        section="§19.5.2", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_09,
        try_it_zh="将 hf_cutoff_hz 降到 200 Hz，验证伺服电机低频嗡鸣如何淹没接触瞬态。",
        try_it_en="Drop hf_cutoff_hz to 200 Hz to see servo hum swamp high-frequency contact cues.",
    ),
    ExerciseSpec(
        id="E19-10",
        aliases=("E18-10",), tier=2,
        title_zh="VoiceGuard 本地急停运动学包络 vs. 动作块延迟墙",
        title_en="VoiceGuard Local E-Stop Kinematics vs. Action-Chunk Latency Wall",
        equations=("Eq. 19-19", "Eq. 19-20"), epistemic="exact",
        section="§19.5.3", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_10,
        try_it_zh="把初速 v0_mps 调到 0.80 m/s 或改变制动减速度 a_brake_mps2，固定教学反应预算 65 ms，比较反应阶段与制动阶段的位移。",
        try_it_en="Vary initial speed v0_mps (e.g., 0.80 m/s) or braking deceleration a_brake_mps2 at a 65 ms reaction budget to compare reaction and braking distances.",
    ),
    ExerciseSpec(
        id="E19-11",
        aliases=("E18-11",), tier=4,
        title_zh="SocialVLA 副语言惊呼与视觉退缩多模态提前干预",
        title_en="SocialVLA Paralinguistic Gasp and Visual Recoil Early Intervention",
        equations=("Eq. 19-21",), epistemic="exact",
        section="§19.5.3", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_11,
        try_it_zh="调高 llr_threshold 至 4.5，权衡提前触发毫秒数与误停概率。",
        try_it_en="Raise llr_threshold to 4.5 to trade off saved latency against false holds.",
    ),
    ExerciseSpec(
        id="E19-12",
        aliases=("E18-12",), tier=1,
        title_zh="智能眼镜 770 mWh 端云协同功耗与温控续航核算",
        title_en="Smart-Glasses 770 mWh Edge-Cloud Power, Thermal, and Runtime Ledger",
        equations=("Eq. 19-22",), epistemic="exact",
        section="§19.5.4", kernel="ch18/core/gui_and_audiovla.py", fn=_run_e18_12,
        try_it_zh="把 cloud_duty_cycle 推高到 0.50，定位何时突破 800 mW 镜腿温控红线。",
        try_it_en="Raise cloud_duty_cycle to 0.50 to locate where temple power breaches 800 mW.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch18",
        title_zh="第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA",
        title_en="Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E18-01..E18-12 deterministically on CPU (< 0.25 s) and return verified summaries."""
    return _build_cli().run_all()


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
