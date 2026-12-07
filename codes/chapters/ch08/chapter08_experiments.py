"""Chapter 8 runnable zero-GPU experiments E08-01 through E08-16 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments
"""
from __future__ import annotations

import math
import time

import numpy as np

from codes.chapters.ch08.core.av_sync_sam_audio import (
    audio_sink_token_attention,
    dac_vae_dual_stem_pack,
    dac_vae_dual_stem_unpack,
    dual_stem_energy_conservation_audit,
    encode_span_anchor_prompts,
    estimate_av_desync_ms,
    frechet_gaussian_distance,
    project_mixture_consistent_dual_stem,
    rerank_candidates_clap_saj,
    sam_audio_dual_stem_ode_sample,
    scaled_rope_av_phase_alignment,
    si_sdr_db,
)
from codes.chapters.ch08.core.flow_matching_dit import (
    adaln_zero_block_jacobian_wrt_input,
    adaln_zero_dit_block,
    compare_otcfm_vs_curved_vp_ode,
    dual_cfg_pareto_audit,
    dual_cfg_velocity,
    masked_ode_inpaint,
    music_longform_drift_simulate,
    repa_cosine_alignment_loss,
    sinusoidal_timestep_embedding,
    timing_conditioning_embed,
    v_prediction_forward_and_inverse,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E08-01..E08-16 deterministically on CPU and return verified summaries."""
    out: dict[str, dict] = {}

    # E08-01: AdaLN-Zero DiT identity initialization & non-zero timestep modulation
    rng1 = np.random.default_rng(801)
    x_toy = rng1.standard_normal((4, 8))
    c_tau = sinusoidal_timestep_embedding(0.35, dim=16)
    w_attn = rng1.standard_normal((8, 8)) * 0.35
    w_ffn = rng1.standard_normal((8, 8)) * 0.35

    def attn_fn(h: np.ndarray) -> np.ndarray:
        return np.tanh(h @ w_attn)

    def ffn_fn(h: np.ndarray) -> np.ndarray:
        return np.tanh(h @ w_ffn)

    w_zero = np.zeros((48, 16), dtype=np.float64)
    b_zero = np.zeros(48, dtype=np.float64)
    blk_zero = adaln_zero_dit_block(x_toy, c_tau, w_zero, b_zero, attn_fn, ffn_fn)
    jac_zero = adaln_zero_block_jacobian_wrt_input(x_toy[:2, :4], c_tau, np.zeros((24, 16)), np.zeros(24),
                                                   lambda h: np.tanh(h @ w_attn[:4, :4]),
                                                   lambda h: np.tanh(h @ w_ffn[:4, :4]))
    w_act = rng1.standard_normal((48, 16)) * 0.25
    b_act = np.zeros(48, dtype=np.float64)
    blk_act = adaln_zero_dit_block(x_toy, c_tau, w_act, b_act, attn_fn, ffn_fn)
    out["E08-01"] = {
        "zero_init_identity_err": float(np.max(np.abs(blk_zero["out"] - x_toy))),
        "zero_init_jacobian_err": round(float(np.max(np.abs(jac_zero - np.eye(8)))), 12),
        "active_delta_l2": round(float(np.linalg.norm(blk_act["out"] - x_toy)), 6),
        "active_alpha1_l2": round(float(np.linalg.norm(blk_act["alpha1"])), 6),
    }

    # E08-02: v-prediction LDM exact algebraic inverse & extreme-SNR stability
    z1_toy = np.array([1.2, -0.8, 0.5, -1.5], dtype=np.float64)
    eps_toy = np.array([-0.4, 0.9, -1.1, 0.7], dtype=np.float64)
    vp_low = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.05)
    vp_mid = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.50)
    vp_high = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.95)
    # Epsilon-prediction error amplification factor 1 / alpha(tau) vs v-prediction bounded factor sigma(tau)
    eps_amp_low_snr = 1.0 / vp_low["alpha"]
    v_amp_low_snr = vp_low["sigma"]
    out["E08-02"] = {
        "tau005_snr_db": round(10.0 * math.log10(vp_low["snr"]), 3),
        "tau050_snr_db": round(10.0 * math.log10(vp_mid["snr"]), 3),
        "tau095_snr_db": round(10.0 * math.log10(vp_high["snr"]), 3),
        "max_z1_recon_err": max(vp_low["z1_recon_err"], vp_mid["z1_recon_err"], vp_high["z1_recon_err"]),
        "eps_pred_z1_amp_at_tau005": round(float(eps_amp_low_snr), 4),
        "v_pred_z1_amp_at_tau005": round(float(v_amp_low_snr), 4),
    }

    # E08-03: OT-CFM straightness vs. curved VP path curvature & ODE step error
    z0_path = np.array([1.0, 0.0, -0.8, 0.6], dtype=np.float64)
    z1_path = np.array([-0.5, 1.2, 0.9, -0.4], dtype=np.float64)
    cmp = compare_otcfm_vs_curved_vp_ode(z0_path, z1_path, step_counts=(1, 4, 8, 16))
    out["E08-03"] = {
        "ot_tortuosity": round(cmp["ot_metrics"]["tortuosity"], 6),
        "ot_rf_curvature": round(cmp["ot_metrics"]["rf_curvature"], 12),
        "curved_tortuosity": round(cmp["curved_metrics"]["tortuosity"], 6),
        "curved_rf_curvature": round(cmp["curved_metrics"]["rf_curvature"], 6),
        "ot_euler_1step_err": round(cmp["errors_by_steps"][1]["ot_euler_err"], 12),
        "curved_euler_4step_err": round(cmp["errors_by_steps"][4]["curved_euler_err"], 6),
        "curved_midpoint_4step_err": round(cmp["errors_by_steps"][4]["curved_midpoint_err"], 6),
        "curved_midpoint_16step_err": round(cmp["errors_by_steps"][16]["curved_midpoint_err"], 6),
    }

    # E08-04: Stable Audio timing conditioning (seconds_start, seconds_total) disambiguation
    e_intro = timing_conditioning_embed(0.0, 180.0, window_seconds=10.0, dim=32)
    e_chorus = timing_conditioning_embed(60.0, 180.0, window_seconds=10.0, dim=32)
    e_outro = timing_conditioning_embed(170.0, 180.0, window_seconds=10.0, dim=32)
    e_short = timing_conditioning_embed(0.0, 10.0, window_seconds=10.0, dim=32)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    out["E08-04"] = {
        "intro_progress_end": round(float(e_intro["progress_end"]), 4),
        "outro_progress_end": round(float(e_outro["progress_end"]), 4),
        "short_progress_end": round(float(e_short["progress_end"]), 4),
        "cos_intro_vs_outro": round(_cos(e_intro["embedding"], e_outro["embedding"]), 4),
        "cos_intro_vs_short": round(_cos(e_intro["embedding"], e_short["embedding"]), 4),
        "cos_chorus_vs_outro": round(_cos(e_chorus["embedding"], e_outro["embedding"]), 4),
    }

    # E08-05: Dual-CFG velocity decomposition, telescoping identity & Pareto overshoot
    vu = np.array([0.2, -0.1, 0.15, 0.05], dtype=np.float64)
    v1 = np.array([0.8, 0.3, 0.15, -0.05], dtype=np.float64)
    v12 = np.array([0.9, 0.4, 0.85, 0.55], dtype=np.float64)
    v_dual_eq = dual_cfg_velocity(vu, v1, v12, w_1=4.0, w_2=4.0)
    v_single = vu + 4.0 * (v12 - vu)
    v_unguided = dual_cfg_velocity(vu, v1, v12, w_1=1.0, w_2=1.0)
    pareto = dual_cfg_pareto_audit(vu, v1, v12, w1_grid=[3.0], w2_grid=[1.0, 3.0, 6.0, 10.0], clip_radius=3.5)
    out["E08-05"] = {
        "telescope_err": float(np.max(np.abs(v_dual_eq - v_single))),
        "unguided_recovery_err": float(np.max(np.abs(v_unguided - v12))),
        "nfe_ratio_dual_vs_single": 1.5,
        "w2_1_clip_dist": round(pareto[0]["clip_distortion"], 6),
        "w2_3_clip_dist": round(pareto[1]["clip_distortion"], 6),
        "w2_6_clip_dist": round(pareto[2]["clip_distortion"], 6),
        "w2_10_clip_dist": round(pareto[3]["clip_distortion"], 6),
    }

    # E08-06: Masked-ODE audio inpainting / DAW repainting
    rng6 = np.random.default_rng(806)
    t_inp, d_inp = 32, 6
    grid_t = np.linspace(0.0, 2.0 * math.pi, t_inp)
    z_clean = np.stack([np.sin(grid_t + 0.4 * j) for j in range(d_inp)], axis=1)
    mask_gen = np.zeros(t_inp, dtype=np.float64)
    mask_gen[10:22] = 1.0
    z0_inp = rng6.standard_normal((t_inp, d_inp))

    def inpaint_vel(z_cur: np.ndarray, tau: float, z_k: np.ndarray, m_bin: np.ndarray) -> np.ndarray:
        # Target velocity with zero-mean S-curve swirl so exact ODE lands on z_clean at tau=1
        v_true = z_clean - z0_inp
        swirl = 0.25 * math.sin(2.0 * math.pi * tau) * np.roll(v_true, 1, axis=1)
        _ = (z_cur, z_k, m_bin)
        return v_true + swirl

    inp_res = masked_ode_inpaint(z_clean, mask_gen, z0_inp, inpaint_vel, n_steps=16, method="midpoint")
    masked_rmse = float(np.sqrt(np.mean((inp_res["z_final"][10:22] - z_clean[10:22]) ** 2)))
    seam_jump_inpaint = float(np.linalg.norm(inp_res["z_final"][10] - inp_res["z_final"][9]))
    seam_jump_naive_zero = float(np.linalg.norm(np.zeros(d_inp) - z_clean[9]))
    out["E08-06"] = {
        "n_masked_frames": int(np.sum(mask_gen)),
        "unmasked_max_err": float(inp_res["unmasked_max_err"]),
        "inpainted_rmse": round(masked_rmse, 6),
        "seam_jump_inpainted": round(seam_jump_inpaint, 4),
        "seam_jump_zero_cut": round(seam_jump_naive_zero, 4),
    }

    # E08-07: REPA intermediate-layer cosine alignment loss & finite-diff gradient
    rng7 = np.random.default_rng(807)
    h_dit = rng7.standard_normal((24, 10))
    y_ssl = rng7.standard_normal((24, 8))
    w_repa = rng7.standard_normal((8, 10)) * 0.2
    b_repa = np.zeros(8, dtype=np.float64)
    init_repa = repa_cosine_alignment_loss(h_dit, y_ssl, w_repa, b_repa)
    # Finite-difference check on one entry of w_repa
    eps_fd = 1e-6
    wp, wm = w_repa.copy(), w_repa.copy()
    wp[2, 5] += eps_fd
    wm[2, 5] -= eps_fd
    fd_val = (
        repa_cosine_alignment_loss(h_dit, y_ssl, wp, b_repa)["loss"]
        - repa_cosine_alignment_loss(h_dit, y_ssl, wm, b_repa)["loss"]
    ) / (2.0 * eps_fd)
    grad_err = abs(float(init_repa["grad_w"][2, 5]) - fd_val)
    # 60 GD steps optimizing projector alignment
    w_opt = w_repa.copy()
    for _ in range(60):
        step_r = repa_cosine_alignment_loss(h_dit, y_ssl, w_opt, b_repa)
        w_opt -= 0.5 * step_r["grad_w"]
    final_repa = repa_cosine_alignment_loss(h_dit, y_ssl, w_opt, b_repa)
    out["E08-07"] = {
        "init_mean_cosine": round(float(init_repa["mean_cosine"]), 4),
        "final_mean_cosine": round(float(final_repa["mean_cosine"]), 4),
        "grad_fd_err": grad_err,
    }

    # E08-08: 4-minute full-song token budgets & long-form rhythm drift simulation
    dur_song_s = 240.0
    drift = music_longform_drift_simulate(n_bars=96, bpm=120.0, ar_jitter_ms=14.0, ar_bias_ms=2.5, hybrid_sigma_ms=12.0)
    out["E08-08"] = {
        "musicgen_50hz_4cb_tokens": int(round(dur_song_s * 50.0 * 4)),
        "stable_audio2_21p5hz_frames": int(round(dur_song_s * 21.5)),
        "heartcodec_12p5hz_frames": int(round(dur_song_s * 12.5)),
        "diffrhythm2_5hz_frames": int(round(dur_song_s * 5.0)),
        "bar96_ar_rms_ms": round(drift["final_ar_rms_ms"], 2),
        "bar96_ar_theory_ms": round(float(drift["ar_rms_theory_ms"][-1]), 2),
        "bar96_anchor_rms_ms": round(drift["final_anchor_rms_ms"], 2),
        "bar96_hybrid_dit_rms_ms": round(drift["final_hybrid_rms_ms"], 2),
    }

    # E08-09: Symbolic (ABC/MIDI) vs. raw-audio 12.5 Hz pooling temporal/pitch complementarity
    # 16th-note rapid arpeggio at 160 BPM -> inter-onset interval (IOI) = 60 / (160 * 4) = 93.75 ms;
    # 32nd-note trill -> 46.875 ms < 80 ms frame step of 12.5 Hz codec (2 notes collide into 1 frame!)
    bpm_fast = 160.0
    ioi_16th_ms = 60000.0 / (bpm_fast * 4.0)
    ioi_32nd_ms = 60000.0 / (bpm_fast * 8.0)
    frame_12p5_ms = 1000.0 / 12.5
    onsets_ms = np.arange(8) * ioi_32nd_ms  # 8 rapid 32nd-note hits
    unique_12p5_frames = int(np.unique(np.floor(onsets_ms / frame_12p5_ms)).size)
    # Symbolic MIDI pitch-interval exactness (C4=60, E4=64, G4=67 -> major 3rd = 400 cents, 5th = 700 cents)
    midi_notes = [60, 64, 67]
    semitone_intervals = [midi_notes[1] - midi_notes[0], midi_notes[2] - midi_notes[0]]
    out["E08-09"] = {
        "ioi_16th_ms": round(ioi_16th_ms, 3),
        "ioi_32nd_ms": round(ioi_32nd_ms, 3),
        "codec_12p5hz_frame_ms": frame_12p5_ms,
        "notes_in_32nd_run": int(onsets_ms.size),
        "distinct_12p5hz_frames_hit": unique_12p5_frames,
        "collision_collapse_ratio": round(1.0 - unique_12p5_frames / onsets_ms.size, 4),
        "symbolic_major_triad_semitones": semitone_intervals,
    }

    # E08-10: Audio-visual cross-correlation onset DeSync estimator across known lags
    fr = 100.0
    t_grid = np.arange(300, dtype=np.float64) / fr  # 3.0 s at 100 Hz
    imp_times = (0.50, 1.15, 1.80, 2.35)
    v_env = sum(np.exp(-0.5 * ((t_grid - t0) / 0.015) ** 2) for t0 in imp_times)
    test_lags_ms = (-80.0, -30.0, 0.0, 40.0, 120.0, 200.0)
    lag_errs: list[float] = []
    human_flags: dict[str, bool] = {}
    for lag in test_lags_ms:
        a_env = sum(np.exp(-0.5 * ((t_grid - (t0 + lag / 1000.0)) / 0.015) ** 2) for t0 in imp_times)
        est = estimate_av_desync_ms(v_env, a_env, frame_rate_hz=fr, max_lag_ms=300.0)
        lag_errs.append(abs(float(est["offset_ms"]) - lag))
        human_flags[f"{int(lag):+d}ms"] = bool(est["within_human_tolerance"])
    out["E08-10"] = {
        "max_estimation_err_ms": round(max(lag_errs), 4),
        "human_tolerance_flags": human_flags,
    }

    # E08-11: Heterogeneous frame-rate Scaled RoPE (MMAudio/Ovi) & Audio Sink Identity RoPE
    rope_1s = scaled_rope_av_phase_alignment(audio_fps=43.06640625, video_fps=25.0, dim=64, real_time_s=1.0)
    rope_3s = scaled_rope_av_phase_alignment(audio_fps=43.06640625, video_fps=25.0, dim=64, real_time_s=3.5)
    rng11 = np.random.default_rng(811)
    q_s = np.ones((4, 8), dtype=np.float64) * 0.5
    k_noise = rng11.standard_normal((12, 8)) * 0.1
    v_noise = rng11.standard_normal((12, 8)) * 1.5
    k_sink = np.ones((1, 8), dtype=np.float64) * 2.5
    v_sink = np.zeros((1, 8), dtype=np.float64)
    no_sink = audio_sink_token_attention(q_s, k_noise, v_noise)
    with_sink = audio_sink_token_attention(q_s, k_noise, v_noise, k_sink=k_sink, v_sink=v_sink)
    out["E08-11"] = {
        "scaled_rope_err_1s_rad": rope_1s["scaled_max_phase_err_rad"],
        "unscaled_rope_err_1s_rad": round(rope_1s["unscaled_max_phase_err_rad"], 4),
        "scaled_rope_err_3p5s_rad": rope_3s["scaled_max_phase_err_rad"],
        "sink_absorbed_mass": round(float(with_sink["mean_sink_mass"]), 4),
        "no_sink_out_norm": round(float(no_sink["out_norm"]), 4),
        "with_sink_out_norm": round(float(with_sink["out_norm"]), 4),
    }

    # E08-12: Minimal Operational Metric Box #3 — Closed-Form FAD & CLAP Cosine Alignment
    mu_r = np.array([0.0, 0.0, 0.0, 0.0])
    cov_r = np.diag([1.0, 0.64, 0.25, 0.16])
    mu_g = np.array([0.5, -0.3, 0.2, 0.1])
    cov_g = np.diag([1.44, 0.81, 0.36, 0.25])
    # Exact analytical diagonal FAD: ||mu_r - mu_g||^2 + sum((sqrt(s_r) - sqrt(s_g))^2)
    fad_zero = frechet_gaussian_distance(mu_r, cov_r, mu_r, cov_r)
    fad_val = frechet_gaussian_distance(mu_r, cov_r, mu_g, cov_g)
    fad_analytic = float(np.sum((mu_r - mu_g) ** 2) + np.sum((np.sqrt(np.diag(cov_r)) - np.sqrt(np.diag(cov_g))) ** 2))
    # CLAP cosine matched vs mismatched
    e_aud = np.array([0.8, 0.5, 0.2, -0.1])
    e_txt_match = np.array([0.75, 0.55, 0.25, -0.05])
    e_txt_wrong = np.array([-0.4, 0.1, 0.7, 0.6])
    clap_match = float(np.dot(e_aud, e_txt_match) / (np.linalg.norm(e_aud) * np.linalg.norm(e_txt_match)))
    clap_wrong = float(np.dot(e_aud, e_txt_wrong) / (np.linalg.norm(e_aud) * np.linalg.norm(e_txt_wrong)))
    out["E08-12"] = {
        "fad_identical": fad_zero,
        "fad_shifted": round(fad_val, 6),
        "fad_analytic_err": abs(fad_val - fad_analytic),
        "clap_matched_cos": round(clap_match, 4),
        "clap_mismatched_cos": round(clap_wrong, 4),
    }

    # E08-13: Meta SAM Audio DAC-VAE 48 kHz/25 Hz specs & 16-step Midpoint vs 4-step Euler ODE
    sr_sam, fps_sam = 48000, 25
    compression_sam = sr_sam // fps_sam
    rng13 = np.random.default_rng(813)
    zt_true = rng13.standard_normal((25, 128)) * 0.6
    zr_true = rng13.standard_normal((25, 128)) * 0.6
    packed = dac_vae_dual_stem_pack(zt_true, zr_true)
    zt_u, zr_u = dac_vae_dual_stem_unpack(packed)
    z0_dual = rng13.standard_normal((25, 256))
    ode_eu4 = sam_audio_dual_stem_ode_sample(zt_true, zr_true, z0_dual, n_steps=4, cfg_scale=1.0, method="euler")
    ode_mp16 = sam_audio_dual_stem_ode_sample(zt_true, zr_true, z0_dual, n_steps=16, cfg_scale=1.0, method="midpoint")
    ode_mp16_cfg = sam_audio_dual_stem_ode_sample(zt_true, zr_true, z0_dual, n_steps=16, cfg_scale=3.0, method="midpoint")
    out["E08-13"] = {
        "compression_ratio": compression_sam,
        "frame_ms": round(1000.0 / fps_sam, 2),
        "packed_shape": list(packed.shape),
        "unpack_err": float(np.max(np.abs(zt_u - zt_true)) + np.max(np.abs(zr_u - zr_true))),
        "euler4_latent_rmse": round(float(ode_eu4["latent_rmse"]), 6),
        "midpoint16_latent_rmse": round(float(ode_mp16["latent_rmse"]), 6),
        "midpoint16_cfg3_nfe": int(ode_mp16_cfg["nfe"]),
    }

    # E08-14: Dual-stem energy conservation audit & SI-SDR scale invariance
    rng14 = np.random.default_rng(814)
    n_w = 2048
    tt = np.arange(n_w, dtype=np.float64) / 16000.0
    s_tgt = 0.7 * np.sin(2.0 * math.pi * 330.0 * tt) + 0.3 * np.sin(2.0 * math.pi * 660.0 * tt)
    s_res = 0.6 * np.sin(2.0 * math.pi * 520.0 * tt) + 0.25 * rng14.standard_normal(n_w)
    s_mix = s_tgt + s_res
    # Unconstrained separation with residual bleed + bias error
    est_t_raw = 0.92 * s_tgt + 0.14 * s_res + 0.05 * rng14.standard_normal(n_w)
    est_r_raw = 0.88 * s_res + 0.10 * s_tgt + 0.05 * rng14.standard_normal(n_w)
    aud_raw = dual_stem_energy_conservation_audit(s_mix, est_t_raw, est_r_raw, s_tgt, s_res)
    est_t_proj, est_r_proj = project_mixture_consistent_dual_stem(s_mix, est_t_raw, est_r_raw)
    aud_proj = dual_stem_energy_conservation_audit(s_mix, est_t_proj, est_r_proj, s_tgt, s_res)
    sisdr_orig = si_sdr_db(s_tgt, est_t_proj)
    sisdr_scaled = si_sdr_db(s_tgt, 3.7 * est_t_proj)
    out["E08-14"] = {
        "scale_invariance_err_db": abs(sisdr_orig - sisdr_scaled),
        "raw_consistency_rel_l2": round(aud_raw["consistency_rel_l2"], 6),
        "proj_consistency_rel_l2": aud_proj["consistency_rel_l2"],
        "mix_sisdr_db": round(aud_proj["mix_sisdr_db"], 3),
        "proj_target_sisdr_db": round(aud_proj["target_sisdr_db"], 3),
        "proj_target_sisdri_db": round(aud_proj["target_sisdri_db"], 3),
    }

    # E08-15: SAM Audio frame-level temporal span anchors & multimodal channel concat
    span_res = encode_span_anchor_prompts(n_frames=75, frame_rate_hz=25.0, spans_sec=[(0.4, 1.0), (1.8, 2.4)], embed_dim=16)
    # Channel-wise concatenation: [x_tau (256) || z_mix (128) || c_vis (64) || c_span (16)] = 464
    total_channels = 256 + 128 + 64 + int(span_res["embeddings"].shape[1])
    out["E08-15"] = {
        "n_frames_3s_at_25hz": 75,
        "n_active_frames": int(span_res["n_active_frames"]),
        "active_fraction": round(int(span_res["n_active_frames"]) / 75.0, 4),
        "concat_channel_dim": total_channels,
    }

    # E08-16: Test-time Best-of-k candidate reranking (CLAP + SAJ, k=1..8) vs. judge-mismatch risk
    rng16 = np.random.default_rng(816)
    n_trials = 60
    prompt_vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    gains_by_k: dict[int, float] = {}
    for k_cands in (1, 2, 4, 8):
        true_selected = []
        true_random = []
        for _ in range(n_trials):
            true_q = rng16.normal(10.0, 2.5, size=k_cands)  # True SI-SDR in dB
            # Correlated CLAP embedding alignment + SAJ judge score
            align_coeff = np.clip((true_q - 6.0) / 10.0, 0.05, 0.98)
            noise_vecs = rng16.standard_normal((k_cands, 8)) * 0.25
            cand_embs = align_coeff[:, None] * prompt_vec[None, :] + noise_vecs
            saj_s = 0.5 + 0.08 * (true_q - 10.0) + rng16.normal(0.0, 0.06, size=k_cands)
            rr = rerank_candidates_clap_saj(cand_embs, prompt_vec, saj_s, w_clap=0.5, w_saj=0.5, top_k=1)
            true_selected.append(float(true_q[rr["best_index"]]))
            true_random.append(float(true_q[0]))
        gains_by_k[k_cands] = round(float(np.mean(true_selected) - np.mean(true_random)), 3)

    # Judge-mismatch anti-example: uncorrelated random judge yields ~0 gain
    mismatch_gains = []
    for _ in range(n_trials):
        true_q = rng16.normal(10.0, 2.5, size=8)
        cand_embs = rng16.standard_normal((8, 8))
        saj_rand = rng16.normal(0.0, 1.0, size=8)
        rr = rerank_candidates_clap_saj(cand_embs, prompt_vec, saj_rand, w_clap=0.5, w_saj=0.5, top_k=1)
        mismatch_gains.append(float(true_q[rr["best_index"]] - np.mean(true_q)))
    out["E08-16"] = {
        "best_of_k_sisdr_gain_db": gains_by_k,
        "uncorrelated_judge_gain_db": round(float(np.mean(mismatch_gains)), 3),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"=== Chapter 8 Zero-GPU Experiments (E08-01 .. E08-16) | elapsed={elapsed:.3f}s ===")
    for key, val in results.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
