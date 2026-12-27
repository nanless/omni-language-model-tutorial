"""Chapter 8 runnable zero-GPU experiments E08-01 through E08-16 (< 0.5 s CPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments --list
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments --exercise E08-01 --trace
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch08.chapter08_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import math
import sys
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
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


# ---------------------------------------------------------------------------
# Individual exercise runners (E08-01 .. E08-16)
# ---------------------------------------------------------------------------


def _run_e08_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-01 [T3]: AdaLN-Zero DiT identity initialization & non-zero timestep modulation."""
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
    jac_zero = adaln_zero_block_jacobian_wrt_input(
        x_toy[:2, :4], c_tau, np.zeros((24, 16)), np.zeros(24),
        lambda h: np.tanh(h @ w_attn[:4, :4]),
        lambda h: np.tanh(h @ w_ffn[:4, :4]),
    )
    w_act = rng1.standard_normal((48, 16)) * 0.25
    b_act = np.zeros(48, dtype=np.float64)
    blk_act = adaln_zero_dit_block(x_toy, c_tau, w_act, b_act, attn_fn, ffn_fn)

    zero_id_err = float(np.max(np.abs(blk_zero["out"] - x_toy)))
    zero_jac_err = round(float(np.max(np.abs(jac_zero - np.eye(8)))), 12)
    active_delta_l2 = round(float(np.linalg.norm(blk_act["out"] - x_toy)), 6)
    active_alpha1_l2 = round(float(np.linalg.norm(blk_act["alpha1"])), 6)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Sinusoidal timestep embedding tau=0.35", c_tau))
            print(format_trace_step(2, "Zero-init AdaLN block (W=0, b=0) -> z == x", f"max|z-x|={zero_id_err:.2e}, max|dz/dx - I|={zero_jac_err:.2e}"))
            print(format_trace_step(3, "Active AdaLN modulation (W!=0)", f"||z-x||_2={active_delta_l2:.6f}, ||alpha1||_2={active_alpha1_l2:.6f}"))
        else:
            print(format_trace_step(1, "正弦流时间嵌入 tau=0.35", c_tau))
            print(format_trace_step(2, "零初始化 AdaLN 块 (W=0, b=0) -> 严格恒等", f"max|z-x|={zero_id_err:.2e}, max|dz/dx - I|={zero_jac_err:.2e}"))
            print(format_trace_step(3, "非零调制激活后残差变化", f"||z-x||_2={active_delta_l2:.6f}, ||alpha1||_2={active_alpha1_l2:.6f}"))

    return {
        "zero_init_identity_err": zero_id_err,
        "zero_init_jacobian_err": zero_jac_err,
        "active_delta_l2": active_delta_l2,
        "active_alpha1_l2": active_alpha1_l2,
    }


def _run_e08_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-02 [T1]: v-prediction LDM exact algebraic inverse & extreme-SNR stability."""
    z1_toy = np.array([1.2, -0.8, 0.5, -1.5], dtype=np.float64)
    eps_toy = np.array([-0.4, 0.9, -1.1, 0.7], dtype=np.float64)
    vp_low = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.05)
    vp_mid = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.50)
    vp_high = v_prediction_forward_and_inverse(z1_toy, eps_toy, tau=0.95)
    eps_amp_low_snr = vp_low["sigma"] / vp_low["alpha"]
    v_amp_low_snr = vp_low["sigma"]

    if trace:
        for idx, (tau_lbl, vp) in enumerate((("tau=0.05", vp_low), ("tau=0.50", vp_mid), ("tau=0.95", vp_high)), start=1):
            print(format_trace_step(idx, f"Cosine VP {tau_lbl}", f"alpha={vp['alpha']:.4f}, sigma={vp['sigma']:.4f}, SNR={10.0*math.log10(vp['snr']):+.2f} dB, recon_err={vp['z1_recon_err']:.2e}"))
        print(format_trace_step(4, "Low-SNR error amp (eps-pred vs v-pred)" if lang == "en" else "低信噪比反演误差放大倍数 (eps vs v)", f"sigma/alpha={eps_amp_low_snr:.4f}x vs sigma={v_amp_low_snr:.4f}x, ratio=1/alpha={1/vp_low['alpha']:.4f}"))

    return {
        "tau005_snr_db": round(10.0 * math.log10(vp_low["snr"]), 3),
        "tau050_snr_db": round(10.0 * math.log10(vp_mid["snr"]), 3),
        "tau095_snr_db": round(10.0 * math.log10(vp_high["snr"]), 3),
        "max_z1_recon_err": max(vp_low["z1_recon_err"], vp_mid["z1_recon_err"], vp_high["z1_recon_err"]),
        "eps_pred_z1_amp_at_tau005": round(float(eps_amp_low_snr), 4),
        "eps_to_v_gain_ratio_at_tau005": round(1.0 / vp_low["alpha"], 4),
        "eps_pred_z1_amp_at_tau050": round(vp_mid["sigma"] / vp_mid["alpha"], 4),
        "v_pred_z1_amp_at_tau005": round(float(v_amp_low_snr), 4),
    }


def _run_e08_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-03 [T3]: OT-CFM straightness vs. curved VP path curvature & ODE step error."""
    z0_path = np.array([1.0, 0.0, -0.8, 0.6], dtype=np.float64)
    z1_path = np.array([-0.5, 1.2, 0.9, -0.4], dtype=np.float64)
    cmp = compare_otcfm_vs_curved_vp_ode(z0_path, z1_path, step_counts=(1, 4, 8, 16))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "OT-CFM straight path", f"tortuosity={cmp['ot_metrics']['tortuosity']:.6f}, curvature={cmp['ot_metrics']['rf_curvature']:.2e}, 1-step Euler err={cmp['errors_by_steps'][1]['ot_euler_err']:.2e}"))
            print(format_trace_step(2, "Curved trigonometric VP path", f"tortuosity={cmp['curved_metrics']['tortuosity']:.6f}, curvature={cmp['curved_metrics']['rf_curvature']:.6f}"))
            for idx, n in enumerate((1, 4, 8, 16), start=3):
                row = cmp["errors_by_steps"][n]
                print(format_trace_step(idx, f"N={n} steps ODE error", f"OT_Euler={row['ot_euler_err']:.2e}, VP_Euler={row['curved_euler_err']:.6f}, VP_Midpoint={row['curved_midpoint_err']:.6f}"))
        else:
            print(format_trace_step(1, "OT-CFM 直线路径几何", f"曲折度={cmp['ot_metrics']['tortuosity']:.6f}, 曲率={cmp['ot_metrics']['rf_curvature']:.2e}, 1步Euler误差={cmp['errors_by_steps'][1]['ot_euler_err']:.2e}"))
            print(format_trace_step(2, "弯曲三角 VP 轨迹几何", f"曲折度={cmp['curved_metrics']['tortuosity']:.6f}, 曲率={cmp['curved_metrics']['rf_curvature']:.6f}"))
            for idx, n in enumerate((1, 4, 8, 16), start=3):
                row = cmp["errors_by_steps"][n]
                print(format_trace_step(idx, f"N={n} 步 ODE 终端误差", f"OT_Euler={row['ot_euler_err']:.2e}, VP_Euler={row['curved_euler_err']:.6f}, VP_Midpoint={row['curved_midpoint_err']:.6f}"))

    return {
        "ot_tortuosity": round(cmp["ot_metrics"]["tortuosity"], 6),
        "ot_rf_curvature": round(cmp["ot_metrics"]["rf_curvature"], 12),
        "curved_tortuosity": round(cmp["curved_metrics"]["tortuosity"], 6),
        "curved_rf_curvature": round(cmp["curved_metrics"]["rf_curvature"], 6),
        "ot_euler_1step_err": round(cmp["errors_by_steps"][1]["ot_euler_err"], 12),
        "curved_euler_4step_err": round(cmp["errors_by_steps"][4]["curved_euler_err"], 6),
        "curved_midpoint_4step_err": round(cmp["errors_by_steps"][4]["curved_midpoint_err"], 6),
        "curved_midpoint_16step_err": round(cmp["errors_by_steps"][16]["curved_midpoint_err"], 6),
    }


def _run_e08_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-04 [T2]: Stable Audio timing conditioning disambiguation."""
    e_intro = timing_conditioning_embed(0.0, 180.0, window_seconds=10.0, dim=32)
    e_chorus = timing_conditioning_embed(60.0, 180.0, window_seconds=10.0, dim=32)
    e_outro = timing_conditioning_embed(170.0, 180.0, window_seconds=10.0, dim=32)
    e_short = timing_conditioning_embed(0.0, 10.0, window_seconds=10.0, dim=32)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    c_io = round(_cos(e_intro["embedding"], e_outro["embedding"]), 4)
    c_is = round(_cos(e_intro["embedding"], e_short["embedding"]), 4)
    c_co = round(_cos(e_chorus["embedding"], e_outro["embedding"]), 4)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Progress end (10s window)", f"intro={e_intro['progress_end']:.4f}, outro={e_outro['progress_end']:.4f}, short_10s={e_short['progress_end']:.4f}"))
            print(format_trace_step(2, "Timing embedding pairwise cosines", f"intro-outro={c_io}, intro-short={c_is}, chorus-outro={c_co}"))
        else:
            print(format_trace_step(1, "10s 窗口末端相对进度", f"前奏={e_intro['progress_end']:.4f}, 尾声={e_outro['progress_end']:.4f}, 10s短曲={e_short['progress_end']:.4f}"))
            print(format_trace_step(2, "段落位置嵌入余弦区分度", f"前奏-尾声={c_io}, 前奏-短曲={c_is}, 副歌-尾声={c_co}"))

    return {
        "intro_progress_end": round(float(e_intro["progress_end"]), 4),
        "outro_progress_end": round(float(e_outro["progress_end"]), 4),
        "short_progress_end": round(float(e_short["progress_end"]), 4),
        "cos_intro_vs_outro": c_io,
        "cos_intro_vs_short": c_is,
        "cos_chorus_vs_outro": c_co,
    }


def _run_e08_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-05 [T1]: Dual-CFG velocity decomposition, telescoping identity & Pareto overshoot."""
    vu = np.array([0.2, -0.1, 0.15, 0.05], dtype=np.float64)
    v1 = np.array([0.8, 0.3, 0.15, -0.05], dtype=np.float64)
    v12 = np.array([0.9, 0.4, 0.85, 0.55], dtype=np.float64)
    v_dual_eq = dual_cfg_velocity(vu, v1, v12, w_1=4.0, w_2=4.0)
    v_single = vu + 4.0 * (v12 - vu)
    v_unguided = dual_cfg_velocity(vu, v1, v12, w_1=1.0, w_2=1.0)
    pareto = dual_cfg_pareto_audit(vu, v1, v12, w1_grid=[3.0], w2_grid=[1.0, 3.0, 6.0, 10.0], clip_radius=3.5)

    tele_err = float(np.max(np.abs(v_dual_eq - v_single)))
    ung_err = float(np.max(np.abs(v_unguided - v12)))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Dual-CFG algebraic identities", f"w1=w2=4 telescope_err={tele_err:.2e}, (1,1) unguided_err={ung_err:.2e}, NFE ratio=3/2=1.5x"))
            print(format_trace_step(2, "Pareto sweep (w1=3.0, clip_radius=3.5)", [f"w2={r['w_2']:g}: clip={r['clip_distortion']:.4f}" for r in pareto]))
        else:
            print(format_trace_step(1, "Dual-CFG 收缩恒等式检验", f"w1=w2=4 收缩误差={tele_err:.2e}, (1,1) 还原误差={ung_err:.2e}, NFE倍率=3/2=1.5x"))
            print(format_trace_step(2, "帕累托削波扫描 (w1=3.0, 限幅=3.5)", [f"w2={r['w_2']:g}: 削波={r['clip_distortion']:.4f}" for r in pareto]))

    return {
        "telescope_err": tele_err,
        "unguided_recovery_err": ung_err,
        "nfe_ratio_dual_vs_single": 1.5,
        "w2_1_clip_dist": round(pareto[0]["clip_distortion"], 6),
        "w2_3_clip_dist": round(pareto[1]["clip_distortion"], 6),
        "w2_6_clip_dist": round(pareto[2]["clip_distortion"], 6),
        "w2_10_clip_dist": round(pareto[3]["clip_distortion"], 6),
    }


def _boundary_inpaint(known: np.ndarray, initial: np.ndarray, n_steps: int, method: str):
    """E08-06. Only the two visible boundary frames determine the target."""
    visible = known.copy()
    visible[10:22] = 0.0
    mask = np.zeros(len(visible))
    mask[10:22] = 1.0
    target = visible.copy()
    target[10:22] = np.linspace(visible[9], visible[22], 14)[1:-1]

    def velocity(z, tau, context, binary_mask):
        return target - z

    result = masked_ode_inpaint(visible, mask, initial, velocity, n_steps=n_steps, method=method)
    exact = target[10:22] + (initial[10:22] - target[10:22]) / math.e
    result["integration_rmse"] = float(np.sqrt(np.mean((result["z_final"][10:22] - exact) ** 2)))
    return result


def _run_e08_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-06 [T3]: Masked-ODE audio inpainting / DAW repainting."""
    rng6 = np.random.default_rng(806)
    t_inp, d_inp = 32, 6
    grid_t = np.linspace(0.0, 2.0 * math.pi, t_inp)
    z_clean = np.stack([np.sin(grid_t + 0.4 * j) for j in range(d_inp)], axis=1)
    mask_gen = np.zeros(t_inp, dtype=np.float64)
    mask_gen[10:22] = 1.0
    z0_inp = rng6.standard_normal((t_inp, d_inp))

    def inpaint_vel(z_cur: np.ndarray, tau: float, z_k: np.ndarray, m_bin: np.ndarray) -> np.ndarray:
        v_true = z_clean - z0_inp
        swirl = 0.25 * math.sin(2.0 * math.pi * tau) * np.roll(v_true, 1, axis=1)
        _ = (z_cur, z_k, m_bin)
        return v_true + swirl

    # Oracle with a known endpoint verifies the clamp only.
    oracle = masked_ode_inpaint(z_clean, mask_gen, z0_inp, inpaint_vel, n_steps=16, method="midpoint")
    inp_res = _boundary_inpaint(z_clean, z0_inp, 16, "midpoint")
    euler = _boundary_inpaint(z_clean, z0_inp, 2, "euler")
    masked_rmse = float(np.sqrt(np.mean((inp_res["z_final"][10:22] - z_clean[10:22]) ** 2)))
    seam_jump_inpaint = float(np.linalg.norm(inp_res["z_final"][10] - inp_res["z_final"][9]))
    seam_jump_naive_zero = float(np.linalg.norm(np.zeros(d_inp) - z_clean[9]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Masked region [10:22] of (32, 6) latent", f"n_masked={int(np.sum(mask_gen))}, unmasked_max_err={inp_res['unmasked_max_err']:.2e}"))
            print(format_trace_step(2, "16-step Midpoint inpaint recovery & seam smoothness", f"RMSE={masked_rmse:.6f}, seam_jump={seam_jump_inpaint:.4f} vs zero-cut={seam_jump_naive_zero:.4f}"))
        else:
            print(format_trace_step(1, "掩码区间 [10:22] / 总长 (32, 6) 潜序列", f"修复帧数={int(np.sum(mask_gen))}, 非掩码误差={inp_res['unmasked_max_err']:.2e}"))
            print(format_trace_step(2, "16 步中点 ODE 修复精度与接缝平滑度", f"RMSE={masked_rmse:.6f}, 接缝跳变={seam_jump_inpaint:.4f} (硬切归零={seam_jump_naive_zero:.4f})"))

        print(format_trace_step(3, "Integration RMSE" if lang == "en" else "积分误差",
                                f"midpoint16={inp_res['integration_rmse']:.6f}, euler2={euler['integration_rmse']:.6f}"))

    return {
        "oracle_unmasked_max_err": float(oracle["unmasked_max_err"]),
        "midpoint16_integration_rmse": inp_res["integration_rmse"],
        "euler2_integration_rmse": euler["integration_rmse"],
        "euler2_inpainted_rmse": float(np.sqrt(np.mean((euler["z_final"][10:22] - z_clean[10:22]) ** 2))),
        "n_masked_frames": int(np.sum(mask_gen)),
        "unmasked_max_err": float(inp_res["unmasked_max_err"]),
        "inpainted_rmse": round(masked_rmse, 6),
        "seam_jump_inpainted": round(seam_jump_inpaint, 4),
        "seam_jump_zero_cut": round(seam_jump_naive_zero, 4),
    }


def _run_e08_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-07 [T3]: REPA intermediate-layer cosine alignment loss & finite-diff gradient."""
    rng7 = np.random.default_rng(807)
    h_dit = rng7.standard_normal((24, 10))
    y_ssl = rng7.standard_normal((24, 8))
    w_repa = rng7.standard_normal((8, 10)) * 0.2
    b_repa = np.zeros(8, dtype=np.float64)
    init_repa = repa_cosine_alignment_loss(h_dit, y_ssl, w_repa, b_repa)
    eps_fd = 1e-6
    wp, wm = w_repa.copy(), w_repa.copy()
    wp[2, 5] += eps_fd
    wm[2, 5] -= eps_fd
    fd_val = (
        repa_cosine_alignment_loss(h_dit, y_ssl, wp, b_repa)["loss"]
        - repa_cosine_alignment_loss(h_dit, y_ssl, wm, b_repa)["loss"]
    ) / (2.0 * eps_fd)
    grad_err = abs(float(init_repa["grad_w"][2, 5]) - fd_val)
    w_opt = w_repa.copy()
    history = []
    for _ in range(60):
        step_r = repa_cosine_alignment_loss(h_dit, y_ssl, w_opt, b_repa)
        history.append(float(step_r["mean_cosine"]))
        w_opt -= 0.5 * step_r["grad_w"]
    final_repa = repa_cosine_alignment_loss(h_dit, y_ssl, w_opt, b_repa)

    history.append(float(final_repa["mean_cosine"]))
    changes = np.diff(history)
    worst = int(np.argmin(changes))
    drops = int(np.count_nonzero(changes < 0))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "REPA gradient check W[2,5] (24x10 -> 24x8)", f"FD err={grad_err:.3e}"))
            print(format_trace_step(2, "60 GD steps optimizing projector alignment", f"mean_cos: {init_repa['mean_cosine']:.4f} -> {final_repa['mean_cosine']:.4f}"))
        else:
            print(format_trace_step(1, "REPA 投影权重解析梯度验算 W[2,5]", f"中心差分误差={grad_err:.3e}"))
            print(format_trace_step(2, "60 步梯度下降对齐 SSL 教师特征", f"平均余弦: {init_repa['mean_cosine']:.4f} -> {final_repa['mean_cosine']:.4f}"))

        print(format_trace_step(3, "mean_cos[0:61]", ", ".join(f"{x:.6f}" for x in history)))
        print(format_trace_step(4, "Decreases" if lang == "en" else "回落次数",
                                f"{drops}, max={-changes[worst]:.6f} ({worst}->{worst + 1})"))

    return {
        "decrease_count": drops,
        "largest_drop": float(-changes[worst]),
        "largest_drop_at_step": worst + 1,
        "init_mean_cosine": round(float(init_repa["mean_cosine"]), 4),
        "final_mean_cosine": round(float(final_repa["mean_cosine"]), 4),
        "grad_fd_err": grad_err,
    }


def _run_e08_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-08 [T2]: 4-minute full-song token budgets & long-form rhythm drift simulation."""
    dur_song_s = 240.0
    drift = music_longform_drift_simulate(n_bars=96, bpm=120.0, ar_jitter_ms=14.0, ar_bias_ms=2.5, hybrid_sigma_ms=12.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "240 s full-song sequence lengths", f"MusicGen50Hzx4={int(round(dur_song_s*200))}, SA2(21.5Hz)={int(round(dur_song_s*21.5))}, Heart(12.5Hz)={int(round(dur_song_s*12.5))}, DiffRhythm2(5Hz)={int(round(dur_song_s*5))}"))
            print(format_trace_step(2, "Bar-96 RMS beat phase drift", f"AR={drift['final_ar_rms_ms']:.2f} ms (theory={drift['ar_rms_theory_ms'][-1]:.2f} ms), 8-bar anchor={drift['final_anchor_rms_ms']:.2f} ms, Hybrid DiT={drift['final_hybrid_rms_ms']:.2f} ms"))
        else:
            print(format_trace_step(1, "4 分钟全曲 token 预算 (式 8-10)", f"MusicGen={int(round(dur_song_s*200))}, SA2={int(round(dur_song_s*21.5))}, HeartCodec={int(round(dur_song_s*12.5))}, DiffRhythm2={int(round(dur_song_s*5))}"))
            print(format_trace_step(2, "第 96 小节节拍漂移 RMS (式 8-11)", f"纯AR={drift['final_ar_rms_ms']:.2f} ms (理论={drift['ar_rms_theory_ms'][-1]:.2f} ms), 8小节锚点={drift['final_anchor_rms_ms']:.2f} ms, 混合DiT={drift['final_hybrid_rms_ms']:.2f} ms"))

    return {
        "musicgen_50hz_4cb_tokens": int(round(dur_song_s * 50.0 * 4)),
        "stable_audio2_21p5hz_frames": int(round(dur_song_s * 21.5)),
        "heartcodec_12p5hz_frames": int(round(dur_song_s * 12.5)),
        "diffrhythm2_5hz_frames": int(round(dur_song_s * 5.0)),
        "bar96_ar_rms_ms": round(drift["final_ar_rms_ms"], 2),
        "bar96_ar_theory_ms": round(float(drift["ar_rms_theory_ms"][-1]), 2),
        "bar96_anchor_rms_ms": round(drift["final_anchor_rms_ms"], 2),
        "bar96_hybrid_dit_rms_ms": round(drift["final_hybrid_rms_ms"], 2),
    }


def _run_e08_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-09 [T1]: Symbolic (ABC/MIDI) vs. raw-audio 12.5 Hz pooling collision collapse."""
    bpm_fast = 160.0
    ioi_16th_ms = 60000.0 / (bpm_fast * 4.0)
    ioi_32nd_ms = 60000.0 / (bpm_fast * 8.0)
    frame_12p5_ms = 1000.0 / 12.5
    onsets_ms = np.arange(8) * ioi_32nd_ms
    unique_12p5_frames = int(np.unique(np.floor(onsets_ms / frame_12p5_ms)).size)
    midi_notes = [60, 64, 67]
    semitone_intervals = [midi_notes[1] - midi_notes[0], midi_notes[2] - midi_notes[0]]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "160 BPM note spacing vs 12.5 Hz frame (80 ms)", f"16th={ioi_16th_ms:.3f} ms, 32nd={ioi_32nd_ms:.3f} ms < 80 ms"))
            print(format_trace_step(2, "8 rapid 32nd notes quantized into 12.5 Hz grid", f"distinct_frames={unique_12p5_frames}/8 (collapse={1.0 - unique_12p5_frames/8:.4f}), MIDI major triad={semitone_intervals}"))
        else:
            print(format_trace_step(1, "160 BPM 音符间隔对比 12.5 Hz 帧步 (80 ms)", f"十六分={ioi_16th_ms:.3f} ms, 三十二分={ioi_32nd_ms:.3f} ms < 80 ms"))
            print(format_trace_step(2, "8 个连奏音符落入 12.5 Hz 帧格坍缩", f"独立帧数={unique_12p5_frames}/8 (坍缩率={1.0 - unique_12p5_frames/8:.4f}), MIDI 大三和弦半音={semitone_intervals}"))

    return {
        "ioi_16th_ms": round(ioi_16th_ms, 3),
        "ioi_32nd_ms": round(ioi_32nd_ms, 3),
        "codec_12p5hz_frame_ms": frame_12p5_ms,
        "notes_in_32nd_run": int(onsets_ms.size),
        "distinct_12p5hz_frames_hit": unique_12p5_frames,
        "collision_collapse_ratio": round(1.0 - unique_12p5_frames / onsets_ms.size, 4),
        "symbolic_major_triad_semitones": semitone_intervals,
    }


def _run_e08_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-10 [T2]: Audio-visual cross-correlation onset DeSync estimator across known lags."""
    fr = 100.0
    t_grid = np.arange(300, dtype=np.float64) / fr
    imp_times = (0.50, 1.15, 1.80, 2.35)
    v_env = sum(np.exp(-0.5 * ((t_grid - t0) / 0.015) ** 2) for t0 in imp_times)
    test_lags_ms = (-80.0, -30.0, 0.0, 40.0, 120.0, 200.0)
    lag_errs: list[float] = []
    human_flags: dict[str, bool] = {}
    for idx, lag in enumerate(test_lags_ms, start=1):
        a_env = sum(np.exp(-0.5 * ((t_grid - (t0 + lag / 1000.0)) / 0.015) ** 2) for t0 in imp_times)
        est = estimate_av_desync_ms(v_env, a_env, frame_rate_hz=fr, max_lag_ms=300.0)
        err = abs(float(est["offset_ms"]) - lag)
        lag_errs.append(err)
        human_flags[f"{int(lag):+d}ms"] = bool(est["within_human_tolerance"])
        if trace:
            if lang == "en":
                print(format_trace_step(idx, f"True lag (audio-video) {lag:+.0f} ms", f"est={est['offset_ms']:+.3f} ms (err={err:.4f} ms), Delta_AV={est['delta_av_ms']:+.3f} ms, ITU[-125,+45]={est['within_human_tolerance']}"))
            else:
                print(format_trace_step(idx, f"真实音画偏移 (音-视) {lag:+.0f} ms", f"估计值={est['offset_ms']:+.3f} ms (误差={err:.4f} ms)，Delta_AV={est['delta_av_ms']:+.3f} ms，满足 ITU[-125,+45]={est['within_human_tolerance']}"))

    return {
        "max_estimation_err_ms": round(max(lag_errs), 4),
        "human_tolerance_flags": human_flags,
    }


def _run_e08_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-11 [T4]: Heterogeneous frame-rate Scaled RoPE & Audio Sink Identity RoPE."""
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

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Scaled vs unscaled RoPE (43.07 Hz audio vs 25 fps video)", f"t=1s: scaled={rope_1s['scaled_max_phase_err_rad']:.2e} rad vs unscaled={rope_1s['unscaled_max_phase_err_rad']:.4f} rad"))
            print(format_trace_step(2, "Audio Sink Token noise suppression", f"sink_mass={with_sink['mean_sink_mass']:.4f}, out_norm: {no_sink['out_norm']:.4f} -> {with_sink['out_norm']:.4f}"))
        else:
            print(format_trace_step(1, "缩放 RoPE vs 未缩放相位误差 (43.07 Hz 音 / 25 fps 视)", f"t=1s: 缩放={rope_1s['scaled_max_phase_err_rad']:.2e} rad, 未缩放={rope_1s['unscaled_max_phase_err_rad']:.4f} rad"))
            print(format_trace_step(2, "Audio Sink Token 吸收无声噪声质量", f"汇聚质量={with_sink['mean_sink_mass']:.4f}, 输出范数 {no_sink['out_norm']:.4f} -> {with_sink['out_norm']:.4f}"))

    return {
        "scaled_rope_err_1s_rad": rope_1s["scaled_max_phase_err_rad"],
        "unscaled_rope_err_1s_rad": round(rope_1s["unscaled_max_phase_err_rad"], 4),
        "scaled_rope_err_3p5s_rad": rope_3s["scaled_max_phase_err_rad"],
        "sink_absorbed_mass": round(float(with_sink["mean_sink_mass"]), 4),
        "no_sink_out_norm": round(float(no_sink["out_norm"]), 4),
        "with_sink_out_norm": round(float(with_sink["out_norm"]), 4),
    }


def _run_e08_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-12 [T1]: Minimal Operational Metric Box #3 — Closed-Form FAD & CLAP Cosine."""
    mu_r = np.array([0.0, 0.0, 0.0, 0.0])
    cov_r = np.diag([1.0, 0.64, 0.25, 0.16])
    mu_g = np.array([0.5, -0.3, 0.2, 0.1])
    cov_g = np.diag([1.44, 0.81, 0.36, 0.25])
    fad_zero = frechet_gaussian_distance(mu_r, cov_r, mu_r, cov_r)
    fad_val = frechet_gaussian_distance(mu_r, cov_r, mu_g, cov_g)
    fad_analytic = float(np.sum((mu_r - mu_g) ** 2) + np.sum((np.sqrt(np.diag(cov_r)) - np.sqrt(np.diag(cov_g))) ** 2))
    e_aud = np.array([0.8, 0.5, 0.2, -0.1])
    e_txt_match = np.array([0.75, 0.55, 0.25, -0.05])
    e_txt_wrong = np.array([-0.4, 0.1, 0.7, 0.6])
    clap_match = float(np.dot(e_aud, e_txt_match) / (np.linalg.norm(e_aud) * np.linalg.norm(e_txt_match)))
    clap_wrong = float(np.dot(e_aud, e_txt_wrong) / (np.linalg.norm(e_aud) * np.linalg.norm(e_txt_wrong)))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Closed-form Gaussian FAD (diagonal verification)", f"identical={fad_zero:.1f}, shifted={fad_val:.6f}, analytic_err={abs(fad_val-fad_analytic):.2e}"))
            print(format_trace_step(2, "CLAP audio-text cosine alignment", f"matched={clap_match:.4f}, mismatched={clap_wrong:.4f}"))
        else:
            print(format_trace_step(1, "闭式高斯 FAD 与对角解析解核验", f"同分布={fad_zero:.1f}, 偏移分布={fad_val:.6f}, 解析误差={abs(fad_val-fad_analytic):.2e}"))
            print(format_trace_step(2, "CLAP 音文余弦对齐得分", f"匹配={clap_match:.4f}, 错配={clap_wrong:.4f}"))

    return {
        "fad_identical": fad_zero,
        "fad_shifted": round(fad_val, 6),
        "fad_analytic_err": abs(fad_val - fad_analytic),
        "clap_matched_cos": round(clap_match, 4),
        "clap_mismatched_cos": round(clap_wrong, 4),
    }


def _run_e08_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-13 [T2]: Meta SAM Audio DAC-VAE 48 kHz/25 Hz specs & 16-step Midpoint vs 4-step Euler."""
    sr_sam, fps_sam = 48000, 25
    compression_sam = sr_sam // fps_sam
    rng13 = np.random.default_rng(813)
    zt_true = rng13.standard_normal((25, 128)) * 0.6
    zr_true = rng13.standard_normal((25, 128)) * 0.6
    packed = dac_vae_dual_stem_pack(zt_true, zr_true)
    zt_u, zr_u = dac_vae_dual_stem_unpack(packed)
    z0_dual = rng13.standard_normal((25, 256))
    ode_eu4 = sam_audio_dual_stem_ode_sample(zt_true, zr_true, z0_dual, n_steps=4, method="euler")
    ode_mp16 = sam_audio_dual_stem_ode_sample(zt_true, zr_true, z0_dual, n_steps=16, method="midpoint")

    unpack_err = float(np.max(np.abs(zt_u - zt_true)) + np.max(np.abs(zr_u - zr_true)))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "48 kHz / 25 Hz DAC-VAE dual-stem pack", f"stride={compression_sam}x, frame={1000.0/fps_sam:.1f} ms, packed={packed.shape}, unpack_err={unpack_err:.1f}"))
            print(format_trace_step(2, "4-step Euler vs 16-step Midpoint ODE", f"Euler4 RMSE={ode_eu4['latent_rmse']:.6f}, Midpoint16 RMSE={ode_mp16['latent_rmse']:.6f}, Midpoint16 NFE={ode_mp16['nfe']}"))
        else:
            print(format_trace_step(1, "48 kHz / 25 Hz DAC-VAE 双轨打包", f"压缩比={compression_sam}x, 帧长={1000.0/fps_sam:.1f} ms, 打包形状={packed.shape}, 解包误差={unpack_err:.1f}"))
            print(format_trace_step(2, "4 步 Euler 对比 16 步中点 ODE", f"Euler4 RMSE={ode_eu4['latent_rmse']:.6f}, 中点16 RMSE={ode_mp16['latent_rmse']:.6f}, 16步中点 NFE={ode_mp16['nfe']}"))

    return {
        "compression_ratio": compression_sam,
        "frame_ms": round(1000.0 / fps_sam, 2),
        "packed_shape": list(packed.shape),
        "unpack_err": unpack_err,
        "euler4_latent_rmse": round(float(ode_eu4["latent_rmse"]), 6),
        "midpoint16_latent_rmse": round(float(ode_mp16["latent_rmse"]), 6),
        "midpoint16_nfe": int(ode_mp16["nfe"]),
    }


def _run_e08_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-14 [T4]: Dual-stem energy conservation audit & SI-SDR scale invariance."""
    rng14 = np.random.default_rng(814)
    n_w = 2048
    tt = np.arange(n_w, dtype=np.float64) / 16000.0
    s_tgt = 0.7 * np.sin(2.0 * math.pi * 330.0 * tt) + 0.3 * np.sin(2.0 * math.pi * 660.0 * tt)
    s_res = 0.6 * np.sin(2.0 * math.pi * 520.0 * tt) + 0.25 * rng14.standard_normal(n_w)
    s_mix = s_tgt + s_res
    est_t_raw = 0.92 * s_tgt + 0.14 * s_res + 0.05 * rng14.standard_normal(n_w)
    est_r_raw = 0.88 * s_res + 0.10 * s_tgt + 0.05 * rng14.standard_normal(n_w)
    aud_raw = dual_stem_energy_conservation_audit(s_mix, est_t_raw, est_r_raw, s_tgt, s_res)
    est_t_proj, est_r_proj = project_mixture_consistent_dual_stem(s_mix, est_t_raw, est_r_raw)
    aud_proj = dual_stem_energy_conservation_audit(s_mix, est_t_proj, est_r_proj, s_tgt, s_res)
    sisdr_orig = si_sdr_db(s_tgt, est_t_proj)
    sisdr_scaled = si_sdr_db(s_tgt, 3.7 * est_t_proj)
    inv_err = abs(sisdr_orig - sisdr_scaled)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Dual-stem conservation projection (Eq. 8-21)", f"rel_l2: {aud_raw['consistency_rel_l2']:.6f} -> {aud_proj['consistency_rel_l2']:.2e}"))
            print(format_trace_step(2, "SI-SDR & scale invariance (x3.7)", f"mix={aud_proj['mix_sisdr_db']:.3f} dB -> proj={aud_proj['target_sisdr_db']:.3f} dB (SI-SDRi={aud_proj['target_sisdri_db']:+.3f} dB), scale_err={inv_err:.2e} dB"))
        else:
            print(format_trace_step(1, "双轨混合守恒投影 (式 8-21)", f"相对误差: {aud_raw['consistency_rel_l2']:.6f} -> {aud_proj['consistency_rel_l2']:.2e}"))
            print(format_trace_step(2, "SI-SDR 分离增益与 3.7x 尺度不变性", f"混合={aud_proj['mix_sisdr_db']:.3f} dB -> 投影={aud_proj['target_sisdr_db']:.3f} dB (净增={aud_proj['target_sisdri_db']:+.3f} dB), 尺度误差={inv_err:.2e} dB"))

    return {
        "scale_invariance_err_db": inv_err,
        "raw_consistency_rel_l2": round(aud_raw["consistency_rel_l2"], 6),
        "proj_consistency_rel_l2": aud_proj["consistency_rel_l2"],
        "mix_sisdr_db": round(aud_proj["mix_sisdr_db"], 3),
        "proj_target_sisdr_db": round(aud_proj["target_sisdr_db"], 3),
        "proj_target_sisdri_db": round(aud_proj["target_sisdri_db"], 3),
    }


def _run_e08_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-15 [T1]: SAM Audio frame-level temporal span anchors & multimodal channel concat."""
    span_res = encode_span_anchor_prompts(n_frames=75, frame_rate_hz=25.0, spans_sec=[(0.4, 1.0), (1.8, 2.4)], embed_dim=16)
    total_channels = 256 + 128 + 64 + int(span_res["embeddings"].shape[1])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "3.0 s @ 25 Hz span anchors [0.4,1.0] & [1.8,2.4]", f"active={span_res['n_active_frames']}/75 frames ({span_res['n_active_frames']/75.0:.4f})"))
            print(format_trace_step(2, "Channel concatenation [x_tau(256)||z_mix(128)||c_vis(64)||c_span(16)]", f"{total_channels} channels"))
        else:
            print(format_trace_step(1, "3.0 s @ 25 Hz 时间跨度锚点 [0.4,1.0] & [1.8,2.4]", f"活跃帧={span_res['n_active_frames']}/75 ({span_res['n_active_frames']/75.0:.4f})"))
            print(format_trace_step(2, "多模态通道拼接 [x_tau(256)||z_mix(128)||c_vis(64)||c_span(16)]", f"{total_channels} 维"))

    return {
        "n_frames_3s_at_25hz": 75,
        "n_active_frames": int(span_res["n_active_frames"]),
        "active_fraction": round(int(span_res["n_active_frames"]) / 75.0, 4),
        "concat_channel_dim": total_channels,
    }


def _run_e08_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E08-16 [T4]: Test-time Best-of-k candidate reranking (CLAP + SAJ, k=1..8) vs. judge mismatch."""
    rng16 = np.random.default_rng(816)
    n_trials = 60
    prompt_vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    gains_by_k: dict[int, float] = {}
    for k_cands in (1, 2, 4, 8):
        true_selected = []
        true_random = []
        for _ in range(n_trials):
            true_q = rng16.normal(10.0, 2.5, size=k_cands)
            align_coeff = np.clip((true_q - 6.0) / 10.0, 0.05, 0.98)
            noise_vecs = rng16.standard_normal((k_cands, 8)) * 0.25
            cand_embs = align_coeff[:, None] * prompt_vec[None, :] + noise_vecs
            saj_s = 0.5 + 0.08 * (true_q - 10.0) + rng16.normal(0.0, 0.06, size=k_cands)
            rr = rerank_candidates_clap_saj(cand_embs, prompt_vec, saj_s, w_clap=0.5, w_saj=0.5, top_k=1)
            true_selected.append(float(true_q[rr["best_index"]]))
            true_random.append(float(true_q[0]))
        gains_by_k[k_cands] = round(float(np.mean(true_selected) - np.mean(true_random)), 3)

    mismatch_gains = []
    for _ in range(n_trials):
        true_q = rng16.normal(10.0, 2.5, size=8)
        cand_embs = rng16.standard_normal((8, 8))
        saj_rand = rng16.normal(0.0, 1.0, size=8)
        rr = rerank_candidates_clap_saj(cand_embs, prompt_vec, saj_rand, w_clap=0.5, w_saj=0.5, top_k=1)
        mismatch_gains.append(float(true_q[rr["best_index"]] - np.mean(true_q)))
    uncorr_gain = round(float(np.mean(mismatch_gains)), 3)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Correlated CLAP+SAJ Best-of-k SI-SDR gain (60 trials)", gains_by_k, unit="dB"))
            print(format_trace_step(2, "Uncorrelated random judge (k=8 failure boundary)", uncorr_gain, unit="dB"))
        else:
            print(format_trace_step(1, "相关 CLAP+SAJ 重排 Best-of-k 净增益（60 次）", gains_by_k, unit="dB"))
            print(format_trace_step(2, "无相关随机裁判失效反例 (k=8)", uncorr_gain, unit="dB"))

    return {
        "best_of_k_sisdr_gain_db": gains_by_k,
        "uncorrelated_judge_gain_db": uncorr_gain,
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (16 Chapter 8 exercises, aligned with §8.5.2)
# ---------------------------------------------------------------------------

_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E08-01",
        tier=3,
        title_zh="DiT AdaLN-Zero 零初始化恒等映射与非零调制",
        title_en="AdaLN-Zero DiT Identity Initialization and Non-Zero Conditioning",
        equations=("Eq. 8-1", "Eq. 8-2"),
        epistemic="exact",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="将 b_zero 的 alpha1 切片改为 1.0，观察零初始化雅可比如何偏离单位阵 I。",
        try_it_en="Set alpha1 bias to 1.0 instead of 0.0 and observe dz/dx depart from I.",
        fn=_run_e08_01,
    ),
    ExerciseSpec(
        id="E08-02",
        tier=1,
        title_zh="v-预测潜扩散的精确反演与极低信噪比稳健性",
        title_en="Closed-Form v-Prediction Inversion and Low-SNR Stability",
        equations=("Eq. 8-3",),
        epistemic="exact",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="把 tau 从 0.05 推近 0.005，对比 eps-预测 1/alpha 爆炸与 v-预测有界系数。",
        try_it_en="Push tau down to 0.005 and contrast 1/alpha blowup vs bounded sigma in v-pred.",
        fn=_run_e08_02,
    ),
    ExerciseSpec(
        id="E08-03",
        tier=3,
        title_zh="OT-CFM 直线流对比弯曲 VP 轨迹曲率与 ODE 截断误差",
        title_en="OT-CFM Straightness vs. Curved VP Curvature and ODE Error",
        equations=("Eq. 8-3", "Eq. 5-9", "Eq. 5-10"),
        epistemic="mechanistic_toy",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="调节 ODE 积分步数 n_steps（可选 2/4/8/16，默认 4），对比弯曲 VP 上 Euler 与中点法的二阶 O(dt^2) 误差降幅。",
        try_it_en="Sweep ODE step count n_steps (2, 4, 8, or 16; default 4) to compare Euler vs. Midpoint error on curved VP trajectories.",
        fn=_run_e08_03,
    ),
    ExerciseSpec(
        id="E08-04",
        tier=2,
        title_zh="Stable Audio 时长条件嵌入的乐曲段落位置消歧",
        title_en="Stable Audio Timing-Conditioning Position Disambiguation",
        equations=("§8.1.4", "§8.2.2"),
        epistemic="exact",
        section="§8.1.4",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="将 180 s 曲目窗口滑至 170 s，验证 progress_end=1.0 触发干净收尾。",
        try_it_en="Slide the 10 s window to 170 s of a 180 s track to verify progress_end=1.0.",
        fn=_run_e08_04,
    ),
    ExerciseSpec(
        id="E08-05",
        tier=1,
        title_zh="Dual-CFG 速度分解、精确收缩与帕累托削波悬崖",
        title_en="Dual-CFG Telescoping Identities and the Clipping Cliff",
        equations=("Eq. 5-16",),
        epistemic="exact",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="调节等权重引导强度 w_eq（1.0–10.0，默认 4.0）验证 Dual-CFG 收缩恒等式，并观察高引导下的削波失真攀升。",
        try_it_en="Sweep equal guidance strength w_eq (1.0-10.0, default 4.0) to verify the Dual-CFG telescoping identity and clipping distortion spike.",
        fn=_run_e08_05,
    ),
    ExerciseSpec(
        id="E08-06",
        tier=3,
        title_zh="掩码 ODE 音频局部修复（Inpainting / DAW Repainting）",
        title_en="Masked-ODE Audio Inpainting (DAW Repainting)",
        equations=("Eq. 8-4",),
        epistemic="exact",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="将 method 改为 'euler' 并降到 4 步，对比接缝平滑度与掩码内 RMSE。",
        try_it_en="Switch method to 4-step 'euler' and compare seam smoothness and inpainted RMSE.",
        fn=_run_e08_06,
    ),
    ExerciseSpec(
        id="E08-07",
        tier=3,
        title_zh="REPA 中间层表征对齐损失与解析梯度验算",
        title_en="REPA Intermediate Alignment Loss and Analytic Gradient Check",
        equations=("Eq. 8-5",),
        epistemic="exact",
        section="§8.1.3",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="增加迭代步数到 120 步，观察 SSL 教师特征余弦对齐度收敛曲线。",
        try_it_en="Run 120 GD steps and watch teacher cosine alignment converge toward 1.0.",
        fn=_run_e08_07,
    ),
    ExerciseSpec(
        id="E08-08",
        tier=2,
        title_zh="四分钟全曲 token 预算与 96 小节节拍漂移仿真",
        title_en="Four-Minute Song Budgets and 96-Bar Beat-Drift Simulation",
        equations=("Eq. 8-6",),
        epistemic="mechanistic_toy",
        section="§8.2.1",
        kernel="ch08/core/flow_matching_dit.py",
        try_it_zh="把 ar_bias_ms 设为 0.0，分离纯扩散随机游走 sqrt(b) 与系统性漂移 b 项。",
        try_it_en="Set ar_bias_ms=0.0 to isolate sqrt(b) random walk from linear bias drift.",
        fn=_run_e08_08,
    ),
    ExerciseSpec(
        id="E08-09",
        tier=1,
        title_zh="符号乐谱精确音程对比 12.5 Hz 低帧率高速音符坍缩",
        title_en="Symbolic Pitch Exactness vs. 12.5 Hz Fast-Note Collision Collapse",
        equations=("§8.2.3",),
        epistemic="exact",
        section="§8.2.3",
        kernel="ch08/chapter08_experiments.py",
        try_it_zh="将帧率提高到 25 Hz (40 ms/帧)，验证 160 BPM 三十二分音符是否仍发生碰撞。",
        try_it_en="Raise codec rate to 25 Hz (40 ms/frame) to check 160 BPM 32nd-note collisions.",
        fn=_run_e08_09,
    ),
    ExerciseSpec(
        id="E08-10",
        tier=2,
        title_zh="音画互相关起始点 DeSync 估计与统一 ITU-R 非对称窗口",
        title_en="Cross-Correlation Onset DeSync Estimator and Perceptual Bounds",
        equations=("Eq. 8-7", "Eq. 8-8"),
        epistemic="exact",
        section="§8.3.1",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="运行 generate_ch08_audio.py --guide 盲听 0 ms 同步与 +120 ms 双击回声。",
        try_it_en="Run generate_ch08_audio.py --guide to hear 0 ms lock vs +120 ms double-tap.",
        fn=_run_e08_10,
    ),
    ExerciseSpec(
        id="E08-11",
        tier=4,
        title_zh="异构帧率缩放 RoPE 与流式音频汇聚 token（Audio Sink）",
        title_en="Cross-Rate Scaled RoPE and Streaming Audio Sink Token",
        equations=("Eq. 8-9",),
        epistemic="exact",
        section="§8.3.1 & §8.3.3",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="将 real_time_s 拉长至 10.0 s，检验缩放 RoPE 仍保持机器精度零相位漂移。",
        try_it_en="Extend real_time_s to 10.0 s and verify Scaled RoPE stays at machine-zero phase error.",
        fn=_run_e08_11,
    ),
    ExerciseSpec(
        id="E08-12",
        tier=1,
        title_zh="最小操作指标盒 #3：闭式高斯 FAD 与 CLAP 余弦对齐",
        title_en="Minimal Metric Box #3: Closed-Form Gaussian FAD and CLAP Alignment",
        equations=("§8.3",),
        epistemic="exact",
        section="§8.3",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="将 cov_g 改为非对角满秩协方差阵，验证特征分解版 FAD 依然实数非负。",
        try_it_en="Use a full non-diagonal PSD cov_g to test symmetric eigendecomposition FAD.",
        fn=_run_e08_12,
    ),
    ExerciseSpec(
        id="E08-13",
        tier=2,
        title_zh="Meta SAM Audio DAC-VAE 双轨打包与 16 步中点 ODE 精度",
        title_en="Meta SAM Audio DAC-VAE Dual-Stem Packing and 16-Step Midpoint ODE",
        equations=("Eq. 8-11",),
        epistemic="mechanistic_toy",
        section="§8.4.2",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="对比 16 步中点法（NFE=32）与 4 步 Euler 法（NFE=4）的潜空间 RMSE 差距。",
        try_it_en="Contrast 16-step Midpoint (NFE=32) vs 4-step Euler (NFE=4) latent RMSE.",
        fn=_run_e08_13,
    ),
    ExerciseSpec(
        id="E08-14",
        tier=4,
        title_zh="双轨能量守恒投影审计与 SI-SDR 正尺度不变性",
        title_en="Dual-Stem Energy Conservation Projection and SI-SDR Invariance",
        equations=("Eq. 8-12", "Eq. 8-13"),
        epistemic="exact",
        section="§8.4.3",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="验证将估计信号乘以 1e-6 或 100.0 后 SI-SDR 是否精确不变。",
        try_it_en="Scale est_t_proj by 1e-6 or 100.0 and verify exact SI-SDR scale invariance.",
        fn=_run_e08_14,
    ),
    ExerciseSpec(
        id="E08-15",
        tier=1,
        title_zh="SAM Audio 帧级时间跨度锚点与多模态通道拼接",
        title_en="SAM Audio Framewise Span Anchors and Multimodal Channel Width",
        equations=("§8.4.2",),
        epistemic="exact",
        section="§8.4.2",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="在 spans_sec 中添加第三段区间 (2.5, 2.9)，核对活跃帧占比变化。",
        try_it_en="Add a third span (2.5, 2.9) and verify the active 25 Hz frame count.",
        fn=_run_e08_15,
    ),
    ExerciseSpec(
        id="E08-16",
        tier=4,
        title_zh="测试时 Best-of-k 重排收益与裁判失配失效边界",
        title_en="Test-Time Best-of-k Reranking Gain vs. Judge-Mismatch Collapse",
        equations=("Eq. 8-14",),
        epistemic="mechanistic_toy",
        section="§8.4.3",
        kernel="ch08/core/av_sync_sam_audio.py",
        try_it_zh="观察相关裁判随 k=1->8 递增收益，以及无相关裁判为何收益归零。",
        try_it_en="Contrast monotone Best-of-k gain under a correlated judge vs ~0 gain under random judge.",
        fn=_run_e08_16,
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch08",
        title_zh="第 8 章 · 音乐、音效、原生音视频生成与指令分离",
        title_en="Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Run E08-01..E08-16 deterministically on CPU and return verified summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to codes.chapters.ch00.cli_runner."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
