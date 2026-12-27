"""Chapter 5 (frozen package ch06) runnable zero-GPU experiments E05-01 through E05-18 (legacy aliases E06-01..E06-18).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments --list
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments --exercise E06-01 --trace
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments --json
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step
from codes.chapters.ch06.core.tts_align_prosody import (
    ar_tts_entropy_and_loop_detector,
    attention_monotonicity_and_skip_probe,
    classical_forced_alignment_gop,
    ctc_gop_segmentation_free,
    factorized_attribute_orthogonality,
    podcast_dialogue_turn_scheduler,
    repetition_aware_sampling_logits,
    streaming_tts_ttfa_ms,
    tts_reward_signal_bundle,
    voicecraft_token_rearrangement,
    zero_shot_prompt_concat_budget,
)
from codes.chapters.ch06.core.tts_flow_g2p import (
    apply_forbidden_tokens_mask,
    cfg_overshoot_probe,
    disambiguate_mandarin_polyphones,
    g2pw_candidate_weighted_softmax,
    integrate_ode_trajectory,
    marginal_gmm_ot_velocity,
    maskgct_iterative_unmask_schedule,
    multi_condition_cfg_velocity,
    ot_cfm_conditional_path,
    ot_cfm_masked_loss,
    sanitize_pre_tts_text,
    sway_sampling_grid,
)

_VOWEL_MEANS = np.array(
    [[1.2, -0.8], [-1.1, 1.2], [-0.9, -1.0], [0.8, 0.9]],
    dtype=np.float64,
)


def _make_peaked_row(vocab: int, top_idx: int, top_prob: float) -> np.ndarray:
    row = np.full(vocab, (1.0 - top_prob) / (vocab - 1), dtype=np.float64)
    row[top_idx] = top_prob
    return row


@lru_cache(maxsize=1)
def _ch06_rng_fixtures() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preserve exact canonical RNG stream (seed=202606) for standalone E06-07 & E06-14."""
    rng = np.random.default_rng(202606)
    x0_batch = rng.normal(0.0, 0.85, size=(32, 2))
    n_s = 128
    z_c = rng.standard_normal((n_s, 6))
    z_p_ind = rng.standard_normal((n_s, 4))
    z_t_ind = rng.standard_normal((n_s, 4))
    for arr in (x0_batch, z_c, z_p_ind, z_t_ind):
        arr.setflags(write=False)
    return x0_batch, z_c, z_p_ind, z_t_ind


def _run_e06_01(*, trace: bool = False, lang: str = "zh") -> dict:
    vocab = 32
    probs_seq = np.zeros((12, vocab), dtype=np.float64)
    tokens_seq = [1, 2, 3, 4, 9, 5, 6, 5, 6, 5, 6, 5]
    for t in range(4):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], 0.55)
    probs_seq[4] = np.full(vocab, 1.0 / vocab, dtype=np.float64)
    for t in range(5, 12):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], 0.97)

    det = ar_tts_entropy_and_loop_detector(probs_seq, tokens_seq, ngram_n=2, ngram_window=8)
    ln2 = math.log(2.0)
    peaks = [0.72] * 4 + [0.14] + [0.96] * 7
    probs16 = np.stack([_make_peaked_row(16, token, prob)
                        for token, prob in zip(tokens_seq, peaks)])
    det16 = ar_tts_entropy_and_loop_detector(probs16, tokens_seq, ngram_n=2, ngram_window=8)
    values = det16["entropies_nats"][[0, 4, 8]]
    paper = {
        "vocab": 16,
        "peak_probs": [peaks[t] for t in (0, 4, 8)],
        "nats": np.round(values, 4).tolist(),
        "bits": np.round(values / ln2, 4).tolist(),
        "spike_steps": det16["entropy_spike_steps"],
        "loop_steps": det16["high_confidence_loop_steps"],
    }
    h_healthy_bits = float(det["entropies_nats"][0]) / ln2
    h_uniform_bits = float(det["entropies_nats"][4]) / ln2
    h_loop_bits = float(det["entropies_nats"][8]) / ln2
    raw_logits = np.array([1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0], dtype=np.float64)
    rep_fix = repetition_aware_sampling_logits(
        raw_logits, recent_tokens=[3, 1, 1], penalty_strength=1.5, max_consecutive_same=2
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Worked example (V=16, max=4.0 bits) entropy triad", f"healthy(p=0.72)={paper['nats'][0]:.4f} nats ({paper['bits'][0]:.4f} bits), spike@4(p=0.14)={paper['nats'][1]:.4f} nats ({paper['bits'][1]:.4f} bits), loop@8(p=0.96)={paper['nats'][2]:.4f} nats ({paper['bits'][2]:.4f} bits)"))
            print(format_trace_step(2, "Worked example (V=16) flagged anomalies", f"spike_steps={paper['spike_steps']}, high_conf_loop={paper['loop_steps']}"))
            print(format_trace_step(3, "Extension (V=32, max=3.4657 nats / 5.0 bits) step entropy H_t", f"healthy(p=0.55)={det['entropies_nats'][0]:.4f} nats ({h_healthy_bits:.4f} bits), uniform@4={det['entropies_nats'][4]:.4f} nats ({h_uniform_bits:.4f} bits), loop(p=0.97)@8={det['entropies_nats'][8]:.4f} nats ({h_loop_bits:.4f} bits < 0.5 bit)"))
            print(format_trace_step(4, "Extension (V=32) anomaly detection", f"spike_steps={det['entropy_spike_steps']}, high_conf_loop={det['high_confidence_loop_steps']}"))
            print(format_trace_step(5, "Repetition-aware sampling on recent=[3,1,1]", f"P(tok 1): {rep_fix['probs_before'][1]:.4f} -> {rep_fix['probs_after'][1]:.6f} (hard_masked={rep_fix['hard_masked_token']})"))
        else:
            print(format_trace_step(1, "题面算例（V=16，上限 4.0 bits）三态步级熵", f"健康(p=0.72)={paper['nats'][0]:.4f} nats ({paper['bits'][0]:.4f} bits)，熵峰@4(p=0.14)={paper['nats'][1]:.4f} nats ({paper['bits'][1]:.4f} bits)，复读@8(p=0.96)={paper['nats'][2]:.4f} nats ({paper['bits'][2]:.4f} bits)"))
            print(format_trace_step(2, "题面算例（V=16）异常步检出", f"熵峰步={paper['spike_steps']}，高置信循环步={paper['loop_steps']}"))
            print(format_trace_step(3, "扩展算例步级香农熵 H_t（V=32，上限 ln 32=3.4657 nats / 5.0 bits）", f"健康(p=0.55)={det['entropies_nats'][0]:.4f} nats ({h_healthy_bits:.4f} bits)，白噪坍缩@4={det['entropies_nats'][4]:.4f} nats ({h_uniform_bits:.4f} bits)，低熵复读(p=0.97)@8={det['entropies_nats'][8]:.4f} nats ({h_loop_bits:.4f} bits < 0.5 bit)"))
            print(format_trace_step(4, "扩展算例（V=32）异常检测结果", f"熵峰步={det['entropy_spike_steps']}，高置信循环步={det['high_confidence_loop_steps']}"))
            print(format_trace_step(5, "重复感知采样（recent=[3,1,1]）", f"P(tok 1): {rep_fix['probs_before'][1]:.4f} -> {rep_fix['probs_after'][1]:.6f}（硬屏蔽={rep_fix['hard_masked_token']}）"))
    return {
        "worked_example": paper,
        "max_entropy_nats": round(det["max_entropy_nats"], 4),
        "max_entropy_bits": round(h_uniform_bits, 4),
        "healthy_step0_h": round(float(det["entropies_nats"][0]), 4),
        "healthy_step0_bits": round(h_healthy_bits, 4),
        "spike_step4_h": round(float(det["entropies_nats"][4]), 4),
        "loop_step8_h": round(float(det["entropies_nats"][8]), 4),
        "loop_step8_bits": round(h_loop_bits, 4),
        "loop_below_half_bit_trigger": bool(h_loop_bits < 0.5),
        "spike_steps": det["entropy_spike_steps"],
        "loop_steps": det["high_confidence_loop_steps"],
        "rep_tok1_prob_before": round(float(rep_fix["probs_before"][1]), 4),
        "rep_tok1_prob_after": round(float(rep_fix["probs_after"][1]), 6),
        "hard_masked_token": rep_fix["hard_masked_token"],
    }


def _run_e06_02(*, trace: bool = False, lang: str = "zh") -> dict:
    t_a, l_txt = 12, 6
    a_good = np.zeros((t_a, l_txt), dtype=np.float64)
    for t in range(t_a):
        center = t * (l_txt - 1) / (t_a - 1)
        a_good[t] = np.exp(-0.5 * ((np.arange(l_txt) - center) / 0.45) ** 2)
    a_good /= a_good.sum(axis=1, keepdims=True)

    a_skip = a_good.copy()
    skip_centers = [0.0, 0.4, 0.8, 1.0, 1.2, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.0]
    for t, c in enumerate(skip_centers):
        a_skip[t] = np.exp(-0.5 * ((np.arange(l_txt) - c) / 0.30) ** 2)
    a_skip /= a_skip.sum(axis=1, keepdims=True)

    a_stall = a_good.copy()
    stall_centers = [0.0, 0.8, 1.8, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.2, 4.2, 5.0]
    for t, c in enumerate(stall_centers):
        a_stall[t] = np.exp(-0.5 * ((np.arange(l_txt) - c) / 0.30) ** 2)
    a_stall /= a_stall.sum(axis=1, keepdims=True)

    p_good = attention_monotonicity_and_skip_probe(a_good)
    p_skip = attention_monotonicity_and_skip_probe(a_skip)
    p_stall = attention_monotonicity_and_skip_probe(a_stall)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Healthy diagonal attention", f"diag_focus={p_good['diagonal_focus_score']:.4f}, skipped={p_good['skipped_text_indices']}"))
            print(format_trace_step(2, "Word-skip failure mode", f"skipped={p_skip['skipped_text_indices']}, jump_steps={p_skip['jump_steps']}"))
            print(format_trace_step(3, "Stutter/stall failure mode", f"stall_steps={p_stall['stall_steps']}, diag_focus={p_stall['diagonal_focus_score']:.4f}"))
        else:
            print(format_trace_step(1, "健康对角注意力", f"对角聚焦={p_good['diagonal_focus_score']:.4f}，漏词={p_good['skipped_text_indices']}"))
            print(format_trace_step(2, "漏词跳跃故障", f"漏词索引={p_skip['skipped_text_indices']}，跳变步={p_skip['jump_steps']}"))
            print(format_trace_step(3, "结巴停滞故障", f"停滞步={p_stall['stall_steps']}，对角聚焦={p_stall['diagonal_focus_score']:.4f}"))
    return {
        "good_diag_focus": round(p_good["diagonal_focus_score"], 4),
        "good_skipped": p_good["skipped_text_indices"],
        "skip_skipped": p_skip["skipped_text_indices"],
        "skip_jump_steps": p_skip["jump_steps"],
        "stall_steps": p_stall["stall_steps"],
        "stall_diag_focus": round(p_stall["diagonal_focus_score"], 4),
    }


def _run_e06_03(*, trace: bool = False, lang: str = "zh") -> dict:
    b_75hz = zero_shot_prompt_concat_budget(
        prompt_text_tokens=15, target_text_tokens=20, prompt_audio_s=5.0, target_audio_s=4.0,
        codec_hz=75.0, n_codebooks=8, global_spk_prefix_tokens=32,
    )
    b_25hz = zero_shot_prompt_concat_budget(
        prompt_text_tokens=15, target_text_tokens=20, prompt_audio_s=5.0, target_audio_s=4.0,
        codec_hz=25.0, n_codebooks=1, global_spk_prefix_tokens=32,
    )
    b_12hz = zero_shot_prompt_concat_budget(
        prompt_text_tokens=15, target_text_tokens=20, prompt_audio_s=5.0, target_audio_s=4.0,
        codec_hz=12.5, n_codebooks=16, global_spk_prefix_tokens=32,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Prompt concat total steps (5 s ref + 4 s tgt)", f"75 Hz={b_75hz['concat_total_steps']}, 25 Hz={b_25hz['concat_total_steps']}, 12.5 Hz={b_12hz['concat_total_steps']}"))
            print(format_trace_step(2, "Global 32-tok speaker prefix @ 12.5 Hz", f"steps={b_12hz['global_total_steps']} vs concat={b_12hz['concat_total_steps']} (quad attn savings={100.0 * b_12hz['quadratic_attn_savings']:.2f}%)"))
        else:
            print(format_trace_step(1, "提示拼接总步数（5 s 参考 + 4 s 目标）", f"75 Hz={b_75hz['concat_total_steps']}，25 Hz={b_25hz['concat_total_steps']}，12.5 Hz={b_12hz['concat_total_steps']}"))
            print(format_trace_step(2, "12.5 Hz 下全局 32-token 说话人前缀", f"步数 {b_12hz['global_total_steps']} vs {b_12hz['concat_total_steps']}（二次注意力节约 {100.0 * b_12hz['quadratic_attn_savings']:.2f}%）"))
    return {
        "hz75_concat_steps": b_75hz["concat_total_steps"],
        "hz75_prompt_ratio": round(b_75hz["concat_prompt_ratio"], 4),
        "hz25_concat_steps": b_25hz["concat_total_steps"],
        "hz12_concat_steps": b_12hz["concat_total_steps"],
        "hz12_global_steps": b_12hz["global_total_steps"],
        "hz12_quad_savings": round(b_12hz["quadratic_attn_savings"], 4),
        "hz75_to_hz12_step_ratio": round(b_75hz["concat_total_steps"] / b_12hz["concat_total_steps"], 3),
    }


def _run_e06_04(*, trace: bool = False, lang: str = "zh") -> dict:
    qwen3 = streaming_tts_ttfa_ms(
        codec_hz=12.5, first_chunk_frames=1, lookahead_frames=0,
        text_wait_tokens=1, text_stream_tps=40.0, lm_ms_per_frame=48.0,
        acoustic_decode_ms=24.0, ola_ms=0.0,
    )
    firered = streaming_tts_ttfa_ms(
        codec_hz=12.5, first_chunk_frames=2, lookahead_frames=0,
        text_wait_tokens=2, text_stream_tps=40.0, lm_ms_per_frame=30.0,
        acoustic_decode_ms=22.0, ola_ms=8.0,
    )
    cosy2 = streaming_tts_ttfa_ms(
        codec_hz=25.0, first_chunk_frames=5, lookahead_frames=3,
        text_wait_tokens=2, text_stream_tps=40.0, lm_ms_per_frame=7.5,
        acoustic_decode_ms=30.0, ola_ms=10.0,
    )
    offline_nar = streaming_tts_ttfa_ms(
        codec_hz=25.0, first_chunk_frames=100, lookahead_frames=0,
        text_wait_tokens=24, text_stream_tps=30.0, lm_ms_per_frame=0.0,
        acoustic_decode_ms=260.0, ola_ms=0.0, offline_utterance_s=4.0,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Qwen3-TTS-12Hz (1f, 0 lookahead)", f"TTFA={qwen3['ttfa_ms']:.1f} ms (txt={qwen3['text_wait_ms']:.0f} + lm={qwen3['lm_gen_ms']:.0f} + dec={qwen3['acoustic_decode_ms']:.0f})"))
            print(format_trace_step(2, "FireRedTTS-2 / CosyVoice 2", f"TTFA={firered['ttfa_ms']:.1f} ms / {cosy2['ttfa_ms']:.1f} ms"))
            print(format_trace_step(3, "Offline NAR (full 24-tok wait)", f"TTFA={offline_nar['ttfa_ms']:.1f} ms ({offline_nar['ttfa_ms'] / qwen3['ttfa_ms']:.2f}x slower than Qwen3-12Hz)"))
        else:
            print(format_trace_step(1, "Qwen3-TTS-12Hz（首包 1 帧、0 前瞻）", f"TTFA={qwen3['ttfa_ms']:.1f} ms（文本 {qwen3['text_wait_ms']:.0f} + LM {qwen3['lm_gen_ms']:.0f} + 解码 {qwen3['acoustic_decode_ms']:.0f}）"))
            print(format_trace_step(2, "FireRedTTS-2 / CosyVoice 2", f"TTFA={firered['ttfa_ms']:.1f} ms / {cosy2['ttfa_ms']:.1f} ms"))
            print(format_trace_step(3, "离线 NAR（等满整句 24 tokens）", f"TTFA={offline_nar['ttfa_ms']:.1f} ms（比 Qwen3-12Hz 慢 {offline_nar['ttfa_ms'] / qwen3['ttfa_ms']:.2f}x）"))
    return {
        "qwen3_12hz_ttfa_ms": round(qwen3["ttfa_ms"], 2),
        "firered2_ttfa_ms": round(firered["ttfa_ms"], 2),
        "cosyvoice2_ttfa_ms": round(cosy2["ttfa_ms"], 2),
        "offline_nar_ttfa_ms": round(offline_nar["ttfa_ms"], 2),
        "speedup_qwen3_vs_offline": round(offline_nar["ttfa_ms"] / qwen3["ttfa_ms"], 2),
    }


def _run_e06_05(*, trace: bool = False, lang: str = "zh") -> dict:
    x0_m = np.array([[0.5, -0.5], [-0.4, 0.8], [0.2, -0.6], [-0.3, 0.4]], dtype=np.float64)
    x1_m = np.array([[1.2, 0.6], [0.9, -0.3], [1.4, 0.8], [-0.8, 1.1]], dtype=np.float64)
    v_pred_m = np.array([[9.9, -9.9], [8.8, 7.7], [1.0, 1.2], [-0.6, 0.8]], dtype=np.float64)
    mask_m = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    psi_half, u_exact = ot_cfm_conditional_path(x0_m, x1_m, tau=0.5, sigma_min=1e-4)
    mloss = ot_cfm_masked_loss(v_pred_m, x0_m, x1_m, mask_m, sigma_min=1e-4)
    v_pred_prompt_changed = v_pred_m.copy()
    v_pred_prompt_changed[:2] = -100.0
    mloss_check = ot_cfm_masked_loss(v_pred_prompt_changed, x0_m, x1_m, mask_m, sigma_min=1e-4)
    eps_fd = 1e-6
    vp_p = v_pred_m.copy()
    vp_p[2, 0] += eps_fd
    vp_n = v_pred_m.copy()
    vp_n[2, 0] -= eps_fd
    fd_grad = (
        ot_cfm_masked_loss(vp_p, x0_m, x1_m, mask_m, sigma_min=1e-4)["loss"]
        - ot_cfm_masked_loss(vp_n, x0_m, x1_m, mask_m, sigma_min=1e-4)["loss"]
    ) / (2.0 * eps_fd)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "OT straight path @ tau=0.5 (frame 2)", f"psi={np.round(psi_half[2], 5).tolist()}, u={np.round(u_exact[2], 5).tolist()}"))
            print(format_trace_step(2, "Masked infilling MSE (mask=[0,0,1,1])", f"loss={mloss['loss']:.6f}, prompt-perturbation diff={abs(mloss['loss'] - mloss_check['loss']):.1e}"))
            print(format_trace_step(3, "Analytic vs finite-diff grad at (2,0)", f"|err|={abs(float(mloss['grad_v_pred'][2, 0]) - fd_grad):.2e}"))
        else:
            print(format_trace_step(1, "OT 直线路径 @ tau=0.5（第 2 帧）", f"psi={np.round(psi_half[2], 5).tolist()}，u={np.round(u_exact[2], 5).tolist()}"))
            print(format_trace_step(2, "掩码填空 MSE（mask=[0,0,1,1]）", f"loss={mloss['loss']:.6f}，提示帧剧烈扰动差值={abs(mloss['loss'] - mloss_check['loss']):.1e}"))
            print(format_trace_step(3, "解析梯度 vs 中心有限差分 (2,0)", f"|err|={abs(float(mloss['grad_v_pred'][2, 0]) - fd_grad):.2e}"))
    return {
        "psi_frame2_half": [round(float(v), 5) for v in psi_half[2]],
        "u_frame2_exact": [round(float(v), 5) for v in u_exact[2]],
        "masked_loss": round(mloss["loss"], 6),
        "prompt_invariance_diff": abs(mloss["loss"] - mloss_check["loss"]),
        "grad_fd_err": abs(float(mloss["grad_v_pred"][2, 0]) - fd_grad),
    }


def _run_e06_06(*, trace: bool = False, lang: str = "zh") -> dict:
    x0_grid = np.array(
        [[0.25, -0.15], [-0.30, 0.22], [0.18, 0.35], [-0.20, -0.28], [0.42, 0.08], [-0.12, 0.44]],
        dtype=np.float64,
    )
    vel_gmm = lambda x, tau: marginal_gmm_ot_velocity(x, tau, _VOWEL_MEANS, target_std=0.45)
    ref_grid = np.linspace(0.0, 1.0, 1025)
    x_ref = integrate_ode_trajectory(vel_gmm, x0_grid, ref_grid, method="midpoint")["endpoint"]

    euler_errs: dict[int, float] = {}
    mid_errs: dict[int, float] = {}
    for n_st in (4, 8, 16, 32):
        g_unif = np.linspace(0.0, 1.0, n_st + 1)
        e_res = integrate_ode_trajectory(vel_gmm, x0_grid, g_unif, method="euler")
        m_res = integrate_ode_trajectory(vel_gmm, x0_grid, g_unif, method="midpoint")
        euler_errs[n_st] = float(np.sqrt(np.mean(np.sum((e_res["endpoint"] - x_ref) ** 2, axis=-1))))
        mid_errs[n_st] = float(np.sqrt(np.mean(np.sum((m_res["endpoint"] - x_ref) ** 2, axis=-1))))

    euler_order = math.log2(euler_errs[16] / euler_errs[32])
    mid_order = math.log2(mid_errs[16] / mid_errs[32])
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Euler RMSE (N=8,16,32)", f"{euler_errs[8]:.5f} -> {euler_errs[16]:.5f} -> {euler_errs[32]:.5f} (order={euler_order:.3f} ~ O(h))"))
            print(format_trace_step(2, "RK2 Midpoint RMSE (N=8,16,32)", f"{mid_errs[8]:.5f} -> {mid_errs[16]:.5f} -> {mid_errs[32]:.5f} (order={mid_order:.3f} ~ O(h^2))"))
            print(format_trace_step(3, "Iso-NFE audit (16 base evals)", f"Midpoint N=8 ({mid_errs[8]:.5f}) beats Euler N=16 ({euler_errs[16]:.5f})"))
        else:
            print(format_trace_step(1, "Euler 误差（N=8,16,32）", f"{euler_errs[8]:.5f} -> {euler_errs[16]:.5f} -> {euler_errs[32]:.5f}（实测阶={euler_order:.3f}≈1）"))
            print(format_trace_step(2, "RK2 中点法误差（N=8,16,32）", f"{mid_errs[8]:.5f} -> {mid_errs[16]:.5f} -> {mid_errs[32]:.5f}（实测阶={mid_order:.3f}≈2）"))
            print(format_trace_step(3, "等 NFE 审计（16 次场评估）", f"中点法 N=8（{mid_errs[8]:.5f}）显著优于 Euler N=16（{euler_errs[16]:.5f}）"))
    return {
        "euler_err_n8": round(euler_errs[8], 6),
        "euler_err_n16": round(euler_errs[16], 6),
        "euler_err_n32": round(euler_errs[32], 6),
        "mid_err_n8": round(mid_errs[8], 6),
        "mid_err_n16": round(mid_errs[16], 6),
        "mid_err_n32": round(mid_errs[32], 6),
        "euler_empirical_order": round(euler_order, 3),
        "midpoint_empirical_order": round(mid_order, 3),
        "nfe_midpoint_n8_cfg": 8 * 2 * 2,
    }


def _run_e06_07(*, trace: bool = False, lang: str = "zh") -> dict:
    x0_batch, _, _, _ = _ch06_rng_fixtures()
    grid_u8 = sway_sampling_grid(8, sway_coef=0.0)
    grid_s8 = sway_sampling_grid(8, sway_coef=-1.0)
    early_frac_u8 = float(np.mean(grid_u8[1:-1] < 0.30))
    early_frac_s8 = float(np.mean(grid_s8[1:-1] < 0.30))

    wide_modes = np.array([[3.2, -2.4], [-3.0, 2.8], [-2.6, -2.8], [2.8, 2.6]], dtype=np.float64)
    vel_wide = lambda x, tau: marginal_gmm_ot_velocity(x, tau, wide_modes, target_std=0.45)
    ref_batch = integrate_ode_trajectory(vel_wide, x0_batch, np.linspace(0.0, 1.0, 513), method="midpoint")["endpoint"]
    u8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_u8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    s8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_s8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "First interior step tau[1] (N=8)", f"uniform={grid_u8[1]:.5f} vs sway(s=-1.0)={grid_s8[1]:.5f} (denser near tau=0)"))
            print(format_trace_step(2, "Fraction of interior steps < 0.30", f"uniform={early_frac_u8:.4f} vs sway={early_frac_s8:.4f}"))
            print(format_trace_step(3, "8-step Euler error on 4-mode flow", f"uniform={u8_err:.5f} -> sway={s8_err:.5f} ({(1.0 - s8_err / u8_err) * 100.0:.2f}% reduction)"))
        else:
            print(format_trace_step(1, "首步流时间 tau[1]（N=8）", f"均匀={grid_u8[1]:.5f} vs Sway(s=-1.0)={grid_s8[1]:.5f}（起点高密采样）"))
            print(format_trace_step(2, "tau < 0.30 早期内点占比", f"均匀={early_frac_u8:.4f} vs Sway={early_frac_s8:.4f}"))
            print(format_trace_step(3, "8 步 Euler 多峰流场误差", f"均匀={u8_err:.5f} -> Sway={s8_err:.5f}（误差下降 {(1.0 - s8_err / u8_err) * 100.0:.2f}%）"))
    return {
        "uniform_step1_tau": round(float(grid_u8[1]), 5),
        "sway_step1_tau": round(float(grid_s8[1]), 5),
        "early_points_frac_uniform": round(early_frac_u8, 4),
        "early_points_frac_sway": round(early_frac_s8, 4),
        "mean_err_uniform_n8": round(u8_err, 5),
        "mean_err_sway_n8": round(s8_err, 5),
        "sway_err_reduction_pct": round((1.0 - s8_err / u8_err) * 100.0, 2),
    }


def _run_e06_08(*, trace: bool = False, lang: str = "zh") -> dict:
    tgt_vowel = np.array([1.2, -0.8], dtype=np.float64)
    x0_cfg = np.array([-0.25, 0.20], dtype=np.float64)
    sweep = cfg_overshoot_probe(
        x0_cfg, tgt_vowel, _VOWEL_MEANS, w_values=(0.0, 1.0, 2.0, 3.0, 5.0, 8.0),
        n_steps=16, target_std=0.22, cond_blur=0.40, clip_radius=1.65, method="midpoint",
    )
    by_w = {int(item["w_cfg"]): item for item in sweep}
    mc_v = multi_condition_cfg_velocity(
        np.array([0.2, -0.1]), np.array([1.0, -0.4]), np.array([1.3, -0.9]),
        w_txt=2.0, w_spk=3.0,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Under-guided (w=0,1) -> sweet spot (w=2,3)", f"dist: w0={by_w[0]['dist_to_target']:.4f}, w1={by_w[1]['dist_to_target']:.4f}, w2={by_w[2]['dist_to_target']:.4f}, w3={by_w[3]['dist_to_target']:.4f}"))
            print(format_trace_step(2, "Excessive CFG overshoot (w=8)", f"overshoot={by_w[8]['radial_overshoot']:.4f}, energy={by_w[8]['energy_ratio_db']:+.2f} dB, clip={by_w[8]['clip_fraction']:.4f}"))
            print(format_trace_step(3, "MegaTTS 3 multi-cond CFG (w_txt=2, w_spk=3)", np.round(mc_v, 4).tolist()))
        else:
            print(format_trace_step(1, "欠引导 (w=0,1) -> 甜点区 (w=2,3)", f"目标距离: w0={by_w[0]['dist_to_target']:.4f}, w1={by_w[1]['dist_to_target']:.4f}, w2={by_w[2]['dist_to_target']:.4f}, w3={by_w[3]['dist_to_target']:.4f}"))
            print(format_trace_step(2, "过引导过冲饱和 (w=8)", f"径向过冲={by_w[8]['radial_overshoot']:.4f}，能量={by_w[8]['energy_ratio_db']:+.2f} dB，削波占比={by_w[8]['clip_fraction']:.4f}"))
            print(format_trace_step(3, "MegaTTS 3 多条件解耦 CFG (w_txt=2, w_spk=3)", np.round(mc_v, 4).tolist()))
    return {
        "w0_dist": round(by_w[0]["dist_to_target"], 4),
        "w1_dist": round(by_w[1]["dist_to_target"], 4),
        "w2_dist": round(by_w[2]["dist_to_target"], 4),
        "w3_dist": round(by_w[3]["dist_to_target"], 4),
        "w3_overshoot": round(by_w[3]["radial_overshoot"], 4),
        "w8_dist": round(by_w[8]["dist_to_target"], 4),
        "w8_overshoot": round(by_w[8]["radial_overshoot"], 4),
        "w8_energy_db": round(by_w[8]["energy_ratio_db"], 2),
        "w8_clip_frac": round(by_w[8]["clip_fraction"], 4),
        "multi_cond_vel": [round(float(v), 4) for v in mc_v],
    }


def _run_e06_09(*, trace: bool = False, lang: str = "zh") -> dict:
    mg_cos = maskgct_iterative_unmask_schedule(seq_len=100, n_rounds=8, schedule="cosine")
    mg_lin = maskgct_iterative_unmask_schedule(seq_len=100, n_rounds=8, schedule="linear")
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Cosine unmasked/round (L=100, R=8)", f"{mg_cos['unmasked_per_round']} (first 2={sum(mg_cos['unmasked_per_round'][:2])}, last 2={sum(mg_cos['unmasked_per_round'][-2:])})"))
            print(format_trace_step(2, "Linear unmasked/round", mg_lin["unmasked_per_round"]))
        else:
            print(format_trace_step(1, "余弦调度每轮解蔽数（L=100, R=8）", f"{mg_cos['unmasked_per_round']}（前 2 轮谨慎解蔽 {sum(mg_cos['unmasked_per_round'][:2])}，末 2 轮 {sum(mg_cos['unmasked_per_round'][-2:])}）"))
            print(format_trace_step(2, "线性调度每轮解蔽数", mg_lin["unmasked_per_round"]))
    return {
        "cosine_masked_counts": mg_cos["masked_counts"],
        "cosine_unmasked_per_round": mg_cos["unmasked_per_round"],
        "linear_unmasked_per_round": mg_lin["unmasked_per_round"],
        "cosine_first2_unmasked": sum(mg_cos["unmasked_per_round"][:2]),
        "cosine_last2_unmasked": sum(mg_cos["unmasked_per_round"][-2:]),
    }


def _run_e06_10(*, trace: bool = False, lang: str = "zh") -> dict:
    raw_llm = (
        "## 报价汇总\n"
        "- 截至 2026-12-07，**Qwen3-TTS** v2.5 降价 `15.5%`，单价 $1,250.50（折合 ¥98.5/千字）。\n"
        "| 指标 | 数值 |\n|---|---|\n| 首包延迟 | 97 ms |\n"
        "详情见 https://example.com/docs/tts。\n"
        "```python\nprint('hello')\n```\n"
    )
    san = sanitize_pre_tts_text(raw_llm, lang="zh")
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Non-speakable glyphs cleaned", f"{san['raw_non_speakable_glyphs']} -> {san['residual_non_speakable_glyphs']} ({100.0 * san['glyph_reduction_ratio']:.1f}% reduction)"))
            print(format_trace_step(2, "Expanded NSW & Markdown counts", san["counts"]))
            print(format_trace_step(3, "Spoken preview", san["spoken_text"][:54]))
        else:
            print(format_trace_step(1, "不可朗读符号清洗", f"{san['raw_non_speakable_glyphs']} -> {san['residual_non_speakable_glyphs']}（清除率 {100.0 * san['glyph_reduction_ratio']:.1f}%）"))
            print(format_trace_step(2, "各类规范化展开计数", san["counts"]))
            print(format_trace_step(3, "口语化预览", san["spoken_text"][:54]))
    return {
        "raw_non_speakable_glyphs": san["raw_non_speakable_glyphs"],
        "residual_non_speakable_glyphs": san["residual_non_speakable_glyphs"],
        "glyph_reduction_ratio": round(san["glyph_reduction_ratio"], 4),
        "counts": san["counts"],
        "spoken_preview": san["spoken_text"][:54],
    }


def _run_e06_11(*, trace: bool = False, lang: str = "zh") -> dict:
    tok_logits = np.array([2.4, 1.8, 3.1, 1.5, 0.9, 1.2], dtype=np.float64)
    forbid_res = apply_forbidden_tokens_mask(tok_logits, forbidden_ids=[2, 3, 4, 5], temperature=1.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Forbidden token mass {**,#,```,|} before -> after", f"{forbid_res['forbidden_mass_before']:.5f} -> {forbid_res['forbidden_mass_after']:.1f}"))
            print(format_trace_step(2, "Allowed tok 0 renorm", f"{forbid_res['probs_raw'][0]:.5f} -> {forbid_res['probs_masked'][0]:.5f} (identity |err|={forbid_res['renorm_identity_err']:.2e})"))
        else:
            print(format_trace_step(1, "禁用符号概率质量 {**,#,```,|} 屏蔽前后", f"{forbid_res['forbidden_mass_before']:.5f} -> {forbid_res['forbidden_mass_after']:.1f}"))
            print(format_trace_step(2, "合法 token 0 重归一化", f"{forbid_res['probs_raw'][0]:.5f} -> {forbid_res['probs_masked'][0]:.5f}（恒等式误差 {forbid_res['renorm_identity_err']:.2e}）"))
    return {
        "forbidden_mass_before": round(forbid_res["forbidden_mass_before"], 5),
        "forbidden_mass_after": float(forbid_res["forbidden_mass_after"]),
        "allowed_tok0_before": round(float(forbid_res["probs_raw"][0]), 5),
        "allowed_tok0_after": round(float(forbid_res["probs_masked"][0]), 5),
        "renorm_identity_err": float(forbid_res["renorm_identity_err"]),
    }


def _run_e06_12(*, trace: bool = False, lang: str = "zh") -> dict:
    poly_sent = "银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐。"
    poly_res = disambiguate_mandarin_polyphones(poly_sent)
    poly_pairs = [(r["char"], r["pinyin"]) for r in poly_res["resolved"]]

    g2pw_logits = np.array([-0.5, 1.4, 2.2, 0.3, 3.6, -1.0], dtype=np.float64)
    g2pw_mask = np.array([False, True, True, False, False, False])
    g2pw_out = g2pw_candidate_weighted_softmax(g2pw_logits, g2pw_mask, prior_weights=np.ones(6))
    if trace:
        if lang == "en":
            print(format_trace_step(1, f"Contextual polyphone disambiguation ({poly_res['n_polyphones']} chars)", poly_pairs))
            print(format_trace_step(2, "Unconstrained vs g2pW candidate softmax", f"unconstrained pred={g2pw_out['pred_unconstrained']} (invalid_mass={g2pw_out['invalid_mass_unconstrained']:.4f}) -> g2pW pred={g2pw_out['pred_g2pw']} (invalid=0.0)"))
        else:
            print(format_trace_step(1, f"语境多音字消歧（共 {poly_res['n_polyphones']} 字）", poly_pairs))
            print(format_trace_step(2, "无约束 Softmax vs g2pW 候选掩码", f"无约束预测={g2pw_out['pred_unconstrained']}（非法读音质量 {g2pw_out['invalid_mass_unconstrained']:.4f}）-> g2pW 预测={g2pw_out['pred_g2pw']}（非法质量=0.0）"))
    return {
        "n_polyphones": poly_res["n_polyphones"],
        "resolved_pairs": poly_pairs,
        "unconstrained_pred": g2pw_out["pred_unconstrained"],
        "g2pw_pred": g2pw_out["pred_g2pw"],
        "invalid_mass_unconstrained": round(g2pw_out["invalid_mass_unconstrained"], 4),
        "invalid_mass_g2pw": float(g2pw_out["invalid_mass_g2pw"]),
    }


def _run_e06_13(*, trace: bool = False, lang: str = "zh") -> dict:
    oov_raw = "欢迎来到重轻科技与长林工作室。"
    oov_fixed = "欢迎来到重[chóng]轻科技与长[zhǎng]林工作室。"
    r_oov_raw = disambiguate_mandarin_polyphones(oov_raw)
    r_oov_fix = disambiguate_mandarin_polyphones(oov_fixed)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Default prior on OOV proper nouns", [(r["char"], r["pinyin"], r["source"]) for r in r_oov_raw["resolved"]]))
            print(format_trace_step(2, "Inline Pinyin override (clean text intact)", [(r["char"], r["pinyin"], r["source"]) for r in r_oov_fix["resolved"]]))
        else:
            print(format_trace_step(1, "未登录专有名词默认先验读音", [(r["char"], r["pinyin"], r["source"]) for r in r_oov_raw["resolved"]]))
            print(format_trace_step(2, "内联拼音修补覆写（净文本不变）", [(r["char"], r["pinyin"], r["source"]) for r in r_oov_fix["resolved"]]))
    return {
        "clean_text_preserved": r_oov_fix["clean_text"] == oov_raw,
        "raw_readings": [(r["char"], r["pinyin"], r["source"]) for r in r_oov_raw["resolved"]],
        "override_readings": [(r["char"], r["pinyin"], r["source"]) for r in r_oov_fix["resolved"]],
        "n_overrides": r_oov_fix["n_overrides"],
    }


def _run_e06_14(*, trace: bool = False, lang: str = "zh") -> dict:
    _, z_c, z_p_ind, z_t_ind = _ch06_rng_fixtures()
    z_p_ent = 0.75 * z_c[:, :4] + 0.25 * z_p_ind
    z_t_ent = 0.80 * z_c[:, 2:6] + 0.20 * z_t_ind

    orth_good = factorized_attribute_orthogonality(z_c, z_p_ind, z_t_ind)
    orth_bad = factorized_attribute_orthogonality(z_c, z_p_ent, z_t_ent)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Disentangled (content, prosody, timbre)", f"mean_frob={orth_good['mean_cross_frob']:.4f}, mean_R2={orth_good['mean_linear_r2']:.4f}"))
            print(format_trace_step(2, "Coupled baseline (content leakage)", f"mean_frob={orth_bad['mean_cross_frob']:.4f}, mean_R2={orth_bad['mean_linear_r2']:.4f} (R2 cut={100.0 * (1.0 - orth_good['mean_linear_r2'] / orth_bad['mean_linear_r2']):.2f}%)"))
        else:
            print(format_trace_step(1, "解耦表征（内容/韵律/音色正交）", f"交叉 Frobenius={orth_good['mean_cross_frob']:.4f}，线性可预测 R2={orth_good['mean_linear_r2']:.4f}"))
            print(format_trace_step(2, "耦合基线（内容强泄漏）", f"交叉 Frobenius={orth_bad['mean_cross_frob']:.4f}，R2={orth_bad['mean_linear_r2']:.4f}（解耦降幅 {100.0 * (1.0 - orth_good['mean_linear_r2'] / orth_bad['mean_linear_r2']):.2f}%）"))
    return {
        "disentangled_mean_frob": round(orth_good["mean_cross_frob"], 4),
        "disentangled_mean_r2": round(orth_good["mean_linear_r2"], 4),
        "coupled_mean_frob": round(orth_bad["mean_cross_frob"], 4),
        "coupled_mean_r2": round(orth_bad["mean_linear_r2"], 4),
        "r2_reduction_ratio": round(1.0 - orth_good["mean_linear_r2"] / orth_bad["mean_linear_r2"], 4),
    }


def _run_e06_15(*, trace: bool = False, lang: str = "zh") -> dict:
    turns = [
        {"speaker_id": "S1", "n_words": 8, "role": "main", "base_f0_hz": 135.0, "rate_scale": 1.0},
        {"speaker_id": "S2", "n_words": 2, "role": "backchannel", "base_f0_hz": 215.0, "rate_scale": 1.25, "fto_override_ms": -700.0},
        {"speaker_id": "S2", "n_words": 7, "role": "main", "base_f0_hz": 215.0, "rate_scale": 1.05},
        {"speaker_id": "S1", "n_words": 6, "role": "interruption", "base_f0_hz": 135.0, "rate_scale": 1.10},
    ]
    pod = podcast_dialogue_turn_scheduler(
        turns, base_rate_wps=2.8, default_gap_ms=220.0,
        backchannel_overlap_ms=180.0, interruption_overlap_ms=260.0,
        f0_entrainment_alpha=0.25,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "4-turn dialogue timeline", f"total={pod['total_duration_ms']:.1f} ms, overlap={pod['total_overlap_ms']:.1f} ms ({100.0 * pod['overlap_ratio']:.2f}%, {pod['n_overlaps']} overlaps)"))
            print(format_trace_step(2, "Cross-turn f0 entrainment (alpha=0.25)", f"S2 turn2 eff_f0={pod['schedule'][2]['effective_f0_hz']} Hz (down from 215), S1 turn3 eff_f0={pod['schedule'][3]['effective_f0_hz']} Hz (up from 135)"))
        else:
            print(format_trace_step(1, "4 轮播客对话时序", f"总长 {pod['total_duration_ms']:.1f} ms，重叠 {pod['total_overlap_ms']:.1f} ms（占比 {100.0 * pod['overlap_ratio']:.2f}%，{pod['n_overlaps']} 处重叠）"))
            print(format_trace_step(2, "跨轮基频协同 (alpha=0.25)", f"S2 第 2 轮 eff_f0={pod['schedule'][2]['effective_f0_hz']} Hz（由 215 下探），S1 第 3 轮 eff_f0={pod['schedule'][3]['effective_f0_hz']} Hz（由 135 上抬）"))
    return {
        "total_duration_ms": round(pod["total_duration_ms"], 1),
        "total_overlap_ms": round(pod["total_overlap_ms"], 1),
        "overlap_ratio": round(pod["overlap_ratio"], 4),
        "n_overlaps": pod["n_overlaps"],
        "s2_turn2_eff_f0_hz": pod["schedule"][2]["effective_f0_hz"],
        "s1_turn3_eff_f0_hz": pod["schedule"][3]["effective_f0_hz"],
    }


def _run_e06_16(*, trace: bool = False, lang: str = "zh") -> dict:
    orig_grid = np.arange(10 * 4, dtype=int).reshape(10, 4)
    new_span = np.full((3, 4), 777, dtype=int)
    vc = voicecraft_token_rearrangement(orig_grid, edit_start=3, edit_end=5, replacement_tokens=new_span)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Rearranged [L, MASK, R, MASK, span, END]", f"orig={orig_grid.shape[0]} -> rearranged={vc['rearranged'].shape[0]}, prefix_len={vc['prefix_len']}"))
            print(format_trace_step(2, "Round-trip splice (2f -> 3f span)", f"reconstructed={vc['reconstructed'].shape[0]}, bidirectional={vc['bidirectional_context_visible']}, unedited_exact={vc['unedited_preserved_exact']}"))
        else:
            print(format_trace_step(1, "重排序列 [L, MASK, R, MASK, span, END]", f"原长 {orig_grid.shape[0]} -> 重排 {vc['rearranged'].shape[0]}，双向上下文前缀={vc['prefix_len']}"))
            print(format_trace_step(2, "无损拼接回环（2 帧 -> 3 帧替换）", f"重建长 {vc['reconstructed'].shape[0]}，双向可见={vc['bidirectional_context_visible']}，未编辑段无损={vc['unedited_preserved_exact']}"))
    return {
        "orig_len": int(orig_grid.shape[0]),
        "rearranged_len": int(vc["rearranged"].shape[0]),
        "prefix_len": vc["prefix_len"],
        "reconstructed_len": int(vc["reconstructed"].shape[0]),
        "bidirectional_visible": vc["bidirectional_context_visible"],
        "unedited_preserved_exact": vc["unedited_preserved_exact"],
    }


def _run_e06_17(*, trace: bool = False, lang: str = "zh") -> dict:
    def _lp_from_rows(rows: list[list[float]]) -> np.ndarray:
        arr = np.asarray(rows, dtype=np.float64)
        arr = arr / np.sum(arr, axis=1, keepdims=True)
        return np.log(np.maximum(arr, 1e-12))

    lp_clean = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.08, 0.02, 0.86, 0.02, 0.02],
        [0.10, 0.02, 0.84, 0.02, 0.02],
        [0.08, 0.02, 0.02, 0.86, 0.02],
        [0.12, 0.02, 0.02, 0.82, 0.02],
    ])
    lp_mis = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.08, 0.02, 0.03, 0.02, 0.85],
        [0.10, 0.02, 0.03, 0.02, 0.83],
        [0.08, 0.02, 0.02, 0.86, 0.02],
        [0.12, 0.02, 0.02, 0.82, 0.02],
    ])
    lp_shift = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.10, 0.82, 0.04, 0.02, 0.02],
        [0.08, 0.02, 0.86, 0.02, 0.02],
        [0.08, 0.02, 0.86, 0.02, 0.02],
        [0.10, 0.02, 0.02, 0.84, 0.02],
    ])
    stale_align = [(1, 0, 2), (2, 2, 4), (3, 4, 6)]
    sf_clean = ctc_gop_segmentation_free(lp_clean, [1, 2, 3], blank=0)
    sf_mis = ctc_gop_segmentation_free(lp_mis, [1, 2, 3], blank=0)
    sf_shift = ctc_gop_segmentation_free(lp_shift, [1, 2, 3], blank=0)
    fa_clean = classical_forced_alignment_gop(lp_clean, stale_align, exclude_blank=True, blank=0)
    fa_shift = classical_forced_alignment_gop(lp_shift, stale_align, exclude_blank=True, blank=0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Clean /k ae t/ & mispronounced /e/", f"GOP-SF clean={sf_clean['per_phoneme'][1]['gop_sf']:.5f}, mis={sf_mis['per_phoneme'][1]['gop_sf']:.4f} (best_p={sf_mis['per_phoneme'][1]['best_phoneme']})"))
            print(format_trace_step(2, "Boundary-shifted canonical /ae/ (stale align)", f"GOP_FA collapses to {fa_shift[1]['gop_fa']:.4f} vs GOP-SF robust at {sf_shift['per_phoneme'][1]['gop_sf']:.5f}"))
        else:
            print(format_trace_step(1, "标准 /k ae t/ 与错发 /e/", f"GOP-SF 标准={sf_clean['per_phoneme'][1]['gop_sf']:.5f}，错发={sf_mis['per_phoneme'][1]['gop_sf']:.4f}（检出音素={sf_mis['per_phoneme'][1]['best_phoneme']}）"))
            print(format_trace_step(2, "边界偏移但发音正确（陈旧强制对齐）", f"GOP_FA 误判暴跌至 {fa_shift[1]['gop_fa']:.4f}，GOP-SF 稳健保持 {sf_shift['per_phoneme'][1]['gop_sf']:.5f}"))
    return {
        "frame_posterior_err": sf_clean["max_frame_posterior_err"],
        "sf_clean_vowel": round(sf_clean["per_phoneme"][1]["gop_sf"], 5),
        "sf_mis_vowel": round(sf_mis["per_phoneme"][1]["gop_sf"], 4),
        "sf_mis_detected_phoneme": sf_mis["per_phoneme"][1]["best_phoneme"],
        "fa_clean_vowel": round(fa_clean[1]["gop_fa"], 5),
        "fa_shift_vowel": round(fa_shift[1]["gop_fa"], 4),
        "sf_shift_vowel": round(sf_shift["per_phoneme"][1]["gop_sf"], 5),
    }


def _run_e06_18(*, trace: bool = False, lang: str = "zh") -> dict:
    candidates = {
        "healthy": (0.015, 0.78, 1.03, 0),
        "robotic": (0.005, 0.35, 1.65, 0),
        "loop": (0.22, 0.76, 1.40, 3),
    }
    columns = {
        "balanced": (0.45, 0.30, 0.15, 0.10),
        "wer_heavy": (0.90, 0.04, 0.03, 0.03),
        "wer_only": (1.0, 0.0, 0.0, 0.0),
    }
    scores = {}
    for idx, (label, weights) in enumerate(columns.items(), 1):
        row = {}
        for name, (wer, sim, duration, loops) in candidates.items():
            reward = tts_reward_signal_bundle(asr_wer=wer, sim_o=sim, duration_ratio=duration,
                                              loop_count=loops, weights=weights)
            row[name] = round(reward["composite_reward"], 4)
            if label == "wer_heavy" and name == "robotic":
                minimum = round(reward["min_component"], 4)
                gap = round(reward["reward_hacking_gap"], 4)
        scores[label] = row
        if trace:
            title = ("均衡", "重 WER", "仅 WER")[idx - 1] if lang == "zh" else label
            print(format_trace_step(idx, title, row))
    return {
        "scores": scores,
        "balanced_composite": scores["balanced"]["healthy"],
        "hacked_balanced_w": scores["balanced"]["robotic"],
        "hacked_wer_heavy_w": scores["wer_heavy"]["robotic"],
        "hacked_min_component": minimum,
        "hacked_gap": gap,
        "loop_composite": scores["balanced"]["loop"],
    }


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E05-01",
        aliases=("E06-01",),
        tier=2,
        title_zh="自回归 TTS 步级熵峰、低熵复读循环与重复感知采样",
        title_en="AR TTS Stepwise Entropy Spikes, Loop Collapse, and Repetition-Aware Sampling",
        equations=("Eq. 5-4", "Eq. 5-6"),
        epistemic="exact",
        fn=_run_e06_01,
        section="§5.1.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="调节低熵复读峰值概率 loop_peak_prob（0.70–0.999，默认 0.97），观察步级熵跌破 0.5 bit 触发复读告警及重复感知采样清零锁死 token。",
        try_it_en="Sweep loop_peak_prob (0.70-0.999, default 0.97) to watch step entropy drop below 0.5 bit and repetition-aware masking break lock-in.",
    ),
    ExerciseSpec(
        id="E05-02",
        aliases=("E06-02",),
        tier=3,
        title_zh="交叉注意力单调性、漏词跳跃与结巴停滞探针",
        title_en="Cross-Attention Monotonicity, Word-Skip, and Stutter Probes",
        equations=("Eq. 5-5",),
        epistemic="exact",
        fn=_run_e06_02,
        section="§5.1.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="比较健康对角、漏词跳跃与结巴停滞三张注意力矩阵的游标速度与对角聚焦得分。",
        try_it_en="Compare cursor velocity and diagonal focus across healthy, word-skip, and stall maps.",
    ),
    ExerciseSpec(
        id="E05-03",
        aliases=("E06-03",),
        tier=1,
        title_zh="零样本上下文续写对比全局说话人前缀的开销算术",
        title_en="In-Context Continuation Versus Global Speaker Prefix Arithmetic",
        equations=("Eq. 5-1", "Eq. 5-2", "Eq. 5-3"),
        epistemic="exact",
        fn=_run_e06_03,
        section="§5.1.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="对比 75 Hz / 25 Hz / 12.5 Hz 编解码器下的提示拼接步数与全局说话人前缀二次注意力节约。",
        try_it_en="Compare 75/25/12.5 Hz concat steps and quadratic attention savings of a 32-token global prefix.",
    ),
    ExerciseSpec(
        id="E05-04",
        aliases=("E06-04",),
        tier=1,
        title_zh="流式 TTS 首包延迟（TTFA）瀑布对比",
        title_en="Streaming TTS Time-to-First-Audio (TTFA) Waterfall",
        equations=("Eq. 5-7", "Eq. 5-8"),
        epistemic="exact",
        fn=_run_e06_04,
        section="§5.1.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="拆解 Qwen3-12Hz (97 ms) / FireRedTTS-2 / CosyVoice 2 与离线 NAR (1060 ms) 的四段延迟瀑布。",
        try_it_en="Break down the 4-stage TTFA waterfall from Qwen3-12Hz (97 ms) to offline NAR (1060 ms).",
    ),
    ExerciseSpec(
        id="E05-05",
        aliases=("E06-05",),
        tier=2,
        title_zh="掩码 OT-CFM 直线路径与语音填空梯度核验",
        title_en="Masked OT-CFM Straight Path and Speech-Infilling Gradient Check",
        equations=("Eq. 5-9", "Eq. 5-10"),
        epistemic="exact",
        fn=_run_e06_05,
        section="§5.2.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="剧烈扰动未掩码提示帧的预测速度，验证掩码损失严格不变且解析梯度与有限差分一致。",
        try_it_en="Perturb unmasked prompt velocities wildly to confirm exact loss invariance and FD gradient match.",
    ),
    ExerciseSpec(
        id="E05-06",
        aliases=("E06-06",),
        tier=3,
        title_zh="弯曲 2D 共振峰流场上 Euler 对比中点法收敛阶与等 NFE 审计",
        title_en="Euler Versus Midpoint Order and Iso-NFE Audit on Curved 2D Formant Flow",
        equations=("Eq. 5-11", "Eq. 5-12"),
        epistemic="exact",
        fn=_run_e06_06,
        section="§5.2.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="在弯曲 4-元音 GMM 流场上验证 Euler O(h) 与中点法 O(h^2) 实测收敛阶及等 NFE 精度胜出。",
        try_it_en="Verify O(h) vs O(h^2) empirical order on the curved 4-vowel GMM flow and iso-NFE superiority.",
    ),
    ExerciseSpec(
        id="E05-07",
        aliases=("E06-07",),
        tier=3,
        title_zh="F5-TTS Sway Sampling (s = -1.0) 时间网格密度与低 NFE 收益",
        title_en="F5-TTS Sway Sampling (s = -1.0) Grid Density and Low-NFE Gain",
        equations=("Eq. 5-13", "Eq. 5-14"),
        epistemic="exact",
        fn=_run_e06_07,
        section="§5.2.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="调整时间扭曲系数 sway_coef（-1.0 至 1.0，默认 -1.0；0.0 退化为均匀网格），比较 N=8 早期步长密度与多峰积分误差降幅。",
        try_it_en="Sweep sway_coef (-1.0 to 1.0, default -1.0; 0.0 = uniform grid) to compare early step density and 8-step Euler error reduction.",
    ),
    ExerciseSpec(
        id="E05-08",
        aliases=("E06-08",),
        tier=3,
        title_zh="CFG 引导强度扫描与 MegaTTS 3 多条件解耦 CFG",
        title_en="CFG Guidance Sweep and MegaTTS 3 Multi-Condition CFG",
        equations=("Eq. 5-15", "Eq. 5-16"),
        epistemic="mechanistic_toy",
        fn=_run_e06_08,
        section="§5.2.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="配合试听 ch06_cfg_w1_under / w3_balanced / w8_overshoot.wav，体验过引导削波失真。",
        try_it_en="Listen to ch06_cfg_w1/w3/w8 WAVs alongside the radial overshoot & clipping sweep.",
    ),
    ExerciseSpec(
        id="E05-09",
        aliases=("E06-09",),
        tier=2,
        title_zh="MaskGCT 余弦迭代解蔽调度对比线性调度",
        title_en="MaskGCT Cosine Iterative Unmasking Schedule",
        equations=(),
        epistemic="exact",
        fn=_run_e06_09,
        section="§5.2.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="观察余弦调度如何在早期高不确定轮次少解蔽、在后期上下文充分时大批量并行解蔽。",
        try_it_en="Inspect how cosine scheduling unmasks cautiously early and accelerates in later rounds.",
    ),
    ExerciseSpec(
        id="E05-10",
        aliases=("E06-10",),
        tier=3,
        title_zh="前 TTS 文本卫生清洗器实战审计",
        title_en="End-to-End Pre-TTS Text Hygiene Sanitizer Audit",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e06_10,
        section="§5.3.2",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="喂入含 Markdown 表格、代码块、URL 与货币日期的 LLM 原始输出，审计符号 100% 清除率。",
        try_it_en="Audit 100% removal of non-speakable Markdown/code/URL glyphs from raw LLM output.",
    ),
    ExerciseSpec(
        id="E05-11",
        aliases=("E06-11",),
        tier=1,
        title_zh="解码期 forbidden_tokens 屏蔽与精确重归一化恒等式",
        title_en="Decoding-Time forbidden_tokens Masking and Exact Renormalization",
        equations=("Eq. 5-17",),
        epistemic="exact",
        fn=_run_e06_11,
        section="§5.3.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="验证将 Markdown 符号 logits 置 -inf 后，剩余合法 token 概率严格满足 P_raw/(1-P_forbid)。",
        try_it_en="Verify -inf masking satisfies P_masked(k) = P_raw(k) / (1 - P_forbid) to machine precision.",
    ),
    ExerciseSpec(
        id="E05-12",
        aliases=("E06-12",),
        tier=2,
        title_zh="中文多音字语境消歧与 g2pW 候选掩码加权 Softmax",
        title_en="Contextual Polyphone Disambiguation and g2pW Candidate-Masked Softmax",
        equations=("Eq. 5-18",),
        epistemic="exact",
        fn=_run_e06_12,
        section="§5.3.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="对比无约束分类头落入非法读音与 g2pW 候选掩码将非法读音概率严格归零的效果。",
        try_it_en="Compare unconstrained phoneme hallucination vs g2pW candidate masking zeroing invalid mass.",
    ),
    ExerciseSpec(
        id="E05-13",
        aliases=("E06-13",),
        tier=1,
        title_zh="混合内联拼音修补挽救未登录专有名词",
        title_en="Hybrid Inline Pinyin Inpainting for Unseen Proper Nouns",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e06_13,
        section="§5.3.3",
        kernel="ch06/core/tts_flow_g2p.py",
        try_it_zh="测试「重[chóng]轻科技与长[zhǎng]林工作室」的内联修补覆写且净文本保持原貌。",
        try_it_en="Verify inline Pinyin overrides correct OOV proper nouns while keeping clean text identical.",
    ),
    ExerciseSpec(
        id="E05-14",
        aliases=("E06-14",),
        tier=4,
        title_zh="NaturalSpeech 3 属性因子分解正交性探针",
        title_en="NaturalSpeech 3 Attribute Factorization Orthogonality Probe",
        equations=("Eq. 5-19",),
        epistemic="exact",
        fn=_run_e06_14,
        section="§5.4.1",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="对比解耦表征与强内容泄漏耦合基线的交叉相关 Frobenius 范数与岭回归可预测 R^2。",
        try_it_en="Compare cross-correlation Frobenius norm and linear ridge R^2 for disentangled vs coupled latents.",
    ),
    ExerciseSpec(
        id="E05-15",
        aliases=("E06-15",),
        tier=4,
        title_zh="多人播客话轮重叠与跨轮基频协同调度",
        title_en="Multi-Speaker Podcast Turn Overlap and Cross-Turn Pitch Entrainment",
        equations=("Eq. 5-20",),
        epistemic="mechanistic_toy",
        fn=_run_e06_15,
        section="§5.4.2",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="调整 f0_entrainment_alpha 与负 FTO 重叠时长，观察主轮/反馈语/打断三类话轮的韵律协同。",
        try_it_en="Sweep f0_entrainment_alpha and negative FTO overlaps across main, backchannel, and interruption turns.",
    ),
    ExerciseSpec(
        id="E05-16",
        aliases=("E06-16",),
        tier=4,
        title_zh="VoiceCraft 语音编辑双向 token 重排无损回环",
        title_en="VoiceCraft Bidirectional Token Rearrangement Lossless Round-Trip",
        equations=("Eq. 5-21",),
        epistemic="exact",
        fn=_run_e06_16,
        section="§5.4.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="将 2 帧编辑跨度移至尾端生成 3 帧新语音，验证因果解码器双向可见且未编辑段逐元素无损。",
        try_it_en="Replace a 2-frame span with 3 frames via tail rearrangement and confirm exact context preservation.",
    ),
    ExerciseSpec(
        id="E05-17",
        aliases=("E06-17",),
        tier=4,
        title_zh="无切分 GOP-SF 对比强制对齐 GOP 边界偏移鲁棒性",
        title_en="Segmentation-Free GOP-SF Versus Forced-Alignment Shift Robustness",
        equations=("Eq. 5-22", "Eq. 5-23", "Eq. 5-24"),
        epistemic="exact",
        fn=_run_e06_17,
        section="§5.4.4",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="观察陈旧对齐边界导致 GOP_FA 误判暴跌至 -1.5102，而无切分 GOP-SF 保持 -0.00994 稳健得分。",
        try_it_en="Observe stale forced-alignment boundaries collapsing GOP_FA to -1.5102 while GOP-SF stays at -0.00994.",
    ),
    ExerciseSpec(
        id="E05-18",
        aliases=("E06-18",),
        tier=4,
        title_zh="TTS 多目标奖励接口与单指标 reward hacking 反例（零 RL 推导）",
        title_en="Multi-Objective TTS Reward Interface and Single-Metric Reward Hacking",
        equations=(),
        epistemic="stylized_model",
        fn=_run_e06_18,
        section="§5.5.3",
        kernel="ch06/core/tts_align_prosody.py",
        try_it_zh="比较 WER 权重 0.90 下刷分样本的虚高总分 (0.95) 与其音色/时长短板 (0.35) 之间的巨大缺口。",
        try_it_en="Compare inflated WER-heavy score (0.95) against collapsed timbre/duration floor (0.35).",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 6 CLI runner."""
    return ChapterCLI(
        chapter_id="ch06",
        title_zh="第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声",
        title_en="Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E06-01..E06-18 deterministically on CPU (< 0.5 s total)."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
