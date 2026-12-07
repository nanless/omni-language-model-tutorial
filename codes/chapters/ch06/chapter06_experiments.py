"""Chapter 6 runnable zero-GPU experiments E06-01 through E06-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch06.chapter06_experiments
"""
from __future__ import annotations

import math
import time
import numpy as np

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


def _make_peaked_row(vocab: int, top_idx: int, top_prob: float) -> np.ndarray:
    row = np.full(vocab, (1.0 - top_prob) / (vocab - 1), dtype=np.float64)
    row[top_idx] = top_prob
    return row


def run_all_experiments() -> dict[str, dict]:
    """Run E06-01..E06-18 deterministically on CPU (< 0.5 s total)."""
    out: dict[str, dict] = {}
    rng = np.random.default_rng(202606)

    # ------------------------------------------------------------------
    # E06-01: AR TTS Entropy Collapse (Repetition Loop), Spike & Rep-Aware Sampling
    # ------------------------------------------------------------------
    vocab = 16
    probs_seq = np.zeros((12, vocab), dtype=np.float64)
    tokens_seq = [1, 2, 3, 4, 9, 5, 6, 5, 6, 5, 6, 5]
    for t in range(4):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], 0.72)  # healthy
    probs_seq[4] = _make_peaked_row(vocab, tokens_seq[4], 0.14)  # entropy spike (alignment slip)
    for t in range(5, 12):
        probs_seq[t] = _make_peaked_row(vocab, tokens_seq[t], 0.96)  # low-entropy loop lock-in

    det = ar_tts_entropy_and_loop_detector(probs_seq, tokens_seq, ngram_n=2, ngram_window=8)
    raw_logits = np.array([1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0], dtype=np.float64)
    rep_fix = repetition_aware_sampling_logits(
        raw_logits, recent_tokens=[3, 1, 1], penalty_strength=1.5, max_consecutive_same=2
    )
    out["E06-01"] = {
        "max_entropy_nats": round(det["max_entropy_nats"], 4),
        "healthy_step0_h": round(float(det["entropies_nats"][0]), 4),
        "spike_step4_h": round(float(det["entropies_nats"][4]), 4),
        "loop_step8_h": round(float(det["entropies_nats"][8]), 4),
        "spike_steps": det["entropy_spike_steps"],
        "loop_steps": det["high_confidence_loop_steps"],
        "rep_tok1_prob_before": round(float(rep_fix["probs_before"][1]), 4),
        "rep_tok1_prob_after": round(float(rep_fix["probs_after"][1]), 6),
        "hard_masked_token": rep_fix["hard_masked_token"],
    }

    # ------------------------------------------------------------------
    # E06-02: Cross-Attention Monotonicity, Word-Skip & Stutter Probe
    # ------------------------------------------------------------------
    t_a, l_txt = 12, 6
    a_good = np.zeros((t_a, l_txt), dtype=np.float64)
    for t in range(t_a):
        center = t * (l_txt - 1) / (t_a - 1)
        a_good[t] = np.exp(-0.5 * ((np.arange(l_txt) - center) / 0.45) ** 2)
    a_good /= a_good.sum(axis=1, keepdims=True)

    # Skipping word index 2 and 3 entirely (jumps from token 1 -> token 4)
    a_skip = a_good.copy()
    skip_centers = [0.0, 0.4, 0.8, 1.0, 1.2, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.0]
    for t, c in enumerate(skip_centers):
        a_skip[t] = np.exp(-0.5 * ((np.arange(l_txt) - c) / 0.30) ** 2)
    a_skip /= a_skip.sum(axis=1, keepdims=True)

    # Stutter/stall around token 2 for 6 consecutive frames
    a_stall = a_good.copy()
    stall_centers = [0.0, 0.8, 1.8, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.2, 4.2, 5.0]
    for t, c in enumerate(stall_centers):
        a_stall[t] = np.exp(-0.5 * ((np.arange(l_txt) - c) / 0.30) ** 2)
    a_stall /= a_stall.sum(axis=1, keepdims=True)

    p_good = attention_monotonicity_and_skip_probe(a_good)
    p_skip = attention_monotonicity_and_skip_probe(a_skip)
    p_stall = attention_monotonicity_and_skip_probe(a_stall)
    out["E06-02"] = {
        "good_diag_focus": round(p_good["diagonal_focus_score"], 4),
        "good_skipped": p_good["skipped_text_indices"],
        "skip_skipped": p_skip["skipped_text_indices"],
        "skip_jump_steps": p_skip["jump_steps"],
        "stall_steps": p_stall["stall_steps"],
        "stall_diag_focus": round(p_stall["diagonal_focus_score"], 4),
    }

    # ------------------------------------------------------------------
    # E06-03: Zero-Shot Speaker-Prompt Concatenation vs. Global Speaker Prefix
    # ------------------------------------------------------------------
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
    out["E06-03"] = {
        "hz75_concat_steps": b_75hz["concat_total_steps"],
        "hz75_prompt_ratio": round(b_75hz["concat_prompt_ratio"], 4),
        "hz25_concat_steps": b_25hz["concat_total_steps"],
        "hz12_concat_steps": b_12hz["concat_total_steps"],
        "hz12_global_steps": b_12hz["global_total_steps"],
        "hz12_quad_savings": round(b_12hz["quadratic_attn_savings"], 4),
        "hz75_to_hz12_step_ratio": round(b_75hz["concat_total_steps"] / b_12hz["concat_total_steps"], 3),
    }

    # ------------------------------------------------------------------
    # E06-04: Streaming TTS First-Packet TTFA Waterfall Comparison
    # ------------------------------------------------------------------
    # Qwen3-TTS-12Hz: 12.5 Hz, 1st packet = 1 frame, 0 lookahead, causal ConvNet (~97 ms)
    qwen3 = streaming_tts_ttfa_ms(
        codec_hz=12.5, first_chunk_frames=1, lookahead_frames=0,
        text_wait_tokens=1, text_stream_tps=40.0, lm_ms_per_frame=48.0,
        acoustic_decode_ms=24.0, ola_ms=0.0,
    )
    # FireRedTTS-2: 12.5 Hz dual-transformer (~140 ms)
    firered = streaming_tts_ttfa_ms(
        codec_hz=12.5, first_chunk_frames=2, lookahead_frames=0,
        text_wait_tokens=2, text_stream_tps=40.0, lm_ms_per_frame=30.0,
        acoustic_decode_ms=22.0, ola_ms=8.0,
    )
    # CosyVoice 2/3: 25 Hz semantic LM + chunk-aware causal OT-CFM (~150 ms)
    cosy2 = streaming_tts_ttfa_ms(
        codec_hz=25.0, first_chunk_frames=5, lookahead_frames=3,
        text_wait_tokens=2, text_stream_tps=40.0, lm_ms_per_frame=7.5,
        acoustic_decode_ms=30.0, ola_ms=10.0,
    )
    # Offline NAR OT-CFM (e.g. F5-TTS full 4 s sentence: waits for 24 text tokens + DiT ODE)
    offline_nar = streaming_tts_ttfa_ms(
        codec_hz=25.0, first_chunk_frames=100, lookahead_frames=0,
        text_wait_tokens=24, text_stream_tps=30.0, lm_ms_per_frame=0.0,
        acoustic_decode_ms=260.0, ola_ms=0.0, offline_utterance_s=4.0,
    )
    out["E06-04"] = {
        "qwen3_12hz_ttfa_ms": round(qwen3["ttfa_ms"], 2),
        "firered2_ttfa_ms": round(firered["ttfa_ms"], 2),
        "cosyvoice2_ttfa_ms": round(cosy2["ttfa_ms"], 2),
        "offline_nar_ttfa_ms": round(offline_nar["ttfa_ms"], 2),
        "speedup_qwen3_vs_offline": round(offline_nar["ttfa_ms"] / qwen3["ttfa_ms"], 2),
    }

    # ------------------------------------------------------------------
    # E06-05: OT-CFM Linear Conditional Path & Masked Infilling Loss + Finite-Diff
    # ------------------------------------------------------------------
    x0_m = np.array([[0.5, -0.5], [-0.4, 0.8], [0.2, -0.6], [-0.3, 0.4]], dtype=np.float64)
    x1_m = np.array([[1.2, 0.6], [0.9, -0.3], [1.4, 0.8], [-0.8, 1.1]], dtype=np.float64)
    v_pred_m = np.array([[9.9, -9.9], [8.8, 7.7], [1.0, 1.2], [-0.6, 0.8]], dtype=np.float64)
    mask_m = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)  # first 2 frames = prompt
    psi_half, u_exact = ot_cfm_conditional_path(x0_m, x1_m, tau=0.5, sigma_min=1e-4)
    mloss = ot_cfm_masked_loss(v_pred_m, x0_m, x1_m, mask_m, sigma_min=1e-4)
    # Perturb prompt prediction wildly -> loss must remain invariant!
    v_pred_prompt_changed = v_pred_m.copy()
    v_pred_prompt_changed[:2] = -100.0
    mloss_check = ot_cfm_masked_loss(v_pred_prompt_changed, x0_m, x1_m, mask_m, sigma_min=1e-4)
    # Finite-difference check on active entry (2, 0)
    eps_fd = 1e-6
    vp_p = v_pred_m.copy(); vp_p[2, 0] += eps_fd
    vp_n = v_pred_m.copy(); vp_n[2, 0] -= eps_fd
    fd_grad = (
        ot_cfm_masked_loss(vp_p, x0_m, x1_m, mask_m, sigma_min=1e-4)["loss"]
        - ot_cfm_masked_loss(vp_n, x0_m, x1_m, mask_m, sigma_min=1e-4)["loss"]
    ) / (2.0 * eps_fd)
    out["E06-05"] = {
        "psi_frame2_half": [round(float(v), 5) for v in psi_half[2]],
        "u_frame2_exact": [round(float(v), 5) for v in u_exact[2]],
        "masked_loss": round(mloss["loss"], 6),
        "prompt_invariance_diff": abs(mloss["loss"] - mloss_check["loss"]),
        "grad_fd_err": abs(float(mloss["grad_v_pred"][2, 0]) - fd_grad),
    }

    # ------------------------------------------------------------------
    # E06-06: Curved 2D Formant GMM OT-CFM — Euler vs. Midpoint Order & NFE
    # ------------------------------------------------------------------
    vowel_means = np.array([[1.2, -0.8], [-1.1, 1.2], [-0.9, -1.0], [0.8, 0.9]], dtype=np.float64)
    x0_grid = np.array(
        [[0.25, -0.15], [-0.30, 0.22], [0.18, 0.35], [-0.20, -0.28], [0.42, 0.08], [-0.12, 0.44]],
        dtype=np.float64,
    )
    vel_gmm = lambda x, tau: marginal_gmm_ot_velocity(x, tau, vowel_means, target_std=0.45)
    ref_grid = np.linspace(0.0, 1.0, 1025)
    x_ref = integrate_ode_trajectory(vel_gmm, x0_grid, ref_grid, method="midpoint")["endpoint"]

    euler_errs = {}
    mid_errs = {}
    for n_st in (4, 8, 16, 32):
        g_unif = np.linspace(0.0, 1.0, n_st + 1)
        e_res = integrate_ode_trajectory(vel_gmm, x0_grid, g_unif, method="euler")
        m_res = integrate_ode_trajectory(vel_gmm, x0_grid, g_unif, method="midpoint")
        euler_errs[n_st] = float(np.sqrt(np.mean(np.sum((e_res["endpoint"] - x_ref) ** 2, axis=-1))))
        mid_errs[n_st] = float(np.sqrt(np.mean(np.sum((m_res["endpoint"] - x_ref) ** 2, axis=-1))))

    euler_order = math.log2(euler_errs[16] / euler_errs[32])
    mid_order = math.log2(mid_errs[16] / mid_errs[32])
    out["E06-06"] = {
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

    # ------------------------------------------------------------------
    # E06-07: F5-TTS Sway Sampling (s = -1.0) vs. Uniform Grid at Low NFE
    # ------------------------------------------------------------------
    grid_u8 = sway_sampling_grid(8, sway_coef=0.0)
    grid_s8 = sway_sampling_grid(8, sway_coef=-1.0)
    early_frac_u8 = float(np.mean(grid_u8[1:-1] < 0.30))
    early_frac_s8 = float(np.mean(grid_s8[1:-1] < 0.30))

    # Well-separated multi-phoneme acoustic modes: coarse bifurcation occurs early (tau ~ 0.05..0.35)
    wide_modes = np.array([[3.2, -2.4], [-3.0, 2.8], [-2.6, -2.8], [2.8, 2.6]], dtype=np.float64)
    vel_wide = lambda x, tau: marginal_gmm_ot_velocity(x, tau, wide_modes, target_std=0.45)
    x0_batch = rng.normal(0.0, 0.85, size=(32, 2))
    ref_batch = integrate_ode_trajectory(vel_wide, x0_batch, np.linspace(0.0, 1.0, 513), method="midpoint")["endpoint"]
    u8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_u8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    s8_err = float(
        np.mean(np.linalg.norm(integrate_ode_trajectory(vel_wide, x0_batch, grid_s8, method="euler")["endpoint"] - ref_batch, axis=-1))
    )
    out["E06-07"] = {
        "uniform_step1_tau": round(float(grid_u8[1]), 5),
        "sway_step1_tau": round(float(grid_s8[1]), 5),
        "early_points_frac_uniform": round(early_frac_u8, 4),
        "early_points_frac_sway": round(early_frac_s8, 4),
        "mean_err_uniform_n8": round(u8_err, 5),
        "mean_err_sway_n8": round(s8_err, 5),
        "sway_err_reduction_pct": round((1.0 - s8_err / u8_err) * 100.0, 2),
    }

    # ------------------------------------------------------------------
    # E06-08: CFG Overshoot Sweep (w_cfg = 0, 1, 2, 3, 5, 8) + Multi-Condition CFG
    # ------------------------------------------------------------------
    tgt_vowel = np.array([1.2, -0.8], dtype=np.float64)
    x0_cfg = np.array([-0.25, 0.20], dtype=np.float64)
    sweep = cfg_overshoot_probe(
        x0_cfg, tgt_vowel, vowel_means, w_values=(0.0, 1.0, 2.0, 3.0, 5.0, 8.0),
        n_steps=16, target_std=0.22, cond_blur=0.40, clip_radius=1.65, method="midpoint",
    )
    by_w = {int(item["w_cfg"]): item for item in sweep}
    mc_v = multi_condition_cfg_velocity(
        np.array([0.2, -0.1]), np.array([1.0, -0.4]), np.array([1.3, -0.9]),
        w_txt=2.0, w_spk=3.0,
    )
    out["E06-08"] = {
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

    # ------------------------------------------------------------------
    # E06-09: MaskGCT Conceptual Iterative Cosine Unmasking (Preview -> Ch 15)
    # ------------------------------------------------------------------
    mg_cos = maskgct_iterative_unmask_schedule(seq_len=100, n_rounds=8, schedule="cosine")
    mg_lin = maskgct_iterative_unmask_schedule(seq_len=100, n_rounds=8, schedule="linear")
    out["E06-09"] = {
        "cosine_masked_counts": mg_cos["masked_counts"],
        "cosine_unmasked_per_round": mg_cos["unmasked_per_round"],
        "linear_unmasked_per_round": mg_lin["unmasked_per_round"],
        "cosine_first2_unmasked": sum(mg_cos["unmasked_per_round"][:2]),
        "cosine_last2_unmasked": sum(mg_cos["unmasked_per_round"][-2:]),
    }

    # ------------------------------------------------------------------
    # E06-10: Pre-TTS Text Hygiene Sanitizer on Raw LLM Markdown/URL/NSW Output
    # ------------------------------------------------------------------
    raw_llm = (
        "## 报价汇总\n"
        "- 截至 2026-12-07，**Qwen3-TTS** v2.5 降价 `15.5%`，单价 $1,250.50（折合 ¥98.5/千字）。\n"
        "| 指标 | 数值 |\n|---|---|\n| 首包延迟 | 97 ms |\n"
        "详情见 https://example.com/docs/tts。\n"
        "```python\nprint('hello')\n```\n"
    )
    san = sanitize_pre_tts_text(raw_llm, lang="zh")
    out["E06-10"] = {
        "raw_non_speakable_glyphs": san["raw_non_speakable_glyphs"],
        "residual_non_speakable_glyphs": san["residual_non_speakable_glyphs"],
        "glyph_reduction_ratio": round(san["glyph_reduction_ratio"], 4),
        "counts": san["counts"],
        "spoken_preview": san["spoken_text"][:54],
    }

    # ------------------------------------------------------------------
    # E06-11: Decoding-Time forbidden_tokens Logits Masking Exact Renormalization
    # ------------------------------------------------------------------
    # Vocab: 0:'你好', 1:'世界', 2:'**', 3:'#', 4:'```', 5:'|'
    tok_logits = np.array([2.4, 1.8, 3.1, 1.5, 0.9, 1.2], dtype=np.float64)
    forbid_res = apply_forbidden_tokens_mask(tok_logits, forbidden_ids=[2, 3, 4, 5], temperature=1.0)
    out["E06-11"] = {
        "forbidden_mass_before": round(forbid_res["forbidden_mass_before"], 5),
        "forbidden_mass_after": float(forbid_res["forbidden_mass_after"]),
        "allowed_tok0_before": round(float(forbid_res["probs_raw"][0]), 5),
        "allowed_tok0_after": round(float(forbid_res["probs_masked"][0]), 5),
        "renorm_identity_err": float(forbid_res["renorm_identity_err"]),
    }

    # ------------------------------------------------------------------
    # E06-12: Mandarin Polyphone Disambiguation & g2pW Candidate Weighted Softmax
    # ------------------------------------------------------------------
    poly_sent = "银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐。"
    poly_res = disambiguate_mandarin_polyphones(poly_sent)
    poly_pairs = [(r["char"], r["pinyin"]) for r in poly_res["resolved"]]

    # g2pW candidate mask: 6 global phonemes, only indices {1:'xíng', 2:'háng'} valid for '行'
    # Unconstrained head erroneously peaks at index 4 (an impossible reading for '行')
    g2pw_logits = np.array([-0.5, 1.4, 2.2, 0.3, 3.6, -1.0], dtype=np.float64)
    g2pw_mask = np.array([False, True, True, False, False, False])
    g2pw_out = g2pw_candidate_weighted_softmax(g2pw_logits, g2pw_mask, prior_weights=np.ones(6))
    out["E06-12"] = {
        "n_polyphones": poly_res["n_polyphones"],
        "resolved_pairs": poly_pairs,
        "unconstrained_pred": g2pw_out["pred_unconstrained"],
        "g2pw_pred": g2pw_out["pred_g2pw"],
        "invalid_mass_unconstrained": round(g2pw_out["invalid_mass_unconstrained"], 4),
        "invalid_mass_g2pw": float(g2pw_out["invalid_mass_g2pw"]),
    }

    # ------------------------------------------------------------------
    # E06-13: Hybrid Inline Pinyin Inpainting Override on OOV Proper Nouns
    # ------------------------------------------------------------------
    oov_raw = "欢迎来到重轻科技与长林工作室。"
    oov_fixed = "欢迎来到重[chóng]轻科技与长[zhǎng]林工作室。"
    r_oov_raw = disambiguate_mandarin_polyphones(oov_raw)
    r_oov_fix = disambiguate_mandarin_polyphones(oov_fixed)
    out["E06-13"] = {
        "clean_text_preserved": r_oov_fix["clean_text"] == oov_raw,
        "raw_readings": [(r["char"], r["pinyin"], r["source"]) for r in r_oov_raw["resolved"]],
        "override_readings": [(r["char"], r["pinyin"], r["source"]) for r in r_oov_fix["resolved"]],
        "n_overrides": r_oov_fix["n_overrides"],
    }

    # ------------------------------------------------------------------
    # E06-14: NaturalSpeech 3 Factorized Attribute Orthogonality (Coupled vs Disentangled)
    # ------------------------------------------------------------------
    n_s = 128
    z_c = rng.standard_normal((n_s, 6))
    z_p_ind = rng.standard_normal((n_s, 4))
    z_t_ind = rng.standard_normal((n_s, 4))
    # Coupled baseline: timbre & prosody leak strongly from content
    z_p_ent = 0.75 * z_c[:, :4] + 0.25 * z_p_ind
    z_t_ent = 0.80 * z_c[:, 2:6] + 0.20 * z_t_ind

    orth_good = factorized_attribute_orthogonality(z_c, z_p_ind, z_t_ind)
    orth_bad = factorized_attribute_orthogonality(z_c, z_p_ent, z_t_ent)
    out["E06-14"] = {
        "disentangled_mean_frob": round(orth_good["mean_cross_frob"], 4),
        "disentangled_mean_r2": round(orth_good["mean_linear_r2"], 4),
        "coupled_mean_frob": round(orth_bad["mean_cross_frob"], 4),
        "coupled_mean_r2": round(orth_bad["mean_linear_r2"], 4),
        "r2_reduction_ratio": round(1.0 - orth_good["mean_linear_r2"] / orth_bad["mean_linear_r2"], 4),
    }

    # ------------------------------------------------------------------
    # E06-15: Multi-Speaker Podcast Turn-Overlap & Cross-Turn f0 Entrainment
    # ------------------------------------------------------------------
    turns = [
        {"speaker_id": "S1", "n_words": 8, "role": "main", "base_f0_hz": 135.0, "rate_scale": 1.0},
        # Short backchannel overlapping strictly inside S1's turn (-700 ms FTO, ~571 ms dur)
        {"speaker_id": "S2", "n_words": 2, "role": "backchannel", "base_f0_hz": 215.0, "rate_scale": 1.25, "fto_override_ms": -700.0},
        {"speaker_id": "S2", "n_words": 7, "role": "main", "base_f0_hz": 215.0, "rate_scale": 1.05},
        {"speaker_id": "S1", "n_words": 6, "role": "interruption", "base_f0_hz": 135.0, "rate_scale": 1.10},
    ]
    pod = podcast_dialogue_turn_scheduler(
        turns, base_rate_wps=2.8, default_gap_ms=220.0,
        backchannel_overlap_ms=180.0, interruption_overlap_ms=260.0,
        f0_entrainment_alpha=0.25,
    )
    out["E06-15"] = {
        "total_duration_ms": round(pod["total_duration_ms"], 1),
        "total_overlap_ms": round(pod["total_overlap_ms"], 1),
        "overlap_ratio": round(pod["overlap_ratio"], 4),
        "n_overlaps": pod["n_overlaps"],
        "s2_turn2_eff_f0_hz": pod["schedule"][2]["effective_f0_hz"],
        "s1_turn3_eff_f0_hz": pod["schedule"][3]["effective_f0_hz"],
    }

    # ------------------------------------------------------------------
    # E06-16: VoiceCraft Bidirectional Token Rearrangement for Speech Editing
    # ------------------------------------------------------------------
    orig_grid = np.arange(10 * 4, dtype=int).reshape(10, 4)
    new_span = np.full((3, 4), 777, dtype=int)  # replace 2-frame span [3:5) with 3-frame span
    vc = voicecraft_token_rearrangement(orig_grid, edit_start=3, edit_end=5, replacement_tokens=new_span)
    out["E06-16"] = {
        "orig_len": int(orig_grid.shape[0]),
        "rearranged_len": int(vc["rearranged"].shape[0]),
        "prefix_len": vc["prefix_len"],
        "reconstructed_len": int(vc["reconstructed"].shape[0]),
        "bidirectional_visible": vc["bidirectional_context_visible"],
        "unedited_preserved_exact": vc["unedited_preserved_exact"],
    }

    # ------------------------------------------------------------------
    # E06-17: [★★] Segmentation-Free CTC-GOP (GOP-SF) vs. Forced-Alignment GOP
    # ------------------------------------------------------------------
    # Vocabulary: 0=blank, 1=/k/, 2=/ae/, 3=/t/, 4=/e/
    # Canonical word: /k/ /ae/ /t/ = [1, 2, 3], T = 6 frames
    def _lp_from_rows(rows: list[list[float]]) -> np.ndarray:
        arr = np.asarray(rows, dtype=np.float64)
        arr = arr / np.sum(arr, axis=1, keepdims=True)
        return np.log(np.maximum(arr, 1e-12))

    # Case A: Clean aligned pronunciation: frames [0,1]=/k/, [2,3]=/ae/, [4,5]=/t/
    lp_clean = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.08, 0.02, 0.86, 0.02, 0.02],
        [0.10, 0.02, 0.84, 0.02, 0.02],
        [0.08, 0.02, 0.02, 0.86, 0.02],
        [0.12, 0.02, 0.02, 0.82, 0.02],
    ])
    # Case B: Mispronounced vowel (/ae/ -> /e/ = id 4) on frames [2,3]
    lp_mis = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.08, 0.02, 0.03, 0.02, 0.85],
        [0.10, 0.02, 0.03, 0.02, 0.83],
        [0.08, 0.02, 0.02, 0.86, 0.02],
        [0.12, 0.02, 0.02, 0.82, 0.02],
    ])
    # Case C: Boundary-shifted canonical pronunciation (/ae/ shifted right to frames [3,4], /t/ on [5])
    # Evaluated with STALE forced alignment [(1,0,2), (2,2,4), (3,4,6)]
    lp_shift = _lp_from_rows([
        [0.08, 0.86, 0.02, 0.02, 0.02],
        [0.10, 0.84, 0.02, 0.02, 0.02],
        [0.10, 0.82, 0.04, 0.02, 0.02],  # prolonged /k/ intrudes into stale /ae/ window!
        [0.08, 0.02, 0.86, 0.02, 0.02],
        [0.08, 0.02, 0.86, 0.02, 0.02],  # /ae/ spills into stale /t/ window!
        [0.10, 0.02, 0.02, 0.84, 0.02],
    ])
    stale_align = [(1, 0, 2), (2, 2, 4), (3, 4, 6)]
    sf_clean = ctc_gop_segmentation_free(lp_clean, [1, 2, 3], blank=0)
    sf_mis = ctc_gop_segmentation_free(lp_mis, [1, 2, 3], blank=0)
    sf_shift = ctc_gop_segmentation_free(lp_shift, [1, 2, 3], blank=0)
    fa_clean = classical_forced_alignment_gop(lp_clean, stale_align, exclude_blank=True, blank=0)
    fa_shift = classical_forced_alignment_gop(lp_shift, stale_align, exclude_blank=True, blank=0)
    out["E06-17"] = {
        "frame_posterior_err": sf_clean["max_frame_posterior_err"],
        "sf_clean_vowel": round(sf_clean["per_phoneme"][1]["gop_sf"], 5),
        "sf_mis_vowel": round(sf_mis["per_phoneme"][1]["gop_sf"], 4),
        "sf_mis_detected_phoneme": sf_mis["per_phoneme"][1]["best_phoneme"],
        "fa_clean_vowel": round(fa_clean[1]["gop_fa"], 5),
        "fa_shift_vowel": round(fa_shift[1]["gop_fa"], 4),
        "sf_shift_vowel": round(sf_shift["per_phoneme"][1]["gop_sf"], 5),
    }

    # ------------------------------------------------------------------
    # E06-18: TTS Multi-Objective Reward Signal Interface & Reward-Hacking Probe
    # ------------------------------------------------------------------
    r_balanced = tts_reward_signal_bundle(asr_wer=0.015, sim_o=0.78, duration_ratio=1.03, loop_count=0)
    # Reward hacking: robotic ultra-clear voice (WER=0.005) but timbre collapsed (SIM-o=0.35) & stretched
    r_hacked = tts_reward_signal_bundle(asr_wer=0.005, sim_o=0.35, duration_ratio=1.65, loop_count=0)
    r_hacked_wer_only = tts_reward_signal_bundle(
        asr_wer=0.005, sim_o=0.35, duration_ratio=1.65, loop_count=0,
        weights=(0.90, 0.04, 0.03, 0.03),
    )
    r_loop = tts_reward_signal_bundle(asr_wer=0.22, sim_o=0.76, duration_ratio=1.40, loop_count=3)
    out["E06-18"] = {
        "balanced_composite": round(r_balanced["composite_reward"], 4),
        "hacked_balanced_w": round(r_hacked["composite_reward"], 4),
        "hacked_wer_heavy_w": round(r_hacked_wer_only["composite_reward"], 4),
        "hacked_min_component": round(r_hacked_wer_only["min_component"], 4),
        "hacked_gap": round(r_hacked_wer_only["reward_hacking_gap"], 4),
        "loop_composite": round(r_loop["composite_reward"], 4),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"=== Chapter 6 Zero-GPU Experiments (E06-01 .. E06-18, {elapsed:.4f} s) ===")
    for key, val in results.items():
        print(f"[{key}] {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
