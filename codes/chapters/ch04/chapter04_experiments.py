"""Chapter 4 runnable zero-GPU experiments E04-01 through E04-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch04.core.attention_kv_cache import (
    TransformerKVSpec,
    compare_deltanet_vs_additive_overwrite,
    dual_system_kv_budget,
    gated_deltanet_step,
    moe_param_and_flops_budget,
    sparse_topk_moe_forward,
    subsystem_kv_bytes,
    thinker_talker_bridge_fusion,
)
from codes.chapters.ch04.core.delay_pattern import (
    compare_ar_patterns,
    dual_codebook_interleave_stats,
    evaluate_two_codebook_factorization_gap,
    fixed_ratio_interleave,
    generalized_delay_schedule,
    make_delay_offsets,
    patch_encoder_group,
    rq_transformer_step_logprob,
    unified_vs_parallel_softmax_competition,
    verify_intraframe_causality,
)
from codes.chapters.ch04.core.rope_tmrope import (
    compare_aria_vs_fixed_interleave,
    rope_1d_vector,
    schedule_2s_av_blocks,
    tmrope_3d_rotate,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E04-01..E04-18 deterministically on CPU and return verified summaries."""
    out: dict[str, dict] = {}

    # E04-01: Step counts, attention pairs, and first-frame lag across 4 AR patterns
    # 8-second audio at 12.5 Hz (T=100 frames), Q=8 codebooks
    pats = compare_ar_patterns(n_frames=100, n_codebooks=8, frame_rate_hz=12.5, acoustic_delay=1, patch_size=4)
    out["E04-01"] = {
        "flatten_steps": pats["flatten"]["global_steps"],
        "parallel_steps": pats["parallel"]["global_steps"],
        "delay_steps": pats["delay"]["global_steps"],
        "rq_global_steps": pats["rq_transformer"]["global_steps"],
        "delay_attn_ratio_vs_flatten": round(float(pats["delay"]["attn_ratio_vs_flatten"]), 6),
        "delay_first_frame_ms": round(float(pats["delay"]["first_complete_frame_lag_ms"]), 1),
        "rq_first_frame_ms": round(float(pats["rq_transformer"]["first_complete_frame_lag_ms"]), 1),
    }

    # E04-02: Generalized Delay Pattern Delta_q causality & latency (MusicGen vs Moshi tau=1/2)
    d_musicgen = make_delay_offsets(8, mode="delay")
    d_moshi_t1 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=1)
    d_moshi_t2 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=2)
    c_mg = verify_intraframe_causality(d_musicgen)
    c_m1 = verify_intraframe_causality(d_moshi_t1)
    grid_mg = generalized_delay_schedule(n_frames=4, delays=d_musicgen[:4])
    out["E04-02"] = {
        "musicgen_q8_all_causal": c_mg["strictly_causal_all_pairs"],
        "musicgen_q8_lag_ms": (int(c_mg["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau1_covered_pairs": c_m1["covered_intraframe_pairs"],
        "moshi_tau1_lag_ms": (int(c_m1["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau2_lag_ms": (int(np.max(d_moshi_t2)) + 1) * 80.0,
        "toy_grid_shape": list(grid_mg.shape),
        "toy_grid_step3": grid_mg[3].tolist(),
    }

    # E04-03: Parallel independence bias vs Delay exact RVQ coupling (2-codebook toy distribution)
    # Strongly coupled RVQ: c2 tracks c1 with 0.90 probability -> irreducible KL = I(c1; c2)
    joint_p = np.array([[0.45, 0.05], [0.05, 0.45]], dtype=np.float64)
    gap = evaluate_two_codebook_factorization_gap(joint_p)
    out["E04-03"] = {
        "h_joint_nats": round(gap["h_joint_nats"], 6),
        "ce_parallel_nats": round(gap["ce_parallel_nats"], 6),
        "irreducible_kl_bits": round(gap["irreducible_kl_bits"], 6),
        "ppl_exact": round(gap["ppl_exact"], 4),
        "ppl_parallel": round(gap["ppl_parallel"], 4),
        "ppl_inflation_ratio": round(gap["ppl_inflation_ratio"], 4),
    }

    # E04-04: RQ-Transformer Temporal + Depth Inner Monologue step & depthwise param footprint
    rng = np.random.default_rng(404)
    d_temp, d_dep, v_txt, v_aud, q_dep = 8, 4, 6, 4, 4
    h_t = rng.standard_normal(d_temp)
    w_txt = rng.standard_normal((v_txt, d_temp)) * 0.4
    e_dep_txt = rng.standard_normal((v_txt, d_dep)) * 0.4
    w_dep_proj = rng.standard_normal((q_dep, d_dep, d_temp)) * 0.3
    w_aud = rng.standard_normal((q_dep, v_aud, d_dep)) * 0.4
    e_dep_aud = rng.standard_normal((q_dep, v_aud, d_dep)) * 0.3
    rq_res = rq_transformer_step_logprob(
        h_t, w_txt, e_dep_txt, w_dep_proj, w_aud, e_dep_aud,
        target_text_id=2, target_audio_codes=[1, 0, 3, 2],
    )
    # Exact sum check: sum of conditional log-probs equals joint log-prob
    sum_err = abs((rq_res["text_logprob"] + sum(rq_res["audio_codebook_logprobs"])) - rq_res["joint_frame_logprob"])
    # Moshi Depth Transformer weight-bytes comparison: shared 6L (d=1024) vs K=8 depthwise specialized
    # Approx 12 * d^2 params per layer (4*d^2 attn + 8*d^2 SwiGLU/FFN)
    one_step_dep_params = 6 * 12 * (1024 ** 2)
    out["E04-04"] = {
        "joint_frame_logprob": round(float(rq_res["joint_frame_logprob"]), 6),
        "factorization_sum_err": sum_err,
        "dep_shared_params_m": round(one_step_dep_params / 1e6, 2),
        "dep_8way_depthwise_params_m": round((8 * one_step_dep_params) / 1e6, 2),
    }

    # E04-05: MiMo-Audio Patch Encoder P=4 grouping (25 Hz x 8 RVQ = 200 tok/s -> 6.25 Hz)
    t_mimo, q_mimo, p_mimo = 200, 8, 4  # 8.0 seconds at 25 Hz
    rng_m = np.random.default_rng(405)
    codes_mimo = rng_m.integers(0, 16, size=(t_mimo, q_mimo))
    emb_mimo = rng_m.standard_normal((q_mimo, 16, 12)) * 0.2
    w_up_mimo = rng_m.standard_normal((24, 12)) * 0.2
    patch_res = patch_encoder_group(codes_mimo, emb_mimo, w_up_mimo, patch_size=p_mimo)
    out["E04-05"] = {
        "input_rate_tok_per_s": 25 * q_mimo,
        "patch_llm_rate_hz": 25.0 / p_mimo,
        "patch_duration_ms": 1000.0 * p_mimo / 25.0,
        "n_patches_for_8s": patch_res["n_patches"],
        "codes_per_patch": patch_res["codes_per_patch"],
        "frame_attn_reduction_x": patch_res["frame_level_attn_reduction"],
        "flatten_attn_reduction_x": patch_res["flatten_level_attn_reduction"],
        "output_shape": list(patch_res["patches_llm"].shape),
    }

    # E04-06: GLM-4-Voice 13:26 interleaving at 12.5 Hz single-codebook (V=16384 -> 175 bps)
    glm_seq = fixed_ratio_interleave(n_text_tokens=26, n_speech_tokens=52, text_chunk=13, speech_chunk=26)
    glm_bits = math.log2(16384)
    glm_bps = 12.5 * glm_bits
    first_10_speech_idx = [idx for idx, (kind, _) in enumerate(glm_seq) if kind == "speech"][9]
    out["E04-06"] = {
        "bits_per_token": int(glm_bits),
        "bitrate_bps": round(glm_bps, 2),
        "total_interleaved_len": len(glm_seq),
        "first_10_speech_stream_pos": first_10_speech_idx + 1,  # 13 text + 10 speech = 23rd token
        "start_buffer_10tok_audio_ms": round(10.0 / 12.5 * 1000.0, 1),
    }

    # E04-07: Step-Audio 2:3 dual-codebook interleaving (16.7 Hz V=1024 + 25 Hz V=4096)
    # Exact harmonic frequency 50/3 Hz = 16.6667 Hz gives exact 0.12 s period with 25 Hz
    step_exact = dual_codebook_interleave_stats(
        sem_rate_hz=50.0 / 3.0, sem_vocab=1024, ac_rate_hz=25.0, ac_vocab=4096, sem_chunk=2, ac_chunk=3
    )
    step_rounded = dual_codebook_interleave_stats(
        sem_rate_hz=16.7, sem_vocab=1024, ac_rate_hz=25.0, ac_vocab=4096, sem_chunk=2, ac_chunk=3
    )
    out["E04-07"] = {
        "exact_period_ms": round(step_exact["sem_block_sec"] * 1000.0, 4),
        "exact_mismatch_ms": round(step_exact["period_mismatch_ms"], 8),
        "combined_tok_per_s": round(step_rounded["combined_token_rate_hz"], 2),
        "total_bps_exact": round(step_exact["total_bps"], 2),
        "total_bps_rounded_16p7": round(step_rounded["total_bps"], 2),
    }

    # E04-08: Unified vocabulary softmax competition vs separate parallel heads
    lt = np.array([2.5, 1.0, 0.2, -0.5])
    la = np.array([1.2, 0.8, 0.5, 0.1, -0.2, -0.6])
    uni_base = unified_vs_parallel_softmax_competition(lt, la, target_text_idx=0, audio_shift=0.0)
    uni_drift = unified_vs_parallel_softmax_competition(lt, la, target_text_idx=0, audio_shift=2.0)
    out["E04-08"] = {
        "nll_sep_nats": round(uni_base["nll_separate_nats"], 6),
        "nll_uni_base_nats": round(uni_base["nll_unified_nats"], 6),
        "nll_uni_drift2_nats": round(uni_drift["nll_unified_nats"], 6),
        "audio_leak_base": round(uni_base["unified_audio_leak_prob"], 6),
        "audio_leak_drift2": round(uni_drift["unified_audio_leak_prob"], 6),
        "sep_invariance_err": abs(uni_base["nll_separate_nats"] - uni_drift["nll_separate_nats"]),
    }

    # E04-09: Thinker-Talker continuous hidden-state bridge vs hard discrete text bottleneck
    # Two utterances with IDENTICAL lexical token embedding e_text ("Great job!"),
    # but opposite prosodic/affective Thinker hidden states (sincere vs sarcastic).
    e_same = np.array([1.0, 0.5, -0.5, 0.2])
    h_sincere = np.array([0.8, 0.6, 0.4, 0.2])
    h_sarcastic = np.array([-0.8, -0.6, 0.4, 0.2])
    w_eye = np.eye(4)
    c_text_only_1 = thinker_talker_bridge_fusion(h_sincere, e_same, w_eye, w_eye, gate_alpha=0.0)
    c_text_only_2 = thinker_talker_bridge_fusion(h_sarcastic, e_same, w_eye, w_eye, gate_alpha=0.0)
    c_bridge_1 = thinker_talker_bridge_fusion(h_sincere, e_same, w_eye, w_eye, gate_alpha=0.5)
    c_bridge_2 = thinker_talker_bridge_fusion(h_sarcastic, e_same, w_eye, w_eye, gate_alpha=0.5)
    out["E04-09"] = {
        "text_only_l2_sep": round(float(np.linalg.norm(c_text_only_1 - c_text_only_2)), 6),
        "continuous_bridge_l2_sep": round(float(np.linalg.norm(c_bridge_1 - c_bridge_2)), 6),
        "raw_thinker_l2_sep": round(float(np.linalg.norm(h_sincere - h_sarcastic)), 6),
    }

    # E04-10: 3D TMRoPE [16, 24, 24] split-rotation exactness (1D degeneration, norm & shift invariance)
    rng_r = np.random.default_rng(410)
    q_128 = rng_r.standard_normal(128)
    k_128 = rng_r.standard_normal(128)
    # 1. Text token (n, n, n) degenerates identically to 1D RoPE
    r1d = rope_1d_vector(q_128, pos=37)
    r3d_txt = tmrope_3d_rotate(q_128, pos_3d=(37, 37, 37), mrope_section=(16, 24, 24))
    degen_err = float(np.max(np.abs(r1d - r3d_txt)))
    # 2. Norm preservation
    norm_err = abs(float(np.linalg.norm(r3d_txt)) - float(np.linalg.norm(q_128)))
    # 3. Relative 3D offset invariance: shift both positions by (+15, +4, +7)
    p_q = (10, 2, 3)
    p_k = (25, 5, 1)
    shift = (15, 4, 7)
    dot_a = float(np.dot(tmrope_3d_rotate(q_128, p_q), tmrope_3d_rotate(k_128, p_k)))
    dot_b = float(
        np.dot(
            tmrope_3d_rotate(q_128, tuple(a + b for a, b in zip(p_q, shift))),
            tmrope_3d_rotate(k_128, tuple(a + b for a, b in zip(p_k, shift))),
        )
    )
    out["E04-10"] = {
        "text_1d_degen_max_err": degen_err,
        "norm_preservation_err": norm_err,
        "rel_3d_shift_dot_err": abs(dot_a - dot_b),
    }

    # E04-11: 40 ms 2-second chronological AV block scheduler (1D RoPE index gap vs TMRoPE 0 skew)
    # 4 seconds: 25 Hz audio (100 toks) + 2 fps 16x16 video (8 frames * 256 = 2048 toks)
    av_sched = schedule_2s_av_blocks(
        duration_sec=4.0, audio_hz=25.0, video_fps=2.0, patch_grid=(16, 16), block_sec=2.0, tick_ms=40.0
    )
    pair_1s = [p for p in av_sched["matched_pairs"] if math.isclose(float(p["timestamp_sec"]), 1.0)][0]
    out["E04-11"] = {
        "n_blocks": av_sched["n_blocks"],
        "n_audio_tokens": av_sched["n_audio_tokens"],
        "n_video_tokens": av_sched["n_video_tokens"],
        "max_1d_index_gap": av_sched["max_1d_index_gap"],
        "max_tmrope_tick_skew": av_sched["max_tmrope_tick_skew"],
        "t1s_tick": pair_1s["tmrope_tick"],
        "t1s_1d_gap": pair_1s["gap_1d_tokens"],
    }

    # E04-12: Dual-system Thinker + Talker + Audio Encoder KV cache VRAM budget (1 min, 10 min, 60 min)
    # Representative Qwen3-Omni-scale geometry (BF16 = 2 bytes):
    # Thinker: 48L, H_kv=4, d_h=128; Talker: 24L, H_kv=4, d_h=128; AuT enc: 32L, H_kv=16, d_h=80 (8s window)
    thinker_full = TransformerKVSpec("thinker_48L", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
    talker_full = TransformerKVSpec("talker_24L", n_layers=24, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
    aut_enc = TransformerKVSpec("aut_enc_32L_win8s", n_layers=32, n_kv_heads=16, head_dim=80, bytes_per_elem=2)
    b_1m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=60.0)
    b_10m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=600.0)
    b_60m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=3600.0)
    out["E04-12"] = {
        "total_1min_mib": round(float(b_1m["total_mib"]), 2),
        "total_10min_mib": round(float(b_10m["total_mib"]), 2),
        "total_60min_gib": round(float(b_60m["total_gib"]), 4),
        "thinker_share_60min": round(float(b_60m["thinker_share"]), 4),
        "talker_share_60min": round(float(b_60m["talker_share"]), 4),
        "encoder_fixed_mib": round(float(b_60m["encoder"]["total_mib"]), 2),
    }

    # E04-13: Sparse Top-k MoE router forward & Switch auxiliary load-balancing loss (uniform vs collapse)
    e_num, d_m, d_ff_toy = 8, 4, 8
    rng_moe = np.random.default_rng(413)
    w1_toy = rng_moe.standard_normal((e_num, d_ff_toy, d_m)) * 0.2
    w2_toy = rng_moe.standard_normal((e_num, d_m, d_ff_toy)) * 0.2
    # Case A: perfectly balanced routing across E=8 experts (each token selects distinct expert)
    x_bal = np.eye(e_num, d_m, dtype=np.float64)
    # Construct 8 orthogonal-ish directions in R^4 (+/- e_i) matched by router rows -> uniform f_e = P_e = 1/8
    dirs = np.vstack([np.eye(4), -np.eye(4)])  # (8, 4)
    w_router_bal = dirs * 10.0  # sharp routing, exactly 1 token per expert
    moe_bal = sparse_topk_moe_forward(dirs, w_router_bal, w1_toy, w2_toy, top_k=1)
    # Case B: complete expert collapse (all tokens route to expert 0 with probability ~1)
    w_router_col = np.zeros((e_num, d_m), dtype=np.float64)
    x_col = np.ones((8, d_m), dtype=np.float64)
    w_router_col[0] = 20.0
    moe_col = sparse_topk_moe_forward(x_col, w_router_col, w1_toy, w2_toy, top_k=1)
    out["E04-13"] = {
        "balanced_aux_loss": round(float(moe_bal["aux_load_balance_loss"]), 6),
        "collapsed_aux_loss": round(float(moe_col["aux_load_balance_loss"]), 6),
        "balanced_topk_weight_sum_err": float(np.max(np.abs(np.sum(moe_bal["topk_weights"], axis=-1) - 1.0))),
    }

    # E04-14: Active parameter & FFN sparsity scaling across Qwen3-Omni-like & flagship MoE configurations
    # Qwen3-Omni Thinker (30B-A3B verified architecture: 48L, d=2048, 128E top-8, d_ff_expert=768 SwiGLU)
    qwen3_thinker = moe_param_and_flops_budget(
        n_layers=48, d_model=2048, n_experts=128, top_k=8, d_ff_expert=768,
        n_q_heads=32, n_kv_heads=4, head_dim=128, vocab_size=151936,
    )
    flagship_ratios = {
        "Qwen3-Omni-Thinker": round(3.3 / 30.5, 4),
        "Qwen3-Omni-Talker": round(0.3 / 3.0, 4),
        "Ming-Flash-Omni-2.0": round(6.1 / 100.0, 4),
        "Qwen3.8-Omni-Flash": round(6.0 / 125.0, 4),
        "LongCat-Flash-Omni": round(27.0 / 560.0, 4),
    }
    out["E04-14"] = {
        "qwen3_calc_total_b": round(float(qwen3_thinker["total_params_b"]), 2),
        "qwen3_calc_active_b": round(float(qwen3_thinker["active_params_b"]), 2),
        "qwen3_ffn_speedup_x": round(float(qwen3_thinker["ffn_speedup_vs_dense"]), 2),
        "flagship_active_ratios": flagship_ratios,
    }

    # E04-15: Qwen3-Omni Code2Wav causal ConvNet upsampling vs Qwen2.5-Omni Sliding-Window DiT lag
    upsample_rates = [8, 5, 4, 3]
    upsample_ratios = [2, 2]
    total_up = math.prod(upsample_rates) * math.prod(upsample_ratios)
    code2wav_sr = 12.5 * total_up
    # Qwen2.5-Omni DiT: block_size=24 tokens at 25 Hz (or 50 Hz) -> 24 tokens = 0.96 s at 25 Hz;
    # Lookback=2 blocks, Lookahead=1 block -> total receptive field = 4 blocks, must buffer current + 1 lookahead = 48 tokens!
    dit_block_tokens = 24
    dit_rf_blocks = 2 + 1 + 1  # lookback 2 + current 1 + lookahead 1
    dit_wait_tokens_first_chunk = dit_block_tokens * 2  # current block + 1 lookahead block
    out["E04-15"] = {
        "code2wav_total_upsample": total_up,
        "code2wav_output_sr_hz": code2wav_sr,
        "code2wav_min_frames_to_start": 1,
        "code2wav_frame_ms": 1000.0 / 12.5,
        "dit_receptive_field_blocks": dit_rf_blocks,
        "dit_first_chunk_wait_tokens": dit_wait_tokens_first_chunk,
        "dit_first_chunk_wait_ms_at_50hz": dit_wait_tokens_first_chunk * 20.0,
    }

    # E04-16: Gated DeltaNet 1-step recurrence exactness, overwrite error & 3:1 Hybrid KV saving at 256k
    k_u = np.array([0.6, 0.8, 0.0, 0.0])  # unit L2 norm
    v_old = np.array([2.0, -1.0, 3.0, 0.5])
    v_new = np.array([-0.5, 4.0, 1.0, -2.0])
    ov = compare_deltanet_vs_additive_overwrite(k_u, v_old, v_new, alpha=1.0, beta=1.0)
    step_check = gated_deltanet_step(
        np.outer(v_old, k_u), k_u, v_new, k_u, alpha_t=0.9, beta_t=0.7
    )
    # 3:1 Hybrid Attention (12 full GQA + 36 Gated DeltaNet layers) vs 48 full GQA at 256k tokens
    full_256k = subsystem_kv_bytes(
        TransformerKVSpec("full_48L", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2),
        seq_len=262144,
    )
    hybrid_256k = subsystem_kv_bytes(
        TransformerKVSpec(
            "hybrid_3to1_48L", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2,
            full_attn_layers=12, linear_state_heads=16, linear_state_dk=128, linear_state_dv=128,
            linear_state_bytes=4,
        ),
        seq_len=262144,
    )
    kv_saving_pct = 100.0 * (1.0 - float(hybrid_256k["total_bytes"]) / float(full_256k["total_bytes"]))
    out["E04-16"] = {
        "decomp_max_err": step_check["decomposition_max_err"],
        "additive_overwrite_err": round(float(ov["additive_l2_error"]), 6),
        "deltanet_overwrite_err": float(ov["deltanet_l2_error"]),
        "full_48L_256k_gib": round(float(full_256k["total_gib"]), 4),
        "hybrid_3to1_256k_gib": round(float(hybrid_256k["total_gib"]), 4),
        "hybrid_256k_vram_saving_pct": round(kv_saving_pct, 2),
    }

    # E04-17: ARIA Adaptive Rate Interleave Alignment vs fixed 1:2 interleaving across 3 rate regimes
    # Regime 1 (high text density, e.g. digits/URLs): 40 text toks, 50 speech frames (R_global = 1.25 < 2.0)
    # Regime 2 (sparse/long prosody, e.g. slow expressive): 20 text toks, 85 speech frames (R_global = 4.25 > 2.0)
    aria_dense_txt = compare_aria_vs_fixed_interleave(40, 50, fixed_text_chunk=1, fixed_speech_chunk=2)
    aria_slow_sp = compare_aria_vs_fixed_interleave(20, 85, fixed_text_chunk=1, fixed_speech_chunk=2)
    out["E04-17"] = {
        "dense_txt_aria_invariant": aria_dense_txt["aria_invariant_holds"],
        "dense_txt_aria_overshoot": round(float(aria_dense_txt["aria_max_overshoot"]), 6),
        "dense_txt_fixed_overshoot": round(float(aria_dense_txt["fixed_max_overshoot"]), 4),
        "slow_sp_aria_tail": aria_slow_sp["aria_trailing_speech_tail"],
        "slow_sp_fixed_tail": aria_slow_sp["fixed_trailing_speech_tail"],
    }

    # E04-18: End-to-End Omni Architecture Selection & Constraint Feasibility Audit
    profiles = [
        # (name, max_vram_gib, max_ttfa_ms, min_audio_hours, need_commercial_open_weights, need_audio_out)
        ("edge_laptop_12g", 12.0, 500.0, 0.1, True, True),
        ("prod_selfhost_low_latency", 80.0, 250.0, 0.5, True, True),
        ("long_audio_10h_api", 999.0, 1000.0, 10.0, False, True),
        ("edge_audio_to_text", 8.0, 400.0, 0.1, True, False),
    ]
    catalog = [
        {"model": "MiniCPM-o-4.5", "vram_gib": 10.5, "ttfa_ms": 320.0, "max_audio_hours": 0.5, "commercial_open": True, "audio_out": True},
        {"model": "Qwen3-Omni-30B-A3B", "vram_gib": 64.0, "ttfa_ms": 234.0, "max_audio_hours": 0.67, "commercial_open": True, "audio_out": True},
        {"model": "Qwen3.5-Omni-API", "vram_gib": 0.0, "ttfa_ms": 350.0, "max_audio_hours": 10.0, "commercial_open": False, "audio_out": True},
        {"model": "Gemma-4-E4B", "vram_gib": 6.5, "ttfa_ms": 200.0, "max_audio_hours": 0.5, "commercial_open": True, "audio_out": False},
        {"model": "Qwen2.5-Omni-3B", "vram_gib": 7.5, "ttfa_ms": 650.0, "max_audio_hours": 0.5, "commercial_open": False, "audio_out": True},
    ]
    matched: dict[str, list[str]] = {}
    for pname, v_lim, l_lim, h_req, open_req, aud_req in profiles:
        cands = [
            m["model"] for m in catalog
            if m["vram_gib"] <= v_lim
            and m["ttfa_ms"] <= l_lim
            and m["max_audio_hours"] >= h_req
            and (not open_req or m["commercial_open"])
            and (not aud_req or m["audio_out"])
        ]
        matched[pname] = cands
    out["E04-18"] = matched

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 4 章 18 道零 GPU 多流与全模态架构实验（E04-01 ～ E04-18）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
