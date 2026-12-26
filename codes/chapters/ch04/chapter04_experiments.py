"""Chapter 6 (frozen package ch04) runnable zero-GPU experiments E06-01 through E06-18 (legacy aliases E04-01..E04-18).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments --list
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments --exercise E04-02 --trace
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch04.chapter04_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch03.core.vocoder_gan_flow import upsampling_chain_product
from codes.chapters.ch04.core.attention_kv_cache import (
    OmniCandidate,
    feasible_omni_models,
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


# ---------------------------------------------------------------------------
# Standalone per-exercise runners (E04-01 .. E04-18)
# ---------------------------------------------------------------------------


def _run_e04_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-01: 12.5 Hz Q=8 (T_a=100) primary AR step counts plus 25 Hz Q=16 (T_a=300) stride-2 delay & 1+15 RQ/MTP extension."""
    example = compare_ar_patterns(n_frames=100, n_codebooks=8, frame_rate_hz=12.5)
    paper = {
        name: {k: row[k] for k in ("global_steps", "causal_attn_pairs", "first_complete_frame_lag_ms")}
        for name, row in example.items() if name != "patch_encoder"
    }
    paper["delay"]["attn_ratio_vs_flatten"] = round(example["delay"]["attn_ratio_vs_flatten"], 6)
    pats = compare_ar_patterns(n_frames=300, n_codebooks=16, frame_rate_hz=25.0, acoustic_delay=1, patch_size=4)
    frame_ms = 1000.0 / 25.0
    stride2_delays = 2 * np.arange(16, dtype=int)
    stride2_grid = generalized_delay_schedule(n_frames=300, delays=stride2_delays)
    stride2_steps = int(stride2_grid.shape[0])
    stride2_first_frame_ms = (int(np.max(stride2_delays)) + 1) * frame_ms
    rq_zero_delay_ms = 1 * frame_ms
    if trace:
        pf = paper["flatten"]
        pd = paper["delay"]
        prq = paper["rq_transformer"]
        if lang == "en":
            print(format_trace_step(1, "Worked example (T=100, Q=8, 12.5 Hz) Flatten vs Delay", f"Flatten S={pf['global_steps']} (pairs={pf['causal_attn_pairs']:,}, lag={pf['first_complete_frame_lag_ms']:.1f} ms) vs Delay S={pd['global_steps']} (attn_ratio={pd['attn_ratio_vs_flatten']:.6f}, lag={pd['first_complete_frame_lag_ms']:.1f} ms)"))
            print(format_trace_step(2, "Worked example RQ-Transformer (T=100, Q=8, 12.5 Hz)", f"S={prq['global_steps']}, causal_pairs={prq['causal_attn_pairs']:,}, first_frame_lag={prq['first_complete_frame_lag_ms']:.1f} ms"))
            print(format_trace_step(3, "Extension (T=300, Q=16, 25 Hz) Flatten vs Parallel", f"Flatten S={pats['flatten']['global_steps']} (lag={pats['flatten']['first_complete_frame_lag_ms']:.1f} ms) vs Parallel S={pats['parallel']['global_steps']} (attn_ratio={pats['parallel']['attn_ratio_vs_flatten']:.6f}, exact_coupling=False)"))
            print(format_trace_step(4, "Extension Delay vs RQ-Transformer (T=300, Q=16, 25 Hz)", f"Delay S={pats['delay']['global_steps']} (lag={pats['delay']['first_complete_frame_lag_ms']:.1f} ms) vs RQ S={pats['rq_transformer']['global_steps']} (lag={pats['rq_transformer']['first_complete_frame_lag_ms']:.1f} ms, exact_coupling=True)"))
            print(format_trace_step(5, "Extension Stride-2 Delay vs RQ tau=0", f"Stride-2 S={stride2_steps} (+{(stride2_steps-300)*frame_ms:.0f} ms tail, first_frame_lag={stride2_first_frame_ms:.1f} ms) vs RQ_tau0={rq_zero_delay_ms:.1f} ms"))
        else:
            print(format_trace_step(1, "题面算例 (T=100, Q=8, 12.5 Hz) 展平对比延迟", f"展平 S={pf['global_steps']} 步 (注意力对={pf['causal_attn_pairs']:,}, 首帧={pf['first_complete_frame_lag_ms']:.1f} ms) vs 延迟 S={pd['global_steps']} 步 (注意力比={pd['attn_ratio_vs_flatten']:.6f}, 首帧={pd['first_complete_frame_lag_ms']:.1f} ms)"))
            print(format_trace_step(2, "题面算例 RQ-Transformer (T=100, Q=8, 12.5 Hz)", f"全局步数 S={prq['global_steps']}，因果注意力对={prq['causal_attn_pairs']:,}，首帧延迟={prq['first_complete_frame_lag_ms']:.1f} ms"))
            print(format_trace_step(3, "扩展算例 (T=300, Q=16, 25 Hz) 展平对比并行", f"展平 S={pats['flatten']['global_steps']} 步 (首帧={pats['flatten']['first_complete_frame_lag_ms']:.1f} ms) vs 并行 S={pats['parallel']['global_steps']} 步 (注意力比={pats['parallel']['attn_ratio_vs_flatten']:.6f}，牺牲帧内精确耦合)"))
            print(format_trace_step(4, "扩展算例 标准延迟对比 RQ-Transformer", f"延迟 S={pats['delay']['global_steps']} 步 (首帧={pats['delay']['first_complete_frame_lag_ms']:.1f} ms) vs RQ S={pats['rq_transformer']['global_steps']} 步 (首帧={pats['rq_transformer']['first_complete_frame_lag_ms']:.1f} ms，保留帧内精确耦合)"))
            print(format_trace_step(5, "扩展算例 跨步延迟 (stride=2) 对比零延迟 RQ", f"跨步延迟 S={stride2_steps} 步 (尾拖 +{(stride2_steps-300)*frame_ms:.0f} ms，首帧={stride2_first_frame_ms:.1f} ms) vs RQ_tau0={rq_zero_delay_ms:.1f} ms"))
    return {
        "worked_example": paper,
        "flatten_steps": pats["flatten"]["global_steps"],
        "parallel_steps": pats["parallel"]["global_steps"],
        "delay_steps": pats["delay"]["global_steps"],
        "stride2_delay_steps": stride2_steps,
        "rq_global_steps": pats["rq_transformer"]["global_steps"],
        "delay_attn_ratio_vs_flatten": round(float(pats["delay"]["attn_ratio_vs_flatten"]), 6),
        "parallel_first_frame_ms": round(float(pats["parallel"]["first_complete_frame_lag_ms"]), 1),
        "delay_first_frame_ms": round(float(pats["delay"]["first_complete_frame_lag_ms"]), 1),
        "stride2_first_frame_ms": round(stride2_first_frame_ms, 1),
        "rq_tau0_first_frame_ms": round(rq_zero_delay_ms, 1),
        "rq_first_frame_ms": round(float(pats["rq_transformer"]["first_complete_frame_lag_ms"]), 1),
    }


def _run_e04_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-02: Generalized Delay Pattern Delta_q causality & latency (MusicGen vs Moshi tau=1/2)."""
    d_musicgen = make_delay_offsets(8, mode="delay")
    d_moshi_t1 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=1)
    d_moshi_t2 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=2)
    c_mg = verify_intraframe_causality(d_musicgen)
    c_m1 = verify_intraframe_causality(d_moshi_t1)
    grid_mg = generalized_delay_schedule(n_frames=4, delays=d_musicgen[:4])
    if trace:
        print("  MusicGen Q=4 Delay Grid (T=4 -> S=7):" if lang == "en" else "  MusicGen Q=4 延迟调度网格 (T=4 -> S=7):")
        for s in range(grid_mg.shape[0]):
            cells = " ".join(f" t{v} " if v >= 0 else " -- " for v in grid_mg[s])
            mark = "  <-- frame t0 ready" if s == 3 and lang == "en" else ("  <-- 首帧 t0 齐备" if s == 3 else "")
            print(f"    s={s} | {cells}{mark}")
        print(format_trace_step(1, "MusicGen Q=8 (Delta=[0..7])", f"all_causal={c_mg['strictly_causal_all_pairs']} (28/28), lag={(int(c_mg['max_delay_frames'])+1)*80.0:.0f} ms"))
        print(format_trace_step(2, "Moshi tau=1 (Delta=[0,1,1,...])", f"covered={c_m1['covered_intraframe_pairs']}/28 (Depth Transformer covers rest), lag={(int(c_m1['max_delay_frames'])+1)*80.0:.0f} ms"))
    return {
        "musicgen_q8_all_causal": c_mg["strictly_causal_all_pairs"],
        "musicgen_q8_lag_ms": (int(c_mg["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau1_covered_pairs": c_m1["covered_intraframe_pairs"],
        "moshi_tau1_lag_ms": (int(c_m1["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau2_lag_ms": (int(np.max(d_moshi_t2)) + 1) * 80.0,
        "toy_grid_shape": list(grid_mg.shape),
        "toy_grid_step3": grid_mg[3].tolist(),
    }


def _run_e04_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-03: Parallel independence bias vs Delay exact RVQ coupling (2-codebook toy distribution)."""
    joint_p = np.array([[0.45, 0.05], [0.05, 0.45]], dtype=np.float64)
    gap = evaluate_two_codebook_factorization_gap(joint_p)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Coupled joint P(c1, c2) [[0.45, 0.05], [0.05, 0.45]]", f"H_joint={gap['h_joint_nats']:.6f} nats (PPL={gap['ppl_exact']:.4f})"))
            print(format_trace_step(2, "Parallel P(c1)P(c2) irreducible KL = I(c1;c2)", f"{gap['irreducible_kl_bits']:.6f} bits -> PPL={gap['ppl_parallel']:.4f} ({gap['ppl_inflation_ratio']:.4f}x inflation)"))
        else:
            print(format_trace_step(1, "耦合联合分布 P(c1, c2) [[0.45, 0.05], [0.05, 0.45]]", f"联合熵 H={gap['h_joint_nats']:.6f} nats (精确困惑度 PPL={gap['ppl_exact']:.4f})"))
            print(format_trace_step(2, "并行条件独立不可消除 KL = I(c1;c2)", f"{gap['irreducible_kl_bits']:.6f} bits -> 并行 PPL={gap['ppl_parallel']:.4f}（困惑度膨胀 {gap['ppl_inflation_ratio']:.4f}x）"))
    return {
        "h_joint_nats": round(gap["h_joint_nats"], 6),
        "ce_parallel_nats": round(gap["ce_parallel_nats"], 6),
        "irreducible_kl_bits": round(gap["irreducible_kl_bits"], 6),
        "ppl_exact": round(gap["ppl_exact"], 4),
        "ppl_parallel": round(gap["ppl_parallel"], 4),
        "ppl_inflation_ratio": round(gap["ppl_inflation_ratio"], 4),
    }


def _run_e04_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-04: RQ-Transformer Temporal + Depth Inner Monologue step & depthwise param footprint."""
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
    sum_err = abs((rq_res["text_logprob"] + sum(rq_res["audio_codebook_logprobs"])) - rq_res["joint_frame_logprob"])
    one_step_dep_params = 6 * 12 * (1024 ** 2)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Chain-rule log P(W_t, c_{t,0..3} | h_t)", f"{rq_res['joint_frame_logprob']:.6f} nats (sum_err={sum_err:.2e})"))
            print(format_trace_step(2, "6L d=1024 Depth Transformer weights", f"shared={one_step_dep_params/1e6:.2f}M vs 8-way depthwise={8*one_step_dep_params/1e6:.2f}M"))
        else:
            print(format_trace_step(1, "链式法则对数似然 log P(W_t, c_{t,0..3} | h_t)", f"{rq_res['joint_frame_logprob']:.6f} nats（求和校验误差={sum_err:.2e}）"))
            print(format_trace_step(2, "6 层 d=1024 Depth Transformer 参数量对比", f"权重共享={one_step_dep_params/1e6:.2f}M vs 8 步独立线性层={8*one_step_dep_params/1e6:.2f}M（放大 8 倍）"))
    return {
        "joint_frame_logprob": round(float(rq_res["joint_frame_logprob"]), 6),
        "factorization_sum_err": sum_err,
        "dep_shared_params_m": round(one_step_dep_params / 1e6, 2),
        "dep_8way_depthwise_params_m": round((8 * one_step_dep_params) / 1e6, 2),
    }


def _run_e04_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-05: MiMo-Audio Patch Encoder P=4 grouping (25 Hz x 8 RVQ = 200 tok/s -> 6.25 Hz)."""
    t_mimo, q_mimo, p_mimo = 200, 8, 4
    rng_m = np.random.default_rng(405)
    codes_mimo = rng_m.integers(0, 16, size=(t_mimo, q_mimo))
    emb_mimo = rng_m.standard_normal((q_mimo, 16, 12)) * 0.2
    w_up_mimo = rng_m.standard_normal((24, 12)) * 0.2
    patch_res = patch_encoder_group(codes_mimo, emb_mimo, w_up_mimo, patch_size=p_mimo)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "8s 25Hz x 8RVQ (200 tok/s) -> P=4 patches", f"{patch_res['n_patches']} patches @ 6.25 Hz ({patch_res['codes_per_patch']} codes/patch)", shape=patch_res["patches_llm"].shape))
            print(format_trace_step(2, "Quadratic attention savings", f"{patch_res['frame_level_attn_reduction']:.0f}x vs frames, {patch_res['flatten_level_attn_reduction']:.0f}x vs flattened"))
        else:
            print(format_trace_step(1, "8 秒 25 Hz x 8 RVQ (200 tok/s) -> P=4 分块打包", f"{patch_res['n_patches']} 个块 @ 6.25 Hz（每块含 {patch_res['codes_per_patch']} 个码字）", shape=patch_res["patches_llm"].shape))
            print(format_trace_step(2, "二次自注意力算力削减倍率", f"相对帧级节省 {patch_res['frame_level_attn_reduction']:.0f}x，相对展平节省 {patch_res['flatten_level_attn_reduction']:.0f}x"))
    return {
        "input_rate_tok_per_s": 25 * q_mimo,
        "patch_llm_rate_hz": 25.0 / p_mimo,
        "patch_duration_ms": 1000.0 * p_mimo / 25.0,
        "n_patches_for_8s": patch_res["n_patches"],
        "codes_per_patch": patch_res["codes_per_patch"],
        "frame_attn_reduction_x": patch_res["frame_level_attn_reduction"],
        "flatten_attn_reduction_x": patch_res["flatten_level_attn_reduction"],
        "output_shape": list(patch_res["patches_llm"].shape),
    }


def _run_e04_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-06: GLM-4-Voice 13:26 interleaving at 12.5 Hz single-codebook (V=16384 -> 175 bps)."""
    glm_seq = fixed_ratio_interleave(n_text_tokens=26, n_speech_tokens=52, text_chunk=13, speech_chunk=26)
    glm_bits = math.log2(16384)
    glm_bps = 12.5 * glm_bits
    first_10_speech_idx = [idx for idx, (kind, _) in enumerate(glm_seq) if kind == "speech"][9]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Single-codebook V=16384 @ 12.5 Hz", f"{int(glm_bits)} bits/tok -> {glm_bps:.1f} bps"))
            print(format_trace_step(2, "13:26 interleave start-of-playback buffer (10 speech tok)", f"stream pos={first_10_speech_idx + 1} (13 txt + 10 sp), audio={10.0/12.5*1000.0:.0f} ms"))
        else:
            print(format_trace_step(1, "单码本 V=16384 @ 12.5 Hz 理论码率", f"每步 {int(glm_bits)} bits -> {glm_bps:.1f} bps"))
            print(format_trace_step(2, "13:26 交错流起播缓冲（攒满 10 个语音 token）", f"流位置第 {first_10_speech_idx + 1} 步（13 文本 + 10 语音），首段音频={10.0/12.5*1000.0:.0f} ms"))
    return {
        "bits_per_token": int(glm_bits),
        "bitrate_bps": round(glm_bps, 2),
        "total_interleaved_len": len(glm_seq),
        "first_10_speech_stream_pos": first_10_speech_idx + 1,
        "start_buffer_10tok_audio_ms": round(10.0 / 12.5 * 1000.0, 1),
    }


def _run_e04_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-07: Step-Audio 2:3 dual-codebook interleaving (16.7 Hz V=1024 + 25 Hz V=4096)."""
    step_exact = dual_codebook_interleave_stats(
        sem_rate_hz=50.0 / 3.0, sem_vocab=1024, ac_rate_hz=25.0, ac_vocab=4096, sem_chunk=2, ac_chunk=3
    )
    step_rounded = dual_codebook_interleave_stats(
        sem_rate_hz=16.7, sem_vocab=1024, ac_rate_hz=25.0, ac_vocab=4096, sem_chunk=2, ac_chunk=3
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Exact 2:3 harmonic alignment (50/3 Hz vs 25 Hz)", f"block={step_exact['sem_block_sec']*1000.0:.2f} ms, mismatch={step_exact['period_mismatch_ms']:.2e} ms"))
            print(format_trace_step(2, "Combined bitrate (exact vs 16.7 Hz rounded)", f"{step_exact['total_bps']:.2f} bps vs {step_rounded['total_bps']:.2f} bps"))
        else:
            print(format_trace_step(1, "精确 2:3 谐频对齐（50/3 Hz 语义 vs 25 Hz 声学）", f"块周期={step_exact['sem_block_sec']*1000.0:.2f} ms，周期错配={step_exact['period_mismatch_ms']:.2e} ms"))
            print(format_trace_step(2, "合并总码率对比（精确值 vs 16.7 Hz 近似）", f"精确={step_exact['total_bps']:.2f} bps vs 近似={step_rounded['total_bps']:.2f} bps"))
    return {
        "exact_period_ms": round(step_exact["sem_block_sec"] * 1000.0, 4),
        "exact_mismatch_ms": round(step_exact["period_mismatch_ms"], 8),
        "combined_tok_per_s": round(step_rounded["combined_token_rate_hz"], 2),
        "total_bps_exact": round(step_exact["total_bps"], 2),
        "total_bps_rounded_16p7": round(step_rounded["total_bps"], 2),
    }


def _run_e04_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-08: Unified-vocabulary softmax partition competition (primary z_T=[2.5,1.0,0.2,-0.5], extension z_T=[3,1.5,0])."""
    text = np.array([2.5, 1.0, 0.2, -0.5])
    audio = np.array([1.2, 0.8, 0.5, 0.1, -0.2, -0.6])
    base, drift = (unified_vs_parallel_softmax_competition(text, audio, target_text_idx=0, audio_shift=s)
                   for s in (0.0, 2.0))
    paper = {
        "nll_sep_nats": round(base["nll_separate_nats"], 6),
        "nll_uni_base_nats": round(base["nll_unified_nats"], 6),
        "nll_uni_drift2_nats": round(drift["nll_unified_nats"], 6),
        "audio_leak_base": round(base["unified_audio_leak_prob"], 6),
        "audio_leak_drift2": round(drift["unified_audio_leak_prob"], 6),
    }
    lt = np.array([3.0, 1.5, 0.0], dtype=np.float64)
    la = np.array([3.0, 2.5, 2.0, 1.5], dtype=np.float64)
    uni_base = unified_vs_parallel_softmax_competition(lt, la, target_text_idx=0, audio_shift=0.0)
    uni_drift = unified_vs_parallel_softmax_competition(lt, la, target_text_idx=0, audio_shift=2.0)
    sep_err = abs(uni_base["nll_separate_nats"] - uni_drift["nll_separate_nats"])
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Worked example (4 text + 6 audio) separate vs unified base", f"NLL_sep={paper['nll_sep_nats']:.6f} nats vs NLL_uni={paper['nll_uni_base_nats']:.6f} nats (audio leak={paper['audio_leak_base']*100:.2f}%)"))
            print(format_trace_step(2, "Worked example under +2.0 audio logit drift", f"NLL_uni surges to {paper['nll_uni_drift2_nats']:.6f} nats (audio leak={paper['audio_leak_drift2']*100:.2f}%)"))
            print(format_trace_step(3, "Extension (3 text + 4 audio) separate text head", f"NLL_sep={uni_base['nll_separate_nats']:.6f} nats (drift invariance err={sep_err:.1e})"))
            print(format_trace_step(4, "Extension unified softmax under shift=0 -> +2.0", f"NLL_uni {uni_base['nll_unified_nats']:.6f} (+{uni_base['excess_nll_nats']:.6f}, {uni_base['unified_audio_leak_prob']*100:.2f}% leak) -> {uni_drift['nll_unified_nats']:.6f} ({uni_drift['unified_audio_leak_prob']*100:.2f}% leak)"))
        else:
            print(format_trace_step(1, "题面算例（4 文本 + 6 音频）独立头对比统一 Softmax", f"独立头 NLL={paper['nll_sep_nats']:.6f} nats vs 统一词表 NLL={paper['nll_uni_base_nats']:.6f} nats（音频分流占比={paper['audio_leak_base']*100:.2f}%）"))
            print(format_trace_step(2, "题面算例施加 +2.0 音频 logit 漂移后", f"统一词表 NLL 恶化至 {paper['nll_uni_drift2_nats']:.6f} nats（音频分流飙升至 {paper['audio_leak_drift2']*100:.2f}%）"))
            print(format_trace_step(3, "扩展算例（3 文本 + 4 音频）独立文本头", f"NLL={uni_base['nll_separate_nats']:.6f} nats（跨模态漂移误差={sep_err:.1e}，完全免疫）"))
            print(format_trace_step(4, "扩展算例统一 Softmax 漂移对比（shift=0 -> +2.0）", f"NLL 由 {uni_base['nll_unified_nats']:.6f}（惩罚 +{uni_base['excess_nll_nats']:.6f}，分流 {uni_base['unified_audio_leak_prob']*100:.2f}%）恶化至 {uni_drift['nll_unified_nats']:.6f}（分流 {uni_drift['unified_audio_leak_prob']*100:.2f}%）"))
    return {
        "worked_example": paper,
        "nll_sep_nats": round(uni_base["nll_separate_nats"], 6),
        "nll_uni_base_nats": round(uni_base["nll_unified_nats"], 6),
        "excess_nll_base_nats": round(uni_base["excess_nll_nats"], 6),
        "nll_uni_drift2_nats": round(uni_drift["nll_unified_nats"], 6),
        "audio_leak_base": round(uni_base["unified_audio_leak_prob"], 6),
        "audio_leak_drift2": round(uni_drift["unified_audio_leak_prob"], 6),
        "sep_invariance_err": sep_err,
    }


def _run_e04_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-09: Thinker-Talker continuous hidden-state bridge vs hard discrete text bottleneck."""
    e_same = np.array([1.0, 0.5, -0.5, 0.2])
    h_sincere = np.array([0.8, 0.6, 0.4, 0.2])
    h_sarcastic = np.array([-0.8, -0.6, 0.4, 0.2])
    w_eye = np.eye(4)
    c_text_only_1 = thinker_talker_bridge_fusion(h_sincere, e_same, w_eye, w_eye, gate_alpha=0.0)
    c_text_only_2 = thinker_talker_bridge_fusion(h_sarcastic, e_same, w_eye, w_eye, gate_alpha=0.0)
    c_bridge_1 = thinker_talker_bridge_fusion(h_sincere, e_same, w_eye, w_eye, gate_alpha=0.5)
    c_bridge_2 = thinker_talker_bridge_fusion(h_sarcastic, e_same, w_eye, w_eye, gate_alpha=0.5)
    sep_txt = float(np.linalg.norm(c_text_only_1 - c_text_only_2))
    sep_br = float(np.linalg.norm(c_bridge_1 - c_bridge_2))
    sep_raw = float(np.linalg.norm(h_sincere - h_sarcastic))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Hard text bottleneck (alpha=0.0) L2 separation", f"{sep_txt:.6f} (sincere & sarcastic collapse identically!)"))
            print(format_trace_step(2, "Continuous bridge (alpha=0.5) vs raw Thinker separation", f"{sep_br:.6f} (50% of raw {sep_raw:.6f})"))
        else:
            print(format_trace_step(1, "硬文本瓶颈 (alpha=0.0) 隐态 L2 距离", f"{sep_txt:.6f}（真诚与反讽同文坍缩为完全一致）"))
            print(format_trace_step(2, "连续隐态桥接 (alpha=0.5) 对比原始 Thinker 间距", f"{sep_br:.6f}（完整保留 50% 原始间距 {sep_raw:.6f}）"))
    return {
        "text_only_l2_sep": round(sep_txt, 6),
        "continuous_bridge_l2_sep": round(sep_br, 6),
        "raw_thinker_l2_sep": round(sep_raw, 6),
    }


def _run_e04_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-10: 3D TMRoPE [16, 24, 24] split-rotation exactness (1D degeneration, norm & shift invariance)."""
    rng_r = np.random.default_rng(410)
    q_128 = rng_r.standard_normal(128)
    k_128 = rng_r.standard_normal(128)
    r1d = rope_1d_vector(q_128, pos=37)
    r3d_txt = tmrope_3d_rotate(q_128, pos_3d=(37, 37, 37), mrope_section=(16, 24, 24))
    degen_err = float(np.max(np.abs(r1d - r3d_txt)))
    norm_err = abs(float(np.linalg.norm(r3d_txt)) - float(np.linalg.norm(q_128)))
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
    dot_err = abs(dot_a - dot_b)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Text (37,37,37) vs 1D RoPE(37) max diff", degen_err))
            print(format_trace_step(2, "Euclidean norm preservation error", norm_err))
            print(format_trace_step(3, "3D relative offset (+15,+4,+7) inner-product err", dot_err))
        else:
            print(format_trace_step(1, "纯文本三维坐标 (37,37,37) 退化为一维 RoPE(37) 最大误差", degen_err))
            print(format_trace_step(2, "旋转后欧氏模长守恒误差", norm_err))
            print(format_trace_step(3, "三维相对平移 (+15,+4,+7) 内积不变性误差", dot_err))
    return {
        "text_1d_degen_max_err": degen_err,
        "norm_preservation_err": norm_err,
        "rel_3d_shift_dot_err": dot_err,
    }


def _run_e04_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-11: 40 ms 2-second chronological AV block scheduler (1D RoPE index gap vs TMRoPE 0 skew)."""
    av_sched = schedule_2s_av_blocks(
        duration_sec=4.0, audio_hz=25.0, video_fps=2.0, patch_grid=(16, 16), block_sec=2.0, tick_ms=40.0
    )
    pair_1s = [p for p in av_sched["matched_pairs"] if math.isclose(float(p["timestamp_sec"]), 1.0)][0]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "4 s AV stream (2 blocks x 2 s, 25 Hz aud + 2 fps 16x16 vid)", f"aud={av_sched['n_audio_tokens']}, vid={av_sched['n_video_tokens']}"))
            print(format_trace_step(2, "Co-occurring t=1.0 s pair (tick=25)", f"1D index gap={pair_1s['gap_1d_tokens']} tokens vs 3D TMRoPE skew={pair_1s['gap_tmrope_ticks']} ticks"))
            print(format_trace_step(3, "Worst-case across all 8 frames", f"max 1D gap={av_sched['max_1d_index_gap']} vs max TMRoPE skew={av_sched['max_tmrope_tick_skew']}"))
        else:
            print(format_trace_step(1, "4 秒音视频流（2 个 2 秒块，25 Hz 音频 + 2 fps 16x16 视频）", f"音频={av_sched['n_audio_tokens']} 步，视频={av_sched['n_video_tokens']} 步"))
            print(format_trace_step(2, "同拍时刻 t=1.0 s (时钟刻度=25)", f"一维序列间距={pair_1s['gap_1d_tokens']} 步 vs 三维 TMRoPE 偏斜={pair_1s['gap_tmrope_ticks']} 刻度"))
            print(format_trace_step(3, "全部 8 帧最坏偏移审计", f"最大一维间距={av_sched['max_1d_index_gap']} 步 vs TMRoPE 最大偏斜={av_sched['max_tmrope_tick_skew']} 刻度"))
    return {
        "n_blocks": av_sched["n_blocks"],
        "n_audio_tokens": av_sched["n_audio_tokens"],
        "n_video_tokens": av_sched["n_video_tokens"],
        "max_1d_index_gap": av_sched["max_1d_index_gap"],
        "max_tmrope_tick_skew": av_sched["max_tmrope_tick_skew"],
        "t1s_tick": pair_1s["tmrope_tick"],
        "t1s_1d_gap": pair_1s["gap_1d_tokens"],
    }


def _run_e04_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-12: Dual-system Thinker + Talker + Audio Encoder KV cache VRAM budget (1 min, 10 min, 60 min)."""
    thinker_full = TransformerKVSpec("thinker_48L", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
    talker_full = TransformerKVSpec("talker_24L", n_layers=24, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
    aut_enc = TransformerKVSpec("aut_enc_32L_win8s", n_layers=32, n_kv_heads=16, head_dim=80, bytes_per_elem=2)
    # Weight-only BF16 estimate, independent of KV and transient allocations.
    weights_gib = 35_300_000_000 * 2 / 2**30
    b_1m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=60.0)
    b_10m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=600.0)
    b_60m = dual_system_kv_budget(thinker_full, talker_full, aut_enc, duration_sec=3600.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Total KV across 1m / 10m / 60m", f"{b_1m['total_mib']:.2f} MiB | {b_10m['total_mib']:.2f} MiB | {b_60m['total_gib']:.4f} GiB"))
            print(format_trace_step(2, "60m share breakdown & O(1) encoder window", f"Thinker={b_60m['thinker_share']*100:.1f}%, Talker={b_60m['talker_share']*100:.1f}%, Encoder={b_60m['encoder']['total_mib']:.2f} MiB fixed"))
        else:
            print(format_trace_step(1, "1 分钟 / 10 分钟 / 60 分钟双系统 KV 总显存", f"{b_1m['total_mib']:.2f} MiB | {b_10m['total_mib']:.2f} MiB | {b_60m['total_gib']:.4f} GiB"))
            print(format_trace_step(2, "60 分钟显存构成与编码器 O(1) 滑窗", f"Thinker={b_60m['thinker_share']*100:.1f}%，Talker={b_60m['talker_share']*100:.1f}%，音频编码器锁定 {b_60m['encoder']['total_mib']:.2f} MiB"))
    return {
        "bundle_bf16_weights_gib": round(weights_gib, 4),
        "nonweight_budget_80gib": round(80.0 - weights_gib, 4),
        "total_1min_mib": round(float(b_1m["total_mib"]), 2),
        "total_10min_mib": round(float(b_10m["total_mib"]), 2),
        "total_60min_gib": round(float(b_60m["total_gib"]), 4),
        "thinker_share_60min": round(float(b_60m["thinker_share"]), 4),
        "talker_share_60min": round(float(b_60m["talker_share"]), 4),
        "encoder_fixed_mib": round(float(b_60m["encoder"]["total_mib"]), 2),
    }


def _run_e04_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-13: Sparse Top-k MoE router forward & Switch auxiliary load-balancing loss (uniform vs collapse)."""
    e_num, d_m, d_ff_toy = 8, 4, 8
    rng_moe = np.random.default_rng(413)
    w1_toy = rng_moe.standard_normal((e_num, d_ff_toy, d_m)) * 0.2
    w2_toy = rng_moe.standard_normal((e_num, d_m, d_ff_toy)) * 0.2
    dirs = np.vstack([np.eye(4), -np.eye(4)])
    w_router_bal = dirs * 10.0
    moe_bal = sparse_topk_moe_forward(dirs, w_router_bal, w1_toy, w2_toy, top_k=1)
    w_router_col = np.zeros((e_num, d_m), dtype=np.float64)
    x_col = np.ones((8, d_m), dtype=np.float64)
    w_router_col[0] = 20.0
    moe_col = sparse_topk_moe_forward(x_col, w_router_col, w1_toy, w2_toy, top_k=1)
    # Each row has a unique winner in the first four experts.
    probs = np.full((8, 8), 0.199)
    probs[:, :4] = 0.0005
    probs[np.arange(8), np.arange(8) % 4] = 0.2025
    counter = sparse_topk_moe_forward(np.eye(8), np.log(probs).T,
                                       np.zeros((8, 1, 8)), np.zeros((8, 8, 1)), top_k=1)
    w_err = float(np.max(np.abs(np.sum(moe_bal["topk_weights"], axis=-1) - 1.0)))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Balanced routing across E=8 experts", f"L_aux={moe_bal['aux_load_balance_loss']:.6f} (uniform reference = 1.0)"))
            print(format_trace_step(2, "Total collapse onto expert 0", f"L_aux={moe_col['aux_load_balance_loss']:.6f} (theoretical upper bound = E = 8.0)"))
            print(format_trace_step(3, "Top-1 counterexample", counter["aux_load_balance_loss"]))
        else:
            print(format_trace_step(1, "E=8 专家均衡路由负载均衡损失", f"L_aux={moe_bal['aux_load_balance_loss']:.6f}（理想均匀基准=1.0）"))
            print(format_trace_step(2, "全部坍缩至 0 号单专家", f"L_aux={moe_col['aux_load_balance_loss']:.6f}（触及理论上界 E=8.0）"))
            print(format_trace_step(3, "Top-1 分派不均反例损失", counter["aux_load_balance_loss"]))
    return {
        "counterexample_aux_loss": round(counter["aux_load_balance_loss"], 6),
        "balanced_aux_loss": round(float(moe_bal["aux_load_balance_loss"]), 6),
        "collapsed_aux_loss": round(float(moe_col["aux_load_balance_loss"]), 6),
        "balanced_topk_weight_sum_err": w_err,
    }


def _run_e04_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-14: Active parameter & FFN sparsity scaling across Qwen3-Omni-like & flagship MoE configurations."""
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
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Qwen3-Omni Thinker 48L 128E top-8", f"total={qwen3_thinker['total_params_b']:.2f}B, active={qwen3_thinker['active_params_b']:.2f}B, FFN speedup={qwen3_thinker['ffn_speedup_vs_dense']:.1f}x"))
            print(format_trace_step(2, "Flagship Omni MoE active ratios", flagship_ratios))
        else:
            print(format_trace_step(1, "Qwen3-Omni Thinker (48 层 128 专家 Top-8)", f"总参={qwen3_thinker['total_params_b']:.2f}B，活跃参={qwen3_thinker['active_params_b']:.2f}B，FFN 稀疏加速={qwen3_thinker['ffn_speedup_vs_dense']:.1f}x"))
            print(format_trace_step(2, "旗舰全模态 MoE 活跃参数占比对照", flagship_ratios))
    return {
        "qwen3_calc_total_b": round(float(qwen3_thinker["total_params_b"]), 2),
        "qwen3_calc_active_b": round(float(qwen3_thinker["active_params_b"]), 2),
        "qwen3_ffn_speedup_x": round(float(qwen3_thinker["ffn_speedup_vs_dense"]), 2),
        "flagship_active_ratios": flagship_ratios,
    }


def _run_e04_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-15: Qwen3-Omni Code2Wav causal ConvNet upsampling vs Qwen2.5-Omni Sliding-Window DiT lag."""
    upsample_rates = [8, 5, 4, 3]
    upsample_ratios = [2, 2]
    total_up = upsampling_chain_product(upsample_rates + upsample_ratios)
    code2wav_sr = 12.5 * total_up
    dit_block_tokens = 24
    dit_rf_blocks = 2 + 1 + 1
    dit_wait_tokens_first_chunk = dit_block_tokens * 2
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Code2Wav causal chain (8*5*4*3)*(2*2)", f"total={total_up}x -> 12.5 Hz * {total_up} = {code2wav_sr:.0f} Hz (starts in 1 frame = 80 ms)"))
            print(format_trace_step(2, "Sliding-Window DiT (block=24, lookahead=1 block)", f"RF={dit_rf_blocks} blocks, first-chunk wait={dit_wait_tokens_first_chunk} toks ({dit_wait_tokens_first_chunk*20.0:.0f} ms @ 50 Hz)"))
        else:
            print(format_trace_step(1, "Code2Wav 严格因果上采样链 (8*5*4*3)*(2*2)", f"总倍率={total_up}x -> 12.5 Hz * {total_up} = {code2wav_sr:.0f} Hz（1 帧=80 ms 即起播）"))
            print(format_trace_step(2, "滑窗 DiT 声码器（块长 24，前瞻 1 块）", f"感受野={dit_rf_blocks} 块，首块等待={dit_wait_tokens_first_chunk} 步（50 Hz 下 {dit_wait_tokens_first_chunk*20.0:.0f} ms）"))
    return {
        "code2wav_total_upsample": total_up,
        "code2wav_output_sr_hz": code2wav_sr,
        "code2wav_min_frames_to_start": 1,
        "code2wav_frame_ms": 1000.0 / 12.5,
        "dit_receptive_field_blocks": dit_rf_blocks,
        "dit_first_chunk_wait_tokens": dit_wait_tokens_first_chunk,
        "dit_first_chunk_wait_ms_at_50hz": dit_wait_tokens_first_chunk * 20.0,
    }


def _run_e04_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-16: Gated DeltaNet 1-step recurrence exactness, overwrite error & 3:1 Hybrid KV saving at 256k."""
    k_u = np.array([0.6, 0.8, 0.0, 0.0])
    v_old = np.array([2.0, -1.0, 3.0, 0.5])
    v_new = np.array([-0.5, 4.0, 1.0, -2.0])
    ov = compare_deltanet_vs_additive_overwrite(k_u, v_old, v_new, alpha=1.0, beta=1.0)
    step_check = gated_deltanet_step(np.outer(v_old, k_u), k_u, v_new, k_u, alpha_t=0.9, beta_t=0.7)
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
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Decay-erase-write identity err & overwrite L2", f"decomp={step_check['decomposition_max_err']:.2e}, DeltaNet={ov['deltanet_l2_error']:.1e} vs Additive={ov['additive_l2_error']:.4f}"))
            print(format_trace_step(2, "256k context VRAM: Full 48L GQA vs 3:1 Hybrid", f"{full_256k['total_gib']:.2f} GiB -> {hybrid_256k['total_gib']:.2f} GiB (saves {kv_saving_pct:.2f}%)"))
        else:
            print(format_trace_step(1, "衰减-擦除-写入恒等式与同键复写 L2 误差", f"分解误差={step_check['decomposition_max_err']:.2e}，DeltaNet={ov['deltanet_l2_error']:.1e} vs 加法覆盖={ov['additive_l2_error']:.4f}"))
            print(format_trace_step(2, "256k 长上下文显存对比（全 48 层 GQA vs 3:1 混合）", f"{full_256k['total_gib']:.2f} GiB -> {hybrid_256k['total_gib']:.2f} GiB（节省显存 {kv_saving_pct:.2f}%）"))
    return {
        "decomp_max_err": step_check["decomposition_max_err"],
        "additive_overwrite_err": round(float(ov["additive_l2_error"]), 6),
        "deltanet_overwrite_err": float(ov["deltanet_l2_error"]),
        "full_48L_256k_gib": round(float(full_256k["total_gib"]), 4),
        "hybrid_3to1_256k_gib": round(float(hybrid_256k["total_gib"]), 4),
        "hybrid_256k_vram_saving_pct": round(kv_saving_pct, 2),
    }


def _run_e04_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-17: ARIA Adaptive Rate Interleave Alignment vs fixed 1:2 interleaving across rate regimes."""
    aria_dense_txt = compare_aria_vs_fixed_interleave(40, 50, fixed_text_chunk=1, fixed_speech_chunk=2)
    aria_slow_sp = compare_aria_vs_fixed_interleave(20, 85, fixed_text_chunk=1, fixed_speech_chunk=2)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Dense-text regime (40 txt, 50 sp, R=1.25)", f"ARIA overshoot={aria_dense_txt['aria_max_overshoot']:.1f} vs Fixed 1:2 overshoot=+{aria_dense_txt['fixed_max_overshoot']:.2f}"))
            print(format_trace_step(2, "Slow-prosody regime (20 txt, 85 sp, R=4.25)", f"ARIA trailing speech tail={aria_slow_sp['aria_trailing_speech_tail']} vs Fixed 1:2 tail={aria_slow_sp['fixed_trailing_speech_tail']}"))
        else:
            print(format_trace_step(1, "高密文本场景（40 文本 / 50 语音，R=1.25）", f"ARIA 最大超前={aria_dense_txt['aria_max_overshoot']:.1f} vs 固定 1:2 超前=+{aria_dense_txt['fixed_max_overshoot']:.2f}"))
            print(format_trace_step(2, "慢速韵律场景（20 文本 / 85 语音，R=4.25）", f"ARIA 尾段语音积压={aria_slow_sp['aria_trailing_speech_tail']} 步 vs 固定 1:2 尾积压={aria_slow_sp['fixed_trailing_speech_tail']} 步"))
    return {
        "dense_txt_aria_invariant": aria_dense_txt["aria_invariant_holds"],
        "dense_txt_aria_overshoot": round(float(aria_dense_txt["aria_max_overshoot"]), 6),
        "dense_txt_fixed_overshoot": round(float(aria_dense_txt["fixed_max_overshoot"]), 4),
        "slow_sp_aria_tail": aria_slow_sp["aria_trailing_speech_tail"],
        "slow_sp_fixed_tail": aria_slow_sp["fixed_trailing_speech_tail"],
    }


def _run_e04_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E04-18: End-to-End Omni Architecture Selection & Constraint Feasibility Audit."""
    profiles = [
        ("edge_laptop_12g", 12.0, 500.0, 0.1, True, True),
        ("prod_selfhost_low_latency", 80.0, 250.0, 0.5, True, True),
        ("long_audio_10h_api", 999.0, 1000.0, 10.0, False, True),
        ("edge_audio_to_text", 8.0, 400.0, 0.005, True, False),
    ]
    catalog: list[OmniCandidate] = [
        {"model": "MiniCPM-o-4.5", "vram_gib": 10.5, "ttfa_ms": 320.0, "max_audio_hours": 0.5, "commercial_open": True, "audio_out": True},
        {"model": "Qwen3-Omni-30B-A3B", "vram_gib": 64.0, "ttfa_ms": 234.0, "max_audio_hours": 0.67, "commercial_open": True, "audio_out": True},
        {"model": "Qwen3.5-Omni-Flash-API", "vram_gib": 0.0, "ttfa_ms": 235.0, "max_audio_hours": 10.0, "commercial_open": False, "audio_out": True},
        {"model": "Gemma-4-E4B", "vram_gib": 6.5, "ttfa_ms": 200.0, "max_audio_hours": 0.0083, "commercial_open": True, "audio_out": False},
        {"model": "Qwen2.5-Omni-3B", "vram_gib": 7.5, "ttfa_ms": 650.0, "max_audio_hours": 0.5, "commercial_open": False, "audio_out": True},
    ]
    matched: dict[str, list[str]] = {}
    for idx, (pname, v_lim, l_lim, h_req, open_req, aud_req) in enumerate(profiles, start=1):
        cands = feasible_omni_models(
            catalog, vram_gib=v_lim, ttfa_ms=l_lim, audio_hours=h_req,
            require_open=open_req, require_speech=aud_req,
        )
        matched[pname] = cands
        if trace:
            lbl = (
                f"{pname} (VRAM<={v_lim}GiB, TTFA<={l_lim}ms)"
                if lang == "en"
                else f"部署档位 {pname} (显存<={v_lim} GiB, 首包<={l_lim} ms)"
            )
            print(format_trace_step(idx, lbl, cands))
    return matched


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (aligned 1:1 with Ch 04 §6.6.2 T1-T4 Roadmap)
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E06-01",
        aliases=("E04-01",),
        tier=1,
        title_zh="12.5 Hz Q=8 多流自回归步数及 25 Hz Q=16 跨步延迟与 1+15 RQ 扩展",
        title_en="12.5 Hz Q=8 Multi-Stream AR Steps & 25 Hz Q=16 Stride-2 Delay / 1+15 RQ Extension",
        equations=("Eq. 6-1", "Eq. 6-2", "Eq. 6-3", "Eq. 6-5"),
        epistemic="exact",
        fn=_run_e04_01,
        section="§6.1.3",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="对比 Q=16 @ 25 Hz 下标准延迟 (640 ms)、跨步延迟 (1,240 ms) 与 RQ/MTP (40/80 ms) 的首帧时延。",
        try_it_en="Compare Q=16 @ 25 Hz standard Delay (640 ms), stride-2 Delay (1,240 ms), and RQ/MTP (40/80 ms) lag.",
    ),
    ExerciseSpec(
        id="E06-02",
        aliases=("E04-02",),
        tier=1,
        title_zh="广义延迟偏移 Delta_q 的帧内因果验证与 Moshi 声学延迟对比",
        title_en="Generalized Delay Causality Delta_q & Moshi Acoustic Delay Comparison",
        equations=("Eq. 6-5", "Eq. 6-6", "Eq. 6-10"),
        epistemic="exact",
        fn=_run_e04_02,
        section="§6.1.3",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="调整声学延迟帧数 acoustic_delay（0–8，默认 1 帧=80 ms），并配合试听 ch04_multistream_aligned/misaligned.wav 感受错位伪影。",
        try_it_en="Sweep acoustic_delay (0-8, default 1 frame = 80 ms) and listen to ch04 audio demos (--guide) to hear codebook slip artifacts.",
    ),
    ExerciseSpec(
        id="E06-03",
        aliases=("E04-03",),
        tier=2,
        title_zh="并行条件独立假设的不可消除互信息下界",
        title_en="Irreducible Mutual-Information Lower Bound of Parallel Decoding",
        equations=("Eq. 6-4",),
        epistemic="exact",
        fn=_run_e04_03,
        section="§6.1.3",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="把对角耦合从 0.45 推向 0.50（完全确定性耦合），观察并行困惑度翻倍 2.0x。",
        try_it_en="Push diagonal mass to 0.50 (deterministic coupling) to see parallel PPL double 2.0x.",
    ),
    ExerciseSpec(
        id="E06-04",
        aliases=("E04-04",),
        tier=3,
        title_zh="RQ-Transformer 链式法则验证与深度独立权重膨胀",
        title_en="RQ-Transformer Chain Rule & Depth-Specific Weight Inflation",
        equations=("Eq. 6-8", "Eq. 6-9"),
        epistemic="exact",
        fn=_run_e04_04,
        section="§6.1.3",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="理解 Moshi 为 Q=8 深度步分配 8 组独立线性权重为何让 6 层 Depth 参数放大 8 倍。",
        try_it_en="Inspect why depth-specialized linear weights inflate a 6-layer Depth net 8x.",
    ),
    ExerciseSpec(
        id="E06-05",
        aliases=("E04-05",),
        tier=1,
        title_zh="MiMo-Audio 块编码 P=4 压缩率与二次注意力加速",
        title_en="MiMo-Audio P=4 Patch Compression & Quadratic Attention Speedup",
        equations=("Eq. 6-32",),
        epistemic="exact",
        fn=_run_e04_05,
        section="§6.4.4",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="观察 P=4 将 25 Hz x 8 RVQ 压成 6.25 Hz 块流，相对展平狂省 1024x 注意力算力。",
        try_it_en="Note P=4 compresses 25 Hz x8 RVQ to 6.25 Hz, cutting flattened attention 1024x.",
    ),
    ExerciseSpec(
        id="E06-06",
        aliases=("E04-06",),
        tier=1,
        title_zh="GLM-4-Voice 13:26 交错调度与 175 bps 起播缓冲",
        title_en="GLM-4-Voice 13:26 Interleaving & 175 bps Playback Buffer",
        equations=("Eq. 6-12", "Eq. 6-13"),
        epistemic="exact",
        fn=_run_e04_06,
        section="§6.2.1",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="计算 13 文本 + 10 语音起播缓冲仅需生成第 23 个 token 即可输出首段 800 ms 语音。",
        try_it_en="Verify 13 text + 10 speech tokens trigger playback at stream position 23 (800 ms).",
    ),
    ExerciseSpec(
        id="E06-07",
        aliases=("E04-07",),
        tier=2,
        title_zh="Step-Audio 2:3 双码本谐频对齐与总码率核算",
        title_en="Step-Audio 2:3 Dual-Codebook Harmonic Alignment & Bitrate Audit",
        equations=("Eq. 6-14",),
        epistemic="exact",
        fn=_run_e04_07,
        section="§6.2.2",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="比较精确谐频 50/3 Hz (0.0 ms 漂移) 与四舍五入 16.7 Hz 在长音频下的时钟微漂。",
        try_it_en="Compare exact 50/3 Hz (0 ms mismatch) vs rounded 16.7 Hz harmonic clock drift.",
    ),
    ExerciseSpec(
        id="E06-08",
        aliases=("E04-08",),
        tier=2,
        title_zh="统一词表 Softmax 配分竞争与跨模态梯度泄漏",
        title_en="Unified-Vocabulary Softmax Competition & Cross-Modal Gradient Leakage",
        equations=("Eq. 6-11", "Eq. 6-16"),
        epistemic="exact",
        fn=_run_e04_08,
        section="§6.2.4",
        kernel="ch04/core/delay_pattern.py",
        try_it_zh="将 audio_shift 从 0 增到 +2.0，观察统一词表文本 NLL 恶化而并行独立头纹丝不动。",
        try_it_en="Shift audio logits by +2.0 to watch unified NLL degrade while separate head stays exact.",
    ),
    ExerciseSpec(
        id="E06-09",
        aliases=("E04-09",),
        tier=2,
        title_zh="Thinker–Talker 连续隐状态桥接对比硬文本瓶颈",
        title_en="Thinker-Talker Continuous Hidden-State Bridge vs. Hard Text Cascade",
        equations=("Eq. 6-17", "Eq. 6-18"),
        epistemic="mechanistic_toy",
        fn=_run_e04_09,
        section="§6.3.1",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="核验 gate_alpha=0.0 时“真诚/反讽”同文本隐态距离归零，而 0.5 桥接保留完整区分度。",
        try_it_en="Verify sincere vs sarcastic collapse to 0 at alpha=0.0 but stay separated at alpha=0.5.",
    ),
    ExerciseSpec(
        id="E06-10",
        aliases=("E04-10",),
        tier=3,
        title_zh="3D TMRoPE [16, 24, 24] 正交性、一维退化与三维平移不变性",
        title_en="3D TMRoPE [16, 24, 24] Orthogonality, 1D Reduction & Shift Invariance",
        equations=("Eq. 6-20", "Eq. 6-22"),
        epistemic="exact",
        fn=_run_e04_10,
        section="§6.3.2",
        kernel="ch04/core/rope_tmrope.py",
        try_it_zh="调整时间位置参数 pos_t（默认 37），确认 3D TMRoPE 退化到 1D RoPE 与三维相对平移不变性误差始终在 1e-13 量级。",
        try_it_en="Vary time position parameter pos_t (default 37) to confirm exact 1D RoPE reduction and ~1e-13 3D shift invariance.",
    ),
    ExerciseSpec(
        id="E06-11",
        aliases=("E04-11",),
        tier=3,
        title_zh="40 ms 物理时钟 2 秒音视频交错分块的对齐验证",
        title_en="40 ms Wall-Clock 2-Second Chronological AV Chunk Alignment",
        equations=("Eq. 6-21",),
        epistemic="exact",
        fn=_run_e04_11,
        section="§6.3.2",
        kernel="ch04/core/rope_tmrope.py",
        try_it_zh="对比同拍 t=1.0 s 音画 token 在 1D 序列相隔数百步，而在 3D TMRoPE 上精确同刻度 (skew=0)。",
        try_it_en="See t=1.0 s AV tokens sit hundreds apart in 1D yet lock to 0 tick skew in 3D TMRoPE.",
    ),
    ExerciseSpec(
        id="E06-12",
        aliases=("E04-12",),
        tier=3,
        title_zh="双系统 Thinker + Talker + 流式编码器显存账本",
        title_en="Dual-System Thinker + Talker + Streaming Encoder KV-Cache Ledger",
        equations=("Eq. 6-23",),
        epistemic="exact",
        fn=_run_e04_12,
        section="§6.3.3",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="留意音频编码器凭 8 s 滑窗将 KV 锁死在 O(1) 常数，而 1 小时对话显存全由 Thinker 主导。",
        try_it_en="Notice the 8 s encoder KV stays O(1) while Thinker dominates 60-min session VRAM.",
    ),
    ExerciseSpec(
        id="E06-13",
        aliases=("E04-13",),
        tier=4,
        title_zh="稀疏 Top-k MoE 路由器前向与负载均衡损失界限",
        title_en="Sparse Top-k MoE Router Forward Pass & Load-Balancing Bounds",
        equations=("Eq. 6-24", "Eq. 6-25"),
        epistemic="exact",
        fn=_run_e04_13,
        section="§6.4.1",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="对比均匀参考值 1、单专家集中极限 8 与分派不均的反例 0.408。",
        try_it_en="Compare uniform routing (1), the concentration limit (8), and skewed routing (0.408).",
    ),
    ExerciseSpec(
        id="E06-14",
        aliases=("E04-14",),
        tier=4,
        title_zh="开源全模态 MoE 总参、活跃参与稀疏加速算术",
        title_en="Open Omni MoE Parameter Budgets & Sparse FFN Speedup",
        equations=("Eq. 6-26",),
        epistemic="exact",
        fn=_run_e04_14,
        section="§6.4.1",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="计算 128 专家 Top-8 路由如何以 3.3B 活跃算力撬动 30.5B 全模态容量（FFN 提速 16x）。",
        try_it_en="Confirm 128E top-8 delivers 16x FFN sparsity (3.3B active inside a 30.5B Omni model).",
    ),
    ExerciseSpec(
        id="E06-15",
        aliases=("E04-15",),
        tier=4,
        title_zh="Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待",
        title_en="Causal Code2Wav Upsampling vs. Sliding-Window DiT Lookahead",
        equations=("Eq. 6-27",),
        epistemic="exact",
        fn=_run_e04_15,
        section="§6.4.2",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="对比 1 帧 (80 ms) 即起播的 Code2Wav 与需攒 48 token (960 ms) 的滑窗 DiT 首包落差。",
        try_it_en="Compare 1-frame (80 ms) causal Code2Wav start against 48-token (960 ms) DiT buffering.",
    ),
    ExerciseSpec(
        id="E06-16",
        aliases=("E04-16",),
        tier=4,
        title_zh="Gated DeltaNet 单步擦写恒等式与 256k 混合显存削减",
        title_en="Gated DeltaNet Overwrite Identity & 256k Hybrid VRAM Savings",
        equations=("Eq. 6-28", "Eq. 6-29", "Eq. 6-30"),
        epistemic="exact",
        fn=_run_e04_16,
        section="§6.4.3",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="调整全注意力层数 full_attn_layers（0–48，默认 12 即 3:1 混合），观察 256k 上下文 KV 显存削减幅度与精确零误差覆写。",
        try_it_en="Vary full_attn_layers (0-48, default 12 for 3:1 hybrid) to observe 256k KV VRAM savings alongside exact 0.0 overwrite error.",
    ),
    ExerciseSpec(
        id="E06-17",
        aliases=("E04-17",),
        tier=4,
        title_zh="ARIA 自适应交错对比固定 1:2 交错鲁棒性",
        title_en="ARIA Adaptive Interleaving vs. Fixed 1:2 Robustness",
        equations=("Eq. 6-31",),
        epistemic="exact",
        fn=_run_e04_17,
        section="§6.4.3",
        kernel="ch04/core/rope_tmrope.py",
        try_it_zh="在密文本 (R=1.25) 与慢韵律 (R=4.25) 双极端下验证 ARIA 零超前且大幅缩短尾段堆叠。",
        try_it_en="Verify ARIA achieves 0.0 prefix overshoot on dense text and slashes trailing speech tail.",
    ),
    ExerciseSpec(
        id="E06-18",
        aliases=("E04-18",),
        tier=4,
        title_zh="多约束全模态架构选型审计",
        title_en="Multi-Constraint Omni Architecture Selection Audit",
        equations=("Eq. 6-33",),
        epistemic="stylized_model",
        fn=_run_e04_18,
        section="§6.5.2",
        kernel="ch04/core/attention_kv_cache.py",
        try_it_zh="将 12 GiB 端侧约束放宽至 80 GiB，观察可行集如何从 MiniCPM-o-4.5 扩展至 Qwen3-Omni。",
        try_it_en="Relax edge VRAM from 12 GiB to 80 GiB and inspect how the feasible model set expands.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 4 CLI runner."""
    return ChapterCLI(
        chapter_id="ch04",
        title_zh="第 6 章 · 多流自回归与统一全模态主干架构",
        title_en="Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E04-01..E04-18 deterministically on CPU and return verified summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
