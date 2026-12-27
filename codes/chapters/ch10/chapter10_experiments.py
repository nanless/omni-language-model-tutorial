"""Chapter 10 runnable zero-GPU experiments E10-01 through E10-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments --list
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments --exercise E10-01 --trace
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments --tier 2 --lang en
    .venv/bin/python -m codes.chapters.ch10.chapter10_experiments --json
"""
from __future__ import annotations

from functools import lru_cache
import math
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch10.core.data_curriculum_mixer import (
    cross_modal_grad_clip_sim,
    distributed_memory_budget,
    emilia_quality_funnel_sim,
    emilia_threshold_sweep,
    lhotse_dynamic_bucket_and_varlen,
    molora_activation_distill_compare,
    multistream_ce_loss_masked,
    temperature_scaled_mix,
    voice_tax_replay_retention,
)
from codes.chapters.ch10.core.grpo_dpo_diffro_toy import (
    audio_reward_hacking_sim,
    diffro_gumbel_softmax_step,
    diffro_temperature_bias_variance,
    dpo_duration_bias_demo,
    dpo_loss_and_grad,
    duplexpo_fcdr_windowed_update,
    duplexpo_pareto_sim,
    grpo_group_advantage_and_objective,
    grpo_zero_variance_collapse_sim,
    gspo_vs_grpo_moe_stability,
    kto_loss_and_grad,
    mgrd_rejection_and_distill_loop,
    simpo_loss_and_grad,
    simulate_moe_routing_jitter_compare,
)


@lru_cache(maxsize=1)
def _shared_ch11_rng_fixtures() -> dict[str, Any]:
    """Generate the deterministic shared-PRNG fixtures in exact canonical order (seed=2026).

    Why centralized: in the original sequential script, E10-06, E10-07, E10-14, and E10-15
    drew from a single `np.random.default_rng(2026)`. Drawing once here guarantees standalone
    `--exercise` invocations reproduce exact textbook and unit-test numbers bit-for-bit.
    """
    rng = np.random.default_rng(2026)

    # E10-06 tensors
    t_ms, v_txt, q_cb, v_aud = 20, 32, 8, 64
    logits_txt = rng.normal(0.0, 1.0, size=(t_ms, v_txt))
    targets_txt = rng.integers(0, v_txt, size=t_ms)
    logits_rvq = rng.normal(0.0, 1.0, size=(q_cb, t_ms, v_aud))
    targets_rvq = rng.integers(0, v_aud, size=(q_cb, t_ms))
    logits_rvq[0, np.arange(t_ms), targets_rvq[0]] += 1.5

    # E10-07 clip durations
    durs = np.clip(rng.lognormal(mean=1.85, sigma=0.78, size=512), 1.0, 45.0)

    # E10-14 frozen MTR embeddings
    e_mtr = rng.normal(0.0, 0.8, size=(6, 4))
    e_tgt = e_mtr[0:1] + 0.1 * rng.normal(0.0, 1.0, size=(1, 4))

    # E10-15 DuplexPO policy step delta
    dp_delta = rng.normal(0.0, 0.05, size=(4, 10))

    return {
        "e06": (logits_txt, targets_txt, logits_rvq, targets_rvq),
        "e07": durs,
        "e14": (e_mtr, e_tgt),
        "e15": dp_delta,
    }


def _run_e11_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    domain_sizes = np.array([2600.0, 1800.0, 400.0, 50.0], dtype=np.float64)
    mix_t1 = temperature_scaled_mix(domain_sizes, t_mix=1.0)
    mix_t2 = temperature_scaled_mix(domain_sizes, t_mix=2.0)
    mix_t5 = temperature_scaled_mix(domain_sizes, t_mix=5.0)
    mix_tinf = temperature_scaled_mix(domain_sizes, t_mix=1000.0)
    toy_mix = temperature_scaled_mix(np.array([100.0, 1.0]), t_mix=2.0)
    res = {
        "toy_p_small_t2": round(float(toy_mix["probs"][1]), 6),
        "toy_boost_t2": round(float(toy_mix["low_resource_boost"]), 6),
        "dialect_share_t1": round(float(mix_t1["probs"][3]), 5),
        "dialect_share_t2": round(float(mix_t2["probs"][3]), 5),
        "dialect_share_t5": round(float(mix_t5["probs"][3]), 5),
        "dialect_boost_t2": round(float(mix_t2["low_resource_boost"]), 4),
        "dialect_boost_t5": round(float(mix_t5["low_resource_boost"]), 4),
        "l1_to_uniform_t1000": round(float(mix_tinf["l1_to_uniform"]), 6),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "手算两域 N=[100, 1], T_mix=2 校验" if lang == "zh" else "Hand-worked 2-domain N=[100, 1], T_mix=2",
                f"p_small={res['toy_p_small_t2']:.6f} (1/11), boost={res['toy_boost_t2']:.4f}x",
            )
        )
        print(
            format_trace_step(
                2,
                "四域方言占比随 T_mix 演化" if lang == "zh" else "4-domain rare-dialect share vs. T_mix",
                (
                    f"T=1: {res['dialect_share_t1']*100:.3f}% -> T=2: {res['dialect_share_t2']*100:.3f}% ({res['dialect_boost_t2']:.2f}x) -> "
                    f"T=5: {res['dialect_share_t5']*100:.3f}% ({res['dialect_boost_t5']:.2f}x) | L1(T=1000, unif)={res['l1_to_uniform_t1000']:.6f}"
                ),
            )
        )
    return res


def _run_e11_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rhos = np.array([0.0, 0.1, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    vt = voice_tax_replay_retention(rhos, n_steps=1000)
    fine_rhos = np.linspace(0.0, 1.0, 101)
    vt_fine = voice_tax_replay_retention(fine_rhos, n_steps=1000)
    res = {
        "text_acc_rho00": round(float(vt["text_acc"][0]), 4),
        "audio_acc_rho00": round(float(vt["audio_acc"][0]), 4),
        "voice_tax_drop_rho00": round(float(vt["voice_tax_drop"][0]), 4),
        "text_acc_rho50": round(float(vt["text_acc"][3]), 4),
        "audio_acc_rho50": round(float(vt["audio_acc"][3]), 4),
        "voice_tax_drop_rho50": round(float(vt["voice_tax_drop"][3]), 4),
        "text_acc_rho100": round(float(vt["text_acc"][5]), 4),
        "audio_acc_rho100": round(float(vt["audio_acc"][5]), 4),
        "optimal_replay_ratio": round(float(vt_fine["optimal_replay_ratio"]), 2),
        "optimal_joint_score": round(float(vt_fine["optimal_joint_score"]), 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "风格化文本回放 ODE 端点与中点" if lang == "zh" else "Stylized text-replay ODE endpoints & midpoint",
                (
                    f"rho=0.0: text={res['text_acc_rho00']:.4f} (tax -{res['voice_tax_drop_rho00']:.4f}), audio={res['audio_acc_rho00']:.4f} | "
                    f"rho=0.5: text={res['text_acc_rho50']:.4f} (tax -{res['voice_tax_drop_rho50']:.4f}), audio={res['audio_acc_rho50']:.4f}"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "调和均值帕累托膝点" if lang == "zh" else "Harmonic-mean Pareto knee",
                f"rho*={res['optimal_replay_ratio']:.2f}, joint_score={res['optimal_joint_score']:.4f}",
            )
        )
    return res


def _run_e11_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    af = molora_activation_distill_compare(seed=2026)
    res = {
        "naive_text_acc": round(af["naive_full_ft"]["text_acc"], 4),
        "naive_audio_acc": round(af["naive_full_ft"]["audio_acc"], 4),
        "replay50_text_acc": round(af["text_replay_50"]["text_acc"], 4),
        "replay50_audio_acc": round(af["text_replay_50"]["audio_acc"], 4),
        "molora_text_acc": round(af["molora_frozen"]["text_acc"], 4),
        "molora_text_kl_drift": round(af["molora_frozen"]["text_kl_drift"], 8),
        "molora_audio_acc": round(af["molora_frozen"]["audio_acc"], 4),
        "salmonn_text_acc": round(af["salmonn_act_tune"]["text_acc"], 4),
        "salmonn_audio_acc": round(af["salmonn_act_tune"]["audio_acc"], 4),
        "distill_text_acc": round(af["self_gen_kl_distill"]["text_acc"], 4),
        "distill_audio_acc": round(af["self_gen_kl_distill"]["audio_acc"], 4),
        "distill_xmod_kl": round(af["self_gen_kl_distill"]["cross_modal_kl"], 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Baseline full FT vs 50% text replay", f"Naive={res['naive_text_acc']:.3f}/{res['naive_audio_acc']:.3f} vs Replay50={res['replay50_text_acc']:.3f}/{res['replay50_audio_acc']:.3f} (text/audio acc)"))
            print(format_trace_step(2, "Frozen-backbone MoLoRA & SALMONN activation tuning", f"MoLoRA={res['molora_text_acc']:.3f}/{res['molora_audio_acc']:.3f} (text KL={res['molora_text_kl_drift']:.1e}), SALMONN={res['salmonn_text_acc']:.3f}/{res['salmonn_audio_acc']:.3f}"))
            print(format_trace_step(3, "Self-generated KL distillation", f"KL-Distill={res['distill_text_acc']:.3f}/{res['distill_audio_acc']:.3f} (cross-modal KL={res['distill_xmod_kl']:.4f})"))
        else:
            print(format_trace_step(1, "朴素全参微调 vs 50% 文本回放（文本/音频准确率）", f"朴素={res['naive_text_acc']:.3f}/{res['naive_audio_acc']:.3f} vs 回放50%={res['replay50_text_acc']:.3f}/{res['replay50_audio_acc']:.3f}"))
            print(format_trace_step(2, "冻结主干 MoLoRA 与 SALMONN 激活微调", f"MoLoRA={res['molora_text_acc']:.3f}/{res['molora_audio_acc']:.3f}（文本漂移 KL={res['molora_text_kl_drift']:.1e}），SALMONN={res['salmonn_text_acc']:.3f}/{res['salmonn_audio_acc']:.3f}"))
            print(format_trace_step(3, "自生成文本 KL 蒸馏防线", f"KL 蒸馏={res['distill_text_acc']:.3f}/{res['distill_audio_acc']:.3f}（跨模态 KL={res['distill_xmod_kl']:.4f}）"))
    return res


def _run_e11_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    fn = emilia_quality_funnel_sim(n_clips=4000, dnsmos_threshold=3.0, seed=2026)
    res = {
        "raw_hours": round(fn["total_raw_hours"], 2),
        "retained_hours": round(fn["final_retained_hours"], 2),
        "hour_retention_ratio": round(fn["hour_retention_ratio"], 4),
        "raw_clean_precision": round(fn["raw_clean_precision"], 4),
        "final_clean_precision": round(fn["final_clean_precision"], 4),
        "raw_noise_contamination": round(fn["raw_noise_contamination"], 4),
        "final_noise_contamination": round(fn["final_noise_contamination"], 4),
        "raw_mean_dnsmos": round(fn["raw_mean_dnsmos"], 3),
        "final_mean_dnsmos": round(fn["final_mean_dnsmos"], 3),
        "final_mean_wer": round(fn["final_mean_wer"], 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Emilia-Pipe 6-stage hour retention", f"{res['raw_hours']:.2f} h -> {res['retained_hours']:.2f} h (yield={res['hour_retention_ratio']*100:.2f}%)"))
            print(format_trace_step(2, "Clean precision & noise contamination purification", f"clean_prec {res['raw_clean_precision']*100:.2f}% -> {res['final_clean_precision']*100:.2f}%, noise {res['raw_noise_contamination']*100:.2f}% -> {res['final_noise_contamination']*100:.2f}%"))
            print(format_trace_step(3, "Perceptual quality & ASR transcript quality", f"DNSMOS {res['raw_mean_dnsmos']:.3f} -> {res['final_mean_dnsmos']:.3f}, final WER={res['final_mean_wer']:.4f}"))
        else:
            print(format_trace_step(1, "Emilia-Pipe 六阶段清洗时长留存", f"{res['raw_hours']:.2f} h -> {res['retained_hours']:.2f} h（总产出率 {res['hour_retention_ratio']*100:.2f}%）"))
            print(format_trace_step(2, "洁净纯度提升与噪声污染压制", f"洁净纯度 {res['raw_clean_precision']*100:.2f}% -> {res['final_clean_precision']*100:.2f}%，噪声污染 {res['raw_noise_contamination']*100:.2f}% -> {res['final_noise_contamination']*100:.2f}%"))
            print(format_trace_step(3, "声学质量与伪标签转写质量", f"均值 DNSMOS {res['raw_mean_dnsmos']:.3f} -> {res['final_mean_dnsmos']:.3f}，终态 WER={res['final_mean_wer']:.4f}"))
    return res


def _run_e11_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    sw = emilia_threshold_sweep(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0), n_clips=4000, seed=2026)
    res = {
        f"thr_{r['dnsmos_threshold']:.1f}": {
            "hour_ret": round(r["hour_retention_ratio"], 4),
            "precision": round(r["final_clean_precision"], 4),
            "mean_mos": round(r["final_mean_dnsmos"], 3),
        }
        for r in sw["rows"]
    }
    if trace:
        for idx, (k, v) in enumerate(res.items(), start=1):
            thr_val = k.split("_", 1)[1]
            if lang == "en":
                print(format_trace_step(idx, f"DNSMOS >= {thr_val}", f"yield={v['hour_ret']*100:.1f}%, clean_prec={v['precision']*100:.1f}%, mean_MOS={v['mean_mos']:.2f}"))
            else:
                print(format_trace_step(idx, f"DNSMOS 门槛 >= {thr_val}", f"时长留存={v['hour_ret']*100:.1f}%，洁净纯度={v['precision']*100:.1f}%，均值 MOS={v['mean_mos']:.2f}"))
    return res


def _run_e11_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    logits_txt, targets_txt, logits_rvq, targets_rvq = _shared_ch11_rng_fixtures()["e06"]
    t_ms = int(targets_txt.shape[0])
    pad_mask = np.arange(t_ms) % 2 == 1
    ms_s1 = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=10.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=False,
    )
    ms_s2 = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=10.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=True,
    )
    ms_s2_equal = multistream_ce_loss_masked(
        logits_txt, targets_txt, pad_mask, logits_rvq, targets_rvq,
        alpha_txt=1.0, alpha_sem=1.0, alpha_aco=1.0, pad_weight=0.5, audio_loss_enabled=True,
    )
    res = {
        "stage1_txt_loss": round(ms_s1["loss_txt_weighted"], 5),
        "stage1_audio_loss": round(ms_s1["loss_audio_weighted"], 5),
        "stage2_sem_loss_raw": round(ms_s2["loss_sem_raw"], 5),
        "stage2_aco_loss_raw": round(ms_s2["loss_aco_raw"], 5),
        "stage2_weighted_audio_loss": round(ms_s2["loss_audio_weighted"], 5),
        "stage2_equal_audio_loss": round(ms_s2_equal["loss_audio_weighted"], 5),
        "stage2_sem_weight_share": round(ms_s2["sem_weight_share"], 4),
        "stage2_total_loss_eq11_7": round(ms_s2["total_loss"], 5),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "MiMo Stage 1 (audio loss masked off)", f"text_loss={res['stage1_txt_loss']:.4f}, audio_loss={res['stage1_audio_loss']:.4f} (zero audio gradient)"))
            print(format_trace_step(2, "Stage 2 raw semantic vs acoustic CE", f"sem_raw={res['stage2_sem_loss_raw']:.4f}, aco_raw={res['stage2_aco_loss_raw']:.4f}"))
            print(format_trace_step(3, "Moshi 10:1 semantic weighting vs equal weighting", f"sem_share={res['stage2_sem_weight_share']*100:.2f}%, weighted_aud={res['stage2_weighted_audio_loss']:.4f} vs equal={res['stage2_equal_audio_loss']:.4f}, total_Eq12_7={res['stage2_total_loss_eq11_7']:.5f}"))
        else:
            print(format_trace_step(1, "MiMo 阶段 1（音频损失掩码关闭）", f"文本损失={res['stage1_txt_loss']:.4f}，音频损失={res['stage1_audio_loss']:.4f}（零音频梯度扰动）"))
            print(format_trace_step(2, "阶段 2 原始语义码本与声学码本交叉熵", f"语义 CE={res['stage2_sem_loss_raw']:.4f}，声学 CE={res['stage2_aco_loss_raw']:.4f}"))
            print(format_trace_step(3, "Moshi 10:1 语义加权对比等权汇总", f"语义权重占比={res['stage2_sem_weight_share']*100:.2f}%，加权音频={res['stage2_weighted_audio_loss']:.4f} vs 等权={res['stage2_equal_audio_loss']:.4f}，总损失={res['stage2_total_loss_eq11_7']:.5f}"))
    return res


def _run_e11_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    durs = _shared_ch11_rng_fixtures()["e07"]
    pk = lhotse_dynamic_bucket_and_varlen(
        durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=120.0,
        pack_context_tokens=2048, n_buckets=8,
    )
    res = {
        "naive_pad_waste": round(pk["naive_pad_waste"], 4),
        "lhotse_pad_waste": round(pk["lhotse_pad_waste"], 4),
        "varlen_pad_waste": round(pk["varlen_pad_waste"], 4),
        "varlen_utilization": round(pk["varlen_utilization"], 4),
        "attn_flop_speedup_lhotse": round(pk["attn_flop_speedup_lhotse_vs_naive"], 2),
        "attn_flop_speedup_varlen": round(pk["attn_flop_speedup_varlen_vs_naive"], 2),
        "cross_example_leakage": pk["cross_example_leakage"],
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Padding waste progression (512 long-tail clips)", f"naive={res['naive_pad_waste']*100:.2f}% -> Lhotse bucket={res['lhotse_pad_waste']*100:.2f}% -> varlen={res['varlen_pad_waste']*100:.2f}% (util={res['varlen_utilization']*100:.2f}%)"))
            print(format_trace_step(2, "Quadratic attention FLOP speedup vs naive", f"Lhotse={res['attn_flop_speedup_lhotse']:.2f}x, FlashAttention varlen={res['attn_flop_speedup_varlen']:.2f}x"))
            print(format_trace_step(3, "Block-diagonal cross-example attention leakage", f"{res['cross_example_leakage']:.1e} (strict zero isolation)"))
        else:
            print(format_trace_step(1, "512 条长尾语音填充浪费率递减", f"朴素定长={res['naive_pad_waste']*100:.2f}% -> Lhotse 分桶={res['lhotse_pad_waste']*100:.2f}% -> varlen 打包={res['varlen_pad_waste']*100:.2f}%（利用率 {res['varlen_utilization']*100:.2f}%）"))
            print(format_trace_step(2, "二次方自注意力 FLOP 加速比（相对朴素定长）", f"Lhotse 分桶={res['attn_flop_speedup_lhotse']:.2f}x，FlashAttention varlen={res['attn_flop_speedup_varlen']:.2f}x"))
            print(format_trace_step(3, "块对角跨样本注意力泄漏检验", f"{res['cross_example_leakage']:.1e}（严格零泄漏隔离）"))
    return res


def _run_e11_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    eps = 1e-6
    dpo_toy = dpo_loss_and_grad(logp_w=-10.0, logp_l=-14.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=0.2)
    dpo_ref = dpo_loss_and_grad(logp_w=-12.0, logp_l=-13.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=0.2)
    num_gw = (
        dpo_loss_and_grad(-10.0 + eps, -14.0, -12.0, -13.0, beta=0.2)["loss"]
        - dpo_loss_and_grad(-10.0 - eps, -14.0, -12.0, -13.0, beta=0.2)["loss"]
    ) / (2.0 * eps)
    dur_bias = dpo_duration_bias_demo()
    res = {
        "toy_margin": round(float(dpo_toy["margin"]), 6),
        "toy_loss": round(float(dpo_toy["loss"]), 6),
        "toy_grad_w": round(float(dpo_toy["grad_logp_w"]), 6),
        "grad_fd_err": abs(float(dpo_toy["grad_logp_w"]) - num_gw),
        "ref_limit_loss": round(float(dpo_ref["loss"]), 6),
        "ref_limit_err": abs(float(dpo_ref["loss"]) - math.log(2.0)),
        "raw_seq_gap_duration_bias": round(dur_bias["raw_seq_gap"], 2),
        "dpo_skewed_grad_w": dur_bias["dpo_skewed_grad_w"],
        "dpo_skewed_grad_l": dur_bias["dpo_skewed_grad_l"],
        "dpo_skewed_margin": round(dur_bias["dpo_skewed_margin"], 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "DPO 手算算例与解析梯度/参考极限 ln(2) 验证" if lang == "zh" else "DPO hand toy, analytic grad & ln(2) reference limit",
                (
                    f"margin={res['toy_margin']:.4f}, loss={res['toy_loss']:.6f}, grad_w={res['toy_grad_w']:.6f} "
                    f"(FD err={res['grad_fd_err']:.2e}, ref err={res['ref_limit_err']:.2e})"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "音频时长偏差陷阱 (2x 更长胜者序列)" if lang == "zh" else "Audio duration-bias trap (2x longer winning clip)",
                f"raw_seq_gap={res['raw_seq_gap_duration_bias']:+.2f} (<0!), skewed_DPO_margin={res['dpo_skewed_margin']:+.4f}, dL/dlogp(w,l)=({res['dpo_skewed_grad_w']:+.6f},{res['dpo_skewed_grad_l']:+.6f})",
            )
        )
    return res


def _run_e11_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    simpo_1x = simpo_loss_and_grad(logp_w=-176.0, logp_l=-108.0, len_w=160, len_l=80, beta=2.0, gamma=0.3)
    simpo_2x = simpo_loss_and_grad(logp_w=-352.0, logp_l=-216.0, len_w=320, len_l=160, beta=2.0, gamma=0.3)
    res = {
        "norm_r_w": round(float(simpo_1x["norm_r_w"]), 4),
        "norm_r_l": round(float(simpo_1x["norm_r_l"]), 4),
        "simpo_margin": round(float(simpo_1x["margin"]), 6),
        "simpo_loss": round(float(simpo_1x["loss"]), 6),
        "length_scale_invariance_err": abs(float(simpo_1x["loss"]) - float(simpo_2x["loss"])),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Length-normalized per-token rewards (160 vs 80 tok)", f"r_w={res['norm_r_w']:.4f} > r_l={res['norm_r_l']:.4f} -> margin={res['simpo_margin']:+.4f}, loss={res['simpo_loss']:.6f}"))
            print(format_trace_step(2, "2x duration scaling invariance (320 vs 160 tok)", f"|L(1x) - L(2x)| = {res['length_scale_invariance_err']:.2e} (eliminates short-clip bias)"))
        else:
            print(format_trace_step(1, "长度归一化单步奖励对比（160 vs 80 步）", f"胜者 r_w={res['norm_r_w']:.4f} > 败者 r_l={res['norm_r_l']:.4f} -> 边距={res['simpo_margin']:+.4f}，损失={res['simpo_loss']:.6f}"))
            print(format_trace_step(2, "2 倍时长缩放精确不变性校验（320 vs 160 步）", f"|L(1x) - L(2x)| = {res['length_scale_invariance_err']:.2e}（根除偏向短语音偏差）"))
    return res


def _run_e11_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    eps = 1e-6
    lp_kto = np.array([-8.0, -9.5, -11.0, -10.5, -13.0, -12.0], dtype=np.float64)
    rp_kto = np.array([-9.0, -9.5, -10.5, -11.5, -12.0, -11.5], dtype=np.float64)
    des_kto = np.array([True, True, False, False, False, False], dtype=bool)
    kto_res = kto_loss_and_grad(lp_kto, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)
    num_gkto = np.zeros_like(lp_kto)
    for i in range(lp_kto.size):
        lp_p, lp_m = lp_kto.copy(), lp_kto.copy()
        lp_p[i] += eps
        lp_m[i] -= eps
        num_gkto[i] = (
            kto_loss_and_grad(lp_p, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)["loss"]
            - kto_loss_and_grad(lp_m, rp_kto, des_kto, beta=0.2, lambda_d=1.0, lambda_u=1.33, z_ref=0.25)["loss"]
        ) / (2.0 * eps)
    res = {
        "kto_loss": round(kto_res["loss"], 6),
        "desirable_loss_mean": round(kto_res["desirable_loss_mean"], 6),
        "undesirable_loss_mean": round(kto_res["undesirable_loss_mean"], 6),
        "grad_fd_max_err": float(np.max(np.abs(kto_res["grad_logp"] - num_gkto))),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "KTO unpaired loss-aversion split (lambda_u=1.33 > lambda_d=1.0)", f"total={res['kto_loss']:.6f} | desirable_mean={res['desirable_loss_mean']:.4f}, undesirable_mean={res['undesirable_loss_mean']:.4f}"))
            print(format_trace_step(2, "Analytical vs central finite-difference gradient check", f"max_fd_err={res['grad_fd_max_err']:.2e} (exact across 6 unpaired samples)"))
        else:
            print(format_trace_step(1, "KTO 非成对损失厌恶拆分（lambda_u=1.33 > lambda_d=1.0）", f"总损失={res['kto_loss']:.6f} | 正样本均值={res['desirable_loss_mean']:.4f}，负样本均值={res['undesirable_loss_mean']:.4f}"))
            print(format_trace_step(2, "解析梯度与中心有限差分一致性检验", f"最大误差={res['grad_fd_max_err']:.2e}（6 条非成对样本精确吻合）"))
    return res


def _run_e11_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    r_hand = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lp_old_4 = np.full((4, 3), -2.0, dtype=np.float64)
    lp_new_4 = lp_old_4 + np.array([[0.10, 0.05, 0.00], [0.25, 0.00, 0.00], [-0.10, 0.00, 0.00], [-0.30, 0.00, 0.00]])
    lp_ref_4 = lp_old_4 - 0.05
    grpo_ok = grpo_group_advantage_and_objective(
        r_hand, lp_new_4, lp_old_4, token_logp_ref=lp_ref_4, eps_clip=0.2, beta_kl=0.04, delta_std=0.0
    )
    grpo_tie = grpo_group_advantage_and_objective(
        np.ones(4), lp_new_4, lp_old_4, token_logp_ref=None, eps_clip=0.2, beta_kl=0.0
    )
    tie_kl = grpo_group_advantage_and_objective(
        np.ones(4), lp_new_4, lp_old_4, token_logp_ref=lp_ref_4, beta_kl=0.04
    )
    coll = grpo_zero_variance_collapse_sim(
        np.array([0.05, 0.20, 0.50, 0.80, 0.95]), group_size=8, n_trials=2000, seed=2026
    )
    res = {
        "hand_advantages": [round(float(x), 4) for x in grpo_ok["advantages"]],
        "hand_j_grpo": round(grpo_ok["j_grpo"], 6),
        "hand_mean_kl": round(grpo_ok["mean_kl"], 6),
        "hand_clipped_frac": round(grpo_ok["clipped_frac"], 4),
        "tie_zero_var_flag": grpo_tie["zero_variance_collapse"],
        "tie_with_kl_grad_norm": tie_kl["grad_l2_norm"],
        "tie_grad_norm": grpo_tie["grad_l2_norm"],
        "collapse_p05_g8": round(float(coll["analytic_collapse_prob"][0]), 4),
        "collapse_p50_g8": round(float(coll["analytic_collapse_prob"][2]), 4),
        "collapse_p95_g8": round(float(coll["analytic_collapse_prob"][4]), 4),
        "collapse_mc_max_err": round(coll["max_mc_err"], 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "GRPO 组相对优势与 Schulman k3 KL" if lang == "zh" else "GRPO group advantage & Schulman k3 KL",
                f"adv={res['hand_advantages']}, J_GRPO={res['hand_j_grpo']:.6f}, KL={res['hand_mean_kl']:.6f}, clipped={res['hand_clipped_frac']*100:.1f}%",
            )
        )
        print(
            format_trace_step(
                2,
                "零方差平局坍塌概率 P_collapse(p, G=8)" if lang == "zh" else "Zero-variance tie collapse P_collapse(p, G=8)",
                (
                    f"dL/dlogp: surrogate={res['tie_grad_norm']:.1f}, with KL={res['tie_with_kl_grad_norm']:.10f} (collapse={res['tie_zero_var_flag']}) | "
                    f"p=0.05/0.95 -> {res['collapse_p05_g8']*100:.2f}% vs p=0.50 -> {res['collapse_p50_g8']*100:.2f}% (MC err={res['collapse_mc_max_err']:.4f})"
                ),
            )
        )
    return res


def _run_e11_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rh_hack = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.0, beta_kl=0.001)
    rh_safe = audio_reward_hacking_sim(n_steps=90, lr=0.45, wer_weight=1.0, prosody_weight=0.8, beta_kl=0.025)
    res = {
        "hack_start_wer": round(rh_hack["start_wer"], 4),
        "hack_final_wer": round(rh_hack["final_wer"], 4),
        "hack_peak_mos": round(rh_hack["peak_mos"], 4),
        "hack_final_mos": round(rh_hack["final_mos"], 4),
        "hack_mos_drop": round(rh_hack["mos_drop_from_peak"], 4),
        "hack_final_drawl": round(rh_hack["final_u_drawl"], 3),
        "safe_final_wer": round(rh_safe["final_wer"], 4),
        "safe_final_mos": round(rh_safe["final_mos"], 4),
        "safe_final_drawl": round(rh_safe["final_u_drawl"], 3),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "WER-only weak-KL reward hacking [Stylized]", f"WER {res['hack_start_wer']:.4f} -> {res['hack_final_wer']:.4f}, yet sim_score peaks {res['hack_peak_mos']:.3f} then collapses to {res['hack_final_mos']:.3f} (-{res['hack_mos_drop']:.3f}, drawl={res['hack_final_drawl']:.3f})"))
            print(format_trace_step(2, "Multi-metric prosody guardrail (prosody_w=0.8, KL=0.025)", f"final WER={res['safe_final_wer']:.4f}, sim_score stays healthy at {res['safe_final_mos']:.3f} (drawl={res['safe_final_drawl']:.3f})"))
        else:
            print(format_trace_step(1, "单指标 WER 弱 KL 刷分崩塌 [风格化曲线]", f"WER 由 {res['hack_start_wer']:.4f} 压低至 {res['hack_final_wer']:.4f}，但模拟自然度分达峰 {res['hack_peak_mos']:.3f} 后跌落至 {res['hack_final_mos']:.3f}（拉长腔={res['hack_final_drawl']:.3f}）"))
            print(format_trace_step(2, "引入韵律护栏与强 KL（prosody_w=0.8, KL=0.025）", f"终态 WER={res['safe_final_wer']:.4f}，模拟自然度稳守 {res['safe_final_mos']:.3f}（拉长腔受控于 {res['safe_final_drawl']:.3f}）"))
    return res


def _run_e11_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    lp_old_g = np.zeros((2, 4), dtype=np.float64)
    lp_new_g = np.array([[1.20, -1.20, 0.0002, 0.0002], [-0.90, 0.90, -0.0002, -0.0002]], dtype=np.float64)
    gspo_hand = gspo_vs_grpo_moe_stability(lp_new_g, lp_old_g, np.array([1.0, 0.0]), eps_grpo=0.2, eps_gspo=4e-4)
    moe_mc = simulate_moe_routing_jitter_compare(group_size=8, seq_len=128, jitter_prob=0.10, seed=2026)
    res = {
        "hand_tok_ratio_max": round(gspo_hand["token_ratio_max"], 4),
        "hand_seq_ratio_max": round(gspo_hand["seq_ratio_max"], 6),
        "mc_tok_ratio_std": round(moe_mc["mean_token_ratio_std"], 4),
        "mc_seq_ratio_std": round(moe_mc["mean_seq_ratio_std"], 6),
        "mc_std_reduction_x": round(moe_mc["std_reduction_factor"], 1),
        "mc_max_tok_spike": round(moe_mc["max_token_ratio_spike"], 2),
        "mc_max_seq_spike": round(moe_mc["max_seq_ratio_spike"], 6),
        "grpo_clipped_frac": round(moe_mc["grpo_mean_clipped_frac"], 4),
        "gspo_clipped_frac": round(moe_mc["gspo_mean_clipped_frac"], 4),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "手算路由尖峰对消: Token 级 vs 序列级重要性比率" if lang == "zh" else "Hand routing-spike cancellation: token vs. sequence ratio",
                f"max token rho={res['hand_tok_ratio_max']:.4f} -> GSPO seq s_j={res['hand_seq_ratio_max']:.6f}",
            )
        )
        print(
            format_trace_step(
                2,
                "稀疏 MoE 128-token 蒙特卡洛稳定性对比" if lang == "zh" else "Sparse MoE 128-token MC stability comparison",
                (
                    f"ratio_std: GRPO={res['mc_tok_ratio_std']:.4f} -> GSPO={res['mc_seq_ratio_std']:.6f} "
                    f"({res['mc_std_reduction_x']:.1f}x tighter) | max spike: {res['mc_max_tok_spike']:.2f} vs {res['mc_max_seq_spike']:.4f}"
                ),
            )
        )
    return res


def _run_e11_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    eps = 1e-6
    e_mtr, e_tgt = _shared_ch11_rng_fixtures()["e14"]
    z_d = np.array([[0.8, 0.2, -0.4, 0.5, -0.9, 0.1]], dtype=np.float64)
    z_ref_d = np.zeros_like(z_d)
    g_fixed = np.array([[0.45, -0.20, 0.10, 0.30, -0.50, 0.05]], dtype=np.float64)
    diff_soft = diffro_gumbel_softmax_step(
        z_d, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
        gumbel_noise=g_fixed, straight_through=False,
    )
    num_gd = np.zeros_like(z_d)
    for v in range(z_d.shape[1]):
        zp, zm = z_d.copy(), z_d.copy()
        zp[0, v] += eps
        zm[0, v] -= eps
        num_gd[0, v] = (
            diffro_gumbel_softmax_step(
                zp, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
                gumbel_noise=g_fixed, straight_through=False,
            )["loss_total"]
            - diffro_gumbel_softmax_step(
                zm, e_mtr, e_tgt, t_g=0.8, ref_logits=z_ref_d, beta_kl=0.1,
                gumbel_noise=g_fixed, straight_through=False,
            )["loss_total"]
        ) / (2.0 * eps)
    bv = diffro_temperature_bias_variance(
        z_d, e_mtr, e_tgt, temps=(0.1, 0.3, 0.5, 1.0, 2.0, 4.0), n_mc=350, seed=2026
    )
    res = {
        "soft_grad_fd_max_err": float(np.max(np.abs(diff_soft["grad_z"] - num_gd))),
        "reinforce_var": round(bv["reinforce_var"], 5),
        "temp_sweep": {
            f"Tg_{r['t_g']:.1f}": {
                "soft_var": round(r["soft_var"], 5),
                "st_bias": round(r["st_bias_l2"], 5),
                "st_var": round(r["st_var"], 5),
                "st_cos": round(r["st_grad_cos"], 4),
                "soft_var_red_vs_rf": round(r["soft_var_reduction_vs_reinforce"], 2),
                "st_var_red_vs_rf": round(r["st_var_reduction_vs_reinforce"], 2),
            }
            for r in bv["rows"]
        },
    }
    if trace:
        print(
            format_trace_step(
                1,
                "DiffRO 软 Gumbel-Softmax 解析雅可比数值检验" if lang == "zh" else "DiffRO soft Gumbel-Softmax analytic Jacobian FD check",
                f"max_fd_err={res['soft_grad_fd_max_err']:.2e} | REINFORCE var={res['reinforce_var']:.5f}",
            )
        )
        t1 = res["temp_sweep"]["Tg_1.0"]
        t01 = res["temp_sweep"]["Tg_0.1"]
        print(
            format_trace_step(
                2,
                "温度 T_g 偏差-方差权衡 (0.1 vs 1.0)" if lang == "zh" else "Temperature T_g bias-variance tradeoff (0.1 vs. 1.0)",
                f"Tg=0.1: st_var={t01['st_var']:.4f}, cos={t01['st_cos']:.3f} | Tg=1.0: st_var={t1['st_var']:.4f} ({t1['st_var_red_vs_rf']:.2f}x vs RF), cos={t1['st_cos']:.3f}",
            )
        )
    return res


def _run_e11_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    dp_delta = _shared_ch11_rng_fixtures()["e15"]
    onset_err = np.array([0.0, 1.0, 3.0, 6.0], dtype=np.float64)
    bc_hit = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    tail_f = np.array([0.0, 1.0, 4.0, 8.0], dtype=np.float64)
    chatter = np.array([0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    lp_old_dp = np.full((4, 10), -1.8, dtype=np.float64)
    lp_new_dp = lp_old_dp + dp_delta
    w_mask = np.zeros((4, 10), dtype=np.float64)
    w_mask[:, 2:5] = 1.0
    dp_upd = duplexpo_fcdr_windowed_update(
        onset_err, bc_hit, tail_f, chatter, event_masks=(1.0, 0.0, 1.0),
        token_logp_new=lp_new_dp, token_logp_old=lp_old_dp, critical_window_mask=w_mask,
    )
    global_upd = duplexpo_fcdr_windowed_update(
        onset_err, bc_hit, tail_f, chatter, event_masks=(1.0, 0.0, 1.0),
        token_logp_new=lp_new_dp, token_logp_old=lp_old_dp, critical_window_mask=np.ones_like(w_mask),
        semantic_eval_mask=(w_mask == 0),
    )
    dp_par = duplexpo_pareto_sim(n_steps=50)
    res = {
        "r_fcd": [round(float(x), 4) for x in dp_upd["r_fcd"]],
        "adv_clipped": [round(float(x), 4) for x in dp_upd["advantages_clipped"]],
        "global_semantic_grad_max": global_upd["semantic_grad_leakage"],
        "semantic_eval_count": global_upd["semantic_eval_count"],
        "semantic_grad_leakage": dp_upd["semantic_grad_leakage"],
        "window_grad_norm": round(dp_upd["window_grad_norm"], 5),
        "naive_final_yield": round(dp_par["final_yield_naive"], 4),
        "naive_final_sem": round(dp_par["final_sem_naive"], 4),
        "duplexpo_final_yield": round(dp_par["final_yield_duplexpo"], 4),
        "duplexpo_final_sem": round(dp_par["final_sem_duplexpo"], 4),
        "reasoning_saved_pp": round(dp_par["reasoning_saved_pp"], 2),
    }
    if trace:
        def show_max(value: float | None) -> str:
            return "N/A" if value is None else f"{value:.6f}"

        print(
            format_trace_step(
                1,
                "FCDR 关键窗口的局部代理项偏导" if lang == "zh" else "Local FCDR surrogate derivatives",
                f"r_fcd={res['r_fcd']} | semantic_grad_leakage={show_max(res['semantic_grad_leakage'])} "
                f"(local surrogate), global={show_max(res['global_semantic_grad_max'])}, window_grad_norm={res['window_grad_norm']:.5f}",
            )
        )
        print(
            format_trace_step(
                2,
                "风格化帕累托轨迹: 朴素全局 RL vs DuplexPO" if lang == "zh" else "Stylized Pareto curve: Naive global RL vs. DuplexPO",
                f"Naive: yield={res['naive_final_yield']*100:.1f}%, sem={res['naive_final_sem']*100:.1f}% | DuplexPO: yield={res['duplexpo_final_yield']*100:.1f}%, sem={res['duplexpo_final_sem']*100:.1f}% (+{res['reasoning_saved_pp']:.2f} pp)",
            )
        )
    return res


def _run_e11_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    acc_m = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=np.float64)
    grd_m = np.array([0.92, 0.85, 0.78, 0.22, 0.18, 0.60, 0.30, 0.15], dtype=np.float64)
    fmt_m = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float64)
    mgrd = mgrd_rejection_and_distill_loop(acc_m, grd_m, fmt_m, grounding_threshold=0.65)
    res = {
        "n_naive_keep": mgrd["n_naive_keep"],
        "n_mgrd_keep": mgrd["n_mgrd_keep"],
        "n_surrogate_rejected": mgrd["n_surrogate_rejected"],
        "naive_mean_grounding": round(mgrd["naive_mean_grounding"], 4),
        "mgrd_mean_grounding": round(mgrd["mgrd_mean_grounding"], 4),
        "surrogate_adv_naive": round(mgrd["surrogate_mean_adv_naive"], 4),
        "surrogate_adv_mgrd": round(mgrd["surrogate_mean_adv_mgrd"], 4),
        "att_adv_mgrd": round(mgrd["att_mean_adv_mgrd"], 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "MGRD acoustic-grounding rejection gate (g >= 0.65)", f"kept: naive={res['n_naive_keep']} -> MGRD={res['n_mgrd_keep']} (rejected {res['n_surrogate_rejected']} text shortcuts; mean grounding {res['naive_mean_grounding']:.3f} -> {res['mgrd_mean_grounding']:.3f})"))
            print(format_trace_step(2, "Group advantage shift: text shortcuts vs grounded reasoning", f"shortcut adv flips {res['surrogate_adv_naive']:+.4f} -> {res['surrogate_adv_mgrd']:+.4f}, while grounded traces hold {res['att_adv_mgrd']:+.4f}"))
        else:
            print(format_trace_step(1, "MGRD 声学锚定拒绝筛选（g >= 0.65）", f"保留轨迹：朴素={res['n_naive_keep']} -> MGRD={res['n_mgrd_keep']}（剔除 {res['n_surrogate_rejected']} 条文本捷径，均值锚定 {res['naive_mean_grounding']:.3f} -> {res['mgrd_mean_grounding']:.3f}）"))
            print(format_trace_step(2, "组相对优势反转：压制文本捷径、奖励声学锚定", f"捷径优势由 {res['surrogate_adv_naive']:+.4f} 压为负值 {res['surrogate_adv_mgrd']:+.4f}，真实声学推理稳居 {res['att_adv_mgrd']:+.4f}"))
    return res


def _run_e11_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    m7_z0 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=1, zero_stage=0, act_checkpoint=True)
    m7_z2 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=4, zero_stage=2, act_checkpoint=True)
    m7_z3 = distributed_memory_budget(7.0, seq_len=8192, n_gpus=4, zero_stage=3, act_checkpoint=True)
    m7_lora = distributed_memory_budget(7.0, seq_len=8192, n_gpus=1, zero_stage=0, use_lora=True, act_checkpoint=True)
    m30_ep4 = distributed_memory_budget(
        30.0, seq_len=8192, n_layers=48, d_model=2048, n_gpus=8, zero_stage=2,
        ep_size=4, expert_param_frac=0.88, act_checkpoint=True,
    )
    res = {
        "7b_static_decimal_gb": round(m7_z0["static_decimal_gb_total"], 1),
        "7b_zero0_1gpu_gib": round(m7_z0["total_gib"], 2),
        "7b_zero2_4gpu_gib": round(m7_z2["total_gib"], 2),
        "7b_zero3_4gpu_gib": round(m7_z3["total_gib"], 2),
        "7b_lora_1gpu_gib": round(m7_lora["total_gib"], 2),
        "30b_moe_ep4_z2_8gpu_gib": round(m30_ep4["total_gib"], 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "7B dense single-GPU BF16+AdamW vs LoRA", f"static={res['7b_static_decimal_gb']:.1f} GB | 1xGPU ZeRO-0={res['7b_zero0_1gpu_gib']:.2f} GiB (>80 GiB OOM) vs LoRA={res['7b_lora_1gpu_gib']:.2f} GiB"))
            print(format_trace_step(2, "7B dense 4-GPU ZeRO sharding relief", f"4xGPU ZeRO-2={res['7b_zero2_4gpu_gib']:.2f} GiB/GPU -> ZeRO-3={res['7b_zero3_4gpu_gib']:.2f} GiB/GPU"))
            print(format_trace_step(3, "30B-A3B MoE 8-GPU EP=4 + ZeRO-2 budget", f"{res['30b_moe_ep4_z2_8gpu_gib']:.2f} GiB/GPU (fits comfortably on 80 GiB HBM)"))
        else:
            print(format_trace_step(1, "7B 稠密单卡 BF16+AdamW 全参 vs LoRA", f"静态权重+优化器={res['7b_static_decimal_gb']:.1f} GB | 单卡 ZeRO-0={res['7b_zero0_1gpu_gib']:.2f} GiB（超 80 GiB 墙）vs 单卡 LoRA={res['7b_lora_1gpu_gib']:.2f} GiB"))
            print(format_trace_step(2, "7B 稠密 4 卡 ZeRO 分片减压", f"4 卡 ZeRO-2={res['7b_zero2_4gpu_gib']:.2f} GiB/卡 -> ZeRO-3={res['7b_zero3_4gpu_gib']:.2f} GiB/卡"))
            print(format_trace_step(3, "30B-A3B MoE 8 卡 EP=4 + ZeRO-2 显存核算", f"单卡仅需 {res['30b_moe_ep4_z2_8gpu_gib']:.2f} GiB（稳落 80 GiB 显存预算内）"))
    return res


def _run_e11_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    gc = cross_modal_grad_clip_sim(seed=2026)
    res = {
        "init_loss": round(gc["init_loss"], 4),
        "unbalanced_diverged": gc["unbalanced_diverged"],
        "balanced_final_loss": round(gc["balanced_final_loss"], 4),
        "clipped_steps": gc["clipped_steps"],
        "max_llm_step_unbal": round(gc["max_llm_step_unbal"], 2),
        "max_llm_step_bal": round(gc["max_llm_step_bal"], 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Uniform high LR failure (initial loss -> explosion)", f"init_loss={res['init_loss']:.4f}, diverged={res['unbalanced_diverged']} (max LLM step={res['max_llm_step_unbal']:.2e})"))
            print(format_trace_step(2, "Differential LR + global grad-norm clipping", f"final_loss={res['balanced_final_loss']:.4f}, clipped={res['clipped_steps']}/40 steps, max LLM step={res['max_llm_step_bal']:.4f}"))
        else:
            print(format_trace_step(1, "跨模态统一高学习率失稳发散", f"初始损失={res['init_loss']:.4f}，发散={res['unbalanced_diverged']}（LLM 分支最大步长飙至 {res['max_llm_step_unbal']:.2e}）"))
            print(format_trace_step(2, "差异化学习率 + 全局梯度范数裁剪收敛", f"终态损失降至 {res['balanced_final_loss']:.4f}（触发裁剪 {res['clipped_steps']}/40 步，LLM 最大步长受控于 {res['max_llm_step_bal']:.4f}）"))
    return res


_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E12-01",
        aliases=("E10-01",),
        tier=1,
        title_zh="第 12–13 章 · 多模态指令微调、离线偏好优化与在线音频强化学习",
        title_en="Chapters 12–13: Multimodal SFT, Offline Preference & Online Audio RL",
        equations=("Eq. 12-2", "Eq. 12-3"),
        epistemic="exact",
        fn=_run_e11_01,
        section="§12.1.3",
        kernel="temperature_scaled_mix",
        try_it_zh="将 T_mix 设为 0.5 观察头部文本域集中度，或扫描 T_mix=1..10 查看熵 H(p) 单调趋近 ln(4)。",
        try_it_en="Set T_mix=0.5 to see head-domain concentration, or sweep T_mix=1..10 toward uniform entropy ln(4).",
    ),
    ExerciseSpec(
        id="E12-02",
        aliases=("E10-02",),
        tier=1,
        title_zh="“语音税”文本回放动力学与帕累托膝点",
        title_en="Voice-Tax Text-Replay Dynamics and the Pareto Knee",
        equations=("Eq. 12-4", "Eq. 12-5"),
        epistemic="stylized_model",
        fn=_run_e11_02,
        section="§12.1.3",
        kernel="voice_tax_replay_retention",
        try_it_zh="调节训练步数 n_steps（默认 1000）及速率参数 gamma_forget / gamma_restore / gamma_audio，观察零回放文本遗忘与帕累托膝点移动。",
        try_it_en="Sweep n_steps (default 1000) and rate parameters gamma_forget, gamma_restore, gamma_audio to track zero-replay forgetting and the Pareto knee.",
    ),
    ExerciseSpec(
        id="E12-03",
        aliases=("E10-03",),
        tier=1,
        title_zh="五大反遗忘防线的同场定量对照",
        title_en="Head-to-Head Comparison of Five Anti-Forgetting Defenses",
        equations=("Eq. 12-1",),
        epistemic="mechanistic_toy",
        fn=_run_e11_03,
        section="§12.1.2",
        kernel="molora_activation_distill_compare",
        try_it_zh="提高 lora_rank 从 2 到 4 并调低 salmonn_discount，对比 MoLoRA 与 SALMONN 音频拟合与文本漂移。",
        try_it_en="Raise lora_rank from 2 to 4 and vary salmonn_discount to compare audio fit vs. text KL drift.",
    ),
    ExerciseSpec(
        id="E12-04",
        aliases=("E10-04",),
        tier=1,
        title_zh="Emilia-Pipe 六阶段野生音频清洗漏斗审计",
        title_en="Six-Stage Emilia-Pipe Wild-Audio Curation Funnel",
        equations=("Eq. 12-6",),
        epistemic="mechanistic_toy",
        fn=_run_e11_04,
        section="§12.2.1",
        kernel="emilia_quality_funnel_sim",
        try_it_zh="将 max_wer 从 0.25 收紧至 0.15，检查留存时长下降与噪声污染率改善的边际收益。",
        try_it_en="Tighten max_wer from 0.25 to 0.15 and compare retained-hour drop vs. contamination reduction.",
    ),
    ExerciseSpec(
        id="E12-05",
        aliases=("E10-05",),
        tier=1,
        title_zh="DNSMOS 质量门槛的产出率-纯度帕累托扫描",
        title_en="DNSMOS Quality Threshold Yield-Precision Pareto Sweep",
        equations=("Eq. 12-6",),
        epistemic="mechanistic_toy",
        fn=_run_e11_05,
        section="§12.2.1",
        kernel="emilia_threshold_sweep",
        try_it_zh="在 [2.8, 3.4] 加密扫描 DNSMOS 门槛，找到纯度 > 95% 且产出损失最小的甜点区间。",
        try_it_en="Densify the DNSMOS sweep across [2.8, 3.4] to locate the >95% precision yield sweet spot.",
    ),
    ExerciseSpec(
        id="E12-06",
        aliases=("E10-06",),
        tier=2,
        title_zh="多流掩码交叉熵（Moshi 降权与 MiMo 阶段切换）",
        title_en="Multi-Stream Masked Cross-Entropy (Moshi Weighting & MiMo Stages)",
        equations=("Eq. 12-7",),
        epistemic="exact",
        fn=_run_e11_06,
        section="§12.2.2",
        kernel="multistream_ce_loss_masked",
        try_it_zh="将 alpha_sem 从 10.0 改为 1.0，观察语义码本在 8 路 RVQ 中的梯度权重份额如何骤降至 12.5%。",
        try_it_en="Change alpha_sem from 10.0 to 1.0 and watch semantic RVQ-0 gradient share plunge to 12.5%.",
    ),
    ExerciseSpec(
        id="E12-07",
        aliases=("E10-07",),
        tier=2,
        title_zh="Lhotse 动态分桶与 FlashAttention varlen 序列打包",
        title_en="Lhotse Dynamic Bucketing vs. FlashAttention varlen Packing",
        equations=("Eq. 12-8",),
        epistemic="exact",
        fn=_run_e11_07,
        section="§12.2.3",
        kernel="lhotse_dynamic_bucket_and_varlen",
        try_it_zh="将 pack_context_tokens 从 2048 提升到 4096，验证 varlen 利用率逼近 99% 且跨样本注意力泄漏恒为 0。",
        try_it_en="Increase pack_context_tokens to 4096 to verify ~99% utilization with exact 0.0 cross-doc leakage.",
    ),
    ExerciseSpec(
        id="E12-08",
        aliases=("E10-08",),
        tier=2,
        title_zh="DPO 手算算例、解析梯度检验与音频时长偏差陷阱",
        title_en="DPO Hand Derivation, Gradient Check, and Audio Duration Bias",
        equations=("Eq. 12-9", "Eq. 12-10"),
        epistemic="exact",
        fn=_run_e11_08,
        section="§12.3.1",
        kernel="dpo_loss_and_grad, dpo_duration_bias_demo",
        try_it_zh="调节温度 beta（默认 0.2）与序列长度 len_w / len_l（如都设为 120），验证等长时原始序列似然差不再偏向短语音。",
        try_it_en="Tune beta (default 0.2) and sequence lengths len_w / len_l (e.g., both 120) to verify raw sequence likelihood stops favoring short clips.",
    ),
    ExerciseSpec(
        id="E12-09",
        aliases=("E10-09",),
        tier=2,
        title_zh="SimPO 长度归一化奖励与精确缩放不变性",
        title_en="SimPO Length Normalization and Exact Scale Invariance",
        equations=("Eq. 12-11",),
        epistemic="exact",
        fn=_run_e11_09,
        section="§12.3.2",
        kernel="simpo_loss_and_grad",
        try_it_zh="把目标边界 gamma 从 0.3 提到 1.0，观察无参考 SimPO 的梯度幅值与边际压力变化。",
        try_it_en="Raise target margin gamma from 0.3 to 1.0 and inspect reference-free SimPO loss and gradients.",
    ),
    ExerciseSpec(
        id="E12-10",
        aliases=("E10-10",),
        tier=2,
        title_zh="KTO 非成对偏好优化与前景理论损失厌恶梯度",
        title_en="KTO Unpaired Preference Optimization and Loss-Aversion Gradients",
        equations=("Eq. 12-12",),
        epistemic="exact",
        fn=_run_e11_10,
        section="§12.3.2",
        kernel="kto_loss_and_grad",
        try_it_zh="令 lambda_u=1.0 对称权重，对比负样本惩罚下降幅度及损失厌恶权重对不平衡反馈的作用。",
        try_it_en="Set symmetric lambda_u=1.0 and compare undesirable penalty vs. prospect-theory loss aversion.",
    ),
    ExerciseSpec(
        id="E13-01",
        aliases=("E10-11",),
        tier=3,
        title_zh="GRPO 组相对优势、Schulman KL 与零方差平局坍塌",
        title_en="GRPO Group Advantages, Schulman KL, and Zero-Variance Collapse",
        equations=("Eq. 13-4", "Eq. 13-5", "Eq. 13-6"),
        epistemic="exact",
        fn=_run_e11_11,
        section="§13.2.1",
        kernel="grpo_group_advantage_and_objective, grpo_zero_variance_collapse_sim",
        try_it_zh="调节组大小 group_size（默认 8，如增至 16）、裁剪上限 eps_clip 与 KL 系数 beta_kl，观察极难/极易样本的零方差坍塌率与目标值变化。",
        try_it_en="Sweep group_size (default 8, e.g. 16), eps_clip, and beta_kl to see tie-collapse drop at p=0.05/0.95 and inspect GRPO objective shifts.",
    ),
    ExerciseSpec(
        id="E13-02",
        aliases=("E10-12",),
        tier=3,
        title_zh="音频 RL 中的 WER 单指标 reward hacking 与韵律护栏",
        title_en="WER-Only Reward Hacking vs. Multi-Metric Prosody Guardrails",
        equations=("Eq. 13-7",),
        epistemic="stylized_model",
        fn=_run_e11_12,
        section="§13.2.1",
        kernel="audio_reward_hacking_sim",
        try_it_zh="把 prosody_weight 从 0.0 渐增到 0.2、0.5、0.8，定位防止“机械拉长腔”模拟自然度分塌方的最小护栏权重。",
        try_it_en="Sweep prosody_weight across 0.0, 0.2, 0.5, 0.8 to locate the minimum guardrail against robotic drawl.",
    ),
    ExerciseSpec(
        id="E13-03",
        aliases=("E10-13",),
        tier=3,
        title_zh="GSPO 序列级重要性比率对抗 MoE 专家路由抖动",
        title_en="GSPO Sequence-Level Ratios vs. Sparse MoE Routing Jitter",
        equations=("Eq. 13-8", "Eq. 13-9"),
        epistemic="mechanistic_toy",
        fn=_run_e11_13,
        section="§13.2.2",
        kernel="gspo_vs_grpo_moe_stability, simulate_moe_routing_jitter_compare",
        try_it_zh="把 seq_len 从 128 增加到 512，验证 GSPO 序列比率标准差按 1/sqrt(T) 进一步收紧。",
        try_it_en="Increase seq_len from 128 to 512 to verify GSPO sequence-ratio std tightens as 1/sqrt(T).",
    ),
    ExerciseSpec(
        id="E13-04",
        aliases=("E10-14",),
        tier=3,
        title_zh="DiffRO 直通 Gumbel-Softmax 解析梯度与温度权衡",
        title_en="DiffRO Straight-Through Gumbel-Softmax Gradients and Temperature Sweep",
        equations=("Eq. 13-10", "Eq. 13-11"),
        epistemic="exact",
        fn=_run_e11_14,
        section="§13.2.3",
        kernel="diffro_gumbel_softmax_step, diffro_temperature_bias_variance",
        try_it_zh="观察 T_g=0.1 与 T_g=1.0 的方差比与余弦相似度，体会退火策略从 T_g=2->0.5 的必要性。",
        try_it_en="Compare T_g=0.1 vs. T_g=1.0 variance and cosine alignment to see why annealing T_g works.",
    ),
    ExerciseSpec(
        id="E13-05",
        aliases=("E10-15",),
        tier=4,
        title_zh="★ DuplexPO 关键窗口 FCDR 零语义泄漏与帕累托前沿",
        title_en="★ DuplexPO Critical-Window FCDR and Zero Semantic Gradient Leakage",
        equations=("Eq. 13-12", "Eq. 13-13"),
        epistemic="exact",
        fn=_run_e11_15,
        section="§13.3.1",
        kernel="duplexpo_fcdr_windowed_update, duplexpo_pareto_sim",
        try_it_zh="保留原 w_mask，固定 semantic_eval_mask=(w_mask == 0)，再将 critical_window_mask 设为全 1。比较原窗外位置的偏导。若不固定评估位置，补集为空，结果为 None。",
        try_it_en="Keep the original w_mask and fix semantic_eval_mask=(w_mask == 0). Set critical_window_mask to all ones and compare derivatives at the original outside positions. Without the fixed mask the complement is empty, giving None.",
    ),
    ExerciseSpec(
        id="E13-06",
        aliases=("E10-16",),
        tier=4,
        title_zh="★ MGRD 声学锚定拒绝筛选与文本捷径优势压制",
        title_en="★ MGRD Acoustic-Grounded Rejection and Shortcut Advantage Suppression",
        equations=("Eq. 13-14",),
        epistemic="exact",
        fn=_run_e11_16,
        section="§13.3.2",
        kernel="mgrd_rejection_and_distill_loop",
        try_it_zh="提高 lam_ground 从 0.60 到 1.20，观察文本捷径样本的相对优势如何进一步跌入负值区。",
        try_it_en="Raise lam_ground from 0.60 to 1.20 and watch text-shortcut advantage turn strongly negative.",
    ),
    ExerciseSpec(
        id="E13-07",
        aliases=("E10-17",),
        tier=4,
        title_zh="★ 7B 稠密与 30B-A3B MoE 的 BF16 分布式显存总账",
        title_en="★ 7B Dense and 30B-A3B MoE BF16 Distributed VRAM Budgets",
        equations=("Eq. 13-15",),
        epistemic="exact",
        fn=_run_e11_17,
        section="§13.3.4",
        kernel="distributed_memory_budget",
        try_it_zh="关闭 act_checkpoint=False，查看 8192 长度下激活显存暴涨是否瞬间撑爆单卡 80 GiB HBM。",
        try_it_en="Disable act_checkpoint=False to see 8192-token activation VRAM blow past an 80 GiB GPU.",
    ),
    ExerciseSpec(
        id="E13-08",
        aliases=("E10-18",),
        tier=4,
        title_zh="★ 跨模态差异化学习率与全局梯度范数裁剪稳定分析",
        title_en="★ Differential Cross-Modal Learning Rates and Global Gradient Clipping",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e11_18,
        section="§13.3.4",
        kernel="cross_modal_grad_clip_sim",
        try_it_zh="将 lr_llm 提升至 0.02（大于 2/h_llm=0.0111），验证预训练 LLM 陡峭曲率分支立即失稳发散。",
        try_it_en="Raise lr_llm to 0.02 (> 2/h_llm = 0.0111) to observe immediate divergence in the steep LLM block.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch10",
        title_zh="第 12–13 章 · 多模态指令微调、离线偏好优化与在线音频强化学习",
        title_en="Chapters 12–13: Multimodal SFT, Offline Preference & Online Audio RL",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Execute E10-01..E10-18 deterministically on CPU (<= 0.5 s) and return summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
