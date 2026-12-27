"""Chapter 7 runnable zero-GPU experiments E07-01 through E07-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments --list
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments --exercise E07-01 --trace
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
import sys
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch07.core.clap_infonce_ser import (
    clap_infonce_loss_and_grad,
    clap_zeroshot_classify,
    extract_prosody_features,
    mgrd_acoustic_grounding_filter,
    sed_vs_tagging_probe,
    ser_cross_corpus_shift_demo,
    simulate_acoustic_attention_decay,
    simulate_audio_cot_inverted_scaling,
    temporal_order_blindness_probe,
    text_shortcut_conflict_probe,
    transient_counting_under_pooling,
)
from codes.chapters.ch07.core.interp_probing_patching import (
    build_toy_audio_llm_circuit,
    causal_activation_patching,
    evaluate_layer_probing,
    generate_hierarchical_layer_activations,
    latent_lens_semantic_mismatch,
    logit_lens_trajectory,
    sae_hallucination_steering_demo,
    sarsteer_safe_ablated_projection,
)
from codes.chapters.ch07.examples.generate_ch07_audio import SAMPLE_RATE, synthesize_all_tracks


@lru_cache(maxsize=1)
def _cached_tracks() -> dict[str, np.ndarray]:
    """Synthesize Chapter 7 diagnostic audio tracks once per process."""
    return synthesize_all_tracks()


# ---------------------------------------------------------------------------
# Individual exercise runners (E07-01 .. E07-16)
# ---------------------------------------------------------------------------


def _run_e07_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-01 [T1]: Symmetric CLAP InfoNCE B=3 hard-negative batch (S_ii=0.85, S_ij=0.55, T=0.10) & 4x4 orthogonal limit."""
    paper = clap_infonce_loss_and_grad(np.eye(2), np.array([[.8, .6], [.6, .8]]), temperature=.5)
    if trace:
        print("题面" if lang == "zh" else "Worked example", "B=2, T=0.5",
              f"audio→text={paper['loss_a2t']:.6f}, text→audio={paper['loss_t2a']:.6f}")
    # Exact unit vectors in R^6 realizing equicorrelated S_ii = 0.85 and S_{i!=j} = 0.55:
    # Let u_i in R^3 be orthonormal; set a_i = [alpha * e_i, sqrt(1 - alpha^2)] and
    # t_i = [beta * e_i + gamma * (1_3 - e_i), delta] with exact inner products 0.85 and 0.55.
    # Simpler exact construction: Gram-factor a_i = I_3 padded with 0, and t_i in R^4 with
    # t_i[j] = 0.85 if i==j else 0.55, impossible if norm>1; instead split symmetric positive-definite:
    # Base 3x3 equicorrelated Gram G with G_ii=1, G_{i!=j}=rho; choose audio = G^{1/2} padded, text = cos(phi)*audio + sin(phi)*orth!
    # With rho = 0.55 / 0.85 = 11/17 in ( -1/2, 1 ), G is strictly PD! Then <a_i, t_i> = 0.85*1 = 0.85,
    # and <a_i, t_j> = 0.85 * (11/17) = 0.55 identically!
    rho = 0.55 / 0.85
    g3 = (1.0 - rho) * np.eye(3, dtype=np.float64) + rho * np.ones((3, 3), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(g3)
    x3 = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T  # unit rows with <x_i, x_j> = rho
    a3 = np.hstack([x3, np.zeros((3, 3), dtype=np.float64)])
    sin_phi = math.sqrt(1.0 - 0.85 ** 2)
    t3 = np.hstack([0.85 * x3, sin_phi * np.eye(3, dtype=np.float64)])
    res3 = clap_infonce_loss_and_grad(a3, t3, temperature=0.10)
    p_pos = 1.0 / (1.0 + 2.0 * math.exp(-3.0))

    # Orthogonal 4x4 batch: S = 0 -> exact loss = ln(4)
    a4 = np.hstack([np.eye(4), np.zeros((4, 4))])
    t4 = np.hstack([np.zeros((4, 4)), np.eye(4)])
    res4_orth = clap_infonce_loss_and_grad(a4, t4, temperature=0.07)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "3x3 hard-negative cosine similarity S (T=0.10)", np.round(res3["similarity"], 4)))
            print(format_trace_step(2, "3x3 symmetric InfoNCE & batch estimate", f"p_pos={p_pos:.6f}, loss={res3['loss']:.6f}, sym_diff={abs(res3['loss_a2t']-res3['loss_t2a']):.2e}, batch_estimate={res3['mi_lower_bound_nats']:.6f} nats"))
            print(format_trace_step(3, "4x4 orthogonal limit S=0 vs ln(4)", f"loss={res4_orth['loss']:.6f}, exact ln(4)={math.log(4.0):.6f}, err={abs(res4_orth['loss']-math.log(4.0)):.2e}"))
        else:
            print(format_trace_step(1, "3x3 难负例余弦相似度矩阵 S (T=0.10)", np.round(res3["similarity"], 4)))
            print(format_trace_step(2, "3x3 对称 InfoNCE 损失与单批估计", f"p_pos={p_pos:.6f}, loss={res3['loss']:.6f}, 对称差={abs(res3['loss_a2t']-res3['loss_t2a']):.2e}, 单批估计={res3['mi_lower_bound_nats']:.6f} nats"))
            print(format_trace_step(3, "4x4 正交退化极限 S=0 对比 ln(4)", f"loss={res4_orth['loss']:.6f}, 精确 ln(4)={math.log(4.0):.6f}, 误差={abs(res4_orth['loss']-math.log(4.0)):.2e}"))

    return {
        "batch2_loss_a2t": round(paper["loss_a2t"], 6),
        "batch2_loss_t2a": round(paper["loss_t2a"], 6),
        "batch2_loss": round(paper["loss"], 6),
        "batch2_mi_estimate_nats": round(paper["mi_lower_bound_nats"], 6),
        "batch3_p_pos": round(p_pos, 6),
        "batch3_loss": round(float(res3["loss"]), 6),
        "batch3_symmetry_diff": abs(float(res3["loss_a2t"]) - float(res3["loss_t2a"])),
        "batch3_mi_lb_nats": round(float(res3["mi_lower_bound_nats"]), 6),
        "orth4_loss": round(float(res4_orth["loss"]), 6),
        "exact_ln4": round(math.log(4.0), 6),
        "orth4_limit_err": abs(float(res4_orth["loss"]) - math.log(4.0)),
    }


def _run_e07_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-02 [T3]: CLAP analytical gradient vs. central finite difference & temperature sweep."""
    rng = np.random.default_rng(2026)
    a_g = rng.standard_normal((5, 6))
    t_g = rng.standard_normal((5, 6))
    temp = 0.07
    an = clap_infonce_loss_and_grad(a_g, t_g, temperature=temp)
    eps = 1e-6
    num_ga = np.zeros_like(a_g)
    for i in range(a_g.shape[0]):
        for j in range(a_g.shape[1]):
            ap, am = a_g.copy(), a_g.copy()
            ap[i, j] += eps
            am[i, j] -= eps
            num_ga[i, j] = (
                clap_infonce_loss_and_grad(ap, t_g, temperature=temp)["loss"]
                - clap_infonce_loss_and_grad(am, t_g, temperature=temp)["loss"]
            ) / (2.0 * eps)
    num_gt = (
        clap_infonce_loss_and_grad(a_g, t_g, temperature=temp + eps)["loss"]
        - clap_infonce_loss_and_grad(a_g, t_g, temperature=temp - eps)["loss"]
    ) / (2.0 * eps)
    a_al = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    t_al = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    l_sharp = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.02)["loss"]
    l_mid = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.07)["loss"]
    l_flat = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.50)["loss"]

    grad_audio_max_err = float(np.max(np.abs(an["grad_audio"] - num_ga)))
    grad_temp_err = abs(float(an["grad_temperature"]) - float(num_gt))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Analytical vs FD audio gradient (5x6)", f"max_err={grad_audio_max_err:.3e}", shape=a_g.shape))
            print(format_trace_step(2, "Analytical vs FD temperature grad (T=0.07)", f"err={grad_temp_err:.3e}"))
            print(format_trace_step(3, "Aligned-batch temperature sharpness sweep", f"T=0.02->{l_sharp:.6f}, T=0.07->{l_mid:.6f}, T=0.50->{l_flat:.6f}"))
        else:
            print(format_trace_step(1, "音频嵌入超球面解析梯度对比有限差分 (5x6)", f"最大误差={grad_audio_max_err:.3e}", shape=a_g.shape))
            print(format_trace_step(2, "温度标量解析梯度误差 (T=0.07)", f"误差={grad_temp_err:.3e}"))
            print(format_trace_step(3, "对齐批温度锐度扫参", f"T=0.02->{l_sharp:.6f}, T=0.07->{l_mid:.6f}, T=0.50->{l_flat:.6f}"))

    return {
        "grad_audio_max_err": grad_audio_max_err,
        "grad_temp_err": grad_temp_err,
        "loss_T002": round(float(l_sharp), 6),
        "loss_T007": round(float(l_mid), 6),
        "loss_T050": round(float(l_flat), 6),
    }


def _run_e07_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-03 [T3]: Zero-shot audio-text retrieval & 6-class acoustic scene classification."""
    # Advance PRNG identically past E07-02 draws so standalone --exercise E07-03 matches textbook values.
    rng = np.random.default_rng(2026)
    _ = rng.standard_normal((5, 6))
    _ = rng.standard_normal((5, 6))
    _ = rng.standard_normal((4, 4))
    _ = rng.standard_normal((4, 4))

    concepts = ["alarm", "rain", "chime", "speech", "bark", "siren"]
    q_c, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    text_proto = q_c[:, :6].T.copy()
    text_proto[5] = 0.85 * text_proto[5] + 0.35 * text_proto[0]  # siren shares acoustic cue with alarm
    audio_clips = text_proto + 0.18 * rng.standard_normal((6, 12))
    zs = clap_zeroshot_classify(audio_clips, text_proto, concepts, temperature=0.07)
    ret = clap_infonce_loss_and_grad(audio_clips, text_proto, temperature=0.07)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "6 concept prototypes (alarm<->siren correlated)", concepts, shape=text_proto.shape))
            print(format_trace_step(2, "Zero-shot predictions & Recall@1", f"preds={zs['pred_labels']}, R@1(a2t)={ret['r1_a2t']:.4f}, R@1(t2a)={ret['r1_t2a']:.4f}"))
            print(format_trace_step(3, "Per-clip cosine top1-top2 margins", np.round(zs["top1_margins"], 4)))
        else:
            print(format_trace_step(1, "6 类声学概念原型（警报与警笛含共享分量）", concepts, shape=text_proto.shape))
            print(format_trace_step(2, "零样本预测与双向 Recall@1", f"预测={zs['pred_labels']}, R@1(a2t)={ret['r1_a2t']:.4f}, R@1(t2a)={ret['r1_t2a']:.4f}"))
            print(format_trace_step(3, "逐片段 Top1-Top2 余弦边距", np.round(zs["top1_margins"], 4)))

    return {
        "top1_acc": round(float(np.mean(zs["pred_ids"] == np.arange(6))), 4),
        "r1_a2t": round(float(ret["r1_a2t"]), 4),
        "r1_t2a": round(float(ret["r1_t2a"]), 4),
        "min_cosine_margin": round(float(np.min(zs["top1_margins"])), 4),
        "mean_cosine_margin": round(float(np.mean(zs["top1_margins"])), 4),
    }


def _run_e07_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-04 [T1]: Clip-level Audio Tagging (mAP) vs. Frame-level SED onset/offset IoU."""
    gt_frames = np.zeros((6, 40), dtype=np.int64)
    gt_frames[0, 6:14] = 1
    gt_frames[1, 18:28] = 1
    gt_frames[2, 24:30] = 1
    gt_frames[3, 4:10] = 1
    pred_scores = np.where(gt_frames == 1, 0.85, 0.12)
    sed = sed_vs_tagging_probe(pred_scores, gt_frames, threshold=0.5)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Ground-truth event grid (4 pos clips + 2 neg clips)", f"active frames={int(gt_frames.sum())}/{gt_frames.size}", shape=gt_frames.shape))
            print(format_trace_step(2, "Clip-level tagging AP vs frame-level SED", f"clip_AP={sed['clip_tagging_ap']:.4f}, SED_F1={sed['sed_frame_f1']:.4f}, SED_IoU={sed['sed_frame_iou']:.4f}"))
            print(format_trace_step(3, "Global max-pooled broadcast collapse", f"pooled_F1={sed['pooled_frame_f1']:.4f}, pooled_IoU={sed['pooled_frame_iou']:.4f}"))
        else:
            print(format_trace_step(1, "真实事件帧网格（4 条正样本 + 2 条负样本）", f"活跃帧={int(gt_frames.sum())}/{gt_frames.size}", shape=gt_frames.shape))
            print(format_trace_step(2, "片段标签 AP 对比帧级 SED", f"clip_AP={sed['clip_tagging_ap']:.4f}, SED_F1={sed['sed_frame_f1']:.4f}, SED_IoU={sed['sed_frame_iou']:.4f}"))
            print(format_trace_step(3, "全局最大池化广播回填的定位塌陷", f"pooled_F1={sed['pooled_frame_f1']:.4f}, pooled_IoU={sed['pooled_frame_iou']:.4f}"))

    return {
        "clip_tagging_ap": round(sed["clip_tagging_ap"], 4),
        "sed_frame_f1": round(sed["sed_frame_f1"], 4),
        "sed_frame_iou": round(sed["sed_frame_iou"], 4),
        "pooled_frame_f1": round(sed["pooled_frame_f1"], 4),
        "pooled_frame_iou": round(sed["pooled_frame_iou"], 4),
    }


def _run_e07_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-05 [T3]: Temporal ordering blindness (A->B vs B->A) on ch07_temporal_order_ab_vs_ba.wav."""
    ab_ba = _cached_tracks()["ch07_temporal_order_ab_vs_ba.wav"]
    half = ab_ba.size // 2
    t_probe = temporal_order_blindness_probe(ab_ba[:half], ab_ba[half:], sample_rate=SAMPLE_RATE)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Split 2.40 s clip into Half 1 (A->B) & Half 2 (B->A)", f"{half} samples each @ {SAMPLE_RATE} Hz"))
            print(format_trace_step(2, "Global mean-pooled vs frame-sequence cosine", f"pooled_cos={t_probe['pooled_cosine']:.6f} (blind!), temporal_cos={t_probe['temporal_cosine']:.4f}"))
            print(format_trace_step(3, "Low-band minus high-band energy centroid delay", f"AB={t_probe['ab_band_delay_s']:+.4f} s, BA={t_probe['ba_band_delay_s']:+.4f} s"))
        else:
            print(format_trace_step(1, "切分 2.40 s 音轨为前半段 (A->B) 与后半段 (B->A)", f"各 {half} 采样点 @ {SAMPLE_RATE} Hz"))
            print(format_trace_step(2, "全局均值池化 vs 逐帧时序余弦", f"pooled_cos={t_probe['pooled_cosine']:.6f}（完全失明）, temporal_cos={t_probe['temporal_cosine']:.4f}"))
            print(format_trace_step(3, "低频风铃减高频警报能量质心时差", f"AB={t_probe['ab_band_delay_s']:+.4f} s, BA={t_probe['ba_band_delay_s']:+.4f} s"))

    return {
        "pooled_cosine": round(t_probe["pooled_cosine"], 6),
        "temporal_cosine": round(t_probe["temporal_cosine"], 4),
        "ab_band_delay_s": round(t_probe["ab_band_delay_s"], 4),
        "ba_band_delay_s": round(t_probe["ba_band_delay_s"], 4),
    }


def _run_e07_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-06 [T1]: Rapid repeated transient counting under pooling (100 Hz -> 3 Hz)."""
    cnt = transient_counting_under_pooling(
        n_events=5, event_spacing_ms=110.0, pulse_width_ms=35.0,
        base_hz=100.0, pool_rates_hz=(100.0, 50.0, 12.5, 3.0),
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "5 Gaussian transient pulses", "spacing=110.0 ms, FWHM=35.0 ms, base=100 Hz"))
            print(format_trace_step(2, "Detected peaks across pooling rates", cnt["counted_by_rate"]))
        else:
            print(format_trace_step(1, "5 个高速重复瞬态脉冲", "间隔=110.0 ms, 脉宽=35.0 ms, 基频=100 Hz"))
            print(format_trace_step(2, "各降采样帧率下检出峰值个数", cnt["counted_by_rate"]))

    return {
        "ground_truth": cnt["ground_truth_events"],
        "counts": cnt["counted_by_rate"],
    }


def _run_e07_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-07 [T3]: Acoustic prosody extraction on the 3 synthesized Ch07 SER tracks."""
    tracks = _cached_tracks()
    p_exc = extract_prosody_features(tracks["ch07_ser_excited_fast.wav"], sample_rate=SAMPLE_RATE)
    p_calm = extract_prosody_features(tracks["ch07_ser_calm_slow.wav"], sample_rate=SAMPLE_RATE)
    p_hes = extract_prosody_features(tracks["ch07_ser_hesitant_pause.wav"], sample_rate=SAMPLE_RATE)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Excited/Fast track", f"f0={p_exc['f0_mean_hz']:.2f} Hz, rate={p_exc['speaking_rate_hz']:.2f} Hz, pause={p_exc['pause_ratio']:.3f}, centroid={p_exc['spectral_centroid_hz']:.1f} Hz"))
            print(format_trace_step(2, "Calm/Slow track", f"f0={p_calm['f0_mean_hz']:.2f} Hz, rate={p_calm['speaking_rate_hz']:.2f} Hz, pause={p_calm['pause_ratio']:.3f}, centroid={p_calm['spectral_centroid_hz']:.1f} Hz"))
            print(format_trace_step(3, "Hesitant/Pause track", f"f0={p_hes['f0_mean_hz']:.2f} Hz, pause={p_hes['pause_ratio']:.3f}, jitter={p_hes['jitter_rel']:.4f}"))
        else:
            print(format_trace_step(1, "高唤醒激动音轨", f"f0={p_exc['f0_mean_hz']:.2f} Hz, 语速={p_exc['speaking_rate_hz']:.2f} Hz, 停顿={p_exc['pause_ratio']:.3f}, 谱质心={p_exc['spectral_centroid_hz']:.1f} Hz"))
            print(format_trace_step(2, "低唤醒平静音轨", f"f0={p_calm['f0_mean_hz']:.2f} Hz, 语速={p_calm['speaking_rate_hz']:.2f} Hz, 停顿={p_calm['pause_ratio']:.3f}, 谱质心={p_calm['spectral_centroid_hz']:.1f} Hz"))
            print(format_trace_step(3, "犹豫停顿音轨", f"f0={p_hes['f0_mean_hz']:.2f} Hz, 停顿={p_hes['pause_ratio']:.3f}, 微抖动={p_hes['jitter_rel']:.4f}"))

    return {
        "excited_f0_mean_hz": round(p_exc["f0_mean_hz"], 2),
        "excited_rate_hz": round(p_exc["speaking_rate_hz"], 2),
        "excited_pause": round(p_exc["pause_ratio"], 3),
        "excited_centroid_hz": round(p_exc["spectral_centroid_hz"], 1),
        "calm_f0_mean_hz": round(p_calm["f0_mean_hz"], 2),
        "calm_rate_hz": round(p_calm["speaking_rate_hz"], 2),
        "calm_pause": round(p_calm["pause_ratio"], 3),
        "calm_centroid_hz": round(p_calm["spectral_centroid_hz"], 1),
        "hesitant_f0_mean_hz": round(p_hes["f0_mean_hz"], 2),
        "hesitant_pause": round(p_hes["pause_ratio"], 3),
        "hesitant_jitter": round(p_hes["jitter_rel"], 4),
    }


def _run_e07_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-08 [T3]: SER WA vs UA & cross-corpus speaker/channel domain shift + z-norm recovery."""
    xc = ser_cross_corpus_shift_demo(seed=2026)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "In-domain SER (imbalanced 180/60/45/45)", f"WA={xc['in_domain_wa']:.4f}, UA={xc['in_domain_ua']:.4f}"))
            print(format_trace_step(2, "Raw cross-corpus transfer (domain shift)", f"WA={xc['raw_transfer_wa']:.4f}, UA={xc['raw_transfer_ua']:.4f}"))
            print(format_trace_step(3, "Per-corpus z-normalized transfer", f"WA={xc['znorm_transfer_wa']:.4f}, UA={xc['znorm_transfer_ua']:.4f} (+{(xc['znorm_transfer_ua']-xc['raw_transfer_ua'])*100:.1f} pp UA)"))
        else:
            print(format_trace_step(1, "域内 SER（不平衡 180/60/45/45）", f"WA={xc['in_domain_wa']:.4f}, UA={xc['in_domain_ua']:.4f}"))
            print(format_trace_step(2, "原始跨语料直接迁移（域偏移塌陷）", f"WA={xc['raw_transfer_wa']:.4f}, UA={xc['raw_transfer_ua']:.4f}"))
            print(format_trace_step(3, "说话人/语料 z-norm 修复后迁移", f"WA={xc['znorm_transfer_wa']:.4f}, UA={xc['znorm_transfer_ua']:.4f} (UA +{100*(xc['znorm_transfer_ua']-xc['raw_transfer_ua']):.1f} pp)"))

    return {
        "in_domain_wa": round(float(xc["in_domain_wa"]), 4),
        "in_domain_ua": round(float(xc["in_domain_ua"]), 4),
        "raw_transfer_wa": round(float(xc["raw_transfer_wa"]), 4),
        "raw_transfer_ua": round(float(xc["raw_transfer_ua"]), 4),
        "znorm_transfer_wa": round(float(xc["znorm_transfer_wa"]), 4),
        "znorm_transfer_ua": round(float(xc["znorm_transfer_ua"]), 4),
    }


def _run_e07_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-09 [T1]: Lexical-shortcut sarcasm conflict ("Great job!" spoken angrily)."""
    za = np.array([2.4, -0.8, 0.2], dtype=np.float64)   # acoustic tone strongly angry/sarcastic
    zl = np.array([-1.0, 3.0, 0.1], dtype=np.float64)   # transcript text strongly happy
    sc_probe = text_shortcut_conflict_probe(za, zl, alpha_grid=(0.0, 0.35, 0.50, 0.70, 1.0))

    if trace:
        pred_summary = ", ".join(f"alpha={k}->{v}" for k, v in sc_probe["preds_by_alpha"].items())
        if lang == "en":
            print(format_trace_step(1, "Acoustic logits [angry, happy, neutral]", za))
            print(format_trace_step(2, "Lexical logits [angry, happy, neutral]", zl))
            print(format_trace_step(3, "Eq. (7-6) critical lexical-flip threshold alpha*", f"3.2 / (3.2 + 4.0) = {sc_probe['critical_alpha_star']:.4f}"))
            print(format_trace_step(4, "Predicted class across fusion weights", f"{pred_summary} (flips to lexical shortcut once alpha > alpha*)"))
        else:
            print(format_trace_step(1, "声学韵律 logits [愤怒反讽, 开心, 中性]", za))
            print(format_trace_step(2, "文本字面 logits [愤怒反讽, 开心, 中性]", zl))
            print(format_trace_step(3, "式(7-6) 临界翻转权重 alpha*", f"3.2 / (3.2 + 4.0) = {sc_probe['critical_alpha_star']:.4f}"))
            print(format_trace_step(4, "不同融合权重下的预测类别", f"{pred_summary}（权重跨过 alpha* 即被字面捷径劫持）"))

    return {
        "true_acoustic_cls": sc_probe["true_acoustic_cls"],
        "lexical_shortcut_cls": sc_probe["lexical_shortcut_cls"],
        "critical_alpha_star": round(float(sc_probe["critical_alpha_star"]), 4),
        "pred_at_alpha_035": sc_probe["preds_by_alpha"]["0.35"],
        "pred_at_alpha_050": sc_probe["preds_by_alpha"]["0.50"],
        "pred_at_alpha_070": sc_probe["preds_by_alpha"]["0.70"],
    }


def _run_e07_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-10 [T2]: Acoustic-attention mass decay across CoT lengths."""
    cot_grid = [0, 20, 60, 120, 250, 500]
    decay = simulate_acoustic_attention_decay(
        cot_grid, n_audio_tokens=200, cross_modal_logit_gap=1.6, self_echo_drift=0.004
    )

    if trace:
        for idx, (ln, ma, fa) in enumerate(zip(cot_grid, decay["mean_audio_attn"], decay["final_audio_attn"]), start=1):
            lbl = f"L={ln} tokens" if lang == "en" else f"思维链长度 L={ln}"
            print(format_trace_step(idx, lbl, f"mean_audio_attn={ma:.4f}, final_step_attn={fa:.4f}"))

    return {
        "lengths": cot_grid,
        "mean_audio_attn": [round(float(v), 4) for v in decay["mean_audio_attn"]],
        "final_audio_attn": [round(float(v), 4) for v in decay["final_audio_attn"]],
    }


def _run_e07_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-11 [T2]: Inverted Scaling (naive Textual Surrogate CoT) vs. MGRD Positive Scaling."""
    grid = [0, 20, 40, 60, 100, 200, 400]
    inv = simulate_audio_cot_inverted_scaling(
        grid,
        n_audio_tokens=200,
        cross_modal_logit_gap=1.6,
        self_echo_drift=0.004,
    )

    if trace:
        for idx, (ln, an_v, am_v) in enumerate(zip(grid, inv["acc_naive"], inv["acc_mgrd"]), start=1):
            if lang == "en":
                print(format_trace_step(idx, f"CoT length L={ln}", f"naive_acc={an_v:.4f}, mgrd_acc={am_v:.4f}, gap={am_v-an_v:+.4f}"))
            else:
                print(format_trace_step(idx, f"思维链长度 L={ln}", f"朴素 CoT={an_v:.4f}，MGRD={am_v:.4f}，差距={am_v-an_v:+.4f}"))

    return {
        "naive_peak_length": inv["naive_peak_length"],
        "naive_peak_acc": round(float(inv["naive_peak_acc"]), 4),
        "naive_acc_at_400": round(float(inv["naive_end_acc"]), 4),
        "mgrd_acc_at_400": round(float(inv["mgrd_end_acc"]), 4),
        "inverted_drop": round(float(inv["naive_peak_acc"]) - float(inv["naive_end_acc"]), 4),
        "mgrd_gain_over_naive_at_400": round(float(inv["mgrd_end_acc"]) - float(inv["naive_end_acc"]), 4),
    }


def _run_e07_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-12 [T2]: Conceptual MGRD acoustic-grounding trace filter."""
    corr = np.array([True] * 12 + [False] * 8)
    grd = np.array([
        0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82,  # grounded correct (7)
        0.21, 0.34, 0.18, 0.42, 0.29,              # textual surrogate shortcuts (5)
        0.30, 0.45, 0.22, 0.68, 0.15, 0.51, 0.27, 0.38,  # wrong (8)
    ])
    flt = mgrd_acoustic_grounding_filter(corr, grd, grounding_threshold=0.65)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "20 candidate traces (12 correct, 8 wrong)", f"naive keeps {flt['n_naive_keep']}/20, mean_grounding={flt['naive_mean_grounding']:.4f}"))
            print(format_trace_step(2, "MGRD dual gate (correct & g >= 0.65)", f"keeps {flt['n_mgrd_keep']}/20, filters {flt['n_surrogate_filtered']} lucky shortcuts, mean_grounding={flt['mgrd_mean_grounding']:.4f}"))
        else:
            print(format_trace_step(1, "20 条候选推理轨迹（12 对 8 错）", f"朴素保留 {flt['n_naive_keep']}/20，均值声学锚定={flt['naive_mean_grounding']:.4f}"))
            print(format_trace_step(2, "MGRD 双门控（答对且 g >= 0.65）", f"保留 {flt['n_mgrd_keep']}/20，剔除 {flt['n_surrogate_filtered']} 条文本捷径，均值锚定升至 {flt['mgrd_mean_grounding']:.4f}"))

    return {
        "n_total": flt["n_total"],
        "n_naive_keep": flt["n_naive_keep"],
        "n_mgrd_keep": flt["n_mgrd_keep"],
        "n_surrogate_filtered": flt["n_surrogate_filtered"],
        "naive_mean_grounding": round(float(flt["naive_mean_grounding"]), 4),
        "mgrd_mean_grounding": round(float(flt["mgrd_mean_grounding"]), 4),
    }


def _run_e07_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-13 [T4]: 12-layer Ridge linear probing across 5 attributes + deep speaker re-emergence."""
    syn_l = generate_hierarchical_layer_activations(n_samples=240, n_layers=12, dim=24, seed=2026)
    curves = evaluate_layer_probing(syn_l["layers"], syn_l["labels"], n_classes=4, reg_lambda=0.5)
    spk = curves["speaker"]

    if trace:
        zh_names = {
            "acoustic": "声学特征探针",
            "prosody": "韵律特征探针",
            "phonetic": "音素特征探针",
            "semantic": "语义特征探针",
            "speaker": "说话人特征探针",
        }
        for idx, attr in enumerate(("acoustic", "prosody", "phonetic", "semantic", "speaker"), start=1):
            pk = int(np.argmax(curves[attr])) + 1
            if lang == "en":
                print(format_trace_step(idx, f"{attr} probe", f"peak=L{pk} ({max(curves[attr]):.4f}), L1={curves[attr][0]:.3f}, L7={curves[attr][6]:.3f}, L12={curves[attr][11]:.3f}"))
            else:
                print(format_trace_step(idx, zh_names[attr], f"峰值=第 {pk} 层 ({max(curves[attr]):.4f})，L1={curves[attr][0]:.3f}，L7={curves[attr][6]:.3f}，L12={curves[attr][11]:.3f}"))

    return {
        "acoustic_peak_layer": int(np.argmax(curves["acoustic"])) + 1,
        "prosody_peak_layer": int(np.argmax(curves["prosody"])) + 1,
        "phonetic_peak_layer": int(np.argmax(curves["phonetic"])) + 1,
        "semantic_peak_layer": int(np.argmax(curves["semantic"])) + 1,
        "speaker_l1_l7_l12": [round(spk[0], 4), round(spk[6], 4), round(spk[11], 4)],
        "speaker_reemerges": bool(spk[11] > spk[6] + 0.15),
    }


def _run_e07_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-14 [T4]: Logit Lens convergence & LatentLens sound-hallucination semantic mismatch."""
    wu = np.eye(6, dtype=np.float64) * 2.5
    h_traj = np.array([
        [0.1, 0.8, 0.5, 0.4, 0.3, 0.2],
        [0.4, 0.7, 0.4, 0.3, 0.2, 0.2],
        [0.9, 0.5, 0.3, 0.2, 0.1, 0.1],
        [1.5, 0.3, 0.2, 0.1, 0.1, 0.1],
        [2.2, 0.2, 0.1, 0.1, 0.0, 0.0],
        [3.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    ll = logit_lens_trajectory(h_traj, wu)
    attn_w = np.array([0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02])
    frame_concepts = np.zeros((8, 4), dtype=np.float64)
    frame_concepts[:, 3] = 0.70
    frame_concepts[:, 0] = 0.10
    frame_concepts[:, 1] = 0.10
    frame_concepts[:, 2] = 0.10
    frame_concepts[2:5] = np.array([0.88, 0.04, 0.04, 0.04])
    true_mask = np.array([False, False, True, True, True, False, False, False])
    dec_halluc = np.array([0.08, 0.07, 0.80, 0.05])
    lat_mm = latent_lens_semantic_mismatch(attn_w, frame_concepts, dec_halluc, true_mask)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Logit Lens top-1 token trajectory (L1->L6)", [int(v) for v in ll["top1_ids"]]))
            print(format_trace_step(2, "Logit Lens KL(p_final || p_l)", np.round(ll["kl_to_final"], 4)))
            print(format_trace_step(3, "LatentLens sound hallucination audit", f"true_attn_mass={lat_mm['attended_true_mass']:.4f} (looked right!), align_cos={lat_mm['semantic_alignment_cos']:.4f}, JSD={lat_mm['semantic_mismatch_jsd']:.4f}"))
        else:
            print(format_trace_step(1, "Logit Lens 逐层 Top-1 预测轨迹 (L1->L6)", [int(v) for v in ll["top1_ids"]]))
            print(format_trace_step(2, "Logit Lens 逐层收敛 KL(p_final || p_l)", np.round(ll["kl_to_final"], 4)))
            print(format_trace_step(3, "LatentLens 声音幻觉诊断", f"真实帧注意力={lat_mm['attended_true_mass']:.4f}（看对了位置！）, 语义对齐余弦={lat_mm['semantic_alignment_cos']:.4f}, JSD={lat_mm['semantic_mismatch_jsd']:.4f}"))

    return {
        "logit_lens_top1_ids": [int(v) for v in ll["top1_ids"]],
        "logit_lens_kl_l1_to_l6": [round(float(ll["kl_to_final"][0]), 4), round(float(ll["kl_to_final"][-1]), 6)],
        "attended_true_mass": round(lat_mm["attended_true_mass"], 4),
        "semantic_alignment_cos": round(lat_mm["semantic_alignment_cos"], 4),
        "semantic_mismatch_jsd": round(lat_mm["semantic_mismatch_jsd"], 4),
    }


def _run_e07_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-15 [T4]: Causal Activation Patching Indirect Effect IE(l) + degenerate zero check."""
    circuit = build_toy_audio_llm_circuit(n_layers=6, dim=12, seed=2026)
    x_prompt = np.zeros(12, dtype=np.float64)
    x_prompt[2] = 0.3
    x_clean = np.zeros(12, dtype=np.float64)
    x_clean[0] = 1.0
    x_corrupt = np.zeros(12, dtype=np.float64)
    x_corrupt[1] = 1.0
    patch = causal_activation_patching(circuit, x_prompt, x_clean, x_corrupt)
    degen = causal_activation_patching(circuit, x_prompt, x_clean, x_clean)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Clean vs corrupt logit-diff baseline", f"m_clean={patch['m_clean']:.4f}, m_corrupt={patch['m_corrupt']:.4f}"))
            print(format_trace_step(2, "Normalized cumulative IE(l) across layers 1..6", [round(float(v), 4) for v in patch["ie_norm_by_layer"]]))
            print(format_trace_step(3, "Localized critical layer & degenerate check", f"critical=Layer {int(patch['critical_layer'])+1}, clean==corrupt max|IE|={float(np.max(np.abs(degen['ie_by_layer']))):.1f}"))
        else:
            print(format_trace_step(1, "洁净与污染音频对数几率差基线", f"m_clean={patch['m_clean']:.4f}, m_corrupt={patch['m_corrupt']:.4f}"))
            print(format_trace_step(2, "L1..L6 归一化累积间接效应 IE(l)", [round(float(v), 4) for v in patch["ie_norm_by_layer"]]))
            print(format_trace_step(3, "因果瓶颈层定位与退化零效应核验", f"关键层=第 {int(patch['critical_layer'])+1} 层, clean==corrupt max|IE|={float(np.max(np.abs(degen['ie_by_layer']))):.1f}"))

    return {
        "m_clean": round(float(patch["m_clean"]), 4),
        "m_corrupt": round(float(patch["m_corrupt"]), 4),
        "ie_norm_by_layer": [round(float(v), 4) for v in patch["ie_norm_by_layer"]],
        "critical_layer_1idx": int(patch["critical_layer"]) + 1,
        "degenerate_max_ie": float(np.max(np.abs(degen["ie_by_layer"]))),
    }


def _run_e07_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E07-16 [T4]: AudioSAE L1 dictionary learning, hallucination clamping & SARSteer projection."""
    sae_demo = sae_hallucination_steering_demo(seed=2026)
    safe_basis = np.eye(8, 3, dtype=np.float64)
    v_refusal = np.array([0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    h_benign = np.array([1.2, 0.8, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    h_harmful = np.array([0.1, 0.1, 0.0, -0.3, 0.4, 0.2, 0.0, 0.0], dtype=np.float64)
    sar = sarsteer_safe_ablated_projection(h_harmful, h_benign, v_refusal, safe_basis, eta=1.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Overcomplete AudioSAE (d=8 -> d_sae=20, 160 Adam steps)", f"R2={sae_demo['r2']:.4f}, L0={sae_demo['l0_mean']:.3f}, MCC={sae_demo['mcc']:.4f}"))
            print(format_trace_step(2, "Hallucination clamping (scale=-0.15)", f"halluc {sae_demo['halluc_before']:.3f} -> {sae_demo['halluc_after']:.3f} (-{sae_demo['halluc_rel_reduction']*100:.1f}%), clean {sae_demo['clean_before']:.3f} -> {sae_demo['clean_after']:.3f}"))
            print(format_trace_step(3, "SARSteer orthogonal refusal projection", f"naive_safe_drift={sar['naive_benign_safe_drift']:.4f} -> sar_drift={sar['sar_benign_safe_drift']:.2e}"))
        else:
            print(format_trace_step(1, "过完备 AudioSAE 训练 (d=8 -> d_sae=20, 160 步 Adam)", f"R2={sae_demo['r2']:.4f}, L0={sae_demo['l0_mean']:.3f}, MCC={sae_demo['mcc']:.4f}"))
            print(format_trace_step(2, "幻觉潜在特征钳制 (scale=-0.15)", f"幻觉率 {sae_demo['halluc_before']:.3f} -> {sae_demo['halluc_after']:.3f} (-{sae_demo['halluc_rel_reduction']*100:.1f}%), 正常语音 {sae_demo['clean_before']:.3f} -> {sae_demo['clean_after']:.3f}"))
            print(format_trace_step(3, "SARSteer 安全子空间正交消融投影", f"朴素漂移={sar['naive_benign_safe_drift']:.4f} -> SARSteer漂移={sar['sar_benign_safe_drift']:.2e}"))

    return {
        "sae_r2": round(float(sae_demo["r2"]), 4),
        "sae_l0_mean": round(float(sae_demo["l0_mean"]), 3),
        "sae_mcc": round(float(sae_demo["mcc"]), 4),
        "halluc_before": round(float(sae_demo["halluc_before"]), 3),
        "halluc_after": round(float(sae_demo["halluc_after"]), 3),
        "halluc_rel_reduction": round(float(sae_demo["halluc_rel_reduction"]), 4),
        "clean_before": round(float(sae_demo["clean_before"]), 3),
        "clean_after": round(float(sae_demo["clean_after"]), 3),
        "sar_naive_safe_drift": round(float(sar["naive_benign_safe_drift"]), 4),
        "sar_ablated_safe_drift": round(float(sar["sar_benign_safe_drift"]), 6),
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (16 Chapter 7 exercises, aligned with §7.6.3)
# ---------------------------------------------------------------------------

_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E07-01",
        tier=1,
        title_zh="CLAP 对称 InfoNCE 手算与正交退化极限",
        title_en="Hand-Calculable CLAP Symmetric InfoNCE and the Orthogonal Limit",
        equations=("Eq. 7-1",),
        epistemic="exact",
        section="§7.1.1",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="将温度参数 temperature 从 0.10 调小至 0.05 或调大至 0.50，观察对称 InfoNCE 损失与互信息下界如何变化。",
        try_it_en="Sweep temperature (e.g., 0.05 to 0.50 vs. default 0.10) and watch symmetric InfoNCE loss and MI lower bound shift.",
        fn=_run_e07_01,
    ),
    ExerciseSpec(
        id="E07-02",
        tier=3,
        title_zh="CLAP 超球面解析梯度核验与温度锐度扫参",
        title_en="CLAP Hyperspherical Analytic Gradient Audit and Temperature Sweep",
        equations=("Eq. 7-2",),
        epistemic="exact",
        section="§7.1.1",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="检验解析梯度与原向量的内积是否严格为 0（纯切向旋转）。",
        try_it_en="Verify dot(grad_audio, a_hat) == 0 (pure hypersphere tangent rotation).",
        fn=_run_e07_02,
    ),
    ExerciseSpec(
        id="E07-03",
        tier=3,
        title_zh="零样本六类声学概念检索与近义混淆边距",
        title_en="Zero-Shot Six-Class Acoustic Retrieval and Confusable Margins",
        equations=("Eq. 7-3",),
        epistemic="mechanistic_toy",
        section="§7.1.1",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="将警笛与警报的耦合系数从 0.35 调至 0.70，观察最小余弦边距何时反转误判。",
        try_it_en="Increase siren-alarm prototype coupling from 0.35 to 0.70 to trigger top-1 flip.",
        fn=_run_e07_03,
    ),
    ExerciseSpec(
        id="E07-04",
        tier=1,
        title_zh="片段级音频标签 mAP 与帧级事件检测 SED 的割裂",
        title_en="Clip-Level Audio Tagging mAP vs. Framewise SED Localization",
        equations=("§7.1.2",),
        epistemic="exact",
        section="§7.1.2",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="将正样本活跃帧缩窄为 2 帧，观察全局池化 IoU 如何跌至个位数百分比。",
        try_it_en="Shrink positive spans to 2 frames and see global-pooled IoU collapse below 10%.",
        fn=_run_e07_04,
    ),
    ExerciseSpec(
        id="E07-05",
        tier=3,
        title_zh="时序顺序盲诊断（A->B 对比 B->A）",
        title_en="Temporal Order Blindness Diagnostic (A->B vs. B->A)",
        equations=("Eq. 7-4",),
        epistemic="exact",
        section="§7.2.3",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="配合 --guide 盲听 ch07_temporal_order_ab_vs_ba.wav，对照 pooled_cosine≈1.0。",
        try_it_en="Listen to ch07_temporal_order_ab_vs_ba.wav and contrast with pooled_cosine ~ 1.0.",
        fn=_run_e07_05,
    ),
    ExerciseSpec(
        id="E07-06",
        tier=1,
        title_zh="高速重复瞬态脉冲在低帧率池化下的计数塌陷",
        title_en="Rapid Transient Pulse Counting Collapse Under Downsampling",
        equations=("§7.2.3",),
        epistemic="exact",
        section="§7.2.3",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="把脉冲间隔从 110 ms 缩到 60 ms，看 12.5 Hz 帧率是否也开始漏数。",
        try_it_en="Shorten pulse spacing from 110 ms to 60 ms and test when 12.5 Hz starts under-counting.",
        fn=_run_e07_06,
    ),
    ExerciseSpec(
        id="E07-07",
        tier=3,
        title_zh="三段受控 SER 试听音轨的声学韵律物理量提取",
        title_en="Physical Prosody Extraction on Three Controlled SER Clips",
        equations=("Eq. 7-5",),
        epistemic="exact",
        section="§7.3.1",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="调整 silence_rel_db 从 -18 dB 到 -30 dB，观察 hesitant 停顿占比变化。",
        try_it_en="Change silence_rel_db from -18 dB to -30 dB and track hesitant pause_ratio.",
        fn=_run_e07_07,
    ),
    ExerciseSpec(
        id="E07-08",
        tier=3,
        title_zh="SER 类别不平衡下的跨语料偏移与说话人 z-norm 修复",
        title_en="SER Class Imbalance, Cross-Corpus Domain Shift, and z-Norm Repair",
        equations=("§7.3.3",),
        epistemic="mechanistic_toy",
        section="§7.3.3",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="观察中性类占优时 WA 为何虚高而 UA 暴露跨语料真实崩溃。",
        try_it_en="Observe how majority neutral class inflates WA while UA exposes cross-corpus drop.",
        fn=_run_e07_08,
    ),
    ExerciseSpec(
        id="E07-09",
        tier=1,
        title_zh="反讽语音中文本捷径翻转的临界权重阈值",
        title_en="Critical Lexical-Shortcut Flip Threshold Under Sarcasm Conflict",
        equations=("Eq. 7-6",),
        epistemic="exact",
        section="§7.3.3",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="将文本开心 logit 从 3.0 提到 5.0，验证临界阈值 alpha* 进一步左移。",
        try_it_en="Raise lexical happy logit from 3.0 to 5.0 and verify alpha* shifts even lower.",
        fn=_run_e07_09,
    ),
    ExerciseSpec(
        id="E07-10",
        tier=2,
        title_zh="长声学思维链中的音频注意力质量衰减",
        title_en="Acoustic-Attention Mass Decay Across Audio-CoT Lengths",
        equations=("Eq. 7-7",),
        epistemic="stylized_model",
        section="§7.4.2",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="把音频 token 数从 200 增至 800，观察长思维链失忆点如何右移。",
        try_it_en="Increase n_audio_tokens from 200 to 800 and observe how attention decay shifts.",
        fn=_run_e07_10,
    ),
    ExerciseSpec(
        id="E07-11",
        tier=2,
        title_zh="朴素长思维链倒置扩展对比 MGRD 正向扩展",
        title_en="Naive CoT Inverted Scaling vs. MGRD Positive Scaling",
        equations=("Eq. 7-7", "Eq. 7-8"),
        epistemic="stylized_model",
        section="§7.4.2",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="降低 mgrd_grounding_floor 至 0.40，观察 MGRD 曲线何时退化为倒 U 形。",
        try_it_en="Lower mgrd_grounding_floor to 0.40 to see when MGRD regresses to inverted scaling.",
        fn=_run_e07_11,
    ),
    ExerciseSpec(
        id="E07-12",
        tier=2,
        title_zh="概念级 MGRD 声学锚定轨迹过滤器",
        title_en="Conceptual MGRD Acoustic-Grounding Trace Filter",
        equations=("§7.4.3",),
        epistemic="exact",
        section="§7.4.3",
        kernel="ch07/core/clap_infonce_ser.py",
        try_it_zh="提高 grounding_threshold 至 0.80，权衡轨迹召回率与平均声学锚定纯度。",
        try_it_en="Raise grounding_threshold to 0.80 to trade trace yield for higher grounding purity.",
        fn=_run_e07_12,
    ),
    ExerciseSpec(
        id="E07-13",
        tier=4,
        title_zh="12 层岭回归线性探针与深层说话人重现",
        title_en="Twelve-Layer Ridge Linear Probing and Deep Speaker Re-Emergence",
        equations=("Eq. 7-9",),
        epistemic="mechanistic_toy",
        section="§7.5.1",
        kernel="ch07/core/interp_probing_patching.py",
        try_it_zh="增大 reg_lambda 从 0.5 到 50.0，观察欠拟合如何抹平浅层声学峰。",
        try_it_en="Increase reg_lambda from 0.5 to 50.0 and observe probe underfitting across layers.",
        fn=_run_e07_13,
    ),
    ExerciseSpec(
        id="E07-14",
        tier=4,
        title_zh="Logit Lens 深度收敛与 LatentLens 声音幻觉诊断",
        title_en="Logit Lens Depth Convergence and LatentLens Hallucination Mismatch",
        equations=("Eq. 7-10",),
        epistemic="exact",
        section="§7.5.2",
        kernel="ch07/core/interp_probing_patching.py",
        try_it_zh="将 dec_halluc 换成真实警报分布 [0.85, 0.05, 0.05, 0.05]，观察 JSD 骤降。",
        try_it_en="Replace dec_halluc with alarm-aligned [0.85, 0.05, 0.05, 0.05] and watch JSD drop.",
        fn=_run_e07_14,
    ),
    ExerciseSpec(
        id="E07-15",
        tier=4,
        title_zh="因果激活修补与精确间接效应 IE(l) 定位",
        title_en="Causal Activation Patching and Indirect Effect IE(l)",
        equations=("Eq. 7-11",),
        epistemic="mechanistic_toy",
        section="§7.5.3",
        kernel="ch07/core/interp_probing_patching.py",
        try_it_zh="查看 marginal_ie = IE(l) - IE(l-1)，体会为何层间差分比累积值更精准定位写入层。",
        try_it_en="Inspect marginal_ie = IE(l) - IE(l-1) to pinpoint the exact audio write layer.",
        fn=_run_e07_15,
    ),
    ExerciseSpec(
        id="E07-16",
        tier=4,
        title_zh="AudioSAE 幻觉特征钳制与 SARSteer 正交安全投影",
        title_en="AudioSAE Hallucination Clamping and SARSteer Orthogonal Projection",
        equations=("Eq. 7-12", "Eq. 7-13"),
        epistemic="mechanistic_toy",
        section="§7.5.4",
        kernel="ch07/core/interp_probing_patching.py",
        try_it_zh="调整 SARSteer 干预步长 eta（0.1–3.0，默认 1.0），对比朴素引导漂移与安全子空间正交投影的零漂移保护。",
        try_it_en="Sweep SARSteer steering strength eta (0.1-3.0, default 1.0) to contrast naive benign drift vs. orthogonal zero-drift projection.",
        fn=_run_e07_16,
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch07",
        title_zh="第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性",
        title_en="Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Execute E07-01..E07-16 deterministically on CPU (< 0.5 s) and return summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified CLI entry point delegating to codes.chapters.ch00.cli_runner."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
