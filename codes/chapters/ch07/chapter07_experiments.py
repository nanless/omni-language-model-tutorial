"""Chapter 7 runnable zero-GPU experiments E07-01 through E07-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch07.chapter07_experiments
"""
from __future__ import annotations

import math

import numpy as np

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


def run_all_experiments() -> dict[str, dict]:
    """Execute E07-01..E07-16 deterministically on CPU (< 0.5 s) and return summaries."""
    out: dict[str, dict] = {}
    rng = np.random.default_rng(2026)

    # -----------------------------------------------------------------------
    # Section 7.1: CLAP Contrastive Alignment & Foundational Perception
    # -----------------------------------------------------------------------

    # E07-01: Symmetric CLAP InfoNCE 2x2 hand-calculable toy & 4x4 orthogonal limit ln(B)
    a2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    t2 = np.array([[0.8, 0.6], [0.6, 0.8]], dtype=np.float64)
    res2 = clap_infonce_loss_and_grad(a2, t2, temperature=0.5)
    # Orthogonal 4x4 batch: S = 0 -> exact loss = ln(4)
    a4 = np.hstack([np.eye(4), np.zeros((4, 4))])
    t4 = np.hstack([np.zeros((4, 4)), np.eye(4)])
    res4_orth = clap_infonce_loss_and_grad(a4, t4, temperature=0.07)
    out["E07-01"] = {
        "toy2_loss": round(float(res2["loss"]), 6),
        "toy2_symmetry_diff": abs(float(res2["loss_a2t"]) - float(res2["loss_t2a"])),
        "toy2_mi_lb_nats": round(float(res2["mi_lower_bound_nats"]), 6),
        "orth4_loss": round(float(res4_orth["loss"]), 6),
        "exact_ln4": round(math.log(4.0), 6),
        "orth4_limit_err": abs(float(res4_orth["loss"]) - math.log(4.0)),
    }

    # E07-02: CLAP analytical gradient vs. central finite difference & temperature sweep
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
    # Aligned batch temperature sharpness comparison
    a_al = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    t_al = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    l_sharp = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.02)["loss"]
    l_mid = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.07)["loss"]
    l_flat = clap_infonce_loss_and_grad(a_al, t_al, temperature=0.50)["loss"]
    out["E07-02"] = {
        "grad_audio_max_err": float(np.max(np.abs(an["grad_audio"] - num_ga))),
        "grad_temp_err": abs(float(an["grad_temperature"]) - float(num_gt)),
        "loss_T002": round(float(l_sharp), 6),
        "loss_T007": round(float(l_mid), 6),
        "loss_T050": round(float(l_flat), 6),
    }

    # E07-03: Zero-shot audio-text retrieval & 6-class acoustic scene classification
    concepts = ["alarm", "rain", "chime", "speech", "bark", "siren"]
    # 6 orthogonal concept axes + mild cross-concept acoustic correlation (alarm <-> siren)
    q_c, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    text_proto = q_c[:, :6].T.copy()
    text_proto[5] = 0.85 * text_proto[5] + 0.35 * text_proto[0]  # siren shares acoustic cue with alarm
    audio_clips = text_proto + 0.18 * rng.standard_normal((6, 12))
    zs = clap_zeroshot_classify(audio_clips, text_proto, concepts, temperature=0.07)
    ret = clap_infonce_loss_and_grad(audio_clips, text_proto, temperature=0.07)
    out["E07-03"] = {
        "top1_acc": round(float(np.mean(zs["pred_ids"] == np.arange(6))), 4),
        "r1_a2t": round(float(ret["r1_a2t"]), 4),
        "r1_t2a": round(float(ret["r1_t2a"]), 4),
        "min_cosine_margin": round(float(np.min(zs["top1_margins"])), 4),
        "mean_cosine_margin": round(float(np.mean(zs["top1_margins"])), 4),
    }

    # E07-04: Clip-level Audio Tagging (mAP) vs. Frame-level SED onset/offset IoU
    gt_frames = np.zeros((6, 40), dtype=np.int64)
    gt_frames[0, 6:14] = 1
    gt_frames[1, 18:28] = 1
    gt_frames[2, 24:30] = 1
    gt_frames[3, 4:10] = 1
    # Clips 4 and 5 are negative clips (no event)
    pred_scores = np.where(gt_frames == 1, 0.85, 0.12)
    sed = sed_vs_tagging_probe(pred_scores, gt_frames, threshold=0.5)
    out["E07-04"] = {
        "clip_tagging_ap": round(sed["clip_tagging_ap"], 4),
        "sed_frame_f1": round(sed["sed_frame_f1"], 4),
        "sed_frame_iou": round(sed["sed_frame_iou"], 4),
        "pooled_frame_f1": round(sed["pooled_frame_f1"], 4),
        "pooled_frame_iou": round(sed["pooled_frame_iou"], 4),
    }

    # -----------------------------------------------------------------------
    # Section 7.2: LALMs, Temporal Ordering Blindness & Event Counting
    # -----------------------------------------------------------------------
    tracks = synthesize_all_tracks()

    # E07-05: Temporal ordering blindness (A->B vs B->A) on ch07_temporal_order_ab_vs_ba.wav
    ab_ba = tracks["ch07_temporal_order_ab_vs_ba.wav"]
    half = ab_ba.size // 2
    t_probe = temporal_order_blindness_probe(ab_ba[:half], ab_ba[half:], sample_rate=SAMPLE_RATE)
    out["E07-05"] = {
        "pooled_cosine": round(t_probe["pooled_cosine"], 6),
        "temporal_cosine": round(t_probe["temporal_cosine"], 4),
        "ab_band_delay_s": round(t_probe["ab_band_delay_s"], 4),
        "ba_band_delay_s": round(t_probe["ba_band_delay_s"], 4),
    }

    # E07-06: Rapid repeated transient counting under pooling (100 Hz -> 3 Hz)
    cnt = transient_counting_under_pooling(
        n_events=5, event_spacing_ms=110.0, pulse_width_ms=35.0,
        base_hz=100.0, pool_rates_hz=(100.0, 50.0, 12.5, 3.0),
    )
    out["E07-06"] = {
        "ground_truth": cnt["ground_truth_events"],
        "counts": cnt["counted_by_rate"],
    }

    # -----------------------------------------------------------------------
    # Section 7.3: Speech Emotion Recognition (SER) & Paralinguistics
    # -----------------------------------------------------------------------

    # E07-07: Acoustic prosody extraction on the 3 synthesized Ch07 SER tracks
    p_exc = extract_prosody_features(tracks["ch07_ser_excited_fast.wav"], sample_rate=SAMPLE_RATE)
    p_calm = extract_prosody_features(tracks["ch07_ser_calm_slow.wav"], sample_rate=SAMPLE_RATE)
    p_hes = extract_prosody_features(tracks["ch07_ser_hesitant_pause.wav"], sample_rate=SAMPLE_RATE)
    out["E07-07"] = {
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

    # E07-08: SER WA vs UA & cross-corpus speaker/channel domain shift + z-norm recovery
    xc = ser_cross_corpus_shift_demo(seed=2026)
    out["E07-08"] = {
        "in_domain_wa": round(float(xc["in_domain_wa"]), 4),
        "in_domain_ua": round(float(xc["in_domain_ua"]), 4),
        "raw_transfer_wa": round(float(xc["raw_transfer_wa"]), 4),
        "raw_transfer_ua": round(float(xc["raw_transfer_ua"]), 4),
        "znorm_transfer_wa": round(float(xc["znorm_transfer_wa"]), 4),
        "znorm_transfer_ua": round(float(xc["znorm_transfer_ua"]), 4),
    }

    # E07-09: Lexical-shortcut sarcasm conflict ("Great job!" spoken angrily)
    # Classes: [angry/sarcastic=0, happy=1, neutral=2]
    za = np.array([2.4, -0.8, 0.2], dtype=np.float64)   # acoustic tone strongly angry/sarcastic
    zl = np.array([-1.0, 3.0, 0.1], dtype=np.float64)   # transcript text strongly happy
    sc_probe = text_shortcut_conflict_probe(za, zl, alpha_grid=(0.0, 0.35, 0.50, 0.70, 1.0))
    out["E07-09"] = {
        "true_acoustic_cls": sc_probe["true_acoustic_cls"],
        "lexical_shortcut_cls": sc_probe["lexical_shortcut_cls"],
        "critical_alpha_star": round(float(sc_probe["critical_alpha_star"]), 4),
        "pred_at_alpha_035": sc_probe["preds_by_alpha"]["0.35"],
        "pred_at_alpha_050": sc_probe["preds_by_alpha"]["0.50"],
        "pred_at_alpha_070": sc_probe["preds_by_alpha"]["0.70"],
    }

    # -----------------------------------------------------------------------
    # Section 7.4: Audio CoT, Acoustic-Attention Decay & Inverted Scaling
    # -----------------------------------------------------------------------

    # E07-10: Acoustic-attention mass decay across CoT lengths
    cot_grid = [0, 20, 60, 120, 250, 500]
    decay = simulate_acoustic_attention_decay(
        cot_grid, n_audio_tokens=200, cross_modal_logit_gap=1.6, self_echo_drift=0.004
    )
    out["E07-10"] = {
        "lengths": cot_grid,
        "mean_audio_attn": [round(float(v), 4) for v in decay["mean_audio_attn"]],
        "final_audio_attn": [round(float(v), 4) for v in decay["final_audio_attn"]],
    }

    # E07-11: Inverted Scaling (naive Textual Surrogate CoT) vs. MGRD Positive Scaling
    inv = simulate_audio_cot_inverted_scaling(
        [0, 20, 40, 60, 100, 200, 400],
        n_audio_tokens=200,
        cross_modal_logit_gap=1.6,
        self_echo_drift=0.004,
    )
    out["E07-11"] = {
        "naive_peak_length": inv["naive_peak_length"],
        "naive_peak_acc": round(float(inv["naive_peak_acc"]), 4),
        "naive_acc_at_400": round(float(inv["naive_end_acc"]), 4),
        "mgrd_acc_at_400": round(float(inv["mgrd_end_acc"]), 4),
        "inverted_drop": round(float(inv["naive_peak_acc"]) - float(inv["naive_end_acc"]), 4),
        "mgrd_gain_over_naive_at_400": round(float(inv["mgrd_end_acc"]) - float(inv["naive_end_acc"]), 4),
    }

    # E07-12: Conceptual MGRD acoustic-grounding trace filter (black-box verifiable hook)
    # 20 candidate reasoning traces: 12 correct (7 acoustically grounded, 5 lucky text-surrogate), 8 wrong
    corr = np.array([True] * 12 + [False] * 8)
    grd = np.array([
        0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82,  # grounded correct (7)
        0.21, 0.34, 0.18, 0.42, 0.29,              # textual surrogate shortcuts (5)
        0.30, 0.45, 0.22, 0.68, 0.15, 0.51, 0.27, 0.38,  # wrong (8)
    ])
    flt = mgrd_acoustic_grounding_filter(corr, grd, grounding_threshold=0.65)
    out["E07-12"] = {
        "n_total": flt["n_total"],
        "n_naive_keep": flt["n_naive_keep"],
        "n_mgrd_keep": flt["n_mgrd_keep"],
        "n_surrogate_filtered": flt["n_surrogate_filtered"],
        "naive_mean_grounding": round(float(flt["naive_mean_grounding"]), 4),
        "mgrd_mean_grounding": round(float(flt["mgrd_mean_grounding"]), 4),
    }

    # -----------------------------------------------------------------------
    # Section 7.5: Mechanistic Interpretability & AudioSAE
    # -----------------------------------------------------------------------

    # E07-13: 12-layer Ridge linear probing across 5 attributes + deep speaker re-emergence
    syn_l = generate_hierarchical_layer_activations(n_samples=240, n_layers=12, dim=24, seed=2026)
    curves = evaluate_layer_probing(syn_l["layers"], syn_l["labels"], n_classes=4, reg_lambda=0.5)
    spk = curves["speaker"]
    out["E07-13"] = {
        "acoustic_peak_layer": int(np.argmax(curves["acoustic"])) + 1,
        "prosody_peak_layer": int(np.argmax(curves["prosody"])) + 1,
        "phonetic_peak_layer": int(np.argmax(curves["phonetic"])) + 1,
        "semantic_peak_layer": int(np.argmax(curves["semantic"])) + 1,
        "speaker_l1_l7_l12": [round(spk[0], 4), round(spk[6], 4), round(spk[11], 4)],
        "speaker_reemerges": bool(spk[11] > spk[6] + 0.15),
    }

    # E07-14: Logit Lens convergence & LatentLens sound-hallucination semantic mismatch
    # Build 6-layer hidden states gradually steering toward vocab token 0 ("alarm")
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
    # LatentLens hallucination probe: audio frames 2..4 contain concept 0 ("alarm"),
    # cross-attention peaks sharply on frames 2..4 (mass=0.80), yet text prior decodes concept 2 ("music")
    attn_w = np.array([0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02])
    frame_concepts = np.zeros((8, 4), dtype=np.float64)
    frame_concepts[:, 3] = 0.70  # ambient background
    frame_concepts[:, 0] = 0.10
    frame_concepts[:, 1] = 0.10
    frame_concepts[:, 2] = 0.10
    frame_concepts[2:5] = np.array([0.88, 0.04, 0.04, 0.04])  # true alarm frames
    true_mask = np.array([False, False, True, True, True, False, False, False])
    dec_halluc = np.array([0.08, 0.07, 0.80, 0.05])  # hallucinates concept 2!
    lat_mm = latent_lens_semantic_mismatch(attn_w, frame_concepts, dec_halluc, true_mask)
    out["E07-14"] = {
        "logit_lens_top1_ids": [int(v) for v in ll["top1_ids"]],
        "logit_lens_kl_l1_to_l6": [round(float(ll["kl_to_final"][0]), 4), round(float(ll["kl_to_final"][-1]), 6)],
        "attended_true_mass": round(lat_mm["attended_true_mass"], 4),
        "semantic_alignment_cos": round(lat_mm["semantic_alignment_cos"], 4),
        "semantic_mismatch_jsd": round(lat_mm["semantic_mismatch_jsd"], 4),
    }

    # E07-15: Causal Activation Patching Indirect Effect IE(l) + degenerate zero-effect check
    circuit = build_toy_audio_llm_circuit(n_layers=6, dim=12, seed=2026)
    x_prompt = np.zeros(12, dtype=np.float64)
    x_prompt[2] = 0.3
    x_clean = np.zeros(12, dtype=np.float64)
    x_clean[0] = 1.0
    x_corrupt = np.zeros(12, dtype=np.float64)
    x_corrupt[1] = 1.0
    patch = causal_activation_patching(circuit, x_prompt, x_clean, x_corrupt)
    degen = causal_activation_patching(circuit, x_prompt, x_clean, x_clean)
    out["E07-15"] = {
        "m_clean": round(float(patch["m_clean"]), 4),
        "m_corrupt": round(float(patch["m_corrupt"]), 4),
        "ie_norm_by_layer": [round(float(v), 4) for v in patch["ie_norm_by_layer"]],
        "critical_layer_1idx": int(patch["critical_layer"]) + 1,
        "degenerate_max_ie": float(np.max(np.abs(degen["ie_by_layer"]))),
    }

    # E07-16: AudioSAE L1 dictionary learning, hallucination clamping (~70%+ cut) & SARSteer projection
    sae_demo = sae_hallucination_steering_demo(seed=2026)
    # SARSteer safe-ablated refusal projection check
    safe_basis = np.eye(8, 3, dtype=np.float64)
    v_refusal = np.array([0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    h_benign = np.array([1.2, 0.8, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    h_harmful = np.array([0.1, 0.1, 0.0, -0.3, 0.4, 0.2, 0.0, 0.0], dtype=np.float64)
    sar = sarsteer_safe_ablated_projection(h_harmful, h_benign, v_refusal, safe_basis, eta=1.0)
    out["E07-16"] = {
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

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 7 章 16 道零 GPU 实验与练习（E07-01 ～ E07-16）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
