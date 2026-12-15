"""Independent unit tests for Chapter 7 zero-GPU cores, E07-01..16, and audio assets."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch07.chapter07_experiments import run_all_experiments
from codes.chapters.ch07.core.clap_infonce_ser import (
    audio_attention_share,
    average_precision_binary,
    clap_infonce_loss_and_grad,
    clap_zeroshot_classify,
    extract_prosody_features,
    mgrd_acoustic_grounding_filter,
    sed_vs_tagging_probe,
    ser_confusion_metrics,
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
    eval_ridge_probe_acc,
    evaluate_layer_probing,
    fit_ridge_probe,
    generate_hierarchical_layer_activations,
    latent_lens_semantic_mismatch,
    logit_lens_trajectory,
    sae_concept_mcc,
    sae_hallucination_steering_demo,
    sae_steer_activation,
    sarsteer_safe_ablated_projection,
    synthesize_polysemantic_audio_features,
    train_audio_sae,
)
from codes.chapters.ch07.examples.generate_ch07_audio import (
    AUDIO_DIR,
    SHARED_EXPORT_GAIN,
    WAV_SPECS,
    generate_or_check,
)


class TestCh07ClapAndPerception(unittest.TestCase):
    def test_ap_groups_equal_scores_at_a_single_threshold(self):
        for pair in ([1, 0], [0, 1]):
            self.assertEqual(average_precision_binary([.5, .5], pair), .5)
            # Precision 1 at half recall, then 2/3 at full recall.
            ap = average_precision_binary([.9, .5, .5, .1], [1, *pair, 0])
            self.assertAlmostEqual(ap, .5 + 1 / 3)
        self.assertEqual(average_precision_binary([1, 2], [0, 0]), 0)
        for scores, labels in (([np.nan], [1]), ([1], [.5]), ([[1]], [[1]])):
            with self.assertRaises(ValueError):
                average_precision_binary(scores, labels)

    def test_softmax_mass_uses_all_logits(self):
        for shift in (0, -10000, 10000):
            audio = np.full(2, shift)
            self.assertAlmostEqual(audio_attention_share(audio, [shift-2, shift+2]),
                                   2 / (2 + math.exp(-2) + math.exp(2)))
            self.assertAlmostEqual(audio_attention_share(audio, audio), .5)
            self.assertEqual(audio_attention_share(audio, []), 1)
        with self.assertRaises(ValueError):
            audio_attention_share([], [0])
        tiny = simulate_acoustic_attention_decay([1], n_audio_tokens=1, cross_modal_logit_gap=80,
                                                  self_echo_drift=0)
        self.assertAlmostEqual(math.log(tiny["final_audio_attn"][0]), -80)

    def test_temperature_peaks_depend_on_candidates(self):
        import json
        from pathlib import Path
        # Independent two-class stationary equation, then six-class grid from the figure.
        x = .2 / .156438
        self.assertAlmostEqual((x - 1) * math.exp(x), 1, delta=2e-5)
        taus = np.geomspace(.015, .5, 120)
        weights = [1 / (t * sum(math.exp((s-.35)/t) for s in (.19,.23,.55,.22,.24,.35))) for t in taus]
        peak = taus[np.argmax(weights)]
        self.assertAlmostEqual(peak, .118006, places=6)
        report = Path(__file__).resolve().parents[1] / "codes/chapters/ch07/reports/figure35_ch07_clap_infonce_matrix.json"
        self.assertAlmostEqual(json.loads(report.read_text())["metrics"]["hard_neg_grad_peak_tau"], peak, places=7)
        for temp in (.07, .5, 10):
            orth = np.eye(8)
            result = clap_infonce_loss_and_grad(orth[:4], orth[4:], temperature=temp)
            self.assertAlmostEqual(result["loss"], math.log(4))
            self.assertAlmostEqual(result["mi_lower_bound_nats"], 0)

    def test_clap_infonce_closed_form_limits_and_finite_diff_gradients(self):
        # 1. Exact hand-calculable 2x2 symmetric case:
        # a = I_2, t = [[0.8, 0.6], [0.6, 0.8]] (unit vectors), T = 0.5
        # S_diag = 0.8 -> L_diag = 1.6; S_off = 0.6 -> L_off = 1.2
        # loss = -log(e^1.6 / (e^1.6 + e^1.2)) = log(1 + exp(-0.4))
        a2 = np.eye(2, dtype=np.float64)
        t2 = np.array([[0.8, 0.6], [0.6, 0.8]], dtype=np.float64)
        res2 = clap_infonce_loss_and_grad(a2, t2, temperature=0.5)
        expected_2x2 = math.log(1.0 + math.exp(-0.4))
        self.assertAlmostEqual(float(res2["loss"]), expected_2x2, places=12)
        self.assertAlmostEqual(float(res2["loss_a2t"]), float(res2["loss_t2a"]), places=12)
        self.assertAlmostEqual(float(res2["mi_lower_bound_nats"]), math.log(2.0) - expected_2x2, places=12)

        # 2. Orthogonal degenerate limit: S = 0 => exact loss = ln(B)
        b = 5
        a_orth = np.hstack([np.eye(b), np.zeros((b, b))])
        t_orth = np.hstack([np.zeros((b, b)), np.eye(b)])
        res_orth = clap_infonce_loss_and_grad(a_orth, t_orth, temperature=0.07)
        self.assertAlmostEqual(float(res_orth["loss"]), math.log(b), places=12)

        # 3. High-temperature limit T -> inf => loss -> ln(B)
        rng = np.random.default_rng(7)
        a_r = rng.standard_normal((4, 5))
        t_r = rng.standard_normal((4, 5))
        res_hot = clap_infonce_loss_and_grad(a_r, t_r, temperature=1e6)
        self.assertAlmostEqual(float(res_hot["loss"]), math.log(4.0), places=5)

        # 4. Analytical gradients vs. central finite differences (audio, text, temperature)
        temp = 0.12
        an = clap_infonce_loss_and_grad(a_r, t_r, temperature=temp)
        eps = 1e-6
        for i in range(a_r.shape[0]):
            for j in range(a_r.shape[1]):
                ap, am = a_r.copy(), a_r.copy()
                ap[i, j] += eps
                am[i, j] -= eps
                num_a = (
                    clap_infonce_loss_and_grad(ap, t_r, temperature=temp)["loss"]
                    - clap_infonce_loss_and_grad(am, t_r, temperature=temp)["loss"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(an["grad_audio"][i, j]), num_a, places=7)

                tp, tm = t_r.copy(), t_r.copy()
                tp[i, j] += eps
                tm[i, j] -= eps
                num_t = (
                    clap_infonce_loss_and_grad(a_r, tp, temperature=temp)["loss"]
                    - clap_infonce_loss_and_grad(a_r, tm, temperature=temp)["loss"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(an["grad_text"][i, j]), num_t, places=7)

        num_temp = (
            clap_infonce_loss_and_grad(a_r, t_r, temperature=temp + eps)["loss"]
            - clap_infonce_loss_and_grad(a_r, t_r, temperature=temp - eps)["loss"]
        ) / (2.0 * eps)
        self.assertAlmostEqual(float(an["grad_temperature"]), num_temp, places=6)

        # Zero-shot classification sanity
        zs = clap_zeroshot_classify(np.eye(3), np.eye(3), ["dog", "rain", "bell"], temperature=0.1)
        self.assertEqual(zs["pred_labels"], ["dog", "rain", "bell"])
        self.assertTrue(np.allclose(np.sum(zs["probs"], axis=1), 1.0))

    def test_sed_temporal_order_and_counting_invariants(self):
        # Exact step AP on known ranking: scores [0.9, 0.7, 0.4, 0.2], labels [1, 0, 1, 0]
        # Positives at ranks 1 (prec=1.0) and 3 (prec=2/3) -> AP = (1 + 2/3)/2 = 5/6
        ap = average_precision_binary(np.array([0.4, 0.9, 0.2, 0.7]), np.array([1, 1, 0, 0]))
        self.assertAlmostEqual(ap, 5.0 / 6.0, places=12)

        gt = np.zeros((2, 20), dtype=np.int64)
        gt[0, 5:8] = 1
        sc = np.where(gt == 1, 0.9, 0.1)
        sed = sed_vs_tagging_probe(sc, gt, threshold=0.5)
        self.assertAlmostEqual(sed["clip_tagging_ap"], 1.0, places=12)
        self.assertAlmostEqual(sed["sed_frame_iou"], 1.0, places=12)
        self.assertLess(sed["pooled_frame_iou"], 0.25)

        # Temporal ordering: time-reversing a non-symmetric two-event clip preserves global mean spectrum
        fs = 16000
        n = 16000
        t = np.arange(n, dtype=np.float64) / fs
        a_seg = np.zeros(n)
        b_seg = np.zeros(n)
        a_seg[1600:4800] = np.sin(2.0 * np.pi * 2500.0 * t[1600:4800])
        a_seg[9600:12800] = np.sin(2.0 * np.pi * 600.0 * t[9600:12800])
        b_seg[1600:4800] = np.sin(2.0 * np.pi * 600.0 * t[1600:4800])
        b_seg[9600:12800] = np.sin(2.0 * np.pi * 2500.0 * t[9600:12800])
        tp = temporal_order_blindness_probe(a_seg, b_seg, sample_rate=fs)
        self.assertGreater(tp["pooled_cosine"], 0.999)
        self.assertLess(tp["temporal_cosine"], 0.05)
        self.assertGreater(tp["ab_band_delay_s"], 0.3)
        self.assertLess(tp["ba_band_delay_s"], -0.3)

        # Counting under pooling: high rate counts exact events; aggressive pooling under-counts
        cnt = transient_counting_under_pooling(n_events=6, event_spacing_ms=100.0, pool_rates_hz=(100.0, 3.0))
        self.assertEqual(cnt["counted_by_rate"]["100Hz"], 6)
        self.assertLess(cnt["counted_by_rate"]["3Hz"], 6)


class TestCh07SerAndAudioCot(unittest.TestCase):
    def test_prosody_extractor_on_known_ground_truth_signals(self):
        fs = 16000
        dur = 2.0
        n = int(fs * dur)
        t = np.arange(n, dtype=np.float64) / fs
        # Known exact 200 Hz harmonic tone with 50% silent second half
        sig = np.zeros(n, dtype=np.float64)
        half = n // 2
        sig[:half] = 0.7 * np.sin(2.0 * np.pi * 200.0 * t[:half]) + 0.3 * np.sin(2.0 * np.pi * 400.0 * t[:half])
        feat = extract_prosody_features(sig, sample_rate=fs)
        self.assertLess(abs(feat["f0_mean_hz"] - 200.0), 1.0)
        self.assertLess(abs(feat["pause_ratio"] - 0.5), 0.05)

        # Confusion metrics: imbalanced accuracy check (WA != UA)
        y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0])  # always predicts majority class 0
        cm = ser_confusion_metrics(y_true, y_pred, n_classes=2)
        self.assertAlmostEqual(cm["wa"], 0.75, places=12)
        self.assertAlmostEqual(cm["ua"], 0.50, places=12)

        # Cross-corpus z-normalization must beat raw transfer
        xc = ser_cross_corpus_shift_demo(seed=2026)
        self.assertGreater(xc["znorm_transfer_ua"], xc["raw_transfer_ua"] + 0.10)

        # Lexical-shortcut exact closed-form critical alpha*
        za = np.array([3.0, 0.0])
        zl = np.array([0.0, 1.0])
        # (1 - alpha) * 3 = alpha * 1 => alpha* = 3/4 = 0.75
        sc = text_shortcut_conflict_probe(za, zl, alpha_grid=(0.0, 0.5, 0.8))
        self.assertAlmostEqual(float(sc["critical_alpha_star"]), 0.75, places=12)
        self.assertEqual(sc["preds_by_alpha"]["0.50"], 0)
        self.assertEqual(sc["preds_by_alpha"]["0.80"], 1)

    def test_audio_cot_inverted_scaling_and_mgrd_filter(self):
        # Zero CoT length -> full audio attention share = 1.0
        dec = simulate_acoustic_attention_decay([0, 50, 200, 500])
        self.assertAlmostEqual(float(dec["mean_audio_attn"][0]), 1.0, places=12)
        self.assertTrue(np.all(np.diff(dec["mean_audio_attn"]) < 0.0))

        # Inverted scaling: naive CoT rises then drops past peak; MGRD beats naive at long L
        inv = simulate_audio_cot_inverted_scaling([0, 20, 40, 80, 200, 400])
        self.assertGreater(inv["naive_peak_acc"], float(inv["acc_naive"][0]))
        self.assertLess(inv["naive_end_acc"], inv["naive_peak_acc"] - 0.10)
        self.assertGreater(inv["mgrd_end_acc"], inv["naive_end_acc"] + 0.20)
        # MGRD should be monotonically non-decreasing once past initial grounding floor
        self.assertGreater(float(inv["acc_mgrd"][-1]), float(inv["acc_mgrd"][1]))

        # MGRD conceptual filter drops low-grounding correct shortcuts
        flt = mgrd_acoustic_grounding_filter(
            np.array([True, True, True, False]),
            np.array([0.90, 0.20, 0.80, 0.95]),
            grounding_threshold=0.60,
        )
        self.assertEqual(flt["n_naive_keep"], 3)
        self.assertEqual(flt["n_mgrd_keep"], 2)
        self.assertEqual(flt["n_surrogate_filtered"], 1)
        self.assertAlmostEqual(float(flt["mgrd_mean_grounding"]), 0.85, places=12)


class TestCh07MechInterpAndAudioSAE(unittest.TestCase):
    def test_ridge_probing_logit_lens_and_patching(self):
        # Linearly separable synthetic probe test
        rng = np.random.default_rng(13)
        x = np.vstack([
            rng.normal([2.0, 0.0], 0.2, size=(30, 2)),
            rng.normal([-2.0, 0.0], 0.2, size=(30, 2)),
        ])
        y = np.array([0] * 30 + [1] * 30)
        w, b = fit_ridge_probe(x, y, n_classes=2, reg_lambda=1e-2)
        self.assertAlmostEqual(eval_ridge_probe_acc(x, y, w, b), 1.0, places=12)

        # 12-layer hierarchy & deep speaker re-emergence
        syn = generate_hierarchical_layer_activations(n_samples=200, n_layers=12, dim=24, seed=2026)
        curves = evaluate_layer_probing(syn["layers"], syn["labels"], n_classes=4, reg_lambda=0.5)
        self.assertLess(int(np.argmax(curves["acoustic"])), int(np.argmax(curves["semantic"])))
        self.assertGreater(curves["speaker"][11], curves["speaker"][6] + 0.15)

        # P1-11: Any n_classes >= 2 works cleanly (no hardcoded 4-column slice)
        for nc in (2, 3, 5, 6):
            syn_nc = generate_hierarchical_layer_activations(
                n_samples=180, n_layers=12, dim=24, n_classes=nc, seed=2026
            )
            self.assertEqual(syn_nc["layers"].shape, (12, 180, 24))
            curves_nc = evaluate_layer_probing(syn_nc["layers"], syn_nc["labels"], n_classes=nc, reg_lambda=0.5)
            self.assertGreater(max(curves_nc["acoustic"]), 1.0 / nc + 0.20)
            self.assertGreater(max(curves_nc["semantic"]), 1.0 / nc + 0.20)

        # Logit Lens final layer has exact 0.0 KL to itself
        ll = logit_lens_trajectory(np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2) * 2.0)
        self.assertAlmostEqual(float(ll["kl_to_final"][-1]), 0.0, places=12)
        self.assertGreater(float(ll["kl_to_final"][0]), 0.5)

        # LatentLens semantic mismatch vs matched decoding
        attn = np.array([0.1, 0.8, 0.1])
        fc = np.array([[0.1, 0.9], [0.95, 0.05], [0.1, 0.9]])
        mask = np.array([False, True, False])
        mm_good = latent_lens_semantic_mismatch(attn, fc, np.array([0.9, 0.1]), mask)
        mm_bad = latent_lens_semantic_mismatch(attn, fc, np.array([0.05, 0.95]), mask)
        self.assertGreater(mm_good["semantic_alignment_cos"], 0.95)
        self.assertLess(mm_bad["semantic_alignment_cos"], 0.35)
        self.assertGreater(mm_bad["semantic_mismatch_jsd"], mm_good["semantic_mismatch_jsd"] + 0.2)

        # Causal Activation Patching invariants
        circuit = build_toy_audio_llm_circuit(n_layers=6, dim=12, seed=2026)
        xp = np.zeros(12)
        xc = np.zeros(12)
        xc[0] = 1.0
        xf = np.zeros(12)
        xf[1] = 1.0
        p = causal_activation_patching(circuit, xp, xc, xf)
        self.assertEqual(p["critical_layer"], 2)  # 0-indexed layer 2 (Layer 3)
        self.assertAlmostEqual(float(p["ie_norm_by_layer"][-1]), 1.0, places=12)
        # Degenerate clean == corrupt limit -> exact zero IE at every layer
        p0 = causal_activation_patching(circuit, xp, xc, xc)
        self.assertEqual(float(np.max(np.abs(p0["ie_by_layer"]))), 0.0)

    def test_audio_sae_training_steering_and_sarsteer(self):
        syn = synthesize_polysemantic_audio_features(n_samples=240, d_model=8, n_concepts=12, active_k=2, seed=2026)
        sae = train_audio_sae(syn["x"], d_sae=20, l1_coeff=0.25, lr=0.07, n_steps=140, seed=2026)
        # Loss drops substantially and decoder atoms remain unit-norm
        self.assertLess(sae["loss_end"], sae["loss_start"] * 0.4)
        col_norms = np.linalg.norm(sae["w_dec"], axis=0)
        self.assertLess(float(np.max(np.abs(col_norms - 1.0))), 1e-10)
        self.assertGreater(sae["r2"], 0.90)
        mcc = sae_concept_mcc(sae["w_dec"], syn["dict_gt"])
        self.assertGreater(mcc["mcc"], 0.90)

        # Residual-preserving steering with scale == 1.0 is an exact identity
        x_id = sae_steer_activation(
            syn["x"][:10], sae["w_enc"], sae["b_enc"], sae["w_dec"], sae["b_dec"],
            latent_index=0, scale=1.0,
        )
        self.assertLess(float(np.max(np.abs(x_id - syn["x"][:10]))), 1e-12)

        # Hallucination steering cuts hallucinations >= 70% while keeping clean speech >= 95%
        demo = sae_hallucination_steering_demo(seed=2026)
        self.assertGreaterEqual(demo["halluc_rel_reduction"], 0.70)
        self.assertGreaterEqual(demo["clean_after"], 0.95)

        # SARSteer orthogonality kills benign safe-subspace drift identically
        sar = sarsteer_safe_ablated_projection(
            h_harmful=np.array([0.0, 0.0, -0.2, 0.5]),
            h_benign=np.array([1.0, 0.5, 0.0, 0.0]),
            v_refusal=np.array([0.5, 0.5, 0.5, 0.5]),
            safe_basis=np.eye(4, 2),
            eta=1.0,
        )
        self.assertGreater(sar["naive_benign_safe_drift"], 0.5)
        self.assertLess(sar["sar_benign_safe_drift"], 1e-12)
        self.assertLess(sar["benign_norm_preservation_err"], 1e-12)
        self.assertGreater(sar["harmful_refusal_after"], sar["harmful_refusal_before"])


class TestCh07ExperimentsAndAudio(unittest.TestCase):
    def test_all_16_experiments_fast_and_valid(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 16)
        self.assertLess(elapsed, 2.0)  # generous CI guard; typically ~0.35 s
        for key in ("batch2_loss", "batch2_loss_a2t", "batch2_loss_t2a"):
            self.assertAlmostEqual(res["E07-01"][key], math.log1p(math.exp(-.4)), places=6)
        self.assertLess(res["E07-01"]["orth4_limit_err"], 1e-12)
        expected_b3_loss = math.log(1.0 + 2.0 * math.exp(-3.0))
        self.assertAlmostEqual(res["E07-01"]["batch3_loss"], expected_b3_loss, places=5)
        self.assertAlmostEqual(
            res["E07-01"]["batch3_loss"] + res["E07-01"]["batch3_mi_lb_nats"],
            math.log(3.0),
            places=5,
        )
        self.assertLess(res["E07-02"]["grad_audio_max_err"], 1e-7)
        self.assertEqual(res["E07-03"]["top1_acc"], 1.0)
        self.assertGreater(res["E07-04"]["sed_frame_iou"], res["E07-04"]["pooled_frame_iou"])
        self.assertGreater(res["E07-05"]["pooled_cosine"], 0.999)
        self.assertEqual(res["E07-06"]["counts"]["100Hz"], 5)
        self.assertLess(res["E07-06"]["counts"]["3Hz"], 5)
        self.assertGreater(res["E07-07"]["excited_f0_mean_hz"], res["E07-07"]["calm_f0_mean_hz"] + 80.0)
        self.assertGreater(res["E07-07"]["hesitant_pause"], res["E07-07"]["calm_pause"] + 0.2)
        self.assertGreater(res["E07-08"]["znorm_transfer_ua"], res["E07-08"]["raw_transfer_ua"] + 0.10)
        self.assertAlmostEqual(res["E07-09"]["critical_alpha_star"], 4.0 / 9.0, places=4)
        self.assertGreater(res["E07-11"]["mgrd_gain_over_naive_at_400"], 0.25)
        self.assertEqual(res["E07-12"]["n_surrogate_filtered"], 5)
        self.assertTrue(res["E07-13"]["speaker_reemerges"])
        self.assertGreater(res["E07-14"]["attended_true_mass"], 0.7)
        self.assertLess(res["E07-14"]["semantic_alignment_cos"], 0.25)
        self.assertEqual(res["E07-15"]["critical_layer_1idx"], 3)
        self.assertEqual(res["E07-15"]["degenerate_max_ie"], 0.0)
        self.assertGreaterEqual(res["E07-16"]["halluc_rel_reduction"], 0.70)
        self.assertLess(res["E07-16"]["sar_ablated_safe_drift"], 1e-12)

    def test_ch07_audio_assets_verified(self):
        self.assertEqual(len(WAV_SPECS), 6)
        self.assertGreater(SHARED_EXPORT_GAIN, 0.0)
        self.assertLess(SHARED_EXPORT_GAIN, 1.0)
        if AUDIO_DIR.exists():
            self.assertEqual(generate_or_check(check=True, out_dir=AUDIO_DIR), 0)


if __name__ == "__main__":
    unittest.main()
