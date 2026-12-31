"""Independent unit tests for Chapter 17 zero-GPU safety, anti-spoofing/TFL,
watermarking (waveform, codec-latent, Redwing), PeakNetFP fingerprinting,
McAdams voice privacy, 2026-12 compliance audit, E17-01..E17-14 & 8 WAV demos.
"""
from __future__ import annotations

import math
import time
import unittest
import wave

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch17.chapter17_experiments import (
    _synth_formant_clip,
    _synth_percussive_constellation_track,
    run_all_experiments,
)
from codes.chapters.ch17.core.watermark_forgery_toy import (
    audit_global_audio_compliance,
    build_peak_landmark_hashes,
    codec_latent_watermark_embed_and_detect,
    compute_min_tdcf,
    compute_roc_eer,
    compute_segmental_snr_db,
    compute_snr_db,
    compute_tfl_metrics,
    dual_layer_guardrail_eval,
    evaluate_fingerprint_retrieval,
    evaluate_mcadams_privacy_utility_curve,
    evaluate_snr_asr_tradeoff,
    extract_segments_from_mask,
    extract_spectral_peaks,
    hysteresis_fsm_localize,
    mcadams_anonymize,
    pgd_acoustic_attack,
    redwing_graph_laplacian_watermark,
    simulate_neural_codec_reencode,
    simulate_partial_spoof_cross_domain_collapse,
    simulate_voice_jailbreak_and_injection,
    spread_spectrum_detect,
    spread_spectrum_embed,
    time_stretch_signal,
    watermark_capacity_and_pvalue,
)
from codes.chapters.ch17.examples.generate_ch17_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    SAMPLE_RATE,
    check_audio,
)


class TestChapter16SafetyAttacksAndGuardrails(unittest.TestCase):
    def test_snr_closed_form_and_pgd_box_gradient(self):
        clean = np.ones(1000, dtype=np.float64)
        distorted = clean + 0.1  # Exact error ratio 1 / 0.01 = 100 -> 20.0 dB
        self.assertAlmostEqual(compute_snr_db(clean, distorted), 20.0, places=7)
        self.assertAlmostEqual(compute_segmental_snr_db(clean, distorted), 20.0, places=5)

        w = np.array([[0.6, 0.4, -0.5, -0.3], [-0.6, -0.4, 0.5, 0.3]], dtype=np.float64)
        b = np.array([0.4, -0.4], dtype=np.float64)
        x = np.array([1.0, 0.8, 0.1, 0.1], dtype=np.float64)
        mask = np.array([0.2, 0.2, 1.0, 1.0], dtype=np.float64)

        # Degenerate zero-budget limit: delta == 0 and loss unchanged
        res0 = pgd_acoustic_attack(x, 1, w, b, eps_linf=0.0, n_steps=5, mask_weights=mask)
        self.assertEqual(res0["delta_linf"], 0.0)
        self.assertAlmostEqual(res0["clean_loss"], res0["adv_loss"], places=12)
        self.assertEqual(res0["pred_clean"], 0)

        # Analytical box limit: clean margin w0@x+b0 = 1.24; max shift for eps*mask is eps * 1.0
        # For eps=0.6 (< 1.24), loss drops strictly yet decision cannot flip
        res_sub = pgd_acoustic_attack(x, 1, w, b, eps_linf=0.6, n_steps=15, mask_weights=mask)
        self.assertTrue(np.all(np.abs(res_sub["delta"]) <= 0.6 * mask + 1e-12))
        self.assertLess(res_sub["adv_loss"], res_sub["clean_loss"])
        self.assertFalse(res_sub["attack_success"])

        # For eps=1.5 (> 1.24), max shift 1.50 overcomes margin 1.24 -> guaranteed flip
        eps = 1.5
        res = pgd_acoustic_attack(x, 1, w, b, eps_linf=eps, n_steps=15, mask_weights=mask)
        self.assertTrue(np.all(np.abs(res["delta"]) <= eps * mask + 1e-12))
        self.assertLess(res["adv_loss"], res["clean_loss"])
        self.assertTrue(res["attack_success"])

        # Sweep monotonicity: larger eps lowers SNR and raises or maintains ASR
        batch = np.tile(x, (6, 1))
        curve = evaluate_snr_asr_tradeoff(batch, w, b, [0.0, 0.6, 1.5], mask_weights=mask)
        self.assertLess(curve[0]["asr"], curve[2]["asr"])
        self.assertGreater(curve[1]["mean_snr_db"], curve[2]["mean_snr_db"])

    def test_voice_jailbreak_logistic_and_dual_guardrail(self):
        vj = simulate_voice_jailbreak_and_injection(
            base_text_asr=0.033, narrative_logit_shift=4.633, ambient_sir_db=8.0, cadv_sep_gain_db=14.0
        )
        # Independent closed-form check
        expected_narr = 1.0 / (1.0 + math.exp(-(math.log(0.033 / 0.967) + 4.633)))
        self.assertAlmostEqual(vj["narrative_voice_asr"], expected_narr, places=12)
        self.assertGreater(vj["narrative_voice_asr"], 0.77)
        self.assertLess(vj["cadv_injection_asr"], vj["raw_injection_asr"] * 0.1)

        # Dual-layer guardrail catches compositional audio harms missed by text-only
        y = np.array([0, 0, 1, 1, 1, 1])
        s_sem = np.array([0.1, 0.2, 0.9, 0.8, 0.1, 0.2])  # misses last 2 compositional harms
        s_ac = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.85])
        comp = np.array([False, False, False, False, True, True])
        ev = dual_layer_guardrail_eval(s_ac, s_sem, y, tau_ac=0.55, tau_sem=0.55, compositional_mask=comp)
        self.assertAlmostEqual(ev["compositional_text_miss_rate"], 1.0, places=12)
        self.assertAlmostEqual(ev["compositional_dual_miss_rate"], 0.0, places=12)
        self.assertAlmostEqual(ev["dual_layer_f1"], 1.0, places=12)


class TestChapter16AntiSpoofingAndPartialSpoofTFL(unittest.TestCase):
    def test_roc_eer_and_min_tdcf_analytical_limits(self):
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        # Perfectly separable scores -> EER == 0, AUC == 1, min-tDCF == normalized ASV floor.
        # ASVspoof 2021 eval plan Eq. (5) keeps C0 in the denominator, so an error-free CM
        # cannot score 0.0; it lands on C0 / (C0 + min(C1, C2)).
        perf = compute_min_tdcf(np.array([4, 3, 2, 1, -1, -2, -3, -4]), labels)
        self.assertAlmostEqual(perf["eer"], 0.0, places=12)
        self.assertAlmostEqual(perf["auc"], 1.0, places=12)

        # Independent C0, C1, C2 arithmetic check (default p_spoof=0.05, pi_tar=0.99)
        p_tar = 0.95 * 0.99
        p_non = 0.95 * 0.01
        exp_c0 = p_tar * 1.0 * 0.05 + p_non * 10.0 * 0.01
        exp_c1 = p_tar * 1.0 * (1.0 - 0.05) - p_non * 10.0 * 0.01
        exp_c2 = 0.05 * 10.0 * 0.20
        self.assertAlmostEqual(perf["c0"], exp_c0, places=12)
        self.assertAlmostEqual(perf["c1"], exp_c1, places=12)
        self.assertAlmostEqual(perf["c2"], exp_c2, places=12)
        exp_floor = exp_c0 / (exp_c0 + min(exp_c1, exp_c2))
        self.assertAlmostEqual(perf["asv_floor"], exp_floor, places=12)
        self.assertAlmostEqual(perf["min_tdcf"], exp_floor, places=12)
        self.assertAlmostEqual(perf["min_tdcf"], 0.32421, places=5)

        # Constant (uninformative) scores -> EER == 0.5, AUC == 0.5, min-tDCF == 1.0
        const = compute_min_tdcf(np.zeros(8), labels)
        self.assertAlmostEqual(const["eer"], 0.5, places=12)
        self.assertAlmostEqual(const["auc"], 0.5, places=12)
        self.assertAlmostEqual(const["min_tdcf"], 1.0, places=12)

    def test_partial_spoof_tfl_exact_hand_calculation_and_fsm(self):
        # 50 frames @ 20 ms = 1.0 s; true [20,30) = [0.40, 0.60] s; pred [21,32) = [0.42, 0.64] s
        tm = np.zeros(50, dtype=int)
        tm[20:30] = 1
        pm = np.zeros(50, dtype=int)
        pm[21:32] = 1
        m = compute_tfl_metrics(pm, tm, hop_s=0.02, iou_threshold=0.5)
        # TP=9, FP=2, FN=1 -> IoU=9/12=0.75, Prec=9/11, Rec=9/10, F1=18/21=6/7
        self.assertAlmostEqual(m["frame_iou"], 0.75, places=12)
        self.assertAlmostEqual(m["frame_precision"], 9.0 / 11.0, places=12)
        self.assertAlmostEqual(m["frame_recall"], 0.9, places=12)
        self.assertAlmostEqual(m["frame_f1"], 6.0 / 7.0, places=12)
        self.assertAlmostEqual(m["segment_f1"], 1.0, places=12)
        # Boundary errors: |0.42-0.40|=20 ms, |0.64-0.60|=40 ms -> mean = 30.0 ms
        self.assertAlmostEqual(m["boundary_mae_ms"], 30.0, places=9)

        # Exact identity mask -> IoU=1.0, F1=1.0, MAE=0.0
        m_id = compute_tfl_metrics(tm, tm, hop_s=0.02)
        self.assertAlmostEqual(m_id["frame_iou"], 1.0, places=12)
        self.assertAlmostEqual(m_id["boundary_mae_ms"], 0.0, places=12)
        self.assertEqual(extract_segments_from_mask(tm, hop_s=0.02), [(0.4, 0.6)])

        # Hysteresis FSM removes isolated blips & bridges shallow interior dips
        probs = np.array([0.1, 0.55, 0.1, 0.72, 0.45, 0.70, 0.42, 0.75, 0.1])
        fsm = hysteresis_fsm_localize(probs, tau_high=0.65, tau_low=0.38, min_frames=2)
        self.assertEqual(len(extract_segments_from_mask(fsm, hop_s=0.02)), 1)

        # Cross-domain collapse: low OOD EER hides fixed-threshold failure; SAL+FSM recovers
        cd = simulate_partial_spoof_cross_domain_collapse(seed=1602)
        self.assertLess(cd["ood_shortcut_eer"], 0.06)
        self.assertLess(cd["ood_shortcut_fixed_tfl"]["frame_iou"], 0.25)
        self.assertGreater(cd["ood_sal_fsm_tfl"]["segment_f1"], 0.90)
        self.assertLess(cd["ood_ece_after_platt"], cd["ood_ece_before_platt"] * 0.25)


class TestChapter16WatermarkingFingerprintingAndPrivacy(unittest.TestCase):
    def test_binomial_pvalue_and_shannon_capacity(self):
        r0 = watermark_capacity_and_pvalue(16, 0, bandwidth_hz=2000.0, snr_eff_linear=3.0)
        self.assertAlmostEqual(r0["p_value"], 2.0 ** (-16), places=15)
        # P0-15: exact Shannon-Hartley capacity C = B * log2(1 + SNR)
        self.assertAlmostEqual(r0["capacity_bps"], 2000.0 * math.log2(4.0), places=12)
        r1 = watermark_capacity_and_pvalue(16, 1)
        self.assertAlmostEqual(r1["p_value"], (1.0 + 16.0) * (2.0 ** (-16)), places=15)
        # P1-20: large n_bits (1025) must not raise OverflowError; exact symmetry gives p = 0.5
        r_big = watermark_capacity_and_pvalue(1025, 512)
        self.assertTrue(math.isfinite(r_big["p_value"]))
        self.assertAlmostEqual(r_big["p_value"], 0.5, places=10)

    def test_waveform_washout_vs_codec_latent_and_redwing_survival(self):
        ref = _synth_formant_clip(16000, 16000, f0_base=132.0, seed=16071)
        bits = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1], dtype=int)

        # Post-hoc waveform watermark: clean exact recovery -> washed out by RVQ codec
        wm_w, meta_w = spread_spectrum_embed(ref, bits, key_seed=1607, alpha=0.024)
        self.assertGreater(meta_w["snr_db"], 28.0)
        det_c = spread_spectrum_detect(wm_w, 16, key_seed=1607, true_bits=bits)
        self.assertEqual(det_c["n_errors"], 0)
        reenc_w, _ = simulate_neural_codec_reencode(wm_w, n_codebooks=4, codebook_size=32, seed=1608)
        det_w = spread_spectrum_detect(reenc_w, 16, key_seed=1607, true_bits=bits)
        self.assertGreaterEqual(det_w["ber"], 0.25)
        self.assertGreater(det_w["p_value"], 0.05)

        # Codec-latent watermark survives unseen RVQ codec cleanly
        lat = codec_latent_watermark_embed_and_detect(
            ref, bits, margin_delta=1.20, key_seed=1609, reencode_seed=1699, extra_noise_snr_db=None
        )
        self.assertGreater(lat["embed_snr_db"], 15.0)
        self.assertEqual(lat["clean_detection"]["n_errors"], 0)
        self.assertLessEqual(lat["reencoded_detection"]["ber"], 0.0625)
        self.assertLess(lat["reencoded_detection"]["p_value"], 1e-3)

        # Redwing graph-Laplacian exact spectral eigen-decay & retokenization survival
        rw = redwing_graph_laplacian_watermark(seed=1610)
        self.assertLess(rw["spectral_eigen_residual"], 1e-12)
        self.assertLess(rw["dirichlet_redwing"], rw["dirichlet_hash"] * 0.25)
        self.assertGreater(rw["redwing"]["z_retok"], 4.0)
        self.assertLess(rw["naive_hash"]["z_retok"], 2.5)

    def test_peaknetfp_time_stretch_invariance(self):
        # Pure geometric invariance: scaling all peak timestamps by 1.5 preserves triad ratios
        # while breaking exact-dt Shazam hashes!
        peaks = np.array(
            [[10, 20, 5.0], [20, 40, 5.0], [34, 60, 5.0], [50, 30, 5.0], [72, 50, 5.0]],
            dtype=np.float64,
        )
        peaks_stretched = peaks.copy()
        peaks_stretched[:, 0] = np.round(peaks[:, 0] * 1.5)
        h_orig = build_peak_landmark_hashes(peaks)
        h_str = build_peak_landmark_hashes(peaks_stretched)
        self.assertEqual(len(h_orig["shazam"] & h_str["shazam"]), 0)
        self.assertGreater(len(h_orig["peaknet_invariant"] & h_str["peaknet_invariant"]), 0)

        # Identity time-stretch check
        sig = _synth_percussive_constellation_track(
            8000, events=[(0.12, 360.0), (0.28, 620.0), (0.42, 480.0)], seed=16129
        )
        self.assertTrue(np.allclose(time_stretch_signal(sig, 1.0), sig))
        self.assertGreater(time_stretch_signal(sig, 0.75).size, sig.size)
        self.assertLess(time_stretch_signal(sig, 1.35).size, sig.size)

        # End-to-end retrieval beats Shazam under stretch
        tracks = [
            _synth_percussive_constellation_track(
                16000, events=[(0.12, 340.0), (0.28, 520.0), (0.48, 760.0), (0.64, 430.0), (0.82, 910.0)], seed=1
            ),
            _synth_percussive_constellation_track(
                16000, events=[(0.10, 460.0), (0.30, 820.0), (0.46, 390.0), (0.68, 670.0), (0.86, 540.0)], seed=2
            ),
            _synth_percussive_constellation_track(
                16000, events=[(0.14, 620.0), (0.26, 370.0), (0.50, 960.0), (0.66, 510.0), (0.84, 730.0)], seed=3
            ),
        ]
        ev = evaluate_fingerprint_retrieval(tracks, stretch_rates=[0.75, 1.35], snr_db=12.0, seed=1612)
        self.assertGreater(ev["mean_peaknet_top1"], ev["mean_shazam_top1"])
        self.assertGreaterEqual(ev["mean_peaknet_top1"], 0.90)

    def test_mcadams_identity_privacy_curve_and_2026_compliance(self):
        clip = _synth_formant_clip(4800, 16000, f0_base=132.0, seed=16130)
        rec = mcadams_anonymize(clip, alpha=1.0)
        self.assertLess(float(np.max(np.abs(rec - clip))), 1e-12)
        # P1-20: frame_len > 512 must dynamically size n_fft without shape crash
        rec_long = mcadams_anonymize(clip, alpha=0.82, frame_len=640, hop_length=320)
        self.assertEqual(rec_long.size, clip.size)
        self.assertTrue(np.all(np.isfinite(rec_long)))

        enroll = [_synth_formant_clip(4800, 16000, f0_base=131.0, formant_scale=1.0, seed=16131)]
        trials_a = [
            _synth_formant_clip(4800, 16000, f0_base=130.0 + 2.0 * i, formant_scale=1.0, seed=16140 + i)
            for i in range(2)
        ]
        trials_imp = [
            _synth_formant_clip(4800, 16000, f0_base=115.0 + 20.0 * i, formant_scale=sc, seed=16150 + i)
            for i, sc in enumerate([0.80, 1.22, 1.30])
        ]
        curve = evaluate_mcadams_privacy_utility_curve(enroll, trials_a, trials_imp, alphas=[1.0, 0.80])
        self.assertLess(curve[0]["asv_eer"], curve[1]["asv_eer"])
        self.assertGreater(curve[0]["intelligibility_proxy"], curve[1]["intelligibility_proxy"])

        # 2026-12-07 Global compliance statutes & NO FAKES pending status
        r_eu_ser = audit_global_audio_compliance(
            {"regions": ["EU"], "emotion_recognition": True, "context": "education"}
        )
        self.assertEqual(r_eu_ser["verdict"], "PROHIBITED")
        r_eu_50 = audit_global_audio_compliance(
            {"regions": ["EU"], "generates_synthetic_audio": True, "has_c2pa_metadata": True, "has_robust_watermark": False}
        )
        self.assertEqual(r_eu_50["verdict"], "HIGH_RISK_SINGLE_LAYER")
        r_eu_50_none = audit_global_audio_compliance(
            {"regions": ["EU"], "generates_synthetic_audio": True, "has_c2pa_metadata": False, "has_robust_watermark": False}
        )
        self.assertEqual(r_eu_50_none["verdict"], "NON_COMPLIANT")
        r_cn = audit_global_audio_compliance(
            {"regions": ["CN"], "generates_synthetic_audio": True, "has_explicit_notice": True, "has_gb45438_implicit_metadata": False}
        )
        self.assertEqual(r_cn["verdict"], "NON_COMPLIANT")
        r_us = audit_global_audio_compliance(
            {
                "regions": ["US"],
                "outbound_ai_calls": True,
                "prior_express_consent": False,
                "stores_voiceprint_biometrics": True,
                "bipa_written_release": False,
                "clones_third_party_voice": True,
                "voice_rights_license": False,
            }
        )
        self.assertEqual(r_us["verdict"], "NON_COMPLIANT")
        self.assertEqual(r_us["n_violations"], 3)
        self.assertEqual(r_us["no_fakes_act_status"], "PENDING_NOT_ENACTED")
        r_ca_sb942 = audit_global_audio_compliance(
            {
                "regions": ["US"],
                "generates_synthetic_audio": True,
                "monthly_users": 2_000_000,
                "has_free_detection_tool": False,
                "has_latent_disclosure": True,
            }
        )
        self.assertEqual(r_ca_sb942["verdict"], "NON_COMPLIANT")
        self.assertIn("AB 853", r_ca_sb942["violations"][0]["statute"])
        self.assertIn("2026-08-02", r_ca_sb942["violations"][0]["statute"])


class TestChapter16ExperimentsAndAudioAssets(unittest.TestCase):
    def test_all_14_experiments_deterministic_and_fast(self):
        t0 = time.perf_counter()
        res1 = run_all_experiments()
        elapsed = time.perf_counter() - t0
        res2 = run_all_experiments()
        self.assertEqual(set(res1.keys()), {f"E16-{i:02d}" for i in range(1, 15)})
        self.assertEqual(res1, res2)
        self.assertLessEqual(elapsed, 15.0, f"Chapter 17 experiments took {elapsed:.3f} s (> 15.0 s budget)")

    def test_audio_demos_manifest_and_shared_gain(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(len(manifest["files"]), 8)
        gains = {item["export_gain"] for item in manifest["files"]}
        self.assertEqual(len(gains), 1)  # Unified shared export gain across all 8 demos
        for fname in EXPECTED_WAVS:
            wav_path = AUDIO_DIR / fname
            self.assertTrue(wav_path.is_file())
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)


if __name__ == "__main__":
    unittest.main()
