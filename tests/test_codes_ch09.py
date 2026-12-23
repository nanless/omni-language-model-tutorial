"""Comprehensive unit tests for Chapter 9 core kernels, E09-01..E09-08, and CLI."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import unittest
from dataclasses import replace

import numpy as np

from codes.chapters.ch09.chapter09_experiments import main as ch09_cli_main
from codes.chapters.ch09.chapter09_experiments import run_all_experiments
from codes.chapters.ch09.core.data_pretraining import (
    DEFAULT_SIX_SOURCE_MIX,
    DEFAULT_TEN_WILD_CLIPS,
    aria_interleave_schedule,
    audio_shingle_minhash_demo,
    chinchilla_compute_optimal,
    distinct_4gram_ratio,
    dnsmos_bayesian_proxy_curve,
    emilia_ten_clip_funnel,
    emilia_ten_clip_threshold_sweep,
    exact_jaccard,
    extract_ngrams,
    five_domain_temperature_mix,
    minhash_lsh_curve,
    multimodal_license_and_contamination_audit,
    omni_modality_balanced_loss,
    recursive_model_collapse_evolution,
    salad_kl_alignment_objective,
    semantic_bit_efficiency,
    sequence_packing_and_varlen_calculator,
    simulate_synchformer_five_lag_suite,
    synchformer_av_lag_scores,
    text_replay_pareto_and_bound,
    webdataset_shard_throughput,
)
from codes.chapters.ch10.core.data_curriculum_mixer import (
    lhotse_dynamic_bucket_and_varlen,
    temperature_scaled_mix,
    voice_tax_replay_retention,
)


class TestCh09ScalingAndSalad(unittest.TestCase):
    def test_semantic_bit_efficiency_exact_and_monotonic(self):
        # Mimi 12.5 Hz x 8 codebooks x log2(2048)=11 bits = 1100 bps -> 30/1100 = 3/110
        mimi = semantic_bit_efficiency(frame_rate_hz=12.5, q_eff=8, vocab_size=2048, h_text_bps=30.0, hours=1000.0)
        self.assertAlmostEqual(mimi["codec_bps"], 1100.0, places=12)
        self.assertAlmostEqual(mimi["eta_sem"], 30.0 / 1100.0, places=12)
        self.assertAlmostEqual(mimi["stream_tokens"], 3.6e8, places=6)
        self.assertLess(mimi["eta_sem"], 0.03)

        # Lowering frame rate or codebook count strictly increases semantic bit efficiency
        sem1 = semantic_bit_efficiency(frame_rate_hz=12.5, q_eff=1, vocab_size=2048, h_text_bps=30.0)
        rvq50 = semantic_bit_efficiency(frame_rate_hz=50.0, q_eff=8, vocab_size=1024, h_text_bps=30.0)
        self.assertGreater(sem1["eta_sem"], mimi["eta_sem"])
        self.assertGreater(mimi["eta_sem"], rvq50["eta_sem"])

        with self.assertRaises(ValueError):
            semantic_bit_efficiency(frame_rate_hz=0.0, q_eff=1, vocab_size=2048)

    def test_chinchilla_kkt_conservation_and_equal_loss_scaling(self):
        c_text = 1e21
        kappa = 36.6666666667
        opt_t = chinchilla_compute_optimal(compute_flops=c_text, dilution_factor=1.0)
        opt_s_same_c = chinchilla_compute_optimal(compute_flops=c_text, dilution_factor=kappa)
        opt_s_matched = chinchilla_compute_optimal(compute_flops=c_text * kappa, dilution_factor=kappa)

        # Budget conservation 6 * N* * D* == C and exact KKT stationarity
        self.assertAlmostEqual(6.0 * opt_t["n_opt"] * opt_t["d_opt"] / c_text, 1.0, places=12)
        self.assertLess(opt_t["kkt_residual"], 1e-12)
        self.assertLess(opt_s_same_c["kkt_residual"], 1e-12)
        # Diluted speech gets strictly worse loss at the same compute budget
        self.assertGreater(opt_s_same_c["loss_opt"], opt_t["loss_opt"])
        # Scaling compute by exactly kappa restores the exact same target loss and N*!
        self.assertAlmostEqual(opt_s_matched["loss_opt"], opt_t["loss_opt"], places=12)
        self.assertAlmostEqual(opt_s_matched["n_opt"] / opt_t["n_opt"], 1.0, places=12)
        self.assertAlmostEqual(opt_s_matched["d_semantic_opt"] / opt_t["d_opt"], 1.0, places=12)

    def test_salad_kl_identity_and_finite_diff_gradient(self):
        rng = np.random.default_rng(7)
        t_logits = rng.normal(0.0, 1.2, size=(5, 7))
        s_logits = rng.normal(0.0, 1.2, size=(5, 7))
        targets = rng.integers(0, 7, size=5)

        # Gibbs' inequality: KL == 0 iff student == teacher, strictly >= 0 otherwise
        same = salad_kl_alignment_objective(t_logits, t_logits, targets, lambda_ce=0.25)
        self.assertAlmostEqual(same["kl_loss"], 0.0, places=12)

        res = salad_kl_alignment_objective(t_logits, s_logits, targets, lambda_ce=0.30)
        self.assertGreater(res["kl_loss"], 0.0)
        self.assertAlmostEqual(res["total_loss"], res["kl_loss"] + 0.30 * res["ce_loss"], places=12)

        # Full finite-difference verification of every entry in grad_student_logits
        eps = 1e-6
        max_err = 0.0
        for b in range(5):
            for v in range(7):
                sp, sm = s_logits.copy(), s_logits.copy()
                sp[b, v] += eps
                sm[b, v] -= eps
                num_g = (
                    salad_kl_alignment_objective(t_logits, sp, targets, lambda_ce=0.30)["total_loss"]
                    - salad_kl_alignment_objective(t_logits, sm, targets, lambda_ce=0.30)["total_loss"]
                ) / (2.0 * eps)
                max_err = max(max_err, abs(float(res["grad_student_logits"][b, v]) - num_g))
        self.assertLess(max_err, 1e-8)


class TestCh09EmiliaFunnelAndProxy(unittest.TestCase):
    def test_ten_clip_funnel_conservation_and_stage_fates(self):
        res = emilia_ten_clip_funnel(clips=DEFAULT_TEN_WILD_CLIPS, dnsmos_threshold=3.0)
        # Exact Eq. (9-3) product identity H_0 * prod(r_k) == H_clean
        self.assertLess(res["product_identity_err"], 1e-14)
        self.assertAlmostEqual(res["raw_seconds"], 180.0, places=12)
        self.assertAlmostEqual(res["kept_seconds"], 65.0, places=12)
        self.assertEqual(res["final_clips_kept"], 3)
        self.assertAlmostEqual(res["final_precision"], 1.0, places=12)
        self.assertAlmostEqual(res["final_recall"], 1.0, places=12)
        self.assertAlmostEqual(res["final_contamination"], 0.0, places=12)

        # Monotonically non-increasing clip counts and hours across S0..S6
        counts = [s["clips_kept"] for s in res["stages"]]
        hrs = [s["kept_hours"] for s in res["stages"]]
        self.assertTrue(all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1)))
        self.assertTrue(all(hrs[i] >= hrs[i + 1] for i in range(len(hrs) - 1)))

        # Every stage S1..S6 catches its intended clip while C02 is rescued by S2
        fates = {c["clip_id"]: c["fate"] for c in res["clip_traces"]}
        self.assertEqual(fates["C01"], "DROP@S1_clip")
        self.assertEqual(fates["C02"], "KEEP")
        self.assertEqual(fates["C03"], "DROP@S2_sep")
        self.assertEqual(fates["C04"], "DROP@S3_diar")
        self.assertEqual(fates["C05"], "DROP@S4_vad")
        self.assertEqual(fates["C06"], "DROP@S5_mos_snr")
        self.assertEqual(fates["C07"], "DROP@S5_mos_snr")
        self.assertEqual(fates["C08"], "DROP@S6_asr")
        self.assertEqual(fates["C09"], "KEEP")
        self.assertEqual(fates["C10"], "KEEP")

    def test_threshold_sweep_and_bayesian_proxy_eq09_4(self):
        sw = emilia_ten_clip_threshold_sweep(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0))
        survs = [r["hour_survival"] for r in sw["rows"]]
        recs = [r["recall"] for r in sw["rows"]]
        self.assertTrue(all(survs[i] >= survs[i + 1] for i in range(len(survs) - 1)))
        self.assertTrue(all(recs[i] >= recs[i + 1] for i in range(len(recs) - 1)))
        # F1 peaks at tau = 3.0
        f1s = [r["f1"] for r in sw["rows"]]
        self.assertEqual(int(np.argmax(f1s)), 2)

        # Eq. (9-4) exact Worked Example 2 false-rejection of q=3.20 with sigma_q=0.18
        proxy = dnsmos_bayesian_proxy_curve(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0), sigma_q=0.18, sample_q=3.20)
        self.assertAlmostEqual(float(proxy["sample_false_reject_prob"][2]), 0.13326, places=4)
        self.assertAlmostEqual(float(proxy["sample_false_reject_prob"][3]), 0.95221, places=4)
        # Posterior precision strictly increases while clean recall strictly decreases with tau
        bprec = proxy["posterior_precision"]
        mu1 = proxy["clean_recall_mu1"]
        self.assertTrue(np.all(np.diff(bprec) > 0.0))
        self.assertTrue(np.all(np.diff(mu1) < 0.0))


class TestCh09ShinglesAndMinHashLSH(unittest.TestCase):
    def test_shingles_jaccard_and_lsh_scurve_identities(self):
        demo = audio_shingle_minhash_demo(bands=16, rows=8, seed=2026)
        self.assertEqual(demo["shingles_a_count"], 7)
        self.assertEqual(demo["intersection_ab"], 6)
        self.assertEqual(demo["union_ab"], 8)
        self.assertAlmostEqual(demo["exact_jaccard_ab"], 0.75, places=12)
        self.assertAlmostEqual(demo["exact_jaccard_ac"], 1.0 / 13.0, places=12)
        self.assertTrue(demo["lsh_collide_ab"])
        self.assertFalse(demo["lsh_collide_ac"])
        self.assertIn((42, 7, 55, 11), demo["shingles_a_sorted"])
        self.assertIn((42, 7, 55, 88), demo["shingles_b_sorted"])
        switched = audio_shingle_minhash_demo(bands=8, rows=16, seq_b=[1, 2, 3, 4])
        self.assertNotIn("config_a_b16_r8", switched)
        selected = switched["config_a_b8_r16"]
        self.assertEqual(selected["p_hit_ab"], 0.0)
        self.assertAlmostEqual(selected["p_hit_s075"], 1 - (1 - .75**16)**8, places=12)
        self.assertAlmostEqual(selected["s_star"], 8**(-1/16), places=12)
        for invalid in (0, 2.5, True):
            with self.assertRaises(ValueError):
                audio_shingle_minhash_demo(bands=invalid)

        # Boundary and inflection identities of Eq. (9-5)
        s_star = (1.0 / 16.0) ** (1.0 / 8.0)
        curve = minhash_lsh_curve([0.0, 0.30, s_star, 0.80, 0.85, 1.0], bands=16, rows=8)
        self.assertAlmostEqual(float(curve["p_hit"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(curve["p_hit"][-1]), 1.0, places=12)
        self.assertAlmostEqual(float(curve["p_hit"][2]), 1.0 - (15.0 / 16.0) ** 16, places=12)
        self.assertAlmostEqual(float(curve["p_hit"][1]), 0.0010492, places=6)
        self.assertAlmostEqual(float(curve["p_hit"][3]), 0.947049, places=5)
        self.assertAlmostEqual(float(curve["p_hit"][4]), 0.993842, places=5)
        self.assertTrue(np.all(np.diff(curve["p_hit"]) > 0.0))

        # Edge cases for extract_ngrams and exact_jaccard
        self.assertEqual(extract_ngrams([1, 2], n=4), set())
        self.assertEqual(exact_jaccard(set(), set()), 1.0)


class TestCh09LicensingAndContamination(unittest.TestCase):
    def test_four_layer_contagion_and_speaker_disjoint_gate(self):
        audit = multimodal_license_and_contamination_audit()
        self.assertFalse(audit["naive_mix_commercial_safe"])
        self.assertEqual(audit["clean_sources"], ["LibriSpeech"])
        self.assertEqual(audit["conditional_sources"], ["FSD50K"])
        self.assertEqual(set(audit["blocked_sources"]), {"Emilia", "WenetSpeech", "AudioSet", "GigaSpeech"})
        # Exact hour conservation
        self.assertAlmostEqual(
            audit["commercial_clean_hours_after_filter"] + audit["blocked_hours"],
            audit["total_raw_hours"],
            places=9,
        )
        # Clean-only subset passes commercial gate cleanly
        clean_only = multimodal_license_and_contamination_audit(sources=(DEFAULT_SIX_SOURCE_MIX[0],))
        self.assertTrue(clean_only["naive_mix_commercial_safe"])
        self.assertAlmostEqual(clean_only["clean_hour_fraction"], 1.0, places=12)
        clean = DEFAULT_SIX_SOURCE_MIX[0]
        changes = [
            {"l4_consent_ok": False}, {"l4_consent_ok": "false"}, {"commercial_clean_fraction": 1.2},
            {"commercial_clean_fraction": .75}, {"contagion_flag": "NC_WEIGHT_CONTAGION"},
            {"l3_audio_license": "CC-BY-NC-4.0", "contagion_flag": "NC_WEIGHT_CONTAGION"},
            {"l3_audio_license": "CC-BY-NC-4.0", "commercial_clean_fraction": .78,
             "contagion_flag": "CONDITIONAL_STRIP_NC"},
        ]
        for field in ("l1_code_license", "l2_teacher_license", "l3_audio_license"):
            for value in ("", None, "UNKNOWN", "NC", "ND", "GPL-3.0", "AGPL-3.0",
                          "CC-BY-NC-4.0", "CC-BY-ND-4.0", "LDC-Academic"):
                changes.append({field: value})
        for change in changes:
            with self.subTest(change=change):
                rejected = multimodal_license_and_contamination_audit([replace(clean, **change)])
                self.assertFalse(rejected["naive_mix_commercial_safe"])
                self.assertEqual(rejected["source_reports"][0]["gate_decision"], "BLOCK")
                self.assertEqual(rejected["source_reports"][0]["commercial_clean_hours"], 0)
                self.assertEqual(rejected["commercial_clean_hours_after_filter"], 0)
                self.assertEqual(rejected["blocked_hours"], 960)

        # Speaker-disjoint decontamination strictly reduces residual leak from LSH-only (20%) to 0%
        self.assertGreater(audit["toy_raw_leak_rate"], audit["toy_lsh_only_residual_leak_rate"])
        self.assertGreater(audit["toy_lsh_only_residual_leak_rate"], 0.0)
        self.assertEqual(audit["toy_post_full_gate_leak_rate"], 0.0)
        missed = multimodal_license_and_contamination_audit(speaker_cos_threshold=1)
        self.assertEqual(missed["toy_raw_leak_rate"], 2 / 6)
        self.assertEqual(missed["toy_lsh_only_residual_leak_rate"], 1 / 5)
        self.assertEqual(missed["toy_post_full_gate_leak_rate"], 1 / 5)
        self.assertEqual(missed["toy_clean_kept_count"], 4)
        self.assertEqual(missed["toy_total_kept_count"], 5)
        self.assertEqual(missed["toy_leaks_kept_count"], 1)
        empty = multimodal_license_and_contamination_audit(speaker_cos_threshold=0)
        self.assertEqual(empty["toy_total_kept_count"], 0)
        self.assertIsNone(empty["toy_post_full_gate_leak_rate"])


class TestCh09SynchformerFilter(unittest.TestCase):
    def test_five_lag_recovery_and_itu_boundaries(self):
        suite = simulate_synchformer_five_lag_suite(seed=2026)
        self.assertTrue(suite["exact_lag_recovery"])
        self.assertEqual(suite["est_lags_ms"], [-240, -120, 0, 80, 200])
        self.assertEqual(suite["pass_mask"], [False, False, True, True, False])
        self.assertEqual(suite["n_passed_five_lags"], 2)
        self.assertFalse(suite["offscreen_clip"]["av_sync_pass"])
        self.assertEqual(suite["offscreen_clip"]["route"], "ROUTE_AUDIO_ONLY")
        self.assertLess(suite["offscreen_clip"]["sync_margin"], 0.20)

        # Exact ITU-R BT.1359-1 Δ_AV = t_video - t_audio in [-125, +45] ms
        # <=> cross-correlation lag tau_lag = t_audio - t_video = -Δ_AV in [-45, +125] ms
        rng = np.random.default_rng(9)
        v = rng.normal(0.0, 1.0, size=(300, 12))
        for lag_ms, expected_itu in ((-46, False), (-45, True), (0, True), (125, True), (126, False)):
            a = rng.normal(0.0, 1.0, size=(300, 12))
            if lag_ms >= 0:
                a[lag_ms:] = v[: 300 - lag_ms]
            else:
                a[: 300 + lag_ms] = v[-lag_ms:]
            res = synchformer_av_lag_scores(v, a, candidate_lags_ms=(-100, lag_ms, 180), fps=1000.0)
            self.assertEqual(res["est_lag_ms"], lag_ms)
            delta_av_ms = -int(res["est_lag_ms"])
            self.assertEqual(-125 <= delta_av_ms <= 45, expected_itu)
            self.assertEqual(res["in_itu_window"], expected_itu)
            self.assertEqual(res["av_sync_pass"], expected_itu)


class TestCh09ModelCollapse(unittest.TestCase):
    def test_collapse_fixed_point_and_monotonicity(self):
        evo = recursive_model_collapse_evolution(
            rho_reals=(0.0, 0.25, 0.50, 1.0),
            n_generations=10,
            sigma0_sq=1.0,
            gamma_dec=0.85,
            n_eff=100.0,
        )
        alpha = 0.85 * 0.99
        self.assertAlmostEqual(evo["alpha"], alpha, places=12)

        t0 = evo["trajectories"]["rho_0.00"]
        t25 = evo["trajectories"]["rho_0.25"]
        t50 = evo["trajectories"]["rho_0.50"]
        t100 = evo["trajectories"]["rho_1.00"]

        # Exact closed-form vs iterative recurrence and fixed-point invariance
        for tr in (t0, t25, t50, t100):
            self.assertLess(tr["closed_form_max_err"], 1e-14)
            self.assertLess(tr["fixed_point_residual"], 1e-14)

        # Pure synthetic collapses geometrically to 0; rho=1.0 preserves variance at 1.0 forever
        self.assertAlmostEqual(t0["sigma_inf_sq"], 0.0, places=12)
        self.assertAlmostEqual(t0["gen10_var"], alpha**10, places=12)
        self.assertAlmostEqual(t100["sigma_inf_sq"], 1.0, places=12)
        self.assertAlmostEqual(t100["gen10_var"], 1.0, places=12)

        # Higher real-data anchor strictly raises asymptotic variance floor & converges rapidly by Gen 50
        self.assertLess(t0["sigma_inf_sq"], t25["sigma_inf_sq"])
        self.assertLess(t25["sigma_inf_sq"], t50["sigma_inf_sq"])
        self.assertLess(t50["sigma_inf_sq"], t100["sigma_inf_sq"])
        self.assertLess(t25["gap_at_gen50"], 1e-9)
        self.assertLess(t50["gap_at_gen50"], 1e-14)

        # Worked Example 3(b) exact check
        ex3b = recursive_model_collapse_evolution(rho_reals=(0.0, 0.30), n_generations=8, gamma_dec=0.82, n_eff=None)
        self.assertAlmostEqual(float(ex3b["trajectories"]["rho_0.00"]["variance_by_gen"][8]), 0.82**8, places=12)
        self.assertAlmostEqual(float(ex3b["trajectories"]["rho_0.30"]["sigma_inf_sq"]), 0.30 / (1.0 - 0.70 * 0.82), places=12)


class TestCh09MultimodalPretrainingAndReplay(unittest.TestCase):
    def test_omni_modality_loss_limits_and_inactive_guard(self):
        losses = {
            "txt": np.full(40, 2.0),
            "img": np.array([], dtype=np.float64),  # Inactive modality must not trigger 0^(-gamma)
            "aud": np.full(125, 3.0),
            "vid": np.full(2560, 1.0),
        }
        r0 = omni_modality_balanced_loss(losses, gamma=0.0)
        r05 = omni_modality_balanced_loss(losses, gamma=0.5)
        r1 = omni_modality_balanced_loss(losses, gamma=1.0)

        # Shares sum to 1.0 and empty modality gets exact 0.0
        for res in (r0, r05, r1):
            self.assertAlmostEqual(sum(res["grad_shares"].values()), 1.0, places=12)
            self.assertEqual(res["grad_shares"]["img"], 0.0)
            self.assertFalse(math.isnan(res["total_loss"]))

        # gamma=0 equals global token-averaged loss; gamma=1 gives equal 1/3 per active modality
        global_avg = (40 * 2.0 + 125 * 3.0 + 2560 * 1.0) / 2725.0
        self.assertAlmostEqual(r0["total_loss"], global_avg, places=12)
        self.assertAlmostEqual(r1["grad_shares"]["txt"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(r1["total_loss"], 2.0, places=12)

        # Worked Example 3(a) exact share boost from 6.06% to 25.70%
        self.assertAlmostEqual(r0["grad_shares"]["txt"] + r0["grad_shares"]["aud"], 165.0 / 2725.0, places=12)
        expected_g05 = (math.sqrt(40.0) + math.sqrt(125.0)) / (math.sqrt(40.0) + math.sqrt(125.0) + math.sqrt(2560.0))
        self.assertAlmostEqual(r05["grad_shares"]["txt"] + r05["grad_shares"]["aud"], expected_g05, places=12)

    def test_exact_consistency_with_ch11_fig55_physics(self):
        rhos = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
        ch09_rep = text_replay_pareto_and_bound(replay_ratios=rhos)
        ch10_rep = voice_tax_replay_retention(rhos, n_steps=1000)

        # Bit-exact agreement with Ch 10 fig55(b) / E10-02 dynamics
        self.assertTrue(np.allclose(ch09_rep["text_acc"], ch10_rep["text_acc"], atol=1e-12))
        self.assertTrue(np.allclose(ch09_rep["audio_acc"], ch10_rep["audio_acc"], atol=1e-12))
        self.assertTrue(np.allclose(ch09_rep["joint_harmonic"], ch10_rep["joint_harmonic"], atol=1e-12))
        self.assertAlmostEqual(ch09_rep["optimal_replay_ratio"], 0.55, places=12)
        self.assertAlmostEqual(ch09_rep["optimal_joint_harmonic"], 0.7086, places=4)
        # At 100 steps the best grid point uses no replay. The upper bound then diverges,
        # but the retention curve itself is finite. Solve the scalar decay equation.
        for steps in (100, 1000):
            result = text_replay_pareto_and_bound([.05], n_steps=steps)
            decay = .0024 * .95 + .006 * .05
            drop = (.78 - .30) * (.0024 * .95 / decay) * (1 - math.exp(-decay * steps))
            self.assertAlmostEqual(result["voice_tax_drop"][0], drop, places=12)
            if steps == 100:
                self.assertEqual(result["optimal_replay_ratio"], 0.0)
                self.assertEqual(result["stages_1_to_3"][1]["text_drift_bound"], math.inf)

        # Eq. (9-10) forgetting bound decreases strictly with rho_txt and vanishes for MoLoRA (mu_iso=inf)
        finite_bounds = ch09_rep["drift_bound_eq09_10"][1:]
        self.assertTrue(np.all(np.diff(finite_bounds) < 0.0))
        self.assertAlmostEqual(float(ch09_rep["drift_bound_eq09_10"][-1]), 0.0, places=12)
        molora = text_replay_pareto_and_bound(replay_ratios=rhos, mu_iso=float("inf"))
        self.assertTrue(np.all(molora["drift_bound_eq09_10"] == 0.0))
        self.assertEqual(molora["stages_1_to_3"][1]["text_drift_bound"], 0.0)

        # Bit-exact agreement with Ch 10 fig55(a) 5-domain temperature scaling
        raw_5 = np.array([50.0, 25.0, 15.0, 8.0, 2.0])
        for t_mix in (1.0, 2.0, 3.0, 5.0):
            m09 = five_domain_temperature_mix(raw_5, t_mix=t_mix)
            m11 = temperature_scaled_mix(raw_5, t_mix=t_mix)
            self.assertTrue(np.allclose(m09["probs"], m11["probs"], atol=1e-12))
            self.assertAlmostEqual(m09["low_resource_boost"], m11["low_resource_boost"], places=12)


class TestCh09AriaAndWebDatasetPacking(unittest.TestCase):
    def test_aria_interleaving_clamping_and_webdataset_roofline(self):
        aria = aria_interleave_schedule(
            text_chunk_lens=(4, 4, 4, 4),
            speaking_rates_tps=(5.0, 3.5, 1.5, 8.0),
            frame_rate_hz=12.5,
            rho_min=2.0,
            rho_max=6.0,
        )
        # Exact ceil(clip(12.5 / r_spk, 2, 6) * 4) -> [10, 15, 24, 8]
        self.assertEqual([c["n_aud_aria"] for c in aria["chunks"]], [10, 15, 24, 8])
        self.assertLess(aria["max_chunk_wait_ms_aria"], aria["max_chunk_wait_ms_unclamped"])
        self.assertEqual(aria["total_interleaved_tokens"], 16 + 57)

        wds = webdataset_shard_throughput(
            n_clips=100_000,
            avg_clip_kb=256.0,
            clips_per_shard=1_000,
            posix_iops_per_file=3.0,
            random_iops_cap=3_000.0,
            seq_bandwidth_mb_s=1_200.0,
        )
        self.assertEqual(wds["n_shards"], 100)
        self.assertAlmostEqual(wds["metadata_iops_reduction"], 3000.0, places=12)
        self.assertGreater(wds["io_throughput_speedup"], 4.0)

    def test_varlen_packing_zero_leakage_and_ch11_consistency(self):
        rng = np.random.default_rng(2026)
        durs = np.clip(rng.lognormal(mean=1.85, sigma=0.78, size=256), 1.0, 45.0)
        p09 = sequence_packing_and_varlen_calculator(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=120.0)
        p11 = lhotse_dynamic_bucket_and_varlen(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=120.0)

        # Bit-exact consistency with Ch 10 sequence packing kernel
        self.assertAlmostEqual(p09["naive_pad_waste"], p11["naive_pad_waste"], places=12)
        self.assertAlmostEqual(p09["bucket_pad_waste"], p11["lhotse_pad_waste"], places=12)
        self.assertAlmostEqual(p09["varlen_pad_waste"], p11["varlen_pad_waste"], places=12)
        self.assertAlmostEqual(p09["attn_flop_speedup_varlen"], p11["attn_flop_speedup_varlen_vs_naive"], places=12)
        self.assertEqual(p09["cross_example_leakage"], 0.0)
        self.assertLess(p09["varlen_pad_waste"], p09["bucket_pad_waste"])
        self.assertLess(p09["bucket_pad_waste"], p09["naive_pad_waste"])


class TestCh09ExperimentsAndCLI(unittest.TestCase):
    def test_run_all_experiments_fast_deterministic_and_finite_json(self):
        t0 = time.perf_counter()
        res1 = run_all_experiments()
        elapsed = time.perf_counter() - t0
        res2 = run_all_experiments()

        self.assertEqual(list(res1.keys()), [f"E11-{i:02d}" for i in range(1, 13)])
        self.assertEqual(res1, res2)
        self.assertLess(elapsed, 1.0)
        # Strict JSON serialization with allow_nan=False guarantees zero NaN / Infinity
        payload = json.dumps(res1, allow_nan=False)
        self.assertGreater(len(payload), 200)

        # Count all non-colliding band outcomes for rational s = n / 100.
        for label, b, r in (("a", 16, 8), ("b", 32, 4)):
            for n in (85, 80, 75, 30):
                miss = (100**r - n**r)**b / 100**(b*r)
                got = res1["E11-03"][f"cfg_{label}_p_hit_s{n:03}"]
                self.assertLess(got, 1.0)
                self.assertAlmostEqual(got, 1 - miss, places=6)

        e04 = res1["E11-04"]
        self.assertAlmostEqual(e04["exercise_six_sources"]["commercial_clean_hours_after_filter"],
                               960 + .78 * 108.3)
        self.assertEqual(e04["extension_five_sources"]["commercial_clean_hours_after_filter"],
                         49400 + 44144 + 2490)
        self.assertFalse(e04["naive_mix_commercial_safe"])
        self.assertAlmostEqual(
            e04["commercial_clean_hours_after_filter"] + e04["blocked_hours"],
            e04["total_raw_hours"],
            places=6,
        )
        self.assertAlmostEqual(
            e04["clean_hour_fraction"],
            e04["commercial_clean_hours_after_filter"] / e04["total_raw_hours"],
            places=5,
        )

        # E09-09: Active uncertainty ranking must beat random 25% sampling by >2.5x density
        e09 = res1["E11-09"]
        self.assertGreater(e09["captured_kl_share"], 2.5 * e09["compute_budget_fraction"])
        self.assertEqual(e09["ood_recall_in_top4"], 1.0)

        # E09-10: Higher temperature strictly raises domain entropy and rare-domain epochs
        e10 = res1["E11-10"]
        self.assertLess(e10["entropy_bits_t1"], e10["entropy_bits_t3"])
        self.assertLess(e10["entropy_bits_t3"], e10["entropy_bits_t5"])
        self.assertTrue(e10["t3_within_4epoch_cap"])
        self.assertTrue(e10["t5_breaches_4epoch_cap"])

        # E09-11: Joint CPS + n-gram diversity filter eliminates all hallucinations leaked by DNSMOS
        e11 = res1["E11-11"]
        self.assertIsNone(distinct_4gram_ratio("abc"))
        self.assertEqual(distinct_4gram_ratio("abcd" * 2), 4 / 5)
        self.assertEqual(distinct_4gram_ratio("abcd" * 6), 4 / 21)
        self.assertGreater(e11["dnsmos_hallucination_leaks"], 0)
        self.assertEqual(e11["joint_gate_hallucination_leaks"], 0)
        self.assertEqual(e11["joint_gate_precision"], 1.0)
        self.assertEqual(e11["joint_gate_recall"], 1.0)

        # E09-12: Monotonic padding waste reduction & exact zero varlen cross-example leakage
        e12 = res1["E11-12"]
        self.assertLess(e12["varlen_pad_waste"], e12["bucket16_pad_waste"])
        self.assertLess(e12["bucket16_pad_waste"], e12["bucket4_pad_waste"])
        self.assertLess(e12["bucket4_pad_waste"], e12["naive_pad_waste"])
        self.assertEqual(e12["cross_example_leakage"], 0.0)

    def test_cli_flags_list_exercise_tier_trace_json_lang(self):
        # 1. --list in ZH and EN via subprocess
        cmd_base = [sys.executable, "-m", "codes.chapters.ch09.chapter09_experiments"]
        p_list = subprocess.run([*cmd_base, "--list"], capture_output=True, text=True, check=True)
        for i in range(1, 13):
            self.assertIn(f"E11-{i:02d}", p_list.stdout)

        p_list_en = subprocess.run([*cmd_base, "--list", "--lang", "en"], capture_output=True, text=True, check=True)
        self.assertIn("Exercise Catalog", p_list_en.stdout)
        self.assertIn("Synchformer", p_list_en.stdout)

        # 2. --exercise E09-02 --trace shows concrete 10-clip walkthrough
        p_trace = subprocess.run(
            [*cmd_base, "--exercise", "E11-02", "--trace"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("C01", p_trace.stdout)
        self.assertIn("C02", p_trace.stdout)
        self.assertIn("DROP@S6_asr", p_trace.stdout)
        self.assertIn("S6_asr_wer", p_trace.stdout)

        # 3. --tier 2 --json emits valid JSON containing only Tier 2 exercises (E09-02, E09-03, E09-04, E09-10)
        p_tier2 = subprocess.run(
            [*cmd_base, "--tier", "2", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        tier2_data = json.loads(p_tier2.stdout)
        self.assertEqual(list(tier2_data.keys()), ["E11-02", "E11-03", "E11-04", "E11-10"])

        # 4. Direct Python main(["--exercise", "E11-06", "--quiet"]) returns clean dict verifying fixed point 0.25/(1 - 0.75*0.85*0.99)
        quiet_res = ch09_cli_main(["--exercise", "E11-06", "--quiet"])
        self.assertEqual(list(quiet_res.keys()), ["E11-06"])
        expected_fp = 0.25 / (1.0 - 0.75 * (0.85 * 0.99))
        self.assertAlmostEqual(quiet_res["E11-06"]["rho25_sigma_inf_sq"], expected_fp, places=5)

        # 5. Unknown exercise fails cleanly with non-zero exit status
        p_bad = subprocess.run([*cmd_base, "--exercise", "E11-99"], capture_output=True, text=True, check=False)
        self.assertNotEqual(p_bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
