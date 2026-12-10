"""Independent unit tests for Appendices A, B, and C zero-GPU verification suites."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.appendix_a.core.numerical_traps import (
    run_all_traps,
    trap_01_softmax_overflow,
    trap_02_log_mel_eps_underflow,
    trap_03_htk_vs_slaney_mel_shift,
    trap_04_even_fsq_preshift_rounding,
    trap_05_tensor_axis_btq_vs_bqt,
    trap_06_otcfm_vs_ddpm_sign_flip,
    trap_07_cfg_w_vs_w_minus_1,
    trap_08_rtf_window_vs_hop,
    trap_09_binary_mib_vs_decimal_mb,
    trap_10_sim_o_vs_sim_r_mismatch,
    trap_11_ctc_blank_collapse_order,
    trap_12_causal_vs_symmetric_conv1d,
    trap_13_rope_theta_base_mismatch,
    trap_14_gqa_kv_head_broadcast,
    trap_15_whisper_normalizer_wer,
)
from codes.chapters.appendix_a.verify_appendix_a import verify_all as verify_app_a
from codes.chapters.appendix_b.core.cascade_triage import (
    LAYERS,
    diagnose_voice_fault,
    run_all_capstones,
    run_six_layer_triage_suite,
)
from codes.chapters.appendix_b.verify_appendix_b import verify_all as verify_app_b
from codes.chapters.appendix_c.verify_gate3 import (
    sample_heavy_tail_activations,
    sym_quant_sqnr_db,
    verify_all as verify_app_c,
    verify_sec_21_1_rl_preference_diffro,
    verify_sec_21_2_discrete_diffusion_elbo_vrpo,
    verify_sec_21_3_infonce_mi_and_psd_fad,
    verify_sec_21_4_foa_intensity_and_so3,
    verify_sec_21_5_kingman_gg1_and_ctmc_turn,
    verify_sec_21_6_hessian_quant_bound,
)


class TestAppendixANumericalTraps(unittest.TestCase):
    def test_e19_01_to_e19_05_signal_codec_traps(self):
        r1 = trap_01_softmax_overflow()
        self.assertTrue(r1["naive_fp16_has_nan"])
        self.assertTrue(r1["naive_fp64_has_nan"])
        self.assertTrue(r1["twostep_fp32_underflow_is_inf"])
        self.assertLess(r1["fused_fp32_underflow_err"], 1e-4)
        self.assertLess(r1["safe_fp64_max_err"], 1e-14)
        # Exact pen-and-paper check for logits [2, 1, 0]: e^0 / (1 + e^-1 + e^-2)
        p0_hand = 1.0 / (1.0 + math.exp(-1.0) + math.exp(-2.0))
        self.assertAlmostEqual(r1["ref_probs"][0], p0_hand, places=5)

        r2 = trap_02_log_mel_eps_underflow()
        self.assertTrue(r2["naive_has_neg_inf"])
        self.assertAlmostEqual(r2["log_tiny_silence"], math.log(1e-12), places=3)
        self.assertAlmostEqual(r2["log_clamped_silence"], math.log(1e-5), places=3)
        self.assertEqual(r2["grad_clamped_at_zero"], 0.0)

        r3 = trap_03_htk_vs_slaney_mel_shift()
        self.assertGreater(r3["max_center_diff_hz"], 100.0)
        self.assertNotEqual(r3["f1_peak_band_htk"], r3["f1_peak_band_slaney"])

        r4 = trap_04_even_fsq_preshift_rounding()
        self.assertEqual(r4["naive_postshift_unique_count"], 3)
        self.assertEqual(r4["naive_overshoot_unique_count"], 5)
        self.assertEqual(r4["preshift_unique_count"], 4)
        self.assertEqual(r4["mentzer_unique_count"], 4)
        # Exact 4D dead-code fraction: 1 - (3/4)^4 = 175/256 = 68.359375%
        self.assertAlmostEqual(r4["dead_code_pct_4d_buggy"], (1.0 - (3.0 / 4.0) ** 4) * 100.0, places=3)

        r5 = trap_05_tensor_axis_btq_vs_bqt()
        self.assertLess(r5["buggy_reshape_snr_db"], 0.0)
        self.assertEqual(r5["swapaxes_roundtrip_err"], 0.0)

    def test_e19_06_to_e19_10_flow_metrics_units_traps(self):
        r6 = trap_06_otcfm_vs_ddpm_sign_flip()
        self.assertEqual(r6["otcfm_endpoint_err"], 0.0)
        self.assertEqual(r6["ddpm_correct_sign_err"], 0.0)
        # Exact 2 * ||[3, -2]||_2 = 2 * sqrt(13)
        self.assertAlmostEqual(r6["sign_flip_endpoint_err"], 2.0 * math.sqrt(13.0), places=5)

        r7 = trap_07_cfg_w_vs_w_minus_1()
        self.assertLess(r7["converted_equivalence_err"], 1e-14)
        # Error of passing w into Form B instead of w-1 equals ||v_c - v_u||_2 = sqrt(1.2^2 + 1.0^2)
        self.assertAlmostEqual(r7["buggy_velocity_l2_err"], math.hypot(1.2, 1.0), places=5)

        r8 = trap_08_rtf_window_vs_hop()
        self.assertAlmostEqual(r8["rtf_wrong_window"], 100.0 / 320.0, places=4)
        self.assertAlmostEqual(r8["rtf_true_hop"], 100.0 / 80.0, places=4)
        self.assertAlmostEqual(r8["accumulated_queue_lag_10s_ms"], 2500.0, places=2)

        r9 = trap_09_binary_mib_vs_decimal_mb()
        self.assertAlmostEqual(r9["gib_vs_gb_pct"], ((1024 ** 3) / (1000 ** 3) - 1.0) * 100.0, places=3)
        self.assertAlmostEqual(r9["kbps_vs_KiBps_error_factor"], 8.0 * 1024.0 / 1000.0, places=3)

        r10 = trap_10_sim_o_vs_sim_r_mismatch()
        self.assertGreater(r10["sim_r"], r10["sim_o"] + 0.1)
        self.assertLess(r10["analytic_match_err"], 1e-12)

    def test_e19_11_to_e19_15_ctc_conv_rope_gqa_wer_traps(self):
        r11 = trap_11_ctc_blank_collapse_order()
        self.assertTrue(r11["correct_matches_expected"])
        self.assertEqual(r11["double_a_correct"], "aa")
        self.assertEqual(r11["double_a_buggy"], "a")
        self.assertEqual(r11["book_correct"], "book")
        self.assertEqual(r11["book_buggy"], "bok")

        r12 = trap_12_causal_vs_symmetric_conv1d()
        self.assertEqual(r12["causal_future_leak_max"], 0.0)
        self.assertGreater(r12["symmetric_future_leak_max"], 0.5)
        self.assertEqual(r12["symmetric_lookahead_samples"], 7)

        r13 = trap_13_rope_theta_base_mismatch()
        self.assertLess(r13["same_base_shift_invariance_err"], 1e-13)
        self.assertGreater(r13["mixed_base_shift_invariance_err"], 0.02)
        self.assertGreater(r13["score_lag_3000_theta_1m"], 0.0)
        self.assertLess(r13["score_lag_3000_theta_10k"], 0.0)

        r14 = trap_14_gqa_kv_head_broadcast()
        self.assertEqual(r14["corrupted_query_heads"], [1, 3, 4, 6])
        self.assertEqual(r14["max_abs_err"], 4.0)

        r15 = trap_15_whisper_normalizer_wer()
        self.assertEqual(r15["wer_custom_rules_pct"], 0.0)
        self.assertAlmostEqual(r15["wer_generic_rules_pct"], 28.57, places=2)
        self.assertEqual(r15["wer_raw_pct"], 100.0)
        self.assertGreater(r15["wer_basic_pct"], 70.0)

    def test_appendix_a_runner_speed_and_completeness(self):
        t0 = time.perf_counter()
        rep = verify_app_a()
        elapsed = time.perf_counter() - t0
        self.assertEqual(rep["count"], 15)
        self.assertEqual(set(rep["results"].keys()), {f"E20-{i:02d}" for i in range(1, 16)})
        self.assertLess(elapsed, 0.4)


class TestAppendixBTriageAndCapstones(unittest.TestCase):
    def test_six_layer_triage_engine_and_healthy_state(self):
        suite = run_six_layer_triage_suite()
        self.assertEqual(suite["total"], 12)
        self.assertEqual(suite["correct"], 12)
        self.assertEqual(suite["accuracy"], 1.0)
        covered_layers = {row["expected"] for row in suite["details"]}
        self.assertEqual(covered_layers, set(LAYERS))

        healthy = diagnose_voice_fault({"erle_db": 28.0, "effective_bw_hz": 12000.0, "rtf_hop": 0.25})
        self.assertEqual(healthy["layer"], "HEALTHY")
        self.assertEqual(healthy["severity"], 0.0)

    def test_upstream_physical_fault_priority_over_downstream_symptom(self):
        # When AEC is bypassed (ERLE=2 dB) AND backchannel false interruption spikes, root cause must be Layer 1!
        diag = diagnose_voice_fault({"erle_db": 2.0, "bc_false_interrupt_rate": 0.65})
        self.assertEqual(diag["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertEqual(diag["fault_code"], "AEC_REFERENCE_BYPASS")

        # P1-24: Layer-1 upstream physical breaks strictly dominate high-severity L5/L6 faults
        diag_bw = diagnose_voice_fault({"effective_bw_hz": 3400.0, "rtf_hop": 2.5, "barge_in_phantom_ratio": 0.9})
        self.assertEqual(diag_bw["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertEqual(diag_bw["fault_code"], "HFP_OR_PSTN_NARROWBAND")

        diag_erle = diagnose_voice_fault({"erle_db": 9.0, "bc_false_interrupt_rate": 0.95, "rtf_hop": 3.0})
        self.assertEqual(diag_erle["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertEqual(diag_erle["fault_code"], "AEC_REFERENCE_BYPASS")

        # P1-24 / P0-19: Asymmetric EBU R37 [-60 ms audio lag, +40 ms audio lead] lip-sync window
        d_lead_breach = diagnose_voice_fault({"av_skew_ms": 50.0})
        self.assertEqual(d_lead_breach["layer"], "L3_BACKBONE_KV_TMROPE")
        self.assertEqual(d_lead_breach["fault_code"], "TMROPE_MULTICLOCK_DRIFT")
        self.assertEqual(diagnose_voice_fault({"av_skew_ms": 40.0})["layer"], "HEALTHY")
        self.assertEqual(diagnose_voice_fault({"av_skew_ms": -50.0})["layer"], "HEALTHY")
        self.assertEqual(diagnose_voice_fault({"av_skew_ms": -60.0})["layer"], "HEALTHY")
        d_lag_breach = diagnose_voice_fault({"av_skew_ms": -75.0})
        self.assertEqual(d_lag_breach["layer"], "L3_BACKBONE_KV_TMROPE")
        self.assertEqual(d_lag_breach["fault_code"], "TMROPE_MULTICLOCK_DRIFT")

    def test_appendix_b_capstones_and_speed(self):
        t0 = time.perf_counter()
        rep = verify_app_b()
        elapsed = time.perf_counter() - t0
        self.assertEqual(rep["count"], 8)
        self.assertEqual(set(rep["results"].keys()), {f"E21-{i:02d}" for i in range(1, 9)})
        self.assertLess(elapsed, 0.4)

        # Spot-check analytical identities inside the 8 multi-layer fault-triage cards
        r = rep["results"]
        self.assertEqual(r["E21-01"]["layer"], "L1_ACOUSTIC_CLIENT")
        self.assertAlmostEqual(r["E21-04"]["grpo_collapse_p95_pct"], (0.95 ** 8 + 0.05 ** 8) * 100.0, places=2)
        self.assertAlmostEqual(r["E21-05"]["phantom_unplayed_ratio"], 1.0 - 0.15, places=6)
        self.assertAlmostEqual(r["E21-08"]["self_hosted_breakeven_min_mo"], 18000.0 / (0.045 - 0.005), places=1)
        self.assertEqual(r["E21-08"]["six_layer_triage_accuracy"], 1.0)
        self.assertEqual(r["E21-08"]["six_layer_cases_passed"], 12)


class TestAppendixCGate3Proofs(unittest.TestCase):
    def test_sec_21_1_and_21_2_identities(self):
        s1 = verify_sec_21_1_rl_preference_diffro()
        self.assertLess(s1["baseline_bias_err"], 1e-14)
        self.assertLess(s1["dpo_partition_cancel_err"], 1e-13)
        self.assertLess(s1["dpo_grad_err"], 1e-9)
        self.assertLess(s1["simpo_grad_err"], 1e-9)
        self.assertLess(s1["diffro_grad_err"], 1e-9)
        self.assertLess(s1["k3_unbiased_err"], 1e-14)
        self.assertGreater(s1["gspo_log_var_reduction_x"], 40.0)

        s2 = verify_sec_21_2_discrete_diffusion_elbo_vrpo()
        self.assertLess(s2["idempotency_err"], 1e-15)
        self.assertLess(s2["expm_match_err"], 1e-13)
        self.assertLess(s2["discrete_to_cont_elbo_err"], 2e-3)
        self.assertGreater(s2["vrpo_var_reduction_x"], 100.0)

    def test_sec_21_3_and_21_4_identities(self):
        s3 = verify_sec_21_3_infonce_mi_and_psd_fad()
        self.assertLess(s3["infonce_bound_k4"], s3["infonce_bound_k16"])
        self.assertLess(s3["infonce_bound_k16"], s3["infonce_bound_k64"])
        self.assertLess(s3["infonce_bound_k64"], s3["true_mi_nats"])
        self.assertLess(s3["fad_diag_err"], 1e-12)
        self.assertGreaterEqual(s3["rankdef_psd_fad"], 0.0)

        s4 = verify_sec_21_4_foa_intensity_and_so3()
        self.assertLess(s4["doa_err_deg"], 1e-11)
        self.assertLess(s4["free_field_diffuseness"], 1e-11)
        self.assertAlmostEqual(s4["isotropic_diffuseness"], 1.0, places=11)
        self.assertLess(s4["wigner_d1_equivariance_err"], 1e-14)
        self.assertEqual(s4["mono_downmix_intensity_norm"], 0.0)

    def test_sec_21_5_and_21_6_identities(self):
        s5 = verify_sec_21_5_kingman_gg1_and_ctmc_turn()
        self.assertAlmostEqual(s5["mm1_wq_rho08_ms"], 80.0, places=9)
        self.assertAlmostEqual(s5["md1_wq_rho08_ms"], 40.0, places=9)
        self.assertLess(s5["semigroup_err"], 1e-13)
        self.assertLess(s5["prob_conserv_err"], 1e-13)
        self.assertLess(s5["stat_resid_err"], 1e-14)
        self.assertAlmostEqual(s5["p_sys_takeover"], 2.8 / 4.0, places=6)

        s6 = verify_sec_21_6_hessian_quant_bound()
        self.assertLess(s6["hessian_trace_rel_err"], 0.02)
        self.assertLess(s6["kkt_budget_err"], 1e-13)
        self.assertLess(s6["kkt_stationarity_err"], 1e-13)
        self.assertGreater(s6["kkt_loss_reduction_x"], 10.0)
        # P0-12 & P0-19: shared finite-4th-moment heavy-tail generator + full 2^B-level 2-bit non-inversion
        ht = sample_heavy_tail_activations()
        self.assertAlmostEqual(s6["kurtosis_heavy"], round(ht["kurtosis_heavy"], 2), places=12)
        self.assertAlmostEqual(s6["sqnr_4bit_drop_db"], round(ht["sqnr_4bit_drop_db"], 2), places=12)
        self.assertGreater(s6["kurtosis_heavy"], 10.0 * s6["kurtosis_gauss"])
        self.assertGreater(s6["sqnr_4bit_drop_db"], 8.0)
        self.assertGreater(sym_quant_sqnr_db(ht["x_gauss"], 2), sym_quant_sqnr_db(ht["x_heavy"], 2))

    def test_gate3_runner_speed(self):
        t0 = time.perf_counter()
        rep = verify_app_c()
        elapsed = time.perf_counter() - t0
        self.assertEqual(set(rep["sections"].keys()), {"22.1", "22.2", "22.3", "22.4", "22.5", "22.6"})
        self.assertLess(elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
