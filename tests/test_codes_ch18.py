"""Independent unit tests for Chapter 18 zero-GPU core kernels, E18-01..E18-14
experiments, and 10 deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import wave

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch18.chapter18_experiments import run_all_experiments
from codes.chapters.ch18.core.tonal_clinical_bio_toy import (
    analytical_vad_cutoff_prob,
    articulatory_inverse_mapping,
    articulatory_rate_comparison,
    bearing_bpfo_hz,
    clinical_confounding_shortcut_sim,
    code_switching_fertility_and_lid_drift,
    dcase_domain_shift_anomaly_eval,
    ecog_streaming_latency_budget,
    envelope_spectrum_bpfo_probe,
    fsq_quantize_vector,
    htk_hz_to_mel,
    hz_to_semitones,
    mandarin_four_tone_f0_contours,
    mel_local_bandwidth_hz,
    nyquist_foldover_hz,
    perch_prototype_transfer_sim,
    respiratory_acoustic_features,
    roc_auc_exact,
    semitones_to_hz,
    simulate_tonal_quantization_collapse,
    stuttering_vad_cutoff_simulator,
    synthesize_bearing_signal,
    vowel_space_area_and_fcr,
    whisper_chunk_truncation_audit,
)
from codes.chapters.ch18.examples.generate_ch18_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    SAMPLE_RATE,
    check_audio,
)


def _read_wav_float(path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0


def _estimate_segment_f0_autocorr(seg: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Independent autocorrelation pitch estimator on a voiced vowel segment."""
    x = seg - float(np.mean(seg))
    n = x.size
    ac = np.correlate(x, x, mode="full")[n - 1 :]
    lag_min = int(sample_rate / 380.0)
    lag_max = int(sample_rate / 90.0)
    best_lag = lag_min + int(np.argmax(ac[lag_min : lag_max + 1]))
    return float(sample_rate / best_lag)


class TestChapter18TonalAndCodeSwitching(unittest.TestCase):
    def test_semitone_exact_inverse_and_transposition_invariance(self):
        freqs = np.array([110.0, 160.0, 220.0, 320.0, 440.0])
        st = hz_to_semitones(freqs, f_ref_hz=160.0)
        # Doubling frequency equals exact +12.0 semitones
        self.assertAlmostEqual(float(st[3] - st[1]), 12.0, places=14)
        self.assertAlmostEqual(float(st[2] - st[0]), 12.0, places=14)
        rec = semitones_to_hz(st, f_ref_hz=160.0)
        self.assertTrue(np.allclose(rec, freqs, atol=1e-12))

        c_low = mandarin_four_tone_f0_contours(n_frames=50, f_ref_hz=120.0)
        c_high = mandarin_four_tone_f0_contours(n_frames=50, f_ref_hz=250.0)
        for key in ("T1_55", "T2_35", "T3_214", "T4_51"):
            st_low = hz_to_semitones(c_low[key]["f0_hz"], 120.0)
            st_high = hz_to_semitones(c_high[key]["f0_hz"], 250.0)
            self.assertTrue(np.allclose(st_low, st_high, atol=1e-13))
        # Structural signs of the 4 tones: T1 flat, T2 rising, T3 convex dipping, T4 falling
        self.assertAlmostEqual(float(c_low["T1_55"]["slope_st"]), 0.0, places=12)
        self.assertGreater(float(c_low["T2_35"]["slope_st"]), 4.0)
        self.assertGreater(float(c_low["T3_214"]["curv_st"]), 10.0)
        self.assertLess(float(c_low["T4_51"]["slope_st"]), -8.0)

    def test_fsq_analytical_error_bound_and_tonal_collapse_recovery(self):
        rng = np.random.default_rng(181)
        scales = np.array([8.0, 12.0, 16.0])
        levels = (5, 7, 9)
        x = rng.uniform(-scales, scales, size=(200, 3))
        x_hat, codes = fsq_quantize_vector(x, levels=levels, scale=scales)
        # Analytical maximum rounding error per channel is exactly scale_d / (L_d - 1)
        max_bound = scales / (np.asarray(levels, dtype=np.float64) - 1.0)
        actual_max_err = np.max(np.abs(x_hat - x), axis=0)
        self.assertTrue(np.all(actual_max_err <= max_bound + 1e-12))
        self.assertTrue(np.all((codes >= 0) & (codes < 5 * 7 * 9)))

        res = simulate_tonal_quantization_collapse(seed=1802)
        self.assertLess(res["semantic_tone_acc"], 0.35)
        self.assertLess(res["semantic_f0_var_retained"], 0.10)
        self.assertGreater(res["toneunit_fsq_tone_acc"], 0.95)
        self.assertLess(res["toneunit_fsq_f0_rmse_st"], res["semantic_f0_rmse_st"] * 0.6)
        self.assertGreater(res["residual_vq_tone_acc"], 0.95)
        self.assertLess(res["residual_vq_f0_rmse_st"], 1.0)

    def test_code_switching_cmi_and_lid_prior_flip(self):
        cs = code_switching_fertility_and_lid_drift()
        self.assertAlmostEqual(cs["cmi_zh_en_percent"], 37.5, places=12)
        self.assertAlmostEqual(cs["cmi_mono_percent"], 0.0, places=12)
        self.assertGreater(cs["fertility_ratio_yoruba_vs_en"], 2.5)
        self.assertFalse(cs["mono_lid_correct"])
        self.assertTrue(cs["lal_correct"])


class TestChapter18AccessibilityAndClinical(unittest.TestCase):
    def test_vad_cutoff_tail_probability_and_adaptive_rescue(self):
        # At median exp(mu_log), log-normal tail probability is exact 0.5
        mu_log = 6.75
        self.assertAlmostEqual(analytical_vad_cutoff_prob(math.exp(mu_log), mu_log=mu_log, sigma_log=0.45), 0.5, places=12)
        # Strictly monotone decreasing with hangover
        p600 = analytical_vad_cutoff_prob(600.0)
        p1200 = analytical_vad_cutoff_prob(1200.0)
        p2000 = analytical_vad_cutoff_prob(2000.0)
        self.assertGreater(p600, p1200)
        self.assertGreater(p1200, p2000)

        sim = stuttering_vad_cutoff_simulator(
            block_durations_ms=[350.0, 900.0, 1250.0, 1600.0, 2200.0],
            continuation_probs=[0.85, 0.90, 0.92, 0.95, 0.90],
            disfluency_scores=[0.6, 0.8, 0.9, 0.9, 0.8],
            default_hangover_ms=600.0,
            adaptive_base_ms=600.0,
            adaptive_max_extra_ms=1400.0,
        )
        # Default cuts 4/5 blocks (>600 ms); adaptive rescues 900, 1250, 1600 ms leaving only 2200 ms
        self.assertEqual(sim["default_cutoff_count"], 4)
        self.assertEqual(sim["adaptive_cutoff_count"], 1)
        self.assertAlmostEqual(sim["rescued_fraction_of_cutoffs"], 0.75, places=12)

    def test_vsa_exact_triangle_area_fcr_and_whisper_truncation(self):
        # Right triangle with legs 400 Hz and 1000 Hz -> exact area = 0.5 * 400 * 1000 = 200,000 Hz^2
        res_rect = vowel_space_area_and_fcr(600.0, 1000.0, 200.0, 2000.0, 200.0, 1000.0)
        self.assertAlmostEqual(res_rect["vsa_hz2"], 200000.0, places=9)
        # Degenerate collapsed vowel space (all vowels at schwa (500, 1500)) -> VSA == 0, FCR == 2.0
        res_col = vowel_space_area_and_fcr(500.0, 1500.0, 500.0, 1500.0, 500.0, 1500.0)
        self.assertAlmostEqual(res_col["vsa_hz2"], 0.0, places=12)
        self.assertAlmostEqual(res_col["fcr"], 2.0, places=12)

        tr = whisper_chunk_truncation_audit(n_words=45, speaking_rate_wpm=60.0, chunk_sec=30.0)
        self.assertAlmostEqual(tr["utterance_sec"], 45.0, places=12)
        self.assertTrue(tr["exceeds_chunk"])
        self.assertAlmostEqual(tr["truncated_fraction"], 1.0 / 3.0, places=12)

    def test_roc_auc_exact_and_coppock_confounding_trap(self):
        # Perfect separation -> AUC = 1.0, pAUC(0.1) = 1.0
        y_perf = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        s_perf = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        r_perf = roc_auc_exact(y_perf, s_perf, max_fpr=0.25)
        self.assertAlmostEqual(r_perf["auc"], 1.0, places=14)
        self.assertAlmostEqual(r_perf["pauc_mcclish"], 1.0, places=14)

        # Complete inversion -> AUC = 0.0
        self.assertAlmostEqual(roc_auc_exact(y_perf, -s_perf)["auc"], 0.0, places=14)
        # Exact tie -> AUC = 0.5, McClish pAUC = 0.5
        r_tie = roc_auc_exact(y_perf, np.ones_like(s_perf), max_fpr=0.25)
        self.assertAlmostEqual(r_tie["auc"], 0.5, places=14)
        self.assertAlmostEqual(r_tie["pauc_mcclish"], 0.5, places=14)

        # Manual 4-point check: scores [0.9(1), 0.7(0), 0.5(1), 0.2(0)] -> 3/4 concordant pairs = 0.75
        r_man = roc_auc_exact(np.array([1, 0, 1, 0]), np.array([0.9, 0.7, 0.5, 0.2]))
        self.assertAlmostEqual(r_man["auc"], 0.75, places=14)

        # Coppock (2024) confounding trap verification
        cf = clinical_confounding_shortcut_sim(seed=1806)
        self.assertGreater(cf["naive_spurious_auc_random_split"], 0.82)
        self.assertGreater(cf["naive_device_leakage_auc"], 0.92)
        self.assertLess(cf["naive_auc_balanced_deconfounded"], 0.58)
        self.assertLess(cf["naive_auc_device_inverted_site"], 0.25)
        # De-confounded projection preserves positive biomarker signal even under device inversion
        self.assertGreater(cf["deconfounded_auc_balanced"], cf["naive_auc_balanced_deconfounded"] + 0.05)
        self.assertGreater(cf["deconfounded_auc_device_inverted"], 0.52)


class TestChapter18NeuroAndBioIndustrial(unittest.TestCase):
    def test_ecog_latency_and_aai_kkt_optimality(self):
        ec = ecog_streaming_latency_budget()
        self.assertTrue(ec["sub_1s_streaming"])
        self.assertGreater(ec["latency_reduction_ratio"], 10.0)
        self.assertGreater(ec["exceeds_hearing_aid_wall_ratio"], 20.0)

        # Finite-difference check that articulatory_inverse_mapping satisfies exact first-order optimality
        rng = np.random.default_rng(1809)
        t_steps, d_ac, m_art = 16, 5, 3
        a_mat = rng.standard_normal((d_ac, m_art))
        y_obs = rng.standard_normal((t_steps, d_ac))
        lam = 0.75
        sol = articulatory_inverse_mapping(y_obs, a_mat, lambda_kin=lam)
        self.assertLess(sol["kkt_grad_norm"], 1e-10)

        # Perturbing optimal u_hat in any direction strictly increases objective
        u_opt = sol["u_hat"]
        delta = rng.standard_normal(u_opt.shape) * 1e-3
        d2 = np.zeros((t_steps - 2, t_steps))
        for i in range(t_steps - 2):
            d2[i, i] = 1.0
            d2[i, i + 1] = -2.0
            d2[i, i + 2] = 1.0

        def _obj(u_mat: np.ndarray) -> float:
            return float(np.sum((u_mat @ a_mat.T - y_obs) ** 2) + lam * np.sum((d2 @ u_mat) ** 2))

        self.assertGreater(_obj(u_opt + delta), _obj(u_opt))
        self.assertGreater(_obj(u_opt - delta), _obj(u_opt))

        rates = articulatory_rate_comparison(duration_s=60.0)
        self.assertGreater(rates["ssl_hubert_50hz"]["tokens_or_frames"], rates["sylber2_4p5hz_syllabic"]["tokens_or_frames"] * 10.0)

    def test_mel_derivative_aliasing_perch_bearing_and_dcase(self):
        # Numerical finite-difference verification of HTK Mel local bandwidth df/dm * delta_m
        n_mels, f_min, f_max = 80, 0.0, 8000.0
        delta_m = (float(htk_hz_to_mel(f_max)) - float(htk_hz_to_mel(f_min))) / (n_mels + 1)
        for f_test in (300.0, 2000.0, 6000.0):
            eps = 1e-2
            dm_df = (float(htk_hz_to_mel(f_test + eps)) - float(htk_hz_to_mel(f_test - eps))) / (2.0 * eps)
            expected_bw = delta_m / dm_df
            actual_bw = float(mel_local_bandwidth_hz(f_test, n_mels=n_mels, f_min=f_min, f_max=f_max))
            self.assertAlmostEqual(actual_bw, expected_bw, places=6)

        # Exact ratio (700 + 6000) / (700 + 300) == 6.7
        r_6k = float(mel_local_bandwidth_hz(6000.0) / mel_local_bandwidth_hz(300.0))
        self.assertAlmostEqual(r_6k, 6.7, places=12)

        # Exact Nyquist foldover checks
        self.assertAlmostEqual(nyquist_foldover_hz(3500.0, 8000.0), 3500.0, places=12)
        self.assertAlmostEqual(nyquist_foldover_hz(6200.0, 8000.0), 1800.0, places=12)
        self.assertAlmostEqual(nyquist_foldover_hz(45000.0, 16000.0), 3000.0, places=12)

        # Perch 2.0 transfer gain
        perch = perch_prototype_transfer_sim(seed=1812)
        self.assertGreater(perch["fine_grained_effective_rank"], perch["coarse_effective_rank"] * 5.0)
        self.assertGreater(perch["transfer_gain_pp"], 25.0)

        # Bearing BPFO exact formula & envelope probe
        bpfo = bearing_bpfo_hz(n_balls=9, shaft_hz=30.0, ball_diam_mm=8.2, pitch_diam_mm=40.0, contact_angle_deg=0.0)
        self.assertAlmostEqual(bpfo, 0.5 * 9 * 30.0 * (1.0 - 8.2 / 40.0), places=12)
        h_sig = synthesize_bearing_signal(40960, 16000, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.0, seed=1813)
        f_sig = synthesize_bearing_signal(40960, 16000, shaft_hz=30.0, bpfo_hz=bpfo, fault_severity=0.72, seed=1813)
        ph = envelope_spectrum_bpfo_probe(h_sig, 16000, bpfo)
        pf = envelope_spectrum_bpfo_probe(f_sig, 16000, bpfo)
        self.assertLess(abs(pf["detected_bpfo_hz"] - bpfo), 1.5)
        self.assertGreater(pf["bpfo_1x_snr_db"] - ph["bpfo_1x_snr_db"], 20.0)

        # DCASE domain shift collapse + adaptation & dual-mic recovery
        dc = dcase_domain_shift_anomaly_eval(seed=1814)
        self.assertLess(dc["mixed_unadapt_mahal_pauc01"], dc["src_mahal_pauc01"] - 0.15)
        self.assertGreater(dc["mixed_adapt_mahal_pauc01"], dc["mixed_unadapt_mahal_pauc01"] + 0.15)
        self.assertAlmostEqual(
            dc["empirical_mahal_shift_inflation"], dc["analytic_mahal_shift_inflation"], delta=10.0
        )
        self.assertGreater(dc["dcase26_dual_mic_clean_pauc01"], dc["dcase26_single_mic_noisy_pauc01"] + 0.25)

        # P1-23: envelope_spectrum_bpfo_probe at minimum n=512 & dcase_domain_shift_anomaly_eval for arbitrary dim>=4
        p_short = envelope_spectrum_bpfo_probe(f_sig[:512], 16000, bpfo)
        self.assertTrue(math.isfinite(p_short["bpfo_1x_snr_db"]))
        self.assertTrue(math.isfinite(p_short["detected_bpfo_hz"]))
        for d_test in (4, 6, 16):
            dc_d = dcase_domain_shift_anomaly_eval(dim=d_test, ae_rank=min(4, d_test - 1), seed=1814)
            self.assertTrue(math.isfinite(dc_d["src_mahal_auc"]))
            self.assertGreaterEqual(dc_d["src_mahal_auc"], 0.0)
            self.assertLessEqual(dc_d["src_mahal_auc"], 1.0)


class TestChapter18ExperimentsAndAudioAssets(unittest.TestCase):
    def test_all_14_experiments_fast_and_consistent(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertEqual(len(res), 14)
        for idx in range(1, 15):
            self.assertIn(f"E18-{idx:02d}", res)

        self.assertLess(res["E18-01"]["speaker_transposition_err_st"], 1e-13)
        self.assertLess(res["E18-02"]["semantic_tone_acc"], 0.35)
        self.assertGreater(res["E18-02"]["toneunit_fsq_tone_acc"], 0.95)
        self.assertFalse(res["E18-03"]["mono_lid_correct"])
        self.assertTrue(res["E18-03"]["lal_correct"])
        self.assertGreater(res["E18-04"]["rescued_fraction"], 0.85)
        self.assertGreater(res["E18-05"]["vsa_collapse_percent"], 60.0)
        self.assertGreater(res["E18-06"]["naive_spurious_auc_random"], 0.80)
        self.assertLess(res["E18-06"]["naive_auc_balanced_deconf"], 0.58)
        self.assertGreater(res["E18-07"]["cough_excess_kurtosis"], 20.0)
        self.assertGreater(res["E18-07"]["wheeze_tonal_peak_db"], 40.0)
        self.assertTrue(res["E18-08"]["sub_1s_streaming"])
        self.assertLess(res["E18-09"]["kkt_grad_norm"], 1e-10)
        self.assertGreater(res["E18-09"]["rmse_reduction_x"], 2.0)
        self.assertGreater(res["E18-10"]["compression_vs_50hz_x"], 10.0)
        self.assertAlmostEqual(res["E18-11"]["coarsening_ratio_6k_vs_300"], 6.7, places=3)
        self.assertGreater(res["E18-12"]["transfer_gain_pp"], 25.0)
        self.assertGreater(res["E18-13"]["fault_bpfo_1x_snr_db"], 30.0)
        self.assertGreater(res["E18-14"]["mixed_adapt_mahal_pauc01"], res["E18-14"]["mixed_unadapt_mahal_pauc01"] + 0.15)

    def test_ch18_10_wavs_shared_gains_and_physical_disk_verification(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(len(manifest["files"]), 10)
        by_name = {item["filename"]: item for item in manifest["files"]}
        self.assertEqual(set(by_name.keys()), set(EXPECTED_WAVS))

        # Verify shared export gains within each of the 5 contrast groups
        groups = [
            ("ch18_mandarin_4tones_clean.wav", "ch18_mandarin_4tones_collapsed.wav"),
            ("ch18_stutter_block_prolong.wav", "ch18_dysarthric_slurred.wav"),
            ("ch18_respiratory_dry_cough.wav", "ch18_respiratory_wheeze.wav"),
            ("ch18_birdsong_fm_chirp.wav", "ch18_birdsong_aliased_8k.wav"),
            ("ch18_bearing_healthy.wav", "ch18_bearing_fault_bpfo.wav"),
        ]
        for a_name, b_name in groups:
            self.assertEqual(by_name[a_name]["export_gain"], by_name[b_name]["export_gain"])

        # Group A physical verification directly from disk WAVs:
        # Clean T1 (high ~240 Hz) vs T3 mid-dip (low ~135 Hz) differ strongly; collapsed flattens both to ~192 Hz
        w_tclean = _read_wav_float(AUDIO_DIR / "ch18_mandarin_4tones_clean.wav")
        w_tcol = _read_wav_float(AUDIO_DIR / "ch18_mandarin_4tones_collapsed.wav")
        f0_t1_clean = _estimate_segment_f0_autocorr(w_tclean[int(0.20 * SAMPLE_RATE) : int(0.45 * SAMPLE_RATE)])
        f0_t3_clean = _estimate_segment_f0_autocorr(w_tclean[int(1.48 * SAMPLE_RATE) : int(1.66 * SAMPLE_RATE)])
        f0_t1_col = _estimate_segment_f0_autocorr(w_tcol[int(0.20 * SAMPLE_RATE) : int(0.45 * SAMPLE_RATE)])
        f0_t3_col = _estimate_segment_f0_autocorr(w_tcol[int(1.48 * SAMPLE_RATE) : int(1.66 * SAMPLE_RATE)])
        self.assertGreater(f0_t1_clean - f0_t3_clean, 70.0)
        self.assertLess(abs(f0_t1_col - f0_t3_col), 10.0)

        # Group B physical verification: stuttering WAV has >= 1.15 s quiet silent block (< -40 dBFS)
        w_stut = _read_wav_float(AUDIO_DIR / "ch18_stutter_block_prolong.wav")
        rms_onset = float(np.sqrt(np.mean(w_stut[int(0.10 * SAMPLE_RATE) : int(0.42 * SAMPLE_RATE)] ** 2)))
        rms_block = float(np.sqrt(np.mean(w_stut[int(0.50 * SAMPLE_RATE) : int(1.68 * SAMPLE_RATE)] ** 2)))
        rms_prol = float(np.sqrt(np.mean(w_stut[int(2.02 * SAMPLE_RATE) : int(2.46 * SAMPLE_RATE)] ** 2)))
        self.assertGreater(20.0 * math.log10(rms_onset / (rms_block + 1e-12)), 30.0)
        self.assertGreater(20.0 * math.log10(rms_prol / (rms_block + 1e-12)), 30.0)

        # Group C physical verification: cough impulsive broadband vs wheeze sustained narrowband
        w_cough = _read_wav_float(AUDIO_DIR / "ch18_respiratory_dry_cough.wav")
        w_wheeze = _read_wav_float(AUDIO_DIR / "ch18_respiratory_wheeze.wav")
        fc = respiratory_acoustic_features(w_cough, SAMPLE_RATE)
        fw = respiratory_acoustic_features(w_wheeze, SAMPLE_RATE)
        self.assertGreater(fc["excess_kurtosis"], fw["excess_kurtosis"] * 10.0)
        self.assertGreater(fc["spectral_flatness"], fw["spectral_flatness"] * 100.0)
        self.assertGreater(fw["tonal_peak_to_median_db"], fc["tonal_peak_to_median_db"] + 25.0)

        # Group D physical verification: birdsong >4 kHz energy disappears after naive 8 kHz aliasing
        w_bclean = _read_wav_float(AUDIO_DIR / "ch18_birdsong_fm_chirp.wav")
        w_balias = _read_wav_float(AUDIO_DIR / "ch18_birdsong_aliased_8k.wav")
        freqs = np.fft.rfftfreq(w_bclean.size, d=1.0 / SAMPLE_RATE)
        p_clean = np.abs(np.fft.rfft(w_bclean * np.hanning(w_bclean.size))) ** 2
        p_alias = np.abs(np.fft.rfft(w_balias * np.hanning(w_balias.size))) ** 2
        hi_clean = float(np.sum(p_clean[freqs >= 4000.0]) / np.sum(p_clean))
        hi_alias = float(np.sum(p_alias[freqs >= 4000.0]) / np.sum(p_alias))
        self.assertGreater(hi_clean, 0.85)
        self.assertLess(hi_alias, 0.01)

        # Group E physical verification: bearing BPFO fault SNR jump directly from disk WAVs
        w_bh = _read_wav_float(AUDIO_DIR / "ch18_bearing_healthy.wav")
        w_bf = _read_wav_float(AUDIO_DIR / "ch18_bearing_fault_bpfo.wav")
        bpfo = bearing_bpfo_hz(9, 30.0, 8.2, 40.0, 0.0)
        ph = envelope_spectrum_bpfo_probe(w_bh, SAMPLE_RATE, bpfo)
        pf = envelope_spectrum_bpfo_probe(w_bf, SAMPLE_RATE, bpfo)
        self.assertGreater(pf["bpfo_1x_snr_db"] - ph["bpfo_1x_snr_db"], 20.0)
        self.assertGreater(pf["waveform_excess_kurtosis"], ph["waveform_excess_kurtosis"] + 1.0)


if __name__ == "__main__":
    unittest.main()
