"""Independent unit tests for Chapter 15 zero-GPU spatial-array & generative-SE bridge core,
E15-01..E15-14 experiments, and 8 deterministic stereo/binaural WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import wave

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch15.chapter15_experiments import run_all_experiments
from codes.chapters.ch15.core.spatial_foa_bridge import (
    _beamformer_sinr_db,
    ab_sdr_db,
    angular_error_deg,
    check_so3_foa_equivariance,
    comb_filter_metrics,
    comb_filter_response,
    compare_generative_se_hallucination,
    compute_miipher2_corpus_budget,
    decode_foa_to_binaural,
    encode_foa_ambix,
    evaluate_foa_mono_and_phase_collapse,
    evaluate_oa_sweep,
    evaluate_semantic_hearing_binaural_cues,
    evaluate_sing_monaural_microstructure,
    foa_active_intensity_doa,
    foa_ambix_rotation_matrix,
    foa_diffuseness,
    iwamoto_opd_decompose,
    observation_adding_mix,
    rotate_foa_ambix,
    select_frontend_omni_stack,
    simulate_ula_beamforming_vs_codec_phase,
    sing_microstructure_magnitude,
    so3_rotation_matrix,
    ula_delay_and_sum_weights,
    ula_mvdr_weights,
    ula_steering_vector,
    unit_direction_vector,
    woodworth_itd_seconds,
)
from codes.chapters.ch15.examples.generate_ch15_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    SAMPLE_RATE,
    check_audio,
)


class TestChapter14BeamformingAndOpdCore(unittest.TestCase):
    def test_ula_dsb_and_mvdr_exact_distortionless_and_codec_phase_collapse(self):
        # Independent closed-form check: steering vector unit modulus & exact w^H a_s == 1
        a_s = ula_steering_vector(freq_hz=2000.0, azimuth_deg=0.0, n_mics=4, spacing_m=0.04)
        self.assertTrue(np.allclose(a_s, np.ones(4, dtype=np.complex128), atol=1e-14))

        a_i = ula_steering_vector(freq_hz=2000.0, azimuth_deg=45.0, n_mics=4, spacing_m=0.04)
        self.assertTrue(np.allclose(np.abs(a_i), 1.0, atol=1e-14))

        w_dsb = ula_delay_and_sum_weights(a_s)
        self.assertAlmostEqual(complex(np.vdot(w_dsb, a_s)).real, 1.0, places=12)
        self.assertAlmostEqual(complex(np.vdot(w_dsb, a_s)).imag, 0.0, places=12)

        r_n = 1.0 * np.outer(a_i, a_i.conj()) + 0.01 * np.eye(4, dtype=np.complex128)
        w_mvdr = ula_mvdr_weights(a_s, r_n, diag_load=0.0)
        self.assertAlmostEqual(complex(np.vdot(w_mvdr, a_s)).real, 1.0, places=12)
        self.assertAlmostEqual(complex(np.vdot(w_mvdr, a_s)).imag, 0.0, places=12)
        # MVDR must suppress single directional interferer far deeper than DSB
        self.assertLess(abs(np.vdot(w_mvdr, a_i)), abs(np.vdot(w_dsb, a_i)) * 0.05)

        sim = simulate_ula_beamforming_vs_codec_phase(n_trials=200, seed=1402)
        self.assertGreater(sim["mvdr"]["sinr_db"], sim["dsb"]["sinr_db"] + 12.0)
        # Increasing independent codec phase jitter must monotonically collapse MVDR SINR
        sinrs = [row["mean_sinr_db"] for row in sim["codec_phase_jitter_sweep"]]
        for i in range(len(sinrs) - 1):
            self.assertGreater(sinrs[i], sinrs[i + 1])

        # P1-19: _beamformer_sinr_db must stay finite when w is orthogonal to a_s (zero target_gain)
        w_orth = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.complex128)
        m_orth = _beamformer_sinr_db(w_orth, a_s, a_i, 1.0, 1.0, 0.01)
        self.assertTrue(math.isfinite(m_orth["sinr_db"]))
        self.assertTrue(math.isfinite(m_orth["white_noise_gain_db"]))
        self.assertEqual(m_orth["target_response_mag"], 0.0)

    def test_iwamoto_opd_exact_orthogonality_and_oa_monotonic_sar(self):
        # Independent 3D hand-calculable toy example (even with non-orthogonal s and n!)
        s = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n = np.array([0.2, 1.0, 0.0], dtype=np.float64)  # non-orthogonal to s
        # Known enhanced vector: s_hat = 0.8*s + 0.25*n + 0.4*[0, 0, 1]
        s_hat = 0.8 * s + 0.25 * n + np.array([0.0, 0.0, 0.4], dtype=np.float64)
        opd = iwamoto_opd_decompose(s_hat, s, n)

        # Exact orthogonal projections:
        # s_target = (s^T s_hat) s = (0.8 + 0.25*0.2) s = 0.85 * [1, 0, 0]
        # e_noise = [0, 0.25, 0], e_art = [0, 0, 0.4]
        self.assertTrue(np.allclose(opd["s_target"], [0.85, 0.0, 0.0], atol=1e-13))
        self.assertTrue(np.allclose(opd["e_noise"], [0.0, 0.25, 0.0], atol=1e-13))
        self.assertTrue(np.allclose(opd["e_art"], [0.0, 0.0, 0.4], atol=1e-13))
        self.assertLess(opd["pythagorean_err"], 1e-14)
        self.assertLess(opd["max_ortho_err"], 1e-14)

        # Closed-form AB-SDR check for lambda_art = 10
        expected_ab_sdr = 10.0 * math.log10((0.85 ** 2) / (0.25 ** 2 + 10.0 * (0.4 ** 2)))
        self.assertAlmostEqual(ab_sdr_db(opd, lambda_art=10.0), expected_ab_sdr, places=4)

        # Observation Adding: y_hat(alpha) = alpha*s_hat + (1-alpha)*(s+n)
        # Artifact vector must scale EXACTLY by alpha: e_art(alpha) == alpha * e_art(1)
        y_obs = s + n
        for alpha in (0.0, 0.3, 0.6, 1.0):
            y_oa = observation_adding_mix(s_hat, y_obs, alpha)
            opd_oa = iwamoto_opd_decompose(y_oa, s, n)
            self.assertTrue(np.allclose(opd_oa["e_art"], alpha * opd["e_art"], atol=1e-13))

        # Verify strict SAR monotonicity across OA sweep
        sweep = evaluate_oa_sweep(s_hat, s, n, lambda_art=10.0)
        self.assertTrue(sweep["sar_strictly_monotonic_in_1_minus_alpha"])
        self.assertLess(sweep["max_art_scale_err"], 1e-14)

    def test_generative_se_hallucination_and_miipher2_budget(self):
        res = compare_generative_se_hallucination(snr_db_list=(-10.0, -5.0, 5.0), n_utterances=40, seed=1405)
        rows = res["snr_sweep"]
        # Continuous hybrid (LLaSE-G1/UniPASE) must exhibit substantially lower hallucination than hard discrete SELM
        self.assertLess(rows[0]["hybrid_halluc_rate_pct"], rows[0]["selm_halluc_rate_pct"] - 15.0)
        self.assertLess(rows[1]["hybrid_halluc_rate_pct"], rows[1]["selm_halluc_rate_pct"] - 15.0)
        # Generative outputs lie strictly on clean token manifold (0.0 MSE) while discriminative MSE > 0
        self.assertEqual(rows[1]["gen_on_manifold_mse"], 0.0)
        self.assertGreater(rows[1]["disc_off_manifold_mse"], 0.1)
        self.assertGreater(rows[1]["disc_recon_mse"], rows[1]["disc_off_manifold_mse"])

        # P1-19: seq_len=1 must not raise ZeroDivisionError
        res_len1 = compare_generative_se_hallucination(snr_db_list=(0.0,), n_utterances=10, seq_len=1, seed=1405)
        self.assertEqual(res_len1["snr_sweep"][0]["selm_halluc_rate_pct"], 0.0)
        self.assertEqual(res_len1["snr_sweep"][0]["hybrid_halluc_rate_pct"], 0.0)

        # Closed-form Miipher-2 accelerator-hour identity: H * RTF
        b = compute_miipher2_corpus_budget(corpus_hours=1_000_000.0, miipher2_rtf=0.0078, ar_selm_rtf=0.15, n_accelerators=64)
        self.assertAlmostEqual(b["miipher2_accelerator_hours"], 7800.0, places=6)
        self.assertAlmostEqual(b["ar_selm_accelerator_hours"], 150000.0, places=6)
        self.assertAlmostEqual(b["speedup_x"], round(0.15 / 0.0078, 2), places=6)


class TestChapter14FoaSo3SingAndHearingAidCore(unittest.TestCase):
    def test_foa_ambix_encoding_active_intensity_and_mono_collapse(self):
        # Closed-form AmbiX ACN/SN3D weights at az=+90 deg, el=0 deg -> u = [0, 1, 0], ACN [W, Y, Z, X] = [1, 1, 0, 0]
        s = np.array([1.0, -0.5, 0.25], dtype=np.float64)
        foa_left = encode_foa_ambix(s, azimuth_deg=90.0, elevation_deg=0.0)
        self.assertTrue(np.allclose(foa_left[0], s, atol=1e-14))
        self.assertTrue(np.allclose(foa_left[1], s, atol=1e-14))
        self.assertTrue(np.allclose(foa_left[2], 0.0, atol=1e-14))
        self.assertTrue(np.allclose(foa_left[3], 0.0, atol=1e-14))

        # 3D DOA recovery in free field must be exact (< 0.01 deg) with diffuseness == 0.0
        rng = np.random.default_rng(77)
        sig = rng.standard_normal(2048)
        for az, el in ((30.0, 25.0), (-120.0, -15.0), (0.0, 60.0)):
            est = foa_active_intensity_doa(encode_foa_ambix(sig, az, el))
            err = angular_error_deg(unit_direction_vector(az, el), est["unit_doa"])
            self.assertLess(err, 0.01)
            self.assertAlmostEqual(est["diffuseness"], 0.0, places=5)

        # Mono W_FOA collapse & independent-channel 90 deg phase jitter matches theory 1 - (2/pi)^2
        col = evaluate_foa_mono_and_phase_collapse(azimuth_deg=45.0, elevation_deg=20.0, seed=1408)
        self.assertEqual(col["mono_w_only_diff_l2"], 0.0)
        self.assertEqual(col["scalar_avg_30_vs_60_diff_l2"], 0.0)
        theory_90 = 1.0 - (2.0 / math.pi) ** 2
        self.assertAlmostEqual(col["independent_codec_phase_sweep"][-1]["theory_diffuseness"], round(theory_90, 4), places=4)
        self.assertAlmostEqual(col["independent_codec_phase_sweep"][-1]["measured_diffuseness"], theory_90, delta=0.03)

    def test_so3_rotation_equivariance_and_binaural_symmetry(self):
        # Independent check: pure +90 deg yaw rotates front [W=1, Y=0, Z=0, X=1] -> left [W=1, Y=1, Z=0, X=0]
        r_yaw90 = so3_rotation_matrix(90.0, 0.0, 0.0)
        d_yaw90 = foa_ambix_rotation_matrix(r_yaw90)
        b_front = np.array([[1.0], [0.0], [0.0], [1.0]], dtype=np.float64)
        b_rot = d_yaw90 @ b_front
        self.assertTrue(np.allclose(b_rot.ravel(), [1.0, 1.0, 0.0, 0.0], atol=1e-14))

        # Full 3D Euler rotation equivariance check
        eq = check_so3_foa_equivariance(seed=1411)
        self.assertLess(eq["ortho_err"], 1e-14)
        self.assertAlmostEqual(eq["det_d1"], 1.0, places=12)
        self.assertLess(eq["homomorphism_err"], 1e-14)
        self.assertLess(eq["intensity_rel_equivariance_err"], 1e-14)
        self.assertLess(eq["energy_rel_err"], 1e-14)
        self.assertLess(eq["diffuseness_err"], 1e-14)

        # Binaural decoder invariants: mono -> exact L == R; +45 vs -45 exact mirror swap!
        rng = np.random.default_rng(1409)
        sig = rng.standard_normal(2048)
        l_mono, r_mono = decode_foa_to_binaural(np.vstack([sig, np.zeros((3, 2048))]), sample_rate=16000)
        self.assertTrue(np.allclose(l_mono, r_mono, atol=1e-14))
        l_p45, r_p45 = decode_foa_to_binaural(encode_foa_ambix(sig, 45.0, 0.0), sample_rate=16000)
        l_m45, r_m45 = decode_foa_to_binaural(encode_foa_ambix(sig, -45.0, 0.0), sample_rate=16000)
        self.assertTrue(np.allclose(l_p45, r_m45, atol=1e-13))
        self.assertTrue(np.allclose(r_p45, l_m45, atol=1e-13))

        # Woodworth cone of confusion: +45 deg and +135 deg share exact identical ITD
        self.assertAlmostEqual(woodworth_itd_seconds(45.0), woodworth_itd_seconds(135.0), places=14)
        self.assertAlmostEqual(woodworth_itd_seconds(45.0), -woodworth_itd_seconds(-45.0), places=14)

    def test_sing_microstructure_hearing_aid_comb_and_semantic_hearing(self):
        # SING single-mic microstructure transfer function bounded in (0, 1] and direction-dependent
        freqs = np.linspace(100.0, 7800.0, 200)
        h0 = sing_microstructure_magnitude(freqs, 0.0)
        h90 = sing_microstructure_magnitude(freqs, 90.0)
        self.assertTrue(np.all((h0 > 0.0) & (h0 <= 1.0)))
        self.assertGreater(float(np.linalg.norm(h0 - h90)), 1.0)

        sing = evaluate_sing_monaural_microstructure(n_sectors=8, n_trials_per_sector=20, seed=1410)
        self.assertEqual(sing["n_microphones"], 1)
        self.assertGreater(sing["broadband_16khz"]["accuracy_pct"], 90.0)
        # Narrowband 1 kHz tone collapses toward random 1/8 = 12.5%
        self.assertLess(sing["narrowband_1khz_tone"]["accuracy_pct"], 25.0)
        self.assertLess(sing["phone_8khz_cutoff"]["accuracy_pct"], sing["broadband_16khz"]["accuracy_pct"] - 20.0)

        # Open-fit hearing-aid comb filter closed-form notch identities
        m12 = comb_filter_metrics(delay_ms=12.0, direct_gain=1.0, processed_gain=0.85)
        m2 = comb_filter_metrics(delay_ms=2.0, direct_gain=1.0, processed_gain=0.85)
        self.assertAlmostEqual(m12["first_notch_hz"], 1000.0 / 24.0, places=2)
        self.assertAlmostEqual(m12["notch_spacing_hz"], 1000.0 / 12.0, places=2)
        self.assertFalse(m12["within_5ms_wall"])
        self.assertTrue(m2["within_5ms_wall"])
        self.assertGreater(m12["speech_band_notches"], m2["speech_band_notches"] * 5)

        # Verify exact destructive cancellation at f = 1/(2*tau_p)
        resp = comb_filter_response(np.array([250.0, 500.0]), delay_ms=2.0, direct_gain=1.0, processed_gain=0.85)
        self.assertAlmostEqual(float(resp["mag"][0]), 0.15, places=12)  # destructive notch: 1 - 0.85
        self.assertAlmostEqual(float(resp["mag"][1]), 1.85, places=12)  # constructive peak: 1 + 0.85

        # Semantic Hearing shared binaural mask preserves TF-bin ILD to near machine precision
        sh = evaluate_semantic_hearing_binaural_cues(seed=1413)
        self.assertLess(sh["shared_mask_tf_ild_err_db"], 1e-6)
        self.assertGreater(sh["independent_mask_tf_ild_err_db"], 2.0)
        self.assertGreater(sh["shared_mask_sinr_db"], sh["input_sinr_db"] + 6.0)

        # Hard-constraint selector checks
        self.assertEqual(
            select_frontend_omni_stack(2.0, 2, True, True)["stack_id"],
            "ULTRA_LOW_LATENCY_HEARABLE",
        )
        self.assertEqual(
            select_frontend_omni_stack(40.0, 1, True, False)["stack_id"],
            "SING_MONAURAL_MICROSTRUCTURE",
        )


class TestChapter14ExperimentsAndBinauralAudio(unittest.TestCase):
    def test_all_14_experiments_complete_fast_and_verify_invariants(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 14)
        for idx in range(1, 15):
            self.assertIn(f"E18-{idx:02d}", res)
        self.assertLessEqual(elapsed, 5.0, f"Ch15 experiments took {elapsed:.3f} s (must stay <= 5.0 s)")

        # Key cross-experiment physics & mathematical assertions
        self.assertAlmostEqual(res["E18-01"]["mvdr_target_mag"], 1.0, places=6)
        self.assertGreater(res["E18-02"]["sinr_drop_at_60deg_db"], 10.0)
        self.assertGreater(res["E18-03"]["nonlin_sdr_db"], res["E18-03"]["raw_sdr_db"] + 5.0)
        self.assertLess(res["E18-03"]["nonlin_ab_sdr_db"], res["E18-03"]["raw_ab_sdr_db"])
        self.assertLess(res["E18-04"]["best_oa_wer_pct"], res["E18-04"]["raw_wer_pct"])
        self.assertLess(res["E18-04"]["best_oa_wer_pct"], res["E18-04"]["pure_se_wer_pct"])
        self.assertTrue(res["E18-04"]["sar_strictly_monotonic"])
        self.assertEqual(res["E18-07"]["max_free_field_err_deg"], 0.0)
        self.assertGreater(res["E18-07"]["isotropic_diffuse_psi"], 0.90)
        # E15-09: +30 deg & +150 deg lie on the exact same Woodworth cone of confusion (0.0 ms ITD diff),
        # while 4-channel FOA active intensity resolves front (+30) vs rear (+150) unambiguously.
        self.assertEqual(res["E18-09"]["cone_of_confusion_itd_diff_ms"], 0.0)
        self.assertLess(res["E18-09"]["woodworth_itd_m60deg_ms"], 0.0)
        self.assertAlmostEqual(
            res["E18-09"]["binaural_ild_p30_db"],
            -res["E18-09"]["binaural_ild_m30_db"],
            places=3,
        )
        self.assertEqual(res["E18-09"]["foa_resolves_30_vs_150_deg"], [30.0, 150.0])
        self.assertEqual(res["E18-10"]["n_microphones"], 1)
        self.assertLess(res["E18-11"]["intensity_rel_equivariance_err"], 1e-14)
        self.assertFalse(res["E18-12"]["12ms"]["within_5ms_wall"])
        self.assertTrue(res["E18-12"]["2ms"]["within_5ms_wall"])

    def test_8_binaural_wav_assets_manifest_and_physical_readback(self):
        # Exact deterministic SHA-256 + metadata verification via io_contracts
        check_audio(AUDIO_DIR)

        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch15")
        self.assertEqual(manifest["channels"], 2)
        self.assertEqual(len(manifest["files"]), 8)
        self.assertGreater(manifest["diagnostics"]["se_opd_oa"]["oa_sar_gain_db"], 3.0)

        # Verify shared export gains per group (no per-file peak normalization)
        group_gains: dict[str, set[float]] = {}
        for item in manifest["files"]:
            group_gains.setdefault(item["group"], set()).add(item["export_gain"])
            wav_path = AUDIO_DIR / item["filename"]
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2)
                self.assertGreater(raw.shape[0], 0)
                self.assertLess(int(np.max(np.abs(raw))), 32700)
        for grp, gains in group_gains.items():
            self.assertEqual(len(gains), 1, f"Group {grp} must share one export gain")

        def _load_stereo(fname: str) -> np.ndarray:
            with wave.open(str(AUDIO_DIR / fname), "rb") as wf:
                return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0

        # Physical binaural check: left-45deg has Left > Right, right-45deg exact opposite, mono-collapse L == R
        arr_l45 = _load_stereo("ch15_05_binaural_left_45deg_foa.wav")
        arr_r45 = _load_stereo("ch15_06_binaural_right_45deg_foa.wav")
        arr_mono = _load_stereo("ch15_07_mono_downmix_spatial_collapse.wav")

        ild_l45 = 10.0 * math.log10(float(np.mean(arr_l45[:, 0] ** 2)) / float(np.mean(arr_l45[:, 1] ** 2)))
        ild_r45 = 10.0 * math.log10(float(np.mean(arr_r45[:, 0] ** 2)) / float(np.mean(arr_r45[:, 1] ** 2)))
        self.assertGreater(ild_l45, 2.5)
        self.assertAlmostEqual(ild_l45, -ild_r45, places=3)
        # Mono collapse must have exact identical Left & Right PCM channels
        self.assertTrue(np.array_equal(arr_mono[:, 0], arr_mono[:, 1]))

        # Cross-correlation lag check: in ch14_05 (+45 deg Left), Left ear leads Right ear (~6 samples @ 16 kHz)
        x_l = arr_l45[:, 0]
        x_r = arr_l45[:, 1]
        n = x_l.size
        max_lag = 20
        corrs = [
            float(np.dot(x_l[max_lag : n - max_lag], x_r[max_lag + d : n - max_lag + d]))
            for d in range(-max_lag, max_lag + 1)
        ]
        best_lag = int(np.argmax(corrs)) - max_lag
        # Right signal delayed relative to Left -> x_r[n + d] aligns with x_l[n] for positive d > 0
        self.assertGreater(best_lag, 0)
        self.assertLessEqual(best_lag, 12)


if __name__ == "__main__":
    unittest.main()
