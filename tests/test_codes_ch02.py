"""Independent unit tests for Chapter 2 zero-GPU cores, E02-01..16, and audio assets."""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from codes.chapters.ch00.core.math_foundations import conv1d_receptive_field, istft_1d, stft_1d
from codes.chapters.ch02.chapter02_experiments import run_all_experiments
from codes.chapters.ch02.core.receptive_field import (
    analyze_conv1d_chain,
    analyze_conv2d_chain,
    build_standard_frontend_profiles,
    mel_rf_to_waveform_samples,
)
from codes.chapters.ch02.core.ssl_kmeans_projector import (
    cif_adapter,
    cluster_purity,
    compare_adapter_costs,
    frame_stack_mlp_adapter,
    gated_cross_attention_adapter,
    hubert_masked_ce_loss,
    kmeans_fit_deterministic,
    strided_conv1d_adapter,
    wav2vec2_infonce_loss,
    window_qformer_adapter,
)
from codes.chapters.ch02.core.stft_mel import (
    compare_htk_slaney,
    compute_deltas,
    dct_ii_matrix,
    estimate_f0_autocorr,
    extract_mfcc,
    frame_rms_energy,
    hz_to_mel_slaney,
    mel_filterbank_slaney,
    mel_inversion_probe,
    mel_to_hz_slaney,
)
from codes.chapters.ch02.examples.generate_ch02_audio import (
    AUDIO_DIR,
    SHARED_EXPORT_GAIN,
    WAV_SPECS,
    generate_or_check,
)


class TestCh02StftMel(unittest.TestCase):
    def test_pitch_search_refines_both_endpoints_without_octave_halving(self):
        t = np.arange(1600) / 16000
        for hz in (70., 395., 399., 400.):
            with self.subTest(hz=hz):
                f0, voiced, peak = estimate_f0_autocorr(np.sin(2 * np.pi * hz * t))
                self.assertTrue(voiced.all())
                self.assertTrue(np.all((70 <= f0) & (f0 <= 400)))
                self.assertGreater(peak.min(), .99)
                np.testing.assert_allclose(f0, hz, atol=.02, rtol=0)
        # Only lag 40 is a candidate. Neighbors are for interpolation only.
        f0, _, _ = estimate_f0_autocorr(np.sin(2 * np.pi * 399 * t), f0_min=398)
        np.testing.assert_allclose(f0, 399, atol=.02, rtol=0)

    def test_slaney_roundtrip_and_continuity_at_1khz(self):
        freqs = np.array([0.0, 200.0, 500.0, 999.999, 1000.0, 2000.0, 4000.0, 8000.0])
        mels = hz_to_mel_slaney(freqs)
        recovered = mel_to_hz_slaney(mels)
        self.assertLess(float(np.max(np.abs(freqs - recovered))), 1e-9)
        self.assertAlmostEqual(float(hz_to_mel_slaney(1000.0)), 15.0, places=12)
        self.assertAlmostEqual(float(hz_to_mel_slaney(500.0)), 7.5, places=12)

    def test_htk_vs_slaney_white_noise_tilt(self):
        cmp = compare_htk_slaney(sample_rate=16000, n_fft=512, n_mels=80)
        # Unnormalized HTK widens in Hz at high freq -> high/low row-sum ratio >> 1
        self.assertGreater(cmp["htk_white_noise_hi_lo_ratio"], 5.0)
        # Slaney area-normalized stays near constant energy across bands
        self.assertLess(abs(cmp["slaney_white_noise_hi_lo_ratio"] - 1.0), 0.15)
        fb_s = mel_filterbank_slaney(16000, 512, n_mels=40, area_norm=True)
        self.assertEqual(fb_s.shape, (40, 257))
        self.assertTrue(np.all(fb_s >= 0.0))

    def test_dct_ii_orthonormality_and_mfcc_deltas(self):
        c = dct_ii_matrix(24, 24)
        self.assertLess(float(np.max(np.abs(c @ c.T - np.eye(24)))), 1e-12)
        self.assertLess(float(np.max(np.abs(c.T @ c - np.eye(24)))), 1e-12)
        # Linear ramp along time axis -> exact constant slope = 1.0 for first delta, 0.0 for second
        ramp = np.arange(12, dtype=np.float64)[None, :]
        d1 = compute_deltas(ramp, width=2)
        self.assertLess(float(np.max(np.abs(d1[0, 2:-2] - 1.0))), 1e-12)
        t = np.arange(3200, dtype=np.float64) / 16000.0
        sig = np.sin(2.0 * np.pi * 220.0 * t) + 0.4 * np.sin(2.0 * np.pi * 660.0 * t)
        mfcc39 = extract_mfcc(sig, n_mels=40, n_mfcc=13, include_deltas=True)
        self.assertEqual(mfcc39.shape[0], 39)

    def test_energy_f0_and_mel_inversion_monotonic_quality(self):
        fs = 16000
        n = 400 + 40 * 160
        t = np.arange(n, dtype=np.float64) / fs
        # Pure periodic complex tone at exact f0 = 160 Hz (period = 100 samples)
        sig = 0.6 * np.sin(2.0 * np.pi * 160.0 * t) + 0.3 * np.sin(2.0 * np.pi * 320.0 * t)
        rms, _ = frame_rms_energy(sig, win_length=400, hop_length=160)
        expected_rms = math.sqrt(0.5 * (0.6 ** 2 + 0.3 ** 2))
        self.assertLess(abs(float(np.mean(rms)) - expected_rms), 1e-3)

        f0_est, voiced, _ = estimate_f0_autocorr(sig, sample_rate=fs, win_length=512, hop_length=160)
        self.assertTrue(np.all(voiced))
        self.assertLess(float(np.max(np.abs(f0_est - 160.0))), 0.25)

        # 40-bin Mel inversion must beat 8-bin coarse Mel inversion in LSD
        inv40 = mel_inversion_probe(sig, n_mels=40, n_iter=12, seed=7)
        inv8 = mel_inversion_probe(sig, n_mels=8, n_iter=12, seed=7)
        self.assertLess(inv40["lsd_db"], inv8["lsd_db"])


class TestCh02ReceptiveField(unittest.TestCase):
    def test_causal_vs_centered_intervals_and_standard_profiles(self):
        layers = [(3, 2, 1), (3, 2, 1), (3, 2, 1)]
        c_causal = analyze_conv1d_chain(layers, mode="causal")
        c_center = analyze_conv1d_chain(layers, mode="centered")
        self.assertEqual((c_causal.cum_stride, c_causal.receptive_field), conv1d_receptive_field(layers))
        self.assertEqual(c_causal.right_lookahead, 0)
        self.assertEqual(c_causal.input_interval(3), (3 * 8 - 14, 3 * 8))
        self.assertEqual(c_center.right_lookahead, 7)
        self.assertEqual(c_center.input_interval(3), (3 * 8 - 7, 3 * 8 + 7))

        t_an, f_an = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * 3, mode="centered")
        self.assertEqual((t_an.cum_stride, t_an.receptive_field), (8, 15))
        self.assertEqual((f_an.cum_stride, f_an.receptive_field), (8, 15))
        self.assertEqual(mel_rf_to_waveform_samples(15, 400, 160), 2640)

        profiles = build_standard_frontend_profiles()
        self.assertEqual(profiles["wav2vec2"].frame_rate_hz, 50.0)
        self.assertEqual(profiles["wav2vec2"].rf_waveform_samples, 400)
        self.assertEqual(profiles["whisper"].frame_rate_hz, 50.0)
        self.assertEqual(profiles["whisper"].rf_waveform_samples, 1040)
        self.assertAlmostEqual(profiles["sensevoice_lfr"].frame_rate_hz, 100.0 / 6.0, places=9)
        self.assertEqual(profiles["sensevoice_lfr"].rf_waveform_samples, 1360)
        self.assertEqual(profiles["qwen3_omni_aut"].frame_rate_hz, 12.5)
        self.assertEqual(profiles["qwen3_omni_aut"].rf_waveform_samples, 2640)
        self.assertEqual(profiles["voxtral_realtime"].frame_rate_hz, 12.5)
        self.assertEqual(profiles["voxtral_realtime"].rf_frames_or_samples, 5)
        self.assertEqual(profiles["voxtral_realtime"].rf_waveform_samples, 1040)
        self.assertEqual(profiles["voxtral_realtime"].rf_waveform_ms, 65.0)
        self.assertEqual(profiles["voxtral_realtime"].conv_lookahead_ms, 0.0)
        self.assertTrue(profiles["voxtral_realtime"].streaming_causal)


class TestCh02SslAndProjectors(unittest.TestCase):
    def test_kmeans_monotonic_and_purity(self):
        # 3 clean well-separated Gaussian clusters
        rng = np.random.default_rng(11)
        x = np.vstack([
            rng.normal(loc=[0.0, 0.0], scale=0.1, size=(20, 2)),
            rng.normal(loc=[5.0, 0.0], scale=0.1, size=(20, 2)),
            rng.normal(loc=[0.0, 5.0], scale=0.1, size=(20, 2)),
        ])
        y = np.repeat([0, 1, 2], 20)
        res = kmeans_fit_deterministic(x, k=3, n_iters=20, seed=11)
        hist = res["inertia_history"]
        self.assertTrue(all(hist[i + 1] <= hist[i] + 1e-9 for i in range(len(hist) - 1)))
        self.assertAlmostEqual(cluster_purity(res["assignments"], y), 1.0, places=12)

    def test_infonce_and_hubert_limits(self):
        # Orthogonal vectors: exact InfoNCE = ln(1 + K_neg)
        c = np.array([[0.0, 0.0, 1.0]])
        p = np.array([[1.0, 0.0, 0.0]])
        n = np.array([[[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]])
        loss, _ = wav2vec2_infonce_loss(c, p, n, temperature=0.1)
        self.assertAlmostEqual(loss, math.log(3.0), places=12)

        # HuBERT uniform codebook match -> loss approaches 0 as temperature shrinks
        loss_hi = hubert_masked_ce_loss(np.eye(3), np.eye(3), np.eye(3), np.array([0, 1, 2]), np.array([True, True, True]), temperature=1.0)
        loss_lo = hubert_masked_ce_loss(np.eye(3), np.eye(3), np.eye(3), np.array([0, 1, 2]), np.array([True, True, True]), temperature=0.05)
        self.assertLess(loss_lo, loss_hi)
        self.assertLess(loss_lo, 1e-6)

    def test_all_five_adapters_invariants(self):
        rng = np.random.default_rng(42)
        h = rng.standard_normal((2, 34, 8))

        # 1. Frame-Stack MLP
        z_mlp = frame_stack_mlp_adapter(
            h, stack_factor=4,
            w1=rng.standard_normal((32, 16)) * 0.1, b1=np.zeros(16),
            w2=rng.standard_normal((16, 12)) * 0.1, b2=np.zeros(12),
            pad_tail=True,
        )
        self.assertEqual(z_mlp.shape, (2, 9, 12))

        # 2. Strided Conv1D strict causality check
        w_c = rng.standard_normal((12, 8, 5)) * 0.1
        b_c = np.zeros(12)
        z_a = strided_conv1d_adapter(h, w_c, b_c, stride=2, causal=True)
        h2 = h.copy()
        h2[:, 11:, :] += 50.0  # output index 5 depends on inputs <= 10
        z_b = strided_conv1d_adapter(h2, w_c, b_c, stride=2, causal=True)
        self.assertEqual(float(np.max(np.abs(z_a[:, :6, :] - z_b[:, :6, :]))), 0.0)
        self.assertGreater(float(np.max(np.abs(z_a[:, 6:, :] - z_b[:, 6:, :]))), 0.1)

        # 3. Window Q-Former
        z_qf, ws = window_qformer_adapter(
            h, queries=rng.standard_normal((2, 6)),
            w_k=rng.standard_normal((8, 6)), w_v=rng.standard_normal((8, 6)),
            w_o=rng.standard_normal((6, 12)), window_size=17,
        )
        self.assertEqual(z_qf.shape, (2, 4, 12))
        self.assertAlmostEqual(float(np.sum(ws[0][0])), 1.0, places=12)

        # 4. CIF exact hand-calculable toy example & weight conservation
        h_toy = np.array([[10.0], [20.0], [30.0], [40.0]])
        alphas = np.array([0.4, 0.8, 0.2, 0.9])  # sum = 2.3 -> fires at t=1 and t=3, rem=0.3
        res = cif_adapter(h_toy, w_proj=np.array([[1.0]]), alphas=alphas, beta=1.0)
        self.assertEqual(res["fire_indices"], [1, 3])
        # Token 0 = 0.4*10 + 0.6*20 = 16.0; remainder after t=1 is 0.2*20=4.0
        # Token 1 = 0.2*20 + 0.2*30 + 0.6*40 = 4 + 6 + 24 = 34.0; rem = 0.3
        self.assertAlmostEqual(float(res["projected"][0, 0]), 16.0, places=12)
        self.assertAlmostEqual(float(res["projected"][1, 0]), 34.0, places=12)
        self.assertAlmostEqual(res["residual_weight"], 0.3, places=12)
        self.assertAlmostEqual(len(res["fire_indices"]) + res["residual_weight"], float(np.sum(alphas)), places=12)

        # 5. Gated Cross-Attention exact zero-init identity
        xt = rng.standard_normal((2, 5, 12))
        za = rng.standard_normal((2, 17, 12))
        mats = [rng.standard_normal((12, 12)) * 0.1 for _ in range(4)]
        y0, _ = gated_cross_attention_adapter(xt, za, *mats, gate_gamma=0.0)
        self.assertEqual(float(np.max(np.abs(y0 - xt))), 0.0)

        # Cost comparator sanity
        rows = compare_adapter_costs(duration_s=600.0, encoder_hz=50.0, text_tokens=128)
        self.assertEqual(rows[0]["audio_tokens"], 30000)
        self.assertEqual(rows[1]["audio_tokens"], 7500)
        self.assertLess(rows[-1]["self_kv_mib"], rows[1]["self_kv_mib"])

    def test_p0_03_cif_sub_unit_beta_convex_hull_and_conservation(self):
        # Explicit alphas exceeding beta < 1.0 must fire multiple times via while loop
        h_toy = np.array([[10.0], [20.0]])
        alphas = np.array([0.9, 0.9])
        res = cif_adapter(h_toy, w_proj=np.array([[1.0]]), alphas=alphas, beta=0.4)
        self.assertEqual(res["fire_indices"], [0, 0, 1, 1])
        self.assertTrue(np.allclose(res["emitted_raw"][:, 0], [10.0, 10.0, 17.5, 20.0], atol=1e-12))
        self.assertAlmostEqual(res["residual_weight"], 0.2, places=12)
        self.assertAlmostEqual(len(res["fire_indices"]) * 0.4 + res["residual_weight"], 1.8, places=12)

        # Learned sigmoid weights with beta < 1.0: strictly inside convex hull [min(h), max(h)]
        rng = np.random.default_rng(2026)
        h_pos = rng.uniform(1.0, 5.0, size=(20, 4))
        w_alpha = np.ones(4, dtype=np.float64)
        res_sig = cif_adapter(h_pos, w_proj=np.eye(4), w_alpha=w_alpha, b_alpha=0.5, beta=0.35)
        self.assertGreater(len(res_sig["fire_indices"]), 20)
        self.assertGreaterEqual(res_sig["residual_weight"], 0.0)
        self.assertLess(res_sig["residual_weight"], 0.35 + 1e-12)
        self.assertAlmostEqual(
            len(res_sig["fire_indices"]) * 0.35 + res_sig["residual_weight"],
            res_sig["total_alpha"],
            places=11,
        )
        # No negative weights or out-of-hull extrapolation
        self.assertGreaterEqual(float(np.min(res_sig["emitted_raw"])), float(np.min(h_pos)) - 1e-12)
        self.assertLessEqual(float(np.max(res_sig["emitted_raw"])), float(np.max(h_pos)) + 1e-12)


class TestCh02ExperimentsAndAudio(unittest.TestCase):
    def test_all_16_experiments_fast_and_valid(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 16)
        self.assertLess(elapsed, 2.0)  # generous CI guard; typically < 0.3 s
        self.assertLess(res["E02-02"]["interior_cola_err"], 1e-13)
        self.assertLess(res["E02-03"]["dct_ortho_err"], 1e-12)
        self.assertLess(res["E02-04"]["mel40_lsd_db"], res["E02-04"]["mel8_lsd_db"])
        # E02-01 Pigeonhole invariant: full base width W0 < df creates empty filters (HTK N_fft=400 -> 4, N_fft=512 -> 1;
        # Slaney N_fft=256 -> 13), whereas W0 > df (Slaney N_fft=400 -> 0, and zero-padded N_fft=1024 -> 0 for both) eliminates them.
        self.assertGreater(res["E02-01"]["df_400_hz"], res["E02-01"]["htk_first_width_hz"])
        self.assertEqual(res["E02-01"]["empty_filters_nfft400"], 4)
        self.assertEqual(res["E02-01"]["empty_filters_nfft512"], 1)
        self.assertGreater(res["E02-01"]["df_256_hz"], res["E02-01"]["slaney_first_width_hz"])
        self.assertEqual(res["E02-01"]["slaney_empty_nfft256"], 13)
        self.assertGreater(res["E02-01"]["slaney_first_width_hz"], res["E02-01"]["df_400_hz"])
        self.assertEqual(res["E02-01"]["slaney_empty_nfft400"], 0)
        self.assertLess(res["E02-01"]["df_1024_hz"], res["E02-01"]["htk_first_width_hz"])
        self.assertEqual(res["E02-01"]["empty_filters_nfft1024"], 0)
        self.assertEqual(res["E02-01"]["slaney_empty_nfft1024"], 0)
        # E02-05 invariant: 4-stage (k=3,s=2) -> stride 2^4=16, RF 2^{4+1}-1=31 Mel frames, wav_RF = 400 + 30*160
        self.assertTrue(res["E02-05"]["matches_ch00"])
        self.assertEqual(res["E02-05"]["mel_stride"], 2 ** 4)
        self.assertEqual(res["E02-05"]["mel_rf_frames"], 2 ** 5 - 1)
        self.assertEqual(res["E02-05"]["rf_waveform_samples"], 400 + (res["E02-05"]["mel_rf_frames"] - 1) * 160)
        self.assertEqual(res["E02-07"]["voxtral_lookahead_ms"], 0.0)
        self.assertEqual(res["E02-07"]["voxtral_rf_wav_samples"], 1040)
        self.assertEqual(res["E02-07"]["voxtral_rf_wav_ms"], 65.0)
        self.assertTrue(res["E02-09"]["monotone_nonincreasing"])
        self.assertLess(res["E02-10"]["limit_err"], 1e-12)
        self.assertEqual(res["E02-12"]["causal_future_leak"], 0.0)
        self.assertLess(res["E02-14"]["conservation_err"], 1e-12)
        self.assertEqual(res["E02-15"]["zero_gate_diff"], 0.0)

    def test_ch02_audio_assets_verified(self):
        self.assertEqual(len(WAV_SPECS), 6)
        self.assertGreater(SHARED_EXPORT_GAIN, 0.0)
        self.assertLess(SHARED_EXPORT_GAIN, 1.0)
        if AUDIO_DIR.exists():
            self.assertEqual(generate_or_check(check=True, out_dir=AUDIO_DIR), 0)


if __name__ == "__main__":
    unittest.main()
