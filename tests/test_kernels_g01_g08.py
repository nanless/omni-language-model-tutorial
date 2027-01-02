"""Independent non-circular unit tests for isolated pure-NumPy kernels G01-G08.

Every assertion anchors on closed-form analytical truth, independent reference
implementations, physical invariances, or adversarial boundary cases.
"""
from __future__ import annotations

import ast
import json
import math
import pathlib
import time
import unittest

import numpy as np

from codes.kernels import (
    g01_stft_cola_ola as g01,
    g02_mel_filterbank_diag as g02,
    g03_sro_clock_drift as g03,
    g04_pitch_yin_cmndf as g04,
    g05_cepstrum_lpc_mfcc as g05,
    g06_spectral_wiener_se as g06,
    g07_vad_schmitt_fsm as g07,
    g08_cache_aware_chunk_attn as g08,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _assert_all_finite_json(tc: unittest.TestCase, payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    tc.assertIsInstance(decoded, dict)


class TestKernelContractsAndLatency(unittest.TestCase):
    """Cross-kernel contract: exports, determinism, JSON safety, and bounded best-of-3 runtime."""

    MODULES = (
        ("G01", g01, ("stft", "istft", "cola_envelope", "run_demo")),
        ("G02", g02, ("hz_to_mel", "mel_to_hz", "build_mel_filterbank", "diagnose_mel_filterbank", "run_demo")),
        ("G03", g03, ("simulate_sro_drift", "linear_asrc_compensate", "run_demo")),
        ("G04", g04, ("yin_cmndf", "estimate_f0_yin", "run_demo")),
        ("G05", g05, ("levinson_durbin", "ortho_dct2_matrix", "real_cepstrum", "compute_mfcc", "run_demo")),
        ("G06", g06, ("wiener_gain", "spectral_subtraction_enhance", "wiener_enhance_signal", "run_demo")),
        ("G07", g07, ("schmitt_vad_fsm", "run_demo")),
        (
            "G08",
            g08,
            (
                "build_chunk_causal_mask",
                "sinusoidal_rel_pos_emb",
                "rel_shift",
                "rel_pos_mhsa",
                "full_sequence_chunk_block",
                "streaming_chunk_block",
                "run_demo",
            ),
        ),
    )

    def test_exports_determinism_json_and_latency(self) -> None:
        for expected_id, mod, exports in self.MODULES:
            with self.subTest(kernel=expected_id):
                for name in exports:
                    self.assertTrue(hasattr(mod, name), f"{expected_id} missing export {name}")
                    self.assertTrue(callable(getattr(mod, name)))

                # Warm-up + determinism check, then best-of-3 timing to avoid CI load jitter
                out1 = mod.run_demo()
                self.assertEqual(out1.get("kernel_id"), expected_id)
                _assert_all_finite_json(self, out1)

                best_ms = float("inf")
                out2 = None
                for _ in range(3):
                    t0 = time.perf_counter()
                    out2 = mod.run_demo()
                    best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)

                self.assertEqual(out1, out2, f"{expected_id} run_demo must be strictly deterministic")
                self.assertLessEqual(
                    best_ms,
                    120.0,
                    f"{expected_id} best-of-3 took {best_ms:.2f} ms (> 120 ms)",
                )


class TestG01StftColaOla(unittest.TestCase):
    """G01: Analytical Hann squared COLA/NOLA and STFT/ISTFT reconstruction."""

    def test_analytical_n4_h1_and_h2_envelopes(self) -> None:
        # Periodic Hann N=4: w = [0, 0.5, 1.0, 0.5], w^2 = [0, 0.25, 1.0, 0.25]
        # Shift H=1 -> steady sum = 0 + 0.25 + 1.0 + 0.25 = 1.5 (exact COLA)
        c_h1 = g01.cola_envelope(4, 1, n_frames=10, periodic=True, power=2)
        self.assertTrue(c_h1["is_cola"])
        self.assertTrue(c_h1["is_nola"])
        self.assertAlmostEqual(c_h1["steady_mean"], 1.5, places=12)
        self.assertLess(c_h1["ripple"], 1e-13)

        # Shift H=2 (50% overlap): even indices get 1.0+0=1.0, odd get 0.25+0.25=0.5
        c_h2 = g01.cola_envelope(4, 2, n_frames=10, periodic=True, power=2)
        self.assertFalse(c_h2["is_cola"])
        self.assertTrue(c_h2["is_nola"])
        self.assertAlmostEqual(c_h2["steady_min"], 0.5, places=12)
        self.assertAlmostEqual(c_h2["steady_max"], 1.0, places=12)
        self.assertAlmostEqual(c_h2["ripple"], 0.5, places=12)

        # Linear Hann (power=1) at N=4, H=2 sums to exact 1.0
        c_h2_lin = g01.cola_envelope(4, 2, n_frames=10, periodic=True, power=1)
        self.assertTrue(c_h2_lin["is_cola"])
        self.assertAlmostEqual(c_h2_lin["steady_mean"], 1.0, places=12)

        # Symmetric Hann N=4: w = [0, 0.75, 0.75, 0], w^2 = [0, 0.5625, 0.5625, 0]
        # Shift H=1 -> steady sum = 1.125
        c_sym = g01.cola_envelope(4, 1, n_frames=10, periodic=False, power=2)
        self.assertTrue(c_sym["is_cola"])
        self.assertAlmostEqual(c_sym["steady_mean"], 1.125, places=12)

    def test_n16_h4_periodic_vs_symmetric_cola(self) -> None:
        # Closed-form: for periodic Hann with N/H = 4, sum w^2 = (3/8)*(N/H) = 1.5
        c_per = g01.cola_envelope(16, 4, n_frames=12, periodic=True, power=2)
        self.assertTrue(c_per["is_cola"])
        self.assertAlmostEqual(c_per["steady_mean"], 1.5, places=12)
        self.assertLess(c_per["ripple"], 1e-13)

        # Symmetric Hann N=16, H=4 breaks COLA with analytical ripple ~0.007246 (> 0.005)
        c_sym = g01.cola_envelope(16, 4, n_frames=12, periodic=False, power=2)
        self.assertFalse(c_sym["is_cola"])
        self.assertGreater(c_sym["ripple"], 0.005)

    def test_stft_istft_perfect_reconstruction_and_linearity(self) -> None:
        rng = np.random.default_rng(101)
        x1 = rng.standard_normal(512)
        x2 = np.sin(2.0 * np.pi * 7.0 * np.arange(512) / 512.0)

        s1 = g01.stft(x1, n_fft=64, hop_length=16, periodic=True, center=True)
        s2 = g01.stft(x2, n_fft=64, hop_length=16, periodic=True, center=True)
        s12 = g01.stft(0.7 * x1 - 1.3 * x2, n_fft=64, hop_length=16, periodic=True, center=True)
        self.assertLess(float(np.max(np.abs(s12 - (0.7 * s1 - 1.3 * s2)))), 1e-12)

        x1_hat = g01.istft(s1, hop_length=16, length=x1.size, periodic=True, center=True)
        self.assertLess(float(np.max(np.abs(x1 - x1_hat))), 1e-12)

        # Uncentered reconstruction must also match strictly inside steady-state interior.
        s_nc = g01.stft(x1, n_fft=32, hop_length=8, periodic=True, center=False)
        x_nc = g01.istft(s_nc, hop_length=8, length=x1.size, periodic=True, center=False)
        self.assertLess(float(np.max(np.abs(x1[32:-32] - x_nc[32:-32]))), 1e-12)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            g01.stft(np.array([1.0 + 1j, 2.0]), n_fft=4, hop_length=2)
        with self.assertRaises(ValueError):
            g01.cola_envelope(1, 1)


class TestG02MelFilterbankDiag(unittest.TestCase):
    """G02: HTK vs Slaney 128-Mel dead-band detection and equal-area tilt diagnostics."""

    def test_mel_scale_closed_form_anchors_and_invertibility(self) -> None:
        self.assertAlmostEqual(g02.hz_to_mel(0.0, scale="htk"), 0.0, places=12)
        self.assertAlmostEqual(
            g02.hz_to_mel(700.0, scale="htk"),
            2595.0 * math.log10(2.0),
            places=12,
        )
        # Slaney piecewise junction at (1000 Hz, 15.0 Mel)
        self.assertAlmostEqual(g02.hz_to_mel(1000.0, scale="slaney"), 15.0, places=12)
        self.assertAlmostEqual(g02.mel_to_hz(15.0, scale="slaney"), 1000.0, places=12)

        freqs = np.linspace(0.0, 8000.0, 41)
        for scale in ("htk", "slaney"):
            rt = g02.mel_to_hz(g02.hz_to_mel(freqs, scale=scale), scale=scale)
            self.assertLess(float(np.max(np.abs(rt - freqs))), 1e-10)

    def test_16k_400_128mel_htk_dead_bands_and_tilt_vs_slaney(self) -> None:
        # Independent dead-band oracle from exact triangle support condition: f_b < k*df < f_{b+2}
        df = 16000.0 / 400.0
        k_freqs = np.arange(201, dtype=np.float64) * df
        htk_mels = np.linspace(0.0, 2595.0 * math.log10(1.0 + 8000.0 / 700.0), 130)
        htk_hz = 700.0 * (np.power(10.0, htk_mels / 2595.0) - 1.0)
        expected_dead = [
            b for b in range(128) if not np.any((k_freqs > htk_hz[b]) & (k_freqs < htk_hz[b + 2]))
        ]
        self.assertEqual(expected_dead, [0, 3, 6, 13])

        diag_htk = g02.diagnose_mel_filterbank(16000, 400, 128, scale="htk", norm="none")
        self.assertEqual(diag_htk["dead_band_count"], 4)
        self.assertEqual(diag_htk["dead_band_indices"], [0, 3, 6, 13])
        self.assertAlmostEqual(diag_htk["area_tilt_octile_db"], 9.59, delta=0.01)
        self.assertGreater(diag_htk["white_noise_tilt_quarter_db"], 8.0)

        diag_slaney = g02.diagnose_mel_filterbank(16000, 400, 128, scale="slaney", norm="slaney")
        self.assertEqual(diag_slaney["dead_band_count"], 0)
        self.assertEqual(diag_slaney["dead_band_indices"], [])
        self.assertAlmostEqual(diag_slaney["area_tilt_octile_db"], 0.0, places=12)
        self.assertLess(abs(diag_slaney["white_noise_tilt_quarter_db"]), 0.2)

        # Zero-padding to N_fft=1024 resolves all HTK dead bands.
        diag_1024 = g02.diagnose_mel_filterbank(16000, 1024, 128, scale="htk", norm="none")
        self.assertEqual(diag_1024["dead_band_count"], 0)


class TestG03SroClockDrift(unittest.TestCase):
    """G03: Exact dual-crystal SRO drift arithmetic and linear ASRC compensation."""

    def test_exact_48000_vs_48003_3min_accounting(self) -> None:
        res = g03.simulate_sro_drift(
            fs_nominal=48000.0,
            fs_actual=48003.0,
            duration_s=180.0,
            target_aec_fs=16000.0,
        )
        self.assertAlmostEqual(res["sro_ppm"], 62.5, places=12)
        self.assertAlmostEqual(res["drift_samples_nominal"], 540.0, places=12)
        self.assertAlmostEqual(res["drift_ms"], 11.25, places=12)
        self.assertAlmostEqual(res["drift_taps_target_fs"], 180.0, places=12)

        # Negative clock drift symmetry
        res_neg = g03.simulate_sro_drift(48000.0, 47997.0, 180.0, 16000.0)
        self.assertAlmostEqual(res_neg["sro_ppm"], -62.5, places=12)
        self.assertAlmostEqual(res_neg["drift_samples_nominal"], -540.0, places=12)
        self.assertAlmostEqual(res_neg["drift_taps_target_fs"], -180.0, places=12)

    def test_linear_asrc_exact_on_affine_ramp_and_improves_multitone_erle(self) -> None:
        # Linear interpolation must reconstruct an affine function s(t) = a*t + b to machine precision.
        fs0, fs1 = 48000.0, 48003.0
        ppm = (fs1 - fs0) / fs0 * 1e6
        t_nom = np.arange(200, dtype=np.float64) / fs0
        t_act = np.arange(210, dtype=np.float64) / fs1
        s_ref = 3.5 * t_nom + 0.25
        s_drifted = 3.5 * t_act + 0.25
        s_comp = g03.linear_asrc_compensate(s_drifted, sro_ppm=ppm, output_length=200)
        self.assertLess(float(np.max(np.abs(s_comp - s_ref))), 1e-12)

        # Zero SRO must be exact identity
        s_id = g03.linear_asrc_compensate(s_ref, sro_ppm=0.0, output_length=200)
        self.assertLess(float(np.max(np.abs(s_id - s_ref))), 1e-14)

        # Multi-tone ERLE gain verification
        demo = g03.run_demo()
        self.assertGreater(demo["erle_asrc_compensated_db"], 50.0)
        self.assertGreater(demo["erle_gain_db"], 30.0)


class TestG04PitchYinCmndf(unittest.TestCase):
    """G04: YIN difference/CMNDF exactness, harmonic f0 accuracy, and k_max loop guard."""

    def test_no_bare_tau_variable_in_source(self) -> None:
        src_path = REPO_ROOT / "codes" / "kernels" / "g04_pitch_yin_cmndf.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "tau", "bare variable name 'tau' is forbidden in G04")
            elif isinstance(node, ast.arg):
                self.assertNotEqual(node.arg, "tau", "bare parameter name 'tau' is forbidden in G04")

    def test_period4_square_wave_and_direct_reference_parity(self) -> None:
        sq = np.tile(np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64), 8)
        diff, cmndf = g04.yin_cmndf(sq, k_max=10)
        self.assertEqual(diff[0], 0.0)
        self.assertEqual(cmndf[0], 1.0)
        self.assertEqual(diff[4], 0.0)
        self.assertEqual(cmndf[4], 0.0)
        self.assertEqual(diff[8], 0.0)
        self.assertEqual(cmndf[8], 0.0)
        # Half-period lag k_lag=2 is exact sign inversion: (1 - (-1))^2 = 4 per sample
        w_len = sq.size - 10
        self.assertAlmostEqual(diff[2], 4.0 * w_len, places=10)

        # Independent O(W * k_max) brute-force reference check on random frame
        rng = np.random.default_rng(404)
        frame = rng.standard_normal(96)
        k_max = 32
        w_len = frame.size - k_max
        d_fast, c_fast = g04.yin_cmndf(frame, k_max=k_max)
        d_ref = np.array(
            [float(np.sum((frame[:w_len] - frame[k : k + w_len]) ** 2)) for k in range(k_max + 1)],
            dtype=np.float64,
        )
        c_ref = np.ones(k_max + 1, dtype=np.float64)
        for k in range(1, k_max + 1):
            c_ref[k] = d_ref[k] / (float(np.sum(d_ref[1 : k + 1])) / k)
        self.assertLess(float(np.max(np.abs(d_fast - d_ref))), 1e-10)
        self.assertLess(float(np.max(np.abs(c_fast - c_ref))), 1e-10)

    def test_synthetic_harmonic_f0_accuracy(self) -> None:
        sr = 16000.0
        t = np.arange(1024, dtype=np.float64) / sr
        for target_f0 in (125.0, 200.0, 173.4):
            sig = (
                1.0 * np.sin(2.0 * np.pi * target_f0 * t)
                + 0.55 * np.sin(2.0 * np.pi * 2.0 * target_f0 * t + 0.3)
                + 0.30 * np.sin(2.0 * np.pi * 3.0 * target_f0 * t + 1.2)
            )
            est = g04.estimate_f0_yin(sig, sample_rate=sr)
            self.assertTrue(est["voiced"])
            self.assertLess(abs(est["f0_hz"] - target_f0), 0.5)

    def test_monotone_decreasing_cmndf_terminates_at_k_max(self) -> None:
        # Strictly decreasing CMNDF below threshold all the way to k_max must terminate cleanly.
        fake_cmndf = np.linspace(0.09, 0.001, 200, dtype=np.float64)
        fake_cmndf[0] = 1.0
        res = g04.estimate_f0_yin(
            np.zeros(400),
            sample_rate=16000.0,
            f_min=100.0,
            f_max=400.0,
            threshold=0.10,
            cmndf_override=fake_cmndf,
        )
        self.assertTrue(res["voiced"])
        self.assertEqual(res["k_lag_int"], res["k_max"])


class TestG05CepstrumLpcMfcc(unittest.TestCase):
    """G05: Levinson-Durbin AR/LPC, orthonormal DCT-II, real cepstrum & MFCC."""

    def test_levinson_durbin_ar1_closed_form_and_high_order_yule_walker(self) -> None:
        # Exact 1st-order AR: r = [4, 2] -> a1 = -0.5, E1 = 3.0
        a, k_refl, err = g05.levinson_durbin(np.array([4.0, 2.0]), order=1)
        self.assertAlmostEqual(float(a[0]), 1.0, places=14)
        self.assertAlmostEqual(float(a[1]), -0.5, places=14)
        self.assertAlmostEqual(float(k_refl[0]), -0.5, places=14)
        self.assertAlmostEqual(err, 3.0, places=14)

        # Independent direct Toeplitz linear solver check for order=6
        rng = np.random.default_rng(505)
        x = rng.standard_normal(512)
        order = 6
        r = np.array([float(np.dot(x[: 512 - lag], x[lag:])) for lag in range(order + 1)])
        a_ld, k_ld, e_ld = g05.levinson_durbin(r, order=order)

        toeplitz = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)], dtype=np.float64)
        a_direct = np.linalg.solve(toeplitz, -r[1 : order + 1])
        self.assertLess(float(np.max(np.abs(a_ld[1:] - a_direct))), 1e-12)
        self.assertTrue(np.all(np.abs(k_ld) < 1.0))
        # Exact error energy identity: E_p = r[0] + sum_{k=1..p} a_k r[k]
        e_check = float(r[0] + np.dot(a_ld[1:], r[1 : order + 1]))
        self.assertAlmostEqual(e_ld, e_check, places=10)

    def test_ortho_dct2_and_real_cepstrum_and_mfcc_gain_invariance(self) -> None:
        d_rect = g05.ortho_dct2_matrix(13, 40)
        self.assertLess(float(np.max(np.abs(d_rect @ d_rect.T - np.eye(13)))), 1e-13)

        d_sq = g05.ortho_dct2_matrix(16)
        self.assertLess(float(np.max(np.abs(d_sq @ d_sq.T - np.eye(16)))), 1e-13)
        self.assertLess(float(np.max(np.abs(d_sq.T @ d_sq - np.eye(16)))), 1e-13)

        # Real cepstrum vs complex FFT definition
        rng = np.random.default_rng(506)
        frame = rng.standard_normal(128)
        c_got = g05.real_cepstrum(frame, n_fft=128)
        c_ref = np.fft.ifft(np.log(np.maximum(np.abs(np.fft.fft(frame)), 1e-12))).real
        self.assertLess(float(np.max(np.abs(c_got - c_ref))), 1e-12)

        # MFCC physical invariance: multiplying a broadband waveform (all Mel bands above eps)
        # by constant g adds 2*log(g) uniformly across Mel bands, orthogonal to DCT rows c >= 1.
        t = np.arange(1600, dtype=np.float64) / 16000.0
        sig = (
            0.4 * np.sin(2.0 * np.pi * 300.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 1200.0 * t)
            + 0.05 * rng.standard_normal(1600)
        )
        m1 = g05.compute_mfcc(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13)
        m2 = g05.compute_mfcc(3.5 * sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13)
        self.assertEqual(m1.shape[0], 13)
        self.assertLess(float(np.max(np.abs(m2[1:] - m1[1:]))), 1e-10)
        # c0 shift equals sqrt(n_mels) * 2 * log(3.5)
        expected_c0_shift = math.sqrt(40.0) * 2.0 * math.log(3.5)
        self.assertLess(float(np.max(np.abs((m2[0] - m1[0]) - expected_c0_shift))), 1e-10)


class TestG06SpectralWienerSe(unittest.TestCase):
    """G06: Wiener gain closed form, SNR improvement, and oversubtraction musical noise."""

    def test_wiener_gain_closed_form_and_monotonicity(self) -> None:
        self.assertAlmostEqual(g06.wiener_gain(3.0), 0.75, places=15)
        self.assertAlmostEqual(g06.wiener_gain(1.0), 0.5, places=15)
        self.assertAlmostEqual(g06.wiener_gain(0.0), 0.0, places=15)

        xis = np.array([0.0, 0.25, 1.0, 3.0, 9.0, 99.0], dtype=np.float64)
        gains = g06.wiener_gain(xis)
        expected = np.array([0.0, 0.2, 0.5, 0.75, 0.9, 0.99], dtype=np.float64)
        self.assertLess(float(np.max(np.abs(gains - expected))), 1e-15)
        self.assertTrue(np.all(np.diff(gains) > 0.0))

        with self.assertRaises(ValueError):
            g06.wiener_gain(-0.1)

    def test_wiener_improves_snr_and_suppresses_oversubtraction_musical_noise(self) -> None:
        demo = g06.run_demo()
        self.assertAlmostEqual(demo["wiener_gain_xi3"], 0.75, places=12)
        self.assertAlmostEqual(demo["wiener_gain_xi1"], 0.5, places=12)
        # DD-Wiener improves output SNR clearly over raw noisy input
        self.assertGreater(demo["wiener_snr_db"], demo["input_snr_db"] + 3.0)
        # Aggressive oversubtraction (alpha=3, beta=0) creates severe spiky musical noise
        # (higher residual spectral kurtosis in noise frames) compared to DD-Wiener.
        self.assertGreater(demo["oversub_noise_kurtosis"], demo["wiener_noise_kurtosis"])
        self.assertGreater(demo["oversub_floor_hit_ratio"], 0.5)


class TestG07VadSchmittFsm(unittest.TestCase):
    """G07: 4-state Schmitt hysteresis VAD hand-computed transitions and edge cases."""

    def test_hand_verified_four_state_trajectory(self) -> None:
        # 2-frame spike [1,2] rejected; speech onset [5,6,7] confirmed;
        # hysteresis dip [8]=0.40 stays SPEECH; 2-frame pause [9,10] bridged via HANGOVER;
        # recovery [11]=0.40 -> SPEECH; 3-frame silence [12,13,14] closes at last active frame 11.
        probs = np.array(
            [
                0.10,              # 0: SILENCE
                0.80, 0.75,        # 1..2: MAYBE_SPEECH (only 2 < min_speech=3)
                0.10, 0.10,        # 3..4: SILENCE
                0.60, 0.70, 0.80,  # 5..6: MAYBE_SPEECH; 7: SPEECH (onset_start=5)
                0.40,              # 8: SPEECH (hysteresis >= 0.35)
                0.10, 0.10,        # 9..10: HANGOVER (2 < min_silence=3)
                0.40,              # 11: SPEECH (recovered >= 0.35)
                0.10, 0.10, 0.10,  # 12..13: HANGOVER; 14: SILENCE (closes [5, 12))
                0.10,              # 15: SILENCE
            ],
            dtype=np.float64,
        )
        res = g07.schmitt_vad_fsm(
            probs,
            theta_on=0.50,
            theta_off=0.35,
            min_speech_frames=3,
            min_silence_frames=3,
            pad_frames=1,
        )
        expected_states = [
            g07.SILENCE,
            g07.MAYBE_SPEECH, g07.MAYBE_SPEECH,
            g07.SILENCE, g07.SILENCE,
            g07.MAYBE_SPEECH, g07.MAYBE_SPEECH, g07.SPEECH,
            g07.SPEECH,
            g07.HANGOVER, g07.HANGOVER,
            g07.SPEECH,
            g07.HANGOVER, g07.HANGOVER, g07.SILENCE,
            g07.SILENCE,
        ]
        self.assertEqual(res["states"], expected_states)
        self.assertEqual(res["raw_segments"], [[5, 12]])
        self.assertEqual(res["segments"], [[4, 13]])
        self.assertFalse(bool(res["speech_mask"][1]))
        self.assertTrue(bool(res["speech_mask"][8]))

    def test_hysteresis_gap_does_not_trigger_from_silence_and_end_flush_and_pad_merge(self) -> None:
        # Constant prob inside (theta_off, theta_on) never triggers from SILENCE.
        mid = np.full(12, 0.42, dtype=np.float64)
        res_mid = g07.schmitt_vad_fsm(mid, theta_on=0.50, theta_off=0.35, min_speech_frames=2, min_silence_frames=2)
        self.assertEqual(res_mid["raw_segments"], [])
        self.assertEqual(res_mid["segments"], [])

        # Two closely spaced segments with pad_frames=2 merge into one, and tail utterance flushes cleanly.
        probs = np.array([0.8, 0.8, 0.0, 0.0, 0.8, 0.8], dtype=np.float64)
        res = g07.schmitt_vad_fsm(
            probs,
            theta_on=0.50,
            theta_off=0.35,
            min_speech_frames=2,
            min_silence_frames=2,
            pad_frames=2,
        )
        self.assertEqual(res["raw_segments"], [[0, 2], [4, 6]])
        self.assertEqual(res["segments"], [[0, 6]])


class TestG08CacheAwareChunkAttn(unittest.TestCase):
    """G08: Chunk-causal banded mask, causality isolation, and dual Ring-Buffer parity < 1e-12."""

    def test_chunk_causal_mask_exact_definition(self) -> None:
        for seq_len, c_m, c_l, c_r in ((11, 4, 5, 0), (13, 4, 6, 2), (9, 3, 0, 0)):
            got = g08.build_chunk_causal_mask(seq_len, c_m, c_l, c_r)
            ref = np.zeros((seq_len, seq_len), dtype=bool)
            for i in range(seq_len):
                b = i // c_m
                lo = max(0, b * c_m - c_l)
                hi = min(seq_len, (b + 1) * c_m + c_r)
                ref[i, lo:hi] = True
            np.testing.assert_array_equal(got, ref)

    def test_full_vs_streaming_dual_ring_buffer_parity_across_configs(self) -> None:
        rng = np.random.default_rng(808)
        configs = [
            # (T, D, H, Kc, C_M, C_L, C_R)
            (29, 16, 4, 5, 4, 8, 0),   # C_L > C_M, multiple ring wraps, C_R = 0
            (29, 16, 4, 5, 4, 8, 2),   # C_L > C_M, right lookahead C_R = 2
            (23, 12, 3, 7, 5, 3, 0),   # C_L < C_M (push >= capacity overwrite path)
            (17, 8, 2, 1, 4, 0, 0),    # Zero KV cache & Kc=1 (zero conv cache)
            (16, 16, 4, 3, 4, 4, 1),   # Exact divisible length
        ]
        for t_len, d_model, n_heads, k_c, c_m, c_l, c_r in configs:
            with self.subTest(cfg=(t_len, d_model, n_heads, k_c, c_m, c_l, c_r)):
                x = rng.standard_normal((t_len, d_model))
                params = g08._init_block_params(d_model=d_model, n_heads=n_heads, conv_kernel=k_c, seed=808 + t_len)
                y_full = g08.full_sequence_chunk_block(x, params, c_m, c_l, c_r)
                y_stream, stats = g08.streaming_chunk_block(x, params, c_m, c_l, c_r)

                max_diff = float(np.max(np.abs(y_full - y_stream)))
                self.assertLess(max_diff, 1e-12, f"parity error {max_diff} >= 1e-12")
                self.assertEqual(stats["kv_ring_capacity"], c_l)
                self.assertEqual(stats["conv_ring_capacity"], k_c - 1)

    def test_strict_chunk_causality_isolation(self) -> None:
        # Modifying future frames beyond (b+1)*C_M + C_R must produce ZERO change on chunk b outputs.
        rng = np.random.default_rng(809)
        x = rng.standard_normal((20, 16))
        params = g08._init_block_params(d_model=16, n_heads=4, conv_kernel=5, seed=809)

        for c_r in (0, 2):
            x_pert = x.copy()
            # Perturb strictly after chunk 1's visible horizon: (1 + 1)*4 + c_r = 8 + c_r
            x_pert[8 + c_r :] += 5.0
            y1, _ = g08.streaming_chunk_block(x, params, chunk_size=4, left_context=6, right_context=c_r)
            y2, _ = g08.streaming_chunk_block(x_pert, params, chunk_size=4, left_context=6, right_context=c_r)
            self.assertEqual(float(np.max(np.abs(y1[:8] - y2[:8]))), 0.0)

    def test_rel_shift_matches_bruteforce_double_loop(self) -> None:
        rng = np.random.default_rng(810)
        # (H, L_q, L_k, cache_offset) covering full-sequence square, streaming with C_R > 0, and tail chunk
        cases = [
            (4, 7, 7, 0),
            (3, 4, 12, 6),
            (2, 4, 14, 8),
            (4, 1, 9, 8),
        ]
        for n_heads, l_q, l_k, offset in cases:
            with self.subTest(case=(n_heads, l_q, l_k, offset)):
                bd_raw = rng.standard_normal((n_heads, l_q, 2 * l_k - 1))
                got = g08.rel_shift(bd_raw, key_len=l_k, cache_offset=offset)
                self.assertEqual(got.shape, (n_heads, l_q, l_k))

                # Independent double-loop brute-force oracle:
                # column p = (L_k - 1) - (r - c + offset) = (L_k - 1 - offset) - r + c
                ref = np.empty((n_heads, l_q, l_k), dtype=np.float64)
                for h in range(n_heads):
                    for r in range(l_q):
                        for c in range(l_k):
                            rel_dist = r - c + offset
                            pos_idx = (l_k - 1) - rel_dist
                            ref[h, r, c] = bd_raw[h, r, pos_idx]

                self.assertLess(float(np.max(np.abs(got - ref))), 1e-12)

        # Also verify direct dot product Q_v[r] . P[i - j] against sinusoidal_rel_pos_emb + rel_shift
        d_model, n_heads, l_q, l_k, offset = 12, 3, 4, 10, 5
        d_head = d_model // n_heads
        q_v = rng.standard_normal((n_heads, l_q, d_head))
        w_p = rng.standard_normal((d_model, d_model)) * 0.3
        pe = g08.sinusoidal_rel_pos_emb(l_k, d_model)
        p_proj = (pe @ w_p).reshape(2 * l_k - 1, n_heads, d_head).transpose(1, 0, 2)
        bd_shifted = g08.rel_shift(np.matmul(q_v, p_proj.transpose(0, 2, 1)), key_len=l_k, cache_offset=offset)

        direct = np.empty((n_heads, l_q, l_k), dtype=np.float64)
        for h in range(n_heads):
            for r in range(l_q):
                for c in range(l_k):
                    d_ij = r - c + offset
                    direct[h, r, c] = float(np.dot(q_v[h, r], p_proj[h, (l_k - 1) - d_ij]))
        self.assertLess(float(np.max(np.abs(bd_shifted - direct))), 1e-12)

    def test_wrong_offset_counterexample_exceeds_threshold(self) -> None:
        rng = np.random.default_rng(20260801)
        x = rng.standard_normal((29, 16))
        params = g08._init_block_params(d_model=16, n_heads=4, conv_kernel=5, seed=202608)

        y_full = g08.full_sequence_chunk_block(x, params, chunk_size=4, left_context=8, right_context=0)
        y_ok, stats_ok = g08.streaming_chunk_block(
            x, params, chunk_size=4, left_context=8, right_context=0, wrong_offset=False
        )
        y_bad, stats_bad = g08.streaming_chunk_block(
            x, params, chunk_size=4, left_context=8, right_context=0, wrong_offset=True
        )

        self.assertFalse(stats_ok["wrong_offset"])
        self.assertTrue(stats_bad["wrong_offset"])
        self.assertLess(float(np.max(np.abs(y_full - y_ok))), 1e-12)
        # Chunk 0 has L_hist=0, so wrong_offset=True still matches on frames [0, 4).
        self.assertLess(float(np.max(np.abs(y_full[:4] - y_bad[:4]))), 1e-12)
        # Once KV history is populated (frames >= 4), omitting cache_offset causes large divergence (> 0.25).
        self.assertGreater(float(np.max(np.abs(y_full - y_bad))), 0.25)

        demo = g08.run_demo()
        self.assertLess(float(demo["max_abs_diff_cr0"]), 1e-12)
        self.assertLess(float(demo["max_abs_diff_cr2"]), 1e-12)
        self.assertGreater(float(demo["max_abs_diff_wrong_offset_cr0"]), 0.25)


if __name__ == "__main__":
    unittest.main()
