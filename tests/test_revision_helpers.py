"""Independent boundary cases for the five previously unexercised helpers."""

import math
import unittest

import numpy as np

from codes.chapters.appendix_b.core.cascade_triage import run_all_capstones
from codes.chapters.ch02.core.stft_mel import log_mel_spectrogram_slaney, mean_abs_offdiag_corr
from codes.chapters.ch04.core.delay_pattern import _stable_softmax
from codes.chapters.ch15.core.foa_ambix_so3 import foa_diffuseness


class RevisionHelperTests(unittest.TestCase):
    def test_slaney_silence_and_amplitude_doubling(self):
        silent = log_mel_spectrogram_slaney(np.zeros(16000))
        self.assertEqual(silent.shape, (80, 1 + (16000 - 400) // 160))
        np.testing.assert_allclose(silent, math.log(1e-10), atol=1e-13, rtol=0)
        tone = np.sin(2 * np.pi * 400 * np.arange(16000) / 16000)
        change = log_mel_spectrogram_slaney(2 * tone) - log_mel_spectrogram_slaney(tone)
        self.assertAlmostEqual(change.max(), math.log(4), places=10)
        self.assertAlmostEqual(change.min(), 0.0, places=10)

    def test_valid_row_pairs_and_no_pair_convention(self):
        a, b, flat = [1, -1, 0, 0], [0, 0, 1, -1], [3] * 4
        self.assertAlmostEqual(mean_abs_offdiag_corr([a, [-1, 1, 0, 0], flat]), 1)
        self.assertEqual(mean_abs_offdiag_corr([a, b]), 0)
        # A return value of zero also denotes no pair of varying rows.
        self.assertEqual(mean_abs_offdiag_corr([a, flat]), 0)
        self.assertEqual(mean_abs_offdiag_corr([flat, flat]), 0)

    def test_softmax_large_offsets_and_axis(self):
        x = np.array([0, 0, -math.log(2)])[:, None] + [10000, -10000]
        with np.errstate(over="raise"):
            actual = _stable_softmax(x, axis=0)
        np.testing.assert_allclose(actual, [[.4, .4], [.4, .4], [.2, .2]], atol=1e-12, rtol=0)

    def test_diffuseness_silent_and_weak_plane_wave(self):
        # Single impulse at the Hann maximum: each of the 257 rFFT bins
        # has the same magnitude. Direct front incidence means W=X, Y=Z=0.
        field = np.zeros((4, 512))
        # Silence has no measurable direction; 1 is only the guarded convention.
        self.assertEqual(foa_diffuseness(field), 1)
        field[[0, 3], 256] = 1
        self.assertEqual(foa_diffuseness(field), 0)
        amp = 1e-10
        expected = 1e-18 / (257 * amp**2 + 1e-18)
        self.assertAlmostEqual(foa_diffuseness(field * amp), expected, places=6)

    def test_all_twelve_diagnostics_including_both_cases_per_layer(self):
        reports = run_all_capstones()
        self.assertEqual(set(reports), {f"E21-{i:02d}" for i in range(1, 13)})
        for i in range(1, 13):
            key = f"E21-{i:02d}"
            self.assertEqual(reports[key]["id"], key)
            self.assertEqual(reports[key]["layer"].split("_")[0], f"L{(i + 1) // 2}")
        self.assertEqual(reports["E21-01"]["fault_code"], "AEC_REFERENCE_BYPASS")
        self.assertEqual(reports["E21-12"]["fault_code"], "QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK")
