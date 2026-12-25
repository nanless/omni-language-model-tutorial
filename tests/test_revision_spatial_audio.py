"""Independent checks for spatial estimation and listening guides."""
from pathlib import Path
import importlib
import json
import re
import unittest
import wave

import numpy as np

from codes.chapters.ch15.core.beamforming_oa import (
    ab_sdr_db, iwamoto_opd_decompose, simulate_ula_beamforming_vs_codec_phase,
)
from codes.chapters.ch15.core.foa_ambix_so3 import foa_active_intensity_doa
from codes.chapters.ch15.core.hearing_aid_comb import evaluate_sing_monaural_microstructure


ROOT = Path(__file__).resolve().parents[1]


class SpatialAudio(unittest.TestCase):
    def test_loss_and_projection(self):
        for c in (0.2, 0.0):
            target = np.array([1., 0., 0.])
            noise = np.array([c, 1., 0.])
            mix = (np.array([.85, .25, .4]) + target + noise) / 2
            result = iwamoto_opd_decompose(mix, target, noise)
            self.assertAlmostEqual(result["gamma_s"], .925 + c / 2)
            expected = 10 * np.log10((.925 + c / 2)**2 / (.625**2 + 10 * .2**2))
            self.assertAlmostEqual(ab_sdr_db(result, 10), expected, delta=.0001)
        y = np.array([0, 0, 0, 0, 10])
        self.assertEqual(np.abs(y - np.mean(y)).mean(), 3.2)
        self.assertEqual(np.abs(y - np.median(y)).mean(), 2.)

    def test_power_before_and_after_log(self):
        cases = simulate_ula_beamforming_vs_codec_phase(n_trials=300, seed=1402)
        row = cases["codec_phase_jitter_sweep"][3]
        self.assertAlmostEqual(row["mean_log_leakage_db"], -12.3774, places=4)
        self.assertAlmostEqual(row["log_mean_leakage_db"], -10.0703, places=4)
        self.assertAlmostEqual(row["jensen_gap_db"], 2.3071, places=4)
        self.assertAlmostEqual(cases["codec_phase_jitter_sweep"][0]["jensen_gap_db"], 0)

    def test_foa_sign_and_sing(self):
        x = -np.ones(1024)
        for sign in (-1, 1):
            for relative in (-1, 0, 1):
                signal = sign * np.stack([relative*x, x*0, x*0, x])
                result = foa_active_intensity_doa(signal)
                self.assertEqual(result["direction_valid"], relative != 0)
                self.assertEqual(np.sign(result["intensity_vec"][0]), relative)
        result = evaluate_sing_monaural_microstructure(n_trials_per_sector=25, seed=1410)
        for mode, hits in zip(("broadband_16khz", "phone_8khz_cutoff", "narrowband_1khz_tone"),
                              (196, 117, 24)):
            self.assertEqual(result[mode]["total"], 200)
            self.assertEqual(result[mode]["correct"], hits)

    def test_listening_guide_scope(self):
        def check(guide, expected, allowed_inputs=frozenset()):
            names = set(re.findall(r"[A-Za-z0-9_.-]+\.wav", guide))
            self.assertEqual(names - allowed_inputs, expected)
            for short in re.findall(r"\bch\d+_\d\d\b", guide):
                self.assertTrue(any(f.startswith(short + "_") for f in expected))
        scripts = list((ROOT / "codes/chapters").glob("ch*/examples/generate_ch*_audio.py"))
        self.assertGreaterEqual(len(scripts), 18)
        for script in scripts:
            with self.subTest(script=script.name):
                module = importlib.import_module(".".join(script.relative_to(ROOT).with_suffix("").parts))
                guide = module.format_listening_guide()
                audio = script.parents[1] / "audio"
                manifest = json.loads((audio / "MANIFEST.json").read_text(encoding="utf-8"))
                expected = {
                    item["file"] if "file" in item else item["filename"]
                    for item in manifest["files"]
                }
                allowed_inputs = {
                    Path(k).name
                    for k in manifest.get("generator_inputs", {})
                    if k.endswith(".wav")
                }
                check(guide, expected, allowed_inputs)
                if script.parents[1].name in ("ch11", "ch15"):
                    with self.assertRaises(AssertionError):
                        check(guide + " ch09_01 ch14_01", expected, allowed_inputs)

    def test_pcm_edges(self):
        from codes.chapters.ch12.examples.generate_ch12_audio import _loss_guide_metrics
        count, changed, all_edges, visible = _loss_guide_metrics()
        self.assertEqual((count, changed, all_edges[0], visible[0]), (6, 3, 10, 5))
        signals = []
        for stem in ("clean_16k_wideband", "loss5_zerofill", "loss5_linear_plc"):
            path = ROOT / "codes/chapters/ch12/audio" / f"ch12_{stem}.wav"
            with wave.open(str(path)) as track:
                signals.append(np.frombuffer(track.readframes(track.getnframes()), "<i2").astype(float))
        ref, zero, plc = signals
        frames = np.flatnonzero((ref != zero).reshape(-1, 320).any(axis=1))
        self.assertEqual(len(frames), 3)
        edges = np.unique(np.r_[frames, frames+1]) * 320
        jump = np.abs(np.diff(signals, axis=1)[:, edges-1])
        errors = ((jump[1:] - jump[0])**2).sum(axis=1)
        for _, reduction in [visible, all_edges]:
            self.assertAlmostEqual(reduction, 100 * (1-errors[1]/errors[0]), delta=.02)
