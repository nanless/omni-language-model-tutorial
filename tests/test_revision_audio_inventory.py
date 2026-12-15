"""Test the independent listening-set reader without calling a generator."""
from hashlib import sha256
import json
import struct
import unittest
import wave

import numpy as np

from scripts.audit_audio_inventory import ROOT, audit, measure_pcm, verify


class TestInventory(unittest.TestCase):
    @staticmethod
    def _pcm(path):
        with wave.open(str(path), "rb") as stream:
            raw = stream.readframes(stream.getnframes())
            return np.frombuffer(raw, dtype="<i2").reshape(-1, stream.getnchannels()).astype(float)

    def test_audio_inputs_and_pcm_endpoints(self):
        manifests = sorted(ROOT.glob("codes/chapters/ch*/audio/MANIFEST.json"))
        self.assertEqual(len(manifests), 18)
        for path in manifests:
            manifest = json.loads(path.read_text(encoding="utf8"))
            ch = path.parent.parent.name
            hashes = manifest["generator_inputs"]
            self.assertIn(f"codes/chapters/{ch}/examples/generate_{ch}_audio.py", hashes)
            self.assertIn("codes/chapters/ch00/io_contracts.py", hashes)
            if ch == "ch15":
                # Relative re-export, not directly imported by the generator.
                self.assertIn("codes/chapters/ch15/core/hearing_aid_comb.py", hashes)
            for source, digest in hashes.items():
                self.assertEqual(sha256((ROOT / source).read_bytes()).hexdigest(), digest, source)
            for wav in path.parent.glob("*.wav"):
                pcm = self._pcm(wav)
                self.assertLessEqual(np.max(np.abs(pcm[[0, -1]])), 0.01 * 32768, str(wav))

    def test_noise_windows_and_scene_levels(self):
        folder = ROOT / "codes/chapters/ch05/audio"
        speech = self._pcm(folder / "ch05_clean_speech_sim.wav")[:, 0]
        noise = self._pcm(folder / "ch05_noisy_snr5_sim.wav")[:, 0] - speech
        active = np.zeros(speech.size, dtype=bool)
        for start, stop in [(100, 520), (580, 980), (1120, 1560), (1640, 2040), (2120, 2460)]:
            active[start * 16:stop * 16] = True
        for region, expected in [(slice(None), 5), (active, 6)]:
            ratio = np.sum(speech[region] ** 2) / np.sum(noise[region] ** 2)
            self.assertAlmostEqual(10 * np.log10(ratio), expected, delta=0.01)
        # The independent 0.92 and 0.88 peak targets would make the ratio nearly 1.
        scenes = ROOT / "codes/chapters/ch07/audio"
        alarm = self._pcm(scenes / "ch07_scene_alarm_plus_voice.wav")
        rain = self._pcm(scenes / "ch07_scene_rain_plus_chime.wav")
        self.assertGreater(np.max(np.abs(alarm)) / np.max(np.abs(rain)), 1.3)

    def test_comb_demo_uses_the_same_dry_phrase(self):
        y = self._pcm(ROOT / "codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav")[:, 0]
        dry = []
        for start_ms, delay_ms in [(100, 12), (1780, 2)]:
            start, delay = 16 * start_ms, 16 * delay_ms
            x = y[start:start + 1320 * 16].copy()
            for i in range(delay, len(x)):
                x[i] -= 0.85 * x[i - delay]
            dry.append(x)
        # Inverting the two stable combs amplifies each 0.5 LSB rounding error by at most 1/(1-0.85).
        self.assertLessEqual(np.max(np.abs(dry[0] - dry[1])), 1 / (1 - 0.85))
        self.assertTrue(np.any(y[1420 * 16:1432 * 16]))
        self.assertFalse(np.any(y[1432 * 16:1780 * 16]))

    def test_edition(self):
        report = audit()
        self.assertEqual(len(report["files"]), 121)
        self.assertEqual(report["listening_panel"], "unverified")
        records = [r for r in report["files"] if r["kind"] == "recorded"]
        self.assertEqual(len(records), 9)
        self.assertEqual({r["frames"] for r in records}, {38400})
        self.assertEqual(sorted(r["start_s"] for r in records), [20]*3 + [50]*3 + [80]*3)
        self.assertTrue(all(len(r["channel_probes"]) == r["channels"] for r in report["files"]))
        self.assertEqual(sum("export_gain" in r for r in report["files"]), 112)
        json.dumps(report, allow_nan=False)

    def test_signed_full_scale_and_channel_order(self):
        # Three interleaved stereo frames. The first difference exceeds int16.
        pcm = struct.pack("<6h", -32768, 0, 32767, 1, 0, 3)
        header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ",
                             16, 1, 2, 16000, 64000, 4, 16, b"data", len(pcm))
        info = measure_pcm(header + pcm)
        self.assertEqual(info["frames"], 3)
        left, right = info["channel_probes"]
        self.assertEqual((left["rail_samples"], left["max_step_linear"]), (2, 65535 / 32768))
        self.assertEqual((right["rail_samples"], right["max_step_frame"]), (0, 2))
        self.assertEqual(right["peak_linear"], 3 / 32768)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            measure_pcm(header + pcm[:-2])

    def test_manifest_contradictions(self):
        for folder, key in (("codes/chapters/ch00/audio", "files"), ("assets/audio/real_voice", "clips")):
            base = ROOT / folder
            manifest = json.loads((base / "MANIFEST.json").read_text(encoding="utf8"))
            entry = manifest[key][0]
            raw = (base / entry["file"]).read_bytes()
            real = key == "clips"
            with self.assertRaisesRegex(ValueError, "SHA"):
                verify(raw[:-1] + bytes([raw[-1] ^ 1]), entry, manifest, real)
            changes = [{"channels": 2}, {"duration_seconds" if real else "duration_s": 1}]
            changes += ([{"license": ""}, {"source_file": "other"}, {"offset_seconds": -1}]
                        if real else [{"n_samples": 1}, {"export_gain": .4375}])
            for update in changes:
                with self.subTest(folder=folder, update=update), self.assertRaises(ValueError):
                    verify(raw, {**entry, **update}, manifest, real)
