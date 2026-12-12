"""Test the independent listening-set reader without calling a generator."""
import json
import struct
import unittest

from scripts.audit_audio_inventory import ROOT, audit, measure_pcm, verify


class TestInventory(unittest.TestCase):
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
