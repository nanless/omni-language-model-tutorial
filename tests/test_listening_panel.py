"""Independent checks with a fixed CPU fixture. No listening or human results."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_audio_inventory as inventory
from scripts import listening_panel as panel


class SignalChecks(unittest.TestCase):
    def test_high_band_and_pause_measurements(self):
        # Equal length silent, 1 kHz and 6 kHz blocks. The tones have equal power
        # but concatenating them introduces leakage, so check an isolated sum too.
        t = np.arange(320) / 16000
        low = 1000 * np.sin(2 * np.pi * 1000 * t)
        high = 1000 * np.sin(2 * np.pi * 6000 * t)
        self.assertAlmostEqual(inventory.artifact_probes(low + high, 16000)["above_4khz_fraction"], 0.5)
        probe = inventory.artifact_probes(np.r_[low, high, np.zeros(639)], 16000)
        self.assertEqual((probe["quiet_20ms_blocks"], probe["full_20ms_blocks"]), (1, 3))
        self.assertIsNone(inventory.artifact_probes(low, 8000)["above_4khz_fraction"])
        self.assertIsNone(inventory.artifact_probes(np.zeros(320), 16000)["above_4khz_fraction"])

    def test_tone_windows_and_artifacts(self):
        files = {Path(row["path"]).name: row for row in inventory.audit()["files"]}
        tracks = files["ch19_mandarin_4tones_clean.wav"]["tone_f0_hz"]
        self.assertLess(np.ptp(tracks[0]), 2)
        self.assertGreater(tracks[1][-1] - tracks[1][0], 30)
        self.assertLess(min(tracks[2][1:3]), min(tracks[2][0], tracks[2][-1]))
        self.assertGreater(tracks[3][0] - tracks[3][-1], 50)
        flat = files["ch19_mandarin_4tones_collapsed.wav"]["tone_f0_hz"]
        np.testing.assert_allclose(flat, 192, atol=2)
        for name in ("ch12_pstn_g711_mulaw_3k4.wav", "ch12_bluetooth_hfp_cvsd_8k.wav"):
            self.assertLess(files[name]["channel_probes"][0]["above_4khz_fraction"], 1e-5)
        self.assertGreater(files["ch12_clean_16k_wideband.wav"]["channel_probes"][0]["above_4khz_fraction"], .1)

    def test_wrong_source_and_measurements(self):
        for directory, changes in [
            ("assets/audio/real_voice", [{"offset_seconds": 50}, {"source_item": "unknown"},
                                         {"source_url": "https://invalid.example/download/sestinas_1808_librivox/"
                                                        "sestinas_001_various_64kb.mp3"}, {"license": "unknown"}]),
            ("codes/chapters/ch11/audio", [{"ch0_user_rms_dbfs": -13}, {"ch1_sys_peak_dbfs": -3},
                                           {"channel_layout": "reversed"}, {"sample_rate_hz": 8000}]),
            ("codes/chapters/ch03/audio", [{"export_gain": False}, {"channels": True}, {"rms_dbfs": -3}]),
        ]:
            base = inventory.ROOT / directory
            data = json.loads((base / "MANIFEST.json").read_bytes())
            real = "clips" in data
            entry = data["clips" if real else "files"][0]
            raw = (base / entry.get("filename", entry.get("file"))).read_bytes()
            for change in changes:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    inventory.verify(raw, {**entry, **change}, data, real)
            if real:
                with TemporaryDirectory() as tmp:
                    (Path(tmp) / entry["source_file"]).write_bytes(b"wrong source")
                    with self.assertRaisesRegex(ValueError, "original MP3"):
                        inventory.source_match(Path(tmp), entry, raw)


class BlindComparison(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "study"
        self.plan = panel.prepare(self.folder, "plc", 4, 61, "rehearsal")
        self.people = self.plan["assignments"]

    def fill(self, person, signed_scores, control="0"):
        """Fixture convention: positive always means the PLC clip is preferred."""
        with (self.folder / person["ticket"] / "ratings.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(panel.FIELDS)
            scores = iter(signed_scores)
            for trial, (a, b) in enumerate(person["trials"], 1):
                if a.startswith("ch02"):
                    status, response = ("withdrawn", "") if control == "withdrawn" else ("rated", control)
                else:
                    value = next(scores)
                    if isinstance(value, str):
                        status, response = value, ""
                    else:
                        status = "rated"
                        response = value if b == "ch12_loss5_linear_plc.wav" else -value
                w.writerow([person["ticket"], trial, status, response])

    def test_counterbalanced_replay_and_listener_bootstrap(self):
        first = []
        for person in self.people:
            comparisons = [pair for pair in person["trials"] if pair[0].startswith("ch12")]
            self.assertEqual(comparisons[0][::-1], comparisons[1])
            first.append(comparisons[0][0])
            self.assertEqual(len(list((self.folder / person["ticket"]).glob("*.wav"))), 6)
        self.assertEqual(first.count("ch12_loss5_linear_plc.wav"), 2)
        self.fill(self.people[0], [3, 1])  # listener mean +2
        self.fill(self.people[1], [-2, 0], "2")  # listener mean -1, non-tie on control
        self.fill(self.people[2], [3, "skipped"])  # do not include partial mean +3
        self.fill(self.people[3], ["withdrawn"] * 2, "withdrawn")
        report = panel.analyze(self.folder)
        self.assertEqual(report["mode"], "rehearsal")
        self.assertEqual(report["complete_listeners"], 2)
        self.assertEqual(report["withdrawn"], 1)
        self.assertEqual(report["candidate_minus_baseline"], 0.5)
        # For two draws of two listeners, possible means are -1, 0.5 and 2.
        self.assertEqual(report["ci95"], [-1, 2])
        self.assertEqual(report["comparison_trials"], {"rated": 5, "skipped": 1, "withdrawn": 2})
        self.assertEqual(report["identical_control"], {"tie": 2, "non_tie": 1, "withdrawn": 1})

    def test_incomplete_and_single_listener(self):
        for person in self.people:
            self.fill(person, ["unclear", "device_error"])
        result = panel.analyze(self.folder)
        self.assertIsNone(result["candidate_minus_baseline"])
        self.assertIsNone(result["ci95"])
        self.fill(self.people[0], [0, 0])
        result = panel.analyze(self.folder)
        self.assertEqual(result["candidate_minus_baseline"], 0)
        self.assertIsNone(result["ci95"])
        self.assertEqual(result["bootstrap_draws"], 0)

    def test_consent_required_before_reading_panel_ratings(self):
        other = self.folder.parent / "consent_test"
        panel.prepare(other, "rvq", 1, 17, "panel")
        with self.assertRaisesRegex(ValueError, "consent"):
            panel.analyze(other)
        with self.assertRaisesRegex(ValueError, "integer"):
            panel.analyze(other, consent_confirmed=True)  # uncollected form remains invalid
        with self.assertRaises(FileExistsError):
            panel.prepare(other, "tone", 2, 7, "rehearsal")

    def test_rejects_incomplete_wrong_order_cross_panel_or_corruption(self):
        for person in self.people:
            self.fill(person, [2, 1])
        home = self.folder / self.people[0]["ticket"]
        sheet = home / "ratings.csv"
        rows = sheet.read_text(encoding="utf-8").splitlines()
        for lines in (rows[:3], [rows[0], rows[1], rows[1], rows[3]],
                      [rows[0], "other,1,rated,1", *rows[2:]]):
            sheet.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                panel.analyze(self.folder)
        for invalid in ("nan", "4", "0.5", "True", ""):
            self.fill(self.people[0], [1, 2], invalid)
            with self.assertRaisesRegex(ValueError, "integer"):
                panel.analyze(self.folder)
        self.fill(self.people[0], ["withdrawn", 1])
        with self.assertRaisesRegex(ValueError, "withdrawn participant"):
            panel.analyze(self.folder)
        self.fill(self.people[0], [1, 2])
        (home / "1-2.wav").write_bytes(b"other condition")
        with self.assertRaisesRegex(ValueError, "Stimulus mismatch"):
            panel.analyze(self.folder)
        self.plan["assignments"][0]["trials"][0].reverse()
        (self.folder / "key.json").write_text(json.dumps(self.plan), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Plan changed"):
            panel.analyze(self.folder)
