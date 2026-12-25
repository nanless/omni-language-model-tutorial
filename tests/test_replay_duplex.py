"""Offline verification only. No Chrome, audio device or Node in the unit suite."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts import replay_duplex as replay

REPORT = Path(__file__).resolve().parents[1] / "reports/replay_duplex.json"


def copy_audio(path):
    for source in replay.AUDIO.iterdir():
        if source.suffix in (".wav", ".json"):
            (path / source.name).write_bytes(source.read_bytes())
    return path / "MANIFEST.json"


class StereoReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = strict_json_loads(REPORT.read_bytes())

    def test_calibration_exercises_every_signed_code(self):
        with wave.open(BytesIO(replay.calibration())) as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, 16000, 65536))
            self.assertEqual(struct.unpack("<65536h", wav.readframes(65536)), tuple(range(-32768, 32768)))

    def test_browser_override_works_without_a_build_toolchain(self):
        # Locate a known executable only. Never launch anything during unit tests.
        with patch.dict(os.environ, {"CHROME_BIN": sys.executable}):
            self.assertEqual(Path(replay.chrome_binary()).resolve(), Path(sys.executable).resolve())
        with patch.dict(os.environ, {"CHROME_BIN": str(REPORT / "missing")}):
            with self.assertRaisesRegex(SystemExit, "CHROME_BIN"):
                replay.chrome_binary()

    def test_mute_window_is_half_open_and_only_affects_system(self):
        # A nonzero stereo signal exposes a one-sample offset at either edge.
        raw = struct.pack("<hh", 13, -15) * 51200
        dry, wet = replay.reference(raw)
        self.assertEqual(dry, bytes(4 * 320) + raw)
        self.assertEqual(wet, bytes(4 * 320) + raw[:4 * 20800]
                         + struct.pack("<hh", 13, 0) * 3200 + raw[4 * 24000:])
        with self.assertRaises(ValueError):
            replay.reference(raw[:-4])

    def test_browser_evidence_matches_public_controls(self):
        replay.check(self.snapshot)
        samples = self.snapshot["simulation"]["inputs"]
        measured = self.snapshot["browser"]["rows"]
        self.assertEqual(len(measured), 10)
        self.assertEqual([s["changed_system_samples"] for s in samples[4:7]], [3200, 0, 2385])
        self.assertNotEqual(measured[4]["through"], measured[4]["gated"])
        self.assertEqual(measured[5]["through"], measured[5]["gated"])
        self.assertEqual(self.snapshot["browser"]["events"], 20)
        self.assertEqual(self.snapshot["browser"]["faults"], 0)

    def test_counterfeit_scope_and_channel_drift(self):
        for layer in ("hardware_playback", "human_conversation", "assistive_technology"):
            with self.subTest(layer=layer):
                altered = deepcopy(self.snapshot)
                altered[layer].update(status="matched", faults=0, events=20)
                with self.assertRaises(ValueError):
                    replay.check(altered)
        for field, value in [("events", 19), ("faults", False), ("network", "online"),
                             ("last_code", 0), ("sample_rate_hz", 48000), ("warmup_clips", 0)]:
            with self.subTest(field=field):
                altered = deepcopy(self.snapshot)
                altered["browser"][field] = value
                with self.assertRaises(ValueError):
                    replay.check(altered)
        altered = deepcopy(self.snapshot)
        observed = altered["browser"]
        observed["rows"][4]["gated"] = observed["rows"][4]["through"]
        with self.assertRaises(ValueError):
            replay.check(altered)
        result = replay.result(altered["simulation"]["inputs"], observed)
        self.assertEqual(result["browser"]["status"], "mismatch")
        self.assertEqual(result["browser"]["faults"], 1)
        with self.assertRaises(ValueError):
            replay.check(result)

    def test_missing_run_or_incomplete_trace(self):
        rows = self.snapshot["simulation"]["inputs"]
        simulated = replay.result(rows)
        for layer in ("browser", "hardware_playback", "human_conversation", "assistive_technology"):
            self.assertEqual(simulated[layer], {"status": "unverified", "faults": None, "events": None})
        with self.assertRaisesRegex(ValueError, "completed"):
            replay.check(simulated)
        observed = deepcopy(self.snapshot["browser"])
        observed["warmup"]["gated"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Warm-up"):
            replay.result(rows, observed)
        observed["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.result(rows, observed)

    def test_utc_requires_full_calendar_date_time_and_seconds(self):
        for stamp in ("2026-12-13+00:00", "2026-12-13T03:27+00:00", "2026-12-13T03:27:46.000+00:00",
                      "2026-12-13T03:27:46+08:00", "2026-02-30T03:27:46+00:00"):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                changed = deepcopy(self.snapshot)
                changed["browser"]["recorded_utc"] = stamp
                replay.check(changed)

    def test_root_and_clip_format_must_agree_with_the_fixed_roles_and_wav(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = copy_audio(path)
            base = json.loads(manifest.read_bytes())
            wrong = {"channel_layout": "Ch0=System, Ch1=User", "channels": 1,
                     "sample_rate": 48000, "sample_width_bytes": 1, "n_frames": 51199, "duration_s": 3.1}
            for level in ("root", "clip", "both"):
                for key, value in wrong.items():
                    altered = deepcopy(base)
                    if level != "clip":
                        altered[key] = value
                    if level != "root":
                        for item in (altered["files"] if level == "both" else altered["files"][-1:]):
                            item[key] = value
                    manifest.write_text(json.dumps(altered))
                    with self.subTest(level=level, key=key), self.assertRaisesRegex(ValueError, key):
                        replay.check(self.snapshot, path)
            base["files"][0]["bytes"] += 1
            manifest.write_text(json.dumps(base))
            with self.assertRaisesRegex(ValueError, "bytes"):
                replay.check(self.snapshot, path)

    def test_rehashed_wav_with_invalid_bit_depth_or_frame_count(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = copy_audio(path)
            data = json.loads(manifest.read_bytes())
            row = data["files"][0]
            wav = path / row["filename"]
            original = wav.read_bytes()
            for offset, value in [(34, 15), (40, 204796), (22, 1), (24, 48000)]:
                modified = bytearray(original)
                struct.pack_into("<H" if offset in (34, 22) else "<I", modified, offset, value)
                wav.write_bytes(modified)
                row["sha256"] = sha256(modified).hexdigest()
                manifest.write_text(json.dumps(data))
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "audio format"):
                    replay.inputs(path)

    def test_changed_source_and_nonoverwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            copy_audio(path)
            next(path.glob("*.wav")).write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "Fixture hash"):
                replay.check(self.snapshot, path)
            saved = path / "prior.json"
            saved.write_text("previous")
            with patch.object(replay, "browser") as browser, patch("sys.stderr"), \
                    patch("sys.argv", ["replay_duplex", "--browser", "--save", str(saved)]):
                with self.assertRaises(SystemExit):
                    replay.main()
                browser.assert_not_called()
            self.assertEqual(saved.read_text(), "previous")
