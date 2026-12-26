"""Unit tests for Audio Pack v2 assets, MANIFEST_V2.json, and acoustic audit gates."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from scripts.audit_audio_v2 import (
    MANIFEST_V2_PATH,
    REQUIRED_FIELDS,
    ROOT,
    audit_audio_pack_v2,
    validate_license_string,
)
from scripts.build_audio_pack_v2 import (
    REUSED_REAL_MASTERS,
    check_manifest_readonly,
)


class TestAudioPackV2(unittest.TestCase):
    def test_full_audit_passes(self) -> None:
        report = audit_audio_pack_v2(MANIFEST_V2_PATH, ROOT)
        self.assertTrue(report["passed"], msg=f"Audit failed with errors: {report['errors']}")
        self.assertEqual(report["new_v2_clips"], 23)
        self.assertEqual(report["reused_real_masters"], 14)
        self.assertEqual(report["total_clips"], 37)

    def test_builder_readonly_check_passes(self) -> None:
        self.assertEqual(check_manifest_readonly(), 0)

    def test_manifest_schema_and_expected_files(self) -> None:
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "2.0")
        clips = manifest["clips"]
        by_id = {c["id"]: c for c in clips}

        expected_new_ids = {
            # Hero (5)
            "hero_zh_cafe_clean_3200ms",
            "hero_cafe_noise_3200ms",
            "hero_cafe_mix_snr10db",
            "hero_cafe_mix_snr5db",
            "hero_en_cafe_clean_3200ms",
            # Scene 1: Sarcasm (4)
            "sarcasm_zh_sincere",
            "sarcasm_zh_ironic",
            "sarcasm_en_sincere",
            "sarcasm_en_ironic",
            # Scene 2: Same-text 4 emotions (4)
            "emo_same_text_neutral",
            "emo_same_text_happy",
            "emo_same_text_sad",
            "emo_same_text_angry",
            # Scene 3: Stereo full-duplex (3)
            "duplex_backchannel_hold_stereo",
            "duplex_bargein_yield_stereo",
            "duplex_echo_self_interrupt_stereo",
            # Scene 4: Dense sibilants (2)
            "broadcast_sibilant_zh",
            "broadcast_sibilant_en",
            # Scene 5: Urgent E-Stop (2)
            "estop_urgent_zh",
            "estop_urgent_en",
            # Scene 6: 120 BPM & AV-Sync (3)
            "music_120bpm_beat_real",
            "av_sync_0ms",
            "av_sync_plus120ms_desync",
        }
        self.assertTrue(expected_new_ids.issubset(by_id.keys()))

        for fname in REUSED_REAL_MASTERS:
            mid = f"master_{Path(fname).stem}"
            self.assertIn(mid, by_id)
            self.assertEqual(by_id[mid]["provenance_tier"], "real_public_archive")

        for c in clips:
            for field in REQUIRED_FIELDS:
                self.assertIn(field, c, msg=f"{c.get('id')} missing {field}")

    def test_honest_provenance_no_tts_masquerading_as_real(self) -> None:
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        by_id = {c["id"]: c for c in manifest["clips"]}
        # TTS-generated scenes must be explicitly labeled controlled_tts_demo
        for cid in (
            "hero_zh_cafe_clean_3200ms",
            "hero_en_cafe_clean_3200ms",
            "sarcasm_zh_sincere",
            "sarcasm_zh_ironic",
            "sarcasm_en_sincere",
            "sarcasm_en_ironic",
            "emo_same_text_neutral",
            "emo_same_text_happy",
            "emo_same_text_sad",
            "emo_same_text_angry",
            "duplex_backchannel_hold_stereo",
            "duplex_bargein_yield_stereo",
            "duplex_echo_self_interrupt_stereo",
            "broadcast_sibilant_zh",
            "broadcast_sibilant_en",
            "estop_urgent_zh",
            "estop_urgent_en",
        ):
            self.assertEqual(by_id[cid]["provenance_tier"], "controlled_tts_demo")
        # Pure DSP derivatives of CC0/PD masters must be real_derived_dsp
        for cid in (
            "hero_cafe_noise_3200ms",
            "music_120bpm_beat_real",
            "av_sync_0ms",
            "av_sync_plus120ms_desync",
        ):
            self.assertEqual(by_id[cid]["provenance_tier"], "real_derived_dsp")

    def test_physical_probes_numbers(self) -> None:
        report = audit_audio_pack_v2(MANIFEST_V2_PATH, ROOT)
        p = report["probes"]
        # Hero linear SNR precision
        self.assertGreater(p["hero_cafe_snr"]["corr_res5_noise"], 0.99)
        self.assertAlmostEqual(p["hero_cafe_snr"]["measured_snr5_db"], 5.0, delta=0.5)
        self.assertAlmostEqual(p["hero_cafe_snr"]["measured_snr10_db"], 10.0, delta=0.5)
        # Sarcasm separation
        self.assertGreaterEqual(p["sarcasm_zh"]["dur_ratio"], 1.5)
        self.assertGreaterEqual(p["sarcasm_zh"]["f0_gap_hz"], 60.0)
        self.assertGreaterEqual(p["sarcasm_en"]["dur_ratio"], 1.5)
        self.assertGreaterEqual(p["sarcasm_en"]["f0_gap_hz"], 60.0)
        # 4-emotion strict monotonic order
        emo = p["emo_same_text"]
        self.assertTrue(
            emo["sad"]["duration_s"]
            > emo["neutral"]["duration_s"]
            > emo["happy"]["duration_s"]
            > emo["angry"]["duration_s"]
        )
        self.assertTrue(
            emo["sad"]["f0_median_hz"]
            < emo["neutral"]["f0_median_hz"]
            < emo["happy"]["f0_median_hz"]
            < emo["angry"]["f0_median_hz"]
        )
        self.assertTrue(
            emo["sad"]["f0_iqr_hz"]
            < emo["neutral"]["f0_iqr_hz"]
            < emo["happy"]["f0_iqr_hz"]
            < emo["angry"]["f0_iqr_hz"]
        )
        # Duplex barge-in <= 200 ms & echo positive lag
        self.assertLessEqual(p["duplex_stereo"]["bargein_yield_stop_ms"], 200.0)
        self.assertGreaterEqual(p["duplex_stereo"]["echo_measured_lag_ms"], 30.0)
        self.assertLessEqual(p["duplex_stereo"]["echo_measured_lag_ms"], 70.0)
        # Sibilant HF energy
        self.assertGreaterEqual(p["broadcast_sibilant_hf_4_8khz"]["broadcast_sibilant_zh"], 0.15)
        self.assertGreaterEqual(p["broadcast_sibilant_hf_4_8khz"]["broadcast_sibilant_en"], 0.15)
        # Rhythm 120 BPM & AV-Sync +120 ms
        self.assertAlmostEqual(p["rhythm_120bpm"]["measured_bpm"], 120.0, delta=0.5)
        self.assertAlmostEqual(p["av_sync_desync"]["lag_ms"], 120.0, delta=0.5)

    def test_license_gate_rejects_nc_and_gpl(self) -> None:
        self.assertIsNone(validate_license_string("Public Domain"))
        self.assertIsNone(validate_license_string("CC0 1.0 Universal"))
        self.assertIsNone(validate_license_string("MIT (demo); background: Public Domain"))
        self.assertIsNotNone(validate_license_string("CC BY-NC-SA 4.0"))
        self.assertIsNotNone(validate_license_string("GPLv3"))
        self.assertIsNotNone(validate_license_string("LGPL-2.1"))
        self.assertIsNotNone(validate_license_string("All Rights Reserved"))

    def test_gate_catches_tampered_shared_gain_and_clipping(self) -> None:
        """Adversarial check: audit_audio_pack_v2 must reject broken shared gain or clipped WAV."""
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tmp_manifest = Path(td) / "MANIFEST_V2.json"
            # Case 1: break shared export_gain inside sarcasm_zh
            bad1 = json.loads(json.dumps(manifest))
            for c in bad1["clips"]:
                if c["id"] == "sarcasm_zh_ironic":
                    c["export_gain"] = round(c["export_gain"] + 0.15, 6)
            tmp_manifest.write_text(json.dumps(bad1), encoding="utf-8")
            rep1 = audit_audio_pack_v2(tmp_manifest, ROOT)
            self.assertFalse(rep1["passed"])
            self.assertTrue(any("inconsistent shared export_gain" in e for e in rep1["errors"]))

            # Case 2: write a clipped WAV with non-zero endpoints in a temp root mirror
            tmp_root = Path(td) / "repo"
            wav_rel = Path("assets/audio/v2/scenes/sarcasm_zh_sincere.wav")
            dst = tmp_root / wav_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            clipped = np.full(16000, 32767, dtype="<i2")
            with wave.open(str(dst), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(clipped.tobytes())
            raw = dst.read_bytes()
            mini_manifest = {
                "schema_version": "2.0",
                "clips": [
                    {
                        "id": "sarcasm_zh_sincere",
                        "path": wav_rel.as_posix(),
                        "provenance_tier": "controlled_tts_demo",
                        "source_url": "local://test",
                        "license": "MIT",
                        "sample_rate": 16000,
                        "channels": 1,
                        "duration_s": 1.0,
                        "rms_dbfs": 0.0,
                        "peak_linear": 0.99997,
                        "export_gain": 1.0,
                        "group_id": "test_clip",
                        "transcript": "test",
                        "sha256": sha256(raw).hexdigest(),
                    }
                ],
            }
            tmp_manifest.write_text(json.dumps(mini_manifest), encoding="utf-8")
            rep2 = audit_audio_pack_v2(tmp_manifest, tmp_root)
            self.assertFalse(rep2["passed"])
            self.assertTrue(any("clipping detected" in e for e in rep2["errors"]))
            self.assertTrue(any("non-zero endpoints" in e for e in rep2["errors"]))

    def test_legacy_real_voice_intact(self) -> None:
        """Backward compatibility: existing real_voice manifest and 14 reused masters remain untouched."""
        legacy_manifest = json.loads((ROOT / "assets/audio/real_voice/MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(len(legacy_manifest["clips"]), 9)
        for fname in REUSED_REAL_MASTERS:
            self.assertTrue((ROOT / "assets/audio/real_voice/downloaded" / fname).is_file())


if __name__ == "__main__":
    unittest.main()
