"""Unit tests for Audio Pack v2 assets, MANIFEST_V2.json, and non-circular acoustic audit gates."""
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
        self.assertEqual(report["controlled_tts_demo_count"], 0)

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

    def test_zero_controlled_tts_demo_and_authentic_provenance(self) -> None:
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        clips = manifest["clips"]
        by_id = {c["id"]: c for c in clips}

        # Zero macOS say / controlled_tts_demo clips across the entire manifest
        tts_clips = [c["id"] for c in clips if c["provenance_tier"] == "controlled_tts_demo"]
        self.assertEqual(tts_clips, [], msg=f"Found disallowed controlled_tts_demo clips: {tts_clips}")
        self.assertNotIn("controlled_tts_demo", manifest["counts"]["by_provenance_tier"])

        for c in clips:
            self.assertNotIn("local://", c["source_url"].lower())
            self.assertNotIn("macos-say", c["source_url"].lower())

        # Direct real public-archive recordings (15 new v2 clips)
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
        ):
            self.assertEqual(by_id[cid]["provenance_tier"], "real_public_archive")

        # Linear DSP mixtures & timing alignments derived strictly from authentic masters (8 clips)
        for cid in (
            "hero_cafe_noise_3200ms",
            "hero_cafe_mix_snr10db",
            "hero_cafe_mix_snr5db",
            "estop_urgent_zh",
            "estop_urgent_en",
            "music_120bpm_beat_real",
            "av_sync_0ms",
            "av_sync_plus120ms_desync",
        ):
            self.assertEqual(by_id[cid]["provenance_tier"], "real_derived_dsp")

    def test_physical_probes_numbers(self) -> None:
        report = audit_audio_pack_v2(MANIFEST_V2_PATH, ROOT)
        p = report["probes"]

        # Probe A: Hero linear SNR precision (exact 51200 frames)
        self.assertGreater(p["hero_cafe_snr"]["corr_res5_noise"], 0.99)
        self.assertGreater(p["hero_cafe_snr"]["corr_res10_noise"], 0.99)
        self.assertAlmostEqual(p["hero_cafe_snr"]["measured_snr5_db"], 5.0, delta=0.5)
        self.assertAlmostEqual(p["hero_cafe_snr"]["measured_snr10_db"], 10.0, delta=0.5)

        # Probe B: Authentic Sarcasm vs Sincere prosodic separation
        for lang in ("zh", "en"):
            sp = p[f"sarcasm_{lang}"]
            self.assertLess(sp["waveform_abs_corr"], 0.80)
            self.assertTrue(sp["f0_abs_diff_hz"] >= 10.0 or sp["iqr_abs_diff_hz"] >= 20.0)

        # Probe C: Authentic RAVDESS same-text 4-emotion arousal & F0 contrast
        emo = p["emo_same_text"]
        self.assertGreaterEqual(emo["summary"]["arousal_f0_gap_hz"], 15.0)
        self.assertGreaterEqual(emo["summary"]["f0_median_span_hz"], 20.0)
        self.assertLess(emo["summary"]["max_pair_abs_corr"], 0.85)
        self.assertGreater(emo["angry"]["f0_median_hz"], emo["neutral"]["f0_median_hz"])
        self.assertGreater(emo["angry"]["f0_iqr_hz"], emo["sad"]["f0_iqr_hz"])

        # Probe D: Authentic 2-channel independent stereo full-duplex (|r| <= 0.1)
        dup = p["duplex_stereo"]
        for cid in (
            "duplex_backchannel_hold_stereo",
            "duplex_bargein_yield_stereo",
            "duplex_echo_self_interrupt_stereo",
        ):
            self.assertLessEqual(dup[cid]["lr_abs_corr"], 0.10)
            self.assertGreater(dup[cid]["ch0_rms_dbfs"], -35.0)
            self.assertGreater(dup[cid]["ch1_rms_dbfs"], -35.0)
            self.assertGreaterEqual(dup[cid]["ch0_active_ratio"], 0.05)
            self.assertGreaterEqual(dup[cid]["ch1_active_ratio"], 0.05)

        # Probe E: Authentic studio sibilant 4-8 kHz broadband & fricative bursts
        sib = p["broadcast_sibilant_hf_4_8khz"]
        for cid in ("broadcast_sibilant_zh", "broadcast_sibilant_en"):
            self.assertGreaterEqual(sib[cid]["global_hf_4_8khz"], 0.003)
            self.assertGreaterEqual(sib[cid]["top5_fricative_hf_ratio"], 0.50)
            self.assertGreaterEqual(sib[cid]["fricative_frames_ge_25pct"], 5)

        # Probe F: Urgent E-Stop command over real bearing noise
        for cid in ("estop_urgent_zh", "estop_urgent_en"):
            self.assertGreaterEqual(p["estop_urgent"][cid]["bg_rms"], 0.03)
            self.assertGreaterEqual(p["estop_urgent"][cid]["cmd_over_bg_db"], 3.0)

        # Probe G: Rhythm 120 BPM & AV-Sync +120 ms
        self.assertAlmostEqual(p["rhythm_120bpm"]["measured_bpm"], 120.0, delta=0.5)
        self.assertAlmostEqual(p["av_sync_desync"]["lag_ms"], 120.0, delta=0.5)

    def test_license_gate_accepts_open_research_and_rejects_proprietary(self) -> None:
        self.assertIsNone(validate_license_string("Public Domain"))
        self.assertIsNone(validate_license_string("CC0 1.0 Universal"))
        self.assertIsNone(validate_license_string("Apache-2.0 (AISHELL-3); background: Public Domain"))
        self.assertIsNone(validate_license_string("CC BY 4.0 (LibriSpeech)"))
        self.assertIsNone(validate_license_string("CC BY-NC-SA 4.0 (RAVDESS)"))
        self.assertIsNone(validate_license_string("CC-BY-NC 4.0 (Meta Expresso)"))
        self.assertIsNone(validate_license_string("MIT (MUStARD)"))
        self.assertIsNone(validate_license_string("Public Academic Research Dataset (CWRU)"))
        self.assertIsNotNone(validate_license_string("All Rights Reserved"))
        self.assertIsNotNone(validate_license_string("Proprietary"))
        self.assertIsNotNone(validate_license_string(""))

    def test_gate_catches_tampered_shared_gain_clipping_and_disallowed_tts(self) -> None:
        """Adversarial check: audit_audio_pack_v2 must reject broken shared gain, clipping, or TTS tier."""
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

            # Case 2: clipped WAV with non-zero endpoints + disallowed controlled_tts_demo tier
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
                        "source_url": "local://macos-say/test",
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
            self.assertTrue(any("disallowed provenance_tier" in e for e in rep2["errors"]))
            self.assertTrue(any("disallowed local/TTS source_url" in e for e in rep2["errors"]))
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
