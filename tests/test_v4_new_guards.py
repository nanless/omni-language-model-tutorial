#!/usr/bin/env python3
"""Independent non-circular unit tests for v4.0 Guards N-07 and N-08.

Covers:
  - Guard N-07 (scripts/audit_audio_provenance.py): P-01..P-04 pass & strict fail cases
  - Guard N-08 (scripts/audit_zero_pubd.py + schema/glossary_dependency_dag.json):
    production DAG integrity (220+ terms, acyclicity, monotonic Audit-A Ch00..63),
    cycle/inversion detection, valid ordered chapters PASS, and bare Ch06 RVQ in Ch02 FAIL.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_audio_provenance as n07  # noqa: E402
import audit_zero_pubd as n08  # noqa: E402

PYTHON = sys.executable


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        ch = 1
        pcm = np.clip(np.round(arr * 32767.0), -32767, 32767).astype("<i2")
    else:
        ch = arr.shape[1]
        pcm = np.clip(np.round(arr * 32767.0), -32767, 32767).astype("<i2").reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _write_opus_ogg(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    """Encode a real Ogg/Opus clip via ffmpeg from PCM16 WAV for non-circular P-03 testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = path.with_suffix(".tmp.wav")
    _write_pcm16_wav(wav_tmp, samples, sr=sr)
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(wav_tmp),
                "-c:a",
                "libopus",
                "-b:a",
                "32k",
                str(path),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg libopus encode failed: {proc.stderr.decode('utf-8', errors='replace')}")
    finally:
        if wav_tmp.exists():
            wav_tmp.unlink()


class TestGuardN07AudioProvenance(unittest.TestCase):
    """Tests for Guard N-07: scripts/audit_audio_provenance.py."""

    def test_legitimate_real_audio_passes_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            sr = 16000
            n = int(0.8 * sr)
            t = np.arange(n) / sr

            # Two distinct, non-zero real-like signals in the same group (not copy passthrough)
            ref_sig = 0.25 * np.sin(2 * np.pi * 210 * t) + 0.08 * rng.standard_normal(n)
            out_sig = 0.20 * np.sin(2 * np.pi * 330 * t + 0.7) + 0.10 * rng.standard_normal(n)
            # Independent stereo duplex channels (low L/R correlation)
            left_ch = 0.22 * np.sin(2 * np.pi * 190 * t) + 0.09 * rng.standard_normal(n)
            right_ch = 0.21 * np.sin(2 * np.pi * 410 * t) + 0.09 * rng.standard_normal(n)
            stereo = np.stack([left_ch, right_ch], axis=1)

            _write_pcm16_wav(root / "assets/audio/v4_real/ref.wav", ref_sig, sr)
            _write_pcm16_wav(root / "assets/audio/v4_real/out.wav", out_sig, sr)
            _write_pcm16_wav(root / "assets/audio/v4_real/duplex.wav", stereo, sr)

            manifest = {
                "schema_version": "4.0",
                "clips": [
                    {
                        "id": "aud_ref_01",
                        "group_id": "grp_codec_01",
                        "role_in_group": "reference_clean",
                        "path": "assets/audio/v4_real/ref.wav",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                        "license": "CC-BY-4.0",
                        "provenance_verified_date": "2026-12-20",
                        "export_gain": 1.0,
                        "channels": 1,
                        "duration_s": 0.8,
                    },
                    {
                        "id": "aud_out_01",
                        "group_id": "grp_codec_01",
                        "role_in_group": "model_output_a",
                        "path": "assets/audio/v4_real/out.wav",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://kyutai.org/mimi-demo/sample01.wav",
                        "license": "CC-BY-4.0",
                        "provenance_verified_date": "2026-12-20",
                        "export_gain": 1.0,
                        "channels": 1,
                        "duration_s": 0.8,
                    },
                    {
                        "id": "aud_duplex_01",
                        "group_id": "grp_duplex_01",
                        "role_in_group": "stereo_duplex",
                        "path": "assets/audio/v4_real/duplex.wav",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://huggingface.co/datasets/kyutai/interactivity-alignment-samples",
                        "license": "CC-BY-4.0",
                        "provenance_verified_date": "2026-12-20",
                        "export_gain": 1.0,
                        "channels": 2,
                        "duration_s": 0.8,
                    },
                ],
            }
            mpath = root / "assets/audio/v4_real/MANIFEST_V4_REAL.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            # Honest chapter referencing real human recording
            ch = root / "chapters/01_intro.md"
            ch.parent.mkdir(parents=True, exist_ok=True)
            ch.write_text("真实真人录音参考 `assets/audio/v4_real/ref.wav` 表现清晰。\n", encoding="utf-8")

            proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/audit_audio_provenance.py"), "--root", str(root), "--strict", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["summary"]["p0_fabrication_red_cards"], 0)
            self.assertTrue(payload["summary"]["passed_strict"])

    def test_rejects_macos_say_and_forbidden_manifest_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(8000) / 16000.0
            sig = 0.25 * np.sin(2 * np.pi * 240 * t)
            _write_pcm16_wav(root / "assets/audio/v2/fake_tts.wav", sig)
            _write_pcm16_wav(root / "assets/audio/v2/fake_copy.wav", sig * 0.5)

            manifest = {
                "clips": [
                    {
                        "id": "fake_say_01",
                        "path": "assets/audio/v2/fake_tts.wav",
                        "provenance_tier": "controlled_tts_demo",
                        "source_url": "local://macos-say/deterministic-tts-demo",
                        "license": "MIT",
                        "provenance_verified_date": "2027-01-15",
                    },
                    {
                        "id": "fake_copy_02",
                        "path": "assets/audio/v2/fake_copy.wav",
                        "source_type": "copy_passthrough",
                        "upstream_url": "https://example.org/demo.wav",
                        "license": "CC-BY-4.0",
                    },
                ]
            }
            mpath = root / "assets/audio/v2/MANIFEST_V2.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            # Strict mode must fail
            strict_proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/audit_audio_provenance.py"), "--root", str(root), "--strict", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(strict_proc.returncode, 1)
            data = json.loads(strict_proc.stdout)
            rules = {f["rule"] for f in data["findings"]}
            self.assertIn("forbidden_source_label", rules)
            self.assertIn("non_public_upstream_url", rules)
            self.assertIn("cutoff_date_exceeded", rules)

            # Audit-only mode must return 0 while still reporting red cards
            audit_proc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "scripts/audit_audio_provenance.py"), "--root", str(root), "--audit-only", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(audit_proc.returncode, 0)
            audit_data = json.loads(audit_proc.stdout)
            self.assertGreaterEqual(audit_data["summary"]["p0_fabrication_red_cards"], 3)

    def test_rejects_ast_fabrication_patterns_and_js_synth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. clean_speech.copy() passthrough
            gen_p = root / "codes/chapters/ch15/examples/generate_ch15_audio.py"
            gen_p.parent.mkdir(parents=True, exist_ok=True)
            gen_p.write_text(
                "# No enhancement model was run\n"
                "def build(clean_speech):\n"
                "    y_out = clean_speech.copy()\n"
                "    return y_out\n",
                encoding="utf-8",
            )

            # 2. Hardcoded scalar 0.22 * benign faking neural intervention
            toy17 = root / "codes/toys/toy17_fake_steer.py"
            toy17.parent.mkdir(parents=True, exist_ok=True)
            toy17.write_text(
                "def demo(benign, siren):\n"
                "    naive_muted = 0.22 * benign + 0.14 * siren\n"
                "    return naive_muted\n",
                encoding="utf-8",
            )

            # 3. 3.4 kHz brickwall LPF faking RVQ watermark washing
            toy12 = root / "codes/toys/toy12_fake_rvq.py"
            toy12.write_text(
                "import numpy as np\n"
                "def rvq_wash(x, sr=16000):\n"
                "    mask = np.fft.rfftfreq(len(x), 1.0 / sr) <= 3400.0\n"
                "    return np.fft.irfft(np.fft.rfft(x) * mask, n=len(x))\n",
                encoding="utf-8",
            )

            # 4. Browser HTML lab using JS harmonic voice synthesizer + autoplay
            lab = root / "assets/readme/lab/lab01_fake.html"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(
                "<html><body><audio controls autoplay></audio>\n"
                "<script>// Multi-harmonic voiced excitation filtered by 3 vocal-tract formants\n"
                "function synthesizeVocoderAudio() { return 0; }</script></body></html>\n",
                encoding="utf-8",
            )

            report = n07.run_audit(root)
            rules = {f["rule"] for f in report["findings"]}
            self.assertIn("ast_copy_passthrough_comment", rules)
            self.assertIn("ast_clean_speech_copy_passthrough", rules)
            self.assertIn("ast_scalar_fake_neural_intervention", rules)
            self.assertIn("ast_brickwall_lpf_fake_rvq", rules)
            self.assertIn("js_harmonic_voice_synth", rules)
            self.assertIn("html_audio_autoplay", rules)
            self.assertFalse(report["summary"]["passed_strict"])

    def test_rejects_html_disguised_wav_silent_short_fake_stereo_and_copy_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 16000
            t = np.arange(int(0.6 * sr)) / sr
            sig = 0.3 * np.sin(2 * np.pi * 260 * t)

            # 1. HTML 404 masquerading as WAV
            html_wav = root / "assets/audio/v4_real/html404.wav"
            html_wav.parent.mkdir(parents=True, exist_ok=True)
            html_wav.write_bytes(b"<!DOCTYPE html><html><body><h1>404 Not Found</h1>" + b" " * 120 + b"</body></html>")

            # 2. All-zero silent WAV
            _write_pcm16_wav(root / "assets/audio/v4_real/silent.wav", np.zeros(int(0.6 * sr)), sr)

            # 3. Too-short WAV (0.1s <= 0.3s)
            _write_pcm16_wav(root / "assets/audio/v4_real/short.wav", sig[: int(0.1 * sr)], sr)

            # 4. Fake mono-duplicated stereo duplex (L == R, |r| = 1.0)
            _write_pcm16_wav(root / "assets/audio/v4_real/fake_duplex.wav", np.stack([sig, sig], axis=1), sr)

            # 5. Pairwise copy-passthrough WAVs in the same group
            _write_pcm16_wav(root / "assets/audio/v4_real/grp_ref.wav", sig, sr)
            _write_pcm16_wav(root / "assets/audio/v4_real/grp_clone.wav", sig.copy(), sr)

            manifest = {
                "clips": [
                    {
                        "id": "c_html",
                        "path": "assets/audio/v4_real/html404.wav",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://example.org/a.wav",
                    },
                    {
                        "id": "c_silent",
                        "path": "assets/audio/v4_real/silent.wav",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://example.org/b.wav",
                    },
                    {
                        "id": "c_short",
                        "path": "assets/audio/v4_real/short.wav",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://example.org/c.wav",
                    },
                    {
                        "id": "c_fake_duplex",
                        "role_in_group": "stereo_duplex",
                        "path": "assets/audio/v4_real/fake_duplex.wav",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://kyutai.org/demo/d.wav",
                        "channels": 2,
                    },
                    {
                        "id": "c_ref",
                        "group_id": "grp_copy",
                        "role_in_group": "reference_clean",
                        "path": "assets/audio/v4_real/grp_ref.wav",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://example.org/ref.wav",
                        "export_gain": 1.0,
                    },
                    {
                        "id": "c_out",
                        "group_id": "grp_copy",
                        "role_in_group": "model_output_a",
                        "path": "assets/audio/v4_real/grp_clone.wav",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://example.org/out.wav",
                        "export_gain": 1.0,
                    },
                ]
            }
            (root / "assets/audio/v4_real/MANIFEST_V4_REAL.json").write_text(json.dumps(manifest), encoding="utf-8")

            report = n07.run_audit(root)
            rules = {f["rule"] for f in report["findings"]}
            self.assertIn("invalid_audio_magic", rules)
            self.assertIn("all_zero_or_silent_audio", rules)
            self.assertIn("duration_too_short", rules)
            self.assertIn("duplex_fake_mono_duplicated_stereo", rules)
            self.assertIn("waveform_copy_passthrough", rules)

    def test_prose_honesty_catches_mislabeled_synthetic_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(8000) / 16000.0
            _write_pcm16_wav(root / "assets/audio/v2/demo_probe.wav", 0.25 * np.sin(2 * np.pi * 220 * t))
            manifest = {
                "clips": [
                    {
                        "id": "probe_01",
                        "path": "assets/audio/v2/demo_probe.wav",
                        "source_type": "classical_dsp_on_real_speech",
                        "upstream_url": "https://example.org/probe.wav",
                    }
                ]
            }
            mpath = root / "assets/audio/v2/MANIFEST_V2.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            ch = root / "chapters/02_test.md"
            ch.parent.mkdir(parents=True, exist_ok=True)
            ch.write_text("下方示例 `demo_probe.wav` 是真实真人录音效果展示。\n", encoding="utf-8")

            rep_bad = n07.run_audit(root)
            self.assertIn("prose_mislabeled_synthetic_as_human", {f["rule"] for f in rep_bad["findings"]})

            # Adding explicit probe qualifier resolves P-04
            ch.write_text("下方示例 `demo_probe.wav` 是基于真实真人录音的受控合成探针对照。\n", encoding="utf-8")
            rep_ok = n07.run_audit(root)
            self.assertNotIn("prose_mislabeled_synthetic_as_human", {f["rule"] for f in rep_ok["findings"]})

    def test_v4_allowlist_rejects_unlisted_source_type_and_unverified_duplex_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            sr = 16000
            n = int(0.8 * sr)
            t = np.arange(n) / sr
            sig = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(n)
            stereo = np.stack(
                [
                    0.22 * np.sin(2 * np.pi * 180 * t) + 0.08 * rng.standard_normal(n),
                    0.22 * np.sin(2 * np.pi * 430 * t) + 0.08 * rng.standard_normal(n),
                ],
                axis=1,
            )
            _write_pcm16_wav(root / "assets/audio/v4_real/unlisted.wav", sig, sr)
            _write_pcm16_wav(root / "assets/audio/v4_real/missing_type.wav", sig, sr)
            _write_pcm16_wav(root / "assets/audio/v4_real/unverified_duplex.wav", stereo, sr)

            manifest = {
                "schema_version": "4.0",
                "clips": [
                    {
                        "id": "bad_unlisted_01",
                        "path": "assets/audio/v4_real/unlisted.wav",
                        "source_type": "homebrew_custom_pipeline",
                        "upstream_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                        "license": "CC-BY-4.0",
                    },
                    {
                        "id": "bad_missing_type_02",
                        "path": "assets/audio/v4_real/missing_type.wav",
                        "upstream_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                        "license": "CC-BY-4.0",
                    },
                    {
                        "id": "bad_duplex_url_03",
                        "role_in_group": "stereo_duplex",
                        "path": "assets/audio/v4_real/unverified_duplex.wav",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://archive.org/download/random_unverified_clip.wav",
                        "license": "CC-BY-4.0",
                        "channels": 2,
                    },
                ],
            }
            mpath = root / "assets/audio/v4_real/MANIFEST_V4_REAL.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            report = n07.run_audit(root)
            by_target = {f["target"]: f["rule"] for f in report["findings"]}
            self.assertEqual(
                by_target.get("assets/audio/v4_real/MANIFEST_V4_REAL.json::bad_unlisted_01"),
                "source_type_not_in_allowlist",
            )
            self.assertEqual(
                by_target.get("assets/audio/v4_real/MANIFEST_V4_REAL.json::bad_missing_type_02"),
                "source_type_not_in_allowlist",
            )
            self.assertEqual(
                by_target.get("assets/audio/v4_real/MANIFEST_V4_REAL.json::bad_duplex_url_03"),
                "duplex_source_not_in_allowlist",
            )
            self.assertFalse(report["summary"]["passed_strict"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for real Opus decoding test")
    def test_ogg_opus_real_ffmpeg_decode_catches_silent_fake_stereo_and_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(123)
            sr = 16000
            n = int(0.8 * sr)
            t = np.arange(n) / sr
            sig = 0.28 * np.sin(2 * np.pi * 250 * t) + 0.06 * rng.standard_normal(n)
            stereo_dup = np.stack([sig, sig], axis=1)
            stereo_real = np.stack(
                [
                    0.24 * np.sin(2 * np.pi * 190 * t) + 0.07 * rng.standard_normal(n),
                    0.23 * np.sin(2 * np.pi * 410 * t) + 0.07 * rng.standard_normal(n),
                ],
                axis=1,
            )

            _write_opus_ogg(root / "assets/audio/v4_real/silent.ogg", np.zeros(n), sr)
            _write_opus_ogg(root / "assets/audio/v4_real/fake_duplex.ogg", stereo_dup, sr)
            _write_opus_ogg(root / "assets/audio/v4_real/copy_ref.ogg", sig, sr)
            _write_opus_ogg(root / "assets/audio/v4_real/copy_out.ogg", sig.copy(), sr)
            _write_opus_ogg(root / "assets/audio/v4_real/valid_duplex.ogg", stereo_real, sr)

            manifest = {
                "schema_version": "4.0",
                "clips": [
                    {
                        "id": "ogg_silent",
                        "path": "assets/audio/v4_real/silent.ogg",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                        "channels": 1,
                    },
                    {
                        "id": "ogg_fake_duplex",
                        "role_in_group": "stereo_duplex",
                        "path": "assets/audio/v4_real/fake_duplex.ogg",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://kyutai.org/moshi-demo/fake.ogg",
                        "channels": 2,
                    },
                    {
                        "id": "ogg_copy_ref",
                        "group_id": "grp_ogg_copy",
                        "role_in_group": "reference_clean",
                        "path": "assets/audio/v4_real/copy_ref.ogg",
                        "source_type": "public_dataset_raw",
                        "upstream_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                        "export_gain": 1.0,
                        "channels": 1,
                    },
                    {
                        "id": "ogg_copy_out",
                        "group_id": "grp_ogg_copy",
                        "role_in_group": "model_output_a",
                        "path": "assets/audio/v4_real/copy_out.ogg",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://kyutai.org/mimi-demo/out.ogg",
                        "export_gain": 1.0,
                        "channels": 1,
                    },
                    {
                        "id": "ogg_valid_duplex",
                        "role_in_group": "stereo_duplex",
                        "path": "assets/audio/v4_real/valid_duplex.ogg",
                        "source_type": "official_model_demo",
                        "upstream_url": "https://huggingface.co/datasets/kyutai/interactivity-alignment-samples",
                        "channels": 2,
                    },
                ],
            }
            mpath = root / "assets/audio/v4_real/MANIFEST_V4_REAL.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            report = n07.run_audit(root)
            rules = {f["rule"] for f in report["findings"]}
            targets = {f["target"] for f in report["findings"]}
            self.assertIn("all_zero_or_silent_audio", rules)
            self.assertIn("duplex_fake_mono_duplicated_stereo", rules)
            self.assertIn("waveform_copy_passthrough", rules)
            self.assertNotIn("assets/audio/v4_real/valid_duplex.ogg", targets)

    def test_prose_honesty_paragraph_level_and_no_contrast_exemption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(8000) / 16000.0
            _write_pcm16_wav(root / "assets/audio/v2/demo_probe.wav", 0.25 * np.sin(2 * np.pi * 220 * t))
            manifest = {
                "clips": [
                    {
                        "id": "probe_01",
                        "path": "assets/audio/v2/demo_probe.wav",
                        "source_type": "classical_dsp_on_real_speech",
                        "upstream_url": "https://example.org/probe.wav",
                    }
                ]
            }
            mpath = root / "assets/audio/v2/MANIFEST_V2.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            # Multi-line paragraph claiming authentic human recording with "对照/对比" must NOT be exempted
            ch = root / "chapters/02_test.md"
            ch.parent.mkdir(parents=True, exist_ok=True)
            ch.write_text(
                "下方示例音频 `demo_probe.wav` 用于听力对比，\n"
                "该片段为真实真人录音对照样本。\n",
                encoding="utf-8",
            )
            rep = n07.run_audit(root)
            self.assertIn("prose_mislabeled_synthetic_as_human", {f["rule"] for f in rep["findings"]})


class TestGuardN08ZeroPubd(unittest.TestCase):
    """Tests for Guard N-08: schema/glossary_dependency_dag.json & scripts/audit_zero_pubd.py."""

    def test_production_dag_is_valid_acyclic_and_complete(self) -> None:
        dag_path = REPO_ROOT / "schema/glossary_dependency_dag.json"
        ssot_path = REPO_ROOT / "schema/glossary_ssot.json"
        self.assertTrue(dag_path.is_file())

        dag = json.loads(dag_path.read_text(encoding="utf-8"))
        ssot = json.loads(ssot_path.read_text(encoding="utf-8"))

        # Must exceed 220+ terms and inherit all 151 glossary_ssot terms
        self.assertGreaterEqual(len(dag["terms"]), 220)
        inherited = {t["source_ssot_id"] for t in dag["terms"] if t.get("source_ssot_id")}
        expected_ssot = {t["id"] for t in ssot["terms"]}
        self.assertEqual(inherited, expected_ssot)

        # Must include all key v4.0 terms explicitly mandated
        all_tokens = set()
        for t in dag["terms"]:
            all_tokens.add(t["zh"])
            all_tokens.add(t["en"])
            all_tokens.update(t["aliases"])
        joined_lower = " ".join(all_tokens).lower()
        for must_have in (
            "rvq", "fsq", "bsq", "simvq", "mimi", "tmrope", "gated deltanet", "tdt",
            "pruned rnn-t", "ilme", "audiosae", "batchtopk", "latentlens", "sarsteer",
            "grpo", "dapo", "gspo", "cispo", "cf-gate", "mgrd", "pbfdaf", "aec3",
            "wsola", "neteq", "inner monologue", "pinned kv", "vllm-omni", "audioseal",
            "partialspoof", "aasist4", "meanflow", "bs-roformer",
        ):
            self.assertIn(must_have, joined_lower, msg=f"Missing required term '{must_have}' in DAG.")

        # Verify zero banned Chinese words
        raw_blob = dag_path.read_text(encoding="utf-8")
        for banned in ("词元", "分词器", "屋顶线", "预填充", "奖励黑客", "批大小", "反义采样", "曝光偏差"):
            self.assertNotIn(banned, raw_blob, msg=f"Banned Chinese word '{banned}' found in DAG.")

        # Validate DAG via function and CLI
        res = n08.validate_dag(dag)
        self.assertTrue(res["valid"], msg=res["errors"])
        self.assertEqual(res["topological_order_len"], res["term_count"])

        proc = subprocess.run(
            [PYTHON, str(REPO_ROOT / "scripts/audit_zero_pubd.py"), "--check-dag", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        cli_data = json.loads(proc.stdout)
        self.assertTrue(cli_data["dag_check"]["valid"])

    def test_detects_dag_cycle_and_inverted_chapter_dependency(self) -> None:
        cyclic_dag = {
            "terms": [
                {"term_id": "A", "zh": "甲术语", "en": "TermA", "aliases": [], "defined_in_v4_chapter": 2, "prerequisites": ["C"]},
                {"term_id": "B", "zh": "乙术语", "en": "TermB", "aliases": [], "defined_in_v4_chapter": 2, "prerequisites": ["A"]},
                {"term_id": "C", "zh": "丙术语", "en": "TermC", "aliases": [], "defined_in_v4_chapter": 2, "prerequisites": ["B"]},
            ]
        }
        res_cycle = n08.validate_dag(cyclic_dag)
        self.assertFalse(res_cycle["valid"])
        self.assertIn("cycle_detected", {e["rule"] for e in res_cycle["errors"]})

        inverted_dag = {
            "terms": [
                {"term_id": "EARLY", "zh": "前置术语", "en": "EarlyTerm", "aliases": [], "defined_in_v4_chapter": 3, "prerequisites": ["LATE"]},
                {"term_id": "LATE", "zh": "后置术语", "en": "LateTerm", "aliases": [], "defined_in_v4_chapter": 10, "prerequisites": []},
            ]
        }
        res_inv = n08.validate_dag(inverted_dag)
        self.assertFalse(res_inv["valid"])
        self.assertIn("inverted_chapter_dependency", {e["rule"] for e in res_inv["errors"]})

    def test_valid_ordered_chapters_pass_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = Path(tmp) / "chapters"
            ch_dir.mkdir()
            (ch_dir / "02_dsp.md").write_text(
                "# 第二章 数字音频与短时傅里叶变换\n\n"
                "本章推导脉冲编码调制（PCM）与短时傅里叶变换（STFT）及 COLA 条件。\n"
                "> Skip-to-Delta：读者若已熟悉 RVQ（详见第 6 章）与 TMRoPE（详见第 18 章），可直接速览本节。\n\n"
                "<!-- 多行 HTML 注释中的 GRPO 与 AudioSeal 必须跳过\n"
                "RVQ TMRoPE PartialSpoof -->\n\n"
                "关于残差向量量化（RVQ）的完整推导，详见第 6 章。\n"
                "```python\n"
                "# Code block mentioning RVQ and GRPO must be ignored\n"
                "x = 'RVQ GRPO TMRoPE'\n"
                "```\n\n"
                "## 参考文献\n"
                "- AudioSeal & PartialSpoof bibliography entry.\n",
                encoding="utf-8",
            )
            (ch_dir / "06_codec.md").write_text(
                "# 第六章 离散音频量化与神经编解码器\n\n"
                "本章系统推导 VQ-VAE、STE、RVQ、FSQ、BSQ 与 SimVQ。\n",
                encoding="utf-8",
            )
            (ch_dir / "18_backbone.md").write_text(
                "# 第十八章 全模态主干机制\n\n"
                "在第六章 RVQ 的基础上，本章展开 TMRoPE 与 Delay Pattern。\n",
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts/audit_zero_pubd.py"),
                    "--check-dag",
                    "--scan-chapters",
                    str(ch_dir),
                    "--strict",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["chapter_scan"]["unique_pubd_violations"], 0)

    def test_catches_bare_ch06_rvq_and_ch18_tmrope_in_ch02(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = Path(tmp) / "chapters"
            ch_dir.mkdir()
            (ch_dir / "02_dsp.md").write_text(
                "# 第二章 声学物理与时频分析\n\n"
                "我们直接将梅尔谱送入多层 RVQ 量化器，并叠加三维 TMRoPE 位置编码。\n",
                encoding="utf-8",
            )

            strict_proc = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts/audit_zero_pubd.py"),
                    "--check-dag",
                    "--scan-chapters",
                    str(ch_dir),
                    "--strict",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(strict_proc.returncode, 1)
            data = json.loads(strict_proc.stdout)
            violated_ids = {v["term_id"] for v in data["chapter_scan"]["violations"]}
            self.assertIn("T038", violated_ids)  # RVQ (Ch06)
            self.assertIn("T054", violated_ids)  # TMRoPE (Ch18)

            # Audit-only mode reports the same violations but exits 0
            audit_proc = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts/audit_zero_pubd.py"),
                    "--check-dag",
                    "--scan-chapters",
                    str(ch_dir),
                    "--audit-only",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(audit_proc.returncode, 0)
            audit_data = json.loads(audit_proc.stdout)
            self.assertGreaterEqual(audit_data["chapter_scan"]["unique_pubd_violations"], 2)

    def test_t235_no_sparc_false_positive_in_ch02(self) -> None:
        dag = json.loads((REPO_ROOT / "schema/glossary_dependency_dag.json").read_text(encoding="utf-8"))
        t235 = next(t for t in dag["terms"] if t["term_id"] == "T235")
        self.assertNotIn("SPARC", t235["aliases"])

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = Path(tmp) / "chapters"
            ch_dir.mkdir()
            (ch_dir / "02_dsp.md").write_text(
                "# 第二章 声学物理与时频分析\n\n"
                "声道发音特征 SPARC 模型可用于分析共振峰轨迹。\n",
                encoding="utf-8",
            )
            res = n08.scan_chapters_directory(ch_dir, dag)
            self.assertEqual(res["unique_pubd_violations"], 0, msg=res["violations"])

            # PCEN / BPFO in Ch02 must still be caught as T235 (Ch63)
            (ch_dir / "02_dsp.md").write_text(
                "# 第二章 声学物理与时频分析\n\n"
                "直接计算轴承外圈故障频率 BPFO 与 PCEN 特征。\n",
                encoding="utf-8",
            )
            res_hit = n08.scan_chapters_directory(ch_dir, dag)
            self.assertIn("T235", {v["term_id"] for v in res_hit["violations"]})

    def test_short_terms_case_sensitive_word_boundary_matching(self) -> None:
        dag = json.loads((REPO_ROOT / "schema/glossary_dependency_dag.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = Path(tmp) / "chapters"
            ch_dir.mkdir()
            # Lowercase & substring traps must NOT trigger <3-char terms
            (ch_dir / "01_intro.md").write_text(
                "# 第一章 全景导论\n\n"
                "lowercase kl cf sd bc oa plus pickle SSD broad backlink should not match.\n",
                encoding="utf-8",
            )
            res_clean = n08.scan_chapters_directory(ch_dir, dag)
            self.assertEqual(res_clean["unique_pubd_violations"], 0, msg=res_clean["violations"])

            # Exact case-sensitive standalone <3-char terms in Ch01 must ALL be caught
            (ch_dir / "01_intro.md").write_text(
                "# 第一章 全景导论\n\n"
                "本章裸用 KL 散度、CF 峰值比、OA 叠加、SD 日志与 BC 反馈。\n",
                encoding="utf-8",
            )
            res_hit = n08.scan_chapters_directory(ch_dir, dag)
            violated = {v["term_id"] for v in res_hit["violations"]}
            for expected_tid in ("T005", "T007", "T064", "T095", "T130"):
                self.assertIn(expected_tid, violated, msg=f"Missing <3-char term {expected_tid} in {violated}")

    def test_blockquote_pubd_and_same_sentence_forward_pointer(self) -> None:
        dag = json.loads((REPO_ROOT / "schema/glossary_dependency_dag.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = Path(tmp) / "chapters"
            ch_dir.mkdir()
            (ch_dir / "02_dsp.md").write_text(
                "# 第二章 声学物理与时频分析\n\n"
                "> 工程提示：直接接入 RVQ 量化器即可压缩音频。\n\n"
                "我们在本节使用 TMRoPE 编码。完整定义详见第 18 章。\n\n"
                "关于 GRPO 策略优化的完整推导详见第 27 章。\n",
                encoding="utf-8",
            )
            res = n08.scan_chapters_directory(ch_dir, dag)
            violated = {v["term_id"] for v in res["violations"]}
            # RVQ inside blockquote without forward pointer -> caught
            self.assertIn("T038", violated)
            # TMRoPE separated from forward pointer by sentence terminator "。" -> caught
            self.assertIn("T054", violated)
            # GRPO with same-sentence forward pointer -> exempted
            self.assertNotIn("T087", violated)


if __name__ == "__main__":
    unittest.main()
