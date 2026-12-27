"""Regression tests verifying all 18 audio --guide outputs stay fresh against MANIFEST.json.

Ensures:
  1. All 18 chapter audio generators exit 0 with non-empty `--guide --lang {zh,en}` outputs,
     zero CJK leakage in English mode, and exact WAV filename parity with MANIFEST.json.
  2. Real-source upgraded chapters (`ch12/13/15/16/17/18/19`) no longer contain retired
     synthetic-speech phrases from pre-upgrade guides.
  3. Key measured metrics in `ch06` and `ch12/13/15/16/17/18/19` guides match each chapter's
     `MANIFEST.json` directly, including the `ch06` cross-speaker f0 explanation.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
WAV_CHAPTER_RE = re.compile(r"ch\d{2}_[A-Za-z0-9_.-]+\.wav")

RETIRED_PHRASES: dict[str, tuple[str, ...]] = {
    "ch12": (
        "五个元音音节",
        "Five vowel syllables",
        "132 Hz",
        "225 Hz",
        "95 ms",
    ),
    "ch13": (
        "五个音节",
        "Five syllables sit",
        "10.1 dB",
        "188 Hz",
        "152 Hz",
        "纯净 /o/",
        "pure /o/",
        "五个擦音领起音节",
        "Five sibilant-led syllables",
    ),
    "ch15": (
        "六个元音音节",
        "six vowel syllables",
        "前三音节",
        "first three syllables",
        "0.18-3.04 s",
    ),
    "ch16": (
        "五音节元音滑移",
        "5-syllable vowel glide",
        "/a/ -> /i/ -> /e/ -> /u/ -> /o/",
        "第 8、16 与 25",
        "slots 8, 16 and 25",
        "26 与 31 次谐波",
        "harmonics 26 and 31",
        "前两音节",
        "syllables 1-2",
    ),
    "ch17": (
        "第三个音节",
        "third syllable",
        "五个音节",
        "five syllables",
        "BER=0.375",
        "BER = 0.375",
        "BER=0.0625",
        "BER = 0.0625",
        "15/16",
        "20-22 dB",
    ),
    "ch18": (
        "85/170/255 Hz",
        "kurtosis ~ 11.2",
        "kurtosis ~ 4.3",
        "38 dB",
        "'STOP!'",
    ),
    "ch19": (
        "四声啁啾",
        "four chirps",
        "0.12、0.76、1.40",
        "0.12, 0.76, 1.40",
        "第一声啁啾",
        "first chirp rises",
    ),
}


def _discover_audio_modules() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for path in sorted((ROOT / "codes" / "chapters").glob("ch*/examples/generate_ch*_audio.py")):
        ch = path.parents[1].name
        mod = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        items.append((ch, mod))
    return items


def _load_manifest(ch: str) -> dict:
    manifest_path = ROOT / "codes" / "chapters" / ch / "audio" / "MANIFEST.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _manifest_wavs(manifest: dict) -> set[str]:
    files = manifest.get("files") or manifest.get("clips") or []
    result: set[str] = set()
    for entry in files:
        if isinstance(entry, dict):
            name = entry.get("filename") or entry.get("file") or entry.get("name")
            if name:
                result.add(name)
    return result


class TestAudioGuideFreshness(unittest.TestCase):
    """Run all 18 audio --guide scripts in zh/en and verify manifest parity & freshness."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.modules = _discover_audio_modules()
        cls.outputs: dict[tuple[str, str], subprocess.CompletedProcess[str]] = {}
        cls.manifests: dict[str, dict] = {}
        for ch, mod in cls.modules:
            cls.manifests[ch] = _load_manifest(ch)
            for lang in ("zh", "en"):
                proc = subprocess.run(
                    [sys.executable, "-m", mod, "--guide", "--lang", lang],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                cls.outputs[(ch, lang)] = proc

    def test_all_18_guides_exit_zero_nonempty_and_match_manifest_wavs(self) -> None:
        self.assertEqual(len(self.modules), 18, f"Expected 18 audio generators, found {len(self.modules)}")
        for ch, mod in self.modules:
            expected_wavs = _manifest_wavs(self.manifests[ch])
            for lang in ("zh", "en"):
                with self.subTest(chapter=ch, lang=lang):
                    proc = self.outputs[(ch, lang)]
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"{mod} --guide --lang {lang} failed (rc={proc.returncode}): {proc.stderr}",
                    )
                    text = proc.stdout.strip()
                    self.assertGreaterEqual(
                        len(text),
                        40,
                        f"{mod} --guide --lang {lang} output too short",
                    )
                    if lang == "en":
                        self.assertIsNone(
                            CJK_RE.search(text),
                            f"{mod} --guide --lang en leaked CJK characters",
                        )
                    mentioned = set(WAV_CHAPTER_RE.findall(text))
                    self.assertEqual(
                        mentioned,
                        expected_wavs,
                        f"{mod} --guide --lang {lang} WAV list differs from MANIFEST.json",
                    )

    def test_retired_synthetic_phrases_removed_from_upgraded_guides(self) -> None:
        for ch, forbidden in RETIRED_PHRASES.items():
            for lang in ("zh", "en"):
                text = self.outputs[(ch, lang)].stdout
                for phrase in forbidden:
                    with self.subTest(chapter=ch, lang=lang, forbidden=phrase):
                        self.assertNotIn(
                            phrase,
                            text,
                            f"{ch} --guide --lang {lang} still contains retired phrase: {phrase!r}",
                        )

    def test_ch06_cross_speaker_f0_explanation_and_manifest_metrics(self) -> None:
        manifest = self.manifests["ch06"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        f0_neu = f"{by_name['ch06_prosody_neutral.wav']['f0_base_hz']:.1f} Hz"
        f0_hap = f"{by_name['ch06_prosody_happy_high_f0.wav']['f0_base_hz']:.1f} Hz"
        f0_sad = f"{by_name['ch06_prosody_sad_slow.wav']['f0_base_hz']:.1f} Hz"
        w8_peak = f"{by_name['ch06_cfg_w8_overshoot.wav']['peak_dbfs']:.2f} dBFS"

        for lang in ("zh", "en"):
            text = self.outputs[("ch06", lang)].stdout
            for token in (f0_neu, f0_hap, f0_sad, w8_peak, "25%"):
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)
        self.assertIn("跨说话人", self.outputs[("ch06", "zh")].stdout)
        self.assertIn("频谱重心", self.outputs[("ch06", "zh")].stdout)
        self.assertIn("Cross-speaker", self.outputs[("ch06", "en")].stdout)
        self.assertIn("spectral centroid", self.outputs[("ch06", "en")].stdout)

    def test_ch12_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch12"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        diag = manifest["diagnostics"]
        expected_tokens = (
            "zh_female_clean.wav",
            "zh_male_clean.wav",
            f"{by_name['ch12_clean_16k_wideband.wav']['fricative_band_ratio_pct']:.3f}%",
            f"{by_name['ch12_loss5_zerofill.wav']['snr_db']:.3f} dB",
            f"{by_name['ch12_loss5_linear_plc.wav']['snr_db']:.3f} dB",
            f"+{diag['plc_snr_gain_db']:.3f} dB",
            f"{diag['plc_click_reduction_pct']:.2f}%",
            f"{100.0 * diag['aec_bleed_false_barge_in_rate']:.2f}%",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch12", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch13_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch13"]
        diag = manifest["diagnostics"]
        expected_tokens = (
            "en_female_clean.wav",
            "zh_female_clean.wav",
            f"{diag['vocoder_mixed_si_sdr_db']:.2f} dB",
            f"{diag['vocoder_full_int4_si_sdr_db']:.2f} dB",
            f"{diag['vocoder_full_int4_hf_buzz_db']:+.2f} dB",
            f"{diag['encoder_w4a8_fricative_err_db']:.2f} dB",
            f"{diag['encoder_w4a4_fricative_err_db']:.2f} dB",
            f"{diag['ode_2step_euler_sisdr_db']:.2f} dB",
            f"{diag['ode_2step_meanflow_sisdr_db']:.2f} dB",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch13", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch15_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch15"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        diag = manifest["diagnostics"]
        se_d = diag["se_opd_oa"]
        expected_tokens = (
            "zh_female_clean.wav",
            "env_cafe_babble_real.wav",
            f"{se_d['aggressive_se_sar_target_db']:.2f} dB",
            f"{se_d['oa_balanced_sar_target_db']:.2f} dB",
            f"+{se_d['oa_sar_gain_db']:.2f} dB",
            f"{by_name['ch15_05_binaural_left_45deg_foa.wav']['ild_left_minus_right_db']:+.2f} dB",
            f"{by_name['ch15_06_binaural_right_45deg_foa.wav']['ild_left_minus_right_db']:+.2f} dB",
            str(diag["comb_12ms_speech_notches"]),
            str(diag["comb_2ms_speech_notches"]),
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch15", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch16_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch16"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        diag = manifest["diagnostics"]
        expected_tokens = (
            "en_male_clean.wav",
            f"{by_name['ch16_discrete_low_bitrate_buzz.wav']['log_mel_rmse_vs_ref']:.4f}",
            f"{diag['no_sigma_lambda_cl']:.4f}",
            f"{diag['sigma_vae_lambda_cl']:.4f}",
            f"{diag['drift_early_half_mel_rmse']:.4f}",
            f"{diag['drift_late_half_mel_rmse']:.4f}",
            f"{diag['sigma_vae_late_half_mel_rmse']:.4f}",
            f"{100.0 * diag['diff_2step_token_acc']:.2f}%",
            f"{100.0 * diag['diff_8step_token_acc']:.1f}%",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch16", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch17_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch17"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        wmw = by_name["ch17_waveform_wm_rvq_washed.wav"]
        wml = by_name["ch17_latent_wm_rvq_survived.wav"]
        mca = by_name["ch17_mcadams_anonymized.wav"]
        expected_tokens = (
            "en_female_clean.wav",
            "en_male_clean.wav",
            "en_speaker_b_clean.wav",
            f"{wmw['codec_snr_db']:.2f} dB",
            f"BER = {wmw['detected_ber']:.3f}",
            "8/16",
            f"{wml['reencode_snr_db']:.2f} dB",
            f"BER = {wml['detected_ber']:.1f}",
            "16/16",
            f"{mca['speaker_cosine_vs_ref']:.3f}",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch17", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch18_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch18"]
        by_name = {item["filename"]: item for item in manifest["files"]}
        f_contact = by_name["ch18_robot_contact_slip_impact.wav"]
        f_estop = by_name["ch18_voiceguard_estop_workshop.wav"]
        ev_by_type = {ev["event_type"]: ev for ev in f_contact["detected_events"]}
        expected_tokens = (
            "ind_machine_healthy_real.wav",
            "ind_machine_fault_real.wav",
            "zh_male_clean.wav",
            f"{ev_by_type['impact_click']['hf_kurtosis']:.2f}",
            f"{ev_by_type['frictional_slip']['hf_kurtosis']:.2f}",
            f"{f_contact['hum_rejection_db']:.2f} dB",
            f"+{f_estop['measured_active_snr_db']:.1f} dB",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch18", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)

    def test_ch19_guide_matches_manifest_metrics(self) -> None:
        manifest = self.manifests["ch19"]
        pdiag = manifest["physical_diagnostics"]
        expected_tokens = (
            "zh_four_tones.wav",
            "bio_birdsong_real.wav",
            "ind_machine_healthy_real.wav",
            "ind_machine_fault_real.wav",
            f"{pdiag['cough_excess_kurtosis']:.3f}",
            f"{100.0 * pdiag['birdsong_clean_gt4khz_ratio']:.2f}%",
            f"{100.0 * pdiag['birdsong_aliased_gt4khz_ratio']:.2f}%",
            f"{pdiag['bearing_bpfo_hz']:.3f} Hz",
            f"{pdiag['bearing_healthy_bpfo_snr_db']:.2f} dB",
            f"{pdiag['bearing_fault_bpfo_snr_db']:.2f} dB",
        )
        for lang in ("zh", "en"):
            text = self.outputs[("ch19", lang)].stdout
            for token in expected_tokens:
                with self.subTest(lang=lang, token=token):
                    self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
