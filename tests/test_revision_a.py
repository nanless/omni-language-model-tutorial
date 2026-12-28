"""Independent numerical and editorial cross-checks for the opening chapters."""

from contextlib import chdir, redirect_stdout
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from codes.chapters.ch00.first_omni_lab import main as first_lab_main, run_first_omni_lab
from codes.chapters.ch00.quickstart_demo import run_quickstart
from codes.chapters.ch02 import chapter02_experiments as front
from codes.chapters.ch02.core.stft_mel import dct_ii_matrix
from codes.chapters.ch03 import chapter03_experiments as codec
from scripts.manifest_utils import (
    authored_chapters,
    authored_figures,
    chapter_by_id,
    load_manifest,
    quality_floors,
    valid_figure_host_dirs,
)

ROOT = Path(__file__).resolve().parents[1]
BOOKS = (ROOT / "chapters", ROOT / "chapters_en")


def _collect_figure_host_markdown_files(manifest: dict, *, english: bool) -> list[Path]:
    """Collect Markdown files across all manifest_utils.valid_figure_host_dirs(manifest)."""
    files: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved not in seen and p.is_file():
            seen.add(resolved)
            files.append(p)

    for rel_dir in valid_figure_host_dirs(manifest):
        norm = rel_dir.strip("/")
        if norm == "chapters":
            d = ROOT / ("chapters_en" if english else "chapters")
            if d.is_dir():
                for md in sorted(d.glob("*.md")):
                    _add(md)
        elif norm == "exercises":
            d = ROOT / ("exercises_en" if english else "exercises")
            if d.is_dir():
                for md in sorted(d.glob("ex*.md")):
                    _add(md)
        else:
            d = ROOT / norm
            if not d.is_dir():
                continue
            if english:
                for md in sorted(d.glob("*.md")):
                    if md.name.endswith("_EN.md"):
                        _add(md)
                    else:
                        en_peer = md.with_name(f"{md.stem}_EN.md")
                        _add(en_peer if en_peer.is_file() else md)
            else:
                for md in sorted(d.glob("*.md")):
                    if not md.name.endswith("_EN.md"):
                        _add(md)
    return files


def check_audio_rows(text):
    rows = [line for line in text.splitlines() if "/audio/MANIFEST.json)" in line]
    keys = set()
    for row in rows:
        chapter, count, _, links = row.strip("|").split("|")
        number = int(re.search(r"\d+", chapter)[0])
        key = f"ch{number:02}"
        label, target = re.search(r"`(ch\d+)[^`]*`\]\(../codes/chapters/(ch\d+)/audio", links).groups()
        book_ref = re.search(r"\((\d+)_", links)[1]
        manifest = json.loads((ROOT / "codes/chapters" / target / "audio/MANIFEST.json").read_text())
        from scripts.manifest_utils import chapter_by_id, load_manifest
        expected_pkg = chapter_by_id(key, load_manifest()).get("code_pkg", key)
        if not (key == "ch" + book_ref and label == target == manifest["chapter"] == expected_pkg):
            raise ValueError(row)
        if len(manifest["files"]) != int(count) or key in keys:
            raise ValueError(row)
        keys.add(key)
    return len(keys)


class OpeningChapters(unittest.TestCase):
    def test_first_lab_only_overwrites_wav_with_explicit_save_flag(self):
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            output = Path("first_vowel.wav")
            output.write_bytes(b"existing recording")
            self.assertEqual(first_lab_main([]), 0)
            self.assertEqual(output.read_bytes(), b"existing recording")
            self.assertEqual(first_lab_main(["--save-wav"]), 0)
            with wave.open(str(output), "rb") as audio:
                self.assertEqual((audio.getnchannels(), audio.getsampwidth()), (1, 2))
                self.assertEqual((audio.getframerate(), audio.getnframes()), (16000, 40960))

    def test_maps_follow_actual_embeds_and_audio(self):
        # Verify chapter audio manifests exist on disk and all authored bilingual figures
        # are embedded across manifest_utils.valid_figure_host_dirs(manifest).
        manifest = load_manifest()
        floors = quality_floors(manifest)
        host_dirs = valid_figure_host_dirs(manifest)
        for required_host in ("chapters/", "exercises/", "docs/extensions/", "ecosystem/"):
            self.assertIn(required_host, host_dirs)
        self.assertGreaterEqual(len(authored_chapters(manifest)), floors["min_chapters"])

        manifests = sorted((ROOT / "codes/chapters").glob("ch*/audio/MANIFEST.json"))
        self.assertGreaterEqual(len(manifests), 18)

        expected_fig_ids: set[str] = set()
        for fig in authored_figures(manifest):
            m = re.match(r"^fig(\d+[a-z]?)_", Path(str(fig["file"])).name)
            self.assertIsNotNone(m, f"Unexpected figure filename in manifest: {fig!r}")
            expected_fig_ids.add(m.group(1).lstrip("0") or "0")
        self.assertGreaterEqual(len(expected_fig_ids), floors["min_figures"])

        quickstart_file = chapter_by_id("quickstart", manifest)["file"]
        fig_embed_re = re.compile(r"!\[.*?\]\((?:\.\./)+figures(?:_en)?/fig(\d+[a-z]?)_")
        for lang, book, english in (("chapters", ROOT / "chapters", False), ("chapters_en", ROOT / "chapters_en", True)):
            found_figs: set[str] = set()
            for md in _collect_figure_host_markdown_files(manifest, english=english):
                for raw_id in fig_embed_re.findall(md.read_text(encoding="utf-8")):
                    found_figs.add(raw_id.lstrip("0") or "0")
            self.assertGreaterEqual(len(found_figs), floors["min_figures"], lang)
            self.assertEqual(found_figs, expected_fig_ids, lang)
            self.assertNotIn("E00-16", (book / quickstart_file).read_text(encoding="utf-8"))
        proc = subprocess.run([sys.executable, "-m", "codes.chapters.ch00.chapter00_exercises", "--list"],
                              cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(re.findall(r"^E00-\d+", proc.stdout, re.M), [f"E00-{i:02}" for i in range(1, 9)])

    def test_pooling_hop_first_group_and_flags(self):
        for pool, frames, span in ((2, 127, 560), (8, 31, 1520)):
            result = run_first_omni_lab(pool=pool, quiet=True)
            self.assertEqual(result["token_frames"], frames)
            self.assertEqual(result["frame_buf_ms"], 10 * pool)
            self.assertEqual(result["first_group_samples"], span)
            self.assertEqual(result["first_group_ms"], span / 16)
        self.assertEqual(run_quickstart()["frames_25hz_shape"], (63, 40))
        quickstart_file = chapter_by_id("quickstart", load_manifest())["file"]
        code = re.search(r"```python\n(.*?)```", (BOOKS[0] / quickstart_file).read_text(encoding="utf-8"), re.S)[1]
        self.assertIn("run_first_omni_lab", code)
        good = subprocess.run([sys.executable, "-c", code.replace("pool=2", "pool=8")],
                              cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertIn("31 frames", good.stdout)
        self.assertIn("95.0 ms", good.stdout)

    def test_vocoder_factorial_projection(self):
        from codes.chapters.ch13.examples.generate_ch13_audio import _synthesize_rich_speech
        from codes.chapters.ch13.core.hetero_quantization import simulate_vocoder_quant_cliff

        reference = _synthesize_rich_speech(40960, 16000, f0_base=142, seed_offset=1, syllables=[
            (0.08, 0.52, [(720, 90), (1120, 115), (2450, 175)], 5500),
            (0.58, 1.02, [(290, 70), (2280, 125), (2980, 190)], 4300),
            (1.10, 1.54, [(520, 80), (1860, 115), (2520, 180)], 5700),
            (1.62, 2.04, [(320, 75), (880, 105), (2260, 165)], 4400),
            (2.12, 2.48, [(560, 85), (860, 105), (2420, 175)], None),
        ])
        x = reference - reference.mean()
        for inner, tail, db in [(4, 4, 10.10), (4, 32, 14.62), (8, 4, 12.33), (8, 32, 38.63)]:
            wav = simulate_vocoder_quant_cliff(reference, bits_inner=inner, bits_tail=tail, snake_alpha=5)["waveform"]
            y = wav - wav.mean()
            projection = x * (x * y).sum() / (x * x).sum()
            ratio = (projection ** 2).sum() / ((y - projection) ** 2).sum()
            self.assertAlmostEqual(10 * math.log10(ratio), db, places=2)
        manifest_ch13 = json.loads((ROOT / "codes/chapters/ch13/audio/MANIFEST.json").read_text(encoding="utf-8"))
        diag = manifest_ch13["diagnostics"]
        self.assertGreater(diag["vocoder_mixed_si_sdr_db"], diag["vocoder_full_int4_si_sdr_db"] + 15.0)

    def test_rope_lag_counterexample(self):
        # Unit uniform vectors weighted equally over 64 planes.
        def at128(base):
            return sum(math.cos(128 * base ** (-j / 64)) for j in range(64)) / 64
        self.assertAlmostEqual(at128(1e5), .58218, places=5)
        self.assertAlmostEqual(at128(1e6), .53751, places=5)
        self.assertGreater(at128(1e5), at128(1e6))
        self.assertEqual(50 * 32 / (12.5 * 8), 16)

    def test_bin_membership(self):
        def empty(edges, grid):
            return sum(not np.any((left < grid) & (grid < right))
                       for left, right in zip(edges, edges[2:]))
        mel = np.linspace(0, 15 + 27 * np.log(8) / np.log(6.4), 130)
        htk = np.geomspace(700, 8700, 130) - 700
        slaney = np.where(mel <= 15, mel * 200 / 3, 1000 * 6.4 ** ((mel - 15) / 27))
        result = front._run_e02_01()
        for n in (256, 400, 512, 1024):
            grid = np.linspace(0, 8000, n // 2 + 1)
            self.assertEqual(result[f"empty_filters_nfft{n}"], empty(htk, grid))
            self.assertEqual(result[f"slaney_empty_nfft{n}"], empty(slaney, grid))
        self.assertEqual(empty([39, 40, 41], np.arange(0, 81, 40)), 0)
        self.assertEqual(empty([0, 20, 40], np.arange(0, 81, 40)), 1)

    def test_causal_coverage_impulses(self):
        for n, lost in enumerate((2, 3, 0, 1, 2, 3, 0), start=499):
            signals = np.zeros((4, n, 1))
            signals[:, -4:, 0] = np.eye(4)
            args = (signals, np.ones((1, 1, 5)), np.zeros(1))
            short = front.strided_conv1d_adapter(*args, stride=4, causal=True)
            full = front.strided_conv1d_adapter(*args, stride=4, causal=True, flush_tail=True)
            np.testing.assert_array_equal(short, full[:, :short.shape[1]])
            self.assertEqual(np.count_nonzero(short.sum(axis=(1, 2)) == 0), lost)
            self.assertTrue((full.max(axis=(1, 2)) == 1).all())
        for stride, causal in ((4, False), (6, True)):
            with self.assertRaises(ValueError):
                front.strided_conv1d_adapter(*args, stride=stride, causal=causal, flush_tail=True)

    def test_coordinates_and_majority_votes(self):
        c = dct_ii_matrix(2, 2)
        cov = c @ np.diag([1, 4]) @ c.T
        np.testing.assert_allclose(cov, [[2.5, -1.5], [-1.5, 2.5]])
        self.assertAlmostEqual(np.linalg.norm(cov), math.sqrt(17))
        self.assertEqual(front.cluster_purity(np.arange(4), np.array([0, 1, 1, 0])), 1)
        saved = []
        fit = front.kmeans_fit_deterministic

        def inspect(*args, **kwargs):
            assignment = fit(*args, **kwargs)
            saved.append(assignment["assignments"].copy())
            return assignment

        with patch.object(front, "kmeans_fit_deterministic", inspect):
            result = front._run_e02_11()
        self.assertEqual(len(saved), 3)
        for labels, counts in [(np.arange(64) % 4, [64, 16, 25]), (np.arange(64) // 16, [16, 64, 51])]:
            for ids, count in zip(saved, counts):
                table = np.zeros((4, 4), dtype=int)
                np.add.at(table, (3 - ids, labels), 1)
                self.assertEqual(table.max(axis=1).sum(), count)
                self.assertEqual(front.cluster_purity(3 - ids, labels), count / 64)
        self.assertEqual(result["speaker_purity_early_mid_top"], [1, .25, 25 / 64])

    def test_frontier_by_pairwise_dominance(self):
        from scripts.make_quant_part1 import _codec_pareto_frontier

        metrics = json.loads(next((ROOT / "codes/chapters/ch03/reports").glob("figure17_*.json")).read_text())["metrics"]
        points = [(row["bitrate_kbps"], row["pesq_wb"]) for row in metrics["codecs"]]
        self.assertEqual(len(points), 18)
        for third in (1.00, 1.04):
            expected = sorted((r, q) for r, q in points if not any(
                x <= r and y >= q and (x < r or y > q) for x, y in points))
            self.assertEqual(expected, [(.8, 2.43), (.93, 2.54), (third, 2.68), (2, 3.41)])
            self.assertEqual(_codec_pareto_frontier(reversed(points)), expected)
            points.remove((third, 2.68))

    def test_rf_by_enumerating_taps(self):
        def enumerate_support(strides, simple=False):
            layers = [(2 * s, s) for s in strides]
            if not simple:
                layers = [(7, 1)] + [layer for down in layers for layer in [(3, 1), down]] + [(3, 1)]
            def taps(t):
                active = {t}
                for k, s in reversed(layers):
                    active = {i * s - j for i in active for j in range(k)}
                return active
            base = taps(0)
            return max(taps(1)) - max(base), max(base) - min(base) + 1
        result = codec._run_e03_10()
        self.assertEqual((result["mimi_pre_stride"], result["mimi_pre_rf_samples"]), enumerate_support([4, 5, 6, 8]))
        self.assertEqual(result["mimi_total_stride"], 1920)
        self.assertEqual((result["simplified_5l_stride"], result["simplified_5l_rf_samples"]),
                         enumerate_support([4, 5, 6, 8, 2], True))
        self.assertEqual((result["encodec_seanet_stride"], result["encodec_rf_samples"]),
                         enumerate_support([2, 4, 5, 8]))

    def test_named_quantizer_configs(self):
        result = codec._run_e03_09()
        self.assertEqual(result["fsq_3x8_vocab"], 6561)
        self.assertEqual(result["fsq_4x8_vocab"], 65536)
        self.assertEqual(result["neucodec_roundtrip_err"], 0)
        self.assertEqual(result["neucodec_50hz_bps"], 800)
        self.assertAlmostEqual(result["bsq_l13_bound"], 2 - 2 / math.sqrt(13))
        self.assertAlmostEqual(result["bsq_l13_max_sq_err"], .665195, places=6)
        self.assertLess(result["lfq_6d_balanced_loss"], result["lfq_6d_collapsed_loss"])
        rates = codec._run_e03_11()
        for key, expected in [("single_codec", 304.6875), ("qwen3_tts_12hz", 2200),
                              ("s3tokenizer", 200 * math.log2(3)), ("s3tokenizer_fixed", 325),
                              ("focalcodec", 162.5), ("tadicodec_6hz", 87.5)]:
            self.assertAlmostEqual(rates[key + "_bps"], expected)

    def test_sc_ratio_without_intermediate_rounding(self):
        t = 2 * np.pi * np.arange(2048) / 16000
        tones = [.6 * np.sin(220 * t) + .3 * np.sin(880 * t),
                 .6 * np.sin(220 * t + .8) + .3 * np.sin(880 * t - 1.1),
                 .6 * np.sin(220 * t) + .12 * np.sin(1200 * t)]
        scores = []
        for n in (256, 512, 1024):
            frames = np.lib.stride_tricks.sliding_window_view(np.array(tones), n, axis=-1)[:, ::n // 4]
            mag = abs(np.fft.rfft(frames * np.hanning(n + 1)[:-1]))
            scores.append([np.linalg.norm(m - mag[0]) / (np.linalg.norm(mag[0]) + 1e-7) for m in mag[1:]])
        phase, env = np.mean(scores, axis=0)
        self.assertAlmostEqual(codec._run_e03_01()["sc_ratio"], env / phase, places=6)

    def test_synthetic_pitch_and_formants(self):
        from codes.chapters.ch19.examples import generate_ch19_audio as synth

        with patch.object(synth, "_synth_formant_segment", wraps=synth._synth_formant_segment) as spy:
            _, flat = synth.synthesize_mandarin_4tones_pair()
        vowels = [call.args for call in spy.call_args_list if len(call.args[1]) == 3]
        self.assertEqual(len(vowels), 8)
        for _, formants, _ in vowels:
            for (f, _), expected in zip(formants, (730, 1090, 2440)):
                np.testing.assert_equal(f, expected)
        for start in (.18, .82, 1.46, 2.10):
            i = round(start * 16000)
            x = flat[i:i + 4800]
            delay = max(range(78, 89), key=lambda d: (x[:-d] * x[d:]).mean())
            self.assertLess(abs(delay - 16000 / 192), 1)
