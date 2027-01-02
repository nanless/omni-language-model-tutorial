"""Regression checks for matched inputs, portable exercises and reader navigation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

from codes.chapters.ch12.core.latency_simulator import s2s_quadratic_billing
from codes.chapters.ch14.core import pass_power_k, mean_pass_power_k
from codes.chapters.ch14.core.license_and_selection import build_selection_scenarios
from scripts import manifest_utils
from scripts import portable_figure_report_checks as figures
from scripts.stage_pages import guide_links

ROOT = Path(__file__).resolve().parents[1]


class MatchedInputs(unittest.TestCase):
    def test_fixed_duration_and_fixed_per_turn_have_different_scaling(self):
        for k, history, price in [(10, 16200, .1520), (25, 43200, .3368)]:
            result = s2s_quadratic_billing(
                n_turns=k, call_duration_min=5, cache_enabled=False,
                audio_in_tok_per_turn=1200/k, audio_out_tok_per_turn=2400/k,
                text_out_tok_per_turn=400/k)
            self.assertEqual(result["resent_audio_hist_tokens"], history)
            self.assertAlmostEqual(result["per_min_usd"], price)
        fixed = s2s_quadratic_billing(n_turns=25, call_duration_min=12.5, cache_enabled=False)
        self.assertEqual(fixed["resent_audio_hist_tokens"], 360 * sum(range(25)))

    def test_average_task_reliability_after_repetition(self):
        self.assertEqual(mean_pass_power_k([0., 1.], 4), .5)
        self.assertEqual(pass_power_k(.5, 4), 1/16)
        self.assertAlmostEqual(mean_pass_power_k([.25, .5, .75], 2), 14/48)
        self.assertAlmostEqual(mean_pass_power_k([.25, .5, .75], 1), .5)
        for probs, k in [([], 1), ([True], 2), ([.8], True), ([1.], .5),
                         ([-.1], 1), ([float('nan')], 3), ([1.1], 0)]:
            with self.subTest(probs=probs, k=k), self.assertRaises(ValueError):
                mean_pass_power_k(probs, k)

    def test_legacy_name_does_not_set_the_latency_limit(self):
        data = build_selection_scenarios()["S1_sub300ms_support_agent"]
        self.assertEqual(data["constraints"]["max_ttfa_ms"], 400)
        self.assertIn("400 ms", data["description"])

    def test_historical_scores_cannot_return_to_either_plot(self):
        for n, key in [(26, "rtfx_pareto"), (67, "asr_pairs")]:
            contract = next(c for c in figures.FIGURE_CONTRACTS if c.number == n)
            self.assertIn("reports/benchmark_sources.json", contract.expected_inputs)
            data = json.loads((ROOT / contract.report_path).read_text(encoding="utf-8"))["metrics"]
            check = figures._REPORT_ORACLES[n]
            check(data, ROOT)
            data[key][1].update(macro_wer_pct=5.85, rtfx=31.0)
            with self.assertRaisesRegex(ValueError, f"fig{n}/"):
                check(data, ROOT)


class ReaderRoutes(unittest.TestCase):
    def test_chapter_labels_and_track_b_destinations(self):
        manifest = manifest_utils.load_manifest(root=ROOT)
        chapter_files = [ch["file"] for ch in manifest_utils.authored_chapters(manifest)]
        is_v4 = manifest_utils.is_v4_active(manifest)
        stage = manifest_utils.workflow_stage(manifest)
        expected_chapter_count = 70 if is_v4 else 44
        self.assertEqual(len(chapter_files), expected_chapter_count)
        legacy_redirects_data = json.loads(
            (ROOT / "scripts" / "legacy_redirects.json").read_text(encoding="utf-8")
        )
        legacy_html_keys = set((legacy_redirects_data.get("redirects") or {}).keys())

        for suffix, readme in [("", "README.md"), ("_en", "README_EN.md")]:
            intro = (ROOT / readme).read_text(encoding="utf-8")
            template = (ROOT / f"scripts/course_home{suffix}/index.html").read_text(encoding="utf-8")
            ch_dir = "chapters_en" if suffix else "chapters"
            # Match chapter-numbered links like `[01 Problem Definition](chapters_en/01_...)`
            # while ignoring aggregate counts like `[34 core chapters in Vol.1–Vol.5](chapters_en/01_...)`.
            for number, path in re.findall(
                rf"\[(\d{{2}})(?:\s+(?!core\s+chapters\b)[^\]]*)?\]\({ch_dir}/(\d{{2}})_",
                intro,
            ):
                self.assertEqual(int(number), int(path))

            linked_chapters = sorted(set(re.findall(rf"\({ch_dir}/([^)#]+\.md)\)", intro)))
            readme_on_v4 = is_v4 and all(f"({ch_dir}/{ch_file})" in intro for ch_file in chapter_files)

            if is_v4 and stage == "zh_rewrite" and not readme_on_v4:
                # During v4 zh_rewrite before README/README_EN are promoted to the 70-chapter table,
                # verify Track 1/2/3 rows exist and every linked chapter resolves on disk or via legacy redirects.
                self.assertGreaterEqual(len(linked_chapters), 44)
                for track_idx in (1, 2, 3):
                    track = next(
                        (
                            line
                            for line in intro.splitlines()
                            if f"Track {track_idx}" in line and line.startswith("|")
                        ),
                        None,
                    )
                    self.assertIsNotNone(track, f"{readme} missing Track {track_idx} table row")
                    self.assertRegex(track or "", rf"\({ch_dir}/[^)#]+\.md\)")
                for linked_md in linked_chapters:
                    on_disk = (ROOT / ch_dir / linked_md).is_file()
                    in_redirects = f"{Path(linked_md).stem}.html" in legacy_html_keys
                    self.assertTrue(
                        on_disk or in_redirects,
                        f"{readme} links unresolvable chapter {ch_dir}/{linked_md}",
                    )
            elif is_v4:
                # Full v4 README (or bilingual_release): every authored v4 chapter must be linked,
                # and Track 1/2/3 rows must reference valid authored v4 chapter files.
                chapter_set = set(chapter_files)
                for track_idx in (1, 2, 3):
                    track = next(
                        (
                            line
                            for line in intro.splitlines()
                            if f"Track {track_idx}" in line and line.startswith("|")
                        ),
                        None,
                    )
                    self.assertIsNotNone(track, f"{readme} missing Track {track_idx} table row")
                    track_targets = re.findall(rf"\({ch_dir}/([^)#]+\.md)\)", track or "")
                    self.assertGreaterEqual(len(track_targets), 2)
                    for target in track_targets:
                        self.assertIn(target, chapter_set)
                for ch_file in chapter_files:
                    self.assertIn(f"({ch_dir}/{ch_file})", intro)
            else:
                # v3.0 README exposes 3 study tracks (Track 1 / Track 2 / Track 3) and all 44 main chapters
                for track_idx, required_links in (
                    (1, ("00_overview.md", "01_problem-definition.md", "10_general-audio-sed-music-lalm.md", "17_pluggable-speech-output-codecs.md", "31_eval-principles-anti-shortcuts.md")),
                    (2, ("00a_quickstart.md", "00c_audio-llm-interfaces-metrics.md", "04_continuous-audio-encoders-alignment.md", "23_data-pipelines-omni-pretraining.md", "29_corpora-asr-dialects-speaker.md")),
                    (3, ("01_problem-definition.md", "35_elective-modern-acoustic-generation.md", "40_appendix-advanced-math.md")),
                ):
                    track = next(
                        line for line in intro.splitlines() if f"Track {track_idx}" in line and line.startswith("|")
                    )
                    for target in required_links:
                        self.assertIn(f"({ch_dir}/{target})", track)
                for ch_file in chapter_files:
                    self.assertIn(f"({ch_dir}/{ch_file})", intro)

            # course_home provides the unified 3-track guided cards (weekend / agent / research)
            for track_id in ("weekend", "agent", "research"):
                self.assertIn(f'data-track-card="{track_id}"', template)
                self.assertIn(f'data-start-track="{track_id}"', template)
            lesson = "learning-path-en.md" if suffix else "learning-path.md"
            self.assertIn(lesson, intro)
            self.assertTrue((ROOT / "docs" / lesson).is_file())

    def test_offline_link_rewrite_preserves_fragments_and_external_urls(self):
        for stem in ("learning-path-en", "learning-path", "audio-listening", "replay-duplex"):
            href = f'href="../../docs/{stem}.md#english"'
            self.assertEqual(guide_links(href), href.replace(".md#", ".html#"))
            external = f'href="https://example.org/docs/{stem}.md"'
            self.assertEqual(guide_links(external), external)

    def test_redirected_quiz_is_utf8_even_on_an_old_console(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "scripts/learning_path.py", "--lang", "en", "--station", "2"],
            cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
        self.assertIn("generation 1 → 2", output.decode("utf-8"))
