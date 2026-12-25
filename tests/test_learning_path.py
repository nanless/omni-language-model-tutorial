"""Hand-derived answers for the two rounds of the four-station primer."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import re
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from scripts import learning_path as lesson


class LearningPathTests(unittest.TestCase):
    def test_vowel_group_end_is_not_the_hop(self):
        # 254 complete windows. Group ends at 25 + (pool - 1) * 10 ms.
        default = lesson.vowel(False, True)
        variant = lesson.vowel(True, True)
        self.assertEqual((default.answer, variant.answer), ("C", "A"))
        self.assertIn("31 groups", default.feedback)
        self.assertIn("95 ms", default.feedback)
        self.assertIn("63 groups", variant.feedback)
        self.assertIn("55 ms", variant.feedback)

    def test_same_playback_different_main_task(self):
        replacement = lesson.order(False, True)
        fork = lesson.order(True, True)
        for result in (replacement, fork):
            self.assertIn("Receipts = 1", result.feedback)
        self.assertIn("1 → 2", replacement.feedback)
        self.assertIn("42 was rejected", replacement.feedback)
        self.assertIn("1 → 1", fork.feedback)
        self.assertIn("42 was accepted", fork.feedback)

    def test_balanced_and_majority_flip(self):
        default = lesson.irony(False, True)
        variant = lesson.irony(True, True)
        self.assertIn("50%, mutual information = 0.0000 bit", default.feedback)
        self.assertIn("75%, mutual information = 0.1887 bit", variant.feedback)
        self.assertEqual(variant.choices[1], "Reverse the words, 75%")

    def test_foldover_twice_and_missing_fold(self):
        self.assertIn("1588 and 6412 Hz", lesson.birdsong(False, True).feedback)
        self.assertIn("1600 and 6400 Hz", lesson.birdsong(True, True).feedback)
        with patch.object(lesson, "nyquist_foldover_hz", return_value=9600):
            with self.assertRaisesRegex(ValueError, "FFT disagrees"):
                lesson.birdsong(True, True)

    def test_prediction_and_feedback_in_both_languages(self):
        for lang, positive in [("zh", "答对了。"), ("en", "Correct.")]:
            for args, keys in [([], "cbca"), (["--variant"], "aabc")]:
                with self.subTest(lang=lang, args=args):
                    out = StringIO()
                    with patch("builtins.input", side_effect=list(keys)), redirect_stdout(out):
                        self.assertEqual(lesson.main(["--quiz", "--lang", lang, *args]), 0)
                    self.assertEqual(out.getvalue().count(positive), 4)
                    if lang == "en":
                        self.assertNotRegex(out.getvalue(), r"[一-龥]")

    def test_one_station_wrong_answer_and_eof(self):
        args = ["--quiz", "--station", "2", "--lang", "en"]
        out = StringIO()
        with patch("builtins.input", side_effect=["", "AB", "a"]), redirect_stdout(out):
            self.assertEqual(lesson.main(args), 0)
        self.assertEqual(out.getvalue().count("Choose A, B or C."), 2)
        self.assertIn("Recheck", out.getvalue())
        self.assertIn("[B]", out.getvalue())
        self.assertNotIn("Text accuracy", out.getvalue())
        err = StringIO()
        with patch("builtins.input", side_effect=EOFError), redirect_stdout(StringIO()), redirect_stderr(err):
            self.assertEqual(lesson.main(args), 2)
        self.assertIn("Incomplete", err.getvalue())

    def test_offline_links_and_instructions(self):
        from scripts.stage_pages import rewrite_guide_body

        for suffix in ("", "-en"):
            guide = lesson.ROOT / f"docs/learning-path{suffix}.md"
            text = guide.read_text(encoding="utf-8")
            self.assertIn("--quiz --variant", text)
            for href in re.findall(r"\]\(([^)]+)\)", text):
                with self.subTest(guide=guide.name, href=href):
                    url = urlsplit(href)
                    target = guide.parent / url.path
                    self.assertTrue(target.is_file())
                    if url.fragment:
                        target_text = target.read_text(encoding="utf-8")
                        if target.suffix == ".md":
                            self.assertTrue(
                                f'id="{url.fragment}"' in target_text
                                or f'name="{url.fragment}"' in target_text,
                                f"Missing Markdown anchor id/name={url.fragment!r} in {target}",
                            )
                        else:
                            self.assertIn(f'id="{url.fragment}"', target_text)
                    if suffix and "/site" in href:
                        self.assertIn("/site_en/", href)
                    if suffix and "/lab/" in href:
                        self.assertEqual(url.query, "lang=en")

        # Verify stage_pages maps 00_overview.md -> index.html while preserving fragments.
        rewritten = rewrite_guide_body(
            '<a href="../chapters/00_overview.md#sec-3">导读</a>'
            '<a href="../chapters/00_overview.md#omni-mini-14d">14天课表</a>'
            '<a href="../chapters_en/00_overview.md#sec-3">Orientation</a>'
            '<a href="../chapters/01_problem-definition.md#sec-1-4-2">Ch1</a>'
        )
        self.assertIn('href="../site/index.html#sec-3"', rewritten)
        self.assertIn('href="../site/index.html#omni-mini-14d"', rewritten)
        self.assertIn('href="../site_en/index.html#sec-3"', rewritten)
        self.assertIn('href="../site/01_problem-definition.html#sec-1-4-2"', rewritten)
        self.assertNotIn("00_overview.html", rewritten)
