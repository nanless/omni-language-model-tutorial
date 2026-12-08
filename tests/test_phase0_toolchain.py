"""Toolchain contract tests: style_lint denylist, bloat cap, manifest, and lockfile."""
from __future__ import annotations

import unittest

from scripts.manifest_utils import load_manifest
from scripts.style_lint import lint_text


class TestPhase0Toolchain(unittest.TestCase):
    def test_denylisted_arxiv_blocked_even_in_references(self):
        sample = "# Test\n\n## 参考文献\n\n- SyncLLM arXiv:2409.15258\n"
        rep = lint_text(sample, "test.md")
        rules = [f.rule for f in rep.hard_fails]
        self.assertIn("denylisted_arxiv", rules)

    def test_retired_acronym_and_placeholder_blocked(self):
        sample = "# Test\n\nEvaluating AudioSafe benchmark (TODO).\n"
        rep = lint_text(sample, "test.md")
        rules = {f.rule for f in rep.hard_fails}
        self.assertIn("retired_acronym", rules)
        self.assertIn("placeholder_text", rules)

    def test_chapter_bloat_hard_cap(self):
        oversized = "# Big\n\n" + ("a" * (255 * 1024))
        rep = lint_text(oversized, "big.md")
        self.assertIn("chapter_bloat_cap", {f.rule for f in rep.hard_fails})

    def test_tex_chinese_punctuation_blocked(self):
        sample = "# Math\n\n测试公式 $x + y，z = 1$。\n"
        rep = lint_text(sample, "math.md")
        self.assertIn("tex_cjk_punct", {f.rule for f in rep.hard_fails})

    def test_manifest_has_25_chapters_and_8_handbooks(self):
        m = load_manifest()
        self.assertEqual(len(m["chapters"]), 25)
        self.assertEqual(len(m["research_handbooks"]), 8)
        self.assertEqual(len(m["browser_labs"]), 6)


if __name__ == "__main__":
    unittest.main()
