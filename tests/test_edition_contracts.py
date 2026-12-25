"""Regression contracts independent of what the current registry happens to contain."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest

from pypdf.generic import RectangleObject

from scripts import build_pdf, build_pdf_both
from scripts.check_exercise_catalog import suites
from scripts.manifest_utils import load_manifest
from scripts.publication_inputs import publication_assets
from scripts.review_bilingual import inventory

ROOT = Path(__file__).resolve().parents[1]

# An edition checksum, intentionally independent from the manifest's growth floors.
# Keep math, overview and quickstart separate. Update only after reviewing additions.
# 2026-12-25 pedagogical rewrite baseline: 26 ZH & 26 EN chapters, 100% chapter-for-chapter parity
# (483 single-tag display blocks + 115 untagged pedagogical step blocks; 487 raw \tag occurrences).
DISPLAY_COUNTS = (
    (12, 13), (0, 0), (0, 2), (10, 0), (16, 10), (33, 5), (15, 10), (24, 8),
    (33, 1), (13, 5), (14, 7), (25, 2), (21, 5), (12, 4), (12, 0), (15, 5),
    (24, 9), (9, 12), (16, 6), (27, 1), (29, 5), (22, 0), (15, 1), (18, 5),
    (8, 1), (60, 0),
)


class EditionTests(unittest.TestCase):
    def test_equation_count_by_chapter(self):
        for language in ("chapters", "chapters_en"):
            counts = []
            for path in sorted((ROOT / language).glob("*.md")):
                displays = inventory(path.read_text(encoding="utf-8"))[1]
                tagged = sum(bool(tag) for _, tag, _ in displays)
                counts.append((tagged, len(displays) - tagged))
            self.assertEqual(tuple(counts), DISPLAY_COUNTS, language)

    def test_legacy_cli_names(self):
        registries = {cli.chapter_id: cli for _, cli in suites()}
        for i in range(1, 16):
            app_a_aliases = registries["appendix_a"].spec_map[f"E21-{i:02}"].aliases
            self.assertIn(f"E20-{i:02}", app_a_aliases)
            self.assertIn(f"E19-{i:02}", app_a_aliases)
        for i in range(1, 7):
            aliases = registries["appendix_c"].spec_map[f"23.{i}"].aliases
            for key in (f"E23-{i:02}", f"P23-{i:02}", f"22.{i}", f"E22-{i:02}", f"P22-{i:02}", f"21.{i}", f"E21-{i:02}", f"P21-{i:02}"):
                self.assertIn(key, aliases)

    def test_case_sensitive_vendor_order(self):
        vendor = ROOT / "scripts/vendor/mathjax-3.2.2"
        paths = publication_assets(ROOT, load_manifest(), english=False)
        names = [p.relative_to(vendor).parts for p in paths if p.is_relative_to(vendor)]
        self.assertGreater(len(names), 1)
        self.assertEqual(names, sorted(names))
        windows = sorted(map(PureWindowsPath, (vendor / Path(*n) for n in names)),
                         key=lambda p: p.relative_to(PureWindowsPath(vendor)).parts)
        self.assertEqual(names, [p.relative_to(PureWindowsPath(vendor)).parts for p in windows])

    def test_visible_page_is_not_displaced_or_scaled(self):
        media = RectangleObject([0, 0, 595, 842])
        page = SimpleNamespace(mediabox=media, cropbox=media)
        build_pdf.check_a4_page(page, 1)
        page.user_unit = 2
        with self.assertRaises(SystemExit):
            build_pdf.check_a4_page(page, 1)
        page.user_unit = 1
        page.cropbox = RectangleObject([1000, 1000, 1595, 1842])
        with self.assertRaises(SystemExit):
            build_pdf.check_a4_page(page, 1)

    def test_simultaneous_publishers_cannot_interleave(self):
        with TemporaryDirectory() as temp, ThreadPoolExecutor(2) as pool:
            root = Path(temp)
            names = ["zh.pdf", "en.pdf"]
            for label in ["a", "b"]:
                (root / label).mkdir()
                for name in names:
                    (root / label / name).write_text(label)
            entered, release, trying, second = (Event() for _ in range(4))

            def wait_in_lock():
                entered.set()
                self.assertTrue(release.wait(20))

            def compete():
                trying.set()
                build_pdf_both.publish_pair(root / "b", names, root, verify=second.set)

            first = pool.submit(build_pdf_both.publish_pair, root / "a", names, root, verify=wait_in_lock)
            try:
                self.assertTrue(entered.wait(10))
                other = pool.submit(compete)
                self.assertTrue(trying.wait(10))
                self.assertFalse(second.wait(0.1))
            finally:
                release.set()
            first.result()
            other.result()
            self.assertTrue(second.is_set())
            self.assertEqual([(root / name).read_text() for name in names], ["b", "b"])
