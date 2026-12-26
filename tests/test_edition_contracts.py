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
from scripts.manifest_utils import load_manifest, workflow_stage
from scripts.publication_inputs import publication_assets
from scripts.review_bilingual import inventory

ROOT = Path(__file__).resolve().parents[1]


class EditionTests(unittest.TestCase):
    def test_equation_count_by_chapter(self):
        if workflow_stage(load_manifest()) != "bilingual_release":
            self.skipTest("Bilingual per-chapter \\tag parity check runs in bilingual_release stage")
        zh_paths = sorted((ROOT / "chapters").glob("*.md"))
        en_paths = sorted((ROOT / "chapters_en").glob("*.md"))
        self.assertEqual([p.name for p in zh_paths], [p.name for p in en_paths])
        for zh_path, en_path in zip(zh_paths, en_paths):
            zh_tags = [tag for _, tag, _ in inventory(zh_path.read_text(encoding="utf-8"))[1] if tag]
            en_tags = [tag for _, tag, _ in inventory(en_path.read_text(encoding="utf-8"))[1] if tag]
            self.assertEqual(zh_tags, en_tags, f"ZH/EN \\tag mismatch in {zh_path.name}")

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
