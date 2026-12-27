"""Exercise review routing on adversarial pairs without rescanning the book in unit tests."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.bilingual_triage import clean, export_queue, fingerprint, read_pair, realign
from scripts.review_bilingual import compare


def read(z, e, notes=()):
    return read_pair(["z", "e"], ["## 1\n" + z, "## 1\n" + e], {
        "sections": {"z": [{"zh": "1", "en": "1", "claim": "Threshold", "boundary": "Equality"}]},
        "display_differences": {"z": list(notes)},
    })


class BilingualTriage(unittest.TestCase):
    def test_critical_cues_are_kept(self):
        for z, e, flag in [
            ("仅当 x > 0", "if x > 0", "only_if"),
            ("上界为 100", "lower bound is 100", "upper_bound"),
            ("若 x > 0", "x > 0", "assumption"),
            ("5 毫秒", "5 s", "unit"),
            ("-3 dB", "+3 dB", "sign"),
            ("x ≤ 4", "x < 4", "inequality"),
            ("x 为正", "x is negative", "negative"),
        ]:
            with self.subTest(flag=flag):
                row, = read(z, e)["original"]
                self.assertIn(flag, row["adjusted"])
                self.assertEqual(row["route"], "condition" if flag == "assumption" else "direction")

    def test_order_inside_a_sentence_or_table(self):
        for z, e, flag in [
            ("x=+1, y=-1", "x=-1, y=+1", "ordered_quantities"),
            ("x>0, y<0", "x<0, y>0", "ordered_relations"),
            ("x=2 ms, y=2 s", "x=2 s, y=2 ms", "ordered_quantities"),
        ]:
            with self.subTest(z=z):
                self.assertEqual(compare(z, e), [])
                case, = read(z, e)["additional"]
                self.assertIn(flag, case["adjusted"])
                self.assertEqual(case["route"], "direction")
                header = "| x | y |\n|---|---|\n"
                case, = read(header + "| " + z.replace(",", " |") + " |",
                             header + "| " + e.replace(",", " |") + " |")["additional"]
                self.assertEqual(case["zh"], 4)
                self.assertIn(flag, case["adjusted"])

    def test_format_never_drops_the_original_warning(self):
        case, = read("1.1×10⁻¹⁶", r"$1.1 \times 10^{-16}$")["original"]
        self.assertEqual(case["route"], "format")
        self.assertIn("sign", case["flags"])
        self.assertEqual(compare(clean("至少 1{,}000.0 毫秒"), clean("at least 1,000 ms")), [])
        self.assertEqual(compare(clean("3 秒钟"), clean("3-second clip")), [])
        self.assertEqual(compare(clean("5 微秒"), clean("5 microseconds")), [])
        self.assertIn("unit", compare(clean("5 微秒"), clean("5 milliseconds")))
        self.assertTrue(compare(clean("x=-1"), clean("x=1")))

    def test_realign_keeps_direction_and_never_reuses_a_line(self):
        left = [(1, "100 ms"), (2, "4 7"), (3, "4 7"), (4, "E11-12"), (5, "9 8")]
        right = [(8, "4 7"), (9, "E11-12"), (10, "shift"), (11, "9 8")]
        self.assertEqual(realign(left, right), {4: 9, 5: 11})
        self.assertEqual(realign([(1, "1 2")], [(2, "1 2"), (3, "1 2")]), {})
        doc = read("x>2, y>3", "explanation\n" * 6 + "x<2, y>3")
        first = doc["original"][0]
        self.assertEqual(first["suggested"], [2, 8])
        self.assertEqual(first["en"], 2)
        self.assertEqual(first["route"], "direction")
        with TemporaryDirectory() as td:
            path = Path(td) / "out.tsv"
            export_queue({"documents": [doc]}, path)
            with path.open(encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(rows[0]["suggested en"], "e:8")
            self.assertEqual(rows[0]["en"], "e:2")

    def test_reviewed_display_is_bound_to_the_formula_pair(self):
        notes = [{"sha256": fingerprint("-5+2", "-5-(-2)"), "reading": "Both equal -3."}]
        self.assertEqual(read("$$-5+2$$", "$$-5-(-2)$$", notes)["displays"][0]["reading"], "Both equal -3.")
        with self.assertRaisesRegex(ValueError, "changed display"):
            read("$$-5+2$$", "$$-5-2$$", notes)
        with self.assertRaisesRegex(ValueError, "Stale display"):
            read("$$-5+2$$", "$$-5+2$$", notes)
        with self.assertRaisesRegex(ValueError, "Duplicate display"):
            read("$$-5+2$$", "$$-5-(-2)$$", notes * 2)
        with self.assertRaisesRegex(ValueError, "control words"):
            read(r"$$\sin x$$", r"$$\sinx$$")
        with self.assertRaisesRegex(ValueError, "section count"):
            read("## 2", "## 2")


class ReadingRoutes(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_six_paradigms_map_to_the_same_owners_in_both_editions(self):
        import re
        owners = [[4, 5, 10], [2, 7], [3, 6], [6, 9], [6, 9, 14], [5, 17]]
        for dirname, titles in [
            ("chapters", ("深入主讲章节", "深入主责章节")),
            ("chapters_en", ("Home Chapters", "Owning Chapters")),
        ]:
            lines = next((self.root / dirname).glob("01_*.md")).read_text(encoding="utf-8").splitlines()
            row, = [line for line in lines if any(line.startswith(f"| **{t}**") for t in titles)]
            self.assertEqual([[int(n) for n in re.findall(r"\d+", cell)] for cell in row.split("|")[2:-1]],
                             owners)

    def test_lab_references_include_their_kernel_owners_and_real_tab_order(self):
        import re
        labs = self.root / "assets/readme/lab"
        html = next(labs.glob("lab05_*.html")).read_text(encoding="utf-8")
        names = re.findall(r'role="tab"[^>]+data-tab="(\w+)"', html)
        self.assertEqual(names, ["wer", "grpo", "gspo", "diffro"])
        for dirname in ("research", "research_en"):
            handbooks = self.root / "codes/chapters/ch00" / dirname
            source = next(handbooks.glob("05_*.md")).read_text(encoding="utf-8")
            rows = [line.split("|") for line in source.splitlines() if line.startswith("| **Lab ")]
            self.assertEqual(len(rows), 6)
            for row in rows:
                from scripts.manifest_utils import load_manifest
                pkg_to_num = {
                    ch.get("code_pkg", ch["id"]): int(re.match(r"(\d+)", ch["file"]).group(1))
                    for ch in load_manifest()["chapters"]
                    if re.match(r"\d+_", ch["file"])
                }
                owners = {pkg_to_num.get(f"ch{int(n):02d}", int(n)) for n in re.findall(r"ch(\d+)/core/", row[-2])}
                references = {int(n) for n in re.findall(r"\d+", row[3])}
                self.assertTrue(owners and owners <= references, row[1])
            tabs = re.split(r"Tab [1-4]", rows[4][4])[1:]
            self.assertEqual(len(tabs), 4)
            for name, entry in zip(names, tabs):
                self.assertIn(name, entry.lower())

    def test_stale_chapter_ranges_cannot_return(self):
        for lang in ("", "_en"):
            for folder, number in [("chapters", 4), ("chapters", 7), ("codes/chapters/ch00/research", 3)]:
                source = next((self.root / (folder + lang)).glob(f"{number:02}_*.md")).read_text(encoding="utf-8")
                self.assertNotRegex(source, r"(?:Ch\.|Chapters?) 11[–-]10|§10\.4[～–-]11\.5")
