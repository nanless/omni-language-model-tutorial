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
        # v3.0 44-chapter owning chapters for the six omni/speech paradigms in Ch.01
        owners = [[6, 8, 17, 19], [4, 10, 11], [12, 25], [12, 13, 18], [12, 13, 18, 21], [17, 35]]
        parsed_by_lang = {}
        for dirname, titles in [
            ("chapters", ("深入主讲章节", "深入主责章节")),
            ("chapters_en", ("Primary Deep-Dive Chapters", "Home Chapters", "Owning Chapters")),
        ]:
            lines = next((self.root / dirname).glob("01_*.md")).read_text(encoding="utf-8").splitlines()
            row, = [line for line in lines if any(line.startswith(f"| **{t}**") for t in titles)]
            cells = []
            for cell in row.split("|")[2:-1]:
                # Strip markdown link targets and English "Vol.N" prefixes so only chapter numbers remain.
                plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cell)
                plain = re.sub(r"\bVol\.\s*\d+", "", plain)
                cells.append([int(n) for n in re.findall(r"\d+", plain)])
            self.assertEqual(cells, owners)
            parsed_by_lang[dirname] = cells
        self.assertEqual(parsed_by_lang["chapters"], parsed_by_lang["chapters_en"])

    def test_lab_references_include_their_kernel_owners_and_real_tab_order(self):
        import re
        from scripts.manifest_utils import is_v3_active, load_manifest

        labs = self.root / "assets/readme/lab"
        html = next(labs.glob("lab05_*.html")).read_text(encoding="utf-8")
        names = re.findall(r'role="tab"[^>]+data-tab="(\w+)"', html)
        self.assertEqual(names, ["wer", "grpo", "gspo", "diffro"])

        manifest = load_manifest()
        pkg_to_v3_nums: dict[str, set[int]] = {}
        for ch in manifest["chapters"]:
            m = re.match(r"(\d+)_", ch["file"])
            if m:
                pkg = ch.get("code_pkg") or ch["id"]
                pkg_to_v3_nums.setdefault(pkg, set()).add(int(m.group(1)))
        # Legacy physical package -> v2 chapter numbers retained in HB-05 lab table cross-references
        pkg_to_v2_num = {
            "ch02": 2, "ch03": 3, "ch04": 6, "ch08": 8, "ch10": 13,
            "ch11": 9, "ch12": 10, "ch13": 14, "ch15": 18, "ch19": 20,
        }

        bilingual_sigs: dict[str, list[tuple[list[str], set[int]]]] = {}
        for dirname in ("research", "research_en"):
            handbooks = self.root / "codes/chapters/ch00" / dirname
            source = next(handbooks.glob("05_*.md")).read_text(encoding="utf-8")
            rows = [line.split("|") for line in source.splitlines() if line.startswith("| **Lab ")]
            self.assertEqual(len(rows), 6)
            sigs = []
            for row in rows:
                kernel_relpaths = re.findall(r"ch\d+/core/[A-Za-z0-9_]+\.py", row[-2])
                self.assertTrue(kernel_relpaths, row[1])
                for rel in kernel_relpaths:
                    self.assertTrue((self.root / "codes/chapters" / rel).is_file(), f"Missing kernel {rel}")
                pkgs = [f"ch{int(n):02d}" for n in re.findall(r"ch(\d+)/core/", row[-2])]
                references = {int(n) for n in re.findall(r"\d+", row[3])}
                if is_v3_active(manifest):
                    v2_owners = {pkg_to_v2_num.get(p, int(p[2:])) for p in pkgs}
                    v3_hit = all(bool(pkg_to_v3_nums.get(p, set()) & references) for p in pkgs)
                    self.assertTrue(v3_hit or (v2_owners and v2_owners <= references), row[1])
                else:
                    owners = {next(iter(pkg_to_v3_nums.get(p, {int(p[2:])}))) for p in pkgs}
                    self.assertTrue(owners and owners <= references, row[1])
                sigs.append((kernel_relpaths, references))
            bilingual_sigs[dirname] = sigs
            tabs = re.split(r"Tab [1-4]", rows[4][4])[1:]
            self.assertEqual(len(tabs), 4)
            for name, entry in zip(names, tabs):
                self.assertIn(name, entry.lower())
        self.assertEqual(bilingual_sigs["research"], bilingual_sigs["research_en"])

    def test_stale_chapter_ranges_cannot_return(self):
        for lang in ("", "_en"):
            for folder, number in [("chapters", 4), ("chapters", 7), ("codes/chapters/ch00/research", 3)]:
                source = next((self.root / (folder + lang)).glob(f"{number:02}_*.md")).read_text(encoding="utf-8")
                self.assertNotRegex(source, r"(?:Ch\.|Chapters?) 11[–-]10|§10\.4[～–-]11\.5")
