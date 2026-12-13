"""A paper reading has one edition pair, a particular version and a limited scope."""
import csv
from pathlib import Path
import tempfile
import unittest

from scripts.paper_readings import FIELDS, load_readings, record_digest


class PaperReadingsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "readings.tsv"
        self.docs = {
            ("ch01", "zh"): ("zh.md", ["2309.15505", "格点"]),
            ("ch01", "en"): ("en.md", ["Levels", "2309.15505"]),
            ("ch02", "en"): ("other.md", ["Levels", "2309.15505"]),
        }
        self.row = dict(zh="zh.md:1-2", en="en.md:1-2", reference="2309.15505v1",
                        source="https://arxiv.org/pdf/2309.15505v1#page=1",
                        locator="Abstract", claim="Scalar quantization", boundary="No benchmark score",
                        verdict_at_review="limited", passage="edited")
        self.row["reading_sha256"] = record_digest(self.row, ["2309.15505\n格点", "Levels\n2309.15505"])

    def read(self, rows, already_read=None):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        return load_readings(self.docs, {"2309.15505": "FSQ"}, already_read or set(), self.path)

    def test_bilingual_passage(self):
        self.assertEqual(self.read([self.row]), {"2309.15505": self.row})
        self.docs[("ch01", "en")][1][0] += " changed"
        with self.assertRaisesRegex(ValueError, "changed source"):
            self.read([self.row])

    def test_reject_rewrites_and_wrong_context(self):
        for field, value in (("reference", "2309.15505v2"), ("source", "https://example.org/2309.15505v1"),
                             ("zh", "zh.md:2"), ("en", "other.md:1-2"), ("en", "zh.md:1-2"),
                             ("en", "en.md:0-2"), ("zh", "../zh.md:1-2"), ("zh", "zh.md:1-12"),
                             ("locator", " "), ("verdict_at_review", "supported"), ("claim", "New score")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.read([{**self.row, field: value}])

    def test_every_remainder_once(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.read([])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.read([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.read([self.row], {"2309.15505"})
