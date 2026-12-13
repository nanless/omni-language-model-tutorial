"""Guard the second reading separately from the published benchmark snapshot."""
import csv
import hashlib
from pathlib import Path
import tempfile
import json
import unittest
from collections import Counter

from scripts import review_benchmark_cells as cells


class FollowupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = cells.read_followup()
        cls.original = list(cells.observations(json.loads(cells.SNAPSHOT.read_text(encoding="utf-8"))))

    def test_frozen_transcriptions(self):
        contents = json.dumps(self.rows, sort_keys=True, ensure_ascii=False).encode()
        self.assertEqual(hashlib.sha256(contents).hexdigest(),
                         "e7f65c562b7c5086a9b1d5f822532e3686114225ab974d97cd24aebb35ce298d")
        values = cells.review()
        self.assertEqual(len({r["pointer"] for r in values}), 1154)
        self.assertEqual(Counter(r["evidence_set"] for r in values), dict(primary=794, followup=360))
        extra = [r for r in values if r["evidence_set"] == "followup"]
        self.assertEqual({r["checked_on"] for r in extra}, {"2026-12-13"})
        self.assertEqual(sum(r["reviewed_value"] == "null" for r in extra), 158)
        world, = [r for r in extra if r["metric"] == "worldsense_pct" and r["value"] == "54.1"]
        self.assertEqual((world["review"], world["reviewed_value"]), ("unmatched", "null"))
        rate, = [r for r in extra if r["review"] == "nominal"]
        self.assertEqual((rate["reviewed_value"], rate["metric"]), ("50", "frame_rate_hz"))
        self.assertIn("50.5", rate["note"])

    def test_handbook_links(self):
        catalog = cells.catalog_readings()
        self.assertEqual(len(catalog), 176)
        self.assertIn("撤回", catalog["B46"]["finding"])
        self.assertIn("VALOR", catalog["D78"]["name"])
        with cells.CATALOG.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "catalog.tsv"
            for wrong in (rows[:-1], rows + rows[:1],
                          [dict(rows[0], finding="unsupported"), *rows[1:]],
                          [dict(rows[0], en=rows[1]["en"]), *rows[1:]]):
                with path.open("w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=cells.CATALOG_COLUMNS, delimiter="\t")
                    writer.writeheader()
                    writer.writerows(wrong)
                with self.assertRaises(ValueError):
                    cells.catalog_readings(path)

    def test_missing_and_duplicate_records(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                cells.merge(self.original, rows, set())

    def test_reject_invalid_joins(self):
        index = next(i for i, item in enumerate(self.rows) if item["finding"] == "unmatched")
        for change in (dict(pointer="/other"), dict(source="https://arxiv.org.example/abs/2509.17765v1"),
                       dict(source="https://arxiv.org/abs/2509.17765"), dict(locator=" "),
                       dict(observed="0"), dict(observed="false", finding="same_number"),
                       dict(finding="unMatched"), dict(finding="nominal", observed="50"),
                       dict(source="https://arxiv.org/abs/2509.17765v1")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[index] = dict(rows[index], **change)
                cells.merge(self.original, rows, {"2509.17765"} if change == dict(
                    source="https://arxiv.org/abs/2509.17765v1") else set())
