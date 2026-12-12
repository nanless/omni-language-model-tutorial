"""Adversarial checks for offline source records. No third-party project is fetched."""
from copy import deepcopy
import unittest

from codes.chapters.ch00.upstream import fetch_upstreams
from scripts import review_evidence as rev


class UpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = rev.read_json(rev.CH00 / "SOURCES.lock.json")
        cls.ledger = rev.read_json("reports/upstream_readings.json")

    def test_reading_does_not_change_selection(self):
        by_id = {e["id"]: e for e in self.lock["repositories"]}
        rows = rev.upstream_rows(self.lock, self.ledger)
        self.assertEqual(rows.keys(), by_id.keys())
        self.assertEqual(rows["C9-08"]["source_review"], "selected_passages")
        self.assertEqual(rows["C9-08"]["reproduction"], "not_run")
        self.assertFalse(rows["C9-08"]["fetch_enabled"])
        self.assertIn("--allow-copyleft", fetch_upstreams.check_fetch_policy(by_id["C9-08"]))
        selected, unknown = fetch_upstreams.select_entries(
            by_id, ids_arg=None, project_arg=None, tier_arg=None, default_only_enabled=True)
        self.assertEqual(unknown, [])
        self.assertNotIn("C9-08", {r["id"] for r in selected})

    def test_empty_ledger_is_pin_only(self):
        rows = rev.upstream_rows(self.lock, dict(recorded_on="2026-12-13", readings={}, experiments={}))
        self.assertEqual({r["source_review"] for r in rows.values()}, {"pin_only"})
        self.assertTrue(all(not r["experiment"] and r["reproduction"] == "not_run" for r in rows.values()))

    def test_changed_commit_cannot_inherit_reading(self):
        ledger = deepcopy(self.ledger)
        ledger["readings"]["C1-20"]["commit_sha"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "stale reading"):
            rev.upstream_rows(self.lock, ledger)

    def test_metric_match_requires_more_than_execution(self):
        ledger = deepcopy(self.ledger)
        record = dict(date="2026-12-13", commit_sha=ledger["readings"]["C1-20"]["commit_sha"],
                      stage="ran", environment="test CPU", command="simulate", evidence="test log",
                      limitations="fixture", data="test", dependencies="test", weights="test", agreement="yes")
        ledger["experiments"]["C1-20"] = record
        with self.assertRaisesRegex(ValueError, "comparison requires metrics"):
            rev.upstream_rows(self.lock, ledger)
        record["stage"] = "metrics_compared"
        with self.assertRaisesRegex(ValueError, "missing protocol"):
            rev.upstream_rows(self.lock, ledger)


class CitationTests(unittest.TestCase):
    def test_spelling_context_and_ban(self):
        docs = {("hb06", "zh"): ("unit.md", [
            "2510.07978v1 2510.07978v1 2510.07978",
            "## 延伸阅读", "2510.07978v2 2509.17765",
            "## 4. 勘误", "2510.07978v3",
        ])}
        hits = rev.index_references(docs, {"2509.17765"})
        self.assertNotIn("2509.17765", hits)
        self.assertEqual([r["context"] for r in hits["2510.07978"]],
                         ["body", "body", "reading_list", "errata"])
        titles = {"2510.07978": "Fixture"}
        evidence = {"example": dict(reference="2510.07978v1", review="source_read")}
        base = rev.lookup("2510.07978", titles, hits, evidence)
        first = rev.lookup("arXiv:2510.07978v1", titles, hits, evidence)
        second = rev.lookup("2510.07978v2", titles, hits, evidence)
        self.assertEqual(len(base["occurrences"]), 4)
        self.assertEqual(len(first["occurrences"]), 1)
        self.assertEqual(first["claims"], base["claims"])
        self.assertFalse(second["claims"])
        self.assertEqual(second["unlisted_claims"], "unassessed")

    def test_bilingual_claim_and_missing_evidence(self):
        row = dict(id="example", review="source_read", reference="2510.07978v1", document="ch14",
                   same_line=["99.75", "1.25"], source=None, locator="table 3",
                   statement="selection", boundary="single tool")
        ledger = {"recorded_on": "2026-12-13", "claims": [row]}
        docs = {("ch14", "zh"): ("zh.md", ["99.75 1.25"]), ("ch14", "en"): ("en.md", ["99.75", "1.25"])}
        titles = {"2510.07978": "Fixture"}
        with self.assertRaisesRegex(ValueError, "missing primary source"):
            rev.claim_rows(ledger, docs, titles)
        row["source"] = "https://arxiv.org/html/2510.07978v2"
        with self.assertRaisesRegex(ValueError, "version disagree"):
            rev.claim_rows(ledger, docs, titles)
        row["source"] = "https://arxiv.org/html/2510.07978v1"
        with self.assertRaisesRegex(ValueError, "en.md"):
            rev.claim_rows(ledger, docs, titles)

    def test_macro_average_in_exercise(self):
        record = next(r for r in rev.read_json("reports/claim_readings.json")["claims"] if r["id"] == "E14-08")
        self.assertEqual(record["reference"], "2510.07978v1")
        self.assertEqual(record["review"], "source_read")
        self.assertIn(f"{(1.25 + 0 + .29) / 3:.4f}", record["same_line"][0])
